"""Measurement Systems Analysis (MSA) for NEO JASP Quality Control (`jaspQualityControlNeo`).

Implements all 7 MSA analyses matching Classic JASP (`jaspQualityControl`) with pure
NumPy / SciPy / Polars, content-addressed `@jasp.step(cache="auto")` caching,
D11 `_end` token safety, preserved factor level ordering, and theme-free Altair /
Vega-Lite v6 visualizations:

1. `msaType1Gauge`          — Type 1 Instrument Capability Study (Cg, Cgk, bias t-test, run chart, histogram)
2. `msaGaugeRR`             — Crossed (Type 2) & Automatic (Type 3) Gauge R&R ANOVA study + report
3. `msaGaugeRRnonrep`       — Nested Gauge R&R for non-replicable / destructive measurements + report
4. `msaGaugeLinearity`      — Type 4 Gauge Linearity & Bias study
5. `msaAttribute`           — Attribute Agreement Analysis (Clopper-Pearson CIs, Cohen's/Fleiss' kappa, Kendall's tau-b)
6. `msaTestRetest`          — Test-Retest (Range Method) short gauge study
7. `probabilityOfDetection` — Probability of Detection (Binomial GLM logit/probit + asymptotes + detection plot)
"""

from __future__ import annotations

import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    ControlChartRulesMixin,
    QcDataError,
    build_control_chart_plot,
    coerce_ci,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    col_to_float_array,
    col_to_str_list,
    control_chart_calculations,
    decode_col,
    get_rule_list_subgroup_charts,
    qc_labels_in_stage_order,
    safe_float,
    slug,
    unwrap_qml,
)


# ---------------------------------------------------------------------------
# Shared Helpers: Numeric Formatting, Control Chart Tables, Shared Plots
# ---------------------------------------------------------------------------


_TEST_TITLES: dict[str, str] = {
    "test1": "Test 1: Beyond limit",
    "test2": "Test 2: Shift",
    "test3": "Test 3: Trend",
    "test4": "Test 4: Oscillation",
    "test5": "Test 5: Beyond 2 sigma, same side",
    "test6": "Test 6: Beyond 1 sigma, same side",
    "test7": "Test 7: Reducing variation",
    "test8": "Test 8: Bimodal distribution",
    "test9": "Test 9: Benneyan test",
}

_PLOT_TYPE_TABLE_NAMES: dict[str, str] = {
    "xBar": "x-bar",
    "R": "range",
    "I": "individuals",
    "MR": "moving range",
    "s": "s",
}


def _round_or_none(val: float | None, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _study_var_multiplier(mult_type: str, mult_val: float) -> float:
    if mult_type == "percent":
        p = float(np.clip(mult_val / 100.0, 1e-6, 1.0 - 1e-6))
        q = (1.0 - p) / 2.0
        return float(abs(2.0 * stats.norm.ppf(q)))
    return float(mult_val)


def _ndc(sd_part: float, sd_gauge: float) -> int | None:
    if not (math.isfinite(sd_part) and math.isfinite(sd_gauge)):
        return None
    if sd_gauge <= 0.0:
        return 1 if sd_part <= 0.0 else None
    val = (sd_part / sd_gauge) * 1.41
    if val < 1.0:
        return 1
    return int(math.floor(val))


def _study_var_footnote(mult: float, *, use_times: bool = True) -> str:
    op = "×" if use_times else "*"
    if int(mult) == round(mult, 2):
        return f"Study variation is calculated as std. dev. {op} {int(mult)}"
    return f"Study variation is calculated as std. dev. {op} {mult:.2f}"


def _emit_control_chart_table(
    report: jasp.Report,
    node_id: str,
    calc: dict[str, Any],
    plot_type: str,
    *,
    stage_title: str = "",
    table_labels: list[str] | None = None,
) -> None:
    """Emit a control chart test-violations table using `jasp.TableColumn` and `jasp.Footnote`."""
    t_name = _PLOT_TYPE_TABLE_NAMES.get(plot_type, plot_type)
    title = f"Test results for {t_name} chart"
    v_list = calc.get("violationTable", [])
    has_stages = bool(stage_title)

    combined: dict[str, list[Any]] = {}
    for st_tbl in v_list:
        if not any(len(v) > 0 for k, v in st_tbl.items() if k != "stage"):
            continue
        for k, vals in st_tbl.items():
            combined.setdefault(k, []).extend(vals)

    active_tests = [
        k
        for k in _TEST_TITLES
        if k in combined and any(v is not None for v in combined[k])
    ]
    if not active_tests:
        report.table(
            node_id,
            title,
            columns=[jasp.TableColumn(key="noViolations", label="Tests", type="string")],
            rows=[{"noViolations": "No test violations occurred."}],
        )
        return

    n_rows = max(len(combined[k]) for k in active_tests)
    cols: list[jasp.TableColumn] = []
    if has_stages:
        cols.append(jasp.TableColumn(key="stage", label=stage_title, type="string"))
    for k in active_tests:
        cols.append(jasp.TableColumn(key=k, label=_TEST_TITLES[k], type="string"))

    rows: list[dict[str, Any]] = []
    for r in range(n_rows):
        row: dict[str, Any] = {}
        if has_stages:
            st_vals = combined.get("stage", [])
            row["stage"] = st_vals[r] if r < len(st_vals) else None
        for k in active_tests:
            vals = combined[k]
            pt = vals[r] if r < len(vals) else None
            if pt is None:
                row[k] = None
                continue
            pt_i = int(pt)
            fmt = f"Point {pt_i}"
            if table_labels is not None and 1 <= pt_i <= len(table_labels):
                lbl = table_labels[pt_i - 1]
                fmt += f" ({'' if lbl is None else lbl})"
            row[k] = fmt
        rows.append(row)

    report.table(
        node_id,
        title,
        columns=cols,
        rows=rows,
        footnotes=[jasp.Footnote(id=f"{node_id}_fn", text="Points where a test failed.")],
    )


def _has_inf_or_missing_numeric(arr: np.ndarray) -> tuple[bool, bool]:
    """Return `(has_inf, has_nan)` for a float64 array."""
    return bool(np.any(np.isinf(arr))), bool(np.any(np.isnan(arr)))


def _build_var_comp_chart(
    pct_contrib: list[float],
    pct_study: list[float],
    pct_tol: list[float] | None,
    *,
    is_type3: bool = False,
    abbreviate: bool = False,
    width: int = 560,
    height: int = 340,
) -> alt.Chart:
    """Grouped bar chart of Gauge R&R components of variation."""
    source_ids = ["gaugeRR", "repeatability", "reproducibility", "partToPart"]
    source_labels = (
        ["Gauge r&R", "Repeat", "Reprod", "Part-to-part"]
        if abbreviate
        else ["Gauge r&R", "Repeatability", "Reproducibility", "Part-to-part"]
    )
    records: list[dict[str, Any]] = []
    for sid, slbl, vc, vs in zip(source_ids, source_labels, pct_contrib, pct_study):
        if is_type3 and sid == "reproducibility":
            continue
        records.append({"Source": slbl, "Metric": "% Contribution", "Percent": float(vc) if math.isfinite(vc) else 0.0})
        records.append({"Source": slbl, "Metric": "% Study variation", "Percent": float(vs) if math.isfinite(vs) else 0.0})
    if pct_tol is not None:
        for sid, slbl, vt in zip(source_ids, source_labels, pct_tol):
            if is_type3 and sid == "reproducibility":
                continue
            records.append({"Source": slbl, "Metric": "% Tolerance", "Percent": float(vt) if math.isfinite(vt) else 0.0})

    order_sources = [slbl for sid, slbl in zip(source_ids, source_labels) if not (is_type3 and sid == "reproducibility")]
    metric_order = ["% Contribution", "% Study variation"] + (["% Tolerance"] if pct_tol is not None else [])
    df_plot = pl.DataFrame(records)
    return (
        alt.Chart(df_plot)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("Source:N", title=None, sort=order_sources),
            xOffset=alt.XOffset("Metric:N", sort=metric_order),
            y=alt.Y("Percent:Q", title="Percent"),
            color=alt.Color("Metric:N", title="", sort=metric_order),
            tooltip=[
                alt.Tooltip("Source:N", title="Source"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Percent:Q", title="Percent", format=".2f"),
            ],
        )
        .properties(width=width, height=height)
    )


def _build_single_traffic_panel(value: float, x_title: str, width: int = 560, height: int = 110) -> alt.LayerChart:
    """Single traffic-light horizontal bar panel (green <=10%, yellow 10-30%, red >30%, marker capped at 100%)."""
    pos = min(max(float(value), 0.0), 100.0)
    label_text = f"{value:.2f}%"

    zones_df = pl.DataFrame(
        {
            "x_start": [0.0, 10.0, 30.0],
            "x_end": [10.0, 30.0, 100.0],
            "y_lo": [0.15, 0.15, 0.15],
            "y_hi": [0.85, 0.85, 0.85],
            "zone": ["Acceptable (<=10%)", "Marginal (10-30%)", "Unacceptable (>30%)"],
        }
    )
    marker_df = pl.DataFrame({"x": [pos], "real_val": [float(value)], "label": [label_text]})
    label_df = pl.DataFrame({"x": [pos + 2.0], "y": [0.95], "label": [label_text]})

    x_scale = alt.Scale(domain=[0.0, 118.0])
    y_scale = alt.Scale(domain=[0.0, 1.15])
    x_axis = alt.Axis(values=[0, 10, 30, 100], labelExpr="datum.value + '%'")

    bars = (
        alt.Chart(zones_df)
        .mark_rect(clip=True)
        .encode(
            x=alt.X("x_start:Q", title=x_title, scale=x_scale, axis=x_axis),
            x2="x_end:Q",
            y=alt.Y("y_lo:Q", title=None, scale=y_scale, axis=None),
            y2="y_hi:Q",
            color=alt.Color(
                "zone:N",
                scale=alt.Scale(
                    domain=["Acceptable (<=10%)", "Marginal (10-30%)", "Unacceptable (>30%)"],
                    range=["#008450", "#EFB700", "#B81D13"],
                ),
                legend=None,
            ),
        )
    )
    rule = (
        alt.Chart(marker_df)
        .mark_rule(strokeWidth=2.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale, axis=x_axis),
            tooltip=[
                alt.Tooltip("label:N", title=x_title),
            ],
        )
    )
    text = (
        alt.Chart(label_df)
        .mark_text(align="left", baseline="middle", fontWeight="bold", clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale, axis=x_axis),
            y=alt.Y("y:Q", title=None, scale=y_scale, axis=None),
            text="label:N",
        )
    )
    return alt.layer(bars, rule, text).properties(width=width, height=height)


def _build_traffic_light_chart(
    study_var_pct: float | None,
    tolerance_pct: float | None,
    *,
    show_study: bool = True,
    show_tol: bool = False,
    study_label: str = "Percent measurement system variation of the process variation",
    tol_label: str = "Percent measurement system variation of the tolerance",
    width: int = 560,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart:
    panels: list[alt.LayerChart] = []
    if show_study and study_var_pct is not None and math.isfinite(study_var_pct):
        panels.append(_build_single_traffic_panel(study_var_pct, study_label, width=width))
    if show_tol and tolerance_pct is not None and math.isfinite(tolerance_pct):
        panels.append(_build_single_traffic_panel(tolerance_pct, tol_label, width=width))
    if len(panels) == 2:
        return alt.vconcat(*panels, spacing=18)
    if len(panels) == 1:
        return panels[0]
    return alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0]})).mark_point(opacity=0).encode(x="x:Q", y="y:Q")


def _build_measurements_by_part_chart(
    part_vals: list[str],
    meas_vals: np.ndarray,
    part_order: list[str],
    *,
    part_label: str,
    display_all: bool = False,
    row_ids: list[int] | None = None,
    width: int = 540,
    height: int = 300,
) -> alt.LayerChart:
    """Measurements by part plot: mean per part (+ optional individual measurements)."""
    by_part: dict[str, list[float]] = {p: [] for p in part_order}
    for p, v in zip(part_vals, meas_vals):
        if math.isfinite(v) and p in by_part:
            by_part[p].append(float(v))
    mean_rows = [
        {"Part": p, "Measurement": float(np.mean(by_part[p]))}
        for p in part_order
        if by_part[p]
    ]
    df_means = pl.DataFrame(mean_rows)

    layers: list[alt.Chart] = []
    if display_all:
        raw_dict: dict[str, Any] = {
            "Part": [p for p, v in zip(part_vals, meas_vals) if math.isfinite(v)],
            "Measurement": [float(v) for v in meas_vals if math.isfinite(v)],
        }
        if row_ids is not None:
            raw_dict["_row_id"] = [rid for rid, v in zip(row_ids, meas_vals) if math.isfinite(v)]
        df_raw = pl.DataFrame(raw_dict)
        if "_row_id" in df_raw.columns:
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            layers.append(
                alt.Chart(df_raw)
                .mark_point(filled=True, size=38, color="#888888", clip=True)
                .encode(
                    x=alt.X("Part:N", title=part_label, sort=part_order),
                    y=alt.Y("Measurement:Q", title="Measurement", scale=alt.Scale(zero=False)),
                    opacity=alt.condition(sel, alt.value(0.65), alt.value(0.18)),
                    tooltip=[
                        alt.Tooltip("Part:N", title=part_label),
                        alt.Tooltip("Measurement:Q", title="Measurement", format=".4g"),
                    ],
                )
                .add_params(sel)
            )
        else:
            layers.append(
                alt.Chart(df_raw)
                .mark_point(filled=True, size=38, color="#888888", opacity=0.6, clip=True)
                .encode(
                    x=alt.X("Part:N", title=part_label, sort=part_order),
                    y=alt.Y("Measurement:Q", title="Measurement", scale=alt.Scale(zero=False)),
                    tooltip=[
                        alt.Tooltip("Part:N", title=part_label),
                        alt.Tooltip("Measurement:Q", title="Measurement", format=".4g"),
                    ],
                )
            )

    layers.append(
        alt.Chart(df_means)
        .mark_line(strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("Part:N", title=part_label, sort=part_order),
            y=alt.Y("Measurement:Q", title="Measurement", scale=alt.Scale(zero=False)),
        )
    )
    layers.append(
        alt.Chart(df_means)
        .mark_point(filled=True, size=75, clip=True)
        .encode(
            x=alt.X("Part:N", title=part_label, sort=part_order),
            y=alt.Y("Measurement:Q", title="Measurement", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Part:N", title=part_label),
                alt.Tooltip("Measurement:Q", title="Mean", format=".4g"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=width, height=height)


def _build_measurements_by_operator_chart(
    op_vals: list[str],
    meas_vals: np.ndarray,
    op_order: list[str],
    *,
    op_label: str,
    is_type3: bool = False,
    width: int = 440,
    height: int = 320,
) -> alt.Chart:
    """Boxplot of measurements by operator."""
    df_box = pl.DataFrame(
        {
            "Operator": ["" if is_type3 else o for o, v in zip(op_vals, meas_vals) if math.isfinite(v)],
            "Measurement": [float(v) for v in meas_vals if math.isfinite(v)],
        }
    )
    x_enc = (
        alt.X("Operator:N", title=None, axis=alt.Axis(labels=False, ticks=False))
        if is_type3
        else alt.X("Operator:N", title=op_label, sort=op_order)
    )
    return (
        alt.Chart(df_box)
        .mark_boxplot(extent=1.5, size=32, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("Measurement:Q", title="Measurement", scale=alt.Scale(zero=False)),
        )
        .properties(width=width, height=height)
    )


def _build_interaction_chart(
    cell_means: list[dict[str, Any]],
    part_order: list[str],
    op_order: list[str],
    *,
    part_label: str,
    op_label: str,
    is_type3: bool = False,
    width: int = 540,
    height: int = 320,
) -> alt.LayerChart:
    """Part x Operator interaction plot of cell averages."""
    df_int = pl.DataFrame(cell_means)
    color_enc = (
        alt.Color("Operator:N", legend=None)
        if is_type3
        else alt.Color("Operator:N", title=op_label, sort=op_order)
    )
    line = (
        alt.Chart(df_int)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(
            x=alt.X("Part:N", title=part_label, sort=part_order),
            y=alt.Y("Average:Q", title="Average", scale=alt.Scale(zero=False)),
            color=color_enc,
        )
    )
    pts = (
        alt.Chart(df_int)
        .mark_point(filled=True, size=65, clip=True)
        .encode(
            x=alt.X("Part:N", title=part_label, sort=part_order),
            y=alt.Y("Average:Q", title="Average", scale=alt.Scale(zero=False)),
            color=color_enc,
            tooltip=[
                alt.Tooltip("Part:N", title=part_label),
                alt.Tooltip("Operator:N", title=op_label),
                alt.Tooltip("Average:Q", title="Average", format=".4g"),
            ],
        )
    )
    return alt.layer(line, pts).properties(width=width, height=height)


def _build_operator_scatter_panel(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    x_title: str | None,
    y_title: str | None,
    fit_line: bool,
    origin_line: bool,
    width: int = 220,
    height: int = 200,
) -> alt.LayerChart:
    df_pts = pl.DataFrame({"x": x_vals.tolist(), "y": y_vals.tolist()})
    all_v = np.concatenate([x_vals, y_vals])
    lo = float(np.min(all_v))
    hi = float(np.max(all_v))
    pad = (hi - lo) * 0.08 if hi > lo else 1.0
    dom = [lo - pad, hi + pad]

    x_enc = alt.X("x:Q", title=x_title, scale=alt.Scale(domain=dom))
    y_enc = alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=dom))

    layers: list[alt.Chart] = []
    if origin_line:
        df_diag = pl.DataFrame({"x": [dom[0], dom[1]], "y": [dom[0], dom[1]]})
        layers.append(
            alt.Chart(df_diag)
            .mark_line(color="#888888", strokeDash=[5, 4], strokeWidth=1.2, clip=True)
            .encode(x=x_enc, y=y_enc)
        )
    if fit_line and len(x_vals) >= 2 and float(np.std(x_vals)) > 0.0:
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_lo, x_hi = float(np.min(x_vals)), float(np.max(x_vals))
        df_fit = pl.DataFrame({"x": [x_lo, x_hi], "y": [float(intercept + slope * x_lo), float(intercept + slope * x_hi)]})
        layers.append(
            alt.Chart(df_fit)
            .mark_line(color="#1f77b4", strokeWidth=1.8, clip=True)
            .encode(x=x_enc, y=y_enc)
        )
    layers.append(
        alt.Chart(df_pts)
        .mark_point(filled=True, size=55, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("x:Q", title=x_title or "X", format=".4g"),
                alt.Tooltip("y:Q", title=y_title or "Y", format=".4g"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=width, height=height)


def _build_operator_scatter_chart(
    op_means: dict[str, np.ndarray],
    op_order: list[str],
    *,
    op_label: str,
    fit_line: bool,
    origin_line: bool,
) -> alt.LayerChart | alt.VConcatChart:
    """Pairwise scatter plot (2 operators) or upper-triangular matrix plot (3+ operators)."""
    k = len(op_order)
    if k == 2:
        op1, op2 = op_order[0], op_order[1]
        return _build_operator_scatter_panel(
            op_means[op2],
            op_means[op1],
            x_title=f"Operator {op2}",
            y_title=f"Operator {op1}",
            fit_line=fit_line,
            origin_line=origin_line,
            width=420,
            height=340,
        )

    rows_charts: list[alt.HConcatChart] = []
    panel_sz = max(140, min(210, 560 // k))
    for r in range(k):
        row_panels: list[alt.Chart | alt.LayerChart] = []
        for c in range(k):
            if r == c:
                lbl_txt = f"{op_label} {op_order[r]}" if len(op_order[r]) == 1 else op_order[r]
                diag = (
                    alt.Chart(pl.DataFrame({"x": [0.5], "y": [0.5], "lbl": [lbl_txt]}))
                    .mark_text(fontSize=12, fontWeight="bold", clip=True)
                    .encode(
                        x=alt.X("x:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("y:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 1])),
                        text="lbl:N",
                    )
                    .properties(width=panel_sz, height=panel_sz)
                )
                row_panels.append(diag)
            elif r < c:
                row_panels.append(
                    _build_operator_scatter_panel(
                        op_means[op_order[c]],
                        op_means[op_order[r]],
                        x_title=op_order[c] if r == k - 2 else None,
                        y_title=op_order[r] if c == r + 1 else None,
                        fit_line=fit_line,
                        origin_line=origin_line,
                        width=panel_sz,
                        height=panel_sz,
                    )
                )
            else:
                blank = (
                    alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0]}))
                    .mark_point(opacity=0)
                    .encode(
                        x=alt.X("x:Q", title=None, axis=None),
                        y=alt.Y("y:Q", title=None, axis=None),
                    )
                    .properties(width=panel_sz, height=panel_sz)
                )
                row_panels.append(blank)
        rows_charts.append(alt.hconcat(*row_panels, spacing=8))
    return alt.vconcat(*rows_charts, spacing=8)


def _format_report_metadata_markdown(
    opts: Any,
    default_title: str,
) -> str:
    """Build Markdown metadata header for Gauge R&R report mode."""
    lines: list[str] = []
    if opts.report_title:
        t = opts.report_title_text.strip() or default_title
        lines.append(f"### {t}")
    if opts.report_meta_data:
        fields = [
            (opts.report_part_name, "Part name", opts.report_part_name_text),
            (opts.report_gauge_name, "Gauge name", opts.report_gauge_name_text),
            (opts.report_characteristic, "Characteristic", opts.report_characteristic_text),
            (opts.report_gauge_number, "Gauge number", opts.report_gauge_number_text),
            (opts.report_tolerance, "Tolerance", opts.report_tolerance_text),
            (opts.report_location, "Location", opts.report_location_text),
            (opts.report_performed_by, "Performed by", opts.report_performed_by_text),
            (opts.report_date, "Date", opts.report_date_text),
        ]
        meta_items = [f"- **{lbl}:** {val}" for enabled, lbl, val in fields if enabled]
        if meta_items:
            lines.extend(meta_items)
    return "\n".join(lines)


# ===========================================================================
# 1. Type 1 Instrument Capability Study (`msaType1Gauge`)
# ===========================================================================


class MsaType1GaugeOptions(BaseModel):
    """Pydantic options matching `qml/msaType1Gauge.qml`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    measurement: str = Field(default="", alias="measurement")
    reference_value: float = Field(default=0.0, alias="referenceValue")
    tolerance_range: float = Field(default=1.0, alias="toleranceRange")
    percent_tolerance_for_cg: float = Field(default=20.0, alias="percentToleranceForCg")
    study_variance_multiplier: float = Field(default=6.0, alias="studyVarianceMultiplier")

    bias_table: bool = Field(default=True, alias="biasTable")
    t_test: bool = Field(default=True, alias="tTest")
    t_test_ci_level: float = Field(default=0.95, alias="tTestCiLevel")

    run_chart: bool = Field(default=True, alias="runChart")
    run_chart_individual_measurement_dots: bool = Field(default=True, alias="runChartIndividualMeasurementDots")
    run_chart_tolerance_limit_lines: bool = Field(default=True, alias="runChartToleranceLimitLines")

    histogram: bool = Field(default=False, alias="histogram")
    histogram_bin_boundary_direction: str = Field(default="left", alias="histogramBinBoundaryDirection")
    histogram_bin_width_type: str = Field(default="sturges", alias="histogramBinWidthType")
    histogram_manual_number_of_bins: int = Field(default=30, alias="histogramManualNumberOfBins")
    histogram_mean_line: bool = Field(default=True, alias="histogramMeanLine")
    histogram_mean_ci: bool = Field(default=True, alias="histogramMeanCi")
    histogram_mean_ci_level: float = Field(default=0.95, alias="histogramMeanCiLevel")
    histogram_reference_value_line: bool = Field(default=True, alias="histogramReferenceValueLine")

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_qml(dict(data))
        if "measurement" in out:
            out["measurement"] = coerce_single_str(out["measurement"])
        for k, d in (
            ("referenceValue", 0.0),
            ("toleranceRange", 1.0),
            ("percentToleranceForCg", 20.0),
            ("studyVarianceMultiplier", 6.0),
        ):
            if k in out:
                out[k] = coerce_float(out[k], d)
        for k in ("tTestCiLevel", "histogramMeanCiLevel"):
            if k in out:
                out[k] = coerce_ci(out[k], 0.95)
        if "histogramManualNumberOfBins" in out:
            out["histogramManualNumberOfBins"] = max(3, coerce_int(out["histogramManualNumberOfBins"], 30))
        return out


@jasp.step(cache="auto")
def _compute_type1_gauge(
    values: np.ndarray,
    reference: float,
    tolerance: float,
    k_pct: float,
    sv_mult: float,
    t_ci_level: float,
    hist_ci_level: float,
) -> dict[str, Any]:
    n = int(len(values))
    obs_mean = float(np.mean(values))
    bias = obs_mean - reference
    bias_pct = (abs(bias) / tolerance * 100.0) if tolerance > 0.0 else None
    tol_lb = reference - (k_pct / 200.0) * tolerance
    tol_ub = reference + (k_pct / 200.0) * tolerance

    if n >= 2:
        sd = float(np.std(values, ddof=1))
        sv = sd * sv_mult
        if sv > 0.0:
            cg = ((k_pct / 100.0) * tolerance) / sv
            cgk = (((k_pct / 200.0) * tolerance) - abs(obs_mean - reference)) / (sv / 2.0)
            pct_rep = (k_pct / cg) if cg != 0.0 else None
            pct_rep_bias = (k_pct / cgk) if cgk != 0.0 else None
        else:
            cg = cgk = pct_rep = pct_rep_bias = None

        se = sd / math.sqrt(n)
        df = n - 1
        t_crit = float(stats.t.ppf(1.0 - (1.0 - t_ci_level) / 2.0, df))
        h_crit = float(stats.t.ppf(1.0 - (1.0 - hist_ci_level) / 2.0, df))
        if se > 0.0:
            t_stat = bias / se
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
        else:
            t_stat = 0.0 if bias == 0.0 else (math.inf if bias > 0.0 else -math.inf)
            p_val = 1.0 if bias == 0.0 else 0.0
        lci = bias - t_crit * se
        uci = bias + t_crit * se
        mean_lci = obs_mean - h_crit * se
        mean_uci = obs_mean + h_crit * se
    else:
        sd = sv = cg = cgk = pct_rep = pct_rep_bias = None
        df = t_stat = p_val = lci = uci = mean_lci = mean_uci = None

    return {
        "n": n,
        "referenceValue": reference,
        "observedMean": obs_mean,
        "bias": bias,
        "sd": sd,
        "SV": sv,
        "tolerance": tolerance,
        "toleranceLB": tol_lb,
        "toleranceUB": tol_ub,
        "biasPercent": bias_pct,
        "Cg": cg,
        "Cgk": cgk,
        "percentRep": pct_rep,
        "percentRepBias": pct_rep_bias,
        "df": df,
        "t": t_stat,
        "p": p_val,
        "lci": lci,
        "uci": uci,
        "meanLci": mean_lci,
        "meanUci": mean_uci,
    }


def _build_type1_run_chart(
    values: np.ndarray,
    row_ids: list[int],
    res: dict[str, Any],
    *,
    meas_label: str,
    sv_mult: float,
    k_pct: float,
    show_dots: bool,
    show_tol_lines: bool,
) -> alt.LayerChart:
    n = len(values)
    obs_x = list(range(1, n + 1))
    obs_mean = float(res["observedMean"])
    obs_sd = res["sd"]
    ref_val = float(res["referenceValue"])
    tol_val = float(res["tolerance"])
    n_sigma = sv_mult / 2.0

    y_vals_all: list[float] = list(values.tolist()) + [obs_mean, ref_val]
    hlines: list[dict[str, Any]] = [
        {"y": ref_val, "label": "Ref.", "color": "#006400", "dash": "solid"},
        {"y": obs_mean, "label": "Mean", "color": "#1e90ff", "dash": "solid"},
    ]
    if obs_sd is not None and math.isfinite(obs_sd):
        hi_s = obs_mean + n_sigma * obs_sd
        lo_s = obs_mean - n_sigma * obs_sd
        y_vals_all.extend([hi_s, lo_s])
        ns_txt = f"{int(n_sigma)}" if float(n_sigma).is_integer() else f"{n_sigma:g}"
        hlines.append({"y": hi_s, "label": f"Mean + {ns_txt}s", "color": "#d62728", "dash": "dotted"})
        hlines.append({"y": lo_s, "label": f"Mean - {ns_txt}s", "color": "#d62728", "dash": "dotted"})
    if show_tol_lines:
        pct_one = k_pct / 200.0
        hi_t = ref_val + pct_one * tol_val
        lo_t = ref_val - pct_one * tol_val
        y_vals_all.extend([hi_t, lo_t])
        hlines.append({"y": hi_t, "label": f"Ref. + {pct_one:.2f} * tol.", "color": "#8b0000", "dash": "dashed"})
        hlines.append({"y": lo_t, "label": f"Ref. - {pct_one:.2f} * tol.", "color": "#8b0000", "dash": "dashed"})

    ymin = min(y_vals_all)
    ymax = max(y_vals_all)
    span = ymax - ymin if ymax > ymin else 1.0
    y_domain = [ymin - 0.1 * span, ymax + 0.1 * span]
    x_max = max(n, 1)
    x_domain = [0.5, x_max * 1.28 + 1.0]

    # Repel right-side labels vertically so identical values (e.g. Mean == Ref.) don't overlap
    sorted_lbls = sorted(hlines, key=lambda d: d["y"])
    min_gap = 0.065 * (y_domain[1] - y_domain[0])
    placed_y: list[float] = []
    for item in sorted_lbls:
        yy = float(item["y"])
        if placed_y and yy - placed_y[-1] < min_gap:
            yy = placed_y[-1] + min_gap
        placed_y.append(yy)
    # Clamp inside y_domain if pushed near top
    if placed_y and placed_y[-1] > y_domain[1] - 0.02 * span:
        y_domain[1] = placed_y[-1] + 0.05 * span

    df_pts = pl.DataFrame({"Observation": obs_x, "Measurement": values.tolist(), "_row_id": row_ids})
    x_enc = alt.X("Observation:Q", title="Observation", scale=alt.Scale(domain=x_domain))
    y_enc = alt.Y("Measurement:Q", title=meas_label, scale=alt.Scale(domain=y_domain))

    layers: list[alt.Chart] = []
    # Reference horizontal rules
    for item in hlines:
        kw: dict[str, Any] = {"color": item["color"], "strokeWidth": 1.5, "clip": True}
        if item["dash"] == "dotted":
            kw["strokeDash"] = [2, 3]
        elif item["dash"] == "dashed":
            kw["strokeDash"] = [6, 4]
        layers.append(
            alt.Chart(pl.DataFrame({"y": [float(item["y"])]}))
            .mark_rule(**kw)
            .encode(y=alt.Y("y:Q", title=meas_label, scale=alt.Scale(domain=y_domain)))
        )

    # Series line
    layers.append(
        alt.Chart(df_pts)
        .mark_line(strokeWidth=1.6, clip=True)
        .encode(x=x_enc, y=y_enc)
    )

    if show_dots:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        layers.append(
            alt.Chart(df_pts)
            .mark_point(filled=True, size=55, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.condition(sel, alt.value(0.95), alt.value(0.25)),
                tooltip=[
                    alt.Tooltip("Observation:Q", title="Observation"),
                    alt.Tooltip("Measurement:Q", title=meas_label, format=".4g"),
                ],
            )
            .add_params(sel)
        )

    # Right-side labels
    lbl_rows = [
        {"x": x_max + max(0.3, x_max * 0.03), "y": py, "label": item["label"], "color": item["color"]}
        for item, py in zip(sorted_lbls, placed_y)
    ]
    df_lbl = pl.DataFrame(lbl_rows)
    layers.append(
        alt.Chart(df_lbl)
        .mark_text(align="left", baseline="middle", fontSize=11, fontWeight="bold", clip=True)
        .encode(
            x=alt.X("x:Q", title="Observation", scale=alt.Scale(domain=x_domain)),
            y=alt.Y("y:Q", title=meas_label, scale=alt.Scale(domain=y_domain)),
            text="label:N",
            color=alt.Color("color:N", scale=None, legend=None),
        )
    )
    return alt.layer(*layers).properties(width=580, height=340)


def _compute_hist_edges(values: np.ndarray, bin_type: str, manual_bins: int) -> np.ndarray:
    n = len(values)
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmax <= vmin:
        return np.array([vmin - 0.5, vmax + 0.5], dtype=np.float64)
    if bin_type == "manual":
        n_bins = max(3, int(manual_bins))
        return np.linspace(vmin, vmax, n_bins + 1)
    if bin_type == "scott":
        return np.histogram_bin_edges(values, bins="scott")
    if bin_type == "freedmanDiaconis":
        return np.histogram_bin_edges(values, bins="fd")
    # Default: Sturges
    return np.histogram_bin_edges(values, bins="sturges")


def _build_type1_histogram(
    values: np.ndarray,
    res: dict[str, Any],
    *,
    meas_label: str,
    bin_type: str,
    manual_bins: int,
    boundary_dir: str,
    sv_mult: float,
    k_pct: float,
    show_mean: bool,
    show_mean_ci: bool,
    show_ref: bool,
) -> alt.LayerChart:
    edges = _compute_hist_edges(values, bin_type, manual_bins)
    if boundary_dir == "right":
        # right-open [a, b) except last bin
        counts, edges = np.histogram(values, bins=edges)
    else:
        # left-open (a, b] except first bin
        counts = np.zeros(len(edges) - 1, dtype=np.int64)
        for v in values:
            if v <= edges[1]:
                counts[0] += 1
            else:
                idx = int(np.searchsorted(edges, v, side="left")) - 1
                idx = max(0, min(len(counts) - 1, idx))
                counts[idx] += 1

    df_bins = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "count": counts.tolist(),
        }
    )

    x_points: list[float] = edges.tolist()
    ref_lines: list[dict[str, Any]] = []
    obs_mean = float(res["observedMean"])
    obs_sd = float(res["sd"])
    ref_val = float(res["referenceValue"])
    tol_val = float(res["tolerance"])
    n_sigma = sv_mult / 2.0
    ns_txt = f"{int(n_sigma)}" if float(n_sigma).is_integer() else f"{n_sigma:g}"
    pct_one = k_pct / 200.0

    if show_mean:
        ref_lines.append({"x": obs_mean, "Series": "Mean", "dash": "solid", "color": "#1e90ff"})
        ref_lines.append({"x": obs_mean - n_sigma * obs_sd, "Series": f"Mean - {ns_txt}s", "dash": "dotted", "color": "#d62728"})
        ref_lines.append({"x": obs_mean + n_sigma * obs_sd, "Series": f"Mean + {ns_txt}s", "dash": "dotted", "color": "#d62728"})
        x_points.extend([obs_mean, obs_mean - n_sigma * obs_sd, obs_mean + n_sigma * obs_sd])
        if show_mean_ci and res["meanLci"] is not None and res["meanUci"] is not None:
            x_points.extend([float(res["meanLci"]), float(res["meanUci"])])
    if show_ref:
        ref_lines.append({"x": ref_val, "Series": "Reference", "dash": "solid", "color": "#006400"})
        ref_lines.append({"x": ref_val - pct_one * tol_val, "Series": f"Ref. - {pct_one:.2f} * tol.", "dash": "dashed", "color": "#8b0000"})
        ref_lines.append({"x": ref_val + pct_one * tol_val, "Series": f"Ref. + {pct_one:.2f} * tol.", "dash": "dashed", "color": "#8b0000"})
        x_points.extend([ref_val, ref_val - pct_one * tol_val, ref_val + pct_one * tol_val])

    xmin, xmax = min(x_points), max(x_points)
    xpad = (xmax - xmin) * 0.06 if xmax > xmin else 1.0
    x_domain = [xmin - xpad, xmax + xpad]
    x_scale = alt.Scale(domain=x_domain)

    layers: list[alt.Chart] = [
        alt.Chart(df_bins)
        .mark_bar(color="#bdbdbd", stroke="#333333", strokeWidth=0.8, clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=meas_label, scale=x_scale),
            x2="bin_end:Q",
            y=alt.Y("count:Q", title="Count"),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="Bin start", format=".4g"),
                alt.Tooltip("bin_end:Q", title="Bin end", format=".4g"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
    ]

    if ref_lines:
        df_rules = pl.DataFrame(ref_lines)
        dom_s = [r["Series"] for r in ref_lines]
        rng_c = [r["color"] for r in ref_lines]
        for dash_style, stroke_dash in (("solid", None), ("dotted", [2, 3]), ("dashed", [6, 4])):
            sub_r = df_rules.filter(pl.col("dash") == dash_style)
            if sub_r.height > 0:
                kw: dict[str, Any] = {"strokeWidth": 1.8, "clip": True}
                if stroke_dash is not None:
                    kw["strokeDash"] = stroke_dash
                layers.append(
                    alt.Chart(sub_r)
                    .mark_rule(**kw)
                    .encode(
                        x=alt.X("x:Q", title=meas_label, scale=x_scale),
                        color=alt.Color("Series:N", title="", scale=alt.Scale(domain=dom_s, range=rng_c)),
                    )
                )

    if show_mean and show_mean_ci and res["meanLci"] is not None and res["meanUci"] is not None:
        df_ci = pl.DataFrame({"x": [float(res["meanLci"])], "x2": [float(res["meanUci"])], "y": [0.5]})
        layers.append(
            alt.Chart(df_ci)
            .mark_rule(color="#1e90ff", strokeWidth=2.5, clip=True)
            .encode(
                x=alt.X("x:Q", title=meas_label, scale=x_scale),
                x2="x2:Q",
                y=alt.Y("y:Q", title="Count"),
            )
        )

    return alt.layer(*layers).properties(width=580, height=340)


@jasp.analysis("msaType1Gauge", options_model=MsaType1GaugeOptions)
def msa_type1_gauge(data: jasp.Dataset, opts: MsaType1GaugeOptions) -> jasp.Report:
    report = jasp.Report()
    if not opts.measurement:
        return report

    meas_col = opts.measurement
    meas_label = decode_col(data, meas_col)
    view = data.select([meas_col])
    df = view.to_polars(include_row_id=True)
    raw_vals = col_to_float_array(df[meas_col])
    raw_ids = df["__row_id"].to_list()

    if np.any(np.isinf(raw_vals)):
        report.callout("error_inf", f"Infinite values detected in {meas_label}.", level="error", title="Invalid Data")
        return report

    mask = np.isfinite(raw_vals)
    vals = raw_vals[mask]
    row_ids = [int(rid) for rid, ok in zip(raw_ids, mask) if ok]

    if len(vals) == 0:
        report.callout("error_empty", f"No valid measurements in {meas_label}.", level="error", title="No Valid Data")
        return report

    res = _compute_type1_gauge(
        vals,
        float(opts.reference_value),
        float(opts.tolerance_range),
        float(opts.percent_tolerance_for_cg),
        float(opts.study_variance_multiplier),
        float(opts.t_test_ci_level),
        float(opts.histogram_mean_ci_level),
    )

    # 1. Run chart
    if opts.run_chart:
        rc = _build_type1_run_chart(
            vals,
            row_ids,
            res,
            meas_label=meas_label,
            sv_mult=float(opts.study_variance_multiplier),
            k_pct=float(opts.percent_tolerance_for_cg),
            show_dots=bool(opts.run_chart_individual_measurement_dots),
            show_tol_lines=bool(opts.run_chart_tolerance_limit_lines),
        )
        report.plot("bias_run_chart", f"Run chart of {meas_label}", rc, width=580, height=340)

    # 2. Bias and instrument capability tables
    if opts.bias_table:
        sv_m = int(round(opts.study_variance_multiplier))
        report.table(
            "basic_statistics",
            "Basic statistics",
            columns=[
                jasp.TableColumn(key="referenceValue", label="Reference value", type="number"),
                jasp.TableColumn(key="observedMean", label="Mean", type="number"),
                jasp.TableColumn(key="bias", label="Bias", type="number"),
                jasp.TableColumn(key="sd", label="Std. dev. (s)", type="number"),
                jasp.TableColumn(key="SV", label="Instrument variation", type="number"),
                jasp.TableColumn(key="tolerance", label="Tolerance", type="number"),
                jasp.TableColumn(key="toleranceLB", label="Lower", overtitle="Tolerance bounds", type="number"),
                jasp.TableColumn(key="toleranceUB", label="Upper", overtitle="Tolerance bounds", type="number"),
                jasp.TableColumn(key="biasPercent", label="% Bias", type="number"),
            ],
            rows=[
                {
                    "referenceValue": safe_float(res["referenceValue"]),
                    "observedMean": safe_float(res["observedMean"]),
                    "bias": safe_float(res["bias"]),
                    "sd": safe_float(res["sd"]),
                    "SV": safe_float(res["SV"]),
                    "tolerance": safe_float(res["tolerance"]),
                    "toleranceLB": safe_float(res["toleranceLB"]),
                    "toleranceUB": safe_float(res["toleranceUB"]),
                    "biasPercent": safe_float(res["biasPercent"]),
                }
            ],
            footnotes=[
                jasp.Footnote(
                    id="basic_stats_fn",
                    text=f"The instrument variation is calculated as {sv_m} × s.",
                )
            ],
        )

        report.table(
            "capability",
            "Capability",
            columns=[
                jasp.TableColumn(key="Cg", label="Cg", type="number"),
                jasp.TableColumn(key="Cgk", label="Cgk", type="number"),
                jasp.TableColumn(key="percentRep", label="% Var(repeatability)", type="number"),
                jasp.TableColumn(key="percentRepBias", label="% Var(repeatability and bias)", type="number"),
            ],
            rows=[
                {
                    "Cg": _round_or_none(res["Cg"], 2),
                    "Cgk": _round_or_none(res["Cgk"], 2),
                    "percentRep": _round_or_none(res["percentRep"], 2),
                    "percentRepBias": _round_or_none(res["percentRepBias"], 2),
                }
            ],
        )

    # 3. One-sample t-test
    if opts.t_test:
        if res["n"] < 2:
            report.callout(
                "bias_ttest_error",
                f"t-test requires more than 1 measurement. {res['n']} valid measurement(s) detected in {meas_label}.",
                level="error",
                title="t-test of observed bias against 0",
            )
        else:
            ci_pct = opts.t_test_ci_level * 100.0
            ci_lbl = f"{ci_pct:g}% CI for bias"
            report.table(
                "bias_ttest",
                "t-test of observed bias against 0",
                columns=[
                    jasp.TableColumn(key="df", label="df", type="int"),
                    jasp.TableColumn(key="bias", label="Bias", type="number"),
                    jasp.TableColumn(key="lci", label="Lower", overtitle=ci_lbl, type="number"),
                    jasp.TableColumn(key="uci", label="Upper", overtitle=ci_lbl, type="number"),
                    jasp.TableColumn(key="t", label="t", type="number"),
                    jasp.TableColumn(key="p", label="p-value", type="pvalue"),
                ],
                rows=[
                    {
                        "df": int(res["df"]),
                        "bias": safe_float(res["bias"]),
                        "lci": safe_float(res["lci"]),
                        "uci": safe_float(res["uci"]),
                        "t": safe_float(res["t"]),
                        "p": safe_float(res["p"]),
                    }
                ],
            )

    # 4. Bias histogram
    if opts.histogram:
        if res["n"] < 2:
            report.callout(
                "bias_histogram_error",
                f"Histogram requires more than 1 measurement. {res['n']} valid measurement(s) detected in {meas_label}.",
                level="error",
                title="Bias histogram",
            )
        else:
            hc = _build_type1_histogram(
                vals,
                res,
                meas_label=meas_label,
                bin_type=opts.histogram_bin_width_type,
                manual_bins=opts.histogram_manual_number_of_bins,
                boundary_dir=opts.histogram_bin_boundary_direction,
                sv_mult=float(opts.study_variance_multiplier),
                k_pct=float(opts.percent_tolerance_for_cg),
                show_mean=bool(opts.histogram_mean_line),
                show_mean_ci=bool(opts.histogram_mean_ci),
                show_ref=bool(opts.histogram_reference_value_line),
            )
            report.plot("bias_histogram", "Bias histogram", hc, width=580, height=340)

    return report


# ===========================================================================
# 2. Crossed & Type 3 Gauge R&R (`msaGaugeRR`)
# ===========================================================================


class _GaugeRRReportMixin(ControlChartRulesMixin):
    """Shared data, analysis, and report options for Crossed and Nested Gauge R&R."""

    data_format: str = Field(default="longFormat", alias="dataFormat")
    measurement_long_format: str = Field(default="", alias="measurementLongFormat")
    operator_long_format: str = Field(default="", alias="operatorLongFormat")
    part_long_format: str = Field(default="", alias="partLongFormat")
    measurements_wide_format: list[str] = Field(default_factory=list, alias="measurementsWideFormat")
    operator_wide_format: str = Field(default="", alias="operatorWideFormat")
    part_wide_format: str = Field(default="", alias="partWideFormat")

    process_variation_reference: str = Field(default="studySd", alias="processVariationReference")
    historical_sd_value: float = Field(default=3.0, alias="historicalSdValue")
    tolerance: bool = Field(default=False, alias="tolerance")
    tolerance_value: float = Field(default=10.0, alias="toleranceValue")

    anova: bool = Field(default=True, alias="anova")
    study_variance_multiplier_type: str = Field(default="sd", alias="studyVarianceMultiplierType")
    study_variance_multiplier_value: float = Field(default=6.0, alias="studyVarianceMultiplierValue")

    variance_components_graph: bool = Field(default=True, alias="varianceComponentsGraph")
    r_chart: bool = Field(default=False, alias="rChart")
    x_bar_chart: bool = Field(default=False, alias="xBarChart")
    part_measurement_plot: bool = Field(default=False, alias="partMeasurementPlot")
    part_measurement_plot_all_values: bool = Field(default=False, alias="partMeasurementPlotAllValues")
    operator_measurement_plot: bool = Field(default=False, alias="operatorMeasurementPlot")
    traffic_light_chart: bool = Field(default=False, alias="trafficLightChart")

    # Report options
    report: bool = Field(default=False, alias="report")
    report_meta_data: bool = Field(default=True, alias="reportMetaData")
    report_title: bool = Field(default=True, alias="reportTitle")
    report_title_text: str = Field(default="", alias="reportTitleText")
    report_part_name: bool = Field(default=True, alias="reportPartName")
    report_part_name_text: str = Field(default="", alias="reportPartNameText")
    report_gauge_name: bool = Field(default=True, alias="reportGaugeName")
    report_gauge_name_text: str = Field(default="", alias="reportGaugeNameText")
    report_characteristic: bool = Field(default=True, alias="reportCharacteristic")
    report_characteristic_text: str = Field(default="", alias="reportCharacteristicText")
    report_gauge_number: bool = Field(default=True, alias="reportGaugeNumber")
    report_gauge_number_text: str = Field(default="", alias="reportGaugeNumberText")
    report_tolerance: bool = Field(default=True, alias="reportTolerance")
    report_tolerance_text: str = Field(default="", alias="reportToleranceText")
    report_location: bool = Field(default=True, alias="reportLocation")
    report_location_text: str = Field(default="", alias="reportLocationText")
    report_performed_by: bool = Field(default=True, alias="reportPerformedBy")
    report_performed_by_text: str = Field(default="", alias="reportPerformedByText")
    report_date: bool = Field(default=True, alias="reportDate")
    report_date_text: str = Field(default="", alias="reportDateText")

    report_gauge_table: bool = Field(default=True, alias="reportGaugeTable")
    report_variation_components: bool = Field(default=True, alias="reportVariationComponents")
    report_r_chart_by_operator: bool = Field(default=True, alias="reportRChartByOperator")
    report_measurements_by_operator_plot: bool = Field(default=True, alias="reportMeasurementsByOperatorPlot")
    report_average_chart_by_operator: bool = Field(default=True, alias="reportAverageChartByOperator")
    report_traffic_light_chart: bool = Field(default=True, alias="reportTrafficLightChart")

    @model_validator(mode="before")
    @classmethod
    def _normalize_gauge(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_qml(dict(data))
        for k in (
            "measurementLongFormat",
            "operatorLongFormat",
            "partLongFormat",
            "operatorWideFormat",
            "partWideFormat",
        ):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "measurementsWideFormat" in out:
            out["measurementsWideFormat"] = coerce_str_list(out["measurementsWideFormat"])
        for k, d in (
            ("historicalSdValue", 3.0),
            ("toleranceValue", 10.0),
            ("studyVarianceMultiplierValue", 6.0),
            ("anovaAlphaForInteractionRemoval", 0.05),
        ):
            if k in out:
                out[k] = coerce_float(out[k], d)
        return out


class MsaGaugeRROptions(_GaugeRRReportMixin):
    """Pydantic options matching `qml/msaGaugeRR.qml`."""

    type3: bool = Field(default=False, alias="type3")
    anova_model_type: str = Field(default="randomEffect", alias="anovaModelType")
    anova_alpha_for_interaction_removal: float = Field(default=0.05, alias="anovaAlphaForInteractionRemoval")

    scatter_plot: bool = Field(default=False, alias="scatterPlot")
    scatter_plot_fit_line: bool = Field(default=False, alias="scatterPlotFitLine")
    scatter_plot_origin_line: bool = Field(default=False, alias="scatterPlotOriginLine")
    part_by_operator_measurement_plot: bool = Field(default=False, alias="partByOperatorMeasurementPlot")

    report_measurements_by_part_plot: bool = Field(default=True, alias="reportMeasurementsByPartPlot")
    report_part_by_operator_plot: bool = Field(default=True, alias="reportPartByOperatorPlot")


@jasp.step(cache="auto")
def _compute_crossed_gauge_rr(
    values: np.ndarray,
    op_idx: np.ndarray,
    part_idx: np.ndarray,
    n_ops: int,
    n_parts: int,
    n_rep: int,
    is_type3: bool,
    anova_model_type: str,
    alpha_remove: float,
    proc_var_ref: str,
    hist_sd: float,
    mult_type: str,
    mult_val: float,
    use_tol: bool,
    tol_val: float,
) -> dict[str, Any]:
    """Exact balanced crossed (Type 2) or one-way (Type 3) Gauge R&R ANOVA & variance components."""
    n_total = len(values)
    grand_mean = float(np.mean(values))
    ss_total = float(np.sum((values - grand_mean) ** 2))
    df_total = n_total - 1

    # Part means
    part_means = np.array([float(np.mean(values[part_idx == p])) for p in range(n_parts)], dtype=np.float64)
    ss_part = float(n_ops * n_rep * np.sum((part_means - grand_mean) ** 2))
    df_part = n_parts - 1
    ms_part = ss_part / df_part if df_part > 0 else float("nan")

    # Repeatability SS (within operator x part cell, or within part for Type 3)
    ss_rep = 0.0
    if is_type3:
        for p in range(n_parts):
            cell = values[part_idx == p]
            ss_rep += float(np.sum((cell - float(np.mean(cell))) ** 2))
    else:
        for o in range(n_ops):
            for p in range(n_parts):
                cell = values[(op_idx == o) & (part_idx == p)]
                ss_rep += float(np.sum((cell - float(np.mean(cell))) ** 2))
    df_rep = n_parts * n_ops * (n_rep - 1)
    ms_rep = ss_rep / df_rep if df_rep > 0 else float("nan")

    mult = _study_var_multiplier(mult_type, mult_val)

    if is_type3:
        f_part = ms_part / ms_rep if (df_rep > 0 and ms_rep > 0.0) else float("nan")
        p_part = float(stats.f.sf(f_part, df_part, df_rep)) if math.isfinite(f_part) else float("nan")

        var_rep = ms_rep
        var_gauge = var_rep
        var_part = max(0.0, (ms_part - ms_rep) / (n_ops * n_rep))
        var_total = var_gauge + var_part
        var_reprod = 0.0

        if proc_var_ref == "historicalSd":
            var_total = hist_sd ** 2
            var_part = var_total - var_gauge

        var_vec = [var_gauge, var_rep, var_part, var_total]
        var_pct = [(v / var_total) * 100.0 if var_total > 0.0 else 0.0 for v in var_vec]

        if proc_var_ref == "historicalSd" and hist_sd >= math.sqrt(max(0.0, var_gauge)):
            sd_vec = [
                math.sqrt(max(0.0, var_gauge)),
                math.sqrt(max(0.0, var_rep)),
                math.sqrt(max(0.0, hist_sd ** 2 - var_gauge)),
                hist_sd,
            ]
        else:
            sd_vec = [math.sqrt(v) if v >= 0.0 else 0.0 for v in var_vec]

        study_vec = [s * mult for s in sd_vec]
        max_sv = max(study_vec) if study_vec else 0.0
        pct_sv = [(sv / max_sv) * 100.0 if max_sv > 0.0 else 0.0 for sv in study_vec]
        pct_tol = [(sv / tol_val) * 100.0 if tol_val > 0.0 else float("nan") for sv in study_vec] if use_tol else None

        sd_part_ndc = math.sqrt(var_part) if var_part >= 0.0 else float("nan")
        ndc_val = _ndc(sd_part_ndc, math.sqrt(max(0.0, var_gauge))) if math.isfinite(sd_part_ndc) else None

        # Graph vectors [TotalGauge, Repeat, Reprod, Part]
        g_var = [var_gauge, var_rep, 0.0, var_part]
        g_contrib = [(v / var_total) * 100.0 if var_total > 0.0 else 0.0 for v in g_var]
        g_sd = [math.sqrt(v) if v >= 0.0 else 0.0 for v in g_var]
        g_sv = [s * mult for s in g_sd]
        g_pct_sv = [(sv / max_sv) * 100.0 if max_sv > 0.0 else 0.0 for sv in g_sv]
        g_pct_tol = [(sv / tol_val) * 100.0 if tol_val > 0.0 else 0.0 for sv in g_sv] if use_tol else None

        return {
            "isType3": True,
            "interactionSignificant": False,
            "anova1": {
                "df": [df_part, df_rep, df_total],
                "ss": [ss_part, ss_rep, ss_total],
                "ms": [ms_part, ms_rep, None],
                "f": [f_part, None, None],
                "p": [p_part, None, None],
            },
            "anova2": None,
            "varVec": var_vec,
            "varPct": var_pct,
            "sdVec": sd_vec,
            "studyVec": study_vec,
            "pctStudyVar": pct_sv,
            "pctTol": pct_tol,
            "ndc": ndc_val,
            "studyVarMultiplier": mult,
            "graphContrib": g_contrib,
            "graphStudyVar": g_pct_sv,
            "graphTol": g_pct_tol,
            "trafficStudy": round(pct_sv[0], 2) if pct_sv else None,
            "trafficTol": round(pct_tol[0], 2) if (pct_tol is not None and math.isfinite(pct_tol[0])) else None,
        }

    # Type 2 (crossed, n_ops >= 2)
    op_means = np.array([float(np.mean(values[op_idx == o])) for o in range(n_ops)], dtype=np.float64)
    ss_op = float(n_parts * n_rep * np.sum((op_means - grand_mean) ** 2))
    df_op = n_ops - 1
    ms_op = ss_op / df_op if df_op > 0 else float("nan")

    ss_int = ss_total - (ss_part + ss_op + ss_rep)
    if ss_int < 0.0 and abs(ss_int) < 1e-11 * max(1.0, ss_total):
        ss_int = 0.0
    df_int = (n_parts - 1) * (n_ops - 1)
    ms_int = ss_int / df_int if df_int > 0 else float("nan")

    if anova_model_type == "fixedEffect":
        ms_err = ms_rep
        df_err = df_rep
    else:
        ms_err = ms_int
        df_err = df_int

    f_part = ms_part / ms_err if (df_err > 0 and ms_err > 0.0) else float("nan")
    p_part = float(stats.f.sf(f_part, df_part, df_err)) if math.isfinite(f_part) else float("nan")
    f_op = ms_op / ms_err if (df_err > 0 and ms_err > 0.0) else float("nan")
    p_op = float(stats.f.sf(f_op, df_op, df_err)) if math.isfinite(f_op) else float("nan")
    f_int = ms_int / ms_rep if (df_rep > 0 and ms_rep > 0.0) else float("nan")
    p_int = float(stats.f.sf(f_int, df_int, df_rep)) if math.isfinite(f_int) else float("nan")

    interaction_sig = bool(math.isfinite(p_int) and p_int < alpha_remove)

    anova1 = {
        "df": [df_part, df_op, df_int, df_rep, df_total],
        "ss": [ss_part, ss_op, ss_int, ss_rep, ss_total],
        "ms": [ms_part, ms_op, ms_int, ms_rep, None],
        "f": [f_part, f_op, f_int, None, None],
        "p": [p_part, p_op, p_int, None, None],
    }

    if interaction_sig:
        anova2 = None
        var_rep = max(0.0, ms_rep)
        var_op = max(0.0, (ms_op - ms_int) / (n_parts * n_rep))
        var_int = max(0.0, (ms_int - ms_rep) / n_rep)
        var_part = max(0.0, (ms_part - ms_int) / (n_ops * n_rep))
        var_reprod = max(0.0, var_op + var_int)
        var_gauge = var_rep + var_reprod
        var_total = var_gauge + var_part

        if proc_var_ref == "historicalSd":
            var_total = hist_sd ** 2
            var_part = var_total - var_gauge

        var_vec = [var_gauge, var_rep, var_reprod, var_op, var_int, var_part, var_total]
        if proc_var_ref == "historicalSd" and hist_sd >= math.sqrt(max(0.0, var_gauge)):
            sd_vec = [
                math.sqrt(max(0.0, var_gauge)),
                math.sqrt(max(0.0, var_rep)),
                math.sqrt(max(0.0, var_reprod)),
                math.sqrt(max(0.0, var_op)),
                math.sqrt(max(0.0, var_int)),
                math.sqrt(max(0.0, hist_sd ** 2 - var_gauge)),
                hist_sd,
            ]
        else:
            sd_vec = [math.sqrt(v) if v >= 0.0 else 0.0 for v in var_vec]
    else:
        ss_rep2 = ss_total - ss_part - ss_op
        df_rep2 = df_total - df_part - df_op
        ms_rep2 = ss_rep2 / df_rep2 if df_rep2 > 0 else float("nan")
        f_part2 = ms_part / ms_rep2 if (df_rep2 > 0 and ms_rep2 > 0.0) else float("nan")
        p_part2 = float(stats.f.sf(f_part2, df_part, df_rep2)) if math.isfinite(f_part2) else float("nan")
        f_op2 = ms_op / ms_rep2 if (df_rep2 > 0 and ms_rep2 > 0.0) else float("nan")
        p_op2 = float(stats.f.sf(f_op2, df_op, df_rep2)) if math.isfinite(f_op2) else float("nan")
        anova2 = {
            "df": [df_part, df_op, df_rep2, df_total],
            "ss": [ss_part, ss_op, ss_rep2, ss_total],
            "ms": [ms_part, ms_op, ms_rep2, None],
            "f": [f_part2, f_op2, None, None],
            "p": [p_part2, p_op2, None, None],
        }

        var_rep = max(0.0, ms_rep2)
        var_op = max(0.0, (ms_op - ms_rep2) / (n_parts * n_rep))
        var_part = max(0.0, (ms_part - ms_rep2) / (n_ops * n_rep))
        var_reprod = var_op
        var_gauge = var_rep + var_reprod
        var_total = var_gauge + var_part

        if proc_var_ref == "historicalSd":
            var_total = hist_sd ** 2
            var_part = var_total - var_gauge

        var_vec = [var_gauge, var_rep, var_reprod, var_op, var_part, var_total]
        if proc_var_ref == "historicalSd" and hist_sd >= math.sqrt(max(0.0, var_gauge)):
            sd_vec = [
                math.sqrt(max(0.0, var_gauge)),
                math.sqrt(max(0.0, var_rep)),
                math.sqrt(max(0.0, var_reprod)),
                math.sqrt(max(0.0, var_op)),
                math.sqrt(max(0.0, hist_sd ** 2 - var_gauge)),
                hist_sd,
            ]
        else:
            sd_vec = [math.sqrt(v) if v >= 0.0 else 0.0 for v in var_vec]

    var_pct = [(v / var_total) * 100.0 if var_total > 0.0 else 0.0 for v in var_vec]
    study_vec = [s * mult for s in sd_vec]
    max_sv = max(study_vec) if study_vec else 0.0
    pct_sv = [(sv / max_sv) * 100.0 if max_sv > 0.0 else 0.0 for sv in study_vec]
    pct_tol = [(sv / tol_val) * 100.0 if tol_val > 0.0 else float("nan") for sv in study_vec] if use_tol else None

    sd_part_ndc = math.sqrt(var_part) if var_part >= 0.0 else float("nan")
    ndc_val = _ndc(sd_part_ndc, math.sqrt(max(0.0, var_gauge))) if math.isfinite(sd_part_ndc) else None

    g_var = [var_gauge, var_rep, var_reprod, var_part]
    g_contrib = [(v / var_total) * 100.0 if var_total > 0.0 else 0.0 for v in g_var]
    g_sd = [math.sqrt(v) if v >= 0.0 else 0.0 for v in g_var]
    g_sv = [s * mult for s in g_sd]
    g_pct_sv = [(sv / max_sv) * 100.0 if max_sv > 0.0 else 0.0 for sv in g_sv]
    g_pct_tol = [(sv / tol_val) * 100.0 if tol_val > 0.0 else 0.0 for sv in g_sv] if use_tol else None

    return {
        "isType3": False,
        "interactionSignificant": interaction_sig,
        "anova1": anova1,
        "anova2": anova2,
        "varVec": var_vec,
        "varPct": var_pct,
        "sdVec": sd_vec,
        "studyVec": study_vec,
        "pctStudyVar": pct_sv,
        "pctTol": pct_tol,
        "ndc": ndc_val,
        "studyVarMultiplier": mult,
        "graphContrib": g_contrib,
        "graphStudyVar": g_pct_sv,
        "graphTol": g_pct_tol,
        "trafficStudy": round(pct_sv[0], 2) if pct_sv else None,
        "trafficTol": round(pct_tol[0], 2) if (pct_tol is not None and math.isfinite(pct_tol[0])) else None,
    }


def _build_wide_operator_part_matrix(
    op_vals: list[str],
    part_vals: list[str],
    meas_vals: np.ndarray,
    op_levels: list[str],
    part_levels: list[str],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Aggregate long observations into a wide `(n_cells x r)` matrix ordered by `(operator, part)`."""
    cells: dict[tuple[str, str], list[float]] = {}
    for o, p, v in zip(op_vals, part_vals, meas_vals):
        cells.setdefault((o, p), []).append(float(v))

    rows_mat: list[list[float]] = []
    stage_ops: list[str] = []
    row_parts: list[str] = []
    for o in op_levels:
        for p in part_levels:
            if (o, p) in cells:
                rows_mat.append(cells[(o, p)])
                stage_ops.append(o)
                row_parts.append(p)
    max_r = max((len(r) for r in rows_mat), default=0)
    mat = np.full((len(rows_mat), max_r), np.nan, dtype=np.float64)
    for i, r in enumerate(rows_mat):
        mat[i, : len(r)] = r
    return mat, stage_ops, row_parts


def _emit_gauge_rr_eval_table(
    report: jasp.Report,
    node_id: str,
    res: dict[str, Any],
    sources: list[str],
    *,
    use_tol: bool,
    use_hist_sd: bool,
    round_pct: bool = True,
) -> None:
    cols = [
        jasp.TableColumn(key="source", label="Source", type="string"),
        jasp.TableColumn(key="SD", label="Std. dev.", type="number"),
        jasp.TableColumn(key="studyVar", label="Study variation", type="number"),
        jasp.TableColumn(key="percentStudyVar", label="% Study variation", type="number"),
    ]
    if use_tol:
        cols.append(jasp.TableColumn(key="percentTolerance", label="% Tolerance", type="number"))

    rows: list[dict[str, Any]] = []
    for i, src in enumerate(sources):
        psv = res["pctStudyVar"][i]
        row: dict[str, Any] = {
            "source": src,
            "SD": safe_float(res["sdVec"][i]),
            "studyVar": safe_float(res["studyVec"][i]),
            "percentStudyVar": _round_or_none(psv, 2) if round_pct else safe_float(psv),
        }
        if use_tol and res["pctTol"] is not None:
            pt = res["pctTol"][i]
            row["percentTolerance"] = _round_or_none(pt, 2) if round_pct else safe_float(pt)
        rows.append(row)

    fns: list[jasp.Footnote] = []
    if res["ndc"] is not None:
        fns.append(jasp.Footnote(id=f"{node_id}_ndc", text=f"Number of distinct categories = {res['ndc']}"))
    fns.append(jasp.Footnote(id=f"{node_id}_mult", text=_study_var_footnote(res["studyVarMultiplier"], use_times=round_pct)))
    if use_hist_sd:
        fns.append(
            jasp.Footnote(
                id=f"{node_id}_hist1",
                text="Historical standard deviation is used to calculate some values for std. dev., study variation, and %study variation.",
            )
        )
        fns.append(
            jasp.Footnote(
                id=f"{node_id}_hist2",
                text="Values for %process variation are not displayed because they are identical to values for %study variation.",
            )
        )
    report.table(node_id, "Gauge evaluation", columns=cols, rows=rows, footnotes=fns)


@jasp.analysis("msaGaugeRR", options_model=MsaGaugeRROptions)
def msa_gauge_rr(data: jasp.Dataset, opts: MsaGaugeRROptions) -> jasp.Report:
    report = jasp.Report()
    wide_fmt = opts.data_format == "wideFormat"
    if wide_fmt:
        meas_cols = list(opts.measurements_wide_format)
        part_col = opts.part_wide_format
        op_col = "" if opts.type3 else opts.operator_wide_format
        ready = (len(meas_cols) > 1 and bool(part_col)) if opts.type3 else (len(meas_cols) > 1 and bool(op_col) and bool(part_col))
    else:
        meas_cols = [opts.measurement_long_format] if opts.measurement_long_format else []
        part_col = opts.part_long_format
        op_col = "" if opts.type3 else opts.operator_long_format
        ready = (bool(meas_cols) and bool(part_col)) if opts.type3 else (bool(meas_cols) and bool(op_col) and bool(part_col))

    if not ready:
        return report

    selected = list(meas_cols) + [part_col] + ([op_col] if op_col else [])
    view = data.select(selected)
    df = view.to_polars(include_row_id=True)

    part_label = decode_col(data, part_col)
    op_label = "Operator" if opts.type3 else decode_col(data, op_col)

    # Check missing values and infinities
    part_raw = col_to_str_list(df[part_col])
    op_raw = ["1"] * df.height if opts.type3 else col_to_str_list(df[op_col])
    if any(v is None for v in part_raw) or any(v is None for v in op_raw):
        report.callout("error_missing", "Missing values detected in the selected variables.", level="error", title="Gauge r&R")
        return report

    meas_arrays: list[np.ndarray] = []
    for mc in meas_cols:
        arr = col_to_float_array(df[mc])
        has_inf, has_nan = _has_inf_or_missing_numeric(arr)
        if has_inf:
            report.callout("error_inf", f"Infinite values detected in {decode_col(data, mc)}.", level="error", title="Gauge r&R")
            return report
        if has_nan:
            report.callout("error_missing_meas", f"Missing values detected in {decode_col(data, mc)}.", level="error", title="Gauge r&R")
            return report
        meas_arrays.append(arr)

    part_levels = jasp.factor_levels(df[part_col])
    op_levels = ["1"] if opts.type3 else jasp.factor_levels(df[op_col])
    row_ids_base = df["__row_id"].to_list()

    # Flatten to long stacked arrays
    if wide_fmt:
        vals_list: list[float] = []
        ops_list: list[str] = []
        parts_list: list[str] = []
        rids_list: list[int] = []
        for arr in meas_arrays:
            vals_list.extend(arr.tolist())
            ops_list.extend(op_raw)  # type: ignore[arg-type]
            parts_list.extend(part_raw)  # type: ignore[arg-type]
            rids_list.extend(int(r) for r in row_ids_base)
        values = np.asarray(vals_list, dtype=np.float64)
        op_vals: list[str] = ops_list
        part_vals: list[str] = parts_list
        row_ids: list[int] = rids_list
    else:
        values = meas_arrays[0]
        op_vals = [str(v) for v in op_raw]
        part_vals = [str(v) for v in part_raw]
        row_ids = [int(r) for r in row_ids_base]

    # Single-operator check when not Type 3
    if not opts.type3 and len(op_levels) == 1:
        report.callout(
            "error_single_operator",
            "This dataset seems to have only a single unique operator. Please use the Type 3 study by checking the box below.",
            level="error",
            title="Gauge r&R",
        )
        return report

    is_type3 = bool(opts.type3 or len(op_levels) == 1)

    # Check crossed / balanced design
    n_ops = len(op_levels)
    n_parts = len(part_levels)
    op_map = {o: i for i, o in enumerate(op_levels)}
    part_map = {p: i for i, p in enumerate(part_levels)}
    op_idx = np.array([op_map[o] for o in op_vals], dtype=np.int64)
    part_idx = np.array([part_map[p] for p in part_vals], dtype=np.int64)

    if is_type3:
        counts_part = np.bincount(part_idx, minlength=n_parts)
        if not np.all(counts_part == counts_part[0]) or counts_part[0] < 1:
            report.callout(
                "error_unbalanced",
                "Design is not balanced: not every part was measured the same number of times.",
                level="error",
                title="Gauge r&R",
            )
            return report
        n_rep = int(counts_part[0])
    else:
        cell_counts = np.zeros((n_ops, n_parts), dtype=np.int64)
        for o_i, p_i in zip(op_idx, part_idx):
            cell_counts[o_i, p_i] += 1
        if np.any(cell_counts == 0) or not np.all(cell_counts == cell_counts[0, 0]):
            report.callout(
                "error_unbalanced",
                "Design is not balanced: not every operator measured every part the same number of times.",
                level="error",
                title="Gauge r&R",
            )
            return report
        n_rep = int(cell_counts[0, 0])

    if n_rep < 2:
        report.callout(
            "error_replicates",
            f"Number of observations is < 2 in {part_label} after grouping on {op_label}.",
            level="error",
            title="Gauge r&R",
        )
        return report

    res = _compute_crossed_gauge_rr(
        values,
        op_idx,
        part_idx,
        n_ops,
        n_parts,
        n_rep,
        is_type3,
        opts.anova_model_type,
        float(opts.anova_alpha_for_interaction_removal),
        opts.process_variation_reference,
        float(opts.historical_sd_value),
        opts.study_variance_multiplier_type,
        float(opts.study_variance_multiplier_value),
        bool(opts.tolerance),
        float(opts.tolerance_value),
    )

    # Source names for variance components & gauge evaluation
    if is_type3:
        vc_sources = ["Total gauge r&R", "Repeatability", "Part-to-part", "Total variation"]
    elif res["interactionSignificant"]:
        vc_sources = [
            "Total gauge r&R",
            "Repeatability",
            "Reproducibility",
            op_label,
            f"{part_label} * {op_label}",
            "Part-to-part",
            "Total variation",
        ]
    else:
        vc_sources = [
            "Total gauge r&R",
            "Repeatability",
            "Reproducibility",
            op_label,
            "Part-to-part",
            "Total variation",
        ]

    # Precompute wide matrix for R/Xbar charts and cell means for interaction/scatter plots
    wide_mat, stage_ops, row_parts = _build_wide_operator_part_matrix(op_vals, part_vals, values, op_levels, part_levels)
    rule_xbar = get_rule_list_subgroup_charts(opts, chart_type="xBar")
    rule_r = get_rule_list_subgroup_charts(opts, chart_type="R")

    def _cell_means_records() -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for o in op_levels:
            oi = op_map[o]
            for p in part_levels:
                pi = part_map[p]
                cell = values[(op_idx == oi) & (part_idx == pi)]
                recs.append({"Part": p, "Operator": o, "Average": float(np.mean(cell))})
        return recs

    # --- Report mode ---
    if opts.report:
        has_any = any(
            [
                opts.report_meta_data,
                opts.report_gauge_table,
                opts.report_variation_components,
                opts.report_measurements_by_part_plot,
                (opts.report_r_chart_by_operator and not is_type3),
                (opts.report_measurements_by_operator_plot and not is_type3),
                (opts.report_average_chart_by_operator and not is_type3),
                (opts.report_part_by_operator_plot and not is_type3),
                opts.report_traffic_light_chart,
            ]
        )
        if not has_any:
            report.callout("report_error", "No report components selected.", level="error", title="Gauge r&R report")
            return report

        md = _format_report_metadata_markdown(opts, "Gauge r&R report")
        if md:
            report.text("report_metadata", md, title="Gauge r&R report")
        if opts.report_gauge_table:
            _emit_gauge_rr_eval_table(
                report,
                "report_gauge_evaluation",
                res,
                vc_sources,
                use_tol=opts.tolerance,
                use_hist_sd=opts.process_variation_reference == "historicalSd",
                round_pct=True,
            )
        if opts.report_variation_components:
            vc_chart = _build_var_comp_chart(
                res["graphContrib"],
                res["graphStudyVar"],
                res["graphTol"],
                is_type3=is_type3,
                abbreviate=True,
            )
            report.plot("report_var_comp", "Components of variation", vc_chart, width=560, height=320)
        if opts.report_measurements_by_part_plot:
            p_chart = _build_measurements_by_part_chart(
                part_vals, values, part_levels, part_label=part_label, display_all=False, row_ids=row_ids
            )
            report.plot("report_by_part", "Measurements by part", p_chart, width=540, height=300)
        if opts.report_r_chart_by_operator and not is_type3:
            calc_r = control_chart_calculations(
                wide_mat, "R", rule_list=rule_r, stages=stage_ops, stages_separate_calculation=False, stages_as_runs=False
            )
            report.plot("report_r_chart", "Range chart by operator", build_control_chart_plot(calc_r, "R"), width=620, height=320)
        if opts.report_measurements_by_operator_plot and not is_type3:
            op_chart = _build_measurements_by_operator_chart(op_vals, values, op_levels, op_label=op_label, is_type3=is_type3)
            report.plot("report_by_operator", "Measurements by operator", op_chart, width=440, height=300)
        if opts.report_average_chart_by_operator and not is_type3:
            calc_x = control_chart_calculations(
                wide_mat, "xBar", rule_list=rule_xbar, stages=stage_ops, xbar_sd_type="r", stages_separate_calculation=False, stages_as_runs=False
            )
            report.plot("report_xbar_chart", "Average chart by operator", build_control_chart_plot(calc_x, "xBar"), width=620, height=320)
        if opts.report_part_by_operator_plot and not is_type3:
            int_chart = _build_interaction_chart(_cell_means_records(), part_levels, op_levels, part_label=part_label, op_label=op_label, is_type3=is_type3)
            report.plot("report_interaction", "Part by operator interaction", int_chart, width=540, height=300)
        if opts.report_traffic_light_chart:
            tl = _build_traffic_light_chart(res["trafficStudy"], res["trafficTol"], show_study=True, show_tol=opts.tolerance)
            report.plot("report_traffic_light", "Traffic light chart", tl, width=560, height=260 if opts.tolerance else 130)
        return report

    # --- Standard mode ---
    if opts.anova:
        a1 = res["anova1"]
        a1_sources = (
            [part_label, "Repeatability", "Total"]
            if is_type3
            else [part_label, op_label, f"{part_label} * {op_label}", "Repeatability", "Total"]
        )
        a1_title = "One-way Analysis of Variance table" if is_type3 else "Two-way Analysis of Variance table with interaction"
        report.table(
            "anova_table_1",
            a1_title,
            columns=[
                jasp.TableColumn(key="source", label="Source", type="string"),
                jasp.TableColumn(key="Df", label="df", type="int"),
                jasp.TableColumn(key="SumSq", label="Sum of squares", type="number"),
                jasp.TableColumn(key="MeanSq", label="Mean squares", type="number"),
                jasp.TableColumn(key="Fvalue", label="F", type="number"),
                jasp.TableColumn(key="pValue", label="p-value", type="pvalue"),
            ],
            rows=[
                {
                    "source": src,
                    "Df": int(a1["df"][i]),
                    "SumSq": safe_float(a1["ss"][i]),
                    "MeanSq": safe_float(a1["ms"][i]),
                    "Fvalue": safe_float(a1["f"][i]),
                    "pValue": safe_float(a1["p"][i]),
                }
                for i, src in enumerate(a1_sources)
            ],
        )

        if res["anova2"] is not None:
            a2 = res["anova2"]
            a2_sources = [part_label, op_label, "Repeatability", "Total"]
            report.table(
                "anova_table_2",
                "Two-way Analysis of Variance table without interaction",
                columns=[
                    jasp.TableColumn(key="source", label="Source", type="string"),
                    jasp.TableColumn(key="Df", label="df", type="int"),
                    jasp.TableColumn(key="SumSq", label="Sum of squares", type="number"),
                    jasp.TableColumn(key="MeanSq", label="Mean squares", type="number"),
                    jasp.TableColumn(key="Fvalue", label="F", type="number"),
                    jasp.TableColumn(key="pValue", label="p-value", type="pvalue"),
                ],
                rows=[
                    {
                        "source": src,
                        "Df": int(a2["df"][i]),
                        "SumSq": safe_float(a2["ss"][i]),
                        "MeanSq": safe_float(a2["ms"][i]),
                        "Fvalue": safe_float(a2["f"][i]),
                        "pValue": safe_float(a2["p"][i]),
                    }
                    for i, src in enumerate(a2_sources)
                ],
            )

        report.table(
            "variance_components",
            "Variance components",
            columns=[
                jasp.TableColumn(key="Source", label="Source", type="string"),
                jasp.TableColumn(key="Variation", label="Variance", type="number"),
                jasp.TableColumn(key="Percent", label="% Contribution", type="number"),
            ],
            rows=[
                {
                    "Source": src,
                    "Variation": safe_float(res["varVec"][i]),
                    "Percent": _round_or_none(res["varPct"][i], 2),
                }
                for i, src in enumerate(vc_sources)
            ],
        )

        _emit_gauge_rr_eval_table(
            report,
            "gauge_evaluation",
            res,
            vc_sources,
            use_tol=opts.tolerance,
            use_hist_sd=opts.process_variation_reference == "historicalSd",
            round_pct=True,
        )

        if opts.variance_components_graph:
            vc_chart = _build_var_comp_chart(
                res["graphContrib"],
                res["graphStudyVar"],
                res["graphTol"],
                is_type3=is_type3,
                abbreviate=False,
            )
            report.plot("var_comp_graph", "Components of variation", vc_chart, width=560, height=340)

    # Range chart by operator (omitted for Type 3)
    if opts.r_chart and not opts.type3:
        calc_r = control_chart_calculations(
            wide_mat, "R", rule_list=rule_r, stages=stage_ops, stages_separate_calculation=False, stages_as_runs=False
        )
        ordered_part_lbls = qc_labels_in_stage_order(row_parts, stage_ops)
        report.plot("r_chart_plot", "Range chart by operator", build_control_chart_plot(calc_r, "R"), width=620, height=340)
        _emit_control_chart_table(report, "r_chart_table", calc_r, "R", stage_title=op_label, table_labels=ordered_part_lbls)

    # X-bar chart by operator (omitted for Type 3)
    if opts.x_bar_chart and not opts.type3:
        calc_x = control_chart_calculations(
            wide_mat, "xBar", rule_list=rule_xbar, stages=stage_ops, xbar_sd_type="r", stages_separate_calculation=False, stages_as_runs=False
        )
        ordered_part_lbls = qc_labels_in_stage_order(row_parts, stage_ops)
        report.plot("xbar_chart_plot", "Average chart by operator", build_control_chart_plot(calc_x, "xBar"), width=620, height=340)
        _emit_control_chart_table(report, "xbar_chart_table", calc_x, "xBar", stage_title=op_label, table_labels=ordered_part_lbls)

    # Scatter plot of operators
    if opts.scatter_plot and not opts.type3:
        if n_ops < 2:
            report.callout("scatter_error", "Cannot plot scatterplot for less than 2 operators.", level="error", title="Scatterplot of operator vs operator")
        else:
            op_means_map: dict[str, np.ndarray] = {}
            for o in op_levels:
                oi = op_map[o]
                op_means_map[o] = np.array(
                    [float(np.mean(values[(op_idx == oi) & (part_idx == part_map[p])])) for p in part_levels],
                    dtype=np.float64,
                )
            sc_title = (
                f"Scatterplot of operator {op_levels[0]} vs operator {op_levels[1]}"
                if n_ops == 2
                else "Matrix plot for operators"
            )
            sc_chart = _build_operator_scatter_chart(
                op_means_map,
                op_levels,
                op_label=op_label,
                fit_line=opts.scatter_plot_fit_line,
                origin_line=opts.scatter_plot_origin_line,
            )
            report.plot("operator_scatter", sc_title, sc_chart, width=540, height=440)

    # Measurements by part plot
    if opts.part_measurement_plot:
        p_chart = _build_measurements_by_part_chart(
            part_vals,
            values,
            part_levels,
            part_label=part_label,
            display_all=opts.part_measurement_plot_all_values,
            row_ids=row_ids,
        )
        report.plot("measurements_by_part", "Measurements by part", p_chart, width=560, height=300)

    # Measurements by operator boxplot
    if opts.operator_measurement_plot:
        op_chart = _build_measurements_by_operator_chart(op_vals, values, op_levels, op_label=op_label, is_type3=is_type3)
        report.plot("measurements_by_operator", "Measurements by operator", op_chart, width=480, height=320)

    # Part x operator interaction plot
    if opts.part_by_operator_measurement_plot:
        int_chart = _build_interaction_chart(
            _cell_means_records(), part_levels, op_levels, part_label=part_label, op_label=op_label, is_type3=is_type3
        )
        report.plot("part_operator_interaction", "Part by operator interaction", int_chart, width=560, height=320)

    # Traffic light chart
    if opts.traffic_light_chart:
        tl = _build_traffic_light_chart(
            res["trafficStudy"],
            res["trafficTol"],
            show_study=True,
            show_tol=opts.tolerance,
        )
        report.plot("traffic_light_chart", "Traffic light chart", tl, width=560, height=260 if opts.tolerance else 130)

    return report


# ===========================================================================
# 3. Nested Gauge R&R (Non-Replicable / Destructive) (`msaGaugeRRnonrep`)
# ===========================================================================


class MsaGaugeRRNonRepOptions(_GaugeRRReportMixin):
    """Pydantic options matching `qml/msaGaugeRRnonrep.qml`."""

    tolerance_value: float = Field(default=1.0, alias="toleranceValue")


@jasp.step(cache="auto")
def _compute_nested_gauge_rr(
    values: np.ndarray,
    op_idx: np.ndarray,
    nested_part_idx: np.ndarray,
    n_ops: int,
    n_parts_per_op: int,
    n_rep: int,
    proc_var_ref: str,
    hist_sd: float,
    mult_type: str,
    mult_val: float,
    use_tol: bool,
    tol_val: float,
) -> dict[str, Any]:
    """Exact balanced nested Gauge R&R ANOVA (`y ~ Operator / Part`) & variance components."""
    n_total = len(values)
    grand_mean = float(np.mean(values))

    op_means = np.array([float(np.mean(values[op_idx == o])) for o in range(n_ops)], dtype=np.float64)
    ss_op = float(n_parts_per_op * n_rep * np.sum((op_means - grand_mean) ** 2))
    df_op = n_ops - 1

    ss_part_op = 0.0
    ss_rep = 0.0
    n_nested_parts = n_ops * n_parts_per_op
    for np_i in range(n_nested_parts):
        mask = nested_part_idx == np_i
        cell = values[mask]
        c_mean = float(np.mean(cell))
        o_i = int(op_idx[mask][0])
        ss_part_op += float(n_rep * ((c_mean - op_means[o_i]) ** 2))
        ss_rep += float(np.sum((cell - c_mean) ** 2))

    df_part_op = n_ops * (n_parts_per_op - 1)
    df_rep = n_ops * n_parts_per_op * (n_rep - 1)
    ss_total = ss_op + ss_part_op + ss_rep
    df_total = n_total - 1

    if df_op < 1 or df_part_op < 1 or df_rep < 1:
        return {
            "zeroDf": True,
            "df": [df_op, df_part_op, df_rep, df_total],
        }

    ms_op = ss_op / df_op
    ms_part_op = ss_part_op / df_part_op
    ms_rep = ss_rep / df_rep

    f_op = ms_op / ms_part_op if ms_part_op > 0.0 else float("nan")
    p_op = float(stats.f.sf(f_op, df_op, df_part_op)) if math.isfinite(f_op) else float("nan")
    f_part_op = ms_part_op / ms_rep if ms_rep > 0.0 else float("nan")
    p_part_op = float(stats.f.sf(f_part_op, df_part_op, df_rep)) if math.isfinite(f_part_op) else float("nan")

    var_rep = max(0.0, ms_rep)
    var_reprod = max(0.0, (ms_op - ms_part_op) / (n_parts_per_op * n_rep))
    var_part = max(0.0, (ms_part_op - ms_rep) / n_rep)
    var_gauge = var_rep + var_reprod
    var_total = var_gauge + var_part

    if proc_var_ref == "historicalSd":
        var_part = hist_sd ** 2 - var_gauge
        var_total = hist_sd ** 2

    var_vec = [var_gauge, var_rep, var_reprod, var_part, var_total]
    var_pct = [(v / var_total) * 100.0 if var_total > 0.0 else 0.0 for v in var_vec]

    if proc_var_ref == "historicalSd" and hist_sd >= math.sqrt(max(0.0, var_gauge)):
        sd_vec = [
            math.sqrt(max(0.0, var_gauge)),
            math.sqrt(max(0.0, var_rep)),
            math.sqrt(max(0.0, var_reprod)),
            math.sqrt(max(0.0, hist_sd ** 2 - var_gauge)),
            hist_sd,
        ]
    else:
        sd_vec = [math.sqrt(v) if v >= 0.0 else 0.0 for v in var_vec]

    mult = _study_var_multiplier(mult_type, mult_val)
    study_vec = [s * mult for s in sd_vec]
    max_sv = max(study_vec) if study_vec else 0.0
    pct_sv = [(sv / max_sv) * 100.0 if max_sv > 0.0 else 0.0 for sv in study_vec]
    pct_tol = [(sv / tol_val) * 100.0 if tol_val > 0.0 else float("nan") for sv in study_vec] if use_tol else None

    sd_part_ndc = math.sqrt(var_part) if var_part >= 0.0 else float("nan")
    ndc_val = _ndc(sd_part_ndc, math.sqrt(max(0.0, var_gauge))) if math.isfinite(sd_part_ndc) else None

    return {
        "zeroDf": False,
        "anova": {
            "df": [df_op, df_part_op, df_rep, df_total],
            "ss": [ss_op, ss_part_op, ss_rep, ss_total],
            "ms": [ms_op, ms_part_op, ms_rep, None],
            "f": [f_op, f_part_op, None, None],
            "p": [p_op, p_part_op, None, None],
        },
        "varVec": var_vec,
        "varPct": var_pct,
        "sdVec": sd_vec,
        "studyVec": study_vec,
        "pctStudyVar": pct_sv,
        "pctTol": pct_tol,
        "ndc": ndc_val,
        "studyVarMultiplier": mult,
        "graphContrib": var_pct[:4],
        "graphStudyVar": pct_sv[:4],
        "graphTol": pct_tol[:4] if pct_tol is not None else None,
        "trafficStudy": pct_sv[0] if pct_sv else None,
        "trafficTol": pct_tol[0] if (pct_tol is not None and math.isfinite(pct_tol[0])) else None,
    }


@jasp.analysis("msaGaugeRRnonrep", options_model=MsaGaugeRRNonRepOptions)
def msa_gauge_rr_nonrep(data: jasp.Dataset, opts: MsaGaugeRRNonRepOptions) -> jasp.Report:
    report = jasp.Report()
    wide_fmt = opts.data_format == "wideFormat"
    if wide_fmt:
        meas_cols = list(opts.measurements_wide_format)
        part_col = opts.part_wide_format
        op_col = opts.operator_wide_format
        ready = len(meas_cols) > 1 and bool(op_col) and bool(part_col)
    else:
        meas_cols = [opts.measurement_long_format] if opts.measurement_long_format else []
        part_col = opts.part_long_format
        op_col = opts.operator_long_format
        ready = bool(meas_cols) and bool(op_col) and bool(part_col)

    if not ready:
        return report

    selected = list(meas_cols) + [part_col, op_col]
    view = data.select(selected)
    df = view.to_polars(include_row_id=True)

    part_label = decode_col(data, part_col)
    op_label = decode_col(data, op_col)

    part_raw = col_to_str_list(df[part_col])
    op_raw = col_to_str_list(df[op_col])
    if any(v is None for v in part_raw) or any(v is None for v in op_raw):
        report.callout("error_missing", "Missing values detected in the selected variables.", level="error", title="Gauge r&R - nested")
        return report

    meas_arrays: list[np.ndarray] = []
    for mc in meas_cols:
        arr = col_to_float_array(df[mc])
        has_inf, has_nan = _has_inf_or_missing_numeric(arr)
        if has_inf:
            report.callout("error_inf", f"Infinite values detected in {decode_col(data, mc)}.", level="error", title="Gauge r&R - nested")
            return report
        if has_nan:
            report.callout("error_missing_meas", f"Missing values detected in {decode_col(data, mc)}.", level="error", title="Gauge r&R - nested")
            return report
        meas_arrays.append(arr)

    op_levels = jasp.factor_levels(df[op_col])
    part_levels = jasp.factor_levels(df[part_col])
    row_ids_base = df["__row_id"].to_list()

    if wide_fmt:
        vals_list: list[float] = []
        ops_list: list[str] = []
        parts_list: list[str] = []
        rids_list: list[int] = []
        for arr in meas_arrays:
            vals_list.extend(arr.tolist())
            ops_list.extend(op_raw)  # type: ignore[arg-type]
            parts_list.extend(part_raw)  # type: ignore[arg-type]
            rids_list.extend(int(r) for r in row_ids_base)
        values = np.asarray(vals_list, dtype=np.float64)
        op_vals = ops_list
        part_vals = parts_list
        row_ids = rids_list
    else:
        values = meas_arrays[0]
        op_vals = [str(v) for v in op_raw]
        part_vals = [str(v) for v in part_raw]
        row_ids = [int(r) for r in row_ids_base]

    # Check nested design (parts nested in operators; labels may be reused across operators)
    cell_counts: dict[tuple[str, str], int] = {}
    parts_per_op_map: dict[str, list[str]] = {o: [] for o in op_levels}
    for o, p in zip(op_vals, part_vals):
        key = (o, p)
        if key not in cell_counts:
            cell_counts[key] = 0
            parts_per_op_map[o].append(p)
        cell_counts[key] += 1

    # Preserve factor ordering of parts within each operator
    part_rank = {p: i for i, p in enumerate(part_levels)}
    for o in op_levels:
        parts_per_op_map[o].sort(key=lambda p: part_rank.get(p, 0))

    n_ops = len(op_levels)
    if n_ops < 2:
        report.callout(
            "nested_design_error",
            "At least 2 operators are required. The operator variable has only one level.",
            level="error",
            title="Gauge r&R - nested",
        )
        return report

    reps_list = list(cell_counts.values())
    if not all(r == reps_list[0] for r in reps_list):
        report.callout(
            "nested_design_error",
            "Unbalanced design. Some parts have more repeated measurements than others.",
            level="error",
            title="Gauge r&R - nested",
        )
        return report

    parts_counts = [len(parts_per_op_map[o]) for o in op_levels]
    if not all(c == parts_counts[0] for c in parts_counts):
        report.callout(
            "nested_design_error",
            "Unbalanced design. Some operators measured more parts than others.",
            level="error",
            title="Gauge r&R - nested",
        )
        return report

    n_parts_per_op = parts_counts[0]
    n_rep = reps_list[0]

    op_map = {o: i for i, o in enumerate(op_levels)}
    nested_cell_map: dict[tuple[str, str], int] = {}
    idx_counter = 0
    for o in op_levels:
        for p in parts_per_op_map[o]:
            nested_cell_map[(o, p)] = idx_counter
            idx_counter += 1

    op_idx = np.array([op_map[o] for o in op_vals], dtype=np.int64)
    nested_part_idx = np.array([nested_cell_map[(o, p)] for o, p in zip(op_vals, part_vals)], dtype=np.int64)

    res = _compute_nested_gauge_rr(
        values,
        op_idx,
        nested_part_idx,
        n_ops,
        n_parts_per_op,
        n_rep,
        opts.process_variation_reference,
        float(opts.historical_sd_value),
        opts.study_variance_multiplier_type,
        float(opts.study_variance_multiplier_value),
        bool(opts.tolerance),
        float(opts.tolerance_value),
    )

    anova_sources = [op_label, f"{part_label}({op_label})", "Repeatability", "Total"]
    if res["zeroDf"]:
        zero_srcs = [s for s, d in zip(anova_sources, res["df"]) if d < 1]
        report.callout(
            "nested_zero_df",
            f"No degrees of freedom for {', '.join(zero_srcs)}.",
            level="error",
            title="Gauge r&R (nested)",
        )
        return report

    vc_sources = ["Total gauge r&R", "Repeatability", "Reproducibility", "Part-To-part", "Total variation"]

    # Wide matrix for R/Xbar charts (ordered by operator, then that operator's parts)
    cells_vals: dict[tuple[str, str], list[float]] = {}
    for o, p, v in zip(op_vals, part_vals, values):
        cells_vals.setdefault((o, p), []).append(float(v))
    wide_rows: list[list[float]] = []
    stage_ops: list[str] = []
    row_parts: list[str] = []
    for o in op_levels:
        for p in parts_per_op_map[o]:
            wide_rows.append(cells_vals[(o, p)])
            stage_ops.append(o)
            row_parts.append(p)
    wide_mat = np.asarray(wide_rows, dtype=np.float64)
    rule_xbar = get_rule_list_subgroup_charts(opts, chart_type="xBar")
    rule_r = get_rule_list_subgroup_charts(opts, chart_type="R")

    # --- Report mode ---
    if opts.report:
        has_any = any(
            [
                opts.report_meta_data,
                opts.report_gauge_table,
                opts.report_variation_components,
                opts.report_r_chart_by_operator,
                opts.report_measurements_by_operator_plot,
                opts.report_average_chart_by_operator,
                opts.report_traffic_light_chart,
            ]
        )
        if not has_any:
            report.callout("report_error", "No report components selected.", level="error", title="Gauge r&R (non-replicable) report")
            return report

        md = _format_report_metadata_markdown(opts, "Gauge r&R (non-replicable) report")
        if md:
            report.text("report_metadata", md, title="Gauge r&R (non-replicable) report")
        if opts.report_gauge_table:
            _emit_gauge_rr_eval_table(
                report,
                "report_gauge_evaluation",
                res,
                vc_sources,
                use_tol=opts.tolerance,
                use_hist_sd=False,
                round_pct=False,
            )
        if opts.report_variation_components:
            vc_chart = _build_var_comp_chart(
                res["graphContrib"],
                res["graphStudyVar"],
                res["graphTol"],
                is_type3=False,
                abbreviate=True,
            )
            report.plot("report_var_comp", "Components of variation", vc_chart, width=560, height=320)
        if opts.report_r_chart_by_operator:
            calc_r = control_chart_calculations(
                wide_mat, "R", rule_list=rule_r, stages=stage_ops, stages_separate_calculation=False, stages_as_runs=False
            )
            report.plot("report_r_chart", "Range chart by operator", build_control_chart_plot(calc_r, "R"), width=620, height=320)
        if opts.report_measurements_by_operator_plot:
            op_chart = _build_measurements_by_operator_chart(op_vals, values, op_levels, op_label=op_label)
            report.plot("report_by_operator", "Measurements by operator", op_chart, width=440, height=300)
        if opts.report_average_chart_by_operator:
            calc_x = control_chart_calculations(
                wide_mat, "xBar", rule_list=rule_xbar, stages=stage_ops, xbar_sd_type="r", stages_separate_calculation=False, stages_as_runs=False
            )
            report.plot("report_xbar_chart", "Average chart by operator", build_control_chart_plot(calc_x, "xBar"), width=620, height=320)
        if opts.report_traffic_light_chart:
            tl = _build_traffic_light_chart(res["trafficStudy"], res["trafficTol"], show_study=True, show_tol=opts.tolerance)
            report.plot("report_traffic_light", "Traffic light chart", tl, width=560, height=260 if opts.tolerance else 130)
        return report

    # --- Standard mode ---
    if opts.anova:
        an = res["anova"]
        report.table(
            "nested_anova",
            "Gauge r&R (nested)",
            columns=[
                jasp.TableColumn(key="sources", label="Source", type="string"),
                jasp.TableColumn(key="DF", label="df", type="int"),
                jasp.TableColumn(key="SS", label="Sum of squares", type="number"),
                jasp.TableColumn(key="MS", label="Mean square", type="number"),
                jasp.TableColumn(key="F_value", label="F", type="number"),
                jasp.TableColumn(key="p_value", label="p", type="pvalue"),
            ],
            rows=[
                {
                    "sources": src,
                    "DF": int(an["df"][i]),
                    "SS": safe_float(an["ss"][i]),
                    "MS": safe_float(an["ms"][i]),
                    "F_value": safe_float(an["f"][i]),
                    "p_value": safe_float(an["p"][i]),
                }
                for i, src in enumerate(anova_sources)
            ],
        )

        report.table(
            "variance_components",
            "Variance components",
            columns=[
                jasp.TableColumn(key="sources", label="Source", type="string"),
                jasp.TableColumn(key="Var", label="Variation", type="number"),
                jasp.TableColumn(key="percentVar", label="% Contribution", type="number"),
            ],
            rows=[
                {
                    "sources": src,
                    "Var": safe_float(res["varVec"][i]),
                    "percentVar": safe_float(res["varPct"][i]),
                }
                for i, src in enumerate(vc_sources)
            ],
        )

        _emit_gauge_rr_eval_table(
            report,
            "gauge_evaluation",
            res,
            vc_sources,
            use_tol=opts.tolerance,
            use_hist_sd=False,
            round_pct=False,
        )

        if opts.variance_components_graph:
            vc_chart = _build_var_comp_chart(
                res["graphContrib"],
                res["graphStudyVar"],
                res["graphTol"],
                is_type3=False,
                abbreviate=False,
            )
            report.plot("var_comp_graph", "Components of variation", vc_chart, width=560, height=340)

    if opts.r_chart:
        calc_r = control_chart_calculations(
            wide_mat, "R", rule_list=rule_r, stages=stage_ops, stages_separate_calculation=False, stages_as_runs=False
        )
        ordered_part_lbls = qc_labels_in_stage_order(row_parts, stage_ops)
        report.plot("r_chart_plot", "Range chart by operator", build_control_chart_plot(calc_r, "R"), width=620, height=340)
        _emit_control_chart_table(report, "r_chart_table", calc_r, "R", stage_title=op_label, table_labels=ordered_part_lbls)

    if opts.x_bar_chart:
        calc_x = control_chart_calculations(
            wide_mat, "xBar", rule_list=rule_xbar, stages=stage_ops, xbar_sd_type="r", stages_separate_calculation=False, stages_as_runs=False
        )
        ordered_part_lbls = qc_labels_in_stage_order(row_parts, stage_ops)
        report.plot("xbar_chart_plot", "Average chart by operator", build_control_chart_plot(calc_x, "xBar"), width=620, height=340)
        _emit_control_chart_table(report, "xbar_chart_table", calc_x, "xBar", stage_title=op_label, table_labels=ordered_part_lbls)

    if opts.part_measurement_plot:
        for idx_o, o in enumerate(op_levels):
            mask_o = [ov == o for ov in op_vals]
            p_sub = [pv for pv, m in zip(part_vals, mask_o) if m]
            v_sub = values[np.asarray(mask_o, dtype=bool)]
            r_sub = [rid for rid, m in zip(row_ids, mask_o) if m]
            chart_o = _build_measurements_by_part_chart(
                p_sub,
                v_sub,
                parts_per_op_map[o],
                part_label=part_label,
                display_all=opts.part_measurement_plot_all_values,
                row_ids=r_sub,
                width=520,
                height=280,
            )
            node_id = slug(f"part_by_operator_{idx_o}_{o}")
            report.plot(node_id, f"Operator {o}", chart_o, width=520, height=280)

    if opts.operator_measurement_plot:
        op_chart = _build_measurements_by_operator_chart(op_vals, values, op_levels, op_label=op_label)
        report.plot("measurements_by_operator", "Measurements by operator", op_chart, width=480, height=320)

    if opts.traffic_light_chart:
        tl = _build_traffic_light_chart(
            res["trafficStudy"],
            res["trafficTol"],
            show_study=True,
            show_tol=opts.tolerance,
        )
        report.plot("traffic_light_chart", "Traffic light chart", tl, width=560, height=260 if opts.tolerance else 130)

    return report


# ===========================================================================
# 4. Type 4 Gauge Linearity & Bias (`msaGaugeLinearity`)
# ===========================================================================


class MsaGaugeLinearityOptions(BaseModel):
    """Pydantic options matching `qml/msaGaugeLinearity.qml`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    part: str = Field(default="", alias="part")
    measurement: str = Field(default="", alias="measurement")
    standard: str = Field(default="", alias="standard")

    linearity_table: bool = Field(default=True, alias="linearityTable")
    bias_table: bool = Field(default=True, alias="biasTable")
    linearity_and_bias_plot: bool = Field(default=True, alias="linearityAndBiasPlot")

    manual_process_variation: bool = Field(default=False, alias="manualProcessVariation")
    manual_process_variation_value: float = Field(default=1.0, alias="manualProcessVariationValue")
    percent_process_variation_plot: bool = Field(default=False, alias="percentProcessVariationPlot")

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_qml(dict(data))
        for k in ("part", "measurement", "standard"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "manualProcessVariationValue" in out:
            out["manualProcessVariationValue"] = coerce_float(out["manualProcessVariationValue"], 1.0)
        return out


@jasp.step(cache="auto")
def _compute_gauge_linearity(
    parts: tuple[str, ...],
    part_order: tuple[str, ...],
    measurements: np.ndarray,
    standards: np.ndarray,
    use_pv: bool,
    pv_val: float,
) -> dict[str, Any]:
    """Compute per-part bias, pooled-repeatability total bias p-value, and OLS linearity regression."""
    raw_biases = measurements - standards
    n_total = len(measurements)

    part_rows: list[dict[str, Any]] = []
    n_vec: list[int] = []
    var_vec: list[float] = []
    refs_seen: list[float] = []

    for p in part_order:
        mask = np.array([pv == p for pv in parts], dtype=bool)
        y_p = measurements[mask]
        s_p = standards[mask]
        ref_p = float(s_p[0])
        mean_p = float(np.mean(y_p))
        bias_p = mean_p - ref_p
        p_val = float(stats.ttest_1samp(y_p - ref_p, 0.0).pvalue)
        v_p = float(np.var(y_p, ddof=1))
        n_vec.append(len(y_p))
        var_vec.append(v_p)
        refs_seen.append(ref_p)
        row: dict[str, Any] = {
            "part": p,
            "referenceValue": ref_p,
            "observedMean": mean_p,
            "bias": bias_p,
            "pvalue": p_val,
        }
        if use_pv and pv_val > 0.0:
            row["percentBias"] = abs(bias_p) / pv_val * 100.0
        part_rows.append(row)

    # Total bias tested against pooled within-part SD (repeatability), df = N - n_parts (AIAG / Minitab)
    mean_bias = float(np.mean(raw_biases))
    pooled_df = int(sum(ni - 1 for ni in n_vec))
    pooled_sd = math.sqrt(sum((ni - 1) * vi for ni, vi in zip(n_vec, var_vec)) / pooled_df)
    total_t = mean_bias / (pooled_sd / math.sqrt(sum(n_vec)))
    total_p = float(2.0 * stats.t.sf(abs(total_t), pooled_df))
    total_pct_bias = (abs(mean_bias) / pv_val * 100.0) if (use_pv and pv_val > 0.0) else None

    total_row: dict[str, Any] = {
        "part": "Total",
        "referenceValue": None,
        "observedMean": None,
        "bias": mean_bias,
        "pvalue": total_p,
    }
    if use_pv and pv_val > 0.0:
        total_row["percentBias"] = total_pct_bias

    # OLS linearity regression (Bias ~ Ref) with R-matching numerical rank check (tol = 1e-7)
    unique_refs = np.unique(standards)
    regression_error: str | None = None
    reg_res: dict[str, Any] | None = None

    if len(unique_refs) < 2:
        regression_error = "Linearity requires at least 2 different reference values."
    else:
        ref_mean = float(np.mean(standards))
        dx = standards - ref_mean
        norm_dx = float(np.linalg.norm(dx))
        norm_x = float(np.linalg.norm(standards))
        if norm_dx <= 1e-7 * max(norm_x, 1.0) or n_total <= 2:
            regression_error = "The linearity slope could not be estimated from the reference values."
        else:
            sxx = float(np.dot(dx, dx))
            dy = raw_biases - mean_bias
            slope = float(np.dot(dx, dy) / sxx)
            intercept = mean_bias - slope * ref_mean
            fitted = intercept + slope * standards
            resid = raw_biases - fitted
            df_res = n_total - 2
            sse = float(np.dot(resid, resid))
            sst = float(np.dot(dy, dy))
            sigma_reg = math.sqrt(sse / df_res)
            rsq = (1.0 - sse / sst) if sst > 0.0 else 1.0
            se_slope = sigma_reg / math.sqrt(sxx)
            se_int = sigma_reg * math.sqrt(1.0 / n_total + (ref_mean ** 2) / sxx)
            t_int = intercept / se_int if se_int > 0.0 else float("nan")
            t_slope = slope / se_slope if se_slope > 0.0 else float("nan")
            p_int = float(2.0 * stats.t.sf(abs(t_int), df_res)) if math.isfinite(t_int) else float("nan")
            p_slope = float(2.0 * stats.t.sf(abs(t_slope), df_res)) if math.isfinite(t_slope) else float("nan")
            sign_ch = "+" if slope > 0.0 else "-"
            eq_str = f"Bias = {intercept:.2f} {sign_ch} {abs(slope):.2f} * Reference value"

            # Confidence band grid for Bias & Linearity plot
            x_grid = np.linspace(float(np.min(standards)), float(np.max(standards)), 100)
            y_hat_grid = intercept + slope * x_grid
            se_grid = sigma_reg * np.sqrt(1.0 / n_total + ((x_grid - ref_mean) ** 2) / sxx)
            t_crit = float(stats.t.ppf(0.975, df_res))
            ci_lo = y_hat_grid - t_crit * se_grid
            ci_hi = y_hat_grid + t_crit * se_grid

            lin_val = abs(slope) * pv_val if (use_pv and pv_val > 0.0) else None
            pct_lin = (lin_val / pv_val * 100.0) if (lin_val is not None and pv_val > 0.0) else None

            reg_res = {
                "intercept": intercept,
                "slope": slope,
                "seIntercept": se_int,
                "seSlope": se_slope,
                "tIntercept": t_int,
                "tSlope": t_slope,
                "pIntercept": p_int,
                "pSlope": p_slope,
                "S": sigma_reg,
                "rsq": rsq,
                "equation": eq_str,
                "linearity": lin_val,
                "percentLin": pct_lin,
                "gridX": x_grid.tolist(),
                "gridY": y_hat_grid.tolist(),
                "gridLo": ci_lo.tolist(),
                "gridHi": ci_hi.tolist(),
            }

    return {
        "biasRows": part_rows + [total_row],
        "meanBiasRows": [{"Ref": r["referenceValue"], "meanBias": r["bias"]} for r in part_rows],
        "rawRefs": standards.tolist(),
        "rawBiases": raw_biases.tolist(),
        "totalPercentBias": total_pct_bias,
        "linearityEstimable": regression_error is None,
        "regressionError": regression_error,
        "regression": reg_res,
    }


def _build_linearity_bias_plot(res: dict[str, Any], row_ids: list[int]) -> alt.LayerChart:
    raw_refs = res["rawRefs"]
    raw_biases = res["rawBiases"]
    mean_rows = res["meanBiasRows"]
    reg = res["regression"]

    y_needed: list[float] = [0.0] + raw_biases
    if reg is not None:
        y_needed.extend(reg["gridLo"])
        y_needed.extend(reg["gridHi"])

    y_lo_default = min(raw_biases)
    y_hi_default = max(raw_biases) * 2.0
    if min(y_needed) < y_lo_default or max(y_needed) > y_hi_default or y_hi_default <= y_lo_default:
        ymin, ymax = min(y_needed), max(y_needed)
        pad = (ymax - ymin) * 0.08 if ymax > ymin else 0.5
        y_domain = [ymin - pad, ymax + pad]
    else:
        y_domain = [y_lo_default, y_hi_default]

    x_min, x_max = min(raw_refs), max(raw_refs)
    x_pad = (x_max - x_min) * 0.08 if x_max > x_min else 1.0
    x_domain = [x_min - x_pad, x_max + x_pad]

    x_scale = alt.Scale(domain=x_domain)
    y_scale = alt.Scale(domain=y_domain)

    layers: list[alt.Chart] = [
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color="#888888", strokeDash=[5, 4], strokeWidth=1.2, clip=True)
        .encode(y=alt.Y("y:Q", title="Bias", scale=y_scale))
    ]

    if reg is not None:
        df_fit = pl.DataFrame(
            {"Ref": reg["gridX"], "fit": reg["gridY"], "lo": reg["gridLo"], "hi": reg["gridHi"]}
        )
        layers.append(
            alt.Chart(df_fit)
            .mark_area(color="#d62728", opacity=0.18, clip=True)
            .encode(
                x=alt.X("Ref:Q", title="Reference", scale=x_scale),
                y=alt.Y("lo:Q", title="Bias", scale=y_scale),
                y2="hi:Q",
            )
        )
        layers.append(
            alt.Chart(df_fit)
            .mark_line(color="#d62728", strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("Ref:Q", title="Reference", scale=x_scale),
                y=alt.Y("fit:Q", title="Bias", scale=y_scale),
            )
        )

    df_raw = pl.DataFrame({"Ref": raw_refs, "Bias": raw_biases, "_row_id": row_ids})
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    layers.append(
        alt.Chart(df_raw)
        .mark_point(shape="cross", size=70, strokeWidth=1.8, color="#333333", clip=True)
        .encode(
            x=alt.X("Ref:Q", title="Reference", scale=x_scale),
            y=alt.Y("Bias:Q", title="Bias", scale=y_scale),
            opacity=alt.condition(sel, alt.value(0.85), alt.value(0.25)),
            tooltip=[
                alt.Tooltip("Ref:Q", title="Reference", format=".4g"),
                alt.Tooltip("Bias:Q", title="Bias", format=".4g"),
            ],
        )
        .add_params(sel)
    )

    df_means = pl.DataFrame(mean_rows)
    layers.append(
        alt.Chart(df_means)
        .mark_point(filled=True, fill="#d62728", stroke="#111111", strokeWidth=1.2, size=90, clip=True)
        .encode(
            x=alt.X("Ref:Q", title="Reference", scale=x_scale),
            y=alt.Y("meanBias:Q", title="Bias", scale=y_scale),
            tooltip=[
                alt.Tooltip("Ref:Q", title="Reference", format=".4g"),
                alt.Tooltip("meanBias:Q", title="Mean bias", format=".4g"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=500, height=380)


def _build_percent_pv_plot(res: dict[str, Any]) -> alt.Chart:
    rows: list[dict[str, Any]] = []
    if res["linearityEstimable"] and res["regression"] is not None and res["regression"]["percentLin"] is not None:
        rows.append({"Source": "Linearity", "Percent": float(res["regression"]["percentLin"])})
    if res["totalPercentBias"] is not None:
        rows.append({"Source": "Bias", "Percent": float(res["totalPercentBias"])})
    df_pv = pl.DataFrame(rows)
    return (
        alt.Chart(df_pv)
        .mark_bar(color="#9e9e9e", stroke="#222222", strokeWidth=1.0, width=60, clip=True)
        .encode(
            x=alt.X("Source:N", title="", sort=["Linearity", "Bias"]),
            y=alt.Y("Percent:Q", title="Percent"),
            tooltip=[
                alt.Tooltip("Source:N", title="Source"),
                alt.Tooltip("Percent:Q", title="Percent", format=".2f"),
            ],
        )
        .properties(width=420, height=340)
    )


@jasp.analysis("msaGaugeLinearity", options_model=MsaGaugeLinearityOptions)
def msa_gauge_linearity(data: jasp.Dataset, opts: MsaGaugeLinearityOptions) -> jasp.Report:
    report = jasp.Report()
    if not opts.part or not opts.measurement or not opts.standard:
        return report

    view = data.select([opts.part, opts.measurement, opts.standard])
    df = view.to_polars(include_row_id=True)
    meas_label = decode_col(data, opts.measurement)

    part_raw = col_to_str_list(df[opts.part])
    meas_raw = col_to_float_array(df[opts.measurement])
    std_raw = col_to_float_array(df[opts.standard])
    row_ids_raw = df["__row_id"].to_list()

    if np.any(np.isinf(meas_raw)) or np.any(np.isinf(std_raw)):
        report.callout("error_inf", "Infinite values detected in measurement or standard.", level="error", title="Linearity and bias")
        return report

    # Listwise NA exclusion
    keep = [
        i
        for i in range(df.height)
        if part_raw[i] is not None and math.isfinite(meas_raw[i]) and math.isfinite(std_raw[i])
    ]
    parts_clean = [str(part_raw[i]) for i in keep]
    meas_clean = np.array([meas_raw[i] for i in keep], dtype=np.float64)
    std_clean = np.array([std_raw[i] for i in keep], dtype=np.float64)
    row_ids = [int(row_ids_raw[i]) for i in keep]

    if len(meas_clean) < 2:
        report.callout(
            "linearity_error",
            f"t-test requires more than 1 measurement. {len(meas_clean)} valid measurement(s) detected in {meas_label}.",
            level="error",
            title="Regression model",
        )
        return report

    # Preserve factor ordering for parts present after listwise exclusion
    obs_part_set = set(parts_clean)
    part_order = [p for p in jasp.factor_levels(df[opts.part]) if p in obs_part_set]
    if not part_order:
        seen_p: list[str] = []
        for p in parts_clean:
            if p not in seen_p:
                seen_p.append(p)
        part_order = seen_p

    # Check 1-to-1 reference value per unique part
    unique_refs = np.unique(std_clean)
    refs_per_part = {
        p: np.unique(std_clean[np.array([pv == p for pv in parts_clean], dtype=bool)])
        for p in part_order
    }
    if len(unique_refs) != len(part_order) or any(len(v) != 1 for v in refs_per_part.values()):
        report.callout(
            "linearity_error",
            f"Every unique part must have one corresponding reference value. {len(unique_refs)} reference values were found for {len(part_order)} unique parts.",
            level="error",
            title="Regression model",
        )
        return report

    # At least 2 measurements per part
    single_parts = [p for p in part_order if sum(1 for pv in parts_clean if pv == p) < 2]
    if single_parts:
        report.callout(
            "linearity_error",
            f"t-test requires more than 1 measurement per part. Less than 2 valid measurement(s) detected in Part(s) {', '.join(single_parts)}.",
            level="error",
            title="Regression model",
        )
        return report

    # Non-zero variance per part
    no_var_parts = [
        p
        for p in part_order
        if float(np.var(meas_clean[np.array([pv == p for pv in parts_clean], dtype=bool)], ddof=1)) == 0.0
    ]
    if no_var_parts:
        report.callout(
            "linearity_error",
            f"t-test not possible. No variance detected in Part(s) {', '.join(no_var_parts)}.",
            level="error",
            title="Regression model",
        )
        return report

    res = _compute_gauge_linearity(
        tuple(parts_clean),
        tuple(part_order),
        meas_clean,
        std_clean,
        bool(opts.manual_process_variation),
        float(opts.manual_process_variation_value),
    )

    # 1. Gauge bias table
    if opts.bias_table:
        bias_cols = [
            jasp.TableColumn(key="part", label="Part", type="string"),
            jasp.TableColumn(key="referenceValue", label="Reference value", type="number"),
            jasp.TableColumn(key="observedMean", label="Observed mean", type="number"),
            jasp.TableColumn(key="bias", label="Mean bias", type="number"),
            jasp.TableColumn(key="pvalue", label="p-value", type="pvalue"),
        ]
        if opts.manual_process_variation:
            bias_cols.append(jasp.TableColumn(key="percentBias", label="Percent bias", type="number"))
        report.table("gauge_bias", "Gauge bias", columns=bias_cols, rows=res["biasRows"])

    # 2. Linearity tables
    if opts.linearity_table:
        if not res["linearityEstimable"] or res["regression"] is None:
            report.callout(
                "regression_model_error",
                str(res["regressionError"]),
                level="error",
                title="Regression model",
            )
        else:
            reg = res["regression"]
            report.table(
                "regression_model",
                "Regression model",
                columns=[
                    jasp.TableColumn(key="predictor", label="Predictor", type="string"),
                    jasp.TableColumn(key="coefficient", label="Coefficient", type="number"),
                    jasp.TableColumn(key="SEcoefficient", label="Std. error", type="number"),
                    jasp.TableColumn(key="Tvalues", label="t-value", type="number"),
                    jasp.TableColumn(key="pvalue", label="p-value", type="pvalue"),
                ],
                rows=[
                    {
                        "predictor": "Intercept",
                        "coefficient": safe_float(reg["intercept"]),
                        "SEcoefficient": safe_float(reg["seIntercept"]),
                        "Tvalues": safe_float(reg["tIntercept"]),
                        "pvalue": safe_float(reg["pIntercept"]),
                    },
                    {
                        "predictor": "Slope",
                        "coefficient": safe_float(reg["slope"]),
                        "SEcoefficient": safe_float(reg["seSlope"]),
                        "Tvalues": safe_float(reg["tSlope"]),
                        "pvalue": safe_float(reg["pSlope"]),
                    },
                ],
            )
            report.table(
                "regression_equation",
                "Regression equation",
                columns=[jasp.TableColumn(key="formula", label="", type="string")],
                rows=[{"formula": reg["equation"]}],
            )
            lin_cols = [
                jasp.TableColumn(key="S", label="Std. error", type="number"),
                jasp.TableColumn(key="rsq", label="R²", type="number"),
            ]
            lin_row: dict[str, Any] = {
                "S": safe_float(reg["S"]),
                "rsq": safe_float(reg["rsq"]),
            }
            if opts.manual_process_variation:
                lin_cols.append(jasp.TableColumn(key="linearity", label="Linearity", type="number"))
                lin_cols.append(jasp.TableColumn(key="percentLin", label="% Linearity", type="number"))
                lin_row["linearity"] = safe_float(reg["linearity"])
                lin_row["percentLin"] = safe_float(reg["percentLin"])
            report.table("gauge_linearity", "Gauge linearity", columns=lin_cols, rows=[lin_row])

    # 3. Bias and linearity plot
    if opts.linearity_and_bias_plot:
        report.plot("bias_and_linearity_plot", "Bias and linearity", _build_linearity_bias_plot(res, row_ids), width=500, height=380)

    # 4. Percent process variation plot
    if opts.percent_process_variation_plot and opts.manual_process_variation:
        report.plot("percent_process_variation_plot", "Percentage process variation graph", _build_percent_pv_plot(res), width=420, height=340)

    return report


# ===========================================================================
# 5. Attribute Agreement Analysis (`msaAttribute`)
# ===========================================================================


def _extract_qml_types(raw_dict: dict[str, Any], key: str) -> list[str]:
    """Extract `types` metadata from either `{value, types}` dict or `<key>.types` sibling key."""
    val = raw_dict.get(key)
    if isinstance(val, dict) and "types" in val:
        t = val["types"]
        if isinstance(t, list):
            return [str(x) for x in t]
        if t:
            return [str(t)]
    sib = raw_dict.get(f"{key}.types")
    if isinstance(sib, list):
        return [str(x) for x in sib]
    if isinstance(sib, str) and sib:
        return [sib]
    return []


class MsaAttributeOptions(BaseModel):
    """Pydantic options matching `qml/msaAttribute.qml`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    data_format: str = Field(default="longFormat", alias="dataFormat")
    measurement_long_format: str = Field(default="", alias="measurementLongFormat")
    operator_long_format: str = Field(default="", alias="operatorLongFormat")
    part_long_format: str = Field(default="", alias="partLongFormat")
    standard_long_format: str = Field(default="", alias="standardLongFormat")

    measurements_wide_format: list[str] = Field(default_factory=list, alias="measurementsWideFormat")
    operator_wide_format: str = Field(default="", alias="operatorWideFormat")
    part_wide_format: str = Field(default="", alias="partWideFormat")
    standard_wide_format: str = Field(default="", alias="standardWideFormat")

    positive_reference: str = Field(default="", alias="positiveReference")
    positive_reference_category: str = Field(default="accept", alias="positiveReferenceCategory")
    cohens_kappa: bool = Field(default=False, alias="cohensKappa")
    fleiss_kappa: bool = Field(default=False, alias="fleissKappa")
    kendalls_tau: bool = Field(default=False, alias="kendallsTau")

    # Internal type metadata captured before QML unwrapping
    measurement_long_types: list[str] = Field(default_factory=list)
    measurements_wide_types: list[str] = Field(default_factory=list)
    standard_long_types: list[str] = Field(default_factory=list)
    standard_wide_types: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        raw = dict(data)
        m_long_t = _extract_qml_types(raw, "measurementLongFormat")
        m_wide_t = _extract_qml_types(raw, "measurementsWideFormat")
        s_long_t = _extract_qml_types(raw, "standardLongFormat")
        s_wide_t = _extract_qml_types(raw, "standardWideFormat")

        out = unwrap_qml(raw)
        for k in (
            "measurementLongFormat",
            "operatorLongFormat",
            "partLongFormat",
            "standardLongFormat",
            "operatorWideFormat",
            "partWideFormat",
            "standardWideFormat",
            "positiveReference",
        ):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "measurementsWideFormat" in out:
            out["measurementsWideFormat"] = coerce_str_list(out["measurementsWideFormat"])

        if m_long_t:
            out["measurement_long_types"] = m_long_t
        if m_wide_t:
            out["measurements_wide_types"] = m_wide_t
        if s_long_t:
            out["standard_long_types"] = s_long_t
        if s_wide_t:
            out["standard_wide_types"] = s_wide_t
        return out


def _aaa_ci_single(m: int, n: int) -> tuple[float | None, float | None]:
    """Exact 95% Clopper-Pearson confidence interval (percent, rounded to 3 decimals)."""
    if n <= 0 or m < 0 or m > n:
        return None, None
    lo = 0.0 if m == 0 else float(stats.beta.ppf(0.025, m, n - m + 1))
    hi = 1.0 if m == n else float(stats.beta.ppf(0.975, m + 1, n - m))
    return round(lo * 100.0, 3), round(hi * 100.0, 3)


def _canonical_rating_str(val: Any) -> str:
    """Canonical string for categorical comparison (integer-valued floats normalized to int string)."""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isfinite(f) and f == math.trunc(f):
            return str(int(f))
        return repr(f)
    s = str(val).strip()
    try:
        f = float(s)
        if math.isfinite(f) and f == math.trunc(f) and ("." in s or "e" in s.lower()):
            return str(int(f))
    except ValueError:
        pass
    return s


def _try_parse_numeric_col(series: pl.Series) -> np.ndarray | None:
    """Convert numeric or all-numeric string/factor series to float64; return None if non-numeric text exists."""
    if series.dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8, pl.UInt64, pl.UInt32, pl.UInt16, pl.UInt8):
        return series.cast(pl.Float64).to_numpy(writable=False).astype(np.float64, copy=True)
    raw = series.cast(pl.Utf8).to_list()
    out = np.empty(len(raw), dtype=np.float64)
    for i, v in enumerate(raw):
        if v is None:
            out[i] = np.nan
            continue
        try:
            out[i] = float(str(v).strip())
        except ValueError:
            return None
    return out


def _ordinal_scale_merge(level_lists: list[list[str] | None]) -> list[str] | None:
    """Topological merge of ordinal column levels (exact mirror of `.msaAttributeOrdinalScale`)."""
    if not level_lists or any(lv is None for lv in level_lists):
        return None
    valid_lists: list[list[str]] = [lv for lv in level_lists if lv is not None]
    remaining: list[str] = []
    seen_r: set[str] = set()
    edges: list[tuple[str, str]] = []
    for lv in valid_lists:
        for item in lv:
            if item not in seen_r:
                seen_r.add(item)
                remaining.append(item)
        for a, b in zip(lv[:-1], lv[1:]):
            edges.append((a, b))

    scale: list[str] = []
    while remaining:
        to_set = {b for _, b in edges}
        first = [x for x in remaining if x not in to_set]
        if len(first) != 1:
            return None
        chosen = first[0]
        scale.append(chosen)
        remaining.remove(chosen)
        edges = [(a, b) for a, b in edges if a != chosen]
    return scale


def _fleiss_kappa_matrix(str_mat: list[list[str]]) -> float | None:
    """Exact Fleiss' kappa across `k >= 2` columns of categorical ratings (`N` subjects x `k` raters)."""
    n = len(str_mat)
    if n == 0:
        return None
    k = len(str_mat[0])
    if k < 2:
        return None
    cats = sorted({v for row in str_mat for v in row})
    c_idx = {c: j for j, c in enumerate(cats)}
    counts = np.zeros((n, len(cats)), dtype=np.float64)
    for i, row in enumerate(str_mat):
        for v in row:
            counts[i, c_idx[v]] += 1.0
    p_i = (np.sum(counts ** 2, axis=1) - k) / (k * (k - 1.0))
    p_bar = float(np.mean(p_i))
    p_j = np.sum(counts, axis=0) / (n * k)
    p_e = float(np.sum(p_j ** 2))
    denom = 1.0 - p_e
    if denom == 0.0:
        return None
    return (p_bar - p_e) / denom


def _cohens_kappa_vectors(y1: list[str], y2: list[str]) -> float | None:
    """Exact unweighted Cohen's kappa (matching `psych::cohen.kappa`)."""
    n = len(y1)
    if n == 0 or len(y2) != n:
        return None
    cats = sorted(set(y1) | set(y2))
    c_idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)), dtype=np.float64)
    for a, b in zip(y1, y2):
        m[c_idx[a], c_idx[b]] += 1.0
    p_o = float(np.trace(m)) / n
    row_sums = np.sum(m, axis=1) / n
    col_sums = np.sum(m, axis=0) / n
    p_e = float(np.dot(row_sums, col_sums))
    denom = 1.0 - p_e
    if denom == 0.0:
        return None
    return (p_o - p_e) / denom


def _all_trial_pairs_cor(mat1: np.ndarray, mat2: np.ndarray) -> float | None:
    """Pearson correlation pairing every trial of appraiser 1 with every trial of appraiser 2 per part."""
    p_n, m1 = mat1.shape
    _, m2 = mat2.shape
    xs = np.repeat(mat1, m2, axis=1).ravel()
    ys = np.tile(mat2, (1, m1)).ravel()
    sx = float(np.std(xs))
    sy = float(np.std(ys))
    if sx == 0.0 or sy == 0.0:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def _kendall_tau_between(x: np.ndarray, y: np.ndarray) -> float | None:
    """Exact Kendall's tau-b between two `(P, m)` rating matrices over all same-part trial combinations."""
    p_n, mx = x.shape
    _, my = y.shape

    def sign_sums(m: np.ndarray) -> np.ndarray:
        # S[p, q] = sum_{i, k} (I(m[p,i] > m[q,k]) - I(m[p,i] < m[q,k]))
        diff = m[:, None, :, None] - m[None, :, None, :]
        return np.sum(np.sign(diff), axis=(2, 3))

    def tied_pairs(m: np.ndarray, copies: int) -> float:
        _, counts = np.unique(m.ravel(), return_counts=True)
        c = counts.astype(np.float64) * float(copies)
        return float(np.sum(c * (c - 1.0) / 2.0))

    sx = sign_sums(x)
    sy = sign_sums(y)
    iu = np.triu_indices(p_n, k=1)
    concordance = float(np.sum((sx * sy)[iu]))
    total_n = float(p_n * mx * my)
    total_pairs = total_n * (total_n - 1.0) / 2.0
    denom_sq = (total_pairs - tied_pairs(x, my)) * (total_pairs - tied_pairs(y, mx))
    if denom_sq <= 0.0:
        return None
    return concordance / math.sqrt(denom_sq)


def _decision_note(val: float, kind: str) -> str:
    rv = round(float(val), 2)
    rv_str = f"{rv:g}"
    if kind == "Effectiveness":
        if val < 80.0:
            return f"{rv_str} (unacceptable)"
        if val <= 90.0:
            return f"{rv_str} (marginally acceptable)"
        return f"{rv_str} (acceptable)"
    if kind == "Miss":
        if val > 5.0:
            return f"{rv_str} (unacceptable)"
        if val >= 2.0:
            return f"{rv_str} (marginally acceptable)"
        return f"{rv_str} (acceptable)"
    # False alarm
    if val > 10.0:
        return f"{rv_str} (unacceptable)"
    if val >= 5.0:
        return f"{rv_str} (marginally acceptable)"
    return f"{rv_str} (acceptable)"


def _build_agreement_ci_plot(
    appraisers: list[str],
    percents: list[float],
    cil: list[float | None],
    ciu: list[float | None],
) -> alt.LayerChart:
    rows = [
        {
            "Appraiser": a,
            "Percent": float(p),
            "CIL": float(lo) if lo is not None else float(p),
            "CIU": float(hi) if hi is not None else float(p),
        }
        for a, p, lo, hi in zip(appraisers, percents, cil, ciu)
    ]
    df_p = pl.DataFrame(rows)
    x_enc = alt.X("Appraiser:N", title="Appraiser", sort=appraisers)
    y_scale = alt.Scale(domain=[0, 100])

    err = (
        alt.Chart(df_p)
        .mark_rule(strokeWidth=1.6, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("CIL:Q", title="Percent", scale=y_scale),
            y2="CIU:Q",
        )
    )
    caps_lo = (
        alt.Chart(df_p)
        .mark_tick(thickness=1.6, size=14, clip=True)
        .encode(x=x_enc, y=alt.Y("CIL:Q", title="Percent", scale=y_scale))
    )
    caps_hi = (
        alt.Chart(df_p)
        .mark_tick(thickness=1.6, size=14, clip=True)
        .encode(x=x_enc, y=alt.Y("CIU:Q", title="Percent", scale=y_scale))
    )
    pts = (
        alt.Chart(df_p)
        .mark_point(filled=True, size=75, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("Percent:Q", title="Percent", scale=y_scale),
            tooltip=[
                alt.Tooltip("Appraiser:N", title="Appraiser"),
                alt.Tooltip("Percent:Q", title="Percent", format=".2f"),
                alt.Tooltip("CIL:Q", title="95% CI Lower", format=".3f"),
                alt.Tooltip("CIU:Q", title="95% CI Upper", format=".3f"),
            ],
        )
    )
    return alt.layer(err, caps_lo, caps_hi, pts).properties(width=440, height=340)


@jasp.step(cache="auto")
def _compute_attribute_agreement(
    appraisers: tuple[str, ...],
    n_parts: int,
    n_trials: int,
    str_ratings: tuple[tuple[tuple[str, ...], ...], ...],  # [op][part][trial]
    str_standard: tuple[str, ...] | None,  # [part]
    num_ratings: np.ndarray | None,  # shape (O, P, m) if all numeric else None
    num_standard: np.ndarray | None,  # shape (P,) if standard numeric else None
    positive_ref: str,
    positive_ref_cat: str,
    want_cohen: bool,
    want_fleiss: bool,
    want_kendall: bool,
    kendall_rating_mat: np.ndarray | None,  # shape (O, P, m)
    kendall_std_vec: np.ndarray | None,  # shape (P,)
    kendall_error: str | None,
) -> dict[str, Any]:
    n_ops = len(appraisers)
    has_std = str_standard is not None

    # 1. Agreement counts & Clopper-Pearson CIs
    matches_within: list[int] = []
    matches_each_vs_std: list[int] = []
    for o in range(n_ops):
        mw = 0
        ms = 0
        for p in range(n_parts):
            r_trials = str_ratings[o][p]
            if all(v == r_trials[0] for v in r_trials):
                mw += 1
                if has_std and str_standard is not None and r_trials[0] == str_standard[p]:
                    ms += 1
        matches_within.append(mw)
        matches_each_vs_std.append(ms)

    matches_between = 0
    matches_all_vs_std = 0
    for p in range(n_parts):
        all_op_vals = [v for o in range(n_ops) for v in str_ratings[o][p]]
        if all(v == all_op_vals[0] for v in all_op_vals):
            matches_between += 1
            if has_std and str_standard is not None and all_op_vals[0] == str_standard[p]:
                matches_all_vs_std += 1

    pct_within = [round(m / n_parts * 100.0, 2) for m in matches_within]
    pct_each_vs = [round(m / n_parts * 100.0, 2) for m in matches_each_vs_std]
    pct_between = round(matches_between / n_parts * 100.0, 2)
    pct_all_vs = round(matches_all_vs_std / n_parts * 100.0, 2)

    ci_within = [_aaa_ci_single(m, n_parts) for m in matches_within]
    ci_each_vs = [_aaa_ci_single(m, n_parts) for m in matches_each_vs_std]
    ci_between = _aaa_ci_single(matches_between, n_parts)
    ci_all_vs = _aaa_ci_single(matches_all_vs_std, n_parts)

    # 2. Study effectiveness summary (only when not kendall, has_std, positive_ref != "", n_trials > 1)
    all_rating_cats = sorted({v for o in range(n_ops) for p in range(n_parts) for v in str_ratings[o][p]})
    std_cats = sorted(set(str_standard)) if str_standard is not None else []
    eff_error: str | None = None
    eff_rows: list[dict[str, Any]] | None = None
    good_cat: str | None = None
    bad_cat: str | None = None

    if not want_kendall and has_std and positive_ref != "" and n_trials > 1:
        pos_norm = _canonical_rating_str(positive_ref)
        two_cats = len(all_rating_cats) == 2 and len(std_cats) == 2
        matching_cats = set(all_rating_cats) == set(std_cats)
        if pos_norm not in all_rating_cats:
            eff_error = "Please insert a valid positive reference as used in the results variables."
        elif not two_cats:
            eff_error = "The miss rate and false alarm rate need exactly two categories in the results and the standard."
        elif not matching_cats:
            eff_error = "The results and the standard must have the same categories to calculate miss and false alarm rates."
        else:
            other_cat = [c for c in all_rating_cats if c != pos_norm][0]
            if positive_ref_cat == "accept":
                good_cat, bad_cat = pos_norm, other_cat
            else:
                good_cat, bad_cat = other_cat, pos_norm

            eff_rows = []
            for o in range(n_ops):
                neg_ratings = [
                    v
                    for p in range(n_parts)
                    if str_standard is not None and str_standard[p] != good_cat
                    for v in str_ratings[o][p]
                ]
                pos_ratings = [
                    v
                    for p in range(n_parts)
                    if str_standard is not None and str_standard[p] == good_cat
                    for v in str_ratings[o][p]
                ]
                miss_rate = (sum(1 for v in neg_ratings if v == good_cat) / len(neg_ratings) * 100.0) if neg_ratings else 0.0
                false_rate = (sum(1 for v in pos_ratings if v != good_cat) / len(pos_ratings) * 100.0) if pos_ratings else 0.0
                eff_val = matches_each_vs_std[o] / n_parts * 100.0
                eff_rows.append(
                    {
                        "Appraiser": appraisers[o],
                        "Effectiveness": _decision_note(eff_val, "Effectiveness"),
                        "Miss": _decision_note(miss_rate, "Miss"),
                        "False": _decision_note(false_rate, "Falses"),
                    }
                )

    # 3. Cohen's kappa & rating correlations
    cohen_rows: list[dict[str, Any]] | None = None
    cor_matrix: list[list[float | None]] | None = None
    cor_error: str | None = None
    if want_cohen:
        if has_std and str_standard is not None:
            cohen_rows = []
            all_std_flat: list[str] = []
            all_meas_flat: list[str] = []
            for o in range(n_ops):
                s_flat = [str_standard[p] for p in range(n_parts) for _ in range(n_trials)]
                m_flat = [str_ratings[o][p][t] for p in range(n_parts) for t in range(n_trials)]
                all_std_flat.extend(s_flat)
                all_meas_flat.extend(m_flat)
                cohen_rows.append({"Appraiser": appraisers[o], "CK": _cohens_kappa_vectors(s_flat, m_flat)})
            cohen_rows.append({"Appraiser": "All", "CK": _cohens_kappa_vectors(all_std_flat, all_meas_flat)})

        pos_norm = _canonical_rating_str(positive_ref) if positive_ref else ""
        if positive_ref != "" and not want_kendall and pos_norm not in all_rating_cats:
            cor_error = "Please insert a valid positive reference as used in the results variables."
        else:
            mats_for_cor: list[np.ndarray] = []
            for o in range(n_ops):
                if num_ratings is not None:
                    mats_for_cor.append(num_ratings[o])
                else:
                    m_bin = np.array(
                        [[1.0 if str_ratings[o][p][t] == pos_norm else 0.0 for t in range(n_trials)] for p in range(n_parts)],
                        dtype=np.float64,
                    )
                    mats_for_cor.append(m_bin)
            cor_matrix = []
            for i in range(n_ops):
                row_c: list[float | None] = []
                for j in range(n_ops):
                    if i == j:
                        row_c.append(None)
                    else:
                        row_c.append(_all_trial_pairs_cor(mats_for_cor[i], mats_for_cor[j]))
                cor_matrix.append(row_c)

    # 4. Fleiss' kappa
    fleiss_rows: list[dict[str, Any]] | None = None
    if want_fleiss:
        fleiss_rows = []
        vs_std_vals: list[float] = []
        for o in range(n_ops):
            op_mat = [list(str_ratings[o][p]) for p in range(n_parts)]
            k_within = _fleiss_kappa_matrix(op_mat)
            k_vs_std: float | None = None
            if has_std and str_standard is not None:
                trial_ks: list[float | None] = []
                for t in range(n_trials):
                    pair_mat = [[str_ratings[o][p][t], str_standard[p]] for p in range(n_parts)]
                    trial_ks.append(_fleiss_kappa_matrix(pair_mat))
                if all(v is not None and math.isfinite(v) for v in trial_ks):
                    k_vs_std = float(np.mean([float(v) for v in trial_ks]))  # type: ignore[arg-type]
                    vs_std_vals.append(k_vs_std)
            row_f: dict[str, Any] = {
                "appraiser": appraisers[o],
                "within": k_within,
                "between": None,
            }
            if has_std:
                row_f["vsStandard"] = k_vs_std
            fleiss_rows.append(row_f)

        # Between appraisers: all O * m columns side by side
        between_mat = [[v for o in range(n_ops) for v in str_ratings[o][p]] for p in range(n_parts)]
        k_between = _fleiss_kappa_matrix(between_mat)
        all_row_f: dict[str, Any] = {
            "appraiser": "All",
            "within": None,
            "between": k_between,
        }
        if has_std:
            all_row_f["vsStandard"] = (
                float(np.mean(vs_std_vals)) if len(vs_std_vals) == n_ops and n_ops > 0 else None
            )
        fleiss_rows.append(all_row_f)

    # 5. Kendall's tau-b
    kendall_mat: list[list[float | None]] | None = None
    kendall_vs_std: list[float | None] | None = None
    if want_kendall and kendall_error is None and kendall_rating_mat is not None:
        kendall_mat = []
        kendall_vs_std = [] if has_std else None
        for i in range(n_ops):
            row_k: list[float | None] = []
            for j in range(n_ops):
                if i == j:
                    row_k.append(1.0)
                else:
                    row_k.append(_kendall_tau_between(kendall_rating_mat[i], kendall_rating_mat[j]))
            kendall_mat.append(row_k)
            if has_std and kendall_std_vec is not None and kendall_vs_std is not None:
                t_vals: list[float] = []
                any_nan = False
                for t in range(n_trials):
                    tau_res = stats.kendalltau(kendall_rating_mat[i, :, t], kendall_std_vec, variant="b")
                    val_t = float(tau_res.statistic)
                    if not math.isfinite(val_t):
                        any_nan = True
                        break
                    t_vals.append(val_t)
                kendall_vs_std.append(None if any_nan else float(np.mean(t_vals)))

    return {
        "nParts": n_parts,
        "matchesWithin": matches_within,
        "pctWithin": pct_within,
        "ciWithin": ci_within,
        "matchesEachVs": matches_each_vs_std,
        "pctEachVs": pct_each_vs,
        "ciEachVs": ci_each_vs,
        "matchesBetween": matches_between,
        "pctBetween": pct_between,
        "ciBetween": ci_between,
        "matchesAllVs": matches_all_vs_std,
        "pctAllVs": pct_all_vs,
        "ciAllVs": ci_all_vs,
        "effError": eff_error,
        "effRows": eff_rows,
        "goodCat": good_cat,
        "badCat": bad_cat,
        "cohenRows": cohen_rows,
        "corMatrix": cor_matrix,
        "corError": cor_error,
        "fleissRows": fleiss_rows,
        "kendallMat": kendall_mat,
        "kendallVsStd": kendall_vs_std,
    }


def _column_is_ordinal(
    series: pl.Series,
    arrow_field: Any | None,
    explicit_type: str | None,
) -> tuple[bool, list[str] | None]:
    """Determine if a column is ordinal and return `(is_ordinal, level_order)`."""
    if explicit_type is not None:
        is_ord = explicit_type == "ordinal"
        if not is_ord:
            return False, None
        lvls = jasp.factor_levels(series, observed_only=False)
        return True, lvls

    if arrow_field is not None and arrow_field.metadata and b"jasp:type" in arrow_field.metadata:
        jtype = arrow_field.metadata[b"jasp:type"].decode("utf-8", errors="replace")
        if jtype == "ordinal":
            return True, jasp.factor_levels(series, observed_only=False)
        return False, None

    # Fallback: Polars Enum carries explicit ordered categories, plain String is nominal
    if isinstance(series.dtype, pl.Enum):
        return True, jasp.factor_levels(series, observed_only=False)
    return False, None


@jasp.analysis("msaAttribute", options_model=MsaAttributeOptions)
def msa_attribute(data: jasp.Dataset, opts: MsaAttributeOptions) -> jasp.Report:
    report = jasp.Report()
    wide_fmt = opts.data_format == "wideFormat"
    if wide_fmt:
        meas_cols = list(opts.measurements_wide_format)
        part_col = opts.part_wide_format
        op_col = opts.operator_wide_format
        std_col = opts.standard_wide_format
        meas_types_opt = list(opts.measurements_wide_types)
        std_types_opt = list(opts.standard_wide_types)
    else:
        meas_cols = [opts.measurement_long_format] if opts.measurement_long_format else []
        part_col = opts.part_long_format
        op_col = opts.operator_long_format
        std_col = opts.standard_long_format
        meas_types_opt = list(opts.measurement_long_types)
        std_types_opt = list(opts.standard_long_types)

    ready = bool(meas_cols) and bool(op_col) and bool(part_col)
    if not ready:
        return report

    selected = list(meas_cols) + [part_col, op_col] + ([std_col] if std_col else [])
    view = data.select(selected)
    df = view.to_polars()
    pa_schema = view.to_pyarrow().schema

    std_label = decode_col(data, std_col) if std_col else ""

    # Check missing values and infinities in all selected columns
    op_raw = col_to_str_list(df[op_col])
    part_raw = col_to_str_list(df[part_col])
    if any(v is None for v in op_raw) or any(v is None for v in part_raw):
        report.callout("error_missing", "Missing values detected in operator or part.", level="error", title="Attribute agreement analysis")
        return report

    std_raw_str: list[str | None] | None = None
    std_num_arr: np.ndarray | None = None
    if std_col:
        std_raw_str = col_to_str_list(df[std_col])
        if any(v is None for v in std_raw_str):
            report.callout("error_missing_std", "Missing values detected in standard.", level="error", title="Attribute agreement analysis")
            return report
        std_num_arr = _try_parse_numeric_col(df[std_col])
        if std_num_arr is not None and np.any(np.isinf(std_num_arr)):
            report.callout("error_inf_std", "Infinite values detected in standard.", level="error", title="Attribute agreement analysis")
            return report

    meas_raw_strs: list[list[str]] = []
    meas_num_arrs: list[np.ndarray | None] = []
    for mc in meas_cols:
        s_list = col_to_str_list(df[mc])
        if any(v is None for v in s_list):
            report.callout("error_missing_meas", f"Missing values detected in {decode_col(data, mc)}.", level="error", title="Attribute agreement analysis")
            return report
        num_a = _try_parse_numeric_col(df[mc])
        if num_a is not None and np.any(np.isinf(num_a)):
            report.callout("error_inf_meas", f"Infinite values detected in {decode_col(data, mc)}.", level="error", title="Attribute agreement analysis")
            return report
        meas_num_arrs.append(num_a)
        meas_raw_strs.append([_canonical_rating_str(v) for v in s_list])

    std_canon: list[str] | None = [_canonical_rating_str(v) for v in std_raw_str] if std_raw_str is not None else None

    # Design checks (exact mirror of `.msaAttributeCheckDesign`)
    op_vals_clean = [str(v) for v in op_raw]
    part_vals_clean = [str(v) for v in part_raw]
    n_rows = df.height

    # Canonical part keys sorted (matching `.msaAttributeKey`)
    part_sorted_keys = jasp.factor_levels(df[part_col])
    # For numeric parts, `jasp.factor_levels` sorts numerically; for strings, preserves Enum or alphabetical
    op_appearance: list[str] = []
    for o in op_vals_clean:
        if o not in op_appearance:
            op_appearance.append(o)
    op_sorted_keys = jasp.factor_levels(df[op_col])
    # Classic R: long format sorts appraisers via tidyr::spread; wide format keeps order of appearance
    appraisers_order = op_sorted_keys if not wide_fmt else op_appearance

    cell_rows: dict[tuple[str, str], list[int]] = {}
    for idx_r in range(n_rows):
        cell_rows.setdefault((op_vals_clean[idx_r], part_vals_clean[idx_r]), []).append(idx_r)

    counts = [len(cell_rows.get((o, p), [])) for o in appraisers_order for p in part_sorted_keys]
    if any(c == 0 for c in counts) or not all(c == counts[0] for c in counts):
        report.callout(
            "design_error",
            "Each appraiser must rate each part, and each part the same number of times.",
            level="error",
            title="Attribute agreement analysis",
        )
        return report

    if wide_fmt and any(c != 1 for c in counts):
        report.callout(
            "design_error",
            "Each appraiser must have exactly one row per part.",
            level="error",
            title="Attribute agreement analysis",
        )
        return report

    if std_canon is not None:
        for p in part_sorted_keys:
            std_for_p = {std_canon[idx_r] for o in appraisers_order for idx_r in cell_rows[(o, p)]}
            if len(std_for_p) > 1:
                report.callout(
                    "design_error",
                    "Each part must have a single reference value.",
                    level="error",
                    title="Attribute agreement analysis",
                )
                return report

    # Positive reference without standard when Cohen's kappa checked
    if not std_col and opts.positive_reference != "" and opts.cohens_kappa:
        report.callout(
            "reference_error",
            "Please insert a reference value before specifying a positive reference.",
            level="error",
            title="Reference tables and plots",
        )
        return report

    # Determine ordinal scales for Kendall's tau
    ratings_all_numeric = all(a is not None for a in meas_num_arrs)
    std_is_numeric = (not std_col) or (std_num_arr is not None)

    rating_ord_levels: list[list[str] | None] = []
    for idx_m, mc in enumerate(meas_cols):
        exp_t = meas_types_opt[idx_m] if idx_m < len(meas_types_opt) else None
        af = pa_schema.field(mc) if mc in pa_schema.names else None
        is_ord, lvls = _column_is_ordinal(df[mc], af, exp_t)
        rating_ord_levels.append(lvls if is_ord else None)

    std_ord_levels: list[str] | None = None
    if std_col:
        exp_st = std_types_opt[0] if std_types_opt else None
        af_s = pa_schema.field(std_col) if std_col in pa_schema.names else None
        is_ord_s, lvls_s = _column_is_ordinal(df[std_col], af_s, exp_st)
        std_ord_levels = lvls_s if is_ord_s else None

    ratings_text = not ratings_all_numeric
    standard_text = bool(std_col) and (not std_is_numeric)

    shared_scale = _ordinal_scale_merge(rating_ord_levels + [std_ord_levels]) if (ratings_text and standard_text) else None
    rating_scale = shared_scale if shared_scale is not None else _ordinal_scale_merge(rating_ord_levels)
    standard_scale = (
        None
        if not standard_text
        else (shared_scale if ratings_text else _ordinal_scale_merge([std_ord_levels]))
    )

    # Reshape into `[op][part][trial]` structures
    n_ops = len(appraisers_order)
    n_parts = len(part_sorted_keys)
    n_trials = len(meas_cols) if wide_fmt else counts[0]

    str_ratings_3d: list[list[list[str]]] = []
    for o in appraisers_order:
        op_block: list[list[str]] = []
        for p in part_sorted_keys:
            r_indices = cell_rows[(o, p)]
            if wide_fmt:
                row_i = r_indices[0]
                op_block.append([meas_raw_strs[m][row_i] for m in range(len(meas_cols))])
            else:
                op_block.append([meas_raw_strs[0][ri] for ri in r_indices])
        str_ratings_3d.append(op_block)

    str_std_1d: list[str] | None = None
    if std_canon is not None:
        str_std_1d = [std_canon[cell_rows[(appraisers_order[0], p)][0]] for p in part_sorted_keys]

    num_ratings_3d: np.ndarray | None = None
    if ratings_all_numeric:
        num_ratings_3d = np.empty((n_ops, n_parts, n_trials), dtype=np.float64)
        for oi, o in enumerate(appraisers_order):
            for pi, p in enumerate(part_sorted_keys):
                r_indices = cell_rows[(o, p)]
                if wide_fmt:
                    row_i = r_indices[0]
                    for m in range(n_trials):
                        num_ratings_3d[oi, pi, m] = float(meas_num_arrs[m][row_i])  # type: ignore[index]
                else:
                    for t, ri in enumerate(r_indices):
                        num_ratings_3d[oi, pi, t] = float(meas_num_arrs[0][ri])  # type: ignore[index]

    num_std_1d: np.ndarray | None = None
    if std_col and std_num_arr is not None:
        num_std_1d = np.array(
            [float(std_num_arr[cell_rows[(appraisers_order[0], p)][0]]) for p in part_sorted_keys],
            dtype=np.float64,
        )

    # Prepare Kendall's tau numeric/ranked matrices + error checks
    kendall_error: str | None = None
    kendall_rating_mat: np.ndarray | None = None
    kendall_std_vec: np.ndarray | None = None
    ordinal_footnote_scale: list[str] | None = None

    if opts.kendalls_tau:
        if ratings_all_numeric:
            kendall_rating_mat = num_ratings_3d
        elif any(a is not None for a in meas_num_arrs) or rating_scale is None:
            kendall_error = "Kendall's tau is only available for numeric or ordinal measurements, with the same order of the levels in every column."
        else:
            rank_map = {lv: float(idx + 1) for idx, lv in enumerate(rating_scale)}
            kendall_rating_mat = np.empty((n_ops, n_parts, n_trials), dtype=np.float64)
            for oi in range(n_ops):
                for pi in range(n_parts):
                    for t in range(n_trials):
                        # Use raw string before numeric coercion (exact ordinal label)
                        r_indices = cell_rows[(appraisers_order[oi], part_sorted_keys[pi])]
                        if wide_fmt:
                            raw_val = str(df[meas_cols[t]][r_indices[0]])
                        else:
                            raw_val = str(df[meas_cols[0]][r_indices[t]])
                        kendall_rating_mat[oi, pi, t] = rank_map[raw_val]
            ordinal_footnote_scale = rating_scale

        if kendall_error is None and std_col:
            if std_is_numeric and num_std_1d is not None:
                kendall_std_vec = num_std_1d
            elif standard_scale is None:
                kendall_error = "Kendall's tau is only available for a numeric standard or an ordinal standard with the same order of the levels as the ratings."
            else:
                s_rank_map = {lv: float(idx + 1) for idx, lv in enumerate(standard_scale)}
                kendall_std_vec = np.array(
                    [s_rank_map[str(df[std_col][cell_rows[(appraisers_order[0], p)][0]])] for p in part_sorted_keys],
                    dtype=np.float64,
                )
                if ordinal_footnote_scale is None:
                    ordinal_footnote_scale = standard_scale

        if kendall_error is None and kendall_rating_mat is not None:
            if len(np.unique(kendall_rating_mat)) <= 2:
                kendall_error = "Kendall's tau is only available for non-binary measurements."

    res = _compute_attribute_agreement(
        tuple(appraisers_order),
        n_parts,
        n_trials,
        tuple(tuple(tuple(t) for t in p_blk) for p_blk in str_ratings_3d),
        tuple(str_std_1d) if str_std_1d is not None else None,
        num_ratings_3d,
        num_std_1d,
        opts.positive_reference,
        opts.positive_reference_category,
        bool(opts.cohens_kappa),
        bool(opts.fleiss_kappa),
        bool(opts.kendalls_tau),
        kendall_rating_mat,
        kendall_std_vec,
        kendall_error,
    )

    # --- Emit Attribute Agreement tables & plots ---
    ci_over = "Confidence interval of 95%"
    common_cols = [
        jasp.TableColumn(key="Inspected", label="Inspected", type="int"),
        jasp.TableColumn(key="Matched", label="Matched", type="int"),
        jasp.TableColumn(key="Percent", label="Percent", type="number"),
        jasp.TableColumn(key="CIL", label="Lower", overtitle=ci_over, type="number"),
        jasp.TableColumn(key="CIU", label="Upper", overtitle=ci_over, type="number"),
    ]
    appraiser_cols = [jasp.TableColumn(key="Appraiser", label="Appraiser", type="string")] + common_cols

    # Within appraisers (hidden when kendallsTau=True)
    if not opts.kendalls_tau:
        if n_trials == 1:
            report.callout(
                "within_appraisers_error",
                "More than 1 measurement per operator required.",
                level="error",
                title="Within appraisers",
            )
        else:
            report.table(
                "within_appraisers",
                "Within appraisers",
                columns=appraiser_cols,
                rows=[
                    {
                        "Appraiser": appraisers_order[i],
                        "Inspected": n_parts,
                        "Matched": res["matchesWithin"][i],
                        "Percent": res["pctWithin"][i],
                        "CIL": res["ciWithin"][i][0],
                        "CIU": res["ciWithin"][i][1],
                    }
                    for i in range(n_ops)
                ],
            )

    # Between appraisers
    report.table(
        "between_appraisers",
        "Between appraisers",
        columns=common_cols,
        rows=[
            {
                "Inspected": n_parts,
                "Matched": res["matchesBetween"],
                "Percent": res["pctBetween"],
                "CIL": res["ciBetween"][0],
                "CIU": res["ciBetween"][1],
            }
        ],
    )

    if std_col:
        report.table(
            "each_vs_standard",
            "Each appraiser vs standard",
            columns=appraiser_cols,
            rows=[
                {
                    "Appraiser": appraisers_order[i],
                    "Inspected": n_parts,
                    "Matched": res["matchesEachVs"][i],
                    "Percent": res["pctEachVs"][i],
                    "CIL": res["ciEachVs"][i][0],
                    "CIU": res["ciEachVs"][i][1],
                }
                for i in range(n_ops)
            ],
        )
        report.table(
            "all_vs_standard",
            "All appraisers vs standard",
            columns=common_cols,
            rows=[
                {
                    "Inspected": n_parts,
                    "Matched": res["matchesAllVs"],
                    "Percent": res["pctAllVs"],
                    "CIL": res["ciAllVs"][0],
                    "CIU": res["ciAllVs"][1],
                }
            ],
        )

    # Study effectiveness summary
    if not opts.kendalls_tau and std_col and opts.positive_reference != "" and n_trials > 1:
        if res["effError"] is not None:
            report.callout(
                "study_effectiveness_error",
                res["effError"],
                level="error",
                title="Study effectiveness summary",
            )
        elif res["effRows"] is not None:
            report.table(
                "study_effectiveness",
                "Study effectiveness summary",
                columns=[
                    jasp.TableColumn(key="Appraiser", label="Appraiser", type="string"),
                    jasp.TableColumn(key="Effectiveness", label="Effectiveness", type="string"),
                    jasp.TableColumn(key="Miss", label="Miss rate", type="string"),
                    jasp.TableColumn(key="False", label="False alarm rate", type="string"),
                ],
                rows=res["effRows"],
                footnotes=[
                    jasp.Footnote(id="eff_fn1", text="Acceptable: x >= 90% (effectiveness), x =< 2% (miss rate), x =< 5% (false alarm rate)"),
                    jasp.Footnote(id="eff_fn2", text="Marginally acceptable: x >= 80% (effectiveness), x =< 5% (miss rate), x =< 10% (false alarm rate)"),
                    jasp.Footnote(id="eff_fn3", text="Unacceptable: x < 80% (effectiveness), x > 5% (miss rate), x > 10% (false alarm rate)"),
                    jasp.Footnote(
                        id="eff_fn4",
                        text=(
                            f"Accept (good) category: {res['goodCat']}. "
                            f"Miss rate: percentage of ratings of parts with standard {res['badCat']} that are {res['goodCat']}. "
                            f"False alarm rate: percentage of ratings of parts with standard {res['goodCat']} that are {res['badCat']}."
                        ),
                    ),
                ],
            )

    # Agreement plots
    if n_trials > 1:
        plot_w = _build_agreement_ci_plot(
            appraisers_order,
            res["pctWithin"],
            [c[0] for c in res["ciWithin"]],
            [c[1] for c in res["ciWithin"]],
        )
        report.plot("plot_within_appraisers", "Within Appraisers", plot_w, width=440, height=340)

    if std_col:
        plot_vs = _build_agreement_ci_plot(
            appraisers_order,
            res["pctEachVs"],
            [c[0] for c in res["ciEachVs"]],
            [c[1] for c in res["ciEachVs"]],
        )
        report.plot("plot_each_vs_standard", "Each Appraiser vs Standard", plot_vs, width=440, height=340)

    # Build unique safe column keys per appraiser for matrix tables
    op_col_keys: list[str] = []
    used_keys: set[str] = {"Operator", "Appraiser", "appraiserVector", "standard"}
    for idx_o, o in enumerate(appraisers_order):
        cand = slug(o)
        if not cand or cand in used_keys:
            cand = f"op_{idx_o}"
        used_keys.add(cand)
        op_col_keys.append(cand)

    # Cohen's kappa & correlations
    if opts.cohens_kappa:
        if res["cohenRows"] is not None:
            report.table(
                "cohens_kappa",
                "Cohen's kappa for appraiser vs standard",
                columns=[
                    jasp.TableColumn(key="Appraiser", label="Appraiser", type="string"),
                    jasp.TableColumn(key="CK", label="Cohen's kappa", type="number"),
                ],
                rows=[{"Appraiser": r["Appraiser"], "CK": safe_float(r["CK"])} for r in res["cohenRows"]],
            )
        if res["corError"] is not None:
            report.callout(
                "cohens_kappa_cor_error",
                res["corError"],
                level="error",
                title="Correlations between appraisers' ratings",
            )
        elif res["corMatrix"] is not None:
            cor_cols = [jasp.TableColumn(key="appraiserVector", label="Appraiser", type="string")] + [
                jasp.TableColumn(key=op_col_keys[j], label=appraisers_order[j], type="string")
                for j in range(n_ops)
            ]
            cor_rows: list[dict[str, Any]] = []
            for i in range(n_ops):
                r_dict: dict[str, Any] = {"appraiserVector": appraisers_order[i]}
                for j in range(n_ops):
                    if i == j:
                        r_dict[op_col_keys[j]] = "-"
                    else:
                        cv = res["corMatrix"][i][j]
                        r_dict[op_col_keys[j]] = None if cv is None else f"{round(cv, 2):g}"
                cor_rows.append(r_dict)
            report.table("cohens_kappa_cor", "Correlations between appraisers' ratings", columns=cor_cols, rows=cor_rows)

    # Fleiss' kappa
    if opts.fleiss_kappa and res["fleissRows"] is not None:
        fl_cols = [
            jasp.TableColumn(key="appraiser", label="Appraiser", type="string"),
            jasp.TableColumn(key="within", label="Within appraisers", type="number"),
        ]
        if std_col:
            fl_cols.append(jasp.TableColumn(key="vsStandard", label="Appraiser vs standard", type="number"))
        fl_cols.append(jasp.TableColumn(key="between", label="Between appraisers", type="number"))
        fl_fns: list[jasp.Footnote] = []
        if std_col and not wide_fmt and n_trials > 1:
            fl_fns.append(
                jasp.Footnote(
                    id="fleiss_vs_std_fn",
                    text="Averaged over trials; trial k is the k-th row of an appraiser and part in the data.",
                    target=jasp.FootnoteTarget(col="vsStandard"),
                )
            )
        report.table("fleiss_kappa", "Fleiss' kappa", columns=fl_cols, rows=res["fleissRows"], footnotes=fl_fns)

    # Kendall's tau
    if opts.kendalls_tau:
        if kendall_error is not None:
            report.callout("kendalls_tau_error", kendall_error, level="error", title="Kendall's tau")
        elif res["kendallMat"] is not None:
            kt_cols = [jasp.TableColumn(key="Operator", label="Operator", type="string")] + [
                jasp.TableColumn(key=op_col_keys[j], label=appraisers_order[j], type="number")
                for j in range(n_ops)
            ]
            if std_col:
                kt_cols.append(jasp.TableColumn(key="standard", label=std_label, type="number"))
            kt_rows: list[dict[str, Any]] = []
            for i in range(n_ops):
                r_k: dict[str, Any] = {"Operator": appraisers_order[i]}
                for j in range(n_ops):
                    r_k[op_col_keys[j]] = safe_float(res["kendallMat"][i][j])
                if std_col and res["kendallVsStd"] is not None:
                    r_k["standard"] = safe_float(res["kendallVsStd"][i])
                kt_rows.append(r_k)
            kt_fns: list[jasp.Footnote] = []
            if n_trials > 1:
                if n_ops > 1:
                    kt_fns.append(
                        jasp.Footnote(
                            id="kt_between_fn",
                            text="Between appraisers: Kendall's tau-b over all combinations of the two appraisers' ratings of each part.",
                        )
                    )
                if std_col:
                    kt_fns.append(
                        jasp.Footnote(
                            id="kt_std_fn",
                            text="Appraiser vs standard: Kendall's tau-b of each trial with the standard, averaged over trials.",
                        )
                    )
            if ordinal_footnote_scale is not None:
                kt_fns.append(
                    jasp.Footnote(
                        id="kt_ord_fn",
                        text=f"Order of the ordinal levels: {' < '.join(ordinal_footnote_scale)}.",
                    )
                )
            report.table("kendalls_tau", "Kendall's tau", columns=kt_cols, rows=kt_rows, footnotes=kt_fns)

    return report


# ===========================================================================
# 6. Test-Retest (Range Method) (`msaTestRetest`)
# ===========================================================================


_TEST_RETEST_D2_TABLE: tuple[float, ...] = (
    1.41421,
    1.27931,
    1.23105,
    1.20621,
    1.19105,
    1.18083,
    1.17348,
    1.16794,
    1.16361,
    1.16014,
    1.15729,
    1.15490,
    1.15289,
    1.15115,
    1.14965,
    1.14833,
    1.14717,
    1.14613,
    1.14520,
    1.14437,
)


def _test_retest_d2(n: int) -> float:
    """Exact AIAG finite-study d2* constant for 2 trials (matches `.d2Value` in `msaTestRetest.R`)."""
    if 1 <= n <= 20:
        return _TEST_RETEST_D2_TABLE[n - 1]
    return 1.12838


class MsaTestRetestOptions(BaseModel):
    """Pydantic options matching `qml/msaTestRetest.qml`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    data_format: str = Field(default="longFormat", alias="dataFormat")
    measurement_long_format: str = Field(default="", alias="measurementLongFormat")
    part_long_format: str = Field(default="", alias="partLongFormat")
    operator: str = Field(default="", alias="operator")

    measurements_wide_format: list[str] = Field(default_factory=list, alias="measurementsWideFormat")
    part_wide_format: str = Field(default="", alias="partWideFormat")

    manual_process_sd: bool = Field(default=False, alias="manualProcessSd")
    manual_process_sd_value: float = Field(default=1.0, alias="manualProcessSdValue")
    tolerance: bool = Field(default=False, alias="tolerance")
    tolerance_value: float = Field(default=1.0, alias="toleranceValue")
    repeatability_and_reproducibility_table: bool = Field(default=True, alias="repeatabilityAndReproducibilityTable")

    run_chart_part: bool = Field(default=False, alias="runChartPart")
    scatter_plot_measurement: bool = Field(default=True, alias="scatterPlotMeasurement")
    scatter_plot_measurement_fit_line: bool = Field(default=True, alias="scatterPlotMeasurementFitLine")
    scatter_plot_measurement_all_values: bool = Field(default=False, alias="scatterPlotMeasurementAllValues")
    r_chart: bool = Field(default=False, alias="rChart")
    traffic_light_chart: bool = Field(default=False, alias="trafficLightChart")

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_qml(dict(data))
        for k in ("measurementLongFormat", "partLongFormat", "operator", "partWideFormat"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "measurementsWideFormat" in out:
            out["measurementsWideFormat"] = coerce_str_list(out["measurementsWideFormat"])
        for k, d in (("manualProcessSdValue", 1.0), ("toleranceValue", 1.0)):
            if k in out:
                out[k] = coerce_float(out[k], d)
        return out


@jasp.step(cache="auto")
def _compute_test_retest(
    m1: np.ndarray,
    m2: np.ndarray,
    psd_val: float,
    tol_val: float,
) -> dict[str, Any]:
    n = int(len(m1))
    ranges = np.abs(m1 - m2)
    rbar = float(np.mean(ranges))
    d2 = _test_retest_d2(n)
    grr = rbar / d2
    grr_pct_psd = (grr / psd_val) if (math.isfinite(psd_val) and psd_val > 0.0) else None
    grr_pct_tol = (grr / (tol_val / 6.0)) if (math.isfinite(tol_val) and tol_val > 0.0) else None
    return {
        "n": n,
        "Rbar": rbar,
        "d2": d2,
        "GRR": grr,
        "GRRpercent_PSD": grr_pct_psd,
        "GRRpercent_Tol": grr_pct_tol,
        "trafficPSD": (grr_pct_psd * 100.0) if grr_pct_psd is not None else None,
        "trafficTol": (grr_pct_tol * 100.0) if grr_pct_tol is not None else None,
    }


def _build_test_retest_run_chart(
    parts: list[str],
    m1: np.ndarray,
    m2: np.ndarray,
    *,
    part_label: str,
    m1_label: str,
    m2_label: str,
) -> alt.Chart:
    rows: list[dict[str, Any]] = []
    for p, v1, v2 in zip(parts, m1.tolist(), m2.tolist()):
        rows.append({"Part": p, "Measurement": float(v1), "Set": m1_label})
        rows.append({"Part": p, "Measurement": float(v2), "Set": m2_label})
    df_rc = pl.DataFrame(rows)
    return (
        alt.Chart(df_rc)
        .mark_point(filled=True, size=80, clip=True)
        .encode(
            x=alt.X("Part:N", title=part_label, sort=parts),
            y=alt.Y("Measurement:Q", title="Measurements", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Set:N",
                title="",
                scale=alt.Scale(domain=[m1_label, m2_label], range=["#d62728", "#2ca02c"]),
            ),
            shape=alt.Shape(
                "Set:N",
                title="",
                scale=alt.Scale(domain=[m1_label, m2_label], range=["circle", "square"]),
            ),
            tooltip=[
                alt.Tooltip("Part:N", title=part_label),
                alt.Tooltip("Set:N", title="Measurement set"),
                alt.Tooltip("Measurement:Q", title="Value", format=".4g"),
            ],
        )
        .properties(width=520, height=320)
    )


def _build_test_retest_scatter(
    m1: np.ndarray,
    m2: np.ndarray,
    *,
    m1_label: str,
    m2_label: str,
    fit_line: bool,
    all_values: bool,
    row_ids: list[int] | None = None,
) -> alt.LayerChart:
    all_v = np.concatenate([m1, m2])
    vmin, vmax = float(np.min(all_v)), float(np.max(all_v))
    if vmin < 0.0:
        span = vmax - vmin if vmax > vmin else 1.0
        lo, hi = vmin - 0.1 * span, vmax + 0.1 * span
    else:
        lo, hi = vmin * 0.9, vmax * 1.1
        if hi <= lo:
            lo, hi = vmin - 1.0, vmax + 1.0

    # Deterministic small jitter when `all_values=True` (mirrors Classic jitter overlay)
    jit_x: np.ndarray | None = None
    jit_y: np.ndarray | None = None
    if all_values:
        rng = np.random.default_rng(42)
        span_x = float(np.max(m1) - np.min(m1)) if len(m1) > 1 else 1.0
        span_y = float(np.max(m2) - np.min(m2)) if len(m2) > 1 else 1.0
        jx = 0.025 * (span_x if span_x > 0.0 else 1.0)
        jy = 0.025 * (span_y if span_y > 0.0 else 1.0)
        jit_x = m1 + rng.uniform(-jx, jx, size=len(m1))
        jit_y = m2 + rng.uniform(-jy, jy, size=len(m2))
        lo = min(lo, float(np.min(jit_x)), float(np.min(jit_y)))
        hi = max(hi, float(np.max(jit_x)), float(np.max(jit_y)))

    dom = [lo, hi]
    x_enc = alt.X("m1:Q", title=m1_label, scale=alt.Scale(domain=dom))
    y_enc = alt.Y("m2:Q", title=m2_label, scale=alt.Scale(domain=dom))

    layers: list[alt.Chart] = [
        alt.Chart(pl.DataFrame({"m1": [dom[0], dom[1]], "m2": [dom[0], dom[1]]}))
        .mark_line(color="#888888", strokeDash=[5, 4], strokeWidth=1.2, clip=True)
        .encode(x=x_enc, y=y_enc)
    ]

    if fit_line and len(m1) >= 2 and float(np.std(m1)) > 0.0:
        slope, intercept = np.polyfit(m1, m2, 1)
        x_lo, x_hi = float(np.min(m1)), float(np.max(m1))
        df_fit = pl.DataFrame({"m1": [x_lo, x_hi], "m2": [float(intercept + slope * x_lo), float(intercept + slope * x_hi)]})
        layers.append(
            alt.Chart(df_fit)
            .mark_line(color="#1f77b4", strokeWidth=1.8, clip=True)
            .encode(x=x_enc, y=y_enc)
        )

    if all_values and jit_x is not None and jit_y is not None:
        df_jit = pl.DataFrame({"m1": jit_x.tolist(), "m2": jit_y.tolist()})
        layers.append(
            alt.Chart(df_jit)
            .mark_point(filled=True, size=26, opacity=0.55, color="#555555", clip=True)
            .encode(x=x_enc, y=y_enc)
        )

    pts_dict: dict[str, Any] = {"m1": m1.tolist(), "m2": m2.tolist()}
    if row_ids is not None:
        pts_dict["_row_id"] = row_ids
    df_pts = pl.DataFrame(pts_dict)
    if "_row_id" in df_pts.columns:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        layers.append(
            alt.Chart(df_pts)
            .mark_point(filled=True, size=65, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.condition(sel, alt.value(0.9), alt.value(0.25)),
                tooltip=[
                    alt.Tooltip("m1:Q", title=m1_label, format=".4g"),
                    alt.Tooltip("m2:Q", title=m2_label, format=".4g"),
                ],
            )
            .add_params(sel)
        )
    else:
        layers.append(
            alt.Chart(df_pts)
            .mark_point(filled=True, size=65, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("m1:Q", title=m1_label, format=".4g"),
                    alt.Tooltip("m2:Q", title=m2_label, format=".4g"),
                ],
            )
        )

    return alt.layer(*layers).properties(width=460, height=380)


@jasp.analysis("msaTestRetest", options_model=MsaTestRetestOptions)
def msa_test_retest(data: jasp.Dataset, opts: MsaTestRetestOptions) -> jasp.Report:
    report = jasp.Report()
    wide_fmt = opts.data_format == "wideFormat"
    if wide_fmt:
        meas_cols = list(opts.measurements_wide_format)
        part_col = opts.part_wide_format
        op_col = ""
        ready = len(meas_cols) > 1 and bool(part_col)
    else:
        meas_cols = [opts.measurement_long_format] if opts.measurement_long_format else []
        part_col = opts.part_long_format
        op_col = opts.operator
        ready = bool(meas_cols) and bool(op_col) and bool(part_col)

    if not ready:
        return report

    if wide_fmt:
        if len(meas_cols) != 2 or len(set(meas_cols)) != 2:
            report.callout(
                "validation_error",
                "Test-retest requires exactly two measurement columns.",
                level="error",
                title="Test-retest",
            )
            return report
        view = data.select([part_col, meas_cols[0], meas_cols[1]])
        df = view.to_polars(include_row_id=True)
        part_label = decode_col(data, part_col)
        m1_label = decode_col(data, meas_cols[0])
        m2_label = decode_col(data, meas_cols[1])

        p_raw = col_to_str_list(df[part_col])
        a1 = col_to_float_array(df[meas_cols[0]])
        a2 = col_to_float_array(df[meas_cols[1]])
        rids = df["__row_id"].to_list()

        # Check infinity ONLY on numeric measurement columns (not nominal part labels!)
        if np.any(np.isinf(a1)) or np.any(np.isinf(a2)):
            report.callout("error_inf", "Infinite values detected in measurements.", level="error", title="Test-retest")
            return report

        # Listwise NA exclusion
        keep = [i for i in range(df.height) if p_raw[i] is not None and math.isfinite(a1[i]) and math.isfinite(a2[i])]
        if not keep:
            report.callout("validation_error", "At least one complete pair of measurements is required.", level="error", title="Test-retest")
            return report

        parts_clean = [str(p_raw[i]) for i in keep]
        if len(parts_clean) != len(set(parts_clean)):
            report.callout("validation_error", "Each part must occupy one row with two measurements.", level="error", title="Test-retest")
            return report

        m1 = np.array([a1[i] for i in keep], dtype=np.float64)
        m2 = np.array([a2[i] for i in keep], dtype=np.float64)
        scatter_rids: list[int] | None = [int(rids[i]) for i in keep]
    else:
        view = data.select([part_col, op_col, meas_cols[0]])
        df = view.to_polars()
        part_label = decode_col(data, part_col)

        p_raw = col_to_str_list(df[part_col])
        o_raw = col_to_str_list(df[op_col])
        v_raw = col_to_float_array(df[meas_cols[0]])

        if np.any(np.isinf(v_raw)):
            report.callout("error_inf", "Infinite values detected in measurements.", level="error", title="Test-retest")
            return report

        keep = [i for i in range(df.height) if p_raw[i] is not None and o_raw[i] is not None and math.isfinite(v_raw[i])]
        if not keep:
            report.callout("validation_error", "At least one complete pair of measurements is required.", level="error", title="Test-retest")
            return report

        obs_ops = {str(o_raw[i]) for i in keep}
        op_levels = [lv for lv in jasp.factor_levels(df[op_col]) if lv in obs_ops]
        if len(op_levels) != 2:
            report.callout(
                "validation_error",
                "Test-retest requires exactly two observed measurement sets or operators.",
                level="error",
                title="Test-retest",
            )
            return report

        pair_map: dict[tuple[str, str], list[float]] = {}
        parts_appearance: list[str] = []
        seen_p: set[str] = set()
        for i in keep:
            p_s = str(p_raw[i])
            o_s = str(o_raw[i])
            if p_s not in seen_p:
                seen_p.add(p_s)
                parts_appearance.append(p_s)
            pair_map.setdefault((p_s, o_s), []).append(float(v_raw[i]))

        for p_s in parts_appearance:
            for o_s in op_levels:
                cnt = len(pair_map.get((p_s, o_s), []))
                if cnt > 1:
                    report.callout(
                        "validation_error",
                        "Each part must have only one reading in each measurement set.",
                        level="error",
                        title="Test-retest",
                    )
                    return report
                if cnt != 1:
                    report.callout(
                        "validation_error",
                        "Each part must have a reading in both measurement sets.",
                        level="error",
                        title="Test-retest",
                    )
                    return report

        # Order parts preserving factor levels if Enum/numeric, or appearance order
        obs_parts = set(parts_appearance)
        parts_clean = [lv for lv in jasp.factor_levels(df[part_col]) if lv in obs_parts]
        m1_label, m2_label = op_levels[0], op_levels[1]
        m1 = np.array([pair_map[(p, m1_label)][0] for p in parts_clean], dtype=np.float64)
        m2 = np.array([pair_map[(p, m2_label)][0] for p in parts_clean], dtype=np.float64)
        scatter_rids = None

    res = _compute_test_retest(m1, m2, float(opts.manual_process_sd_value), float(opts.tolerance_value))

    # 1. Short gauge study table
    if opts.repeatability_and_reproducibility_table:
        cols = [
            jasp.TableColumn(key="n", label="Sample size (n)", type="int"),
            jasp.TableColumn(key="Rbar", label="R-bar", type="number"),
            jasp.TableColumn(key="d2", label="d2", type="number"),
            jasp.TableColumn(key="GRR", label="GRR", type="number"),
        ]
        row: dict[str, Any] = {
            "n": res["n"],
            "Rbar": safe_float(res["Rbar"]),
            "d2": safe_float(res["d2"]),
            "GRR": safe_float(res["GRR"]),
        }
        fns: list[jasp.Footnote] = []
        if opts.manual_process_sd:
            cols.append(jasp.TableColumn(key="PSD", label="Process std. dev.", type="number"))
            cols.append(jasp.TableColumn(key="GRRpercent_PSD", label="%GRR of process std. dev.", type="percent"))
            row["PSD"] = safe_float(opts.manual_process_sd_value)
            row["GRRpercent_PSD"] = safe_float(res["GRRpercent_PSD"])
            if res["GRRpercent_PSD"] is None:
                fns.append(
                    jasp.Footnote(
                        id="tr_psd_fn",
                        text="Enter a process standard deviation greater than zero to calculate its percentage.",
                    )
                )
        if opts.tolerance:
            cols.append(jasp.TableColumn(key="tolerance", label="Tolerance", type="number"))
            cols.append(jasp.TableColumn(key="GRRpercent_Tol", label="%GRR of tolerance", type="percent"))
            row["tolerance"] = safe_float(opts.tolerance_value)
            row["GRRpercent_Tol"] = safe_float(res["GRRpercent_Tol"])
            if res["GRRpercent_Tol"] is None:
                fns.append(
                    jasp.Footnote(
                        id="tr_tol_fn",
                        text="Enter a tolerance greater than zero to calculate its percentage.",
                    )
                )
        report.table("short_gauge_study", "Short gauge study", columns=cols, rows=[row], footnotes=fns)

    # 2. Run chart of parts
    if opts.run_chart_part:
        rc = _build_test_retest_run_chart(
            parts_clean, m1, m2, part_label=part_label, m1_label=m1_label, m2_label=m2_label
        )
        report.plot("run_chart_parts", "Run chart of parts", rc, width=520, height=320)

    # 3. Scatterplot of 1st vs 2nd measurement
    if opts.scatter_plot_measurement:
        sc = _build_test_retest_scatter(
            m1,
            m2,
            m1_label=m1_label,
            m2_label=m2_label,
            fit_line=opts.scatter_plot_measurement_fit_line,
            all_values=opts.scatter_plot_measurement_all_values,
            row_ids=scatter_rids,
        )
        report.plot("scatter_measurement", "Scatterplot of 1st measurement vs 2nd measurement", sc, width=460, height=380)

    # 4. Range chart by part
    if opts.r_chart:
        mat_r = np.column_stack([m1, m2])
        default_r_rules = {
            "rule1": {"enabled": True},
            "rule2": {"enabled": True, "k": 7},
            "rule3": {"enabled": True, "k": 7},
            "rule4": None,
            "rule5": None,
            "rule6": None,
            "rule7": None,
            "rule8": None,
            "rule9": None,
        }
        calc_r = control_chart_calculations(mat_r, "R", rule_list=default_r_rules)
        report.plot(
            "r_chart_plot",
            "Range chart by part",
            build_control_chart_plot(calc_r, "R", x_axis_title=part_label),
            width=600,
            height=340,
        )
        _emit_control_chart_table(report, "r_chart_table", calc_r, "R", table_labels=parts_clean)

    # 5. Traffic light chart
    if opts.traffic_light_chart:
        use_sd = opts.manual_process_sd and res["trafficPSD"] is not None
        use_tol = opts.tolerance and res["trafficTol"] is not None
        if not use_sd and not use_tol:
            report.callout(
                "traffic_light_error",
                "Enter a process std. dev. or a tolerance greater than zero to draw the traffic light chart.",
                level="error",
                title="Traffic light chart",
            )
        else:
            tl = _build_traffic_light_chart(
                res["trafficPSD"],
                res["trafficTol"],
                show_study=use_sd,
                show_tol=use_tol,
                study_label="Percent study variation of GRR",
                tol_label="Percent tolerance of GRR",
            )
            report.plot("traffic_light_chart", "Traffic light chart", tl, width=560, height=260 if (use_sd and use_tol) else 130)

    return report


# ===========================================================================
# 7. Probability of Detection (`probabilityOfDetection`)
# ===========================================================================


class ProbabilityOfDetectionOptions(BaseModel):
    """Pydantic options matching `qml/probabilityOfDetection.qml`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    outcome: list[str] = Field(default_factory=list, alias="outcome")
    covariate: str = Field(default="", alias="covariate")

    model_fit_table: bool = Field(default=False, alias="modelFitTable")

    detection_plot_data_display: bool = Field(default=True, alias="detectionPlotDataDisplay")
    detection_plot_data_display_type: str = Field(default="rug", alias="detectionPlotDataDisplayType")
    detection_plot_data_display_type_points_jitter: bool = Field(
        default=True, alias="detectionPlotDataDisplayTypePointsJitter"
    )
    detection_plot_density_display: bool = Field(default=True, alias="detectionPlotDensityDisplay")
    detection_plot_ci: bool = Field(default=False, alias="detectionPlotCi")
    detection_plot_ci_level: float = Field(default=0.95, alias="detectionPlotCiLevel")
    x_axis_ticks_type: str = Field(default="dataBased", alias="xAxisTicksType")
    logarithmic_x_axis: bool = Field(default=False, alias="logarithmicXAxis")
    logarithmic_y_axis: bool = Field(default=False, alias="logarithmicYAxis")

    horizontal_asymptotes: list[dict[str, Any]] = Field(default_factory=list, alias="horizontalAsymptotes")
    vertical_asymptotes: list[dict[str, Any]] = Field(default_factory=list, alias="verticalAsymptotes")
    # Nested rowComponent control names (included for 0 jasp-check warnings)
    horizontal_asymptote_name: str = Field(default="", alias="horizontalAsymptoteName")
    horizontal_asymptote_value: float = Field(default=0.5, alias="horizontalAsymptoteValue")
    vertical_asymptote_name: str = Field(default="", alias="verticallAsymptoteName")
    vertical_asymptote_value: float = Field(default=0.5, alias="verticalAsymptoteValue")

    link_function: str = Field(default="logit", alias="linkFunction")
    log_transformed_covariate: bool = Field(default=False, alias="logTransformedCovariate")

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_qml(dict(data))
        if "outcome" in out:
            out["outcome"] = coerce_str_list(out["outcome"])
        if "covariate" in out:
            out["covariate"] = coerce_single_str(out["covariate"])
        if "detectionPlotCiLevel" in out:
            out["detectionPlotCiLevel"] = coerce_ci(out["detectionPlotCiLevel"], 0.95)
        for k in ("horizontalAsymptotes", "verticalAsymptotes"):
            if k in out and out[k] is None:
                out[k] = []
        return out


def _pod_link_funcs(link: str) -> tuple[Any, Any, Any]:
    """Return `(linkinv, linkfun, mu_eta)` for binomial GLM."""
    lk = link.lower()
    if lk == "probit":
        return (
            lambda eta: stats.norm.cdf(eta),
            lambda mu: stats.norm.ppf(np.clip(mu, 1e-15, 1.0 - 1e-15)),
            lambda eta: np.maximum(stats.norm.pdf(eta), 1e-15),
        )
    if lk == "cloglog":
        return (
            lambda eta: -np.expm1(-np.exp(np.clip(eta, -30.0, 30.0))),
            lambda mu: np.log(-np.log1p(-np.clip(mu, 1e-15, 1.0 - 1e-15))),
            lambda eta: np.maximum(np.exp(np.clip(eta, -30.0, 30.0) - np.exp(np.clip(eta, -30.0, 30.0))), 1e-15),
        )
    if lk == "loglog":
        return (
            lambda eta: np.exp(-np.exp(np.clip(-eta, -30.0, 30.0))),
            lambda mu: -np.log(-np.log(np.clip(mu, 1e-15, 1.0 - 1e-15))),
            lambda eta: np.maximum(np.exp(np.clip(-eta, -30.0, 30.0) - np.exp(np.clip(-eta, -30.0, 30.0))), 1e-15),
        )
    # Default: logit
    def _expit(eta: Any) -> Any:
        e = np.asarray(eta, dtype=np.float64)
        return np.where(e >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(e, -500.0, 500.0))), np.exp(np.clip(e, -500.0, 500.0)) / (1.0 + np.exp(np.clip(e, -500.0, 500.0))))

    def _logit(mu: Any) -> Any:
        m = np.clip(np.asarray(mu, dtype=np.float64), 1e-15, 1.0 - 1e-15)
        return np.log(m / (1.0 - m))

    def _d_expit(eta: Any) -> Any:
        p = _expit(eta)
        return np.maximum(p * (1.0 - p), 1e-15)

    return _expit, _logit, _d_expit


def _binomial_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    m = np.clip(mu, 1e-15, 1.0 - 1e-15)
    t1 = np.where(y > 0.0, y * np.log(np.where(y > 0.0, y / m, 1.0)), 0.0)
    t2 = np.where(y < 1.0, (1.0 - y) * np.log(np.where(y < 1.0, (1.0 - y) / (1.0 - m), 1.0)), 0.0)
    return float(2.0 * np.sum(t1 + t2))


@jasp.step(cache="auto")
def _fit_pod_glm(
    x: np.ndarray,
    y: np.ndarray,
    link: str,
) -> dict[str, Any]:
    """Exact IRLS binomial GLM matching R `stats::glm(y ~ x, family = binomial(link))`."""
    linkinv, linkfun, mu_eta = _pod_link_funcs(link)
    n = len(x)
    X = np.column_stack([np.ones(n, dtype=np.float64), x])

    # R binomial()$initialize: mu = (y + 0.5) / 2
    mu = (y + 0.5) / 2.0
    eta = linkfun(mu)
    dev_old = _binomial_deviance(y, mu)
    beta = np.zeros(2, dtype=np.float64)
    converged = False
    max_iter = 50
    eps_tol = 1e-10

    for _it in range(max_iter):
        dmu = mu_eta(eta)
        var_mu = np.maximum(mu * (1.0 - mu), 1e-15)
        w = (dmu ** 2) / var_mu
        z = eta + (y - mu) / dmu

        sw = np.sqrt(np.maximum(w, 1e-30))
        Xw = X * sw[:, None]
        zw = z * sw
        beta_new, _, _, _ = np.linalg.lstsq(Xw, zw, rcond=None)
        eta_new = X @ beta_new
        mu_new = np.clip(linkinv(eta_new), 1e-15, 1.0 - 1e-15)
        dev_new = _binomial_deviance(y, mu_new)

        # Step-halving if deviance increased or non-finite (matches R glm.fit)
        if _it > 0 and (not math.isfinite(dev_new) or dev_new > dev_old + 1e-8):
            step_beta = beta_new.copy()
            for _halve in range(25):
                step_beta = 0.5 * (step_beta + beta)
                eta_try = X @ step_beta
                mu_try = np.clip(linkinv(eta_try), 1e-15, 1.0 - 1e-15)
                dev_try = _binomial_deviance(y, mu_try)
                if math.isfinite(dev_try) and dev_try <= dev_old + 1e-8:
                    beta_new = step_beta
                    eta_new = eta_try
                    mu_new = mu_try
                    dev_new = dev_try
                    break

        beta = beta_new
        eta = eta_new
        mu = mu_new
        if abs(dev_new - dev_old) / (0.1 + abs(dev_new)) < eps_tol:
            converged = True
            dev_old = dev_new
            break
        dev_old = dev_new

    # Final Fisher information covariance matrix
    dmu = mu_eta(eta)
    var_mu = np.maximum(mu * (1.0 - mu), 1e-15)
    w = (dmu ** 2) / var_mu
    xtwx = X.T @ (X * w[:, None])
    try:
        cov = np.linalg.inv(xtwx)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(xtwx)

    aic = float(dev_old + 2.0 * 2.0)
    return {
        "b0": float(beta[0]),
        "b1": float(beta[1]),
        "cov": cov.tolist(),
        "deviance": float(dev_old),
        "aic": aic,
        "converged": converged,
        "nUniqueY": int(len(np.unique(y))),
    }


def _pod_predict_link_se(fit: dict[str, Any], x_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b0, b1 = float(fit["b0"]), float(fit["b1"])
    cov = np.asarray(fit["cov"], dtype=np.float64)
    eta = b0 + b1 * x_vals
    var_eta = cov[0, 0] + 2.0 * cov[0, 1] * x_vals + cov[1, 1] * (x_vals ** 2)
    se = np.sqrt(np.maximum(var_eta, 0.0))
    return eta, se


def _pod_x_for_prob(fit: dict[str, Any], prob: float, link: str) -> float | None:
    if not (0.0 < prob < 1.0):
        return None
    b0, b1 = float(fit["b0"]), float(fit["b1"])
    if abs(b1) < 1e-15:
        return None
    _, linkfun, _ = _pod_link_funcs(link)
    eta = float(linkfun(prob))
    val = (eta - b0) / b1
    return val if math.isfinite(val) else None


def _pod_prob_for_x(fit: dict[str, Any], x_val: float, link: str) -> float | None:
    b0, b1 = float(fit["b0"]), float(fit["b1"])
    linkinv, _, _ = _pod_link_funcs(link)
    val = float(linkinv(b0 + b1 * x_val))
    return val if math.isfinite(val) else None


def _build_pod_detection_plot(
    x: np.ndarray,
    y: np.ndarray,
    fit: dict[str, Any],
    *,
    link: str,
    x_title: str,
    y_title: str,
    x_ticks_type: str,
    log_x: bool,
    show_data: bool,
    data_type: str,
    add_jitter: bool,
    show_density: bool,
    show_ci: bool,
    ci_level: float,
    h_asymps: list[tuple[str, float, float | None]],
    v_asymps: list[tuple[str, float, float | None]],
    row_ids: list[int] | None = None,
) -> alt.LayerChart:
    linkinv, _, _ = _pod_link_funcs(link)
    xmin, xmax = float(np.min(x)), float(np.max(x))
    span = xmax - xmin if xmax > xmin else 1.0

    if x_ticks_type == "dataAndModelBased":
        p01 = _pod_x_for_prob(fit, 0.01, link)
        p99 = _pod_x_for_prob(fit, 0.99, link)
        cands = [xmin, xmax]
        if p01 is not None and math.isfinite(p01) and abs(p01 - xmin) < 20.0 * span:
            cands.append(p01)
        if p99 is not None and math.isfinite(p99) and abs(p99 - xmax) < 20.0 * span:
            cands.append(p99)
        lo_x, hi_x = min(cands), max(cands)
    else:
        lo_x, hi_x = xmin, xmax

    pad_x = (hi_x - lo_x) * 0.05 if hi_x > lo_x else 0.5
    if log_x:
        lo_x = max(lo_x, float(np.min(x[x > 0.0])) * 0.8 if np.any(x > 0.0) else 1e-6)
        hi_x = max(hi_x * 1.1, lo_x * 10.0)
        x_grid = np.geomspace(lo_x, hi_x, 250)
        x_scale = alt.Scale(type="log", domain=[lo_x, hi_x])
    else:
        lo_x -= pad_x
        hi_x += pad_x
        x_grid = np.linspace(lo_x, hi_x, 250)
        x_scale = alt.Scale(domain=[lo_x, hi_x])

    jitter_w = 0.15
    y_lo, y_hi = 0.0, 1.0
    if (show_data and data_type == "points" and add_jitter) or show_density:
        y_lo = -jitter_w * 1.05
        y_hi = 1.0 + jitter_w * 1.05
    y_scale = alt.Scale(domain=[y_lo, y_hi])

    eta_g, se_g = _pod_predict_link_se(fit, x_grid)
    prob_g = np.asarray(linkinv(eta_g), dtype=np.float64)

    layers: list[alt.Chart] = []

    # 1. CI ribbon
    if show_ci:
        z_crit = float(stats.norm.ppf(1.0 - (1.0 - ci_level) / 2.0))
        ci_lo = np.asarray(linkinv(eta_g - z_crit * se_g), dtype=np.float64)
        ci_hi = np.asarray(linkinv(eta_g + z_crit * se_g), dtype=np.float64)
        df_ci = pl.DataFrame({"x": x_grid.tolist(), "lo": ci_lo.tolist(), "hi": ci_hi.tolist()})
        layers.append(
            alt.Chart(df_ci)
            .mark_area(color="#bdbdbd", opacity=0.4, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale),
                y=alt.Y("lo:Q", title=y_title, scale=y_scale),
                y2="hi:Q",
            )
        )
        for edge_col in ("lo", "hi"):
            layers.append(
                alt.Chart(df_ci)
                .mark_line(color="#444444", strokeDash=[4, 4], strokeWidth=1.0, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y(f"{edge_col}:Q", title=y_title, scale=y_scale),
                )
            )

    # 2. Covariate KDE densities at y<=0 and y>=1
    if show_density:
        x0 = x[y == 0.0]
        x1 = x[y == 1.0]
        dens_rows: list[dict[str, Any]] = []
        d0_y = None
        d1_y = None
        if len(x0) > 2 and float(np.std(x0)) > 0.0:
            try:
                d0_y = stats.gaussian_kde(x0)(x_grid)
            except Exception:
                d0_y = None
        if len(x1) > 2 and float(np.std(x1)) > 0.0:
            try:
                d1_y = stats.gaussian_kde(x1)(x_grid)
            except Exception:
                d1_y = None
        max_d = max(
            float(np.max(d0_y)) if d0_y is not None else 0.0,
            float(np.max(d1_y)) if d1_y is not None else 0.0,
        )
        if max_d > 0.0:
            if d0_y is not None:
                for xv, dv in zip(x_grid.tolist(), (-d0_y / max_d * jitter_w).tolist()):
                    dens_rows.append({"x": xv, "y": dv, "g": "0"})
            if d1_y is not None:
                for xv, dv in zip(x_grid.tolist(), (1.0 + d1_y / max_d * jitter_w).tolist()):
                    dens_rows.append({"x": xv, "y": dv, "g": "1"})
        if dens_rows:
            layers.append(
                alt.Chart(pl.DataFrame(dens_rows))
                .mark_line(color="#808080", strokeWidth=1.2, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    detail=alt.Detail("g:N"),
                )
            )

    # 3. Observed data (rug or points)
    if show_data:
        if data_type == "rug":
            rug_dict: dict[str, Any] = {"x": x.tolist(), "y": y.tolist()}
            if row_ids is not None:
                rug_dict["_row_id"] = row_ids
            df_rug = pl.DataFrame(rug_dict)
            layers.append(
                alt.Chart(df_rug)
                .mark_tick(orient="vertical", thickness=1.2, size=10, color="#666666", clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y("y:Q", title=y_title, scale=y_scale),
                )
            )
        else:
            if add_jitter:
                rng = np.random.default_rng(1)
                offsets = rng.uniform(0.01, jitter_w * 0.9, size=len(x))
                y_pts = np.where(y == 0.0, -offsets, 1.0 + offsets)
            else:
                y_pts = y.copy()
            pts_dict: dict[str, Any] = {"x": x.tolist(), "y": y_pts.tolist(), "outcome": y.tolist()}
            if row_ids is not None:
                pts_dict["_row_id"] = row_ids
            df_pts = pl.DataFrame(pts_dict)
            if "_row_id" in df_pts.columns:
                sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                layers.append(
                    alt.Chart(df_pts)
                    .mark_point(filled=True, fill="#9e9e9e", stroke="#222222", strokeWidth=0.6, size=36, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_title, scale=x_scale),
                        y=alt.Y("y:Q", title=y_title, scale=y_scale),
                        opacity=alt.condition(sel, alt.value(0.85), alt.value(0.25)),
                        tooltip=[
                            alt.Tooltip("x:Q", title=x_title, format=".4g"),
                            alt.Tooltip("outcome:Q", title="Outcome"),
                        ],
                    )
                    .add_params(sel)
                )
            else:
                layers.append(
                    alt.Chart(df_pts)
                    .mark_point(filled=True, fill="#9e9e9e", stroke="#222222", strokeWidth=0.6, size=36, opacity=0.8, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_title, scale=x_scale),
                        y=alt.Y("y:Q", title=y_title, scale=y_scale),
                        tooltip=[
                            alt.Tooltip("x:Q", title=x_title, format=".4g"),
                            alt.Tooltip("outcome:Q", title="Outcome"),
                        ],
                    )
                )

    # 4. Fitted POD curve
    df_curve = pl.DataFrame({"x": x_grid.tolist(), "prob": prob_g.tolist()})
    layers.append(
        alt.Chart(df_curve)
        .mark_line(color="#1f77b4", strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("prob:Q", title=y_title, scale=y_scale),
        )
    )

    # 5. Horizontal asymptotes (orange L-shapes)
    h_rows: list[dict[str, Any]] = []
    for idx_h, (lbl, y_a, x_a) in enumerate(h_asymps):
        if x_a is not None and math.isfinite(x_a):
            h_rows.extend(
                [
                    {"x": lo_x, "y": y_a, "g": f"h_{idx_h}_{lbl}", "ord": 0},
                    {"x": x_a, "y": y_a, "g": f"h_{idx_h}_{lbl}", "ord": 1},
                    {"x": x_a, "y": 0.0, "g": f"h_{idx_h}_{lbl}", "ord": 2},
                ]
            )
    if h_rows:
        layers.append(
            alt.Chart(pl.DataFrame(h_rows))
            .mark_line(color="#ff7f0e", strokeDash=[5, 3], strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                detail=alt.Detail("g:N"),
                order=alt.Order("ord:Q"),
            )
        )

    # 6. Vertical asymptotes (green L-shapes)
    v_rows: list[dict[str, Any]] = []
    for idx_v, (lbl, x_a, y_a) in enumerate(v_asymps):
        if y_a is not None and math.isfinite(y_a):
            v_rows.extend(
                [
                    {"x": lo_x, "y": y_a, "g": f"v_{idx_v}_{lbl}", "ord": 0},
                    {"x": x_a, "y": y_a, "g": f"v_{idx_v}_{lbl}", "ord": 1},
                    {"x": x_a, "y": 0.0, "g": f"v_{idx_v}_{lbl}", "ord": 2},
                ]
            )
    if v_rows:
        layers.append(
            alt.Chart(pl.DataFrame(v_rows))
            .mark_line(color="#2ca02c", strokeDash=[5, 3], strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                detail=alt.Detail("g:N"),
                order=alt.Order("ord:Q"),
            )
        )

    return alt.layer(*layers).properties(width=520, height=420)


@jasp.analysis("probabilityOfDetection", options_model=ProbabilityOfDetectionOptions)
def probability_of_detection(data: jasp.Dataset, opts: ProbabilityOfDetectionOptions) -> jasp.Report:
    report = jasp.Report()
    if not opts.outcome or not opts.covariate:
        return report

    cov_col = opts.covariate
    out_cols = list(opts.outcome)
    cov_base_label = decode_col(data, cov_col)
    cov_label = f"log({cov_base_label})" if opts.log_transformed_covariate else cov_base_label

    view = data.select([cov_col, *out_cols])
    df = view.to_polars(include_row_id=True)

    cov_raw = col_to_float_array(df[cov_col])
    out_raws = [col_to_str_list(df[oc]) for oc in out_cols]
    rids_raw = df["__row_id"].to_list()

    if np.any(np.isinf(cov_raw)):
        report.callout("pod_error_inf", f"Infinite values detected in {cov_base_label}.", level="error", title="Probability of Detection")
        return report

    # Listwise NA exclusion across covariate + all outcome columns
    keep = [
        i
        for i in range(df.height)
        if math.isfinite(cov_raw[i]) and all(out_raws[c][i] is not None for c in range(len(out_cols)))
    ]

    if len(keep) < 3:
        report.callout("pod_error_obs", "At least 3 complete observations are required.", level="error", title="Probability of Detection")
        return report

    x_base = np.array([cov_raw[i] for i in keep], dtype=np.float64)
    if float(np.var(x_base)) == 0.0:
        report.callout("pod_error_var", f"Variance is zero in {cov_base_label}.", level="error", title="Probability of Detection")
        return report

    if (opts.logarithmic_x_axis or opts.log_transformed_covariate) and np.any(x_base < 0.0):
        report.callout(
            "pod_error_neg",
            f"Negative values detected in {cov_base_label}, which is incompatible with logarithmic transformation or axis.",
            level="error",
            title="Probability of Detection",
        )
        return report

    # Validate each outcome column has <= 2 levels and gather canonical factor level ordering
    all_levels: list[str] = []
    for c_idx, oc in enumerate(out_cols):
        lvls_c = jasp.factor_levels(df[oc])
        obs_c = {str(out_raws[c_idx][i]) for i in keep}
        lvls_obs = [lv for lv in lvls_c if lv in obs_c]
        if len(lvls_obs) > 2:
            report.callout(
                "pod_error_levels",
                f"Outcome variable '{decode_col(data, oc)}' must have at most 2 levels (found {len(lvls_obs)}).",
                level="error",
                title="Probability of Detection",
            )
            return report
        for lv in lvls_obs:
            if lv not in all_levels:
                all_levels.append(lv)

    if len(all_levels) > 2:
        report.callout(
            "pod_error_levels",
            f"Combined outcomes must have at most 2 levels (found {len(all_levels)}).",
            level="error",
            title="Probability of Detection",
        )
        return report

    # Stack multiple outcome columns if repeated measures
    x_stacked = np.tile(x_base, len(out_cols))
    y_str_stacked = [str(out_raws[c][i]) for c in range(len(out_cols)) for i in keep]
    rids_stacked: list[int] | None = [int(rids_raw[i]) for i in keep] if len(out_cols) == 1 else None

    if opts.log_transformed_covariate:
        with np.errstate(divide="ignore", invalid="ignore"):
            x_log = np.log(x_stacked)
        fin_mask = np.isfinite(x_log)
        x_stacked = x_log[fin_mask]
        y_str_stacked = [ys for ys, ok in zip(y_str_stacked, fin_mask) if ok]
        if rids_stacked is not None:
            rids_stacked = [rid for rid, ok in zip(rids_stacked, fin_mask) if ok]

    if len(x_stacked) < 3:
        report.callout("pod_error_obs", "At least 3 finite observations are required after transformation.", level="error", title="Probability of Detection")
        return report

    # Reference level is 2nd level (e.g. "1" in ["0", "1"]), matching R `glm` binomial coding
    ref_level = all_levels[1] if len(all_levels) >= 2 else all_levels[0]
    y_num = np.array([1.0 if ys == ref_level else 0.0 for ys in y_str_stacked], dtype=np.float64)

    fit = _fit_pod_glm(x_stacked, y_num, opts.link_function)

    # 1. Parameter Estimates table
    param_fns: list[jasp.Footnote] = []
    if not fit["converged"]:
        param_fns.append(
            jasp.Footnote(
                id="pod_conv_warn",
                text="Warning. The IWLS algorithm did not converge. Interpret the results with caution.",
            )
        )
    if fit["nUniqueY"] == 1:
        only_cat = all_levels[0]
        param_fns.append(
            jasp.Footnote(
                id="pod_cat_warn",
                text=f"Warning. There is only one observed category ({only_cat}). The results are likely meaningless.",
            )
        )

    report.table(
        "parameter_estimates",
        "Parameter Estimates",
        columns=[
            jasp.TableColumn(key="parameters", label="Parameter", type="string"),
            jasp.TableColumn(key="estimates", label="Estimate", type="number"),
        ],
        rows=[
            {"parameters": "Intercept", "estimates": safe_float(fit["b0"])},
            {"parameters": cov_label, "estimates": safe_float(fit["b1"])},
        ],
        footnotes=param_fns,
    )

    # 2. Fit Table
    if opts.model_fit_table:
        report.table(
            "fit_table",
            "Fit Table",
            columns=[jasp.TableColumn(key="AIC", label="AIC", type="number")],
            rows=[{"AIC": safe_float(fit["aic"])}],
        )

    # Parse asymptotes
    h_asymps: list[tuple[str, float, float | None]] = []
    for idx_h, item in enumerate(opts.horizontal_asymptotes):
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("horizontalAsymptoteName") or f"Asymptote {idx_h + 1}")
        y_a = coerce_float(item.get("horizontalAsymptoteValue"), 0.5)
        x_a = _pod_x_for_prob(fit, y_a, opts.link_function)
        h_asymps.append((lbl, y_a, x_a))

    v_asymps: list[tuple[str, float, float | None]] = []
    for idx_v, item in enumerate(opts.vertical_asymptotes):
        if not isinstance(item, dict):
            continue
        lbl = str(
            item.get("verticallAsymptoteName")
            or item.get("verticalAsymptoteName")
            or f"Asymptote {idx_v + 1}"
        )
        x_a = coerce_float(item.get("verticalAsymptoteValue"), 0.5)
        y_a = _pod_prob_for_x(fit, x_a, opts.link_function)
        v_asymps.append((lbl, x_a, y_a))

    y_axis_label = f"Probability of detecting {ref_level}"

    # 3. Detection Plot
    det_chart = _build_pod_detection_plot(
        x_stacked,
        y_num,
        fit,
        link=opts.link_function,
        x_title=cov_label,
        y_title=y_axis_label,
        x_ticks_type=opts.x_axis_ticks_type,
        log_x=opts.logarithmic_x_axis,
        show_data=opts.detection_plot_data_display,
        data_type=opts.detection_plot_data_display_type,
        add_jitter=opts.detection_plot_data_display_type_points_jitter,
        show_density=opts.detection_plot_density_display,
        show_ci=opts.detection_plot_ci,
        ci_level=float(opts.detection_plot_ci_level),
        h_asymps=h_asymps,
        v_asymps=v_asymps,
        row_ids=rids_stacked,
    )
    report.plot("detection_plot", "Detection Plot", det_chart, width=520, height=420)

    # 4. Asymptote tables
    asymp_fns = (
        [
            jasp.Footnote(
                id="pod_log_x_fn",
                text="X-coordinates are on the natural-log scale, including entered values for vertical asymptotes.",
            )
        ]
        if opts.log_transformed_covariate
        else []
    )
    if h_asymps:
        report.table(
            "horizontal_asymptotes",
            "Horizontal asymptotes",
            columns=[
                jasp.TableColumn(key="label", label="Label", type="string"),
                jasp.TableColumn(key="x", label=cov_label, type="number"),
                jasp.TableColumn(key="y", label=y_axis_label, type="number"),
            ],
            rows=[{"label": lbl, "x": safe_float(x_a), "y": safe_float(y_a)} for lbl, y_a, x_a in h_asymps],
            footnotes=asymp_fns,
        )
    if v_asymps:
        report.table(
            "vertical_asymptotes",
            "Vertical asymptotes",
            columns=[
                jasp.TableColumn(key="label", label="Label", type="string"),
                jasp.TableColumn(key="x", label=cov_label, type="number"),
                jasp.TableColumn(key="y", label=y_axis_label, type="number"),
            ],
            rows=[{"label": lbl, "x": safe_float(x_a), "y": safe_float(y_a)} for lbl, x_a, y_a in v_asymps],
            footnotes=asymp_fns,
        )

    return report
