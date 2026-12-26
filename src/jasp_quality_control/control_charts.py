"""NEO JASP Quality Control — Control Charts (6 analyses).

Ports the 6 Control Charts analyses from Classic `jaspQualityControl` to NEO JASP Python NG:
1. `variablesChartsSubgroups` (X-bar & s, X-bar & R, warning limits, Phase 2, stages, Nelson rules)
2. `variablesChartsIndividuals` (X-mR chart, moving range length k, recurring stages, ACF plot)
3. `attributesCharts` (p, np, Laney p', c, u, Laney u', attributes X-mR, active-family validation)
4. `timeWeightedCharts` (CUSUM and EWMA charts, individual/manual/grouping/wide, stages)
5. `rareEventCharts` (G-chart with Benneyan Rule 9, T-chart with Weibull/Exponential MLE, date/time parsing)
6. `multivariateControlCharts` (Hotelling's T² Phase I Beta & Phase II F limits + `output_column` export)
"""

from __future__ import annotations

import datetime
import math
import re
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import stats

import jasp

from ._common import (
    ControlChartRulesMixin,
    QcDataError,
    _temporal_index_axis,
    append_unit_to_title,
    build_control_chart_plot,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    col_to_float_array,
    col_to_str_list,
    control_chart_calculations,
    control_chart_label_value,
    d2_const,
    d3_const,
    decode_col,
    get_rule_list_individual_charts,
    get_rule_list_subgroup_charts,
    is_temporal_column,
    qc_remove_trailing_empty_rows,
    remove_observations_without_stage_manual_subgroups,
    reshape_subgroup_long_to_wide,
    resolve_measurement_unit,
    safe_float,
    slug,
)


# ---------------------------------------------------------------------------
# Shared Report Metadata Mixins & Helpers
# ---------------------------------------------------------------------------


class _StandardReportMixin(BaseModel):
    """Report metadata fields shared by Subgroups, Individuals, Time-Weighted, and Rare-Event QMLs."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    report: bool = Field(default=False, alias="report")
    report_meta_data: bool = Field(default=True, alias="reportMetaData")
    report_title: bool = Field(default=True, alias="reportTitle")
    report_title_text: str = Field(default="", alias="reportTitleText")
    report_chart_name: bool = Field(default=True, alias="reportChartName")
    report_chart_name_text: str = Field(default="", alias="reportChartNameText")
    report_subtitle: bool = Field(default=True, alias="reportSubtitle")
    report_subtitle_text: str = Field(default="", alias="reportSubtitleText")
    report_measurement_name: bool = Field(default=True, alias="reportMeasurementName")
    report_measurement_name_text: str = Field(default="", alias="reportMeasurementNameText")
    report_footnote: bool = Field(default=True, alias="reportFootnote")
    report_footnote_text: str = Field(default="", alias="reportFootnoteText")
    report_location: bool = Field(default=True, alias="reportLocation")
    report_location_text: str = Field(default="", alias="reportLocationText")
    report_date: bool = Field(default=True, alias="reportDate")
    report_date_text: str = Field(default="", alias="reportDateText")
    report_performed_by: bool = Field(default=True, alias="reportPerformedBy")
    report_performed_by_text: str = Field(default="", alias="reportPerformedByText")
    report_print_date: bool = Field(default=True, alias="reportPrintDate")
    report_print_date_text: str = Field(default="", alias="reportPrintDateText")


def _build_standard_report_metadata_rows(opts: _StandardReportMixin) -> list[dict[str, Any]]:
    if not opts.report_meta_data:
        return []
    pairs = [
        (opts.report_chart_name, "Chart name", opts.report_chart_name_text),
        (opts.report_subtitle, "Sub-title", opts.report_subtitle_text),
        (opts.report_measurement_name, "Measurement name", opts.report_measurement_name_text),
        (opts.report_footnote, "Footnote", opts.report_footnote_text),
        (opts.report_location, "Location", opts.report_location_text),
        (opts.report_date, "Date", opts.report_date_text),
        (opts.report_performed_by, "Performed by", opts.report_performed_by_text),
        (opts.report_print_date, "Print date", opts.report_print_date_text),
    ]
    return [{"field": label, "value": val} for enabled, label, val in pairs if enabled]


def _col(key: str, label: str, col_type: Literal["string", "number", "int", "pvalue", "percent", "boolean"] = "number") -> jasp.TableColumn:
    return jasp.TableColumn(key=key, label=label, type=col_type)


def _fn(fn_id: str, text: str) -> jasp.Footnote:
    return jasp.Footnote(id=slug(fn_id), text=text)


def _emit_report_metadata_table(
    report: jasp.Report,
    node_id: str,
    title: str,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return
    report.table(
        node_id,
        title=title,
        columns=[
            _col("field", "Field", "string"),
            _col("value", "Value", "string"),
        ],
        rows=rows,
    )


def _format_empty_stages_note(empty_stages: Sequence[str]) -> str | None:
    if not empty_stages:
        return None
    if len(empty_stages) == 1:
        return f"Stage {empty_stages[0]} has no observations, so no control limits are shown for it."
    return f"Stages {', '.join(empty_stages)} have no observations, so no control limits are shown for them."


_CC_TEST_TITLES: dict[str, str] = {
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

_CC_PLOT_TYPE_NAMES: dict[str, str] = {
    "xBar": "x-bar",
    "R": "range",
    "I": "individuals",
    "MR": "moving range",
    "MMR": "moving range",
    "s": "s",
    "cusum": "cumulative sum",
    "ewma": "exponentially weighted moving average",
    "g": "g",
    "t": "t",
}


def _emit_control_chart_table(
    report: jasp.Report,
    node_id: str,
    calc: dict[str, Any],
    plot_type: str,
    *,
    stage_title: str = "",
    table_labels: list[str] | None = None,
) -> None:
    t_name = _CC_PLOT_TYPE_NAMES.get(plot_type, plot_type)
    title = f"Test results for {t_name} chart"
    v_list = calc["violationTable"]
    n_points = int(calc["nPoints"])
    has_stages = bool(stage_title)

    combined: dict[str, list[Any]] = {}
    for st_tbl in v_list:
        if not any(len(v) > 0 for k, v in st_tbl.items() if k != "stage"):
            continue
        for k, vals in st_tbl.items():
            combined.setdefault(k, []).extend(vals)

    active_tests = [
        k for k in _CC_TEST_TITLES
        if k in combined and any(v is not None for v in combined[k])
    ]
    if not active_tests:
        report.table(
            node_id,
            title=title,
            columns=[_col("noViolations", "Tests", "string")],
            rows=[{"noViolations": "No test violations occurred."}],
            footnotes=[],
        )
        return

    n_rows = max(len(combined[k]) for k in active_tests)
    cols: list[jasp.TableColumn] = []
    if has_stages:
        cols.append(_col("stage", stage_title, "string"))
    for k in active_tests:
        cols.append(_col(k, _CC_TEST_TITLES[k], "string"))

    rows: list[dict[str, Any]] = []
    split_pt = n_points // 2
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
            pt_lbl = pt_i
            if plot_type == "cusum":
                pt_lbl = pt_i if pt_i <= split_pt else pt_i - split_pt
            fmt = f"Point {pt_lbl}"
            if plot_type == "cusum":
                fmt += " - upper" if pt_i <= split_pt else " - lower"
            if table_labels is not None and 1 <= pt_lbl <= len(table_labels):
                lbl = table_labels[pt_lbl - 1]
                fmt += f" ({'' if lbl is None else lbl})"
            row[k] = fmt
        rows.append(row)

    report.table(
        node_id,
        title=title,
        columns=cols,
        rows=rows,
        footnotes=[_fn(f"{node_id}_fn", "Points where a test failed.")],
    )


def _check_multi_stage_subgroups(
    stages: list[str | None],
    *,
    subgroup_size_type: str,
    manual_k: int,
    subgroup_vals: list[str | None] | None,
) -> bool:
    """Mirror the multi-stage subgroup warning check in variablesChartsSubgroups.R & TimeWeightedCharts.R."""
    if subgroup_size_type == "manual":
        k = max(1, int(manual_k))
        for start in range(0, len(stages), k):
            chunk = [s for s in stages[start : start + k] if s is not None]
            if len(set(chunk)) > 1:
                return True
        return False
    if subgroup_size_type == "groupingVariable" and subgroup_vals is not None:
        seen_by_sg: dict[str, set[str]] = {}
        for sg, st in zip(subgroup_vals, stages):
            if sg is None or st is None:
                continue
            bucket = seen_by_sg.setdefault(sg, set())
            bucket.add(st)
            if len(bucket) > 1:
                return True
    return False


def _has_infinity(arr: np.ndarray) -> bool:
    return bool(np.any(np.isinf(arr)))


# ---------------------------------------------------------------------------
# Cached computation steps (`@jasp.step(cache="auto")`)
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _step_control_chart_calc(
    mat: np.ndarray,
    plot_type: str,
    rule_list: dict[str, dict[str, Any] | None],
    stages: list[str | None] | None,
    xbar_sd_type: Literal["r", "s", "pooled"],
    n_sigmas_control_limits: float,
    phase2: bool,
    phase2_mu: float | None,
    phase2_sd: float | None,
    fixed_subgroup_size: int | None,
    warning_limits: bool,
    moving_range_length: int,
    stages_separate_calculation: bool,
    stages_as_runs: bool,
    unbiasing_constant_used: bool,
    cusum_shift_size: float,
    cusum_target: float,
    ewma_lambda: float,
    phase2_g_proportion: float | None,
    t_chart_distribution: str,
    phase2_t_shape: float,
    phase2_t_scale: float,
) -> dict[str, Any]:
    """CAS-cached wrapper around `control_chart_calculations`."""
    res = control_chart_calculations(
        mat,
        plot_type,
        rule_list=rule_list,
        stages=stages,
        xbar_sd_type=xbar_sd_type,
        n_sigmas_control_limits=n_sigmas_control_limits,
        phase2=phase2,
        phase2_mu=phase2_mu,
        phase2_sd=phase2_sd,
        fixed_subgroup_size=fixed_subgroup_size,
        warning_limits=warning_limits,
        moving_range_length=moving_range_length,
        stages_separate_calculation=stages_separate_calculation,
        stages_as_runs=stages_as_runs,
        unbiasing_constant_used=unbiasing_constant_used,
        cusum_shift_size=cusum_shift_size,
        cusum_target=cusum_target,
        ewma_lambda=ewma_lambda,
        phase2_g_proportion=phase2_g_proportion,
        t_chart_distribution=t_chart_distribution,
        phase2_t_shape=phase2_t_shape,
        phase2_t_scale=phase2_t_scale,
    )
    # Ensure msgpack-native scalar types throughout
    sd_val = safe_float(res.get("sd"))
    res["sd"] = sd_val
    return res


@jasp.step(cache="auto")
def _step_autocorrelation(
    values: np.ndarray,
    max_lags: int,
    ci_level: float,
) -> dict[str, Any]:
    """Exact Bartlett MA autocorrelation function matching `stats::acf(..., ci.type='ma')`."""
    x = np.asarray(values, dtype=np.float64).ravel()
    n = len(x)
    eff_lags = max(1, min(int(max_lags), n - 1))
    xc = x - float(np.mean(x))
    denom = float(np.sum(xc ** 2))
    acf_vals = np.empty(eff_lags + 1, dtype=np.float64)
    acf_vals[0] = 1.0
    for lag in range(1, eff_lags + 1):
        if denom > 0.0:
            acf_vals[lag] = float(np.sum(xc[: n - lag] * xc[lag:]) / denom)
        else:
            acf_vals[lag] = 0.0

    # Mirror variablesChartsIndividuals.R lines 209-213:
    # lag.acf = [0, 0, acf[1], acf[2], ..., acf[eff_lags - 1]]
    lag_acf = np.zeros(eff_lags + 1, dtype=np.float64)
    if eff_lags >= 2:
        lag_acf[2:] = acf_vals[1:eff_lags]
    cumsum_sq = np.cumsum(lag_acf ** 2)
    acf_std = np.sqrt((1.0 / float(n)) * (1.0 + 2.0 * cumsum_sq))
    acf_std[0] = 0.0

    z_crit = float(stats.norm.ppf((1.0 + ci_level) / 2.0))
    upper = z_crit * acf_std
    lower = -z_crit * acf_std
    return {
        "lags": list(range(eff_lags + 1)),
        "acf": [float(v) for v in acf_vals],
        "acf_std": [float(v) for v in acf_std],
        "upper": [float(v) for v in upper],
        "lower": [float(v) for v in lower],
        "n": int(n),
    }


def _build_autocorrelation_plot(acf_res: dict[str, Any], *, width: int = 580, height: int = 320) -> alt.LayerChart:
    lags = acf_res["lags"]
    acf = acf_res["acf"]
    upper = acf_res["upper"]
    lower = acf_res["lower"]
    max_lag = max(lags) if lags else 1
    df = pl.DataFrame({"lag": lags, "acf": acf, "upper": upper, "lower": lower})
    x_enc = alt.X("lag:Q", title="Lag", scale=alt.Scale(domain=[-0.5, max_lag + 0.5]))
    y_scale = alt.Scale(domain=[-1.0, 1.0])

    bars = (
        alt.Chart(df)
        .mark_bar(color="#4373B6", width=8, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("acf:Q", title="Autocorrelation", scale=y_scale),
            tooltip=[
                alt.Tooltip("lag:Q", title="Lag"),
                alt.Tooltip("acf:Q", title="Autocorrelation", format=".4f"),
            ],
        )
    )
    zero_line = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color="#2ca02c", strokeWidth=1.5, clip=True)
        .encode(y=alt.Y("y:Q", title="Autocorrelation", scale=y_scale))
    )
    upper_line = (
        alt.Chart(df)
        .mark_line(color="#d62728", strokeWidth=1.5, clip=True)
        .encode(x=x_enc, y=alt.Y("upper:Q", title="Autocorrelation", scale=y_scale))
    )
    lower_line = (
        alt.Chart(df)
        .mark_line(color="#d62728", strokeWidth=1.5, clip=True)
        .encode(x=x_enc, y=alt.Y("lower:Q", title="Autocorrelation", scale=y_scale))
    )
    return alt.layer(bars, zero_line, upper_line, lower_line).properties(width=width, height=height)


# ===========================================================================
# 1. variablesChartsSubgroups
# ===========================================================================


class VariablesChartsSubgroupsOptions(ControlChartRulesMixin, _StandardReportMixin):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    data_format: str = Field(default="longFormat", alias="dataFormat")
    measurement_long_format: str = Field(default="", alias="measurementLongFormat")
    subgroup: str = Field(default="", alias="subgroup")
    stages_long_format: str = Field(default="", alias="stagesLongFormat")
    measurements_wide_format: list[str] = Field(default_factory=list, alias="measurementsWideFormat")
    axis_labels: str = Field(default="", alias="axisLabels")
    stages_wide_format: str = Field(default="", alias="stagesWideFormat")

    subgroup_size_type: str = Field(default="manual", alias="subgroupSizeType")
    manual_subgroup_size_value: float = Field(default=5.0, alias="manualSubgroupSizeValue")
    grouping_variable_method: str = Field(default="newLabel", alias="groupingVariableMethod")

    subgroup_size_unequal: str = Field(default="actualSizes", alias="subgroupSizeUnequal")
    fixed_subgroup_size_value: int = Field(default=5, alias="fixedSubgroupSizeValue")

    chart_type: str = Field(default="xBarAndS", alias="chartType")
    warning_limits: bool = Field(default=False, alias="warningLimits")
    known_parameters: bool = Field(default=False, alias="knownParameters")
    known_parameters_mean: float = Field(default=0.0, alias="knownParametersMean")
    known_parameters_sd: float = Field(default=3.0, alias="knownParametersSd")

    xbar_and_s_unbiasing_constant: bool = Field(default=True, alias="xBarAndSUnbiasingConstant")
    control_limits_number_of_sigmas: float = Field(default=3.0, alias="controlLimitsNumberOfSigmas")

    @field_validator(
        "measurement_long_format",
        "subgroup",
        "stages_long_format",
        "axis_labels",
        "stages_wide_format",
        mode="before",
    )
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("measurements_wide_format", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "manual_subgroup_size_value",
        "known_parameters_mean",
        "known_parameters_sd",
        "control_limits_number_of_sigmas",
        mode="before",
    )
    @classmethod
    def _coerce_f(cls, v: Any) -> float:
        return coerce_float(v, 0.0)

    @field_validator("fixed_subgroup_size_value", mode="before")
    @classmethod
    def _coerce_i(cls, v: Any) -> int:
        return coerce_int(v, 5)


@jasp.analysis("variablesChartsSubgroups", options_model=VariablesChartsSubgroupsOptions)
def variables_charts_subgroups(
    data: jasp.Dataset,
    opts: VariablesChartsSubgroupsOptions,
) -> jasp.Report:
    report = jasp.Report()
    wide_format = opts.data_format == "wideFormat"

    if wide_format:
        measurements = [c for c in opts.measurements_wide_format if c]
        stages_col = opts.stages_wide_format
        axis_col = opts.axis_labels
        subgroup_col = ""
        ready = len(measurements) > 1
    else:
        measurements = [opts.measurement_long_format] if opts.measurement_long_format else []
        stages_col = opts.stages_long_format
        axis_col = ""
        subgroup_col = opts.subgroup
        if opts.subgroup_size_type == "manual":
            ready = len(measurements) == 1
        elif opts.subgroup_size_type == "groupingVariable":
            ready = len(measurements) == 1 and bool(subgroup_col)
        else:
            ready = False

    if not ready:
        report.callout(
            "not_ready",
            "Assign measurement column(s) to generate variable control charts for subgroups.",
            level="info",
            title="Control charts",
        )
        return report

    cols_needed: list[str] = []
    for c in [*measurements, stages_col, axis_col, subgroup_col]:
        if c and c not in cols_needed:
            cols_needed.append(c)
    df = data.select(cols_needed).to_polars()

    meas_unit = resolve_measurement_unit(data, df, *measurements)
    label_src_col = axis_col if wide_format else (subgroup_col if opts.subgroup_size_type == "groupingVariable" else "")
    is_temp_labels = is_temporal_column(data, df, label_src_col)
    mat = np.column_stack([col_to_float_array(df.get_column(c), duration_unit=meas_unit) for c in measurements])
    if _has_infinity(mat):
        report.callout(
            "infinity_error",
            "Infinite values detected in the measurement column(s); control charts cannot be computed.",
            level="error",
            title="Control charts",
        )
        return report

    stage_vals: list[str | None] | None = col_to_str_list(df.get_column(stages_col)) if stages_col else None
    axis_vals: list[str | None] | None = col_to_str_list(df.get_column(axis_col)) if axis_col else None
    subgroup_vals: list[str | None] | None = (
        col_to_str_list(df.get_column(subgroup_col)) if (not wide_format and subgroup_col) else None
    )

    # Trim trailing completely empty rows (wideFormat or manual longFormat)
    # In manual mode, do NOT include leftover subgroup column so it cannot keep trailing empty rows.
    if wide_format or opts.subgroup_size_type == "manual":
        extra_labels: list[Sequence[str | None]] = []
        if stage_vals is not None:
            extra_labels.append(stage_vals)
        if wide_format and axis_vals is not None:
            extra_labels.append(axis_vals)
        mat, last_idx = qc_remove_trailing_empty_rows(mat, extra_label_cols=extra_labels)
        if stage_vals is not None:
            stage_vals = stage_vals[:last_idx]
        if axis_vals is not None:
            axis_vals = axis_vals[:last_idx]
        if subgroup_vals is not None:
            subgroup_vals = subgroup_vals[:last_idx]

    manual_k = max(2, int(round(opts.manual_subgroup_size_value)))
    plot_notes: list[str] = []

    if stage_vals is not None:
        if not wide_format and _check_multi_stage_subgroups(
            stage_vals,
            subgroup_size_type=opts.subgroup_size_type,
            manual_k=manual_k,
            subgroup_vals=subgroup_vals,
        ):
            plot_notes.append("One or more subgroups are assigned to more than one stage, only first stage is considered.")

        n_dropped_stage = sum(1 for s in stage_vals if s is None)
        if n_dropped_stage > 0:
            if not wide_format and opts.subgroup_size_type == "manual":
                new_vals, stage_vals = remove_observations_without_stage_manual_subgroups(
                    mat[:, 0],
                    stage_vals,
                    manual_k,
                )
                mat = new_vals.reshape(-1, 1)
            else:
                keep = [i for i, s in enumerate(stage_vals) if s is not None]
                mat = mat[keep]
                stage_vals = [stage_vals[i] for i in keep]
                if axis_vals is not None:
                    axis_vals = [axis_vals[i] for i in keep]
                if subgroup_vals is not None:
                    subgroup_vals = [subgroup_vals[i] for i in keep]
            removal_type = "subgroup(s)" if wide_format else "observation(s)"
            plot_notes.append(f"Removed {n_dropped_stage} {removal_type} that were not assigned to any stage.")

    if not wide_format and opts.subgroup_size_type == "groupingVariable" and subgroup_vals is not None:
        n_dropped_sg = sum(1 for g in subgroup_vals if g is None)
        if n_dropped_sg > 0:
            keep = [i for i, g in enumerate(subgroup_vals) if g is not None]
            mat = mat[keep]
            subgroup_vals = [subgroup_vals[i] for i in keep]
            if stage_vals is not None:
                stage_vals = [stage_vals[i] for i in keep]
            plot_notes.append(f"Removed {n_dropped_sg} observation(s) that were not assigned to any subgroups.")

    # Reshape long -> wide
    if not wide_format:
        sg_title = decode_col(data, subgroup_col) if subgroup_col else "Sample"
        reshaped = reshape_subgroup_long_to_wide(
            mat[:, 0] if mat.size > 0 else np.array([], dtype=np.float64),
            stages=stage_vals,
            subgroup_vals=subgroup_vals,
            subgroup_size_type=opts.subgroup_size_type,
            manual_subgroup_size=manual_k,
            subgroup_variable_method=opts.grouping_variable_method,
            subgroup_var_title=sg_title,
        )
        mat = reshaped["matrix"]
        stage_vals = reshaped["stages"]
        axis_labels: list[str] | None = reshaped["axis_labels"]
        x_axis_title: str = reshaped["x_axis_title"]
    else:
        if axis_col and axis_vals is not None:
            x_axis_title = decode_col(data, axis_col)
            axis_labels = ["" if v is None else v for v in axis_vals]
        else:
            x_axis_title = "Sample"
            axis_labels = None

    # Size-1 subgroups guard
    max_obs_per_row = int(np.max(np.sum(np.isfinite(mat), axis=1))) if mat.size > 0 else 0
    if mat.shape[0] == 0 or mat.shape[1] <= 1 or max_obs_per_row <= 1:
        report.callout(
            "subgroup_size_one_error",
            "All subgroups are of size 1. Variables charts for subgroups cannot be calculated. "
            "Use variables charts for individuals.",
            level="error",
            title="Control charts",
        )
        return report

    second_plot_type: Literal["R", "s"] = "R" if opts.chart_type == "xBarAndR" else "s"
    if mat.shape[1] > 5 and second_plot_type == "R":
        plot_notes.append("Subgroup size is >5, results may be biased. An s-chart is recommended.")

    if mat.shape[1] > 50 and second_plot_type == "R":
        report.callout(
            "subgroup_size_gt_50_error",
            "Subgroup size is >50, R chart calculation is not possible. Use S-chart instead.",
            level="error",
            title=f"X-bar & {second_plot_type} control chart",
        )
        return report

    xbar_sd_type: Literal["r", "s"] = "r" if second_plot_type == "R" else "s"
    fixed_sg = max(2, int(opts.fixed_subgroup_size_value)) if opts.subgroup_size_unequal == "fixedSubgroupSize" else None
    n_sigmas = max(1.0, float(opts.control_limits_number_of_sigmas))
    rule_list_1 = get_rule_list_subgroup_charts(opts, "xBar")
    rule_list_2 = get_rule_list_subgroup_charts(opts, second_plot_type)

    xbar_calc = _step_control_chart_calc(
        mat,
        "xBar",
        rule_list_1,
        stage_vals,
        xbar_sd_type,
        n_sigmas,
        bool(opts.known_parameters),
        float(opts.known_parameters_mean) if opts.known_parameters else None,
        float(opts.known_parameters_sd) if opts.known_parameters else None,
        fixed_sg,
        bool(opts.warning_limits),
        2,
        True,
        True,
        bool(opts.xbar_and_s_unbiasing_constant),
        0.5,
        0.0,
        0.3,
        None,
        "weibull",
        1.0,
        3.0,
    )
    second_calc = _step_control_chart_calc(
        mat,
        second_plot_type,
        rule_list_2,
        stage_vals,
        xbar_sd_type,
        n_sigmas,
        bool(opts.known_parameters),
        None,
        float(opts.known_parameters_sd) if opts.known_parameters else None,
        fixed_sg,
        False,
        2,
        True,
        True,
        bool(opts.xbar_and_s_unbiasing_constant),
        0.5,
        0.0,
        0.3,
        None,
        "weibull",
        1.0,
        3.0,
    )

    empty_note = _format_empty_stages_note(xbar_calc.get("emptyStages", []))
    if empty_note:
        plot_notes.append(empty_note)

    xbar_chart = build_control_chart_plot(
        xbar_calc,
        "xBar",
        x_axis_title=x_axis_title,
        phase2=bool(opts.known_parameters),
        warning_limits=bool(opts.warning_limits),
        axis_labels=axis_labels,
        is_temporal_labels=is_temp_labels,
        y_unit=meas_unit,
        title="X-bar chart",
        width=580,
        height=260,
    )
    second_chart = build_control_chart_plot(
        second_calc,
        second_plot_type,
        x_axis_title=x_axis_title,
        phase2=bool(opts.known_parameters),
        axis_labels=axis_labels,
        is_temporal_labels=is_temp_labels,
        y_unit=meas_unit,
        title=f"{second_plot_type} chart",
        width=580,
        height=260,
    )
    combined_chart = alt.vconcat(xbar_chart, second_chart)
    stage_title = decode_col(data, stages_col) if stages_col else ""

    if opts.report:
        rep_title = (
            (opts.report_title_text or "Variables Chart for Subgroups Report")
            if opts.report_title
            else "Variables Chart for Subgroups Report"
        )
        _emit_report_metadata_table(
            report,
            "report_metadata",
            rep_title,
            _build_standard_report_metadata_rows(opts),
        )
        report.plot("report_plot", rep_title, combined_chart, width=620, height=560)
        if plot_notes:
            report.callout("report_note", "\n".join(plot_notes), level="info", title="Note")
        return report

    report.plot(
        "control_charts_plot",
        f"X-bar & {second_plot_type} control chart",
        combined_chart,
        width=620,
        height=560,
    )
    if plot_notes:
        report.callout("plot_note", "\n".join(plot_notes), level="info", title="Note")

    _emit_control_chart_table(
        report,
        "xbar_table",
        xbar_calc,
        "xBar",
        stage_title=stage_title,
        table_labels=axis_labels,
    )
    _emit_control_chart_table(
        report,
        "second_table",
        second_calc,
        second_plot_type,
        stage_title=stage_title,
        table_labels=axis_labels,
    )
    return report


# ===========================================================================
# 2. variablesChartsIndividuals
# ===========================================================================


class VariablesChartsIndividualsOptions(ControlChartRulesMixin, _StandardReportMixin):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    measurement: str = Field(default="", alias="measurement")
    axis_labels: str = Field(default="", alias="axisLabels")
    stage: str = Field(default="", alias="stage")

    xmr_chart: bool = Field(default=True, alias="xmrChart")
    xmr_chart_moving_range_length: float = Field(default=2.0, alias="xmrChartMovingRangeLength")
    autocorrelation_plot: bool = Field(default=False, alias="autocorrelationPlot")
    autocorrelation_plot_lags_number: float = Field(default=25.0, alias="autocorrelationPlotLagsNumber")
    autocorrelation_plot_ci_level: float = Field(default=0.95, alias="autocorrelationPlotCiLevel")

    report_imr_chart: bool = Field(default=True, alias="reportIMRChart")
    report_autocorrelation_chart: bool = Field(default=False, alias="reportAutocorrelationChart")
    control_limits_number_of_sigmas: float = Field(default=3.0, alias="controlLimitsNumberOfSigmas")

    @field_validator("measurement", "axis_labels", "stage", mode="before")
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "xmr_chart_moving_range_length",
        "autocorrelation_plot_lags_number",
        "autocorrelation_plot_ci_level",
        "control_limits_number_of_sigmas",
        mode="before",
    )
    @classmethod
    def _coerce_f(cls, v: Any) -> float:
        return coerce_float(v, 0.0)


@jasp.analysis("variablesChartsIndividuals", options_model=VariablesChartsIndividualsOptions)
def variables_charts_individuals(
    data: jasp.Dataset,
    opts: VariablesChartsIndividualsOptions,
) -> jasp.Report:
    report = jasp.Report()
    if not opts.measurement:
        report.callout(
            "not_ready",
            "Assign a Measurement variable to generate variables charts for individuals.",
            level="info",
            title="Variables Charts for Individuals",
        )
        return report

    cols_needed = [c for c in (opts.measurement, opts.stage, opts.axis_labels) if c]
    cols_needed = list(dict.fromkeys(cols_needed))
    df = data.select(cols_needed).to_polars()

    meas_unit = resolve_measurement_unit(data, df, opts.measurement)
    is_temp_labels = is_temporal_column(data, df, opts.axis_labels)
    vals = col_to_float_array(df.get_column(opts.measurement), duration_unit=meas_unit)
    if _has_infinity(vals):
        report.callout(
            "infinity_error",
            "Infinite values detected in the measurement column; control charts cannot be computed.",
            level="error",
            title="Variables Charts for Individuals",
        )
        return report

    if int(np.sum(np.isfinite(vals))) < 2:
        report.callout(
            "insufficient_obs",
            "At least 2 non-missing observations are required for variables charts for individuals.",
            level="error",
            title="Variables Charts for Individuals",
        )
        return report

    stage_vals: list[str | None] | None = col_to_str_list(df.get_column(opts.stage)) if opts.stage else None
    axis_vals: list[str | None] | None = col_to_str_list(df.get_column(opts.axis_labels)) if opts.axis_labels else None
    dropped_stage_note: str | None = None

    if stage_vals is not None:
        n_dropped = sum(1 for s in stage_vals if s is None)
        if n_dropped > 0:
            keep = [i for i, s in enumerate(stage_vals) if s is not None]
            vals = vals[keep]
            stage_vals = [stage_vals[i] for i in keep]
            if axis_vals is not None:
                axis_vals = [axis_vals[i] for i in keep]
            dropped_stage_note = f"Removed {n_dropped} observation(s) that were not assigned to any Stage."

    x_axis_title = decode_col(data, opts.axis_labels) if opts.axis_labels else "Sample"
    table_labels = (["" if v is None else v for v in axis_vals] if axis_vals is not None else None)
    stage_title = decode_col(data, opts.stage) if opts.stage else ""
    meas_disp = decode_col(data, opts.measurement)

    mr_len = max(2, int(round(opts.xmr_chart_moving_range_length)))
    n_sigmas = max(1.0, float(opts.control_limits_number_of_sigmas))
    rule_i = get_rule_list_individual_charts(opts, "I")
    rule_mr = get_rule_list_individual_charts(opts, "MR")

    want_xmr = opts.report_imr_chart if opts.report else opts.xmr_chart
    want_acf = opts.report_autocorrelation_chart if opts.report else opts.autocorrelation_plot

    if opts.report:
        n_elements = (
            (2 if opts.report_imr_chart else 0)
            + (1 if opts.report_autocorrelation_chart else 0)
            + (1 if opts.report_meta_data else 0)
        )
        if n_elements == 0:
            report.callout(
                "report_empty",
                "No report components selected.",
                level="error",
                title="Variables Chart for Individuals Report",
            )
            return report

        rep_title = (
            (opts.report_title_text or "Variables Chart for Individuals Report")
            if opts.report_title
            else "Variables Chart for Individuals Report"
        )
        _emit_report_metadata_table(
            report,
            "report_metadata",
            rep_title,
            _build_standard_report_metadata_rows(opts),
        )

    mat = vals.reshape(-1, 1)

    if want_xmr:
        try:
            i_calc = _step_control_chart_calc(
                mat,
                "I",
                rule_i,
                stage_vals,
                "r",
                n_sigmas,
                False,
                None,
                None,
                None,
                False,
                mr_len,
                True,
                True,
                True,
                0.5,
                0.0,
                0.3,
                None,
                "weibull",
                1.0,
                3.0,
            )
            mr_calc = _step_control_chart_calc(
                mat,
                "MR",
                rule_mr,
                stage_vals,
                "r",
                n_sigmas,
                False,
                None,
                None,
                None,
                False,
                mr_len,
                True,
                True,
                True,
                0.5,
                0.0,
                0.3,
                None,
                "weibull",
                1.0,
                3.0,
            )
        except QcDataError as exc:
            report.callout(
                "xmr_chart_error",
                str(exc),
                level="error",
                title="X-mR control chart",
            )
        else:
            i_plot = build_control_chart_plot(
                i_calc,
                "I",
                x_axis_title=x_axis_title,
                axis_labels=table_labels,
                is_temporal_labels=is_temp_labels,
                y_unit=meas_unit,
                title="Individuals chart",
                width=580,
                height=260,
            )
            mr_plot = build_control_chart_plot(
                mr_calc,
                "MR",
                x_axis_title=x_axis_title,
                axis_labels=table_labels,
                is_temporal_labels=is_temp_labels,
                y_unit=meas_unit,
                title="Moving range chart",
                width=580,
                height=260,
            )
            combined = alt.vconcat(i_plot, mr_plot)
            report.plot(
                "xmr_plot",
                "X-mR control chart",
                combined,
                width=620,
                height=560,
            )
            if not opts.report:
                if dropped_stage_note:
                    report.callout("stage_note", dropped_stage_note, level="info", title="Note")
                _emit_control_chart_table(
                    report,
                    "table_i",
                    i_calc,
                    "I",
                    stage_title=stage_title,
                    table_labels=table_labels,
                )
                _emit_control_chart_table(
                    report,
                    "table_mr",
                    mr_calc,
                    "MR",
                    stage_title=stage_title,
                    table_labels=table_labels,
                )

    if want_acf:
        if not np.all(np.isfinite(vals)):
            report.callout(
                "autocorrelation_error",
                f"Autocorrelation plot requires uninterrupted series of values. Missing values detected in {meas_disp}.",
                level="error",
                title="Autocorrelation plot",
            )
        else:
            lags_n = max(1, int(round(opts.autocorrelation_plot_lags_number)))
            ci_val = float(opts.autocorrelation_plot_ci_level)
            if ci_val > 1.0:
                ci_val = ci_val / 100.0
            ci_val = float(np.clip(ci_val, 1e-4, 0.999999))
            acf_res = _step_autocorrelation(vals, lags_n, ci_val)
            acf_chart = _build_autocorrelation_plot(acf_res)
            report.plot(
                "autocorrelation_plot",
                "Autocorrelation plot",
                acf_chart,
                width=580,
                height=320,
            )

    return report


# ===========================================================================
# 3. attributesCharts
# ===========================================================================


class AttributesChartsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    defective_or_defect: str = Field(default="", alias="defectiveOrDefect")
    total: str = Field(default="", alias="total")
    time_stamp: str = Field(default="", alias="timeStamp")

    attributes_chart: str = Field(default="defectives", alias="attributesChart")
    attributes_chart_defectives_chart_type: str = Field(default="npChart", alias="attributesChartDefectivesChartType")
    attributes_chart_defects_chart_type: str = Field(default="cChart", alias="attributesChartDefectsChartType")
    # Classic QML RadioButtons under `defectives` declare `name:` instead of `value:`
    defectives: bool = Field(default=True, alias="defectives")
    np_chart: bool = Field(default=True, alias="npChart")
    p_chart: bool = Field(default=False, alias="pChart")
    laney_p_prime_chart: bool = Field(default=False, alias="laneyPPrimeChart")

    # Report options (matching attributesCharts.qml including exact QML key spelling)
    report: bool = Field(default=False, alias="report")
    report_meta_data: bool = Field(default=True, alias="reportMetaData")
    report_title: bool = Field(default=True, alias="reportTitle")
    report_title_text: str = Field(default="", alias="reportTitleText")
    report_measurement_name: bool = Field(default=True, alias="reportMeasurementName")
    report_measurement_name_text: str = Field(default="", alias="reportMeasurementNameText")
    report_performed_by: bool = Field(default=True, alias="reportPerformedBy")
    report_performed_by_text: str = Field(default="", alias="reportPerformedByText")
    report_id: bool = Field(default=True, alias="reportId")
    report_id_text: str = Field(default="", alias="reportIdText")
    report_appraiser: bool = Field(default=True, alias="reportAppraiser")
    report_appraiser_text: str = Field(default="", alias="reportAppraiserText")
    report_measurement_system_name: bool = Field(default=True, alias="reportMeasusrementSystemName")
    report_measurement_system_name_text: str = Field(default="", alias="reportMeasusrementSystemNameText")
    report_subgroup_size: bool = Field(default=True, alias="reportSubgroupSize")
    report_subgroup_size_text: str = Field(default="", alias="reportSubgroupSizeText")
    report_time: bool = Field(default=True, alias="reportTime")
    report_time_text: str = Field(default="", alias="reportTimeText")
    report_frequency: bool = Field(default=True, alias="reportFrequency")
    report_frequency_text: str = Field(default="", alias="reportFrequencyText")

    @field_validator("defective_or_defect", "total", "time_stamp", mode="before")
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)


def _attributes_nelson_run(
    stats_arr: np.ndarray,
    center: float,
    lcl_arr: np.ndarray,
    ucl_arr: np.ndarray,
    *,
    allsix: bool = False,
) -> tuple[np.ndarray, dict[str, list[int]]]:
    """Mirror Classic `NelsonLaws` (`Rspc::EvaluateRules` with Minitab convention for Rule 3).

    Returns `(red_mask, rules_0based_indices)` on a single contiguous run.
    - Rule 1: beyond subgroup's own `[LCL_i, UCL_i]`
    - Rule 2: 7 consecutive points strictly on same side of center line
    - Rule 3 (Minitab convention!): 7 consecutive strictly increasing OR strictly decreasing steps (8 points)
    - If `allsix=True` (X-mR Individuals):
      - Rule 5: 2 out of 3 points beyond 2 sigma on same side
      - Rule 7: 15 consecutive points within 1 sigma of center
      - Rule 8: 8 consecutive points beyond 1 sigma of center (either side)
    """
    n = len(stats_arr)
    keys = ("R1", "R2", "R3", "R5", "R7", "R8") if allsix else ("R1", "R2", "R3")
    flagged: dict[str, list[int]] = {k: [] for k in keys}
    red = np.zeros(n, dtype=bool)
    if n == 0:
        return red, flagged

    # Rule 1: beyond control limits
    r1 = [
        i
        for i in range(n)
        if np.isfinite(stats_arr[i])
        and (
            (np.isfinite(lcl_arr[i]) and stats_arr[i] < lcl_arr[i])
            or (np.isfinite(ucl_arr[i]) and stats_arr[i] > ucl_arr[i])
        )
    ]
    flagged["R1"] = r1
    for i in r1:
        red[i] = True

    if n == 1:
        return red, flagged

    # Rule 2: 7 consecutive points strictly on same side of center
    r2: list[int] = []
    pos_run = 0
    neg_run = 0
    for i in range(n):
        v = stats_arr[i]
        if np.isfinite(v) and v > center:
            pos_run += 1
            neg_run = 0
        elif np.isfinite(v) and v < center:
            neg_run += 1
            pos_run = 0
        else:
            pos_run = 0
            neg_run = 0
        if pos_run >= 7 or neg_run >= 7:
            r2.append(i)
            red[i] = True
    flagged["R2"] = r2

    # Rule 3 (Minitab convention in Rspc): 7 consecutive increases or decreases (8 points)
    r3: list[int] = []
    inc = 0
    dec = 0
    for i in range(1, n):
        if np.isfinite(stats_arr[i - 1]) and np.isfinite(stats_arr[i]):
            if stats_arr[i] > stats_arr[i - 1]:
                inc += 1
                dec = 0
            elif stats_arr[i] < stats_arr[i - 1]:
                dec += 1
                inc = 0
            else:
                inc = 0
                dec = 0
        else:
            inc = 0
            dec = 0
        if inc >= 7 or dec >= 7:
            r3.append(i)
            red[i] = True
    flagged["R3"] = r3

    if allsix:
        # Constant-limit zones (X-mR Individuals)
        ucl0 = float(ucl_arr[0])
        lcl0 = float(lcl_arr[0])
        up_zone = (ucl0 - center) / 3.0
        lo_zone = (center - lcl0) / 3.0
        one_up = center + up_zone
        one_lo = center - lo_zone
        two_up = center + 2.0 * up_zone
        two_lo = center - 2.0 * lo_zone

        # Rule 5: 2 out of 3 beyond 2 sigma same side
        above2 = np.isfinite(stats_arr) & (stats_arr > two_up)
        below2 = np.isfinite(stats_arr) & (stats_arr < two_lo)
        r5: list[int] = []
        for i in range(n):
            start = max(0, i - 2)
            if (above2[i] and int(np.sum(above2[start : i + 1])) >= 2) or (
                below2[i] and int(np.sum(below2[start : i + 1])) >= 2
            ):
                r5.append(i)
                red[i] = True
        flagged["R5"] = r5

        # Rule 7: 15 consecutive within 1 sigma of center
        r7: list[int] = []
        cnt = 0
        for i in range(n):
            if np.isfinite(stats_arr[i]) and one_lo < stats_arr[i] < one_up:
                cnt += 1
            else:
                cnt = 0
            if cnt >= 15:
                r7.append(i)
                red[i] = True
        flagged["R7"] = r7

        # Rule 8: 8 consecutive outside 1 sigma (either side)
        r8: list[int] = []
        cnt = 0
        for i in range(n):
            if np.isfinite(stats_arr[i]) and (stats_arr[i] > one_up or stats_arr[i] < one_lo):
                cnt += 1
            else:
                cnt = 0
            if cnt >= 8:
                r8.append(i)
                red[i] = True
        flagged["R8"] = r8

    return red, flagged


def _attributes_tests(
    stats_arr: np.ndarray,
    center: float,
    lcl_arr: np.ndarray,
    ucl_arr: np.ndarray,
    sample_numbers: np.ndarray,
    *,
    allsix: bool = False,
) -> dict[str, Any]:
    """Mirror `.attributesTests` in `attributesCharts.R`: evaluate runs within uninterrupted stretches."""
    n = len(sample_numbers)
    keys = ("R1", "R2", "R3", "R5", "R7", "R8") if allsix else ("R1", "R2", "R3")
    flagged_all: dict[str, list[int]] = {k: [] for k in keys}
    red_all = np.zeros(n, dtype=bool)
    if n == 0:
        return {"redPoints": red_all.tolist(), "rules": flagged_all}

    # Split into contiguous stretches where diff(sample_numbers) == 1
    run_starts = [0] + [i for i in range(1, n) if int(sample_numbers[i] - sample_numbers[i - 1]) != 1]
    run_ends = run_starts[1:] + [n]
    for s_idx, e_idx in zip(run_starts, run_ends):
        red_sub, flg_sub = _attributes_nelson_run(
            stats_arr[s_idx:e_idx],
            center,
            lcl_arr[s_idx:e_idx],
            ucl_arr[s_idx:e_idx],
            allsix=allsix,
        )
        red_all[s_idx:e_idx] = red_sub
        for k in keys:
            flagged_all[k].extend([s_idx + idx for idx in flg_sub[k]])

    return {"redPoints": [bool(b) for b in red_all], "rules": flagged_all}


@jasp.step(cache="auto")
def _step_attributes_chart(
    d_vals: np.ndarray,
    n_vals: np.ndarray,
    sample_numbers: np.ndarray,
    chart_kind: Literal["p", "np", "laneyP", "c", "u", "laneyU", "xmr"],
) -> dict[str, Any]:
    """CAS-cached calculation of all 7 Attributes Control Chart types."""
    d = np.asarray(d_vals, dtype=np.float64)
    n = np.asarray(n_vals, dtype=np.float64)
    sn = np.asarray(sample_numbers, dtype=np.int64)

    if chart_kind == "xmr":
        props = d / n
        range_ends = np.where(np.diff(sn) == 1)[0] + 1
        mr_stats = np.abs(props[range_ends] - props[range_ends - 1])
        mr_center = float(np.mean(mr_stats))
        d2_2 = d2_const(2)  # 1.128 (exact qcc exp.R.unscaled[2])
        d3_2 = d3_const(2)  # 0.8525 (exact qcc se.R.unscaled[2])
        sigma_i = mr_center / d2_2
        i_center = float(np.mean(props))
        i_lcl = np.full(len(props), i_center - 3.0 * sigma_i, dtype=np.float64)
        i_ucl = np.full(len(props), i_center + 3.0 * sigma_i, dtype=np.float64)
        mr_lcl = np.full(len(mr_stats), max(0.0, mr_center - 3.0 * d3_2 * sigma_i), dtype=np.float64)
        mr_ucl = np.full(len(mr_stats), mr_center + 3.0 * d3_2 * sigma_i, dtype=np.float64)
        range_samples = sn[range_ends]
        tests_i = _attributes_tests(props, i_center, i_lcl, i_ucl, sn, allsix=True)
        tests_mr = _attributes_tests(mr_stats, mr_center, mr_lcl, mr_ucl, range_samples, allsix=False)
        return {
            "kind": "xmr",
            "i": {
                "samples": [int(x) for x in sn],
                "statistics": [float(x) for x in props],
                "center": i_center,
                "lcl": [float(x) for x in i_lcl],
                "ucl": [float(x) for x in i_ucl],
                "redPoints": tests_i["redPoints"],
                "rules": tests_i["rules"],
            },
            "mr": {
                "samples": [int(x) for x in range_samples],
                "rangeEnds": [int(x) for x in range_ends],
                "statistics": [float(x) for x in mr_stats],
                "center": mr_center,
                "lcl": [float(x) for x in mr_lcl],
                "ucl": [float(x) for x in mr_ucl],
                "redPoints": tests_mr["redPoints"],
                "rules": tests_mr["rules"],
            },
        }

    if chart_kind == "p":
        stat = d / n
        center = float(np.sum(d) / np.sum(n))
        se = np.sqrt(max(0.0, center * (1.0 - center)) / n)
        lcl = np.maximum(0.0, center - 3.0 * se)
        ucl = np.minimum(1.0, center + 3.0 * se)
    elif chart_kind == "np":
        stat = d.copy()
        n0 = float(n[0])
        p_bar = float(np.sum(d) / np.sum(n))
        center = n0 * p_bar
        se_val = math.sqrt(max(0.0, center * (1.0 - p_bar)))
        lcl = np.full(len(d), max(0.0, center - 3.0 * se_val), dtype=np.float64)
        ucl = np.full(len(d), center + 3.0 * se_val, dtype=np.float64)
    elif chart_kind == "laneyP":
        stat = d / n
        center = float(np.sum(d) / np.sum(n))
        se = np.sqrt(max(0.0, center * (1.0 - center)) / n)
        consec = np.diff(sn) == 1
        if np.all(se > 0.0):
            z = (stat - center) / se
            sigma_z = float(np.mean(np.abs(np.diff(z))[consec])) / 1.128
        else:
            sigma_z = 0.0
        lcl = np.maximum(0.0, center - 3.0 * se * sigma_z)
        ucl = np.minimum(1.0, center + 3.0 * se * sigma_z)
    elif chart_kind == "c":
        stat = d.copy()
        center = float(np.mean(d))
        se_val = math.sqrt(max(0.0, center))
        lcl = np.full(len(d), max(0.0, center - 3.0 * se_val), dtype=np.float64)
        ucl = np.full(len(d), center + 3.0 * se_val, dtype=np.float64)
    elif chart_kind == "u":
        stat = d / n
        center = float(np.sum(d) / np.sum(n))
        se = np.sqrt(max(0.0, center) / n)
        lcl = np.maximum(0.0, center - 3.0 * se)
        ucl = center + 3.0 * se
    elif chart_kind == "laneyU":
        stat = d / n
        center = float(np.sum(d) / np.sum(n))
        se = np.sqrt(max(0.0, center) / n)
        consec = np.diff(sn) == 1
        if np.all(se > 0.0):
            z = (stat - center) / se
            sigma_z = float(np.mean(np.abs(np.diff(z))[consec])) / 1.128
        else:
            sigma_z = 0.0
        lcl = np.maximum(0.0, center - 3.0 * se * sigma_z)
        ucl = center + 3.0 * se * sigma_z
    else:
        raise ValueError(f"Unsupported attributes chart kind: {chart_kind}")

    tests = _attributes_tests(stat, center, lcl, ucl, sn, allsix=False)
    return {
        "kind": chart_kind,
        "samples": [int(x) for x in sn],
        "statistics": [float(x) for x in stat],
        "center": center,
        "lcl": [float(x) for x in lcl],
        "ucl": [float(x) for x in ucl],
        "redPoints": tests["redPoints"],
        "rules": tests["rules"],
    }


def _build_attributes_single_plot(
    res: dict[str, Any],
    *,
    y_title: str,
    x_axis_title: str = "Sample",
    title: str = "",
    sample_labels: list[str] | None = None,
    is_temporal_labels: bool = False,
    width: int = 580,
    height: int = 320,
) -> alt.LayerChart:
    samples = res["samples"]
    statistics = res["statistics"]
    center = float(res["center"])
    lcl = res["lcl"]
    ucl = res["ucl"]
    red_flags = res["redPoints"]

    # Contiguous run IDs so lines & steps break across missing-sample gaps
    runs: list[int] = []
    cur_run = 1
    for i, s in enumerate(samples):
        if i > 0 and samples[i] - samples[i - 1] != 1:
            cur_run += 1
        runs.append(cur_run)

    stepped = (len(set(round(v, 12) for v in ucl)) > 1) or (len(set(round(v, 12) for v in lcl)) > 1)
    min_x = min(samples) if samples else 1
    max_x = max(samples) if samples else 1
    x_domain = [min_x - 0.6, max_x + max(1.5, (max_x - min_x + 1) * 0.18)]

    all_y = list(statistics) + list(lcl) + list(ucl) + [center]
    ymin = min(all_y) if all_y else 0.0
    ymax = max(all_y) if all_y else 1.0
    pad = (ymax - ymin) * 0.12 if ymax > ymin else 0.5
    y_domain = [ymin - pad, ymax + pad]

    x_axis_obj: alt.Axis | None = None
    if is_temporal_labels and sample_labels and len(sample_labels) == len(samples) and len(samples) > 0:
        import json as _json

        n_s = len(samples)
        max_ticks = 6
        if n_s <= max_ticks:
            pick_idxs = list(range(n_s))
        else:
            step = max(1, (n_s - 1) // (max_ticks - 1))
            pick_idxs = list(range(0, n_s, step))
            if pick_idxs[-1] != n_s - 1:
                if (n_s - 1 - pick_idxs[-1]) < max(1, step // 2) and len(pick_idxs) > 1:
                    pick_idxs[-1] = n_s - 1
                else:
                    pick_idxs.append(n_s - 1)
        tick_vals = [int(samples[idx]) for idx in pick_idxs]
        expr_parts = [
            f"datum.value == {int(samples[idx])} ? {_json.dumps(str(sample_labels[idx]), ensure_ascii=False)}"
            for idx in pick_idxs
        ]
        x_axis_obj = alt.Axis(values=tick_vals, labelExpr=" : ".join(expr_parts) + " : ''", labelAngle=-25)
    x_axis_kw: dict[str, Any] = {"axis": x_axis_obj} if x_axis_obj is not None else {}

    def _ax(field: str = "sample:Q") -> alt.X:
        return alt.X(field, title=x_axis_title, scale=alt.Scale(domain=x_domain), **x_axis_kw)

    x_enc = _ax("sample:Q")
    y_scale = alt.Scale(domain=y_domain)

    layers: list[alt.Chart] = []

    # Center line
    cl_df = pl.DataFrame({"x": [min_x - 0.5, max_x + 0.5], "y": [center, center]})
    layers.append(
        alt.Chart(cl_df)
        .mark_line(color="#2ca02c", strokeWidth=1.8, clip=True)
        .encode(
            x=_ax("x:Q"),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
        )
    )

    # UCL & LCL step or horizontal lines
    if not stepped:
        u0 = float(ucl[0])
        l0 = float(lcl[0])
        lim_df = pl.DataFrame(
            {
                "x": [min_x - 0.5, max_x + 0.5, min_x - 0.5, max_x + 0.5],
                "y": [u0, u0, l0, l0],
                "which": ["UCL", "UCL", "LCL", "LCL"],
            }
        )
        layers.append(
            alt.Chart(lim_df)
            .mark_line(color="#d62728", strokeWidth=1.8, strokeDash=[5, 4], clip=True)
            .encode(
                x=_ax("x:Q"),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                detail="which:N",
            )
        )
        lbl_x = max_x + 0.7
        lbl_df = pl.DataFrame(
            {
                "x": [lbl_x, lbl_x, lbl_x],
                "y": [center, u0, l0],
                "label": [
                    f"CL = {control_chart_label_value(center, 4)}",
                    f"UCL = {control_chart_label_value(u0, 5)}",
                    f"LCL = {control_chart_label_value(l0, 5)}",
                ],
            }
        )
    else:
        step_rows: list[dict[str, Any]] = []
        for r_id in sorted(set(runs)):
            idxs = [i for i, r in enumerate(runs) if r == r_id]
            for i in idxs:
                step_rows.append({"x": float(samples[i]) - 0.5, "UCL": ucl[i], "LCL": lcl[i], "run": r_id})
            last_i = idxs[-1]
            step_rows.append({"x": float(samples[last_i]) + 0.5, "UCL": ucl[last_i], "LCL": lcl[last_i], "run": r_id})
        step_df = pl.DataFrame(step_rows)
        for col_name in ("UCL", "LCL"):
            layers.append(
                alt.Chart(step_df)
                .mark_line(interpolate="step-after", color="#d62728", strokeWidth=1.8, strokeDash=[5, 4], clip=True)
                .encode(
                    x=_ax("x:Q"),
                    y=alt.Y(f"{col_name}:Q", title=y_title, scale=y_scale),
                    detail="run:N",
                )
            )
        lbl_x = max_x + 0.7
        lbl_df = pl.DataFrame(
            {
                "x": [lbl_x],
                "y": [center],
                "label": [f"CL = {control_chart_label_value(center, 4)}"],
            }
        )

    # Points & connecting lines (broken across gaps)
    pt_df = pl.DataFrame(
        {
            "sample": samples,
            "value": statistics,
            "run": runs,
            "status": ["violation" if r else "normal" for r in red_flags],
            "label": [
                sample_labels[i] if (sample_labels is not None and i < len(sample_labels)) else str(samples[i])
                for i in range(len(samples))
            ],
        }
    )
    layers.append(
        alt.Chart(pt_df)
        .mark_line(color="#1f77b4", strokeWidth=1.6, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("value:Q", title=y_title, scale=y_scale),
            detail="run:N",
        )
    )
    layers.append(
        alt.Chart(pt_df)
        .mark_point(filled=True, size=65, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("value:Q", title=y_title, scale=y_scale),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["normal", "violation"], range=["#1f77b4", "#d62728"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title=x_axis_title),
                alt.Tooltip("value:Q", title=y_title, format=".4g"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )
    layers.append(
        alt.Chart(lbl_df)
        .mark_text(align="left", dx=3, fontSize=10, clip=True)
        .encode(
            x=_ax("x:Q"),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            text="label:N",
        )
    )
    chart = alt.layer(*layers).properties(width=width, height=height)
    if title:
        chart = chart.properties(title=title)
    return chart


_ATTR_RULE_META: tuple[tuple[str, str, str], ...] = (
    ("R1", "test1", "Test 1: Beyond limit"),
    ("R2", "test2", "Test 2: Shift"),
    ("R3", "test3", "Test 3: Trend"),
    ("R5", "test5", "Test 5: Beyond 2 sigma, same side"),
    ("R7", "test7", "Test 7: Reducing variation"),
    ("R8", "test8", "Test 8: Bimodal distribution"),
)


def _emit_attributes_nelson_table(
    report: jasp.Report,
    node_id: str,
    rules: dict[str, list[int]],
    x_labels: Sequence[int | str],
    chart_name: str,
    *,
    is_string_labels: bool,
) -> None:
    title = f"Test results for {chart_name} chart"
    active = [(rk, col_key, col_title) for rk, col_key, col_title in _ATTR_RULE_META if rules.get(rk)]
    if not active:
        report.table(
            node_id,
            title=title,
            columns=[_col("noViolations", "Tests", "string")],
            rows=[],
            footnotes=[_fn(f"{node_id}_fn", "Points where a test failed.")],
        )
        return

    col_type: Literal["string", "int"] = "string" if is_string_labels else "int"
    cols = [_col(col_key, col_title, col_type) for _, col_key, col_title in active]
    max_len = max(len(rules[rk]) for rk, _, _ in active)
    rows: list[dict[str, Any]] = []
    for r_idx in range(max_len):
        row: dict[str, Any] = {}
        for rk, col_key, _ in active:
            idxs = rules[rk]
            if r_idx < len(idxs):
                lbl = x_labels[idxs[r_idx]]
                row[col_key] = str(lbl) if is_string_labels else int(lbl)
            else:
                row[col_key] = None
        rows.append(row)

    report.table(
        node_id,
        title=title,
        columns=cols,
        rows=rows,
        footnotes=[_fn(f"{node_id}_fn", "Points where a test failed.")],
    )


@jasp.analysis("attributesCharts", options_model=AttributesChartsOptions)
def attributes_charts(
    data: jasp.Dataset,
    opts: AttributesChartsOptions,
) -> jasp.Report:
    report = jasp.Report()
    ready = bool(opts.defective_or_defect) and bool(opts.total)
    if not ready:
        report.callout(
            "not_ready",
            "Assign both Defectives/Defects and Total columns to generate attributes control charts.",
            level="info",
            title="Attributes Control Charts",
        )
        return report

    family = opts.attributes_chart
    binomial_chart = family == "defectives"
    defects_type = opts.attributes_chart_defects_chart_type
    defectives_type = opts.attributes_chart_defectives_chart_type
    rate_chart = family == "defects" and defects_type in ("uChart", "laneyUPrimeChart")
    count_chart = binomial_chart or family == "defects"

    cols_needed = list(dict.fromkeys(c for c in (opts.defective_or_defect, opts.total, opts.time_stamp) if c))
    df = data.select(cols_needed).to_polars()

    d_raw = col_to_float_array(df.get_column(opts.defective_or_defect))
    n_raw = col_to_float_array(df.get_column(opts.total))
    ts_raw = col_to_str_list(df.get_column(opts.time_stamp)) if opts.time_stamp else None
    is_temp_ts = is_temporal_column(data, df, opts.time_stamp)
    ts_x_title = decode_col(data, opts.time_stamp) if (opts.time_stamp and is_temp_ts) else "Sample"

    # Only missing counts or sample sizes omit a sample; Inf stays for validation error check!
    missing_mask = np.isnan(d_raw) | np.isnan(n_raw)
    complete_mask = ~missing_mask
    n_removed = int(np.sum(missing_mask))
    sample_numbers = np.where(complete_mask)[0] + 1  # 1-based original row indices

    d_vals = d_raw[complete_mask]
    n_vals = n_raw[complete_mask]

    has_ts = ts_raw is not None
    axis_labels: list[str] | None = None
    if ts_raw is not None:
        kept_idx = np.where(complete_mask)[0]
        axis_labels = [
            ts_raw[int(orig_i)] if ts_raw[int(orig_i)] is not None else str(int(orig_i) + 1)
            for orig_i in kept_idx
        ]
    x_labs: list[int | str] = list(axis_labels) if axis_labels is not None else [int(s) for s in sample_numbers]
    omission_text = f"Removed {n_removed} observation(s) with missing values." if n_removed > 0 else None

    if len(d_vals) == 0:
        raise ValueError("No observations remain after removing rows with missing values.")

    moving_range_chart = (
        family == "xmr"
        or (binomial_chart and defectives_type == "laneyPPrimeChart")
        or (rate_chart and defects_type == "laneyUPrimeChart")
    )
    if moving_range_chart and not np.any(np.diff(sample_numbers) == 1):
        raise ValueError("At least two consecutive samples with complete data are required to estimate moving ranges.")

    if _has_infinity(d_vals) or _has_infinity(n_vals):
        raise ValueError("Infinite values are not allowed in Defectives/Defects or Total.")
    if np.any(d_vals < 0.0) or np.any(n_vals < 0.0):
        raise ValueError("Negative values are not allowed in Defectives/Defects or Total.")

    if count_chart:
        if np.any(d_vals != np.floor(d_vals)):
            raise ValueError("Defective item and defect counts must be nonnegative integers.")
        if binomial_chart or rate_chart:
            if np.any(n_vals <= 0.0):
                raise ValueError("Sample sizes or exposures must be positive.")
            if binomial_chart and np.any(n_vals != np.floor(n_vals)):
                raise ValueError("Sample sizes for defective items must be positive integers.")
            if binomial_chart and np.any(d_vals > n_vals):
                raise ValueError("The number of defective items cannot exceed the sample size.")

    if family == "defectives":
        kind_map: dict[str, tuple[Literal["p", "np", "laneyP"], str, str, str]] = {
            "pChart": ("p", "p Chart", "Proportion", "P"),
            "npChart": ("np", "np Chart", "Number of defectives", "np"),
            "laneyPPrimeChart": ("laneyP", "Laney p' Chart", "Proportion", "Laney p'"),
        }
        chart_kind, plot_title, y_title, table_name = kind_map.get(
            defectives_type, ("np", "np Chart", "Number of defectives", "np")
        )
    elif family == "defects":
        kind_map_d: dict[str, tuple[Literal["c", "u", "laneyU"], str, str, str]] = {
            "cChart": ("c", "c Chart", "D", "c"),
            "uChart": ("u", "u Chart", "Defects per unit", "u"),
            "laneyUPrimeChart": ("laneyU", "Laney u' Chart", "Defects per unit", "Laney u'"),
        }
        chart_kind, plot_title, y_title, table_name = kind_map_d.get(
            defects_type, ("c", "c Chart", "D", "c")
        )
    else:
        chart_kind = "xmr"
        plot_title = "Individuals and Moving Range Chart"
        y_title = "Proportion"
        table_name = "Individuals"

    if chart_kind in ("np", "c") and len(np.unique(n_vals)) > 1:
        raise ValueError("Samples must be equal in size")

    calc = _step_attributes_chart(d_vals, n_vals, sample_numbers, chart_kind)

    if chart_kind == "xmr":
        i_plot = _build_attributes_single_plot(
            calc["i"],
            y_title="Proportion",
            x_axis_title=ts_x_title,
            title="Individuals chart",
            sample_labels=axis_labels,
            is_temporal_labels=is_temp_ts,
            width=580,
            height=260,
        )
        range_ends = calc["mr"]["rangeEnds"]
        mr_labels = [axis_labels[idx] for idx in range_ends] if axis_labels is not None else None
        mr_plot = _build_attributes_single_plot(
            calc["mr"],
            y_title="Moving Range",
            x_axis_title=ts_x_title,
            title="Moving range chart",
            sample_labels=mr_labels,
            is_temporal_labels=is_temp_ts,
            width=580,
            height=260,
        )
        chart_obj: alt.Chart | alt.LayerChart | alt.VConcatChart = alt.vconcat(i_plot, mr_plot)
        plot_h = 560
    else:
        chart_obj = _build_attributes_single_plot(
            calc,
            y_title=y_title,
            x_axis_title=ts_x_title,
            title=plot_title,
            sample_labels=axis_labels,
            is_temporal_labels=is_temp_ts,
            width=580,
            height=320,
        )
        plot_h = 340

    if opts.report:
        rep_title = (
            (opts.report_title_text or "Report for Attribute Control Charts")
            if opts.report_title
            else "Report for Attribute Control Charts"
        )
        meta_rows: list[dict[str, Any]] = []
        if omission_text:
            meta_rows.append({"field": "Note", "value": omission_text})
        if opts.report_meta_data:
            attr_pairs = [
                (opts.report_measurement_name, "Measurement name", opts.report_measurement_name_text),
                (opts.report_performed_by, "Performed by", opts.report_performed_by_text),
                (opts.report_id, "ID", opts.report_id_text),
                (opts.report_appraiser, "Appraiser", opts.report_appraiser_text),
                (opts.report_measurement_system_name, "Measurement system", opts.report_measurement_system_name_text),
                (opts.report_subgroup_size, "Subgroup size", opts.report_subgroup_size_text),
                (opts.report_time, "Time", opts.report_time_text),
                (opts.report_frequency, "Frequency", opts.report_frequency_text),
            ]
            for enabled, label, val in attr_pairs:
                if enabled:
                    meta_rows.append({"field": label, "value": val})
        _emit_report_metadata_table(report, "report_metadata", rep_title, meta_rows)
        report.plot("report_plot", rep_title, chart_obj, width=620, height=plot_h)
        return report

    report.plot("attributes_chart_plot", plot_title, chart_obj, width=620, height=plot_h)
    if chart_kind == "xmr":
        _emit_attributes_nelson_table(
            report,
            "nelson_table_i",
            calc["i"]["rules"],
            x_labs,
            "Individuals",
            is_string_labels=has_ts,
        )
        range_ends = calc["mr"]["rangeEnds"]
        mr_x_labs = [x_labs[idx] for idx in range_ends]
        _emit_attributes_nelson_table(
            report,
            "nelson_table_mr",
            calc["mr"]["rules"],
            mr_x_labs,
            "Moving Range",
            is_string_labels=has_ts,
        )
    else:
        _emit_attributes_nelson_table(
            report,
            "nelson_table",
            calc["rules"],
            x_labs,
            table_name,
            is_string_labels=has_ts,
        )

    if omission_text:
        report.callout("missing_values_note", omission_text, level="info", title="Note")

    return report


# ===========================================================================
# 4. timeWeightedCharts
# ===========================================================================


class TimeWeightedChartsOptions(_StandardReportMixin):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    data_format: str = Field(default="longFormat", alias="dataFormat")
    measurement_long_format: str = Field(default="", alias="measurementLongFormat")
    subgroup: str = Field(default="", alias="subgroup")
    stages_long_format: str = Field(default="", alias="stagesLongFormat")
    measurements_wide_format: list[str] = Field(default_factory=list, alias="measurementsWideFormat")
    axis_labels: str = Field(default="", alias="axisLabels")
    stages_wide_format: str = Field(default="", alias="stagesWideFormat")

    subgroup_size_type: str = Field(default="individual", alias="subgroupSizeType")
    manual_subgroup_size_value: int = Field(default=5, alias="manualSubgroupSizeValue")
    grouping_variable_method: str = Field(default="newLabel", alias="groupingVariableMethod")

    cumulative_sum_chart: bool = Field(default=True, alias="cumulativeSumChart")
    cumulative_sum_chart_number_sd: float = Field(default=4.0, alias="cumulativeSumChartNumberSd")
    cumulative_sum_chart_shift_size: float = Field(default=0.5, alias="cumulativeSumChartShiftSize")
    cumulative_sum_chart_target: float = Field(default=0.0, alias="cumulativeSumChartTarget")
    cumulative_sum_chart_sd_source: str = Field(default="data", alias="cumulativeSumChartSdSource")
    cumulative_sum_chart_sd_method: str = Field(default="averageMovingRange", alias="cumulativeSumChartSdMethod")
    cumulative_sum_chart_sd_value: float = Field(default=3.0, alias="cumulativeSumChartSdValue")
    cumulative_sum_chart_average_moving_range_length: int = Field(
        default=2, alias="cumulativeSumChartAverageMovingRangeLength"
    )

    exponentially_weighted_moving_average_chart: bool = Field(
        default=False, alias="exponentiallyWeightedMovingAverageChart"
    )
    exponentially_weighted_moving_average_chart_sigma_control_limits: float = Field(
        default=3.0, alias="exponentiallyWeightedMovingAverageChartSigmaControlLimits"
    )
    exponentially_weighted_moving_average_chart_lambda: float = Field(
        default=0.3, alias="exponentiallyWeightedMovingAverageChartLambda"
    )
    exponentially_weighted_moving_average_chart_sd_source: str = Field(
        default="data", alias="exponentiallyWeightedMovingAverageChartSdSource"
    )
    exponentially_weighted_moving_average_chart_sd_method: str = Field(
        default="averageMovingRange", alias="exponentiallyWeightedMovingAverageChartSdMethod"
    )
    exponentially_weighted_moving_average_chart_sd_value: float = Field(
        default=3.0, alias="exponentiallyWeightedMovingAverageChartSdValue"
    )
    exponentially_weighted_moving_average_chart_moving_range_length: int = Field(
        default=2, alias="exponentiallyWeightedMovingAverageChartMovingRangeLength"
    )

    rule1: bool = Field(default=True, alias="rule1")

    @field_validator(
        "measurement_long_format",
        "subgroup",
        "stages_long_format",
        "axis_labels",
        "stages_wide_format",
        mode="before",
    )
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("measurements_wide_format", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "cumulative_sum_chart_number_sd",
        "cumulative_sum_chart_shift_size",
        "cumulative_sum_chart_target",
        "cumulative_sum_chart_sd_value",
        "exponentially_weighted_moving_average_chart_sigma_control_limits",
        "exponentially_weighted_moving_average_chart_lambda",
        "exponentially_weighted_moving_average_chart_sd_value",
        mode="before",
    )
    @classmethod
    def _coerce_f(cls, v: Any) -> float:
        return coerce_float(v, 0.0)

    @field_validator(
        "manual_subgroup_size_value",
        "cumulative_sum_chart_average_moving_range_length",
        "exponentially_weighted_moving_average_chart_moving_range_length",
        mode="before",
    )
    @classmethod
    def _coerce_i(cls, v: Any) -> int:
        return coerce_int(v, 2)


def _normalize_tw_sd_method(method: str) -> Literal["r", "s", "pooled"]:
    if method == "s":
        return "s"
    if method == "pooled":
        return "pooled"
    return "r"


@jasp.analysis("timeWeightedCharts", options_model=TimeWeightedChartsOptions)
def time_weighted_charts(
    data: jasp.Dataset,
    opts: TimeWeightedChartsOptions,
) -> jasp.Report:
    report = jasp.Report()
    wide_format = opts.data_format == "wideFormat"

    if wide_format:
        measurements = [c for c in opts.measurements_wide_format if c]
        stages_col = opts.stages_wide_format
        axis_col = opts.axis_labels
        subgroup_col = ""
        eff_sg_type = "wide"
        eff_manual_k = 1
        ready = len(measurements) >= 1
    else:
        measurements = [opts.measurement_long_format] if opts.measurement_long_format else []
        stages_col = opts.stages_long_format
        if opts.subgroup_size_type == "individual":
            axis_col = opts.subgroup
            subgroup_col = ""
            eff_sg_type = "manual"
            eff_manual_k = 1
            ready = len(measurements) == 1
        elif opts.subgroup_size_type == "manual":
            axis_col = ""
            subgroup_col = ""
            eff_sg_type = "manual"
            eff_manual_k = max(2, int(opts.manual_subgroup_size_value))
            ready = len(measurements) == 1
        else:
            axis_col = ""
            subgroup_col = opts.subgroup
            eff_sg_type = "groupingVariable"
            eff_manual_k = max(2, int(opts.manual_subgroup_size_value))
            ready = len(measurements) == 1 and bool(subgroup_col)

    if not ready:
        report.callout(
            "not_ready",
            "Assign measurement column(s) to generate time-weighted control charts.",
            level="info",
            title="Time-Weighted Control Charts",
        )
        return report

    cols_needed = list(dict.fromkeys(c for c in (*measurements, stages_col, axis_col, subgroup_col) if c))
    df = data.select(cols_needed).to_polars()

    meas_unit = resolve_measurement_unit(data, df, *measurements)
    is_temp_labels = is_temporal_column(data, df, axis_col or subgroup_col)
    mat = np.column_stack([col_to_float_array(df.get_column(c), duration_unit=meas_unit) for c in measurements])
    if _has_infinity(mat):
        report.callout(
            "infinity_error",
            "Infinite values detected in measurement column(s); time-weighted charts cannot be computed.",
            level="error",
            title="Time-Weighted Control Charts",
        )
        return report

    stage_vals: list[str | None] | None = col_to_str_list(df.get_column(stages_col)) if stages_col else None
    axis_vals: list[str | None] | None = col_to_str_list(df.get_column(axis_col)) if axis_col else None
    subgroup_vals: list[str | None] | None = col_to_str_list(df.get_column(subgroup_col)) if subgroup_col else None

    plot_notes: list[str] = []

    if stage_vals is not None:
        if not wide_format and _check_multi_stage_subgroups(
            stage_vals,
            subgroup_size_type=eff_sg_type,
            manual_k=eff_manual_k,
            subgroup_vals=subgroup_vals,
        ):
            plot_notes.append("One or more subgroups are assigned to more than one stage, only first stage is considered.")

        n_dropped_stage = sum(1 for s in stage_vals if s is None)
        if n_dropped_stage > 0:
            if not wide_format and eff_sg_type == "manual" and eff_manual_k > 1:
                new_vals, stage_vals = remove_observations_without_stage_manual_subgroups(
                    mat[:, 0],
                    stage_vals,
                    eff_manual_k,
                )
                mat = new_vals.reshape(-1, 1)
            else:
                keep = [i for i, s in enumerate(stage_vals) if s is not None]
                mat = mat[keep]
                stage_vals = [stage_vals[i] for i in keep]
                if axis_vals is not None:
                    axis_vals = [axis_vals[i] for i in keep]
                if subgroup_vals is not None:
                    subgroup_vals = [subgroup_vals[i] for i in keep]
            removal_type = "subgroup(s)" if wide_format else "observation(s)"
            plot_notes.append(f"Removed {n_dropped_stage} {removal_type} that were not assigned to any stage.")

    if not wide_format and eff_sg_type == "groupingVariable" and subgroup_vals is not None:
        n_dropped_sg = sum(1 for g in subgroup_vals if g is None)
        if n_dropped_sg > 0:
            keep = [i for i, g in enumerate(subgroup_vals) if g is not None]
            mat = mat[keep]
            subgroup_vals = [subgroup_vals[i] for i in keep]
            if stage_vals is not None:
                stage_vals = [stage_vals[i] for i in keep]
            plot_notes.append(f"Removed {n_dropped_sg} observation(s) that were not assigned to any subgroups.")

    # Reshape long -> wide
    if not wide_format:
        sg_title = decode_col(data, subgroup_col) if subgroup_col else "Sample"
        reshaped = reshape_subgroup_long_to_wide(
            mat[:, 0] if mat.size > 0 else np.array([], dtype=np.float64),
            stages=stage_vals,
            subgroup_vals=subgroup_vals,
            subgroup_size_type=eff_sg_type,
            manual_subgroup_size=eff_manual_k,
            subgroup_variable_method=opts.grouping_variable_method,
            subgroup_var_title=sg_title,
        )
        mat = reshaped["matrix"]
        stage_vals = reshaped["stages"]
        if axis_col and axis_vals is not None:
            axis_labels: list[str] | None = ["" if v is None else v for v in axis_vals]
            x_axis_title = decode_col(data, axis_col)
        else:
            axis_labels = reshaped["axis_labels"]
            x_axis_title = reshaped["x_axis_title"]
    else:
        if axis_col and axis_vals is not None:
            axis_labels = ["" if v is None else v for v in axis_vals]
            x_axis_title = decode_col(data, axis_col)
        else:
            axis_labels = None
            x_axis_title = "Sample"

    stage_title = decode_col(data, stages_col) if stages_col else ""
    rule_list: dict[str, dict[str, Any] | None] = {
        "rule1": {"enabled": bool(opts.rule1)},
        "rule2": None,
        "rule3": None,
        "rule4": None,
        "rule5": None,
        "rule6": None,
        "rule7": None,
        "rule8": None,
        "rule9": None,
    }

    if opts.report:
        rep_title = (
            (opts.report_title_text or "Time weighted charts report")
            if opts.report_title
            else "Time weighted charts report"
        )
        _emit_report_metadata_table(
            report,
            "report_metadata",
            rep_title,
            _build_standard_report_metadata_rows(opts),
        )

    if opts.cumulative_sum_chart:
        cusum_phase2 = opts.cumulative_sum_chart_sd_source == "historical"
        cusum_sd_method = _normalize_tw_sd_method(opts.cumulative_sum_chart_sd_method)
        cusum_mr_len = max(2, int(opts.cumulative_sum_chart_average_moving_range_length))
        try:
            cusum_calc = _step_control_chart_calc(
                mat,
                "cusum",
                rule_list,
                stage_vals,
                cusum_sd_method,
                float(opts.cumulative_sum_chart_number_sd),
                cusum_phase2,
                None,
                float(opts.cumulative_sum_chart_sd_value) if cusum_phase2 else None,
                None,
                False,
                cusum_mr_len,
                True,
                True,
                True,
                float(opts.cumulative_sum_chart_shift_size),
                float(opts.cumulative_sum_chart_target),
                0.3,
                None,
                "weibull",
                1.0,
                3.0,
            )
        except QcDataError as exc:
            report.callout(
                "cusum_error",
                str(exc),
                level="error",
                title="Cumulative sum chart",
            )
        else:
            cusum_plot = build_control_chart_plot(
                cusum_calc,
                "cusum",
                x_axis_title=x_axis_title,
                phase2=cusum_phase2,
                axis_labels=axis_labels,
                is_temporal_labels=is_temp_labels,
                y_unit=meas_unit,
                title="Cumulative sum chart",
                width=580,
                height=320,
            )
            report.plot("cusum_plot", "Cumulative sum chart", cusum_plot, width=580, height=320)
            if not opts.report:
                if plot_notes:
                    report.callout("cusum_note", "\n".join(plot_notes), level="info", title="Note")
                _emit_control_chart_table(
                    report,
                    "cusum_table",
                    cusum_calc,
                    "cusum",
                    stage_title=stage_title,
                    table_labels=axis_labels,
                )

    if opts.exponentially_weighted_moving_average_chart:
        ewma_phase2 = opts.exponentially_weighted_moving_average_chart_sd_source == "historical"
        ewma_sd_method = _normalize_tw_sd_method(opts.exponentially_weighted_moving_average_chart_sd_method)
        ewma_mr_len = max(2, int(opts.exponentially_weighted_moving_average_chart_moving_range_length))
        ewma_lam = float(np.clip(opts.exponentially_weighted_moving_average_chart_lambda, 1e-6, 1.0))
        try:
            ewma_calc = _step_control_chart_calc(
                mat,
                "ewma",
                rule_list,
                stage_vals,
                ewma_sd_method,
                float(opts.exponentially_weighted_moving_average_chart_sigma_control_limits),
                ewma_phase2,
                None,
                float(opts.exponentially_weighted_moving_average_chart_sd_value) if ewma_phase2 else None,
                None,
                False,
                ewma_mr_len,
                True,
                True,
                True,
                0.5,
                0.0,
                ewma_lam,
                None,
                "weibull",
                1.0,
                3.0,
            )
        except QcDataError as exc:
            report.callout(
                "ewma_error",
                str(exc),
                level="error",
                title="Exponentially weighted moving average chart",
            )
        else:
            ewma_plot = build_control_chart_plot(
                ewma_calc,
                "ewma",
                x_axis_title=x_axis_title,
                phase2=ewma_phase2,
                axis_labels=axis_labels,
                is_temporal_labels=is_temp_labels,
                y_unit=meas_unit,
                title="Exponentially weighted moving average chart",
                width=580,
                height=320,
            )
            report.plot(
                "ewma_plot",
                "Exponentially weighted moving average chart",
                ewma_plot,
                width=580,
                height=320,
            )
            if not opts.report:
                if plot_notes:
                    report.callout("ewma_note", "\n".join(plot_notes), level="info", title="Note")
                _emit_control_chart_table(
                    report,
                    "ewma_table",
                    ewma_calc,
                    "ewma",
                    stage_title=stage_title,
                    table_labels=axis_labels,
                )

    return report


# ===========================================================================
# 5. rareEventCharts
# ===========================================================================


class RareEventChartsOptions(_StandardReportMixin):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variable: str = Field(default="", alias="variable")
    stage: str = Field(default="", alias="stage")

    data_type: str = Field(default="dataTypeDates", alias="dataType")
    data_type_dates_structure: str = Field(default="dateTime", alias="dataTypeDatesStructure")
    data_type_dates_format_date: str = Field(default="dm", alias="dataTypeDatesFormatDate")
    data_type_dates_format_time: str = Field(default="HM", alias="dataTypeDatesFormatTime")
    data_type_interval_type: str = Field(default="opportunities", alias="dataTypeIntervalType")
    data_type_interval_time_format: str = Field(default="HM", alias="dataTypeIntervalTimeFormat")

    g_chart: bool = Field(default=True, alias="gChart")
    g_chart_proportion_source: str = Field(default="data", alias="gChartProportionSource")
    g_chart_historical_proportion: float = Field(default=0.5, alias="gChartHistoricalProportion")

    t_chart: bool = Field(default=False, alias="tChart")
    t_chart_distribution: str = Field(default="weibull", alias="tChartDistribution")
    t_chart_distribution_parameter_source: str = Field(default="data", alias="tChartDistributionParameterSource")
    t_chart_historical_parameters_weibull_shape: float = Field(
        default=2.0, alias="tChartHistoricalParametersWeibullShape"
    )
    t_chart_historical_parameters_scale: float = Field(default=2.0, alias="tChartHistoricalParametersScale")

    # Rare-event rules (matching rareEventCharts.qml defaults!)
    test_set: str = Field(default="jaspDefault", alias="testSet")
    rule1: bool = Field(default=True, alias="rule1")
    rule2: bool = Field(default=False, alias="rule2")
    rule2_value: int = Field(default=9, alias="rule2Value")
    rule3: bool = Field(default=False, alias="rule3")
    rule3_value: int = Field(default=6, alias="rule3Value")
    rule4: bool = Field(default=False, alias="rule4")
    rule4_value: int = Field(default=14, alias="rule4Value")
    rule9: bool = Field(default=False, alias="rule9")
    rule9_value: int = Field(default=3, alias="rule9Value")

    @field_validator("variable", "stage", mode="before")
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "g_chart_historical_proportion",
        "t_chart_historical_parameters_weibull_shape",
        "t_chart_historical_parameters_scale",
        mode="before",
    )
    @classmethod
    def _coerce_f(cls, v: Any) -> float:
        return coerce_float(v, 0.0)

    @field_validator("rule2_value", "rule3_value", "rule4_value", "rule9_value", mode="before")
    @classmethod
    def _coerce_i(cls, v: Any) -> int:
        return coerce_int(v, 2)


_MONTH_NAMES: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")
_DEFAULT_LEAP_YEAR = 2000  # Leap year matching lubridate's default proleptic year 0000


def _expand_year(y: int) -> int:
    if y < 100:
        return 2000 + y if y <= 68 else 1900 + y
    return y


def _parse_date_tokens(tokens: list[str], fmt: str) -> tuple[tuple[int, int, int], int] | None:
    """Parse date components `(year, month, day)` and return `(ymd, tokens_consumed)`."""
    n_need = 3 if fmt in ("dmy", "mdy", "ymd") else 2
    if len(tokens) < n_need:
        return None
    part = tokens[:n_need]

    def _to_month(tok: str) -> int | None:
        low = tok.lower()
        if low in _MONTH_NAMES:
            return _MONTH_NAMES[low]
        if tok.isdigit():
            m = int(tok)
            return m if 1 <= m <= 12 else None
        return None

    def _to_int(tok: str) -> int | None:
        return int(tok) if tok.isdigit() else None

    if fmt == "dmy":
        d, m, y = _to_int(part[0]), _to_month(part[1]), _to_int(part[2])
        if d is None or m is None or y is None:
            return None
        return (_expand_year(y), m, d), 3
    if fmt == "mdy":
        m, d, y = _to_month(part[0]), _to_int(part[1]), _to_int(part[2])
        if d is None or m is None or y is None:
            return None
        return (_expand_year(y), m, d), 3
    if fmt == "ymd":
        y, m, d = _to_int(part[0]), _to_month(part[1]), _to_int(part[2])
        if d is None or m is None or y is None:
            return None
        return (_expand_year(y), m, d), 3
    if fmt == "dm":
        d, m = _to_int(part[0]), _to_month(part[1])
        if d is None or m is None:
            return None
        return (_DEFAULT_LEAP_YEAR, m, d), 2
    if fmt == "md":
        m, d = _to_month(part[0]), _to_int(part[1])
        if d is None or m is None:
            return None
        return (_DEFAULT_LEAP_YEAR, m, d), 2
    return None


def _parse_time_tokens(tokens: list[str], fmt: str) -> tuple[tuple[int, int, float], int] | None:
    """Parse time components `(hour, minute, second)` and return `(hms, tokens_consumed)`."""
    if not tokens:
        return None

    def _to_int(tok: str) -> int | None:
        return int(tok) if tok.isdigit() else None

    def _to_float(tok: str) -> float | None:
        try:
            return float(tok)
        except ValueError:
            return None

    def _ampm_adjust(h: int, mer: str) -> int | None:
        low = mer.lower()
        if low not in ("am", "pm", "a", "p"):
            return None
        if not (1 <= h <= 12):
            return None
        if low.startswith("a"):
            return 0 if h == 12 else h
        return 12 if h == 12 else h + 12

    if fmt == "H":
        h = _to_int(tokens[0])
        if h is None or not (0 <= h <= 23):
            return None
        return (h, 0, 0.0), 1
    if fmt == "HM":
        if len(tokens) < 2:
            return None
        h, mi = _to_int(tokens[0]), _to_int(tokens[1])
        if h is None or mi is None or not (0 <= h <= 23 and 0 <= mi <= 59):
            return None
        return (h, mi, 0.0), 2
    if fmt == "HMS":
        if len(tokens) < 3:
            return None
        h, mi, sec = _to_int(tokens[0]), _to_int(tokens[1]), _to_float(tokens[2])
        if h is None or mi is None or sec is None or not (0 <= h <= 23 and 0 <= mi <= 59 and 0.0 <= sec < 60.0):
            return None
        return (h, mi, sec), 3
    if fmt == "Ip":
        if len(tokens) < 2:
            return None
        h0 = _to_int(tokens[0])
        if h0 is None:
            return None
        h = _ampm_adjust(h0, tokens[1])
        if h is None:
            return None
        return (h, 0, 0.0), 2
    if fmt == "IMp":
        if len(tokens) < 3:
            return None
        h0, mi = _to_int(tokens[0]), _to_int(tokens[1])
        if h0 is None or mi is None or not (0 <= mi <= 59):
            return None
        h = _ampm_adjust(h0, tokens[2])
        if h is None:
            return None
        return (h, mi, 0.0), 3
    return None


def _parse_single_datetime(
    text: str | None,
    *,
    structure: str,
    date_fmt: str,
    time_fmt: str,
) -> datetime.datetime | None:
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    tokens = _TOKEN_RE.findall(s)
    if not tokens:
        return None
    try:
        if structure == "dateOnly":
            res = _parse_date_tokens(tokens, date_fmt)
            if res is None or res[1] != len(tokens):
                return None
            y, m, d = res[0]
            return datetime.datetime(y, m, d)
        if structure == "timeOnly":
            res = _parse_time_tokens(tokens, time_fmt)
            if res is None or res[1] != len(tokens):
                return None
            h, mi, sec = res[0]
            s_int = int(sec)
            us = int(round((sec - s_int) * 1_000_000))
            return datetime.datetime(_DEFAULT_LEAP_YEAR, 1, 1, h, mi, s_int, us)
        if structure == "dateTime":
            d_res = _parse_date_tokens(tokens, date_fmt)
            if d_res is None:
                return None
            t_res = _parse_time_tokens(tokens[d_res[1] :], time_fmt)
            if t_res is None or d_res[1] + t_res[1] != len(tokens):
                return None
            y, m, d = d_res[0]
            h, mi, sec = t_res[0]
            s_int = int(sec)
            us = int(round((sec - s_int) * 1_000_000))
            return datetime.datetime(y, m, d, h, mi, s_int, us)
        if structure == "timeDate":
            t_res = _parse_time_tokens(tokens, time_fmt)
            if t_res is None:
                return None
            d_res = _parse_date_tokens(tokens[t_res[1] :], date_fmt)
            if d_res is None or t_res[1] + d_res[1] != len(tokens):
                return None
            y, m, d = d_res[0]
            h, mi, sec = t_res[0]
            s_int = int(sec)
            us = int(round((sec - s_int) * 1_000_000))
            return datetime.datetime(y, m, d, h, mi, s_int, us)
    except ValueError:
        return None
    return None


def _get_rule_list_rare_event(opts: RareEventChartsOptions) -> dict[str, dict[str, Any] | None]:
    if opts.test_set == "custom":
        return {
            "rule1": {"enabled": bool(opts.rule1)},
            "rule2": {"enabled": bool(opts.rule2), "k": max(2, int(opts.rule2_value))},
            "rule3": {"enabled": bool(opts.rule3), "k": max(2, int(opts.rule3_value))},
            "rule4": {"enabled": bool(opts.rule4), "k": max(2, int(opts.rule4_value))},
            "rule5": None,
            "rule6": None,
            "rule7": None,
            "rule8": None,
            "rule9": {"enabled": bool(opts.rule9), "k": max(2, int(opts.rule9_value))},
        }
    return {
        "rule1": {"enabled": True},
        "rule2": None,
        "rule3": None,
        "rule4": None,
        "rule5": None,
        "rule6": None,
        "rule7": None,
        "rule8": None,
        "rule9": None,
    }


@jasp.analysis("rareEventCharts", options_model=RareEventChartsOptions)
def rare_event_charts(
    data: jasp.Dataset,
    opts: RareEventChartsOptions,
) -> jasp.Report:
    report = jasp.Report()
    if not opts.variable:
        report.callout(
            "not_ready",
            "Assign a Variable to generate rare event control charts.",
            level="info",
            title="Rare event charts",
        )
        return report

    cols_needed = list(dict.fromkeys(c for c in (opts.variable, opts.stage) if c))
    df = data.select(cols_needed).to_polars()

    var_ser = df.get_column(opts.variable)
    var_dtype = var_ser.dtype
    is_native_date = var_dtype == pl.Date or isinstance(var_dtype, pl.Date)
    is_native_datetime = isinstance(var_dtype, pl.Datetime)
    is_native_time = var_dtype == pl.Time or isinstance(var_dtype, pl.Time)
    is_native_duration = isinstance(var_dtype, pl.Duration)
    is_native_temporal = is_native_date or is_native_datetime or is_native_time

    is_datetime_mode = opts.data_type == "dataTypeDates"
    is_interval_time = opts.data_type == "dataTypeInterval" and opts.data_type_interval_type == "time"

    stage_raw: list[str | None] | None = col_to_str_list(df.get_column(opts.stage)) if opts.stage else None
    rare_axis_labels: list[str] | None = None
    rare_x_title = "Sample"
    rare_is_temp = False

    if is_datetime_mode and is_native_temporal:
        raw_vals = var_ser.to_list()
        formatted_vals = col_to_str_list(var_ser)
        keep = [
            i
            for i in range(len(raw_vals))
            if raw_vals[i] is not None and (stage_raw is None or stage_raw[i] is not None)
        ]
        parsed_dts: list[datetime.datetime | None] = []
        for i in keep:
            v = raw_vals[i]
            if isinstance(v, datetime.datetime):
                parsed_dts.append(v.replace(tzinfo=None) if v.tzinfo is not None else v)
            elif isinstance(v, datetime.date):
                parsed_dts.append(datetime.datetime(v.year, v.month, v.day))
            elif isinstance(v, datetime.time):
                parsed_dts.append(datetime.datetime(_DEFAULT_LEAP_YEAR, 1, 1, v.hour, v.minute, v.second, v.microsecond))
            else:
                parsed_dts.append(None)
        stage_vals: list[str | None] | None = [stage_raw[i] for i in keep] if stage_raw is not None else None
        rare_axis_labels = [formatted_vals[i] or str(idx + 1) for idx, i in enumerate(keep)]
        rare_x_title = decode_col(data, opts.variable) or "Sample"
        rare_is_temp = True
    elif is_native_duration and not is_datetime_mode:
        # Native Duration interval column: convert cleanly to selected interval unit or column duration_unit
        dur_unit_map = {"days": "d", "hours": "h"}
        req_unit = dur_unit_map.get(opts.data_type_interval_type)
        if req_unit is None:
            meta_v = data.column_meta(opts.variable) if opts.variable in data.columns else None
            raw_du = (meta_v.duration_unit or "").strip().lower() if meta_v is not None else ""
            req_unit = raw_du if raw_du in ("ms", "s", "min", "h", "d") else "s"
        var_num_raw = col_to_float_array(var_ser, duration_unit=req_unit)
        keep = [
            i
            for i in range(len(var_num_raw))
            if np.isfinite(var_num_raw[i]) and (stage_raw is None or stage_raw[i] is not None)
        ]
        var_num = var_num_raw[keep]
        stage_vals = [stage_raw[i] for i in keep] if stage_raw is not None else None
        unit_name_map = {"ms": "milliseconds", "s": "seconds", "min": "minutes", "h": "hours", "d": "days"}
        native_dur_unit_label = unit_name_map.get(req_unit, req_unit)
    elif is_interval_time and is_native_time:
        raw_vals = var_ser.to_list()
        keep = [
            i
            for i in range(len(raw_vals))
            if raw_vals[i] is not None and (stage_raw is None or stage_raw[i] is not None)
        ]
        parsed_dts = [
            datetime.datetime(_DEFAULT_LEAP_YEAR, 1, 1, raw_vals[i].hour, raw_vals[i].minute, raw_vals[i].second, raw_vals[i].microsecond)
            for i in keep
        ]
        stage_vals = [stage_raw[i] for i in keep] if stage_raw is not None else None
    elif is_datetime_mode or is_interval_time:
        var_str_raw = col_to_str_list(var_ser)
        keep = [
            i
            for i in range(len(var_str_raw))
            if var_str_raw[i] is not None and (stage_raw is None or stage_raw[i] is not None)
        ]
        var_str = [var_str_raw[i] for i in keep]
        stage_vals = [stage_raw[i] for i in keep] if stage_raw is not None else None
    else:
        var_num_raw = col_to_float_array(var_ser)
        if _has_infinity(var_num_raw):
            report.callout(
                "infinity_error",
                "Infinite values detected in the variable column; rare event charts cannot be computed.",
                level="error",
                title="Rare event charts",
            )
            return report
        keep = [
            i
            for i in range(len(var_num_raw))
            if np.isfinite(var_num_raw[i]) and (stage_raw is None or stage_raw[i] is not None)
        ]
        var_num = var_num_raw[keep]
        stage_vals = [stage_raw[i] for i in keep] if stage_raw is not None else None

    # Parse / compute intervals and unit
    if is_datetime_mode:
        if not is_native_temporal:
            parsed_dts = [
                _parse_single_datetime(
                    s,
                    structure=opts.data_type_dates_structure,
                    date_fmt=opts.data_type_dates_format_date,
                    time_fmt=opts.data_type_dates_format_time,
                )
                for s in var_str
            ]
        if not any(dt is not None for dt in parsed_dts):
            report.callout(
                "datetime_parse_error",
                "Date/time conversion returned no valid values. Did you select the correct date/time format?",
                level="error",
                title="Rare event charts",
            )
            return report

        n_pts = len(parsed_dts)
        intervals_min = np.full(n_pts, np.nan, dtype=np.float64)
        for i in range(1, n_pts):
            if stage_vals is not None and stage_vals[i] != stage_vals[i - 1]:
                continue  # New stage starts cleanly with NA
            if parsed_dts[i] is not None and parsed_dts[i - 1] is not None:
                intervals_min[i] = (parsed_dts[i] - parsed_dts[i - 1]).total_seconds() / 60.0  # type: ignore[operator]

        intervals_hr = intervals_min / 60.0
        intervals_day = intervals_hr / 24.0
        fin_days = intervals_day[np.isfinite(intervals_day)]
        fin_hrs = intervals_hr[np.isfinite(intervals_hr)]
        if len(fin_days) > 0 and np.all(fin_days < 1.0) and np.all(fin_hrs < 1.0):
            intervals = intervals_min
            interval_unit = "minutes"
        elif len(fin_days) > 0 and np.all(fin_days < 1.0):
            intervals = intervals_hr
            interval_unit = "hours"
        else:
            intervals = intervals_day
            interval_unit = "days"

    elif is_native_duration:
        intervals = var_num
        interval_unit = native_dur_unit_label
    elif is_interval_time:
        if not is_native_time:
            parsed_dts = [
                _parse_single_datetime(
                    s,
                    structure="timeOnly",
                    date_fmt="dm",
                    time_fmt=opts.data_type_interval_time_format,
                )
                for s in var_str
            ]
        if not any(dt is not None for dt in parsed_dts):
            report.callout(
                "datetime_parse_error",
                "Date/time conversion returned no valid values. Did you select the correct date/time format?",
                level="error",
                title="Rare event charts",
            )
            return report

        epoch = datetime.datetime(_DEFAULT_LEAP_YEAR, 1, 1, 0, 0, 0)
        intervals_min = np.array(
            [
                (dt - epoch).total_seconds() / 60.0 if dt is not None else np.nan
                for dt in parsed_dts
            ],
            dtype=np.float64,
        )
        intervals_hr = intervals_min / 60.0
        fin_hrs = intervals_hr[np.isfinite(intervals_hr)]
        if len(fin_hrs) > 0 and np.all(fin_hrs < 1.0):
            intervals = intervals_min
            interval_unit = "minutes"
        else:
            intervals = intervals_hr
            interval_unit = "hours"
    else:
        intervals = var_num
        interval_unit = opts.data_type_interval_type if opts.data_type_interval_type in ("opportunities", "hours", "days") else "opportunities"

    fin_int = intervals[np.isfinite(intervals)]
    if len(fin_int) > 0 and np.any(fin_int < 0.0):
        report.callout(
            "negative_interval_error",
            "Negative values for time/intervals detected, calculation is not possible.",
            level="error",
            title="Rare event charts",
        )
        return report

    mat = intervals.reshape(-1, 1)
    rule_list = _get_rule_list_rare_event(opts)
    stage_title = decode_col(data, opts.stage) if opts.stage else ""

    if opts.report:
        rep_title = (
            (opts.report_title_text or "Rare event charts report")
            if opts.report_title
            else "Rare event charts report"
        )
        _emit_report_metadata_table(
            report,
            "report_metadata",
            rep_title,
            _build_standard_report_metadata_rows(opts),
        )

    if opts.g_chart:
        g_phase2 = opts.g_chart_proportion_source == "historical"
        g_calc = _step_control_chart_calc(
            mat,
            "g",
            rule_list,
            stage_vals,
            "r",
            3.0,
            g_phase2,
            None,
            None,
            None,
            False,
            2,
            True,
            True,
            True,
            0.5,
            0.0,
            0.3,
            float(opts.g_chart_historical_proportion) if g_phase2 else None,
            "weibull",
            1.0,
            3.0,
        )
        g_plot = build_control_chart_plot(
            g_calc,
            "g",
            x_axis_title=rare_x_title,
            phase2=g_phase2,
            g_and_t_unit=interval_unit,
            axis_labels=rare_axis_labels,
            is_temporal_labels=rare_is_temp,
            title="G chart",
            width=580,
            height=320,
        )
        report.plot("g_chart_plot", "G chart", g_plot, width=580, height=320)
        if not opts.report:
            _emit_control_chart_table(
                report,
                "g_chart_table",
                g_calc,
                "g",
                stage_title=stage_title,
                table_labels=rare_axis_labels,
            )

    if opts.t_chart:
        t_phase2 = opts.t_chart_distribution_parameter_source == "historical"
        try:
            t_calc = _step_control_chart_calc(
                mat,
                "t",
                rule_list,
                stage_vals,
                "r",
                3.0,
                t_phase2,
                None,
                None,
                None,
                False,
                2,
                True,
                True,
                True,
                0.5,
                0.0,
                0.3,
                None,
                opts.t_chart_distribution,
                float(opts.t_chart_historical_parameters_weibull_shape),
                float(opts.t_chart_historical_parameters_scale),
            )
        except (ValueError, QcDataError) as exc:
            report.callout("t_chart_error", str(exc), level="error", title="T chart")
        else:
            t_plot = build_control_chart_plot(
                t_calc,
                "t",
                x_axis_title=rare_x_title,
                phase2=t_phase2,
                g_and_t_unit=interval_unit,
                axis_labels=rare_axis_labels,
                is_temporal_labels=rare_is_temp,
                title="T chart",
                width=580,
                height=320,
            )
            report.plot("t_chart_plot", "T chart", t_plot, width=580, height=320)
            if not opts.report:
                _emit_control_chart_table(
                    report,
                    "t_chart_table",
                    t_calc,
                    "t",
                    stage_title=stage_title,
                    table_labels=rare_axis_labels,
                )

    return report


# ===========================================================================
# 6. multivariateControlCharts (Hotelling's T² + `output_column`)
# ===========================================================================


class MultivariateControlChartsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variables: list[str] = Field(default_factory=list, alias="variables")
    axis_labels: str = Field(default="", alias="axisLabels")
    stage: str = Field(default="", alias="stage")
    training_level: str = Field(default="", alias="trainingLevel")

    confidence_level_automatic: bool = Field(default=True, alias="confidenceLevelAutomatic")
    confidence_level: float = Field(default=0.95, alias="confidenceLevel")

    center_table: bool = Field(default=False, alias="centerTable")
    covariance_matrix_table: bool = Field(default=False, alias="covarianceMatrixTable")
    t_squared_values_table: bool = Field(default=False, alias="tSquaredValuesTable")

    add_tsq_to_data: bool | None = Field(default=None, alias="addTsqToData")
    tsq_column: str = Field(default="", alias="tsqColumn")

    plot_color_scheme: str = Field(default="standard", alias="plotColorScheme")

    @field_validator("variables", mode="before")
    @classmethod
    def _coerce_vars(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator("axis_labels", "stage", "training_level", "tsq_column", mode="before")
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _coerce_cl(cls, v: Any) -> float:
        return coerce_float(v, 0.95)


def _cov_to_corr(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Factor covariance matrix as `diag(s) @ R @ diag(s)` for scale-invariant conditioning & solves."""
    diag = np.diag(cov)
    if not np.all(np.isfinite(diag)) or np.any(diag <= 0.0):
        return None
    sds = np.sqrt(diag)
    if not np.all(np.isfinite(sds)) or np.any(sds <= 0.0):
        return None
    corr = cov / np.outer(sds, sds)
    if not np.all(np.isfinite(corr)):
        return None
    np.fill_diagonal(corr, 1.0)
    return sds, corr


def _is_cov_singular(cov: np.ndarray) -> bool:
    """Scale-invariant singularity check on the correlation matrix (`rcond(R) < eps`)."""
    factored = _cov_to_corr(cov)
    if factored is None:
        return True
    _, corr = factored
    try:
        cond1 = float(np.linalg.cond(corr, p=1))
        if not math.isfinite(cond1) or cond1 <= 0.0:
            return True
        return (1.0 / cond1) < np.finfo(np.float64).eps
    except np.linalg.LinAlgError:
        return True


def _mahalanobis_sq(x_mat: np.ndarray, center: np.ndarray, cov: np.ndarray) -> np.ndarray:
    diff = x_mat - center[None, :]
    factored = _cov_to_corr(cov)
    if factored is not None:
        sds, corr = factored
        z = diff / sds[None, :]
        solved = np.linalg.solve(corr, z.T)
        return np.einsum("ij,ji->i", z, solved)
    solved = np.linalg.solve(cov, diff.T)
    return np.einsum("ij,ji->i", diff, solved)


@jasp.step(cache="auto")
def _step_hotelling_t2(
    x_complete: np.ndarray,
    stage_complete: list[str] | None,
    training_level: str | None,
    confidence_level: float,
) -> dict[str, Any]:
    """CAS-cached Hotelling T² (Phase I Beta limits & Phase II F prediction limits)."""
    x = np.asarray(x_complete, dtype=np.float64)
    n_total, p = x.shape
    has_stage = stage_complete is not None

    if has_stage:
        assert training_level is not None
        is_train = np.array([s == training_level for s in stage_complete], dtype=bool)
        x_train = x[is_train]
        x_test = x[~is_train]
        n_train = int(x_train.shape[0])
        n_test = int(x_test.shape[0])

        if n_train < 3:
            return {"error": "The training phase must contain at least 3 observations."}

        cov = np.cov(x_train, rowvar=False, ddof=1)
        if cov.ndim == 0:
            cov = cov.reshape(1, 1)
        if _is_cov_singular(cov) or n_train <= p + 1:
            return {
                "error": (
                    "The covariance matrix of the training phase is computationally singular. "
                    "This typically occurs when variables are linearly dependent or nearly perfectly correlated. "
                    "Please remove redundant variables."
                )
            }

        center = np.mean(x_train, axis=0)
        tsq_train = _mahalanobis_sq(x_train, center, cov)
        # Phase I Beta control limit (Tracy, Young & Mason 1992; qcc::limits.T2.single)
        ucl_p1 = ((n_train - 1.0) ** 2 / float(n_train)) * float(
            stats.beta.ppf(confidence_level, p / 2.0, (n_train - p - 1.0) / 2.0)
        )
        lcl_p1 = 0.0
        det_s = float(np.linalg.det(cov))

        has_test = n_test > 0
        if has_test:
            tsq_test = _mahalanobis_sq(x_test, center, cov)
            # Phase II F prediction limit (qcc::mqcc pred.limits = TRUE)
            ucl_p2 = (
                float(p) * (n_train + 1.0) * (n_train - 1.0) / (float(n_train) * float(n_train - p))
            ) * float(stats.f.ppf(confidence_level, p, n_train - p))
            lcl_p2 = 0.0
        else:
            tsq_test = np.array([], dtype=np.float64)
            ucl_p2 = None
            lcl_p2 = None

        return {
            "error": None,
            "hasStage": True,
            "hasTestData": has_test,
            "trainingLevel": training_level,
            "p": int(p),
            "nTraining": n_train,
            "nTest": n_test,
            "confidenceLevel": float(confidence_level),
            "center": [float(v) for v in center],
            "cov": [[float(v) for v in row] for row in cov],
            "detS": det_s,
            "lcl1": lcl_p1,
            "ucl1": ucl_p1,
            "lcl2": lcl_p2,
            "ucl2": ucl_p2,
            "tsq1": [float(v) for v in tsq_train],
            "tsq2": [float(v) for v in tsq_test],
            "isTrainMask": [bool(b) for b in is_train],
        }

    # Single-phase Phase I
    if n_total < 3:
        return {"error": "At least 3 complete observations are required."}
    cov = np.cov(x, rowvar=False, ddof=1)
    if cov.ndim == 0:
        cov = cov.reshape(1, 1)
    if _is_cov_singular(cov) or n_total <= p + 1:
        return {
            "error": (
                "The covariance matrix of the selected variables is computationally singular. "
                "This typically occurs when variables are linearly dependent or nearly perfectly correlated. "
                "Please remove redundant variables."
            )
        }

    center = np.mean(x, axis=0)
    tsq = _mahalanobis_sq(x, center, cov)
    ucl = ((n_total - 1.0) ** 2 / float(n_total)) * float(
        stats.beta.ppf(confidence_level, p / 2.0, (n_total - p - 1.0) / 2.0)
    )
    lcl = 0.0
    det_s = float(np.linalg.det(cov))

    return {
        "error": None,
        "hasStage": False,
        "hasTestData": False,
        "trainingLevel": None,
        "p": int(p),
        "nTraining": int(n_total),
        "nTest": 0,
        "confidenceLevel": float(confidence_level),
        "center": [float(v) for v in center],
        "cov": [[float(v) for v in row] for row in cov],
        "detS": det_s,
        "lcl1": lcl,
        "ucl1": ucl,
        "lcl2": None,
        "ucl2": None,
        "tsq1": [float(v) for v in tsq],
        "tsq2": [],
        "isTrainMask": [True] * n_total,
    }


def _build_hotelling_plot(
    res: dict[str, Any],
    *,
    x_axis_title: str,
    axis_labels: list[str | None] | None,
    color_scheme: str,
    width: int = 580,
    height: int = 340,
) -> alt.LayerChart:
    if color_scheme == "colorblind":
        col_in = "#0072B2"
        col_out = "#E69F00"
    else:
        col_in = "#1f77b4"
        col_out = "#d62728"

    phased = bool(res["hasStage"]) and bool(res["hasTestData"])
    tsq1: list[float] = res["tsq1"]
    tsq2: list[float] = res["tsq2"]
    ucl1 = float(res["ucl1"])
    lcl1 = float(res["lcl1"])

    if phased:
        n_train = int(res["nTraining"])
        n_test = int(res["nTest"])
        n_total = n_train + n_test
        ucl2 = float(res["ucl2"])
        lcl2 = float(res["lcl2"])
        all_tsq = tsq1 + tsq2
        phases = ["Phase I"] * n_train + ["Phase II"] * n_test
        statuses = ["violation" if v > ucl1 else "normal" for v in tsq1] + [
            "violation" if v > ucl2 else "normal" for v in tsq2
        ]
        all_y = all_tsq + [ucl1, lcl1, ucl2, lcl2, 0.0]
    else:
        n_total = len(tsq1)
        n_train = n_total
        ucl2 = ucl1
        lcl2 = lcl1
        all_tsq = tsq1
        phases = ["Phase I"] * n_total
        statuses = ["violation" if v > ucl1 else "normal" for v in tsq1]
        all_y = all_tsq + [ucl1, lcl1, 0.0]

    samples = list(range(1, n_total + 1))
    x_domain = [0.5, max(1.0, float(n_total)) * 1.2 + 0.8]
    ymin = min(all_y) if all_y else 0.0
    ymax = max(all_y) if all_y else 1.0
    pad = (ymax - ymin) * 0.12 if ymax > ymin else 1.0
    y_domain = [min(0.0, ymin - pad * 0.3), ymax + pad]

    x_enc = alt.X("sample:Q", title=x_axis_title, scale=alt.Scale(domain=x_domain))
    y_scale = alt.Scale(domain=y_domain)
    y_title = "Hotelling T²"

    pt_df = pl.DataFrame(
        {
            "sample": samples,
            "tsq": all_tsq,
            "phase": phases,
            "status": statuses,
            "label": [
                (axis_labels[i] if (axis_labels is not None and i < len(axis_labels) and axis_labels[i] is not None) else str(samples[i]))
                for i in range(n_total)
            ],
        }
    )

    layers: list[alt.Chart] = []

    if phased:
        seg_df = pl.DataFrame(
            {
                "x": [0.5, n_train + 0.5, 0.5, n_train + 0.5],
                "x2": [n_train + 0.5, n_total + 0.5, n_train + 0.5, n_total + 0.5],
                "y": [ucl1, ucl2, lcl1, lcl2],
            }
        )
        layers.append(
            alt.Chart(seg_df)
            .mark_rule(color=col_out, strokeWidth=1.8, strokeDash=[5, 4], clip=True)
            .encode(
                x=alt.X("x:Q", title=x_axis_title, scale=alt.Scale(domain=x_domain)),
                x2="x2:Q",
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
            )
        )
        # Phase divider
        layers.append(
            alt.Chart(pl.DataFrame({"x": [n_train + 0.5]}))
            .mark_rule(strokeDash=[3, 3], strokeWidth=1.4, clip=True)
            .encode(x=alt.X("x:Q", title=x_axis_title, scale=alt.Scale(domain=x_domain)))
        )
        # Phase headers
        hdr_df = pl.DataFrame(
            {
                "x": [(0.5 + n_train + 0.5) / 2.0, (n_train + 0.5 + n_total + 0.5) / 2.0],
                "y": [y_domain[1] - (y_domain[1] - y_domain[0]) * 0.04] * 2,
                "label": [f"Training ({res['trainingLevel']})", "Test"],
            }
        )
        layers.append(
            alt.Chart(hdr_df)
            .mark_text(fontWeight="bold", clip=True)
            .encode(
                x=alt.X("x:Q", title=x_axis_title, scale=alt.Scale(domain=x_domain)),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                text="label:N",
            )
        )
        lbl_df = pl.DataFrame(
            {
                "x": [n_train + 0.7, n_total + 0.7, n_train + 0.7, n_total + 0.7],
                "y": [ucl1, ucl2, lcl1, lcl2],
                "label": [
                    f"UCL = {round(ucl1, 3)}",
                    f"UCL = {round(ucl2, 3)}",
                    f"LCL = {round(lcl1, 3)}",
                    f"LCL = {round(lcl2, 3)}",
                ],
            }
        )
    else:
        seg_df = pl.DataFrame(
            {
                "x": [0.5, 0.5],
                "x2": [n_total + 0.5, n_total + 0.5],
                "y": [ucl1, lcl1],
            }
        )
        layers.append(
            alt.Chart(seg_df)
            .mark_rule(color=col_out, strokeWidth=1.8, strokeDash=[5, 4], clip=True)
            .encode(
                x=alt.X("x:Q", title=x_axis_title, scale=alt.Scale(domain=x_domain)),
                x2="x2:Q",
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
            )
        )
        lbl_df = pl.DataFrame(
            {
                "x": [n_total + 0.7, n_total + 0.7],
                "y": [ucl1, lcl1],
                "label": [f"UCL = {round(ucl1, 3)}", f"LCL = {round(lcl1, 3)}"],
            }
        )

    layers.append(
        alt.Chart(pt_df)
        .mark_line(color=col_in, strokeWidth=1.6, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("tsq:Q", title=y_title, scale=y_scale),
            detail="phase:N",
        )
    )
    layers.append(
        alt.Chart(pt_df)
        .mark_point(filled=True, size=65, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("tsq:Q", title=y_title, scale=y_scale),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["normal", "violation"], range=[col_in, col_out]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title=x_axis_title),
                alt.Tooltip("tsq:Q", title=y_title, format=".4g"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )
    layers.append(
        alt.Chart(lbl_df)
        .mark_text(align="left", dx=3, fontSize=10, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_axis_title, scale=alt.Scale(domain=x_domain)),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            text="label:N",
        )
    )
    return alt.layer(*layers).properties(title="Hotelling T² Control Chart", width=width, height=height)


@jasp.analysis("multivariateControlCharts", options_model=MultivariateControlChartsOptions)
def multivariate_control_charts(
    data: jasp.Dataset,
    opts: MultivariateControlChartsOptions,
) -> jasp.Report:
    report = jasp.Report()
    variables = [v for v in opts.variables if v]
    if len(variables) < 2:
        report.callout(
            "minimum_variables",
            "Enter at least two variables to start the analysis.",
            level="info",
            title="Hotelling T² Control Chart",
        )
        return report

    stage_col = opts.stage
    axis_col = opts.axis_labels
    has_stage = bool(stage_col)
    has_axis = bool(axis_col)

    cols_needed = list(dict.fromkeys([*variables, *([stage_col] if has_stage else []), *([axis_col] if has_axis else [])]))
    raw_df = data.select(cols_needed).to_polars(include_row_id=True)
    raw_row_ids: list[int] = [int(r) for r in raw_df.get_column("__row_id").to_list()]
    n_raw = raw_df.height

    x_raw = np.column_stack([col_to_float_array(raw_df.get_column(c)) for c in variables])

    if _has_infinity(x_raw):
        raise ValueError("Infinite values detected in selected variables.")

    for j, col in enumerate(variables):
        fin = x_raw[:, j][np.isfinite(x_raw[:, j])]
        if len(fin) < 3:
            raise ValueError(f"Variable '{decode_col(data, col)}' has fewer than 3 observations.")
        if float(np.var(fin, ddof=1)) == 0.0:
            raise ValueError(f"Variable '{decode_col(data, col)}' has zero variance.")

    stage_raw: list[str | None] | None = None
    training_level: str | None = None
    if has_stage:
        st_series = raw_df.get_column(stage_col)
        stage_raw = col_to_str_list(st_series)
        # Preserve factor level order (never alphabetical sort!)
        factor_lvls = jasp.factor_levels(st_series)
        if factor_lvls:
            stage_levels = [str(lv) for lv in factor_lvls if lv is not None and str(lv) != ""]
        else:
            seen_lvls: list[str] = []
            for s in stage_raw:
                if s is not None and s not in seen_lvls:
                    seen_lvls.append(s)
            stage_levels = seen_lvls
        if len(stage_levels) < 2:
            raise ValueError("The stage variable must have at least two levels to define training and test phases.")
        training_level = opts.training_level if opts.training_level else stage_levels[0]

    axis_raw: list[str | None] | None = col_to_str_list(raw_df.get_column(axis_col)) if has_axis else None

    # Complete-case filter (variables + stage ONLY; never drop for missing axisLabels!)
    complete_mask = np.all(np.isfinite(x_raw), axis=1)
    if stage_raw is not None:
        complete_mask &= np.array([s is not None for s in stage_raw], dtype=bool)

    n_dropped = int(np.sum(~complete_mask))
    x_complete = x_raw[complete_mask]
    stage_complete: list[str] | None = (
        [stage_raw[i] for i in range(n_raw) if complete_mask[i]]  # type: ignore[misc]
        if stage_raw is not None
        else None
    )
    axis_complete: list[str | None] | None = (
        [axis_raw[i] for i in range(n_raw) if complete_mask[i]] if axis_raw is not None else None
    )

    p = len(variables)
    if opts.confidence_level_automatic:
        conf_level = (1.0 - 0.0027) ** p
    else:
        cl_val = float(opts.confidence_level)
        if cl_val > 1.0:
            cl_val /= 100.0
        conf_level = float(np.clip(cl_val, 1e-6, 1.0 - 1e-12))

    res = _step_hotelling_t2(x_complete, stage_complete, training_level, conf_level)

    if res.get("error"):
        report.callout(
            "hotelling_error",
            str(res["error"]),
            level="error",
            title="Hotelling T² Control Chart",
        )
        return report

    phased = bool(res["hasStage"]) and bool(res["hasTestData"])
    is_train_mask: list[bool] = res["isTrainMask"]
    var_display_names = [decode_col(data, c) for c in variables]

    # Axis labels ordered [Training..., Test...] in phased mode (matching R)
    ordered_axis_labels: list[str | None] | None = None
    if axis_complete is not None:
        if has_stage:
            ordered_axis_labels = [lbl for lbl, is_t in zip(axis_complete, is_train_mask) if is_t] + [
                lbl for lbl, is_t in zip(axis_complete, is_train_mask) if not is_t
            ]
        else:
            ordered_axis_labels = axis_complete
    x_axis_title = decode_col(data, axis_col) if has_axis else "Sample"

    # 1. Control Chart
    chart = _build_hotelling_plot(
        res,
        x_axis_title=x_axis_title,
        axis_labels=ordered_axis_labels,
        color_scheme=opts.plot_color_scheme,
        width=620 if has_axis else 540,
        height=360,
    )
    report.plot("tsq_chart", "Hotelling T² Control Chart", chart, width=620 if has_axis else 540, height=360)

    # 2. Summary Table
    summary_footnotes: list[jasp.Footnote] = []
    if n_dropped > 0:
        summary_footnotes.append(_fn("summary_dropped", f"Removed {n_dropped} observation(s) with missing values."))

    if phased:
        summary_footnotes.append(
            _fn(
                "summary_phase_dist",
                "Control limits for the training phase use the Beta distribution; "
                "test phase limits use the F distribution (prediction limits).",
            )
        )
        report.table(
            "summary_table",
            title="Hotelling T² Control Chart Summary",
            columns=[
                _col("phase", "Phase", "string"),
                _col("numVariables", "Number of Variables", "int"),
                _col("numObservations", "Number of Observations", "int"),
                _col("confidenceLevel", "Confidence Level", "number"),
                _col("lcl", "LCL", "number"),
                _col("ucl", "UCL", "number"),
                _col("detS", "|S|", "number"),
            ],
            rows=[
                {
                    "phase": f"Training ({res['trainingLevel']})",
                    "numVariables": int(res["p"]),
                    "numObservations": int(res["nTraining"]),
                    "confidenceLevel": safe_float(res["confidenceLevel"]),
                    "lcl": safe_float(res["lcl1"]),
                    "ucl": safe_float(res["ucl1"]),
                    "detS": safe_float(res["detS"]),
                },
                {
                    "phase": "Test",
                    "numVariables": int(res["p"]),
                    "numObservations": int(res["nTest"]),
                    "confidenceLevel": safe_float(res["confidenceLevel"]),
                    "lcl": safe_float(res["lcl2"]),
                    "ucl": safe_float(res["ucl2"]),
                    "detS": safe_float(res["detS"]),
                },
            ],
            footnotes=summary_footnotes,
        )
    else:
        report.table(
            "summary_table",
            title="Hotelling T² Control Chart Summary",
            columns=[
                _col("numVariables", "Number of Variables", "int"),
                _col("numObservations", "Number of Observations", "int"),
                _col("confidenceLevel", "Confidence Level", "number"),
                _col("lcl", "LCL", "number"),
                _col("ucl", "UCL", "number"),
                _col("detS", "|S|", "number"),
            ],
            rows=[
                {
                    "numVariables": int(res["p"]),
                    "numObservations": int(res["nTraining"]),
                    "confidenceLevel": safe_float(res["confidenceLevel"]),
                    "lcl": safe_float(res["lcl1"]),
                    "ucl": safe_float(res["ucl1"]),
                    "detS": safe_float(res["detS"]),
                }
            ],
            footnotes=summary_footnotes,
        )

    # 3. Variable Centers Table
    if opts.center_table:
        center_fns = (
            [_fn("center_train_only", f"Centers estimated from training phase ({res['trainingLevel']}) only.")]
            if has_stage
            else []
        )
        report.table(
            "center_table",
            title="Variable Centers",
            columns=[
                _col("variable", "Variable", "string"),
                _col("center", "Center", "number"),
            ],
            rows=[
                {"variable": vname, "center": safe_float(val)}
                for vname, val in zip(var_display_names, res["center"])
            ],
            footnotes=center_fns,
        )

    # 4. Covariance Matrix Table (D11-safe column keys via slug!)
    if opts.covariance_matrix_table:
        cov_keys = [slug(f"cov_{i}") for i in range(p)]
        cov_cols = [_col("variable", "", "string")] + [
            _col(ck, vname, "number") for ck, vname in zip(cov_keys, var_display_names)
        ]
        cov_rows: list[dict[str, Any]] = []
        for i, vname in enumerate(var_display_names):
            row_d: dict[str, Any] = {"variable": vname}
            for j, ck in enumerate(cov_keys):
                row_d[ck] = safe_float(res["cov"][i][j])
            cov_rows.append(row_d)
        cov_fns = (
            [_fn("cov_train_only", f"Covariance matrix estimated from training phase ({res['trainingLevel']}) only.")]
            if has_stage
            else []
        )
        report.table(
            "covariance_table",
            title="Covariance Matrix",
            columns=cov_cols,
            rows=cov_rows,
            footnotes=cov_fns,
        )

    # 5. Hotelling T² Values Table
    if opts.t_squared_values_table:
        tsq_cols: list[jasp.TableColumn] = [_col("sample", "Sample", "int")]
        if has_axis:
            tsq_cols.append(_col("timestamp", x_axis_title, "string"))
        tsq_cols.append(_col("tsq", "T²", "number"))
        tsq_cols.append(_col("status", "Status", "string"))
        if phased:
            tsq_cols.append(_col("phase", "Phase", "string"))

        tsq_rows: list[dict[str, Any]] = []
        if phased:
            all_tsq = list(res["tsq1"]) + list(res["tsq2"])
            ucl1 = float(res["ucl1"])
            ucl2 = float(res["ucl2"])
            n_train = int(res["nTraining"])
            n_test = int(res["nTest"])
            phase_strs = [f"Training ({res['trainingLevel']})"] * n_train + ["Test"] * n_test
            ucls = [ucl1] * n_train + [ucl2] * n_test
            tsq_fn = [_fn("tsq_limits", f"Training UCL = {round(ucl1, 4)}, Test UCL = {round(ucl2, 4)}")]
        else:
            all_tsq = list(res["tsq1"])
            ucl1 = float(res["ucl1"])
            lcl1 = float(res["lcl1"])
            phase_strs = []
            ucls = [ucl1] * len(all_tsq)
            tsq_fn = [_fn("tsq_limits", f"UCL = {round(ucl1, 4)}, LCL = {round(lcl1, 4)}")]

        for idx, (tv, u_lim) in enumerate(zip(all_tsq, ucls), start=1):
            row_t: dict[str, Any] = {
                "sample": idx,
                "tsq": safe_float(tv),
                "status": "Out of control" if tv > u_lim else "In control",
            }
            if has_axis:
                row_t["timestamp"] = (
                    ordered_axis_labels[idx - 1]
                    if (ordered_axis_labels is not None and idx - 1 < len(ordered_axis_labels))
                    else None
                )
            if phased:
                row_t["phase"] = phase_strs[idx - 1]
            tsq_rows.append(row_t)

        report.table(
            "tsq_values_table",
            title="Hotelling T² Values",
            columns=tsq_cols,
            rows=tsq_rows,
            footnotes=tsq_fn,
        )

    # 6. ComputedColumnField export (`tsqColumn`) aligned to original input row order
    tsq_col_name = opts.tsq_column.strip()
    if tsq_col_name and (opts.add_tsq_to_data is not False):
        if phased:
            tsq_kept: list[float] = [0.0] * len(is_train_mask)
            i1 = 0
            i2 = 0
            for pos, is_t in enumerate(is_train_mask):
                if is_t:
                    tsq_kept[pos] = float(res["tsq1"][i1])
                    i1 += 1
                else:
                    tsq_kept[pos] = float(res["tsq2"][i2])
                    i2 += 1
        else:
            tsq_kept = [float(v) for v in res["tsq1"]]

        aligned_values: list[float | None] = [None] * n_raw
        kept_pos = 0
        for orig_i in range(n_raw):
            if bool(complete_mask[orig_i]):
                val = tsq_kept[kept_pos]
                aligned_values[orig_i] = val if math.isfinite(val) else None
                kept_pos += 1

        report.output_column(
            "tsq_column",
            name=tsq_col_name,
            values=aligned_values,
            target=data,
            row_ids=raw_row_ids,
            column_type="scale",
            description="Hotelling T² statistic",
        )

    return report
