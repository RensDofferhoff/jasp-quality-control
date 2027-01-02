"""Regression tests for Quality Control P1 visual & VL6 spec fixes (Batch 4).

Covers all 5 fix categories across Python NG:
1. DOE plots (`doeAnalysis`): `zero=False` on `Fitted values` & `Yield` (residuals vs fitted, 4-in-1, main effects, interactions).
2. Control chart x-axes (`clean_integer_ticks`, capability I-MR / Xbar-S, Gauge R&R, Test-Retest): ticks start at 1 / first part, end at N / last part, zero trailing empty ticks.
3. Non-colliding phase control limit labels (`multivariateControlCharts` Hotelling T², `timeWeightedCharts` CUSUM & EWMA).
4. Non-colliding, Dark-theme-safe `msaType1Gauge` run chart (external `Reference` legend, tight x-domain `1..N`, untruncated labels).
5. Unclipped `msaGaugeLinearity` bias & linearity y-axis bounds (`domain[0] < min(rawBiases)`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from jasp.testing import assert_valid_document, run as jasp_run

from jasp_quality_control._common import build_control_chart_x_axis, clean_integer_ticks
from jasp_quality_control.capability import process_capability_studies
from jasp_quality_control.control_charts import multivariate_control_charts, time_weighted_charts
from jasp_quality_control.doe import doe_analysis
from jasp_quality_control.msa import (
    msa_gauge_linearity,
    msa_gauge_rr,
    msa_test_retest,
    msa_type1_gauge,
)


def _walk_layers(spec: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if "layer" in spec and isinstance(spec["layer"], list):
        for sub in spec["layer"]:
            if isinstance(sub, dict):
                out.extend(_walk_layers(sub))
    elif "hconcat" in spec or "vconcat" in spec:
        for k in ("hconcat", "vconcat"):
            for sub in spec.get(k, []):
                if isinstance(sub, dict):
                    out.extend(_walk_layers(sub))
    else:
        out.append(spec)
    return out


def _layer_rows(spec: dict[str, Any], layer: dict[str, Any]) -> list[dict[str, Any]]:
    data = layer.get("data") or {}
    if isinstance(data, dict):
        if isinstance(data.get("values"), list):
            return data["values"]
        if isinstance(data.get("name"), str):
            ds = (spec.get("datasets") or {}).get(data["name"])
            if isinstance(ds, list):
                return ds
    return []


def _find_plot_node(doc: Any, plot_id: str) -> dict[str, Any]:
    dumped = doc.model_dump(by_alias=True, exclude_none=True)

    def _search(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
        for n in nodes:
            if n.get("type") == "plot" and n.get("id") == plot_id:
                return n
            for ck in ("nodes", "children"):
                if isinstance(n.get(ck), list):
                    found = _search(n[ck])
                    if found is not None:
                        return found
        return None

    node = _search(dumped.get("nodes", []))
    assert node is not None, f"Plot node '{plot_id}' not found"
    return node


def _extract_x_axes(spec: dict[str, Any]) -> list[dict[str, Any]]:
    axes: list[dict[str, Any]] = []
    for lyr in _walk_layers(spec):
        x = (lyr.get("encoding") or {}).get("x")
        if isinstance(x, dict) and isinstance(x.get("axis"), dict):
            axes.append(x["axis"])
    return axes


class TestCleanIntegerTicks:
    @pytest.mark.parametrize("n", [1, 5, 8, 10, 20, 30, 60, 90, 100, 5000])
    def test_brackets_endpoints_and_stays_bounded(self, n: int) -> None:
        ticks = clean_integer_ticks(1, n, max_ticks=10)
        assert ticks[0] == 1
        assert ticks[-1] == n
        assert len(ticks) <= 10
        assert ticks == sorted(set(ticks))
        assert all(1 <= t <= n for t in ticks)

    def test_custom_labels_include_first_and_last(self) -> None:
        lbls = [f"TR{i:02d}" for i in range(1, 91)]
        ax = build_control_chart_x_axis(1, 90, axis_labels=lbls).to_dict()
        assert ax["values"][0] == 1
        assert ax["values"][-1] == 90
        assert "TR01" in ax["labelExpr"]
        assert "TR90" in ax["labelExpr"]
        assert all(v <= 90 for v in ax["values"])


class TestDoeZeroFalseScales:
    def test_factorial_four_in_one_main_effects_and_interactions_zero_false(self) -> None:
        rng = np.random.default_rng(101)
        rows = []
        for rep in range(2):
            for t in (150.0, 200.0):
                for p in (2.0, 4.0):
                    for c in (1.0, 3.0):
                        y = 70.0 + 0.08 * (t - 175.0) - 2.5 * (p - 3.0) + 3.0 * (c - 2.0) + rng.normal(0, 0.5)
                        rows.append({"Temp": t, "Pressure": p, "Catalyst": c, "Yield": float(y)})
        df = pl.DataFrame(rows)
        res = jasp_run(
            doe_analysis,
            df,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Yield"],
                "continuousFactorsFactorial": ["Temp", "Pressure", "Catalyst"],
                "codeFactors": True,
                "highestOrder": True,
                "order": 2,
                "fourInOneResidualPlot": True,
                "mainEffectsPlot": True,
                "mainEffectsPlotCi": True,
                "interactionPlot": True,
                "interactionPlotCi": True,
            },
        )
        assert_valid_document(res.document)

        # 1. 4-in-1 Residuals vs. Fitted panel must have x.scale.zero == False
        spec_4in1 = _find_plot_node(res.document, "Yield_four_in_one")["spec"]
        fitted_layers = [
            lyr
            for lyr in _walk_layers(spec_4in1)
            if ((lyr.get("encoding") or {}).get("x") or {}).get("title") == "Fitted values"
        ]
        assert fitted_layers, "Residuals vs. Fitted panel missing"
        for lyr in fitted_layers:
            assert lyr["encoding"]["x"]["scale"]["zero"] is False

        # 2. Main Effect & Interaction plots must have y.scale.zero == False (not squashed at 0..80)
        for pid in ("Yield_me_1_Pressure", "Yield_int_2_Pressure_x_Catalyst"):
            spec_eff = _find_plot_node(res.document, pid)["spec"]
            y_layers = [lyr for lyr in _walk_layers(spec_eff) if isinstance((lyr.get("encoding") or {}).get("y"), dict)]
            assert y_layers
            for lyr in y_layers:
                assert lyr["encoding"]["y"]["scale"]["zero"] is False

    def test_rsm_standalone_residuals_vs_fitted_zero_false(self) -> None:
        rng = np.random.default_rng(202)
        pts = [
            (-1, -1), (1, -1), (-1, 1), (1, 1),
            (-1.414, 0), (1.414, 0), (0, -1.414), (0, 1.414),
            (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
        ]
        rows = [
            {
                "RsmTemp": 100.0 + 10.0 * x1,
                "RsmTime": 30.0 + 5.0 * x2,
                "RsmYield": float(82.0 + 3.0 * x1 - 2.0 * x2 - 1.5 * x1 * x1 - 1.0 * x2 * x2 + rng.normal(0, 0.4)),
            }
            for x1, x2 in pts
        ]
        df = pl.DataFrame(rows)
        res = jasp_run(
            doe_analysis,
            df,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["RsmYield"],
                "continuousFactorsResponseSurface": ["RsmTemp", "RsmTime"],
                "codeFactors": True,
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "plotFitted": True,
            },
        )
        assert_valid_document(res.document)
        spec_fit = _find_plot_node(res.document, "RsmYield_plot_fitted")["spec"]
        x_scales = [
            lyr["encoding"]["x"]["scale"]
            for lyr in _walk_layers(spec_fit)
            if isinstance((lyr.get("encoding") or {}).get("x"), dict)
        ]
        assert x_scales and all(sc.get("zero") is False for sc in x_scales)


class TestControlChartXAxesAndLabels:
    def test_capability_imr_and_subgroups_axes_bracket_all_points(self) -> None:
        rng = np.random.default_rng(303)
        df_ind = pl.DataFrame({"x": rng.weibull(2.2, size=100) * 10.0})
        res_ind = jasp_run(
            process_capability_studies,
            df_ind,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "x",
                "subgroupSizeType": "manual",
                "manualSubgroupSizeValue": 1.0,
                "capabilityStudyType": "nonNormalCapabilityAnalysis",
                "nonNormalDistribution": "weibull",
                "controlChart": True,
                "controlChartType": "xmr",
                "histogram": False,
                "probabilityPlot": False,
                "processCapabilityPlot": False,
                "processCapabilityTable": False,
            },
        )
        assert_valid_document(res_ind.document)
        for pid in ("control_chart_upper", "control_chart_lower"):
            axes = _extract_x_axes(_find_plot_node(res_ind.document, pid)["spec"])
            assert axes
            for ax in axes:
                assert ax["values"][0] == 1
                assert ax["values"][-1] == 100
                assert max(ax["values"]) == 100

        df_sub = pl.DataFrame(
            {
                "y": rng.normal(50.0, 0.8, size=100),
                "sg": [f"SG{i:02d}" for i in range(1, 21) for _ in range(5)],
            }
        )
        res_sub = jasp_run(
            process_capability_studies,
            df_sub,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "y",
                "subgroupSizeType": "groupingVariable",
                "subgroup": "sg",
                "groupingVariableMethod": "newLabel",
                "capabilityStudyType": "normalCapabilityAnalysis",
                "controlChart": True,
                "controlChartType": "xBarS",
                "histogram": False,
                "probabilityPlot": False,
                "processCapabilityPlot": False,
                "processCapabilityTable": False,
            },
        )
        assert_valid_document(res_sub.document)
        for pid in ("control_chart_upper", "control_chart_lower"):
            axes = _extract_x_axes(_find_plot_node(res_sub.document, pid)["spec"])
            assert axes
            for ax in axes:
                assert ax["values"][0] == 1
                assert ax["values"][-1] == 20
                assert "SG01" in ax["labelExpr"]
                assert "SG20" in ax["labelExpr"]

    def test_gauge_rr_and_test_retest_part_labels_no_trailing_ticks(self) -> None:
        rng = np.random.default_rng(404)
        rows = []
        for op in ("Op A", "Op B", "Op C"):
            for p_i in range(1, 11):
                for _ in range(3):
                    rows.append({"op": op, "part": f"P{p_i:02d}", "meas": float(10.0 + 0.5 * p_i + rng.normal(0, 0.15))})
        res_rr = jasp_run(
            msa_gauge_rr,
            pl.DataFrame(rows),
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "meas",
                "partLongFormat": "part",
                "operatorLongFormat": "op",
                "rChart": True,
                "xBarChart": True,
                "anova": False,
                "varianceComponentsGraph": False,
                "partMeasurementPlot": False,
                "operatorMeasurementPlot": False,
                "partByOperatorMeasurementPlot": False,
                "trafficLightChart": False,
            },
        )
        assert_valid_document(res_rr.document)
        for pid in ("r_chart_plot", "xbar_chart_plot"):
            axes = _extract_x_axes(_find_plot_node(res_rr.document, pid)["spec"])
            assert axes
            for ax in axes:
                assert ax["values"][0] == 1
                assert ax["values"][-1] == 30
                assert "P01" in ax["labelExpr"]
                assert "P10" in ax["labelExpr"]

        tr_df = pl.DataFrame(
            {
                "part": [f"TR{i:02d}" for i in range(1, 91)],
                "m1": rng.normal(10.0, 1.0, size=90),
                "m2": rng.normal(10.0, 1.0, size=90),
            }
        )
        res_tr = jasp_run(
            msa_test_retest,
            tr_df,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["m1", "m2"],
                "partWideFormat": "part",
                "rChart": True,
                "runChartPart": False,
                "scatterPlotMeasurement": False,
                "trafficLightChart": False,
            },
        )
        assert_valid_document(res_tr.document)
        axes_tr = _extract_x_axes(_find_plot_node(res_tr.document, "r_chart_plot")["spec"])
        assert axes_tr
        for ax in axes_tr:
            assert ax["values"][0] == 1
            assert ax["values"][-1] == 90
            assert "TR01" in ax["labelExpr"]
            assert "TR90" in ax["labelExpr"]

    def test_phased_hotelling_and_cusum_ewma_have_zero_divider_collisions(self) -> None:
        rng = np.random.default_rng(505)
        n1, n2 = 30, 30
        df_tw = pl.DataFrame(
            {
                "m1": np.concatenate([rng.normal(10.0, 0.4, n1), rng.normal(10.5, 0.4, n2)]),
                "m2": np.concatenate([rng.normal(10.0, 0.4, n1), rng.normal(10.5, 0.4, n2)]),
                "m3": np.concatenate([rng.normal(10.0, 0.4, n1), rng.normal(10.5, 0.4, n2)]),
                "stage": ["Phase 1"] * n1 + ["Phase 2"] * n2,
            }
        )
        res_tw = jasp_run(
            time_weighted_charts,
            df_tw,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["m1", "m2", "m3"],
                "stagesWideFormat": "stage",
                "cumulativeSumChart": True,
                "cumulativeSumChartTarget": 10.0,
                "exponentiallyWeightedMovingAverageChart": True,
            },
        )
        assert_valid_document(res_tw.document)
        for pid in ("cusum_plot", "ewma_plot"):
            spec = _find_plot_node(res_tw.document, pid)["spec"]
            axes = _extract_x_axes(spec)
            assert axes[0]["values"][0] == 1
            assert axes[0]["values"][-1] == 60
            # Verify NO text label sits at the vertical phase divider (x in [29.8, 31.2])
            phase1_cap_found = False
            for lyr in _walk_layers(spec):
                mk = lyr.get("mark")
                mtype = mk.get("type") if isinstance(mk, dict) else mk
                if mtype == "text":
                    for row in _layer_rows(spec, lyr):
                        rx = float(row.get("x", -1))
                        assert not (29.8 <= rx <= 31.2), f"{pid} has label colliding with divider at x={rx}: {row}"
                        if "UCL" in str(row.get("label", "")) and rx < 25.0:
                            phase1_cap_found = True
            assert phase1_cap_found, f"{pid} missing Phase 1 header limit caption"

        df_mv = pl.DataFrame(
            {
                "v1": np.concatenate([rng.normal(0, 1, 36), rng.normal(1.2, 1, 24)]),
                "v2": np.concatenate([rng.normal(0, 1, 36), rng.normal(0.8, 1, 24)]),
                "v3": np.concatenate([rng.normal(0, 1, 36), rng.normal(0.5, 1, 24)]),
                "phase": ["Phase I"] * 36 + ["Phase II"] * 24,
                "ts": [f"T{i:02d}" for i in range(1, 61)],
            }
        )
        res_mv = jasp_run(
            multivariate_control_charts,
            df_mv,
            {"variables": ["v1", "v2", "v3"], "stage": "phase", "axisLabels": "ts"},
        )
        assert_valid_document(res_mv.document)
        spec_mv = _find_plot_node(res_mv.document, "tsq_chart")["spec"]
        axes_mv = _extract_x_axes(spec_mv)
        assert axes_mv[0]["values"][0] == 1
        assert axes_mv[0]["values"][-1] == 60
        assert "T01" in axes_mv[0]["labelExpr"] and "T60" in axes_mv[0]["labelExpr"]
        p1_found = False
        for lyr in _walk_layers(spec_mv):
            mk = lyr.get("mark")
            mtype = mk.get("type") if isinstance(mk, dict) else mk
            if mtype == "text":
                for row in _layer_rows(spec_mv, lyr):
                    rx = float(row.get("x", -1))
                    assert not (35.8 <= rx <= 37.5), f"tsq_chart label collides with divider at x={rx}: {row}"
                    if "UCL" in str(row.get("label", "")) and rx < 30.0:
                        p1_found = True
        assert p1_found, "tsq_chart missing Phase I header limit caption"


class TestMsaType1AndLinearityFixes:
    def test_type1_run_chart_uses_legend_no_struck_through_inline_text(self) -> None:
        rng = np.random.default_rng(606)
        df = pl.DataFrame({"m": rng.normal(10.015, 0.04, size=90)})
        res = jasp_run(
            msa_type1_gauge,
            df,
            {
                "measurement": "m",
                "referenceValue": 10.0,
                "toleranceRange": 2.0,
                "percentToleranceForCg": 20.0,
                "studyVarianceMultiplier": "6",
                "runChart": True,
                "runChartToleranceLimitLines": True,
                "histogram": False,
            },
        )
        assert_valid_document(res.document)
        spec = _find_plot_node(res.document, "bias_run_chart")["spec"]
        layers = _walk_layers(spec)
        # No inline text layers struck through by rules
        assert not any(((l.get("mark") or {}).get("type") if isinstance(l.get("mark"), dict) else l.get("mark")) == "text" for l in layers)
        # Shared Reference legend with untruncated labelLimit
        rule_colors = [
            l["encoding"]["color"]
            for l in layers
            if ((l.get("mark") or {}).get("type") if isinstance(l.get("mark"), dict) else l.get("mark")) == "rule"
            and isinstance((l.get("encoding") or {}).get("color"), dict)
        ]
        assert rule_colors
        assert rule_colors[0]["legend"]["title"] == "Reference"
        assert rule_colors[0]["legend"].get("labelLimit", 0) >= 180
        # Tight x-axis ticks 1..90 (no trailing 100/110)
        axes = _extract_x_axes(spec)
        assert axes and axes[0]["values"][0] == 1 and axes[0]["values"][-1] == 90

    def test_linearity_bias_y_domain_pads_below_lowest_observation(self) -> None:
        # Lowest observed bias at Ref=2 is -0.19; must never be clipped at domain[0]
        rows = []
        refs = [2.0, 4.0, 6.0, 8.0, 10.0]
        offsets = [-0.19, -0.05, 0.0, 0.04, 0.08]
        for idx_r, r in enumerate(refs):
            for rep, off in enumerate(offsets):
                bias = off if (idx_r == 0 and rep == 0) else (0.03 * r - 0.08 + off * 0.5)
                rows.append({"part": f"P{idx_r+1}", "ref": r, "meas": r + bias})
        res = jasp_run(
            msa_gauge_linearity,
            pl.DataFrame(rows),
            {
                "part": "part",
                "standard": "ref",
                "measurement": "meas",
                "linearityAndBiasPlot": True,
                "biasTable": False,
                "linearityTable": False,
                "percentProcessVariationPlot": False,
            },
        )
        assert_valid_document(res.document)
        spec = _find_plot_node(res.document, "bias_and_linearity_plot")["spec"]
        y_domains = [
            l["encoding"]["y"]["scale"]["domain"]
            for l in _walk_layers(spec)
            if isinstance(((l.get("encoding") or {}).get("y") or {}).get("scale"), dict)
            and "domain" in l["encoding"]["y"]["scale"]
        ]
        assert y_domains
        for dom in y_domains:
            assert dom[0] < -0.19 - 1e-3, f"Lowest observed bias -0.19 would clip against y_domain={dom}"
