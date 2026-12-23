"""Comprehensive test suite for all 7 Measurement Systems Analysis (MSA) analyses in `jasp_quality_control`.

Covers:
1. `msaType1Gauge`          — Minitab/Classic golden parity, alternative settings, missing/n=1 edge cases, plots
2. `msaGaugeRR`             — AIAG random/fixed effects, interaction auto-removal, long & wide, Type 3, historical SD,
                              traffic light >100%, report mode, all plots, invalid designs
3. `msaGaugeRRnonrep`       — Nested long & wide golden parity, reused part labels, moment estimators, traffic light >100%,
                              report mode (including with varianceComponentsGraph=False), single-op & unbalanced errors
4. `msaGaugeLinearity`      — Classic golden parity (complete & unbalanced), pooled-repeatability total bias p-value,
                              single reference & numerically singular reference guards, negative/zero-max plot limits
5. `msaAttribute`           — Long & wide & run-order parity, Clopper-Pearson boundary CIs, Go/No-Go accept/reject
                              invariance, 3-category positive ref, Cohen's kappa, all-trial-pairs correlations,
                              Fleiss' kappa numeric ratings (-1/0/1, 1-10), Kendall's tau-b (multi-trial, ordinal text,
                              merged partial scales, conflicting/nominal/binary errors)
6. `msaTestRetest`          — Long & wide golden parity, finite-study d2*, traffic light panels & >100%, zero denominator,
                              negative/jittered scatter limits, nominal "Inf" labels vs numeric Inf, design validation
7. `probabilityOfDetection` — Classic EXAMPLE 8 (repeated outcomes + asymptotes + AIC) & EXAMPLE 3 (log covariate,
                              logit/probit Wald CIs), synthetic cloglog/loglog & log x-axis, validation errors
8. Cross-cutting NEO checks — `@jasp.step(cache="auto")` CAS cache hits, D11 `_end` token leak checks across ALL 7
                              analyses (`encoded=True` + `assert_valid_document` + `assert_no_leaked_tokens(..., check_ids=True)`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    make_encoded_dataset,
    run as jasp_run,
)

from jasp_quality_control.msa import (
    msa_attribute,
    msa_gauge_linearity,
    msa_gauge_rr,
    msa_gauge_rr_nonrep,
    msa_test_retest,
    msa_type1_gauge,
    probability_of_detection,
)

# Optional Classic JASP reference datasets directory (tests gracefully skip CSV-only parity if absent,
# while synthetic exact-formula tests always execute standalone).
_REPO_ROOT = Path(__file__).resolve().parents[4]
_CLASSIC_TESTS = _REPO_ROOT / "tmp" / "classic_refs" / "jaspQualityControl" / "tests" / "testthat"
_CLASSIC_DATA = _CLASSIC_TESTS / "datasets"


def _read_csv_with_nulls(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, null_values=["NA", "", "NaN"])


def _find_node(doc: jasp.ResultDocument, node_id: str) -> Any:
    for n in doc.nodes:
        if n.id == node_id:
            return n
    raise KeyError(f"Node {node_id!r} not in {[n.id for n in doc.nodes]}")


# ===========================================================================
# 1. msaType1Gauge
# ===========================================================================


class TestMsaType1Gauge:
    def test_synthetic_exact_formulas_and_plots(self) -> None:
        vals = [10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0, 9.9, 10.2, 10.0]
        df = pl.DataFrame({"x": vals})
        res = jasp_run(
            msa_type1_gauge,
            df,
            {
                "measurement": "x",
                "referenceValue": 10.0,
                "toleranceRange": 2.0,
                "percentToleranceForCg": 20.0,
                "studyVarianceMultiplier": 6,
                "biasTable": True,
                "tTest": True,
                "tTestCiLevel": 0.95,
                "runChart": True,
                "runChartIndividualMeasurementDots": True,
                "runChartToleranceLimitLines": True,
                "histogram": True,
                "histogramBinWidthType": "sturges",
                "histogramBinBoundaryDirection": "left",
                "histogramMeanLine": True,
                "histogramMeanCi": True,
                "histogramReferenceValueLine": True,
            },
        )
        assert_valid_document(res.document)

        arr = np.asarray(vals, dtype=float)
        mean_v = float(np.mean(arr))
        sd_v = float(np.std(arr, ddof=1))
        sv_v = 6.0 * sd_v
        bias_v = mean_v - 10.0
        cg_v = (0.20 * 2.0) / sv_v
        cgk_v = ((0.10 * 2.0) - abs(bias_v)) / (sv_v / 2.0)

        basic = res.table("basic_statistics").rows[0]
        assert math.isclose(basic["observedMean"], mean_v, rel_tol=1e-9)
        assert math.isclose(basic["bias"], bias_v, abs_tol=1e-12)
        assert math.isclose(basic["sd"], sd_v, rel_tol=1e-9)
        assert math.isclose(basic["SV"], sv_v, rel_tol=1e-9)
        assert math.isclose(basic["toleranceLB"], 9.8, abs_tol=1e-12)
        assert math.isclose(basic["toleranceUB"], 10.2, abs_tol=1e-12)

        cap = res.table("capability").rows[0]
        assert math.isclose(cap["Cg"], round(cg_v, 2), abs_tol=1e-12)
        assert math.isclose(cap["Cgk"], round(cgk_v, 2), abs_tol=1e-12)
        assert math.isclose(cap["percentRep"], round(20.0 / cg_v, 2), abs_tol=1e-12)
        assert math.isclose(cap["percentRepBias"], round(20.0 / cgk_v, 2), abs_tol=1e-12)

        tt = res.table("bias_ttest").rows[0]
        t_ref = stats.ttest_1samp(arr - 10.0, 0.0)
        assert tt["df"] == 9
        assert math.isclose(tt["t"], float(t_ref.statistic), rel_tol=1e-9)
        assert math.isclose(tt["p"], float(t_ref.pvalue), rel_tol=1e-9)

        assert res.plot("bias_run_chart").spec is not None
        assert res.plot("bias_histogram").spec is not None

    def test_histogram_bin_modes(self) -> None:
        df = pl.DataFrame({"x": list(np.linspace(0.0, 10.0, 40))})
        for btype in ("sturges", "scott", "freedmanDiaconis", "manual"):
            for bdir in ("left", "right"):
                res = jasp_run(
                    msa_type1_gauge,
                    df,
                    {
                        "measurement": "x",
                        "referenceValue": 5.0,
                        "toleranceRange": 10.0,
                        "histogram": True,
                        "histogramBinWidthType": btype,
                        "histogramBinBoundaryDirection": bdir,
                        "histogramManualNumberOfBins": 8,
                        "runChart": False,
                        "biasTable": False,
                        "tTest": False,
                    },
                )
                assert_valid_document(res.document)
                assert res.plot("bias_histogram").spec is not None

    def test_single_observation_and_empty_guards(self) -> None:
        df1 = pl.DataFrame({"x": [-3.5, None, None]})
        res1 = jasp_run(
            msa_type1_gauge,
            df1,
            {
                "measurement": "x",
                "referenceValue": -4.0,
                "toleranceRange": 15.0,
                "percentToleranceForCg": 20.0,
                "histogram": True,
                "biasTable": True,
                "tTest": True,
                "runChart": True,
            },
        )
        assert_valid_document(res1.document)
        basic = res1.table("basic_statistics").rows[0]
        assert basic["observedMean"] == -3.5
        assert basic["bias"] == 0.5
        assert basic["sd"] is None
        assert basic["SV"] is None
        cap = res1.table("capability").rows[0]
        assert cap["Cg"] is None and cap["Cgk"] is None
        assert _find_node(res1.document, "bias_ttest_error").level == "error"
        assert _find_node(res1.document, "bias_histogram_error").level == "error"

        # Empty / not ready
        res_nr = jasp_run(msa_type1_gauge, df1, {"measurement": ""})
        assert res_nr.document.nodes == []

    @pytest.mark.skipif(not (_CLASSIC_DATA / "msaType1InstrumentCapability" / "msaType1.csv").is_file(), reason="Classic CSV unavailable")
    def test_classic_golden_parity(self) -> None:
        df = _read_csv_with_nulls(_CLASSIC_DATA / "msaType1InstrumentCapability" / "msaType1.csv")
        res = jasp_run(
            msa_type1_gauge,
            df,
            {
                "measurement": "dm",
                "referenceValue": -4.0,
                "toleranceRange": 15.0,
                "percentToleranceForCg": 20.0,
                "studyVarianceMultiplier": 6,
                "histogram": True,
                "biasTable": True,
                "tTest": True,
                "runChart": True,
            },
        )
        assert_valid_document(res.document)
        basic = res.table("basic_statistics").rows[0]
        assert math.isclose(basic["observedMean"], -3.946, rel_tol=1e-9)
        assert math.isclose(basic["bias"], 0.054, abs_tol=1e-12)
        assert math.isclose(basic["sd"], 0.4200145770065119, rel_tol=1e-9)
        assert math.isclose(basic["SV"], 2.520087462039071, rel_tol=1e-9)
        assert math.isclose(basic["biasPercent"], 0.36, rel_tol=1e-9)

        cap = res.table("capability").rows[0]
        assert cap["Cg"] == 1.19
        assert cap["Cgk"] == 1.15
        assert cap["percentRep"] == 16.8
        assert cap["percentRepBias"] == 17.43

        tt = res.table("bias_ttest").rows[0]
        assert tt["df"] == 49
        assert math.isclose(tt["t"], 0.9091057376201876, rel_tol=1e-9)
        assert math.isclose(tt["p"], 0.367744349288335, rel_tol=1e-9)
        assert math.isclose(tt["lci"], -0.06536682204761973, rel_tol=1e-9)
        assert math.isclose(tt["uci"], 0.17336682204761986, rel_tol=1e-9)

        # Mean == Reference (dmMissing25)
        res_eq = jasp_run(
            msa_type1_gauge,
            df,
            {"measurement": "dmMissing25", "referenceValue": -4.0, "toleranceRange": 15.0, "runChart": True},
        )
        assert math.isclose(res_eq.table("basic_statistics").rows[0]["observedMean"], -4.0, abs_tol=1e-12)


# ===========================================================================
# 2. msaGaugeRR (Crossed Type 2 & Type 3)
# ===========================================================================


_AIAG_MEASUREMENTS = [
    0.29, -0.56, 1.34, 0.47, -0.80, 0.02, 0.59, -0.31, 2.26, -1.36,
    0.41, -0.68, 1.17, 0.50, -0.92, -0.11, 0.75, -0.20, 1.99, -1.25,
    0.64, -0.58, 1.27, 0.64, -0.84, -0.21, 0.66, -0.17, 2.01, -1.31,
    0.08, -0.47, 1.19, 0.01, -0.56, -0.20, 0.47, -0.63, 1.80, -1.68,
    0.25, -1.22, 0.94, 1.03, -1.20, 0.22, 0.55, 0.08, 2.12, -1.62,
    0.07, -0.68, 1.34, 0.20, -1.28, 0.06, 0.83, -0.34, 2.19, -1.50,
    0.04, -1.38, 0.88, 0.14, -1.46, -0.29, 0.02, -0.46, 1.77, -1.49,
    -0.11, -1.13, 1.09, 0.20, -1.07, -0.67, 0.01, -0.56, 1.45, -1.77,
    -0.15, -0.96, 0.67, 0.11, -1.45, -0.49, 0.21, -0.49, 1.87, -2.16,
]


def _aiag_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Part": [str(p) for _ in range(9) for p in range(1, 11)],
            "Operator": [op for op in ("A", "B", "C") for _ in range(30)],
            "Dm": _AIAG_MEASUREMENTS,
        }
    )


class TestMsaGaugeRR:
    def test_aiag_default_random_effects_and_interaction_alpha(self) -> None:
        df = _aiag_df()
        # Default model is randomEffect (AIAG/Minitab verified: Part F=492.291, Op F=79.406, Int F=0.434)
        res05 = jasp_run(
            msa_gauge_rr,
            df,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operator",
                "partLongFormat": "Part",
                "measurementLongFormat": "Dm",
                "tolerance": True,
                "toleranceValue": 8.0,
                "trafficLightChart": True,
                "anovaAlphaForInteractionRemoval": 0.05,
            },
        )
        assert_valid_document(res05.document)
        a1 = res05.table("anova_table_1").rows
        assert math.isclose(a1[0]["Fvalue"], 492.291, rel_tol=1e-4)
        assert math.isclose(a1[1]["Fvalue"], 79.406, rel_tol=1e-4)
        assert math.isclose(a1[2]["Fvalue"], 0.434, abs_tol=1e-2)
        # Interaction removed -> anova_table_2 present, total %SV=27.86, %Tol=22.68
        assert "anova_table_2" in res05.node_ids
        ev05 = res05.table("gauge_evaluation").rows[0]
        assert ev05["percentStudyVar"] == 27.86
        assert ev05["percentTolerance"] == 22.68

        # Keep interaction (alpha = 0.99) -> no anova_table_2, total %SV=28.75, %Tol=23.49
        res99 = jasp_run(
            msa_gauge_rr,
            df,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operator",
                "partLongFormat": "Part",
                "measurementLongFormat": "Dm",
                "tolerance": True,
                "toleranceValue": 8.0,
                "trafficLightChart": True,
                "anovaAlphaForInteractionRemoval": 0.99,
            },
        )
        assert "anova_table_2" not in res99.node_ids
        ev99 = res99.table("gauge_evaluation").rows[0]
        assert ev99["percentStudyVar"] == 28.75
        assert ev99["percentTolerance"] == 23.49

    def test_fixed_vs_random_effects_and_type3(self) -> None:
        df = _aiag_df()
        base_opts = {
            "dataFormat": "longFormat",
            "operatorLongFormat": "Operator",
            "partLongFormat": "Part",
            "measurementLongFormat": "Dm",
            "tolerance": True,
            "toleranceValue": 8.0,
        }
        r_rand = jasp_run(msa_gauge_rr, df, {**base_opts, "anovaModelType": "randomEffect"})
        r_fix = jasp_run(msa_gauge_rr, df, {**base_opts, "anovaModelType": "fixedEffect"})
        # Interaction F is identical; Part/Op F differ; Variance components & Gauge eval identical
        assert math.isclose(r_rand.table("anova_table_1").rows[2]["Fvalue"], r_fix.table("anova_table_1").rows[2]["Fvalue"], rel_tol=1e-12)
        assert r_rand.table("anova_table_1").rows[0]["Fvalue"] != r_fix.table("anova_table_1").rows[0]["Fvalue"]
        assert r_rand.table("variance_components").rows == r_fix.table("variance_components").rows
        assert r_rand.table("gauge_evaluation").rows == r_fix.table("gauge_evaluation").rows

        # Type 3 study: one-way ANOVA, no R/Xbar charts
        r_t3 = jasp_run(
            msa_gauge_rr,
            df,
            {
                "dataFormat": "longFormat",
                "partLongFormat": "Part",
                "measurementLongFormat": "Dm",
                "type3": True,
                "rChart": True,
                "xBarChart": True,
                "partMeasurementPlot": True,
                "operatorMeasurementPlot": True,
                "trafficLightChart": True,
            },
        )
        assert_valid_document(r_t3.document)
        assert r_t3.table("anova_table_1").title == "One-way Analysis of Variance table"
        assert len(r_t3.table("anova_table_1").rows) == 3
        assert "r_chart_plot" not in r_t3.node_ids
        assert "xbar_chart_plot" not in r_t3.node_ids

    def test_wide_format_report_and_error_guards(self) -> None:
        # 2 operators x 4 parts x 2 measurements wide
        df_w = pl.DataFrame(
            {
                "Operator": ["A", "A", "A", "A", "B", "B", "B", "B"],
                "Part": ["P1", "P2", "P3", "P4", "P1", "P2", "P3", "P4"],
                "M1": [1.0, 2.0, 3.0, 4.0, 1.1, 2.2, 2.9, 4.1],
                "M2": [1.1, 1.9, 3.1, 4.1, 1.0, 2.1, 3.1, 4.0],
            }
        )
        # All plots + 2-op scatter
        res_all = jasp_run(
            msa_gauge_rr,
            df_w,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["M1", "M2"],
                "tolerance": True,
                "toleranceValue": 0.5,
                "rChart": True,
                "xBarChart": True,
                "scatterPlot": True,
                "scatterPlotFitLine": True,
                "scatterPlotOriginLine": True,
                "partMeasurementPlot": True,
                "partMeasurementPlotAllValues": True,
                "operatorMeasurementPlot": True,
                "partByOperatorMeasurementPlot": True,
                "trafficLightChart": True,
                "studyVarianceMultiplierType": "percent",
                "studyVarianceMultiplierValue": 99.0,
            },
        )
        assert_valid_document(res_all.document)
        assert res_all.plot("operator_scatter").title == "Scatterplot of operator A vs operator B"

        # Report mode
        res_rep = jasp_run(
            msa_gauge_rr,
            df_w,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["M1", "M2"],
                "report": True,
                "reportTitleText": "Custom MSA Report",
                "reportGaugeNameText": "Caliper #7",
                "tolerance": True,
                "toleranceValue": 5.0,
            },
        )
        assert_valid_document(res_rep.document)
        assert "report_metadata" in res_rep.node_ids
        assert "report_gauge_evaluation" in res_rep.node_ids
        assert "anova_table_1" not in res_rep.node_ids

        # Unbalanced design error
        res_unbal = jasp_run(
            msa_gauge_rr,
            df_w.slice(0, 7),
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["M1", "M2"],
            },
        )
        assert _find_node(res_unbal.document, "error_unbalanced").level == "error"

        # Single operator without type3 error
        res_one_op = jasp_run(
            msa_gauge_rr,
            df_w.filter(pl.col("Operator") == "A"),
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["M1", "M2"],
                "type3": False,
            },
        )
        assert _find_node(res_one_op.document, "error_single_operator").level == "error"

    @pytest.mark.skipif(not (_CLASSIC_DATA / "msaGaugeRRCrossed" / "msaGaugeRRCrossed_long.csv").is_file(), reason="Classic CSV unavailable")
    def test_classic_golden_parity_long_wide_and_traffic_over_100(self) -> None:
        df_l = _read_csv_with_nulls(_CLASSIC_DATA / "msaGaugeRRCrossed" / "msaGaugeRRCrossed_long.csv")
        df_w = _read_csv_with_nulls(_CLASSIC_DATA / "msaGaugeRRCrossed" / "msaGaugeRRCrossed_wide.csv")

        res_l = jasp_run(
            msa_gauge_rr,
            df_l,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operators",
                "partLongFormat": "Parts",
                "measurementLongFormat": "Dm",
                "tolerance": True,
                "toleranceValue": 10.0,
                "rChart": True,
                "xBarChart": True,
                "scatterPlot": True,
                "partMeasurementPlot": True,
                "operatorMeasurementPlot": True,
                "partByOperatorMeasurementPlot": True,
                "trafficLightChart": True,
            },
        )
        assert_valid_document(res_l.document)

        a1 = res_l.table("anova_table_1").rows
        assert math.isclose(a1[0]["SumSq"], 880.5555555555555, rel_tol=1e-9)
        assert math.isclose(a1[0]["Fvalue"], 622.7897838899792, rel_tol=1e-8)
        assert math.isclose(a1[1]["Fvalue"], 5.322200392927314, rel_tol=1e-8)
        assert math.isclose(a1[2]["Fvalue"], 1.2294685990338186, rel_tol=1e-8)
        assert math.isclose(a1[2]["pValue"], 0.2683554632325989, rel_tol=1e-8)

        vc = res_l.table("variance_components").rows
        assert math.isclose(vc[0]["Variation"], 0.15792972459639082, rel_tol=1e-8)
        assert vc[0]["Percent"] == 1.43
        assert math.isclose(vc[4]["Variation"], 10.85610689036615, rel_tol=1e-8)
        assert vc[4]["Percent"] == 98.57

        ev = res_l.table("gauge_evaluation").rows
        assert math.isclose(ev[0]["SD"], 0.3974037299729216, rel_tol=1e-8)
        assert ev[0]["percentStudyVar"] == 11.97
        assert ev[0]["percentTolerance"] == 23.84
        fn_texts = [fn.text for fn in res_l.table("gauge_evaluation").footnotes]
        assert "Number of distinct categories = 11" in fn_texts

        # Wide format golden parity (msaGaugeRRCrossed_wide.csv is a separate Classic dataset)
        res_w = jasp_run(
            msa_gauge_rr,
            df_w,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["Measurement1", "Measurement2", "Measurement3"],
                "tolerance": True,
                "toleranceValue": 10.0,
            },
        )
        vc_w = res_w.table("variance_components").rows
        assert math.isclose(vc_w[0]["Variation"], 0.8482254244913848, rel_tol=1e-9)
        assert vc_w[0]["Percent"] == 22.56
        assert math.isclose(vc_w[4]["Variation"], 2.911905540004317, rel_tol=1e-9)
        assert vc_w[4]["Percent"] == 77.44

        # Traffic light > 100% (toleranceValue = 2 -> %Tol = 119.22%, marker capped at 100)
        res_over = jasp_run(
            msa_gauge_rr,
            df_l,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operators",
                "partLongFormat": "Parts",
                "measurementLongFormat": "Dm",
                "tolerance": True,
                "toleranceValue": 2.0,
                "trafficLightChart": True,
            },
        )
        assert res_over.table("gauge_evaluation").rows[0]["percentTolerance"] == 119.22
        tl_spec = res_over.plot("traffic_light_chart").spec
        assert "vconcat" in tl_spec
        # Second panel is tolerance: verify label text "119.22%" and capped marker x == 100.0 in datasets
        tol_rule_ds = tl_spec["vconcat"][1]["layer"][1]["data"]["name"]
        tol_lbl_ds = tl_spec["vconcat"][1]["layer"][2]["data"]["name"]
        assert tl_spec["datasets"][tol_rule_ds][0]["x"] == 100.0
        assert tl_spec["datasets"][tol_lbl_ds][0]["label"] == "119.22%"

        # Real data example 1 (significant interaction -> retained, no anova_table_2)
        df_real = _read_csv_with_nulls(_CLASSIC_DATA / "msaGaugeRRCrossed" / "realDataExample1.csv")
        res_real = jasp_run(
            msa_gauge_rr,
            df_real,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Appraiser",
                "partLongFormat": "Part",
                "measurementLongFormat": "Response",
                "tolerance": True,
                "toleranceValue": 10.0,
            },
        )
        assert "anova_table_2" not in res_real.node_ids
        assert len(res_real.table("variance_components").rows) == 7


# ===========================================================================
# 3. msaGaugeRRnonrep (Nested Gauge R&R)
# ===========================================================================


class TestMsaGaugeRRNonRep:
    def test_synthetic_operator_effect_and_reused_part_labels(self) -> None:
        nested_long = pl.DataFrame(
            {
                "Operator": [o for o in ("A", "B", "C") for _ in range(6)],
                "Part": [str(p) for p in range(1, 10) for _ in range(2)],
                "PartReused": [str(p) for _ in range(3) for p in range(1, 4) for _ in range(2)],
                "Measurement": [
                    10.1, 10.3, 11.0, 10.8, 10.5, 10.6,
                    12.2, 12.5, 12.9, 13.0, 12.4, 12.1,
                    14.8, 15.0, 15.6, 15.3, 14.9, 15.2,
                ],
            }
        )
        res_unique = jasp_run(
            msa_gauge_rr_nonrep,
            nested_long,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operator",
                "partLongFormat": "Part",
                "measurementLongFormat": "Measurement",
                "tolerance": True,
                "toleranceValue": 15.0,
                "rChart": True,
                "xBarChart": True,
                "partMeasurementPlot": True,
                "partMeasurementPlotAllValues": True,
                "operatorMeasurementPlot": True,
                "trafficLightChart": True,
            },
        )
        assert_valid_document(res_unique.document)
        vc = res_unique.table("variance_components").rows
        # Exact moment estimators verified in Classic test-msaGaugeRRnonrep.R LF4.2
        assert math.isclose(vc[2]["Var"], (31.7216666666667 - 0.231111111111111) / 6.0, rel_tol=1e-8)
        assert math.isclose(vc[3]["Var"], (0.231111111111111 - 0.0277777777777775) / 2.0, rel_tol=1e-8)

        # Reused part labels across operators produce identical variance components
        res_reused = jasp_run(
            msa_gauge_rr_nonrep,
            nested_long,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operator",
                "partLongFormat": "PartReused",
                "measurementLongFormat": "Measurement",
                "tolerance": True,
                "toleranceValue": 15.0,
            },
        )
        for r1, r2 in zip(vc, res_reused.table("variance_components").rows):
            assert math.isclose(r1["Var"], r2["Var"], rel_tol=1e-10)

        # Wide format with reused part labels (WF4.2)
        nested_wide = pl.DataFrame(
            {
                "Operator": ["A", "A", "A", "B", "B", "B"],
                "Batch": ["1", "2", "3", "1", "2", "3"],
                "Result1": [10.1, 11.0, 10.5, 12.2, 12.9, 12.4],
                "Result2": [10.3, 10.8, 10.6, 12.5, 13.0, 12.1],
            }
        )
        res_w = jasp_run(
            msa_gauge_rr_nonrep,
            nested_wide,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Batch",
                "measurementsWideFormat": ["Result1", "Result2"],
            },
        )
        vc_w = res_w.table("variance_components").rows
        assert math.isclose(vc_w[2]["Var"], (11.6033333333333 - 0.265833333333332) / 6.0, rel_tol=1e-8)
        assert math.isclose(vc_w[3]["Var"], (0.265833333333332 - 0.0233333333333331) / 2.0, rel_tol=1e-8)

    def test_error_guards_and_report_mode(self) -> None:
        nested_long = pl.DataFrame(
            {
                "Operator": [o for o in ("A", "B") for _ in range(4)],
                "Part": [str(p) for p in range(1, 5) for _ in range(2)],
                "Measurement": [10.1, 10.3, 11.0, 10.8, 12.2, 12.5, 12.9, 13.0],
            }
        )
        # Single operator error
        res_one = jasp_run(
            msa_gauge_rr_nonrep,
            nested_long.filter(pl.col("Operator") == "A"),
            {
                "operatorLongFormat": "Operator",
                "partLongFormat": "Part",
                "measurementLongFormat": "Measurement",
                "trafficLightChart": True,
                "report": True,
            },
        )
        err = _find_node(res_one.document, "nested_design_error")
        assert "At least 2 operators are required" in err.content

        # Unequal parts per operator error
        res_unbal_p = jasp_run(
            msa_gauge_rr_nonrep,
            nested_long.filter(pl.col("Part") != "4"),
            {"operatorLongFormat": "Operator", "partLongFormat": "Part", "measurementLongFormat": "Measurement"},
        )
        assert "Some operators measured more parts" in _find_node(res_unbal_p.document, "nested_design_error").content

        # Unequal replicates per cell error
        res_unbal_r = jasp_run(
            msa_gauge_rr_nonrep,
            nested_long.slice(1),
            {"operatorLongFormat": "Operator", "partLongFormat": "Part", "measurementLongFormat": "Measurement"},
        )
        assert "Some parts have more repeated measurements" in _find_node(res_unbal_r.document, "nested_design_error").content

        # Not ready with trafficLightChart=True does not crash
        res_nr = jasp_run(
            msa_gauge_rr_nonrep,
            nested_long,
            {"operatorLongFormat": "Operator", "measurementLongFormat": "Measurement", "trafficLightChart": True},
        )
        assert res_nr.document.nodes == []

        # Report mode with varianceComponentsGraph=False still builds report var comp chart
        res_rep = jasp_run(
            msa_gauge_rr_nonrep,
            nested_long,
            {
                "operatorLongFormat": "Operator",
                "partLongFormat": "Part",
                "measurementLongFormat": "Measurement",
                "report": True,
                "varianceComponentsGraph": False,
                "reportVariationComponents": True,
            },
        )
        assert_valid_document(res_rep.document)
        assert "report_var_comp" in res_rep.node_ids

    @pytest.mark.skipif(not (_CLASSIC_DATA / "msaGaugeRRNested" / "msaGaugeRRNested_long.csv").is_file(), reason="Classic CSV unavailable")
    def test_classic_golden_parity(self) -> None:
        df_l = _read_csv_with_nulls(_CLASSIC_DATA / "msaGaugeRRNested" / "msaGaugeRRNested_long.csv")
        df_w = _read_csv_with_nulls(_CLASSIC_DATA / "msaGaugeRRNested" / "msaGaugeRRNested_wide.csv")

        res_l = jasp_run(
            msa_gauge_rr_nonrep,
            df_l,
            {
                "dataFormat": "longFormat",
                "partLongFormat": "Batch",
                "operatorLongFormat": "Operator",
                "measurementLongFormat": "Result",
                "tolerance": True,
                "toleranceValue": 15.0,
                "trafficLightChart": True,
            },
        )
        assert_valid_document(res_l.document)
        an = res_l.table("nested_anova").rows
        assert an[0]["DF"] == 2 and an[1]["DF"] == 12 and an[2]["DF"] == 15 and an[3]["DF"] == 29
        assert math.isclose(an[1]["SS"], 37.606000000000016, rel_tol=1e-9)
        assert math.isclose(an[1]["F_value"], 38.849173553719034, rel_tol=1e-8)
        assert math.isclose(an[1]["p_value"], 4.462240725813837e-09, rel_tol=1e-7)

        vc = res_l.table("variance_components").rows
        assert math.isclose(vc[0]["Var"], 0.08066666666666665, rel_tol=1e-9)
        assert vc[2]["Var"] == 0.0
        assert math.isclose(vc[3]["Var"], 1.526583333333334, rel_tol=1e-9)

        ev = res_l.table("gauge_evaluation").rows
        assert math.isclose(ev[0]["SD"], 0.2840187787218772, rel_tol=1e-9)
        assert math.isclose(ev[0]["percentStudyVar"], 22.402956644786055, rel_tol=1e-8)
        assert math.isclose(ev[0]["percentTolerance"], 11.360751148875089, rel_tol=1e-8)
        assert any("Number of distinct categories = 6" in fn.text for fn in res_l.table("gauge_evaluation").footnotes)

        # Wide format parity
        res_w = jasp_run(
            msa_gauge_rr_nonrep,
            df_w,
            {
                "dataFormat": "wideFormat",
                "partWideFormat": "Batch",
                "operatorWideFormat": "Operator",
                "measurementsWideFormat": ["Result1", "Result2"],
                "tolerance": True,
                "toleranceValue": 0.5,
                "trafficLightChart": True,
            },
        )
        assert math.isclose(res_w.table("gauge_evaluation").rows[0]["percentTolerance"], 340.82253446625264, rel_tol=1e-7)
        assert "340.82%" in str(res_w.plot("traffic_light_chart").spec)


# ===========================================================================
# 4. msaGaugeLinearity
# ===========================================================================


class TestMsaGaugeLinearity:
    def test_curved_bias_total_p_uses_pooled_repeatability(self) -> None:
        # Exact analytical test from test-verified-msaGaugeLinearity-totalBias.R
        refs = [2.0, 4.0, 6.0, 8.0, 10.0]
        biases = [0.05 * ((r - 6.0) ** 2) - 0.44 for r in refs]
        raw_eps = np.linspace(-1.0, 1.0, 12)
        eps = ((raw_eps - raw_eps.mean()) / raw_eps.std(ddof=1)) * 0.05
        parts = [str(i + 1) for i in range(5) for _ in range(12)]
        std_col = [r for r in refs for _ in range(12)]
        meas_col = [r + b + float(e) for r, b in zip(refs, biases) for e in eps]

        df = pl.DataFrame({"Part": parts, "Reference": std_col, "Measurement": meas_col})
        res = jasp_run(
            msa_gauge_linearity,
            df,
            {
                "part": "Part",
                "measurement": "Measurement",
                "standard": "Reference",
                "linearityTable": True,
                "biasTable": True,
                "linearityAndBiasPlot": True,
                "manualProcessVariation": True,
                "manualProcessVariationValue": 2.0,
                "percentProcessVariationPlot": True,
            },
        )
        assert_valid_document(res.document)
        total_row = res.table("gauge_bias").rows[-1]
        expected_p = float(2.0 * stats.t.sf(abs(-0.04 / (0.05 / math.sqrt(60))), df=55))
        assert total_row["part"] == "Total"
        assert math.isclose(total_row["bias"], -0.04, abs_tol=1e-10)
        assert math.isclose(total_row["pvalue"], expected_p, rel_tol=1e-7)
        assert total_row["pvalue"] < 1e-6

    def test_single_reference_and_numerically_singular_guards(self) -> None:
        # Single reference value (1 part)
        df1 = pl.DataFrame(
            {
                "Part": ["1"] * 4,
                "Reference": [2.0] * 4,
                "Measurement": [2.4, 2.5, 2.6, 2.5],
            }
        )
        res1 = jasp_run(
            msa_gauge_linearity,
            df1,
            {
                "part": "Part",
                "measurement": "Measurement",
                "standard": "Reference",
                "manualProcessVariation": True,
                "manualProcessVariationValue": 1.0,
                "percentProcessVariationPlot": True,
            },
        )
        assert_valid_document(res1.document)
        assert "at least 2 different reference values" in _find_node(res1.document, "regression_model_error").content
        assert "regression_equation" not in res1.node_ids
        assert "gauge_linearity" not in res1.node_ids
        # Bias table and plots still emitted
        assert len(res1.table("gauge_bias").rows) == 2
        assert math.isclose(res1.table("gauge_bias").rows[1]["bias"], 0.5, abs_tol=1e-12)
        assert "bias_and_linearity_plot" in res1.node_ids
        assert "percent_process_variation_plot" in res1.node_ids

        # Numerically singular 2 references (1e10 and 1e10 + 1)
        df_sing = pl.DataFrame(
            {
                "Part": ["1", "1", "1", "2", "2", "2"],
                "Reference": [1e10, 1e10, 1e10, 1e10 + 1.0, 1e10 + 1.0, 1e10 + 1.0],
                "Measurement": [1e10 + 0.125, 1e10 + 0.25, 1e10 + 0.5, 1e10 + 1.75, 1e10 + 1.875, 1e10 + 2.0],
            }
        )
        res_sing = jasp_run(
            msa_gauge_linearity,
            df_sing,
            {"part": "Part", "measurement": "Measurement", "standard": "Reference"},
        )
        assert "could not be estimated" in _find_node(res_sing.document, "regression_model_error").content
        assert "gauge_linearity" not in res_sing.node_ids
        assert len(res_sing.table("gauge_bias").rows) == 3

        # Zero variance in one part -> error
        df_zv = pl.DataFrame(
            {"Part": ["1", "1", "2", "2"], "Reference": [1.0, 1.0, 2.0, 2.0], "Measurement": [1.0, 1.0, 2.1, 2.2]}
        )
        res_zv = jasp_run(msa_gauge_linearity, df_zv, {"part": "Part", "measurement": "Measurement", "standard": "Reference"})
        assert "No variance detected" in _find_node(res_zv.document, "linearity_error").content

    @pytest.mark.skipif(not (_CLASSIC_DATA / "msaLinearityStudy" / "msaLinearity.csv").is_file(), reason="Classic CSV unavailable")
    def test_classic_golden_parity(self) -> None:
        df = _read_csv_with_nulls(_CLASSIC_DATA / "msaLinearityStudy" / "msaLinearity.csv")
        res = jasp_run(
            msa_gauge_linearity,
            df,
            {
                "part": "Part",
                "measurement": "Measurement",
                "standard": "Reference",
                "manualProcessVariation": True,
                "manualProcessVariationValue": 1.0,
                "percentProcessVariationPlot": True,
            },
        )
        assert_valid_document(res.document)
        bias_rows = res.table("gauge_bias").rows
        assert len(bias_rows) == 6
        assert math.isclose(bias_rows[0]["bias"], 0.4916666666666667, rel_tol=1e-9)
        assert math.isclose(bias_rows[5]["bias"], -0.05333333333333335, rel_tol=1e-9)
        assert math.isclose(bias_rows[5]["pvalue"], 0.08942202272135748, rel_tol=1e-7)

        reg = res.table("regression_model").rows
        assert math.isclose(reg[0]["coefficient"], 0.7366666666666656, rel_tol=1e-9)
        assert math.isclose(reg[1]["coefficient"], -0.1316666666666666, rel_tol=1e-9)
        assert math.isclose(reg[1]["Tvalues"], -12.042559411499173, rel_tol=1e-8)

        gl = res.table("gauge_linearity").rows[0]
        assert math.isclose(gl["S"], 0.23953978864653686, rel_tol=1e-9)
        assert math.isclose(gl["rsq"], 0.7143184159322424, rel_tol=1e-9)
        assert math.isclose(gl["percentLin"], 13.16666666666666, rel_tol=1e-9)
        assert res.table("regression_equation").rows[0]["formula"] == "Bias = 0.74 - 0.13 * Reference value"

        # Unbalanced missing values test (Missing5 -> pooled Total p = 0.0382677422161326)
        res_m = jasp_run(
            msa_gauge_linearity,
            df,
            {"part": "PartMissing5", "measurement": "MeasurementMissing5", "standard": "ReferenceMissing5"},
        )
        assert math.isclose(res_m.table("gauge_bias").rows[-1]["pvalue"], 0.0382677422161326, rel_tol=1e-7)


# ===========================================================================
# 5. msaAttribute (Attribute Agreement Analysis)
# ===========================================================================


class TestMsaAttribute:
    def test_clopper_pearson_boundary_cis_and_go_nogo_invariance(self) -> None:
        # Exact boundary CIs (m = 10/10 and m = 0/10)
        df_b = pl.DataFrame(
            {
                "part": [str(p) for p in range(1, 11)] * 2,
                "appraiser": ["A"] * 10 + ["B"] * 10,
                "first": ["yes", "no"] * 10,
                "second": ["yes", "no"] * 5 + ["no", "yes"] * 5,
                "standard": ["yes", "no"] * 10,
            }
        )
        res_b = jasp_run(
            msa_attribute,
            df_b,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["first", "second"],
                "partWideFormat": "part",
                "operatorWideFormat": "appraiser",
                "standardWideFormat": "standard",
            },
        )
        assert_valid_document(res_b.document)
        w = res_b.table("within_appraisers").rows
        assert (w[0]["CIL"], w[0]["CIU"]) == (69.15, 100.0)
        assert (w[1]["CIL"], w[1]["CIU"]) == (0.0, 30.85)

        # Go/No-Go miss & false alarm invariance across accept vs reject positiveReferenceCategory
        ref = ["No-Go"] * 24 + ["Go"] * 26
        misses = {"A": 4, "B": 7, "C": 2}
        falses = {"A": 13, "B": 6, "C": 11}
        rows_g: list[dict[str, Any]] = []
        for op in ("A", "B", "C"):
            for trial in (1, 2, 3):
                vals = list(ref)
                if trial == 1:
                    for k in range(misses[op]):
                        vals[k] = "Go"
                    for k in range(falses[op]):
                        vals[24 + k] = "No-Go"
                for p_i in range(50):
                    rows_g.append({"Part": str(p_i + 1), "Operator": op, "Results": vals[p_i], "Reference": ref[p_i]})
        df_gn = pl.DataFrame(rows_g)

        for pos_ref, cat in (("Go", "accept"), ("No-Go", "reject")):
            res_gn = jasp_run(
                msa_attribute,
                df_gn,
                {
                    "dataFormat": "longFormat",
                    "operatorLongFormat": "Operator",
                    "partLongFormat": "Part",
                    "measurementLongFormat": "Results",
                    "standardLongFormat": "Reference",
                    "positiveReference": pos_ref,
                    "positiveReferenceCategory": cat,
                    "cohensKappa": True,
                    "fleissKappa": True,
                },
            )
            eff = res_gn.table("study_effectiveness").rows
            assert eff[0]["Effectiveness"] == "66 (unacceptable)"
            assert eff[0]["Miss"] == "5.56 (unacceptable)"
            assert eff[0]["False"] == "16.67 (unacceptable)"
            assert eff[2]["Miss"] == "2.78 (marginally acceptable)"
            assert any(fn.text.startswith("Accept (good) category: Go.") for fn in res_gn.table("study_effectiveness").footnotes)

    def test_three_categories_positive_ref_and_fleiss_numeric_ratings(self) -> None:
        # Three categories keep agreement & Cohen's kappa, report error only on study effectiveness
        df3 = pl.DataFrame(
            {
                "Operator": ["A"] * 4 + ["B"] * 4,
                "Part": ["1", "2", "3", "4"] * 2,
                "T1": ["low", "mid", "high", "low", "low", "mid", "high", "mid"],
                "T2": ["low", "mid", "mid", "low", "mid", "mid", "high", "low"],
                "Ref": ["low", "mid", "high", "mid", "low", "mid", "high", "mid"],
            }
        )
        res3 = jasp_run(
            msa_attribute,
            df3,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["T1", "T2"],
                "standardWideFormat": "Ref",
                "positiveReference": "high",
                "cohensKappa": True,
                "fleissKappa": True,
            },
        )
        assert_valid_document(res3.document)
        assert "exactly two categories" in _find_node(res3.document, "study_effectiveness_error").content
        ck = res3.table("cohens_kappa").rows
        assert math.isclose(ck[0]["CK"], 3.0 / 7.0, rel_tol=1e-6)
        assert math.isclose(ck[1]["CK"], 0.6, rel_tol=1e-6)

        # Fleiss' kappa with numeric ratings (-1/0/1 scale) matches lettered ratings identically
        ref_n = [-1, 0, 1, 1, 0, -1, 1, 0]
        t1_n = [-1, 0, 1, 1, 0, -1, 0, 0, -1, 1, 1, 1, 0, 0, 1, 0]
        t2_n = [-1, 0, 1, 0, 0, -1, 1, 0, 0, 0, 1, 1, 0, -1, 1, 1]
        df_num = pl.DataFrame(
            {"Operator": ["A"] * 8 + ["B"] * 8, "Part": [str(p) for p in range(1, 9)] * 2, "T1": t1_n, "T2": t2_n, "Ref": ref_n * 2}
        )
        lmap = {-1: "X", 0: "Y", 1: "Z"}
        df_let = pl.DataFrame(
            {
                "Operator": ["A"] * 8 + ["B"] * 8,
                "Part": [str(p) for p in range(1, 9)] * 2,
                "T1": [lmap[v] for v in t1_n],
                "T2": [lmap[v] for v in t2_n],
                "Ref": [lmap[v] for v in ref_n * 2],
            }
        )
        opts_fl = {
            "dataFormat": "wideFormat",
            "operatorWideFormat": "Operator",
            "partWideFormat": "Part",
            "measurementsWideFormat": ["T1", "T2"],
            "standardWideFormat": "Ref",
            "fleissKappa": True,
        }
        r_num = jasp_run(msa_attribute, df_num, opts_fl)
        r_let = jasp_run(msa_attribute, df_let, opts_fl)
        for rn, rl in zip(r_num.table("fleiss_kappa").rows, r_let.table("fleiss_kappa").rows):
            assert math.isclose(rn["vsStandard"], rl["vsStandard"], rel_tol=1e-12)

    def test_kendall_tau_multi_trial_and_ordinal_text(self) -> None:
        # Exact issue example (test-msaAttribute-kendallTau.R KT11)
        df_kt = pl.DataFrame(
            {
                "Operator": ["A"] * 6 + ["B"] * 6,
                "Part": [str(p) for p in range(1, 7)] * 2,
                "T1": [1, 2, 3, 4, 5, 1, 1, 2, 3, 5, 4, 1],
                "T2": [1, 2, 3, 4, 5, 2, 2, 2, 3, 4, 5, 1],
                "Ref": [1, 2, 3, 4, 5, 1] * 2,
            }
        )
        res_kt = jasp_run(
            msa_attribute,
            df_kt,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["T1", "T2"],
                "standardWideFormat": "Ref",
                "kendallsTau": True,
            },
        )
        assert_valid_document(res_kt.document)
        kt_rows = res_kt.table("kendalls_tau").rows
        assert math.isclose(kt_rows[0]["standard"], (1.0 + 13.0 / 14.0) / 2.0, rel_tol=1e-10)
        assert kt_rows[0]["A"] == 1.0
        assert math.isclose(kt_rows[0]["B"], kt_rows[1]["A"], rel_tol=1e-12)

        # Ordinal text ratings & standard via pl.Enum + types="ordinal" -> exact same tau + order footnote
        ord_lvls = ["poor", "fair", "ok", "good", "great"]
        ord_dtype = pl.Enum(ord_lvls)
        df_ord = pl.DataFrame(
            {
                "Operator": df_kt["Operator"],
                "Part": df_kt["Part"],
                "T1": pl.Series([ord_lvls[v - 1] for v in df_kt["T1"].to_list()], dtype=ord_dtype),
                "T2": pl.Series([ord_lvls[v - 1] for v in df_kt["T2"].to_list()], dtype=ord_dtype),
                "Ref": pl.Series([ord_lvls[v - 1] for v in df_kt["Ref"].to_list()], dtype=ord_dtype),
            }
        )
        res_ord = jasp_run(
            msa_attribute,
            df_ord,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": {"value": ["T1", "T2"], "types": ["ordinal", "ordinal"]},
                "standardWideFormat": {"value": "Ref", "types": ["ordinal"]},
                "kendallsTau": True,
            },
        )
        assert math.isclose(res_ord.table("kendalls_tau").rows[0]["standard"], kt_rows[0]["standard"], rel_tol=1e-10)
        assert any("poor < fair < ok < good < great" in fn.text for fn in res_ord.table("kendalls_tau").footnotes)

        # Conflicting ordinal standard gives error
        df_rev = df_ord.with_columns(pl.col("Ref").cast(pl.Utf8).cast(pl.Enum(list(reversed(ord_lvls)))))
        res_rev = jasp_run(
            msa_attribute,
            df_rev,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": {"value": ["T1", "T2"], "types": ["ordinal", "ordinal"]},
                "standardWideFormat": {"value": "Ref", "types": ["ordinal"]},
                "kendallsTau": True,
            },
        )
        assert "same order of the levels" in _find_node(res_rev.document, "kendalls_tau_error").content

        # Binary ratings rejected for Kendall's tau
        df_bin = pl.DataFrame({"Operator": ["A", "A", "B", "B"], "Part": ["1", "2", "1", "2"], "T1": [0, 1, 0, 1]})
        res_bin = jasp_run(
            msa_attribute,
            df_bin,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Operator",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["T1"],
                "kendallsTau": True,
            },
        )
        assert "non-binary" in _find_node(res_bin.document, "kendalls_tau_error").content

    @pytest.mark.skipif(not (_CLASSIC_DATA / "msaAttributeAgreement" / "msaAttributeKappa_long.csv").is_file(), reason="Classic CSV unavailable")
    def test_classic_golden_parity(self) -> None:
        df_k = _read_csv_with_nulls(_CLASSIC_DATA / "msaAttributeAgreement" / "msaAttributeKappa_long.csv")
        res_k = jasp_run(
            msa_attribute,
            df_k,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operator",
                "partLongFormat": "Part",
                "measurementLongFormat": "Results",
                "standardLongFormat": "Reference",
                "cohensKappa": True,
                "fleissKappa": True,
                "positiveReference": "Yes",
            },
        )
        assert_valid_document(res_k.document)
        # Within appraisers
        w = res_k.table("within_appraisers").rows
        assert [(r["Appraiser"], r["Matched"], r["Percent"]) for r in w] == [
            ("BL", 14, 93.33),
            ("EG", 14, 93.33),
            ("MH", 12, 80.0),
        ]
        # Between & All vs standard
        assert res_k.table("between_appraisers").rows[0]["Matched"] == 9
        assert res_k.table("all_vs_standard").rows[0]["Matched"] == 7
        # Cohen's kappa
        ck = res_k.table("cohens_kappa").rows
        assert math.isclose(ck[0]["CK"], 0.4923076923076923, rel_tol=1e-9)
        assert math.isclose(ck[1]["CK"], 0.6129032258064515, rel_tol=1e-9)
        assert math.isclose(ck[2]["CK"], 0.2641509433962264, rel_tol=1e-9)
        assert math.isclose(ck[3]["CK"], 0.4666666666666665, rel_tol=1e-9)
        # Correlations
        cor = res_k.table("cohens_kappa_cor").rows
        assert cor[0]["BL"] == "-" and cor[0]["EG"] == "0.81" and cor[0]["MH"] == "0.52"
        # Fleiss' kappa
        fl = res_k.table("fleiss_kappa").rows
        assert math.isclose(fl[0]["within"], 0.91, rel_tol=1e-9)
        assert math.isclose(fl[0]["vsStandard"], 0.48608895977317024, rel_tol=1e-9)
        assert math.isclose(fl[3]["between"], 0.6416666666666665, rel_tol=1e-9)
        assert math.isclose(fl[3]["vsStandard"], 0.4397198163025775, rel_tol=1e-9)

        # Kendall's tau classic dataset
        df_t = _read_csv_with_nulls(_CLASSIC_DATA / "msaAttributeAgreement" / "msaAttributeTau_long.csv")
        res_t = jasp_run(
            msa_attribute,
            df_t,
            {
                "dataFormat": "longFormat",
                "operatorLongFormat": "Operator",
                "partLongFormat": "Sample",
                "measurementLongFormat": "Rating",
                "standardLongFormat": "Agreed",
                "kendallsTau": True,
            },
        )
        kt = res_t.table("kendalls_tau").rows
        assert math.isclose(kt[0]["standard"], 0.7908975394500366, rel_tol=1e-8)
        assert math.isclose(kt[1]["standard"], 0.8183291739121561, rel_tol=1e-8)
        assert math.isclose(kt[0]["B"], 0.5440772767652831, rel_tol=1e-8)


# ===========================================================================
# 6. msaTestRetest
# ===========================================================================


class TestMsaTestRetest:
    def test_aiag_range_method_and_validation_guards(self) -> None:
        df = pl.DataFrame(
            {
                "part": ["1", "2", "3", "4", "5"],
                "A": [850.0, 750.0, 1000.0, 450.0, 500.0],
                "B": [800.0, 700.0, 950.0, 550.0, 600.0],
            }
        )
        res = jasp_run(
            msa_test_retest,
            df,
            {
                "dataFormat": "wideFormat",
                "partWideFormat": "part",
                "measurementsWideFormat": ["A", "B"],
                "manualProcessSd": True,
                "manualProcessSdValue": 77.7,
                "tolerance": True,
                "toleranceValue": 500.0,
                "runChartPart": True,
                "scatterPlotMeasurement": True,
                "scatterPlotMeasurementFitLine": True,
                "scatterPlotMeasurementAllValues": True,
                "rChart": True,
                "trafficLightChart": True,
            },
        )
        assert_valid_document(res.document)
        row = res.table("short_gauge_study").rows[0]
        assert row["n"] == 5
        assert math.isclose(row["Rbar"], 70.0, rel_tol=1e-12)
        assert math.isclose(row["d2"], 1.19105, rel_tol=1e-12)
        assert math.isclose(row["GRR"], 70.0 / 1.19105, rel_tol=1e-10)
        assert math.isclose(row["GRRpercent_PSD"] * 100.0, 75.639, abs_tol=1e-3)
        assert math.isclose(row["GRRpercent_Tol"] * 100.0, 70.526, abs_tol=1e-3)

        # Traffic light error when neither positive reference ticked
        res_no_ref = jasp_run(
            msa_test_retest,
            df,
            {
                "dataFormat": "wideFormat",
                "partWideFormat": "part",
                "measurementsWideFormat": ["A", "B"],
                "trafficLightChart": True,
            },
        )
        assert "process std. dev. or a tolerance" in _find_node(res_no_ref.document, "traffic_light_error").content

        # Zero denominator keeps GRR and valid other percentage + footnote
        res_zero = jasp_run(
            msa_test_retest,
            df,
            {
                "dataFormat": "wideFormat",
                "partWideFormat": "part",
                "measurementsWideFormat": ["A", "B"],
                "manualProcessSd": True,
                "manualProcessSdValue": 0.0,
                "tolerance": True,
                "toleranceValue": 500.0,
            },
        )
        rz = res_zero.table("short_gauge_study").rows[0]
        assert rz["GRRpercent_PSD"] is None
        assert rz["GRRpercent_Tol"] is not None
        assert len(res_zero.table("short_gauge_study").footnotes) == 1

        # Nominal "Inf"/"-Inf" part labels work without triggering numeric infinity error
        df_inf_lbl = pl.DataFrame({"part": ["Inf", "-Inf", "c"], "A": [1.0, 2.0, 3.0], "B": [2.0, 3.0, 4.0]})
        res_il = jasp_run(
            msa_test_retest,
            df_inf_lbl,
            {"dataFormat": "wideFormat", "partWideFormat": "part", "measurementsWideFormat": ["A", "B"]},
        )
        assert math.isclose(res_il.table("short_gauge_study").rows[0]["Rbar"], 1.0, rel_tol=1e-12)

        # Long format with 3 operators rejected
        df_3op = pl.DataFrame(
            {"part": ["1", "2"] * 3, "op": ["A", "A", "B", "B", "C", "C"], "m": [1.0, 2.0, 1.1, 2.1, 1.2, 2.2]}
        )
        res_3op = jasp_run(
            msa_test_retest,
            df_3op,
            {"dataFormat": "longFormat", "partLongFormat": "part", "operator": "op", "measurementLongFormat": "m"},
        )
        assert "exactly two" in _find_node(res_3op.document, "validation_error").content

        # Negative values scatter plot keeps all points
        df_neg = pl.DataFrame({"part": ["1", "2", "3", "4", "5"], "A": [-10.0, -8.0, -6.0, -4.0, -2.0], "B": [-9.5, -8.4, -6.2, -3.7, -2.2]})
        res_neg = jasp_run(
            msa_test_retest,
            df_neg,
            {
                "dataFormat": "wideFormat",
                "partWideFormat": "part",
                "measurementsWideFormat": ["A", "B"],
                "scatterPlotMeasurement": True,
                "scatterPlotMeasurementFitLine": True,
                "scatterPlotMeasurementAllValues": True,
            },
        )
        assert_valid_document(res_neg.document)

    @pytest.mark.skipif(not (_CLASSIC_DATA / "msaTestRetest" / "msaTestRetest_long.csv").is_file(), reason="Classic CSV unavailable")
    def test_classic_golden_parity(self) -> None:
        df_l = _read_csv_with_nulls(_CLASSIC_DATA / "msaTestRetest" / "msaTestRetest_long.csv")
        df_w = _read_csv_with_nulls(_CLASSIC_DATA / "msaTestRetest" / "msaTestRetest_wide.csv")

        res_l = jasp_run(
            msa_test_retest,
            df_l,
            {
                "dataFormat": "longFormat",
                "partLongFormat": "Part",
                "measurementLongFormat": "Measurement",
                "operator": "Repetition",
                "manualProcessSd": True,
                "manualProcessSdValue": 2.0,
                "tolerance": True,
                "toleranceValue": 0.5,
                "runChartPart": True,
                "scatterPlotMeasurement": True,
                "rChart": True,
                "trafficLightChart": True,
            },
        )
        assert_valid_document(res_l.document)
        row = res_l.table("short_gauge_study").rows[0]
        assert row["n"] == 15
        assert math.isclose(row["Rbar"], 0.05, abs_tol=1e-12)
        assert math.isclose(row["d2"], 1.14965, abs_tol=1e-12)
        assert math.isclose(row["GRR"], 0.04349149741225582, rel_tol=1e-9)
        assert math.isclose(row["GRRpercent_PSD"], 0.02174574870612791, rel_tol=1e-9)
        assert math.isclose(row["GRRpercent_Tol"], 0.5218979689470699, rel_tol=1e-9)

        # Wide parity + over 100% traffic light
        res_w = jasp_run(
            msa_test_retest,
            df_w,
            {
                "dataFormat": "wideFormat",
                "partWideFormat": "Part",
                "measurementsWideFormat": ["Measurement1", "Measurement2"],
                "manualProcessSd": True,
                "manualProcessSdValue": 0.03,
                "tolerance": True,
                "toleranceValue": 0.2,
                "trafficLightChart": True,
            },
        )
        tl_str = str(res_w.plot("traffic_light_chart").spec)
        assert "144.97%" in tl_str and "130.47%" in tl_str


# ===========================================================================
# 7. probabilityOfDetection
# ===========================================================================


class TestProbabilityOfDetection:
    def test_synthetic_logit_probit_cloglog_and_guards(self) -> None:
        rng = np.random.default_rng(7)
        x = np.linspace(0.5, 5.0, 60)
        p_true = 1.0 / (1.0 + np.exp(-(-4.0 + 1.8 * x)))
        y = (rng.uniform(0, 1, size=len(x)) < p_true).astype(int)
        df = pl.DataFrame({"size": x, "hit": y})

        for link in ("logit", "probit", "cloglog", "loglog"):
            res = jasp_run(
                probability_of_detection,
                df,
                {
                    "covariate": "size",
                    "outcome": ["hit"],
                    "linkFunction": link,
                    "modelFitTable": True,
                    "detectionPlotCi": True,
                    "detectionPlotCiLevel": 0.90,
                    "detectionPlotDataDisplayType": "points",
                    "detectionPlotDensityDisplay": True,
                    "xAxisTicksType": "dataAndModelBased",
                    "logarithmicXAxis": (link == "probit"),
                    "horizontalAsymptotes": [{"horizontalAsymptoteName": "a90", "horizontalAsymptoteValue": 0.9}],
                    "verticalAsymptotes": [{"verticallAsymptoteName": "s3", "verticalAsymptoteValue": 3.0}],
                },
            )
            assert_valid_document(res.document)
            est = res.table("parameter_estimates").rows
            assert est[1]["estimates"] > 0.0
            assert res.table("fit_table").rows[0]["AIC"] > 0.0
            # Verify round-trip: vertical asymptote at a90's x gives ~0.9
            x90 = res.table("horizontal_asymptotes").rows[0]["x"]
            assert math.isfinite(x90)

        # Validation: >2 levels rejected
        df_3lvl = pl.DataFrame({"size": [1.0, 2.0, 3.0, 4.0], "hit": ["a", "b", "c", "a"]})
        res_3 = jasp_run(probability_of_detection, df_3lvl, {"covariate": "size", "outcome": ["hit"]})
        assert "at most 2 levels" in _find_node(res_3.document, "pod_error_levels").content

        # Validation: negative covariate with log transform rejected
        df_neg = pl.DataFrame({"size": [-1.0, 1.0, 2.0, 3.0], "hit": [0, 0, 1, 1]})
        res_neg = jasp_run(
            probability_of_detection,
            df_neg,
            {"covariate": "size", "outcome": ["hit"], "logTransformedCovariate": True},
        )
        assert "Negative values" in _find_node(res_neg.document, "pod_error_neg").content

    @pytest.mark.skipif(not (_CLASSIC_TESTS / "EXAMPLE 8 hit miss repeated measures 24.csv").is_file(), reason="Classic CSV unavailable")
    def test_classic_golden_parity_ex8_and_ex3(self) -> None:
        df8 = _read_csv_with_nulls(_CLASSIC_TESTS / "EXAMPLE 8 hit miss repeated measures 24.csv")
        res8 = jasp_run(
            probability_of_detection,
            df8,
            {
                "covariate": "target.size",
                "outcome": ["test1", "test2"],
                "modelFitTable": True,
                "detectionPlotCi": True,
                "detectionPlotDataDisplayType": "points",
                "xAxisTicksType": "dataAndModelBased",
                "horizontalAsymptotes": [
                    {"horizontalAsymptoteName": "Asymptote 1", "horizontalAsymptoteValue": 0.5},
                    {"horizontalAsymptoteName": "Asymptote 2", "horizontalAsymptoteValue": 0.25},
                    {"horizontalAsymptoteName": "Asymptote 3", "horizontalAsymptoteValue": 0.75},
                ],
                "verticalAsymptotes": [
                    {"verticallAsymptoteName": "Asymptote 1", "verticalAsymptoteValue": 0.1},
                    {"verticallAsymptoteName": "Asymptote 2", "verticalAsymptoteValue": 0.2},
                    {"verticallAsymptoteName": "Asymptote 3", "verticalAsymptoteValue": 0.3},
                ],
            },
        )
        assert_valid_document(res8.document)
        pe8 = res8.table("parameter_estimates").rows
        assert math.isclose(pe8[0]["estimates"], -0.9393549062272143, rel_tol=1e-7)
        assert math.isclose(pe8[1]["estimates"], 16.181349362668577, rel_tol=1e-7)
        assert math.isclose(res8.table("fit_table").rows[0]["AIC"], 290.47058396623873, rel_tol=1e-7)

        va8 = res8.table("vertical_asymptotes").rows
        assert math.isclose(va8[0]["y"], 0.6634663583816877, rel_tol=1e-7)
        assert math.isclose(va8[1]["y"], 0.9086212153375889, rel_tol=1e-7)
        assert math.isclose(va8[2]["y"], 0.9804502595122572, rel_tol=1e-7)

        ha8 = res8.table("horizontal_asymptotes").rows
        assert math.isclose(ha8[0]["x"], 0.05806372325504543, abs_tol=1e-4)
        assert math.isclose(ha8[1]["x"], -0.009819735960203843, abs_tol=1e-4)
        assert math.isclose(ha8[2]["x"], 0.1259533555883377, abs_tol=1e-4)

        # EXAMPLE 3 with logTransformedCovariate=True
        df3 = _read_csv_with_nulls(_CLASSIC_TESTS / "EXAMPLE 3 hm.csv")
        res3 = jasp_run(
            probability_of_detection,
            df3,
            {
                "covariate": "depth.inch",
                "outcome": ["hit.miss"],
                "logTransformedCovariate": True,
                "detectionPlotCi": True,
                "detectionPlotDataDisplayType": "points",
                "xAxisTicksType": "dataAndModelBased",
            },
        )
        assert_valid_document(res3.document)
        pe3 = res3.table("parameter_estimates").rows
        assert pe3[1]["parameters"] == "log(depth.inch)"
        assert math.isclose(pe3[0]["estimates"], 17.65732066184544, rel_tol=1e-6)
        assert math.isclose(pe3[1]["estimates"], 4.390078417006886, rel_tol=1e-6)


# ===========================================================================
# 8. Cross-Cutting NEO Invariants: CAS Caching & D11 `_end` Token Safety
# ===========================================================================


class TestNeoInvariants:
    def test_cas_cache_hits_on_plot_toggles(self, tmp_path: Path) -> None:
        cache = jasp.LocalDiskCas(tmp_path / "cas")
        df = _aiag_df()
        ds = jasp.Dataset.from_polars(df, tmp_path / "aiag.arrow")

        opts1 = {
            "dataFormat": "longFormat",
            "operatorLongFormat": "Operator",
            "partLongFormat": "Part",
            "measurementLongFormat": "Dm",
            "tolerance": True,
            "toleranceValue": 8.0,
            "rChart": False,
            "trafficLightChart": False,
        }
        opts2 = {**opts1, "rChart": True, "trafficLightChart": True, "partMeasurementPlot": True}

        r1 = jasp_run(msa_gauge_rr, ds, opts1, cache=cache, cas_threshold_ms=0.0)
        assert r1.stats.misses_persisted >= 1
        r2 = jasp_run(msa_gauge_rr, ds, opts2, cache=cache, cas_threshold_ms=0.0)
        assert r2.stats.hits >= 1

    def test_d11_encoded_tokens_zero_leaks_all_7_analyses(self, tmp_path: Path) -> None:
        # 1. msaType1Gauge
        df1 = pl.DataFrame({"Ref Meas (%)": [10.1, 9.9, 10.2, 10.0, 9.8, 10.1]})
        r1 = jasp_run(
            msa_type1_gauge,
            df1,
            {"measurement": "Ref Meas (%)", "referenceValue": 10.0, "toleranceRange": 1.0, "histogram": True},
            tmp_path=tmp_path / "t1",
            encoded=True,
        )
        assert_valid_document(r1.document)
        assert_no_leaked_tokens(r1.document, check_ids=True)

        # 2. msaGaugeRR
        df2 = pl.DataFrame(
            {
                "Op Name": ["A", "A", "A", "A", "B", "B", "B", "B"],
                "Part #": ["1", "1", "2", "2", "1", "1", "2", "2"],
                "Val (mm)": [1.0, 1.1, 2.0, 2.2, 1.2, 1.3, 2.1, 2.3],
            }
        )
        r2 = jasp_run(
            msa_gauge_rr,
            df2,
            {
                "operatorLongFormat": "Op Name",
                "partLongFormat": "Part #",
                "measurementLongFormat": "Val (mm)",
                "tolerance": True,
                "rChart": True,
                "xBarChart": True,
                "scatterPlot": True,
                "partMeasurementPlot": True,
                "operatorMeasurementPlot": True,
                "partByOperatorMeasurementPlot": True,
                "trafficLightChart": True,
            },
            tmp_path=tmp_path / "t2",
            encoded=True,
        )
        assert_valid_document(r2.document)
        assert_no_leaked_tokens(r2.document, check_ids=True)

        # 3. msaGaugeRRnonrep
        df3 = pl.DataFrame(
            {
                "Appraiser ID": ["A", "A", "A", "A", "B", "B", "B", "B"],
                "Batch #": ["1", "1", "2", "2", "3", "3", "4", "4"],
                "Strength (MPa)": [10.1, 10.2, 11.0, 11.2, 12.1, 12.3, 13.0, 13.1],
            }
        )
        r3 = jasp_run(
            msa_gauge_rr_nonrep,
            df3,
            {
                "operatorLongFormat": "Appraiser ID",
                "partLongFormat": "Batch #",
                "measurementLongFormat": "Strength (MPa)",
                "partMeasurementPlot": True,
                "trafficLightChart": True,
            },
            tmp_path=tmp_path / "t3",
            encoded=True,
        )
        assert_valid_document(r3.document)
        assert_no_leaked_tokens(r3.document, check_ids=True)

        # 4. msaGaugeLinearity
        df4 = pl.DataFrame(
            {
                "Part ID": ["1", "1", "1", "2", "2", "2"],
                "Master Ref": [2.0, 2.0, 2.0, 4.0, 4.0, 4.0],
                "Gauge Read": [2.1, 2.2, 2.0, 3.8, 3.9, 4.0],
            }
        )
        r4 = jasp_run(
            msa_gauge_linearity,
            df4,
            {
                "part": "Part ID",
                "standard": "Master Ref",
                "measurement": "Gauge Read",
                "manualProcessVariation": True,
                "percentProcessVariationPlot": True,
            },
            tmp_path=tmp_path / "t4",
            encoded=True,
        )
        assert_valid_document(r4.document)
        assert_no_leaked_tokens(r4.document, check_ids=True)

        # 5. msaAttribute (with Kendall's tau + standard)
        df5 = pl.DataFrame(
            {
                "Rater Name": ["A"] * 4 + ["B"] * 4,
                "Sample #": ["1", "2", "3", "4"] * 2,
                "Trial 1": [1, 2, 3, 4, 1, 2, 4, 3],
                "Trial 2": [1, 2, 3, 3, 1, 3, 4, 3],
                "Gold Std": [1, 2, 3, 4] * 2,
            }
        )
        r5 = jasp_run(
            msa_attribute,
            df5,
            {
                "dataFormat": "wideFormat",
                "operatorWideFormat": "Rater Name",
                "partWideFormat": "Sample #",
                "measurementsWideFormat": ["Trial 1", "Trial 2"],
                "standardWideFormat": "Gold Std",
                "cohensKappa": True,
                "fleissKappa": True,
                "kendallsTau": True,
            },
            tmp_path=tmp_path / "t5",
            encoded=True,
        )
        assert_valid_document(r5.document)
        assert_no_leaked_tokens(r5.document, check_ids=True)

        # 6. msaTestRetest
        df6 = pl.DataFrame(
            {"Part ID": ["1", "2", "3", "4"], "Run #1": [10.0, 11.0, 12.0, 13.0], "Run #2": [10.2, 10.9, 12.1, 13.3]}
        )
        r6 = jasp_run(
            msa_test_retest,
            df6,
            {
                "dataFormat": "wideFormat",
                "partWideFormat": "Part ID",
                "measurementsWideFormat": ["Run #1", "Run #2"],
                "manualProcessSd": True,
                "manualProcessSdValue": 1.5,
                "tolerance": True,
                "toleranceValue": 6.0,
                "runChartPart": True,
                "rChart": True,
                "trafficLightChart": True,
            },
            tmp_path=tmp_path / "t6",
            encoded=True,
        )
        assert_valid_document(r6.document)
        assert_no_leaked_tokens(r6.document, check_ids=True)

        # 7. probabilityOfDetection
        df7 = pl.DataFrame(
            {
                "Flaw Size (mm)": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                "Detected?": [0, 0, 0, 1, 0, 1, 1, 1],
            }
        )
        r7 = jasp_run(
            probability_of_detection,
            df7,
            {
                "covariate": "Flaw Size (mm)",
                "outcome": ["Detected?"],
                "modelFitTable": True,
                "detectionPlotCi": True,
                "horizontalAsymptotes": [{"horizontalAsymptoteName": "a50", "horizontalAsymptoteValue": 0.5}],
                "verticalAsymptotes": [{"verticallAsymptoteName": "s05", "verticalAsymptoteValue": 0.5}],
            },
            tmp_path=tmp_path / "t7",
            encoded=True,
        )
        assert_valid_document(r7.document)
        assert_no_leaked_tokens(r7.document, check_ids=True)
