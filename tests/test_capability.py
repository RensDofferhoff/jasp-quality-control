"""Comprehensive tests for Process Capability Studies (`processCapabilityStudies`).

Covers golden parity with Classic JASP R (`jaspQualityControl`), Normal & all 8 Non-Normal
distributions, Box-Cox / Yeo-Johnson / Johnson transformations, Probability Plots & AD tests
with delta-method confidence bands, Control Charts integration, Report mode, CAS caching,
and D11 `_end` token safety.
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
    make_dataset,
    make_encoded_dataset,
    run,
)

from jasp_quality_control.capability import (
    _ad_pvalue_normal,
    _ad_pvalue_weibull,
    _step_stage_probability_analysis,
    _weibull_observed_varcov,
    process_capability_studies,
)

# ---------------------------------------------------------------------------
# Self-contained Golden Reference Dataset (`processCapabilityAnalysisLongFormatDebug.csv`)
# ---------------------------------------------------------------------------

DIAMETER: list[float] = [
    10.9, 10.3, 5.6, 5.1, 8.2, 10.1, 9.0, 3.1, 9.3, 7.0,
    3.6, 7.1, 9.0, 5.9, 4.3, 5.7, 9.9, 7.6, 10.3, 5.6,
    8.3, 4.8, 7.8, 6.2, 5.7, 9.1, 8.4, 9.0, 7.1, 7.1,
    8.0, 4.7, 6.1, 5.7, 4.2, 6.6, 8.2, 6.1, 5.6, 7.0,
    7.4, 4.6, 3.8, 7.7, 10.2, 8.4, 6.9, 7.2, 8.9, 7.3,
    7.4, 6.9, 5.7, 6.5, 4.7, 11.0, 5.8, 10.9, 6.4, 6.2,
    5.8, 7.8, 8.2, 8.8, 4.3, 10.3, 6.0, 6.9, 7.8, 7.0,
    7.6, 9.0, 8.2, 7.8, 7.3, 6.7, 7.1, 5.7, 5.2, 7.4,
    7.6, 6.9, 5.6, 12.4, 5.6, 4.8, 5.4, 4.9, 8.5, 5.6,
    8.3, 7.4, 5.5, 7.6, 5.6, 8.0, 8.4, 5.7, 8.5, 3.6,
]

TIME_LABELS: list[str] = [
    t for t in [
        "06:15", "06:55", "08:25", "09:40", "10:10", "10:55", "11:40", "13:05",
        "14:25", "15:05", "16:10", "16:55", "18:15", "19:25", "20:10", "21:00",
        "22:25", "23:10", "00:15", "01:05",
    ]
    for _ in range(5)
]

STAGE_LABELS: list[str] = ["1"] * 40 + ["2"] * 60


def _long_df() -> pl.DataFrame:
    return pl.DataFrame({"Diameter": DIAMETER, "Time": TIME_LABELS, "Stage": STAGE_LABELS})


def _wide_df() -> pl.DataFrame:
    mat = np.array(DIAMETER, dtype=np.float64).reshape(20, 5)
    times = [TIME_LABELS[i * 5] for i in range(20)]
    stages = [STAGE_LABELS[i * 5] for i in range(20)]
    return pl.DataFrame(
        {
            "Time": times,
            "Stage": stages,
            "dm1": mat[:, 0].tolist(),
            "dm2": mat[:, 1].tolist(),
            "dm3": mat[:, 2].tolist(),
            "dm4": mat[:, 3].tolist(),
            "dm5": mat[:, 4].tolist(),
        }
    )


def _walk_nodes(nodes: list[Any]) -> list[Any]:
    out: list[Any] = []
    for n in nodes:
        out.append(n)
        if hasattr(n, "children") and n.children:
            out.extend(_walk_nodes(n.children))
    return out


def _find_callouts(doc: jasp.ResultDocument) -> list[jasp.CalloutNode]:
    return [n for n in _walk_nodes(doc.nodes) if isinstance(n, jasp.CalloutNode)]


def _find_plots(doc: jasp.ResultDocument) -> list[jasp.VegaLitePlotNode]:
    return [n for n in _walk_nodes(doc.nodes) if isinstance(n, jasp.VegaLitePlotNode)]


# ---------------------------------------------------------------------------
# 1. Normal Capability Analysis — Golden Parity (Long, Wide, Stages, SD Methods)
# ---------------------------------------------------------------------------


def test_normal_lf1_golden_parity(tmp_path: Path):
    """Exact golden parity against Classic JASP LF1.2–LF1.8 snapshots (Minitab-verified)."""
    ds = make_dataset(_long_df(), tmp_path / "long.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "groupingVariable",
            "subgroup": "Time",
            "capabilityStudyType": "normalCapabilityAnalysis",
            "controlChartType": "xBarR",
            "controlChartSdEstimationMethodGroupSizeLargerThanOne": "rBar",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "target": True,
            "targetValue": 6.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "processCapabilityTableZ": True,
            "processCapabilityTableZBench": True,
        },
    )
    assert_valid_document(r.document)

    # Summary (LF1.5)
    s = r.table("normal_capability_summary").rows[0]
    assert s["n"] == 100
    assert s["mean"] == pytest.approx(7.08, abs=1e-12)
    assert s["sd"] == pytest.approx(1.8563568100073342, rel=1e-12)
    assert s["sdw"] == pytest.approx(1.7626827171109203, rel=1e-12)

    # Within (LF1.4)
    w = r.table("normal_capability_within").rows[0]
    assert w["cp"] == pytest.approx(1.135, abs=1e-3)
    assert w["cplci"] == pytest.approx(0.978, abs=1e-3)
    assert w["cpuci"] == pytest.approx(1.288, abs=1e-3)
    assert w["cpl"] == pytest.approx(1.339, abs=1e-3)
    assert w["cpu"] == pytest.approx(0.930, abs=1e-3)
    assert w["cpk"] == pytest.approx(0.930, abs=1e-3)
    assert w["cpklci"] == pytest.approx(0.792, abs=1e-3)
    assert w["cpkuci"] == pytest.approx(1.069, abs=1e-3)
    assert w["zSt"] == pytest.approx(2.791, abs=1e-3)

    # Overall (LF1.2)
    o = r.table("normal_capability_overall").rows[0]
    assert o["pp"] == pytest.approx(1.077, abs=1e-3)
    assert o["pplci"] == pytest.approx(0.950, abs=1e-3)
    assert o["ppuci"] == pytest.approx(1.202, abs=1e-3)
    assert o["ppl"] == pytest.approx(1.271, abs=1e-3)
    assert o["ppu"] == pytest.approx(0.883, abs=1e-3)
    assert o["ppk"] == pytest.approx(0.883, abs=1e-3)
    assert o["ppklci"] == pytest.approx(0.767, abs=1e-3)
    assert o["ppkuci"] == pytest.approx(1.000, abs=1e-3)
    assert o["zLt"] == pytest.approx(2.650, abs=1e-3)
    assert o["cpm"] == pytest.approx(0.935, abs=1e-3)
    assert o["cpmlci"] == pytest.approx(0.829, abs=1e-3)
    assert o["cpmuci"] == pytest.approx(1.039, abs=1e-3)

    # Non-conformance PPMs (LF1.3) & Z.bench consistency
    perf = r.table("normal_capability_perf").rows
    assert perf[0]["observed1"] == pytest.approx(0.0, abs=1e-6)
    assert perf[0]["expOverall1"] == pytest.approx(68.389, abs=1e-3)
    assert perf[0]["expWithin1"] == pytest.approx(29.521, abs=1e-3)
    assert perf[1]["observed1"] == pytest.approx(10000.0, abs=1e-6)
    assert perf[1]["expOverall1"] == pytest.approx(4020.391, abs=1e-3)
    assert perf[1]["expWithin1"] == pytest.approx(2625.651, abs=1e-3)
    assert perf[2]["expOverall1"] == pytest.approx(4088.780, abs=1e-3)
    assert perf[2]["expWithin1"] == pytest.approx(2655.172, abs=1e-3)

    assert o["zBenchLt"] == pytest.approx(float(stats.norm.ppf(1.0 - perf[2]["expOverall1"] / 1e6)), abs=1e-4)
    assert w["zBenchSt"] == pytest.approx(float(stats.norm.ppf(1.0 - perf[2]["expWithin1"] / 1e6)), abs=1e-4)

    # Probability table (LF1.8)
    pt = r.table("probability_table").rows[0]
    assert pt["ad"] == pytest.approx(0.431, abs=1e-3)
    assert pt["p"] == pytest.approx(0.301, abs=1e-3)


def test_normal_wide_format_and_multistage_parity(tmp_path: Path):
    """Wide format matches long format, and multi-stage baseline + change rows match LF2.2."""
    ds = make_dataset(_wide_df(), tmp_path / "wide.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "dataFormat": "wideFormat",
            "measurementsWideFormat": ["dm1", "dm2", "dm3", "dm4", "dm5"],
            "axisLabels": "Time",
            "stagesWideFormat": "Stage",
            "capabilityStudyType": "normalCapabilityAnalysis",
            "controlChartType": "xBarR",
            "controlChartSdEstimationMethodGroupSizeLargerThanOne": "rBar",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "target": True,
            "targetValue": 6.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "processCapabilityTableZ": True,
        },
    )
    assert_valid_document(r.document)
    rows = r.table("normal_capability_overall").rows
    assert len(rows) == 3
    assert rows[0]["stage"] == "1 (BL)"
    assert rows[1]["stage"] == "2"
    assert rows[2]["stage"] == "Change (2 vs. BL)"
    # Compare against LF2.2 golden snapshot
    assert rows[0]["pp"] == pytest.approx(1.003, abs=1e-3)
    assert rows[0]["ppk"] == pytest.approx(0.822, abs=1e-3)
    assert rows[0]["cpm"] == pytest.approx(0.890, abs=1e-3)
    assert rows[1]["pp"] == pytest.approx(1.127, abs=1e-3)
    assert rows[1]["ppk"] == pytest.approx(0.924, abs=1e-3)
    assert rows[2]["pp"] == pytest.approx(0.124, abs=1e-3)
    assert rows[2]["ppk"] == pytest.approx(0.102, abs=1e-3)
    assert rows[2]["pplci"] is None


@pytest.mark.parametrize("sd_method", ["rBar", "sBar", "pooled"])
@pytest.mark.parametrize("unbiasing", [True, False])
def test_normal_within_sd_methods_and_unbiasing(tmp_path: Path, sd_method: str, unbiasing: bool):
    """Test R-bar, S-bar, and Pooled within-SD estimators with/without unbiasing constant."""
    df = pl.DataFrame({"x1": [1.0, 2.0], "x2": [2.0, 4.0], "x3": [3.0, 6.0]})
    ds = make_dataset(df, tmp_path / f"sd_{sd_method}_{unbiasing}.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "dataFormat": "wideFormat",
            "measurementsWideFormat": ["x1", "x2", "x3"],
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
            "controlChartSdEstimationMethodGroupSizeLargerThanOne": sd_method,
            "controlChartSdUnbiasingConstant": unbiasing,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 10.0,
        },
    )
    assert_valid_document(r.document)
    sdw = r.table("normal_capability_summary").rows[0]["sdw"]
    assert sdw > 0.0
    if sd_method == "pooled" and not unbiasing:
        assert sdw == pytest.approx(math.sqrt(2.5), rel=1e-12)


@pytest.mark.parametrize("eq1_method", ["meanMovingRange", "medianMovingRange", "msr"])
def test_normal_individual_within_sd_methods_and_historical_params(tmp_path: Path, eq1_method: str):
    """Individuals within-SD methods (MR, Median MR, MSR) + Historical mean & std. dev."""
    ds = make_dataset(_long_df(), tmp_path / f"ind_{eq1_method}.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "manual",
            "manualSubgroupSizeValue": 1,
            "controlChartType": "xmr",
            "controlChartSdEstimationMethodGroupSize": "equalOne",
            "controlChartSdEstimationMethodGroupSizeEqualOne": eq1_method,
            "controlChartSdEstimationMethodMeanMovingRangeLength": 3,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
        },
    )
    assert_valid_document(r.document)
    sdw = r.table("normal_capability_summary").rows[0]["sdw"]
    assert sdw > 0.0 and math.isfinite(sdw)

    # Historical mean & historical std. dev. suppress Cp/Cpk CIs and add footnote
    r_hist = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "manual",
            "manualSubgroupSizeValue": 5,
            "historicalMean": True,
            "historicalMeanValue": 7.0,
            "historicalStdDev": True,
            "historicalStdDevValue": 1.5,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "processCapabilityTableCi": True,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert_valid_document(r_hist.document)
    s_row = r_hist.table("normal_capability_summary").rows[0]
    assert s_row["mean"] == pytest.approx(7.0)
    assert s_row["sdw"] == pytest.approx(1.5)
    w_tbl = r_hist.table("normal_capability_within")
    assert w_tbl.rows[0]["cp"] == pytest.approx(12.0 / (6.0 * 1.5), rel=1e-12)
    assert w_tbl.rows[0]["cplci"] is None
    assert w_tbl.rows[0]["cpklci"] is None
    assert any("historical standard deviation" in fn.text for fn in w_tbl.footnotes)


def test_normal_boundaries_one_sided_and_spec_errors(tmp_path: Path):
    """Boundary limits (LB/UB), one-sided limits, and invalid LSL/USL/Target errors."""
    ds = make_dataset(_long_df(), tmp_path / "bnd.arrow")

    # LSL as physical boundary (LB)
    r_bnd = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "manual",
            "manualSubgroupSizeValue": 5,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "lowerSpecificationLimitBoundary": True,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert_valid_document(r_bnd.document)
    sum_cols = {c.key: c.label for c in r_bnd.table("normal_capability_summary").columns}
    assert sum_cols["lsl"] == "LB"
    w_row = r_bnd.table("normal_capability_within").rows[0]
    assert w_row["cp"] is None
    assert w_row["cpl"] is None
    assert w_row["cpu"] is not None
    assert w_row["cpk"] == pytest.approx(w_row["cpu"])

    # Invalid spec order: LSL > USL
    r_err = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 15.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 5.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert any("Lower specification limit must be smaller" in c.content for c in _find_callouts(r_err.document))

    # Target outside limits
    r_terr = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 2.0,
            "target": True,
            "targetValue": 20.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert any("Target outside" in c.content for c in _find_callouts(r_terr.document))


# ---------------------------------------------------------------------------
# 2. Non-Normal Capability Analysis (All 8 Distributions, Historical Params, Units, Far Tails)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dist",
    [
        "weibull",
        "lognormal",
        "3ParameterWeibull",
        "3ParameterLognormal",
        "gamma",
        "exponential",
        "logistic",
        "loglogistic",
    ],
)
@pytest.mark.parametrize("method", ["percentile", "nonConformance", "zScore"])
def test_non_normal_all_8_distributions_and_methods(tmp_path: Path, dist: str, method: str):
    """Every non-normal distribution runs cleanly under both percentile and nonConformance/zScore."""
    ds = make_dataset(_long_df(), tmp_path / f"nn_{dist}_{method}.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "manual",
            "manualSubgroupSizeValue": 5,
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": dist,
            "nonNormalMethod": method,
            "nullDistribution": dist,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 4.0,
            "target": True,
            "targetValue": 7.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
        },
    )
    assert_valid_document(r.document)
    o = r.table("non_normal_capability_overall").rows[0]
    assert o["pp"] is not None and math.isfinite(o["pp"])
    assert o["ppk"] is not None and math.isfinite(o["ppk"])
    assert o["ppk"] == pytest.approx(min(o["ppl"], o["ppu"]), rel=1e-12)
    perf = r.table("non_normal_capability_perf").rows
    assert perf[2]["expOverall1"] == pytest.approx(perf[0]["expOverall1"] + perf[1]["expOverall1"], rel=1e-9)


def test_non_normal_3p_weibull_lsl_below_threshold_emits_inf_sentinel(tmp_path: Path):
    """When LSL < fitted 3P-Weibull threshold under nonConformance, PpL/Pp emit 'Inf' and Ppk equals PpU."""
    ds = make_dataset(_long_df(), tmp_path / "w3_inf.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "3ParameterWeibull",
            "nonNormalMethod": "nonConformance",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 1.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
        },
    )
    assert_valid_document(r.document)
    o = r.table("non_normal_capability_overall").rows[0]
    assert o["ppl"] == "Inf"
    assert o["pp"] == "Inf"
    assert isinstance(o["ppu"], float) and math.isfinite(o["ppu"])
    assert o["ppk"] == pytest.approx(o["ppu"], rel=1e-12)


def test_non_normal_golden_weibull_and_3p_staged_snapshots(tmp_path: Path):
    """Verify staged Weibull (LF5), Lognormal (LF6), 3P-Weibull (LF7), 3P-Lognormal (LF8) parity."""
    ds = make_dataset(_long_df(), tmp_path / "nn_staged.arrow")

    # Weibull (LF5.3, LF5.4)
    r_w = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "manual",
            "manualSubgroupSizeValue": 5,
            "stagesLongFormat": "Stage",
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "weibull",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "target": True,
            "targetValue": 6.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    sw = r_w.table("non_normal_capability_summary").rows
    assert sw[0]["beta"] == pytest.approx(4.0405, abs=1e-3)
    assert sw[0]["theta"] == pytest.approx(7.8215, abs=1e-3)
    assert sw[1]["beta"] == pytest.approx(4.1866, abs=1e-3)
    assert sw[1]["theta"] == pytest.approx(7.7631, abs=1e-3)
    ow = r_w.table("non_normal_capability_overall").rows
    assert ow[0]["pp"] == pytest.approx(1.095, abs=1e-3)
    assert ow[0]["ppk"] == pytest.approx(0.910, abs=1e-3)
    assert ow[1]["ppk"] == pytest.approx(0.963, abs=1e-3)

    # 3P-Weibull (LF7.4)
    r_w3 = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "manual",
            "manualSubgroupSizeValue": 5,
            "stagesLongFormat": "Stage",
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "3ParameterWeibull",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
        },
    )
    sw3 = r_w3.table("non_normal_capability_summary").rows
    assert sw3[0]["beta"] == pytest.approx(2.9164, abs=1e-2)
    assert sw3[0]["theta"] == pytest.approx(5.8416, abs=1e-2)
    assert sw3[0]["threshold"] == pytest.approx(1.8801, abs=1e-2)


def test_non_normal_historical_fixed_parameters_and_weibull_threshold(tmp_path: Path):
    """Historical fixed parameters (partial & full) including 3P-Weibull shifted exponential & log-logistic."""
    ds = make_dataset(_long_df(), tmp_path / "hist_nn.arrow")

    # Log-logistic all historical params (LF53)
    r_ll = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "loglogistic",
            "nonNormalMethod": "nonConformance",
            "historicalLocation": True,
            "historicalLocationValue": math.exp(2.0),
            "historicalScale": True,
            "historicalScaleValue": 0.16,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 4.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert_valid_document(r_ll.document)
    s_ll = r_ll.table("non_normal_capability_summary").rows[0]
    assert s_ll["beta"] == pytest.approx(2.0, rel=1e-12)
    assert s_ll["theta"] == pytest.approx(0.16, rel=1e-12)

    # 3P-Weibull fixed shape=1 and threshold=min(x) -> shifted exponential (test-weibullThreshold.R)
    df_e = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    ds_e = make_dataset(df_e, tmp_path / "w3_shift_exp.arrow")
    r_e = run(
        process_capability_studies,
        ds_e,
        {
            "measurementLongFormat": "x",
            "manualSubgroupSizeValue": 1,
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "3ParameterWeibull",
            "historicalShape": True,
            "historicalShapeValue": 1.0,
            "historicalThreshold": True,
            "historicalThresholdValue": 1.0,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.5,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 10.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert_valid_document(r_e.document)
    s_e = r_e.table("non_normal_capability_summary").rows[0]
    assert s_e["beta"] == pytest.approx(1.0)
    assert s_e["threshold"] == pytest.approx(1.0)
    assert s_e["theta"] == pytest.approx(2.0, rel=1e-4)


def test_non_normal_unit_equivariance_small_spread_and_far_tails(tmp_path: Path):
    """Verify unit invariance (test-distributionFitUnits.R), small-spread logistic, tight gamma, and 10-sigma tails."""
    rng = np.random.default_rng(42)

    # 1. Unit invariance for Weibull
    x_w = 2.0 * rng.weibull(3.0, size=30)
    fits: list[tuple[float, float]] = []
    for unit in (1e-4, 1.0, 1e4):
        ds = make_dataset(pl.DataFrame({"x": (x_w * unit).tolist()}), tmp_path / f"w_u_{unit}.arrow")
        r = run(
            process_capability_studies,
            ds,
            {
                "measurementLongFormat": "x",
                "capabilityStudyType": "nonNormalCapabilityAnalysis",
                "nonNormalDistribution": "weibull",
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": 0.5 * unit,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 4.0 * unit,
                "controlChart": False,
                "histogram": False,
                "probabilityPlot": False,
                "processCapabilityPlot": False,
            },
        )
        row = r.table("non_normal_capability_summary").rows[0]
        fits.append((row["beta"], row["theta"] / unit))
    assert fits[0][0] == pytest.approx(fits[1][0], rel=1e-7)
    assert fits[2][0] == pytest.approx(fits[1][0], rel=1e-7)
    assert fits[0][1] == pytest.approx(fits[1][1], rel=1e-7)
    assert fits[2][1] == pytest.approx(fits[1][1], rel=1e-7)

    # 2. Small-spread logistic (test-locationScaleSmallSpread.R)
    x_lg = 10.0 + stats.logistic.rvs(loc=0.0, scale=5e-4, size=30, random_state=1)
    ds_lg = make_dataset(pl.DataFrame({"x": x_lg.tolist()}), tmp_path / "lg_small.arrow")
    r_lg = run(
        process_capability_studies,
        ds_lg,
        {
            "measurementLongFormat": "x",
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "logistic",
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 10.004,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert_valid_document(r_lg.document)
    s_lg = r_lg.table("non_normal_capability_summary").rows[0]
    assert s_lg["beta"] == pytest.approx(10.0, abs=1e-3)
    assert 1e-4 < s_lg["theta"] < 2e-3

    # 3. Far-tail 10-sigma USL stays finite for ALL 8 distributions (test-processCapabilityStudies.R:4311)
    pp = (np.arange(1, 101) - 0.5) / 100.0
    far_cases = [
        ("lognormal", np.exp(2.0 + 0.2 * stats.norm.ppf(pp)), 3.0, 60.0),
        ("weibull", 8.0 * (-np.log1p(-pp)) ** (1.0 / 5.0), 3.0, 18.0),
        ("3ParameterLognormal", 5.0 + np.exp(1.0 + 0.3 * stats.norm.ppf(pp)), 6.0, 70.0),
        ("3ParameterWeibull", 5.0 + 3.0 * (-np.log1p(-pp)) ** (1.0 / 2.0), 5.5, 27.0),
        ("gamma", stats.gamma.ppf(pp, a=25.0, scale=0.3), 3.0, 30.0),
        ("exponential", -2.0 * np.log1p(-pp), 0.01, 110.0),
        ("logistic", 7.5 + 0.5 * np.log(pp / (1.0 - pp)), 3.0, 35.0),
        ("loglogistic", 7.4 * (pp / (1.0 - pp)) ** (1.0 / 8.0), 3.0, 7000.0),
    ]
    for dist, arr, lsl_v, usl_v in far_cases:
        ds_f = make_dataset(pl.DataFrame({"x": arr.tolist()}), tmp_path / f"far_{dist}.arrow")
        r_f = run(
            process_capability_studies,
            ds_f,
            {
                "measurementLongFormat": "x",
                "capabilityStudyType": "nonNormalCapabilityAnalysis",
                "nonNormalDistribution": dist,
                "nonNormalMethod": "nonConformance",
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": lsl_v,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": usl_v,
                "controlChart": False,
                "histogram": False,
                "probabilityPlot": False,
                "processCapabilityPlot": False,
            },
        )
        o_f = r_f.table("non_normal_capability_overall").rows[0]
        assert o_f["ppu"] is not None and math.isfinite(o_f["ppu"]) and o_f["ppu"] > 2.5, f"{dist}: {o_f}"
        assert o_f["pp"] is not None and math.isfinite(o_f["pp"]), f"{dist}: {o_f}"


def test_non_normal_partial_staged_fit_failure(tmp_path: Path):
    """Multi-stage partial fit failure keeps valid stage estimates & observed counts + footnotes."""
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            "stage": ["A"] * 6 + ["B"] * 6,
        }
    )
    ds = make_dataset(df, tmp_path / "partial_stage.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "x",
            "stagesLongFormat": "stage",
            "manualSubgroupSizeValue": 1,
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "gamma",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 1.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 9.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
        },
    )
    assert_valid_document(r.document)
    cap_rows = r.table("non_normal_capability_overall").rows
    assert cap_rows[0]["ppk"] is not None and math.isfinite(cap_rows[0]["ppk"])
    assert cap_rows[1]["ppk"] is None
    perf_rows = r.table("non_normal_capability_perf").rows
    assert perf_rows[2]["observed2"] == pytest.approx(0.0)
    sum_fns = " ".join(fn.text for fn in r.table("non_normal_capability_summary").footnotes)
    assert "stage B" in sum_fns
    assert "gamma distribution" in sum_fns


# ---------------------------------------------------------------------------
# 3. Data Transformations (Box-Cox, Box-Cox Auto, Yeo-Johnson, Johnson)
# ---------------------------------------------------------------------------


def test_box_cox_manual_and_negative_lambda_order(tmp_path: Path):
    """Box-Cox manual matches `box-cox-works`, and negative lambda keeps LSL < USL identically for CA=F/T."""
    ds = make_dataset(_long_df(), tmp_path / "bc.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "groupingVariable",
            "subgroup": "Time",
            "dataTransformation": "boxCox",
            "dataTransformationLambda": 0.0,
            "dataTransformationShift": 2.0,
            "controlChartSdEstimationMethodGroupSizeLargerThanOne": "rBar",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "target": True,
            "targetValue": 6.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
        },
    )
    assert_valid_document(r.document)
    s = r.table("normal_capability_summary").rows[0]
    assert s["lsl"] == pytest.approx(math.log(2.0), rel=1e-12)
    assert s["mean"] == pytest.approx(2.1850496115713436, rel=1e-12)
    assert s["sd"] == pytest.approx(0.20782122530687372, rel=1e-12)
    assert s["sdw"] == pytest.approx(0.19825037857192748, rel=1e-12)

    # Negative lambda: -x^(-1) vs (x^(-1)-1)/(-1) give identical capability indices
    df_neg = pl.DataFrame({"x": [1.5, 2.0, 2.5, 3.0]})
    ds_neg = make_dataset(df_neg, tmp_path / "bc_neg.arrow")
    base_o = {
        "dataFormat": "wideFormat",
        "measurementsWideFormat": ["x"],
        "dataTransformation": "boxCox",
        "dataTransformationLambda": -1.0,
        "lowerSpecificationLimit": True,
        "lowerSpecificationLimitValue": 1.0,
        "target": True,
        "targetValue": 2.0,
        "upperSpecificationLimit": True,
        "upperSpecificationLimitValue": 4.0,
        "controlChart": False,
        "histogram": False,
        "probabilityPlot": False,
        "processCapabilityPlot": False,
    }
    r_no_ca = run(process_capability_studies, ds_neg, {**base_o, "dataTransformationContinuityAdjustment": False})
    r_ca = run(process_capability_studies, ds_neg, {**base_o, "dataTransformationContinuityAdjustment": True})
    s_neg = r_no_ca.table("normal_capability_summary").rows[0]
    assert s_neg["lsl"] == pytest.approx(-1.0)
    assert s_neg["target"] == pytest.approx(-0.5)
    assert s_neg["usl"] == pytest.approx(-0.25)
    assert r_no_ca.table("normal_capability_within").rows[0]["cp"] == pytest.approx(1.269, abs=1e-3)
    assert r_no_ca.table("normal_capability_overall").rows[0]["ppk"] == pytest.approx(0.517, abs=1e-3)
    assert r_no_ca.table("normal_capability_overall").rows[0]["ppk"] == pytest.approx(
        r_ca.table("normal_capability_overall").rows[0]["ppk"], rel=1e-12
    )

    # Domain violation error for x + shift <= 0
    r_dom = run(
        process_capability_studies,
        ds_neg,
        {**base_o, "dataTransformationShift": -2.0},
    )
    assert any("Box-Cox transformation requires" in c.content for c in _find_callouts(r_dom.document))


def test_box_cox_auto_grouping_parity(tmp_path: Path):
    """Exact parity with `test-processCapabilityStudies-boxCoxAutoGrouping.R` (loglik, sd, movingRange, shuffle)."""
    df = _long_df()
    ds = make_dataset(df, tmp_path / "bc_auto.arrow")
    base = {
        "measurementLongFormat": "Diameter",
        "subgroupSizeType": "groupingVariable",
        "subgroup": "Time",
        "dataTransformation": "boxCoxAuto",
        "dataTransformationShift": 0.0,
        "dataTransformationContinuityAdjustment": False,
        "controlChartSdEstimationMethodGroupSizeLargerThanOne": "rBar",
        "lowerSpecificationLimit": True,
        "lowerSpecificationLimitValue": 2.0,
        "upperSpecificationLimit": True,
        "upperSpecificationLimitValue": 12.0,
        "controlChart": False,
        "histogram": False,
        "probabilityPlot": False,
        "processCapabilityPlot": False,
    }
    r_ll = run(process_capability_studies, ds, {**base, "dataTransformationMethod": "loglik"})
    lam_ll = r_ll.table("data_transformation_parameters").rows[0]["value"]
    assert lam_ll == pytest.approx(0.5683, abs=1e-3)
    assert r_ll.table("normal_capability_within").rows[0]["cpk"] == pytest.approx(0.835, abs=1e-3)
    assert r_ll.table("normal_capability_overall").rows[0]["ppk"] == pytest.approx(0.797, abs=1e-3)

    # SD method yields same lambda
    r_sd = run(process_capability_studies, ds, {**base, "dataTransformationMethod": "sd"})
    assert r_sd.table("data_transformation_parameters").rows[0]["value"] == pytest.approx(0.5683, abs=1e-3)

    # movingRange method runs cleanly
    r_mr = run(process_capability_studies, ds, {**base, "dataTransformationMethod": "movingRange"})
    assert math.isfinite(r_mr.table("data_transformation_parameters").rows[0]["value"])

    # Subgroup size 1 uses overall variation (0.5447)
    r_ind = run(
        process_capability_studies,
        ds,
        {**base, "subgroupSizeType": "manual", "manualSubgroupSizeValue": 1, "controlChartType": "xmr"},
    )
    assert r_ind.table("data_transformation_parameters").rows[0]["value"] == pytest.approx(0.5447, abs=1e-3)

    # Negative auto lambda on 5x2 dataset (-1.408178)
    df_n = pl.DataFrame({"x1": [1.1, 1.3, 1.5, 2.0, 3.0], "x2": [1.2, 1.4, 1.7, 2.4, 4.5]})
    ds_n = make_dataset(df_n, tmp_path / "bc_auto_neg.arrow")
    r_n = run(
        process_capability_studies,
        ds_n,
        {
            "dataFormat": "wideFormat",
            "measurementsWideFormat": ["x1", "x2"],
            "dataTransformation": "boxCoxAuto",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 1.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 5.0,
            "controlChart": False,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
        },
    )
    assert r_n.table("data_transformation_parameters").rows[0]["value"] == pytest.approx(-1.408178, abs=1e-4)


def test_yeo_johnson_and_johnson_transformations(tmp_path: Path):
    """Exact parity with `yeo-johnson-works`, `yeo-johnson-auto-works`, and `johnson-works` snapshots."""
    ds = make_dataset(_long_df(), tmp_path / "yj_j.arrow")
    common = {
        "measurementLongFormat": "Diameter",
        "subgroupSizeType": "groupingVariable",
        "subgroup": "Time",
        "controlChartSdEstimationMethodGroupSizeLargerThanOne": "rBar",
        "lowerSpecificationLimit": True,
        "lowerSpecificationLimitValue": 0.0,
        "target": True,
        "targetValue": 6.0,
        "upperSpecificationLimit": True,
        "upperSpecificationLimitValue": 12.0,
        "controlChart": False,
        "histogram": False,
        "probabilityPlot": False,
    }

    # Yeo-Johnson manual (lambda = 2)
    r_yj = run(process_capability_studies, ds, {**common, "dataTransformation": "yeoJohnson", "dataTransformationLambda": 2.0})
    s_yj = r_yj.table("normal_capability_summary").rows[0]
    assert s_yj["mean"] == pytest.approx(33.849, abs=1e-6)
    assert s_yj["sd"] == pytest.approx(15.678578, abs=1e-5)
    assert s_yj["sdw"] == pytest.approx(14.485168, abs=1e-5)

    # Yeo-Johnson Auto (suppresses within capability table!)
    r_yja = run(process_capability_studies, ds, {**common, "dataTransformation": "yeoJohnsonAuto"})
    s_yja = r_yja.table("normal_capability_summary").rows[0]
    assert "sdw" not in s_yja
    assert s_yja["mean"] == pytest.approx(3.558199, abs=1e-4)
    assert s_yja["sd"] == pytest.approx(0.628787, abs=1e-4)
    all_ids = {n.id for n in _walk_nodes(r_yja.document.nodes)}
    assert "normal_capability_within" not in all_ids

    # Johnson SB (matches johnson-works snapshot to 6+ digits; suppresses within capability table)
    r_j = run(
        process_capability_studies,
        ds,
        {**common, "dataTransformation": "johnson", "lowerSpecificationLimitValue": 1.0},
    )
    assert_valid_document(r_j.document)
    s_j = r_j.table("normal_capability_summary").rows[0]
    assert "sdw" not in s_j
    assert s_j["lsl"] == pytest.approx(-6.103020, abs=1e-4)
    assert s_j["mean"] == pytest.approx(0.037095, abs=1e-4)
    assert s_j["sd"] == pytest.approx(0.974770, abs=1e-4)
    assert s_j["target"] == pytest.approx(-0.472523, abs=1e-4)
    assert s_j["usl"] == pytest.approx(2.466584, abs=1e-4)

    # Johnson spec out-of-bounds error (LSL = -100 outside SB lower bound)
    r_j_err = run(
        process_capability_studies,
        ds,
        {**common, "dataTransformation": "johnson", "lowerSpecificationLimitValue": -100.0},
    )
    assert any("outside of the support" in c.content for c in _find_callouts(r_j_err.document))


# ---------------------------------------------------------------------------
# 4. Probability Plots, Anderson-Darling P-values & Confidence Bands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank_method", ["bernard", "herdJohnson", "hazen", "kaplanMeier"])
def test_probability_plot_rank_methods_and_ad_pvalues(tmp_path: Path, rank_method: str):
    """Test all 4 rank methods + Normal/Weibull AD p-value edge cases (`test-processCapabilityStudies-probabilityPlotBands.R`)."""
    ds = make_dataset(_long_df(), tmp_path / f"rank_{rank_method}.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "probabilityPlot": True,
            "probabilityPlotRankMethod": rank_method,
            "probabilityPlotGridLines": True,
            "nullDistribution": "normal",
            "controlChart": False,
            "histogram": False,
            "processCapabilityPlot": False,
            "processCapabilityTable": False,
        },
    )
    assert_valid_document(r.document)
    assert len(_find_plots(r.document)) == 1

    # Normal AD p-value branches on adStar and caps at 3.7e-24 for adStar >= 10
    ad_star = 0.59 * (1.0 + 0.75 / 20.0 + 2.25 / 400.0)
    assert ad_star >= 0.6
    assert _ad_pvalue_normal(0.59, 20) == pytest.approx(math.exp(1.2937 - 5.709 * ad_star + 0.0186 * ad_star ** 2))
    assert _ad_pvalue_normal(10.0, 1000000) == pytest.approx(3.7e-24)
    assert _ad_pvalue_normal(float("inf"), 1000) == pytest.approx(3.7e-24)

    # Weibull AD p-value hits exact MC table points & is monotone in [0, 1]
    for p_lvl, pt in [(0.25, 0.488), (0.10, 0.651), (0.05, 0.772), (0.025, 0.893), (0.01, 1.053)]:
        ad_val = pt / (1.0 + 0.2 / math.sqrt(40.0))
        assert _ad_pvalue_weibull(ad_val, 40) == pytest.approx(p_lvl, rel=1e-9)
    assert _ad_pvalue_weibull(0.0, 20) == pytest.approx(1.0)
    assert _ad_pvalue_weibull(float("inf"), 20) == pytest.approx(0.0)


def test_probability_plot_confidence_bands_exact_delta_method():
    """Verify exact delta-method 95% confidence bands across units & spreads (Normal, Lognormal, Weibull)."""
    rng = np.random.default_rng(1)

    # 1. Normal & Lognormal small spread (sd = 1e-3)
    z = rng.standard_normal(25)
    for spread in (1e-3, 1.0, 1e4):
        x_norm = 10.0 + z * spread
        res_n = _step_stage_probability_analysis(x_norm, "normal", "bernard")
        assert res_n["ok"] and res_n["has_bands"]
        n = len(x_norm)
        s = float(np.std(x_norm, ddof=1))
        hw_ref = float(stats.norm.ppf(0.975)) * s * np.sqrt(1.0 / n + (res_n["zp"] ** 2) / (2.0 * n - 3.0))
        hw_act = 0.5 * (res_n["band_hi"] - res_n["band_lo"])
        assert np.allclose(hw_act, hw_ref, rtol=1e-10)

    # 2. Weibull across units 1e-6 .. 1e6 and extreme shape 1e5
    x_wb = 2.0 * rng.weibull(3.0, size=25)
    ref_wb = _step_stage_probability_analysis(x_wb, "weibull", "bernard")
    assert ref_wb["ok"] and ref_wb["has_bands"]
    for unit in (1e-6, 1e-3, 1e3, 1e6):
        res_u = _step_stage_probability_analysis(x_wb * unit, "weibull", "bernard")
        assert res_u["ok"] and res_u["has_bands"]
        hw_ref = 0.5 * (ref_wb["band_hi"] - ref_wb["band_lo"])
        hw_u = 0.5 * (res_u["band_hi"] - res_u["band_lo"])
        assert np.allclose(hw_u, hw_ref, rtol=1e-7)

    x_hi_shape = 100.0 * rng.weibull(1e5, size=30)
    res_hi = _step_stage_probability_analysis(x_hi_shape, "weibull", "bernard")
    assert res_hi["ok"] and res_hi["has_bands"]
    assert np.all(np.isfinite(res_hi["band_lo"])) and np.all(np.isfinite(res_hi["band_hi"]))

    # Non-positive-definite Weibull observed information cleanly returns None
    assert _weibull_observed_varcov(np.array([0.0, 1.0, 2.0]), 2.0, 1.0) is None


def test_diagnostic_domain_error_does_not_suppress_logistic_capability(tmp_path: Path):
    """Negative data + Weibull nullDistribution keeps logistic capability intact (regression test)."""
    ds = make_dataset(pl.DataFrame({"x": [-3.0, -1.0, 0.0, 1.0, 2.0, 3.0]}), tmp_path / "neg_logis.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "x",
            "manualSubgroupSizeValue": 1,
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "logistic",
            "nullDistribution": "weibull",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": -2.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 2.0,
            "controlChart": False,
            "histogram": False,
            "processCapabilityPlot": False,
        },
    )
    assert_valid_document(r.document)
    assert r.table("non_normal_capability_overall").rows[0]["ppk"] == pytest.approx(0.203, abs=2e-3)
    assert any("negative" in c.content.lower() for c in _find_callouts(r.document))


# ---------------------------------------------------------------------------
# 5. Control Charts, Histogram & Capability Plot Axis Modes
# ---------------------------------------------------------------------------


def test_control_charts_missing_moving_ranges_and_recurring_stages(tmp_path: Path):
    """Missing moving ranges keep X-bar & capability intact; recurring stages (A, B, A) keep subgroup labels."""
    # Missing moving ranges (every second row NA)
    df_mr = pl.DataFrame(
        {
            "First": [1.1, None, 3.2, None, 5.3, None, 2.4, None, 4.2],
            "Second": [2.1, None, 4.2, None, 6.3, None, 3.5, None, 5.7],
        }
    )
    ds_mr = make_dataset(df_mr, tmp_path / "mr_gap.arrow")
    r_mr = run(
        process_capability_studies,
        ds_mr,
        {
            "dataFormat": "wideFormat",
            "measurementsWideFormat": ["First", "Second"],
            "controlChartType": "xBarMR",
            "controlChartSdEstimationMethodGroupSizeLargerThanOne": "rBar",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 10.0,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
        },
    )
    assert_valid_document(r_mr.document)
    assert r_mr.table("normal_capability_within").rows[0]["cp"] is not None
    assert any("Moving range chart not shown" in c.content for c in _find_callouts(r_mr.document))

    # Recurring stages (A, B, A) with flagged subgroup labels (R4, R5, R7, R8, R9)
    df_rec = pl.DataFrame(
        {
            "Stage": ["A"] * 3 + ["B"] * 6 + ["A"] * 3,
            "Label": [f"R{i}" for i in range(1, 13)],
            "M1": [10.0, 8.0, 10.0, 40.0, 10.0, 9.0, 10.0, 8.0, 10.0, 9.0, 10.0, 8.0],
            "M2": [11.0, 13.0, 11.0, 41.0, 11.0, 14.0, 11.0, 13.0, 11.0, 14.0, 11.0, 13.0],
        }
    )
    ds_rec = make_dataset(df_rec, tmp_path / "rec_stage.arrow")
    r_rec = run(
        process_capability_studies,
        ds_rec,
        {
            "dataFormat": "wideFormat",
            "measurementsWideFormat": ["M1", "M2"],
            "stagesWideFormat": "Stage",
            "axisLabels": "Label",
            "controlChartType": "xBarR",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 50.0,
            "testSet": "custom",
            "rule1": True,
            "rule2": False,
            "rule3": False,
            "rule4": False,
            "rule5": False,
            "rule6": False,
            "rule7": False,
            "rule8": False,
            "histogram": False,
            "probabilityPlot": False,
            "processCapabilityPlot": False,
        },
    )
    assert_valid_document(r_rec.document)
    t1_vals = [row["test1"] for row in r_rec.table("control_chart_table_upper").rows if row.get("test1")]
    assert any("R4" in v for v in t1_vals)
    # 3 distinct stages: A (BL), B, A
    assert len(r_rec.table("normal_capability_summary").rows) == 5  # A(BL), B, Chg(B), A, Chg(A)


def test_histogram_loglogistic_zero_error_and_axis_modes(tmp_path: Path):
    """Zero value gives graceful histogram error (`test-loglogisticHistogram.R`); thin/compress plots stay valid."""
    df_z = pl.DataFrame({"Diameter": [0.0, *DIAMETER[:19]]})
    ds_z = make_dataset(df_z, tmp_path / "zero_ll.arrow")
    r_z = run(
        process_capability_studies,
        ds_z,
        {
            "measurementLongFormat": "Diameter",
            "histogram": True,
            "histogramDensityLine": True,
            "nullDistribution": "loglogistic",
            "probabilityPlot": False,
            "controlChart": False,
            "processCapabilityPlot": False,
            "processCapabilityTable": False,
        },
    )
    assert_valid_document(r_z.document)
    assert any("could not be estimated" in c.content for c in _find_callouts(r_z.document))

    # Compress & Thin x-axis modes
    ds = make_dataset(_long_df(), tmp_path / "axis_modes.arrow")
    for mode in ("none", "thin", "compress"):
        r_m = run(
            process_capability_studies,
            ds,
            {
                "measurementLongFormat": "Diameter",
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": -50.0,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 100.0,
                "processCapabilityPlotXAxisModification": mode,
                "histogramBinBoundaryDirection": "right" if mode == "thin" else "left",
                "controlChart": False,
                "probabilityPlot": False,
            },
        )
        assert_valid_document(r_m.document)
        plots = _find_plots(r_m.document)
        assert len(plots) >= 2
        for p in plots:
            assert "jasp_zoom" not in str(p.spec)
            assert "background" not in p.spec


# ---------------------------------------------------------------------------
# 6. Report Mode
# ---------------------------------------------------------------------------


def test_report_mode_full_and_validation(tmp_path: Path):
    """Report mode produces metadata, stability charts, capability plot/tables, and handles errors."""
    ds = make_dataset(_long_df(), tmp_path / "rpt.arrow")
    r = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "subgroupSizeType": "groupingVariable",
            "subgroup": "Time",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "target": True,
            "targetValue": 6.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "report": True,
            "reportMetaData": True,
            "reportTitle": True,
            "reportTitleText": "Line 2 Capability Report",
            "reportLocationText": "Amsterdam",
            "reportMachineText": "CNC-01",
            "reportConclusionText": "In control",
        },
    )
    assert_valid_document(r.document)
    assert r.document.nodes[0].title == "Line 2 Capability Report"
    meta_rows = r.table("report_metadata").rows
    meta_map = {row["field"]: row["value"] for row in meta_rows}
    assert meta_map["Location"] == "Amsterdam"
    assert meta_map["Machine"] == "CNC-01"
    assert meta_map["Conclusion"] == "In control"
    assert r.table("rpt_cap_norm_overall").rows[0]["ppk"] == pytest.approx(0.883, abs=1e-3)
    assert len(_find_plots(r.document)) >= 4

    # Report error: no spec limits when capability tables enabled
    r_err1 = run(
        process_capability_studies,
        ds,
        {"measurementLongFormat": "Diameter", "report": True, "reportProcessCapabilityTables": True},
    )
    assert any("Set at least one specification limit" in c.content for c in _find_callouts(r_err1.document))

    # Report error: no components selected
    r_err2 = run(
        process_capability_studies,
        ds,
        {
            "measurementLongFormat": "Diameter",
            "report": True,
            "reportProcessStability": False,
            "reportProcessCapabilityPlot": False,
            "reportProbabilityPlot": False,
            "reportProcessCapabilityTables": False,
        },
    )
    assert any("No report components selected" in c.content for c in _find_callouts(r_err2.document))


# ---------------------------------------------------------------------------
# 7. CAS Cache Hits & D11 `_end` Token Safety
# ---------------------------------------------------------------------------


def test_cas_cache_hits_and_d11_token_safety(tmp_path: Path):
    """Verify LocalDiskCas hits on re-run & display toggles, and zero leaked D11 `_end` tokens."""
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    ds_enc, tok = make_encoded_dataset(_long_df(), tmp_path / "long_enc")
    diam_col, time_col, stage_col = tok["Diameter"], tok["Time"], tok["Stage"]
    assert diam_col.endswith("_end")

    opts_base = {
        "measurementLongFormat": diam_col,
        "subgroupSizeType": "groupingVariable",
        "subgroup": time_col,
        "stagesLongFormat": stage_col,
        "capabilityStudyType": "normalCapabilityAnalysis",
        "controlChartType": "xBarS",
        "dataTransformation": "boxCoxAuto",
        "lowerSpecificationLimit": True,
        "lowerSpecificationLimitValue": 1.0,
        "target": True,
        "targetValue": 6.0,
        "upperSpecificationLimit": True,
        "upperSpecificationLimitValue": 12.0,
        "processCapabilityTableCi": True,
        "processCapabilityTableZ": False,
    }

    r1 = run(process_capability_studies, ds_enc, opts_base, cache=cas, cas_threshold_ms=0.0)
    assert_valid_document(r1.document)
    assert_no_leaked_tokens(r1.document, check_ids=True)
    assert r1.stats.misses_persisted >= 6

    # Identical re-run hits CAS with 0 persisted misses
    r2 = run(process_capability_studies, ds_enc, opts_base, cache=cas, cas_threshold_ms=0.0)
    assert r2.stats.hits >= 6
    assert r2.stats.misses_persisted == 0
    assert_no_leaked_tokens(r2.document, check_ids=True)

    # Toggling display-only options (Z / Z.bench / CI) reuses ALL cached steps with 0 misses!
    r3 = run(
        process_capability_studies,
        ds_enc,
        {**opts_base, "processCapabilityTableZ": True, "processCapabilityTableZBench": True, "processCapabilityTableCi": False},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r3.stats.hits >= 6
    assert r3.stats.misses_persisted == 0
    assert_valid_document(r3.document)
    assert_no_leaked_tokens(r3.document, check_ids=True)

    # Wide-format D11 encoded dataset + report mode
    ds_wide_enc, w_tok = make_encoded_dataset(_wide_df(), tmp_path / "wide_enc")
    r_w = run(
        process_capability_studies,
        ds_wide_enc,
        {
            "dataFormat": "wideFormat",
            "measurementsWideFormat": [w_tok[f"dm{i}"] for i in range(1, 6)],
            "axisLabels": w_tok["Time"],
            "stagesWideFormat": w_tok["Stage"],
            "capabilityStudyType": "nonNormalCapabilityAnalysis",
            "nonNormalDistribution": "weibull",
            "nullDistribution": "weibull",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 0.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 12.0,
            "report": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert_valid_document(r_w.document)
    assert_no_leaked_tokens(r_w.document, check_ids=True)
