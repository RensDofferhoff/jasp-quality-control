"""Process Capability Studies analysis (`processCapabilityStudies`) for NEO JASP Quality Control.

Mirrors `jaspQualityControl/R/processCapabilityStudies.R` and `CommonData/jaspBase_transform*.h`
with pure NumPy/SciPy/Polars computation, content-addressed `@jasp.step(cache="auto")` caching,
D11 `_end` token safety, preserved stage ordering, and theme-free Altair / Vega-Lite v6 plots.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator, model_validator
from scipy import optimize, special, stats

import jasp

from ._common import (
    ControlChartRulesMixin,
    QcDataError,
    append_unit_to_title,
    build_control_chart_plot,
    col_to_float_array,
    col_to_str_list,
    coerce_ci,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    control_chart_calculations,
    control_chart_label_value,
    d2_const,
    decode_col,
    distribution_parameters,
    get_rule_list_individual_charts,
    get_rule_list_subgroup_charts,
    is_temporal_column,
    moving_range_sigma,
    qc_remove_trailing_empty_rows,
    qc_stage_index,
    remove_observations_without_stage_manual_subgroups,
    reshape_subgroup_long_to_wide,
    resolve_measurement_unit,
    safe_float,
    sd_xbar,
    slug,
    unwrap_qml,
)


# ---------------------------------------------------------------------------
# Constants & display metadata
# ---------------------------------------------------------------------------

_NON_NORMAL_DISPLAY_NAMES: dict[str, str] = {
    "lognormal": "log-normal",
    "weibull": "Weibull",
    "3ParameterLognormal": "3-parameter-lognormal",
    "3ParameterWeibull": "3-parameter-Weibull",
    "gamma": "gamma",
    "exponential": "exponential",
    "logistic": "logistic",
    "loglogistic": "log-logistic",
}

_PROB_DISPLAY_NAMES: dict[str, str] = {
    "normal": "normal",
    "lognormal": "lognormal",
    "weibull": "Weibull",
    "3ParameterLognormal": "3-parameter lognormal",
    "3ParameterWeibull": "3-parameter Weibull",
    "gamma": "gamma",
    "exponential": "exponential",
    "logistic": "logistic",
    "loglogistic": "log-logistic",
}

_CURVE_LEGEND_LABELS: dict[str, str] = {
    "normal": "Normal dist.",
    "weibull": "Weibull dist.",
    "lognormal": "Log-normal dist.",
    "3ParameterLognormal": "3-parameter log-normal dist.",
    "3ParameterWeibull": "3-parameter Weibull dist.",
    "gamma": "Gamma dist.",
    "exponential": "Exponential dist.",
    "logistic": "Logistic dist.",
    "loglogistic": "Log-logistic dist.",
}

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
    "MMR": "moving range",
    "s": "s",
}

# Median moving range unbiasing constants (d4 / median of relative range W for normal N(0,1))
_MEDIAN_RANGE_D4: dict[int, float] = {
    2: 0.95387,
    3: 1.58779,
    4: 1.97832,
    5: 2.25688,
    6: 2.47171,
    7: 2.64587,
    8: 2.79184,
    9: 2.91731,
    10: 3.02731,
}


# ---------------------------------------------------------------------------
# Pydantic Options Model (0 jasp-check warnings against processCapabilityStudies.qml)
# ---------------------------------------------------------------------------


class ProcessCapabilityStudiesOptions(ControlChartRulesMixin):
    """Typed options matching `processCapabilityStudies.qml` + `common/ControlChartTests.qml`."""

    # Data format & variable assignments
    data_format: str = Field(default="longFormat", alias="dataFormat")
    measurement_long_format: str = Field(default="", alias="measurementLongFormat")
    subgroup: str = Field(default="", alias="subgroup")
    stages_long_format: str = Field(default="", alias="stagesLongFormat")
    measurements_wide_format: list[str] = Field(default_factory=list, alias="measurementsWideFormat")
    axis_labels: str = Field(default="", alias="axisLabels")
    stages_wide_format: str = Field(default="", alias="stagesWideFormat")

    # Subgroup configuration
    subgroup_size_type: str = Field(default="manual", alias="subgroupSizeType")
    manual_subgroup_size_value: int = Field(default=5, alias="manualSubgroupSizeValue")
    grouping_variable_method: str = Field(default="newLabel", alias="groupingVariableMethod")
    subgroup_size_unequal: str = Field(default="actualSizes", alias="subgroupSizeUnequal")
    fixed_subgroup_size_value: int = Field(default=5, alias="fixedSubgroupSizeValue")

    # Data transformation
    data_transformation: str = Field(default="none", alias="dataTransformation")
    data_transformation_shift: float = Field(default=0.0, alias="dataTransformationShift")
    data_transformation_lambda: float = Field(default=0.0, alias="dataTransformationLambda")
    data_transformation_method: str = Field(default="loglik", alias="dataTransformationMethod")
    data_transformation_continuity_adjustment: bool = Field(
        default=False, alias="dataTransformationContinuityAdjustment"
    )

    # Distribution & capability study type
    capability_study_type: str = Field(default="normalCapabilityAnalysis", alias="capabilityStudyType")
    normal_capability_analysis: bool = Field(default=True, alias="normalCapabilityAnalysis")
    non_normal_capability_analysis: bool = Field(default=False, alias="nonNormalCapabilityAnalysis")
    historical_mean: bool = Field(default=False, alias="historicalMean")
    historical_mean_value: float = Field(default=0.0, alias="historicalMeanValue")
    historical_std_dev: bool = Field(default=False, alias="historicalStdDev")
    historical_std_dev_value: float = Field(default=1.0, alias="historicalStdDevValue")

    non_normal_distribution: str = Field(default="weibull", alias="nonNormalDistribution")
    historical_shape: bool = Field(default=False, alias="historicalShape")
    historical_shape_value: float = Field(default=1.0, alias="historicalShapeValue")
    historical_location: bool = Field(default=False, alias="historicalLocation")
    historical_location_value: float = Field(default=1.0, alias="historicalLocationValue")
    historical_scale: bool = Field(default=False, alias="historicalScale")
    historical_scale_value: float = Field(default=1.0, alias="historicalScaleValue")
    historical_log_mean: bool = Field(default=False, alias="historicalLogMean")
    historical_log_mean_value: float = Field(default=1.0, alias="historicalLogMeanValue")
    historical_log_std_dev: bool = Field(default=False, alias="historicalLogStdDev")
    historical_log_std_dev_value: float = Field(default=1.0, alias="historicalLogStdDevValue")
    historical_threshold: bool = Field(default=False, alias="historicalThreshold")
    historical_threshold_value: float = Field(default=1.0, alias="historicalThresholdValue")
    non_normal_method: str = Field(default="percentile", alias="nonNormalMethod")

    # Specification limits
    lower_specification_limit: bool = Field(default=False, alias="lowerSpecificationLimit")
    lower_specification_limit_value: float = Field(default=-1.0, alias="lowerSpecificationLimitValue")
    lower_specification_limit_boundary: bool = Field(default=False, alias="lowerSpecificationLimitBoundary")
    target: bool = Field(default=False, alias="target")
    target_value: float = Field(default=0.0, alias="targetValue")
    upper_specification_limit: bool = Field(default=False, alias="upperSpecificationLimit")
    upper_specification_limit_value: float = Field(default=1.0, alias="upperSpecificationLimitValue")
    upper_specification_limit_boundary: bool = Field(default=False, alias="upperSpecificationLimitBoundary")

    # Process capability plots & tables
    process_capability_plot: bool = Field(default=True, alias="processCapabilityPlot")
    process_capability_plot_bin_number: int = Field(default=10, alias="processCapabilityPlotBinNumber")
    process_capability_plot_distributions: bool = Field(default=True, alias="processCapabilityPlotDistributions")
    process_capability_plot_specification_limits: bool = Field(
        default=True, alias="processCapabilityPlotSpecificationLimits"
    )
    process_capability_plot_x_axis_modification: str = Field(
        default="none", alias="processCapabilityPlotXAxisModification"
    )
    process_capability_table: bool = Field(default=True, alias="processCapabilityTable")
    process_capability_table_ci: bool = Field(default=True, alias="processCapabilityTableCi")
    process_capability_table_ci_level: float = Field(default=0.90, alias="processCapabilityTableCiLevel")
    process_capability_table_z: bool = Field(default=False, alias="processCapabilityTableZ")
    process_capability_table_z_bench: bool = Field(default=False, alias="processCapabilityTableZBench")

    # Control charts
    control_chart: bool = Field(default=True, alias="controlChart")
    control_chart_type: str = Field(default="xBarS", alias="controlChartType")
    xbar_moving_range_length: int = Field(default=2, alias="xBarMovingRangeLength")
    xmr_chart_moving_range_length: int = Field(default=2, alias="xmrChartMovingRangeLength")
    xmr_chart_specification_limits: bool = Field(default=False, alias="xmrChartSpecificationLimits")

    # Distribution & probability plots
    histogram: bool = Field(default=True, alias="histogram")
    histogram_density_line: bool = Field(default=True, alias="histogramDensityLine")
    histogram_bin_number: int = Field(default=10, alias="histogramBinNumber")
    histogram_bin_boundary_direction: str = Field(default="left", alias="histogramBinBoundaryDirection")
    probability_plot: bool = Field(default=True, alias="probabilityPlot")
    probability_plot_grid_lines: bool = Field(default=False, alias="probabilityPlotGridLines")
    probability_plot_rank_method: str = Field(default="bernard", alias="probabilityPlotRankMethod")
    null_distribution: str = Field(default="normal", alias="nullDistribution")

    # Advanced SD estimation & control limits
    control_chart_sd_estimation_method_group_size: str = Field(
        default="largerThanOne", alias="controlChartSdEstimationMethodGroupSize"
    )
    control_chart_sd_estimation_method_group_size_larger_than_one: str = Field(
        default="sBar", alias="controlChartSdEstimationMethodGroupSizeLargerThanOne"
    )
    control_chart_sd_estimation_method_group_size_equal_one: str = Field(
        default="meanMovingRange", alias="controlChartSdEstimationMethodGroupSizeEqualOne"
    )
    control_chart_sd_estimation_method_mean_moving_range_length: int = Field(
        default=2, alias="controlChartSdEstimationMethodMeanMovingRangeLength"
    )
    control_chart_sd_unbiasing_constant: bool = Field(default=True, alias="controlChartSdUnbiasingConstant")
    control_limits_number_of_sigmas: float = Field(default=3.0, alias="controlLimitsNumberOfSigmas")

    # Process capability report
    report: bool = Field(default=False, alias="report")
    report_meta_data: bool = Field(default=True, alias="reportMetaData")
    report_title: bool = Field(default=True, alias="reportTitle")
    report_title_text: str = Field(default="", alias="reportTitleText")
    report_location: bool = Field(default=True, alias="reportLocation")
    report_location_text: str = Field(default="", alias="reportLocationText")
    report_line: bool = Field(default=True, alias="reportLine")
    report_line_text: str = Field(default="", alias="reportLineText")
    report_machine: bool = Field(default=True, alias="reportMachine")
    report_machine_text: str = Field(default="", alias="reportMachineText")
    report_variable: bool = Field(default=True, alias="reportVariable")
    report_variable_text: str = Field(default="", alias="reportVariableText")
    report_process: bool = Field(default=True, alias="reportProcess")
    report_process_text: str = Field(default="", alias="reportProcessText")
    report_date: bool = Field(default=True, alias="reportDate")
    report_date_text: str = Field(default="", alias="reportDateText")
    report_reported_by: bool = Field(default=True, alias="reportReportedBy")
    report_reported_by_text: str = Field(default="", alias="reportReportedByText")
    report_conclusion: bool = Field(default=True, alias="reportConclusion")
    report_conclusion_text: str = Field(default="", alias="reportConclusionText")
    report_process_stability: bool = Field(default=True, alias="reportProcessStability")
    report_process_capability_plot: bool = Field(default=True, alias="reportProcessCapabilityPlot")
    report_probability_plot: bool = Field(default=True, alias="reportProbabilityPlot")
    report_process_capability_tables: bool = Field(default=True, alias="reportProcessCapabilityTables")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_all_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        # Sync radio-button booleans if capabilityStudyType was not explicitly set
        has_type = "capabilityStudyType" in out or "capability_study_type" in out
        if not has_type and (
            out.get("nonNormalCapabilityAnalysis") is True or out.get("non_normal_capability_analysis") is True
        ):
            out["capabilityStudyType"] = "nonNormalCapabilityAnalysis"
        return out

    @field_validator(
        "measurement_long_format",
        "subgroup",
        "stages_long_format",
        "axis_labels",
        "stages_wide_format",
        mode="before",
    )
    @classmethod
    def _val_single_var(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("measurements_wide_format", mode="before")
    @classmethod
    def _val_var_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "manual_subgroup_size_value",
        "fixed_subgroup_size_value",
        "process_capability_plot_bin_number",
        "xbar_moving_range_length",
        "xmr_chart_moving_range_length",
        "histogram_bin_number",
        "control_chart_sd_estimation_method_mean_moving_range_length",
        mode="before",
    )
    @classmethod
    def _val_int_fields(cls, v: Any) -> int:
        return max(1, coerce_int(v, 1))

    @field_validator("process_capability_table_ci_level", mode="before")
    @classmethod
    def _val_ci_level(cls, v: Any) -> float:
        return coerce_ci(v, 0.90)

    @field_validator("non_normal_method", mode="before")
    @classmethod
    def _val_non_normal_method(cls, v: Any) -> str:
        s = coerce_single_str(v) or "percentile"
        if s == "zScore":
            return "nonConformance"
        return s

    @field_validator(
        "data_transformation_shift",
        "data_transformation_lambda",
        "historical_mean_value",
        "historical_std_dev_value",
        "historical_shape_value",
        "historical_location_value",
        "historical_scale_value",
        "historical_log_mean_value",
        "historical_log_std_dev_value",
        "historical_threshold_value",
        "lower_specification_limit_value",
        "target_value",
        "upper_specification_limit_value",
        "control_limits_number_of_sigmas",
        mode="before",
    )
    @classmethod
    def _val_float_fields(cls, v: Any) -> float:
        return coerce_float(v, 0.0)


# ---------------------------------------------------------------------------
# Pure Mathematical Primitives: Transformations (Box-Cox, Yeo-Johnson, Johnson)
# ---------------------------------------------------------------------------


def _within_process_valid(transformation: str) -> bool:
    """Within-subgroup capability is valid only for fixed-param or within-group transforms."""
    return transformation in ("none", "boxCox", "boxCoxAuto", "yeoJohnson")


def _box_cox_raw(x: np.ndarray, lam: float, shift: float = 0.0, continuity_adjustment: bool = True) -> np.ndarray:
    """Two-parameter Box-Cox transform (without sign flip for negative lambda)."""
    xs = np.asarray(x, dtype=np.float64) + float(shift)
    out = np.full_like(xs, np.nan, dtype=np.float64)
    valid = np.isfinite(xs) & (xs > 0.0)
    xv = xs[valid]
    if abs(lam) < 1e-12:
        out[valid] = np.log(xv)
    else:
        res = np.power(xv, lam)
        if continuity_adjustment:
            res = (res - 1.0) / lam
        out[valid] = res
    return out


def _box_cox_keep_order(y: np.ndarray, lam: float, continuity_adjustment: bool) -> np.ndarray:
    """Negate x^lambda when lambda < 0 and continuityAdjustment=False to preserve data/spec order."""
    if lam < 0.0 and not continuity_adjustment:
        return -y
    return y


def _power_transform(x: np.ndarray, lam: float, shift: float = 0.0) -> np.ndarray:
    """Scale-invariant Box-Cox power transform (Box & Cox 1964, p. 216)."""
    xs = np.asarray(x, dtype=np.float64) + float(shift)
    out = np.full_like(xs, np.nan, dtype=np.float64)
    valid = np.isfinite(xs) & (xs > 0.0)
    xv = xs[valid]
    if len(xv) == 0:
        return out
    log_gm = float(np.mean(np.log(xv)))
    gm = math.exp(log_gm)
    if abs(lam) < 1e-12:
        out[valid] = gm * np.log(xv)
    else:
        out[valid] = (np.power(xv, lam) - 1.0) / (lam * (gm ** (lam - 1.0)))
    return out


def _grouped_rss(y: np.ndarray, group_ids: np.ndarray | None) -> float:
    """Exact residual sum of squares of `lm(y ~ factor(group_ids))` (or `lm(y ~ 1)`)."""
    if group_ids is None:
        m = float(np.mean(y))
        return float(np.sum((y - m) ** 2))
    # Vectorized bincount over compact integer group codes 0..G-1
    counts = np.bincount(group_ids)
    sums = np.bincount(group_ids, weights=y)
    means = np.divide(sums, counts, out=np.zeros_like(sums, dtype=np.float64), where=counts > 0)
    resid = y - means[group_ids]
    return float(np.sum(resid * resid))


def _box_cox_auto_lambda(
    mat: np.ndarray,
    shift: float = 0.0,
    method: str = "loglik",
    lower: float = -5.0,
    upper: float = 5.0,
) -> float:
    """Estimate optimal Box-Cox lambda (exact mirror of `jaspBase::BoxCoxLambda`)."""
    n_rows, n_cols = mat.shape
    x_raw = mat.ravel()
    fin_mask = np.isfinite(x_raw)
    x_fin = x_raw[fin_mask]
    if len(x_fin) < 2:
        raise ValueError("Not enough valid observations to estimate Box-Cox lambda.")

    group_ids: np.ndarray | None = None
    if n_cols > 1:
        raw_groups = np.repeat(np.arange(n_rows, dtype=np.int64), n_cols)[fin_mask]
        _, inv = np.unique(raw_groups, return_inverse=True)
        group_ids = inv.astype(np.int64)

    xs_fin = x_fin + float(shift)
    sum_log_xs = float(np.sum(np.log(xs_fin)))
    n = len(x_fin)

    if method == "loglik":
        def obj_ll(lam: float) -> float:
            y = _box_cox_raw(x_fin, lam, shift=shift, continuity_adjustment=True)
            rss = _grouped_rss(y, group_ids)
            if rss <= 0.0 or not math.isfinite(rss):
                return 1e30
            sigma2 = rss / n
            return 0.5 * n * math.log(sigma2) - (lam - 1.0) * sum_log_xs

        res = optimize.minimize_scalar(obj_ll, bounds=(lower, upper), method="bounded", options={"xatol": 1e-10})
        return float(res.x)

    if method == "sd":
        def obj_sd(lam: float) -> float:
            y = _power_transform(x_fin, lam, shift=shift)
            rss = _grouped_rss(y, group_ids)
            return rss if math.isfinite(rss) else 1e30

        res = optimize.minimize_scalar(obj_sd, bounds=(lower, upper), method="bounded", options={"xatol": 1e-10})
        return float(res.x)

    # movingRange: lag w=2 average moving range of power-transformed data
    if len(x_raw) <= 2:
        raise ValueError("Not enough observations for moving-range Box-Cox lambda estimation.")

    def obj_mr(lam: float) -> float:
        y_all = _power_transform(x_raw, lam, shift=shift)
        # Mirror R: sum over i=2..n of abs(diff(range(y[i:(i-1)], na.rm=TRUE))) / (n - 1) / 1.128
        y0 = y_all[:-1]
        y1 = y_all[1:]
        both = np.isfinite(y0) & np.isfinite(y1)
        if not np.any(both):
            return 1e30
        mr = float(np.sum(np.abs(y1[both] - y0[both]))) / float(len(y_all) - 1)
        val = mr / 1.128
        return val if math.isfinite(val) else 1e30

    res = optimize.minimize_scalar(obj_mr, bounds=(lower, upper), method="bounded", options={"xatol": 1e-10})
    return float(res.x)


def _yeo_johnson_raw(x: np.ndarray, lam: float) -> np.ndarray:
    """Yeo & Johnson (2000) power transformation."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    pos = np.isfinite(arr) & (arr >= 0.0)
    neg = np.isfinite(arr) & (arr < 0.0)
    if np.any(pos):
        xp = arr[pos]
        if abs(lam) < 1e-12:
            out[pos] = np.log1p(xp)
        else:
            out[pos] = (np.power(xp + 1.0, lam) - 1.0) / lam
    if np.any(neg):
        xn = arr[neg]
        if abs(lam - 2.0) < 1e-12:
            out[neg] = -np.log1p(-xn)
        else:
            denom = 2.0 - lam
            out[neg] = -(np.power(-xn + 1.0, denom) - 1.0) / denom
    return out


def _yeo_johnson_auto_lambda(x_fin: np.ndarray, lower: float = -5.0, upper: float = 5.0) -> float:
    """Profile log-likelihood MLE for Yeo-Johnson lambda (mirrors `jaspBase::YeoJohnsonLambda`)."""
    n = len(x_fin)
    if n < 2:
        raise ValueError("Not enough valid observations to estimate Yeo-Johnson lambda.")
    jac_sum = float(np.sum(np.sign(x_fin) * np.log1p(np.abs(x_fin))))

    def neg_ll(lam: float) -> float:
        y = _yeo_johnson_raw(x_fin, lam)
        if not np.all(np.isfinite(y)):
            return 1e30
        m = float(np.mean(y))
        s2 = float(np.mean((y - m) ** 2))
        if s2 <= 0.0 or not math.isfinite(s2):
            return 1e30
        ll_norm = -0.5 * n * (math.log(2.0 * math.pi * s2) + 1.0)
        ll_jac = (lam - 1.0) * jac_sum
        val = -(ll_norm + ll_jac)
        return val if math.isfinite(val) else 1e30

    res = optimize.minimize_scalar(neg_ll, bounds=(lower, upper), method="bounded", options={"xatol": 1e-10})
    return float(res.x)


def _johnson_qtls(arr: np.ndarray, z: float) -> dict[str, float] | None:
    probs = stats.norm.cdf([-3.0 * z, -z, z, 3.0 * z])
    q1, q2, q3, q4 = np.quantile(arr, probs)
    xl = float(q2 - q1)
    xm = float(q3 - q2)
    xu = float(q4 - q3)
    if xm <= 0.0 or xl <= 0.0 or xu <= 0.0:
        return None
    return {
        "xl": xl,
        "xm": xm,
        "xu": xu,
        "QR": (xu * xl) / (xm * xm),
        "z": float(z),
        "x2": float(q2),
        "x3": float(q3),
    }


def _johnson_sb(arr: np.ndarray, q: dict[str, float]) -> dict[str, Any] | None:
    r_u = q["xm"] / q["xu"]
    r_l = q["xm"] / q["xl"]
    prod = (1.0 + r_u) * (1.0 + r_l)
    denom = (q["xm"] ** 2) / (q["xl"] * q["xu"]) - 1.0
    if prod <= 4.0 or abs(denom) < 1e-15:
        return None
    acosh_arg = 0.5 * math.sqrt(prod)
    if acosh_arg <= 1.0:
        return None
    eta = q["z"] / math.acosh(acosh_arg)
    gamma = eta * math.asinh((r_l - r_u) * math.sqrt(prod - 4.0) / (2.0 * denom))
    inner = (prod - 2.0) ** 2 - 4.0
    if inner <= 0.0:
        return None
    lam = q["xm"] * math.sqrt(inner) / denom
    eps = 0.5 * (q["x2"] + q["x3"] - lam + q["xm"] * (r_l - r_u) / denom)
    if not all(math.isfinite(v) for v in (eta, gamma, lam, eps)) or eta <= 0.0 or lam <= 0.0:
        return None
    if bool(np.all(arr > eps)) and bool(np.all(arr < eps + lam)):
        y = gamma + eta * np.log((arr - eps) / (lam + eps - arr))
        if np.all(np.isfinite(y)):
            return {
                "y": y,
                "params": {"eta": eta, "gamma": gamma, "lambda": lam, "epsilon": eps, "z": q["z"]},
                "type": "sb",
            }
    return None


def _johnson_su(arr: np.ndarray, q: dict[str, float]) -> dict[str, Any] | None:
    r_u = q["xu"] / q["xm"]
    r_l = q["xl"] / q["xm"]
    acosh_arg = 0.5 * (r_u + r_l)
    prod = r_u * r_l
    if acosh_arg <= 1.0 or prod <= 1.0 or (r_u + r_l - 2.0) <= 0.0 or (r_u + r_l + 2.0) <= 0.0:
        return None
    eta = 2.0 * q["z"] / math.acosh(acosh_arg)
    gamma = eta * math.asinh((r_l - r_u) / (2.0 * math.sqrt(prod - 1.0)))
    lam = 2.0 * q["xm"] * math.sqrt(prod - 1.0) / (r_u + r_l - 2.0) / math.sqrt(r_u + r_l + 2.0)
    eps = 0.5 * (q["x2"] + q["x3"] + q["xm"] * (r_l - r_u) / (r_u + r_l - 2.0))
    if not all(math.isfinite(v) for v in (eta, gamma, lam, eps)) or eta <= 0.0 or lam <= 0.0:
        return None
    y = gamma + eta * np.arcsinh((arr - eps) / lam)
    if np.all(np.isfinite(y)):
        return {
            "y": y,
            "params": {"eta": eta, "gamma": gamma, "lambda": lam, "epsilon": eps, "z": q["z"]},
            "type": "su",
        }
    return None


def _johnson_sl(arr: np.ndarray, q: dict[str, float]) -> dict[str, Any] | None:
    r_u = q["xu"] / q["xm"]
    if r_u <= 1.0:
        return None
    eta = 2.0 * q["z"] / math.log(r_u)
    gamma = eta * math.log((r_u - 1.0) / math.sqrt(q["xu"] * q["xm"]))
    eps = 0.5 * (q["x2"] + q["x3"] - q["xm"] * (r_u + 1.0) / (r_u - 1.0))
    if not all(math.isfinite(v) for v in (eta, gamma, eps)) or eta <= 0.0:
        return None
    if bool(np.all(arr > eps)):
        y = gamma + eta * np.log(arr - eps)
        if np.all(np.isfinite(y)):
            return {
                "y": y,
                "params": {"eta": eta, "gamma": gamma, "lambda": float("nan"), "epsilon": eps, "z": q["z"]},
                "type": "sl",
            }
    return None


def _johnson_eval_z(z: float, arr: np.ndarray) -> tuple[float, dict[str, Any] | None]:
    q = _johnson_qtls(arr, z)
    if q is None:
        return -1e9, None
    cands = ("sl", "sb") if q["QR"] < 1.0 else ("sl", "su")
    best_w = -1e9
    best_res: dict[str, Any] | None = None
    for t in cands:
        fn = _johnson_sl if t == "sl" else (_johnson_sb if t == "sb" else _johnson_su)
        res = fn(arr, q)
        if res is None:
            continue
        w = float(stats.shapiro(res["y"]).statistic)
        if math.isfinite(w) and w > best_w:
            best_w = w
            best_res = res
    return best_w, best_res


def _johnson_fit(x_fin: np.ndarray, lower: float = 0.25, upper: float = 1.25) -> dict[str, Any]:
    """Slifker & Shapiro (1980) / Chou, Polansky & Mason (1998) Johnson transform (exact mirror of `jaspBase::Johnson`)."""
    if len(x_fin) < 4:
        raise ValueError("Johnson transformation requires at least 4 valid observations.")
    # R's stats::optimise default tol = .Machine$double.eps^0.25 ~= 1.2207e-4
    res_opt = optimize.minimize_scalar(
        lambda z: -_johnson_eval_z(z, x_fin)[0],
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1.2207e-4},
    )
    w_opt, best = _johnson_eval_z(float(res_opt.x), x_fin)
    if best is None or w_opt <= -1e8:
        # Fallback: scan original Chou et al. (1998) 101-point grid [0.25, 1.25]
        best_w = -1e9
        best = None
        for z in np.linspace(lower, upper, 101):
            w_g, cand = _johnson_eval_z(float(z), x_fin)
            if cand is not None and w_g > best_w:
                best_w = w_g
                best = cand
                w_opt = w_g
    if best is None:
        raise ValueError("Could not find a valid Johnson transformation for the data.")
    return {
        "y_fin": best["y"],
        "type": best["type"],
        "params": best["params"],
        "w": w_opt,
        "z": best["params"]["z"],
    }


def _apply_johnson(x: np.ndarray, j_type: str, params: dict[str, float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    xv = arr[fin]
    eta = params["eta"]
    gamma = params["gamma"]
    eps = params["epsilon"]
    if j_type == "sb":
        lam = params["lambda"]
        out[fin] = gamma + eta * np.log((xv - eps) / (lam + eps - xv))
    elif j_type == "sl":
        out[fin] = gamma + eta * np.log(xv - eps)
    else:  # su
        lam = params["lambda"]
        out[fin] = gamma + eta * np.arcsinh((xv - eps) / lam)
    return out


def _transform_specs(
    transformation: str,
    shift: float,
    manual_lambda: float,
    continuity_adjustment: bool,
    parameters: dict[str, Any],
    *,
    has_lsl: bool,
    lsl: float,
    has_usl: bool,
    usl: float,
    has_target: bool,
    target: float,
) -> dict[str, float]:
    """Transform LSL, USL, and Target with domain bound checks (mirrors `.qcTransformSpecs`)."""
    active: list[tuple[str, float]] = []
    if has_lsl:
        active.append(("lsl", float(lsl)))
    if has_usl:
        active.append(("usl", float(usl)))
    if has_target:
        active.append(("target", float(target)))
    if not active or transformation == "none":
        return {"lsl": float(lsl), "usl": float(usl), "target": float(target)}

    vals = np.array([v for _, v in active], dtype=np.float64)

    if transformation in ("boxCox", "boxCoxAuto"):
        lam = manual_lambda if transformation == "boxCox" else float(parameters["lambda"])
        if bool(np.any(vals + shift <= 0.0)):
            raise ValueError(
                "Some specification limits or target value are outside of the support of the Box-Cox transform. "
                f"The lower bound of the Box-Cox transform is -shift ({-shift:g})."
            )
        t_vals = _box_cox_keep_order(
            _box_cox_raw(vals, lam, shift=shift, continuity_adjustment=continuity_adjustment),
            lam=lam,
            continuity_adjustment=continuity_adjustment,
        )
    elif transformation in ("yeoJohnson", "yeoJohnsonAuto"):
        lam = manual_lambda if transformation == "yeoJohnson" else float(parameters["lambda"])
        t_vals = _yeo_johnson_raw(vals, lam)
    elif transformation == "johnson":
        j_type = str(parameters["type"])
        j_params = parameters["params"]
        if j_type == "sb":
            lo_b = float(j_params["epsilon"])
            hi_b = float(j_params["epsilon"]) + float(j_params["lambda"])
            if bool(np.any(vals <= lo_b)) or bool(np.any(vals >= hi_b)):
                raise ValueError(
                    "Some specification limits or target value are outside of the support of the Johnson (SB) "
                    f"transform. The bounds of the transform were identified to be between {lo_b:.6f} and {hi_b:.6f}."
                )
        elif j_type == "sl":
            lo_b = float(j_params["epsilon"])
            if bool(np.any(vals <= lo_b)):
                raise ValueError(
                    "Some specification limits or target value are outside of the support of the Johnson (SL) "
                    f"transform. The lower bound of the transform was identified as {lo_b:.6f}."
                )
        t_vals = _apply_johnson(vals, j_type, j_params)
    else:
        t_vals = vals

    result = {"lsl": float(lsl), "usl": float(usl), "target": float(target)}
    for (name, _), tv in zip(active, t_vals):
        result[name] = float(tv)
    return result


# ---------------------------------------------------------------------------
# Exact Distribution Evaluation (PDF, CDF, SF, PPF, Log-CDF, Log-SF) for all 9
# ---------------------------------------------------------------------------


def _softplus(u: np.ndarray | float) -> Any:
    """Numerically stable log(1 + exp(u)) avoiding overflow."""
    arr = np.asarray(u, dtype=np.float64)
    return np.maximum(arr, 0.0) + np.log1p(np.exp(-np.abs(arr)))


def _dist_cdf_sf_scalar(dist: str, q: float, params: dict[str, float]) -> tuple[float, float]:
    """Return exact (P(X <= q), P(X > q)) without catastrophic cancellation in far tails."""
    beta = params.get("beta", float("nan"))
    theta = params.get("theta", float("nan"))
    th = params.get("threshold", 0.0)

    if dist == "normal":
        z = (q - beta) / theta
        return float(stats.norm.cdf(z)), float(stats.norm.sf(z))
    if dist == "lognormal":
        if q <= 0.0:
            return 0.0, 1.0
        z = (math.log(q) - beta) / theta
        return float(stats.norm.cdf(z)), float(stats.norm.sf(z))
    if dist == "3ParameterLognormal":
        shifted = q - th
        if shifted <= 0.0:
            return 0.0, 1.0
        z = (math.log(shifted) - beta) / theta
        return float(stats.norm.cdf(z)), float(stats.norm.sf(z))
    if dist == "weibull":
        if q <= 0.0:
            return 0.0, 1.0
        z_sh = (q / theta) ** beta
        return float(-math.expm1(-z_sh)), float(math.exp(-z_sh))
    if dist == "3ParameterWeibull":
        shifted = q - th
        if shifted <= 0.0:
            return 0.0, 1.0
        z_sh = (shifted / theta) ** beta
        return float(-math.expm1(-z_sh)), float(math.exp(-z_sh))
    if dist == "gamma":
        if q <= 0.0:
            return 0.0, 1.0
        return float(stats.gamma.cdf(q, a=beta, scale=theta)), float(stats.gamma.sf(q, a=beta, scale=theta))
    if dist == "exponential":
        if q <= 0.0:
            return 0.0, 1.0
        u = q / theta
        return float(-math.expm1(-u)), float(math.exp(-u))
    if dist == "logistic":
        u = (q - beta) / theta
        return float(special.expit(u)), float(special.expit(-u))
    if dist == "loglogistic":
        if q <= 0.0:
            return 0.0, 1.0
        # log(X) ~ Logistic(location=beta, scale=theta)
        u = (math.log(q) - beta) / theta
        return float(special.expit(u)), float(special.expit(-u))
    raise ValueError(f"Unknown distribution: {dist}")


def _dist_logcdf_logsf_array(dist: str, x: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized (log F(x), log S(x)) for accurate Anderson-Darling statistic."""
    arr = np.asarray(x, dtype=np.float64)
    beta = params.get("beta", float("nan"))
    theta = params.get("theta", float("nan"))
    th = params.get("threshold", 0.0)

    if dist == "normal":
        z = (arr - beta) / theta
        return stats.norm.logcdf(z), stats.norm.logsf(z)
    if dist == "lognormal":
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(np.maximum(arr, 1e-300)) - beta) / theta
        return stats.norm.logcdf(z), stats.norm.logsf(z)
    if dist == "3ParameterLognormal":
        shifted = np.maximum(arr - th, 1e-300)
        z = (np.log(shifted) - beta) / theta
        return stats.norm.logcdf(z), stats.norm.logsf(z)
    if dist == "weibull":
        z_sh = np.power(np.maximum(arr, 1e-300) / theta, beta)
        # log(1 - exp(-z_sh)) = log(-expm1(-z_sh))
        log_cdf = np.where(z_sh > 1e-12, np.log1p(-np.exp(-z_sh)), np.log(np.maximum(z_sh, 1e-300)))
        log_sf = -z_sh
        return log_cdf, log_sf
    if dist == "3ParameterWeibull":
        shifted = np.maximum(arr - th, 1e-300)
        z_sh = np.power(shifted / theta, beta)
        log_cdf = np.where(z_sh > 1e-12, np.log1p(-np.exp(-z_sh)), np.log(np.maximum(z_sh, 1e-300)))
        log_sf = -z_sh
        return log_cdf, log_sf
    if dist == "gamma":
        return stats.gamma.logcdf(arr, a=beta, scale=theta), stats.gamma.logsf(arr, a=beta, scale=theta)
    if dist == "exponential":
        u = np.maximum(arr, 0.0) / theta
        log_cdf = np.where(u > 1e-12, np.log1p(-np.exp(-u)), np.log(np.maximum(u, 1e-300)))
        log_sf = -u
        return log_cdf, log_sf
    if dist == "logistic":
        u = (arr - beta) / theta
        return -_softplus(-u), -_softplus(u)
    if dist == "loglogistic":
        u = (np.log(np.maximum(arr, 1e-300)) - beta) / theta
        return -_softplus(-u), -_softplus(u)
    raise ValueError(f"Unknown distribution: {dist}")


def _dist_ppf(dist: str, p: float | np.ndarray, params: dict[str, float]) -> Any:
    """Quantile function Q(p) for all 9 distributions."""
    beta = params.get("beta", float("nan"))
    theta = params.get("theta", float("nan"))
    th = params.get("threshold", 0.0)

    if dist == "normal":
        return beta + theta * stats.norm.ppf(p)
    if dist == "lognormal":
        return np.exp(beta + theta * stats.norm.ppf(p))
    if dist == "3ParameterLognormal":
        return th + np.exp(beta + theta * stats.norm.ppf(p))
    if dist == "weibull":
        return theta * np.power(-np.log1p(-np.asarray(p, dtype=np.float64)), 1.0 / beta)
    if dist == "3ParameterWeibull":
        return th + theta * np.power(-np.log1p(-np.asarray(p, dtype=np.float64)), 1.0 / beta)
    if dist == "gamma":
        return stats.gamma.ppf(p, a=beta, scale=theta)
    if dist == "exponential":
        return -theta * np.log1p(-np.asarray(p, dtype=np.float64))
    if dist == "logistic":
        p_arr = np.asarray(p, dtype=np.float64)
        return beta + theta * np.log(p_arr / (1.0 - p_arr))
    if dist == "loglogistic":
        p_arr = np.asarray(p, dtype=np.float64)
        return np.exp(beta + theta * np.log(p_arr / (1.0 - p_arr)))
    raise ValueError(f"Unknown distribution: {dist}")


def _dist_pdf(dist: str, x: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Density function f(x) over grid `x` for all 9 distributions."""
    arr = np.asarray(x, dtype=np.float64)
    beta = params.get("beta", float("nan"))
    theta = params.get("theta", float("nan"))
    th = params.get("threshold", 0.0)

    if dist == "normal":
        return stats.norm.pdf(arr, loc=beta, scale=theta)
    if dist == "lognormal":
        out = np.zeros_like(arr, dtype=np.float64)
        pos = arr > 0.0
        if np.any(pos):
            out[pos] = stats.lognorm.pdf(arr[pos], s=theta, scale=math.exp(beta))
        return out
    if dist == "3ParameterLognormal":
        out = np.zeros_like(arr, dtype=np.float64)
        pos = arr > th
        if np.any(pos):
            out[pos] = stats.lognorm.pdf(arr[pos] - th, s=theta, scale=math.exp(beta))
        return out
    if dist == "weibull":
        out = np.zeros_like(arr, dtype=np.float64)
        pos = arr > 0.0
        if np.any(pos):
            out[pos] = stats.weibull_min.pdf(arr[pos], c=beta, scale=theta)
        return out
    if dist == "3ParameterWeibull":
        out = np.zeros_like(arr, dtype=np.float64)
        pos = arr > th
        if np.any(pos):
            out[pos] = stats.weibull_min.pdf(arr[pos] - th, c=beta, scale=theta)
        return out
    if dist == "gamma":
        out = np.zeros_like(arr, dtype=np.float64)
        pos = arr > 0.0
        if np.any(pos):
            out[pos] = stats.gamma.pdf(arr[pos], a=beta, scale=theta)
        return out
    if dist == "exponential":
        out = np.zeros_like(arr, dtype=np.float64)
        pos = arr >= 0.0
        if np.any(pos):
            out[pos] = stats.expon.pdf(arr[pos], scale=theta)
        return out
    if dist == "logistic":
        return stats.logistic.pdf(arr, loc=beta, scale=theta)
    if dist == "loglogistic":
        # log(X) ~ Logistic(beta, theta) => f_X(x) = f_Logis(log x) / x
        out = np.zeros_like(arr, dtype=np.float64)
        pos = arr > 0.0
        if np.any(pos):
            xp = arr[pos]
            u = (np.log(xp) - beta) / theta
            au = np.abs(u)
            e_neg = np.exp(-au)
            out[pos] = e_neg / (theta * xp * ((1.0 + e_neg) ** 2))
        return out
    raise ValueError(f"Unknown distribution: {dist}")


def _normal_quantile_from_tails(p_below: float, p_above: float) -> float:
    """Exact mirror of `.pcNormalQuantileFromTails`: use smaller tail to keep far-tail z finite."""
    if p_above < p_below:
        return float(stats.norm.isf(p_above))
    return float(stats.norm.ppf(p_below))


def _fit_domain_error(dist: str, vals: np.ndarray) -> str | None:
    """Mirror `.qcFitDomainError` from `commonQualityControl.R`."""
    fin = vals[np.isfinite(vals)]
    if dist in ("weibull", "lognormal", "gamma", "loglogistic") and bool(np.any(fin <= 0.0)):
        return (
            f"The parameters could not be estimated. The {dist} distribution requires all measurements "
            "to be greater than zero. Consider a transformation that yields positive measurements."
        )
    if dist == "exponential" and bool(np.any(fin < 0.0)):
        return "Dataset contains negative numbers. Not compatible with the selected distribution."
    return None


def _build_fix_arg(distribution: str, opts: ProcessCapabilityStudiesOptions) -> dict[str, float]:
    """Exact mirror of `.buildFixArg(distribution, options)` in `processCapabilityStudies.R`."""
    fix: dict[str, float] = {}
    if distribution in ("weibull", "3ParameterWeibull", "gamma") and opts.historical_shape:
        fix["shape"] = float(opts.historical_shape_value)
    if distribution == "loglogistic":
        if opts.historical_scale:
            fix["shape"] = 1.0 / float(opts.historical_scale_value)
        if opts.historical_location:
            fix["scale"] = float(opts.historical_location_value)
    if distribution in ("weibull", "3ParameterWeibull", "logistic") and opts.historical_scale:
        fix["scale"] = float(opts.historical_scale_value)
    if distribution in ("gamma", "exponential") and opts.historical_scale:
        fix["rate"] = 1.0 / float(opts.historical_scale_value)
    if distribution == "logistic" and opts.historical_location:
        fix["location"] = float(opts.historical_location_value)
    if distribution in ("lognormal", "3ParameterLognormal"):
        if opts.historical_log_mean:
            fix["meanlog"] = float(opts.historical_log_mean_value)
        if opts.historical_log_std_dev:
            fix["sdlog"] = float(opts.historical_log_std_dev_value)
    if distribution == "3ParameterLognormal" and opts.historical_threshold:
        fix["threshold"] = float(opts.historical_threshold_value)
    if distribution == "3ParameterWeibull" and opts.historical_threshold:
        fix["thres"] = float(opts.historical_threshold_value)
    return fix


# ---------------------------------------------------------------------------
# Anderson-Darling Test & Probability Plot Primitives (all 9 distributions)
# ---------------------------------------------------------------------------


def _rank_probabilities(x_sorted: np.ndarray, method: str) -> np.ndarray:
    """Mirror `.qcPpMedian`, `.qcPpMean`, `.qcPpKmModif`, `.qcPpKm` (average ties)."""
    n = len(x_sorted)
    ranks = stats.rankdata(x_sorted, method="average")
    if method == "bernard":
        return (ranks - 0.3) / (n + 0.4)
    if method == "herdJohnson":
        return ranks / (n + 1.0)
    if method == "hazen":
        return (ranks - 0.5) / float(n)
    if method == "kaplanMeier":
        p = ranks / float(n)
        is_largest = p >= 1.0
        if np.any(is_largest):
            p_prior = float(np.max(p[~is_largest])) if np.any(~is_largest) else 0.0
            p[is_largest] = p_prior + 0.9 * (1.0 - p_prior)
        return p
    return (ranks - 0.3) / (n + 0.4)


def _anderson_darling_stat(x_sorted: np.ndarray, dist: str, params: dict[str, float]) -> float:
    """Anderson-Darling A^2 statistic matching `goftest::ad.test`."""
    n = len(x_sorted)
    if n < 2:
        return float("nan")
    log_u, log_1m_u = _dist_logcdf_logsf_array(dist, x_sorted, params)
    # Reverse log(1 - F(x)) to pair i with n + 1 - i
    idx = np.arange(1, n + 1, dtype=np.float64)
    term = (2.0 * idx - 1.0) * (log_u + log_1m_u[::-1])
    ad = float(-n - np.mean(term))
    return max(0.0, ad) if math.isfinite(ad) else float("inf")


def _ad_pvalue_normal(ad: float, n: int) -> float:
    """Exact D'Agostino & Stephens (1986, Table 4.9) p-value (mirrors `.qcAndersonDarlingPValueNormal`)."""
    if not math.isfinite(ad):
        return 3.7e-24
    ad_star = ad * (1.0 + 0.75 / n + 2.25 / (n * n))
    if ad_star >= 10.0:
        return 3.7e-24
    if ad_star >= 0.6:
        return float(math.exp(1.2937 - 5.709 * ad_star + 0.0186 * (ad_star ** 2)))
    if ad_star > 0.34:
        return float(math.exp(0.9177 - 4.279 * ad_star - 1.38 * (ad_star ** 2)))
    if ad_star > 0.2:
        return float(1.0 - math.exp(-8.318 + 42.796 * ad_star - 59.938 * (ad_star ** 2)))
    return float(1.0 - math.exp(-13.436 + 101.14 * ad_star - 223.73 * (ad_star ** 2)))


def _log_linear_tail_pvalue(ad_star: float, levels: Sequence[float], points: Sequence[float]) -> float:
    """Log-linear interpolation/extrapolation across upper-tail table (matches `.qcAndersonDarlingPValueWeibull`)."""
    if not math.isfinite(ad_star):
        return 0.0
    pts = np.asarray(points, dtype=np.float64)
    lvls = np.asarray(levels, dtype=np.float64)
    # Equivalent to R's min(max(findInterval(ad_star, pts), 1), length(pts) - 1) -> 0-based seg in [0, len-2]
    idx = int(np.searchsorted(pts, ad_star, side="right")) - 1
    seg = min(max(idx, 0), len(pts) - 2)
    log_lvls = np.log(lvls)
    slope = (log_lvls[seg + 1] - log_lvls[seg]) / (pts[seg + 1] - pts[seg])
    val = math.exp(float(log_lvls[seg] + slope * (ad_star - pts[seg])))
    return float(min(1.0, max(0.0, val)))


def _ad_pvalue_weibull(ad: float, n: int) -> float:
    """Exact mirror of `.qcAndersonDarlingPValueWeibull(ad, n)`."""
    if not math.isfinite(ad):
        return 0.0
    levels = (0.9, 0.75, 0.5, 0.25, 0.10, 0.05, 0.025, 0.01, 0.005, 0.001)
    points = (0.206, 0.265, 0.356, 0.488, 0.651, 0.772, 0.893, 1.053, 1.174, 1.454)
    ad_star = ad * (1.0 + 0.2 / math.sqrt(float(n)))
    return _log_linear_tail_pvalue(ad_star, levels, points)


def _ad_pvalue_distribution(ad: float, n: int, dist: str, shape: float | None = None) -> float:
    """Anderson-Darling p-value for all 9 distributions (D'Agostino & Stephens 1986)."""
    if dist in ("normal", "lognormal", "3ParameterLognormal"):
        return _ad_pvalue_normal(ad, n)
    if dist in ("weibull", "3ParameterWeibull"):
        return _ad_pvalue_weibull(ad, n)
    if dist == "exponential":
        # D'Agostino & Stephens (1986, Table 4.11) for exponential with unknown scale
        levels = (0.25, 0.15, 0.10, 0.05, 0.025, 0.01, 0.005, 0.0025)
        points = (0.736, 0.916, 1.062, 1.321, 1.591, 1.959, 2.244, 2.534)
        ad_star = ad * (1.0 + 0.6 / float(n))
        return _log_linear_tail_pvalue(ad_star, levels, points)
    if dist in ("logistic", "loglogistic"):
        # D'Agostino & Stephens (1986, Table 4.22) for logistic with unknown location & scale
        levels = (0.25, 0.10, 0.05, 0.025, 0.01, 0.005)
        points = (0.426, 0.563, 0.660, 0.769, 0.906, 1.010)
        ad_star = ad * (1.0 + 0.25 / float(n))
        return _log_linear_tail_pvalue(ad_star, levels, points)
    if dist == "gamma":
        # D'Agostino & Stephens (1986, Table 4.21): interpolate critical points in 1/shape between m=1 and m=inf
        levels = (0.25, 0.10, 0.05, 0.025, 0.01, 0.005)
        pts_m1 = np.array([0.486, 0.657, 0.786, 0.917, 1.092, 1.227], dtype=np.float64)
        pts_inf = np.array([0.470, 0.631, 0.752, 0.873, 1.035, 1.159], dtype=np.float64)
        w = min(1.0, max(0.0, 1.0 / float(shape))) if (shape is not None and shape > 0.0) else 0.0
        pts = pts_inf + w * (pts_m1 - pts_inf)
        ad_star = ad * (1.0 + 0.6 / float(n) * w + (0.75 / float(n) + 2.25 / float(n * n)) * (1.0 - w))
        return _log_linear_tail_pvalue(ad_star, levels, pts.tolist())
    return _ad_pvalue_normal(ad, n)


def _weibull_observed_varcov(data: np.ndarray, shape: float, scale: float) -> np.ndarray | None:
    """Exact mirror of `.qcWeibullObservedVarcov(data, shape, scale)` with correlation-form inversion."""
    n = len(data)
    if n < 2 or not (math.isfinite(shape) and shape > 0.0 and math.isfinite(scale) and scale > 0.0):
        return None
    if bool(np.any(data <= 0.0)):
        return None
    z = data / scale
    with np.errstate(over="ignore", invalid="ignore"):
        z_sh = np.power(z, shape)
        lz = np.log(z)
        i11 = n / (shape ** 2) + float(np.sum(z_sh * (lz ** 2)))
        i12 = (n - float(np.sum(z_sh)) - shape * float(np.sum(z_sh * lz))) / scale
        i22 = shape * ((shape + 1.0) * float(np.sum(z_sh)) - n) / (scale * scale)
    if not (math.isfinite(i11) and math.isfinite(i12) and math.isfinite(i22)):
        return None
    if i11 <= 0.0 or i22 <= 0.0:
        return None
    inv_sd1 = 1.0 / math.sqrt(i11)
    inv_sd2 = 1.0 / math.sqrt(i22)
    corr = i12 * inv_sd1 * inv_sd2
    if not math.isfinite(corr) or abs(corr) >= 1.0:
        return None
    det_corr = 1.0 - corr * corr
    v11 = (inv_sd1 * inv_sd1) / det_corr
    v22 = (inv_sd2 * inv_sd2) / det_corr
    v12 = (-corr * inv_sd1 * inv_sd2) / det_corr
    return np.array([[v11, v12], [v12, v22]], dtype=np.float64)


def _logistic_observed_varcov(data: np.ndarray, loc: float, scale: float) -> np.ndarray | None:
    """Closed-form inverse observed information matrix for Logistic(loc, scale)."""
    n = len(data)
    if n < 2 or not (math.isfinite(loc) and math.isfinite(scale) and scale > 0.0):
        return None
    u = (data - loc) / scale
    s = special.expit(u)
    w = 2.0 * s * (1.0 - s)  # sech^2(u/2) / 2
    # Neg log-lik = n*log(scale) + sum(u + 2*log(1+exp(-u)))
    # d2/dloc^2 = sum(w) / scale^2
    # d2/dloc dscale = sum(1 - 2*s + u*w) / scale^2  (exact: d/dloc = -(1-2s)/sc -> d/dsc = (1-2s)/sc^2 + u*w/sc^2)
    # d2/dscale^2 = (-n + 2*sum(u*(2*s - 1)) + sum(u^2 * w)) / scale^2
    i11 = float(np.sum(w)) / (scale * scale)
    i12 = float(np.sum((1.0 - 2.0 * s) + u * w)) / (scale * scale)
    i22 = float(-n + 2.0 * np.sum(u * (2.0 * s - 1.0)) + np.sum((u * u) * w)) / (scale * scale)
    if not (math.isfinite(i11) and math.isfinite(i12) and math.isfinite(i22)) or i11 <= 0.0 or i22 <= 0.0:
        return None
    inv1 = 1.0 / math.sqrt(i11)
    inv2 = 1.0 / math.sqrt(i22)
    corr = i12 * inv1 * inv2
    if not math.isfinite(corr) or abs(corr) >= 1.0:
        return None
    det = 1.0 - corr * corr
    return np.array(
        [[inv1 * inv1 / det, -corr * inv1 * inv2 / det], [-corr * inv1 * inv2 / det, inv2 * inv2 / det]],
        dtype=np.float64,
    )


def _gamma_observed_varcov(n: int, shape: float, scale: float) -> np.ndarray | None:
    """Closed-form inverse expected/observed Fisher information for Gamma(shape, scale) at MLE."""
    if n < 2 or not (math.isfinite(shape) and shape > 0.0 and math.isfinite(scale) and scale > 0.0):
        return None
    trig = float(special.polygamma(1, shape))
    i11 = n * trig
    i12 = n / scale
    i22 = n * shape / (scale * scale)
    if not (math.isfinite(i11) and math.isfinite(i12) and math.isfinite(i22)) or i11 <= 0.0 or i22 <= 0.0:
        return None
    inv1 = 1.0 / math.sqrt(i11)
    inv2 = 1.0 / math.sqrt(i22)
    corr = i12 * inv1 * inv2
    if not math.isfinite(corr) or abs(corr) >= 1.0:
        return None
    det = 1.0 - corr * corr
    return np.array(
        [[inv1 * inv1 / det, -corr * inv1 * inv2 / det], [-corr * inv1 * inv2 / det, inv2 * inv2 / det]],
        dtype=np.float64,
    )


def _prob_y_transform(p: np.ndarray, dist: str, shape: float | None = None) -> np.ndarray:
    """Linearizing probability axis transform for each distribution."""
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    if dist in ("normal", "lognormal", "3ParameterLognormal"):
        return stats.norm.ppf(p_arr)
    if dist in ("weibull", "3ParameterWeibull"):
        return np.log(-np.log1p(-p_arr))
    if dist == "exponential":
        return -np.log1p(-p_arr)
    if dist in ("logistic", "loglogistic"):
        return np.log(p_arr / (1.0 - p_arr))
    if dist == "gamma":
        sh = float(shape) if (shape is not None and shape > 0.0) else 1.0
        return stats.gamma.ppf(p_arr, a=sh, scale=1.0)
    return stats.norm.ppf(p_arr)


# ---------------------------------------------------------------------------
# Pretty Breaks, Log Axis Breaks & Capability Axis Compression
# ---------------------------------------------------------------------------


def _pretty_breaks(vmin: float, vmax: float, n: int = 5) -> np.ndarray:
    """Clean R-style pretty axis breaks covering [vmin, vmax]."""
    if not (math.isfinite(vmin) and math.isfinite(vmax)):
        return np.array([0.0, 1.0])
    if vmax <= vmin:
        span = abs(vmin) * 0.1 if vmin != 0.0 else 1.0
        vmin -= span
        vmax += span
    raw_step = (vmax - vmin) / max(1, n)
    exp = math.floor(math.log10(raw_step))
    frac = raw_step / (10.0 ** exp)
    if frac <= 1.5:
        nice_frac = 1.0
    elif frac <= 3.0:
        nice_frac = 2.0
    elif frac <= 7.0:
        nice_frac = 5.0
    else:
        nice_frac = 10.0
    step = nice_frac * (10.0 ** exp)
    lo = math.floor(vmin / step + 1e-10) * step
    hi = math.ceil(vmax / step - 1e-10) * step
    count = int(round((hi - lo) / step)) + 1
    if count > 200 or count < 2:
        return np.linspace(vmin, vmax, max(2, n + 1))
    return lo + np.arange(count, dtype=np.float64) * step


def _probability_tick_labels(values: Sequence[float], decimals: int = 3) -> list[str]:
    """Mirror `.qcProbabilityTickLabels(values, decimals)`."""
    vals = [float(v) for v in values]
    labels = [control_chart_label_value(v, decimals) for v in vals]
    seen_vals: dict[float, str] = {}
    dup = False
    for v, lbl in zip(vals, labels):
        if v not in seen_vals:
            if lbl in seen_vals.values():
                dup = True
                break
            seen_vals[v] = lbl
    if not dup:
        return labels
    for digits in range(4, 18):
        labels = [f"{v:.{digits}g}" for v in vals]
        distinct_labels = {v: lbl for v, lbl in zip(vals, labels)}
        if len(set(distinct_labels.values())) == len(distinct_labels):
            break
    return labels


def _log_axis_breaks(values: np.ndarray) -> np.ndarray:
    """Mirror `.qcLogAxisBreaks(values)` for measurement-scale ticks on a log axis."""
    pos = values[np.isfinite(values) & (values > 0.0)]
    if len(pos) == 0:
        return np.array([1.0, 10.0])
    lo_r = float(np.min(pos)) * (1.0 + 1e-9)
    hi_r = float(np.max(pos)) * (1.0 - 1e-9)
    if hi_r <= lo_r:
        lo_r = float(np.min(pos)) * 0.9
        hi_r = float(np.max(pos)) * 1.1
    d_min = int(math.floor(math.log10(lo_r))) - 1
    d_max = int(math.ceil(math.log10(hi_r)))
    decades = np.arange(d_min, d_max + 1, dtype=np.float64)
    candidates = np.sort(np.outer(np.array([1.0, 2.0, 5.0]), 10.0 ** decades).ravel())
    if hi_r / lo_r <= 10.0:
        br = _pretty_breaks(lo_r, hi_r, n=5)
        br = br[br > 0.0]
        if len(br) == 0 or float(np.min(br)) > lo_r:
            below = candidates[candidates <= lo_r]
            if len(below) > 0:
                br = np.concatenate([[float(below[-1])], br])
        return br
    below = candidates[candidates <= lo_r]
    above = candidates[candidates >= hi_r]
    c_lo = float(below[-1]) if len(below) > 0 else float(candidates[0])
    c_hi = float(above[0]) if len(above) > 0 else float(candidates[-1])
    br = candidates[(candidates >= c_lo) & (candidates <= c_hi)]
    if len(br) > 8:
        dec = np.arange(int(math.floor(math.log10(lo_r))), int(math.ceil(math.log10(hi_r))) + 1, dtype=np.float64)
        br = 10.0 ** dec
        if len(br) > 8:
            br = br[::2]
        if len(br) > 0 and float(br[-1]) < hi_r:
            br = np.append(br, float(br[-1]) * 100.0)
    return br


def _probability_plot_x_axis(x_plot: np.ndarray, logarithmic: bool, decimals: int = 3) -> dict[str, Any]:
    """Mirror `.qcProbabilityPlotXAxis(x, logarithmic, decimals)`."""
    data_min = float(np.min(x_plot))
    data_max = float(np.max(x_plot))
    if logarithmic:
        breaks_meas = _log_axis_breaks(np.exp(x_plot))
        log_b = np.log(breaks_meas)
        margin = 0.15 * (data_max - data_min) + 1e-9
        inside = (log_b >= data_min - margin) & (log_b <= data_max + margin)
        if int(np.sum(inside)) >= 2:
            breaks_meas = breaks_meas[inside]
            log_b = log_b[inside]
        labels = _probability_tick_labels(breaks_meas.tolist(), decimals)
        lim_lo = min(float(np.min(log_b)), data_min)
        lim_hi = max(float(np.max(log_b)), data_max)
        char_w = (lim_hi - lim_lo) / 40.0 if lim_hi > lim_lo else 1.0
        keep = [0]
        for idx in range(1, len(breaks_meas)):
            last = keep[-1]
            if float(log_b[idx] - log_b[last]) >= char_w * ((len(labels[idx]) + len(labels[last])) / 2.0 + 1.0):
                keep.append(idx)
        return {
            "breaks": [float(log_b[i]) for i in keep],
            "labels": [labels[i] for i in keep],
            "limits": [lim_lo, lim_hi],
        }
    br = _pretty_breaks(data_min, data_max, n=5)
    labels = _probability_tick_labels(br.tolist(), decimals)
    if len(labels) > 4 and any(len(s) > 9 for s in labels):
        br = _pretty_breaks(data_min, data_max, n=3)
        labels = _probability_tick_labels(br.tolist(), decimals)
    return {
        "breaks": [float(v) for v in br],
        "labels": labels,
        "limits": [min(float(br[0]), data_min), max(float(br[-1]), data_max)],
    }


def _compute_histogram_bins(
    vals: np.ndarray,
    n_bins: int,
    closed: str = "left",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pre-binned histogram edges, counts, and densities honoring left/right closed intervals."""
    fin = vals[np.isfinite(vals)]
    n = len(fin)
    k = max(1, int(n_bins))
    vmin = float(np.min(fin))
    vmax = float(np.max(fin))
    if vmax <= vmin:
        half = max(abs(vmin) * 0.05, 0.5)
        edges = np.array([vmin - half, vmin + half], dtype=np.float64)
        counts = np.array([n], dtype=np.int64)
        dens = counts / (n * (edges[1] - edges[0]))
        return edges, counts, dens

    # Use R-style pretty bin breaks around n_bins
    edges = _pretty_breaks(vmin, vmax, n=k)
    if len(edges) < 2:
        edges = np.linspace(vmin, vmax, k + 1)
    # Ensure edges span all observations
    step = float(edges[1] - edges[0])
    while float(edges[0]) > vmin:
        edges = np.concatenate([[edges[0] - step], edges])
    while float(edges[-1]) < vmax:
        edges = np.concatenate([edges, [edges[-1] + step]])

    n_intervals = len(edges) - 1
    if closed == "right":
        # (a, b], first bin [a, b]
        idx = np.searchsorted(edges, fin, side="left") - 1
        idx = np.clip(idx, 0, n_intervals - 1)
    else:
        # [a, b), last bin [a, b]
        idx = np.searchsorted(edges, fin, side="right") - 1
        idx = np.clip(idx, 0, n_intervals - 1)
    counts = np.bincount(idx, minlength=n_intervals).astype(np.int64)
    widths = np.diff(edges)
    dens = counts.astype(np.float64) / (float(n) * widths)
    return edges, counts, dens


def _capability_axis_config(
    all_data: np.ndarray,
    x_limits: tuple[float, float],
    occupied_range: tuple[float, float],
    mode: str,
) -> dict[str, Any]:
    """Mirror `.qcCapabilityPlotAxisConfig` for `none`, `thin`, and `compress` x-axis modes."""
    lo, hi = float(x_limits[0]), float(x_limits[1])
    if mode != "compress":
        def _id(arr: np.ndarray) -> np.ndarray:
            return np.asarray(arr, dtype=np.float64)

        return {
            "transform": _id,
            "x_limits": (lo, hi),
            "curve_range": (lo, hi),
            "has_break": False,
            "break_markers": [],
            "tick_values": None,
            "tick_labels": None,
        }

    occ_lo, occ_hi = float(occupied_range[0]), float(occupied_range[1])
    occ_span = max(occ_hi - occ_lo, 1e-8)
    data_br = _pretty_breaks(float(np.min(all_data)), float(np.max(all_data)), n=5)
    diffs = np.diff(data_br)
    pos_diffs = diffs[diffs > 0]
    base_step = float(np.min(pos_diffs)) if len(pos_diffs) > 0 else occ_span / 4.0

    focus_pad = max(base_step * 1.5, occ_span * 0.12)
    f_lo = max(lo, occ_lo - focus_pad)
    f_hi = min(hi, occ_hi + focus_pad)
    if f_lo >= f_hi:
        f_lo, f_hi = occ_lo, occ_hi
    focus_span = max(f_hi - f_lo, 1e-8)

    left_gap = max(0.0, f_lo - lo)
    right_gap = max(0.0, hi - f_hi)
    compress_thresh = max(focus_span * 0.6, base_step * 3.0)
    compressed_gap = max(focus_span * 0.18, base_step * 1.5)
    compress_left = left_gap > compress_thresh
    compress_right = right_gap > compress_thresh
    left_disp = min(left_gap, compressed_gap) if compress_left else left_gap
    right_disp = min(right_gap, compressed_gap) if compress_right else right_gap

    def transform_x(x_in: np.ndarray | float) -> Any:
        is_scalar = np.ndim(x_in) == 0
        arr = np.atleast_1d(np.asarray(x_in, dtype=np.float64)).copy()
        out = arr.copy()
        if left_gap > 0.0:
            if compress_left:
                m_l = arr <= f_lo
                out[m_l] = lo + (arr[m_l] - lo) * (left_disp / left_gap)
            m_gt = arr > f_lo
            out[m_gt] = arr[m_gt] - left_gap + left_disp
        if right_gap > 0.0 and compress_right:
            m_r = arr >= f_hi
            out[m_r] = f_hi - left_gap + left_disp + (arr[m_r] - f_hi) * (right_disp / right_gap)
        return float(out[0]) if is_scalar else out

    has_break = compress_left or compress_right
    disp_lo = float(transform_x(lo))
    disp_hi = float(transform_x(hi))
    markers: list[float] = []
    if compress_left:
        markers.append(float(transform_x(f_lo)))
    if compress_right:
        markers.append(float(transform_x(f_hi)))

    # Clean tick positions & original-scale labels
    center_br = _pretty_breaks(occ_lo, occ_hi, n=5)
    center_br = center_br[(center_br > f_lo) & (center_br < f_hi)]
    if len(center_br) < 2:
        center_br = _pretty_breaks(occ_lo, occ_hi, n=4)
        center_br = center_br[(center_br >= f_lo) & (center_br <= f_hi)]
    orig_ticks = sorted(set([lo, hi, *[float(v) for v in center_br]]))
    disp_ticks = [float(transform_x(v)) for v in orig_ticks]
    tick_labels = _probability_tick_labels(orig_ticks, decimals=3)

    return {
        "transform": transform_x,
        "x_limits": (disp_lo, disp_hi),
        "curve_range": (f_lo, f_hi) if has_break else (lo, hi),
        "has_break": has_break,
        "break_markers": markers,
        "tick_values": disp_ticks if has_break else None,
        "tick_labels": tick_labels if has_break else None,
    }


# ---------------------------------------------------------------------------
# Within-SD & Degrees of Freedom Calculations
# ---------------------------------------------------------------------------


def _s_bar_df_factor(mean_subgroup_size: float) -> float:
    """Mirror `.qcSBarDfFactor(subgroupSize)`."""
    sizes = (2, 3, 4, 5, 6, 8, 10, 18, 65)
    factors = (0.88, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.0)
    n_floor = int(math.floor(mean_subgroup_size))
    idx = 0
    for i, s in enumerate(sizes):
        if n_floor >= s:
            idx = i
    return factors[idx]


def _within_sd_and_df(
    stage_mat: np.ndarray,
    sd_method_gt1: str,
    sd_method_eq1: str,
    mr_length: int,
    unbiasing: bool,
) -> tuple[float | None, float | None]:
    """Compute within-subgroup SD and its degrees of freedom for Cp/Cpk confidence intervals."""
    n_cols = stage_mat.shape[1]
    if n_cols < 2:
        x = stage_mat.ravel()
        w = max(2, int(mr_length))
        n = len(x)
        # Count complete windows of length w
        df_mr = 0
        if n >= w:
            for end in range(w, n + 1):
                if bool(np.all(np.isfinite(x[end - w : end]))):
                    df_mr += 1
        df_val: float | None = float(df_mr) if df_mr > 0 else None
        try:
            mr_info = moving_range_sigma(x, k=w)
            ranges = mr_info["ranges"]
            fin_ranges = ranges[np.isfinite(ranges)]
            if sd_method_eq1 == "medianMovingRange":
                d4 = _MEDIAN_RANGE_D4.get(w, d2_const(w))
                sdw = float(np.median(fin_ranges)) / d4 if len(fin_ranges) > 0 else float("nan")
            elif sd_method_eq1 == "msr":
                # Mean square successive differences: sqrt(mean(diff^2) / 2)
                diffs = x[1:] - x[:-1]
                fin_d = diffs[np.isfinite(diffs)]
                sdw = math.sqrt(float(np.mean(fin_d ** 2)) / 2.0) if len(fin_d) > 0 else float("nan")
            else:
                sdw = float(mr_info["sigma"])
        except QcDataError:
            return None, None
        return (sdw if math.isfinite(sdw) else None), df_val

    counts = np.sum(np.isfinite(stage_mat), axis=1)
    valid_sizes = counts[counts >= 2]
    if len(valid_sizes) == 0:
        return None, None
    sd_map = {"rBar": "r", "sBar": "s", "pooled": "pooled"}
    sd_type = sd_map.get(sd_method_gt1, "r")
    sdw = sd_xbar(stage_mat, sd_type=sd_type, unbiasing_constant_used=unbiasing)  # type: ignore[arg-type]
    df_raw = float(np.sum(valid_sizes - 1))
    if df_raw <= 0.0:
        return (sdw if math.isfinite(sdw) else None), None
    if sd_type == "r":
        df_eff = 0.9 * df_raw
    elif sd_type == "s":
        df_eff = _s_bar_df_factor(float(np.mean(valid_sizes))) * df_raw
    else:
        df_eff = df_raw
    return (sdw if math.isfinite(sdw) else None), (df_eff if df_eff > 0.0 else None)


# ---------------------------------------------------------------------------
# Cached `@jasp.step(cache="auto")` Compute Units
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _step_extract_and_reshape(
    view: jasp.DatasetView,
    wide_format: bool,
    meas_cols: tuple[str, ...],
    stage_col: str,
    subgroup_col: str,
    axis_label_col: str,
    subgroup_size_type: str,
    manual_subgroup_size: int,
    grouping_method: str,
) -> dict[str, Any]:
    """Extract, clean trailing empty rows, handle missing stages/subgroups, and reshape long->wide."""
    df = view.to_polars()
    notes: list[str] = []
    meas_unit = resolve_measurement_unit(view, df, *meas_cols)
    label_src = axis_label_col if wide_format else (subgroup_col if subgroup_size_type == "groupingVariable" else "")
    is_temp_labels = is_temporal_column(view, df, label_src)

    if wide_format:
        cols_arr = [col_to_float_array(df[c], duration_unit=meas_unit) for c in meas_cols]
        mat = np.column_stack(cols_arr) if cols_arr else np.empty((df.height, 0), dtype=np.float64)
        stages_list: list[str | None] | None = col_to_str_list(df[stage_col]) if stage_col else None
        labels_list: list[str | None] | None = col_to_str_list(df[axis_label_col]) if axis_label_col else None

        extra_cols: list[list[str | None]] = []
        if stages_list is not None:
            extra_cols.append(stages_list)
        if labels_list is not None:
            extra_cols.append(labels_list)
        mat, keep_n = qc_remove_trailing_empty_rows(mat, extra_cols)
        if stages_list is not None:
            stages_list = stages_list[:keep_n]
        if labels_list is not None:
            labels_list = labels_list[:keep_n]

        if stages_list is not None and any(s is None for s in stages_list):
            n_drop = sum(1 for s in stages_list if s is None)
            keep_mask = [s is not None for s in stages_list]
            mat = mat[keep_mask]
            stages_list = [s for s, ok in zip(stages_list, keep_mask) if ok]
            if labels_list is not None:
                labels_list = [lb for lb, ok in zip(labels_list, keep_mask) if ok]
            notes.append(f"Removed {n_drop} subgroup(s) that were not assigned to any stage.")

        axis_out: list[str] | None = (
            ["" if v is None else str(v) for v in labels_list] if labels_list is not None else None
        )
        return {
            "matrix": mat,
            "stages": stages_list,
            "axis_labels": axis_out,
            "notes": notes,
            "meas_unit": meas_unit,
            "is_temporal_labels": is_temp_labels,
        }

    # Long format
    vals = col_to_float_array(df[meas_cols[0]], duration_unit=meas_unit)
    stages_list = col_to_str_list(df[stage_col]) if stage_col else None
    sub_list = col_to_str_list(df[subgroup_col]) if (subgroup_size_type == "groupingVariable" and subgroup_col) else None

    if subgroup_size_type == "manual":
        extra_cols = [stages_list] if stages_list is not None else []
        mat_1d, keep_n = qc_remove_trailing_empty_rows(vals.reshape(-1, 1), extra_cols)
        vals = mat_1d.ravel()
        if stages_list is not None:
            stages_list = stages_list[:keep_n]

    # Check multi-stage subgroup warning & drop missing stages
    if stages_list is not None:
        multi_stage = False
        if subgroup_size_type == "manual":
            k = max(1, int(manual_subgroup_size))
            for start in range(0, len(stages_list), k):
                chunk = {s for s in stages_list[start : start + k] if s is not None}
                if len(chunk) > 1:
                    multi_stage = True
                    break
        elif sub_list is not None:
            sg_stages: dict[str, set[str]] = {}
            for sg, st in zip(sub_list, stages_list):
                if sg is not None and st is not None:
                    sg_stages.setdefault(sg, set()).add(st)
            if any(len(v) > 1 for v in sg_stages.values()):
                multi_stage = True
        if multi_stage:
            notes.append("One or more subgroups are assigned to more than one stage, only first stage is considered.")

        if any(s is None for s in stages_list):
            n_drop = sum(1 for s in stages_list if s is None)
            if subgroup_size_type == "manual":
                vals, stages_list = remove_observations_without_stage_manual_subgroups(
                    vals, stages_list, manual_subgroup_size
                )
            else:
                keep_mask = [s is not None for s in stages_list]
                vals = vals[keep_mask]
                stages_list = [s for s, ok in zip(stages_list, keep_mask) if ok]
                if sub_list is not None:
                    sub_list = [sg for sg, ok in zip(sub_list, keep_mask) if ok]
            notes.append(f"Removed {n_drop} observation(s) that were not assigned to any stage.")

    # Drop missing subgroup labels when groupingVariable
    if subgroup_size_type == "groupingVariable" and sub_list is not None:
        missing_sg = [sg is None or sg == "" for sg in sub_list]
        if any(missing_sg):
            n_drop = sum(1 for m in missing_sg if m)
            keep_mask = [not m for m in missing_sg]
            vals = vals[keep_mask]
            sub_list = [sg for sg, ok in zip(sub_list, keep_mask) if ok]
            if stages_list is not None:
                stages_list = [s for s, ok in zip(stages_list, keep_mask) if ok]
            notes.append(f"Removed {n_drop} observation(s) that were not assigned to any subgroups.")

    reshaped = reshape_subgroup_long_to_wide(
        vals,
        stages=stages_list,
        subgroup_vals=sub_list,
        subgroup_size_type=subgroup_size_type,
        manual_subgroup_size=manual_subgroup_size,
        subgroup_variable_method=grouping_method,
    )
    return {
        "matrix": reshaped["matrix"],
        "stages": reshaped["stages"],
        "axis_labels": reshaped["axis_labels"],
        "notes": notes,
        "meas_unit": meas_unit,
        "is_temporal_labels": is_temp_labels,
    }


@jasp.step(cache="auto")
def _step_transform_data(
    mat: np.ndarray,
    transformation: str,
    manual_lambda: float,
    shift: float,
    method: str,
    continuity_adjustment: bool,
) -> dict[str, Any]:
    """Apply Box-Cox / Box-Cox Auto / Yeo-Johnson / Yeo-Johnson Auto / Johnson transform."""
    if transformation == "none":
        return {"matrix": mat, "parameters": {}, "error": None}

    fin_mask = np.isfinite(mat)
    x_fin = mat[fin_mask]

    if transformation in ("boxCox", "boxCoxAuto"):
        n_out = int(np.sum(x_fin + shift <= 0.0))
        if n_out > 0:
            noun = "measurement is" if n_out == 1 else "measurements are"
            return {
                "matrix": mat,
                "parameters": {},
                "error": (
                    f"The Box-Cox transformation requires measurement + shift > 0, but {n_out} {noun} "
                    f"smaller than or equal to -shift ({-shift:g}). Increase the shift or use the "
                    "Yeo-Johnson or Johnson transformation."
                ),
            }

    try:
        params: dict[str, Any] = {}
        if transformation == "boxCox":
            y = _box_cox_keep_order(
                _box_cox_raw(mat, manual_lambda, shift=shift, continuity_adjustment=continuity_adjustment),
                lam=manual_lambda,
                continuity_adjustment=continuity_adjustment,
            )
            params["lambda"] = float(manual_lambda)
        elif transformation == "boxCoxAuto":
            lam_est = _box_cox_auto_lambda(mat, shift=shift, method=method)
            y = _box_cox_keep_order(
                _box_cox_raw(mat, lam_est, shift=shift, continuity_adjustment=continuity_adjustment),
                lam=lam_est,
                continuity_adjustment=continuity_adjustment,
            )
            params["lambda"] = float(lam_est)
        elif transformation == "yeoJohnson":
            y = _yeo_johnson_raw(mat, manual_lambda)
            params["lambda"] = float(manual_lambda)
        elif transformation == "yeoJohnsonAuto":
            lam_est = _yeo_johnson_auto_lambda(x_fin)
            y = _yeo_johnson_raw(mat, lam_est)
            params["lambda"] = float(lam_est)
        elif transformation == "johnson":
            j_fit = _johnson_fit(x_fin)
            y = np.full_like(mat, np.nan, dtype=np.float64)
            y[fin_mask] = j_fit["y_fin"]
            params = {
                "type": j_fit["type"],
                "params": j_fit["params"],
                "w": j_fit["w"],
                "z": j_fit["z"],
            }
        else:
            return {"matrix": mat, "parameters": {}, "error": f"Unknown transformation: {transformation}"}
    except Exception as exc:
        return {"matrix": mat, "parameters": {}, "error": f"Data could not be transformed: {exc}"}

    y_fin = y[np.isfinite(y)]
    if bool(np.any(np.isinf(y))) or len(y_fin) == 0 or (len(y_fin) > 1 and float(np.std(y_fin, ddof=1)) == 0.0):
        return {
            "matrix": mat,
            "parameters": params,
            "error": (
                "The data after transformations appears to be invalid. This could be caused by unsuitable "
                "data transformation (transformation type or extreme parameter used to transform the data)."
            ),
        }

    return {"matrix": y, "parameters": params, "error": None}


@jasp.step(cache="auto")
def _step_control_chart(
    mat: np.ndarray,
    plot_type: str,
    stages_tuple: tuple[str | None, ...] | None,
    xbar_sd_type: Literal["r", "s", "pooled"],
    n_sigmas: float,
    fixed_subgroup_size: int | None,
    moving_range_length: int,
    unbiasing: bool,
    rule_list_json: str,
) -> dict[str, Any]:
    """Cached control chart calculation wrapping `_common.control_chart_calculations`."""
    rule_list = json.loads(rule_list_json)
    stages_list = list(stages_tuple) if stages_tuple is not None else None
    try:
        calc = control_chart_calculations(
            mat,
            plot_type,
            rule_list=rule_list,
            stages=stages_list,
            xbar_sd_type=xbar_sd_type,
            n_sigmas_control_limits=n_sigmas,
            fixed_subgroup_size=fixed_subgroup_size,
            moving_range_length=moving_range_length,
            stages_separate_calculation=True,
            stages_as_runs=True,
            unbiasing_constant_used=unbiasing,
        )
        return {"ok": True, "calc": calc, "error": None}
    except QcDataError as exc:
        return {"ok": False, "calc": None, "error": str(exc)}


@jasp.step(cache="auto")
def _step_stage_normal_stats(
    stage_mat: np.ndarray,
    sd_method_gt1: str,
    sd_method_eq1: str,
    mr_length: int,
    unbiasing: bool,
) -> dict[str, Any]:
    """Per-stage summary statistics & within-subgroup SD/df for Normal capability analysis."""
    all_fin = stage_mat[np.isfinite(stage_mat)]
    n = int(len(all_fin))
    mean_v = float(np.mean(all_fin)) if n > 0 else float("nan")
    sdo = float(np.std(all_fin, ddof=1)) if n > 1 else float("nan")
    sdw, df_within = _within_sd_and_df(stage_mat, sd_method_gt1, sd_method_eq1, mr_length, unbiasing)
    return {
        "n": n,
        "mean": mean_v,
        "sdo": sdo,
        "sdw": sdw,
        "df_within": df_within,
    }


@jasp.step(cache="auto")
def _step_fit_stage_distribution(
    stage_vals: np.ndarray,
    distribution: str,
    fix_arg_items: tuple[tuple[str, float], ...],
) -> dict[str, Any]:
    """Per-stage distribution MLE fitting (cached per stage!)."""
    fin = stage_vals[np.isfinite(stage_vals)]
    if len(fin) == 0:
        return {"ok": False, "params": None, "error": "No valid measurements available."}
    fix_arg = dict(fix_arg_items) if fix_arg_items else None
    try:
        if distribution == "normal":
            params = {"beta": float(np.mean(fin)), "theta": float(np.std(fin, ddof=1)) if len(fin) > 1 else float("nan")}
        else:
            params = distribution_parameters(fin, distribution, fix_arg=fix_arg)
        return {"ok": True, "params": params, "error": None}
    except Exception as exc:
        return {"ok": False, "params": None, "error": str(exc)}


@jasp.step(cache="auto")
def _step_stage_probability_analysis(
    stage_vals: np.ndarray,
    distribution: str,
    rank_method: str,
) -> dict[str, Any]:
    """Per-stage probability plot quantities, Anderson-Darling test, and 95% delta-method bands."""
    fin = np.sort(stage_vals[np.isfinite(stage_vals)])
    n = len(fin)
    if n < 2:
        return {"ok": False, "error": f"Need at least 2 measurements to calculate probability table/plot. {n} measurement(s) detected."}
    dom_err = _fit_domain_error(distribution, fin)
    if dom_err is not None:
        return {"ok": False, "error": dom_err}

    try:
        if distribution == "normal":
            params = {"beta": float(np.mean(fin)), "theta": float(np.std(fin, ddof=1))}
        else:
            params = distribution_parameters(fin, distribution, fix_arg=None)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    ad_stat = _anderson_darling_stat(fin, distribution, params)
    shape_for_p = params.get("beta") if distribution == "gamma" else None
    ad_p = _ad_pvalue_distribution(ad_stat, n, distribution, shape=shape_for_p)

    # Plotting positions & y-axis transform
    p_emp = _rank_probabilities(fin, rank_method)
    y_emp = _prob_y_transform(p_emp, distribution, shape=shape_for_p)

    p_seq = np.linspace(0.001, 0.999, 999)
    zp = _prob_y_transform(p_seq, distribution, shape=shape_for_p)
    z_alpha = float(stats.norm.ppf(0.975))

    logarithmic = distribution in ("lognormal", "weibull", "loglogistic", "3ParameterLognormal", "3ParameterWeibull")
    threshold = float(params.get("threshold", 0.0)) if distribution in ("3ParameterLognormal", "3ParameterWeibull") else 0.0

    has_bands = True
    band_lo: np.ndarray | None = None
    band_hi: np.ndarray | None = None

    if distribution == "normal":
        m = params["beta"]
        s = params["theta"]
        x_plot = fin.copy()
        est = m + zp * s
        if 2 * n - 3 > 0 and s > 0.0:
            se = s * np.sqrt(1.0 / n + (zp ** 2) / (2.0 * n - 3.0))
            band_lo = est - z_alpha * se
            band_hi = est + z_alpha * se
        else:
            has_bands = False

    elif distribution == "lognormal":
        lx = np.log(fin)
        m = params["beta"]
        s = params["theta"]
        x_plot = lx
        est = m + zp * s
        if 2 * n - 3 > 0 and s > 0.0:
            se = s * np.sqrt(1.0 / n + (zp ** 2) / (2.0 * n - 3.0))
            band_lo = est - z_alpha * se
            band_hi = est + z_alpha * se
        else:
            has_bands = False

    elif distribution == "3ParameterLognormal":
        shifted = fin - threshold
        lx = np.log(shifted)
        m = params["beta"]
        s = params["theta"]
        x_plot = lx
        est = m + zp * s
        if 2 * n - 3 > 0 and s > 0.0:
            se = s * np.sqrt(1.0 / n + (zp ** 2) / (2.0 * n - 3.0))
            band_lo = est - z_alpha * se
            band_hi = est + z_alpha * se
        else:
            has_bands = False

    elif distribution == "weibull":
        shape = params["beta"]
        scale = params["theta"]
        x_plot = np.log(fin)
        est = math.log(scale) + zp / shape
        vcov = _weibull_observed_varcov(fin, shape, scale)
        if vcov is not None:
            v_sh, v_sc, cov_ss = float(vcov[0, 0]), float(vcov[1, 1]), float(vcov[0, 1])
            var_log_q = v_sc / (scale ** 2) + (zp ** 2 / (shape ** 4)) * v_sh - 2.0 * (zp / (scale * (shape ** 2))) * cov_ss
            if bool(np.all(var_log_q >= 0.0)) and bool(np.all(np.isfinite(var_log_q))):
                se_log = np.sqrt(var_log_q)
                band_lo = est - z_alpha * se_log
                band_hi = est + z_alpha * se_log
            else:
                has_bands = False
        else:
            has_bands = False

    elif distribution == "3ParameterWeibull":
        shape = params["beta"]
        scale = params["theta"]
        shifted = fin - threshold
        x_plot = np.log(shifted)
        est = math.log(scale) + zp / shape
        vcov = _weibull_observed_varcov(shifted, shape, scale)
        if vcov is not None:
            v_sh, v_sc, cov_ss = float(vcov[0, 0]), float(vcov[1, 1]), float(vcov[0, 1])
            var_log_q = v_sc / (scale ** 2) + (zp ** 2 / (shape ** 4)) * v_sh - 2.0 * (zp / (scale * (shape ** 2))) * cov_ss
            if bool(np.all(var_log_q >= 0.0)) and bool(np.all(np.isfinite(var_log_q))):
                se_log = np.sqrt(var_log_q)
                band_lo = est - z_alpha * se_log
                band_hi = est + z_alpha * se_log
            else:
                has_bands = False
        else:
            has_bands = False

    elif distribution == "exponential":
        scale = params["theta"]
        x_plot = fin.copy()
        est = scale * zp
        se = est / math.sqrt(float(n))
        band_lo = np.maximum(0.0, est - z_alpha * se)
        band_hi = est + z_alpha * se

    elif distribution == "logistic":
        loc = params["beta"]
        sc = params["theta"]
        x_plot = fin.copy()
        est = loc + sc * zp
        vcov = _logistic_observed_varcov(fin, loc, sc)
        if vcov is not None:
            var_q = vcov[0, 0] + (zp ** 2) * vcov[1, 1] + 2.0 * zp * vcov[0, 1]
            if bool(np.all(var_q >= 0.0)) and bool(np.all(np.isfinite(var_q))):
                se = np.sqrt(var_q)
                band_lo = est - z_alpha * se
                band_hi = est + z_alpha * se
            else:
                has_bands = False
        else:
            has_bands = False

    elif distribution == "loglogistic":
        lx = np.log(fin)
        loc = params["beta"]
        sc = params["theta"]
        x_plot = lx
        est = loc + sc * zp
        vcov = _logistic_observed_varcov(lx, loc, sc)
        if vcov is not None:
            var_q = vcov[0, 0] + (zp ** 2) * vcov[1, 1] + 2.0 * zp * vcov[0, 1]
            if bool(np.all(var_q >= 0.0)) and bool(np.all(np.isfinite(var_q))):
                se = np.sqrt(var_q)
                band_lo = est - z_alpha * se
                band_hi = est + z_alpha * se
            else:
                has_bands = False
        else:
            has_bands = False

    elif distribution == "gamma":
        shape = params["beta"]
        scale = params["theta"]
        x_plot = fin.copy()
        est = scale * zp
        vcov = _gamma_observed_varcov(n, shape, scale)
        if vcov is not None:
            eps_sh = max(shape * 1e-4, 1e-6)
            dq_dsh = (
                stats.gamma.ppf(p_seq, a=shape + eps_sh, scale=scale)
                - stats.gamma.ppf(p_seq, a=max(shape - eps_sh, 1e-8), scale=scale)
            ) / (shape + eps_sh - max(shape - eps_sh, 1e-8))
            dq_dsc = zp  # d(scale * Q_1(p))/dscale = Q_1(p)
            var_q = (dq_dsh ** 2) * vcov[0, 0] + (dq_dsc ** 2) * vcov[1, 1] + 2.0 * dq_dsh * dq_dsc * vcov[0, 1]
            if bool(np.all(var_q >= 0.0)) and bool(np.all(np.isfinite(var_q))):
                se = np.sqrt(var_q)
                band_lo = np.maximum(0.0, est - z_alpha * se)
                band_hi = est + z_alpha * se
            else:
                has_bands = False
        else:
            has_bands = False
    else:
        return {"ok": False, "error": f"Unknown distribution: {distribution}"}

    return {
        "ok": True,
        "error": None,
        "n": n,
        "params": params,
        "ad": ad_stat,
        "p": ad_p,
        "x_raw": fin,
        "x_plot": x_plot,
        "p_emp": p_emp,
        "y_emp": y_emp,
        "p_seq": p_seq,
        "zp": zp,
        "est": est,
        "has_bands": has_bands,
        "band_lo": band_lo,
        "band_hi": band_hi,
        "logarithmic": logarithmic,
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Clean NEO Table & Plot Builders (zero jasp.Column bugs, theme-free VL v6)
# ---------------------------------------------------------------------------


def _normalize_table_cell(val: Any) -> Any:
    """Normalize IEEE special floats (`±Inf`/`NaN`) into JSON-safe sentinel strings per NEO spec."""
    if val is None:
        return None
    if hasattr(val, "item") and callable(val.item):
        val = val.item()
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        return val
    return val


def _make_table_node(
    node_id: str,
    title: str,
    columns: list[jasp.TableColumn],
    rows: list[dict[str, Any]],
    footnotes: list[jasp.Footnote] | None = None,
) -> jasp.TableNode:
    """Create a schema-strict `jasp.TableNode` containing only declared column keys with JSON-safe cells."""
    col_keys = [c.key for c in columns]
    clean_rows = [{k: _normalize_table_cell(row.get(k)) for k in col_keys} for row in rows]
    return jasp.TableNode(
        id=slug(node_id),
        title=title,
        columns=columns,
        rows=clean_rows,
        footnotes=list(footnotes) if footnotes else [],
    )


def _build_control_chart_table_node(
    node_id: str,
    calc: dict[str, Any],
    plot_type: str,
    *,
    stage_title: str = "",
    table_labels: list[str] | None = None,
) -> jasp.TableNode:
    """Build a valid `jasp.TableNode` for control chart out-of-control test results."""
    t_name = _PLOT_TYPE_TABLE_NAMES.get(plot_type, plot_type)
    title = f"Test results for {t_name} chart"
    v_list = calc["violationTable"]
    has_stages = bool(stage_title)

    combined: dict[str, list[Any]] = {}
    for st_tbl in v_list:
        if not any(len(v) > 0 for k, v in st_tbl.items() if k != "stage"):
            continue
        for k, vals in st_tbl.items():
            combined.setdefault(k, []).extend(vals)

    active_tests = [k for k in _TEST_TITLES if k in combined and any(v is not None for v in combined[k])]
    if not active_tests:
        return jasp.TableNode(
            id=slug(node_id),
            title=title,
            columns=[jasp.TableColumn(key="noViolations", label="Tests", type="string")],
            rows=[{"noViolations": "No test violations occurred."}],
            footnotes=[],
        )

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

    return jasp.TableNode(
        id=slug(node_id),
        title=title,
        columns=cols,
        rows=rows,
        footnotes=[jasp.Footnote(id=slug(f"{node_id}_fn"), text="Points where a test failed.")],
    )


def _label_expr_from_lookup(breaks: Sequence[float], labels: Sequence[str]) -> str:
    """Build a safe Vega-Lite `labelExpr` mapping exact tick positions to formatted strings."""
    if not breaks:
        return "format(datum.value, '.3~g')"
    # Nearest-break lookup avoids floating-point mismatch on log/transformed tick values
    parts: list[str] = []
    for i, (b, lbl) in enumerate(zip(breaks, labels)):
        esc = json.dumps(str(lbl))
        if i == len(breaks) - 1:
            parts.append(esc)
        else:
            mid = 0.5 * (float(b) + float(breaks[i + 1]))
            parts.append(f"datum.value <= {mid:.12g} ? {esc} : ")
    return "".join(parts)


def _build_histogram_chart(
    stage_vals: np.ndarray,
    n_bins: int,
    closed: str,
    density_line: bool,
    null_dist: str,
    fit_params: dict[str, float] | None,
    title: str = "",
    meas_unit: str | None = None,
) -> alt.Chart | alt.LayerChart:
    """Build theme-free Vega-Lite v6 pre-binned histogram with optional fitted density overlay."""
    fin = stage_vals[np.isfinite(stage_vals)]
    n = len(fin)
    edges, counts, _ = _compute_histogram_bins(fin, n_bins, closed=closed)
    bin_w = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0

    x_lo = float(edges[0])
    x_hi = float(edges[-1])
    x_domain = [x_lo, x_hi]

    y_max = float(np.max(counts)) if len(counts) > 0 else 1.0
    curve_df: pl.DataFrame | None = None
    curve_label = _CURVE_LEGEND_LABELS.get(null_dist, f"{null_dist} dist.")
    if density_line and fit_params is not None:
        x_grid = np.linspace(x_lo, x_hi, 300)
        pdf_vals = _dist_pdf(null_dist, x_grid, fit_params)
        y_curve = pdf_vals * float(n) * bin_w
        valid_c = np.isfinite(y_curve)
        if np.any(valid_c):
            y_max = max(y_max, float(np.max(y_curve[valid_c])))
            curve_df = pl.DataFrame(
                {
                    "x": x_grid[valid_c],
                    "y": y_curve[valid_c],
                    "curve": [curve_label] * int(np.sum(valid_c)),
                }
            )

    y_domain = [0.0, y_max * 1.12 if y_max > 0.0 else 1.0]

    df_bins = pl.DataFrame(
        {
            "bin_start": edges[:-1],
            "bin_end": edges[1:],
            "count": counts.astype(np.float64),
        }
    )

    x_title = append_unit_to_title("Measurement", meas_unit)
    y_title = "Counts"
    bars = (
        alt.Chart(df_bins)
        .mark_bar(color="#9e9e9e", opacity=0.75, clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title, scale=alt.Scale(domain=x_domain)),
            x2=alt.X2("bin_end:Q"),
            y=alt.Y("count:Q", title=y_title, scale=alt.Scale(domain=y_domain)),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="Bin start", format=".4g"),
                alt.Tooltip("bin_end:Q", title="Bin end", format=".4g"),
                alt.Tooltip("count:Q", title="Count", format=".0f"),
            ],
        )
    )

    layers: list[alt.Chart] = [bars]
    if curve_df is not None and curve_df.height > 0:
        line = (
            alt.Chart(curve_df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=x_domain)),
                y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=y_domain)),
                color=alt.Color(
                    "curve:N",
                    scale=alt.Scale(domain=[curve_label], range=["#1f77b4"]),
                    legend=alt.Legend(title=""),
                ),
            )
        )
        layers.append(line)

    chart = alt.layer(*layers).properties(width=520, height=340)
    if title:
        chart = chart.properties(title=title)
    return chart


def _build_probability_plot_chart(
    prob_res: dict[str, Any],
    distribution: str,
    grid_lines: bool,
    title: str = "",
    meas_unit: str | None = None,
) -> alt.Chart | alt.LayerChart:
    """Build theme-free Vega-Lite v6 probability plot with fit line and 95% confidence bands."""
    x_plot = prob_res["x_plot"]
    x_raw = prob_res["x_raw"]
    p_emp = prob_res["p_emp"]
    y_emp = prob_res["y_emp"]
    zp = prob_res["zp"]
    est = prob_res["est"]
    has_bands = bool(prob_res["has_bands"])
    band_lo = prob_res["band_lo"]
    band_hi = prob_res["band_hi"]
    logarithmic = bool(prob_res["logarithmic"])
    threshold = float(prob_res["threshold"])
    shape_param = prob_res["params"].get("beta") if distribution == "gamma" else None

    y_pcts = [0.1, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 99.9]
    y_breaks = _prob_y_transform(np.array(y_pcts, dtype=np.float64) / 100.0, distribution, shape=shape_param)
    y_labels = [str(v) for v in y_pcts]
    y_lo = min(float(np.min(y_breaks)), float(np.min(y_emp)))
    y_hi = max(float(np.max(y_breaks)), float(np.max(y_emp)))
    y_pad = (y_hi - y_lo) * 0.03 if y_hi > y_lo else 0.1
    y_domain = [y_lo - y_pad, y_hi + y_pad]
    y_axis = alt.Axis(
        values=[float(v) for v in y_breaks],
        labelExpr=_label_expr_from_lookup([float(v) for v in y_breaks], y_labels),
        grid=bool(grid_lines),
    )

    if logarithmic:
        # For 3P distributions, ticks are formatted as threshold + exp(x_plot)
        if threshold != 0.0:
            shifted_ax = _probability_plot_x_axis(x_plot, logarithmic=True, decimals=3)
            x_breaks = shifted_ax["breaks"]
            x_labels = _probability_tick_labels([threshold + math.exp(b) for b in x_breaks], decimals=3)
            x_domain = shifted_ax["limits"]
        else:
            ax = _probability_plot_x_axis(x_plot, logarithmic=True, decimals=3)
            x_breaks = ax["breaks"]
            x_labels = ax["labels"]
            x_domain = ax["limits"]
        x_axis = alt.Axis(
            values=x_breaks,
            labelExpr=_label_expr_from_lookup(x_breaks, x_labels),
            grid=bool(grid_lines),
        )
    else:
        ax = _probability_plot_x_axis(x_plot, logarithmic=False, decimals=3)
        x_domain = ax["limits"]
        x_axis = alt.Axis(grid=bool(grid_lines))

    x_title = append_unit_to_title("Measurement", meas_unit)
    y_title = "Percent"
    x_enc_line = alt.X("x:Q", title=x_title, scale=alt.Scale(domain=x_domain), axis=x_axis)
    y_enc_line = alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=y_domain), axis=y_axis)

    layers: list[alt.Chart] = []

    # Subsample line/band curves smoothly to ~250 points for lean Vega-Lite JSON
    step_idx = np.linspace(0, len(zp) - 1, 250).astype(int)
    df_fit = pl.DataFrame({"x": est[step_idx], "y": zp[step_idx]})
    layers.append(
        alt.Chart(df_fit)
        .mark_line(color="#1f77b4", strokeWidth=1.8, clip=True)
        .encode(x=x_enc_line, y=y_enc_line)
    )

    if has_bands and band_lo is not None and band_hi is not None:
        df_lo = pl.DataFrame({"x": band_lo[step_idx], "y": zp[step_idx]})
        df_hi = pl.DataFrame({"x": band_hi[step_idx], "y": zp[step_idx]})
        layers.append(
            alt.Chart(df_lo)
            .mark_line(color="#d62728", strokeDash=[5, 4], strokeWidth=1.3, clip=True)
            .encode(x=x_enc_line, y=y_enc_line)
        )
        layers.append(
            alt.Chart(df_hi)
            .mark_line(color="#d62728", strokeDash=[5, 4], strokeWidth=1.3, clip=True)
            .encode(x=x_enc_line, y=y_enc_line)
        )

    df_pts = pl.DataFrame(
        {
            "x": x_plot,
            "y": y_emp,
            "measurement": x_raw,
            "percent": p_emp * 100.0,
        }
    )
    layers.append(
        alt.Chart(df_pts)
        .mark_point(filled=True, size=55, color="#1f77b4", clip=True)
        .encode(
            x=x_enc_line,
            y=y_enc_line,
            tooltip=[
                alt.Tooltip("measurement:Q", title=x_title, format=".4g"),
                alt.Tooltip("percent:Q", title="Percent", format=".2f"),
            ],
        )
    )

    chart = alt.layer(*layers).properties(width=520, height=400)
    if title:
        chart = chart.properties(title=title)
    return chart


def _build_capability_plot_chart(
    stage_vals: np.ndarray,
    distribution: str,
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    target: float,
    usl: float,
    within_valid: bool,
    process_mean: float,
    sdo: float,
    sdw: float | None,
    non_normal_params: dict[str, float] | None,
    title: str = "",
    meas_unit: str | None = None,
) -> alt.Chart | alt.LayerChart:
    """Build theme-free Vega-Lite v6 Process Capability Plot (histogram + curves + LSL/Target/USL)."""
    fin = stage_vals[np.isfinite(stage_vals)]
    sdo_safe = sdo if (math.isfinite(sdo) and sdo > 0.0) else max(
        (float(np.max(fin)) - float(np.min(fin))) * 0.25, abs(float(np.mean(fin))) * 0.05, 1e-8
    )

    mode = opts.process_capability_plot_x_axis_modification
    x_min = float(np.min(fin)) - sdo_safe
    x_max = float(np.max(fin)) + sdo_safe

    if opts.lower_specification_limit and opts.process_capability_plot_specification_limits:
        pad = 0.5 * sdo_safe if mode == "none" else 0.0
        x_min = min(x_min, lsl - pad)
        x_max = max(x_max, lsl + pad)
    if opts.upper_specification_limit and opts.process_capability_plot_specification_limits:
        pad = 0.5 * sdo_safe if mode == "none" else 0.0
        x_min = min(x_min, usl - pad)
        x_max = max(x_max, usl + pad)
    if opts.target and opts.process_capability_plot_specification_limits:
        x_min = min(x_min, target)
        x_max = max(x_max, target)

    # Expand for explicitly set historical distribution parameters (matching R lines 1275-1288)
    if distribution == "normal" and opts.historical_mean:
        x_min = min(x_min, opts.historical_mean_value - 1.5 * sdo_safe)
        x_max = max(x_max, opts.historical_mean_value + 1.5 * sdo_safe)
    elif distribution in ("weibull", "3ParameterWeibull") and opts.historical_scale:
        x_min = min(x_min, opts.historical_scale_value - 1.5 * sdo_safe)
        x_max = max(x_max, opts.historical_scale_value + 1.5 * sdo_safe)
    elif distribution in ("lognormal", "3ParameterLognormal") and opts.historical_log_mean:
        center_h = math.exp(opts.historical_log_mean_value)
        x_min = min(x_min, center_h - 1.5 * sdo_safe)
        x_max = max(x_max, center_h + 1.5 * sdo_safe)
    elif distribution == "exponential":
        x_min = min(x_min, 0.0)
    elif distribution == "gamma" and opts.historical_shape and opts.historical_scale:
        mode_g = opts.historical_scale_value * (opts.historical_shape_value - 1.0)
        x_min = min(x_min, mode_g)
        x_max = max(x_max, mode_g)
    elif distribution in ("logistic", "loglogistic") and opts.historical_location:
        x_min = min(x_min, opts.historical_location_value)
        x_max = max(x_max, opts.historical_location_value)

    edges, counts, densities = _compute_histogram_bins(
        fin, opts.process_capability_plot_bin_number, closed=opts.histogram_bin_boundary_direction
    )
    occ_idx = np.where(counts > 0)[0]
    occ_range = (
        (float(edges[int(occ_idx[0])]), float(edges[int(occ_idx[-1]) + 1]))
        if len(occ_idx) > 0
        else (float(np.min(fin)), float(np.max(fin)))
    )
    ax_cfg = _capability_axis_config(fin, (x_min, x_max), occ_range, mode=mode)
    x_tr = ax_cfg["transform"]
    x_domain = [float(ax_cfg["x_limits"][0]), float(ax_cfg["x_limits"][1])]
    curve_lo, curve_hi = ax_cfg["curve_range"]

    # Build curve data
    curve_rows: list[dict[str, Any]] = []
    legend_domain: list[str] = []
    legend_colors: list[str] = []
    y_max = float(np.max(densities)) if len(densities) > 0 else 1.0

    if opts.process_capability_plot_distributions:
        x_grid = np.linspace(curve_lo, curve_hi, 320)
        if distribution == "normal":
            if math.isfinite(sdo) and sdo > 0.0:
                lbl_o = "Normal dist. (std. dev. total)"
                y_o = stats.norm.pdf(x_grid, loc=process_mean, scale=sdo)
                y_max = max(y_max, float(np.nanmax(y_o)))
                legend_domain.append(lbl_o)
                legend_colors.append("#1f77b4")
                for xv, yv in zip(x_tr(x_grid), y_o):
                    if math.isfinite(yv):
                        curve_rows.append({"x": float(xv), "density": float(yv), "curve": lbl_o})
            if within_valid and sdw is not None and math.isfinite(sdw) and sdw > 0.0:
                lbl_w = "Normal dist. (std. dev. within)"
                y_w = stats.norm.pdf(x_grid, loc=process_mean, scale=sdw)
                y_max = max(y_max, float(np.nanmax(y_w)))
                legend_domain.append(lbl_w)
                legend_colors.append("#d62728")
                for xv, yv in zip(x_tr(x_grid), y_w):
                    if math.isfinite(yv):
                        curve_rows.append({"x": float(xv), "density": float(yv), "curve": lbl_w})
        elif non_normal_params is not None:
            lbl_nn = _CURVE_LEGEND_LABELS.get(distribution, f"{distribution} dist.")
            y_nn = _dist_pdf(distribution, x_grid, non_normal_params)
            fin_y = y_nn[np.isfinite(y_nn)]
            if len(fin_y) > 0:
                y_max = max(y_max, float(np.max(fin_y)))
                legend_domain.append(lbl_nn)
                legend_colors.append("#d62728")
                for xv, yv in zip(x_tr(x_grid), y_nn):
                    if math.isfinite(yv):
                        curve_rows.append({"x": float(xv), "density": float(yv), "curve": lbl_nn})

    y_domain = [0.0, y_max * 1.18 if y_max > 0.0 else 1.0]
    x_title = append_unit_to_title("Measurement", meas_unit)
    y_title = "Density"

    x_axis_kw: dict[str, Any] = {}
    if ax_cfg["tick_values"] is not None and ax_cfg["tick_labels"] is not None:
        x_axis_kw["values"] = ax_cfg["tick_values"]
        x_axis_kw["labelExpr"] = _label_expr_from_lookup(ax_cfg["tick_values"], ax_cfg["tick_labels"])
    elif mode == "thin":
        x_axis_kw["labelOverlap"] = "parity"
        x_axis_kw["tickCount"] = 5
    x_axis_obj = alt.Axis(**x_axis_kw) if x_axis_kw else alt.Axis()
    y_axis_obj = alt.Axis(labels=False, ticks=False)

    df_hist = pl.DataFrame(
        {
            "bin_start": x_tr(edges[:-1]),
            "bin_end": x_tr(edges[1:]),
            "density": densities,
        }
    )

    layers: list[alt.Chart] = [
        alt.Chart(df_hist)
        .mark_bar(color="#9e9e9e", opacity=0.70, clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title, scale=alt.Scale(domain=x_domain), axis=x_axis_obj),
            x2=alt.X2("bin_end:Q"),
            y=alt.Y("density:Q", title=y_title, scale=alt.Scale(domain=y_domain), axis=y_axis_obj),
        )
    ]

    if curve_rows:
        df_c = pl.DataFrame(curve_rows)
        layers.append(
            alt.Chart(df_c)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=x_domain), axis=x_axis_obj),
                y=alt.Y("density:Q", title=y_title, scale=alt.Scale(domain=y_domain), axis=y_axis_obj),
                color=alt.Color(
                    "curve:N",
                    scale=alt.Scale(domain=legend_domain, range=legend_colors),
                    legend=alt.Legend(title=""),
                ),
            )
        )

    if opts.process_capability_plot_specification_limits:
        y_lbl_pos = y_max * 1.07 if y_max > 0.0 else 0.9
        spec_items: list[tuple[float, str, str, list[int], str]] = []
        if opts.lower_specification_limit:
            pref = "LB" if opts.lower_specification_limit_boundary else "LSL"
            dash = [0] if opts.lower_specification_limit_boundary else [3, 3]
            spec_items.append((float(x_tr(lsl)), f"{pref} = {control_chart_label_value(lsl)}", "#8b0000", dash, "left"))
        if opts.target:
            spec_items.append((float(x_tr(target)), f"Target = {control_chart_label_value(target)}", "#2ca02c", [0], "center"))
        if opts.upper_specification_limit:
            pref = "UB" if opts.upper_specification_limit_boundary else "USL"
            dash = [0] if opts.upper_specification_limit_boundary else [3, 3]
            spec_items.append((float(x_tr(usl)), f"{pref} = {control_chart_label_value(usl)}", "#8b0000", dash, "right"))

        for sx, slbl, scol, sdash, salign in spec_items:
            df_r = pl.DataFrame({"x": [sx], "y": [y_lbl_pos], "label": [slbl]})
            rule_kw: dict[str, Any] = {"color": scol, "strokeWidth": 1.6, "clip": True}
            if sdash != [0]:
                rule_kw["strokeDash"] = sdash
            layers.append(
                alt.Chart(df_r)
                .mark_rule(**rule_kw)
                .encode(x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=x_domain), axis=x_axis_obj))
            )
            layers.append(
                alt.Chart(df_r)
                .mark_text(align=salign, dy=-4, fontSize=11, fontWeight="bold", color=scol, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=x_domain), axis=x_axis_obj),
                    y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=y_domain), axis=y_axis_obj),
                    text="label:N",
                )
            )

    if ax_cfg["has_break"] and ax_cfg["break_markers"]:
        df_brk = pl.DataFrame(
            [{"x": float(m), "y": y_max * 0.03, "label": "//"} for m in ax_cfg["break_markers"]]
        )
        layers.append(
            alt.Chart(df_brk)
            .mark_text(fontWeight="bold", fontSize=12, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=x_domain), axis=x_axis_obj),
                y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=y_domain), axis=y_axis_obj),
                text="label:N",
            )
        )

    chart = alt.layer(*layers).properties(width=580, height=360)
    if title:
        chart = chart.properties(title=title)
    return chart


# ---------------------------------------------------------------------------
# Section Builders (Transformation, Control Charts, Histogram, Probability, Capability)
# ---------------------------------------------------------------------------


def _build_transformation_section(
    opts: ProcessCapabilityStudiesOptions,
    params: dict[str, Any],
) -> jasp.SectionNode:
    """Build Data Transformation section (formula + parameter table)."""
    t = opts.data_transformation
    shift = opts.data_transformation_shift
    ca = opts.data_transformation_continuity_adjustment
    if t in ("boxCox", "boxCoxAuto"):
        name = "Box-Cox"
        lam = opts.data_transformation_lambda if t == "boxCox" else float(params["lambda"])
        if shift == 0.0:
            if lam == 0.0:
                formula = r"y = \ln(x)"
            elif not ca and lam < 0.0:
                formula = r"y = -x^\lambda"
            elif not ca:
                formula = r"y = x^\lambda"
            else:
                formula = r"y = \frac{x^\lambda - 1}{\lambda}"
        else:
            if lam == 0.0:
                formula = r"y = \ln(x + \text{shift})"
            elif not ca and lam < 0.0:
                formula = r"y = -(x+\text{shift})^\lambda"
            elif not ca:
                formula = r"y = (x+\text{shift})^\lambda"
            else:
                formula = r"y = \frac{(x+\text{shift})^\lambda - 1}{\lambda}"
    elif t in ("yeoJohnson", "yeoJohnsonAuto"):
        name = "Yeo-Johnson"
        formula = (
            r"y = \begin{cases} ((x+1)^\lambda-1)/\lambda & \lambda \neq 0, x \ge 0 \\ "
            r"\ln(x+1) & \lambda = 0, x \ge 0 \\ "
            r"-((-x+1)^{2-\lambda}-1)/(2-\lambda) & \lambda \neq 2, x < 0 \\ "
            r"-\ln(-x+1) & \lambda = 2, x < 0 \end{cases}"
        )
    else:
        j_type = str(params["type"])
        name = {"sb": "Johnson (SB)", "sl": "Johnson (SL)", "su": "Johnson (SU)"}[j_type]
        formula = {
            "sb": r"y = \gamma + \eta \ln\frac{x-\epsilon}{\lambda+\epsilon-x}",
            "sl": r"y = \gamma + \eta \ln(x-\epsilon)",
            "su": r"y = \gamma + \eta \sinh^{-1}\frac{x-\epsilon}{\lambda}",
        }[j_type]

    text_node = jasp.TextNode(
        id="data_transformation_formula",
        title=None,
        format="markdown",
        content=(
            f"The measurements, specification limits and target value were transformed using the {name} "
            f"transformation, with the following formula:\n\n$${formula}$$"
        ),
    )

    rows: list[dict[str, Any]] = []
    footnotes: list[jasp.Footnote] = []
    if t in ("boxCox", "boxCoxAuto") and shift != 0.0:
        rows.append({"par": "shift", "value": float(shift)})
    if t in ("boxCox", "yeoJohnson"):
        rows.append({"par": "λ", "value": float(opts.data_transformation_lambda)})
    elif t in ("boxCoxAuto", "yeoJohnsonAuto"):
        rows.append({"par": "λ", "value": float(params["lambda"])})
        footnotes.append(jasp.Footnote(id="fn_transform_est", text="Estimated from data."))
    elif t == "johnson":
        j_type = str(params["type"])
        jp = params["params"]
        order = ("eta", "gamma", "lambda", "epsilon") if j_type in ("sb", "su") else ("eta", "gamma", "epsilon")
        sym = {"eta": "η", "gamma": "γ", "lambda": "λ", "epsilon": "ε"}
        for k in order:
            rows.append({"par": sym[k], "value": safe_float(jp[k])})
        footnotes.append(jasp.Footnote(id="fn_transform_all_est", text="All values estimated from data."))

    tbl = _make_table_node(
        "data_transformation_parameters",
        "Parameters of the transform",
        columns=[
            jasp.TableColumn(key="par", label="Parameter", type="string"),
            jasp.TableColumn(key="value", label="Value", type="number"),
        ],
        rows=rows,
        footnotes=footnotes,
    )
    return jasp.SectionNode(id="data_transformation", title="Data transformation", children=[text_node, tbl])


def _stage_slices(
    mat: np.ndarray,
    stages: list[str | None] | None,
) -> list[tuple[int, str, np.ndarray]]:
    """Split matrix into run-ordered stages (preserving recurring stages like A, B, A)."""
    if stages is None or len(stages) != mat.shape[0]:
        return [(1, "1", mat)]
    st_idx = qc_stage_index(stages, runs=True)
    n_stages = int(np.max(st_idx)) if len(st_idx) > 0 else 0
    out: list[tuple[int, str, np.ndarray]] = []
    for st in range(1, n_stages + 1):
        mask = st_idx == st
        first_pos = int(np.where(mask)[0][0])
        lbl = "" if stages[first_pos] is None else str(stages[first_pos])
        out.append((st, lbl, mat[mask]))
    return out


def _empty_stages_note(empty_stages: Sequence[str]) -> str | None:
    if not empty_stages:
        return None
    joined = ", ".join(empty_stages)
    if len(empty_stages) == 1:
        return f"Stage {joined} contains no valid measurements."
    return f"Stages {joined} contain no valid measurements."


def _build_control_chart_nodes(
    report: jasp.Report,
    mat: np.ndarray,
    stages: list[str | None] | None,
    stage_col_label: str,
    axis_labels: list[str] | None,
    x_axis_title: str,
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    target: float,
    usl: float,
    plot_notes: list[str],
    id_prefix: str = "cc",
    include_tables: bool = True,
    meas_unit: str | None = None,
    is_temporal_labels: bool = False,
) -> tuple[str, list[jasp.ResultNode]]:
    """Compute control charts (X-bar & R/s/mR or X-mR) and return (section_title, nodes)."""
    cc_type = opts.control_chart_type
    n_cols = mat.shape[1]
    nodes: list[jasp.ResultNode] = []

    if cc_type == "xmr":
        section_title = "X-mR control chart"
        # Flatten measurements row-major to 1D individuals series (and repeat stage labels if wide)
        vec = mat.ravel().reshape(-1, 1)
        st_flat: tuple[str | None, ...] | None = None
        if stages is not None:
            if n_cols == 1:
                st_flat = tuple(stages)
            else:
                st_flat = tuple(s for s in stages for _ in range(n_cols))
        r1 = get_rule_list_individual_charts(opts, chart_type="I")
        r2 = get_rule_list_individual_charts(opts, chart_type="MR")
        res_u = _step_control_chart(
            vec, "I", st_flat, "r", opts.control_limits_number_of_sigmas, None,
            opts.xmr_chart_moving_range_length, opts.control_chart_sd_unbiasing_constant,
            json.dumps(r1, sort_keys=True),
        )
        res_l = _step_control_chart(
            vec, "MR", st_flat, "r", opts.control_limits_number_of_sigmas, None,
            opts.xmr_chart_moving_range_length, opts.control_chart_sd_unbiasing_constant,
            json.dumps(r2, sort_keys=True),
        )
        upper_type, lower_type = "I", "MR"
        upper_title, lower_title = "Individual value", "Moving range"
        spec_arg: tuple[float | None, float | None, float | None] | None = None
        if opts.xmr_chart_specification_limits:
            spec_arg = (
                lsl if opts.lower_specification_limit else None,
                target if opts.target else None,
                usl if opts.upper_specification_limit else None,
            )
        tbl_labels = None
        x_lbl = "Observation"
    else:
        second_map = {"xBarR": ("R", "r", "R"), "xBarS": ("s", "s", "s"), "xBarMR": ("MMR", "r", "mR")}
        lower_type, sd_type, second_title = second_map.get(cc_type, ("s", "s", "s"))
        section_title = f"X-bar & {second_title} control chart"
        if lower_type == "R" and n_cols > 50:
            nodes.append(
                jasp.CalloutNode(
                    id=slug(f"{id_prefix}_err"),
                    title=section_title,
                    level="error",
                    content="Subgroup size is >50, R chart calculation is not possible. Use S-chart instead.",
                )
            )
            return section_title, nodes
        if n_cols < 2:
            nodes.append(
                jasp.CalloutNode(
                    id=slug(f"{id_prefix}_err"),
                    title=section_title,
                    level="error",
                    content="Subgroup size is 1, calculation of selected control chart not possible. Use x-mR chart.",
                )
            )
            return section_title, nodes

        fixed_n = opts.fixed_subgroup_size_value if opts.subgroup_size_unequal == "fixedSubgroupSize" else None
        st_tup = tuple(stages) if stages is not None else None
        r1 = get_rule_list_subgroup_charts(opts, chart_type="xBar")
        r2 = get_rule_list_subgroup_charts(opts, chart_type=lower_type)  # type: ignore[arg-type]
        res_u = _step_control_chart(
            mat, "xBar", st_tup, sd_type, opts.control_limits_number_of_sigmas, fixed_n,  # type: ignore[arg-type]
            opts.xbar_moving_range_length, opts.control_chart_sd_unbiasing_constant,
            json.dumps(r1, sort_keys=True),
        )
        res_l = _step_control_chart(
            mat, lower_type, st_tup, sd_type, opts.control_limits_number_of_sigmas, fixed_n,  # type: ignore[arg-type]
            opts.xbar_moving_range_length, opts.control_chart_sd_unbiasing_constant,
            json.dumps(r2, sort_keys=True),
        )
        upper_type = "xBar"
        upper_title = "Sample average"
        lower_title = {"R": "Sample range", "s": "Sample std. dev.", "MMR": "Moving range"}[lower_type]
        spec_arg = None
        tbl_labels = axis_labels
        x_lbl = x_axis_title

    notes_local = list(plot_notes)
    empty_st: list[str] = []
    for r_item in (res_u, res_l):
        if r_item["ok"] and r_item["calc"]:
            for es in r_item["calc"].get("emptyStages", []):
                if es not in empty_st:
                    empty_st.append(es)
    es_note = _empty_stages_note(empty_st)
    if es_note:
        notes_local.append(es_note)

    if not res_u["ok"] and not res_l["ok"]:
        errs = list(dict.fromkeys([e for e in (res_u["error"], res_l["error"]) if e]))
        nodes.append(
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_err"),
                title=section_title,
                level="error",
                content=" ".join(errs),
            )
        )
        return section_title, nodes

    # Emit available chart(s)
    if res_u["ok"]:
        p_u = build_control_chart_plot(
            res_u["calc"],
            upper_type,
            x_axis_title=x_lbl,
            specification_limits=spec_arg,
            axis_labels=tbl_labels,
            is_temporal_labels=is_temporal_labels and tbl_labels is not None,
            y_unit=meas_unit,
            title=upper_title,
        )
        nodes.append(report.plot(slug(f"{id_prefix}_upper"), upper_title, p_u, width=580, height=300))
        # Remove from top-level report._nodes so it lives cleanly inside its section
        report._nodes.pop()
        report._index_by_id.pop(nodes[-1].id, None)
    else:
        notes_local.append(f"{upper_title} chart not shown. {res_u['error']}")

    if res_l["ok"]:
        p_l = build_control_chart_plot(
            res_l["calc"],
            lower_type,
            x_axis_title=x_lbl,
            axis_labels=tbl_labels,
            is_temporal_labels=is_temporal_labels and tbl_labels is not None,
            y_unit=meas_unit,
            title=lower_title,
        )
        nodes.append(report.plot(slug(f"{id_prefix}_lower"), lower_title, p_l, width=580, height=300))
        report._nodes.pop()
        report._index_by_id.pop(nodes[-1].id, None)
    else:
        notes_local.append(f"{lower_title} chart not shown. {res_l['error']}")

    if notes_local:
        nodes.append(
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_note"),
                title="Note",
                level="info",
                content="\n".join(notes_local),
            )
        )

    if include_tables:
        if res_u["ok"]:
            nodes.append(
                _build_control_chart_table_node(
                    f"{id_prefix}_table_upper",
                    res_u["calc"],
                    upper_type,
                    stage_title=stage_col_label,
                    table_labels=tbl_labels,
                )
            )
        if res_l["ok"]:
            nodes.append(
                _build_control_chart_table_node(
                    f"{id_prefix}_table_lower",
                    res_l["calc"],
                    lower_type,
                    stage_title=stage_col_label,
                    table_labels=tbl_labels,
                )
            )

    return section_title, nodes


def _make_plot_node(report: jasp.Report, node_id: str, title: str, chart: Any, width: int = 560, height: int = 360) -> jasp.VegaLitePlotNode:
    """Convert Altair chart via `report.plot` (getting Arrow sidecar support) and detach for section nesting."""
    node = report.plot(slug(node_id), title, chart, width=width, height=height)
    report._nodes.pop()
    report._index_by_id.pop(node.id, None)
    return node


def _build_histogram_nodes(
    report: jasp.Report,
    mat: np.ndarray,
    stages: list[str | None] | None,
    opts: ProcessCapabilityStudiesOptions,
    id_prefix: str = "hist",
    meas_unit: str | None = None,
) -> list[jasp.ResultNode]:
    """Build Histogram plot node(s) for all stages."""
    slices = _stage_slices(mat, stages)
    n_stages = len(slices)
    all_fin = mat[np.isfinite(mat)]
    if len(all_fin) < 1:
        return [jasp.CalloutNode(id=slug(f"{id_prefix}_err"), title="Histogram", level="error", content="No valid measurements detected.")]
    if len(all_fin) < 2 and opts.histogram_density_line:
        return [
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_err"),
                title="Histogram",
                level="error",
                content=f"Need at least 2 measurements to fit distribution. {len(all_fin)} measurement(s) detected.",
            )
        ]
    if opts.histogram_density_line and opts.null_distribution in ("weibull", "lognormal", "3ParameterLognormal", "3ParameterWeibull") and bool(np.any(all_fin < 0.0)):
        return [
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_err"),
                title="Histogram",
                level="error",
                content="Dataset contains negative numbers. Could not overlay the selected distribution.",
            )
        ]
    if n_stages > 1 and any(int(np.sum(np.isfinite(sm))) == 0 for _, _, sm in slices):
        return [
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_err"),
                title="Histogram",
                level="error",
                content="At least one of the stages contains no valid measurements.",
            )
        ]

    nodes: list[jasp.ResultNode] = []
    for st_i, st_lbl, st_mat in slices:
        st_vals = st_mat[np.isfinite(st_mat)]
        fit_params: dict[str, float] | None = None
        if opts.histogram_density_line:
            fit_res = _step_fit_stage_distribution(st_vals, opts.null_distribution, ())
            if not fit_res["ok"]:
                return [
                    jasp.CalloutNode(
                        id=slug(f"{id_prefix}_err"),
                        title="Histogram",
                        level="error",
                        content=str(fit_res["error"]),
                    )
                ]
            fit_params = fit_res["params"]

        plot_title = f"Histogram ({st_lbl})" if n_stages > 1 else "Histogram"
        chart = _build_histogram_chart(
            st_vals,
            opts.histogram_bin_number,
            opts.histogram_bin_boundary_direction,
            opts.histogram_density_line,
            opts.null_distribution,
            fit_params,
            title=st_lbl if n_stages > 1 else "",
            meas_unit=meas_unit,
        )
        nodes.append(_make_plot_node(report, f"{id_prefix}_s{st_i}", plot_title, chart, width=540, height=340))
    return nodes


def _build_probability_nodes(
    report: jasp.Report,
    mat: np.ndarray,
    stages: list[str | None] | None,
    opts: ProcessCapabilityStudiesOptions,
    id_prefix: str = "prob",
    include_table: bool = True,
    meas_unit: str | None = None,
) -> list[jasp.ResultNode]:
    """Build Probability table and plot node(s) for Normal and all 8 Non-Normal distributions."""
    dist = opts.null_distribution
    dist_title = _PROB_DISPLAY_NAMES.get(dist, dist)
    slices = _stage_slices(mat, stages)
    n_stages = len(slices)
    all_fin = mat[np.isfinite(mat)]

    if len(all_fin) < 2:
        return [
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_err"),
                title="Probability plot",
                level="error",
                content=f"Need at least 2 measurements to calculate probability table/plot. {len(all_fin)} measurement(s) detected.",
            )
        ]
    if n_stages > 1 and any(int(np.sum(np.isfinite(sm))) == 0 for _, _, sm in slices):
        return [
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_err"),
                title="Probability plot",
                level="error",
                content="At least one of the stages contains no valid measurements.",
            )
        ]
    if dist in ("lognormal", "weibull", "3ParameterLognormal", "3ParameterWeibull", "gamma", "loglogistic", "exponential") and bool(np.any(all_fin < 0.0)):
        return [
            jasp.CalloutNode(
                id=slug(f"{id_prefix}_err"),
                title="Probability plot",
                level="error",
                content="Dataset contains negative numbers. Not compatible with the selected distribution.",
            )
        ]
    dom_err = _fit_domain_error(dist, all_fin)
    if dom_err is not None:
        return [jasp.CalloutNode(id=slug(f"{id_prefix}_err"), title="Probability plot", level="error", content=dom_err)]

    stage_results: list[tuple[int, str, dict[str, Any]]] = []
    for st_i, st_lbl, st_mat in slices:
        st_vals = st_mat[np.isfinite(st_mat)]
        res = _step_stage_probability_analysis(st_vals, dist, opts.probability_plot_rank_method)
        if not res["ok"]:
            return [
                jasp.CalloutNode(
                    id=slug(f"{id_prefix}_err"),
                    title="Probability plot",
                    level="error",
                    content=str(res["error"]),
                )
            ]
        stage_results.append((st_i, st_lbl, res))

    nodes: list[jasp.ResultNode] = []

    if include_table:
        cols: list[jasp.TableColumn] = []
        if n_stages > 1:
            cols.append(jasp.TableColumn(key="stage", label="Stage", type="string"))
        cols.append(jasp.TableColumn(key="n", label="N", type="int"))
        if dist == "normal":
            cols.append(jasp.TableColumn(key="mean", label="Mean (μ)", type="number"))
            cols.append(jasp.TableColumn(key="sd", label="Std. dev. (σ)", type="number"))
        elif dist in ("lognormal", "3ParameterLognormal"):
            cols.append(jasp.TableColumn(key="mean", label="Log mean (μ)", type="number"))
            cols.append(jasp.TableColumn(key="sd", label="Log std. dev. (σ)", type="number"))
        elif dist == "exponential":
            cols.append(jasp.TableColumn(key="sd", label="Scale (θ)", type="number"))
        elif dist in ("logistic", "loglogistic"):
            cols.append(jasp.TableColumn(key="mean", label="Location", type="number"))
            cols.append(jasp.TableColumn(key="sd", label="Scale (θ)", type="number"))
        else:
            cols.append(jasp.TableColumn(key="mean", label="Shape (β)", type="number"))
            cols.append(jasp.TableColumn(key="sd", label="Scale (θ)", type="number"))
        if dist in ("3ParameterLognormal", "3ParameterWeibull"):
            cols.append(jasp.TableColumn(key="threshold", label="Threshold", type="number"))
        cols.append(jasp.TableColumn(key="ad", label="AD", type="number"))
        cols.append(jasp.TableColumn(key="p", label="p-value", type="pvalue"))

        rows: list[dict[str, Any]] = []
        bl: dict[str, Any] | None = None
        for idx_s, (_, st_lbl, r) in enumerate(stage_results):
            p = r["params"]
            cur: dict[str, Any] = {
                "n": int(r["n"]),
                "mean": safe_float(p.get("beta")),
                "sd": safe_float(p.get("theta")),
                "ad": safe_float(r["ad"]),
                "p": safe_float(r["p"]),
            }
            if dist in ("3ParameterLognormal", "3ParameterWeibull"):
                cur["threshold"] = safe_float(p.get("threshold"))
            if n_stages > 1:
                cur["stage"] = f"{st_lbl} (BL)" if idx_s == 0 else st_lbl
            rows.append(cur)
            if idx_s == 0:
                bl = cur
            elif bl is not None:
                chg: dict[str, Any] = {
                    "stage": f"Change ({st_lbl} vs. BL)",
                    "n": int(cur["n"]) - int(bl["n"]),
                    "mean": (cur["mean"] - bl["mean"]) if (cur["mean"] is not None and bl["mean"] is not None) else None,
                    "sd": (cur["sd"] - bl["sd"]) if (cur["sd"] is not None and bl["sd"] is not None) else None,
                    "ad": None,
                    "p": None,
                }
                if dist in ("3ParameterLognormal", "3ParameterWeibull"):
                    chg["threshold"] = (
                        cur["threshold"] - bl["threshold"]
                        if (cur.get("threshold") is not None and bl.get("threshold") is not None)
                        else None
                    )
                rows.append(chg)

        fns = [
            jasp.Footnote(
                id=slug(f"{id_prefix}_fn_ad"),
                text=f"The Anderson-Darling statistic (AD) is calculated against the {dist_title} distribution.",
            ),
            jasp.Footnote(
                id=slug(f"{id_prefix}_fn_ci"),
                text="Red dotted lines in the probability plot below represent a 95% confidence interval.",
            ),
        ]
        if n_stages > 1:
            fns.append(
                jasp.Footnote(
                    id=slug(f"{id_prefix}_fn_chg"),
                    text="Rows titled 'Change' concern changes of the respective stage in comparison to baseline (BL).",
                )
            )
        nodes.append(
            _make_table_node(
                f"{id_prefix}_table",
                f"Summary of test against the {dist_title} distribution",
                columns=cols,
                rows=rows,
                footnotes=fns,
            )
        )

    for st_i, st_lbl, r in stage_results:
        ptitle = f"Probability plot against {dist_title} distribution" + (f" ({st_lbl})" if n_stages > 1 else "")
        chart = _build_probability_plot_chart(
            r, dist, opts.probability_plot_grid_lines, title=st_lbl if n_stages > 1 else "", meas_unit=meas_unit
        )
        nodes.append(_make_plot_node(report, f"{id_prefix}_plot_s{st_i}", ptitle, chart, width=520, height=400))

    return nodes


# ---------------------------------------------------------------------------
# Normal Capability Analysis Builder
# ---------------------------------------------------------------------------


def _compute_normal_stage_metrics(
    stage_mat: np.ndarray,
    stage_stats: dict[str, Any],
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    target: float,
    usl: float,
) -> dict[str, Any]:
    """Compute all Normal capability indices, CIs, Z-levels, and PPMs for one stage."""
    all_fin = stage_mat[np.isfinite(stage_mat)]
    n = int(stage_stats["n"])
    sdo = float(stage_stats["sdo"])
    process_mean = float(opts.historical_mean_value) if opts.historical_mean else float(stage_stats["mean"])
    sdw = float(opts.historical_std_dev_value) if opts.historical_std_dev else stage_stats["sdw"]
    df_within = None if opts.historical_std_dev else stage_stats["df_within"]

    has_lsl = opts.lower_specification_limit
    has_usl = opts.upper_specification_limit
    has_target = opts.target
    lsl_b = opts.lower_specification_limit_boundary
    usl_b = opts.upper_specification_limit_boundary

    ci_level = float(opts.process_capability_table_ci_level)
    ci_alpha = 1.0 - ci_level
    z_ci = float(stats.norm.ppf(1.0 - ci_alpha / 2.0))

    # --- Within capability indices ---
    sdw_ok = sdw is not None and math.isfinite(sdw) and sdw > 0.0
    cp = (usl - lsl) / (6.0 * sdw) if (sdw_ok and has_lsl and has_usl and not (lsl_b or usl_b)) else None  # type: ignore[operator]
    cpl = (process_mean - lsl) / (3.0 * sdw) if (sdw_ok and has_lsl and not lsl_b) else None  # type: ignore[operator]
    cpu = (usl - process_mean) / (3.0 * sdw) if (sdw_ok and has_usl and not usl_b) else None  # type: ignore[operator]
    if has_lsl and has_usl:
        if not sdw_ok or (lsl_b and usl_b):
            cpk = None
        else:
            active_c = [v for v in (cpl, cpu) if v is not None]
            cpk = min(active_c) if active_c else None
    elif has_lsl:
        cpk = cpl
    else:
        cpk = cpu

    cplci = cpuci = cpklci = cpkuci = None
    if opts.process_capability_table_ci and df_within is not None and df_within > 0.0:
        if cp is not None:
            cplci = cp * math.sqrt(float(stats.chi2.ppf(ci_alpha / 2.0, df_within)) / df_within)
            cpuci = cp * math.sqrt(float(stats.chi2.ppf(1.0 - ci_alpha / 2.0, df_within)) / df_within)
        if cpk is not None and n > 0:
            se_cpk = math.sqrt(1.0 / (9.0 * n) + (cpk * cpk) / (2.0 * df_within))
            cpklci = cpk - z_ci * se_cpk
            cpkuci = cpk + z_ci * se_cpk

    z_st = 3.0 * cpk if cpk is not None else None
    p_low_w = float(stats.norm.sf((process_mean - lsl) / sdw)) if (sdw_ok and has_lsl and not lsl_b) else None  # type: ignore[operator]
    p_high_w = float(stats.norm.sf((usl - process_mean) / sdw)) if (sdw_ok and has_usl and not usl_b) else None  # type: ignore[operator]
    w_probs = [p for p in (p_low_w, p_high_w) if p is not None]
    p_tot_w = sum(w_probs) if w_probs else None
    z_bench_st = float(stats.norm.isf(p_tot_w)) if (p_tot_w is not None and math.isfinite(p_tot_w)) else None

    # --- Overall performance indices ---
    sdo_ok = math.isfinite(sdo) and sdo > 0.0
    pp = (usl - lsl) / (6.0 * sdo) if (sdo_ok and has_lsl and has_usl and not (lsl_b or usl_b)) else None
    ppl = (process_mean - lsl) / (3.0 * sdo) if (sdo_ok and has_lsl and not lsl_b) else None
    ppu = (usl - process_mean) / (3.0 * sdo) if (sdo_ok and has_usl and not usl_b) else None
    if has_lsl and has_usl:
        if not sdo_ok or (lsl_b and usl_b):
            ppk = None
        else:
            active_p = [v for v in (ppl, ppu) if v is not None]
            ppk = min(active_p) if active_p else None
    elif has_lsl:
        ppk = ppl
    else:
        ppk = ppu

    cpm = None
    if has_target and n > 0 and not (lsl_b and usl_b):
        tau = math.sqrt(float(np.sum((all_fin - target) ** 2)) / float(n))
        if tau > 0.0:
            if has_lsl and has_usl:
                mid = 0.5 * (usl + lsl)
                if target == mid:
                    cpm = (usl - lsl) / (6.0 * tau)
                else:
                    cpm = min(target - lsl, usl - target) / (3.0 * tau)
            elif has_usl:
                cpm = (usl - target) / (3.0 * tau)
            elif has_lsl:
                cpm = (target - lsl) / (3.0 * tau)

    pplci = ppuci = ppklci = ppkuci = cpmlci = cpmuci = None
    if opts.process_capability_table_ci and n > 1:
        df_o = float(n - 1)
        if pp is not None:
            pplci = pp * math.sqrt(float(stats.chi2.ppf(ci_alpha / 2.0, df_o)) / df_o)
            ppuci = pp * math.sqrt(float(stats.chi2.ppf(1.0 - ci_alpha / 2.0, df_o)) / df_o)
        if ppk is not None:
            se_ppk = math.sqrt(1.0 / (9.0 * n) + (ppk * ppk) / (2.0 * df_o))
            ppklci = ppk - z_ci * se_ppk
            ppkuci = ppk + z_ci * se_ppk
        if cpm is not None and sdo_ok:
            a = (process_mean - target) / sdo
            df_cpm = (n * ((1.0 + a * a) ** 2)) / (1.0 + 2.0 * a * a)
            if df_cpm > 0.0:
                cpmlci = cpm * math.sqrt(float(stats.chi2.ppf(ci_alpha / 2.0, df_cpm)) / df_cpm)
                cpmuci = cpm * math.sqrt(float(stats.chi2.ppf(1.0 - ci_alpha / 2.0, df_cpm)) / df_cpm)

    z_lt = 3.0 * ppk if ppk is not None else None
    p_low_o = float(stats.norm.sf((process_mean - lsl) / sdo)) if (sdo_ok and has_lsl and not lsl_b) else None
    p_high_o = float(stats.norm.sf((usl - process_mean) / sdo)) if (sdo_ok and has_usl and not usl_b) else None
    o_probs = [p for p in (p_low_o, p_high_o) if p is not None]
    p_tot_o = sum(o_probs) if o_probs else None
    z_bench_lt = float(stats.norm.isf(p_tot_o)) if (p_tot_o is not None and math.isfinite(p_tot_o)) else None

    # --- Non-conformance PPMs ---
    obs_lsl = (1e6 * float(np.sum(all_fin < lsl)) / n) if (has_lsl and n > 0) else None
    obs_usl = (1e6 * float(np.sum(all_fin > usl)) / n) if (has_usl and n > 0) else None
    obs_active = [v for v in (obs_lsl, obs_usl) if v is not None]
    obs_tot = sum(obs_active) if obs_active else None

    eo_lsl = 1e6 * p_low_o if p_low_o is not None else None
    eo_usl = 1e6 * p_high_o if p_high_o is not None else None
    eo_tot = 1e6 * p_tot_o if p_tot_o is not None else None

    ew_lsl = 1e6 * p_low_w if p_low_w is not None else None
    ew_usl = 1e6 * p_high_w if p_high_w is not None else None
    ew_tot = 1e6 * p_tot_w if p_tot_w is not None else None

    return {
        "n": n,
        "mean": process_mean,
        "sdo": sdo,
        "sdw": sdw,
        "cp": cp,
        "cplci": cplci,
        "cpuci": cpuci,
        "cpl": cpl,
        "cpu": cpu,
        "cpk": cpk,
        "cpklci": cpklci,
        "cpkuci": cpkuci,
        "zSt": z_st,
        "zBenchSt": z_bench_st,
        "pp": pp,
        "pplci": pplci,
        "ppuci": ppuci,
        "ppl": ppl,
        "ppu": ppu,
        "ppk": ppk,
        "ppklci": ppklci,
        "ppkuci": ppkuci,
        "zLt": z_lt,
        "zBenchLt": z_bench_lt,
        "cpm": cpm,
        "cpmlci": cpmlci,
        "cpmuci": cpmuci,
        "observed": (obs_lsl, obs_usl, obs_tot),
        "expOverall": (eo_lsl, eo_usl, eo_tot),
        "expWithin": (ew_lsl, ew_usl, ew_tot),
    }


def _diff_opt(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return None
    return a - b


def _build_normal_capability_nodes(
    report: jasp.Report,
    mat: np.ndarray,
    stages: list[str | None] | None,
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    target: float,
    usl: float,
    include_plot: bool,
    include_tables: bool,
    id_prefix: str = "cap_norm",
    meas_unit: str | None = None,
) -> list[jasp.ResultNode]:
    """Build Normal Process Capability Summary, Plot, Within, Overall, and Non-conformance nodes."""
    slices = _stage_slices(mat, stages)
    n_stages = len(slices)
    within_valid = _within_process_valid(opts.data_transformation)
    has_lsl = opts.lower_specification_limit
    has_usl = opts.upper_specification_limit
    has_target = opts.target
    lsl_b = opts.lower_specification_limit_boundary
    usl_b = opts.upper_specification_limit_boundary
    lsl_title = "LB" if lsl_b else "LSL"
    usl_title = "UB" if usl_b else "USL"
    ci_pct = f"{opts.process_capability_table_ci_level * 100:g}%"

    # Compute per-stage stats via cached step (loop OUTSIDE step!)
    stage_metrics: list[tuple[int, str, np.ndarray, dict[str, Any]]] = []
    for st_i, st_lbl, st_mat in slices:
        st_stats = _step_stage_normal_stats(
            st_mat,
            opts.control_chart_sd_estimation_method_group_size_larger_than_one,
            opts.control_chart_sd_estimation_method_group_size_equal_one,
            opts.control_chart_sd_estimation_method_mean_moving_range_length,
            opts.control_chart_sd_unbiasing_constant,
        )
        m = _compute_normal_stage_metrics(st_mat, st_stats, opts, lsl=lsl, target=target, usl=usl)
        stage_metrics.append((st_i, st_lbl, st_mat, m))

    nodes: list[jasp.ResultNode] = []

    # 1. Process Summary Table
    if include_tables:
        sum_cols: list[jasp.TableColumn] = []
        if n_stages > 1:
            sum_cols.append(jasp.TableColumn(key="stage", label="Stage", type="string"))
        if has_lsl:
            sum_cols.append(jasp.TableColumn(key="lsl", label=lsl_title, type="number"))
        if has_target:
            sum_cols.append(jasp.TableColumn(key="target", label="Target", type="number"))
        if has_usl:
            sum_cols.append(jasp.TableColumn(key="usl", label=usl_title, type="number"))
        sum_cols.extend(
            [
                jasp.TableColumn(key="n", label="Sample size", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="Std. dev. (total)", type="number"),
            ]
        )
        if within_valid:
            sum_cols.append(jasp.TableColumn(key="sdw", label="Std. dev. (within)", type="number"))

        sum_rows: list[dict[str, Any]] = []
        sum_fns: list[jasp.Footnote] = []
        if n_stages > 1:
            sum_fns.append(
                jasp.Footnote(
                    id=slug(f"{id_prefix}_sum_chg"),
                    text="Rows titled 'Change' concern changes of the respective stage in comparison to baseline (BL).",
                )
            )
        missing_sdw = False
        bl_m: dict[str, Any] | None = None
        for idx_s, (_, st_lbl, _, m) in enumerate(stage_metrics):
            if within_valid and m["sdw"] is None and not opts.historical_std_dev:
                missing_sdw = True
            row: dict[str, Any] = {
                "lsl": lsl if has_lsl else None,
                "target": target if has_target else None,
                "usl": usl if has_usl else None,
                "n": int(m["n"]),
                "mean": safe_float(m["mean"]),
                "sd": safe_float(m["sdo"]),
                "sdw": safe_float(m["sdw"]),
            }
            if n_stages > 1:
                row["stage"] = f"{st_lbl} (BL)" if idx_s == 0 else st_lbl
            sum_rows.append(row)
            if idx_s == 0:
                bl_m = m
            elif bl_m is not None:
                sum_rows.append(
                    {
                        "stage": f"Change ({st_lbl} vs. BL)",
                        "lsl": None,
                        "target": None,
                        "usl": None,
                        "n": int(m["n"]) - int(bl_m["n"]),
                        "mean": safe_float(_diff_opt(m["mean"], bl_m["mean"])),
                        "sd": safe_float(_diff_opt(m["sdo"], bl_m["sdo"])),
                        "sdw": safe_float(_diff_opt(m["sdw"], bl_m["sdw"])),
                    }
                )
        if missing_sdw:
            sum_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_sum_sdw_na"), text="The within std. dev. could not be calculated."))
        if opts.historical_std_dev:
            sum_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_sum_hsd"), text="The within std. dev. is based on a historical value."))
        if opts.historical_mean:
            sum_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_sum_hmean"), text="The mean is based on a historical value."))

        nodes.append(
            _make_table_node(
                f"{id_prefix}_summary",
                "Process summary",
                columns=sum_cols,
                rows=sum_rows,
                footnotes=sum_fns,
            )
        )

    # 2. Process Capability Plot
    if include_plot and (has_lsl or has_usl):
        all_fin = mat[np.isfinite(mat)]
        if len(all_fin) < 1:
            nodes.append(jasp.CalloutNode(id=slug(f"{id_prefix}_plot_err"), title="Capability of the process", level="error", content="No valid measurements detected."))
        elif len(all_fin) < 2 and opts.process_capability_plot_distributions:
            nodes.append(
                jasp.CalloutNode(
                    id=slug(f"{id_prefix}_plot_err"),
                    title="Capability of the process",
                    level="error",
                    content=f"Need at least 2 measurements to fit distribution. {len(all_fin)} measurement(s) detected.",
                )
            )
        elif n_stages > 1 and any(int(np.sum(np.isfinite(sm))) == 0 for _, _, sm, _ in stage_metrics):
            nodes.append(
                jasp.CalloutNode(
                    id=slug(f"{id_prefix}_plot_err"),
                    title="Capability of the process",
                    level="error",
                    content="At least one of the stages contains no valid measurements.",
                )
            )
        else:
            for st_i, st_lbl, st_mat, m in stage_metrics:
                ptitle = "Capability of the process" + (f" ({st_lbl})" if n_stages > 1 else "")
                chart = _build_capability_plot_chart(
                    st_mat[np.isfinite(st_mat)],
                    "normal",
                    opts,
                    lsl=lsl,
                    target=target,
                    usl=usl,
                    within_valid=within_valid,
                    process_mean=m["mean"],
                    sdo=m["sdo"],
                    sdw=m["sdw"],
                    non_normal_params=None,
                    title=st_lbl if n_stages > 1 else "",
                    meas_unit=meas_unit,
                )
                nodes.append(_make_plot_node(report, f"{id_prefix}_plot_s{st_i}", ptitle, chart, width=580, height=360))

    # 3. Within & Overall & Performance Tables
    if include_tables:
        if not has_lsl and not has_usl:
            msg_fn = "Set at least one specification limit (upper or lower) to start the analysis."
            if within_valid:
                nodes.append(
                    jasp.TableNode(
                        id=slug(f"{id_prefix}_within"),
                        title="Process capability (within)",
                        columns=[jasp.TableColumn(key="cpk", label="Cpk", type="number")],
                        rows=[],
                        footnotes=[jasp.Footnote(id=slug(f"{id_prefix}_w_fn_nospec"), text=msg_fn)],
                    )
                )
            nodes.append(
                jasp.TableNode(
                    id=slug(f"{id_prefix}_overall"),
                    title="Process performance (total)",
                    columns=[jasp.TableColumn(key="ppk", label="Ppk", type="number")],
                    rows=[],
                    footnotes=[jasp.Footnote(id=slug(f"{id_prefix}_o_fn_nospec"), text=msg_fn)],
                )
            )
            nodes.append(
                jasp.TableNode(
                    id=slug(f"{id_prefix}_perf"),
                    title="Non-conformance statistics",
                    columns=[jasp.TableColumn(key="source", label="", type="string")],
                    rows=[],
                    footnotes=[jasp.Footnote(id=slug(f"{id_prefix}_p_fn_nospec"), text=msg_fn)],
                )
            )
            return nodes

        # --- Within Capability Table ---
        if within_valid:
            w_cols: list[jasp.TableColumn] = []
            if n_stages > 1:
                w_cols.append(jasp.TableColumn(key="stage", label="Stage", type="string"))
            if has_lsl and has_usl:
                w_cols.append(jasp.TableColumn(key="cp", label="Cp", type="number"))
                if opts.process_capability_table_ci and not (lsl_b or usl_b):
                    w_cols.append(jasp.TableColumn(key="cplci", label="Lower", type="number", overtitle=f"{ci_pct} CI for Cp"))
                    w_cols.append(jasp.TableColumn(key="cpuci", label="Upper", type="number", overtitle=f"{ci_pct} CI for Cp"))
            if has_lsl:
                w_cols.append(jasp.TableColumn(key="cpl", label="CpL", type="number"))
            if has_usl:
                w_cols.append(jasp.TableColumn(key="cpu", label="CpU", type="number"))
            w_cols.append(jasp.TableColumn(key="cpk", label="Cpk", type="number"))
            if opts.process_capability_table_ci and not (lsl_b and usl_b):
                w_cols.append(jasp.TableColumn(key="cpklci", label="Lower", type="number", overtitle=f"{ci_pct} CI for Cpk"))
                w_cols.append(jasp.TableColumn(key="cpkuci", label="Upper", type="number", overtitle=f"{ci_pct} CI for Cpk"))
            if opts.process_capability_table_z:
                w_cols.append(jasp.TableColumn(key="zSt", label="Z (ST)", type="number"))
            if opts.process_capability_table_z_bench:
                w_cols.append(jasp.TableColumn(key="zBenchSt", label="Z.bench (ST)", type="number"))

            w_rows: list[dict[str, Any]] = []
            bl_w: dict[str, Any] | None = None
            w_keys = ("cp", "cplci", "cpuci", "cpl", "cpu", "cpk", "cpklci", "cpkuci", "zSt", "zBenchSt")
            for idx_s, (_, st_lbl, _, m) in enumerate(stage_metrics):
                row = {k: safe_float(m[k]) for k in w_keys}
                if n_stages > 1:
                    row["stage"] = f"{st_lbl} (BL)" if idx_s == 0 else st_lbl
                w_rows.append(row)
                if idx_s == 0:
                    bl_w = m
                elif bl_w is not None:
                    chg_row: dict[str, Any] = {"stage": f"Change ({st_lbl} vs. BL)"}
                    for k in w_keys:
                        if k.endswith("ci"):
                            chg_row[k] = None
                        else:
                            chg_row[k] = safe_float(_diff_opt(m[k], bl_w[k]))
                    w_rows.append(chg_row)

            w_fns: list[jasp.Footnote] = []
            if n_stages > 1:
                w_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_w_chg"), text="Rows titled 'Change' concern changes of the respective stage in comparison to baseline (BL)."))
            if lsl_b or usl_b:
                w_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_w_bnd"), text="Blank statistics were not calculated because the relevant specification limit is not set or set as boundary."))
            if opts.process_capability_table_ci and opts.historical_std_dev:
                w_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_w_hci"), text="Confidence intervals for Cp and Cpk are not computed when a historical standard deviation is used."))

            nodes.append(
                _make_table_node(
                    f"{id_prefix}_within",
                    "Process capability (within)",
                    columns=w_cols,
                    rows=w_rows,
                    footnotes=w_fns,
                )
            )

        # --- Overall Performance Table ---
        o_cols: list[jasp.TableColumn] = []
        if n_stages > 1:
            o_cols.append(jasp.TableColumn(key="stage", label="Stage", type="string"))
        if has_lsl and has_usl:
            o_cols.append(jasp.TableColumn(key="pp", label="Pp", type="number"))
            if opts.process_capability_table_ci and not (lsl_b or usl_b):
                o_cols.append(jasp.TableColumn(key="pplci", label="Lower", type="number", overtitle=f"{ci_pct} CI for Pp"))
                o_cols.append(jasp.TableColumn(key="ppuci", label="Upper", type="number", overtitle=f"{ci_pct} CI for Pp"))
        if has_lsl:
            o_cols.append(jasp.TableColumn(key="ppl", label="PpL", type="number"))
        if has_usl:
            o_cols.append(jasp.TableColumn(key="ppu", label="PpU", type="number"))
        o_cols.append(jasp.TableColumn(key="ppk", label="Ppk", type="number"))
        if opts.process_capability_table_ci and not (lsl_b and usl_b):
            o_cols.append(jasp.TableColumn(key="ppklci", label="Lower", type="number", overtitle=f"{ci_pct} CI for Ppk"))
            o_cols.append(jasp.TableColumn(key="ppkuci", label="Upper", type="number", overtitle=f"{ci_pct} CI for Ppk"))
        if opts.process_capability_table_z:
            o_cols.append(jasp.TableColumn(key="zLt", label="Z (LT)", type="number"))
        if opts.process_capability_table_z_bench:
            o_cols.append(jasp.TableColumn(key="zBenchLt", label="Z.bench (LT)", type="number"))
        if has_target:
            o_cols.append(jasp.TableColumn(key="cpm", label="Cpm", type="number"))
            if opts.process_capability_table_ci and not (lsl_b and usl_b):
                o_cols.append(jasp.TableColumn(key="cpmlci", label="Lower", type="number", overtitle=f"{ci_pct} CI for Cpm"))
                o_cols.append(jasp.TableColumn(key="cpmuci", label="Upper", type="number", overtitle=f"{ci_pct} CI for Cpm"))

        o_rows: list[dict[str, Any]] = []
        bl_o: dict[str, Any] | None = None
        o_keys = ("pp", "pplci", "ppuci", "ppl", "ppu", "ppk", "ppklci", "ppkuci", "zLt", "zBenchLt", "cpm", "cpmlci", "cpmuci")
        for idx_s, (_, st_lbl, _, m) in enumerate(stage_metrics):
            row = {k: safe_float(m[k]) for k in o_keys}
            if n_stages > 1:
                row["stage"] = f"{st_lbl} (BL)" if idx_s == 0 else st_lbl
            o_rows.append(row)
            if idx_s == 0:
                bl_o = m
            elif bl_o is not None:
                chg_row = {"stage": f"Change ({st_lbl} vs. BL)"}
                for k in o_keys:
                    if k.endswith("ci"):
                        chg_row[k] = None
                    else:
                        chg_row[k] = safe_float(_diff_opt(m[k], bl_o[k]))
                o_rows.append(chg_row)

        o_fns: list[jasp.Footnote] = []
        if n_stages > 1:
            o_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_o_chg"), text="Rows titled 'Change' concern changes of the respective stage in comparison to baseline (BL)."))
        if lsl_b or usl_b:
            o_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_o_bnd"), text="Blank statistics were not calculated because the relevant specification limit is not set or set as boundary."))

        nodes.append(
            _make_table_node(
                f"{id_prefix}_overall",
                "Process performance (total)",
                columns=o_cols,
                rows=o_rows,
                footnotes=o_fns,
            )
        )

        # --- Non-Conformance Statistics Table ---
        p_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="rowNames", label="", type="string")]
        row_labels = [f"ppm < {lsl_title}", f"ppm > {usl_title}", "ppm total"]
        p_rows: list[dict[str, Any]] = [{"rowNames": lbl} for lbl in row_labels]
        bl_perf: dict[str, tuple[float | None, float | None, float | None]] | None = None

        for idx_s, (st_i, st_lbl, _, m) in enumerate(stage_metrics):
            ov = f"{st_lbl} (BL)" if (n_stages > 1 and idx_s == 0) else (st_lbl if n_stages > 1 else None)
            obs_k = f"observed{st_i}"
            eo_k = f"expOverall{st_i}"
            ew_k = f"expWithin{st_i}"
            p_cols.append(jasp.TableColumn(key=obs_k, label="Observed", type="number", overtitle=ov))
            p_cols.append(jasp.TableColumn(key=eo_k, label="Expected total", type="number", overtitle=ov))
            if within_valid:
                p_cols.append(jasp.TableColumn(key=ew_k, label="Expected within", type="number", overtitle=ov))
            for r_idx in range(3):
                p_rows[r_idx][obs_k] = safe_float(m["observed"][r_idx])
                p_rows[r_idx][eo_k] = safe_float(m["expOverall"][r_idx])
                if within_valid:
                    p_rows[r_idx][ew_k] = safe_float(m["expWithin"][r_idx])
            if idx_s == 0:
                bl_perf = {"observed": m["observed"], "expOverall": m["expOverall"], "expWithin": m["expWithin"]}
            elif bl_perf is not None:
                ov_c = f"Change ({st_lbl} vs. BL)"
                obs_ck = f"observedComparison{st_i}"
                eo_ck = f"expOverallComparison{st_i}"
                ew_ck = f"expWithinComparison{st_i}"
                p_cols.append(jasp.TableColumn(key=obs_ck, label="Observed", type="number", overtitle=ov_c))
                p_cols.append(jasp.TableColumn(key=eo_ck, label="Expected total", type="number", overtitle=ov_c))
                if within_valid:
                    p_cols.append(jasp.TableColumn(key=ew_ck, label="Expected within", type="number", overtitle=ov_c))
                for r_idx in range(3):
                    p_rows[r_idx][obs_ck] = safe_float(_diff_opt(m["observed"][r_idx], bl_perf["observed"][r_idx]))
                    p_rows[r_idx][eo_ck] = safe_float(_diff_opt(m["expOverall"][r_idx], bl_perf["expOverall"][r_idx]))
                    if within_valid:
                        p_rows[r_idx][ew_ck] = safe_float(_diff_opt(m["expWithin"][r_idx], bl_perf["expWithin"][r_idx]))

        p_fns: list[jasp.Footnote] = []
        if n_stages > 1:
            p_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_p_chg"), text="Columns titled 'Change' concern changes of the respective stage in comparison to baseline (BL)."))
        if lsl_b or usl_b:
            p_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_p_bnd"), text="Blank statistics were not calculated because the relevant specification limit is not set or set as boundary."))

        nodes.append(
            _make_table_node(
                f"{id_prefix}_perf",
                "Non-conformance statistics",
                columns=p_cols,
                rows=p_rows,
                footnotes=p_fns,
            )
        )

    return nodes


# ---------------------------------------------------------------------------
# Non-Normal Capability Analysis Builder (all 8 distributions)
# ---------------------------------------------------------------------------


def _compute_non_normal_stage_metrics(
    stage_vals: np.ndarray,
    dist: str,
    fit_ok: bool,
    params: dict[str, float] | None,
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    usl: float,
) -> dict[str, Any]:
    """Compute Non-Normal capability indices (percentile or nonConformance/zScore) & PPMs."""
    fin = stage_vals[np.isfinite(stage_vals)]
    n = int(len(fin))
    mean_v = float(np.mean(fin)) if n > 0 else float("nan")
    sd_v = float(np.std(fin, ddof=1)) if n > 1 else float("nan")

    has_lsl = opts.lower_specification_limit
    has_usl = opts.upper_specification_limit
    lsl_b = opts.lower_specification_limit_boundary
    usl_b = opts.upper_specification_limit_boundary

    # Observed PPMs always computed even if distribution fit failed on this stage
    obs_lsl = (1e6 * float(np.sum(fin < lsl)) / n) if (has_lsl and n > 0) else None
    obs_usl = (1e6 * float(np.sum(fin > usl)) / n) if (has_usl and n > 0) else None
    obs_active = [v for v in (obs_lsl, obs_usl) if v is not None]
    obs_tot = sum(obs_active) if obs_active else None

    if not fit_ok or params is None:
        return {
            "n": n,
            "mean": mean_v,
            "sd": sd_v,
            "beta": None,
            "theta": None,
            "threshold": None,
            "pp": None,
            "ppl": None,
            "ppu": None,
            "ppk": None,
            "observed": (obs_lsl, obs_usl, obs_tot),
            "expOverall": (None, None, None),
        }

    method = opts.non_normal_method  # "percentile" or "nonConformance"
    ppl = ppu = pp = None
    z_lsl = z_usl = None
    x_lo = x_med = x_hi = None

    if method == "percentile":
        x_lo = float(_dist_ppf(dist, 0.00135, params))
        x_med = float(_dist_ppf(dist, 0.5, params))
        x_hi = float(_dist_ppf(dist, 0.99865, params))
        if has_lsl and not lsl_b and (x_med - x_lo) != 0.0:
            ppl = (x_med - lsl) / (x_med - x_lo)
        if has_usl and not usl_b and (x_hi - x_med) != 0.0:
            ppu = (usl - x_med) / (x_hi - x_med)
        if has_lsl and has_usl and not (lsl_b or usl_b) and (x_hi - x_lo) != 0.0:
            pp = (usl - lsl) / (x_hi - x_lo)
    else:  # nonConformance / zScore
        if has_lsl and not lsl_b:
            p_bl, p_al = _dist_cdf_sf_scalar(dist, lsl, params)
            z_lsl = _normal_quantile_from_tails(p_bl, p_al)
            ppl = -z_lsl / 3.0
        if has_usl and not usl_b:
            p_bu, p_au = _dist_cdf_sf_scalar(dist, usl, params)
            z_usl = _normal_quantile_from_tails(p_bu, p_au)
            ppu = z_usl / 3.0
        if has_lsl and has_usl and not (lsl_b or usl_b) and z_lsl is not None and z_usl is not None:
            pp = (z_usl - z_lsl) / 6.0

    active_p = [v for v in (ppl, ppu) if v is not None]
    ppk = min(active_p) if active_p else None

    eo_lsl = None
    if has_lsl and not lsl_b:
        p_bl, _ = _dist_cdf_sf_scalar(dist, lsl, params)
        eo_lsl = 1e6 * p_bl
    eo_usl = None
    if has_usl and not usl_b:
        _, p_au = _dist_cdf_sf_scalar(dist, usl, params)
        eo_usl = 1e6 * p_au
    eo_active = [v for v in (eo_lsl, eo_usl) if v is not None]
    eo_tot = sum(eo_active) if (eo_active and not (lsl_b and usl_b)) else None

    return {
        "n": n,
        "mean": mean_v,
        "sd": sd_v,
        "beta": safe_float(params.get("beta")),
        "theta": safe_float(params.get("theta")),
        "threshold": safe_float(params.get("threshold")),
        "pp": safe_float(pp),
        "ppl": safe_float(ppl),
        "ppu": safe_float(ppu),
        "ppk": safe_float(ppk),
        "observed": (obs_lsl, obs_usl, obs_tot),
        "expOverall": (eo_lsl, eo_usl, eo_tot),
    }


def _build_non_normal_capability_nodes(
    report: jasp.Report,
    mat: np.ndarray,
    stages: list[str | None] | None,
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    target: float,
    usl: float,
    include_plot: bool,
    include_tables: bool,
    id_prefix: str = "cap_nn",
    meas_unit: str | None = None,
) -> list[jasp.ResultNode]:
    """Build Non-Normal Process Capability Plot, Summary, Performance, and Non-conformance nodes."""
    dist = opts.non_normal_distribution
    dist_name = _NON_NORMAL_DISPLAY_NAMES.get(dist, dist)
    slices = _stage_slices(mat, stages)
    n_stages = len(slices)
    has_lsl = opts.lower_specification_limit
    has_usl = opts.upper_specification_limit
    has_target = opts.target
    lsl_b = opts.lower_specification_limit_boundary
    usl_b = opts.upper_specification_limit_boundary
    lsl_title = "LB" if lsl_b else "LSL"
    usl_title = "UB" if usl_b else "USL"

    fix_arg = _build_fix_arg(dist, opts)
    fix_items = tuple(sorted((k, float(v)) for k, v in fix_arg.items()))

    # Fit each stage independently via cached step (loop OUTSIDE step!)
    stage_fits: list[tuple[int, str, np.ndarray, dict[str, Any]]] = []
    fit_errors: list[str] = []
    for st_i, st_lbl, st_mat in slices:
        st_vals = st_mat[np.isfinite(st_mat)]
        fit_res = _step_fit_stage_distribution(st_vals, dist, fix_items)
        if not fit_res["ok"]:
            fit_errors.append(
                f"Distribution fit unavailable for stage {st_lbl}: {fit_res['error']}"
                if n_stages > 1
                else str(fit_res["error"])
            )
        stage_fits.append((st_i, st_lbl, st_vals, fit_res))

    nodes: list[jasp.ResultNode] = []

    # 1. Process Capability Plot
    if include_plot and (has_lsl or has_usl):
        all_fin = mat[np.isfinite(mat)]
        if len(all_fin) < 1:
            nodes.append(jasp.CalloutNode(id=slug(f"{id_prefix}_plot_err"), title="Capability of the process", level="error", content="No valid measurements detected."))
        elif len(all_fin) < 2 and opts.process_capability_plot_distributions:
            nodes.append(
                jasp.CalloutNode(
                    id=slug(f"{id_prefix}_plot_err"),
                    title="Capability of the process",
                    level="error",
                    content=f"Need at least 2 measurements to fit distribution. {len(all_fin)} measurement(s) detected.",
                )
            )
        else:
            for st_i, st_lbl, st_vals, fit_res in stage_fits:
                ptitle = "Capability of the process" + (f" ({st_lbl})" if n_stages > 1 else "")
                if opts.process_capability_plot_distributions and not fit_res["ok"]:
                    nodes.append(
                        jasp.CalloutNode(
                            id=slug(f"{id_prefix}_plot_err_s{st_i}"),
                            title=ptitle,
                            level="error",
                            content=str(fit_res["error"]),
                        )
                    )
                    continue
                sdo_st = float(np.std(st_vals, ddof=1)) if len(st_vals) > 1 else 1.0
                mean_st = float(np.mean(st_vals)) if len(st_vals) > 0 else 0.0
                chart = _build_capability_plot_chart(
                    st_vals,
                    dist,
                    opts,
                    lsl=lsl,
                    target=target,
                    usl=usl,
                    within_valid=False,
                    process_mean=mean_st,
                    sdo=sdo_st,
                    sdw=None,
                    non_normal_params=fit_res["params"],
                    title=st_lbl if n_stages > 1 else "",
                    meas_unit=meas_unit,
                )
                nodes.append(_make_plot_node(report, f"{id_prefix}_plot_s{st_i}", ptitle, chart, width=580, height=360))

    # 2. Non-Normal Tables
    if include_tables:
        if not has_lsl and not has_usl:
            nodes.append(
                jasp.TableNode(
                    id=slug(f"{id_prefix}_summary"),
                    title="Process summary",
                    columns=[jasp.TableColumn(key="n", label="Sample size", type="int")],
                    rows=[],
                    footnotes=[
                        jasp.Footnote(
                            id=slug(f"{id_prefix}_nospec"),
                            text="Set at least one specification limit (upper or lower) to start the analysis.",
                        )
                    ],
                )
            )
            return nodes

        if n_stages == 1 and not stage_fits[0][3]["ok"]:
            nodes.append(
                jasp.CalloutNode(
                    id=slug(f"{id_prefix}_fit_err"),
                    title="Process summary",
                    level="error",
                    content=str(stage_fits[0][3]["error"]),
                )
            )
            return nodes

        metrics_list = [
            (st_i, st_lbl, _compute_non_normal_stage_metrics(st_vals, dist, fit_res["ok"], fit_res["params"], opts, lsl=lsl, usl=usl))
            for st_i, st_lbl, st_vals, fit_res in stage_fits
        ]

        # --- Summary Table ---
        sum_cols: list[jasp.TableColumn] = []
        if n_stages > 1:
            sum_cols.append(jasp.TableColumn(key="stage", label="Stage", type="string"))
        if has_lsl:
            sum_cols.append(jasp.TableColumn(key="lsl", label=lsl_title, type="number"))
        if has_target:
            sum_cols.append(jasp.TableColumn(key="target", label="Target", type="number"))
        if has_usl:
            sum_cols.append(jasp.TableColumn(key="usl", label=usl_title, type="number"))
        sum_cols.extend(
            [
                jasp.TableColumn(key="n", label="Sample size", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="Std. dev.", type="number"),
            ]
        )
        if dist == "exponential":
            sum_cols.append(jasp.TableColumn(key="theta", label="Scale (θ)", type="number"))
        elif dist in ("lognormal", "3ParameterLognormal"):
            sum_cols.append(jasp.TableColumn(key="beta", label="Log mean (μ)", type="number"))
            sum_cols.append(jasp.TableColumn(key="theta", label="Log std. dev. (σ)", type="number"))
        elif dist in ("logistic", "loglogistic"):
            sum_cols.append(jasp.TableColumn(key="beta", label="Location", type="number"))
            sum_cols.append(jasp.TableColumn(key="theta", label="Scale (θ)", type="number"))
        else:
            sum_cols.append(jasp.TableColumn(key="beta", label="Shape (β)", type="number"))
            sum_cols.append(jasp.TableColumn(key="theta", label="Scale (θ)", type="number"))
        if dist in ("3ParameterLognormal", "3ParameterWeibull"):
            sum_cols.append(jasp.TableColumn(key="threshold", label="Threshold", type="number"))

        sum_rows: list[dict[str, Any]] = []
        bl_m: dict[str, Any] | None = None
        for idx_s, (_, st_lbl, m) in enumerate(metrics_list):
            row: dict[str, Any] = {
                "lsl": lsl if has_lsl else None,
                "target": target if has_target else None,
                "usl": usl if has_usl else None,
                "n": int(m["n"]),
                "mean": safe_float(m["mean"]),
                "sd": safe_float(m["sd"]),
                "beta": safe_float(m["beta"]),
                "theta": safe_float(m["theta"]),
                "threshold": safe_float(m["threshold"]),
            }
            if n_stages > 1:
                row["stage"] = f"{st_lbl} (BL)" if idx_s == 0 else st_lbl
            sum_rows.append(row)
            if idx_s == 0:
                bl_m = m
            elif bl_m is not None:
                sum_rows.append(
                    {
                        "stage": f"Change ({st_lbl} vs. BL)",
                        "lsl": None,
                        "target": None,
                        "usl": None,
                        "n": int(m["n"]) - int(bl_m["n"]),
                        "mean": safe_float(_diff_opt(m["mean"], bl_m["mean"])),
                        "sd": safe_float(_diff_opt(m["sd"], bl_m["sd"])),
                        "beta": safe_float(_diff_opt(m["beta"], bl_m["beta"])),
                        "theta": safe_float(_diff_opt(m["theta"], bl_m["theta"])),
                        "threshold": safe_float(_diff_opt(m["threshold"], bl_m["threshold"])),
                    }
                )

        fn_parts: list[str] = []
        if n_stages > 1:
            fn_parts.append("Rows titled 'Change' concern changes of the respective stage in comparison to baseline (BL).")
        if fit_errors:
            fn_parts.extend(fit_errors)
        fn_parts.append(f"Calculations based on {dist_name} distribution.")
        if dist == "loglogistic":
            fn_parts.append("Location parameter is log-transformed.")
        if opts.historical_shape and dist in ("weibull", "3ParameterWeibull", "gamma"):
            fn_parts.append("The shape (β) is based on a historical value.")
        if opts.historical_scale and dist in ("weibull", "3ParameterWeibull", "gamma", "exponential", "logistic", "loglogistic"):
            fn_parts.append("The scale (θ) is based on a historical value.")
        if opts.historical_location and dist in ("logistic", "loglogistic"):
            fn_parts.append("The location parameter is based on a historical value.")
        if opts.historical_log_mean and dist in ("lognormal", "3ParameterLognormal"):
            fn_parts.append("The log mean (μ) is based on a historical value.")
        if opts.historical_log_std_dev and dist in ("lognormal", "3ParameterLognormal"):
            fn_parts.append("The log std. dev. (σ) is based on a historical value.")
        if opts.historical_threshold and dist in ("3ParameterWeibull", "3ParameterLognormal"):
            fn_parts.append("The threshold is based on a historical value.")

        nodes.append(
            _make_table_node(
                f"{id_prefix}_summary",
                "Process summary",
                columns=sum_cols,
                rows=sum_rows,
                footnotes=[jasp.Footnote(id=slug(f"{id_prefix}_sum_fn"), text=" ".join(fn_parts))],
            )
        )

        # --- Process Performance (Total) Table ---
        o_cols: list[jasp.TableColumn] = []
        if n_stages > 1:
            o_cols.append(jasp.TableColumn(key="stage", label="Stage", type="string"))
        if has_lsl and has_usl:
            o_cols.append(jasp.TableColumn(key="pp", label="Pp", type="number"))
        if has_lsl:
            o_cols.append(jasp.TableColumn(key="ppl", label="PpL", type="number"))
        if has_usl:
            o_cols.append(jasp.TableColumn(key="ppu", label="PpU", type="number"))
        o_cols.append(jasp.TableColumn(key="ppk", label="Ppk", type="number"))

        o_rows: list[dict[str, Any]] = []
        bl_o: dict[str, Any] | None = None
        for idx_s, (_, st_lbl, m) in enumerate(metrics_list):
            row = {k: safe_float(m[k]) for k in ("pp", "ppl", "ppu", "ppk")}
            if n_stages > 1:
                row["stage"] = f"{st_lbl} (BL)" if idx_s == 0 else st_lbl
            o_rows.append(row)
            if idx_s == 0:
                bl_o = m
            elif bl_o is not None:
                o_rows.append(
                    {
                        "stage": f"Change ({st_lbl} vs. BL)",
                        "pp": safe_float(_diff_opt(m["pp"], bl_o["pp"])),
                        "ppl": safe_float(_diff_opt(m["ppl"], bl_o["ppl"])),
                        "ppu": safe_float(_diff_opt(m["ppu"], bl_o["ppu"])),
                        "ppk": safe_float(_diff_opt(m["ppk"], bl_o["ppk"])),
                    }
                )

        o_fns: list[jasp.Footnote] = []
        if fit_errors:
            o_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_o_fiterr"), text=" ".join(fit_errors)))
        if n_stages > 1:
            o_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_o_chg"), text="Rows titled 'Change' concern changes of the respective stage in comparison to baseline (BL)."))
        if lsl_b or usl_b:
            o_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_o_bnd"), text="Blank statistics were not calculated because the relevant specification limit is not set or set as boundary."))

        nodes.append(
            _make_table_node(
                f"{id_prefix}_overall",
                "Process performance (total)",
                columns=o_cols,
                rows=o_rows,
                footnotes=o_fns,
            )
        )

        # --- Non-Conformance Statistics Table ---
        p_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="rowNames", label="", type="string")]
        row_labels = [f"ppm < {lsl_title}", f"ppm > {usl_title}", "Total ppm"]
        p_rows: list[dict[str, Any]] = [{"rowNames": lbl} for lbl in row_labels]
        bl_perf: dict[str, tuple[float | None, float | None, float | None]] | None = None

        for idx_s, (st_i, st_lbl, m) in enumerate(metrics_list):
            ov = f"{st_lbl} (BL)" if (n_stages > 1 and idx_s == 0) else (st_lbl if n_stages > 1 else None)
            obs_k = f"observed{st_i}"
            eo_k = f"expOverall{st_i}"
            p_cols.append(jasp.TableColumn(key=obs_k, label="Observed", type="number", overtitle=ov))
            p_cols.append(jasp.TableColumn(key=eo_k, label="Expected total", type="number", overtitle=ov))
            for r_idx in range(3):
                p_rows[r_idx][obs_k] = safe_float(m["observed"][r_idx])
                p_rows[r_idx][eo_k] = safe_float(m["expOverall"][r_idx])
            if idx_s == 0:
                bl_perf = {"observed": m["observed"], "expOverall": m["expOverall"]}
            elif bl_perf is not None:
                ov_c = f"Change ({st_lbl} vs. BL)"
                obs_ck = f"observedComparison{st_i}"
                eo_ck = f"expOverallComparison{st_i}"
                p_cols.append(jasp.TableColumn(key=obs_ck, label="Observed", type="number", overtitle=ov_c))
                p_cols.append(jasp.TableColumn(key=eo_ck, label="Expected total", type="number", overtitle=ov_c))
                for r_idx in range(3):
                    p_rows[r_idx][obs_ck] = safe_float(_diff_opt(m["observed"][r_idx], bl_perf["observed"][r_idx]))
                    p_rows[r_idx][eo_ck] = safe_float(_diff_opt(m["expOverall"][r_idx], bl_perf["expOverall"][r_idx]))

        p_fns: list[jasp.Footnote] = []
        if fit_errors:
            p_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_p_fiterr"), text=" ".join(fit_errors)))
        if n_stages > 1:
            p_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_p_chg"), text="Columns titled 'Change' concern changes of the respective stage in comparison to baseline (BL)."))
        if lsl_b or usl_b:
            p_fns.append(jasp.Footnote(id=slug(f"{id_prefix}_p_bnd"), text="Blank statistics were not calculated because the relevant specification limit is not set or set as boundary."))

        nodes.append(
            _make_table_node(
                f"{id_prefix}_perf",
                "Non-conformance statistics",
                columns=p_cols,
                rows=p_rows,
                footnotes=p_fns,
            )
        )

    return nodes


# ---------------------------------------------------------------------------
# Specification & Domain Validation Helper
# ---------------------------------------------------------------------------


def _validate_specs_and_domain(
    mat: np.ndarray,
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    target: float,
    usl: float,
) -> str | None:
    """Validate LSL/Target/USL ordering and non-normal domain (mirrors `.qcCapabilityAnalysis`)."""
    n_active = int(opts.upper_specification_limit) + int(opts.lower_specification_limit) + int(opts.target)
    if n_active >= 2:
        if opts.lower_specification_limit and opts.upper_specification_limit and usl < lsl:
            return "Lower specification limit must be smaller than upper specification limit."
        if opts.target:
            if (opts.upper_specification_limit and usl < target) or (opts.lower_specification_limit and lsl > target):
                return "Target outside of specification limits."
    if opts.capability_study_type == "nonNormalCapabilityAnalysis":
        fin = mat[np.isfinite(mat)]
        if opts.non_normal_distribution != "logistic" and bool(np.any(fin < 0.0)):
            return "Dataset contains negative numbers. Not compatible with the selected distribution."
    return None


# ---------------------------------------------------------------------------
# Report Mode Builder
# ---------------------------------------------------------------------------


def _build_report_mode(
    report: jasp.Report,
    mat: np.ndarray,
    stages: list[str | None] | None,
    stage_col_label: str,
    axis_labels: list[str] | None,
    x_axis_title: str,
    opts: ProcessCapabilityStudiesOptions,
    *,
    lsl: float,
    target: float,
    usl: float,
    plot_notes: list[str],
    meas_unit: str | None = None,
    is_temporal_labels: bool = False,
) -> None:
    """Build structured NEO Process Capability Report when `opts.report` is True."""
    report_title = (
        opts.report_title_text.strip()
        if (opts.report_title and opts.report_title_text.strip())
        else "Process Capability Report"
    )
    children: list[jasp.ResultNode] = []

    if opts.report_meta_data:
        meta_fields = [
            (opts.report_location, "Location", opts.report_location_text),
            (opts.report_line, "Line", opts.report_line_text),
            (opts.report_machine, "Machine", opts.report_machine_text),
            (opts.report_variable, "Variable", opts.report_variable_text),
            (opts.report_process, "Process", opts.report_process_text),
            (opts.report_date, "Date", opts.report_date_text),
            (opts.report_reported_by, "Reported by", opts.report_reported_by_text),
            (opts.report_conclusion, "Conclusion", opts.report_conclusion_text),
        ]
        meta_rows = [{"field": label, "value": val} for enabled, label, val in meta_fields if enabled]
        if meta_rows:
            children.append(
                jasp.TableNode(
                    id="report_metadata",
                    title="Report metadata",
                    columns=[
                        jasp.TableColumn(key="field", label="Field", type="string"),
                        jasp.TableColumn(key="value", label="Value", type="string"),
                    ],
                    rows=meta_rows,
                )
            )

    if opts.report_process_stability:
        cc_title, cc_nodes = _build_control_chart_nodes(
            report,
            mat,
            stages,
            stage_col_label,
            axis_labels,
            x_axis_title,
            opts,
            lsl=lsl,
            target=target,
            usl=usl,
            plot_notes=plot_notes,
            id_prefix="rpt_cc",
            include_tables=False,
            meas_unit=meas_unit,
            is_temporal_labels=is_temporal_labels,
        )
        children.append(jasp.SectionNode(id="rpt_stability", title=cc_title, children=cc_nodes))

    if opts.report_process_capability_plot or opts.report_process_capability_tables:
        val_err = _validate_specs_and_domain(mat, opts, lsl=lsl, target=target, usl=usl)
        if val_err is not None:
            children.append(
                jasp.CalloutNode(
                    id="rpt_cap_err",
                    title="Process capability study",
                    level="error",
                    content=val_err,
                )
            )
        elif opts.capability_study_type == "normalCapabilityAnalysis":
            cap_nodes = _build_normal_capability_nodes(
                report,
                mat,
                stages,
                opts,
                lsl=lsl,
                target=target,
                usl=usl,
                include_plot=opts.report_process_capability_plot,
                include_tables=opts.report_process_capability_tables,
                id_prefix="rpt_cap_norm",
                meas_unit=meas_unit,
            )
            children.append(jasp.SectionNode(id="rpt_capability", title="Process capability", children=cap_nodes))
        else:
            cap_nodes = _build_non_normal_capability_nodes(
                report,
                mat,
                stages,
                opts,
                lsl=lsl,
                target=target,
                usl=usl,
                include_plot=opts.report_process_capability_plot,
                include_tables=opts.report_process_capability_tables,
                id_prefix="rpt_cap_nn",
                meas_unit=meas_unit,
            )
            children.append(
                jasp.SectionNode(
                    id="rpt_capability_nn",
                    title="Process capability (non-normal capability analysis)",
                    children=cap_nodes,
                )
            )

    if opts.report_probability_plot:
        prob_nodes = _build_probability_nodes(
            report, mat, stages, opts, id_prefix="rpt_prob", include_table=False, meas_unit=meas_unit
        )
        children.append(jasp.SectionNode(id="rpt_probability", title="Probability plot", children=prob_nodes))

    report.section("process_capability_report", report_title, children)


# ---------------------------------------------------------------------------
# Entry Point (`@jasp.analysis("processCapabilityStudies")`)
# ---------------------------------------------------------------------------


@jasp.analysis("processCapabilityStudies", options_model=ProcessCapabilityStudiesOptions)
def process_capability_studies(data: jasp.Dataset, opts: ProcessCapabilityStudiesOptions) -> jasp.Report:
    """Process Capability Study (Normal & Non-Normal, Transformations, Control Charts, Probability Plots, Report)."""
    report = jasp.Report()

    wide_format = opts.data_format == "wideFormat"
    if wide_format:
        meas_cols = [c for c in opts.measurements_wide_format if c]
        stage_col = opts.stages_wide_format
        axis_label_col = opts.axis_labels
        subgroup_col = ""
        ready = len(meas_cols) > 0
    else:
        meas_cols = [opts.measurement_long_format] if opts.measurement_long_format else []
        stage_col = opts.stages_long_format
        subgroup_col = opts.subgroup
        axis_label_col = ""
        if opts.subgroup_size_type == "manual":
            ready = len(meas_cols) == 1
        else:
            ready = len(meas_cols) == 1 and bool(subgroup_col)

    # Pre-readiness report mode validation (matches R lines 145-157)
    if opts.report:
        if (not opts.upper_specification_limit and not opts.lower_specification_limit) and opts.report_process_capability_tables:
            report.callout(
                "report_error",
                "Set at least one specification limit (upper or lower) to start the analysis.",
                level="error",
                title="Process Capability Report",
            )
            return report
        if (
            not opts.report_process_stability
            and not opts.report_process_capability_plot
            and not opts.report_probability_plot
            and not opts.report_process_capability_tables
        ):
            report.callout(
                "report_error",
                "No report components selected.",
                level="error",
                title="Process Capability Report",
            )
            return report

    if not ready:
        return report

    # Select only needed columns for minimal CAS fingerprint
    needed_cols = list(dict.fromkeys([*meas_cols, *(c for c in (stage_col, subgroup_col, axis_label_col) if c)]))
    view = data.select(needed_cols)
    stage_col_label = decode_col(data, stage_col) if stage_col else ""
    x_axis_title_hint = (
        decode_col(data, axis_label_col)
        if (wide_format and axis_label_col)
        else (decode_col(data, subgroup_col) if (not wide_format and opts.subgroup_size_type == "groupingVariable" and subgroup_col) else "Sample")
    )

    extracted = _step_extract_and_reshape(
        view,
        wide_format,
        tuple(meas_cols),
        stage_col,
        subgroup_col,
        axis_label_col,
        opts.subgroup_size_type,
        opts.manual_subgroup_size_value,
        opts.grouping_variable_method,
    )
    mat: np.ndarray = extracted["matrix"]
    stages: list[str | None] | None = extracted["stages"]
    axis_labels: list[str] | None = extracted["axis_labels"]
    x_axis_title: str = x_axis_title_hint
    plot_notes: list[str] = list(extracted["notes"])
    meas_unit: str | None = extracted.get("meas_unit")
    is_temporal_labels: bool = bool(extracted.get("is_temporal_labels", False))

    if mat.size == 0:
        report.callout(
            "data_empty_error",
            "No valid measurements detected.",
            level="error",
            title="Process capability study",
        )
        return report

    if bool(np.any(np.isinf(mat))):
        report.callout(
            "data_infinity_error",
            "Dataset contains infinite values, which are not allowed in process capability analysis.",
            level="error",
            title="Process capability study",
        )
        return report

    # Apply data transformation if selected
    lsl = float(opts.lower_specification_limit_value)
    usl = float(opts.upper_specification_limit_value)
    target = float(opts.target_value)

    if opts.data_transformation != "none":
        tr_res = _step_transform_data(
            mat,
            opts.data_transformation,
            opts.data_transformation_lambda,
            opts.data_transformation_shift,
            opts.data_transformation_method,
            opts.data_transformation_continuity_adjustment,
        )
        if tr_res["error"] is not None:
            report.callout(
                "data_transformation_error",
                str(tr_res["error"]),
                level="error",
                title="Data transformation",
            )
            return report
        mat = tr_res["matrix"]
        tr_params = tr_res["parameters"]

        try:
            t_specs = _transform_specs(
                opts.data_transformation,
                opts.data_transformation_shift,
                opts.data_transformation_lambda,
                opts.data_transformation_continuity_adjustment,
                tr_params,
                has_lsl=opts.lower_specification_limit,
                lsl=lsl,
                has_usl=opts.upper_specification_limit,
                usl=usl,
                has_target=opts.target,
                target=target,
            )
        except ValueError as exc:
            report.callout(
                "spec_transformation_error",
                f"Specification limits could not be transformed: {exc}",
                level="error",
                title="Data transformation",
            )
            return report

        lsl = t_specs["lsl"]
        usl = t_specs["usl"]
        target = t_specs["target"]
        tr_sec = _build_transformation_section(opts, tr_params)
        report.section(tr_sec.id, tr_sec.title, tr_sec.children)

    if mat.shape[1] > 5 and opts.control_chart_type == "xBarR":
        plot_notes.append("Subgroup size is >5, results may be biased. An s-chart is recommended.")

    plot_meas_unit: str | None = meas_unit if opts.data_transformation == "none" else None

    # Report Mode
    if opts.report:
        _build_report_mode(
            report,
            mat,
            stages,
            stage_col_label,
            axis_labels,
            x_axis_title,
            opts,
            lsl=lsl,
            target=target,
            usl=usl,
            plot_notes=plot_notes,
            meas_unit=plot_meas_unit,
            is_temporal_labels=is_temporal_labels,
        )
        return report

    # Standard Mode: 1. Control Charts
    if opts.control_chart:
        cc_title, cc_nodes = _build_control_chart_nodes(
            report,
            mat,
            stages,
            stage_col_label,
            axis_labels,
            x_axis_title,
            opts,
            lsl=lsl,
            target=target,
            usl=usl,
            plot_notes=plot_notes,
            id_prefix="control_chart",
            include_tables=True,
            meas_unit=plot_meas_unit,
            is_temporal_labels=is_temporal_labels,
        )
        report.section("control_chart_section", cc_title, cc_nodes)

    # Standard Mode: 2. Histogram
    if opts.histogram:
        hist_nodes = _build_histogram_nodes(report, mat, stages, opts, id_prefix="histogram", meas_unit=plot_meas_unit)
        report.section("histogram_section", "Histogram", hist_nodes)

    # Standard Mode: 3. Probability Table & Plot
    if opts.probability_plot:
        prob_nodes = _build_probability_nodes(
            report, mat, stages, opts, id_prefix="probability", include_table=True, meas_unit=plot_meas_unit
        )
        report.section("probability_section", "Probability table and plot", prob_nodes)

    # Standard Mode: 4. Capability Analysis
    cap_err = _validate_specs_and_domain(mat, opts, lsl=lsl, target=target, usl=usl)
    if cap_err is not None:
        report.section(
            "capability_analysis",
            "Capability study",
            [jasp.CalloutNode(id="capability_error", title="Process capability study", level="error", content=cap_err)],
        )
        return report

    if opts.capability_study_type == "normalCapabilityAnalysis":
        norm_nodes = _build_normal_capability_nodes(
            report,
            mat,
            stages,
            opts,
            lsl=lsl,
            target=target,
            usl=usl,
            include_plot=opts.process_capability_plot,
            include_tables=opts.process_capability_table,
            id_prefix="normal_capability",
            meas_unit=plot_meas_unit,
        )
        report.section(
            "capability_analysis",
            "Capability study",
            [jasp.SectionNode(id="normal_capability_section", title="Process capability", children=norm_nodes)],
        )
    else:
        nn_nodes = _build_non_normal_capability_nodes(
            report,
            mat,
            stages,
            opts,
            lsl=lsl,
            target=target,
            usl=usl,
            include_plot=opts.process_capability_plot,
            include_tables=opts.process_capability_table,
            id_prefix="non_normal_capability",
            meas_unit=plot_meas_unit,
        )
        report.section(
            "capability_analysis",
            "Capability study",
            [
                jasp.SectionNode(
                    id="non_normal_capability_section",
                    title="Process capability (non-normal capability analysis)",
                    children=nn_nodes,
                )
            ],
        )

    return report
