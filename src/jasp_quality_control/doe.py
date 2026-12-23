"""Design of Experiments (DoE) analyses for NEO JASP Quality Control (`jaspQualityControlNeo`).

Implements:
1. `doeFactorial` — 2-level Full/Fractional Factorial (MA FrF2 catalog, custom generators,
   higher-order/legacy blocking, centerpoints, split-plot, replications), General Full Factorial,
   Alias Structure, and NEO workspace dataset output (`report.output_dataset`).
2. `doeResponseSurfaceMethodology` — Central Composite Designs (rotatable/orthogonal/face-centered/
   custom alpha, cube & axial centerpoints, replicates, discrete factors), Box-Behnken Designs
   (BIBD/PBIBD with orthogonal blocking for k=4,5), and NEO workspace dataset output.
3. `doeAnalysis` — Factorial & Response Surface analysis (automatic/manual coding, hierarchy
   checks, AIC stepwise selection, rank-revealing QR OLS & aliasing, Type I/II/III ANOVA with
   Lack-of-Fit & Pure Error, Coded/Uncoded Coefficients & Equations, Pareto & Normal Effects plots
   with Lenth's method, Main Effects & Interaction plots, Contour & 3D-projected Surface plots,
   4-in-1 & individual Residual diagnostics, and Derringer-Suich multi-response Desirability
   Optimization).
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from scipy import optimize, stats

import jasp
from jasp.results import NodeError
import jasp_graphs as jg

from ._common import (
    coerce_ci,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    col_to_float_array,
    col_to_str_list,
    decode_col,
    safe_float,
    slug,
    unwrap_qml,
)

# ---------------------------------------------------------------------------
# Formatting & small helpers
# ---------------------------------------------------------------------------

_INTERACTION_COEF = "\u273B"  # ✻
_INTERACTION_ANOVA = "\u2009\u273B\u2009"  # thin-space ✻ thin-space
_MINUS = "\u2013"  # en-dash matching Classic JASP equation formatting
_NBSP = "\u00A0"
_FRF2_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZabcdefghjklmnopqrstuvwxyz"  # skips I and i
_UPPER_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _clean_export_title(raw: str | None, default: str) -> str:
    """Turn optional user dataset name (possibly with `.csv` or path) into a clean tab title."""
    s = (raw or "").strip()
    if "/" in s or "\\" in s:
        s = s.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if s.lower().endswith(".csv"):
        s = s[:-4].strip()
    return s or default


def _default_factor_code(idx: int, total: int = 50) -> str:
    """FrF2 positional factor code: A..H, J..Z, a..h, j..z for <= 50 factors, else F1..Fm."""
    if total > 50 or idx >= len(_FRF2_LETTERS):
        return f"F{idx + 1}"
    return _FRF2_LETTERS[idx]


def _make_unique_names(names: Sequence[str], reserved: Sequence[str] = ()) -> list[str]:
    """Ensure every name is unique and avoids collisions with `reserved`."""
    used = set(reserved)
    out: list[str] = []
    for nm in names:
        base = str(nm).strip() or "X"
        cand = base
        suffix = 1
        while cand in used:
            cand = f"{base}.{suffix}"
            suffix += 1
        used.add(cand)
        out.append(cand)
    return out


def _format_coef_eq(val: float, digits: int = 3) -> str:
    """Mirror `.formatCoefEquation` in `doeAnalysis.R`."""
    if not math.isfinite(val):
        return "NaN"
    if val == 0.0:
        return "0"
    abs_val = abs(val)
    if abs_val < 1e4:
        mag = math.floor(math.log10(abs_val))
        sig_digits = max(digits, int(mag) + 1 + digits)
        formatted = f"{val:.{sig_digits}g}"
    else:
        formatted = f"{val:.{digits}g}"
    if "e" not in formatted.lower() and "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    if formatted.startswith("-"):
        formatted = _MINUS + formatted[1:]
    return formatted


def _format_opt_val(val: float) -> str:
    """Mirror `.doeFormatOptimizerValue` (6 significant digits, never scientific)."""
    if not math.isfinite(val):
        return "NaN"
    s = f"{val:.6g}"
    if "e" in s.lower():
        s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s


def _make_footnotes(texts: Sequence[str], prefix: str = "fn") -> list[jasp.Footnote]:
    return [jasp.Footnote(id=slug(f"{prefix}_{i}"), text=t) for i, t in enumerate(texts, start=1) if t]


def _error_table_node(node_id: str, title: str, message: str) -> jasp.TableNode:
    return jasp.TableNode(
        id=slug(node_id),
        title=title,
        status="error",
        error=NodeError(code="doe_error", message=message),
    )


def _error_plot_node(node_id: str, title: str, message: str) -> jasp.VegaLitePlotNode:
    return jasp.VegaLitePlotNode(
        id=slug(node_id),
        title=title,
        status="error",
        error=NodeError(code="doe_error", message=message),
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "data": {"values": []},
            "mark": "point",
        },
    )


# ---------------------------------------------------------------------------
# Pydantic Options Models (0 `jasp-check` warnings across all 3 QML forms!)
# ---------------------------------------------------------------------------


class DoeFactorialOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # ShowAndExportDesign.qml
    display_design: bool = Field(default=True, alias="displayDesign")
    coded_output: bool = Field(default=False, alias="codedOutput")
    run_order: str = Field(default="runOrderRandom", alias="runOrder")
    actual_exporter: bool = Field(default=False, alias="actualExporter")
    export_design_file: str = Field(default="", alias="exportDesignFile")

    # doeFactorial.qml
    number_of_categorical: int = Field(default=3, alias="numberOfCategorical")
    categorical_no_levels: int = Field(default=2, alias="categoricalNoLevels")
    categorical_variables: Any = Field(default_factory=list, alias="categoricalVariables")
    factorial_type: str = Field(default="factorialTypeDefault", alias="factorialType")
    factorial_type_specify_generators: str = Field(default="", alias="factorialTypeSpecifyGenerators")
    factorial_design_type_split_plot_number_hard_to_change_factors: int = Field(
        default=1, alias="factorialDesignTypeSplitPlotNumberHardToChangeFactors"
    )
    selected_design2: Any = Field(default_factory=list, alias="selectedDesign2")
    selected_row: int = Field(default=-1, alias="selectedRow")
    selected_col: int = Field(default=-1, alias="selectedCol")
    show_alias_structure: bool = Field(default=False, alias="showAliasStructure")
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = Field(default=1, alias="seed")
    random_seed: int = Field(default=1, alias="randomSeed")
    blocks: str = Field(default="1", alias="blocks")
    centerpoints: int = Field(default=0, alias="centerpoints")
    replications: int = Field(default=1, alias="replications")
    repetitions: int = Field(default=0, alias="repetitions")

    # QML RadioButton leaf names (present in RadioButtonGroup)
    factorial_type_default: Any = Field(default=None, alias="factorialTypeDefault")
    factorial_type_specify: Any = Field(default=None, alias="factorialTypeSpecify")
    factorial_type_split: Any = Field(default=None, alias="factorialTypeSplit")
    general_full_factorial: Any = Field(default=None, alias="generalFullFactorial")


class DoeRsmOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # ShowAndExportDesign.qml
    display_design: bool = Field(default=True, alias="displayDesign")
    coded_output: bool = Field(default=False, alias="codedOutput")
    run_order: str = Field(default="runOrderRandom", alias="runOrder")
    actual_exporter: bool = Field(default=False, alias="actualExporter")
    export_design_file: str = Field(default="", alias="exportDesignFile")

    # doeResponseSurfaceMethodology.qml
    design_type: str = Field(default="centralCompositeDesign", alias="designType")
    number_of_continuous: int = Field(default=2, alias="numberOfContinuous")
    number_of_categorical: int = Field(default=0, alias="numberOfCategorical")
    categorical_no_levels: int = Field(default=2, alias="categoricalNoLevels")
    continuous_variables: Any = Field(default_factory=list, alias="continuousVariables")
    categorical_variables: Any = Field(default_factory=list, alias="categoricalVariables")
    selected_design2: Any = Field(default_factory=list, alias="selectedDesign2")
    selected_row: int = Field(default=-1, alias="selectedRow")
    selected_col: int = Field(default=-1, alias="selectedCol")
    alpha_type: str = Field(default="default", alias="alphaType")
    custom_alpha_value: float = Field(default=1.0, alias="customAlphaValue")
    center_point_type: str = Field(default="default", alias="centerPointType")
    custom_cube_block: float = Field(default=0.0, alias="customCubeBlock")
    custom_axial_block: float = Field(default=0.0, alias="customAxialBlock")
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = Field(default=123, alias="seed")
    replicates: int = Field(default=1, alias="replicates")

    # QML RadioButton / commented legacy control names (for 0 jasp-check warnings)
    central_composite_design: Any = Field(default=None, alias="centralCompositeDesign")
    box_behnken_design: Any = Field(default=None, alias="boxBehnkenDesign")
    alpha_default: Any = Field(default=None, alias="default")
    face_centered: Any = Field(default=None, alias="faceCentered")
    alpha_custom: Any = Field(default=None, alias="custom")
    desirability: Any = Field(default=None, alias="desirability")
    rsm_min: Any = Field(default=None, alias="rsmMin")
    rsm_max: Any = Field(default=None, alias="rsmMax")
    rsm_tar: Any = Field(default=None, alias="rsmTar")
    point_min: Any = Field(default=None, alias="Point_Min")
    point_max: Any = Field(default=None, alias="Point_Max")
    point_min_1: Any = Field(default=None, alias="Point_Min_1")
    point_max_1: Any = Field(default=None, alias="Point_Max_1")
    point_min_2: Any = Field(default=None, alias="Point_Min_2")
    point_tar_2: Any = Field(default=None, alias="Point_Tar_2")
    point_max_2: Any = Field(default=None, alias="Point_Max_2")


class DoeAnalysisOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    design_type: str = Field(default="factorialDesign", alias="designType")
    dependent_factorial: Any = Field(default_factory=list, alias="dependentFactorial")
    stepwise_method_factorial: str = Field(default="enter", alias="stepwiseMethodFactorial")
    fixed_factors_factorial: Any = Field(default_factory=list, alias="fixedFactorsFactorial")
    continuous_factors_factorial: Any = Field(default_factory=list, alias="continuousFactorsFactorial")
    covariates: Any = Field(default_factory=list, alias="covariates")
    blocks_factorial: Any = Field(default="", alias="blocksFactorial")

    dependent_response_surface: Any = Field(default_factory=list, alias="dependentResponseSurface")
    stepwise_method_response_surface: str = Field(default="enter", alias="stepwiseMethodResponseSurface")
    continuous_factors_response_surface: Any = Field(default_factory=list, alias="continuousFactorsResponseSurface")
    fixed_factors_response_surface: Any = Field(default_factory=list, alias="fixedFactorsResponseSurface")
    blocks_response_surface: Any = Field(default="", alias="blocksResponseSurface")

    code_factors_method: str = Field(default="automatic", alias="codeFactorsMethod")
    code_factors_manual_table: Any = Field(default_factory=list, alias="codeFactorsManualTable")
    table_alias: bool = Field(default=True, alias="tableAlias")
    table_equation: bool = Field(default=True, alias="tableEquation")
    code_factors: bool = Field(default=True, alias="codeFactors")
    table_coefficients_ci: bool = Field(default=False, alias="tableCoefficientsCi")
    table_coefficients_ci_level: float = Field(default=0.95, alias="tableCoefficientsCiLevel")

    highest_order: bool = Field(default=True, alias="highestOrder")
    order: int = Field(default=2, alias="order")
    rsm_predefined_model: bool = Field(default=True, alias="rsmPredefinedModel")
    rsm_predefined_terms: str = Field(default="fullQuadratic", alias="rsmPredefinedTerms")
    model_terms: Any = Field(default_factory=list, alias="modelTerms")
    squared_terms: Any = Field(default_factory=list, alias="squaredTerms")

    plot_norm: bool = Field(default=False, alias="plotNorm")
    plot_hist: bool = Field(default=False, alias="plotHist")
    plot_fitted: bool = Field(default=False, alias="plotFitted")
    plot_run_order: bool = Field(default=False, alias="plotRunOrder")
    four_in_one_residual_plot: bool = Field(default=False, alias="fourInOneResidualPlot")

    main_effects_plot: bool = Field(default=False, alias="mainEffectsPlot")
    main_effects_plot_ci: bool = Field(default=True, alias="mainEffectsPlotCi")
    main_effects_plot_ci_level: float = Field(default=0.95, alias="mainEffectsPlotCiLevel")
    interaction_plot: bool = Field(default=False, alias="interactionPlot")
    interaction_plot_ci: bool = Field(default=True, alias="interactionPlotCi")
    interaction_plot_ci_level: float = Field(default=0.95, alias="interactionPlotCiLevel")

    plot_pareto: bool = Field(default=False, alias="plotPareto")
    normal_effects_plot: bool = Field(default=False, alias="normalEffectsPlot")

    contour_surface_plot: bool = Field(default=False, alias="contourSurfacePlot")
    contour_surface_plot_type: str = Field(default="contourPlot", alias="contourSurfacePlotType")
    contour_surface_plot_variables: Any = Field(default_factory=list, alias="contourSurfacePlotVariables")
    contour_surface_plot_response_division: int = Field(default=5, alias="contourSurfacePlotResponseDivision")
    surface_plot_vertical_rotation: float = Field(default=20.0, alias="surfacePlotVerticalRotation")
    surface_plot_horizontal_rotation: float = Field(default=330.0, alias="surfacePlotHorizontalRotation")

    responses_response_optimizer: Any = Field(default_factory=list, alias="responsesResponseOptimizer")
    optimization_solution_table: bool = Field(default=True, alias="optimizationSolutionTable")
    optimization_intervals: bool = Field(default=False, alias="optimizationIntervals")
    optimization_intervals_level: float = Field(default=0.95, alias="optimizationIntervalsLevel")
    optimization_plot: bool = Field(default=True, alias="optimizationPlot")
    optimization_plot_prediction_type: str = Field(default="response", alias="optimizationPlotPredictionType")
    optimization_plot_custom_parameters: bool = Field(default=False, alias="optimizationPlotCustomParameters")
    optimization_plot_custom_parameter_values: Any = Field(
        default_factory=list, alias="optimizationPlotCustomParameterValues"
    )
    response_optimizer_manual_bounds: bool = Field(default=False, alias="responseOptimizerManualBounds")
    response_optimizer_manual_target: bool = Field(default=False, alias="responseOptimizerManualTarget")

    histogram_bin_width_type: str = Field(default="sturges", alias="histogramBinWidthType")
    histogram_manual_number_of_bins: float = Field(default=30.0, alias="histogramManualNumberOfBins")
    sum_of_squares_type: str = Field(default="type3", alias="sumOfSquaresType")
    squared_terms_coded: bool = Field(default=False, alias="squaredTermsCoded")

    # QML RadioButton / rowComponent leaf names (for 0 jasp-check warnings)
    automatic: Any = Field(default=None, alias="automatic")
    manual: Any = Field(default=None, alias="manual")
    contour_plot_radio: Any = Field(default=None, alias="contourPlot")
    surface_plot_radio: Any = Field(default=None, alias="surfacePlot")
    low_value_row: Any = Field(default=None, alias="lowValue")
    high_value_row: Any = Field(default=None, alias="highValue")
    row_variable_levels: Any = Field(default=None, alias="rowVariableLevels")
    squared_term_row: Any = Field(default=None, alias="squaredTerm")
    value_row: Any = Field(default=None, alias="value")
    ro_goal_row: Any = Field(default=None, alias="responseOptimizerGoal")
    ro_lb_row: Any = Field(default=None, alias="responseOptimizerLowerBound")
    ro_target_row: Any = Field(default=None, alias="responseOptimizerTarget")
    ro_ub_row: Any = Field(default=None, alias="responseOptimizerUpperBound")
    ro_weight_row: Any = Field(default=None, alias="responseOptimizerWeight")
    ro_importance_row: Any = Field(default=None, alias="responseOptimizerImportance")


# ---------------------------------------------------------------------------
# QML TableView parsing helpers (shared between doeFactorial & doeRsm)
# ---------------------------------------------------------------------------


def _parse_categorical_table(
    raw: Any,
    n_factors: int,
    max_levels: int,
    *,
    name_offset: int = 0,
    two_level: bool = True,
) -> list[tuple[str, list[str]]]:
    """Parse QML TableView `categoricalVariables` into `[(name, [lvl1, lvl2, ...]), ...]`."""
    unwrapped = unwrap_qml(raw)
    cols: list[list[str]] = []
    if isinstance(unwrapped, list) and unwrapped:
        for col_entry in unwrapped:
            if isinstance(col_entry, dict) and "values" in col_entry:
                vals = col_entry["values"]
                if not isinstance(vals, list):
                    vals = [vals]
                cols.append(["" if v is None else str(v) for v in vals])
            elif isinstance(col_entry, list):
                cols.append(["" if v is None else str(v) for v in col_entry])

    n_fac = max(0, int(n_factors))
    if not cols or not cols[0]:
        out: list[tuple[str, list[str]]] = []
        n_lev = 2 if two_level else max(2, int(max_levels))
        for i in range(n_fac):
            nm = _default_factor_code(i + name_offset, n_fac + name_offset)
            lvls = [chr(97 + j) for j in range(n_lev)]
            out.append((nm, lvls))
        return out

    # Drop completely empty level columns (matching `.doeRsmCategorical2df`)
    kept_cols: list[list[str]] = [cols[0]]
    for c in cols[1:]:
        if any(v.strip() != "" for v in c):
            kept_cols.append(c)

    out = []
    n_rows = min(n_fac, len(kept_cols[0])) if n_fac > 0 else len(kept_cols[0])
    for r in range(n_fac):
        if r < n_rows:
            nm = kept_cols[0][r].strip() or _default_factor_code(r + name_offset, n_fac + name_offset)
            lvls: list[str] = []
            for c in kept_cols[1:]:
                if r < len(c):
                    v = c[r].strip()
                    if v != "":
                        lvls.append(v)
            if not lvls:
                lvls = ["a", "b"]
            if two_level and len(lvls) < 2:
                lvls = (lvls + ["a", "b"])[:2]
            out.append((nm, lvls))
        else:
            nm = _default_factor_code(r + name_offset, n_fac + name_offset)
            lvls = [chr(97 + j) for j in range(2 if two_level else max(2, int(max_levels)))]
            out.append((nm, lvls))
    return out


def _parse_continuous_table(raw: Any, n_continuous: int) -> list[tuple[str, float, float]]:
    """Parse QML TableView `continuousVariables` into `[(name, low, high), ...]`."""
    unwrapped = unwrap_qml(raw)
    cols: list[list[Any]] = []
    if isinstance(unwrapped, list) and unwrapped:
        for col_entry in unwrapped:
            if isinstance(col_entry, dict) and "values" in col_entry:
                vals = col_entry["values"]
                cols.append(vals if isinstance(vals, list) else [vals])
            elif isinstance(col_entry, list):
                cols.append(col_entry)

    n_cont = max(0, int(n_continuous))
    out: list[tuple[str, float, float]] = []
    for i in range(n_cont):
        default_nm = chr(65 + i) if i < 26 else f"X{i + 1}"
        if len(cols) >= 3 and i < len(cols[0]):
            nm = str(cols[0][i]).strip() or default_nm
            low = coerce_float(cols[1][i] if i < len(cols[1]) else -1.0, -1.0)
            high = coerce_float(cols[2][i] if i < len(cols[2]) else 1.0, 1.0)
            out.append((nm, low, high))
        else:
            out.append((default_nm, -1.0, 1.0))
    return out


# ===========================================================================
# SECTION 1: `doeFactorial` (2-level Full/Fractional, Split-Plot, General Full)
# ===========================================================================

# Minimum-aberration (FrF2 / Chen-Sun-Wu) catalog: (n_factors, n_runs) -> list of generator words
# Base factor labels use _FRF2_LETTERS[:k] (A, B, C, ... skipping I).
_FRF2_MA_CATALOG: dict[tuple[int, int], tuple[str, ...]] = {
    (3, 4): ("AB",),
    (4, 8): ("ABC",),
    (5, 8): ("AB", "AC"),
    (6, 8): ("AB", "AC", "BC"),
    (7, 8): ("AB", "AC", "BC", "ABC"),
    (5, 16): ("ABCD",),
    (6, 16): ("ABC", "ABD"),
    (7, 16): ("ABC", "ABD", "ACD"),
    (8, 16): ("ABC", "ABD", "ACD", "BCD"),
    (9, 16): ("AB", "AC", "AD", "BCD", "ABCD"),
    (10, 16): ("AB", "AC", "AD", "BC", "BCD", "ABCD"),
    (11, 16): ("AB", "AC", "AD", "BC", "BD", "BCD", "ABCD"),
    (12, 16): ("AB", "AC", "AD", "BC", "BD", "CD", "BCD", "ABCD"),
    (6, 32): ("ABCDE",),
    (7, 32): ("ABCD", "ABCE"),
    (8, 32): ("ABC", "ABD", "BCDE"),
    (9, 32): ("ABCD", "ABCE", "ABDE", "ACDE"),
    (10, 32): ("ABC", "ABD", "ACE", "ADE", "ABCDE"),
    (11, 32): ("ABC", "ABD", "ACD", "ABE", "ACE", "ADE"),
    (12, 32): ("ABC", "ABD", "ACD", "BCD", "ABE", "ACE", "ADE"),
    (7, 64): ("ABCDEF",),
    (8, 64): ("ABCD", "ABEF"),
    (9, 64): ("ABC", "ABD", "ACEF"),
    (10, 64): ("ABC", "ABD", "ACEF", "ADEF"),
    (11, 64): ("ABC", "ABD", "ACEF", "ADEF", "BCEF"),
    (12, 64): ("ABC", "ABD", "ACEF", "ADEF", "BCEF", "BDEF"),
    (8, 128): ("ABCDEFG",),
    (9, 128): ("ABCDE", "ABDFG"),
    (10, 128): ("ABCD", "ABEF", "ACEG"),
    (11, 128): ("ABCD", "ABEF", "ACEG", "BDFG"),
    (12, 128): ("ABCD", "ABEF", "ACEG", "BDFG", "CDEFG"),
}


def _factorial_available_designs(
    factorial_type: str, n_factors: int, n_htc: int = 1, max_levels: int = 2
) -> list[dict[str, Any]]:
    """Mirror `.doeFactorialDefaultDesigns` & `.getMaximumRow` in `doeFactorial.R`."""
    if factorial_type == "generalFullFactorial":
        return [{"name": "Full factorial", "runs": max_levels**n_factors, "resolution": "Full"}]

    if factorial_type == "factorialTypeSplit":
        htc = min(3, max(1, int(n_htc)))
        if n_factors == 2:
            return [{"name": "Full factorial", "runs": 4, "resolution": "Full"}]
        if n_factors == 3:
            return [{"name": "Full factorial", "runs": 8, "resolution": "Full"}]
        if n_factors == 4:
            if htc == 1:
                return [
                    {"name": "1/2 fraction", "runs": 8, "resolution": "IV"},
                    {"name": "Full factorial", "runs": 16, "resolution": "Full"},
                ]
            return [{"name": "Full factorial", "runs": 16, "resolution": "Full"}]
        if n_factors == 5:
            if htc == 1:
                return [
                    {"name": "1/4 fraction", "runs": 8, "resolution": "III"},
                    {"name": "1/2 fraction", "runs": 16, "resolution": "V"},
                    {"name": "Full factorial", "runs": 32, "resolution": "Full"},
                ]
            if htc == 2:
                return [
                    {"name": "1/2 fraction", "runs": 16, "resolution": "V"},
                    {"name": "Full factorial", "runs": 32, "resolution": "Full"},
                ]
            return [{"name": "Full factorial", "runs": 32, "resolution": "Full"}]
        if n_factors == 6:
            if htc <= 2:
                return [
                    {"name": "1/4 fraction", "runs": 16, "resolution": "IV"},
                    {"name": "1/2 fraction", "runs": 32, "resolution": "VI"},
                    {"name": "Full factorial", "runs": 64, "resolution": "Full"},
                ]
            return [
                {"name": "1/2 fraction", "runs": 32, "resolution": "VI"},
                {"name": "Full factorial", "runs": 64, "resolution": "Full"},
            ]
        if n_factors == 7:
            if htc <= 2:
                return [
                    {"name": "1/4 fraction", "runs": 32, "resolution": "IV"},
                    {"name": "1/2 fraction", "runs": 64, "resolution": "VII"},
                    {"name": "Full factorial", "runs": 128, "resolution": "Full"},
                ]
            return [
                {"name": "1/2 fraction", "runs": 64, "resolution": "VII"},
                {"name": "Full factorial", "runs": 128, "resolution": "Full"},
            ]
        return [{"name": "Full factorial", "runs": 2**n_factors, "resolution": "Full"}]

    # factorialTypeDefault or factorialTypeSpecify
    table: dict[int, list[dict[str, Any]]] = {
        2: [{"name": "Full factorial", "runs": 4, "resolution": "Full"}],
        3: [
            {"name": "1/2 fraction", "runs": 4, "resolution": "III"},
            {"name": "Full factorial", "runs": 8, "resolution": "Full"},
        ],
        4: [
            {"name": "1/2 fraction", "runs": 8, "resolution": "IV"},
            {"name": "Full factorial", "runs": 16, "resolution": "Full"},
        ],
        5: [
            {"name": "1/4 fraction", "runs": 8, "resolution": "III"},
            {"name": "1/2 fraction", "runs": 16, "resolution": "V"},
            {"name": "Full factorial", "runs": 32, "resolution": "Full"},
        ],
        6: [
            {"name": "1/8 fraction", "runs": 8, "resolution": "III"},
            {"name": "1/4 fraction", "runs": 16, "resolution": "IV"},
            {"name": "1/2 fraction", "runs": 32, "resolution": "VI"},
            {"name": "Full factorial", "runs": 64, "resolution": "Full"},
        ],
        7: [
            {"name": "1/16 fraction", "runs": 8, "resolution": "III"},
            {"name": "1/8 fraction", "runs": 16, "resolution": "IV"},
            {"name": "1/4 fraction", "runs": 32, "resolution": "IV"},
            {"name": "1/2 fraction", "runs": 64, "resolution": "VII"},
            {"name": "Full factorial", "runs": 128, "resolution": "Full"},
        ],
        8: [
            {"name": "1/16 fraction", "runs": 16, "resolution": "IV"},
            {"name": "1/8 fraction", "runs": 32, "resolution": "IV"},
            {"name": "1/4 fraction", "runs": 64, "resolution": "V"},
            {"name": "1/2 fraction", "runs": 128, "resolution": "VIII"},
        ],
        9: [
            {"name": "1/32 fraction", "runs": 16, "resolution": "III"},
            {"name": "1/16 fraction", "runs": 32, "resolution": "IV"},
            {"name": "1/8 fraction", "runs": 64, "resolution": "IV"},
            {"name": "1/4 fraction", "runs": 128, "resolution": "VI"},
        ],
        10: [
            {"name": "1/64 fraction", "runs": 16, "resolution": "III"},
            {"name": "1/32 fraction", "runs": 32, "resolution": "IV"},
            {"name": "1/16 fraction", "runs": 64, "resolution": "IV"},
            {"name": "1/8 fraction", "runs": 128, "resolution": "V"},
        ],
        11: [
            {"name": "1/128 fraction", "runs": 16, "resolution": "III"},
            {"name": "1/64 fraction", "runs": 32, "resolution": "IV"},
            {"name": "1/32 fraction", "runs": 64, "resolution": "IV"},
            {"name": "1/16 fraction", "runs": 128, "resolution": "V"},
        ],
    }
    if n_factors in table:
        return table[n_factors]
    return [
        {"name": "1/256 fraction", "runs": 16, "resolution": "III"},
        {"name": "1/128 fraction", "runs": 32, "resolution": "IV"},
        {"name": "1/64 fraction", "runs": 64, "resolution": "IV"},
        {"name": "1/32 fraction", "runs": 128, "resolution": "IV"},
    ]


def _word_to_mask(word: str, base_letters: str) -> tuple[int, int]:
    """Parse generator word (optional +/- sign + letters) into `(sign, bitmask)`."""
    s = word.strip()
    sign = 1
    if s.startswith("-"):
        sign = -1
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()
    mask = 0
    for ch in s:
        idx = base_letters.index(ch)
        mask ^= 1 << idx
    return sign, mask


def _default_generator_masks(n_factors: int, n_runs: int) -> list[tuple[int, int]]:
    """Return `(sign, bitmask)` for the `p = n_factors - k` added factors."""
    k = int(round(math.log2(n_runs)))
    p = n_factors - k
    if p <= 0:
        return []
    if n_factors > n_runs - 1:
        raise ValueError(
            f"Cannot generate a 2-level design with {n_factors} factors in {n_runs} runs (maximum is {n_runs - 1} factors)."
        )
    if (n_factors, n_runs) in _FRF2_MA_CATALOG:
        base_letters = _FRF2_LETTERS[:k]
        return [_word_to_mask(w, base_letters) for w in _FRF2_MA_CATALOG[(n_factors, n_runs)]]

    # General fallback for m > 12: pick odd-weight masks >= 3 first (keeps Resolution IV up to m <= N/2),
    # then remaining masks of weight >= 2 in descending/balanced weight order.
    odd_high = [m for m in range(1, 1 << k) if m.bit_count() >= 3 and m.bit_count() % 2 == 1]
    odd_high.sort(key=lambda m: (m.bit_count(), m))
    even_high = [m for m in range(1, 1 << k) if m.bit_count() >= 4 and m.bit_count() % 2 == 0]
    even_high.sort(key=lambda m: (-m.bit_count(), m))
    pairs = [m for m in range(1, 1 << k) if m.bit_count() == 2]
    pool = odd_high + even_high + pairs
    return [(1, m) for m in pool[:p]]


def _parse_custom_generators(gen_str: str, n_factors: int, n_runs: int) -> list[tuple[int, int]]:
    """Exact validation & parsing mirroring `doeFactorial.R` lines 486-561."""
    entries = [e.strip() for e in re.split(r"[,; \t\n\r]+", gen_str or "") if e.strip()]
    if not entries:
        return []
    k = int(round(math.log2(n_runs)))
    p = n_factors - k
    if p == 0:
        raise ValueError("The selected design is a full factorial; no generators can be specified.")

    base_labels = list(_UPPER_LETTERS[:k])
    added_labels = list(_UPPER_LETTERS[k : k + p])
    split_entries = [e.split("=") for e in entries]
    has_lhs = [len(parts) == 2 for parts in split_entries]
    if any(has_lhs) and not all(has_lhs):
        raise ValueError("All generators must either all include a factor name (e.g., D=ABC) or none should.")

    if all(has_lhs):
        lhs_vec = [parts[0].strip().upper() for parts in split_entries]
        rhs_vec = [parts[1].strip().upper() for parts in split_entries]
        invalid_lhs = [x for x in lhs_vec if x not in added_labels]
        if invalid_lhs:
            raise ValueError(
                f"Only the final {p} factor(s) can be defined by a generator: {', '.join(added_labels)}."
            )
        if len(entries) != p:
            raise ValueError(
                f"Expected {p} generator(s) for added factor(s) {', '.join(added_labels)}, but got {len(entries)}."
            )
        if len(set(lhs_vec)) != len(lhs_vec):
            dupes = [x for i, x in enumerate(lhs_vec) if x in lhs_vec[:i]]
            raise ValueError(f"Factor(s) defined more than once in generators: {', '.join(dict.fromkeys(dupes))}.")
        for lhs, rhs_raw in zip(lhs_vec, rhs_vec):
            rhs = re.sub(r"^[+-]", "", rhs_raw)
            unknown = [ch for ch in rhs if ch not in base_labels]
            if unknown or not rhs:
                raise ValueError(
                    f"Generator for {lhs} references non-base or unknown factor(s): {', '.join(unknown)}. "
                    f"Base factors are: {', '.join(base_labels)}."
                )
        order = sorted(range(p), key=lambda i: added_labels.index(lhs_vec[i]))
        ordered_rhs = [rhs_vec[i] for i in order]
    else:
        rhs_vec = [parts[0].strip().upper() for parts in split_entries]
        if len(entries) != p:
            raise ValueError(
                f"Expected {p} generator(s) for added factor(s) {', '.join(added_labels)}, but got {len(entries)}."
            )
        for idx, rhs_raw in enumerate(rhs_vec, start=1):
            rhs = re.sub(r"^[+-]", "", rhs_raw)
            unknown = [ch for ch in rhs if ch not in base_labels]
            if unknown or not rhs:
                raise ValueError(
                    f"Generator {idx} references non-base or unknown factor(s): {', '.join(unknown)}. "
                    f"Base factors are: {', '.join(base_labels)}."
                )
        ordered_rhs = rhs_vec

    base_str = "".join(base_labels)
    return [_word_to_mask(rhs, base_str) for rhs in ordered_rhs]


def _build_two_level_matrix(n_factors: int, n_runs: int, gen_masks: Sequence[tuple[int, int]]) -> np.ndarray:
    """Build `(n_runs, n_factors)` matrix in Yates standard order with values in {-1, +1}."""
    k = int(round(math.log2(n_runs)))
    mat = np.empty((n_runs, n_factors), dtype=np.int64)
    rows = np.arange(n_runs, dtype=np.int64)
    for j in range(k):
        mat[:, j] = np.where(((rows >> j) & 1) == 1, 1, -1)
    for idx, (sign, mask) in enumerate(gen_masks):
        col = np.full(n_runs, sign, dtype=np.int64)
        for j in range(k):
            if (mask >> j) & 1:
                col = col * mat[:, j]
        mat[:, k + idx] = col
    return mat


def _choose_block_generators(
    factor_masks: Sequence[int],
    k: int,
    n_blocks: int,
    legacy: bool = False,
) -> list[int]:
    """Select `q = log2(n_blocks)` independent block-defining contrasts in GF(2)^k.

    - `legacy=False`: Prefer higher-order interactions (avoiding confounding main effects and 2FIs
      with blocks whenever possible; matching FrF2 `alias.block.2fis = FALSE` with fallback).
    - `legacy=True`: Allow confounding with 2FIs (matching FrF2 `alias.block.2fis = TRUE`).
    """
    q = int(round(math.log2(n_blocks)))
    if q <= 0:
        return []
    if q >= k:
        raise ValueError(f"Cannot divide a {1 << k}-run design into {n_blocks} blocks.")

    # Precompute lowest order of any treatment effect equal to each non-zero base mask (1..2^k-1)
    n_masks = 1 << k
    main_set = set(factor_masks)
    fi2_counts = [0] * n_masks
    for a, b in itertools.combinations(factor_masks, 2):
        fi2_counts[a ^ b] += 1

    # Estimate minimum effect order for every mask (1=main, 2=2FI, 3=3FI, 4+=higher)
    min_order = [k + 1] * n_masks
    for fm in factor_masks:
        min_order[fm] = 1
    for a, b in itertools.combinations(factor_masks, 2):
        x = a ^ b
        if min_order[x] > 2:
            min_order[x] = 2
    # Order 3
    if len(factor_masks) <= 20:
        for a, b, c in itertools.combinations(factor_masks, 3):
            x = a ^ b ^ c
            if min_order[x] > 3:
                min_order[x] = 3
        if k <= 7 and len(factor_masks) <= 12:
            for a, b, c, d in itertools.combinations(factor_masks, 4):
                x = a ^ b ^ c ^ d
                if min_order[x] > 4:
                    min_order[x] = 4
    else:
        for m in range(1, n_masks):
            if min_order[m] > 2:
                min_order[m] = max(3, m.bit_count())

    # Candidate masks (never confound a main effect if avoidable)
    candidates = [m for m in range(1, n_masks) if min_order[m] >= 2]
    if len(candidates) < q:
        candidates = list(range(1, n_masks))

    if legacy:
        # Pick simple low-weight non-main contrasts first (matching legacy alias.block.2fis=TRUE)
        ordered = sorted(candidates, key=lambda m: (min_order[m], m.bit_count(), m))
        chosen: list[int] = []
        span = {0}
        for c in ordered:
            if c not in span:
                chosen.append(c)
                span = span | {s ^ c for s in span}
                if len(chosen) == q:
                    return chosen
        return chosen

    # Higher-order blocking: search for q-dimensional subspace maximizing minimum confounded order
    def _score_subgroup(sub: Sequence[int]) -> tuple[int, int, int, int, tuple[int, ...]]:
        n_main = sum(1 for m in sub if min_order[m] == 1)
        n_fi2_slots = sum(1 for m in sub if min_order[m] == 2)
        total_fi2 = sum(fi2_counts[m] for m in sub)
        lowest = min(min_order[m] for m in sub)
        # Prefer: 0 main effects, fewest 2FI slots, fewest total 2FIs, highest lowest order, highest total order
        return (n_main, n_fi2_slots, total_fi2, -lowest, tuple(-min_order[m] for m in sorted(sub)))

    # Order candidates by highest minimum order first
    cands_hi = sorted(candidates, key=lambda m: (-min_order[m], -m.bit_count(), m))
    # Cap search pool for q=3 on large k so it always finishes in <5 ms
    pool = cands_hi[:48] if q >= 3 else cands_hi

    best_score: tuple[Any, ...] | None = None
    best_gens: list[int] = []

    if q == 1:
        for g1 in pool:
            sc = _score_subgroup([g1])
            if best_score is None or sc < best_score:
                best_score = sc
                best_gens = [g1]
    elif q == 2:
        for i, g1 in enumerate(pool):
            for g2 in pool[i + 1 :]:
                g12 = g1 ^ g2
                if g12 == 0:
                    continue
                sc = _score_subgroup([g1, g2, g12])
                if best_score is None or sc < best_score:
                    best_score = sc
                    best_gens = [g1, g2]
    else:  # q == 3
        # Check highest-order pool first (if an all >=3 solution exists, find it immediately)
        pool3 = [m for m in cands_hi if min_order[m] >= 3][:32]
        search_pools = [pool3, pool[:28]] if len(pool3) >= 3 else [pool[:28]]
        for sp in search_pools:
            for i, g1 in enumerate(sp):
                for j in range(i + 1, len(sp)):
                    g2 = sp[j]
                    g12 = g1 ^ g2
                    if g12 == 0:
                        continue
                    s2 = {0, g1, g2, g12}
                    for g3 in sp[j + 1 :]:
                        if g3 in s2:
                            continue
                        sub = [g1, g2, g12, g3, g1 ^ g3, g2 ^ g3, g12 ^ g3]
                        sc = _score_subgroup(sub)
                        if best_score is None or sc < best_score:
                            best_score = sc
                            best_gens = [g1, g2, g3]
            if best_score is not None and best_score[0] == 0 and best_score[1] == 0:
                break

    return best_gens


def _compute_two_level_aliases(
    base_matrix: np.ndarray,
    block_ids: np.ndarray | None,
    factor_codes: Sequence[str],
    max_effects: int = 200_000,
) -> dict[str, Any]:
    """Compute main/2FI alias chains and block confounding directly from the 2-level design matrix."""
    n_runs, n_factors = base_matrix.shape
    sep = "" if all(len(c) == 1 for c in factor_codes) else ":"

    def _canonical_vec(vec: np.ndarray) -> tuple[int, tuple[int, ...]]:
        # Sign relative to first entry so +v and -v hash to the same canonical contrast
        s = 1 if vec[0] >= 0 else -1
        return s, tuple(int(v * s) for v in vec)

    # 1. Alias groups among main effects (order 1) and 2FIs (order 2)
    contrast_groups: dict[tuple[int, ...], list[tuple[int, int, str]]] = {}
    for i in range(n_factors):
        s, key = _canonical_vec(base_matrix[:, i])
        contrast_groups.setdefault(key, []).append((1, s, factor_codes[i]))
    for i, j in itertools.combinations(range(n_factors), 2):
        vec = base_matrix[:, i] * base_matrix[:, j]
        if np.all(vec == vec[0]):
            continue  # defining word of length 2 (should not happen for valid designs)
        s, key = _canonical_vec(vec)
        contrast_groups.setdefault(key, []).append((2, s, f"{factor_codes[i]}{sep}{factor_codes[j]}"))

    main_rows: list[str] = []
    fi2_rows: list[str] = []
    for key, members in contrast_groups.items():
        if len(members) <= 1:
            continue
        first_ord, first_sign, first_lbl = members[0]
        parts = [first_lbl]
        for _, m_sign, m_lbl in members[1:]:
            op = " = " if m_sign == first_sign else " = -"
            parts.append(f"{op}{m_lbl}")
        chain = "".join(parts)
        if first_ord == 1:
            main_rows.append(chain)
        else:
            fi2_rows.append(chain)

    # 2. Block confounding (exact mirror of `.doeFactorialBlockConfounding`)
    block_effects: list[str] = []
    block_orders: list[int] = []
    if block_ids is not None:
        uniq_blocks = sorted(set(int(b) for b in block_ids))
        n_contrasts = len(uniq_blocks) - 1
        if n_contrasts > 0:
            groups_map: dict[tuple[int, ...], list[str]] = {}
            group_ord: dict[tuple[int, ...], int] = {}
            tried = 0
            for order in range(1, n_factors + 1):
                comb_count = math.comb(n_factors, order)
                tried += comb_count
                if tried > max_effects or len(groups_map) >= n_contrasts:
                    break
                for comb in itertools.combinations(range(n_factors), order):
                    vec = np.ones(n_runs, dtype=np.int64)
                    for idx in comb:
                        vec = vec * base_matrix[:, idx]
                    if abs(int(np.sum(vec))) == n_runs:
                        continue  # defining relation word (constant across whole design)
                    # Check constant within every block
                    const_within = True
                    for b in uniq_blocks:
                        sub_v = vec[block_ids == b]
                        if not np.all(sub_v == sub_v[0]):
                            const_within = False
                            break
                    if not const_within:
                        continue
                    _, key = _canonical_vec(vec)
                    if key not in groups_map:
                        group_ord[key] = order
                        groups_map[key] = []
                    if group_ord[key] == order:
                        groups_map[key].append(sep.join(factor_codes[idx] for idx in comb))

            sorted_keys = sorted(groups_map.keys(), key=lambda k: (group_ord[k], sorted(groups_map[k])[0]))
            for k in sorted_keys:
                block_effects.append("=".join(sorted(groups_map[k])))
                block_orders.append(group_ord[k])

    alias_rows: list[str] = []
    if block_effects:
        alias_rows.append(f"Blocks = {', '.join(block_effects)}")
    alias_rows.extend(main_rows)
    alias_rows.extend(fi2_rows)

    note: str | None = None
    if not main_rows and not fi2_rows:
        if any(o <= 2 for o in block_orders):
            note = (
                "No aliasing among main effects and 2-factor interactions, "
                "except for the 2-factor interactions confounded with blocks."
            )
        else:
            note = "No aliasing among main effects and 2-factor interactions."

    return {"rows": alias_rows, "note": note, "block_effects": block_effects}


@jasp.step(cache="auto")
def _generate_factorial_design_step(
    factorial_type: str,
    n_factors: int,
    n_runs: int,
    factor_names: tuple[str, ...],
    factor_levels: tuple[tuple[str, ...], ...],
    custom_generators: str,
    n_htc: int,
    n_blocks: int,
    legacy_blocks: bool,
    n_centerpoints: int,
    replications: int,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    """Cached core factorial design generator (independent of display-only options)."""
    rng = np.random.default_rng(int(seed))
    two_level = factorial_type != "generalFullFactorial"
    factor_codes = [_default_factor_code(i, n_factors) for i in range(n_factors)]

    if not two_level:
        # General Full Factorial (Cartesian product in Yates order: first factor varies fastest)
        level_counts = [len(lvls) for lvls in factor_levels]
        base_runs = int(math.prod(level_counts))
        # Generate rows in Yates order (first factor fastest)
        grids = np.meshgrid(*[np.arange(1, c + 1, dtype=np.int64) for c in level_counts], indexing="ij")
        base_mat = np.column_stack([g.ravel(order="F") for g in grids])

        sro_list: list[int] = []
        rep_list: list[int] = []
        mat_chunks: list[np.ndarray] = []
        for r in range(1, replications + 1):
            mat_chunks.append(base_mat)
            sro_list.extend(range(1, base_runs + 1))
            rep_list.extend([r] * base_runs)

        full_mat = np.vstack(mat_chunks)
        n_total = full_mat.shape[0]
        # Randomize within each replicate
        ro_arr = np.empty(n_total, dtype=np.int64)
        offset = 0
        for _ in range(replications):
            perm = rng.permutation(base_runs) + 1 + offset
            ro_arr[offset : offset + base_runs] = perm
            offset += base_runs

        blocks_out = [1] * n_total if replications > 1 else None
        reps_out = rep_list if replications > 1 else None
        aliases_info: dict[str, Any] = {"rows": [], "note": None, "block_effects": []}

    else:
        k = int(round(math.log2(n_runs)))
        if factorial_type == "factorialTypeSpecify":
            gen_masks = _parse_custom_generators(custom_generators, n_factors, n_runs)
            if not gen_masks:
                return {"empty": True}
        else:
            gen_masks = _default_generator_masks(n_factors, n_runs)

        base_mat = _build_two_level_matrix(n_factors, n_runs, gen_masks)
        factor_masks = [1 << i for i in range(k)] + [m for _, m in gen_masks]

        # Blocking (only for factorialTypeDefault with n_blocks > 1)
        blocked = factorial_type == "factorialTypeDefault" and n_blocks > 1
        base_block_ids: np.ndarray | None = None
        if blocked:
            b_gens = _choose_block_generators(factor_masks, k, n_blocks, legacy=legacy_blocks)
            b_vals = np.zeros(n_runs, dtype=np.int64)
            for bit_i, bg in enumerate(b_gens):
                col = np.ones(n_runs, dtype=np.int64)
                for j in range(k):
                    if (bg >> j) & 1:
                        col = col * base_mat[:, j]
                b_vals += np.where(col > 0, 1 << bit_i, 0)
            # Renumber blocks 1..n_blocks in standard order appearance
            seen_b: dict[int, int] = {}
            remapped = np.empty(n_runs, dtype=np.int64)
            for idx_r, bv in enumerate(b_vals):
                if int(bv) not in seen_b:
                    seen_b[int(bv)] = len(seen_b) + 1
                remapped[idx_r] = seen_b[int(bv)]
            base_block_ids = remapped

        aliases_info = _compute_two_level_aliases(base_mat, base_block_ids, factor_codes)

        # Assemble replicates, blocks, centerpoints
        all_rows: list[np.ndarray] = []
        all_sro: list[int] = []
        all_block: list[int] = []
        all_rep: list[int] = []
        all_ro: list[int] = []

        eff_center = 0 if factorial_type == "factorialTypeSplit" else max(0, int(n_centerpoints))
        ro_cursor = 0

        for r in range(1, replications + 1):
            if blocked and base_block_ids is not None:
                # Build per-block chunks including centerpoints; randomize within each block
                rep_mat_parts: list[np.ndarray] = []
                rep_sro_parts: list[int] = []
                rep_blk_parts: list[int] = []
                # Factorial runs first (keeping standard order 1..n_runs)
                rep_mat_parts.append(base_mat)
                rep_sro_parts.extend(range(1, n_runs + 1))
                rep_blk_parts.extend([int(b) + (r - 1) * n_blocks for b in base_block_ids])
                # Centerpoints numbered n_runs+1.. block-by-block
                if eff_center > 0:
                    cp_sro = n_runs
                    for b_local in range(1, n_blocks + 1):
                        cp_rows = np.zeros((eff_center, n_factors), dtype=np.int64)
                        rep_mat_parts.append(cp_rows)
                        for _ in range(eff_center):
                            cp_sro += 1
                            rep_sro_parts.append(cp_sro)
                            rep_blk_parts.append(b_local + (r - 1) * n_blocks)

                rep_mat = np.vstack(rep_mat_parts)
                rep_sro = np.array(rep_sro_parts, dtype=np.int64)
                rep_blk = np.array(rep_blk_parts, dtype=np.int64)

                # Randomize block order within replicate, and runs within each block
                uniq_b = list(range((r - 1) * n_blocks + 1, r * n_blocks + 1))
                perm_blocks = rng.permutation(uniq_b)
                rep_ro = np.empty(len(rep_sro), dtype=np.int64)
                for b_id in perm_blocks:
                    idx_in_b = np.where(rep_blk == b_id)[0]
                    perm_local = rng.permutation(len(idx_in_b))
                    for pos, local_i in enumerate(idx_in_b[perm_local]):
                        ro_cursor += 1
                        rep_ro[local_i] = ro_cursor

                all_rows.append(rep_mat)
                all_sro.extend(rep_sro.tolist())
                all_block.extend(rep_blk.tolist())
                all_rep.extend([r] * len(rep_sro))
                all_ro.extend(rep_ro.tolist())

            elif factorial_type == "factorialTypeSplit":
                # Split-plot: group runs by first n_htc hard-to-change factors, randomize whole plots,
                # then randomize subplot runs within each whole plot
                htc_k = max(1, min(int(n_htc), n_factors - 1))
                wp_keys = [tuple(int(v) for v in base_mat[i, :htc_k]) for i in range(n_runs)]
                uniq_wps = list(dict.fromkeys(wp_keys))
                wp_order = rng.permutation(len(uniq_wps))
                rep_ro = np.empty(n_runs, dtype=np.int64)
                for wp_idx in wp_order:
                    key = uniq_wps[int(wp_idx)]
                    sub_idx = np.array([i for i, k_i in enumerate(wp_keys) if k_i == key], dtype=np.int64)
                    for local_i in sub_idx[rng.permutation(len(sub_idx))]:
                        ro_cursor += 1
                        rep_ro[local_i] = ro_cursor

                all_rows.append(base_mat)
                all_sro.extend(range(1, n_runs + 1))
                all_block.extend([1] * n_runs)
                all_rep.extend([r] * n_runs)
                all_ro.extend(rep_ro.tolist())

            else:
                # Unblocked 2-level design (possibly with centerpoints)
                rep_mat = base_mat
                rep_sro = list(range(1, n_runs + 1))
                if eff_center > 0:
                    rep_mat = np.vstack([base_mat, np.zeros((eff_center, n_factors), dtype=np.int64)])
                    rep_sro.extend(range(n_runs + 1, n_runs + eff_center + 1))
                n_rep_rows = rep_mat.shape[0]
                perm = rng.permutation(n_rep_rows) + 1 + ro_cursor
                ro_cursor += n_rep_rows

                all_rows.append(rep_mat)
                all_sro.extend(rep_sro)
                all_block.extend([1] * n_rep_rows)
                all_rep.extend([r] * n_rep_rows)
                all_ro.extend(perm.tolist())

        full_mat = np.vstack(all_rows)
        ro_arr = np.array(all_ro, dtype=np.int64)
        sro_list = all_sro
        # Mirror Classic R: Block column shown if blocked OR replicated (except split-plot has no Block)
        show_block = blocked or (replications > 1 and factorial_type != "factorialTypeSplit")
        blocks_out = all_block if show_block else None
        reps_out = all_rep if replications > 1 else None

    # Optional random repetitions (if > 0)
    if repetitions > 0 and full_mat.shape[0] > 0:
        n_cur = full_mat.shape[0]
        replace = repetitions > n_cur
        picked = rng.choice(n_cur, size=repetitions, replace=replace)
        extra_mat = full_mat[picked]
        full_mat = np.vstack([full_mat, extra_mat])
        sro_list = sro_list + [sro_list[int(i)] for i in picked]
        if blocks_out is not None:
            blocks_out = blocks_out + [blocks_out[int(i)] for i in picked]
        if reps_out is not None:
            reps_out = reps_out + [reps_out[int(i)] for i in picked]
        ro_arr = np.arange(1, full_mat.shape[0] + 1, dtype=np.int64)

    # Factor code mapping note if names differ from FrF2 positional codes
    factor_key_note: str | None = None
    if two_level and list(factor_names) != factor_codes:
        mapping = ", ".join(f'{c} = "{nm}"' for c, nm in zip(factor_codes, factor_names))
        factor_key_note = f"Factor codes in worksheet order: {mapping}."

    return {
        "empty": False,
        "matrix": full_mat.tolist(),
        "ro": ro_arr.tolist(),
        "sro": sro_list,
        "blocks": blocks_out,
        "reps": reps_out,
        "aliases": aliases_info["rows"],
        "alias_note": aliases_info["note"],
        "factor_key_note": factor_key_note,
        "seed": int(seed),
    }


@jasp.analysis("doeFactorial", options_model=DoeFactorialOptions)
def doe_factorial(opts: DoeFactorialOptions) -> jasp.Report:
    report = jasp.Report()

    factorial_type = opts.factorial_type or "factorialTypeDefault"
    two_level = factorial_type != "generalFullFactorial"
    n_factors = max(2, int(opts.number_of_categorical))
    max_levels = max(2, int(opts.categorical_no_levels))
    n_htc = max(1, int(opts.factorial_design_type_split_plot_number_hard_to_change_factors))
    replications = max(1, int(opts.replications))
    repetitions = max(0, int(opts.repetitions))
    selected_row = int(opts.selected_row)

    factors_parsed = _parse_categorical_table(
        opts.categorical_variables, n_factors, max_levels, two_level=two_level
    )
    factor_names = [nm for nm, _ in factors_parsed]
    factor_levels = [lvls for _, lvls in factors_parsed]

    avail = _factorial_available_designs(factorial_type, n_factors, n_htc, max_levels)
    max_row = len(avail)
    ready = (not two_level) or (selected_row >= 0 and (selected_row + 1) <= max_row)

    # Parse block setting
    blocks_raw = str(opts.blocks or "1")
    eff_blocks_raw = blocks_raw if factorial_type == "factorialTypeDefault" else "1"
    legacy_blocks = eff_blocks_raw in ("2", "4", "8")
    n_blocks = int(re.sub(r"^higherOrder", "", eff_blocks_raw) or "1")
    eff_centerpoints = 0 if (not two_level or factorial_type == "factorialTypeSplit") else max(0, int(opts.centerpoints))

    # Build Design Summary table (transposed Variable / Value layout matching Classic)
    summary_rows: list[dict[str, Any]] = [
        {"variable": "Factors", "value": n_factors},
    ]
    summary_notes: list[str] = []
    base_runs: int | None = None
    total_runs: int | None = None
    total_blocks: int | None = None

    if not ready:
        summary_notes.append("Please select a row in the design table.")
    else:
        if two_level:
            spec = avail[selected_row]
            base_runs = int(spec["runs"])
            total_runs = (base_runs * replications) + (n_blocks * eff_centerpoints * replications) + repetitions
            total_blocks = (n_blocks * replications) if n_blocks > 1 else 1
            summary_rows.extend(
                [
                    {"variable": "Base runs", "value": base_runs},
                    {"variable": "Base blocks", "value": n_blocks},
                    {"variable": "Centre points per block", "value": eff_centerpoints},
                    {"variable": "Replications", "value": replications},
                    {"variable": "Repetitions", "value": repetitions},
                    {"variable": "Total runs", "value": total_runs},
                    {"variable": "Total blocks", "value": total_blocks},
                ]
            )
            if legacy_blocks:
                summary_notes.append("This design uses the legacy block assignment.")
        else:
            base_runs = int(math.prod(len(lvls) for lvls in factor_levels))
            total_runs = base_runs * replications + repetitions
            total_blocks = 1
            summary_rows.extend(
                [
                    {"variable": "Base runs", "value": base_runs},
                    {"variable": "Replications", "value": replications},
                    {"variable": "Repetitions", "value": repetitions},
                    {"variable": "Total runs", "value": total_runs},
                    {"variable": "Total blocks", "value": total_blocks},
                ]
            )

        if total_runs is not None and total_runs > 100_000:
            report._upsert(
                _error_table_node(
                    "design_summary",
                    "Design Summary",
                    "Cannot create designs with more than 100000 total runs.",
                )
            )
            return report

        if not opts.display_design:
            summary_notes.append("Click 'Display design' to show the design.")

    export_title = _clean_export_title(opts.export_design_file, "Factorial Design")
    if opts.actual_exporter and ready:
        summary_notes.append(f"The design dataset '{export_title}' has been created in the workspace.")
    elif opts.export_design_file.strip() and not opts.actual_exporter and ready:
        summary_notes.append("The design dataset is not created until 'Create design dataset in workspace' is checked.")

    report.table(
        "design_summary",
        "Design Summary",
        columns=[
            jasp.TableColumn(key="variable", label="Variable", type="string"),
            jasp.TableColumn(key="value", label="Value", type="int"),
        ],
        rows=summary_rows,
        footnotes=_make_footnotes(summary_notes, "sum"),
    )

    if not ready:
        return report

    if len(set(factor_names)) != n_factors:
        report._upsert(_error_table_node("design_error", "Factorial Design", "Duplicate factor names are not allowed."))
        return report

    seed_val = int(opts.seed) if opts.set_seed else int(opts.random_seed)
    try:
        gen = _generate_factorial_design_step(
            factorial_type=factorial_type,
            n_factors=n_factors,
            n_runs=int(base_runs or 4),
            factor_names=tuple(factor_names),
            factor_levels=tuple(tuple(lvls) for lvls in factor_levels),
            custom_generators=str(opts.factorial_type_specify_generators or ""),
            n_htc=n_htc,
            n_blocks=n_blocks,
            legacy_blocks=legacy_blocks,
            n_centerpoints=eff_centerpoints,
            replications=replications,
            repetitions=repetitions,
            seed=seed_val,
        )
    except Exception as exc:
        report._upsert(
            _error_table_node(
                "design_error",
                "Factorial Design",
                f"The analysis failed with the following error message: {exc}",
            )
        )
        return report

    if gen.get("empty"):
        return report

    # Alias Structure Table (when requested and factorialTypeDefault)
    if opts.show_alias_structure and factorial_type == "factorialTypeDefault":
        alias_notes: list[str] = []
        if gen.get("factor_key_note"):
            alias_notes.append(gen["factor_key_note"])
        if gen.get("alias_note"):
            alias_notes.append(gen["alias_note"])
        report.table(
            "alias_structure",
            "Alias Structure",
            columns=[jasp.TableColumn(key="Aliases", label="Aliases", type="string")],
            rows=[{"Aliases": row_s} for row_s in gen["aliases"]],
            footnotes=_make_footnotes(alias_notes, "alias"),
        )

    # Sort rows according to runOrder
    mat = np.array(gen["matrix"], dtype=np.int64)
    ro_arr = np.array(gen["ro"], dtype=np.int64)
    sro_arr = np.array(gen["sro"], dtype=np.int64)
    blocks_col = gen["blocks"]
    reps_col = gen["reps"]

    if opts.run_order == "runOrderStandard":
        if reps_col is not None:
            order_idx = np.lexsort((ro_arr, sro_arr, np.array(reps_col, dtype=np.int64)))
        else:
            order_idx = np.lexsort((ro_arr, sro_arr))
    else:
        order_idx = np.argsort(ro_arr, kind="stable")

    # Decode factor level values if requested
    decoded_cols: list[list[Any]] = []
    is_numeric_col: list[bool] = []
    for f_idx in range(n_factors):
        raw_vals = [int(mat[i, f_idx]) for i in order_idx]
        if opts.coded_output:
            decoded_cols.append(raw_vals)
            is_numeric_col.append(True)
        else:
            lvls = factor_levels[f_idx]
            if two_level:
                mapped = ["center" if v == 0 else (lvls[0] if v < 0 else lvls[1]) for v in raw_vals]
            else:
                mapped = [lvls[v - 1] if 1 <= v <= len(lvls) else str(v) for v in raw_vals]
            # Check whether all values parse cleanly as finite numbers (for export typing)
            all_num = True
            num_vals: list[float] = []
            for mv in mapped:
                try:
                    fv = float(mv)
                    if not math.isfinite(fv):
                        all_num = False
                        break
                    num_vals.append(fv)
                except ValueError:
                    all_num = False
                    break
            decoded_cols.append(num_vals if all_num else mapped)
            is_numeric_col.append(all_num)

    # Design Table
    if opts.display_design:
        def _meta_label(lbl: str) -> str:
            return f"{lbl} (design)" if lbl in factor_names else lbl

        fac_keys = _make_unique_names(factor_names, reserved=("ro", "sro", "Block", "Replication"))
        t_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="ro", label=_meta_label("Run Order"), type="int"),
            jasp.TableColumn(key="sro", label=_meta_label("Standard Order"), type="int"),
        ]
        for fk, fn in zip(fac_keys, factor_names):
            t_cols.append(jasp.TableColumn(key=fk, label=fn, type="string"))
        if blocks_col is not None:
            t_cols.append(jasp.TableColumn(key="Block", label=_meta_label("Block"), type="int"))
        if reps_col is not None:
            t_cols.append(jasp.TableColumn(key="Replication", label=_meta_label("Replication"), type="int"))

        t_rows: list[dict[str, Any]] = []
        for out_r, src_i in enumerate(order_idx):
            row_d: dict[str, Any] = {
                "ro": int(ro_arr[src_i]),
                "sro": int(sro_arr[src_i]),
            }
            for f_idx, fk in enumerate(fac_keys):
                v = decoded_cols[f_idx][out_r]
                row_d[fk] = str(int(v)) if isinstance(v, (int, np.integer)) else (f"{v:g}" if isinstance(v, float) else str(v))
            if blocks_col is not None:
                row_d["Block"] = int(blocks_col[src_i])
            if reps_col is not None:
                row_d["Replication"] = int(reps_col[src_i])
            t_rows.append(row_d)

        design_notes: list[str] = []
        if factorial_type == "factorialTypeSplit":
            htc_names = ", ".join(factor_names[: min(n_htc, n_factors)])
            design_notes.append(f"Hard-to-change factors: {htc_names}")
        design_notes.append(f"Run order randomized with seed {gen['seed']}.")

        report.table(
            "factorial_design",
            "Factorial Design",
            columns=t_cols,
            rows=t_rows,
            footnotes=_make_footnotes(design_notes, "des"),
        )

    # NEO Dataset Output (ZERO disk I/O!)
    if opts.actual_exporter:
        n_out = len(order_idx)
        export_names = _make_unique_names(
            list(factor_names)
            + ["RunOrder", "StandardOrder"]
            + (["Block"] if blocks_col is not None else [])
            + (["Replication"] if reps_col is not None else [])
            + ["Response"]
        )
        fac_export_names = export_names[:n_factors]
        meta_export_names = export_names[n_factors:]
        ro_col_name = meta_export_names[0]
        sro_col_name = meta_export_names[1]
        pos_m = 2
        blk_col_name = None
        if blocks_col is not None:
            blk_col_name = meta_export_names[pos_m]
            pos_m += 1
        rep_col_name = None
        if reps_col is not None:
            rep_col_name = meta_export_names[pos_m]
            pos_m += 1
        resp_col_name = meta_export_names[pos_m]

        series_list: list[pl.Series] = [
            pl.Series(ro_col_name, [int(ro_arr[i]) for i in order_idx], dtype=pl.Int64),
            pl.Series(sro_col_name, [int(sro_arr[i]) for i in order_idx], dtype=pl.Int64),
        ]
        col_types: dict[str, Literal["scale", "ordinal", "nominal"]] = {
            ro_col_name: "scale",
            sro_col_name: "scale",
        }
        for f_idx, fn in enumerate(fac_export_names):
            vals = decoded_cols[f_idx]
            if is_numeric_col[f_idx] and two_level:
                series_list.append(pl.Series(fn, [float(v) for v in vals], dtype=pl.Float64))
                col_types[fn] = "scale"
            elif is_numeric_col[f_idx]:
                series_list.append(pl.Series(fn, [str(v) for v in vals], dtype=pl.Utf8))
                col_types[fn] = "nominal"
            else:
                series_list.append(pl.Series(fn, [str(v) for v in vals], dtype=pl.Utf8))
                col_types[fn] = "nominal"

        if blk_col_name is not None and blocks_col is not None:
            series_list.append(pl.Series(blk_col_name, [str(int(blocks_col[i])) for i in order_idx], dtype=pl.Utf8))
            col_types[blk_col_name] = "nominal"
        if rep_col_name is not None and reps_col is not None:
            series_list.append(pl.Series(rep_col_name, [str(int(reps_col[i])) for i in order_idx], dtype=pl.Utf8))
            col_types[rep_col_name] = "nominal"

        series_list.append(pl.Series(resp_col_name, [None] * n_out, dtype=pl.Float64))
        col_types[resp_col_name] = "scale"

        export_df = pl.DataFrame(series_list)
        report.output_dataset(
            "design_dataset",
            title=export_title,
            data=export_df,
            column_types=col_types,
            commit="auto",
        )

    return report


# ===========================================================================
# SECTION 2: `doeResponseSurfaceMethodology` (CCD & Box-Behnken Designs)
# ===========================================================================

# Exact default specs mirroring `.doeRsmDefaultDesigns` in `doeResponseSurfaceMethodology.R`
_CCD_DEFAULT_DESIGNS: dict[int, list[dict[str, int]]] = {
    2: [{"cube": 5, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 3, "axial": 3, "designType": 0, "rotatable": 1}],
    3: [{"cube": 6, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 4, "axial": 2, "designType": 0, "rotatable": 0}],
    4: [{"cube": 7, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 4, "axial": 2, "designType": 0, "rotatable": 1}],
    5: [{"cube": 10, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 8, "axial": 4, "designType": 0, "rotatable": 0}],
    6: [{"cube": 14, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 8, "axial": 6, "designType": 0, "rotatable": 1}],
    7: [{"cube": 10, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 8, "axial": 10, "designType": 0, "rotatable": 1}],
    8: [{"cube": 10, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 8, "axial": 8, "designType": 0, "rotatable": 1}],
    9: [{"cube": 10, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 8, "axial": 6, "designType": 0, "rotatable": 1}],
    10: [{"cube": 10, "axial": 0, "designType": 0, "rotatable": 1}, {"cube": 8, "axial": 4, "designType": 0, "rotatable": 1}],
}

_BBD_DEFAULT_DESIGNS: dict[int, dict[str, int]] = {
    3: {"runs": 15, "blocks": 1, "centerpoints": 3},
    4: {"runs": 33, "blocks": 3, "centerpoints": 3},
    5: {"runs": 46, "blocks": 2, "centerpoints": 3},
    6: {"runs": 54, "blocks": 1, "centerpoints": 6},
    7: {"runs": 62, "blocks": 1, "centerpoints": 6},
    9: {"runs": 130, "blocks": 1, "centerpoints": 10},
    10: {"runs": 170, "blocks": 1, "centerpoints": 10},
}

# Exact Box-Behnken BIBD/PBIBD block structures (matching rsm::bbd & Box-Behnken 1960)
_BBD_STRUCTURES: dict[int, list[list[tuple[int, ...]]]] = {
    3: [[(0, 1), (0, 2), (1, 2)]],
    4: [[(0, 1), (2, 3)], [(0, 3), (1, 2)], [(0, 2), (1, 3)]],
    5: [
        [(0, 1), (0, 2), (2, 3), (3, 4), (1, 4)],
        [(0, 3), (0, 4), (1, 2), (1, 3), (2, 4)],
    ],
    6: [[(0, 1, 3), (1, 2, 4), (2, 3, 5), (0, 3, 4), (1, 4, 5), (0, 2, 5)]],
    7: [[(0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (0, 4, 5), (1, 5, 6), (0, 2, 6)]],
    9: [
        [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
            (0, 3, 6), (1, 4, 7), (2, 5, 8),
            (0, 4, 8), (1, 5, 6), (2, 3, 7),
            (0, 5, 7), (1, 3, 8), (2, 4, 6),
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
        ]
    ],
    10: [
        [
            (0, 1, 2, 5), (1, 2, 3, 6), (2, 3, 4, 7), (3, 4, 5, 8), (4, 5, 6, 9),
            (5, 6, 7, 0), (6, 7, 8, 1), (7, 8, 9, 2), (8, 9, 0, 3), (9, 0, 1, 4),
        ]
    ],
}


def _rsm_compute_alpha(
    k: int, design_type_frac: int, center_cube: int, center_star: int, alpha_mode: Literal["rotatable", "orthogonal"]
) -> float:
    """Exact mirror of `.doeRsmComputeAlpha` in `doeResponseSurfaceMethodology.R`."""
    if alpha_mode == "rotatable":
        return float(2.0 ** ((k - design_type_frac) / 4.0))
    factorial_points = 2.0 ** (k - design_type_frac)
    cube_size = factorial_points + float(center_cube)
    star_size = 2.0 * float(k) + float(center_star)
    ratio = factorial_points / cube_size
    return math.sqrt(star_size * ratio / 2.0)


def _rsm_compute_ccd_runs(k: int, design_type_frac: int, center_cube: int, center_star: int) -> int:
    return (1 << (k - design_type_frac)) + int(center_cube) + 2 * k + int(center_star)


def _yates_cube(k: int) -> np.ndarray:
    """Return `(2^k, k)` matrix of {-1.0, +1.0} in Yates order (first factor varies fastest)."""
    n = 1 << k
    rows = np.arange(n, dtype=np.int64)
    mat = np.empty((n, k), dtype=np.float64)
    for j in range(k):
        mat[:, j] = np.where(((rows >> j) & 1) == 1, 1.0, -1.0)
    return mat


@jasp.step(cache="auto")
def _generate_rsm_design_step(
    design_type: str,
    n_continuous: int,
    center_cube: int,
    center_axial: int,
    alpha: float,
    replicates: int,
    cat_names: tuple[str, ...],
    cat_levels: tuple[tuple[str, ...], ...],
    seed: int,
) -> dict[str, Any]:
    """Cached core RSM (CCD / BBD) design generator."""
    rng = np.random.default_rng(int(seed))
    k = int(n_continuous)

    blocks_base: list[int] | None = None
    reps_base: list[int] | None = None

    if design_type == "centralCompositeDesign":
        cube = _yates_cube(k)
        c_pts = np.zeros((max(0, int(center_cube)), k), dtype=np.float64)
        axial_rows: list[np.ndarray] = []
        for j in range(k):
            neg = np.zeros(k, dtype=np.float64)
            pos = np.zeros(k, dtype=np.float64)
            neg[j] = -float(alpha)
            pos[j] = float(alpha)
            axial_rows.extend([neg, pos])
        star = np.vstack(axial_rows)
        a_pts = np.zeros((max(0, int(center_axial)), k), dtype=np.float64)
        single = np.vstack([p for p in (cube, c_pts, star, a_pts) if p.shape[0] > 0])
        base_mat = np.vstack([single for _ in range(replicates)])
        if replicates > 1:
            reps_base = [r for r in range(1, replicates + 1) for _ in range(single.shape[0])]
    else:
        # Box-Behnken Design
        if k not in _BBD_STRUCTURES:
            raise ValueError(f"Box-Behnken designs are not supported for {k} variables.")
        block_specs = _BBD_STRUCTURES[k]
        is_blocked = len(block_specs) > 1
        n0 = max(0, int(center_cube))

        single_chunks: list[np.ndarray] = []
        single_blocks: list[int] = []
        for b_idx, tuples_in_block in enumerate(block_specs, start=1):
            for tup in tuples_in_block:
                sub_cube = _yates_cube(len(tup))
                chunk = np.zeros((sub_cube.shape[0], k), dtype=np.float64)
                for col_pos, factor_idx in enumerate(tup):
                    chunk[:, factor_idx] = sub_cube[:, col_pos]
                single_chunks.append(chunk)
                single_blocks.extend([b_idx] * chunk.shape[0])
            if n0 > 0:
                single_chunks.append(np.zeros((n0, k), dtype=np.float64))
                single_blocks.extend([b_idx] * n0)

        single = np.vstack(single_chunks)
        n_single = single.shape[0]
        max_b = len(block_specs)

        mat_reps: list[np.ndarray] = []
        blk_reps: list[int] = []
        rep_reps: list[int] = []
        for r in range(1, replicates + 1):
            mat_reps.append(single)
            if is_blocked:
                blk_reps.extend([b + (r - 1) * max_b for b in single_blocks])
            rep_reps.extend([r] * n_single)

        base_mat = np.vstack(mat_reps)
        blocks_base = blk_reps if is_blocked else None
        reps_base = rep_reps if replicates > 1 else None

    n_base = base_mat.shape[0]
    sro_base = list(range(1, n_base + 1))

    # Expand over discrete factors (matching `.doeRsmReplicateDesignForCategoricalVariables`, first varies fastest)
    cat_cols_out: list[list[str]] = []
    if cat_names:
        clean_levels = [
            list(dict.fromkeys([lv.strip() for lv in lvls if lv.strip() != ""])) or ["a", "b"]
            for lvls in cat_levels
        ]
        # R's expand.grid varies first factor fastest
        combos = list(itertools.product(*reversed(clean_levels)))
        combos = [tuple(reversed(c)) for c in combos]

        exp_mat_parts: list[np.ndarray] = []
        exp_sro: list[int] = []
        exp_blk: list[int] = []
        exp_rep: list[int] = []
        cat_cols_out = [[] for _ in cat_names]

        for c_idx, combo in enumerate(combos):
            exp_mat_parts.append(base_mat)
            exp_sro.extend([s + n_base * c_idx for s in sro_base])
            if blocks_base is not None:
                exp_blk.extend(blocks_base)
            if reps_base is not None:
                exp_rep.extend(reps_base)
            for j, lv in enumerate(combo):
                cat_cols_out[j].extend([lv] * n_base)

        full_mat = np.vstack(exp_mat_parts)
        sro_all = exp_sro
        blocks_all = exp_blk if blocks_base is not None else None
        reps_all = exp_rep if reps_base is not None else None
    else:
        full_mat = base_mat
        sro_all = sro_base
        blocks_all = blocks_base
        reps_all = reps_base

    n_total = full_mat.shape[0]
    raw_perm = rng.permutation(n_total) + 1
    if blocks_all is not None:
        # Randomize within each block; blocks run consecutively (exact match to R line 226)
        blk_arr = np.array(blocks_all, dtype=np.int64)
        order_by_blk = np.lexsort((raw_perm, blk_arr))
        ro_arr = np.empty(n_total, dtype=np.int64)
        ro_arr[order_by_blk] = np.arange(1, n_total + 1, dtype=np.int64)
    else:
        ro_arr = raw_perm

    return {
        "matrix": full_mat.tolist(),
        "ro": ro_arr.tolist(),
        "sro": sro_all,
        "blocks": blocks_all,
        "reps": reps_all,
        "cat_cols": cat_cols_out,
        "seed": int(seed),
    }


@jasp.analysis("doeResponseSurfaceMethodology", options_model=DoeRsmOptions)
def doe_response_surface_methodology(opts: DoeRsmOptions) -> jasp.Report:
    report = jasp.Report()

    design_type = opts.design_type or "centralCompositeDesign"
    is_ccd = design_type == "centralCompositeDesign"
    k = int(opts.number_of_continuous)
    n_cat = max(0, int(opts.number_of_categorical))
    max_cat_levels = max(2, int(opts.categorical_no_levels))
    replicates = max(1, int(opts.replicates))
    selected_row = int(opts.selected_row)

    ready = selected_row >= 0 and not (not is_ccd and selected_row > 0)

    cont_parsed = _parse_continuous_table(opts.continuous_variables, k)
    cat_parsed = (
        _parse_categorical_table(
            opts.categorical_variables, n_cat, max_cat_levels, name_offset=k, two_level=False
        )
        if n_cat > 0
        else []
    )
    cont_names = [nm for nm, _, _ in cont_parsed]
    cat_names = [nm for nm, _ in cat_parsed]
    cat_levels = [lvls for _, lvls in cat_parsed]

    if not is_ccd and k == 8:
        report._upsert(
            _error_table_node(
                "rsm_summary",
                "Design Summary",
                "Box-Behnken designs are not supported for 8 variables.",
            )
        )
        return report

    if is_ccd and (k < 2 or k > 10):
        report._upsert(
            _error_table_node(
                "rsm_summary",
                "Design Summary",
                f"Central composite designs require between 2 and 10 continuous factors (got {k}).",
            )
        )
        return report

    if not is_ccd and k not in _BBD_DEFAULT_DESIGNS:
        report._upsert(
            _error_table_node(
                "rsm_summary",
                "Design Summary",
                f"Box-Behnken designs are not supported for {k} variables.",
            )
        )
        return report

    # Resolve selected design specification
    spec: dict[str, Any] | None = None
    if ready:
        if is_ccd:
            ccd_rows = _CCD_DEFAULT_DESIGNS[k]
            if selected_row < len(ccd_rows):
                base_spec = dict(ccd_rows[selected_row])
                cube_cp = (
                    int(round(opts.custom_cube_block))
                    if opts.center_point_type == "custom"
                    else int(base_spec["cube"])
                )
                axial_cp = (
                    int(round(opts.custom_axial_block))
                    if opts.center_point_type == "custom"
                    else int(base_spec["axial"])
                )
                cube_cp = max(0, cube_cp)
                axial_cp = max(0, axial_cp)
                if opts.alpha_type == "faceCentered":
                    alpha_val = 1.0
                elif opts.alpha_type == "custom":
                    alpha_val = float(opts.custom_alpha_value)
                else:
                    alpha_mode: Literal["rotatable", "orthogonal"] = (
                        "rotatable" if base_spec["rotatable"] == 1 else "orthogonal"
                    )
                    alpha_val = _rsm_compute_alpha(k, base_spec["designType"], cube_cp, axial_cp, alpha_mode)
                base_runs = _rsm_compute_ccd_runs(k, base_spec["designType"], cube_cp, axial_cp)
                spec = {
                    "runs": base_runs,
                    "cube": cube_cp,
                    "axial": axial_cp,
                    "alpha": alpha_val,
                    "blocks": 1,
                }
        else:
            bbd_base = dict(_BBD_DEFAULT_DESIGNS[k])
            cp = (
                max(0, int(round(opts.custom_cube_block)))
                if opts.center_point_type == "custom"
                else int(bbd_base["centerpoints"])
            )
            base_runs = int(bbd_base["runs"]) + int(bbd_base["blocks"]) * (cp - int(bbd_base["centerpoints"]))
            spec = {
                "runs": base_runs,
                "centerpoints": cp,
                "blocks": int(bbd_base["blocks"]),
                "cube": cp,
                "axial": 0,
                "alpha": 1.0,
            }

    if spec is None:
        report.table(
            "rsm_summary",
            "Design Summary",
            columns=[
                jasp.TableColumn(key="variable", label="Variable", type="string"),
                jasp.TableColumn(key="value", label="Value", type="number"),
            ],
            rows=[
                {"variable": "Continuous factors", "value": k},
                {"variable": "Discrete factors", "value": n_cat},
            ],
            footnotes=_make_footnotes(["Please select a row in the design table."], "rsm_sum"),
        )
        return report

    fac_mult = 1
    if n_cat > 0:
        fac_mult = int(
            math.prod(max(1, len(dict.fromkeys(lv.strip() for lv in lvls if lv.strip() != ""))) for lvls in cat_levels)
        )
    base_runs = int(spec["runs"])
    total_runs = base_runs * replicates * fac_mult
    total_blocks = (spec["blocks"] * replicates) if spec["blocks"] > 1 else 1

    summary_rows: list[dict[str, Any]] = [
        {"variable": "Continuous factors", "value": k},
        {"variable": "Discrete factors", "value": n_cat},
        {"variable": "Base runs", "value": base_runs},
    ]
    if not is_ccd:
        summary_rows.append({"variable": "Base blocks", "value": spec["blocks"]})
    summary_rows.extend(
        [
            {"variable": "Replicates", "value": replicates},
            {"variable": "Total runs", "value": total_runs},
        ]
    )
    if not is_ccd:
        summary_rows.append({"variable": "Total blocks", "value": total_blocks})
        summary_rows.append({"variable": "Centre points", "value": spec["centerpoints"]})
    else:
        summary_rows.extend(
            [
                {"variable": "Centre points in cube", "value": spec["cube"]},
                {"variable": "Centre points in axial", "value": spec["axial"]},
                {"variable": "\u03B1", "value": float(spec["alpha"])},
            ]
        )

    export_title = _clean_export_title(opts.export_design_file, "Response Surface Design")
    sum_notes: list[str] = []
    if not opts.display_design:
        sum_notes.append("Click 'Display design' to show the design.")
    if opts.actual_exporter:
        sum_notes.append(f"The design dataset '{export_title}' has been created in the workspace.")

    report.table(
        "rsm_summary",
        "Design Summary",
        columns=[
            jasp.TableColumn(key="variable", label="Variable", type="string"),
            jasp.TableColumn(key="value", label="Value", type="number"),
        ],
        rows=summary_rows,
        footnotes=_make_footnotes(sum_notes, "rsm_sum"),
    )

    if not opts.display_design and not opts.actual_exporter:
        return report

    seed_val = int(opts.seed) if opts.set_seed else 123
    gen = _generate_rsm_design_step(
        design_type=design_type,
        n_continuous=k,
        center_cube=int(spec["cube"]),
        center_axial=int(spec["axial"]),
        alpha=float(spec["alpha"]),
        replicates=replicates,
        cat_names=tuple(cat_names),
        cat_levels=tuple(tuple(lvls) for lvls in cat_levels),
        seed=seed_val,
    )

    mat = np.array(gen["matrix"], dtype=np.float64)
    ro_arr = np.array(gen["ro"], dtype=np.int64)
    sro_arr = np.array(gen["sro"], dtype=np.int64)
    blocks_col = gen["blocks"]
    reps_col = gen["reps"]
    cat_cols = gen["cat_cols"]

    if opts.run_order == "runOrderStandard":
        order_idx = np.argsort(sro_arr, kind="stable")
    else:
        order_idx = np.argsort(ro_arr, kind="stable")

    # Decode continuous columns if uncoded output requested
    disp_mat = mat[order_idx].copy()
    if not opts.coded_output:
        for j, (_, low, high) in enumerate(cont_parsed):
            half = (high - low) / 2.0
            mid = (high + low) / 2.0
            disp_mat[:, j] = disp_mat[:, j] * half + mid

    if opts.display_design:
        t_title = (
            "Response Surface Design - Central Composite Design"
            if is_ccd
            else "Response Surface Design - Box-Behnken design"
        )
        t_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="run.order", label="Run order", type="int"),
            jasp.TableColumn(key="std.order", label="Standard order", type="int"),
        ]
        for j, nm in enumerate(cont_names, start=1):
            t_cols.append(jasp.TableColumn(key=f"x{j}", label=nm, type="number", overtitle="Continuous factors"))
        if blocks_col is not None:
            t_cols.append(jasp.TableColumn(key="Block", label="Block", type="string"))
        if reps_col is not None:
            t_cols.append(jasp.TableColumn(key="Replication", label="Replication", type="int"))
        for j, nm in enumerate(cat_names, start=1):
            t_cols.append(jasp.TableColumn(key=f"x_cat{j}", label=nm, type="string", overtitle="Discrete factors"))

        t_rows: list[dict[str, Any]] = []
        for out_r, src_i in enumerate(order_idx):
            row_d: dict[str, Any] = {
                "run.order": int(ro_arr[src_i]),
                "std.order": int(sro_arr[src_i]),
            }
            for j in range(k):
                row_d[f"x{j + 1}"] = float(disp_mat[out_r, j])
            if blocks_col is not None:
                row_d["Block"] = str(int(blocks_col[src_i]))
            if reps_col is not None:
                row_d["Replication"] = int(reps_col[src_i])
            for j in range(n_cat):
                row_d[f"x_cat{j + 1}"] = str(cat_cols[j][src_i])
            t_rows.append(row_d)

        report.table("rsm_design", t_title, columns=t_cols, rows=t_rows)

    # NEO Dataset Output (ZERO disk I/O!)
    if opts.actual_exporter:
        n_out = len(order_idx)
        all_fac_names = list(cont_names) + list(cat_names)
        export_names = _make_unique_names(
            all_fac_names
            + ["RunOrder", "StandardOrder"]
            + (["Block"] if blocks_col is not None else [])
            + (["Replication"] if reps_col is not None else [])
            + ["Response"]
        )
        cont_export = export_names[:k]
        cat_export = export_names[k : k + n_cat]
        meta_export = export_names[k + n_cat :]
        ro_name, sro_name = meta_export[0], meta_export[1]
        pos_m = 2
        blk_name = None
        if blocks_col is not None:
            blk_name = meta_export[pos_m]
            pos_m += 1
        rep_name = None
        if reps_col is not None:
            rep_name = meta_export[pos_m]
            pos_m += 1
        resp_name = meta_export[pos_m]

        series_list: list[pl.Series] = [
            pl.Series(ro_name, [int(ro_arr[i]) for i in order_idx], dtype=pl.Int64),
            pl.Series(sro_name, [int(sro_arr[i]) for i in order_idx], dtype=pl.Int64),
        ]
        col_types: dict[str, Literal["scale", "ordinal", "nominal"]] = {
            ro_name: "scale",
            sro_name: "scale",
        }
        for j, cn in enumerate(cont_export):
            series_list.append(pl.Series(cn, disp_mat[:, j].tolist(), dtype=pl.Float64))
            col_types[cn] = "scale"
        if blk_name is not None and blocks_col is not None:
            series_list.append(pl.Series(blk_name, [str(int(blocks_col[i])) for i in order_idx], dtype=pl.Utf8))
            col_types[blk_name] = "nominal"
        if rep_name is not None and reps_col is not None:
            series_list.append(pl.Series(rep_name, [str(int(reps_col[i])) for i in order_idx], dtype=pl.Utf8))
            col_types[rep_name] = "nominal"
        for j, cn in enumerate(cat_export):
            series_list.append(pl.Series(cn, [str(cat_cols[j][i]) for i in order_idx], dtype=pl.Utf8))
            col_types[cn] = "nominal"
        series_list.append(pl.Series(resp_name, [None] * n_out, dtype=pl.Float64))
        col_types[resp_name] = "scale"

        export_df = pl.DataFrame(series_list)
        report.output_dataset(
            "design_dataset",
            title=export_title,
            data=export_df,
            column_types=col_types,
            commit="auto",
        )

    return report


# ===========================================================================
# SECTION 3: `doeAnalysis` (Factorial & Response Surface Analysis)
# ===========================================================================


@dataclass(frozen=True)
class _ModelTerm:
    """Canonical representation of one model term (main effect, interaction, squared, block, covariate)."""

    factors: tuple[str, ...]  # column tokens (length 1 for main/squared/block/cov, >=2 for interaction)
    squared: bool = False  # True only for I(x^2) (len(factors) == 1)

    @property
    def canonical_key(self) -> tuple[tuple[str, ...], bool]:
        return (tuple(sorted(self.factors)), self.squared)

    def label(self, display_map: dict[str, str], sep: str = _INTERACTION_COEF) -> str:
        if self.squared:
            return f"{display_map.get(self.factors[0], self.factors[0])}^2"
        return sep.join(display_map.get(f, f) for f in self.factors)

    def r_label(self) -> str:
        if self.squared:
            return f"I({self.factors[0]}^2)"
        return ":".join(self.factors)


@dataclass
class _FactorSpec:
    """Metadata for a predictor / block / covariate column in a fitted DoE model."""

    token: str
    display: str
    kind: Literal["continuous", "discrete", "block", "covariate"]
    levels: list[str] = field(default_factory=list)  # for discrete / block (observed levels)
    is_numeric_coded: bool = False  # True in coded mode for continuous, covariate, and 2-level discrete
    low_str: str = "-1"
    high_str: str = "1"
    low_num: float | None = None
    high_num: float | None = None
    level_to_code: dict[str, float] = field(default_factory=dict)


@dataclass
class _LinearFit:
    """Result of left-to-right rank-revealing QR OLS fit (mirroring R's `lm()`)."""

    terms: list[_ModelTerm]
    col_names: list[str]  # decoded display column names (without whitespace)
    col_tokens: list[tuple[str, ...]]  # raw tokens involved in each column
    col_level_indices: list[tuple[tuple[str, int], ...]]  # (discrete_token, 0-based level idx) per col
    assign: np.ndarray  # int array: 0 for intercept, 1..len(terms) for each term
    X: np.ndarray  # (n, p)
    y: np.ndarray  # (n,)
    coefs: np.ndarray  # (p,) with np.nan for aliased columns
    aliased: np.ndarray  # bool (p,)
    rank: int
    df_resid: int
    fitted: np.ndarray  # (n,)
    residuals: np.ndarray  # (n,)
    rss: float
    tss: float
    sigma: float  # residual std error (nan if df_resid == 0)
    se: np.ndarray  # (p,) nan for aliased or saturated
    t_vals: np.ndarray  # (p,)
    p_vals: np.ndarray  # (p,)
    cov_unscaled: np.ndarray  # (rank, rank) (X_kept^T X_kept)^{-1}
    vcov: np.ndarray  # (rank, rank) sigma^2 * cov_unscaled
    hat: np.ndarray  # (n,) leverage values
    null_basis: np.ndarray | None  # (p, p-rank) orthonormal basis of null space of scaled X
    col_scales: np.ndarray  # (p,) column 2-norms (1 for zero cols)
    estimable_coefs: np.ndarray  # bool (p,)
    factor_specs: dict[str, _FactorSpec]  # specs used to build X


def _left_to_right_qr_rank(X: np.ndarray, tol: float = 1e-7) -> tuple[list[int], list[int]]:
    """Left-to-right incremental Gram-Schmidt rank test matching R's `dqrdc2` column dropping order."""
    n, p = X.shape
    kept: list[int] = []
    dropped: list[int] = []
    q_cols: list[np.ndarray] = []

    for j in range(p):
        col = X[:, j].astype(np.float64, copy=True)
        orig_norm = float(np.linalg.norm(col))
        if orig_norm == 0.0:
            dropped.append(j)
            continue
        # Two passes of Modified Gram-Schmidt for numerical stability
        v = col.copy()
        for _ in range(2):
            for q in q_cols:
                v = v - float(np.dot(q, v)) * q
        rem_norm = float(np.linalg.norm(v))
        if rem_norm <= tol * orig_norm or len(kept) >= n:
            dropped.append(j)
        else:
            q_cols.append(v / rem_norm)
            kept.append(j)
    return kept, dropped


def _column_scales(X: np.ndarray) -> np.ndarray:
    norms = np.sqrt(np.sum(X * X, axis=0))
    return np.where(norms == 0.0, 1.0, norms)


def _compute_null_space(X: np.ndarray, rank: int) -> tuple[np.ndarray | None, np.ndarray]:
    scales = _column_scales(X)
    if rank >= X.shape[1]:
        return None, scales
    Xs = X / scales[None, :]
    _, _, vt = np.linalg.svd(Xs, full_matrices=True)
    basis = vt[rank:, :].T  # (p, p - rank)
    return basis, scales


def _is_estimable_rows(
    X_rows: np.ndarray, null_basis: np.ndarray | None, col_scales: np.ndarray, tol: float = 1e-7
) -> np.ndarray:
    """Mirror `.doeEstimable(fit, x)` in `doeAnalysis.R`."""
    n_rows = X_rows.shape[0]
    if null_basis is None or null_basis.shape[1] == 0:
        return np.ones(n_rows, dtype=bool)
    scaled = X_rows / col_scales[None, :]
    proj = scaled @ null_basis
    proj_norm = np.sqrt(np.sum(proj * proj, axis=1))
    row_norm = np.sqrt(np.sum(scaled * scaled, axis=1))
    return proj_norm <= tol * row_norm


def _same_column_space(X1: np.ndarray, X2: np.ndarray, tol: float = 1e-7) -> bool:
    """Mirror `.doeSameColumnSpace(x1, x2)`."""
    def _rank_scaled(M: np.ndarray) -> int:
        s = _column_scales(M)
        Ms = M / s[None, :]
        sv = np.linalg.svd(Ms, compute_uv=False)
        if sv.size == 0 or sv[0] == 0.0:
            return 0
        return int(np.sum(sv > tol * sv[0]))

    r1 = _rank_scaled(X1)
    r2 = _rank_scaled(X2)
    if r1 != r2:
        return False
    return _rank_scaled(np.hstack([X1, X2])) == r1


def _encode_single_var_columns(
    vals_num: np.ndarray | None,
    vals_str: list[str | None] | None,
    spec: _FactorSpec,
    squared: bool = False,
) -> tuple[np.ndarray, list[str], list[tuple[tuple[str, int], ...]]]:
    """Build design matrix columns for one factor component (sum-to-zero contrasts for categorical)."""
    if spec.is_numeric_coded or spec.kind in ("continuous", "covariate"):
        assert vals_num is not None
        col = (vals_num ** 2) if squared else vals_num
        nm = f"{spec.display}^2" if squared else spec.display
        return col[:, None], [nm], [()]

    # Categorical (uncoded discrete, multi-level discrete, or block): sum-to-zero contrasts (contr.sum)
    assert vals_str is not None
    lvls = spec.levels
    L = len(lvls)
    n = len(vals_str)
    if L < 2:
        return np.empty((n, 0), dtype=np.float64), [], []
    mat = np.zeros((n, L - 1), dtype=np.float64)
    lvl_to_idx = {lv: idx for idx, lv in enumerate(lvls)}
    last = L - 1
    for i, v in enumerate(vals_str):
        if v is None:
            continue
        idx = lvl_to_idx.get(v)
        if idx is None:
            continue
        if idx == last:
            mat[i, :] = -1.0
        else:
            mat[i, idx] = 1.0
    names = [f"{spec.display}{c + 1}" for c in range(L - 1)]
    meta = [((spec.token, c),) for c in range(L - 1)]
    return mat, names, meta


def _build_design_matrix(
    terms: Sequence[_ModelTerm],
    num_data: dict[str, np.ndarray],
    str_data: dict[str, list[str | None]],
    factor_specs: dict[str, _FactorSpec],
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[tuple[str, ...]], list[tuple[tuple[str, int], ...]]]:
    """Assemble full design matrix `X`, `assign`, column names, and metadata."""
    cols_list: list[np.ndarray] = [np.ones((n_rows, 1), dtype=np.float64)]
    assign_list: list[int] = [0]
    col_names: list[str] = ["(Intercept)"]
    col_tokens: list[tuple[str, ...]] = [()]
    col_level_meta: list[tuple[tuple[str, int], ...]] = [()]

    for t_idx, term in enumerate(terms, start=1):
        if term.squared:
            tok = term.factors[0]
            spec = factor_specs[tok]
            mat, nms, metas = _encode_single_var_columns(num_data.get(tok), str_data.get(tok), spec, squared=True)
            if mat.shape[1] > 0:
                cols_list.append(mat)
                assign_list.extend([t_idx] * mat.shape[1])
                col_names.extend([nm.replace(" ", "") for nm in nms])
                col_tokens.extend([(tok,)] * mat.shape[1])
                col_level_meta.extend(metas)
        elif len(term.factors) == 1:
            tok = term.factors[0]
            spec = factor_specs[tok]
            mat, nms, metas = _encode_single_var_columns(num_data.get(tok), str_data.get(tok), spec, squared=False)
            if mat.shape[1] > 0:
                cols_list.append(mat)
                assign_list.extend([t_idx] * mat.shape[1])
                col_names.extend([nm.replace(" ", "") for nm in nms])
                col_tokens.extend([(tok,)] * mat.shape[1])
                col_level_meta.extend(metas)
        else:
            # Interaction: Kronecker-like product of component columns (first varies fastest, matching R)
            comp_mats: list[np.ndarray] = []
            comp_nms: list[list[str]] = []
            comp_metas: list[list[tuple[tuple[str, int], ...]]] = []
            for tok in term.factors:
                spec = factor_specs[tok]
                m_c, n_c, mt_c = _encode_single_var_columns(num_data.get(tok), str_data.get(tok), spec, squared=False)
                comp_mats.append(m_c)
                comp_nms.append(n_c)
                comp_metas.append(mt_c)
            if any(m_c.shape[1] == 0 for m_c in comp_mats):
                continue
            # R orders interaction columns with earlier factor indices varying fastest
            idx_ranges = [range(m_c.shape[1]) for m_c in comp_mats]
            combos = [tuple(reversed(c)) for c in itertools.product(*reversed(idx_ranges))]
            int_cols: list[np.ndarray] = []
            for comb in combos:
                vec = np.ones(n_rows, dtype=np.float64)
                nm_parts: list[str] = []
                meta_parts: list[tuple[str, int]] = []
                for c_i, col_j in enumerate(comb):
                    vec = vec * comp_mats[c_i][:, col_j]
                    nm_parts.append(comp_nms[c_i][col_j])
                    meta_parts.extend(comp_metas[c_i][col_j])
                int_cols.append(vec[:, None])
                assign_list.append(t_idx)
                col_names.append(_INTERACTION_COEF.join(nm_parts).replace(" ", ""))
                col_tokens.append(term.factors)
                col_level_meta.append(tuple(meta_parts))
            if int_cols:
                cols_list.append(np.hstack(int_cols))

    X = np.hstack(cols_list) if cols_list else np.ones((n_rows, 1), dtype=np.float64)
    return X, np.array(assign_list, dtype=np.int64), col_names, col_tokens, col_level_meta


def _fit_ols_from_matrix(
    X: np.ndarray,
    y: np.ndarray,
    terms: list[_ModelTerm],
    assign: np.ndarray,
    col_names: list[str],
    col_tokens: list[tuple[str, ...]],
    col_level_meta: list[tuple[tuple[str, int], ...]],
    factor_specs: dict[str, _FactorSpec],
) -> _LinearFit:
    n, p = X.shape
    kept, dropped = _left_to_right_qr_rank(X, tol=1e-7)
    rank = len(kept)
    aliased = np.zeros(p, dtype=bool)
    for d in dropped:
        aliased[d] = True

    Xk = X[:, kept] if rank > 0 else np.empty((n, 0), dtype=np.float64)
    coefs = np.full(p, np.nan, dtype=np.float64)
    if rank > 0:
        Q, R = np.linalg.qr(Xk, mode="reduced")
        beta_k = np.linalg.solve(R, Q.T @ y)
        coefs[kept] = beta_k
        fitted = Xk @ beta_k
        # (X_k^T X_k)^{-1} = R^{-1} (R^{-1})^T
        R_inv = np.linalg.solve(R, np.eye(rank))
        cov_unscaled = R_inv @ R_inv.T
        hat = np.sum(Q * Q, axis=1)
    else:
        fitted = np.zeros(n, dtype=np.float64)
        cov_unscaled = np.empty((0, 0), dtype=np.float64)
        hat = np.zeros(n, dtype=np.float64)

    residuals = y - fitted
    rss = float(np.sum(residuals * residuals))
    tss = float(np.sum((y - float(np.mean(y))) ** 2))
    df_resid = max(0, n - rank)

    se = np.full(p, np.nan, dtype=np.float64)
    t_vals = np.full(p, np.nan, dtype=np.float64)
    p_vals = np.full(p, np.nan, dtype=np.float64)
    if df_resid > 0:
        sigma = math.sqrt(rss / df_resid)
        vcov = (sigma ** 2) * cov_unscaled
        if rank > 0:
            se_k = np.sqrt(np.maximum(0.0, np.diag(vcov)))
            se[kept] = se_k
            with np.errstate(divide="ignore", invalid="ignore"):
                t_k = np.where(se_k > 0, coefs[kept] / se_k, np.nan)
            t_vals[kept] = t_k
            p_vals[kept] = np.where(np.isfinite(t_k), 2.0 * stats.t.sf(np.abs(t_k), df=df_resid), np.nan)
    else:
        sigma = float("nan")
        vcov = np.full((rank, rank), np.nan, dtype=np.float64)

    null_basis, col_scales = _compute_null_space(X, rank)
    estimable_coefs = _is_estimable_rows(np.eye(p, dtype=np.float64), null_basis, col_scales)
    estimable_coefs = estimable_coefs & (~aliased)

    return _LinearFit(
        terms=list(terms),
        col_names=col_names,
        col_tokens=col_tokens,
        col_level_indices=col_level_meta,
        assign=assign,
        X=X,
        y=y,
        coefs=coefs,
        aliased=aliased,
        rank=rank,
        df_resid=df_resid,
        fitted=fitted,
        residuals=residuals,
        rss=rss,
        tss=tss,
        sigma=sigma,
        se=se,
        t_vals=t_vals,
        p_vals=p_vals,
        cov_unscaled=cov_unscaled,
        vcov=vcov,
        hat=hat,
        null_basis=null_basis,
        col_scales=col_scales,
        estimable_coefs=estimable_coefs,
        factor_specs=factor_specs,
    )


def _fit_terms(
    terms: Sequence[_ModelTerm],
    y: np.ndarray,
    num_data: dict[str, np.ndarray],
    str_data: dict[str, list[str | None]],
    factor_specs: dict[str, _FactorSpec],
) -> _LinearFit:
    X, assign, col_names, col_tokens, col_meta = _build_design_matrix(terms, num_data, str_data, factor_specs, len(y))
    return _fit_ols_from_matrix(X, y, list(terms), assign, col_names, col_tokens, col_meta, factor_specs)


def _missing_lower_terms(terms: Sequence[_ModelTerm], display_map: dict[str, str]) -> list[str]:
    """Mirror `.doeMissingLowerTerms` in `doeAnalysis.R`."""
    present_keys = {t.canonical_key for t in terms}
    missing: list[str] = []
    seen_missing: set[tuple[tuple[str, ...], bool]] = set()
    for t in terms:
        if t.squared:
            req = _ModelTerm((t.factors[0],), squared=False)
            if req.canonical_key not in present_keys and req.canonical_key not in seen_missing:
                seen_missing.add(req.canonical_key)
                missing.append(req.label(display_map, sep=_INTERACTION_ANOVA))
        elif len(t.factors) > 1:
            # Check singletons and immediate (order-1) sub-interactions
            for f in t.factors:
                req = _ModelTerm((f,), squared=False)
                if req.canonical_key not in present_keys and req.canonical_key not in seen_missing:
                    seen_missing.add(req.canonical_key)
                    missing.append(req.label(display_map, sep=_INTERACTION_ANOVA))
            if len(t.factors) > 2:
                for sub in itertools.combinations(t.factors, len(t.factors) - 1):
                    req = _ModelTerm(sub, squared=False)
                    if req.canonical_key not in present_keys and req.canonical_key not in seen_missing:
                        seen_missing.add(req.canonical_key)
                        missing.append(req.label(display_map, sep=_INTERACTION_ANOVA))
    return missing


def _aliased_terms_split(fit: _LinearFit) -> tuple[list[_ModelTerm], list[_ModelTerm]]:
    """Return `(fully_aliased_terms, partially_aliased_terms)` mirroring `.doeAliasedTerms`."""
    full_a: list[_ModelTerm] = []
    part_a: list[_ModelTerm] = []
    for idx, term in enumerate(fit.terms, start=1):
        mask = fit.assign == idx
        n_cols = int(np.sum(mask))
        n_al = int(np.sum(fit.aliased[mask]))
        if n_cols > 0 and n_al == n_cols:
            full_a.append(term)
        elif 0 < n_al < n_cols:
            part_a.append(term)
    return full_a, part_a


def _aliased_with_partners(
    fit_coded_full: _LinearFit,
    removed_terms: Sequence[_ModelTerm],
    display_map: dict[str, str],
) -> list[str]:
    """Mirror `.doeAliasedWith` + `.doeCompleteAliasWeights` on scaled coded model matrix."""
    if not removed_terms or not np.any(fit_coded_full.aliased):
        return ["" for _ in removed_terms]
    X = fit_coded_full.X
    col_max = np.max(np.abs(X), axis=0)
    col_max = np.where(col_max == 0.0, 1.0, col_max)
    scaled = X / col_max[None, :]
    col_norms = np.maximum(1.0, np.sqrt(np.sum(scaled * scaled, axis=0)))
    scaled = scaled / col_norms[None, :]

    kept_idx = np.where(~fit_coded_full.aliased)[0]
    al_idx = np.where(fit_coded_full.aliased)[0]
    if kept_idx.size == 0 or al_idx.size == 0:
        return ["" for _ in removed_terms]

    # Solve scaled[:, kept] * W ≈ scaled[:, aliased]
    W, _, _, _ = np.linalg.lstsq(scaled[:, kept_idx], scaled[:, al_idx], rcond=None)
    W = W.T  # shape: (n_aliased, n_kept)

    term_of_col: list[_ModelTerm | None] = [
        None if a == 0 else fit_coded_full.terms[int(a) - 1] for a in fit_coded_full.assign
    ]

    partners_out: list[str] = []
    for rem_t in removed_terms:
        rows_in_al = [r_i for r_i, c_idx in enumerate(al_idx) if term_of_col[int(c_idx)] == rem_t]
        if not rows_in_al:
            partners_out.append("")
            continue
        sub_w = W[rows_in_al, :]
        hit_kept = np.any(np.abs(sub_w) > 1e-6, axis=0)
        partner_terms: list[str] = []
        has_intercept = False
        seen_t: set[tuple[tuple[str, ...], bool]] = set()
        for k_pos, is_hit in enumerate(hit_kept):
            if not is_hit:
                continue
            pt = term_of_col[int(kept_idx[k_pos])]
            if pt is None:
                has_intercept = True
            elif pt.canonical_key not in seen_t:
                seen_t.add(pt.canonical_key)
                partner_terms.append(pt.label(display_map, sep=_INTERACTION_ANOVA))
        if has_intercept:
            partner_terms.append("the intercept")
        partners_out.append(", ".join(partner_terms))
    return partners_out


def _extract_aic_r(fit: _LinearFit) -> float:
    """Exact mirror of R's `stats::extractAIC.lm`: `n * log(RSS / n) + 2 * edf`."""
    n = len(fit.y)
    if fit.rss <= 0.0 or fit.df_resid <= 0:
        return float("-inf")
    return float(n * math.log(fit.rss / n) + 2.0 * fit.rank)


def _stepwise_select(
    scope_terms: list[_ModelTerm],
    method: str,
    y: np.ndarray,
    num_coded: dict[str, np.ndarray],
    str_coded: dict[str, list[str | None]],
    specs_coded: dict[str, _FactorSpec],
    display_map: dict[str, str],
) -> tuple[list[_ModelTerm], list[dict[str, Any]], list[str], list[str]]:
    """Hierarchy-respecting AIC stepwise selection matching R's `stats::step()` + squared marginality."""
    full_fit = _fit_terms(scope_terms, y, num_coded, str_coded, specs_coded)
    if method == "backward" and (full_fit.df_resid == 0 or full_fit.rss <= 1e-15 * max(1.0, full_fit.tss)):
        raise ValueError("AIC is -infinity for this model, so 'step' cannot proceed.")

    current_terms: list[_ModelTerm] = list(scope_terms) if method == "backward" else []
    cur_fit = full_fit if method == "backward" else _fit_terms([], y, num_coded, str_coded, specs_coded)
    cur_aic = _extract_aic_r(cur_fit)
    if not math.isfinite(cur_aic):
        raise ValueError("AIC is -infinity for this model, so 'step' cannot proceed.")

    def _term_contains(outer: _ModelTerm, inner: _ModelTerm) -> bool:
        if outer.squared or inner.squared:
            return False
        return set(inner.factors).issubset(set(outer.factors)) and len(outer.factors) > len(inner.factors)

    def _droppable(cur: Sequence[_ModelTerm]) -> list[_ModelTerm]:
        out: list[_ModelTerm] = []
        for t in cur:
            if not any(_term_contains(other, t) for other in cur if other != t):
                out.append(t)
        return out

    def _addable(cur: Sequence[_ModelTerm]) -> list[_ModelTerm]:
        cur_keys = {t.canonical_key for t in cur}
        out: list[_ModelTerm] = []
        for t in scope_terms:
            if t.canonical_key in cur_keys:
                continue
            if not t.squared and len(t.factors) > 1:
                # All proper sub-interactions / main effects present in scope must be in cur
                needed_ok = True
                for sub_len in range(1, len(t.factors)):
                    for sub in itertools.combinations(t.factors, sub_len):
                        sub_t = _ModelTerm(sub, squared=False)
                        if sub_t.canonical_key not in cur_keys:
                            needed_ok = False
                            break
                    if not needed_ok:
                        break
                if not needed_ok:
                    continue
            out.append(t)
        return out

    def _formula_str(t_list: Sequence[_ModelTerm]) -> str:
        return " + ".join(t.label(display_map, sep=":") for t in t_list)

    steps_log: list[dict[str, Any]] = [
        {"stepNr": "1", "AIC": cur_aic, "formula": _formula_str(current_terms)}
    ]

    max_iters = 2 * len(scope_terms) + 10
    for _ in range(max_iters):
        best_aic = cur_aic
        best_terms: list[_ModelTerm] | None = None
        best_fit: _LinearFit | None = None

        if method in ("backward", "both"):
            for t_drop in _droppable(current_terms):
                cand = [t for t in current_terms if t != t_drop]
                c_fit = _fit_terms(cand, y, num_coded, str_coded, specs_coded)
                c_aic = _extract_aic_r(c_fit)
                if math.isfinite(c_aic) and c_aic < best_aic - 1e-10:
                    best_aic = c_aic
                    best_terms = cand
                    best_fit = c_fit

        if method in ("forward", "both"):
            for t_add in _addable(current_terms):
                cand = current_terms + [t_add]
                c_fit = _fit_terms(cand, y, num_coded, str_coded, specs_coded)
                c_aic = _extract_aic_r(c_fit)
                if math.isfinite(c_aic) and c_aic < best_aic - 1e-10:
                    best_aic = c_aic
                    best_terms = cand
                    best_fit = c_fit

        if best_terms is None or best_fit is None:
            break
        current_terms = best_terms
        cur_fit = best_fit
        cur_aic = best_aic
        steps_log.append(
            {"stepNr": str(len(steps_log) + 1), "AIC": cur_aic, "formula": _formula_str(current_terms)}
        )

    # Enforce squared-term marginality (mirror `.enforceSquaredTermMarginality`)
    cur_keys = {t.canonical_key for t in current_terms}
    forced_main: list[str] = []
    for t in list(current_terms):
        if t.squared:
            lin_t = _ModelTerm((t.factors[0],), squared=False)
            if lin_t.canonical_key not in cur_keys:
                current_terms.append(lin_t)
                cur_keys.add(lin_t.canonical_key)
                forced_main.append(display_map.get(t.factors[0], t.factors[0]))

    if forced_main:
        cur_fit = _fit_terms(current_terms, y, num_coded, str_coded, specs_coded)
        cur_aic = _extract_aic_r(cur_fit)
        steps_log.append(
            {"stepNr": str(len(steps_log) + 1), "AIC": cur_aic, "formula": _formula_str(current_terms)}
        )

    # Order retained terms cleanly following scope order
    scope_pos = {t.canonical_key: i for i, t in enumerate(scope_terms)}
    current_terms.sort(key=lambda t: scope_pos.get(t.canonical_key, 9999))

    excluded = [
        t.label(display_map, sep=":") for t in scope_terms if t.canonical_key not in {c.canonical_key for c in current_terms}
    ]
    return current_terms, steps_log, excluded, forced_main


def _compute_vif(fit: _LinearFit) -> np.ndarray:
    """Mirror `.getVIF(regressionFit)` in `doeAnalysis.R`."""
    p = len(fit.coefs)
    vif = np.full(p, np.nan, dtype=np.float64)
    est = [i for i in range(1, p) if not fit.aliased[i]]
    if len(est) < 2:
        return vif
    X_sub = fit.X[:, est]
    # Guard constant columns
    stds = np.std(X_sub, axis=0, ddof=1)
    if np.any(stds <= 0.0):
        return vif
    corr = np.corrcoef(X_sub, rowvar=False)
    try:
        inv_corr = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        return vif
    diag = np.diag(inv_corr)
    for idx_pos, col_i in enumerate(est):
        vif[col_i] = float(diag[idx_pos])
    return vif


def _compute_anova_table(
    fit_coded: _LinearFit,
    ss_type_req: str,
    block_tok: str | None,
    covariate_toks: Sequence[str],
    display_map: dict[str, str],
    raw_run_keys: Sequence[tuple[Any, ...]],
) -> dict[str, Any]:
    """Compute Type I / II / III ANOVA with group joint tests and Lack-of-Fit / Pure Error."""
    saturated = fit_coded.df_resid == 0
    ss_type = "type1" if saturated else ss_type_req
    ss_fallback = (ss_type == "type3") and bool(np.any(fit_coded.aliased))
    if ss_fallback:
        ss_type = "type2"

    X = fit_coded.X
    y = fit_coded.y
    assign = fit_coded.assign
    n = len(y)
    terms = fit_coded.terms
    n_terms = len(terms)

    def _fit_rss_rank(col_mask: np.ndarray) -> tuple[float, int]:
        Xs = X[:, col_mask]
        kept, _ = _left_to_right_qr_rank(Xs, tol=1e-7)
        if not kept:
            return float(np.sum(y * y)), 0
        Q, _ = np.linalg.qr(Xs[:, kept], mode="reduced")
        proj = Q @ (Q.T @ y)
        res = y - proj
        return float(np.sum(res * res)), len(kept)

    def _contains(outer_idx: int, inner_idx: int) -> bool:
        t_out = terms[outer_idx]
        t_in = terms[inner_idx]
        if t_out.squared or t_in.squared:
            return False
        return set(t_in.factors).issubset(set(t_out.factors)) and len(t_out.factors) > len(t_in.factors)

    # Individual term SS and df
    term_ss = np.zeros(n_terms, dtype=np.float64)
    term_df = np.zeros(n_terms, dtype=np.int64)

    if ss_type == "type1":
        prev_rss, prev_rank = _fit_rss_rank(assign == 0)
        for idx in range(n_terms):
            mask = assign <= (idx + 1)
            cur_rss, cur_rank = _fit_rss_rank(mask)
            term_ss[idx] = max(0.0, prev_rss - cur_rss)
            term_df[idx] = max(0, cur_rank - prev_rank)
            prev_rss, prev_rank = cur_rss, cur_rank
    elif ss_type == "type3":
        full_rss, full_rank = fit_coded.rss, fit_coded.rank
        for idx in range(n_terms):
            mask = assign != (idx + 1)
            red_rss, red_rank = _fit_rss_rank(mask)
            term_ss[idx] = max(0.0, red_rss - full_rss)
            term_df[idx] = max(0, full_rank - red_rank)
    else:  # type2
        for idx in range(n_terms):
            relatives = {j + 1 for j in range(n_terms) if j != idx and _contains(j, idx)}
            mask_larger = ~np.isin(assign, list(relatives))
            mask_smaller = ~np.isin(assign, list(relatives | {idx + 1}))
            larger_rss, larger_rank = _fit_rss_rank(mask_larger)
            smaller_rss, smaller_rank = _fit_rss_rank(mask_smaller)
            term_ss[idx] = max(0.0, smaller_rss - larger_rss)
            term_df[idx] = max(0, larger_rank - smaller_rank)

    error_df = fit_coded.df_resid
    error_ss = 0.0 if saturated else fit_coded.rss
    error_ms = 0.0 if saturated else (error_ss / error_df if error_df > 0 else float("nan"))

    def _make_row(label: str, ss_v: float, df_v: int, den_ms: float | None = None, den_df: int | None = None) -> dict[str, Any]:
        ms_v = (ss_v / df_v) if df_v > 0 else None
        d_ms = error_ms if den_ms is None else den_ms
        d_df = error_df if den_df is None else den_df
        if ms_v is not None and d_df > 0 and d_ms is not None and math.isfinite(d_ms) and d_ms > 0:
            f_v = ms_v / d_ms
            p_v = float(stats.f.sf(f_v, df_v, d_df))
        else:
            f_v = None
            p_v = None
        return {
            "terms": label,
            "adjss": safe_float(ss_v),
            "df": int(df_v),
            "adjms": safe_float(ms_v),
            "fval": safe_float(f_v),
            "pval": safe_float(p_v),
        }

    def _group_ss_df(indices: list[int]) -> tuple[float, int]:
        if not indices:
            return 0.0, 0
        if ss_type == "type1":
            return float(np.sum(term_ss[indices])), int(np.sum(term_df[indices]))
        group_ids = {i + 1 for i in indices}
        if ss_type == "type3":
            red_rss, red_rank = _fit_rss_rank(~np.isin(assign, list(group_ids)))
            return max(0.0, red_rss - fit_coded.rss), max(0, fit_coded.rank - red_rank)
        # type2
        relatives = {
            j + 1
            for j in range(n_terms)
            if (j + 1) not in group_ids and any(_contains(j, i) for i in indices)
        }
        larger_rss, larger_rank = _fit_rss_rank(~np.isin(assign, list(relatives)))
        smaller_rss, smaller_rank = _fit_rss_rank(~np.isin(assign, list(relatives | group_ids)))
        return max(0.0, smaller_rss - larger_rss), max(0, larger_rank - smaller_rank)

    # Categorize terms into Block, Covariates, Linear, Squared, Interaction
    cov_set = set(covariate_toks)
    block_idx = [i for i, t in enumerate(terms) if not t.squared and len(t.factors) == 1 and t.factors[0] == block_tok]
    cov_idx = [i for i, t in enumerate(terms) if not t.squared and len(t.factors) == 1 and t.factors[0] in cov_set]
    lin_idx = [
        i
        for i, t in enumerate(terms)
        if not t.squared and len(t.factors) == 1 and t.factors[0] != block_tok and t.factors[0] not in cov_set
    ]
    sq_idx = [i for i, t in enumerate(terms) if t.squared]
    int_idx = [i for i, t in enumerate(terms) if not t.squared and len(t.factors) >= 2]

    rows: list[dict[str, Any]] = []
    # Model row
    model_ss = max(0.0, fit_coded.tss - error_ss)
    model_df = max(0, fit_coded.rank - 1)
    rows.append(_make_row("Model", model_ss, model_df))

    if block_idx:
        bi = block_idx[0]
        rows.append(_make_row(f"{_NBSP} Block", float(term_ss[bi]), int(term_df[bi])))

    if cov_idx:
        g_ss, g_df = _group_ss_df(cov_idx)
        rows.append(_make_row(f"{_NBSP} Covariates", g_ss, g_df))
        for i in cov_idx:
            lbl = terms[i].label(display_map, sep=_INTERACTION_ANOVA)
            rows.append(_make_row(f"{_NBSP} {_NBSP} {lbl}", float(term_ss[i]), int(term_df[i])))

    if lin_idx:
        g_ss, g_df = _group_ss_df(lin_idx)
        rows.append(_make_row(f"{_NBSP} Linear terms", g_ss, g_df))
        for i in lin_idx:
            lbl = terms[i].label(display_map, sep=_INTERACTION_ANOVA)
            rows.append(_make_row(f"{_NBSP} {_NBSP} {lbl}", float(term_ss[i]), int(term_df[i])))

    if sq_idx:
        g_ss, g_df = _group_ss_df(sq_idx)
        rows.append(_make_row(f"{_NBSP} Squared terms", g_ss, g_df))
        for i in sq_idx:
            lbl = terms[i].label(display_map, sep=_INTERACTION_ANOVA)
            rows.append(_make_row(f"{_NBSP} {_NBSP} {lbl}", float(term_ss[i]), int(term_df[i])))

    if int_idx:
        g_ss, g_df = _group_ss_df(int_idx)
        rows.append(_make_row(f"{_NBSP} Interaction terms", g_ss, g_df))
        for i in int_idx:
            lbl = terms[i].label(display_map, sep=_INTERACTION_ANOVA)
            rows.append(_make_row(f"{_NBSP} {_NBSP} {lbl}", float(term_ss[i]), int(term_df[i])))

    # Error row
    rows.append(
        {
            "terms": "Error",
            "adjss": safe_float(error_ss),
            "df": int(error_df),
            "adjms": safe_float(error_ms if not saturated else 0.0),
            "fval": None,
            "pval": None,
        }
    )

    # Lack-of-Fit & Pure Error decomposition
    has_pure_error = False
    if not saturated and raw_run_keys:
        groups_y: dict[tuple[Any, ...], list[float]] = {}
        for rk, yv in zip(raw_run_keys, y):
            groups_y.setdefault(rk, []).append(float(yv))
        pure_df = n - len(groups_y)
        lof_df = error_df - pure_df
        if pure_df > 0 and lof_df > 0:
            has_pure_error = True
            pure_ss = sum(sum((v - (sum(vals) / len(vals))) ** 2 for v in vals) for vals in groups_y.values())
            lof_ss = max(0.0, error_ss - pure_ss)
            pure_ms = pure_ss / pure_df
            rows.append(_make_row(f"{_NBSP} Lack of fit", lof_ss, lof_df, den_ms=pure_ms, den_df=pure_df))
            rows.append(
                {
                    "terms": f"{_NBSP} Pure error",
                    "adjss": safe_float(pure_ss),
                    "df": int(pure_df),
                    "adjms": safe_float(pure_ms),
                    "fval": None,
                    "pval": None,
                }
            )

    # Total row
    rows.append(
        {
            "terms": "Total",
            "adjss": safe_float(fit_coded.tss),
            "df": int(max(0, n - 1)),
            "adjms": None,
            "fval": None,
            "pval": None,
        }
    )

    return {
        "rows": rows,
        "ss_type": ss_type,
        "ss_fallback": ss_fallback,
        "saturated": saturated,
        "has_pure_error": has_pure_error,
    }


def _assign_factor_aliases(
    design_tokens: Sequence[str],
    other_tokens: Sequence[str],
    display_map: dict[str, str],
) -> dict[str, str]:
    """Mirror `.doeFactorAliases` in `doeAnalysis.R`."""
    decoded = [display_map.get(t, t) for t in design_tokens]
    other_decoded = {display_map.get(t, t) for t in other_tokens if t}
    used_letters = set(decoded) | other_decoded
    free_letters = [ch for ch in _UPPER_LETTERS if ch not in used_letters]
    aliases: dict[str, str] = {}
    free_idx = 0
    for tok, dec in zip(design_tokens, decoded):
        if len(dec) == 1 and dec in _UPPER_LETTERS:
            aliases[tok] = dec
        elif free_idx < len(free_letters):
            aliases[tok] = free_letters[free_idx]
            free_idx += 1
        else:
            aliases[tok] = dec
    return aliases


def _alias_legend(aliases: dict[str, str], display_map: dict[str, str]) -> str | None:
    pairs = [
        f"{al} = {display_map.get(tok, tok)}"
        for tok, al in aliases.items()
        if al != display_map.get(tok, tok)
    ]
    if not pairs:
        return None
    return f"Aliases: {', '.join(pairs)}."


def _alias_col_name(
    col_name: str,
    col_tokens: tuple[str, ...],
    col_level_meta: tuple[tuple[str, int], ...],
    aliases: dict[str, str],
    block_tok: str | None,
    covariate_toks: Sequence[str],
    display_map: dict[str, str],
    is_squared: bool,
) -> str:
    if col_name == "(Intercept)":
        return "(Intercept)"
    if block_tok and col_tokens == (block_tok,):
        lvl_idx = col_level_meta[0][1] + 1 if col_level_meta else 1
        return f"BLK{lvl_idx}"
    if len(col_tokens) == 1 and col_tokens[0] in covariate_toks:
        cov_idx = list(covariate_toks).index(col_tokens[0]) + 1
        return f"COV{cov_idx}"
    lvl_lookup = dict(col_level_meta)
    parts: list[str] = []
    for tok in col_tokens:
        al = aliases.get(tok, display_map.get(tok, tok))
        if is_squared:
            parts.append(f"{al}^2")
        elif tok in lvl_lookup:
            parts.append(f"{al}{lvl_lookup[tok] + 1}")
        else:
            parts.append(al)
    return "".join(parts)


def _compute_effects(
    fit: _LinearFit,
    exclude_tokens: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror `.doeCoefficientEffects` & `.doeEffectStandardErrors`."""
    p = len(fit.coefs)
    effects = np.full(p, np.nan, dtype=np.float64)
    eff_se = np.full(p, np.nan, dtype=np.float64)
    for j in range(1, p):
        if fit.aliased[j]:
            continue
        term = fit.terms[int(fit.assign[j]) - 1]
        if term.squared:
            continue
        if any(tok in exclude_tokens for tok in term.factors):
            continue
        # Exclude discrete factors with > 2 levels
        has_multi = any(
            fit.factor_specs[tok].kind == "discrete" and len(fit.factor_specs[tok].levels) > 2
            for tok in term.factors
            if tok in fit.factor_specs
        )
        if has_multi:
            continue
        effects[j] = 2.0 * fit.coefs[j]
        if fit.df_resid > 0 and math.isfinite(fit.se[j]):
            eff_se[j] = 2.0 * fit.se[j]
    return effects, eff_se


def _lenth_screening(fit_coded: _LinearFit, effects: np.ndarray, effect_indices: list[int]) -> dict[str, Any] | str:
    """Exact mirror of `.doeLenthEffects` & `.doeLenthMarginOfError` in `doeAnalysis.R`."""
    vals = np.array([effects[i] for i in effect_indices], dtype=np.float64)
    if vals.size == 0 or np.any(~np.isfinite(vals)):
        return (
            "The model is saturated (no error degrees of freedom). Lenth's method for assessing its effects "
            "applies to two-level factorial terms only, but the model has squared terms or terms of discrete "
            "factors with more than two levels."
        )
    # Check orthogonal 2-level effects with equal precision
    kept_map = {orig_i: k_i for k_i, orig_i in enumerate(np.where(~fit_coded.aliased)[0])}
    k_cols = [kept_map[i] for i in effect_indices if i in kept_map]
    X_eff = fit_coded.X[:, effect_indices]
    cov_sub = fit_coded.cov_unscaled[np.ix_(k_cols, k_cols)]
    variances = np.diag(cov_sub)
    if variances.size == 0 or float(np.max(variances)) <= 0.0:
        return "Lenth's method requires orthogonal two-level effects with equal precision."
    sd_inv = 1.0 / np.sqrt(variances)
    corr_sub = cov_sub * np.outer(sd_inv, sd_inv)
    if (
        np.any(np.abs(np.abs(X_eff) - 1.0) > 1e-7)
        or np.any(np.abs(variances - float(np.mean(variances))) > 1e-7 * float(np.max(variances)))
        or np.any(np.abs(corr_sub - np.eye(len(k_cols))) > 1e-7)
    ):
        return "Lenth's method requires orthogonal two-level effects with equal precision."

    zero_tol = 100.0 * len(fit_coded.y) * np.finfo(np.float64).eps * float(np.max(np.abs(fit_coded.y)))
    abs_eff = np.abs(vals)
    s0 = 1.5 * float(np.median(abs_eff))
    trimmed = abs_eff[abs_eff < 2.5 * s0]
    if trimmed.size == 0:
        return (
            "The model is saturated (no error degrees of freedom) and Lenth's pseudo standard error "
            "of its effects is zero, so the effects cannot be assessed."
        )
    pse = 1.5 * float(np.median(trimmed))
    if not math.isfinite(pse) or pse <= zero_tol:
        return (
            "The model is saturated (no error degrees of freedom) and Lenth's pseudo standard error "
            "of its effects is zero, so the effects cannot be assessed."
        )
    df = len(abs_eff) / 3.0
    me = float(stats.t.ppf(0.975, df=df) * pse)
    return {"pse": pse, "df": df, "me": me}


def _prediction_row_for_settings(
    fit: _LinearFit,
    settings: dict[str, Any],
    cont_means: dict[str, float],
    block_tok: str | None,
    covariate_toks: Sequence[str],
    all_discrete_toks: Sequence[str],
) -> tuple[np.ndarray, bool]:
    """Compute 1 x p model matrix row averaged over blocks (and any unmentioned discrete factors),
    holding covariates and unmentioned continuous predictors at their sample means.

    Returns `(x0_full, estimable)`.
    """
    # Check unseen discrete level
    for tok, val in settings.items():
        spec = fit.factor_specs.get(tok)
        if spec is not None and spec.kind in ("discrete", "block") and not spec.is_numeric_coded:
            if str(val) not in spec.levels:
                return np.full((1, fit.X.shape[1]), np.nan, dtype=np.float64), False

    # Identify discrete/block factors in the model that need averaging over their levels
    model_toks = {f for t in fit.terms for f in t.factors}
    avg_discrete: list[tuple[str, list[str]]] = []
    for tok in list(all_discrete_toks) + ([block_tok] if block_tok else []):
        if not tok or tok not in model_toks:
            continue
        if tok in settings:
            continue
        spec = fit.factor_specs.get(tok)
        if spec is not None and spec.levels:
            avg_discrete.append((tok, spec.levels))

    # Build combinations to average over (usually small: blocks and unplotted discrete factors)
    if avg_discrete:
        combos = list(itertools.product(*[lvls for _, lvls in avg_discrete]))
    else:
        combos = [()]
    n_rows = len(combos)

    num_d: dict[str, np.ndarray] = {}
    str_d: dict[str, list[str | None]] = {}
    for tok, spec in fit.factor_specs.items():
        if tok not in model_toks:
            continue
        if spec.kind in ("continuous", "covariate"):
            val = float(settings[tok]) if tok in settings else float(cont_means.get(tok, 0.0))
            num_d[tok] = np.full(n_rows, val, dtype=np.float64)
        else:
            if tok in settings:
                str_d[tok] = [str(settings[tok])] * n_rows
            else:
                pos = [i for i, (dt, _) in enumerate(avg_discrete) if dt == tok][0]
                str_d[tok] = [str(c[pos]) for c in combos]

    X_eval, _, _, _, _ = _build_design_matrix(fit.terms, num_d, str_d, fit.factor_specs, n_rows)
    x0 = np.mean(X_eval, axis=0, keepdims=True)
    est = bool(_is_estimable_rows(x0, fit.null_basis, fit.col_scales)[0])
    return x0, est


def _predict_with_intervals(
    fit: _LinearFit,
    settings: dict[str, Any],
    cont_means: dict[str, float],
    block_tok: str | None,
    covariate_toks: Sequence[str],
    all_discrete_toks: Sequence[str],
    ci_level: float = 0.95,
) -> dict[str, Any]:
    x0, est = _prediction_row_for_settings(
        fit, settings, cont_means, block_tok, covariate_toks, all_discrete_toks
    )
    if not est:
        return {
            "fit": None,
            "se": None,
            "ciLower": None,
            "ciUpper": None,
            "piLower": None,
            "piUpper": None,
            "estimable": False,
        }
    kept = ~fit.aliased
    x0_k = x0[0, kept]
    fit_val = float(x0_k @ fit.coefs[kept])
    if fit.df_resid == 0:
        return {
            "fit": fit_val,
            "se": None,
            "ciLower": None,
            "ciUpper": None,
            "piLower": None,
            "piUpper": None,
            "estimable": True,
        }
    se_fit = math.sqrt(max(0.0, float(x0_k @ fit.vcov @ x0_k)))
    se_pred = math.sqrt(se_fit * se_fit + fit.sigma * fit.sigma)
    t_crit = float(stats.t.ppf((1.0 + ci_level) / 2.0, df=fit.df_resid))
    return {
        "fit": fit_val,
        "se": se_fit,
        "ciLower": fit_val - t_crit * se_fit,
        "ciUpper": fit_val + t_crit * se_fit,
        "piLower": fit_val - t_crit * se_pred,
        "piUpper": fit_val + t_crit * se_pred,
        "estimable": True,
    }


def _derringer_suich_desirability(
    outcomes: dict[str, float],
    ro_settings: list[dict[str, Any]],
) -> float:
    """Exact Derringer & Suich (1980) composite desirability (weighted geometric mean)."""
    indiv: list[float] = []
    imps: list[float] = []
    for cfg in ro_settings:
        var = cfg["variable"]
        if var not in outcomes:
            continue
        val = outcomes[var]
        if not math.isfinite(val):
            return float("nan")
        goal = cfg["goal"]
        lb = cfg["lb"]
        target = cfg["target"]
        ub = cfg["ub"]
        w = float(cfg["weight"])
        imp = float(cfg["importance"])

        if goal == "maximize":
            if val < lb:
                d = 0.0
            elif val >= target:
                d = 1.0
            else:
                d = ((val - lb) / (target - lb)) ** w
        elif goal == "minimize":
            if val > ub:
                d = 0.0
            elif val <= target:
                d = 1.0
            else:
                d = ((ub - val) / (ub - target)) ** w
        else:  # target
            if val < lb or val > ub:
                d = 0.0
            elif val == target:
                d = 1.0
            elif val < target:
                d = ((val - lb) / (target - lb)) ** w
            else:
                d = ((ub - val) / (ub - target)) ** w
        indiv.append(float(np.clip(d, 0.0, 1.0)) if len(outcomes) > 1 else float(d))
        imps.append(imp)

    if not indiv:
        return 0.0
    if any(d <= 0.0 for d in indiv):
        return 0.0
    total_imp = sum(imps)
    log_comp = sum((imp / total_imp) * math.log(max(d, 1e-300)) for d, imp in zip(indiv, imps))
    return float(math.exp(log_comp))


# ---------------------------------------------------------------------------
# Theme-free Vega-Lite v6 / Altair Plot Builders for `doeAnalysis`
# ---------------------------------------------------------------------------


def _build_pareto_effects_chart(
    labels: list[str],
    values: list[float],
    crit: float,
    crit_label: str,
    value_label: str,
    width: int = 540,
    height: int = 360,
) -> alt.LayerChart:
    abs_vals = [abs(v) for v in values]
    order = sorted(range(len(labels)), key=lambda i: abs_vals[i])
    sorted_labels = [labels[i] for i in order]
    sorted_vals = [abs_vals[i] for i in order]
    max_x = max(max(sorted_vals, default=1.0), crit) * 1.12
    x_domain = [0.0, max_x if max_x > 0 else 1.0]

    df_bar = pl.DataFrame({"term": sorted_labels, "effect": sorted_vals})
    y_sort = list(reversed(sorted_labels))

    bars = (
        alt.Chart(df_bar)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("effect:Q", title=value_label, scale=alt.Scale(domain=x_domain)),
            y=alt.Y("term:N", title="Term", sort=y_sort),
            tooltip=[
                alt.Tooltip("term:N", title="Term"),
                alt.Tooltip("effect:Q", title=value_label, format=".4g"),
            ],
        )
    )
    rule_df = pl.DataFrame({"crit": [float(crit)], "label": [crit_label]})
    rule = (
        alt.Chart(rule_df)
        .mark_rule(color="#d62728", strokeDash=[5, 4], strokeWidth=1.8, clip=True)
        .encode(x=alt.X("crit:Q", title=value_label, scale=alt.Scale(domain=x_domain)))
    )
    lbl = (
        alt.Chart(rule_df)
        .mark_text(align="left", dx=4, dy=-6, color="#d62728", fontWeight="bold", clip=True)
        .encode(
            x=alt.X("crit:Q", title=value_label, scale=alt.Scale(domain=x_domain)),
            y=alt.value(14),
            text="label:N",
        )
    )
    return alt.layer(bars, rule, lbl).properties(width=width, height=max(height, 26 * len(labels) + 80))


def _build_normal_effects_chart(
    labels: list[str],
    values: list[float],
    significant: list[bool],
    ref_sd: float,
    value_label: str,
    width: int = 540,
    height: int = 420,
) -> alt.LayerChart:
    n = len(values)
    arr = np.asarray(values, dtype=np.float64)
    ranks = stats.rankdata(arr, method="average")
    pcts = (ranks - 0.3) / (n + 0.4)
    z_vals = stats.norm.ppf(np.clip(pcts, 1e-4, 1.0 - 1e-4))

    y_pct_ticks = [0.1, 1, 5, 10, 20, 30, 50, 70, 80, 90, 95, 99, 99.9]
    y_z_ticks = [float(stats.norm.ppf(p / 100.0)) for p in y_pct_ticks]
    z_lim = float(stats.norm.ppf(0.9999))
    y_domain = [-z_lim, z_lim]

    x_min = min(float(np.min(arr)), -3.0 * ref_sd)
    x_max = max(float(np.max(arr)), 3.0 * ref_sd)
    pad = (x_max - x_min) * 0.12 if x_max > x_min else 1.0
    x_domain = [x_min - pad, x_max + pad]

    # Reference line: z = x / ref_sd clipped to x_domain & y_domain
    line_x0 = max(x_domain[0], -ref_sd * z_lim)
    line_x1 = min(x_domain[1], ref_sd * z_lim)
    line_df = pl.DataFrame(
        {"x": [line_x0, line_x1], "z": [line_x0 / ref_sd, line_x1 / ref_sd]}
    )

    pts_df = pl.DataFrame(
        {
            "x": arr.tolist(),
            "z": z_vals.tolist(),
            "pct": (pcts * 100.0).tolist(),
            "label": labels,
            "status": ["Significant" if s else "Not Significant" for s in significant],
        }
    )

    # Map z tick back to percentage string in Vega-Lite labelExpr
    label_expr = "format(round(1000 * (0.5 * (1 + erf(datum.value / sqrt(2))))) / 10, '.1~f')"
    # Note: Vega expression doesn't have erf built-in; use lookup expression over exact tick values!
    tick_expr_parts = [f"abs(datum.value - {zv:.6f}) < 0.01 ? '{pt:g}'" for pt, zv in zip(y_pct_ticks, y_z_ticks)]
    label_expr = " : ".join(tick_expr_parts) + " : ''"

    y_axis = alt.Axis(values=y_z_ticks, labelExpr=label_expr)

    line_layer = (
        alt.Chart(line_df)
        .mark_line(strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=value_label, scale=alt.Scale(domain=x_domain)),
            y=alt.Y("z:Q", title="Percent", scale=alt.Scale(domain=y_domain), axis=y_axis),
        )
    )
    pts_layer = (
        alt.Chart(pts_df)
        .mark_point(filled=True, size=80, clip=True)
        .encode(
            x=alt.X("x:Q", title=value_label, scale=alt.Scale(domain=x_domain)),
            y=alt.Y("z:Q", title="Percent", scale=alt.Scale(domain=y_domain), axis=y_axis),
            color=alt.Color(
                "status:N",
                title="",
                scale=alt.Scale(domain=["Significant", "Not Significant"], range=["#b2182b", "#7f7f7f"]),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Term"),
                alt.Tooltip("x:Q", title=value_label, format=".4g"),
                alt.Tooltip("pct:Q", title="Percent", format=".1f"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )
    text_layer = (
        alt.Chart(pts_df)
        .mark_text(dy=-10, fontSize=11, clip=True)
        .encode(
            x=alt.X("x:Q", title=value_label, scale=alt.Scale(domain=x_domain)),
            y=alt.Y("z:Q", title="Percent", scale=alt.Scale(domain=y_domain), axis=y_axis),
            text="label:N",
        )
    )
    return alt.layer(line_layer, pts_layer, text_layer).properties(width=width, height=height)


def _build_residual_qq_chart(residuals: np.ndarray, width: int = 380, height: int = 300) -> alt.LayerChart:
    res = np.asarray(residuals, dtype=np.float64)
    res = res[np.isfinite(res)]
    n = len(res)
    if n < 2:
        return alt.layer(
            alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0]})).mark_point(opacity=0, clip=True).encode(
                x=alt.X("x:Q", title="Theoretical quantiles"),
                y=alt.Y("y:Q", title="Observed quantiles"),
            )
        ).properties(width=width, height=height)
    sorted_r = np.sort(res)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theo = stats.norm.ppf(probs)
    # R qqline through Q1 and Q3
    q_obs = np.percentile(sorted_r, [25.0, 75.0])
    q_theo = stats.norm.ppf([0.25, 0.75])
    slope = (q_obs[1] - q_obs[0]) / (q_theo[1] - q_theo[0]) if q_theo[1] != q_theo[0] else 0.0
    intercept = q_obs[0] - slope * q_theo[0]
    x_line = [float(theo[0]), float(theo[-1])]
    y_line = [float(intercept + slope * x) for x in x_line]

    df_pts = pl.DataFrame({"theo": theo.tolist(), "obs": sorted_r.tolist()})
    df_ln = pl.DataFrame({"theo": x_line, "obs": y_line})
    line = (
        alt.Chart(df_ln)
        .mark_line(strokeDash=[4, 3], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("theo:Q", title="Theoretical quantiles"),
            y=alt.Y("obs:Q", title="Observed quantiles"),
        )
    )
    pts = (
        alt.Chart(df_pts)
        .mark_point(filled=True, size=55, clip=True)
        .encode(
            x=alt.X("theo:Q", title="Theoretical quantiles"),
            y=alt.Y("obs:Q", title="Observed quantiles"),
            tooltip=[
                alt.Tooltip("theo:Q", title="Theoretical", format=".3f"),
                alt.Tooltip("obs:Q", title="Residual", format=".4g"),
            ],
        )
    )
    return alt.layer(line, pts).properties(width=width, height=height)


def _build_residual_hist_chart(
    residuals: np.ndarray,
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
    width: int = 380,
    height: int = 300,
) -> alt.Chart:
    res = np.asarray(residuals, dtype=np.float64)
    res = res[np.isfinite(res)]
    if res.size < 2 or float(np.ptp(res)) == 0.0:
        c0 = float(res[0]) if res.size > 0 else 0.0
        df_b = pl.DataFrame({"bin_start": [c0 - 0.5], "bin_end": [c0 + 0.5], "count": [int(res.size)]})
    else:
        edges, _ = jg.histogram_bin_edges(
            res,
            bin_width_type=bin_width_type,
            manual_bins=max(3, int(round(manual_bins))),
            use_pretty=(bin_width_type != "manual"),
        )
        counts, _ = np.histogram(res, bins=edges)
        df_b = pl.DataFrame(
            {
                "bin_start": edges[:-1].tolist(),
                "bin_end": edges[1:].tolist(),
                "count": counts.tolist(),
            }
        )
    return (
        alt.Chart(df_b)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title="Residuals"),
            x2=alt.X2("bin_end:Q"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="From", format=".4g"),
                alt.Tooltip("bin_end:Q", title="To", format=".4g"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(width=width, height=height)
    )


def _build_residual_vs_fitted_chart(
    fitted: np.ndarray, residuals: np.ndarray, width: int = 380, height: int = 300
) -> alt.LayerChart:
    df = pl.DataFrame({"fitted": fitted.tolist(), "resid": residuals.tolist()})
    rule = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, clip=True)
        .encode(y=alt.Y("y:Q", title="Residuals"))
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=55, clip=True)
        .encode(
            x=alt.X("fitted:Q", title="Fitted values"),
            y=alt.Y("resid:Q", title="Residuals"),
            tooltip=[
                alt.Tooltip("fitted:Q", title="Fitted", format=".4g"),
                alt.Tooltip("resid:Q", title="Residual", format=".4g"),
            ],
        )
    )
    return alt.layer(rule, pts).properties(width=width, height=height)


def _build_residual_vs_order_chart(
    run_order: Sequence[int], residuals: np.ndarray, width: int = 380, height: int = 300
) -> alt.LayerChart:
    df = pl.DataFrame({"order": [int(o) for o in run_order], "resid": residuals.tolist()})
    rule = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, clip=True)
        .encode(y=alt.Y("y:Q", title="Residuals"))
    )
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=1.4, clip=True)
        .encode(
            x=alt.X("order:Q", title="Run order"),
            y=alt.Y("resid:Q", title="Residuals"),
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=55, clip=True)
        .encode(
            x=alt.X("order:Q", title="Run order"),
            y=alt.Y("resid:Q", title="Residuals"),
            tooltip=[
                alt.Tooltip("order:Q", title="Run order"),
                alt.Tooltip("resid:Q", title="Residual", format=".4g"),
            ],
        )
    )
    return alt.layer(rule, line, pts).properties(width=width, height=height)


def _build_contour_chart(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_mat: np.ndarray,
    x_label: str,
    y_label: str,
    z_label: str,
    n_divisions: int,
    subtitle: str = "",
    width: int = 460,
    height: int = 380,
) -> alt.Chart:
    """Theme-free Vega-Lite v6 filled contour grid (`mark_rect`) partitioned into N response bands."""
    nx, ny = len(x_grid), len(y_grid)
    dx = (x_grid[1] - x_grid[0]) if nx > 1 else 1.0
    dy = (y_grid[1] - y_grid[0]) if ny > 1 else 1.0

    z_min = float(np.nanmin(z_mat))
    z_max = float(np.nanmax(z_mat))
    if not math.isfinite(z_min) or not math.isfinite(z_max):
        z_min, z_max = 0.0, 1.0
    if z_max <= z_min:
        breaks = np.linspace(z_min - 0.5, z_max + 0.5, n_divisions + 1)
    else:
        breaks = np.linspace(z_min, z_max, n_divisions + 1)

    band_labels = [f"{breaks[b]:.3g} {_MINUS} {breaks[b + 1]:.3g}" for b in range(n_divisions)]

    xs: list[float] = []
    x2s: list[float] = []
    ys: list[float] = []
    y2s: list[float] = []
    zs: list[float] = []
    bands: list[str] = []
    for i in range(nx):
        for j in range(ny):
            zv = float(z_mat[i, j])
            if not math.isfinite(zv):
                continue
            b_idx = int(np.searchsorted(breaks[1:-1], zv, side="right"))
            b_idx = max(0, min(n_divisions - 1, b_idx))
            xs.append(float(x_grid[i] - 0.5 * dx))
            x2s.append(float(x_grid[i] + 0.5 * dx))
            ys.append(float(y_grid[j] - 0.5 * dy))
            y2s.append(float(y_grid[j] + 0.5 * dy))
            zs.append(zv)
            bands.append(band_labels[b_idx])

    df = pl.DataFrame({"x": xs, "x2": x2s, "y": ys, "y2": y2s, "z": zs, "band": bands})
    chart = (
        alt.Chart(df)
        .mark_rect(clip=True)
        .encode(
            x=alt.X("x:Q", title=x_label, scale=alt.Scale(domain=[float(x_grid[0] - 0.5 * dx), float(x_grid[-1] + 0.5 * dx)])),
            x2=alt.X2("x2:Q"),
            y=alt.Y("y:Q", title=y_label, scale=alt.Scale(domain=[float(y_grid[0] - 0.5 * dy), float(y_grid[-1] + 0.5 * dy)])),
            y2=alt.Y2("y2:Q"),
            color=alt.Color(
                "band:N",
                title=z_label,
                sort=list(reversed(band_labels)),
                scale=alt.Scale(scheme="viridis", reverse=True),
            ),
            tooltip=[
                alt.Tooltip("x:Q", title=x_label, format=".4g"),
                alt.Tooltip("y:Q", title=y_label, format=".4g"),
                alt.Tooltip("z:Q", title=z_label, format=".4g"),
            ],
        )
        .properties(width=width, height=height)
    )
    if subtitle:
        chart = chart.properties(title=alt.TitleParams(text=f"{z_label} vs {x_label} & {y_label}", subtitle=subtitle))
    return chart


def _build_surface_3d_chart(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_mat: np.ndarray,
    x_label: str,
    y_label: str,
    z_label: str,
    n_divisions: int,
    theta_deg: float = 330.0,
    phi_deg: float = 20.0,
    subtitle: str = "",
    width: int = 480,
    height: int = 400,
) -> alt.LayerChart:
    """Clean 3D orthographic/perspective projected wireframe + colored response surface in Vega-Lite v6."""
    # Subsample smoothly to 17x17 for crisp wireframe & fast Vega rendering
    nx, ny = len(x_grid), len(y_grid)
    ix = np.linspace(0, nx - 1, min(17, nx)).round().astype(int)
    iy = np.linspace(0, ny - 1, min(17, ny)).round().astype(int)
    xg = x_grid[ix]
    yg = y_grid[iy]
    zg = z_mat[np.ix_(ix, iy)]

    x_lo, x_hi = float(xg[0]), float(xg[-1])
    y_lo, y_hi = float(yg[0]), float(yg[-1])
    z_lo, z_hi = float(np.nanmin(zg)), float(np.nanmax(zg))
    if z_hi <= z_lo:
        z_lo, z_hi = z_lo - 0.5, z_hi + 0.5

    # Normalize coordinates to [-1, 1]^3
    xn = 2.0 * (xg - x_lo) / (x_hi - x_lo) - 1.0 if x_hi > x_lo else np.zeros_like(xg)
    yn = 2.0 * (yg - y_lo) / (y_hi - y_lo) - 1.0 if y_hi > y_lo else np.zeros_like(yg)
    zn = 2.0 * (zg - z_lo) / (z_hi - z_lo) - 1.0

    th = math.radians(float(theta_deg))
    ph = math.radians(float(phi_deg))
    ct, st = math.cos(th), math.sin(th)
    cp, sp = math.cos(ph), math.sin(ph)

    def _project(x_v: np.ndarray | float, y_v: np.ndarray | float, z_v: np.ndarray | float) -> tuple[Any, Any, Any]:
        # Rotate azimuth around Z, then tilt elevation phi around X
        xr = x_v * ct - y_v * st
        yr = x_v * st + y_v * ct
        u = xr
        v = yr * sp + z_v * cp
        depth = -yr * cp + z_v * sp
        # Mild perspective scaling
        persp = 4.5 / (4.5 - depth * 0.45)
        return u * persp, v * persp, depth

    XX, YY = np.meshgrid(xn, yn, indexing="ij")
    UU, VV, _ = _project(XX, YY, zn)

    breaks = np.linspace(z_lo, z_hi, n_divisions + 1)
    band_labels = [f"{breaks[b]:.3g} {_MINUS} {breaks[b + 1]:.3g}" for b in range(n_divisions)]

    # Build wireframe segments (along x and along y) and surface nodes
    seg_rows: list[dict[str, Any]] = []
    node_rows: list[dict[str, Any]] = []
    nx2, ny2 = len(xg), len(yg)
    for i in range(nx2):
        for j in range(ny2):
            zv = float(zg[i, j])
            b_idx = max(0, min(n_divisions - 1, int(np.searchsorted(breaks[1:-1], zv, side="right"))))
            node_rows.append(
                {
                    "u": float(UU[i, j]),
                    "v": float(VV[i, j]),
                    "x": float(xg[i]),
                    "y": float(yg[j]),
                    "z": zv,
                    "band": band_labels[b_idx],
                }
            )
            if i + 1 < nx2:
                zm = 0.5 * (zv + float(zg[i + 1, j]))
                bm = max(0, min(n_divisions - 1, int(np.searchsorted(breaks[1:-1], zm, side="right"))))
                seg_rows.append(
                    {
                        "u": float(UU[i, j]),
                        "v": float(VV[i, j]),
                        "u2": float(UU[i + 1, j]),
                        "v2": float(VV[i + 1, j]),
                        "band": band_labels[bm],
                    }
                )
            if j + 1 < ny2:
                zm = 0.5 * (zv + float(zg[i, j + 1]))
                bm = max(0, min(n_divisions - 1, int(np.searchsorted(breaks[1:-1], zm, side="right"))))
                seg_rows.append(
                    {
                        "u": float(UU[i, j]),
                        "v": float(VV[i, j]),
                        "u2": float(UU[i, j + 1]),
                        "v2": float(VV[i, j + 1]),
                        "band": band_labels[bm],
                    }
                )

    # 3D bounding box reference axes (origin at (-1, -1, -1))
    corners = {
        "o": (-1.0, -1.0, -1.0),
        "x": (1.0, -1.0, -1.0),
        "y": (-1.0, 1.0, -1.0),
        "z": (-1.0, -1.0, 1.0),
    }
    p_c = {k_c: _project(*pt) for k_c, pt in corners.items()}
    axis_segs = [
        {"u": p_c["o"][0], "v": p_c["o"][1], "u2": p_c["x"][0], "v2": p_c["x"][1]},
        {"u": p_c["o"][0], "v": p_c["o"][1], "u2": p_c["y"][0], "v2": p_c["y"][1]},
        {"u": p_c["o"][0], "v": p_c["o"][1], "u2": p_c["z"][0], "v2": p_c["z"][1]},
    ]
    axis_lbls = [
        {"u": p_c["x"][0] * 1.12, "v": p_c["x"][1] * 1.12, "text": f"{x_label} ({x_hi:.3g})"},
        {"u": p_c["y"][0] * 1.12, "v": p_c["y"][1] * 1.12, "text": f"{y_label} ({y_hi:.3g})"},
        {"u": p_c["z"][0] * 1.10, "v": p_c["z"][1] * 1.10, "text": f"{z_label} ({z_hi:.3g})"},
    ]

    all_u = [r["u"] for r in node_rows] + [r["u"] for r in axis_lbls] + [p_c["o"][0]]
    all_v = [r["v"] for r in node_rows] + [r["v"] for r in axis_lbls] + [p_c["o"][1]]
    u_dom = [min(all_u) - 0.35, max(all_u) + 0.35]
    v_dom = [min(all_v) - 0.35, max(all_v) + 0.35]

    x_enc = alt.X("u:Q", axis=None, scale=alt.Scale(domain=u_dom))
    y_enc = alt.Y("v:Q", axis=None, scale=alt.Scale(domain=v_dom))
    color_scale = alt.Scale(scheme="viridis", reverse=True)

    axes_layer = (
        alt.Chart(pl.DataFrame(axis_segs))
        .mark_rule(strokeWidth=1.5, strokeDash=[3, 3], clip=True)
        .encode(x=x_enc, x2="u2:Q", y=y_enc, y2="v2:Q")
    )
    wire_layer = (
        alt.Chart(pl.DataFrame(seg_rows))
        .mark_rule(strokeWidth=1.5, clip=True)
        .encode(
            x=x_enc,
            x2="u2:Q",
            y=y_enc,
            y2="v2:Q",
            color=alt.Color("band:N", title=z_label, sort=list(reversed(band_labels)), scale=color_scale),
        )
    )
    pts_layer = (
        alt.Chart(pl.DataFrame(node_rows))
        .mark_point(filled=True, size=32, opacity=0.85, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            color=alt.Color("band:N", title=z_label, sort=list(reversed(band_labels)), scale=color_scale),
            tooltip=[
                alt.Tooltip("x:Q", title=x_label, format=".4g"),
                alt.Tooltip("y:Q", title=y_label, format=".4g"),
                alt.Tooltip("z:Q", title=z_label, format=".4g"),
            ],
        )
    )
    lbl_layer = (
        alt.Chart(pl.DataFrame(axis_lbls))
        .mark_text(fontSize=11, fontWeight="bold", clip=True)
        .encode(x=x_enc, y=y_enc, text="text:N")
    )

    chart = alt.layer(axes_layer, wire_layer, pts_layer, lbl_layer).properties(width=width, height=height)
    if subtitle:
        chart = chart.properties(title=alt.TitleParams(text=f"{z_label} vs {x_label} & {y_label}", subtitle=subtitle))
    return chart


def _build_factorial_effect_chart(
    rows: list[dict[str, Any]],
    x_label: str,
    y_label: str,
    continuous_x: bool,
    group_label: str | None,
    group_order: list[str] | None,
    x_order: list[str] | None,
    has_ci: bool,
    width: int = 440,
    height: int = 320,
) -> alt.LayerChart:
    """Theme-free Vega-Lite v6 Main Effect or Interaction plot."""
    df = pl.DataFrame(rows)
    layers: list[alt.Chart] = []

    if continuous_x:
        x_enc = alt.X("x:Q", title=x_label)
        if group_label is not None:
            col_enc = alt.Color("group:N", title=group_label, sort=group_order)
            if has_ci:
                df_ci = df.filter(pl.col("lower").is_not_null() & pl.col("upper").is_not_null())
                if df_ci.height > 0:
                    layers.append(
                        alt.Chart(df_ci)
                        .mark_area(opacity=0.2, clip=True)
                        .encode(
                            x=x_enc,
                            y=alt.Y("lower:Q", title=y_label),
                            y2="upper:Q",
                            color=col_enc,
                        )
                    )
            layers.append(
                alt.Chart(df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(x=x_enc, y=alt.Y("y:Q", title=y_label), color=col_enc)
            )
            layers.append(
                alt.Chart(df)
                .mark_point(filled=True, size=25, opacity=0.6, clip=True)
                .encode(
                    x=x_enc,
                    y=alt.Y("y:Q", title=y_label),
                    color=col_enc,
                    tooltip=[
                        alt.Tooltip("x:Q", title=x_label, format=".4g"),
                        alt.Tooltip("group:N", title=group_label),
                        alt.Tooltip("y:Q", title=y_label, format=".4g"),
                    ],
                )
            )
        else:
            if has_ci:
                df_ci = df.filter(pl.col("lower").is_not_null() & pl.col("upper").is_not_null())
                if df_ci.height > 0:
                    layers.append(
                        alt.Chart(df_ci)
                        .mark_area(opacity=0.2, clip=True)
                        .encode(x=x_enc, y=alt.Y("lower:Q", title=y_label), y2="upper:Q")
                    )
            layers.append(
                alt.Chart(df).mark_line(strokeWidth=2.0, clip=True).encode(x=x_enc, y=alt.Y("y:Q", title=y_label))
            )
            layers.append(
                alt.Chart(df)
                .mark_point(filled=True, size=30, clip=True)
                .encode(
                    x=x_enc,
                    y=alt.Y("y:Q", title=y_label),
                    tooltip=[
                        alt.Tooltip("x:Q", title=x_label, format=".4g"),
                        alt.Tooltip("y:Q", title=y_label, format=".4g"),
                    ],
                )
            )
    else:
        x_enc_d = alt.X("x:N", title=x_label, sort=x_order)
        if group_label is not None:
            col_enc = alt.Color("group:N", title=group_label, sort=group_order)
            if has_ci:
                df_ci = df.filter(pl.col("lower").is_not_null() & pl.col("upper").is_not_null())
                if df_ci.height > 0:
                    layers.append(
                        alt.Chart(df_ci)
                        .mark_errorbar(ticks=True, clip=True)
                        .encode(
                            x=x_enc_d,
                            y=alt.Y("lower:Q", title=y_label),
                            y2="upper:Q",
                            color=col_enc,
                        )
                    )
            layers.append(
                alt.Chart(df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(x=x_enc_d, y=alt.Y("y:Q", title=y_label), color=col_enc, detail="group:N")
            )
            layers.append(
                alt.Chart(df)
                .mark_point(filled=True, size=75, clip=True)
                .encode(
                    x=x_enc_d,
                    y=alt.Y("y:Q", title=y_label),
                    color=col_enc,
                    tooltip=[
                        alt.Tooltip("x:N", title=x_label),
                        alt.Tooltip("group:N", title=group_label),
                        alt.Tooltip("y:Q", title=y_label, format=".4g"),
                    ],
                )
            )
        else:
            if has_ci:
                df_ci = df.filter(pl.col("lower").is_not_null() & pl.col("upper").is_not_null())
                if df_ci.height > 0:
                    layers.append(
                        alt.Chart(df_ci)
                        .mark_errorbar(ticks=True, clip=True)
                        .encode(x=x_enc_d, y=alt.Y("lower:Q", title=y_label), y2="upper:Q")
                    )
            layers.append(
                alt.Chart(df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(x=x_enc_d, y=alt.Y("y:Q", title=y_label))
            )
            layers.append(
                alt.Chart(df)
                .mark_point(filled=True, size=80, clip=True)
                .encode(
                    x=x_enc_d,
                    y=alt.Y("y:Q", title=y_label),
                    tooltip=[
                        alt.Tooltip("x:N", title=x_label),
                        alt.Tooltip("y:Q", title=y_label, format=".4g"),
                    ],
                )
            )

    return alt.layer(*layers).properties(width=width, height=height)


# ---------------------------------------------------------------------------
# Cached Core Analysis & Optimizer Steps for `doeAnalysis`
# ---------------------------------------------------------------------------


def _parse_model_terms_option(raw_terms: Any) -> list[tuple[str, ...]]:
    """Parse QML `modelTerms` list of `{components: [...]}` envelopes."""
    unwrapped = unwrap_qml(raw_terms)
    out: list[tuple[str, ...]] = []
    if not isinstance(unwrapped, list):
        return out
    for item in unwrapped:
        if isinstance(item, dict) and "components" in item:
            comps = coerce_str_list(item["components"])
        else:
            comps = coerce_str_list(item)
        if comps:
            out.append(tuple(comps))
    return out


def _parse_manual_coding_table(raw_table: Any) -> dict[str, tuple[str, str]]:
    """Parse QML `codeFactorsManualTable` into `{predictor_key: (low_str, high_str)}`."""
    unwrapped = unwrap_qml(raw_table)
    out: dict[str, tuple[str, str]] = {}
    if not isinstance(unwrapped, list):
        return out
    for row in unwrapped:
        if not isinstance(row, dict):
            continue
        pred = coerce_single_str(row.get("predictors") or row.get("variable") or row.get("value"))
        if not pred:
            continue
        lo = str(unwrap_qml(row.get("lowValue", ""))).strip()
        hi = str(unwrap_qml(row.get("highValue", ""))).strip()
        out[pred] = (lo, hi)
    return out


def _parse_optimizer_settings(raw_ro: Any) -> list[dict[str, Any]]:
    """Parse QML `responsesResponseOptimizer` rows."""
    unwrapped = unwrap_qml(raw_ro)
    out: list[dict[str, Any]] = []
    if not isinstance(unwrapped, list):
        return out
    for row in unwrapped:
        if not isinstance(row, dict):
            continue
        var = coerce_single_str(row.get("variable") or row.get("value"))
        if not var:
            continue
        out.append(
            {
                "variable": var,
                "goal": coerce_single_str(row.get("responseOptimizerGoal") or "maximize").lower() or "maximize",
                "lb": coerce_float(row.get("responseOptimizerLowerBound"), 0.0),
                "target": coerce_float(row.get("responseOptimizerTarget"), 0.5),
                "ub": coerce_float(row.get("responseOptimizerUpperBound"), 1.0),
                "weight": max(0.1, min(10.0, coerce_float(row.get("responseOptimizerWeight"), 1.0))),
                "importance": max(0.1, min(10.0, coerce_float(row.get("responseOptimizerImportance"), 1.0))),
            }
        )
    return out


def _parse_custom_opt_params(raw_params: Any) -> dict[str, str]:
    unwrapped = unwrap_qml(raw_params)
    out: dict[str, str] = {}
    if not isinstance(unwrapped, list):
        return out
    for row in unwrapped:
        if not isinstance(row, dict):
            continue
        var = coerce_single_str(row.get("variable"))
        if not var:
            continue
        val = unwrap_qml(row.get("value"))
        out[var] = "" if val is None else str(val).strip()
    return out


@jasp.step(cache="auto")
def _fit_single_response_step(
    dep_tok: str,
    design_type: str,
    y_full: tuple[float | None, ...],
    num_uncoded_full: tuple[tuple[str, tuple[float, ...]], ...],
    str_uncoded_full: tuple[tuple[str, tuple[str | None, ...]], ...],
    num_coded_full: tuple[tuple[str, tuple[float, ...]], ...],
    str_coded_full: tuple[tuple[str, tuple[str | None, ...]], ...],
    all_level_orders: tuple[tuple[str, tuple[str, ...]], ...],
    all_level_counts: tuple[tuple[str, int], ...],
    continuous_toks: tuple[str, ...],
    discrete_toks: tuple[str, ...],
    block_tok: str,
    covariate_toks: tuple[str, ...],
    display_items: tuple[tuple[str, str], ...],
    coding_rows: tuple[tuple[str, str, str], ...],
    original_run_order: tuple[int, ...],
    runs_missing_predictors: int,
    levels_without_runs_global: tuple[tuple[str, tuple[str, ...]], ...],
    highest_order: bool,
    order_val: int,
    rsm_predefined_model: bool,
    rsm_predefined_terms: str,
    manual_model_terms: tuple[tuple[str, ...], ...],
    manual_squared_terms: tuple[str, ...],
    stepwise_method: str,
    ss_type_req: str,
) -> dict[str, Any]:
    """Cached per-response fitting, stepwise selection, alias resolution, ANOVA, and coefficients."""
    display_map = dict(display_items)
    dep_disp = display_map.get(dep_tok, dep_tok)
    level_orders_map = {k: list(v) for k, v in all_level_orders}
    level_counts_map = dict(all_level_counts)
    multi_level_vars = {tok for tok in discrete_toks if level_counts_map.get(tok, 0) > 2}

    y_arr_full = np.array([np.nan if v is None else float(v) for v in y_full], dtype=np.float64)
    keep_mask = np.isfinite(y_arr_full)
    n_missing_resp = int(np.sum(~keep_mask))
    keep_idx = np.where(keep_mask)[0]
    if keep_idx.size == 0:
        return {"error": f"{dep_disp} cannot be analysed: all response values are missing."}

    y = y_arr_full[keep_idx]
    run_order_kept = [original_run_order[int(i)] for i in keep_idx]

    num_unc = {k: np.array(v, dtype=np.float64)[keep_idx] for k, v in num_uncoded_full}
    str_unc = {k: [v[int(i)] for i in keep_idx] for k, v in str_uncoded_full}
    num_cod = {k: np.array(v, dtype=np.float64)[keep_idx] for k, v in num_coded_full}
    str_cod = {k: [v[int(i)] for i in keep_idx] for k, v in str_coded_full}

    # Drop levels without runs in this response and verify >= 2 levels remain for discrete/block factors
    levels_without_runs: dict[str, list[str]] = {k: list(v) for k, v in levels_without_runs_global}
    obs_levels: dict[str, list[str]] = {}
    too_few: list[str] = []
    for tok in list(discrete_toks) + ([block_tok] if block_tok else []):
        if tok not in str_unc:
            continue
        present = {v for v in str_unc[tok] if v is not None}
        ordered = [lv for lv in level_orders_map.get(tok, sorted(present)) if lv in present]
        lost = [lv for lv in level_orders_map.get(tok, []) if lv not in present]
        if lost:
            prev = levels_without_runs.get(tok, [])
            levels_without_runs[tok] = prev + [lv for lv in lost if lv not in prev]
        obs_levels[tok] = ordered
        if len(ordered) < 2:
            too_few.append(display_map.get(tok, tok))

    if too_few:
        noun = "the factor" if len(too_few) == 1 else "the factors"
        return {
            "error": (
                f"{dep_disp} cannot be analysed: after leaving out its runs with a missing value, "
                f"{noun} {', '.join(too_few)} has fewer than 2 levels left."
            )
        }

    # Build FactorSpecs for uncoded, coded, and effects (coded continuous + uncoded discrete) fits
    coding_lookup = {tok: (lo, hi) for tok, lo, hi in coding_rows}
    specs_unc: dict[str, _FactorSpec] = {}
    specs_cod: dict[str, _FactorSpec] = {}
    specs_eff: dict[str, _FactorSpec] = {}

    for tok in continuous_toks:
        lo_s, hi_s = coding_lookup.get(tok, ("-1", "1"))
        sp_u = _FactorSpec(token=tok, display=display_map.get(tok, tok), kind="continuous", is_numeric_coded=True, low_str=lo_s, high_str=hi_s)
        specs_unc[tok] = sp_u
        specs_cod[tok] = sp_u
        specs_eff[tok] = sp_u

    for tok in covariate_toks:
        sp_c = _FactorSpec(token=tok, display=display_map.get(tok, tok), kind="covariate", is_numeric_coded=True)
        specs_unc[tok] = sp_c
        specs_cod[tok] = sp_c
        specs_eff[tok] = sp_c

    for tok in discrete_toks:
        lo_s, hi_s = coding_lookup.get(tok, ("-1", "1"))
        lvls = obs_levels.get(tok, [])
        sp_u = _FactorSpec(token=tok, display=display_map.get(tok, tok), kind="discrete", levels=lvls, is_numeric_coded=False, low_str=lo_s, high_str=hi_s)
        sp_c = _FactorSpec(
            token=tok,
            display=display_map.get(tok, tok),
            kind="discrete",
            levels=lvls,
            is_numeric_coded=(tok not in multi_level_vars),
            low_str=lo_s,
            high_str=hi_s,
        )
        specs_unc[tok] = sp_u
        specs_cod[tok] = sp_c
        specs_eff[tok] = sp_u

    if block_tok:
        lvls_b = obs_levels.get(block_tok, [])
        sp_b = _FactorSpec(token=block_tok, display="Block", kind="block", levels=lvls_b, is_numeric_coded=False)
        specs_unc[block_tok] = sp_b
        specs_cod[block_tok] = sp_b
        specs_eff[block_tok] = sp_b

    # Construct initial model terms
    terms: list[_ModelTerm] = []
    seen_term_keys: set[tuple[tuple[str, ...], bool]] = set()

    def _add_term(t: _ModelTerm) -> None:
        if t.canonical_key not in seen_term_keys:
            seen_term_keys.add(t.canonical_key)
            terms.append(t)

    if design_type == "factorialDesign":
        if highest_order and order_val >= 1:
            indep = list(continuous_toks) + list(discrete_toks)
            if order_val == 1 and manual_model_terms:
                for comp in manual_model_terms:
                    _add_term(_ModelTerm(comp, squared=False))
            else:
                max_ord = min(int(order_val), len(indep))
                for k_ord in range(1, max_ord + 1):
                    for comb in itertools.combinations(indep, k_ord):
                        _add_term(_ModelTerm(comb, squared=False))
        else:
            for comp in manual_model_terms:
                _add_term(_ModelTerm(comp, squared=False))
    else:
        if rsm_predefined_model:
            mode = rsm_predefined_terms
            if len(continuous_toks) == 1 and len(discrete_toks) == 0:
                if mode == "linearAndInteractions":
                    mode = "linear"
                elif mode == "fullQuadratic":
                    mode = "linearAndSquared"
            for tok in continuous_toks:
                _add_term(_ModelTerm((tok,), squared=False))
            for tok in discrete_toks:
                _add_term(_ModelTerm((tok,), squared=False))
            if mode in ("linearAndSquared", "fullQuadratic"):
                for tok in continuous_toks:
                    _add_term(_ModelTerm((tok,), squared=True))
            if mode in ("linearAndInteractions", "fullQuadratic"):
                all_p = list(continuous_toks) + list(discrete_toks)
                for a, b in itertools.combinations(all_p, 2):
                    _add_term(_ModelTerm((a, b), squared=False))
        else:
            for comp in manual_model_terms:
                _add_term(_ModelTerm(comp, squared=False))
            for sq_tok in manual_squared_terms:
                _add_term(_ModelTerm((sq_tok,), squared=True))

    if block_tok:
        _add_term(_ModelTerm((block_tok,), squared=False))
    for cov_t in covariate_toks:
        _add_term(_ModelTerm((cov_t,), squared=False))

    # Hierarchy validation before fitting
    missing_lower = _missing_lower_terms(terms, display_map)
    if missing_lower:
        return {
            "error": f"Model omits lower-order terms: {', '.join(missing_lower)}. Add these terms to continue."
        }

    # Optional stepwise selection (in coded units)
    stepwise_info: dict[str, Any] | None = None
    if stepwise_method != "enter":
        try:
            terms, steps_log, excluded_vars, forced_main = _stepwise_select(
                terms, stepwise_method, y, num_cod, str_cod, specs_cod, display_map
            )
            stepwise_info = {
                "steps": steps_log,
                "excludedVars": excluded_vars,
                "forcedMainEffects": forced_main,
            }
        except Exception as exc:
            return {
                "stepwise_error": f"Stepwise method failed. Please consider a different method or starting model. {exc}"
            }

    # Initial uncoded fit to detect fully aliased terms
    fit_unc_full = _fit_terms(terms, y, num_unc, str_unc, specs_unc)
    removed_terms, _ = _aliased_terms_split(fit_unc_full)
    removed_partners: list[str] = []
    if removed_terms:
        fit_cod_full = _fit_terms(terms, y, num_cod, str_cod, specs_cod)
        removed_partners = _aliased_with_partners(fit_cod_full, removed_terms, display_map)
        rem_keys = {t.canonical_key for t in removed_terms}
        terms = [t for t in terms if t.canonical_key not in rem_keys]

        missing_after = _missing_lower_terms(terms, display_map)
        if missing_after:
            return {
                "error": (
                    f"Removing aliased terms leaves missing lower-order terms: {', '.join(missing_after)}. "
                    "Remove the higher-order terms that require them or revise the design."
                )
            }

    fit_unc = _fit_terms(terms, y, num_unc, str_unc, specs_unc)
    fit_cod = _fit_terms(terms, y, num_cod, str_cod, specs_cod)
    if not _same_column_space(fit_unc.X, fit_cod.X):
        return {
            "error": "This model is not supported in both display units. Check lower-order terms, aliasing and predictor scales."
        }

    # Effects fit (coded continuous + uncoded discrete)
    num_eff = dict(num_unc)
    for tok in continuous_toks:
        if tok in num_cod:
            num_eff[tok] = num_cod[tok]
    fit_eff = _fit_terms(terms, y, num_eff, str_unc, specs_eff)
    effects_same_model = _same_column_space(fit_unc.X, fit_eff.X)

    # Model Summary stats (identical between coded and uncoded when same column space)
    if fit_cod.df_resid == 0:
        s_val: float | None = None
        rsq_val = 1.0
        adjrsq_val: float | None = None
        predrsq_val: float | None = None
    else:
        s_val = float(fit_cod.sigma)
        rsq_val = float(1.0 - fit_cod.rss / fit_cod.tss) if fit_cod.tss > 0 else 1.0
        n_obs = len(y)
        adjrsq_val = max(0.0, float(1.0 - (1.0 - rsq_val) * (n_obs - 1) / fit_cod.df_resid))
        denom_hat = 1.0 - fit_cod.hat
        if np.any(denom_hat <= 1e-12) or fit_cod.tss <= 0.0:
            predrsq_val = 0.0
        else:
            press = float(np.sum((fit_cod.residuals / denom_hat) ** 2))
            predrsq_val = max(0.0, float(1.0 - press / fit_cod.tss))

    # Build raw run keys over variables actually in the fitted model (for Lack-of-Fit / Pure Error)
    model_vars = list(dict.fromkeys(f for t in terms for f in t.factors))
    raw_run_keys: list[tuple[Any, ...]] = []
    if model_vars:
        for r_i in range(len(y)):
            key_parts: list[Any] = []
            for mv in model_vars:
                if mv in str_unc:
                    key_parts.append(str_unc[mv][r_i])
                else:
                    key_parts.append(round(float(num_cod[mv][r_i]), 10))
            raw_run_keys.append(tuple(key_parts))

    anova_res = _compute_anova_table(
        fit_cod, ss_type_req, block_tok or None, covariate_toks, display_map, raw_run_keys
    )

    # Omitted design predictors & factorial curvature note
    all_design_vars = list(continuous_toks) + list(discrete_toks) + ([block_tok] if block_tok else []) + list(covariate_toks)
    omitted_vars = [display_map.get(v, v) for v in all_design_vars if v not in model_vars]
    factorial_cont_gt2 = (
        design_type == "factorialDesign"
        and any(len(np.unique(num_unc[tok])) > 2 for tok in continuous_toks if tok in num_unc)
    )

    # Factor aliases (in form order: discrete then continuous)
    design_form_order = list(discrete_toks) + list(continuous_toks)
    other_cols_for_alias = ([block_tok] if block_tok else []) + list(covariate_toks) + [dep_tok]
    factor_aliases = _assign_factor_aliases(design_form_order, other_cols_for_alias, display_map)

    # Build coefficient tables for both coded and uncoded fits
    exclude_eff = set(covariate_toks) | ({block_tok} if block_tok else set()) | multi_level_vars

    def _extract_coef_block(fit_obj: _LinearFit, is_coded_block: bool) -> dict[str, Any]:
        if is_coded_block:
            eff_vals, eff_se_vals = _compute_effects(fit_obj, exclude_eff)
            eff_df = fit_obj.df_resid
            eff_other = False
        else:
            eff_vals, eff_se_vals = _compute_effects(fit_eff, exclude_eff)
            if len(eff_vals) != len(fit_obj.coefs) or not effects_same_model:
                eff_vals = np.full(len(fit_obj.coefs), np.nan, dtype=np.float64)
                eff_se_vals = np.full(len(fit_obj.coefs), np.nan, dtype=np.float64)
            else:
                eff_vals = np.where(fit_eff.estimable_coefs, eff_vals, np.nan)
                eff_se_vals = np.where(fit_eff.estimable_coefs, eff_se_vals, np.nan)
            eff_df = fit_eff.df_resid
            eff_other = not effects_same_model

        vif_vals = _compute_vif(fit_obj)
        rows_c: list[dict[str, Any]] = []
        legend_rows: list[dict[str, str]] = []
        eq_terms: list[tuple[float, str, str]] = []  # (coef, plain_name, aliased_name)

        for j in range(len(fit_obj.coefs)):
            if fit_obj.aliased[j]:
                continue
            unique_j = bool(fit_obj.estimable_coefs[j])
            term_obj = fit_obj.terms[int(fit_obj.assign[j]) - 1] if j > 0 else None
            is_sq = bool(term_obj.squared) if term_obj is not None else False
            al_name = _alias_col_name(
                fit_obj.col_names[j],
                fit_obj.col_tokens[j],
                fit_obj.col_level_indices[j],
                factor_aliases,
                block_tok or None,
                covariate_toks,
                display_map,
                is_sq,
            )
            if j == 0 and not is_coded_block:
                al_display = ""
            else:
                al_display = al_name

            c_val = float(fit_obj.coefs[j]) if unique_j else None
            e_val = float(eff_vals[j]) if (unique_j and math.isfinite(eff_vals[j])) else None
            e_se = float(eff_se_vals[j]) if (unique_j and math.isfinite(eff_se_vals[j])) else None
            se_v = float(fit_obj.se[j]) if (unique_j and fit_obj.df_resid > 0 and math.isfinite(fit_obj.se[j])) else None
            t_v = float(fit_obj.t_vals[j]) if (unique_j and fit_obj.df_resid > 0 and math.isfinite(fit_obj.t_vals[j])) else None
            p_v = float(fit_obj.p_vals[j]) if (unique_j and fit_obj.df_resid > 0 and math.isfinite(fit_obj.p_vals[j])) else None
            v_v = float(vif_vals[j]) if (unique_j and math.isfinite(vif_vals[j])) else None

            rows_c.append(
                {
                    "alias": al_display,
                    "terms": fit_obj.col_names[j],
                    "effects": safe_float(e_val),
                    "effectsSe": safe_float(e_se),
                    "coef": safe_float(c_val),
                    "se": safe_float(se_v),
                    "tval": safe_float(t_v),
                    "pval": safe_float(p_v),
                    "vif": safe_float(v_v),
                    "unique": unique_j,
                    "col_idx": j,
                }
            )
            if c_val is not None:
                eq_terms.append((c_val, fit_obj.col_names[j], al_name))

            # Discrete Predictor Levels legend (main effect contrast columns only)
            if (
                term_obj is not None
                and not term_obj.squared
                and len(term_obj.factors) == 1
                and term_obj.factors[0] in discrete_toks
                and len(fit_obj.col_level_indices[j]) == 1
            ):
                d_tok, l_idx = fit_obj.col_level_indices[j][0]
                if (not is_coded_block) or (d_tok in multi_level_vars):
                    lvls_d = obs_levels.get(d_tok, [])
                    if l_idx < len(lvls_d):
                        legend_rows.append(
                            {
                                "factorName": fit_obj.col_names[j],
                                "factorNameAliased": al_name,
                                "factorLevel": lvls_d[l_idx],
                            }
                        )

        all_unique = all(r["unique"] for r in rows_c)
        eq_plain = ""
        eq_aliased = ""
        if all_unique and eq_terms:
            b0 = eq_terms[0][0]
            p_parts = [f"{dep_disp} = {_format_coef_eq(b0)}"]
            a_parts = [f"{dep_disp} = {_format_coef_eq(b0)}"]
            for cv, pn, an in eq_terms[1:]:
                sign_s = " +" if cv >= 0 else f" {_MINUS}"
                mag_s = _format_coef_eq(abs(cv))
                p_parts.append(f"{sign_s} {mag_s} {pn}")
                a_parts.append(f"{sign_s} {mag_s} {an}")
            eq_plain = "".join(p_parts)
            eq_aliased = "".join(a_parts)

        not_est_t, part_al_t = _aliased_terms_split(fit_obj)
        return {
            "rows": rows_c,
            "all_unique": all_unique,
            "df_resid": fit_obj.df_resid,
            "eff_df": eff_df,
            "effects_other_model": eff_other,
            "has_aliased": bool(np.any(fit_obj.aliased)),
            "not_estimated_terms": [t.label(display_map, sep=_INTERACTION_ANOVA) for t in not_est_t],
            "partially_aliased_terms": [t.label(display_map, sep=_INTERACTION_ANOVA) for t in part_al_t],
            "legend": legend_rows,
            "equation_plain": eq_plain,
            "equation_aliased": eq_aliased,
        }

    coef_unc = _extract_coef_block(fit_unc, is_coded_block=False)
    coef_cod = _extract_coef_block(fit_cod, is_coded_block=True)

    # Effect plot payload (always from coded fit)
    eff_plot_items: list[dict[str, Any]] = []
    eff_plot_col_indices: list[int] = []
    eff_cod_arr, _ = _compute_effects(fit_cod, exclude_eff)
    for r in coef_cod["rows"]:
        j = r["col_idx"]
        if j == 0 or not r["unique"]:
            continue
        term_obj = fit_cod.terms[int(fit_cod.assign[j]) - 1]
        if block_tok and block_tok in term_obj.factors:
            continue
        if any(c in term_obj.factors for c in covariate_toks):
            continue
        val_eff = float(eff_cod_arr[j]) if fit_cod.df_resid == 0 else r["tval"]
        eff_plot_items.append(
            {
                "term": r["terms"],
                "alias": r["alias"],
                "value": safe_float(val_eff),
                "pval": r["pval"],
            }
        )
        eff_plot_col_indices.append(j)

    lenth_res: dict[str, Any] | str | None = None
    if fit_cod.df_resid == 0 and eff_plot_items:
        lenth_res = _lenth_screening(fit_cod, eff_cod_arr, eff_plot_col_indices)

    # Means of continuous predictors/covariates on this response's runs (for predictions/plots)
    cont_means = {tok: float(np.mean(num_unc[tok])) for tok in list(continuous_toks) + list(covariate_toks) if tok in num_unc}

    return {
        "error": None,
        "stepwise_error": None,
        "fit_unc": fit_unc,
        "fit_cod": fit_cod,
        "summary": {"s": safe_float(s_val), "rsq": safe_float(rsq_val), "adjrsq": safe_float(adjrsq_val), "predrsq": safe_float(predrsq_val)},
        "anova": anova_res,
        "coef_unc": coef_unc,
        "coef_cod": coef_cod,
        "stepwise": stepwise_info,
        "removed_terms": [t.label(display_map, sep=_INTERACTION_ANOVA) for t in removed_terms],
        "removed_partners": removed_partners,
        "factor_aliases": factor_aliases,
        "omitted_vars": omitted_vars,
        "factorial_cont_gt2": factorial_cont_gt2,
        "runs_left_out": {"predictors": runs_missing_predictors, "response": n_missing_resp},
        "levels_without_runs": levels_without_runs,
        "obs_levels": obs_levels,
        "eff_plot_items": eff_plot_items,
        "lenth_res": lenth_res,
        "run_order": run_order_kept,
        "cont_means": cont_means,
        "model_vars": model_vars,
        "num_unc": num_unc,
        "str_unc": str_unc,
    }


@jasp.step(cache="auto")
def _compute_contour_grid_step(
    fit_state: dict[str, Any],
    v1: str,
    v2: str,
    block_tok: str,
    covariate_toks: tuple[str, ...],
    discrete_toks: tuple[str, ...],
    n_grid: int = 35,
) -> dict[str, Any]:
    """Cached 2D prediction grid for contour & 3D surface plots (reused across rotation/division edits)."""
    fit_unc: _LinearFit = fit_state["fit_unc"]
    x1_vals = fit_state["num_unc"][v1]
    x2_vals = fit_state["num_unc"][v2]
    x1_grid = np.linspace(float(np.min(x1_vals)), float(np.max(x1_vals)), n_grid)
    x2_grid = np.linspace(float(np.min(x2_vals)), float(np.max(x2_vals)), n_grid)
    z_mat = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    kept_u = ~fit_unc.aliased
    for i1, g1 in enumerate(x1_grid):
        for i2, g2 in enumerate(x2_grid):
            x0, est = _prediction_row_for_settings(
                fit_unc,
                {v1: float(g1), v2: float(g2)},
                fit_state["cont_means"],
                block_tok or None,
                covariate_toks,
                discrete_toks,
            )
            if not est:
                return {"estimable": False}
            z_mat[i1, i2] = float(x0[0, kept_u] @ fit_unc.coefs[kept_u])
    return {"estimable": True, "x1": x1_grid, "x2": x2_grid, "z": z_mat}


@jasp.step(cache="auto")
def _optimize_responses_step(
    ro_settings_tup: tuple[tuple[str, str, float | None, float, float | None, float, float], ...],
    states_items: tuple[tuple[str, dict[str, Any]], ...],
    continuous_toks: tuple[str, ...],
    discrete_toks: tuple[str, ...],
    block_tok: str,
    covariate_toks: tuple[str, ...],
    num_all_tup: tuple[tuple[str, tuple[float, ...]], ...],
    obs_levels_tup: tuple[tuple[str, tuple[str, ...]], ...],
    resp_ranges_tup: tuple[tuple[str, float], ...],
) -> dict[str, Any]:
    """Cached multi-start Derringer-Suich optimizer (reused when toggling intervals/plot display)."""
    ro_settings = [
        {"variable": v, "goal": g, "lb": lb, "target": tgt, "ub": ub, "weight": w, "importance": imp}
        for v, g, lb, tgt, ub, w, imp in ro_settings_tup
    ]
    fits_by_dep = dict(states_items)
    num_all = {k: np.array(v, dtype=np.float64) for k, v in num_all_tup}
    all_obs_levels = {k: list(v) for k, v in obs_levels_tup}
    resp_ranges = dict(resp_ranges_tup)
    return _optimize_responses(
        ro_settings,
        fits_by_dep,
        list(continuous_toks),
        list(discrete_toks),
        block_tok or None,
        list(covariate_toks),
        num_all,
        all_obs_levels,
        resp_ranges,
    )


def _optimize_responses(
    ro_settings: list[dict[str, Any]],
    fits_by_dep: dict[str, dict[str, Any]],
    continuous_toks: list[str],
    discrete_toks: list[str],
    block_tok: str | None,
    covariate_toks: list[str],
    num_all: dict[str, np.ndarray],
    all_obs_levels: dict[str, list[str]],
    resp_ranges: dict[str, float],
) -> dict[str, Any]:
    """Multi-start Derringer-Suich optimizer mirroring `.calculateOptimalResponse` & `.doeOptimizeContinuous`."""
    ro_deps = [cfg["variable"] for cfg in ro_settings]

    def _predict_all(cont_vals: Sequence[float], disc_vals: dict[str, str]) -> dict[str, float] | None:
        settings: dict[str, Any] = dict(disc_vals)
        for tok, val in zip(continuous_toks, cont_vals):
            settings[tok] = float(val)
        out: dict[str, float] = {}
        for dep in ro_deps:
            st = fits_by_dep[dep]
            fit_u: _LinearFit = st["fit_unc"]
            x0, est = _prediction_row_for_settings(
                fit_u, settings, st["cont_means"], block_tok, covariate_toks, discrete_toks
            )
            if not est:
                return None
            kept = ~fit_u.aliased
            out[dep] = float(x0[0, kept] @ fit_u.coefs[kept])
        return out

    def _dist_to_bounds(outcomes: dict[str, float], margin: float) -> float:
        dist = 0.0
        for cfg in ro_settings:
            dep = cfg["variable"]
            val = outcomes[dep]
            sc = resp_ranges.get(dep, 1.0)
            shrink = margin * sc
            lb = cfg["lb"]
            ub = cfg["ub"]
            target = cfg["target"]
            inner_lo = float("-inf") if lb is None else lb + max(0.0, min(shrink, (target - lb) / 2.0))
            inner_hi = float("inf") if ub is None else ub - max(0.0, min(shrink, (ub - target) / 2.0))
            viol = max(0.0, inner_lo - val, val - inner_hi)
            dist += (viol / sc) ** 2
        return dist

    # Discrete combinations
    if discrete_toks:
        disc_level_lists = [all_obs_levels[t] for t in discrete_toks]
        disc_combos = [dict(zip(discrete_toks, comb)) for comb in itertools.product(*disc_level_lists)]
    else:
        disc_combos = [{}]

    # Continuous bounds and unique design starting points
    has_cont = len(continuous_toks) > 0
    if has_cont:
        mat_c = np.column_stack([num_all[t] for t in continuous_toks])
        _, uniq_idx = np.unique(np.round(mat_c, 10), axis=0, return_index=True)
        start_pts = mat_c[np.sort(uniq_idx)]
        lower = np.min(mat_c, axis=0)
        upper = np.max(mat_c, axis=0)
        bounds = [(float(lo), float(hi)) for lo, hi in zip(lower, upper)]
        # Also include midpoint as an extra start
        mid = 0.5 * (lower + upper)
        start_pts = np.vstack([start_pts, mid[None, :]])
    else:
        start_pts = np.empty((0, 0), dtype=np.float64)
        lower = np.empty(0, dtype=np.float64)
        upper = np.empty(0, dtype=np.float64)
        bounds = []

    best_overall: dict[str, Any] | None = None
    any_failed = False

    for disc_cfg in disc_combos:
        if not has_cont:
            preds = _predict_all([], disc_cfg)
            if preds is None:
                continue
            d_val = float(np.clip(_derringer_suich_desirability(preds, ro_settings), 0.0, 1.0))
            if best_overall is None or d_val > best_overall["desirability"]:
                best_overall = {"parameters": dict(disc_cfg), "desirability": d_val, "predictions": preds}
            continue

        def _raw_neg_d(par: np.ndarray) -> float:
            preds = _predict_all(par, disc_cfg)
            if preds is None:
                return float("nan")
            return -_derringer_suich_desirability(preds, ro_settings)

        def _neg_d(par: np.ndarray) -> float:
            v = _raw_neg_d(par)
            return 0.0 if not math.isfinite(v) else v

        raw_starts = np.array([_raw_neg_d(pt) for pt in start_pts], dtype=np.float64)
        safe_starts = np.where(np.isfinite(raw_starts), raw_starts, 0.0)
        n_starts = min(5, len(start_pts))
        start_order = list(dict.fromkeys([0] + np.argsort(safe_starts, kind="stable")[:n_starts].tolist()))

        best_par: np.ndarray | None = None
        best_val = float("inf")

        def _run_lbfgs(x0: np.ndarray, fn: Any) -> tuple[np.ndarray, float] | None:
            nonlocal any_failed
            try:
                res = optimize.minimize(fn, x0, method="L-BFGS-B", bounds=bounds)
                if np.all(np.isfinite(res.x)) and math.isfinite(float(res.fun)):
                    x_clamped = np.clip(res.x, lower, upper)
                    return x_clamped, float(fn(x_clamped))
                any_failed = True
                return None
            except Exception:
                any_failed = True
                return None

        # Step 1: Multi-start L-BFGS-B
        for s_idx in start_order:
            cand = _run_lbfgs(start_pts[s_idx], _neg_d)
            if cand is not None and cand[1] < best_val:
                best_par, best_val = cand

        # Step 2: Feasibility search if best desirability is 0
        if best_par is None or best_val >= 0.0:
            for margin in (0.01, 0.001, 0.0001, 0.0):
                if best_par is not None and best_val < 0.0:
                    break

                def _dist_fn(par: np.ndarray, m: float = margin) -> float:
                    preds = _predict_all(par, disc_cfg)
                    return 1e3 if preds is None else _dist_to_bounds(preds, m)

                dists = np.array([_dist_fn(pt) for pt in start_pts], dtype=np.float64)
                for s_idx in np.argsort(dists, kind="stable")[: min(4, len(start_pts))]:
                    near = _run_lbfgs(start_pts[s_idx], _dist_fn)
                    if near is not None:
                        cand = _run_lbfgs(near[0], _neg_d)
                        if cand is not None and cand[1] < best_val:
                            best_par, best_val = cand

        # Step 3: Derivative-free polish (Nelder-Mead or bounded scalar Brent)
        if best_par is not None and best_val < 0.0:
            def _clamped_neg_d(par: np.ndarray) -> float:
                return _neg_d(np.clip(par, lower, upper))

            try:
                if len(continuous_toks) > 1:
                    pol = optimize.minimize(
                        _clamped_neg_d,
                        best_par,
                        method="Nelder-Mead",
                        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 500},
                    )
                    x_pol = np.clip(pol.x, lower, upper)
                    v_pol = _raw_neg_d(x_pol)
                    if math.isfinite(v_pol) and v_pol < best_val:
                        best_par, best_val = x_pol, v_pol
                elif upper[0] > lower[0]:
                    width_w = 0.1 * float(upper[0] - lower[0])
                    lo_b = max(float(lower[0]), float(best_par[0]) - width_w)
                    hi_b = min(float(upper[0]), float(best_par[0]) + width_w)
                    pol1 = optimize.minimize_scalar(
                        lambda x: _neg_d(np.array([x])), bounds=(lo_b, hi_b), method="bounded"
                    )
                    x_pol = np.array([float(np.clip(pol1.x, lower[0], upper[0]))])
                    v_pol = _raw_neg_d(x_pol)
                    if math.isfinite(v_pol) and v_pol < best_val:
                        best_par, best_val = x_pol, v_pol
            except Exception:
                any_failed = True

        # Check estimability of final best point
        if best_par is not None:
            best_par = np.clip(best_par, lower, upper)
            final_v = _raw_neg_d(best_par)
            if not math.isfinite(final_v) and np.any(np.isfinite(raw_starts)):
                s_best = int(np.nanargmin(raw_starts))
                best_par = start_pts[s_best]
                final_v = float(raw_starts[s_best])
            if math.isfinite(final_v):
                d_val = float(np.clip(-final_v, 0.0, 1.0))
                preds = _predict_all(best_par, disc_cfg)
                if preds is not None and (best_overall is None or d_val > best_overall["desirability"]):
                    params = dict(disc_cfg)
                    for tok, pv in zip(continuous_toks, best_par):
                        params[tok] = float(pv)
                    best_overall = {"parameters": params, "desirability": d_val, "predictions": preds}

    return {
        "best": best_overall,
        "search_failed": any_failed,
    }


@jasp.analysis("doeAnalysis", options_model=DoeAnalysisOptions)
def doe_analysis(data: jasp.Dataset, opts: DoeAnalysisOptions) -> jasp.Report:
    report = jasp.Report()
    design_type = opts.design_type or "factorialDesign"

    if design_type == "factorialDesign":
        dependents = coerce_str_list(opts.dependent_factorial)
        discrete_toks = coerce_str_list(opts.fixed_factors_factorial)
        continuous_toks = coerce_str_list(opts.continuous_factors_factorial)
        covariate_toks = coerce_str_list(opts.covariates)
        block_tok = coerce_single_str(opts.blocks_factorial)
        stepwise_method = opts.stepwise_method_factorial or "enter"
        manual_terms = _parse_model_terms_option(opts.model_terms)
        manual_squared: list[str] = []
        ready = (
            (len(discrete_toks) + len(continuous_toks)) >= 1
            and len(dependents) >= 1
            and (opts.highest_order or len(manual_terms) > 0)
        )
    else:
        dependents = coerce_str_list(opts.dependent_response_surface)
        discrete_toks = coerce_str_list(opts.fixed_factors_response_surface)
        continuous_toks = coerce_str_list(opts.continuous_factors_response_surface)
        covariate_toks = []
        block_tok = coerce_single_str(opts.blocks_response_surface)
        stepwise_method = opts.stepwise_method_response_surface or "enter"
        manual_terms = _parse_model_terms_option(opts.model_terms)
        manual_squared = coerce_str_list(opts.squared_terms)
        ready = (
            len(continuous_toks) >= 1
            and len(dependents) >= 1
            and (opts.rsm_predefined_model or len(manual_terms) > 0 or len(manual_squared) > 0)
        )

    if not ready:
        report.callout(
            "doe_placeholder",
            "Select at least one response and factor to run the Design of Experiments analysis.",
            level="info",
            title="Design of Experiments - Analysis",
        )
        return report

    # Collect needed columns lazily
    needed_cols = list(
        dict.fromkeys(
            dependents + continuous_toks + discrete_toks + covariate_toks + ([block_tok] if block_tok else [])
        )
    )
    df = data.select(needed_cols).to_polars()
    display_map: dict[str, str] = {c: decode_col(data, c) for c in needed_cols}
    if block_tok:
        # Keep display_map[block_tok] decoded for error messages, but ANOVA/coeffs label blocks as "Block"
        pass

    n_total = df.height
    if n_total == 0:
        report.callout("doe_empty", "The dataset contains no rows.", level="error", title="Error")
        return report

    # Extract raw columns & canonical factor level orders (preserving JASP Enum order!)
    num_raw: dict[str, np.ndarray] = {}
    str_raw: dict[str, list[str | None]] = {}
    all_level_orders: dict[str, list[str]] = {}
    all_level_counts: dict[str, int] = {}

    for col in dependents + continuous_toks + covariate_toks:
        num_raw[col] = col_to_float_array(df[col])

    for col in discrete_toks + ([block_tok] if block_tok else []):
        s = df[col]
        all_lvls = jasp.factor_levels(s, observed_only=False)
        obs_lvls = jasp.factor_levels(s, observed_only=True)
        all_level_orders[col] = obs_lvls
        all_level_counts[col] = len(all_lvls) if all_lvls else len(obs_lvls)
        str_raw[col] = col_to_str_list(s)

    # Check non-finite (Inf) values
    for col in dependents + continuous_toks + covariate_toks:
        arr = num_raw[col]
        if np.any(np.isinf(arr)):
            report.callout(
                "doe_inf_error",
                f"Variable '{display_map[col]}' contains infinite values.",
                level="error",
                title="Error",
            )
            return report

    # Drop runs missing any predictor, block, or covariate (keeping runs with missing responses!)
    complete_pred = np.ones(n_total, dtype=bool)
    for col in continuous_toks + covariate_toks:
        complete_pred &= np.isfinite(num_raw[col])
    for col in discrete_toks + ([block_tok] if block_tok else []):
        complete_pred &= np.array([v is not None for v in str_raw[col]], dtype=bool)

    runs_missing_preds = int(np.sum(~complete_pred))
    keep_pred_idx = np.where(complete_pred)[0]
    original_run_order = [int(i) + 1 for i in keep_pred_idx]

    if keep_pred_idx.size == 0:
        report.callout(
            "doe_no_runs",
            "No complete predictor runs remain after removing rows with missing values.",
            level="error",
            title="Error",
        )
        return report

    # Filter columns to complete_pred rows
    num_unc_all = {c: num_raw[c][keep_pred_idx] for c in continuous_toks + covariate_toks}
    str_unc_all = {c: [str_raw[c][int(i)] for i in keep_pred_idx] for c in discrete_toks + ([block_tok] if block_tok else [])}
    dep_all = {c: num_raw[c][keep_pred_idx] for c in dependents}

    # Global validation checks: variance > 0 for continuous/covariates, >= 2 levels for discrete/block
    levels_without_runs_global: dict[str, list[str]] = {}
    for col in continuous_toks + covariate_toks:
        if float(np.ptp(num_unc_all[col])) == 0.0:
            report.callout(
                "doe_var_error",
                f"Variable '{display_map[col]}' has zero variance.",
                level="error",
                title="Error",
            )
            return report

    all_obs_levels_global: dict[str, list[str]] = {}
    for col in discrete_toks + ([block_tok] if block_tok else []):
        present = {v for v in str_unc_all[col] if v is not None}
        ordered = [lv for lv in all_level_orders[col] if lv in present]
        dropped = [lv for lv in all_level_orders[col] if lv not in present]
        if dropped:
            levels_without_runs_global[col] = dropped
        all_obs_levels_global[col] = ordered
        if len(ordered) < 2:
            report.callout(
                "doe_level_error",
                f"Factor '{display_map[col]}' has fewer than 2 levels.",
                level="error",
                title="Error",
            )
            return report

    # Factor coding (automatic or manual) on full predictor runs
    multi_level_vars = {c for c in discrete_toks if all_level_counts.get(c, 0) > 2}
    manual_coding = _parse_manual_coding_table(opts.code_factors_manual_table) if opts.code_factors_method == "manual" else {}

    num_cod_all = dict(num_unc_all)
    str_cod_all = dict(str_unc_all)
    coding_rows: list[tuple[str, str, str]] = []  # (token, low_str, high_str)

    for col in continuous_toks + discrete_toks:
        if col in multi_level_vars:
            continue
        disp = display_map[col]
        if col in continuous_toks:
            vals = num_unc_all[col]
            uniq_vals = np.sort(np.unique(vals))
            if opts.code_factors_method == "manual":
                entry = manual_coding.get(col) or manual_coding.get(disp)
                if entry is None:
                    lo_val, hi_val = float(uniq_vals[0]), float(uniq_vals[-1])
                else:
                    lo_s, hi_s = entry
                    if lo_s == hi_s:
                        report.callout(
                            "doe_coding_error",
                            f"The specified low/high levels for {disp} are not distinct.",
                            level="error",
                            title="Error",
                        )
                        return report
                    try:
                        lo_val = float(lo_s)
                        hi_val = float(hi_s)
                    except ValueError:
                        report.callout(
                            "doe_coding_error",
                            f"The specified low/high level(s) {lo_s}, {hi_s} for {disp} do not match the levels in the dataset.",
                            level="error",
                            title="Error",
                        )
                        return report
                    in_lo = bool(np.any(np.isclose(uniq_vals, lo_val, atol=1e-9, rtol=1e-7)))
                    in_hi = bool(np.any(np.isclose(uniq_vals, hi_val, atol=1e-9, rtol=1e-7)))
                    if not in_lo or not in_hi:
                        bad = ([lo_s] if not in_lo else []) + ([hi_s] if not in_hi else [])
                        report.callout(
                            "doe_coding_error",
                            f"The specified low/high level(s) {', '.join(bad)} for {disp} do not match the levels in the dataset.",
                            level="error",
                            title="Error",
                        )
                        return report
            else:
                lo_val, hi_val = float(uniq_vals[0]), float(uniq_vals[-1])

            if hi_val == lo_val:
                report.callout(
                    "doe_coding_error",
                    f"The specified low/high levels for {disp} are not distinct.",
                    level="error",
                    title="Error",
                )
                return report
            num_cod_all[col] = 2.0 * (vals - lo_val) / (hi_val - lo_val) - 1.0
            coding_rows.append((col, f"{lo_val:g}", f"{hi_val:g}"))
        else:
            # 2-level discrete factor
            lvls = all_obs_levels_global[col]
            if opts.code_factors_method == "manual":
                entry = manual_coding.get(col) or manual_coding.get(disp)
                if entry is None:
                    lo_s, hi_s = lvls[0], lvls[-1]
                else:
                    lo_s, hi_s = entry
                    if lo_s == hi_s:
                        report.callout(
                            "doe_coding_error",
                            f"The specified low/high levels for {disp} are not distinct.",
                            level="error",
                            title="Error",
                        )
                        return report
                    bad = [s for s in (lo_s, hi_s) if s not in lvls]
                    if bad:
                        report.callout(
                            "doe_coding_error",
                            f"The specified low/high level(s) {', '.join(bad)} for {disp} do not match the levels in the dataset.",
                            level="error",
                            title="Error",
                        )
                        return report
            else:
                lo_s, hi_s = lvls[0], lvls[-1]
            code_arr = np.array([-1.0 if v == lo_s else 1.0 for v in str_unc_all[col]], dtype=np.float64)
            num_cod_all[col] = code_arr
            coding_rows.append((col, lo_s, hi_s))

    # Freeze immutable tuples for cached per-response step calls
    num_unc_tup = tuple((k, tuple(v.tolist())) for k, v in num_unc_all.items())
    str_unc_tup = tuple((k, tuple(v)) for k, v in str_unc_all.items())
    num_cod_tup = tuple((k, tuple(v.tolist())) for k, v in num_cod_all.items())
    str_cod_tup = tuple((k, tuple(v)) for k, v in str_cod_all.items())
    lvl_orders_tup = tuple((k, tuple(v)) for k, v in all_obs_levels_global.items())
    lvl_counts_tup = tuple((k, int(v)) for k, v in all_level_counts.items())
    display_tup = tuple((k, v) for k, v in display_map.items())
    coding_tup = tuple(coding_rows)
    global_lost_tup = tuple((k, tuple(v)) for k, v in levels_without_runs_global.items())

    # Fit every response independently (each in its own cached step!)
    states_by_dep: dict[str, dict[str, Any]] = {}
    for dep in dependents:
        y_tup = tuple(None if not math.isfinite(v) else float(v) for v in dep_all[dep])
        st = _fit_single_response_step(
            dep_tok=dep,
            design_type=design_type,
            y_full=y_tup,
            num_uncoded_full=num_unc_tup,
            str_uncoded_full=str_unc_tup,
            num_coded_full=num_cod_tup,
            str_coded_full=str_cod_tup,
            all_level_orders=lvl_orders_tup,
            all_level_counts=lvl_counts_tup,
            continuous_toks=tuple(continuous_toks),
            discrete_toks=tuple(discrete_toks),
            block_tok=block_tok,
            covariate_toks=tuple(covariate_toks),
            display_items=display_tup,
            coding_rows=coding_tup,
            original_run_order=tuple(original_run_order),
            runs_missing_predictors=runs_missing_preds,
            levels_without_runs_global=global_lost_tup,
            highest_order=bool(opts.highest_order),
            order_val=int(opts.order),
            rsm_predefined_model=bool(opts.rsm_predefined_model),
            rsm_predefined_terms=str(opts.rsm_predefined_terms or "fullQuadratic"),
            manual_model_terms=tuple(manual_terms),
            manual_squared_terms=tuple(manual_squared),
            stepwise_method=stepwise_method,
            ss_type_req=str(opts.sum_of_squares_type or "type3"),
        )
        if st.get("stepwise_error"):
            report.callout(
                "doe_stepwise_error",
                st["stepwise_error"],
                level="error",
                title="Error",
            )
            return report
        states_by_dep[dep] = st

    # Render each response section
    coded_disp = bool(opts.code_factors)
    show_alias = bool(opts.table_alias)
    show_ci = bool(opts.table_coefficients_ci)
    ci_level = coerce_ci(opts.table_coefficients_ci_level, 0.95)
    ci_pct = f"{100.0 * ci_level:g}"

    for dep in dependents:
        dep_disp = display_map[dep]
        dep_slug = slug(dep_disp)
        st = states_by_dep[dep]
        sub = jasp.Report()

        if st.get("error"):
            sub._upsert(_error_table_node(f"{dep_slug}_summary", "Model Summary", st["error"]))
            report.section(slug(f"response_{dep_disp}"), dep_disp, sub.to_document().nodes)
            continue

        coef_block = st["coef_cod"] if coded_disp else st["coef_unc"]
        fit_unc: _LinearFit = st["fit_unc"]
        fit_cod: _LinearFit = st["fit_cod"]
        alias_legend = _alias_legend(st["factor_aliases"], display_map)

        # 1. Model Summary table
        sum_notes: list[str] = []
        if st["removed_terms"]:
            parts = [
                f"{rt} (aliased with {rp})" if rp else rt
                for rt, rp in zip(st["removed_terms"], st["removed_partners"])
            ]
            sum_notes.append(
                f"The following aliased terms were removed; their effects are assumed to be zero: {', '.join(parts)}."
            )
        if coef_block["not_estimated_terms"]:
            sum_notes.append(
                f"The following terms are aliased and were not estimated: {', '.join(coef_block['not_estimated_terms'])}."
            )
        if coef_block["partially_aliased_terms"]:
            sum_notes.append(
                f"Some contrasts of the following terms are aliased and were not estimated: {', '.join(coef_block['partially_aliased_terms'])}."
            )
        n_mp = st["runs_left_out"]["predictors"]
        n_mr = st["runs_left_out"]["response"]
        if n_mp > 0:
            s_pl = "run" if n_mp == 1 else "runs"
            v_pl = "was" if n_mp == 1 else "were"
            sum_notes.append(
                f"{n_mp} {s_pl} with a missing value of a predictor, block or covariate {v_pl} left out of the analysis of all responses."
            )
        if n_mr > 0:
            s_pl = "run" if n_mr == 1 else "runs"
            v_pl = "was" if n_mr == 1 else "were"
            sum_notes.append(
                f"{n_mr} {s_pl} with a missing value of {dep_disp} {v_pl} left out of the analysis of this response."
            )

        sub.table(
            f"{dep_slug}_summary",
            "Model Summary",
            columns=[
                jasp.TableColumn(key="s", label="S", type="number"),
                jasp.TableColumn(key="rsq", label="R\u00B2", type="number"),
                jasp.TableColumn(key="adjrsq", label="Adjusted R\u00B2", type="number"),
                jasp.TableColumn(key="predrsq", label="Predictive R\u00B2", type="number"),
            ],
            rows=[st["summary"]],
            footnotes=_make_footnotes(sum_notes, f"{dep_slug}_sum"),
        )

        # 2. ANOVA table
        anova_info = st["anova"]
        anova_notes: list[str] = []
        if anova_info["saturated"]:
            ss_note = "Type I (sequential) sums of squares, whatever type is selected: the model has no degrees of freedom for error, so there are no F-tests."
        elif anova_info["ss_fallback"]:
            ss_note = "Type II sums of squares instead of the selected Type III: Type III sums of squares are not available when some coefficients are aliased."
        else:
            ss_note = {
                "type1": "Type I sums of squares.",
                "type2": "Type II sums of squares.",
                "type3": "Type III sums of squares.",
            }.get(anova_info["ss_type"], "Type III sums of squares.")
        anova_notes.append(f"{ss_note} ANOVA tests use coded units.")
        if st["factorial_cont_gt2"]:
            anova_notes.append("Center-point curvature is not modeled automatically.")
        if st["omitted_vars"] and anova_info["has_pure_error"]:
            anova_notes.append(f"Pure error assumes that omitted predictors ({', '.join(st['omitted_vars'])}) have no effect.")

        sub.table(
            f"{dep_slug}_anova",
            "Analysis of Variance",
            columns=[
                jasp.TableColumn(key="terms", label="Source", type="string"),
                jasp.TableColumn(key="adjss", label="Sum of squares", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="adjms", label="Mean square", type="number"),
                jasp.TableColumn(key="fval", label="F", type="number"),
                jasp.TableColumn(key="pval", label="p", type="pvalue"),
            ],
            rows=anova_info["rows"],
            footnotes=_make_footnotes(anova_notes, f"{dep_slug}_anova"),
        )

        # 3. Factor Coding table (only for non-identity coding)
        non_id_coding = [
            {"factor": display_map.get(tok, tok), "low": lo_s, "high": hi_s}
            for tok, lo_s, hi_s in coding_rows
            if lo_s != "-1" or hi_s != "1"
        ]
        if non_id_coding:
            sub.table(
                f"{dep_slug}_coding",
                "Factor Coding",
                columns=[
                    jasp.TableColumn(key="factor", label="Factor", type="string"),
                    jasp.TableColumn(key="low", label="Low (\u22121)", type="string"),
                    jasp.TableColumn(key="high", label="High (+1)", type="string"),
                ],
                rows=non_id_coding,
            )

        # 4. Coefficients table
        coef_title = "Coded Coefficients" if coded_disp else "Uncoded Coefficients"
        c_cols: list[jasp.TableColumn] = []
        if show_alias:
            c_cols.append(jasp.TableColumn(key="alias", label="Alias", type="string"))
        c_cols.append(jasp.TableColumn(key="terms", label="Term", type="string"))
        c_cols.append(jasp.TableColumn(key="effects", label="Effect", type="number"))
        if show_ci:
            c_cols.append(jasp.TableColumn(key="effectsLower", label="Lower", type="number", overtitle=f"{ci_pct}% CI for effect"))
            c_cols.append(jasp.TableColumn(key="effectsUpper", label="Upper", type="number", overtitle=f"{ci_pct}% CI for effect"))
        c_cols.append(jasp.TableColumn(key="coef", label="Coefficient", type="number"))
        if show_ci:
            c_cols.append(jasp.TableColumn(key="coefLower", label="Lower", type="number", overtitle=f"{ci_pct}% CI for coefficient"))
            c_cols.append(jasp.TableColumn(key="coefUpper", label="Upper", type="number", overtitle=f"{ci_pct}% CI for coefficient"))
        c_cols.extend(
            [
                jasp.TableColumn(key="se", label="Standard error", type="number"),
                jasp.TableColumn(key="tval", label="t", type="number"),
                jasp.TableColumn(key="pval", label="p", type="pvalue"),
                jasp.TableColumn(key="vif", label="VIF", type="number"),
            ]
        )

        t_crit_coef = (
            float(stats.t.ppf((1.0 + ci_level) / 2.0, df=coef_block["df_resid"]))
            if (show_ci and coef_block["df_resid"] > 0)
            else None
        )
        t_crit_eff = (
            float(stats.t.ppf((1.0 + ci_level) / 2.0, df=coef_block["eff_df"]))
            if (show_ci and coef_block["eff_df"] > 0)
            else None
        )

        c_rows: list[dict[str, Any]] = []
        for r in coef_block["rows"]:
            row_out: dict[str, Any] = {
                "terms": r["terms"],
                "effects": r["effects"],
                "coef": r["coef"],
                "se": r["se"],
                "tval": r["tval"],
                "pval": r["pval"],
                "vif": r["vif"],
            }
            if show_alias:
                row_out["alias"] = r["alias"]
            if show_ci:
                if t_crit_eff is not None and r["effects"] is not None and r["effectsSe"] is not None:
                    row_out["effectsLower"] = safe_float(r["effects"] - t_crit_eff * r["effectsSe"])
                    row_out["effectsUpper"] = safe_float(r["effects"] + t_crit_eff * r["effectsSe"])
                else:
                    row_out["effectsLower"] = None
                    row_out["effectsUpper"] = None
                if t_crit_coef is not None and r["coef"] is not None and r["se"] is not None:
                    row_out["coefLower"] = safe_float(r["coef"] - t_crit_coef * r["se"])
                    row_out["coefUpper"] = safe_float(r["coef"] + t_crit_coef * r["se"])
                else:
                    row_out["coefLower"] = None
                    row_out["coefUpper"] = None
            c_rows.append(row_out)

        c_notes: list[str] = []
        if coded_disp:
            eff_note = "Effect = 2 \u00D7 coefficient: the change in the response when a term goes from its \u22121 to its +1 setting."
        else:
            eff_note = (
                "Effect = 2 \u00D7 coefficient with continuous predictors in coded (\u22121/+1) units. "
                "For discrete predictors the sign follows the level shown in the Discrete Predictor Levels table, "
                "which has contrast +1; the other level has contrast \u22121."
            )
        c_notes.append(
            f"{eff_note} Not shown for squared terms, discrete predictors with more than two levels, blocks, and covariates."
            + ("" if coded_disp else " SE, t and p refer to the uncoded coefficients.")
        )
        if st["levels_without_runs"]:
            lv_txt = "; ".join(
                f"{display_map.get(k, k)} ({', '.join(vs)})" for k, vs in st["levels_without_runs"].items()
            )
            c_notes.append(f"Levels without runs are left out of the model: {lv_txt}.")
        if show_alias and alias_legend:
            c_notes.append(alias_legend)
        if show_ci and coef_block["df_resid"] == 0:
            c_notes.append("Confidence intervals cannot be calculated: the model has no degrees of freedom for error.")
        if not coef_block["all_unique"]:
            c_notes.append(
                "Some contrasts of the model are aliased. Values left empty depend on which aliased contrasts "
                "are left out (e.g., on the order of the factor levels), so they are not shown."
            )
        if coef_block["effects_other_model"]:
            c_notes.append(
                "Effects are not shown: coding the continuous predictors changes this model "
                "(e.g., an interaction or squared term without its main effects)."
            )
        if coef_block["has_aliased"] and any(r["vif"] is not None for r in coef_block["rows"]):
            c_notes.append("VIF is calculated without the aliased coefficients.")

        sub.table(
            f"{dep_slug}_coefficients",
            coef_title,
            columns=c_cols,
            rows=c_rows,
            footnotes=_make_footnotes(c_notes, f"{dep_slug}_coef"),
        )

        # 5. Discrete Predictor Levels legend table
        if discrete_toks and (not coded_disp or len(coef_block["legend"]) > 0):
            leg_rows = [
                {
                    "factorName": lr["factorNameAliased"] if show_alias else lr["factorName"],
                    "factorLevel": lr["factorLevel"],
                }
                for lr in coef_block["legend"]
            ]
            sub.table(
                f"{dep_slug}_discrete_levels",
                "Discrete Predictor Levels",
                columns=[
                    jasp.TableColumn(key="factorName", label="Name", type="string"),
                    jasp.TableColumn(key="factorLevel", label="Level", type="string"),
                ],
                rows=leg_rows,
            )

        # 6. Regression Equation table
        if opts.table_equation:
            eq_title = f"Regression equation in {'Coded' if coded_disp else 'Uncoded'} Units"
            eq_notes: list[str] = []
            eq_rows: list[dict[str, str]] = []
            if not coef_block["all_unique"]:
                eq_notes.append(
                    "Not shown: some contrasts of the model are aliased, so the coefficients of the equation "
                    "are not unique (see the coefficients table)."
                )
            else:
                eq_str = coef_block["equation_aliased"] if show_alias else coef_block["equation_plain"]
                if eq_str:
                    eq_rows.append({"formula": eq_str})
                if show_alias and alias_legend:
                    eq_notes.append(alias_legend)
            sub.table(
                f"{dep_slug}_equation",
                eq_title,
                columns=[jasp.TableColumn(key="formula", label="", type="string")],
                rows=eq_rows,
                footnotes=_make_footnotes(eq_notes, f"{dep_slug}_eq"),
            )

        # 7. Stepwise Results table
        if st["stepwise"] is not None:
            sw = st["stepwise"]
            sw_notes = ["AIC selection in coded units. Tests and intervals do not account for model selection."]
            if sw["excludedVars"]:
                noun = "covariate was" if len(sw["excludedVars"]) == 1 else "covariates were"
                sw_notes.append(f"The following {noun} considered but not included: {', '.join(sw['excludedVars'])}.")
            if sw["forcedMainEffects"]:
                n_fm = len(sw["forcedMainEffects"])
                if n_fm == 1:
                    sw_notes.append(
                        f"The main effect {sw['forcedMainEffects'][0]} was retained to respect marginality (its squared term is in the model)."
                    )
                else:
                    sw_notes.append(
                        f"The main effects {', '.join(sw['forcedMainEffects'])} were retained to respect marginality (their squared terms are in the model)."
                    )
            sub.table(
                f"{dep_slug}_stepwise",
                "Stepwise results",
                columns=[
                    jasp.TableColumn(key="stepNr", label="Step", type="string"),
                    jasp.TableColumn(key="AIC", label="AIC", type="number"),
                    jasp.TableColumn(key="formula", label="Formula", type="string"),
                ],
                rows=sw["steps"],
                footnotes=_make_footnotes(sw_notes, f"{dep_slug}_sw"),
            )

        # 8. Effects Plots (Pareto & Normal Probability Plot of Effects)
        eff_items = st["eff_plot_items"]
        is_sat = fit_cod.df_resid == 0
        eff_caption = alias_legend if (show_alias and alias_legend) else None

        if opts.plot_pareto:
            p_title = (
                "Pareto Chart of Effects (Lenth screening, \u03B1 = .05)"
                if is_sat
                else "Pareto Chart of Standardized Effects (\u03B1 = .05)"
            )
            if not eff_items:
                msg = (
                    "There are no effects to plot."
                    if st["coef_cod"]["all_unique"]
                    else "No effects to plot: some contrasts of the model are aliased, so no effect has a unique estimate."
                )
                sub._upsert(_error_plot_node(f"{dep_slug}_pareto", p_title, msg))
            elif is_sat:
                lenth = st["lenth_res"]
                if isinstance(lenth, str) or lenth is None:
                    sub._upsert(_error_plot_node(f"{dep_slug}_pareto", p_title, str(lenth or "Cannot compute Lenth screening.")))
                else:
                    lbls = [it["alias"] if show_alias else it["term"] for it in eff_items]
                    vals = [float(it["value"]) for it in eff_items]
                    chart = _build_pareto_effects_chart(lbls, vals, lenth["me"], f"ME = {lenth['me']:.4g}", "Effect")
                    sub.plot(f"{dep_slug}_pareto", p_title, chart, caption=eff_caption, width=560, height=380)
            else:
                crit_t = float(stats.t.ppf(0.975, df=fit_cod.df_resid))
                valid_e = [it for it in eff_items if it["value"] is not None]
                lbls = [it["alias"] if show_alias else it["term"] for it in valid_e]
                vals = [float(it["value"]) for it in valid_e]
                chart = _build_pareto_effects_chart(lbls, vals, crit_t, f"t = {crit_t:.2f}", "Standardized Effect")
                sub.plot(f"{dep_slug}_pareto", p_title, chart, caption=eff_caption, width=560, height=380)

        if opts.normal_effects_plot:
            n_title = (
                "Normal Plot of Effects (Lenth screening, \u03B1 = .05)"
                if is_sat
                else "Normal Plot of Standardized Effects (\u03B1 = .05)"
            )
            if not eff_items:
                msg = (
                    "There are no effects to plot."
                    if st["coef_cod"]["all_unique"]
                    else "No effects to plot: some contrasts of the model are aliased, so no effect has a unique estimate."
                )
                sub._upsert(_error_plot_node(f"{dep_slug}_normal_effects", n_title, msg))
            elif is_sat:
                lenth = st["lenth_res"]
                if isinstance(lenth, str) or lenth is None:
                    sub._upsert(_error_plot_node(f"{dep_slug}_normal_effects", n_title, str(lenth or "Cannot compute Lenth screening.")))
                else:
                    lbls = [it["alias"] if show_alias else it["term"] for it in eff_items]
                    vals = [float(it["value"]) for it in eff_items]
                    sigs = [abs(v) > lenth["me"] for v in vals]
                    chart = _build_normal_effects_chart(lbls, vals, sigs, lenth["pse"], "Effect")
                    sub.plot(f"{dep_slug}_normal_effects", n_title, chart, caption=eff_caption, width=560, height=440)
            else:
                valid_e = [it for it in eff_items if it["value"] is not None]
                lbls = [it["alias"] if show_alias else it["term"] for it in valid_e]
                vals = [float(it["value"]) for it in valid_e]
                sigs = [(it["pval"] is not None and it["pval"] < 0.05) for it in valid_e]
                chart = _build_normal_effects_chart(lbls, vals, sigs, 1.0, "Standardized Effect")
                sub.plot(f"{dep_slug}_normal_effects", n_title, chart, caption=eff_caption, width=560, height=440)

        # 9. Residual Plots (individual + 4-in-1 matrix)
        resid_arr = fit_unc.residuals
        fitted_arr = fit_unc.fitted
        bw_type = opts.histogram_bin_width_type or "sturges"
        bw_manual = max(3, int(round(opts.histogram_manual_number_of_bins)))

        if opts.plot_norm:
            sub.plot(
                f"{dep_slug}_plot_norm",
                "Normal Probability Plot of Residuals",
                _build_residual_qq_chart(resid_arr, width=460, height=360),
                width=480,
                height=380,
            )
        if opts.plot_hist:
            sub.plot(
                f"{dep_slug}_plot_hist",
                "Histogram of Residuals",
                _build_residual_hist_chart(resid_arr, bw_type, bw_manual, width=460, height=360),
                width=480,
                height=380,
            )
        if opts.plot_fitted:
            sub.plot(
                f"{dep_slug}_plot_fitted",
                "Residuals versus Fitted Values",
                _build_residual_vs_fitted_chart(fitted_arr, resid_arr, width=460, height=360),
                width=480,
                height=380,
            )
        if opts.plot_run_order:
            sub.plot(
                f"{dep_slug}_plot_run_order",
                "Residuals versus Run Order",
                _build_residual_vs_order_chart(st["run_order"], resid_arr, width=460, height=360),
                width=480,
                height=380,
            )
        if opts.four_in_one_residual_plot:
            p_tl = _build_residual_vs_order_chart(st["run_order"], resid_arr, width=280, height=220).properties(title="Residuals vs. Run Order")
            p_tr = _build_residual_hist_chart(resid_arr, bw_type, bw_manual, width=280, height=220).properties(title="Histogram of Residuals")
            p_bl = _build_residual_vs_fitted_chart(fitted_arr, resid_arr, width=280, height=220).properties(title="Residuals vs. Fitted")
            p_br = _build_residual_qq_chart(resid_arr, width=280, height=220).properties(title="Normal Probability Plot")
            mat_chart = (
                alt.vconcat(alt.hconcat(p_tl, p_tr), alt.hconcat(p_bl, p_br))
                .resolve_scale(x="independent", y="independent")
            )
            sub.plot(f"{dep_slug}_four_in_one", "Matrix residual plot", mat_chart, width=680, height=540)

        # 10. Contour / Surface Plots
        if opts.contour_surface_plot:
            cs_type = opts.contour_surface_plot_type or "contourPlot"
            cs_vars = coerce_str_list(opts.contour_surface_plot_variables)
            n_div = max(2, min(10, int(opts.contour_surface_plot_response_division)))
            cs_title_prefix = "Contour plot" if cs_type == "contourPlot" else "Surface plot"
            cs_container_title = "Contour plots" if cs_type == "contourPlot" else "Surface plots"
            cs_sub = jasp.Report()

            if len(cs_vars) < 2:
                cs_sub.callout(
                    f"{dep_slug}_cs_info",
                    "Select at least two continuous factors to create contour or surface plots.",
                    level="info",
                    title=cs_title_prefix,
                )
            else:
                model_vars_set = set(st["model_vars"])
                pairs = list(itertools.combinations(cs_vars, 2))
                for p_idx, (v1, v2) in enumerate(pairs):
                    v1_d, v2_d = display_map.get(v1, v1), display_map.get(v2, v2)
                    plot_title = f"{cs_title_prefix} of {dep_disp} vs {v1_d} and {v2_d}"
                    pid = slug(f"{dep_slug}_cs_{p_idx}_{v1_d}_{v2_d}")
                    missing_v = [display_map.get(v, v) for v in (v1, v2) if v not in model_vars_set]
                    if missing_v:
                        cs_sub._upsert(
                            _error_plot_node(
                                pid,
                                plot_title,
                                f"Could not plot because the following selected variable(s) were not included in the final model: {', '.join(missing_v)}. They might have been removed during model selection.",
                            )
                        )
                        continue
                    grid_res = _compute_contour_grid_step(
                        st,
                        v1,
                        v2,
                        block_tok,
                        tuple(covariate_toks),
                        tuple(discrete_toks),
                        n_grid=35,
                    )
                    if not grid_res["estimable"]:
                        cs_sub._upsert(
                            _error_plot_node(
                                pid,
                                plot_title,
                                "Could not plot: some contrasts of the model are aliased, so the data cannot estimate the predicted response over this plot (averaged over the levels of the discrete predictors).",
                            )
                        )
                        continue
                    x1_grid = grid_res["x1"]
                    x2_grid = grid_res["x2"]
                    z_mat = grid_res["z"]

                    held_cont = [
                        f"{display_map.get(v, v)} = {st['cont_means'][v]:.3g}"
                        for v in list(continuous_toks) + list(covariate_toks)
                        if v in model_vars_set and v not in (v1, v2) and v in st["cont_means"]
                    ]
                    slice_sub = f"Slice at: {', '.join(held_cont)}" if held_cont else ""
                    if cs_type == "contourPlot":
                        chart = _build_contour_chart(x1_grid, x2_grid, z_mat, v1_d, v2_d, dep_disp, n_div, subtitle=slice_sub)
                    else:
                        chart = _build_surface_3d_chart(
                            x1_grid,
                            x2_grid,
                            z_mat,
                            v1_d,
                            v2_d,
                            dep_disp,
                            n_div,
                            theta_deg=float(opts.surface_plot_horizontal_rotation),
                            phi_deg=float(opts.surface_plot_vertical_rotation),
                            subtitle=slice_sub,
                        )
                    cs_sub.plot(pid, plot_title, chart, width=520, height=420)

                # Slice note if any held continuous or averaged discrete factors
                held_any = [
                    v for v in list(continuous_toks) + list(covariate_toks)
                    if v in model_vars_set and (len(cs_vars) > 2 or v not in cs_vars)
                ]
                disc_in_model = [
                    display_map.get(v, v) for v in list(discrete_toks) + ([block_tok] if block_tok else [])
                    if v and v in model_vars_set
                ]
                slice_notes: list[str] = []
                if held_any:
                    slice_notes.append(
                        'Continuous predictors that are not on the axes of a plot are held at their mean (see "Slice at" in the plot).'
                    )
                if disc_in_model:
                    slice_notes.append(
                        f"The prediction is averaged over the levels of the discrete factors and blocks ({', '.join(disc_in_model)})."
                    )
                if slice_notes:
                    cs_sub.text(f"{dep_slug}_cs_slice_note", " ".join(slice_notes))

            sub.section(slug(f"{dep_slug}_contour_surface"), cs_container_title, cs_sub.to_document().nodes)

        # 11. Factorial Plots (Main Effects & Interaction Plots)
        if opts.main_effects_plot or opts.interaction_plot:
            fac_sub = jasp.Report()
            ci_req = (opts.main_effects_plot and opts.main_effects_plot_ci) or (
                opts.interaction_plot and opts.interaction_plot_ci
            )
            if ci_req and fit_unc.df_resid == 0:
                fac_sub.text(
                    f"{dep_slug}_fac_ci_note",
                    "Confidence intervals cannot be calculated: the model has no degrees of freedom for error.",
                )

            model_vars_set = set(st["model_vars"])
            plot_factors = [
                tok
                for tok in list(discrete_toks) + list(continuous_toks)
                if tok in model_vars_set
                and (
                    (tok in st["num_unc"] and len(np.unique(st["num_unc"][tok])) > 1)
                    or (tok in st["obs_levels"] and len(st["obs_levels"][tok]) > 1)
                )
            ]
            coding_dict = {tok: (lo_s, hi_s) for tok, lo_s, hi_s in coding_rows}

            if opts.main_effects_plot:
                me_sub = jasp.Report()
                me_ci = bool(opts.main_effects_plot_ci) and fit_unc.df_resid > 0
                me_lvl = coerce_ci(opts.main_effects_plot_ci_level, 0.95)
                if not plot_factors:
                    me_sub._upsert(
                        _error_plot_node(
                            f"{dep_slug}_me_empty",
                            "Main Effects",
                            "Main effects plot requires at least one design factor with two or more levels in the fitted model.",
                        )
                    )
                else:
                    for idx_f, tok in enumerate(plot_factors):
                        f_disp = display_map.get(tok, tok)
                        pid = slug(f"{dep_slug}_me_{idx_f}_{f_disp}")
                        is_cont = tok in continuous_toks
                        rows_p: list[dict[str, Any]] = []
                        if is_cont:
                            xs_f = st["num_unc"][tok]
                            grid_x = np.linspace(float(np.min(xs_f)), float(np.max(xs_f)), 51)
                            if fit_unc.rank < fit_unc.X.shape[1]:
                                grid_x = np.unique(np.concatenate([grid_x, xs_f]))
                            for xv in grid_x:
                                pr = _predict_with_intervals(
                                    fit_unc, {tok: float(xv)}, st["cont_means"], block_tok or None, covariate_toks, discrete_toks, me_lvl
                                )
                                if pr["estimable"] and pr["fit"] is not None:
                                    rows_p.append({"x": float(xv), "y": pr["fit"], "lower": pr["ciLower"], "upper": pr["ciUpper"]})
                            x_ord = None
                        else:
                            lvls = st["obs_levels"][tok]
                            for lv in lvls:
                                pr = _predict_with_intervals(
                                    fit_unc, {tok: lv}, st["cont_means"], block_tok or None, covariate_toks, discrete_toks, me_lvl
                                )
                                if pr["estimable"] and pr["fit"] is not None:
                                    rows_p.append({"x": lv, "y": pr["fit"], "lower": pr["ciLower"], "upper": pr["ciUpper"]})
                            x_ord = lvls

                        if not rows_p:
                            me_sub._upsert(
                                _error_plot_node(pid, f"Main Effect: {f_disp}", "No marginal means are estimable for this plot in the fitted design.")
                            )
                        else:
                            chart = _build_factorial_effect_chart(rows_p, f_disp, dep_disp, is_cont, None, None, x_ord, me_ci)
                            me_sub.plot(pid, f"Main Effect: {f_disp}", chart, width=460, height=340)
                fac_sub.section(slug(f"{dep_slug}_main_effects"), "Main Effects", me_sub.to_document().nodes)

            if opts.interaction_plot:
                int_sub = jasp.Report()
                int_ci = bool(opts.interaction_plot_ci) and fit_unc.df_resid > 0
                int_lvl = coerce_ci(opts.interaction_plot_ci_level, 0.95)
                raw_pairs = list(itertools.combinations(plot_factors, 2))
                ordered_pairs = [
                    (b, a) if (a not in continuous_toks and b in continuous_toks) else (a, b)
                    for a, b in raw_pairs
                ]
                if not ordered_pairs:
                    int_sub._upsert(
                        _error_plot_node(
                            f"{dep_slug}_int_empty",
                            "Interaction Effects",
                            "Interaction plot requires at least two design factors with two or more levels in the fitted model.",
                        )
                    )
                else:
                    for idx_p, (t1, t2) in enumerate(ordered_pairs):
                        d1, d2 = display_map.get(t1, t1), display_map.get(t2, t2)
                        pid = slug(f"{dep_slug}_int_{idx_p}_{d1}_x_{d2}")
                        is_cont1 = t1 in continuous_toks
                        is_cont2 = t2 in continuous_toks

                        if is_cont2:
                            lo_s, hi_s = coding_dict.get(t2, (f"{float(np.min(st['num_unc'][t2])):g}", f"{float(np.max(st['num_unc'][t2])):g}"))
                            lo_f, hi_f = float(lo_s), float(hi_s)
                            g_vals = [lo_f, hi_f]
                            g_labels = [f"Low ({_format_coef_eq(lo_f)})", f"High ({_format_coef_eq(hi_f)})"]
                        else:
                            g_vals = list(st["obs_levels"][t2])
                            g_labels = list(g_vals)

                        rows_p = []
                        if is_cont1:
                            xs_f = st["num_unc"][t1]
                            grid_x = np.linspace(float(np.min(xs_f)), float(np.max(xs_f)), 51)
                            if fit_unc.rank < fit_unc.X.shape[1]:
                                grid_x = np.unique(np.concatenate([grid_x, xs_f]))
                            for gv, gl in zip(g_vals, g_labels):
                                for xv in grid_x:
                                    pr = _predict_with_intervals(
                                        fit_unc, {t1: float(xv), t2: gv}, st["cont_means"], block_tok or None, covariate_toks, discrete_toks, int_lvl
                                    )
                                    if pr["estimable"] and pr["fit"] is not None:
                                        rows_p.append({"x": float(xv), "y": pr["fit"], "group": gl, "lower": pr["ciLower"], "upper": pr["ciUpper"]})
                            x_ord = None
                        else:
                            lvls1 = st["obs_levels"][t1]
                            for gv, gl in zip(g_vals, g_labels):
                                for lv in lvls1:
                                    pr = _predict_with_intervals(
                                        fit_unc, {t1: lv, t2: gv}, st["cont_means"], block_tok or None, covariate_toks, discrete_toks, int_lvl
                                    )
                                    if pr["estimable"] and pr["fit"] is not None:
                                        rows_p.append({"x": lv, "y": pr["fit"], "group": gl, "lower": pr["ciLower"], "upper": pr["ciUpper"]})
                            x_ord = lvls1

                        if not rows_p:
                            int_sub._upsert(
                                _error_plot_node(pid, f"Interaction: {d1} x {d2}", "No marginal means are estimable for this plot in the fitted design.")
                            )
                        else:
                            chart = _build_factorial_effect_chart(rows_p, d1, dep_disp, is_cont1, d2, g_labels, x_ord, int_ci, width=500, height=350)
                            int_sub.plot(pid, f"Interaction: {d1} x {d2}", chart, width=520, height=370)
                fac_sub.section(slug(f"{dep_slug}_interaction_effects"), "Interaction Effects", int_sub.to_document().nodes)

            sub.section(slug(f"{dep_slug}_factorial_plots"), "Factorial Plots", fac_sub.to_document().nodes)

        report.section(slug(f"response_{dep_disp}"), dep_disp, sub.to_document().nodes)

    # -----------------------------------------------------------------------
    # Response Optimizer (Derringer & Suich 1980)
    # -----------------------------------------------------------------------
    raw_ro_rows = _parse_optimizer_settings(opts.responses_response_optimizer)
    # Match variable against tokens or decoded names
    disp_to_tok = {display_map[d]: d for d in dependents}
    ro_rows: list[dict[str, Any]] = []
    for row in raw_ro_rows:
        v = row["variable"]
        tok = v if v in states_by_dep else disp_to_tok.get(v)
        if tok is not None:
            r_copy = dict(row)
            r_copy["variable"] = tok
            ro_rows.append(r_copy)

    if not ro_rows:
        return report

    # Check if any selected optimizer response failed to fit
    failed_ro = [display_map[r["variable"]] for r in ro_rows if states_by_dep[r["variable"]].get("error")]
    if failed_ro:
        noun = "response" if len(failed_ro) == 1 else "responses"
        pron = "its" if len(failed_ro) == 1 else "their"
        report._upsert(
            _error_table_node(
                "ro_settings",
                "Response Optimizer Settings",
                f"The response optimizer cannot be used because the {noun} {', '.join(failed_ro)} could not be analysed, see {pron} output.",
            )
        )
        return report

    # Resolve bounds & targets (auto from data vs manual)
    manual_bounds = bool(opts.response_optimizer_manual_bounds)
    manual_target = bool(opts.response_optimizer_manual_target)
    resolved_ro: list[dict[str, Any]] = []
    resp_ranges: dict[str, float] = {}
    settings_errors: list[str] = []
    outside_notes: list[str] = []

    for r in ro_rows:
        tok = r["variable"]
        disp = display_map[tok]
        y_obs = dep_all[tok]
        y_obs = y_obs[np.isfinite(y_obs)]
        y_min, y_max = float(np.min(y_obs)), float(np.max(y_obs))
        resp_ranges[tok] = (y_max - y_min) if (y_max > y_min) else 1.0
        goal = r["goal"]

        lb_v = float(r["lb"]) if manual_bounds else y_min
        ub_v = float(r["ub"]) if manual_bounds else y_max
        if manual_target or goal == "target":
            t_v = float(r["target"])
        else:
            t_v = y_max if goal == "maximize" else y_min

        eff_lb: float | None = None if goal == "minimize" else lb_v
        eff_ub: float | None = None if goal == "maximize" else ub_v

        if goal == "maximize" and eff_lb is not None and eff_lb > t_v:
            settings_errors.append(f"{disp}: the lower bound ({_format_opt_val(eff_lb)}) is above the target ({_format_opt_val(t_v)}).")
        elif goal == "minimize" and eff_ub is not None and t_v > eff_ub:
            settings_errors.append(f"{disp}: the target ({_format_opt_val(t_v)}) is above the upper bound ({_format_opt_val(eff_ub)}).")
        elif goal == "target" and eff_lb is not None and eff_ub is not None:
            if eff_lb > eff_ub:
                settings_errors.append(f"{disp}: the lower bound ({_format_opt_val(eff_lb)}) is above the upper bound ({_format_opt_val(eff_ub)}).")
            elif manual_bounds and (t_v < eff_lb or t_v > eff_ub):
                settings_errors.append(
                    f"{disp}: the target ({_format_opt_val(t_v)}) is outside the bounds ({_format_opt_val(eff_lb)} to {_format_opt_val(eff_ub)})."
                )
            elif not manual_bounds and (t_v < eff_lb or t_v > eff_ub):
                outside_notes.append(
                    f"The target of {disp} is outside its observed range ({_format_opt_val(eff_lb)} to {_format_opt_val(eff_ub)}), "
                    "so predictions beyond that range have desirability 0. Set the bounds manually to allow them."
                )

        resolved_ro.append(
            {
                "variable": tok,
                "display": disp,
                "goal": goal,
                "lb": eff_lb,
                "target": t_v,
                "ub": eff_ub,
                "weight": float(r["weight"]),
                "importance": float(r["importance"]),
            }
        )

    from_data_bounds = not manual_bounds
    from_data_targets = (not manual_target) and any(r["goal"] != "target" for r in resolved_ro)

    if settings_errors:
        if from_data_bounds or from_data_targets:
            settings_errors.append("Bounds and targets that are not set manually are the observed minimum or maximum of the response.")
        report._upsert(_error_table_node("ro_settings", "Response Optimizer Settings", " ".join(settings_errors)))
        return report

    ro_settings_tup = tuple(
        (r["variable"], r["goal"], r["lb"], r["target"], r["ub"], r["weight"], r["importance"])
        for r in resolved_ro
    )
    opt_outcome = _optimize_responses_step(
        ro_settings_tup,
        tuple((r["variable"], states_by_dep[r["variable"]]) for r in resolved_ro),
        tuple(continuous_toks),
        tuple(discrete_toks),
        block_tok,
        tuple(covariate_toks),
        num_unc_tup,
        lvl_orders_tup,
        tuple((k, v) for k, v in resp_ranges.items()),
    )
    best_sol = opt_outcome["best"]
    search_failed = bool(opt_outcome["search_failed"])
    ro_deps = [r["variable"] for r in resolved_ro]
    all_preds_ro = list(continuous_toks) + list(discrete_toks)
    any_ro_aliased = any(states_by_dep[d]["fit_unc"].null_basis is not None for d in ro_deps)

    def _pred_notes(intervals: bool = False) -> list[str]:
        notes: list[str] = []
        if block_tok:
            notes.append(
                "Predictions are averaged over the blocks; the prediction interval excludes variation between blocks."
                if intervals
                else "Predictions are averaged over the blocks."
            )
        if covariate_toks:
            notes.append("Covariates are held at their mean.")
        for d in ro_deps:
            rem = states_by_dep[d]["removed_terms"]
            if rem:
                notes.append(
                    f"{display_map[d]}: predictions and optimization assume that the removed aliased terms ({', '.join(rem)}) have zero effects."
                )
        return notes

    # Optimizer Settings + Best Solution tables
    if opts.optimization_solution_table:
        s_notes: list[str] = []
        if from_data_bounds and from_data_targets:
            s_notes.append("The lower and upper bounds, and the targets of the goals maximize and minimize, are estimated from data.")
        elif from_data_bounds:
            s_notes.append("The lower and upper bounds are estimated from data.")
        elif from_data_targets:
            s_notes.append("The targets of the goals maximize and minimize are estimated from data.")
        s_notes.extend(outside_notes)

        report.table(
            "ro_settings",
            "Response Optimizer Settings",
            columns=[
                jasp.TableColumn(key="response", label="Response", type="string"),
                jasp.TableColumn(key="goal", label="Goal", type="string"),
                jasp.TableColumn(key="lb", label="Lower", type="number"),
                jasp.TableColumn(key="target", label="Target", type="number"),
                jasp.TableColumn(key="ub", label="Upper", type="number"),
                jasp.TableColumn(key="weight", label="Weight", type="number"),
                jasp.TableColumn(key="importance", label="Importance", type="number"),
            ],
            rows=[
                {
                    "response": r["display"],
                    "goal": r["goal"].capitalize(),
                    "lb": safe_float(r["lb"]),
                    "target": safe_float(r["target"]),
                    "ub": safe_float(r["ub"]),
                    "weight": safe_float(r["weight"]),
                    "importance": safe_float(r["importance"]),
                }
                for r in resolved_ro
            ],
            footnotes=_make_footnotes(s_notes, "ro_set"),
        )

        if best_sol is None:
            err_msg = (
                "Optimization did not converge. Check the response goals and bounds."
                if search_failed
                else "The response optimizer cannot be used with this model: some contrasts are aliased, and it found no setting at which the data can estimate the response."
            )
            report._upsert(_error_table_node("ro_solution", "Response Optimizer: Best Solution Found", err_msg))
        else:
            sol_cols: list[jasp.TableColumn] = [
                jasp.TableColumn(key="desi", label="Composite desirability", type="number")
            ]
            sol_row: dict[str, Any] = {"desi": safe_float(best_sol["desirability"])}
            for idx_p, pred in enumerate(all_preds_ro):
                pk = f"pred_{idx_p}"
                is_c = pred in continuous_toks
                sol_cols.append(jasp.TableColumn(key=pk, label=display_map[pred], type="number" if is_c else "string"))
                sol_row[pk] = safe_float(best_sol["parameters"][pred]) if is_c else str(best_sol["parameters"][pred])
            for idx_d, dep in enumerate(ro_deps):
                dk = f"fit_{idx_d}"
                sol_cols.append(jasp.TableColumn(key=dk, label=f"{display_map[dep]} fit", type="number"))
                sol_row[dk] = safe_float(best_sol["predictions"][dep])

            sol_notes: list[str] = []
            if len(continuous_toks) > 1:
                sol_notes.append("Search bounds use each factor's observed range; combinations may lie outside the sampled design region.")
            if search_failed:
                sol_notes.append("Some optimization runs failed; the best solution found is shown.")
            if best_sol["desirability"] <= 0.0:
                sol_notes.append("No acceptable setting was found. Very narrow feasible regions may be missed by the numerical search.")
            sol_notes.extend(_pred_notes(intervals=False))
            if any_ro_aliased:
                sol_notes.append(
                    "Some contrasts of the model are aliased, so the data cannot estimate the response at some settings. These settings are left out."
                )

            report.table(
                "ro_solution",
                "Response Optimizer: Best Solution Found",
                columns=sol_cols,
                rows=[sol_row],
                footnotes=_make_footnotes(sol_notes, "ro_sol"),
            )

    # Prediction & Confidence Intervals table at Best Solution
    opt_ci_lvl = coerce_ci(opts.optimization_intervals_level, 0.95)
    opt_ci_pct = f"{100.0 * opt_ci_lvl:g}"

    def _emit_prediction_table(target_rep: jasp.Report, tid: str, title: str, settings: dict[str, Any], extra_notes: Sequence[str] = ()) -> None:
        p_rows: list[dict[str, Any]] = []
        any_no_df = False
        any_non_est = False
        for dep in ro_deps:
            st = states_by_dep[dep]
            pr = _predict_with_intervals(
                st["fit_unc"], settings, st["cont_means"], block_tok or None, covariate_toks, discrete_toks, opt_ci_lvl
            )
            if not pr["estimable"]:
                any_non_est = True
            elif pr["se"] is None:
                any_no_df = True
            p_rows.append(
                {
                    "response": display_map[dep],
                    "fit": safe_float(pr["fit"]),
                    "se": safe_float(pr["se"]),
                    "ciLower": safe_float(pr["ciLower"]),
                    "ciUpper": safe_float(pr["ciUpper"]),
                    "piLower": safe_float(pr["piLower"]),
                    "piUpper": safe_float(pr["piUpper"]),
                }
            )
        notes = ["PI: prediction interval for a single new run."]
        if any_no_df:
            notes.append("Intervals cannot be calculated when the model has no degrees of freedom for error.")
        if any_non_est:
            notes.append("Not shown: the data cannot estimate the response at these settings, because some contrasts of the model are aliased.")
        notes.extend(_pred_notes(intervals=True))
        notes.extend(extra_notes)
        target_rep.table(
            tid,
            title,
            columns=[
                jasp.TableColumn(key="response", label="Response", type="string"),
                jasp.TableColumn(key="fit", label="Fit", type="number"),
                jasp.TableColumn(key="se", label="Standard error", type="number"),
                jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=f"{opt_ci_pct}% CI"),
                jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=f"{opt_ci_pct}% CI"),
                jasp.TableColumn(key="piLower", label="Lower", type="number", overtitle=f"{opt_ci_pct}% PI"),
                jasp.TableColumn(key="piUpper", label="Upper", type="number", overtitle=f"{opt_ci_pct}% PI"),
            ],
            rows=p_rows,
            footnotes=_make_footnotes(notes, f"{tid}_fn"),
        )

    if opts.optimization_intervals:
        if best_sol is None:
            err_msg = (
                "Optimization did not converge. Check the response goals and bounds."
                if search_failed
                else "The response optimizer cannot be used with this model: some contrasts are aliased, and it found no setting at which the data can estimate the response."
            )
            report._upsert(_error_table_node("ro_prediction", "Predicted Responses (Best Solution Found)", err_msg))
        else:
            extra = ["Some optimization runs failed; the best solution found is shown."] if (not opts.optimization_solution_table and search_failed) else []
            _emit_prediction_table(report, "ro_prediction", "Predicted Responses (Best Solution Found)", best_sol["parameters"], extra)

    # Optimization Plot (matrix of (n_resp + 1) x n_factors panels + summary table)
    if opts.optimization_plot:
        plot_sub = jasp.Report()
        use_custom = bool(opts.optimization_plot_custom_parameters)
        plot_settings: dict[str, Any] | None = None

        if use_custom:
            raw_cust = _parse_custom_opt_params(opts.optimization_plot_custom_parameter_values)
            resolved_cust: dict[str, str] = {}
            for pred in all_preds_ro:
                v_s = raw_cust.get(pred)
                if v_s is None:
                    v_s = raw_cust.get(display_map[pred], "")
                resolved_cust[pred] = v_s
            if any(v == "" for v in resolved_cust.values()):
                plot_sub.table(
                    "ro_plot_settings_note",
                    "Response Optimizer Settings",
                    columns=[jasp.TableColumn(key="response", label="Response", type="string")],
                    rows=[],
                    footnotes=_make_footnotes(
                        ["Enter values for all predictors to create an optimization Plot with manual input parameters."],
                        "ro_cust",
                    ),
                )
                report.section("ro_plot_section", "Optimization Plot", plot_sub.to_document().nodes)
                return report

            parsed_settings: dict[str, Any] = {}
            for d_tok in discrete_toks:
                val_s = resolved_cust[d_tok]
                allowed = all_obs_levels_global[d_tok]
                if val_s not in allowed:
                    plot_sub._upsert(
                        _error_plot_node(
                            "ro_plot_matrix",
                            "Summary Plot",
                            f"Enter plausible values for all discrete predictors. Value {val_s} is not a level of the discrete predictor {display_map[d_tok]}. Allowed values: {', '.join(allowed)}.",
                        )
                    )
                    report.section("ro_plot_section", "Optimization Plot", plot_sub.to_document().nodes)
                    return report
                parsed_settings[d_tok] = val_s
            for c_tok in continuous_toks:
                try:
                    fv = float(resolved_cust[c_tok])
                    if not math.isfinite(fv):
                        raise ValueError("non-finite")
                    parsed_settings[c_tok] = fv
                except ValueError:
                    plot_sub._upsert(
                        _error_plot_node(
                            "ro_plot_matrix",
                            "Summary Plot",
                            "Enter plausible values for all continuous predictors. Only numeric values are allowed.",
                        )
                    )
                    report.section("ro_plot_section", "Optimization Plot", plot_sub.to_document().nodes)
                    return report
            plot_settings = parsed_settings
        else:
            if best_sol is None:
                plot_sub._upsert(
                    _error_plot_node("ro_plot_matrix", "Summary Plot", "No valid optimal setting was found to plot.")
                )
                report.section("ro_plot_section", "Optimization Plot", plot_sub.to_document().nodes)
                return report
            plot_settings = dict(best_sol["parameters"])

        # Build matrix plot: rows = [Composite desirability] + ro_deps, cols = discrete + continuous
        plot_preds = list(discrete_toks) + list(continuous_toks)
        pred_type = opts.optimization_plot_prediction_type or "response"
        extrapolated = False

        def _eval_at(s_map: dict[str, Any]) -> tuple[float | None, dict[str, float | None], dict[str, float | None]]:
            preds_out: dict[str, float | None] = {}
            ind_out: dict[str, float | None] = {}
            valid_preds: dict[str, float] = {}
            for cfg in resolved_ro:
                dep_k = cfg["variable"]
                st_k = states_by_dep[dep_k]
                fit_u: _LinearFit = st_k["fit_unc"]
                x0, est = _prediction_row_for_settings(
                    fit_u, s_map, st_k["cont_means"], block_tok or None, covariate_toks, discrete_toks
                )
                if not est:
                    preds_out[dep_k] = None
                    ind_out[dep_k] = None
                else:
                    kept_u = ~fit_u.aliased
                    pv = float(x0[0, kept_u] @ fit_u.coefs[kept_u])
                    preds_out[dep_k] = pv
                    valid_preds[dep_k] = pv
                    ind_out[dep_k] = float(np.clip(_derringer_suich_desirability({dep_k: pv}, [cfg]), 0.0, 1.0))
            if len(valid_preds) == len(resolved_ro):
                comp = float(np.clip(_derringer_suich_desirability(valid_preds, resolved_ro), 0.0, 1.0))
            else:
                comp = None
            return comp, preds_out, ind_out

        # Evaluate curves along each factor column once
        col_curves: dict[str, list[dict[str, Any]]] = {}
        cur_comp, cur_preds, cur_inds = _eval_at(plot_settings)
        for p_tok in plot_preds:
            pts_c: list[dict[str, Any]] = []
            if p_tok in continuous_toks:
                cur_x = float(plot_settings[p_tok])
                lo_obs, hi_obs = float(np.min(num_unc_all[p_tok])), float(np.max(num_unc_all[p_tok]))
                if cur_x < lo_obs - 1e-12 or cur_x > hi_obs + 1e-12:
                    extrapolated = True
                grid_x = np.linspace(min(lo_obs, cur_x), max(hi_obs, cur_x), 41)
                for xv in grid_x:
                    s_tmp = dict(plot_settings)
                    s_tmp[p_tok] = float(xv)
                    c_d, p_d, i_d = _eval_at(s_tmp)
                    pts_c.append({"x": float(xv), "comp": c_d, "preds": p_d, "inds": i_d})
            else:
                for lv in all_obs_levels_global[p_tok]:
                    s_tmp = dict(plot_settings)
                    s_tmp[p_tok] = lv
                    c_d, p_d, i_d = _eval_at(s_tmp)
                    pts_c.append({"x": lv, "comp": c_d, "preds": p_d, "inds": i_d})
            col_curves[p_tok] = pts_c

        row_specs: list[tuple[str, str, str]] = [("compDesi", "", "Comp. desirability")]
        for cfg in resolved_ro:
            y_lbl = display_map[cfg["variable"]] if pred_type == "response" else f"Ind. desirability ({display_map[cfg['variable']]})"
            row_specs.append((pred_type, cfg["variable"], y_lbl))

        v_rows: list[alt.HConcatChart | alt.LayerChart] = []
        panel_w = max(170, min(260, int(680 / max(1, len(plot_preds)))))
        panel_h = 165

        for r_idx, (otype, dep_target, y_lbl) in enumerate(row_specs):
            h_panels: list[alt.LayerChart] = []
            for c_idx, p_tok in enumerate(plot_preds):
                x_lbl = display_map[p_tok] if r_idx == len(row_specs) - 1 else ""
                y_title = y_lbl if c_idx == 0 else ""
                pts = col_curves[p_tok]
                is_c = p_tok in continuous_toks

                def _pick_y(pt: dict[str, Any]) -> float | None:
                    if otype == "compDesi":
                        return pt["comp"]
                    if otype == "response":
                        return pt["preds"].get(dep_target)
                    return pt["inds"].get(dep_target)

                cur_y = (
                    cur_comp
                    if otype == "compDesi"
                    else (cur_preds.get(dep_target) if otype == "response" else cur_inds.get(dep_target))
                )
                ys_valid = [v for v in (_pick_y(pt) for pt in pts) if v is not None and math.isfinite(v)]
                if otype != "response":
                    y_dom = [0.0, 1.05]
                elif ys_valid:
                    y0, y1 = min(ys_valid), max(ys_valid)
                    pad = 0.1 * (y1 - y0) if y1 > y0 else max(0.1 * abs(y0), 1.0)
                    y_dom = [y0 - pad, y1 + pad]
                else:
                    y_dom = [0.0, 1.0]

                y_enc = alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=y_dom))
                layers_p: list[alt.Chart] = []

                if is_c:
                    cur_x = float(plot_settings[p_tok])
                    rows_l = [{"x": pt["x"], "y": _pick_y(pt)} for pt in pts if _pick_y(pt) is not None]
                    if rows_l:
                        layers_p.append(
                            alt.Chart(pl.DataFrame(rows_l))
                            .mark_line(color="#1f77b4", strokeWidth=1.8, clip=True)
                            .encode(x=alt.X("x:Q", title=x_lbl), y=y_enc)
                        )
                    # Red crosshair & marker at current setting
                    layers_p.append(
                        alt.Chart(pl.DataFrame({"x": [cur_x]}))
                        .mark_rule(color="#d62728", strokeDash=[4, 3], strokeWidth=1.2, clip=True)
                        .encode(x=alt.X("x:Q", title=x_lbl))
                    )
                    if cur_y is not None and math.isfinite(cur_y):
                        layers_p.append(
                            alt.Chart(pl.DataFrame({"x": [cur_x], "y": [float(cur_y)]}))
                            .mark_point(filled=True, color="#d62728", size=70, clip=True)
                            .encode(x=alt.X("x:Q", title=x_lbl), y=y_enc)
                        )
                else:
                    cur_lv = str(plot_settings[p_tok])
                    lv_ord = all_obs_levels_global[p_tok]
                    rows_d = [
                        {"x": str(pt["x"]), "y": _pick_y(pt), "sel": "selected" if str(pt["x"]) == cur_lv else "other"}
                        for pt in pts
                        if _pick_y(pt) is not None
                    ]
                    if rows_d:
                        layers_p.append(
                            alt.Chart(pl.DataFrame(rows_d))
                            .mark_point(filled=True, size=80, clip=True)
                            .encode(
                                x=alt.X("x:N", title=x_lbl, sort=lv_ord),
                                y=y_enc,
                                color=alt.Color(
                                    "sel:N",
                                    scale=alt.Scale(domain=["selected", "other"], range=["#d62728", "#1f77b4"]),
                                    legend=None,
                                ),
                            )
                        )
                    else:
                        layers_p.append(
                            alt.Chart(pl.DataFrame({"x": [cur_lv], "y": [0.0]}))
                            .mark_point(opacity=0, clip=True)
                            .encode(x=alt.X("x:N", title=x_lbl, sort=lv_ord), y=y_enc)
                        )

                h_panels.append(alt.layer(*layers_p).properties(width=panel_w, height=panel_h))
            v_rows.append(alt.hconcat(*h_panels) if len(h_panels) > 1 else h_panels[0])

        mat_opt = (alt.vconcat(*v_rows) if len(v_rows) > 1 else v_rows[0]).resolve_scale(x="independent", y="independent")
        plot_sub.plot(
            "ro_plot_matrix",
            "Summary Plot",
            mat_opt,
            width=max(420, (panel_w + 55) * len(plot_preds)),
            height=max(320, (panel_h + 50) * len(row_specs)),
        )

        # Optimization Plot Summary table
        sum_t_title = (
            "Optimization Plot Summary (Manual Predictor Values)" if use_custom else "Optimization Plot Summary"
        )
        ps_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="desi", label="Composite desirability", type="number")]
        ps_row: dict[str, Any] = {"desi": safe_float(cur_comp)}
        for idx_p, pred in enumerate(plot_preds):
            pk = f"pred_{idx_p}"
            is_c = pred in continuous_toks
            ps_cols.append(jasp.TableColumn(key=pk, label=display_map[pred], type="number" if is_c else "string"))
            ps_row[pk] = safe_float(plot_settings[pred]) if is_c else str(plot_settings[pred])
        for idx_d, dep in enumerate(ro_deps):
            dk = f"fit_{idx_d}"
            ps_cols.append(jasp.TableColumn(key=dk, label=f"{display_map[dep]} fit", type="number"))
            ps_row[dk] = safe_float(cur_preds.get(dep))

        ps_notes: list[str] = []
        if extrapolated:
            ps_notes.append("One or more settings are outside the observed factor ranges. Predictions involve extrapolation.")
        if not use_custom and not opts.optimization_solution_table and not opts.optimization_intervals and search_failed:
            ps_notes.append("Some optimization runs failed; the best solution found is shown.")
        if use_custom:
            ps_notes.extend(_pred_notes(intervals=False))
        if any(v is None for v in cur_preds.values()):
            ps_notes.append("Not shown: the data cannot estimate the response at these settings, because some contrasts of the model are aliased.")
        elif any_ro_aliased:
            ps_notes.append("Some contrasts of the model are aliased, so the data cannot estimate the response at some settings. These settings are left out.")

        plot_sub.table(
            "ro_plot_summary",
            sum_t_title,
            columns=ps_cols,
            rows=[ps_row],
            footnotes=_make_footnotes(ps_notes, "ro_psum"),
        )

        if opts.optimization_intervals and use_custom:
            extra_m = ["One or more settings are outside the observed factor ranges. Predictions involve extrapolation."] if extrapolated else []
            _emit_prediction_table(
                plot_sub, "ro_prediction_manual", "Predicted Responses (Manual Predictor Values)", plot_settings, extra_m
            )

        report.section("ro_plot_section", "Optimization Plot", plot_sub.to_document().nodes)

    return report
