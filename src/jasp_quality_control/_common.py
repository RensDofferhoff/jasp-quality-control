"""Shared Quality Control statistical primitives, constants, control charts, distribution MLEs, and plots.

Mirrors `jaspQualityControl/R/commonQualityControl.R` with pure NumPy/SciPy/Polars and
theme-free Altair / Vega-Lite v6 charts.
"""

from __future__ import annotations

import datetime
import functools
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import integrate, optimize, special, stats

import jasp
import jasp_graphs as jg
import jasp_stats as js


# ---------------------------------------------------------------------------
# Numeric conversion & D11 helpers
# ---------------------------------------------------------------------------


def safe_float(val: Any) -> float | None:
    """Convert numeric scalar to clean JSON-safe float or None (blank cell)."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    if math.isinf(f):
        return f
    return f


def decode_col(data: jasp.Dataset | None, col: str) -> str:
    """Decode D11 `_end` column token to user-facing display name."""
    if not col:
        return ""
    if data is not None:
        try:
            return str(data.display_name(col))
        except Exception:
            pass
    return jg.decode_label(col)


def slug(text: str) -> str:
    return jasp.slug_node_id(text)


_DURATION_UNIT_US: dict[str, float] = {
    "ns": 1e-3,
    "us": 1.0,
    "ms": 1e3,
    "s": 1e6,
    "min": 60.0 * 1e6,
    "h": 3600.0 * 1e6,
    "d": 86400.0 * 1e6,
}

_TIME_UNIT_TO_US: dict[str, float] = {
    "ns": 1e-3,
    "us": 1.0,
    "ms": 1e3,
}


def resolve_measurement_unit(
    data: jasp.Dataset | jasp.DatasetView | None,
    df: pl.DataFrame | None,
    *cols: str,
) -> str | None:
    """Resolve measurement unit for QC axes/conversions (`duration_unit`, `Duration` default `'s'`, or `unit_label`).

    Returns `None` for plain numeric columns so existing behavior is 100% preserved.
    """
    valid_cols = [c for c in cols if c]
    if not valid_cols:
        return None
    metas: list[tuple[str, jasp.ColumnMeta | None]] = []
    for c in valid_cols:
        m: jasp.ColumnMeta | None = None
        if data is not None and c in data.columns:
            try:
                m = data.column_meta(c)
            except Exception:
                m = None
        metas.append((c, m))
    for _, m in metas:
        if m is not None:
            raw_du = (m.duration_unit or "").strip().lower()
            if raw_du in _DURATION_UNIT_US:
                return raw_du
    for c, m in metas:
        ser = df[c] if (df is not None and c in df.columns) else None
        if (m is not None and m.data_type == "duration") or (ser is not None and isinstance(ser.dtype, pl.Duration)):
            return "s"
    for _, m in metas:
        if m is not None and m.unit_label and m.unit_label.strip():
            return m.unit_label.strip()
    return None


def append_unit_to_title(title: str, unit: str | None) -> str:
    """Append `(<unit>)` to a QC axis title when `unit` is set."""
    if not unit or not title:
        return title
    if f"({unit})" in title:
        return title
    return f"{title} ({unit})"


def is_temporal_column(
    data: jasp.Dataset | jasp.DatasetView | None,
    df: pl.DataFrame | None,
    col: str,
) -> bool:
    """Return True if `col` is a native `Date` / `Datetime` / `Time` column."""
    if not col:
        return False
    if df is not None and col in df.columns:
        dt = df[col].dtype
        if dt == pl.Date or dt == pl.Time or isinstance(dt, (pl.Date, pl.Datetime, pl.Time)):
            return True
    if data is not None and col in data.columns:
        try:
            meta = data.column_meta(col)
            if meta.data_type in ("date", "datetime", "time"):
                return True
        except Exception:
            pass
    return False


def clean_integer_ticks(x_lo: int, x_hi: int, *, max_ticks: int = 10) -> list[int]:
    """Return tidy integer ticks spanning `[x_lo, x_hi]` inclusive of both endpoints.

    Guarantees Tufte rangeframe axes bracket observation 1..N cleanly with zero
    trailing empty ticks in the right-side label margin and `<= max_ticks` ticks.
    """
    lo = int(math.floor(x_lo))
    hi = int(math.ceil(x_hi))
    cap = max(2, int(max_ticks))
    if hi <= lo:
        return [lo]
    if (hi - lo + 1) <= cap:
        return list(range(lo, hi + 1))

    raw_b = sorted({int(round(v)) for v in jg.pretty_breaks(float(lo), float(hi), n=min(7, cap - 1)) if math.isfinite(v)})
    if len(raw_b) >= 2:
        diffs = sorted(raw_b[i + 1] - raw_b[i] for i in range(len(raw_b) - 1))
        step = max(1, int(diffs[len(diffs) // 2]))
    else:
        step = max(1, int(math.ceil((hi - lo) / max(1, cap - 1))))

    inner = [v for v in raw_b if lo < v < hi]
    if not inner:
        first_m = int(math.ceil(lo / step) * step)
        if first_m <= lo:
            first_m += step
        if first_m < hi:
            inner = list(range(first_m, hi, step))

    if inner and (inner[0] - lo) <= 0.50 * step:
        inner = inner[1:]
    if inner and (hi - inner[-1]) < 0.50 * step:
        inner = inner[:-1]

    ticks = sorted({lo, *inner, hi})
    if len(ticks) > cap:
        n_int = cap - 2
        if n_int <= 0:
            ticks = [lo, hi]
        else:
            mid_pool = ticks[1:-1]
            if len(mid_pool) <= n_int:
                chosen_mid = mid_pool
            else:
                idxs = sorted({int(round(i * (len(mid_pool) - 1) / max(1, n_int - 1))) for i in range(n_int)})
                chosen_mid = [mid_pool[i] for i in idxs]
            ticks = sorted({lo, *chosen_mid, hi})
    return ticks


def build_control_chart_x_axis(
    min_x: int,
    max_x: int,
    *,
    axis_labels: Sequence[str | None] | None = None,
    is_temporal: bool = False,
    max_ticks: int = 10,
) -> alt.Axis:
    """Build a bounded Vega-Lite v6 x-axis covering `[min_x, max_x]` with optional decoded labels."""
    lo = int(min_x)
    hi = int(max_x)
    if hi < lo:
        lo, hi = hi, lo

    has_labels = axis_labels is not None and len(axis_labels) > 0
    if has_labels and axis_labels is not None:
        sample_lbls = [
            jg.decode_label(str(axis_labels[i]))
            for i in range(min(len(axis_labels), max(hi, 1)))
            if axis_labels[i] is not None
        ]
        max_len = max((len(s) for s in sample_lbls), default=0)
        eff_max = 6 if (is_temporal or max_len >= 9) else max_ticks
    else:
        max_len = 0
        eff_max = max_ticks

    positions = clean_integer_ticks(lo, hi, max_ticks=eff_max)

    if has_labels and axis_labels is not None:
        parts: list[str] = []
        valid_pos: list[int] = []
        for pos in positions:
            if 1 <= pos <= len(axis_labels) and axis_labels[pos - 1] is not None:
                lbl = jg.decode_label(str(axis_labels[pos - 1]))
                parts.append(f"datum.value == {pos} ? {json.dumps(lbl, ensure_ascii=False)}")
                valid_pos.append(pos)
            else:
                parts.append(f"datum.value == {pos} ? {json.dumps(str(pos))}")
                valid_pos.append(pos)
        if parts:
            label_expr = " : ".join(parts) + " : ''"
            angle = -25 if (is_temporal or max_len >= 9) else 0
            return alt.Axis(values=valid_pos, labelExpr=label_expr, labelAngle=angle)

    return alt.Axis(values=positions, format="d")


def _temporal_index_axis(
    axis_labels: Sequence[str] | None,
    max_x: int,
    *,
    is_temporal: bool,
) -> alt.Axis | None:
    """Return a clean, thinned Vega-Lite v6 axis mapping 1..N subgroup indices to formatted date/time labels."""
    if not is_temporal or not axis_labels:
        return None
    n = min(int(max_x), len(axis_labels))
    if n <= 0:
        return None
    return build_control_chart_x_axis(1, n, axis_labels=axis_labels, is_temporal=True, max_ticks=6)


def col_to_float_array(
    series: pl.Series,
    *,
    meta: jasp.ColumnMeta | None = None,
    duration_unit: str | None = None,
) -> np.ndarray:
    """Convert a Polars Series (`Float`, `Int`, `Decimal`, `Duration`, `Time`, `Boolean`, string) to float64."""
    dtype = series.dtype
    if isinstance(dtype, pl.Duration):
        unit = (duration_unit or "").strip().lower()
        if unit not in _DURATION_UNIT_US:
            raw_du = (meta.duration_unit or "").strip().lower() if meta is not None else ""
            unit = raw_du if raw_du in _DURATION_UNIT_US else "s"
        tu = getattr(dtype, "time_unit", "us") or "us"
        to_us = _TIME_UNIT_TO_US.get(tu, 1.0)
        div_us = _DURATION_UNIT_US.get(unit, 1e6)
        arr = series.cast(pl.Int64).cast(pl.Float64).to_numpy(writable=False)
        return np.array(arr, dtype=np.float64, copy=True) * (to_us / div_us)
    if dtype == pl.Time or isinstance(dtype, pl.Time):
        arr = series.cast(pl.Int64).cast(pl.Float64).to_numpy(writable=False)
        return np.array(arr, dtype=np.float64, copy=True) / 1e9
    return np.array(jasp.series_to_numeric(series).to_numpy(writable=False), dtype=np.float64, copy=True)


def col_to_str_list(series: pl.Series) -> list[str | None]:
    """Convert a Polars Series to a list of strings (clean ISO formatting for Date/Datetime/Time/Duration)."""
    dtype = series.dtype
    if dtype == pl.Date or isinstance(dtype, pl.Date):
        return [None if v is None else v.isoformat() for v in series.to_list()]
    if isinstance(dtype, pl.Datetime):
        raw_dts = series.to_list()
        has_sec = any(isinstance(v, datetime.datetime) and v.second != 0 for v in raw_dts)
        fmt = "%Y-%m-%d %H:%M:%S" if has_sec else "%Y-%m-%d %H:%M"
        return [None if v is None else v.strftime(fmt) for v in raw_dts]
    if dtype == pl.Time or isinstance(dtype, pl.Time):
        raw_ts = series.to_list()
        has_sec = any(isinstance(v, datetime.time) and v.second != 0 for v in raw_ts)
        fmt = "%H:%M:%S" if has_sec else "%H:%M"
        return [None if v is None else v.strftime(fmt) for v in raw_ts]
    if isinstance(dtype, pl.Duration):
        return [None if v is None else str(v) for v in series.to_list()]
    return [None if (v is None or v == "") else v for v in jasp.series_to_factor_labels(series)]


# ---------------------------------------------------------------------------
# Shared ControlChartTests.qml option mixin
# ---------------------------------------------------------------------------


class ControlChartRulesMixin(jasp.OptionsModel):
    """Pydantic fields matching `qml/common/ControlChartTests.qml`."""

    test_set: jasp.QmlStr = "jaspDefault"
    rule1: jasp.QmlBool = True
    rule2: jasp.QmlBool = True
    rule2_value: jasp.QmlInt = 7
    rule3: jasp.QmlBool = True
    rule3_value: jasp.QmlInt = 7
    rule4: jasp.QmlBool = False
    rule4_value: jasp.QmlInt = 14
    rule5: jasp.QmlBool = True
    rule5_value: jasp.QmlInt = 2
    rule6: jasp.QmlBool = False
    rule6_value: jasp.QmlInt = 4
    rule7: jasp.QmlBool = True
    rule7_value: jasp.QmlInt = 15
    rule8: jasp.QmlBool = True
    rule8_value: jasp.QmlInt = 8
    rule9: jasp.QmlBool = False
    rule9_value: jasp.QmlInt = 5


# ---------------------------------------------------------------------------
# Unbiasing Constants: d2, d3, c4, c5 (Exact match to commonQualityControl.R)
# ---------------------------------------------------------------------------

_D3_TABLE: tuple[float | None, ...] = (
    None,
    None,
    0.8525,
    0.8884,
    0.8798,
    0.8641,
    0.8480,
    0.8332,
    0.8198,
    0.8078,
    0.7971,
    0.7873,
    0.7785,
    0.7704,
    0.7630,
    0.7562,
    0.7499,
    0.7441,
    0.7386,
    0.7335,
    0.7287,
    0.7242,
    0.7199,
    0.7159,
    0.7121,
    0.7084,
)

_D2_TABLE: tuple[float | None, ...] = (
    None,
    None,
    1.128,
    1.693,
    2.059,
    2.326,
    2.534,
    2.704,
    2.847,
    2.970,
    3.078,
    3.173,
    3.258,
    3.336,
    3.407,
    3.472,
    3.532,
    3.588,
    3.640,
    3.689,
    3.735,
    3.778,
    3.819,
    3.858,
    3.895,
    3.931,
    3.964,
    3.997,
    4.027,
    4.057,
    4.086,
    4.113,
    4.139,
    4.165,
    4.189,
    4.213,
    4.236,
    4.259,
    4.280,
    4.301,
    4.322,
    4.341,
    4.361,
    4.379,
    4.398,
    4.415,
    4.433,
    4.450,
    4.466,
    4.482,
    4.498,
)


@functools.lru_cache(maxsize=512)
def normal_range_constants(n: int) -> tuple[float, float]:
    """Exact Tippett (1925) E[W]=d2 and SD[W]=d3 for N standard normal observations (for N > 50).

    Uses vectorized Gauss-Legendre quadrature on the active support of the extreme-value
    distribution — exact to >10 significant digits in <2 ms for N from 51 to 1e9.
    """
    N = float(n)
    # Tight active support covering the order-statistic tails for both min and max
    # Center of max is ~Phi^{-1}(1 - 1/N); span extends well into both tails.
    z_max_hi = float(stats.norm.isf(1e-13 / max(N, 1.0)))
    z_max_lo = -float(stats.norm.isf(1e-6))  # lower tail of max is negligible below ~ -5

    # E[W] = 2 * int_0^inf (1 - Phi(y)^N - Phi(-y)^N) dy
    nodes_1d, weights_1d = np.polynomial.legendre.leggauss(128)
    y_1d = 0.5 * z_max_hi * (nodes_1d + 1.0)
    w_1d = 0.5 * z_max_hi * weights_1d
    log_cdf_pos = stats.norm.logcdf(y_1d)
    log_cdf_neg = stats.norm.logcdf(-y_1d)
    integrand_d2 = -np.expm1(N * log_cdf_pos) - np.exp(N * log_cdf_neg)
    d2 = 2.0 * float(np.dot(w_1d, integrand_d2))

    # E[W^2] = 2 * int_{-inf}^{inf} int_{-inf}^{y} P(min <= x, max > y) dx dy
    # Change variables to y in [-z_hi, z_hi], x in [-z_hi, y]:
    # Using symmetry P(min <= x, max > y) = P(min <= -y, max > -x), both min and max live in [-z_hi, z_hi].
    z_hi = z_max_hi
    nodes_2d, weights_2d = np.polynomial.legendre.leggauss(96)
    y_grid = z_hi * nodes_2d  # [-z_hi, z_hi]
    wy_grid = z_hi * weights_2d
    log_cdf_y = stats.norm.logcdf(y_grid)
    log_sf_y = stats.norm.logsf(y_grid)
    p_max_y = -np.expm1(N * log_cdf_y)  # (96,)

    # For each y_j, x_ij = 0.5*(y_j + z_hi)*nodes_2d + 0.5*(y_j - z_hi) maps [-1,1] -> [-z_hi, y_j]
    half_len = 0.5 * (y_grid + z_hi)  # (96,)
    mid = 0.5 * (y_grid - z_hi)       # (96,)
    x_mat = mid[:, None] + half_len[:, None] * nodes_2d[None, :]  # (96, 96)
    log_sf_x = stats.norm.logsf(x_mat)
    # ratio = Q(y) / Q(x) in (0, 1] since x <= y
    ratio = np.exp(np.minimum(0.0, log_sf_y[:, None] - log_sf_x))
    # P(min > x, max > y) = Q(x)^N * (1 - (1 - ratio)^N)
    # Guard log1p(-ratio) when ratio == 1
    with np.errstate(divide="ignore", invalid="ignore"):
        one_minus_ratio = np.maximum(0.0, 1.0 - ratio)
        # -(1 - ratio)^N + 1 = -expm1(N * log1p(-ratio)) when ratio < 1, else 1.0
        inner_factor = np.where(one_minus_ratio > 0.0, -np.expm1(N * np.log(one_minus_ratio)), 1.0)
        p_both_above = np.exp(N * log_sf_x) * inner_factor
    integrand_2d = np.maximum(0.0, p_max_y[:, None] - p_both_above)
    inner_vals = half_len * (integrand_2d @ weights_2d)
    ew2 = 2.0 * float(np.dot(wy_grid, inner_vals))
    d3 = math.sqrt(max(0.0, ew2 - d2 * d2))
    return d2, d3


def c4_constants(n: int) -> tuple[float, float]:
    """Exact c4 and c5 = sqrt(1 - c4^2) for sample size N (stable for arbitrarily large N)."""
    if n <= 1:
        return 0.0, 0.0
    log_c4 = 0.5 * math.log(2.0 / (n - 1.0)) + special.gammaln(n / 2.0) - special.gammaln((n - 1.0) / 2.0)
    c4 = math.exp(log_c4)
    # Guard against c4 slightly > 1 from floating-point rounding at huge n
    if c4 >= 1.0:
        c4 = 1.0
        c5 = 0.0
    else:
        c5 = math.sqrt(max(0.0, 1.0 - c4 * c4))
    return c4, c5


def known_control_stats_rs(n: int, sigma: float = 3.0) -> dict[str, Any]:
    """Mirror `KnownControlStats.RS(N, sigma)` from `commonQualityControl.R`."""
    ni = int(n)
    if ni <= 1:
        d2 = float("nan")
        d3 = float("nan")
    elif ni <= 25:
        d2 = float(_D2_TABLE[ni])  # type: ignore[arg-type]
        d3 = float(_D3_TABLE[ni])  # type: ignore[arg-type]
    elif ni <= 50:
        d2 = float(_D2_TABLE[ni])  # type: ignore[arg-type]
        d3 = 0.80818 - 0.0051871 * ni + 0.00005098 * (ni ** 2) - 0.00000019 * (ni ** 3)
    else:
        d2, d3 = normal_range_constants(ni)
    c4, c5 = c4_constants(ni)
    ucl = d2 * sigma + 3.0 * d3 * sigma if math.isfinite(d2) and math.isfinite(d3) else float("nan")
    cl = d2 * sigma if math.isfinite(d2) else float("nan")
    lcl = max(0.0, d2 * sigma - 3.0 * d3 * sigma) if math.isfinite(d2) and math.isfinite(d3) else float("nan")
    return {
        "d2": d2,
        "d3": d3,
        "c4": c4,
        "c5": c5,
        "constants": (d2, d3, c4, c5),
        "LCL": lcl,
        "UCL": ucl,
        "center": cl,
    }


def d2_const(n: int) -> float:
    return known_control_stats_rs(n, 0.0)["d2"]


def d3_const(n: int) -> float:
    return known_control_stats_rs(n, 0.0)["d3"]


# ---------------------------------------------------------------------------
# Stage indexing, trailing empty row trimming & long->wide subgroup reshaping
# ---------------------------------------------------------------------------


class QcDataError(ValueError):
    """Data-condition error (mirrors R's `qcDataError`) shown in plot/table without crashing."""


def qc_stage_index(stage_values: Sequence[Any], runs: bool = True) -> np.ndarray:
    """1-based stage index per row. `runs=True` starts a new stage on each value change."""
    vals = [None if (v is None or (isinstance(v, float) and math.isnan(v)) or str(v) == "") else str(v) for v in stage_values]
    n = len(vals)
    if n == 0:
        return np.array([], dtype=np.int64)
    if not runs:
        seen: dict[str | None, int] = {}
        out = np.empty(n, dtype=np.int64)
        for i, v in enumerate(vals):
            if v not in seen:
                seen[v] = len(seen) + 1
            out[i] = seen[v]
        return out
    out = np.empty(n, dtype=np.int64)
    cur = 1
    out[0] = 1
    for i in range(1, n):
        if vals[i] != vals[i - 1]:
            cur += 1
        out[i] = cur
    return out


def qc_remove_trailing_empty_rows(
    mat: np.ndarray,
    extra_label_cols: Sequence[Sequence[str | None]] = (),
) -> tuple[np.ndarray, int]:
    """Trim trailing completely empty rows (keeping rows that have any measurement OR any non-empty label/stage)."""
    n_rows = mat.shape[0]
    if n_rows == 0:
        return mat, 0
    has_content = np.any(np.isfinite(mat), axis=1)
    for col in extra_label_cols:
        for i, v in enumerate(col):
            if i < n_rows and v is not None and str(v) != "":
                has_content[i] = True
    if not np.any(has_content):
        return mat, n_rows
    last_idx = int(np.max(np.where(has_content)[0])) + 1
    return mat[:last_idx], last_idx


def remove_observations_without_stage_manual_subgroups(
    values: np.ndarray,
    stages: list[str | None],
    subgroup_size: int,
) -> tuple[np.ndarray, list[str | None]]:
    """Mirror `.removeObservationsWithoutStageManualSubgroups` in `commonQualityControl.R`."""
    n = len(values)
    k = max(1, int(subgroup_size))
    vals = values.copy()
    sub_ids = np.array([(i // k) + 1 for i in range(n)], dtype=np.int64)
    first_stage: dict[int, str] = {}
    for i in range(n):
        if stages[i] is None:
            vals[i] = np.nan
        elif int(sub_ids[i]) not in first_stage:
            first_stage[int(sub_ids[i])] = stages[i]  # type: ignore[assignment]
    keep_vals: list[float] = []
    keep_stages: list[str | None] = []
    for i in range(n):
        sid = int(sub_ids[i])
        if sid in first_stage:
            keep_vals.append(float(vals[i]))
            keep_stages.append(first_stage[sid])
    return np.array(keep_vals, dtype=np.float64), keep_stages


def reshape_subgroup_long_to_wide(
    values: np.ndarray,
    stages: list[str | None] | None = None,
    subgroup_vals: list[str | None] | None = None,
    subgroup_size_type: str = "manual",
    manual_subgroup_size: int = 5,
    subgroup_variable_method: str = "sameLabel",
    subgroup_var_title: str = "Sample",
) -> dict[str, Any]:
    """Mirror `.reshapeSubgroupDataLongToWide` from `commonQualityControl.R`.

    Returns dict with keys:
      - `matrix`: 2D float64 array (n_subgroups x max_subgroup_size), NaN padded
      - `stages`: list[str | None] | None (length n_subgroups)
      - `axis_labels`: list[str] | None (length n_subgroups)
      - `x_axis_title`: str
    """
    n_obs = len(values)
    if subgroup_size_type == "manual":
        k = max(1, int(manual_subgroup_size))
        n_groups = math.ceil(n_obs / k) if n_obs > 0 else 0
        padded = np.full(n_groups * k, np.nan, dtype=np.float64)
        padded[:n_obs] = values
        mat = padded.reshape((n_groups, k))
        stages_out = None
        if stages is not None:
            stages_out = [stages[i * k] if i * k < len(stages) else None for i in range(n_groups)]
        return {
            "matrix": mat,
            "stages": stages_out,
            "axis_labels": None,
            "x_axis_title": "Sample",
        }

    # groupingVariable
    if subgroup_vals is None:
        return reshape_subgroup_long_to_wide(values, stages, None, "manual", manual_subgroup_size)

    # Filter out observations where subgroup label is missing (matching R `na.omit(subgroups)`)
    valid_idx = [i for i, sg in enumerate(subgroup_vals) if sg is not None and str(sg) != ""]
    if not valid_idx:
        return {
            "matrix": np.empty((0, 0), dtype=np.float64),
            "stages": [] if stages is not None else None,
            "axis_labels": [],
            "x_axis_title": subgroup_var_title,
        }

    groups_vals: list[list[float]] = []
    group_labels: list[str] = []
    group_stages: list[str | None] = []

    if subgroup_variable_method == "sameLabel":
        label_to_pos: dict[str, int] = {}
        for i in valid_idx:
            lbl = str(subgroup_vals[i])
            if lbl not in label_to_pos:
                label_to_pos[lbl] = len(group_labels)
                group_labels.append(lbl)
                groups_vals.append([])
                group_stages.append(stages[i] if stages is not None else None)
            groups_vals[label_to_pos[lbl]].append(float(values[i]))
    else:  # newLabel (runs)
        prev_lbl: str | None = None
        for i in valid_idx:
            lbl = str(subgroup_vals[i])
            if lbl != prev_lbl:
                prev_lbl = lbl
                group_labels.append(lbl)
                groups_vals.append([])
                group_stages.append(stages[i] if stages is not None else None)
            groups_vals[-1].append(float(values[i]))

    max_k = max((len(g) for g in groups_vals), default=0)
    mat = np.full((len(groups_vals), max_k), np.nan, dtype=np.float64)
    for r, g in enumerate(groups_vals):
        mat[r, : len(g)] = g

    return {
        "matrix": mat,
        "stages": group_stages if stages is not None else None,
        "axis_labels": group_labels,
        "x_axis_title": subgroup_var_title,
    }


def qc_labels_in_stage_order(
    labels: list[str] | None,
    stage_values: Sequence[str | None],
) -> list[str] | None:
    """Reorder subgroup labels when `stages_as_runs=False` (matching `.qcLabelsInStageOrder`)."""
    if labels is None or len(labels) == 0:
        return labels
    idx = qc_stage_index(stage_values, runs=False)
    order = np.argsort(idx, kind="stable")
    return [labels[int(i)] for i in order]


# ---------------------------------------------------------------------------
# Within-subgroup standard deviation & moving-range sigma
# ---------------------------------------------------------------------------


def row_ranges(mat: np.ndarray, na_rm: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row range (max - min) and count of finite observations."""
    n_rows = mat.shape[0]
    ranges = np.full(n_rows, np.nan, dtype=np.float64)
    counts = np.zeros(n_rows, dtype=np.int64)
    for i in range(n_rows):
        row = mat[i]
        finite = row[np.isfinite(row)]
        counts[i] = len(finite)
        if na_rm:
            if len(finite) > 0:
                ranges[i] = float(np.max(finite) - np.min(finite))
        else:
            if len(finite) == len(row) and len(row) > 0:
                ranges[i] = float(np.max(row) - np.min(row))
    return ranges, counts


def sd_xbar(
    mat: np.ndarray,
    sd_type: Literal["s", "r", "pooled"] = "r",
    unbiasing_constant_used: bool = True,
) -> float:
    """Mirror `.sdXbar(df, type, unbiasingConstantUsed)` from `commonQualityControl.R`."""
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    counts = np.sum(np.isfinite(mat), axis=1)
    keep = counts >= 2
    if not np.any(keep):
        return 0.0
    sub = mat[keep]
    n_vec = counts[keep]

    if sd_type == "r":
        ranges, _ = row_ranges(sub, na_rm=True)
        if int(np.sum(n_vec)) < 2:
            return 0.0
        d2s = np.array([d2_const(int(ni)) for ni in n_vec], dtype=np.float64)
        denom = float(np.sum(n_vec - 1))
        if denom <= 0:
            return 0.0
        return float(np.sum((n_vec - 1) * ranges / d2s) / denom)

    # Row sample standard deviations (ddof=1)
    row_sd = np.array([js.safe_std(r[np.isfinite(r)], ddof=1) for r in sub], dtype=np.float64)

    if sd_type == "s":
        valid = np.isfinite(row_sd)
        if not np.any(valid):
            return float("nan")
        if not unbiasing_constant_used:
            return float(np.mean(row_sd[valid]))
        c4s = np.array([c4_constants(int(ni))[0] for ni in n_vec], dtype=np.float64)
        hs = (c4s ** 2) / (1.0 - c4s ** 2)
        return float(np.sum(hs * row_sd / c4s) / np.sum(hs))

    # pooled
    nu = int(np.sum(n_vec - 1))
    if nu < 1:
        return 0.0
    sp = math.sqrt(float(np.sum((n_vec - 1) * (row_sd ** 2)) / nu))
    if unbiasing_constant_used:
        c4_nu, _ = c4_constants(nu + 1)
        return float(sp / c4_nu) if c4_nu > 0 else float("nan")
    return float(sp)


def moving_range_sigma(
    x: np.ndarray,
    k: int = 2,
    stage: str | None = None,
) -> dict[str, Any]:
    """Mirror `.movingRangeSigma(x, k, stage)` from `commonQualityControl.R`."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    k = max(2, int(k))
    n = len(arr)
    if n < k:
        msg = (
            f"Cannot estimate the standard deviation from moving ranges of length {k}: "
            + (
                f"stage '{stage}' has fewer than {k} consecutive non-missing observations."
                if stage is not None
                else f"the data have fewer than {k} consecutive non-missing observations."
            )
        )
        raise QcDataError(msg)
    # Row i holds [x[i+k-1], x[i+k-2], ..., x[i]]
    mr_mat = np.empty((n - k + 1, k), dtype=np.float64)
    for j in range(k):
        mr_mat[:, j] = arr[k - 1 - j : n - j]
    complete = np.all(np.isfinite(mr_mat), axis=1)
    if not np.any(complete):
        msg = (
            f"Cannot estimate the standard deviation from moving ranges of length {k}: "
            + (
                f"stage '{stage}' has fewer than {k} consecutive non-missing observations."
                if stage is not None
                else f"the data have fewer than {k} consecutive non-missing observations."
            )
        )
        raise QcDataError(msg)
    ranges = np.full(mr_mat.shape[0], np.nan, dtype=np.float64)
    ranges[complete] = np.max(mr_mat[complete], axis=1) - np.min(mr_mat[complete], axis=1)
    mean_mr = float(np.nanmean(ranges))
    d2 = d2_const(k)
    return {
        "matrix": mr_mat,
        "ranges": ranges,
        "meanMovingRange": mean_mr,
        "sigma": mean_mr / d2,
    }


def control_limits(
    mu: float = float("nan"),
    sigma: float = 1.0,
    n: Sequence[int] | np.ndarray = (1,),
    k: float = 3.0,
    chart_type: Literal["xbar", "r", "s"] = "xbar",
    unbiasing_constant_used: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror `.controlLimits` from `commonQualityControl.R`."""
    n_arr = np.asarray(n, dtype=np.int64).ravel()
    lcl = np.full(len(n_arr), np.nan, dtype=np.float64)
    ucl = np.full(len(n_arr), np.nan, dtype=np.float64)
    for i, ni in enumerate(n_arr):
        ni_int = int(ni)
        if chart_type == "xbar":
            if ni_int > 0:
                ucl[i] = mu + (k * sigma) / math.sqrt(ni_int)
                lcl[i] = mu - (k * sigma) / math.sqrt(ni_int)
        elif chart_type == "r":
            if ni_int > 1:
                d2 = d2_const(ni_int)
                d3 = d3_const(ni_int)
                ucl[i] = d2 * sigma + k * d3 * sigma
                lcl[i] = max(0.0, d2 * sigma - k * d3 * sigma)
        elif chart_type == "s":
            if ni_int > 1:
                c4, c5 = c4_constants(ni_int)
                if unbiasing_constant_used:
                    ucl[i] = c4 * sigma + k * sigma * c5
                    lcl[i] = max(0.0, c4 * sigma - k * sigma * c5)
                else:
                    ucl[i] = sigma + k * (c5 / c4) * sigma
                    lcl[i] = max(0.0, sigma - k * (c5 / c4) * sigma)
    return lcl, ucl


def carry_limits_over_missing_subgroups(limits: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Mirror `.carryLimitsOverMissingSubgroups`: missing subgroup (n==0) keeps prior limit."""
    out = np.asarray(limits, dtype=np.float64).copy()
    if len(out) != len(n):
        return out
    out[n == 0] = np.nan
    for i in range(1, len(out)):
        if n[i] == 0:
            out[i] = out[i - 1]
    return out


# ---------------------------------------------------------------------------
# Nelson / Western Electric / JASP Control Chart Rules (Rules 1-9)
# ---------------------------------------------------------------------------


def get_rule_list_subgroup_charts(opts: ControlChartRulesMixin, chart_type: Literal["xBar", "R", "s"] = "xBar") -> dict[str, dict[str, Any] | None]:
    rs = opts.test_set
    if rs == "jaspDefault":
        rules: dict[str, dict[str, Any] | None] = {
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
    elif rs == "nelsonLaws":
        rules = {
            "rule1": {"enabled": True},
            "rule2": {"enabled": True, "k": 9},
            "rule3": {"enabled": True, "k": 6},
            "rule4": {"enabled": True, "k": 14},
            "rule5": {"enabled": True, "k": 2},
            "rule6": {"enabled": True, "k": 4},
            "rule7": {"enabled": True, "k": 15},
            "rule8": {"enabled": True, "k": 8},
            "rule9": None,
        }
    elif rs == "westernElectric":
        rules = {
            "rule1": {"enabled": True},
            "rule2": {"enabled": True, "k": 8},
            "rule3": None,
            "rule4": None,
            "rule5": {"enabled": True, "k": 2},
            "rule6": {"enabled": True, "k": 4},
            "rule7": None,
            "rule8": None,
            "rule9": None,
        }
    else:  # custom
        rules = {
            "rule1": {"enabled": bool(opts.rule1)},
            "rule2": {"enabled": bool(opts.rule2), "k": int(opts.rule2_value)},
            "rule3": {"enabled": bool(opts.rule3), "k": int(opts.rule3_value)},
            "rule4": {"enabled": bool(opts.rule4), "k": int(opts.rule4_value)},
            "rule5": {"enabled": bool(opts.rule5), "k": int(opts.rule5_value)},
            "rule6": {"enabled": bool(opts.rule6), "k": int(opts.rule6_value)},
            "rule7": {"enabled": bool(opts.rule7), "k": int(opts.rule7_value)},
            "rule8": {"enabled": bool(opts.rule8), "k": int(opts.rule8_value)},
            "rule9": None,
        }
    if chart_type != "xBar":
        for r in ("rule5", "rule6", "rule7", "rule8", "rule9"):
            rules[r] = None
    return rules


def get_rule_list_individual_charts(opts: ControlChartRulesMixin, chart_type: Literal["I", "MR"] = "I") -> dict[str, dict[str, Any] | None]:
    rs = opts.test_set
    if rs == "jaspDefault":
        rules: dict[str, dict[str, Any] | None] = {
            "rule1": {"enabled": True},
            "rule2": {"enabled": True, "k": 7},
            "rule3": {"enabled": True, "k": 7},
            "rule4": None,
            "rule5": {"enabled": True, "k": 2},
            "rule6": None,
            "rule7": {"enabled": True, "k": 15},
            "rule8": {"enabled": True, "k": 8},
            "rule9": None,
        }
    elif rs == "nelsonLaws":
        rules = {
            "rule1": {"enabled": True},
            "rule2": {"enabled": True, "k": 9},
            "rule3": {"enabled": True, "k": 6},
            "rule4": {"enabled": True, "k": 14},
            "rule5": {"enabled": True, "k": 2},
            "rule6": {"enabled": True, "k": 4},
            "rule7": {"enabled": True, "k": 15},
            "rule8": {"enabled": True, "k": 8},
            "rule9": None,
        }
    elif rs == "westernElectric":
        rules = {
            "rule1": {"enabled": True},
            "rule2": {"enabled": True, "k": 8},
            "rule3": None,
            "rule4": None,
            "rule5": {"enabled": True, "k": 2},
            "rule6": {"enabled": True, "k": 4},
            "rule7": None,
            "rule8": None,
            "rule9": None,
        }
    else:  # custom
        rules = {
            "rule1": {"enabled": bool(opts.rule1)},
            "rule2": {"enabled": bool(opts.rule2), "k": int(opts.rule2_value)},
            "rule3": {"enabled": bool(opts.rule3), "k": int(opts.rule3_value)},
            "rule4": {"enabled": bool(opts.rule4), "k": int(opts.rule4_value)},
            "rule5": {"enabled": bool(opts.rule5), "k": int(opts.rule5_value)},
            "rule6": {"enabled": bool(opts.rule6), "k": int(opts.rule6_value)},
            "rule7": {"enabled": bool(opts.rule7), "k": int(opts.rule7_value)},
            "rule8": {"enabled": bool(opts.rule8), "k": int(opts.rule8_value)},
            "rule9": None,
        }
    if chart_type == "MR":
        for r in ("rule5", "rule6", "rule7", "rule8", "rule9"):
            rules[r] = None
    return rules


def _count_consecutive_trues(vec: np.ndarray) -> np.ndarray:
    out = np.zeros(len(vec), dtype=np.int64)
    cnt = 0
    for i, flag in enumerate(vec):
        if bool(flag):
            cnt += 1
        else:
            cnt = 0
        out[i] = cnt
    return out


def _check_previous_k(vec: np.ndarray, k: int) -> list[int]:
    """Return 1-based indices where vec[i] is True and at least k of vec[max(0,i-k):i+1] are True."""
    out: list[int] = []
    for i in range(len(vec)):
        if bool(vec[i]):
            start = max(0, i - k)
            if int(np.sum(vec[start : i + 1])) >= k:
                out.append(i + 1)
    return out


def nelson_laws(
    plot_statistics: np.ndarray,
    center: float | np.ndarray,
    ucl: float | np.ndarray,
    lcl: float | np.ndarray,
    n_sigmas_control_limits: float = 3.0,
    rule_list: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Mirror `.nelsonLaws` from `commonQualityControl.R`. Returns 1-based point indices."""
    x = np.asarray(plot_statistics, dtype=np.float64)
    n = len(x)
    ctr = np.full(n, float(center), dtype=np.float64) if np.ndim(center) == 0 else np.asarray(center, dtype=np.float64)
    hi = np.full(n, float(ucl), dtype=np.float64) if np.ndim(ucl) == 0 else np.asarray(ucl, dtype=np.float64)
    lo = np.full(n, float(lcl), dtype=np.float64) if np.ndim(lcl) == 0 else np.asarray(lcl, dtype=np.float64)
    rules = rule_list or {}

    upper_zone = (hi - ctr) / float(n_sigmas_control_limits)
    lower_zone = (ctr - lo) / float(n_sigmas_control_limits)
    one_up = ctr + upper_zone
    one_lo = ctr - lower_zone
    two_up = ctr + 2.0 * upper_zone
    two_lo = ctr - 2.0 * lower_zone

    red_points: list[int] = []
    violations: dict[str, list[int]] = {}

    def _enabled(key: str) -> bool:
        entry = rules.get(key)
        return isinstance(entry, dict) and bool(entry.get("enabled", False))

    # Rule 1: beyond control limits
    if _enabled("rule1"):
        r1 = [int(i + 1) for i in range(n) if np.isfinite(x[i]) and ((np.isfinite(lo[i]) and x[i] < lo[i]) or (np.isfinite(hi[i]) and x[i] > hi[i]))]
        red_points.extend(r1)
        violations["test1"] = r1

    # Rule 2: k consecutive points on same side of center line
    if _enabled("rule2"):
        k2 = int(rules["rule2"]["k"])  # type: ignore[index]
        sides: list[int | None] = []
        for i in range(n):
            if not (np.isfinite(x[i]) and np.isfinite(ctr[i])):
                sides.append(None)
            elif x[i] > ctr[i]:
                sides.append(1)
            elif x[i] < ctr[i]:
                sides.append(-1)
            else:
                sides.append(0)
        r2: list[int] = []
        i = 0
        while i < n:
            val = sides[i]
            j = i + 1
            while j < n and sides[j] == val:
                j += 1
            run_len = j - i
            if val in (1, -1) and run_len >= k2:
                for idx in range(i + k2 - 1, j):
                    r2.append(idx + 1)
            i = j
        red_points.extend(r2)
        violations["test2"] = r2

    # Rule 3: k consecutive points strictly increasing or strictly decreasing
    if _enabled("rule3"):
        k3 = int(rules["rule3"]["k"])  # type: ignore[index]
        r3: list[int] = []
        inc = 0
        dec = 0
        for i in range(n - 1):
            if np.isfinite(x[i]) and np.isfinite(x[i + 1]) and x[i + 1] > x[i]:
                inc += 1
                dec = 0
            elif np.isfinite(x[i]) and np.isfinite(x[i + 1]) and x[i + 1] < x[i]:
                dec += 1
                inc = 0
            else:
                inc = 0
                dec = 0
            if inc >= k3 - 1 or dec >= k3 - 1:
                r3.append(i + 2)  # 1-based index of i+1
        red_points.extend(r3)
        violations["test3"] = r3

    # Rule 4: k consecutive points alternating up and down
    if _enabled("rule4"):
        k4 = int(rules["rule4"]["k"])  # type: ignore[index]
        r4: list[int] = []
        alt_diffs = 0
        prev_sign = 0
        for i in range(n - 1):
            if not (np.isfinite(x[i]) and np.isfinite(x[i + 1])):
                alt_diffs = 0
                prev_sign = 0
                continue
            d = x[i + 1] - x[i]
            cur_sign = 1 if d > 0 else (-1 if d < 0 else 0)
            if cur_sign == 0:
                alt_diffs = 0
                prev_sign = 0
            else:
                alt_diffs = (alt_diffs + 1) if (cur_sign == -prev_sign) else 1
                prev_sign = cur_sign
                if alt_diffs >= k4 - 1:
                    r4.append(i + 2)
        red_points.extend(r4)
        violations["test4"] = r4

    # Rule 5: k out of k+1 points > 2 sigma same side
    if _enabled("rule5"):
        k5 = int(rules["rule5"]["k"])  # type: ignore[index]
        above = np.isfinite(x) & np.isfinite(two_up) & (x > two_up)
        below = np.isfinite(x) & np.isfinite(two_lo) & (x < two_lo)
        r5 = sorted(set(_check_previous_k(above, k5) + _check_previous_k(below, k5)))
        red_points.extend(r5)
        violations["test5"] = r5

    # Rule 6: k out of k+1 points > 1 sigma same side
    if _enabled("rule6"):
        k6 = int(rules["rule6"]["k"])  # type: ignore[index]
        above = np.isfinite(x) & np.isfinite(one_up) & (x > one_up)
        below = np.isfinite(x) & np.isfinite(one_lo) & (x < one_lo)
        r6 = sorted(set(_check_previous_k(above, k6) + _check_previous_k(below, k6)))
        red_points.extend(r6)
        violations["test6"] = r6

    # Rule 7: k consecutive points within 1 sigma of center line
    if _enabled("rule7"):
        k7 = int(rules["rule7"]["k"])  # type: ignore[index]
        within = np.isfinite(x) & np.isfinite(one_up) & np.isfinite(one_lo) & (x < one_up) & (x > one_lo)
        seq = _count_consecutive_trues(within)
        r7 = [int(i + 1) for i in range(n) if seq[i] >= k7]
        red_points.extend(r7)
        violations["test7"] = r7

    # Rule 8: k consecutive points > 1 sigma from center line (either side)
    if _enabled("rule8"):
        k8 = int(rules["rule8"]["k"])  # type: ignore[index]
        outside = np.isfinite(x) & np.isfinite(one_up) & np.isfinite(one_lo) & ((x > one_up) | (x < one_lo))
        seq = _count_consecutive_trues(outside)
        r8 = [int(i + 1) for i in range(n) if seq[i] >= k8]
        red_points.extend(r8)
        violations["test8"] = r8

    # Rule 9: Benneyan test, k consecutive points == 0
    if _enabled("rule9"):
        k9 = int(rules["rule9"]["k"])  # type: ignore[index]
        zeros = np.isfinite(x) & (x == 0.0)
        seq = _count_consecutive_trues(zeros)
        r9 = [int(i + 1) for i in range(n) if seq[i] >= k9]
        red_points.extend(r9)
        violations["test9"] = r9

    if not violations:
        violations["test1"] = []

    return {"redPoints": sorted(set(red_points)), "violationList": violations}


# ---------------------------------------------------------------------------
# CUSUM, EWMA, G-chart, T-chart helpers
# ---------------------------------------------------------------------------


def cusum_points(
    mat: np.ndarray,
    sigma: float,
    n: np.ndarray,
    target: float,
    shift_size: float,
    cu_type: Literal["upper", "lower"] = "upper",
) -> np.ndarray:
    shift = -shift_size if cu_type == "lower" else shift_size
    n_rows = mat.shape[0]
    out = np.full(n_rows, np.nan, dtype=np.float64)
    prev = 0.0
    for i in range(n_rows):
        row = mat[i]
        fin = row[np.isfinite(row)]
        if len(fin) == 0 or n[i] <= 0:
            continue
        rm = float(np.mean(fin))
        val = prev + rm - (target + shift * sigma / math.sqrt(float(n[i])))
        out[i] = min(0.0, val) if cu_type == "lower" else max(0.0, val)
        prev = out[i]
    return out


def ewma_plot_statistic(mat: np.ndarray, lam: float) -> np.ndarray:
    n_rows = mat.shape[0]
    out = np.full(n_rows, np.nan, dtype=np.float64)
    all_fin = mat[np.isfinite(mat)]
    if len(all_fin) == 0:
        return out
    prev = float(np.mean(all_fin))
    for i in range(n_rows):
        row = mat[i]
        fin = row[np.isfinite(row)]
        if len(fin) == 0:
            continue
        rm = float(np.mean(fin))
        out[i] = lam * rm + (1.0 - lam) * prev
        prev = out[i]
    return out


def ewma_point_sigmas(n: np.ndarray, sigma: float, lam: float) -> np.ndarray:
    out = np.full(len(n), np.nan, dtype=np.float64)
    w_inv_n = 0.0
    for i, ni in enumerate(n):
        if ni > 0:
            w_inv_n = ((1.0 - lam) ** 2) * w_inv_n + 1.0 / float(ni)
        if w_inv_n > 0.0:
            out[i] = sigma * lam * math.sqrt(w_inv_n)
    return out


def g_chart_probability_limit(alpha: float, p: float) -> float:
    """Mirror `.gChartProbabilityLimit(alpha, p)` (geometric interpolated quantile)."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    # R's qgeom(alpha, prob=p) is number of failures before 1st success: F(k) = 1 - (1-p)^(k+1)
    # scipy.stats.geom.ppf(alpha, p) is number of trials (>=1), so Ga = ppf - 1
    ga = max(0, int(stats.geom.ppf(alpha, p)) - 1)
    # log S(Ga) = log P(X > Ga - 1) = Ga * log(1 - p)
    log_sa = ga * math.log1p(-p)
    g_val = ga - math.expm1(math.log1p(-alpha) - log_sa) / p
    return max(0.0, g_val - 1.0)


def g_chart_statistics(intervals: np.ndarray, phase2_proportion: float | None = None) -> dict[str, float]:
    fin = intervals[np.isfinite(intervals)]
    n = len(fin)
    mean_int = float(np.mean(fin)) if n > 0 else float("nan")
    if phase2_proportion is None:
        p = ((n - 1.0) / n) / (mean_int + 1.0) if (n > 0 and math.isfinite(mean_int)) else float("nan")
    else:
        p = float(phase2_proportion)
    cl = g_chart_probability_limit(0.5, p) if math.isfinite(p) else float("nan")
    lcl = g_chart_probability_limit(0.00135, p) if math.isfinite(p) else float("nan")
    ucl = g_chart_probability_limit(0.99865, p) if math.isfinite(p) else float("nan")
    return {"p": p, "CL": cl, "UCL": ucl, "LCL": lcl}


# ---------------------------------------------------------------------------
# Unit-free Distribution Parameter Estimation (8 distributions, matching R)
# ---------------------------------------------------------------------------


def _qc_spread(data: np.ndarray) -> float:
    s = js.safe_std(data, ddof=1) if len(data) > 1 else 1.0
    return s if (math.isfinite(s) and s > 0.0) else 1.0


def _qc_unit_scale(data: np.ndarray) -> float:
    abs_d = np.abs(data)
    for cand in (float(np.median(abs_d)), float(np.max(abs_d))):
        if math.isfinite(cand) and cand > 0.0:
            return cand
    return 1.0


def qc_gamma_mle(data: np.ndarray, fix_arg: dict[str, float] | None = None) -> tuple[float, float]:
    """Exact mirror of `.qcGammaMle(data, fix.arg)` using Minka + Jensen-gap + asymptotic series."""
    arr = np.asarray(data, dtype=np.float64)
    if len(arr) == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("The gamma distribution needs positive, finite data.")
    fix = fix_arg or {}
    mean_d = float(np.mean(arr))
    if "shape" in fix and fix["shape"] is not None:
        sh = float(fix["shape"])
        return sh, sh / mean_d
    if "rate" in fix and fix["rate"] is not None:
        rate = float(fix["rate"])
        target = float(np.mean(np.log(rate * arr)))
        # Solve digamma(exp(t)) - target = 0
        lo, hi = -20.0, 20.0
        while float(special.digamma(math.exp(lo))) > target:
            lo -= 10.0
        while float(special.digamma(math.exp(hi))) < target:
            hi += 10.0
        log_sh = optimize.brentq(lambda t: float(special.digamma(math.exp(t))) - target, lo, hi, xtol=1e-12, maxiter=1000)
        return math.exp(log_sh), rate

    dev = (arr - mean_d) / mean_d
    if float(np.max(np.abs(dev))) < 0.001:
        def _h(u: np.ndarray | float) -> Any:
            return (u ** 2) * (0.5 + u * (-1.0 / 3.0 + u * (0.25 - u / 5.0)))
        log_ratio = float(np.mean(_h(dev)) - _h(float(np.mean(dev))))
    else:
        log_rel = np.empty_like(dev)
        near_zero = dev <= -0.5
        log_rel[near_zero] = np.log(arr[near_zero]) - math.log(mean_d)
        log_rel[~near_zero] = np.log1p(dev[~near_zero])
        log_ratio = math.log1p(float(np.mean(dev))) - float(np.mean(log_rel))

    if not (log_ratio > 0.0):
        raise ValueError("The data do not vary, so the gamma shape cannot be estimated.")

    def log_minus_digamma(sh: float) -> float:
        if sh < 1e3:
            return math.log(sh) - float(special.digamma(sh))
        inv = 1.0 / sh
        inv2 = inv * inv
        return 0.5 * inv + inv2 / 12.0 - (inv2 * inv2) / 120.0 + (inv2 * inv2 * inv2) / 252.0

    start = (3.0 - log_ratio + math.sqrt((log_ratio - 3.0) ** 2 + 24.0 * log_ratio)) / (12.0 * log_ratio)
    lo = math.log(max(start, 1e-12)) - 2.0
    hi = math.log(max(start, 1e-12)) + 2.0
    while log_minus_digamma(math.exp(lo)) < log_ratio:
        lo -= 5.0
    while log_minus_digamma(math.exp(hi)) > log_ratio:
        hi += 5.0
    log_sh = optimize.brentq(lambda t: log_minus_digamma(math.exp(t)) - log_ratio, lo, hi, xtol=1e-12, maxiter=1000)
    sh = math.exp(log_sh)
    return sh, sh / mean_d


def _elnorm3_start(data: np.ndarray) -> tuple[float, float, float]:
    """Cohen (1951) / EnvStats::elnorm3 style initial estimate for 3-parameter lognormal."""
    x = np.sort(np.asarray(data, dtype=np.float64))
    x_min = float(x[0])
    spread = _qc_spread(x)
    # Profile log-likelihood over threshold gamma < x_min
    def neg_profile_ll(gamma: float) -> float:
        shifted = x - gamma
        if np.any(shifted <= 0.0):
            return 1e30
        lx = np.log(shifted)
        mu = float(np.mean(lx))
        s2 = float(np.mean((lx - mu) ** 2))
        if s2 <= 1e-18:
            return 1e30
        n = len(x)
        return 0.5 * n * (math.log(2.0 * math.pi * s2) + 1.0) + float(np.sum(lx))

    # Search threshold on transformed u = log(x_min - gamma)
    best_g = x_min - 0.1 * spread
    best_ll = neg_profile_ll(best_g)
    for mult in (1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        g = x_min - mult * spread
        val = neg_profile_ll(g)
        if val < best_ll:
            best_ll = val
            best_g = g
    res = optimize.minimize_scalar(
        lambda u: neg_profile_ll(x_min - math.exp(u)),
        bounds=(math.log(1e-8 * spread), math.log(50.0 * spread)),
        method="bounded",
    )
    g_opt = x_min - math.exp(float(res.x)) if res.success and float(res.fun) < best_ll else best_g
    lx = np.log(x - g_opt)
    mu = float(np.mean(lx))
    sd = js.safe_std(lx, ddof=1) if len(lx) > 1 else 1.0
    return mu, max(sd, 1e-6), g_opt


def distribution_parameters(
    data: np.ndarray,
    distribution: str,
    fix_arg: dict[str, float] | None = None,
) -> dict[str, float]:
    """Mirror `.distributionParameters(data, distribution, fix.arg)` from `commonQualityControl.R`.

    Returns dict with keys `beta`, `theta`, and (for 3-parameter distributions) `threshold`.
    """
    arr = np.asarray(data, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    fix = {k: float(v) for k, v in (fix_arg or {}).items() if v is not None}

    if distribution in ("weibull", "lognormal", "gamma", "loglogistic") and np.any(arr <= 0.0):
        raise ValueError(
            f"The parameters could not be estimated. The {distribution} distribution requires all measurements "
            "to be greater than zero. Consider a transformation that yields positive measurements."
        )

    n = len(arr)
    if n == 0:
        raise ValueError("No finite measurements available for distribution fitting.")

    if distribution == "lognormal":
        lx = np.log(arr)
        if "meanlog" in fix and "sdlog" in fix:
            return {"beta": fix["meanlog"], "theta": fix["sdlog"]}
        if not fix:
            # EnvStats::elnorm MVUE uses ddof=1 for sdlog
            mu_lx, sd_lx = js.safe_mean_and_std(lx, ddof=1)
            return {"beta": mu_lx, "theta": sd_lx}
        # MLE with one fixed argument (closed form!)
        if "meanlog" in fix:
            mu = fix["meanlog"]
            sd = math.sqrt(float(np.mean((lx - mu) ** 2)))
            return {"beta": mu, "theta": sd}
        sd = fix["sdlog"]
        mu = float(np.mean(lx))
        return {"beta": mu, "theta": sd}

    if distribution == "weibull":
        if "shape" in fix and "scale" in fix:
            return {"beta": fix["shape"], "theta": fix["scale"]}
        us = _qc_unit_scale(arr)
        xs = arr / us
        if "shape" in fix:
            sh = fix["shape"]
            sc = (float(np.mean(xs ** sh)) ** (1.0 / sh)) * us
            return {"beta": sh, "theta": sc}
        if "scale" in fix:
            sc_s = fix["scale"] / us

            def nll_sh(log_sh: float) -> float:
                sh = math.exp(log_sh)
                z = xs / sc_s
                return -float(np.sum(math.log(sh) - math.log(sc_s) + (sh - 1.0) * np.log(z) - (z ** sh)))

            res = optimize.minimize_scalar(nll_sh, bounds=(-5.0, 5.0), method="bounded")
            return {"beta": math.exp(float(res.x)), "theta": fix["scale"]}
        # Free Weibull MLE: profile over shape k in log-space (overflow-free for any dynamic range)
        lx = np.log(xs)
        mean_lx = float(np.mean(lx))

        def score_eq(log_k: float) -> float:
            k = math.exp(log_k)
            log_xk = k * lx
            m = float(np.max(log_xk))
            if not math.isfinite(m):
                return 1e10
            w = np.exp(log_xk - m)
            denom = float(np.sum(w))
            if denom <= 0.0 or not math.isfinite(denom):
                return 1e10
            return float(np.sum(w * lx) / denom - mean_lx - 1.0 / k)

        lo, hi = -4.0, 4.0
        while score_eq(lo) > 0.0 and lo > -12.0:
            lo -= 2.0
        while score_eq(hi) < 0.0 and hi < 12.0:
            hi += 2.0
        log_k = optimize.brentq(score_eq, lo, hi, xtol=1e-12, maxiter=1000)
        k = math.exp(log_k)
        log_xk = k * lx
        m = float(np.max(log_xk))
        log_mean_xk = m + math.log(float(np.mean(np.exp(log_xk - m))))
        sc = math.exp(log_mean_xk / k) * us
        return {"beta": k, "theta": sc}

    if distribution == "3ParameterLognormal":
        if "meanlog" in fix and "sdlog" in fix and "threshold" in fix:
            return {"beta": fix["meanlog"], "theta": fix["sdlog"], "threshold": fix["threshold"]}
        x_min = float(np.min(arr))
        if "threshold" in fix and fix["threshold"] >= x_min:
            raise ValueError(
                f"The parameters could not be estimated: the historical threshold ({fix['threshold']}) "
                f"must be smaller than the smallest observation ({x_min})."
            )
        mu0, sd0, th0 = _elnorm3_start(arr)
        if "threshold" in fix:
            th = fix["threshold"]
            lx = np.log(arr - th)
            mu = fix.get("meanlog", float(np.mean(lx)))
            sd = fix.get("sdlog", math.sqrt(float(np.mean((lx - mu) ** 2))))
            return {"beta": mu, "theta": sd, "threshold": th}
        # Free threshold (and optionally fixed meanlog or sdlog)
        free_names = [k for k in ("meanlog", "sdlog", "threshold") if k not in fix]
        p0_map = {"meanlog": mu0, "sdlog": math.log(max(sd0, 1e-8)), "threshold": math.log(max(x_min - th0, 1e-8))}
        x0 = np.array([p0_map[k] for k in free_names], dtype=np.float64)

        def nll_ln3(p: np.ndarray) -> float:
            vals = dict(fix)
            for name, v in zip(free_names, p):
                if name == "meanlog":
                    vals[name] = float(v)
                elif name == "sdlog":
                    vals[name] = math.exp(float(v))
                else:
                    vals[name] = x_min - math.exp(float(v))
            shifted = arr - vals["threshold"]
            if np.any(shifted <= 0.0) or vals["sdlog"] <= 0.0:
                return 1e30
            lx = np.log(shifted)
            z = (lx - vals["meanlog"]) / vals["sdlog"]
            return float(np.sum(lx + math.log(vals["sdlog"]) + 0.5 * math.log(2.0 * math.pi) + 0.5 * (z ** 2)))

        res = optimize.minimize(nll_ln3, x0, method="Nelder-Mead", options={"maxiter": 10000, "xatol": 1e-9, "fatol": 1e-9})
        vals = dict(fix)
        for name, v in zip(free_names, res.x):
            if name == "meanlog":
                vals[name] = float(v)
            elif name == "sdlog":
                vals[name] = math.exp(float(v))
            else:
                vals[name] = x_min - math.exp(float(v))
        if vals["threshold"] >= x_min:
            raise ValueError("The parameters could not be estimated for the 3-parameter lognormal distribution.")
        return {"beta": vals["meanlog"], "theta": vals["sdlog"], "threshold": vals["threshold"]}

    if distribution == "3ParameterWeibull":
        if "shape" in fix and "scale" in fix and "thres" in fix:
            return {"beta": fix["shape"], "theta": fix["scale"], "threshold": fix["thres"]}
        x_min = float(np.min(arr))
        if "thres" in fix:
            th_f = fix["thres"]
            if th_f > x_min or (th_f == x_min and fix.get("shape") != 1.0):
                raise ValueError(
                    f"The parameters could not be estimated: the historical threshold ({th_f}) "
                    f"must be smaller than the smallest observation ({x_min})."
                )
            if th_f == x_min and fix.get("shape") == 1.0:
                sc = fix.get("scale", float(np.mean(arr - th_f)))
                return {"beta": 1.0, "theta": sc, "threshold": th_f}
            sub_fix = {k: v for k, v in fix.items() if k != "thres"}
            res_w = distribution_parameters(arr - th_f, "weibull", fix_arg=sub_fix or None)
            return {"beta": res_w["beta"], "theta": res_w["theta"], "threshold": th_f}

        us = _qc_unit_scale(arr)
        xs = arr / us
        xs_min = float(np.min(xs))
        rng = float(np.max(xs) - xs_min)
        if rng <= 0.0:
            raise ValueError("The data do not vary, so the 3-parameter Weibull cannot be estimated.")
        fix_s = dict(fix)
        if "scale" in fix_s:
            fix_s["scale"] = fix_s["scale"] / us

        # Optimize on unconstrained parameterization (log_shape, log_scale, log(xs_min - thres))
        th0_s = 0.0 if xs_min > 0.0 else xs_min - 0.1 * rng
        # Initial shape/scale from Weibull on xs - th0_s
        try:
            init_w = distribution_parameters(xs - th0_s, "weibull", fix_arg=fix_s or None)
            sh0, sc0 = init_w["beta"], init_w["theta"]
        except Exception:
            sh0, sc0 = 1.5, max(rng / 2.0, 1e-3)

        free_names = [k for k in ("shape", "scale", "thres") if k not in fix_s]
        p0_map = {
            "shape": math.log(max(sh0, 0.2)),
            "scale": math.log(max(sc0, 1e-6)),
            "thres": math.log(max(xs_min - th0_s, 1e-6 * rng)),
        }
        x0 = np.array([p0_map[k] for k in free_names], dtype=np.float64)

        def nll_w3(p: np.ndarray) -> float:
            vals = dict(fix_s)
            for name, v in zip(free_names, p):
                if name in ("shape", "scale"):
                    vals[name] = math.exp(float(np.clip(v, -20.0, 20.0)))
                else:
                    vals[name] = xs_min - math.exp(float(np.clip(v, -30.0, 20.0)))
            sh, sc, th = vals["shape"], vals["scale"], vals["thres"]
            shifted = xs - th
            if np.any(shifted <= 0.0) or sh <= 0.0 or sc <= 0.0:
                return 1e30
            # Penalize shape <= 1 when threshold is free (matches R's degeneracy guard)
            if "thres" not in fix_s and sh <= 1.0001:
                return 1e25 + (1.0001 - sh) * 1e20
            z = shifted / sc
            return -float(np.sum(math.log(sh) - math.log(sc) + (sh - 1.0) * np.log(z) - (z ** sh)))

        res = optimize.minimize(nll_w3, x0, method="Nelder-Mead", options={"maxiter": 10000, "xatol": 1e-9, "fatol": 1e-9})
        vals = dict(fix_s)
        for name, v in zip(free_names, res.x):
            if name in ("shape", "scale"):
                vals[name] = math.exp(float(np.clip(v, -20.0, 20.0)))
            else:
                vals[name] = xs_min - math.exp(float(np.clip(v, -30.0, 20.0)))
        sh = vals["shape"]
        sc = vals["scale"] * us
        th = vals["thres"] * us
        if ("thres" not in fix and sh <= 1.0) or th >= x_min:
            raise ValueError("The parameters could not be estimated for the 3-parameter Weibull distribution.")
        return {"beta": sh, "theta": sc, "threshold": th}

    if distribution == "gamma":
        if "shape" in fix and "rate" in fix:
            return {"beta": fix["shape"], "theta": 1.0 / fix["rate"]}
        sh, rate = qc_gamma_mle(arr, fix_arg=fix or None)
        return {"beta": sh, "theta": 1.0 / rate}

    if distribution == "exponential":
        if "rate" in fix:
            return {"beta": float("nan"), "theta": 1.0 / fix["rate"]}
        return {"beta": float("nan"), "theta": float(np.mean(arr))}

    if distribution == "logistic":
        if "location" in fix and "scale" in fix:
            return {"beta": fix["location"], "theta": fix["scale"]}
        center = float(np.mean(arr))
        spread = _qc_spread(arr)
        zs = (arr - center) / spread
        fix_s = {}
        if "location" in fix:
            fix_s["location"] = (fix["location"] - center) / spread
        if "scale" in fix:
            fix_s["scale"] = fix["scale"] / spread
        free_names = [k for k in ("location", "scale") if k not in fix_s]
        p0_map = {"location": 0.0, "scale": math.log(math.sqrt(3.0) / math.pi)}
        x0 = np.array([p0_map[k] for k in free_names], dtype=np.float64)

        def nll_logis(p: np.ndarray) -> float:
            vals = dict(fix_s)
            for name, v in zip(free_names, p):
                vals[name] = float(v) if name == "location" else math.exp(float(np.clip(v, -20.0, 20.0)))
            loc, sc = vals["location"], vals["scale"]
            u = (zs - loc) / sc
            # -log pdf = log(sc) + u + 2*log(1 + exp(-u)) = log(sc) + |u| + 2*log1p(exp(-|u|))
            au = np.abs(u)
            return float(np.sum(math.log(sc) + au + 2.0 * np.log1p(np.exp(-au))))

        res = optimize.minimize(nll_logis, x0, method="BFGS")
        vals = dict(fix_s)
        for name, v in zip(free_names, res.x):
            vals[name] = float(v) if name == "location" else math.exp(float(np.clip(v, -20.0, 20.0)))
        loc_out = fix.get("location", vals["location"] * spread + center)
        sc_out = fix.get("scale", vals["scale"] * spread)
        return {"beta": loc_out, "theta": sc_out}

    if distribution == "loglogistic":
        # Note R convention: flexsurv::dllogis(x, shape, scale) -> beta = log(scale), theta = 1/shape
        # Log(X) ~ Logistic(location = log(scale), scale = 1/shape)
        if "shape" in fix and "scale" in fix:
            return {"beta": math.log(fix["scale"]), "theta": 1.0 / fix["shape"]}
        log_fix: dict[str, float] = {}
        if "scale" in fix:
            log_fix["location"] = math.log(fix["scale"])
        if "shape" in fix:
            log_fix["scale"] = 1.0 / fix["shape"]
        res_logis = distribution_parameters(np.log(arr), "logistic", fix_arg=log_fix or None)
        return {"beta": res_logis["beta"], "theta": res_logis["theta"]}

    raise ValueError(f"Unknown distribution: {distribution}")


# ---------------------------------------------------------------------------
# Full Control Chart Engine (mirrors .controlChart_calculations / _table / _plotting)
# ---------------------------------------------------------------------------


def control_chart_label_value(x: float, decimals: int = 3) -> str:
    """Mirror `.controlChartLabelValue(x, decimals)` from `commonQualityControl.R`."""
    if x is None or not math.isfinite(x):
        return ""
    if x != 0.0 and abs(x) < 10.0 ** (1 - decimals):
        return f"{x:.3g}"
    val = round(x, decimals) + 0.0
    s = f"{val:.{decimals}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def control_chart_calculations(
    mat: np.ndarray,
    plot_type: str,
    *,
    rule_list: dict[str, dict[str, Any] | None] | None = None,
    stages: list[str | None] | None = None,
    xbar_sd_type: Literal["r", "s", "pooled"] = "r",
    n_sigmas_control_limits: float = 3.0,
    phase2: bool = False,
    phase2_mu: float | None = None,
    phase2_sd: float | None = None,
    fixed_subgroup_size: int | None = None,
    warning_limits: bool = False,
    moving_range_length: int = 2,
    stages_separate_calculation: bool = True,
    stages_as_runs: bool = True,
    unbiasing_constant_used: bool = True,
    cusum_shift_size: float = 0.5,
    cusum_target: float = 0.0,
    ewma_lambda: float = 0.3,
    phase2_g_proportion: float | None = None,
    t_chart_distribution: str = "weibull",
    phase2_t_shape: float = 1.0,
    phase2_t_scale: float = 3.0,
) -> dict[str, Any]:
    """Mirror `.controlChart_calculations` for xBar, R, I, MR, MMR, s, cusum, ewma, g, t."""
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    n_rows = mat.shape[0]
    has_stages = stages is not None and len(stages) == n_rows
    eff_stages: list[str | None] = list(stages) if has_stages else ["1"] * n_rows
    stage_idx = qc_stage_index(eff_stages, runs=stages_as_runs)
    n_stages = int(np.max(stage_idx)) if len(stage_idx) > 0 else 0

    stage_has_obs = [
        bool(np.any(np.isfinite(mat[stage_idx == st])))
        for st in range(1, n_stages + 1)
    ]
    last_observed_stage = max((st for st, ok in enumerate(stage_has_obs, 1) if ok), default=0)
    stage_names = [
        str(eff_stages[int(np.where(stage_idx == st)[0][0])]) if eff_stages[int(np.where(stage_idx == st)[0][0])] is not None else ""
        for st in range(1, n_stages + 1)
    ]

    point_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []
    cl_labels: list[dict[str, Any]] = []
    stage_labels: list[dict[str, Any]] = []
    stage_violations: list[dict[str, Any]] = []
    empty_stages: list[str] = []
    last_sigma = float("nan")
    max_sub_so_far = 0

    for st in range(1, n_stages + 1):
        rows_mask = stage_idx == st
        st_mat = mat[rows_mask]
        st_name = stage_names[st - 1]
        st_err_label = st_name if has_stages else None
        st_n_rows = st_mat.shape[0]

        uwl1 = lwl1 = uwl2 = lwl2 = None

        if plot_type in ("I", "MR", "MMR"):
            if plot_type == "MMR":
                vec = np.array(
                    [float(np.mean(r[np.isfinite(r)])) if np.any(np.isfinite(r)) else np.nan for r in st_mat],
                    dtype=np.float64,
                )
            else:
                vec = st_mat.ravel()
            k = max(2, int(moving_range_length))
            mr_info = moving_range_sigma(vec, k, stage=st_err_label)
            sigma = mr_info["sigma"]
            last_sigma = sigma
            if plot_type == "I":
                proc_mean = float(np.nanmean(vec))
                plot_stat = vec.copy()
                center_arr = np.full(len(plot_stat), proc_mean, dtype=np.float64)
                lcl_arr = np.full(len(plot_stat), proc_mean - n_sigmas_control_limits * sigma, dtype=np.float64)
                ucl_arr = np.full(len(plot_stat), proc_mean + n_sigmas_control_limits * sigma, dtype=np.float64)
            else:
                mr_ranges = mr_info["ranges"]
                plot_stat = np.concatenate([np.full(k - 1, np.nan), mr_ranges])
                l_v, u_v = control_limits(mr_info["meanMovingRange"], sigma, n=[k], k=n_sigmas_control_limits, chart_type="r")
                center_arr = np.full(len(plot_stat), mr_info["meanMovingRange"], dtype=np.float64)
                lcl_arr = np.full(len(plot_stat), float(l_v[0]), dtype=np.float64)
                ucl_arr = np.full(len(plot_stat), float(u_v[0]), dtype=np.float64)

        elif plot_type == "R":
            row_n = np.sum(np.isfinite(st_mat), axis=1)
            n_eff = np.full(st_n_rows, int(fixed_subgroup_size), dtype=np.int64) if fixed_subgroup_size is not None else row_n
            if phase2 and phase2_sd is not None:
                sigma = float(phase2_sd)
            elif stages_separate_calculation:
                sigma = sd_xbar(st_mat, sd_type="r")
            else:
                sigma = sd_xbar(mat, sd_type="r")
            last_sigma = sigma
            d2s = np.array([d2_const(int(ni)) for ni in n_eff], dtype=np.float64)
            mu_vec = sigma * d2s
            ranges_arr, _ = row_ranges(st_mat, na_rm=True)
            plot_stat = np.zeros(st_n_rows, dtype=np.float64) if st_mat.shape[1] == 1 else ranges_arr
            plot_stat[row_n <= 1] = np.nan
            l_v, u_v = control_limits(sigma=sigma, n=n_eff, k=n_sigmas_control_limits, chart_type="r")
            n_spread = np.where(n_eff == 1, 0, n_eff)
            center_arr = carry_limits_over_missing_subgroups(mu_vec, n_spread)
            ucl_arr = carry_limits_over_missing_subgroups(u_v, n_spread)
            lcl_arr = carry_limits_over_missing_subgroups(l_v, n_spread)

        elif plot_type == "xBar":
            row_n = np.sum(np.isfinite(st_mat), axis=1)
            n_eff = np.full(st_n_rows, int(fixed_subgroup_size), dtype=np.int64) if fixed_subgroup_size is not None else row_n
            if phase2 and phase2_mu is not None and phase2_sd is not None:
                mu = float(phase2_mu)
                sigma = float(phase2_sd)
            elif stages_separate_calculation:
                fin_st = st_mat[np.isfinite(st_mat)]
                mu = float(np.mean(fin_st)) if len(fin_st) > 0 else float("nan")
                sigma = sd_xbar(st_mat, sd_type=xbar_sd_type, unbiasing_constant_used=unbiasing_constant_used)
            else:
                fin_all = mat[np.isfinite(mat)]
                mu = float(np.mean(fin_all)) if len(fin_all) > 0 else float("nan")
                sigma = sd_xbar(mat, sd_type=xbar_sd_type, unbiasing_constant_used=unbiasing_constant_used)
            last_sigma = sigma
            plot_stat = np.array(
                [float(np.mean(r[np.isfinite(r)])) if np.any(np.isfinite(r)) else np.nan for r in st_mat],
                dtype=np.float64,
            )
            l_v, u_v = control_limits(mu=mu, sigma=sigma, n=n_eff, k=n_sigmas_control_limits, chart_type="xbar")
            center_arr = np.full(st_n_rows, mu, dtype=np.float64)
            ucl_arr = carry_limits_over_missing_subgroups(u_v, n_eff)
            lcl_arr = carry_limits_over_missing_subgroups(l_v, n_eff)
            if warning_limits:
                l1, u1 = control_limits(mu=mu, sigma=sigma, n=n_eff, k=1.0, chart_type="xbar")
                l2, u2 = control_limits(mu=mu, sigma=sigma, n=n_eff, k=2.0, chart_type="xbar")
                uwl1 = carry_limits_over_missing_subgroups(u1, n_eff)
                lwl1 = carry_limits_over_missing_subgroups(l1, n_eff)
                uwl2 = carry_limits_over_missing_subgroups(u2, n_eff)
                lwl2 = carry_limits_over_missing_subgroups(l2, n_eff)

        elif plot_type == "s":
            row_n = np.sum(np.isfinite(st_mat), axis=1)
            n_eff = np.full(st_n_rows, int(fixed_subgroup_size), dtype=np.int64) if fixed_subgroup_size is not None else row_n
            if phase2 and phase2_sd is not None:
                sigma = float(phase2_sd)
            elif stages_separate_calculation:
                sigma = sd_xbar(st_mat, sd_type="s", unbiasing_constant_used=unbiasing_constant_used)
            else:
                sigma = sd_xbar(mat, sd_type="s", unbiasing_constant_used=unbiasing_constant_used)
            last_sigma = sigma
            plot_stat = np.array(
                [js.safe_std(r[np.isfinite(r)], ddof=1) if np.sum(np.isfinite(r)) > 1 else np.nan for r in st_mat],
                dtype=np.float64,
            )
            l_v, u_v = control_limits(sigma=sigma, n=n_eff, k=n_sigmas_control_limits, chart_type="s", unbiasing_constant_used=unbiasing_constant_used)
            if unbiasing_constant_used:
                c4s = np.array([c4_constants(int(ni))[0] for ni in n_eff], dtype=np.float64)
                c_raw = sigma * c4s
            else:
                c_raw = np.full(st_n_rows, sigma, dtype=np.float64)
            n_spread = np.where(n_eff == 1, 0, n_eff)
            center_arr = carry_limits_over_missing_subgroups(c_raw, n_spread)
            ucl_arr = carry_limits_over_missing_subgroups(u_v, n_spread)
            lcl_arr = carry_limits_over_missing_subgroups(l_v, n_spread)

        elif plot_type == "cusum":
            row_n = np.sum(np.isfinite(st_mat), axis=1)
            n_eff = np.full(st_n_rows, int(fixed_subgroup_size), dtype=np.int64) if fixed_subgroup_size is not None else row_n
            if phase2 and phase2_sd is not None:
                sigma = float(phase2_sd)
            elif np.all(n_eff <= 1):
                rm = np.array([float(np.mean(r[np.isfinite(r)])) if np.any(np.isfinite(r)) else np.nan for r in st_mat])
                sigma = moving_range_sigma(rm, moving_range_length, stage=st_err_label)["sigma"]
            else:
                sigma = sd_xbar(st_mat, sd_type=xbar_sd_type, unbiasing_constant_used=unbiasing_constant_used)
            last_sigma = sigma
            upper = cusum_points(st_mat, sigma, n_eff, cusum_target, cusum_shift_size, cu_type="upper")
            lower = cusum_points(st_mat, sigma, n_eff, cusum_target, cusum_shift_size, cu_type="lower")
            plot_stat = np.concatenate([upper, lower])
            u_one = np.where(n_eff > 0, n_sigmas_control_limits * sigma / np.sqrt(np.maximum(n_eff, 1)), np.nan)
            u_one = carry_limits_over_missing_subgroups(u_one, n_eff)
            ucl_arr = np.concatenate([u_one, u_one])
            lcl_arr = -ucl_arr
            center_arr = np.zeros(len(plot_stat), dtype=np.float64)

        elif plot_type == "ewma":
            row_n = np.sum(np.isfinite(st_mat), axis=1)
            n_eff = np.full(st_n_rows, int(fixed_subgroup_size), dtype=np.int64) if fixed_subgroup_size is not None else row_n
            if phase2 and phase2_sd is not None:
                sigma = float(phase2_sd)
            elif np.all(n_eff <= 1):
                rm = np.array([float(np.mean(r[np.isfinite(r)])) if np.any(np.isfinite(r)) else np.nan for r in st_mat])
                sigma = moving_range_sigma(rm, moving_range_length, stage=st_err_label)["sigma"]
            else:
                sigma = sd_xbar(st_mat, sd_type=xbar_sd_type, unbiasing_constant_used=unbiasing_constant_used)
            last_sigma = sigma
            plot_stat = ewma_plot_statistic(st_mat, ewma_lambda)
            fin_st = st_mat[np.isfinite(st_mat)]
            ctr_val = float(np.mean(fin_st)) if len(fin_st) > 0 else float("nan")
            pt_sigmas = ewma_point_sigmas(n_eff, sigma, ewma_lambda)
            center_arr = np.full(st_n_rows, ctr_val, dtype=np.float64)
            ucl_arr = ctr_val + pt_sigmas * n_sigmas_control_limits
            lcl_arr = ctr_val - pt_sigmas * n_sigmas_control_limits

        elif plot_type == "g":
            plot_stat = st_mat.ravel().copy()
            g_res = g_chart_statistics(plot_stat, phase2_proportion=phase2_g_proportion if phase2 else None)
            center_arr = np.full(len(plot_stat), g_res["CL"], dtype=np.float64)
            ucl_arr = np.full(len(plot_stat), g_res["UCL"], dtype=np.float64)
            lcl_arr = np.full(len(plot_stat), g_res["LCL"], dtype=np.float64)
            last_sigma = g_res["p"]

        elif plot_type == "t":
            plot_stat = st_mat.ravel().copy()
            pos = plot_stat[np.isfinite(plot_stat) & (plot_stat > 0.0)]
            if len(pos) > 0:
                plot_stat[np.isfinite(plot_stat) & (plot_stat == 0.0)] = float(np.min(pos)) / 2.0
            if not phase2:
                pars = distribution_parameters(plot_stat[np.isfinite(plot_stat)], t_chart_distribution)
                sh = 1.0 if t_chart_distribution == "exponential" else pars["beta"]
                sc = pars["theta"]
            else:
                sh = 1.0 if t_chart_distribution == "exponential" else float(phase2_t_shape)
                sc = float(phase2_t_scale)
            c_val = float(stats.weibull_min.ppf(0.5, c=sh, scale=sc))
            u_val = float(stats.weibull_min.ppf(float(stats.norm.cdf(3.0)), c=sh, scale=sc))
            l_val = float(stats.weibull_min.ppf(float(stats.norm.cdf(-3.0)), c=sh, scale=sc))
            center_arr = np.full(len(plot_stat), c_val, dtype=np.float64)
            ucl_arr = np.full(len(plot_stat), u_val, dtype=np.float64)
            lcl_arr = np.full(len(plot_stat), l_val, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported control chart plotType: {plot_type}")

        # Subgroup x positions
        if plot_type == "cusum":
            n_half = len(plot_stat) // 2
            sub_one = np.arange(max_sub_so_far + 1, max_sub_so_far + n_half + 1, dtype=np.int64)
            subgroups = np.concatenate([sub_one, sub_one])
            stage_max_x = int(sub_one[-1]) if len(sub_one) else max_sub_so_far
        else:
            subgroups = np.arange(max_sub_so_far + 1, max_sub_so_far + len(plot_stat) + 1, dtype=np.int64)
            stage_max_x = int(subgroups[-1]) if len(subgroups) else max_sub_so_far

        sep_line = float(max_sub_so_far) + 0.5 if st > 1 else None
        lbl_x = (float(max_sub_so_far) + float(stage_max_x)) / 2.0 if st > 1 else (float(stage_max_x) / 2.0 + 0.5)
        stage_labels.append({"x": lbl_x, "label": st_name, "separationLine": sep_line})
        max_sub_so_far = stage_max_x

        # Rules evaluation
        nl = nelson_laws(plot_stat, center_arr, ucl_arr, lcl_arr, n_sigmas_control_limits, rule_list or {})
        red_set = set(nl["redPoints"])
        n_fin = int(np.sum(np.isfinite(plot_stat)))
        dot_colors: list[str] = []
        for idx_0 in range(len(plot_stat)):
            if not np.isfinite(plot_stat[idx_0]):
                dot_colors.append("missing")
            elif n_fin > 1:
                dot_colors.append("violation" if (idx_0 + 1) in red_set else "normal")
            else:
                is_red = (np.isfinite(ucl_arr[idx_0]) and plot_stat[idx_0] > ucl_arr[idx_0]) or (
                    np.isfinite(lcl_arr[idx_0]) and plot_stat[idx_0] < lcl_arr[idx_0]
                )
                dot_colors.append("violation" if is_red else "normal")
        # Mirror R: if more than half of points are violations, suppress red dots
        if sum(1 for c in dot_colors if c == "violation") > len(plot_stat) / 2.0:
            dot_colors = ["missing" if c == "missing" else "normal" for c in dot_colors]

        if not stage_has_obs[st - 1]:
            center_arr = np.full_like(center_arr, np.nan)
            ucl_arr = np.full_like(ucl_arr, np.nan)
            lcl_arr = np.full_like(lcl_arr, np.nan)
            if has_stages:
                same_idx = [j for j, nm in enumerate(stage_names, 1) if nm == st_name]
                ename = f"{st_name} (occurrence {same_idx.index(st) + 1})" if len(same_idx) > 1 else st_name
                if ename not in empty_stages:
                    empty_stages.append(ename)

        for idx_0 in range(len(plot_stat)):
            series_tag = "normal"
            if plot_type == "cusum":
                series_tag = "upper" if idx_0 < len(plot_stat) // 2 else "lower"
            point_rows.append(
                {
                    "subgroup": int(subgroups[idx_0]),
                    "plotStatistic": float(plot_stat[idx_0]) if np.isfinite(plot_stat[idx_0]) else None,
                    "stage": st,
                    "stageLabel": st_name,
                    "status": dot_colors[idx_0],
                    "series": series_tag,
                }
            )

        # Control limit step rows (for cusum take first half only so step lines aren't duplicated)
        cl_len = len(plot_stat) // 2 if plot_type == "cusum" else len(plot_stat)
        for idx_0 in range(cl_len):
            row_cl: dict[str, Any] = {
                "subgroup": float(subgroups[idx_0]) - 0.5,
                "stage": st,
                "LCL": float(lcl_arr[idx_0]) if np.isfinite(lcl_arr[idx_0]) else None,
                "UCL": float(ucl_arr[idx_0]) if np.isfinite(ucl_arr[idx_0]) else None,
                "center": float(center_arr[idx_0]) if np.isfinite(center_arr[idx_0]) else None,
            }
            if warning_limits and uwl1 is not None and lwl1 is not None and uwl2 is not None and lwl2 is not None:
                row_cl["UWL1"] = float(uwl1[idx_0]) if np.isfinite(uwl1[idx_0]) else None
                row_cl["LWL1"] = float(lwl1[idx_0]) if np.isfinite(lwl1[idx_0]) else None
                row_cl["UWL2"] = float(uwl2[idx_0]) if np.isfinite(uwl2[idx_0]) else None
                row_cl["LWL2"] = float(lwl2[idx_0]) if np.isfinite(lwl2[idx_0]) else None
            cl_rows.append(row_cl)
        if cl_len > 0:
            last_cl_row = dict(cl_rows[-1])
            last_cl_row["subgroup"] = float(subgroups[cl_len - 1]) + 0.5
            cl_rows.append(last_cl_row)

        if stage_has_obs[st - 1] and (stages_separate_calculation or st == last_observed_stage):
            last_c = float(center_arr[cl_len - 1]) if cl_len > 0 else float("nan")
            last_l = float(lcl_arr[cl_len - 1]) if cl_len > 0 else float("nan")
            last_u = float(ucl_arr[cl_len - 1]) if cl_len > 0 else float("nan")
            is_last = st == n_stages
            lx = float(stage_max_x) + 0.7 if is_last else float(stage_max_x) + 0.5
            for kind_name, prefix, yv in (("CL", "CL = ", last_c), ("LCL", "LCL = ", last_l), ("UCL", "UCL = ", last_u)):
                if math.isfinite(yv):
                    txt = f"{prefix}{control_chart_label_value(yv)}" if is_last else control_chart_label_value(yv)
                    cl_labels.append({"x": lx, "y": yv, "label": txt, "stage": st, "kind": kind_name})

        lower_flags = [
            (plot_type == "cusum" and idx_0 >= len(plot_stat) // 2)
            for idx_0 in range(len(plot_stat))
        ]
        stage_violations.append(
            {
                "points": nl["violationList"],
                "subgroups": [int(v) for v in subgroups],
                "lowerCusum": lower_flags,
                "stage": st_name,
            }
        )

    # Map stage-local indices to global chart positions (mirrors commonQualityControl.R:1215-1228)
    n_upper_total = len(point_rows) // 2
    table_list: list[dict[str, Any]] = []
    for sv in stage_violations:
        st_tbl: dict[str, list[Any]] = {}
        for tkey, pts in sv["points"].items():
            mapped: list[int] = []
            for p_idx in pts:
                p0 = p_idx - 1
                if 0 <= p0 < len(sv["subgroups"]):
                    pos = sv["subgroups"][p0] + (n_upper_total if sv["lowerCusum"][p0] else 0)
                    mapped.append(int(pos))
            st_tbl[tkey] = mapped
        max_len = max((len(v) for v in st_tbl.values()), default=0)
        if max_len > 0:
            st_tbl["stage"] = [sv["stage"]] * max_len
            for k in list(st_tbl.keys()):
                if len(st_tbl[k]) < max_len:
                    st_tbl[k] = st_tbl[k] + [None] * (max_len - len(st_tbl[k]))
        table_list.append(st_tbl)

    return {
        "pointData": point_rows,
        "clData": cl_rows,
        "clLabels": cl_labels,
        "stageLabels": stage_labels,
        "violationTable": table_list,
        "sd": last_sigma,
        "emptyStages": empty_stages,
        "nPoints": len(point_rows),
        "hasStages": has_stages,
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
    "cusum": "cumulative sum",
    "ewma": "exponentially weighted moving average",
    "g": "g",
    "t": "t",
}


def build_control_chart_table(
    calc: dict[str, Any],
    plot_type: str,
    *,
    stage_title: str = "",
    table_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Return `(title, columns, rows, footnotes)` ready for `report.table(...)`."""
    t_name = _PLOT_TYPE_TABLE_NAMES.get(plot_type, plot_type)
    title = f"Test results for {t_name} chart"
    v_list = calc["violationTable"]
    n_points = int(calc["nPoints"])
    has_stages = bool(stage_title)

    # Combine across stages
    combined: dict[str, list[Any]] = {}
    for st_tbl in v_list:
        if not any(len(v) > 0 for k, v in st_tbl.items() if k != "stage"):
            continue
        for k, vals in st_tbl.items():
            combined.setdefault(k, []).extend(vals)

    active_tests = [
        k for k in _TEST_TITLES
        if k in combined and any(v is not None for v in combined[k])
    ]
    if not active_tests:
        return {
            "title": title,
            "columns": [jasp.TableColumn(key="noViolations", label="Tests", type="string")],
            "rows": [{"noViolations": "No test violations occurred."}],
            "footnotes": [],
        }

    n_rows = max(len(combined[k]) for k in active_tests)
    cols: list[jasp.TableColumn] = []
    if has_stages:
        cols.append(jasp.TableColumn(key="stage", label=stage_title, type="string"))
    for k in active_tests:
        cols.append(jasp.TableColumn(key=k, label=_TEST_TITLES[k], type="string"))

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

    return {
        "title": title,
        "columns": cols,
        "rows": rows,
        "footnotes": [jasp.Footnote(id="failed_points", text="Points where a test failed.")],
    }


def build_control_chart_plot(
    calc: dict[str, Any],
    plot_type: str,
    *,
    x_axis_title: str = "Sample",
    y_axis_title: str | None = None,
    phase2: bool = False,
    warning_limits: bool = False,
    specification_limits: tuple[float | None, float | None, float | None] | None = None,
    g_and_t_unit: str = "days",
    axis_labels: Sequence[str] | None = None,
    is_temporal_labels: bool = False,
    y_unit: str | None = None,
    title: str = "",
    width: int = 560,
    height: int = 320,
) -> alt.Chart | alt.LayerChart:
    """Build a clean, theme-free Vega-Lite v6 control chart matching Classic JASP layout."""
    if y_axis_title is None:
        if plot_type in ("g", "t"):
            unit_s = g_and_t_unit[:1].upper() + g_and_t_unit[1:]
            y_axis_title = f"{unit_s} between events"
        else:
            y_axis_title = {
                "xBar": "Sample average",
                "R": "Sample range",
                "I": "Individual value",
                "MR": "Moving range",
                "MMR": "Moving range of subgroup mean",
                "s": "Sample std. dev.",
                "cusum": "Cumulative sum",
                "ewma": "Exponentially weighted moving average",
            }.get(plot_type, "Statistic")
    if y_unit and plot_type not in ("g", "t"):
        y_axis_title = append_unit_to_title(y_axis_title, y_unit)

    pts_valid = [r for r in calc["pointData"] if r["plotStatistic"] is not None]
    cl_rows = calc["clData"]
    layers: list[alt.Chart] = []

    # Compute clean x/y bounds
    all_x = [int(r["subgroup"]) for r in calc["pointData"]] or [1]
    min_x = min(all_x)
    max_x = max(all_x)
    raw_cl_labels = list(calc.get("clLabels") or [])
    right_cl_labels = [r for r in raw_cl_labels if float(r["x"]) > max_x + 0.55]
    inner_cl_labels = [r for r in raw_cl_labels if float(r["x"]) <= max_x + 0.55]
    has_stages = bool(calc.get("hasStages") and calc.get("stageLabels"))
    has_inner_caps = has_stages and len(inner_cl_labels) > 0

    span_x = max(1, max_x - min_x)
    if right_cl_labels:
        x_domain = [min_x - 0.5, max_x + max(2.2, span_x * 0.20)]
    else:
        x_domain = [min_x - 0.5, max_x + 0.5]

    all_y: list[float] = [float(r["plotStatistic"]) for r in pts_valid]
    for r in cl_rows:
        for k in ("LCL", "UCL", "center"):
            if r.get(k) is not None and math.isfinite(r[k]):
                all_y.append(float(r[k]))
    if specification_limits is not None:
        for v in specification_limits:
            if v is not None and math.isfinite(v):
                all_y.append(float(v))
    if all_y:
        ymin, ymax = min(all_y), max(all_y)
        span_y = ymax - ymin if ymax > ymin else 1.0
        top_pad = 0.26 * span_y if has_inner_caps else (0.16 * span_y if has_stages else 0.10 * span_y)
        y_domain = [ymin - 0.08 * span_y, ymax + top_pad]
    else:
        ymin, ymax, span_y = 0.0, 1.0, 1.0
        y_domain = [0.0, 1.0]

    x_axis_obj = build_control_chart_x_axis(
        min_x,
        max_x,
        axis_labels=axis_labels,
        is_temporal=is_temporal_labels,
    )

    def _x_enc(field: str = "subgroup:Q") -> alt.X:
        return alt.X(
            field,
            title=x_axis_title,
            scale=alt.Scale(domain=x_domain, nice=False),
            axis=x_axis_obj,
        )

    x_enc = _x_enc("subgroup:Q")
    y_enc_cl = alt.Scale(domain=y_domain, nice=False)

    # Control limit step lines (CL green, UCL/LCL red)
    if cl_rows:
        df_cl = pl.DataFrame(cl_rows)
        dash = [0] if phase2 else [5, 4]
        for field_name, lim_label, color, sw, stroke_dash in (
            ("center", "CL", "#2ca02c", 1.8, [0]),
            ("UCL", "UCL", "#d62728", 1.8, dash),
            ("LCL", "LCL", "#d62728", 1.8, dash),
        ):
            sub_cl = df_cl.filter(pl.col(field_name).is_not_null()).with_columns(pl.lit(lim_label).alias("_lim"))
            if sub_cl.height > 0:
                kw: dict[str, Any] = {
                    "interpolate": "step-after",
                    "color": color,
                    "strokeWidth": sw,
                    "clip": True,
                }
                if stroke_dash != [0]:
                    kw["strokeDash"] = stroke_dash
                layers.append(
                    alt.Chart(sub_cl)
                    .mark_line(**kw)
                    .encode(
                        x=x_enc,
                        y=alt.Y(f"{field_name}:Q", title=y_axis_title, scale=y_enc_cl),
                        detail=alt.Detail("stage:N"),
                        tooltip=[
                            alt.Tooltip("_lim:N", title="Limit"),
                            alt.Tooltip(f"{field_name}:Q", title=y_axis_title, format=".4g"),
                        ],
                    )
                )
        if warning_limits:
            for wf in ("UWL1", "LWL1", "UWL2", "LWL2"):
                if wf in df_cl.columns:
                    sub_w = df_cl.filter(pl.col(wf).is_not_null())
                    if sub_w.height > 0:
                        layers.append(
                            alt.Chart(sub_w)
                            .mark_line(interpolate="step-after", color="#ff7f0e", strokeWidth=1.1, strokeDash=[4, 4], clip=True)
                            .encode(
                                x=x_enc,
                                y=alt.Y(f"{wf}:Q", title=y_axis_title, scale=y_enc_cl),
                                detail=alt.Detail("stage:N"),
                            )
                        )

    # Optional specification limits (LSL / Target / USL)
    if specification_limits is not None:
        lsl, target, usl = specification_limits
        for lbl_pref, yv, col in (("LSL", lsl, "#8b0000"), ("Tar.", target, "#006400"), ("USL", usl, "#8b0000")):
            if yv is not None and math.isfinite(yv):
                df_s = pl.DataFrame({"y": [float(yv)], "label": [f"{lbl_pref} = {control_chart_label_value(yv)}"]})
                layers.append(
                    alt.Chart(df_s)
                    .mark_rule(color=col, strokeWidth=1.5, clip=True)
                    .encode(y=alt.Y("y:Q", title=y_axis_title, scale=y_enc_cl))
                )

    # Stage dividers, stage headers, and non-colliding non-final stage limit captions
    if has_stages:
        stage_labels_list = list(calc["stageLabels"])
        sep_xs = [float(s["separationLine"]) for s in stage_labels_list if s.get("separationLine") is not None]
        if sep_xs:
            layers.append(
                alt.Chart(pl.DataFrame({"x": sep_xs}))
                .mark_rule(strokeDash=[3, 3], strokeWidth=1.2, clip=True)
                .encode(x=_x_enc("x:Q"))
            )
        hdr_y = ymax + (0.20 * span_y if has_inner_caps else 0.10 * span_y)
        st_lbl_df = pl.DataFrame(
            [{"x": float(s["x"]), "y": hdr_y, "label": str(s["label"])} for s in stage_labels_list]
        )
        layers.append(
            alt.Chart(st_lbl_df)
            .mark_text(fontWeight="bold", baseline="middle", clip=True)
            .encode(
                x=_x_enc("x:Q"),
                y=alt.Y("y:Q", title=y_axis_title, scale=y_enc_cl),
                text="label:N",
            )
        )
        if has_inner_caps and len(stage_labels_list) <= 3:
            cap_rows: list[dict[str, Any]] = []
            for st_idx in range(len(stage_labels_list) - 1):
                st_info = stage_labels_list[st_idx]
                st_num = st_idx + 1
                next_sep = stage_labels_list[st_idx + 1].get("separationLine")
                st_lbls = [
                    r for r in inner_cl_labels
                    if r.get("stage") == st_num
                    or (next_sep is not None and abs(float(r["x"]) - float(next_sep)) < 0.75)
                ]
                if not st_lbls:
                    continue
                by_kind: dict[str, str] = {}
                for r in st_lbls:
                    k_nm = str(r.get("kind") or "")
                    if k_nm and k_nm not in by_kind:
                        by_kind[k_nm] = str(r["label"])
                parts_txt = [f"{k_nm} {by_kind[k_nm]}" for k_nm in ("UCL", "CL", "LCL") if k_nm in by_kind]
                if not parts_txt:
                    parts_txt = [str(r["label"]) for r in st_lbls]
                cap_rows.append(
                    {
                        "x": float(st_info["x"]),
                        "y": ymax + 0.10 * span_y,
                        "label": " · ".join(parts_txt),
                    }
                )
            if cap_rows:
                layers.append(
                    alt.Chart(pl.DataFrame(cap_rows))
                    .mark_text(fontSize=9.5, opacity=0.82, baseline="middle", clip=True)
                    .encode(
                        x=_x_enc("x:Q"),
                        y=alt.Y("y:Q", title=y_axis_title, scale=y_enc_cl),
                        text="label:N",
                    )
                )

    # Data series line & points (violations highlighted red)
    if pts_valid:
        pts_enriched: list[dict[str, Any]] = []
        has_custom_labels = axis_labels is not None and len(axis_labels) > 0
        for r in pts_valid:
            rr = dict(r)
            sg_idx = int(r["subgroup"])
            if has_custom_labels and axis_labels is not None and 1 <= sg_idx <= len(axis_labels) and axis_labels[sg_idx - 1] is not None:
                rr["sampleLabel"] = jg.decode_label(str(axis_labels[sg_idx - 1]))
            else:
                rr["sampleLabel"] = str(sg_idx)
            pts_enriched.append(rr)
        df_pts = pl.DataFrame(pts_enriched)
        if plot_type == "cusum":
            layers.append(
                alt.Chart(df_pts)
                .mark_line(color="#1f77b4", strokeWidth=1.6, clip=True)
                .encode(
                    x=x_enc,
                    y=alt.Y("plotStatistic:Q", title=y_axis_title, scale=y_enc_cl),
                    detail=alt.Detail(["stage:N", "series:N"]),
                )
            )
        else:
            layers.append(
                alt.Chart(df_pts)
                .mark_line(color="#1f77b4", strokeWidth=1.6, clip=True)
                .encode(
                    x=x_enc,
                    y=alt.Y("plotStatistic:Q", title=y_axis_title, scale=y_enc_cl),
                    detail=alt.Detail("stage:N"),
                )
            )
        tt_x = (
            alt.Tooltip("sampleLabel:N", title=x_axis_title)
            if has_custom_labels
            else alt.Tooltip("subgroup:Q", title=x_axis_title)
        )
        layers.append(
            alt.Chart(df_pts)
            .mark_point(filled=True, size=65, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("plotStatistic:Q", title=y_axis_title, scale=y_enc_cl),
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(domain=["normal", "violation"], range=["#1f77b4", "#d62728"]),
                    legend=None,
                ),
                tooltip=[
                    tt_x,
                    alt.Tooltip("plotStatistic:Q", title=y_axis_title, format=".4g"),
                    alt.Tooltip("status:N", title="Status"),
                ],
            )
        )

    # Limit labels (CL / LCL / UCL) cleanly placed in the empty right margin (final stage only)
    if right_cl_labels:
        df_lbl = pl.DataFrame(right_cl_labels)
        layers.append(
            alt.Chart(df_lbl)
            .mark_text(align="left", baseline="middle", dx=4, fontSize=10, clip=True)
            .encode(
                x=_x_enc("x:Q"),
                y=alt.Y("y:Q", title=y_axis_title, scale=y_enc_cl),
                text="label:N",
            )
        )

    if not layers:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [1], "y": [0]}))
            .mark_point(opacity=0)
            .encode(x=_x_enc("x:Q"), y=alt.Y("y:Q", title=y_axis_title))
        )

    chart = alt.layer(*layers).properties(width=width, height=height)
    if title:
        chart = chart.properties(title=title)
    return chart
