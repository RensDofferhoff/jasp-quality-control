"""Regression tests for extreme-scale numeric inputs in `jasp_quality_control`."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp
import jasp.testing as jt
import jasp_quality_control as jqc


def test_multivariate_control_charts_scale_invariant_singularity(tmp_path: Path) -> None:
    """Hotelling T^2 must not falsely declare non-collinear wide/narrow variables singular."""
    rng = np.random.default_rng(29)
    n = 60
    x_norm = rng.normal(0.0, 1.0, size=n)
    x_ind = rng.normal(0.0, 1.0, size=n)
    df = pl.DataFrame(
        {
            "normal": x_norm,
            "wide": x_ind * 5e99,
            "narrow": x_ind * 5e-100,
            "expon": np.geomspace(1e-40, 3.44e57, n),
            "collin1": x_norm,
            "collin2": x_norm * 2.0 + 3.0,
        }
    )
    ds = jt.make_dataset(df, tmp_path / "qc_ext.arrow")

    for pair in (["wide", "normal"], ["narrow", "normal"], ["expon", "normal"]):
        out = jt.run_analysis(
            jqc.MODULE.analyses["multivariateControlCharts"],
            ds,
            {"variables": pair, "t_squared_values_table": True},
        )
        jt.assert_valid_document(out.document)
        tables = [n_node for n_node in out.document.nodes if isinstance(n_node, jasp.TableNode)]
        assert tables, f"Expected Hotelling T2 tables for {pair}, got error callout"
        assert any(t.rows for t in tables)

    # Collinear variables must still be rejected as singular
    out_col = jt.run_analysis(
        jqc.MODULE.analyses["multivariateControlCharts"],
        ds,
        {"variables": ["collin1", "collin2"]},
    )
    jt.assert_valid_document(out_col.document)
    assert any(isinstance(n_node, jasp.CalloutNode) and n_node.level == "error" for n_node in out_col.document.nodes)


def test_rare_event_weibull_mle_huge_dynamic_range_no_overflow(tmp_path: Path) -> None:
    """Weibull MLE score equation in `rareEventCharts` must not overflow on 1e-45..1e57."""
    vals = np.geomspace(1e-45, 3.44e57, 60)
    ds = jt.make_dataset(pl.DataFrame({"expon": vals}), tmp_path / "qc_rare.arrow")

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", RuntimeWarning)
        out = jt.run_analysis(
            jqc.MODULE.analyses["rareEventCharts"],
            ds,
            {"variable": "expon", "data_type": "dataTypeInterval", "g_chart": True, "t_chart": True},
        )
    rt_warns = [w for w in ws if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns[:3]]}"
    jt.assert_valid_document(out.document)
