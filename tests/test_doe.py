"""Comprehensive tests for NEO JASP Quality Control Design of Experiments (DoE) analyses.

Covers:
1. `doeFactorial` (2^k full, 2^(k-p) fractional Res III/IV/V/VI, custom generators, split-plot,
   blocks higher-order & legacy, centerpoints, replicates, general full factorial, alias structure,
   and NEO `output_dataset`).
2. `doeResponseSurfaceMethodology` (CCD rotatable/orthogonal/face-centered/custom alpha & centerpoints,
   BBD k=3..10 with orthogonal blocking for k=4,5, replicates, discrete factors, and NEO `output_dataset`).
3. `doeAnalysis` (Classic golden parity on Ovality Vdk RSM, FactorialDesignAnalysis, RSM3contCCD blocks,
   Montgomery filtration rate, aliases, Lenth screening, stepwise AIC + marginality, missing responses,
   manual coding, all Vega-Lite v6 plots under strict schema validation, Derringer-Suich Response
   Optimizer, CAS caching, D11 `_end` token safety, and end-to-end generator -> analysis pipelines).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.cache import LocalDiskCas
from jasp.results import DatasetOutputNode, SectionNode, TableNode, VegaLitePlotNode
from jasp.testing import assert_no_leaked_tokens, assert_valid_document

from jasp_quality_control.doe import (
    doe_analysis,
    doe_factorial,
    doe_response_surface_methodology,
)

_CLASSIC_ROOT = Path(__file__).resolve().parents[4] / "tmp" / "classic_refs" / "jaspQualityControl"
_OVALITY_CSV = _CLASSIC_ROOT / "tests" / "testthat" / "QT 9 p17 - RSM (15+6) Ovality Vdk.csv"
_RSM3_CCD_CSV = _CLASSIC_ROOT / "tests" / "testthat" / "datasets" / "doeAnalysis" / "RSM3contCCD.csv"
_FAC5_CSV = _CLASSIC_ROOT / "tests" / "testthat" / "datasets" / "doeAnalysis" / "2level5facFull.csv"
_REAL1_CSV = _CLASSIC_ROOT / "tests" / "testthat" / "datasets" / "doeAnalysis" / "doe_realDataExample1.csv"


def _iter_nodes(nodes: list[Any]) -> list[Any]:
    out: list[Any] = []
    for n in nodes:
        out.append(n)
        if isinstance(n, SectionNode):
            out.extend(_iter_nodes(n.children))
    return out


def _find_table_by_title(doc: Any, title_substr: str) -> TableNode:
    for n in _iter_nodes(doc.nodes):
        if isinstance(n, TableNode) and n.title and title_substr in n.title:
            return n
    titles = [n.title for n in _iter_nodes(doc.nodes) if isinstance(n, TableNode)]
    raise KeyError(f"No table matching {title_substr!r}; found: {titles}")


def _find_row(table: TableNode, key: str, value: str, *, strip_nbsp: bool = True) -> dict[str, Any]:
    assert table.rows is not None
    for r in table.rows:
        cell = str(r.get(key, ""))
        if strip_nbsp:
            cell = cell.replace("\u00A0", " ").strip()
        if cell == value:
            return r
    vals = [str(r.get(key, "")).replace("\u00A0", " ").strip() for r in table.rows]
    raise KeyError(f"Row {key}={value!r} not found in {table.title!r}; available: {vals}")


def _make_cat_table(names: list[str], levels_per_factor: list[list[str]]) -> list[dict[str, Any]]:
    max_l = max(len(lv) for lv in levels_per_factor)
    rows_lbl = [f"Row {i}" for i in range(len(names))]
    cols: list[dict[str, Any]] = [{"levels": rows_lbl, "name": "data 1", "values": list(names)}]
    for c in range(max_l):
        vals = [lv[c] if c < len(lv) else "" for lv in levels_per_factor]
        cols.append({"levels": rows_lbl, "name": f"data {c + 2}", "values": vals})
    return cols


def _make_cont_table(names: list[str], lows: list[float], highs: list[float]) -> list[dict[str, Any]]:
    rows_lbl = [f"Row {i}" for i in range(len(names))]
    return [
        {"levels": rows_lbl, "name": "data 1", "values": list(names)},
        {"levels": rows_lbl, "name": "data 2", "values": list(lows)},
        {"levels": rows_lbl, "name": "data 3", "values": list(highs)},
    ]


# ===========================================================================
# 1. `doeFactorial` Tests
# ===========================================================================


class TestDoeFactorial:
    def test_unselected_row_shows_summary_footnote(self) -> None:
        res = jasp.testing.run(
            doe_factorial,
            None,
            {"numberOfCategorical": 3, "factorialType": "factorialTypeDefault", "selectedRow": -1},
        )
        tbl = res.table("design_summary")
        assert any("Please select a row" in fn.text for fn in tbl.footnotes)
        assert "factorial_design" not in res.node_ids

    def test_two_level_full_factorial_2_and_5_factors(self) -> None:
        res2 = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 2,
                "categoricalVariables": _make_cat_table(["A", "B"], [["low", "high"], ["lo", "hi"]]),
                "factorialType": "factorialTypeDefault",
                "selectedRow": 0,
                "codedOutput": True,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 42,
            },
        )
        des2 = res2.table("factorial_design")
        assert des2.rows is not None and len(des2.rows) == 4
        assert [(r["A"], r["B"]) for r in des2.rows] == [("-1", "-1"), ("1", "-1"), ("-1", "1"), ("1", "1")]

        # Decoded output
        res2_dec = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 2,
                "categoricalVariables": _make_cat_table(["A", "B"], [["low", "high"], ["lo", "hi"]]),
                "factorialType": "factorialTypeDefault",
                "selectedRow": 0,
                "codedOutput": False,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 42,
            },
        )
        des2_dec = res2_dec.table("factorial_design")
        assert [(r["A"], r["B"]) for r in des2_dec.rows] == [
            ("low", "lo"), ("high", "lo"), ("low", "hi"), ("high", "hi")
        ]

        # 5-factor full factorial = 32 runs
        res5 = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 5,
                "factorialType": "factorialTypeDefault",
                "selectedRow": 2,
                "codedOutput": True,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 1,
            },
        )
        assert len(res5.table("factorial_design").rows) == 32
        assert _find_row(res5.table("design_summary"), "variable", "Total runs")["value"] == 32

    @pytest.mark.parametrize(
        "n_factors,selected_row,expected_runs,expect_no_aliasing",
        [
            (3, 0, 4, False),    # 2^(3-1) Res III
            (4, 0, 8, False),    # 2^(4-1) Res IV (2FIs aliased with each other)
            (5, 0, 8, False),    # 2^(5-2) Res III
            (5, 1, 16, True),    # 2^(5-1) Res V (no main/2FI aliasing!)
            (6, 1, 16, False),   # 2^(6-2) Res IV
            (6, 2, 32, True),    # 2^(6-1) Res VI
            (8, 2, 64, True),    # 2^(8-2) Res V
            (9, 0, 16, False),   # 2^(9-5) Res III
            (9, 3, 128, True),   # 2^(9-2) Res VI
            (11, 3, 128, True),  # 2^(11-4) Res V
            (12, 3, 128, False), # 2^(12-5) Res IV
        ],
    )
    def test_fractional_factorials_and_alias_structure(
        self, n_factors: int, selected_row: int, expected_runs: int, expect_no_aliasing: bool
    ) -> None:
        res = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": n_factors,
                "factorialType": "factorialTypeDefault",
                "selectedRow": selected_row,
                "showAliasStructure": True,
                "codedOutput": True,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 7,
            },
        )
        des = res.table("factorial_design")
        assert des.rows is not None and len(des.rows) == expected_runs
        al_tbl = res.table("alias_structure")
        if expect_no_aliasing:
            assert al_tbl.rows == []
            assert any("No aliasing among main effects and 2-factor interactions." in fn.text for fn in al_tbl.footnotes)
        else:
            assert al_tbl.rows is not None and len(al_tbl.rows) > 0

    def test_custom_generators_valid_and_invalid(self) -> None:
        # Valid custom generator: 4 factors in 8 runs, D = -ABC
        res = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 4,
                "factorialType": "factorialTypeSpecify",
                "factorialTypeSpecifyGenerators": "D=-ABC",
                "selectedRow": 0,
                "codedOutput": True,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 1,
            },
        )
        rows = res.table("factorial_design").rows
        assert rows is not None and len(rows) == 8
        for r in rows:
            assert int(r["D"]) == -int(r["A"]) * int(r["B"]) * int(r["C"])

        # Invalid generator on full factorial -> clean error table
        res_err = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 4,
                "factorialType": "factorialTypeSpecify",
                "factorialTypeSpecifyGenerators": "D=ABC",
                "selectedRow": 1,  # 16 runs = full factorial
            },
        )
        err_tbl = res_err.table("design_error")
        assert err_tbl.status == "error"
        assert "full factorial" in err_tbl.error.message.lower()

    def test_blocks_higher_order_vs_legacy_and_replications_centerpoints(self) -> None:
        # 2^4 in 2 blocks (higherOrder2) -> confounded with ABCD, no 2FI confounded!
        res = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 4,
                "factorialType": "factorialTypeDefault",
                "selectedRow": 1,  # 16 runs
                "blocks": "higherOrder2",
                "centerpoints": 2,
                "replications": 2,
                "showAliasStructure": True,
                "codedOutput": True,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 3,
            },
        )
        # 16*2 + 2*2*2 = 40 runs, 4 total blocks
        summary = res.table("design_summary")
        assert _find_row(summary, "variable", "Total runs")["value"] == 40
        assert _find_row(summary, "variable", "Total blocks")["value"] == 4
        al_rows = res.table("alias_structure").rows
        assert al_rows is not None and al_rows[0]["Aliases"] == "Blocks = ABCD"
        des_rows = res.table("factorial_design").rows
        assert des_rows is not None and len(des_rows) == 40
        assert sorted(set(r["Block"] for r in des_rows)) == [1, 2, 3, 4]
        assert sorted(set(r["Replication"] for r in des_rows)) == [1, 2]

        # 2^6 in 4 blocks -> confounded with 4-factor interactions only (ABCD, ABEF, CDEF or equivalent)
        res6 = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 6,
                "factorialType": "factorialTypeDefault",
                "selectedRow": 3,  # 64 runs
                "blocks": "higherOrder4",
                "showAliasStructure": True,
                "codedOutput": True,
                "setSeed": True,
                "seed": 1,
            },
        )
        al6 = res6.table("alias_structure")
        blk_str = al6.rows[0]["Aliases"]
        assert blk_str.startswith("Blocks = ")
        terms = [t.strip() for t in blk_str.removeprefix("Blocks = ").split(",")]
        assert len(terms) == 3 and all(len(t) == 4 for t in terms)

        # Legacy block assignment adds legacy footnote
        res_leg = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 5,
                "factorialType": "factorialTypeDefault",
                "selectedRow": 2,  # 32 runs
                "blocks": "2",
                "showAliasStructure": True,
                "codedOutput": True,
                "setSeed": True,
                "seed": 1,
            },
        )
        assert any("legacy block assignment" in fn.text for fn in res_leg.table("design_summary").footnotes)

    def test_split_plot_whole_plots_contiguous(self) -> None:
        res = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 4,
                "factorialType": "factorialTypeSplit",
                "factorialDesignTypeSplitPlotNumberHardToChangeFactors": 2,
                "selectedRow": 0,  # 16 runs
                "codedOutput": True,
                "runOrder": "runOrderRandom",
                "setSeed": True,
                "seed": 11,
            },
        )
        des = res.table("factorial_design")
        rows = des.rows
        assert rows is not None and len(rows) == 16
        assert any("Hard-to-change factors" in fn.text for fn in des.footnotes)
        assert "Block" not in rows[0]
        # Verify whole-plot factor settings (A, B) change at most 3 times across 16 runs (4 whole plots of size 4)
        wp_seq = [(r["A"], r["B"]) for r in rows]
        switches = sum(1 for a, b in zip(wp_seq, wp_seq[1:]) if a != b)
        assert switches == 3

    def test_general_full_factorial_mixed_levels(self) -> None:
        res = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 3,
                "categoricalNoLevels": 4,
                "categoricalVariables": _make_cat_table(
                    ["Temp", "Cat", "Speed"], [["100", "150", "200", "250"], ["X", "Y", "Z"], ["slow", "fast"]]
                ),
                "factorialType": "generalFullFactorial",
                "codedOutput": False,
                "replications": 2,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 5,
            },
        )
        # 4 * 3 * 2 * 2 = 48 runs
        des = res.table("factorial_design")
        assert des.rows is not None and len(des.rows) == 48
        assert _find_row(res.table("design_summary"), "variable", "Base runs")["value"] == 24
        assert _find_row(res.table("design_summary"), "variable", "Total runs")["value"] == 48

    def test_factorial_neo_output_dataset_no_disk_io(self, tmp_path: Path) -> None:
        res = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 3,
                "categoricalVariables": _make_cat_table(["Pressure", "Temp", "Time"], [["10", "20"], ["50", "80"], ["1", "5"]]),
                "factorialType": "factorialTypeDefault",
                "selectedRow": 1,  # 8 runs
                "centerpoints": 2,
                "codedOutput": True,
                "actualExporter": True,
                "exportDesignFile": "MyFactorial.csv",
                "setSeed": True,
                "seed": 99,
            },
            tmp_path=tmp_path,
        )
        # Verify DatasetOutputNode exists in document with `.csv` stripped cleanly
        ds_nodes = [n for n in _iter_nodes(res.document.nodes) if isinstance(n, DatasetOutputNode)]
        assert len(ds_nodes) == 1
        assert ds_nodes[0].outputKey == "design_dataset"
        assert ds_nodes[0].title == "MyFactorial"
        assert ds_nodes[0].rows == 10

        out_df = res.output_dataset("design_dataset")
        assert out_df.height == 10
        assert set(["RunOrder", "StandardOrder", "Pressure", "Temp", "Time", "Response"]).issubset(set(out_df.columns))
        assert out_df["Response"].null_count() == 10
        assert not (tmp_path / "MyFactorial.csv").exists()


# ===========================================================================
# 2. `doeResponseSurfaceMethodology` Tests
# ===========================================================================


class TestDoeRsm:
    def test_ccd_rotatable_orthogonal_face_centered_and_custom(self) -> None:
        # k=3, row 1 -> orthogonal CCD: 20 runs, cube=4, axial=2, alpha = sqrt(8/3) = 1.63299316
        res_orth = jasp.testing.run(
            doe_response_surface_methodology,
            None,
            {
                "designType": "centralCompositeDesign",
                "numberOfContinuous": 3,
                "continuousVariables": _make_cont_table(["A", "B", "C"], [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
                "selectedRow": 1,
                "alphaType": "default",
                "centerPointType": "default",
                "codedOutput": True,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 123,
            },
        )
        sm = res_orth.table("rsm_summary")
        assert _find_row(sm, "variable", "Total runs")["value"] == 20
        assert math.isclose(_find_row(sm, "variable", "\u03B1")["value"], math.sqrt(8.0 / 3.0), rel_tol=1e-6)
        des_rows = res_orth.table("rsm_design").rows
        assert des_rows is not None and len(des_rows) == 20
        # Row 13 (idx 12) should be axial point (-1.632993, 0, 0)
        assert math.isclose(des_rows[12]["x1"], -math.sqrt(8.0 / 3.0), rel_tol=1e-6)
        assert des_rows[12]["x2"] == 0.0 and des_rows[12]["x3"] == 0.0

        # Face-centered CCD with decoded units (low=10, high=30 -> mid=20, half=10, axial at 10 & 30)
        res_fc = jasp.testing.run(
            doe_response_surface_methodology,
            None,
            {
                "designType": "centralCompositeDesign",
                "numberOfContinuous": 2,
                "continuousVariables": _make_cont_table(["Temp", "Time"], [10.0, 5.0], [30.0, 15.0]),
                "selectedRow": 0,
                "alphaType": "faceCentered",
                "centerPointType": "custom",
                "customCubeBlock": 3,
                "customAxialBlock": 1,
                "codedOutput": False,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 123,
            },
        )
        # 2^2 + 3 + 4 + 1 = 12 runs
        rows_fc = res_fc.table("rsm_design").rows
        assert rows_fc is not None and len(rows_fc) == 12
        assert min(r["x1"] for r in rows_fc) == pytest.approx(10.0)
        assert max(r["x1"] for r in rows_fc) == pytest.approx(30.0)
        # Center point at (20, 10)
        assert any(r["x1"] == pytest.approx(20.0) and r["x2"] == pytest.approx(10.0) for r in rows_fc)

    @pytest.mark.parametrize("k,expected_runs,expected_blocks", [(3, 15, 1), (4, 33, 3), (5, 46, 2), (6, 54, 1), (7, 62, 1), (9, 130, 1), (10, 170, 1)])
    def test_box_behnken_designs_all_supported_k(self, k: int, expected_runs: int, expected_blocks: int) -> None:
        res = jasp.testing.run(
            doe_response_surface_methodology,
            None,
            {
                "designType": "boxBehnkenDesign",
                "numberOfContinuous": k,
                "selectedRow": 0,
                "codedOutput": True,
                "runOrder": "runOrderStandard",
                "setSeed": True,
                "seed": 123,
            },
        )
        sm = res.table("rsm_summary")
        assert _find_row(sm, "variable", "Total runs")["value"] == expected_runs
        assert _find_row(sm, "variable", "Total blocks")["value"] == expected_blocks
        rows = res.table("rsm_design").rows
        assert rows is not None and len(rows) == expected_runs
        if expected_blocks > 1:
            assert sorted(set(r["Block"] for r in rows)) == [str(i) for i in range(1, expected_blocks + 1)]
        else:
            assert "Block" not in rows[0]

    def test_bbd_8_factors_returns_error(self) -> None:
        res = jasp.testing.run(
            doe_response_surface_methodology,
            None,
            {"designType": "boxBehnkenDesign", "numberOfContinuous": 8, "selectedRow": 0},
        )
        assert res.table("rsm_summary").status == "error"

    def test_rsm_with_discrete_factor_and_replicates_and_output_dataset(self, tmp_path: Path) -> None:
        res = jasp.testing.run(
            doe_response_surface_methodology,
            None,
            {
                "designType": "boxBehnkenDesign",
                "numberOfContinuous": 4,
                "numberOfCategorical": 1,
                "categoricalVariables": _make_cat_table(["Catalyst"], [["A", "B"]]),
                "selectedRow": 0,
                "replicates": 2,
                "codedOutput": True,
                "runOrder": "runOrderRandom",
                "actualExporter": True,
                "exportDesignFile": "RSM_BBD_4F.csv",
                "setSeed": True,
                "seed": 7,
            },
            tmp_path=tmp_path,
        )
        # 33 * 2 replicates * 2 discrete levels = 132 runs, 6 blocks
        assert _find_row(res.table("rsm_summary"), "variable", "Total runs")["value"] == 132
        assert _find_row(res.table("rsm_summary"), "variable", "Total blocks")["value"] == 6

        ds_nodes = [n for n in _iter_nodes(res.document.nodes) if isinstance(n, DatasetOutputNode)]
        assert len(ds_nodes) == 1
        assert ds_nodes[0].title == "RSM_BBD_4F"
        out_df = res.output_dataset("design_dataset")
        assert out_df.height == 132
        assert "Response" in out_df.columns and out_df["Response"].null_count() == 132
        assert "Catalyst" in out_df.columns
        # Verify discrete levels are mixed across random run order (not grouped!)
        cats = out_df["Catalyst"].to_list()
        switches = sum(1 for a, b in zip(cats, cats[1:]) if a != b)
        assert switches > 5


# ===========================================================================
# 3. `doeAnalysis` Tests (Classic Parity, Plots, Optimizer, Caching, D11)
# ===========================================================================


class TestDoeAnalysis:
    def test_classic_parity_ovality_vdk_rsm(self) -> None:
        """Exact golden parity against `QT 9 p17 - RSM (15+6) Ovality Vdk.csv` (library-ResponseSurfaceDesignAnalysis)."""
        assert _OVALITY_CSV.is_file(), f"Missing fixture: {_OVALITY_CSV}"
        res = jasp.testing.run(
            doe_analysis,
            _OVALITY_CSV,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Vdk"],
                "continuousFactorsResponseSurface": ["Inlet_feeding", "Time", "Oil_temperature"],
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "codeFactors": False,
                "tableAlias": False,
                "tableEquation": True,
                "sumOfSquaresType": "type3",
            },
        )
        # Model Summary golden values (from vdk-table-summary.table.json)
        sm = _find_table_by_title(res.document, "Model Summary")
        row_s = sm.rows[0]
        assert row_s["s"] == pytest.approx(0.7093147692287746, rel=1e-6)
        assert row_s["rsq"] == pytest.approx(0.9811863429076506, rel=1e-6)
        assert row_s["adjrsq"] == pytest.approx(0.9657933507411829, rel=1e-6)
        assert row_s["predrsq"] == pytest.approx(0.9379246762286484, rel=1e-6)

        # ANOVA golden values (from vdk-table-anova.table.json)
        anova = _find_table_by_title(res.document, "Analysis of Variance")
        assert _find_row(anova, "terms", "Model")["adjss"] == pytest.approx(288.6349790920742, rel=1e-6)
        assert _find_row(anova, "terms", "Model")["fval"] == pytest.approx(63.742405134531595, rel=1e-6)
        assert _find_row(anova, "terms", "Linear terms")["adjss"] == pytest.approx(59.14518521134433, rel=1e-6)
        assert _find_row(anova, "terms", "Squared terms")["adjss"] == pytest.approx(14.852408371154219, rel=1e-6)
        assert _find_row(anova, "terms", "Interaction terms")["adjss"] == pytest.approx(116.86233381902194, rel=1e-6)
        assert _find_row(anova, "terms", "Inlet_feeding")["adjss"] == pytest.approx(24.67726107142863, rel=1e-6)
        assert _find_row(anova, "terms", "Time^2")["fval"] == pytest.approx(10.092998938973343, rel=1e-6)
        assert _find_row(anova, "terms", "Error")["adjss"] == pytest.approx(5.534401860306772, rel=1e-6)
        assert _find_row(anova, "terms", "Error")["df"] == 11
        assert _find_row(anova, "terms", "Lack of fit")["adjss"] == pytest.approx(1.9116851936401051, rel=1e-6)
        assert _find_row(anova, "terms", "Lack of fit")["fval"] == pytest.approx(0.6332325830159113, rel=1e-6)
        assert _find_row(anova, "terms", "Lack of fit")["pval"] == pytest.approx(0.6836696443202683, rel=1e-6)
        assert _find_row(anova, "terms", "Pure error")["adjss"] == pytest.approx(3.6227166666666673, rel=1e-6)
        assert _find_row(anova, "terms", "Pure error")["df"] == 6
        assert _find_row(anova, "terms", "Total")["adjss"] == pytest.approx(294.169380952381, rel=1e-6)

        # Uncoded Coefficients golden values (from vdk-table-coefficients.table.json)
        coefs = _find_table_by_title(res.document, "Uncoded Coefficients")
        r_int = _find_row(coefs, "terms", "(Intercept)")
        assert r_int["coef"] == pytest.approx(-117.45688145870308, rel=1e-6)
        assert r_int["se"] == pytest.approx(12.241929274257508, rel=1e-6)
        r_inlet = _find_row(coefs, "terms", "Inlet_feeding")
        assert r_inlet["coef"] == pytest.approx(0.06086182374477685, rel=1e-6)
        assert r_inlet["effects"] == pytest.approx(-2.7242857142857173, rel=1e-6)
        assert r_inlet["vif"] == pytest.approx(448.61543533285334, rel=1e-5)

        # Verify ANOVA is completely invariant between coded and uncoded display!
        res_coded = jasp.testing.run(
            doe_analysis,
            _OVALITY_CSV,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Vdk"],
                "continuousFactorsResponseSurface": ["Inlet_feeding", "Time", "Oil_temperature"],
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "codeFactors": True,
                "sumOfSquaresType": "type3",
            },
        )
        anova_c = _find_table_by_title(res_coded.document, "Analysis of Variance")
        for r1, r2 in zip(anova.rows, anova_c.rows):
            assert r1["terms"] == r2["terms"]
            if r1["adjss"] is not None:
                assert r1["adjss"] == pytest.approx(r2["adjss"], rel=1e-10)

    def test_classic_parity_factorial_discrete_levels(self) -> None:
        """Exact golden parity against `FactorialDesignAnalysis` (uncoded & coded discrete factors)."""
        df = pl.DataFrame(
            {
                "Exposure_time": ["below", "below", "above", "above"] * 4,
                "Develop_time": (["30"] * 4 + ["45"] * 4) * 2,
                "Mask_dimension": ["small"] * 8 + ["large"] * 8,
                "Yield": [8, 9, 34, 52, 16, 22, 45, 60, 6, 10, 30, 50, 15, 21, 44, 63],
            }
        )
        res_unc = jasp.testing.run(
            doe_analysis,
            df,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Yield"],
                "fixedFactorsFactorial": ["Exposure_time", "Develop_time", "Mask_dimension"],
                "highestOrder": True,
                "order": 3,
                "codeFactors": False,
                "tableAlias": False,
            },
        )
        anova = _find_table_by_title(res_unc.document, "Analysis of Variance")
        assert _find_row(anova, "terms", "Exposure_time")["adjss"] == pytest.approx(4590.0625, rel=1e-6)
        assert _find_row(anova, "terms", "Error")["adjss"] == pytest.approx(699.5, rel=1e-6)
        assert _find_row(anova, "terms", "Total")["adjss"] == pytest.approx(5775.4375, rel=1e-6)

        coefs = _find_table_by_title(res_unc.document, "Uncoded Coefficients")
        exp_row = _find_row(coefs, "terms", "Exposure_time1")
        assert exp_row["coef"] == pytest.approx(16.9375, rel=1e-6)
        assert exp_row["effects"] == pytest.approx(33.875, rel=1e-6)

        # Coded flips sign because sorted level 0 ("above") maps to -1 and "below" maps to +1
        res_cod = jasp.testing.run(
            doe_analysis,
            df,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Yield"],
                "fixedFactorsFactorial": ["Exposure_time", "Develop_time", "Mask_dimension"],
                "highestOrder": True,
                "order": 3,
                "codeFactors": True,
                "tableAlias": False,
            },
        )
        coefs_c = _find_table_by_title(res_cod.document, "Coded Coefficients")
        exp_c = _find_row(coefs_c, "terms", "Exposure_time")
        assert exp_c["coef"] == pytest.approx(-16.9375, rel=1e-6)
        assert exp_c["effects"] == pytest.approx(-33.875, rel=1e-6)

    def test_classic_parity_blocks_rsm_pure_error_within_blocks(self) -> None:
        """Exact parity against `test-verified-doeAnalysis-blocksResponseSurface.R` (`RSM3contCCD.csv`)."""
        assert _RSM3_CCD_CSV.is_file()
        res = jasp.testing.run(
            doe_analysis,
            _RSM3_CCD_CSV,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Result"],
                "continuousFactorsResponseSurface": ["A", "B", "C"],
                "blocksResponseSurface": "Blocks",
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "codeFactors": True,
                "sumOfSquaresType": "type3",
            },
        )
        anova = _find_table_by_title(res.document, "Analysis of Variance")
        labels = [r["terms"].replace("\u00A0", " ").strip() for r in anova.rows]
        assert labels[:4] == ["Model", "Block", "Linear terms", "A"]
        assert _find_row(anova, "terms", "Pure error")["df"] == 3  # 3 blocks x 1 pair of centerpoints each
        assert _find_row(anova, "terms", "Block")["df"] == 2

    def test_montgomery_filtration_aliases_lenth_and_missing_responses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test Montgomery Table 6.10: aliases, saturated Lenth screening, and multi-response missing handling."""
        monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
        # 2^4 filtration rate data
        A = [-1, 1] * 8
        B = [-1, -1, 1, 1] * 4
        C = ([-1] * 4 + [1] * 4) * 2
        D = [-1] * 8 + [1] * 8
        rate = [45, 71, 48, 65, 68, 60, 80, 65, 43, 100, 45, 104, 75, 86, 70, 96]
        rate2: list[float | None] = [r / 2.0 + o for r, o in zip(rate, [1, -1, 2, 0, -2, 1, 0, 3, -1, 2, 1, -3, 0, 2, -1, 1])]
        rate2[2] = None
        rate2[11] = None

        df = pl.DataFrame(
            {
                "Temperature": [str(v) for v in A],
                "Pressure": [str(v) for v in B],
                "Concentration": [float(v) for v in C],
                "Stirring": [float(v) for v in D],
                "Rate": [float(v) for v in rate],
                "Rate2": rate2,
            }
        )
        res = jasp.testing.run(
            doe_analysis,
            df,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Rate", "Rate2"],
                "fixedFactorsFactorial": ["Temperature", "Pressure"],
                "continuousFactorsFactorial": ["Concentration", "Stirring"],
                "highestOrder": False,
                "modelTerms": [
                    {"components": ["Temperature"]},
                    {"components": ["Concentration"]},
                    {"components": ["Stirring"]},
                    {"components": ["Temperature", "Concentration"]},
                    {"components": ["Temperature", "Stirring"]},
                ],
                "codeFactors": True,
                "tableAlias": True,
                "tableEquation": True,
                "tableCoefficientsCi": True,
                "plotPareto": True,
                "normalEffectsPlot": True,
                "plotRunOrder": True,
            },
        )
        # Rate must be unaffected by Rate2's 2 missing values (Montgomery Table 6.13: Error SS=195.125, df=10, R2=0.96595)
        rate_sec = res.node("response_Rate")
        assert isinstance(rate_sec, SectionNode)
        rate_anova = _find_table_by_title(jasp.ResultDocument(nodes=rate_sec.children), "Analysis of Variance")
        assert _find_row(rate_anova, "terms", "Error")["adjss"] == pytest.approx(195.125, rel=1e-6)
        assert _find_row(rate_anova, "terms", "Error")["df"] == 10
        rate_sum = _find_table_by_title(jasp.ResultDocument(nodes=rate_sec.children), "Model Summary")
        assert rate_sum.rows[0]["rsq"] == pytest.approx(0.96595, abs=1e-4)
        assert rate_sum.rows[0]["predrsq"] == pytest.approx(0.91284, abs=1e-4)
        # Check alias letters follow form order (A=Temperature, B=Pressure, C=Concentration, D=Stirring)
        rate_coef = _find_table_by_title(jasp.ResultDocument(nodes=rate_sec.children), "Coded Coefficients")
        assert [r["alias"] for r in rate_coef.rows] == ["(Intercept)", "A", "C", "D", "AC", "AD"]
        assert any("Aliases: A = Temperature, B = Pressure, C = Concentration, D = Stirring." in fn.text for fn in rate_coef.footnotes)

        # Rate2 has 14 runs -> Total df = 13, Error df = 8, footnote noting 2 missing runs
        rate2_sec = res.node("response_Rate2")
        assert isinstance(rate2_sec, SectionNode)
        rate2_anova = _find_table_by_title(jasp.ResultDocument(nodes=rate2_sec.children), "Analysis of Variance")
        assert _find_row(rate2_anova, "terms", "Error")["df"] == 8
        assert _find_row(rate2_anova, "terms", "Total")["df"] == 13
        rate2_sum = _find_table_by_title(jasp.ResultDocument(nodes=rate2_sec.children), "Model Summary")
        assert any("2 runs with a missing value of Rate2" in fn.text for fn in rate2_sum.footnotes)

        # Saturated 2^4 model -> Lenth screening works cleanly!
        res_sat = jasp.testing.run(
            doe_analysis,
            df,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Rate"],
                "continuousFactorsFactorial": ["Concentration", "Stirring"],
                "fixedFactorsFactorial": ["Temperature", "Pressure"],
                "highestOrder": True,
                "order": 4,
                "plotPareto": True,
                "normalEffectsPlot": True,
            },
        )
        plots_sat = [n for n in _iter_nodes(res_sat.document.nodes) if isinstance(n, VegaLitePlotNode)]
        assert len(plots_sat) == 2
        assert all(p.status == "complete" and "Lenth screening" in (p.title or "") for p in plots_sat)

    def test_stepwise_selection_and_squared_marginality(self) -> None:
        # Backward & stepwise on 2level5facFull.csv
        assert _FAC5_CSV.is_file()
        for method in ("backward", "both"):
            res = jasp.testing.run(
                doe_analysis,
                _FAC5_CSV,
                {
                    "designType": "factorialDesign",
                    "dependentFactorial": ["Result"],
                    "continuousFactorsFactorial": ["A", "B", "C", "D", "E"],
                    "highestOrder": True,
                    "order": 2,
                    "stepwiseMethodFactorial": method,
                },
            )
            sw = _find_table_by_title(res.document, "Stepwise results")
            assert sw.rows is not None and len(sw.rows) >= 2
            # AIC decreases monotonically during stepping
            aics = [r["AIC"] for r in sw.rows]
            assert aics[-1] <= aics[0]

        # Squared-term marginality: y = 10 + (A - 3)^2 -> forward picks A^2, marginality forces A back in!
        a_vals = [1.0, 2.0, 3.0, 4.0, 5.0] * 2
        y_vals = [10.0 + (a - 3.0) ** 2 + (-0.1 if i < 5 else 0.1) for i, a in enumerate(a_vals)]
        df_sq = pl.DataFrame({"A": a_vals, "Y": y_vals})
        res_sq = jasp.testing.run(
            doe_analysis,
            df_sq,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Y"],
                "continuousFactorsResponseSurface": ["A"],
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "stepwiseMethodResponseSurface": "forward",
            },
        )
        sw_sq = _find_table_by_title(res_sq.document, "Stepwise results")
        assert any("retained to respect marginality" in fn.text for fn in sw_sq.footnotes)
        coefs_sq = _find_table_by_title(res_sq.document, "Coded Coefficients")
        term_names = [r["terms"] for r in coefs_sq.rows]
        assert "A" in term_names and "A^2" in term_names

    def test_aliasing_removal_and_hierarchy_error(self) -> None:
        # C = A * B (aliased), model A + B + C + A:B -> A:B removed with note "aliased with C"
        df_al = pl.DataFrame(
            {
                "A": [-1.0, 1.0, -1.0, 1.0] * 2,
                "B": [-1.0, -1.0, 1.0, 1.0] * 2,
                "C": [1.0, -1.0, -1.0, 1.0] * 2,
                "Y": [10.0, 14.0, 16.0, 20.0, 10.2, 13.8, 16.1, 19.9],
            }
        )
        res = jasp.testing.run(
            doe_analysis,
            df_al,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Y"],
                "continuousFactorsFactorial": ["A", "B", "C"],
                "highestOrder": False,
                "modelTerms": [
                    {"components": ["A"]},
                    {"components": ["B"]},
                    {"components": ["C"]},
                    {"components": ["A", "B"]},
                ],
            },
        )
        sm = _find_table_by_title(res.document, "Model Summary")
        assert any("aliased with C" in fn.text for fn in sm.footnotes)

        # Missing lower-order term (A^2 without A) -> clean error
        res_hier = jasp.testing.run(
            doe_analysis,
            df_al,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Y"],
                "continuousFactorsResponseSurface": ["A"],
                "rsmPredefinedModel": False,
                "modelTerms": [],
                "squaredTerms": ["A"],
            },
        )
        sm_h = _find_table_by_title(res_hier.document, "Model Summary")
        assert sm_h.status == "error"
        assert "omits lower-order terms" in sm_h.error.message

    def test_all_plots_vegalite_schema_valid_and_optimizer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Exercise all plots (residual 4-in-1 + indiv, main/interaction, contour, 3D surface, optimizer) under strict Altair validation."""
        monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
        assert _OVALITY_CSV.is_file()

        # Run with contour plot + all residual + factorial + effects + optimizer (maximize & minimize multi-response!)
        res_c = jasp.testing.run(
            doe_analysis,
            _OVALITY_CSV,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Vdk", "Ovality A"],
                "continuousFactorsResponseSurface": ["Inlet_feeding", "Time", "Oil_temperature"],
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "plotPareto": True,
                "normalEffectsPlot": True,
                "plotNorm": True,
                "plotHist": True,
                "histogramBinWidthType": "manual",
                "histogramManualNumberOfBins": 6,
                "plotFitted": True,
                "plotRunOrder": True,
                "fourInOneResidualPlot": True,
                "mainEffectsPlot": True,
                "mainEffectsPlotCi": True,
                "interactionPlot": True,
                "interactionPlotCi": True,
                "contourSurfacePlot": True,
                "contourSurfacePlotType": "contourPlot",
                "contourSurfacePlotVariables": ["Inlet_feeding", "Time", "Oil_temperature"],
                "contourSurfacePlotResponseDivision": 6,
                "responsesResponseOptimizer": [
                    {
                        "variable": "Vdk",
                        "responseOptimizerGoal": "minimize",
                        "responseOptimizerWeight": 1.0,
                        "responseOptimizerImportance": 2.0,
                    },
                    {
                        "variable": "Ovality A",
                        "responseOptimizerGoal": "target",
                        "responseOptimizerTarget": 6.0,
                        "responseOptimizerWeight": 1.0,
                        "responseOptimizerImportance": 1.0,
                    },
                ],
                "optimizationSolutionTable": True,
                "optimizationIntervals": True,
                "optimizationPlot": True,
                "optimizationPlotPredictionType": "response",
            },
        )
        plots = [n for n in _iter_nodes(res_c.document.nodes) if isinstance(n, VegaLitePlotNode)]
        assert len(plots) >= 20
        assert all(p.status == "complete" for p in plots)

        sol = res_c.table("ro_solution")
        assert sol.rows is not None and len(sol.rows) == 1
        assert 0.5 < sol.rows[0]["desi"] <= 1.0
        pred = res_c.table("ro_prediction")
        assert pred.rows is not None and len(pred.rows) == 2
        for pr in pred.rows:
            assert pr["ciLower"] < pr["fit"] < pr["ciUpper"]
            assert pr["piLower"] < pr["ciLower"] and pr["piUpper"] > pr["ciUpper"]

        # Surface plot + individualDesirability optimizer plot mode
        res_s = jasp.testing.run(
            doe_analysis,
            _OVALITY_CSV,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Vdk"],
                "continuousFactorsResponseSurface": ["Inlet_feeding", "Time", "Oil_temperature"],
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "contourSurfacePlot": True,
                "contourSurfacePlotType": "surfacePlot",
                "contourSurfacePlotVariables": ["Inlet_feeding", "Time"],
                "surfacePlotHorizontalRotation": 120.0,
                "surfacePlotVerticalRotation": 35.0,
                "responsesResponseOptimizer": [{"variable": "Vdk", "responseOptimizerGoal": "minimize"}],
                "optimizationPlot": True,
                "optimizationPlotPredictionType": "individualDesirability",
            },
        )
        surf_plots = [n for n in _iter_nodes(res_s.document.nodes) if isinstance(n, VegaLitePlotNode)]
        assert any("Surface plot" in (p.title or "") and p.status == "complete" for p in surf_plots)

    def test_cas_step_caching_on_display_and_plot_toggles(self, tmp_path: Path) -> None:
        cache = LocalDiskCas(tmp_path / "cas")
        base_opts: dict[str, Any] = {
            "designType": "responseSurfaceDesign",
            "dependentResponseSurface": ["Vdk"],
            "continuousFactorsResponseSurface": ["Inlet_feeding", "Time", "Oil_temperature"],
            "rsmPredefinedModel": True,
            "rsmPredefinedTerms": "fullQuadratic",
            "contourSurfacePlot": True,
            "contourSurfacePlotType": "contourPlot",
            "contourSurfacePlotVariables": ["Inlet_feeding", "Time"],
            "responsesResponseOptimizer": [{"variable": "Vdk", "responseOptimizerGoal": "minimize"}],
            "optimizationPlot": False,
        }
        r1 = jasp.testing.run(doe_analysis, _OVALITY_CSV, base_opts, cache=cache, cas_threshold_ms=0.0, tmp_path=tmp_path / "r1")
        assert r1.stats.misses_persisted >= 3  # fit + contour grid + optimizer

        # Toggle display-only options: coded -> uncoded, enable Pareto, switch contour -> surface with new rotation, enable intervals
        opts2 = dict(base_opts)
        opts2.update(
            {
                "codeFactors": False,
                "tableCoefficientsCi": True,
                "plotPareto": True,
                "contourSurfacePlotType": "surfacePlot",
                "surfacePlotHorizontalRotation": 45.0,
                "optimizationIntervals": True,
            }
        )
        r2 = jasp.testing.run(doe_analysis, _OVALITY_CSV, opts2, cache=cache, cas_threshold_ms=0.0, tmp_path=tmp_path / "r2")
        assert r2.stats.hits >= 3
        assert r2.stats.misses_persisted == 0

    def test_manual_coding_and_edge_case_errors(self) -> None:
        assert _REAL1_CSV.is_file()
        # Valid manual coding
        res_ok = jasp.testing.run(
            doe_analysis,
            _REAL1_CSV,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Strength"],
                "fixedFactorsFactorial": ["Material"],
                "continuousFactorsFactorial": ["InjPress", "InjTemp"],
                "highestOrder": False,
                "modelTerms": [{"components": ["Material"]}, {"components": ["InjPress"]}, {"components": ["InjTemp"]}],
                "codeFactors": True,
                "codeFactorsMethod": "manual",
                "codeFactorsManualTable": [
                    {"predictors": "Material", "lowValue": "Formula1", "highValue": "Formula2"},
                    {"predictors": "InjPress", "lowValue": "75", "highValue": "150"},
                    {"predictors": "InjTemp", "lowValue": "85", "highValue": "100"},
                ],
            },
        )
        coding_tbl = _find_table_by_title(res_ok.document, "Factor Coding")
        assert coding_tbl.rows is not None and len(coding_tbl.rows) == 3

        # Duplicate low/high level -> error callout
        res_dup = jasp.testing.run(
            doe_analysis,
            _REAL1_CSV,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Strength"],
                "fixedFactorsFactorial": ["Material"],
                "continuousFactorsFactorial": ["InjPress", "InjTemp"],
                "highestOrder": True,
                "order": 1,
                "codeFactorsMethod": "manual",
                "codeFactorsManualTable": [
                    {"predictors": "Material", "lowValue": "Formula1", "highValue": "Formula1"},
                ],
            },
        )
        assert "doe_coding_error" in res_dup.node_ids

        # Saturated non-orthogonal 3-level design -> Lenth screening rejects with clear error
        df_3l = pl.DataFrame({"A": [0.0, 1.0, 3.0], "B": [0.0, 2.0, 1.0], "Y": [1.0, 4.0, 8.0]})
        res_lenth_err = jasp.testing.run(
            doe_analysis,
            df_3l,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Y"],
                "continuousFactorsFactorial": ["A", "B"],
                "highestOrder": False,
                "modelTerms": [{"components": ["A"]}, {"components": ["B"]}],
                "plotPareto": True,
                "normalEffectsPlot": True,
            },
        )
        err_plots = [n for n in _iter_nodes(res_lenth_err.document.nodes) if isinstance(n, VegaLitePlotNode)]
        assert len(err_plots) == 2
        assert all(p.status == "error" and "orthogonal two-level effects" in p.error.message for p in err_plots)

        # Response losing a discrete factor level shows its own error without breaking the sibling response
        df_lost = pl.DataFrame(
            {
                "A": ["lo", "hi", "lo", "hi", "lo", "hi", "lo", "hi"],
                "B": [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0],
                "Y_good": [10.0, 20.0, 15.0, 25.0, 11.0, 19.0, 14.0, 26.0],
                "Y_bad": [10.0, None, 15.0, None, 11.0, None, 14.0, None],
            }
        )
        res_lost = jasp.testing.run(
            doe_analysis,
            df_lost,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Y_bad", "Y_good"],
                "fixedFactorsFactorial": ["A"],
                "continuousFactorsFactorial": ["B"],
                "highestOrder": False,
                "modelTerms": [{"components": ["A"]}, {"components": ["B"]}],
            },
        )
        bad_sec = res_lost.node("response_Y_bad")
        good_sec = res_lost.node("response_Y_good")
        assert isinstance(bad_sec, SectionNode) and isinstance(good_sec, SectionNode)
        bad_sm = _find_table_by_title(jasp.ResultDocument(nodes=bad_sec.children), "Model Summary")
        good_sm = _find_table_by_title(jasp.ResultDocument(nodes=good_sec.children), "Model Summary")
        assert bad_sm.status == "error" and "fewer than 2 levels" in bad_sm.error.message
        assert good_sm.status == "complete" and good_sm.rows[0]["rsq"] > 0.95

        # Custom optimization plot parameters (valid + invalid discrete level)
        res_cust = jasp.testing.run(
            doe_analysis,
            _REAL1_CSV,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Strength"],
                "fixedFactorsFactorial": ["Material"],
                "continuousFactorsFactorial": ["InjPress", "InjTemp"],
                "highestOrder": False,
                "modelTerms": [{"components": ["Material"]}, {"components": ["InjPress"]}, {"components": ["InjTemp"]}],
                "responsesResponseOptimizer": [{"variable": "Strength", "responseOptimizerGoal": "maximize"}],
                "optimizationPlot": True,
                "optimizationIntervals": True,
                "optimizationPlotCustomParameters": True,
                "optimizationPlotCustomParameterValues": [
                    {"variable": "InjPress", "value": "100"},
                    {"variable": "InjTemp", "value": "90"},
                    {"variable": "Material", "value": "Formula1"},
                ],
            },
        )
        assert "ro_prediction_manual" in res_cust.node_ids
        assert "ro_plot_matrix" in res_cust.node_ids

        res_cust_bad = jasp.testing.run(
            doe_analysis,
            _REAL1_CSV,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Strength"],
                "fixedFactorsFactorial": ["Material"],
                "continuousFactorsFactorial": ["InjPress", "InjTemp"],
                "highestOrder": False,
                "modelTerms": [{"components": ["Material"]}, {"components": ["InjPress"]}, {"components": ["InjTemp"]}],
                "responsesResponseOptimizer": [{"variable": "Strength", "responseOptimizerGoal": "maximize"}],
                "optimizationPlot": True,
                "optimizationPlotCustomParameters": True,
                "optimizationPlotCustomParameterValues": [
                    {"variable": "InjPress", "value": "100"},
                    {"variable": "InjTemp", "value": "90"},
                    {"variable": "Material", "value": "Formula9"},
                ],
            },
        )
        assert res_cust_bad.plot("ro_plot_matrix").status == "error"

        # Type I and Type II ANOVA on Ovality Vdk: Model SS & Error SS match Type III
        for ss_t in ("type1", "type2"):
            res_ss = jasp.testing.run(
                doe_analysis,
                _OVALITY_CSV,
                {
                    "designType": "responseSurfaceDesign",
                    "dependentResponseSurface": ["Vdk"],
                    "continuousFactorsResponseSurface": ["Inlet_feeding", "Time", "Oil_temperature"],
                    "rsmPredefinedModel": True,
                    "rsmPredefinedTerms": "fullQuadratic",
                    "sumOfSquaresType": ss_t,
                },
            )
            an_ss = _find_table_by_title(res_ss.document, "Analysis of Variance")
            assert _find_row(an_ss, "terms", "Model")["adjss"] == pytest.approx(288.6349790920742, rel=1e-6)
            assert _find_row(an_ss, "terms", "Error")["adjss"] == pytest.approx(5.534401860306772, rel=1e-6)

    def test_d11_encoded_tokens_zero_leaks(self) -> None:
        """Full D11 `_end` token stress test across every table, equation, plot, and optimizer."""
        df = pl.DataFrame(
            {
                "Inlet feeding": [900.0, 1500.0, 900.0, 1500.0, 900.0, 1500.0, 900.0, 1500.0, 1200.0, 1200.0, 1200.0, 1200.0],
                "Oil temp (°C)": [75.0, 75.0, 115.0, 115.0, 75.0, 75.0, 115.0, 115.0, 95.0, 95.0, 75.0, 115.0],
                "Batch Type": ["Alpha", "Alpha", "Alpha", "Alpha", "Beta", "Beta", "Beta", "Beta", "Alpha", "Beta", "Alpha", "Beta"],
                "Block #1": ["B1", "B1", "B1", "B1", "B2", "B2", "B2", "B2", "B1", "B2", "B1", "B2"],
                "Yield (%)": [10.2, 14.5, 18.1, 21.0, 11.4, 15.8, 19.2, 22.9, 16.5, 17.1, 13.0, 20.3],
            }
        )
        res = jasp.testing.run(
            doe_analysis,
            df,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Yield (%)"],
                "continuousFactorsResponseSurface": ["Inlet feeding", "Oil temp (°C)"],
                "fixedFactorsResponseSurface": ["Batch Type"],
                "blocksResponseSurface": "Block #1",
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "linearAndInteractions",
                "tableAlias": True,
                "tableEquation": True,
                "tableCoefficientsCi": True,
                "plotPareto": True,
                "normalEffectsPlot": True,
                "mainEffectsPlot": True,
                "interactionPlot": True,
                "fourInOneResidualPlot": True,
                "contourSurfacePlot": True,
                "contourSurfacePlotType": "contourPlot",
                "contourSurfacePlotVariables": ["Inlet feeding", "Oil temp (°C)"],
                "responsesResponseOptimizer": [{"variable": "Yield (%)", "responseOptimizerGoal": "maximize"}],
                "optimizationSolutionTable": True,
                "optimizationIntervals": True,
                "optimizationPlot": True,
            },
            encoded=True,
        )
        assert_valid_document(res.document)
        assert_no_leaked_tokens(res.document, check_ids=True)


# ===========================================================================
# 4. End-to-End Pipeline Tests (Design Generation -> Dataset -> Analysis)
# ===========================================================================


class TestEndToEndPipelines:
    def test_e2e_factorial_generate_to_analysis(self) -> None:
        # Step 1: Generate a 2^3 full factorial design via doeFactorial with NEO dataset output
        gen_res = jasp.testing.run(
            doe_factorial,
            None,
            {
                "numberOfCategorical": 3,
                "categoricalVariables": _make_cat_table(["A", "B", "C"], [["-1", "1"], ["-1", "1"], ["-1", "1"]]),
                "factorialType": "factorialTypeDefault",
                "selectedRow": 1,  # 8 runs
                "replications": 2,
                "codedOutput": True,
                "actualExporter": True,
                "exportDesignFile": "PipelineFactorial",
                "setSeed": True,
                "seed": 17,
            },
        )
        design_df = gen_res.output_dataset("design_dataset")
        assert design_df.height == 16

        # Step 2: Populate synthetic response: y = 50 + 6*A - 4*B + 2*C + 3*A*B + small noise
        rng = np.random.default_rng(123)
        a = design_df["A"].to_numpy()
        b = design_df["B"].to_numpy()
        c = design_df["C"].to_numpy()
        y = 50.0 + 6.0 * a - 4.0 * b + 2.0 * c + 3.0 * a * b + rng.normal(0.0, 0.05, size=len(a))
        filled_df = design_df.with_columns(pl.Series("Response", y))

        # Step 3: Analyze directly in doeAnalysis
        an_res = jasp.testing.run(
            doe_analysis,
            filled_df,
            {
                "designType": "factorialDesign",
                "dependentFactorial": ["Response"],
                "continuousFactorsFactorial": ["A", "B", "C"],
                "highestOrder": True,
                "order": 2,
                "codeFactors": True,
                "plotPareto": True,
            },
        )
        coefs = _find_table_by_title(an_res.document, "Coded Coefficients")
        assert _find_row(coefs, "terms", "(Intercept)")["coef"] == pytest.approx(50.0, abs=0.1)
        assert _find_row(coefs, "terms", "A")["coef"] == pytest.approx(6.0, abs=0.1)
        assert _find_row(coefs, "terms", "B")["coef"] == pytest.approx(-4.0, abs=0.1)
        assert _find_row(coefs, "terms", "C")["coef"] == pytest.approx(2.0, abs=0.1)
        assert _find_row(coefs, "terms", "A\u273BB")["coef"] == pytest.approx(3.0, abs=0.1)

    def test_e2e_rsm_ccd_generate_to_analysis_and_optimizer(self) -> None:
        # Step 1: Generate a 2-factor rotatable CCD in real units (X1 in [10, 30], X2 in [100, 200])
        gen_res = jasp.testing.run(
            doe_response_surface_methodology,
            None,
            {
                "designType": "centralCompositeDesign",
                "numberOfContinuous": 2,
                "continuousVariables": _make_cont_table(["Temp", "Pressure"], [10.0, 100.0], [30.0, 200.0]),
                "selectedRow": 0,  # 13 runs (4 cube + 5 center + 4 axial)
                "alphaType": "default",
                "codedOutput": False,
                "actualExporter": True,
                "exportDesignFile": "PipelineCCD",
                "setSeed": True,
                "seed": 21,
            },
        )
        design_df = gen_res.output_dataset("design_dataset")
        assert design_df.height == 13

        # Step 2: Populate quadratic surface peaking strictly inside design space at Temp=22, Pressure=140
        t = design_df["Temp"].to_numpy()
        p = design_df["Pressure"].to_numpy()
        y = 100.0 - 0.5 * (t - 22.0) ** 2 - 0.02 * (p - 140.0) ** 2 - 0.01 * (t - 22.0) * (p - 140.0)
        filled_df = design_df.with_columns(pl.Series("Response", y))

        # Step 3: Fit full quadratic RSM + optimize to maximize Response (target=105 > peak=100 so desirability strictly climbs to unique peak!)
        an_res = jasp.testing.run(
            doe_analysis,
            filled_df,
            {
                "designType": "responseSurfaceDesign",
                "dependentResponseSurface": ["Response"],
                "continuousFactorsResponseSurface": ["Temp", "Pressure"],
                "rsmPredefinedModel": True,
                "rsmPredefinedTerms": "fullQuadratic",
                "codeFactors": False,
                "contourSurfacePlot": True,
                "contourSurfacePlotType": "contourPlot",
                "contourSurfacePlotVariables": ["Temp", "Pressure"],
                "responsesResponseOptimizer": [
                    {
                        "variable": "Response",
                        "responseOptimizerGoal": "maximize",
                        "responseOptimizerTarget": 105.0,
                    }
                ],
                "responseOptimizerManualTarget": True,
                "optimizationSolutionTable": True,
                "optimizationPlot": True,
            },
        )
        sm = _find_table_by_title(an_res.document, "Model Summary")
        assert sm.rows[0]["rsq"] == pytest.approx(1.0, abs=1e-9)

        sol = an_res.table("ro_solution")
        assert sol.rows is not None
        assert sol.rows[0]["pred_0"] == pytest.approx(22.0, abs=0.05)
        assert sol.rows[0]["pred_1"] == pytest.approx(140.0, abs=0.2)
        assert sol.rows[0]["fit_0"] == pytest.approx(100.0, abs=0.05)
