"""Comprehensive parity, edge-case, CAS caching, and D11 safety tests for Control Charts (6 analyses)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp
from jasp.cache import LocalDiskCas
from jasp.results import CalloutNode, ColumnOutputNode, TableNode, VegaLitePlotNode
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    make_encoded_dataset,
    run as jasp_run,
)

from jasp_quality_control import MODULE
from jasp_quality_control._common import (
    c4_constants,
    control_chart_calculations,
    control_chart_label_value,
    d2_const,
    d3_const,
    g_chart_statistics,
    nelson_laws,
)
from jasp_quality_control.control_charts import (
    attributes_charts,
    multivariate_control_charts,
    rare_event_charts,
    time_weighted_charts,
    variables_charts_individuals,
    variables_charts_subgroups,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CLASSIC_DATASETS = _REPO_ROOT / "tmp" / "classic_refs" / "jaspQualityControl" / "tests" / "testthat" / "datasets"


def _extract_spec_datasets(spec: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Return all inline row-lists from a Vega-Lite v6 spec (supporting layered & vconcat specs)."""
    out: list[list[dict[str, Any]]] = []
    if "datasets" in spec and isinstance(spec["datasets"], dict):
        for rows in spec["datasets"].values():
            if isinstance(rows, list):
                out.append(rows)
    if "data" in spec and isinstance(spec["data"], dict) and isinstance(spec["data"].get("values"), list):
        out.append(spec["data"]["values"])
    for key in ("layer", "vconcat", "hconcat"):
        if key in spec and isinstance(spec[key], list):
            for child in spec[key]:
                if isinstance(child, dict):
                    out.extend(_extract_spec_datasets(child))
    return out


def _extract_text_labels(spec: dict[str, Any]) -> list[str]:
    """Collect all `label` strings from datasets inside a Vega-Lite spec."""
    labels: list[str] = []
    for ds in _extract_spec_datasets(spec):
        for row in ds:
            if isinstance(row, dict) and "label" in row and isinstance(row["label"], str):
                labels.append(row["label"])
    return labels


def _extract_panel_cl_labels(panel_spec: dict[str, Any], root_datasets: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract CL/UCL/LCL label rows from a single Vega-Lite panel."""
    labels: list[dict[str, Any]] = []
    for layer in panel_spec.get("layer", []):
        mark = layer.get("mark")
        mtype = mark.get("type") if isinstance(mark, dict) else mark
        if mtype != "text":
            continue
        data_ref = layer.get("data", {})
        rows = data_ref.get("values") or root_datasets.get(data_ref.get("name", ""), [])
        for r in rows:
            if isinstance(r, dict) and "x" in r and "y" in r and "label" in r:
                if any(tok in str(r["label"]) for tok in ("CL", ".")) or str(r["label"]).lstrip("-").isdigit():
                    labels.append(r)
    return labels


def _assert_theme_free_vegalite(spec: dict[str, Any]) -> None:
    """Assert theme-free Vega-Lite v6 invariants: no hardcoded background, no jasp_zoom, clip=True on data marks."""
    assert "background" not in spec
    raw_str = str(spec)
    assert "jasp_zoom" not in raw_str

    def _walk(node: dict[str, Any]) -> None:
        mark = node.get("mark")
        if isinstance(mark, dict):
            mtype = mark.get("type")
            if mtype in ("line", "point", "rule", "bar", "area", "text"):
                if mark.get("opacity") != 0:
                    assert mark.get("clip") is True, f"Mark {mtype} missing clip=True: {mark}"
        for k in ("layer", "vconcat", "hconcat"):
            for child in node.get(k, []) or []:
                if isinstance(child, dict):
                    _walk(child)

    _walk(spec)


# ===========================================================================
# 1. variablesChartsSubgroups
# ===========================================================================


class TestVariablesChartsSubgroups:
    def test_not_ready_returns_info_callout(self) -> None:
        res = jasp_run(
            variables_charts_subgroups,
            {"y": [1.0, 2.0, 3.0, 4.0]},
            {"dataFormat": "longFormat", "measurementLongFormat": ""},
        )
        assert_valid_document(res.document)
        assert isinstance(res.node("not_ready"), CalloutNode)

    def test_size_one_subgroups_error(self) -> None:
        df = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "g": ["g1", "g2", "g3", "g4"]})
        res = jasp_run(
            variables_charts_subgroups,
            df,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "y",
                "subgroupSizeType": "groupingVariable",
                "subgroup": "g",
            },
        )
        assert_valid_document(res.document)
        node = res.node("subgroup_size_one_error")
        assert isinstance(node, CalloutNode)
        assert "All subgroups are of size 1" in node.content

    def test_size_one_rows_carry_previous_limits_r_and_s(self) -> None:
        """Exact mirror of upstream `test-variablesChartsSubgroups-sizeOneSubgroups.R`."""
        df = pl.DataFrame(
            {
                "First": [1.0, 3.0, 2.0, 4.0, None],
                "Second": [2.0, None, 3.0, 5.0, 6.0],
                "Third": [1.5, None, 2.5, 4.5, None],
            }
        )
        d2_3 = d2_const(3)
        d3_3 = d3_const(3)
        c4_3, c5_3 = c4_constants(3)
        expected_r_ucl = 1.0 + 3.0 * d3_3 / d2_3  # 2.574...
        expected_s_ucl = 0.5 + 3.0 * c5_3 * 0.5 / c4_3  # 1.284...

        for chart_type, exp_cl, exp_ucl, exp_lbls in [
            ("xBarAndR", 1.0, expected_r_ucl, {"CL = 1", "LCL = 0", "UCL = 2.574"}),
            ("xBarAndS", 0.5, expected_s_ucl, {"CL = 0.5", "LCL = 0", "UCL = 1.284"}),
        ]:
            res = jasp_run(
                variables_charts_subgroups,
                df,
                {
                    "dataFormat": "wideFormat",
                    "measurementsWideFormat": ["First", "Second", "Third"],
                    "chartType": chart_type,
                    "xBarAndSUnbiasingConstant": True,
                },
            )
            assert_valid_document(res.document)
            plot = res.plot("control_charts_plot")
            _assert_theme_free_vegalite(plot.spec)
            labels = set(_extract_text_labels(plot.spec))
            assert exp_lbls.issubset(labels), f"{chart_type}: missing {exp_lbls - labels} in {labels}"
            assert not any("NaN" in lbl or "NA" in lbl for lbl in labels)
            assert "CL = 0" not in labels
            assert math.isclose(exp_cl, 1.0 if chart_type == "xBarAndR" else 0.5, rel_tol=1e-6)
            assert math.isclose(exp_ucl, 2.5744241 if chart_type == "xBarAndR" else 1.2840848, rel_tol=1e-4)

    def test_empty_stages_end_middle_and_repeated_occurrence(self) -> None:
        """Exact mirror of upstream `test-variablesChartsSubgroups-emptyStage.R`."""
        df_end = pl.DataFrame(
            {
                "First": [1.0, 3.0, 2.0, 5.0, None, None],
                "Second": [2.0, 4.0, 3.0, 6.0, None, None],
                "Stage": ["A", "A", "A", "A", "B", "B"],
            }
        )
        for chart_type in ("xBarAndS", "xBarAndR"):
            res = jasp_run(
                variables_charts_subgroups,
                df_end,
                {
                    "dataFormat": "wideFormat",
                    "measurementsWideFormat": ["First", "Second"],
                    "stagesWideFormat": "Stage",
                    "chartType": chart_type,
                },
            )
            assert_valid_document(res.document)
            note = res.node("plot_note")
            assert isinstance(note, CalloutNode)
            assert "Stage B has no observations" in note.content
            labels = _extract_text_labels(res.plot("control_charts_plot").spec)
            assert not any("NaN" in s or "NA" in s for s in labels)

        # Repeated stage occurrence (2nd occurrence of A is empty)
        df_rep = pl.DataFrame(
            {
                "First": [1.0, 3.0, 2.0, 5.0, None, None, 4.0, 2.0, 6.0],
                "Second": [2.0, 4.0, 3.0, 6.0, None, None, 5.0, 5.0, 3.0],
                "Stage": ["A", "A", "B", "B", "A", "A", "C", "C", "C"],
            }
        )
        res_rep = jasp_run(
            variables_charts_subgroups,
            df_rep,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["First", "Second"],
                "stagesWideFormat": "Stage",
                "chartType": "xBarAndS",
            },
        )
        assert_valid_document(res_rep.document)
        assert "Stage A (occurrence 2) has no observations" in res_rep.node("plot_note").content  # type: ignore[union-attr]

    def test_trailing_empty_rows_trimmed_in_manual_and_wide(self) -> None:
        """Exact mirror of upstream `test-variablesChartsSubgroups-trailingEmptyRows.R`."""
        rng = np.random.default_rng(1)
        vals = np.round(rng.normal(10.0, 1.0, 25), 3).tolist()

        # Leftover subgroup column must NOT keep trailing empty rows in manual mode
        df_long = pl.DataFrame(
            {
                "y": vals + [None] * 15,
                "lot": [f"L{i:02d}" for i in range(1, 41)],
            }
        )
        res_long = jasp_run(
            variables_charts_subgroups,
            df_long,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "y",
                "subgroup": "lot",
                "subgroupSizeType": "manual",
                "manualSubgroupSizeValue": 5,
                "chartType": "xBarAndR",
            },
        )
        assert_valid_document(res_long.document)
        # Verify exactly 5 subgroups (x in 1..5), not 8
        spec = res_long.plot("control_charts_plot").spec
        pts_ds = [ds for ds in _extract_spec_datasets(spec) if ds and "plotStatistic" in ds[0]]
        assert len(pts_ds) >= 2
        assert max(r["subgroup"] for r in pts_ds[0]) == 5

        # Wide format trailing empty rows
        df_wide = pl.DataFrame(
            {
                col: [vals[i * 5 + j] for i in range(5)] + [None] * 7
                for j, col in enumerate(["a", "b", "c", "d", "e"])
            }
        )
        res_wide = jasp_run(
            variables_charts_subgroups,
            df_wide,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["a", "b", "c", "d", "e"],
                "chartType": "xBarAndR",
            },
        )
        assert_valid_document(res_wide.document)
        pts_wide = [ds for ds in _extract_spec_datasets(res_wide.plot("control_charts_plot").spec) if ds and "plotStatistic" in ds[0]]
        assert max(r["subgroup"] for r in pts_wide[0]) == 5

    def test_wide_format_known_parameters_warning_limits_fixed_size_and_report(self) -> None:
        df = pl.DataFrame(
            {
                "m1": [10.0, 10.5, 9.8, 10.2, 10.1, 15.0],
                "m2": [10.2, 10.1, 9.9, 10.4, 10.0, 15.2],
                "m3": [9.9, 10.3, 10.1, None, 9.8, 14.9],
                "ts": ["T1", "T2", "T3", "T4", "T5", "T6"],
            }
        )
        res = jasp_run(
            variables_charts_subgroups,
            df,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["m1", "m2", "m3"],
                "axisLabels": "ts",
                "chartType": "xBarAndS",
                "warningLimits": True,
                "knownParameters": True,
                "knownParametersMean": 10.0,
                "knownParametersSd": 0.5,
                "subgroupSizeUnequal": "fixedSubgroupSize",
                "fixedSubgroupSizeValue": 3,
                "testSet": "nelsonLaws",
            },
        )
        assert_valid_document(res.document)
        _assert_theme_free_vegalite(res.plot("control_charts_plot").spec)
        tbl = res.table("xbar_table")
        assert tbl.rows is not None
        assert any("Point 6 (T6)" in str(r.get("test1", "")) for r in tbl.rows)

        # Report mode
        res_rep = jasp_run(
            variables_charts_subgroups,
            df,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["m1", "m2", "m3"],
                "chartType": "xBarAndR",
                "report": True,
                "reportMetaData": True,
                "reportTitleText": "My Subgroups Report",
                "reportPerformedByText": "QA Lead",
            },
        )
        assert_valid_document(res_rep.document)
        assert res_rep.table("report_metadata").title == "My Subgroups Report"
        assert res_rep.plot("report_plot").title == "My Subgroups Report"

        # Grouping variable method: newLabel vs sameLabel on non-adjacent [A, A, B, B, A, A]
        df_grp = pl.DataFrame({"y": [10.0, 10.2, 12.0, 12.4, 10.1, 10.3], "g": ["A", "A", "B", "B", "A", "A"]})
        res_new = jasp_run(
            variables_charts_subgroups,
            df_grp,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "y",
                "subgroupSizeType": "groupingVariable",
                "subgroup": "g",
                "groupingVariableMethod": "newLabel",
                "chartType": "xBarAndR",
            },
        )
        res_same = jasp_run(
            variables_charts_subgroups,
            df_grp,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "y",
                "subgroupSizeType": "groupingVariable",
                "subgroup": "g",
                "groupingVariableMethod": "sameLabel",
                "chartType": "xBarAndR",
            },
        )
        assert_valid_document(res_new.document)
        assert_valid_document(res_same.document)
        pts_new = [ds for ds in _extract_spec_datasets(res_new.plot("control_charts_plot").spec) if ds and "plotStatistic" in ds[0]][0]
        pts_same = [ds for ds in _extract_spec_datasets(res_same.plot("control_charts_plot").spec) if ds and "plotStatistic" in ds[0]][0]
        assert max(r["subgroup"] for r in pts_new) == 3
        assert max(r["subgroup"] for r in pts_same) == 2

        # Subgroup size > 50 for R chart gives error callout
        df_51 = pl.DataFrame({f"v{i}": [float(i), float(i) + 0.5, float(i) - 0.5] for i in range(51)})
        res_51 = jasp_run(
            variables_charts_subgroups,
            df_51,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": [f"v{i}" for i in range(51)],
                "chartType": "xBarAndR",
            },
        )
        assert_valid_document(res_51.document)
        assert "Subgroup size is >50" in res_51.node("subgroup_size_gt_50_error").content  # type: ignore[union-attr]

    @pytest.mark.skipif(
        not (_CLASSIC_DATASETS / "variableChartsSubgroups" / "variableChartsSubgroupsLongFormatDebug.csv").exists(),
        reason="Classic ref CSV not present",
    )
    def test_upstream_stage_missing_manual_size_and_wide_limits(self) -> None:
        """Exact golden verification against upstream `test-variablesChartsSubgroups-stageMissingManualSize.R` & regression."""
        csv_long = _CLASSIC_DATASETS / "variableChartsSubgroups" / "variableChartsSubgroupsLongFormatDebug.csv"
        res = jasp_run(
            variables_charts_subgroups,
            csv_long,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "Diameter",
                "stagesLongFormat": "StageMissing15",
                "subgroupSizeType": "manual",
                "manualSubgroupSizeValue": 5,
                "chartType": "xBarAndR",
                "testSet": "jaspDefault",
            },
        )
        assert_valid_document(res.document)
        labels = set(_extract_text_labels(res.plot("control_charts_plot").spec))
        assert all(any(tok in lbl for lbl in labels) for tok in ("-7.356", "-6.796", "CL = -7.136"))
        note = res.node("plot_note").content  # type: ignore[union-attr]
        assert "more than one stage" not in note
        assert "Removed 15 observation(s) that were not assigned to any stage." in note

        # Wide format dm1-dm3 vs dm1, dm2, dm6 (test-regression-variableschartssubgroups.R)
        df_wide = pl.read_csv(_CLASSIC_DATASETS / "variableChartsSubgroups" / "variableChartsSubgroupsWideFormatDebug.csv")
        dm6 = df_wide["dm3"].to_numpy().copy()
        dm6[9] += 12.0
        df_wide = df_wide.with_columns(pl.Series("dm6", dm6))
        res_swap = jasp_run(
            variables_charts_subgroups,
            df_wide,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": ["dm1", "dm2", "dm6"],
                "chartType": "xBarAndR",
                "testSet": "jaspDefault",
            },
        )
        assert_valid_document(res_swap.document)
        r_tbl = res_swap.table("second_table")
        assert r_tbl.rows == [{"test1": "Point 10"}]


# ===========================================================================
# 2. variablesChartsIndividuals
# ===========================================================================


class TestVariablesChartsIndividuals:
    def test_xmr_exact_limits_and_signals(self) -> None:
        """Exact mirror of upstream `test-regression-variableschartsindividuals.R`."""
        y2 = [
            22.17, 25.4, 20.96, 25.15, 24.08, 25.36, 27.15, 23.69, 23.19, 22.6,
            26.9, 25.31, 23.07, 22.45, 26.02, 24.64, 31.5, 25.99, 25.06, 24.68,
            25.14, 24.67, 23.38, 26.04, 24.23, 25.3, 24.2, 24.29, 25.53, 25.97,
        ]
        res = jasp_run(
            variables_charts_individuals,
            {"y2": y2},
            {
                "measurement": "y2",
                "xmrChart": True,
                "xmrChartMovingRangeLength": 2,
                "controlLimitsNumberOfSigmas": 3,
                "testSet": "jaspDefault",
            },
        )
        assert_valid_document(res.document)
        _assert_theme_free_vegalite(res.plot("xmr_plot").spec)
        assert res.table("table_i").rows == [{"test1": "Point 17"}]
        assert res.table("table_mr").rows == [{"test1": "Point 17"}]

        # Check exact calculated CL / UCL / LCL against R golden values
        calc_i = control_chart_calculations(np.array(y2).reshape(-1, 1), "I", moving_range_length=2)
        calc_mr = control_chart_calculations(np.array(y2).reshape(-1, 1), "MR", moving_range_length=2)
        assert math.isclose(calc_i["clData"][0]["center"], 24.804, abs_tol=1e-5)
        assert math.isclose(calc_i["clData"][0]["UCL"], 30.17451, abs_tol=1e-4)
        assert math.isclose(calc_i["clData"][0]["LCL"], 19.43349, abs_tol=1e-4)
        assert math.isclose(calc_mr["clData"][0]["center"], 2.01931, abs_tol=1e-5)
        assert math.isclose(calc_mr["clData"][0]["UCL"], 6.597667, abs_tol=1e-4)
        assert calc_mr["clData"][0]["LCL"] == 0.0

    def test_recurring_stages_and_stage_positions(self) -> None:
        """Exact mirror of upstream `test-variablesChartsIndividuals-recurringStages.R` & `test-variablesChartsIndividuals.R` 6.4/6.5."""
        # Non-alphabetical stages: "Before" then "After" with OOC at row 18
        df = pl.DataFrame(
            {
                "Viscosity": [10.0, 11.0] * 5 + [20.0, 21.0, 20.0, 21.0, 20.0, 21.0, 20.0, 40.0, 20.0, 21.0],
                "Stage": ["Before"] * 10 + ["After"] * 10,
                "Day": [f"Day {i}" for i in range(1, 21)],
            }
        )
        res = jasp_run(
            variables_charts_individuals,
            df,
            {
                "measurement": "Viscosity",
                "stage": "Stage",
                "axisLabels": "Day",
                "xmrChart": True,
                "xmrChartMovingRangeLength": 2,
                "testSet": "custom",
                "rule1": True,
                "rule2": False,
                "rule3": False,
                "rule4": False,
                "rule5": False,
                "rule6": False,
                "rule7": False,
                "rule8": False,
            },
        )
        assert_valid_document(res.document)
        assert res.table("table_i").rows == [{"stage": "After", "test1": "Point 18 (Day 18)"}]
        assert [r["test1"] for r in (res.table("table_mr").rows or [])] == [
            "Point 18 (Day 18)",
            "Point 19 (Day 19)",
        ]

        # Recurring stages A, B, A -> 3 separate stages in row order; MR has no jump across boundaries
        rng = np.random.default_rng(42)
        y = np.concatenate([rng.normal(10, 0.5, 25), rng.normal(10.3, 0.5, 20), rng.normal(9.8, 0.5, 25)])
        y[29] = 16.0  # row 30 (stage B)
        df_rec = pl.DataFrame(
            {
                "y": y.tolist(),
                "stage": ["A"] * 25 + ["B"] * 20 + ["A"] * 25,
                "time": [f"t{i}" for i in range(1, 71)],
            }
        )
        res_rec = jasp_run(
            variables_charts_individuals,
            df_rec,
            {"measurement": "y", "stage": "stage", "axisLabels": "time", "xmrChart": True},
        )
        assert_valid_document(res_rec.document)
        i_rows = res_rec.table("table_i").rows or []
        assert any(r.get("stage") == "B" and r.get("test1") == "Point 30 (t30)" for r in i_rows)

        # Verify stage headers A, B, A (3 stages)
        labels = _extract_text_labels(res_rec.plot("xmr_plot").spec)
        assert labels.count("A") >= 2
        assert labels.count("B") >= 1

    def test_autocorrelation_plot_and_missing_value_guard(self) -> None:
        df = pl.DataFrame({"y": [float(i % 5) + 0.1 * i for i in range(30)]})
        res = jasp_run(
            variables_charts_individuals,
            df,
            {
                "measurement": "y",
                "xmrChart": False,
                "autocorrelationPlot": True,
                "autocorrelationPlotLagsNumber": 10,
                "autocorrelationPlotCiLevel": 0.95,
            },
        )
        assert_valid_document(res.document)
        _assert_theme_free_vegalite(res.plot("autocorrelation_plot").spec)

        # Missing value in series -> error callout on ACF plot
        df_na = pl.DataFrame({"y": [1.0, 2.0, None, 4.0, 5.0]})
        res_na = jasp_run(
            variables_charts_individuals,
            df_na,
            {"measurement": "y", "xmrChart": True, "autocorrelationPlot": True},
        )
        assert_valid_document(res_na.document)
        assert "uninterrupted series" in res_na.node("autocorrelation_error").content  # type: ignore[union-attr]

    def test_report_mode_no_components_error_and_full_report(self) -> None:
        df = pl.DataFrame({"y": [1.0, 2.0, 1.5, 2.5, 2.0, 1.8]})
        res_empty = jasp_run(
            variables_charts_individuals,
            df,
            {
                "measurement": "y",
                "report": True,
                "reportMetaData": False,
                "reportIMRChart": False,
                "reportAutocorrelationChart": False,
            },
        )
        assert_valid_document(res_empty.document)
        assert "No report components selected" in res_empty.node("report_empty").content  # type: ignore[union-attr]

        res_full = jasp_run(
            variables_charts_individuals,
            df,
            {
                "measurement": "y",
                "report": True,
                "reportMetaData": True,
                "reportIMRChart": True,
                "reportAutocorrelationChart": True,
                "reportTitleText": "Individuals Report",
            },
        )
        assert_valid_document(res_full.document)
        assert res_full.plot("xmr_plot") is not None
        assert res_full.plot("autocorrelation_plot") is not None


# ===========================================================================
# 3. attributesCharts
# ===========================================================================


class TestAttributesCharts:
    def test_laney_p_and_u_exact_formulas_and_order_invariance(self) -> None:
        """Exact mirror of upstream `test-verified-attributesCharts-laney.R`."""
        counts = np.array([1, 40, 2, 50, 1, 60], dtype=float)
        sizes = np.array([10, 1000, 10, 1000, 10, 1000], dtype=float)
        df = pl.DataFrame({"count": counts.tolist(), "size": sizes.tolist()})

        for family, chart_opt, is_p in [
            ("defectives", "laneyPPrimeChart", True),
            ("defects", "laneyUPrimeChart", False),
        ]:
            opts: dict[str, Any] = {
                "defectiveOrDefect": "count",
                "total": "size",
                "attributesChart": family,
            }
            if is_p:
                opts["attributesChartDefectivesChartType"] = chart_opt
            else:
                opts["attributesChartDefectsChartType"] = chart_opt

            res = jasp_run(attributes_charts, df, opts)
            assert_valid_document(res.document)
            spec = res.plot("attributes_chart_plot").spec
            _assert_theme_free_vegalite(spec)

            # Independent Laney (2002) reference
            center = counts.sum() / sizes.sum()
            s = np.sqrt(center * (1.0 - center) / sizes) if is_p else np.sqrt(center / sizes)
            z = (counts / sizes - center) / s
            sigma_z = np.mean(np.abs(np.diff(z))) / 1.128
            exp_ucl = np.minimum(1.0, center + 3.0 * s * sigma_z) if is_p else center + 3.0 * s * sigma_z
            exp_lcl = np.maximum(0.0, center - 3.0 * s * sigma_z)

            step_ds = [ds for ds in _extract_spec_datasets(spec) if ds and "UCL" in ds[0]][0]
            # First 6 entries correspond to samples 1..6 (7th is closing step)
            got_ucl = np.array([r["UCL"] for r in step_ds[:6]])
            got_lcl = np.array([r["LCL"] for r in step_ds[:6]])
            np.testing.assert_allclose(got_ucl, exp_ucl, atol=1e-10)
            np.testing.assert_allclose(got_lcl, exp_lcl, atol=1e-10)
            assert math.isclose(got_ucl[0], 0.4084, abs_tol=1e-3)
            assert math.isclose(got_ucl[1], 0.0866, abs_tol=1e-3)
            assert math.isclose(got_lcl[1], 0.0151, abs_tol=1e-2)

    def test_p_chart_subgroup_specific_limits_and_ucl_cap(self) -> None:
        """Exact mirror of `test-attributesCharts.R` lines 148-173 & `test-regression-attributescharts.R`."""
        # Subgroup 7 exceeds its own UCL (0.1348)
        df = pl.DataFrame({"D": [4, 5, 3, 4, 5, 4, 14, 4], "N": [80, 85, 90, 82, 88, 84, 100, 81]})
        res = jasp_run(
            attributes_charts,
            df,
            {
                "defectiveOrDefect": "D",
                "total": "N",
                "attributesChart": "defectives",
                "attributesChartDefectivesChartType": "pChart",
            },
        )
        assert_valid_document(res.document)
        assert res.table("nelson_table").rows == [{"test1": 7}]

        # All UCLs capped at 1 while LCLs still vary
        df_cap = pl.DataFrame({"D": [19, 10, 28, 9], "N": [20, 10, 30, 10]})
        res_cap = jasp_run(
            attributes_charts,
            df_cap,
            {
                "defectiveOrDefect": "D",
                "total": "N",
                "attributesChart": "defectives",
                "attributesChartDefectivesChartType": "pChart",
            },
        )
        assert_valid_document(res_cap.document)
        step_ds = [ds for ds in _extract_spec_datasets(res_cap.plot("attributes_chart_plot").spec) if ds and "UCL" in ds[0]][0]
        assert all(r["UCL"] == 1.0 for r in step_ds[:4])
        assert len({round(r["LCL"], 6) for r in step_ds[:4]}) > 1

    def test_nelson_rules_shift_trend_and_xmr_allsix(self) -> None:
        """Exact mirror of `test-regression-attributescharts.R` lines 69-147."""
        # Unequal sizes shift & Minitab-convention 7-increase trend (8 points)
        df_trend = pl.DataFrame(
            {
                "count": [3, 6, 3, 6, 3, 6, 3, 8, 5, 12, 7, 16, 9, 20, 11, 12],
                "size": [100, 200] * 8,
            }
        )
        res_p = jasp_run(
            attributes_charts,
            df_trend,
            {
                "defectiveOrDefect": "count",
                "total": "size",
                "attributesChart": "defectives",
                "attributesChartDefectivesChartType": "pChart",
            },
        )
        assert_valid_document(res_p.document)
        rows = res_p.table("nelson_table").rows or []
        assert [r["test2"] for r in rows if r.get("test2") is not None] == [7, 8, 9, 16]
        assert [r["test3"] for r in rows if r.get("test3") is not None] == [14, 15]

        # X-mR allsix tests (tests 7 & 8) + missing sample skips moving range and preserves source labels
        counts_xmr = [8, 2, 9, 3, 8, 2, 9, 3] + [6, 5] * 9
        res_xmr = jasp_run(
            attributes_charts,
            {"count": counts_xmr, "size": [100] * len(counts_xmr)},
            {"defectiveOrDefect": "count", "total": "size", "attributesChart": "xmr"},
        )
        assert_valid_document(res_xmr.document)
        rows_i = res_xmr.table("nelson_table_i").rows or []
        assert [r["test7"] for r in rows_i if r.get("test7") is not None] == [23, 24, 25, 26]
        assert [r["test8"] for r in rows_i if r.get("test8") is not None] == [8]

        # Missing sample with timestamp labels on X-mR
        counts_gap: list[float | None] = [3, 3, 3, 3, 3, 3, None, 20, 3, 3, 3]
        lots = [chr(ord("A") + i) for i in range(len(counts_gap))]
        res_gap = jasp_run(
            attributes_charts,
            {"count": counts_gap, "size": [50] * len(counts_gap), "lot": lots},
            {"defectiveOrDefect": "count", "total": "size", "timeStamp": "lot", "attributesChart": "xmr"},
        )
        assert_valid_document(res_gap.document)
        assert res_gap.table("nelson_table_mr").rows == [{"test1": "I"}]
        assert "Removed 1 observation(s) with missing values." in res_gap.node("missing_values_note").content  # type: ignore[union-attr]

    def test_active_family_validation_and_blank_timestamp_fallback(self) -> None:
        # Defective count > sample size rejected for binomial charts, accepted for Poisson u/c charts
        df_over = pl.DataFrame({"count": [12, 18, 9], "size": [10, 10, 10]})
        with pytest.raises(ValueError, match="cannot exceed the sample size"):
            jasp_run(
                attributes_charts,
                df_over,
                {
                    "defectiveOrDefect": "count",
                    "total": "size",
                    "attributesChart": "defectives",
                    "attributesChartDefectivesChartType": "npChart",
                },
            )
        # Same data valid for cChart & uChart
        res_c = jasp_run(
            attributes_charts,
            df_over,
            {
                "defectiveOrDefect": "count",
                "total": "size",
                "attributesChart": "defects",
                "attributesChartDefectsChartType": "cChart",
            },
        )
        assert_valid_document(res_c.document)

        # Unequal sample sizes rejected for npChart and cChart
        with pytest.raises(ValueError, match="Samples must be equal in size"):
            jasp_run(
                attributes_charts,
                {"count": [1, 2, 3], "size": [10, 20, 10]},
                {
                    "defectiveOrDefect": "count",
                    "total": "size",
                    "attributesChart": "defectives",
                    "attributesChartDefectivesChartType": "npChart",
                },
            )

        # Blank timestamp falls back to 1-based source number without dropping sample
        df_ts = pl.DataFrame({"count": [2, 2, 2, 30, 2, 2], "size": [50] * 6, "lot": ["A", "B", "C", None, "E", "F"]})
        res_ts = jasp_run(
            attributes_charts,
            df_ts,
            {
                "defectiveOrDefect": "count",
                "total": "size",
                "timeStamp": "lot",
                "attributesChart": "defectives",
                "attributesChartDefectivesChartType": "pChart",
            },
        )
        assert_valid_document(res_ts.document)
        assert res_ts.table("nelson_table").rows == [{"test1": "4"}]
        assert "missing_values_note" not in res_ts.node_ids

        # Non-consecutive complete samples rejected for Laney/X-mR
        with pytest.raises(ValueError, match="At least two consecutive samples"):
            jasp_run(
                attributes_charts,
                {"count": [3.0, None, 6.0], "size": [10.0, 10.0, 10.0]},
                {
                    "defectiveOrDefect": "count",
                    "total": "size",
                    "attributesChart": "defectives",
                    "attributesChartDefectivesChartType": "laneyPPrimeChart",
                },
            )

        # Report mode keeps omission note even when reportMetaData=False
        res_rep_na = jasp_run(
            attributes_charts,
            {"count": [2.0, 3.0, None, 12.0, 5.0, 2.0], "size": [50.0] * 6},
            {
                "defectiveOrDefect": "count",
                "total": "size",
                "attributesChart": "defectives",
                "attributesChartDefectivesChartType": "pChart",
                "report": True,
                "reportMetaData": False,
            },
        )
        assert_valid_document(res_rep_na.document)
        assert any(
            "Removed 1 observation(s) with missing values." in str(r.get("value", ""))
            for r in (res_rep_na.table("report_metadata").rows or [])
        )

    @pytest.mark.skipif(
        not (_CLASSIC_DATASETS / "attributeCharts" / "SPC_P.csv").exists(),
        reason="Classic ref CSV not present",
    )
    def test_upstream_spc_p_and_spc_np_golden_limits(self) -> None:
        # c chart on SPC_NP.csv matches test-results-for-c-chart snapshot
        res_c = jasp_run(
            attributes_charts,
            _CLASSIC_DATASETS / "attributeCharts" / "SPC_NP.csv",
            {
                "defectiveOrDefect": "D",
                "total": "Size",
                "attributesChart": "defects",
                "attributesChartDefectsChartType": "cChart",
            },
        )
        assert_valid_document(res_c.document)
        got_c_t1 = [r["test1"] for r in (res_c.table("nelson_table").rows or [])]
        assert got_c_t1 == [1, 3, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20]
        labels_c = set(_extract_text_labels(res_c.plot("attributes_chart_plot").spec))
        assert {"CL = 44.5", "UCL = 64.5125", "LCL = 24.4875"}.issubset(labels_c)

        # X-mR on SPC_P.csv matches golden CL/UCL/LCL
        res_xmr = jasp_run(
            attributes_charts,
            _CLASSIC_DATASETS / "attributeCharts" / "SPC_P.csv",
            {"defectiveOrDefect": "D", "total": "Size", "attributesChart": "xmr"},
        )
        assert_valid_document(res_xmr.document)
        labels_xmr = set(_extract_text_labels(res_xmr.plot("attributes_chart_plot").spec))
        assert {"CL = 0.1615", "UCL = 0.29487", "LCL = 0.0282", "CL = 0.0501", "UCL = 0.1638", "LCL = 0"}.issubset(
            labels_xmr
        )


# ===========================================================================
# 4. timeWeightedCharts
# ===========================================================================


class TestTimeWeightedCharts:
    def test_cusum_single_subgroup_stage_and_recurring_stages_negative_target(self) -> None:
        """Exact mirror of `test-timeWeightedCharts.R` LF2.3 and recurring stages + negative target."""
        # Single-subgroup stage B keeps lower points lower (jasp-issues#4672)
        df_single = pl.DataFrame({"Measurement": [-10.0] * 10 + [0.0], "Stage": ["A"] * 10 + ["B"]})
        res_single = jasp_run(
            time_weighted_charts,
            df_single,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "Measurement",
                "stagesLongFormat": "Stage",
                "subgroupSizeType": "individual",
                "cumulativeSumChart": True,
                "cumulativeSumChartSdSource": "historical",
                "cumulativeSumChartSdValue": 1.0,
                "cumulativeSumChartNumberSd": 3.0,
            },
        )
        assert_valid_document(res_single.document)
        rows = res_single.table("cusum_table").rows or []
        assert [r["test1"] for r in rows] == [f"Point {i} - lower" for i in range(1, 11)]

        # Recurring stage A, B, A with timestamps & negative target shift invariance
        df_rec = pl.DataFrame(
            {
                "Measurement": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0],
                "Stage": ["A"] * 4 + ["B"] * 5 + ["A"] * 3,
                "Day": [f"D{i}" for i in range(1, 13)],
            }
        )
        opts_rec = {
            "dataFormat": "longFormat",
            "measurementLongFormat": "Measurement",
            "stagesLongFormat": "Stage",
            "subgroup": "Day",
            "subgroupSizeType": "individual",
            "cumulativeSumChart": True,
            "cumulativeSumChartTarget": 10.0,
            "cumulativeSumChartSdSource": "historical",
            "cumulativeSumChartSdValue": 1.0,
        }
        res_rec = jasp_run(time_weighted_charts, df_rec, opts_rec)
        assert_valid_document(res_rec.document)
        rows_rec = res_rec.table("cusum_table").rows or []
        expected_pts = [
            ("B", "Point 8 - upper (D8)"),
            ("B", "Point 9 - upper (D9)"),
            ("A", "Point 10 - upper (D10)"),
            ("A", "Point 11 - upper (D11)"),
            ("A", "Point 12 - upper (D12)"),
        ]
        assert [(r["stage"], r["test1"]) for r in rows_rec] == expected_pts

        # Translating data & target by -17 gives identical signals (negative target test)
        df_neg = df_rec.with_columns((pl.col("Measurement") - 17.0).alias("Measurement"))
        opts_neg = dict(opts_rec, cumulativeSumChartTarget=-7.0)
        res_neg = jasp_run(time_weighted_charts, df_neg, opts_neg)
        assert_valid_document(res_neg.document)
        assert [(r["stage"], r["test1"]) for r in (res_neg.table("cusum_table").rows or [])] == expected_pts

    def test_ewma_and_cusum_mr_errors_and_partial_report_failure(self) -> None:
        """Exact mirror of `test-timeWeightedCharts.R` MR1, MR4, MR9, MR11."""
        rng = np.random.default_rng(1)
        df_st = pl.DataFrame(
            {
                "Measurement": rng.normal(0.0, 1.0, 14).tolist(),
                "Stage": ["A"] * 6 + ["B"] * 6 + ["C"] * 2,
            }
        )
        # In report mode: CUSUM uses MR length 2 (succeeds on stage C len=2), EWMA uses MR length 3 (fails!)
        res = jasp_run(
            time_weighted_charts,
            df_st,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "Measurement",
                "stagesLongFormat": "Stage",
                "subgroupSizeType": "individual",
                "cumulativeSumChart": True,
                "cumulativeSumChartSdSource": "data",
                "cumulativeSumChartSdMethod": "averageMovingRange",
                "cumulativeSumChartAverageMovingRangeLength": 2,
                "exponentiallyWeightedMovingAverageChart": True,
                "exponentiallyWeightedMovingAverageChartSdSource": "data",
                "exponentiallyWeightedMovingAverageChartSdMethod": "averageMovingRange",
                "exponentiallyWeightedMovingAverageChartMovingRangeLength": 3,
                "report": True,
            },
        )
        assert_valid_document(res.document)
        assert res.plot("cusum_plot") is not None
        assert "stage 'C' has fewer than 3 consecutive" in res.node("ewma_error").content  # type: ignore[union-attr]

        # Missing first observation -> NaN limit at index 0, finite thereafter (MR11)
        df_first_na = pl.DataFrame({"Measurement": [None, 1.2, 2.3, 1.8, 2.9, 2.1, 1.7, 2.4]})
        res_na = jasp_run(
            time_weighted_charts,
            df_first_na,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": "Measurement",
                "subgroupSizeType": "individual",
                "cumulativeSumChart": True,
                "exponentiallyWeightedMovingAverageChart": True,
            },
        )
        assert_valid_document(res_na.document)
        _assert_theme_free_vegalite(res_na.plot("cusum_plot").spec)
        _assert_theme_free_vegalite(res_na.plot("ewma_plot").spec)

    def test_wide_format_large_subgroups_ewma_and_cusum(self) -> None:
        """Verify wide format with subgroup size n=10 using both s-bar and r-bar."""
        rng = np.random.default_rng(7)
        mat = rng.normal(50.0, 2.0, size=(20, 10))
        mat[15:, :] += 3.0  # shift in last 5 subgroups
        df = pl.DataFrame({f"c{j + 1}": mat[:, j].tolist() for j in range(10)})
        for method in ("s", "r"):
            res = jasp_run(
                time_weighted_charts,
                df,
                {
                    "dataFormat": "wideFormat",
                    "measurementsWideFormat": [f"c{j + 1}" for j in range(10)],
                    "cumulativeSumChart": True,
                    "cumulativeSumChartTarget": 50.0,
                    "cumulativeSumChartSdSource": "data",
                    "cumulativeSumChartSdMethod": method,
                    "exponentiallyWeightedMovingAverageChart": True,
                    "exponentiallyWeightedMovingAverageChartSdSource": "data",
                    "exponentiallyWeightedMovingAverageChartSdMethod": method,
                },
            )
            assert_valid_document(res.document)
            _assert_theme_free_vegalite(res.plot("cusum_plot").spec)
            _assert_theme_free_vegalite(res.plot("ewma_plot").spec)
            # Shift should be flagged in both CUSUM and EWMA tables
            cusum_rows = res.table("cusum_table").rows or []
            ewma_rows = res.table("ewma_table").rows or []
            assert any("Point 20 - upper" in str(r.get("test1", "")) for r in cusum_rows)
            assert any("Point 20" in str(r.get("test1", "")) for r in ewma_rows)


# ===========================================================================
# 5. rareEventCharts
# ===========================================================================


class TestRareEventCharts:
    def test_g_chart_probability_limits_exact(self) -> None:
        """Exact mirror of upstream `test-rareEventCharts.R` 17.1-17.4."""
        g1 = g_chart_statistics(np.array([1.0]), phase2_proportion=0.01)
        assert g1["LCL"] == 0.0
        assert math.isclose(g1["CL"], 67.96772, abs_tol=1e-5)
        assert math.isclose(g1["UCL"], 656.45696, abs_tol=1e-5)
        assert g_chart_statistics(np.array([1.0]), phase2_proportion=0.5)["CL"] == 0.0
        assert g_chart_statistics(np.array([1.0]), phase2_proportion=0.001)["LCL"] > 0.0
        g_one = g_chart_statistics(np.array([1.0]), phase2_proportion=1.0)
        assert (g_one["LCL"], g_one["CL"], g_one["UCL"]) == (0.0, 0.0, 0.0)

    def test_benneyan_rule_9_and_t_chart_weibull_exponential_phase2(self) -> None:
        # Synthetic opportunities with 3 consecutive zeros -> Benneyan Rule 9 fires at points 5 and 6
        opps = [12, 8, 0, 0, 0, 0, 15, 20, 10, 5, 18, 9]
        res = jasp_run(
            rare_event_charts,
            {"opps": opps},
            {
                "variable": "opps",
                "dataType": "dataTypeInterval",
                "dataTypeIntervalType": "opportunities",
                "gChart": True,
                "tChart": True,
                "tChartDistribution": "weibull",
                "testSet": "custom",
                "rule1": True,
                "rule2": False,
                "rule3": False,
                "rule4": False,
                "rule9": True,
                "rule9Value": 3,
            },
        )
        assert_valid_document(res.document)
        _assert_theme_free_vegalite(res.plot("g_chart_plot").spec)
        _assert_theme_free_vegalite(res.plot("t_chart_plot").spec)
        g_rows = res.table("g_chart_table").rows or []
        assert [r["test9"] for r in g_rows if r.get("test9")] == ["Point 5", "Point 6"]

        # Phase 2 exponential T-chart exact quantiles
        res_exp = jasp_run(
            rare_event_charts,
            {"t": [1.2, 2.5, 0.8, 3.1, 4.0, 2.2]},
            {
                "variable": "t",
                "dataType": "dataTypeInterval",
                "dataTypeIntervalType": "hours",
                "gChart": False,
                "tChart": True,
                "tChartDistribution": "exponential",
                "tChartDistributionParameterSource": "historical",
                "tChartHistoricalParametersScale": 2.0,
            },
        )
        assert_valid_document(res_exp.document)
        exp_cl = float(stats.weibull_min.ppf(0.5, c=1.0, scale=2.0))
        exp_ucl = float(stats.weibull_min.ppf(float(stats.norm.cdf(3.0)), c=1.0, scale=2.0))
        labels = set(_extract_text_labels(res_exp.plot("t_chart_plot").spec))
        assert f"CL = {control_chart_label_value(exp_cl)}" in labels
        assert f"UCL = {control_chart_label_value(exp_ucl)}" in labels

    def test_date_time_parsing_error_and_negative_interval_error(self) -> None:
        res_bad = jasp_run(
            rare_event_charts,
            {"d": ["not-a-date", "also-bad"]},
            {
                "variable": "d",
                "dataType": "dataTypeDates",
                "dataTypeDatesStructure": "dateOnly",
                "dataTypeDatesFormatDate": "ymd",
            },
        )
        assert_valid_document(res_bad.document)
        assert "Date/time conversion returned no valid values" in res_bad.node("datetime_parse_error").content  # type: ignore[union-attr]

        res_neg = jasp_run(
            rare_event_charts,
            {"d": ["2024-05-10", "2024-05-01"]},
            {
                "variable": "d",
                "dataType": "dataTypeDates",
                "dataTypeDatesStructure": "dateOnly",
                "dataTypeDatesFormatDate": "ymd",
            },
        )
        assert_valid_document(res_neg.document)
        assert "Negative values for time/intervals detected" in res_neg.node("negative_interval_error").content  # type: ignore[union-attr]

        # timeDate with IMp (12-hour AM/PM) and timeOnly with HMS (minutes auto-unit)
        res_td = jasp_run(
            rare_event_charts,
            {"td": ["9:00am 01-01-2024", "12:30pm 01-01-2024", "2:15pm 01-01-2024", "6:00pm 01-01-2024"]},
            {
                "variable": "td",
                "dataType": "dataTypeDates",
                "dataTypeDatesStructure": "timeDate",
                "dataTypeDatesFormatDate": "dmy",
                "dataTypeDatesFormatTime": "IMp",
                "gChart": True,
                "tChart": True,
            },
        )
        assert_valid_document(res_td.document)
        assert "Hours between events" in str(res_td.plot("g_chart_plot").spec)

        res_mins = jasp_run(
            rare_event_charts,
            {"tm": ["08:00:00", "08:15:30", "08:25:00", "08:40:00", "08:50:00"]},
            {
                "variable": "tm",
                "dataType": "dataTypeDates",
                "dataTypeDatesStructure": "timeOnly",
                "dataTypeDatesFormatTime": "HMS",
                "gChart": True,
                "tChart": False,
            },
        )
        assert_valid_document(res_mins.document)
        assert "Minutes between events" in str(res_mins.plot("g_chart_plot").spec)

    @pytest.mark.skipif(
        not (_CLASSIC_DATASETS / "rareEventCharts" / "rareEventCharts.csv").exists(),
        reason="Classic ref CSV not present",
    )
    def test_upstream_rare_event_dates_time_and_all_rules_golden(self) -> None:
        """Exact golden verification against upstream `test-rareEventCharts.R` SVG & table snapshots."""
        csv_main = _CLASSIC_DATASETS / "rareEventCharts" / "rareEventCharts.csv"
        # MD (leap-year parity with lubridate!), MDHM, DM, DMY, MDY, YMD
        cases = [
            ("MD", "dateOnly", "md", "HM", {"CL = 5.65", "LCL = 0", "UCL = 62.292"}),
            ("MDHM", "dateTime", "md", "HM", {"CL = 2.546", "LCL = 0", "UCL = 32.591"}),
            ("DM", "dateOnly", "dm", "HM", {"CL = 6.462", "LCL = 0", "UCL = 70.03"}),
            ("DMY", "dateOnly", "dmy", "HM", {"CL = 6.462", "LCL = 0", "UCL = 70.03"}),
            ("MDY", "dateOnly", "mdy", "HM", {"CL = 6.462", "LCL = 0", "UCL = 70.03"}),
            ("YMD", "dateOnly", "ymd", "HM", {"CL = 6.462", "LCL = 0", "UCL = 70.03"}),
        ]
        for col, struct, dfmt, tfmt, exp_lbls in cases:
            res = jasp_run(
                rare_event_charts,
                csv_main,
                {
                    "variable": col,
                    "dataType": "dataTypeDates",
                    "dataTypeDatesStructure": struct,
                    "dataTypeDatesFormatDate": dfmt,
                    "dataTypeDatesFormatTime": tfmt,
                    "gChart": True,
                    "tChart": True,
                },
            )
            assert_valid_document(res.document)
            got_lbls = set(_extract_text_labels(res.plot("g_chart_plot").spec))
            assert exp_lbls.issubset(got_lbls), f"{col}: expected {exp_lbls} in {got_lbls}"

        # DM with stages (g-chart10 & t-chart10 golden CL/LCL/UCL)
        res_st = jasp_run(
            rare_event_charts,
            csv_main,
            {
                "variable": "DM",
                "stage": "stages",
                "dataType": "dataTypeDates",
                "dataTypeDatesStructure": "dateOnly",
                "dataTypeDatesFormatDate": "dm",
                "gChart": True,
                "tChart": True,
            },
        )
        assert_valid_document(res_st.document)
        assert {"CL = 4.515", "LCL = 0", "UCL = 51.44"}.issubset(set(_extract_text_labels(res_st.plot("g_chart_plot").spec)))
        t_lbls = {
            r["label"].split(" = ")[0]: float(r["y"])
            for ds in _extract_spec_datasets(res_st.plot("t_chart_plot").spec)
            for r in ds
            if isinstance(r, dict) and isinstance(r.get("label"), str) and " = " in r["label"]
        }
        assert math.isclose(t_lbls["CL"], 5.069, abs_tol=1e-2)
        assert math.isclose(t_lbls["LCL"], 0.023, abs_tol=5e-3)
        assert math.isclose(t_lbls["UCL"], 35.87, abs_tol=1e-2)

        # Interval type `time` (HM) equals decimal `hours` (test-rareEventCharts.R 16.1-16.5)
        csv_time = _CLASSIC_DATASETS / "rareEventCharts" / "rareEventChartsTime.csv"
        res_tm = jasp_run(
            rare_event_charts,
            csv_time,
            {
                "variable": "timeMixed",
                "dataType": "dataTypeInterval",
                "dataTypeIntervalType": "time",
                "dataTypeIntervalTimeFormat": "HM",
                "gChart": True,
                "tChart": True,
            },
        )
        res_hr = jasp_run(
            rare_event_charts,
            csv_time,
            {
                "variable": "hoursMixed",
                "dataType": "dataTypeInterval",
                "dataTypeIntervalType": "hours",
                "gChart": True,
                "tChart": True,
            },
        )
        assert _extract_text_labels(res_tm.plot("g_chart_plot").spec) == _extract_text_labels(
            res_hr.plot("g_chart_plot").spec
        )
        assert _extract_text_labels(res_tm.plot("t_chart_plot").spec) == _extract_text_labels(
            res_hr.plot("t_chart_plot").spec
        )

        # All rules on violatingAllRareEventRules.csv (test-rareEventCharts.R 15.2)
        res_rules = jasp_run(
            rare_event_charts,
            _CLASSIC_DATASETS / "controlChartRules" / "violatingAllRareEventRules.csv",
            {
                "variable": "Opportunities",
                "dataType": "dataTypeInterval",
                "dataTypeIntervalType": "opportunities",
                "gChart": True,
                "tChart": False,
                "testSet": "custom",
                "rule1": True,
                "rule2": True,
                "rule3": True,
                "rule4": True,
                "rule9": True,
            },
        )
        assert_valid_document(res_rules.document)
        rows = res_rules.table("g_chart_table").rows or []
        assert [r["test1"] for r in rows if r.get("test1")] == ["Point 32"]
        assert [r["test9"] for r in rows if r.get("test9")] == ["Point 4", "Point 5"]
        assert [r["test3"] for r in rows if r.get("test3")] == ["Point 10", "Point 11", "Point 12", "Point 13"]
        assert [r["test4"] for r in rows if r.get("test4")] == [f"Point {i}" for i in range(25, 32)]
        assert [r["test2"] for r in rows if r.get("test2")] == ["Point 9"] + [f"Point {i}" for i in range(18, 33)]


# ===========================================================================
# 6. multivariateControlCharts (Hotelling T² + output_column)
# ===========================================================================


class TestMultivariateControlCharts:
    def test_not_ready_and_singularity_guard(self) -> None:
        res0 = jasp_run(
            multivariate_control_charts,
            {"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 3.0, 4.0, 5.0]},
            {"variables": ["x"]},
        )
        assert_valid_document(res0.document)
        assert "Enter at least two variables" in res0.node("minimum_variables").content  # type: ignore[union-attr]

        # Collinear variables -> singular covariance error callout
        res_sing = jasp_run(
            multivariate_control_charts,
            {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]},
            {"variables": ["x", "y"]},
        )
        assert_valid_document(res_sing.document)
        assert "computationally singular" in res_sing.node("hotelling_error").content  # type: ignore[union-attr]

    def test_phase1_phase2_and_tsq_output_column_alignment(self) -> None:
        """Exact mirror of upstream `test-regression-multivariatecontrolcharts.R` (export alignment + Phase I/II)."""
        df = pl.DataFrame(
            {
                "x": [1.0, 4.0, 2.0, 7.0, 6.0, 9.0, 3.0, 11.0, 8.0, 13.0, 5.0, 12.0],
                "y": [2.0, 1.0, 6.0, 3.0, 8.0, 7.0, 12.0, 5.0, 10.0, 9.0, 4.0, 14.0],
                "phase": [
                    "train", "test", "train", "train", "test", "train",
                    "train", "test", "train", "train", "test", "train",
                ],
                "label": [f"row {i}" for i in range(1, 13)],
            }
        )
        # Inject missing x at rows 0 and 11, missing stage at row 6 (0-based), missing optional label at row 2
        x_vals: list[float | None] = df["x"].to_list()
        x_vals[0] = None
        x_vals[11] = None
        phase_vals: list[str | None] = df["phase"].to_list()
        phase_vals[6] = None
        label_vals: list[str | None] = df["label"].to_list()
        label_vals[2] = None
        df_na = pl.DataFrame({"x": x_vals, "y": df["y"].to_list(), "phase": phase_vals, "label": label_vals})

        res = jasp_run(
            multivariate_control_charts,
            df_na,
            {
                "variables": ["x", "y"],
                "stage": "phase",
                "trainingLevel": "train",
                "axisLabels": "label",
                "confidenceLevelAutomatic": False,
                "confidenceLevel": 0.99,
                "centerTable": True,
                "covarianceMatrixTable": True,
                "tSquaredValuesTable": True,
                "addTsqToData": True,
                "tsqColumn": "T2",
                "plotColorScheme": "colorblind",
            },
        )
        assert_valid_document(res.document)
        _assert_theme_free_vegalite(res.plot("tsq_chart").spec)

        # Verify output_column card & exact aligned values (length 12, nulls at 0, 6, 11, NOT at 2!)
        out_card = res.node("output_column/tsq_column")
        assert isinstance(out_card, ColumnOutputNode)
        assert out_card.columnName == "T2"
        assert out_card.measureType == "scale"

        col_frame = res.output_column_frame("tsq_column")
        assert col_frame.height == 12
        assert col_frame["__row_id"].to_list() == list(range(12))
        got_vals = col_frame["value"].to_list()

        # Independent Mahalanobis reference from training rows
        xy = np.column_stack(
            [
                np.array([np.nan if v is None else v for v in x_vals]),
                df["y"].to_numpy(),
            ]
        )
        keep = np.all(np.isfinite(xy), axis=1) & np.array([s is not None for s in phase_vals])
        is_train = keep & np.array([s == "train" for s in phase_vals])
        mu_tr = np.mean(xy[is_train], axis=0)
        cov_tr = np.cov(xy[is_train], rowvar=False, ddof=1)
        inv_cov = np.linalg.inv(cov_tr)

        for i in range(12):
            if not keep[i]:
                assert got_vals[i] is None, f"Row {i} should be None"
            else:
                d = xy[i] - mu_tr
                exp_t2 = float(d @ inv_cov @ d)
                assert got_vals[i] is not None
                assert math.isclose(got_vals[i], exp_t2, rel_tol=1e-11)
        # Row 2 had missing label ONLY -> must NOT be dropped!
        assert got_vals[2] is not None

        # Verify unchecked addTsqToData=False does NOT emit output_column
        res_off = jasp_run(
            multivariate_control_charts,
            df_na,
            {
                "variables": ["x", "y"],
                "addTsqToData": False,
                "tsqColumn": "T2",
            },
        )
        assert_valid_document(res_off.document)
        assert "tsq_column" not in res_off.output_column_tables

        # Verify direct tsqColumn without addTsqToData also emits output_column
        res_direct = jasp_run(
            multivariate_control_charts,
            df,
            {"variables": ["x", "y"], "tsqColumn": "T2_direct"},
        )
        assert_valid_document(res_direct.document)
        assert len(res_direct.output_column("tsq_column")) == 12

    def test_staged_with_no_complete_test_rows_falls_back_to_phase1(self) -> None:
        df = pl.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, None, None],
                "y": [3.0, 1.0, 5.0, 2.0, 6.0, 4.0, 2.0, 3.0],
                "phase": ["train"] * 6 + ["test"] * 2,
            }
        )
        res = jasp_run(
            multivariate_control_charts,
            df,
            {"variables": ["x", "y"], "stage": "phase", "trainingLevel": "train", "tSquaredValuesTable": True},
        )
        assert_valid_document(res.document)
        # Single-row summary table (Phase I only)
        assert len(res.table("summary_table").rows or []) == 1
        assert len(res.table("tsq_values_table").rows or []) == 6

    @pytest.mark.skipif(
        not (_CLASSIC_DATASETS / "multivariateControlCharts" / "montgomeryExample1.csv").exists(),
        reason="Classic ref CSV not present",
    )
    def test_upstream_montgomery_ex1_ex3_and_phased_golden(self) -> None:
        """Exact 12-digit golden verification against Classic `multivariateControlCharts` snapshots."""
        # Montgomery Example 1 (2 vars, 20 obs)
        res1 = jasp_run(
            multivariate_control_charts,
            _CLASSIC_DATASETS / "multivariateControlCharts" / "montgomeryExample1.csv",
            {
                "variables": ["Strength", "Diameter"],
                "confidenceLevelAutomatic": True,
                "centerTable": True,
                "covarianceMatrixTable": True,
                "tSquaredValuesTable": True,
            },
        )
        assert_valid_document(res1.document)
        s1 = (res1.table("summary_table").rows or [])[0]
        assert s1["numVariables"] == 2
        assert s1["numObservations"] == 20
        assert math.isclose(s1["confidenceLevel"], 0.9946072899999999, rel_tol=1e-12)
        assert s1["lcl"] == 0.0
        assert math.isclose(s1["ucl"], 8.28592787636626, rel_tol=1e-12)
        assert math.isclose(s1["detS"], 0.00010257973407202201, rel_tol=1e-10)

        c1 = res1.table("center_table").rows or []
        assert math.isclose(c1[0]["center"], 115.5875, rel_tol=1e-12)
        assert math.isclose(c1[1]["center"], 1.058, rel_tol=1e-12)

        cov1 = res1.table("covariance_table").rows or []
        assert math.isclose(cov1[0]["cov_0"], 0.14718815789473627, rel_tol=1e-10)
        assert math.isclose(cov1[0]["cov_1"], -0.0014684210526315564, rel_tol=1e-10)
        assert math.isclose(cov1[1]["cov_1"], 0.0007115789473684225, rel_tol=1e-10)

        t1 = res1.table("tsq_values_table").rows or []
        assert len(t1) == 20
        assert all(r["status"] == "In control" for r in t1)

        # Montgomery Example 3 (4 vars, 30 obs, has out-of-control points)
        res3 = jasp_run(
            multivariate_control_charts,
            _CLASSIC_DATASETS / "multivariateControlCharts" / "montgomeryExample3.csv",
            {
                "variables": ["x1", "x2", "x3", "x4"],
                "confidenceLevelAutomatic": True,
                "tSquaredValuesTable": True,
            },
        )
        assert_valid_document(res3.document)
        s3 = (res3.table("summary_table").rows or [])[0]
        assert math.isclose(s3["ucl"], 11.121368452380322, rel_tol=1e-12)
        assert math.isclose(s3["detS"], 156.12266234629823, rel_tol=1e-10)
        assert any(r["status"] == "Out of control" for r in (res3.table("tsq_values_table").rows or []))

        # Phased Example (15 training + 10 test)
        res_ph = jasp_run(
            multivariate_control_charts,
            _CLASSIC_DATASETS / "multivariateControlCharts" / "phasedExample.csv",
            {
                "variables": ["Strength", "Diameter"],
                "stage": "Phase",
                "trainingLevel": "Training",
                "confidenceLevelAutomatic": True,
                "centerTable": True,
                "covarianceMatrixTable": True,
                "tSquaredValuesTable": True,
            },
        )
        assert_valid_document(res_ph.document)
        sph = res_ph.table("summary_table").rows or []
        assert len(sph) == 2
        assert sph[0]["phase"] == "Training (Training)"
        assert sph[1]["phase"] == "Test"
        assert math.isclose(sph[0]["ucl"], 7.59483590446819, rel_tol=1e-12)
        assert math.isclose(sph[1]["ucl"], 18.41771719295133, rel_tol=1e-12)
        assert math.isclose(sph[0]["detS"], 0.00020135031568027393, rel_tol=1e-10)
        assert sph[1]["ucl"] > sph[0]["ucl"]
        assert "training phase" in res_ph.table("center_table").footnotes[0].text.lower()
        assert "training phase" in res_ph.table("covariance_table").footnotes[0].text.lower()


# ===========================================================================
# 7. Nelson Rules Boundary, CAS Step Caching & D11 `_end` Token Safety
# ===========================================================================


class TestNelsonRulesCasAndD11Safety:
    def test_nelson_rules_boundaries(self) -> None:
        # Rule 9 Benneyan test (threshold=3 resets after non-zero and after NaN)
        r9 = {"rule9": {"enabled": True, "k": 3}}
        assert nelson_laws(np.array([0.0, 0.0, 0.0]), 0, 3, -3, 3, r9)["violationList"]["test9"] == [3]
        assert nelson_laws(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), 0, 3, -3, 3, r9)["violationList"]["test9"] == [6]
        assert nelson_laws(np.array([0.0, 0.0, np.nan, 0.0, 0.0, 0.0]), 0, 3, -3, 3, r9)["violationList"]["test9"] == [6]

        # Rule 4 oscillation (k=6 -> 5 alternating diffs)
        r4 = {"rule4": {"enabled": True, "k": 6}}
        assert nelson_laws(np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0]), 1.5, 5, -2, 3, r4)["violationList"]["test4"] == [6]

        # Rule 5 (2 of 3 beyond 2 sigma same side)
        r5 = {"rule5": {"enabled": True, "k": 2}}
        assert nelson_laws(np.array([0.0, 2.5, 0.1, 2.6]), 0.0, 3.0, -3.0, 3.0, r5)["violationList"]["test5"] == [4]

    def test_cas_cache_hits_on_display_toggles_and_unrelated_column_edits(self, tmp_path: Path) -> None:
        cache = LocalDiskCas(tmp_path / "cas")
        df = pl.DataFrame(
            {
                "x1": [10.0, 10.5, 9.8, 10.2, 10.1, 10.4, 9.7, 10.3, 10.0, 10.6],
                "x2": [5.1, 4.9, 5.2, 5.0, 4.8, 5.3, 4.7, 5.1, 5.0, 5.2],
                "notes": ["a"] * 10,
            }
        )
        # First run populates CAS (1 miss)
        r1 = jasp_run(
            multivariate_control_charts,
            df,
            {"variables": ["x1", "x2"], "centerTable": False, "plotColorScheme": "standard"},
            cache=cache,
            cas_threshold_ms=0.0,
        )
        assert r1.stats.misses_persisted == 1
        assert r1.stats.hits == 0

        # Toggle display-only options & edit unrelated column -> 100% CAS hit!
        df2 = df.with_columns(pl.lit("edited").alias("notes"))
        r2 = jasp_run(
            multivariate_control_charts,
            df2,
            {
                "variables": ["x1", "x2"],
                "centerTable": True,
                "covarianceMatrixTable": True,
                "tSquaredValuesTable": True,
                "plotColorScheme": "colorblind",
                "addTsqToData": True,
                "tsqColumn": "HotellingT2",
            },
            cache=cache,
            cas_threshold_ms=0.0,
        )
        assert r2.stats.hits == 1
        assert r2.stats.misses_persisted == 0

        # Same CAS test for variablesChartsSubgroups toggling report mode
        df_sg = pl.DataFrame({"m1": [1.0, 2.0, 3.0, 4.0], "m2": [1.5, 2.3, 3.1, 4.4], "extra": [0] * 4})
        s1 = jasp_run(
            variables_charts_subgroups,
            df_sg,
            {"dataFormat": "wideFormat", "measurementsWideFormat": ["m1", "m2"], "report": False},
            cache=cache,
            cas_threshold_ms=0.0,
        )
        assert s1.stats.misses_persisted == 2  # xBar + s steps
        s2 = jasp_run(
            variables_charts_subgroups,
            df_sg.with_columns(pl.lit(99).alias("extra")),
            {"dataFormat": "wideFormat", "measurementsWideFormat": ["m1", "m2"], "report": True},
            cache=cache,
            cas_threshold_ms=0.0,
        )
        assert s2.stats.hits == 2
        assert s2.stats.misses_persisted == 0

    def test_d11_end_token_safety_across_all_6_analyses(self, tmp_path: Path) -> None:
        """Verify zero leaked D11 `_end` tokens in titles, cells, footnotes, plots, or node IDs (`check_ids=True`)."""
        # 1. variablesChartsSubgroups
        ds1, enc1 = make_encoded_dataset(
            pl.DataFrame(
                {
                    "Meas A": [10.0, 10.5, 9.8, 10.2, 10.1, 15.0],
                    "Meas B": [10.2, 10.1, 9.9, 10.4, 10.0, 15.2],
                    "Stage Col": ["S1", "S1", "S1", "S2", "S2", "S2"],
                    "Time Stamp": ["t1", "t2", "t3", "t4", "t5", "t6"],
                }
            ),
            tmp_path / "d11_1.arrow",
        )
        r1 = jasp_run(
            variables_charts_subgroups,
            ds1,
            {
                "dataFormat": "wideFormat",
                "measurementsWideFormat": [enc1["Meas A"], enc1["Meas B"]],
                "stagesWideFormat": enc1["Stage Col"],
                "axisLabels": enc1["Time Stamp"],
                "chartType": "xBarAndR",
                "warningLimits": True,
            },
        )
        assert_valid_document(r1.document)
        assert_no_leaked_tokens(r1.document, check_ids=True)

        # 2. variablesChartsIndividuals
        ds2, enc2 = make_encoded_dataset(
            pl.DataFrame(
                {
                    "Yield (%)": [10.0, 11.0, 10.5, 10.8, 10.2, 22.0, 10.4, 10.9],
                    "Batch Stage": ["P1"] * 4 + ["P2"] * 4,
                    "Run Time": [f"R{i}" for i in range(1, 9)],
                }
            ),
            tmp_path / "d11_2.arrow",
        )
        r2 = jasp_run(
            variables_charts_individuals,
            ds2,
            {
                "measurement": enc2["Yield (%)"],
                "stage": enc2["Batch Stage"],
                "axisLabels": enc2["Run Time"],
                "xmrChart": True,
                "autocorrelationPlot": True,
            },
        )
        assert_valid_document(r2.document)
        assert_no_leaked_tokens(r2.document, check_ids=True)

        # 3. attributesCharts
        ds3, enc3 = make_encoded_dataset(
            pl.DataFrame(
                {
                    "Defect Count": [2, 3, 1, 20, 2, 3],
                    "Lot Size": [50, 60, 55, 50, 58, 52],
                    "Lot ID": ["L1", "L2", "L3", "L4", "L5", "L6"],
                }
            ),
            tmp_path / "d11_3.arrow",
        )
        r3 = jasp_run(
            attributes_charts,
            ds3,
            {
                "defectiveOrDefect": enc3["Defect Count"],
                "total": enc3["Lot Size"],
                "timeStamp": enc3["Lot ID"],
                "attributesChart": "defectives",
                "attributesChartDefectivesChartType": "laneyPPrimeChart",
            },
        )
        assert_valid_document(r3.document)
        assert_no_leaked_tokens(r3.document, check_ids=True)

        # 4. timeWeightedCharts
        ds4, enc4 = make_encoded_dataset(
            pl.DataFrame(
                {
                    "Flow Rate": [10.0, 10.1, 9.9, 10.2, 10.0, 15.0, 15.2, 14.9],
                    "Shift Label": ["S1"] * 4 + ["S2"] * 4,
                    "Sample Day": [f"D{i}" for i in range(1, 9)],
                }
            ),
            tmp_path / "d11_4.arrow",
        )
        r4 = jasp_run(
            time_weighted_charts,
            ds4,
            {
                "dataFormat": "longFormat",
                "measurementLongFormat": enc4["Flow Rate"],
                "stagesLongFormat": enc4["Shift Label"],
                "subgroup": enc4["Sample Day"],
                "subgroupSizeType": "individual",
                "cumulativeSumChart": True,
                "cumulativeSumChartTarget": 10.0,
                "exponentiallyWeightedMovingAverageChart": True,
            },
        )
        assert_valid_document(r4.document)
        assert_no_leaked_tokens(r4.document, check_ids=True)

        # 5. rareEventCharts
        ds5, enc5 = make_encoded_dataset(
            pl.DataFrame(
                {
                    "Event Date": ["2024-01-01", "2024-01-05", "2024-01-12", "2024-01-13", "2024-02-01", "2024-02-03"],
                    "Phase Col": ["Before"] * 3 + ["After"] * 3,
                }
            ),
            tmp_path / "d11_5.arrow",
        )
        r5 = jasp_run(
            rare_event_charts,
            ds5,
            {
                "variable": enc5["Event Date"],
                "stage": enc5["Phase Col"],
                "dataType": "dataTypeDates",
                "dataTypeDatesStructure": "dateOnly",
                "dataTypeDatesFormatDate": "ymd",
                "gChart": True,
                "tChart": True,
            },
        )
        assert_valid_document(r5.document)
        assert_no_leaked_tokens(r5.document, check_ids=True)

        # 6. multivariateControlCharts (including output_column & covariance matrix!)
        ds6, enc6 = make_encoded_dataset(
            pl.DataFrame(
                {
                    "Tensile Strength": [115.2, 115.9, 115.0, 116.2, 115.9, 115.5, 114.9, 115.3, 116.1, 115.8],
                    "Outer Diameter": [1.04, 1.06, 1.09, 1.05, 1.07, 1.06, 1.05, 1.10, 1.09, 1.05],
                    "Stage Phase": ["Train"] * 6 + ["Test"] * 4,
                    "Obs Label": [f"O{i}" for i in range(1, 11)],
                }
            ),
            tmp_path / "d11_6.arrow",
        )
        r6 = jasp_run(
            multivariate_control_charts,
            ds6,
            {
                "variables": [enc6["Tensile Strength"], enc6["Outer Diameter"]],
                "stage": enc6["Stage Phase"],
                "trainingLevel": "Train",
                "axisLabels": enc6["Obs Label"],
                "centerTable": True,
                "covarianceMatrixTable": True,
                "tSquaredValuesTable": True,
                "addTsqToData": True,
                "tsqColumn": "T2_Score",
            },
        )
        assert_valid_document(r6.document)
        assert_no_leaked_tokens(r6.document, check_ids=True)
        assert len(r6.output_column("tsq_column")) == 10
        assert [r["variable"] for r in (r6.table("center_table").rows or [])] == [
            "Tensile Strength",
            "Outer Diameter",
        ]
        assert [c.label for c in r6.table("covariance_table").columns] == [
            "",
            "Tensile Strength",
            "Outer Diameter",
        ]
