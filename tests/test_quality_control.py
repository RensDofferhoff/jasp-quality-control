"""Layer 0 & module-wide contract tests for `jaspQualityControlNeo`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import jasp
import jasp.testing as jt
import jasp_quality_control as qc
from jasp_quality_control import _common as common

EXPECTED_ANALYSES = {
    "msaType1Gauge",
    "msaGaugeRR",
    "msaGaugeRRnonrep",
    "msaGaugeLinearity",
    "msaAttribute",
    "msaTestRetest",
    "probabilityOfDetection",
    "variablesChartsSubgroups",
    "variablesChartsIndividuals",
    "attributesCharts",
    "timeWeightedCharts",
    "rareEventCharts",
    "multivariateControlCharts",
    "processCapabilityStudies",
    "doeFactorial",
    "doeResponseSurfaceMethodology",
    "doeAnalysis",
}


def test_layer0_module_validation_and_discovery() -> None:
    assert set(qc.MODULE.analyses.keys()) == EXPECTED_ANALYSES
    warnings = jt.assert_valid_module(qc.MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected jasp-check warnings: {warnings}"
    discovered = jasp.discover_modules()
    assert "jaspQualityControlNeo" in discovered


def test_no_file_selector_in_shipped_qml() -> None:
    ui_dir = qc.MODULE.ui_dir
    assert ui_dir is not None and Path(ui_dir).is_dir()
    qml_files = list(Path(ui_dir).rglob("*.qml"))
    assert len(qml_files) >= 18
    for qml in qml_files:
        text = qml.read_text(encoding="utf-8")
        assert "FileSelector" not in text, f"Forbidden FileSelector found in {qml}"


def test_common_unbiasing_constants_and_table_helper() -> None:
    # Harter (1960) & Wheeler/Chambers (1992) exact verification
    assert round(common.d2_const(5), 3) == 2.326
    assert round(common.d3_const(5), 4) == 0.8641
    d2_100, d3_100 = common.normal_range_constants(100)
    assert round(d2_100, 4) == 5.0152
    assert round(d3_100, 4) == 0.6052
    d2_500, _ = common.normal_range_constants(500)
    assert round(d2_500, 4) == 6.0734
    d2_1000, _ = common.normal_range_constants(1000)
    assert round(d2_1000, 4) == 6.4829

    # Verify fixed build_control_chart_table emits valid TableColumn & Footnote
    mat = np.array([[10.0, 10.1, 9.9], [10.0, 10.2, 9.8], [50.0, 50.1, 49.9], [10.0, 9.9, 10.1]])
    calc = common.control_chart_calculations(mat, "xBar", rule_list={"rule1": {"enabled": True}})
    tbl = common.build_control_chart_table(calc, "xBar")
    assert all(isinstance(col, jasp.TableColumn) for col in tbl["columns"])
    assert all(isinstance(fn, jasp.Footnote) for fn in tbl["footnotes"])
    assert len(tbl["rows"]) >= 1
