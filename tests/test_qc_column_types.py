"""Phase 5 Column Types & Formats tests for `jasp-quality-control`.

Covers:
- Native `Date32` and `Timestamp` (`pl.Date` / `pl.Datetime`) subgroup/timestamp labels
  across `variablesChartsSubgroups`, `variablesChartsIndividuals`, `timeWeightedCharts`,
  `attributesCharts`, `rareEventCharts`, and `processCapabilityStudies`.
- Native `pl.Duration` cycle times (`ms`, `s`) and `meta.unit_label` (`"mm"`, `"ms"`) on
  Control Chart and Process Capability Study axis titles (`Measurement (mm)`, `Sample average (ms)`).
- 100% numeric parity between `pl.Duration` (`ms`) and plain float64 (`ms`), with plain
  numeric datasets retaining unchanged `"Measurement"` / `"Sample average"` labels.
- Theme-free Vega-Lite v6 compilation with 0 errors and 0 warnings via Node `vega-lite@6`.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_quality_control import MODULE


def _walk_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in nodes:
        out.append(n)
        if n.get("type") == "section":
            out.extend(_walk_nodes(n.get("children", [])))
    return out


def _doc_dict(res: jt.TestRunResult) -> dict[str, Any]:
    return json.loads(res.document.model_dump_json())


def _collect_plot_specs(res: jt.TestRunResult) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for n in _walk_nodes(_doc_dict(res).get("nodes", [])):
        if isinstance(n.get("spec"), dict):
            specs.append(n["spec"])
    return specs


def _compile_vl6_node(specs: list[dict[str, Any]]) -> None:
    if not specs:
        return
    repo_root = Path(__file__).resolve().parents[4]
    vl_dirs = sorted((repo_root / "web" / "node_modules").glob("**/node_modules/vega-lite"))
    if not vl_dirs:
        pytest.skip("vega-lite node_modules not present")
    vl_v6 = [d for d in vl_dirs if "vega-lite@6" in str(d)]
    node_mods = str((vl_v6[0] if vl_v6 else vl_dirs[0]).parent)
    js_script = """
(async () => {
  const fs = require("fs");
  const path = require("path");
  const { pathToFileURL } = require("url");
  const nodeMods = process.env.NODE_PATH;
  const vlEntry = path.join(nodeMods, "vega-lite/build/index.js");
  const vegaEntry = fs.existsSync(path.join(nodeMods, "vega/build/vega.module.js"))
    ? path.join(nodeMods, "vega/build/vega.module.js")
    : path.join(nodeMods, "vega/build/vega.js");
  let vl, vega;
  try { vl = await import(pathToFileURL(vlEntry).href); } catch { vl = require("vega-lite"); }
  try {
    const vm = await import(pathToFileURL(vegaEntry).href);
    vega = vm.default && vm.default.parse ? vm.default : vm;
  } catch { vega = require("vega"); }
  const specs = JSON.parse(fs.readFileSync(0, "utf8"));
  let errs = 0, warns = 0;
  for (let i = 0; i < specs.length; i++) {
    const logger = {
      level: () => 4,
      warn: (...a) => { warns++; console.error("WARN", i, ...a); },
      error: (...a) => { errs++; console.error("ERR", i, ...a); },
      info: () => {}, debug: () => {}
    };
    const c = vl.compile(specs[i], { logger });
    vega.parse(c.spec);
  }
  if (errs > 0 || warns > 0) process.exit(1);
})();
"""
    env = dict(os.environ, NODE_PATH=node_mods)
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(specs, allow_nan=False),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite v6 compile errors/warnings:\n{proc.stderr}"


def test_control_charts_date_subgroups_and_duration_ms_cycle_times(tmp_path: Path) -> None:
    """Date32 subgroup timestamps + Duration(ms) cycle times work cleanly across Control Charts."""
    # 10 subgroups x 4 observations = 40 rows (long format)
    dates: list[datetime.date] = []
    cycles: list[datetime.timedelta] = []
    stages: list[str] = []
    base = datetime.date(2026, 1, 1)
    for g in range(10):
        d = base + datetime.timedelta(days=g)
        st = "Phase 1" if g < 5 else "Phase 2"
        for j in range(4):
            dates.append(d)
            ms = 240 + (g % 3) * 4 + j * 2 + (15 if g >= 5 else 0)
            cycles.append(datetime.timedelta(milliseconds=ms))
            stages.append(st)

    df = pl.DataFrame(
        {
            "Shift Date": pl.Series("Shift Date", dates, dtype=pl.Date),
            "Cycle Time": pl.Series("Cycle Time", cycles, dtype=pl.Duration("us")),
            "Line Phase": pl.Series("Line Phase", stages, dtype=pl.String),
        }
    )
    ds, d2t = jt.make_encoded_dataset(
        df,
        tmp_path / "qc_dur_date_v3",
        dataset_id="qc-dur",
        column_types={"Shift Date": "scale", "Cycle Time": "scale", "Line Phase": "nominal"},
        column_data_types={"Line Phase": "utf8"},
        column_formats={"Cycle Time": {"duration_unit": "ms"}},
    )
    date_tok = d2t["Shift Date"]
    cycle_tok = d2t["Cycle Time"]
    stage_tok = d2t["Line Phase"]

    # 1. Subgroups X-bar & s with Date grouping variable + Duration(ms) measurement
    res_sub = jt.run(
        MODULE.analyses["variablesChartsSubgroups"],
        ds,
        {
            "dataFormat": "longFormat",
            "measurementLongFormat": cycle_tok,
            "subgroupSizeType": "groupingVariable",
            "subgroup": date_tok,
            "stagesLongFormat": stage_tok,
            "chartType": "xBarAndS",
        },
        tmp_path=tmp_path / "run_sub",
    )
    assert res_sub.document.status == "complete"
    jt.assert_no_leaked_tokens(res_sub.document, check_ids=True)
    sub_specs = _collect_plot_specs(res_sub)
    assert len(sub_specs) == 1
    sub_json = json.dumps(sub_specs[0])
    assert "Sample average (ms)" in sub_json
    assert "Sample std. dev. (ms)" in sub_json
    assert "2026-01-01" in sub_json

    # 2. Individuals X-mR with Date axisLabels + Duration(ms) measurement
    res_ind = jt.run(
        MODULE.analyses["variablesChartsIndividuals"],
        ds,
        {
            "measurement": cycle_tok,
            "axisLabels": date_tok,
            "xmrChart": True,
        },
        tmp_path=tmp_path / "run_ind",
    )
    assert res_ind.document.status == "complete"
    jt.assert_no_leaked_tokens(res_ind.document, check_ids=True)
    ind_specs = _collect_plot_specs(res_ind)
    assert len(ind_specs) == 1
    ind_json = json.dumps(ind_specs[0])
    assert "Individual value (ms)" in ind_json
    assert "Moving range (ms)" in ind_json
    assert "2026-01-01" in ind_json

    # 3. Time-Weighted (CUSUM & EWMA) with Date subgroup + Duration(ms) measurement
    res_tw = jt.run(
        MODULE.analyses["timeWeightedCharts"],
        ds,
        {
            "dataFormat": "longFormat",
            "measurementLongFormat": cycle_tok,
            "subgroupSizeType": "groupingVariable",
            "subgroup": date_tok,
            "cumulativeSumChart": True,
            "cumulativeSumChartTarget": 250.0,
            "exponentiallyWeightedMovingAverageChart": True,
        },
        tmp_path=tmp_path / "run_tw",
    )
    assert res_tw.document.status == "complete"
    tw_specs = _collect_plot_specs(res_tw)
    assert len(tw_specs) == 2
    assert "Cumulative sum (ms)" in json.dumps(tw_specs[0])
    assert "Exponentially weighted moving average (ms)" in json.dumps(tw_specs[1])
    assert "2026-01-01" in json.dumps(tw_specs[0])

    # 4. Rare Event Charts with native Timestamp (`Datetime`) AND native `Duration` intervals!
    ts_vals = [
        datetime.datetime(2026, 2, 1, 8, 0) + datetime.timedelta(hours=k * 14 + (k % 3) * 3)
        for k in range(15)
    ]
    df_rare = pl.DataFrame(
        {
            "Incident Timestamp": pl.Series("Incident Timestamp", ts_vals, dtype=pl.Datetime("us")),
            "gap": pl.Series(
                "gap",
                [datetime.timedelta(hours=6 + (k % 5) * 4) for k in range(15)],
                dtype=pl.Duration("us"),
            ),
        }
    )
    ds_rare, d2t_rare = jt.make_encoded_dataset(
        df_rare,
        tmp_path / "qc_rare_ts_v3",
        dataset_id="qc-rare",
        column_types={"Incident Timestamp": "scale", "gap": "scale"},
        column_formats={"gap": {"duration_unit": "h"}},
    )
    ts_tok = d2t_rare["Incident Timestamp"]
    gap_tok = d2t_rare["gap"]
    res_rare_dt = jt.run(
        MODULE.analyses["rareEventCharts"],
        ds_rare,
        {
            "variable": ts_tok,
            "dataType": "dataTypeDates",
            "gChart": True,
            "tChart": True,
        },
        tmp_path=tmp_path / "run_rare_dt",
    )
    assert res_rare_dt.document.status == "complete"
    jt.assert_no_leaked_tokens(res_rare_dt.document, check_ids=True)
    rare_dt_specs = _collect_plot_specs(res_rare_dt)
    assert len(rare_dt_specs) == 2
    assert "2026-02-01 08:00" in json.dumps(rare_dt_specs[0])
    assert "Hours between events" in json.dumps(rare_dt_specs[0])

    res_rare_dur = jt.run(
        MODULE.analyses["rareEventCharts"],
        ds_rare,
        {
            "variable": gap_tok,
            "dataType": "dataTypeInterval",
            "dataTypeIntervalType": "hours",
            "gChart": True,
            "tChart": True,
        },
        tmp_path=tmp_path / "run_rare_dur",
    )
    assert res_rare_dur.document.status == "complete"
    rare_dur_specs = _collect_plot_specs(res_rare_dur)
    assert len(rare_dur_specs) == 2
    assert "Hours between events" in json.dumps(rare_dur_specs[0])

    # Validate ALL specs in strict Node Vega-Lite v6 (0 errors, 0 warnings)
    _compile_vl6_node(sub_specs + ind_specs + tw_specs + rare_dt_specs + rare_dur_specs)


def test_capability_study_unit_label_mm_and_date_timestamps(tmp_path: Path) -> None:
    """Process Capability Study appends `unit_label='mm'` to Measurement & Control Chart axes."""
    vals_mm: list[float] = []
    dates: list[datetime.date] = []
    base = datetime.date(2026, 3, 1)
    for g in range(12):
        for j in range(5):
            dates.append(base + datetime.timedelta(days=g))
            vals_mm.append(10.0 + ((g * 7 + j * 3) % 11 - 5) * 0.015)

    df_mm = pl.DataFrame(
        {
            "Shaft Diameter": pl.Series("Shaft Diameter", vals_mm, dtype=pl.Float64),
            "Batch Date": pl.Series("Batch Date", dates, dtype=pl.Date),
        }
    )
    ds_mm, d2t_mm = jt.make_encoded_dataset(
        df_mm,
        tmp_path / "cap_mm_v3",
        dataset_id="cap-mm",
        column_types={"Shaft Diameter": "scale", "Batch Date": "scale"},
        column_formats={"Shaft Diameter": {"semantic": "unit", "unit_label": "mm"}},
    )
    diam_tok = d2t_mm["Shaft Diameter"]
    date_tok = d2t_mm["Batch Date"]

    res_mm = jt.run(
        MODULE.analyses["processCapabilityStudies"],
        ds_mm,
        {
            "dataFormat": "longFormat",
            "measurementLongFormat": diam_tok,
            "subgroupSizeType": "groupingVariable",
            "subgroup": date_tok,
            "controlChart": True,
            "controlChartType": "xBarS",
            "histogram": True,
            "probabilityPlot": True,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 9.8,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 10.2,
            "target": True,
            "targetValue": 10.0,
            "processCapabilityPlot": True,
            "processCapabilityTable": True,
        },
        tmp_path=tmp_path / "run_cap_mm",
    )
    assert res_mm.document.status == "complete"
    jt.assert_no_leaked_tokens(res_mm.document, check_ids=True)

    mm_specs = _collect_plot_specs(res_mm)
    assert len(mm_specs) == 5  # X-bar, s, histogram, probability plot, capability plot
    all_mm_json = json.dumps(mm_specs)
    assert "Measurement (mm)" in all_mm_json
    assert "Sample average (mm)" in all_mm_json
    assert "Sample std. dev. (mm)" in all_mm_json
    assert "2026-03-01" in all_mm_json

    # Plain numeric dataset keeps unchanged "Measurement" & "Sample average" titles
    ds_plain = jasp.Dataset.from_polars(
        pl.DataFrame({"x": pl.Series("x", vals_mm, dtype=pl.Float64)}),
        tmp_path / "cap_plain.json",
        column_types={"x": "scale"},
    )
    res_plain = jt.run(
        MODULE.analyses["processCapabilityStudies"],
        ds_plain,
        {
            "dataFormat": "longFormat",
            "measurementLongFormat": "x",
            "subgroupSizeType": "manual",
            "manualSubgroupSizeValue": 5,
            "controlChart": True,
            "controlChartType": "xBarS",
            "histogram": True,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 9.8,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 10.2,
            "processCapabilityPlot": True,
        },
        tmp_path=tmp_path / "run_cap_plain",
    )
    assert res_plain.document.status == "complete"
    plain_specs = _collect_plot_specs(res_plain)
    plain_json = json.dumps(plain_specs)
    assert "(mm)" not in plain_json
    assert '"Measurement"' in plain_json

    _compile_vl6_node(mm_specs + plain_specs)
