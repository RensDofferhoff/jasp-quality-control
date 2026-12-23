"""NEO JASP Quality Control module (`jaspQualityControlNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from .capability import process_capability_studies
from .control_charts import (
    attributes_charts,
    multivariate_control_charts,
    rare_event_charts,
    time_weighted_charts,
    variables_charts_individuals,
    variables_charts_subgroups,
)
from .doe import (
    doe_analysis,
    doe_factorial,
    doe_response_surface_methodology,
)
from .msa import (
    msa_attribute,
    msa_gauge_linearity,
    msa_gauge_rr,
    msa_gauge_rr_nonrep,
    msa_test_retest,
    msa_type1_gauge,
    probability_of_detection,
)

_UI_DIR = Path(str(files("jasp_quality_control") / "jaspQualityControlNeo"))

MODULE = jasp.JaspModule(
    name="jaspQualityControlNeo",
    version="0.1.0",
    analyses={
        # Measurement Systems Analysis (7)
        "msaType1Gauge": msa_type1_gauge,
        "msaGaugeRR": msa_gauge_rr,
        "msaGaugeRRnonrep": msa_gauge_rr_nonrep,
        "msaGaugeLinearity": msa_gauge_linearity,
        "msaAttribute": msa_attribute,
        "msaTestRetest": msa_test_retest,
        "probabilityOfDetection": probability_of_detection,
        # Control Charts (6)
        "variablesChartsSubgroups": variables_charts_subgroups,
        "variablesChartsIndividuals": variables_charts_individuals,
        "attributesCharts": attributes_charts,
        "timeWeightedCharts": time_weighted_charts,
        "rareEventCharts": rare_event_charts,
        "multivariateControlCharts": multivariate_control_charts,
        # Capability Analysis (1)
        "processCapabilityStudies": process_capability_studies,
        # Design of Experiments (3)
        "doeFactorial": doe_factorial,
        "doeResponseSurfaceMethodology": doe_response_surface_methodology,
        "doeAnalysis": doe_analysis,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = ["MODULE"]
