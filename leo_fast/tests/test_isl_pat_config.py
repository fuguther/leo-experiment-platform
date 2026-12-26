"""Configuration and suite validation for undirected ISL PAT dynamics."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

from leo_fast import scenarios
from leo_fast.config import ConfigError, bind_config, validate_config


WORKSPACE = Path(__file__).resolve().parents[2]
V3_CONFIG = WORKSPACE / "configs" / "benchmark_v3_two_axis.json"
DYNAMICS_CONFIG = WORKSPACE / "configs" / "benchmark_tle_dynamics.json"
V3_SHA256 = "993d557c59ef7c27dc6054aa5ef52590289be96d841f7dfa364771bed615647f"


def test_isl_pat_acquisition_s_defaults_and_validation() -> None:
    normalized = validate_config({})
    assert normalized["orbit"]["isl_pat_acquisition_s"] == 0.0
    assert (
        validate_config({"orbit": {"isl_pat_acquisition_s": 1.5}})["orbit"][
            "isl_pat_acquisition_s"
        ]
        == 1.5
    )
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ConfigError, match="isl_pat_acquisition_s"):
            validate_config({"orbit": {"isl_pat_acquisition_s": bad}})
    with pytest.raises(ConfigError):
        validate_config({"orbit": {"isl_pat_acquisition_s": True}})


def test_native_binding_exposes_isl_pat_acquisition_s() -> None:
    module = sys.modules.get("_leo_core")
    if module is None:
        try:
            import _leo_core as module  # type: ignore[no-redef]
        except ModuleNotFoundError:
            pytest.skip("native _leo_core extension is unavailable for this interpreter")
    orbit = module.OrbitConfig()
    assert hasattr(orbit, "isl_pat_acquisition_s")
    assert orbit.isl_pat_acquisition_s == 0.0
    orbit.isl_pat_acquisition_s = 1.5
    assert orbit.isl_pat_acquisition_s == 1.5
    bound = bind_config({"orbit": {"isl_pat_acquisition_s": 1.5}})
    assert bound.sim_config.orbit.isl_pat_acquisition_s == 1.5


def test_dynamics_extension_suite_schema_and_cases() -> None:
    raw = json.loads(DYNAMICS_CONFIG.read_text(encoding="utf-8"))
    v3 = json.loads(V3_CONFIG.read_text(encoding="utf-8"))
    assert set(raw) == set(v3)
    assert set(raw["cases"]) == {
        "D1_polar588_pat_reacq",
        "D2_polar588_pat_flicker",
        "D3_starlink1584_hotspot_shift",
    }
    assert raw["tle_1584_sha256"] == v3["tle_1584_sha256"]

    required_fields = set(next(iter(v3["cases"].values())))
    for cid, case in raw["cases"].items():
        assert set(case) == required_fields, cid
        scenarios.validate_scenario_overrides(case["scenario"], case["overrides"])
        normalized = validate_config(case["config_overrides"])
        assert normalized["links"]["isl"]["buffer_bits"] == case["config_overrides"][
            "links"
        ]["isl"]["buffer_bits"]
        assert normalized["learning"]["unbounded_queue_norm_bits"] == case[
            "config_overrides"
        ]["learning"]["unbounded_queue_norm_bits"]
        assert math.isfinite(normalized["orbit"]["isl_pat_acquisition_s"])

    d1 = raw["cases"]["D1_polar588_pat_reacq"]
    assert d1["scenario"] == "S1_gravity_corridor"
    assert d1["scale"] == "tier1p5_588"
    assert d1["arm"] == "default"
    assert d1["overrides"]["duration_s"] == 30.0
    assert d1["overrides"]["warmup_s"] == 3.0
    assert d1["overrides"]["load_mbps"] == 2200.0
    assert d1["overrides"]["isl_mbps"] == 200.0
    assert d1["overrides"]["access_mbps"] == 1000.0
    assert d1["config_overrides"]["orbit"]["polar_lat_threshold_deg"] == 68.0
    assert d1["config_overrides"]["orbit"]["isl_pat_acquisition_s"] == 1.5
    assert d1["config_overrides"]["links"]["isl"]["buffer_bits"] == 2200000
    assert d1["config_overrides"]["learning"]["unbounded_queue_norm_bits"] == 440000
    assert d1["config_overrides"]["control"] == {"interval_s": 0.05, "ttl_s": 2.0}

    d2 = raw["cases"]["D2_polar588_pat_flicker"]
    assert d2["scenario"] == "S6_outage_resilience"
    assert d2["scale"] == "tier1p5_588"
    assert d2["arm"] == "isl_flicker"
    assert d2["overrides"]["outage_profile"] == "isl_flicker"
    assert d2["overrides"]["duration_s"] == 30.0
    assert d2["overrides"]["warmup_s"] == 3.0
    assert d2["overrides"]["load_mbps"] == 2000.0
    assert d2["config_overrides"]["orbit"]["polar_lat_threshold_deg"] == 68.0
    assert d2["config_overrides"]["orbit"]["isl_pat_acquisition_s"] == 1.0
    assert d2["config_overrides"]["links"]["isl"]["buffer_bits"] == 2200000
    assert d2["config_overrides"]["learning"]["unbounded_queue_norm_bits"] == 440000
    assert d2["config_overrides"]["control"] == {"interval_s": 0.05, "ttl_s": 2.0}

    d3 = raw["cases"]["D3_starlink1584_hotspot_shift"]
    assert d3["scenario"] == "S9_hotspot_shift_overflow"
    assert d3["scale"] == "tier3_tle"
    assert d3["arm"] == "default"
    assert d3["overrides"]["tle_path"] == "${LEO_TLE_1584_PATH}"
    assert d3["overrides"]["duration_s"] == 50.0
    assert d3["overrides"]["warmup_s"] == 5.0
    assert d3["overrides"]["load_mbps"] == 500.0
    assert d3["config_overrides"]["orbit"]["isl_pat_acquisition_s"] == 0.0
    assert d3["config_overrides"]["links"]["isl"]["buffer_bits"] == 1050000
    assert d3["config_overrides"]["learning"]["unbounded_queue_norm_bits"] == 210000
    assert d3["config_overrides"]["control"] == {"interval_s": 0.05, "ttl_s": 2.0}


def test_frozen_v3_benchmark_is_untouched() -> None:
    assert hashlib.sha256(V3_CONFIG.read_bytes()).hexdigest() == V3_SHA256
    raw = json.loads(V3_CONFIG.read_text(encoding="utf-8"))
    assert len(raw["cases"]) == 18
