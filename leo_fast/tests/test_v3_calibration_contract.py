"""CPU-only regression contracts for the calibrated benchmark_v3 suite."""
from __future__ import annotations

from copy import deepcopy

import pytest

from leo_fast import benchmark_v3, design, experiment_runner as runner
from leo_fast.benchmark_v3 import _validate, _validated_raw


S6_CASES = (
    "B1c_starlink1584_fault",
    "B2a_regional_damage",
    "B2b_isl_flicker",
    "B2d_flicker_plus_aoi_300ms",
    "B2e_rainfade_onset_recovery",
    "OOD2_unseen_pairs_fault_rain",
)

AXIS_B_WALKER_CASES = (
    "A2_load_1p0x",
    "B2a_regional_damage",
    "B2b_isl_flicker",
    "B2c_pure_aoi_lag_300ms",
    "B2d_flicker_plus_aoi_300ms",
    "B2e_rainfade_onset_recovery",
)

PREFLIGHT_CASES = (
    "OOD1_shell588_highload",
    "A6_mega1584_longhaul_1p4x",
    "B2a_regional_damage",
    "B2b_isl_flicker",
    "B2e_rainfade_onset_recovery",
    "OOD2_unseen_pairs_fault_rain",
    "OOD3_highlat_unseen",
)


def _plan_for(cid: str) -> dict:
    case = benchmark_v3.cases()[cid]
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": f"v3-calibration-contract-{cid}",
        "source_commit": "a" * 40,
        "jobs": [
            {
                "kind": "analytic",
                "cohort": "v3_shortest_hop",
                "scenario": case["scenario"],
                "scale": case["scale"],
                "seed": 7,
                "arm": case["arm"],
                "overrides": deepcopy(case["overrides"]),
                "config_overrides": deepcopy(case["config_overrides"]),
                "device": "cpu",
            }
        ],
        "train_seeds": [],
        "validation_seeds": [],
        "eval_seeds": [],
        "metadata": {"purpose": "diagnostic"},
    }


def test_s6_cases_declare_explicit_demand_model_and_validator_enforces_it():
    cases = benchmark_v3.cases()
    for cid in S6_CASES:
        overrides = cases[cid]["overrides"]
        assert overrides["gravity_alpha"] == 0.5, cid
        assert overrides["utc_start_hour"] == 14.0, cid

    for cid in ("B1c_starlink1584_fault", "B2e_rainfade_onset_recovery"):
        for field, bad_value in (
            ("gravity_alpha", 1.0),
            ("gravity_alpha", 0.4),
            ("utc_start_hour", 0.0),
            ("utc_start_hour", 12.0),
        ):
            raw = deepcopy(_validated_raw())
            raw["cases"][cid]["overrides"][field] = bad_value
            with pytest.raises(ValueError, match=field):
                _validate(raw)

        for field in ("gravity_alpha", "utc_start_hour"):
            raw = deepcopy(_validated_raw())
            raw["cases"][cid]["overrides"].pop(field)
            with pytest.raises(ValueError, match=field):
                _validate(raw)


def test_b1_fault_is_pure_single_factor_comparison():
    cases = benchmark_v3.cases()
    overrides = [cases[cid]["overrides"] for cid in (
        "B1a_starlink1584_t00",
        "B1b_starlink1584_t15",
        "B1c_starlink1584_fault",
    )]
    for key in (
        "load_mbps",
        "gravity_alpha",
        "utc_start_hour",
        "corridor_pairs",
        "duration_s",
        "warmup_s",
    ):
        values = [item[key] for item in overrides]
        assert values[0] == values[1] == values[2], key


def test_axis_b_walker_cases_share_calibrated_baseline():
    cases = benchmark_v3.cases()
    overrides = [cases[cid]["overrides"] for cid in AXIS_B_WALKER_CASES]
    for key in ("load_mbps", "gravity_alpha", "utc_start_hour", "corridor_pairs"):
        values = [item[key] for item in overrides]
        assert values[0] == values[1], key
        assert all(value == values[0] for value in values), key
    assert all(item["load_mbps"] == 1500.0 for item in overrides)
    assert all(item["gravity_alpha"] == 0.5 for item in overrides)
    assert all(item["utc_start_hour"] == 14.0 for item in overrides)


def test_s1_and_s6_cases_fit_packet_budget_and_validator_rejects_overflow():
    cases = benchmark_v3.cases()
    for cid, case in cases.items():
        if case["scenario"] not in ("S1_gravity_corridor", "S6_outage_resilience"):
            continue
        overrides = case["overrides"]
        capacity = float(case["config_overrides"]["packet_pool_capacity"])
        estimated = (
            float(overrides["load_mbps"])
            * 1_000_000.0
            / 12_000.0
            * float(overrides["duration_s"])
        )
        assert estimated <= 5_000_000.0, cid
        assert estimated <= capacity, cid

    raw = deepcopy(_validated_raw())
    raw["cases"]["A2_load_1p0x"]["overrides"]["load_mbps"] = 4000.0
    with pytest.raises(ValueError, match="packet"):
        _validate(raw)


def test_calibrated_case_values_and_regional_damage_geometry():
    cases = benchmark_v3.cases()
    b2a = cases["B2a_regional_damage"]["overrides"]
    assert (b2a["region_lat_deg"], b2a["region_lon_deg"]) == (42.0, -30.0)
    assert cases["B1c_starlink1584_fault"]["overrides"]["random_target_count"] == 240
    assert cases["A6_mega1584_longhaul_1p4x"]["overrides"]["load_mbps"] == 3200.0
    assert cases["OOD2_unseen_pairs_fault_rain"]["overrides"]["load_mbps"] == 2200.0
    assert cases["OOD3_highlat_unseen"]["overrides"]["load_mbps"] == 2100.0


@pytest.mark.parametrize("cid", PREFLIGHT_CASES)
def test_calibrated_cases_pass_design_preflight(cid):
    design.preflight(runner.parse_plan(_plan_for(cid)))
