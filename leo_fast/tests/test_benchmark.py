"""Contract tests for the single frozen benchmark and its scenario hooks."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from leo_fast import benchmark, scenarios
from leo_fast import experiment_runner as runner


def test_flat_cases_roles_and_boundary_reuse_are_valid():
    benchmark.validate()
    cases = benchmark.cases()
    roles = benchmark.roles()
    assert len(cases) == 22
    assert list(cases) == list(roles)
    assert sum(role == "main" for role in roles.values()) == 14
    assert sum(role == "ood" for role in roles.values()) == 2
    assert sum(role == "boundary" for role in roles.values()) == 6
    assert all(value["name"] == case_id for case_id, value in cases.items())
    assert benchmark.boundary_groups()["time_of_day"] == (
        "H1_1584_g48_high", "B3_S1_utc00_high", "B4_S1_utc06_high",
    )
    parsed = runner._parse_scenario_cases(list(cases.values()), "benchmark")
    assert {case.name for case in parsed} == set(cases)


def test_utc_anchor_and_boundary_cases_differ_only_by_utc_hour():
    cases = benchmark.cases()
    anchor = cases["H1_1584_g48_high"]
    assert anchor["overrides"]["utc_start_hour"] == 14.0
    for case_id, hour in (("B3_S1_utc00_high", 0.0), ("B4_S1_utc06_high", 6.0)):
        candidate = cases[case_id]
        assert candidate["overrides"]["utc_start_hour"] == hour
        candidate = copy.deepcopy(candidate)
        anchor_copy = copy.deepcopy(anchor)
        candidate.pop("name")
        anchor_copy.pop("name")
        candidate["overrides"].pop("utc_start_hour")
        anchor_copy["overrides"].pop("utc_start_hour")
        assert candidate == anchor_copy


def test_s3_paired_boundary_cases_share_the_exact_arrival_trace():
    cases = benchmark.cases()
    built = {}
    for case_id in ("B5_S3_isl_limited_paired", "B6_S3_gsl_limited_paired"):
        case = copy.deepcopy(cases[case_id])
        case["overrides"].update(duration_s=1.0, warmup_s=0.1, load_mbps=1.0)
        built[case_id] = scenarios.build_scenario(
            case["scenario"], case["scale"], seed=101,
            requested_arm=case["arm"], **case["overrides"],
        )
    isl = built["B5_S3_isl_limited_paired"]
    gsl = built["B6_S3_gsl_limited_paired"]
    assert isl.arrivals == gsl.arrivals
    assert isl.metadata["paired_traffic"] is True
    assert gsl.metadata["paired_traffic"] is True
    assert gsl.config["access"]["shared_gateway"]


def test_s10_composite_combines_sun_rain_and_flood_without_changing_legacy_arms():
    case = copy.deepcopy(benchmark.cases()["D2_S10_sun_rain_flood"])
    case["overrides"].update(duration_s=8.0, warmup_s=1.0, load_mbps=0.1)
    args = (case["scenario"], case["scale"])
    kwargs = {**case["overrides"], "seed": 101}
    legacy = scenarios.build_scenario(*args, requested_arm="lfa_flood", **kwargs)
    composite = scenarios.build_scenario(*args, requested_arm=case["arm"], **kwargs)
    assert legacy.metadata["arm"] == "lfa_flood"
    assert legacy.arm_names == ("default",)
    assert not legacy.outages
    assert composite.metadata["arm"] == "sun_rain_lfa_flood"
    assert composite.metadata["compound_disturbance"] is True
    assert {row.kind for row in composite.outages} >= {"isl", "gsl"}
    base = composite.metadata["flood_flow_id_base"]
    flood = [row for row in composite.arrivals if row.flow_id >= base]
    start, end = composite.metadata["fault_window_s"]
    assert flood and all(start <= row.emit_time_s < end for row in flood)
    assert scenarios.build_scenario(*args, **kwargs).arm_names == (
        "sun_rain_correlated", "lfa_flood", "no_disturbance",
    )


def test_ood_shell_and_city_pair_isolation_is_enforced():
    cases = benchmark.cases()
    assert cases["OOD1_588_shell"]["scale"] == "tier1p5_588"
    assert all(
        case["scale"] != "tier1p5_588"
        for case_id, case in cases.items() if case_id != "OOD1_588_shell"
    )
    unseen = {
        tuple(sorted(pair))
        for pair in cases["OOD2_unseen_pairs_rain_flicker"]["overrides"]["corridor_pairs"]
    }
    seen = {
        tuple(sorted(pair))
        for case_id, case in cases.items() if case_id != "OOD2_unseen_pairs_rain_flicker"
        for pair in case["overrides"].get("corridor_pairs", [])
    }
    assert len(unseen) == 24
    assert unseen.isdisjoint(seen)


def test_retirement_rationale_keeps_tle_t20_coverage_evidence():
    raw = json.loads(Path(benchmark.BENCHMARK_PATH).read_text(encoding="utf-8"))
    evidence = raw["retired"]["TLE360_t20"]["evidence"]
    assert evidence["line"] == 33
    assert evidence["path"].endswith("高压基准套件_DiagnosticSuiteV2_标定说明.md")
    assert {"legacy_18", "steady_aoi", "S5_brick3isl", "S2", "S8"} <= set(raw["retired"])
    assert "canonical_v2" not in benchmark.BENCHMARK_PATH.read_text(encoding="utf-8")
