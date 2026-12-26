"""CPU-only contract, preflight, and scenario tests for benchmark_v4_real_tle."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import math

import numpy as np
import pytest

from leo_fast import benchmark_v4, design, experiment_runner as runner, scenarios
from leo_fast.benchmark_v4 import _validate, _validated_raw


AXIS_A = "axis_a_load_burst"
AXIS_B = "axis_b_topology_disruption"
AXIS_POLAR = "axis_b_polar_pat"
AXIS_OOD = "ood"
AOI_LAG_CASES = {"B5_pure_aoi_300ms", "B6_flicker_aoi_300ms"}
TLE_FIELDS = (
    "tle_path",
    "start_utc",
    "ephemeris_dt_s",
    "ephemeris_max_neighbors",
    "ephemeris_max_isl_km",
)


def _undirected(pairs):
    return {tuple(sorted((source, target))) for source, target in pairs}


def _main_seen_pairs(cases):
    seen = set()
    for cid, case in cases.items():
        if case["role"] == "main":
            seen |= _undirected(case["overrides"].get("corridor_pairs") or ())
    for source in ("jakarta", "manila", "hong-kong", "singapore"):
        for target in ("tokyo", "london", "los-angeles"):
            seen.add(tuple(sorted((source, target))))
    for pair in scenarios._DEFAULT_TRANSATLANTIC[:4]:
        seen.add(tuple(sorted(pair)))
    for pair in scenarios._DEFAULT_TRANSPACIFIC[:4]:
        seen.add(tuple(sorted(pair)))
    return seen


def _scenario_overrides(case):
    overrides = deepcopy(case["overrides"])
    for field in TLE_FIELDS:
        overrides.pop(field, None)
    return overrides


def _analytic_plan(cid):
    case = benchmark_v4.cases()[cid]
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": f"v4-preflight-{cid}",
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
                "config_overrides": dict(deepcopy(case["config_overrides"]), routing="shortest_hop"),
                "device": "cpu",
            }
        ],
        "train_seeds": [],
        "validation_seeds": [],
        "eval_seeds": [],
        "metadata": {
            "benchmark_case": cid,
            "role": benchmark_v4.roles()[cid],
        },
    }


def _full_v4_plan(ood_cid):
    cases = benchmark_v4.cases()
    base = deepcopy(cases["A2_load_1p0x"])
    base_overrides = deepcopy(base["overrides"])
    base_overrides["start_utc"] = "2026-12-06T11:30:00Z"
    base_overrides["load_mbps"] = 100.0
    base_overrides["duration_s"] = 4.0
    base_overrides["warmup_s"] = 1.0
    base_config = deepcopy(base["config_overrides"])
    base_config["routing"] = "learned"
    base_config["learning"] = {
        "mode": "frozen",
        "unbounded_queue_norm_bits": 105000,
        "model": {"scope": "shared", "observation": "flat_mean"},
    }
    ood_case = cases[ood_cid]
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": f"v4-full-grid-{ood_cid}",
        "source_commit": "a" * 40,
        "jobs": [
            {
                "kind": "frozen_eval",
                "cohort": "ddqn_mlp",
                "scenario": base["scenario"],
                "scale": base["scale"],
                "seed": 11,
                "arm": base["arm"],
                "overrides": base_overrides,
                "config_overrides": base_config,
                "device": "cpu",
                "checkpoint_path": "/tmp/v4-checkpoint.pt",
                "checkpoint_sha256": "b" * 64,
                "checkpoint_role": "best",
                "origin_commit": "c" * 40,
            }
        ],
        "train_seeds": [],
        "validation_seeds": [],
        "eval_seeds": [101],
        "training": None,
        "evaluation_cases": [deepcopy(case) for case in cases.values()],
        "ood": {
            key: deepcopy(ood_case[key])
            for key in ("scenario", "scale", "arm", "overrides", "config_overrides")
        },
        "challenge_only": True,
        "challenge_last": False,
        "metadata": {
            "benchmark_roles": benchmark_v4.roles(),
            "purpose": "v4-preflight-contract",
            "paired_design": {"question": "v4-preflight", "values": {}},
        },
    }


def test_benchmark_v4_structure_contract_and_pairing():
    benchmark_v4.validate()
    assert benchmark_v4.BENCHMARK_V4_SCHEMA == "leo-fast-benchmark/v4-real-tle"
    assert benchmark_v4.BENCHMARK_V4_PATH.is_file()

    raw = _validated_raw()
    assert raw["tle_1584_sha256"] == (
        "a8992ef6f06b94a1a7685cd28bb46b3f4932068842289d2574928e3623ae34b4"
    )
    cases = benchmark_v4.cases()
    metadata = benchmark_v4.metadata()
    assert len(cases) == 25
    assert set(metadata) == set(cases)
    assert set(benchmark_v4.roles()) == set(cases)
    with pytest.raises(ValueError):
        benchmark_v4.cases_by_axis("unknown_axis")

    axis_a = benchmark_v4.cases_by_axis(AXIS_A)
    axis_b = benchmark_v4.cases_by_axis(AXIS_B)
    polar = benchmark_v4.cases_by_axis(AXIS_POLAR)
    ood = benchmark_v4.cases_by_axis(AXIS_OOD)
    assert (len(axis_a), len(axis_b), len(polar), len(ood)) == (11, 7, 4, 3)
    assert {cid for cid, case in axis_a.items() if case["role"] == "main"} == set(axis_a)
    assert {cid for cid, case in axis_b.items() if case["role"] == "main"} == set(axis_b)
    assert {
        cid for cid, case in polar.items() if case["role"] == "dynamics_extension"
    } == set(polar)
    assert {cid for cid, case in ood.items() if case["role"] == "ood"} == set(ood)

    required = set(benchmark_v4._CASE_FIELDS)
    blob = ""
    for cid, case in cases.items():
        assert required | {"name"} == set(case), cid
        assert case["name"] == cid
        assert metadata[cid]["axis"] == case["axis"]
        assert metadata[cid]["scenario"] == case["scenario"]
        assert case["scale"] != "tier1p5_288", cid
        assert case["scale"] in ("tier3_tle", "tier1p5_588"), cid
        if case["scale"] == "tier3_tle":
            assert case["topology_family"] == "starlink_1584_tle", cid
            assert case["overrides"]["tle_path"] == "${LEO_TLE_1584_PATH}", cid
        else:
            assert case["topology_family"] == "walker_regular", cid
            for field in TLE_FIELDS:
                assert field not in case["overrides"], cid
        blob += str(case)

        cov = case["config_overrides"]
        assert set(cov) == set(benchmark_v4._ALLOWED_CONFIG_OVERRIDE_KEYS), cid
        assert cov["granularity"] == "packet", cid
        assert cov["max_hops"] == 64, cid
        control = cov["control"]
        assert control["enabled"] is True and control["trigger"] == "periodic", cid
        assert control["interval_s"] == 0.05 and control["ttl_s"] == 2.0, cid
        assert control["vis_k"] == 2 and control["packet_bits"] == 800, cid
        assert control["local_telemetry_mode"] == "snapshot", cid
        assert control["extra_aoi_lag_per_hop"] is False, cid
        assert control["extra_aoi_lag_s"] == (
            0.3 if cid in AOI_LAG_CASES else 0.0
        ), cid
        assert cov["links"] == {
            "isl": {"buffer_bits": 525000},
            "uplink": {"buffer_bits": 10000000},
            "downlink": {"buffer_bits": 10000000},
        }, cid
        assert cov["learning"] == {"unbounded_queue_norm_bits": 105000}, cid
        assert cov["routing_params"] == {
            "attempt_isl_admission": True,
            "multi_egress_anycast": True,
        }, cid
        assert cov["max_pending_events"] == 15000000, cid
        assert cov["max_processed_events"] == 1500000000, cid
        assert cov["packet_pool_capacity"] == 5000000, cid
        assert "topology_kind" not in cov["orbit"], cid

        ov = case["overrides"]
        assert ov["isl_mbps"] == 100.0 and ov["access_mbps"] == 500.0, cid
        assert ov["packet_bits"] == 12000 and ov["control_vis_k"] == 2, cid
        assert ov["gravity_alpha"] == 0.5 and ov["utc_start_hour"] == 14.0, cid
        assert ov["flows_per_pair"] == 4, cid
        assert ov["flow_assignment"] == "independent_poisson", cid
        scale = case["scale"]
        if scale == "tier3_tle":
            assert cov["orbit"] == {"isl_pat_acquisition_s": 0.0}, cid
        else:
            assert cov["orbit"] == {
                "epoch_s": 20.0,
                "polar_lat_threshold_deg": 68.0,
                "isl_pat_acquisition_s": (
                    1.5
                    if cid in ("D1_polar_pat_reacq", "D2_polar_pat_flicker")
                    else 0.0
                ),
            }, cid
        if case["scenario"] == "S9_hotspot_shift_overflow":
            assert (ov["duration_s"], ov["warmup_s"]) == (65.0, 5.0), cid
        else:
            assert (ov["duration_s"], ov["warmup_s"]) == (18.0, 3.0), cid

    assert len([c for c in cases.values() if c["role"] == "main"]) == 18
    assert all(
        cases[cid]["scale"] == "tier3_tle"
        for cid, case in cases.items()
        if case["role"] == "main"
    )
    for forbidden in ("starlink360", "brick_3isl", "tier1p5_288"):
        assert forbidden not in blob

    # Axis A load ladder and calibrated controls.
    assert cases["A1_load_0p8x"]["overrides"]["load_mbps"] == 1160.0
    assert cases["A2_load_1p0x"]["overrides"]["load_mbps"] == 1450.0
    assert cases["A3_load_1p2x"]["overrides"]["load_mbps"] == 1740.0
    assert cases["A4_load_1p5x"]["overrides"]["load_mbps"] == 2175.0
    assert cases["A5_load_1p8x"]["overrides"]["load_mbps"] == 2610.0
    main_pairs = cases["A2_load_1p0x"]["overrides"]["corridor_pairs"]
    assert len(main_pairs) == 24
    assert cases["A6_pacific_hotspot"]["overrides"]["corridor_pairs"] == main_pairs[8:16]
    a7 = cases["A7_regional_steady"]
    a8 = cases["A8_regional_burst"]
    assert a7["scenario"] == "S3_regional_surge" and a7["arm"] == "no_surge"
    assert a7["overrides"]["load_mbps"] == 400.0
    assert a7["overrides"]["surge_multiplier"] == 1.0
    assert a8["arm"] == "isl_only"
    assert a8["overrides"]["load_mbps"] == 400.0
    assert (
        a8["overrides"]["surge_start_s"],
        a8["overrides"]["surge_end_s"],
        a8["overrides"]["surge_multiplier"],
    ) == (6.0, 12.0, 3.0)
    for cid, arm in (
        ("A9_atlantic_steady", "atlantic_no_shift"),
        ("A10_atlantic_burst", "atlantic_burst"),
        ("A11_corridor_shift", "default"),
    ):
        case = cases[cid]
        assert case["scenario"] == "S9_hotspot_shift_overflow"
        assert case["arm"] == arm and case["overrides"]["pairs_per_phase"] == 4
        assert case["overrides"]["load_mbps"] == 280.0

    # Axis B pairing and Polar PAT controls.
    assert cases["B1_tle_t00_clean"]["overrides"]["start_utc"] == "2026-12-06T12:00:00Z"
    assert cases["B2_tle_t15_clean"]["overrides"]["start_utc"] == "2026-12-06T12:15:00Z"
    assert cases["B4_isl_flicker"]["overrides"] == cases["B6_flicker_aoi_300ms"]["overrides"]
    assert cases["B1_tle_t00_clean"]["overrides"] == cases["B5_pure_aoi_300ms"]["overrides"]
    assert cases["D0_polar_clean"]["overrides"] == cases["D1_polar_pat_reacq"]["overrides"]
    assert cases["D2c_polar_flicker"]["overrides"] == cases["D2_polar_pat_flicker"]["overrides"]
    for cid in cases:
        if cases[cid]["scenario"] == "S6_outage_resilience":
            assert cases[cid]["overrides"]["access_rate_model"] == "constant", cid

    # OOD isolation in undirected OD space.
    seen_pairs = _main_seen_pairs(cases)
    ood1 = cases["OOD1_polar_shell"]["overrides"]["corridor_pairs"]
    ood2 = _undirected(cases["OOD2_unseen_od"]["overrides"]["corridor_pairs"])
    ood3 = _undirected(cases["OOD3_polar_highlat_od"]["overrides"]["corridor_pairs"])
    assert ood1 == main_pairs
    assert len(ood2) == 24 and len(ood3) == 16
    assert ood2.isdisjoint(seen_pairs)
    assert ood3.isdisjoint(seen_pairs | ood2)
    assert any("moscow" in pair for pair in ood3)
    city_ids = {city.id for city in scenarios.TOP_50_CITIES}
    for pair in ood2 | ood3:
        assert pair[0] in city_ids and pair[1] in city_ids


def test_benchmark_v4_validator_rejects_contract_drift():
    raw = _validated_raw()
    mutations = (
        lambda r: r["cases"]["B2_tle_t15_clean"]["overrides"].update(load_mbps=1),
        lambda r: r["cases"]["B7_london_rainfade"]["overrides"].update(load_mbps=1),
        lambda r: r["cases"]["B3_regional_damage"]["overrides"]["corridor_pairs"].pop(),
        lambda r: r["cases"]["A8_regional_burst"]["overrides"].update(hotspot_cells=["moscow"]),
        lambda r: r["cases"]["A6_pacific_hotspot"].update(load_tier="1.0x_pacific_hotspot"),
        lambda r: r["cases"]["B1_tle_t00_clean"].update(load_tier="1.0x_tle_t00_clean"),
        lambda r: r["cases"]["B2_tle_t15_clean"].update(load_tier="1.0x_tle_t15_clean"),
        lambda r: r.update(schema_version="leo-fast-benchmark/v3-two-axis"),
        lambda r: r.update(tle_1584_sha256="0" * 64),
        lambda r: r["cases"].pop("A5_load_1p8x"),
        lambda r: r["cases"]["A1_load_0p8x"].update(scale="tier1p5_288"),
        lambda r: r["cases"]["A2_load_1p0x"]["config_overrides"]["control"].update(
            local_telemetry_mode="flowlet"
        ),
        lambda r: r["cases"]["A2_load_1p0x"]["config_overrides"]["control"].update(
            ttl_s=10.0
        ),
        lambda r: r["cases"]["A2_load_1p0x"]["config_overrides"]["links"]["isl"].update(
            buffer_bits=1050000
        ),
        lambda r: r["cases"]["A2_load_1p0x"]["config_overrides"]["learning"].update(
            unbounded_queue_norm_bits=210000
        ),
        lambda r: r["cases"]["A1_load_0p8x"]["overrides"].update(
            load_mbps=5000.0
        ),
        lambda r: r["cases"]["A7_regional_steady"]["overrides"].update(
            surge_multiplier=2.0
        ),
        lambda r: r["cases"]["B2_tle_t15_clean"]["overrides"].update(
            start_utc="2026-12-06T12:00:00Z"
        ),
        lambda r: r["cases"]["B5_pure_aoi_300ms"]["config_overrides"]["control"].update(
            extra_aoi_lag_s=0.0
        ),
        lambda r: r["cases"]["OOD2_unseen_od"]["overrides"].update(
            corridor_pairs=[
                list(main_pair)
                for main_pair in _validated_raw()["cases"]["A2_load_1p0x"]["overrides"][
                    "corridor_pairs"
                ]
            ]
        ),
    )
    for mutate in mutations:
        mutated = deepcopy(raw)
        mutate(mutated)
        with pytest.raises(ValueError):
            _validate(mutated)


def test_benchmark_v4_packet_estimates_match_calibration():
    expected = {
        "A1_load_0p8x": 1_740_000.0,
        "A2_load_1p0x": 2_175_000.0,
        "A3_load_1p2x": 2_610_000.0,
        "A4_load_1p5x": 3_262_500.0,
        "A5_load_1p8x": 3_915_000.0,
        "A6_pacific_hotspot": 1_740_000.0,
        "A7_regional_steady": 600_000.0,
        "A8_regional_burst": 1_000_000.0,
        "A9_atlantic_steady": 1_516_666.6666666667,
        "A10_atlantic_burst": 2_450_000.0,
        "A11_corridor_shift": 2_450_000.0,
    }
    for cid, nominal in expected.items():
        assert benchmark_v4._estimate_packets(benchmark_v4.cases()[cid]) == pytest.approx(
            nominal, rel=1e-9
        )


@pytest.mark.parametrize("cid", list(benchmark_v4.cases()))
def test_benchmark_v4_case_passes_parse_plan_and_design_preflight(cid):
    plan = runner.parse_plan(_analytic_plan(cid))
    environments = design.preflight(plan)
    environment = environments[next(iter(environments))]
    assert environment["packets"] < 5_000_000, cid
    assert environment["packets"] > 0, cid


@pytest.mark.parametrize(
    "ood_cid", ["OOD1_polar_shell", "OOD2_unseen_od", "OOD3_polar_highlat_od"]
)
def test_benchmark_v4_full_grid_passes_preflight_and_isolates_ood(ood_cid):
    raw = _full_v4_plan(ood_cid)
    plan = runner.parse_plan(raw)
    environments = design.preflight(plan)
    assert len(environments) == 26
    for name, environment in environments.items():
        assert environment["packets"] < 5_000_000, name
    assert "base" in environments
    assert all(
        f"evaluation/{cid}" in environments for cid in benchmark_v4.cases()
    )

    leaked = deepcopy(raw)
    leaked["jobs"][0]["overrides"]["corridor_pairs"] = [
        list(pair)
        for pair in benchmark_v4.cases()["OOD2_unseen_od"]["overrides"]["corridor_pairs"]
    ]
    with pytest.raises(ValueError, match="leakage"):
        design.preflight(runner.parse_plan(leaked))

    wrong_telemetry = deepcopy(raw)
    wrong_telemetry["jobs"][0]["config_overrides"]["control"][
        "local_telemetry_mode"
    ] = "flowlet"
    with pytest.raises(ValueError, match="snapshot"):
        design.preflight(runner.parse_plan(wrong_telemetry))


def test_s3_no_surge_arm_and_legacy_surge_compatibility():
    cases = benchmark_v4.cases()
    overrides = _scenario_overrides(cases["A7_regional_steady"])
    steady = scenarios.build_scenario(
        "S3_regional_surge",
        scale="tier1_66",
        requested_arm="no_surge",
        **overrides,
    )
    assert steady.metadata["arm"] == "no_surge"
    assert steady.metadata["arm_name"] == "no_surge"
    assert steady.metadata["surge_multiplier"] == 1.0
    assert steady.metadata["surge_start_s"] == 6.0
    assert steady.metadata["surge_end_s"] == 12.0
    expected = (
        float(overrides["load_mbps"])
        * 1_000_000.0
        / float(overrides["packet_bits"])
        * float(overrides["duration_s"])
    )
    assert len(steady.arrivals) == pytest.approx(expected, rel=0.02)
    assert steady.arm_names == ("no_surge",)

    with pytest.raises(scenarios.ScenarioError):
        scenarios.build_scenario(
            "S3_regional_surge",
            scale="tier1_66",
            requested_arm="isl_only",
            duration_s=1.0,
            warmup_s=0.0,
            load_mbps=1.0,
            surge_start_s=0.2,
            surge_end_s=0.8,
            surge_multiplier=1.0,
        )
    legacy = scenarios.build_scenario(
        "S3_regional_surge",
        scale="tier1_66",
        duration_s=1.0,
        warmup_s=0.0,
        load_mbps=1.0,
    )
    assert legacy.arm_names == ("isl_only", "gsl_coupled")


def test_s9_atlantic_burst_arm_unconfounds_burst_from_corridor_shift():
    case = benchmark_v4.cases()["A10_atlantic_burst"]
    overrides = _scenario_overrides(case)
    overrides["load_mbps"] = 2.0
    burst = scenarios.build_scenario(
        "S9_hotspot_shift_overflow",
        scale="tier1_66",
        requested_arm="atlantic_burst",
        **overrides,
    )
    control = scenarios.build_scenario(
        "S9_hotspot_shift_overflow",
        scale="tier1_66",
        requested_arm="atlantic_no_shift",
        **overrides,
    )
    assert burst.metadata["arm"] == "atlantic_burst"
    assert burst.metadata["phase2_overflow_multiplier"] == 3.0
    assert burst.metadata["phase_windows_s"]["atlantic_burst_3x"] == [25.0, 45.0]
    load = float(overrides["load_mbps"])
    packet_bits = float(overrides["packet_bits"])
    steady_expected = load * 1_000_000.0 / packet_bits * 65.0
    burst_expected = load * 1_000_000.0 / packet_bits * 105.0
    assert len(control.arrivals) == pytest.approx(steady_expected, rel=0.03)
    assert len(burst.arrivals) == pytest.approx(burst_expected, rel=0.03)
    assert len(burst.arrivals) > 1.5 * len(control.arrivals)
    assert max(row.emit_time_s for row in burst.arrivals) < 65.0
    assert max(row.emit_time_s for row in control.arrivals) < 65.0


def test_s6_rain_fade_explicit_constant_access_rate_model():
    case = benchmark_v4.cases()["B7_london_rainfade"]
    overrides = _scenario_overrides(case)
    overrides["load_mbps"] = 5.0
    constant = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        requested_arm="rain_fade",
        **overrides,
    )
    assert constant.metadata["access_rate_model"] == "constant"
    for link_name in ("uplink", "downlink"):
        link = constant.config["links"][link_name]
        assert link.get("rate_model") == "constant"

    defaulted = deepcopy(overrides)
    defaulted.pop("access_rate_model")
    dvbs2x = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        requested_arm="rain_fade",
        **defaulted,
    )
    assert dvbs2x.metadata["access_rate_model"] == "dvbs2x"
    for link_name in ("uplink", "downlink"):
        assert dvbs2x.config["links"][link_name]["rate_model"] == "dvbs2x"


def _external_geometry():
    # At 1800 km horizontal range, the 10-degree mask is at 317.4 km
    # above the tangent plane. Only satellite 1 clears it at t=0.
    city = scenarios._CITY_BY_ID["beijing"]
    up = scenarios._unit_vector(city.lat_deg, city.lon_deg)
    east = scenarios._unit_vector(0, city.lon_deg + 90)
    tangent = 6371 * up + 1800 * east
    xyz = np.array([[tangent + h * up, tangent + 330 * up] for h in (300, 400)])
    ephemeris = scenarios.EphemerisData(
        10.0, datetime(2026, 12, 6, 12, tzinfo=timezone.utc), ("a", "b"), xyz
    )
    topology = scenarios.TopologyData(2, ((0, 1, 30.0),), 1, 5000.0)
    return ephemeris, topology


def test_capacity_snapshot_external_geometry_interpolation_and_domain():
    ephemeris, topology = _external_geometry()

    def visible(t):
        snapshot = scenarios.build_capacity_snapshot(
            "S1_gravity_corridor", "tier3_tle", pairs=[["beijing", "shanghai"]],
            ephemeris=ephemeris, topology=topology, snapshot_s=t,
        )
        assert snapshot.metadata["snapshot_epoch_s"] == t
        return snapshot.metadata["visible_satellites_by_city"]["beijing"]

    assert visible(0) == [1]
    assert visible(1.5) == [1]
    assert visible(1.9) == [0, 1]
    assert visible(10) == [0, 1]
    with pytest.raises(scenarios.ScenarioError, match="duration_s"):
        visible(999)


def test_capacity_snapshot_accepts_tier3_tle_tle_path(monkeypatch):
    ephemeris, topology = _external_geometry()
    calls = {}

    def load(path, **kwargs):
        calls.update(path=path, **kwargs)
        return ephemeris

    monkeypatch.setattr(benchmark_v4, "tle_1584_input", lambda: "frozen.tle")
    monkeypatch.setattr(scenarios, "load_tle_ephemeris", load)
    monkeypatch.setattr(scenarios, "build_topology_from_ephemeris", lambda *a, **kw: topology)
    snapshot = benchmark_v4.build_capacity_snapshot("A1_load_0p8x", snapshot_s=9)
    assert calls["path"] == "frozen.tle"
    assert calls["start_utc"] == ephemeris.start_utc
    assert snapshot.metadata["scale"] == "tier3_tle"
    assert snapshot.metadata["satellites"] == 2
    assert snapshot.links
    assert snapshot.metadata["gravity_alpha"] == 0.5
    shares = snapshot.metadata["offered_share_by_od"]
    assert len(shares) == 24
    assert shares["new-york->london"] == pytest.approx(0.057664, abs=5e-7)


def test_s9_midnight_phase_clock(monkeypatch):
    starts = []
    original = scenarios._corridor_arrivals

    def capture(**kwargs):
        starts.append(kwargs["utc_start_s"])
        return original(**kwargs)

    monkeypatch.setattr(scenarios, "_corridor_arrivals", capture)
    scenarios.build_scenario("S9_hotspot_shift_overflow", scale="tier1_66",
                             utc_start_hour=0.0, load_mbps=0.1)
    assert starts == [0, 25, 45, 25, 25]


def _v4_design(kind):
    raw = _full_v4_plan("OOD1_polar_shell")
    job = raw["jobs"][0]
    del job["seed"]
    protocol = dict(name="v4", validation_seeds=[], eval_seeds=[101])
    if kind == "analytic":
        job = dict(kind=kind, cohort="v3_shortest_hop", device="cpu",
                   config_overrides={"routing": "shortest_hop"})
    elif kind == "train":
        job["kind"] = kind
        for key in ("checkpoint_path", "checkpoint_sha256", "checkpoint_role", "origin_commit"):
            del job[key]
        job["config_overrides"]["learning"]["mode"] = "train"
        validation = deepcopy(benchmark_v4.cases()["A8_regional_burst"]["overrides"])
        validation["start_utc"] = "2026-12-06T11:45:00Z"
        protocol.update(
            validation_seeds=[71],
            training=dict(max_episodes=2, min_episodes=2, validation_every=1,
                          patience=0, min_delta=0, stopping_metric="steady_delivery_rate",
                          stopping_direction="higher"),
            validation_cases=[dict(name="regional", scenario="S3_regional_surge",
                                   arm="isl_only", scale="tier3_tle", overrides=validation,
                                   config_overrides={})],
        )
    return dict(question="V4 preflight", benchmark="benchmark_v4_real_tle.json",
                algorithms=[dict(job=job)], seeds=[11], protocol=protocol)


@pytest.mark.parametrize("kind", ["analytic", "train", "frozen_eval"])
def test_public_v4_compiler_roundtrip(kind):
    tasks = design.compile_design(_v4_design(kind), "a" * 40)
    assert len(tasks) == (25 if kind == "analytic" else 1)
    for task in tasks.values():
        plan = runner.parse_plan(task["plan"])
        assert design.preflight(plan) == task["environments"]
        job, = plan.jobs
        assert job.kind == kind
        if kind == "analytic":
            assert job.config_overrides["routing"] == "shortest_hop"
            continue
        assert len(plan.evaluation_cases) == 25
        for case in plan.evaluation_cases:
            assert ("learning" in case.scenario.config_overrides) == (kind == "frozen_eval")
        if kind == "train":
            validation, = plan.validation_cases
            cfg = validation.scenario.config_overrides
            assert not runner._policy_overrides(cfg)
            assert cfg["control"]["local_telemetry_mode"] == "snapshot"
            assert cfg["control"]["ttl_s"] == 2
            assert cfg["max_hops"] == 64
            assert job.config_overrides["learning"]["unbounded_queue_norm_bits"] == 105000


def test_v4_validation_runtime_policy_transfer_and_hotspot_isolation():
    task, = design.compile_design(_v4_design("train"), "a" * 40).values()
    raw = task["plan"]
    missing = deepcopy(raw)
    missing["validation_cases"][0]["config_overrides"] = {}
    with pytest.raises(ValueError, match="validation/regional"):
        design.preflight(runner.parse_plan(missing))
    raw["validation_cases"][0]["overrides"]["hotspot_cells"] = ["moscow"]
    with pytest.raises(ValueError, match="leakage"):
        design.preflight(runner.parse_plan(raw))


@pytest.mark.parametrize("change", [
    {"start_utc": "2026-12-06T12:00:00Z"},
    {"start_utc": "2026-12-06T13:15:00+01:00"},
    {"tle_path": "/tmp/other.tle"},
])
def test_v4_isolation_independent_of_load(change):
    raw = _full_v4_plan("OOD1_polar_shell")
    raw["jobs"][0]["overrides"].update(change)
    with pytest.raises(ValueError, match="leakage"):
        design.preflight(runner.parse_plan(raw))


def test_v4_requires_roles_and_exact_ood():
    raw = _full_v4_plan("OOD2_unseen_od")
    raw["metadata"]["benchmark_suite"] = "v4"
    raw["ood"]["config_overrides"]["control"]["local_telemetry_mode"] = "live"
    held = next(c for c in raw["evaluation_cases"] if c["name"] == "OOD2_unseen_od")
    held["config_overrides"]["control"]["local_telemetry_mode"] = "live"
    with pytest.raises(ValueError, match="snapshot"):
        design.preflight(runner.parse_plan(raw))
    raw["challenge_only"] = False
    del raw["metadata"]["benchmark_roles"]
    with pytest.raises(ValueError, match="benchmark_roles"):
        design.preflight(runner.parse_plan(raw))


@pytest.mark.parametrize("routing", ["oracle", "brace_oracle"])
def test_v4_excludes_oracles(routing):
    raw = _analytic_plan("A1_load_0p8x")
    raw["jobs"][0]["cohort"] = "v3_" + routing
    raw["jobs"][0]["config_overrides"]["routing"] = routing
    with pytest.raises(ValueError, match="oracle routing"):
        design.preflight(runner.parse_plan(raw))


@pytest.mark.parametrize("link,change", [
    ("isl", {"constant_bps": 200000000}),
    ("uplink", {"constant_bps": 100000000}),
    ("downlink", {"rate_model": "dvbs2x"}),
])
def test_v4_rejects_link_drift(link, change):
    raw = _analytic_plan("A1_load_0p8x")
    raw["jobs"][0]["config_overrides"]["links"][link].update(change)
    with pytest.raises(ValueError, match="rate_model|dvbs2x"):
        design.preflight(runner.parse_plan(raw))


def test_non_v4_mapping_marker():
    example = design._read(Path(__file__).with_name("recent_node_exclusion.json"))
    example["protocol"]["metadata"]["benchmark"] = {"name": "custom"}
    assert len(design.compile_design(example, "a" * 40)) == 6


def test_v4_training_grid_strips_only_learning_and_still_rejects_drift():
    task, = design.compile_design(_v4_design("train"), "a" * 40).values()
    raw = task["plan"]
    assert "learning" not in raw["ood"]["config_overrides"]
    raw["evaluation_cases"][0]["overrides"]["load_mbps"] += 1
    with pytest.raises(ValueError, match="benchmark grid drift"):
        design.preflight(runner.parse_plan(raw))


def test_v4_matched_hotspots_cannot_overlap_held_out_pairs():
    raw = deepcopy(_validated_raw())
    for cid in ("A7_regional_steady", "A8_regional_burst"):
        raw["cases"][cid]["overrides"]["hotspot_cells"] = ["moscow"]
    with pytest.raises(ValueError, match="OOD3 overlaps"):
        _validate(raw)
