"""CPU-only tests for Expansion B (N1-N6) scenarios, scale, config and validator."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from leo_fast import benchmark_v4, benchmark_v4_expansion_b as expansion
from leo_fast import config as config_api
from leo_fast import design, evaluation_inputs, experiment_runner as runner, pool, scenarios
from leo_fast import runner as policy
from leo_fast.mcf_lp import _bfs_shortest_path
from leo_fast.ephemeris import EphemerisData, TopologyData


def _synthetic_tier3(tmp_path, monkeypatch, *, n_planes, per_plane, inclination_deg, straddle=False):
    satellites = n_planes * per_plane
    positions = np.zeros((2, satellites, 3), dtype=np.float64)
    radius_km = 7000.0
    inclination = math.radians(inclination_deg)
    earth_omega = 7.2921159e-5
    for plane in range(n_planes):
        raan = (2.0 * math.pi * (plane + 0.25)) / n_planes
        for slot in range(per_plane):
            if straddle:
                raan = math.tau * plane / n_planes + math.radians((slot - 8.5) * 0.01)
            argument = 2.0 * math.pi * slot / per_plane
            for step in range(2):
                u = argument + 0.001 * step
                # Rotate ECI longitude by -earth_omega * t to produce true ECEF_GMST samples.
                raan_ecef = raan - earth_omega * step
                positions[step, plane * per_plane + slot] = radius_km * np.array(
                    [
                        math.cos(raan_ecef) * math.cos(u)
                        - math.sin(raan_ecef) * math.sin(u) * math.cos(inclination),
                        math.sin(raan_ecef) * math.cos(u)
                        + math.cos(raan_ecef) * math.sin(u) * math.cos(inclination),
                        math.sin(u) * math.sin(inclination),
                    ]
                )
    ephemeris = EphemerisData(
        dt_s=1.0,
        start_utc=datetime(2026, 12, 6, 12, tzinfo=timezone.utc),
        satellite_ids=tuple(f"SAT-{index:03d}" for index in range(satellites)),
        ecef_km=positions,
        source="synthetic-test",
        frame="ECEF_GMST",
    )
    edges = []
    for index in range(satellites):
        peer = (index + 1) % satellites
        if index < peer:
            edges.append((index, peer, 500.0))
        elif peer == 0:
            edges.append((0, index, 500.0))
    topology = TopologyData(
        satellites=satellites,
        edges=tuple(sorted(set(edges))),
        max_degree=2,
        max_range_km=5000.0,
    )
    calls = {}

    def fake_load(path, *, start_utc=None, duration_s, dt_s):
        calls["load"] = (str(path), start_utc, duration_s, dt_s)
        return ephemeris

    def fake_topology(table, *, max_range_km, max_degree):
        calls["topology"] = (max_range_km, max_degree)
        return topology

    monkeypatch.setattr(scenarios, "load_tle_ephemeris", fake_load)
    monkeypatch.setattr(scenarios, "build_topology_from_ephemeris", fake_topology)
    tle_path = tmp_path / "synthetic.tle"
    tle_path.write_text("dummy\n", encoding="utf-8")
    return tle_path, ephemeris, topology, calls


def _analytic_plan(case):
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": f"expansion-b-{case['name']}",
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
        "metadata": {},
    }


def test_benchmark_v4_expansion_b_schema_contract_and_cases():
    expansion.validate()
    assert expansion.BENCHMARK_V4_EXPANSION_B_SCHEMA == "leo-fast-benchmark/v4-expansion-b"
    assert expansion.BENCHMARK_V4_EXPANSION_B_PATH.is_file()
    raw = expansion._validated_raw()
    assert raw["schema_version"] == expansion.BENCHMARK_V4_EXPANSION_B_SCHEMA
    assert raw["physical_contract"] == benchmark_v4._EXPECTED_CONTRACT
    cases = expansion.cases()
    assert list(cases) == [
        "N1_orbital_plane_wall",
        "N2_emergency_incast",
        "N3_antipodal_short_mix",
        "N4_kuiper_1156_shell",
        "N5_asymmetric_isl_fade",
        "N6_tcp_reorder_probe",
    ]
    assert set(expansion.metadata()) == set(cases)
    assert set(expansion.roles()) == set(cases)
    city_ids = {city.id for city in scenarios.TOP_50_CITIES}
    for cid, case in cases.items():
        assert case["name"] == cid
        ov = case["overrides"]
        cov = case["config_overrides"]
        assert ov["isl_mbps"] == 100.0 and ov["access_mbps"] == 500.0, cid
        assert ov["packet_bits"] == 12000 and ov["control_vis_k"] == 2, cid
        assert (ov["duration_s"], ov["warmup_s"]) == (18.0, 3.0), cid
        assert ov["flows_per_pair"] == 4, cid
        assert ov["flow_assignment"] == "independent_poisson", cid
        assert cov["max_hops"] == 64 and cov["granularity"] == "packet", cid
        assert cov["control"]["enabled"] is True, cid
        assert cov["control"]["trigger"] == "periodic", cid
        assert cov["control"]["interval_s"] == 0.05, cid
        assert cov["control"]["ttl_s"] == 2.0, cid
        assert cov["control"]["vis_k"] == 2, cid
        assert cov["control"]["local_telemetry_mode"] == "snapshot", cid
        assert cov["links"]["isl"]["buffer_bits"] == 525000, cid
        assert cov["links"]["uplink"]["buffer_bits"] == 10000000, cid
        assert cov["links"]["downlink"]["buffer_bits"] == 10000000, cid
        assert cov["learning"]["unbounded_queue_norm_bits"] == 105000, cid
        assert cov["routing_params"] == {
            "attempt_isl_admission": True,
            "multi_egress_anycast": True,
        }, cid
        assert expansion._estimate_packets(case) < 5_000_000.0, cid
        for pair in ov.get("corridor_pairs", ()):
            assert pair[0] in city_ids and pair[1] in city_ids, cid

    n1 = cases["N1_orbital_plane_wall"]
    assert n1["scenario"] == "S6_outage_resilience"
    assert n1["scale"] == "tier3_tle" and n1["arm"] == "plane_outage"
    assert n1["overrides"]["outage_profile"] == "plane_outage"
    assert n1["overrides"]["outage_planes"] == 3

    n2 = cases["N2_emergency_incast"]
    assert n2["overrides"]["start_utc"] == "2026-12-06T09:40:54Z"
    assert n2["config_overrides"]["orbit"] == {
        "isl_pat_acquisition_s": 0.0, "min_elevation_deg": 51.0,
    }
    assert n2["overrides"]["gravity_alpha"] == 0.0
    assert n2["overrides"]["use_tide"] is False
    assert n2["overrides"]["load_mbps"] == 750.0
    assert len(n2["overrides"]["corridor_pairs"]) == 12
    assert len({pair[0] for pair in n2["overrides"]["corridor_pairs"]}) == 12
    assert {pair[1] for pair in n2["overrides"]["corridor_pairs"]} == {"london", "tokyo"}
    assert expansion._n2_downlink_pressure(n2) < 0.85

    n3 = cases["N3_antipodal_short_mix"]
    n3_pairs = n3["overrides"]["corridor_pairs"]
    assert n3["overrides"]["gravity_alpha"] == 0.0
    assert n3["overrides"]["load_mbps"] == 1350.0
    assert len(n3_pairs) == 16
    long_pairs = [pair for pair in n3_pairs if expansion._great_circle_km(*pair) > 14000.0]
    assert len(long_pairs) == 8
    assert n3_pairs[8:] == [
        ["new-york", "chicago"], ["delhi", "karachi"], ["beijing", "hangzhou"],
        ["kolkata", "delhi"], ["guangzhou", "xian"], ["chengdu", "shenzhen"],
        ["singapore", "bangkok"], ["hyderabad", "dhaka"],
    ]
    assert all(expansion._great_circle_km(*pair) <= 1500 for pair in n3_pairs[8:])

    n4 = cases["N4_kuiper_1156_shell"]
    assert n4["scenario"] == "S1_gravity_corridor"
    assert n4["scale"] == "tier2p5_kuiper1156"
    assert n4["overrides"]["corridor_pairs"] == benchmark_v4.cases()["A2_load_1p0x"][
        "overrides"
    ]["corridor_pairs"]
    assert n4["overrides"]["load_mbps"] == 1200.0
    assert n4["config_overrides"]["orbit"]["min_elevation_deg"] == 25.0

    n5 = cases["N5_asymmetric_isl_fade"]
    assert n5["arm"] == "asymmetric_isl_fade"
    assert n5["overrides"]["outage_profile"] == "asymmetric_isl_fade"
    assert n5["overrides"]["asym_fraction"] == 0.25
    assert n5["overrides"]["asym_min_scale"] == 0.25
    assert n5["overrides"]["load_mbps"] == 1200.0

    n6 = cases["N6_tcp_reorder_probe"]
    assert n6["scenario"] == "S8_tcp_corridor_replay"
    assert n6["overrides"]["probe_flows"] == 8
    assert n6["overrides"]["load_mbps"] == 400.0


def test_benchmark_v4_expansion_b_validator_rejects_contract_drift():
    raw = expansion._validated_raw()

    def set_pair_target_unknown(r):
        r["cases"]["N2_emergency_incast"]["overrides"]["corridor_pairs"][0][1] = "atlantis"

    def over_pressure(r):
        pairs = r["cases"]["N2_emergency_incast"]["overrides"]["corridor_pairs"]
        for index in (6, 7, 8):
            pairs[index][1] = "london"

    def seven_london_sources(r):
        pairs = r["cases"]["N2_emergency_incast"]["overrides"]["corridor_pairs"]
        pairs[6][1] = "london"
        assert expansion._n2_downlink_pressure(r["cases"]["N2_emergency_incast"]) == 0.875

    def lengthen_one_regional_pair(r):
        pairs = r["cases"]["N3_antipodal_short_mix"]["overrides"]["corridor_pairs"]
        pairs[-1] = ["new-york", "tokyo"]

    def shorten_one_long_pair(r):
        pairs = r["cases"]["N3_antipodal_short_mix"]["overrides"]["corridor_pairs"]
        assert expansion._great_circle_km(*pairs[0]) > 14000.0
        pairs[0] = ["lima", "bogota"]

    mutations = (
        lambda r: r.update(schema_version="leo-fast-benchmark/v4-real-tle"),
        lambda r: r["physical_contract"].update(isl_mbps=200.0),
        lambda r: r["cases"].pop("N6_tcp_reorder_probe"),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["overrides"].update(
            isl_mbps=200.0
        ),
        lambda r: r["cases"]["N2_emergency_incast"]["overrides"].update(
            access_mbps=400.0
        ),
        lambda r: r["cases"]["N3_antipodal_short_mix"]["overrides"].update(
            packet_bits=8000
        ),
        lambda r: r["cases"]["N4_kuiper_1156_shell"]["overrides"].update(
            duration_s=12.0
        ),
        lambda r: r["cases"]["N5_asymmetric_isl_fade"]["overrides"].update(
            warmup_s=1.0
        ),
        lambda r: r["cases"]["N6_tcp_reorder_probe"]["config_overrides"].update(
            max_hops=32
        ),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["config_overrides"]["control"].update(
            local_telemetry_mode="live"
        ),
        lambda r: r["cases"]["N2_emergency_incast"]["config_overrides"]["control"].update(
            ttl_s=10.0
        ),
        lambda r: r["cases"]["N3_antipodal_short_mix"]["config_overrides"]["links"][
            "isl"
        ].update(buffer_bits=1050000),
        lambda r: r["cases"]["N4_kuiper_1156_shell"]["config_overrides"]["learning"].update(
            unbounded_queue_norm_bits=210000
        ),
        lambda r: r["cases"]["N5_asymmetric_isl_fade"]["config_overrides"][
            "routing_params"
        ].update(multi_egress_anycast=False),
        lambda r: r["cases"]["N6_tcp_reorder_probe"]["overrides"].update(
            flows_per_pair=1
        ),
        lambda r: r["cases"]["N2_emergency_incast"]["overrides"].update(
            flow_assignment="round_robin"
        ),
        lambda r: r["cases"]["N2_emergency_incast"]["overrides"].update(load_mbps=-1.0),
        lambda r: r["cases"]["N3_antipodal_short_mix"]["overrides"].update(
            load_mbps=float("nan")
        ),
        lambda r: r["cases"]["N4_kuiper_1156_shell"]["overrides"].update(
            load_mbps=6000.0
        ),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["overrides"].update(load_mbps=0),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["overrides"].update(load_mbps=True),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["overrides"].update(load_mbps="1"),
        lambda r: r["cases"]["N2_emergency_incast"]["overrides"].update(
            start_utc="2026-12-06T12:00:00Z"
        ),
        lambda r: r["cases"]["N2_emergency_incast"]["config_overrides"]["orbit"].pop(
            "min_elevation_deg"
        ),
        lengthen_one_regional_pair,
        lambda r: set_pair_target_unknown(r),
        lambda r: over_pressure(r),
        seven_london_sources,
        lambda r: shorten_one_long_pair(r),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["overrides"].update(
            outage_planes=0
        ),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["overrides"].update(
            outage_profile="default"
        ),
        lambda r: r["cases"]["N4_kuiper_1156_shell"].update(scale="tier1p5_588"),
        lambda r: r["cases"]["N4_kuiper_1156_shell"]["config_overrides"]["orbit"].update(
            min_elevation_deg=10.0
        ),
        lambda r: r["cases"]["N5_asymmetric_isl_fade"]["overrides"].update(
            asym_fraction=0.6
        ),
        lambda r: r["cases"]["N5_asymmetric_isl_fade"]["overrides"].update(
            asym_min_scale=1.0
        ),
        lambda r: r["cases"]["N6_tcp_reorder_probe"]["overrides"].update(
            probe_flows=4
        ),
        lambda r: r["cases"]["N6_tcp_reorder_probe"]["overrides"].update(
            load_mbps=500.0
        ),
        lambda r: r["cases"]["N1_orbital_plane_wall"]["overrides"].update(
            gravity_alpha=0.0, use_tide=False
        ),
    )
    for mutate in mutations:
        mutated = deepcopy(raw)
        mutate(mutated)
        with pytest.raises(ValueError):
            expansion._validate(mutated)


def test_plane_outage_profile_is_deterministic_and_contiguous_on_walker():
    kwargs = dict(
        scale="tier1_66",
        duration_s=4.0,
        warmup_s=1.0,
        load_mbps=1.0,
        outage_profile="plane_outage",
        outage_planes=3,
    )
    bundle = scenarios.build_scenario("S6_outage_resilience", seed=11, **kwargs)
    assert bundle.metadata["arm"] == "plane_outage"
    assert bundle.arm_names == ("plane_outage", "no_outage")
    assert not bundle.variant("no_outage").outages
    assert bundle.outages
    assert all(
        row.kind == "node" and row.rate_scale == 0.0 for row in bundle.outages
    )
    assert all(
        row.t_start == pytest.approx(1.0 + 0.25 * 3.0)
        and row.t_end == pytest.approx(1.0 + 0.75 * 3.0)
        for row in bundle.outages
    )
    assert bundle.metadata["selected_planes"] == [0, 1, 2]
    assert bundle.metadata["selected_plane_count"] == 3
    assert bundle.metadata["selected_node_count"] == 33
    assert {row.target_id for row in bundle.outages} == set(range(33))
    assert bundle.metadata["plane_grouping_method"] == "analytic_walker_plane_index"

    repeated = scenarios.build_scenario("S6_outage_resilience", seed=11, **kwargs)
    assert repeated.outages == bundle.outages
    assert repeated.trace_digest() == bundle.trace_digest()

    wrapped = scenarios.build_scenario(
        "S6_outage_resilience",
        seed=11,
        **{**kwargs, "outage_plane_start": 5, "outage_planes": 3},
    )
    assert wrapped.metadata["selected_planes"] == [5, 0, 1]
    assert {row.target_id for row in wrapped.outages} == (
        set(range(55, 66)) | set(range(0, 22))
    )

    custom = scenarios.build_scenario(
        "S6_outage_resilience",
        seed=11,
        **{
            **kwargs,
            "outage_start_s": 1.5,
            "outage_end_s": 3.0,
            "requested_arm": "plane_outage",
        },
    )
    assert custom.metadata["outage_start_s"] == 1.5
    assert custom.metadata["outage_end_s"] == 3.0
    assert all(row.t_start == 1.5 and row.t_end == 3.0 for row in custom.outages)

    for bad in (0, 13, True, 1.5):
        with pytest.raises(scenarios.ScenarioError, match="outage_planes"):
            scenarios.build_scenario(
                "S6_outage_resilience", seed=11, **{**kwargs, "outage_planes": bad}
            )
    with pytest.raises(scenarios.ScenarioError, match="outage_plane_start"):
        scenarios.build_scenario(
            "S6_outage_resilience", seed=11, **{**kwargs, "outage_plane_start": -1}
        )
    with pytest.raises(scenarios.ScenarioError, match="outage window"):
        scenarios.build_scenario(
            "S6_outage_resilience",
            seed=11,
            **{**kwargs, "outage_start_s": 3.0, "outage_end_s": 2.0},
        )


def test_plane_outage_uses_raan_buckets_on_synthetic_tle(tmp_path, monkeypatch):
    tle_path, ephemeris, _topology, calls = _synthetic_tier3(
        tmp_path, monkeypatch, n_planes=72, per_plane=2, inclination_deg=51.9
    )
    bundle = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier3_tle",
        seed=5,
        duration_s=4.0,
        warmup_s=1.0,
        load_mbps=1.0,
        tle_path=tle_path,
        outage_profile="plane_outage",
        outage_planes=3,
    )
    assert calls["load"][0] == str(tle_path)
    assert bundle.ephemeris is ephemeris
    assert bundle.metadata["plane_grouping_method"] == "ephemeris_raan_rxv_circular_gaps"
    assert bundle.metadata["total_planes"] == 72
    assert bundle.metadata["selected_planes"] == [0, 1, 2]
    assert bundle.metadata["selected_node_count"] == 6
    assert {row.target_id for row in bundle.outages} == set(range(6))
    assert all(row.kind == "node" for row in bundle.outages)

    wrapped = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier3_tle",
        seed=5,
        duration_s=4.0,
        warmup_s=1.0,
        load_mbps=1.0,
        tle_path=tle_path,
        outage_profile="plane_outage",
        outage_planes=3,
        outage_plane_start=71,
    )
    assert wrapped.metadata["selected_planes"] == [71, 0, 1]
    assert {row.target_id for row in wrapped.outages} == {0, 1, 2, 3, 142, 143}


def test_asymmetric_isl_fade_is_deterministic_and_strictly_unidirectional():
    kwargs = dict(
        scale="tier1_66",
        duration_s=4.0,
        warmup_s=1.0,
        load_mbps=1.0,
        outage_profile="asymmetric_isl_fade",
        asym_fraction=0.25,
        asym_min_scale=0.25,
    )
    bundle = scenarios.build_scenario("S6_outage_resilience", seed=17, **kwargs)
    assert bundle.metadata["arm"] == "asymmetric_isl_fade"
    assert bundle.arm_names == ("asymmetric_isl_fade", "no_outage")
    assert bundle.outages
    assert all(
        row.kind == "isl" and row.rate_scale == 0.25 for row in bundle.outages
    )
    runtime = scenarios._runtime_for_scale(
        "tier1_66",
        tle_path=None,
        start_utc=None,
        ephemeris_dt_s=1.0,
        ephemeris_max_neighbors=4,
        ephemeris_max_isl_km=6000.0,
        duration_hint_s=4.0,
    )
    edges = scenarios._topology_edges(runtime, "grid_4isl")
    reverse_of = {}
    for source, source_direction, peer, peer_direction in edges:
        reverse_of[4 * source + source_direction] = 4 * peer + peer_direction
        reverse_of[4 * peer + peer_direction] = 4 * source + source_direction
    targets = {row.target_id for row in bundle.outages}
    assert len(targets) == bundle.metadata["degraded_directed_isl_count"]
    assert len(targets) == int(round(0.25 * bundle.metadata["directed_isl_count"]))
    assert bundle.metadata["directed_isl_count"] == 2 * len(edges)
    assert bundle.metadata["degraded_undirected_pair_count"] == len(targets)
    assert "directed ISL resource index = 4 * satellite_id + direction_slot" in (
        bundle.metadata["outage_target_semantics"]
    )
    for target in targets:
        assert target in reverse_of
        assert reverse_of[target] not in targets

    repeated = scenarios.build_scenario("S6_outage_resilience", seed=17, **kwargs)
    assert repeated.outages == bundle.outages
    changed = scenarios.build_scenario("S6_outage_resilience", seed=18, **kwargs)
    assert {row.target_id for row in changed.outages} != targets

    for bad_fraction in (0.51, 0.8, -0.1):
        with pytest.raises(scenarios.ScenarioError, match="asym_fraction"):
            scenarios.build_scenario(
                "S6_outage_resilience",
                seed=17,
                **{**kwargs, "asym_fraction": bad_fraction},
            )
    for bad_scale in (0.0, 0.04, 0.96, 1.0):
        with pytest.raises(scenarios.ScenarioError, match="asym_min_scale"):
            scenarios.build_scenario(
                "S6_outage_resilience",
                seed=17,
                **{**kwargs, "asym_min_scale": bad_scale},
            )

    zero = scenarios.build_scenario(
        "S6_outage_resilience", seed=17, **{**kwargs, "asym_fraction": 0.0}
    )
    assert zero.outages == ()
    assert zero.metadata["degraded_directed_isl_count"] == 0


def test_asymmetric_isl_fade_strict_on_synthetic_tle_directed_slots(
    tmp_path, monkeypatch
):
    tle_path, _ephemeris, topology, _calls = _synthetic_tier3(
        tmp_path, monkeypatch, n_planes=4, per_plane=2, inclination_deg=51.9
    )
    bundle = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier3_tle",
        seed=23,
        duration_s=4.0,
        warmup_s=1.0,
        load_mbps=1.0,
        tle_path=tle_path,
        outage_profile="asymmetric_isl_fade",
        asym_fraction=0.25,
        asym_min_scale=0.25,
    )
    runtime = scenarios._SpaceRuntime(
        "tier3_tle",
        topology.satellites,
        topology.satellites,
        550.0,
        51.9,
        bundle.ephemeris,
        topology,
    )
    edges = scenarios._topology_edges(runtime, "grid_4isl")
    reverse_of = {}
    for source, source_direction, peer, peer_direction in edges:
        reverse_of[4 * source + source_direction] = 4 * peer + peer_direction
        reverse_of[4 * peer + peer_direction] = 4 * source + source_direction
    targets = {row.target_id for row in bundle.outages}
    assert targets
    assert len(targets) == int(round(0.25 * 2 * len(edges)))
    for target in targets:
        assert target in reverse_of
        assert reverse_of[target] not in targets
    assert bundle.metadata["outage_target_semantics"].startswith(
        "directed ISL resource index"
    )


def test_kuiper_1156_scale_builds_s1_s6_and_passes_validate_and_preflight():
    runtime = scenarios._runtime_for_scale(
        "tier2p5_kuiper1156",
        tle_path=None,
        start_utc=None,
        ephemeris_dt_s=1.0,
        ephemeris_max_neighbors=4,
        ephemeris_max_isl_km=5000.0,
        duration_hint_s=18.0,
    )
    assert (
        runtime.satellites,
        runtime.planes,
        runtime.altitude_km,
        runtime.inclination_deg,
    ) == (1156, 34, 630.0, 51.9)

    s1 = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier2p5_kuiper1156",
        seed=7,
        duration_s=0.2,
        load_mbps=10.0,
        corridor_pairs=[("new-york", "london")],
    )
    orbit = s1.config["orbit"]
    assert orbit["satellites"] == 1156
    assert orbit["planes"] == 34
    assert orbit["altitude_km"] == pytest.approx(630.0)
    assert orbit["inclination_deg"] == pytest.approx(51.9)
    assert orbit["min_elevation_deg"] == pytest.approx(25.0)
    assert "phasing_f" not in orbit
    radius = 6371.0 + 630.0
    period = math.tau * math.sqrt(radius**3 / 398600.4418)
    for step, sat in ((0, 34), (1, 72)):
        plane, slot = divmod(sat, 34)
        phase = math.tau * (slot / 34 + plane / 1156 + step / period)
        expected_z = radius * math.sin(math.radians(51.9)) * math.sin(phase)
        assert s1.ephemeris.ecef_km[step, sat, 2] == pytest.approx(expected_z)
    assert scenarios._topology_slots(runtime, "grid_4isl")[34] == (35, 67, 68, 0)
    assert config_api.validate_config(s1.config) == s1.config

    s6 = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier2p5_kuiper1156",
        seed=7,
        duration_s=4.0,
        warmup_s=1.0,
        load_mbps=5.0,
        outage_profile="plane_outage",
        outage_planes=3,
    )
    assert s6.config["orbit"]["min_elevation_deg"] == pytest.approx(25.0)
    assert s6.metadata["phasing_f"] == 1
    assert s6.metadata["selected_plane_count"] == 3
    assert s6.metadata["selected_node_count"] == 3 * (1156 // 34)
    assert s6.outages
    assert config_api.validate_config(s6.config) == s6.config

    capacity = scenarios.build_capacity_snapshot(
        "S1_gravity_corridor",
        "tier2p5_kuiper1156",
        seed=7,
        pairs=[("new-york", "london")],
    )
    assert capacity.metadata["scale"] == "tier2p5_kuiper1156"
    assert capacity.metadata["satellites"] == 1156
    assert capacity.metadata["planes"] == 34
    late = expansion.build_capacity_snapshot("N4_kuiper_1156_shell", snapshot_s=10.5)
    positions = runtime.ephemeris.ecef_km[10:12].mean(axis=0)
    for city, anchor in late.metadata["uplink_anchor_by_city"].items():
        elevation = _sin_elevation(positions, city)
        assert anchor == np.argmax(elevation)
        assert late.metadata["visible_satellites_by_city"][city] == np.flatnonzero(
            elevation > math.sin(math.radians(25))
        ).tolist()
    job = runner.parse_plan(_analytic_plan(expansion.cases()["N4_kuiper_1156_shell"])).jobs[0]
    assert pool._resource(job, job.scale) == (1156, 1800000)

    for case in expansion.cases().values():
        plan = runner.parse_plan(_analytic_plan(case))
        environments = design.preflight(plan)
        environment = environments["base"]
        assert environment["scale"] == case["scale"]
        assert environment["packets"] < 5_000_000
        assert environment["packets"] > 0


def test_s8_tcp_corridor_replay_accepts_v4_overrides_on_tier3(tmp_path, monkeypatch):
    tle_path, _ephemeris, _topology, _calls = _synthetic_tier3(
        tmp_path, monkeypatch, n_planes=4, per_plane=2, inclination_deg=51.9
    )
    case = expansion.cases()["N6_tcp_reorder_probe"]
    overrides = deepcopy(case["overrides"])
    overrides["duration_s"] = 0.5
    overrides["warmup_s"] = 0.0
    overrides["load_mbps"] = 10.0
    bundle = scenarios.build_scenario(
        "S8_tcp_corridor_replay",
        scale="tier3_tle",
        seed=7,
        tle_path=tle_path,
        **{k: v for k, v in overrides.items() if k != "tle_path"},
    )
    assert bundle.config["links"]["isl"]["constant_bps"] == 100_000_000
    assert bundle.config["links"]["uplink"]["constant_bps"] == 500_000_000
    assert bundle.config["links"]["downlink"]["constant_bps"] == 500_000_000
    assert bundle.config["control"]["vis_k"] == 2
    assert bundle.metadata["probe_flows"] == 8
    assert bundle.metadata["flow_assignment"] == "independent_poisson"
    assert bundle.metadata["flows_per_pair"] == 4
    assert bundle.arrivals
    flow_ids = {row.flow_id for row in bundle.arrivals}
    assert flow_ids <= set(range(8 * 4))
    probe_ids = bundle.metadata["probe_flow_ids"]
    assert len(set(probe_ids)) == len(probe_ids) == bundle.metadata["probe_flows"] == 8
    assert set(probe_ids) <= flow_ids
    assert "reordering_rate" in bundle.metadata["reordering_and_path_switch_metrics"]
    assert "path_switch_rate" in bundle.metadata["reordering_and_path_switch_metrics"]

    # Existing default S8 behavior remains unchanged.
    default = scenarios.build_scenario(
        "S8_tcp_corridor_replay", duration_s=0.20, load_mbps=1.0, probe_flows=2
    )
    assert default.metadata["probe_flow_ids"] == [0, 1]
    assert default.config["links"]["isl"]["constant_bps"] == 200_000_000
    assert default.config["links"]["uplink"]["constant_bps"] == 100_000_000
    assert default.config["control"]["vis_k"] == 2

    for bad in (0.0, 1001.0):
        with pytest.raises(scenarios.ScenarioError):
            scenarios.build_scenario(
                "S8_tcp_corridor_replay",
                duration_s=0.10,
                load_mbps=1.0,
                probe_flows=2,
                isl_mbps=bad,
            )


def test_existing_s6_profiles_and_legacy_arms_unchanged():
    assert scenarios._S6_OUTAGE_PROFILES[:4] == (
        "default",
        "isl_flicker",
        "rain_fade",
        "rain_fade_combined",
    )
    common = dict(
        scale="tier1_66",
        seed=19,
        duration_s=4.0,
        warmup_s=1.0,
        load_mbps=1.0,
        failure_rate_per_s=2.0,
        random_target_count=4,
        node_fraction=0.15,
    )
    legacy = scenarios.build_scenario("S6_outage_resilience", **common)
    assert legacy.arm_names == ("markov_random", "regional_damage", "no_outage")
    flicker = scenarios.build_scenario(
        "S6_outage_resilience", outage_profile="isl_flicker", **common
    )
    assert flicker.arm_names == ("isl_flicker", "no_outage")
    assert all(row.kind == "isl" for row in flicker.outages)
    with pytest.raises(scenarios.ScenarioError, match="outage_profile"):
        scenarios.build_scenario(
            "S6_outage_resilience", outage_profile="unknown_profile", **common
        )
    # gravity_alpha=0 is now accepted uniformly for S1/S6 equal-weight mixes.
    uniform = scenarios.build_scenario(
        "S1_gravity_corridor",
        seed=19,
        duration_s=0.2,
        load_mbps=5.0,
        gravity_alpha=0.0,
        use_tide=False,
        corridor_pairs=[("new-york", "london"), ("new-york", "tokyo")],
    )
    assert uniform.arrivals
    assert uniform.metadata["gravity_alpha"] == 0.0
    assert uniform.metadata["local_tide"] == "disabled"


@pytest.mark.parametrize("cid", ["N1_orbital_plane_wall", "N5_asymmetric_isl_fade"])
@pytest.mark.parametrize("start,end", [(17, 10), (1, 19), (17, None)])
def test_declared_outage_window(cid, start, end):
    raw = deepcopy(expansion._validated_raw())
    raw["cases"][cid]["overrides"].update(outage_start_s=start, outage_end_s=end)
    with pytest.raises(ValueError, match="outage window"):
        expansion._validate(raw)


def test_circular_raan_keeps_zero_straddling_plane_intact(tmp_path, monkeypatch):
    path, _, _, _ = _synthetic_tier3(
        tmp_path, monkeypatch, n_planes=72, per_plane=22, inclination_deg=53, straddle=True,
    )
    bundle = scenarios.build_scenario(
        "S6_outage_resilience", scale="tier3_tle", seed=7, tle_path=path,
        duration_s=4.0, warmup_s=1.0, load_mbps=1.0, outage_profile="plane_outage",
        outage_plane_start=71, outage_planes=3,
    )
    chosen = {row.target_id for row in bundle.outages}
    assert len(chosen) == 66
    assert {sat // 22 for sat in chosen} == {0, 1, 2}
    assert bundle.metadata["selected_planes"] == [71, 0, 1]


def _sin_elevation(positions, city):
    site = scenarios._CITY_BY_ID[city]
    lat, lon = math.radians(site.lat_deg), math.radians(site.lon_deg)
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    delta = positions - 6371.0 * up
    return (delta @ up) / np.linalg.norm(delta, axis=1)


@pytest.mark.parametrize("cid", ["N2_emergency_incast", "N3_antipodal_short_mix"])
def test_uniform_capacity_calibration(cid, tmp_path, monkeypatch):
    path, _, _, _ = _synthetic_tier3(
        tmp_path, monkeypatch, n_planes=4, per_plane=2, inclination_deg=53,
    )
    monkeypatch.setattr(benchmark_v4, "tle_1584_input", lambda: str(path))
    case = expansion.cases()[cid]
    snapshot = expansion.build_capacity_snapshot(cid)
    weights = snapshot.metadata["offered_share_by_od"]
    assert all(w == pytest.approx(1 / len(weights)) for w in weights.values())
    if cid == "N2_emergency_incast":
        assert sum(w for od, w in weights.items() if od.endswith("->london")) == pytest.approx(0.5)
        default = scenarios.build_capacity_snapshot(
            case["scenario"], case["scale"], pairs=case["overrides"]["corridor_pairs"],
            gravity_alpha=0, tle_path=path,
        )
        assert default.metadata["offered_share_by_od"] != weights


@pytest.fixture(scope="module")
def real_tle():
    if not os.environ.get("LEO_TLE_1584_PATH"):
        pytest.skip("set LEO_TLE_1584_PATH to exercise the frozen Starlink shell")
    return benchmark_v4.tle_1584_input()


@pytest.mark.parametrize("cid", ["N2_emergency_incast", "N3_antipodal_short_mix"])
def test_real_tle_endpoint_coverage_and_isl_forwarding(real_tle, cid):
    case = expansion.cases()[cid]
    ov = case["overrides"]
    samples = scenarios.load_tle_ephemeris(
        real_tle, start_utc=scenarios._parse_start_utc(ov["start_utc"]),
        duration_s=ov["duration_s"], dt_s=ov["ephemeris_dt_s"],
    )
    snap = expansion.build_capacity_snapshot(cid, snapshot_s=10)
    adjacency = {}
    for link in snap.links:
        adjacency.setdefault(link.tail, []).append((link.link_id, link.head))
    for demand in snap.commodities:
        path = _bfs_shortest_path(adjacency, demand.source, demand.target)
        assert path and any(link.startswith("isl:") for link in path), demand.commodity_id
    limit = math.sin(math.radians(case["config_overrides"]["orbit"].get("min_elevation_deg", 10)))
    pairs = ov["corridor_pairs"]
    cities = {city for pair in pairs for city in pair}
    for tick in range(361):
        step, frac = divmod(tick, 20)
        xyz = samples.ecef_km[step]
        if frac:
            xyz = xyz + (frac / 20) * (samples.ecef_km[step + 1] - xyz)
        elevations = {city: _sin_elevation(xyz, city) for city in cities}
        for city, values in elevations.items():
            assert values.max() > limit, (tick, city)
            if tick == 200:
                assert snap.metadata["visible_satellites_by_city"][city] == np.flatnonzero(
                    values > limit
                ).tolist()
        if cid == "N2_emergency_incast":
            for hub in ("london", "tokyo"):
                assert 1 <= np.count_nonzero(elevations[hub] > limit) <= 2
        for src, dst in pairs:
            anchor = np.argmax(elevations[src])
            assert elevations[dst][anchor] <= limit, (tick, src, dst)


def test_real_tle_plane_boundaries_and_asymmetry(real_tle):
    for cid in ("N1_orbital_plane_wall", "N5_asymmetric_isl_fade"):
        case = expansion.cases()[cid]
        ov = dict(case["overrides"], tle_path=real_tle, load_mbps=1.0)
        bundle = scenarios.build_scenario(case["scenario"], seed=7, scale=case["scale"], **ov)
        targets = {row.target_id for row in bundle.outages}
        if cid == "N1_orbital_plane_wall":
            a, b = bundle.ephemeris.ecef_km[:2]
            r = (a + b) / 2
            h = np.cross(r, b - a + np.cross([0, 0, 7.2921159e-5], r))
            angles = np.arctan2(h[:, 0], -h[:, 1]) % math.tau
            order = angles.argsort()
            gaps = np.diff(angles[order], append=angles[order[0]] + math.tau)
            mask = np.isin(order, list(targets))
            boundaries = np.flatnonzero(mask != np.roll(mask, -1))
            assert len(boundaries) == 2
            assert min(gaps[boundaries]) >= np.sort(gaps)[-72]
            assert sum(mask[np.argsort(gaps)[-72:]]) == 3
        else:
            slots = bundle.topology.to_slot_adjacency()
            count = sum(peer is not None for row in slots for peer in row)
            assert len(targets) == len(bundle.outages) == round(ov["asym_fraction"] * count)
            for target in targets:
                sat, direction = divmod(target, 4)
                peer = slots[sat][direction]
                assert peer is not None
                assert 4 * peer + slots[peer].index(sat) not in targets


@pytest.mark.parametrize("flows_per_pair", [1, 4])
def test_s8_rejects_unrepresented_corridors(flows_per_pair):
    with pytest.raises(scenarios.ScenarioError, match="probe corridors"):
        scenarios.build_scenario(
            "S8_tcp_corridor_replay", seed=7, duration_s=0.1, load_mbps=1.0,
            probe_flows=8, flows_per_pair=flows_per_pair, flow_assignment="independent_poisson",
        )


@pytest.mark.parametrize("defect", ["missing", "duplicate", "reciprocal", "invalid", "wrong_count"])
def test_n5_rejects_bad_generated_targets(tmp_path, monkeypatch, defect):
    path, _, topology, _ = _synthetic_tier3(
        tmp_path, monkeypatch, n_planes=4, per_plane=2, inclination_deg=53,
    )
    generate = scenarios._asymmetric_isl_fade_outages

    def corrupted(**kwargs):
        rows, meta = generate(**kwargs)
        if defect == "wrong_count":
            return rows, dict(meta, directed_isl_count=0)
        if defect == "missing":
            return rows[:-1], meta
        target = rows[0].target_id
        if defect == "reciprocal":
            slots = topology.to_slot_adjacency()
            sat, direction = divmod(target, 4)
            peer = slots[sat][direction]
            target = 4 * peer + slots[peer].index(sat)
        if defect == "invalid":
            target = 4 * topology.satellites - 1  # Empty port on the degree-two ring.
        return (*rows[:-1], scenarios.Outage("isl", target, 1.5, 3.0, 0.25)), meta

    monkeypatch.setattr(scenarios, "_asymmetric_isl_fade_outages", corrupted)
    with pytest.raises(scenarios.ScenarioError, match="asymmetric ISL fade"):
        scenarios.build_scenario(
            "S6_outage_resilience", scale="tier3_tle", tle_path=path, seed=7,
            duration_s=4.0, warmup_s=1.0, load_mbps=1.0, outage_start_s=1.5,
            outage_end_s=3.0, outage_profile="asymmetric_isl_fade", asym_fraction=0.25,
        )


def _small_probe_inputs(cache=None):
    case = expansion.cases()["N6_tcp_reorder_probe"]
    case["scale"] = "tier1_66"
    for key in expansion._TIER3_FIELDS:
        case["overrides"].pop(key)
    case["overrides"].update(duration_s=0.5, warmup_s=0.0, load_mbps=10.0)
    case["config_overrides"]["routing"] = "shortest_hop"
    job = runner.parse_plan(_analytic_plan(case)).jobs[0]
    bundle, config, material = evaluation_inputs.frozen_inputs(
        runner, job, 7, scenarios, "a" * 40, cache,
    )
    if cache is not None:
        _, config, cached = evaluation_inputs.frozen_inputs(
            runner, job, 7, scenarios, "a" * 40, cache,
        )
        assert isinstance(cached["arrivals"], evaluation_inputs.Packed)
        assert runner._input_sha256(material) == runner._input_sha256(cached)
        material = cached
    return bundle, config, material, runner._arrival_count_and_bits(material["arrivals"])


@pytest.mark.parametrize("frozen", [False, True])
def test_s8_registers_and_collects_on_bound_simulation(tmp_path, monkeypatch, frozen):
    bundle, config, material, (count, bits) = _small_probe_inputs(tmp_path if frozen else None)
    ids = bundle.metadata["probe_flow_ids"]
    assert len(set(ids)) == len(ids) == 8
    events = []

    class Simulation:
        def set_probe_flows(self, selected):
            assert selected == ids
            events.append("register")

        def run_until(self, duration):
            assert duration == 0.5
            events.append("run")

        def finalize(self):
            events.append("finalize")
            return dict(transitions=0, training_batches=0, ledger=dict(
                packets=[count], bits=[bits], emitted_packets=count, emitted_bits=bits,
            ))

        def probe_trace(self):
            events.append("trace")
            return [
                SimpleNamespace(flow_id=i, flow_sequence=0, emit_time_s=0.01,
                                fate="delivered", one_way_delay_s=0.1, reordered=False)
                for i in ids
            ]

    def bind(cfg):
        assert cfg["max_hops"] == 64
        assert cfg["control"]["local_telemetry_mode"] == "snapshot"
        assert cfg["control"]["ttl_s"] == 2.0
        return SimpleNamespace(normalized=cfg)

    monkeypatch.setattr(policy, "_as_bound", bind)
    sim = Simulation()
    if frozen:
        config["learning"]["mode"] = "frozen"
        checkpoint = tmp_path / "model.pt"
        checkpoint.write_bytes(b"test")

        def run(**kwargs):
            sim.run_until(config["duration_s"])
            return sim.finalize()

        trainer = SimpleNamespace(load_checkpoint=lambda path: events.append("load"))
        monkeypatch.setattr(policy, "TrainingRunner", lambda *a, **kw: SimpleNamespace(
            simulation=sim, trainer=trainer, run=run,
        ))
        summary = runner._run_frozen_policy(
            runner_api=policy, bundle=bundle, config=config, material=material,
            input_counts=(count, bits), checkpoint_dir=tmp_path, checkpoint_role="best",
            checkpoint_record=dict(path=checkpoint.name, bytes=4, sha256=runner._sha256_file(checkpoint)),
        ).summary
    else:
        monkeypatch.setattr(policy, "create_simulation", lambda *a, **kw: sim)
        summary = runner._run_analytic(
            config, bundle, material, cohort="v3_shortest_hop", runner_api=policy,
            input_packet_count=count, input_bit_sum=bits,
        )["summary"]
    assert events == (["load"] if frozen else []) + ["register", "run", "finalize", "trace"]
    trace = summary["probe_trace"]
    assert trace["flow_ids"] == ids
    assert trace["row_count"] == trace["delivered"] == 8
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(trace))
    assert {row.flow_id for row in scenarios.load_native_probe_trace(path)} == set(ids)


def test_native_s8_collects_all_probe_packets():
    pytest.importorskip("_leo_core")
    bundle, config, material, (count, bits) = _small_probe_inputs()
    run = runner._run_analytic(
        config, bundle, material, cohort="v3_shortest_hop", runner_api=policy,
        input_packet_count=count, input_bit_sum=bits,
    )
    trace = run["summary"]["probe_trace"]
    ids = set(bundle.metadata["probe_flow_ids"])
    assert len(ids) == 8
    assert {row["flow_id"] for row in trace["rows"]} == ids
    assert trace["row_count"] == sum(a.flow_id in ids for a in bundle.arrivals)


def test_native_kuiper_uses_walker_grid_and_no_probes():
    pytest.importorskip("_leo_core")
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor", scale="tier2p5_kuiper1156", seed=7,
        duration_s=0.2, load_mbps=1.0, corridor_pairs=[("new-york", "london")],
    )
    assert bundle.ephemeris is not None and bundle.topology is None
    material = runner._bundle_material(bundle, bundle.config)
    assert "probe_flow_ids" not in material
    count, bits = runner._arrival_count_and_bits(material["arrivals"])
    run = runner._run_analytic(
        bundle.config, bundle, material, cohort="v3_shortest_delay", runner_api=policy,
        input_packet_count=count, input_bit_sum=bits,
    )
    assert run["conservation"]["ok"]
    assert "probe_trace" not in run["summary"]
