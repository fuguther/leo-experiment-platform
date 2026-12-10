"""Candidate tests for V2-G: S1-S8, Tier-3 ephemeris, and Linux TCP harness."""
from __future__ import annotations

import copy
import importlib
import json
import math
import sys
import types
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import leo_fast.config as config_api
import leo_fast.ephemeris as ephemeris_mod
import leo_fast.runner as runner
import leo_fast.scenarios as scenarios
import leo_fast.tcp_replay_linux as tcp_replay


@pytest.mark.parametrize("name", ["S9_hotspot_shift_overflow", "S10_solar_rain_lfa"])
def test_external_ephemeris_uses_the_scenario_stop_time(name, monkeypatch):
    class ReachedEphemerisLoader(Exception):
        pass

    durations = []

    def probe_runtime(scale, *, duration_hint_s, **kwargs):
        durations.append(duration_hint_s)
        raise ReachedEphemerisLoader

    monkeypatch.setattr(scenarios, "_runtime_for_scale", probe_runtime)
    for overrides in ({}, {"duration_s": 75.0}):
        with pytest.raises(ReachedEphemerisLoader):
            scenarios.build_scenario(name, scale="tier3_real_tle", **overrides)
    assert durations == [60.0, 75.0]


def _native_core():
    """Return the production extension or fail; native evidence must not skip."""

    try:
        core = importlib.import_module("_leo_core")
    except ImportError as exc:
        raise AssertionError(
            "_leo_core is required for native scenario behavior tests; set PYTHONPATH"
        ) from exc
    missing = [name for name in ("Simulation", "TopologyKind", "Vec3", "EphemerisTable") if not hasattr(core, name)]
    if missing:
        raise AssertionError(f"_leo_core lacks required native symbols: {missing}")
    return core


def _run_bundle(bundle):
    simulation = runner.create_simulation(
        bundle.config,
        bundle.cells,
        [row.as_mapping() for row in bundle.arrivals],
        [row.as_mapping() for row in bundle.outages],
    )
    simulation.run_until(bundle.config["duration_s"])
    summary = simulation.finalize()
    ledger = summary["ledger"]
    assert ledger["emitted_packets"] == sum(ledger["packets"])
    assert ledger["emitted_bits"] == sum(ledger["bits"])
    return summary


def _mock_cap_net_admin(monkeypatch, *, available: bool = True) -> None:
    monkeypatch.setattr(
        tcp_replay,
        "_cap_net_admin_status",
        lambda: {
            "path": "/proc/self/status",
            "cap_eff_hex": "0000000000001000" if available else "0000000000000000",
            "cap_net_admin_bit": 12,
            "cap_net_admin": available,
        },
    )


def _make_tle(norad: str, raan: float = 10.0) -> tuple[str, str]:
    line1 = f"1 {norad:>5}U 98067A   26001.50000000  .00000000  00000-0  00000-0 0  999"
    line2 = (
        f"2 {norad:>5}  51.6400 {raan:7.4f} 0005000  20.0000 340.0000 "
        "15.5000000012345"
    )
    line1 = line1[:68].ljust(68, " ")
    line2 = line2[:68].ljust(68, " ")
    checksum = lambda line: sum(int(c) if c.isdigit() else 1 if c == "-" else 0 for c in line) % 10
    return line1 + str(checksum(line1)), line2 + str(checksum(line2))


def test_top50_contract_and_external_csv(tmp_path):
    assert len(scenarios.TOP_50_CITIES) == 50
    assert len({city.id for city in scenarios.TOP_50_CITIES}) == 50
    assert all(math.isfinite(city.lat_deg) and -90 <= city.lat_deg <= 90 for city in scenarios.TOP_50_CITIES)
    assert all(math.isfinite(city.lon_deg) and -180 <= city.lon_deg <= 180 for city in scenarios.TOP_50_CITIES)
    assert all(math.isfinite(city.population_millions) and city.population_millions > 0 for city in scenarios.TOP_50_CITIES)
    assert all(math.isfinite(city.utc_offset_h) and -14 <= city.utc_offset_h <= 14 for city in scenarios.TOP_50_CITIES)
    path = tmp_path / "cities.csv"
    path.write_text(
        "id,name,lat_deg,lon_deg,population_millions,region,utc_offset_h\n"
        "a,Alpha,1.0,2.0,3.0,test,0.0\n"
        "b,Beta,-1.0,-2.0,4.0,test,1.0\n",
        encoding="utf-8",
    )
    loaded = scenarios.load_cities_csv(path)
    assert [city.id for city in loaded] == ["a", "b"]
    with pytest.raises(scenarios.ScenarioError, match="finite"):
        scenarios._validate_common(
            name="S1_gravity_corridor",
            scale="tier1_66",
            seed=7,
            duration_s=1.0,
            packet_bits=1,
            api=None,
            cities=(
                scenarios.City("a", "Alpha", 1.0, 2.0, math.nan, "test", 0.0),
                scenarios.City("b", "Beta", -1.0, -2.0, 4.0, "test", 1.0),
            ),
        )


def test_strict_public_numeric_boundaries():
    base = dict(duration_s=0.10, load_mbps=1.0, corridor_pairs=[("new-york", "london")])
    for packet_bits in (0, -1, 1.5, True, "1200", math.nan, math.inf):
        with pytest.raises(scenarios.ScenarioError, match="packet_bits"):
            scenarios.build_scenario("S1_gravity_corridor", packet_bits=packet_bits, **base)
    for duration_s in (0, -1, True, "0.1", math.nan, math.inf):
        with pytest.raises(scenarios.ScenarioError, match="duration_s"):
            scenarios.build_scenario("S1_gravity_corridor", duration_s=duration_s, load_mbps=1.0)
    for bad_rate in (0, 1001, True, "100", math.nan, math.inf):
        with pytest.raises(scenarios.ScenarioError, match="isl_mbps|access_mbps"):
            scenarios.build_scenario(
                "S1_gravity_corridor",
                duration_s=0.1,
                load_mbps=1.0,
                isl_mbps=bad_rate,
            )
    with pytest.raises(scenarios.ScenarioError, match="access_mbps"):
        scenarios.build_scenario(
            "S1_gravity_corridor", duration_s=0.1, load_mbps=1.0, access_mbps=19
        )
    with pytest.raises(scenarios.ScenarioError, match="corridor_pairs|at least one"):
        scenarios.build_scenario("S1_gravity_corridor", duration_s=0.1, load_mbps=1.0, corridor_pairs=[])
    with pytest.raises(scenarios.ScenarioError, match="hotspot_cells"):
        scenarios.build_scenario(
            "S3_regional_surge",
            duration_s=1.0,
            load_mbps=1.0,
            surge_start_s=0.1,
            surge_end_s=0.6,
            hotspot_cells=[],
        )


def test_s1_interleaves_flowlets_without_changing_ingress():
    kwargs = dict(
        seed=101, duration_s=0.2, load_mbps=100.0,
        corridor_pairs=[("new-york", "london")],
    )
    original = scenarios.build_scenario("S1_gravity_corridor", **kwargs)
    shuffled = scenarios.build_scenario(
        "S1_gravity_corridor", **kwargs, flows_per_corridor=96, packets_per_flowlet=6
    )
    assert len(original.arrivals) == len(shuffled.arrivals)
    for index, (before, after) in enumerate(zip(original.arrivals, shuffled.arrivals, strict=True)):
        assert (before.emit_time_s, before.src_cell, before.dst_cell, before.bits) == (
            after.emit_time_s, after.src_cell, after.dst_cell, after.bits
        )
        assert after.flow_id == index // 6 % 96
    first = [row.emit_time_s for row in shuffled.arrivals if row.flow_id == 0]
    assert max(b - a for a, b in zip(first, first[1:])) > 0.02

    paired = scenarios.build_scenario("S1_gravity_corridor", **kwargs, flows_per_pair=64)
    assert len(paired.arrivals) == len(original.arrivals)
    for index, (before, after) in enumerate(zip(original.arrivals, paired.arrivals, strict=True)):
        assert (before.emit_time_s, before.src_cell, before.dst_cell, before.bits) == (
            after.emit_time_s, after.src_cell, after.dst_cell, after.bits
        )
        assert after.flow_id == index % 64
    with pytest.raises(scenarios.ScenarioError, match="flows_per_pair"):
        scenarios.build_scenario(
            "S1_gravity_corridor", **kwargs, flows_per_pair=64, flows_per_corridor=96
        )


def test_unknown_override_and_real_config_api():
    with pytest.raises(scenarios.ScenarioError, match="unknown overrides"):
        scenarios.build_scenario(
            "S1_gravity_corridor",
            duration_s=0.2,
            typo_load=1,
        )
    assert scenarios.REQUIRED_CONFIG_API == (
        "bdp_buffer_bits",
        "validate_config",
        "load_config",
        "convert_cells",
        "convert_arrivals",
        "convert_outages",
    )
    assert all(hasattr(config_api, name) for name in scenarios.REQUIRED_CONFIG_API)
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        duration_s=0.20,
        load_mbps=5.0,
        corridor_pairs=[("new-york", "london")],
        control_vis_k=3,
    )
    assert bundle.config["control"]["vis_k"] == 3
    assert bundle.metadata["control_vis_k"] == 3
    normalized = config_api.load_config(bundle.config, bind=False)
    assert normalized == bundle.config


def test_every_scenario_is_reproducible_for_equal_seed():
    calls = {
        "S1_gravity_corridor": {
            "duration_s": 0.10,
            "load_mbps": 5.0,
            "corridor_pairs": [("new-york", "london")],
        },
        "S2_microburst_aqm": {"duration_s": 0.10},
        "S3_regional_surge": {
            "duration_s": 0.50,
            "load_mbps": 1.0,
            "surge_start_s": 0.05,
            "surge_end_s": 0.30,
        },
        "S4_aoi_oscillation": {"duration_s": 0.10, "load_mbps": 1.0},
        "S5_reconfig_3isl": {"duration_s": 0.10, "load_mbps": 1.0},
        "S6_outage_resilience": {
            "duration_s": 2.0,
            "load_mbps": 1.0,
            "failure_rate_per_s": 2.0,
            "random_target_count": 2,
        },
        "S7_onboard_compute": {"duration_s": 0.05, "load_mbps": 0.1},
        "S8_tcp_corridor_replay": {
            "duration_s": 0.10,
            "load_mbps": 0.5,
            "probe_flows": 2,
        },
    }
    for name, kwargs in calls.items():
        first = scenarios.build_scenario(name, seed=19, **kwargs)
        second = scenarios.build_scenario(name, seed=19, **kwargs)
        assert first.data_digest() == second.data_digest(), name
        changed = scenarios.build_scenario(name, seed=20, **kwargs)
        assert changed.data_digest() != first.data_digest(), name


def test_all_scenarios_accept_validated_common_warmup_and_reject_overrides():
    calls = {
        "S1_gravity_corridor": {
            "duration_s": 0.10,
            "load_mbps": 5.0,
            "corridor_pairs": [("new-york", "london")],
        },
        "S2_microburst_aqm": {"duration_s": 0.10},
        "S3_regional_surge": {
            "duration_s": 0.50,
            "load_mbps": 1.0,
            "surge_start_s": 0.05,
            "surge_end_s": 0.30,
        },
        "S4_aoi_oscillation": {"duration_s": 0.10, "load_mbps": 1.0},
        "S5_reconfig_3isl": {"duration_s": 0.10, "load_mbps": 1.0},
        "S6_outage_resilience": {
            "duration_s": 0.50,
            "load_mbps": 1.0,
            "failure_rate_per_s": 1.0,
            "random_target_count": 2,
        },
        "S7_onboard_compute": {"duration_s": 0.05, "load_mbps": 0.1},
        "S8_tcp_corridor_replay": {
            "duration_s": 0.10,
            "load_mbps": 0.5,
            "probe_flows": 2,
        },
    }
    for name, kwargs in calls.items():
        warmup = float(kwargs["duration_s"]) * 0.10
        bundle = scenarios.build_scenario(name, seed=19, warmup_s=warmup, **kwargs)
        assert bundle.config["warmup_s"] == pytest.approx(warmup)
        assert all(
            variant.config["warmup_s"] == pytest.approx(warmup)
            for variant in bundle.variants
        )
        with pytest.raises(scenarios.ScenarioError, match="warmup_s"):
            scenarios.build_scenario(
                name,
                seed=19,
                warmup_s=float(kwargs["duration_s"]),
                **kwargs,
            )
        with pytest.raises(scenarios.ScenarioError, match="unknown overrides"):
            scenarios.build_scenario(
                name,
                seed=19,
                typo_override=True,
                **kwargs,
            )


def test_variant_axes_share_the_intended_trace_digest():
    s2 = scenarios.build_scenario(
        "S2_microburst_aqm", duration_s=0.20, flow_count=40
    )
    assert len({s2.variant(name).trace_digest() for name in s2.arm_names}) == 1
    s4 = scenarios.build_scenario(
        "S4_aoi_oscillation", duration_s=0.10, load_mbps=1.0
    )
    assert len({s4.variant(name).trace_digest() for name in s4.arm_names}) == 1
    s5 = scenarios.build_scenario(
        "S5_reconfig_3isl", duration_s=0.10, load_mbps=1.0
    )
    assert len({s5.variant(name).trace_digest() for name in s5.arm_names}) == 1
    s7 = scenarios.build_scenario(
        "S7_onboard_compute", duration_s=0.05, load_mbps=0.1
    )
    assert len({s7.variant(name).trace_digest() for name in s7.arm_names}) == 1


def test_data_digest_covers_topology_and_ephemeris_timing():
    base = scenarios.build_scenario(
        "S1_gravity_corridor",
        duration_s=0.10,
        load_mbps=1.0,
        corridor_pairs=[("new-york", "london")],
    )
    topology_a = ephemeris_mod.TopologyData(
        satellites=66,
        edges=((0, 1, 500.0),),
        max_degree=1,
        max_range_km=6000.0,
        metadata={"variant": "a"},
    )
    topology_b = ephemeris_mod.TopologyData(
        satellites=66,
        edges=((0, 2, 700.0),),
        max_degree=1,
        max_range_km=6000.0,
        metadata={"variant": "b"},
    )
    topology_bundle_a = replace(base, topology=topology_a)
    topology_bundle_b = replace(base, topology=topology_b)
    assert topology_bundle_a.data_digest() != topology_bundle_b.data_digest()
    assert topology_bundle_a.trace_digest() != topology_bundle_b.trace_digest()

    ecef = np.asarray(
        [
            [[7000.0, 0.0, 0.0], [0.0, 7000.0, 0.0]],
            [[6999.0, 10.0, 0.0], [0.0, 6999.0, 10.0]],
        ],
        dtype=float,
    )
    ephemeris_a = ephemeris_mod.EphemerisData(
        dt_s=0.1,
        start_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        satellite_ids=("a", "b"),
        ecef_km=ecef,
        source="test",
        frame="ECEF_GMST",
    )
    ephemeris_b = replace(ephemeris_a, dt_s=0.2)
    ephemeris_bundle_a = replace(base, ephemeris=ephemeris_a)
    ephemeris_bundle_b = replace(base, ephemeris=ephemeris_b)
    assert ephemeris_bundle_a.data_digest() != ephemeris_bundle_b.data_digest()
    assert ephemeris_bundle_a.trace_digest() != ephemeris_bundle_b.trace_digest()


def test_s1_m3_fixture_is_an_access_ceiling_comparison():
    kwargs = dict(
        scale="tier1_66",
        seed=7,
        duration_s=12.0,
        warmup_s=2.0,
        load_mbps=140.0,
        corridor_pairs=[("new-york", "london")],
    )
    first = scenarios.build_scenario("S1_gravity_corridor", **kwargs)
    second = scenarios.build_scenario("S1_gravity_corridor", **kwargs)
    assert first.data_digest() == second.data_digest()
    assert first.trace_digest() == second.trace_digest()
    assert len(first.cities) == 50
    assert len(first.arrivals) > 0
    assert len({row.flow_id for row in first.arrivals}) == 1
    assert list(first.arrivals) == sorted(
        first.arrivals,
        key=lambda row: (row.emit_time_s, row.flow_id, row.src_cell, row.dst_cell),
    )
    assert first.metadata["gate_v3"]["single_corridor"] is True
    assert "residual_bp" in first.metadata["gate_v3"]["baseline_arms"]
    assert first.config["links"]["isl"]["constant_bps"] == 100_000_000
    assert first.config["links"]["uplink"]["constant_bps"] == 300_000_000
    assert first.config["links"]["downlink"]["constant_bps"] == 300_000_000
    assert first.config["control"]["vis_k"] == 2
    assert first.metadata["offered_load_mbps"] > first.metadata["capacity_profile"]["isl_mbps"]
    assert first.metadata["gate_v3"]["access_ceiling_condition"] is False
    assert first.metadata["gate_v3"]["isl_ceiling_condition"] is True
    normalized = config_api.load_config(first.config, bind=False)
    assert normalized == first.config
    different = scenarios.build_scenario("S1_gravity_corridor", **{**kwargs, "seed": 8})
    assert different.data_digest() != first.data_digest()


def test_s1_isl_only_candidate_keeps_one_trace_and_control_view():
    common = dict(
        scale="tier1_66",
        seed=7,
        duration_s=12.0,
        warmup_s=2.0,
        load_mbps=140.0,
        corridor_pairs=[("new-york", "london")],
        isl_mbps=100.0,
        access_mbps=200.0,
        control_vis_k=2,
    )
    routings = ("shortest_delay", "composite_spf", "elb", "dbpr", "brace")
    bundles = {
        routing: scenarios.build_scenario(
            "S1_gravity_corridor", routing=routing, **common
        )
        for routing in routings
    }
    reference = bundles["shortest_delay"]
    reference_config = json.loads(json.dumps(reference.config))
    reference_config.pop("routing")
    for routing, bundle in bundles.items():
        assert bundle.trace_digest() == reference.trace_digest()
        assert bundle.arrivals == reference.arrivals
        assert bundle.config["links"]["isl"]["constant_bps"] == 100_000_000
        assert bundle.config["links"]["uplink"]["constant_bps"] == 200_000_000
        assert bundle.config["links"]["downlink"]["constant_bps"] == 200_000_000
        assert bundle.config["control"]["vis_k"] == 2
        config_without_routing = json.loads(json.dumps(bundle.config))
        config_without_routing.pop("routing")
        assert config_without_routing == reference_config, routing
        assert config_api.load_config(bundle.config, bind=False) == bundle.config
    assert reference.metadata["gate_v3"]["isl_only_capacity_profile"] == {
        "isl_mbps": 100.0,
        "access_mbps": 200.0,
    }


def test_s2_paired_drop_tail_and_head_drop_ecn():
    bundle = scenarios.build_scenario(
        "S2_microburst_aqm",
        duration_s=0.20,
        flow_count=40,
    )
    assert bundle.metadata["elephant_flows"] == 8
    assert bundle.metadata["mice_flows"] == 32
    assert bundle.arm_names == (
        "drop_tail_1x",
        "head_drop_ecn_1x",
        "drop_tail_0p5x",
        "head_drop_ecn_0p5x",
        "drop_tail_2x",
        "head_drop_ecn_2x",
    )
    reference_trace = bundle.trace_digest()
    for arm_name in bundle.arm_names:
        arm = bundle.variant(arm_name)
        assert arm.trace_digest() == reference_trace
        assert arm.config["routing_params"]["attempt_isl_admission"] is True
        assert arm.metadata["buffer_bdp_multiplier"] in (0.5, 1.0, 2.0)
        expected_policy = "drop_tail" if arm_name.startswith("drop_tail") else "head_drop"
        assert all(
            arm.config["links"][name]["drop_policy"] == expected_policy
            for name in ("isl", "uplink", "downlink")
        )
    for multiplier, tail_name, head_name in (
        (1.0, "drop_tail_1x", "head_drop_ecn_1x"),
        (0.5, "drop_tail_0p5x", "head_drop_ecn_0p5x"),
    ):
        tail = bundle.variant(tail_name)
        head = bundle.variant(head_name)
        assert tail.metadata["buffer_bdp_multiplier"] == multiplier
        assert head.metadata["buffer_bdp_multiplier"] == multiplier
        for link_name in ("isl", "uplink", "downlink"):
            assert tail.config["links"][link_name]["buffer_bits"] == pytest.approx(
                head.config["links"][link_name]["buffer_bits"], abs=1
            )
        if multiplier == 0.5:
            assert abs(
                head.config["links"]["isl"]["buffer_bits"] * 2
                - bundle.variant("drop_tail_1x").config["links"]["isl"]["buffer_bits"]
            ) <= 1
        assert head.config["links"]["isl"]["ecn_threshold_bits"] > 0
    assert bundle.variant("drop_tail") is bundle
    assert bundle.variant("head_drop_ecn").metadata["arm"] == "head_drop_ecn_0p5x"
    assert len({row.flow_id for row in bundle.arrivals}) <= 40
    for bad_count in (2, 3, 6, 41):
        with pytest.raises(scenarios.ScenarioError, match="divisible by 5|20/80"):
            scenarios.build_scenario("S2_microburst_aqm", duration_s=0.1, flow_count=bad_count)


def test_s3_dual_bottleneck_modes_and_honest_gateway_limit():
    common = dict(
        duration_s=1.0,
        load_mbps=5.0,
        surge_start_s=0.1,
        surge_end_s=0.6,
        surge_multiplier=4.0,
    )
    bundle = scenarios.build_scenario("S3_regional_surge", **common)
    assert bundle.arm_names == ("isl_only", "gsl_coupled")
    assert bundle.metadata["bottleneck"] == "isl_only"
    assert bundle.config["links"]["isl"]["constant_bps"] == 50_000_000
    assert bundle.config["links"]["uplink"]["constant_bps"] == 250_000_000
    gsl = bundle.variant("gsl_coupled")
    assert gsl.config["links"]["isl"]["constant_bps"] == 250_000_000
    assert gsl.config["links"]["downlink"]["constant_bps"] == 50_000_000
    gateway = gsl.config["access"]["shared_gateway"]
    assert set(gateway["destination_cells"]) == {row.dst_cell for row in gsl.arrivals}
    assert len(gateway["destination_cells"]) == 3
    assert gateway["rate_bps"] == 50_000_000
    assert gateway["buffer_bits"] == 1_000_000
    assert "shared_gateway" not in bundle.config["access"]
    assert "shared_gateway_limit_implemented" not in bundle.metadata
    assert gsl.metadata["shared_gateway_limit_implemented"] is True
    assert gsl.metadata["shared_gateway_limit_kind"] == "ground_egress_fifo_after_physical_downlinks"
    assert bundle.config["routing_params"]["attempt_isl_admission"] is True
    assert gsl.config["routing_params"]["attempt_isl_admission"] is True

    isl = scenarios.build_scenario("S3_regional_surge", bottleneck="isl_only", **common)
    assert isl.metadata["bottleneck"] == "isl_only"
    assert isl.variants == ()
    gsl_only = scenarios.build_scenario("S3_regional_surge", bottleneck="gsl_coupled", **common)
    assert gsl_only.metadata["bottleneck"] == "gsl_coupled"
    assert gsl_only.variants == ()
    with pytest.raises(scenarios.ScenarioError, match="bottleneck"):
        scenarios.build_scenario("S3_regional_surge", bottleneck="shared_gateway", **common)


def test_s3_paired_bottlenecks_share_the_entire_arrival_trace():
    bundle = scenarios.build_scenario(
        "S3_regional_surge", duration_s=5.0, load_mbps=4.0, seed=101, paired_traffic=True,
    )
    coupled = bundle.variant("gsl_coupled")
    assert bundle.arrivals
    assert coupled.arrivals == bundle.arrivals
    assert coupled.config["access"]["shared_gateway"] is not None


def test_s3_applies_explicit_link_overrides_to_both_arms():
    bundle = scenarios.build_scenario(
        "S3_regional_surge", duration_s=1.0, load_mbps=5.0,
        isl_mbps=65, access_mbps=1000, paired_traffic=True,
    )
    for arm in (bundle, bundle.variant("gsl_coupled")):
        assert arm.config["links"]["isl"]["constant_bps"] == 65_000_000
        assert arm.config["links"]["uplink"]["constant_bps"] == 1_000_000_000
        assert arm.config["links"]["downlink"]["constant_bps"] == 1_000_000_000
        assert arm.metadata["access_mbps"] == 1000


@pytest.mark.parametrize("override, field", [
    ({"orbit": {"inclination_deg": 97.6}}, "orbit.inclination_deg"),
    ({"orbit": {"min_elevation_deg": -17}}, "orbit.min_elevation_deg"),
    ({"packet_pool_capacity": 2**32}, "packet_pool_capacity"),
])
def test_config_rejects_unsupported_native_values(override, field):
    with pytest.raises(config_api.ConfigError, match=field):
        config_api.validate_config(override)


@pytest.mark.parametrize(("number", "name"), (
    (6, "S6_outage_resilience"), (9, "S9_hotspot_shift_overflow"), (10, "S10_solar_rain_lfa"),
))
def test_disturbance_scenarios_split_flows_without_resampling_traffic(number, name):
    common = {"duration_s": 46.0 if number == 9 else 15.0,
              "warmup_s": 2.0, "load_mbps": 2.0}
    legacy = scenarios.build_scenario(name, **common)
    split = scenarios.build_scenario(name, flows_per_pair=130, **common)
    rated = scenarios.build_scenario(name, isl_mbps=320, access_mbps=370, **common)
    assert rated.config["links"]["isl"]["constant_bps"] == 320_000_000
    assert rated.config["links"]["uplink"]["constant_bps"] == 370_000_000
    assert rated.config["links"]["uplink"]["buffer_bits"] == 7_400_000
    def traffic(rows):
        return sorted((row.emit_time_s, row.src_cell, row.dst_cell, row.bits) for row in rows)
    assert traffic(split.arrivals) == traffic(legacy.arrivals)
    assert len({row.flow_id for row in split.arrivals}) > len({row.flow_id for row in legacy.arrivals})
    assert split.outages == legacy.outages
    if number == 6:
        assert split.variant("no_outage").arrivals == split.variant("regional_damage").arrivals
    elif number == 9:
        flow_ids = [{r.flow_id for r in split.arrivals if lower <= r.emit_time_s < upper}
                    for lower, upper in ((0, 25), (25, 45), (45, 46))]
        assert sum(map(len, flow_ids)) == len(set.union(*flow_ids))
    else:
        flood = split.variant("lfa_flood")
        base = flood.metadata["flood_flow_id_base"]
        assert base > 1000
        assert tuple(row for row in flood.arrivals if row.flow_id < base) == split.arrivals


def test_s3_control_visibility_default_explicit_and_strict_validation():
    common = dict(
        duration_s=1.0,
        load_mbps=5.0,
        surge_start_s=0.1,
        surge_end_s=0.6,
        surge_multiplier=4.0,
    )
    default = scenarios.build_scenario("S3_regional_surge", **common)
    assert default.config["control"]["vis_k"] == 2
    assert default.metadata["control_vis_k"] == 2
    assert default.variant("gsl_coupled").config["control"]["vis_k"] == 2
    assert default.variant("gsl_coupled").metadata["control_vis_k"] == 2

    explicit = scenarios.build_scenario(
        "S3_regional_surge", control_vis_k=6, **common
    )
    assert explicit.config["control"]["vis_k"] == 6
    assert explicit.metadata["control_vis_k"] == 6
    assert explicit.variant("gsl_coupled").config["control"]["vis_k"] == 6
    assert explicit.variant("gsl_coupled").metadata["control_vis_k"] == 6

    for bad in (True, 1.5, 6.0, 0, -1, "6", None, 67, math.nan):
        with pytest.raises(scenarios.ScenarioError, match="control_vis_k"):
            scenarios.build_scenario(
                "S3_regional_surge", control_vis_k=bad, **common
            )


def test_s3_default_surge_uses_the_steady_window():
    bundle = scenarios.build_scenario(
        "S3_regional_surge", duration_s=20.0, warmup_s=10.0, load_mbps=0.1
    )
    for arm in (bundle, bundle.variant("gsl_coupled")):
        assert arm.metadata["surge_start_s"] == 12.0
        assert arm.metadata["surge_end_s"] == 16.0


def test_s3_fractional_surge_changes_arrivals_inside_the_declared_window():
    common = dict(
        duration_s=2.0, load_mbps=1.0, seed=731,
        surge_start_s=0.10, surge_end_s=0.30, bottleneck="isl_only",
    )
    lower = scenarios.build_scenario("S3_regional_surge", surge_multiplier=3.0, **common)
    higher = scenarios.build_scenario("S3_regional_surge", surge_multiplier=5.0, **common)
    lower_count = sum(0.10 <= row.emit_time_s < 0.30 for row in lower.arrivals)
    higher_count = sum(0.10 <= row.emit_time_s < 0.30 for row in higher.arrivals)
    assert higher_count > lower_count > 0


def test_s5_control_visibility_default_explicit_and_strict_validation():
    common = dict(duration_s=15.25, load_mbps=0.10, packet_bits=12000)
    default = scenarios.build_scenario("S5_reconfig_3isl", **common)
    assert default.config["control"]["vis_k"] == 2
    assert default.metadata["control_vis_k"] == 2
    assert default.variant("brick_3isl").config["control"]["vis_k"] == 2
    assert default.variant("brick_3isl").metadata["control_vis_k"] == 2

    explicit = scenarios.build_scenario(
        "S5_reconfig_3isl", control_vis_k=6, **common
    )
    assert explicit.config["control"]["vis_k"] == 6
    assert explicit.metadata["control_vis_k"] == 6
    assert explicit.variant("brick_3isl").config["control"]["vis_k"] == 6
    assert explicit.variant("brick_3isl").metadata["control_vis_k"] == 6

    for bad in (True, 1.5, 6.0, 0, -1, "6", None, 67, math.nan):
        with pytest.raises(scenarios.ScenarioError, match="control_vis_k"):
            scenarios.build_scenario(
                "S5_reconfig_3isl", control_vis_k=bad, **common
            )


def test_s6_control_visibility_default_explicit_and_strict_validation():
    common = dict(
        duration_s=5.0,
        load_mbps=1.0,
        failure_rate_per_s=2.0,
        random_target_count=4,
        node_fraction=0.15,
    )
    default = scenarios.build_scenario("S6_outage_resilience", **common)
    assert default.config["control"]["vis_k"] == 2
    assert default.metadata["control_vis_k"] == 2
    assert default.variant("regional_damage").config["control"]["vis_k"] == 2
    assert default.variant("regional_damage").metadata["control_vis_k"] == 2

    explicit = scenarios.build_scenario(
        "S6_outage_resilience", control_vis_k=6, **common
    )
    assert explicit.config["control"]["vis_k"] == 6
    assert explicit.metadata["control_vis_k"] == 6
    assert explicit.variant("regional_damage").config["control"]["vis_k"] == 6
    assert explicit.variant("regional_damage").metadata["control_vis_k"] == 6

    for bad in (True, 1.5, 6.0, 0, -1, "6", None, 67, math.nan):
        with pytest.raises(scenarios.ScenarioError, match="control_vis_k"):
            scenarios.build_scenario(
                "S6_outage_resilience", control_vis_k=bad, **common
            )


def test_s3_short_long_haul_explicit_visibility_improves_steady_delivery():
    kwargs = dict(
        duration_s=5.0,
        load_mbps=60.0,
        bottleneck="isl_only",
        routing="shortest_hop",
        surge_start_s=1.0,
        surge_end_s=3.0,
    )
    narrow = scenarios.build_scenario(
        "S3_regional_surge", control_vis_k=2, **kwargs
    )
    wide = scenarios.build_scenario(
        "S3_regional_surge", control_vis_k=6, **kwargs
    )
    narrow.config["control"]["interval_s"] = 0.5
    wide.config["control"]["interval_s"] = 0.5
    # Isolate the legacy hold-and-retry behavior under narrow advertisements.
    narrow.config["routing_params"]["attempt_isl_admission"] = False
    wide.config["routing_params"]["attempt_isl_admission"] = False
    narrow_summary = _run_bundle(narrow)
    wide_summary = _run_bundle(wide)
    assert wide_summary["decisions"] > narrow_summary["decisions"]
    assert wide_summary["steady_delivery_rate"] > narrow_summary["steady_delivery_rate"]
    assert narrow_summary["steady_delivery_rate"] < 0.80
    assert wide_summary["steady_delivery_rate"] > 0.60


def test_s6_short_regional_damage_explicit_visibility_improves_steady_delivery():
    kwargs = dict(
        duration_s=5.0,
        load_mbps=70.0,
        routing="shortest_hop",
        failure_rate_per_s=0.015,
        random_target_count=24,
        node_fraction=0.15,
    )
    narrow = scenarios.build_scenario(
        "S6_outage_resilience", control_vis_k=2, **kwargs
    ).variant("regional_damage")
    wide = scenarios.build_scenario(
        "S6_outage_resilience", control_vis_k=6, **kwargs
    ).variant("regional_damage")
    assert wide.metadata["control_vis_k"] == 6
    narrow.config["control"]["interval_s"] = 0.5
    wide.config["control"]["interval_s"] = 0.5
    narrow_summary = _run_bundle(narrow)
    wide_summary = _run_bundle(wide)
    assert wide_summary["decisions"] == narrow_summary["decisions"]
    assert wide_summary["steady_delivery_rate"] < 0.95
    assert narrow_summary["steady_delivery_rate"] < 0.95
    assert wide_summary["steady_delivery_rate"] == pytest.approx(
        narrow_summary["steady_delivery_rate"], abs=1e-12
    )
    assert narrow.metadata["damage_start_s"] >= narrow.config["warmup_s"]
    assert narrow.metadata["damage_end_s"] <= narrow.config["duration_s"]


def test_s4_control_scan_matrix():
    bundle = scenarios.build_scenario(
        "S4_aoi_oscillation",
        duration_s=0.25,
        load_mbps=5.0,
    )
    assert len(bundle.arm_names) == 10
    assert bundle.metadata["scan_intervals_s"] == [0.002, 0.010, 0.050, 0.100, 0.250]
    assert ["shanghai", "singapore"] in bundle.metadata["symmetric_pairs"]
    assert all(pair != ["shanghai", "sydney"] for pair in bundle.metadata["symmetric_pairs"])
    for arm_name in bundle.arm_names:
        arm = bundle.variant(arm_name)
        assert arm.config["control"]["interval_s"] in bundle.metadata["scan_intervals_s"]
        assert arm.config["control"]["trigger"] in ("periodic", "threshold_voi")
    for bad_intervals in (
        [True, 0.010, 0.050, 0.100, 0.250],
        ["0.002", "0.010", "0.050", "0.100", "0.250"],
        "0.002",
    ):
        with pytest.raises(scenarios.ScenarioError, match="intervals_s"):
            scenarios.build_scenario(
                "S4_aoi_oscillation",
                duration_s=0.10,
                load_mbps=1.0,
                intervals_s=bad_intervals,
            )


def test_s4_nearby_intervals_have_distinct_selectable_arms():
    intervals = (0.05, 0.10000001, 0.10000002)
    bundle = scenarios.build_scenario(
        "S4_aoi_oscillation", intervals_s=intervals, triggers=("periodic",),
        duration_s=0.10, load_mbps=1.0,
    )
    assert len(set(bundle.arm_names)) == len(intervals)
    assert tuple(
        bundle.variant(name).config["control"]["interval_s"] for name in bundle.arm_names
    ) == intervals


def test_s4_control_scan_changes_native_event_behavior():
    _native_core()
    bundle = scenarios.build_scenario(
        "S4_aoi_oscillation",
        duration_s=0.20,
        load_mbps=0.10,
        packet_bits=12000,
    )
    fast_summary = _run_bundle(bundle)
    slow_summary = _run_bundle(bundle.variant("periodic:0.1s"))
    assert fast_summary["events"] > slow_summary["events"] * 10


def test_s5_15s_polar_reconfig_and_3isl_pair_native_behavior():
    bundle = scenarios.build_scenario(
        "S5_reconfig_3isl",
        duration_s=15.25,
        load_mbps=0.10,
        packet_bits=12000,
        control_vis_k=6,
    )
    assert bundle.config["duration_s"] > 15.0
    assert bundle.config["control"]["vis_k"] == 6
    assert bundle.metadata["control_vis_k"] == 6
    assert bundle.arm_names == ("grid_4isl", "brick_3isl")
    assert bundle.config["orbit"]["inclination_deg"] == scenarios._S5_POLAR_INCLINATION_DEG
    assert bundle.metadata["max_reachable_abs_latitude_deg"] >= 70.0
    assert bundle.metadata["polar_policy_reachable"] is True
    assert bundle.metadata["scheduled_sync_ticks"] == 1
    evidence_scope = bundle.metadata["native_evidence_scope"]
    assert evidence_scope["sync_tick_config_present"] is True
    assert evidence_scope["blackout_config_present"] is True
    assert evidence_scope["exact_access_peer_verified"] is False
    assert evidence_scope["per_packet_blackout_impact_verified"] is False
    assert "not access-change count" in evidence_scope["limitation"]
    for arm_name in bundle.arm_names:
        arm = bundle.variant(arm_name)
        assert arm.config["control"]["vis_k"] == 6
        assert arm.metadata["control_vis_k"] == 6
        assert arm.config["access"]["sync_handover_interval_s"] == 15.0
        assert arm.config["access"]["handover_blackout_s"] == 0.080
        assert arm.config["orbit"]["polar_lat_threshold_deg"] == 70.0
    assert bundle.config["orbit"]["topology_kind"] == "grid_4isl"
    assert bundle.variant("brick_3isl").config["orbit"]["topology_kind"] == "brick_3isl"
    assert bundle.config["orbit"]["planes"] % 2 == 0

    _native_core()
    summaries = {}
    for arm_name in bundle.arm_names:
        arm = bundle.variant(arm_name)
        simulation = runner.create_simulation(
            arm.config,
            arm.cells,
            [row.as_mapping() for row in arm.arrivals],
            [row.as_mapping() for row in arm.outages],
        )
        simulation.run_until(arm.config["duration_s"])
        summary = simulation.finalize()
        ledger = summary["ledger"]
        assert summary["end_s"] == pytest.approx(15.25)
        assert ledger["emitted_packets"] == sum(ledger["packets"])
        assert ledger["emitted_bits"] == sum(ledger["bits"])
        summaries[arm_name] = summary

    async_config = copy.deepcopy(bundle.config)
    async_config["access"]["sync_handover_interval_s"] = 0.0
    async_simulation = runner.create_simulation(
        async_config,
        bundle.cells,
        [row.as_mapping() for row in bundle.arrivals],
        [row.as_mapping() for row in bundle.outages],
    )
    async_simulation.run_until(async_config["duration_s"])
    async_summary = async_simulation.finalize()
    assert summaries["grid_4isl"]["events"] > async_summary["events"]


def test_s5_explicit_corridor_pairs_keep_one_trace_across_all_layouts():
    kwargs = dict(
        scale="tier2_1584", seed=101, duration_s=1.0, load_mbps=1.0,
        corridor_pairs=[("new-york", "london")], isl_mbps=75.0, access_mbps=240.0,
    )
    wide = scenarios.build_scenario("S5_reconfig_3isl", **kwargs, planes=72)
    narrow = scenarios.build_scenario("S5_reconfig_3isl", **kwargs, planes=24)
    for bundle in (wide, narrow, wide.variant("brick_3isl"), narrow.variant("brick_3isl")):
        assert bundle.trace_digest() == wide.trace_digest()
        assert bundle.metadata["corridor_pairs"] == [["new-york", "london"]]
        assert bundle.config["links"]["isl"]["constant_bps"] == 75_000_000
        assert all(bundle.config["links"][leg]["constant_bps"] == 240_000_000
                   for leg in ("uplink", "downlink"))


def test_s5_rejects_tier3_shared_external_topology(monkeypatch):
    topology = ephemeris_mod.TopologyData(
        satellites=6,
        edges=((0, 1, 500.0),),
        max_degree=1,
        max_range_km=6000.0,
    )
    runtime = scenarios._SpaceRuntime(
        "tier3_tle",
        6,
        6,
        550.0,
        87.0,
        object(),
        topology,
    )
    monkeypatch.setattr(scenarios, "_runtime_for_scale", lambda *args, **kwargs: runtime)
    with pytest.raises(scenarios.ScenarioError, match="false topology contrast"):
        scenarios.build_scenario(
            "S5_reconfig_3isl",
            scale="tier3_tle",
            tle_path="unused.tle",
            duration_s=15.25,
            load_mbps=0.1,
        )


def test_s6_markov_and_regional_outages_use_unique_topology_edges():
    bundle = scenarios.build_scenario(
        "S6_outage_resilience",
        duration_s=5.0,
        load_mbps=1.0,
        failure_rate_per_s=2.0,
        random_target_count=4,
        node_fraction=0.15,
    )
    assert bundle.arm_names == ("markov_random", "regional_damage", "no_outage")
    assert bundle.variant("no_outage").arrivals == bundle.arrivals
    assert not bundle.variant("no_outage").outages
    assert bundle.metadata["selected_unique_physical_edges"] == 4
    assert bundle.metadata["available_unique_physical_edges"] == 132
    assert bundle.outages
    recovery = [
        row.t_end - row.t_start
        for row in bundle.outages
        if row.t_start < 5.0 and row.t_end - row.t_start >= 1.99
    ]
    assert recovery
    regional = bundle.variant("regional_damage")
    assert any(row.kind == "node" for row in regional.outages)
    assert any(row.kind == "isl" for row in regional.outages)
    assert regional.metadata["node_fraction"] == 0.15
    assert regional.metadata["region_center_lat_deg"] == -6.2088
    assert regional.metadata["selected_satellites"]
    assert regional.metadata["selection_method"].startswith("great-circle")
    assert regional.metadata["selected_unique_topology_edges"] > 0

    with pytest.raises(scenarios.ScenarioError, match="exceeds"):
        scenarios.build_scenario(
            "S6_outage_resilience",
            duration_s=1.0,
            load_mbps=1.0,
            random_target_count=1000,
        )


def test_s6_external_topology_outages_target_only_real_slots():
    topology = ephemeris_mod.TopologyData(
        satellites=4,
        edges=((0, 2, 500.0),),
        max_degree=1,
        max_range_km=6000.0,
    )
    runtime = scenarios._SpaceRuntime(
        "tier3_tle", 4, 4, 550.0, 87.0, object(), topology
    )
    slots = scenarios._topology_slots(runtime, "grid_4isl")
    expected_targets = {
        4 * source + direction
        for source, row in enumerate(slots)
        for direction, peer in enumerate(row)
        if peer is not None
    }
    outages = scenarios._random_markov_outages(
        runtime=runtime,
        topology_kind="grid_4isl",
        rng=scenarios._rng(7, "S6_test", "markov"),
        duration_s=10.0,
        failure_rate_per_s=10.0,
        target_count=1,
    )
    assert outages
    assert {row.target_id for row in outages} <= expected_targets
    with pytest.raises(scenarios.ScenarioError, match="exceeds"):
        scenarios._random_markov_outages(
            runtime=runtime,
            topology_kind="grid_4isl",
            rng=scenarios._rng(7, "S6_test", "markov"),
            duration_s=1.0,
            failure_rate_per_s=1.0,
            target_count=2,
        )


def test_s6_regional_damage_uses_peer_when_only_peer_is_selected(monkeypatch):
    topology = ephemeris_mod.TopologyData(
        satellites=4,
        edges=((0, 2, 500.0),),
        max_degree=1,
        max_range_km=6000.0,
    )
    runtime = scenarios._SpaceRuntime(
        "tier3_tle", 4, 4, 550.0, 87.0, object(), topology
    )
    edge = scenarios._topology_edges(runtime, "grid_4isl")[0]
    selected_sat = edge[2]
    assert selected_sat not in (edge[0],)

    def fake_subpoints(runtime_arg, config_arg, t_s):
        return tuple(
            (5.0, 5.0) if sat == selected_sat else (-5.0, -175.0)
            for sat in range(runtime_arg.satellites)
        )

    monkeypatch.setattr(scenarios, "_subpoints_at", fake_subpoints)
    outages, metadata = scenarios._regional_damage_outages(
        runtime=runtime,
        topology_kind="grid_4isl",
        config={"orbit": {}},
        duration_s=4.0,
        warmup_s=0.0,
        node_fraction=0.20,
        region_lat_deg=5.0,
        region_lon_deg=5.0,
        region_radius_deg=10.0,
    )
    expected_targets = {4 * edge[0] + edge[1], 4 * edge[2] + edge[3]}
    isl_targets = [row.target_id for row in outages if row.kind == "isl"]
    assert len(isl_targets) == 2
    assert set(isl_targets) == expected_targets
    assert len(isl_targets) == len(set(isl_targets))
    assert metadata["selected_satellites"] == [selected_sat]
    assert metadata["peer_endpoint_selected"] is True
    assert metadata["selected_unique_topology_edges"] == 1


def test_s6_topology_outages_run_through_native_kernel():
    _native_core()
    bundle = scenarios.build_scenario(
        "S6_outage_resilience",
        duration_s=0.50,
        load_mbps=0.10,
        packet_bits=12000,
        failure_rate_per_s=5.0,
        random_target_count=4,
        node_fraction=0.15,
    )
    for arm in (bundle, bundle.variant("regional_damage")):
        summary = _run_bundle(arm)
        assert summary["end_s"] == pytest.approx(0.50)


def test_s7_full_proc_granularity_jitter_matrix():
    """S7 sweeps proc delay, both flowlet guards separately, and jitter.

    The guards are separate arms so the gain can be attributed. Combined into
    one arm they answer "the pair helps", not "which mechanism helps", and the
    two do different things: the age guard bounds how long a flow stays parked,
    the congestion guard reacts to the exit it is parked on.
    """
    bundle = scenarios.build_scenario(
        "S7_onboard_compute",
        duration_s=0.10,
        load_mbps=0.2,
    )
    assert len(bundle.arm_names) == 40
    seen = {
        (
            bundle.variant(name).config["proc_delay_s"],
            bundle.variant(name).config["granularity"],
            bundle.variant(name).config["flowlet_max_age_s"],
            bundle.variant(name).config["flowlet_congestion_break_ratio"],
            bundle.variant(name).config["proc_jitter_max_scale"],
        )
        for name in bundle.arm_names
    }
    assert seen == {
        (proc, granularity, max_age, break_ratio, jitter)
        for proc in (0.0, 0.000050, 0.000250, 0.001, 0.003)
        for granularity, max_age, break_ratio in (
            ("packet", 0.0, 0.0),
            ("flowlet", 0.0, 0.0),
            ("flowlet", 0.0, 0.75),
            ("flowlet", 0.200, 0.0),
        )
        for jitter in (1.0, 2.5)
    }


def test_s7_flowlet_reduces_native_proc_wait():
    _native_core()
    bundle = scenarios.build_scenario(
        "S7_onboard_compute",
        duration_s=0.50,
        load_mbps=20.0,
        packet_bits=512,
    )
    packet_summary = _run_bundle(bundle.variant("packet:0.003s:jitter1"))
    flowlet_summary = _run_bundle(bundle.variant("flowlet_classic:0.003s:jitter1"))
    assert packet_summary["flowlet_reuses"] == 0
    assert flowlet_summary["flowlet_reuses"] > 0
    assert flowlet_summary["mean_proc_wait_s"] < packet_summary["mean_proc_wait_s"] * 0.10


def test_s9_s10_phase_windows_and_paired_variants():
    s9 = scenarios.build_scenario(
        "S9_hotspot_shift_overflow",
        duration_s=60.0,
        warmup_s=10.0,
        load_mbps=1.0,
    )
    assert s9.metadata["phase_windows_s"]["atlantic_hotspot"] == [0.0, 25.0]
    assert s9.metadata["phase_windows_s"]["pacific_overflow_3x"] == [25.0, 45.0]
    control = s9.variant("atlantic_no_shift")
    assert [row for row in s9.arrivals if row.emit_time_s < 25 or row.emit_time_s >= 45] == [
        row for row in control.arrivals if row.emit_time_s < 25 or row.emit_time_s >= 45
    ]
    s9_times = [row.emit_time_s for row in s9.arrivals]
    assert min(s9_times) >= 0.0 and max(s9_times) < 60.0

    s10 = scenarios.build_scenario(
        "S10_solar_rain_lfa",
        duration_s=60.0,
        warmup_s=10.0,
        load_mbps=1.0,
    )
    assert s10.arm_names == ("sun_rain_correlated", "lfa_flood", "no_disturbance")
    assert s10.variant("no_disturbance").arrivals == s10.arrivals
    assert not s10.variant("no_disturbance").outages
    start, end = s10.metadata["fault_window_s"]
    assert start >= 10.0 and start < end <= 60.0
    assert any(row.kind == "isl" for row in s10.outages)
    assert any(row.kind == "gsl" and row.rate_scale == pytest.approx(0.60)
               for row in s10.outages)
    lfa = s10.variant("lfa_flood")
    flood_rows = [row for row in lfa.arrivals if row.flow_id >= 1000]
    assert flood_rows
    assert all(start <= row.emit_time_s < end for row in flood_rows)

    with pytest.raises(scenarios.ScenarioError, match="duration_s"):
        scenarios.build_scenario("S9_hotspot_shift_overflow", duration_s=30.0, load_mbps=1.0)

@pytest.mark.parametrize(
    ("name", "duration_s"),
    [("S9_hotspot_shift_overflow", 60.0), ("S10_solar_rain_lfa", 8.0)],
)
def test_s9_s10_preserve_explicit_zero_warmup(name, duration_s):
    default = scenarios.build_scenario(name, load_mbps=0.10)
    assert default.config["warmup_s"] == 10.0
    explicit = scenarios.build_scenario(
        name, duration_s=duration_s, warmup_s=0.0, load_mbps=0.10,
    )
    assert explicit.config["warmup_s"] == 0.0
    for arm in explicit.variants:
        assert arm.config["warmup_s"] == 0.0
    if name == "S10_solar_rain_lfa":
        assert explicit.metadata["fault_window_s"] == pytest.approx([1.6, 4.8])


def test_s8_trace_export_json_csv_validation_and_macos_skip(tmp_path):
    bundle = scenarios.build_scenario(
        "S8_tcp_corridor_replay",
        duration_s=0.20,
        load_mbps=1.0,
        probe_flows=2,
    )
    assert bundle.metadata["probe_flow_ids"] == [0, 1]
    with pytest.raises(scenarios.ScenarioError, match="exceeds"):
        scenarios.build_scenario(
            "S8_tcp_corridor_replay",
            duration_s=0.10,
            load_mbps=1.0,
            probe_flows=11,
        )
    rows = (
        scenarios.ReplayTraceRow(0.000, 24.0, True, False, 0),
        scenarios.ReplayTraceRow(0.010, 26.0, True, True, 0),
        scenarios.ReplayTraceRow(0.020, 0.0, False, False, 0),
        scenarios.ReplayTraceRow(0.030, 25.0, True, False, 0),
    )
    json_path = scenarios.write_replay_trace(rows, tmp_path / "trace.json")
    csv_path = scenarios.write_replay_trace(rows, tmp_path / "trace.csv")
    assert scenarios.load_replay_trace(json_path) == rows
    assert scenarios.load_replay_trace(csv_path) == rows
    with pytest.raises(scenarios.ScenarioError, match="monotonic"):
        scenarios.validate_replay_trace((rows[1], rows[0]))
    with pytest.raises(scenarios.ScenarioError, match="dropped and reordered"):
        scenarios.validate_replay_trace(
            (scenarios.ReplayTraceRow(0.0, 0.0, False, True, 0),)
        )
    report = tcp_replay.run_replay(json_path, check_only=True)
    assert report["trace_rows"] == 4
    if sys.platform != "linux":
        assert report["status"] == "skipped"
        assert report["reason"] == "linux_netns_required"
        assert report["tcp_measurement_claimed"] is False


def test_s8_native_probe_trace_json_csv_and_tcp_check_only(tmp_path):
    core = _native_core()
    assert hasattr(core.Simulation, "set_probe_flows")
    bundle = scenarios.build_scenario(
        "S8_tcp_corridor_replay",
        duration_s=0.20,
        load_mbps=1.0,
        probe_flows=2,
    )
    with pytest.raises(scenarios.ScenarioError, match="must not be empty"):
        scenarios.run_native_probe_trace(bundle, core=core, flow_ids=[])
    run = scenarios.run_native_probe_trace(bundle, core=core)
    assert run.flow_ids == (0, 1)
    assert run.rows
    assert set(row.flow_id for row in run.rows) <= {0, 1}
    assert run.summary["ledger"]["emitted_packets"] == sum(run.summary["ledger"]["packets"])
    assert run.summary["ledger"]["emitted_bits"] == sum(run.summary["ledger"]["bits"])
    scenarios.validate_native_probe_trace(run.rows)
    narrow = scenarios.run_native_probe_trace(bundle, core=core, flow_ids=[1])
    assert narrow.flow_ids == (1,)
    assert narrow.rows and all(row.flow_id == 1 for row in narrow.rows)

    fixture_bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        duration_s=0.05,
        load_mbps=1.0,
        corridor_pairs=[("new-york", "london")],
    )
    with pytest.raises(scenarios.ScenarioError, match="requires declared probe_flow_ids"):
        scenarios.run_native_probe_trace(fixture_bundle, core=core)

    json_path = scenarios.write_native_probe_trace(run, tmp_path / "native.json")
    csv_path = scenarios.write_native_probe_trace(run, tmp_path / "native.csv")
    assert scenarios.load_native_probe_trace(json_path) == run.rows
    assert scenarios.load_native_probe_trace(csv_path) == run.rows
    json_report = tcp_replay.run_replay(json_path, check_only=True)
    csv_report = tcp_replay.run_replay(csv_path, check_only=True)
    assert json_report["trace_schema"] == "native_probe_v1"
    assert csv_report["trace_schema"] == "native_probe_v1"
    assert json_report["trace_rows"] == len(run.rows)
    assert csv_report["trace_rows"] == len(run.rows)
    assert json_report["tcp_measurement_claimed"] is False
    assert csv_report["tcp_measurement_claimed"] is False



def test_trace_loaders_reject_non_integral_flow_fields(tmp_path):
    bad_values = (1.9, 1.0, "1", "1.9", "1e2", "NaN", True, math.nan, -1)
    native_base = {
        "emit_time_s": 0.0,
        "flow_id": 0,
        "flow_sequence": 0,
        "fate": "delivered",
        "one_way_delay_s": 0.020,
        "reordered": False,
    }
    for index, bad in enumerate(bad_values):
        payload = {
            "schema": "leo-native-probe-trace-v1",
            "rows": [{**native_base, "flow_id": bad}],
        }
        path = tmp_path / f"native-flow-{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(scenarios.ScenarioError, match="flow_id"):
            scenarios.load_native_probe_trace(path)

        payload = {
            "schema": "leo-native-probe-trace-v1",
            "rows": [{**native_base, "flow_sequence": bad}],
        }
        path = tmp_path / f"native-seq-{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(scenarios.ScenarioError, match="flow_sequence"):
            scenarios.load_native_probe_trace(path)

        replay_payload = {
            "rows": [
                {
                    "t_s": 0.0,
                    "one_way_delay_ms": 20.0,
                    "delivered": True,
                    "reordered": False,
                    "flow_id": bad,
                }
            ]
        }
        path = tmp_path / f"replay-flow-{index}.json"
        path.write_text(json.dumps(replay_payload), encoding="utf-8")
        with pytest.raises(scenarios.ScenarioError, match="flow_id"):
            scenarios.load_replay_trace(path)

    native_csv_columns = "emit_time_s,flow_id,flow_sequence,fate,one_way_delay_s,reordered\n"
    for index, bad in enumerate(("1.9", "1e2", "true", "NaN", "-1", "01")):
        native_csv = tmp_path / f"native-csv-{index}.csv"
        native_csv.write_text(
            native_csv_columns + f"0.0,{bad},0,delivered,0.020,false\n",
            encoding="utf-8",
        )
        with pytest.raises(scenarios.ScenarioError, match="flow_id"):
            scenarios.load_native_probe_trace(native_csv)
        native_csv.write_text(
            native_csv_columns + f"0.0,0,{bad},delivered,0.020,false\n",
            encoding="utf-8",
        )
        with pytest.raises(scenarios.ScenarioError, match="flow_sequence"):
            scenarios.load_native_probe_trace(native_csv)

        replay_csv = tmp_path / f"replay-csv-{index}.csv"
        replay_csv.write_text(
            "t_s,one_way_delay_ms,delivered,reordered,flow_id\n"
            f"0.0,20.0,true,false,{bad}\n",
            encoding="utf-8",
        )
        with pytest.raises(scenarios.ScenarioError, match="flow_id"):
            scenarios.load_replay_trace(replay_csv)


def test_s1_native_small_gate_uses_production_binding():
    core = _native_core()
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        duration_s=0.05,
        load_mbps=1.0,
        corridor_pairs=[("new-york", "london")],
        isl_mbps=100.0,
        access_mbps=200.0,
        control_vis_k=2,
    )
    assert bundle.config["links"]["isl"]["constant_bps"] == 100_000_000
    assert bundle.config["links"]["uplink"]["constant_bps"] == 200_000_000
    assert bundle.config["links"]["downlink"]["constant_bps"] == 200_000_000
    assert bundle.config["control"]["vis_k"] == 2
    native = bundle.to_native_inputs(core=core, config_api=config_api)
    bound = native["config"]
    simulation = core.Simulation(
        bound.sim_config,
        native["cells"],
        native["arrivals"],
        native["outages"],
        bound.routing_kind,
        bound.learning_config,
    )
    assert hasattr(simulation, "set_probe_flows")
    with pytest.raises(TypeError):
        simulation.set_probe_flows("0")
    with pytest.raises(TypeError):
        simulation.set_probe_flows([True])
    with pytest.raises(ValueError):
        simulation.set_probe_flows([])
    with pytest.raises(ValueError):
        simulation.set_probe_flows([0, 0])
    with pytest.raises(IndexError):
        simulation.set_probe_flows([99])
    simulation.set_probe_flows([0])
    simulation.run_until(bundle.config["duration_s"])
    summary = simulation.finalize()
    probe = simulation.probe_trace()
    assert isinstance(probe, tuple)
    assert probe and all(sample.flow_id == 0 for sample in probe)
    with pytest.raises(AttributeError):
        probe[0].flow_id = 99
    ledger = summary["ledger"]
    assert ledger["emitted_packets"] == sum(ledger["packets"])
    assert ledger["emitted_bits"] == sum(ledger["bits"])
    assert ledger["emitted_packets"] == len(bundle.arrivals)
    assert summary["end_s"] == bundle.config["duration_s"]
    print(
        "S1_NATIVE_SMOKE "
        + json.dumps(
            {
                "extension": core.__file__,
                "arrivals": len(bundle.arrivals),
                "emitted_packets": ledger["emitted_packets"],
                "emitted_bits": ledger["emitted_bits"],
                "end_s": summary["end_s"],
                "data_digest": bundle.data_digest(),
                "trace_digest": bundle.trace_digest(),
            },
            sort_keys=True,
        )
    )


def test_runner_accepts_validated_warmup_config():
    _native_core()
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        duration_s=0.05,
        warmup_s=0.025,
        load_mbps=1.0,
        corridor_pairs=[("new-york", "london")],
    )
    simulation = runner.create_simulation(
        bundle.config,
        bundle.cells,
        [row.as_mapping() for row in bundle.arrivals],
        [row.as_mapping() for row in bundle.outages],
    )
    simulation.run_until(bundle.config["duration_s"])
    summary = simulation.finalize()
    assert summary["ledger"]["emitted_packets"] == sum(summary["ledger"]["packets"])
    assert summary["ledger"]["emitted_bits"] == sum(summary["ledger"]["bits"])
    assert summary["end_s"] == bundle.config["duration_s"]


def test_linux_replay_records_root_permission_limit_without_fallback(monkeypatch, tmp_path):
    trace = scenarios.write_replay_trace(
        (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
        tmp_path / "trace.json",
    )
    monkeypatch.setattr(tcp_replay.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tcp_replay.os, "geteuid", lambda: 501)
    report = tcp_replay.run_replay(trace, confirm_isolated=True)
    assert report["status"] == "skipped"
    assert report["reason"] == "permission_denied_root_required"
    assert report["tcp_measurement_claimed"] is False
    assert report["message"].startswith("No sudo")


def test_cap_net_admin_status_parses_proc_cap_eff(monkeypatch):
    class FakeStatusPath:
        def __init__(self, text: str):
            self.text = text

        def read_text(self, *, encoding: str):
            assert encoding == "ascii"
            return self.text

        def __str__(self):
            return "/proc/self/status"

    texts = {
        True: "Name:\tpython\nCapEff:\t0000000000001000\n",
        False: "Name:\tpython\nCapEff:\t0000000000000000\n",
    }
    for expected, text in texts.items():
        monkeypatch.setattr(tcp_replay, "Path", lambda _path, value=text: FakeStatusPath(value))
        status = tcp_replay._cap_net_admin_status()
        assert status["cap_net_admin"] is expected
        assert status["cap_net_admin_bit"] == 12


def test_linux_root_without_cap_net_admin_skips_with_capability_evidence(monkeypatch, tmp_path):
    trace = scenarios.write_replay_trace(
        (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
        tmp_path / "trace.json",
    )
    monkeypatch.setattr(tcp_replay.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tcp_replay.os, "geteuid", lambda: 0)
    monkeypatch.setattr(tcp_replay.shutil, "which", lambda name: f"/sbin/{name}")
    _mock_cap_net_admin(monkeypatch, available=False)
    report = tcp_replay.run_replay(trace, confirm_isolated=True)
    assert report["status"] == "skipped"
    assert report["reason"] == "permission_denied_cap_net_admin"
    assert report["tcp_measurement_claimed"] is False
    assert report["capability_check"]["cap_net_admin"] is False
    assert report["capability_check"]["cap_net_admin_bit"] == 12


def test_linux_cap_net_admin_setup_failure_preserves_stderr(monkeypatch, tmp_path):
    trace = scenarios.write_replay_trace(
        (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
        tmp_path / "trace.json",
    )
    monkeypatch.setattr(tcp_replay.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tcp_replay.os, "geteuid", lambda: 0)
    monkeypatch.setattr(tcp_replay.shutil, "which", lambda name: f"/sbin/{name}")
    _mock_cap_net_admin(monkeypatch)
    monkeypatch.setattr(tcp_replay, "_available_congestion_controls", lambda: frozenset({"cubic"}))

    def permission_failure(**kwargs):
        kwargs["log"].append(
            {
                "command": "ip netns add leo",
                "returncode": 1,
                "elapsed_s": 0.0,
                "stdout": "",
                "stderr": "RTNETLINK answers: Operation not permitted",
            }
        )
        raise tcp_replay.ReplayError("ip netns add failed: Operation not permitted")

    monkeypatch.setattr(tcp_replay, "_setup_namespaces", permission_failure)
    monkeypatch.setattr(tcp_replay, "_cleanup_namespaces", lambda **kwargs: [])
    report = tcp_replay.run_replay(
        trace,
        confirm_isolated=True,
        congestion_controls=("cubic",),
    )
    assert report["status"] == "skipped"
    assert report["reason"] == "permission_denied_cap_net_admin"
    assert report["tcp_measurement_claimed"] is False
    assert "Operation not permitted" in report["stderr"]
    assert report["setup_log"][0]["stderr"].startswith("RTNETLINK")


def test_linux_replay_cleans_up_after_setup_failure(monkeypatch, tmp_path):
    trace = scenarios.write_replay_trace(
        (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
        tmp_path / "trace.json",
    )
    monkeypatch.setattr(tcp_replay.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tcp_replay.os, "geteuid", lambda: 0)
    monkeypatch.setattr(tcp_replay.shutil, "which", lambda name: f"/sbin/{name}")
    _mock_cap_net_admin(monkeypatch)
    monkeypatch.setattr(tcp_replay, "_available_congestion_controls", lambda: frozenset({"cubic", "bbr"}))
    called = {"cleanup": False}

    def fail_setup(**_kwargs):
        raise tcp_replay.ReplayError("injected setup failure")

    def record_cleanup(**_kwargs):
        called["cleanup"] = True
        return []

    monkeypatch.setattr(tcp_replay, "_setup_namespaces", fail_setup)
    monkeypatch.setattr(tcp_replay, "_cleanup_namespaces", record_cleanup)
    report = tcp_replay.run_replay(trace, confirm_isolated=True)
    assert called["cleanup"] is True
    assert report["status"] == "failed"
    assert report["reason"] == "ReplayError"
    assert "injected setup failure" in report["error"]
    assert report["tcp_measurement_claimed"] is False


def test_linux_replay_skips_unavailable_congestion_control(monkeypatch, tmp_path):
    trace = scenarios.write_replay_trace(
        (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
        tmp_path / "trace.json",
    )
    monkeypatch.setattr(tcp_replay.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tcp_replay.os, "geteuid", lambda: 0)
    monkeypatch.setattr(tcp_replay.shutil, "which", lambda name: f"/sbin/{name}")
    _mock_cap_net_admin(monkeypatch)
    monkeypatch.setattr(tcp_replay, "_available_congestion_controls", lambda: frozenset({"cubic", "reno"}))
    report = tcp_replay.run_replay(
        trace,
        confirm_isolated=True,
        congestion_controls=("bbr",),
    )
    assert report["status"] == "skipped"
    assert report["reason"] == "congestion_control_unavailable"
    assert report["unavailable_controls"] == ["bbr"]
    assert report["tcp_measurement_claimed"] is False
    assert report["tcp_measurement_status"] == "skipped"


def test_linux_replay_partial_segments_is_not_completed(monkeypatch, tmp_path):
    trace = scenarios.write_replay_trace(
        (
            scenarios.ReplayTraceRow(0.00, 20.0, True, False, 0),
            scenarios.ReplayTraceRow(0.10, 21.0, True, False, 0),
        ),
        tmp_path / "trace.json",
    )
    monkeypatch.setattr(tcp_replay.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tcp_replay.os, "geteuid", lambda: 0)
    monkeypatch.setattr(tcp_replay.shutil, "which", lambda name: f"/sbin/{name}")
    _mock_cap_net_admin(monkeypatch)
    monkeypatch.setattr(tcp_replay, "_available_congestion_controls", lambda: frozenset({"cubic"}))
    monkeypatch.setattr(tcp_replay, "_setup_namespaces", lambda **kwargs: None)
    monkeypatch.setattr(tcp_replay, "_cleanup_namespaces", lambda **kwargs: [])
    monkeypatch.setattr(
        tcp_replay,
        "_run_one_cc",
        lambda **kwargs: {
            "cc": kwargs["cc"],
            "wall_fct_s": 1.0,
            "segments_applied": 1,
            "all_segments_applied": False,
            "trace_window_covered": False,
        },
    )
    report = tcp_replay.run_replay(
        trace,
        confirm_isolated=True,
        congestion_controls=("cubic",),
        window_s=0.05,
    )
    assert report["segments_requested"] == 2
    assert report["status"] == "partial"
    assert report["reason"] == "not_all_trace_segments_applied"
    assert report["tcp_measurement_status"] == "partial"
    assert report["tcp_measurement_claimed"] is False


@pytest.mark.parametrize("covered", (True, False))
def test_linux_replay_completed_segments_claims_measurement(monkeypatch, tmp_path, covered):
    trace = scenarios.write_replay_trace(
        (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
        tmp_path / "trace.json",
    )
    monkeypatch.setattr(tcp_replay.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tcp_replay.os, "geteuid", lambda: 0)
    monkeypatch.setattr(tcp_replay.shutil, "which", lambda name: f"/sbin/{name}")
    _mock_cap_net_admin(monkeypatch)
    monkeypatch.setattr(tcp_replay, "_available_congestion_controls", lambda: frozenset({"cubic"}))
    monkeypatch.setattr(tcp_replay, "_setup_namespaces", lambda **kwargs: None)
    monkeypatch.setattr(tcp_replay, "_cleanup_namespaces", lambda **kwargs: [])
    monkeypatch.setattr(
        tcp_replay,
        "_run_one_cc",
        lambda **kwargs: {
            "cc": kwargs["cc"],
            "wall_fct_s": 1.0,
            "segments_applied": 1,
            "all_segments_applied": True,
            "trace_window_covered": covered,
        },
    )
    report = tcp_replay.run_replay(
        trace,
        confirm_isolated=True,
        congestion_controls=("cubic",),
    )
    expected = "completed" if covered else "partial"
    assert report["status"] == expected
    assert report["tcp_measurement_status"] == expected
    assert report["tcp_measurement_claimed"] is covered
    if not covered:
        assert report["reason"] == "trace_tail_not_covered"


def test_tcp_trace_coverage_detects_end_just_after_last_application():
    first = tcp_replay.TraceSegment(0, 0.95, None, None, False, None, 0, 0, 1, 1, 0)
    last = replace(first, start_s=0.95, end_s=1.0)
    partial = tcp_replay._trace_coverage((first, last), (0, 0.951), 0.952)
    assert partial["segment_observed_s"][-1] == pytest.approx(0.001)
    assert partial["all_segments_applied"] and not partial["trace_window_covered"]
    assert tcp_replay._trace_coverage((first, last), (0, 0.951), 1.01)["trace_window_covered"]


def test_iperf_json_and_timeout_validation_fail_loud(tmp_path):
    def payload(
        *,
        bytes_sent: Any = 1000,
        bytes_received: Any = 1000,
        timesecs: Any = 0.10,
        bits_per_second: Any | None = None,
        retransmits: Any = 0,
    ) -> dict[str, Any]:
        if bits_per_second is None:
            bits_per_second = bytes_received * 8.0 / timesecs
        return {
            "end": {
                "sum_sent": {"bytes": bytes_sent, "retransmits": retransmits},
                "sum_received": {
                    "bytes": bytes_received,
                    "bits_per_second": bits_per_second,
                },
            },
            "timesecs": timesecs,
        }

    valid = tcp_replay._parse_iperf_client(
        json.dumps(payload()),
        expected_bytes=1000,
    )
    assert valid["bytes_sent"] == 1000
    assert valid["bytes_received"] == 1000
    assert valid["goodput_mbps"] == pytest.approx(0.08)
    assert valid["iperf_timesecs"] == pytest.approx(0.10)
    standard = payload()
    del standard["timesecs"]
    standard["end"]["sum_received"]["seconds"] = 0.10
    assert tcp_replay._parse_iperf_client(json.dumps(standard)) == valid

    missing = payload()
    del missing["end"]["sum_sent"]["retransmits"]
    with pytest.raises(tcp_replay.ReplayError, match="missing required field"):
        tcp_replay._parse_iperf_client(json.dumps(missing), expected_bytes=1000)
    with pytest.raises(tcp_replay.ReplayError, match="positive"):
        tcp_replay._parse_iperf_client(
            json.dumps(payload(timesecs=0.0, bits_per_second=80.0))
        )
    with pytest.raises(tcp_replay.ReplayError, match="positive"):
        tcp_replay._parse_iperf_client(json.dumps(payload(bytes_sent=0)))
    with pytest.raises(tcp_replay.ReplayError, match="positive"):
        tcp_replay._parse_iperf_client(json.dumps(payload(bytes_received=0)))
    with pytest.raises(tcp_replay.ReplayError, match="positive"):
        tcp_replay._parse_iperf_client(json.dumps(payload(bits_per_second=0.0)))
    with pytest.raises(tcp_replay.ReplayError, match="received bytes exceed sent"):
        tcp_replay._parse_iperf_client(
            json.dumps(payload(bytes_sent=1000, bytes_received=1001))
        )
    with pytest.raises(tcp_replay.ReplayError, match="inconsistent"):
        tcp_replay._parse_iperf_client(
            json.dumps(payload(bits_per_second=8_000_000.0))
        )
    with pytest.raises(tcp_replay.ReplayError, match="does not match"):
        tcp_replay._parse_iperf_client(json.dumps(payload()), expected_bytes=999)
    with pytest.raises(tcp_replay.ReplayError, match="integer"):
        tcp_replay._parse_iperf_client(json.dumps(payload(bytes_sent=1000.5)))
    with pytest.raises(tcp_replay.ReplayError, match="finite"):
        tcp_replay._parse_iperf_client(json.dumps(payload(timesecs=math.inf)))

    trace = scenarios.write_replay_trace(
        (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
        tmp_path / "trace.json",
    )
    for bad_timeout in (0, -1, True, "60", math.nan, math.inf):
        with pytest.raises(tcp_replay.ReplayError, match="finish_timeout_s"):
            tcp_replay.run_replay(trace, check_only=True, finish_timeout_s=bad_timeout)
    for bad_window in (0, -1, True, "0.05", math.nan, math.inf):
        with pytest.raises(tcp_replay.ReplayError, match="window_s"):
            tcp_replay.compile_trace_segments(
                (scenarios.ReplayTraceRow(0.0, 20.0, True, False, 0),),
                window_s=bad_window,
            )
    for bad_run_timeout in (0, -1, True, "10", math.nan, math.inf):
        with pytest.raises(tcp_replay.ReplayError, match="timeout_s"):
            tcp_replay._run(
                ("true",),
                timeout_s=bad_run_timeout,
                log=[],
            )


def test_trace_segments_are_bounded():
    rows = tuple(
        scenarios.ReplayTraceRow(
            index * 0.01,
            10.0 + index,
            index % 5 != 0,
            index % 5 != 0 and index % 3 == 0,
            0,
        )
        for index in range(20)
    )
    segments = tcp_replay.compile_trace_segments(rows, window_s=0.05)
    assert len(segments) == 4
    assert all(segment.sample_count == 5 for segment in segments)
    assert all(math.isclose(segment.loss_percent, 20.0) for segment in segments)
    assert all(segment.delay_ms >= 0.1 for segment in segments)


def test_trace_segment_delay_floor_is_explicit():
    segment = tcp_replay.compile_trace_segments(
        (scenarios.ReplayTraceRow(0.0, 0.020, True, False, 0),),
        window_s=0.05,
    )[0]
    assert segment.raw_p50_delay_ms == pytest.approx(0.020)
    assert segment.delay_ms == pytest.approx(0.100)
    assert segment.delay_floor_applied is True
    mapping = segment.as_mapping()
    assert mapping["raw_p50_delay_ms"] == pytest.approx(0.020)
    assert mapping["delay_floor_applied"] is True
    no_floor = tcp_replay.compile_trace_segments(
        (scenarios.ReplayTraceRow(0.0, 0.250, True, False, 0),),
        window_s=0.05,
    )[0]
    assert no_floor.delay_floor_applied is False


def test_native_trace_segments_censor_drops_without_synthetic_delay():
    rows = (
        scenarios.NativeProbeTraceRow(0.001, 0, 0, "delivered", 0.020, True),
        scenarios.NativeProbeTraceRow(0.0015, 0, 1, "delivered", 0.021, False),
        scenarios.NativeProbeTraceRow(0.002, 0, 2, "access_queue_full", None, False),
    )
    segments = tcp_replay.compile_trace_segments(rows, window_s=0.05)
    assert len(segments) == 1
    segment = segments[0]
    assert segment.delay_ms == pytest.approx(20.5)
    assert segment.sample_count == 3
    assert segment.delivered_count == 2
    assert segment.dropped_count == 1
    assert segment.loss_percent == pytest.approx(100.0 / 3.0)
    assert segment.reorder_percent == pytest.approx(50.0)

    all_dropped = tcp_replay.compile_trace_segments((rows[2],), window_s=0.05)
    assert all_dropped[0].delay_ms is None
    assert all_dropped[0].jitter_ms is None
    assert all_dropped[0].loss_percent == pytest.approx(100.0)


def test_tle_parse_propagation_rotation_and_native_binding(monkeypatch):
    line1a, line2a = _make_tle("00001")
    line1b, line2b = _make_tle("00002", raan=20.0)
    records = ephemeris_mod.parse_tle_text(
        f"SAT-A\n{line1a}\n{line2a}\nSAT-B\n{line1b}\n{line2b}\n"
    )
    assert [record.norad_id for record in records] == ["00001", "00002"]

    class FakeSatellite:
        def __init__(self, line1):
            self.norad = int(line1[2:7])
            self.base = (7000.0, 100.0, 0.0) if self.norad == 1 else (-6900.0, -100.0, 0.0)

        def sgp4_array(self, jd, fr):
            count = len(jd)
            positions = np.tile(np.asarray(self.base, dtype=float), (count, 1))
            return np.zeros(count, dtype=int), positions, np.zeros_like(positions)

    class Satrec:
        @staticmethod
        def twoline2rv(line1, line2, gravity):
            assert gravity == 1
            return FakeSatellite(line1)

    api = types.ModuleType("sgp4.api")
    api.WGS72 = 1
    api.Satrec = Satrec
    sgp4 = types.ModuleType("sgp4")
    sgp4.__path__ = []
    functions = types.ModuleType("sgp4.functions")
    monkeypatch.setitem(sys.modules, "sgp4", sgp4)
    monkeypatch.setitem(sys.modules, "sgp4.api", api)
    monkeypatch.setitem(sys.modules, "sgp4.functions", functions)
    table = ephemeris_mod.propagate_tle(records, duration_s=0.2, dt_s=0.1)
    assert table.ecef_km.shape == (3, 2, 3)
    assert np.isfinite(table.ecef_km).all()

    class Vec3:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    class NativeTable:
        def __init__(self):
            self.dt_s = 0.0
            self.steps = 0
            self.satellites = 0
            self.ecef_km = []

    core = SimpleNamespace(EphemerisTable=NativeTable, Vec3=Vec3)
    native = table.to_native(core)
    assert native.steps == 3 and native.satellites == 2
    assert len(native.ecef_km) == 6
    topology = ephemeris_mod.build_topology_from_ephemeris(
        table, max_range_km=20_000.0, max_degree=4
    )
    assert topology.edges
    assert all(source < target for source, target, _ in topology.edges)


def test_tier3_scenario_requires_tle_and_marks_unbound_topology(monkeypatch, tmp_path):
    with pytest.raises(scenarios.ScenarioError, match="requires an explicit tle_path"):
        scenarios.build_scenario(
            "S1_gravity_corridor",
            scale="tier3_tle",
            duration_s=0.2,
        )

    line1a, line2a = _make_tle("00001")
    line1b, line2b = _make_tle("00002", raan=20.0)
    path = tmp_path / "tier3.tle"
    path.write_text(
        f"SAT-A\n{line1a}\n{line2a}\nSAT-B\n{line1b}\n{line2b}\n",
        encoding="utf-8",
    )

    class FakeSatellite:
        def __init__(self, line1):
            self.norad = int(line1[2:7])
            self.base = (7000.0, 100.0, 0.0) if self.norad == 1 else (-6900.0, -100.0, 0.0)

        def sgp4_array(self, jd, fr):
            count = len(jd)
            positions = np.tile(np.asarray(self.base, dtype=float), (count, 1))
            return np.zeros(count, dtype=int), positions, np.zeros_like(positions)

    class Satrec:
        @staticmethod
        def twoline2rv(line1, line2, gravity):
            return FakeSatellite(line1)

    api = types.ModuleType("sgp4.api")
    api.WGS72 = 1
    api.Satrec = Satrec
    sgp4 = types.ModuleType("sgp4")
    sgp4.__path__ = []
    monkeypatch.setitem(sys.modules, "sgp4", sgp4)
    monkeypatch.setitem(sys.modules, "sgp4.api", api)
    monkeypatch.setitem(sys.modules, "sgp4.functions", types.ModuleType("sgp4.functions"))
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier3_tle",
        duration_s=0.2,
        load_mbps=1.0,
        tle_path=path,
        ephemeris_dt_s=0.1,
        ephemeris_max_neighbors=1,
        ephemeris_max_isl_km=20_000.0,
        corridor_pairs=[("new-york", "london")],
    )
    assert bundle.ephemeris is not None
    assert bundle.topology is not None
    assert bundle.config["orbit"]["satellites"] == 2
    assert bundle.metadata["external_ephemeris"] is True
    assert "TopologyData.to_native" in bundle.metadata["external_topology_requirement"]
    repeated = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier3_tle",
        duration_s=0.2,
        load_mbps=1.0,
        tle_path=path,
        ephemeris_dt_s=0.1,
        ephemeris_max_neighbors=1,
        ephemeris_max_isl_km=20_000.0,
        corridor_pairs=[("new-york", "london")],
    )
    assert repeated.trace_digest() == bundle.trace_digest()
    assert repeated.topology is not None and bundle.topology is not None
    assert repeated.topology.as_mapping() == bundle.topology.as_mapping()


def test_intermediate_oneweb_scales_288_and_588_conserve_and_calibrate():
    pytest.importorskip("scipy")
    from leo_fast.runner import run_policy

    for scale, expected_sats, expected_planes, expected_alt, expected_inc in (
        ("tier1p5_288", 288, 12, 550.0, 53.0),
        ("tier1p5_588", 588, 12, 1200.0, 87.9),
    ):
        bundle = scenarios.build_scenario(
            "S1_gravity_corridor",
            scale=scale,
            seed=101,
            duration_s=0.5,
            load_mbps=20.0,
            corridor_pairs=[("new-york", "london")],
            flows_per_pair=8,
        )
        orbit = bundle.config["orbit"]
        assert orbit["satellites"] == expected_sats
        assert orbit["planes"] == expected_planes
        assert orbit["altitude_km"] == pytest.approx(expected_alt)
        assert orbit["inclination_deg"] == pytest.approx(expected_inc)

        snap = scenarios.build_capacity_snapshot(
            "S1_gravity_corridor", scale, seed=101, pairs=[("new-york", "london")]
        )
        cal = snap.calibrate(target_link_utilization=1.0, k=10)
        assert cal.calibrated_load_mbps >= 100.0

        cfg = dict(bundle.config)
        cfg["flowlet_max_age_s"] = 0.2
        cfg["flowlet_congestion_break_ratio"] = 0.75
        cfg["flowlet_break_cooldown_s"] = 0.05
        cfg["granularity"] = "flowlet"
        cfg["routing_params"]["attempt_isl_admission"] = True
        trace = [row.as_mapping() for row in bundle.arrivals]
        summary = run_policy(cfg, bundle.cells, trace)
        ledger = summary["ledger"]
        assert sum(ledger["packets"]) == ledger["emitted_packets"] == len(trace)
        assert sum(ledger["bits"]) == ledger["emitted_bits"] == sum(r["bits"] for r in trace)


def test_s6_isl_flicker_profile_and_validation():
    common = dict(
        scale="tier1_66",
        seed=17,
        duration_s=6.0,
        warmup_s=1.0,
        load_mbps=5.0,
        random_target_count=8,
    )
    legacy = scenarios.build_scenario("S6_outage_resilience", **common)
    flicker = scenarios.build_scenario(
        "S6_outage_resilience",
        outage_profile="isl_flicker",
        flicker_rate_per_s=2.0,
        flicker_min_s=0.20,
        flicker_max_s=1.00,
        **common,
    )
    assert flicker.arm_names == ("isl_flicker", "no_outage")
    assert flicker.arrivals == legacy.arrivals
    assert flicker.variant("no_outage").arrivals == flicker.arrivals
    assert not flicker.variant("no_outage").outages
    assert flicker.outages
    assert all(row.kind == "isl" and row.rate_scale == 0.0 for row in flicker.outages)
    assert all(row.t_start >= 1.0 for row in flicker.outages)
    durations = [row.t_end - row.t_start for row in flicker.outages]
    assert all(0.20 - 1e-9 <= dur <= 1.00 + 1e-9 for dur in durations)

    with pytest.raises(scenarios.ScenarioError, match="outage_profile"):
        scenarios.build_scenario(
            "S6_outage_resilience", outage_profile="unknown_profile", **common
        )
    with pytest.raises(scenarios.ScenarioError, match="duration bounds"):
        scenarios.build_scenario(
            "S6_outage_resilience",
            outage_profile="isl_flicker",
            flicker_min_s=1.2,
            flicker_max_s=0.5,
            **common,
        )


def test_s6_continuous_rain_fade_and_combined_profiles_run_natively():
    _native_core()
    from leo_fast.runner import run_policy

    common = dict(
        scale="tier1p5_288",
        seed=23,
        duration_s=5.0,
        warmup_s=1.0,
        load_mbps=20.0,
        random_target_count=12,
    )
    rain = scenarios.build_scenario(
        "S6_outage_resilience",
        outage_profile="rain_fade",
        rain_min_scale=0.25,
        rain_step_s=0.5,
        **common,
    )
    assert rain.arm_names == ("rain_fade", "no_outage")
    assert rain.config["links"]["uplink"]["rate_model"] == "dvbs2x"
    assert rain.config["links"]["downlink"]["rate_model"] == "dvbs2x"
    assert rain.variant("no_outage").config["links"]["downlink"]["rate_model"] == "dvbs2x"
    assert rain.outages
    assert all(row.kind == "gsl" for row in rain.outages)
    scales = [row.rate_scale for row in rain.outages]
    assert min(scales) >= 0.25 - 1e-9 and min(scales) < 0.70
    assert max(scales) < 1.0
    assert {"shanghai", "singapore", "tokyo"} & set(rain.metadata["affected_cities"])

    # Zero GSL rate_scale would isolate the destination cell from every satellite.
    with pytest.raises(scenarios.ScenarioError, match="strictly in \\(0,1\\)"):
        scenarios.build_scenario(
            "S6_outage_resilience",
            outage_profile="rain_fade",
            rain_min_scale=0.0,
            **common,
        )

    combined = scenarios.build_scenario(
        "S6_outage_resilience",
        outage_profile="rain_fade_combined",
        flicker_rate_per_s=2.0,
        rain_min_scale=0.25,
        **common,
    )
    assert combined.arm_names == ("rain_fade_combined", "no_outage")
    assert any(row.kind == "gsl" and row.rate_scale > 0.0 for row in combined.outages)
    assert any(row.kind == "isl" and row.rate_scale == 0.0 for row in combined.outages)

    trace = [row.as_mapping() for row in combined.arrivals]
    outages = [row.as_mapping() for row in combined.outages]
    summary = run_policy(combined.config, combined.cells, trace, outages)
    ledger = summary["ledger"]
    assert sum(ledger["packets"]) == ledger["emitted_packets"] == len(trace)
    assert summary["steady_delivery_rate"] > 0.50


def test_s5_handover_blackout_delays_packets_at_sync_boundary():
    _native_core()
    from leo_fast.runner import run_policy

    base_kwargs = dict(
        scale="tier1p5_288",
        seed=31,
        duration_s=16.0,
        warmup_s=14.0,
        load_mbps=20.0,
        sync_handover_interval_s=15.0,
        routing="shortest_delay",
    )
    no_blackout = scenarios.build_scenario(
        "S5_reconfig_3isl", handover_blackout_s=0.0, **base_kwargs
    )
    with_blackout = scenarios.build_scenario(
        "S5_reconfig_3isl", handover_blackout_s=0.080, **base_kwargs
    )
    assert no_blackout.trace_digest() == with_blackout.trace_digest()
    trace = [row.as_mapping() for row in no_blackout.arrivals]
    s_zero = run_policy(no_blackout.config, no_blackout.cells, trace)
    s_black = run_policy(with_blackout.config, with_blackout.cells, trace)
    assert s_black["access_handover_count"] > 0
    # Packets emitted inside the 80 ms post-handover blackout must be held
    # until the uplink resumes, visibly lifting queue wait and max delay.
    assert s_black["max_delay_s"] - s_zero["max_delay_s"] >= 0.020
    assert s_black["mean_queue_s"] > s_zero["mean_queue_s"]


def test_tier3_tle_parses_iso_start_utc_string(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    import numpy as np
    from leo_fast.ephemeris import EphemerisData

    seen: list[datetime | None] = []

    def fake_load(path, *, start_utc=None, duration_s, dt_s):
        seen.append(start_utc)
        assert isinstance(start_utc, datetime)
        assert start_utc.tzinfo == timezone.utc
        steps = int(round(duration_s / dt_s)) + 1
        ecef = np.zeros((steps, 2, 3), dtype=np.float64)
        ecef[:, 0, 0] = 6921.0
        ecef[:, 1, 1] = 6921.0
        return EphemerisData(
            satellite_ids=("SAT-1", "SAT-2"),
            dt_s=dt_s,
            start_utc=start_utc,
            ecef_km=ecef,
            source="test-tle",
        )

    monkeypatch.setattr(scenarios, "load_tle_ephemeris", fake_load)
    tle_file = tmp_path / "dummy.tle"
    tle_file.write_text("dummy\n", encoding="utf-8")

    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier3_tle",
        duration_s=0.2,
        load_mbps=1.0,
        tle_path=tle_file,
        start_utc="2026-12-06T12:20:00Z",
        ephemeris_dt_s=0.1,
        ephemeris_max_neighbors=1,
        ephemeris_max_isl_km=20_000.0,
        corridor_pairs=[("new-york", "london")],
    )
    assert seen == [datetime(2026, 12, 6, 12, 20, 0, tzinfo=timezone.utc)]
    assert bundle.ephemeris is not None
    assert bundle.ephemeris.start_utc == datetime(2026, 12, 6, 12, 20, 0, tzinfo=timezone.utc)

    with pytest.raises(scenarios.ScenarioError, match="invalid start_utc"):
        scenarios.build_scenario(
            "S1_gravity_corridor",
            scale="tier3_tle",
            duration_s=0.2,
            load_mbps=1.0,
            tle_path=tle_file,
            start_utc="not-a-timestamp",
        )
    with pytest.raises(scenarios.ScenarioError, match="datetime or ISO-8601"):
        scenarios.build_scenario(
            "S1_gravity_corridor",
            scale="tier3_tle",
            duration_s=0.2,
            load_mbps=1.0,
            tle_path=tle_file,
            start_utc=12345,
        )
