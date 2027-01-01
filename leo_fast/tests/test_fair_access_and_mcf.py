"""Tests for fair multi-beam ingress, MCF upper bounds, and scenario hooks."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math

import numpy as np
import pytest

import leo_fast.config as config_api
import leo_fast.runner as runner
import leo_fast.scenarios as scenarios


LEGACY_CONFIG_SHA256 = (
    "65a223408375646aab7cc7427cef438d28ef37d1d210774e4fab41772596f6dc"
)


def _config_hash(normalized):
    return hashlib.sha256(
        json.dumps(normalized, sort_keys=True).encode()
    ).hexdigest()


def _native_core():
    try:
        return importlib.import_module("_leo_core")
    except ImportError as exc:
        pytest.skip("native _leo_core extension is unavailable for this interpreter")


def _mcf():
    pytest.importorskip("scipy")
    import leo_fast.mcf_lp as mcf_lp

    return mcf_lp


def _static_ephemeris(core, longitudes_deg, radius_km=9371.0, dt_s=1.0):
    positions = []
    for longitude in longitudes_deg:
        radians = math.radians(longitude)
        positions.append(
            [
                radius_km * math.cos(radians),
                radius_km * math.sin(radians),
                0.0,
            ]
        )
    array = np.asarray(positions, dtype=np.float64)
    array = np.stack([array, array], axis=0)
    return core.EphemerisTable.from_array(dt_s, array)


def _ingress_config(
    *,
    duration_s=0.4,
    access=None,
    downlink_bps=100_000_000.0,
    routing="shortest_delay",
):
    return {
        "routing": routing,
        "orbit": {
            "satellites": 4,
            "planes": 1,
            "altitude_km": 3000.0,
            "inclination_deg": 0.0,
            "min_elevation_deg": 0.0,
            "geometry_loss": False,
            "max_isl_intra_km": 20_000.0,
            "max_isl_inter_km": 20_000.0,
        },
        "links": {
            "isl": {
                "constant_bps": 100_000_000.0,
                "buffer_bits": 20_000_000,
            },
            "uplink": {
                "constant_bps": 100_000_000.0,
                "buffer_bits": 20_000_000,
            },
            "downlink": {
                "constant_bps": downlink_bps,
                "buffer_bits": 20_000_000,
            },
        },
        "access": dict(access or {}),
        "control": {"enabled": False},
        "duration_s": duration_s,
        "max_pending_events": 200_000,
        "max_processed_events": 2_000_000,
        "packet_pool_capacity": 512,
    }


def test_legacy_config_hash_and_opt_in_default_omission():
    defaults = config_api.validate_config({})
    assert _config_hash(defaults) == LEGACY_CONFIG_SHA256
    explicit = config_api.validate_config(
        {
            "access": {
                "flow_ingress_mode": "single_highest",
                "max_ingress_beams": 4,
            },
            "control": {"advertise_visible_egress": False},
        }
    )
    assert explicit == defaults
    assert "flow_ingress_mode" not in defaults["access"]
    assert "max_ingress_beams" not in defaults["access"]
    assert "advertise_visible_egress" not in defaults["control"]
    only_beams = config_api.validate_config(
        {"access": {"max_ingress_beams": 16}}
    )
    assert only_beams == defaults

    sticky = config_api.validate_config(
        {"access": {"flow_ingress_mode": "flow_sticky_geometry"}}
    )
    assert sticky["access"]["flow_ingress_mode"] == "flow_sticky_geometry"
    assert sticky["access"]["max_ingress_beams"] == 4
    sticky8 = config_api.validate_config(
        {
            "access": {
                "flow_ingress_mode": "flow_sticky_geometry",
                "max_ingress_beams": 8,
            }
        }
    )
    assert sticky8["access"]["max_ingress_beams"] == 8
    advertised = config_api.validate_config(
        {"control": {"advertise_visible_egress": True}}
    )
    assert advertised["control"]["advertise_visible_egress"] is True


def test_ingress_and_egress_config_validation_errors():
    for bad in ("unknown", 1, None, True):
        with pytest.raises(config_api.ConfigError, match="flow_ingress_mode"):
            config_api.validate_config(
                {"access": {"flow_ingress_mode": bad}}
            )
    for bad in (True, False, 4.0, "4", 0, 17, -1):
        with pytest.raises(config_api.ConfigError, match="max_ingress_beams"):
            config_api.validate_config(
                {
                    "access": {
                        "flow_ingress_mode": "flow_sticky_geometry",
                        "max_ingress_beams": bad,
                    }
                }
            )
    for bad in (1, 0, "true", None):
        with pytest.raises(
            config_api.ConfigError, match="advertise_visible_egress"
        ):
            config_api.validate_config(
                {"control": {"advertise_visible_egress": bad}}
            )


def test_native_flow_sticky_geometry_spreading_and_policy_invariance():
    core = _native_core()
    longitudes = (-15.0, -5.0, 5.0, 15.0)
    ephemeris = _static_ephemeris(core, longitudes)
    topology = core.Topology([[None, None, None, None] for _ in longitudes])
    cells = [(0.0, 0.0), (0.0, 2.0)]
    sticky_access = {
        "flow_ingress_mode": "flow_sticky_geometry",
        "max_ingress_beams": 4,
    }
    spreading_arrivals = [
        {"emit_time_s": 0.0, "src_cell": 0, "dst_cell": 1,
         "bits": 12000, "flow_id": flow}
        for flow in range(100)
    ]
    single = runner.run_policy(
        _ingress_config(
            duration_s=0.4,
            access={"flow_ingress_mode": "single_highest"},
            downlink_bps=2_000_000.0,
        ),
        cells,
        spreading_arrivals,
        ephemeris=ephemeris,
        topology=topology,
    )
    sticky = runner.run_policy(
        _ingress_config(
            duration_s=0.4, access=sticky_access, downlink_bps=2_000_000.0
        ),
        cells,
        spreading_arrivals,
        ephemeris=ephemeris,
        topology=topology,
    )
    single_delivered = single["ledger"]["packets"][0]
    sticky_delivered = sticky["ledger"]["packets"][0]
    assert sticky_delivered > single_delivered
    assert sticky_delivered == len(spreading_arrivals)

    sticky_trace = [
        {"emit_time_s": emit, "src_cell": 0, "dst_cell": 1,
         "bits": 12000, "flow_id": flow}
        for emit in (0.0, 0.05)
        for flow in range(16)
    ]
    summaries = {}
    for routing in ("shortest_delay", "ddv"):
        summaries[routing] = runner.run_policy(
            _ingress_config(
                duration_s=0.3, access=sticky_access, routing=routing
            ),
            cells,
            sticky_trace,
            ephemeris=ephemeris,
            topology=topology,
        )
    for routing, summary in summaries.items():
        assert summary["ledger"]["packets"][0] == len(sticky_trace), routing
        assert summary["steady_path_switches"] == 0
        assert summary["steady_delivered_with_prev_in_flow"] == 16
    reference = summaries["shortest_delay"]
    for routing in ("ddv",):
        candidate = summaries[routing]
        assert candidate["ledger"] == reference["ledger"]
        assert candidate["mean_delay_s"] == pytest.approx(reference["mean_delay_s"])
        assert candidate["max_delay_s"] == pytest.approx(reference["max_delay_s"])
        assert candidate["steady_fate_packets"] == reference["steady_fate_packets"]


def test_native_advertise_visible_egress_binding_runs():
    core = _native_core()
    bound = config_api.bind_config(
        {
            "access": {
                "flow_ingress_mode": "flow_sticky_geometry",
                "max_ingress_beams": 6,
            },
            "control": {"advertise_visible_egress": True},
        }
    )
    assert bound.sim_config.control.advertise_visible_egress is True
    assert int(bound.sim_config.access.max_ingress_beams) == 6
    assert bound.sim_config.access.flow_ingress_mode == core.FlowIngressMode.flow_sticky_geometry

    ephemeris = _static_ephemeris(core, (-15.0, -5.0, 5.0, 15.0))
    adjacency = [[None, None, None, None] for _ in range(4)]
    for sat in range(3):
        adjacency[sat][2] = sat + 1
        adjacency[sat + 1][3] = sat
    topology = core.Topology(adjacency)
    config = _ingress_config(
        duration_s=0.35,
        access={
            "flow_ingress_mode": "flow_sticky_geometry",
            "max_ingress_beams": 4,
        },
    )
    config["control"] = {
        "enabled": True,
        "interval_s": 0.05,
        "ttl_s": 0.5,
        "vis_k": 2,
        "advertise_visible_egress": True,
    }
    arrivals = [
        {"emit_time_s": 0.1, "src_cell": 0, "dst_cell": 1,
         "bits": 12000, "flow_id": flow}
        for flow in range(8)
    ]
    summary = runner.run_policy(
        config,
        [(0.0, 0.0), (0.0, 2.0)],
        arrivals,
        ephemeris=ephemeris,
        topology=topology,
    )
    assert summary["ledger"]["packets"][0] == len(arrivals)
    assert summary["control"]["received"] > 0


def test_full_graph_mcf_max_throughput_exact_graphs():
    lp = _mcf()
    parallel = (
        lp.Link("p1", "a", "b", 3.0),
        lp.Link("p2", "a", "b", 7.0),
    )
    result = lp.solve_full_graph_mcf(
        parallel, (lp.Commodity("od", "a", "b", 10.0),)
    )
    assert result.bound_kind == "full_graph_upper_bound"
    assert result.objective == "max_throughput"
    assert result.status == "optimal"
    assert result.accepted_bps == pytest.approx(10.0)
    assert result.unmet_demand_bps == pytest.approx(0.0)
    assert result.delivery_upper_bound == pytest.approx(1.0)
    assert result.max_link_utilization == pytest.approx(1.0)
    assert result.concurrent_flow_ratio is None
    assert result.min_mlu is None
    loads = {row.link_id: row.load_bps for row in result.link_loads}
    assert loads["p1"] == pytest.approx(3.0)
    assert loads["p2"] == pytest.approx(7.0)

    asymmetric = (
        lp.Link("ab", "a", "b", 10.0),
        lp.Link("bd", "b", "d", 4.0),
        lp.Link("ac", "a", "c", 5.0),
        lp.Link("cd", "c", "d", 10.0),
    )
    result = lp.solve_full_graph_mcf(
        asymmetric, (lp.Commodity("od", "a", "d", 20.0),)
    )
    assert result.accepted_bps == pytest.approx(9.0)
    assert result.unmet_demand_bps == pytest.approx(11.0)
    assert result.delivery_upper_bound == pytest.approx(9.0 / 20.0)
    assert result.max_link_utilization == pytest.approx(1.0)

    mixed = (
        lp.Link("ab", "a", "b", 8.0),
        lp.Link("cd", "c", "d", 5.0),
    )
    commodities = (
        lp.Commodity("duplicate-1", "a", "b", 4.0),
        lp.Commodity("duplicate-2", "a", "b", 6.0),
        lp.Commodity("reachable", "c", "d", 5.0),
        lp.Commodity("unreachable", "e", "f", 7.0),
        lp.Commodity("self", "a", "a", 3.0),
    )
    result = lp.solve_full_graph_mcf(mixed, commodities)
    assert result.total_demand_bps == pytest.approx(25.0)
    # Merged a->b (10) is capped at 8, c->d takes 5, e->f is unreachable,
    # and self a->a is direct 3 without consuming link capacity.
    assert result.accepted_bps == pytest.approx(16.0)
    assert result.unmet_demand_bps == pytest.approx(9.0)
    assert result.delivery_upper_bound == pytest.approx(16.0 / 25.0)


def test_full_graph_upper_bound_beats_k10_on_twelve_disjoint_paths():
    lp = _mcf()
    links = []
    for index in range(12):
        links.append(lp.Link(f"s{index}", "s", f"m{index}", 1.0))
        links.append(lp.Link(f"t{index}", f"m{index}", "t", 1.0))
    links = tuple(links)
    commodities = (lp.Commodity("od", "s", "t", 12.0),)
    lower = lp.solve_snapshot(
        links, commodities, objective="max_throughput", k=10
    )
    upper = lp.solve_full_graph_mcf(links, commodities)
    assert lower.accepted_bps == pytest.approx(10.0)
    assert upper.accepted_bps == pytest.approx(12.0)
    assert upper.accepted_bps > lower.accepted_bps
    assert upper.delivery_upper_bound >= lower.accepted_bps / lower.total_demand_bps


@pytest.mark.parametrize("unit", [1.0, 1e6])
@pytest.mark.parametrize("peak", [20.0, 160.0])
def test_concurrent_flow_shared_network_rate_units(unit, peak):
    # A direct arc per pair witnesses the ingress cut bound. With unscaled
    # bit/s demands HiGHS can report the all-zero solution as optimal.
    lp = _mcf()
    links = [
        lp.Link(f"{i}-{j}", str(i), str(j), 100 * unit)
        for i in range(3) for j in range(3) if i != j
    ] + [
        lp.Link(f"in{i}", f"s{i}", str(i), 80 * unit) for i in range(3)
    ]
    demands = [
        lp.Commodity(str(i), f"s{i}", str((i + 1) % 3), (peak - i) * unit)
        for i in range(3)
    ]
    result = lp.solve_full_graph_mcf(links, demands, objective="max_concurrent_flow")
    ratio = 80 / peak
    assert result.concurrent_flow_ratio == pytest.approx(ratio)
    assert result.min_mlu == pytest.approx(1 / ratio)
    assert result.delivery_upper_bound == pytest.approx(min(1, ratio))
    assert result.accepted_bps == pytest.approx((3 * peak - 3) * unit * min(1, ratio))
    loads = {row.link_id: row.load_bps for row in result.link_loads}
    for i in range(3):
        assert loads[f"in{i}"] == pytest.approx((peak - i) * unit * min(1, ratio))
    assert result.max_link_utilization <= 1 + 1e-9


def test_full_graph_mcf_max_concurrent_flow_exact_and_disconnected():
    lp = _mcf()
    links = (lp.Link("ab", "a", "b", 10.0),)
    spare = lp.solve_full_graph_mcf(
        links,
        (lp.Commodity("od", "a", "b", 5.0),),
        objective="max_concurrent_flow",
    )
    assert spare.objective == "max_concurrent_flow"
    assert spare.concurrent_flow_ratio == pytest.approx(2.0)
    assert spare.min_mlu == pytest.approx(0.5)
    assert spare.accepted_bps == pytest.approx(5.0)
    assert spare.unmet_demand_bps == pytest.approx(0.0)
    assert spare.delivery_upper_bound == pytest.approx(1.0)
    assert spare.max_link_utilization == pytest.approx(0.5)
    assert spare.link_loads[0].load_bps == pytest.approx(5.0)

    overloaded = lp.solve_full_graph_mcf(
        links,
        (lp.Commodity("od", "a", "b", 20.0),),
        objective="max_concurrent_flow",
    )
    assert overloaded.concurrent_flow_ratio == pytest.approx(0.5)
    assert overloaded.min_mlu == pytest.approx(2.0)
    assert overloaded.accepted_bps == pytest.approx(10.0)
    assert overloaded.delivery_upper_bound == pytest.approx(0.5)
    assert overloaded.max_link_utilization == pytest.approx(1.0)

    disconnected = lp.solve_full_graph_mcf(
        (
            lp.Link("ab", "a", "b", 10.0),
            lp.Link("cd", "c", "d", 10.0),
        ),
        (
            lp.Commodity("self", "a", "a", 3.0),
            lp.Commodity("lost", "a", "d", 5.0),
        ),
        objective="max_concurrent_flow",
    )
    assert disconnected.concurrent_flow_ratio == 0.0
    assert disconnected.min_mlu == math.inf
    assert disconnected.accepted_bps == pytest.approx(3.0)
    assert disconnected.unmet_demand_bps == pytest.approx(5.0)
    assert disconnected.delivery_upper_bound == pytest.approx(3.0 / 8.0)
    assert disconnected.max_link_utilization == 0.0
    assert all(row.load_bps == 0.0 for row in disconnected.link_loads)


def test_full_graph_mcf_aggregation_axis_equivalence():
    lp = _mcf()
    # Two sources share one target: destination aggregation is selected.
    links = (
        lp.Link("ab", "a", "b", 4.0),
        lp.Link("bd", "b", "d", 6.0),
        lp.Link("cd", "c", "d", 7.0),
        lp.Link("ac", "a", "c", 5.0),
    )
    commodities = (
        lp.Commodity("ad", "a", "d", 8.0),
        lp.Commodity("cd", "c", "d", 6.0),
    )
    destination = lp.solve_full_graph_mcf(links, commodities)
    assert destination.aggregation_axis == "destination"
    assert destination.num_groups == 1

    reversed_links = tuple(
        lp.Link(link.link_id + "-r", link.head, link.tail, link.capacity_bps)
        for link in links
    )
    reversed_commodities = tuple(
        lp.Commodity(c.commodity_id + "-r", c.target, c.source, c.demand_bps)
        for c in commodities
    )
    source = lp.solve_full_graph_mcf(reversed_links, reversed_commodities)
    assert source.aggregation_axis == "source"
    assert source.num_groups == 1
    assert source.accepted_bps == pytest.approx(destination.accepted_bps)
    assert source.unmet_demand_bps == pytest.approx(destination.unmet_demand_bps)
    assert source.max_link_utilization == pytest.approx(
        destination.max_link_utilization
    )
    dst_loads = {row.link_id: row.load_bps for row in destination.link_loads}
    src_loads = {row.link_id: row.load_bps for row in source.link_loads}
    for link_id, load in dst_loads.items():
        assert src_loads[link_id + "-r"] == pytest.approx(load)

    for objective in ("max_throughput", "max_concurrent_flow"):
        first = lp.solve_full_graph_mcf(
            links, commodities, objective=objective
        )
        second = lp.solve_full_graph_mcf(
            reversed_links, reversed_commodities, objective=objective
        )
        if objective == "max_throughput":
            assert first.accepted_bps == pytest.approx(second.accepted_bps)
        else:
            assert first.concurrent_flow_ratio == pytest.approx(
                second.concurrent_flow_ratio
            )
            assert first.min_mlu == pytest.approx(second.min_mlu)


def test_capacity_snapshot_multi_access_respects_shared_aggregate_caps():
    lp = _mcf()
    snapshot = scenarios.build_capacity_snapshot(
        "S1_gravity_corridor",
        scale="tier1_66",
        pairs=[("new-york", "london"), ("new-york", "paris")],
        snapshot_s=0.0,
        multi_access_snapshot=True,
        flow_ingress_mode="flow_sticky_geometry",
        multi_egress_anycast=True,
    )
    links_by_id = {link.link_id: link for link in snapshot.links}
    visible_sources = snapshot.metadata["visible_satellites_by_city"]
    uplink_bps = snapshot.metadata["access_mbps"] * 1e6
    downlink_bps = uplink_bps

    origin_edges = [
        link for link in snapshot.links
        if link.tail == "origin:new-york"
    ]
    assert len(origin_edges) == 1
    assert origin_edges[0].link_id == "uplink_agg:new-york"
    assert origin_edges[0].head == "uplink_tx:new-york"
    assert origin_edges[0].capacity_bps == pytest.approx(uplink_bps)
    beam_edges = [
        link for link in snapshot.links
        if link.tail == "uplink_tx:new-york"
    ]
    assert {link.head for link in beam_edges} == {
        str(sat) for sat in visible_sources["new-york"]
    }
    assert len(beam_edges) == len(visible_sources["new-york"])
    assert "city:new-york" not in {link.head for link in snapshot.links}
    assert "city:new-york" not in {link.tail for link in snapshot.links}

    for target in ("london", "paris"):
        for sat in visible_sources[target]:
            shared = links_by_id[f"downlink_agg:{sat}"]
            assert shared.tail == str(sat)
            assert shared.head == f"downlink_tx:{sat}"
            assert shared.capacity_bps == pytest.approx(downlink_bps)
            edge = links_by_id[f"downlink:{sat}:{target}"]
            assert edge.tail == f"downlink_tx:{sat}"
            assert edge.head == f"sink:{target}"
    for sat in {sat for target in ("london", "paris")
                for sat in visible_sources[target]}:
        shared_edges = [
            link for link in snapshot.links
            if link.link_id == f"downlink_agg:{sat}"
        ]
        assert len(shared_edges) == 1

    result = lp.solve_full_graph_mcf(snapshot.links, snapshot.commodities)
    assert result.status == "optimal"
    assert 0.0 <= result.accepted_bps <= uplink_bps + 1e-6
    assert result.accepted_bps > 0.0
    assert result.total_demand_bps <= 2.0 * uplink_bps + 1e-6


def test_max_subflow_mbps_splits_peak_rate_and_preserves_legacy_digest():
    kwargs = dict(
        seed=11,
        duration_s=20.0,
        load_mbps=120.0,
        corridor_pairs=[("new-york", "london")],
    )
    legacy = scenarios.build_scenario("S1_gravity_corridor", **kwargs)
    explicit_none = scenarios.build_scenario(
        "S1_gravity_corridor", **kwargs, max_subflow_mbps=None
    )
    assert explicit_none.data_digest() == legacy.data_digest()

    split = scenarios.build_scenario(
        "S1_gravity_corridor", **kwargs, max_subflow_mbps=50.0
    )
    assert len(split.arrivals) == len(legacy.arrivals)
    flow_ids = sorted({row.flow_id for row in split.arrivals})
    assert flow_ids == [0, 1, 2]
    bits_by_flow = {flow: 0 for flow in flow_ids}
    for row in split.arrivals:
        bits_by_flow[row.flow_id] += row.bits
    for flow in flow_ids:
        mean_mbps = bits_by_flow[flow] / kwargs["duration_s"] / 1_000_000.0
        assert mean_mbps <= 50.0
    assert split.data_digest() != legacy.data_digest()

    independent = scenarios.build_scenario(
        "S1_gravity_corridor",
        **kwargs,
        max_subflow_mbps=50.0,
        flow_assignment="independent_poisson",
    )
    independent_ids = sorted({row.flow_id for row in independent.arrivals})
    assert independent_ids == [0, 1, 2]

    for bad in (0.0, -1.0, math.nan, math.inf, True, "50"):
        with pytest.raises(scenarios.ScenarioError, match="max_subflow_mbps"):
            scenarios.build_scenario(
                "S1_gravity_corridor", **kwargs, max_subflow_mbps=bad
            )


def test_s9_and_s10_disjoint_flow_ids_under_variable_subflows():
    s9 = scenarios.build_scenario(
        "S9_hotspot_shift_overflow",
        seed=3,
        duration_s=46.0,
        warmup_s=1.0,
        load_mbps=10.0,
        max_subflow_mbps=1.0,
    )
    phase_flows = [set(), set(), set()]
    for row in s9.arrivals:
        if row.emit_time_s < 25.0:
            phase_flows[0].add(row.flow_id)
        elif row.emit_time_s < 45.0:
            phase_flows[1].add(row.flow_id)
        else:
            phase_flows[2].add(row.flow_id)
    assert phase_flows[0].isdisjoint(phase_flows[1])
    assert phase_flows[0].isdisjoint(phase_flows[2])
    assert phase_flows[1].isdisjoint(phase_flows[2])
    assert max(row.flow_id for row in s9.arrivals) < 2**32

    s10 = scenarios.build_scenario(
        "S10_solar_rain_lfa",
        seed=3,
        duration_s=10.0,
        warmup_s=1.0,
        load_mbps=10.0,
        max_subflow_mbps=1.0,
    )
    normal, flood = s10, s10.variant("lfa_flood")
    normal_ids = {row.flow_id for row in s10.variant("no_disturbance").arrivals}
    # The flood arm contains both groups; every flow id stays in range.
    assert normal_ids
    flood_only = {
        row.flow_id for row in flood.arrivals
    } - normal_ids
    assert flood_only
    assert min(flood_only) > max(normal_ids)
    assert max(row.flow_id for row in flood.arrivals) < 2**32
    assert max(row.flow_id for row in normal.arrivals) < 2**32


def test_s6_transpolar_profile_validation_and_pat_exposure():
    with pytest.raises(scenarios.ScenarioError, match="od_profile"):
        scenarios.build_scenario(
            "S6_outage_resilience",
            duration_s=1.0,
            load_mbps=1.0,
            od_profile="unknown",
        )
    core = _native_core()
    del core
    kwargs = dict(
        scale="tier1p5_588",
        seed=17,
        duration_s=20.0,
        warmup_s=1.0,
        load_mbps=70.0,
        od_profile="transpolar",
    )
    bundle = scenarios.build_scenario("S6_outage_resilience", **kwargs)
    city_ids = {city.id for city in bundle.cities}
    assert {"anchorage", "reykjavik", "oslo", "helsinki"} <= city_ids
    trace = [row.as_mapping() for row in bundle.arrivals]
    summaries = {}
    for acquisition in (0.0, 1.5):
        cfg = copy.deepcopy(bundle.config)
        cfg["orbit"]["polar_lat_threshold_deg"] = 68.0
        cfg["orbit"]["epoch_s"] = 20.0
        cfg["orbit"]["isl_pat_acquisition_s"] = acquisition
        summaries[acquisition] = runner.run_policy(
            cfg, bundle.cells, trace
        )
    baseline = summaries[0.0]
    pat = summaries[1.5]
    assert pat["pat_started"] > 0 or pat["pat_completed"] > 0
    differs = (
        baseline["ledger"] != pat["ledger"]
        or baseline["steady_fate_packets"] != pat["steady_fate_packets"]
        or not math.isclose(
            baseline["mean_delay_s"],
            pat["mean_delay_s"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            baseline["max_delay_s"],
            pat["max_delay_s"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    )
    assert differs


def test_s2_microburst_respects_max_subflow_mbps_and_updates_metadata():
    """S2 must split elephants above max_subflow_mbps and update flow-ID metadata."""
    base = scenarios.build_scenario(
        "S2_microburst_aqm",
        scale="tier1_66",
        seed=7,
        duration_s=2.0,
        flow_count=5,
        elephant_total_mbps=115.0,
    )
    capped = scenarios.build_scenario(
        "S2_microburst_aqm",
        scale="tier1_66",
        seed=7,
        duration_s=2.0,
        flow_count=5,
        elephant_total_mbps=115.0,
        max_subflow_mbps=50.0,
    )
    assert base.metadata["elephant_flow_ids"] == [0]
    assert base.metadata["mice_flow_ids"] == [1, 2, 3, 4]
    # 115 Mbps / 50 Mbps -> ceil = 3 elephant subflows, 4 mice flows unchanged.
    assert capped.metadata["elephant_flows"] == 3
    assert capped.metadata["mice_flows"] == 4
    assert capped.metadata["flow_count"] == 7
    assert capped.metadata["elephant_flow_ids"] == [0, 1, 2]
    assert capped.metadata["mice_flow_ids"] == [3, 4, 5, 6]
    for variant in capped.variants:
        assert variant.metadata["elephant_flow_ids"] == [0, 1, 2]
        assert variant.metadata["mice_flow_ids"] == [3, 4, 5, 6]
    bits_by_flow: dict[int, int] = {}
    for row in capped.arrivals:
        bits_by_flow[row.flow_id] = bits_by_flow.get(row.flow_id, 0) + row.bits
    # All 3 split elephant subflows receive traffic (~38.3 Mbps each, well below 50 Mbps).
    for fid in (0, 1, 2):
        rate_mbps = bits_by_flow.get(fid, 0) / (2.0 * 1_000_000.0)
        assert 20.0 < rate_mbps < 55.0
