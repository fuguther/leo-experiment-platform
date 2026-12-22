"""CPU-only unit tests for the read-only scenario audit probe."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from leo_fast import scenarios
from leo_fast.ephemeris import EphemerisData, TopologyData
from leo_fast.scenario_audit import (
    audit_clean12_cases,
    audit_ephemeris_static_topology,
    audit_scenario_bundle,
    render_markdown,
)


def _native_compatible(module) -> bool:
    control_cls = getattr(module, "ControlConfig", None)
    if control_cls is None or not hasattr(module, "Simulation"):
        return False
    control = control_cls()
    return hasattr(control, "enable_ddv") and hasattr(control, "extra_aoi_lag_s")


def _ensure_native_core() -> bool:
    loaded = sys.modules.get("_leo_core")
    if loaded is not None:
        return _native_compatible(loaded)
    try:
        import _leo_core  # noqa: F401
    except ImportError:
        pass
    else:
        return _native_compatible(_leo_core)
    from importlib.machinery import EXTENSION_SUFFIXES

    workspace = Path(__file__).resolve().parents[2]
    for root in (workspace, *workspace.parents):
        for relative in (
            "out/build-release/python",
            "out/cpp20-v21-release/python",
            "out/v21-release/python",
        ):
            directory = root / relative
            if not directory.is_dir():
                continue
            for suffix in EXTENSION_SUFFIXES:
                candidate = directory / f"_leo_core{suffix}"
                if not candidate.is_file():
                    continue
                spec = importlib.util.spec_from_file_location("_leo_core", candidate)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                try:
                    spec.loader.exec_module(module)
                except (ImportError, OSError):
                    continue
                if not _native_compatible(module):
                    continue
                sys.modules["_leo_core"] = module
                return True
    return False


def test_static_topology_drift_hand_calculation():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    positions = np.array(
        [
            [6371.0, 0.0, 0.0],
            [6471.0, 0.0, 0.0],
            [6571.0, 0.0, 0.0],
            [6671.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    second = positions.copy()
    second[3] = np.array([7671.0, 0.0, 0.0])
    ephemeris = EphemerisData(
        dt_s=1.0,
        start_utc=start,
        satellite_ids=("S0", "S1", "S2", "S3"),
        ecef_km=np.stack([positions, second], axis=0),
    )
    topology = TopologyData(
        satellites=4,
        edges=((0, 1, 100.0), (1, 2, 100.0), (2, 3, 100.0)),
        max_degree=2,
        max_range_km=150.0,
    )

    result = audit_ephemeris_static_topology(
        ephemeris, topology, max_range_km=150.0
    )
    assert result["edge_count"] == 3
    assert result["steps"] == 2
    assert result["over_range_edge_time_fraction"] == pytest.approx(1.0 / 6.0)
    assert result["worst_step"] == 1
    assert result["worst_step_over_range_fraction"] == pytest.approx(1.0 / 3.0)
    assert result["components_t0"] == 1
    assert result["largest_component_fraction_t0"] == pytest.approx(1.0)
    assert result["components_worst_step"] == 2
    assert result["largest_component_fraction_worst_step"] == pytest.approx(0.75)


def test_outage_exposure_hand_calculation():
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=10.0,
        warmup_s=2.0,
        load_mbps=10.0,
        corridor_pairs=[("new-york", "london")],
    )
    known_outages = (
        scenarios.Outage("isl", 0, 1.0, 2.5, 0.0),
        scenarios.Outage("gsl", 0, 3.0, 5.0, 0.25),
        scenarios.Outage("isl", 6, 2.0, 3.0, 0.0),
    )
    bundle = replace(bundle, outages=known_outages)
    report = audit_scenario_bundle(bundle, case_id="hand_calc")

    outages = report["outages"]
    # 66 satellites x 4 ISL slots = 264 directed ISL links, plus 50 cells.
    assert outages["directed_isl_links"] == 264
    assert outages["gsl_links"] == 50
    assert outages["total_links"] == 314
    assert outages["total_edge_seconds"] == pytest.approx(314 * 10.0)
    assert outages["outage_edge_seconds"] == pytest.approx(1.5 + 2.0 + 1.0)
    assert outages["exposure_ratio"] == pytest.approx(4.5 / (314 * 10.0))
    assert outages["affected_links"] == 3
    assert outages["affected_link_fraction"] == pytest.approx(3 / 314.0)
    assert outages["min_rate_scale"] == pytest.approx(0.0)
    json.dumps(report, allow_nan=False)


def test_node_outage_expands_incident_isls_and_overlapping_scales_multiply():
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=10.0,
        warmup_s=2.0,
        load_mbps=10.0,
        corridor_pairs=[("new-york", "london")],
    )
    # Satellite 0 in tier1_66 (6 planes x 11 sats, grid_4isl) has 4 outgoing and
    # 4 incoming directed ISLs = 8 incident directed ISLs.  Adding an explicit
    # ISL outage on directed edge 0 (0->north) overlapping [2, 4] must not
    # double-count edge-seconds, and overlapping attenuations on gsl 0 must
    # multiply (0.5 * 0.5 = 0.25) instead of taking min(0.5, 0.5).
    outages = (
        scenarios.Outage("node", 0, 1.0, 3.0, 0.4),
        scenarios.Outage("isl", 0, 2.0, 4.0, 0.8),
        scenarios.Outage("gsl", 0, 1.0, 4.0, 0.5),
        scenarios.Outage("gsl", 0, 2.0, 5.0, 0.5),
    )
    report = audit_scenario_bundle(replace(bundle, outages=outages), case_id="node_mult")
    out = report["outages"]
    # 7 incident ISLs down for 2.0s + ISL 0 down for union([1,3],[2,4])=3.0s = 17.0s.
    assert out["isl_affected_links"] == 8
    assert out["isl_outage_edge_seconds"] == pytest.approx(17.0)
    assert out["gsl_affected_links"] == 1
    assert out["gsl_outage_edge_seconds"] == pytest.approx(4.0)
    assert out["affected_links"] == 9
    assert out["outage_edge_seconds"] == pytest.approx(21.0)
    assert out["node_affected_count"] == 1
    assert out["node_outage_seconds"] == pytest.approx(2.0)
    # Effective scales: gsl 0 on [2,4] has 0.5*0.5=0.25; isl 0 on [2,3] has 0.4*0.8=0.32.
    assert out["min_rate_scale"] == pytest.approx(0.25)


def test_offered_pressure_exceeds_one_under_overload_and_rain_boundary_tolerance():
    # Offered load of 180 Mbps on a 100 Mbps ISL corridor must report offered
    # bottleneck pressure > 1.0 and saturation multiplier < 1.0.
    overload = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=2.0,
        warmup_s=0.5,
        load_mbps=180.0,
        corridor_pairs=[("new-york", "london")],
    )
    report = audit_scenario_bundle(overload, case_id="overload")
    assert report["scaling"]["bdp_packets"] is None
    ref = report["demand"]["reference_route"]
    assert ref["offered_bottleneck_edge_pressure"] is not None
    assert ref["offered_bottleneck_edge_pressure"] > 1.4
    assert ref["bottleneck_edge_pressure"] == pytest.approx(
        ref["offered_bottleneck_edge_pressure"]
    )
    assert ref["estimated_saturation_load_multiplier"] is not None
    assert ref["estimated_saturation_load_multiplier"] < 0.75

    # Rain storm coupled to a 60s steady window where boundary steps with
    # scale >= 0.995 are omitted (storm_start=2.5, storm_end=61.5, step=0.5s).
    rain_bundle = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=7,
        duration_s=62.0,
        warmup_s=2.0,
        load_mbps=1.0,
        outage_profile="rain_fade",
    )
    rain_report = audit_scenario_bundle(rain_bundle, case_id="rain_long")
    assert rain_report["outages"]["rain_fade"]["detected"] is True
    assert rain_report["outages"]["storm_duration_bound_to_steady_window"] is True

    # Weak storm (rain_min_scale=0.95) still generated on [2, 62] has ~81.7%
    # coverage because more boundary steps exceed 0.995, yet remains coupled.
    weak_rain = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=7,
        duration_s=62.0,
        warmup_s=2.0,
        load_mbps=1.0,
        outage_profile="rain_fade",
        rain_min_scale=0.95,
    )
    weak_report = audit_scenario_bundle(weak_rain, case_id="rain_weak")
    assert weak_report["outages"]["storm_duration_bound_to_steady_window"] is True

    # Independently generated storm on [4, 60] inserted into a [2, 62] steady
    # window must be detected as NOT bound to the steady window.
    decoupled_src = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=7,
        duration_s=60.0,
        warmup_s=4.0,
        load_mbps=1.0,
        outage_profile="rain_fade",
    )
    decoupled_bundle = replace(rain_bundle, outages=decoupled_src.outages)
    decoupled_report = audit_scenario_bundle(decoupled_bundle, case_id="rain_decoupled")
    assert decoupled_report["outages"]["storm_duration_bound_to_steady_window"] is False

    # Metadata whose generator parameters yield zero qualifying (<0.995) steps
    # (rain_min_scale=0.999) must return False even if a full-window GSL interval
    # is injected manually.
    empty_meta = dict(rain_bundle.metadata)
    empty_meta["rain_min_scale"] = 0.999
    empty_rain = replace(
        rain_bundle,
        metadata=empty_meta,
        outages=(scenarios.Outage("gsl", 0, 2.0, 62.0, 0.9),),
    )
    empty_report = audit_scenario_bundle(empty_rain, case_id="rain_empty_expected")
    assert empty_report["outages"]["storm_duration_bound_to_steady_window"] is False


def test_offered_reference_route_excludes_unavailable_isls_and_never_substitutes_transmitted():
    from leo_fast.scenario_audit import (
        _reference_route_from_summary,
        _satellite_positions_km,
    )

    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=2.0,
        warmup_s=0.5,
        load_mbps=1.0,
        corridor_pairs=[("sao-paulo", "kinshasa")],
    )
    report = audit_scenario_bundle(bundle, case_id="sp_kinshasa")
    ref = report["demand"]["reference_route"]
    edge = ref["offered_bottleneck_edge"]
    assert edge is not None
    sat_pos = _satellite_positions_km(bundle, bundle.config, at_s=1.25)
    assert sat_pos is not None
    dist_km = float(np.linalg.norm(sat_pos[edge[0]] - sat_pos[edge[1]]))
    orbit = bundle.config["orbit"]
    limit_km = max(float(orbit["max_isl_intra_km"]), float(orbit["max_isl_inter_km"]))
    assert dist_km < limit_km
    assert edge != [28, 39]

    # Direct synthetic fixtures enforcing each geometry.cpp:827-884 predicate and
    # ephemeris linear interpolation independently:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cells_2 = (
        scenarios.City(
            id="c0",
            name="C0",
            region="R",
            lat_deg=0.0,
            lon_deg=0.0,
            population_millions=1.0,
            utc_offset_h=0.0,
        ),
        scenarios.City(
            id="c1",
            name="C1",
            region="R",
            lat_deg=0.0,
            lon_deg=30.0,
            population_millions=1.0,
            utc_offset_h=0.0,
        ),
    )
    arrivals_2 = (scenarios.Arrival(0.5, 0, 1, 12_000, 0),)

    def _synth_bundle(
        ecef: np.ndarray,
        *,
        cells=cells_2,
        max_isl_intra_km: float = 20_000.0,
        max_isl_inter_km: float = 20_000.0,
        topo_max_range_km: float = 20_000.0,
        geometry_loss: bool = False,
        polar_lat_threshold_deg: float = 90.0,
    ):
        eph = EphemerisData(
            dt_s=1.0,
            start_utc=start,
            satellite_ids=("S0", "S1"),
            ecef_km=ecef,
        )
        topo = TopologyData(
            satellites=2,
            edges=((0, 1, float(np.linalg.norm(ecef[0, 0] - ecef[0, 1]))),),
            max_degree=4,
            max_range_km=topo_max_range_km,
        )
        cfg = {
            "duration_s": 1.0,
            "warmup_s": 0.0,
            "routing": "shortest_delay",
            "orbit": {
                "satellites": 2,
                "planes": 1,
                "geometry_loss": geometry_loss,
                "max_isl_intra_km": max_isl_intra_km,
                "max_isl_inter_km": max_isl_inter_km,
                "polar_lat_threshold_deg": polar_lat_threshold_deg,
            },
            "links": {
                "isl": {"constant_bps": 100_000_000, "buffer_bits": 1_000_000},
                "uplink": {"constant_bps": 100_000_000, "buffer_bits": 1_000_000},
                "downlink": {"constant_bps": 100_000_000, "buffer_bits": 1_000_000},
            },
        }
        return type(
            "Bundle",
            (),
            {
                "config": cfg,
                "cities": cells,
                "arrivals": arrivals_2,
                "outages": (),
                "ephemeris": eph,
                "topology": topo,
                "metadata": {},
            },
        )()

    # (a) Orbit range limit (6000 km) rejects a 6100 km ISL even when topology.max_range_km=6500,
    # in BOTH topology audit and offered reference route.
    p_range = np.array(
        [[[6921.0, 0.0, 0.0], [6921.0, 6100.0, 0.0]]] * 2, dtype=np.float64
    )
    cells_range = (
        cells_2[0],
        scenarios.City(
            id="c1",
            name="C1",
            region="R",
            lat_deg=0.0,
            lon_deg=45.0,
            population_millions=1.0,
            utc_offset_h=0.0,
        ),
    )
    rep_range = audit_scenario_bundle(
        _synth_bundle(
            p_range,
            cells=cells_range,
            max_isl_intra_km=6000.0,
            topo_max_range_km=6500.0,
        ),
        case_id="range_reject",
    )
    assert rep_range["topology"]["max_range_km"] == pytest.approx(6000.0)
    assert rep_range["topology"]["over_range_edge_time_fraction"] == pytest.approx(1.0)
    assert rep_range["demand"]["reference_route"]["offered_bottleneck_edge"] is None
    assert rep_range["demand"]["reference_route"]["offered_bottleneck_edge_pressure"] == 0.0
    rep_range_ok = audit_scenario_bundle(
        _synth_bundle(
            p_range,
            cells=cells_range,
            max_isl_intra_km=6200.0,
            topo_max_range_km=6500.0,
        ),
        case_id="range_allow",
    )
    assert rep_range_ok["topology"]["over_range_edge_time_fraction"] == pytest.approx(0.0)
    assert rep_range_ok["demand"]["reference_route"]["offered_bottleneck_edge"] == [0, 1]

    # (b) Linear interpolation at t=0.5 catches midpoint Earth occlusion even when
    # endpoints at t=0 (y=+6500 > 6371) and t=1 (y=-6500, norm 6500 > 6371) both clear Earth,
    # while both satellites remain directly overhead their cells (elev=90 deg > 10 deg).
    p_occ = np.array(
        [
            [[6500.0, 6500.0, 0.0], [-6500.0, 6500.0, 0.0]],
            [[6500.0, -6500.0, 0.0], [-6500.0, -6500.0, 0.0]],
        ],
        dtype=np.float64,
    )
    cells_occ = (
        cells_2[0],
        scenarios.City(
            id="c1",
            name="C1",
            region="R",
            lat_deg=0.0,
            lon_deg=180.0,
            population_millions=1.0,
            utc_offset_h=0.0,
        ),
    )
    rep_occ = audit_scenario_bundle(
        _synth_bundle(p_occ, cells=cells_occ, geometry_loss=True),
        case_id="occ_reject",
    )
    assert rep_occ["demand"]["reference_route"]["offered_bottleneck_edge"] is None
    rep_occ_off = audit_scenario_bundle(
        _synth_bundle(p_occ, cells=cells_occ, geometry_loss=False),
        case_id="occ_allow_when_off",
    )
    assert rep_occ_off["demand"]["reference_route"]["offered_bottleneck_edge"] == [0, 1]

    # (c) Polar latitude threshold rejects an ISL when interpolated midpoint latitude
    # (~14.2 deg at t=0.5) exceeds threshold (10 deg), even though t=0 is ~4.1 deg.
    p_pol = np.array(
        [
            [[6921.0, 0.0, 500.0], [6000.0, 3464.0, 500.0]],
            [[6921.0, 0.0, 3000.0], [6000.0, 3464.0, 3000.0]],
        ],
        dtype=np.float64,
    )
    rep_pol = audit_scenario_bundle(
        _synth_bundle(p_pol, polar_lat_threshold_deg=10.0),
        case_id="polar_reject",
    )
    assert rep_pol["demand"]["reference_route"]["offered_bottleneck_edge"] is None
    rep_pol_ok = audit_scenario_bundle(
        _synth_bundle(p_pol, polar_lat_threshold_deg=90.0),
        case_id="polar_allow",
    )
    assert rep_pol_ok["demand"]["reference_route"]["offered_bottleneck_edge"] == [0, 1]

    # (d) Markdown header explicitly labels offered bottleneck demand pressure.
    md = render_markdown({"cases": {"sp_kinshasa": report}})
    assert "参考瓶颈需求压力" in md
    assert "参考峰值利用率" not in md

    # (e) Walker ECEF formula matches geometry.cpp/scenarios.py (epoch_s, walker='star',
    # and Earth rotation) to sub-meter precision.
    star_cfg = {
        "orbit": {
            "satellites": 12,
            "planes": 3,
            "altitude_km": 550.0,
            "inclination_deg": 86.4,
            "walker": "star",
            "epoch_s": 120.0,
        }
    }
    pos_star = _satellite_positions_km(type("B", (), {})(), star_cfg, at_s=29.0)
    assert pos_star is not None
    rt = scenarios._SpaceRuntime(
        scale="custom",
        satellites=12,
        planes=3,
        altitude_km=550.0,
        inclination_deg=86.4,
        ephemeris=None,
        topology=None,
    )
    expected_sub = scenarios._subpoints_at(rt, star_cfg, 29.0)
    for sat_idx, (exp_lat, exp_lon) in enumerate(expected_sub):
        x, y, z = pos_star[sat_idx]
        got_lat = math.degrees(math.atan2(float(z), math.hypot(float(x), float(y))))
        got_lon = math.degrees(math.atan2(float(y), float(x)))
        assert got_lat == pytest.approx(exp_lat, abs=1e-9)
        diff_lon = (got_lon - exp_lon + 180.0) % 360.0 - 180.0
        assert diff_lon == pytest.approx(0.0, abs=1e-9)

    # (f) Cell visibility enforces min_elevation_deg: a cell whose nearest satellite
    # sits below min_elevation_deg must remain unserved instead of fabricating an ISL path.
    p_low_el = np.array(
        [[[6921.0, 0.0, 0.0], [-6921.0, 0.0, 0.0]]] * 2, dtype=np.float64
    )
    cells_low = (
        cells_2[0],
        scenarios.City(
            id="c1",
            name="C1",
            region="R",
            lat_deg=0.0,
            lon_deg=90.0,  # 90 deg away from both satellites -> negative elevation
            population_millions=1.0,
            utc_offset_h=0.0,
        ),
    )
    rep_low = audit_scenario_bundle(
        _synth_bundle(p_low_el, cells=cells_low),
        case_id="low_elev_unserved",
    )
    assert rep_low["demand"]["reference_route"]["offered_bottleneck_edge"] is None
    assert rep_low["demand"]["reference_route"]["unserved_od_pair_count"] == 1
    assert rep_low["demand"]["reference_route"]["unserved_offered_mbps"] > 0.0

    # (g) DVB-S2X rain_fade access rate uses LinkBudget RF capacity (not leftover constant_bps=100).
    rain_dvbs2x = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=7,
        duration_s=5.0,
        warmup_s=1.0,
        load_mbps=20.0,
        outage_profile="rain_fade",
    )
    rep_dvbs2x = audit_scenario_bundle(rain_dvbs2x, case_id="dvbs2x_check")
    assert rep_dvbs2x["scaling"]["access_rate_model"] == "dvbs2x"
    assert rep_dvbs2x["scaling"]["access_mbps"] > 200.0
    assert rep_dvbs2x["scaling"]["access_dvbs2x_zenith_mbps"] > 700.0
    assert rep_dvbs2x["scaling"]["access_dvbs2x_horizon_mbps"] == pytest.approx(
        rep_dvbs2x["scaling"]["access_mbps"]
    )
    assert rep_dvbs2x["scaling"]["access_downlink_mbps"] > 200.0
    # Compare pressure against dead 100 Mbps constant_bps: must be < half.
    assert rep_dvbs2x["demand"]["access_pressure_ratio"] < (
        rep_dvbs2x["demand"]["max_cell_demand_mbps"] / 200.0
    )

    # (h) Per-edge inter-plane range limit in _audit_topology & strict positive margin (== rejected).
    p_inter = np.array(
        [[[6921.0, 0.0, 0.0], [6921.0, 1000.0, 0.0]]] * 2, dtype=np.float64
    )
    b_inter = _synth_bundle(
        p_inter,
        max_isl_intra_km=1200.0,
        max_isl_inter_km=900.0,
        topo_max_range_km=1500.0,
    )
    b_inter.config["orbit"]["planes"] = 2  # sat 0 in plane 0, sat 1 in plane 1 -> inter-plane!
    rep_inter = audit_scenario_bundle(b_inter, case_id="inter_plane_limit")
    assert rep_inter["topology"]["over_range_edge_time_fraction"] == pytest.approx(1.0)
    assert rep_inter["demand"]["reference_route"]["offered_bottleneck_edge"] is None
    # Exact equality dist == limit must also be marked over-range (matching geometry.cpp:830).
    b_eq = _synth_bundle(p_inter, max_isl_intra_km=1000.0, max_isl_inter_km=1000.0)
    rep_eq = audit_scenario_bundle(b_eq, case_id="exact_limit_eq")
    assert rep_eq["topology"]["over_range_edge_time_fraction"] == pytest.approx(1.0)

    # (i) DVB-S2X zero horizon capacity (e.g. 1200 km shell tier1p5_588) must NOT
    # fall back to zenith capacity, and zero-rate DVB-S2X ISL must NOT raise ZeroDivisionError.
    rain_588 = scenarios.build_scenario(
        "S6_outage_resilience",
        scale="tier1p5_588",
        seed=7,
        duration_s=5.0,
        warmup_s=1.0,
        load_mbps=5.0,
        outage_profile="rain_fade",
    )
    rep_588 = audit_scenario_bundle(rain_588, case_id="dvbs2x_588_horizon_zero")
    assert rep_588["scaling"]["access_dvbs2x_horizon_mbps"] == pytest.approx(0.0)
    assert rep_588["scaling"]["access_mbps"] == pytest.approx(0.0)
    assert rep_588["demand"]["access_pressure_ratio"] is None

    # (j) DVB-S2X ISL uses physical LinkBudget capacity (invariant to unused constant_bps)
    # and handles min_rate_bps above max capacity without ZeroDivisionError.
    rf = scenarios._dvbs2x_ka_access_rf()
    cells_inter = (
        cells_2[0],
        scenarios.City(
            id="c1",
            name="C1",
            region="R",
            lat_deg=0.0,
            lon_deg=8.2,
            population_millions=1.0,
            utc_offset_h=0.0,
        ),
    )
    b_isl_a = _synth_bundle(p_inter, cells=cells_inter, max_isl_intra_km=2000.0)
    b_isl_a.config["links"]["isl"] = {
        "rate_model": "dvbs2x",
        "constant_bps": 100_000_000,
        "buffer_bits": 1_000_000,
        "rf": dict(rf),
    }
    b_isl_b = _synth_bundle(p_inter, cells=cells_inter, max_isl_intra_km=2000.0)
    b_isl_b.config["links"]["isl"] = {
        "rate_model": "dvbs2x",
        "constant_bps": 200_000_000,
        "buffer_bits": 1_000_000,
        "rf": dict(rf),
    }
    rep_isl_a = audit_scenario_bundle(b_isl_a, case_id="dvbs2x_isl_a")
    rep_isl_b = audit_scenario_bundle(b_isl_b, case_id="dvbs2x_isl_b")
    p_a = rep_isl_a["demand"]["reference_route"]["offered_bottleneck_edge_pressure"]
    p_b = rep_isl_b["demand"]["reference_route"]["offered_bottleneck_edge_pressure"]
    assert p_a is not None and p_a == pytest.approx(p_b, rel=1e-12)
    assert p_a == pytest.approx(12_000.0 / 493_063_250.0, rel=1e-5)

    b_isl_zero = _synth_bundle(p_inter, cells=cells_inter, max_isl_intra_km=2000.0)
    rf_high = dict(rf)
    rf_high["min_rate_bps"] = 2_000_000_000.0
    b_isl_zero.config["links"]["isl"] = {
        "rate_model": "dvbs2x",
        "constant_bps": 100_000_000,
        "buffer_bits": 1_000_000,
        "rf": rf_high,
    }
    rep_isl_zero = audit_scenario_bundle(b_isl_zero, case_id="dvbs2x_isl_zero")
    assert rep_isl_zero["scaling"]["q_max_ms"] is None
    assert rep_isl_zero["demand"]["reference_route"]["offered_bottleneck_edge"] is None
    assert rep_isl_zero["demand"]["reference_route"]["unserved_od_pair_count"] == 1
    assert rep_isl_zero["demand"]["reference_route"]["unserved_offered_mbps"] == pytest.approx(
        12_000.0 / 1e6
    )

    # _reference_route_from_summary must also preserve unserved demand counters
    # when run_reference_sim=True replaces demand["reference_route"].
    sim_merged = _reference_route_from_summary(
        {"max_isl_utilization": 0.0, "steady_max_isl_utilization": 0.0, "mean_utilization": 0.0},
        offered=rep_isl_zero["demand"]["reference_route"],
    )
    assert sim_merged["unserved_od_pair_count"] == 1
    assert sim_merged["unserved_offered_mbps"] == pytest.approx(12_000.0 / 1e6)

    # Transmitted utilization must remain separate and never be substituted into
    # bottleneck_edge_pressure when offered pressure is unavailable.
    fake_summary = {
        "max_isl_utilization": 0.99,
        "steady_max_isl_utilization": 0.95,
        "mean_utilization": 0.4,
        "steady_isl_queue_drops": 12,
        "steady_access_queue_drops": 0,
    }
    separated = _reference_route_from_summary(
        fake_summary,
        offered={
            "offered_bottleneck_edge_pressure": 1.75,
            "offered_bottleneck_edge": [0, 1],
            "offered_bottleneck_mbps": 175.0,
        },
    )
    assert separated["bottleneck_edge_pressure"] == pytest.approx(1.75)
    assert separated["estimated_saturation_load_multiplier"] == pytest.approx(1.0 / 1.75)
    assert separated["transmitted_steady_peak_isl_utilization"] == pytest.approx(0.95)
    assert separated["bottleneck_link_utilization"] == pytest.approx(0.95)

    missing_offered = _reference_route_from_summary(fake_summary, offered=None)
    assert missing_offered["bottleneck_edge_pressure"] is None
    assert missing_offered["estimated_saturation_load_multiplier"] is None
    assert missing_offered["transmitted_steady_peak_isl_utilization"] == pytest.approx(0.95)


def test_lightweight_bundle_reference_sim_and_determinism():
    if not _ensure_native_core():
        pytest.skip("native _leo_core extension is not available")
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=0.5,
        warmup_s=0.1,
        load_mbps=20.0,
        corridor_pairs=[("new-york", "london")],
    )
    first = audit_scenario_bundle(
        bundle, case_id="lightweight", run_reference_sim=True
    )
    second = audit_scenario_bundle(
        bundle, case_id="lightweight", run_reference_sim=True
    )
    for key in ("case_id", "topology", "outages", "scaling", "demand", "reference_sim"):
        assert key in first
    assert first["case_id"] == "lightweight"
    json.dumps(first, allow_nan=False)
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        second, sort_keys=True, allow_nan=False
    )

    scaling = first["scaling"]
    assert scaling["buffer_bits"] > 0
    assert scaling["buffer_packets"] == pytest.approx(
        scaling["buffer_bits"] / 12000.0
    )
    assert math.isfinite(scaling["buffer_packets"]) and scaling["buffer_packets"] >= 0
    assert scaling["bdp_packets"] is None
    for field in (
        "isl_mbps",
        "access_mbps",
        "access_to_isl_ratio",
        "buffer_bits",
        "buffer_packets",
        "q_max_ms",
        "bdp_packets",
        "unbounded_queue_norm_bits_to_buffer_ratio",
        "duration_over_15s",
        "steady_s",
        "proc_delay_over_packet_serialization",
        "control_theoretical_overhead_fraction",
    ):
        value = scaling[field]
        assert value is None or (math.isfinite(value) and value >= 0), field

    demand = first["demand"]
    assert demand["arrival_count"] > 0
    assert demand["od_pair_count"] == 1
    assert demand["total_injected_mbps"] > 0
    assert demand["access_pressure_ratio"] >= 0
    assert demand["reference_route"]["status"] == "computed"
    assert demand["reference_route"]["bottleneck_edge_pressure"] is not None

    sim = first["reference_sim"]
    assert sim["conservation_error"] <= 1e-12
    for field in (
        "delivered_pct",
        "physical_unreachable_pct",
        "queue_drop_pct",
        "hop_drop_pct",
        "in_sys_pct",
    ):
        assert 0.0 <= sim[field] <= 100.0
    total_pct = (
        sim["delivered_pct"]
        + sim["physical_unreachable_pct"]
        + sim["queue_drop_pct"]
        + sim["hop_drop_pct"]
        + sim["in_sys_pct"]
    )
    assert total_pct == pytest.approx(100.0, abs=1e-9)
    md = render_markdown({"cases": {"lightweight": first}})
    assert "lightweight" in md and "守恒误差" in md


def test_missing_tle_is_explicitly_skipped(monkeypatch):
    monkeypatch.delenv("LEO_TLE_1584_PATH", raising=False)
    result = audit_clean12_cases(
        ["M04_starlink1584_t00"], skip_missing_tle=True
    )
    item = result["cases"]["M04_starlink1584_t00"]
    assert item["status"] == "skipped_missing_tle"
    assert item["missing_env"] == "LEO_TLE_1584_PATH"
    assert "topology" not in item and "scaling" not in item
    assert result["counts"]["skipped_missing_tle"] == 1


def test_cli_smoke_writes_json_and_markdown(tmp_path, monkeypatch):
    env = dict(os.environ)
    env.pop("LEO_TLE_1584_PATH", None)
    env.pop("LEO_TLE_PATH", None)
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    workspace = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "leo_fast.scenario_audit",
            "--cases",
            "M04_starlink1584_t00",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert out_json.is_file() and out_json.stat().st_size > 0
    assert out_md.is_file() and out_md.stat().st_size > 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["cases"]["M04_starlink1584_t00"]["status"] == "skipped_missing_tle"
    markdown = out_md.read_text(encoding="utf-8")
    assert "M04_starlink1584_t00" in markdown
    assert "| Case |" in markdown

    # Empty --cases list must fail explicitly instead of silently exiting 0.
    bad = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "leo_fast.scenario_audit",
            "--cases",
            ",",
        ],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad.returncode != 0
    assert "--cases" in bad.stderr


def test_cli_smoke_non_skipped_builtin_case(tmp_path):
    out_json = tmp_path / "m08.json"
    out_md = tmp_path / "m08.md"
    workspace = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "leo_fast.scenario_audit",
            "--cases",
            "M08_regional_damage",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    item = parsed["cases"]["M08_regional_damage"]
    assert item["status"] == "ok"
    assert item["outages"]["affected_links"] > 0
    assert item["demand"]["reference_route"]["offered_bottleneck_edge_pressure"] is not None
    assert "M08_regional_damage" in out_md.read_text(encoding="utf-8")
