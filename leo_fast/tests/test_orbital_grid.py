"""Deterministic tests for co-directional orbital-grid topology and clearance."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import leo_fast.ephemeris as ephemeris
import leo_fast.scenarios as scenarios


_EARTH_RADIUS_KM = 6371.0
_MU_KM3_S2 = 398600.4418
_START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _tle_pair(
    norad: str,
    *,
    raan_deg: float = 10.0,
    inclination_deg: float = 53.0,
    mean_motion: float = 15.5,
) -> tuple[str, str]:
    line1 = (
        f"1 {norad:>5}U 98067A   26001.50000000  .00000000  "
        "00000-0  00000-0 0  999"
    )[:68].ljust(68, " ")
    line2 = (
        f"2 {norad:>5} {inclination_deg:8.4f} {raan_deg:8.4f} {5000:07d} "
        f"{20.0:8.4f} {340.0:8.4f} {mean_motion:11.8f}{12345:5d}"
    )[:68].ljust(68, " ")
    return (
        line1 + str(ephemeris.tle_checksum(line1 + "0")),
        line2 + str(ephemeris.tle_checksum(line2 + "0")),
    )


def _circular_ephemeris(
    specs: list[tuple[str, float, float, float]],
    *,
    altitude_km: float = 550.0,
    steps: int = 2,
    dt_s: float = 1.0,
) -> ephemeris.EphemerisData:
    radius = _EARTH_RADIUS_KM + altitude_km
    mean_motion = math.sqrt(_MU_KM3_S2 / radius**3)
    times = np.arange(steps, dtype=np.float64) * dt_s
    positions = np.empty((steps, len(specs), 3), dtype=np.float64)
    velocities = np.empty_like(positions)
    for satellite_index, (_sat_id, raan_deg, inclination_deg, phase_deg) in enumerate(specs):
        raan = math.radians(raan_deg)
        inclination = math.radians(inclination_deg)
        argument = math.radians(phase_deg) + mean_motion * times
        cos_raan, sin_raan = math.cos(raan), math.sin(raan)
        cos_inc, sin_inc = math.cos(inclination), math.sin(inclination)
        cos_u, sin_u = np.cos(argument), np.sin(argument)
        positions[:, satellite_index, 0] = radius * (
            cos_raan * cos_u - sin_raan * sin_u * cos_inc
        )
        positions[:, satellite_index, 1] = radius * (
            sin_raan * cos_u + cos_raan * sin_u * cos_inc
        )
        positions[:, satellite_index, 2] = radius * sin_u * sin_inc
        velocities[:, satellite_index, 0] = radius * mean_motion * (
            -cos_raan * sin_u - sin_raan * cos_u * cos_inc
        )
        velocities[:, satellite_index, 1] = radius * mean_motion * (
            -sin_raan * sin_u + cos_raan * cos_u * cos_inc
        )
        velocities[:, satellite_index, 2] = (
            radius * mean_motion * cos_u * sin_inc
        )
    return ephemeris.EphemerisData(
        dt_s=dt_s,
        start_utc=_START,
        satellite_ids=tuple(spec[0] for spec in specs),
        ecef_km=positions,
        teme_pos_km=positions,
        teme_vel_km_s=velocities,
        source="synthetic_test",
        frame="TEME",
    )


def _reorder(
    data: ephemeris.EphemerisData, order: list[int]
) -> ephemeris.EphemerisData:
    return ephemeris.EphemerisData(
        dt_s=data.dt_s,
        start_utc=data.start_utc,
        satellite_ids=tuple(data.satellite_ids[index] for index in order),
        ecef_km=data.ecef_km[:, order, :],
        teme_pos_km=data.teme_pos_km[:, order, :],
        teme_vel_km_s=data.teme_vel_km_s[:, order, :],
        source=data.source,
        frame=data.frame,
    )


def _linear_ephemeris(
    positions: np.ndarray,
    velocities: np.ndarray,
    *,
    dt_s: float = 1.0,
) -> ephemeris.EphemerisData:
    return ephemeris.EphemerisData(
        dt_s=dt_s,
        start_utc=_START,
        satellite_ids=("S0", "S1"),
        ecef_km=positions,
        teme_pos_km=positions,
        teme_vel_km_s=velocities,
        source="synthetic_linear",
        frame="TEME",
    )


def _truncate(
    data: ephemeris.EphemerisData, steps: int
) -> ephemeris.EphemerisData:
    return ephemeris.EphemerisData(
        dt_s=data.dt_s,
        start_utc=data.start_utc,
        satellite_ids=data.satellite_ids,
        ecef_km=data.ecef_km[:steps],
        teme_pos_km=data.teme_pos_km[:steps],
        teme_vel_km_s=data.teme_vel_km_s[:steps],
        source=data.source,
        frame=data.frame,
    )


def _clearance_ephemeris(closest_altitude_km: float) -> ephemeris.EphemerisData:
    radius = _EARTH_RADIUS_KM + closest_altitude_km
    positions = np.asarray(
        [
            [[radius, -100.0, 0.0], [radius, 100.0, 0.0]],
            [[radius, -100.0, 0.0], [radius, 100.0, 0.0]],
        ],
        dtype=np.float64,
    )
    velocities = np.asarray(
        [
            [[0.0, 7.5, 0.0], [0.0, 7.5, 0.0]],
            [[0.0, 7.5, 0.0], [0.0, 7.5, 0.0]],
        ],
        dtype=np.float64,
    )
    return _linear_ephemeris(positions, velocities)


def _ids(ephem: ephemeris.EphemerisData, group) -> tuple[str, ...]:
    return tuple(ephem.satellite_ids[index] for index in group)


def _edge_ids(
    ephem: ephemeris.EphemerisData, topology: ephemeris.TopologyData
) -> set[tuple[str, str]]:
    return {
        tuple(sorted((ephem.satellite_ids[first], ephem.satellite_ids[second])))
        for first, second, _ in topology.edges
    }


def test_tle_common_epoch_state():
    line1, line2 = _tle_pair("00001")
    records = ephemeris.parse_tle_text(f"SAT-A\n{line1}\n{line2}\n")
    data = ephemeris.propagate_tle_synthetic(
        records, duration_s=0.2, dt_s=0.1
    )
    assert data.teme_pos_km is not None
    assert data.teme_vel_km_s is not None
    assert data.teme_pos_km.shape == (3, 1, 3)
    assert data.teme_vel_km_s.shape == (3, 1, 3)
    assert np.isfinite(data.teme_pos_km).all()
    assert np.isfinite(data.teme_vel_km_s).all()
    speeds = np.linalg.norm(data.teme_vel_km_s, axis=2)
    assert np.all((speeds > 7.0) & (speeds < 8.0))
    assert np.allclose(
        np.linalg.norm(data.teme_pos_km, axis=2),
        np.linalg.norm(data.ecef_km, axis=2),
    )


def test_plane_wraparound():
    data = _circular_ephemeris(
        [
            ("A", 359.9, 53.0, 0.0),
            ("B", 0.1, 53.0, 20.0),
        ]
    )
    planes = ephemeris.identify_orbital_planes(data)
    assert len(planes) == 1
    assert set(planes[0]) == {0, 1}


def test_plane_order_invariant():
    specs = [
        ("N0", 0.0, 53.0, 0.0),
        ("N1", 0.0, 53.0, 10.0),
        ("N2", 10.0, 53.0, 0.0),
        ("N3", 10.0, 53.0, 10.0),
        ("N4", 20.0, 53.0, 0.0),
        ("N5", 20.0, 53.0, 10.0),
    ]
    base = _circular_ephemeris(specs)
    shuffled = _reorder(base, [4, 1, 5, 0, 3, 2])
    base_planes = ephemeris.identify_orbital_planes(base)
    shuffled_planes = ephemeris.identify_orbital_planes(shuffled)
    assert [
        tuple(sorted(_ids(base, plane))) for plane in base_planes
    ] == [
        tuple(sorted(_ids(shuffled, plane))) for plane in shuffled_planes
    ]
    base_topology = ephemeris.build_topology_from_ephemeris(
        base, topology_mode="orbital_grid"
    )
    shuffled_topology = ephemeris.build_topology_from_ephemeris(
        shuffled, topology_mode="orbital_grid"
    )
    assert _edge_ids(base, base_topology) == _edge_ids(
        shuffled, shuffled_topology
    )
    assert base_topology.metadata["plane_catalog"]["planes"] == [
        list(plane) for plane in base_planes
    ]


def test_counter_motion_rejected():
    positions = np.asarray(
        [
            [[6971.0, 0.0, 0.0], [6971.0, 5.0, 0.0]],
            [[6971.0, 0.0, 0.0], [6971.0, 5.0, 0.0]],
        ],
        dtype=np.float64,
    )
    velocities = np.asarray(
        [
            [[0.0, 7.5, 0.0], [0.0, -7.5, 0.0]],
            [[0.0, 7.5, 0.0], [0.0, -7.5, 0.0]],
        ],
        dtype=np.float64,
    )
    data = _linear_ephemeris(positions, velocities)
    topology = ephemeris.build_topology_from_ephemeris(
        data, topology_mode="orbital_grid"
    )
    assert topology.edges == ()
    assert topology.metadata["physics_audit"]["edges"] == 0
    assert len(topology.metadata["plane_catalog"]["planes"]) == 2


def test_earth_limb_clearance():
    outcomes = {}
    for altitude in (99.9, 100.0, 100.1):
        topology = ephemeris.build_topology_from_ephemeris(
            _clearance_ephemeris(altitude),
            topology_mode="orbital_grid",
            min_clearance_km=100.0,
        )
        outcomes[altitude] = bool(topology.edges)
        if altitude <= 100.0:
            assert topology.metadata["physics_audit"]["edges"] == 0
            assert topology.metadata["physics_audit"]["missing_intra_slots"] == 2
        else:
            assert topology.metadata["physics_audit"]["edges"] == 1
    assert outcomes == {99.9: False, 100.0: False, 100.1: True}

    try:
        import _leo_core as core
    except ImportError:
        core = None
    if core is not None:
        orbit = core.OrbitConfig()
        assert orbit.min_isl_clearance_km == 0.0
        orbit.min_isl_clearance_km = 100.0
        assert orbit.min_isl_clearance_km == 100.0


def test_missing_slot_no_illegal_bridge():
    specs = [
        ("A", 0.0, 53.0, 0.0),
        ("B", 0.0, 53.0, 20.0),
        ("C", 0.0, 53.0, 45.0),
    ]
    data = _circular_ephemeris(specs)
    topology = ephemeris.build_topology_from_ephemeris(
        data,
        max_range_km=3500.0,
        topology_mode="orbital_grid",
        min_clearance_km=0.0,
    )
    assert _edge_ids(data, topology) == {("A", "B"), ("B", "C")}
    slots = topology.base_slot_adjacency
    assert slots is not None
    assert slots[0][1] is None
    assert slots[2][0] is None
    assert slots[0][1] is None
    assert topology.metadata["physics_audit"]["missing_intra_slots"] == 2
    assert (0, 2) not in {(source, target) for source, target, _ in topology.edges}


def test_unequal_plane_matching():
    specs = [
        ("A0", 0.0, 53.0, 0.0),
        ("A1", 0.0, 53.0, 30.0),
        ("A2", 0.0, 53.0, 60.0),
        ("B0", 2.0, 53.0, 0.0),
        ("B1", 2.0, 53.0, 30.0),
    ]
    data = _circular_ephemeris(specs)
    topology = ephemeris.build_topology_from_ephemeris(
        data, topology_mode="orbital_grid"
    )
    slots = topology.base_slot_adjacency
    assert slots is not None
    index = {sat_id: i for i, sat_id in enumerate(data.satellite_ids)}
    matched = {
        (data.satellite_ids[source], data.satellite_ids[peer])
        for source, row in enumerate(slots)
        if row[2] is not None
        for peer in (row[2],)
    }
    assert matched == {("A0", "B0"), ("A1", "B1")}
    assert slots[index["A0"]][2] == index["B0"]
    assert slots[index["B0"]][3] == index["A0"]
    assert slots[index["A1"]][2] == index["B1"]
    assert slots[index["B1"]][3] == index["A1"]
    assert slots[index["A2"]][2] is None
    for satellite_index, row in enumerate(slots):
        if row[2] is not None:
            assert slots[row[2]][3] == satellite_index
        if row[3] is not None:
            assert slots[row[3]][2] == satellite_index


def test_directional_reciprocity():
    specs = [
        ("A0", 0.0, 53.0, 0.0),
        ("A1", 0.0, 53.0, 10.0),
        ("A2", 0.0, 53.0, 20.0),
        ("B0", 10.0, 53.0, 0.0),
        ("B1", 10.0, 53.0, 10.0),
        ("B2", 10.0, 53.0, 20.0),
    ]
    data = _circular_ephemeris(specs)
    topology = ephemeris.build_topology_from_ephemeris(
        data, topology_mode="orbital_grid"
    )
    slots = topology.base_slot_adjacency
    assert slots is not None
    opposite = (1, 0, 3, 2)
    for source, row in enumerate(slots):
        for direction, peer in enumerate(row):
            if peer is None:
                continue
            assert slots[peer][opposite[direction]] == source
    assert topology.to_slot_adjacency() == slots
    try:
        import _leo_core as core
    except ImportError:
        core = None
    if core is not None:
        native = topology.to_native(core)
        for satellite in range(topology.satellites):
            assert tuple(native.neighbors(satellite)) == slots[satellite]


def test_topology_continuous_window():
    radius = 6921.0
    steps = 21
    times = np.arange(steps, dtype=np.float64)
    drift_positions = np.zeros((steps, 2, 3), dtype=np.float64)
    drift_positions[:, 0, 0] = radius
    drift_positions[:, 0, 1] = 7.5 * times
    drift_positions[:, 1, 0] = radius + 5.0 + times
    drift_positions[:, 1, 1] = 7.5 * times
    drift_velocities = np.broadcast_to(
        np.asarray([[0.0, 7.5, 0.0], [1.0, 7.5, 0.0]], dtype=np.float64),
        (steps, 2, 3),
    ).copy()
    drift_data = _linear_ephemeris(drift_positions, drift_velocities)
    assert ephemeris.build_topology_from_ephemeris(
        _truncate(drift_data, 2), topology_mode="orbital_grid"
    ).edges
    assert ephemeris.build_topology_from_ephemeris(
        drift_data, topology_mode="orbital_grid"
    ).edges == ()

    steps = 66
    times = np.arange(steps, dtype=np.float64)
    inward = (radius - 2.5 - (_EARTH_RADIUS_KM + 50.0)) / 65.0
    clearance_positions = np.zeros((steps, 2, 3), dtype=np.float64)
    clearance_positions[:, 0, 0] = radius - 2.5 - inward * times
    clearance_positions[:, 1, 0] = radius + 2.5 + inward * times
    clearance_positions[:, :, 1] = 8.0 * times[:, None]
    clearance_velocities = np.broadcast_to(
        np.asarray(
            [[-inward, 8.0, 0.0], [inward, 8.0, 0.0]], dtype=np.float64
        ),
        (steps, 2, 3),
    ).copy()
    clearance_data = _linear_ephemeris(
        clearance_positions, clearance_velocities
    )
    kwargs = {
        "topology_mode": "orbital_grid",
        "min_clearance_km": 100.0,
        "min_velocity_cos": 0.01,
        "max_relative_speed_km_s": 20.0,
        "max_drift_18s_km": 1.0e6,
    }
    assert ephemeris.build_topology_from_ephemeris(
        _truncate(clearance_data, 2), **kwargs
    ).edges
    assert ephemeris.build_topology_from_ephemeris(
        clearance_data, **kwargs
    ).edges == ()


def test_plane_outage_catalog_parity():
    specs = [
        ("A0", 0.0, 53.0, 0.0),
        ("A1", 0.0, 53.0, 10.0),
        ("B0", 10.0, 53.0, 0.0),
        ("B1", 10.0, 53.0, 10.0),
    ]
    data = _circular_ephemeris(specs)
    topology = ephemeris.build_topology_from_ephemeris(
        data, topology_mode="orbital_grid"
    )
    runtime = scenarios._SpaceRuntime(
        "tier3_tle",
        4,
        4,
        550.0,
        53.0,
        data,
        topology,
        "orbital_grid",
        100.0,
    )
    outages, metadata = scenarios._plane_outage_outages(
        runtime=runtime,
        duration_s=4.0,
        warmup_s=1.0,
        outage_planes=1,
        outage_plane_start=0,
        outage_start_s=None,
        outage_end_s=None,
    )
    catalog_planes = topology.metadata["plane_catalog"]["planes"]
    assert metadata["plane_grouping_method"] == "topology_plane_catalog"
    assert metadata["total_planes"] == len(catalog_planes)
    assert metadata["selected_planes"] == [0]
    assert metadata["selected_satellites"] == sorted(catalog_planes[0])
    assert {row.target_id for row in outages} == set(catalog_planes[0])


def test_legacy_topology_replay():
    specs = [
        ("N0", 0.0, 53.0, 0.0),
        ("N1", 0.0, 53.0, 10.0),
        ("N2", 10.0, 53.0, 0.0),
        ("N3", 10.0, 53.0, 10.0),
    ]
    data = _circular_ephemeris(specs)
    default = ephemeris.build_topology_from_ephemeris(data)
    explicit = ephemeris.build_topology_from_ephemeris(
        data, topology_mode="knn_legacy"
    )
    assert default.edges == explicit.edges
    assert default.metadata == explicit.metadata


def test_codex_round2_regressions():
    from decimal import Decimal
    from fractions import Fraction
    import _leo_core as c

    # 1. Legacy numeric types (Decimal, Fraction, 0-d ndarray) stay accepted.
    specs = [
        ("N0", 0.0, 53.0, 0.0),
        ("N1", 0.0, 53.0, 10.0),
        ("N2", 10.0, 53.0, 0.0),
        ("N3", 10.0, 53.0, 10.0),
    ]
    data = _circular_ephemeris(specs)
    base = ephemeris.build_topology_from_ephemeris(data, max_range_km=6000.0)
    for val in (Decimal("6000"), Fraction(6000), np.array(6000.0)):
        got = ephemeris.build_topology_from_ephemeris(data, max_range_km=val)
        assert got.edges == base.edges

    # 2. Exact 60.0 deg velocity angle is NOT counted as > 60 deg crossing.
    r0 = np.array([[6900.0, 0.0, 0.0], [6900.0, 1000.0, 0.0]], dtype=np.float64)
    v0 = np.array([[5.0, 5.0, 0.0], [5.0, 0.0, 5.0]], dtype=np.float64)
    pos = np.stack([r0, r0 + v0], axis=0)
    vel = np.stack([v0, v0], axis=0)
    ep60 = ephemeris.EphemerisData(
        dt_s=1.0,
        start_utc=data.start_utc,
        satellite_ids=("A", "B"),
        ecef_km=pos,
        teme_pos_km=pos,
        teme_vel_km_s=vel,
    )
    t60 = ephemeris.build_topology_from_ephemeris(
        ep60,
        topology_mode="orbital_grid",
        min_velocity_cos=0.3,
        max_relative_speed_km_s=9.0,
        max_omega_deg_s=10.0,
        max_drift_18s_km=50.0,
    )
    assert t60.metadata["physics_audit"]["crossing_links_gt60deg"] == 0

    # 3. Symmetric clearance under rotated tangent chord & reversed sat order.
    ang = math.radians(0.9)
    rot = np.array(
        [[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    p_a = rot @ np.array([6471.0, -2400.0, 0.0])
    p_b = rot @ np.array([6471.0, 2400.0, 0.0])
    vel_same = np.array([0.0, 0.0, 7.5])
    for order_idx in ((0, 1), (1, 0)):
        pair = np.array([p_a, p_b])[list(order_idx)]
        arr_p = np.stack([pair, pair], axis=0)
        arr_v = np.broadcast_to(vel_same, (2, 2, 3)).copy()
        ep_sym = ephemeris.EphemerisData(
            dt_s=1.0,
            start_utc=data.start_utc,
            satellite_ids=tuple(("S0", "S1")[i] for i in order_idx),
            ecef_km=arr_p,
            teme_pos_km=arr_p,
            teme_vel_km_s=arr_v,
        )
        t_sym = ephemeris.build_topology_from_ephemeris(
            ep_sym,
            max_range_km=6000.0,
            topology_mode="orbital_grid",
            min_clearance_km=100.0,
        )
        if order_idx == (0, 1):
            n_edges_fwd = len(t_sym.edges)
        else:
            assert len(t_sym.edges) == n_edges_fwd

    # 4. S5_reconfig_3isl preserves min_isl_clearance_km across both arms.
    s5 = scenarios.build_scenario(
        "S5_reconfig_3isl",
        scale="tier1_66",
        duration_s=1.0,
        warmup_s=0.1,
        min_isl_clearance_km=100.0,
    )
    assert s5.config["orbit"]["min_isl_clearance_km"] == 100.0
    for variant in s5.variants:
        assert variant.config["orbit"]["min_isl_clearance_km"] == 100.0

    # 5. CorridorFluidSim geometry cache isolates different min_isl_clearance_km values.
    def _fluid_delivery(h: float) -> float:
        cfg = c.SimConfig()
        cfg.duration_s = 0.2
        cfg.warmup_s = 0.0
        cfg.control.enabled = False
        cfg.orbit.satellites = 12
        cfg.orbit.planes = 1
        cfg.orbit.altitude_km = 550.0
        cfg.orbit.inclination_deg = 0.0
        cfg.orbit.min_elevation_deg = 10.0
        cfg.orbit.geometry_loss = True
        cfg.orbit.min_isl_clearance_km = h
        cfg.orbit.max_isl_intra_km = 8000.0
        cc = c.CorridorConfig()
        cc.policy = "C0"
        cc.k = 4
        sim = c.CorridorFluidSim(
            cfg,
            [c.GroundPoint(0.0, 0.0), c.GroundPoint(0.0, 60.0)],
            [c.PacketArrival(0.002, 0, 1, 12000, 1)],
            corridor=cc,
        )
        sim.run_until(0.2)
        return float(sim.finalize()["steady_delivery_rate"])

    assert _fluid_delivery(0.0) == 1.0
    assert _fluid_delivery(400.0) == 0.0
    assert _fluid_delivery(0.0) == 1.0


def test_min_isl_clearance_opt_in_preserves_legacy_config_hash():
    """Omitting or setting min_isl_clearance_km=0.0 must preserve exact legacy config identity."""
    import hashlib
    import json
    from leo_fast import config

    base = config.validate_config({})
    assert "min_isl_clearance_km" not in base["orbit"]
    explicit_zero = config.validate_config({"orbit": {"min_isl_clearance_km": 0.0}})
    assert explicit_zero == base
    assert hashlib.sha256(
        json.dumps(base, sort_keys=True).encode()
    ).hexdigest() == "65a223408375646aab7cc7427cef438d28ef37d1d210774e4fab41772596f6dc"

    positive = config.validate_config({"orbit": {"min_isl_clearance_km": 100.0}})
    assert positive["orbit"]["min_isl_clearance_km"] == 100.0
    assert config.bind_config({"orbit": {"min_isl_clearance_km": 0.0}}).sim_config.orbit.min_isl_clearance_km == 0.0
    assert config.bind_config({"orbit": {"min_isl_clearance_km": 100.0}}).sim_config.orbit.min_isl_clearance_km == 100.0

    for bad in (-1.0, float("nan"), float("inf"), "100"):
        with pytest.raises(config.ConfigError, match="min_isl_clearance_km"):
            config.validate_config({"orbit": {"min_isl_clearance_km": bad}})
