"""Read-only audit helpers for scenario physics and modelling risks.

This module never mutates scenario generators, ephemeris builders or the
native kernel.  It consumes the scenario bundle produced by
``leo_fast.scenarios.build_scenario`` and emits deterministic, strictly
JSON-serialisable reports (no timestamps or wall-clock fields).
"""
from __future__ import annotations

import argparse
import bisect
import copy
import heapq
import json
import math
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .ephemeris import EphemerisData, TopologyData


REFERENCE_PACKET_BITS = 12000.0  # 1,500 bytes at 8 bits/byte.
RECONFIG_CYCLE_S = 15.0
_EARTH_RADIUS_KM = 6371.0
_MU_KM3_S2 = 398600.4418
_EARTH_ROTATION_RAD_S = 7.2921159e-5
_C_M_PER_S = 299_792_458.0
_BOLTZMANN = 1.38e-23
_ANTENNA_EFFICIENCY = 0.55

# Exact DVB-S2X tables mirrored from cpp_core/src/link_budget.cpp:19-40.
_DVBS2X_SPEFF = (
    0.0, 0.434841, 0.490243, 0.567805, 0.656448, 0.789412, 0.889135,
    0.988858, 1.088581, 1.188304, 1.322253, 1.487473, 1.587196,
    1.647211, 1.713601, 1.779991, 1.972253, 2.10485, 2.193247,
    2.370043, 2.458441, 2.524739, 2.635236, 2.637201, 2.745734,
    2.856231, 2.966728, 3.077225, 3.165623, 3.289502, 3.300184,
    3.510192, 3.620536, 3.703295, 3.841226, 3.951571, 4.206428,
    4.338659, 4.603122, 4.735354, 4.933701, 5.06569, 5.241514,
    5.417338, 5.593162, 5.768987, 5.900855,
)
_DVBS2X_SNR_THRESHOLDS = (
    1e-10, 0.5188000389, 0.5821032178, 0.6266138647, 0.751622894,
    0.9332543008, 1.051961874, 1.258925412, 1.396368361, 1.671090614,
    2.041737945, 2.529297996, 2.937649652, 2.971666032, 3.25836701,
    3.548133892, 3.953666201, 4.518559444, 4.83058802, 5.508076964,
    6.45654229, 6.886522963, 6.966265141, 7.888601176, 8.452788452,
    9.354056741, 10.49542429, 11.61448614, 12.67651866, 12.88249552,
    14.48771854, 14.96235656, 16.48162392, 18.74994508, 20.18366364,
    23.1206479, 25.00345362, 30.26913428, 35.2370871, 38.63669771,
    45.18559444, 49.88844875, 52.96634439, 64.5654229, 72.27698036,
    76.55966069, 90.57326009,
)


def _dvbs2x_rate_bps(rf: Mapping[str, Any], distance_km: float) -> float | None:
    """Mirror cpp_core/src/link_budget.cpp:62-183 for rate_model='dvbs2x'."""

    if not math.isfinite(distance_km) or distance_km <= 0.0:
        return None
    freq = _positive_float(rf.get("frequency_hz"))
    bw = _positive_float(rf.get("bandwidth_hz"))
    ptx = _positive_float(rf.get("max_ptx_w"))
    d_tx = _positive_float(rf.get("antenna_diameter_tx_m"))
    d_rx = _positive_float(rf.get("antenna_diameter_rx_m"))
    point_loss = _finite_float(rf.get("pointing_loss_db"))
    nf = _finite_float(rf.get("noise_figure_db"))
    temp_k = _positive_float(rf.get("noise_temperature_k"))
    min_rate = _finite_float(rf.get("min_rate_bps"))
    if (
        freq is None
        or bw is None
        or ptx is None
        or d_tx is None
        or d_rx is None
        or point_loss is None
        or nf is None
        or temp_k is None
        or min_rate is None
    ):
        return None
    max_ptx_db = 10.0 * math.log10(ptx)
    gtx = 10.0 * math.log10(
        _ANTENNA_EFFICIENCY * ((math.pi * d_tx * freq / _C_M_PER_S) ** 2)
    )
    grx = 10.0 * math.log10(
        _ANTENNA_EFFICIENCY * ((math.pi * d_rx * freq / _C_M_PER_S) ** 2)
    )
    gain_db = gtx + grx - 2.0 * point_loss
    eff_temp = 290.0 + (temp_k - 290.0) * (10.0 ** (-nf / 10.0))
    if not (eff_temp > 0.0) or not math.isfinite(eff_temp):
        return None
    noise_db = 10.0 * math.log10(bw * _BOLTZMANN) + nf + 10.0 * math.log10(eff_temp)
    tx_gain_db = gain_db + max_ptx_db
    dist_m = distance_km * 1000.0
    path_loss_db = 10.0 * math.log10((4.0 * math.pi * dist_m * freq / _C_M_PER_S) ** 2)
    snr = 10.0 ** ((tx_gain_db - path_loss_db - noise_db) / 10.0)
    upper = bisect.bisect_right(_DVBS2X_SNR_THRESHOLDS, snr)
    if upper == 0:
        return 0.0
    rate = bw * _DVBS2X_SPEFF[upper - 1]
    return 0.0 if rate < min_rate else rate


def _slant_range_km(altitude_km: float, elevation_deg: float) -> float:
    el = math.radians(max(0.0, min(90.0, elevation_deg)))
    r = _EARTH_RADIUS_KM
    sin_el = math.sin(el)
    return math.sqrt((r * sin_el) ** 2 + 2.0 * r * altitude_km + altitude_km**2) - r * sin_el


def _resolve_link_rate_info(
    link_cfg: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Return effective rate metadata for constant or dvbs2x link models."""

    rate_model = str(link_cfg.get("rate_model", "constant"))
    if rate_model == "dvbs2x" and isinstance(link_cfg.get("rf"), Mapping):
        orbit = _section(config, "orbit")
        altitude_km = _positive_float(orbit.get("altitude_km")) or 550.0
        min_el = _finite_float(orbit.get("min_elevation_deg"))
        if min_el is None:
            min_el = 10.0
        rf = link_cfg["rf"]
        zenith_bps = _dvbs2x_rate_bps(rf, altitude_km)
        horizon_km = _slant_range_km(altitude_km, min_el)
        horizon_bps = _dvbs2x_rate_bps(rf, horizon_km)
        # Keep horizon floor faithfully (including 0.0 when horizon SNR is below
        # min_rate_bps, e.g. 1200 km shell); never substitute zenith capacity for 0.
        effective_bps = horizon_bps if horizon_bps is not None else zenith_bps
        return {
            "rate_model": "dvbs2x",
            "effective_bps": effective_bps,
            "zenith_bps": zenith_bps,
            "horizon_bps": horizon_bps,
            "rf": rf,
        }
    return {
        "rate_model": rate_model,
        "effective_bps": _positive_float(link_cfg.get("constant_bps")),
        "zenith_bps": None,
        "horizon_bps": None,
        "rf": None,
    }
_FATE_NAMES = (
    "delivered",
    "isl_queue_full",
    "access_queue_full",
    "geometry_loss_in_flight",
    "outage_loss_in_flight",
    "hop_limit",
    "in_system_at_stop",
)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name)
    return value if isinstance(value, Mapping) else {}


def _finite_float(value: Any) -> float | None:
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (int, float):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _positive_float(value: Any) -> float | None:
    result = _finite_float(value)
    if result is None or result <= 0.0:
        return None
    return result


def _positive_int(value: Any) -> int | None:
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) is not int or value <= 0:
        return None
    return int(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _arrival_rows(bundle: Any) -> list[dict[str, Any]]:
    raw = _get(bundle, "arrivals", ()) or ()
    rows: list[dict[str, Any]] = []
    for item in raw:
        if hasattr(item, "as_mapping") and callable(item.as_mapping):
            mapping = item.as_mapping()
        elif isinstance(item, Mapping):
            mapping = item
        else:
            mapping = {
                "emit_time_s": getattr(item, "emit_time_s"),
                "src_cell": getattr(item, "src_cell"),
                "dst_cell": getattr(item, "dst_cell"),
                "bits": getattr(item, "bits"),
                "flow_id": getattr(item, "flow_id"),
            }
        rows.append(
            {
                "emit_time_s": float(mapping["emit_time_s"]),
                "src_cell": int(mapping["src_cell"]),
                "dst_cell": int(mapping["dst_cell"]),
                "bits": int(mapping["bits"]),
                "flow_id": int(mapping.get("flow_id", 0)),
            }
        )
    return rows


def _outage_rows(bundle: Any) -> list[dict[str, Any]]:
    raw = _get(bundle, "outages", ()) or ()
    rows: list[dict[str, Any]] = []
    for item in raw:
        if hasattr(item, "as_mapping") and callable(item.as_mapping):
            mapping = item.as_mapping()
        elif isinstance(item, Mapping):
            mapping = item
        else:
            mapping = {
                "kind": getattr(item, "kind"),
                "target_id": getattr(item, "target_id"),
                "t_start": getattr(item, "t_start"),
                "t_end": getattr(item, "t_end"),
                "rate_scale": getattr(item, "rate_scale"),
            }
        rows.append(
            {
                "kind": str(mapping["kind"]),
                "target_id": int(mapping["target_id"]),
                "t_start": float(mapping["t_start"]),
                "t_end": float(mapping["t_end"]),
                "rate_scale": float(mapping["rate_scale"]),
            }
        )
    return rows


def _city_ids(bundle: Any) -> list[str]:
    cities = _get(bundle, "cities", ()) or ()
    result: list[str] = []
    for index, city in enumerate(cities):
        raw = _get(city, "id", None)
        result.append(str(raw) if raw is not None else str(index))
    return result


def _bundle_cells(bundle: Any) -> list[Any]:
    cells = _get(bundle, "cells", None)
    if cells is not None:
        return list(cells)
    cities = _get(bundle, "cities", ()) or ()
    result = []
    for city in cities:
        lat = _get(city, "lat_deg", None)
        lon = _get(city, "lon_deg", None)
        result.append({"lat_deg": float(lat), "lon_deg": float(lon)})
    return result


def _bundle_config(bundle: Any) -> dict[str, Any]:
    config = _get(bundle, "config", None)
    if not isinstance(config, Mapping):
        raise TypeError("scenario bundle config must be a mapping")
    return copy.deepcopy(dict(config))


def _intervals_union_length(intervals: Sequence[tuple[float, float]]) -> float:
    cleaned = sorted((start, end) for start, end in intervals if end > start)
    if not cleaned:
        return 0.0
    total = 0.0
    current_start, current_end = cleaned[0]
    for start, end in cleaned[1:]:
        if start <= current_end:
            if end > current_end:
                current_end = end
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    total += current_end - current_start
    return total


def _connectivity(
    satellites: int, edges: Sequence[tuple[int, int]]
) -> tuple[int, float]:
    if satellites <= 0:
        return 0, 0.0
    adjacency: list[list[int]] = [[] for _ in range(satellites)]
    for source, target in edges:
        adjacency[source].append(target)
        adjacency[target].append(source)
    seen = [False] * satellites
    components = 0
    largest = 0
    for start in range(satellites):
        if seen[start]:
            continue
        components += 1
        stack = [start]
        seen[start] = True
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for peer in adjacency[node]:
                if not seen[peer]:
                    seen[peer] = True
                    stack.append(peer)
        largest = max(largest, size)
    return components, largest / satellites


def audit_ephemeris_static_topology(
    ephemeris: EphemerisData,
    topology: TopologyData,
    *,
    max_range_km: float,
    edge_limits_km: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Audit a static ephemeris-derived topology across the ephemeris window."""

    if not isinstance(ephemeris, EphemerisData):
        raise TypeError("ephemeris must be an EphemerisData instance")
    if not isinstance(topology, TopologyData):
        raise TypeError("topology must be a TopologyData instance")
    limit = _positive_float(max_range_km)
    if limit is None:
        raise ValueError("max_range_km must be finite and > 0")
    if int(topology.satellites) != int(ephemeris.satellites):
        raise ValueError("topology and ephemeris satellite counts differ")

    edges = tuple(topology.edges)
    edge_count = len(edges)
    steps = int(ephemeris.steps)
    satellites = int(ephemeris.satellites)
    positions = np.asarray(ephemeris.ecef_km, dtype=np.float64)

    if edge_count:
        sources = np.asarray([edge[0] for edge in edges], dtype=np.int64)
        targets = np.asarray([edge[1] for edge in edges], dtype=np.int64)
        deltas = positions[:, sources, :] - positions[:, targets, :]
        distances = np.linalg.norm(deltas, axis=2)
        if edge_limits_km is not None:
            if len(edge_limits_km) != edge_count:
                raise ValueError("edge_limits_km length must match topology edge count")
            limits_arr = np.asarray(edge_limits_km, dtype=np.float64)[None, :]
            # Mirror geometry.cpp:830, 883: strictly positive range margin required.
            over_mask = distances >= limits_arr
        else:
            over_mask = distances >= limit
        per_step_fraction = over_mask.mean(axis=1)
        total_fraction = float(over_mask.mean())
        worst_step = int(np.argmax(per_step_fraction))
        worst_fraction = float(per_step_fraction[worst_step])
        over_range_edge_steps = int(over_mask.sum())
    else:
        over_mask = np.zeros((steps, 0), dtype=bool)
        per_step_fraction = np.zeros(steps, dtype=np.float64)
        total_fraction = None
        worst_step = 0
        worst_fraction = None
        over_range_edge_steps = 0

    base_edges = [(edge[0], edge[1]) for edge in edges]
    components_t0, largest_t0 = _connectivity(satellites, base_edges)
    if edge_count:
        surviving = [
            (edges[index][0], edges[index][1])
            for index in range(edge_count)
            if not bool(over_mask[worst_step, index])
        ]
    else:
        surviving = []
    components_worst, largest_worst = _connectivity(satellites, surviving)

    return _jsonable(
        {
            "status": "ok",
            "steps": steps,
            "dt_s": float(ephemeris.dt_s),
            "duration_s": float(ephemeris.duration_s),
            "satellites": satellites,
            "edge_count": edge_count,
            "max_range_km": limit,
            "over_range_edge_steps": over_range_edge_steps,
            "over_range_edge_time_fraction": total_fraction,
            "over_range_time_fraction": total_fraction,
            "worst_step": worst_step,
            "worst_step_over_range_fraction": worst_fraction,
            "worst_over_range_fraction": worst_fraction,
            "components_t0": components_t0,
            "largest_component_fraction_t0": largest_t0,
            "components_worst_step": components_worst,
            "components_at_worst_step": components_worst,
            "worst_step_components": components_worst,
            "largest_component_fraction_worst_step": largest_worst,
            "worst_step_largest_component_fraction": largest_worst,
        }
    )


def _topology_slots(
    bundle: Any, config: Mapping[str, Any]
) -> tuple[tuple[int | None, ...], ...] | None:
    topology = _get(bundle, "topology", None)
    if topology is not None and hasattr(topology, "to_slot_adjacency"):
        return tuple(tuple(row) for row in topology.to_slot_adjacency())
    orbit = _section(config, "orbit")
    satellites = _positive_int(orbit.get("satellites"))
    planes = _positive_int(orbit.get("planes"))
    if satellites is None or planes is None or satellites % planes != 0:
        return None
    per_plane = satellites // planes
    kind = orbit.get("topology_kind", "grid_4isl")
    if kind not in ("grid_4isl", "brick_3isl"):
        return None
    if kind == "brick_3isl" and (planes < 2 or planes % 2 != 0):
        return None
    adjacency: list[list[int | None]] = [[None, None, None, None] for _ in range(satellites)]
    for sat in range(satellites):
        plane = sat // per_plane
        within = sat % per_plane
        if per_plane > 1:
            adjacency[sat][0] = plane * per_plane + (within + 1) % per_plane
            adjacency[sat][1] = plane * per_plane + (within + per_plane - 1) % per_plane
        if planes > 1:
            if kind == "grid_4isl":
                east_plane = (plane + 1) % planes
                west_plane = (plane + planes - 1) % planes
                adjacency[sat][2] = east_plane * per_plane + within
                adjacency[sat][3] = west_plane * per_plane + within
            elif (plane + within) % 2 == 0:
                east_plane = (plane + 1) % planes
                adjacency[sat][2] = east_plane * per_plane + within
            else:
                west_plane = (plane + planes - 1) % planes
                adjacency[sat][3] = west_plane * per_plane + within
    return tuple(tuple(row) for row in adjacency)


def _incident_directed_isl_ids(
    slots: tuple[tuple[int | None, ...], ...] | None, node_id: int
) -> list[int]:
    if slots is None or not 0 <= node_id < len(slots):
        return []
    ids: set[int] = set()
    for direction, peer in enumerate(slots[node_id]):
        if peer is None:
            continue
        ids.add(node_id * 4 + direction)
        if 0 <= peer < len(slots):
            for rev_dir, back in enumerate(slots[peer]):
                if back == node_id:
                    ids.add(peer * 4 + rev_dir)
    return sorted(ids)


def _min_multiplicative_scale(
    events: Sequence[tuple[float, float, float]]
) -> float | None:
    cleaned = [(s, e, scale) for s, e, scale in events if e > s]
    if not cleaned:
        return None
    points = sorted({point for s, e, _ in cleaned for point in (s, e)})
    best: float | None = None
    for t0, t1 in zip(points, points[1:]):
        if t1 <= t0:
            continue
        product = 1.0
        active = False
        for s, e, scale in cleaned:
            if s <= t0 and t1 <= e:
                product *= scale
                active = True
        if active and (best is None or product < best):
            best = product
    return best


def _topology_link_counts(
    bundle: Any, config: Mapping[str, Any]
) -> tuple[int | None, int | None, bool]:
    topology = _get(bundle, "topology", None)
    if topology is not None and hasattr(topology, "to_slot_adjacency"):
        slots = topology.to_slot_adjacency()
        directed = sum(
            1 for row in slots for peer in row if peer is not None
        )
        edges = _get(topology, "edges", None)
        physical = len(edges) if edges is not None else directed // 2
        return int(directed), int(physical), True
    orbit = _section(config, "orbit")
    satellites = _positive_int(orbit.get("satellites"))
    planes = _positive_int(orbit.get("planes"))
    if satellites is None or planes is None or satellites % planes != 0:
        return None, None, False
    per_plane = satellites // planes
    kind = orbit.get("topology_kind", "grid_4isl")
    if kind == "grid_4isl":
        degree = (2 if per_plane > 1 else 0) + (2 if planes > 1 else 0)
    elif kind == "brick_3isl":
        degree = (2 if per_plane > 1 else 0) + (
            1 if planes > 1 and planes % 2 == 0 else 0
        )
    else:
        return None, None, False
    directed = degree * satellites
    return directed, directed // 2, False


def _audit_topology(
    bundle: Any,
    config: Mapping[str, Any],
    *,
    max_range_km: float | None,
) -> dict[str, Any]:
    ephemeris = _get(bundle, "ephemeris", None)
    topology = _get(bundle, "topology", None)
    if ephemeris is None and topology is None:
        return _jsonable(
            {
                "status": "not_applicable",
                "reason": "bundle has no external ephemeris/topology (analytic scale)",
                "over_range_edge_time_fraction": None,
                "worst_step_over_range_fraction": None,
                "components_t0": None,
                "components_worst_step": None,
                "largest_component_fraction_t0": None,
                "largest_component_fraction_worst_step": None,
            }
        )
    if ephemeris is None:
        return _jsonable(
            {
                "status": "missing_ephemeris",
                "reason": "bundle has topology but no ephemeris",
                "over_range_edge_time_fraction": None,
                "worst_step_over_range_fraction": None,
                "components_t0": None,
                "components_worst_step": None,
                "largest_component_fraction_t0": None,
                "largest_component_fraction_worst_step": None,
            }
        )
    if topology is None:
        return _jsonable(
            {
                "status": "missing_topology",
                "reason": "bundle has ephemeris but no topology",
                "over_range_edge_time_fraction": None,
                "worst_step_over_range_fraction": None,
                "components_t0": None,
                "components_worst_step": None,
                "largest_component_fraction_t0": None,
                "largest_component_fraction_worst_step": None,
            }
        )
    edge_limits_km: list[float] | None = None
    if max_range_km is None:
        # Mirror geometry.cpp:827-830: select intra- vs inter-plane orbit range limit
        # per edge rather than letting topology.max_range_km or intra alone override it.
        orbit = _section(config, "orbit")
        intra = _positive_float(orbit.get("max_isl_intra_km"))
        inter = _positive_float(orbit.get("max_isl_inter_km"))
        topo_limit = _positive_float(_get(topology, "max_range_km", None))
        satellites = _positive_int(orbit.get("satellites"))
        planes = _positive_int(orbit.get("planes"))
        if intra is not None or inter is not None:
            per_plane = (
                satellites // planes
                if satellites is not None and planes is not None and satellites % planes == 0
                else None
            )
            edges = tuple(topology.edges)
            limits: list[float] = []
            for edge in edges:
                u, v = int(edge[0]), int(edge[1])
                same_plane = (
                    per_plane is not None and (u // per_plane) == (v // per_plane)
                )
                edge_lim = intra if same_plane else inter
                if edge_lim is None:
                    edge_lim = intra or inter or topo_limit
                assert edge_lim is not None
                limits.append(float(edge_lim))
            edge_limits_km = limits
            max_range_km = intra if intra is not None else inter
        else:
            max_range_km = topo_limit
    if max_range_km is None:
        return _jsonable(
            {
                "status": "unknown_max_range",
                "reason": "max_range_km was not supplied and topology has no finite limit",
                "over_range_edge_time_fraction": None,
                "worst_step_over_range_fraction": None,
                "components_t0": None,
                "components_worst_step": None,
                "largest_component_fraction_t0": None,
                "largest_component_fraction_worst_step": None,
            }
        )
    return audit_ephemeris_static_topology(
        ephemeris,
        topology,
        max_range_km=float(max_range_km),
        edge_limits_km=edge_limits_km,
    )


def _unit_vec_latlon(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    return np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
        dtype=np.float64,
    )


def _expected_rain_window(
    bundle: Any,
    *,
    warmup_s: float,
    duration_s: float,
    metadata: Mapping[str, Any],
) -> tuple[str, tuple[float, float] | None]:
    """Recompute the exact active rain window from scenarios.py:2679-2699.

    Returns ``("window", (start, end))`` when metadata is complete and yields at
    least one active step, ``("empty", None)`` when metadata is complete but the
    generator produces zero qualifying ``scale < 0.995`` intervals, and
    ``("unavailable", None)`` when rain generator metadata/cells are absent.
    """

    center_lat = _finite_float(metadata.get("rain_center_lat_deg"))
    center_lon = _finite_float(metadata.get("rain_center_lon_deg"))
    radius_deg = _positive_float(metadata.get("rain_radius_deg"))
    min_scale = _positive_float(metadata.get("rain_min_scale"))
    step_s = _positive_float(metadata.get("rain_step_s"))
    drift = _finite_float(metadata.get("rain_drift_deg_per_s"))
    rain_start_meta = _finite_float(metadata.get("rain_start_s"))
    rain_end_meta = _finite_float(metadata.get("rain_end_s"))
    effective_start = warmup_s if rain_start_meta is None else rain_start_meta
    effective_end = duration_s if rain_end_meta is None else rain_end_meta
    window_s = effective_end - effective_start
    if (
        center_lat is None
        or center_lon is None
        or radius_deg is None
        or min_scale is None
        or step_s is None
        or drift is None
        or not (warmup_s <= effective_start < effective_end <= duration_s)
    ):
        return "unavailable", None
    cells = _bundle_cells(bundle)
    if not cells:
        return "unavailable", None
    city_vecs: list[np.ndarray] = []
    for cell in cells:
        if isinstance(cell, Mapping):
            lat = _finite_float(cell.get("lat_deg"))
            lon = _finite_float(cell.get("lon_deg"))
        elif isinstance(cell, Sequence) and not isinstance(cell, (str, bytes)) and len(cell) >= 2:
            lat = _finite_float(cell[0])
            lon = _finite_float(cell[1])
        else:
            lat = _finite_float(_get(cell, "lat_deg", None))
            lon = _finite_float(_get(cell, "lon_deg", None))
        if lat is None or lon is None:
            return "unavailable", None
        city_vecs.append(_unit_vec_latlon(lat, lon))

    sigma_deg = 0.5 * radius_deg
    expected_start: float | None = None
    expected_end: float | None = None
    t0 = effective_start
    while t0 + 1e-9 < effective_end:
        t1 = min(effective_end, t0 + step_s)
        t_mid = 0.5 * (t0 + t1)
        u = (t_mid - effective_start) / window_s
        temporal = math.sin(math.pi * u) ** 1.5
        storm_lon = (
            (
                center_lon
                + drift * (t_mid - effective_start)
                + 180.0
            )
            % 360.0
        ) - 180.0
        storm_vec = _unit_vec_latlon(center_lat, storm_lon)
        step_active = False
        for vec in city_vecs:
            dot = max(-1.0, min(1.0, float(np.dot(storm_vec, vec))))
            angular_deg = math.degrees(math.acos(dot))
            if angular_deg >= radius_deg:
                continue
            spatial = math.exp(-0.5 * (angular_deg / sigma_deg) ** 2)
            raw_scale = 1.0 - (1.0 - min_scale) * temporal * spatial
            scale = max(min_scale, min(1.0, round(raw_scale, 4)))
            if scale < 0.995:
                step_active = True
                break
        if step_active:
            if expected_start is None:
                expected_start = t0
            expected_end = t1
        t0 = t1
    if expected_start is None or expected_end is None:
        return "empty", None
    return "window", (expected_start, expected_end)


def _audit_outages(
    bundle: Any,
    config: Mapping[str, Any],
    outage_rows: Sequence[Mapping[str, Any]],
    *,
    directed_isl_links: int | None,
    gsl_links: int,
    slots: tuple[tuple[int | None, ...], ...] | None = None,
) -> dict[str, Any]:
    metadata = _get(bundle, "metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    duration_s = _finite_float(config.get("duration_s"))
    warmup_s = _finite_float(config.get("warmup_s"))
    if warmup_s is None:
        warmup_s = 0.0
    steady_s = None
    if duration_s is not None:
        steady_s = duration_s - warmup_s

    total_links: int | None = None
    if directed_isl_links is not None:
        total_links = int(directed_isl_links) + int(gsl_links)
    total_edge_seconds = (
        float(total_links) * duration_s
        if total_links is not None and duration_s is not None
        else None
    )

    edge_intervals: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    edge_scale_events: dict[tuple[str, int], list[tuple[float, float, float]]] = (
        defaultdict(list)
    )
    node_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    node_scale_events: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    gsl_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    counts_by_kind: dict[str, int] = defaultdict(int)
    rate_scales: list[float] = []

    for row in outage_rows:
        kind = row["kind"]
        scale = float(row["rate_scale"])
        counts_by_kind[kind] += 1
        rate_scales.append(scale)
        start = row["t_start"]
        end = row["t_end"]
        if duration_s is not None:
            start = max(0.0, start)
            end = min(duration_s, end)
        if end <= start:
            continue
        target = int(row["target_id"])
        if kind == "isl":
            edge_intervals[("isl", target)].append((start, end))
            edge_scale_events[("isl", target)].append((start, end, scale))
        elif kind == "gsl":
            edge_intervals[("gsl", target)].append((start, end))
            edge_scale_events[("gsl", target)].append((start, end, scale))
            gsl_intervals[target].append((start, end))
        elif kind == "node":
            node_intervals[target].append((start, end))
            node_scale_events[target].append((start, end, scale))
            # Match kernel.cpp:4286-4296: a node outage scales/disables every
            # incident directed ISL (both outgoing from and incoming to target).
            for isl_id in _incident_directed_isl_ids(slots, target):
                edge_intervals[("isl", isl_id)].append((start, end))
                edge_scale_events[("isl", isl_id)].append((start, end, scale))

    link_seconds: dict[tuple[str, int], float] = {
        key: _intervals_union_length(intervals)
        for key, intervals in edge_intervals.items()
    }
    outage_edge_seconds = float(sum(link_seconds.values()))
    affected_links = sum(1 for value in link_seconds.values() if value > 0.0)
    exposure_ratio = (
        outage_edge_seconds / total_edge_seconds
        if total_edge_seconds is not None and total_edge_seconds > 0.0
        else None
    )
    affected_link_fraction = (
        affected_links / total_links
        if total_links is not None and total_links > 0
        else None
    )
    isl_seconds = sum(
        value for (kind, _), value in link_seconds.items() if kind == "isl"
    )
    gsl_seconds = sum(
        value for (kind, _), value in link_seconds.items() if kind == "gsl"
    )
    isl_affected = sum(
        1 for (kind, _), value in link_seconds.items() if kind == "isl" and value > 0.0
    )
    gsl_affected = sum(
        1 for (kind, _), value in link_seconds.items() if kind == "gsl" and value > 0.0
    )
    node_seconds = sum(
        _intervals_union_length(intervals) for intervals in node_intervals.values()
    )

    # Rain-fade / steady-window coupling check.
    rain_detected = (
        metadata.get("outage_profile") in ("rain_fade", "rain_fade_combined")
        or metadata.get("rain_center_lat_deg") is not None
    )
    gsl_steady_any: list[tuple[float, float]] = []
    gsl_steady_link_seconds = 0.0
    if duration_s is not None and steady_s is not None and steady_s > 0.0:
        for intervals in gsl_intervals.values():
            clipped = []
            for start, end in intervals:
                s = max(start, warmup_s)
                e = min(end, duration_s)
                if e > s:
                    clipped.append((s, e))
                    gsl_steady_any.append((s, e))
            gsl_steady_link_seconds += _intervals_union_length(clipped)
    gsl_steady_time_union = _intervals_union_length(gsl_steady_any)
    gsl_steady_time_coverage = (
        gsl_steady_time_union / steady_s
        if steady_s is not None and steady_s > 0.0
        else None
    )
    gsl_steady_link_coverage = (
        gsl_steady_link_seconds / (gsl_links * steady_s)
        if gsl_links > 0 and steady_s is not None and steady_s > 0.0
        else None
    )

    all_gsl_starts = [
        row["t_start"] for row in outage_rows if row["kind"] == "gsl"
    ]
    all_gsl_ends = [row["t_end"] for row in outage_rows if row["kind"] == "gsl"]
    storm_start = min(all_gsl_starts) if all_gsl_starts else None
    storm_end = max(all_gsl_ends) if all_gsl_ends else None
    storm_duration = (
        storm_end - storm_start
        if storm_start is not None and storm_end is not None
        else None
    )
    storm_bound: bool | None = None
    if (
        rain_detected
        and storm_start is not None
        and storm_end is not None
        and storm_duration is not None
        and duration_s is not None
        and steady_s is not None
        and steady_s > 0.0
    ):
        eps = 1e-6 * max(1.0, abs(duration_s))
        rain_status, expected_window = _expected_rain_window(
            bundle,
            warmup_s=warmup_s,
            duration_s=duration_s,
            metadata=metadata,
        )
        if rain_status == "window" and expected_window is not None:
            exp_start, exp_end = expected_window
            storm_bound = (
                abs(storm_start - exp_start) <= eps
                and abs(storm_end - exp_end) <= eps
                and abs(storm_duration - (exp_end - exp_start)) <= eps
            )
        elif rain_status == "empty":
            storm_bound = False
        else:
            storm_bound = (
                abs(storm_start - warmup_s) <= eps
                and abs(storm_end - duration_s) <= eps
                and abs(storm_duration - steady_s) <= eps
            )

    effective_min_candidates = [
        value
        for events in (*edge_scale_events.values(), *node_scale_events.values())
        if (value := _min_multiplicative_scale(events)) is not None
    ]
    if effective_min_candidates:
        min_effective_scale: float | None = min(effective_min_candidates)
    elif rate_scales:
        min_effective_scale = min(rate_scales)
    else:
        min_effective_scale = None

    rain_window = {
        "detected": bool(rain_detected),
        "steady_window_s": steady_s,
        "gsl_steady_window_time_coverage": gsl_steady_time_coverage,
        "gsl_steady_window_link_coverage": gsl_steady_link_coverage,
        "gsl_steady_outage_seconds": gsl_steady_link_seconds,
        "storm_start_s": storm_start,
        "storm_end_s": storm_end,
        "storm_duration_s": storm_duration,
        "storm_duration_bound_to_steady_window": storm_bound,
        "rain_min_scale": metadata.get("rain_min_scale"),
        "rain_step_s": metadata.get("rain_step_s"),
        "rain_drift_deg_per_s": metadata.get("rain_drift_deg_per_s"),
        "min_observed_rate_scale": metadata.get("min_observed_rate_scale"),
    }

    return _jsonable(
        {
            "outage_event_count": len(outage_rows),
            "outage_counts_by_kind": dict(sorted(counts_by_kind.items())),
            "outage_profile": metadata.get("outage_profile"),
            "duration_s": duration_s,
            "steady_s": steady_s,
            "directed_isl_links": directed_isl_links,
            "gsl_links": gsl_links,
            "total_links": total_links,
            "total_edges": total_links,
            "total_edge_seconds": total_edge_seconds,
            "outage_edge_seconds": outage_edge_seconds,
            "exposure_ratio": exposure_ratio,
            "outage_exposure_ratio": exposure_ratio,
            "affected_links": affected_links,
            "affected_edge_count": affected_links,
            "affected_link_fraction": affected_link_fraction,
            "min_rate_scale": min_effective_scale,
            "min_observed_rate_scale": min_effective_scale,
            "isl_outage_edge_seconds": isl_seconds,
            "gsl_outage_edge_seconds": gsl_seconds,
            "isl_affected_links": isl_affected,
            "gsl_affected_links": gsl_affected,
            "node_outage_seconds": node_seconds,
            "node_affected_count": sum(
                1
                for intervals in node_intervals.values()
                if _intervals_union_length(intervals) > 0.0
            ),
            "gsl_outage_steady_window_time_coverage": gsl_steady_time_coverage,
            "gsl_outage_steady_window_link_coverage": gsl_steady_link_coverage,
            "storm_duration_bound_to_steady_window": storm_bound,
            "rain_fade": rain_window,
        }
    )


def _reference_rtt_s(
    config: Mapping[str, Any], metadata: Mapping[str, Any]
) -> float | None:
    for key in ("isl_rtt_s", "reference_rtt_s", "rtt_s"):
        value = _positive_float(metadata.get(key))
        if value is not None:
            return value
    for key in ("rtt_s", "isl_rtt_s"):
        value = _positive_float(config.get(key))
        if value is not None:
            return value
    return None


def _estimate_walker_isl_rtt_s(config: Mapping[str, Any]) -> float | None:
    """Estimate round-trip ISL delay from the Walker shell geometry."""

    orbit = _section(config, "orbit")
    satellites = _positive_int(orbit.get("satellites"))
    planes = _positive_int(orbit.get("planes"))
    altitude_km = _positive_float(orbit.get("altitude_km"))
    if (
        satellites is None
        or planes is None
        or altitude_km is None
        or satellites % planes != 0
    ):
        return None
    per_plane = satellites // planes
    radius_km = _EARTH_RADIUS_KM + altitude_km
    hop_distances_km: list[float] = []
    if per_plane > 1:
        intra_angle = 2.0 * math.pi / per_plane
        hop_distances_km.append(2.0 * radius_km * math.sin(intra_angle / 2.0))
    if planes > 1:
        inter_angle = 2.0 * math.pi / planes
        hop_distances_km.append(2.0 * radius_km * math.sin(inter_angle / 2.0))
    if not hop_distances_km:
        return None
    hop_prop_s = min(hop_distances_km) * 1000.0 / _C_M_PER_S
    if not math.isfinite(hop_prop_s) or hop_prop_s <= 0.0:
        return None
    return 2.0 * hop_prop_s


def _estimate_ephemeris_isl_rtt_s(
    ephemeris: Any, topology: Any
) -> float | None:
    """Estimate round-trip ISL delay from the median t0 ephemeris edge."""

    if ephemeris is None or topology is None:
        return None
    ecef = _get(ephemeris, "ecef_km", None)
    edges = _get(topology, "edges", ()) or ()
    if ecef is None or not edges:
        return None
    positions = np.asarray(ecef, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] < 1 or positions.shape[2] != 3:
        return None
    t0 = positions[0]
    lengths_km: list[float] = []
    for edge in edges:
        source = int(edge[0])
        target = int(edge[1])
        if 0 <= source < t0.shape[0] and 0 <= target < t0.shape[0]:
            lengths_km.append(float(np.linalg.norm(t0[source] - t0[target])))
    if not lengths_km:
        return None
    median_km = float(np.median(np.asarray(lengths_km, dtype=np.float64)))
    if not math.isfinite(median_km) or median_km <= 0.0:
        return None
    hop_prop_s = median_km * 1000.0 / _C_M_PER_S
    return 2.0 * hop_prop_s


def _estimate_isl_rtt_s(
    config: Mapping[str, Any],
    *,
    ephemeris: Any,
    topology: Any,
) -> tuple[float | None, str | None]:
    orbit = _section(config, "orbit")
    satellites = _positive_int(orbit.get("satellites"))
    planes = _positive_int(orbit.get("planes"))
    if ephemeris is not None:
        # TLE topologies set planes == satellites; never apply Walker formulae.
        if planes is None or satellites is None or planes != satellites:
            return None, None
        estimate = _estimate_ephemeris_isl_rtt_s(ephemeris, topology)
        return (estimate, "ephemeris_edge_estimate") if estimate is not None else (None, None)
    estimate = _estimate_walker_isl_rtt_s(config)
    return (estimate, "orbital_hop_estimate") if estimate is not None else (None, None)


def _control_edges_per_generation(
    config: Mapping[str, Any], *, external_topology: bool
) -> tuple[int | None, int | None, int | None]:
    orbit = _section(config, "orbit")
    control = _section(config, "control")
    satellites = _positive_int(orbit.get("satellites"))
    vis_k = _positive_int(control.get("vis_k"))
    if satellites is None or vis_k is None:
        return satellites, vis_k, None
    peers = max(0, satellites - 1)
    radius = min(vis_k, peers)
    if external_topology:
        edges = 0
        layer = 4
        for _ in range(radius):
            if edges >= peers:
                break
            edges += min(peers - edges, layer)
            layer *= 3
        return satellites, vis_k, int(edges)
    return satellites, vis_k, int(min(peers, 2 * radius * (radius + 1)))


def _audit_scaling(
    config: Mapping[str, Any],
    metadata: Mapping[str, Any],
    *,
    directed_isl_links: int | None,
    external_topology: bool,
    total_injected_bps: float | None,
    estimate_isl_rtt: bool = False,
    ephemeris: Any = None,
    topology: Any = None,
) -> dict[str, Any]:
    links = _section(config, "links")
    isl_link = links.get("isl") if isinstance(links.get("isl"), Mapping) else {}
    uplink_link = (
        links.get("uplink") if isinstance(links.get("uplink"), Mapping) else {}
    )
    downlink_link = (
        links.get("downlink") if isinstance(links.get("downlink"), Mapping) else {}
    )
    isl_info = _resolve_link_rate_info(isl_link, config)
    uplink_info = _resolve_link_rate_info(uplink_link, config)
    downlink_info = _resolve_link_rate_info(downlink_link, config)
    isl_bps = isl_info["effective_bps"]
    isl_mbps = isl_bps / 1e6 if isl_bps is not None else None
    if isl_mbps is None:
        isl_mbps = _positive_float(metadata.get("isl_mbps"))
    access_bps = uplink_info["effective_bps"]
    access_mbps = access_bps / 1e6 if access_bps is not None else None
    if access_mbps is None:
        access_mbps = _positive_float(metadata.get("access_mbps"))
    downlink_bps = downlink_info["effective_bps"]
    downlink_mbps = downlink_bps / 1e6 if downlink_bps is not None else None
    access_to_isl_ratio = (
        access_mbps / isl_mbps
        if access_mbps is not None and isl_mbps is not None and isl_mbps > 0.0
        else None
    )

    buffer_bits_raw = _finite_float(isl_link.get("buffer_bits"))
    buffer_bits = int(buffer_bits_raw) if buffer_bits_raw is not None else None
    buffer_packets = (
        float(buffer_bits) / REFERENCE_PACKET_BITS
        if buffer_bits is not None
        else None
    )
    q_max_ms = (
        float(buffer_bits) / isl_bps * 1000.0
        if buffer_bits is not None
        and buffer_bits > 0
        and isl_bps is not None
        and isl_bps > 0.0
        else None
    )
    rtt_s = _reference_rtt_s(config, metadata)
    rtt_source = "config" if rtt_s is not None else None
    if estimate_isl_rtt and rtt_s is None:
        estimated_rtt, rtt_source = _estimate_isl_rtt_s(
            config, ephemeris=ephemeris, topology=topology
        )
        if estimated_rtt is not None:
            rtt_s = estimated_rtt
    bdp_packets = (
        isl_bps * rtt_s / REFERENCE_PACKET_BITS
        if isl_bps is not None and rtt_s is not None
        else None
    )
    buffer_over_bdp = (
        buffer_packets / bdp_packets
        if buffer_packets is not None
        and bdp_packets is not None
        and bdp_packets > 0.0
        else None
    )

    learning = _section(config, "learning")
    unbounded_bits = _finite_float(learning.get("unbounded_queue_norm_bits"))
    unbounded_ratio = (
        unbounded_bits / buffer_bits
        if unbounded_bits is not None and buffer_bits is not None and buffer_bits > 0
        else None
    )

    duration_s = _finite_float(config.get("duration_s"))
    warmup_s = _finite_float(config.get("warmup_s"))
    steady_s = (
        duration_s - warmup_s
        if duration_s is not None and warmup_s is not None
        else None
    )
    duration_over_15s = (
        duration_s / RECONFIG_CYCLE_S if duration_s is not None else None
    )
    proc_delay_s = _finite_float(config.get("proc_delay_s"))
    proc_ratio = (
        proc_delay_s / (REFERENCE_PACKET_BITS / isl_bps)
        if proc_delay_s is not None and isl_bps is not None and isl_bps > 0.0
        else None
    )

    control = _section(config, "control")
    control_enabled = bool(control.get("enabled", False))
    control_interval_s = _positive_float(control.get("interval_s"))
    control_trigger = control.get("trigger", "periodic")
    if control_trigger == "threshold_voi":
        min_trigger = _positive_float(control.get("min_trigger_interval_s"))
        heartbeat = _positive_float(control.get("max_heartbeat_s"))
        effective_period = (
            min_trigger
            if min_trigger is not None
            else heartbeat if heartbeat is not None else control_interval_s
        )
    else:
        effective_period = control_interval_s
    control_packet_bits = _positive_float(control.get("packet_bits"))
    satellites, vis_k, control_edges = _control_edges_per_generation(
        config, external_topology=external_topology
    )
    control_bps: float | None
    if not control_enabled:
        control_bps = 0.0
    elif (
        effective_period is not None
        and control_packet_bits is not None
        and control_edges is not None
        and satellites is not None
    ):
        control_bps = (
            float(satellites)
            * float(control_edges)
            * control_packet_bits
            / effective_period
        )
    else:
        control_bps = None
    total_isl_capacity_bps = (
        float(directed_isl_links) * isl_bps
        if directed_isl_links is not None and isl_bps is not None
        else None
    )
    control_fraction = (
        control_bps / total_isl_capacity_bps
        if control_bps is not None
        and total_isl_capacity_bps is not None
        and total_isl_capacity_bps > 0.0
        else None
    )
    control_vs_injected = (
        control_bps / total_injected_bps
        if control_bps is not None
        and total_injected_bps is not None
        and total_injected_bps > 0.0
        else None
    )

    return _jsonable(
        {
            "isl_mbps": isl_mbps,
            "access_mbps": access_mbps,
            "access_to_isl_ratio": access_to_isl_ratio,
            "buffer_bits": buffer_bits,
            "buffer_packets": buffer_packets,
            "q_max_ms": q_max_ms,
            "Q_max_ms": q_max_ms,
            "isl_rtt_s": rtt_s,
            "isl_rtt_source": rtt_source,
            "bdp_packets": bdp_packets,
            "buffer_over_bdp": buffer_over_bdp,
            "unbounded_queue_norm_bits": unbounded_bits,
            "unbounded_queue_norm_bits_to_buffer_ratio": unbounded_ratio,
            "unbounded_queue_norm_bits_over_buffer_bits": unbounded_ratio,
            "unbounded_queue_norm_over_buffer_bits": unbounded_ratio,
            "duration_s": duration_s,
            "warmup_s": warmup_s,
            "steady_s": steady_s,
            "duration_over_15s": duration_over_15s,
            "duration_over_reconfig_cycle": duration_over_15s,
            "proc_delay_s": proc_delay_s,
            "proc_delay_over_packet_serialization": proc_ratio,
            "proc_delay_over_packet_serialization_time": proc_ratio,
            "proc_delay_over_packet_tx_time": proc_ratio,
            "control_enabled": control_enabled,
            "control_interval_s": control_interval_s,
            "control_effective_period_s": effective_period,
            "control_trigger": control_trigger,
            "control_vis_k": vis_k,
            "control_edges_per_generation": control_edges,
            "control_packet_bits": control_packet_bits,
            "control_theoretical_bps": control_bps,
            "control_theoretical_overhead_fraction": control_fraction,
            "control_overhead_fraction_theoretical": control_fraction,
            "control_overhead_fraction": control_fraction,
            "control_theoretical_overhead_vs_injected": control_vs_injected,
            "isl_rate_model": isl_info["rate_model"],
            "access_rate_model": uplink_info["rate_model"],
            "access_dvbs2x_zenith_mbps": (
                uplink_info["zenith_bps"] / 1e6
                if uplink_info["zenith_bps"] is not None
                else None
            ),
            "access_dvbs2x_horizon_mbps": (
                uplink_info["horizon_bps"] / 1e6
                if uplink_info["horizon_bps"] is not None
                else None
            ),
            "access_downlink_mbps": downlink_mbps,
            "reference_packet_bits": REFERENCE_PACKET_BITS,
        }
    )


def _audit_demand(
    config: Mapping[str, Any],
    arrival_rows: Sequence[Mapping[str, Any]],
    city_ids: Sequence[str],
    *,
    access_mbps: float | None,
    downlink_mbps: float | None = None,
) -> dict[str, Any]:
    duration_s = _finite_float(config.get("duration_s"))
    warmup_s = _finite_float(config.get("warmup_s"))
    if warmup_s is None:
        warmup_s = 0.0
    steady_s = duration_s - warmup_s if duration_s is not None else None

    total_bits = sum(int(row["bits"]) for row in arrival_rows)
    steady_bits = sum(
        int(row["bits"]) for row in arrival_rows if row["emit_time_s"] >= warmup_s
    )
    total_injected_bps = (
        total_bits / duration_s
        if duration_s is not None and duration_s > 0.0
        else None
    )
    total_injected_mbps = (
        total_injected_bps / 1e6 if total_injected_bps is not None else None
    )
    steady_injected_mbps = (
        steady_bits / steady_s / 1e6
        if steady_s is not None and steady_s > 0.0
        else None
    )

    od_pairs = sorted(
        {(int(row["src_cell"]), int(row["dst_cell"])) for row in arrival_rows}
    )
    cell_ids = list(city_ids)
    max_cell = max(len(cell_ids), max((max(pair) + 1 for pair in od_pairs), default=0))
    if len(cell_ids) < max_cell:
        cell_ids.extend(f"cell_{index}" for index in range(len(cell_ids), max_cell))

    uplink_bits: dict[int, int] = defaultdict(int)
    downlink_bits: dict[int, int] = defaultdict(int)
    total_cell_bits: dict[int, int] = defaultdict(int)
    for row in arrival_rows:
        bits = int(row["bits"])
        source = int(row["src_cell"])
        target = int(row["dst_cell"])
        uplink_bits[source] += bits
        downlink_bits[target] += bits
        total_cell_bits[source] += bits
        total_cell_bits[target] += bits

    def rate_mbps(bits: int) -> float | None:
        if duration_s is None or duration_s <= 0.0:
            return None
        return bits / duration_s / 1e6

    per_cell_demand = {
        cell_ids[index]: rate_mbps(total_cell_bits.get(index, 0))
        for index in range(max_cell)
    }
    per_cell_uplink = {
        cell_ids[index]: rate_mbps(uplink_bits.get(index, 0))
        for index in range(max_cell)
    }
    per_cell_downlink = {
        cell_ids[index]: rate_mbps(downlink_bits.get(index, 0))
        for index in range(max_cell)
    }
    cell_values = [value for value in per_cell_demand.values() if value is not None]
    uplink_values = [value for value in per_cell_uplink.values() if value is not None]
    downlink_values = [
        value for value in per_cell_downlink.values() if value is not None
    ]
    max_cell_demand = max(cell_values) if cell_values else None
    max_cell_uplink = max(uplink_values) if uplink_values else None
    max_cell_downlink = max(downlink_values) if downlink_values else None
    access_pressure = (
        max_cell_demand / access_mbps
        if max_cell_demand is not None
        and access_mbps is not None
        and access_mbps > 0.0
        else None
    )
    uplink_pressure = (
        max_cell_uplink / access_mbps
        if max_cell_uplink is not None
        and access_mbps is not None
        and access_mbps > 0.0
        else None
    )
    effective_downlink_mbps = (
        downlink_mbps if downlink_mbps is not None else access_mbps
    )
    downlink_pressure = (
        max_cell_downlink / effective_downlink_mbps
        if max_cell_downlink is not None
        and effective_downlink_mbps is not None
        and effective_downlink_mbps > 0.0
        else None
    )

    reference_route = {
        "status": "not_run",
        "routing": "shortest_delay",
        "fault_free": True,
        "peak_isl_utilization": None,
        "steady_peak_isl_utilization": None,
        "mean_utilization": None,
        "bottleneck_edge_pressure": None,
        "estimated_saturation_load_multiplier": None,
        "isl_queue_drops": None,
        "access_queue_drops": None,
    }
    return _jsonable(
        {
            "duration_s": duration_s,
            "warmup_s": warmup_s,
            "steady_s": steady_s,
            "arrival_count": len(arrival_rows),
            "total_bits": total_bits,
            "total_injected_bps": total_injected_bps,
            "total_injected_mbps": total_injected_mbps,
            "steady_injected_mbps": steady_injected_mbps,
            "od_pair_count": len(od_pairs),
            "od_pairs": [list(pair) for pair in od_pairs],
            "cell_count": max_cell,
            "per_cell_demand_mbps": per_cell_demand,
            "per_cell_uplink_demand_mbps": per_cell_uplink,
            "per_cell_downlink_demand_mbps": per_cell_downlink,
            "max_cell_demand_mbps": max_cell_demand,
            "max_cell_uplink_mbps": max_cell_uplink,
            "max_cell_downlink_mbps": max_cell_downlink,
            "access_pressure_ratio": access_pressure,
            "max_access_pressure_ratio": access_pressure,
            "single_hop_access_pressure_ratio": access_pressure,
            "max_cell_uplink_pressure_ratio": uplink_pressure,
            "max_cell_downlink_pressure_ratio": downlink_pressure,
            "reference_route": reference_route,
        }
    )


def _run_probe(
    bundle: Any,
    config: Mapping[str, Any],
    *,
    fault_free: bool,
    shortest_delay_reference: bool = False,
) -> Mapping[str, Any]:
    from . import runner

    probe_config = copy.deepcopy(dict(config))
    if shortest_delay_reference:
        probe_config["routing"] = "shortest_delay"
        learning = probe_config.get("learning")
        if isinstance(learning, Mapping):
            learning = copy.deepcopy(dict(learning))
            learning["mode"] = "off"
            probe_config["learning"] = learning
    outages: list[dict[str, Any]]
    if fault_free:
        outages = []
    else:
        outages = [dict(row) for row in _outage_rows(bundle)]
    arrival_rows = _arrival_rows(bundle)
    cells = _bundle_cells(bundle)
    summary = runner.run_policy(
        probe_config,
        cells,
        arrival_rows,
        outages,
        device="cpu",
        ephemeris=_get(bundle, "ephemeris", None),
        topology=_get(bundle, "topology", None),
    )
    if not isinstance(summary, Mapping):
        raise TypeError("native simulation finalize() must return a mapping")
    return summary


def _percentage(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return 100.0 * float(count) / float(total)


def _reference_sim_report(
    summary: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    arrival_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ledger = summary.get("ledger")
    if not isinstance(ledger, Mapping):
        raise ValueError("native summary is missing ledger")
    packets_raw = ledger.get("packets")
    bits_raw = ledger.get("bits")
    if not isinstance(packets_raw, Sequence) or isinstance(packets_raw, (str, bytes)):
        raise ValueError("ledger.packets must be a sequence")
    if not isinstance(bits_raw, Sequence) or isinstance(bits_raw, (str, bytes)):
        raise ValueError("ledger.bits must be a sequence")
    packets = [int(value) for value in packets_raw]
    bits = [int(value) for value in bits_raw]
    if len(packets) != len(_FATE_NAMES) or len(bits) != len(_FATE_NAMES):
        raise ValueError(
            "ledger fate arrays must have seven entries matching native Fate order"
        )
    emitted_packets = int(ledger.get("emitted_packets", 0))
    emitted_bits = int(ledger.get("emitted_bits", 0))
    packet_sum = sum(packets)
    bit_sum = sum(bits)
    expected_packets = len(arrival_rows)
    expected_bits = sum(int(row["bits"]) for row in arrival_rows)
    packet_diff = emitted_packets - packet_sum
    ingress_packet_diff = packet_sum - expected_packets
    bit_diff = emitted_bits - bit_sum
    ingress_bit_diff = bit_sum - expected_bits
    conservation_error = float(
        max(
            abs(packet_diff),
            abs(ingress_packet_diff),
            abs(bit_diff),
            abs(ingress_bit_diff),
        )
    )
    total = emitted_packets if emitted_packets > 0 else packet_sum
    percent = [_percentage(count, total) for count in packets]
    delivered_pct = percent[0]
    geo_pct = percent[3]
    outage_pct = percent[4]
    isl_drop_pct = percent[1]
    access_drop_pct = percent[2]
    physical_unreachable_pct = geo_pct + outage_pct
    queue_drop_pct = isl_drop_pct + access_drop_pct
    hop_drop_pct = percent[5]
    in_sys_pct = percent[6]

    control = summary.get("control")
    control = control if isinstance(control, Mapping) else {}
    packet_counts = {
        "delivered": packets[0],
        "isl_queue_full": packets[1],
        "access_queue_full": packets[2],
        "geometry_loss_in_flight": packets[3],
        "outage_loss_in_flight": packets[4],
        "hop_limit": packets[5],
        "in_system_at_stop": packets[6],
    }
    metrics = {
        "max_isl_utilization": _finite_float(summary.get("max_isl_utilization")),
        "steady_max_isl_utilization": _finite_float(
            summary.get("steady_max_isl_utilization")
        ),
        "mean_utilization": _finite_float(summary.get("mean_utilization")),
        "steady_delivery_rate": _finite_float(summary.get("steady_delivery_rate")),
        "mean_delay_s": _finite_float(summary.get("mean_delay_s")),
        "mean_hops": _finite_float(summary.get("mean_hops")),
        "steady_emitted_packets": _finite_float(
            summary.get("steady_emitted_packets")
        ),
        "steady_in_system_at_stop_packets": _finite_float(
            summary.get("steady_in_system_at_stop_packets")
        ),
        "steady_isl_queue_drops": _finite_float(
            summary.get("steady_isl_queue_drops")
        ),
        "steady_access_queue_drops": _finite_float(
            summary.get("steady_access_queue_drops")
        ),
        "control_overhead_bps": _finite_float(control.get("control_overhead_bps")),
    }
    return _jsonable(
        {
            "probe": "native_analytic_probe",
            "routing": config.get("routing"),
            "fault_free": False,
            "duration_s": _finite_float(config.get("duration_s")),
            "arrival_count": expected_packets,
            "emitted_packets": emitted_packets,
            "emitted_bits": emitted_bits,
            "conservation": {
                "emitted_packets": emitted_packets,
                "emitted_bits": emitted_bits,
                "packet_sum": packet_sum,
                "bit_sum": bit_sum,
                "expected_packets": expected_packets,
                "expected_bits": expected_bits,
                "packet_diff": packet_diff,
                "bit_diff": bit_diff,
                "ingress_packet_diff": ingress_packet_diff,
                "ingress_bit_diff": ingress_bit_diff,
                "ok": conservation_error == 0.0,
            },
            "conservation_error": conservation_error,
            "packet_conservation_error": float(abs(packet_diff)),
            "ingress_packet_conservation_error": float(abs(ingress_packet_diff)),
            "bit_conservation_error": float(abs(bit_diff)),
            "delivered_pct": delivered_pct,
            "physical_unreachable_pct": physical_unreachable_pct,
            "queue_drop_pct": queue_drop_pct,
            "hop_drop_pct": hop_drop_pct,
            "in_sys_pct": in_sys_pct,
            "breakdown_pct": {
                "geometry_loss": geo_pct,
                "outage_loss": outage_pct,
                "isl_queue_drop": isl_drop_pct,
                "access_queue_drop": access_drop_pct,
            },
            "packet_counts": packet_counts,
            "bit_counts": dict(zip(_FATE_NAMES, bits, strict=True)),
            "metrics": metrics,
        }
    )


def _satellite_positions_km(
    bundle: Any, config: Mapping[str, Any], *, at_s: float
) -> np.ndarray | None:
    ephemeris = _get(bundle, "ephemeris", None)
    if ephemeris is not None and hasattr(ephemeris, "ecef_km"):
        ecef = np.asarray(ephemeris.ecef_km, dtype=np.float64)
        if ecef.ndim == 3 and ecef.shape[0] > 0:
            if ecef.shape[0] == 1:
                return ecef[0]
            dt_s = _positive_float(_get(ephemeris, "dt_s", None)) or 1.0
            # Mirror geometry.cpp:75-107 linear interpolation on the closed ephemeris domain.
            end_s = float(ecef.shape[0] - 1) * dt_s
            t_clamped = min(end_s, max(0.0, float(at_s)))
            if t_clamped == end_s:
                step = ecef.shape[0] - 2
            else:
                step = min(ecef.shape[0] - 2, max(0, int(math.floor(t_clamped / dt_s))))
            fraction = (t_clamped - float(step) * dt_s) / dt_s
            return ecef[step] + fraction * (ecef[step + 1] - ecef[step])
    orbit = _section(config, "orbit")
    satellites = _positive_int(orbit.get("satellites"))
    planes = _positive_int(orbit.get("planes"))
    if satellites is None or planes is None or satellites % planes != 0:
        return None
    per_plane = satellites // planes
    altitude_km = _positive_float(orbit.get("altitude_km")) or 550.0
    inclination_deg = _finite_float(orbit.get("inclination_deg"))
    if inclination_deg is None:
        inclination_deg = 53.0
    epoch_s = _finite_float(orbit.get("epoch_s"))
    if epoch_s is None:
        epoch_s = 0.0
    walker = str(orbit.get("walker", "delta"))
    raan_span = math.pi if walker == "star" else 2.0 * math.pi
    radius_km = _EARTH_RADIUS_KM + altitude_km
    period_s = 2.0 * math.pi * math.sqrt((radius_km**3) / _MU_KM3_S2)
    inc = math.radians(inclination_deg)
    cos_i = math.cos(inc)
    sin_i = math.sin(inc)
    at = float(at_s) + epoch_s
    positions = np.empty((satellites, 3), dtype=np.float64)
    # Mirror cpp_core/src/geometry.cpp:184-224 exact ECEF Walker formula
    # (including epoch_s, walker='star' pi span, and Earth rotation).
    for sat in range(satellites):
        plane = sat // per_plane
        within = sat % per_plane
        raan = raan_span * plane / planes
        phase = 2.0 * math.pi * (within / per_plane + at / period_s)
        lon_shift = raan - _EARTH_ROTATION_RAD_S * at
        if sin_i == 0.0:
            longitude = (phase + lon_shift + math.pi) % (2.0 * math.pi)
            if longitude < 0.0:
                longitude += 2.0 * math.pi
            longitude -= math.pi
            positions[sat, 0] = radius_km * math.cos(longitude)
            positions[sat, 1] = radius_km * math.sin(longitude)
            positions[sat, 2] = 0.0
        else:
            sin_p, cos_p = math.sin(phase), math.cos(phase)
            sin_s, cos_s = math.sin(lon_shift), math.cos(lon_shift)
            x_orb = radius_km * cos_p
            y_orb = radius_km * cos_i * sin_p
            positions[sat, 0] = x_orb * cos_s - y_orb * sin_s
            positions[sat, 1] = x_orb * sin_s + y_orb * cos_s
            positions[sat, 2] = radius_km * sin_i * sin_p
    return positions


def _cell_ecef_km(cells: Sequence[Any]) -> np.ndarray | None:
    if not cells:
        return None
    earth_r_km = 6371.0
    coords = np.empty((len(cells), 3), dtype=np.float64)
    for idx, cell in enumerate(cells):
        if isinstance(cell, Mapping):
            lat_deg = _finite_float(cell.get("lat_deg"))
            lon_deg = _finite_float(cell.get("lon_deg"))
        elif isinstance(cell, Sequence) and not isinstance(cell, (str, bytes)) and len(cell) >= 2:
            lat_deg = _finite_float(cell[0])
            lon_deg = _finite_float(cell[1])
        else:
            lat_deg = _finite_float(_get(cell, "lat_deg", None))
            lon_deg = _finite_float(_get(cell, "lon_deg", None))
        if lat_deg is None or lon_deg is None:
            return None
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        coords[idx, 0] = earth_r_km * math.cos(lat) * math.cos(lon)
        coords[idx, 1] = earth_r_km * math.cos(lat) * math.sin(lon)
        coords[idx, 2] = earth_r_km * math.sin(lat)
    return coords


def _isl_physically_available(
    sat_pos: np.ndarray,
    u: int,
    v: int,
    *,
    dist_km: float,
    config: Mapping[str, Any],
    topology: Any,
) -> bool:
    """Mirror geometry.cpp:827-884 physical ISL range, Earth-occlusion, and polar checks."""

    orbit = _section(config, "orbit")
    satellites = _positive_int(orbit.get("satellites"))
    planes = _positive_int(orbit.get("planes"))
    same_plane = False
    if satellites is not None and planes is not None and satellites % planes == 0:
        per_plane = satellites // planes
        same_plane = (u // per_plane) == (v // per_plane)
    intra_limit = _positive_float(orbit.get("max_isl_intra_km"))
    inter_limit = _positive_float(orbit.get("max_isl_inter_km"))
    topo_limit = _positive_float(_get(topology, "max_range_km", None))
    # Mirror geometry.cpp:827-830: always use the configured orbit intra/inter-plane
    # range limit rather than letting topology.max_range_km override it.
    range_limit = intra_limit if same_plane else inter_limit
    if range_limit is None:
        range_limit = intra_limit or inter_limit or topo_limit
    if range_limit is not None and not (range_limit - dist_km > 0.0):
        return False

    earth_r_km = 6371.0
    min_clearance = _finite_float(orbit.get("min_isl_clearance_km"))
    clearance_km = max(0.0, min_clearance) if min_clearance is not None else 0.0
    if bool(orbit.get("geometry_loss", True)) and dist_km > 0.0:
        first = sat_pos[u]
        second = sat_pos[v]
        delta = second - first
        if float(np.dot(first, delta)) < 0.0 and float(np.dot(second, -delta)) < 0.0:
            closest_r = float(np.linalg.norm(np.cross(first, second))) / dist_km
        else:
            closest_r = min(float(np.linalg.norm(first)), float(np.linalg.norm(second)))
        if closest_r - (earth_r_km + clearance_km) <= 0.0:
            return False

    polar_deg = _finite_float(orbit.get("polar_lat_threshold_deg"))
    if polar_deg is not None and polar_deg < 90.0:
        sin_thresh = math.sin(math.radians(polar_deg))
        for idx in (u, v):
            pos = sat_pos[idx]
            norm = float(np.linalg.norm(pos))
            if norm > 0.0 and (sin_thresh - abs(float(pos[2])) / norm) <= 0.0:
                return False
    return True


def _compute_offered_reference_pressure(
    bundle: Any,
    config: Mapping[str, Any],
    arrival_rows: Sequence[Mapping[str, Any]],
    *,
    slots: tuple[tuple[int | None, ...], ...] | None,
) -> dict[str, Any]:
    """Compute pure offered OD demand pressure along fault-free shortest paths.

    Unlike simulated transmitted ISL utilization (which physically saturates at 1.0),
    offered bottleneck edge pressure ``offered_bps / capacity_bps`` can exceed 1.0
    under overload so ``estimated_saturation_load_multiplier = 1 / pressure`` stays
    informative across light, nominal, and overloaded regimes.
    """

    isl_link = _section(config, "links").get("isl")
    isl_link_map = isl_link if isinstance(isl_link, Mapping) else {}
    isl_rate_model = str(isl_link_map.get("rate_model", "constant"))
    isl_rf = (
        isl_link_map.get("rf")
        if isl_rate_model == "dvbs2x" and isinstance(isl_link_map.get("rf"), Mapping)
        else None
    )
    isl_const_bps = (
        _positive_float(isl_link_map.get("constant_bps"))
        if isl_rf is None
        else None
    )
    duration_s = _positive_float(config.get("duration_s"))
    warmup_s = _finite_float(config.get("warmup_s"))
    if warmup_s is None:
        warmup_s = 0.0
    steady_s = duration_s - warmup_s if duration_s is not None else None
    if (
        slots is None
        or (isl_rf is None and isl_const_bps is None)
        or duration_s is None
        or not arrival_rows
    ):
        return {
            "offered_bottleneck_edge_pressure": None,
            "offered_bottleneck_edge": None,
            "offered_bottleneck_mbps": None,
            "estimated_saturation_load_multiplier": None,
        }

    eval_t = warmup_s + 0.5 * steady_s if steady_s is not None and steady_s > 0.0 else 0.0
    sat_pos = _satellite_positions_km(bundle, config, at_s=eval_t)
    cell_pos = _cell_ecef_km(_bundle_cells(bundle))
    if sat_pos is None or cell_pos is None or sat_pos.shape[0] != len(slots):
        return {
            "offered_bottleneck_edge_pressure": None,
            "offered_bottleneck_edge": None,
            "offered_bottleneck_mbps": None,
            "estimated_saturation_load_multiplier": None,
        }

    # Mirror kernel.cpp:3698-3717 and geometry.cpp:733-754: require
    # elevation_deg > min_elevation_deg and select the highest-elevation visible
    # satellite per cell; leave unserved cells as None instead of fabricating paths.
    orbit = _section(config, "orbit")
    min_el_deg = _finite_float(orbit.get("min_elevation_deg"))
    if min_el_deg is None:
        min_el_deg = 10.0
    up_vecs = cell_pos / _EARTH_RADIUS_KM
    deltas = sat_pos[None, :, :] - cell_pos[:, None, :]
    ranges = np.linalg.norm(deltas, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_z = np.einsum("ijk,ik->ij", deltas, up_vecs) / ranges
    cos_z = np.clip(cos_z, -1.0, 1.0)
    elev_deg = np.degrees(np.arcsin(cos_z))
    visible = (ranges > 0.0) & (elev_deg > min_el_deg)
    cell_to_sat: list[int | None] = []
    for c_idx in range(cell_pos.shape[0]):
        vis_indices = np.flatnonzero(visible[c_idx])
        if vis_indices.size == 0:
            cell_to_sat.append(None)
        else:
            best_local = int(np.argmax(elev_deg[c_idx, vis_indices]))
            cell_to_sat.append(int(vis_indices[best_local]))

    steady_rows = (
        [row for row in arrival_rows if row["emit_time_s"] >= warmup_s]
        if steady_s is not None and steady_s > 0.0
        else []
    )
    if steady_rows and steady_s is not None and steady_s > 0.0:
        active_rows = steady_rows
        window_s = steady_s
    else:
        active_rows = list(arrival_rows)
        window_s = duration_s

    od_bits: dict[tuple[int, int], int] = defaultdict(int)
    od_cell_pairs: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    unserved_pairs: set[tuple[int, int]] = set()
    unserved_bits = 0
    for row in active_rows:
        src_cell = int(row["src_cell"])
        dst_cell = int(row["dst_cell"])
        if not (0 <= src_cell < len(cell_to_sat) and 0 <= dst_cell < len(cell_to_sat)):
            continue
        src_sat = cell_to_sat[src_cell]
        dst_sat = cell_to_sat[dst_cell]
        if src_sat is None or dst_sat is None:
            unserved_pairs.add((src_cell, dst_cell))
            unserved_bits += int(row["bits"])
            continue
        if src_sat != dst_sat:
            od_bits[(src_sat, dst_sat)] += int(row["bits"])
            od_cell_pairs[(src_sat, dst_sat)].add((src_cell, dst_cell))

    if not od_bits:
        return {
            "offered_bottleneck_edge_pressure": 0.0,
            "offered_bottleneck_edge": None,
            "offered_bottleneck_mbps": 0.0,
            "estimated_saturation_load_multiplier": None,
            "unserved_od_pair_count": len(unserved_pairs),
            "unserved_offered_mbps": unserved_bits / window_s / 1e6 if window_s > 0.0 else 0.0,
        }

    n_sats = len(slots)
    topology = _get(bundle, "topology", None)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_sats)]
    rev: list[list[tuple[int, float]]] = [[] for _ in range(n_sats)]
    edge_cap_bps: dict[tuple[int, int], float] = {}
    for u, row in enumerate(slots):
        for peer in row:
            if peer is None:
                continue
            dist = float(np.linalg.norm(sat_pos[u] - sat_pos[peer]))
            if not math.isfinite(dist) or dist <= 0.0:
                continue
            if not _isl_physically_available(
                sat_pos,
                u,
                peer,
                dist_km=dist,
                config=config,
                topology=topology,
            ):
                continue
            if isl_rf is not None:
                cap = _dvbs2x_rate_bps(isl_rf, dist)
                if cap is None or not (cap > 0.0):
                    continue
            else:
                assert isl_const_bps is not None
                cap = isl_const_bps
            edge_cap_bps[(u, peer)] = cap
            adj[u].append((peer, dist))
            rev[peer].append((u, dist))

    by_dst: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for (src_sat, dst_sat), bits in od_bits.items():
        by_dst[dst_sat].append((src_sat, bits, bits / window_s))

    edge_offered_bps: dict[tuple[int, int], float] = defaultdict(float)
    for dst_sat, sources in by_dst.items():
        dist_arr = [math.inf] * n_sats
        next_hop: list[int | None] = [None] * n_sats
        dist_arr[dst_sat] = 0.0
        heap: list[tuple[float, int]] = [(0.0, dst_sat)]
        while heap:
            d_val, node = heapq.heappop(heap)
            if d_val > dist_arr[node]:
                continue
            for pred, weight in rev[node]:
                cand = d_val + weight
                if cand < dist_arr[pred] - 1e-12 or (
                    abs(cand - dist_arr[pred]) <= 1e-12
                    and (next_hop[pred] is None or node < next_hop[pred])
                ):
                    dist_arr[pred] = cand
                    next_hop[pred] = node
                    heapq.heappush(heap, (cand, pred))
        for src_sat, bits, rate_bps in sources:
            if not math.isfinite(dist_arr[src_sat]) or next_hop[src_sat] is None:
                unserved_pairs.update(od_cell_pairs[(src_sat, dst_sat)])
                unserved_bits += bits
                continue
            cur = src_sat
            seen = {cur}
            traversed: list[tuple[int, int]] = []
            reached = False
            while cur != dst_sat:
                nxt = next_hop[cur]
                if nxt is None or nxt in seen:
                    break
                traversed.append((cur, nxt))
                seen.add(nxt)
                cur = nxt
            if cur == dst_sat:
                reached = True
            if reached:
                for edge_key in traversed:
                    edge_offered_bps[edge_key] += rate_bps
            else:
                unserved_pairs.update(od_cell_pairs[(src_sat, dst_sat)])
                unserved_bits += bits

    if not edge_offered_bps:
        return {
            "offered_bottleneck_edge_pressure": 0.0,
            "offered_bottleneck_edge": None,
            "offered_bottleneck_mbps": 0.0,
            "estimated_saturation_load_multiplier": None,
            "unserved_od_pair_count": len(unserved_pairs),
            "unserved_offered_mbps": unserved_bits / window_s / 1e6 if window_s > 0.0 else 0.0,
        }
    edge_pressures = {
        edge: offered_bps / edge_cap_bps[edge]
        for edge, offered_bps in edge_offered_bps.items()
        if edge in edge_cap_bps and edge_cap_bps[edge] > 0.0
    }
    if not edge_pressures:
        return {
            "offered_bottleneck_edge_pressure": 0.0,
            "offered_bottleneck_edge": None,
            "offered_bottleneck_mbps": 0.0,
            "estimated_saturation_load_multiplier": None,
            "unserved_od_pair_count": len(unserved_pairs),
            "unserved_offered_mbps": unserved_bits / window_s / 1e6 if window_s > 0.0 else 0.0,
        }
    bottleneck_edge, pressure = max(
        edge_pressures.items(), key=lambda item: (item[1], -item[0][0], -item[0][1])
    )
    max_bps = edge_offered_bps[bottleneck_edge]
    saturation = 1.0 / pressure if pressure > 0.0 else None
    return {
        "offered_bottleneck_edge_pressure": pressure,
        "offered_bottleneck_edge": [int(bottleneck_edge[0]), int(bottleneck_edge[1])],
        "offered_bottleneck_mbps": max_bps / 1e6,
        "estimated_saturation_load_multiplier": saturation,
        "unserved_od_pair_count": len(unserved_pairs),
        "unserved_offered_mbps": unserved_bits / window_s / 1e6 if window_s > 0.0 else 0.0,
    }


def _reference_route_from_summary(
    summary: Mapping[str, Any],
    *,
    offered: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    peak = _finite_float(summary.get("max_isl_utilization"))
    steady_peak = _finite_float(summary.get("steady_max_isl_utilization"))
    mean = _finite_float(summary.get("mean_utilization"))
    transmitted_peak = steady_peak if steady_peak is not None else peak
    offered_pressure = (
        _finite_float(offered.get("offered_bottleneck_edge_pressure"))
        if isinstance(offered, Mapping)
        else None
    )
    offered_edge = (
        offered.get("offered_bottleneck_edge")
        if isinstance(offered, Mapping)
        else None
    )
    offered_mbps = (
        _finite_float(offered.get("offered_bottleneck_mbps"))
        if isinstance(offered, Mapping)
        else None
    )
    unserved_od_pair_count = (
        int(offered["unserved_od_pair_count"])
        if isinstance(offered, Mapping) and offered.get("unserved_od_pair_count") is not None
        else None
    )
    unserved_offered_mbps = (
        _finite_float(offered.get("unserved_offered_mbps"))
        if isinstance(offered, Mapping)
        else None
    )
    saturation = (
        1.0 / offered_pressure
        if offered_pressure is not None and offered_pressure > 0.0
        else None
    )
    return {
        "status": "computed",
        "routing": "shortest_delay",
        "fault_free": True,
        "pressure_basis": (
            "offered_od_demand_on_fault_free_shortest_path"
            if offered_pressure is not None
            else "unavailable"
        ),
        "offered_bottleneck_edge_pressure": offered_pressure,
        "offered_bottleneck_edge": offered_edge,
        "offered_bottleneck_mbps": offered_mbps,
        "unserved_od_pair_count": unserved_od_pair_count,
        "unserved_offered_mbps": unserved_offered_mbps,
        "transmitted_peak_isl_utilization": peak,
        "transmitted_steady_peak_isl_utilization": steady_peak,
        "transmitted_mean_utilization": mean,
        "peak_isl_utilization": peak,
        "steady_peak_isl_utilization": steady_peak,
        "mean_utilization": mean,
        "bottleneck_edge_pressure": offered_pressure,
        "peak_utilization": peak,
        "bottleneck_link_utilization": transmitted_peak,
        "estimated_saturation_load_multiplier": saturation,
        "isl_queue_drops": _finite_float(summary.get("steady_isl_queue_drops")),
        "access_queue_drops": _finite_float(
            summary.get("steady_access_queue_drops")
        ),
    }


def _audit_bundle(
    bundle: Any,
    *,
    case_id: str,
    run_reference_sim: bool,
    max_range_km: float | None,
    config_override: Mapping[str, Any] | None,
    estimate_isl_rtt: bool = False,
) -> dict[str, Any]:
    config = (
        copy.deepcopy(dict(config_override))
        if config_override is not None
        else _bundle_config(bundle)
    )
    metadata = _get(bundle, "metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    arrival_rows = _arrival_rows(bundle)
    outage_rows = _outage_rows(bundle)
    city_ids = _city_ids(bundle)

    slots = _topology_slots(bundle, config)
    directed_isl_links, _physical_isl_edges, external_topology = (
        _topology_link_counts(bundle, config)
    )
    gsl_links = len(city_ids)
    topology_report = _audit_topology(
        bundle, config, max_range_km=max_range_km
    )
    outage_report = _audit_outages(
        bundle,
        config,
        outage_rows,
        directed_isl_links=directed_isl_links,
        gsl_links=gsl_links,
        slots=slots,
    )
    uplink_link = _section(config, "links").get("uplink")
    uplink_info = (
        _resolve_link_rate_info(uplink_link, config)
        if isinstance(uplink_link, Mapping)
        else {"effective_bps": None}
    )
    access_bps = uplink_info["effective_bps"]
    access_mbps = access_bps / 1e6 if access_bps is not None else None
    if access_mbps is None:
        access_mbps = _positive_float(metadata.get("access_mbps"))
    downlink_link = _section(config, "links").get("downlink")
    downlink_info = (
        _resolve_link_rate_info(downlink_link, config)
        if isinstance(downlink_link, Mapping)
        else {"effective_bps": None}
    )
    downlink_bps = downlink_info["effective_bps"]
    downlink_mbps = downlink_bps / 1e6 if downlink_bps is not None else None
    if downlink_mbps is None:
        downlink_mbps = _positive_float(metadata.get("access_downlink_mbps"))
    demand_report = _audit_demand(
        config,
        arrival_rows,
        city_ids,
        access_mbps=access_mbps,
        downlink_mbps=downlink_mbps,
    )
    offered_reference = _compute_offered_reference_pressure(
        bundle, config, arrival_rows, slots=slots
    )
    if offered_reference["offered_bottleneck_edge_pressure"] is not None:
        demand_report["reference_route"].update(
            {
                "status": "computed_offered",
                "pressure_basis": "offered_od_demand_on_fault_free_shortest_path",
                "offered_bottleneck_edge_pressure": offered_reference[
                    "offered_bottleneck_edge_pressure"
                ],
                "offered_bottleneck_edge": offered_reference["offered_bottleneck_edge"],
                "offered_bottleneck_mbps": offered_reference["offered_bottleneck_mbps"],
                "bottleneck_edge_pressure": offered_reference[
                    "offered_bottleneck_edge_pressure"
                ],
                "estimated_saturation_load_multiplier": offered_reference[
                    "estimated_saturation_load_multiplier"
                ],
                "unserved_od_pair_count": offered_reference.get(
                    "unserved_od_pair_count", 0
                ),
                "unserved_offered_mbps": offered_reference.get(
                    "unserved_offered_mbps", 0.0
                ),
            }
        )
    scaling_report = _audit_scaling(
        config,
        metadata,
        directed_isl_links=directed_isl_links,
        external_topology=external_topology,
        total_injected_bps=demand_report.get("total_injected_bps"),
        estimate_isl_rtt=estimate_isl_rtt,
        ephemeris=_get(bundle, "ephemeris", None),
        topology=_get(bundle, "topology", None),
    )

    reference_sim: dict[str, Any] | None = None
    if run_reference_sim:
        actual_summary = _run_probe(bundle, config, fault_free=False)
        reference_sim = _reference_sim_report(
            actual_summary, config=config, arrival_rows=arrival_rows
        )
        learning = _section(config, "learning")
        can_reuse = (
            not outage_rows
            and config.get("routing") == "shortest_delay"
            and learning.get("mode", "off") == "off"
        )
        if can_reuse:
            reference_summary = actual_summary
        else:
            reference_summary = _run_probe(
                bundle,
                config,
                fault_free=True,
                shortest_delay_reference=True,
            )
        demand_report["reference_route"] = _reference_route_from_summary(
            reference_summary,
            offered=offered_reference,
        )

    report: dict[str, Any] = {
        "case_id": str(case_id),
        "topology": topology_report,
        "outages": outage_report,
        "scaling": scaling_report,
        "demand": demand_report,
    }
    if reference_sim is not None:
        report["reference_sim"] = reference_sim
    return _jsonable(report)


def audit_scenario_bundle(
    bundle: Any,
    *,
    case_id: str = "",
    run_reference_sim: bool = False,
    max_range_km: float | None = None,
    estimate_isl_rtt: bool = False,
) -> dict[str, Any]:
    """Audit one scenario bundle and return a strictly JSON-safe report."""

    return _audit_bundle(
        bundle,
        case_id=case_id,
        run_reference_sim=run_reference_sim,
        max_range_km=max_range_km,
        config_override=None,
        estimate_isl_rtt=estimate_isl_rtt,
    )


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[str(key)] = _deep_merge(result[key], value)
        else:
            result[str(key)] = copy.deepcopy(value)
    return result


def _missing_tle_env(overrides: Mapping[str, Any]) -> tuple[str | None, str | None]:
    placeholder = overrides.get("tle_path")
    mapping = {
        "${LEO_TLE_PATH}": "LEO_TLE_PATH",
        "${LEO_TLE_1584_PATH}": "LEO_TLE_1584_PATH",
    }
    env_name = mapping.get(placeholder)
    if env_name is None:
        return None, None
    value = os.environ.get(env_name, "")
    if not value.strip():
        return env_name, f"{env_name} is not set"
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        return env_name, f"{env_name} does not point to an existing absolute file"
    return None, None


def _resolve_tle_overrides(
    overrides: dict[str, Any], *, suite: str = "v2"
) -> dict[str, Any]:
    placeholder = overrides.get("tle_path")
    if placeholder == "${LEO_TLE_PATH}":
        from .benchmark import tle_input

        overrides["tle_path"] = tle_input()
    elif placeholder == "${LEO_TLE_1584_PATH}":
        if suite == "v3":
            from .benchmark_v3 import tle_1584_input
        else:
            from .benchmark_v2 import tle_1584_input

        overrides["tle_path"] = tle_1584_input()
    return overrides


def audit_clean12_cases(
    case_ids: Sequence[str] | None = None,
    *,
    skip_missing_tle: bool = True,
    run_reference_sim: bool = False,
) -> dict[str, Any]:
    """Audit selected or all cases from ``benchmark_v2.cases()``."""

    from . import benchmark_v2, scenarios

    all_cases = benchmark_v2.cases()
    metadata = benchmark_v2.metadata()
    if case_ids is None:
        selected = list(all_cases.keys())
    elif isinstance(case_ids, (str, bytes)):
        selected = [case_ids.decode() if isinstance(case_ids, bytes) else case_ids]
    else:
        selected = [str(case_id) for case_id in case_ids]
    unknown = [case_id for case_id in selected if case_id not in all_cases]
    if unknown:
        raise ValueError(f"unknown benchmark_v2 case(s): {', '.join(unknown)}")

    reports: dict[str, Any] = {}
    counts = {"ok": 0, "skipped_missing_tle": 0}
    for case_id in selected:
        case = all_cases[case_id]
        overrides = copy.deepcopy(dict(case["overrides"]))
        missing_env, reason = _missing_tle_env(overrides)
        if missing_env is not None:
            if not skip_missing_tle:
                raise ValueError(f"{case_id}: {reason}")
            reports[case_id] = _jsonable(
                {
                    "case_id": case_id,
                    "status": "skipped_missing_tle",
                    "missing_env": missing_env,
                    "reason": reason,
                    "scenario": case["scenario"],
                    "scale": case["scale"],
                    "arm": case.get("arm"),
                    "benchmark_metadata": metadata.get(case_id),
                }
            )
            counts["skipped_missing_tle"] += 1
            continue
        overrides = _resolve_tle_overrides(overrides)
        requested_arm = case.get("arm", "default")
        bundle = scenarios.build_scenario(
            case["scenario"],
            scale=case["scale"],
            requested_arm=requested_arm,
            **overrides,
        )
        config = _deep_merge(bundle.config, case.get("config_overrides", {}))
        report = _audit_bundle(
            bundle,
            case_id=case_id,
            run_reference_sim=run_reference_sim,
            max_range_km=None,
            config_override=config,
        )
        report["status"] = "ok"
        report["benchmark_metadata"] = metadata.get(case_id)
        reports[case_id] = _jsonable(report)
        counts["ok"] += 1

    return _jsonable(
        {
            "schema_version": "leo-fast-scenario-audit/v1",
            "case_ids": selected,
            "counts": counts,
            "cases": reports,
        }
    )


def audit_benchmark_v3_cases(
    case_ids: Sequence[str] | None = None,
    *,
    skip_missing_tle: bool = True,
    run_reference_sim: bool = False,
) -> dict[str, Any]:
    """Audit selected or all cases from ``benchmark_v3.cases()``."""

    from . import benchmark_v3, scenarios

    all_cases = benchmark_v3.cases()
    metadata = benchmark_v3.metadata()
    if case_ids is None:
        selected = list(all_cases.keys())
    elif isinstance(case_ids, (str, bytes)):
        selected = [case_ids.decode() if isinstance(case_ids, bytes) else case_ids]
    else:
        selected = [str(case_id) for case_id in case_ids]
    unknown = [case_id for case_id in selected if case_id not in all_cases]
    if unknown:
        raise ValueError(f"unknown benchmark_v3 case(s): {', '.join(unknown)}")

    reports: dict[str, Any] = {}
    counts = {"ok": 0, "skipped_missing_tle": 0}
    for case_id in selected:
        case = all_cases[case_id]
        overrides = copy.deepcopy(dict(case["overrides"]))
        missing_env, reason = _missing_tle_env(overrides)
        if missing_env is not None:
            if not skip_missing_tle:
                raise ValueError(f"{case_id}: {reason}")
            reports[case_id] = _jsonable(
                {
                    "case_id": case_id,
                    "status": "skipped_missing_tle",
                    "missing_env": missing_env,
                    "reason": reason,
                    "scenario": case["scenario"],
                    "scale": case["scale"],
                    "arm": case.get("arm"),
                    "benchmark_metadata": metadata.get(case_id),
                }
            )
            counts["skipped_missing_tle"] += 1
            continue
        overrides = _resolve_tle_overrides(overrides, suite="v3")
        requested_arm = case.get("arm", "default")
        bundle = scenarios.build_scenario(
            case["scenario"],
            scale=case["scale"],
            requested_arm=requested_arm,
            **overrides,
        )
        config = _deep_merge(bundle.config, case.get("config_overrides", {}))
        report = _audit_bundle(
            bundle,
            case_id=case_id,
            run_reference_sim=run_reference_sim,
            max_range_km=None,
            config_override=config,
            estimate_isl_rtt=True,
        )
        report["status"] = "ok"
        report["benchmark_metadata"] = metadata.get(case_id)
        reports[case_id] = _jsonable(report)
        counts["ok"] += 1

    return _jsonable(
        {
            "schema_version": "leo-fast-scenario-audit/v1",
            "case_ids": selected,
            "counts": counts,
            "cases": reports,
        }
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return "null"
        return f"{number:.4g}"
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Chinese Markdown summary table for audit reports."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    cases_obj = report.get("cases")
    if isinstance(cases_obj, Mapping):
        rows = [item for item in cases_obj.values() if isinstance(item, Mapping)]
    else:
        rows = [report]
    header = (
        "| Case | 状态 | 超距边时占比 | 最坏断连占比 | 分量(t0/worst) | "
        "故障暴露率 | 最小衰减 | 雨衰稳态覆盖 | 绑定steady | buffer_packets | "
        "bdp_packets | Q_max_ms | 接入压力 | 上行压力 | 下行压力 | 总注入Mbps | 参考瓶颈需求压力 | "
        "守恒误差 | 交付% | 物理不可达% | 队列丢弃% | Hop丢弃% | 窗口滞留% |"
    )
    separator = (
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header, separator]
    for item in rows:
        topology = item.get("topology") if isinstance(item.get("topology"), Mapping) else {}
        outages = item.get("outages") if isinstance(item.get("outages"), Mapping) else {}
        rain = (
            outages.get("rain_fade")
            if isinstance(outages.get("rain_fade"), Mapping)
            else {}
        )
        scaling = item.get("scaling") if isinstance(item.get("scaling"), Mapping) else {}
        demand = item.get("demand") if isinstance(item.get("demand"), Mapping) else {}
        reference = (
            demand.get("reference_route")
            if isinstance(demand.get("reference_route"), Mapping)
            else {}
        )
        sim = (
            item.get("reference_sim")
            if isinstance(item.get("reference_sim"), Mapping)
            else {}
        )
        components = (
            f"{_fmt(topology.get('components_t0'))}/"
            f"{_fmt(topology.get('components_worst_step'))}"
        )
        cells = [
            _fmt(item.get("case_id")),
            _fmt(item.get("status")),
            _fmt(topology.get("over_range_edge_time_fraction")),
            _fmt(topology.get("worst_step_over_range_fraction")),
            components,
            _fmt(outages.get("exposure_ratio")),
            _fmt(outages.get("min_rate_scale")),
            _fmt(rain.get("gsl_steady_window_time_coverage")),
            _fmt(rain.get("storm_duration_bound_to_steady_window")),
            _fmt(scaling.get("buffer_packets")),
            _fmt(scaling.get("bdp_packets")),
            _fmt(scaling.get("q_max_ms")),
            _fmt(demand.get("access_pressure_ratio")),
            _fmt(demand.get("max_cell_uplink_pressure_ratio")),
            _fmt(demand.get("max_cell_downlink_pressure_ratio")),
            _fmt(demand.get("total_injected_mbps")),
            _fmt(reference.get("bottleneck_edge_pressure")),
            _fmt(sim.get("conservation_error")),
            _fmt(sim.get("delivered_pct")),
            _fmt(sim.get("physical_unreachable_pct")),
            _fmt(sim.get("queue_drop_pct")),
            _fmt(sim.get("hop_drop_pct")),
            _fmt(sim.get("in_sys_pct")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m leo_fast.scenario_audit",
        description="只读场景真实性与缩尺一致性体检 CLI",
    )
    parser.add_argument(
        "--suite",
        choices=("v2", "v3"),
        default="v2",
        help="基准套件：v2（benchmark_v2_clean12，默认）或 v3（benchmark_v3_two_axis）",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="逗号分隔的基准 case id；缺省审计所选套件的全部场景",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="JSON 输出路径")
    parser.add_argument("--out-md", type=Path, default=None, help="Markdown 输出路径")
    parser.add_argument(
        "--run-reference-sim",
        action="store_true",
        help="运行轻量原生仿真探针并统计守恒与丢包拆解",
    )
    args = parser.parse_args(argv)
    case_ids: list[str] | None
    if args.cases is None:
        case_ids = None
    else:
        case_ids = [part.strip() for part in args.cases.split(",") if part.strip()]
        if not case_ids:
            parser.error("--cases must contain at least one non-empty case ID")
    if args.suite == "v3":
        report = audit_benchmark_v3_cases(
            case_ids,
            skip_missing_tle=True,
            run_reference_sim=args.run_reference_sim,
        )
    else:
        report = audit_clean12_cases(
            case_ids,
            skip_missing_tle=True,
            run_reference_sim=args.run_reference_sim,
        )
    json_text = (
        json.dumps(
            report,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    markdown_text = render_markdown(report)
    if args.out_json is not None:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json_text, encoding="utf-8")
    if args.out_md is not None:
        out = Path(args.out_md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown_text, encoding="utf-8")
    if args.out_json is None and args.out_md is None:
        print(markdown_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "audit_benchmark_v3_cases",
    "audit_clean12_cases",
    "audit_ephemeris_static_topology",
    "audit_scenario_bundle",
    "main",
    "render_markdown",
]
