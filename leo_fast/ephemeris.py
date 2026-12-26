"""Deterministic ephemeris and native reciprocal-topology adapters.

The Tier-3 path parses strict 2LE/3LE records and, unless an explicitly named
offline backend is selected, propagates them with real SGP4/WGS-72.  Synthetic
multi-shell and TLE-Kepler backends are deterministic test or offline backends;
their ``source`` and ``frame`` fields state that they are not SGP4 dynamics.
This module never falls back silently.
"""
from __future__ import annotations

from calendar import isleap
import importlib
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


class EphemerisError(ValueError):
    """Raised for malformed TLE data or invalid ephemeris requests."""


@dataclass(frozen=True, slots=True)
class TleRecord:
    """One validated two-line element record."""

    name: str
    line1: str
    line2: str
    norad_id: str
    epoch_utc: datetime


@dataclass(frozen=True, slots=True)
class SyntheticShell:
    """One deterministic circular shell for explicit offline ephemerides."""

    name: str
    satellites: int
    planes: int
    altitude_km: float
    inclination_deg: float
    phase_offset_deg: float = 0.0
    raan_offset_deg: float = 0.0


@dataclass(frozen=True, slots=True)
class EphemerisData:
    """Row-major ``[step, satellite, xyz]`` ECEF samples in kilometres."""

    dt_s: float
    start_utc: datetime
    satellite_ids: tuple[str, ...]
    ecef_km: np.ndarray
    source: str = "sgp4"
    frame: str = "ECEF_GMST"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.dt_s) not in (int, float) or not math.isfinite(float(self.dt_s)):
            raise EphemerisError("dt_s must be a finite number")
        if self.dt_s <= 0.0:
            raise EphemerisError("dt_s must be finite and > 0")
        if not isinstance(self.start_utc, datetime):
            raise EphemerisError("start_utc must be a datetime")
        if not isinstance(self.satellite_ids, tuple) or not self.satellite_ids:
            raise EphemerisError("satellite_ids must be a non-empty tuple")
        if len(set(self.satellite_ids)) != len(self.satellite_ids):
            raise EphemerisError("satellite_ids must be unique")
        try:
            array = np.asarray(self.ecef_km, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EphemerisError(f"ecef_km cannot be converted to float64: {exc}") from exc
        if array.ndim != 3:
            raise EphemerisError(
                f"ecef_km must be rank-3 [steps,satellites,xyz], got ndim={array.ndim}"
            )
        if array.shape[0] < 2:
            raise EphemerisError("ecef_km must contain at least two time samples")
        if array.shape[1] != len(self.satellite_ids):
            raise EphemerisError(
                "ecef_km satellite dimension does not match satellite_ids"
            )
        if array.shape[2] != 3:
            raise EphemerisError("ecef_km coordinate dimension must be 3")
        if not np.isfinite(array).all():
            raise EphemerisError("ecef_km contains non-finite values")
        with np.errstate(over="ignore", invalid="ignore"):
            radii = np.linalg.norm(array, axis=2)
        if not np.isfinite(radii).all() or np.any(radii <= 0.0):
            raise EphemerisError("ecef_km contains non-finite or origin positions")
        object.__setattr__(self, "ecef_km", np.ascontiguousarray(array))

    @property
    def steps(self) -> int:
        return int(self.ecef_km.shape[0])

    @property
    def satellites(self) -> int:
        return int(self.ecef_km.shape[1])

    @property
    def duration_s(self) -> float:
        return (self.steps - 1) * self.dt_s

    def to_native(self, core: Any | None = None) -> Any:
        """Create a bound ``_leo_core.EphemerisTable`` without silent fallback."""

        try:
            module = importlib.import_module("_leo_core") if core is None else core
        except ImportError as exc:
            raise EphemerisError(
                "binding EphemerisTable requires the native _leo_core extension"
            ) from exc
        cls = getattr(module, "EphemerisTable", None)
        vec_cls = getattr(module, "Vec3", None)
        if cls is None or vec_cls is None:
            raise EphemerisError(
                "_leo_core must expose EphemerisTable and Vec3 to bind Tier-3 data"
            )
        from_array = getattr(cls, "from_array", None)
        if callable(from_array):
            try:
                table = from_array(float(self.dt_s), self.ecef_km)
            except Exception as exc:
                raise EphemerisError(
                    f"native EphemerisTable rejected ephemeris array: {exc}"
                ) from exc
            if not math.isclose(
                float(table.dt_s), self.dt_s, rel_tol=0.0, abs_tol=1.0e-15
            ):
                raise EphemerisError("native EphemerisTable dt_s does not match input")
            if int(table.steps) != self.steps or int(table.satellites) != self.satellites:
                raise EphemerisError(
                    "native EphemerisTable dimensions do not match input"
                )
            return table
        table = cls()
        table.dt_s = float(self.dt_s)
        table.steps = int(self.steps)
        table.satellites = int(self.satellites)
        table.ecef_km = [
            vec_cls(float(x), float(y), float(z))
            for x, y, z in self.ecef_km.reshape(-1, 3)
        ]
        if not math.isclose(float(table.dt_s), self.dt_s, rel_tol=0.0, abs_tol=1.0e-15):
            raise EphemerisError("native EphemerisTable dt_s does not match input")
        if int(table.steps) != self.steps or int(table.satellites) != self.satellites:
            raise EphemerisError("native EphemerisTable dimensions do not match input")
        bound_rows = table.ecef_km
        if len(bound_rows) != self.steps * self.satellites:
            raise EphemerisError("native EphemerisTable lost ECEF rows")
        for index, vector in enumerate(bound_rows):
            values = (float(vector.x), float(vector.y), float(vector.z))
            if not all(math.isfinite(value) for value in values):
                raise EphemerisError(
                    f"native EphemerisTable row {index} contains non-finite values"
                )
        return table


@dataclass(frozen=True, slots=True)
class TopologyData:
    """Plain reciprocal adjacency supplied alongside an external ephemeris."""

    satellites: int
    edges: tuple[tuple[int, int, float], ...]
    max_degree: int
    max_range_km: float
    metadata: dict[str, Any] = field(default_factory=dict)
    port_permutation_seed: int = 0
    base_slot_adjacency: tuple[
        tuple[int | None, int | None, int | None, int | None], ...
    ] | None = None
    orbit: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if type(self.satellites) is not int or self.satellites < 1:
            raise EphemerisError("topology satellites must be a positive integer")
        if type(self.port_permutation_seed) is not int or self.port_permutation_seed < 0:
            raise EphemerisError("topology port_permutation_seed must be a non-negative integer")
        if self.base_slot_adjacency is not None:
            if (
                isinstance(self.base_slot_adjacency, (str, bytes))
                or not isinstance(self.base_slot_adjacency, Sequence)
                or len(self.base_slot_adjacency) != self.satellites
            ):
                raise EphemerisError("base_slot_adjacency must match topology satellites")
            opposite = (1, 0, 3, 2)
            normalized_base: list[tuple[int | None, int | None, int | None, int | None]] = []
            for row_index, raw_row in enumerate(self.base_slot_adjacency):
                if (
                    isinstance(raw_row, (str, bytes))
                    or not isinstance(raw_row, Sequence)
                    or len(raw_row) != 4
                ):
                    raise EphemerisError(
                        f"base_slot_adjacency row {row_index} must contain four slots"
                    )
                row: list[int | None] = []
                for slot, peer in enumerate(raw_row):
                    if peer is None:
                        row.append(None)
                        continue
                    if type(peer) is not int or not 0 <= peer < self.satellites or peer == row_index:
                        raise EphemerisError(
                            f"base_slot_adjacency slot {row_index}:{slot} is invalid"
                        )
                    row.append(peer)
                normalized_base.append(tuple(row))
            for row_index, row in enumerate(normalized_base):
                for slot, peer in enumerate(row):
                    if peer is None:
                        continue
                    if normalized_base[peer][opposite[slot]] != row_index:
                        raise EphemerisError(
                            "base_slot_adjacency must be reciprocal in opposite slots"
                        )
            object.__setattr__(self, "base_slot_adjacency", tuple(normalized_base))
        if self.orbit is not None:
            if not isinstance(self.orbit, Mapping):
                raise EphemerisError("topology orbit must be a mapping")
            sat_count = self.orbit.get("satellites")
            planes = self.orbit.get("planes")
            kind = self.orbit.get("topology_kind")
            if type(sat_count) is not int or sat_count != self.satellites:
                raise EphemerisError("topology orbit satellites must match topology satellites")
            if type(planes) is not int or planes < 1 or sat_count % planes != 0:
                raise EphemerisError("topology orbit planes must positively divide satellites")
            if kind not in ("grid_4isl", "brick_3isl"):
                raise EphemerisError("topology orbit topology_kind must be grid_4isl or brick_3isl")
            object.__setattr__(
                self,
                "orbit",
                {
                    "satellites": sat_count,
                    "planes": planes,
                    "topology_kind": kind,
                },
            )
        if type(self.max_degree) is not int or not 1 <= self.max_degree <= 4:
            raise EphemerisError("topology max_degree must be an integer in [1,4]")
        if not math.isfinite(self.max_range_km) or self.max_range_km <= 0.0:
            raise EphemerisError("topology max_range_km must be finite and > 0")
        if isinstance(self.edges, (str, bytes)) or not isinstance(self.edges, Sequence):
            raise EphemerisError("topology edges must be a sequence")
        seen: set[tuple[int, int]] = set()
        degree = [0] * self.satellites
        canonical: list[tuple[int, int, float]] = []
        for index, raw in enumerate(self.edges):
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3:
                raise EphemerisError(f"topology edge {index} must be (u, v, distance_km)")
            source, target, distance_km = raw
            if type(source) is not int or type(target) is not int:
                raise EphemerisError(f"topology edge {index} endpoints must be integers")
            if source == target:
                raise EphemerisError("external topology contains a self edge")
            if not (0 <= source < self.satellites and 0 <= target < self.satellites):
                raise EphemerisError("external topology edge is out of range")
            if type(distance_km) not in (int, float) or not math.isfinite(float(distance_km)):
                raise EphemerisError(f"topology edge {index} distance must be finite")
            distance_value = float(distance_km)
            if distance_value <= 0.0 or distance_value > self.max_range_km:
                raise EphemerisError(
                    f"topology edge {index} distance must be in (0,max_range_km]"
                )
            edge = (min(source, target), max(source, target))
            if edge in seen:
                raise EphemerisError(f"duplicate external topology edge {edge}")
            seen.add(edge)
            degree[source] += 1
            degree[target] += 1
            canonical.append((edge[0], edge[1], distance_value))
        if max(degree, default=0) > self.max_degree:
            raise EphemerisError("external topology exceeds max_degree")
        object.__setattr__(self, "edges", tuple(sorted(canonical)))

    def as_mapping(self) -> dict[str, Any]:
        """Return a deterministic, JSON-compatible representation for hashing."""

        mapping: dict[str, Any] = {
            "satellites": self.satellites,
            "edges": [list(edge) for edge in self.edges],
            "max_degree": self.max_degree,
            "max_range_km": self.max_range_km,
            "metadata": self.metadata,
        }
        if self.port_permutation_seed:
            mapping["port_permutation_seed"] = self.port_permutation_seed
        if self.base_slot_adjacency is not None:
            mapping["base_slot_adjacency"] = [
                list(row) for row in self.base_slot_adjacency
            ]
        if self.orbit is not None:
            mapping["orbit"] = dict(self.orbit)
        return mapping

    def to_slot_adjacency(
        self,
    ) -> tuple[tuple[int | None, int | None, int | None, int | None], ...]:
        """Embed every reciprocal edge into deterministic N/S/E/W slots."""

        if self.base_slot_adjacency is not None:
            slots = self.base_slot_adjacency
        else:
            slots = _embed_topology_slots(self.satellites, self.edges)
        if self.port_permutation_seed:
            slots = _permute_reciprocal_slots(slots, self.port_permutation_seed)
        return slots

    def to_native(self, core: Any | None = None) -> Any:
        """Bind and verify ``_leo_core.Topology`` N/S/E/W adjacency."""

        try:
            module = importlib.import_module("_leo_core") if core is None else core
        except ImportError as exc:
            raise EphemerisError(
                "binding Topology requires the native _leo_core extension"
            ) from exc
        cls = getattr(module, "Topology", None)
        if cls is None:
            raise EphemerisError("_leo_core must expose Topology")
        slots = self.to_slot_adjacency()
        native_orbit = None
        if self.orbit is not None and hasattr(module, "OrbitConfig") and hasattr(module, "TopologyKind"):
            native_orbit = module.OrbitConfig()
            native_orbit.satellites = int(self.orbit["satellites"])
            native_orbit.planes = int(self.orbit["planes"])
            native_orbit.topology_kind = getattr(
                module.TopologyKind, str(self.orbit["topology_kind"])
            )
        try:
            if native_orbit is not None:
                native = cls([list(row) for row in slots], orbit=native_orbit)
            else:
                native = cls([list(row) for row in slots])
        except Exception as exc:
            raise EphemerisError(f"native Topology rejected reciprocal slots: {exc}") from exc
        if int(native.size) != self.satellites:
            raise EphemerisError("native Topology size does not match TopologyData")
        for satellite in range(self.satellites):
            observed = tuple(native.neighbors(satellite))
            if observed != slots[satellite]:
                raise EphemerisError(
                    f"native Topology row {satellite} differs from embedded slots"
                )
            for direction, peer in enumerate(observed):
                if peer is None:
                    continue
                reverse = tuple(native.neighbors(peer))[_OPPOSITE_SLOT[direction]]
                if reverse != satellite:
                    raise EphemerisError(
                        f"native Topology slot {satellite}:{direction} is not reciprocal"
                    )
        return native


_SLOT_NORTH = 0
_SLOT_SOUTH = 1
_SLOT_EAST = 2
_SLOT_WEST = 3
_OPPOSITE_SLOT = (_SLOT_SOUTH, _SLOT_NORTH, _SLOT_WEST, _SLOT_EAST)


def _reciprocal_direction_symmetries() -> tuple[tuple[int, int, int, int], ...]:
    import itertools

    return tuple(
        permutation
        for permutation in itertools.permutations(range(4))
        if all(
            permutation[_OPPOSITE_SLOT[direction]]
            == _OPPOSITE_SLOT[permutation[direction]]
            for direction in range(4)
        )
    )


_RECIPROCAL_DIRECTION_SYMMETRIES = _reciprocal_direction_symmetries()
_NONIDENTITY_DIRECTION_SYMMETRIES = tuple(
    permutation
    for permutation in _RECIPROCAL_DIRECTION_SYMMETRIES
    if permutation != (0, 1, 2, 3)
)


def _permute_reciprocal_slots(
    slots: Sequence[Sequence[int | None]],
    seed: int,
) -> tuple[tuple[int | None, int | None, int | None, int | None], ...]:
    """Relabel reciprocal N/S/E/W slots by a seeded opposition-preserving symmetry."""

    permutation = _NONIDENTITY_DIRECTION_SYMMETRIES[
        (seed - 1) % len(_NONIDENTITY_DIRECTION_SYMMETRIES)
    ]
    permuted: list[tuple[int | None, int | None, int | None, int | None]] = []
    for row in slots:
        new_row: list[int | None] = [None, None, None, None]
        for old_slot, peer in enumerate(row):
            new_row[permutation[old_slot]] = peer
        permuted.append(tuple(new_row))
    return tuple(permuted)


def _components(adjacency: Sequence[Sequence[tuple[int, int]]]) -> tuple[tuple[int, ...], ...]:
    seen: set[int] = set()
    components: list[tuple[int, ...]] = []
    for start in range(len(adjacency)):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour, _ in adjacency[node]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        components.append(tuple(sorted(component)))
    return tuple(components)


def _embed_topology_slots(
    satellites: int,
    edges: Sequence[tuple[int, int, float]],
) -> tuple[tuple[int | None, int | None, int | None, int | None], ...]:
    """Deterministically embed every undirected edge into reciprocal slots.

    The pipeline follows the Gate V3 contract: pair odd-degree vertices with
    temporary edges, orient one Euler circuit per component, remove the
    temporary arcs, properly two-edge-colour the bipartite out/in incidence
    graph, and map colours to N/S and E/W slot pairs.
    """

    base_adjacency: list[list[tuple[int, int]]] = [[] for _ in range(satellites)]
    for edge_index, (source, target, _) in enumerate(edges):
        base_adjacency[source].append((target, edge_index))
        base_adjacency[target].append((source, edge_index))
    for neighbours in base_adjacency:
        neighbours.sort()
    components = _components(base_adjacency)

    augmented: list[tuple[int, int, int, bool]] = [
        (source, target, edge_index, False)
        for edge_index, (source, target, _) in enumerate(edges)
    ]
    for component in components:
        if not any(base_adjacency[node] for node in component):
            continue
        odd = [node for node in component if len(base_adjacency[node]) % 2 == 1]
        if len(odd) % 2:
            raise EphemerisError("topology component has an odd number of odd vertices")
        for first, second in zip(odd[0::2], odd[1::2], strict=True):
            augmented.append((first, second, -1, True))

    augmented_adjacency: list[list[tuple[int, int]]] = [[] for _ in range(satellites)]
    for edge_index, (source, target, _original, dummy) in enumerate(augmented):
        augmented_adjacency[source].append((target, edge_index))
        augmented_adjacency[target].append((source, edge_index))
    for neighbours in augmented_adjacency:
        neighbours.sort(key=lambda item: (item[0], item[1]))

    original_arcs: list[tuple[int, int] | None] = [None] * len(edges)
    used = [False] * len(augmented)
    for component in components:
        starts = [node for node in component if augmented_adjacency[node]]
        if not starts:
            continue
        stack = [min(starts)]
        while stack:
            node = stack[-1]
            while augmented_adjacency[node] and used[augmented_adjacency[node][0][1]]:
                augmented_adjacency[node].pop(0)
            if not augmented_adjacency[node]:
                stack.pop()
                continue
            neighbour, edge_index = augmented_adjacency[node].pop(0)
            if used[edge_index]:
                continue
            used[edge_index] = True
            source, target, original, dummy = augmented[edge_index]
            if not dummy:
                if (node, neighbour) not in ((source, target), (target, source)):
                    raise EphemerisError("Euler orientation lost an original endpoint")
                original_arcs[original] = (node, neighbour)
            stack.append(neighbour)
    if any(arc is None for arc in original_arcs) or not all(used):
        raise EphemerisError("Euler augmentation did not cover every topology edge")
    arcs = tuple(arc for arc in original_arcs if arc is not None)

    out_degree = [0] * satellites
    in_degree = [0] * satellites
    for source, target in arcs:
        out_degree[source] += 1
        in_degree[target] += 1
    if max(out_degree, default=0) > 2 or max(in_degree, default=0) > 2:
        raise EphemerisError("Euler orientation exceeded out/in degree 2")

    incidence: list[list[tuple[int, int]]] = [[] for _ in range(2 * satellites)]
    for arc_index, (source, target) in enumerate(arcs):
        incidence[source].append((satellites + target, arc_index))
        incidence[satellites + target].append((source, arc_index))
    for node_incidence in incidence:
        node_incidence.sort()
        if len(node_incidence) > 2:
            raise EphemerisError("bipartite out/in incidence degree exceeds 2")

    colors = [-1] * len(arcs)
    uncolored = set(range(len(arcs)))
    while uncolored:
        start = min(uncolored)
        colors[start] = 0
        queue = deque([start])
        while queue:
            edge_index = queue.popleft()
            uncolored.discard(edge_index)
            source, target = arcs[edge_index]
            for node in (source, satellites + target):
                for _, other_edge in incidence[node]:
                    if other_edge == edge_index:
                        continue
                    expected = 1 - colors[edge_index]
                    if colors[other_edge] < 0:
                        colors[other_edge] = expected
                        queue.append(other_edge)
                    elif colors[other_edge] != expected:
                        raise EphemerisError("out/in incidence graph is not two-edge-colourable")
    for node_incidence in incidence:
        if len(node_incidence) == 2:
            first, second = node_incidence[0][1], node_incidence[1][1]
            if colors[first] == colors[second]:
                raise EphemerisError("adjacent arcs share a reciprocal slot axis")

    slots: list[list[int | None]] = [[None, None, None, None] for _ in range(satellites)]
    for (source, target), color in zip(arcs, colors, strict=True):
        if color == 0:
            source_slot, target_slot = _SLOT_NORTH, _SLOT_SOUTH
        elif color == 1:
            source_slot, target_slot = _SLOT_EAST, _SLOT_WEST
        else:
            raise EphemerisError("topology edge colour is outside {0,1}")
        if slots[source][source_slot] is not None or slots[target][target_slot] is not None:
            raise EphemerisError("topology slot collision")
        slots[source][source_slot] = target
        slots[target][target_slot] = source

    expected_edges = {(source, target) for source, target, _ in edges}
    observed_edges: set[tuple[int, int]] = set()
    for satellite, row in enumerate(slots):
        for direction, peer in enumerate(row):
            if peer is None:
                continue
            if peer == satellite:
                raise EphemerisError("embedded topology contains a self link")
            reverse = slots[peer][_OPPOSITE_SLOT[direction]]
            if reverse != satellite:
                raise EphemerisError("embedded topology slot is not reciprocal")
            observed_edges.add((min(satellite, peer), max(satellite, peer)))
    if observed_edges != expected_edges:
        raise EphemerisError("embedded topology did not preserve the exact edge set")
    return tuple(tuple(row) for row in slots)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def tle_checksum(line: str) -> int:
    """Return the TLE checksum for columns 1..68."""

    if len(line) < 69:
        raise EphemerisError("TLE line is shorter than 69 columns")
    return sum(
        int(char) if char.isdigit() else 1 if char == "-" else 0
        for char in line[:68]
    ) % 10


def _parse_tle_epoch(line1: str) -> datetime:
    if len(line1) < 32:
        raise EphemerisError("TLE line 1 is missing the epoch field")
    raw = line1[18:32].strip()
    if len(raw) != 14 or raw[5] != "." or not raw[:5].isdigit() or not raw[6:].isdigit():
        raise EphemerisError(f"invalid TLE epoch field {raw!r}")
    year2 = int(raw[:2])
    year = 2000 + year2 if year2 < 57 else 1900 + year2
    day = float(raw[2:])
    if not 1.0 <= day < (367.0 if isleap(year) else 366.0):
        raise EphemerisError(f"TLE day-of-year is out of range for {year}: {day}")
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1.0)


def parse_tle_text(text: str, *, validate_checksums: bool = True) -> tuple[TleRecord, ...]:
    """Parse 2LE or 3LE text strictly and reject mixed NORAD ids or bad lines."""

    if not isinstance(text, str):
        raise EphemerisError("TLE source must be text")
    lines = [line.rstrip("\r\n\ufeff") for line in text.splitlines()]
    records: list[TleRecord] = []
    pending_name: str | None = None
    index = 0
    while index < len(lines):
        raw = lines[index].strip()
        if not raw:
            index += 1
            continue
        if raw.startswith("1 "):
            if index + 1 >= len(lines):
                raise EphemerisError("TLE line 1 has no matching line 2")
            line1 = lines[index]
            line2 = lines[index + 1].strip()
            if not line2.startswith("2 "):
                raise EphemerisError("TLE line 1 must be followed by line 2")
            if len(line1) < 69 or len(line2) < 69:
                raise EphemerisError("TLE lines must contain at least 69 columns")
            if validate_checksums:
                for line_number, line in ((1, line1), (2, line2)):
                    if not line[68].isdigit() or int(line[68]) != tle_checksum(line):
                        raise EphemerisError(f"TLE line {line_number} checksum mismatch")
            norad1 = line1[2:7].strip()
            norad2 = line2[2:7].strip()
            if not norad1 or norad1 != norad2:
                raise EphemerisError("TLE line 1 and line 2 NORAD ids differ")
            name = pending_name or f"NORAD-{norad1}"
            pending_name = None
            records.append(
                TleRecord(
                    name=name,
                    line1=line1,
                    line2=line2,
                    norad_id=norad1,
                    epoch_utc=_parse_tle_epoch(line1),
                )
            )
            index += 2
            continue
        if raw.startswith("2 "):
            raise EphemerisError("TLE line 2 appears without line 1")
        pending_name = raw
        index += 1
    if not records:
        raise EphemerisError("no TLE records found")
    if len({record.norad_id for record in records}) != len(records):
        raise EphemerisError("duplicate NORAD id in TLE input")
    return tuple(records)


def load_tle_file(path: str | Path, *, validate_checksums: bool = True) -> tuple[TleRecord, ...]:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise EphemerisError(f"cannot read TLE file {source}: {exc}") from exc
    return parse_tle_text(text, validate_checksums=validate_checksums)


def _require_sgp4() -> tuple[Any, Any]:
    try:
        module = importlib.import_module("sgp4.api")
        functions = importlib.import_module("sgp4.functions")
    except ImportError as exc:
        raise EphemerisError(
            "Tier-3 SGP4 propagation requires the 'sgp4' package; no fallback is used"
        ) from exc
    return module, functions


def _julian_parts(moment: datetime) -> tuple[float, float]:
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    days = (moment - epoch).total_seconds() / 86400.0 + 2440587.5
    whole = math.floor(days)
    return float(whole), float(days - whole)


def _gmst_radians(jd: float, fr: float) -> np.ndarray:
    days = jd + fr
    centuries = (days - 2451545.0) / 36525.0
    seconds = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * centuries
        + 0.093104 * centuries**2
        - 6.2e-6 * centuries**3
    )
    return np.deg2rad((seconds % 86400.0) / 240.0)


_EARTH_RADIUS_KM = 6378.137
_EARTH_MU_KM3_S2 = 398600.4418


def _time_grid(
    start: datetime,
    *,
    duration_s: float,
    dt_s: float,
    max_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(duration_s) or duration_s < 0.0:
        raise EphemerisError("duration_s must be finite and >= 0")
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise EphemerisError("dt_s must be finite and > 0")
    steps = int(math.ceil(duration_s / dt_s - 1e-12)) + 1
    if steps < 2:
        raise EphemerisError("duration_s must produce at least two samples")
    if type(max_steps) is not int or max_steps < 2:
        raise EphemerisError("max_steps must be an integer >= 2")
    if steps > max_steps:
        raise EphemerisError(f"ephemeris would require {steps} steps > max_steps={max_steps}")
    offsets = np.arange(steps, dtype=np.float64) * float(dt_s)
    moments = [start + timedelta(seconds=float(offset)) for offset in offsets]
    parts = np.asarray([_julian_parts(moment) for moment in moments], dtype=np.float64)
    return offsets, _gmst_radians(parts[:, 0], parts[:, 1])


def _inertial_to_ecef(position_km: np.ndarray, gmst: np.ndarray) -> np.ndarray:
    output = np.empty_like(position_km)
    c = np.cos(gmst)
    s = np.sin(gmst)
    output[:, 0] = c * position_km[:, 0] + s * position_km[:, 1]
    output[:, 1] = -s * position_km[:, 0] + c * position_km[:, 1]
    output[:, 2] = position_km[:, 2]
    return output


def propagate_tle(
    records: Sequence[TleRecord],
    *,
    start_utc: datetime | None = None,
    duration_s: float = 60.0,
    dt_s: float = 1.0,
    max_steps: int = 100_000,
) -> EphemerisData:
    """Propagate TLE records to a bounded deterministic ECEF table."""

    if not records:
        raise EphemerisError("at least one TLE record is required")
    start = _utc(start_utc or records[0].epoch_utc)
    offsets, gmst = _time_grid(
        start, duration_s=duration_s, dt_s=dt_s, max_steps=max_steps
    )
    steps = len(offsets)
    parts = np.asarray(
        [_julian_parts(start + timedelta(seconds=float(offset))) for offset in offsets],
        dtype=np.float64,
    )
    jd = np.ascontiguousarray(parts[:, 0])
    fr = np.ascontiguousarray(parts[:, 1])
    sgp4_api, _ = _require_sgp4()
    ecef = np.empty((steps, len(records), 3), dtype=np.float64)
    for satellite_index, record in enumerate(records):
        try:
            satellite = sgp4_api.Satrec.twoline2rv(
                record.line1, record.line2, sgp4_api.WGS72
            )
        except Exception as exc:  # sgp4 exposes several parser exception types
            raise EphemerisError(
                f"sgp4 rejected {record.name} ({record.norad_id}): {exc}"
            ) from exc
        errors, positions, _velocities = satellite.sgp4_array(jd, fr)
        failures = np.flatnonzero(np.asarray(errors) != 0)
        if failures.size:
            first = int(failures[0])
            raise EphemerisError(
                f"SGP4 failed for {record.name} at step {first}: error={int(errors[first])}"
            )
        ecef[:, satellite_index, :] = _inertial_to_ecef(
            np.asarray(positions, dtype=np.float64), gmst
        )
    return EphemerisData(
        dt_s=float(dt_s),
        start_utc=start,
        satellite_ids=tuple(record.norad_id for record in records),
        ecef_km=ecef,
        metadata={
            "source_records": [
                {
                    "name": record.name,
                    "norad_id": record.norad_id,
                    "tle_epoch_utc": record.epoch_utc.isoformat(),
                }
                for record in records
            ],
            "sampling": "ceil(duration_s/dt_s)+1 samples; domain may exceed duration_s by <dt_s",
            "coordinate_note": (
                "TEME rotated by GMST into ECEF approximation; UT1=UTC and no polar motion"
            ),
            "sgp4_gravity_model": "WGS72",
        },
    )


def _validate_synthetic_shells(shells: Sequence[SyntheticShell]) -> tuple[SyntheticShell, ...]:
    if isinstance(shells, (str, bytes)) or not isinstance(shells, Sequence) or not shells:
        raise EphemerisError("synthetic shells must be a non-empty sequence")
    normalized: list[SyntheticShell] = []
    names: set[str] = set()
    for index, shell in enumerate(shells):
        if not isinstance(shell, SyntheticShell):
            raise EphemerisError(f"shells[{index}] must be a SyntheticShell")
        if not shell.name or shell.name in names:
            raise EphemerisError("synthetic shell names must be non-empty and unique")
        names.add(shell.name)
        if type(shell.satellites) is not int or shell.satellites < 1:
            raise EphemerisError(f"shell {shell.name!r} satellites must be positive")
        if type(shell.planes) is not int or not 1 <= shell.planes <= shell.satellites:
            raise EphemerisError(f"shell {shell.name!r} planes must be in [1,satellites]")
        if shell.satellites % shell.planes:
            raise EphemerisError(
                f"shell {shell.name!r} satellites must be divisible by planes"
            )
        for field_name, value in (
            ("altitude_km", shell.altitude_km),
            ("inclination_deg", shell.inclination_deg),
            ("phase_offset_deg", shell.phase_offset_deg),
            ("raan_offset_deg", shell.raan_offset_deg),
        ):
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise EphemerisError(f"shell {shell.name!r} {field_name} must be finite")
        if shell.altitude_km <= 0.0:
            raise EphemerisError(f"shell {shell.name!r} altitude must be > 0")
        if not 0.0 <= shell.inclination_deg <= 180.0:
            raise EphemerisError(f"shell {shell.name!r} inclination must be in [0,180]")
        normalized.append(shell)
    return tuple(normalized)


def synthetic_multi_shell_ephemeris(
    shells: Sequence[SyntheticShell],
    *,
    start_utc: datetime,
    duration_s: float = 60.0,
    dt_s: float = 1.0,
    max_steps: int = 100_000,
) -> EphemerisData:
    """Generate an explicit TLE-free multi-shell circular-orbit ephemeris.

    This backend uses a spherical Earth, circular two-body motion, and GMST
    rotation into ECEF.  It does not use or imitate SGP4 perturbations; callers
    must select it explicitly and inspect ``source`` and ``frame``.
    """

    normalized = _validate_synthetic_shells(shells)
    start = _utc(start_utc)
    offsets, gmst = _time_grid(
        start, duration_s=duration_s, dt_s=dt_s, max_steps=max_steps
    )
    satellite_ids: list[str] = []
    for shell in normalized:
        satellite_ids.extend(
            f"SYN:{shell.name}:{index:05d}" for index in range(shell.satellites)
        )
    ecef = np.empty((len(offsets), len(satellite_ids), 3), dtype=np.float64)
    satellite_index = 0
    for shell in normalized:
        radius_km = _EARTH_RADIUS_KM + float(shell.altitude_km)
        mean_motion = math.sqrt(_EARTH_MU_KM3_S2 / radius_km**3)
        inclination = math.radians(float(shell.inclination_deg))
        per_plane = shell.satellites // shell.planes
        for within_shell in range(shell.satellites):
            plane = within_shell % shell.planes
            slot = within_shell // shell.planes
            raan = math.radians(
                float(shell.raan_offset_deg) + 360.0 * plane / shell.planes
            )
            argument0 = math.radians(
                float(shell.phase_offset_deg) + 360.0 * slot / per_plane
            )
            argument = argument0 + mean_motion * offsets
            x_eci = radius_km * (
                np.cos(raan) * np.cos(argument)
                - np.sin(raan) * np.sin(argument) * np.cos(inclination)
            )
            y_eci = radius_km * (
                np.sin(raan) * np.cos(argument)
                + np.cos(raan) * np.sin(argument) * np.cos(inclination)
            )
            z_eci = radius_km * np.sin(argument) * np.sin(inclination)
            eci = np.column_stack((x_eci, y_eci, z_eci))
            ecef[:, satellite_index, :] = _inertial_to_ecef(eci, gmst)
            satellite_index += 1
    return EphemerisData(
        dt_s=float(dt_s),
        start_utc=start,
        satellite_ids=tuple(satellite_ids),
        ecef_km=ecef,
        source="synthetic_multi_shell",
        frame="ECEF_GMST_APPROX",
        metadata={
            "source_kind": "synthetic_multi_shell",
            "sgp4_used": False,
            "dynamics": "spherical two-body circular shells; no SGP4 perturbations",
            "shells": [
                {
                    "name": shell.name,
                    "satellites": shell.satellites,
                    "planes": shell.planes,
                    "altitude_km": float(shell.altitude_km),
                    "inclination_deg": float(shell.inclination_deg),
                    "phase_offset_deg": float(shell.phase_offset_deg),
                    "raan_offset_deg": float(shell.raan_offset_deg),
                }
                for shell in normalized
            ],
            "sampling": "ceil(duration_s/dt_s)+1 samples",
        },
    )


def _tle_mean_elements(record: TleRecord) -> dict[str, float]:
    line2 = record.line2
    if len(line2) < 63:
        raise EphemerisError(f"TLE line 2 is too short for {record.name}")
    try:
        eccentricity = float("0." + line2[26:33].strip())
        elements = {
            "inclination_deg": float(line2[8:16]),
            "raan_deg": float(line2[17:25]),
            "eccentricity": eccentricity,
            "argument_perigee_deg": float(line2[34:42]),
            "mean_anomaly_deg": float(line2[43:51]),
            "mean_motion_rev_day": float(line2[52:63]),
        }
    except ValueError as exc:
        raise EphemerisError(f"TLE mean elements are invalid for {record.name}") from exc
    if not 0.0 <= elements["eccentricity"] < 1.0:
        raise EphemerisError(f"TLE eccentricity is invalid for {record.name}")
    if elements["mean_motion_rev_day"] <= 0.0:
        raise EphemerisError(f"TLE mean motion must be positive for {record.name}")
    return elements


def _kepler_anomaly(mean_anomaly: float, eccentricity: float) -> float:
    mean_anomaly = math.remainder(mean_anomaly, 2.0 * math.pi)
    anomaly = mean_anomaly
    for _ in range(24):
        residual = anomaly - eccentricity * math.sin(anomaly) - mean_anomaly
        derivative = 1.0 - eccentricity * math.cos(anomaly)
        if abs(derivative) < 1.0e-14:
            break
        step = residual / derivative
        anomaly -= step
        if abs(step) < 1.0e-14:
            break
    return anomaly


def propagate_tle_synthetic(
    records: Sequence[TleRecord],
    *,
    start_utc: datetime | None = None,
    duration_s: float = 60.0,
    dt_s: float = 1.0,
    max_steps: int = 100_000,
) -> EphemerisData:
    """Explicit two-body Kepler approximation of parsed TLE mean elements."""

    if not records:
        raise EphemerisError("at least one TLE record is required")
    start = _utc(start_utc or records[0].epoch_utc)
    offsets, gmst = _time_grid(
        start, duration_s=duration_s, dt_s=dt_s, max_steps=max_steps
    )
    ecef = np.empty((len(offsets), len(records), 3), dtype=np.float64)
    definitions: list[dict[str, float | str]] = []
    for satellite_index, record in enumerate(records):
        elements = _tle_mean_elements(record)
        mean_motion = elements["mean_motion_rev_day"] * 2.0 * math.pi / 86400.0
        semi_major = (_EARTH_MU_KM3_S2 / mean_motion**2) ** (1.0 / 3.0)
        eccentricity = elements["eccentricity"]
        inclination = math.radians(elements["inclination_deg"])
        raan = math.radians(elements["raan_deg"])
        argument_perigee = math.radians(elements["argument_perigee_deg"])
        mean_anomaly0 = math.radians(elements["mean_anomaly_deg"])
        mean_anomaly = mean_anomaly0 + mean_motion * offsets
        eccentric_anomaly = np.asarray(
            [_kepler_anomaly(float(value), eccentricity) for value in mean_anomaly],
            dtype=np.float64,
        )
        true_anomaly = np.arctan2(
            math.sqrt(1.0 - eccentricity**2) * np.sin(eccentric_anomaly),
            np.cos(eccentric_anomaly) - eccentricity,
        )
        radius = semi_major * (1.0 - eccentricity * np.cos(eccentric_anomaly))
        x_orbit = radius * np.cos(true_anomaly)
        y_orbit = radius * np.sin(true_anomaly)
        cos_raan, sin_raan = math.cos(raan), math.sin(raan)
        cos_arg, sin_arg = math.cos(argument_perigee), math.sin(argument_perigee)
        cos_inc, sin_inc = math.cos(inclination), math.sin(inclination)
        x_eci = (
            (cos_raan * cos_arg - sin_raan * sin_arg * cos_inc) * x_orbit
            + (-cos_raan * sin_arg - sin_raan * cos_arg * cos_inc) * y_orbit
        )
        y_eci = (
            (sin_raan * cos_arg + cos_raan * sin_arg * cos_inc) * x_orbit
            + (-sin_raan * sin_arg + cos_raan * cos_arg * cos_inc) * y_orbit
        )
        z_eci = sin_arg * sin_inc * x_orbit + cos_arg * sin_inc * y_orbit
        eci = np.column_stack((x_eci, y_eci, z_eci))
        ecef[:, satellite_index, :] = _inertial_to_ecef(eci, gmst)
        definitions.append(
            {
                "name": record.name,
                "norad_id": record.norad_id,
                "semi_major_axis_km": semi_major,
                **elements,
            }
        )
    return EphemerisData(
        dt_s=float(dt_s),
        start_utc=start,
        satellite_ids=tuple(record.norad_id for record in records),
        ecef_km=ecef,
        source="tle_synthetic_kepler_approx",
        frame="ECEF_GMST_APPROX",
        metadata={
            "source_kind": "tle_synthetic_kepler_approx",
            "sgp4_used": False,
            "dynamics": "two-body Kepler mean elements; no SGP4/J2/drag",
            "records": definitions,
            "sampling": "ceil(duration_s/dt_s)+1 samples",
        },
    )


def load_tle_ephemeris(
    path: str | Path,
    *,
    start_utc: datetime | None = None,
    duration_s: float = 60.0,
    dt_s: float = 1.0,
    validate_checksums: bool = True,
    backend: str = "sgp4",
) -> EphemerisData:
    records = load_tle_file(path, validate_checksums=validate_checksums)
    if backend == "sgp4":
        return propagate_tle(
            records,
            start_utc=start_utc,
            duration_s=duration_s,
            dt_s=dt_s,
        )
    if backend == "synthetic_kepler":
        return propagate_tle_synthetic(
            records,
            start_utc=start_utc,
            duration_s=duration_s,
            dt_s=dt_s,
        )
    raise EphemerisError("backend must be 'sgp4' or 'synthetic_kepler'")


def _nearest_candidate_ids(
    distances_km: np.ndarray,
    *,
    limit: int,
    max_range_km: float,
) -> tuple[int, ...]:
    """Return nearest IDs with exact distance-then-satellite-id tie ordering."""

    distances = np.asarray(distances_km, dtype=np.float64)
    if distances.ndim != 1:
        raise EphemerisError("nearest-candidate distances must be rank 1")
    order = np.lexsort((np.arange(len(distances), dtype=np.int64), distances))
    selected: list[int] = []
    for raw_index in order:
        index = int(raw_index)
        distance = float(distances[index])
        if not math.isfinite(distance) or distance >= max_range_km:
            break
        selected.append(index)
        if len(selected) == limit:
            break
    return tuple(selected)


def build_topology_from_ephemeris(
    ephemeris: EphemerisData,
    *,
    max_range_km: float = 6000.0,
    max_degree: int = 4,
) -> TopologyData:
    """Build a deterministic reciprocal k-nearest topology from one ECEF sample.

    The C++ kernel requires a static reciprocal topology for its current
    ``Topology`` contract.  This helper records the single sample used; callers
    needing time-varying external topology must provide a richer cross-group
    interface rather than silently rebuilding links per packet.
    """

    if not math.isfinite(max_range_km) or max_range_km <= 0.0:
        raise EphemerisError("max_range_km must be finite and > 0")
    if type(max_degree) is not int or not 1 <= max_degree <= 4:
        raise EphemerisError("max_degree must be an integer in [1, 4]")
    positions = ephemeris.ecef_km[0]
    satellites = ephemeris.satellites
    if satellites < 2:
        raise EphemerisError("external topology requires at least two satellites")
    # Restrict each row to a small nearest-neighbour candidate set before
    # reciprocal greedy selection, avoiding an O(N^2) edge list for Tier-3.
    candidate_limit = min(satellites - 1, max(8, max_degree * 4))
    candidates: set[tuple[int, int]] = set()
    for source in range(satellites):
        distances = np.linalg.norm(positions - positions[source], axis=1)
        distances[source] = np.inf
        nearest = _nearest_candidate_ids(
            distances, limit=candidate_limit, max_range_km=max_range_km
        )
        for target_index in nearest:
            candidates.add((min(source, target_index), max(source, target_index)))
    degree = [0] * satellites
    selected: list[tuple[int, int, float]] = []
    ordered = sorted(
        (
            source,
            target,
            float(np.linalg.norm(positions[source] - positions[target])),
        )
        for source, target in candidates
    )
    ordered.sort(key=lambda edge: (edge[2], edge[0], edge[1]))
    selected_set: set[tuple[int, int]] = set()

    parent = list(range(satellites))
    size = [1] * satellites
    component_total = satellites

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(first: int, second: int) -> bool:
        nonlocal component_total
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            return False
        if size[first_root] < size[second_root]:
            first_root, second_root = second_root, first_root
        parent[second_root] = first_root
        size[first_root] += size[second_root]
        component_total -= 1
        return True

    def add_edge(source: int, target: int, distance_km: float) -> None:
        a, b = (source, target) if source < target else (target, source)
        selected.append((a, b, distance_km))
        selected_set.add((a, b))
        degree[a] += 1
        degree[b] += 1
        union(a, b)

    # Phase 1: Connectivity-first Kruskal spanning forest so dense clusters
    # cannot saturate all ports on internal chords before linking to nearby
    # components within strict < max_range_km (matching C++ Geometry::isl_margin).
    for source, target, distance_km in ordered:
        if component_total == 1:
            break
        if not (distance_km < max_range_km):
            continue
        if degree[source] >= max_degree or degree[target] >= max_degree:
            continue
        if find(source) == find(target):
            continue
        add_edge(source, target, distance_km)

    # Phase 2: Bridge any remaining separable components whose shortest cross-
    # component link fell outside the per-node k-nearest candidate cap.
    if component_total > 1:
        open_nodes = [sat for sat in range(satellites) if degree[sat] < max_degree]
        bridge_candidates: list[tuple[float, int, int]] = []
        for idx, source in enumerate(open_nodes):
            source_root = find(source)
            src_pos = positions[source]
            for target in open_nodes[idx + 1 :]:
                if find(target) == source_root:
                    continue
                if (source, target) in selected_set:
                    continue
                distance_km = float(np.linalg.norm(positions[target] - src_pos))
                if math.isfinite(distance_km) and distance_km < max_range_km:
                    bridge_candidates.append((distance_km, source, target))
        bridge_candidates.sort()
        for distance_km, source, target in bridge_candidates:
            if component_total == 1:
                break
            if degree[source] >= max_degree or degree[target] >= max_degree:
                continue
            if find(source) == find(target):
                continue
            add_edge(source, target, distance_km)

    # Phase 2b: If components remain separated only because the shortest bridge
    # endpoint already hit max_degree on internal edges, perform deterministic
    # constrained 1-edge swaps (either dropping a non-bridge internal edge on
    # the saturated endpoint, or reattaching a split leaf to another open node
    # in that component within < max_range_km).
    while component_total > 1:
        def _current_components() -> tuple[list[int], dict[int, set[int]]]:
            adj_map: list[set[int]] = [set() for _ in range(satellites)]
            for s, t, _ in selected:
                adj_map[s].add(t)
                adj_map[t].add(s)
            comp_id = [-1] * satellites
            comp_nodes: dict[int, set[int]] = {}
            cid = 0
            for start in range(satellites):
                if comp_id[start] != -1:
                    continue
                stack = [start]
                comp_id[start] = cid
                nodes: set[int] = {start}
                while stack:
                    cur = stack.pop()
                    for nxt in adj_map[cur]:
                        if comp_id[nxt] == -1:
                            comp_id[nxt] = cid
                            nodes.add(nxt)
                            stack.append(nxt)
                comp_nodes[cid] = nodes
                cid += 1
            return comp_id, comp_nodes

        def _still_connected_without(
            removed: tuple[int, int], start_node: int, target_node: int
        ) -> bool:
            adj_map: list[list[int]] = [[] for _ in range(satellites)]
            for s, t, _ in selected:
                if (s, t) == removed:
                    continue
                adj_map[s].append(t)
                adj_map[t].append(s)
            seen = {start_node}
            stack = [start_node]
            while stack:
                cur = stack.pop()
                if cur == target_node:
                    return True
                for nxt in adj_map[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return False

        comp_id, comp_nodes = _current_components()
        cross_pairs: list[tuple[float, int, int]] = []
        open_set = {sat for sat in range(satellites) if degree[sat] < max_degree}
        if not open_set:
            break
        for u in sorted(open_set):
            u_comp = comp_id[u]
            u_pos = positions[u]
            dists = np.linalg.norm(positions - u_pos, axis=1)
            for v in range(satellites):
                if comp_id[v] == u_comp:
                    continue
                dist_uv = float(dists[v])
                if math.isfinite(dist_uv) and dist_uv < max_range_km:
                    cross_pairs.append((dist_uv, u, v))
        cross_pairs.sort()
        swapped = False
        for dist_uv, u, v in cross_pairs:
            if degree[u] >= max_degree:
                continue
            if degree[v] < max_degree:
                add_edge(u, v, dist_uv)
                swapped = True
                break
            # v is at max_degree; inspect v's incident edges (longest first for tie-break).
            incident = [
                (idx, s, t, d)
                for idx, (s, t, d) in enumerate(selected)
                if s == v or t == v
            ]
            incident.sort(key=lambda item: (-item[3], item[1], item[2]))
            # Try Case A: drop a non-bridge internal edge (v, w).
            for idx, s, t, _ in incident:
                w = t if s == v else s
                if _still_connected_without((s, t), v, w):
                    selected.pop(idx)
                    selected_set.remove((s, t))
                    degree[s] -= 1
                    degree[t] -= 1
                    add_edge(u, v, dist_uv)
                    swapped = True
                    break
            if swapped:
                break
            # Try Case B: remove bridge edge (v, w) and reattach w to another
            # open node z in v's remaining component (z != v, dist(w, z) < max_range_km).
            best_reattach: tuple[float, int, int, int, int, int] | None = None
            v_comp_nodes = comp_nodes[comp_id[v]]
            for idx, s, t, _ in incident:
                w = t if s == v else s
                # Find nodes still reachable from v after removing (s, t).
                adj_wo: list[list[int]] = [[] for _ in range(satellites)]
                for es, et, _ in selected:
                    if (es, et) == (s, t):
                        continue
                    adj_wo[es].append(et)
                    adj_wo[et].append(es)
                v_side = {v}
                stack = [v]
                while stack:
                    cur = stack.pop()
                    for nxt in adj_wo[cur]:
                        if nxt not in v_side:
                            v_side.add(nxt)
                            stack.append(nxt)
                w_side = v_comp_nodes - v_side
                for w_node in sorted(w_side):
                    if w_node != w and degree[w_node] >= max_degree:
                        continue
                    w_pos = positions[w_node]
                    for z in sorted(v_side):
                        if z == v or degree[z] >= max_degree:
                            continue
                        pair_wz = (w_node, z) if w_node < z else (z, w_node)
                        if pair_wz in selected_set:
                            continue
                        dist_wz = float(np.linalg.norm(positions[z] - w_pos))
                        if math.isfinite(dist_wz) and dist_wz < max_range_km:
                            cand = (dist_wz, idx, s, t, w_node, z)
                            if best_reattach is None or cand < best_reattach:
                                best_reattach = cand
            if best_reattach is not None:
                dist_wz, idx, s, t, w_node, z = best_reattach
                selected.pop(idx)
                selected_set.remove((s, t))
                degree[s] -= 1
                degree[t] -= 1
                add_edge(u, v, dist_uv)
                add_edge(w_node, z, dist_wz)
                swapped = True
                break
        if not swapped:
            break
        # Recompute exact component_total after edge removal + re-add.
        _, comp_nodes_after = _current_components()
        component_total = len(comp_nodes_after)

    # Phase 3: Fill remaining free ports by global shortest distance.
    for source, target, distance_km in ordered:
        if (source, target) in selected_set:
            continue
        if not (distance_km < max_range_km):
            continue
        if degree[source] >= max_degree or degree[target] >= max_degree:
            continue
        add_edge(source, target, distance_km)

    if not selected:
        raise EphemerisError("no reciprocal external topology edges satisfy max_range_km")

    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(satellites)]
    for edge_index, (source, target, _) in enumerate(selected):
        adjacency[source].append((target, edge_index))
        adjacency[target].append((source, edge_index))
    components = _components(adjacency)
    isolated_satellites = [
        satellite for satellite, neighbours in enumerate(adjacency) if not neighbours
    ]
    return TopologyData(
        satellites=satellites,
        edges=tuple(selected),
        max_degree=max_degree,
        max_range_km=float(max_range_km),
        metadata={
            "source": "k-nearest reciprocal topology from ephemeris sample 0",
            "sample_time_s": 0.0,
            "frame": ephemeris.frame,
            "component_count": len(components),
            "largest_component_size": max((len(component) for component in components), default=0),
            "isolated_satellites": isolated_satellites,
            "static_topology_note": (
                "TopologyData.to_native deterministically embeds every selected edge "
                "into reciprocal N/S/E/W slots."
            ),
        },
    )


__all__ = [
    "EphemerisData",
    "EphemerisError",
    "SyntheticShell",
    "TleRecord",
    "TopologyData",
    "build_topology_from_ephemeris",
    "load_tle_ephemeris",
    "load_tle_file",
    "parse_tle_text",
    "propagate_tle",
    "propagate_tle_synthetic",
    "synthetic_multi_shell_ephemeris",
    "tle_checksum",
]
