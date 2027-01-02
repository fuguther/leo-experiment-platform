"""Deterministic S1-S8 scenario compiler for the LEO v2 experiment platform.

The module builds plain, strictly validated simulation inputs and never mutates
the native kernel.  V2-E owns the strict ``leo_fast.config`` boundary; this
candidate requires its public ``bdp_buffer_bits`` and ``validate_config``
functions and fails loudly when that interface is absent.
"""
from __future__ import annotations

import bisect
import copy
import csv
import hashlib
import importlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from inspect import signature
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from .evaluation_inputs import stage
from .ephemeris import (
    EphemerisData,
    EphemerisError,
    TopologyData,
    build_topology_from_ephemeris,
    load_tle_ephemeris,
)


class ScenarioError(ValueError):
    """Raised for an invalid scenario name, parameter, or generated bundle."""


REQUIRED_CONFIG_API = (
    "bdp_buffer_bits",
    "validate_config",
    "load_config",
    "convert_cells",
    "convert_arrivals",
    "convert_outages",
)


@dataclass(frozen=True, slots=True)
class City:
    id: str
    name: str
    lat_deg: float
    lon_deg: float
    population_millions: float
    region: str
    utc_offset_h: float

    def cell_mapping(self) -> dict[str, float]:
        return {"lat_deg": self.lat_deg, "lon_deg": self.lon_deg}


# Coordinates are WGS84 city-centre points. Population values are approximate
# scenario weights, not authoritative demographic claims; source/definition is
# recorded in every S1 bundle metadata.
TOP_50_CITIES: tuple[City, ...] = (
    City("tokyo", "Tokyo", 35.6762, 139.6503, 37.1, "east_asia", 9.0),
    City("delhi", "Delhi", 28.6139, 77.2090, 33.8, "south_asia", 5.5),
    City("shanghai", "Shanghai", 31.2304, 121.4737, 29.8, "east_asia", 8.0),
    City("sao-paulo", "Sao Paulo", -23.5505, -46.6333, 22.8, "south_america", -3.0),
    City("mexico-city", "Mexico City", 19.4326, -99.1332, 22.8, "north_america", -6.0),
    City("cairo", "Cairo", 30.0444, 31.2357, 22.6, "africa", 2.0),
    City("mumbai", "Mumbai", 19.0760, 72.8777, 21.7, "south_asia", 5.5),
    City("beijing", "Beijing", 39.9042, 116.4074, 22.2, "east_asia", 8.0),
    City("dhaka", "Dhaka", 23.8103, 90.4125, 23.2, "south_asia", 6.0),
    City("osaka", "Osaka", 34.6937, 135.5023, 18.9, "east_asia", 9.0),
    City("new-york", "New York", 40.7128, -74.0060, 19.0, "north_america", -5.0),
    City("karachi", "Karachi", 24.8607, 67.0011, 17.2, "south_asia", 5.0),
    City("buenos-aires", "Buenos Aires", -34.6037, -58.3816, 15.6, "south_america", -3.0),
    City("chongqing", "Chongqing", 29.4316, 106.9123, 17.3, "east_asia", 8.0),
    City("istanbul", "Istanbul", 41.0082, 28.9784, 16.0, "europe", 3.0),
    City("kolkata", "Kolkata", 22.5726, 88.3639, 15.5, "south_asia", 5.5),
    City("manila", "Manila", 14.5995, 120.9842, 14.9, "southeast_asia", 8.0),
    City("lagos", "Lagos", 6.5244, 3.3792, 15.9, "africa", 1.0),
    City("rio-de-janeiro", "Rio de Janeiro", -22.9068, -43.1729, 13.7, "south_america", -3.0),
    City("kinshasa", "Kinshasa", -4.4419, 15.2663, 16.3, "africa", 1.0),
    City("guangzhou", "Guangzhou", 23.1291, 113.2644, 14.6, "east_asia", 8.0),
    City("lahore", "Lahore", 31.5204, 74.3587, 14.0, "south_asia", 5.0),
    City("bengaluru", "Bengaluru", 12.9716, 77.5946, 13.6, "south_asia", 5.5),
    City("shenzhen", "Shenzhen", 22.5431, 114.0579, 13.1, "east_asia", 8.0),
    City("moscow", "Moscow", 55.7558, 37.6173, 12.7, "europe", 3.0),
    City("bogota", "Bogota", 4.7110, -74.0721, 11.7, "south_america", -5.0),
    City("jakarta", "Jakarta", -6.2088, 106.8456, 11.4, "southeast_asia", 7.0),
    City("chennai", "Chennai", 13.0827, 80.2707, 11.5, "south_asia", 5.5),
    City("lima", "Lima", -12.0464, -77.0428, 11.2, "south_america", -5.0),
    City("bangkok", "Bangkok", 13.7563, 100.5018, 11.1, "southeast_asia", 7.0),
    City("seoul", "Seoul", 37.5665, 126.9780, 26.3, "east_asia", 9.0),
    City("hyderabad", "Hyderabad", 17.3850, 78.4867, 11.0, "south_asia", 5.5),
    City("london", "London", 51.5074, -0.1278, 14.8, "europe", 0.0),
    City("tehran", "Tehran", 35.6892, 51.3890, 9.6, "middle_east", 3.5),
    City("chicago", "Chicago", 41.8781, -87.6298, 9.5, "north_america", -6.0),
    City("chengdu", "Chengdu", 30.5728, 104.0668, 9.4, "east_asia", 8.0),
    City("nanjing", "Nanjing", 32.0603, 118.7969, 9.3, "east_asia", 8.0),
    City("wuhan", "Wuhan", 30.5928, 114.3055, 8.9, "east_asia", 8.0),
    City("ho-chi-minh-city", "Ho Chi Minh City", 10.8231, 106.6297, 9.0, "southeast_asia", 7.0),
    City("luanda", "Luanda", -8.8390, 13.2894, 8.9, "africa", 1.0),
    City("ahmedabad", "Ahmedabad", 23.0225, 72.5714, 8.7, "south_asia", 5.5),
    City("kuala-lumpur", "Kuala Lumpur", 3.1390, 101.6869, 8.5, "southeast_asia", 8.0),
    City("xian", "Xi'an", 34.3416, 108.9398, 8.3, "east_asia", 8.0),
    City("hong-kong", "Hong Kong", 22.3193, 114.1694, 7.6, "east_asia", 8.0),
    City("hangzhou", "Hangzhou", 30.2741, 120.1551, 7.6, "east_asia", 8.0),
    City("riyadh", "Riyadh", 24.7136, 46.6753, 7.7, "middle_east", 3.0),
    City("paris", "Paris", 48.8566, 2.3522, 11.2, "europe", 1.0),
    City("los-angeles", "Los Angeles", 34.0522, -118.2437, 12.5, "north_america", -8.0),
    City("san-francisco", "San Francisco", 37.7749, -122.4194, 7.0, "north_america", -8.0),
    City("singapore", "Singapore", 1.3521, 103.8198, 6.0, "southeast_asia", 8.0),
)

_CITY_BY_ID = {city.id: city for city in TOP_50_CITIES}
_TRANSPOLAR_EXTRA_CITIES: tuple[City, ...] = (
    City("anchorage", "Anchorage", 61.2181, -149.9003, 0.40, "north_america", -9.0),
    City("reykjavik", "Reykjavik", 64.1466, -21.9426, 0.14, "europe", 0.0),
    City("oslo", "Oslo", 59.9139, 10.7522, 1.00, "europe", 1.0),
    City("helsinki", "Helsinki", 60.1699, 24.9384, 1.30, "europe", 2.0),
)
_TRANSPOLAR_CITIES: tuple[City, ...] = TOP_50_CITIES + _TRANSPOLAR_EXTRA_CITIES
_TRANSPOLAR_CITY_BY_ID = {city.id: city for city in _TRANSPOLAR_CITIES}


@dataclass(frozen=True, slots=True)
class Arrival:
    emit_time_s: float
    src_cell: int
    dst_cell: int
    bits: int
    flow_id: int

    def as_mapping(self) -> dict[str, int | float]:
        return {
            "emit_time_s": self.emit_time_s,
            "src_cell": self.src_cell,
            "dst_cell": self.dst_cell,
            "bits": self.bits,
            "flow_id": self.flow_id,
        }


@dataclass(frozen=True, slots=True)
class Outage:
    kind: str
    target_id: int
    t_start: float
    t_end: float
    rate_scale: float

    def as_mapping(self) -> dict[str, str | int | float]:
        return {
            "kind": self.kind,
            "target_id": self.target_id,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "rate_scale": self.rate_scale,
        }


@dataclass(frozen=True, slots=True)
class ReplayTraceRow:
    t_s: float
    one_way_delay_ms: float
    delivered: bool
    reordered: bool
    flow_id: int | None = None

    def as_mapping(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "t_s": self.t_s,
            "one_way_delay_ms": self.one_way_delay_ms,
            "delivered": self.delivered,
            "reordered": self.reordered,
        }
        if self.flow_id is not None:
            result["flow_id"] = self.flow_id
        return result


_NATIVE_PROBE_FATES = frozenset(
    {
        "delivered",
        "isl_queue_full",
        "access_queue_full",
        "geometry_loss_in_flight",
        "outage_loss_in_flight",
        "hop_limit",
        "in_system_at_stop",
    }
)


@dataclass(frozen=True, slots=True)
class NativeProbeTraceRow:
    """One immutable native probe sample; undelivered delays stay null."""

    emit_time_s: float
    flow_id: int
    flow_sequence: int
    fate: str
    one_way_delay_s: float | None
    reordered: bool

    @property
    def delivered(self) -> bool:
        return self.fate == "delivered"

    def as_mapping(self) -> dict[str, Any]:
        return {
            "emit_time_s": self.emit_time_s,
            "flow_id": self.flow_id,
            "flow_sequence": self.flow_sequence,
            "fate": self.fate,
            "one_way_delay_s": self.one_way_delay_s,
            "reordered": self.reordered,
        }


@dataclass(frozen=True, slots=True)
class NativeProbeTraceRun:
    """Native probe rows plus immutable bundle and native-summary evidence."""

    rows: tuple[NativeProbeTraceRow, ...]
    summary: dict[str, Any]
    flow_ids: tuple[int, ...]
    data_digest: str
    trace_digest: str


@dataclass(frozen=True, slots=True)
class ScenarioBundle:
    name: str
    scale: str
    seed: int
    config: dict[str, Any]
    cities: tuple[City, ...]
    arrivals: tuple[Arrival, ...]
    outages: tuple[Outage, ...] = ()
    ephemeris: EphemerisData | None = None
    topology: TopologyData | None = None
    variants: tuple["ScenarioBundle", ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cells(self) -> tuple[dict[str, float], ...]:
        return tuple(city.cell_mapping() for city in self.cities)

    @property
    def arm_names(self) -> tuple[str, ...]:
        default_name = str(self.metadata.get("arm_name", "default"))
        return (default_name,) + tuple(
            bundle.metadata["arm"] for bundle in self.variants
        )

    def variant(self, name: str) -> "ScenarioBundle":
        if name == "default":
            return self
        aliases = self.metadata.get("arm_aliases", {})
        canonical = aliases.get(name, name) if isinstance(aliases, Mapping) else name
        if canonical == self.metadata.get("arm_name"):
            return self
        matches = [
            bundle
            for bundle in self.variants
            if bundle.metadata.get("arm") == canonical
        ]
        if len(matches) != 1:
            raise ScenarioError(f"unknown scenario arm {name!r}; choices={self.arm_names}")
        return matches[0]

    def data_digest(self) -> str:
        digest = hashlib.sha256()
        cfg_for_digest = self.config
        orbit_cfg = cfg_for_digest.get("orbit") if isinstance(cfg_for_digest, Mapping) else None
        if (
            isinstance(orbit_cfg, Mapping)
            and "min_isl_clearance_km" in orbit_cfg
            and float(orbit_cfg["min_isl_clearance_km"]) == 0.0
        ):
            cfg_for_digest = dict(cfg_for_digest)
            orbit_copy = dict(orbit_cfg)
            orbit_copy.pop("min_isl_clearance_km", None)
            cfg_for_digest["orbit"] = orbit_copy
        digest.update(_canonical_json(cfg_for_digest).encode("utf-8"))
        digest.update(_canonical_json([asdict(city) for city in self.cities]).encode("utf-8"))
        _update_arrival_digest(digest, self.arrivals)
        digest.update(_canonical_json([row.as_mapping() for row in self.outages]).encode("utf-8"))
        if self.ephemeris is not None:
            _update_ephemeris_digest(digest, self.ephemeris)
        if self.topology is not None:
            digest.update(_canonical_json(self.topology.as_mapping()).encode("utf-8"))
        return digest.hexdigest()

    def trace_digest(self) -> str:
        """Hash only the shared scenario inputs, excluding routing/algorithm config."""

        digest = hashlib.sha256()
        digest.update(_canonical_json([asdict(city) for city in self.cities]).encode("utf-8"))
        _update_arrival_digest(digest, self.arrivals)
        digest.update(_canonical_json([row.as_mapping() for row in self.outages]).encode("utf-8"))
        if self.ephemeris is not None:
            _update_ephemeris_digest(digest, self.ephemeris)
        if self.topology is not None:
            digest.update(_canonical_json(self.topology.as_mapping()).encode("utf-8"))
        return digest.hexdigest()

    def to_native_inputs(
        self,
        *,
        core: Any | None = None,
        config_api: Any | None = None,
    ) -> dict[str, Any]:
        """Bind through V2-E's public strict config API and ``_leo_core``."""

        api = _require_config_api(config_api)
        bound = api.load_config(self.config, bind=True)
        native_core = core
        if native_core is None:
            native_core = importlib.import_module("_leo_core")
        cells = api.convert_cells(self.cells, core=native_core)
        arrivals = api.convert_arrivals(
            [row.as_mapping() for row in self.arrivals],
            cell_count=len(cells),
            core=native_core,
        )
        outages = api.convert_outages(
            [row.as_mapping() for row in self.outages],
            satellites=int(self.config["orbit"]["satellites"]),
            cell_count=len(cells),
            core=native_core,
        )
        ephemeris = None if self.ephemeris is None else self.ephemeris.to_native(native_core)
        return {
            "config": bound,
            "cells": cells,
            "arrivals": arrivals,
            "outages": outages,
            "ephemeris": ephemeris,
            "topology": self.topology,
        }


@dataclass(frozen=True, slots=True)
class _SpaceRuntime:
    scale: str
    satellites: int
    planes: int
    altitude_km: float
    inclination_deg: float
    ephemeris: EphemerisData | None
    topology: TopologyData | None
    ephemeris_topology_mode: str = "knn_legacy"
    min_isl_clearance_km: float = 0.0


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _stable_name_tag(name: str) -> int:
    return int.from_bytes(hashlib.blake2s(name.encode("utf-8"), digest_size=8).digest(), "big")


def _finite_real(
    value: Any,
    *,
    path: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if type(value) not in (int, float):
        raise ScenarioError(f"{path} must be a finite number, not {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ScenarioError(f"{path} must be finite")
    if minimum is not None and result < minimum:
        raise ScenarioError(f"{path} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ScenarioError(f"{path} must be <= {maximum}")
    return result


def _positive_int(value: Any, *, path: str) -> int:
    if type(value) is not int or value <= 0:
        raise ScenarioError(f"{path} must be a positive integer")
    return value


def _concrete_bool(value: Any, *, path: str) -> bool:
    if type(value) is not bool:
        raise ScenarioError(f"{path} must be a concrete bool")
    return value


def _update_arrival_digest(digest: Any, arrivals: Sequence[Arrival]) -> None:
    """Stream the same JSON array without a second full trace in memory."""
    digest.update(b"[")
    for start in range(0, len(arrivals), 1024):
        if start:
            digest.update(b",")
        rows = [r.as_mapping() for r in arrivals[start:start + 1024]]
        digest.update(_canonical_json(rows)[1:-1].encode("utf-8"))
    digest.update(b"]")


def _update_ephemeris_digest(digest: Any, ephemeris: EphemerisData) -> None:
    identity = {
        "dt_s": float(ephemeris.dt_s),
        "start_utc": ephemeris.start_utc.isoformat(),
        "satellite_ids": list(ephemeris.satellite_ids),
        "source": ephemeris.source,
        "frame": ephemeris.frame,
    }
    digest.update(_canonical_json(identity).encode("utf-8"))
    digest.update(np.asarray(ephemeris.ecef_km, dtype="<f8").tobytes())


def _rng(seed: int, name: str, suffix: str = "") -> np.random.Generator:
    entropy = [int(seed), _stable_name_tag(name), _stable_name_tag(suffix)]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


_FLOW_ASSIGNMENTS = ("round_robin", "independent_poisson")


def _flow_assignment_mode(value: Any) -> str:
    if not isinstance(value, str) or value not in _FLOW_ASSIGNMENTS:
        raise ScenarioError(
            "flow_assignment must be one of "
            f"{_FLOW_ASSIGNMENTS}; got {value!r}"
        )
    return value


def _require_config_api(config_api: Any | None = None) -> Any:
    if config_api is None:
        try:
            config_api = importlib.import_module("leo_fast.config")
        except ImportError as exc:
            raise ScenarioError("leo_fast.config is required by every scenario bundle") from exc
    missing = [name for name in REQUIRED_CONFIG_API if not hasattr(config_api, name)]
    if missing:
        raise ScenarioError(
            "V2-E strict config API is incomplete; required names: " + ", ".join(missing)
        )
    return config_api


def _copy_config(value: Mapping[str, Any], api: Any) -> dict[str, Any]:
    raw = copy.deepcopy(dict(value))
    try:
        normalized = api.validate_config(raw)
    except Exception as exc:
        raise ScenarioError(f"V2-E validate_config rejected generated config: {exc}") from exc
    if not isinstance(normalized, Mapping):
        raise ScenarioError("V2-E validate_config must return a mapping")
    return copy.deepcopy(dict(normalized))


def _bdp(api: Any, rate_bps: int, rtt_s: float, mult: float) -> int:
    try:
        value = api.bdp_buffer_bits(rate_bps, rtt_s, mult)
    except Exception as exc:
        raise ScenarioError(f"bdp_buffer_bits failed: {exc}") from exc
    if type(value) not in (int, float) or not math.isfinite(float(value)) or value <= 0:
        raise ScenarioError("bdp_buffer_bits must return a finite positive number")
    if float(value) != int(value):
        raise ScenarioError("bdp_buffer_bits must return integral bits")
    return int(value)


def _validate_common(
    *,
    name: str,
    scale: str,
    seed: int,
    duration_s: float,
    packet_bits: int,
    api: Any,
    config: Mapping[str, Any] | None = None,
    cities: Sequence[City] | None = None,
    arrivals: Sequence[Arrival] | None = None,
    outages: Sequence[Outage] | None = None,
    satellites: int | None = None,
) -> None:
    if name not in _SCENARIO_NAMES:
        raise ScenarioError(f"unknown scenario {name!r}; choices={_SCENARIO_NAMES}")
    if scale not in (
        "tier1_66",
        "tier1p5_288",
        "tier1p5_588",
        "tier2_1584",
        "tier2p5_kuiper1156",
        "tier3_tle",
    ):
        raise ScenarioError(
            "scale must be tier1_66, tier1p5_288, tier1p5_588, tier2_1584, "
            "tier2p5_kuiper1156, or tier3_tle"
        )
    if type(seed) is not int or seed < 0:
        raise ScenarioError("seed must be a non-negative integer")
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ScenarioError("duration_s must be finite and > 0")
    if type(packet_bits) is not int or packet_bits <= 0:
        raise ScenarioError("packet_bits must be a positive integer")
    if config is not None:
        links = config.get("links")
        if not isinstance(links, Mapping):
            raise ScenarioError("generated config.links must be a mapping")
        for link_name in ("isl", "uplink", "downlink"):
            rate = float(links[link_name]["constant_bps"])
            if not 1_000_000 <= rate <= 1_000_000_000:
                raise ScenarioError(
                    f"{link_name} rate must remain in the explicit 1-1000 Mbps range"
                )
            if int(links[link_name]["buffer_bits"]) <= 0:
                raise ScenarioError(f"{link_name}.buffer_bits must be positive")
        if config.get("seed") != seed:
            raise ScenarioError("generated config.seed differs from scenario seed")
        if float(config.get("duration_s", -1)) != float(duration_s):
            raise ScenarioError("generated config.duration_s differs from scenario duration")
    if cities is not None:
        if len(cities) < 2:
            raise ScenarioError("a scenario requires at least two city cells")
        ids = [city.id for city in cities]
        if len(ids) != len(set(ids)):
            raise ScenarioError("city ids must be unique")
        for city in cities:
            if not city.id or not city.name or not city.region:
                raise ScenarioError("city id, name, and region must be non-empty")
            lat = _finite_real(city.lat_deg, path=f"city {city.id}.lat_deg", minimum=-90, maximum=90)
            lon = _finite_real(city.lon_deg, path=f"city {city.id}.lon_deg", minimum=-180, maximum=180)
            population = _finite_real(
                city.population_millions,
                path=f"city {city.id}.population_millions",
            )
            if population <= 0.0:
                raise ScenarioError(f"city {city.id} has a non-positive weight")
            _finite_real(
                city.utc_offset_h,
                path=f"city {city.id}.utc_offset_h",
                minimum=-14,
                maximum=14,
            )
    if arrivals is not None:
        for index, row in enumerate(arrivals):
            emit_time_s = _finite_real(row.emit_time_s, path=f"arrivals[{index}].emit_time_s")
            if not 0 <= emit_time_s < duration_s:
                raise ScenarioError(f"arrivals[{index}].emit_time_s is outside [0,duration_s)")
            if type(row.src_cell) is not int or type(row.dst_cell) is not int:
                raise ScenarioError(f"arrivals[{index}] cell ids must be concrete integers")
            if row.src_cell == row.dst_cell:
                raise ScenarioError(f"arrivals[{index}] is a self flow")
            if row.src_cell < 0 or row.dst_cell < 0:
                raise ScenarioError(f"arrivals[{index}] has a negative cell id")
            _positive_int(row.bits, path=f"arrivals[{index}].bits")
            if type(row.flow_id) is not int or row.flow_id < 0:
                raise ScenarioError(f"arrivals[{index}].flow_id must be a non-negative integer")
        if cities is not None:
            for index, row in enumerate(arrivals):
                if row.src_cell >= len(cities) or row.dst_cell >= len(cities):
                    raise ScenarioError(f"arrivals[{index}] references an unknown cell")
    if outages is not None:
        if satellites is None:
            raise ScenarioError("satellites is required when validating outages")
        for index, row in enumerate(outages):
            if row.kind not in ("isl", "node", "gsl"):
                raise ScenarioError(f"outages[{index}].kind is invalid")
            if type(row.target_id) is not int:
                raise ScenarioError(f"outages[{index}].target_id must be a concrete integer")
            limit = 4 * satellites if row.kind == "isl" else satellites if row.kind == "node" else len(cities or ())
            if not 0 <= row.target_id < limit:
                raise ScenarioError(f"outages[{index}].target_id is out of range")
            start = _finite_real(row.t_start, path=f"outages[{index}].t_start")
            end = _finite_real(row.t_end, path=f"outages[{index}].t_end")
            if start < 0 or end <= start:
                raise ScenarioError(f"outages[{index}] has an invalid interval")
            _finite_real(
                row.rate_scale,
                path=f"outages[{index}].rate_scale",
                minimum=0.0,
                maximum=1.0,
            )


def load_cities_csv(path: str | Path) -> tuple[City, ...]:
    """Load the strict external Top-50-compatible city table schema."""

    required = (
        "id",
        "name",
        "lat_deg",
        "lon_deg",
        "population_millions",
        "region",
        "utc_offset_h",
    )
    source = Path(path)
    try:
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or set(reader.fieldnames) != set(required):
                raise ScenarioError(
                    f"city CSV columns must be exactly {required}, got {reader.fieldnames}"
                )
            cities = []
            for line_number, row in enumerate(reader, start=2):
                try:
                    city = City(
                        id=row["id"].strip(),
                        name=row["name"].strip(),
                        lat_deg=float(row["lat_deg"]),
                        lon_deg=float(row["lon_deg"]),
                        population_millions=float(row["population_millions"]),
                        region=row["region"].strip(),
                        utc_offset_h=float(row["utc_offset_h"]),
                    )
                except (AttributeError, TypeError, ValueError) as exc:
                    raise ScenarioError(f"invalid city CSV row {line_number}: {exc}") from exc
                if not city.id or not city.name or not city.region:
                    raise ScenarioError(f"empty city identity at CSV row {line_number}")
                cities.append(city)
    except OSError as exc:
        raise ScenarioError(f"cannot read city CSV {source}: {exc}") from exc
    if len(cities) < 2:
        raise ScenarioError("external city CSV must contain at least two rows")
    _validate_common(
        name="S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=1.0,
        packet_bits=1,
        api=None,
        cities=tuple(cities),
    )
    return tuple(cities)


def _link(
    *,
    api: Any,
    rate_bps: int,
    rtt_s: float,
    mult: float,
    drop_policy: str,
    ecn_fraction: float = 0.0,
) -> dict[str, Any]:
    buffer_bits = _bdp(api, rate_bps, rtt_s, mult)
    ecn_threshold_bits = int(round(buffer_bits * ecn_fraction))
    return {
        "buffer_bits": buffer_bits,
        "constant_bps": rate_bps,
        "rate_model": "constant",
        "rf": {
            "frequency_hz": 0.0,
            "bandwidth_hz": 0.0,
            "max_ptx_w": 0.0,
            "antenna_diameter_tx_m": 0.0,
            "antenna_diameter_rx_m": 0.0,
            "pointing_loss_db": 0.0,
            "noise_figure_db": 0.0,
            "noise_temperature_k": 0.0,
            "min_rate_bps": 0.0,
        },
        "drop_policy": drop_policy,
        "ecn_threshold_bits": int(ecn_threshold_bits),
    }


_DEFAULT_ISL_MBPS = 200.0
_DEFAULT_ACCESS_MBPS = 100.0


def _base_config(
    *,
    runtime: _SpaceRuntime,
    seed: int,
    duration_s: float,
    api: Any,
    routing: str,
    isl_mbps: float = _DEFAULT_ISL_MBPS,
    access_mbps: float = _DEFAULT_ACCESS_MBPS,
    buffer_mult: tuple[float, float, float] = (1.0, 1.0, 1.0),
    drop_policy: str = "drop_tail",
    attempt_isl_admission: bool = False,
    ecn_fraction: float = 0.0,
    topology_kind: str = "grid_4isl",
    granularity: str = "packet",
    flowlet_gap_s: float = 0.02,
    flowlet_max_age_s: float = 0.0,
    flowlet_congestion_break_ratio: float = 0.0,
    flowlet_break_cooldown_s: float = 0.05,
    proc_delay_s: float = 0.0,
    proc_jitter_max_scale: float = 1.0,
    warmup_s: float = 0.0,
    control_interval_s: float = 0.05,
    control_trigger: str = "periodic",
    control_vis_k: int = 2,
    sync_handover_interval_s: float = 0.0,
    handover_blackout_s: float = 0.0,
    polar_lat_threshold_deg: float = 70.0,
    tie_break: str = "flow_hash",
) -> dict[str, Any]:
    if drop_policy not in ("drop_tail", "head_drop"):
        raise ScenarioError("drop_policy must be drop_tail or head_drop")
    if granularity not in ("packet", "flowlet"):
        raise ScenarioError("granularity must be packet or flowlet")
    if control_trigger not in ("periodic", "threshold_voi"):
        raise ScenarioError("control_trigger must be periodic or threshold_voi")
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    if duration_s <= 0.0:
        raise ScenarioError("duration_s must be > 0")
    warmup_s = _finite_real(warmup_s, path="warmup_s", minimum=0.0)
    if not warmup_s < duration_s:
        raise ScenarioError("warmup_s must satisfy 0 <= warmup_s < duration_s")
    proc_delay_s = _finite_real(proc_delay_s, path="proc_delay_s", minimum=0.0)
    proc_jitter_max_scale = _finite_real(
        proc_jitter_max_scale,
        path="proc_jitter_max_scale",
        minimum=1.0,
        maximum=10.0,
    )
    ecn_fraction = _finite_real(ecn_fraction, path="ecn_fraction", minimum=0.0)
    if not 0.0 <= ecn_fraction < 1.0:
        raise ScenarioError("ecn_fraction must be in [0,1)")
    flowlet_gap_s = _finite_real(flowlet_gap_s, path="flowlet_gap_s", minimum=0.0)
    if flowlet_gap_s <= 0.0:
        raise ScenarioError("flowlet_gap_s must be > 0")
    # The two guards are what turn a classic flowlet into the age/congestion
    # broken variant. Zero disables each, which is the classic definition; the
    # design note asks for both arms, so they are exposed rather than implied.
    flowlet_max_age_s = _finite_real(
        flowlet_max_age_s, path="flowlet_max_age_s", minimum=0.0
    )
    flowlet_congestion_break_ratio = _finite_real(
        flowlet_congestion_break_ratio,
        path="flowlet_congestion_break_ratio",
        minimum=0.0,
    )
    if flowlet_congestion_break_ratio > 1.0:
        raise ScenarioError("flowlet_congestion_break_ratio must be <= 1")
    flowlet_break_cooldown_s = _finite_real(
        flowlet_break_cooldown_s, path="flowlet_break_cooldown_s", minimum=0.0
    )
    control_interval_s = _finite_real(
        control_interval_s, path="control_interval_s", minimum=0.0
    )
    if control_interval_s <= 0.0:
        raise ScenarioError("control_interval_s must be > 0")
    sync_handover_interval_s = _finite_real(
        sync_handover_interval_s, path="sync_handover_interval_s", minimum=0.0
    )
    handover_blackout_s = _finite_real(
        handover_blackout_s, path="handover_blackout_s", minimum=0.0
    )
    polar_lat_threshold_deg = _finite_real(
        polar_lat_threshold_deg,
        path="polar_lat_threshold_deg",
        minimum=0.0,
        maximum=90.0,
    )
    if type(control_vis_k) is not int or not 1 <= control_vis_k <= runtime.satellites:
        raise ScenarioError(
            f"control_vis_k must be an integer in [1,{runtime.satellites}]"
        )
    if len(buffer_mult) != 3:
        raise ScenarioError("buffer_mult must contain exactly three values")
    for index, value in enumerate(buffer_mult):
        if _finite_real(value, path=f"buffer_mult[{index}]", minimum=0.0) <= 0.0:
            raise ScenarioError("buffer_mult values must be > 0")
    isl_mbps = _finite_real(isl_mbps, path="isl_mbps", minimum=1.0, maximum=1000.0)
    access_mbps = _finite_real(access_mbps, path="access_mbps", minimum=1.0, maximum=1000.0)
    isl_rtt_s = max(0.002, 2.0 * runtime.altitude_km / 299792.458)
    access_rtt_s = 0.020
    max_isl_km = (
        float(runtime.topology.max_range_km)
        if runtime.scale == "tier3_tle" and runtime.topology is not None
        else 6000.0
    )
    isl = _link(
        api=api,
        rate_bps=int(isl_mbps * 1_000_000),
        rtt_s=isl_rtt_s,
        mult=buffer_mult[0],
        drop_policy=drop_policy,
        ecn_fraction=ecn_fraction,
    )
    uplink = _link(
        api=api,
        rate_bps=int(access_mbps * 1_000_000),
        rtt_s=access_rtt_s,
        mult=buffer_mult[1],
        drop_policy=drop_policy,
        ecn_fraction=ecn_fraction,
    )
    downlink = _link(
        api=api,
        rate_bps=int(access_mbps * 1_000_000),
        rtt_s=access_rtt_s,
        mult=buffer_mult[2],
        drop_policy=drop_policy,
        ecn_fraction=ecn_fraction,
    )
    config: dict[str, Any] = {
        "orbit": {
            "satellites": runtime.satellites,
            "planes": runtime.planes,
            "altitude_km": runtime.altitude_km,
            "inclination_deg": runtime.inclination_deg,
            "epoch_s": 0.0,
            "min_elevation_deg": (
                25.0 if runtime.scale == "tier2p5_kuiper1156" else 10.0
            ),
            "polar_lat_threshold_deg": polar_lat_threshold_deg,
            "max_isl_intra_km": max_isl_km,
            "max_isl_inter_km": max_isl_km,
            "walker": "delta",
            "geometry_loss": True,
            "cross_seam_isl": True,
            "topology_kind": topology_kind,
            **(
                {"min_isl_clearance_km": float(runtime.min_isl_clearance_km)}
                if runtime.min_isl_clearance_km > 0.0
                else {}
            ),
        },
        "links": {"isl": isl, "uplink": uplink, "downlink": downlink},
        "access": {
            "hysteresis_deg": 0.0,
            "min_dwell_s": 0.0,
            "handover_blackout_s": handover_blackout_s,
            "sync_handover_interval_s": sync_handover_interval_s,
        },
        "control": {
            "interval_s": control_interval_s,
            "ttl_s": 10.0,
            "packet_bits": 800,
            "vis_k": control_vis_k,
            "enabled": True,
            "trigger": control_trigger,
            "queue_delta_ratio": 0.15,
            "min_trigger_interval_s": min(0.005, control_interval_s),
            "max_heartbeat_s": max(0.5, control_interval_s),
        },
        "duration_s": duration_s,
        "seed": int(seed),
        "max_hops": 32,
        "max_pending_events": 2_000_000,
        "max_processed_events": 100_000_000,
        "packet_pool_capacity": 500_000,
        "routing": routing,
        "routing_params": {"attempt_isl_admission": attempt_isl_admission},
        "learning": {
            "model": {
                "observation": "flat_mean",
                "scope": "shared",
                "hidden1": 64,
                "hidden2": 64,
                "gat_hidden": 32,
                "gat_heads": 4,
            },
            "reward": {
                "kind": "queue",
                "queue_weight": 20.0,
                "queue_beta_per_s": 200.0,
                "forward_penalty": -20.0,
                "delivery_reward": 50.0,
                "drop_reward": -50.0,
                "progress_per_km": 0.01,
            },
            "mode": "off",
            "replay_capacity_per_agent": 10_000,
            "batch_size": 32,
            "train_every": 4,
            "epsilon_start": 0.2,
            "epsilon_end": 0.05,
            "epsilon_decay_s": 60.0,
            "unbounded_queue_norm_bits": 120000,
            "cost_norm_s": 0.02,
        },
        "tie_break": tie_break,
        "granularity": granularity,
        "flowlet_gap_s": flowlet_gap_s,
        "flowlet_max_age_s": flowlet_max_age_s,
        "flowlet_congestion_break_ratio": flowlet_congestion_break_ratio,
        "flowlet_break_cooldown_s": flowlet_break_cooldown_s,
        "proc_delay_s": proc_delay_s,
        "proc_jitter_max_scale": proc_jitter_max_scale,
        "warmup_s": warmup_s,
        "filtered_fraction": 0.70,
        "cvar_alpha": 0.25,
        "brace_kappa": 4.0,
    }
    return _copy_config(config, api)


def _parse_start_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ScenarioError("start_utc must be a non-empty ISO-8601 timestamp")
        if raw.endswith(("Z", "z")):
            raw = f"{raw[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ScenarioError(f"invalid start_utc ISO-8601 timestamp: {value!r}") from exc
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    raise ScenarioError("start_utc must be a datetime or ISO-8601 string")


def _kuiper_runtime(duration_s: float, dt_s: float) -> _SpaceRuntime:
    """Walker Delta 1156/34/1, with the native Walker grid's plane-major IDs."""
    satellites, planes = 1156, 34
    altitude, inclination = 630.0, 51.9
    radius = 6371.0 + altitude
    period = math.tau * math.sqrt(radius**3 / 398600.4418)
    plane, slot = np.divmod(np.arange(satellites), satellites // planes)
    t = np.arange(max(1, math.ceil(duration_s / dt_s)) + 1)[:, None] * dt_s
    phase = math.tau * (slot / (satellites // planes) + plane / satellites + t / period)
    raan = math.tau * plane / planes - 7.2921159e-5 * t
    inc = math.radians(inclination)
    x = radius * np.cos(phase)
    y = radius * np.sin(phase) * math.cos(inc)
    xyz = np.stack((
        x * np.cos(raan) - y * np.sin(raan),
        x * np.sin(raan) + y * np.cos(raan),
        radius * np.sin(phase) * math.sin(inc),
    ), axis=-1)
    ephemeris = EphemerisData(
        dt_s=dt_s, start_utc=datetime(1970, 1, 1, tzinfo=timezone.utc),
        satellite_ids=tuple(f"kuiper-{i}" for i in range(satellites)),
        ecef_km=xyz, source="walker_delta_f1", frame="ECEF_WALKER",
    )
    # A null topology selects Topology(orbit) in the kernel and the matching
    # analytic slots in _topology_edges. Only the positions need injection.
    return _SpaceRuntime(
        "tier2p5_kuiper1156", satellites, planes, altitude, inclination, ephemeris, None
    )


@stage("orbit_setup")
def _runtime_for_scale(
    scale: str,
    *,
    tle_path: str | Path | None,
    start_utc: Any,
    ephemeris_dt_s: float,
    ephemeris_max_neighbors: int,
    ephemeris_max_isl_km: float,
    duration_hint_s: float,
    ephemeris_topology_mode: str = "knn_legacy",
    min_isl_clearance_km: float = 0.0,
) -> _SpaceRuntime:
    if (
        not isinstance(ephemeris_topology_mode, str)
        or ephemeris_topology_mode not in ("knn_legacy", "orbital_grid")
    ):
        raise ScenarioError(
            "ephemeris_topology_mode must be 'knn_legacy' or 'orbital_grid'"
        )
    min_isl_clearance_km = _finite_real(
        min_isl_clearance_km,
        path="min_isl_clearance_km",
        minimum=0.0,
    )
    if scale == "tier1_66":
        if tle_path is not None:
            raise ScenarioError("tle_path is only valid with scale=tier3_tle")
        return _SpaceRuntime(
            "tier1_66", 66, 6, 550.0, 53.0, None, None,
            ephemeris_topology_mode, min_isl_clearance_km,
        )
    if scale == "tier1p5_288":
        if tle_path is not None:
            raise ScenarioError("tle_path is only valid with scale=tier3_tle")
        return _SpaceRuntime(
            "tier1p5_288", 288, 12, 550.0, 53.0, None, None,
            ephemeris_topology_mode, min_isl_clearance_km,
        )
    if scale == "tier1p5_588":
        if tle_path is not None:
            raise ScenarioError("tle_path is only valid with scale=tier3_tle")
        return _SpaceRuntime(
            "tier1p5_588", 588, 12, 1200.0, 87.9, None, None,
            ephemeris_topology_mode, min_isl_clearance_km,
        )
    if scale == "tier2_1584":
        if tle_path is not None:
            raise ScenarioError("tle_path is only valid with scale=tier3_tle")
        return _SpaceRuntime(
            "tier2_1584", 1584, 72, 550.0, 53.0, None, None,
            ephemeris_topology_mode, min_isl_clearance_km,
        )
    if scale == "tier2p5_kuiper1156":
        if tle_path is not None:
            raise ScenarioError("tle_path is only valid with scale=tier3_tle")
        runtime = _kuiper_runtime(duration_hint_s, ephemeris_dt_s)
        return _SpaceRuntime(
            runtime.scale,
            runtime.satellites,
            runtime.planes,
            runtime.altitude_km,
            runtime.inclination_deg,
            runtime.ephemeris,
            runtime.topology,
            ephemeris_topology_mode,
            min_isl_clearance_km,
        )
    if tle_path is None:
        raise ScenarioError("scale=tier3_tle requires an explicit tle_path; no fallback")
    parsed_start_utc = _parse_start_utc(start_utc)
    try:
        ephemeris = load_tle_ephemeris(
            tle_path,
            start_utc=parsed_start_utc,
            duration_s=duration_hint_s,
            dt_s=ephemeris_dt_s,
        )
        if ephemeris_topology_mode == "orbital_grid":
            topology = build_topology_from_ephemeris(
                ephemeris,
                max_range_km=ephemeris_max_isl_km,
                max_degree=ephemeris_max_neighbors,
                topology_mode="orbital_grid",
                min_clearance_km=(
                    min_isl_clearance_km
                    if min_isl_clearance_km > 0.0
                    else 100.0
                ),
            )
        else:
            topology = build_topology_from_ephemeris(
                ephemeris,
                max_range_km=ephemeris_max_isl_km,
                max_degree=ephemeris_max_neighbors,
            )
    except EphemerisError as exc:
        raise ScenarioError(str(exc)) from exc
    radii = np.linalg.norm(ephemeris.ecef_km, axis=2)
    altitude = float(np.mean(radii) - 6371.0)
    max_abs_z_ratio = np.max(np.abs(ephemeris.ecef_km[:, :, 2]) / radii, axis=0)
    inclination = float(np.degrees(np.mean(np.arcsin(np.clip(max_abs_z_ratio, 0, 1)))))
    satellites = ephemeris.satellites
    if satellites % 2 != 0:
        # A one-satellite-per-plane fallback would still be a real grid plan;
        # S5's brick arm explicitly rejects odd plane counts below.
        planes = satellites
    else:
        planes = satellites
    return _SpaceRuntime(
        "tier3_tle", satellites, planes, altitude, inclination, ephemeris, topology,
        ephemeris_topology_mode, min_isl_clearance_km,
    )


@dataclass(frozen=True, slots=True)
class CapacityCalibration:
    objective: str
    target_link_utilization: float
    calibrated_load_mbps: float
    capacity_bps: float
    candidate_path_limit: int
    solver_message: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CapacitySnapshot:
    links: tuple[Any, ...]
    commodities: tuple[Any, ...]
    metadata: dict[str, Any]
    target_link_utilization: float = 1.0
    candidate_path_limit: int = 10

    def calibrate(
        self,
        *,
        target_link_utilization: float | None = None,
        k: int | None = None,
        demand_mode: Literal["max_throughput", "fixed_mix"] = "fixed_mix",
    ) -> CapacityCalibration:
        from .mcf_lp import calibrate_load_mbps

        utilization = (
            self.target_link_utilization
            if target_link_utilization is None
            else _finite_real(
                target_link_utilization,
                path="target_link_utilization",
                minimum=0.0,
            )
        )
        if utilization <= 0.0:
            raise ScenarioError("target_link_utilization must be > 0")
        path_limit = self.candidate_path_limit if k is None else k
        if type(path_limit) is not int or path_limit < 1:
            raise ScenarioError("candidate path limit must be a positive integer")
        result = calibrate_load_mbps(
            self.links,
            self.commodities,
            ratios=(utilization,),
            k=path_limit,
            demand_mode=demand_mode,
        )
        solution = result["solver"]
        max_utilization_links = Counter(
            link.link_id.partition(":")[0] for link in solution.link_loads
            if link.utilization is not None and math.isclose(
                link.utilization, solution.max_link_utilization, rel_tol=1e-7
            )
        )
        return CapacityCalibration(
            objective=solution.objective,
            target_link_utilization=utilization,
            calibrated_load_mbps=float(result["load_mbps"][utilization]),
            capacity_bps=float(result["capacity_bps"]),
            candidate_path_limit=path_limit,
            solver_message=str(solution.solver_message),
            metadata={
                **self.metadata, "demand_mode": result["demand_mode"],
                "max_utilization_link_kind_counts": dict(sorted(max_utilization_links.items())),
            },
        )


def build_capacity_snapshot(
    name: str,
    scale: str,
    *,
    seed: int = 101,
    pairs: Sequence[Sequence[str]] | None = None,
    isl_mbps: float | None = None,
    access_mbps: float | None = None,
    snapshot_s: float = 0.0,
    utc_start_hour: float | None = None,
    gravity_alpha: float = 1.0,
    use_tide: bool = True,
    min_elevation_deg: float | None = None,
    tle_path: str | Path | None = None,
    start_utc: Any = None,
    ephemeris_dt_s: float = 1.0,
    ephemeris_max_neighbors: int = 4,
    ephemeris_max_isl_km: float = 6000.0,
    ephemeris: EphemerisData | None = None,
    topology: TopologyData | None = None,
    ephemeris_topology_mode: str = "knn_legacy",
    min_isl_clearance_km: float = 0.0,
    duration_s: float | None = None,
    multi_access_snapshot: bool = False,
    flow_ingress_mode: str = "single_highest",
    multi_egress_anycast: bool = False,
) -> CapacitySnapshot:
    """Build a static, geometry-constrained Walker or TLE capacity graph.

    Ingress uses each city's highest visible satellite. Each destination can
    receive from any visible satellite, subject to that satellite's single
    shared downlink capacity. The graph uses constant declared link rates and
    excludes queues, future geometry, and control traffic.
    """

    profiles = {
        "S1_gravity_corridor": (100.0, 300.0, (("new-york", "london"),)),
        "S4_aoi_oscillation": (200.0, 100.0, _DEFAULT_SYMMETRIC_PAIRS),
        "S7_onboard_compute": (100.0, 300.0, _DEFAULT_LONG_HAUL),
    }
    if name not in profiles:
        raise ScenarioError("capacity snapshot supports S1, S4 and S7")
    if scale not in (
        "tier1_66",
        "tier1p5_288",
        "tier1p5_588",
        "tier2_1584",
        "tier2p5_kuiper1156",
        "tier3_tle",
    ):
        raise ScenarioError(
            "capacity snapshot supports analytic 66/288/588/1156/1584 and tier3_tle scales"
        )
    snapshot_s = _finite_real(snapshot_s, path="snapshot_s", minimum=0.0)
    _concrete_bool(multi_access_snapshot, path="multi_access_snapshot")
    _concrete_bool(multi_egress_anycast, path="multi_egress_anycast")
    if not isinstance(flow_ingress_mode, str) or flow_ingress_mode not in (
        "single_highest",
        "flow_sticky_geometry",
    ):
        raise ScenarioError(
            "flow_ingress_mode must be 'single_highest' or 'flow_sticky_geometry'"
        )
    gravity_alpha = _finite_real(gravity_alpha, path="gravity_alpha", minimum=0.0)
    _concrete_bool(use_tide, path="use_tide")
    if utc_start_hour is None:
        utc_start_hour = 14.0 if name == "S1_gravity_corridor" else 0.0
    utc_start_hour = _finite_real(utc_start_hour, path="utc_start_hour", minimum=0.0)
    if utc_start_hour >= 24.0:
        raise ScenarioError("utc_start_hour must be in [0,24)")
    ephemeris_dt_s = _finite_real(
        ephemeris_dt_s, path="ephemeris_dt_s", minimum=0.0
    )
    if ephemeris_dt_s <= 0.0:
        raise ScenarioError("ephemeris_dt_s must be > 0")
    if type(ephemeris_max_neighbors) is not int or not 1 <= ephemeris_max_neighbors <= 4:
        raise ScenarioError("ephemeris_max_neighbors must be an integer in [1,4]")
    ephemeris_max_isl_km = _finite_real(
        ephemeris_max_isl_km, path="ephemeris_max_isl_km", minimum=0.0
    )
    if ephemeris_max_isl_km <= 0.0:
        raise ScenarioError("ephemeris_max_isl_km must be > 0")
    if (
        not isinstance(ephemeris_topology_mode, str)
        or ephemeris_topology_mode not in ("knn_legacy", "orbital_grid")
    ):
        raise ScenarioError(
            "ephemeris_topology_mode must be 'knn_legacy' or 'orbital_grid'"
        )
    min_isl_clearance_km = _finite_real(
        min_isl_clearance_km,
        path="min_isl_clearance_km",
        minimum=0.0,
    )
    if scale == "tier3_tle":
        if (ephemeris is None) != (topology is None):
            raise ScenarioError(
                "tier3_tle capacity snapshot requires both ephemeris and topology"
            )
        if ephemeris is not None:
            if tle_path is not None:
                raise ScenarioError(
                    "provide either tle_path or external ephemeris/topology, not both"
                )
            if topology.satellites != ephemeris.satellites:
                raise ScenarioError("ephemeris and topology satellite counts differ")
            radii = np.linalg.norm(ephemeris.ecef_km, axis=2)
            altitude = float(np.mean(radii) - 6371.0)
            max_abs_z_ratio = np.max(
                np.abs(ephemeris.ecef_km[:, :, 2]) / radii, axis=0
            )
            inclination = float(
                np.degrees(np.mean(np.arcsin(np.clip(max_abs_z_ratio, 0, 1))))
            )
            satellites = ephemeris.satellites
            runtime = _SpaceRuntime(
                "tier3_tle",
                satellites,
                satellites,
                altitude,
                inclination,
                ephemeris,
                topology,
                ephemeris_topology_mode,
                min_isl_clearance_km,
            )
        else:
            if ephemeris_topology_mode == "orbital_grid":
                if duration_s is None:
                    raise ScenarioError(
                        "orbital_grid capacity snapshot from tle_path requires explicit duration_s or prebuilt ephemeris/topology"
                    )
                horizon = _finite_real(duration_s, path="duration_s", minimum=0.0)
                if horizon <= 0.0 or horizon < snapshot_s:
                    raise ScenarioError("duration_s must be > 0 and >= snapshot_s")
                snapshot_duration_hint = max(horizon, snapshot_s + ephemeris_dt_s)
            else:
                snapshot_duration_hint = max(0.1, snapshot_s + ephemeris_dt_s)
            runtime = _runtime_for_scale(
                scale,
                tle_path=tle_path,
                start_utc=start_utc,
                ephemeris_dt_s=ephemeris_dt_s,
                ephemeris_max_neighbors=ephemeris_max_neighbors,
                ephemeris_max_isl_km=ephemeris_max_isl_km,
                duration_hint_s=snapshot_duration_hint,
                ephemeris_topology_mode=ephemeris_topology_mode,
                min_isl_clearance_km=min_isl_clearance_km,
            )
    else:
        if ephemeris is not None or topology is not None:
            raise ScenarioError(
                "external ephemeris and topology require scale=tier3_tle"
            )
        runtime = _runtime_for_scale(
            scale,
            tle_path=tle_path,
            start_utc=start_utc,
            ephemeris_dt_s=ephemeris_dt_s,
            ephemeris_max_neighbors=ephemeris_max_neighbors,
            ephemeris_max_isl_km=ephemeris_max_isl_km,
            duration_hint_s=max(0.1, snapshot_s),
            ephemeris_topology_mode=ephemeris_topology_mode,
            min_isl_clearance_km=min_isl_clearance_km,
        )
    api = _require_config_api(None)
    default_isl_mbps, default_access_mbps, default_pairs = profiles[name]
    config = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=0.1,
        api=api,
        routing="shortest_delay",
        isl_mbps=default_isl_mbps if isl_mbps is None else isl_mbps,
        access_mbps=default_access_mbps if access_mbps is None else access_mbps,
    )
    pair_values = _pair_ids(default_pairs if pairs is None else pairs)
    from .mcf_lp import Commodity, Link

    orbit = config["orbit"]
    earth_radius_km = 6371.0
    if runtime.ephemeris is not None:
        samples = runtime.ephemeris
        if snapshot_s > samples.duration_s:
            raise ScenarioError("snapshot_s exceeds ephemeris duration_s")
        step = min(snapshot_s / samples.dt_s, samples.steps - 1)
        lower = math.floor(step)
        xyz = samples.ecef_km[lower]
        if step > lower:
            xyz = xyz + (step - lower) * (samples.ecef_km[lower + 1] - xyz)
        lat = np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1]))
    else:
        subpoints = np.deg2rad(np.asarray(_subpoints_at(runtime, config, snapshot_s)))
        lat, lon = subpoints.T
        xyz = (earth_radius_km + runtime.altitude_km) * np.column_stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
        )
    polar_limit = math.radians(float(orbit["polar_lat_threshold_deg"]))
    if min_elevation_deg is None:
        min_elevation_deg = orbit["min_elevation_deg"]
    elevation_limit = math.sin(math.radians(_finite_real(
        min_elevation_deg, path="min_elevation_deg", minimum=0.0, maximum=90.0,
    )))
    per_plane = runtime.satellites // runtime.planes
    min_isl_clearance_km = float(orbit.get("min_isl_clearance_km", 0.0))
    earth_limb_radius_km = 6371.0 + min_isl_clearance_km
    links: list[Any] = []
    link_capacity = float(config["links"]["isl"]["constant_bps"])
    for source, direction, peer, reverse in _topology_edges(runtime, "grid_4isl"):
        if polar_limit < math.pi / 2 and max(abs(lat[source]), abs(lat[peer])) >= polar_limit:
            continue
        delta = xyz[peer] - xyz[source]
        range_sq = float(delta @ delta)
        limit = float(orbit[
            "max_isl_intra_km" if source // per_plane == peer // per_plane else "max_isl_inter_km"
        ])
        if not 0.0 < range_sq < limit * limit:
            continue
        if orbit["geometry_loss"]:
            r_a = xyz[source]
            r_b = xyz[peer]
            if float(r_a @ delta) < 0.0 and float(r_b @ (-delta)) < 0.0:
                closest_r = float(np.linalg.norm(np.cross(r_a, r_b))) / math.sqrt(range_sq)
            else:
                closest_r = min(float(np.linalg.norm(r_a)), float(np.linalg.norm(r_b)))
            if closest_r - earth_limb_radius_km <= 0.0:
                continue
        links.append(Link(f"isl:{source}:{direction}", str(source), str(peer), link_capacity))
        links.append(Link(f"isl:{peer}:{reverse}", str(peer), str(source), link_capacity))

    visibility: dict[str, list[int]] = {}
    anchors: dict[str, int | None] = {}
    for city_id in sorted({city for pair in pair_values for city in pair}):
        city = _CITY_BY_ID[city_id]
        site_lat = math.radians(city.lat_deg)
        site_lon = math.radians(city.lon_deg)
        up = np.array((math.cos(site_lat) * math.cos(site_lon),
                       math.cos(site_lat) * math.sin(site_lon), math.sin(site_lat)))
        sightlines = xyz - earth_radius_km * up
        sin_elevation = (sightlines @ up) / np.linalg.norm(sightlines, axis=1)
        visible = np.flatnonzero(sin_elevation > elevation_limit)
        visibility[city_id] = visible.tolist()
        anchors[city_id] = (
            int(visible[np.argmax(sin_elevation[visible])]) if visible.size else None
        )
    uplink_bps = float(config["links"]["uplink"]["constant_bps"])
    downlink_bps = float(config["links"]["downlink"]["constant_bps"])
    if not multi_access_snapshot:
        for source_id in sorted({source for source, _ in pair_values}):
            sat = anchors[source_id]
            if sat is not None:
                links.append(Link(f"up:{source_id}", f"origin:{source_id}", str(sat), uplink_bps))
        destination_sats: set[int] = set()
        for target_id in sorted({target for _, target in pair_values}):
            for sat in visibility[target_id]:
                if sat not in destination_sats:
                    links.append(Link(f"down:{sat}", str(sat), f"down:{sat}", downlink_bps))
                    destination_sats.add(sat)
                links.append(Link(f"delivery:{sat}:{target_id}", f"down:{sat}", f"sink:{target_id}", downlink_bps))
    else:
        if flow_ingress_mode == "flow_sticky_geometry":
            for source_id in sorted({source for source, _ in pair_values}):
                visible_sats = visibility[source_id]
                if not visible_sats:
                    continue
                links.append(Link(
                    f"uplink_agg:{source_id}", f"origin:{source_id}",
                    f"uplink_tx:{source_id}", uplink_bps,
                ))
                for sat in visible_sats:
                    links.append(Link(
                        f"uplink_beam:{source_id}:{sat}",
                        f"uplink_tx:{source_id}", str(sat), uplink_bps,
                    ))
        else:
            for source_id in sorted({source for source, _ in pair_values}):
                sat = anchors[source_id]
                if sat is not None:
                    links.append(Link(
                        f"up:{source_id}", f"origin:{source_id}",
                        str(sat), uplink_bps,
                    ))
        if multi_egress_anycast:
            destination_sats = set()
            for target_id in sorted({target for _, target in pair_values}):
                for sat in visibility[target_id]:
                    if sat not in destination_sats:
                        links.append(Link(
                            f"downlink_agg:{sat}", str(sat),
                            f"downlink_tx:{sat}", downlink_bps,
                        ))
                        destination_sats.add(sat)
                    links.append(Link(
                        f"downlink:{sat}:{target_id}",
                        f"downlink_tx:{sat}", f"sink:{target_id}",
                        downlink_bps,
                    ))
        else:
            destination_sats = set()
            for target_id in sorted({target for _, target in pair_values}):
                for sat in visibility[target_id]:
                    if sat not in destination_sats:
                        links.append(Link(
                            f"down:{sat}", str(sat), f"down:{sat}",
                            downlink_bps,
                        ))
                        destination_sats.add(sat)
                    links.append(Link(
                        f"delivery:{sat}:{target_id}", f"down:{sat}",
                        f"sink:{target_id}", downlink_bps,
                    ))
    # The nominal magnitude cancels in the fixed-mix MLU calculation. Its
    # OD proportions must match the same one-second offered-traffic bin.
    traffic_midpoint_s = math.floor(snapshot_s) + 0.5
    weights = _corridor_weights(
        _CITY_BY_ID, pair_values, gravity_alpha,
        utc_start_hour * 3600.0 + traffic_midpoint_s if use_tide else None,
    )
    weight_sum = sum(weights)
    total_bps = uplink_bps * len(pair_values)
    commodities = [
        Commodity(f"{source}->{target}", f"origin:{source}", f"sink:{target}",
                  total_bps * weight / weight_sum)
        for (source, target), weight in zip(pair_values, weights, strict=True)
    ]
    metadata = {
        "name": name,
        "scale": scale,
        "seed": seed,
        "satellites": runtime.satellites,
        "planes": runtime.planes,
        "pairs": [list(pair) for pair in pair_values],
        "isl_mbps": float(config["links"]["isl"]["constant_bps"]) / 1.0e6,
        "access_mbps": uplink_bps / 1.0e6,
        "snapshot_epoch_s": snapshot_s,
        "demand_utc_start_hour": utc_start_hour,
        "gravity_alpha": gravity_alpha,
        "use_tide": use_tide,
        "demand_bin_midpoint_s": traffic_midpoint_s,
        "offered_share_by_od": {
            f"{source}->{target}": weight / weight_sum
            for (source, target), weight in zip(pair_values, weights, strict=True)
        },
        "uplink_anchor_by_city": anchors,
        "visible_satellites_by_city": visibility,
        "semantics": "geometry-feasible snapshot, shared GSL capacities, and bounded simple paths",
    }
    return CapacitySnapshot(tuple(links), tuple(commodities), metadata)


def _pair_ids(
    pairs: Sequence[Sequence[str]],
    *,
    cities: Mapping[str, City] | None = None,
) -> tuple[tuple[str, str], ...]:
    city_lookup = _CITY_BY_ID if cities is None else cities
    normalized: list[tuple[str, str]] = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ScenarioError(f"pair {index} must contain exactly two city ids")
        source, target = str(pair[0]), str(pair[1])
        if source not in city_lookup or target not in city_lookup:
            raise ScenarioError(f"pair {index} references an unknown built-in city")
        if source == target:
            raise ScenarioError(f"pair {index} is a self flow")
        normalized.append((source, target))
    if not normalized:
        raise ScenarioError("at least one city pair is required")
    return tuple(normalized)


def _city_index(cities: Sequence[City]) -> dict[str, int]:
    return {city.id: index for index, city in enumerate(cities)}


def _tide(city: City, utc_s: float) -> float:
    local_hour = ((utc_s / 3600.0 + city.utc_offset_h) % 24.0)
    return 0.20 + 0.80 * max(0.0, math.cos(2.0 * math.pi * (local_hour - 14.0) / 24.0))


def _corridor_weights(
    city_by_id: Mapping[str, City], pairs: Sequence[tuple[str, str]],
    gravity_alpha: float, tide_time_s: float | None,
) -> list[float]:
    weights = []
    for source, target in pairs:
        origin, destination = city_by_id[source], city_by_id[target]
        weight = (origin.population_millions * destination.population_millions) ** gravity_alpha
        if tide_time_s is not None:
            weight *= _tide(origin, tide_time_s) * _tide(destination, tide_time_s)
        weights.append(weight)
    return weights


def _corridor_subflow_layout(
    *,
    cities: Sequence[City],
    pairs: Sequence[tuple[str, str]],
    total_mbps: float,
    duration_s: float,
    gravity_alpha: float = 1.0,
    use_tide: bool = True,
    utc_start_s: float = 0.0,
    surge: tuple[float, float, float] | None = None,
    flows_per_pair: int = 1,
    max_subflow_mbps: float | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    total_mbps = _finite_real(total_mbps, path="total_mbps", minimum=0.0)
    if total_mbps <= 0.0:
        raise ScenarioError("total_mbps must be > 0")
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    if duration_s <= 0.0:
        raise ScenarioError("duration_s must be > 0")
    gravity_alpha = _finite_real(gravity_alpha, path="gravity_alpha", minimum=0.0)
    _concrete_bool(use_tide, path="use_tide")
    flows_per_pair = _positive_int(flows_per_pair, path="flows_per_pair")
    if not pairs:
        raise ScenarioError("at least one corridor pair is required")
    city_by_id = {city.id: city for city in cities}
    missing = [city_id for pair in pairs for city_id in pair if city_id not in city_by_id]
    if missing:
        raise ScenarioError(f"traffic pairs reference cities absent from bundle: {missing}")
    if max_subflow_mbps is None:
        pair_subflows = [flows_per_pair] * len(pairs)
    else:
        max_subflow_mbps = _finite_real(
            max_subflow_mbps, path="max_subflow_mbps", minimum=0.0
        )
        if max_subflow_mbps <= 0.0:
            raise ScenarioError("max_subflow_mbps must be > 0")
        edges = [*range(math.ceil(duration_s)), duration_s]
        if surge is not None:
            edges = sorted(set(edges).union(surge[:2]))
        total_bps = total_mbps * 1_000_000.0
        peak_bps = [0.0] * len(pairs)
        for bin_start, bin_end in zip(edges, edges[1:]):
            midpoint = (bin_start + bin_end) * 0.5
            scale = (
                surge[2]
                if surge is not None and surge[0] <= bin_start < surge[1]
                else 1.0
            )
            weights = _corridor_weights(
                city_by_id,
                pairs,
                gravity_alpha,
                utc_start_s + midpoint if use_tide else None,
            )
            weight_sum = sum(weights)
            if weight_sum <= 0:
                raise ScenarioError("gravity/tide weights sum to zero")
            for pair_index, weight in enumerate(weights):
                rate_bps = total_bps * scale * weight / weight_sum
                if rate_bps > peak_bps[pair_index]:
                    peak_bps[pair_index] = rate_bps
        pair_subflows = [
            max(
                flows_per_pair,
                math.ceil((peak / 1_000_000.0) / max_subflow_mbps),
            )
            for peak in peak_bps
        ]
    relative_offsets: list[int] = []
    offset = 0
    for count in pair_subflows:
        relative_offsets.append(offset)
        offset += count
    return tuple(pair_subflows), tuple(relative_offsets)


@stage("corridor_traffic")
def _corridor_arrivals(
    *,
    cities: Sequence[City],
    pairs: Sequence[tuple[str, str]],
    total_mbps: float,
    duration_s: float,
    packet_bits: int,
    rng: np.random.Generator,
    gravity_alpha: float = 1.0,
    use_tide: bool = True,
    utc_start_s: float = 0.0,
    surge: tuple[float, float, float] | None = None,
    flow_id_offset: int = 0,
    flows_per_pair: int = 1,
    flow_assignment: str = "round_robin",
    flow_rng: np.random.Generator | None = None,
    max_subflow_mbps: float | None = None,
) -> tuple[Arrival, ...]:
    total_mbps = _finite_real(total_mbps, path="total_mbps", minimum=0.0)
    if total_mbps <= 0.0:
        raise ScenarioError("total_mbps must be > 0")
    gravity_alpha = _finite_real(gravity_alpha, path="gravity_alpha", minimum=0.0)
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    if duration_s <= 0.0:
        raise ScenarioError("duration_s must be > 0")
    packet_bits = _positive_int(packet_bits, path="packet_bits")
    flows_per_pair = _positive_int(flows_per_pair, path="flows_per_pair")
    flow_assignment = _flow_assignment_mode(flow_assignment)
    _concrete_bool(use_tide, path="use_tide")
    if not pairs:
        raise ScenarioError("at least one corridor pair is required")
    if flow_id_offset + len(pairs) * flows_per_pair > 2**32:
        raise ScenarioError("flows_per_pair exceeds the native flow-id range")
    indexes = _city_index(cities)
    missing = [city_id for pair in pairs for city_id in pair if city_id not in indexes]
    if missing:
        raise ScenarioError(f"traffic pairs reference cities absent from bundle: {missing}")
    city_by_id = {city.id: city for city in cities}
    pair_subflows: tuple[int, ...] | None = None
    relative_offsets: tuple[int, ...] | None = None
    if max_subflow_mbps is not None:
        pair_subflows, relative_offsets = _corridor_subflow_layout(
            cities=cities,
            pairs=pairs,
            total_mbps=total_mbps,
            duration_s=duration_s,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=utc_start_s,
            surge=surge,
            flows_per_pair=flows_per_pair,
            max_subflow_mbps=max_subflow_mbps,
        )
        if flow_id_offset + sum(pair_subflows) >= 2**32:
            raise ScenarioError(
                "max_subflow_mbps exceeds the native flow-id range"
            )
    flows: list[Arrival] = []
    edges = [*range(math.ceil(duration_s)), duration_s]
    if surge is not None:
        # Split the one-second bins at each change in the offered rate.
        edges = sorted(set(edges).union(surge[:2]))
    total_bps = total_mbps * 1_000_000
    for bin_start, bin_end in zip(edges, edges[1:]):
        midpoint = (bin_start + bin_end) * 0.5
        scale = surge[2] if surge is not None and surge[0] <= bin_start < surge[1] else 1.0
        weights = _corridor_weights(
            city_by_id, pairs, gravity_alpha, utc_start_s + midpoint if use_tide else None,
        )
        weight_sum = sum(weights)
        if weight_sum <= 0:
            raise ScenarioError("gravity/tide weights sum to zero")
        for pair_index, ((source_id, target_id), weight) in enumerate(zip(pairs, weights, strict=True)):
            flow_bps = total_bps * scale * weight / weight_sum
            expected = flow_bps * (bin_end - bin_start) / packet_bits
            count = int(rng.poisson(expected))
            if count == 0:
                continue
            offsets = rng.random(count) * (bin_end - bin_start)
            for offset in offsets:
                emit = bin_start + float(offset)
                if emit >= duration_s:
                    continue
                flows.append(
                    Arrival(
                        emit_time_s=emit,
                        src_cell=indexes[source_id],
                        dst_cell=indexes[target_id],
                        bits=packet_bits,
                        flow_id=flow_id_offset + pair_index,
                    )
                )
    flows.sort(key=lambda row: (row.emit_time_s, row.flow_id, row.src_cell, row.dst_cell))
    if max_subflow_mbps is not None:
        assert pair_subflows is not None and relative_offsets is not None
        absolute_offsets = [flow_id_offset + offset for offset in relative_offsets]
        if flow_assignment == "independent_poisson":
            if flow_rng is None:
                flow_rng = np.random.default_rng(0)
            reassigned: list[Arrival] = []
            for row in flows:
                pair_index = row.flow_id - flow_id_offset
                subflow = int(flow_rng.integers(0, pair_subflows[pair_index]))
                flow_id = absolute_offsets[pair_index] + subflow
                reassigned.append(replace(row, flow_id=flow_id))
            flows = reassigned
        else:
            pair_counts = [0] * len(pairs)
            reassigned = []
            for row in flows:
                pair_index = row.flow_id - flow_id_offset
                count = pair_subflows[pair_index]
                flow_id = absolute_offsets[pair_index] + (
                    pair_counts[pair_index] % count
                )
                reassigned.append(replace(row, flow_id=flow_id))
                pair_counts[pair_index] += 1
            flows = reassigned
    elif flows_per_pair > 1:
        if flow_assignment == "independent_poisson":
            if flow_rng is None:
                flow_rng = np.random.default_rng(0)
            reassigned: list[Arrival] = []
            for row in flows:
                pair_index = row.flow_id - flow_id_offset
                subflow = int(flow_rng.integers(0, flows_per_pair))
                flow_id = (
                    flow_id_offset
                    + pair_index * flows_per_pair
                    + subflow
                )
                reassigned.append(replace(row, flow_id=flow_id))
            flows = reassigned
        else:
            pair_counts = [0] * len(pairs)
            reassigned = []
            for row in flows:
                pair_index = row.flow_id - flow_id_offset
                flow_id = (
                    flow_id_offset
                    + pair_index * flows_per_pair
                    + (pair_counts[pair_index] % flows_per_pair)
                )
                reassigned.append(replace(row, flow_id=flow_id))
                pair_counts[pair_index] += 1
            flows = reassigned
    return tuple(flows)


def _pareto_on_off(
    rng: np.random.Generator,
    *,
    duration_s: float,
    alpha: float,
    mean_s: float,
) -> tuple[tuple[float, float], ...]:
    if alpha <= 1 or not math.isfinite(alpha):
        raise ScenarioError("Pareto alpha must be finite and > 1")
    if mean_s <= 0 or not math.isfinite(mean_s):
        raise ScenarioError("Pareto mean must be finite and > 0")
    x_min = mean_s * (alpha - 1.0) / alpha
    intervals: list[tuple[float, float]] = []
    now = 0.0
    while now < duration_s:
        on_duration = min(duration_s - now, x_min * (1.0 + float(rng.pareto(alpha))))
        on_end = now + on_duration
        intervals.append((now, on_end))
        off_duration = x_min * (1.0 + float(rng.pareto(alpha)))
        now = on_end + off_duration
    return tuple(intervals)


@stage("microburst_traffic")
def _microburst_arrivals(
    *,
    cities: Sequence[City],
    pairs: Sequence[tuple[str, str]],
    duration_s: float,
    packet_bits: int,
    seed: int,
    flow_count: int,
    elephant_fraction: float,
    elephant_total_mbps: float,
    mice_peak_mbps: float,
    pareto_alpha: float,
    mean_on_s: float,
    max_subflow_mbps: float | None = None,
) -> tuple[Arrival, ...]:
    if type(flow_count) is not int or flow_count < 2:
        raise ScenarioError("flow_count must be an integer >= 2")
    if flow_count % 5 != 0:
        raise ScenarioError("S2 flow_count must be divisible by 5 to preserve the exact 20/80 contract")
    if elephant_fraction != 0.20:
        raise ScenarioError("S2 elephant_fraction must remain 0.20")
    elephant_count = flow_count // 5
    mice_count = flow_count - elephant_count
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    if duration_s <= 0.0:
        raise ScenarioError("duration_s must be > 0")
    packet_bits = _positive_int(packet_bits, path="packet_bits")
    elephant_total_mbps = _finite_real(
        elephant_total_mbps, path="elephant_total_mbps", minimum=0.0
    )
    mice_peak_mbps = _finite_real(mice_peak_mbps, path="mice_peak_mbps", minimum=0.0)
    if elephant_total_mbps <= 0.0 or mice_peak_mbps <= 0.0:
        raise ScenarioError("S2 elephant_total_mbps and mice_peak_mbps must be > 0")
    if not pairs:
        raise ScenarioError("S2 requires at least one traffic pair")
    elephant_split = 1
    mice_split = 1
    if max_subflow_mbps is not None:
        max_subflow_mbps = _finite_real(
            max_subflow_mbps, path="max_subflow_mbps", minimum=0.0
        )
        if max_subflow_mbps <= 0.0:
            raise ScenarioError("max_subflow_mbps must be > 0")
        elephant_split = max(
            1,
            int(math.ceil((elephant_total_mbps / elephant_count) / max_subflow_mbps)),
        )
        mice_split = max(1, int(math.ceil(mice_peak_mbps / max_subflow_mbps)))
    total_elephants = elephant_count * elephant_split
    total_mice = mice_count * mice_split
    if total_elephants + total_mice > 2**32:
        raise ScenarioError("S2 max_subflow_mbps exceeds the native flow-id range")
    indexes = _city_index(cities)
    rng = _rng(seed, "S2_microburst_aqm", "traffic")
    arrivals: list[Arrival] = []
    elephant_bps = elephant_total_mbps * 1_000_000 / total_elephants
    elephant_pps = elephant_bps / packet_bits
    for flow in range(elephant_count):
        source_id, target_id = pairs[flow % len(pairs)]
        bins = max(1, int(math.ceil(duration_s)))
        for sub in range(elephant_split):
            flow_id = flow * elephant_split + sub
            for bin_index in range(bins):
                start = float(bin_index)
                end = min(duration_s, start + 1.0)
                if end <= start:
                    continue
                count = int(rng.poisson(elephant_pps * (end - start)))
                for offset in rng.random(count) * (end - start):
                    arrivals.append(
                        Arrival(
                            emit_time_s=start + float(offset),
                            src_cell=indexes[source_id],
                            dst_cell=indexes[target_id],
                            bits=packet_bits,
                            flow_id=flow_id,
                        )
                    )
    mouse_bps = mice_peak_mbps * 1_000_000 / mice_split
    mouse_pps = mouse_bps / packet_bits
    for mouse_index in range(mice_count):
        base_pair = elephant_count + mouse_index
        source_id, target_id = pairs[base_pair % len(pairs)]
        for sub in range(mice_split):
            flow_id = total_elephants + mouse_index * mice_split + sub
            intervals = _pareto_on_off(
                rng,
                duration_s=duration_s,
                alpha=pareto_alpha,
                mean_s=mean_on_s,
            )
            for on_start, on_end in intervals:
                expected = mouse_pps * (on_end - on_start)
                count = int(rng.poisson(expected))
                for offset in rng.random(count) * (on_end - on_start):
                    arrivals.append(
                        Arrival(
                            emit_time_s=on_start + float(offset),
                            src_cell=indexes[source_id],
                            dst_cell=indexes[target_id],
                            bits=packet_bits,
                            flow_id=flow_id,
                        )
                    )
    arrivals.sort(key=lambda row: (row.emit_time_s, row.flow_id, row.src_cell, row.dst_cell))
    return tuple(arrivals)


def _bundle(
    *,
    name: str,
    runtime: _SpaceRuntime,
    seed: int,
    config: dict[str, Any],
    cities: Sequence[City],
    arrivals: Sequence[Arrival],
    outages: Sequence[Outage] = (),
    api: Any,
    variants: Sequence[ScenarioBundle] = (),
    metadata: Mapping[str, Any] | None = None,
) -> ScenarioBundle:
    duration_s = float(config["duration_s"])
    packet_bits = 1
    if arrivals:
        packet_bits = arrivals[0].bits
    _validate_common(
        name=name,
        scale=runtime.scale,
        seed=seed,
        duration_s=duration_s,
        packet_bits=packet_bits,
        api=api,
        config=config,
        cities=cities,
        arrivals=arrivals,
        outages=outages,
        satellites=runtime.satellites,
    )
    bundle_metadata = dict(metadata or {})
    bundle_metadata.setdefault("scale_satellites", runtime.satellites)
    bundle_metadata.setdefault("offered_packet_count", len(arrivals))
    bundle_metadata.setdefault("seed", seed)
    if runtime.scale == "tier2p5_kuiper1156":
        bundle_metadata.setdefault("phasing_f", 1)
    if runtime.ephemeris is not None:
        bundle_metadata.setdefault("external_ephemeris", True)
    if runtime.topology is not None:
        bundle_metadata.setdefault(
            "external_topology_requirement",
            "TopologyData.to_native supplies verified reciprocal N/S/E/W slots",
        )
    return ScenarioBundle(
        name=name,
        scale=runtime.scale,
        seed=seed,
        config=copy.deepcopy(config),
        cities=tuple(cities),
        arrivals=tuple(arrivals),
        outages=tuple(outages),
        ephemeris=runtime.ephemeris,
        topology=runtime.topology,
        variants=tuple(variants),
        metadata=bundle_metadata,
    )


_DEFAULT_TRANSATLANTIC = (
    ("new-york", "london"),
    ("new-york", "paris"),
    ("chicago", "london"),
    ("sao-paulo", "london"),
)
_DEFAULT_TRANSPACIFIC = (
    ("los-angeles", "tokyo"),
    ("san-francisco", "shanghai"),
    ("los-angeles", "beijing"),
    ("san-francisco", "tokyo"),
    ("los-angeles", "seoul"),
    ("san-francisco", "shenzhen"),
)
_DEFAULT_MICRO_PAIRS = (
    ("new-york", "chicago"),
    ("london", "paris"),
    ("shanghai", "hangzhou"),
    ("tokyo", "osaka"),
    ("sao-paulo", "rio-de-janeiro"),
    ("delhi", "mumbai"),
    ("shenzhen", "hong-kong"),
    ("los-angeles", "san-francisco"),
)
_DEFAULT_SYMMETRIC_PAIRS = (
    ("new-york", "london"),
    ("los-angeles", "tokyo"),
    ("shanghai", "singapore"),
    ("mumbai", "cairo"),
    ("sao-paulo", "lagos"),
    ("beijing", "moscow"),
)
_DEFAULT_LONG_HAUL = (
    ("new-york", "london"),
    ("los-angeles", "tokyo"),
    ("san-francisco", "shanghai"),
    ("sao-paulo", "paris"),
    ("mumbai", "london"),
    ("lagos", "london"),
    ("singapore", "san-francisco"),
    ("cairo", "paris"),
)
_TRANSPOLAR_PAIRS = (
    ("anchorage", "helsinki"),
    ("anchorage", "oslo"),
    ("anchorage", "reykjavik"),
    ("reykjavik", "tokyo"),
    ("reykjavik", "seoul"),
    ("oslo", "tokyo"),
    ("helsinki", "tokyo"),
    ("new-york", "tokyo"),
    ("london", "tokyo"),
    ("moscow", "tokyo"),
)


def _build_s1(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 30.0,
    load_mbps: float = 240.0,
    packet_bits: int = 12000,
    routing: str = "shortest_delay",
    corridor_pairs: Sequence[Sequence[str]] | None = None,
    cities_csv: str | Path | None = None,
    gravity_alpha: float = 1.0,
    use_tide: bool = True,
    utc_start_hour: float = 14.0,
    warmup_s: float = 0.0,
    isl_mbps: float = 100.0,
    access_mbps: float = 300.0,
    control_vis_k: int = 2,
    flows_per_pair: int = 1,
    flows_per_corridor: int = 1,
    packets_per_flowlet: int = 1,
    flow_assignment: str = "round_robin",
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    isl_mbps = _finite_real(isl_mbps, path="isl_mbps", minimum=50.0, maximum=1000.0)
    access_mbps = _finite_real(access_mbps, path="access_mbps", minimum=20.0, maximum=1000.0)
    utc_start_hour = _finite_real(
        utc_start_hour, path="utc_start_hour", minimum=0.0, maximum=24.0
    )
    if utc_start_hour >= 24.0:
        raise ScenarioError("utc_start_hour must be in [0,24)")
    cities = load_cities_csv(cities_csv) if cities_csv is not None else TOP_50_CITIES
    pairs = _pair_ids(
        (_DEFAULT_TRANSATLANTIC + _DEFAULT_TRANSPACIFIC)
        if corridor_pairs is None
        else corridor_pairs
    )
    flows_per_pair = _positive_int(flows_per_pair, path="flows_per_pair")
    flows_per_corridor = _positive_int(flows_per_corridor, path="flows_per_corridor")
    packets_per_flowlet = _positive_int(packets_per_flowlet, path="packets_per_flowlet")
    flow_assignment = _flow_assignment_mode(flow_assignment)
    if flow_assignment == "independent_poisson" and packets_per_flowlet > 1:
        raise ScenarioError(
            "packets_per_flowlet > 1 is only valid with flow_assignment='round_robin'"
        )
    if flows_per_pair != 1 and flows_per_corridor != 1 and flows_per_pair != flows_per_corridor:
        raise ScenarioError("specify at most one of flows_per_pair and flows_per_corridor")
    effective_flows = flows_per_pair if flows_per_corridor == 1 else flows_per_corridor
    if len(pairs) * effective_flows > 2**32:
        raise ScenarioError("flows_per_corridor exceeds the native flow-id range")
    _concrete_bool(use_tide, path="use_tide")
    config = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        warmup_s=warmup_s,
        control_vis_k=control_vis_k,
    )
    rng = _rng(seed, "S1_gravity_corridor", "traffic")
    if max_subflow_mbps is None:
        arrivals = _corridor_arrivals(
            cities=cities,
            pairs=pairs,
            total_mbps=load_mbps,
            duration_s=duration_s,
            packet_bits=packet_bits,
            rng=rng,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=utc_start_hour * 3600.0,
            flow_assignment=flow_assignment,
        )
    else:
        arrivals = _corridor_arrivals(
            cities=cities,
            pairs=pairs,
            total_mbps=load_mbps,
            duration_s=duration_s,
            packet_bits=packet_bits,
            rng=rng,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=utc_start_hour * 3600.0,
            flows_per_pair=effective_flows,
            flow_assignment=flow_assignment,
            flow_rng=_rng(seed, "S1_gravity_corridor", "flow_assignment"),
            max_subflow_mbps=max_subflow_mbps,
        )
    if max_subflow_mbps is None and effective_flows > 1:
        flow_arrivals = []
        if flow_assignment == "independent_poisson":
            flow_rng = _rng(seed, "S1_gravity_corridor", "flow_assignment")
            for arrival in arrivals:
                pair = arrival.flow_id
                subflow = int(flow_rng.integers(0, effective_flows))
                flow_id = pair * effective_flows + subflow
                flow_arrivals.append(replace(arrival, flow_id=flow_id))
        else:
            # Cycle bursts across independent flows without altering demand timing.
            packets_by_pair = [0] * len(pairs)
            for arrival in arrivals:
                pair = arrival.flow_id
                burst = packets_by_pair[pair] // packets_per_flowlet
                flow_id = pair * effective_flows + burst % effective_flows
                flow_arrivals.append(replace(arrival, flow_id=flow_id))
                packets_by_pair[pair] += 1
        arrivals = tuple(flow_arrivals)
    gate_v3 = {
        "single_corridor": len(pairs) == 1,
        "baseline_arms": [
            "shortest_delay",
            "shortest_propagation",
            "elb_transition_control",
            "brace_control",
            "ddv",
            "primal_cvar",
        ],
        "required_comparison": "filtered_delay_s and steady throughput",
        "same_trace_rule": (
            "Hold seed, city table, corridor pair, duration, packet bits and load fixed; "
            "vary only routing. Override isl_mbps/access_mbps/control_vis_k for a declared "
            "capacity or information-set comparison, never per arm from observed results."
        ),
        "access_ceiling_condition": load_mbps > access_mbps,
        "isl_ceiling_condition": load_mbps > isl_mbps,
        "isl_only_capacity_profile": {"isl_mbps": 100.0, "access_mbps": 200.0},
        "example_call": (
            'build_scenario("S1_gravity_corridor", scale="tier1_66", '
            'seed=7, duration_s=12.0, warmup_s=2.0, load_mbps=140.0, '
            'corridor_pairs=[("new-york", "london")])'
        ),
        "isl_only_example_call": (
            'build_scenario("S1_gravity_corridor", scale="tier1_66", '
            'seed=7, duration_s=12.0, warmup_s=2.0, load_mbps=140.0, '
            'corridor_pairs=[("new-york", "london")], isl_mbps=100.0, '
            'access_mbps=200.0, control_vis_k=2)'
        ),
    }
    capacity_profile = {
        "isl_mbps": float(isl_mbps),
        "access_mbps": float(access_mbps),
        "access_links": ["uplink", "downlink"],
    }
    return _bundle(
        name="S1_gravity_corridor",
        runtime=runtime,
        seed=seed,
        config=config,
        cities=cities,
        arrivals=arrivals,
        api=api,
        metadata={
            "city_count": len(cities),
            "city_table": "builtin_50_approx_v1" if cities_csv is None else str(cities_csv),
            "population_definition": "approximate scenario weights; not demographic claims",
            "coordinates": "WGS84 city-centre degrees",
            "gravity_alpha": gravity_alpha,
            "local_tide": "fixed UTC offset, peak 14:00 local" if use_tide else "disabled",
            "utc_start_hour": utc_start_hour,
            "corridor_pairs": [list(pair) for pair in pairs],
            "flows_per_corridor": effective_flows,
            "flow_assignment": flow_assignment,
            "packets_per_flowlet": packets_per_flowlet,
            "offered_load_mbps": load_mbps,
            "capacity_profile": capacity_profile,
            "control_vis_k": control_vis_k,
            "comparison_scope": (
                "single-corridor same-trace routing comparison; no result-driven "
                "seed or capacity selection"
            ),
            "gate_v3": gate_v3,
        },
    )


def _build_s2(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 12.0,
    warmup_s: float = 0.0,
    flow_count: int = 40,
    elephant_fraction: float = 0.20,
    elephant_total_mbps: float | None = None,
    mice_peak_mbps: float = 0.20,
    pareto_alpha: float = 1.20,
    mean_on_s: float = 0.200,
    packet_bits: int = 12000,
    isl_mbps: float = 100.0,
    access_mbps: float = 300.0,
    routing: str = "shortest_delay",
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    if elephant_fraction != 0.20:
        raise ScenarioError("S2 elephant_fraction must remain 0.20 per the scenario contract")
    if pareto_alpha != 1.20:
        raise ScenarioError("S2 pareto_alpha must remain 1.20 per the scenario contract")
    if mean_on_s != 0.200:
        raise ScenarioError("S2 mean_on_s must remain 0.200 per the scenario contract")
    isl_mbps = _finite_real(isl_mbps, path="isl_mbps", minimum=1.0, maximum=1000.0)
    if elephant_total_mbps is None:
        # The one-corridor baseline has a single 100 Mbps ISL cut at tier 1.
        # Maintain the same overload ratio when the experiment changes the rate.
        elephant_total_mbps = 1.15 * isl_mbps
    arrivals = _microburst_arrivals(
        cities=TOP_50_CITIES,
        pairs=(("new-york", "london"),),
        duration_s=duration_s,
        packet_bits=packet_bits,
        seed=seed,
        flow_count=flow_count,
        elephant_fraction=elephant_fraction,
        elephant_total_mbps=elephant_total_mbps,
        mice_peak_mbps=mice_peak_mbps,
        pareto_alpha=pareto_alpha,
        mean_on_s=mean_on_s,
        max_subflow_mbps=max_subflow_mbps,
    )
    base_elephants = flow_count // 5
    base_mice = flow_count - base_elephants
    if max_subflow_mbps is not None:
        elephant_split = max(
            1,
            int(math.ceil((elephant_total_mbps / base_elephants) / max_subflow_mbps)),
        )
        mice_split = max(1, int(math.ceil(mice_peak_mbps / max_subflow_mbps)))
    else:
        elephant_split = 1
        mice_split = 1
    elephant_count = base_elephants * elephant_split
    mice_count = base_mice * mice_split
    effective_flow_count = elephant_count + mice_count
    elephant_ids = list(range(elephant_count))
    mice_ids = list(range(elephant_count, effective_flow_count))
    drop_1x = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        buffer_mult=(1.0, 1.0, 1.0),
        drop_policy="drop_tail",
        attempt_isl_admission=True,
        ecn_fraction=0.0,
    )
    head_1x = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        buffer_mult=(1.0, 1.0, 1.0),
        drop_policy="head_drop",
        attempt_isl_admission=True,
        ecn_fraction=0.80,
    )
    drop_half = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        buffer_mult=(0.5, 0.5, 0.5),
        drop_policy="drop_tail",
        attempt_isl_admission=True,
        ecn_fraction=0.0,
    )
    head_half = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        buffer_mult=(0.5, 0.5, 0.5),
        drop_policy="head_drop",
        attempt_isl_admission=True,
        ecn_fraction=0.80,
    )
    drop_2x = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        buffer_mult=(2.0, 2.0, 2.0),
        drop_policy="drop_tail",
        attempt_isl_admission=True,
        ecn_fraction=0.0,
    )
    head_2x = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        buffer_mult=(2.0, 2.0, 2.0),
        drop_policy="head_drop",
        attempt_isl_admission=True,
        ecn_fraction=0.80,
    )
    head_1x_arm = _bundle(
        name="S2_microburst_aqm",
        runtime=runtime,
        seed=seed,
        config=head_1x,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        metadata={
            "arm": "head_drop_ecn_1x",
            "buffer_bdp_multiplier": 1.0,
            "drop_policy": "head_drop",
            "ecn_fraction_of_buffer": 0.80,
            "elephant_flow_ids": elephant_ids,
            "mice_flow_ids": mice_ids,
        },
    )
    drop_half_arm = _bundle(
        name="S2_microburst_aqm",
        runtime=runtime,
        seed=seed,
        config=drop_half,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        metadata={
            "arm": "drop_tail_0p5x",
            "buffer_bdp_multiplier": 0.5,
            "drop_policy": "drop_tail",
            "ecn_fraction_of_buffer": 0.0,
            "elephant_flow_ids": elephant_ids,
            "mice_flow_ids": mice_ids,
        },
    )
    head_half_arm = _bundle(
        name="S2_microburst_aqm",
        runtime=runtime,
        seed=seed,
        config=head_half,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        metadata={
            "arm": "head_drop_ecn_0p5x",
            "buffer_bdp_multiplier": 0.5,
            "drop_policy": "head_drop",
            "ecn_fraction_of_buffer": 0.80,
            "elephant_flow_ids": elephant_ids,
            "mice_flow_ids": mice_ids,
        },
    )
    drop_2x_arm = _bundle(
        name="S2_microburst_aqm",
        runtime=runtime,
        seed=seed,
        config=drop_2x,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        metadata={
            "arm": "drop_tail_2x",
            "buffer_bdp_multiplier": 2.0,
            "drop_policy": "drop_tail",
            "ecn_fraction_of_buffer": 0.0,
            "elephant_flow_ids": elephant_ids,
            "mice_flow_ids": mice_ids,
        },
    )
    head_2x_arm = _bundle(
        name="S2_microburst_aqm",
        runtime=runtime,
        seed=seed,
        config=head_2x,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        metadata={
            "arm": "head_drop_ecn_2x",
            "buffer_bdp_multiplier": 2.0,
            "drop_policy": "head_drop",
            "ecn_fraction_of_buffer": 0.80,
            "elephant_flow_ids": elephant_ids,
            "mice_flow_ids": mice_ids,
        },
    )
    return _bundle(
        name="S2_microburst_aqm",
        runtime=runtime,
        seed=seed,
        config=drop_1x,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        variants=(head_1x_arm, drop_half_arm, head_half_arm, drop_2x_arm, head_2x_arm),
        metadata={
            "arm": "drop_tail_1x",
            "arm_name": "drop_tail_1x",
            "arm_aliases": {
                "drop_tail": "drop_tail_1x",
                "head_drop_ecn": "head_drop_ecn_0p5x",
            },
            "buffer_bdp_multiplier": 1.0,
            "drop_policy": "drop_tail",
            "flow_count": effective_flow_count,
            "elephant_flows": elephant_count,
            "mice_flows": mice_count,
            "elephant_flow_ids": elephant_ids,
            "mice_flow_ids": mice_ids,
            "shared_bottleneck_corridor": ["new-york", "london"],
            "isl_mbps": isl_mbps,
            "access_mbps": access_mbps,
            "elephant_total_mbps": elephant_total_mbps,
            "mice_peak_mbps": mice_peak_mbps,
            "packet_bits": packet_bits,
            "elephant_fraction": elephant_fraction,
            "pareto_alpha": pareto_alpha,
            "pareto_mean_on_off_s": mean_on_s,
            "pair_scheme": "matched drop-tail and head-drop+ECN at 0.5x, 1x, and 2x BDP",
        },
    )


def _s3_pairs(hotspot_cells=None, gateway_cell="singapore"):
    if type(gateway_cell) is not str or gateway_cell not in _CITY_BY_ID:
        raise ScenarioError("S3 gateway_cell must be a known city id")
    if hotspot_cells is None:
        hotspots = ("jakarta", "manila", "hong-kong", "singapore")
    else:
        if isinstance(hotspot_cells, (str, bytes)):
            raise ScenarioError("S3 hotspot_cells must be a sequence of city ids")
        hotspots = tuple(hotspot_cells)
    if not hotspots:
        raise ScenarioError("S3 hotspot_cells must not be empty")
    for city_id in hotspots:
        if type(city_id) is not str or city_id not in _CITY_BY_ID:
            raise ScenarioError(f"S3 hotspot {city_id!r} is not a known city id")
    isl_pairs = tuple(
        (source, target)
        for source in hotspots
        for target in ("tokyo", "london", "los-angeles")
    )
    gateway_cells = tuple(dict.fromkeys((gateway_cell, "bangkok", "manila")))
    gsl_pairs = tuple(
        (source, target)
        for source in hotspots
        for target in gateway_cells
        if source != target
    )
    return hotspots, gateway_cells, isl_pairs, gsl_pairs


def _build_s3(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 15.0,
    warmup_s: float = 0.0,
    load_mbps: float = 60.0,
    surge_start_s: float | None = None,
    surge_end_s: float | None = None,
    surge_multiplier: float = 4.0,
    packet_bits: int = 12000,
    hotspot_cells: Sequence[str] | None = None,
    gateway_cell: str = "singapore",
    routing: str = "shortest_delay",
    bottleneck: str | None = None,
    paired_traffic: bool = False,
    control_vis_k: int = 2,
    isl_mbps: float | None = None,
    access_mbps: float | None = None,
    shared_gateway_rate_bps: float = 50_000_000.0,
    gravity_alpha: float = 1.0,
    utc_start_hour: float = 0.0,
    flows_per_pair: int = 1,
    flow_assignment: str = "round_robin",
    requested_arm: str | None = None,
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    if isl_mbps is not None:
        isl_mbps = _finite_real(isl_mbps, path="isl_mbps", minimum=1.0, maximum=1000.0)
    if access_mbps is not None:
        access_mbps = _finite_real(access_mbps, path="access_mbps", minimum=1.0, maximum=1000.0)
    shared_gateway_rate_bps = _finite_real(
        shared_gateway_rate_bps, path="shared_gateway_rate_bps", minimum=1.0
    )
    if bottleneck not in (None, "isl_only", "gsl_coupled"):
        raise ScenarioError("S3 bottleneck must be isl_only, gsl_coupled, or None for both arms")
    _concrete_bool(paired_traffic, path="paired_traffic")
    if requested_arm == "no_surge":
        surge_multiplier = _finite_real(
            surge_multiplier, path="surge_multiplier", minimum=1.0, maximum=5.0
        )
        surge_multiplier = 1.0
    else:
        surge_multiplier = _finite_real(
            surge_multiplier, path="surge_multiplier", minimum=3.0, maximum=5.0
        )
    gravity_alpha = _finite_real(gravity_alpha, path="gravity_alpha", minimum=0.0)
    if gravity_alpha <= 0.0:
        raise ScenarioError("gravity_alpha must be > 0")
    utc_start_hour = _finite_real(
        utc_start_hour, path="utc_start_hour", minimum=0.0, maximum=24.0
    )
    if utc_start_hour >= 24.0:
        raise ScenarioError("utc_start_hour must be in [0,24)")
    flows_per_pair = _positive_int(flows_per_pair, path="flows_per_pair")
    flow_assignment = _flow_assignment_mode(flow_assignment)
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    warmup_s = _finite_real(warmup_s, path="warmup_s", minimum=0.0)
    if not warmup_s < duration_s:
        raise ScenarioError("warmup_s must satisfy 0 <= warmup_s < duration_s")
    steady_window_s = duration_s - warmup_s
    if surge_start_s is None:
        surge_start_s = warmup_s + 0.20 * steady_window_s
    if surge_end_s is None:
        surge_end_s = warmup_s + 0.60 * steady_window_s
    surge_start_s = _finite_real(surge_start_s, path="surge_start_s", minimum=0.0)
    surge_end_s = _finite_real(surge_end_s, path="surge_end_s", minimum=0.0)
    if not 0 <= surge_start_s < surge_end_s <= duration_s:
        raise ScenarioError("S3 surge interval must lie within the scenario duration")
    hotspots, gateway_cells, isl_pairs, gsl_pairs = _s3_pairs(hotspot_cells, gateway_cell)

    def make_traffic(pairs, label):
        return _corridor_arrivals(
            cities=TOP_50_CITIES, pairs=pairs, total_mbps=load_mbps,
            duration_s=duration_s, packet_bits=packet_bits,
            rng=_rng(seed, "S3_regional_surge", label),
            gravity_alpha=gravity_alpha,
            utc_start_s=utc_start_hour * 3600.0,
            surge=(surge_start_s, surge_end_s, surge_multiplier),
            flows_per_pair=flows_per_pair,
            flow_assignment=flow_assignment,
            flow_rng=_rng(seed, "S3_regional_surge", f"{label}_flow"),
            max_subflow_mbps=max_subflow_mbps,
        )

    shared_arrivals = make_traffic(gsl_pairs, "paired_gateway_traffic") if paired_traffic else None

    common_metadata: dict[str, Any] = {
        "hotspot_cells": list(hotspots),
        "surge_start_s": surge_start_s,
        "surge_end_s": surge_end_s,
        "surge_multiplier": surge_multiplier,
        "surge_rate_ratio": (
            "steady 1x control (surge_multiplier=1.0)"
            if requested_arm == "no_surge"
            else "3x-5x multiplicative offered load during the declared interval"
        ),
        "control_vis_k": control_vis_k,
        "paired_traffic": paired_traffic,
    }

    def build_isl() -> ScenarioBundle:
        arm_isl_mbps = 50.0 if isl_mbps is None else isl_mbps
        arm_access_mbps = 250.0 if access_mbps is None else access_mbps
        arrivals = shared_arrivals if paired_traffic else make_traffic(isl_pairs, "isl_only")
        cfg = _base_config(
            runtime=runtime,
            seed=seed,
            duration_s=duration_s,
            api=api,
            routing=routing,
            warmup_s=warmup_s,
            isl_mbps=arm_isl_mbps,
            access_mbps=arm_access_mbps,
            attempt_isl_admission=True,
            control_vis_k=control_vis_k,
        )
        return _bundle(
            name="S3_regional_surge",
            runtime=runtime,
            seed=seed,
            config=cfg,
            cities=TOP_50_CITIES,
            arrivals=arrivals,
            api=api,
            metadata={
                "arm": "isl_only",
                "arm_name": "isl_only",
                "bottleneck": "isl_only",
                "bottleneck_semantics": "ISL target with no shared gateway",
                "isl_mbps": arm_isl_mbps,
                "access_mbps": arm_access_mbps,
                **common_metadata,
            },
        )

    def build_gsl() -> ScenarioBundle:
        arm_isl_mbps = 250.0 if isl_mbps is None else isl_mbps
        arm_access_mbps = 50.0 if access_mbps is None else access_mbps
        arrivals = shared_arrivals if paired_traffic else make_traffic(gsl_pairs, "gsl_coupled")
        cfg = _base_config(
            runtime=runtime,
            seed=seed,
            duration_s=duration_s,
            api=api,
            routing=routing,
            warmup_s=warmup_s,
            isl_mbps=arm_isl_mbps,
            access_mbps=arm_access_mbps,
            attempt_isl_admission=True,
            control_vis_k=control_vis_k,
        )
        cell_indices = {city.id: index for index, city in enumerate(TOP_50_CITIES)}
        gateway = {
            "destination_cells": [cell_indices[city] for city in gateway_cells],
            "rate_bps": int(shared_gateway_rate_bps),
            "buffer_bits": _bdp(api, int(shared_gateway_rate_bps), 0.020, 1.0),
        }
        cfg["access"]["shared_gateway"] = gateway
        return _bundle(
            name="S3_regional_surge",
            runtime=runtime,
            seed=seed,
            config=cfg,
            cities=TOP_50_CITIES,
            arrivals=arrivals,
            api=api,
            metadata={
                "arm": "gsl_coupled",
                "arm_name": "gsl_coupled",
                "bottleneck": "gsl_coupled",
                "gateway_cell": gateway_cell,
                "gateway_served_cells": list(gateway_cells),
                "shared_gateway_limit_implemented": True,
                "shared_gateway_limit_kind": "ground_egress_fifo_after_physical_downlinks",
                "shared_gateway_rate_bps": gateway["rate_bps"],
                "isl_mbps": arm_isl_mbps,
                "access_mbps": arm_access_mbps,
                "shared_gateway_buffer_bits": gateway["buffer_bits"],
                **common_metadata,
            },
        )

    if requested_arm == "no_surge":
        isl_bundle = build_isl()
        metadata = dict(isl_bundle.metadata)
        metadata["arm"] = "no_surge"
        metadata["arm_name"] = "no_surge"
        return _bundle(
            name=isl_bundle.name,
            runtime=runtime,
            seed=seed,
            config=isl_bundle.config,
            cities=isl_bundle.cities,
            arrivals=isl_bundle.arrivals,
            outages=isl_bundle.outages,
            api=api,
            metadata=metadata,
        )
    if bottleneck == "gsl_coupled":
        return build_gsl()
    isl_bundle = build_isl()
    if bottleneck == "isl_only":
        return isl_bundle
    gsl_bundle = build_gsl()
    return _bundle(
        name=isl_bundle.name,
        runtime=runtime,
        seed=seed,
        config=isl_bundle.config,
        cities=isl_bundle.cities,
        arrivals=isl_bundle.arrivals,
        outages=isl_bundle.outages,
        api=api,
        variants=(gsl_bundle,),
        metadata=dict(isl_bundle.metadata),
    )


def _build_s4(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 15.0,
    warmup_s: float = 0.0,
    load_mbps: float = 80.0,
    packet_bits: int = 12000,
    intervals_s: Sequence[float] | None = None,
    triggers: Sequence[str] = ("periodic", "threshold_voi"),
    routing: str = "elb_transition_control",
    isl_mbps: float = _DEFAULT_ISL_MBPS,
    access_mbps: float = _DEFAULT_ACCESS_MBPS,
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    if intervals_s is None:
        intervals_s = (
            (0.010, 0.050, 0.100, 0.250)
            if runtime.scale == "tier2_1584"
            else (0.002, 0.010, 0.050, 0.100, 0.250)
        )
    if isinstance(intervals_s, (str, bytes)) or not isinstance(intervals_s, Sequence):
        raise ScenarioError("S4 intervals_s must be an explicit numeric sequence")
    intervals = tuple(
        _finite_real(value, path=f"intervals_s[{index}]", minimum=0.0)
        for index, value in enumerate(intervals_s)
    )
    if not intervals or any(interval <= 0.0 for interval in intervals) or any(
        later <= earlier
        for earlier, later in zip(intervals, intervals[1:])
    ):
        raise ScenarioError("S4 intervals_s must be a strictly increasing positive sequence")
    interval_labels = tuple(f"{interval:g}" for interval in intervals)
    if len(set(interval_labels)) != len(intervals):
        # Keep the existing arm names when the compact format is unambiguous.
        interval_labels = tuple(str(interval) for interval in intervals)
    if not isinstance(triggers, Sequence) or isinstance(triggers, (str, bytes)):
        raise ScenarioError("S4 triggers must be a sequence")
    trigger_values = tuple(triggers)
    if not trigger_values or any(
        trigger not in ("periodic", "threshold_voi") for trigger in trigger_values
    ):
        raise ScenarioError("S4 triggers must contain periodic and/or threshold_voi")
    if len(set(trigger_values)) != len(trigger_values):
        raise ScenarioError("S4 triggers must not contain duplicates")
    arrivals = _corridor_arrivals(
        cities=TOP_50_CITIES,
        pairs=_DEFAULT_SYMMETRIC_PAIRS,
        total_mbps=load_mbps,
        duration_s=duration_s,
        packet_bits=packet_bits,
        rng=_rng(seed, "S4_aoi_oscillation", "traffic"),
        max_subflow_mbps=max_subflow_mbps,
    )
    default_config = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        control_interval_s=intervals[0],
        control_trigger=trigger_values[0],
        isl_mbps=isl_mbps,
        access_mbps=access_mbps,
    )
    variants: list[ScenarioBundle] = []
    for interval, label in zip(intervals, interval_labels, strict=True):
        for trigger in trigger_values:
            if interval == intervals[0] and trigger == trigger_values[0]:
                continue
            cfg = _base_config(
                runtime=runtime,
                seed=seed,
                duration_s=duration_s,
                api=api,
                routing=routing,
                warmup_s=warmup_s,
                control_interval_s=interval,
                control_trigger=trigger,
                isl_mbps=isl_mbps,
                access_mbps=access_mbps,
            )
            variants.append(
                _bundle(
                    name="S4_aoi_oscillation",
                    runtime=runtime,
                    seed=seed,
                    config=cfg,
                    cities=TOP_50_CITIES,
                    arrivals=arrivals,
                    api=api,
                    metadata={"arm": f"{trigger}:{label}s", "interval_s": interval, "trigger": trigger},
                )
            )
    return _bundle(
        name="S4_aoi_oscillation",
        runtime=runtime,
        seed=seed,
        config=default_config,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        variants=tuple(variants),
        metadata={
            "arm": f"{trigger_values[0]}:{interval_labels[0]}s",
            "interval_s": intervals[0],
            "trigger": trigger_values[0],
            "scan_intervals_s": list(intervals),
            "scan_triggers": list(trigger_values),
            "metrics": ["bottleneck_queue_variance", "route_switch_jitter_rate"],
            "symmetric_pairs": [list(pair) for pair in _DEFAULT_SYMMETRIC_PAIRS],
        },
    )


_S5_POLAR_INCLINATION_DEG = 87.0


def _sampled_max_abs_latitude(runtime: _SpaceRuntime, config: Mapping[str, Any]) -> float:
    radius_km = 6371.0 + runtime.altitude_km
    period_s = 2.0 * math.pi * math.sqrt(radius_km**3 / 398600.4418)
    samples = [_subpoints_at(runtime, config, period_s * index / 64.0) for index in range(65)]
    return max(abs(latitude) for subpoints in samples for latitude, _ in subpoints)


def _build_s5(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 20.0,
    warmup_s: float = 0.0,
    load_mbps: float = 100.0,
    packet_bits: int = 12000,
    isl_mbps: float = _DEFAULT_ISL_MBPS,
    access_mbps: float = _DEFAULT_ACCESS_MBPS,
    sync_handover_interval_s: float = 15.0,
    handover_blackout_s: float = 0.080,
    polar_lat_threshold_deg: float = 70.0,
    routing: str = "shortest_delay",
    control_vis_k: int = 2,
    planes: int | None = None,
    inclination_deg: float = _S5_POLAR_INCLINATION_DEG,
    corridor_pairs: Sequence[Sequence[str]] | None = None,
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    sync_handover_interval_s = _finite_real(
        sync_handover_interval_s, path="sync_handover_interval_s", minimum=0.0
    )
    handover_blackout_s = _finite_real(
        handover_blackout_s, path="handover_blackout_s", minimum=0.0
    )
    polar_lat_threshold_deg = _finite_real(
        polar_lat_threshold_deg,
        path="polar_lat_threshold_deg",
        minimum=0.0,
        maximum=90.0,
    )
    inclination_deg = _finite_real(
        inclination_deg, path="inclination_deg", minimum=0.0, maximum=180.0
    )
    if runtime.scale == "tier3_tle":
        raise ScenarioError(
            "S5 grid_4isl versus brick_3isl is refused for tier3_tle: both arms "
            "would reuse one external TopologyData, producing a false topology contrast"
        )
    s5_planes = runtime.planes if planes is None else planes
    if type(s5_planes) is not int or s5_planes < 2 or s5_planes % 2 != 0:
        raise ScenarioError("S5 planes must be an even integer >= 2")
    if runtime.satellites % s5_planes != 0:
        raise ScenarioError("S5 satellites must be divisible by planes")
    pairs = _pair_ids(_DEFAULT_LONG_HAUL if corridor_pairs is None else corridor_pairs)
    s5_runtime = _SpaceRuntime(
        scale=runtime.scale,
        satellites=runtime.satellites,
        planes=s5_planes,
        altitude_km=runtime.altitude_km,
        inclination_deg=inclination_deg,
        ephemeris=None,
        topology=None,
        ephemeris_topology_mode=runtime.ephemeris_topology_mode,
        min_isl_clearance_km=runtime.min_isl_clearance_km,
    )
    arrivals = _corridor_arrivals(
        cities=TOP_50_CITIES,
        pairs=pairs,
        total_mbps=load_mbps,
        duration_s=duration_s,
        packet_bits=packet_bits,
        rng=_rng(seed, "S5_reconfig_3isl", "traffic"),
        max_subflow_mbps=max_subflow_mbps,
    )
    grid = _base_config(
        runtime=s5_runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        topology_kind="grid_4isl",
        sync_handover_interval_s=sync_handover_interval_s,
        handover_blackout_s=handover_blackout_s,
        polar_lat_threshold_deg=polar_lat_threshold_deg,
        control_vis_k=control_vis_k,
        isl_mbps=isl_mbps,
        access_mbps=access_mbps,
    )
    max_abs_latitude_deg = _sampled_max_abs_latitude(s5_runtime, grid)
    if max_abs_latitude_deg < polar_lat_threshold_deg:
        raise ScenarioError(
            "S5 polar threshold is unreachable: "
            f"max sampled |latitude|={max_abs_latitude_deg:.6f} < "
            f"threshold={polar_lat_threshold_deg:.6f}"
        )
    brick = _base_config(
        runtime=s5_runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        topology_kind="brick_3isl",
        sync_handover_interval_s=sync_handover_interval_s,
        handover_blackout_s=handover_blackout_s,
        polar_lat_threshold_deg=polar_lat_threshold_deg,
        control_vis_k=control_vis_k,
        isl_mbps=isl_mbps,
        access_mbps=access_mbps,
    )
    common_metadata: dict[str, Any] = {
        "corridor_pairs": [list(pair) for pair in pairs],
        "shell_inclination_deg": inclination_deg,
        "planes": s5_planes,
        "satellites_per_plane": runtime.satellites // s5_planes,
        "max_reachable_abs_latitude_deg": max_abs_latitude_deg,
        "polar_policy_reachable": True,
        "polar_gate_kind": "S5 explicit 87-degree polar-capable Walker shell",
        "sync_handover_interval_s": sync_handover_interval_s,
        "handover_blackout_s": handover_blackout_s,
        "polar_lat_threshold_deg": polar_lat_threshold_deg,
        "control_vis_k": control_vis_k,
        "scheduled_sync_ticks": (
            int(math.floor(float(duration_s) / sync_handover_interval_s))
            if sync_handover_interval_s > 0.0 else 0
        ),
        "native_evidence_scope": {
            "sync_tick_config_present": True,
            "blackout_config_present": True,
            "native_summary_event_increase_required": True,
            "exact_access_peer_verified": False,
            "per_packet_blackout_impact_verified": False,
            "limitation": (
                "The current public native summary exposes total events and packet outcomes "
                "but not access-change count, selected access-peer identity, cell blackout "
                "intervals, or per-packet blackout exposure. Tests therefore verify the "
                "15 s/80 ms configuration and a native event-count effect, not exact cell "
                "peer transitions or packet-level blackout impact."
            ),
        },
    }
    brick_arm = _bundle(
        name="S5_reconfig_3isl",
        runtime=s5_runtime,
        seed=seed,
        config=brick,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        metadata={
            "arm": "brick_3isl",
            "topology_kind": "brick_3isl",
            **common_metadata,
        },
    )
    return _bundle(
        name="S5_reconfig_3isl",
        runtime=s5_runtime,
        seed=seed,
        config=grid,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        variants=(brick_arm,),
        metadata={
            "arm": "grid_4isl",
            "arm_name": "grid_4isl",
            "topology_pair": ["grid_4isl", "brick_3isl"],
            **common_metadata,
        },
    )




def _unit_vector(lat_deg: float, lon_deg: float) -> np.ndarray:
    latitude = math.radians(lat_deg)
    longitude = math.radians(lon_deg)
    return np.asarray(
        [
            math.cos(latitude) * math.cos(longitude),
            math.cos(latitude) * math.sin(longitude),
            math.sin(latitude),
        ],
        dtype=float,
    )


def _subpoints_at(runtime: _SpaceRuntime, config: Mapping[str, Any], t_s: float) -> tuple[tuple[float, float], ...]:
    if runtime.ephemeris is not None:
        dt_s = runtime.ephemeris.dt_s
        step = min(runtime.ephemeris.steps - 1, max(0, int(round(t_s / dt_s))))
        positions = runtime.ephemeris.ecef_km[step]
        result = []
        for x, y, z in positions:
            horizontal = math.hypot(float(x), float(y))
            result.append(
                (
                    math.degrees(math.atan2(float(z), horizontal)),
                    math.degrees(math.atan2(float(y), float(x))),
                )
            )
        return tuple(result)
    orbit = config["orbit"]
    satellites = int(orbit["satellites"])
    planes = int(orbit["planes"])
    per_plane = satellites // planes
    radius_km = 6371.0 + float(orbit["altitude_km"])
    period_s = 2.0 * math.pi * math.sqrt(radius_km**3 / 398600.4418)
    inclination = math.radians(float(orbit["inclination_deg"]))
    sin_i = math.sin(inclination)
    cos_i = math.cos(inclination)
    walker_span = math.pi if orbit["walker"] == "star" else 2.0 * math.pi
    at = t_s + float(orbit["epoch_s"])
    result = []
    for sat in range(satellites):
        plane = sat // per_plane
        index = sat % per_plane
        raan = walker_span * plane / planes
        phase = 2.0 * math.pi * (index / per_plane + at / period_s)
        latitude = math.asin(sin_i * math.sin(phase))
        longitude = (
            math.atan2(cos_i * math.sin(phase), math.cos(phase))
            + raan
            - 7.2921159e-5 * at
        )
        longitude = (longitude + math.pi) % (2.0 * math.pi)
        if longitude < 0:
            longitude += 2.0 * math.pi
        longitude -= math.pi
        result.append((math.degrees(latitude), math.degrees(longitude)))
    return tuple(result)



def _topology_slots(
    runtime: _SpaceRuntime,
    topology_kind: str,
) -> tuple[tuple[int | None, int | None, int | None, int | None], ...]:
    """Return the exact N/S/E/W adjacency used by the simulator.

    Tier-3 uses the externally supplied ``TopologyData``. Tier-1/tier-2 mirror
    the frozen C++ analytic topology constructor instead of guessing neighbors
    from a satellite index.
    """

    if runtime.topology is not None:
        slots = runtime.topology.to_slot_adjacency()
        if len(slots) != runtime.satellites:
            raise ScenarioError("external topology size does not match runtime satellites")
    else:
        if topology_kind not in ("grid_4isl", "brick_3isl"):
            raise ScenarioError("topology_kind must be grid_4isl or brick_3isl")
        if runtime.satellites <= 0 or runtime.planes <= 0:
            raise ScenarioError("analytic topology requires positive satellites and planes")
        if runtime.satellites % runtime.planes != 0:
            raise ScenarioError("analytic topology satellites must be divisible by planes")
        if topology_kind == "brick_3isl" and (runtime.planes < 2 or runtime.planes % 2):
            raise ScenarioError("brick_3isl requires an even number of at least two planes")
        per_plane = runtime.satellites // runtime.planes
        adjacency: list[list[int | None]] = [[None, None, None, None] for _ in range(runtime.satellites)]
        for sat in range(runtime.satellites):
            plane = sat // per_plane
            within = sat % per_plane
            if per_plane > 1:
                adjacency[sat][0] = plane * per_plane + (within + 1) % per_plane
                adjacency[sat][1] = plane * per_plane + (within + per_plane - 1) % per_plane
            if runtime.planes > 1:
                if topology_kind == "grid_4isl":
                    east_plane = (plane + 1) % runtime.planes
                    west_plane = (plane + runtime.planes - 1) % runtime.planes
                    adjacency[sat][2] = east_plane * per_plane + within
                    adjacency[sat][3] = west_plane * per_plane + within
                elif (plane + within) % 2 == 0:
                    east_plane = (plane + 1) % runtime.planes
                    adjacency[sat][2] = east_plane * per_plane + within
                else:
                    west_plane = (plane + runtime.planes - 1) % runtime.planes
                    adjacency[sat][3] = west_plane * per_plane + within
        slots = tuple(tuple(row) for row in adjacency)

    for sat, row in enumerate(slots):
        for direction, peer in enumerate(row):
            if peer is None:
                continue
            if type(peer) is not int or not 0 <= peer < runtime.satellites or peer == sat:
                raise ScenarioError(f"topology slot {sat}:{direction} is invalid")
            if sat not in slots[peer]:
                raise ScenarioError(f"topology edge {sat}->{peer} is not reciprocal")
    return slots


def _topology_edges(
    runtime: _SpaceRuntime,
    topology_kind: str,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return each reciprocal physical edge exactly once.

    Tuple shape: ``(source, source_direction, peer, peer_direction)``.
    """

    slots = _topology_slots(runtime, topology_kind)
    edges: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for source, row in enumerate(slots):
        for direction, peer in enumerate(row):
            if peer is None or source >= peer:
                continue
            reverse = tuple(index for index, candidate in enumerate(slots[peer]) if candidate == source)
            if len(reverse) != 1:
                raise ScenarioError(
                    f"topology edge {source}->{peer} has ambiguous reciprocal slots"
                )
            edges[(source, peer)] = (source, direction, peer, reverse[0])
    if not edges:
        raise ScenarioError("topology contains no ISL edges")
    return tuple(edges[key] for key in sorted(edges))


def _port_permuted_topology(
    bundle: ScenarioBundle,
    seed: int,
) -> TopologyData:
    """Build a reciprocal seeded N/S/E/W relabeling of the analytic Walker graph."""

    if bundle.ephemeris is not None or bundle.scale == "tier3_tle" or bundle.topology is not None:
        raise ScenarioError(
            "port_permutation_seed supports analytic Walker scenarios only"
        )
    if any(row.kind == "isl" for row in bundle.outages):
        raise ScenarioError(
            "port_permutation_seed rejects scenarios with ISL outages"
        )
    orbit = bundle.config["orbit"]
    runtime = _SpaceRuntime(
        scale=bundle.scale,
        satellites=int(orbit["satellites"]),
        planes=int(orbit["planes"]),
        altitude_km=float(orbit["altitude_km"]),
        inclination_deg=float(orbit["inclination_deg"]),
        ephemeris=None,
        topology=None,
    )
    topology_kind = str(orbit["topology_kind"])
    slots = _topology_slots(runtime, topology_kind)
    subpoints = np.deg2rad(np.asarray(_subpoints_at(runtime, bundle.config, 0.0)))
    lat, lon = subpoints.T
    radius_km = 6371.0 + float(orbit["altitude_km"])
    xyz = radius_km * np.column_stack(
        (
            np.cos(lat) * np.cos(lon),
            np.cos(lat) * np.sin(lon),
            np.sin(lat),
        )
    )
    edge_rows: list[tuple[int, int, float]] = []
    max_distance = 0.0
    for source, _direction, peer, _reverse in _topology_edges(runtime, topology_kind):
        delta = xyz[peer] - xyz[source]
        distance = float(np.linalg.norm(delta))
        if not math.isfinite(distance) or distance <= 0.0:
            raise ScenarioError("analytic Walker edge distance is invalid")
        edge_rows.append((min(source, peer), max(source, peer), distance))
        max_distance = max(max_distance, distance)
    degree = [0] * runtime.satellites
    for source, target, _distance in edge_rows:
        degree[source] += 1
        degree[target] += 1
    max_degree = max(1, max(degree, default=0))
    max_range_km = max(
        float(orbit["max_isl_intra_km"]),
        float(orbit["max_isl_inter_km"]),
        max_distance * 1.000001,
    )
    return TopologyData(
        satellites=runtime.satellites,
        edges=tuple(edge_rows),
        max_degree=max_degree,
        max_range_km=max_range_km,
        port_permutation_seed=seed,
        base_slot_adjacency=tuple(tuple(row) for row in slots),
        orbit={
            "satellites": runtime.satellites,
            "planes": runtime.planes,
            "topology_kind": topology_kind,
        },
        metadata={
            "source": "analytic Walker reciprocal port permutation",
            "topology_kind": topology_kind,
            "port_permutation_seed": seed,
            "undirected_edge_count": len(edge_rows),
        },
    )


def _apply_port_permutation(bundle: ScenarioBundle, seed: int) -> ScenarioBundle:
    topology = _port_permuted_topology(bundle, seed)
    variants = tuple(
        _apply_port_permutation(variant, seed) for variant in bundle.variants
    )
    metadata = dict(bundle.metadata)
    metadata["port_permutation_seed"] = seed
    return replace(bundle, topology=topology, variants=variants, metadata=metadata)


def _dvbs2x_ka_access_rf() -> dict[str, float]:
    """Commercial Ka-band user-terminal RF parameters calibrated for DVB-S2X.

    At 550 km altitude this spans ~825 Mbps at zenith (550 km, MCS 30) down to
    ~222 Mbps near the 10-degree horizon (1,900 km, MCS 6), remaining positive
    through 2,200 km so 1,200 km OneWeb shells also keep active access links.
    """
    return {
        "frequency_hz": 20_000_000_000.0,
        "bandwidth_hz": 250_000_000.0,
        "max_ptx_w": 2.0,
        "antenna_diameter_tx_m": 0.35,
        "antenna_diameter_rx_m": 0.25,
        "pointing_loss_db": 1.0,
        "noise_figure_db": 2.5,
        "noise_temperature_k": 290.0,
        "min_rate_bps": 10_000.0,
    }


def _with_access_rate_model(
    config: Mapping[str, Any],
    api: Any,
    access_rate_model: str,
) -> dict[str, Any]:
    if access_rate_model not in ("constant", "dvbs2x"):
        raise ScenarioError("access_rate_model must be 'constant' or 'dvbs2x'")
    copied = _copy_config(config, api)
    if access_rate_model == "dvbs2x":
        rf = _dvbs2x_ka_access_rf()
        for link_name in ("uplink", "downlink"):
            copied["links"][link_name]["rate_model"] = "dvbs2x"
            copied["links"][link_name]["rf"] = dict(rf)
    return _copy_config(copied, api)


def _random_markov_outages(
    *,
    runtime: _SpaceRuntime,
    topology_kind: str,
    rng: np.random.Generator,
    duration_s: float,
    failure_rate_per_s: float,
    target_count: int,
    min_duration_s: float = 2.0,
    max_duration_s: float = 10.0,
    step_s: float = 0.25,
    start_s: float = 0.0,
) -> tuple[Outage, ...]:
    failure_rate_per_s = _finite_real(
        failure_rate_per_s, path="failure_rate_per_s", minimum=0.0
    )
    if failure_rate_per_s <= 0.0:
        raise ScenarioError("failure_rate_per_s must be > 0")
    min_duration_s = _finite_real(min_duration_s, path="min_duration_s", minimum=0.0)
    max_duration_s = _finite_real(max_duration_s, path="max_duration_s", minimum=0.0)
    if min_duration_s <= 0.0 or max_duration_s < min_duration_s:
        raise ScenarioError("outage duration bounds must satisfy 0 < min_duration_s <= max_duration_s")
    step_s = _finite_real(step_s, path="step_s", minimum=0.0)
    if step_s <= 0.0:
        raise ScenarioError("markov step_s must be > 0")
    start_s = _finite_real(start_s, path="start_s", minimum=0.0)
    if not start_s < duration_s:
        raise ScenarioError("outage start_s must be < duration_s")
    if type(target_count) is not int or target_count < 1:
        raise ScenarioError("target_count must be a positive integer")
    candidates = list(_topology_edges(runtime, topology_kind))
    if target_count > len(candidates):
        raise ScenarioError(
            f"S6 random_target_count={target_count} exceeds the {len(candidates)} "
            "unique physical ISL edges in the runtime topology"
        )
    p_fail = 1.0 - math.exp(-failure_rate_per_s * step_s)
    rng.shuffle(candidates)
    selected = candidates[:target_count]
    result: list[Outage] = []
    for source, direction, peer, reverse_direction in selected:
        now = start_s
        while now < duration_s:
            if float(rng.random()) < p_fail:
                outage_start = now + float(rng.random()) * step_s
                if outage_start >= duration_s:
                    break
                outage_end = outage_start + float(
                    rng.uniform(min_duration_s, max_duration_s)
                )
                for item_sat, item_direction in (
                    (source, direction),
                    (peer, reverse_direction),
                ):
                    result.append(
                        Outage(
                            kind="isl",
                            target_id=4 * item_sat + item_direction,
                            t_start=outage_start,
                            t_end=outage_end,
                            rate_scale=0.0,
                        )
                    )
                now = outage_end
            else:
                now += step_s
    result.sort(key=lambda row: (row.t_start, row.target_id, row.t_end))
    return tuple(result)


def _continuous_rain_fade_outages(
    *,
    cities: Sequence[City],
    duration_s: float,
    warmup_s: float,
    center_lat_deg: float,
    center_lon_deg: float,
    radius_deg: float,
    min_rate_scale: float,
    step_s: float,
    drift_lon_deg_per_s: float,
    rain_start_s: float | None = None,
    rain_end_s: float | None = None,
) -> tuple[tuple[Outage, ...], dict[str, Any]]:
    """Compile a drifting, spatially-correlated rain storm into stepwise GSL scales.

    ``min_rate_scale`` is strictly positive because ``Outage(kind='gsl')`` scales
    all satellites serving that ground cell; keeping ``rate_scale > 0`` models
    downlink capacity squeeze and forces multi-egress rebalancing rather than
    unconditionally isolating destination cells from the entire constellation.
    """
    center_lat_deg = _finite_real(
        center_lat_deg, path="rain_lat_deg", minimum=-90.0, maximum=90.0
    )
    center_lon_deg = _finite_real(
        center_lon_deg, path="rain_lon_deg", minimum=-180.0, maximum=180.0
    )
    radius_deg = _finite_real(
        radius_deg, path="rain_radius_deg", minimum=0.0, maximum=90.0
    )
    if radius_deg <= 0.0:
        raise ScenarioError("rain_radius_deg must be in (0,90] degrees")
    min_rate_scale = _finite_real(
        min_rate_scale, path="rain_min_scale", minimum=0.0, maximum=1.0
    )
    if not (0.0 < min_rate_scale < 1.0):
        raise ScenarioError(
            "rain_min_scale must be strictly in (0,1); rate_scale=0 on a GSL cell "
            "isolates that destination from every satellite"
        )
    step_s = _finite_real(step_s, path="rain_step_s", minimum=0.0)
    if step_s <= 0.0:
        raise ScenarioError("rain_step_s must be > 0")
    drift_lon_deg_per_s = _finite_real(
        drift_lon_deg_per_s, path="rain_drift_deg_per_s", minimum=-10.0, maximum=10.0
    )
    if type(duration_s) not in (int, float) or not math.isfinite(float(duration_s)):
        raise ScenarioError("duration_s must be a finite number")
    if type(warmup_s) not in (int, float) or not math.isfinite(float(warmup_s)):
        raise ScenarioError("warmup_s must be a finite number")
    effective_start = (
        float(warmup_s)
        if rain_start_s is None
        else _finite_real(rain_start_s, path="rain_start_s")
    )
    effective_end = (
        float(duration_s)
        if rain_end_s is None
        else _finite_real(rain_end_s, path="rain_end_s")
    )
    if not (
        float(warmup_s) <= effective_start
        < effective_end
        <= float(duration_s)
    ):
        raise ScenarioError(
            "rain fade window requires warmup_s <= rain_start_s < rain_end_s <= duration_s"
        )

    city_vectors = [_unit_vector(city.lat_deg, city.lon_deg) for city in cities]
    sigma_deg = 0.5 * radius_deg
    outages: list[Outage] = []
    affected_names: set[str] = set()
    min_observed = 1.0
    window_s = effective_end - effective_start
    t0 = effective_start
    while t0 + 1e-9 < effective_end:
        t1 = min(effective_end, t0 + step_s)
        t_mid = 0.5 * (t0 + t1)
        u = (t_mid - effective_start) / window_s
        temporal = math.sin(math.pi * u) ** 1.5
        storm_lon = (
            (
                center_lon_deg
                + drift_lon_deg_per_s * (t_mid - effective_start)
                + 180.0
            )
            % 360.0
        ) - 180.0
        storm_vec = _unit_vector(center_lat_deg, storm_lon)
        for cell_id, (city, vec) in enumerate(zip(cities, city_vectors, strict=True)):
            dot = max(-1.0, min(1.0, float(np.dot(storm_vec, vec))))
            angular_deg = math.degrees(math.acos(dot))
            if angular_deg >= radius_deg:
                continue
            spatial = math.exp(-0.5 * (angular_deg / sigma_deg) ** 2)
            raw_scale = 1.0 - (1.0 - min_rate_scale) * temporal * spatial
            scale = max(min_rate_scale, min(1.0, round(raw_scale, 4)))
            if scale < 0.995:
                outages.append(Outage("gsl", cell_id, t0, t1, scale))
                affected_names.add(city.id)
                min_observed = min(min_observed, scale)
        t0 = t1

    if not outages:
        raise ScenarioError(
            "rain fade storm produced no attenuated GSL intervals; check rain center/radius/duration"
        )
    outages.sort(key=lambda row: (row.t_start, row.target_id, row.t_end))
    metadata = {
        "rain_center_lat_deg": center_lat_deg,
        "rain_center_lon_deg": center_lon_deg,
        "rain_radius_deg": radius_deg,
        "rain_min_scale": min_rate_scale,
        "rain_step_s": step_s,
        "rain_drift_deg_per_s": drift_lon_deg_per_s,
        "affected_cities": sorted(affected_names),
        "min_observed_rate_scale": min_observed,
        "gsl_event_count": len(outages),
        "fade_model": "drifting Gaussian spatial rain cloud with sin^1.5 temporal envelope",
        "rain_start_s": effective_start,
        "rain_end_s": effective_end,
    }
    return tuple(outages), metadata


def _regional_edges_for_selected(
    *,
    runtime: _SpaceRuntime,
    topology_kind: str,
    selected_set: set[int],
) -> tuple[tuple[int, int, int, int], ...]:
    """Return unique physical edges incident to either endpoint in ``selected_set``."""

    if not selected_set:
        raise ScenarioError("regional damage requires at least one selected satellite")
    if any(type(sat) is not int or not 0 <= sat < runtime.satellites for sat in selected_set):
        raise ScenarioError("regional selected satellite ids are outside the runtime topology")
    selected: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for edge in _topology_edges(runtime, topology_kind):
        source, source_direction, peer, peer_direction = edge
        if runtime.topology is None:
            incident = (
                source in selected_set and source_direction in (2, 3)
            ) or (
                peer in selected_set and peer_direction in (2, 3)
            )
        else:
            incident = source in selected_set or peer in selected_set
        key = (min(source, peer), max(source, peer))
        if incident and key not in seen:
            seen.add(key)
            selected.append(edge)
    return tuple(selected)


def _regional_damage_outages(
    *,
    runtime: _SpaceRuntime,
    topology_kind: str,
    config: Mapping[str, Any],
    duration_s: float,
    warmup_s: float,
    node_fraction: float,
    region_lat_deg: float,
    region_lon_deg: float,
    region_radius_deg: float,
    outage_start_s: float | None = None,
    outage_end_s: float | None = None,
    region_selection_mode: str = "node_fraction",
) -> tuple[tuple[Outage, ...], dict[str, Any]]:
    if region_selection_mode not in ("node_fraction", "radius"):
        raise ScenarioError(
            "region_selection_mode must be 'node_fraction' or 'radius'"
        )
    node_fraction = _finite_real(node_fraction, path="node_fraction", minimum=0.0)
    if region_selection_mode == "node_fraction" and not 0.08 <= node_fraction <= 0.20:
        raise ScenarioError("regional node_fraction must be in [0.08,0.20]")
    region_lat_deg = _finite_real(
        region_lat_deg, path="region_lat_deg", minimum=-90.0, maximum=90.0
    )
    region_lon_deg = _finite_real(
        region_lon_deg, path="region_lon_deg", minimum=-180.0, maximum=180.0
    )
    region_radius_deg = _finite_real(
        region_radius_deg,
        path="region_radius_deg",
        minimum=0.0,
        maximum=90.0,
    )
    if region_radius_deg <= 0.0:
        raise ScenarioError("regional sector radius must be in (0,90] degrees")
    node_count = max(1, int(round(runtime.satellites * node_fraction)))
    steady_s = duration_s - warmup_s
    if not (steady_s > 0.0) or not math.isfinite(steady_s):
        raise ScenarioError("S6 requires duration_s > warmup_s")
    if outage_start_s is not None or outage_end_s is not None:
        if outage_start_s is None or outage_end_s is None:
            raise ScenarioError("S6 regional damage requires both outage_start_s and outage_end_s")
        t_start = _finite_real(outage_start_s, path="outage_start_s", minimum=warmup_s)
        t_end = _finite_real(outage_end_s, path="outage_end_s", minimum=t_start)
    else:
        t_start = warmup_s + 0.20 * steady_s
        t_end = warmup_s + 0.60 * steady_s
    if not t_start < t_end <= duration_s:
        raise ScenarioError("S6 regional damage interval is outside the steady state")
    subpoints = _subpoints_at(runtime, config, t_start)
    center = _unit_vector(region_lat_deg, region_lon_deg)
    ranked = []
    for sat, (latitude, longitude) in enumerate(subpoints):
        dot = float(np.dot(center, _unit_vector(latitude, longitude)))
        angular = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        ranked.append((angular, sat))
    ranked.sort()
    if region_selection_mode == "radius":
        selected = [sat for angle, sat in ranked if angle <= region_radius_deg]
        if not selected:
            raise ScenarioError(
                f"S6 regional damage radius={region_radius_deg} deg selected 0 satellites"
            )
        outside_radius = False
    else:
        selected = [sat for _, sat in ranked[:node_count]]
        outside_radius = max((angle for angle, _ in ranked[:node_count]), default=0.0) > region_radius_deg
    selected_set = set(selected)
    selected_edges = _regional_edges_for_selected(
        runtime=runtime,
        topology_kind=topology_kind,
        selected_set=selected_set,
    )
    if not selected_edges:
        raise ScenarioError("S6 regional damage found no physical cross-track/topology ISLs")
    result: list[Outage] = []
    for sat in selected:
        result.append(Outage("node", sat, t_start, t_end, 0.0))
    for source, direction, peer, reverse_direction in selected_edges:
        for item_sat, item_direction in (
            (source, direction),
            (peer, reverse_direction),
        ):
            result.append(Outage("isl", 4 * item_sat + item_direction, t_start, t_end, 0.0))
    result.sort(key=lambda row: (row.t_start, row.target_id, row.t_end))
    metadata = {
        "region_center_lat_deg": region_lat_deg,
        "region_center_lon_deg": region_lon_deg,
        "region_radius_deg": region_radius_deg,
        "selected_satellites": selected,
        "selected_node_fraction": len(selected) / runtime.satellites,
        "region_selection_mode": region_selection_mode,
        "selection_method": (
            "angular radius filter at t_start"
            if region_selection_mode == "radius"
            else "great-circle distance to sector center at t_start"
        ),
        "damage_start_s": t_start,
        "damage_end_s": t_end,
        "selection_extended_beyond_radius": outside_radius,
        "selected_unique_topology_edges": len(selected_edges),
        "selected_topology_edges": [list(edge) for edge in selected_edges],
        "peer_endpoint_selected": any(
            edge[0] not in selected_set and edge[2] in selected_set for edge in selected_edges
        ),
        "topology_source": "external_topology" if runtime.topology is not None else "analytic_walker",
    }
    return tuple(result), metadata


_S6_OUTAGE_PROFILES = (
    "default",
    "isl_flicker",
    "rain_fade",
    "rain_fade_combined",
    "plane_outage",
    "asymmetric_isl_fade",
)


def _s6_profile_window(
    *,
    duration_s: float,
    warmup_s: float,
    start_s: float | None,
    end_s: float | None,
    label: str,
) -> tuple[float, float]:
    steady_s = duration_s - warmup_s
    if not math.isfinite(steady_s) or steady_s <= 0.0:
        raise ScenarioError("S6 requires duration_s > warmup_s")
    default_start = warmup_s + 0.25 * steady_s
    default_end = warmup_s + 0.75 * steady_s
    start = (
        default_start
        if start_s is None
        else _finite_real(start_s, path=f"{label}_start_s")
    )
    end = (
        default_end
        if end_s is None
        else _finite_real(end_s, path=f"{label}_end_s")
    )
    if not (0.0 <= start < end <= duration_s):
        raise ScenarioError(
            f"{label} outage window requires 0 <= start < end <= duration_s"
        )
    return start, end


def _ephemeris_raan_plane_groups(
    runtime: _SpaceRuntime,
) -> tuple[tuple[tuple[int, ...], ...], int]:
    ephemeris = runtime.ephemeris
    if ephemeris is None:
        raise ScenarioError("ephemeris RAAN grouping requires external ephemeris")
    samples = np.asarray(ephemeris.ecef_km, dtype=np.float64)
    dt_s = float(ephemeris.dt_s)
    r_mid = 0.5 * (samples[0] + samples[1])
    v_ecef = (samples[1] - samples[0]) / dt_s
    # Transform chord velocity from Earth-fixed (ECEF) to inertial (ECI) so
    # orbital plane normal h = r x v_eci is free of latitude-dependent Earth
    # rotation smearing (~4-6 deg in raw ECEF, wider than Starlink's 5 deg plane spacing).
    earth_omega = np.array([0.0, 0.0, 7.2921159e-5], dtype=np.float64)
    v_eci = v_ecef + np.cross(earth_omega, r_mid)
    h = np.cross(r_mid, v_eci)
    raan = np.mod(np.arctan2(h[:, 0], -h[:, 1]), 2.0 * np.pi)
    # The frozen shell has 72 planes, but their populations need not be
    # equal. Cut after the largest circular gaps, breaking ties by RAAN order.
    order = np.argsort(raan, kind="stable")
    angles = raan[order]
    gaps = np.diff(angles, append=angles[0] + math.tau)
    cuts = np.argsort(-gaps, kind="stable")[:72]
    starts = sorted(int((i + 1) % len(order)) for i in cuts)
    circular = order.tolist() * 2
    ends = starts[1:] + [starts[0] + len(order)]
    groups = tuple(tuple(circular[a:b]) for a, b in zip(starts, ends, strict=True))
    return groups, len(groups)


def _plane_outage_outages(
    *,
    runtime: _SpaceRuntime,
    duration_s: float,
    warmup_s: float,
    outage_planes: int,
    outage_plane_start: int,
    outage_start_s: float | None,
    outage_end_s: float | None,
) -> tuple[tuple[Outage, ...], dict[str, Any]]:
    if type(outage_planes) is not int or not 1 <= outage_planes <= 12:
        raise ScenarioError("outage_planes must be an integer in [1, 12]")
    if type(outage_plane_start) is not int or outage_plane_start < 0:
        raise ScenarioError("outage_plane_start must be a non-negative integer")
    t_start, t_end = _s6_profile_window(
        duration_s=duration_s,
        warmup_s=warmup_s,
        start_s=outage_start_s,
        end_s=outage_end_s,
        label="plane_outage",
    )
    if runtime.scale == "tier3_tle":
        if (
            runtime.topology is not None
            and "plane_catalog" in runtime.topology.metadata
        ):
            catalog = runtime.topology.metadata["plane_catalog"]
            planes = catalog["planes"]
            groups = tuple(
                tuple(int(satellite) for satellite in plane)
                for plane in planes
            )
            plane_count = len(groups)
            grouping_method = "topology_plane_catalog"
        else:
            groups, plane_count = _ephemeris_raan_plane_groups(runtime)
            grouping_method = "ephemeris_raan_rxv_circular_gaps"
    else:
        if runtime.planes <= 0 or runtime.satellites % runtime.planes != 0:
            raise ScenarioError(
                "analytic Walker plane outage requires satellites divisible by planes"
            )
        plane_count = runtime.planes
        per_plane = runtime.satellites // plane_count
        groups = tuple(
            tuple(range(plane * per_plane, (plane + 1) * per_plane))
            for plane in range(plane_count)
        )
        grouping_method = "analytic_walker_plane_index"
    selected_planes: list[int] = []
    seen_planes: set[int] = set()
    for offset in range(outage_planes):
        plane = (outage_plane_start + offset) % plane_count
        if plane not in seen_planes:
            selected_planes.append(plane)
            seen_planes.add(plane)
    selected_satellites = sorted(
        sat for plane in selected_planes for sat in groups[plane]
    )
    if not selected_satellites:
        raise ScenarioError("plane outage selected no satellites")
    outages = tuple(
        Outage("node", sat, t_start, t_end, 0.0)
        for sat in selected_satellites
    )
    metadata = {
        "outage_planes": outage_planes,
        "outage_plane_start": outage_plane_start,
        "total_planes": plane_count,
        "selected_planes": selected_planes,
        "selected_plane_count": len(selected_planes),
        "selected_satellites": selected_satellites,
        "selected_node_count": len(selected_satellites),
        "selected_plane_satellites": {
            str(plane): list(groups[plane]) for plane in selected_planes
        },
        "plane_grouping_method": grouping_method,
        "outage_start_s": t_start,
        "outage_end_s": t_end,
    }
    return outages, metadata


def _asymmetric_isl_fade_outages(
    *,
    runtime: _SpaceRuntime,
    topology_kind: str,
    seed: int,
    duration_s: float,
    warmup_s: float,
    asym_fraction: float,
    asym_min_scale: float,
    outage_start_s: float | None,
    outage_end_s: float | None,
) -> tuple[tuple[Outage, ...], dict[str, Any]]:
    asym_fraction = _finite_real(
        asym_fraction, path="asym_fraction", minimum=0.0, maximum=0.5
    )
    asym_min_scale = _finite_real(
        asym_min_scale, path="asym_min_scale", minimum=0.05, maximum=0.95
    )
    t_start, t_end = _s6_profile_window(
        duration_s=duration_s,
        warmup_s=warmup_s,
        start_s=outage_start_s,
        end_s=outage_end_s,
        label="asymmetric_isl_fade",
    )
    edges = _topology_edges(runtime, topology_kind)
    directed_isl_count = 2 * len(edges)
    target_count = int(round(asym_fraction * directed_isl_count))
    if target_count > len(edges):
        raise ScenarioError(
            "asymmetric ISL fade cannot degrade both directions of one physical edge"
        )
    rng = _rng(seed, "S6_asym_isl")
    candidates = list(edges)
    rng.shuffle(candidates)
    outages: list[Outage] = []
    degraded_links: list[dict[str, int | list[int]]] = []
    for source, source_direction, peer, peer_direction in candidates[:target_count]:
        if float(rng.random()) < 0.5:
            sat, direction, other_sat, other_direction = (
                source,
                source_direction,
                peer,
                peer_direction,
            )
        else:
            sat, direction, other_sat, other_direction = (
                peer,
                peer_direction,
                source,
                source_direction,
            )
        target_id = 4 * sat + direction
        reverse_target_id = 4 * other_sat + other_direction
        outages.append(
            Outage("isl", target_id, t_start, t_end, asym_min_scale)
        )
        degraded_links.append(
            {
                "satellite": sat,
                "direction": direction,
                "target_id": target_id,
                "peer_satellite": other_sat,
                "peer_direction": other_direction,
                "reverse_target_id": reverse_target_id,
                "undirected_pair": sorted((source, peer)),
            }
        )
    outages.sort(key=lambda row: (row.t_start, row.target_id, row.t_end))
    degraded_links.sort(key=lambda row: int(row["target_id"]))
    metadata = {
        "asym_fraction": asym_fraction,
        "asym_min_scale": asym_min_scale,
        "directed_isl_count": directed_isl_count,
        "available_undirected_isl_count": len(edges),
        "degraded_directed_isl_count": len(outages),
        "degraded_undirected_pair_count": len(degraded_links),
        "degraded_directed_links": degraded_links,
        "degraded_target_ids": [int(row["target_id"]) for row in degraded_links],
        "outage_target_semantics": (
            "directed ISL resource index = 4 * satellite_id + direction_slot; "
            "exactly one direction per undirected physical edge is degraded"
        ),
        "strict_unidirectional_asymmetry": True,
        "outage_start_s": t_start,
        "outage_end_s": t_end,
    }
    return tuple(outages), metadata


def _build_s6(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 20.0,
    warmup_s: float = 0.0,
    load_mbps: float = 70.0,
    packet_bits: int = 12000,
    failure_rate_per_s: float = 0.015,
    random_target_count: int = 24,
    node_fraction: float = 0.15,
    region_lat_deg: float = -6.2088,
    region_lon_deg: float = 106.8456,
    region_radius_deg: float = 40.0,
    region_selection_mode: str = "node_fraction",
    routing: str = "shortest_delay",
    control_vis_k: int = 2,
    flows_per_pair: int = 1,
    isl_mbps: float = _DEFAULT_ISL_MBPS,
    access_mbps: float = _DEFAULT_ACCESS_MBPS,
    outage_profile: str = "default",
    flicker_rate_per_s: float = 0.25,
    flicker_min_s: float = 0.20,
    flicker_max_s: float = 1.00,
    rain_lat_deg: float = 22.0,
    rain_lon_deg: float = 118.0,
    rain_radius_deg: float = 28.0,
    rain_min_scale: float = 0.20,
    rain_step_s: float = 0.5,
    rain_drift_deg_per_s: float = 0.6,
    rain_start_s: float | None = None,
    rain_end_s: float | None = None,
    outage_planes: int = 3,
    outage_plane_start: int = 0,
    outage_start_s: float | None = None,
    outage_end_s: float | None = None,
    asym_fraction: float = 0.20,
    asym_min_scale: float = 0.25,
    access_rate_model: str | None = None,
    corridor_pairs: Sequence[Sequence[str]] | None = None,
    gravity_alpha: float = 1.0,
    use_tide: bool = True,
    utc_start_hour: float = 0.0,
    flow_assignment: str = "round_robin",
    od_profile: str = "default",
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    if outage_profile not in _S6_OUTAGE_PROFILES:
        raise ScenarioError(
            f"S6 outage_profile must be one of {_S6_OUTAGE_PROFILES}; got {outage_profile!r}"
        )
    if od_profile not in ("default", "transpolar"):
        raise ScenarioError(
            "S6 od_profile must be 'default' or 'transpolar'"
        )
    if od_profile == "transpolar":
        cities = _TRANSPOLAR_CITIES
        default_pairs = _TRANSPOLAR_PAIRS
        pair_lookup = _TRANSPOLAR_CITY_BY_ID
    else:
        cities = TOP_50_CITIES
        default_pairs = _DEFAULT_LONG_HAUL
        pair_lookup = _CITY_BY_ID
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    if duration_s <= 0.0:
        raise ScenarioError("duration_s must be > 0")
    flow_assignment = _flow_assignment_mode(flow_assignment)
    gravity_alpha = _finite_real(gravity_alpha, path="gravity_alpha", minimum=0.0)
    _concrete_bool(use_tide, path="use_tide")
    utc_start_hour = _finite_real(
        utc_start_hour, path="utc_start_hour", minimum=0.0, maximum=24.0
    )
    if utc_start_hour >= 24.0:
        raise ScenarioError("utc_start_hour must be in [0,24)")
    if outage_profile in ("rain_fade", "rain_fade_combined") or (
        rain_start_s is not None or rain_end_s is not None
    ):
        if type(warmup_s) not in (int, float) or not math.isfinite(float(warmup_s)):
            raise ScenarioError("warmup_s must be a finite number")
        effective_rain_start = (
            float(warmup_s)
            if rain_start_s is None
            else _finite_real(rain_start_s, path="rain_start_s")
        )
        effective_rain_end = (
            duration_s
            if rain_end_s is None
            else _finite_real(rain_end_s, path="rain_end_s")
        )
        if not (
            float(warmup_s) <= effective_rain_start
            < effective_rain_end
            <= duration_s
        ):
            raise ScenarioError(
                "rain fade window requires warmup_s <= rain_start_s < rain_end_s <= duration_s"
            )
    effective_access_model = (
        access_rate_model
        if access_rate_model is not None
        else ("dvbs2x" if outage_profile in ("rain_fade", "rain_fade_combined") else "constant")
    )
    config = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        control_vis_k=control_vis_k,
        isl_mbps=isl_mbps,
        access_mbps=access_mbps,
    )
    config = _with_access_rate_model(config, api, effective_access_model)
    pairs = (
        default_pairs
        if corridor_pairs is None
        else _pair_ids(corridor_pairs, cities=pair_lookup)
    )
    arrivals = _corridor_arrivals(
        cities=cities,
        pairs=pairs,
        total_mbps=load_mbps,
        duration_s=duration_s,
        packet_bits=packet_bits,
        rng=_rng(seed, "S6_outage_resilience", "traffic"),
        gravity_alpha=gravity_alpha,
        use_tide=use_tide,
        utc_start_s=utc_start_hour * 3600.0,
        flows_per_pair=flows_per_pair,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S6_outage_resilience", "flow_assignment"),
        max_subflow_mbps=max_subflow_mbps,
    )
    topology_kind = str(config["orbit"]["topology_kind"])
    unique_edges = _topology_edges(runtime, topology_kind)
    control = _bundle(
        name="S6_outage_resilience", runtime=runtime, seed=seed, config=config,
        cities=cities, arrivals=arrivals, api=api,
        metadata={
            "arm": "no_outage",
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
            "access_rate_model": effective_access_model,
        },
    )

    if outage_profile == "isl_flicker":
        if type(random_target_count) is not int or random_target_count < 1:
            raise ScenarioError("random_target_count must be a positive integer")
        if random_target_count > len(unique_edges):
            raise ScenarioError(
                f"S6 random_target_count={random_target_count} exceeds {len(unique_edges)} unique edges"
            )
        flicker_outages = _random_markov_outages(
            runtime=runtime,
            topology_kind=topology_kind,
            rng=_rng(seed, "S6_outage_resilience", "isl_flicker"),
            duration_s=duration_s,
            failure_rate_per_s=flicker_rate_per_s,
            target_count=random_target_count,
            min_duration_s=flicker_min_s,
            max_duration_s=flicker_max_s,
            step_s=0.10,
            start_s=warmup_s,
        )
        return _bundle(
            name="S6_outage_resilience",
            runtime=runtime,
            seed=seed,
            config=config,
            cities=cities,
            arrivals=arrivals,
            outages=flicker_outages,
            api=api,
            variants=(control,),
            metadata={
                "arm": "isl_flicker",
                "arm_name": "isl_flicker",
                "outage_profile": outage_profile,
                "control_vis_k": control_vis_k,
                "flows_per_pair": flows_per_pair,
                "flow_assignment": flow_assignment,
                "access_rate_model": effective_access_model,
                "flicker_rate_per_s": flicker_rate_per_s,
                "recovery_range_s": [flicker_min_s, flicker_max_s],
                "markov_step_s": 0.10,
                "random_target_count": random_target_count,
                "selected_unique_physical_edges": random_target_count,
                "available_unique_physical_edges": len(unique_edges),
                "topology_source": (
                    "external_topology" if runtime.topology is not None else "analytic_walker"
                ),
                "fade_model": "short-burst pointing-jitter ISL flicker (0.2-1.0 s)",
            },
        )

    if outage_profile in ("rain_fade", "rain_fade_combined"):
        rain_outages, rain_meta = _continuous_rain_fade_outages(
            cities=cities,
            duration_s=duration_s,
            warmup_s=warmup_s,
            center_lat_deg=rain_lat_deg,
            center_lon_deg=rain_lon_deg,
            radius_deg=rain_radius_deg,
            min_rate_scale=rain_min_scale,
            step_s=rain_step_s,
            drift_lon_deg_per_s=rain_drift_deg_per_s,
            rain_start_s=rain_start_s,
            rain_end_s=rain_end_s,
        )
        combined = list(rain_outages)
        extra_meta: dict[str, Any] = {}
        if outage_profile == "rain_fade_combined":
            if type(random_target_count) is not int or random_target_count < 1:
                raise ScenarioError("random_target_count must be a positive integer")
            if random_target_count > len(unique_edges):
                raise ScenarioError(
                    f"S6 random_target_count={random_target_count} exceeds {len(unique_edges)} unique edges"
                )
            flicker_outages = _random_markov_outages(
                runtime=runtime,
                topology_kind=topology_kind,
                rng=_rng(seed, "S6_outage_resilience", "isl_flicker"),
                duration_s=duration_s,
                failure_rate_per_s=flicker_rate_per_s,
                target_count=random_target_count,
                min_duration_s=flicker_min_s,
                max_duration_s=flicker_max_s,
                step_s=0.10,
                start_s=warmup_s,
            )
            combined.extend(flicker_outages)
            combined.sort(key=lambda row: (row.t_start, row.target_id, row.t_end))
            extra_meta = {
                "flicker_rate_per_s": flicker_rate_per_s,
                "recovery_range_s": [flicker_min_s, flicker_max_s],
                "random_target_count": random_target_count,
                "isl_flicker_event_count": len(flicker_outages),
            }
        return _bundle(
            name="S6_outage_resilience",
            runtime=runtime,
            seed=seed,
            config=config,
            cities=cities,
            arrivals=arrivals,
            outages=tuple(combined),
            api=api,
            variants=(control,),
            metadata={
                "arm": outage_profile,
                "arm_name": outage_profile,
                "outage_profile": outage_profile,
                "control_vis_k": control_vis_k,
                "flows_per_pair": flows_per_pair,
                "flow_assignment": flow_assignment,
                "access_rate_model": effective_access_model,
                **rain_meta,
                **extra_meta,
            },
        )

    if outage_profile == "plane_outage":
        plane_outages, plane_meta = _plane_outage_outages(
            runtime=runtime,
            duration_s=duration_s,
            warmup_s=warmup_s,
            outage_planes=outage_planes,
            outage_plane_start=outage_plane_start,
            outage_start_s=outage_start_s,
            outage_end_s=outage_end_s,
        )
        return _bundle(
            name="S6_outage_resilience",
            runtime=runtime,
            seed=seed,
            config=config,
            cities=cities,
            arrivals=arrivals,
            outages=plane_outages,
            api=api,
            variants=(control,),
            metadata={
                "arm": "plane_outage",
                "arm_name": "plane_outage",
                "outage_profile": outage_profile,
                "control_vis_k": control_vis_k,
                "flows_per_pair": flows_per_pair,
                "flow_assignment": flow_assignment,
                "access_rate_model": effective_access_model,
                "topology_source": (
                    "external_topology"
                    if runtime.topology is not None
                    else "analytic_walker"
                ),
                **plane_meta,
            },
        )

    if outage_profile == "asymmetric_isl_fade":
        asym_outages, asym_meta = _asymmetric_isl_fade_outages(
            runtime=runtime,
            topology_kind=topology_kind,
            seed=seed,
            duration_s=duration_s,
            warmup_s=warmup_s,
            asym_fraction=asym_fraction,
            asym_min_scale=asym_min_scale,
            outage_start_s=outage_start_s,
            outage_end_s=outage_end_s,
        )
        # Cross-check the generated slots against the materialized graph,
        # independently of the generator's counts and reverse-slot metadata.
        reverse = {}
        for source, direction, peer, back in unique_edges:
            a, b = 4 * source + direction, 4 * peer + back
            reverse[a], reverse[b] = b, a
        targets = {row.target_id for row in asym_outages}
        expected = round(asym_fraction * 2 * len(unique_edges))
        if (
            len(asym_outages) != expected
            or len(targets) != expected
            or asym_meta["directed_isl_count"] != len(reverse)
            or asym_meta["degraded_directed_isl_count"] != expected
        ):
            raise ScenarioError("asymmetric ISL fade directed target count mismatch")
        if any(row.kind != "isl" or row.target_id not in reverse for row in asym_outages):
            raise ScenarioError("asymmetric ISL fade target is not a real ISL slot")
        if any(reverse[target] in targets for target in targets):
            raise ScenarioError("asymmetric ISL fade includes reciprocal targets")
        return _bundle(
            name="S6_outage_resilience",
            runtime=runtime,
            seed=seed,
            config=config,
            cities=cities,
            arrivals=arrivals,
            outages=asym_outages,
            api=api,
            variants=(control,),
            metadata={
                "arm": "asymmetric_isl_fade",
                "arm_name": "asymmetric_isl_fade",
                "outage_profile": outage_profile,
                "control_vis_k": control_vis_k,
                "flows_per_pair": flows_per_pair,
                "flow_assignment": flow_assignment,
                "access_rate_model": effective_access_model,
                "topology_source": (
                    "external_topology"
                    if runtime.topology is not None
                    else "analytic_walker"
                ),
                **asym_meta,
            },
        )

    if type(random_target_count) is not int or random_target_count < 1:
        raise ScenarioError("random_target_count must be a positive integer")
    if random_target_count > len(unique_edges):
        raise ScenarioError(
            f"S6 random_target_count={random_target_count} exceeds {len(unique_edges)} unique edges"
        )
    random_outages = _random_markov_outages(
        runtime=runtime,
        topology_kind=topology_kind,
        rng=_rng(seed, "S6_outage_resilience", "markov"),
        duration_s=duration_s,
        failure_rate_per_s=failure_rate_per_s,
        target_count=random_target_count,
    )
    regional_outages, regional_metadata = _regional_damage_outages(
        runtime=runtime,
        topology_kind=topology_kind,
        config=config,
        duration_s=duration_s,
        warmup_s=warmup_s,
        node_fraction=node_fraction,
        region_lat_deg=region_lat_deg,
        region_lon_deg=region_lon_deg,
        region_radius_deg=region_radius_deg,
        outage_start_s=outage_start_s,
        outage_end_s=outage_end_s,
        region_selection_mode=region_selection_mode,
    )

    regional = _bundle(
        name="S6_outage_resilience",
        runtime=runtime,
        seed=seed,
        config=config,
        cities=cities,
        arrivals=arrivals,
        outages=regional_outages,
        api=api,
        metadata={
            "arm": "regional_damage",
            "arm_name": "regional_damage",
            "node_fraction": node_fraction,
            "control_vis_k": control_vis_k,
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
            **regional_metadata,
        },
    )
    return _bundle(
        name="S6_outage_resilience",
        runtime=runtime,
        seed=seed,
        config=config,
        cities=cities,
        arrivals=arrivals,
        outages=random_outages,
        api=api,
        variants=(regional, control),
        metadata={
            "arm": "markov_random",
            "arm_name": "markov_random",
            "control_vis_k": control_vis_k,
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
            "failure_rate_per_s": failure_rate_per_s,
            "recovery_range_s": [2.0, 10.0],
            "markov_step_s": 0.25,
            "random_target_count": random_target_count,
            "selected_unique_physical_edges": random_target_count,
            "available_unique_physical_edges": len(unique_edges),
            "topology_source": "external_topology" if runtime.topology is not None else "analytic_walker",
            "fade_model": "two-state Markov failure starts with 2-10 s PAT recovery",
        },
    )


def _build_s7(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 8.0,
    warmup_s: float = 0.0,
    load_mbps: float = 20.0,
    packet_bits: int = 12000,
    isl_mbps: float = 100.0,
    access_mbps: float = 300.0,
    routing: str = "elb_transition_control",
    requested_arm: str | None = None,
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    proc_values = (0.0, 0.000050, 0.000250, 0.001, 0.003)
    # The design note asks S7 for four deployment granularities, one of which
    # is "classic flowlet vs improved flowlet" side by side: the classic flowlet
    # sticks to a congested exit when an elephant flow keeps refreshing its
    # arrival stamp, and the guards are what break it out. Sweeping only
    # "packet" and "flowlet" would measure the sticky variant once and call it
    # the whole story.
    #
    # The two guards are separate arms rather than one combined arm, matching
    # how cpp_core/benchmarks/v21_matrix.py already treats them. Combined, an
    # improvement cannot be attributed to either mechanism -- and the two are
    # not interchangeable: the age guard bounds how long a flow can stay parked,
    # the congestion guard reacts to the exit it is parked on.
    #
    #   packet              per-packet decisions
    #   flowlet_classic     classic flowlet, both guards off
    #   flowlet_cong_break  congestion break at 0.75, 50 ms cooldown
    #   flowlet_max_age     age guard at 200 ms
    granularities = (
        "packet",
        "flowlet_classic",
        "flowlet_cong_break",
        "flowlet_max_age",
    )
    jitter_values = (1.0, 2.5)
    guards = {
        "packet": (0.0, 0.0),
        "flowlet_classic": (0.0, 0.0),
        "flowlet_cong_break": (0.0, 0.75),
        "flowlet_max_age": (0.200, 0.0),
    }
    arrivals = _corridor_arrivals(
        cities=TOP_50_CITIES,
        pairs=_DEFAULT_LONG_HAUL,
        total_mbps=load_mbps,
        duration_s=duration_s,
        packet_bits=packet_bits,
        rng=_rng(seed, "S7_onboard_compute", "traffic"),
        max_subflow_mbps=max_subflow_mbps,
    )
    default_config = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        isl_mbps=float(isl_mbps),
        access_mbps=float(access_mbps),
        granularity="packet",
        proc_delay_s=proc_values[0],
        proc_jitter_max_scale=jitter_values[0],
    )
    variants: list[ScenarioBundle] = []
    for proc_delay in proc_values:
        for granularity in granularities:
            for jitter in jitter_values:
                if proc_delay == proc_values[0] and granularity == granularities[0] and jitter == jitter_values[0]:
                    continue
                arm = f"{granularity}:{proc_delay:g}s:jitter{jitter:g}"
                if requested_arm is not None and arm != requested_arm:
                    continue
                max_age, break_ratio = guards[granularity]
                cfg = _base_config(
                    runtime=runtime,
                    seed=seed,
                    duration_s=duration_s,
                    api=api,
                    routing=routing,
                    warmup_s=warmup_s,
                    isl_mbps=float(isl_mbps),
                    access_mbps=float(access_mbps),
                    granularity="packet" if granularity == "packet" else "flowlet",
                    flowlet_max_age_s=max_age,
                    flowlet_congestion_break_ratio=break_ratio,
                    proc_delay_s=proc_delay,
                    proc_jitter_max_scale=jitter,
                )
                variants.append(
                    _bundle(
                        name="S7_onboard_compute",
                        runtime=runtime,
                        seed=seed,
                        config=cfg,
                        cities=TOP_50_CITIES,
                        arrivals=arrivals,
                        api=api,
                        metadata={
                            "arm": arm,
                            "proc_delay_s": proc_delay,
                            "granularity": granularity,
                            "flowlet_max_age_s": max_age,
                            "flowlet_congestion_break_ratio": break_ratio,
                            "proc_jitter_max_scale": jitter,
                        },
                    )
                )
    if requested_arm not in (None, "default"):
        if not variants:
            raise ScenarioError(f"unknown scenario arm {requested_arm!r}")
        return variants[0]
    return _bundle(
        name="S7_onboard_compute",
        runtime=runtime,
        seed=seed,
        config=default_config,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        variants=tuple(variants),
        metadata={
            "arm": f"{granularities[0]}:{proc_values[0]:g}s:jitter{jitter_values[0]:g}",
            "proc_delay_values_s": list(proc_values),
            "granularities": list(granularities),
            "jitter_values": list(jitter_values),
            "matrix_arm_count": len(proc_values) * len(granularities) * len(jitter_values),
        },
    )


def _build_s8(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 10.0,
    warmup_s: float = 0.0,
    load_mbps: float = 25.0,
    packet_bits: int = 12000,
    probe_flows: int = 4,
    routing: str = "shortest_delay",
    isl_mbps: float = _DEFAULT_ISL_MBPS,
    access_mbps: float = _DEFAULT_ACCESS_MBPS,
    control_vis_k: int = 2,
    flows_per_pair: int = 1,
    flow_assignment: str = "round_robin",
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    if type(probe_flows) is not int or probe_flows < 1:
        raise ScenarioError("probe_flows must be a positive integer")
    flows_per_pair = _positive_int(flows_per_pair, path="flows_per_pair")
    flow_assignment = _flow_assignment_mode(flow_assignment)
    available_pairs = _DEFAULT_TRANSATLANTIC + _DEFAULT_TRANSPACIFIC
    if probe_flows > len(available_pairs):
        raise ScenarioError(
            f"S8 probe_flows={probe_flows} exceeds the {len(available_pairs)} "
            "declared corridor probe flows; no silent truncation is permitted"
        )
    pairs = available_pairs[:probe_flows]
    pair_subflows, relative_offsets = _corridor_subflow_layout(
        cities=TOP_50_CITIES,
        pairs=pairs,
        total_mbps=load_mbps,
        duration_s=duration_s,
        flows_per_pair=flows_per_pair,
        max_subflow_mbps=max_subflow_mbps,
    )
    arrivals = _corridor_arrivals(
        cities=TOP_50_CITIES,
        pairs=pairs,
        total_mbps=load_mbps,
        duration_s=duration_s,
        packet_bits=packet_bits,
        rng=_rng(seed, "S8_tcp_corridor_replay", "traffic"),
        flows_per_pair=flows_per_pair,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S8_tcp_corridor_replay", "flow_assignment"),
        max_subflow_mbps=max_subflow_mbps,
    )
    config = _base_config(
        runtime=runtime,
        seed=seed,
        duration_s=duration_s,
        api=api,
        routing=routing,
        warmup_s=warmup_s,
        control_vis_k=control_vis_k,
        isl_mbps=isl_mbps,
        access_mbps=access_mbps,
    )
    by_pair: dict[int, int] = {}
    for row in arrivals:
        index = bisect.bisect_right(relative_offsets, row.flow_id) - 1
        if index < 0 or row.flow_id >= (
            relative_offsets[index] + pair_subflows[index]
        ):
            raise ScenarioError(
                f"S8 flow_id {row.flow_id} is outside the allocated pair blocks"
            )
        by_pair[index] = min(row.flow_id, by_pair.get(index, row.flow_id))
    missing = [pair for i, pair in enumerate(pairs) if i not in by_pair]
    if missing:
        raise ScenarioError(f"S8 probe corridors have no arrivals: {missing}")
    flow_ids = [by_pair[i] for i in range(probe_flows)]
    return _bundle(
        name="S8_tcp_corridor_replay",
        runtime=runtime,
        seed=seed,
        config=config,
        cities=TOP_50_CITIES,
        arrivals=arrivals,
        api=api,
        metadata={
            "probe_flow_ids": flow_ids,
            "probe_pairs": [list(pair) for pair in pairs],
            "probe_flows": probe_flows,
            "control_vis_k": control_vis_k,
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
            "reordering_and_path_switch_metrics": [
                "reordering_rate",
                "path_switch_rate",
                "steady_path_switches",
                "steady_reordered_after_switch",
                "steady_reordered_same_path",
                "reorder_given_switch_rate",
                "reorder_given_same_path_rate",
            ],
            "trace_schema": [
                "emit_time_s",
                "flow_id",
                "flow_sequence",
                "fate",
                "one_way_delay_s",
                "reordered",
            ],
            "legacy_trace_schema": [
                "t_s",
                "one_way_delay_ms",
                "delivered",
                "reordered",
                "flow_id",
            ],
            "trace_source": "_leo_core.Simulation.probe_trace after finalize",
            "linux_harness": "leo_fast.tcp_replay_linux (netns + veth + tc netem)",
            "unsupported_without_linux": (
                "Mac performs trace validation only; no TCP/netns claim is made"
            ),
        },
    )



def _shift_arrivals(rows: Sequence[Arrival], *, offset_s: float,
                    flow_id_offset: int) -> tuple[Arrival, ...]:
    if offset_s < 0.0 or not math.isfinite(offset_s):
        raise ScenarioError("phase offset must be finite and nonnegative")
    result = []
    for row in rows:
        result.append(replace(
            row,
            emit_time_s=row.emit_time_s + offset_s,
            flow_id=row.flow_id + flow_id_offset,
        ))
    return tuple(result)


def _build_s9(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    duration_s: float = 60.0,
    warmup_s: float = 10.0,
    load_mbps: float = 60.0,
    packet_bits: int = 12000,
    routing: str = "shortest_delay",
    control_vis_k: int = 2,
    flows_per_pair: int = 1,
    pairs_per_phase: int = 2,
    isl_mbps: float = _DEFAULT_ISL_MBPS,
    access_mbps: float = _DEFAULT_ACCESS_MBPS,
    gravity_alpha: float = 1.0,
    use_tide: bool = True,
    utc_start_hour: float = 0.0,
    flow_assignment: str = "round_robin",
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    warmup_s = _finite_real(warmup_s, path="warmup_s", minimum=0.0)
    if duration_s <= 0.0 or not warmup_s < duration_s:
        raise ScenarioError("S9 requires 0 <= warmup_s < duration_s")
    if duration_s <= 45.0:
        raise ScenarioError("S9 requires a duration_s > 45 s to preserve all phases")
    load_mbps = _finite_real(load_mbps, path="load_mbps", minimum=0.0)
    if load_mbps <= 0.0:
        raise ScenarioError("S9 load_mbps must be > 0")
    flow_assignment = _flow_assignment_mode(flow_assignment)
    gravity_alpha = _finite_real(gravity_alpha, path="gravity_alpha", minimum=0.0)
    if gravity_alpha <= 0.0:
        raise ScenarioError("gravity_alpha must be > 0")
    _concrete_bool(use_tide, path="use_tide")
    utc_start_hour = _finite_real(
        utc_start_hour, path="utc_start_hour", minimum=0.0, maximum=24.0
    )
    if utc_start_hour >= 24.0:
        raise ScenarioError("utc_start_hour must be in [0,24)")
    pairs_per_phase = _positive_int(pairs_per_phase, path="pairs_per_phase")
    max_pairs = min(len(_DEFAULT_TRANSATLANTIC), len(_DEFAULT_TRANSPACIFIC))
    if pairs_per_phase > max_pairs:
        raise ScenarioError(f"S9 pairs_per_phase must be in [1, {max_pairs}]")
    config = _base_config(
        runtime=runtime, seed=seed, duration_s=duration_s, api=api,
        routing=routing, warmup_s=warmup_s,
        control_vis_k=control_vis_k,
        isl_mbps=isl_mbps,
        access_mbps=access_mbps,
    )
    # Keep flow IDs disjoint by phase so the trace remains auditable.
    flows_per_pair = _positive_int(flows_per_pair, path="flows_per_pair")
    phase_stride = max(100, pairs_per_phase * flows_per_pair)
    phase1_utc_s = utc_start_hour * 3600.0
    phase2_utc_s = phase1_utc_s + 25.0
    phase3_utc_s = phase1_utc_s + 45.0
    phase3_duration_s = max(0.0, duration_s - 45.0)
    if max_subflow_mbps is None:
        phase1_offset = 0
        phase2_offset = phase_stride
        phase3_offset = 2 * phase_stride
    else:
        phase1_layout = _corridor_subflow_layout(
            cities=TOP_50_CITIES,
            pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
            total_mbps=load_mbps,
            duration_s=25.0,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=phase1_utc_s,
            flows_per_pair=flows_per_pair,
            max_subflow_mbps=max_subflow_mbps,
        )
        phase2_layout = _corridor_subflow_layout(
            cities=TOP_50_CITIES,
            pairs=_DEFAULT_TRANSPACIFIC[:pairs_per_phase],
            total_mbps=3.0 * load_mbps,
            duration_s=20.0,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=phase2_utc_s,
            flows_per_pair=flows_per_pair,
            max_subflow_mbps=max_subflow_mbps,
        )
        control2_layout = _corridor_subflow_layout(
            cities=TOP_50_CITIES,
            pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
            total_mbps=load_mbps,
            duration_s=20.0,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=phase2_utc_s,
            flows_per_pair=flows_per_pair,
            max_subflow_mbps=max_subflow_mbps,
        )
        burst2_layout = _corridor_subflow_layout(
            cities=TOP_50_CITIES,
            pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
            total_mbps=3.0 * load_mbps,
            duration_s=20.0,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=phase2_utc_s,
            flows_per_pair=flows_per_pair,
            max_subflow_mbps=max_subflow_mbps,
        )
        phase3_layout = _corridor_subflow_layout(
            cities=TOP_50_CITIES,
            pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
            total_mbps=load_mbps,
            duration_s=phase3_duration_s,
            gravity_alpha=gravity_alpha,
            use_tide=use_tide,
            utc_start_s=phase3_utc_s,
            flows_per_pair=flows_per_pair,
            max_subflow_mbps=max_subflow_mbps,
        )
        phase1_offset = 0
        phase2_offset = sum(phase1_layout[0])
        phase2_total = max(
            sum(phase2_layout[0]),
            sum(control2_layout[0]),
            sum(burst2_layout[0]),
        )
        phase3_offset = phase2_offset + phase2_total
        if phase3_offset + sum(phase3_layout[0]) >= 2**32:
            raise ScenarioError(
                "S9 flow layout exceeds the native flow-id range"
            )
    phase1 = _corridor_arrivals(
        cities=TOP_50_CITIES, pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
        total_mbps=load_mbps, duration_s=25.0, packet_bits=packet_bits,
        rng=_rng(seed, "S9_hotspot_shift_overflow", "phase1"),
        flow_id_offset=phase1_offset,
        gravity_alpha=gravity_alpha, use_tide=use_tide,
        utc_start_s=phase1_utc_s,
        flows_per_pair=flows_per_pair,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S9_hotspot_shift_overflow", "phase1_flow"),
        max_subflow_mbps=max_subflow_mbps,
    )
    phase2 = _corridor_arrivals(
        cities=TOP_50_CITIES, pairs=_DEFAULT_TRANSPACIFIC[:pairs_per_phase],
        total_mbps=3.0 * load_mbps, duration_s=20.0, packet_bits=packet_bits,
        rng=_rng(seed, "S9_hotspot_shift_overflow", "phase2"),
        flow_id_offset=phase2_offset, flows_per_pair=flows_per_pair,
        gravity_alpha=gravity_alpha, use_tide=use_tide,
        utc_start_s=phase2_utc_s,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S9_hotspot_shift_overflow", "phase2_flow"),
        max_subflow_mbps=max_subflow_mbps,
    )
    phase3 = _corridor_arrivals(
        cities=TOP_50_CITIES, pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
        total_mbps=load_mbps, duration_s=phase3_duration_s,
        packet_bits=packet_bits,
        rng=_rng(seed, "S9_hotspot_shift_overflow", "phase3"),
        flow_id_offset=phase3_offset, flows_per_pair=flows_per_pair,
        gravity_alpha=gravity_alpha, use_tide=use_tide,
        utc_start_s=phase3_utc_s,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S9_hotspot_shift_overflow", "phase3_flow"),
        max_subflow_mbps=max_subflow_mbps,
    )
    control_phase2 = _corridor_arrivals(
        cities=TOP_50_CITIES, pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
        total_mbps=load_mbps, duration_s=20.0, packet_bits=packet_bits,
        rng=_rng(seed, "S9_hotspot_shift_overflow", "phase2"),
        flow_id_offset=phase2_offset, flows_per_pair=flows_per_pair,
        gravity_alpha=gravity_alpha, use_tide=use_tide,
        utc_start_s=phase2_utc_s,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S9_hotspot_shift_overflow", "phase2_flow"),
        max_subflow_mbps=max_subflow_mbps,
    )
    burst_phase2 = _corridor_arrivals(
        cities=TOP_50_CITIES, pairs=_DEFAULT_TRANSATLANTIC[:pairs_per_phase],
        total_mbps=3.0 * load_mbps, duration_s=20.0, packet_bits=packet_bits,
        rng=_rng(seed, "S9_hotspot_shift_overflow", "phase2"),
        flow_id_offset=phase2_offset, flows_per_pair=flows_per_pair,
        gravity_alpha=gravity_alpha, use_tide=use_tide,
        utc_start_s=phase2_utc_s,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S9_hotspot_shift_overflow", "phase2_flow"),
        max_subflow_mbps=max_subflow_mbps,
    )
    arrivals = tuple(sorted(
        phase1 + _shift_arrivals(phase2, offset_s=25.0, flow_id_offset=0)
        + _shift_arrivals(phase3, offset_s=45.0, flow_id_offset=0),
        key=lambda row: (row.emit_time_s, row.flow_id, row.src_cell, row.dst_cell),
    ))
    control = _bundle(
        name="S9_hotspot_shift_overflow", runtime=runtime, seed=seed, config=config,
        cities=TOP_50_CITIES,
        arrivals=phase1 + _shift_arrivals(control_phase2, offset_s=25.0, flow_id_offset=0)
            + _shift_arrivals(phase3, offset_s=45.0, flow_id_offset=0),
        api=api, metadata={
            "arm": "atlantic_no_shift",
            "arm_name": "atlantic_no_shift",
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
        },
    )
    burst = _bundle(
        name="S9_hotspot_shift_overflow", runtime=runtime, seed=seed, config=config,
        cities=TOP_50_CITIES,
        arrivals=phase1 + _shift_arrivals(burst_phase2, offset_s=25.0, flow_id_offset=0)
            + _shift_arrivals(phase3, offset_s=45.0, flow_id_offset=0),
        api=api, metadata={
            "arm": "atlantic_burst",
            "arm_name": "atlantic_burst",
            "phase_windows_s": {
                "atlantic_hotspot": [0.0, 25.0],
                "atlantic_burst_3x": [25.0, 45.0],
                "recovery": [45.0, duration_s],
            },
            "warmup_s": warmup_s,
            "load_mbps": load_mbps,
            "phase2_overflow_multiplier": 3.0,
            "phase_flow_id_bases": [phase1_offset, phase2_offset, phase3_offset],
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
        },
    )
    return _bundle(
        name="S9_hotspot_shift_overflow", runtime=runtime, seed=seed,
        config=config, cities=TOP_50_CITIES, arrivals=arrivals, api=api,
        variants=(control, burst),
        metadata={
            "arm": "default",
            "arm_name": "default",
            "phase_windows_s": {
                "atlantic_hotspot": [0.0, 25.0],
                "pacific_overflow_3x": [25.0, 45.0],
                "recovery": [45.0, duration_s],
            },
            "warmup_s": warmup_s,
            "load_mbps": load_mbps,
            "phase2_overflow_multiplier": 3.0,
            "phase_flow_id_bases": [phase1_offset, phase2_offset, phase3_offset],
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
        },
    )


def _build_s10(
    runtime: _SpaceRuntime,
    api: Any,
    *,
    seed: int,
    requested_arm: str | None = None,
    duration_s: float = 60.0,
    warmup_s: float = 10.0,
    load_mbps: float = 60.0,
    packet_bits: int = 12000,
    routing: str = "shortest_delay",
    control_vis_k: int = 2,
    flows_per_pair: int = 1,
    isl_mbps: float = _DEFAULT_ISL_MBPS,
    access_mbps: float = _DEFAULT_ACCESS_MBPS,
    flow_assignment: str = "round_robin",
    max_subflow_mbps: float | None = None,
) -> ScenarioBundle:
    duration_s = _finite_real(duration_s, path="duration_s", minimum=0.0)
    warmup_s = _finite_real(warmup_s, path="warmup_s", minimum=0.0)
    if duration_s <= 0.0 or not warmup_s < duration_s:
        raise ScenarioError("S10 requires 0 <= warmup_s < duration_s")
    load_mbps = _finite_real(load_mbps, path="load_mbps", minimum=0.0)
    if load_mbps <= 0.0:
        raise ScenarioError("S10 load_mbps must be > 0")
    flow_assignment = _flow_assignment_mode(flow_assignment)
    t_start = warmup_s + 0.20 * (duration_s - warmup_s)
    t_end = warmup_s + 0.60 * (duration_s - warmup_s)
    config = _base_config(
        runtime=runtime, seed=seed, duration_s=duration_s, api=api,
        routing=routing, warmup_s=warmup_s,
        control_vis_k=control_vis_k,
        isl_mbps=isl_mbps,
        access_mbps=access_mbps,
    )
    flows_per_pair = _positive_int(flows_per_pair, path="flows_per_pair")
    if max_subflow_mbps is None:
        flood_flow_id_base = max(
            1000, len(_DEFAULT_LONG_HAUL) * flows_per_pair
        )
    else:
        normal_layout = _corridor_subflow_layout(
            cities=TOP_50_CITIES,
            pairs=_DEFAULT_LONG_HAUL,
            total_mbps=load_mbps,
            duration_s=duration_s,
            flows_per_pair=flows_per_pair,
            max_subflow_mbps=max_subflow_mbps,
        )
        flood_flow_id_base = sum(normal_layout[0])
    normal = _corridor_arrivals(
        cities=TOP_50_CITIES, pairs=_DEFAULT_LONG_HAUL,
        total_mbps=load_mbps, duration_s=duration_s, packet_bits=packet_bits,
        rng=_rng(seed, "S10_solar_rain_lfa", "normal"),
        flow_id_offset=0,
        flows_per_pair=flows_per_pair,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S10_solar_rain_lfa", "normal_flow"),
        max_subflow_mbps=max_subflow_mbps,
    )
    sector_outages, sector_meta = _regional_damage_outages(
        runtime=runtime, topology_kind=str(config["orbit"]["topology_kind"]),
        config=config, duration_s=duration_s, warmup_s=warmup_s,
        node_fraction=0.10, region_lat_deg=-6.2088, region_lon_deg=106.8456,
        region_radius_deg=40.0,
    )
    gsl_ids = _city_index(TOP_50_CITIES)
    sun_outages = list(sector_outages)
    for city in ("jakarta", "singapore", "manila"):
        sun_outages.append(Outage("gsl", gsl_ids[city], t_start, t_end, 0.60))
    sun_outages.sort(key=lambda row: (row.t_start, row.target_id, row.t_end))
    flood_window_s = t_end - t_start
    flood = _corridor_arrivals(
        cities=TOP_50_CITIES, pairs=_DEFAULT_TRANSPACIFIC[:2],
        total_mbps=2.0 * load_mbps, duration_s=flood_window_s,
        packet_bits=packet_bits,
        rng=_rng(seed, "S10_solar_rain_lfa", "lfa"),
        flow_id_offset=flood_flow_id_base, flows_per_pair=flows_per_pair,
        flow_assignment=flow_assignment,
        flow_rng=_rng(seed, "S10_solar_rain_lfa", "lfa_flow"),
        max_subflow_mbps=max_subflow_mbps,
    )
    flood = _shift_arrivals(flood, offset_s=t_start, flow_id_offset=0)
    lfa = _bundle(
        name="S10_solar_rain_lfa", runtime=runtime, seed=seed, config=config,
        cities=TOP_50_CITIES,
        arrivals=tuple(sorted(normal + flood,
                              key=lambda row: (row.emit_time_s, row.flow_id))),
        api=api,
        metadata={
            "arm": "lfa_flood",
            "fault_window_s": [t_start, t_end],
            "warmup_s": warmup_s,
            "flood_multiplier": 2.0,
            "flood_corridor": [list(pair) for pair in _DEFAULT_TRANSPACIFIC[:2]],
            "flood_flow_id_base": flood_flow_id_base,
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
        },
    )
    control = _bundle(
        name="S10_solar_rain_lfa", runtime=runtime, seed=seed, config=config,
        cities=TOP_50_CITIES, arrivals=normal, api=api,
        metadata={
            "arm": "no_disturbance",
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
        },
    )
    if requested_arm == "sun_rain_lfa_flood":
        return _bundle(
            name="S10_solar_rain_lfa", runtime=runtime, seed=seed, config=config,
            cities=TOP_50_CITIES,
            arrivals=tuple(sorted(normal + flood, key=lambda row: (row.emit_time_s, row.flow_id))),
            outages=tuple(sun_outages), api=api,
            metadata={
                "arm": "sun_rain_lfa_flood",
                "arm_name": "sun_rain_lfa_flood",
                "fault_window_s": [t_start, t_end],
                "warmup_s": warmup_s,
                "flood_multiplier": 2.0,
                "flood_corridor": [list(pair) for pair in _DEFAULT_TRANSPACIFIC[:2]],
                "flood_flow_id_base": flood_flow_id_base,
                "flows_per_pair": flows_per_pair,
                "flow_assignment": flow_assignment,
                "compound_disturbance": True,
                **sector_meta,
            },
        )
    legacy = _bundle(
        name="S10_solar_rain_lfa", runtime=runtime, seed=seed, config=config,
        cities=TOP_50_CITIES, arrivals=normal, outages=tuple(sun_outages),
        api=api, variants=(lfa, control), metadata={
            "arm": "sun_rain_correlated",
            "arm_name": "sun_rain_correlated",
            "fault_window_s": [t_start, t_end],
            "warmup_s": warmup_s,
            "flows_per_pair": flows_per_pair,
            "flow_assignment": flow_assignment,
            "variants": ["sun_rain_correlated", "lfa_flood", "no_disturbance"],
            "optional_arms": ["sun_rain_lfa_flood"],
            **sector_meta,
        },
    )
    return legacy if requested_arm is None else legacy.variant(requested_arm)

_SCENARIO_NAMES = (
    "S1_gravity_corridor",
    "S2_microburst_aqm",
    "S3_regional_surge",
    "S4_aoi_oscillation",
    "S5_reconfig_3isl",
    "S6_outage_resilience",
    "S7_onboard_compute",
    "S8_tcp_corridor_replay",
    "S9_hotspot_shift_overflow",
    "S10_solar_rain_lfa",
)

_COMMON_OVERRIDES = frozenset(
    {
        "seed",
        "duration_s",
        "warmup_s",
        "routing",
        "packet_bits",
        "tle_path",
        "start_utc",
        "ephemeris_dt_s",
        "ephemeris_max_neighbors",
        "ephemeris_max_isl_km",
        "ephemeris_topology_mode",
        "min_isl_clearance_km",
        "max_subflow_mbps",
        "config_api",
        "port_permutation_seed",
    }
)
_SCENARIO_OVERRIDES: dict[str, frozenset[str]] = {
    "S1_gravity_corridor": frozenset(
        {
            "load_mbps",
            "corridor_pairs",
            "cities_csv",
            "gravity_alpha",
            "use_tide",
            "isl_mbps",
            "access_mbps",
            "control_vis_k",
            "utc_start_hour",
            "flows_per_pair",
            "flows_per_corridor",
            "packets_per_flowlet",
            "flow_assignment",
        }
    ),
    "S2_microburst_aqm": frozenset(
        {
            "flow_count",
            "isl_mbps",
            "access_mbps",
            "elephant_fraction",
            "elephant_total_mbps",
            "mice_peak_mbps",
            "pareto_alpha",
            "mean_on_s",
        }
    ),
    "S3_regional_surge": frozenset(
        {
            "load_mbps",
            "surge_start_s",
            "surge_end_s",
            "surge_multiplier",
            "hotspot_cells",
            "gateway_cell",
            "bottleneck",
            "paired_traffic",
            "control_vis_k",
            "isl_mbps",
            "access_mbps",
            "shared_gateway_rate_bps",
            "gravity_alpha",
            "utc_start_hour",
            "flows_per_pair",
            "flow_assignment",
        }
    ),
    "S4_aoi_oscillation": frozenset(
        {"load_mbps", "intervals_s", "triggers", "routing", "isl_mbps", "access_mbps"}
    ),
    "S5_reconfig_3isl": frozenset(
        {
            "load_mbps",
            "isl_mbps",
            "access_mbps",
            "sync_handover_interval_s",
            "handover_blackout_s",
            "polar_lat_threshold_deg",
            "control_vis_k",
            "planes",
            "inclination_deg",
            "corridor_pairs",
        }
    ),
    "S6_outage_resilience": frozenset(
        {
            "load_mbps",
            "failure_rate_per_s",
            "random_target_count",
            "node_fraction",
            "region_lat_deg",
            "region_lon_deg",
            "region_radius_deg",
            "region_selection_mode",
            "control_vis_k",
            "flows_per_pair",
            "isl_mbps",
            "access_mbps",
            "outage_profile",
            "od_profile",
            "flicker_rate_per_s",
            "flicker_min_s",
            "flicker_max_s",
            "rain_lat_deg",
            "rain_lon_deg",
            "rain_radius_deg",
            "rain_min_scale",
            "rain_step_s",
            "rain_drift_deg_per_s",
            "rain_start_s",
            "rain_end_s",
            "outage_planes",
            "outage_plane_start",
            "outage_start_s",
            "outage_end_s",
            "asym_fraction",
            "asym_min_scale",
            "access_rate_model",
            "corridor_pairs",
            "gravity_alpha",
            "use_tide",
            "utc_start_hour",
            "flow_assignment",
        }
    ),
    "S7_onboard_compute": frozenset({"load_mbps", "isl_mbps", "access_mbps"}),
    "S8_tcp_corridor_replay": frozenset(
        {
            "load_mbps",
            "probe_flows",
            "isl_mbps",
            "access_mbps",
            "control_vis_k",
            "flows_per_pair",
            "flow_assignment",
        }
    ),
    "S9_hotspot_shift_overflow": frozenset(
        {
            "load_mbps",
            "control_vis_k",
            "flows_per_pair",
            "pairs_per_phase",
            "isl_mbps",
            "access_mbps",
            "gravity_alpha",
            "use_tide",
            "utc_start_hour",
            "flow_assignment",
        }
    ),
    "S10_solar_rain_lfa": frozenset(
        {
            "load_mbps",
            "control_vis_k",
            "flows_per_pair",
            "isl_mbps",
            "access_mbps",
            "flow_assignment",
        }
    ),
}
_BUILDERS: dict[str, Callable[..., ScenarioBundle]] = {
    "S1_gravity_corridor": _build_s1,
    "S2_microburst_aqm": _build_s2,
    "S3_regional_surge": _build_s3,
    "S4_aoi_oscillation": _build_s4,
    "S5_reconfig_3isl": _build_s5,
    "S6_outage_resilience": _build_s6,
    "S7_onboard_compute": _build_s7,
    "S8_tcp_corridor_replay": _build_s8,
    "S9_hotspot_shift_overflow": _build_s9,
    "S10_solar_rain_lfa": _build_s10,
}


def validate_scenario_overrides(name: str, overrides: Mapping[str, Any]) -> None:
    """Validate cheap, scenario-wide constraints before building a trace."""
    if name not in _BUILDERS:
        raise ScenarioError(f"unknown scenario {name!r}; choices={_SCENARIO_NAMES}")
    if name == "S6_outage_resilience" and overrides.get("outage_profile", "default") not in _S6_OUTAGE_PROFILES:
        raise ScenarioError("invalid S6 outage_profile, select regional_damage as an arm")
    if (
        name == "S6_outage_resilience"
        and overrides.get("od_profile", "default")
        not in ("default", "transpolar")
    ):
        raise ScenarioError("invalid S6 od_profile, select default or transpolar")
    if name == "S6_outage_resilience":
        if "outage_planes" in overrides:
            value = overrides["outage_planes"]
            if type(value) is not int or not 1 <= value <= 12:
                raise ScenarioError("outage_planes must be an integer in [1, 12]")
        if "outage_plane_start" in overrides:
            value = overrides["outage_plane_start"]
            if type(value) is not int or value < 0:
                raise ScenarioError("outage_plane_start must be a non-negative integer")
        if "asym_fraction" in overrides:
            _finite_real(
                overrides["asym_fraction"],
                path="asym_fraction",
                minimum=0.0,
                maximum=0.5,
            )
        if "asym_min_scale" in overrides:
            _finite_real(
                overrides["asym_min_scale"],
                path="asym_min_scale",
                minimum=0.05,
                maximum=0.95,
            )
    allowed = set(_COMMON_OVERRIDES) | set(_SCENARIO_OVERRIDES[name])
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ScenarioError(f"unknown overrides for {name}: {', '.join(unknown)}")
    if "access_mbps" in overrides and overrides["access_mbps"] is not None:
        _finite_real(overrides["access_mbps"], path="access_mbps", minimum=1.0, maximum=1000.0)
    if "flow_assignment" in overrides:
        _flow_assignment_mode(overrides["flow_assignment"])
    if "port_permutation_seed" in overrides:
        seed = overrides["port_permutation_seed"]
        if type(seed) is not int or seed < 0:
            raise ScenarioError("port_permutation_seed must be a non-negative integer")
    if "max_subflow_mbps" in overrides and overrides["max_subflow_mbps"] is not None:
        value = _finite_real(
            overrides["max_subflow_mbps"], path="max_subflow_mbps", minimum=0.0
        )
        if value <= 0.0:
            raise ScenarioError("max_subflow_mbps must be > 0")
    if "ephemeris_topology_mode" in overrides:
        mode = overrides["ephemeris_topology_mode"]
        if not isinstance(mode, str) or mode not in ("knn_legacy", "orbital_grid"):
            raise ScenarioError(
                "ephemeris_topology_mode must be 'knn_legacy' or 'orbital_grid'"
            )
    if "min_isl_clearance_km" in overrides:
        _finite_real(
            overrides["min_isl_clearance_km"],
            path="min_isl_clearance_km",
            minimum=0.0,
        )


def build_scenario(
    name: str,
    scale: str = "tier1_66",
    seed: int = 7,
    *, requested_arm: str | None = None,
    **overrides: Any,
) -> ScenarioBundle:
    """Build one deterministic scenario bundle.

    Unknown overrides, invalid cross-field combinations, rates below 100 Mbps,
    and missing V2-E interface names fail loudly.  Tier-3 requires ``tle_path``.
    """

    validate_scenario_overrides(name, overrides)
    if type(seed) is not int or seed < 0:
        raise ScenarioError("seed must be a non-negative integer")
    api = _require_config_api(overrides.get("config_api"))
    builder = _BUILDERS[name]
    requested_duration = (
        overrides["duration_s"] if "duration_s" in overrides
        else signature(builder).parameters["duration_s"].default
    )
    duration_s = _finite_real(requested_duration, path="duration_s", minimum=0.0)
    if duration_s <= 0.0:
        raise ScenarioError("duration_s must be > 0")
    if "packet_bits" in overrides:
        _positive_int(overrides["packet_bits"], path="packet_bits")
    if "warmup_s" in overrides:
        _finite_real(overrides["warmup_s"], path="warmup_s", minimum=0.0)
    ephemeris_dt_s = _finite_real(
        overrides.get("ephemeris_dt_s", 1.0), path="ephemeris_dt_s", minimum=0.0
    )
    if ephemeris_dt_s <= 0.0:
        raise ScenarioError("ephemeris_dt_s must be > 0")
    ephemeris_max_neighbors_raw = overrides.get("ephemeris_max_neighbors", 4)
    if type(ephemeris_max_neighbors_raw) is not int or not 1 <= ephemeris_max_neighbors_raw <= 4:
        raise ScenarioError("ephemeris_max_neighbors must be an integer in [1,4]")
    ephemeris_max_isl_km = _finite_real(
        overrides.get("ephemeris_max_isl_km", 6000.0),
        path="ephemeris_max_isl_km",
        minimum=0.0,
    )
    if ephemeris_max_isl_km <= 0.0:
        raise ScenarioError("ephemeris_max_isl_km must be > 0")
    ephemeris_topology_mode = overrides.get(
        "ephemeris_topology_mode", "knn_legacy"
    )
    if (
        not isinstance(ephemeris_topology_mode, str)
        or ephemeris_topology_mode not in ("knn_legacy", "orbital_grid")
    ):
        raise ScenarioError(
            "ephemeris_topology_mode must be 'knn_legacy' or 'orbital_grid'"
        )
    min_isl_clearance_km = _finite_real(
        overrides.get("min_isl_clearance_km", 0.0),
        path="min_isl_clearance_km",
        minimum=0.0,
    )
    runtime = _runtime_for_scale(
        scale,
        tle_path=overrides.get("tle_path"),
        start_utc=overrides.get("start_utc"),
        ephemeris_dt_s=ephemeris_dt_s,
        ephemeris_max_neighbors=ephemeris_max_neighbors_raw,
        ephemeris_max_isl_km=ephemeris_max_isl_km,
        duration_hint_s=duration_s,
        ephemeris_topology_mode=ephemeris_topology_mode,
        min_isl_clearance_km=min_isl_clearance_km,
    )
    builder_overrides = {
        key: value
        for key, value in overrides.items()
        if key not in {
            "config_api",
            "seed",
            "tle_path",
            "start_utc",
            "ephemeris_dt_s",
            "ephemeris_max_neighbors",
            "ephemeris_max_isl_km",
            "ephemeris_topology_mode",
            "min_isl_clearance_km",
            "port_permutation_seed",
        }
    }
    if builder in (_build_s7, _build_s10) or (
        name == "S3_regional_surge" and requested_arm == "no_surge"
    ):
        bundle = builder(
            runtime, api, seed=seed, requested_arm=requested_arm, **builder_overrides
        )
    else:
        bundle = builder(runtime, api, seed=seed, **builder_overrides)
        if requested_arm is not None:
            bundle = bundle.variant(requested_arm)
    port_seed = int(overrides.get("port_permutation_seed", 0))
    if port_seed > 0:
        bundle = _apply_port_permutation(bundle, port_seed)
    return bundle


def validate_native_probe_trace(rows: Sequence[NativeProbeTraceRow]) -> None:
    """Validate immutable native probe rows without inventing missing timings."""

    if not rows:
        raise ScenarioError("native probe trace must contain at least one row")
    previous_time = -math.inf
    seen_sequences: set[tuple[int, int]] = set()
    for index, row in enumerate(rows):
        if not math.isfinite(row.emit_time_s) or row.emit_time_s < 0.0:
            raise ScenarioError(f"probe[{index}].emit_time_s is invalid")
        if row.emit_time_s < previous_time:
            raise ScenarioError(f"probe[{index}] is not in emission order")
        previous_time = row.emit_time_s
        if type(row.flow_id) is not int or row.flow_id < 0:
            raise ScenarioError(f"probe[{index}].flow_id is invalid")
        if type(row.flow_sequence) is not int or row.flow_sequence < 0:
            raise ScenarioError(f"probe[{index}].flow_sequence is invalid")
        sequence_key = (row.flow_id, row.flow_sequence)
        if sequence_key in seen_sequences:
            raise ScenarioError(f"probe[{index}] duplicates an immutable flow sequence")
        seen_sequences.add(sequence_key)
        if row.fate not in _NATIVE_PROBE_FATES:
            raise ScenarioError(f"probe[{index}].fate is unknown: {row.fate!r}")
        if type(row.reordered) is not bool:
            raise ScenarioError(f"probe[{index}].reordered must be a concrete bool")
        if row.fate == "delivered":
            if (
                row.one_way_delay_s is None
                or not math.isfinite(row.one_way_delay_s)
                or row.one_way_delay_s < 0.0
            ):
                raise ScenarioError(
                    f"probe[{index}] delivered fate requires a finite one-way delay"
                )
        elif row.one_way_delay_s is not None:
            raise ScenarioError(
                f"probe[{index}] non-delivered fate must keep delay null"
            )
        elif row.reordered:
            raise ScenarioError(
                f"probe[{index}] non-delivered fate cannot be marked reordered"
            )


def _native_probe_rows(samples: Sequence[Any]) -> tuple[NativeProbeTraceRow, ...]:
    rows: list[NativeProbeTraceRow] = []
    for sample in samples:
        fate = getattr(sample.fate, "name", None)
        if fate is None:
            fate = str(sample.fate).rsplit(".", 1)[-1].lower()
        rows.append(
            NativeProbeTraceRow(
                emit_time_s=float(sample.emit_time_s),
                flow_id=int(sample.flow_id),
                flow_sequence=int(sample.flow_sequence),
                fate=str(fate),
                one_way_delay_s=(
                    None
                    if sample.one_way_delay_s is None
                    else float(sample.one_way_delay_s)
                ),
                reordered=bool(sample.reordered),
            )
        )
    result_rows = tuple(rows)
    validate_native_probe_trace(result_rows)
    return result_rows


def run_native_probe_trace(
    bundle: ScenarioBundle,
    *,
    core: Any | None = None,
    config_api: Any | None = None,
    flow_ids: Sequence[int] | None = None,
    all_flows: bool = False,
    flat_weights: Any | None = None,
) -> NativeProbeTraceRun:
    """Run one bundle through native probe tracing and return immutable evidence."""

    if not isinstance(bundle, ScenarioBundle):
        raise ScenarioError("run_native_probe_trace requires a ScenarioBundle")
    if core is None:
        try:
            core = importlib.import_module("_leo_core")
        except ImportError as exc:
            raise ScenarioError(
                "native probe tracing requires the _leo_core extension"
            ) from exc
    if type(all_flows) is not bool:
        raise ScenarioError("all_flows must be a concrete bool")
    if flow_ids is not None:
        if all_flows:
            raise ScenarioError("flow_ids and all_flows are mutually exclusive")
        selected = tuple(flow_ids)
        if not selected:
            raise ScenarioError("explicit flow_ids must not be empty")
    else:
        declared = tuple(bundle.metadata.get("probe_flow_ids", ()))
        if declared:
            selected = declared
        elif all_flows:
            selected = tuple(sorted({row.flow_id for row in bundle.arrivals}))
        else:
            raise ScenarioError(
                "flow_ids=None requires declared probe_flow_ids or all_flows=True"
            )
    if not selected or any(type(item) is not int or item < 0 for item in selected):
        raise ScenarioError("flow_ids must select one or more non-negative integers")
    if len(set(selected)) != len(selected):
        raise ScenarioError("flow_ids must be distinct")

    api = _require_config_api(config_api)
    native = bundle.to_native_inputs(core=core, config_api=api)
    bound = native["config"]
    topology = None if bundle.topology is None else bundle.topology.to_native(core)
    simulation_cls = getattr(core, "Simulation", None)
    if simulation_cls is None:
        raise ScenarioError("_leo_core must expose Simulation")
    try:
        simulation = simulation_cls(
            bound.sim_config,
            native["cells"],
            native["arrivals"],
            native["outages"],
            bound.routing_kind,
            bound.learning_config,
            ephemeris=native["ephemeris"],
            topology=topology,
        )
        set_probe_flows = getattr(simulation, "set_probe_flows")
        probe_trace = getattr(simulation, "probe_trace")
    except (AttributeError, TypeError) as exc:
        raise ScenarioError(
            "native Simulation lacks the required probe trace interface"
        ) from exc
    mode = bound.normalized["learning"]["mode"]
    if mode == "train" or (mode == "frozen") != (flat_weights is not None):
        raise ScenarioError("probe tracing requires an analytic policy or a frozen policy with weights")
    if flat_weights is not None:
        simulation.sync_weights(flat_weights)
    set_probe_flows(selected)
    simulation.run_until(bundle.config["duration_s"])
    summary = simulation.finalize()
    result_rows = _native_probe_rows(probe_trace())
    return NativeProbeTraceRun(
        rows=result_rows,
        summary=summary,
        flow_ids=tuple(selected),
        data_digest=bundle.data_digest(),
        trace_digest=bundle.trace_digest(),
    )


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    return value


def write_native_probe_trace(
    evidence: NativeProbeTraceRun | Sequence[NativeProbeTraceRow],
    path: str | Path,
    *,
    format: str | None = None,
) -> Path:
    """Write native probe evidence as strict JSON or CSV with null delays."""

    if isinstance(evidence, NativeProbeTraceRun):
        rows = evidence.rows
        payload_rows = [row.as_mapping() for row in rows]
        header = {
            "schema": "leo-native-probe-trace-v1",
            "flow_ids": list(evidence.flow_ids),
            "data_digest": evidence.data_digest,
            "trace_digest": evidence.trace_digest,
            "summary": _json_safe_value(evidence.summary),
            "rows": payload_rows,
        }
    else:
        rows = tuple(evidence)
        payload_rows = [row.as_mapping() for row in rows]
        header = {
            "schema": "leo-native-probe-trace-v1",
            "flow_ids": sorted({row.flow_id for row in rows}),
            "rows": payload_rows,
        }
    validate_native_probe_trace(rows)
    destination = Path(path)
    chosen = (format or destination.suffix.lstrip(".")).lower()
    if chosen not in ("json", "csv"):
        raise ScenarioError("probe trace output format must be json or csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if chosen == "json":
        destination.write_text(
            json.dumps(header, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    else:
        columns = [
            "emit_time_s",
            "flow_id",
            "flow_sequence",
            "fate",
            "one_way_delay_s",
            "reordered",
        ]
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in payload_rows:
                csv_row = dict(row)
                csv_row["one_way_delay_s"] = (
                    "" if row["one_way_delay_s"] is None else row["one_way_delay_s"]
                )
                csv_row["reordered"] = "true" if row["reordered"] else "false"
                writer.writerow(csv_row)
    return destination


def load_native_probe_trace(path: str | Path) -> tuple[NativeProbeTraceRow, ...]:
    """Load strict native probe JSON/CSV and reject fabricated non-delivery delays."""

    source = Path(path)
    suffix = source.suffix.lower()
    try:
        if suffix == ".json":
            payload = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(payload, Mapping):
                raise ScenarioError("native probe JSON must be an object")
            if payload.get("schema") != "leo-native-probe-trace-v1":
                raise ScenarioError("native probe JSON schema is invalid")
            raw_rows = payload.get("rows")
            if not isinstance(raw_rows, list):
                raise ScenarioError("native probe JSON rows must be a list")
        elif suffix == ".csv":
            with source.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                required = {
                    "emit_time_s",
                    "flow_id",
                    "flow_sequence",
                    "fate",
                    "one_way_delay_s",
                    "reordered",
                }
                if reader.fieldnames is None or set(reader.fieldnames) != required:
                    raise ScenarioError(
                        f"native probe CSV requires exactly {sorted(required)}"
                    )
                raw_rows = list(reader)
        else:
            raise ScenarioError("native probe trace format must be .json or .csv")
    except OSError as exc:
        raise ScenarioError(f"cannot read native probe trace {source}: {exc}") from exc

    csv_text = suffix == ".csv"
    rows: list[NativeProbeTraceRow] = []
    for index, raw in enumerate(raw_rows):
        if not isinstance(raw, Mapping):
            raise ScenarioError(f"probe[{index}] must be a mapping")
        try:
            delay_value = raw["one_way_delay_s"]
            delay = (
                None
                if delay_value in (None, "")
                else float(delay_value)
            )
            rows.append(
                NativeProbeTraceRow(
                    emit_time_s=float(raw["emit_time_s"]),
                    flow_id=_parse_complete_integer(
                        raw["flow_id"],
                        path=f"probe[{index}].flow_id",
                        csv_text=csv_text,
                    ),
                    flow_sequence=_parse_complete_integer(
                        raw["flow_sequence"],
                        path=f"probe[{index}].flow_sequence",
                        csv_text=csv_text,
                    ),
                    fate=str(raw["fate"]),
                    one_way_delay_s=delay,
                    reordered=_parse_bool(
                        raw["reordered"], path=f"probe[{index}].reordered"
                    ),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ScenarioError(f"invalid native probe row {index}: {exc}") from exc
    result = tuple(rows)
    validate_native_probe_trace(result)
    return result


def _parse_complete_integer(
    value: Any,
    *,
    path: str,
    csv_text: bool,
) -> int:
    """Parse a complete non-negative integer without float/string coercion."""

    if type(value) is int:
        result = value
    elif csv_text and isinstance(value, str) and re.fullmatch(r"(?:0|[1-9][0-9]*)", value):
        result = int(value)
    else:
        raise ScenarioError(
            f"{path} must be a complete non-negative integer, got {value!r}"
        )
    if result < 0:
        raise ScenarioError(f"{path} must be non-negative")
    return result


def _parse_bool(value: Any, *, path: str) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ScenarioError(f"{path} must be true/false")


def validate_replay_trace(rows: Sequence[ReplayTraceRow]) -> None:
    if not rows:
        raise ScenarioError("replay trace must contain at least one row")
    previous = -math.inf
    for index, row in enumerate(rows):
        if not math.isfinite(row.t_s) or row.t_s < 0:
            raise ScenarioError(f"trace[{index}].t_s must be finite and non-negative")
        if row.t_s < previous:
            raise ScenarioError(f"trace[{index}].t_s is not monotonic")
        previous = row.t_s
        if not math.isfinite(row.one_way_delay_ms) or row.one_way_delay_ms < 0:
            raise ScenarioError(f"trace[{index}].one_way_delay_ms is invalid")
        if type(row.delivered) is not bool or type(row.reordered) is not bool:
            raise ScenarioError(f"trace[{index}] booleans must be concrete bools")
        if not row.delivered and row.reordered:
            raise ScenarioError(f"trace[{index}] cannot be dropped and reordered")
        if row.flow_id is not None and (type(row.flow_id) is not int or row.flow_id < 0):
            raise ScenarioError(f"trace[{index}].flow_id is invalid")


def load_replay_trace(path: str | Path) -> tuple[ReplayTraceRow, ...]:
    source = Path(path)
    suffix = source.suffix.lower()
    try:
        if suffix == ".json":
            payload = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                payload = payload.get("rows")
            if not isinstance(payload, list):
                raise ScenarioError("JSON replay trace must be a list or {'rows': [...]}")
        elif suffix == ".csv":
            with source.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                required = {"t_s", "one_way_delay_ms", "delivered", "reordered"}
                if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                    raise ScenarioError(f"CSV replay trace requires columns {sorted(required)}")
                payload = list(reader)
        else:
            raise ScenarioError("replay trace format must be .json or .csv")
    except OSError as exc:
        raise ScenarioError(f"cannot read replay trace {source}: {exc}") from exc
    csv_text = suffix == ".csv"
    rows: list[ReplayTraceRow] = []
    for index, raw in enumerate(payload):
        if not isinstance(raw, Mapping):
            raise ScenarioError(f"trace[{index}] must be a mapping")
        try:
            flow_id_raw = raw.get("flow_id")
            flow_id = (
                None
                if flow_id_raw is None or (csv_text and flow_id_raw == "")
                else _parse_complete_integer(
                    flow_id_raw,
                    path=f"trace[{index}].flow_id",
                    csv_text=csv_text,
                )
            )
            rows.append(
                ReplayTraceRow(
                    t_s=float(raw["t_s"]),
                    one_way_delay_ms=float(raw["one_way_delay_ms"]),
                    delivered=_parse_bool(raw["delivered"], path=f"trace[{index}].delivered"),
                    reordered=_parse_bool(raw["reordered"], path=f"trace[{index}].reordered"),
                    flow_id=flow_id,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ScenarioError(f"invalid trace row {index}: {exc}") from exc
    result = tuple(rows)
    validate_replay_trace(result)
    return result


def write_replay_trace(
    rows: Sequence[ReplayTraceRow],
    path: str | Path,
    *,
    format: str | None = None,
) -> Path:
    validate_replay_trace(rows)
    destination = Path(path)
    chosen = (format or destination.suffix.lstrip(".")).lower()
    if chosen not in ("json", "csv"):
        raise ScenarioError("trace output format must be json or csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    mappings = [row.as_mapping() for row in rows]
    if chosen == "json":
        destination.write_text(
            json.dumps({"rows": mappings}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        columns = ["t_s", "one_way_delay_ms", "delivered", "reordered", "flow_id"]
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in mappings:
                normalized = dict(row)
                normalized["delivered"] = "true" if row["delivered"] else "false"
                normalized["reordered"] = "true" if row["reordered"] else "false"
                writer.writerow(normalized)
    return destination


__all__ = [
    "Arrival",
    "City",
    "NativeProbeTraceRow",
    "NativeProbeTraceRun",
    "Outage",
    "REQUIRED_CONFIG_API",
    "ReplayTraceRow",
    "ScenarioBundle",
    "ScenarioError",
    "TOP_50_CITIES",
    "build_scenario",
    "load_cities_csv",
    "load_native_probe_trace",
    "load_replay_trace",
    "run_native_probe_trace",
    "validate_native_probe_trace",
    "validate_replay_trace",
    "write_native_probe_trace",
    "write_replay_trace",
]
