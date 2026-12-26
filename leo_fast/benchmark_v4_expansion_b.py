"""Load and validate Expansion B (N1-N6) of the V4 diagnostic benchmark."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

BENCHMARK_V4_EXPANSION_B_SCHEMA = "leo-fast-benchmark/v4-expansion-b"
BENCHMARK_V4_EXPANSION_B_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "benchmark_v4_expansion_b.json"
)
_EXPECTED_CASE_IDS = (
    "N1_orbital_plane_wall",
    "N2_emergency_incast",
    "N3_antipodal_short_mix",
    "N4_kuiper_1156_shell",
    "N5_asymmetric_isl_fade",
    "N6_tcp_reorder_probe",
)
_CASE_FIELDS = ("scenario", "scale", "arm", "overrides", "config_overrides")
_ALLOWED_CONFIG_OVERRIDE_KEYS = frozenset(
    {
        "control",
        "granularity",
        "learning",
        "links",
        "max_hops",
        "max_pending_events",
        "max_processed_events",
        "packet_pool_capacity",
        "routing_params",
        "orbit",
    }
)
_EXPECTED_CONTRACT = {
    "isl_mbps": 100.0,
    "access_mbps": 500.0,
    "packet_bits": 12000,
    "max_hops": 64,
    "granularity": "packet",
    "control_interval_s": 0.05,
    "control_vis_k": 2,
    "control_ttl_s": 2.0,
    "control_packet_bits": 800,
    "local_telemetry_mode": "snapshot",
    "isl_buffer_bits": 525000,
    "unbounded_queue_norm_bits": 105000,
    "uplink_buffer_bits": 10000000,
    "downlink_buffer_bits": 10000000,
    "max_pending_events": 15000000,
    "max_processed_events": 1500000000,
    "packet_pool_capacity": 5000000,
    "min_duration_s": 18.0,
    "min_warmup_s": 3.0,
    "min_steady_s": 15.0,
    "max_estimated_packets": 5000000.0,
    "max_rain_drift_deg_per_s": 0.05,
    "max_flicker_rate_per_s": 0.8,
}
_TIER3_FIELDS = (
    "tle_path",
    "start_utc",
    "ephemeris_dt_s",
    "ephemeris_max_neighbors",
    "ephemeris_max_isl_km",
)
_N2_HUBS = frozenset({"london", "tokyo"})


def _parse_utc(value: Any, cid: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{cid}: start_utc must be an ISO-8601 timestamp")
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = f"{raw[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{cid}: invalid start_utc {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _reject_negative_or_nonfinite(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_negative_or_nonfinite(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_negative_or_nonfinite(item, f"{path}[{index}]")
        return
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"{path} must be finite and non-negative")


def _control_contract(lag: float) -> dict[str, Any]:
    return {
        "enabled": True,
        "trigger": "periodic",
        "interval_s": 0.05,
        "ttl_s": 2.0,
        "vis_k": 2,
        "packet_bits": 800,
        "local_telemetry_mode": "snapshot",
        "extra_aoi_lag_s": lag,
        "extra_aoi_lag_per_hop": False,
    }


def _estimate_packets(case: Mapping[str, Any]) -> float:
    ov = case["overrides"]
    load = float(ov["load_mbps"])
    duration = float(ov["duration_s"])
    packet_bits = float(ov.get("packet_bits", 12000))
    return load * 1_000_000.0 / packet_bits * duration


def _corridor_pairs(ov: Mapping[str, Any], cid: str) -> list[tuple[str, str]]:
    from . import scenarios

    rows = ov.get("corridor_pairs")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{cid}: corridor_pairs must be a non-empty list")
    city_ids = {city.id for city in scenarios.TOP_50_CITIES}
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"{cid}: corridor_pairs rows must be two city ids")
        source, target = row
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError(f"{cid}: corridor_pairs city ids must be strings")
        if source == target:
            raise ValueError(f"{cid}: corridor_pairs must not contain self flows")
        if source not in city_ids or target not in city_ids:
            raise ValueError(
                f"{cid}: corridor city not in TOP_50_CITIES: {source!r}->{target!r}"
            )
        pair = (source, target)
        if pair in seen:
            raise ValueError(f"{cid}: duplicate corridor pair {pair!r}")
        seen.add(pair)
        pairs.append(pair)
    return pairs


def _great_circle_km(source: str, target: str) -> float:
    from . import scenarios

    origin = scenarios._CITY_BY_ID[source]
    destination = scenarios._CITY_BY_ID[target]
    lat1, lon1 = math.radians(origin.lat_deg), math.radians(origin.lon_deg)
    lat2, lon2 = math.radians(destination.lat_deg), math.radians(destination.lon_deg)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    haversine = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(haversine)))


def _n2_downlink_pressure(case: Mapping[str, Any]) -> float:
    from . import scenarios

    ov = case["overrides"]
    pairs = _corridor_pairs(ov, "N2_emergency_incast")
    city_by_id = {city.id: city for city in scenarios.TOP_50_CITIES}
    use_tide = bool(ov.get("use_tide", True))
    tide_time_s = (
        float(ov.get("utc_start_hour", 14.0)) * 3600.0
        + 0.5 * float(ov["duration_s"])
        if use_tide
        else None
    )
    weights = scenarios._corridor_weights(
        city_by_id,
        pairs,
        float(ov.get("gravity_alpha", 1.0)),
        tide_time_s,
    )
    total_weight = sum(weights)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("N2_emergency_incast: corridor weights sum to zero")
    by_target: dict[str, float] = {}
    for (_, target), weight in zip(pairs, weights, strict=True):
        by_target[target] = by_target.get(target, 0.0) + weight
    load_mbps = float(ov["load_mbps"])
    access_mbps = float(ov["access_mbps"])
    return max(
        (weight / total_weight) * load_mbps / access_mbps
        for weight in by_target.values()
    )


def _validate_n1_plane_outage(case: Mapping[str, Any]) -> None:
    ov = case["overrides"]
    if ov.get("outage_profile") != "plane_outage":
        raise ValueError("N1_orbital_plane_wall: outage_profile must be plane_outage")
    outage_planes = ov.get("outage_planes", 3)
    if type(outage_planes) is not int or not 1 <= outage_planes <= 12:
        raise ValueError("N1_orbital_plane_wall: outage_planes must be in [1, 12]")
    plane_start = ov.get("outage_plane_start", 0)
    if type(plane_start) is not int or plane_start < 0:
        raise ValueError(
            "N1_orbital_plane_wall: outage_plane_start must be a non-negative integer"
        )
    # tier3_tle is the frozen 1584-satellite / 72-plane Starlink shell.
    total_planes = 72
    selected = {
        (plane_start + offset) % total_planes for offset in range(outage_planes)
    }
    if outage_planes != 3:
        raise ValueError("N1_orbital_plane_wall: calibrated outage_planes must be 3")
    if not selected or (1584 // total_planes) * len(selected) <= 0:
        raise ValueError(
            "N1_orbital_plane_wall: contiguous plane outage count must be > 0"
        )


def _validate_n5_strict_asymmetry(case: Mapping[str, Any]) -> None:
    from . import scenarios

    ov = case["overrides"]
    if ov.get("outage_profile") != "asymmetric_isl_fade":
        raise ValueError(
            "N5_asymmetric_isl_fade: outage_profile must be asymmetric_isl_fade"
        )
    fraction = ov.get("asym_fraction")
    min_scale = ov.get("asym_min_scale")
    if type(fraction) not in (int, float) or isinstance(fraction, bool):
        raise ValueError("N5_asymmetric_isl_fade: asym_fraction must be numeric")
    if type(min_scale) not in (int, float) or isinstance(min_scale, bool):
        raise ValueError("N5_asymmetric_isl_fade: asym_min_scale must be numeric")
    if not (0.0 <= float(fraction) <= 0.5):
        raise ValueError(
            "N5_asymmetric_isl_fade: strict unidirectional asymmetry requires "
            "asym_fraction in [0, 0.5]"
        )
    if not (0.05 <= float(min_scale) <= 0.95):
        raise ValueError(
            "N5_asymmetric_isl_fade: asym_min_scale must be in [0.05, 0.95]"
        )
    if float(fraction) != 0.25 or float(min_scale) != 0.25:
        raise ValueError(
            "N5_asymmetric_isl_fade: calibrated asym_fraction/asym_min_scale must be 0.25"
        )
    runtime = scenarios._SpaceRuntime(
        "tier1_66", 66, 6, 550.0, 53.0, None, None
    )
    outages, _ = scenarios._asymmetric_isl_fade_outages(
        runtime=runtime,
        topology_kind="grid_4isl",
        seed=0,
        duration_s=18.0,
        warmup_s=3.0,
        asym_fraction=float(fraction),
        asym_min_scale=float(min_scale),
        outage_start_s=None,
        outage_end_s=None,
    )
    edges = scenarios._topology_edges(runtime, "grid_4isl")
    reverse_of: dict[int, int] = {}
    for source, source_direction, peer, peer_direction in edges:
        reverse_of[4 * source + source_direction] = 4 * peer + peer_direction
        reverse_of[4 * peer + peer_direction] = 4 * source + source_direction
    targets = {row.target_id for row in outages}
    for row in outages:
        if row.kind != "isl":
            raise ValueError("N5_asymmetric_isl_fade: outage kind must be isl")
        if row.target_id not in reverse_of:
            raise ValueError(
                "N5_asymmetric_isl_fade: directed outage target is not a real ISL slot"
            )
        if reverse_of[row.target_id] in targets:
            raise ValueError(
                "N5_asymmetric_isl_fade: reverse direction of a degraded ISL is degraded"
            )
    expected = int(round(float(fraction) * 2 * len(edges)))
    if len(targets) != expected:
        raise ValueError(
            "N5_asymmetric_isl_fade: degraded directed ISL count mismatch"
        )


def _validate_scale_geometry(cid: str, scale: str) -> None:
    from . import scenarios

    if scale == "tier2p5_kuiper1156":
        runtime = scenarios._runtime_for_scale(
            scale,
            tle_path=None,
            start_utc=None,
            ephemeris_dt_s=1.0,
            ephemeris_max_neighbors=4,
            ephemeris_max_isl_km=5000.0,
            duration_hint_s=18.0,
        )
        if (
            runtime.satellites,
            runtime.planes,
            runtime.altitude_km,
            runtime.inclination_deg,
        ) != (1156, 34, 630.0, 51.9):
            raise ValueError(f"{cid}: tier2p5_kuiper1156 geometry mismatch")


def _validate(raw: Mapping[str, Any]) -> None:
    expected_top = {"schema_version", "physical_contract", "cases"}
    if set(raw) != expected_top:
        raise ValueError(
            f"benchmark_v4_expansion_b top-level keys mismatch: "
            f"{sorted(set(raw) ^ expected_top)}"
        )
    if raw["schema_version"] != BENCHMARK_V4_EXPANSION_B_SCHEMA:
        raise ValueError("unsupported benchmark_v4_expansion_b schema")
    _reject_negative_or_nonfinite(raw, "benchmark_v4_expansion_b")
    contract = raw["physical_contract"]
    if not isinstance(contract, Mapping) or set(contract) != set(_EXPECTED_CONTRACT):
        raise ValueError("benchmark_v4_expansion_b physical_contract keys mismatch")
    for key, expected in _EXPECTED_CONTRACT.items():
        if contract[key] != expected:
            raise ValueError(
                f"benchmark_v4_expansion_b physical_contract.{key} must equal {expected!r}"
            )
    cases_map = raw["cases"]
    if not isinstance(cases_map, dict) or set(cases_map) != set(_EXPECTED_CASE_IDS):
        raise ValueError("benchmark_v4_expansion_b requires exactly the 6 N1-N6 cases")

    from . import config as config_api
    from . import experiment_runner as runner
    from . import scenarios

    for cid, case in cases_map.items():
        if not isinstance(case, Mapping) or set(case) != set(_CASE_FIELDS):
            raise ValueError(f"{cid}: case fields mismatch")
        scenario = case["scenario"]
        scale = case["scale"]
        arm = case["arm"]
        if scenario not in runner.SCENARIO_NAMES:
            raise ValueError(f"{cid}: unsupported scenario {scenario!r}")
        if scale not in runner.SUPPORTED_SCALES:
            raise ValueError(f"{cid}: unsupported scale {scale!r}")
        if not isinstance(arm, str) or not arm.strip():
            raise ValueError(f"{cid}: arm must be a non-empty string")
        ov = case["overrides"]
        cov = case["config_overrides"]
        if not isinstance(ov, Mapping) or not isinstance(cov, Mapping):
            raise ValueError(f"{cid}: overrides and config_overrides must be mappings")
        scenarios.validate_scenario_overrides(scenario, ov)
        config_api.validate_config_override_fields(cov)
        if set(cov) != _ALLOWED_CONFIG_OVERRIDE_KEYS:
            raise ValueError(f"{cid}: config_overrides must declare the full V4 contract")
        config_api.validate_config(cov)

        # Unified V4 physical contract.
        if ov.get("isl_mbps") != contract["isl_mbps"]:
            raise ValueError(f"{cid}: isl_mbps must match unified contract")
        if ov.get("access_mbps") != contract["access_mbps"]:
            raise ValueError(f"{cid}: access_mbps must match unified contract")
        if ov.get("packet_bits") != contract["packet_bits"]:
            raise ValueError(f"{cid}: packet_bits must match unified contract")
        if ov.get("control_vis_k") != contract["control_vis_k"]:
            raise ValueError(f"{cid}: control_vis_k must match unified contract")
        if ov.get("duration_s") != contract["min_duration_s"]:
            raise ValueError(f"{cid}: duration_s must be 18.0")
        if ov.get("warmup_s") != contract["min_warmup_s"]:
            raise ValueError(f"{cid}: warmup_s must be 3.0")
        if ov.get("flows_per_pair") != 4:
            raise ValueError(f"{cid}: flows_per_pair must be 4")
        if ov.get("flow_assignment") != "independent_poisson":
            raise ValueError(f"{cid}: flow_assignment must be independent_poisson")
        if cov.get("max_hops") != contract["max_hops"]:
            raise ValueError(f"{cid}: max_hops must match unified contract")
        if cov.get("granularity") != contract["granularity"]:
            raise ValueError(f"{cid}: granularity must be packet")
        if cov.get("control") != _control_contract(0.0):
            raise ValueError(f"{cid}: control contract mismatch")
        if cov.get("links") != {
            "isl": {"buffer_bits": contract["isl_buffer_bits"]},
            "uplink": {"buffer_bits": contract["uplink_buffer_bits"]},
            "downlink": {"buffer_bits": contract["downlink_buffer_bits"]},
        }:
            raise ValueError(f"{cid}: buffer scaling contract mismatch")
        if cov.get("learning") != {
            "unbounded_queue_norm_bits": contract["unbounded_queue_norm_bits"]
        }:
            raise ValueError(f"{cid}: learning normaliser contract mismatch")
        if cov.get("routing_params") != {
            "attempt_isl_admission": True,
            "multi_egress_anycast": True,
        }:
            raise ValueError(f"{cid}: routing_params contract mismatch")
        if (
            cov.get("max_pending_events") != contract["max_pending_events"]
            or cov.get("max_processed_events") != contract["max_processed_events"]
            or cov.get("packet_pool_capacity") != contract["packet_pool_capacity"]
        ):
            raise ValueError(f"{cid}: event/packet protection limits mismatch")

        if scale == "tier3_tle":
            if ov.get("tle_path") != "${LEO_TLE_1584_PATH}":
                raise ValueError(f"{cid}: tier3_tle must use ${{LEO_TLE_1584_PATH}}")
            for field, expected in (
                ("ephemeris_dt_s", 1.0),
                ("ephemeris_max_neighbors", 4),
                ("ephemeris_max_isl_km", 5000.0),
            ):
                if ov.get(field) != expected:
                    raise ValueError(f"{cid}: {field} must be {expected!r}")
            _parse_utc(ov.get("start_utc"), cid)
            if cov.get("orbit") != {"isl_pat_acquisition_s": 0.0}:
                raise ValueError(f"{cid}: orbit contract mismatch")
        else:
            for forbidden in _TIER3_FIELDS:
                if forbidden in ov:
                    raise ValueError(f"{cid}: {forbidden} is only valid for tier3_tle")
            if cov.get("orbit") != {"min_elevation_deg": 25.0}:
                raise ValueError(f"{cid}: Kuiper orbit contract mismatch")
        _validate_scale_geometry(cid, scale)

        estimated_packets = _estimate_packets(case)
        if not math.isfinite(estimated_packets) or estimated_packets >= contract[
            "max_estimated_packets"
        ]:
            raise ValueError(
                f"{cid}: estimated packets {estimated_packets:.0f} exceed "
                f"{contract['max_estimated_packets']}"
            )
        if estimated_packets > float(cov["packet_pool_capacity"]):
            raise ValueError(
                f"{cid}: estimated packets {estimated_packets:.0f} exceed "
                "packet_pool_capacity"
            )

        pairs: list[tuple[str, str]] = []
        if scenario in ("S1_gravity_corridor", "S6_outage_resilience"):
            pairs = _corridor_pairs(ov, cid)
            if cid in ("N2_emergency_incast", "N3_antipodal_short_mix"):
                if ov.get("gravity_alpha") != 0.0 or ov.get("use_tide") is not False:
                    raise ValueError(
                        f"{cid}: uniform mix requires gravity_alpha=0.0 and use_tide=false"
                    )
            else:
                if ov.get("gravity_alpha") != 0.5:
                    raise ValueError(f"{cid}: gravity_alpha must be 0.5")
                if ov.get("utc_start_hour") != 14.0:
                    raise ValueError(f"{cid}: utc_start_hour must be 14.0")
                if ov.get("use_tide", True) is not True:
                    raise ValueError(f"{cid}: use_tide must remain enabled")

        if cid == "N1_orbital_plane_wall":
            if scenario != "S6_outage_resilience" or scale != "tier3_tle":
                raise ValueError(f"{cid}: requires S6_outage_resilience on tier3_tle")
            if arm != "plane_outage":
                raise ValueError(f"{cid}: arm must be plane_outage")
            if ov.get("access_rate_model") != "constant":
                raise ValueError(f"{cid}: S6 cases require access_rate_model='constant'")
            _validate_n1_plane_outage(case)
            if "corridor_pairs" in ov and len(pairs) != 24:
                raise ValueError(f"{cid}: requires the 24 main V4 corridor pairs")
        elif cid == "N2_emergency_incast":
            if scenario != "S1_gravity_corridor" or scale != "tier3_tle":
                raise ValueError(f"{cid}: requires S1_gravity_corridor on tier3_tle")
            if arm != "default":
                raise ValueError(f"{cid}: arm must be default")
            if ov.get("gravity_alpha") != 0.0 or ov.get("use_tide") is not False:
                raise ValueError(
                    f"{cid}: uniform incast requires gravity_alpha=0.0 and use_tide=false"
                )
            if len(pairs) != 12:
                raise ValueError(f"{cid}: requires exactly 12 directed hub pairs")
            sources = {source for source, _ in pairs}
            targets = {target for _, target in pairs}
            if len(sources) != 12:
                raise ValueError(f"{cid}: requires 12 distinct source cities")
            if not targets <= _N2_HUBS or targets != _N2_HUBS:
                raise ValueError(f"{cid}: all traffic must funnel into london and tokyo")
            pressure = _n2_downlink_pressure(case)
            if not pressure < 0.90:
                raise ValueError(
                    f"{cid}: N2 max city downlink pressure {pressure:.4f} must be < 0.90"
                )
            if ov.get("load_mbps") != 750.0:
                raise ValueError(f"{cid}: load_mbps must be 750.0")
        elif cid == "N3_antipodal_short_mix":
            if scenario != "S1_gravity_corridor" or scale != "tier3_tle":
                raise ValueError(f"{cid}: requires S1_gravity_corridor on tier3_tle")
            if arm != "default":
                raise ValueError(f"{cid}: arm must be default")
            if ov.get("gravity_alpha") != 0.0 or ov.get("use_tide") is not False:
                raise ValueError(
                    f"{cid}: mix requires gravity_alpha=0.0 and use_tide=false"
                )
            if len(pairs) != 16:
                raise ValueError(f"{cid}: requires 8 long-haul + 8 short pairs")
            long_pairs = [
                pair for pair in pairs if _great_circle_km(*pair) > 14000.0
            ]
            if len(long_pairs) != 8:
                raise ValueError(
                    f"{cid}: requires exactly 8 pairs longer than 14,000 km"
                )
            if ov.get("load_mbps") != 1350.0:
                raise ValueError(f"{cid}: load_mbps must be 1350.0")
        elif cid == "N4_kuiper_1156_shell":
            from . import benchmark_v4

            if scenario != "S1_gravity_corridor" or scale != "tier2p5_kuiper1156":
                raise ValueError(
                    f"{cid}: requires S1_gravity_corridor on tier2p5_kuiper1156"
                )
            if arm != "default":
                raise ValueError(f"{cid}: arm must be default")
            main_pairs = benchmark_v4.cases()["A2_load_1p0x"]["overrides"][
                "corridor_pairs"
            ]
            if [list(pair) for pair in pairs] != main_pairs:
                raise ValueError(f"{cid}: must reuse the 24 main V4 corridor pairs")
            if ov.get("load_mbps") != 1200.0:
                raise ValueError(f"{cid}: load_mbps must be 1200.0")
        elif cid == "N5_asymmetric_isl_fade":
            if scenario != "S6_outage_resilience" or scale != "tier3_tle":
                raise ValueError(f"{cid}: requires S6_outage_resilience on tier3_tle")
            if arm != "asymmetric_isl_fade":
                raise ValueError(f"{cid}: arm must be asymmetric_isl_fade")
            if ov.get("access_rate_model") != "constant":
                raise ValueError(f"{cid}: S6 cases require access_rate_model='constant'")
            _validate_n5_strict_asymmetry(case)
            if "corridor_pairs" in ov and len(pairs) != 24:
                raise ValueError(f"{cid}: requires the 24 main V4 corridor pairs")
            if ov.get("load_mbps") != 1200.0:
                raise ValueError(f"{cid}: load_mbps must be 1200.0")
        elif cid == "N6_tcp_reorder_probe":
            if scenario != "S8_tcp_corridor_replay" or scale != "tier3_tle":
                raise ValueError(f"{cid}: requires S8_tcp_corridor_replay on tier3_tle")
            if arm != "default":
                raise ValueError(f"{cid}: arm must be default")
            if ov.get("probe_flows") != 8:
                raise ValueError(f"{cid}: probe_flows must be 8")
            if ov.get("load_mbps") != 400.0:
                raise ValueError(f"{cid}: load_mbps must be 400.0")


@lru_cache(maxsize=1)
def _validated_raw() -> dict[str, Any]:
    raw = json.loads(BENCHMARK_V4_EXPANSION_B_PATH.read_text(encoding="utf-8"))
    _validate(raw)
    return raw


def cases() -> dict[str, dict[str, Any]]:
    raw = _validated_raw()
    out: dict[str, dict[str, Any]] = {}
    for cid, case in raw["cases"].items():
        item = {key: deepcopy(case[key]) for key in _CASE_FIELDS}
        item["name"] = cid
        out[cid] = item
    return out


def metadata() -> dict[str, dict[str, str]]:
    raw = _validated_raw()
    return {
        cid: {
            "scenario": str(case["scenario"]),
            "scale": str(case["scale"]),
            "arm": str(case["arm"]),
        }
        for cid, case in raw["cases"].items()
    }


def roles() -> dict[str, str]:
    raw = _validated_raw()
    return {cid: "main" for cid in raw["cases"]}


def validate() -> None:
    _validated_raw()
