"""Load and validate the real-ephemeris two-axis benchmark (benchmark_v4)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

BENCHMARK_V4_SCHEMA = "leo-fast-benchmark/v4-real-tle"
BENCHMARK_V4_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "benchmark_v4_real_tle.json"
)
_FROZEN_TLE_1584_SHA256 = (
    "a8992ef6f06b94a1a7685cd28bb46b3f4932068842289d2574928e3623ae34b4"
)
_ROLES = frozenset({"main", "ood", "dynamics_extension"})
_AXIS_A = "axis_a_load_burst"
_AXIS_B = "axis_b_topology_disruption"
_AXIS_POLAR = "axis_b_polar_pat"
_OOD = "ood"
_AXES = (_AXIS_A, _AXIS_B, _AXIS_POLAR, _OOD)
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
_EXPECTED_CASE_IDS = (
    "A1_load_0p8x",
    "A2_load_1p0x",
    "A3_load_1p2x",
    "A4_load_1p5x",
    "A5_load_1p8x",
    "A6_pacific_hotspot",
    "A7_regional_steady",
    "A8_regional_burst",
    "A9_atlantic_steady",
    "A10_atlantic_burst",
    "A11_corridor_shift",
    "B1_tle_t00_clean",
    "B2_tle_t15_clean",
    "B3_regional_damage",
    "B4_isl_flicker",
    "B5_pure_aoi_300ms",
    "B6_flicker_aoi_300ms",
    "B7_london_rainfade",
    "D0_polar_clean",
    "D1_polar_pat_reacq",
    "D2c_polar_flicker",
    "D2_polar_pat_flicker",
    "OOD1_polar_shell",
    "OOD2_unseen_od",
    "OOD3_polar_highlat_od",
)
_CASE_FIELDS = (
    "role",
    "axis",
    "sub_axis",
    "topology_family",
    "load_tier",
    "regime_zh",
    "display_name_zh",
    "scenario",
    "scale",
    "arm",
    "overrides",
    "config_overrides",
)
_METADATA_FIELDS = (
    "role",
    "axis",
    "sub_axis",
    "topology_family",
    "load_tier",
    "regime_zh",
    "display_name_zh",
    "scenario",
    "scale",
    "arm",
)
_CASE_AXIS_ROLE = {
    **{cid: (_AXIS_A, "main") for cid in _EXPECTED_CASE_IDS[:11]},
    **{cid: (_AXIS_B, "main") for cid in _EXPECTED_CASE_IDS[11:18]},
    **{cid: (_AXIS_POLAR, "dynamics_extension") for cid in _EXPECTED_CASE_IDS[18:22]},
    **{cid: (_OOD, "ood") for cid in _EXPECTED_CASE_IDS[22:]},
}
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
_S6_ARM_PROFILE = {
    "regional_damage": "default",
    "isl_flicker": "isl_flicker",
    "rain_fade": "rain_fade",
    "rain_fade_combined": "rain_fade_combined",
}
_AOI_LAG_CASES = frozenset({"B5_pure_aoi_300ms", "B6_flicker_aoi_300ms"})
_T00 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
_T15 = datetime(2026, 12, 6, 12, 15, 0, tzinfo=timezone.utc)


def _effective_pairs(scenario, arm, args):
    """Resolve ordered OD inputs without generating a traffic trace."""
    from . import scenarios

    if scenario == "S3_regional_surge":
        _, _, isl, gsl = scenarios._s3_pairs(
            args.get("hotspot_cells"), args.get("gateway_cell", "singapore")
        )
        coupled = arm == "gsl_coupled" or (
            arm == "default" and args.get("bottleneck") == "gsl_coupled"
        )
        return gsl if coupled or args.get("paired_traffic") else isl
    atlantic = scenarios._DEFAULT_TRANSATLANTIC
    pacific = scenarios._DEFAULT_TRANSPACIFIC
    if scenario == "S9_hotspot_shift_overflow":
        n = args["pairs_per_phase"]
        return atlantic[:n] + (pacific[:n] if arm == "default" else ())
    if scenario == "S8_tcp_corridor_replay":
        return (atlantic + pacific)[:args["probe_flows"]]
    if scenario == "S10_solar_rain_lfa":
        flood = arm in {"lfa_flood", "sun_rain_lfa_flood"}
        return scenarios._DEFAULT_LONG_HAUL + (pacific[:2] if flood else ())
    if scenario == "S4_aoi_oscillation":
        return scenarios._DEFAULT_SYMMETRIC_PAIRS
    if scenario == "S2_microburst_aqm":
        return (("new-york", "london"),)
    if args.get("corridor_pairs") is not None:
        return scenarios._pair_ids(args["corridor_pairs"])
    if scenario == "S1_gravity_corridor":
        return atlantic + pacific
    if scenario in {"S5_reconfig_3isl", "S6_outage_resilience", "S7_onboard_compute"}:
        return scenarios._DEFAULT_LONG_HAUL
    raise ValueError(f"unknown OD inputs for {scenario}")


def _od_set(scenario, arm, args):
    return {tuple(sorted(pair)) for pair in _effective_pairs(scenario, arm, args)}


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


def _undirected_pairs(rows: Any, cid: str) -> set[tuple[str, str]]:
    if rows is None:
        return set()
    if not isinstance(rows, list):
        raise ValueError(f"{cid}: corridor_pairs must be a list")
    pairs: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"{cid}: corridor_pairs rows must be city pairs")
        source, target = row
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError(f"{cid}: corridor_pairs rows must be strings")
        if source == target:
            raise ValueError(f"{cid}: corridor_pairs must not contain self flows")
        pairs.add(tuple(sorted((source, target))))
    return pairs


def _control_contract(cid: str, lag: float) -> dict[str, Any]:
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
    seconds = duration
    scenario = case["scenario"]
    if scenario == "S3_regional_surge" and case["arm"] != "no_surge":
        warm = float(ov.get("warmup_s", 0.0))
        steady = duration - warm
        start = ov.get("surge_start_s")
        end = ov.get("surge_end_s")
        start = warm + 0.20 * steady if start is None else float(start)
        end = warm + 0.60 * steady if end is None else float(end)
        multiplier = float(ov.get("surge_multiplier", 4.0))
        seconds += (end - start) * (multiplier - 1.0)
    if scenario == "S9_hotspot_shift_overflow" and case["arm"] != "atlantic_no_shift":
        seconds += 40.0
    return load * 1_000_000.0 / packet_bits * seconds


def _validate(raw: Mapping[str, Any]) -> None:
    expected_top = {
        "schema_version",
        "selection_policy",
        "physical_contract",
        "tle_1584_sha256",
        "axes",
        "cases",
    }
    if set(raw) != expected_top:
        raise ValueError(
            f"benchmark_v4 top-level keys mismatch: {sorted(set(raw) ^ expected_top)}"
        )
    if raw["schema_version"] != BENCHMARK_V4_SCHEMA:
        raise ValueError("unsupported benchmark_v4 schema")
    if raw["selection_policy"] != {
        "aggregate_roles": ["main"],
        "selectable_roles": [],
    }:
        raise ValueError("benchmark_v4 roles cannot select checkpoints")
    if raw["tle_1584_sha256"] != _FROZEN_TLE_1584_SHA256:
        raise ValueError("benchmark_v4 must use the frozen 1584-satellite TLE hash")

    axes = raw["axes"]
    if not isinstance(axes, Mapping) or set(axes) != set(_AXES):
        raise ValueError("benchmark_v4 axes must declare axis_a, axis_b, polar_pat and ood")
    if any(not isinstance(axes[name], Mapping) or not axes[name] for name in _AXES):
        raise ValueError("benchmark_v4 axis declarations must be non-empty mappings")
    axis_roles = {
        _AXIS_A: "main",
        _AXIS_B: "main",
        _AXIS_POLAR: "dynamics_extension",
        _OOD: "ood",
    }
    for name, role in axis_roles.items():
        if axes[name].get("role") != role:
            raise ValueError(f"benchmark_v4 axis {name} role must be {role}")

    contract = raw["physical_contract"]
    if not isinstance(contract, Mapping) or set(contract) != set(_EXPECTED_CONTRACT):
        raise ValueError("benchmark_v4 physical_contract keys mismatch")
    for key, expected in _EXPECTED_CONTRACT.items():
        if contract[key] != expected:
            raise ValueError(
                f"benchmark_v4 physical_contract.{key} must equal {expected!r}"
            )

    cases_map = raw["cases"]
    if not isinstance(cases_map, dict) or set(cases_map) != set(_EXPECTED_CASE_IDS):
        raise ValueError("benchmark_v4 requires exactly the 25 specified sub-cases")

    from .experiment_runner import SCENARIO_NAMES, SUPPORTED_SCALES
    from . import scenarios

    city_ids = {city.id for city in scenarios.TOP_50_CITIES}
    seen_pairs: set[tuple[str, str]] = set()
    main_ids: set[str] = set()
    ood_ids: set[str] = set()
    axis_counts: dict[str, int] = defaultdict(int)
    estimated_by_case: dict[str, float] = {}

    for cid, case in cases_map.items():
        if not isinstance(case, Mapping) or set(case) != set(_CASE_FIELDS):
            raise ValueError(f"{cid}: case fields mismatch")
        role = case["role"]
        axis = case["axis"]
        if role not in _ROLES:
            raise ValueError(f"{cid}: invalid role {role!r}")
        if axis not in _AXES:
            raise ValueError(f"{cid}: invalid axis {axis!r}")
        expected_axis, expected_role = _CASE_AXIS_ROLE[cid]
        if axis != expected_axis or role != expected_role:
            raise ValueError(
                f"{cid}: axis/role must be {expected_axis}/{expected_role}"
            )
        if role == "ood" and axis != _OOD:
            raise ValueError(f"{cid}: ood role must use the ood axis")
        if role == "main" and axis == _OOD:
            raise ValueError(f"{cid}: ood axis cannot contain main cases")
        for field in (
            "sub_axis",
            "topology_family",
            "load_tier",
            "regime_zh",
            "display_name_zh",
        ):
            if not isinstance(case[field], str) or not case[field].strip():
                raise ValueError(f"{cid}: {field} must be a non-empty string")
        if case["scenario"] not in SCENARIO_NAMES or case["scale"] not in SUPPORTED_SCALES:
            raise ValueError(f"{cid}: unsupported scenario or scale")
        if case["scale"] == "tier1p5_288":
            raise ValueError(f"{cid}: synthetic 288-satellite cases are forbidden in V4")
        if case["scale"] not in ("tier3_tle", "tier1p5_588"):
            raise ValueError(f"{cid}: V4 cases must use tier3_tle or tier1p5_588")

        case_blob = json.dumps(case, ensure_ascii=False)
        for forbidden in ("starlink360", "brick_3isl", "tier1p5_288"):
            if forbidden in case_blob:
                raise ValueError(f"{cid}: obsolete input {forbidden!r} is forbidden")

        scale = case["scale"]
        expected_family = (
            "starlink_1584_tle" if scale == "tier3_tle" else "walker_regular"
        )
        if case["topology_family"] != expected_family:
            raise ValueError(f"{cid}: topology_family must be {expected_family}")

        ov = case["overrides"]
        cov = case["config_overrides"]
        if not isinstance(ov, Mapping) or not isinstance(cov, Mapping):
            raise ValueError(f"{cid}: overrides and config_overrides must be mappings")
        if set(cov) - _ALLOWED_CONFIG_OVERRIDE_KEYS:
            raise ValueError(
                f"{cid}: protected config_overrides keys: "
                f"{sorted(set(cov) - _ALLOWED_CONFIG_OVERRIDE_KEYS)}"
            )
        if set(cov) != _ALLOWED_CONFIG_OVERRIDE_KEYS:
            raise ValueError(f"{cid}: config_overrides must declare the full V4 contract")

        # Global physical and strict causality contract.
        if ov.get("isl_mbps") != contract["isl_mbps"]:
            raise ValueError(f"{cid}: isl_mbps must match unified contract")
        if ov.get("access_mbps") != contract["access_mbps"]:
            raise ValueError(f"{cid}: access_mbps must match unified contract")
        if ov.get("packet_bits") != contract["packet_bits"]:
            raise ValueError(f"{cid}: packet_bits must match unified contract")
        if ov.get("control_vis_k") != contract["control_vis_k"]:
            raise ValueError(f"{cid}: overrides.control_vis_k must match unified contract")
        if ov.get("gravity_alpha") != 0.5:
            raise ValueError(f"{cid}: gravity_alpha must be 0.5")
        if ov.get("utc_start_hour") != 14.0:
            raise ValueError(f"{cid}: utc_start_hour must be 14.0")
        if ov.get("flows_per_pair") != 4:
            raise ValueError(f"{cid}: flows_per_pair must be 4")
        if ov.get("flow_assignment") != "independent_poisson":
            raise ValueError(f"{cid}: flow_assignment must be independent_poisson")
        if cov.get("max_hops") != contract["max_hops"]:
            raise ValueError(f"{cid}: max_hops must match unified contract")
        if cov.get("granularity") != "packet":
            raise ValueError(f"{cid}: granularity must be 'packet'")
        expected_control = _control_contract(
            cid, 0.3 if cid in _AOI_LAG_CASES else 0.0
        )
        if cov.get("control") != expected_control:
            raise ValueError(f"{cid}: control contract mismatch")
        links_cfg = cov.get("links")
        if links_cfg != {
            "isl": {"buffer_bits": 525000},
            "uplink": {"buffer_bits": 10000000},
            "downlink": {"buffer_bits": 10000000},
        }:
            raise ValueError(f"{cid}: buffer scaling contract mismatch")
        if cov.get("learning") != {"unbounded_queue_norm_bits": 105000}:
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
            expected_orbit = {"isl_pat_acquisition_s": 0.0}
        else:
            expected_orbit = {
                "epoch_s": 20.0,
                "polar_lat_threshold_deg": 68.0,
                "isl_pat_acquisition_s": (
                    1.5
                    if cid in ("D1_polar_pat_reacq", "D2_polar_pat_flicker")
                    else 0.0
                ),
            }
        if cov.get("orbit") != expected_orbit:
            raise ValueError(f"{cid}: orbit contract mismatch")
        if "topology_kind" in cov.get("orbit", {}):
            raise ValueError(f"{cid}: topology_kind must not be set in config_overrides")

        duration_s = ov.get("duration_s")
        warmup_s = ov.get("warmup_s")
        if not isinstance(duration_s, (int, float)) or not isinstance(
            warmup_s, (int, float)
        ):
            raise ValueError(f"{cid}: duration_s and warmup_s are required")
        expected_duration = 65.0 if case["scenario"] == "S9_hotspot_shift_overflow" else 18.0
        expected_warmup = 5.0 if case["scenario"] == "S9_hotspot_shift_overflow" else 3.0
        if duration_s != expected_duration or warmup_s != expected_warmup:
            raise ValueError(f"{cid}: duration/warmup must be {expected_duration}/{expected_warmup}")
        if duration_s < contract["min_duration_s"]:
            raise ValueError(f"{cid}: duration_s must be >= {contract['min_duration_s']}")
        if warmup_s < contract["min_warmup_s"]:
            raise ValueError(f"{cid}: warmup_s must be >= {contract['min_warmup_s']}")
        if duration_s - warmup_s < contract["min_steady_s"]:
            raise ValueError(f"{cid}: steady_s must be >= {contract['min_steady_s']}")

        if "rain_drift_deg_per_s" in ov:
            drift = ov["rain_drift_deg_per_s"]
            if (
                not isinstance(drift, (int, float))
                or isinstance(drift, bool)
                or not math.isfinite(float(drift))
                or abs(float(drift)) > contract["max_rain_drift_deg_per_s"]
            ):
                raise ValueError(f"{cid}: unrealistic rain_drift_deg_per_s")
        if "flicker_rate_per_s" in ov:
            flicker_rate = ov["flicker_rate_per_s"]
            if (
                not isinstance(flicker_rate, (int, float))
                or isinstance(flicker_rate, bool)
                or not math.isfinite(float(flicker_rate))
                or abs(float(flicker_rate)) > contract["max_flicker_rate_per_s"]
            ):
                raise ValueError(f"{cid}: unrealistic flicker_rate_per_s")

        load_mbps = ov.get("load_mbps")
        if (
            not isinstance(load_mbps, (int, float))
            or isinstance(load_mbps, bool)
            or not math.isfinite(float(load_mbps))
            or load_mbps <= 0
        ):
            raise ValueError(f"{cid}: load_mbps must be a positive number")
        if axis != _AXIS_A and load_mbps != 1160.0:
            raise ValueError(f"{cid}: non-A cases require 1160 Mbps")
        estimated_packets = _estimate_packets(case)
        estimated_by_case[cid] = estimated_packets
        if not math.isfinite(estimated_packets) or estimated_packets > float(
            contract["max_estimated_packets"]
        ):
            raise ValueError(
                f"{cid}: estimated packets {estimated_packets:.0f} exceed "
                f"{contract['max_estimated_packets']}"
            )
        if estimated_packets > float(cov["packet_pool_capacity"]):
            raise ValueError(
                f"{cid}: estimated packets {estimated_packets:.0f} exceed "
                f"packet_pool_capacity {cov['packet_pool_capacity']}"
            )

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
            start = _parse_utc(ov.get("start_utc"), cid)
            expected_start = _T15 if cid == "B2_tle_t15_clean" else _T00
            if start != expected_start:
                raise ValueError(f"{cid}: start_utc must be {expected_start.isoformat()}")
        else:
            for forbidden in (
                "tle_path",
                "start_utc",
                "ephemeris_dt_s",
                "ephemeris_max_neighbors",
                "ephemeris_max_isl_km",
            ):
                if forbidden in ov:
                    raise ValueError(f"{cid}: {forbidden} is only valid for tier3_tle")
        if role == "main" and scale != "tier3_tle":
            raise ValueError(f"{cid}: 18 main cases must use tier3_tle")

        if case["scenario"] == "S6_outage_resilience":
            arm = case["arm"]
            if arm != "no_outage" and arm not in _S6_ARM_PROFILE:
                raise ValueError(f"{cid}: unsupported S6 arm {arm!r}")
            if arm == "no_outage":
                if ov.get("outage_profile") not in (None, "default"):
                    raise ValueError(f"{cid}: S6 arm no_outage cannot set another profile")
            elif ov.get("outage_profile") != _S6_ARM_PROFILE[arm]:
                raise ValueError(
                    f"{cid}: S6 arm {arm!r} must pair with outage_profile="
                    f"{_S6_ARM_PROFILE[arm]!r}"
                )
            if ov.get("access_rate_model") != "constant":
                raise ValueError(f"{cid}: V4 S6 cases require access_rate_model='constant'")
        elif "outage_profile" in ov:
            raise ValueError(f"{cid}: outage_profile is only valid for S6")
        if case["scenario"] in ("S1_gravity_corridor", "S6_outage_resilience"):
            if "gravity_alpha" not in ov or ov["gravity_alpha"] != 0.5:
                raise ValueError(f"{cid}: S1/S6 cases must declare gravity_alpha=0.5")
            if "utc_start_hour" not in ov or ov["utc_start_hour"] != 14.0:
                raise ValueError(f"{cid}: S1/S6 cases must declare utc_start_hour=14.0")
            _undirected_pairs(ov.get("corridor_pairs"), cid)
            for row in ov.get("corridor_pairs") or ():
                if row[0] not in city_ids or row[1] not in city_ids:
                    raise ValueError(f"{cid}: unknown corridor city")

        if case["scenario"] == "S3_regional_surge":
            if "corridor_pairs" in ov:
                raise ValueError(f"{cid}: S3 uses hotspot_cells instead of corridor_pairs")
            if case["arm"] == "no_surge":
                if ov.get("surge_multiplier") != 1.0:
                    raise ValueError(
                        f"{cid}: S3 no_surge arm requires surge_multiplier=1.0"
                    )
            elif case["arm"] in ("isl_only", "gsl_coupled"):
                if ov.get("surge_multiplier") not in (3.0, 4.0, 5.0):
                    raise ValueError(f"{cid}: S3 arms require surge_multiplier in [3,5]")
            else:
                raise ValueError(f"{cid}: unsupported S3 arm {case['arm']!r}")
        elif case["scenario"] == "S9_hotspot_shift_overflow":
            if case["arm"] not in ("default", "atlantic_no_shift", "atlantic_burst"):
                raise ValueError(f"{cid}: unsupported S9 arm {case['arm']!r}")
            if ov.get("pairs_per_phase") != 4:
                raise ValueError(f"{cid}: S9 V4 cases require pairs_per_phase=4")

        axis_counts[axis] += 1
        if role == "main":
            main_ids.add(cid)
            seen_pairs.update(_od_set(case["scenario"], case["arm"], ov))
        else:
            ood_ids.add(cid)

    if len(main_ids) != 18 or len(ood_ids) != 7:
        raise ValueError("benchmark_v4 requires 18 main and 7 non-main cases")
    if axes[_AXIS_A].get("load_tiers") != [
        cases_map[cid]["load_tier"] for cid in _EXPECTED_CASE_IDS[:11]
    ]:
        raise ValueError("axis A load tiers must match the declared cases")
    for cid, suffix in (
        ("A6_pacific_hotspot", "pacific_hotspot"),
        ("B1_tle_t00_clean", "tle_t00_clean"),
        ("B2_tle_t15_clean", "tle_t15_clean"),
    ):
        if cases_map[cid]["load_tier"] != f"0.8x_{suffix}":
            raise ValueError(f"{cid}: 1160 Mbps is 0.8x the reference load")
    main_pairs = cases_map["A2_load_1p0x"]["overrides"].get("corridor_pairs")
    if len(_undirected_pairs(main_pairs, "A2")) != 24 or len(main_pairs) != 24:
        raise ValueError("A2 requires 24 distinct main OD pairs")
    for cid, case in cases_map.items():
        if case["axis"] in (_AXIS_B, _AXIS_POLAR) and (
            case["scenario"] != "S6_outage_resilience"
            or case["overrides"].get("corridor_pairs") != main_pairs
        ):
            raise ValueError(f"{cid}: paired S6 cases must preserve the main OD inputs")
    steady, burst = (cases_map[cid] for cid in ("A7_regional_steady", "A8_regional_burst"))
    if _effective_pairs(steady["scenario"], steady["arm"], steady["overrides"]) != (
        _effective_pairs(burst["scenario"], burst["arm"], burst["overrides"])
    ):
        raise ValueError("A7/A8 must share the same effective OD inputs")
    if (
        axis_counts[_AXIS_A] != 11
        or axis_counts[_AXIS_B] != 7
        or axis_counts[_AXIS_POLAR] != 4
        or axis_counts[_OOD] != 3
    ):
        raise ValueError("benchmark_v4 axis cardinalities must be 11 + 7 + 4 + 3")
    if len([cid for cid in main_ids if cases_map[cid]["scale"] == "tier3_tle"]) != 18:
        raise ValueError("benchmark_v4 requires 18/18 main cases on tier3_tle")

    # Axis A calibrated load ladder and explicit controls.
    a2 = cases_map["A2_load_1p0x"]
    a2_base = {k: v for k, v in a2["overrides"].items() if k != "load_mbps"}
    expected_a = {
        "A1_load_0p8x": (1160.0, 0.8),
        "A2_load_1p0x": (1450.0, 1.0),
        "A3_load_1p2x": (1740.0, 1.2),
        "A4_load_1p5x": (2175.0, 1.5),
        "A5_load_1p8x": (2610.0, 1.8),
    }
    previous = 0.0
    for cid, (load, ratio) in expected_a.items():
        case = cases_map[cid]
        if (
            case["scenario"] != "S1_gravity_corridor"
            or case["arm"] != "default"
            or case["overrides"]["load_mbps"] != load
            or any(
                case["overrides"][key] != a2_base[key]
                for key in a2_base
                if key != "load_mbps"
            )
            or case["overrides"]["load_mbps"] <= previous
        ):
            raise ValueError(f"{cid}: axis A load ladder must be single-factor vs A2")
        previous = load
        if abs(load / 1450.0 - ratio) > 1e-9:
            raise ValueError(f"{cid}: load ratio must be {ratio}")
    a6 = cases_map["A6_pacific_hotspot"]
    expected_pacific = [
        list(row) for row in a2["overrides"]["corridor_pairs"][8:16]
    ]
    if (
        a6["scenario"] != "S1_gravity_corridor"
        or a6["arm"] != "default"
        or a6["overrides"]["load_mbps"] != 1160.0
        or a6["overrides"]["corridor_pairs"] != expected_pacific
    ):
        raise ValueError("A6_pacific_hotspot must use the 8 trans-Pacific main OD pairs")
    if (
        cases_map["A7_regional_steady"]["scenario"] != "S3_regional_surge"
        or cases_map["A7_regional_steady"]["arm"] != "no_surge"
        or cases_map["A7_regional_steady"]["overrides"]["load_mbps"] != 400.0
    ):
        raise ValueError("A7_regional_steady must use S3 no_surge at 400 Mbps")
    if (
        cases_map["A8_regional_burst"]["scenario"] != "S3_regional_surge"
        or cases_map["A8_regional_burst"]["arm"] != "isl_only"
        or cases_map["A8_regional_burst"]["overrides"]["load_mbps"] != 400.0
        or cases_map["A8_regional_burst"]["overrides"].get("surge_start_s") != 6.0
        or cases_map["A8_regional_burst"]["overrides"].get("surge_end_s") != 12.0
        or cases_map["A8_regional_burst"]["overrides"].get("surge_multiplier") != 3.0
    ):
        raise ValueError("A8_regional_burst must use S3 isl_only 3x [6,12)s surge")
    for cid, arm in (
        ("A9_atlantic_steady", "atlantic_no_shift"),
        ("A10_atlantic_burst", "atlantic_burst"),
        ("A11_corridor_shift", "default"),
    ):
        case = cases_map[cid]
        if (
            case["scenario"] != "S9_hotspot_shift_overflow"
            or case["arm"] != arm
            or case["overrides"]["load_mbps"] != 280.0
        ):
            raise ValueError(f"{cid}: must use S9 arm {arm} at 280 Mbps")

    # Axis B S6 pairing controls.
    b1 = cases_map["B1_tle_t00_clean"]
    b4 = cases_map["B4_isl_flicker"]
    b7 = cases_map["B7_london_rainfade"]
    if (
        b1["scenario"] != "S6_outage_resilience"
        or b1["arm"] != "no_outage"
        or cases_map["B2_tle_t15_clean"]["arm"] != "no_outage"
        or b1["overrides"]["load_mbps"] != 1160.0
    ):
        raise ValueError("B1/B2 must be S6 no_outage clean TLE cases at 1160 Mbps")
    b3 = cases_map["B3_regional_damage"]
    if (
        b3["scenario"] != "S6_outage_resilience"
        or b3["arm"] != "regional_damage"
        or b3["overrides"].get("outage_profile") != "default"
        or b3["overrides"].get("node_fraction") != 0.08
        or b3["overrides"].get("region_lat_deg") != 42.0
        or b3["overrides"].get("region_lon_deg") != -30.0
        or b3["overrides"].get("region_radius_deg") != 31.0
    ):
        raise ValueError("B3_regional_damage calibration mismatch")
    expected_flicker = {
        "outage_profile": "isl_flicker",
        "random_target_count": 240,
        "flicker_rate_per_s": 0.6,
        "flicker_min_s": 0.2,
        "flicker_max_s": 0.8,
    }
    for cid in ("B4_isl_flicker", "B6_flicker_aoi_300ms"):
        case = cases_map[cid]
        if case["arm"] != "isl_flicker" or any(
            case["overrides"].get(k) != v for k, v in expected_flicker.items()
        ):
            raise ValueError(f"{cid}: must use calibrated ISL flicker parameters")
    if b4["overrides"] != cases_map["B6_flicker_aoi_300ms"]["overrides"]:
        raise ValueError("B4/B6 must share the identical flicker trajectory inputs")
    b5 = cases_map["B5_pure_aoi_300ms"]
    if (
        b5["arm"] != "no_outage"
        or b5["overrides"] != b1["overrides"]
        or b5["config_overrides"]["control"]["extra_aoi_lag_s"] != 0.3
        or b1["config_overrides"]["control"]["extra_aoi_lag_s"] != 0.0
    ):
        raise ValueError("B5 must isolate control.extra_aoi_lag_s=0.3 vs B1")
    expected_rain = {
        "outage_profile": "rain_fade",
        "rain_lat_deg": 51.5,
        "rain_lon_deg": -0.12,
        "rain_radius_deg": 2.0,
        "rain_min_scale": 0.10,
        "rain_step_s": 0.5,
        "rain_drift_deg_per_s": 0.04,
        "rain_start_s": 6.0,
        "rain_end_s": 14.0,
        "access_rate_model": "constant",
    }
    if b7["arm"] != "rain_fade" or any(
        b7["overrides"].get(k) != v for k, v in expected_rain.items()
    ):
        raise ValueError("B7_london_rainfade calibration mismatch")

    # Polar PAT dynamics extension.
    d0 = cases_map["D0_polar_clean"]
    d2c = cases_map["D2c_polar_flicker"]
    if (
        d0["scenario"] != "S6_outage_resilience"
        or d0["arm"] != "no_outage"
        or d0["overrides"] != cases_map["D1_polar_pat_reacq"]["overrides"]
        or d0["config_overrides"]["orbit"]["isl_pat_acquisition_s"] != 0.0
        or cases_map["D1_polar_pat_reacq"]["config_overrides"]["orbit"][
            "isl_pat_acquisition_s"
        ]
        != 1.5
    ):
        raise ValueError("D0/D1 polar PAT pairing mismatch")
    expected_polar_flicker = {
        "outage_profile": "isl_flicker",
        "random_target_count": 91,
        "flicker_rate_per_s": 0.6,
        "flicker_min_s": 0.2,
        "flicker_max_s": 0.8,
    }
    if (
        d2c["scenario"] != "S6_outage_resilience"
        or d2c["arm"] != "isl_flicker"
        or any(
            d2c["overrides"].get(k) != v
            for k, v in expected_polar_flicker.items()
        )
        or d2c["overrides"] != cases_map["D2_polar_pat_flicker"]["overrides"]
        or d2c["config_overrides"]["orbit"]["isl_pat_acquisition_s"] != 0.0
        or cases_map["D2_polar_pat_flicker"]["config_overrides"]["orbit"][
            "isl_pat_acquisition_s"
        ]
        != 1.5
    ):
        raise ValueError("D2c/D2 polar flicker PAT pairing mismatch")

    # OOD isolation: unseen 588 shell and unseen OD pairs.
    ood1 = cases_map["OOD1_polar_shell"]
    ood2 = cases_map["OOD2_unseen_od"]
    ood3 = cases_map["OOD3_polar_highlat_od"]
    if (
        ood1["scale"] != "tier1p5_588"
        or ood1["scenario"] != "S1_gravity_corridor"
        or ood1["overrides"]["corridor_pairs"] != a2["overrides"]["corridor_pairs"]
    ):
        raise ValueError("OOD1_polar_shell must use the unseen 588-sat shell and main OD pairs")
    if (
        ood2["scale"] != "tier3_tle"
        or ood2["scenario"] != "S6_outage_resilience"
        or ood2["arm"] != "rain_fade_combined"
        or ood2["overrides"].get("outage_profile") != "rain_fade_combined"
        or any(
            ood2["overrides"].get(k) != v for k, v in expected_flicker.items()
            if k != "outage_profile"
        )
        or any(
            ood2["overrides"].get(k) != b7["overrides"].get(k)
            for k in (
                "rain_lat_deg",
                "rain_lon_deg",
                "rain_radius_deg",
                "rain_min_scale",
                "rain_step_s",
                "rain_drift_deg_per_s",
                "rain_start_s",
                "rain_end_s",
                "access_rate_model",
            )
        )
    ):
        raise ValueError("OOD2_unseen_od must pair unseen TLE OD with B4/B7 disturbances")
    if (
        ood3["scale"] != "tier1p5_588"
        or ood3["scenario"] != "S1_gravity_corridor"
    ):
        raise ValueError("OOD3_polar_highlat_od must use the unseen 588-sat shell")
    ood2_pairs = _undirected_pairs(ood2["overrides"].get("corridor_pairs"), "OOD2_unseen_od")
    ood3_pairs = _undirected_pairs(ood3["overrides"].get("corridor_pairs"), "OOD3_polar_highlat_od")
    if len(ood2_pairs) != 24:
        raise ValueError("OOD2_unseen_od must declare 24 unseen undirected city pairs")
    if len(ood3_pairs) != 16:
        raise ValueError("OOD3_polar_highlat_od must declare 16 unseen high-lat pairs")
    if ood2_pairs & seen_pairs:
        raise ValueError(f"OOD2 overlaps seen pairs: {sorted(ood2_pairs & seen_pairs)}")
    if ood3_pairs & (seen_pairs | ood2_pairs):
        raise ValueError(
            f"OOD3 overlaps seen/OOD2 pairs: {sorted(ood3_pairs & (seen_pairs | ood2_pairs))}"
        )
    if not any("moscow" in pair for pair in ood3_pairs):
        raise ValueError("OOD3_polar_highlat_od must include high-latitude moscow")

    # Nominal packet estimates documented in the design report.
    expected_estimates = {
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
    for cid, expected in expected_estimates.items():
        if not math.isclose(estimated_by_case[cid], expected, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(
                f"{cid}: nominal packet estimate {estimated_by_case[cid]} != {expected}"
            )


@lru_cache(maxsize=1)
def _validated_raw() -> dict[str, Any]:
    raw = json.loads(BENCHMARK_V4_PATH.read_text(encoding="utf-8"))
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
        cid: {key: str(case[key]) for key in _METADATA_FIELDS}
        for cid, case in raw["cases"].items()
    }


def roles() -> dict[str, str]:
    raw = _validated_raw()
    return {cid: str(case["role"]) for cid, case in raw["cases"].items()}


def cases_by_axis(axis: str) -> dict[str, dict[str, Any]]:
    if axis not in _AXES:
        raise ValueError(f"unknown benchmark_v4 axis: {axis!r}")
    return {cid: case for cid, case in cases().items() if case["axis"] == axis}


def validate() -> None:
    _validated_raw()


def tle_1584_input() -> str:
    """Resolve and verify the frozen 1,584-satellite real Starlink Shell-1 TLE."""
    path = Path(os.environ.get("LEO_TLE_1584_PATH", ""))
    if not path.is_absolute() or not path.is_file():
        raise ValueError(
            "LEO_TLE_1584_PATH must point to the frozen 1584-satellite Starlink TLE"
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != _validated_raw()["tle_1584_sha256"]:
        raise ValueError("1584-satellite benchmark ephemeris checksum mismatch")
    return str(path)


def build_capacity_snapshot(cid: str, *, snapshot_s: float = 0.0):
    """Calibrate a real-TLE S1 case with its declared geometry and traffic mix."""
    from . import scenarios

    case = cases()[cid]
    if case["scenario"] != "S1_gravity_corridor" or case["scale"] != "tier3_tle":
        raise ValueError("V4 capacity calibration requires a TLE S1 case")
    args = case["overrides"]
    return scenarios.build_capacity_snapshot(
        case["scenario"], case["scale"], snapshot_s=snapshot_s,
        pairs=args["corridor_pairs"], gravity_alpha=args["gravity_alpha"],
        utc_start_hour=args["utc_start_hour"], isl_mbps=args["isl_mbps"],
        access_mbps=args["access_mbps"], tle_path=tle_1584_input(),
        start_utc=args["start_utc"], ephemeris_dt_s=args["ephemeris_dt_s"],
        ephemeris_max_neighbors=args["ephemeris_max_neighbors"],
        ephemeris_max_isl_km=args["ephemeris_max_isl_km"],
    )
