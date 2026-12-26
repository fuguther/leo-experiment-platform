"""Load and validate the wave-2B two-axis benchmark (benchmark_v3)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

BENCHMARK_V3_SCHEMA = "leo-fast-benchmark/v3-two-axis"
BENCHMARK_V3_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "benchmark_v3_two_axis.json"
)
_FROZEN_TLE_1584_SHA256 = (
    "a8992ef6f06b94a1a7685cd28bb46b3f4932068842289d2574928e3623ae34b4"
)
_ROLES = frozenset({"main", "ood"})
_AXIS_A = "axis_a_load_burst"
_AXIS_B = "axis_b_topology_disruption"
_OOD = "ood"
_AXES = (_AXIS_A, _AXIS_B, _OOD)
_EXPECTED_CONTRACT = {
    "isl_mbps": 200.0,
    "access_mbps": 1000.0,
    "max_hops": 64,
    "granularity": "packet",
    "control_interval_s": 0.05,
    "control_vis_k": 2,
    "control_ttl_s": 2.0,
    "min_duration_s": 18.0,
    "min_warmup_s": 3.0,
    "min_steady_s": 15.0,
    "target_q_max_ms_range": [5.0, 12.0],
    "max_rain_drift_deg_per_s": 0.05,
    "max_flicker_rate_per_s": 0.8,
}
_EXPECTED_CASE_IDS = frozenset(
    {
        "A0_gatekeeper_0p6x",
        "A1_load_0p8x",
        "A2_load_1p0x",
        "A3_load_1p2x",
        "A4_load_1p5x",
        "A5_hotspot_shift_1p6x",
        "A6_mega1584_longhaul_1p4x",
        "B1a_starlink1584_t00",
        "B1b_starlink1584_t15",
        "B1c_starlink1584_fault",
        "B2a_regional_damage",
        "B2b_isl_flicker",
        "B2c_pure_aoi_lag_300ms",
        "B2d_flicker_plus_aoi_300ms",
        "B2e_rainfade_onset_recovery",
        "OOD1_shell588_highload",
        "OOD2_unseen_pairs_fault_rain",
        "OOD3_highlat_unseen",
    }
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
_S6_ARM_PROFILE = {
    "regional_damage": "default",
    "isl_flicker": "isl_flicker",
    "rain_fade": "rain_fade",
    "rain_fade_combined": "rain_fade_combined",
}
_CASE_AXIS_ROLE = {
    **{
        cid: (_AXIS_A, "main")
        for cid in (
            "A0_gatekeeper_0p6x",
            "A1_load_0p8x",
            "A2_load_1p0x",
            "A3_load_1p2x",
            "A4_load_1p5x",
            "A5_hotspot_shift_1p6x",
            "A6_mega1584_longhaul_1p4x",
        )
    },
    **{
        cid: (_AXIS_B, "main")
        for cid in (
            "B1a_starlink1584_t00",
            "B1b_starlink1584_t15",
            "B1c_starlink1584_fault",
            "B2a_regional_damage",
            "B2b_isl_flicker",
            "B2c_pure_aoi_lag_300ms",
            "B2d_flicker_plus_aoi_300ms",
            "B2e_rainfade_onset_recovery",
        )
    },
    **{
        cid: (_OOD, "ood")
        for cid in (
            "OOD1_shell588_highload",
            "OOD2_unseen_pairs_fault_rain",
            "OOD3_highlat_unseen",
        )
    },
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
    }
)
_B1A_START_UTC = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
_B1B_PHASE_DELTAS = (timedelta(seconds=15), timedelta(minutes=15))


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


def _extra_aoi_lag(config_overrides: Mapping[str, Any], cid: str) -> float:
    value = config_overrides["control"].get("extra_aoi_lag_s", 0.0)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{cid}: control.extra_aoi_lag_s must be numeric")
    return float(value)


def _known_pairs(case: Mapping[str, Any]) -> set[tuple[str, str]]:
    rows = case.get("overrides", {}).get("corridor_pairs", ())
    return {tuple(sorted((str(row[0]), str(row[1])))) for row in rows}


def _single_factor_base(case: Mapping[str, Any]) -> tuple[Any, Any]:
    overrides = deepcopy(dict(case["overrides"]))
    overrides.pop("load_mbps", None)
    return overrides, deepcopy(dict(case["config_overrides"]))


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
            f"benchmark_v3 top-level keys mismatch: {sorted(set(raw) ^ expected_top)}"
        )
    if raw["schema_version"] != BENCHMARK_V3_SCHEMA:
        raise ValueError("unsupported benchmark_v3 schema")
    if raw["selection_policy"] != {
        "aggregate_roles": ["main"],
        "selectable_roles": [],
    }:
        raise ValueError("benchmark_v3 roles cannot select checkpoints")
    if raw["tle_1584_sha256"] != _FROZEN_TLE_1584_SHA256:
        raise ValueError("benchmark_v3 must use the frozen 1584-satellite TLE hash")

    axes = raw["axes"]
    if not isinstance(axes, Mapping) or set(axes) != set(_AXES):
        raise ValueError("benchmark_v3 axes must declare axis_a, axis_b and ood")
    if any(not isinstance(axes[name], Mapping) or not axes[name] for name in _AXES):
        raise ValueError("benchmark_v3 axis declarations must be non-empty mappings")

    contract = raw["physical_contract"]
    if not isinstance(contract, Mapping) or set(contract) != set(_EXPECTED_CONTRACT):
        raise ValueError("benchmark_v3 physical_contract keys mismatch")
    for key, expected in _EXPECTED_CONTRACT.items():
        if contract[key] != expected:
            raise ValueError(
                f"benchmark_v3 physical_contract.{key} must equal {expected!r}"
            )

    cases_map = raw["cases"]
    if not isinstance(cases_map, dict) or set(cases_map) != _EXPECTED_CASE_IDS:
        raise ValueError("benchmark_v3 requires exactly the 18 specified sub-cases")

    from .experiment_runner import SCENARIO_NAMES, SUPPORTED_SCALES
    from . import scenarios

    seen_pairs: set[tuple[str, str]] = set()
    for constant in (
        "_DEFAULT_TRANSATLANTIC",
        "_DEFAULT_TRANSPACIFIC",
        "_DEFAULT_LONG_HAUL",
        "_DEFAULT_MICRO_PAIRS",
        "_DEFAULT_SYMMETRIC_PAIRS",
    ):
        seen_pairs.update(tuple(sorted(pair)) for pair in getattr(scenarios, constant))

    main_ids: set[str] = set()
    ood_ids: set[str] = set()
    axis_counts: dict[str, int] = defaultdict(int)
    scaling_ratios: list[float] = []
    low_q, high_q = contract["target_q_max_ms_range"]
    isl_bps = float(contract["isl_mbps"]) * 1_000_000.0

    for cid, case in cases_map.items():
        if not isinstance(case, Mapping) or set(case) != set(_CASE_FIELDS):
            raise ValueError(f"{cid}: case fields mismatch")
        role = case["role"]
        if role not in _ROLES:
            raise ValueError(f"{cid}: invalid role {role!r}")
        axis = case["axis"]
        if axis not in _AXES:
            raise ValueError(f"{cid}: invalid axis {axis!r}")
        if role == "ood" and axis != _OOD:
            raise ValueError(f"{cid}: ood role must use the ood axis")
        if role == "main" and axis == _OOD:
            raise ValueError(f"{cid}: ood axis cannot contain main cases")
        expected_axis, expected_role = _CASE_AXIS_ROLE[cid]
        if axis != expected_axis or role != expected_role:
            raise ValueError(
                f"{cid}: axis/role must be {expected_axis}/{expected_role}"
            )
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

        case_blob = json.dumps(case, ensure_ascii=False)
        if "starlink360" in case_blob or "brick_3isl" in case_blob:
            raise ValueError(f"{cid}: obsolete starlink360/brick_3isl inputs are forbidden")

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
        unknown_cov = set(cov) - _ALLOWED_CONFIG_OVERRIDE_KEYS
        if unknown_cov:
            raise ValueError(
                f"{cid}: protected config_overrides keys: {sorted(unknown_cov)}"
            )
        if ov.get("isl_mbps") != contract["isl_mbps"]:
            raise ValueError(f"{cid}: isl_mbps must match unified contract")
        if ov.get("access_mbps") != contract["access_mbps"]:
            raise ValueError(f"{cid}: access_mbps must match unified contract")
        if ov.get("control_vis_k") != contract["control_vis_k"]:
            raise ValueError(f"{cid}: overrides.control_vis_k must match unified contract")
        if cov.get("max_hops") != contract["max_hops"]:
            raise ValueError(f"{cid}: max_hops must match unified contract")
        if cov.get("granularity") != "packet":
            raise ValueError(f"{cid}: granularity must be 'packet'")
        control = cov.get("control")
        if (
            not isinstance(control, Mapping)
            or control.get("enabled") is not True
            or control.get("interval_s") != contract["control_interval_s"]
            or control.get("vis_k") != contract["control_vis_k"]
            or control.get("extra_aoi_lag_per_hop") is not False
        ):
            raise ValueError(f"{cid}: control contract mismatch")
        if control.get("ttl_s") != contract["control_ttl_s"]:
            raise ValueError(
                f"{cid}: control.ttl_s must equal {contract['control_ttl_s']!r}"
            )

        duration_s = ov.get("duration_s")
        warmup_s = ov.get("warmup_s")
        if not isinstance(duration_s, (int, float)) or not isinstance(
            warmup_s, (int, float)
        ):
            raise ValueError(f"{cid}: duration_s and warmup_s are required")
        if duration_s < contract["min_duration_s"]:
            raise ValueError(f"{cid}: duration_s must be >= {contract['min_duration_s']}")
        if warmup_s < contract["min_warmup_s"]:
            raise ValueError(f"{cid}: warmup_s must be >= {contract['min_warmup_s']}")
        if duration_s - warmup_s < contract["min_steady_s"]:
            raise ValueError(f"{cid}: steady_s must be >= {contract['min_steady_s']}")
        if ov.get("outage_profile") in ("rain_fade", "rain_fade_combined"):
            if "rain_drift_deg_per_s" not in ov:
                raise ValueError(
                    f"{cid}: rain fade requires explicit rain_drift_deg_per_s"
                )
            if ov.get("access_rate_model") not in ("constant", "dvbs2x"):
                raise ValueError(
                    f"{cid}: rain fade requires explicit access_rate_model"
                )
        flows_per_pair_raw = ov.get("flows_per_pair", 1)
        if (
            isinstance(flows_per_pair_raw, (int, float))
            and not isinstance(flows_per_pair_raw, bool)
            and flows_per_pair_raw > 1
        ):
            if ov.get("flow_assignment") != "independent_poisson":
                raise ValueError(
                    f"{cid}: multi-flow cases require flow_assignment='independent_poisson'"
                )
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

        capacity = cov.get("packet_pool_capacity")
        if (
            not isinstance(capacity, (int, float))
            or isinstance(capacity, bool)
            or not math.isfinite(float(capacity))
            or capacity <= 0
        ):
            raise ValueError(f"{cid}: packet_pool_capacity must be a positive number")
        load_mbps = ov.get("load_mbps")
        if (
            not isinstance(load_mbps, (int, float))
            or isinstance(load_mbps, bool)
            or not math.isfinite(float(load_mbps))
            or load_mbps <= 0
        ):
            raise ValueError(f"{cid}: load_mbps must be a positive number")
        # S9 runs three 20/25 s phases whose integrated load equals
        # duration_s + 40 s at the nominal load_mbps.
        budget_seconds = float(duration_s)
        if case["scenario"] == "S9_hotspot_shift_overflow":
            budget_seconds += 40.0
        estimated_packets = (
            float(load_mbps) * 1_000_000.0 / 12_000.0 * budget_seconds
        )
        if estimated_packets > float(capacity):
            raise ValueError(
                f"{cid}: estimated packets {estimated_packets:.0f} exceed "
                f"packet_pool_capacity {capacity}"
            )

        if scale == "tier3_tle":
            if ov.get("tle_path") != "${LEO_TLE_1584_PATH}":
                raise ValueError(f"{cid}: tier3_tle must use ${LEO_TLE_1584_PATH}")
        elif "tle_path" in ov:
            raise ValueError(f"{cid}: tle_path is only valid for tier3_tle")
        if role == "main" and scale == "tier1p5_588":
            raise ValueError(f"{cid}: OOD 588-sat shell leaked into main suite")

        if case["scenario"] == "S6_outage_resilience":
            arm = case["arm"]
            if arm not in _S6_ARM_PROFILE:
                raise ValueError(f"{cid}: unsupported S6 arm {arm!r}")
            if ov.get("outage_profile") != _S6_ARM_PROFILE[arm]:
                raise ValueError(
                    f"{cid}: S6 arm {arm!r} must pair with outage_profile="
                    f"{_S6_ARM_PROFILE[arm]!r}"
                )
        elif "outage_profile" in ov:
            raise ValueError(f"{cid}: outage_profile is only valid for S6")
        if case["scenario"] in ("S1_gravity_corridor", "S6_outage_resilience"):
            if "gravity_alpha" not in ov or ov["gravity_alpha"] != 0.5:
                raise ValueError(
                    f"{cid}: S1/S6 cases must explicitly declare gravity_alpha=0.5"
                )
            if "utc_start_hour" not in ov or ov["utc_start_hour"] != 14.0:
                raise ValueError(
                    f"{cid}: S1/S6 cases must explicitly declare utc_start_hour=14.0"
                )

        # Unified buffer scaling: explicit ISL buffer and learning normaliser.
        links_cfg = cov.get("links")
        learning_cfg = cov.get("learning")
        if (
            not isinstance(links_cfg, Mapping)
            or set(links_cfg) != {"isl"}
            or not isinstance(links_cfg.get("isl"), Mapping)
            or set(links_cfg["isl"]) != {"buffer_bits"}
        ):
            raise ValueError(
                f"{cid}: config_overrides.links may only set isl.buffer_bits"
            )
        if not isinstance(learning_cfg, Mapping) or set(learning_cfg) != {
            "unbounded_queue_norm_bits"
        }:
            raise ValueError(
                f"{cid}: config_overrides.learning may only set "
                "unbounded_queue_norm_bits"
            )
        buffer_bits = links_cfg["isl"].get("buffer_bits")
        if (
            not isinstance(buffer_bits, (int, float))
            or isinstance(buffer_bits, bool)
            or buffer_bits <= 0
        ):
            raise ValueError(f"{cid}: explicit links.isl.buffer_bits is required")
        if not isinstance(learning_cfg, Mapping):
            raise ValueError(f"{cid}: config_overrides.learning is required")
        unbounded_bits = learning_cfg.get("unbounded_queue_norm_bits")
        if (
            not isinstance(unbounded_bits, (int, float))
            or isinstance(unbounded_bits, bool)
            or unbounded_bits <= 0
        ):
            raise ValueError(
                f"{cid}: explicit learning.unbounded_queue_norm_bits is required"
            )
        q_max_ms = float(buffer_bits) / isl_bps * 1000.0
        if not low_q <= q_max_ms <= high_q:
            raise ValueError(
                f"{cid}: Q_max_ms={q_max_ms:.3f} outside [{low_q}, {high_q}]"
            )
        ratio = float(unbounded_bits) / float(buffer_bits)
        if not 0.15 <= ratio <= 0.35:
            raise ValueError(f"{cid}: unbounded_queue_norm/buffer ratio {ratio:.3f} outside [0.15,0.35]")
        scaling_ratios.append(ratio)

        axis_counts[axis] += 1
        if role == "main":
            main_ids.add(cid)
            seen_pairs.update(_known_pairs(case))
        else:
            ood_ids.add(cid)

    if len(main_ids) != 15 or len(ood_ids) != 3:
        raise ValueError(
            f"expected 15 main + 3 OOD sub-cases, got {len(main_ids)} + {len(ood_ids)}"
        )
    if (
        axis_counts[_AXIS_A] != 7
        or axis_counts[_AXIS_B] != 8
        or axis_counts[_OOD] != 3
    ):
        raise ValueError("benchmark_v3 axis cardinalities must be 7 + 8 + 3")
    if max(scaling_ratios) - min(scaling_ratios) > 0.02:
        raise ValueError("benchmark_v3 scaling ratio drifts across shells")

    # Axis A: monotone single-factor load ladder and calibrated burst/hotspot cases.
    expected_tiers = {
        "A0_gatekeeper_0p6x": "0.6x_gatekeeper",
        "A1_load_0p8x": "0.8x",
        "A2_load_1p0x": "1.0x",
        "A3_load_1p2x": "1.2x",
        "A4_load_1p5x": "1.5x",
        "A5_hotspot_shift_1p6x": "1.5_1.8x_local_overload",
        "A6_mega1584_longhaul_1p4x": "1.2_1.5x",
    }
    for cid, tier in expected_tiers.items():
        if cases_map[cid]["load_tier"] != tier:
            raise ValueError(f"{cid}: load_tier must be {tier!r}")
    ladder_ids = (
        "A0_gatekeeper_0p6x",
        "A1_load_0p8x",
        "A2_load_1p0x",
        "A3_load_1p2x",
        "A4_load_1p5x",
    )
    base_a2 = _single_factor_base(cases_map["A2_load_1p0x"])
    a2_case = cases_map["A2_load_1p0x"]
    a2_load = float(a2_case["overrides"]["load_mbps"])
    for cid in ladder_ids:
        case = cases_map[cid]
        if (
            case["scenario"] != a2_case["scenario"]
            or case["scale"] != a2_case["scale"]
            or case["arm"] != a2_case["arm"]
            or case["topology_family"] != a2_case["topology_family"]
            or _single_factor_base(case) != base_a2
        ):
            raise ValueError(f"{cid}: load ladder must be single-factor vs A2_load_1p0x")
    expected_ratios = {
        "A0_gatekeeper_0p6x": 0.6,
        "A1_load_0p8x": 0.8,
        "A2_load_1p0x": 1.0,
        "A3_load_1p2x": 1.2,
        "A4_load_1p5x": 1.5,
    }
    previous = 0.0
    for cid in ladder_ids:
        load = float(cases_map[cid]["overrides"]["load_mbps"])
        if load <= previous:
            raise ValueError("axis A load ladder must be strictly increasing")
        previous = load
        expected_ratio = expected_ratios[cid]
        if abs(load / a2_load - expected_ratio) > 1e-9:
            raise ValueError(
                f"{cid}: load_mbps ratio {load / a2_load} != {expected_ratio}"
            )
    a5 = cases_map["A5_hotspot_shift_1p6x"]
    if a5["scenario"] != "S9_hotspot_shift_overflow":
        raise ValueError("A5_hotspot_shift_1p6x must use S9_hotspot_shift_overflow")
    if float(a5["overrides"]["duration_s"]) <= 45.0:
        raise ValueError("A5_hotspot_shift_1p6x requires duration_s > 45.0")
    a5_peak_mbps = 3.0 * float(a5["overrides"]["load_mbps"])
    if a5_peak_mbps < 1200.0:
        raise ValueError(
            f"A5_hotspot_shift_1p6x phase2 peak must be >= 1200.0 Mbps, got {a5_peak_mbps}"
        )
    raw_pairs_count = a5["overrides"].get("pairs_per_phase", 2)
    if not isinstance(raw_pairs_count, int) or isinstance(raw_pairs_count, bool):
        raise ValueError("A5_hotspot_shift_1p6x pairs_per_phase must be an integer")
    a5_pairs_count = raw_pairs_count
    a5_max_pairs = min(
        len(scenarios._DEFAULT_TRANSATLANTIC), len(scenarios._DEFAULT_TRANSPACIFIC)
    )
    if a5_pairs_count < 1 or a5_pairs_count > a5_max_pairs:
        raise ValueError(
            f"A5_hotspot_shift_1p6x pairs_per_phase must be in [1, {a5_max_pairs}]"
        )
    a5_phase2_pairs = scenarios._DEFAULT_TRANSPACIFIC[:a5_pairs_count]
    a5_city_by_id = {city.id: city for city in scenarios.TOP_50_CITIES}
    a5_access_cap = 0.95 * float(a5["overrides"]["access_mbps"])
    a5_alpha = float(a5["overrides"].get("gravity_alpha", 1.0))
    for bin_idx in range(20):
        weights = scenarios._corridor_weights(
            a5_city_by_id, a5_phase2_pairs, a5_alpha, bin_idx + 0.5
        )
        w_sum = sum(weights)
        if w_sum <= 0.0:
            raise ValueError("A5_hotspot_shift_1p6x phase2 weights sum to zero")
        city_up: dict[str, float] = defaultdict(float)
        city_dn: dict[str, float] = defaultdict(float)
        for (src_id, dst_id), w in zip(a5_phase2_pairs, weights, strict=True):
            mbps = a5_peak_mbps * w / w_sum
            city_up[src_id] += mbps
            city_dn[dst_id] += mbps
        if max(city_up.values(), default=0.0) >= a5_access_cap or max(
            city_dn.values(), default=0.0
        ) >= a5_access_cap:
            raise ValueError(
                "A5_hotspot_shift_1p6x phase2 single-city access demand exceeds 0.95 * access_mbps"
            )
    a6 = cases_map["A6_mega1584_longhaul_1p4x"]
    a6_ratio = float(a6["overrides"]["load_mbps"]) / a2_load
    if (
        a6["scale"] != "tier2_1584"
        or a6["scenario"] != "S1_gravity_corridor"
        or not 1.2 <= a6_ratio <= 2.5
    ):
        # 1584-sat shell capacity scales above the 288-sat A2 baseline
        # (1500 Mbps); 3200 Mbps is 2.13x A2 while staying under the 5M
        # diagnostic packet cap.
        raise ValueError("A6_mega1584_longhaul_1p4x must be 1584-sat 1.2-2.5x high load")

    # Axis B: multi-phase 1584 TLE, isolated faults and genuinely pure AoI lag.
    b1a = cases_map["B1a_starlink1584_t00"]
    b1b = cases_map["B1b_starlink1584_t15"]
    for cid in ("B1a_starlink1584_t00", "B1b_starlink1584_t15"):
        case = cases_map[cid]
        if (
            case["scale"] != "tier3_tle"
            or case["scenario"] != "S1_gravity_corridor"
            or case["overrides"].get("tle_path") != "${LEO_TLE_1584_PATH}"
        ):
            raise ValueError(f"{cid}: must be a 1584-satellite TLE corridor case")
    b1a_start = _parse_utc(b1a["overrides"].get("start_utc"), "B1a_starlink1584_t00")
    b1b_start = _parse_utc(b1b["overrides"].get("start_utc"), "B1b_starlink1584_t15")
    if b1a_start != _B1A_START_UTC:
        raise ValueError(
            f"B1a_starlink1584_t00 start_utc must be 2026-12-06T12:00:00Z, got {b1a_start.isoformat()}"
        )
    if b1b_start - b1a_start not in _B1B_PHASE_DELTAS:
        raise ValueError(
            "B1b_starlink1584_t15 start_utc must be B1a + 15 s or + 15 min"
        )
    b1a_rest = deepcopy(dict(b1a["overrides"]))
    b1b_rest = deepcopy(dict(b1b["overrides"]))
    b1a_rest.pop("start_utc", None)
    b1b_rest.pop("start_utc", None)
    if (
        b1a_rest != b1b_rest
        or b1a["config_overrides"] != b1b["config_overrides"]
        or b1a["scale"] != b1b["scale"]
    ):
        raise ValueError("B1a/B1b must differ only by orbital start_utc")
    b1c = cases_map["B1c_starlink1584_fault"]
    if (
        b1c["scale"] != "tier3_tle"
        or b1c["scenario"] != "S6_outage_resilience"
        or b1c["arm"] != "isl_flicker"
        or b1c["overrides"].get("outage_profile") != "isl_flicker"
        or b1c["overrides"].get("tle_path") != "${LEO_TLE_1584_PATH}"
    ):
        raise ValueError("B1c_starlink1584_fault must pair 1584 TLE with isl_flicker")
    for key in (
        "load_mbps",
        "gravity_alpha",
        "utc_start_hour",
        "corridor_pairs",
        "duration_s",
        "warmup_s",
        "flows_per_pair",
        "flow_assignment",
        "start_utc",
    ):
        if b1c["overrides"].get(key) != b1a["overrides"].get(key):
            raise ValueError(
                f"B1c_starlink1584_fault must match B1a_starlink1584_t00 on {key}"
            )
    for cid in (
        "B2a_regional_damage",
        "B2b_isl_flicker",
        "B2c_pure_aoi_lag_300ms",
        "B2d_flicker_plus_aoi_300ms",
        "B2e_rainfade_onset_recovery",
    ):
        case = cases_map[cid]
        if case["scale"] != "tier1p5_288" or case["topology_family"] != "walker_regular":
            raise ValueError(f"{cid}: axis B controls must use tier1p5_288 Walker")
    if (
        cases_map["B2a_regional_damage"]["scenario"] != "S6_outage_resilience"
        or cases_map["B2a_regional_damage"]["arm"] != "regional_damage"
    ):
        raise ValueError("B2a_regional_damage must use S6 arm regional_damage")
    for cid in ("B2b_isl_flicker", "B2d_flicker_plus_aoi_300ms"):
        case = cases_map[cid]
        if (
            case["scenario"] != "S6_outage_resilience"
            or case["arm"] != "isl_flicker"
            or case["overrides"].get("outage_profile") != "isl_flicker"
        ):
            raise ValueError(f"{cid}: must use S6 isl_flicker")
    b2c = cases_map["B2c_pure_aoi_lag_300ms"]
    if (
        b2c["scenario"] in ("S6_outage_resilience", "S10_solar_rain_lfa")
        or b2c["arm"] != "default"
        or "outage_profile" in b2c["overrides"]
    ):
        raise ValueError("B2c_pure_aoi_lag_300ms must use an outage-free scenario")
    a2_lag = _extra_aoi_lag(a2_case["config_overrides"], "A2_load_1p0x")
    b2c_copy = deepcopy(dict(b2c))
    b2c_lag = b2c_copy["config_overrides"]["control"].pop("extra_aoi_lag_s", None)
    if (
        b2c_lag != 0.30
        or a2_lag != 0.0
        or b2c_copy["scenario"] != a2_case["scenario"]
        or b2c_copy["scale"] != a2_case["scale"]
        or b2c_copy["arm"] != a2_case["arm"]
        or b2c_copy["overrides"] != a2_case["overrides"]
        or b2c_copy["config_overrides"] != a2_case["config_overrides"]
    ):
        raise ValueError(
            "B2c_pure_aoi_lag_300ms must match A2_load_1p0x except "
            "control.extra_aoi_lag_s=0.30"
        )
    b2b = cases_map["B2b_isl_flicker"]
    b2b_lag = _extra_aoi_lag(b2b["config_overrides"], "B2b_isl_flicker")
    b2d_copy = deepcopy(dict(cases_map["B2d_flicker_plus_aoi_300ms"]))
    b2d_lag = b2d_copy["config_overrides"]["control"].pop("extra_aoi_lag_s", None)
    if (
        b2d_lag != 0.30
        or b2b_lag != 0.0
        or b2d_copy["scenario"] != b2b["scenario"]
        or b2d_copy["scale"] != b2b["scale"]
        or b2d_copy["arm"] != b2b["arm"]
        or b2d_copy["overrides"] != b2b["overrides"]
        or b2d_copy["config_overrides"] != b2b["config_overrides"]
    ):
        raise ValueError(
            "B2d_flicker_plus_aoi_300ms must match B2b_isl_flicker except "
            "control.extra_aoi_lag_s=0.30"
        )
    b2e = cases_map["B2e_rainfade_onset_recovery"]
    if (
        b2e["scenario"] != "S6_outage_resilience"
        or b2e["arm"] != "rain_fade"
        or b2e["overrides"].get("outage_profile") != "rain_fade"
        or "rain_drift_deg_per_s" not in b2e["overrides"]
        or abs(float(b2e["overrides"]["rain_drift_deg_per_s"]))
        > contract["max_rain_drift_deg_per_s"]
    ):
        raise ValueError("B2e_rainfade_onset_recovery must use slow-drift rain_fade")
    for cid in (
        "B2a_regional_damage",
        "B2b_isl_flicker",
        "B2c_pure_aoi_lag_300ms",
        "B2d_flicker_plus_aoi_300ms",
        "B2e_rainfade_onset_recovery",
    ):
        case = cases_map[cid]
        for key in ("load_mbps", "gravity_alpha", "utc_start_hour", "corridor_pairs"):
            if case["overrides"].get(key) != a2_case["overrides"].get(key):
                raise ValueError(
                    f"{cid}: Axis-B Walker cases must match A2_load_1p0x on {key}"
                )

    # OOD: unseen shell / unseen pairs / unseen high-latitude pairs.
    ood1 = cases_map["OOD1_shell588_highload"]
    ood2 = cases_map["OOD2_unseen_pairs_fault_rain"]
    ood3 = cases_map["OOD3_highlat_unseen"]
    if ood1["scale"] != "tier1p5_588" or ood1["scenario"] != "S1_gravity_corridor":
        raise ValueError("OOD1_shell588_highload must use the unseen 588-sat shell")
    # 2600 Mbps is the highest 100-Mbps step <= 3200 whose 24-pair corridor
    # demand keeps max_cell_downlink_pressure_ratio < 0.95.
    if (
        ood2["scale"] != "tier1p5_288"
        or ood2["scenario"] != "S6_outage_resilience"
        or ood2["arm"] != "rain_fade_combined"
        or ood2["overrides"].get("outage_profile") != "rain_fade_combined"
    ):
        raise ValueError("OOD2_unseen_pairs_fault_rain must use S6 rain_fade_combined")
    if ood3["scale"] != "tier1p5_588" or ood3["scenario"] != "S1_gravity_corridor":
        raise ValueError("OOD3_highlat_unseen must use the unseen 588-sat shell")
    ood2_pairs = _known_pairs(ood2)
    ood3_pairs = _known_pairs(ood3)
    if not ood2_pairs or not ood3_pairs:
        raise ValueError("OOD2/OOD3 must declare explicit unseen corridor_pairs")
    if ood2_pairs & seen_pairs:
        raise ValueError(f"OOD2 overlaps seen pairs: {sorted(ood2_pairs & seen_pairs)}")
    if ood3_pairs & (seen_pairs | ood2_pairs):
        raise ValueError(
            f"OOD3 overlaps seen/OOD2 pairs: {sorted(ood3_pairs & (seen_pairs | ood2_pairs))}"
        )
    if not any("moscow" in pair for pair in ood3_pairs):
        raise ValueError("OOD3_highlat_unseen must include the built-in high-latitude moscow")


@lru_cache(maxsize=1)
def _validated_raw() -> dict[str, Any]:
    raw = json.loads(BENCHMARK_V3_PATH.read_text(encoding="utf-8"))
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


def cases_by_axis(axis: str) -> dict[str, dict[str, Any]]:
    if axis not in _AXES:
        raise ValueError(f"unknown benchmark_v3 axis: {axis!r}")
    return {cid: case for cid, case in cases().items() if case["axis"] == axis}


def validate() -> None:
    _validated_raw()


def tle_1584_input() -> str:
    """Resolve and verify the frozen 1,584-satellite real Starlink Shell-1 TLE."""
    path = Path(os.environ.get("LEO_TLE_1584_PATH", ""))
    if not path.is_absolute() or not path.is_file():
        raise ValueError("LEO_TLE_1584_PATH must point to the frozen 1584-satellite Starlink TLE")
    if hashlib.sha256(path.read_bytes()).hexdigest() != _validated_raw()["tle_1584_sha256"]:
        raise ValueError("1584-satellite benchmark ephemeris checksum mismatch")
    return str(path)
