"""Strict paper-facing configuration contract and effective-diff guard.

The paper path deliberately rejects hidden defaults and legacy compatibility
knobs.  All paper-critical top-level fields must be supplied explicitly, the
returned normalized mapping is complete (including every default field) and
the SHA-256 digest is computed over that complete canonical mapping.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from leo_fast import config as _config


PAPER_ALLOWED_POLICIES: frozenset[str] = frozenset(
    {
        "shortest_propagation",
        "shortest_delay",
        "flowlet_ecmp",
        "brace_control",
        "elb_transition_control",
        "ti_lfa_srdt",
        "ddv",
        "ddv_causal_pred",
        "ddv_loop_escape",
        "learned",
        "primal_cvar",
        "wide_corridor",
    }
)

# Legacy keys and legacy values that must never appear in a paper config.
FORBIDDEN_LEGACY_KEYS: frozenset[str] = frozenset(
    {
        "skylink_snapshot_feedback",
        "dead_end_crankback_ttl_s",
        "dead_end_crankback_capacity",
        "dead_end_prior_penalty",
        "dtdr_avoid_ttl_s",
        "edge_aux_weight",
        "edge_switch_penalty",
        "edge_switch_detour_weight",
        "edge_switch_detour_norm_s",
        "edge_pbrs_weight",
        "knn_legacy",
    }
)

_REQUIRED_TOP_LEVEL: tuple[str, ...] = (
    "routing",
    "granularity",
    "max_hops",
    "duration_s",
    "warmup_s",
    "seed",
    "device",
    "diag_track_packet_revisit",
    "orbit",
    "links",
    "access",
    "control",
    "routing_params",
)

_REQUIRED_ORBIT_FIELDS: tuple[str, ...] = (
    "topology_mode",
    "min_isl_clearance_km",
    "min_elevation_deg",
)
_REQUIRED_ACCESS_FIELDS: tuple[str, ...] = (
    "flow_ingress_mode",
    "max_ingress_beams",
)
_REQUIRED_CONTROL_FIELDS: tuple[str, ...] = (
    "enabled",
    "local_telemetry_mode",
    "interval_s",
    "trigger",
    "advertise_visible_egress",
    "extra_aoi_lag_per_hop",
)
_REQUIRED_ROUTING_PARAMS_FIELDS: tuple[str, ...] = (
    "multi_egress_anycast",
    "attempt_isl_admission",
)

_ALLOWED_TOP_LEVEL_FIELDS: frozenset[str] = frozenset(
    (set(_config._ROOT_FIELDS) | {"device", "overrides"}) - FORBIDDEN_LEGACY_KEYS
)

_ORBIT_PAPER_FIELDS = frozenset({"topology_mode", "overrides"})
_ORBIT_OVERRIDE_FIELDS = frozenset(
    {
        "topology_mode",
        "ephemeris_topology_mode",
        "min_isl_clearance_km",
        "min_elevation_deg",
    }
)
_CORRIDOR_FIELDS = frozenset(
    {
        "policy",
        "k",
        "edge_penalty",
        "node_penalty",
        "feedback_enabled",
        "repair_enabled",
        "min_dwell_s",
        "schedule",
        "actor_v2",
        "fluid_failure_ads",
        "buffer_norm_wait",
        "identity_salt",
    }
)

_CONTROL_OPTIONAL_DEFAULTS = {
    "advertise_visible_egress": False,
    "corridor_geo_v3": False,
    "extra_aoi_lag_s": 0.0,
}
_TOP_LEVEL_OPTIONAL_DEFAULTS = {
    "flowlet_ddv_reversal_break": False,
    "flowlet_ddv_reversal_margin_s": 0.015,
    "cooldown_s": 0.0,
}


def _require_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} 必须是映射，实际为 {type(value).__name__}")
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{path} 的键必须是字符串，实际为 {key!r}")
        result[key] = item
    return result


def _validate_known_keys(
    value: Mapping[str, Any], allowed: frozenset[str], path: str
) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{path} 存在非法未知字段 (unknown fields): {', '.join(unknown)}")


def _find_forbidden(value: Any, path: str = "") -> list[str]:
    violations: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and key in FORBIDDEN_LEGACY_KEYS:
                violations.append(f"{child_path} (key={key!r})")
            violations.extend(_find_forbidden(item, child_path))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            violations.extend(_find_forbidden(item, f"{path}[{index}]"))
    elif isinstance(value, str):
        if value in FORBIDDEN_LEGACY_KEYS:
            violations.append(f"{path} (value={value!r})")
    return violations


def _strip_forbidden(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_forbidden(item)
            for key, item in value.items()
            if key not in FORBIDDEN_LEGACY_KEYS
        }
    if isinstance(value, list):
        return [_strip_forbidden(item) for item in value]
    if isinstance(value, tuple):
        return [_strip_forbidden(item) for item in value]
    if isinstance(value, str) and value in FORBIDDEN_LEGACY_KEYS:
        return None
    return copy.deepcopy(value)


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} 必须是有限数值，实际为 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path} 必须是有限数值，实际为 {value!r}")
    return result


def _integer(value: Any, path: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{path} 必须是整数，实际为 {value!r}")
    return value


def _boolean(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{path} 必须是布尔值，实际为 {value!r}")
    return value


def _normalize_links(raw_links: Any) -> dict[str, Any]:
    if isinstance(raw_links, Mapping):
        links_map = _require_mapping(raw_links, "links")
        _validate_known_keys(
            links_map, frozenset(_config._LINK_NAMES), "links"
        )
        provided = links_map
    elif isinstance(raw_links, Sequence) and not isinstance(raw_links, (str, bytes)):
        if len(raw_links) != 3:
            raise ValueError("links 必须包含 isl, uplink, downlink 三项")
        provided = dict(zip(_config._LINK_NAMES, raw_links, strict=True))
    else:
        raise ValueError("links 必须是映射或三项序列")

    normalized: dict[str, Any] = {}
    for name in _config._LINK_NAMES:
        base = _strip_forbidden(copy.deepcopy(_config._DEFAULTS["links"][name]))
        raw_link = provided.get(name, {})
        link_map = _require_mapping(raw_link, f"links.{name}")
        _validate_known_keys(link_map, _config._LINK_FIELDS, f"links.{name}")
        if "rf" in link_map:
            rf_map = _require_mapping(link_map["rf"], f"links.{name}.rf")
            _validate_known_keys(rf_map, _config._RF_FIELDS, f"links.{name}.rf")
            base["rf"].update(copy.deepcopy(rf_map))
        for key, item in link_map.items():
            if key == "rf":
                continue
            base[key] = copy.deepcopy(item)

        _integer(base["buffer_bits"], f"links.{name}.buffer_bits")
        if base["buffer_bits"] < 0:
            raise ValueError(f"links.{name}.buffer_bits 必须 >= 0")
        _number(base["constant_bps"], f"links.{name}.constant_bps")
        if base["rate_model"] not in ("constant", "dvbs2x"):
            raise ValueError(f"links.{name}.rate_model 非法: {base['rate_model']!r}")
        if base["rate_model"] == "constant" and float(base["constant_bps"]) <= 0.0:
            raise ValueError(f"links.{name}.constant_bps 必须 > 0")
        if base["drop_policy"] not in ("drop_tail", "head_drop"):
            raise ValueError(f"links.{name}.drop_policy 非法: {base['drop_policy']!r}")
        _integer(base["ecn_threshold_bits"], f"links.{name}.ecn_threshold_bits")
        for field, item in base["rf"].items():
            _number(item, f"links.{name}.rf.{field}")
        normalized[name] = base
    return normalized


def _normalize_orbit(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_orbit = _require_mapping(raw["orbit"], "orbit")
    _validate_known_keys(
        raw_orbit,
        _config._ORBIT_FIELDS | _ORBIT_PAPER_FIELDS,
        "orbit",
    )
    orbit_overrides: dict[str, Any] = {}
    if "overrides" in raw_orbit:
        orbit_overrides = _require_mapping(raw_orbit["overrides"], "orbit.overrides")
        _validate_known_keys(
            orbit_overrides, _ORBIT_OVERRIDE_FIELDS, "orbit.overrides"
        )

    top_overrides: dict[str, Any] = {}
    if "overrides" in raw:
        top_overrides = _require_mapping(raw["overrides"], "overrides")
        _validate_known_keys(
            top_overrides,
            _ORBIT_OVERRIDE_FIELDS | {"orbit"},
            "overrides",
        )
        if "orbit" in top_overrides:
            nested = _require_mapping(top_overrides["orbit"], "overrides.orbit")
            _validate_known_keys(
                nested,
                _ORBIT_OVERRIDE_FIELDS,
                "overrides.orbit",
            )

    topology_candidates: list[tuple[str, Any]] = []

    def add_topology(path: str, value: Any) -> None:
        if value is not None:
            topology_candidates.append((path, value))

    add_topology(
        "orbit.topology_mode",
        raw_orbit.get("topology_mode"),
    )
    add_topology(
        "orbit.overrides.topology_mode",
        orbit_overrides.get("topology_mode"),
    )
    add_topology(
        "orbit.overrides.ephemeris_topology_mode",
        orbit_overrides.get("ephemeris_topology_mode"),
    )
    add_topology("overrides.topology_mode", top_overrides.get("topology_mode"))
    add_topology(
        "overrides.ephemeris_topology_mode",
        top_overrides.get("ephemeris_topology_mode"),
    )
    top_orbit_override = top_overrides.get("orbit")
    if isinstance(top_orbit_override, Mapping):
        add_topology(
            "overrides.orbit.topology_mode",
            top_orbit_override.get("topology_mode"),
        )
        add_topology(
            "overrides.orbit.ephemeris_topology_mode",
            top_orbit_override.get("ephemeris_topology_mode"),
        )

    if not topology_candidates:
        raise ValueError(
            "orbit 必须显式提供 topology_mode='orbital_grid' (或 overrides 中显式)"
        )
    for path, value in topology_candidates:
        if value != "orbital_grid":
            raise ValueError(
                f"{path} 必须为 'orbital_grid'，实际为 {value!r}"
            )

    def resolve_orbit_field(field: str) -> Any:
        candidates: list[tuple[str, Any]] = []
        if field in raw_orbit:
            candidates.append((f"orbit.{field}", raw_orbit[field]))
        if field in orbit_overrides:
            candidates.append((f"orbit.overrides.{field}", orbit_overrides[field]))
        if field in top_overrides:
            candidates.append((f"overrides.{field}", top_overrides[field]))
        if isinstance(top_orbit_override, Mapping) and field in top_orbit_override:
            candidates.append((f"overrides.orbit.{field}", top_orbit_override[field]))
        if not candidates:
            return _MISSING
        first = candidates[0][1]
        for path, value in candidates[1:]:
            if isinstance(first, bool) or isinstance(value, bool):
                same = type(first) is type(value) and first == value
            else:
                same = first == value
            if not same:
                raise ValueError(
                    f"{field} 在多个位置显式提供且取值冲突: "
                    f"{candidates[0][0]}={first!r}, {path}={value!r}"
                )
        return first

    clearance = resolve_orbit_field("min_isl_clearance_km")
    elevation = resolve_orbit_field("min_elevation_deg")
    missing_orbit = [
        field for field, value in (
            ("min_isl_clearance_km", clearance),
            ("min_elevation_deg", elevation),
        ) if value is _MISSING
    ]
    if missing_orbit:
        raise ValueError(
            "orbit 必须显式提供字段 (missing orbit fields): "
            + ", ".join(missing_orbit)
        )

    clearance_value = _number(clearance, "orbit.min_isl_clearance_km")
    if clearance_value < 100.0:
        raise ValueError(
            "orbit.min_isl_clearance_km 必须 >= 100.0，"
            f"实际为 {clearance!r}"
        )
    elevation_value = _number(elevation, "orbit.min_elevation_deg")
    if elevation_value < 20.0:
        raise ValueError(
            "orbit.min_elevation_deg 必须 >= 20.0，"
            f"实际为 {elevation!r}"
        )
    if elevation_value > 90.0:
        raise ValueError(
            "orbit.min_elevation_deg 必须 <= 90.0，"
            f"实际为 {elevation!r}"
        )

    base = _strip_forbidden(copy.deepcopy(_config._DEFAULTS["orbit"]))
    for key, item in raw_orbit.items():
        if key in _ORBIT_PAPER_FIELDS or key in (
            "min_isl_clearance_km",
            "min_elevation_deg",
        ):
            continue
        base[key] = copy.deepcopy(item)
    base["min_isl_clearance_km"] = clearance_value
    base["min_elevation_deg"] = elevation_value
    base["topology_mode"] = "orbital_grid"

    # Preserve real native field checks for the orbit block.
    for field in (
        "satellites",
        "planes",
        "altitude_km",
        "inclination_deg",
        "epoch_s",
        "polar_lat_threshold_deg",
        "max_isl_intra_km",
        "max_isl_inter_km",
        "isl_pat_acquisition_s",
    ):
        _number(base[field], f"orbit.{field}")
    for field in ("satellites", "planes"):
        _integer(base[field], f"orbit.{field}")
        if base[field] < 1:
            raise ValueError(f"orbit.{field} 必须 >= 1")
    for field in base:
        if field in ("topology_mode", "walker", "topology_kind"):
            continue
        if isinstance(base[field], bool):
            _boolean(base[field], f"orbit.{field}")
    if base["walker"] not in ("delta", "star"):
        raise ValueError(f"orbit.walker 非法: {base['walker']!r}")
    if base["topology_kind"] not in ("grid_4isl", "brick_3isl"):
        raise ValueError(f"orbit.topology_kind 非法: {base['topology_kind']!r}")
    return base


_MISSING = object()


def _normalize_access(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_access = _require_mapping(raw["access"], "access")
    _validate_known_keys(raw_access, _config._ACCESS_FIELDS, "access")
    missing = [
        field for field in _REQUIRED_ACCESS_FIELDS if field not in raw_access
    ]
    if missing:
        raise ValueError(
            "access 必须显式提供字段 (missing access fields): " + ", ".join(missing)
        )
    if raw_access["flow_ingress_mode"] != "flow_sticky_geometry":
        raise ValueError(
            "access.flow_ingress_mode 必须为 'flow_sticky_geometry'，"
            f"实际为 {raw_access['flow_ingress_mode']!r}"
        )
    beams = _integer(raw_access["max_ingress_beams"], "access.max_ingress_beams")
    if beams < 1 or beams > 16:
        raise ValueError(
            "access.max_ingress_beams 必须在 [1, 16] 内，"
            f"实际为 {raw_access['max_ingress_beams']!r}"
        )
    if "shared_gateway" in raw_access:
        gateway = _require_mapping(
            raw_access["shared_gateway"], "access.shared_gateway"
        )
        _validate_known_keys(
            gateway, _config._SHARED_GATEWAY_FIELDS, "access.shared_gateway"
        )

    merged = _strip_forbidden(copy.deepcopy(_config._DEFAULTS["access"]))
    for key, item in raw_access.items():
        merged[key] = copy.deepcopy(item)
    for field in (
        "hysteresis_deg",
        "min_dwell_s",
        "handover_blackout_s",
        "sync_handover_interval_s",
    ):
        _number(merged[field], f"access.{field}")
    merged["flow_ingress_mode"] = "flow_sticky_geometry"
    merged["max_ingress_beams"] = beams
    return merged


def _normalize_control(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_control = _require_mapping(raw["control"], "control")
    _validate_known_keys(raw_control, _config._CONTROL_FIELDS, "control")
    missing = [
        field for field in _REQUIRED_CONTROL_FIELDS if field not in raw_control
    ]
    if missing:
        raise ValueError(
            "control 必须显式提供字段 (missing control fields): "
            + ", ".join(missing)
        )

    if raw_control["enabled"] is not True:
        raise ValueError(
            "control.enabled 必须显式为 true，"
            f"实际为 {raw_control['enabled']!r}"
        )
    if raw_control["local_telemetry_mode"] != "snapshot":
        raise ValueError(
            "control.local_telemetry_mode 必须为 'snapshot'，"
            f"实际为 {raw_control['local_telemetry_mode']!r}"
        )
    interval = _number(raw_control["interval_s"], "control.interval_s")
    allowed_intervals = (0.01, 0.02, 0.05)
    matched_interval = next(
        (v for v in allowed_intervals if math.isclose(interval, v, rel_tol=0.0, abs_tol=1e-12)),
        None,
    )
    if matched_interval is None:
        raise ValueError(
            "control.interval_s 必须属于 (0.01, 0.02, 0.05)，"
            f"实际为 {raw_control['interval_s']!r}"
        )
    if raw_control["trigger"] != "periodic":
        raise ValueError(
            "control.trigger 必须为 'periodic'，"
            f"实际为 {raw_control['trigger']!r}"
        )
    if raw_control["advertise_visible_egress"] is not True:
        raise ValueError(
            "control.advertise_visible_egress 必须显式为 true，"
            f"实际为 {raw_control['advertise_visible_egress']!r}"
        )
    if raw_control["extra_aoi_lag_per_hop"] is not False:
        raise ValueError(
            "control.extra_aoi_lag_per_hop 必须显式为 false，"
            f"实际为 {raw_control['extra_aoi_lag_per_hop']!r}"
        )

    merged = _strip_forbidden(copy.deepcopy(_config._DEFAULTS["control"]))
    for key, default in _CONTROL_OPTIONAL_DEFAULTS.items():
        merged.setdefault(key, copy.deepcopy(default))
    for key, item in raw_control.items():
        merged[key] = copy.deepcopy(item)
    # Keep strict paper values in the canonical output.
    merged["enabled"] = True
    merged["local_telemetry_mode"] = "snapshot"
    merged["interval_s"] = matched_interval
    merged["trigger"] = "periodic"
    merged["advertise_visible_egress"] = True
    merged["extra_aoi_lag_per_hop"] = False
    return merged


def _normalize_routing_params(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_params = _require_mapping(raw["routing_params"], "routing_params")
    _validate_known_keys(
        raw_params, _config._ROUTING_PARAMS_FIELDS, "routing_params"
    )
    missing = [
        field
        for field in _REQUIRED_ROUTING_PARAMS_FIELDS
        if field not in raw_params
    ]
    if missing:
        raise ValueError(
            "routing_params 必须显式提供字段 (missing routing_params fields): "
            + ", ".join(missing)
        )
    for field in _REQUIRED_ROUTING_PARAMS_FIELDS:
        if raw_params[field] is not True:
            raise ValueError(
                f"routing_params.{field} 必须显式为 true，"
                f"实际为 {raw_params[field]!r}"
            )
    merged = _strip_forbidden(
        copy.deepcopy(_config._DEFAULTS["routing_params"])
    )
    for key, item in raw_params.items():
        merged[key] = copy.deepcopy(item)
    for field in _REQUIRED_ROUTING_PARAMS_FIELDS:
        merged[field] = True
    return merged


def _normalize_learning(raw_learning: Any) -> dict[str, Any]:
    merged = _strip_forbidden(copy.deepcopy(_config._DEFAULTS["learning"]))
    # Include the full opt-in default surface rather than omitting defaults.
    for key, default in _config.LEARNING_OPT_IN_DEFAULTS.items():
        merged.setdefault(key, copy.deepcopy(default))
    for key, default in _config.SDSRL_LEARNING_DEFAULTS.items():
        merged.setdefault(key, copy.deepcopy(default))
    for key, default in _config._EDGE_LEARNING_DEFAULTS.items():
        if key in FORBIDDEN_LEGACY_KEYS:
            continue
        merged.setdefault(key, copy.deepcopy(default))
    for key, default in _config.EDGE_MODEL_OPT_IN_DEFAULTS.items():
        merged["model"].setdefault(key, copy.deepcopy(default))
    for key, default in _config._EDGE_MODEL_DEFAULTS.items():
        if key in FORBIDDEN_LEGACY_KEYS:
            continue
        merged["model"].setdefault(key, copy.deepcopy(default))

    if raw_learning is None:
        return merged
    raw_map = _require_mapping(raw_learning, "learning")
    _validate_known_keys(raw_map, _config._LEARNING_FIELDS, "learning")
    for section, allowed in (
        ("model", _config._MODEL_FIELDS),
        ("reward", _config._REWARD_FIELDS),
        ("primal", _config._PRIMAL_FIELDS),
    ):
        if section not in raw_map:
            continue
        section_map = _require_mapping(raw_map[section], f"learning.{section}")
        _validate_known_keys(section_map, allowed, f"learning.{section}")
        merged[section].update(copy.deepcopy(section_map))
    for key, item in raw_map.items():
        if key in ("model", "reward", "primal"):
            continue
        merged[key] = copy.deepcopy(item)
    # Enforce strict paper learning invariants matching C++ strict_paper_mode.
    if merged["reward"].get("kind") == "excess_delay" or merged.get("reward_mode") == "excess_delay":
        raise ValueError(
            "strict paper contract forbids learning.reward.kind='excess_delay'"
        )
    if merged.get("edge_outage_aware_reward") is True:
        raise ValueError(
            "strict paper contract forbids learning.edge_outage_aware_reward=true"
        )
    if merged.get("edge_aux_weight", 0.0) != 0.0:
        raise ValueError(
            "strict paper contract requires learning.edge_aux_weight=0.0"
        )
    # Re-add any defaults that raw explicitly removed/does not contain.
    for key, default in _config.LEARNING_OPT_IN_DEFAULTS.items():
        merged.setdefault(key, copy.deepcopy(default))
    for key, default in _config.SDSRL_LEARNING_DEFAULTS.items():
        merged.setdefault(key, copy.deepcopy(default))
    return merged


def _validate_top_level_scalars(raw: Mapping[str, Any]) -> None:
    routing = raw["routing"]
    if not isinstance(routing, str) or routing not in PAPER_ALLOWED_POLICIES:
        raise ValueError(
            "routing 必须属于 PAPER_ALLOWED_POLICIES，"
            f"实际为 {routing!r}"
        )
    granularity = raw["granularity"]
    if granularity not in ("packet", "flowlet"):
        raise ValueError(
            f"granularity 必须为 'packet' 或 'flowlet'，实际为 {granularity!r}"
        )
    max_hops = _integer(raw["max_hops"], "max_hops")
    if not 1 <= max_hops <= 1_000_000:
        raise ValueError(f"max_hops 必须 >= 1，实际为 {raw['max_hops']!r}")
    duration_s = _number(raw["duration_s"], "duration_s")
    if duration_s <= 0.0:
        raise ValueError(f"duration_s 必须 > 0，实际为 {raw['duration_s']!r}")
    warmup_s = _number(raw["warmup_s"], "warmup_s")
    if warmup_s < 0.0:
        raise ValueError(f"warmup_s 必须 >= 0，实际为 {raw['warmup_s']!r}")
    if warmup_s >= duration_s:
        raise ValueError(
            "warmup_s 必须 < duration_s，"
            f"实际 warmup_s={raw['warmup_s']!r}, duration_s={raw['duration_s']!r}"
        )
    if "cooldown_s" in raw:
        cooldown_s = _number(raw["cooldown_s"], "cooldown_s")
        if cooldown_s < 0.0:
            raise ValueError(f"cooldown_s 必须 >= 0，实际为 {raw['cooldown_s']!r}")
        if warmup_s + cooldown_s >= duration_s:
            raise ValueError(
                "warmup_s + cooldown_s 必须 < duration_s，"
                f"实际 warmup_s={raw['warmup_s']!r}, cooldown_s={raw['cooldown_s']!r}, "
                f"duration_s={raw['duration_s']!r}"
            )
    seed = _integer(raw["seed"], "seed")
    if seed < 0:
        raise ValueError(f"seed 必须 >= 0，实际为 {raw['seed']!r}")
    device = raw["device"]
    if device != "cpu":
        raise ValueError(f"device 必须为 'cpu'，实际为 {device!r}")
    if raw["diag_track_packet_revisit"] is not True:
        raise ValueError(
            "diag_track_packet_revisit 必须显式为 true，"
            f"实际为 {raw['diag_track_packet_revisit']!r}"
        )
    if "strict_paper_mode" in raw and raw["strict_paper_mode"] is not True:
        raise ValueError(
            "strict_paper_mode 在论文契约下必须为 true，"
            f"实际为 {raw['strict_paper_mode']!r}"
        )


def validate_strict_paper_config(raw: dict) -> dict:
    """Validate and normalize one strict paper configuration.

    Every paper-critical top-level key must be explicit; no hidden defaults are
    inserted at that level.  Missing required keys are all reported together.
    The returned mapping is a deep copy containing the complete canonical
    configuration, including every default field from ``leo_fast.config``.
    """

    raw_map = _require_mapping(raw, "config")

    forbidden = _find_forbidden(raw_map)
    if forbidden:
        raise ValueError(
            "禁止的 legacy 字段/值 (forbidden legacy): "
            + "; ".join(forbidden)
        )

    missing = [field for field in _REQUIRED_TOP_LEVEL if field not in raw_map]
    if missing:
        raise ValueError(
            "缺少必填顶层字段 (missing required top-level fields): "
            + ", ".join(missing)
        )
    _validate_known_keys(raw_map, _ALLOWED_TOP_LEVEL_FIELDS, "config")

    _validate_top_level_scalars(raw_map)

    # Validate / normalize all structured sections before assembling output.
    orbit = _normalize_orbit(raw_map)
    links = _normalize_links(raw_map["links"])
    access = _normalize_access(raw_map)
    control = _normalize_control(raw_map)
    routing_params = _normalize_routing_params(raw_map)
    learning = _normalize_learning(raw_map.get("learning"))
    corridor: dict[str, Any] | None = None
    if "corridor" in raw_map:
        corridor = _require_mapping(raw_map["corridor"], "corridor")
        _validate_known_keys(corridor, _CORRIDOR_FIELDS, "corridor")

    # Assemble a complete normalized deep copy from real config defaults.
    normalized = _strip_forbidden(copy.deepcopy(_config._DEFAULTS))
    for key, default in _TOP_LEVEL_OPTIONAL_DEFAULTS.items():
        normalized.setdefault(key, copy.deepcopy(default))
    normalized["device"] = "cpu"

    for key, item in raw_map.items():
        if key in (
            "orbit",
            "links",
            "access",
            "control",
            "routing_params",
            "learning",
            "corridor",
            "overrides",
            "device",
        ):
            continue
        normalized[key] = copy.deepcopy(item)

    normalized["orbit"] = orbit
    normalized["links"] = links
    normalized["access"] = access
    normalized["control"] = control
    normalized["routing_params"] = routing_params
    normalized["learning"] = learning
    if corridor is not None:
        normalized["corridor"] = copy.deepcopy(corridor)
    # Canonical paper scalar values.
    normalized["routing"] = raw_map["routing"]
    normalized["granularity"] = raw_map["granularity"]
    normalized["max_hops"] = raw_map["max_hops"]
    normalized["duration_s"] = float(raw_map["duration_s"])
    normalized["warmup_s"] = float(raw_map["warmup_s"])
    normalized["cooldown_s"] = float(raw_map.get("cooldown_s", 0.0))
    normalized["seed"] = raw_map["seed"]
    normalized["device"] = "cpu"
    normalized["diag_track_packet_revisit"] = True
    normalized["strict_paper_mode"] = True
    # Cross-validate the materialized simulation config against production
    # leo_fast.config.validate_config so paper configs cannot accept invalid
    # simulator combinations (e.g. routing='learned' with learning.mode='off').
    try:
        _config.validate_config(to_sim_config(normalized))
    except _config.ConfigError as exc:
        raise ValueError(f"生产配置校验失败 (production config invalid): {exc}") from exc
    return copy.deepcopy(normalized)


def to_sim_config(paper_config: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a strict paper config mapping into a production ``validate_config`` input.

    Strips paper-only metadata keys (``device``, ``orbit.topology_mode``) and
    omits default-valued edge-tree knobs when ``learning.model.observation`` is
    not ``'edge_tree'``, while keeping ``strict_paper_mode=True`` enabled.
    """

    sim = copy.deepcopy(dict(paper_config))
    sim.pop("device", None)
    sim.pop("overrides", None)
    orbit = sim.get("orbit")
    if isinstance(orbit, dict):
        orbit.pop("topology_mode", None)
        orbit.pop("overrides", None)
    learning = sim.get("learning")
    if isinstance(learning, dict):
        model = learning.get("model")
        if isinstance(model, dict) and model.get("observation") != "edge_tree":
            for key in (
                *_config._EDGE_LEARNING_DEFAULTS,
                *_config.LEARNING_OPT_IN_DEFAULTS,
                *_config.SDSRL_LEARNING_DEFAULTS,
            ):
                default = _config._EDGE_LEARNING_DEFAULTS.get(
                    key,
                    _config.LEARNING_OPT_IN_DEFAULTS.get(
                        key, _config.SDSRL_LEARNING_DEFAULTS.get(key)
                    ),
                )
                if (
                    key in learning
                    and type(learning[key]) is type(default)
                    and learning[key] == default
                ):
                    del learning[key]
            for key in (
                *_config._EDGE_MODEL_DEFAULTS,
                *_config.EDGE_MODEL_OPT_IN_DEFAULTS,
            ):
                default = _config._EDGE_MODEL_DEFAULTS.get(
                    key, _config.EDGE_MODEL_OPT_IN_DEFAULTS.get(key)
                )
                if (
                    key in model
                    and type(model[key]) is type(default)
                    and model[key] == default
                ):
                    del model[key]
    sim["strict_paper_mode"] = True
    return sim


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_of_normalized(normalized: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()


def compute_paper_contract_sha256(raw: Mapping[str, Any]) -> str:
    """Return the full SHA-256 of the complete normalized paper contract.

    The digest always covers every field, including all default values; nothing
    is omitted.  Passing either a raw paper config or an already normalized one
    yields the same canonical digest.
    """

    if not isinstance(raw, Mapping):
        raise ValueError(
            f"paper contract 必须是映射，实际为 {type(raw).__name__}"
        )
    normalized = validate_strict_paper_config(dict(raw))
    return _sha256_of_normalized(normalized)


def _flatten_effective(value: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        if not value:
            out[prefix] = {}
            return
        for key in sorted(value, key=str):
            child = f"{prefix}.{key}" if prefix else str(key)
            _flatten_effective(value[key], child, out)
        return
    out[prefix] = value


def _leaf_equal(left: Any, right: Any) -> bool:
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_leaf_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(_leaf_equal(left[k], right[k]) for k in left)
    return left == right


def _format_cell(value: Any) -> str:
    if value is _MISSING:
        return "（缺失）"
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = repr(value)
    return text.replace("|", "\\|").replace("\n", " ")


def render_effective_diff_card(
    effective_a: dict,
    effective_b: dict,
    *,
    label_a: str,
    label_b: str,
    allowed_diff_keys: set[str],
) -> tuple[bool, str]:
    """Compare two effective configs and render a Chinese Markdown diff card.

    Differences whose flattened key is in ``allowed_diff_keys`` are authorized.
    Any other difference is an unauthorized hidden change and yields a red
    FAIL card listing every difference.
    """

    flat_a: dict[str, Any] = {}
    flat_b: dict[str, Any] = {}
    _flatten_effective(effective_a, "", flat_a)
    _flatten_effective(effective_b, "", flat_b)

    diff_rows: list[tuple[str, Any, Any]] = []
    for key in sorted(set(flat_a) | set(flat_b)):
        left = flat_a.get(key, _MISSING)
        right = flat_b.get(key, _MISSING)
        if left is _MISSING or right is _MISSING or not _leaf_equal(left, right):
            diff_rows.append((key, left, right))

    authorized = [
        row for row in diff_rows if row[0] in allowed_diff_keys
    ]
    unauthorized = [
        row for row in diff_rows if row[0] not in allowed_diff_keys
    ]

    if unauthorized:
        lines = [
            "# FAIL ❌ 检测到未授权口径漂移",
            "",
            f"- 基准 A：`{label_a}`",
            f"- 对比 B：`{label_b}`",
            f"- 未授权暗改差异：**{len(unauthorized)}** 项（红牌）",
            f"- 已授权差异：{len(authorized)} 项",
            "",
            "## 未授权暗改差异明细",
            "",
            "| 字段 | A | B | 判定 |",
            "| --- | --- | --- | --- |",
        ]
        for key, left, right in unauthorized:
            lines.append(
                f"| `{key}` | {_format_cell(left)} | {_format_cell(right)} | "
                "❌ 未授权暗改 |"
            )
        if authorized:
            lines.extend(
                [
                    "",
                    "## 已授权差异",
                    "",
                    "| 字段 | A | B | 判定 |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for key, left, right in authorized:
                lines.append(
                    f"| `{key}` | {_format_cell(left)} | {_format_cell(right)} | "
                    "✅ 已授权差异 |"
                )
        return False, "\n".join(lines)

    if diff_rows:
        lines = [
            "# PASS ✅ 仅存在已授权差异（绿牌）",
            "",
            f"- 基准 A：`{label_a}`",
            f"- 对比 B：`{label_b}`",
            f"- 已授权差异：{len(authorized)} 项",
            "- 授权外差异：**0** 项",
            "",
            "| 字段 | A | B | 判定 |",
            "| --- | --- | --- | --- |",
        ]
        for key, left, right in authorized:
            lines.append(
                f"| `{key}` | {_format_cell(left)} | {_format_cell(right)} | "
                "✅ 已授权差异 |"
            )
        return True, "\n".join(lines)

    lines = [
        "# PASS ✅ 口径完全一致（绿牌）",
        "",
        f"- 基准 A：`{label_a}`",
        f"- 对比 B：`{label_b}`",
        "- 差异项：0",
        "- 授权外差异：**0** 项",
    ]
    return True, "\n".join(lines)


def _enum_name(value: Any) -> str:
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    text = str(value)
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.strip("<> :")


def _native_equal(python_value: Any, native_value: Any) -> bool:
    if type(python_value) is bool or type(native_value) is bool:
        return (
            type(python_value) is type(native_value)
            and bool(python_value) == bool(native_value)
        )
    if isinstance(python_value, str):
        return python_value == _enum_name(native_value) or python_value == str(native_value)
    if isinstance(python_value, (int, float)) and isinstance(native_value, (int, float)):
        if isinstance(python_value, bool) or isinstance(native_value, bool):
            return False
        return float(python_value) == float(native_value)
    return python_value == native_value


def _compare_native_fields(
    python_mapping: Mapping[str, Any],
    native_object: Any,
    prefix: str,
    mismatches: list[str],
) -> None:
    for key, python_value in python_mapping.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(python_value, Mapping):
            if not hasattr(native_object, key):
                mismatches.append(
                    f"{path}: native 缺少字段 (python={python_value!r})"
                )
                continue
            _compare_native_fields(
                python_value, getattr(native_object, key), path, mismatches
            )
            continue
        if not hasattr(native_object, key):
            mismatches.append(
                f"{path}: native 缺少字段 (python={python_value!r})"
            )
            continue
        native_value = getattr(native_object, key)
        if not _native_equal(python_value, native_value):
            mismatches.append(
                f"{path}: python={python_value!r}, native={native_value!r}"
            )


def check_python_native_defaults_parity() -> list[str]:
    """Compare Python ``config._DEFAULTS`` with native ``SimConfig()`` defaults.

    Raises ``RuntimeError`` if the native ``_leo_core`` extension cannot be
    imported so missing native binaries never masquerade as a passing parity
    check.
    """

    try:
        native = importlib.import_module("_leo_core")
    except Exception as exc:
        raise RuntimeError(
            "native _leo_core extension is unavailable; cannot verify Python/C++ defaults parity"
        ) from exc
    sim_config_factory = getattr(native, "SimConfig", None)
    if sim_config_factory is None:
        raise RuntimeError("native _leo_core is missing SimConfig")
    try:
        sim_config = sim_config_factory()
    except Exception as exc:
        return [f"native SimConfig() construction failed: {exc!r}"]

    mismatches: list[str] = []
    defaults = _config._DEFAULTS

    # Top-level scalar fields shared by SimConfig and Python defaults.
    for key, python_value in defaults.items():
        if key in (
            "routing",
            "orbit",
            "links",
            "access",
            "control",
            "routing_params",
            "learning",
        ):
            continue
        if isinstance(python_value, Mapping):
            continue
        if not hasattr(sim_config, key):
            mismatches.append(
                f"{key}: native 缺少字段 (python={python_value!r})"
            )
            continue
        native_value = getattr(sim_config, key)
        if not _native_equal(python_value, native_value):
            mismatches.append(
                f"{key}: python={python_value!r}, native={native_value!r}"
            )

    for section in ("orbit", "access", "control", "routing_params"):
        if not hasattr(sim_config, section):
            mismatches.append(f"{section}: native 缺少字段")
            continue
        _compare_native_fields(
            defaults[section],
            getattr(sim_config, section),
            section,
            mismatches,
        )

    # Links are represented natively as an ordered array (isl, uplink, downlink).
    if not hasattr(sim_config, "links"):
        mismatches.append("links: native 缺少字段")
    else:
        native_links = getattr(sim_config, "links")
        for index, name in enumerate(_config._LINK_NAMES):
            try:
                native_link = native_links[index]
            except (IndexError, KeyError, TypeError):
                mismatches.append(f"links.{name}: native 缺少链路")
                continue
            _compare_native_fields(
                defaults["links"][name],
                native_link,
                f"links.{name}",
                mismatches,
            )
    return mismatches


__all__ = [
    "FORBIDDEN_LEGACY_KEYS",
    "PAPER_ALLOWED_POLICIES",
    "check_python_native_defaults_parity",
    "compute_paper_contract_sha256",
    "render_effective_diff_card",
    "to_sim_config",
    "validate_strict_paper_config",
]
