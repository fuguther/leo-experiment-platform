"""Strict external configuration boundary for the C++/PyTorch platform.

YAML and Python mappings are normalized once here.  Unknown fields, duplicate
keys, invalid scalar types, non-finite values, and invalid cross-field
combinations fail before a native ``SimConfig`` is constructed.  The native
module is imported lazily so the rest of the Python package can be tested
without the extension being installed.
"""
from __future__ import annotations

import copy
import importlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for every rejected configuration or input value."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader with duplicate-key rejection and strict booleans."""


# PyYAML implements YAML 1.1 booleans, which would parse the valid native enum
# spelling ``off`` as ``False``.  Keep only explicit true/false literals.
_UniqueKeyLoader.yaml_implicit_resolvers = {
    key: list(value)
    for key, value in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
for _first, _resolvers in _UniqueKeyLoader.yaml_implicit_resolvers.items():
    _UniqueKeyLoader.yaml_implicit_resolvers[_first] = [
        item for item in _resolvers if item[0] != "tag:yaml.org,2002:bool"
    ]
_UniqueKeyLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)
_UniqueKeyLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"^[-+]?(?:[0-9][0-9_]*|\.[0-9_]+|[0-9][0-9_]*\.[0-9_]*)"
        r"[eE][-+]?[0-9]+$"
    ),
    list("-+0123456789."),
)


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable mapping key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)

_LINK_NAMES = ("isl", "uplink", "downlink")
_ROOT_FIELDS = frozenset(
    {
        "orbit",
        "links",
        "access",
        "control",
        "duration_s",
        "seed",
        "max_hops",
        "max_pending_events",
        "max_processed_events",
        "packet_pool_capacity",
        "routing",
        "learning",
    }
)
_ORBIT_FIELDS = frozenset(
    {
        "satellites",
        "planes",
        "altitude_km",
        "inclination_deg",
        "epoch_s",
        "min_elevation_deg",
        "polar_lat_threshold_deg",
        "max_isl_intra_km",
        "max_isl_inter_km",
        "walker",
        "geometry_loss",
        "cross_seam_isl",
    }
)
_LINK_FIELDS = frozenset({"buffer_bits", "constant_bps", "rate_model", "rf"})
_RF_FIELDS = frozenset(
    {
        "frequency_hz",
        "bandwidth_hz",
        "max_ptx_w",
        "antenna_diameter_tx_m",
        "antenna_diameter_rx_m",
        "pointing_loss_db",
        "noise_figure_db",
        "noise_temperature_k",
        "min_rate_bps",
    }
)
_ACCESS_FIELDS = frozenset(
    {
        "hysteresis_deg",
        "min_dwell_s",
        "handover_blackout_s",
        "sync_handover_interval_s",
    }
)
_CONTROL_FIELDS = frozenset({"interval_s", "ttl_s", "packet_bits", "vis_k", "enabled"})
_LEARNING_FIELDS = frozenset(
    {
        "model",
        "reward",
        "mode",
        "replay_capacity_per_agent",
        "batch_size",
        "train_every",
        "epsilon_start",
        "epsilon_end",
        "epsilon_decay_s",
        "unbounded_queue_norm_bits",
    }
)
_MODEL_FIELDS = frozenset(
    {"observation", "scope", "hidden1", "hidden2", "gat_hidden", "gat_heads"}
)
_REWARD_FIELDS = frozenset(
    {
        "kind",
        "queue_weight",
        "queue_beta_per_s",
        "forward_penalty",
        "delivery_reward",
        "drop_reward",
        "progress_per_km",
    }
)

_DEFAULT_LINK = {
    "buffer_bits": 120000,
    "constant_bps": 1e6,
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
}
_DEFAULTS = {
    "orbit": {
        "satellites": 66,
        "planes": 6,
        "altitude_km": 550.0,
        "inclination_deg": 53.0,
        "epoch_s": 0.0,
        "min_elevation_deg": 10.0,
        "polar_lat_threshold_deg": 90.0,
        "max_isl_intra_km": 6000.0,
        "max_isl_inter_km": 6000.0,
        "walker": "delta",
        "geometry_loss": True,
        "cross_seam_isl": True,
    },
    "links": {name: copy.deepcopy(_DEFAULT_LINK) for name in _LINK_NAMES},
    "access": {
        "hysteresis_deg": 0.0,
        "min_dwell_s": 0.0,
        "handover_blackout_s": 0.0,
        "sync_handover_interval_s": 0.0,
    },
    "control": {
        "interval_s": 0.05,
        "ttl_s": 10.0,
        "packet_bits": 800,
        "vis_k": 2,
        "enabled": True,
    },
    "duration_s": 60.0,
    "seed": 7,
    "max_hops": 32,
    "max_pending_events": 1_000_000,
    "max_processed_events": 50_000_000,
    "packet_pool_capacity": 250_000,
    "routing": "shortest_hop",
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
    },
}


@dataclass(frozen=True, slots=True)
class BoundConfig:
    """Validated native configuration objects plus the two constructor variants."""

    sim_config: Any
    routing_kind: Any
    learning_config: Any
    normalized: dict[str, Any]


def _mapping(value: Any, path: str, allowed: frozenset[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path} must be a mapping, got {type(value).__name__}")
    result = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ConfigError(f"{path} keys must be strings, got {key!r}")
        result[key] = item
    if allowed is not None:
        unknown = sorted(set(result) - allowed)
        if unknown:
            raise ConfigError(f"{path} has unknown fields: {', '.join(unknown)}")
    return result


def _number(
    value: Any,
    path: str,
    *,
    integer: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> int | float:
    if integer:
        if type(value) is not int:
            raise ConfigError(f"{path} must be an integer, got {type(value).__name__}")
        result: int | float = value
    else:
        if type(value) not in (int, float):
            raise ConfigError(f"{path} must be a finite number, got {type(value).__name__}")
        result = float(value)
        if not math.isfinite(result):
            raise ConfigError(f"{path} must be finite")
    if minimum is not None and result < minimum:
        raise ConfigError(f"{path} must be >= {minimum:g}, got {result!r}")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{path} must be <= {maximum:g}, got {result!r}")
    return result


def _boolean(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise ConfigError(f"{path} must be a boolean, got {type(value).__name__}")
    return value


def _choice(value: Any, path: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{path} must be one of {choices}, got {type(value).__name__}")
    if value not in choices:
        raise ConfigError(f"{path} must be one of {choices}, got {value!r}")
    return value


def parse_yaml_text(text: str, *, source: str = "<yaml>") -> dict[str, Any]:
    """Parse one YAML document while rejecting duplicate mapping keys."""

    try:
        documents = list(yaml.load_all(text, Loader=_UniqueKeyLoader))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{source}: invalid YAML: {exc}") from exc
    if len(documents) != 1:
        raise ConfigError(f"{source}: exactly one YAML document is required")
    if documents[0] is None:
        raise ConfigError(f"{source}: top level must be a non-empty mapping")
    return _mapping(documents[0], f"{source}: top level")


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{config_path}: cannot read YAML: {exc}") from exc
    return parse_yaml_text(text, source=str(config_path))


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a complete validated mapping without importing ``_leo_core``."""

    root = _mapping(value, "config", _ROOT_FIELDS)
    merged = copy.deepcopy(_DEFAULTS)
    if "orbit" in root:
        merged["orbit"].update(_mapping(root["orbit"], "orbit", _ORBIT_FIELDS))
    if "links" in root:
        raw_links = root["links"]
        if isinstance(raw_links, Mapping):
            merged["links"].update(_mapping(raw_links, "links", frozenset(_LINK_NAMES)))
        elif isinstance(raw_links, Sequence) and not isinstance(raw_links, (str, bytes)):
            if len(raw_links) != 3:
                raise ConfigError("links must contain exactly isl, uplink, downlink")
            merged["links"] = dict(zip(_LINK_NAMES, raw_links, strict=True))
        else:
            raise ConfigError("links must be a mapping or a three-item sequence")
    for field in ("access", "control", "learning"):
        if field in root:
            if field == "learning":
                supplied = _mapping(root[field], "learning", _LEARNING_FIELDS)
                if "model" in supplied:
                    merged[field]["model"].update(
                        _mapping(supplied["model"], "learning.model", _MODEL_FIELDS)
                    )
                if "reward" in supplied:
                    merged[field]["reward"].update(
                        _mapping(supplied["reward"], "learning.reward", _REWARD_FIELDS)
                    )
                for key, item in supplied.items():
                    if key not in ("model", "reward"):
                        merged[field][key] = item
            else:
                allowed = _ACCESS_FIELDS if field == "access" else _CONTROL_FIELDS
                merged[field].update(_mapping(root[field], field, allowed))
    for field in (
        "duration_s",
        "seed",
        "max_hops",
        "max_pending_events",
        "max_processed_events",
        "packet_pool_capacity",
        "routing",
    ):
        if field in root:
            merged[field] = root[field]

    orbit = merged["orbit"]
    orbit["satellites"] = _number(
        orbit["satellites"], "orbit.satellites", integer=True, minimum=1, maximum=1_000_000
    )
    orbit["planes"] = _number(
        orbit["planes"], "orbit.planes", integer=True, minimum=1, maximum=orbit["satellites"]
    )
    if orbit["satellites"] % orbit["planes"] != 0:
        raise ConfigError("orbit.satellites must be divisible by orbit.planes")
    orbit["altitude_km"] = _number(orbit["altitude_km"], "orbit.altitude_km", minimum=0.001)
    orbit["inclination_deg"] = _number(
        orbit["inclination_deg"], "orbit.inclination_deg", minimum=0.0, maximum=180.0
    )
    orbit["epoch_s"] = _number(orbit["epoch_s"], "orbit.epoch_s")
    orbit["min_elevation_deg"] = _number(
        orbit["min_elevation_deg"], "orbit.min_elevation_deg", minimum=-90.0, maximum=90.0
    )
    orbit["polar_lat_threshold_deg"] = _number(
        orbit["polar_lat_threshold_deg"],
        "orbit.polar_lat_threshold_deg",
        minimum=0.0,
        maximum=90.0,
    )
    orbit["max_isl_intra_km"] = _number(
        orbit["max_isl_intra_km"], "orbit.max_isl_intra_km", minimum=0.001
    )
    orbit["max_isl_inter_km"] = _number(
        orbit["max_isl_inter_km"], "orbit.max_isl_inter_km", minimum=0.001
    )
    orbit["walker"] = _choice(orbit["walker"], "orbit.walker", ("delta", "star"))
    orbit["geometry_loss"] = _boolean(orbit["geometry_loss"], "orbit.geometry_loss")
    orbit["cross_seam_isl"] = _boolean(orbit["cross_seam_isl"], "orbit.cross_seam_isl")

    normalized_links = {}
    for name in _LINK_NAMES:
        raw = _mapping(merged["links"][name], f"links.{name}", _LINK_FIELDS)
        rf = _mapping(
            {**_DEFAULT_LINK["rf"], **(_mapping(raw.get("rf", {}), f"links.{name}.rf", _RF_FIELDS))},
            f"links.{name}.rf",
            _RF_FIELDS,
        )
        link = {
            "buffer_bits": _number(
                raw.get("buffer_bits", _DEFAULT_LINK["buffer_bits"]),
                f"links.{name}.buffer_bits",
                integer=True,
                minimum=0,
                maximum=2**63 - 1,
            ),
            "constant_bps": _number(
                raw.get("constant_bps", _DEFAULT_LINK["constant_bps"]),
                f"links.{name}.constant_bps",
                minimum=0.0,
            ),
            "rate_model": _choice(
                raw.get("rate_model", _DEFAULT_LINK["rate_model"]),
                f"links.{name}.rate_model",
                ("constant", "dvbs2x"),
            ),
            "rf": {field: _number(rf[field], f"links.{name}.rf.{field}") for field in _RF_FIELDS},
        }
        if link["rate_model"] == "constant" and link["constant_bps"] <= 0:
            raise ConfigError(f"links.{name}.constant_bps must be > 0 for constant rate")
        if link["rate_model"] == "dvbs2x":
            for field in (
                "frequency_hz",
                "bandwidth_hz",
                "max_ptx_w",
                "antenna_diameter_tx_m",
                "antenna_diameter_rx_m",
                "noise_temperature_k",
                "min_rate_bps",
            ):
                if link["rf"][field] <= 0:
                    raise ConfigError(
                        f"links.{name}.rf.{field} must be > 0 for rate_model=dvbs2x"
                    )
        normalized_links[name] = link
    merged["links"] = normalized_links

    access = merged["access"]
    access["hysteresis_deg"] = _number(
        access["hysteresis_deg"], "access.hysteresis_deg", minimum=0.0, maximum=180.0
    )
    for field in ("min_dwell_s", "handover_blackout_s", "sync_handover_interval_s"):
        access[field] = _number(access[field], f"access.{field}", minimum=0.0)

    control = merged["control"]
    control["interval_s"] = _number(control["interval_s"], "control.interval_s", minimum=1e-9)
    control["ttl_s"] = _number(control["ttl_s"], "control.ttl_s", minimum=1e-9)
    control["packet_bits"] = _number(
        control["packet_bits"], "control.packet_bits", integer=True, minimum=1, maximum=2**63 - 1
    )
    control["vis_k"] = _number(
        control["vis_k"], "control.vis_k", integer=True, minimum=1, maximum=orbit["satellites"]
    )
    control["enabled"] = _boolean(control["enabled"], "control.enabled")

    merged["duration_s"] = _number(merged["duration_s"], "duration_s", minimum=1e-9)
    merged["seed"] = _number(
        merged["seed"], "seed", integer=True, minimum=0, maximum=2**64 - 1
    )
    merged["max_hops"] = _number(
        merged["max_hops"], "max_hops", integer=True, minimum=1, maximum=1_000_000
    )
    for field in (
        "max_pending_events",
        "max_processed_events",
        "packet_pool_capacity",
    ):
        merged[field] = _number(
            merged[field], field, integer=True, minimum=1, maximum=2**63 - 1
        )
    merged["routing"] = _choice(
        merged["routing"],
        "routing",
        ("shortest_hop", "shortest_delay", "backpressure", "oracle", "learned"),
    )

    learning = merged["learning"]
    model = learning["model"]
    model["observation"] = _choice(
        model["observation"],
        "learning.model.observation",
        ("neighbor_1hop", "flat_mean", "gat"),
    )
    model["scope"] = _choice(
        model["scope"], "learning.model.scope", ("shared", "per_satellite")
    )
    for field in ("hidden1", "hidden2", "gat_hidden", "gat_heads"):
        model[field] = _number(
            model[field], f"learning.model.{field}", integer=True, minimum=1, maximum=16384
        )
    if model["gat_hidden"] % model["gat_heads"] != 0:
        raise ConfigError("learning.model.gat_hidden must be divisible by gat_heads")

    reward = learning["reward"]
    reward["kind"] = _choice(
        reward["kind"], "learning.reward.kind", ("queue", "distance_progress")
    )
    for field in _REWARD_FIELDS - {"kind"}:
        reward[field] = _number(reward[field], f"learning.reward.{field}")
    if reward["queue_weight"] <= 0 or reward["queue_beta_per_s"] <= 0:
        raise ConfigError("learning.reward queue_weight and queue_beta_per_s must be > 0")

    learning["mode"] = _choice(learning["mode"], "learning.mode", ("off", "train", "frozen"))
    learning["replay_capacity_per_agent"] = _number(
        learning["replay_capacity_per_agent"],
        "learning.replay_capacity_per_agent",
        integer=True,
        minimum=1,
        maximum=2**63 - 1,
    )
    learning["batch_size"] = _number(
        learning["batch_size"], "learning.batch_size", integer=True, minimum=1
    )
    if learning["batch_size"] > learning["replay_capacity_per_agent"]:
        raise ConfigError(
            "learning.batch_size must not exceed learning.replay_capacity_per_agent"
        )
    learning["train_every"] = _number(
        learning["train_every"], "learning.train_every", integer=True, minimum=1
    )
    for field in ("epsilon_start", "epsilon_end"):
        learning[field] = _number(
            learning[field], f"learning.{field}", minimum=0.0, maximum=1.0
        )
    if learning["epsilon_start"] < learning["epsilon_end"]:
        raise ConfigError("learning.epsilon_start must be >= epsilon_end")
    learning["epsilon_decay_s"] = _number(
        learning["epsilon_decay_s"], "learning.epsilon_decay_s", minimum=1e-9
    )
    learning["unbounded_queue_norm_bits"] = _number(
        learning["unbounded_queue_norm_bits"],
        "learning.unbounded_queue_norm_bits",
        integer=True,
        minimum=1,
        maximum=2**63 - 1,
    )
    if learning["mode"] != "off" and merged["routing"] != "learned":
        raise ConfigError("non-off learning.mode requires routing=learned")
    return merged


parse_config = validate_config


def _binding_module():
    try:
        return importlib.import_module("_leo_core")
    except ImportError as exc:
        raise ConfigError(
            "the native _leo_core extension is required to construct bound configuration objects"
        ) from exc


def _enum(module: Any, enum_name: str, member: str) -> Any:
    enum_type = getattr(module, enum_name, None)
    if enum_type is None:
        raise ConfigError(f"_leo_core is missing required enum {enum_name}")
    try:
        return getattr(enum_type, member)
    except AttributeError as exc:
        raise ConfigError(f"_leo_core.{enum_name} is missing member {member!r}") from exc


def _new_bound(module: Any, class_name: str, values: Mapping[str, Any]) -> Any:
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ConfigError(f"_leo_core is missing required class {class_name}")
    try:
        instance = cls(**values)
    except (TypeError, ValueError):
        try:
            instance = cls()
            for key, value in values.items():
                setattr(instance, key, value)
        except (AttributeError, TypeError) as exc:
            raise ConfigError(f"cannot populate _leo_core.{class_name}: {exc}") from exc
    return instance


def bind_config(value: Mapping[str, Any] | BoundConfig) -> BoundConfig:
    """Validate a mapping and construct actual native configuration objects."""

    if isinstance(value, BoundConfig):
        return value
    normalized = validate_config(value)
    module = _binding_module()
    orbit = _new_bound(module, "OrbitConfig", {
        **normalized["orbit"],
        "walker": _enum(module, "Walker", normalized["orbit"]["walker"]),
    })
    links = []
    for name in _LINK_NAMES:
        link = normalized["links"][name]
        rf = _new_bound(module, "RfParams", link["rf"])
        links.append(
            _new_bound(
                module,
                "LinkConfig",
                {
                    "buffer_bits": link["buffer_bits"],
                    "constant_bps": link["constant_bps"],
                    "rate_model": _enum(module, "RateModel", link["rate_model"]),
                    "rf": rf,
                },
            )
        )
    sim_config = _new_bound(
        module,
        "SimConfig",
        {
            "orbit": orbit,
            "links": links,
            "access": _new_bound(module, "AccessConfig", normalized["access"]),
            "control": _new_bound(module, "ControlConfig", normalized["control"]),
            "duration_s": normalized["duration_s"],
            "seed": normalized["seed"],
            "max_hops": normalized["max_hops"],
            "max_pending_events": normalized["max_pending_events"],
            "max_processed_events": normalized["max_processed_events"],
            "packet_pool_capacity": normalized["packet_pool_capacity"],
        },
    )
    model_data = normalized["learning"]["model"]
    model = _new_bound(
        module,
        "ModelConfig",
        {
            **model_data,
            "observation": _enum(module, "ObservationKind", model_data["observation"]),
            "scope": _enum(module, "AgentScope", model_data["scope"]),
        },
    )
    reward_data = normalized["learning"]["reward"]
    reward = _new_bound(
        module,
        "RewardConfig",
        {
            **reward_data,
            "kind": _enum(module, "RewardKind", reward_data["kind"]),
        },
    )
    learning_data = {
        key: item
        for key, item in normalized["learning"].items()
        if key not in ("model", "reward")
    }
    learning_config = _new_bound(
        module,
        "LearningConfig",
        {
            **learning_data,
            "model": model,
            "reward": reward,
            "mode": _enum(module, "LearningMode", learning_data["mode"]),
        },
    )
    routing_kind = _enum(module, "RoutingKind", normalized["routing"])
    return BoundConfig(sim_config, routing_kind, learning_config, normalized)


def load_config(
    source: str | Path | Mapping[str, Any], *, bind: bool = True
) -> BoundConfig | dict[str, Any]:
    """Load YAML/path/mapping, validate it, and optionally bind native objects."""

    if isinstance(source, Mapping):
        raw = source
    elif isinstance(source, Path):
        raw = load_yaml_file(source)
    elif isinstance(source, str):
        path = Path(source)
        if path.is_file():
            raw = load_yaml_file(path)
        else:
            raw = parse_yaml_text(source, source="<string>")
    else:
        raise ConfigError(f"configuration source must be a path, YAML text, or mapping")
    normalized = validate_config(raw)
    return bind_config(normalized) if bind else normalized


def _input_sequence(value: Any, path: str) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        try:
            return list(value)
        except TypeError as exc:
            raise ConfigError(f"{path} must be a sequence") from exc
    return list(value)


def _input_uint(value: Any, path: str, *, maximum: int = 2**32 - 1) -> int:
    if type(value) is not int:
        raise ConfigError(f"{path} must be an unsigned integer")
    if value < 0 or value > maximum:
        raise ConfigError(f"{path} must be in [0,{maximum}]")
    return value


def _input_finite(value: Any, path: str, *, minimum: float | None = None) -> float:
    if type(value) not in (int, float):
        raise ConfigError(f"{path} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{path} must be finite")
    if minimum is not None and result < minimum:
        raise ConfigError(f"{path} must be >= {minimum:g}")
    return result


def _construct_input(cls: Any, values: Mapping[str, Any], path: str) -> Any:
    try:
        instance = cls()
        for key, value in values.items():
            setattr(instance, key, value)
        return instance
    except (AttributeError, TypeError) as exc:
        raise ConfigError(f"cannot populate native {path}: {exc}") from exc


def convert_cells(cells: Any, core: Any | None = None) -> list[Any]:
    """Validate Python cell input and construct native GroundPoint rows."""

    module = _binding_module() if core is None else core
    ground_point = getattr(module, "GroundPoint", None)
    if ground_point is None:
        raise ConfigError("_leo_core is missing required class GroundPoint")
    converted = []
    for index, row in enumerate(_input_sequence(cells, "cells")):
        if isinstance(row, Mapping):
            fields = {"lat_deg", "lon_deg"}
            values = _mapping(row, f"cells[{index}]", frozenset(fields))
            missing = sorted(fields - set(values))
            if missing:
                raise ConfigError(
                    f"cells[{index}] is missing fields: {', '.join(missing)}"
                )
        else:
            values = _input_sequence(row, f"cells[{index}]")
            if len(values) != 2:
                raise ConfigError(f"cells[{index}] must be (lat_deg, lon_deg)")
            values = {"lat_deg": values[0], "lon_deg": values[1]}
        lat = _input_finite(values["lat_deg"], f"cells[{index}].lat_deg", minimum=-90.0)
        lon = _input_finite(values["lon_deg"], f"cells[{index}].lon_deg", minimum=-180.0)
        if lat > 90.0 or lon > 180.0:
            raise ConfigError(f"cells[{index}] latitude/longitude is out of range")
        converted.append(
            _construct_input(
                ground_point,
                {"lat_deg": lat, "lon_deg": lon},
                "GroundPoint",
            )
        )
    if not converted:
        raise ConfigError("cells must contain at least one ground point")
    return converted


def _packet_identifiers(
    src: Any,
    dst: Any,
    bits: Any,
    flow_id: Any,
    path: str,
    cell_count: int,
) -> tuple[int, int, int, int]:
    source = _input_uint(src, f"{path}.src_cell")
    destination = _input_uint(dst, f"{path}.dst_cell")
    if source >= cell_count or destination >= cell_count:
        raise ConfigError(f"{path} cell id is outside the configured cells")
    packet_bits = _input_uint(bits, f"{path}.bits", maximum=2**63 - 1)
    if packet_bits <= 0:
        raise ConfigError(f"{path}.bits must be > 0")
    flow = _input_uint(flow_id, f"{path}.flow_id")
    return source, destination, packet_bits, flow


def convert_arrivals(
    arrivals: Any,
    *,
    cell_count: int,
    core: Any | None = None,
) -> list[Any]:
    """Validate Python arrival rows and construct native PacketArrival rows."""

    module = _binding_module() if core is None else core
    packet_arrival = getattr(module, "PacketArrival", None)
    if packet_arrival is None:
        raise ConfigError("_leo_core is missing required class PacketArrival")
    fields = {"emit_time_s", "src_cell", "dst_cell", "bits", "flow_id"}
    converted = []
    for index, row in enumerate(_input_sequence(arrivals, "arrivals")):
        path = f"arrivals[{index}]"
        if isinstance(row, Mapping):
            values = _mapping(row, path, frozenset(fields))
            missing = sorted(fields - set(values))
            if missing:
                raise ConfigError(f"{path} is missing fields: {', '.join(missing)}")
        else:
            values = _input_sequence(row, path)
            if len(values) != 5:
                raise ConfigError(
                    f"{path} must be (emit_time_s, src_cell, dst_cell, bits, flow_id)"
                )
            values = dict(
                zip(
                    ("emit_time_s", "src_cell", "dst_cell", "bits", "flow_id"),
                    values,
                    strict=True,
                )
            )
        emit = _input_finite(values["emit_time_s"], f"{path}.emit_time_s", minimum=0.0)
        source, destination, bits, flow = _packet_identifiers(
            values["src_cell"],
            values["dst_cell"],
            values["bits"],
            values["flow_id"],
            path,
            cell_count,
        )
        converted.append(
            _construct_input(
                packet_arrival,
                {
                    "emit_time_s": emit,
                    "src_cell": source,
                    "dst_cell": destination,
                    "bits": bits,
                    "flow_id": flow,
                },
                "PacketArrival",
            )
        )
    return converted


def convert_outages(
    outages: Any,
    *,
    satellites: int,
    cell_count: int,
    core: Any | None = None,
) -> list[Any]:
    """Validate Python outage rows and construct native OutageEvent rows."""

    module = _binding_module() if core is None else core
    event_class = getattr(module, "OutageEvent", None)
    kind_class = getattr(module, "OutageKind", None)
    if event_class is None or kind_class is None:
        raise ConfigError("_leo_core is missing OutageEvent or OutageKind")
    fields = {"kind", "target_id", "t_start", "t_end", "rate_scale"}
    converted = []
    for index, row in enumerate(_input_sequence(outages, "outages")):
        path = f"outages[{index}]"
        if isinstance(row, Mapping):
            values = _mapping(row, path, frozenset(fields))
            missing = sorted(fields - set(values))
            if missing:
                raise ConfigError(f"{path} is missing fields: {', '.join(missing)}")
        else:
            values = _input_sequence(row, path)
            if len(values) != 5:
                raise ConfigError(
                    f"{path} must be (kind, target_id, t_start, t_end, rate_scale)"
                )
            values = dict(
                zip(
                    ("kind", "target_id", "t_start", "t_end", "rate_scale"),
                    values,
                    strict=True,
                )
            )
        kind = values["kind"]
        if kind not in ("isl", "node", "gsl"):
            raise ConfigError(f"{path}.kind must be one of ('isl', 'node', 'gsl')")
        target = _input_uint(values["target_id"], f"{path}.target_id")
        target_limit = (
            4 * satellites
            if kind == "isl"
            else satellites
            if kind == "node"
            else cell_count
        )
        if target >= target_limit:
            raise ConfigError(f"{path}.target_id is outside the {kind} target range")
        start = _input_finite(values["t_start"], f"{path}.t_start", minimum=0.0)
        end = _input_finite(values["t_end"], f"{path}.t_end", minimum=0.0)
        if end <= start:
            raise ConfigError(f"{path}.t_end must be greater than t_start")
        scale = _input_finite(values["rate_scale"], f"{path}.rate_scale", minimum=0.0)
        try:
            kind_value = getattr(kind_class, kind)
        except AttributeError as exc:
            raise ConfigError(f"_leo_core.OutageKind is missing {kind!r}") from exc
        converted.append(
            _construct_input(
                event_class,
                {
                    "kind": kind_value,
                    "target_id": target,
                    "t_start": start,
                    "t_end": end,
                    "rate_scale": scale,
                },
                "OutageEvent",
            )
        )
    return converted


__all__ = [
    "BoundConfig",
    "ConfigError",
    "bind_config",
    "convert_arrivals",
    "convert_cells",
    "convert_outages",
    "load_config",
    "load_yaml_file",
    "parse_config",
    "parse_yaml_text",
    "validate_config",
]
