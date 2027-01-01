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


ORBITAL_UCB_ROUTES = ("orbital_discounted_ucb", "skylink_mab")
GAT_OBSERVATION_SEMANTICS = "gat-total-queue-occupancy-v4"
ORIGIN_QUEUE_OBSERVATION_SEMANTICS = "origin-finite-port-buffer-v2"


class ConfigError(ValueError):
    """Raised for every rejected configuration or input value."""


def bdp_buffer_bits(rate_bps: float, rtt_s: float, mult: float) -> int:
    """Return an explicit whole-bit buffer target for ``mult`` BDPs.

    Rounding up avoids silently under-provisioning a non-integral bit target.
    The arguments are deliberately strict: bools and strings are not accepted,
    and all quantities must be finite with positive rate/RTT and multiplier.
    """

    values = {"rate_bps": rate_bps, "rtt_s": rtt_s, "mult": mult}
    for name, value in values.items():
        if type(value) not in (int, float):
            raise ConfigError(f"{name} must be a finite number")
        if not math.isfinite(float(value)):
            raise ConfigError(f"{name} must be finite")
    if rate_bps <= 0:
        raise ConfigError("rate_bps must be > 0")
    if rtt_s <= 0:
        raise ConfigError("rtt_s must be > 0")
    if mult <= 0:
        raise ConfigError("mult must be > 0; zero would alias the native unbounded-buffer marker")
    return int(math.ceil(float(rate_bps) * float(rtt_s) * float(mult)))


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
_DEAD_END_DEFAULTS = {
    "dead_end_crankback_ttl_s": 0.0,
    "dead_end_crankback_capacity": 128,
    "dead_end_prior_penalty": 3.0,
}
_ROOT_FIELDS = frozenset(
    {
        *_DEAD_END_DEFAULTS,
        "corridor",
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
        "routing_params",
        "learning",
        "tie_break",
        "granularity",
        "flowlet_gap_s",
        "flowlet_max_age_s",
        "flowlet_congestion_break_ratio",
        "flowlet_break_cooldown_s",
        "tabu_history_len",
        "tabu_history_mode",
        "brace_history_len",
        "diag_track_packet_revisit",
        "flowlet_asymmetric_hysteresis",
        "flowlet_ddv_reversal_break",
        "flowlet_ddv_reversal_margin_s",
        "flowlet_detour_break_occ",
        "flowlet_slope_break_occ",
        "flowlet_slope_break_thresh",
        "flowlet_detour_cooldown_s",
        "proc_delay_s",
        "proc_jitter_max_scale",
        "warmup_s",
        "filtered_fraction",
        "cvar_alpha",
        "dbpr_rect_box",
        "dbpr_progress_bits_per_km",
        "brace_kappa",
        "brace_period_s",
        "brace_a1",
        "brace_a2",
        "brace_chi1",
        "brace_chi2",
        "brace_epsilon",
        "brace_max_detour_hops",
        "brace_sampling_mode",
        "brace_freeze_slow_weights",
        "elb_warning",
        "elb_busy",
        "elb_reduction",
        "elb_hysteresis",
        "elb_recovery_reduction",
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
        "topology_kind",
        "isl_pat_acquisition_s",
        "min_isl_clearance_km",
    }
)
_LINK_FIELDS = frozenset(
    {"buffer_bits", "constant_bps", "rate_model", "rf", "drop_policy", "ecn_threshold_bits"}
)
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
        "shared_gateway",
        "flow_ingress_mode",
        "max_ingress_beams",
    }
)
_SHARED_GATEWAY_FIELDS = frozenset({"destination_cells", "rate_bps", "buffer_bits"})
_CONTROL_FIELDS = frozenset(
    {
        "corridor_geo_v3",
        "advertise_visible_egress",
        "interval_s",
        "ttl_s",
        "packet_bits",
        "vis_k",
        "enabled",
        "trigger",
        "queue_delta_ratio",
        "min_trigger_interval_s",
        "max_heartbeat_s",
        "use_orbital_target_fallback",
        "enable_ddv",
        "ddv_beta_q",
        "dtdr_avoid_ttl_s",
        "ddv_tau_max_s",
        "ddv_eta",
        "ddv_outage_jump_s",
        "extra_aoi_lag_s",
        "extra_aoi_lag_per_hop",
        "canonical_peer_order",
        "ddv_local_queue_from_adv",
        "rl_use_causal_queue_pred",
        "local_telemetry_mode",
    }
)
_P04_V2_FLAGS = (
    "p04_flow_adaptive_hysteresis",
    "p04_flow_progress_veto",
    "p04_slack_feasibility",
)
_ROUTING_PARAMS_FIELDS = frozenset(
    {
        "hybrid_queue_threshold",
        "hybrid_residual_prior",
        "attempt_isl_admission",
        "skylink_snapshot_feedback",
        "multi_egress_anycast",
        "p04_revisit_penalty_s",
        "p04_revisit_window",
        "p04_stagnation_grace",
        "p04_stagnation_step_s",
        "p04_stagnation_cap_s",
        "p04_congestion_gate_occ",
        "p04_emergency_margin_hops",
        "p04_flow_hysteresis_s",
        "p04_flow_break_occ",
        "p04_flow_idle_s",
        *_P04_V2_FLAGS,
    }
)
_EDGE_MODEL_DEFAULTS = {
    "edge_two_hop": False,
    "edge_horizon_features": False,
    "edge_kl_alpha": 0.0,
    "edge_prior_floor": 0.05,
    "edge_use_slack_and_slope": False,
    "edge_sibling_context": False,
    "edge_sibling_mode": "none",
    "edge_prior_gating": False,
}
_EDGE_LEARNING_DEFAULTS = {
    "edge_aux_weight": 0.0,
    "edge_switch_penalty": 0.0,
    "edge_switch_detour_weight": 0.0,
    "edge_switch_detour_norm_s": 0.02,
}
# Omit defaults from normalized configs and recipe identities. Existing
# manifests predate these opt-ins, including the legacy replay policy.
LEARNING_OPT_IN_DEFAULTS = {
    "edge_capacity_price": False,
    "edge_flow_marks": False,
    "edge_round_replay": False,
    "replay_retention_mode": "legacy_stride",
    "replay_retention_prob": 0.2,
    "replay_strata": 1,
    "replay_stratum_eviction": "reservoir",
    "replay_stratum_sampling": "balanced",
    "target_sync_mode": "hard",
    "polyak_tau": 0.005,
    "externality_mode": "legacy_reward",
    "externality_time_scale_s": 0.010,
}
# PR #104 SDS-RL opt-in defaults. Omitted from normalized configs and recipe
# identities unless explicitly non-default.
EDGE_MODEL_OPT_IN_DEFAULTS = {
    "edge_schema": "edge_tree_v1",
    "edge_terminal": False,
    "edge_distributional_bins": 0,
}
SDSRL_LEARNING_DEFAULTS = {
    "sdsrl_utility_kind": "deadline_hinge",
    "sdsrl_deadline_s": 0.120,
    "sdsrl_tail_tau_s": 0.150,
    "sdsrl_tail_lambda": 1.0,
    "sdsrl_cvar_alpha": 0.01,
    "sdsrl_overtaking_weight": 0.0,
    "sdsrl_overtaking_gate": "none",
}

_LEARNING_FIELDS = frozenset(
    {
        "model",
        "reward",
        "mode",
        "gamma",
        "reward_mode",
        "certified_hop_feasibility_mask",
        "replay_capacity_per_agent",
        "batch_size",
        "train_every",
        "epsilon_start",
        "epsilon_end",
        "epsilon_decay_s",
        "unbounded_queue_norm_bits",
        "cost_norm_s",
        "cost_include_propagation",
        "force_direct_delivery",
        "residual_beta",
        "survival_kappa_per_s",
        "replay_insert_stride",
        "externality_price_per_s",
        "externality_horizon_s",
        "primal",
        *SDSRL_LEARNING_DEFAULTS.keys(),
    }
) | _EDGE_LEARNING_DEFAULTS.keys() | LEARNING_OPT_IN_DEFAULTS.keys() | {
    "edge_kl_diagnostics",
    "edge_recent_hops",
    "edge_pbrs_weight",
    "edge_delta_q",
    "edge_outage_aware_reward",
    "edge_clean_reward",
    "edge_mask_broken_prev_action",
    "target_update_interval",
    "grad_clip_norm",
    "epsilon_continuous",
}
_MODEL_FIELDS = frozenset(
    {
        "observation",
        "scope",
        "hidden1",
        "hidden2",
        "gat_hidden",
        "gat_heads",
        "gat_layers",
        "policy_mode",
    }
) | _EDGE_MODEL_DEFAULTS.keys() | EDGE_MODEL_OPT_IN_DEFAULTS.keys()
_DEFAULT_PRIMAL = {
    "actor_lr": 3.0e-4,
    "critic_lr": 3.0e-4,
    "alpha_lr": 3.0e-3,
    "lambda_lr": 1.0e-2,
    "gamma": 0.99,
    "cost_gamma": None,
    "target_update_tau": 5.0e-3,
    "initial_alpha": 0.2,
    "alpha_min": 0.05,
    "eval_policy_mode": "stochastic_logits",
    "quantile_head_mode": "additive",
    "initial_lambda": 0.0,
    "lambda_max": 100.0,
    "cost_limit": 1.0,
    "cvar_epsilon": 0.25,
    # Strictly below log(2) (~0.693) so 2..5 legal actions can learn a
    # non-uniform policy without pinning alpha at its upper clamp, while still
    # keeping target exploration above the G7 > 0.1 floor.
    "target_entropy": 0.25,
    "num_quantiles": 64,
    "quantile_embedding_dim": 16,
    "huber_kappa": 1.0,
    "cvar_estimator": "policy_weighted",
}
_PRIMAL_FIELDS = frozenset(_DEFAULT_PRIMAL)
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
    "drop_policy": "drop_tail",
    "ecn_threshold_bits": 0,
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
        "topology_kind": "grid_4isl",
        "isl_pat_acquisition_s": 0.0,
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
        "trigger": "periodic",
        "queue_delta_ratio": 0.15,
        "min_trigger_interval_s": 0.005,
        "max_heartbeat_s": 0.500,
        "use_orbital_target_fallback": True,
        "enable_ddv": False,
        "ddv_beta_q": 2.0,
        "dtdr_avoid_ttl_s": 0.4,
        "ddv_tau_max_s": 0.015,
        "ddv_eta": 0.30,
        "ddv_outage_jump_s": 0.010,
        "extra_aoi_lag_per_hop": True,
        "canonical_peer_order": False,
        "ddv_local_queue_from_adv": False,
        "rl_use_causal_queue_pred": False,
        "local_telemetry_mode": "live",
    },
    "duration_s": 60.0,
    "seed": 7,
    "max_hops": 32,
    "max_pending_events": 1_000_000,
    "max_processed_events": 50_000_000,
    "packet_pool_capacity": 250_000,
    "routing": "shortest_hop",
    "routing_params": {
        "hybrid_queue_threshold": 0.70,
        "hybrid_residual_prior": False,
        "attempt_isl_admission": False,
        "skylink_snapshot_feedback": False,
        "multi_egress_anycast": False,
        "p04_revisit_penalty_s": 0.030,
        "p04_revisit_window": 8,
        "p04_stagnation_grace": 4,
        "p04_stagnation_step_s": 0.008,
        "p04_stagnation_cap_s": 0.120,
        "p04_congestion_gate_occ": 0.85,
        "p04_emergency_margin_hops": 12,
        "p04_flow_hysteresis_s": 0.0,
        "p04_flow_break_occ": 0.65,
        "p04_flow_idle_s": 0.025,
        **dict.fromkeys(_P04_V2_FLAGS, False),
    },
    "tie_break": "flow_hash",
    "granularity": "packet",
    "flowlet_gap_s": 0.020,
    "flowlet_max_age_s": 0.0,
    "flowlet_congestion_break_ratio": 0.0,
    "flowlet_break_cooldown_s": 0.050,
    "tabu_history_len": 0,
    "tabu_history_mode": "ring",
    "brace_history_len": -1,
    "diag_track_packet_revisit": False,
    "flowlet_asymmetric_hysteresis": False,
    "flowlet_detour_break_occ": 0.55,
    "flowlet_slope_break_occ": 0.35,
    "flowlet_slope_break_thresh": 0.25,
    "flowlet_detour_cooldown_s": 0.015,
    "proc_delay_s": 0.0,
    "proc_jitter_max_scale": 1.0,
    "warmup_s": 0.0,
    "filtered_fraction": 0.70,
    "cvar_alpha": 0.25,
    "dbpr_rect_box": False,
    "dbpr_progress_bits_per_km": 100.0,
    "brace_kappa": 4.0,
    "brace_period_s": 0.5,
    "brace_a1": 0.0005,
    "brace_a2": 0.01,
    "brace_chi1": 0.2,
    "brace_chi2": 0.3,
    "brace_epsilon": 1e-8,
    "brace_max_detour_hops": 2,
    "brace_sampling_mode": "flow_hash",
    "brace_freeze_slow_weights": False,
    "elb_warning": 0.55,
    "elb_busy": 0.80,
    "elb_reduction": 0.30,
    "elb_hysteresis": False,
    "elb_recovery_reduction": 0.15,
    "learning": {
        "model": {
            "observation": "flat_mean",
            "scope": "shared",
            "hidden1": 64,
            "hidden2": 64,
            "gat_hidden": 32,
            "gat_heads": 4,
            "gat_layers": 1,
            "policy_mode": "q_greedy",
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
        "cost_norm_s": 0.020,
        "cost_include_propagation": False,
        "force_direct_delivery": False,
        "residual_beta": 0.25,
        "survival_kappa_per_s": 0.0,
        "replay_insert_stride": 1,
        "externality_price_per_s": 0.0,
        "externality_horizon_s": 0.050,
        "primal": copy.deepcopy(_DEFAULT_PRIMAL),
    },
}


@dataclass(frozen=True, slots=True)
class BoundConfig:
    """Validated native configuration objects plus the two constructor variants."""

    sim_config: Any
    routing_kind: Any
    learning_config: Any
    normalized: dict[str, Any]
    corridor_config: Any = None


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
    strict_minimum: bool = False,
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
    if minimum is not None:
        below_minimum = result <= minimum if strict_minimum else result < minimum
        if below_minimum:
            relation = ">" if strict_minimum else ">="
            raise ConfigError(f"{path} must be {relation} {minimum:g}, got {result!r}")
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


def validate_config_override_fields(value: Mapping[str, Any]) -> None:
    """Check the root of a patch independently of its eventual scenario."""
    _mapping(value, "config_overrides", _ROOT_FIELDS)


def _validate_corridor(value, config):
    fields = frozenset(("policy", "k", "edge_penalty", "node_penalty", "feedback_enabled",
                        "repair_enabled", "min_dwell_s", "schedule", "actor_v2",
                        "fluid_failure_ads", "buffer_norm_wait", "identity_salt"))
    raw = _mapping(value, "corridor", fields)
    policy = _choice(raw.get("policy", "C0"), "corridor.policy",
                     ("C0", "C0-local", "C0-noFRR", "H", "O1-path", "O1-shaped", "learned"))
    if config["max_hops"] > 64 or config["orbit"]["satellites"] > 65536:
        raise ConfigError("wide_corridor requires max_hops <= 64 and satellites <= 65536")
    feedback = _boolean(raw.get("feedback_enabled", policy in ("C0", "C0-noFRR", "learned")),
                        "corridor.feedback_enabled")
    repair = _boolean(raw.get("repair_enabled", policy != "C0-noFRR"), "corridor.repair_enabled")
    if (feedback and policy not in ("C0", "C0-noFRR", "learned") or
            policy == "C0-noFRR" and (repair or not feedback) or
            policy == "C0-local" and not repair):
        raise ConfigError("corridor flags conflict with policy")
    min_dwell_s = _number(raw.get("min_dwell_s", 0.2), "corridor.min_dwell_s",
                          minimum=0.0, maximum=5.0)
    oracle = policy.startswith("O1-")
    rows = raw.get("schedule", [])
    if not isinstance(rows, list) or bool(rows) != oracle:
        raise ConfigError("corridor.schedule must be a nonempty list for O1 policies only")
    schedule = []
    starts = {}
    required = {"source_cell", "destination_cell", "flow_id", "path"}
    if policy == "O1-shaped":
        required.add("rate_bps")
    for index, item in enumerate(rows):
        name = f"corridor.schedule[{index}]"
        row = _mapping(item, name, frozenset(required | {"start_s"}))
        if not required <= row.keys():
            raise ConfigError(f"{name} missing {sorted(required - row.keys())}")
        for field in ("source_cell", "destination_cell", "flow_id"):
            _number(row[field], f"{name}.{field}", integer=True, minimum=0, maximum=2**32-1)
        if "rate_bps" in row:
            row["rate_bps"] = _number(row["rate_bps"], f"{name}.rate_bps", minimum=0)
        row["start_s"] = _number(row.get("start_s", 0), f"{name}.start_s",
                                 minimum=0, maximum=config["duration_s"])
        path = row["path"]
        if not isinstance(path, list) or not 1 <= len(path) <= config["max_hops"] + 1:
            raise ConfigError(f"{name}.path must contain 1..max_hops+1 satellites")
        for sat in path:
            _number(sat, f"{name}.path", integer=True, minimum=0,
                    maximum=config["orbit"]["satellites"]-1)
        if len(set(path)) != len(path):
            raise ConfigError(f"{name}.path must be simple")
        key = (path[0], row["source_cell"], row["destination_cell"], row["flow_id"])
        if row["start_s"] <= starts.get(key, -1):
            raise ConfigError(f"{name}.start_s must increase per ingress and flow")
        starts[key] = row["start_s"]
        schedule.append(row)
    # Absent opt-ins must not change legacy normalized JSON or run identities.
    extras = {}
    for name in ("actor_v2", "fluid_failure_ads", "buffer_norm_wait"):
        if name in raw:
            extras[name] = _boolean(raw[name], f"corridor.{name}")
            if name != "buffer_norm_wait" and extras[name] and policy != "learned":
                raise ConfigError(f"corridor.{name} requires learned policy")
    if "identity_salt" in raw:
        extras["identity_salt"] = _number(raw["identity_salt"], "corridor.identity_salt",
                                          integer=True, minimum=0, maximum=2**64 - 1)
    return dict(**extras, policy=policy, feedback_enabled=feedback, repair_enabled=repair,
                min_dwell_s=min_dwell_s, schedule=schedule,
                k=_number(raw.get("k", 12), "corridor.k", integer=True, minimum=1, maximum=64),
                edge_penalty=_number(raw.get("edge_penalty", 10), "corridor.edge_penalty", minimum=1),
                node_penalty=_number(raw.get("node_penalty", 2), "corridor.node_penalty", minimum=1))


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a complete validated mapping without importing ``_leo_core``."""

    root = _mapping(value, "config", _ROOT_FIELDS)
    merged = copy.deepcopy(_DEFAULTS)
    if "routing_params" in root:
        merged["routing_params"].update(
            _mapping(root["routing_params"], "routing_params", _ROUTING_PARAMS_FIELDS)
        )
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
                if "primal" in supplied:
                    merged[field]["primal"].update(
                        _mapping(supplied["primal"], "learning.primal", _PRIMAL_FIELDS)
                    )
                for key, item in supplied.items():
                    if key not in ("model", "reward", "primal"):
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
        "tie_break",
        "granularity",
        "flowlet_gap_s",
        "flowlet_max_age_s",
        "flowlet_congestion_break_ratio",
        "flowlet_break_cooldown_s",
        "tabu_history_len",
        "tabu_history_mode",
        "brace_history_len",
        "diag_track_packet_revisit",
        "flowlet_asymmetric_hysteresis",
        "flowlet_ddv_reversal_break",
        "flowlet_ddv_reversal_margin_s",
        "flowlet_detour_break_occ",
        "flowlet_slope_break_occ",
        "flowlet_slope_break_thresh",
        "flowlet_detour_cooldown_s",
        "proc_delay_s",
        "proc_jitter_max_scale",
        "warmup_s",
        "filtered_fraction",
        "cvar_alpha",
        "dbpr_rect_box",
        "dbpr_progress_bits_per_km",
        "brace_kappa",
        "brace_period_s",
        "brace_a1",
        "brace_a2",
        "brace_chi1",
        "brace_chi2",
        "brace_epsilon",
        "brace_max_detour_hops",
        "brace_sampling_mode",
        "brace_freeze_slow_weights",
        "elb_warning",
        "elb_busy",
        "elb_reduction",
        "elb_hysteresis",
        "elb_recovery_reduction",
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
        orbit["inclination_deg"], "orbit.inclination_deg", minimum=0.0, maximum=90.0
    )
    orbit["epoch_s"] = _number(orbit["epoch_s"], "orbit.epoch_s")
    orbit["min_elevation_deg"] = _number(
        orbit["min_elevation_deg"], "orbit.min_elevation_deg", minimum=0.0, maximum=90.0
    )
    orbit["polar_lat_threshold_deg"] = _number(
        orbit["polar_lat_threshold_deg"],
        "orbit.polar_lat_threshold_deg",
        minimum=0.0,
        maximum=90.0,
    )
    orbit["isl_pat_acquisition_s"] = _number(
        orbit["isl_pat_acquisition_s"],
        "orbit.isl_pat_acquisition_s",
        minimum=0.0,
    )
    orbit["max_isl_intra_km"] = _number(
        orbit["max_isl_intra_km"], "orbit.max_isl_intra_km", minimum=0.001
    )
    orbit["max_isl_inter_km"] = _number(
        orbit["max_isl_inter_km"], "orbit.max_isl_inter_km", minimum=0.001
    )
    if "min_isl_clearance_km" in orbit:
        min_clearance = _number(
            orbit["min_isl_clearance_km"],
            "orbit.min_isl_clearance_km",
            minimum=0.0,
        )
        if min_clearance > 0.0:
            orbit["min_isl_clearance_km"] = min_clearance
        else:
            orbit.pop("min_isl_clearance_km", None)
    orbit["walker"] = _choice(orbit["walker"], "orbit.walker", ("delta", "star"))
    orbit["geometry_loss"] = _boolean(orbit["geometry_loss"], "orbit.geometry_loss")
    orbit["cross_seam_isl"] = _boolean(orbit["cross_seam_isl"], "orbit.cross_seam_isl")
    orbit["topology_kind"] = _choice(
        orbit["topology_kind"], "orbit.topology_kind", ("grid_4isl", "brick_3isl")
    )
    if orbit["topology_kind"] == "brick_3isl" and orbit["planes"] < 2:
        raise ConfigError("brick_3isl requires at least two orbital planes")
    if orbit["topology_kind"] == "brick_3isl" and orbit["planes"] % 2 != 0:
        raise ConfigError("brick_3isl requires an even number of orbital planes")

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
            "drop_policy": _choice(
                raw.get("drop_policy", _DEFAULT_LINK["drop_policy"]),
                f"links.{name}.drop_policy",
                ("drop_tail", "head_drop"),
            ),
            "ecn_threshold_bits": _number(
                raw.get("ecn_threshold_bits", _DEFAULT_LINK["ecn_threshold_bits"]),
                f"links.{name}.ecn_threshold_bits",
                integer=True,
                minimum=0,
                maximum=2**63 - 1,
            ),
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
        if (
            link["buffer_bits"] > 0
            and link["ecn_threshold_bits"] > link["buffer_bits"]
        ):
            raise ConfigError(
                f"links.{name}.ecn_threshold_bits must not exceed a finite buffer_bits"
            )
        normalized_links[name] = link
    merged["links"] = normalized_links

    access = merged["access"]
    access["hysteresis_deg"] = _number(
        access["hysteresis_deg"], "access.hysteresis_deg", minimum=0.0, maximum=180.0
    )
    for field in ("min_dwell_s", "handover_blackout_s", "sync_handover_interval_s"):
        access[field] = _number(access[field], f"access.{field}", minimum=0.0)
    flow_ingress_mode = _choice(
        access.pop("flow_ingress_mode", "single_highest"),
        "access.flow_ingress_mode",
        ("single_highest", "flow_sticky_geometry"),
    )
    max_ingress_beams = _number(
        access.pop("max_ingress_beams", 4),
        "access.max_ingress_beams",
        integer=True,
        minimum=1,
        maximum=16,
    )
    if flow_ingress_mode == "flow_sticky_geometry":
        access["flow_ingress_mode"] = flow_ingress_mode
        access["max_ingress_beams"] = max_ingress_beams
    if "shared_gateway" in access:
        path = "access.shared_gateway"
        gateway = _mapping(access["shared_gateway"], path, _SHARED_GATEWAY_FIELDS)
        if set(gateway) != _SHARED_GATEWAY_FIELDS:
            raise ConfigError(f"{path} requires destination_cells, rate_bps and buffer_bits")
        cells = gateway["destination_cells"]
        if not isinstance(cells, Sequence) or isinstance(cells, (str, bytes)) or not cells:
            raise ConfigError(f"{path}.destination_cells must be a nonempty sequence")
        destination_cells = [
            _number(cell, f"{path}.destination_cells[{index}]", integer=True,
                    minimum=0, maximum=2**32 - 1)
            for index, cell in enumerate(cells)
        ]
        if len(set(destination_cells)) != len(destination_cells):
            raise ConfigError(f"{path}.destination_cells must be unique")
        access["shared_gateway"] = {
            "destination_cells": destination_cells,
            "rate_bps": _number(gateway["rate_bps"], f"{path}.rate_bps",
                                minimum=0.0, strict_minimum=True),
            "buffer_bits": _number(gateway["buffer_bits"], f"{path}.buffer_bits",
                                    integer=True, minimum=1, maximum=2**63 - 1),
        }

    control = merged["control"]
    # Default off, including in normalized legacy configs and their run identities.
    if _boolean(control.pop("corridor_geo_v3", False), "control.corridor_geo_v3"):
        if merged["routing"] != "wide_corridor":
            raise ConfigError("control.corridor_geo_v3 requires wide_corridor")
        control["corridor_geo_v3"] = True
    if _boolean(
        control.pop("advertise_visible_egress", False),
        "control.advertise_visible_egress",
    ):
        control["advertise_visible_egress"] = True
    control["interval_s"] = _number(control["interval_s"], "control.interval_s", minimum=1e-9)
    control["ttl_s"] = _number(control["ttl_s"], "control.ttl_s", minimum=1e-9)
    control["packet_bits"] = _number(
        control["packet_bits"], "control.packet_bits", integer=True, minimum=1, maximum=2**63 - 1
    )
    control["vis_k"] = _number(
        control["vis_k"], "control.vis_k", integer=True, minimum=1, maximum=orbit["satellites"]
    )
    control["enabled"] = _boolean(control["enabled"], "control.enabled")
    control["use_orbital_target_fallback"] = _boolean(
        control["use_orbital_target_fallback"], "control.use_orbital_target_fallback"
    )
    control["trigger"] = _choice(
        control["trigger"], "control.trigger", ("periodic", "threshold_voi")
    )
    control["enable_ddv"] = _boolean(control["enable_ddv"], "control.enable_ddv")
    control["ddv_beta_q"] = _number(
        control["ddv_beta_q"], "control.ddv_beta_q", minimum=0.0
    )
    control["dtdr_avoid_ttl_s"] = _number(
        control["dtdr_avoid_ttl_s"], "control.dtdr_avoid_ttl_s", minimum=0.0
    )
    control["ddv_tau_max_s"] = _number(
        control["ddv_tau_max_s"], "control.ddv_tau_max_s", minimum=0.0,
        strict_minimum=True,
    )
    control["ddv_eta"] = _number(
        control["ddv_eta"], "control.ddv_eta", minimum=0.0, maximum=1.0
    )
    control["ddv_outage_jump_s"] = _number(
        control["ddv_outage_jump_s"], "control.ddv_outage_jump_s", minimum=0.0
    )
    if "extra_aoi_lag_s" in control:
        control["extra_aoi_lag_s"] = _number(
            control["extra_aoi_lag_s"], "control.extra_aoi_lag_s", minimum=0.0
        )
    control["extra_aoi_lag_per_hop"] = _boolean(
        control["extra_aoi_lag_per_hop"], "control.extra_aoi_lag_per_hop"
    )
    control["canonical_peer_order"] = _boolean(
        control["canonical_peer_order"], "control.canonical_peer_order"
    )
    control["ddv_local_queue_from_adv"] = _boolean(
        control["ddv_local_queue_from_adv"], "control.ddv_local_queue_from_adv"
    )
    if control["ddv_local_queue_from_adv"] and not control["enabled"]:
        raise ConfigError(
            "control.ddv_local_queue_from_adv requires control.enabled=true"
        )
    control["rl_use_causal_queue_pred"] = _boolean(
        control["rl_use_causal_queue_pred"], "control.rl_use_causal_queue_pred"
    )
    control["local_telemetry_mode"] = _choice(
        control["local_telemetry_mode"],
        "control.local_telemetry_mode",
        ("live", "snapshot"),
    )
    if control["rl_use_causal_queue_pred"] and control["local_telemetry_mode"] != "snapshot":
        raise ConfigError("control.rl_use_causal_queue_pred requires snapshot telemetry")
    if control["local_telemetry_mode"] == "snapshot" and not control["enabled"]:
        raise ConfigError(
            "control.local_telemetry_mode=snapshot requires control.enabled=true"
        )
    if (
        control["local_telemetry_mode"] == "snapshot"
        and control["trigger"] != "periodic"
    ):
        raise ConfigError(
            "control.local_telemetry_mode=snapshot requires control.trigger=periodic"
        )
    control["queue_delta_ratio"] = _number(
        control["queue_delta_ratio"],
        "control.queue_delta_ratio",
        minimum=0.0,
        maximum=1.0,
    )
    control["min_trigger_interval_s"] = _number(
        control["min_trigger_interval_s"],
        "control.min_trigger_interval_s",
        minimum=0.0,
    )
    control["max_heartbeat_s"] = _number(
        control["max_heartbeat_s"], "control.max_heartbeat_s", minimum=1e-9
    )
    if control["max_heartbeat_s"] < control["min_trigger_interval_s"]:
        raise ConfigError(
            "control.max_heartbeat_s must be >= control.min_trigger_interval_s"
        )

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
    ):
        merged[field] = _number(
            merged[field], field, integer=True, minimum=1, maximum=2**63 - 1
        )
    merged["packet_pool_capacity"] = _number(
        merged["packet_pool_capacity"], "packet_pool_capacity",
        integer=True, minimum=1, maximum=2**32 - 1,
    )
    merged["routing"] = _choice(
        merged["routing"],
        "routing",
        (
            "shortest_hop",
            "shortest_delay",
            "ti_lfa_srdt",
            "dtdr",
            "backpressure",
            "oracle",
            "learned",
            "flowlet_ecmp",
            "composite_spf",
            "elb",
            "dbpr",
            "brace",
            "llb",
            "residual_bp",
            "primal_cvar",
            "hybrid_table_dql",
            *ORBITAL_UCB_ROUTES,
            "ddv",
            "brace_control",
            "elb_periodic_control",
            "elb_transition_control",
            "dbpr_ddd_control",
            "dtdr_local",
            "shortest_propagation",
            "brace_oracle",
            "ddv_causal_pred",
            "ddv_loop_escape",
            "ddv_selective_escape",
            "wide_corridor",
        ),
    )
    routing_params = merged["routing_params"]
    routing_params["hybrid_queue_threshold"] = _number(
        routing_params["hybrid_queue_threshold"],
        "routing_params.hybrid_queue_threshold",
        minimum=0.0, maximum=1.0, strict_minimum=True,
    )
    routing_params["hybrid_residual_prior"] = _boolean(
        routing_params["hybrid_residual_prior"], "routing_params.hybrid_residual_prior"
    )
    routing_params["attempt_isl_admission"] = _boolean(
        routing_params["attempt_isl_admission"], "routing_params.attempt_isl_admission"
    )
    routing_params["skylink_snapshot_feedback"] = _boolean(
        routing_params["skylink_snapshot_feedback"], "routing_params.skylink_snapshot_feedback"
    )
    routing_params["multi_egress_anycast"] = _boolean(
        routing_params["multi_egress_anycast"], "routing_params.multi_egress_anycast"
    )
    for key in _P04_V2_FLAGS:
        routing_params[key] = _boolean(routing_params[key], f"routing_params.{key}")
    if routing_params["skylink_snapshot_feedback"] and (
        merged["routing"] not in ORBITAL_UCB_ROUTES
        or control["local_telemetry_mode"] != "snapshot"
    ):
        raise ConfigError(
            "skylink_snapshot_feedback requires orbital_discounted_ucb or skylink_mab "
            "and snapshot telemetry"
        )
    routing_params["p04_revisit_penalty_s"] = _number(
        routing_params["p04_revisit_penalty_s"],
        "routing_params.p04_revisit_penalty_s", minimum=0.0,
    )
    routing_params["p04_revisit_window"] = _number(
        routing_params["p04_revisit_window"],
        "routing_params.p04_revisit_window",
        integer=True, minimum=0, maximum=8,
    )
    routing_params["p04_stagnation_grace"] = _number(
        routing_params["p04_stagnation_grace"],
        "routing_params.p04_stagnation_grace",
        integer=True, minimum=0, maximum=255,
    )
    routing_params["p04_stagnation_step_s"] = _number(
        routing_params["p04_stagnation_step_s"],
        "routing_params.p04_stagnation_step_s", minimum=0.0,
    )
    routing_params["p04_stagnation_cap_s"] = _number(
        routing_params["p04_stagnation_cap_s"],
        "routing_params.p04_stagnation_cap_s", minimum=0.0,
    )
    routing_params["p04_congestion_gate_occ"] = _number(
        routing_params["p04_congestion_gate_occ"],
        "routing_params.p04_congestion_gate_occ",
        minimum=0.0, maximum=1.0,
    )
    routing_params["p04_emergency_margin_hops"] = _number(
        routing_params["p04_emergency_margin_hops"],
        "routing_params.p04_emergency_margin_hops",
        integer=True, minimum=0, maximum=255,
    )
    routing_params["p04_flow_hysteresis_s"] = _number(
        routing_params["p04_flow_hysteresis_s"],
        "routing_params.p04_flow_hysteresis_s", minimum=0.0,
    )
    routing_params["p04_flow_break_occ"] = _number(
        routing_params["p04_flow_break_occ"],
        "routing_params.p04_flow_break_occ",
        minimum=0.0, maximum=1.0,
    )
    routing_params["p04_flow_idle_s"] = _number(
        routing_params["p04_flow_idle_s"],
        "routing_params.p04_flow_idle_s", minimum=0.0,
    )
    merged["tie_break"] = _choice(
        merged["tie_break"], "tie_break", ("fixed", "flow_hash", "sida", "random")
    )
    merged["granularity"] = _choice(
        merged["granularity"], "granularity", ("packet", "flowlet")
    )
    merged["flowlet_gap_s"] = _number(
        merged["flowlet_gap_s"], "flowlet_gap_s", minimum=0.0
    )
    merged["flowlet_max_age_s"] = _number(
        merged["flowlet_max_age_s"], "flowlet_max_age_s", minimum=0.0
    )
    merged["flowlet_congestion_break_ratio"] = _number(
        merged["flowlet_congestion_break_ratio"],
        "flowlet_congestion_break_ratio",
        minimum=0.0,
        maximum=1.0,
    )
    merged["flowlet_break_cooldown_s"] = _number(
        merged["flowlet_break_cooldown_s"], "flowlet_break_cooldown_s", minimum=0.0
    )
    merged["tabu_history_len"] = _number(
        merged["tabu_history_len"], "tabu_history_len", integer=True,
        minimum=0, maximum=8,
    )
    merged["tabu_history_mode"] = _choice(
        merged["tabu_history_mode"], "tabu_history_mode", ("ring", "full")
    )
    merged["brace_history_len"] = _number(
        merged["brace_history_len"], "brace_history_len", integer=True,
        minimum=-1, maximum=8,
    )
    merged["diag_track_packet_revisit"] = _boolean(
        merged["diag_track_packet_revisit"], "diag_track_packet_revisit"
    )
    merged["flowlet_asymmetric_hysteresis"] = _boolean(
        merged["flowlet_asymmetric_hysteresis"], "flowlet_asymmetric_hysteresis"
    )
    merged["flowlet_detour_break_occ"] = _number(
        merged["flowlet_detour_break_occ"], "flowlet_detour_break_occ",
        minimum=0.0, maximum=1.0,
    )
    merged["flowlet_slope_break_occ"] = _number(
        merged["flowlet_slope_break_occ"], "flowlet_slope_break_occ",
        minimum=0.0, maximum=1.0,
    )
    merged["flowlet_slope_break_thresh"] = _number(
        merged["flowlet_slope_break_thresh"], "flowlet_slope_break_thresh",
        minimum=0.0,
    )
    merged["flowlet_detour_cooldown_s"] = _number(
        merged["flowlet_detour_cooldown_s"], "flowlet_detour_cooldown_s",
        minimum=0.0,
    )
    merged["proc_delay_s"] = _number(merged["proc_delay_s"], "proc_delay_s", minimum=0.0)
    merged["proc_jitter_max_scale"] = _number(
        merged["proc_jitter_max_scale"], "proc_jitter_max_scale", minimum=1.0
    )
    merged["warmup_s"] = _number(merged["warmup_s"], "warmup_s", minimum=0.0)
    if merged["warmup_s"] >= merged["duration_s"]:
        raise ConfigError("warmup_s must be < duration_s")
    merged["filtered_fraction"] = _number(
        merged["filtered_fraction"], "filtered_fraction", minimum=0.0, maximum=1.0
    )
    if merged["filtered_fraction"] <= 0.0:
        raise ConfigError("filtered_fraction must be > 0")
    merged["cvar_alpha"] = _number(
        merged["cvar_alpha"], "cvar_alpha", minimum=0.0, maximum=1.0
    )
    if merged["cvar_alpha"] <= 0.0:
        raise ConfigError("cvar_alpha must be > 0")
    merged["dbpr_rect_box"] = _boolean(merged["dbpr_rect_box"], "dbpr_rect_box")
    merged["dbpr_progress_bits_per_km"] = _number(
        merged["dbpr_progress_bits_per_km"],
        "dbpr_progress_bits_per_km",
        minimum=1e-12,
    )
    merged["brace_kappa"] = _number(merged["brace_kappa"], "brace_kappa", minimum=1e-12)
    merged["brace_period_s"] = _number(
        merged["brace_period_s"], "brace_period_s", minimum=1e-6
    )
    merged["brace_a1"] = _number(
        merged["brace_a1"], "brace_a1", minimum=0.0, maximum=1.0
    )
    merged["brace_a2"] = _number(
        merged["brace_a2"], "brace_a2", minimum=0.0, maximum=1.0
    )
    if not merged["brace_a1"] < merged["brace_a2"]:
        raise ConfigError("brace_a1 must be < brace_a2")
    merged["brace_chi1"] = _number(
        merged["brace_chi1"], "brace_chi1", minimum=0.0, maximum=1.0
    )
    merged["brace_chi2"] = _number(
        merged["brace_chi2"], "brace_chi2", minimum=0.0, maximum=1.0
    )
    merged["brace_epsilon"] = _number(
        merged["brace_epsilon"], "brace_epsilon", minimum=0.0, maximum=1.0,
        strict_minimum=True,
    )
    merged["brace_max_detour_hops"] = _number(
        merged["brace_max_detour_hops"], "brace_max_detour_hops",
        integer=True, minimum=0, maximum=2**32 - 1,
    )
    merged["brace_sampling_mode"] = _choice(
        merged["brace_sampling_mode"], "brace_sampling_mode",
        ("flow_hash", "packet_sample"),
    )
    merged["brace_freeze_slow_weights"] = _boolean(
        merged["brace_freeze_slow_weights"], "brace_freeze_slow_weights"
    )
    merged["elb_warning"] = _number(
        merged["elb_warning"], "elb_warning", minimum=0.0, maximum=1.0
    )
    merged["elb_busy"] = _number(
        merged["elb_busy"], "elb_busy", minimum=0.0, maximum=1.0
    )
    if not merged["elb_warning"] < merged["elb_busy"]:
        raise ConfigError("elb_warning must be < elb_busy")
    merged["elb_reduction"] = _number(
        merged["elb_reduction"], "elb_reduction", minimum=0.0, maximum=1.0
    )
    merged["elb_hysteresis"] = _boolean(
        merged["elb_hysteresis"], "elb_hysteresis"
    )
    merged["elb_recovery_reduction"] = _number(
        merged["elb_recovery_reduction"], "elb_recovery_reduction",
        minimum=0.0, maximum=1.0,
    )
    if merged["routing"] == "dbpr_ddd_control" and (
        not control["enabled"]
    ):
        raise ConfigError("dbpr_ddd_control requires one-hop control advertisements")
    if merged["routing"] == "dbpr_ddd_control" and orbit["topology_kind"] != "grid_4isl":
        raise ConfigError("dbpr_ddd_control requires a rectangular 4-ISL grid")
    if merged["routing"] == "dtdr_local" and not control["enabled"]:
        raise ConfigError("dtdr_local requires control advertisements")
    if merged["routing"] in (
        "ddv_causal_pred", "ddv_loop_escape", "ddv_selective_escape"
    ) and not (
        control["enabled"] is True and control["enable_ddv"] is True
    ):
        raise ConfigError(
            f"routing={merged['routing']} requires control.enabled=true "
            "and control.enable_ddv=true"
        )

    learning = merged["learning"]
    model = learning["model"]
    model["observation"] = _choice(
        model["observation"],
        "learning.model.observation",
        ("neighbor_1hop", "flat_mean", "flat_edge_slots", "gat", "edge_tree"),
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
    model["gat_layers"] = _number(
        model["gat_layers"], "learning.model.gat_layers", integer=True, minimum=1, maximum=3
    )
    explicit_policy = False
    if "learning" in root and isinstance(root["learning"], Mapping):
        raw_model = root["learning"].get("model")
        explicit_policy = isinstance(raw_model, Mapping) and "policy_mode" in raw_model
    if not explicit_policy and merged["routing"] == "primal_cvar":
        model["policy_mode"] = "stochastic_logits"
    model["policy_mode"] = _choice(
        model["policy_mode"],
        "learning.model.policy_mode",
        ("q_greedy", "stochastic_logits"),
    )
    for values, name in ((learning, "edge_capacity_price"), (learning, "edge_flow_marks"),
                         (learning, "edge_round_replay"), (model, "edge_terminal")):
        if name in values and not _boolean(values[name], f"learning.{name}"):
            del values[name]
    if "edge_schema" in model and _choice(
        model["edge_schema"], "learning.model.edge_schema", ("edge_tree_v1", "edge_tree_v2")
    ) == "edge_tree_v1":
        del model["edge_schema"]
    if "edge_distributional_bins" in model:
        bins = _number(
            model["edge_distributional_bins"],
            "learning.model.edge_distributional_bins",
            integer=True,
            minimum=0,
        )
        if bins not in (0, 16):
            raise ConfigError(
                "learning.model.edge_distributional_bins must be 0 or 16"
            )
        if bins == 0:
            model.pop("edge_distributional_bins")
        else:
            model["edge_distributional_bins"] = bins

    learning["gamma"] = _number(
        learning.get("gamma", 0.99), "learning.gamma", minimum=0.0, maximum=1.0
    )
    reward = learning["reward"]
    if "reward_mode" in learning:
        # Normalize the shorthand to the existing native reward discriminant.
        mode = learning.pop("reward_mode")
        if "kind" in root["learning"].get("reward", {}) and reward["kind"] != mode:
            raise ConfigError("learning.reward_mode conflicts with learning.reward.kind")
        reward["kind"] = mode
    reward["kind"] = _choice(
        reward["kind"], "learning.reward.kind", ("queue", "distance_progress", "excess_delay", "delivery_prob")
    )
    for field in _REWARD_FIELDS - {"kind"}:
        reward[field] = _number(reward[field], f"learning.reward.{field}")
    if reward["queue_weight"] <= 0 or reward["queue_beta_per_s"] <= 0:
        raise ConfigError("learning.reward queue_weight and queue_beta_per_s must be > 0")
    sdsrl_utility_kind = _choice(
        learning.get("sdsrl_utility_kind", SDSRL_LEARNING_DEFAULTS["sdsrl_utility_kind"]),
        "learning.sdsrl_utility_kind",
        ("survival", "deadline_hinge", "deadline_tail", "cvar"),
    )
    sdsrl_deadline_s = _number(
        learning.get("sdsrl_deadline_s", SDSRL_LEARNING_DEFAULTS["sdsrl_deadline_s"]),
        "learning.sdsrl_deadline_s",
        minimum=0.0,
    )
    sdsrl_tail_tau_s = _number(
        learning.get("sdsrl_tail_tau_s", SDSRL_LEARNING_DEFAULTS["sdsrl_tail_tau_s"]),
        "learning.sdsrl_tail_tau_s",
        minimum=0.0,
        strict_minimum=True,
    )
    sdsrl_tail_lambda = _number(
        learning.get("sdsrl_tail_lambda", SDSRL_LEARNING_DEFAULTS["sdsrl_tail_lambda"]),
        "learning.sdsrl_tail_lambda",
        minimum=0.0,
    )
    sdsrl_cvar_alpha = _number(
        learning.get("sdsrl_cvar_alpha", SDSRL_LEARNING_DEFAULTS["sdsrl_cvar_alpha"]),
        "learning.sdsrl_cvar_alpha",
        minimum=0.0,
        maximum=1.0,
        strict_minimum=True,
    )
    sdsrl_overtaking_gate = _choice(
        learning.get("sdsrl_overtaking_gate", SDSRL_LEARNING_DEFAULTS["sdsrl_overtaking_gate"]),
        "learning.sdsrl_overtaking_gate",
        ("none", "prev_utility"),
    )
    sdsrl_overtaking_weight = _number(
        learning.get(
            "sdsrl_overtaking_weight",
            SDSRL_LEARNING_DEFAULTS["sdsrl_overtaking_weight"],
        ),
        "learning.sdsrl_overtaking_weight",
        minimum=0.0,
    )
    for key, value in (
        ("sdsrl_utility_kind", sdsrl_utility_kind),
        ("sdsrl_deadline_s", sdsrl_deadline_s),
        ("sdsrl_tail_tau_s", sdsrl_tail_tau_s),
        ("sdsrl_tail_lambda", sdsrl_tail_lambda),
        ("sdsrl_cvar_alpha", sdsrl_cvar_alpha),
        ("sdsrl_overtaking_weight", sdsrl_overtaking_weight),
        ("sdsrl_overtaking_gate", sdsrl_overtaking_gate),
    ):
        if value == SDSRL_LEARNING_DEFAULTS[key]:
            learning.pop(key, None)
        else:
            learning[key] = value
    if model.get("edge_distributional_bins", 0) > 0:
        if model["observation"] != "edge_tree":
            raise ConfigError(
                "learning.model.edge_distributional_bins requires "
                "learning.model.observation=edge_tree"
            )
        if merged["routing"] == "primal_cvar" or (
            merged["routing"] == "hybrid_table_dql"
            and model["policy_mode"] == "stochastic_logits"
        ):
            raise ConfigError(
                "learning.model.edge_distributional_bins is unsupported by "
                "PrimalCVaRTrainer"
            )
        if reward["kind"] != "delivery_prob":
            raise ConfigError(
                "learning.model.edge_distributional_bins requires "
                "learning.reward.kind=delivery_prob"
            )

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
    for name, choices in (
        ("replay_retention_mode", ("legacy_stride", "unbiased_equal_prob")),
        ("replay_stratum_eviction", ("reservoir", "ring")),
        ("replay_stratum_sampling", ("balanced", "proportional")),
        ("target_sync_mode", ("hard", "polyak")),
        ("externality_mode", ("legacy_reward", "dispatch_utility")),
    ):
        if name in learning:
            learning[name] = _choice(learning[name], f"learning.{name}", choices)
    for name in ("replay_retention_prob", "polyak_tau", "externality_time_scale_s"):
        if name in learning:
            learning[name] = _number(
                learning[name], f"learning.{name}", minimum=0, strict_minimum=True,
                maximum=None if name == "externality_time_scale_s" else 1,
            )
    capacity = learning["replay_capacity_per_agent"]
    strata = _number(learning.get("replay_strata", 1), "learning.replay_strata",
                     integer=True, minimum=1, maximum=min(capacity, 65536))
    if strata > 1 and learning.get("replay_retention_mode") != "unbiased_equal_prob":
        raise ConfigError("learning.replay_strata > 1 requires unbiased_equal_prob")
    if learning["batch_size"] > (capacity // strata) * strata:
        raise ConfigError("learning.batch_size exceeds usable stratified replay capacity")
    for name, default in LEARNING_OPT_IN_DEFAULTS.items():
        if learning.get(name) == default:
            del learning[name]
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
    learning["cost_norm_s"] = _number(
        learning["cost_norm_s"], "learning.cost_norm_s", minimum=1e-12
    )
    learning["cost_include_propagation"] = _boolean(
        learning["cost_include_propagation"], "learning.cost_include_propagation"
    )
    learning["force_direct_delivery"] = _boolean(
        learning["force_direct_delivery"], "learning.force_direct_delivery"
    )
    learning["residual_beta"] = _number(
        learning["residual_beta"], "learning.residual_beta", minimum=0.0
    )
    learning["survival_kappa_per_s"] = _number(
        learning["survival_kappa_per_s"],
        "learning.survival_kappa_per_s",
        minimum=0.0,
    )
    learning["replay_insert_stride"] = _number(
        learning["replay_insert_stride"],
        "learning.replay_insert_stride",
        integer=True,
        minimum=1,
    )
    learning["externality_price_per_s"] = _number(
        learning["externality_price_per_s"],
        "learning.externality_price_per_s",
        minimum=0.0,
    )
    learning["externality_horizon_s"] = _number(
        learning["externality_horizon_s"],
        "learning.externality_horizon_s",
        minimum=0.0,
        strict_minimum=True,
    )

    primal = learning["primal"]
    for field in ("actor_lr", "critic_lr", "alpha_lr", "lambda_lr"):
        primal[field] = _number(
            primal[field],
            f"learning.primal.{field}",
            minimum=0.0,
            strict_minimum=True,
        )
    primal["gamma"] = _number(
        primal["gamma"], "learning.primal.gamma", minimum=0.0, maximum=1.0
    )
    if primal["cost_gamma"] is not None:
        primal["cost_gamma"] = _number(
            primal["cost_gamma"],
            "learning.primal.cost_gamma",
            minimum=0.0,
            maximum=1.0,
            strict_minimum=True,
        )
    primal["target_update_tau"] = _number(
        primal["target_update_tau"],
        "learning.primal.target_update_tau",
        minimum=0.0,
        maximum=1.0,
        strict_minimum=True,
    )
    primal["alpha_min"] = _number(
        primal["alpha_min"], "learning.primal.alpha_min", minimum=0.0, maximum=5.0
    )
    primal["quantile_head_mode"] = _choice(
        primal["quantile_head_mode"], "learning.primal.quantile_head_mode",
        ("additive", "multiplicative"),
    )
    primal["eval_policy_mode"] = _choice(
        primal["eval_policy_mode"], "learning.primal.eval_policy_mode",
        ("stochastic_logits", "greedy"),
    )
    if (merged["routing"] == "primal_cvar" and learning["mode"] == "frozen"
            and primal["eval_policy_mode"] == "greedy"):
        model["policy_mode"] = "q_greedy"
    primal["initial_alpha"] = _number(
        primal["initial_alpha"],
        "learning.primal.initial_alpha",
        minimum=0.0,
        strict_minimum=True,
    )
    primal["initial_lambda"] = _number(
        primal["initial_lambda"], "learning.primal.initial_lambda", minimum=0.0
    )
    primal["lambda_max"] = _number(
        primal["lambda_max"],
        "learning.primal.lambda_max",
        minimum=0.0,
        strict_minimum=True,
    )
    if primal["initial_lambda"] > primal["lambda_max"]:
        raise ConfigError(
            "learning.primal.initial_lambda must be <= learning.primal.lambda_max"
        )
    primal["cost_limit"] = _number(
        primal["cost_limit"], "learning.primal.cost_limit", minimum=0.0
    )
    primal["cvar_epsilon"] = _number(
        primal["cvar_epsilon"],
        "learning.primal.cvar_epsilon",
        minimum=0.0,
        maximum=1.0,
        strict_minimum=True,
    )
    primal["target_entropy"] = _number(
        primal["target_entropy"],
        "learning.primal.target_entropy",
        minimum=0.0,
        strict_minimum=True,
    )
    if primal["target_entropy"] >= math.log(5.0):
        raise ConfigError(
            "learning.primal.target_entropy must be < log(5) so discrete SAC "
            f"cannot pin alpha at the uniform entropy upper bound, got {primal['target_entropy']!r}"
        )
    primal["num_quantiles"] = _number(
        primal["num_quantiles"], "learning.primal.num_quantiles", integer=True, minimum=1
    )
    if primal["num_quantiles"] != 64:
        raise ConfigError("learning.primal.num_quantiles must be exactly 64")
    primal["quantile_embedding_dim"] = _number(
        primal["quantile_embedding_dim"],
        "learning.primal.quantile_embedding_dim",
        integer=True,
        minimum=1,
        maximum=64,
    )
    primal["huber_kappa"] = _number(
        primal["huber_kappa"],
        "learning.primal.huber_kappa",
        minimum=0.0,
        strict_minimum=True,
    )
    primal["cvar_estimator"] = _choice(
        primal["cvar_estimator"],
        "learning.primal.cvar_estimator",
        ("policy_weighted", "mixture"),
    )

    learned_routes = {"learned", "residual_bp", "primal_cvar", "hybrid_table_dql"}
    if learning["mode"] != "off" and merged["routing"] not in learned_routes:
        raise ConfigError(
            "non-off learning.mode requires routing=learned, residual_bp, primal_cvar, or hybrid_table_dql"
        )
    if merged["routing"] in learned_routes and learning["mode"] == "off":
        raise ConfigError(
            f"routing={merged['routing']} requires learning.mode=train or frozen"
        )
    if merged["routing"] == "primal_cvar":
        if learning["mode"] == "train" and model["policy_mode"] != "stochastic_logits":
            raise ConfigError(
                "training routing=primal_cvar requires "
                "learning.model.policy_mode=stochastic_logits"
            )
        if learning["mode"] == "frozen" and model["policy_mode"] not in (
            "q_greedy",
            "stochastic_logits",
        ):
            raise ConfigError(
                "frozen routing=primal_cvar requires q_greedy or stochastic_logits"
            )
    if merged["routing"] not in {"primal_cvar", "hybrid_table_dql"} and model["policy_mode"] != "q_greedy":
        raise ConfigError(
            "stochastic_logits requires routing=primal_cvar or hybrid_table_dql"
        )
    if "target_update_interval" in learning:
        learning["target_update_interval"] = _number(
            learning["target_update_interval"],
            "learning.target_update_interval",
            integer=True,
            minimum=1,
        )
    if "grad_clip_norm" in learning:
        learning["grad_clip_norm"] = _number(
            learning["grad_clip_norm"],
            "learning.grad_clip_norm",
            minimum=0.0,
        )
    if "epsilon_continuous" in learning:
        learning["epsilon_continuous"] = _boolean(
            learning["epsilon_continuous"],
            "learning.epsilon_continuous",
        )
    if "flowlet_ddv_reversal_break" in root:
        merged["flowlet_ddv_reversal_break"] = _boolean(
            root["flowlet_ddv_reversal_break"], "flowlet_ddv_reversal_break"
        )
    if "flowlet_ddv_reversal_margin_s" in root:
        merged["flowlet_ddv_reversal_margin_s"] = _number(
            root["flowlet_ddv_reversal_margin_s"],
            "flowlet_ddv_reversal_margin_s",
            minimum=0.0,
        )
    if model["observation"] == "edge_tree" or _DEAD_END_DEFAULTS.keys() & root.keys():
        for key, default in _DEAD_END_DEFAULTS.items():
            capacity = key == "dead_end_crankback_capacity"
            merged[key] = _number(root.get(key, default), key, integer=capacity,
                                  minimum=1 if capacity else 0)
    if model["observation"] == "edge_tree":
        edge_tree_routing = merged["routing"] == "learned" or (
            merged["routing"] == "hybrid_table_dql"
            and learning["mode"] == "frozen"
        )
        if not edge_tree_routing or model["scope"] != "shared":
            raise ConfigError(
                "edge_tree requires routing=learned (or frozen hybrid_table_dql) "
                "and shared scope"
            )
        if learning["mode"] == "train" and merged["granularity"] != "packet":
            raise ConfigError("edge_tree training requires packet decisions")
        model["edge_horizon_features"] = _boolean(
            model.get("edge_horizon_features", False), "learning.model.edge_horizon_features"
        )
        learning["certified_hop_feasibility_mask"] = _boolean(
            learning.get("certified_hop_feasibility_mask", False),
            "learning.certified_hop_feasibility_mask",
        )
        model["edge_two_hop"] = _boolean(
            model.get("edge_two_hop", False), "learning.model.edge_two_hop"
        )
        model["edge_use_slack_and_slope"] = _boolean(
            model.get("edge_use_slack_and_slope", False),
            "learning.model.edge_use_slack_and_slope",
        )
        model["edge_sibling_context"] = _boolean(
            model.get("edge_sibling_context", False),
            "learning.model.edge_sibling_context",
        )
        mode = _choice(model.get("edge_sibling_mode", "mean" if model["edge_sibling_context"]
                                 else "none"), "learning.model.edge_sibling_mode",
                       ("none", "mean", "best", "phys"))
        model["edge_sibling_mode"] = mode
        model["edge_sibling_context"] = mode == "mean"
        if mode in ("best", "phys"):
            model["edge_use_slack_and_slope"] = True
        model["edge_prior_gating"] = _boolean(
            model.get("edge_prior_gating", False), "learning.model.edge_prior_gating"
        )
        if model["edge_two_hop"] and merged["control"]["vis_k"] != 2:
            raise ConfigError("edge_two_hop requires control.vis_k=2")
        alpha = _number(model.get("edge_kl_alpha", 0.0),
                        "learning.model.edge_kl_alpha", minimum=0.0, maximum=10.0)
        if 0.0 < alpha < 0.001:
            raise ConfigError("edge_kl_alpha must be zero or at least 0.001")
        model["edge_kl_alpha"] = alpha
        model["edge_prior_floor"] = _number(
            model.get("edge_prior_floor", 0.05), "learning.model.edge_prior_floor",
            minimum=0.000001, maximum=1.0,
        )
        for field, default in _EDGE_LEARNING_DEFAULTS.items():
            norm = field == "edge_switch_detour_norm_s"
            learning[field] = _number(
                learning.get(field, default), f"learning.{field}", minimum=0.0,
                maximum=None if norm else 10.0, strict_minimum=norm
            )
        if "edge_recent_hops" in learning:
            learning["edge_recent_hops"] = _number(learning["edge_recent_hops"],
                "learning.edge_recent_hops", integer=True, minimum=0, maximum=8)
        if "edge_pbrs_weight" in learning:
            learning["edge_pbrs_weight"] = _number(learning["edge_pbrs_weight"],
                "learning.edge_pbrs_weight", minimum=0., maximum=10.)
        if "edge_delta_q" in learning:
            learning["edge_delta_q"] = _boolean(learning["edge_delta_q"], "learning.edge_delta_q")
        learning["edge_kl_diagnostics"] = _boolean(
            learning.get("edge_kl_diagnostics", False), "learning.edge_kl_diagnostics"
        )
        learning["edge_outage_aware_reward"] = _boolean(
            learning.get("edge_outage_aware_reward", False),
            "learning.edge_outage_aware_reward",
        )
        learning["edge_clean_reward"] = _boolean(
            learning.get("edge_clean_reward", False),
            "learning.edge_clean_reward",
        )
        learning["edge_mask_broken_prev_action"] = _boolean(
            learning.get("edge_mask_broken_prev_action", False),
            "learning.edge_mask_broken_prev_action",
        )
        if learning["edge_kl_diagnostics"] and (alpha == 0.0 or learning["mode"] != "frozen"):
            raise ConfigError("edge_kl_diagnostics requires frozen mode with positive edge_kl_alpha")
    elif ("certified_hop_feasibility_mask" in learning or
          _EDGE_MODEL_DEFAULTS.keys() & model.keys() or
          _EDGE_LEARNING_DEFAULTS.keys() & learning.keys() or
          {"edge_kl_diagnostics", "edge_recent_hops", "edge_pbrs_weight", "edge_delta_q",
           "edge_outage_aware_reward", "edge_clean_reward", "edge_mask_broken_prev_action"} & learning.keys()):
        raise ConfigError("edge-tree parameters require learning.model.observation=edge_tree")
    if model.get("edge_distributional_bins", 0) > 0:
        if float(model.get("edge_kl_alpha", 0.0)) != 0.0:
            raise ConfigError(
                "learning.model.edge_distributional_bins requires "
                "learning.model.edge_kl_alpha=0"
            )
    if merged["routing"] == "primal_cvar" or (
        merged["routing"] == "hybrid_table_dql" and model["policy_mode"] == "stochastic_logits"
    ):
        for key in ("survival_kappa_per_s", "externality_price_per_s"):
            if learning[key] > 0.0:
                raise ConfigError(f"learning.{key} is unsupported by PrimalCVaRTrainer")
    if learning["survival_kappa_per_s"] > 0.0:
        if reward["kind"] != "delivery_prob":
            raise ConfigError(
                "learning.survival_kappa_per_s requires learning.reward.kind=delivery_prob"
            )
        if float(model.get("edge_kl_alpha", 0.0)) != 0.0:
            raise ConfigError(
                "learning.survival_kappa_per_s requires learning.model.edge_kl_alpha=0"
            )
    if merged["routing"] == "residual_bp" and learning["residual_beta"] <= 0.0:
        raise ConfigError("routing=residual_bp requires learning.residual_beta > 0")
    if routing_params["hybrid_residual_prior"] and (
        merged["routing"] != "hybrid_table_dql"
        or model["policy_mode"] != "q_greedy"
        or learning["residual_beta"] <= 0.0
    ):
        raise ConfigError("hybrid_residual_prior requires q_greedy Hybrid and residual_beta > 0")
    if merged["routing"] in ("ti_lfa_srdt", "dtdr") and "granularity" not in root:
        merged["granularity"] = "flowlet"
    if merged["routing"] == "flowlet_ecmp" and merged["granularity"] != "flowlet":
        # A zero gap explicitly requests singleton flowlets on the packet compute wall.
        if merged["flowlet_gap_s"] != 0 or merged["proc_delay_s"] <= 0:
            raise ConfigError("routing=flowlet_ecmp requires granularity=flowlet "
                              "or packet processing with zero gap and positive processing delay")
    if merged["routing"] == "llb" and control["enabled"]:
        raise ConfigError("routing=llb requires control.enabled=false")
    if merged["routing"] == "wide_corridor":
        if "max_hops" not in root:
            merged["max_hops"] = 64
        merged["corridor"] = _validate_corridor(root.get("corridor", {}), merged)
        if control.get("corridor_geo_v3"):
            corridor = merged["corridor"]
            if corridor["policy"] != "learned" or not corridor.get("actor_v2", True):
                raise ConfigError("control.corridor_geo_v3 requires learned actor_v2")
            corridor["actor_v2"] = True
        if control["enabled"]:
            control["enable_ddv"] = True
            control["ddv_local_queue_from_adv"] = True
            control["canonical_peer_order"] = True
    elif "corridor" in root:
        raise ConfigError("corridor options require routing=wide_corridor")
    _validate_edge_contract(merged)
    return merged


def _validate_edge_contract(config):
    learning = config["learning"]
    model = learning["model"]
    terminal = model.get("edge_terminal", False)
    v2 = model.get("edge_schema") == "edge_tree_v2"
    barrier = learning.get("edge_round_replay", False)
    if (learning.get("edge_capacity_price") or learning.get("edge_flow_marks")) and not terminal:
        raise ConfigError("edge_capacity_price and edge_flow_marks require edge_terminal")
    if terminal:
        incompatible = ("edge_aux_weight", "edge_pbrs_weight", "edge_switch_penalty",
                        "edge_switch_detour_weight", "externality_price_per_s",
                        "survival_kappa_per_s", "sdsrl_overtaking_weight")
        if (not v2 or model.get("edge_distributional_bins") or model.get("edge_kl_alpha")
                or model.get("edge_prior_gating") or any(learning.get(k) for k in incompatible)
                or learning.get("sdsrl_overtaking_gate", "none") != "none"):
            raise ConfigError("edge_terminal requires v2 without legacy objectives or gates")
    if not (v2 or barrier):
        return
    control = config["control"]
    if (config["routing"] != "learned" or config["granularity"] != "packet"
            or model["observation"] != "edge_tree" or model["scope"] != "shared"
            or model["policy_mode"] != "q_greedy" or config["links"]["isl"]["constant_bps"] <= 0
            or (not terminal and model.get("edge_distributional_bins") != 16)
            or learning["mode"] != ("train" if barrier else "frozen")
            or not (control["enabled"] and control["enable_ddv"] and control["rl_use_causal_queue_pred"])
            or control["local_telemetry_mode"] != "snapshot" or control["vis_k"] != 2
            or control["trigger"] != "periodic" or control["ddv_beta_q"] != (4 if v2 else 2)):
        raise ConfigError("round replay and v2 require matched causal packet routing and train-only barrier")
    if v2 and (learning.get("edge_recent_hops") != 8 or not model["edge_horizon_features"]
               or not learning.get("certified_hop_feasibility_mask")):
        raise ConfigError("v2 requires eight previous satellites and certified horizon features")
    if barrier:
        required = dict(replay_capacity_per_agent=65536, replay_retention_mode="unbiased_equal_prob",
                        replay_strata=4, replay_stratum_eviction="reservoir",
                        replay_stratum_sampling="balanced", replay_insert_stride=1,
                        replay_retention_prob=1, batch_size=256, epsilon_start=.02,
                        epsilon_end=.02, grad_clip_norm=1)
        if (any(learning.get(k, LEARNING_OPT_IN_DEFAULTS.get(k)) != v for k, v in required.items())
                or learning.get("epsilon_continuous", False)
                or (config["warmup_s"], config["duration_s"]) not in ((0, 2), (2, 20))):
            raise ConfigError("invalid round replay capacity, training budget or collection window")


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


def _new_bound(
    module: Any,
    class_name: str,
    values: Mapping[str, Any],
    optional_keys: frozenset[str] = frozenset(),
) -> Any:
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ConfigError(f"_leo_core is missing required class {class_name}")
    try:
        instance = cls()
    except (TypeError, ValueError, AttributeError) as exc:
        raise ConfigError(f"cannot construct _leo_core.{class_name}: {exc}") from exc
    for key, value in values.items():
        if not hasattr(instance, key):
            if key in optional_keys:
                continue
            raise ConfigError(
                f"_leo_core.{class_name} is missing required attribute {key!r}"
            )
        try:
            setattr(instance, key, value)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ConfigError(
                f"cannot set _leo_core.{class_name}.{key}: {exc}"
            ) from exc
    return instance


def bind_config(value: Mapping[str, Any] | BoundConfig) -> BoundConfig:
    """Validate a mapping and construct actual native configuration objects."""

    if isinstance(value, BoundConfig):
        return value
    normalized = validate_config(value)
    module = _binding_module()
    orbit_optional_keys: set[str] = set()
    if (
        normalized["orbit"]["isl_pat_acquisition_s"]
        == _DEFAULTS["orbit"]["isl_pat_acquisition_s"]
    ):
        orbit_optional_keys.add("isl_pat_acquisition_s")
    if normalized["orbit"].get("min_isl_clearance_km", 0.0) == 0.0:
        orbit_optional_keys.add("min_isl_clearance_km")
    orbit = _new_bound(module, "OrbitConfig", {
        **normalized["orbit"],
        "walker": _enum(module, "Walker", normalized["orbit"]["walker"]),
        "topology_kind": _enum(
            module, "TopologyKind", normalized["orbit"]["topology_kind"]
        ),
    }, optional_keys=frozenset(orbit_optional_keys))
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
                    "drop_policy": _enum(module, "DropPolicy", link["drop_policy"]),
                    "ecn_threshold_bits": link["ecn_threshold_bits"],
                },
            )
        )
    access_values = dict(normalized["access"])
    access_optional_keys: set[str] = set()
    if "flow_ingress_mode" in access_values:
        access_values["flow_ingress_mode"] = _enum(
            module,
            "FlowIngressMode",
            access_values["flow_ingress_mode"],
        )
    else:
        access_optional_keys.update(("flow_ingress_mode", "max_ingress_beams"))
    gateway = access_values.pop("shared_gateway", None)
    if gateway is not None:
        gateway_link = _new_bound(module, "LinkConfig", {
            "constant_bps": gateway["rate_bps"],
            "buffer_bits": gateway["buffer_bits"],
        })
        access_values["shared_gateway"] = _new_bound(module, "SharedGatewayConfig", {
            "destination_cells": gateway["destination_cells"],
            "link": gateway_link,
        })
    _BRACE_OPT_KEYS = (
        "brace_period_s",
        "brace_a1",
        "brace_a2",
        "brace_chi1",
        "brace_chi2",
        "brace_epsilon",
        "brace_max_detour_hops",
    )
    _ELB_OPT_KEYS = (
        "elb_warning",
        "elb_busy",
        "elb_reduction",
        "elb_hysteresis",
        "elb_recovery_reduction",
    )
    optional_sim_keys: set[str] = set()
    if normalized["brace_sampling_mode"] == _DEFAULTS["brace_sampling_mode"]:
        optional_sim_keys.add("brace_sampling_mode")
    if normalized["brace_freeze_slow_weights"] == _DEFAULTS[
        "brace_freeze_slow_weights"
    ]:
        optional_sim_keys.add("brace_freeze_slow_weights")
    if normalized["elb_hysteresis"] == _DEFAULTS["elb_hysteresis"]:
        optional_sim_keys.add("elb_hysteresis")
    if normalized["diag_track_packet_revisit"] == _DEFAULTS[
        "diag_track_packet_revisit"
    ]:
        optional_sim_keys.add("diag_track_packet_revisit")
    if normalized["tabu_history_mode"] == _DEFAULTS["tabu_history_mode"]:
        optional_sim_keys.add("tabu_history_mode")
    if normalized["brace_history_len"] == _DEFAULTS["brace_history_len"]:
        optional_sim_keys.add("brace_history_len")
    if normalized["elb_recovery_reduction"] == _DEFAULTS[
        "elb_recovery_reduction"
    ]:
        optional_sim_keys.add("elb_recovery_reduction")
    if normalized["routing"] not in ("brace_control", "elb_periodic_control", "brace_oracle"):
        for _k in _BRACE_OPT_KEYS:
            if normalized[_k] == _DEFAULTS[_k]:
                optional_sim_keys.add(_k)
    if normalized["routing"] != "elb_transition_control":
        for _k in _ELB_OPT_KEYS:
            if normalized[_k] == _DEFAULTS[_k]:
                optional_sim_keys.add(_k)
    control_bind_values = {
        **normalized["control"],
        "trigger": _enum(module, "ControlTrigger", normalized["control"]["trigger"]),
        **(
            {
                "local_telemetry_mode": _enum(
                    module,
                    "LocalTelemetryMode",
                    normalized["control"]["local_telemetry_mode"],
                )
            }
            if hasattr(module, "LocalTelemetryMode")
            or normalized["control"]["local_telemetry_mode"]
            != _DEFAULTS["control"]["local_telemetry_mode"]
            else {}
        ),
    }
    if hasattr(module, "BraceSamplingMode"):
        brace_sampling_mode_value = _enum(
            module, "BraceSamplingMode", normalized["brace_sampling_mode"]
        )
    elif normalized["brace_sampling_mode"] != _DEFAULTS["brace_sampling_mode"]:
        raise ConfigError("_leo_core is missing required enum BraceSamplingMode")
    else:
        brace_sampling_mode_value = normalized["brace_sampling_mode"]
    if hasattr(module, "TabuHistoryMode"):
        tabu_history_mode_value = _enum(
            module, "TabuHistoryMode", normalized["tabu_history_mode"]
        )
    elif normalized["tabu_history_mode"] != _DEFAULTS["tabu_history_mode"]:
        raise ConfigError("_leo_core is missing required enum TabuHistoryMode")
    else:
        tabu_history_mode_value = normalized["tabu_history_mode"]
    control_optional_keys: set[str] = set()
    for _ck in ("extra_aoi_lag_per_hop", "canonical_peer_order",
                "ddv_local_queue_from_adv", "local_telemetry_mode",
                "rl_use_causal_queue_pred"):
        if normalized["control"][_ck] == _DEFAULTS["control"][_ck]:
            control_optional_keys.add(_ck)
    if "advertise_visible_egress" not in normalized["control"]:
        control_optional_keys.add("advertise_visible_egress")
    routing_params_optional_keys: set[str] = set()
    if not normalized["routing_params"]["skylink_snapshot_feedback"]:
        routing_params_optional_keys.add("skylink_snapshot_feedback")
    if normalized["routing"] != "ddv_selective_escape":
        for _rk in (
            "p04_revisit_penalty_s",
            "p04_revisit_window",
            "p04_stagnation_grace",
            "p04_stagnation_step_s",
            "p04_stagnation_cap_s",
            "p04_congestion_gate_occ",
            "p04_emergency_margin_hops",
            "p04_flow_hysteresis_s",
            "p04_flow_break_occ",
            "p04_flow_idle_s",
            *_P04_V2_FLAGS,
        ):
            if normalized["routing_params"][_rk] == _DEFAULTS["routing_params"][_rk]:
                routing_params_optional_keys.add(_rk)
    corridor_config = None
    if "corridor" in normalized:
        options = dict(normalized["corridor"])
        if options["policy"].startswith("C0"):
            options["policy"] = "C0"
        options["schedule"] = [_new_bound(module, "CorridorSchedule", row)
                               for row in options["schedule"]]
        corridor_config = _new_bound(module, "CorridorConfig", options)
    sim_config = _new_bound(
        module,
        "SimConfig",
        {
            "orbit": orbit,
            "links": links,
            "access": _new_bound(
                module,
                "AccessConfig",
                access_values,
                optional_keys=frozenset(access_optional_keys),
            ),
            "control": _new_bound(
                module,
                "ControlConfig",
                control_bind_values,
                optional_keys=frozenset(control_optional_keys),
            ),
            "duration_s": normalized["duration_s"],
            "seed": normalized["seed"],
            "max_hops": normalized["max_hops"],
            "max_pending_events": normalized["max_pending_events"],
            "max_processed_events": normalized["max_processed_events"],
            "packet_pool_capacity": normalized["packet_pool_capacity"],
            "tie_break": _enum(module, "TieBreak", normalized["tie_break"]),
            "granularity": _enum(module, "DecisionGranularity", normalized["granularity"]),
            **{key: normalized[key] for key in _DEAD_END_DEFAULTS if key in normalized},
            "flowlet_gap_s": normalized["flowlet_gap_s"],
            "flowlet_max_age_s": normalized["flowlet_max_age_s"],
            "flowlet_congestion_break_ratio": normalized["flowlet_congestion_break_ratio"],
            "flowlet_break_cooldown_s": normalized["flowlet_break_cooldown_s"],
            "tabu_history_len": normalized["tabu_history_len"],
            "tabu_history_mode": tabu_history_mode_value,
            "brace_history_len": normalized["brace_history_len"],
            "diag_track_packet_revisit":
                normalized["diag_track_packet_revisit"],
            "flowlet_asymmetric_hysteresis":
                normalized["flowlet_asymmetric_hysteresis"],
            **({"flowlet_ddv_reversal_break": normalized["flowlet_ddv_reversal_break"]}
               if "flowlet_ddv_reversal_break" in normalized else {}),
            **({"flowlet_ddv_reversal_margin_s": normalized["flowlet_ddv_reversal_margin_s"]}
               if "flowlet_ddv_reversal_margin_s" in normalized else {}),
            "flowlet_detour_break_occ": normalized["flowlet_detour_break_occ"],
            "flowlet_slope_break_occ": normalized["flowlet_slope_break_occ"],
            "flowlet_slope_break_thresh": normalized["flowlet_slope_break_thresh"],
            "flowlet_detour_cooldown_s": normalized["flowlet_detour_cooldown_s"],
            "proc_delay_s": normalized["proc_delay_s"],
            "proc_jitter_max_scale": normalized["proc_jitter_max_scale"],
            "warmup_s": normalized["warmup_s"],
            "filtered_fraction": normalized["filtered_fraction"],
            "cvar_alpha": normalized["cvar_alpha"],
            "dbpr_rect_box": normalized["dbpr_rect_box"],
            "dbpr_progress_bits_per_km": normalized["dbpr_progress_bits_per_km"],
            "brace_kappa": normalized["brace_kappa"],
            "brace_period_s": normalized["brace_period_s"],
            "brace_a1": normalized["brace_a1"],
            "brace_a2": normalized["brace_a2"],
            "brace_chi1": normalized["brace_chi1"],
            "brace_chi2": normalized["brace_chi2"],
            "brace_epsilon": normalized["brace_epsilon"],
            "brace_max_detour_hops": normalized["brace_max_detour_hops"],
            "brace_sampling_mode": brace_sampling_mode_value,
            "brace_freeze_slow_weights":
                normalized["brace_freeze_slow_weights"],
            "elb_warning": normalized["elb_warning"],
            "elb_busy": normalized["elb_busy"],
            "elb_reduction": normalized["elb_reduction"],
            "elb_hysteresis": normalized["elb_hysteresis"],
            "elb_recovery_reduction": normalized["elb_recovery_reduction"],
            "routing_params": _new_bound(
                module,
                "RoutingParams",
                normalized["routing_params"],
                optional_keys=frozenset(routing_params_optional_keys),
            ),
        },
        optional_keys=frozenset(optional_sim_keys),
    )
    model_data = normalized["learning"]["model"]
    model_values = {
        key: value for key, value in model_data.items() if key != "policy_mode"
    }
    model_values.update(
        {
            "observation": _enum(module, "ObservationKind", model_data["observation"]),
            "scope": _enum(module, "AgentScope", model_data["scope"]),
        }
    )
    # PolicyMode is a V2 native enum, including its q_greedy default.  Require the
    # typed member explicitly instead of relying on an old default-only binding.
    model_values["policy_mode"] = _enum(
        module, "PolicyMode", model_data["policy_mode"]
    )
    optional_model_keys: set[str] = set()
    if not model_data.get("edge_horizon_features"):
        optional_model_keys.add("edge_horizon_features")
    model = _new_bound(
        module, "ModelConfig", model_values, optional_keys=frozenset(optional_model_keys)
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
        if key not in (
            "model",
            "reward",
            "primal",
            "target_update_interval",
            "target_sync_mode",
            "polyak_tau",
            "grad_clip_norm",
            "epsilon_continuous",
        )
    }
    optional_learning_keys: set[str] = set()
    if learning_data["gamma"] == 0.99:
        optional_learning_keys.add("gamma")
    if not learning_data.get("certified_hop_feasibility_mask"):
        optional_learning_keys.add("certified_hop_feasibility_mask")
    for _lk in (
        "cost_include_propagation",
        "force_direct_delivery",
        "survival_kappa_per_s",
        "replay_insert_stride",
        "externality_price_per_s",
        "externality_horizon_s",
    ):
        if learning_data[_lk] == _DEFAULTS["learning"][_lk]:
            optional_learning_keys.add(_lk)
    learning_config = _new_bound(
        module,
        "LearningConfig",
        {
            **learning_data,
            "model": model,
            "reward": reward,
            "mode": _enum(module, "LearningMode", learning_data["mode"]),
        },
        optional_keys=frozenset(optional_learning_keys),
    )
    # Preserve the requested spelling in normalized configs and receipt hashes.
    native_routing = normalized["routing"]
    if native_routing == "orbital_discounted_ucb":
        native_routing = "skylink_mab"
    routing_kind = _enum(module, "RoutingKind", native_routing)
    return BoundConfig(sim_config, routing_kind, learning_config, normalized, corridor_config)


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
    return bind_config(raw) if bind else validate_config(raw)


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
) -> Any:
    """Validate Python arrival rows and construct native PacketArrival rows."""

    module = _binding_module() if core is None else core
    packet_arrival = getattr(module, "PacketArrival", None)
    if packet_arrival is None:
        raise ConfigError("_leo_core is missing required class PacketArrival")
    packet_trace = getattr(module, "PacketTrace", None)
    if (
        packet_trace is not None
        and callable(getattr(packet_trace, "from_python", None))
        and isinstance(arrivals, (list, tuple))
        and type(cell_count) is int
        and cell_count >= 0
    ):
        try:
            return packet_trace.from_python(arrivals, cell_count)
        except (TypeError, ValueError):
            # Fall through to the row-by-row Python validator so custom
            # mapping/sequence types and malformed rows produce identical
            # ConfigError diagnostics.
            pass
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
