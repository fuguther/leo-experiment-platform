"""Strict, versioned YAML configuration for leo_sim V2.

Resolution order: built-in defaults -> named profile -> user file -> explicit
overrides. The result is a single canonical object with a SHA256 identity.
Unknown fields and invalid combinations are rejected (fail closed).
No environment-variable bridge exists in this package.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any, Mapping

import yaml

from . import link_budget
from .queue_risk import RISK_OBJECTIVES, normalize_risk_objective

CONFIG_SCHEMA_VERSION = "leo-sim-config/v1"
TRACE_IDENTITY_VERSION_V1 = "leo-sim-trace-identity/v1"
TRACE_IDENTITY_VERSION_V2 = "leo-sim-trace-identity/v2"
TRACE_IDENTITY_VERSION = "leo-sim-trace-identity/v3"


class ConfigError(ValueError):
    """Raised for any configuration validation failure."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects ambiguous duplicate mapping keys."""


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping", node.start_mark,
                "found an unhashable mapping key", key_node.start_mark) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping", node.start_mark,
                f"found duplicate key {key!r}", key_node.start_mark)
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping)

# YAML 1.1 (which PyYAML implements) only recognises a float exponent when the
# mantissa carries a decimal point, so the JSON form "1e-06" -- which is exactly
# what json.dumps emits for the small default time_alignment.query_delay_s --
# round-trips as a STRING.  A compiled config written as JSON and re-read as
# YAML would then be rejected as a type error.  Accept the JSON exponent form as
# a float too; the mantissa must still be numeric, so ordinary words are
# unaffected.
_JSON_EXP_FLOAT = re.compile(
    r"^[-+]?(?:[0-9][0-9_]*|\.[0-9_]+|[0-9][0-9_]*\.[0-9_]*)[eE][-+]?[0-9]+$")
_UniqueKeyLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float", _JSON_EXP_FLOAT,
    list("-+0123456789."))


# Allowed fields per top-level group. Anything else is rejected.
SCHEMA: dict[str, dict[str, type | tuple[type, ...]]] = {
    "scenario": {
        "name": str,
        "duration_s": (int, float),
        "time_step_s": (int, float),
        "num_satellites": int,
        "num_planes": int,
        "altitude_km": (int, float),
        "inclination_deg": (int, float),
        "min_elevation_deg": (int, float),
        "seed": int,
        "geometry_epoch_s": (int, float),
    },
    "endpoints": {
        "grid_deg": (int, float),
        "aggregation_deg": (int, float),
        "region_lat_bounds_deg": (list, type(None)),
        "region_lon_bounds_deg": (list, type(None)),
        "sites": list,  # list of {name, lat, lon, demand_weight}
        # Explicit opt-in for deterministic endpoint selection from the
        # repository M-Lab measurement snapshot. Existing named-site
        # profiles remain byte-compatible when this is false.
        "mlab_auto": bool,
        "mlab_max_sites": int,
    },
    "demand": {
        "mode": str,  # uniform|gravity|hotspot|burst|diurnal|csv|mlab
        "offered_mbps": (int, float),
        "emission_start_s": (int, float),
        "emission_end_s": (int, float, type(None)),
        "packet_bits": int,
        # Research/evaluation D never implies physical packet expiry; only
        # deadline_s is the native hard TTL.
        "research_deadline_s": (int, float, type(None)),
        "deadline_s": (int, float, type(None)),
        "csv_path": (str, type(None)),
        "population_path": (str, type(None)),
        "source_population_exponent": (int, float),
        "destination_population_exponent": (int, float),
        "gravity_alpha": (int, float),
        "gravity_d_floor_km": (int, float),
        "hotspot_fraction": (int, float),
        "hotspot_concentration": (int, float),
        "burst_start_s": (int, float, type(None)),
        "burst_duration_s": (int, float, type(None)),
        "burst_multiplier": (int, float),
        "diurnal_amplitude": (int, float),
        "diurnal_phase_h": (int, float),
        # Global populated-land direct-access scene (frozen in Task 1):
        "temporal_model": str,  # constant | local_diurnal_cosine
        "utc_start_hour": (int, float),
        "population_destination_sampler": str,  # scan | alias_rejection
        "destination_rejection_max_draws": int,
        "nested_master_offered_mbps": (int, float, type(None)),
        # Optional bounded transaction retry.  Deliberately absent from
        # DEFAULT_CONFIG so existing profiles retain their exact config SHA.
        "retry": dict,
    },
    "access": {
        "unavailable_policy": str,  # reject | queue
        "slots_per_satellite": int,  # K
        "uplink_rate_mbps": (int, float),
        "downlink_rate_mbps": (int, float),
        "uplink_queue_bits": int,
        "downlink_queue_bits": int,
        "drr_quantum_bits": int,
        "association": str,  # bbm | mbb
        "hysteresis_deg": (int, float),  # elevation-angle margin, degrees
        "min_dwell_s": (int, float),
        "acquisition_delay_s": (int, float),
        "retiring_link_limit": int,
        "retirement_deadline_s": (int, float),
        "dual_connect": bool,
        "slot_lease_s": (int, float),  # max hold time under contention
        "idle_release_s": (int, float),  # idle hold before releasing to waiters
        "holding_queue_bits": int,  # per-satellite re-decision holding area
    },
    "links": {
        "rate_model": str,  # constant|mcs (legacy distance-dependent MCS rates)
        "mcs_table": str,   # legacy-dvbs2x (the only supported table)
        "rf_isl": dict,     # legacy markovianMatchingTwo ISL RF params
        "rf_uplink": dict,  # legacy Gateway.gs2ngeo (ground -> satellite)
        "rf_downlink": dict,  # legacy Satellite.ngeo2gt (satellite -> ground)
        "isl_rate_mbps": (int, float),
        "isl_queue_bits": int,
        "scheduled_isl_outages": list,
        "isl_dirs": list,  # subset of ["N","S","E","W"]
        "max_isl_km": (int, float),
        "geometry_loss": bool,
        "ge_enabled": bool,
        "ge_gsl": dict,  # {mean_good_s, mean_bad_s} continuous-time, abstract defaults
        "ge_isl": dict,
    },
    "topology": {
        "recompute_interval_s": (int, float, type(None)),
        "matching": str,  # markovian (legacy greedy shortest-edge matching)
    },
    "control_plane": {
        "enabled": bool,
        "vis_k": int,  # the single propagation-limit contract (actual ISL hops)
        "ttl_s": (int, float),
        "advertise_interval_s": (int, float),
        "packet_bits": int,
        "advertisement_protocol_version": int,
        "priority": str,  # nonpreemptive_priority (only supported mode)
        # CONTROL-INIT (optional): emit one extra report per satellite at this
        # instant, on its OWN schedule, without shifting the periodic grid.
        # Real control packets on real links, wire cost included.
        "initial_sync_burst_s": (int, float),
        # EVENT-ADVERT (deployable alternative): a satellite reports when its
        # own serving set changes, rate limited by the declared minimum
        # interval, with changes inside the window merged into the next
        # allowed report.
        "event_advert_enabled": bool,
        "event_advert_min_interval_s": (int, float),
    },
    "routing": {
        "policy": str,  # hop|delay|capacity|oracle|info_queue|info_physical|known_serving
        "max_hops": int,  # data-packet loop cap
        # Optional open-loop public ephemeris, never a live association query.
        "ephemeris_egress_fallback": bool,
        "local_forward_adapter": dict,
        # STAGED-POLICY (optional): the configured policy runs until
        # staged_policy_at_s, then the effective policy becomes staged_policy.
        # Two runs that differ only in staged_policy share an identical prefix,
        # which is what removes inherited queue history from the contrast.
        "staged_policy": str,
        "staged_policy_at_s": (int, float),
        # RESTRICTED-ROUTING DIAGNOSTIC (default False = historical routing).
        # When true, only the candidate directions that achieve the minimum
        # remaining hop count to a node this satellite has actually been told
        # serves the destination are admitted, BEFORE the time-alignment arm
        # scores them.  Unknown distances never become a number: if any
        # candidate's distance is unknown the restriction is not applied.
        "min_remaining_hop_only": bool,
        "learning_enabled": bool,
        "contract": str,  # C1|C3|C4|C5|C6|C7 (observation contracts)
    },
    "learning": {
        "algorithm": str,  # ddqn | none
        "mode": str,  # train | eval
        "seed": (int, type(None)),  # train/eval RNG seed; None -> scenario.seed
        "obs_hops": (int, type(None)),  # observation aggregation hops; None -> control_plane.vis_k
        "checkpoint_path": (str, type(None)),
        "checkpoint_sha256": (str, type(None)),
        "checkpoint_metadata_sha256": (str, type(None)),
        # A1: read the checkpoint with the INFERENCE-ONLY reader
        # (leo_sim.inference) instead of constructing a training learner.
        # A fixed-inference run has no replay buffer and no update path, so it
        # may run under the frozen observation mode a learner may not.
        "fixed_inference": bool,
        # Exact training continuation bundle.  This is distinct from an
        # eval-only model checkpoint: it binds replay, optimizer/target state,
        # counters and RNG state to the same training contract.
        "resume_path": (str, type(None)),
        "resume_sha256": (str, type(None)),
        "gamma": (int, float),
        "lr": (int, float),
        "batch_size": int,
        "replay_size": int,
        "target_update_interval": int,
        "reward": str,  # legacy queue | deadline_loss_v1
        "reward_w1": (int, float),  # M1 queue reward weight (legacy w1=20)
        "reward_beta": (int, float),  # M1 decay rate s^-1 (legacy _M1_BETA=200)
        "forward_step_penalty": (int, float),  # non-positive hop cost; must dominate reward_w1
        "arrive_reward": (int, float),  # terminal delivery reward (legacy 50)
        "qlearning_alpha": (int, float),  # tabular Q update rate (legacy 0.25)
        "epsilon_start": (int, float),
        "epsilon_end": (int, float),
        "epsilon_decay_s": (int, float),
        # DDQN-only: tf.function-compiled train step vs eager fallback. It
        # lives in the resolved config (and therefore the config SHA) because
        # it selects between two training execution paths; no environment
        # variable may steer it.
        "fast_train": bool,
        "train_every_steps": int,
        "warmup_steps": int,
        "agent_scope": str,
        "clip_norm": (int, float, type(None)),
        "include_last_hop": bool,
        "pigou_variant": str,
        "pigou_telemetry_sat": (int, type(None)),
        # Four-routing candidate plugin settings.  Defaults are fixed here so
        # the native config identity includes every model/ablation choice.
        "candidate_variant": str,
        "candidate_gate_threshold": (int, float),
        "candidate_externality_coef": (int, float),
        "candidate_tau_tail_ms": (int, float),
        "candidate_aux_weight": (int, float),
        "candidate_team_advantage_weight": (int, float),
        "candidate_team_queue_weight": (int, float),
        "candidate_team_drop_weight": (int, float),
        "candidate_team_control_weight": (int, float),
        "candidate_team_tail_weight": (int, float),
        "candidate_team_loss_weight": (int, float),
        "candidate_team_good_weight": (int, float),
        "candidate_certified_no_removal": bool,
        "candidate_detach_ext_grad": bool,
        "candidate_source_faithful": bool,
        "candidate_fixed_variant": bool,
        "candidate_c1_overflow_coefficient": (int, float),
        "candidate_c1_saturation_threshold": (int, float),
        "candidate_c1_workload_upper_bound": (int, float),
        "candidate_c1_load_ratio": (int, float, type(None)),
        "candidate_c2_tail_mode": str,
        "candidate_c2_tail_alpha": (int, float),
        "candidate_c2_tail_step_ms": (int, float),
        "candidate_c2_tail_min_ms": (int, float),
        "candidate_c2_tail_max_ms": (int, float),
        "candidate_c2_failure_constraint": (int, float, type(None)),
        "candidate_c2_dual_cadence_rollouts": int,
        "candidate_c2_dual_step": (int, float),
        "candidate_c2_dual_max": (int, float),
        "candidate_c2_ipa_mode": str,
        "candidate_c2_dual_application": str,
        "candidate_c2_ppo_epochs": int,
        "candidate_c2_failure_penalty_ms": (int, float),
        "candidate_c2_advantage_alpha": (int, float),
        "candidate_missing_team_state_policy": str,
        "candidate_pair_phase": str,
        "candidate_pair_predictor_path": str,
        "candidate_pair_predictor_sha256": str,
        "candidate_pair_predictor_export_path": str,
        "candidate_gate_mode": str,
        "candidate_control_mode": str,
        "candidate_shared_state": bool,
        "candidate_lambda_e": (int, float),
        "candidate_uncertainty": bool,
        "candidate_externality": bool,
        "candidate_label_max": int,
        "candidate_label_horizon_ms": (int, float),
        "candidate_age_target_ms": (int, float, type(None)),
        "candidate_age_band_ms": (int, float),
        "candidate_age_fallback": str,
        # Optional queue-only history for the PRIMAL-shaped queue-risk proxy.
        # These keys are absent by default so historical config hashes remain
        # unchanged unless the study explicitly opts in.
        "queue_observation_source": str,
        "queue_observation_age_ms": (int, float),
        "queue_observation_band_ms": (int, float),
        "queue_observation_fallback": str,
        # Optional so existing config identities remain unchanged when absent.
        "risk_objective": str,
        "cvar_alpha": (int, float),
        "lambda_init": (int, float),
        "dual_max": (int, float),
        "dual_lr": (int, float),
        "dual_constraint": (int, float),
        "dual_update_on_done": bool,
        "risk_loss_weight": (int, float),
        "quantile_huber_delta": (int, float),
        "training_audit_every_steps": int,
    },
    "execution": {
        "max_events": int,
        "max_entities": int,
        "max_packets": int,
        "monitor": bool,
        "dry_run": bool,
        # Physical-capacity measurement samples are diagnostic evidence; a
        # fixed interval makes the denominator explicit and reproducible.
        "available_capacity_interval_s": (int, float, type(None)),
        # T1-COMPUTE-DELAY: how long one routing decision takes to compute, in
        # SIMULATED seconds.  0 keeps the historical instantaneous decision
        # exactly (the decision body then runs synchronously with no yield).
        # Greater than 0 defers the commit, so the body revalidates against
        # the state that exists when the decision actually lands.
        "compute_delay_s": (int, float),
        # Which observation a delayed decision infers on: "refresh" re-reads
        # the state when the computation lands; "frozen" infers on the
        # observation captured at decision start and only re-checks legality
        # at commit time.  Only "frozen" can represent a state that went stale
        # during the computation.
        "decision_observation_mode": str,
        # F2 (node processing / scheduling cost): how long ONE satellite visit
        # occupies the node's receive/process/schedule element, in SIMULATED
        # seconds, before the arriving packet becomes available to the
        # forwarding function.  Deliberately NOT a transmit-time term: it never
        # scales pkt.bits / rate, so it cannot degenerate into the same
        # variable as the PHY bandwidth (F3, links.isl_rate_mbps).  0 keeps the
        # historical instantaneous arrival path exactly.
        "node_process_delay_s": (int, float),
        # T1-COMPUTE-QUEUE: how many routing decisions one satellite can
        # compute CONCURRENTLY.  0 (the default) means the on-board processor
        # is never the binding resource: a deferred decision waits exactly
        # compute_delay_s and nothing else, which is the historical behaviour.
        # A positive value makes the satellite a bounded server pool, so a
        # decision can also WAIT for a free server -- that waiting time is
        # compute-resource contention, and it is recorded separately from the
        # service time so the two cannot be added up into one unattributable
        # number.
        "compute_servers_per_satellite": int,
    },
    # T1-COMPLETE P3.1: state-time semantics and asynchronous schedule
    # updates.  Defaults are OFF so every existing configuration keeps its
    # behaviour; the values below are engineering diagnostic assumptions, not
    # measured satellite parameters.
    "time_alignment": {
        "enabled": bool,
        "arm": str,  # stale | now | common | candidate
        "predictor": str,  # hold_last | bounded_linear
        "history_limit": int,
        "common_rule": str,  # median_eta | mean_eta | fixed_horizon
        "common_horizon_s": (int, float, type(None)),
        "execution_mode": str,  # per_packet|per_flow|precomputed|async_point|async_window
        "per_flow_ttl_s": (int, float),
        "query_delay_s": (int, float),
        # OBSERVATION-AGE INTERVENTION.  Minimum age (seconds) of the SOURCE
        # MEASUREMENT of the same-resource workload the predictor may read:
        # samples with measured_at > t0 - min_observation_age_s are withheld
        # (not modified).  None keeps the historical behaviour.  Resource
        # identity, generation filter, workload definition, scorer, candidate
        # set, control schedule and physical model are unaffected.
        "min_observation_age_s": (int, float, type(None)),
        # STATE-SOURCE INTERVENTION (single factor).  "advertised" keeps the
        # historical behaviour: the target resource work-ahead is the newest
        # advertisement this node ACTUALLY RECEIVED, hence stale by
        # construction.  "ideal_current" replaces ONLY that value source with
        # the kernel own TRUE current state of the SAME resource at the
        # decision instant.  Identity, generation filter, candidate set,
        # scorer, control schedule and physical model are untouched.
        "state_source": str,  # advertised | ideal_current
        # Diagnostics only.  When set, candidate scores are quantised to this
        # many SIGNIFICANT digits before the visible_order tie-break sees them,
        # so mirror-symmetric candidates (whose scores differ only by float
        # accumulation noise) actually tie and the deterministic break becomes
        # reachable.  None = historical sort key, byte for byte.
        "tie_sig_digits": (int, type(None)),
        # ESTIMATOR PARAMETERS, as CONFIG FIELDS.  These were environment
        # variables (T1_OU_TAU_S, T1_QUEUE_WEIGHT) recorded only in the
        # artifact identity, so two runs with the SAME config_sha256 could be
        # different experiments.  Declaring them here puts them inside the
        # resolved config and therefore inside config_sha256.  None keeps the
        # historical value, so an unset profile hashes exactly as before.
        # ou_tau_s     mean-reversion time constant of predictor=ou_shrink
        # queue_weight multiplicative weight on the queue term in the scorer
        "ou_tau_s": (int, float, type(None)),
        "queue_weight": (int, float, type(None)),
    },
    "async_routing": {
        "enabled": bool,
        "update_interval_s": (int, float),
        "valid_window_s": (int, float),
        "install_delay_s": (int, float),
        "window_bins": int,
        "trigger": str,  # periodic (first version)
        "max_pending_per_scope": int,
    },
    "outputs": {
        "out_dir": str,
        "trace_path": (str, type(None)),
        "plotting": bool,
    },
}

VALID_DEMAND_MODES = {
    "uniform", "gravity", "population_gravity", "hotspot", "burst",
    "diurnal", "csv", "mlab",
}
VALID_ASSOCIATION = {"bbm", "mbb"}
VALID_UNAVAILABLE_POLICIES = {"reject", "queue"}
VALID_POLICIES = {
    "hop", "delay", "capacity", "oracle", "ephemeris_delay", "info_queue", "info_physical",
    # Equal-cost information intervention: unit-hop routing, but candidate
    # admission and the path metric use the TRUE current serving set instead
    # of the received advertisement.  Control-plane traffic, decision cadence,
    # scorer and path cost stay identical to "hop", so a difference isolates
    # the effect of stale state rather than of a different deployment policy.
    "hop_known_serving",
    # Same intervention with the serving-set source unified across EVERY
    # consumer (admission, resource map, ETA targets, scoring).  hop_known_serving
    # is the earlier, mixed-source version and is kept only so its published
    # runs keep their identity.
    "known_serving",
}
VALID_CONTRACTS = {
    "neighbor_1hop", "flat_mean", "GAT", "MPNN", "C1", "C3", "PRIMAL",
    "PIGOU_V2", "PA_MSC_DMD_V1", "IPA_PMC_MIRROR_V1",
    "PA_MSC_PAIR_V1", "AETHER_V1",
}
VALID_ALGORITHMS = {
    "none", "ddqn", "qlearning", "primal_cvar", "pigou_online",
    "pa_msc_dmd", "ipa_pmc_mirror", "pa_msc_pair", "aether_rl",
}
VALID_ISL_DIRS = {"N", "S", "E", "W"}
VALID_RATE_MODELS = {"constant", "mcs"}
# T1-COMPUTE-DELAY observation semantics.  "refresh" is the historical
# behaviour (the deferred decision re-reads state when it lands, so staleness
# during the computation cannot exist); "frozen" infers on the observation
# taken at decision start and only checks legality at commit time.
VALID_OBSERVATION_MODES = {"refresh", "frozen"}
VALID_TIME_ARMS = {"stale", "now", "common", "candidate"}
VALID_PREDICTORS = {"hold_last", "bounded_linear", "analytic_drain", "zero", "ou_shrink"}
VALID_COMMON_RULES = {"median_eta", "mean_eta", "fixed_horizon"}
VALID_EXECUTION_MODES = {
    "per_packet", "per_flow", "precomputed", "async_point", "async_window",
}
VALID_ASYNC_TRIGGERS = {"periodic"}
RF_KEYS = {
    "frequency_hz", "bandwidth_hz", "max_ptx_w",
    "antenna_diameter_tx_m", "antenna_diameter_rx_m",
    "pointing_loss_db", "noise_figure_db", "noise_temperature_k",
    "min_rate_bps",
}

DEFAULTS: dict[str, dict[str, Any]] = {
    "scenario": {
        "name": "default",
        "duration_s": 60.0,
        "time_step_s": 0.1,
        "num_satellites": 66,
        "num_planes": 6,
        "altitude_km": 550.0,
        "inclination_deg": 53.0,
        "min_elevation_deg": 25.0,
        "seed": 42,
        "geometry_epoch_s": 0.0,
    },
    "endpoints": {
        "grid_deg": 0.25,
        "aggregation_deg": 1.0,
        "region_lat_bounds_deg": None,
        "region_lon_bounds_deg": None,
        "sites": [],
        "mlab_auto": False,
        # Bound sparse ground-side entities while retaining many measured OD
        # alternatives. Automatic selection is an explicit opt-in below.
        "mlab_max_sites": 64,
    },
    "demand": {
        "mode": "uniform",
        "offered_mbps": 1.0,
        "emission_start_s": 0.0,
        "emission_end_s": None,
        "packet_bits": 8_000_000,
        "research_deadline_s": None,
        "deadline_s": None,
        "csv_path": None,
        "population_path": None,
        "source_population_exponent": 1.0,
        "destination_population_exponent": 1.0,
        "gravity_alpha": 1.5,
        "gravity_d_floor_km": 500.0,
        "hotspot_fraction": 0.1,
        "hotspot_concentration": 0.8,
        "burst_start_s": None,
        "burst_duration_s": None,
        "burst_multiplier": 2.0,
        "diurnal_amplitude": 0.5,
        "diurnal_phase_h": 12.0,
        "temporal_model": "constant",
        "utc_start_hour": 0.0,
        "population_destination_sampler": "scan",
        "destination_rejection_max_draws": 10_000,
        "nested_master_offered_mbps": None,
    },
    "access": {
        "unavailable_policy": "reject",
        "slots_per_satellite": 4,
        "uplink_rate_mbps": 100.0,
        "downlink_rate_mbps": 100.0,
        "uplink_queue_bits": 64_000_000,
        "downlink_queue_bits": 64_000_000,
        "drr_quantum_bits": 1_000_000,
        "association": "bbm",
        "hysteresis_deg": 1.0,
        "min_dwell_s": 1.0,
        "acquisition_delay_s": 0.1,
        "retiring_link_limit": 4,
        "retirement_deadline_s": 5.0,
        "dual_connect": False,
        "slot_lease_s": 10.0,
        "idle_release_s": 1.0,
        "holding_queue_bits": 64_000_000,
    },
    "links": {
        "rate_model": "constant",
        "mcs_table": link_budget.LEGACY_DVBS2X,
        # legacy ISL params, markovianMatchingTwo (SimulationRL.py:8353)
        "rf_isl": {
            "frequency_hz": 26e9, "bandwidth_hz": 500e6, "max_ptx_w": 10.0,
            "antenna_diameter_tx_m": 0.26, "antenna_diameter_rx_m": 0.26,
            "pointing_loss_db": 0.3, "noise_figure_db": 2.0,
            "noise_temperature_k": 290.0, "min_rate_bps": 10_000.0,
        },
        # legacy Gateway.gs2ngeo (SimulationRL.py:2617)
        "rf_uplink": {
            "frequency_hz": 30e9, "bandwidth_hz": 500e6, "max_ptx_w": 20.0,
            "antenna_diameter_tx_m": 0.33, "antenna_diameter_rx_m": 0.26,
            "pointing_loss_db": 0.3, "noise_figure_db": 2.0,
            "noise_temperature_k": 290.0, "min_rate_bps": 10_000.0,
        },
        # legacy Satellite.ngeo2gt globals (SimulationRL.py:297-310, :1935)
        "rf_downlink": {
            "frequency_hz": 20e9, "bandwidth_hz": 500e6, "max_ptx_w": 10.0,
            "antenna_diameter_tx_m": 0.26, "antenna_diameter_rx_m": 0.26,
            "pointing_loss_db": 0.3, "noise_figure_db": 2.0,
            "noise_temperature_k": 290.0, "min_rate_bps": 10_000.0,
        },
        "isl_rate_mbps": 1000.0,
        "isl_queue_bits": 256_000_000,
        "isl_dirs": ["N", "S", "E", "W"],
        "max_isl_km": 6000.0,
        "geometry_loss": True,
        "ge_enabled": False,
        # abstract defaults, NOT calibrated to any real constellation operator
        "ge_gsl": {"mean_good_s": 300.0, "mean_bad_s": 1.0},
        "ge_isl": {"mean_good_s": 900.0, "mean_bad_s": 0.5},
    },
    "topology": {
        "recompute_interval_s": None,  # None = static (V2 current behavior)
        "matching": "markovian",
    },
    "control_plane": {
        "enabled": True,
        "vis_k": 2,
        "ttl_s": 10.0,
        "advertise_interval_s": 1.0,
        "packet_bits": 8_000,
        "advertisement_protocol_version": 1,
        "priority": "nonpreemptive_priority",
    },
    "routing": {"policy": "hop", "max_hops": 16, "learning_enabled": False,
                "min_remaining_hop_only": False,
                "contract": "C3"},
    "learning": {
        "algorithm": "none",
        "mode": "train",
        "seed": None,
        "obs_hops": None,
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "checkpoint_metadata_sha256": None,
        "fixed_inference": False,
        "resume_path": None,
        "resume_sha256": None,
        "gamma": 0.99,
        "lr": 0.001,
        "batch_size": 64,
        "replay_size": 50_000,
        "target_update_interval": 500,
        "reward": "queue",
        # corrected (M1) queue reward parameters, absorbed as the v1 baseline
        # (legacy w1/_M1_BETA defaults, SimulationRL.py:270/345) plus the
        # legacy ArriveReward (SimulationRL.py:579)
        "reward_w1": 20.0,
        "reward_beta": 200.0,
        # The raw legacy queue reward is diagnostic; the learning objective
        # adds this cost so an extra forwarding hop can never be profitable
        # before delivery.  Validation keeps the invariant for overrides.
        "forward_step_penalty": -20.0,
        "arrive_reward": 50.0,
        "qlearning_alpha": 0.25,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_s": 300.0,
        "fast_train": True,
        "train_every_steps": 1,
        "warmup_steps": 0,
        "agent_scope": "shared",
        "clip_norm": None,
        "include_last_hop": False,
    },
    "execution": {
        "max_events": 1_000_000,
        "max_entities": 10_000,
        "max_packets": 200_000,
        "monitor": False,
        "dry_run": False,
        # Opt in for E0/diagnostic profiles; training/smoke runs that do not
        # report utilization should not pay the sampling and artifact cost.
        "available_capacity_interval_s": None,
        # Historical runs decide instantaneously; a non-zero delay is opt-in.
        "compute_delay_s": 0.0,
        # Historical runs re-read state at commit time; frozen is opt-in.
        "decision_observation_mode": "refresh",
        # Historical runs process an arriving packet instantaneously; a
        # non-zero node cost is opt-in.
        "node_process_delay_s": 0.0,
        # Historical runs have no bound on concurrent decisions per satellite;
        # a bounded on-board processor is opt-in.
        "compute_servers_per_satellite": 0,
    },
    "time_alignment": {
        "enabled": False,
        "arm": "candidate",
        "predictor": "bounded_linear",
        "history_limit": 8,
        "common_rule": "median_eta",
        "common_horizon_s": None,
        "execution_mode": "per_packet",
        "per_flow_ttl_s": 0.5,
        "query_delay_s": 0.000001,
        # None = read every received sample (historical behaviour).  A finite
        # value is the observation-age intervention: samples whose source
        # measurement is younger than this are withheld from the predictor.
        "min_observation_age_s": None, "state_source": "advertised",
        "tie_sig_digits": None,
        # NOTE: ou_tau_s / queue_weight are accepted by the SCHEMA but
        # deliberately NOT given a default here.  A default would add the key
        # to every resolved config and therefore change config_sha256 for
        # every existing profile, silently invalidating the identity of all
        # archived evidence.  Absent means "historical constant"; the kernel
        # reads them with .get(), so an unset profile hashes exactly as before.
    },
    "async_routing": {
        "enabled": False,
        "update_interval_s": 0.5,
        "valid_window_s": 1.0,
        "install_delay_s": 0.001,
        "window_bins": 4,
        "trigger": "periodic",
        "max_pending_per_scope": 1,
    },
    "outputs": {"out_dir": "leo_sim_out", "trace_path": None, "plotting": False},
}

PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "scenario": {"duration_s": 5.0, "num_satellites": 12, "num_planes": 3},
        "demand": {"offered_mbps": 0.5},
        "execution": {"max_events": 50_000, "max_packets": 5_000},
    },
}


def _check_group(group: str, values: Mapping[str, Any]) -> None:
    allowed = SCHEMA[group]
    for key, value in values.items():
        if key not in allowed:
            raise ConfigError(f"unknown field {group}.{key}")
        expected = allowed[key]
        allowed_types = expected if isinstance(expected, tuple) else (expected,)
        if isinstance(value, bool) and bool not in allowed_types:
            raise ConfigError(f"field {group}.{key} must be {expected}, got bool")
        if not isinstance(value, expected):
            raise ConfigError(f"field {group}.{key} must be {expected}, got {type(value).__name__}")


def _deep_merge(base: dict, override: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _check_finite(node: Any, path: str = "") -> None:
    """Reject NaN / +/-Inf anywhere in the merged config (fail closed)."""
    if isinstance(node, bool):
        return
    if isinstance(node, float):
        if not math.isfinite(node):
            raise ConfigError(f"non-finite value at {path or '<root>'}: {node}")
        return
    if isinstance(node, Mapping):
        for k, v in node.items():
            _check_finite(v, f"{path}.{k}" if path else str(k))
        return
    if isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            _check_finite(v, f"{path}[{i}]")


def _validate_semantics(cfg: Mapping[str, Any]) -> None:
    sc, ep, dm, ac, lk, tp, cp, rt, lr, ex = (
        cfg["scenario"], cfg["endpoints"], cfg["demand"], cfg["access"],
        cfg["links"], cfg["topology"], cfg["control_plane"], cfg["routing"],
        cfg["learning"], cfg["execution"],
    )
    ta, ar = cfg["time_alignment"], cfg["async_routing"]
    if sc["duration_s"] <= 0:
        raise ConfigError("scenario.duration_s must be > 0")
    if sc["time_step_s"] <= 0:
        raise ConfigError("scenario.time_step_s must be > 0")
    # LEO envelope for the abstract orbital model: 300-2000 km. 2000 km is
    # the conventional LEO upper bound; 300 km is the practical lower bound
    # below which a circular-orbit abstraction is not meaningful (drag
    # regime). Anything else is outside what this simulator claims to model.
    if not 300.0 <= sc["altitude_km"] <= 2000.0:
        raise ConfigError("scenario.altitude_km must be within the LEO range [300, 2000] km")
    # orbital inclination is an angle: [0, 180] degrees (0 equatorial,
    # 90 polar, >90 retrograde)
    if not 0.0 <= sc["inclination_deg"] <= 180.0:
        raise ConfigError("scenario.inclination_deg must be within [0, 180]")
    # NumPy SeedSequence entropy: a non-negative int
    if sc["seed"] < 0:
        raise ConfigError("scenario.seed must be a non-negative integer")
    if sc["num_satellites"] < 1 or sc["num_planes"] < 1:
        raise ConfigError("scenario requires >=1 satellite and plane")
    if sc["num_satellites"] % sc["num_planes"] != 0:
        raise ConfigError("scenario.num_satellites must be divisible by num_planes")
    if not 0 < sc["min_elevation_deg"] < 90:
        raise ConfigError("scenario.min_elevation_deg out of range")
    if ep["grid_deg"] <= 0 or ep["aggregation_deg"] <= 0:
        raise ConfigError("endpoints grid/aggregation degrees must be > 0")
    if ep["aggregation_deg"] < ep["grid_deg"]:
        raise ConfigError("endpoints.aggregation_deg must be >= grid_deg")
    if ep["mlab_max_sites"] < 2 or ep["mlab_max_sites"] > 256:
        raise ConfigError("endpoints.mlab_max_sites must be in [2, 256]")
    if ep["mlab_auto"] and dm["mode"] != "mlab":
        raise ConfigError("endpoints.mlab_auto is only valid with demand.mode=mlab")
    if ep["mlab_auto"] and ep["sites"]:
        raise ConfigError(
            "endpoints.mlab_auto requires endpoints.sites to be empty; "
            "choose automatic or explicit measurement endpoints")
    region_lat = ep["region_lat_bounds_deg"]
    region_lon = ep["region_lon_bounds_deg"]
    if (region_lat is None) != (region_lon is None):
        raise ConfigError(
            "endpoints.region_lat_bounds_deg and region_lon_bounds_deg "
            "must be supplied together")
    if region_lat is not None:
        if dm["mode"] != "population_gravity":
            raise ConfigError(
                "endpoint region bounds are only valid with "
                "demand.mode=population_gravity")
        for bounds, label, lower, upper in (
                (region_lat, "latitude", -90.0, 90.0),
                (region_lon, "longitude", -180.0, 180.0)):
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ConfigError(f"endpoint region {label} bounds must be a pair")
            if any(not isinstance(v, (int, float)) or isinstance(v, bool)
                   or not math.isfinite(v) for v in bounds):
                raise ConfigError(
                    f"endpoint region {label} bounds must be finite numbers")
            if not lower <= bounds[0] < bounds[1] <= upper:
                raise ConfigError(
                    f"endpoint region {label} bounds must be ordered within "
                    f"[{lower}, {upper}]")
    # grid IDs are only stable if cells tile the sphere evenly: both degrees
    # must divide 180/360 exactly, and aggregation must be an exact multiple
    # of the fine grid
    for deg, label in ((ep["grid_deg"], "grid_deg"), (ep["aggregation_deg"], "aggregation_deg")):
        for span in (180.0, 360.0):
            q = span / float(deg)
            if abs(q - round(q)) > 1e-9:
                raise ConfigError(
                    f"endpoints.{label}={deg} does not divide {span} evenly; "
                    "grid cell ids would not be stable")
    ratio = ep["aggregation_deg"] / ep["grid_deg"]
    if abs(ratio - round(ratio)) > 1e-9:
        raise ConfigError("endpoints.aggregation_deg must be an exact multiple of grid_deg")
    seen_names: set = set()
    for i, site in enumerate(ep["sites"]):
        if not isinstance(site, Mapping):
            raise ConfigError(f"endpoints.sites[{i}] must be a mapping")
        missing = {"name", "lat", "lon"} - set(site)
        if missing:
            raise ConfigError(f"endpoints.sites[{i}] missing {sorted(missing)}")
        extra = set(site) - {"name", "lat", "lon", "demand_weight"}
        if extra:
            raise ConfigError(f"endpoints.sites[{i}] unknown fields {sorted(extra)}")
        if not isinstance(site["name"], str) or not site["name"]:
            raise ConfigError(f"endpoints.sites[{i}].name must be a non-empty string")
        if site["name"] in seen_names:
            raise ConfigError(f"duplicate site name {site['name']!r}")
        seen_names.add(site["name"])
        for f in ("lat", "lon"):
            v = site[f]
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ConfigError(
                    f"endpoints.sites[{i}].{f} must be a real number, "
                    f"got {type(v).__name__}")
        if not -90 <= site["lat"] <= 90 or not -180 <= site["lon"] <= 180:
            raise ConfigError(f"endpoints.sites[{i}] lat/lon out of range")
        w = site.get("demand_weight", 1.0)
        if not isinstance(w, (int, float)) or isinstance(w, bool) \
                or not math.isfinite(w) or w <= 0:
            raise ConfigError(f"endpoints.sites[{i}].demand_weight must be a positive number")
    if dm["mode"] not in VALID_DEMAND_MODES:
        raise ConfigError(f"demand.mode must be one of {sorted(VALID_DEMAND_MODES)}")
    if dm["offered_mbps"] <= 0:
        raise ConfigError("demand.offered_mbps must be > 0")
    emission_end = dm["emission_end_s"]
    emission_start = dm["emission_start_s"]
    if not isinstance(emission_start, (int, float)) \
            or isinstance(emission_start, bool) \
            or not math.isfinite(float(emission_start)) \
            or emission_start < 0:
        raise ConfigError("demand.emission_start_s must be finite and >= 0")
    if emission_end is not None and not (0 < emission_end <= sc["duration_s"]):
        raise ConfigError(
            "demand.emission_end_s must be finite, > 0 and <= "
            "scenario.duration_s")
    emitted_until = (float(sc["duration_s"]) if emission_end is None
                     else float(emission_end))
    if emission_start >= emitted_until:
        raise ConfigError(
            "demand.emission_start_s must be before the emission end")
    if dm["packet_bits"] <= 0:
        raise ConfigError("demand.packet_bits must be > 0")
    if dm["mode"] == "csv" and not dm["csv_path"]:
        raise ConfigError("demand.mode=csv requires demand.csv_path")
    if dm["mode"] == "population_gravity" and not dm["population_path"]:
        raise ConfigError(
            "demand.mode=population_gravity requires demand.population_path")
    if dm["source_population_exponent"] <= 0 \
            or dm["destination_population_exponent"] <= 0:
        raise ConfigError("population exponents must be > 0")
    burst_declared = (
        dm["burst_start_s"] is not None
        or dm["burst_duration_s"] is not None
    )
    if burst_declared and dm["mode"] not in {
            "burst", "mlab", "population_gravity"}:
        # The transform exists ONLY in _rate_multiplier() for mode in
        # {burst, mlab} (trace.py:302-307).  Declaring the window under any
        # other mode used to resolve happily and then be silently dropped:
        # the manifest published traffic_transform.burst = null while the
        # resolved config still carried burst_start_s, so nothing downstream
        # could separate "no burst intended" from "burst intended and lost".
        # Measured 2026-09-25: demand.mode=uniform + burst [2,4) resolved and
        # compiled with traffic_transform.burst = null and no diagnostic.
        raise ConfigError(
            "demand.burst_start_s/burst_duration_s are declared but "
            f"demand.mode={dm['mode']} never applies the burst transform; "
            "the window would be silently dropped. Use a supported demand "
            "mode, or remove the burst window")
    # The multiplier alone is the other half of the same hole: a config that
    # sets burst_multiplier but declares no window under a mode that never
    # applies the transform used to resolve happily with the value kept in the
    # resolved config and never used (independent review of 2026-09-25).  The
    # default is exempt because it is present in every resolved config whether
    # or not the author asked for it; a non-default value is a claim that
    # something will use it.
    default_multiplier = DEFAULTS["demand"]["burst_multiplier"]
    if dm["mode"] not in {"burst", "mlab", "population_gravity"} \
            and dm["burst_multiplier"] != default_multiplier:
        raise ConfigError(
            f"demand.burst_multiplier={dm['burst_multiplier']} is declared but "
            f"demand.mode={dm['mode']} never applies the burst transform, so "
            "the value would be silently ignored. Use demand.mode=burst or "
            f"demand.mode=mlab, or leave burst_multiplier at its default "
            f"({default_multiplier})")
    if dm["mode"] in {"burst", "mlab", "population_gravity"} and (
            dm["mode"] == "burst" or burst_declared):
        if dm["burst_start_s"] is None or dm["burst_duration_s"] is None:
            raise ConfigError(
                f"demand.mode={dm['mode']} requires burst_start_s and "
                "burst_duration_s")
        if dm["burst_start_s"] < 0 or dm["burst_duration_s"] <= 0:
            raise ConfigError("burst window invalid")
        # The window must lie inside the interval in which packets are
        # actually emitted, not merely intersect the scenario horizon.  The
        # historical check used scenario.duration_s only, so a window placed
        # after demand.emission_end_s passed validation and then produced
        # ZERO packets inside it: the run was a plain baseline while the
        # manifest still declared a burst.  Measured 2026-09-25:
        # emission_end_s=20 with the window at [30, 40) gave 100 packets,
        # 0 inside the window, and realized offered load == target 40 Mbps.
        window_end = dm["burst_start_s"] + dm["burst_duration_s"]
        if dm["burst_start_s"] < emission_start or window_end > emitted_until:
            raise ConfigError(
                "burst window [burst_start_s, burst_start_s+burst_duration_s) "
                f"= [{dm['burst_start_s']}, {window_end}) must lie inside the "
                f"emission window [{emission_start}, {emitted_until}] "
                "(demand.emission_end_s, or scenario.duration_s when unset); "
                "a window that extends past it is only partially applied")
        if dm["mode"] == "population_gravity" \
                and dm["temporal_model"] == "local_diurnal_cosine":
            raise ConfigError(
                "population_gravity cannot combine its burst window with "
                "local_diurnal_cosine in the same demand profile")
    if dm["deadline_s"] is not None and dm["deadline_s"] <= 0:
        raise ConfigError("demand.deadline_s must be > 0 when set")
    retry = dm.get("retry")
    if retry is not None:
        expected = {
            "enabled": bool,
            "max_retries": int,
            "retry_fraction": (int, float),
            "backoff_s": (int, float),
            "jitter_s": (int, float),
            "attempt_timeout_s": (int, float),
            "stop_reinject_at_s": (int, float),
        }
        # Diagnostic-only protocol controls are optional so every existing
        # retry configuration reconstructs with its original canonical hash.
        # Omitting them preserves the historical local-failure/fixed-clock
        # behavior.
        optional_enums = {
            "discovery": {"local_failure", "endpoint_timeout"},
            "backoff_policy": {"fixed", "exponential"},
            "deadline_policy": {"router_timer", "endpoint_only"},
        }
        if not isinstance(retry, Mapping):
            raise ConfigError("demand.retry must be a mapping")
        unknown = set(retry) - set(expected) - set(optional_enums)
        missing = set(expected) - set(retry)
        if unknown:
            raise ConfigError(f"demand.retry has unknown fields {sorted(unknown)}")
        if missing:
            raise ConfigError(f"demand.retry missing fields {sorted(missing)}")
        for key, expected_type in expected.items():
            value = retry[key]
            allowed = expected_type if isinstance(expected_type, tuple) else (expected_type,)
            if isinstance(value, bool) and bool not in allowed:
                raise ConfigError(f"demand.retry.{key} has invalid bool type")
            if not isinstance(value, expected_type):
                raise ConfigError(f"demand.retry.{key} has invalid type")
        if retry["max_retries"] < 0:
            raise ConfigError("demand.retry.max_retries must be >= 0")
        if not 0.0 <= float(retry["retry_fraction"]) <= 1.0:
            raise ConfigError("demand.retry.retry_fraction must be in [0, 1]")
        for key in ("backoff_s", "jitter_s", "attempt_timeout_s"):
            if not math.isfinite(float(retry[key])) or float(retry[key]) < 0:
                raise ConfigError(f"demand.retry.{key} must be finite and >= 0")
        if float(retry["attempt_timeout_s"]) <= 0:
            raise ConfigError("demand.retry.attempt_timeout_s must be > 0")
        for key, allowed in optional_enums.items():
            if key in retry and retry[key] not in allowed:
                raise ConfigError(
                    f"demand.retry.{key} must be one of {sorted(allowed)}")
        if (retry.get("deadline_policy") == "endpoint_only"
                and retry.get("discovery", "local_failure")
                != "endpoint_timeout"):
            raise ConfigError(
                "demand.retry.deadline_policy=endpoint_only requires "
                "demand.retry.discovery=endpoint_timeout")
        if (not math.isfinite(float(retry["stop_reinject_at_s"]))
                or float(retry["stop_reinject_at_s"]) < 0
                or float(retry["stop_reinject_at_s"]) > sc["duration_s"]):
            raise ConfigError(
                "demand.retry.stop_reinject_at_s must lie in [0, duration_s]")
    if dm["research_deadline_s"] is not None and (
            isinstance(dm["research_deadline_s"], bool)
            or not math.isfinite(dm["research_deadline_s"])
            or dm["research_deadline_s"] <= 0):
        raise ConfigError(
            "demand.research_deadline_s must be finite and > 0 when set")
    if dm["gravity_alpha"] <= 0 or dm["gravity_d_floor_km"] <= 0:
        raise ConfigError("gravity parameters must be > 0")
    if not 0 < dm["hotspot_fraction"] <= 1 or not 0 <= dm["hotspot_concentration"] <= 1:
        raise ConfigError("hotspot parameters out of range")
    if dm["burst_multiplier"] <= 0:
        raise ConfigError("burst_multiplier must be > 0")
    if dm["diurnal_amplitude"] < 0 or not 0 <= dm["diurnal_phase_h"] < 24:
        raise ConfigError("diurnal parameters out of range")
    if sc["geometry_epoch_s"] < 0:
        raise ConfigError("scenario.geometry_epoch_s must be >= 0")
    if dm["temporal_model"] not in {"constant", "local_diurnal_cosine"}:
        raise ConfigError(
            "demand.temporal_model must be constant or local_diurnal_cosine")
    if dm["temporal_model"] == "local_diurnal_cosine" \
            and dm["mode"] != "population_gravity":
        raise ConfigError(
            "local_diurnal_cosine is only valid with population_gravity")
    if not 0 <= dm["utc_start_hour"] < 24:
        raise ConfigError("demand.utc_start_hour must be in [0, 24)")
    if dm["mode"] != "population_gravity" and dm["utc_start_hour"] != 0:
        raise ConfigError(
            "demand.utc_start_hour is only configurable for population_gravity")
    if dm["population_destination_sampler"] not in {"scan", "alias_rejection"}:
        raise ConfigError(
            "demand.population_destination_sampler must be scan or alias_rejection")
    if dm["population_destination_sampler"] != "scan" \
            and dm["mode"] != "population_gravity":
        raise ConfigError(
            "population destination sampler is only valid with population_gravity")
    if dm["destination_rejection_max_draws"] < 1:
        raise ConfigError("demand.destination_rejection_max_draws must be >= 1")
    master = dm["nested_master_offered_mbps"]
    if master is not None:
        if dm["mode"] != "population_gravity":
            raise ConfigError(
                "nested master load is only valid with population_gravity")
        if master < dm["offered_mbps"]:
            raise ConfigError(
                "demand.nested_master_offered_mbps must be >= demand.offered_mbps")
    if ac["association"] not in VALID_ASSOCIATION:
        raise ConfigError(f"access.association must be one of {sorted(VALID_ASSOCIATION)}")
    if ac["unavailable_policy"] not in VALID_UNAVAILABLE_POLICIES:
        raise ConfigError(
            "access.unavailable_policy must be one of "
            f"{sorted(VALID_UNAVAILABLE_POLICIES)}")
    if ac["slots_per_satellite"] < 1:
        raise ConfigError("access.slots_per_satellite must be >= 1")
    for f in ("uplink_rate_mbps", "downlink_rate_mbps"):
        if ac[f] <= 0:
            raise ConfigError(f"access.{f} must be > 0")
    for f in ("uplink_queue_bits", "downlink_queue_bits"):
        if ac[f] < 0:
            raise ConfigError(f"access.{f} must be >= 0")
    if ac["holding_queue_bits"] < 0:
        raise ConfigError("access.holding_queue_bits must be >= 0")
    if ac["drr_quantum_bits"] < 1:
        raise ConfigError("access.drr_quantum_bits must be >= 1")
    if ac["hysteresis_deg"] < 0 or ac["min_dwell_s"] < 0 or ac["acquisition_delay_s"] < 0:
        raise ConfigError("access hysteresis/dwell/acquisition must be >= 0")
    if ac["retirement_deadline_s"] <= 0 or ac["retiring_link_limit"] < 0:
        raise ConfigError("access retirement parameters invalid")
    if ac["slot_lease_s"] <= 0 or ac["idle_release_s"] <= 0:
        raise ConfigError("access slot_lease_s/idle_release_s must be > 0")
    if ac["association"] == "mbb":
        if not ac["dual_connect"]:
            raise ConfigError("access.association=mbb requires access.dual_connect=true")
        if ac["retiring_link_limit"] < 1:
            raise ConfigError("mbb requires retiring_link_limit >= 1")
    if not ac["dual_connect"] and ac["association"] == "mbb":
        raise ConfigError("mbb without dual_connect is invalid")
    if set(lk["isl_dirs"]) - VALID_ISL_DIRS or not lk["isl_dirs"]:
        raise ConfigError(f"links.isl_dirs must be a non-empty subset of {sorted(VALID_ISL_DIRS)}")
    if lk["isl_rate_mbps"] <= 0 or lk["max_isl_km"] <= 0:
        raise ConfigError("links.isl_rate_mbps and links.max_isl_km must be > 0")
    if lk["isl_queue_bits"] < 0:
        raise ConfigError("links.isl_queue_bits must be >= 0")
    for name in ("ge_gsl", "ge_isl"):
        ge = lk[name]
        if not isinstance(ge, Mapping) or set(ge) != {"mean_good_s", "mean_bad_s"}:
            raise ConfigError(f"links.{name} must have exactly mean_good_s and mean_bad_s")
        if any(isinstance(ge[k], bool)
               or not isinstance(ge[k], (int, float))
               or ge[k] <= 0
               for k in ("mean_good_s", "mean_bad_s")):
            raise ConfigError(f"links.{name} mean dwell times must be > 0")
    if tp["recompute_interval_s"] is not None and (
            isinstance(tp["recompute_interval_s"], bool)
            or not isinstance(tp["recompute_interval_s"], (int, float))
            or not math.isfinite(tp["recompute_interval_s"])
            or tp["recompute_interval_s"] <= 0):
        raise ConfigError(
            "topology.recompute_interval_s must be null or a positive number")
    if tp["matching"] != "markovian":
        raise ConfigError("topology.matching currently supports only 'markovian'")
    if lk["rate_model"] not in VALID_RATE_MODELS:
        raise ConfigError(
            f"links.rate_model must be one of {sorted(VALID_RATE_MODELS)}")
    for label in ("rf_isl", "rf_uplink", "rf_downlink"):
        rf = lk[label]
        if not isinstance(rf, Mapping) or set(rf) != RF_KEYS:
            raise ConfigError(
                f"links.{label} must have exactly "
                f"{sorted(RF_KEYS)}")
    if lk["rate_model"] == "mcs":
        if lk["mcs_table"] != link_budget.LEGACY_DVBS2X:
            raise ConfigError(
                f"links.mcs_table currently supports only "
                f"{link_budget.LEGACY_DVBS2X!r}")
        for label in ("rf_isl", "rf_uplink", "rf_downlink"):
            rf = lk[label]
            for key in RF_KEYS:
                v = rf[key]
                if isinstance(v, bool) or not isinstance(v, (int, float)) \
                        or not math.isfinite(v) or v <= 0:
                    raise ConfigError(
                        f"links.{label}.{key} must be a positive number")
        # The certified rate-recovery threshold assumes the first non-zero MCS
        # step already satisfies min_rate_bps; otherwise the effective
        # rate-up distance is not the SNR threshold and recovery would be
        # mis-scheduled.  Fail closed instead of silently approximating.
        for label in ("rf_isl", "rf_uplink", "rf_downlink"):
            rf = lk[label]
            step_rate = link_budget.LEGACY_DVBS2X_SPEFF[1] \
                * rf["bandwidth_hz"]
            if step_rate < rf["min_rate_bps"]:
                raise ConfigError(
                    f"links.rate_model=mcs requires {label}.min_rate_bps <= "
                    f"bandwidth_hz*min(MCS speff) (got {rf['min_rate_bps']} "
                    f"vs {step_rate})")
    if cp["vis_k"] < 0:
        raise ConfigError("control_plane.vis_k must be >= 0")
    if cp["ttl_s"] <= 0 or cp["advertise_interval_s"] <= 0 or cp["packet_bits"] < 1:
        raise ConfigError("control_plane ttl/advertise_interval/packet_bits invalid")
    if cp["advertisement_protocol_version"] not in (1, 2):
        raise ConfigError(
            "control_plane.advertisement_protocol_version must be 1 or 2")
    if cp["priority"] != "nonpreemptive_priority":
        raise ConfigError("only nonpreemptive_priority control is supported")
    if rt["policy"] not in VALID_POLICIES:
        raise ConfigError(f"routing.policy must be one of {sorted(VALID_POLICIES)}")
    staged = rt.get("staged_policy")
    if staged not in (None, "", "known_serving", "oracle"):
        raise ConfigError(
            "routing.staged_policy must be known_serving or oracle, "
            f"got {staged!r}")
    if rt.get("ephemeris_egress_fallback"):
        if (rt["policy"] not in {"hop", "info_physical", "ephemeris_delay"}
                or staged or not cp["enabled"] or cp["vis_k"] != 1
                or ex["decision_observation_mode"] != "refresh"
                or ta["state_source"] != "advertised"
                or ta["execution_mode"] != "per_packet"):
            raise ConfigError("ephemeris_egress_fallback requires an eligible routing policy, "
                              "one-hop arrived control, "
                              "refresh and advertised per-packet routing")
    if "local_forward_adapter" in rt:
        from .rl.local_forward import validate_adapter
        adapter = rt["local_forward_adapter"]
        try:
            validate_adapter(adapter)
        except ValueError as exc:
            raise ConfigError(f"routing.local_forward_adapter: {exc}") from exc
        if not rt.get("ephemeris_egress_fallback") or lr["algorithm"] != "none":
            raise ConfigError("local forward adapters require ephemeris fallback "
                              "and an exclusive action selector")
        if adapter.get("kind") == "stale_same_info":
            if not cp["enabled"] or cp["vis_k"] != 1:
                raise ConfigError(
                    "stale_same_info requires enabled one-hop control "
                    "advertisements")
            if (adapter.get("age_source", "shadow_history") == "shadow_history"
                    and cp.get("event_advert_enabled", False)):
                raise ConfigError(
                    "stale_same_info shadow history requires the fixed periodic "
                    "advertisement schedule, not event_advert_enabled")
    if "scheduled_isl_outages" in lk:
        from .outage import validate_isl_windows
        try:
            validate_isl_windows(lk["scheduled_isl_outages"], sc["num_satellites"],
                                 sc["duration_s"])
        except ValueError as exc:
            raise ConfigError(f"links.scheduled_isl_outages: {exc}") from exc
        if not lk["geometry_loss"]:
            raise ConfigError("scheduled ISL outages require links.geometry_loss")
    if rt["max_hops"] < 1:
        raise ConfigError("routing.max_hops must be >= 1")
    if rt["contract"] not in VALID_CONTRACTS:
        raise ConfigError(f"routing.contract must be one of {sorted(VALID_CONTRACTS)}")
    if rt["learning_enabled"] and lr["algorithm"] == "none":
        raise ConfigError("routing.learning_enabled requires learning.algorithm != none")
    if lr["algorithm"] != "none" and not rt["learning_enabled"]:
        raise ConfigError("learning.algorithm != none requires routing.learning_enabled=true")
    if lr["algorithm"] != "none" and rt["policy"] == "oracle":
        raise ConfigError("learning may not use oracle routing/global information")
    if lr["algorithm"] != "none" and not cp["enabled"]:
        raise ConfigError("learning requires the real control plane and arrived local cache")
    if lr["algorithm"] not in VALID_ALGORITHMS:
        raise ConfigError(f"learning.algorithm must be one of {sorted(VALID_ALGORITHMS)}")
    if (rt["contract"] == "PRIMAL") != (lr["algorithm"] == "primal_cvar"):
        raise ConfigError("PRIMAL observation and primal_cvar must be selected together")
    risk_objective = str(lr.get("risk_objective", "failure_indicator_cvar"))
    try:
        normalize_risk_objective(risk_objective)
    except ValueError as exc:
        raise ConfigError(f"learning.risk_objective: {exc}") from exc
    if lr["algorithm"] != "primal_cvar" and risk_objective != "failure_indicator_cvar":
        raise ConfigError(
            "learning.risk_objective is only supported by primal_cvar")
    if (rt["contract"] == "PIGOU_V2") != (lr["algorithm"] == "pigou_online"):
        raise ConfigError("PIGOU_V2 observation and pigou_online must be selected together")
    four_pairs = {
        "PA_MSC_DMD_V1": "pa_msc_dmd",
        "IPA_PMC_MIRROR_V1": "ipa_pmc_mirror",
        "PA_MSC_PAIR_V1": "pa_msc_pair",
        "AETHER_V1": "aether_rl",
    }
    if rt["contract"] in four_pairs and lr["algorithm"] != four_pairs[rt["contract"]]:
        raise ConfigError(
            f"{rt['contract']} observation requires algorithm="
            f"{four_pairs[rt['contract']]!r}")
    if lr["algorithm"] in set(four_pairs.values()) \
            and rt["contract"] not in four_pairs:
        raise ConfigError(
            f"learning.algorithm={lr['algorithm']!r} requires its four-routing "
            "observation contract")
    if lr["algorithm"] == "primal_cvar" and (
            lr["agent_scope"] != "shared"
            or lr["reward"] not in {
                "deadline_loss_v1", "delivery_indicator_v1"}
            or lr["include_last_hop"] or rt["policy"] != "hop"
            or ta["state_source"] != "advertised" or staged):
        raise ConfigError("primal_cvar requires shared, local hop routing with "
                          "a supported reward and its fixed 50-field observation")
    for field in ("cvar_alpha", "lambda_init", "dual_max", "dual_lr",
                  "dual_constraint", "risk_loss_weight",
                  "quantile_huber_delta"):
        if field in lr and (not math.isfinite(float(lr[field]))
                            or float(lr[field]) < 0.0):
            raise ConfigError(f"learning.{field} must be finite and >= 0")
    if "cvar_alpha" in lr and not 0.0 < float(lr["cvar_alpha"]) < 1.0:
        raise ConfigError("learning.cvar_alpha must be in (0, 1)")
    queue_source = lr.get("queue_observation_source")
    if queue_source is not None:
        if queue_source != "arrived_history":
            raise ConfigError(
                "learning.queue_observation_source only supports "
                "'arrived_history'; zero-age current peer state is privileged "
                "and is not exposed as a fair comparison arm")
        if lr["algorithm"] != "primal_cvar" or rt["contract"] != "PRIMAL":
            raise ConfigError(
                "learning.queue_observation_source requires "
                "PRIMAL + primal_cvar")
        if not cp["enabled"] or cp["vis_k"] != 1:
            raise ConfigError(
                "queue-history observation requires enabled one-hop control "
                "advertisements")
        if cp.get("event_advert_enabled", False):
            raise ConfigError(
                "queue-history observation requires the fixed periodic "
                "advertisement schedule")
        age_ms = lr.get("queue_observation_age_ms")
        band_ms = lr.get("queue_observation_band_ms")
        if (isinstance(age_ms, bool) or not isinstance(age_ms, (int, float))
                or not math.isfinite(float(age_ms)) or float(age_ms) < 0.0):
            raise ConfigError(
                "learning.queue_observation_age_ms must be finite and >= 0")
        if (isinstance(band_ms, bool) or not isinstance(band_ms, (int, float))
                or not math.isfinite(float(band_ms)) or float(band_ms) <= 0.0):
            raise ConfigError(
                "learning.queue_observation_band_ms must be finite and > 0")
        fallback = str(lr.get("queue_observation_fallback", "strict"))
        if fallback not in {"strict", "latest_arrived", "missing"}:
            raise ConfigError(
                "learning.queue_observation_fallback must be 'strict', "
                "'latest_arrived', or 'missing'")
    elif any(key in lr for key in (
            "queue_observation_age_ms", "queue_observation_band_ms",
            "queue_observation_fallback")):
        raise ConfigError(
            "queue observation age/band/fallback require "
            "learning.queue_observation_source=arrived_history")
    if risk_objective in {
            "queue_delay_mean", "queue_delay_cvar"}:
        if lr["reward"] != "delivery_indicator_v1":
            raise ConfigError(
                "queue-delay baselines require reward=delivery_indicator_v1")
        if float(lr["gamma"]) != 1.0:
            raise ConfigError(
                "queue-delay baselines require gamma=1.0 for cumulative cost")
        if "lambda_init" in lr and not math.isclose(
                float(lr["lambda_init"]), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ConfigError(
                "queue-delay baselines require lambda_init=1.0 for comparison")
        if "dual_lr" in lr and float(lr["dual_lr"]) != 0.0:
            raise ConfigError(
                "queue-delay baselines require dual_lr=0.0 (fixed risk weight)")
        if bool(lr.get("dual_update_on_done", False)):
            raise ConfigError(
                "queue-delay baselines require dual_update_on_done=false")
    if lr["algorithm"] == "pigou_online":
        if (lr["agent_scope"] != "shared" or lr["reward"] != "deadline_loss_v1"
                or lr["include_last_hop"] or rt["policy"] != "hop"
                or ta["state_source"] != "advertised" or staged):
            raise ConfigError("pigou_online requires shared, local hop routing with "
                              "deadline_loss_v1 and its fixed 66-field observation")
        variant = lr.get("pigou_variant", "full")
        if variant not in {"full", "no_ext", "mean", "no_ais", "frame"}:
            raise ConfigError(f"unsupported learning.pigou_variant {variant!r}")
    if lr["mode"] not in {"train", "eval"}:
        raise ConfigError("learning.mode must be 'train' or 'eval'")
    if lr["seed"] is not None and (
            not isinstance(lr["seed"], int) or isinstance(lr["seed"], bool)
            or lr["seed"] < 0):
        raise ConfigError("learning.seed must be null or a non-negative integer")
    if lr["obs_hops"] is not None and (
            not isinstance(lr["obs_hops"], int)
            or isinstance(lr["obs_hops"], bool)
            or lr["obs_hops"] < 0):
        raise ConfigError(
            "learning.obs_hops must be null or a non-negative integer")
    if lr["obs_hops"] is not None and lr["obs_hops"] > cp["vis_k"]:
        raise ConfigError(
            "learning.obs_hops must be <= control_plane.vis_k (observation "
            "aggregation cannot exceed the control propagation range)")
    if lr["checkpoint_path"] is not None and not lr["checkpoint_path"]:
        raise ConfigError("learning.checkpoint_path must be null or a non-empty path")
    if lr["checkpoint_sha256"] is not None and (
            not isinstance(lr["checkpoint_sha256"], str)
            or len(lr["checkpoint_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in lr["checkpoint_sha256"])):
        raise ConfigError("learning.checkpoint_sha256 must be null or lowercase SHA-256")
    if lr["checkpoint_metadata_sha256"] is not None and (
            not isinstance(lr["checkpoint_metadata_sha256"], str)
            or len(lr["checkpoint_metadata_sha256"]) != 64
            or any(c not in "0123456789abcdef"
                   for c in lr["checkpoint_metadata_sha256"])):
        raise ConfigError(
            "learning.checkpoint_metadata_sha256 must be null or lowercase SHA-256")
    if lr["resume_path"] is not None and not lr["resume_path"]:
        raise ConfigError("learning.resume_path must be null or a non-empty path")
    if lr["resume_sha256"] is not None and (
            not isinstance(lr["resume_sha256"], str)
            or len(lr["resume_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in lr["resume_sha256"])):
        raise ConfigError("learning.resume_sha256 must be null or lowercase SHA-256")
    if (lr["resume_path"] is None) != (lr["resume_sha256"] is None):
        raise ConfigError(
            "learning.resume_path and learning.resume_sha256 must be provided together")
    if lr["algorithm"] == "none" and lr["mode"] != "train":
        raise ConfigError("learning.mode=eval requires a learning algorithm")
    if lr["algorithm"] == "none" and lr["checkpoint_path"] is not None:
        raise ConfigError("learning.checkpoint_path requires a learning algorithm")
    if lr["algorithm"] == "none" and lr["checkpoint_sha256"] is not None:
        raise ConfigError("learning.checkpoint_sha256 requires a learning algorithm")
    if lr["algorithm"] == "none" and lr["checkpoint_metadata_sha256"] is not None:
        raise ConfigError(
            "learning.checkpoint_metadata_sha256 requires a learning algorithm")
    if lr["algorithm"] == "none" and lr["resume_path"] is not None:
        raise ConfigError("learning.resume_path requires a learning algorithm")
    if lr["algorithm"] == "none" and lr["resume_sha256"] is not None:
        raise ConfigError("learning.resume_sha256 requires a learning algorithm")
    if lr["algorithm"] != "none" and lr["mode"] == "eval" \
            and (lr["checkpoint_path"] is None or lr["checkpoint_sha256"] is None):
        raise ConfigError(
            "learning.mode=eval requires checkpoint_path and checkpoint_sha256")
    if lr["algorithm"] in {
            "ddqn", "primal_cvar", "pigou_online", "pa_msc_dmd",
            "ipa_pmc_mirror", "pa_msc_pair", "aether_rl"} and lr["mode"] == "eval" \
            and lr["checkpoint_metadata_sha256"] is None:
        # DDQN artifacts are opaque model files whose observation contract
        # lives only in the sibling metadata.json; that metadata must itself
        # be pinned, otherwise a C3/C4-same-width checkpoint can be relabeled
        # and silently loaded (learning provenance gate).
        raise ConfigError(
            f"learning.mode=eval with algorithm={lr['algorithm']} requires "
            "checkpoint_metadata_sha256 (sibling metadata trust anchor)")
    if lr["fixed_inference"]:
        # A1: the fixed-inference reader is a DIFFERENT execution path from the
        # training learner.  Every condition it depends on is checked here so a
        # configuration cannot ask for a read that has no artifact to read.
        if lr["algorithm"] not in {"ddqn", "primal_cvar", "pigou_online"}:
            raise ConfigError(
                "learning.fixed_inference requires learning.algorithm=ddqn, "
                "primal_cvar, or pigou_online")
        if lr["mode"] != "eval":
            raise ConfigError(
                "learning.fixed_inference requires learning.mode=eval: a fixed "
                "checkpoint is never updated")
        if lr["checkpoint_path"] is None or lr["checkpoint_sha256"] is None:
            raise ConfigError(
                "learning.fixed_inference requires checkpoint_path and "
                "checkpoint_sha256")
        if lr["checkpoint_metadata_sha256"] is None:
            raise ConfigError(
                "learning.fixed_inference requires checkpoint_metadata_sha256: "
                "the observation contract lives in the sibling metadata and "
                "must be pinned")
        if lr["resume_path"] is not None:
            raise ConfigError(
                "learning.fixed_inference cannot load a training resume bundle")
    if lr["mode"] == "eval" and lr["resume_path"] is not None:
        raise ConfigError("learning.mode=eval cannot load a training resume bundle")
    if lr["mode"] == "train" and (lr["checkpoint_path"] is not None
                                    or lr["checkpoint_sha256"] is not None
                                    or lr["checkpoint_metadata_sha256"] is not None):
        raise ConfigError("learning.mode=train does not load a checkpoint")
    if lr["reward"] not in {
            "queue", "deadline_loss_v1", "delivery_indicator_v1"}:
        raise ConfigError(
            "learning.reward must be 'queue', 'deadline_loss_v1', or "
            "'delivery_indicator_v1'")
    if lr["reward"] == "delivery_indicator_v1" and (
            lr["algorithm"] != "primal_cvar"
            or risk_objective not in {"queue_delay_mean", "queue_delay_cvar"}):
        raise ConfigError(
            "learning.reward=delivery_indicator_v1 is restricted to the "
            "queue-delay primal_cvar baselines")
    if lr["reward"] == "deadline_loss_v1":
        if dm["research_deadline_s"] is None:
            raise ConfigError(
                "learning.reward=deadline_loss_v1 requires "
                "demand.research_deadline_s")
        if lr["gamma"] != 1.0:
            raise ConfigError(
                "learning.reward=deadline_loss_v1 requires learning.gamma=1.0")
    if lr["reward_w1"] <= 0:
        raise ConfigError("learning.reward_w1 must be > 0")
    if lr["reward_beta"] <= 0:
        raise ConfigError("learning.reward_beta must be > 0")
    if lr["forward_step_penalty"] > -lr["reward_w1"]:
        raise ConfigError(
            "learning.forward_step_penalty must be <= -reward_w1 so "
            "an extra forwarding hop cannot have positive reward")
    if lr["arrive_reward"] < 0:
        raise ConfigError("learning.arrive_reward must be >= 0")
    if not 0 < lr["qlearning_alpha"] <= 1:
        raise ConfigError("learning.qlearning_alpha must be in (0, 1]")
    if lr["lr"] <= 0:
        raise ConfigError("learning.lr must be > 0")
    if lr["batch_size"] < 1 or lr["replay_size"] < 1 or lr["target_update_interval"] < 1:
        raise ConfigError("learning batch_size/replay_size/target_update_interval must be >= 1")
    if lr["batch_size"] > lr["replay_size"]:
        raise ConfigError("learning.batch_size must be <= replay_size")
    if lr["train_every_steps"] < 1:
        raise ConfigError("learning.train_every_steps must be >= 1")
    if lr["warmup_steps"] < 0:
        raise ConfigError("learning.warmup_steps must be >= 0")
    if "training_audit_every_steps" in lr and int(
            lr["training_audit_every_steps"]) < 1:
        raise ConfigError(
            "learning.training_audit_every_steps must be >= 1")
    if lr["agent_scope"] not in ("shared", "per_satellite"):
        raise ConfigError(
            "learning.agent_scope must be 'shared' or 'per_satellite'")
    clip_norm = lr["clip_norm"]
    if clip_norm is not None:
        if isinstance(clip_norm, bool) or not math.isfinite(float(clip_norm)) \
                or float(clip_norm) <= 0:
            raise ConfigError("learning.clip_norm must be null or finite and > 0")
    if lr["algorithm"] in set(four_pairs.values()):
        if (lr["agent_scope"] != "shared" or lr["include_last_hop"]
                or rt["policy"] != "hop" or ta["state_source"] != "advertised"
                or staged or lr["reward"] not in {"queue", "deadline_loss_v1"}):
            raise ConfigError(
                "four-routing candidates require shared local hop routing, "
                "advertised state, no staging and queue/deadline reward")
        if lr["fixed_inference"]:
            raise ConfigError(
                "four-routing candidates use learner eval mode; "
                "fixed_inference is not supported")
        allowed_variants = {
            "pa_msc_dmd": {"full", "fix", "a_prime", "no_ext", "no_b1", "no_b2", "no_b3"},
            "ipa_pmc_mirror": {"full", "auto", "lite", "no_mirror"},
            "pa_msc_pair": {"full", "discrete", "upgrade"},
            "aether_rl": {"full", "no_gate"},
        }[lr["algorithm"]]
        if lr.get("candidate_variant", "full") not in allowed_variants:
            raise ConfigError(
                f"unsupported learning.candidate_variant for {lr['algorithm']}")
        for key in ("candidate_gate_threshold", "candidate_externality_coef",
                    "candidate_tau_tail_ms", "candidate_aux_weight",
                    "candidate_team_advantage_weight",
                    "candidate_team_queue_weight",
                    "candidate_team_drop_weight",
                    "candidate_team_control_weight",
                    "candidate_c2_advantage_alpha",
                    "candidate_c1_workload_upper_bound",
                    "candidate_label_horizon_ms"):
            defaults = {
                "candidate_c2_advantage_alpha": 0.0,
                "candidate_c1_workload_upper_bound": 1.0,
            }
            value = lr.get(key, defaults.get(key))
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) < 0:
                raise ConfigError(f"learning.{key} must be finite and >= 0")
        alpha = lr.get("candidate_c2_advantage_alpha", 0.0)
        if float(alpha) > 1.0:
            raise ConfigError(
                "learning.candidate_c2_advantage_alpha must be in [0,1]")
        if float(lr.get("candidate_c1_workload_upper_bound", 1.0)) <= 0.0:
            raise ConfigError(
                "learning.candidate_c1_workload_upper_bound must be > 0")
        load_ratio = lr.get("candidate_c1_load_ratio")
        if load_ratio is not None and (
                isinstance(load_ratio, bool)
                or not isinstance(load_ratio, (int, float))
                or not math.isfinite(float(load_ratio))
                or float(load_ratio) < 0.0):
            raise ConfigError(
                "learning.candidate_c1_load_ratio must be null or >= 0")
        if lr.get("candidate_missing_team_state_policy", "fail") not in {
                "fail", "zero_diagnostic"}:
            raise ConfigError(
                "learning.candidate_missing_team_state_policy must be "
                "'fail' or 'zero_diagnostic'")
        if int(lr.get("candidate_label_max", 0)) < 1:
            raise ConfigError("learning.candidate_label_max must be >= 1")
        age_target = lr.get("candidate_age_target_ms")
        if age_target is not None and (
                isinstance(age_target, bool)
                or not isinstance(age_target, (int, float))
                or not math.isfinite(float(age_target))
                or float(age_target) < 0.0):
            raise ConfigError("learning.candidate_age_target_ms must be null or >= 0")
        if lr.get("candidate_age_fallback") not in {"real_async", "latest_arrived", "missing"}:
            raise ConfigError("unsupported learning.candidate_age_fallback")
    if lr["agent_scope"] == "per_satellite":
        if lr["fixed_inference"] or lr["checkpoint_path"] is not None \
                or lr["resume_path"] is not None:
            raise ConfigError(
                "learning.agent_scope=per_satellite does not yet support "
                "checkpoint_path, resume_path, or fixed_inference")
    if lr["epsilon_decay_s"] <= 0:
        raise ConfigError("learning.epsilon_decay_s must be > 0")
    if not 0 <= lr["gamma"] <= 1:
        raise ConfigError("learning.gamma out of range")
    if not 0 <= lr["epsilon_end"] <= lr["epsilon_start"] <= 1:
        raise ConfigError("learning epsilon range invalid")
    for f in ("max_events", "max_entities", "max_packets"):
        if ex[f] < 1:
            raise ConfigError(f"execution.{f} must be >= 1")
    interval = ex["available_capacity_interval_s"]
    if (interval is not None and (
            isinstance(interval, bool)
            or interval < 0.01
            or not math.isfinite(interval))):
        raise ConfigError(
            "execution.available_capacity_interval_s must be null or finite and >= 0.01")
    effective_interval = interval
    topo_interval = tp["recompute_interval_s"]
    if (effective_interval is not None and topo_interval is not None):
        effective_interval = min(effective_interval, topo_interval)
    if (effective_interval is not None
            and sc["duration_s"] / effective_interval > 100_000):
        raise ConfigError(
            "execution.available_capacity_interval_s creates more than "
            "100000 sampling intervals")
    compute_delay = ex["compute_delay_s"]
    if (isinstance(compute_delay, bool) or compute_delay < 0
            or not math.isfinite(compute_delay)):
        raise ConfigError(
            "execution.compute_delay_s must be finite and >= 0")
    if ex["decision_observation_mode"] not in VALID_OBSERVATION_MODES:
        raise ConfigError(
            "execution.decision_observation_mode must be one of "
            f"{sorted(VALID_OBSERVATION_MODES)}")
    if ex["decision_observation_mode"] == "frozen" and compute_delay < 0:
        # negative delays are already rejected above; this branch keeps the
        # frozen mode's own lower bound explicit.
        raise ConfigError(
            "execution.decision_observation_mode=frozen requires "
            "execution.compute_delay_s >= 0")
    # T1-P2: zero-cost frozen is ALLOWED.  It is the diagnostic that freezes,
    # selects and commits at one simulated instant without an epsilon delay, so
    # the state-time semantics can be compared without paying a compute cost.
    # The historical refresh + zero delay path is untouched.
    node_delay = ex["node_process_delay_s"]
    if (isinstance(node_delay, bool) or node_delay < 0
            or not math.isfinite(node_delay)):
        raise ConfigError(
            "execution.node_process_delay_s must be finite and >= 0")
    servers = ex["compute_servers_per_satellite"]
    if isinstance(servers, bool) or not isinstance(servers, int) or servers < 0:
        raise ConfigError(
            "execution.compute_servers_per_satellite must be a non-negative "
            "integer")
    if servers > 0 and compute_delay <= 0:
        # Fail loud instead of silently ignoring the bound: with no computation
        # time there is nothing for a server to be busy with, so a positive
        # server count would be a configuration error rather than a no-op.
        raise ConfigError(
            "execution.compute_servers_per_satellite > 0 requires "
            "execution.compute_delay_s > 0")
    if ta["enabled"] and servers > 1:
        # Fail loud instead of silently disabling the research mechanism.
        # _processing_pool_advertisement marks multi-server work-ahead as
        # "multi_server_projection_not_encoded" (it refuses to collapse an
        # unserialized assignment to an unjustified average), so every
        # candidate would carry peer_process_s as missing, no candidate would
        # ever score complete, and all four time-alignment arms would fall back
        # to the fixed direction order while the configuration still looks
        # like a legitimate capacity knob. Three calibration cells were spent
        # this way on 2026-10-13 before the link was found.
        raise ConfigError(
            "time_alignment.enabled requires "
            "execution.compute_servers_per_satellite <= 1: the peer-processing "
            "advertisement schema cannot encode multi-server work-ahead, so "
            "every candidate would be scored incomplete and every arm would "
            "fall back to the fixed direction order. Use 1 (or 0), or disable "
            "time_alignment for this run.")
    _validate_time_alignment(ta, ar)


def _validate_time_alignment(ta: Mapping[str, Any],
                             ar: Mapping[str, Any]) -> None:
    """T1-COMPLETE P3.1: fail loud on any contradictory state-time request.

    A contradictory request (e.g. async execution mode with async_routing off)
    is rejected, never silently downgraded to a different run.
    """
    if ta["arm"] not in VALID_TIME_ARMS:
        raise ConfigError(
            f"time_alignment.arm must be one of {sorted(VALID_TIME_ARMS)}, "
            f"got {ta['arm']!r}")
    if ta["predictor"] not in VALID_PREDICTORS:
        raise ConfigError(
            f"time_alignment.predictor must be one of "
            f"{sorted(VALID_PREDICTORS)}, got {ta['predictor']!r}")
    if isinstance(ta["history_limit"], bool) or ta["history_limit"] < 1:
        raise ConfigError("time_alignment.history_limit must be >= 1")
    tie = ta["tie_sig_digits"]
    if tie is not None and (isinstance(tie, bool) or not isinstance(tie, int)
                            or not 1 <= tie <= 15):
        raise ConfigError(
            "time_alignment.tie_sig_digits must be None or an integer within "
            f"1..15, got {tie!r}")
    source = ta["state_source"]
    if source not in ("advertised", "ideal_current"):
        raise ConfigError(
            "time_alignment.state_source must be 'advertised' or "
            f"'ideal_current', got {source!r}")
    age = ta["min_observation_age_s"]
    if age is not None and (isinstance(age, bool)
                            or not isinstance(age, (int, float))
                            or not math.isfinite(age) or age < 0):
        raise ConfigError(
            "time_alignment.min_observation_age_s must be None or a finite "
            f"non-negative number, got {age!r}")
    if ta["common_rule"] not in VALID_COMMON_RULES:
        raise ConfigError(
            f"time_alignment.common_rule must be one of "
            f"{sorted(VALID_COMMON_RULES)}, got {ta['common_rule']!r}")
    # ESTIMATOR PARAMETERS.  Strictly positive and finite when set; absent means
    # "use the historical constant", which is what every pre-existing profile
    # resolves to (so their config_sha256 does not move).  A typo here used to
    # be silently absorbed by the environment reader (tau<=0 degenerated to
    # "shrink fully", tau=inf to hold_last); now it is refused before the
    # kernel exists.
    tau = ta.get("ou_tau_s")
    if tau is not None and (isinstance(tau, bool)
                            or not isinstance(tau, (int, float))
                            or not math.isfinite(tau) or tau <= 0):
        raise ConfigError(
            "time_alignment.ou_tau_s must be None or a finite positive "
            f"number, got {tau!r}")
    weight = ta.get("queue_weight")
    if weight is not None and (isinstance(weight, bool)
                               or not isinstance(weight, (int, float))
                               or not math.isfinite(weight) or weight <= 0):
        raise ConfigError(
            "time_alignment.queue_weight must be None or a finite positive "
            f"number, got {weight!r}")
    if tau is not None and ta["predictor"] != "ou_shrink":
        raise ConfigError(
            "time_alignment.ou_tau_s is only meaningful for "
            f"predictor='ou_shrink', got {ta['predictor']!r}; an unused "
            "estimator parameter would silently not enter the run")
    horizon = ta["common_horizon_s"]
    if ta["common_rule"] == "fixed_horizon":
        if (horizon is None or isinstance(horizon, bool)
                or not isinstance(horizon, (int, float))
                or not math.isfinite(horizon) or horizon < 0):
            raise ConfigError(
                "time_alignment.common_horizon_s must be a finite, non-negative "
                "number when common_rule=fixed_horizon")
    elif horizon is not None:
        raise ConfigError(
            "time_alignment.common_horizon_s may only be set when "
            "common_rule=fixed_horizon")
    mode = ta["execution_mode"]
    if mode not in VALID_EXECUTION_MODES:
        raise ConfigError(
            f"time_alignment.execution_mode must be one of "
            f"{sorted(VALID_EXECUTION_MODES)}, got {mode!r}")
    is_async = mode in ("async_point", "async_window")
    if is_async and not ar["enabled"]:
        raise ConfigError(
            f"time_alignment.execution_mode={mode} requires "
            "async_routing.enabled=true")
    if bool(ar["enabled"]) and not is_async:
        raise ConfigError(
            "async_routing.enabled=true requires "
            "time_alignment.execution_mode async_point or async_window")
    ttl = ta["per_flow_ttl_s"]
    if (isinstance(ttl, bool) or not isinstance(ttl, (int, float))
            or not math.isfinite(ttl) or ttl <= 0):
        raise ConfigError("time_alignment.per_flow_ttl_s must be > 0")
    qd = ta["query_delay_s"]
    if (isinstance(qd, bool) or not isinstance(qd, (int, float))
            or not math.isfinite(qd) or qd < 0):
        raise ConfigError(
            "time_alignment.query_delay_s must be finite and >= 0")
    for name in ("update_interval_s", "valid_window_s"):
        v = ar[name]
        if (isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) or v <= 0):
            raise ConfigError(f"async_routing.{name} must be finite and > 0")
    install = ar["install_delay_s"]
    if (isinstance(install, bool) or not isinstance(install, (int, float))
            or not math.isfinite(install) or install < 0):
        raise ConfigError(
            "async_routing.install_delay_s must be finite and >= 0")
    bins = ar["window_bins"]
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ConfigError("async_routing.window_bins must be a positive integer")
    if mode == "async_point" and bins != 1:
        raise ConfigError(
            "async_point forces a single window bin; async_routing.window_bins "
            "must be 1")
    pending = ar["max_pending_per_scope"]
    if isinstance(pending, bool) or not isinstance(pending, int) or pending < 1:
        raise ConfigError(
            "async_routing.max_pending_per_scope must be >= 1")
    if ar["trigger"] not in VALID_ASYNC_TRIGGERS:
        raise ConfigError(
            f"async_routing.trigger must be one of "
            f"{sorted(VALID_ASYNC_TRIGGERS)}, got {ar['trigger']!r}")


# The demand fields defaulted since identity/v2 (Task 1 global scene and
# research-deadline contract)
# contract).  The frozen v2 builder removes exactly these after config
# resolution so an old v2 receipt can be reconstructed byte-for-byte.
V2_REMOVED_DEMAND_FIELDS = (
    "temporal_model",
    "utc_start_hour",
    "population_destination_sampler",
    "destination_rejection_max_draws",
    "nested_master_offered_mbps",
    # Added after the frozen v2 trace identity; this must not alter
    # reconstruction of pre-research-D receipts.
    "research_deadline_s",
)


def _trace_identity_payload(resolved: dict, identity_version: str,
                            removed_demand_fields=()) -> dict:
    c = resolved["config"]
    demand = copy.deepcopy(c["demand"])
    emission_end = demand.pop("emission_end_s")
    if emission_end is None:
        emission_end = c["scenario"]["duration_s"]
    # Preserve the historical trace identity for configs using the new
    # default (start=0, no regional filter). Non-default values remain bound
    # into the identity because they change the generated endpoint/demand set.
    if demand.get("emission_start_s") == 0:
        demand.pop("emission_start_s")
    endpoints = copy.deepcopy(c["endpoints"])
    if endpoints.get("region_lat_bounds_deg") is None \
            and endpoints.get("region_lon_bounds_deg") is None:
        endpoints.pop("region_lat_bounds_deg", None)
        endpoints.pop("region_lon_bounds_deg", None)
    for field in removed_demand_fields:
        demand.pop(field, None)
    return {
        "identity_version": identity_version,
        "config_version": resolved["version"],
        "scenario": {"emission_end_s": emission_end,
                     "seed": c["scenario"]["seed"]},
        "endpoints": endpoints,
        "demand": demand,
        "execution": {"max_packets": c["execution"]["max_packets"]},
    }


def trace_identity_payload_v2(resolved: dict) -> dict:
    """Frozen identity/v2 builder.

    Removes the demand fields defaulted after the frozen v2 identity
    contract after config resolution, so a v2 receipt compiled before those
    fields existed still reconstructs byte-for-byte."""
    return _trace_identity_payload(
        resolved, TRACE_IDENTITY_VERSION_V2, V2_REMOVED_DEMAND_FIELDS)


def trace_identity_payload(resolved: dict) -> dict:
    """The v3 trace identity payload for new compilations.

    The exact config scope that determines trace bytes / compile bounds.
    Two mechanism arms (routing policy, access, links, control plane,
    learning, outputs, operational execution limits) MUST consume the same
    immutable trace, so none of them appear here. Included:
      - trace identity/schema versions;
      - effective demand.emission_end_s and scenario.seed (demand RNG);
      - the full endpoints group (grid, aggregation, sites);
      - the full demand group (generator parameters, csv/mlab inputs by path);
      - execution.max_packets (the compile-time bound).
    `scenario.geometry_epoch_s` is deliberately absent: it changes the
    geometry phase, never the trace bytes.
    """
    return _trace_identity_payload(resolved, TRACE_IDENTITY_VERSION)


def legacy_trace_identity_payload(resolved: dict) -> dict:
    """Rebuild the closed v1 trace identity contract for old manifests."""
    c = resolved["config"]
    demand = copy.deepcopy(c["demand"])
    demand.pop("emission_end_s", None)
    # These optional demand fields were added after the frozen v1/v2
    # identities. Their defaults must not change reconstruction of old runs.
    for field in V2_REMOVED_DEMAND_FIELDS:
        demand.pop(field, None)
    return {
        "identity_version": TRACE_IDENTITY_VERSION_V1,
        "config_version": resolved["version"],
        "scenario": {"duration_s": c["scenario"]["duration_s"],
                      "seed": c["scenario"]["seed"]},
        "endpoints": c["endpoints"],
        "demand": demand,
        "execution": {"max_packets": c["execution"]["max_packets"]},
    }


def trace_identity_sha256_v2(resolved: dict, input_sha256: str = "") -> str:
    """SHA256 of the frozen identity/v2 payload plus the demand input content
    hash.  Used to verify persisted v2 contracts; produces the exact legacy
    v2 hash for configs resolved under the Task 1 contract."""
    payload = trace_identity_payload_v2(resolved)
    payload["input_sha256"] = input_sha256
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def trace_identity_sha256(resolved: dict, input_sha256: str = "") -> str:
    """SHA256 of the trace identity payload plus the demand input content
    hash (csv/mlab file bytes; empty for synthetic modes)."""
    payload = trace_identity_payload(resolved)
    payload["input_sha256"] = input_sha256
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def legacy_trace_identity_sha256(resolved: dict, input_sha256: str = "") -> str:
    payload = legacy_trace_identity_payload(resolved)
    payload["input_sha256"] = input_sha256
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def demand_sha256(resolved: dict) -> str:
    """DEPRECATED alias for trace_identity_sha256(resolved) without an input
    hash. Kept only so frozen external probe scripts referencing the old
    ambiguous name still execute; all new code must use
    trace_identity_sha256, and receipts/manifests bind the new name."""
    return trace_identity_sha256(resolved)


def resolve_config(
    user: Mapping[str, Any] | None = None,
    profile: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve defaults -> profile -> user -> overrides into one canonical config.

    Returns a dict with keys: version, config (canonical dict), canonical_json, sha256.
    """
    user = user or {}
    overrides = overrides or {}
    for src, label in ((user, "config"), (overrides, "overrides")):
        unknown_top = set(src) - set(SCHEMA)
        if unknown_top:
            raise ConfigError(f"{label}: unknown top-level groups {sorted(unknown_top)}")
    merged = copy.deepcopy(DEFAULTS)
    if profile is not None:
        if profile not in PROFILES:
            raise ConfigError(f"unknown profile {profile!r}; available: {sorted(PROFILES)}")
        merged = _deep_merge(merged, PROFILES[profile])
    merged = _deep_merge(merged, user)
    merged = _deep_merge(merged, overrides)
    for group, values in merged.items():
        _check_group(group, values)
    _check_finite(merged)
    _validate_semantics(merged)
    canonical_json = json.dumps(merged, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return {
        "version": CONFIG_SCHEMA_VERSION,
        "config": merged,
        "canonical_json": canonical_json,
        "sha256": sha,
    }


def load_config_file(path: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.load(fh, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    raw = dict(raw)
    profile = raw.pop("profile", None)
    version = raw.pop("config_version", CONFIG_SCHEMA_VERSION)
    if version != CONFIG_SCHEMA_VERSION:
        raise ConfigError(f"unsupported config_version {version!r}")
    return resolve_config(raw, profile=profile)
