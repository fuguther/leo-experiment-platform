"""Reproducible, resumable experiment scheduling for the LEO fast platform.

This module is deliberately a thin orchestration layer above the accepted
``leo_fast`` APIs.  Scenario construction goes through
``leo_fast.scenarios.build_scenario(name, scale, seed, **overrides)``; analytic
runs use ``leo_fast.runner.run_policy``; training uses one continuing trainer
with independent ``Simulation`` objects per episode; and all final evaluation
uses a frozen CPU trainer loaded from a complete checkpoint.

The CLI never contains an implicit experiment.  It requires an explicit strict
JSON plan and an explicit output directory.  Receipts are terminal, atomically
written, checksum-protected evidence (not authenticated evidence), and only a
successfully completed receipt whose checkpoint artifacts still verify is
resumed.  Resume granularity is terminal job-level only: an interrupted training
job restarts from episode zero rather than resuming mid-episode.  Source and
build manifests are caller-attested local checksum records only; they are not
cryptographic authentication.
"""
from __future__ import annotations

import argparse
import copy
import csv
import errno
import fcntl
import hashlib
import importlib
import inspect
import io
import json
import math
import multiprocessing
import os
import platform
import re
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

from leo_fast.evaluation_inputs import Packed, frozen_inputs, stage

MAX_WORKERS = 16
MAX_EVALUATION_WORKERS = 24
MEMORY_BUDGET_IDENTITY_NAME = "worker-memory-budget.json"
MEMORY_BUDGET_GATE_NAME = "worker-memory-budget.lock"
MEMORY_BUDGET_SLOT_NAME = "worker-memory-slots.lock"
LEGACY_MEMORY_BUDGET_LOCK_NAME = "worker-memory.reservations"
MEMORY_BUDGET_SCHEMA = "leo-fast-worker-memory-budget-slot/v1"
MEMORY_BUDGET_POLL_S = 0.1
SCHEMA_VERSION = "leo-fast-experiment-runner-v1"
PLAN_SCHEMA = "leo-fast-experiment-plan-v1"
RECEIPT_SCHEMA = "leo-fast-experiment-receipt-v1"
SOURCE_MANIFEST_SCHEMA = "leo-fast-source-manifest-v1"
BUILD_RECEIPT_SCHEMA = "leo-fast-native-build-receipt-v1"
STEADY_ISL_ATTRIBUTION = "routing_comparison_requires_steady_isl_bottleneck"
STEADY_S3_ATTRIBUTION = "s3_bottleneck_steady_emission_cohort"
MAX_STEADY_IN_FLIGHT_RATE = 0.10
# Network-bound cells in the measured matrix start at 13,662 ISL drops; the
# smallest accepted cell had 727. A floor between them keeps a handful of stray
# drops on an idle link from reading as congestion.
MIN_ISL_DROPS_CONSTRAINT = 2000
SUPPORTED_SCENARIOS = tuple(f"S{index}" for index in range(1, 11))
SCENARIO_NAMES = (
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
SUPPORTED_SCALES = (
    "tier1_66",
    "tier1p5_288",
    "tier1p5_588",
    "tier2_1584",
    "tier2p5_kuiper1156",
    "tier3_tle",
)
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)
ANALYTIC_ROUTE_BY_COHORT_SUFFIX: dict[str, str] = {
    "shortest_hop": "shortest_hop",
    "shortest_delay": "shortest_delay",
    "flowlet_ecmp": "flowlet_ecmp",
    "ddv": "ddv",
    "ti_lfa_srdt": "ti_lfa_srdt",
    "brace_control": "brace_control",
    "elb_transition_control": "elb_transition_control",
    "shortest_propagation": "shortest_propagation",
    "ddv_causal_pred": "ddv_causal_pred",
    "ddv_loop_escape": "ddv_loop_escape",
    "wide_corridor": "wide_corridor",
}
TRAINING_COHORT_CONTRACTS: dict[str, dict[str, Any]] = {
    "ddqn_mlp": {
        "routing": "learned",
        "observations": ("flat_mean", "flat_edge_slots"),
        "policy_modes": frozenset({"q_greedy"}),
    },
    "ddqn_gat": {
        "routing": "learned",
        "observations": ("gat",),
        "policy_modes": frozenset({"q_greedy"}),
    },
    "primal_cvar": {
        "routing": "primal_cvar",
        "observations": ("flat_mean", "flat_edge_slots", "gat"),
        "policy_modes": frozenset({"q_greedy", "stochastic_logits"}),
    },
}
for _level in ("a", "b1", "b2", "b3"):
    TRAINING_COHORT_CONTRACTS[f"edge_tree_{_level}"] = {
        "routing": "learned",
        "observations": ("edge_tree",),
        "policy_modes": frozenset({"q_greedy"}),
        "edge_level": _level,
    }
for _cohort in ("edge_tree", "edge_tree_b0", "edge_tree_ddv_reledge", "edge_tree_full"):
    TRAINING_COHORT_CONTRACTS[_cohort] = {
        "routing": "learned",
        "observations": ("edge_tree",),
        "policy_modes": frozenset({"q_greedy"}),
        "edge_level": None if _cohort == "edge_tree" else "b3",
    }

for _layers in (1, 2, 3):
    TRAINING_COHORT_CONTRACTS[f"ddqn_gat_l{_layers}"] = {
        **TRAINING_COHORT_CONTRACTS["ddqn_gat"], "gat_layers": _layers,
    }
TRUST_SEMANTICS = "caller_attested_local_checksum_only_not_authentication"
REQUIRED_SOURCE_MANIFEST_PATHS = (
    "leo_fast/__init__.py",
    "leo_fast/experiment_runner.py",
    "leo_fast/evaluation_inputs.py",
    "leo_fast/config.py",
    "leo_fast/runner.py",
    "leo_fast/trainer.py",
    "leo_fast/models.py",
    "leo_fast/scenarios.py",
    "leo_fast/primal_trainer.py",
    "leo_fast/ephemeris.py",
    "leo_fast/design.py",
    "leo_fast/benchmark.py",
    "configs/benchmark.json",
    "leo_fast/pool.py",
)


class ExperimentRunnerError(RuntimeError):
    """Base class for explicit experiment orchestration failures."""


class PlanError(ValueError):
    """Raised for a malformed, ambiguous, or non-reproducible plan."""


class ReceiptError(ExperimentRunnerError):
    """Raised when a checksum-sealed receipt cannot be safely resumed.

    Receipts carry an unkeyed SHA-256 checksum for corruption detection.  That
    checksum is deliberately not described as authentication and must not be
    treated as protection against a writer who can replace both the receipt and
    its checksum.
    """


class ConservationError(ExperimentRunnerError):
    """Raised when packet or bit conservation is not exact."""


class EvaluationInvariantError(ExperimentRunnerError):
    """Raised when a frozen evaluation performs an update or mutates weights."""


MetricDirection = str
METRIC_DIRECTIONS: dict[str, MetricDirection] = {
    # Native RunSummary fields.
    "end_s": "neutral",
    "events": "neutral",
    "peak_live_packets": "neutral",
    "peak_pending_events": "neutral",
    "held_policy_calls": "neutral",
    "held_policy_miss_reuses": "neutral",
    "decisions": "neutral",
    "transitions": "neutral",
    "training_batches": "neutral",
    "mean_delay_s": "lower",
    "p50_delay_s": "lower",
    "p95_delay_s": "lower",
    "p99_delay_s": "lower",
    "max_delay_s": "lower",
    "mean_queue_s": "lower",
    "mean_propagation_s": "lower",
    "max_utilization": "lower",
    "mean_utilization": "neutral",
    "load_balance_jain": "higher",
    "mean_hops": "lower",
    "goodput_bps": "higher",
    "reordering_rate": "lower",
    "head_drop_evictions": "lower",
    "head_drop_bits": "lower",
    "flowlet_reuses": "neutral",
    "steady_delivery_rate": "higher",
    "steady_emitted_packets": "neutral",
    "steady_isl_queue_drops": "neutral",
    "steady_access_queue_drops": "neutral",
    "steady_shared_gateway_queue_full": "lower",
    "first_steady_isl_queue_drop_s": "neutral",
    "first_steady_shared_gateway_drop_s": "neutral",
    "steady_max_isl_utilization": "neutral",
    "steady_in_system_at_stop_packets": "neutral",
    "steady_in_system_at_stop_rate": "neutral",
    "filtered_delay_s": "lower",
    "filtered_delay_served_s": "lower",
    "cvar_delay_s": "lower",
    "ecn_marked_rate": "neutral",
    "mean_proc_wait_s": "lower",
    "proc_wait_p99_s": "lower",
    "tail200_delay_slope": "lower",
    "tail200_slope_t_stat": "lower",
    "mean_path_stretch": "lower",
    "route_churn_per_flow_s": "lower",
    "rl_fallback_rate": "neutral",
    "hybrid_table_decisions": "neutral",
    "rl_fallback_attempts": "neutral",
    "rl_actual_inferences": "neutral",
    "access_handover_count": "neutral",
    "max_isl_utilization": "neutral",
    "isl_head_drop_evictions": "lower",
    "shared_gateway_queue_full": "lower",
    "first_isl_queue_drop_s": "neutral",
    "first_shared_gateway_drop_s": "neutral",
    "elephant_delivery_rate": "higher",
    "elephant_mean_fct_s": "lower",
    "elephant_p99_delay_s": "lower",
    "mice_delivery_rate": "higher",
    "mice_mean_fct_s": "lower",
    "mice_p99_delay_s": "lower",
    # Training log fields.  These are aggregated across training updates and
    # retained per episode; they are not used as seed-level cohort samples.
    "loss": "lower",
    "q_loss": "lower",
    "cost_loss": "lower",
    "actor_loss": "lower",
    "q_mean": "higher",
    "q_max": "higher",
    "target_q_mean": "higher",
    "entropy": "higher",
    "lam": "neutral",
    "lambda": "neutral",
    "alpha": "neutral",
    "cvar_est": "lower",
}
_TRAIN_METRIC_KEYS = (
    "loss",
    "q_loss",
    "cost_loss",
    "actor_loss",
    "q_mean",
    "q_max",
    "target_q_mean",
    "entropy",
    "lam",
    "lambda",
    "alpha",
    "cvar_est",
)
_VALIDATION_METRIC_KEYS = (
    "steady_delivery_rate",
    "filtered_delay_s",
    "cvar_delay_s",
)
_EXPECTED_T_95 = {
    1: 12.7062047364,
    2: 4.3026527297,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818356,
    6: 2.4469118511,
    7: 2.3646242516,
    8: 2.3060041352,
    9: 2.2621571629,
    10: 2.2281388520,
    11: 2.2009851601,
    12: 2.1788128297,
    13: 2.1603686565,
    14: 2.1447866879,
    15: 2.1314495456,
    16: 2.1199052992,
    17: 2.1098155778,
    18: 2.1009220402,
    19: 2.0930240544,
    20: 2.0859634473,
    21: 2.0796138447,
    22: 2.0738730679,
    23: 2.0686576104,
    24: 2.0638985616,
    25: 2.0595385528,
    26: 2.0555294386,
    27: 2.0518305165,
    28: 2.0484071418,
    29: 2.0452296421,
    30: 2.0422724563,
}


class NativeSummary(TypedDict, total=False):
    """Typed view of the native binding's ``Simulation.finalize()`` dictionary."""

    probe_trace: dict[str, Any]
    end_s: float
    events: int
    peak_live_packets: int
    peak_pending_events: int
    decisions: int
    transitions: int
    training_batches: int
    mean_delay_s: float
    p50_delay_s: float
    p95_delay_s: float
    p99_delay_s: float
    max_delay_s: float
    mean_queue_s: float
    mean_propagation_s: float
    max_utilization: float
    mean_utilization: float
    load_balance_jain: float
    mean_hops: float
    goodput_bps: float
    reordering_rate: float
    head_drop_evictions: int
    head_drop_bits: int
    flowlet_reuses: int
    steady_delivery_rate: float
    steady_emitted_packets: int
    steady_in_system_at_stop_packets: int
    steady_isl_queue_drops: int
    steady_access_queue_drops: int
    steady_shared_gateway_queue_full: int
    first_steady_isl_queue_drop_s: float
    first_steady_shared_gateway_drop_s: float
    steady_max_isl_utilization: float
    held_policy_calls: int
    held_policy_miss_reuses: int
    steady_in_system_at_stop_rate: float
    filtered_delay_s: float
    filtered_delay_served_s: float
    cvar_delay_s: float
    ecn_marked_rate: float
    mean_proc_wait_s: float
    proc_wait_p99_s: float
    tail200_delay_slope: float
    tail200_slope_t_stat: float
    mean_path_stretch: float
    route_churn_per_flow_s: float
    rl_fallback_rate: float
    hybrid_table_decisions: int
    rl_fallback_attempts: int
    rl_actual_inferences: int
    access_handover_count: int
    max_isl_utilization: float
    isl_head_drop_evictions: int
    shared_gateway_queue_full: int
    first_isl_queue_drop_s: float
    first_shared_gateway_drop_s: float
    elephant_delivery_rate: float
    elephant_mean_fct_s: float
    elephant_p99_delay_s: float
    mice_delivery_rate: float
    mice_mean_fct_s: float
    mice_p99_delay_s: float
    ledger: dict[str, Any]
    control: dict[str, Any]


class RunReceipt(TypedDict, total=False):
    """Stable terminal receipt shape.  Non-finite floats are tagged on disk."""

    schema_version: str
    status: str
    job_id: str
    recipe_id: str
    identity: dict[str, Any]
    provenance: dict[str, Any]
    metadata: dict[str, Any]
    started_at_utc: str
    finished_at_utc: str
    wall_s: float
    integrity_hash: str
    integrity_semantics: str
    integrity: dict[str, Any]
    recipe_identity: dict[str, Any]
    summary: NativeSummary
    episodes: list[dict[str, Any]]
    validation_history: list[dict[str, Any]]
    final_evaluation: list[dict[str, Any]]
    checkpoints: dict[str, Any]
    training: dict[str, Any]
    error: dict[str, Any]


@dataclass(frozen=True, slots=True)
class JobSpec:
    kind: str
    cohort: str
    scenario: str
    scale: str
    seed: int
    arm: str = "default"
    overrides: Mapping[str, Any] = field(default_factory=dict)
    config_overrides: Mapping[str, Any] = field(default_factory=dict)
    device: str = "cpu"
    measurement_premise: str | None = None
    fixed_mix_load: Mapping[str, Any] | None = None
    episode_cases: tuple[ScenarioCase, ...] = ()
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    checkpoint_role: str | None = None
    origin_commit: str | None = None
    origin_plan_sha256: str | None = None

    def as_mapping(self) -> dict[str, Any]:
        payload = {
            "kind": self.kind,
            "cohort": self.cohort,
            "scenario": self.scenario,
            "scale": self.scale,
            "seed": self.seed,
            "arm": self.arm,
            "overrides": _jsonable(self.overrides),
            "config_overrides": _jsonable(self.config_overrides),
            "device": self.device,
        }
        if self.measurement_premise is not None:
            payload["measurement_premise"] = self.measurement_premise
        if self.fixed_mix_load is not None:
            payload["fixed_mix_load"] = dict(self.fixed_mix_load)
        if self.episode_cases:
            payload["episode_cases"] = [case.as_mapping() for case in self.episode_cases]
        for field_name in (
            "checkpoint_path",
            "checkpoint_sha256",
            "checkpoint_role",
            "origin_commit",
            "origin_plan_sha256",
        ):
            field_value = getattr(self, field_name)
            if field_value is not None:
                payload[field_name] = field_value
        return payload


@dataclass(frozen=True, slots=True)
class TrainingSpec:
    max_episodes: int
    validation_every: int
    min_episodes: int
    patience: int
    min_delta: float
    stopping_metric: str
    stopping_direction: MetricDirection
    batch_size: int | None = None
    max_grad_updates_per_episode: int = 0
    replay_persistence: str = "auto_legacy"

    def carries_replay(self, job: JobSpec, learning: Mapping[str, Any]) -> bool:
        if self.replay_persistence != "auto_legacy":
            return self.replay_persistence == "carry"
        return (
            bool(job.episode_cases)
            or int(learning.get("replay_insert_stride", 1)) > 1
            or float(learning.get("survival_kappa_per_s", 0.0)) > 0.0
            or float(learning.get("externality_price_per_s", 0.0)) > 0.0
        )

    def as_mapping(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "max_episodes": self.max_episodes,
            "validation_every": self.validation_every,
            "min_episodes": self.min_episodes,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "stopping_metric": self.stopping_metric,
            "stopping_direction": self.stopping_direction,
            "batch_size": self.batch_size,
        }
        if self.replay_persistence != "auto_legacy":
            payload["replay_persistence"] = self.replay_persistence
        if self.max_grad_updates_per_episode > 0:
            payload["max_grad_updates_per_episode"] = self.max_grad_updates_per_episode
        return payload


@dataclass(frozen=True, slots=True)
class OodSpec:
    scenario: str
    scale: str | None = None
    arm: str = "default"
    overrides: Mapping[str, Any] = field(default_factory=dict)
    config_overrides: Mapping[str, Any] = field(default_factory=dict)

    def as_mapping(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "scale": self.scale,
            "arm": self.arm,
            "overrides": _jsonable(self.overrides),
            "config_overrides": _jsonable(self.config_overrides),
        }


@dataclass(frozen=True, slots=True)
class ScenarioCase:
    name: str
    scenario: OodSpec

    def as_mapping(self) -> dict[str, Any]:
        return {"name": self.name, **self.scenario.as_mapping()}


@dataclass(frozen=True, slots=True)
class ExperimentPlan:
    name: str
    source_commit: str
    jobs: tuple[JobSpec, ...]
    train_seeds: tuple[int, ...] = ()
    validation_seeds: tuple[int, ...] = ()
    eval_seeds: tuple[int, ...] = ()
    training: TrainingSpec | None = None
    ood: OodSpec | None = None
    metric_directions: Mapping[str, MetricDirection] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    evaluation_cases: tuple[ScenarioCase, ...] = ()
    priority: int = 1
    evaluation_workers: int = 1
    challenge_last: bool = False
    challenge_only: bool = False
    validation_cases: tuple[ScenarioCase, ...] = ()
    validation_points: tuple[int, ...] = ()
    validation_limits: Mapping[str, float] = field(default_factory=dict)

    def as_mapping(self) -> dict[str, Any]:
        payload = {
            "schema_version": PLAN_SCHEMA,
            "name": self.name,
            "source_commit": self.source_commit,
            "jobs": [job.as_mapping() for job in self.jobs],
            "train_seeds": list(self.train_seeds),
            "validation_seeds": list(self.validation_seeds),
            "eval_seeds": list(self.eval_seeds),
            "training": None if self.training is None else self.training.as_mapping(),
            "ood": None if self.ood is None else self.ood.as_mapping(),
            "metric_directions": dict(self.metric_directions),
            "metadata": _jsonable(self.metadata),
        }
        if self.evaluation_cases:
            payload["evaluation_cases"] = [case.as_mapping() for case in self.evaluation_cases]
        if self.validation_cases:
            payload["validation_cases"] = [case.as_mapping() for case in self.validation_cases]
            payload["validation_limits"] = dict(self.validation_limits)
        if self.validation_points:
            payload["validation_points"] = list(self.validation_points)
        if self.challenge_only:
            payload["challenge_only"] = True
        if self.challenge_last:
            payload["challenge_last"] = True
        if self.priority != 1:
            payload["execution"] = {"priority": self.priority}
        if self.evaluation_workers != 1:
            payload["evaluation_workers"] = self.evaluation_workers
        return payload


# ---------------------------------------------------------------------------
# Strict, reversible JSON helpers


def _encode_nonfinite(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _encode_nonfinite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_nonfinite(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value):
            return {"$float": "nan"}
        if math.isinf(value):
            return {"$float": "inf" if value > 0 else "-inf"}
    return value


def _decode_nonfinite(value: Any) -> Any:
    if isinstance(value, Mapping):
        if set(value) == {"$float"} and value["$float"] in ("inf", "-inf", "nan"):
            token = value["$float"]
            if token == "inf":
                return float("inf")
            if token == "-inf":
                return float("-inf")
            return float("nan")
        return {str(key): _decode_nonfinite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_nonfinite(item) for item in value]
    return value


def _jsonable(value: Any) -> Any:
    """Materialize trusted native/scientific values without lossy coercion."""

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "as_mapping") and callable(value.as_mapping):
        return _jsonable(value.as_mapping())
    if hasattr(value, "tolist") and callable(value.tolist):
        return _jsonable(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        return _jsonable(value.item())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON-materializable")


def _canonical_json(value: Any) -> str:
    encoded = _encode_nonfinite(_jsonable(value))
    return json.dumps(encoded, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_json_bytes(data: bytes, label: str) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {exc}") from exc

    def reject_constant(token: str) -> None:
        raise ValueError(f"non-standard JSON constant {token!r}; use $float tags")

    try:
        return _decode_nonfinite(json.loads(text, parse_constant=reject_constant))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc


def _load_json(path: str | Path) -> Any:
    return _parse_json_bytes(Path(path).read_bytes(), str(path))


def _atomic_write_bytes(path: str | Path, data: bytes, *, mode: int = 0o444) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as stream:
            temporary = stream.name
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        temporary = None
        os.chmod(destination, mode)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _atomic_write_json(path: str | Path, value: Any, *, mode: int = 0o444) -> None:
    payload = json.dumps(
        _encode_nonfinite(_jsonable(value)),
        sort_keys=True,
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    _atomic_write_bytes(path, payload, mode=mode)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _worker_memory_metadata(*, pooled_worker: bool) -> dict[str, Any]:
    try:
        import resource
    except ImportError:  # pragma: no cover - supported runners are Linux/macOS
        return {
            "worker_process_lifetime_peak_rss_mib": None,
            "worker_process_lifetime_peak_rss_raw": None,
            "worker_process_lifetime_peak_rss_raw_unit": "unavailable",
            "pooled_worker": pooled_worker,
            "measurement_scope": "worker_process_lifetime_peak",
            "pooled_worker_peak_is_lifetime_not_per_task": True,
        }
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        raw_unit = "bytes"
        divisor = 1024.0 * 1024.0
    elif sys.platform.startswith("linux"):
        raw_unit = "KiB"
        divisor = 1024.0
    else:  # pragma: no cover - explicit unknown instead of guessing
        raw_unit = "unknown"
        divisor = None
    return {
        "worker_process_lifetime_peak_rss_mib": None if divisor is None else raw / divisor,
        "worker_process_lifetime_peak_rss_raw": raw,
        "worker_process_lifetime_peak_rss_raw_unit": raw_unit,
        "pooled_worker": pooled_worker,
        "measurement_scope": "worker_process_lifetime_peak",
        "pooled_worker_peak_is_lifetime_not_per_task": True,
    }


# ---------------------------------------------------------------------------
# Strict plan parsing


def _strict_fields(value: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise PlanError(f"{label} has unknown fields: {', '.join(unknown)}")
    missing = sorted(allowed - set(value))
    # Callers supply the required subset explicitly; this function only rejects
    # unknown fields.  Missing-field checks remain context-specific.


def _int_field(value: Any, label: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise PlanError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise PlanError(f"{label} must be >= {minimum}")
    return value


def _exact_int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an exact int, got {type(value).__name__}")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    result = _exact_int(value, label)
    if result < 0:
        raise ValueError(f"{label} must be non-negative, got {result}")
    return result


def _required_attr(value: Any, name: str, label: str) -> Any:
    if not hasattr(value, name):
        raise PlanError(f"{label} is missing required attribute {name!r}")
    return getattr(value, name)


def _float_field(value: Any, label: str, *, minimum: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise PlanError(f"{label} must be a finite number")
    result = float(value)
    if minimum is not None and result < minimum:
        raise PlanError(f"{label} must be >= {minimum}")
    return result


def _string_field(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlanError(f"{label} must be a non-empty string")
    return value


def _mapping_field(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PlanError(f"{label} must be a mapping")
    return copy.deepcopy(dict(value))


def _seed_list(value: Any, label: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise PlanError(f"{label} must be a sequence of integers")
    result = tuple(_int_field(item, f"{label}[{index}]", minimum=0) for index, item in enumerate(value))
    if len(set(result)) != len(result):
        raise PlanError(f"{label} must be unique")
    return result


def _parse_job(raw: Any, index: int) -> JobSpec:
    value = _mapping_field(raw, f"jobs[{index}]")
    allowed = {
        "kind",
        "cohort",
        "scenario",
        "scale",
        "seed",
        "arm",
        "overrides",
        "config_overrides",
        "device",
        "measurement_premise",
        "fixed_mix_load",
        "episode_cases",
        "checkpoint_path",
        "checkpoint_sha256",
        "checkpoint_role",
        "origin_commit",
        "origin_plan_sha256",
    }
    _strict_fields(value, allowed, f"jobs[{index}]")
    required = {"kind", "cohort", "scenario", "scale", "seed"}
    missing = sorted(required - set(value))
    if missing:
        raise PlanError(f"jobs[{index}] is missing fields: {', '.join(missing)}")
    kind = _string_field(value["kind"], f"jobs[{index}].kind")
    if kind not in ("analytic", "train", "frozen_eval"):
        raise PlanError(f"jobs[{index}].kind must be analytic, train or frozen_eval")
    scenario = _string_field(value["scenario"], f"jobs[{index}].scenario")
    if scenario not in SCENARIO_NAMES:
        raise PlanError(f"jobs[{index}].scenario is not one of {SCENARIO_NAMES}")
    scale = _string_field(value["scale"], f"jobs[{index}].scale")
    if scale not in SUPPORTED_SCALES:
        raise PlanError(f"jobs[{index}].scale must be one of {SUPPORTED_SCALES}")
    seed = _int_field(value["seed"], f"jobs[{index}].seed", minimum=0)
    arm = _string_field(value.get("arm", "default"), f"jobs[{index}].arm")
    overrides = _mapping_field(value.get("overrides", {}), f"jobs[{index}].overrides")
    config_overrides = _mapping_field(
        value.get("config_overrides", {}), f"jobs[{index}].config_overrides"
    )
    if "seed" in overrides:
        raise PlanError(f"jobs[{index}].overrides must not override the explicit seed")
    if "seed" in config_overrides:
        raise PlanError(f"jobs[{index}].config_overrides must not override the explicit seed")
    device = _string_field(value.get("device", "cpu"), f"jobs[{index}].device")
    if device != "cpu" and not device.startswith("cuda"):
        raise PlanError(f"jobs[{index}].device must be cpu or cuda[:index]")
    if kind == "analytic" and device != "cpu":
        raise PlanError(f"jobs[{index}] analytic execution requires device=cpu")
    if kind == "frozen_eval" and device != "cpu":
        raise PlanError(f"jobs[{index}] frozen_eval execution requires device=cpu")
    measurement_premise = value.get("measurement_premise")
    if measurement_premise is not None:
        measurement_premise = _string_field(
            measurement_premise, f"jobs[{index}].measurement_premise"
        )
        if kind != "analytic":
            raise PlanError(f"jobs[{index}].measurement_premise is only valid for analytic jobs")
        if measurement_premise != "routing_isl_bottleneck":
            raise PlanError(
                f"jobs[{index}].measurement_premise must be routing_isl_bottleneck"
            )
        if scenario == "S3_regional_surge":
            raise PlanError(
                f"jobs[{index}] S3 uses declared-arm eligibility and cannot use "
                "the generic routing ISL premise"
            )
    cohort = _string_field(value["cohort"], f"jobs[{index}].cohort")
    if kind == "analytic" and _analytic_route_suffix(cohort) is None:
        raise PlanError(
            f"jobs[{index}].cohort={cohort!r} has no recognized analytic routing suffix; "
            f"choices={tuple(sorted(ANALYTIC_ROUTE_BY_COHORT_SUFFIX))}"
        )
    if kind in ("train", "frozen_eval") and cohort not in TRAINING_COHORT_CONTRACTS:
        raise PlanError(
            f"jobs[{index}].cohort={cohort!r} is not a recognized training cohort; "
            f"choices={tuple(sorted(TRAINING_COHORT_CONTRACTS))}"
        )
    fixed_mix_load = value.get("fixed_mix_load")
    if fixed_mix_load is not None:
        label = f"jobs[{index}].fixed_mix_load"
        fixed_mix_load = _mapping_field(fixed_mix_load, label)
        _strict_fields(fixed_mix_load, {"reference", "rho"}, label)
        fixed_mix_load = {
            "reference": _string_field(fixed_mix_load.get("reference"), f"{label}.reference"),
            "rho": _float_field(fixed_mix_load.get("rho"), f"{label}.rho"),
        }
        if fixed_mix_load["rho"] <= 0.0:
            raise PlanError(f"{label}.rho must be positive")
    episode_cases = _parse_scenario_cases(value.get("episode_cases", []), "episode_cases")
    if episode_cases and (kind != "train" or cohort not in TRAINING_COHORT_CONTRACTS):
        raise PlanError("episode_cases require a recognized training cohort")
    checkpoint_path = value.get("checkpoint_path")
    checkpoint_sha256 = value.get("checkpoint_sha256")
    checkpoint_role = value.get("checkpoint_role")
    origin_commit = value.get("origin_commit")
    origin_plan_sha256 = value.get("origin_plan_sha256")
    if checkpoint_path is not None:
        checkpoint_path = _string_field(checkpoint_path, f"jobs[{index}].checkpoint_path")
    if checkpoint_sha256 is not None:
        checkpoint_sha256 = _string_field(
            checkpoint_sha256, f"jobs[{index}].checkpoint_sha256"
        )
    if checkpoint_role is not None:
        checkpoint_role = _string_field(checkpoint_role, f"jobs[{index}].checkpoint_role")
    if origin_commit is not None:
        origin_commit = _string_field(origin_commit, f"jobs[{index}].origin_commit")
    if origin_plan_sha256 is not None:
        origin_plan_sha256 = _string_field(
            origin_plan_sha256, f"jobs[{index}].origin_plan_sha256"
        )
    if kind == "frozen_eval":
        required_frozen = {
            "checkpoint_path": checkpoint_path,
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_role": checkpoint_role,
            "origin_commit": origin_commit,
        }
        missing_frozen = sorted(key for key, item in required_frozen.items() if item is None)
        if missing_frozen:
            raise PlanError(
                f"jobs[{index}] frozen_eval requires fields: {', '.join(missing_frozen)}"
            )
    return JobSpec(
        kind=kind,
        cohort=cohort,
        scenario=scenario,
        scale=scale,
        seed=seed,
        arm=arm,
        overrides=overrides,
        config_overrides=config_overrides,
        device=device,
        measurement_premise=measurement_premise,
        fixed_mix_load=fixed_mix_load,
        episode_cases=episode_cases,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_role=checkpoint_role,
        origin_commit=origin_commit,
        origin_plan_sha256=origin_plan_sha256,
    )


def _parse_training(raw: Any) -> TrainingSpec:
    value = _mapping_field(raw, "training")
    allowed = {
        "max_episodes",
        "validation_every",
        "min_episodes",
        "patience",
        "min_delta",
        "stopping_metric",
        "stopping_direction",
        "batch_size",
        "max_grad_updates_per_episode",
        "replay_persistence",
    }
    _strict_fields(value, allowed, "training")
    required = {
        "max_episodes",
        "validation_every",
        "min_episodes",
        "patience",
        "min_delta",
        "stopping_metric",
        "stopping_direction",
    }
    missing = sorted(required - set(value))
    if missing:
        raise PlanError(f"training is missing fields: {', '.join(missing)}")
    max_episodes = _int_field(value["max_episodes"], "training.max_episodes", minimum=1)
    validation_every = _int_field(
        value["validation_every"], "training.validation_every", minimum=1
    )
    min_episodes = _int_field(value["min_episodes"], "training.min_episodes", minimum=1)
    if min_episodes > max_episodes:
        raise PlanError("training.min_episodes must be <= training.max_episodes")
    patience = _int_field(value["patience"], "training.patience", minimum=0)
    min_delta = _float_field(value["min_delta"], "training.min_delta", minimum=0.0)
    direction = _string_field(value["stopping_direction"], "training.stopping_direction")
    if direction not in ("higher", "lower"):
        raise PlanError("training.stopping_direction must be higher or lower")
    batch_size = value.get("batch_size")
    if batch_size is not None:
        batch_size = _int_field(batch_size, "training.batch_size", minimum=1)
    max_grad_updates_per_episode = _int_field(
        value.get("max_grad_updates_per_episode", 0),
        "training.max_grad_updates_per_episode",
        minimum=0,
    )
    persistence = value.get("replay_persistence", "auto_legacy")
    if persistence not in ("auto_legacy", "carry", "reset"):
        raise PlanError("training.replay_persistence must be auto_legacy, carry or reset")
    return TrainingSpec(
        replay_persistence=persistence,
        max_episodes=max_episodes,
        validation_every=validation_every,
        min_episodes=min_episodes,
        patience=patience,
        min_delta=min_delta,
        stopping_metric=_string_field(value["stopping_metric"], "training.stopping_metric"),
        stopping_direction=direction,
        batch_size=batch_size,
        max_grad_updates_per_episode=max_grad_updates_per_episode,
    )


def _parse_ood(raw: Any, *, case: bool = False) -> OodSpec:
    value = _mapping_field(raw, "ood")
    allowed = {"scenario", "scale", "arm", "overrides", "config_overrides"}
    if case:
        allowed |= {
            "role",
            "axis",
            "sub_axis",
            "topology_family",
            "load_tier",
            "regime_zh",
            "display_name_zh",
        }
    _strict_fields(value, allowed, "ood")
    if "scenario" not in value:
        raise PlanError("ood is missing fields: scenario")
    scenario = _string_field(value["scenario"], "ood.scenario")
    if scenario not in SCENARIO_NAMES:
        raise PlanError(f"unknown case scenario {scenario!r}")
    scale = value.get("scale")
    if scale is not None:
        scale = _string_field(scale, "ood.scale")
        if scale not in SUPPORTED_SCALES:
            raise PlanError(f"ood.scale must be one of {SUPPORTED_SCALES}")
    overrides = _mapping_field(value.get("overrides", {}), "ood.overrides")
    if "seed" in overrides:
        raise PlanError("ood.overrides must not override the explicit evaluation seed")
    config_overrides = _mapping_field(value.get("config_overrides", {}), "ood.config_overrides")
    if "seed" in config_overrides:
        raise PlanError("ood.config_overrides must not override the explicit evaluation seed")
    return OodSpec(
        scenario=scenario,
        scale=scale,
        arm=_string_field(value.get("arm", "default"), "ood.arm"),
        overrides=overrides,
        config_overrides=config_overrides,
    )


_VALIDATION_ENVIRONMENTS = frozenset({
    "N1_288_normal", "F1_S6_regional_damage", "D1_S9_hotspot_shift",
})


def _parse_scenario_cases(
    raw: Any,
    label: str,
    *,
    allow_policy_config: bool = False,
) -> tuple[ScenarioCase, ...]:
    from leo_fast.config import validate_config_override_fields
    from leo_fast.scenarios import validate_scenario_overrides

    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise PlanError(f"{label} must be a sequence")
    cases = []
    names = set()
    for item in raw:
        if label == "validation_cases" and isinstance(item, str) and item in _VALIDATION_ENVIRONMENTS:
            from leo_fast import benchmark
            item = benchmark.cases()[item]
            # Reuse the environment only. Keep the candidate's routing and flowlet policy.
            overrides = item["config_overrides"]
            for key, policy_value in _policy_overrides(overrides).items():
                if key == "control":
                    for field in policy_value:
                        overrides[key].pop(field)
                else:
                    overrides.pop(key)
        value = _mapping_field(item, label)
        name = value.pop("name", None)
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise PlanError(f"{label} requires unique alphanumeric case names")
        case = _parse_ood(value, case=True)
        validate_scenario_overrides(case.scenario, case.overrides)
        validate_config_override_fields(case.config_overrides)
        if "routing" in case.config_overrides or (
            not allow_policy_config and "learning" in case.config_overrides
        ):
            raise PlanError(f"{label} may vary the environment and decision granularity")
        names.add(name)
        cases.append(ScenarioCase(name, case))
    return tuple(cases)


def _parse_metric_directions(raw: Any) -> dict[str, MetricDirection]:
    if raw is None:
        return {}
    value = _mapping_field(raw, "metric_directions")
    result: dict[str, MetricDirection] = {}
    for key, direction in value.items():
        name = _string_field(key, "metric_directions key")
        value_direction = _string_field(direction, f"metric_directions.{name}")
        if value_direction not in ("lower", "higher", "neutral"):
            raise PlanError(
                f"metric_directions.{name} must be lower, higher, or neutral"
            )
        result[name] = value_direction
    return result


def _cohort_job_settings(job: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in job.items() if name != "seed"}


def _validate_fixed_mix_loads(plan: ExperimentPlan) -> None:
    calibrated_jobs = [job for job in plan.jobs if job.fixed_mix_load is not None]
    if not calibrated_jobs:
        return
    calibration = _mapping_field(plan.metadata.get("fixed_mix_calibration"), "fixed_mix_calibration")
    if calibration.get("source_commit") != plan.source_commit:
        raise PlanError("fixed_mix_calibration source_commit must match the plan")
    _string_field(calibration.get("basis"), "fixed_mix_calibration.basis")
    digest = calibration.get("artifact_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise PlanError("fixed_mix_calibration requires the source artifact SHA-256")
    references = _mapping_field(calibration.get("references"), "fixed_mix_calibration.references")
    for job in calibrated_jobs:
        reference = job.fixed_mix_load
        label = f"fixed_mix_calibration.references.{reference['reference']}"
        record = _mapping_field(references.get(reference["reference"]), label)
        if (record.get("scenario"), record.get("scale")) != (job.scenario, job.scale):
            raise PlanError(f"{label} does not cover {job.scenario}/{job.scale}")
        capacity = _float_field(record.get("capacity_mbps"), f"{label}.capacity_mbps")
        load = _float_field(job.overrides.get("load_mbps"), f"{job.cohort}.load_mbps")
        if capacity <= 0.0 or not math.isclose(load, capacity * reference["rho"], rel_tol=1e-12):
            raise PlanError(f"{job.cohort}.load_mbps must equal {label}.capacity_mbps * rho")

        stimulus = _mapping_field(record.get("scenario_overrides"), f"{label}.scenario_overrides")
        for field in ("isl_mbps", "access_mbps"):
            if _float_field(stimulus.get(field), f"{label}.{field}") <= 0.0:
                raise PlanError(f"{label}.{field} must be positive")
        for field, expected in stimulus.items():
            if job.overrides.get(field) != expected:
                raise PlanError(f"{job.cohort}.{field} differs from {label}")
        if ({"links", "orbit", "access"} & job.config_overrides.keys()
                or {"cities_csv", "tle_path", "start_utc"} & job.overrides.keys()):
            raise PlanError(f"{job.cohort} modifies the link, topology or demand scope of {label}")


@dataclass(frozen=True, slots=True)
class DeliveryComparison:
    name: str
    cohorts: tuple[str, ...]
    scenario: str
    scale: str
    arm: str
    seeds: tuple[int, ...]
    minimum_effect_pp: float | None


def _delivery_comparison_specs(plan: ExperimentPlan) -> list[DeliveryComparison]:
    raw = plan.metadata.get("delivery_comparisons", {})
    groups = _mapping_field(raw, "metadata.delivery_comparisons")
    if not groups:
        return []
    jobs_by_scope: dict[tuple[str, str, str, str], list[JobSpec]] = defaultdict(list)
    for job in plan.jobs:
        if job.kind == "analytic":
            jobs_by_scope[job.scenario, job.scale, job.arm, job.cohort].append(job)

    comparisons = []
    for name, value in groups.items():
        label = f"metadata.delivery_comparisons.{_string_field(name, 'comparison name')}"
        group = _mapping_field(value, label)
        _strict_fields(group, {"scenario", "scale", "arm", "cohorts", "minimum_effect_pp"}, label)
        scenario, scale, arm = (
            _string_field(group.get(key), f"{label}.{key}") for key in ("scenario", "scale", "arm")
        )
        cohorts = group.get("cohorts")
        if not isinstance(cohorts, list) or len(cohorts) < 2:
            raise PlanError(f"{label}.cohorts must list at least two analytic cohorts")
        cohorts = tuple(_string_field(cohort, f"{label}.cohorts") for cohort in cohorts)
        if len(set(cohorts)) != len(cohorts):
            raise PlanError(f"{label}.cohorts must be distinct")
        threshold = group.get("minimum_effect_pp")
        if threshold is not None:
            threshold = _float_field(threshold, f"{label}.minimum_effect_pp")
            if not 0.0 < threshold <= 100.0:
                raise PlanError(f"{label}.minimum_effect_pp must be in (0,100]")
        matched = [jobs_by_scope[scenario, scale, arm, cohort] for cohort in cohorts]
        seed_sets = [tuple(sorted(job.seed for job in jobs)) for jobs in matched]
        seeds = seed_sets[0]
        if not seeds or any(other != seeds for other in seed_sets[1:]):
            raise PlanError(f"{label} requires the same planned seeds in every cohort")
        windows = {
            _sha256_value([
                job.config_overrides.get(key, job.overrides.get(key))
                for key in ("duration_s", "warmup_s")
            ])
            for jobs in matched for job in jobs
        }
        if len(windows) != 1:
            raise PlanError(f"{label} requires the same cutoff and warmup windows")
        comparisons.append(DeliveryComparison(name, cohorts, scenario, scale, arm, seeds, threshold))
    return comparisons


def parse_plan(raw: Mapping[str, Any]) -> ExperimentPlan:
    """Parse and validate an explicit, strict experiment plan."""

    if not isinstance(raw, Mapping):
        raise PlanError("plan must be a mapping")
    value = copy.deepcopy(dict(raw))
    allowed = {
        "schema_version",
        "name",
        "source_commit",
        "jobs",
        "train_seeds",
        "validation_seeds",
        "eval_seeds",
        "training",
        "ood",
        "metric_directions",
        "metadata",
        "evaluation_cases",
        "challenge_last", "challenge_only", "validation_cases", "validation_points", "validation_limits",
        "evaluation_workers", "execution",
    }
    _strict_fields(value, allowed, "plan")
    required = {
        "schema_version",
        "name",
        "source_commit",
        "jobs",
        "train_seeds",
        "validation_seeds",
        "eval_seeds",
    }
    missing = sorted(required - set(value))
    if missing:
        raise PlanError(f"plan is missing fields: {', '.join(missing)}")
    if value["schema_version"] != PLAN_SCHEMA:
        raise PlanError(f"plan.schema_version must be {PLAN_SCHEMA!r}")
    source_commit = _string_field(value["source_commit"], "source_commit").lower()
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", source_commit):
        raise PlanError("source_commit must be a full 40- or 64-character Git object id")
    jobs_raw = value["jobs"]
    if isinstance(jobs_raw, (str, bytes)) or not isinstance(jobs_raw, Sequence):
        raise PlanError("jobs must be an explicit sequence")
    if not jobs_raw:
        raise PlanError("jobs must not be empty; the runner has no implicit jobs")
    jobs = tuple(_parse_job(job, index) for index, job in enumerate(jobs_raw))
    train_seeds = _seed_list(value["train_seeds"], "train_seeds")
    validation_seeds = _seed_list(value["validation_seeds"], "validation_seeds")
    eval_seeds = _seed_list(value["eval_seeds"], "eval_seeds")
    seed_groups = {
        "train_seeds": set(train_seeds),
        "validation_seeds": set(validation_seeds),
        "eval_seeds": set(eval_seeds),
    }
    for left, right in (
        ("train_seeds", "validation_seeds"),
        ("train_seeds", "eval_seeds"),
        ("validation_seeds", "eval_seeds"),
    ):
        overlap = sorted(seed_groups[left] & seed_groups[right])
        if overlap:
            raise PlanError(f"{left} and {right} must be disjoint; overlap={overlap}")
    training_raw = value.get("training")
    ood_raw = value.get("ood")
    round_jobs = [j for j in jobs if j.config_overrides.get("learning", {}).get("edge_round_replay")]
    if round_jobs and isinstance(training_raw, Mapping):
        training_raw = {"max_grad_updates_per_episode": 512, **training_raw}
    training = None if training_raw is None else _parse_training(training_raw)
    ood = None if ood_raw is None else _parse_ood(ood_raw)
    if ood and ood.scenario != "S6_outage_resilience" and not (
            isinstance(value.get("metadata"), Mapping) and "paired_design" in value["metadata"]) and any(
            job.cohort != "edge_tree" for job in jobs):
        raise PlanError("legacy contracts require S6_outage_resilience")
    train_jobs = [job for job in jobs if job.kind == "train"]
    frozen_jobs = [job for job in jobs if job.kind == "frozen_eval"]
    if frozen_jobs and training is not None:
        raise PlanError("frozen_eval jobs require plan.training=None")
    if train_jobs:
        if training is None:
            raise PlanError("training is required when jobs contains kind=train")
        if not train_seeds:
            raise PlanError("train_seeds must not be empty for training jobs")
        if not validation_seeds:
            raise PlanError("validation_seeds must not be empty for training jobs")
        if not eval_seeds:
            raise PlanError("eval_seeds must not be empty for final held-out evaluation")
        if ood is None:
            raise PlanError("ood configuration is required for training jobs")
        used_train_seeds = {job.seed for job in train_jobs}
        undeclared_train = sorted(used_train_seeds - seed_groups["train_seeds"])
        if undeclared_train:
            raise PlanError(f"training job seeds are not declared in train_seeds: {undeclared_train}")
        unused_train = sorted(seed_groups["train_seeds"] - used_train_seeds)
        if unused_train:
            raise PlanError(f"train_seeds contains seeds not used by any training job: {unused_train}")
        known_direction = METRIC_DIRECTIONS.get(training.stopping_metric)
        if known_direction in ("higher", "lower") and known_direction != training.stopping_direction:
            raise PlanError(
                f"training.stopping_direction={training.stopping_direction!r} conflicts "
                f"with declared native direction {known_direction!r}"
            )
        validation_set = set(validation_seeds)
        eval_set = set(eval_seeds)
        for job in train_jobs:
            for episode_index in range(0 if job in round_jobs else 1, training.max_episodes):
                episode_seed = _derive_episode_seed(job.seed, episode_index)
                if episode_seed in validation_set:
                    raise PlanError(
                        "derived training episode seed overlaps validation_seeds: "
                        f"train_seed={job.seed}, episode={episode_index}, seed={episode_seed}"
                    )
                if episode_seed in eval_set:
                    raise PlanError(
                        "derived training episode seed overlaps eval_seeds: "
                        f"train_seed={job.seed}, episode={episode_index}, seed={episode_seed}"
                    )
    elif training is not None or (ood is not None and not frozen_jobs):
        raise PlanError("training/ood are only valid when at least one train job is present")
    metric_directions = _parse_metric_directions(value.get("metric_directions"))
    for name, direction in metric_directions.items():
        known = METRIC_DIRECTIONS.get(name)
        if known is not None and known != direction:
            raise PlanError(
                f"metric_directions.{name}={direction!r} conflicts with the declared "
                f"native direction {known!r}"
            )
    metadata = _mapping_field(value.get("metadata", {}), "metadata")
    evaluation_cases = _parse_scenario_cases(
        value.get("evaluation_cases", []),
        "evaluation_cases",
        allow_policy_config=bool(frozen_jobs),
    )
    evaluation_jobs = train_jobs or frozen_jobs
    if (evaluation_cases or value.get("validation_cases")) and (
        not evaluation_jobs or any(
            TRAINING_COHORT_CONTRACTS[job.cohort]["routing"]
            not in {"learned", "primal_cvar"}
            for job in evaluation_jobs
        )
    ):
        raise PlanError("evaluation_cases require DDQN or edge-tree training cohorts")
    if frozen_jobs:
        if not evaluation_cases:
            raise PlanError("frozen_eval jobs require non-empty evaluation_cases")
        if not eval_seeds:
            raise PlanError("frozen_eval jobs require non-empty eval_seeds")
    validation_cases = _parse_scenario_cases(value.get("validation_cases", []), "validation_cases")
    validation_points = _seed_list(value.get("validation_points", []), "validation_points")
    limits = _mapping_field(value.get("validation_limits", {}), "validation_limits")
    if validation_points and (
        training is None or tuple(sorted(validation_points)) != tuple(validation_points)
        or validation_points[-1] != training.max_episodes - 1
    ):
        raise PlanError("validation_points must be ordered and include the last episode")
    if limits:
        if (training is None or training.stopping_metric != "steady_delivery_rate"
                or training.stopping_direction != "higher" or len(validation_cases) not in (3, 4)
                or set(limits) != {"p99_delay_s", "reordering_rate"}
                or any(
                    TRAINING_COHORT_CONTRACTS[job.cohort]["routing"]
                    not in {"learned", "primal_cvar"}
                    for job in train_jobs
                )):
            raise PlanError("guarded validation requires three or four cases, two limits and learned delivery")
        for key in limits:
            limits[key] = _float_field(limits[key], key, minimum=1e-12)
        if limits["reordering_rate"] > 1:
            raise PlanError("reordering limit is a fraction")
    challenge_last = value.get("challenge_last", False)
    challenge_only = value.get("challenge_only", False)
    if type(challenge_only) is not bool or (challenge_only and (
        (not challenge_last and not metadata.get("benchmark_roles")) or not any(c.scenario == ood for c in evaluation_cases)
    )):
        raise PlanError("challenge_only requires the declared OOD in the grid")
    if type(challenge_last) is not bool or (challenge_last and not evaluation_cases):
        raise PlanError("challenge_last must be boolean and requires evaluation_cases when enabled")
    evaluation_workers = _int_field(
        value.get("evaluation_workers", 1), "evaluation_workers", minimum=1
    )
    if evaluation_workers > MAX_EVALUATION_WORKERS:
        raise PlanError(f"evaluation_workers must be <= {MAX_EVALUATION_WORKERS}")
    scheduling = _mapping_field(value.get("execution", {}), "execution")
    _strict_fields(scheduling, {"priority"}, "execution")
    plan = ExperimentPlan(
        priority=_int_field(scheduling.get("priority", 1), "priority", minimum=0),
        name=_string_field(value["name"], "name"),
        source_commit=source_commit,
        jobs=jobs,
        train_seeds=train_seeds,
        validation_seeds=validation_seeds,
        eval_seeds=eval_seeds,
        training=training,
        ood=ood,
        metric_directions=metric_directions,
        metadata=metadata,
        evaluation_cases=evaluation_cases,
        challenge_last=challenge_last,
        challenge_only=challenge_only,
        validation_cases=validation_cases,
        validation_points=tuple(validation_points),
        validation_limits=limits,
        evaluation_workers=evaluation_workers,
    )
    if round_jobs:
        _validate_round_plan(plan)
    _validate_fixed_mix_loads(plan)
    _delivery_comparison_specs(plan)
    runner_hash = _runner_sha256()
    recipe_ids = [_recipe_id(plan, job, runner_hash) for job in plan.jobs]
    if len(set(recipe_ids)) != len(recipe_ids):
        raise PlanError("plan contains duplicate jobs with the same reproducible identity")
    settings_by_cohort = {}
    for job in plan.jobs:
        key = (job.kind, job.cohort, job.scenario, job.scale, job.arm)
        if round_jobs:
            key += (_round_arm(job.config_overrides),)
        settings = _cohort_job_settings(job.as_mapping())
        if settings_by_cohort.setdefault(key, settings) != settings:
            raise PlanError(f"cohort {key!r} contains different settings; declare separate cohorts")
    return plan


# ---------------------------------------------------------------------------
# Provenance, identity, scenario materialization


def _runner_sha256() -> str:
    return _sha256_file(Path(__file__).resolve())


def _git(repo: str | Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise PlanError(f"Git identity check failed: {detail.strip()}") from exc
    return completed.stdout.strip()


def _module_file(module: Any, label: str) -> Path:
    path = getattr(module, "__file__", None)
    if not isinstance(path, (str, os.PathLike)):
        raise PlanError(f"{label} has no anchored file origin (__file__)")
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise PlanError(f"{label} origin does not exist: {resolved}")
    return resolved


def _native_binding_record(
    *,
    expected_path: str | Path | None = None,
    expected_sha256: str | None = None,
    required: bool = True,
) -> dict[str, Any]:
    try:
        native = importlib.import_module("_leo_core")
    except ImportError as exc:
        if required:
            raise PlanError("source verification requires importable native _leo_core") from exc
        return {"available": False}
    actual = _module_file(native, "_leo_core")
    actual_sha = _sha256_file(actual)
    if expected_path is not None:
        expected = Path(expected_path).resolve()
        if actual != expected:
            raise PlanError(
                f"native binding path mismatch: imported {actual}, manifest expects {expected}"
            )
    if expected_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise PlanError("native_binding.sha256 must be lowercase SHA-256")
        if actual_sha != expected_sha256:
            raise PlanError(
                f"native binding SHA-256 mismatch: imported {actual_sha}, "
                f"manifest expects {expected_sha256}"
            )
    return {
        "available": True,
        "module": "_leo_core",
        "path": str(actual),
        "sha256": actual_sha,
    }


def _native_build_receipt_provenance(
    *,
    source_commit: str,
    source_tree_git_sha1: str,
    native_binding: Mapping[str, Any],
    build_receipt: str | Path | None,
) -> dict[str, Any]:
    """Validate a caller-attested build receipt against local bytes and paths."""

    configured = build_receipt if build_receipt is not None else os.environ.get(
        "LEO_FAST_BUILD_RECEIPT"
    )
    if configured is None:
        raise PlanError(
            "Git mode requires --build-receipt (or LEO_FAST_BUILD_RECEIPT) that binds "
            "the native binding SHA-256 to the checked-out source tree"
        )
    path = Path(configured).resolve()
    if not path.is_file():
        raise PlanError(f"native build receipt does not exist: {path}")
    receipt_bytes = path.read_bytes()
    receipt_sha = _sha256_bytes(receipt_bytes)
    raw = _parse_json_bytes(receipt_bytes, "native build receipt")
    if not isinstance(raw, Mapping):
        raise PlanError("native build receipt root must be an object")
    allowed = {
        "schema_version",
        "source_commit",
        "source_tree_git_sha1",
        "native_binding_sha256",
        "native_binding_path",
        "build_id",
        "build_command",
        "trust_semantics",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise PlanError(f"native build receipt has unknown fields: {', '.join(unknown)}")
    required = {
        "schema_version",
        "source_commit",
        "source_tree_git_sha1",
        "native_binding_sha256",
        "native_binding_path",
        "build_id",
        "build_command",
        "trust_semantics",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise PlanError(f"native build receipt is missing fields: {', '.join(missing)}")
    if raw["schema_version"] != BUILD_RECEIPT_SCHEMA:
        raise PlanError(f"native build receipt schema_version must be {BUILD_RECEIPT_SCHEMA!r}")
    recorded_commit = _string_field(raw["source_commit"], "build_receipt.source_commit").lower()
    recorded_tree = _string_field(
        raw["source_tree_git_sha1"], "build_receipt.source_tree_git_sha1"
    ).lower()
    if recorded_commit != source_commit:
        raise PlanError(
            f"native build receipt source_commit {recorded_commit} != checkout {source_commit}"
        )
    if recorded_tree != source_tree_git_sha1:
        raise PlanError(
            "native build receipt source_tree_git_sha1 does not match checkout tree "
            f"{source_tree_git_sha1}"
        )
    recorded_hash = _string_field(
        raw["native_binding_sha256"], "build_receipt.native_binding_sha256"
    )
    if not re.fullmatch(r"[0-9a-f]{64}", recorded_hash):
        raise PlanError("build_receipt.native_binding_sha256 must be lowercase SHA-256")
    if recorded_hash != native_binding.get("sha256"):
        raise PlanError(
            "native build receipt binding SHA-256 does not match imported _leo_core"
        )
    recorded_path = Path(
        _string_field(raw["native_binding_path"], "build_receipt.native_binding_path")
    ).resolve()
    if recorded_path != Path(str(native_binding["path"])).resolve():
        raise PlanError("native build receipt binding path does not match imported _leo_core")
    build_id = _string_field(raw["build_id"], "build_receipt.build_id")
    command_value = raw["build_command"]
    if isinstance(command_value, str):
        build_command = [command_value]
    elif isinstance(command_value, Sequence) and not isinstance(command_value, (str, bytes)):
        build_command = list(command_value)
    else:
        raise PlanError("build_receipt.build_command must be a string or list of strings")
    if not build_command or any(
        not isinstance(part, str) or not part.strip() for part in build_command
    ):
        raise PlanError("build_receipt.build_command must contain non-empty strings")
    trust_semantics = _string_field(
        raw["trust_semantics"], "build_receipt.trust_semantics"
    )
    if trust_semantics != TRUST_SEMANTICS:
        raise PlanError(
            f"build_receipt.trust_semantics must be {TRUST_SEMANTICS!r}"
        )
    return {
        "path": str(path),
        "sha256": receipt_sha,
        "schema_version": BUILD_RECEIPT_SCHEMA,
        "source_commit": recorded_commit,
        "source_tree_git_sha1": recorded_tree,
        "native_binding_sha256": recorded_hash,
        "native_binding_path": str(recorded_path),
        "build_id": build_id,
        "build_command": build_command,
        "trust_semantics": trust_semantics,
    }


def _assert_relative_archive_file(source_root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise PlanError("source file manifest keys must be non-empty strings")
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise PlanError(f"source file path must be relative and contained: {relative!r}")
    candidate = (source_root / relative_path).resolve()
    try:
        candidate.relative_to(source_root)
    except ValueError as exc:
        raise PlanError(f"source file escapes source_root: {relative!r}") from exc
    if not candidate.is_file():
        raise PlanError(f"manifest source file is missing: {relative!r}")
    return candidate


def _runtime_dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in ("numpy", "torch", "scipy", "sgp4", "PyYAML"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _source_manifest_provenance(
    source_commit: str,
    manifest_path: str | Path,
) -> dict[str, Any]:
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise PlanError(f"source manifest does not exist: {path}")
    raw = path.read_bytes()
    manifest_sha256 = _sha256_bytes(raw)
    try:
        manifest = _parse_json_bytes(raw, "source manifest")
    except ValueError as exc:
        raise PlanError(str(exc)) from exc
    if not isinstance(manifest, Mapping):
        raise PlanError("source manifest root must be an object")
    allowed = {
        "schema_version",
        "source_commit",
        "base_commit",
        "source_root",
        "source_files",
        "native_binding",
        "metadata",
        "trust_semantics",
    }
    unknown = sorted(set(manifest) - allowed)
    if unknown:
        raise PlanError(f"source manifest has unknown fields: {', '.join(unknown)}")
    required = {
        "schema_version",
        "source_commit",
        "base_commit",
        "source_root",
        "source_files",
        "native_binding",
        "trust_semantics",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise PlanError(f"source manifest is missing fields: {', '.join(missing)}")
    if manifest["schema_version"] != SOURCE_MANIFEST_SCHEMA:
        raise PlanError(f"source manifest schema_version must be {SOURCE_MANIFEST_SCHEMA!r}")
    trust_semantics = _string_field(
        manifest["trust_semantics"], "source_manifest.trust_semantics"
    )
    if trust_semantics != TRUST_SEMANTICS:
        raise PlanError(
            f"source_manifest.trust_semantics must be {TRUST_SEMANTICS!r}"
        )
    manifest_commit = _string_field(manifest["source_commit"], "source_manifest.source_commit").lower()
    base_commit = _string_field(manifest["base_commit"], "source_manifest.base_commit").lower()
    for label, value in (("source_commit", manifest_commit), ("base_commit", base_commit)):
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value):
            raise PlanError(f"source_manifest.{label} must be a full Git object id")
    if manifest_commit != source_commit:
        raise PlanError(
            f"plan source_commit {source_commit} does not match source manifest {manifest_commit}"
        )
    root_value = Path(_string_field(manifest["source_root"], "source_manifest.source_root"))
    source_root = (root_value if root_value.is_absolute() else path.parent / root_value).resolve()
    if not source_root.is_dir():
        raise PlanError(f"source_manifest.source_root is not a directory: {source_root}")

    source_files_raw = manifest["source_files"]
    if not isinstance(source_files_raw, Mapping) or not source_files_raw:
        raise PlanError("source_manifest.source_files must be a non-empty mapping")
    source_files: dict[str, str] = {}
    for relative, expected_sha in source_files_raw.items():
        relative_text = _string_field(relative, "source_files key")
        if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise PlanError(f"source_files[{relative_text!r}] must be lowercase SHA-256")
        actual_path = _assert_relative_archive_file(source_root, relative_text)
        actual_sha = _sha256_file(actual_path)
        if actual_sha != expected_sha:
            raise PlanError(
                f"source file SHA-256 mismatch for {relative_text!r}: "
                f"actual {actual_sha}, manifest {expected_sha}"
            )
        source_files[relative_text] = actual_sha
    missing_source_files = sorted(set(REQUIRED_SOURCE_MANIFEST_PATHS) - set(source_files))
    if missing_source_files:
        raise PlanError(
            "source_manifest.source_files is missing required execution modules: "
            + ", ".join(missing_source_files)
        )

    runner_path = Path(__file__).resolve()
    try:
        runner_relative = runner_path.relative_to(source_root).as_posix()
    except ValueError as exc:
        raise PlanError(
            f"imported experiment runner {runner_path} is outside source_root {source_root}"
        ) from exc
    if runner_relative not in source_files:
        raise PlanError(f"imported runner {runner_relative!r} is absent from source_files")
    if _sha256_file(runner_path) != source_files[runner_relative]:
        raise PlanError("imported experiment runner differs from source manifest")

    native_raw = manifest["native_binding"]
    if not isinstance(native_raw, Mapping):
        raise PlanError("source_manifest.native_binding must be a mapping")
    native_allowed = {"module", "path", "sha256"}
    native_unknown = sorted(set(native_raw) - native_allowed)
    if native_unknown:
        raise PlanError(f"native_binding has unknown fields: {', '.join(native_unknown)}")
    native_required = {"module", "path", "sha256"}
    native_missing = sorted(native_required - set(native_raw))
    if native_missing:
        raise PlanError(f"native_binding is missing fields: {', '.join(native_missing)}")
    if native_raw["module"] != "_leo_core":
        raise PlanError("native_binding.module must be _leo_core")
    native_path_value = Path(_string_field(native_raw["path"], "native_binding.path"))
    if native_path_value.is_absolute():
        native_path = native_path_value.resolve()
    else:
        if ".." in native_path_value.parts:
            raise PlanError("native_binding.path must not traverse source_root")
        native_path = (source_root / native_path_value).resolve()
        try:
            native_path.relative_to(source_root)
        except ValueError as exc:
            raise PlanError("native_binding.path escapes source_root") from exc
    if not native_path.is_file():
        raise PlanError(f"native_binding.path does not exist: {native_path}")
    native_sha = _string_field(native_raw["sha256"], "native_binding.sha256")
    native = _native_binding_record(expected_path=native_path, expected_sha256=native_sha)
    return {
        "mode": "source_manifest",
        "source_commit": manifest_commit,
        "base_commit": base_commit,
        "manifest_path": str(path),
        "manifest_sha256": manifest_sha256,
        "trust_semantics": trust_semantics,
        "source_root": str(source_root),
        "source_files": source_files,
        "source_file_count": len(source_files),
        "runner_sha256": _sha256_file(runner_path),
        "imported_runner_path": str(runner_path),
        "native_binding": native,
        "runtime_dependencies": _runtime_dependency_versions(),
    }


def _git_provenance(
    source_commit: str | None = None,
    *,
    build_receipt: str | Path | None = None,
) -> dict[str, Any]:
    repo = Path(__file__).resolve().parent
    root = Path(_git(repo, "rev-parse", "--show-toplevel")).resolve()
    head = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    if source_commit is not None and head != source_commit:
        raise PlanError(
            f"plan source_commit {source_commit} does not match checked-out HEAD {head}"
        )
    status = _git(
        root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        "leo_fast",
        "cpp_core",
        "pyproject.toml",
    )
    if status:
        raise PlanError(f"relevant Git working tree is not clean: {status}")
    runner_path = Path(__file__).resolve()
    try:
        runner_relative = runner_path.relative_to(root).as_posix()
    except ValueError as exc:
        raise PlanError(f"imported experiment runner {runner_path} is outside Git root {root}") from exc
    try:
        _git(root, "ls-files", "--error-unmatch", "--", runner_relative)
    except PlanError as exc:
        raise PlanError(
            f"imported experiment runner {runner_relative!r} is not tracked in the clean checkout"
        ) from exc
    if _git(root, "status", "--porcelain=v1", "--", runner_relative):
        raise PlanError(f"imported experiment runner is modified: {runner_relative}")
    native = _native_binding_record(required=True)
    native_build_receipt = _native_build_receipt_provenance(
        source_commit=head,
        source_tree_git_sha1=tree,
        native_binding=native,
        build_receipt=build_receipt,
    )
    return {
        "mode": "git",
        "trust_semantics": TRUST_SEMANTICS,
        "source_commit": head,
        "source_tree_git_sha1": tree,
        "repository": str(root),
        "relevant_worktree_clean": True,
        "runner_sha256": _sha256_file(runner_path),
        "imported_runner_path": str(runner_path),
        "native_binding": native,
        "runtime_dependencies": _runtime_dependency_versions(),
        "native_build_receipt": native_build_receipt,
    }


def _assert_module_origin(module: Any, provenance: Mapping[str, Any], label: str) -> str:
    actual = _module_file(module, label)
    mode = provenance.get("mode")
    if mode == "source_manifest":
        source_root = Path(str(provenance["source_root"])).resolve()
        try:
            relative = actual.relative_to(source_root).as_posix()
        except ValueError as exc:
            raise PlanError(f"{label} origin {actual} is outside source_root {source_root}") from exc
        source_files = provenance.get("source_files")
        if not isinstance(source_files, Mapping) or relative not in source_files:
            raise PlanError(f"{label} origin {relative!r} is absent from source manifest")
        if _sha256_file(actual) != source_files[relative]:
            raise PlanError(f"{label} origin differs from source manifest: {actual}")
        return str(actual)
    if mode == "git":
        root = Path(str(provenance["repository"])).resolve()
        try:
            relative = actual.relative_to(root).as_posix()
        except ValueError as exc:
            raise PlanError(f"{label} origin {actual} is outside Git root {root}") from exc
        _git(root, "ls-files", "--error-unmatch", "--", relative)
        if _git(root, "status", "--porcelain=v1", "--", relative):
            raise PlanError(f"{label} origin is modified: {relative}")
        return str(actual)
    raise PlanError(f"unsupported source provenance mode {mode!r}")


def _assert_runtime_origins(
    runner_api: Any,
    scenario_api: Any,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    runner_origin = _assert_module_origin(runner_api, provenance, "leo_fast.runner")
    scenario_origin = _assert_module_origin(scenario_api, provenance, "leo_fast.scenarios")
    native = _native_binding_record(required=True)
    recorded = provenance.get("native_binding")
    if not isinstance(recorded, Mapping):
        raise PlanError("source provenance is missing native_binding")
    if native["path"] != recorded.get("path") or native["sha256"] != recorded.get("sha256"):
        raise PlanError("runtime native binding differs from verified provenance")
    if provenance["runtime_dependencies"] != _runtime_dependency_versions():
        raise PlanError("runtime dependency versions differ from verified provenance")
    return {
        "runner": runner_origin,
        "scenarios": scenario_origin,
        "native": native,
    }


def _seed_value(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise PlanError(f"{label} must be a non-negative integer")
    return value


def _recipe_payload(plan: ExperimentPlan, job: JobSpec, runner_sha256: str) -> dict[str, Any]:
    execution: dict[str, Any] = {}
    if job.kind == "train":
        if plan.training is None or plan.ood is None:
            raise PlanError("training job requires parsed training and OOD settings")
        execution = {
            "training": plan.training.as_mapping(),
            "validation_seeds": list(plan.validation_seeds),
            "eval_seeds": list(plan.eval_seeds),
            "ood": plan.ood.as_mapping(),
        }
        if plan.evaluation_cases:
            execution["evaluation_cases"] = [case.as_mapping() for case in plan.evaluation_cases]
        if plan.validation_cases:
            execution["validation_cases"] = [case.as_mapping() for case in plan.validation_cases]
            execution["validation_limits"] = dict(plan.validation_limits)
        if plan.validation_points:
            execution["validation_points"] = list(plan.validation_points)
        if plan.challenge_only:
            execution["challenge_only"] = True
        if plan.challenge_last:
            execution["challenge_last"] = True
    elif job.kind == "frozen_eval":
        if plan.training is not None:
            raise PlanError("frozen_eval jobs require plan.training=None")
        if not plan.evaluation_cases or not plan.eval_seeds:
            raise PlanError("frozen_eval jobs require evaluation_cases and eval_seeds")
        execution = {
            "eval_seeds": list(plan.eval_seeds),
            "evaluation_cases": [case.as_mapping() for case in plan.evaluation_cases],
        }
    from leo_fast.config import (
        EDGE_MODEL_OPT_IN_DEFAULTS,
        LEARNING_OPT_IN_DEFAULTS,
        SDSRL_LEARNING_DEFAULTS,
    )

    job_payload = job.as_mapping()
    # Canonicalize the recipe copy only. The actual patches must still be
    # applied and validated, including explicit settings equal to defaults.
    for item in (job_payload, *job_payload.get("episode_cases", []),
                 execution.get("ood", {}), *execution.get("evaluation_cases", []),
                 *execution.get("validation_cases", [])):
        patch = item.get("config_overrides", {})
        learning = patch.get("learning")
        if isinstance(learning, dict) and learning:
            for defaults in (LEARNING_OPT_IN_DEFAULTS, SDSRL_LEARNING_DEFAULTS):
                for key, default in defaults.items():
                    if learning.get(key) == default:
                        del learning[key]
            model_patch = learning.get("model")
            if isinstance(model_patch, dict):
                for key, default in EDGE_MODEL_OPT_IN_DEFAULTS.items():
                    if model_patch.get(key) == default:
                        del model_patch[key]
                if not model_patch:
                    del learning["model"]
            if not learning:
                del patch["learning"]
    return {
        "schema_version": SCHEMA_VERSION,
        "source_commit": plan.source_commit,
        "runner_sha256": runner_sha256,
        "plan": {
            "name": plan.name,
            "metadata": _jsonable(plan.metadata),
            "metric_directions": dict(plan.metric_directions),
        },
        "job": job_payload,
        "execution": execution,
    }


def _recipe_id(
    plan: ExperimentPlan,
    job: JobSpec,
    runner_sha256: str,
    provenance_identity: Mapping[str, Any] | None = None,
) -> str:
    payload = _recipe_payload(plan, job, runner_sha256)
    if provenance_identity is not None:
        payload["source_provenance_sha256"] = _sha256_value(provenance_identity)
    return _sha256_value(payload)


def _recipe_provenance_identity(provenance: Mapping[str, Any]) -> dict[str, Any]:
    identity = {
        "mode": provenance["mode"],
        "source_commit": provenance["source_commit"],
        "runner_sha256": provenance["runner_sha256"],
        "native_binding_sha256": provenance["native_binding"]["sha256"],
        "runtime_dependencies": provenance["runtime_dependencies"],
        "trust_semantics": provenance["trust_semantics"],
    }
    if provenance["mode"] == "source_manifest":
        identity.update(
            base_commit=provenance["base_commit"],
            manifest_sha256=provenance["manifest_sha256"],
        )
    else:
        identity.update(
            source_tree_git_sha1=provenance["source_tree_git_sha1"],
            native_build_receipt_sha256=provenance["native_build_receipt"]["sha256"],
        )
    return identity


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[str(key)] = _deep_merge(result[key], value)
        else:
            result[str(key)] = copy.deepcopy(value)
    return result


def _as_mapping_rows(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        raise PlanError("scenario row collection must not be a string")
    result = []
    for item in value:
        if hasattr(item, "as_mapping") and callable(item.as_mapping):
            result.append(_jsonable(item.as_mapping()))
        elif isinstance(item, Mapping):
            result.append(_jsonable(dict(item)))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            result.append(_jsonable(list(item)))
        else:
            raise PlanError(f"scenario row has unsupported type {type(item).__name__}")
    return result


def _ephemeris_payload(ephemeris: Any) -> Any:
    if ephemeris is None:
        return None
    if hasattr(ephemeris, "as_mapping") and callable(ephemeris.as_mapping):
        return _jsonable(ephemeris.as_mapping())
    fields = {}
    for name in ("dt_s", "start_utc", "satellite_ids", "ecef_km", "source", "frame", "metadata"):
        if hasattr(ephemeris, name):
            value = getattr(ephemeris, name)
            fields[name] = value.isoformat() if isinstance(value, datetime) else _jsonable(value)
    if not fields:
        raise PlanError("ephemeris has no stable serializable identity")
    return fields


def _topology_payload(topology: Any) -> Any:
    if topology is None:
        return None
    if hasattr(topology, "as_mapping") and callable(topology.as_mapping):
        return _jsonable(topology.as_mapping())
    fields = {}
    for name in ("satellites", "edges", "max_degree", "max_range_km", "metadata"):
        if hasattr(topology, name):
            fields[name] = _jsonable(getattr(topology, name))
    if not fields:
        raise PlanError("topology has no stable serializable identity")
    return fields


def _arrival_rows(arrivals: Any) -> list[Any]:
    # Arrival.as_mapping creates fresh dicts. Only skip scientific-value
    # normalization for the exact built-in scenario type and native scalars.
    from leo_fast.scenarios import Arrival
    if type(arrivals) is tuple and all(
        type(r) is Arrival and type(r.emit_time_s) in (float, int)
        and type(r.src_cell) is int and type(r.dst_cell) is int
        and type(r.bits) is int and type(r.flow_id) is int
        for r in arrivals
    ):
        return [r.as_mapping() for r in arrivals]
    return _as_mapping_rows(arrivals)


def _bundle_material(bundle: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    cells = _required_attr(bundle, "cells", "scenario bundle")
    arrivals = _required_attr(bundle, "arrivals", "scenario bundle")
    outages = _required_attr(bundle, "outages", "scenario bundle")
    ephemeris = _required_attr(bundle, "ephemeris", "scenario bundle")
    topology = _required_attr(bundle, "topology", "scenario bundle")
    metadata = getattr(bundle, "metadata", {})
    flow_classes = None
    probe_fields = {}
    if isinstance(metadata, Mapping):
        if "probe_flow_ids" in metadata:
            probe_fields["probe_flow_ids"] = list(metadata["probe_flow_ids"])
        elephant = metadata.get("elephant_flow_ids")
        mice = metadata.get("mice_flow_ids")
        if isinstance(elephant, Sequence) and isinstance(mice, Sequence):
            flow_classes = {
                "elephant": [int(value) for value in elephant],
                "mice": [int(value) for value in mice],
            }
    return {
        "config": _jsonable(config),
        "cells": _jsonable(cells),
        "arrivals": _arrival_rows(arrivals),
        "outages": _as_mapping_rows(outages),
        "ephemeris": _ephemeris_payload(ephemeris),
        "topology": _topology_payload(topology),
        "flow_classes": flow_classes,
        **probe_fields,
    }


def _input_sha256(material: Mapping[str, Any]) -> str:
    keys = ("cells", "arrivals", "outages", "ephemeris", "topology", "flow_classes")
    if "probe_flow_ids" in material:
        keys += ("probe_flow_ids",)
    # Preserve the exact canonical JSON byte stream, including historical hashes.
    digest = hashlib.sha256(b"{")
    for i, key in enumerate(sorted(keys)):
        if i:
            digest.update(b",")
        digest.update((_canonical_json(key) + ":").encode())
        value = material[key]
        if key == "arrivals":
            digest.update(b"[")
            # Preserve the canonical encoder, including non-finite handling.
            # Strip only each chunk's outer list delimiters.
            for start in range(0, len(value), 1024):
                if start:
                    digest.update(b",")
                rows = value[start:start + 1024]
                # _bundle_material has already normalized keys and scalars.
                # Avoid rebuilding two dict trees per packet. Non-finite
                # values still use the canonical tagged representation.
                try:
                    chunk = json.dumps(rows, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=True, allow_nan=False)
                except (TypeError, ValueError):
                    chunk = _canonical_json(rows)
                digest.update(chunk[1:-1].encode())
            digest.update(b"]")
        else:
            digest.update(_canonical_json(value).encode())
    digest.update(b"}")
    return digest.hexdigest()


def _runner_inputs(material: Mapping[str, Any]) -> tuple[Any, list[Any], list[Any]]:
    """Return plain native-conversion inputs from one canonical material bundle."""

    return material["cells"], material["arrivals"], material["outages"]


def _flow_classes(material: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    value = material.get("flow_classes")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise PlanError("material flow_classes must be a mapping")
    elephant = value.get("elephant")
    mice = value.get("mice")
    if not isinstance(elephant, Sequence) or not isinstance(mice, Sequence):
        raise PlanError("material flow classes must contain elephant and mice sequences")
    elephant_values = tuple(int(item) for item in elephant)
    mice_values = tuple(int(item) for item in mice)
    if set(elephant_values) & set(mice_values):
        raise PlanError("material elephant and mice flow classes overlap")
    return elephant_values, mice_values


def _arrival_count_and_bits(arrivals: Any) -> tuple[int, int]:
    # All callers pass material["arrivals"], already normalized by _bundle_material.
    if isinstance(arrivals, Packed):
        return arrivals.counts()
    rows = arrivals
    count = len(rows)
    bits = 0
    for index, row in enumerate(rows):
        if type(row) is dict or isinstance(row, Mapping):
            value = row.get("bits")
            if value is None:
                raise PlanError(f"arrivals[{index}] is missing bits")
        elif isinstance(row, Sequence) and len(row) >= 4:
            value = row[3]
        else:
            raise PlanError(f"arrivals[{index}] has an unsupported shape")
        if type(value) is not int or value < 0:
            raise PlanError(f"arrivals[{index}].bits must be a non-negative integer")
        bits += value
    return count, bits


def _scenario_overrides(spec):
    overrides = copy.deepcopy(dict(spec.overrides))
    if overrides.get("tle_path") == "${LEO_TLE_PATH}":
        from leo_fast.benchmark import tle_input
        overrides["tle_path"] = tle_input()
    return overrides


def _materialize_bundle(
    spec: JobSpec,
    seed: int,
    scenario_api: Any,
    *,
    validate_strict: bool = True,
) -> tuple[Any, dict[str, Any]]:
    if not hasattr(scenario_api, "build_scenario"):
        raise PlanError("scenario API must expose build_scenario")
    overrides = _scenario_overrides(spec)
    select_on_build = getattr(scenario_api, "__name__", None) == "leo_fast.scenarios"
    if select_on_build:
        overrides["requested_arm"] = spec.arm
    with stage("scenario_compile"):
        bundle = scenario_api.build_scenario(spec.scenario, scale=spec.scale, seed=seed, **overrides)
    bundle_name = _required_attr(bundle, "name", "scenario bundle")
    bundle_scale = _required_attr(bundle, "scale", "scenario bundle")
    bundle_seed = _required_attr(bundle, "seed", "scenario bundle")
    if bundle_name != spec.scenario:
        raise PlanError(
            f"build_scenario returned name={bundle_name!r}, expected {spec.scenario!r}"
        )
    if bundle_scale != spec.scale:
        raise PlanError(
            f"build_scenario returned scale={bundle_scale!r}, expected {spec.scale!r}"
        )
    if bundle_seed != seed:
        raise PlanError(f"build_scenario returned seed={bundle_seed!r}, expected {seed!r}")
    if not select_on_build and spec.arm != "default":
        variant = getattr(bundle, "variant", None)
        if not callable(variant):
            raise PlanError(f"scenario bundle does not expose variant({spec.arm!r})")
        bundle = variant(spec.arm)
    bundle_config = _required_attr(bundle, "config", "scenario bundle")
    if not isinstance(bundle_config, Mapping):
        raise PlanError("scenario bundle config must be a mapping")
    config = copy.deepcopy(dict(bundle_config))
    config = _deep_merge(config, spec.config_overrides)
    config["seed"] = seed
    if bundle_config.get("seed") != seed:
        raise PlanError("scenario config seed changed during arm selection")
    if validate_strict and config.get("strict_paper_mode") is True:
        from leo_fast import paper_contract
        paper_view = copy.deepcopy(config)
        if spec.kind == "frozen_eval":
            paper_view = _deep_merge(paper_view, {"learning": {"mode": "frozen"}})
        paper_view.setdefault("device", spec.device)
        if isinstance(paper_view.get("orbit"), dict):
            topo_mode = overrides.get("ephemeris_topology_mode") or overrides.get("topology_mode")
            if topo_mode is not None:
                paper_view["orbit"]["topology_mode"] = topo_mode
        try:
            paper_contract.validate_strict_paper_config(paper_view)
        except ValueError as exc:
            raise PlanError(f"strict_paper_mode contract violation: {exc}") from exc
    return bundle, config


def _identity_payload(
    *,
    plan: ExperimentPlan,
    job: JobSpec,
    source_provenance: Mapping[str, Any],
    config: Mapping[str, Any],
    execution_semantics: Mapping[str, Any],
    material: Mapping[str, Any],
) -> dict[str, Any]:
    arrivals = material["arrivals"]
    packet_count, bit_sum = _arrival_count_and_bits(arrivals)
    config_hash = _sha256_value(config)
    input_hash = _input_sha256(material)
    recipe = _recipe_payload(plan, job, _runner_sha256())
    identity = {
        "schema_version": SCHEMA_VERSION,
        "source_commit": plan.source_commit,
        "source_provenance": _jsonable(source_provenance),
        "runner_sha256": recipe["runner_sha256"],
        "job": recipe["job"],
        "actual_routing": config.get("routing"),
        "actual_execution": _jsonable(execution_semantics),
        "execution": recipe["execution"],
        "effective_config": _jsonable(config),
        "config_sha256": config_hash,
        # The shared trace hash excludes configuration. Record the physical
        # settings separately from policy-specific controls and routing knobs.
        "comparison_physics": _jsonable({
            key: config.get(key)
            for key in ("orbit", "links", "access", "duration_s", "warmup_s")
            if True
        } | ({"cooldown_s": config["cooldown_s"]} if "cooldown_s" in config else {})),
        "input_sha256": input_hash,
        "input_packet_count": packet_count,
        "input_bit_sum": bit_sum,
    }
    if config.get("strict_paper_mode") is True:
        from leo_fast import paper_contract
        paper_view = copy.deepcopy(dict(config))
        paper_view.setdefault("device", job.device)
        if isinstance(paper_view.get("orbit"), dict):
            topo_mode = (
                job.overrides.get("ephemeris_topology_mode")
                or job.overrides.get("topology_mode")
            )
            if topo_mode is not None:
                paper_view["orbit"]["topology_mode"] = topo_mode
        identity["paper_contract_sha256"] = paper_contract.compute_paper_contract_sha256(
            paper_view
        )
    if job.fixed_mix_load is not None:
        calibration = plan.metadata["fixed_mix_calibration"]
        reference = calibration["references"][job.fixed_mix_load["reference"]]
        identity["fixed_mix_calibration"] = _jsonable({
            "artifact_sha256": calibration["artifact_sha256"],
            "basis": calibration["basis"],
            "reference": reference,
        })
    return identity


def _job_id(identity: Mapping[str, Any]) -> str:
    if "execution" in identity:
        identity = dict(identity, execution={k: v for k, v in identity["execution"].items()
                                             if k not in {"evaluation_workers", "priority", "channel"}})
    return _sha256_value(identity)


def _as_typed_summary(value: Any) -> NativeSummary:
    if not isinstance(value, Mapping):
        raise TypeError(f"native finalize() returned {type(value).__name__}, expected mapping")
    materialized = _jsonable(value)
    if not isinstance(materialized, dict):
        raise TypeError("native finalize() must materialize to a dictionary")
    return materialized  # type: ignore[return-value]


_CONDITIONAL_SUMMARY_METRICS = (
    "mean_delay_s",
    "p50_delay_s",
    "p95_delay_s",
    "p99_delay_s",
    "max_delay_s",
    "cvar_delay_s",
    "mean_queue_s",
    "mean_propagation_s",
    "mean_hops",
    "mean_path_stretch",
    "reordering_rate",
)


def _summary_delivery_counts(summary: Mapping[str, Any]) -> tuple[Any, Any]:
    emitted = summary.get("emitted")
    delivered = summary.get("delivered")
    ledger = summary.get("ledger")
    if isinstance(ledger, Mapping):
        if emitted is None:
            emitted = ledger.get("emitted_packets")
        if delivered is None:
            packets = ledger.get("packets")
            if (
                isinstance(packets, Sequence)
                and not isinstance(packets, (str, bytes))
                and packets
            ):
                delivered = packets[0]
    return emitted, delivered


def _summary_has_zero_delivery(summary: Mapping[str, Any]) -> bool:
    """Return True when conditional steady delay/reordering metrics are undefined.

    When steady-window counters are present, determine steady cohort validity
    strictly from the steady window (never falling back to warmup-contaminated
    global ledger counts). Distinguish:
      1. steady_emitted_packets == 0 -> no steady deliveries (undefined)
      2. steady_emitted_packets > 0 and steady_delivery_rate <= 0 -> zero delivery
      3. steady_emitted_packets > 0 and steady_delivery_rate > 0 -> defined
    """
    has_steady_emitted = "steady_emitted_packets" in summary
    if has_steady_emitted:
        steady_emitted = summary.get("steady_emitted_packets")
        if type(steady_emitted) in (int, float) and math.isfinite(float(steady_emitted)):
            if steady_emitted <= 0:
                return True
            rate = summary.get("steady_delivery_rate")
            if type(rate) in (int, float) and math.isfinite(float(rate)):
                return float(rate) <= 0.0
            return False
    rate = summary.get("steady_delivery_rate")
    if (
        type(rate) in (int, float)
        and math.isfinite(float(rate))
        and float(rate) <= 0.0
    ):
        return True
    emitted, delivered = _summary_delivery_counts(summary)
    return (
        type(delivered) in (int, float)
        and delivered == 0
        and type(emitted) in (int, float)
        and emitted > 0
    )


def sanitize_conditional_summary_metrics(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Mark conditional delay/reordering metrics undefined on zero delivery."""

    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping")
    sanitized = dict(summary)
    if _summary_has_zero_delivery(summary):
        for metric in _CONDITIONAL_SUMMARY_METRICS:
            sanitized[metric] = None
        sanitized["conditional_delay_defined"] = False
    else:
        sanitized["conditional_delay_defined"] = True
    return sanitized


def _guarded_sample_has_zero_delivery(summary: Mapping[str, Any]) -> bool:
    if "steady_emitted_packets" in summary:
        emitted = summary.get("steady_emitted_packets")
        if type(emitted) in (int, float) and math.isfinite(float(emitted)) and emitted <= 0:
            return True
    rate = summary.get("steady_delivery_rate")
    return (
        type(rate) in (int, float)
        and math.isfinite(float(rate))
        and float(rate) <= 0.0
    )


def _handle_summary_metric(
    summary: Mapping[str, Any], metric: str
) -> float | int | None:
    if metric in _CONDITIONAL_SUMMARY_METRICS and _summary_has_zero_delivery(summary):
        return None
    value = summary.get(metric)
    if value is None:
        return None
    if type(value) not in (int, float):
        raise TypeError(f"summary metric {metric!r} must be numeric, got {type(value).__name__}")
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _conservation_record(
    summary: NativeSummary,
    *,
    input_packet_count: int,
    input_bit_sum: int,
) -> dict[str, Any]:
    ledger = summary.get("ledger")
    if not isinstance(ledger, Mapping):
        raise ConservationError("native summary is missing ledger")
    packets = ledger.get("packets")
    bits = ledger.get("bits")
    emitted_packets = ledger.get("emitted_packets")
    emitted_bits = ledger.get("emitted_bits")
    if not isinstance(packets, Sequence) or isinstance(packets, (str, bytes)):
        raise ConservationError("ledger.packets must be a sequence")
    if not isinstance(bits, Sequence) or isinstance(bits, (str, bytes)):
        raise ConservationError("ledger.bits must be a sequence")
    if len(packets) != len(bits):
        raise ConservationError("ledger.packets and ledger.bits must have equal lengths")
    try:
        emitted_packets = _nonnegative_int(emitted_packets, "ledger.emitted_packets")
        emitted_bits = _nonnegative_int(emitted_bits, "ledger.emitted_bits")
        packet_sum = sum(
            _nonnegative_int(value, f"ledger.packets[{index}]")
            for index, value in enumerate(packets)
        )
        bit_sum = sum(
            _nonnegative_int(value, f"ledger.bits[{index}]")
            for index, value in enumerate(bits)
        )
        input_packet_count = _nonnegative_int(input_packet_count, "input_packet_count")
        input_bit_sum = _nonnegative_int(input_bit_sum, "input_bit_sum")
    except (TypeError, ValueError) as exc:
        raise ConservationError(str(exc)) from exc
    record = {
        "emitted_packets": emitted_packets,
        "emitted_bits": emitted_bits,
        "packet_sum": packet_sum,
        "bit_sum": bit_sum,
        "expected_packets": input_packet_count,
        "expected_bits": input_bit_sum,
        "packet_diff": emitted_packets - packet_sum,
        "bit_diff": emitted_bits - bit_sum,
        "ingress_packet_diff": packet_sum - input_packet_count,
        "ingress_bit_diff": bit_sum - input_bit_sum,
    }
    ok = all(
        record[key] == 0
        for key in (
            "packet_diff",
            "bit_diff",
            "ingress_packet_diff",
            "ingress_bit_diff",
        )
    )
    if not ok:
        raise ConservationError(
            "packet/bit conservation failed: "
            + json.dumps(record, sort_keys=True, allow_nan=False)
        )
    record["ok"] = True
    return record


def _zero_update_check(summary: NativeSummary) -> None:
    checks = {
        "transitions": summary.get("transitions"),
        "training_batches": summary.get("training_batches"),
    }
    violations = [
        f"{name}==0 (observed {value!r})"
        for name, value in checks.items()
        if value != 0
    ]
    if violations:
        raise EvaluationInvariantError(
            "frozen evaluation violated " + ", ".join(violations)
        )


# ---------------------------------------------------------------------------
# Dataset-facing run helpers


def _analytic_route_suffix(cohort: str) -> str | None:
    for suffix in sorted(ANALYTIC_ROUTE_BY_COHORT_SUFFIX, key=len, reverse=True):
        if (
            cohort == suffix
            or cohort.endswith(f"__{suffix}")
            or cohort.endswith(f"_{suffix}")
            or cohort.endswith(f"/{suffix}")
        ):
            return suffix
    return None


def _bind_cohort_execution(
    kind: str,
    cohort: str,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    bound = copy.deepcopy(dict(config))
    if cohort == "edge_tree":
        from leo_fast.config import validate_config
        validated_edge = validate_config(copy.deepcopy(bound))
        if bound.get("strict_paper_mode") is not True:
            bound = validated_edge
    routing = bound.get("routing")
    if kind == "analytic":
        suffix = _analytic_route_suffix(cohort)
        if suffix is None:
            raise PlanError(f"analytic cohort {cohort!r} has no recognized routing suffix")
        expected_routing = ANALYTIC_ROUTE_BY_COHORT_SUFFIX[suffix]
        if routing != expected_routing:
            raise PlanError(
                f"analytic cohort suffix {suffix!r} requires routing={expected_routing!r}, "
                f"observed {routing!r}"
            )
        semantics = {
            "kind": kind,
            "cohort": cohort,
            "cohort_suffix": suffix,
            "routing": expected_routing,
            "actual_model": None,
            "learning_mode": None,
        }
        if expected_routing == "wide_corridor":
            from leo_fast.config import validate_config
            validated_wc = validate_config(copy.deepcopy(bound))
            if bound.get("strict_paper_mode") is not True:
                bound = validated_wc
            opts = validated_wc["corridor"]
            semantics["corridor"] = {key: val for key, val in opts.items() if key != "schedule"}
            semantics["privileged_oracle"] = opts["policy"].startswith("O1-")
            semantics["schedule_sha256"] = _sha256_value(opts["schedule"])
        return bound, semantics

    contract = TRAINING_COHORT_CONTRACTS.get(cohort)
    if contract is None:
        raise PlanError(f"unknown training cohort {cohort!r}")
    expected_routing = contract["routing"]
    if routing != expected_routing:
        raise PlanError(
            f"training cohort {cohort!r} requires routing={expected_routing!r}, "
            f"observed {routing!r}"
        )
    learning = bound.get("learning")
    if not isinstance(learning, Mapping):
        raise PlanError("training cohort requires config.learning mapping")
    mode = learning.get("mode")
    if mode not in ("train", "frozen"):
        raise PlanError(
            f"training cohort {cohort!r} requires learning.mode=train or frozen, observed {mode!r}"
        )
    if kind == "frozen_eval" and mode != "frozen":
        raise PlanError(
            f"frozen_eval cohort {cohort!r} requires learning.mode=frozen, observed {mode!r}"
        )
    model = learning.get("model")
    if not isinstance(model, Mapping):
        raise PlanError("training cohort requires config.learning.model mapping")
    observation = model.get("observation")
    if observation not in contract["observations"]:
        raise PlanError(
            f"training cohort {cohort!r} requires model.observation in {contract['observations']!r}, "
            f"observed {observation!r}"
        )
    layer_count = contract.get("gat_layers")
    if layer_count is not None and (
        type(model.get("gat_layers")) is not int or model["gat_layers"] != layer_count
    ):
        raise PlanError(f"training cohort {cohort!r} requires model.gat_layers={layer_count}")
    if cohort == "ddqn_gat_l2":
        control = bound.get("control", {})
        if not isinstance(control, Mapping):
            raise PlanError("control must be a mapping")
        if control.get("enabled", True) is not True:
            raise PlanError(
                f"training cohort {cohort!r} requires control.enabled=true"
            )
        if control.get("vis_k", 2) != 2:
            raise PlanError(f"training cohort {cohort!r} requires control.vis_k=2")
    policy_mode = model.get("policy_mode")
    if (cohort == "primal_cvar" and mode == "frozen"
            and learning.get("primal", {}).get("eval_policy_mode") == "greedy"):
        policy_mode = bound["learning"]["model"]["policy_mode"] = "q_greedy"
    if policy_mode is None:
        policy_mode = (
            "stochastic_logits"
            if cohort == "primal_cvar" or routing == "primal_cvar"
            else "q_greedy"
        )
        bound["learning"]["model"]["policy_mode"] = policy_mode
    allowed_policy_modes = set(contract["policy_modes"])
    if cohort == "primal_cvar":
        allowed_policy_modes = (
            {"stochastic_logits"} if mode == "train" else {"q_greedy", "stochastic_logits"}
        )
    if policy_mode not in allowed_policy_modes:
        raise PlanError(
            f"training cohort {cohort!r} in mode={mode!r} requires policy_mode in "
            f"{tuple(sorted(allowed_policy_modes))}, observed {policy_mode!r}"
        )
    semantics = {
        "kind": kind,
        "cohort": cohort,
        "cohort_suffix": None,
        "routing": expected_routing,
        "actual_model": {
            "observation": observation,
            "scope": model.get("scope"),
            "policy_mode": policy_mode,
        },
        "learning_mode": mode,
    }
    if observation == "gat" and "gat_layers" in model:
        semantics["actual_model"]["gat_layers"] = model["gat_layers"]
    if "edge_level" in contract:
        semantics["actual_model"].update({
            "edge_two_hop": model.get("edge_two_hop", False),
            "edge_kl_alpha": model.get("edge_kl_alpha", 0.0),
            "edge_aux_weight": learning.get("edge_aux_weight", 0.0),
            "edge_switch_penalty": learning.get("edge_switch_penalty", 0.0),
        })
        _validate_edge_level(contract["edge_level"], semantics["actual_model"])
    return bound, semantics


def _validate_edge_level(level: str | None, model: Mapping[str, Any]) -> None:
    expected = (level != "a", level in ("b2", "b3"), level == "b3", level == "b3")
    values = [model.get(field, 0.0) for field in
              ("edge_kl_alpha", "edge_aux_weight", "edge_switch_penalty")]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in values):
        raise PlanError("invalid edge_tree ablation parameter")
    observed = (model.get("edge_two_hop"), *(value > 0 for value in values))
    if level is not None and observed != expected:
        raise PlanError(f"edge_tree_{level} model flags do not match its ablation level")


def _validate_execution_semantics(
    kind: str,
    cohort: str,
    semantics: Any,
    *,
    allowed_learning_modes: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(semantics, Mapping):
        raise PlanError("actual_execution must be a mapping")
    if semantics.get("kind") != kind or semantics.get("cohort") != cohort:
        raise PlanError("actual_execution kind/cohort does not match the job")
    if kind == "analytic":
        suffix = _analytic_route_suffix(cohort)
        if suffix is None:
            raise PlanError(f"analytic cohort {cohort!r} has no recognized routing suffix")
        expected_routing = ANALYTIC_ROUTE_BY_COHORT_SUFFIX[suffix]
        if semantics.get("cohort_suffix") != suffix:
            raise PlanError("actual_execution cohort suffix mismatch")
        if semantics.get("routing") != expected_routing:
            raise PlanError("actual_execution routing mismatch")
        if semantics.get("actual_model") is not None:
            raise PlanError("analytic actual_execution must not declare a learned model")
        return dict(semantics)

    contract = TRAINING_COHORT_CONTRACTS.get(cohort)
    if contract is None:
        raise PlanError(f"unknown training cohort {cohort!r}")
    if semantics.get("routing") != contract["routing"]:
        raise PlanError("actual_execution training routing mismatch")
    model = semantics.get("actual_model")
    if not isinstance(model, Mapping):
        raise PlanError("training actual_execution model is missing")
    if model.get("observation") not in contract["observations"]:
        raise PlanError("actual_execution model observation mismatch")
    if "edge_level" in contract:
        _validate_edge_level(contract["edge_level"], model)
    if "gat_layers" in contract and model.get("gat_layers") != contract["gat_layers"]:
        raise PlanError("actual_execution GAT layer count mismatch")
    if not isinstance(model.get("scope"), str) or not model["scope"]:
        raise PlanError("actual_execution model scope is missing")
    mode = semantics.get("learning_mode")
    if mode not in ("train", "frozen"):
        raise PlanError("actual_execution learning mode is invalid")
    if allowed_learning_modes is not None and mode not in allowed_learning_modes:
        raise PlanError(
            f"actual_execution learning mode {mode!r} not in {tuple(sorted(allowed_learning_modes))}"
        )
    policy_mode = model.get("policy_mode")
    expected_policy_modes = set(contract["policy_modes"])
    if cohort == "primal_cvar":
        expected_policy_modes = (
            {"stochastic_logits"} if mode == "train" else {"q_greedy", "stochastic_logits"}
        )
    if policy_mode not in expected_policy_modes:
        raise PlanError("actual_execution model policy_mode mismatch")
    return dict(semantics)


def _processor_holds_packets(
    utilization: float, process_wait: float, mean_delay: float
) -> bool:
    """Whether packets' time is genuinely being spent in the processor queue.

    Two conditions, either of which is enough:

    * the wait is over a quarter of the end-to-end delay, or
    * the links are idle and the wait is a real duration, not a rounding error.

    The idle case needs the absolute floor because the share alone cannot carry
    it: measured main_light rows sit at 0.21-0.25 of the delay with the network
    at 2.4% utilisation, and those are genuine processor queues (3.5 seconds for
    packets that spent none of it in flight). A share test alone would either
    reject them (they sit on the 25% line) or accept a 1 ms wait inside 140 ms
    (0.7%), which is a fast processor on an unloaded network and constrained
    nothing. A millisecond is below the floor; a second and a half is above it.
    """
    if process_wait <= 0.0 or mean_delay <= 0.0:
        return False
    if process_wait > 0.25 * mean_delay:
        return True
    return utilization < 0.1 and process_wait >= 0.5


def assess_bottleneck_attribution(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Check an ISL-congestion comparison on the post-warmup emission cohort."""
    required = (
        "steady_emitted_packets", "steady_in_system_at_stop_packets",
        "steady_isl_queue_drops", "steady_access_queue_drops", "steady_max_isl_utilization",
    )
    missing = [key for key in required if key not in summary]
    if missing:
        return {
            "status": "insufficient_evidence", "constraint": "unknown",
            "missing": missing, "semantics": STEADY_ISL_ATTRIBUTION,
        }
    emitted, in_flight, isl_drops, access_drops = (
        _nonnegative_int(summary[key], key) for key in required[:-1]
    )
    if in_flight + isl_drops + access_drops > emitted:
        raise ValueError("steady packet outcomes exceed the steady emission count")
    utilization = float(summary[required[-1]])
    if not math.isfinite(utilization) or utilization < 0.0:
        raise ValueError("steady_max_isl_utilization must be finite and non-negative")
    stop_rate = in_flight / emitted if emitted else None
    process_wait = float(summary.get("mean_proc_wait_s") or 0.0)
    mean_delay = float(summary.get("mean_delay_s") or 0.0)

    # ISL drops dominating access drops is the direct evidence that the network
    # is the constraint. Peak utilisation is a second, weaker witness and the
    # gate accepts either: S7 compute wall and S9 hotspot shift flood one link
    # briefly, so the whole-window peak stays under 0.8 while the drops are real.
    # Across the 579-receipt full matrix the utilisation floor alone rejected 77
    # cells whose mean_proc_wait/mean_delay never exceeded 2.6%, i.e. none of
    # them was processor-bound - the floor was rejecting network congestion.
    # The two groups separate on drop count: the rejected cells start at 13,662
    # ISL drops, the accepted ones at 727.
    #
    # The count floor exists because one dropped packet on an idle network is
    # not congestion; the gate's own test pins that with isl=1, utilisation
    # 0.40. It sits five times below the smallest real cell, so it only catches
    # that degenerate case. Without the utilization signal, the drop-count
    # alternative cannot override the processor bottleneck diagnosis.
    processor_holds = _processor_holds_packets(utilization, process_wait, mean_delay)
    isl_dominates = isl_drops > access_drops and (
        utilization >= 0.8
        or (isl_drops >= MIN_ISL_DROPS_CONSTRAINT and not processor_holds)
    )
    complete_window = stop_rate is not None and stop_rate <= MAX_STEADY_IN_FLIGHT_RATE
    if not emitted:
        constraint = "unknown"
    elif isl_dominates:
        constraint = "inter_satellite_network"
    elif processor_holds:
        constraint = "onboard_processor"
    elif access_drops > isl_drops:
        constraint = "access_network"
    elif access_drops and access_drops == isl_drops:
        constraint = "mixed_network"
    else:
        constraint = "none"

    status = "pass" if isl_dominates and complete_window else "bottleneck_misattributed"
    if not emitted:
        status = "insufficient_evidence"
    elif isl_dominates and not complete_window:
        status = "window_truncated"
    return {
        "status": status,
        "constraint": constraint,
        "checks": {
            "isl_queue_saturated": isl_drops > 0,
            "max_isl_utilization_ge_0_8": utilization >= 0.8,
            "isl_drops_ge_min_constraint": isl_drops >= MIN_ISL_DROPS_CONSTRAINT,
            "isl_drops_dominate_access_drops": isl_drops > access_drops,
            "steady_window_coverage": complete_window,
        },
        "isl_queue_drops": isl_drops,
        "access_queue_drops": access_drops,
        "max_isl_utilization": utilization,
        "steady_emitted_packets": emitted,
        "steady_in_system_at_stop_rate": stop_rate,
        "max_steady_in_system_at_stop_rate": MAX_STEADY_IN_FLIGHT_RATE,
        "mean_proc_wait_s": process_wait,
        "mean_delay_s": mean_delay,
        "semantics": STEADY_ISL_ATTRIBUTION,
    }


def assess_s3_bottleneck(summary: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """Validate the declared S3 bottleneck on the steady emission cohort."""

    if arm not in ("isl_only", "gsl_coupled"):
        raise ValueError(f"unknown S3 bottleneck arm: {arm!r}")
    attribution = {"declared_arm": arm, "semantics": STEADY_S3_ATTRIBUTION}
    count_fields = (
        "steady_emitted_packets", "steady_isl_queue_drops",
        "steady_access_queue_drops", "steady_shared_gateway_queue_full",
    )
    required = (*count_fields, "steady_max_isl_utilization")
    if arm == "gsl_coupled":
        required += ("first_steady_isl_queue_drop_s", "first_steady_shared_gateway_drop_s")
    missing = [key for key in required if key not in summary]
    if missing:
        return dict(attribution, status="insufficient_evidence", missing=missing)

    emitted, isl_drops, access_drops, gateway_drops = (
        _nonnegative_int(summary[key], key) for key in count_fields
    )
    if gateway_drops > access_drops or isl_drops + access_drops > emitted:
        raise ValueError("S3 steady queue drops do not fit the emission cohort")
    if not emitted:
        return dict(attribution, status="insufficient_evidence")

    utilization = float(summary["steady_max_isl_utilization"])
    if not math.isfinite(utilization) or utilization < 0.0:
        raise ValueError("steady_max_isl_utilization must be finite and non-negative")
    if arm == "isl_only":
        checks = {
            "isl_queue_overflow": isl_drops > 0,
            "max_isl_utilization_ge_0_8": utilization >= 0.8,
            "no_access_queue_overflow": access_drops == 0,
        }
    else:
        first_isl = summary["first_steady_isl_queue_drop_s"]
        first_gateway = summary["first_steady_shared_gateway_drop_s"]
        if (gateway_drops > 0 and not math.isfinite(first_gateway)
                or isl_drops > 0 and not math.isfinite(first_isl)):
            return dict(attribution, status="insufficient_evidence")
        checks = {
            "shared_gateway_overflow": gateway_drops > 0,
            "gateway_before_isl_overflow": gateway_drops > 0
                and (isl_drops == 0 or first_gateway < first_isl),
        }
    return {
        **attribution,
        "status": "pass" if all(checks.values()) else "bottleneck_misattributed",
        "checks": checks,
        "isl_queue_drops": isl_drops,
        "access_queue_drops": access_drops,
        "shared_gateway_queue_drops": gateway_drops,
        "other_access_queue_drops": access_drops - gateway_drops,
        "max_isl_utilization": utilization,
    }


def _s6_failure_exposure(
    outages: Sequence[Mapping[str, Any]], *, warmup_s: float, duration_s: float,
) -> dict[str, int | float]:
    durations = [
        min(row["t_end"], duration_s) - max(row["t_start"], warmup_s)
        for row in outages if row["kind"] == "isl"
    ]
    return {
        "directed_outages_in_steady_window": sum(duration > 0.0 for duration in durations),
        "steady_disrupted_directed_link_seconds": sum(max(0.0, duration) for duration in durations),
    }


def _run_analytic(
    config: Mapping[str, Any],
    bundle: Any,
    material: Mapping[str, Any],
    *,
    cohort: str,
    runner_api: Any,
    input_packet_count: int,
    input_bit_sum: int,
) -> dict[str, Any]:
    bound_config, execution_semantics = _bind_cohort_execution("analytic", cohort, config)
    learning = bound_config.get("learning")
    if not isinstance(learning, Mapping) or learning.get("mode") != "off":
        raise PlanError("analytic jobs require config.learning.mode=off")
    routing = str(execution_semantics["routing"])
    cells, arrivals, outages = _runner_inputs(material)
    policy_kwargs: dict[str, Any] = {
        "device": "cpu",
        "ephemeris": _required_attr(bundle, "ephemeris", "scenario bundle"),
        "topology": _required_attr(bundle, "topology", "scenario bundle"),
    }
    flow_classes = _flow_classes(material)
    if flow_classes is not None:
        policy_kwargs["flow_classes"] = flow_classes
    if "probe_flow_ids" in material:
        policy_kwargs["probe_flow_ids"] = material["probe_flow_ids"]
    summary = _as_typed_summary(
        runner_api.run_policy(
            bound_config, cells, arrivals, outages, **policy_kwargs
        )
    )
    conservation = _conservation_record(
        summary,
        input_packet_count=input_packet_count,
        input_bit_sum=input_bit_sum,
    )
    return {
        "label": "analytic",
        "cohort": cohort,
        "execution_semantics": execution_semantics,
        "routing": routing,
        "summary": summary,
        "conservation": conservation,
        "input_packet_count": input_packet_count,
        "input_bit_sum": input_bit_sum,
    }


def _derive_episode_seed(train_seed: int, episode_index: int) -> int:
    if type(train_seed) is not int or type(episode_index) is not int:
        raise TypeError("train_seed and episode_index must be integers")
    raw = hashlib.sha256(
        f"leo-fast-training-episode-v1\0{train_seed}\0{episode_index}".encode("utf-8")
    ).digest()
    return int.from_bytes(raw[:8], "big") & ((1 << 63) - 1)


def _numeric_values(metrics: Sequence[Mapping[str, Any]], key: str) -> list[float | int | None]:
    values: list[float | int | None] = []
    for index, row in enumerate(metrics):
        value = row.get(key)
        if value is None:
            values.append(None)
        elif type(value) not in (int, float):
            raise TypeError(
                f"training metric row[{index}].{key} must be numeric or None, "
                f"got {type(value).__name__}"
            )
        elif not math.isfinite(float(value)):
            raise ValueError(
                f"training metric row[{index}].{key} must be finite, got {value!r}"
            )
        else:
            values.append(value)
    return values


def _quantile_nearest_rank(values: Sequence[float | int], q: float) -> float:
    if not values:
        raise ValueError("quantile requires at least one value")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0,1]")
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[index]


def _training_metric_stats(metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    flattened: list[dict[str, Any]] = []
    event_counts: dict[str, int] = {}
    for row_index, row in enumerate(metrics):
        flat: dict[str, Any] = {}
        for raw_key, value in row.items():
            key = str(raw_key)
            if key == "event":
                if not isinstance(value, str) or not value:
                    raise TypeError(
                        f"training metric row[{row_index}].event must be a non-empty string"
                    )
                event_counts[value] = event_counts.get(value, 0) + 1
                continue
            if key in ("timing_s", "per_stage_s", "checkpoint"):
                if not isinstance(value, Mapping):
                    raise TypeError(
                        f"training metric row[{row_index}].{key} must be a mapping"
                    )
                for raw_nested_key, nested_value in value.items():
                    nested_key = str(raw_nested_key)
                    if key == "checkpoint" and nested_key in {"path", "saved"}:
                        if nested_key == "path" and not (
                            nested_value is None or isinstance(nested_value, str)
                        ):
                            raise TypeError(
                                f"training metric row[{row_index}].checkpoint.path "
                                "must be a string or None"
                            )
                        if nested_key == "saved" and type(nested_value) is not bool:
                            raise TypeError(
                                f"training metric row[{row_index}].checkpoint.saved "
                                "must be a bool"
                            )
                        continue
                    if nested_value is None or type(nested_value) in (int, float):
                        flat[f"{key}.{nested_key}"] = nested_value
                    else:
                        raise TypeError(
                            f"training metric row[{row_index}].{key}.{nested_key} "
                            f"must be numeric or None, got {type(nested_value).__name__}"
                        )
                continue
            if value is None or type(value) in (int, float):
                flat[key] = value
            else:
                raise TypeError(
                    f"training metric row[{row_index}].{key} must be numeric or None, "
                    f"got {type(value).__name__}"
                )
        flattened.append(flat)

    keys = set(_TRAIN_METRIC_KEYS)
    for row in flattened:
        keys.update(row)
    result: dict[str, Any] = {}
    for key in sorted(keys):
        values = _numeric_values(flattened, key)
        present = [value for value in values if value is not None]
        missing = len(values) - len(present)
        if present:
            result[key] = {
                "n": len(present),
                "missing": missing,
                "mean": statistics.fmean(present),
                "p95": _quantile_nearest_rank(present, 0.95),
                "max": max(present),
            }
        else:
            result[key] = {
                "n": 0,
                "missing": missing,
                "mean": None,
                "p95": None,
                "max": None,
            }
    result["categorical"] = {"event": dict(sorted(event_counts.items()))}
    return result

def _t_critical_95(df: int) -> float:
    return _EXPECTED_T_95.get(df, 1.959963984540054)


def _aggregate_metric(
    values: Sequence[Any], direction: MetricDirection, *, independent_samples: bool = True,
) -> dict[str, Any]:
    """Summarize observations and estimate a mean interval for independent samples."""

    if direction not in ("lower", "higher", "neutral"):
        raise ValueError(f"unknown metric direction {direction!r}")
    present: list[float] = []
    missing = 0
    for value in values:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            missing += 1
            continue
        if type(value) not in (int, float):
            raise TypeError(f"metric value must be numeric or None, got {type(value).__name__}")
        present.append(float(value))
    result: dict[str, Any] = {
        "sample_count": len(values),
        "n": len(present),
        "missing": missing,
        "direction": direction,
        "mean": None,
        "sd": None,
        "ci95_low": None,
        "ci95_high": None,
        "median": None,
        "worst": None,
        "ci_method": None,
        "notes": [],
    }
    if not present:
        result["notes"].append("all_missing")
        return result
    has_positive_inf = any(math.isinf(value) and value > 0 for value in present)
    has_negative_inf = any(math.isinf(value) and value < 0 for value in present)
    if has_positive_inf and has_negative_inf:
        result["notes"].append("mixed_infinite_signs")
    else:
        result["mean"] = statistics.fmean(present)
    ordered = sorted(present)
    count = len(ordered)
    if count % 2:
        result["median"] = ordered[count // 2]
    else:
        left, right = ordered[count // 2 - 1], ordered[count // 2]
        if left == float("-inf") and right == float("inf"):
            result["notes"].append("median_undefined_mixed_infinities")
        else:
            result["median"] = (left + right) / 2.0
    if direction == "higher":
        result["worst"] = min(present)
    elif direction == "lower":
        result["worst"] = max(present)
    if count < 2:
        result["notes"].append("ci_unavailable_n_lt_2")
        result["notes"].append("sd_unavailable_n_lt_2")
        return result
    if any(math.isinf(value) for value in present):
        result["notes"].append("sd_ci_unavailable_with_infinity")
        return result
    sd = statistics.stdev(present)
    result["sd"] = sd
    if not independent_samples:
        result["notes"].append("ci_unavailable_dependent_samples")
        return result
    critical = _t_critical_95(count - 1)
    half_width = critical * sd / math.sqrt(count)
    mean = result["mean"]
    result["ci95_low"] = mean - half_width
    result["ci95_high"] = mean + half_width
    result["ci_method"] = "student_t_95"
    return result


def _direction_for(metric: str, overrides: Mapping[str, MetricDirection]) -> MetricDirection:
    if metric in overrides:
        return overrides[metric]
    try:
        return METRIC_DIRECTIONS[metric]
    except KeyError as exc:
        raise PlanError(
            f"metric {metric!r} has no explicit direction; add it to metric_directions"
        ) from exc


def _metric_values_from_rows(rows: Sequence[Mapping[str, Any]], metric: str) -> list[Any]:
    return [row["metrics"].get(metric) for row in rows]


def _cohort_metrics(
    summary: Mapping[str, Any],
    directions: Mapping[str, MetricDirection],
) -> dict[str, Any]:
    sanitized = sanitize_conditional_summary_metrics(summary)
    metrics: dict[str, Any] = {}
    for key, value in sanitized.items():
        if key == "conditional_delay_defined":
            continue
        if key in directions or type(value) in (int, float):
            metrics[str(key)] = value
    return metrics


def _cohort_rows(
    receipts: Sequence[Mapping[str, Any]],
    directions: Mapping[str, MetricDirection],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for receipt in receipts:
        if receipt.get("status") != "success":
            continue
        identity = receipt["identity"]
        job = identity["job"]
        settings = _sha256_value({
            "job": _cohort_job_settings(job),
            "source_commit": identity.get("source_commit"),
            "execution": identity.get("execution"),
        })
        if job["kind"] == "analytic":
            summary = receipt["summary"]
            rows.append(
                {
                    "phase": "analytic",
                    "checkpoint_role": "not_applicable",
                    "cohort": job["cohort"],
                    "scenario": job["scenario"],
                    "scale": job["scale"],
                    "arm": job["arm"],
                    "seed": job["seed"],
                    "sample_id": f"seed:{job['seed']}",
                    "source_job_id": receipt["job_id"],
                    "settings_sha256": settings,
                    "metrics": _cohort_metrics(summary, directions),
                    "measurement_premise": job.get("measurement_premise"),
                    "bottleneck_attribution": receipt.get("bottleneck_attribution"),
                }
            )
            continue
        for item in receipt.get("final_evaluation", []):
            rows.append(
                {
                    "phase": item["phase"],
                    "checkpoint_role": item["checkpoint_role"],
                    "cohort": job["cohort"],
                    "scenario": item["scenario"],
                    "scale": item["scale"],
                    "arm": (_round_arm(job["config_overrides"])
                            if job.get("config_overrides", {}).get("learning", {}).get("edge_round_replay")
                            else item["arm"]),
                    "seed": item["seed"],
                    "train_seed": job["seed"],
                    "evaluation_seed": item["seed"],
                    "sample_id": (
                        f"train_seed:{job['seed']}:evaluation_seed:{item['seed']}"
                    ),
                    "source_job_id": receipt["job_id"],
                    "settings_sha256": settings,
                    "metrics": _cohort_metrics(item["summary"], directions),
                }
            )
    return rows


def _analytic_measurement_key(job: Mapping[str, Any]) -> tuple[str, str, str, str, str, str]:
    return (
        str(job["cohort"]),
        str(job["scenario"]),
        "analytic",
        "not_applicable",
        str(job["scale"]),
        str(job.get("arm", "default")),
    )


def _measurement_cohorts(
    rows: Sequence[Mapping[str, Any]],
    *,
    planned_jobs: Sequence[JobSpec | Mapping[str, Any]] | None,
    job_statuses: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, str, str, str, str], tuple[list[dict[str, Any]], dict[str, Any]]]:
    observed: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        observed[
            (
                row["cohort"],
                row["scenario"],
                row["phase"],
                row["checkpoint_role"],
                row["scale"],
                row["arm"],
            )
        ].append(row)

    if planned_jobs is None:
        direct: dict[
            tuple[str, str, str, str, str, str],
            tuple[list[dict[str, Any]], dict[str, Any]],
        ] = {}
        for key, cohort_rows in observed.items():
            premises = {row.get("measurement_premise") for row in cohort_rows}
            if len(premises) != 1:
                raise PlanError(f"cohort {key!r} contains inconsistent measurement premises")
            direct[key] = (
                cohort_rows,
                {
                    "coverage_scope": "supplied_rows_only",
                    "premise": next(iter(premises)),
                    "planned_sample_count": None,
                    "observed_sample_count": len(cohort_rows),
                    "failed": None,
                    "skipped": None,
                    "missing": None,
                    "unexpected": 0,
                },
            )
        return direct

    planned: dict[tuple[str, str, str, str, str, str], dict[int, str]] = defaultdict(dict)
    for spec in planned_jobs:
        job = spec.as_mapping() if isinstance(spec, JobSpec) else dict(spec)
        premise = job.get("measurement_premise")
        if premise is None:
            continue
        if job.get("kind") != "analytic" or premise != "routing_isl_bottleneck":
            raise PlanError("planned measurement premise is invalid for analytic cohort accounting")
        key = _analytic_measurement_key(job)
        seed = int(job["seed"])
        if seed in planned[key]:
            raise PlanError(f"duplicate planned analytic seed {seed} for measurement cohort {key}")
        planned[key][seed] = premise

    outcomes: dict[tuple[tuple[str, str, str, str, str, str], int], str] = {}
    for status_row in job_statuses:
        job = status_row.get("job")
        if not isinstance(job, Mapping) or job.get("measurement_premise") is None:
            continue
        key = _analytic_measurement_key(job)
        if key not in planned:
            continue
        seed = int(job["seed"])
        status = str(status_row.get("status") or "missing")
        prior = outcomes.setdefault((key, seed), status)
        if prior != status:
            raise PlanError(f"conflicting outcomes for planned analytic seed {seed} in {key}")

    result: dict[
        tuple[str, str, str, str, str, str], tuple[list[dict[str, Any]], dict[str, Any]]
    ] = {}
    for key in sorted(set(planned) | set(observed)):
        cohort_rows = observed.get(key, [])
        premise_set = {
            row.get("measurement_premise") for row in cohort_rows
        } | set(planned.get(key, {}).values())
        if len(premise_set) != 1:
            raise PlanError(f"measurement cohort {key} has inconsistent declared premises")
        observed_seeds = {
            int(row["sample_id"].split(":", 1)[1])
            for row in cohort_rows
            if row["sample_id"].startswith("seed:")
        }
        planned_seeds = set(planned.get(key, {}))
        if not planned_seeds:
            result[key] = (
                cohort_rows,
                {
                    "coverage_scope": "supplied_rows_only",
                    "premise": next(iter(premise_set)),
                    "planned_sample_count": None,
                    "observed_sample_count": len(cohort_rows),
                    "failed": None,
                    "skipped": None,
                    "missing": None,
                    "unexpected": 0,
                },
            )
            continue
        failed = 0
        skipped = 0
        missing = 0
        for seed in planned_seeds - observed_seeds:
            outcome = outcomes.get((key, seed), "missing")
            if outcome == "failure":
                failed += 1
            elif outcome == "skipped_unsupported_topology":
                skipped += 1
            else:
                missing += 1
        unexpected = len(observed_seeds - planned_seeds) if planned_seeds else 0
        coverage = {
            "coverage_scope": "planned_cohort",
            "premise": next(iter(premise_set)),
            "planned_sample_count": len(planned_seeds),
            "observed_sample_count": len(cohort_rows),
            "failed": failed,
            "skipped": skipped,
            "missing": missing,
            "unexpected": unexpected,
        }
        result[key] = (cohort_rows, coverage)
    return result


def _measurement_eligibility(
    rows: Sequence[Mapping[str, Any]],
    *,
    premise: str | None,
    coverage: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate one declared measurement premise over the full seed cohort."""

    reason_counts: Counter[str] = Counter()
    eligible = 0
    invalid = 0
    unknown = 0
    planned_scope = coverage.get("coverage_scope") == "planned_cohort"
    incomplete = planned_scope and any(
        int(coverage.get(name) or 0) > 0 for name in ("failed", "skipped", "missing", "unexpected")
    )
    if planned_scope:
        reason_counts["planned_seed_failed"] = int(coverage.get("failed") or 0)
        reason_counts["planned_seed_skipped"] = int(coverage.get("skipped") or 0)
        reason_counts["planned_seed_missing"] = int(coverage.get("missing") or 0)
        reason_counts["planned_seed_unexpected"] = int(coverage.get("unexpected") or 0)
        for key in list(reason_counts):
            if reason_counts[key] == 0:
                del reason_counts[key]
    if premise is None:
        unknown = len(rows)
        reason_counts["premise_not_declared"] = unknown
        return {
            "status": "incomplete" if incomplete else "not_declared",
            "premise": None,
            "sample_count": len(rows),
            "eligible": eligible,
            "invalid": invalid,
            "unknown": unknown,
            "reason_counts": dict(sorted(reason_counts.items())),
            **dict(coverage),
        }
    if premise != "routing_isl_bottleneck":
        raise PlanError(f"unsupported measurement premise {premise!r}")
    for row in rows:
        attribution = row.get("bottleneck_attribution")
        if not isinstance(attribution, Mapping):
            unknown += 1
            reason_counts["attribution_missing"] += 1
            continue
        if attribution.get("semantics") != STEADY_ISL_ATTRIBUTION:
            unknown += 1
            reason_counts["attribution_semantics_mismatch"] += 1
            continue
        status = attribution.get("status")
        constraint = attribution.get("constraint")
        if status == "pass" and constraint == "inter_satellite_network":
            eligible += 1
            reason_counts["isl_bottleneck_confirmed"] += 1
        elif status == "bottleneck_misattributed":
            invalid += 1
            reason_counts[f"constraint_{constraint or 'unknown'}"] += 1
        elif status == "window_truncated":
            invalid += 1
            reason_counts["steady_window_truncated"] += 1
        else:
            unknown += 1
            reason_counts[
                f"unrecognized_attribution_{status or 'missing'}_{constraint or 'missing'}"
            ] += 1
    if incomplete:
        status = "incomplete"
    elif invalid:
        status = "ineligible"
    elif unknown:
        status = "unknown"
    elif not planned_scope:
        status = "provisional"
        reason_counts["cohort_coverage_unverified"] = 1
    else:
        status = "eligible"
    return {
        "status": status,
        "premise": premise,
        "sample_count": len(rows),
        "eligible": eligible,
        "invalid": invalid,
        "unknown": unknown,
        "reason_counts": dict(sorted(reason_counts.items())),
        **dict(coverage),
    }


def _steady_delivery_eventual_upper_bound(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Describe an upper bound from cutoff-state counters without ranking it."""

    bounds: list[float] = []
    for row in rows:
        metrics = row["metrics"]
        values = [
            metrics.get("steady_delivery_rate"),
            metrics.get("steady_emitted_packets"),
            metrics.get("steady_in_system_at_stop_packets"),
        ]
        if any(value is None or type(value) not in (int, float) for value in values):
            return None
        rate, emitted_raw, in_system_raw = values
        if (
            not math.isfinite(float(rate))
            or type(emitted_raw) is not int
            or type(in_system_raw) is not int
            or emitted_raw <= 0
            or in_system_raw < 0
        ):
            return None
        delivered_float = float(rate) * emitted_raw
        delivered = round(delivered_float)
        tolerance = 4.0 * math.ulp(delivered_float)
        if not math.isclose(delivered_float, delivered, rel_tol=0.0, abs_tol=tolerance):
            return None
        if delivered < 0 or delivered + in_system_raw > emitted_raw:
            return None
        bounds.append(min(1.0, (delivered + in_system_raw) / emitted_raw))
    if len(bounds) != len(rows) or not bounds:
        return None
    return {
        "label": "possible_eventual_delivery_upper_bound_not_forecast",
        "basis": (
            "round(steady_delivery_rate * steady_emitted_packets) + "
            "steady_in_system_at_stop_packets, divided by steady_emitted_packets"
        ),
        "sample_count": len(bounds),
        "n": len(bounds),
        "mean": statistics.fmean(bounds),
        "min": min(bounds),
        "max": max(bounds),
        "ranking_eligible": False,
        "note": (
            "Cutoff delivery rate is unchanged. This bound assumes every residual "
            "steady-window packet could still be delivered without new loss."
        ),
    }


def _aggregate_receipts_and_eligibility(
    receipts: Sequence[Mapping[str, Any]],
    metric_directions: Mapping[str, MetricDirection] | None = None,
    *,
    planned_jobs: Sequence[JobSpec | Mapping[str, Any]] | None = None,
    job_statuses: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate observations while retaining explicit whole-cohort coverage."""

    directions = dict(METRIC_DIRECTIONS)
    if metric_directions:
        for key, value in metric_directions.items():
            if value not in ("lower", "higher", "neutral"):
                raise PlanError(f"unknown direction for metric {key!r}: {value!r}")
            directions[key] = value
    rows = _cohort_rows(receipts, directions)
    cohort_context = _measurement_cohorts(
        rows, planned_jobs=planned_jobs, job_statuses=job_statuses
    )
    eligibility_by_key = {
        key: _measurement_eligibility(
            cohort_rows,
            premise=coverage["premise"],
            coverage=coverage,
        )
        for key, (cohort_rows, coverage) in cohort_context.items()
    }
    aggregates: list[dict[str, Any]] = []
    for key in sorted(cohort_context):
        cohort_rows, _ = cohort_context[key]
        if not cohort_rows:
            continue
        if len({row["settings_sha256"] for row in cohort_rows}) != 1:
            raise PlanError(f"cohort {key!r} contains different settings; declare separate cohorts")
        sample_ids = [row["sample_id"] for row in cohort_rows]
        if len(set(sample_ids)) != len(sample_ids):
            raise PlanError(
                f"cohort {key!r} has duplicate sample identities; "
                "split it with an explicit cohort label"
            )
        eligibility = eligibility_by_key[key]
        eventual_delivery_bound = _steady_delivery_eventual_upper_bound(cohort_rows)
        analytic = key[2] == "analytic"
        seed_counts = {} if analytic else {
            "train_seed_count": len({row["train_seed"] for row in cohort_rows}),
            "evaluation_seed_count": len({row["evaluation_seed"] for row in cohort_rows}),
        }
        metrics = sorted({metric for row in cohort_rows for metric in row["metrics"]})
        for metric in metrics:
            direction = _direction_for(metric, directions)
            values = _metric_values_from_rows(cohort_rows, metric)
            aggregate = _aggregate_metric(values, direction, independent_samples=analytic)
            aggregate.update(
                {
                    "cohort": key[0],
                    "scenario": key[1],
                    "phase": key[2],
                    "checkpoint_role": key[3],
                    "scale": key[4],
                    "arm": key[5],
                    "metric": metric,
                    "sample_level": "seed" if analytic else "train_eval_pair",
                    **seed_counts,
                    "measurement_eligibility": eligibility,
                }
            )
            if metric == "steady_delivery_rate" and eventual_delivery_bound is not None:
                aggregate["steady_delivery_eventual_upper_bound"] = eventual_delivery_bound
            aggregates.append(aggregate)
    aggregates.sort(
        key=lambda row: (
            row["cohort"],
            row["scenario"],
            row["phase"],
            row["checkpoint_role"],
            row["scale"],
            row["arm"],
            row["metric"],
        )
    )
    eligibility_rows = []
    for key in sorted(cohort_context):
        _, coverage = cohort_context[key]
        eligibility_rows.append(
            {
                "cohort": key[0],
                "scenario": key[1],
                "phase": key[2],
                "checkpoint_role": key[3],
                "scale": key[4],
                "arm": key[5],
                "measurement_eligibility": eligibility_by_key[key],
            }
        )
    return aggregates, eligibility_rows


def aggregate_receipts(
    receipts: Sequence[Mapping[str, Any]],
    metric_directions: Mapping[str, MetricDirection] | None = None,
    *,
    planned_jobs: Sequence[JobSpec | Mapping[str, Any]] | None = None,
    job_statuses: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Aggregate one value per seed for every explicit cohort and metric."""

    aggregates, _ = _aggregate_receipts_and_eligibility(
        receipts,
        metric_directions,
        planned_jobs=planned_jobs,
        job_statuses=job_statuses,
    )
    return aggregates


def measurement_cohort_eligibility(
    receipts: Sequence[Mapping[str, Any]],
    metric_directions: Mapping[str, MetricDirection] | None = None,
    *,
    planned_jobs: Sequence[JobSpec | Mapping[str, Any]] | None = None,
    job_statuses: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Return one premise verdict per cohort, including cohorts with no receipts."""

    _, eligibility = _aggregate_receipts_and_eligibility(
        receipts,
        metric_directions,
        planned_jobs=planned_jobs,
        job_statuses=job_statuses,
    )
    return eligibility


# ---------------------------------------------------------------------------
# Training and frozen evaluation


@dataclass(frozen=True, slots=True)
class FrozenEvaluation:
    summary: NativeSummary
    conservation: dict[str, Any]
    checkpoint_sha256: str
    wall_s: float


def _run_frozen_policy(
    *,
    runner_api: Any,
    bundle: Any,
    config: Mapping[str, Any],
    material: Mapping[str, Any],
    input_counts: tuple[int, int],
    checkpoint_dir: Path,
    checkpoint_role: str,
    checkpoint_record: Mapping[str, Any],
) -> FrozenEvaluation:
    verified = _checkpoint_record_path(checkpoint_dir, checkpoint_role, checkpoint_record)
    cells, arrivals, outages = _runner_inputs(material)
    options = {
        "device": "cpu",
        "ephemeris": bundle.ephemeris,
        "topology": bundle.topology,
        "checkpoint": str(checkpoint_dir / verified["path"]),
    }
    flow_classes = _flow_classes(material)
    if flow_classes is not None:
        options["flow_classes"] = flow_classes
    if "probe_flow_ids" in material:
        options["probe_flow_ids"] = material["probe_flow_ids"]
    started = time.perf_counter()
    result = runner_api.run_policy(config, cells, arrivals, outages, **options)
    elapsed = time.perf_counter() - started
    _checkpoint_record_path(checkpoint_dir, checkpoint_role, verified)
    summary = _as_typed_summary(result)
    _zero_update_check(summary)
    packet_count, bit_sum = input_counts
    conservation = _conservation_record(
        summary, input_packet_count=packet_count, input_bit_sum=bit_sum
    )
    return FrozenEvaluation(summary, conservation, verified["sha256"], elapsed)


def _policy_overrides(values: Mapping[str, Any]) -> dict[str, Any]:
    """Transfer decision mechanisms while retaining the case control clock."""
    strict = values.get("strict_paper_mode") is True
    policy = {k: v for k, v in values.items()
              if k in {"routing", "routing_params", "learning", "tabu_history_len",
                       "tabu_history_mode", "brace_history_len",
                       "strict_paper_mode", "diag_track_packet_revisit", "cooldown_s"}
              or k.startswith("flowlet_")}
    control_keys = {"enable_ddv", "rl_use_causal_queue_pred", "local_telemetry_mode", "vis_k"}
    if strict:
        control_keys |= {
            "enabled", "interval_s", "trigger", "advertise_visible_egress",
            "extra_aoi_lag_per_hop",
        }
    control = {k: v for k, v in values.get("control", {}).items()
               if k in control_keys or k.startswith("ddv_")}
    if control:
        policy["control"] = control
    return policy


def _preserve_queue_policy(config: dict[str, Any], spec: JobSpec) -> None:
    """Keep an explicit job policy across case merges without replacing the case clock."""
    control = spec.config_overrides.get("control", {})
    if "rl_use_causal_queue_pred" in control or "local_telemetry_mode" in control:
        target = config.setdefault("control", {})
        if "local_telemetry_mode" in control:
            target["local_telemetry_mode"] = control["local_telemetry_mode"]
        if "rl_use_causal_queue_pred" in control:
            target["rl_use_causal_queue_pred"] = control["rl_use_causal_queue_pred"]


def _evaluation_config(plan, spec, eval_spec, evaluation_spec, config, seed):
    edge_tree = "edge_level" in TRAINING_COHORT_CONTRACTS[spec.cohort]
    matrix = edge_tree or "paired_design" in plan.metadata or bool(plan.evaluation_cases or plan.validation_cases)
    if matrix and eval_spec is not None and spec.kind != "frozen_eval":
        # The challenge supplies the environment. Carry over the trained
        # policy without replacing scenario defaults such as TTL or hop limit.
        policy = _policy_overrides(spec.config_overrides)
        config = _deep_merge(config, policy)
    else:
        config = _deep_merge(config, spec.config_overrides)
        if eval_spec is not None:
            config = _deep_merge(config, eval_spec.config_overrides)
    if matrix:
        explicit_granularity = spec.config_overrides.get("granularity")
        if explicit_granularity is not None:
            config["granularity"] = explicit_granularity
        config = _deep_merge(config, _policy_overrides(spec.config_overrides))
        if eval_spec is not None:
            config = _deep_merge(config, eval_spec.config_overrides)
    if edge_tree:
        config["learning"]["edge_kl_diagnostics"] = (
            config["learning"]["model"].get("edge_kl_alpha", 0.0) > 0.0
        )
    config["seed"] = seed
    config["learning"]["mode"] = "frozen"
    config["learning"].pop("edge_round_replay", None)
    _preserve_queue_policy(config, spec)
    config, execution_semantics = _bind_cohort_execution(
        evaluation_spec.kind, evaluation_spec.cohort, config
    )
    if config.get("strict_paper_mode") is True:
        from leo_fast import paper_contract
        paper_view = copy.deepcopy(dict(config))
        paper_view.setdefault("device", evaluation_spec.device)
        if isinstance(paper_view.get("orbit"), dict):
            topo_mode = (
                evaluation_spec.overrides.get("ephemeris_topology_mode")
                or evaluation_spec.overrides.get("topology_mode")
                or spec.overrides.get("ephemeris_topology_mode")
                or spec.overrides.get("topology_mode")
            )
            if topo_mode is not None:
                paper_view["orbit"]["topology_mode"] = topo_mode
        try:
            paper_contract.validate_strict_paper_config(paper_view)
        except ValueError as exc:
            raise PlanError(f"strict_paper_mode evaluation contract violation: {exc}") from exc
    return config, execution_semantics


def _evaluate_checkpoint(
    *,
    spec: JobSpec,
    plan: ExperimentPlan,
    base_seed_override: JobSpec | None = None,
    eval_spec: JobSpec | None = None,
    checkpoint_dir: Path,
    checkpoint_record: Mapping[str, Any],
    seed: int,
    phase: str,
    checkpoint_role: str,
    runner_api: Any,
    scenario_api: Any,
) -> dict[str, Any]:
    evaluation_spec = eval_spec or base_seed_override or spec
    bundle, config, material = frozen_inputs(
        sys.modules[__name__], evaluation_spec, seed, scenario_api, plan.source_commit,
        os.environ.get("LEO_FROZEN_CACHE"),
    )
    config, execution_semantics = _evaluation_config(plan, spec, eval_spec, evaluation_spec, config, seed)
    if spec.config_overrides.get("learning", {}).get("edge_round_replay"):
        _check_round_material(plan, config, material,
                              "validation" if phase.startswith("validation") else "evaluation",
                              seed, phase.split("_", 1)[1])
    # Keep only the native inputs alive while simulation allocates its trace.
    bundle = SimpleNamespace(ephemeris=bundle.ephemeris, topology=bundle.topology)
    evaluation = _run_frozen_policy(
        runner_api=runner_api, bundle=bundle, config=config, material=material,
        input_counts=_arrival_count_and_bits(material["arrivals"]),
        checkpoint_dir=checkpoint_dir, checkpoint_role=checkpoint_role,
        checkpoint_record=checkpoint_record,
    )
    with stage("input_digest"):
        input_digest = _input_sha256(material)
    identity = {
        "source_commit": plan.source_commit,
        "scenario": evaluation_spec.scenario,
        "scale": evaluation_spec.scale,
        "arm": evaluation_spec.arm,
        "seed": seed,
        "phase": phase,
        "checkpoint_role": checkpoint_role,
        "actual_routing": config.get("routing"),
        "actual_execution": _jsonable(execution_semantics),
        "checkpoint_sha256": evaluation.checkpoint_sha256,
        "effective_config": _jsonable(config),
        "config_sha256": _sha256_value(config),
        "input_sha256": input_digest,
    }
    if config.get("strict_paper_mode") is True:
        from leo_fast import paper_contract
        paper_view = copy.deepcopy(dict(config))
        paper_view.setdefault("device", evaluation_spec.device)
        if isinstance(paper_view.get("orbit"), dict):
            topo_mode = (
                evaluation_spec.overrides.get("ephemeris_topology_mode")
                or evaluation_spec.overrides.get("topology_mode")
                or spec.overrides.get("ephemeris_topology_mode")
                or spec.overrides.get("topology_mode")
            )
            if topo_mode is not None:
                paper_view["orbit"]["topology_mode"] = topo_mode
        identity["paper_contract_sha256"] = paper_contract.compute_paper_contract_sha256(
            paper_view
        )
    return {
        "phase": phase,
        "scenario": evaluation_spec.scenario,
        "scale": evaluation_spec.scale,
        "arm": evaluation_spec.arm,
        "seed": seed,
        "checkpoint_role": checkpoint_role,
        "identity": identity,
        "summary": evaluation.summary,
        "conservation": evaluation.conservation,
        "optimizer_updates": int(evaluation.summary.get("training_batches", 0)),
        "checkpoint_sha256_before": evaluation.checkpoint_sha256,
        "checkpoint_sha256_after": evaluation.checkpoint_sha256,
    }


def _verify_frozen_checkpoint_fields(
    checkpoint_path: Any,
    checkpoint_sha256: Any,
) -> tuple[Path, dict[str, Any]]:
    if not isinstance(checkpoint_path, str) or not checkpoint_path:
        raise ReceiptError("frozen_eval checkpoint_path must be a non-empty string")
    if not isinstance(checkpoint_sha256, str) or not checkpoint_sha256:
        raise ReceiptError("frozen_eval checkpoint_sha256 must be a non-empty string")
    path = Path(checkpoint_path)
    if not path.is_file():
        raise ReceiptError(f"frozen checkpoint is missing: {path}")
    actual_sha = _sha256_file(path)
    if actual_sha != checkpoint_sha256:
        raise ReceiptError(
            f"frozen checkpoint SHA-256 mismatch: actual {actual_sha}, "
            f"expected {checkpoint_sha256}"
        )
    resolved = path.resolve()
    record = {
        "path": resolved.name,
        "sha256": actual_sha,
        "bytes": resolved.stat().st_size,
    }
    return resolved.parent, record


def _verify_frozen_checkpoint(spec: JobSpec) -> tuple[Path, dict[str, Any]]:
    if not isinstance(spec.checkpoint_role, str) or not spec.checkpoint_role:
        raise ReceiptError("frozen_eval checkpoint_role must be a non-empty string")
    return _verify_frozen_checkpoint_fields(spec.checkpoint_path, spec.checkpoint_sha256)


def _run_frozen_eval_job(
    *,
    spec: JobSpec,
    plan: ExperimentPlan,
    checkpoint_dir: Path,
    checkpoint_record: Mapping[str, Any],
    runner_api: Any,
    scenario_api: Any,
) -> dict[str, Any]:
    if plan.training is not None:
        raise PlanError("frozen_eval jobs require plan.training=None")
    if not plan.evaluation_cases:
        raise PlanError("frozen_eval jobs require non-empty evaluation_cases")
    if not plan.eval_seeds:
        raise PlanError("frozen_eval jobs require non-empty eval_seeds")
    expected_sha = spec.checkpoint_sha256
    final_evaluations: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for case in plan.evaluation_cases:
        eval_spec = _case_job(spec, case.scenario, device="cpu")
        for seed in plan.eval_seeds:
            row = _evaluate_checkpoint(
                spec=spec,
                plan=plan,
                eval_spec=eval_spec,
                checkpoint_dir=checkpoint_dir,
                checkpoint_record=checkpoint_record,
                seed=seed,
                phase=f"challenge_{case.name}",
                checkpoint_role=str(spec.checkpoint_role),
                runner_api=runner_api,
                scenario_api=scenario_api,
            )
            if (
                row["checkpoint_sha256_before"] != expected_sha
                or row["checkpoint_sha256_after"] != expected_sha
            ):
                raise ReceiptError(
                    "frozen_eval checkpoint SHA-256 changed during evaluation"
                )
            if row["optimizer_updates"] != 0:
                raise EvaluationInvariantError(
                    "frozen_eval optimizer_updates must be 0, observed "
                    f"{row['optimizer_updates']!r}"
                )
            final_evaluations.append(row)
            runs.append(
                {
                    "label": f"{row['phase']}_seed_{seed}",
                    "summary": row["summary"],
                    "conservation": row["conservation"],
                    "input_packet_count": row["conservation"]["expected_packets"],
                    "input_bit_sum": row["conservation"]["expected_bits"],
                    "config_sha256": row["identity"]["config_sha256"],
                    "input_sha256": row["identity"]["input_sha256"],
                }
            )
    return {"final_evaluation": final_evaluations, "runs": runs}


def _evaluate_task(
    task: Mapping[str, Any],
    *,
    runner_api: Any,
    scenario_api: Any,
) -> dict[str, Any]:
    return _evaluate_checkpoint(
        spec=task["spec"],
        plan=task["plan"],
        eval_spec=task.get("eval_spec"),
        checkpoint_dir=Path(task["checkpoint_dir"]),
        checkpoint_record=task["checkpoint_record"],
        seed=int(task["seed"]),
        phase=str(task["phase"]),
        checkpoint_role=str(task["checkpoint_role"]),
        runner_api=runner_api,
        scenario_api=scenario_api,
    )


def _evaluate_task_spawn(task: Mapping[str, Any]) -> dict[str, Any]:
    runner_api = importlib.import_module(str(task["runner_api_module"]))
    scenario_api = importlib.import_module(str(task["scenario_api_module"]))
    return _evaluate_task(task, runner_api=runner_api, scenario_api=scenario_api)


def _evaluate_tasks_parallel(
    tasks: Sequence[Mapping[str, Any]],
    *,
    workers: int,
    runner_api: Any,
    scenario_api: Any,
) -> list[dict[str, Any]]:
    """Evaluate independent cells in spawn workers; task order is preserved."""
    if workers <= 1:
        return [
            _evaluate_task(task, runner_api=runner_api, scenario_api=scenario_api)
            for task in tasks
        ]
    runner_api_module = getattr(runner_api, "__name__", None)
    scenario_api_module = getattr(scenario_api, "__name__", None)
    if not isinstance(runner_api_module, str) or not isinstance(scenario_api_module, str):
        raise PlanError(
            "evaluation_workers > 1 requires importable leo_fast.runner and "
            "leo_fast.scenarios modules"
        )
    raw_per_worker = os.environ.get("LEO_EVAL_WORKER_MIB", "7168")
    try:
        per_worker_mib = int(raw_per_worker)
    except ValueError as exc:
        raise PlanError("LEO_EVAL_WORKER_MIB must be an integer") from exc
    if per_worker_mib <= 0:
        raise PlanError("LEO_EVAL_WORKER_MIB must be positive")
    required_mib = workers * per_worker_mib
    headroom_mib = _cgroup_memory_headroom_mib()
    if headroom_mib < required_mib:
        raise PlanError(
            f"evaluation_workers={workers} requires {required_mib} MiB of cgroup "
            f"headroom; only {headroom_mib} MiB available"
        )
    payloads = []
    for task in tasks:
        payload = dict(task)
        payload["runner_api_module"] = runner_api_module
        payload["scenario_api_module"] = scenario_api_module
        payloads.append(payload)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        return list(executor.map(_evaluate_task_spawn, payloads, chunksize=1))


def _is_improvement(
    value: float,
    best: float | None,
    direction: MetricDirection,
    min_delta: float,
) -> bool:
    if not math.isfinite(value):
        raise EvaluationInvariantError(f"stopping metric must be finite, got {value!r}")
    if best is None:
        return True
    if direction == "higher":
        return value > best + min_delta
    if direction == "lower":
        return value < best - min_delta
    raise ValueError("stopping direction must be higher or lower")


def _save_checkpoint(trainer: Any, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    save = getattr(trainer, "save_checkpoint", None)
    if not callable(save):
        raise TypeError("trainer must expose save_checkpoint(path)")
    save(path)
    if not path.is_file():
        raise RuntimeError(f"trainer did not create checkpoint {path}")
    return {"path": path.name, "sha256": _sha256_file(path), "bytes": path.stat().st_size}


def _case_job(spec: JobSpec, case: OodSpec, *, device: str) -> JobSpec:
    return JobSpec(
        kind=spec.kind, cohort=spec.cohort, scenario=case.scenario,
        scale=case.scale or spec.scale, seed=spec.seed, arm=case.arm,
        overrides=case.overrides, config_overrides=case.config_overrides, device=device,
    )


_ZERO_DELIVERY_GUARD_PENALTY = 1.0e9


def _guarded_rows_have_zero_delivery(rows: Sequence[Mapping[str, Any]]) -> bool:
    return any(_guarded_sample_has_zero_delivery(row["summary"]) for row in rows)


def _guarded_delivery_rank_key(
    rows: Sequence[Mapping[str, Any]], limits: Mapping[str, float]
) -> tuple[int, float]:
    """Lexicographic rank key where any delivering candidate strictly dominates
    any zero-delivery candidate regardless of finite violation magnitude."""
    score = _guarded_delivery(rows, limits)
    tier = 0 if _guarded_rows_have_zero_delivery(rows) else 1
    return (tier, score)


def _is_guarded_improvement(
    candidate_score: float,
    candidate_zero_delivery: bool,
    best_score: float | None,
    best_zero_delivery: bool | None,
    direction: MetricDirection,
    min_delta: float,
) -> bool:
    if best_score is None or best_zero_delivery is None:
        return True
    if candidate_zero_delivery != best_zero_delivery:
        # A delivering candidate always beats a zero-delivery candidate; a
        # zero-delivery candidate can never displace a delivering best.
        return not candidate_zero_delivery
    return _is_improvement(candidate_score, best_score, direction, min_delta)


def _guarded_delivery(rows, limits):
    """Use joint mean for three cases and legacy mean/worst scoring for four.

    Feasible scores are nonnegative. Otherwise rank by the largest relative
    guard violation and expose the negative value for downstream rejection.
    Any sample with zero steady delivery (or empty steady cohort) is strictly
    dominated by all finite-violation delivering candidates, while every
    delivering sample is still strictly validated for finite non-negative values.
    """
    groups = {}
    for row in rows:
        groups.setdefault(row["phase"], []).append(row["summary"])
    deliveries = []
    violation = 0.0
    any_zero_delivery = False
    for samples in groups.values():
        sample_zero = [_guarded_sample_has_zero_delivery(sample) for sample in samples]
        if any(sample_zero):
            any_zero_delivery = True

        def average(key, *, allow_none_on_zero: bool = False):
            values = []
            for sample, is_zero in zip(samples, sample_zero):
                value = sample.get(key)
                if value is None and allow_none_on_zero and is_zero:
                    continue
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise EvaluationInvariantError(f"invalid guarded validation metric {key}")
                values.append(value)
            if not values:
                return None
            return statistics.fmean(values)

        delivery_average = average("steady_delivery_rate", allow_none_on_zero=False)
        deliveries.append(delivery_average)
        for key, limit in limits.items():
            value = average(key, allow_none_on_zero=True)
            if value is None:
                continue
            violation = max(violation, value / limit - 1)
    if any_zero_delivery:
        return -(_ZERO_DELIVERY_GUARD_PENALTY + max(0.0, violation))
    if violation > 0:
        return -violation
    if len(deliveries) == 3:
        return statistics.fmean(deliveries)
    return (statistics.fmean(deliveries) + min(deliveries)) / 2


def _accepts_keyword(callable_obj: Any, name: str) -> bool:
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        for param in params.values()
    )


_ROUND_CASES = ("A2", "A6", "B3", "N3")
_ROUND_CASE_ALIASES = {
    "A2": "A2",
    "A2_load_1p0x": "A2",
    "A6": "A6",
    "A6_pacific_hotspot": "A6",
    "B3": "B3",
    "B3_regional_damage": "B3",
    "N3": "N3",
    "N3_antipodal_short_mix": "N3",
    "OOD2": "OOD2",
    "OOD2_unseen_od": "OOD2",
}


def _round_case_tag(name: str) -> str:
    return _ROUND_CASE_ALIASES.get(name, name)


def _round_arm(config):
    l = config.get("learning", {})
    m = l.get("model", {})
    if not l.get("edge_round_replay") or m.get("observation") != "edge_tree":
        raise PlanError("expected round edge_tree policy")
    if m.get("edge_terminal"):
        if l.get("edge_flow_marks", False) != l.get("edge_capacity_price", False):
            raise PlanError("paired C/D require independent unpriced or persistent priced execution")
        return "D" if l.get("edge_capacity_price") else "C"
    return "B" if m.get("edge_schema") == "edge_tree_v2" else "A"


def _round_keys(plan):
    train_names = tuple(c.name for c in plan.jobs[0].episode_cases) if plan.jobs else _ROUND_CASES
    for seed in plan.train_seeds:
        for i in range(plan.training.max_episodes):
            yield f"train/{_derive_episode_seed(seed, i)}/{train_names[i%4]}"
    for role, seeds, cases in (("validation", plan.validation_seeds, plan.validation_cases),
                               ("evaluation", plan.eval_seeds, plan.evaluation_cases)):
        for seed in seeds:
            for case in cases:
                yield f"{role}/{seed}/{case.name}"


def _validate_round_plan(plan):
    t = plan.training
    if (not t or t.min_episodes != t.max_episodes or t.max_episodes < 4 or t.max_episodes % 4
            or t.max_grad_updates_per_episode < 2 or t.max_grad_updates_per_episode % 2
            or t.replay_persistence != "reset" or t.batch_size != 256
            or t.stopping_metric != "steady_delivery_rate" or t.stopping_direction != "higher"
            or t.min_delta or plan.validation_limits
            or tuple(plan.validation_points) != tuple(range(3, t.max_episodes, 4))):
        raise PlanError("invalid round optimizer or validation schedule")
    proof = plan.metadata.get("route_b", {})
    single_pool = bool(proof.get("single_job_pool")) and len(plan.jobs) == 1
    val_tags = tuple(_round_case_tag(c.name) for c in plan.validation_cases)
    eval_tags = {_round_case_tag(c.name) for c in plan.evaluation_cases}
    if single_pool:
        if (not plan.train_seeds or not plan.validation_seeds or not plan.eval_seeds
                or val_tags != _ROUND_CASES
                or eval_tags != {*_ROUND_CASES, "OOD2"}
                or not plan.challenge_only or not plan.challenge_last):
            raise PlanError("invalid single-job pool seeds, validation or evaluation cases")
    elif (tuple(plan.train_seeds) != (5001, 5002, 5003) or tuple(plan.validation_seeds) != (5101,)
            or tuple(plan.eval_seeds) != (5201, 5202, 5203)
            or val_tags != _ROUND_CASES
            or eval_tags != {*_ROUND_CASES, "OOD2"}
            or not plan.challenge_only or not plan.challenge_last):
        raise PlanError("invalid paired seeds, validation or evaluation cases")
    arms = {}
    for job in plan.jobs:
        if (job.kind != "train" or job.cohort != "edge_tree" or job.device != "cpu"
                or tuple(_round_case_tag(c.name) for c in job.episode_cases) != _ROUND_CASES):
            raise PlanError("expected four ordered CPU training cases")
        config = job.config_overrides
        arm = _round_arm(config)
        try:
            _bind_cohort_execution(job.kind, job.cohort, config)
        except ValueError as exc:
            raise PlanError(f"invalid arm {arm}: {exc}") from exc
        dur = config.get("duration_s", job.overrides.get("duration_s"))
        warm = config.get("warmup_s", job.overrides.get("warmup_s"))
        if (config.get("granularity") != "packet" or dur != 20
                or warm != 2 or any(c.scenario.scale not in (None, job.scale)
                                    for c in job.episode_cases)):
            raise PlanError("paired training requires packet decisions and the 20 s profile")
        if (job.seed, arm) in arms:
            raise PlanError("duplicate arm")
        arms[job.seed, arm] = job
    if not single_pool:
        if set(arms) != {(seed, a) for seed in plan.train_seeds for a in "ABCD"}:
            raise PlanError("incomplete paired arms")
        for seed in plan.train_seeds:
            common = []
            for a in "ABCD":
                job = arms[seed, a]
                cfg = copy.deepcopy(job.config_overrides)
                l = cfg.pop("learning")
                m = l["model"]
                cfg.get("control", {}).pop("ddv_beta_q", None)
                common.append((cfg, job.episode_cases, job.scale, job.scenario, job.overrides, job.arm, tuple(m.get(k) for k in (
                    "hidden1", "hidden2", "edge_two_hop", "edge_sibling_mode", "edge_sibling_context"))))
                if a in "AB":
                    p3 = copy.deepcopy(l)
                    for k in ("edge_recent_hops", "certified_hop_feasibility_mask"):
                        p3.pop(k, None)
                    for k in ("edge_schema", "edge_horizon_features"):
                        p3["model"].pop(k, None)
                    if a == "A":
                        original = p3
                    elif p3 != original:
                        raise PlanError("A/B P3 learner or gate drift")
            if any(item != common[0] for item in common):
                raise PlanError("paired physical or architecture drift")
            if seed != plan.train_seeds[0] and any(
                _cohort_job_settings(arms[seed, a].as_mapping()) !=
                _cohort_job_settings(arms[plan.train_seeds[0], a].as_mapping()) for a in "ABCD"
            ):
                raise PlanError("paired settings drift across training seeds")
    if any(j.episode_cases != plan.jobs[0].episode_cases for j in plan.jobs):
        raise PlanError("training cases drift across seeds")
    if (any(case.scenario == plan.ood for case in (*plan.validation_cases, *plan.jobs[0].episode_cases))
            or not any(_round_case_tag(c.name) == "OOD2" and c.scenario == plan.ood for c in plan.evaluation_cases)):
        raise PlanError("OOD2 is evaluation only")
    if not single_pool:
        history = proof.get("historical_p3", {})
        if history.get("comparison") != "PASS" or not all(
            re.fullmatch("[0-9a-f]{64}", str(history.get(k, "")))
            for k in ("manifest", "checkpoints", "traces", "outputs", "comparison_sha256")
        ):
            raise PlanError("missing passing historical P3 reference and digests")
        hashes = proof.get("physical_sha256", {})
        if set(hashes) != set(_round_keys(plan)) or any(
            not re.fullmatch("[0-9a-f]{64}", str(v)) for v in hashes.values()
        ):
            raise PlanError("missing paired physical input hashes")
    elif "physical_sha256" in proof:
        hashes = proof["physical_sha256"]
        if not isinstance(hashes, Mapping) or any(
            not re.fullmatch("[0-9a-f]{64}", str(v)) for v in hashes.values()
        ):
            raise PlanError("invalid physical_sha256 in single-job pool plan")


def _round_physical_digest(config, material):
    # Exact trace, topology, geometry, resource IDs and severity, plus physical settings.
    physical = {k: v for k, v in config.items() if k not in ("learning", "control")}
    physical["control"] = {k: v for k, v in config["control"].items() if k != "ddv_beta_q"}
    return _sha256_value([physical, _input_sha256(material)])


def _check_round_material(plan, config, material, role, seed, case):
    arrivals = material["arrivals"]
    if config["seed"] != seed or not len(arrivals):
        raise PlanError("paired seed or trace mismatch")
    tag = _round_case_tag(case)
    if role != "evaluation":
        end = 20 if role == "train" else 12
        windows = set()
        for start in range(0, len(arrivals), 4096):
            for row in arrivals[start:start+4096]:
                t = row["emit_time_s"] if isinstance(row, Mapping) else row[0]
                if not 0 <= t < end:
                    raise PlanError("emission outside paired horizon")
                windows.add(int(t / 2))
        if (config["duration_s"] != end or config["warmup_s"] != 2
                or windows != set(range(end//2))):
            raise PlanError("missing measured traffic or follow-up")
        if tag == "B3" and (not material["outages"] or any(
                (o["t_start"], o["t_end"]) != (4, 10) or o["rate_scale"] >= 1
                for o in material["outages"])):
            raise PlanError("B3 must interrupt [4,10)")
    proof = plan.metadata.get("route_b", {})
    hashes = proof.get("physical_sha256")
    single_pool = bool(proof.get("single_job_pool")) and len(plan.jobs) == 1
    if hashes is not None or not single_pool:
        key = f"{role}/{seed}/{case}"
        expected = (hashes or {}).get(key)
        if expected is None and tag != case:
            expected = (hashes or {}).get(f"{role}/{seed}/{tag}")
        if _round_physical_digest(config, material) != expected:
            raise PlanError(f"paired material mismatch for {key}")


def _round_episode(spec, case, seed, api):
    job = _case_job(spec, case.scenario, device=spec.device)
    bundle, cfg = _materialize_bundle(job, seed, api)
    cfg = _deep_merge(_deep_merge(cfg, spec.config_overrides), job.config_overrides)
    _preserve_queue_policy(cfg, spec)
    return job, bundle, _bind_cohort_execution(spec.kind, spec.cohort, cfg)[0]


def _preflight_round_inputs(plan, api):
    _validate_round_plan(plan)
    train_epochs, validation_epochs = set(), set()
    outage = None
    for train_seed in plan.train_seeds:
        spec = next(j for j in plan.jobs if j.seed == train_seed)
        # _validate_round_plan requires identical environment constructors and
        # physical overrides for A through D. Materialize each unique trace once.
        for i in range(plan.training.max_episodes):
            seed = _derive_episode_seed(train_seed, i)
            case = spec.episode_cases[i%4]
            _, bundle, cfg = _round_episode(spec, case, seed, api)
            material = _bundle_material(bundle, cfg)
            _check_round_material(plan, cfg, material, "train", seed, case.name)
            train_epochs.add((cfg["orbit"]["epoch_s"], _sha256_value(material["ephemeris"])))
            if _round_case_tag(case.name) == "B3":
                signature = _sha256_value(material["outages"])
                if outage is not None and signature != outage:
                    raise PlanError("different B3 resources or severity")
                outage = signature
            del bundle, material
    spec = plan.jobs[0]
    for role, seeds, cases in (("validation", plan.validation_seeds, plan.validation_cases),
                               ("evaluation", plan.eval_seeds, plan.evaluation_cases)):
        for seed in seeds:
            for case in cases:
                job = _case_job(spec, case.scenario, device="cpu")
                bundle, cfg, material = frozen_inputs(sys.modules[__name__], job, seed, api,
                    plan.source_commit, os.environ.get("LEO_FROZEN_CACHE"))
                cfg, _ = _evaluation_config(plan, spec, job, job, cfg, seed)
                _check_round_material(plan, cfg, material, role, seed, case.name)
                if role == "validation":
                    validation_epochs.add((cfg["orbit"]["epoch_s"], _sha256_value(material["ephemeris"])))
                    if _round_case_tag(case.name) == "B3" and _sha256_value(material["outages"]) != outage:
                        raise PlanError("validation B3 resources or severity differ")
                del bundle, material
    if train_epochs & validation_epochs:
        raise PlanError("training and validation orbital epochs overlap")


def _round_metrics(rows):
    result = {}
    for role in ("best", "last"):
        cells = [r for r in rows if r["checkpoint_role"] == role]
        if len(cells) != 15:
            raise EvaluationInvariantError("incomplete paired evaluation")
        def mean(key, b3=False):
            values = [
                r["summary"].get(key) for r in cells
                if not b3 or _round_case_tag(r["phase"].split("_", 1)[1]) == "B3"
            ]
            if not values or any(v is None for v in values):
                raise EvaluationInvariantError(f"missing {key}")
            return statistics.fmean(values)
        dr = mean("steady_delivery_rate")
        p99 = mean("p99_delay_s")
        w1 = mean("tail1pct_mean_delay_s", True)
        reorder = mean("reordering_rate")
        result[role] = dict(macro_dr=dr, mean_cell_p99_s=p99, b3_w1_s=w1, receiver_reorder=reorder,
                            gates=[dr > .75, p99 < .175, w1 < .430, reorder < .38],
                            cell_dr={f"{r['phase']}/{r['seed']}": r["summary"]["steady_delivery_rate"]
                                     for r in cells})
    gap = abs(result["best"]["macro_dr"] - result["last"]["macro_dr"])
    result.update(best_last_dr_gap=gap, gap_pass=gap <= .02)
    return result


def _fit_model(
    *,
    spec: JobSpec,
    plan: ExperimentPlan,
    output_dir: Path,
    recipe_id: str,
    bundle: Any,
    config: Mapping[str, Any],
    runner_api: Any,
    scenario_api: Any,
) -> dict[str, Any]:
    if plan.training is None or plan.ood is None:
        raise PlanError("training job is missing training/OOD plan settings")
    training = plan.training
    if config.get("learning", {}).get("mode") != "train":
        raise PlanError("training jobs require config.learning.mode=train")
    checkpoints_dir = output_dir / "checkpoints"
    best_path = checkpoints_dir / f"{recipe_id}.best.pt"
    last_path = checkpoints_dir / f"{recipe_id}.last.pt"

    episodes: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    best_score: float | None = None
    best_zero_delivery: bool | None = None
    stale = 0
    best_checkpoint: dict[str, Any] | None = None
    stop_reason = "max_episodes"
    trainer: Any | None = None
    continuing_runner: Any | None = None
    previous_simulation: Any | None = None
    base_learning = config.get("learning", {})
    carry_replay = training.carries_replay(spec, base_learning)
    strata = int(base_learning.get("replay_strata", 1))
    # Base scenario is stratum zero. Keep the same id on each curriculum cycle.
    case_ids = {case.name: i % strata for i, case in enumerate(spec.episode_cases, 1)}
    clock_offset_s = 0.0
    max_updates = training.max_grad_updates_per_episode
    barrier = base_learning.get("edge_round_replay", False)
    if barrier:
        import resource
        from leo_fast.trainer import PyTorchDDQNTrainer
        _validate_round_plan(plan)
        trainer = PyTorchDDQNTrainer(config, device=spec.device)
        stores = []
        carry_replay = False
        case_ids = {c.name: i for i, c in enumerate(spec.episode_cases)}


    for episode_index in range(training.max_episodes):
        episode_t0 = time.monotonic()
        episode_seed = spec.seed if episode_index == 0 and not barrier else _derive_episode_seed(spec.seed, episode_index)
        episode_case = None
        if barrier:
            episode_cpu = time.process_time()
            episode_case = spec.episode_cases[episode_index % 4]
            episode_job, episode_bundle, episode_config = _round_episode(
                spec, episode_case, episode_seed, scenario_api)
            if episode_index % 4 == 0:
                behavior = trainer.begin_round(episode_index // 4, max_updates)
        elif episode_index == 0:
            episode_bundle = bundle
            episode_config = copy.deepcopy(dict(config))
        elif spec.episode_cases:
            episode_case = spec.episode_cases[(episode_index - 1) % len(spec.episode_cases)]
            episode_job = _case_job(spec, episode_case.scenario, device=spec.device)
            episode_bundle, episode_config = _materialize_bundle(
                episode_job, episode_seed, scenario_api, validate_strict=False
            )
            episode_config = _deep_merge(episode_config, spec.config_overrides)
            episode_config = _deep_merge(episode_config, episode_job.config_overrides)
        else:
            episode_bundle, episode_config = _materialize_bundle(spec, episode_seed, scenario_api)
            episode_config = _deep_merge(episode_config, spec.config_overrides)
            episode_config["seed"] = episode_seed
        if not barrier:
            _preserve_queue_policy(episode_config, spec)
            episode_config, _ = _bind_cohort_execution(
                spec.kind, spec.cohort, episode_config
            )
            if episode_config.get("strict_paper_mode") is True:
                from leo_fast import paper_contract
                paper_view = copy.deepcopy(dict(episode_config))
                paper_view.setdefault("device", spec.device)
                if isinstance(paper_view.get("orbit"), dict):
                    ep_ov = (
                        episode_job.overrides
                        if episode_case is not None
                        else spec.overrides
                    )
                    topo_mode = (
                        ep_ov.get("ephemeris_topology_mode")
                        or ep_ov.get("topology_mode")
                        or spec.overrides.get("ephemeris_topology_mode")
                        or spec.overrides.get("topology_mode")
                    )
                    if topo_mode is not None:
                        paper_view["orbit"]["topology_mode"] = topo_mode
                try:
                    paper_contract.validate_strict_paper_config(paper_view)
                except ValueError as exc:
                    raise PlanError(
                        f"strict_paper_mode episode contract violation: {exc}"
                    ) from exc
        static_before = copy.deepcopy(dict(episode_config))
        static_before.pop("seed", None)
        if episode_case is not None:
            if episode_job.scale != spec.scale or episode_config["learning"] != config["learning"]:
                raise PlanError("episode_cases must preserve training scale and learning settings")
        elif episode_index > 0:
            first_static = copy.deepcopy(dict(config))
            first_static.pop("seed", None)
            if _sha256_value(first_static) != _sha256_value(static_before):
                raise PlanError("episode-derived scenario changed non-seed configuration")
        if episode_config.get("learning", {}).get("mode") != "train":
            raise PlanError("episode config must retain learning.mode=train")
        episode_learning = episode_config["learning"]
        episode_survival_kappa = float(
            episode_learning.get("survival_kappa_per_s", 0.0)
        )
        episode_replay_stride = int(
            episode_learning.get("replay_insert_stride", 1)
        )
        if episode_config.get("learning", {}).get("epsilon_continuous") and training.max_episodes > 1:
            base_start = float(config["learning"]["epsilon_start"])
            base_end = float(config["learning"]["epsilon_end"])
            frac0 = episode_index / training.max_episodes
            frac1 = (episode_index + 1) / training.max_episodes
            ep_start = base_start + (base_end - base_start) * frac0
            ep_end = base_start + (base_end - base_start) * frac1
            episode_config["learning"]["epsilon_start"] = max(ep_start, ep_end)
            episode_config["learning"]["epsilon_end"] = ep_end
            episode_config["learning"]["epsilon_decay_s"] = max(
                1e-6, float(episode_config.get("duration_s", 6.0))
            )
        with stage("training_inputs"):
            material = _bundle_material(episode_bundle, episode_config)
        packet_count, bit_sum = _arrival_count_and_bits(material["arrivals"])
        train_metrics: list[Mapping[str, Any]] = []
        callback_updates = 0

        def callback(metrics: Mapping[str, Any]) -> None:
            nonlocal callback_updates
            if max_updates > 0 and callback_updates >= max_updates:
                raise EvaluationInvariantError(
                    f"optimizer callback exceeded max_grad_updates_per_episode={max_updates}"
                )
            callback_updates += 1
            row = {
                key: dict(value) if isinstance(value, Mapping) else value
                for key, value in metrics.items()
            }
            row.setdefault("grad_updates_this_episode", callback_updates)
            row.setdefault("survival_kappa_per_s", episode_survival_kappa)
            row.setdefault("replay_insert_stride", episode_replay_stride)
            train_metrics.append(row)

        episode_cells, episode_arrivals, episode_outages = _runner_inputs(material)
        training_kwargs: dict[str, Any] = {
            "device": spec.device,
            "ephemeris": getattr(episode_bundle, "ephemeris", None),
            "topology": getattr(episode_bundle, "topology", None),
        }
        flow_classes = _flow_classes(material)
        if flow_classes is not None:
            training_kwargs["flow_classes"] = flow_classes
        cap_kwargs: dict[str, Any] = {}
        if max_updates > 0:
            cap_kwargs["max_grad_updates_per_episode"] = max_updates
        train_count_before: tuple[int, ...] = ()
        regime_id = case_ids[episode_case.name] if episode_case else 0

        def set_metadata(sim: Any) -> None:
            if (
                not carry_replay
                and strata <= 1
                and base_learning.get("replay_retention_mode", "legacy_stride")
                == "legacy_stride"
            ):
                return
            setter = getattr(sim, "set_episode_metadata", None)
            if callable(setter):
                setter(episode_index, regime_id, clock_offset_s)
            elif strata > 1:
                raise PlanError("stratified replay requires native episode metadata")

        with stage("train_episode"):
            if barrier:
                train_count_before = trainer.train_counts
                _check_round_material(plan, episode_config, material, "train", episode_seed, episode_case.name)
                simulation_kwargs = {k: v for k,v in training_kwargs.items() if k != "device"}
                simulation = runner_api.create_simulation(
                    episode_config, episode_cells, episode_arrivals, episode_outages, **simulation_kwargs)
                set_metadata(simulation)
                simulation.sync_weights(behavior)
                simulation.run_until(episode_config["duration_s"])
                summary = simulation.finalize()
                diagnostics = simulation.edge_diagnostics()
                stores.append(simulation.take_round_store())
                if (stores[-1].regime != regime_id or stores[-1].seed != episode_seed
                        or stores[-1].policy_digest != hashlib.sha256(behavior).hexdigest()):
                    stores.clear()
                    raise PlanError("collection identity mismatch")
                if regime_id == 3:
                    diagnostics["fit"] = trainer.fit_round(stores, callback)
            elif episode_index == 0:
                continuing_runner = runner_api.TrainingRunner(
                    episode_config,
                    episode_cells,
                    episode_arrivals,
                    episode_outages,
                    **training_kwargs,
                )
                set_metadata(getattr(continuing_runner, "simulation", None))
                trainer = continuing_runner.trainer
                train_count_before = tuple(getattr(trainer, "train_counts", ()))
                run_kwargs = dict(cap_kwargs)
                if run_kwargs and not _accepts_keyword(
                    continuing_runner.run, "max_grad_updates_per_episode"
                ):
                    raise PlanError(
                        "runner.TrainingRunner.run must accept max_grad_updates_per_episode "
                        "when a per-episode gradient budget is configured"
                    )
                summary = continuing_runner.run(
                    batch_size=training.batch_size,
                    train_metrics_callback=callback,
                    **run_kwargs,
                )
                if carry_replay:
                    previous_simulation = getattr(
                        continuing_runner, "simulation", None
                    )
            else:
                train_count_before = tuple(getattr(trainer, "train_counts", ()))
                simulation_kwargs = {
                    key: value for key, value in training_kwargs.items()
                    if key != "device"
                }
                simulation = runner_api.create_simulation(
                    episode_config,
                    episode_cells,
                    episode_arrivals,
                    episode_outages,
                    **simulation_kwargs,
                )
                set_metadata(simulation)
                if training.replay_persistence == "carry" and previous_simulation is None:
                    raise PlanError("explicit replay carry requires a previous simulation")
                if carry_replay and previous_simulation is not None:
                    adopt = getattr(simulation, "adopt_replay_from", None)
                    if callable(adopt):
                        adopt(previous_simulation)
                    elif training.replay_persistence == "carry":
                        raise PlanError("explicit replay carry requires adopt_replay_from")
                run_kwargs = dict(cap_kwargs)
                if run_kwargs and not _accepts_keyword(
                    runner_api.train_until_done, "max_grad_updates_per_episode"
                ):
                    raise PlanError(
                        "runner.train_until_done must accept max_grad_updates_per_episode "
                        "when a per-episode gradient budget is configured"
                    )
                summary = runner_api.train_until_done(
                    simulation,
                    trainer,
                    batch_size=training.batch_size,
                    train_metrics_callback=callback,
                    **run_kwargs,
                )
                if carry_replay:
                    previous_simulation = simulation
        summary = _as_typed_summary(summary)
        train_count_after = tuple(getattr(trainer, "train_counts", ()))
        if (
            train_count_before
            and len(train_count_before) == len(train_count_after)
        ):
            grad_updates = sum(
                after - before
                for before, after in zip(
                    train_count_before, train_count_after, strict=True
                )
            )
        else:
            grad_updates = len(train_metrics)
        if barrier:
            if grad_updates != (max_updates if regime_id == 3 else 0) or grad_updates != callback_updates:
                raise PlanError("unexpected optimizer step delta")
        elif max_updates > 0 and grad_updates > max_updates:
            raise EvaluationInvariantError(
                f"actual grad_updates={grad_updates} exceeded "
                f"max_grad_updates_per_episode={max_updates}"
            )
        replay_rows = int(
            summary.get(
                "replay_stored_rows",
                summary.get(
                    "replay_rows", summary.get("replay_insertions", 0)
                ),
            )
        )
        replay_span_s = float(summary.get("replay_span_s", 0.0))
        conservation = _conservation_record(
            summary,
            input_packet_count=packet_count,
            input_bit_sum=bit_sum,
        )
        runs.append(
            {
                "label": f"train_episode_{episode_index:04d}",
                "summary": summary,
                "conservation": conservation,
                "input_packet_count": packet_count,
                "input_bit_sum": bit_sum,
                "config_sha256": _sha256_value(episode_config),
                "input_sha256": _input_sha256(material),
            }
        )
        episode_record = {
            "episode": episode_index,
            "episode_seed": episode_seed,
            "summary": summary,
            "conservation": conservation,
            "training_metrics": _training_metric_stats(train_metrics),
            "effective_config": _jsonable(episode_config),
            "config_sha256": _sha256_value(episode_config),
            "input_sha256": runs[-1]["input_sha256"],
            "survival_kappa_per_s": episode_survival_kappa,
            "replay_insert_stride": episode_replay_stride,
            "replay_rows": replay_rows,
            "replay_span_s": replay_span_s,
            "grad_updates_this_episode": grad_updates,
        }
        if episode_case is not None:
            episode_record["case"] = episode_case.as_mapping()
        if strata > 1 or training.replay_persistence != "auto_legacy":
            episode_record.update(regime_id=regime_id, clock_offset_s=clock_offset_s)
        clock_offset_s += float(summary["end_s"])
        if barrier:
            episode_record.update(round=episode_index // 4, diagnostics=diagnostics,
                                  collection_horizon_s=episode_config["duration_s"],
                                  measured_window_s=[2, 12],
                                  cpu_s=time.process_time()-episode_cpu,
                                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                  (1 if sys.platform == "darwin" else 1024))
        episodes.append(episode_record)
        if episode_index == 0 and not barrier:
            del continuing_runner
        else:
            del simulation, simulation_kwargs
        del episode_bundle, material, episode_cells, episode_arrivals, episode_outages, training_kwargs

        should_validate = (
            (episode_index + 1) % training.validation_every == 0
            or episode_index + 1 == training.max_episodes
        )
        if plan.validation_points:
            should_validate = episode_index in plan.validation_points
        if should_validate:
            val_t0 = time.monotonic()
            candidate_path = checkpoints_dir / f"{recipe_id}.validation-{episode_index:04d}.pt"
            candidate = _save_checkpoint(trainer, candidate_path)
            validation_cases = plan.validation_cases
            validation_rows = []
            for case in (validation_cases or (None,)):
                case_spec = (
                    None if case is None
                    else _case_job(spec, case.scenario, device="cpu")
                )
                for seed in plan.validation_seeds:
                    row = _evaluate_checkpoint(
                        spec=spec,
                        plan=plan,
                        eval_spec=case_spec,
                        checkpoint_dir=checkpoints_dir,
                        checkpoint_record=candidate,
                        seed=seed,
                        phase="validation" if case is None else f"validation_{case.name}",
                        checkpoint_role="candidate",
                        runner_api=runner_api,
                        scenario_api=scenario_api,
                    )
                    if case is not None:
                        row = {**row, "case": case.name}
                    validation_rows.append(row)
            for row in validation_rows:
                case_label = f"_{row['case']}" if "case" in row else ""
                runs.append(
                    {
                        "label": (f"validation_episode_{episode_index:04d}"
                                  f"_seed_{row['seed']}{case_label}"),
                        "summary": row["summary"],
                        "conservation": row["conservation"],
                        "input_packet_count": row["conservation"]["expected_packets"],
                        "input_bit_sum": row["conservation"]["expected_bits"],
                        "config_sha256": row["identity"]["config_sha256"],
                        "input_sha256": row["identity"]["input_sha256"],
                    }
                )
            validation_metrics: dict[str, dict[str, Any]] = {}
            for metric_key in _VALIDATION_METRIC_KEYS:
                aggregate = _aggregate_metric(
                    [
                        _handle_summary_metric(row["summary"], metric_key)
                        for row in validation_rows
                    ],
                    _direction_for(
                        metric_key,
                        dict(METRIC_DIRECTIONS, **dict(plan.metric_directions)),
                    ),
                )
                if validation_cases:
                    aggregate.update(ci95_low=None, ci95_high=None, ci_method=None)
                aggregate["sample_level"] = "case_seed" if validation_cases else "seed"
                aggregate["scope"] = "validation"
                validation_metrics[metric_key] = aggregate
            metric = training.stopping_metric
            if validation_cases:
                stopping_values = []
                for seed in plan.validation_seeds:
                    case_values = [
                        _handle_summary_metric(row["summary"], metric)
                        for row in validation_rows if row["seed"] == seed
                    ]
                    if not case_values or any(value is None for value in case_values):
                        raise EvaluationInvariantError(
                            f"stopping metric {metric!r} is missing for validation "
                            f"seed {seed} in validation_cases"
                        )
                    stopping_values.append(
                        statistics.fmean(float(value) for value in case_values)
                    )
                validation_metrics[metric] = _aggregate_metric(
                    stopping_values, training.stopping_direction
                )
                validation_metrics[metric]["sample_level"] = "seed"
                validation_metrics[metric]["scope"] = "validation"
            else:
                stopping_values = [
                    _handle_summary_metric(row["summary"], metric)
                    for row in validation_rows
                ]
                if metric not in validation_metrics:
                    validation_metrics[metric] = _aggregate_metric(
                        stopping_values,
                        training.stopping_direction,
                    )
                    validation_metrics[metric]["sample_level"] = "seed"
                    validation_metrics[metric]["scope"] = "validation"
            expected_validation_samples = len(plan.validation_seeds)
            stopping_aggregate = validation_metrics[metric]
            if (
                len(stopping_values) != expected_validation_samples
                or stopping_aggregate["n"] != expected_validation_samples
                or stopping_aggregate["missing"] != 0
            ):
                raise EvaluationInvariantError(
                    "stopping metric must be present for every validation seed: "
                    f"metric={metric!r}, expected={expected_validation_samples}, "
                    f"n={stopping_aggregate['n']}, missing={stopping_aggregate['missing']}"
                )
            missing_finite = [
                seed
                for seed, value in zip(plan.validation_seeds, stopping_values, strict=True)
                if value is None
                or type(value) not in (int, float)
                or not math.isfinite(float(value))
            ]
            if missing_finite:
                raise EvaluationInvariantError(
                    f"stopping metric {metric!r} is missing/non-finite for seeds {missing_finite}"
                )
            score_value = statistics.fmean(float(value) for value in stopping_values)
            candidate_zero_delivery = False
            if plan.validation_limits:
                score_value = _guarded_delivery(validation_rows, plan.validation_limits)
                candidate_zero_delivery = _guarded_rows_have_zero_delivery(validation_rows)
                metric = "guarded_delivery"
            if not math.isfinite(score_value):
                raise EvaluationInvariantError(
                    f"stopping metric {metric!r} produced non-finite mean {score_value!r}"
                )
            if plan.validation_limits:
                improved = _is_guarded_improvement(
                    float(score_value),
                    candidate_zero_delivery,
                    best_score,
                    best_zero_delivery,
                    training.stopping_direction,
                    training.min_delta,
                )
            else:
                improved = _is_improvement(
                    float(score_value),
                    best_score,
                    training.stopping_direction,
                    training.min_delta,
                )
            if improved:
                best_score = float(score_value)
                best_zero_delivery = candidate_zero_delivery
                stale = 0
                best_checkpoint = _save_checkpoint(trainer, best_path)
            else:
                stale += 1
            validation_history.append(
                {
                    "episode": episode_index,
                    "episode_seed": episode_seed,
                    "checkpoint": candidate,
                    "rows": validation_rows,
                    "metrics": validation_metrics,
                    "stopping_metric": metric,
                    "stopping_direction": training.stopping_direction,
                    "score": score_value,
                    "improved": improved,
                    "stale_validations": stale,
                }
            )
            ep_wall = time.monotonic() - episode_t0
            val_wall = time.monotonic() - val_t0
            print(
                f"[train] ep={episode_index + 1:02d}/{training.max_episodes} "
                f"train_s={ep_wall - val_wall:.1f} val_s={val_wall:.1f} "
                f"score={score_value:.4f} best={best_score:.4f} improved={improved}",
                flush=True,
            )
            if (not barrier and training.patience > 0 and not improved and episode_index + 1 >= training.min_episodes
                    and stale >= training.patience):
                stop_reason = "validation_plateau"
                break
        else:
            print(
                f"[train] ep={episode_index + 1:02d}/{training.max_episodes} "
                f"train_s={time.monotonic() - episode_t0:.1f}",
                flush=True,
            )

    if trainer is None:
        raise RuntimeError("training loop did not construct a trainer")
    if best_checkpoint is None:
        raise EvaluationInvariantError(
            "training produced no finite best validation score; refusing to invent a fallback best checkpoint"
        )
    last_checkpoint = _save_checkpoint(trainer, last_path)
    if last_checkpoint["sha256"] != _sha256_file(last_path):
        raise RuntimeError("last checkpoint checksum changed immediately after writing")
    return dict(episodes=episodes, validation_history=validation_history, runs=runs,
                best_score=best_score, best_checkpoint=best_checkpoint,
                last_checkpoint=last_checkpoint, stop_reason=stop_reason)


def _stage(path: Path, binding: str, compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    if path.is_symlink():
        raise ReceiptError(f"unsafe stage path {path}")
    if path.exists():
        record = _load_json(path)
        _verify_seal(record)
        if record["binding"] != binding:
            raise ReceiptError("stage inputs changed")
        return record["result"]
    result = compute()
    _atomic_write_json(path, _seal_receipt({"binding": binding, "result": result}))
    return result


def _cell_key(task, binding):
    return _sha256_value([binding, task["phase"], task["seed"], task["checkpoint_role"],
                          task["checkpoint_record"]["sha256"]])


def _final_tasks(plan, spec, checkpoints_dir, records):
    def targets():
        if not plan.challenge_only:
            for role in ("best", "last"):
                yield role, "heldout_final", None
                yield role, "ood_final", plan.ood
        for role in (("best", "last") if plan.challenge_last else ("best",)):
            for case in plan.evaluation_cases:
                yield role, f"challenge_{case.name}", case.scenario

    for role, phase, case in targets():
        for seed in plan.eval_seeds:
            task = dict(spec=spec, plan=plan, checkpoint_dir=str(checkpoints_dir),
                        checkpoint_record=records.get(role), seed=seed,
                        phase=phase, checkpoint_role=role)
            if case:
                task["eval_spec"] = _case_job(spec, case, device="cpu")
            yield task


def _evaluate_cell(task, stage_dir, binding, runner_api, scenario_api, *, require_cached=False):
    def evaluate():
        if require_cached:
            raise ReceiptError("incomplete evaluation stage")
        return _evaluate_task(task, runner_api=runner_api, scenario_api=scenario_api)

    if stage_dir is None:
        return evaluate()
    key = _cell_key(task, binding)
    return _stage(stage_dir / "evaluation" / f"{key}.json", key, evaluate)


def _run_training_job(
    *,
    spec: JobSpec,
    plan: ExperimentPlan,
    output_dir: Path,
    recipe_id: str,
    bundle: Any,
    input_binding: str,
    pool_stage: str | None = None,
    config: Mapping[str, Any],
    runner_api: Any,
    scenario_api: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if plan.training is None or plan.ood is None:
        raise PlanError("training job is missing training/OOD plan settings")
    training = plan.training
    if config.get("learning", {}).get("mode") != "train":
        raise PlanError("training jobs require config.learning.mode=train")
    checkpoints_dir = output_dir / "checkpoints"
    best_path = checkpoints_dir / f"{recipe_id}.best.pt"

    staged = (pool_stage or spec.cohort == "edge_tree" or "paired_design" in plan.metadata) and plan.evaluation_workers == 1
    stage_dir = output_dir / "stages" / recipe_id if staged else None
    binding = _sha256_value([recipe_id, input_binding])

    def fit():
        if pool_stage == "finalize":
            raise ReceiptError("missing training stage")
        fitted = _fit_model(spec=spec, plan=plan, output_dir=output_dir, recipe_id=recipe_id,
                          bundle=bundle, config=config, runner_api=runner_api,
                          scenario_api=scenario_api)

        return dict(fitted, input_binding=input_binding)

    state = fit() if stage_dir is None else _stage(stage_dir / "training.json", binding, fit)
    episodes, runs = state["episodes"], state["runs"]
    validation_history = state["validation_history"]
    best_score, stop_reason = state["best_score"], state["stop_reason"]
    best_checkpoint, last_checkpoint = state["best_checkpoint"], state["last_checkpoint"]
    if staged:
        _checkpoint_record_path(checkpoints_dir, "best", best_checkpoint)
        _checkpoint_record_path(checkpoints_dir, "last", last_checkpoint)
        for entry in validation_history:
            _checkpoint_record_path(checkpoints_dir, "validation", entry["checkpoint"])
    del bundle
    if pool_stage == "train":
        return {}, {}
    final_evaluations: list[dict[str, Any]] = []
    evaluation_tasks = list(_final_tasks(plan, spec, checkpoints_dir,
                                        {"best": best_checkpoint, "last": last_checkpoint}))
    if plan.evaluation_workers == 1:
        evaluated = [
            _evaluate_cell(task, stage_dir, binding, runner_api, scenario_api,
                           require_cached=pool_stage == "finalize")
            for task in evaluation_tasks
        ]
    else:
        evaluated = _evaluate_tasks_parallel(
            evaluation_tasks,
            workers=plan.evaluation_workers,
            runner_api=runner_api,
            scenario_api=scenario_api,
        )
    for task, row in zip(evaluation_tasks, evaluated):
        expected_checkpoint = task["checkpoint_record"]
        if row["checkpoint_sha256_before"] != expected_checkpoint["sha256"]:
            raise EvaluationInvariantError(
                f"{task['checkpoint_role']} checkpoint changed before "
                f"{task['phase']} evaluation"
            )
        final_evaluations.append(row)
        runs.append({
            "label": f"{task['phase']}_{task['checkpoint_role']}_seed_{task['seed']}",
            "summary": row["summary"],
            "conservation": row["conservation"],
            "input_packet_count": row["conservation"]["expected_packets"],
            "input_bit_sum": row["conservation"]["expected_bits"],
            "config_sha256": row["identity"]["config_sha256"],
            "input_sha256": row["identity"]["input_sha256"],
        })
    queue_probe = None
    if spec.cohort == "edge_tree_b3" and not plan.challenge_only:
        probe_seed = plan.eval_seeds[0]
        probe_bundle, probe_config = _materialize_bundle(spec, probe_seed, scenario_api)
        probe_learning = probe_config["learning"]
        probe_count = min(2048, probe_learning["replay_capacity_per_agent"])
        probe_learning.update(epsilon_start=0.0, epsilon_end=0.0, batch_size=probe_count)
        probe_stop = (probe_config["warmup_s"] + probe_config["duration_s"]) / 2
        probe_material = _bundle_material(probe_bundle, probe_config)
        probe_runner = runner_api.TrainingRunner(
            probe_config, *_runner_inputs(probe_material), device="cpu",
            ephemeris=probe_bundle.ephemeris, topology=probe_bundle.topology,
        )
        probe_runner.trainer.load_checkpoint(best_path)
        probe_runner.simulation.sync_weights(probe_runner.trainer.export_flat_weights())
        probe_runner.simulation.run_until(probe_stop)
        ready = probe_runner.simulation.run_until_train_ready()
        if not ready or probe_runner.simulation.now() != probe_stop:
            raise EvaluationInvariantError("B3 held-out auxiliary probe has insufficient replay at cutoff")
        probe_batch = probe_runner.simulation.sample_replay(0, probe_count)
        queue_probe = {
            **probe_runner.trainer.edge_queue_probe(probe_batch),
            "seed": probe_seed,
            "cutoff_s": probe_stop,
            "replay_rows": probe_count,
            "checkpoint_sha256": best_checkpoint["sha256"],
            "input_sha256": _input_sha256(probe_material),
            "config_sha256": _sha256_value(probe_config),
            "optimizer_updates": 0,
        }
    training_payload = {
        "settings": training.as_mapping(),
        "stop_reason": stop_reason,
        "episodes_completed": len(episodes),
        "best_score": best_score,
        "best_checkpoint": best_checkpoint,
        "last_checkpoint": last_checkpoint,
        "episodes": episodes,
        "validation_history": validation_history,
        "final_evaluation": final_evaluations,
        "optimizer_updates_frozen_evaluation": 0,
        "continuing_trainer_instances": 1,
        "validation_checkpoint_scope": "all_validations",
        "resume_scope": "training_and_cells" if staged else "job_level_only",
        "intra_job_resume_supported": staged,
        "survival_kappa_per_s": float(
            config.get("learning", {}).get("survival_kappa_per_s", 0.0)
        ),
        "replay_insert_stride": int(
            config.get("learning", {}).get("replay_insert_stride", 1)
        ),
        "replay_rows": episodes[-1]["replay_rows"] if episodes else 0,
        "replay_span_s": episodes[-1]["replay_span_s"] if episodes else 0.0,
        "grad_updates_this_episode": (
            episodes[-1]["grad_updates_this_episode"] if episodes else 0
        ),
    }
    if config["learning"].get("edge_round_replay") and final_evaluations:
        training_payload["paired_metrics"] = _round_metrics(final_evaluations)
    if queue_probe is not None:
        training_payload["edge_queue_probe"] = queue_probe
    checkpoints_payload = {
        "best": best_checkpoint,
        "last": last_checkpoint,
        "candidate": validation_history[-1]["checkpoint"],
    }
    if training_payload["best_checkpoint"] != checkpoints_payload["best"]:
        raise EvaluationInvariantError("training best checkpoint pointer diverged")
    if training_payload["last_checkpoint"] != checkpoints_payload["last"]:
        raise EvaluationInvariantError("training last checkpoint pointer diverged")
    return training_payload, {
        "runs": runs,
        "checkpoints": checkpoints_payload,
    }


# ---------------------------------------------------------------------------
# Receipt creation, checksum verification, and resume


def _receipt_integrity(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    normalized_runs = []
    total_packets = 0
    total_bits = 0
    total_expected_packets = 0
    total_expected_bits = 0
    for index, run in enumerate(runs):
        conservation = run["conservation"]
        try:
            packet_sum = _nonnegative_int(
                conservation["packet_sum"], f"run[{index}].conservation.packet_sum"
            )
            bit_sum = _nonnegative_int(
                conservation["bit_sum"], f"run[{index}].conservation.bit_sum"
            )
            expected_packets = _nonnegative_int(
                conservation["expected_packets"], f"run[{index}].conservation.expected_packets"
            )
            expected_bits = _nonnegative_int(
                conservation["expected_bits"], f"run[{index}].conservation.expected_bits"
            )
            packet_diff = _exact_int(
                conservation["packet_diff"], f"run[{index}].conservation.packet_diff"
            )
            bit_diff = _exact_int(
                conservation["bit_diff"], f"run[{index}].conservation.bit_diff"
            )
            ingress_packet_diff = _exact_int(
                conservation["ingress_packet_diff"],
                f"run[{index}].conservation.ingress_packet_diff",
            )
            ingress_bit_diff = _exact_int(
                conservation["ingress_bit_diff"],
                f"run[{index}].conservation.ingress_bit_diff",
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConservationError(str(exc)) from exc
        if conservation.get("ok") is not True:
            raise ConservationError(f"run[{index}] is not conserved")
        if any(value != 0 for value in (packet_diff, bit_diff, ingress_packet_diff, ingress_bit_diff)):
            raise ConservationError(f"run[{index}] has a non-zero conservation diff")
        if packet_sum != expected_packets:
            raise ConservationError(
                f"run[{index}] packet sum {packet_sum} != expected {expected_packets}"
            )
        if bit_sum != expected_bits:
            raise ConservationError(
                f"run[{index}] bit sum {bit_sum} != expected {expected_bits}"
            )
        total_packets += packet_sum
        total_bits += bit_sum
        total_expected_packets += expected_packets
        total_expected_bits += expected_bits
        normalized_runs.append(
            {
                "label": run["label"],
                "packet_sum": packet_sum,
                "bit_sum": bit_sum,
                "expected_packets": expected_packets,
                "expected_bits": expected_bits,
                "packet_diff": packet_diff,
                "bit_diff": bit_diff,
                "ingress_packet_diff": ingress_packet_diff,
                "ingress_bit_diff": ingress_bit_diff,
                "ok": True,
            }
        )
    return {
        "runs": normalized_runs,
        "packet_sum": total_packets,
        "bit_sum": total_bits,
        "expected_packet_sum": total_expected_packets,
        "expected_bit_sum": total_expected_bits,
        "packet_sum_equal": total_packets == total_expected_packets,
        "bit_sum_equal": total_bits == total_expected_bits,
        "all_runs_conserved": True,
    }


def _seal_receipt(receipt: MutableMapping[str, Any] | dict[str, Any]) -> dict[str, Any]:
    finalized = copy.deepcopy(dict(receipt))
    finalized.pop("integrity_hash", None)
    finalized["integrity_hash"] = _sha256_value(finalized)
    return finalized


def _verify_seal(receipt: Mapping[str, Any]) -> None:
    if "integrity_hash" not in receipt:
        raise ReceiptError("receipt is missing checksum field integrity_hash")
    claimed = receipt["integrity_hash"]
    if not isinstance(claimed, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed):
        raise ReceiptError("receipt integrity_hash checksum is malformed")
    candidate = copy.deepcopy(dict(receipt))
    candidate.pop("integrity_hash", None)
    actual = _sha256_value(candidate)
    if actual != claimed:
        raise ReceiptError("receipt checksum mismatch (corrupted or replaced evidence file)")


def _checkpoint_record_path(
    checkpoint_dir: Path,
    role: str,
    record: Any,
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ReceiptError(f"checkpoint {role!r} record must be a mapping")
    required = {"path", "sha256", "bytes"}
    missing = sorted(required - set(record))
    if missing:
        raise ReceiptError(f"checkpoint {role!r} is missing fields: {', '.join(missing)}")
    unknown = sorted(set(record) - required)
    if unknown:
        raise ReceiptError(f"checkpoint {role!r} has unknown fields: {', '.join(unknown)}")
    relative_value = record["path"]
    if not isinstance(relative_value, str) or not relative_value:
        raise ReceiptError(f"checkpoint {role!r}.path must be a non-empty string")
    relative = Path(relative_value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ReceiptError(f"checkpoint {role!r}.path must stay within {checkpoint_dir}")
    path = (checkpoint_dir / relative).resolve()
    try:
        path.relative_to(checkpoint_dir.resolve())
    except ValueError as exc:
        raise ReceiptError(f"checkpoint {role!r}.path escapes {checkpoint_dir}") from exc
    if not path.is_file():
        raise ReceiptError(f"checkpoint {role!r} is missing: {path}")
    expected_sha = record["sha256"]
    if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ReceiptError(f"checkpoint {role!r}.sha256 must be lowercase SHA-256")
    try:
        expected_bytes = _nonnegative_int(record["bytes"], f"checkpoint {role!r}.bytes")
    except (TypeError, ValueError) as exc:
        raise ReceiptError(str(exc)) from exc
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ReceiptError(
            f"checkpoint {role!r} size mismatch: actual {actual_bytes}, expected {expected_bytes}"
        )
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha:
        raise ReceiptError(
            f"checkpoint {role!r} SHA-256 mismatch: actual {actual_sha}, expected {expected_sha}"
        )
    return {"path": relative.as_posix(), "sha256": actual_sha, "bytes": actual_bytes}


def _verify_checkpoint_artifacts(
    checkpoint_dir: Path,
    checkpoints: Any,
    *,
    job_kind: str,
) -> dict[str, Any]:
    if not isinstance(checkpoints, Mapping):
        raise ReceiptError("receipt checkpoints section must be a mapping")
    if job_kind == "train":
        required = {"best", "last", "candidate"}
        missing = sorted(required - set(checkpoints))
        if missing:
            raise ReceiptError(f"training receipt is missing checkpoints: {', '.join(missing)}")
    elif job_kind == "analytic":
        if checkpoints:
            raise ReceiptError("analytic receipt must not declare checkpoint artifacts")
    elif job_kind == "frozen_eval":
        if checkpoints:
            raise ReceiptError("frozen_eval receipt must not declare checkpoint artifacts")
    else:
        raise ReceiptError(f"unsupported receipt job kind {job_kind!r}")
    unknown = sorted(set(checkpoints) - {"best", "last", "candidate"})
    if unknown:
        raise ReceiptError(f"receipt has unknown checkpoint roles: {', '.join(unknown)}")
    return {
        role: _checkpoint_record_path(checkpoint_dir, role, record)
        for role, record in checkpoints.items()
    }


def _verify_frozen_eval_receipt(
    receipt: Mapping[str, Any],
    receipt_identity: Mapping[str, Any],
    job: Mapping[str, Any],
) -> None:
    checkpoint_path = job.get("checkpoint_path")
    checkpoint_sha = job.get("checkpoint_sha256")
    checkpoint_role = job.get("checkpoint_role")
    if not isinstance(checkpoint_role, str) or not checkpoint_role:
        raise ReceiptError("frozen_eval receipt job checkpoint_role is malformed")
    _verify_frozen_checkpoint_fields(checkpoint_path, checkpoint_sha)
    provenance = receipt.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ReceiptError("frozen_eval receipt provenance is missing")
    expected_provenance = {
        "origin_commit": job.get("origin_commit"),
        "origin_plan_sha256": job.get("origin_plan_sha256"),
        "checkpoint_role": checkpoint_role,
        "checkpoint_sha256": checkpoint_sha,
    }
    for key, expected in expected_provenance.items():
        if provenance.get(key) != expected:
            raise ReceiptError(f"frozen_eval receipt provenance {key} mismatch")
    execution = receipt_identity.get("execution")
    if not isinstance(execution, Mapping):
        raise ReceiptError("frozen_eval receipt execution identity is malformed")
    eval_seeds_raw = execution.get("eval_seeds")
    cases_raw = execution.get("evaluation_cases")
    if not isinstance(eval_seeds_raw, list) or not eval_seeds_raw:
        raise ReceiptError("frozen_eval receipt eval_seeds identity is malformed")
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ReceiptError("frozen_eval receipt evaluation_cases identity is malformed")
    try:
        expected_seeds = {
            _nonnegative_int(seed, "identity.execution.eval_seeds[]")
            for seed in eval_seeds_raw
        }
    except (TypeError, ValueError) as exc:
        raise ReceiptError(str(exc)) from exc
    cases = {}
    for case in cases_raw:
        if not isinstance(case, Mapping) or not isinstance(case.get("name"), str):
            raise ReceiptError("frozen_eval receipt evaluation_cases identity is malformed")
        cases[f"challenge_{case['name']}"] = case
    final_evaluation = receipt.get("final_evaluation")
    if not isinstance(final_evaluation, list):
        raise ReceiptError("frozen_eval receipt final_evaluation is missing")
    expected_pairs = {(phase, seed) for phase in cases for seed in expected_seeds}
    observed_pairs = set()
    for row in final_evaluation:
        if not isinstance(row, Mapping):
            raise ReceiptError("frozen_eval final evaluation row must be a mapping")
        phase = row.get("phase")
        try:
            seed = _nonnegative_int(row.get("seed"), "final_evaluation.seed")
        except (TypeError, ValueError) as exc:
            raise ReceiptError(str(exc)) from exc
        key = (phase, seed)
        if key in observed_pairs:
            raise ReceiptError("frozen_eval final_evaluation has duplicate case/seed rows")
        observed_pairs.add(key)
        if row.get("checkpoint_role") != checkpoint_role:
            raise ReceiptError("frozen_eval final evaluation checkpoint_role mismatch")
        if (
            row.get("checkpoint_sha256_before") != checkpoint_sha
            or row.get("checkpoint_sha256_after") != checkpoint_sha
        ):
            raise ReceiptError("frozen_eval final evaluation checkpoint hash mismatch")
        if row.get("optimizer_updates") != 0:
            raise ReceiptError("frozen_eval final evaluation reported optimizer updates")
        row_summary = row.get("summary")
        if not isinstance(row_summary, Mapping):
            raise ReceiptError("frozen_eval final evaluation summary is malformed")
        if "training_batches" not in row_summary:
            raise ReceiptError("frozen_eval final evaluation summary missing training_batches")
        training_batches = row_summary["training_batches"]
        if isinstance(training_batches, bool) or training_batches != 0:
            raise ReceiptError("frozen_eval final evaluation summary reported training batches")
        row_identity = row.get("identity")
        if not isinstance(row_identity, Mapping):
            raise ReceiptError("frozen_eval final evaluation identity is malformed")
        if (
            row_identity.get("checkpoint_sha256") != checkpoint_sha
            or row_identity.get("source_commit") != receipt_identity.get("source_commit")
            or row_identity.get("checkpoint_role") != checkpoint_role
        ):
            raise ReceiptError(
                "frozen_eval final evaluation did not retain its frozen identity"
            )
        if (
            isinstance(row_identity.get("seed"), bool)
            or row_identity.get("seed") != seed
            or row_identity.get("phase") != phase
        ):
            raise ReceiptError(
                "frozen_eval final evaluation identity seed/phase mismatch"
            )
        try:
            _validate_execution_semantics(
                "frozen_eval",
                str(job.get("cohort")),
                row_identity.get("actual_execution"),
                allowed_learning_modes={"frozen"},
            )
        except PlanError as exc:
            raise ReceiptError(
                f"frozen_eval final evaluation actual_execution is invalid: {exc}"
            ) from exc
        row_execution = row_identity.get("actual_execution")
        if not isinstance(row_execution, Mapping) or row_identity.get(
            "actual_routing"
        ) != row_execution.get("routing"):
            raise ReceiptError("frozen_eval final evaluation actual_routing mismatch")
        effective = row_identity.get("effective_config")
        effective_learning = (
            effective.get("learning") if isinstance(effective, Mapping) else None
        )
        if not isinstance(effective_learning, Mapping) or effective_learning.get("mode") != "frozen":
            raise ReceiptError("frozen_eval final evaluation effective_config is not frozen")
        if (
            not isinstance(effective, Mapping)
            or isinstance(effective.get("seed"), bool)
            or effective.get("seed") != seed
        ):
            raise ReceiptError("frozen_eval final evaluation effective_config seed mismatch")
        if phase in cases:
            case = cases[phase]
            expected_case = (
                case["scenario"],
                case["scale"] or job["scale"],
                case["arm"],
            )
            if tuple(row.get(field) for field in ("scenario", "scale", "arm")) != expected_case:
                raise ReceiptError("frozen_eval final evaluation case identity mismatch")
            if tuple(row_identity.get(field) for field in ("scenario", "scale", "arm")) != expected_case:
                raise ReceiptError("frozen_eval final evaluation identity case mismatch")
    if observed_pairs != expected_pairs or len(final_evaluation) != len(expected_pairs):
        raise ReceiptError("frozen_eval final_evaluation coverage mismatch")


def _verify_receipt(
    path: Path,
    *,
    expected_recipe_id: str,
    expected_identity: Mapping[str, Any],
    checkpoint_dir: Path,
    expected_status: str = "success",
) -> dict[str, Any]:
    receipt = _load_json(path)
    if not isinstance(receipt, Mapping):
        raise ReceiptError("receipt root must be an object")
    _verify_seal(receipt)
    if receipt.get("schema_version") != RECEIPT_SCHEMA:
        raise ReceiptError("receipt schema_version mismatch")
    if receipt.get("recipe_id") != expected_recipe_id:
        raise ReceiptError("receipt recipe_id does not match the requested job")
    if receipt.get("status") != expected_status:
        raise ReceiptError(
            f"receipt is terminal with status={receipt.get('status')!r}; refusing to resume"
        )
    if receipt.get("integrity_semantics") != "checksum_only_not_authentication":
        raise ReceiptError("receipt integrity semantics are missing or unsupported")
    receipt_identity = receipt.get("identity")
    if receipt_identity != _jsonable(expected_identity):
        raise ReceiptError("receipt identity does not match exact commit/config/input identity")
    if not isinstance(receipt_identity, Mapping):
        raise ReceiptError("receipt identity is malformed")
    if receipt.get("job_id") not in (_job_id(receipt_identity), _sha256_value(receipt_identity)):
        raise ReceiptError("receipt job_id does not match receipt identity")
    identity_job = receipt_identity.get("job")
    if not isinstance(identity_job, Mapping):
        raise ReceiptError("receipt identity job is malformed")
    identity_kind = str(identity_job.get("kind"))
    try:
        _validate_execution_semantics(
            identity_kind,
            str(identity_job.get("cohort")),
            receipt_identity.get("actual_execution"),
            allowed_learning_modes=(
                None if identity_kind == "analytic"
                else ({"frozen"} if identity_kind == "frozen_eval" else {"train"})
            ),
        )
    except PlanError as exc:
        raise ReceiptError(f"receipt actual_execution is invalid: {exc}") from exc
    actual_execution = receipt_identity.get("actual_execution")
    if not isinstance(actual_execution, Mapping) or receipt_identity.get(
        "actual_routing"
    ) != actual_execution.get("routing"):
        raise ReceiptError("receipt actual_routing does not match actual_execution")
    integrity = receipt.get("integrity")
    if not isinstance(integrity, Mapping):
        raise ReceiptError("receipt integrity section is missing")
    runs = integrity.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ReceiptError("receipt has no conserved runs")
    packet_sum = 0
    bit_sum = 0
    expected_packets = 0
    expected_bits = 0
    for index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise ReceiptError(f"receipt run[{index}] is malformed")
        if run.get("ok") is not True:
            raise ReceiptError(f"receipt run[{index}] is not terminal-conserved")
        try:
            diffs = {
                field: _exact_int(run[field], f"receipt run[{index}].{field}")
                for field in (
                    "packet_diff",
                    "bit_diff",
                    "ingress_packet_diff",
                    "ingress_bit_diff",
                )
            }
            run_packet_sum = _nonnegative_int(
                run["packet_sum"], f"receipt run[{index}].packet_sum"
            )
            run_bit_sum = _nonnegative_int(run["bit_sum"], f"receipt run[{index}].bit_sum")
            run_expected_packets = _nonnegative_int(
                run["expected_packets"], f"receipt run[{index}].expected_packets"
            )
            run_expected_bits = _nonnegative_int(
                run["expected_bits"], f"receipt run[{index}].expected_bits"
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ReceiptError(str(exc)) from exc
        if any(value != 0 for value in diffs.values()):
            raise ReceiptError(f"receipt run[{index}] has a non-zero conservation diff")
        if run_packet_sum != run_expected_packets:
            raise ReceiptError(f"receipt run[{index}] packet sum is not equal")
        if run_bit_sum != run_expected_bits:
            raise ReceiptError(f"receipt run[{index}] bit sum is not equal")
        packet_sum += run_packet_sum
        bit_sum += run_bit_sum
        expected_packets += run_expected_packets
        expected_bits += run_expected_bits
    try:
        recorded_packet_sum = _nonnegative_int(integrity["packet_sum"], "integrity.packet_sum")
        recorded_bit_sum = _nonnegative_int(integrity["bit_sum"], "integrity.bit_sum")
        recorded_expected_packets = _nonnegative_int(
            integrity["expected_packet_sum"], "integrity.expected_packet_sum"
        )
        recorded_expected_bits = _nonnegative_int(
            integrity["expected_bit_sum"], "integrity.expected_bit_sum"
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReceiptError(str(exc)) from exc
    if recorded_packet_sum != packet_sum or recorded_bit_sum != bit_sum:
        raise ReceiptError("receipt aggregate packet/bit sums do not match its runs")
    if recorded_expected_packets != expected_packets:
        raise ReceiptError("receipt expected packet sum does not match its runs")
    if recorded_expected_bits != expected_bits:
        raise ReceiptError("receipt expected bit sum does not match its runs")
    if integrity.get("packet_sum_equal") is not True or packet_sum != expected_packets:
        raise ReceiptError("receipt packet sums are not equal")
    if integrity.get("bit_sum_equal") is not True or bit_sum != expected_bits:
        raise ReceiptError("receipt bit sums are not equal")
    if integrity.get("all_runs_conserved") is not True:
        raise ReceiptError("receipt does not certify all runs conserved")
    job = receipt_identity.get("job") if isinstance(receipt_identity, Mapping) else None
    if not isinstance(job, Mapping):
        raise ReceiptError("receipt identity job is malformed")
    checkpoint_records = receipt.get("checkpoints")
    if job.get("kind") == "train":
        if checkpoint_records is None:
            raise ReceiptError("training receipt is missing checkpoints")
        verified_checkpoints = _verify_checkpoint_artifacts(
            checkpoint_dir,
            checkpoint_records,
            job_kind="train",
        )
        execution = receipt_identity.get("execution")
        if not isinstance(execution, Mapping):
            raise ReceiptError("training receipt execution identity is malformed")
        expected_seeds_value = execution.get("eval_seeds")
        if not isinstance(expected_seeds_value, list) or not expected_seeds_value:
            raise ReceiptError("training receipt eval_seeds identity is malformed")
        try:
            expected_seeds = {
                _nonnegative_int(seed, "identity.execution.eval_seeds[]")
                for seed in expected_seeds_value
            }
        except (TypeError, ValueError) as exc:
            raise ReceiptError(str(exc)) from exc
        final_evaluation = receipt.get("final_evaluation")
        if not isinstance(final_evaluation, list):
            raise ReceiptError("training receipt final_evaluation is missing")
        expected_pairs = {
            (phase, role)
            for phase in ("heldout_final", "ood_final")
            for role in ("best", "last")
        }
        cases = {
            f"challenge_{case['name']}": case
            for case in execution.get("evaluation_cases", [])
        }
        if execution.get("challenge_only") is True:
            if not cases:
                raise ReceiptError("empty challenge grid")
            expected_pairs.clear()
        expected_pairs.update((phase, "best") for phase in cases)
        if execution.get("challenge_last") is True:
            expected_pairs.update((phase, "last") for phase in cases)
        observed_pairs = {
            (row.get("phase"), row.get("checkpoint_role"))
            for row in final_evaluation
            if isinstance(row, Mapping)
        }
        if observed_pairs != expected_pairs:
            raise ReceiptError(
                "training receipt final_evaluation checkpoint roles/phases are incomplete or unexpected"
            )
        for phase, role in sorted(expected_pairs):
            rows = [
                row
                for row in final_evaluation
                if isinstance(row, Mapping)
                and row.get("phase") == phase
                and row.get("checkpoint_role") == role
            ]
            try:
                seeds = {
                    _nonnegative_int(row.get("seed"), "final_evaluation.seed")
                    for row in rows
                }
            except (TypeError, ValueError) as exc:
                raise ReceiptError(str(exc)) from exc
            if seeds != expected_seeds or len(rows) != len(expected_seeds):
                raise ReceiptError(
                    f"training receipt {phase}/{role} evaluations do not cover eval_seeds"
                )
            for row in rows:
                checkpoint_sha = verified_checkpoints[role]["sha256"]
                if (row.get("checkpoint_sha256_before") != checkpoint_sha
                        or row.get("checkpoint_sha256_after") != checkpoint_sha):
                    raise ReceiptError(
                        f"training receipt {phase}/{role} evaluation checkpoint hash mismatch"
                    )
                row_identity = row.get("identity")
                if not isinstance(row_identity, Mapping):
                    raise ReceiptError("training final evaluation identity is malformed")
                try:
                    _validate_execution_semantics(
                        "train",
                        str(job.get("cohort")),
                        row_identity.get("actual_execution"),
                        allowed_learning_modes={"frozen"},
                    )
                except PlanError as exc:
                    raise ReceiptError(
                        f"training final evaluation actual_execution is invalid: {exc}"
                    ) from exc
                if phase in cases:
                    if (row_identity.get("checkpoint_sha256") != checkpoint_sha
                            or row_identity.get("source_commit") != receipt_identity.get("source_commit")
                            or row.get("optimizer_updates") != 0):
                        raise ReceiptError("training challenge evaluation did not retain its frozen identity")
                    case = cases[phase]
                    expected_case = (case["scenario"], case["scale"] or job["scale"], case["arm"])
                    if tuple(row.get(field) for field in ("scenario", "scale", "arm")) != expected_case:
                        raise ReceiptError("training challenge evaluation case identity mismatch")
                row_execution = row_identity.get("actual_execution")
                if not isinstance(row_execution, Mapping) or row_identity.get(
                    "actual_routing"
                ) != row_execution.get("routing"):
                    raise ReceiptError(
                        "training final evaluation actual_routing mismatch"
                    )
        training = receipt.get("training")
        if not isinstance(training, Mapping):
            raise ReceiptError("training receipt training metadata is missing")
        scope = training.get("resume_scope")
        if (scope not in ("job_level_only", "training_and_cells")
                or training.get("intra_job_resume_supported") is not (scope == "training_and_cells")
                or (scope == "training_and_cells" and identity_job["kind"] != "train")):
            raise ReceiptError("training receipt resume scope is missing or unsupported")
        if training.get("best_checkpoint") != verified_checkpoints["best"]:
            raise ReceiptError("training best_checkpoint pointer does not match checkpoints.best")
        if training.get("last_checkpoint") != verified_checkpoints["last"]:
            raise ReceiptError("training last_checkpoint pointer does not match checkpoints.last")
        checkpoint_scope = training.get("validation_checkpoint_scope")
        if checkpoint_scope is not None:
            if checkpoint_scope != "all_validations":
                raise ReceiptError("training receipt validation checkpoint scope is unsupported")
            history = receipt.get("validation_history")
            if not isinstance(history, list) or not history:
                raise ReceiptError("training receipt is missing validation history")
            seen_paths: set[Path] = set()
            last_candidate = None
            for item in history:
                if not isinstance(item, Mapping):
                    raise ReceiptError("validation history entry must be a mapping")
                candidate = _checkpoint_record_path(
                    checkpoint_dir, "validation", item.get("checkpoint")
                )
                path = (checkpoint_dir / candidate["path"]).resolve()
                if path in seen_paths:
                    raise ReceiptError("validation checkpoint paths must be unique")
                seen_paths.add(path)
                rows = item.get("rows")
                if not isinstance(rows, list) or not rows or any(
                    not isinstance(row, Mapping)
                    or row.get("checkpoint_sha256_before") != candidate["sha256"]
                    or row.get("checkpoint_sha256_after") != candidate["sha256"]
                    for row in rows
                ):
                    raise ReceiptError("validation row checkpoint hash mismatch")
                if execution.get("validation_cases"):
                    required = {(f"validation_{c['name']}", seed)
                                for c in execution["validation_cases"]
                                for seed in execution["validation_seeds"]}
                    if len(rows) != len(required) or {
                        (r["phase"], r["seed"]) for r in rows
                    } != required:
                        raise ReceiptError("guarded validation coverage mismatch")
                    if execution.get("validation_limits") and item.get("score") != _guarded_delivery(rows, execution["validation_limits"]):
                        raise ReceiptError("guarded validation score mismatch")
                last_candidate = candidate
            if last_candidate != verified_checkpoints["candidate"]:
                raise ReceiptError("last validation checkpoint does not match checkpoints.candidate")
    elif job.get("kind") == "frozen_eval":
        _verify_checkpoint_artifacts(
            checkpoint_dir,
            checkpoint_records if checkpoint_records is not None else {},
            job_kind="frozen_eval",
        )
        _verify_frozen_eval_receipt(receipt, receipt_identity, job)
    else:
        _verify_checkpoint_artifacts(
            checkpoint_dir,
            checkpoint_records if checkpoint_records is not None else {},
            job_kind="analytic",
        )
    return dict(receipt)


def _success_receipt(
    *,
    recipe_id: str,
    identity: Mapping[str, Any],
    started_at: str,
    finished_at: str,
    wall_s: float,
    runs: Sequence[Mapping[str, Any]],
    summary: NativeSummary | None = None,
    episodes: list[dict[str, Any]] | None = None,
    validation_history: list[dict[str, Any]] | None = None,
    final_evaluation: list[dict[str, Any]] | None = None,
    checkpoints: Mapping[str, Any] | None = None,
    training: Mapping[str, Any] | None = None,
    runtime_origins: Mapping[str, Any] | None = None,
    pooled_worker: bool = False,
    bottleneck_attribution: Mapping[str, Any] | None = None,
    failure_exposure: Mapping[str, Any] | None = None,
    provenance_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA,
        "status": "success",
        "job_id": _job_id(identity),
        "recipe_id": recipe_id,
        "identity": _jsonable(identity),
        "provenance": {
            **copy.deepcopy(dict(identity["source_provenance"])),
            **({} if runtime_origins is None else {"runtime_module_origins": _jsonable(runtime_origins)}),
            **({} if provenance_extra is None else _jsonable(provenance_extra)),
        },
        "metadata": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "worker_pid": os.getpid(),
            "thread_environment": _thread_environment_snapshot(),
            "memory": _worker_memory_metadata(pooled_worker=pooled_worker),
        },
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "wall_s": wall_s,
        "integrity_semantics": "checksum_only_not_authentication",
        "integrity": _receipt_integrity(runs),
    }
    if summary is not None:
        receipt["summary"] = summary
    if bottleneck_attribution is not None:
        receipt["bottleneck_attribution"] = _jsonable(bottleneck_attribution)
    if failure_exposure is not None:
        receipt["failure_exposure"] = _jsonable(failure_exposure)
    if episodes is not None:
        receipt["episodes"] = episodes
    if validation_history is not None:
        receipt["validation_history"] = validation_history
    if final_evaluation is not None:
        receipt["final_evaluation"] = final_evaluation
    if checkpoints is not None:
        receipt["checkpoints"] = _jsonable(checkpoints)
    if training is not None:
        receipt["training"] = _jsonable(training)
    return _seal_receipt(receipt)


def _failure_receipt(
    *,
    recipe_id: str,
    identity: Mapping[str, Any] | None,
    started_at: str,
    finished_at: str,
    wall_s: float,
    exc: BaseException,
    recipe_identity: Mapping[str, Any],
    pooled_worker: bool = False,
) -> dict[str, Any]:
    receipt = {
        "schema_version": RECEIPT_SCHEMA,
        "status": "failure",
        "job_id": None if identity is None else _job_id(identity),
        "recipe_id": recipe_id,
        "identity": None if identity is None else _jsonable(identity),
        "recipe_identity": _jsonable(recipe_identity),
        "provenance": {
            **copy.deepcopy(dict(recipe_identity["source_provenance"])),
            "source_commit": recipe_identity["source_commit"],
            "runner_sha256": recipe_identity["runner_sha256"],
        },
        "metadata": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "worker_pid": os.getpid(),
            "thread_environment": _thread_environment_snapshot(),
            "memory": _worker_memory_metadata(pooled_worker=pooled_worker),
        },
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "wall_s": wall_s,
        "integrity_semantics": "checksum_only_not_authentication",
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        },
    }
    return _seal_receipt(receipt)


def write_receipt(path: str | Path, receipt: Mapping[str, Any]) -> None:
    """Atomically write a terminal, checksum-sealed, read-only receipt."""

    verified = copy.deepcopy(dict(receipt))
    _verify_seal(verified)
    _atomic_write_json(path, verified, mode=0o444)


# ---------------------------------------------------------------------------
# Worker and scheduler


@contextmanager
def _output_process_lock(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".leo-fast-runner.lock"
    with lock_path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ExperimentRunnerError(
                f"output directory is already locked by another runner: {output_dir}"
            ) from exc
        try:
            os.chmod(lock_path, 0o600)
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _thread_environment_snapshot() -> dict[str, str | None]:
    return {name: os.environ.get(name) for name in THREAD_ENV}


def _force_single_thread_environment() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["BLIS_NUM_THREADS"] = "1"
    os.environ["GOTO_NUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "set_num_threads"):
        torch.set_num_threads(1)


@contextmanager
def _single_thread_parent_environment():
    previous = {name: os.environ.get(name) for name in THREAD_ENV}
    torch = sys.modules.get("torch")
    previous_torch_threads: int | None = None
    if torch is not None and hasattr(torch, "get_num_threads"):
        previous_torch_threads = int(torch.get_num_threads())
    try:
        _force_single_thread_environment()
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if (
            previous_torch_threads is not None
            and torch is not None
            and hasattr(torch, "set_num_threads")
        ):
            torch.set_num_threads(previous_torch_threads)


def _probe_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    _force_single_thread_environment()
    time.sleep(float(payload.get("sleep_s", 0.0)))
    return {"pid": os.getpid(), "thread_environment": _thread_environment_snapshot()}


def _parallel_map_spawn(
    function: Callable[[Any], Any],
    payloads: Sequence[Any],
    workers: int,
) -> list[Any]:
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise PlanError(f"workers must be an integer in [1,{MAX_WORKERS}]")
    if not payloads:
        return []
    with _single_thread_parent_environment():
        if workers == 1:
            return [function(payload) for payload in payloads]
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            return list(executor.map(function, payloads))


def _parent_failure_result(
    payload: Mapping[str, Any],
    exc: BaseException,
    *,
    pooled_worker: bool,
    started_at: str | None = None,
    wall_s: float = 0.0,
) -> dict[str, Any]:
    if started_at is None:
        started_at = _utc_now()
    finished_at = _utc_now()
    recipe_id = str(payload["recipe_id"])
    recipe_identity = dict(payload["recipe_identity"])
    failure = _failure_receipt(
        recipe_id=recipe_id,
        identity=None,
        started_at=started_at,
        finished_at=finished_at,
        wall_s=wall_s,
        exc=exc,
        recipe_identity=recipe_identity,
        pooled_worker=pooled_worker,
    )
    return {
        "status": "failure",
        "recipe_id": recipe_id,
        "job_id": None,
        "receipt_path": str(
            Path(str(payload["output_dir"])) / "receipts" / f"{recipe_id}.json"
        ),
        "receipt": failure,
        "error_kind": type(exc).__name__,
        "error": str(exc),
        "traceback": "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ),
        "parent_generated": True,
    }


def _job_progress(payload: Mapping[str, Any], stage: str) -> None:
    if payload.get("progress"):
        spec: JobSpec = payload["spec"]
        print(f"{spec.cohort} {spec.scale}/{spec.arm}/seed={spec.seed} {stage}",
              file=sys.stderr, flush=True)


def _write_isolated_job_result(payload: Mapping[str, Any], result_path: Path) -> None:
    result_path.write_text(
        _canonical_json(_execute_job_with_memory_admission(payload)),
        encoding="utf-8",
    )


def _execute_isolated_job(payload: Mapping[str, Any], timeout_s: float) -> dict[str, Any]:
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix=".isolated-job-", dir=payload["output_dir"]) as temporary:
        result_path = Path(temporary) / "result.json"
        process = context.Process(target=_write_isolated_job_result, args=(payload, result_path))
        started_at = _utc_now()
        started = time.monotonic()
        deadline = started + timeout_s
        process.start()
        try:
            while process.exitcode is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"job exceeded {timeout_s:g} seconds (worker PID {process.pid})")
                process.join(min(15.0, remaining))
                if process.exitcode is None and remaining > 15.0:
                    _job_progress(payload, f"running wall_s={time.monotonic() - started:.0f}")
            if process.exitcode != 0 or not result_path.is_file():
                raise ChildProcessError(
                    f"worker PID {process.pid} exited with code {process.exitcode} without a result"
                )
            return dict(_load_json(result_path))
        except (TimeoutError, ChildProcessError) as exc:
            return _parent_failure_result(
                payload, exc, pooled_worker=False,
                started_at=started_at, wall_s=time.monotonic() - started,
            )
        finally:
            if process.is_alive():
                process.terminate()
                process.join(2.0)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()


def _execute_jobs_resilient(
    payloads: Sequence[Mapping[str, Any]],
    *,
    workers: int,
    executor: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None,
    on_result: Callable[[Mapping[str, Any]], None] | None = None,
    job_timeout_s: float | None = None,
) -> list[Mapping[str, Any]]:
    results: dict[int, Mapping[str, Any]] = {}
    pooled_worker = executor is None and workers > 1 and job_timeout_s is None

    def record(index: int, result: Any) -> None:
        if not isinstance(result, Mapping):
            exc = ExperimentRunnerError(
                f"job executor returned {type(result).__name__}, expected mapping"
            )
            result = _parent_failure_result(payloads[index], exc, pooled_worker=pooled_worker)
        results[index] = dict(result)
        if on_result is not None:
            on_result(results[index])

    with _single_thread_parent_environment():
        if job_timeout_s is not None:
            with ThreadPoolExecutor(max_workers=workers) as supervisors:
                isolated = {
                    supervisors.submit(_execute_isolated_job, payload, job_timeout_s): index
                    for index, payload in enumerate(payloads)
                }
                for future in as_completed(isolated):
                    index = isolated[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = _parent_failure_result(payloads[index], exc, pooled_worker=False)
                    record(index, result)
        elif executor is not None or workers == 1:
            if executor is None:
                execute = _execute_job_with_memory_admission
            else:
                def execute(payload):
                    return _execute_with_memory_admission(payload, executor)
            for index, payload in enumerate(payloads):
                try:
                    result = execute(payload)
                except (BrokenProcessPool, SystemExit) as exc:
                    for remaining in range(index, len(payloads)):
                        record(
                            remaining,
                            _parent_failure_result(payloads[remaining], exc, pooled_worker=False),
                        )
                    break
                except Exception as exc:
                    result = _parent_failure_result(payload, exc, pooled_worker=False)
                record(index, result)
        else:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                futures = {}
                for index, payload in enumerate(payloads):
                    try:
                        futures[pool.submit(_execute_job_with_memory_admission, payload)] = index
                    except BrokenProcessPool as exc:
                        record(index, _parent_failure_result(payload, exc, pooled_worker=True))
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        result = future.result()
                    except (Exception, SystemExit) as exc:
                        result = _parent_failure_result(payloads[index], exc, pooled_worker=True)
                    record(index, result)
    return [results[index] for index in range(len(payloads))]


def _resolve_runner_api(runner_api: Any | None) -> Any:
    if runner_api is not None:
        return runner_api
    return importlib.import_module("leo_fast.runner")


def _resolve_scenario_api(scenario_api: Any | None) -> Any:
    if scenario_api is not None:
        return scenario_api
    return importlib.import_module("leo_fast.scenarios")


def _execute_with_memory_admission(
    payload: Mapping[str, Any],
    execute: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Acquire the shared measured-memory range around one scheduler callback."""
    reservation = payload.get("worker_memory_reservation")
    if reservation is None:
        return execute(payload)
    if not isinstance(reservation, Mapping):
        raise PlanError("worker_memory_reservation must be a mapping")
    with _shared_worker_memory_slot(
        str(reservation["budget_dir"]),
        capacity_slots=int(reservation["capacity_slots"]),
        per_worker_mib=int(reservation["per_worker_mib"]),
        reserve_mib=int(reservation["reserve_mib"]),
    ):
        return execute(payload)


def _execute_job_with_memory_admission(
    payload: Mapping[str, Any],
    *,
    runner_api: Any | None = None,
    scenario_api: Any | None = None,
) -> dict[str, Any]:
    """Acquire the shared measured-memory range before executing one real job."""
    result = _execute_with_memory_admission(
        payload,
        lambda item: _execute_job(item, runner_api=runner_api, scenario_api=scenario_api),
    )
    if not isinstance(result, Mapping):
        raise ExperimentRunnerError(
            f"job executor returned {type(result).__name__}, expected mapping"
        )
    return dict(result)


def _execute_job(
    payload: Mapping[str, Any],
    *,
    runner_api: Any | None = None,
    scenario_api: Any | None = None,
) -> dict[str, Any]:
    plan: ExperimentPlan = payload["plan"]
    spec: JobSpec = payload["spec"]
    output_dir = Path(payload["output_dir"])
    recipe_id = str(payload["recipe_id"])
    recipe_identity = dict(payload["recipe_identity"])
    resume = bool(payload.get("resume", True))
    retry_failed = bool(payload.get("retry_failed", False))
    pooled_worker = bool(payload.get("pooled_worker", False))
    receipt_path = output_dir / "receipts" / f"{recipe_id}.json"
    started_at = _utc_now()
    started = time.perf_counter()
    identity: dict[str, Any] | None = None
    runtime_origins: dict[str, Any] | None = None
    try:
        _job_progress(payload, "materializing")
        scenario_api = _resolve_scenario_api(scenario_api)
        runner_api = _resolve_runner_api(runner_api)
        runtime_origins = _assert_runtime_origins(
            runner_api,
            scenario_api,
            recipe_identity["source_provenance"],
        )
        checkpoint_dir: Path | None = None
        checkpoint_record: Mapping[str, Any] | None = None
        if spec.kind == "frozen_eval":
            checkpoint_dir, checkpoint_record = _verify_frozen_checkpoint(spec)
        bundle, config = _materialize_bundle(spec, spec.seed, scenario_api)
        if spec.kind == "frozen_eval":
            config = _deep_merge(config, {"learning": {"mode": "frozen"}})
        config, execution_semantics = _bind_cohort_execution(spec.kind, spec.cohort, config)
        material = _bundle_material(bundle, config)
        identity = _identity_payload(
            plan=plan,
            job=spec,
            source_provenance=recipe_identity["source_provenance"],
            config=config,
            execution_semantics=execution_semantics,
            material=material,
        )
        expected_status = "success"
        if retry_failed:
            _archive_failure_for_retry(output_dir, recipe_identity, identity)
        if receipt_path.exists():
            if not resume:
                raise ReceiptError(
                    f"receipt already exists for {recipe_id}; --no-resume refuses to overwrite"
                )
            verified = _verify_receipt(
                receipt_path,
                expected_recipe_id=recipe_id,
                expected_identity=identity,
                checkpoint_dir=output_dir / "checkpoints",
                expected_status=expected_status,
            )
            return {
                "status": "resumed",
                "recipe_id": recipe_id,
                "job_id": identity.get("job_id", _job_id(identity)),
                "receipt_path": str(receipt_path),
                "receipt": verified,
            }
        if spec.kind == "analytic":
            _job_progress(payload, "simulating")
            run = _run_analytic(
                config,
                bundle,
                material,
                cohort=spec.cohort,
                runner_api=runner_api,
                input_packet_count=_nonnegative_int(
                    identity["input_packet_count"], "identity.input_packet_count"
                ),
                input_bit_sum=_nonnegative_int(
                    identity["input_bit_sum"], "identity.input_bit_sum"
                ),
            )
            finished_at = _utc_now()
            receipt = _success_receipt(
                recipe_id=recipe_id,
                identity=identity,
                started_at=started_at,
                finished_at=finished_at,
                wall_s=time.perf_counter() - started,
                runs=[run],
                summary=run["summary"],
                runtime_origins=runtime_origins,
                pooled_worker=pooled_worker,
                bottleneck_attribution=(
                    assess_s3_bottleneck(run["summary"], bundle.metadata["bottleneck"])
                    if spec.scenario == "S3_regional_surge"
                    else assess_bottleneck_attribution(run["summary"])
                ),
                failure_exposure=(
                    _s6_failure_exposure(
                        material["outages"], warmup_s=config["warmup_s"], duration_s=config["duration_s"],
                    )
                    if spec.scenario == "S6_outage_resilience" else None
                ),
            )
        elif spec.kind == "train":
            _job_progress(payload, "training")
            del material
            training_payload, artifacts = _run_training_job(
                input_binding=_job_id(identity),
                pool_stage=payload.get("pool_stage"),
                spec=spec,
                plan=plan,
                output_dir=output_dir,
                recipe_id=recipe_id,
                bundle=bundle,
                config=config,
                runner_api=runner_api,
                scenario_api=scenario_api,
            )
            if payload.get("pool_stage") == "train":
                return {"status": "trained", "recipe_id": recipe_id}
            _verify_checkpoint_artifacts(
                output_dir / "checkpoints",
                artifacts["checkpoints"],
                job_kind="train",
            )
            finished_at = _utc_now()
            receipt = _success_receipt(
                recipe_id=recipe_id,
                identity=identity,
                started_at=started_at,
                finished_at=finished_at,
                wall_s=time.perf_counter() - started,
                runs=artifacts["runs"],
                episodes=training_payload["episodes"],
                validation_history=training_payload["validation_history"],
                final_evaluation=training_payload["final_evaluation"],
                checkpoints=artifacts["checkpoints"],
                training={
                    key: value
                    for key, value in training_payload.items()
                    if key not in {"episodes", "validation_history", "final_evaluation"}
                },
                runtime_origins=runtime_origins,
                pooled_worker=pooled_worker,
            )
        elif spec.kind == "frozen_eval":
            _job_progress(payload, "frozen_eval")
            del material
            frozen_payload = _run_frozen_eval_job(
                spec=spec,
                plan=plan,
                checkpoint_dir=checkpoint_dir,
                checkpoint_record=checkpoint_record,
                runner_api=runner_api,
                scenario_api=scenario_api,
            )
            finished_at = _utc_now()
            receipt = _success_receipt(
                recipe_id=recipe_id,
                identity=identity,
                started_at=started_at,
                finished_at=finished_at,
                wall_s=time.perf_counter() - started,
                runs=frozen_payload["runs"],
                final_evaluation=frozen_payload["final_evaluation"],
                provenance_extra={
                    "origin_commit": spec.origin_commit,
                    "origin_plan_sha256": spec.origin_plan_sha256,
                    "checkpoint_role": spec.checkpoint_role,
                    "checkpoint_sha256": spec.checkpoint_sha256,
                },
                runtime_origins=runtime_origins,
                pooled_worker=pooled_worker,
            )
        else:  # pragma: no cover - parser guarantees this
            raise PlanError(f"unsupported job kind {spec.kind!r}")
        return {
            "status": expected_status,
            "recipe_id": recipe_id,
            "job_id": receipt["job_id"],
            "receipt_path": str(receipt_path),
            "receipt": receipt,
        }
    except Exception as exc:
        finished_at = _utc_now()
        failure = _failure_receipt(
            recipe_id=recipe_id,
            identity=identity,
            started_at=started_at,
            finished_at=finished_at,
            wall_s=time.perf_counter() - started,
            exc=exc,
            recipe_identity=recipe_identity,
            pooled_worker=pooled_worker,
        )
        return {
            "status": "failure",
            "recipe_id": recipe_id,
            "job_id": None if identity is None else _job_id(identity),
            "receipt_path": str(receipt_path),
            "receipt": failure,
            "error_kind": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def _format_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return str(value)


def _assess_delivery_comparisons(
    plan: ExperimentPlan,
    receipts: Sequence[Mapping[str, Any]],
    measurement_eligibility: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    comparisons = _delivery_comparison_specs(plan)
    if not comparisons:
        return []
    by_job = {}
    for receipt in receipts:
        if receipt["status"] != "success":
            continue
        identity = receipt["identity"]
        job = identity["job"]
        if job["kind"] == "analytic":
            by_job[job["scenario"], job["scale"], job["arm"], job["cohort"], job["seed"]] = receipt
    premise_by_cohort = {
        (row["scenario"], row["scale"], row["arm"], row["cohort"]): row["measurement_eligibility"]
        for row in measurement_eligibility if row["phase"] == "analytic"
    }
    results = []
    for spec in comparisons:
        scope = (spec.scenario, spec.scale, spec.arm)
        row = {
            "name": spec.name,
            "scenario": spec.scenario,
            "scale": spec.scale,
            "arm": spec.arm,
            "cohorts": list(spec.cohorts),
            "seeds": list(spec.seeds),
            "metric": "steady_delivery_rate",
            "minimum_effect_pp": spec.minimum_effect_pp,
        }
        results.append(row)
        missing = [
            {"cohort": cohort, "seed": seed}
            for seed in spec.seeds for cohort in spec.cohorts
            if (*scope, cohort, seed) not in by_job
        ]
        if missing:
            row.update(status="incomplete", missing=missing)
            continue

        spread_by_seed = {}
        rates = {}
        unpaired = []
        unmatched_physics = []
        unmatched_denominators = []
        invalid_metric = []
        invalid_s3_premise = []
        for seed in spec.seeds:
            hashes = []
            physics = []
            denominators = []
            for cohort in spec.cohorts:
                receipt = by_job[(*scope, cohort, seed)]
                hashes.append(receipt["identity"].get("input_sha256"))
                physics.append(receipt["identity"].get("comparison_physics"))
                summary = receipt["summary"]
                rate = summary.get("steady_delivery_rate")
                emitted = summary.get("steady_emitted_packets")
                if (type(rate) not in (int, float) or not 0.0 <= rate <= 1.0
                        or type(emitted) is not int or emitted <= 0):
                    invalid_metric.append({"cohort": cohort, "seed": seed})
                else:
                    rates[cohort, seed] = rate
                    denominators.append(emitted)
                if spec.scenario == "S3_regional_surge" and spec.arm in ("isl_only", "gsl_coupled"):
                    attribution = receipt.get("bottleneck_attribution", {})
                    if (not isinstance(attribution, Mapping)
                            or attribution.get("semantics") != STEADY_S3_ATTRIBUTION
                            or attribution.get("declared_arm") != spec.arm
                            or attribution.get("status") != "pass"):
                        invalid_s3_premise.append({"cohort": cohort, "seed": seed})
            if any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                   for digest in hashes) or len(set(hashes)) != 1:
                unpaired.append(seed)
            if any(not isinstance(item, Mapping) or item != physics[0] for item in physics):
                unmatched_physics.append(seed)
            if len(set(denominators)) > 1:
                unmatched_denominators.append(seed)
        if unpaired or unmatched_physics or invalid_metric or unmatched_denominators:
            row.update(
                status="incomparable", unmatched_input_seeds=unpaired,
                unmatched_physics_seeds=unmatched_physics, invalid_metric=invalid_metric,
                unmatched_denominator_seeds=unmatched_denominators,
            )
            continue

        for seed in spec.seeds:
            values = [rates[cohort, seed] for cohort in spec.cohorts]
            spread_by_seed[str(seed)] = 100.0 * (max(values) - min(values))
        effects = [
            {
                "cohort_a": a,
                "cohort_b": b,
                "mean_a_minus_b_pp": 100.0 * statistics.fmean(
                    rates[a, seed] - rates[b, seed] for seed in spec.seeds
                ),
            }
            for a, b in combinations(spec.cohorts, 2)
        ]
        max_effect = max(abs(effect["mean_a_minus_b_pp"]) for effect in effects)
        row.update(spread_pp_by_seed=spread_by_seed, matched_pair_effects=effects,
                   max_absolute_matched_mean_pp=max_effect)
        invalid_declared_premise = {}
        for cohort in spec.cohorts:
            premise = premise_by_cohort[(*scope, cohort)]
            if premise["premise"] is not None and premise["status"] != "eligible":
                invalid_declared_premise[cohort] = premise["status"]
        if invalid_declared_premise or invalid_s3_premise:
            row.update(status="measurement_premise_unmet",
                       cohort_premise_status=invalid_declared_premise,
                       s3_premise_unmet=invalid_s3_premise)
        elif spec.minimum_effect_pp is None:
            row["status"] = "threshold_undeclared"
        elif max_effect < spec.minimum_effect_pp:
            row["status"] = "observed_separation_below_threshold"
        else:
            row["status"] = "observed_separation_reaches_threshold"
    return results


def _write_cohort_reports(
    output_dir: Path,
    *,
    aggregates: Sequence[Mapping[str, Any]],
    failures: Sequence[Mapping[str, Any]],
    batch_status: str = "unknown",
    job_statuses: Sequence[Mapping[str, Any]] = (),
    measurement_eligibility: Sequence[Mapping[str, Any]] = (),
    delivery_comparisons: Sequence[Mapping[str, Any]] = (),
) -> dict[str, str]:
    json_path = output_dir / "cohort_summary.json"
    csv_path = output_dir / "cohort_summary.csv"
    md_path = output_dir / "cohort_summary.md"
    sample_levels = sorted({row["sample_level"] for row in aggregates})
    payload = {
        "schema_version": SCHEMA_VERSION,
        "aggregates": _jsonable(aggregates),
        "failures": _jsonable(failures),
        "batch_status": batch_status,
        "job_statuses": _jsonable(job_statuses),
        "measurement_cohort_eligibility": _jsonable(measurement_eligibility),
        "delivery_comparisons": _jsonable(delivery_comparisons),
        "sample_level": sample_levels[0] if len(sample_levels) == 1 else "per_aggregate",
        "nonfinite_policy": "inf_preserved_missing_not_imputed",
    }
    _atomic_write_json(json_path, payload, mode=0o644)
    columns = [
        "cohort",
        "scenario",
        "phase",
        "checkpoint_role",
        "scale",
        "arm",
        "metric",
        "direction",
        "sample_level",
        "train_seed_count",
        "evaluation_seed_count",
        "sample_count",
        "n",
        "missing",
        "mean",
        "sd",
        "ci95_low",
        "ci95_high",
        "median",
        "worst",
        "ci_method",
        "notes",
        "measurement_premise",
        "measurement_eligibility",
        "measurement_sample_count",
        "measurement_eligible",
        "measurement_invalid",
        "measurement_unknown",
        "measurement_reason_counts",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in aggregates:
        writable = dict(row)
        eligibility = writable.pop("measurement_eligibility", {})
        if not isinstance(eligibility, Mapping):
            raise PlanError("measurement eligibility must be a mapping")
        writable.update(
            {
                "measurement_premise": eligibility.get("premise"),
                "measurement_eligibility": eligibility.get("status"),
                "measurement_sample_count": eligibility.get("sample_count"),
                "measurement_eligible": eligibility.get("eligible"),
                "measurement_invalid": eligibility.get("invalid"),
                "measurement_unknown": eligibility.get("unknown"),
                "measurement_reason_counts": json.dumps(
                    eligibility.get("reason_counts", {}), sort_keys=True
                ),
            }
        )
        note = writable.get("notes")
        writable["notes"] = ";".join(str(item) for item in note) if isinstance(note, list) else note
        for key in columns:
            writable[key] = _format_csv_cell(writable.get(key))
        writer.writerow(writable)
    _atomic_write_bytes(csv_path, buffer.getvalue().encode("utf-8"), mode=0o644)
    markdown = [
        "# Experiment cohort summary",
        "",
        f"Batch status: `{batch_status}`.",
        "",
        "Analytic rows summarize traffic seeds. RL cohort rows summarize checkpoint × evaluation "
        "seed pairs as descriptive statistics. Pairs can share a checkpoint or an evaluation "
        "seed, so the report omits their independent-sample confidence intervals. Seed counts "
        "describe the observed cohort, including pairs missing a particular metric. Missing values "
        "are counted and infinities are preserved. Eligibility is evaluated over the entire cohort.",
        "",
        "| cohort | scenario | phase | checkpoint_role | scale | arm | metric | direction "
        "| sample_level | train_seeds | eval_seeds | sample_count | n | missing | mean | sd | 95% CI | median | worst "
        "| premise | eligibility | eligible | invalid | unknown | reasons |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in aggregates:
        eligibility = row.get("measurement_eligibility", {})
        if not isinstance(eligibility, Mapping):
            raise PlanError("measurement eligibility must be a mapping")
        ci = "not available"
        if row.get("ci95_low") is not None and row.get("ci95_high") is not None:
            ci = f"[{_format_csv_cell(row['ci95_low'])}, {_format_csv_cell(row['ci95_high'])}]"
        values = [
            row.get("cohort"),
            row.get("scenario"),
            row.get("phase"),
            row.get("checkpoint_role"),
            row.get("scale"),
            row.get("arm"),
            row.get("metric"),
            row.get("direction"),
            row.get("sample_level", ""),
            row.get("train_seed_count", ""),
            row.get("evaluation_seed_count", ""),
            row.get("sample_count"),
            row.get("n"),
            row.get("missing"),
            _format_csv_cell(row.get("mean")),
            _format_csv_cell(row.get("sd")),
            ci,
            _format_csv_cell(row.get("median")),
            _format_csv_cell(row.get("worst")),
            eligibility.get("premise", ""),
            eligibility.get("status", ""),
            eligibility.get("eligible", 0),
            eligibility.get("invalid", 0),
            eligibility.get("unknown", 0),
            json.dumps(eligibility.get("reason_counts", {}), sort_keys=True),
        ]
        markdown.append("| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |")
    if job_statuses:
        markdown.extend(
            [
                "",
                "## Job statuses",
                "",
                "| recipe_id | status | error_kind | parent_generated | receipt_path |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for status_row in job_statuses:
            values = [
                status_row.get("recipe_id"),
                status_row.get("status"),
                status_row.get("error_kind"),
                status_row.get("parent_generated"),
                status_row.get("receipt_path"),
            ]
            markdown.append(
                "| "
                + " | ".join(str(value).replace("|", "\\|") for value in values)
                + " |"
            )
    if measurement_eligibility:
        markdown.extend(
            [
                "",
                "## Measurement cohort eligibility",
                "",
                "| cohort | scenario | scale | arm | premise | status | planned | observed "
                "| eligible | invalid | unknown | failed | skipped | missing | reasons |",
                "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: "
                "| ---: | ---: | ---: | --- |",
            ]
        )
        for eligibility_row in measurement_eligibility:
            eligibility = eligibility_row["measurement_eligibility"]
            values = [
                eligibility_row.get("cohort"),
                eligibility_row.get("scenario"),
                eligibility_row.get("scale"),
                eligibility_row.get("arm"),
                eligibility.get("premise", ""),
                eligibility.get("status", ""),
                eligibility.get("planned_sample_count"),
                eligibility.get("observed_sample_count"),
                eligibility.get("eligible", 0),
                eligibility.get("invalid", 0),
                eligibility.get("unknown", 0),
                eligibility.get("failed"),
                eligibility.get("skipped"),
                eligibility.get("missing"),
                json.dumps(eligibility.get("reason_counts", {}), sort_keys=True),
            ]
            markdown.append(
                "| "
                + " | ".join(str(value).replace("|", "\\|") for value in values)
                + " |"
            )
    if delivery_comparisons:
        markdown.extend([
            "",
            "## Matched cutoff delivery comparisons",
            "",
            "Observed matched differences describe this sample. They provide no inference about "
            "statistical significance, equivalence, or eventual delivery.",
            "",
            "| comparison | status | paired seed count planned | maximum absolute paired mean (pp) | threshold (pp) |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for comparison in delivery_comparisons:
            values = [
                comparison["name"], comparison["status"], len(comparison["seeds"]),
                comparison.get("max_absolute_matched_mean_pp"), comparison["minimum_effect_pp"],
            ]
            markdown.append("| " + " | ".join(
                _format_csv_cell(value).replace("|", "\\|") for value in values
            ) + " |")
    if failures:
        markdown.extend(["", "## Failures", ""])
        for failure in failures:
            markdown.append(
                f"- `{failure.get('recipe_id')}`: {failure.get('error_kind')}: "
                f"{failure.get('error')}"
            )
    _atomic_write_bytes(md_path, ("\n".join(markdown) + "\n").encode("utf-8"), mode=0o644)
    return {
        "cohort_summary_json": str(json_path),
        "cohort_summary_csv": str(csv_path),
        "cohort_summary_markdown": str(md_path),
    }


def _normalize_result_receipt(result: Mapping[str, Any]) -> Mapping[str, Any]:
    receipt = result.get("receipt")
    if not isinstance(receipt, Mapping):
        raise ReceiptError("worker result does not contain a receipt")
    return receipt


def _persist_job_result(result: Mapping[str, Any]) -> None:
    status = result.get("status")
    path = Path(str(result["receipt_path"]))
    if status == "resumed":
        if not path.exists():
            raise ReceiptError(f"resumed receipt disappeared before parent verification: {path}")
        if _sha256_value(_load_json(path)) != _sha256_value(_normalize_result_receipt(result)):
            raise ReceiptError("resumed receipt changed between worker verification and parent use")
        return
    if path.exists():
        if status in ("success", "skipped_unsupported_topology"):
            raise ReceiptError(f"{status} worker returned an unexpected existing receipt: {path}")
        return
    write_receipt(path, _normalize_result_receipt(result))


def _archive_failure_for_retry(
    output: Path, recipe_identity: Mapping[str, Any], identity: Mapping[str, Any],
) -> None:
    recipe_id = recipe_identity["recipe_id"]
    receipt_path = output / "receipts" / f"{recipe_id}.json"
    if not receipt_path.exists():
        return
    receipt = _load_json(receipt_path)
    if receipt["status"] != "failure":
        return
    _verify_seal(receipt)
    if (receipt.get("schema_version") != RECEIPT_SCHEMA
            or receipt.get("recipe_id") != recipe_id
            or receipt.get("recipe_identity") != _jsonable(recipe_identity)):
        raise ReceiptError(f"failed receipt does not bind the exact retry job: {recipe_id}")
    if receipt.get("identity") is not None and receipt["identity"] != _jsonable(identity):
        raise ReceiptError(f"failed receipt input or config changed for retry: {recipe_id}")
    archive = output / "failed-attempts" / recipe_id / _sha256_file(receipt_path)
    archive.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = sorted((output / "checkpoints").glob(f"{recipe_id}.*.pt"))
    if (output / "stages" / recipe_id / "training.json").is_file():
        # A completed fit owns its checkpoints. The resume path verifies every digest.
        checkpoint_paths = []
    # Archive every uncommitted checkpoint first. Keeping the receipt until the
    # end allows another retry to finish an interrupted archive.
    for path in [*checkpoint_paths, receipt_path]:
        if path.is_symlink() or not path.is_file():
            raise ReceiptError(f"unsafe failed-attempt artifact: {path}")
        saved = archive / path.name
        if not saved.exists():
            os.link(path, saved)
        if saved.is_symlink() or not saved.is_file() or _sha256_file(saved) != _sha256_file(path):
            raise ReceiptError(f"failed-attempt archive differs from source: {saved}")
        path.unlink()


def _cgroup_memory_headroom_mib(
    root: Path = Path("/sys/fs/cgroup"),
    membership: Path = Path("/proc/self/cgroup"),
) -> int:
    if not membership.is_file():
        raise PlanError("worker memory admission requires a readable Linux cgroup")
    headroom = []
    for row in membership.read_text().splitlines():
        hierarchy, controllers, member = row.split(":", 2)
        if hierarchy == "0" and not controllers:
            mount, limit_name, usage_name = root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            mount = root / "memory"
            limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        leaf = mount / member.lstrip("/")
        for directory in (leaf, *leaf.parents):
            if not directory.is_relative_to(mount):
                break
            limit = directory / limit_name
            usage = directory / usage_name
            if not limit.is_file() or not usage.is_file():
                continue
            value = limit.read_text().strip()
            if value == "max" or int(value) >= 2**60:
                continue
            headroom.append(max(0, int(value) - int(usage.read_text().strip())))
    if not headroom:
        raise PlanError("worker memory admission requires a finite cgroup memory limit")
    return min(headroom) // 2**20


def _prepare_worker_memory_budget_dir(path: str | Path) -> Path:
    """Validate the caller-selected local facility shared by cooperating batches."""
    budget_dir = Path(path).expanduser()
    if not budget_dir.is_absolute():
        raise PlanError("worker_memory_budget_dir must be an absolute VM-local path")
    try:
        budget_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PlanError(f"cannot create worker memory budget directory: {budget_dir}") from exc
    if budget_dir.is_symlink() or not budget_dir.is_dir():
        raise PlanError("worker memory budget path must be a real directory")
    legacy = budget_dir / LEGACY_MEMORY_BUDGET_LOCK_NAME
    if legacy.exists() or legacy.is_symlink():
        raise PlanError(
            "worker memory budget directory contains a legacy dynamic-range lock; "
            "select a new directory after confirming the old facility has no live workers"
        )
    return budget_dir.resolve()


def _worker_memory_budget_identity(
    capacity_slots: int,
    per_worker_mib: int,
    reserve_mib: int,
) -> dict[str, Any]:
    return {
        "schema": MEMORY_BUDGET_SCHEMA,
        "capacity_slots": capacity_slots,
        "per_worker_mib": per_worker_mib,
        "reserve_mib": reserve_mib,
    }


def _open_regular_lock_stream(path: Path, *, readonly: bool = False):
    flags = os.O_RDONLY if readonly else os.O_RDWR | os.O_CREAT
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as exc:
        raise PlanError(f"cannot open shared worker memory lock file: {path}") from exc
    stream = os.fdopen(descriptor, "rb" if readonly else "r+b", buffering=0)
    try:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise PlanError("shared worker memory lock path must be a regular file")
        if not readonly:
            os.fchmod(stream.fileno(), 0o600)
    except Exception:
        stream.close()
        raise
    return stream


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _worker_memory_budget_gate(directory: Path) -> Iterator[None]:
    stream = _open_regular_lock_stream(directory / MEMORY_BUDGET_GATE_NAME)
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _read_worker_memory_budget_identity(directory: Path) -> dict[str, Any]:
    path = directory / MEMORY_BUDGET_IDENTITY_NAME
    stream = _open_regular_lock_stream(path, readonly=True)
    try:
        try:
            value = json.loads(stream.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PlanError(f"shared worker memory budget identity is invalid: {path}") from exc
    finally:
        stream.close()
    if not isinstance(value, dict):
        raise PlanError("shared worker memory budget identity must be a JSON object")
    return value


def _ensure_worker_memory_budget_identity_locked(
    directory: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    path = directory / MEMORY_BUDGET_IDENTITY_NAME
    if path.exists() or path.is_symlink():
        existing = _read_worker_memory_budget_identity(directory)
        if existing != dict(expected):
            raise PlanError(
                "shared worker memory budget identity mismatch in "
                f"{directory}: existing={json.dumps(existing, sort_keys=True)}, "
                f"requested={json.dumps(expected, sort_keys=True)}"
            )
        return existing

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".worker-memory-budget.", dir=directory
    )
    temporary = Path(temporary_name)
    try:
        payload = (
            json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
        os.fchmod(descriptor, 0o444)
    finally:
        os.close(descriptor)
    try:
        try:
            os.link(temporary, path)
            _fsync_directory(directory)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
    existing = _read_worker_memory_budget_identity(directory)
    if existing != dict(expected):
        raise PlanError("shared worker memory budget identity changed during publication")
    return existing


def _ensure_shared_worker_memory_budget(
    budget_dir: str | Path,
    *,
    capacity_slots: int,
    per_worker_mib: int,
    reserve_mib: int,
) -> dict[str, Any]:
    directory = _prepare_worker_memory_budget_dir(budget_dir)
    expected = _worker_memory_budget_identity(capacity_slots, per_worker_mib, reserve_mib)
    with _worker_memory_budget_gate(directory):
        return _ensure_worker_memory_budget_identity_locked(directory, expected)


def _free_worker_memory_slots(descriptor: int, capacity_slots: int) -> list[int]:
    free = []
    for slot in range(capacity_slots):
        try:
            fcntl.lockf(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, slot, os.SEEK_SET)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                continue
            raise PlanError(f"shared worker memory slot probe failed: {exc}") from exc
        fcntl.lockf(descriptor, fcntl.LOCK_UN, 1, slot, os.SEEK_SET)
        free.append(slot)
    return free


@contextmanager
def _shared_worker_memory_slot(
    budget_dir: str | Path,
    *,
    capacity_slots: int,
    per_worker_mib: int,
    reserve_mib: int,
) -> Iterator[dict[str, Any]]:
    """Hold one fixed slot while a job runs, bounded by an immutable budget spec.

    The lock belongs to the executing worker process.  Parent termination does
    not release a still-living child's slot; the kernel releases it only when
    the process that acquired the lock exits or closes the descriptor.
    """
    capacity_slots = _exact_int(capacity_slots, "capacity_slots")
    if not 1 <= capacity_slots <= MAX_WORKERS:
        raise PlanError(f"capacity_slots must be in [1,{MAX_WORKERS}]")
    per_worker_mib = _nonnegative_int(per_worker_mib, "per_worker_mib")
    reserve_mib = _nonnegative_int(reserve_mib, "reserve_mib")
    if per_worker_mib == 0:
        raise PlanError("per_worker_mib must be positive")
    directory = _prepare_worker_memory_budget_dir(budget_dir)
    expected = _worker_memory_budget_identity(capacity_slots, per_worker_mib, reserve_mib)
    slot_stream = _open_regular_lock_stream(directory / MEMORY_BUDGET_SLOT_NAME)
    held_slot: int | None = None
    admission: dict[str, Any] = {}
    try:
        while held_slot is None:
            with _worker_memory_budget_gate(directory):
                _ensure_worker_memory_budget_identity_locked(directory, expected)
                headroom = _cgroup_memory_headroom_mib()
                free = _free_worker_memory_slots(slot_stream.fileno(), capacity_slots)
                active = capacity_slots - len(free)
                logical_headroom = max(
                    0, headroom - reserve_mib - active * per_worker_mib
                )
                if (
                    active == 0
                    and len(free) == capacity_slots
                    and logical_headroom < per_worker_mib
                ):
                    raise PlanError(
                        "shared worker memory budget cannot admit one worker under "
                        f"current cgroup headroom: headroom={headroom} MiB, "
                        f"reserve={reserve_mib} MiB, per-worker={per_worker_mib} MiB"
                    )
                if free and logical_headroom >= per_worker_mib:
                    candidate = free[0]
                    try:
                        fcntl.lockf(
                            slot_stream.fileno(),
                            fcntl.LOCK_EX | fcntl.LOCK_NB,
                            1,
                            candidate,
                            os.SEEK_SET,
                        )
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN):
                            raise PlanError(
                                f"shared worker memory slot acquisition failed: {exc}"
                            ) from exc
                    else:
                        held_slot = candidate
                admission = {
                    "path": str(directory / MEMORY_BUDGET_SLOT_NAME),
                    "capacity_slots": capacity_slots,
                    "per_worker_mib": per_worker_mib,
                    "reserve_mib": reserve_mib,
                    "headroom_mib_at_admission": headroom,
                    "active_slots_at_admission": active,
                    "logical_headroom_mib_at_admission": logical_headroom,
                    "scope": "cooperating_runner_jobs_in_this_budget_directory",
                    "estimate_semantics": (
                        "headroom minus reserve minus active slots times "
                        "caller-measured per-worker peak"
                    ),
                }
            if held_slot is None:
                time.sleep(MEMORY_BUDGET_POLL_S)
        yield {**admission, "slot": held_slot}
    finally:
        try:
            if held_slot is not None:
                fcntl.lockf(
                    slot_stream.fileno(), fcntl.LOCK_UN, 1, held_slot, os.SEEK_SET
                )
        finally:
            slot_stream.close()


def _check_plan_requests(plan: ExperimentPlan) -> None:
    from leo_fast.config import validate_config_override_fields
    from leo_fast.scenarios import validate_scenario_overrides

    for index, job in enumerate(plan.jobs):
        try:
            validate_config_override_fields(job.config_overrides)
            validate_scenario_overrides(job.scenario, job.overrides)
            if job.measurement_premise == "routing_isl_bottleneck":
                params = job.config_overrides.get("routing_params")
                if not isinstance(params, Mapping) or params.get("attempt_isl_admission") is not True:
                    raise ValueError("routing_isl_bottleneck requires explicit attempt_isl_admission=true")
        except ValueError as exc:
            raise PlanError(f"jobs[{index}] ({job.cohort}, seed {job.seed}): {exc}") from exc


def run_experiment(
    plan: ExperimentPlan | Mapping[str, Any],
    output_dir: str | Path,
    *,
    workers: int = 1,
    gpu_workers: int | None = None,
    resume: bool = True,
    retry_failed: bool = False,
    progress: bool = False,
    job_timeout_s: float | None = None,
    job_order: Literal["recipe", "plan"] = "recipe",
    worker_memory_mib: int | None = None,
    memory_reserve_mib: int = 4096,
    auto_worker_memory: bool = False,
    worker_memory_budget_dir: str | Path | None = None,
    worker_memory_budget_slots: int | None = None,
    executor: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    runner_api: Any | None = None,
    scenario_api: Any | None = None,
    source_manifest: str | Path | None = None,
    build_receipt: str | Path | None = None,
    verify_git: bool = True,
) -> dict[str, Any]:
    """Canonicalize the plan, lock the output, then execute one deterministic run."""

    if isinstance(plan, ExperimentPlan):
        raw_plan = plan.as_mapping()
    elif isinstance(plan, Mapping):
        raw_plan = plan
    else:
        raise PlanError("plan must be an ExperimentPlan or mapping")
    parsed = parse_plan(raw_plan)
    if executor is None and scenario_api is None:
        _check_plan_requests(parsed)
        if any(j.config_overrides.get("learning", {}).get("edge_round_replay") for j in parsed.jobs):
            # design.preflight is for compiled single-job plans. This validator
            # checks the entire matched matrix before submitting its first job.
            _preflight_round_inputs(parsed, _resolve_scenario_api(None))
        elif "paired_design" in parsed.metadata or any(j.cohort == "edge_tree" for j in parsed.jobs):
            from leo_fast.design import preflight
            preflight(parsed)
        if not parsed.challenge_only and parsed.ood and any(c.scenario == parsed.ood for c in parsed.evaluation_cases):
            raise PlanError("duplicate OOD and evaluation case")
    if job_timeout_s is not None:
        if executor is not None or runner_api is not None or scenario_api is not None:
            raise PlanError("job_timeout_s requires the native scheduler and scenario APIs")
        if type(job_timeout_s) not in (int, float) or not math.isfinite(job_timeout_s) or job_timeout_s <= 0:
            raise PlanError("job_timeout_s must be finite and positive")
    if retry_failed and not resume:
        raise PlanError("retry_failed requires normal resume semantics")
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise PlanError(f"workers must be an integer in [1,{MAX_WORKERS}]")
    if job_order not in ("recipe", "plan"):
        raise PlanError("job_order must be recipe or plan")
    has_cuda = any(job.device.startswith("cuda") for job in parsed.jobs)
    effective_workers = workers
    if gpu_workers is not None:
        if type(gpu_workers) is not int or not 1 <= gpu_workers <= MAX_WORKERS:
            raise PlanError(
                f"gpu_workers must be an integer in [1,{MAX_WORKERS}]"
            )
        if not has_cuda:
            raise PlanError("gpu_workers is only valid for a plan with CUDA jobs")
        effective_workers = gpu_workers
    if has_cuda and effective_workers != 1 and gpu_workers is None:
        raise PlanError(
            "CUDA jobs require workers=1 by default; set gpu_workers explicitly "
            "to run multiple isolated CUDA trainers"
        )
    if executor is None and has_cuda:
        raise PlanError("native experiments require explicit device=cpu")
    if effective_workers > 1 and parsed.evaluation_workers > 1:
        raise PlanError("nested evaluation workers are not supported")
    if type(auto_worker_memory) is not bool:
        raise PlanError("auto_worker_memory must be a boolean")
    if auto_worker_memory and worker_memory_mib is None:
        raise PlanError("auto_worker_memory requires a measured worker_memory_mib")
    if worker_memory_budget_dir is not None and worker_memory_mib is None:
        raise PlanError("worker_memory_budget_dir requires worker_memory_mib")
    if (worker_memory_budget_dir is None) != (worker_memory_budget_slots is None):
        raise PlanError(
            "worker_memory_budget_dir and worker_memory_budget_slots must be provided together"
        )
    if worker_memory_budget_slots is not None:
        worker_memory_budget_slots = _exact_int(
            worker_memory_budget_slots, "worker_memory_budget_slots"
        )
        if not 1 <= worker_memory_budget_slots <= MAX_WORKERS:
            raise PlanError(
                f"worker_memory_budget_slots must be in [1,{MAX_WORKERS}]"
            )
    requested_workers = effective_workers
    memory_admission = None
    if worker_memory_mib is not None:
        worker_memory_mib = _nonnegative_int(worker_memory_mib, "worker_memory_mib")
        memory_reserve_mib = _nonnegative_int(memory_reserve_mib, "memory_reserve_mib")
        if worker_memory_mib == 0:
            raise PlanError("worker_memory_mib must be positive")
        available = _cgroup_memory_headroom_mib()
        maximum = max(0, available - memory_reserve_mib) // worker_memory_mib
        if maximum == 0:
            raise PlanError(
                "worker memory admission allows no workers; "
                f"cgroup headroom {available} MiB, reserve {memory_reserve_mib} MiB, "
                f"per-worker {worker_memory_mib} MiB"
            )
        if auto_worker_memory:
            effective_workers = min(
                effective_workers,
                maximum,
                worker_memory_budget_slots
                if worker_memory_budget_slots is not None
                else MAX_WORKERS,
            )
        elif effective_workers > maximum:
            raise PlanError(
                f"worker memory admission allows at most {maximum} workers; "
                f"requested {effective_workers}, cgroup headroom {available} MiB"
            )
        budget_dir = (
            None if worker_memory_budget_dir is None
            else _prepare_worker_memory_budget_dir(worker_memory_budget_dir)
        )
        if budget_dir is not None:
            identity = _ensure_shared_worker_memory_budget(
                budget_dir,
                capacity_slots=worker_memory_budget_slots,
                per_worker_mib=worker_memory_mib,
                reserve_mib=memory_reserve_mib,
            )
            if identity["schema"] != MEMORY_BUDGET_SCHEMA:
                raise PlanError("shared worker memory budget identity schema is unsupported")
        memory_admission = {
            "mode": "automatic_cap" if auto_worker_memory else "explicit_fail",
            "requested_workers": requested_workers,
            "admitted_workers": effective_workers,
            "headroom_mib": available,
            "reserve_mib": memory_reserve_mib,
            "per_worker_mib": worker_memory_mib,
            "max_workers": maximum,
            "shared_budget_dir": None if budget_dir is None else str(budget_dir),
            "shared_budget_slots": worker_memory_budget_slots,
            "shared_budget_estimate": "caller_measured_worker_peak_mib",
            "shared_budget_accounting": (
                "headroom_minus_reserve_minus_active_slots_times_estimate"
            ),
            "global_oom_protection": False,
            "shared_budget_scope": (
                "cooperating_runner_jobs"
                if budget_dir is not None else "batch_local_preflight_only"
            ),
        }
    worker_memory_reservation = None
    if memory_admission is not None and memory_admission["shared_budget_dir"] is not None:
        worker_memory_reservation = {
            "budget_dir": memory_admission["shared_budget_dir"],
            "capacity_slots": memory_admission["shared_budget_slots"],
            "per_worker_mib": memory_admission["per_worker_mib"],
            "reserve_mib": memory_admission["reserve_mib"],
        }
    output = Path(output_dir).resolve()
    with _output_process_lock(output):
        result = _run_experiment_locked(
            parsed,
            output,
            workers=effective_workers,
            resume=resume,
            retry_failed=retry_failed,
            progress=progress,
            job_timeout_s=job_timeout_s,
            job_order=job_order,
            worker_memory_reservation=worker_memory_reservation,
            executor=executor,
            runner_api=runner_api,
            scenario_api=scenario_api,
            source_manifest=source_manifest,
            build_receipt=build_receipt,
            verify_git=verify_git,
        )
    if memory_admission is not None:
        result["memory_admission"] = memory_admission
    return result


def _run_experiment_locked(
    plan: ExperimentPlan,
    output_dir: str | Path,
    *,
    workers: int = 1,
    resume: bool = True,
    retry_failed: bool = False,
    progress: bool = False,
    job_timeout_s: float | None = None,
    job_order: Literal["recipe", "plan"] = "recipe",
    worker_memory_reservation: Mapping[str, Any] | None = None,
    executor: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    runner_api: Any | None = None,
    scenario_api: Any | None = None,
    source_manifest: str | Path | None = None,
    build_receipt: str | Path | None = None,
    verify_git: bool = True,
) -> dict[str, Any]:
    """Execute an explicit plan, then write one deterministic cohort report.

    ``executor`` is intentionally injectable for unit tests and for controlled
    integration harnesses.  The production CLI leaves it unset and uses the
    spawn ProcessPoolExecutor path.
    """

    parsed = plan
    if source_manifest is not None:
        if build_receipt is not None:
            raise PlanError("source_manifest mode already binds the native build; omit build_receipt")
        provenance = _source_manifest_provenance(parsed.source_commit, source_manifest)
    elif verify_git:
        provenance = _git_provenance(parsed.source_commit, build_receipt=build_receipt)
    else:
        raise PlanError(
            "provenance cannot be disabled; provide --source-manifest or run in a clean Git checkout"
        )
    provenance_identity = _recipe_provenance_identity(provenance)
    output = Path(output_dir).resolve()
    receipts_dir = output / "receipts"
    checkpoints_dir = output / "checkpoints"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    runner_sha = str(provenance["runner_sha256"])
    selected: list[tuple[JobSpec, str, dict[str, Any]]] = []
    for job in parsed.jobs:
        recipe_id = _recipe_id(parsed, job, runner_sha, provenance_identity)
        recipe_identity = {
            **_recipe_payload(parsed, job, runner_sha),
            "source_provenance": provenance,
            "source_provenance_identity": provenance_identity,
            "recipe_id": recipe_id,
        }
        selected.append((job, recipe_id, recipe_identity))
    if job_order == "recipe":
        selected.sort(key=lambda item: item[1])
    payloads = [
        {
            "plan": parsed,
            "spec": job,
            "output_dir": str(output),
            "recipe_id": recipe_id,
            "recipe_identity": recipe_identity,
            "resume": resume,
            "retry_failed": retry_failed,
            "pooled_worker": workers > 1 and executor is None and job_timeout_s is None,
            "progress": progress,
            "worker_memory_reservation": worker_memory_reservation,
        }
        for job, recipe_id, recipe_identity in selected
    ]
    jobs_by_id = {recipe_id: job for job, recipe_id, _ in selected}
    cohort_totals = Counter(job.cohort for job, _, _ in selected)
    cohort_completed: Counter[str] = Counter()
    completed = 0

    def persist(result: Mapping[str, Any]) -> None:
        nonlocal completed
        _persist_job_result(result)
        if progress:
            job = jobs_by_id[str(result["recipe_id"])]
            completed += 1
            cohort_completed[job.cohort] += 1
            print(f"[{completed}/{len(selected)}] {job.cohort} "
                  f"({cohort_completed[job.cohort]}/{cohort_totals[job.cohort]}) "
                  f"{job.scale}/{job.arm}/seed={job.seed} {result['status']}",
                  file=sys.stderr, flush=True)

    results = _execute_jobs_resilient(
        payloads, workers=workers, executor=executor, on_result=persist, job_timeout_s=job_timeout_s,
    )
    if len(results) != len(payloads):
        raise ExperimentRunnerError(
            f"job scheduler returned {len(results)} results for {len(payloads)} jobs"
        )
    receipts: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    job_statuses: list[dict[str, Any]] = []
    for payload, result in zip(payloads, results, strict=True):
        status = result.get("status")
        job = payload["spec"].as_mapping()
        path = Path(str(result["receipt_path"]))
        if status in ("success", "resumed", "skipped_unsupported_topology"):
            receipt = dict(_normalize_result_receipt(result))
            if receipt["status"] == "skipped_unsupported_topology":
                status = receipt["status"]
            else:
                receipts.append(receipt)
            job_statuses.append(
                {
                    "recipe_id": result.get("recipe_id"),
                    "job": job,
                    "job_id": receipt.get("job_id"),
                    "status": status,
                    "receipt_path": str(path),
                    "error_kind": None,
                    "parent_generated": False,
                    **({"bottleneck_attribution": receipt["bottleneck_attribution"]}
                       if "bottleneck_attribution" in receipt else {}),
                }
            )
            continue
        failure_path = path if path.exists() else None
        failure = {
            "recipe_id": result.get("recipe_id"),
            "job": job,
            "job_id": result.get("job_id"),
            "status": "failure",
            "error_kind": result.get("error_kind"),
            "error": result.get("error"),
            "traceback": result.get("traceback"),
            "receipt_path": None if failure_path is None else str(failure_path),
            "parent_generated": bool(result.get("parent_generated", False)),
        }
        failures.append(failure)
        job_statuses.append(
            {
                "recipe_id": failure["recipe_id"],
                "job": job,
                "job_id": failure["job_id"],
                "status": "failure",
                "receipt_path": failure["receipt_path"],
                "error_kind": failure["error_kind"],
                "parent_generated": failure["parent_generated"],
            }
        )
    final_status = "success" if not failures else "failed"
    aggregates, measurement_eligibility = _aggregate_receipts_and_eligibility(
        receipts,
        parsed.metric_directions,
        planned_jobs=parsed.jobs,
        job_statuses=job_statuses,
    )
    delivery_comparisons = _assess_delivery_comparisons(parsed, receipts, measurement_eligibility)
    path_map = _write_cohort_reports(
        output,
        aggregates=aggregates,
        failures=failures,
        batch_status=final_status,
        job_statuses=job_statuses,
        measurement_eligibility=measurement_eligibility,
        delivery_comparisons=delivery_comparisons,
    )
    return {
        "status": final_status,
        "batch_status": final_status,
        "job_statuses": sorted(job_statuses, key=lambda item: str(item.get("recipe_id"))),
        "plan_name": parsed.name,
        "source_commit": parsed.source_commit,
        "workers": workers,
        "job_timeout_s": job_timeout_s,
        "job_order": job_order,
        "resume": resume,
        "retry_failed": retry_failed,
        "receipts": sorted(receipts, key=lambda item: item.get("job_id", "")),
        "failures": sorted(failures, key=lambda item: str(item.get("recipe_id"))),
        "aggregates": aggregates,
        "measurement_cohort_eligibility": measurement_eligibility,
        "delivery_comparisons": delivery_comparisons,
        "paths": {
            "output_dir": str(output),
            "receipts_dir": str(receipts_dir),
            **path_map,
        },
    }


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an explicit, reproducible LEO fast experiment plan.",
        allow_abbrev=False,
    )
    parser.add_argument("--plan", required=True, help="strict JSON experiment plan")
    parser.add_argument("--out", required=True, help="new or resumable output directory")
    parser.add_argument(
        "--source-manifest",
        default=None,
        help=(
            "caller-attested local source manifest (checksum-only provenance, "
            "not authentication) for verified archives without .git"
        ),
    )
    parser.add_argument(
        "--build-receipt",
        default=None,
        help=(
            "caller-attested local build receipt binding build command/id and "
            "_leo_core SHA-256 to the Git source tree; checksum-only, not authentication"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        choices=range(1, MAX_WORKERS + 1),
        metavar=f"1..{MAX_WORKERS}",
        help="spawn worker count (default: 1)",
    )
    parser.add_argument(
        "--gpu-workers",
        type=int,
        default=None,
        choices=range(1, MAX_WORKERS + 1),
        metavar=f"1..{MAX_WORKERS}",
        help="explicit concurrent CUDA worker count (e.g. 4 on one A100)",
    )
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--no-resume",
        action="store_true",
        help="refuse to use any existing receipt instead of verifying and resuming it",
    )
    recovery.add_argument(
        "--retry-failed",
        action="store_true",
        help="archive and retry sealed failures for this exact plan; keep successful receipts",
    )
    parser.add_argument("--progress", action="store_true", help="show job stages and completion on stderr")
    parser.add_argument("--job-timeout-s", type=float,
                        help="isolate each job in a process with this wall-clock limit in seconds")
    parser.add_argument("--job-order", choices=("recipe", "plan"), default="recipe",
                        help="submit in identity order or the listed plan order, e.g. longest jobs first")
    parser.add_argument(
        "--worker-memory-mib",
        type=int,
        help="caller-measured reservation per worker for Linux cgroup admission",
    )
    parser.add_argument("--memory-reserve-mib", type=int, default=4096,
                        help="leave this much cgroup headroom when --worker-memory-mib is set")
    parser.add_argument(
        "--auto-worker-memory",
        action="store_true",
        help=(
            "cap --workers/--gpu-workers to observed cgroup headroom divided by "
            "--worker-memory-mib; explicit mode without this flag keeps fail-on-overflow"
        ),
    )
    parser.add_argument(
        "--worker-memory-budget-dir",
        default=None,
        help=(
            "absolute VM-local directory for an OS-lock worker-memory facility shared "
            "by cooperating batches; requires --worker-memory-mib"
        ),
    )
    parser.add_argument(
        "--worker-memory-budget-slots",
        type=int,
        choices=range(1, MAX_WORKERS + 1),
        default=None,
        metavar=f"1..{MAX_WORKERS}",
        help=(
            "fixed shared slot count for --worker-memory-budget-dir; the slot table "
            "does not resize with cgroup headroom"
        ),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    executor: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    runner_api: Any | None = None,
    scenario_api: Any | None = None,
) -> int:
    args = _cli_parser().parse_args(argv)
    if os.environ.get("LEO_CPU_POOL") == "1":
        _force_single_thread_environment()
        import torch
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    try:
        raw_plan = _load_json(args.plan)
        if not isinstance(raw_plan, Mapping):
            raise PlanError("plan root must be a JSON object")
        result = run_experiment(
            raw_plan,
            args.out,
            workers=args.workers,
            gpu_workers=args.gpu_workers,
            resume=not args.no_resume,
            retry_failed=args.retry_failed,
            progress=args.progress,
            job_timeout_s=args.job_timeout_s,
            job_order=args.job_order,
            worker_memory_mib=args.worker_memory_mib,
            memory_reserve_mib=args.memory_reserve_mib,
            auto_worker_memory=args.auto_worker_memory,
            worker_memory_budget_dir=args.worker_memory_budget_dir,
            worker_memory_budget_slots=args.worker_memory_budget_slots,
            executor=executor,
            runner_api=runner_api,
            scenario_api=scenario_api,
            source_manifest=args.source_manifest,
            build_receipt=args.build_receipt,
        )
    except Exception as exc:
        print(f"experiment runner error: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 2
    payload = {
        "status": result["status"],
        "batch_status": result["batch_status"],
        "job_statuses": result["job_statuses"],
        "plan_name": result["plan_name"],
        "source_commit": result["source_commit"],
        "job_order": result["job_order"],
        "receipts": len(result["receipts"]),
        "failures": len(result["failures"]),
        "paths": result["paths"],
    }
    if "memory_admission" in result:
        payload["memory_admission"] = result["memory_admission"]
    print(json.dumps(_encode_nonfinite(payload), sort_keys=True, ensure_ascii=True, allow_nan=False))
    return 0 if result["status"] == "success" else 1


__all__ = [
    "ConservationError",
    "EvaluationInvariantError",
    "ExperimentPlan",
    "ExperimentRunnerError",
    "JobSpec",
    "MAX_WORKERS",
    "METRIC_DIRECTIONS",
    "NativeSummary",
    "OodSpec",
    "PlanError",
    "RECEIPT_SCHEMA",
    "SOURCE_MANIFEST_SCHEMA",
    "BUILD_RECEIPT_SCHEMA",
    "REQUIRED_SOURCE_MANIFEST_PATHS",
    "TRUST_SEMANTICS",
    "ReceiptError",
    "RunReceipt",
    "TrainingSpec",
    "aggregate_receipts",
    "main",
    "parse_plan",
    "run_experiment",
    "write_receipt",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
