"""CPU-only performance probe for RL training and evaluation pipelines.

Every repeat/measurement runs in a fresh Python subprocess so ``VmHWM`` /
``ru_maxrss`` reflects only that single measured task.  The probe observes the
existing runner/trainer boundaries through forwarding proxies and does not
modify any production module or global monkey-patch.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import functools
import gc
import json
import math
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
import time
from typing import Any

_WORKER_RESULT_PREFIX = "LEO_PERF_PROBE_RESULT:"
_THREAD_ENV = (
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
_GPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "PYTORCH_ENABLE_MPS_FALLBACK": "0",
}
_MEMORY_BUDGET_GIB = 60.0
_CPU_CORES_REFERENCE = 24

EVAL_STAGES = (
    "scenario_build_s",
    "sim_create_s",
    "sim_run_s",
    "finalize_s",
)
RL_STAGES = (
    "scenario_build_s",
    "sim_run_s",
    "replay_sample_s",
    "torch_update_s",
    "weight_sync_s",
    "val_eval_s",
    "io_save_s",
    "other_s",
)
_RL_TIMED_STAGES = RL_STAGES[:-1]
_EVAL_METRIC_FIELDS = (
    "emitted_packets",
    "delivered_packets",
    "processed_events",
    "events_per_s",
    "packets_per_s",
    "delivery_pct",
)
_RL_METRIC_FIELDS = (
    "emitted_packets",
    "delivered_packets",
    "processed_events",
    "delivery_pct",
)
_RL_SCENARIO = "S1_gravity_corridor"
_RL_LOAD_MBPS = 20.0


def peak_rss_mb() -> float:
    """Return this process's peak resident set size in MiB."""

    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmHWM:"):
                        fields = line.split()
                        if len(fields) >= 2:
                            value = float(fields[1]) / 1024.0
                            if math.isfinite(value) and value > 0.0:
                                return value
        except OSError:
            pass
        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    elif sys.platform == "darwin":
        value = (
            float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            / (1024.0 * 1024.0)
        )
    else:
        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError("cannot determine positive peak RSS")
    return value


def _configure_cpu_only(*, import_torch: bool = False) -> None:
    for name in _THREAD_ENV:
        os.environ[name] = "1"
    for name, value in _GPU_ENV.items():
        os.environ[name] = value
    torch = sys.modules.get("torch")
    if torch is None and import_torch:
        import torch as torch_module

        torch = torch_module
    if torch is None:
        return
    try:
        torch.set_num_threads(1)
    except (AttributeError, RuntimeError):
        pass
    if import_torch:
        try:
            torch.set_num_interop_threads(1)
        except (AttributeError, RuntimeError):
            pass


def _serialize_payload(value: Any) -> Any:
    """Convert payload values (including any ``os.PathLike``) into JSON-serializable objects."""

    if isinstance(value, os.PathLike):
        return os.fsdecode(os.fspath(value))
    if isinstance(value, Mapping):
        return {str(key): _serialize_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_payload(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "item") and callable(value.item):
        return _serialize_payload(value.item())
    return value


def _worker_environment() -> dict[str, str]:
    env = os.environ.copy()
    for name in _THREAD_ENV:
        env[name] = "1"
    for name, value in _GPU_ENV.items():
        env[name] = value
    root = str(Path(__file__).resolve().parents[1])
    paths = [root]
    core = sys.modules.get("_leo_core")
    core_file = getattr(core, "__file__", None) if core is not None else None
    if core_file:
        paths.append(str(Path(core_file).resolve().parent))
    existing = env.get("PYTHONPATH")
    if existing:
        paths.extend(part for part in existing.split(os.pathsep) if part)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    return env


def _run_worker(kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    command = [sys.executable, "-m", "leo_fast.perf_probe", "--_worker", kind]
    serialized = _serialize_payload(dict(payload))
    completed = subprocess.run(
        command,
        input=json.dumps(serialized, ensure_ascii=True),
        text=True,
        capture_output=True,
        env=_worker_environment(),
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"perf_probe worker ({kind}) failed with exit code "
            f"{completed.returncode}: {detail}"
        )
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(_WORKER_RESULT_PREFIX):
            return json.loads(line[len(_WORKER_RESULT_PREFIX):])
    tail = completed.stdout[-500:].strip()
    raise RuntimeError(
        f"perf_probe worker ({kind}) emitted no result payload: {tail}"
    )


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[str(key)] = _deep_merge(result[key], value)
        else:
            result[str(key)] = copy.deepcopy(value)
    return result


def _flow_classes_from_bundle(bundle: Any) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    metadata = getattr(bundle, "metadata", {})
    if not isinstance(metadata, Mapping):
        return None
    elephant = metadata.get("elephant_flow_ids")
    mice = metadata.get("mice_flow_ids")
    if (
        isinstance(elephant, Sequence)
        and not isinstance(elephant, (str, bytes))
        and isinstance(mice, Sequence)
        and not isinstance(mice, (str, bytes))
    ):
        return tuple(int(value) for value in elephant), tuple(int(value) for value in mice)
    return None


def _scenario_inputs(
    bundle: Any,
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], Any]:
    cells = list(bundle.cells)
    arrivals = [row.as_mapping() for row in bundle.arrivals]
    outages = [row.as_mapping() for row in bundle.outages]
    return cells, arrivals, outages, _flow_classes_from_bundle(bundle)


def _prepare_eval_case(
    *,
    scenario: str,
    scale: str,
    routing: str,
    overrides: Mapping[str, Any] | None,
    config_overrides: Mapping[str, Any] | None,
    seed: int,
) -> dict[str, Any]:
    from . import scenarios

    scenario_overrides = {} if overrides is None else copy.deepcopy(dict(overrides))
    bundle = scenarios.build_scenario(
        scenario, scale=scale, seed=int(seed), **scenario_overrides
    )
    config = copy.deepcopy(dict(bundle.config))
    if config_overrides:
        config = _deep_merge(config, config_overrides)
    config["seed"] = int(seed)
    config["routing"] = routing
    cells, arrivals, outages, flow_classes = _scenario_inputs(bundle)
    return {
        "bundle": bundle,
        "config": config,
        "cells": cells,
        "arrivals": arrivals,
        "outages": outages,
        "flow_classes": flow_classes,
    }


def _prepare_rl_case(
    *,
    scale: str,
    duration_s: float,
    seed: int,
    observation: str,
    train_every: int | None = None,
    batch_size: int | None = None,
    tle_path: str | Path | None = None,
) -> dict[str, Any]:
    from . import scenarios

    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s must be a positive finite number")
    if train_every is not None and (type(train_every) is not int or train_every < 1):
        raise ValueError("train_every must be None or a positive integer")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be None or a positive integer")
    warmup = min(0.1, duration * 0.2)
    scenario_overrides: dict[str, Any] = {
        "duration_s": duration,
        "warmup_s": warmup,
        "load_mbps": _RL_LOAD_MBPS,
    }
    if tle_path is not None:
        scenario_overrides["tle_path"] = tle_path
    bundle = scenarios.build_scenario(
        _RL_SCENARIO,
        scale=scale,
        seed=int(seed),
        **scenario_overrides,
    )
    config = copy.deepcopy(dict(bundle.config))
    config["seed"] = int(seed)
    config["routing"] = "learned"
    config["granularity"] = "packet"
    config["learning"]["mode"] = "train"
    config["learning"]["model"]["observation"] = observation
    config["learning"]["model"]["scope"] = "shared"
    if train_every is not None:
        config["learning"]["train_every"] = int(train_every)
    if batch_size is not None:
        config["learning"]["batch_size"] = int(batch_size)
    cells, arrivals, outages, flow_classes = _scenario_inputs(bundle)
    return {
        "bundle": bundle,
        "config": config,
        "cells": cells,
        "arrivals": arrivals,
        "outages": outages,
        "flow_classes": flow_classes,
    }


def _summary_metrics(
    summary: Any,
    *,
    expected_packets: int | None = None,
    expected_bits: int | None = None,
) -> dict[str, Any]:
    emitted_packets: int | None = None
    emitted_bits: int | None = None
    delivered_packets: int | None = None
    packet_sum: int | None = None
    bit_sum: int | None = None
    if isinstance(summary, Mapping):
        ledger = summary.get("ledger")
        if isinstance(ledger, Mapping):
            try:
                emitted_packets = int(ledger["emitted_packets"])
                emitted_bits = int(ledger["emitted_bits"])
                packets = [int(value) for value in ledger["packets"]]
                bits = [int(value) for value in ledger["bits"]]
                packet_sum = sum(packets)
                bit_sum = sum(bits)
                delivered_packets = packets[0] if packets else 0
            except (KeyError, TypeError, ValueError):
                emitted_packets = None
                emitted_bits = None
                delivered_packets = None
                packet_sum = None
                bit_sum = None
        if emitted_packets is None and "emitted_packets" in summary:
            try:
                emitted_packets = int(summary["emitted_packets"])
            except (TypeError, ValueError):
                emitted_packets = None
    processed_events: int | None = None
    if isinstance(summary, Mapping):
        raw_events = summary.get("processed_events")
        if raw_events is None:
            raw_events = summary.get("events")
        if raw_events is not None:
            try:
                processed_events = int(raw_events)
            except (TypeError, ValueError):
                processed_events = None
    conservation_ok = False
    if (
        emitted_packets is not None
        and emitted_bits is not None
        and packet_sum is not None
        and bit_sum is not None
    ):
        conservation_ok = emitted_packets == packet_sum and emitted_bits == bit_sum
        if expected_packets is not None:
            conservation_ok = conservation_ok and packet_sum == int(expected_packets)
        if expected_bits is not None:
            conservation_ok = conservation_ok and bit_sum == int(expected_bits)
    delivery_pct: float | None
    if emitted_packets is None or delivered_packets is None:
        delivery_pct = None
    elif emitted_packets > 0:
        delivery_pct = 100.0 * delivered_packets / emitted_packets
    else:
        delivery_pct = 0.0
    return {
        "emitted_packets": emitted_packets,
        "delivered_packets": delivered_packets,
        "processed_events": processed_events,
        "delivery_pct": delivery_pct,
        "conservation_ok": conservation_ok,
    }


def _timed_call(
    timings: dict[str, float], stage: str, function: Any, *args: Any, **kwargs: Any
) -> Any:
    started = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        timings[stage] = timings.get(stage, 0.0) + (time.perf_counter() - started)


def _wrap_timed_method(timings: dict[str, float], stage: str, method: Any) -> Any:
    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return _timed_call(timings, stage, method, *args, **kwargs)

    return wrapper


class _TimingSimulation:
    """Forwarding proxy that adds wall-clock accounting without changing call semantics."""

    _METHOD_STAGES = (
        ("run_until", "sim_run_s"),
        ("run_until_train_ready", "sim_run_s"),
        ("sample_replay", "replay_sample_s"),
        ("sync_weights", "weight_sync_s"),
    )

    def __init__(self, simulation: Any, timings: dict[str, float]):
        object.__setattr__(self, "_simulation", simulation)
        for name, stage in self._METHOD_STAGES:
            method = getattr(simulation, name, None)
            if callable(method):
                object.__setattr__(
                    self, name, _wrap_timed_method(timings, stage, method)
                )

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_simulation"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_simulation"), name, value)


class _TimingTrainer:
    """Forwarding proxy around the live trainer/torch update boundary."""

    _METHOD_STAGES = (
        ("train_step_metrics", "torch_update_s"),
        ("train_step", "torch_update_s"),
        ("export_flat_weights", "weight_sync_s"),
    )

    def __init__(self, trainer: Any, timings: dict[str, float]):
        object.__setattr__(self, "_trainer", trainer)
        for name, stage in self._METHOD_STAGES:
            method = getattr(trainer, name, None)
            if callable(method):
                object.__setattr__(
                    self, name, _wrap_timed_method(timings, stage, method)
                )

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_trainer"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_trainer"), name, value)


def _profile_eval_worker(payload: Mapping[str, Any]) -> dict[str, Any]:
    _configure_cpu_only(import_torch=False)
    scenario = str(payload["scenario"])
    scale = str(payload["scale"])
    routing = str(payload["routing"])
    seed = int(payload.get("seed", 101))
    repeat = int(payload.get("repeat", 0))
    overrides = payload.get("overrides") or {}
    config_overrides = payload.get("config_overrides") or {}

    started = time.perf_counter()
    build_started = time.perf_counter()
    setup = _prepare_eval_case(
        scenario=scenario,
        scale=scale,
        routing=routing,
        overrides=overrides,
        config_overrides=config_overrides,
        seed=seed,
    )
    scenario_build_s = time.perf_counter() - build_started
    bundle = setup["bundle"]
    config = setup["config"]
    cells = setup["cells"]
    arrivals = setup["arrivals"]
    outages = setup["outages"]
    flow_classes = setup["flow_classes"]
    expected_packets = len(arrivals)
    expected_bits = sum(int(row["bits"]) for row in arrivals)

    from .runner import create_simulation

    create_started = time.perf_counter()
    simulation = create_simulation(
        config,
        cells,
        arrivals,
        outages,
        ephemeris=bundle.ephemeris,
        topology=bundle.topology,
        flow_classes=flow_classes,
    )
    sim_create_s = time.perf_counter() - create_started

    run_started = time.perf_counter()
    simulation.run_until(float(config["duration_s"]))
    sim_run_s = time.perf_counter() - run_started

    finalize_started = time.perf_counter()
    summary = simulation.finalize()
    finalize_s = time.perf_counter() - finalize_started
    total_s = time.perf_counter() - started

    metrics = _summary_metrics(
        summary,
        expected_packets=expected_packets,
        expected_bits=expected_bits,
    )
    processed_events = metrics["processed_events"]
    emitted_packets = metrics["emitted_packets"]
    if sim_run_s > 0.0 and processed_events is not None:
        events_per_s = processed_events / sim_run_s
    else:
        events_per_s = 0.0 if processed_events is not None else None
    if sim_run_s > 0.0 and emitted_packets is not None:
        packets_per_s = emitted_packets / sim_run_s
    else:
        packets_per_s = 0.0 if emitted_packets is not None else None
    peak = peak_rss_mb()

    return {
        "repeat": repeat,
        "pid": os.getpid(),
        "scenario": scenario,
        "scale": scale,
        "routing": routing,
        "seed": seed,
        "scenario_build_s": scenario_build_s,
        "sim_create_s": sim_create_s,
        "sim_run_s": sim_run_s,
        "finalize_s": finalize_s,
        "total_s": total_s,
        "emitted_packets": emitted_packets,
        "delivered_packets": metrics["delivered_packets"],
        "processed_events": processed_events,
        "delivery_pct": metrics["delivery_pct"],
        "conservation_ok": metrics["conservation_ok"],
        "events_per_s": events_per_s,
        "packets_per_s": packets_per_s,
        "peak_rss_mb": peak,
    }


def _profile_rl_worker(payload: Mapping[str, Any]) -> dict[str, Any]:
    _configure_cpu_only(import_torch=True)
    scale = str(payload.get("scale", "tier1_66"))
    duration_s = float(payload.get("duration_s", 1.0))
    episodes = int(payload.get("episodes", 1))
    seed = int(payload.get("seed", 601))
    observation = str(payload.get("observation", "edge_tree"))
    repeat = int(payload.get("repeat", 0))
    train_every = payload.get("train_every")
    batch_size = payload.get("batch_size")
    sync_weights_every = payload.get("sync_weights_every", 1)
    tle_path = payload.get("tle_path")
    if train_every is not None and (type(train_every) is not int or train_every < 1):
        raise ValueError("train_every must be None or a positive integer")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be None or a positive integer")
    if type(sync_weights_every) is not int or sync_weights_every < 1:
        raise ValueError("sync_weights_every must be a positive integer")
    if episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be a positive finite number")

    from .runner import create_simulation, train_until_done
    from .trainer import PyTorchDDQNTrainer

    timings = {stage: 0.0 for stage in _RL_TIMED_STAGES}
    total_emitted = 0
    total_delivered = 0
    total_processed = 0
    conservation_ok = True
    trainer: Any | None = None
    started = time.perf_counter()
    for _episode in range(episodes):
        build_started = time.perf_counter()
        setup = _prepare_rl_case(
            scale=scale,
            duration_s=duration_s,
            seed=seed,
            observation=observation,
            train_every=train_every,
            batch_size=batch_size,
            tle_path=tle_path,
        )
        timings["scenario_build_s"] += time.perf_counter() - build_started
        bundle = setup["bundle"]
        config = setup["config"]
        cells = setup["cells"]
        arrivals = setup["arrivals"]
        outages = setup["outages"]
        flow_classes = setup["flow_classes"]
        expected_packets = len(arrivals)
        expected_bits = sum(int(row["bits"]) for row in arrivals)

        simulation = create_simulation(
            config,
            cells,
            arrivals,
            outages,
            ephemeris=bundle.ephemeris,
            topology=bundle.topology,
            flow_classes=flow_classes,
        )
        if trainer is None:
            trainer = PyTorchDDQNTrainer(config, device="cpu")
        timed_simulation = _TimingSimulation(simulation, timings)
        timed_trainer = _TimingTrainer(trainer, timings)
        if sync_weights_every == 1:
            summary = train_until_done(timed_simulation, timed_trainer)
        else:
            summary = train_until_done(
                timed_simulation,
                timed_trainer,
                sync_weights_every=sync_weights_every,
            )
        metrics = _summary_metrics(
            summary,
            expected_packets=expected_packets,
            expected_bits=expected_bits,
        )
        total_emitted += int(metrics["emitted_packets"] or 0)
        total_delivered += int(metrics["delivered_packets"] or 0)
        total_processed += int(metrics["processed_events"] or 0)
        conservation_ok = conservation_ok and bool(metrics["conservation_ok"])
        # Release the previous episode's Simulation and setup buffers before
        # constructing the next episode so peak RSS matches single-live-sim training.
        timed_simulation = None
        timed_trainer = None
        simulation = None
        bundle = None
        setup = None
        cells = None
        arrivals = None
        outages = None
        flow_classes = None
        summary = None
        gc.collect()

    total_s = time.perf_counter() - started
    timings["other_s"] = max(
        0.0, total_s - sum(timings[stage] for stage in _RL_TIMED_STAGES)
    )
    delivery_pct = (
        100.0 * total_delivered / total_emitted if total_emitted > 0 else 0.0
    )
    peak = peak_rss_mb()

    return {
        "repeat": repeat,
        "pid": os.getpid(),
        "scale": scale,
        "duration_s": duration_s,
        "episodes": episodes,
        "seed": seed,
        "observation": observation,
        "scenario_build_s": timings["scenario_build_s"],
        "sim_run_s": timings["sim_run_s"],
        "replay_sample_s": timings["replay_sample_s"],
        "torch_update_s": timings["torch_update_s"],
        "trainer_step_s": timings["torch_update_s"],
        "weight_sync_s": timings["weight_sync_s"],
        "val_eval_s": timings["val_eval_s"],
        "io_save_s": timings["io_save_s"],
        "other_s": timings["other_s"],
        "total_s": total_s,
        "emitted_packets": total_emitted,
        "delivered_packets": total_delivered,
        "processed_events": total_processed,
        "delivery_pct": delivery_pct,
        "conservation_ok": conservation_ok,
        "peak_rss_mb": peak,
        "trainer_step_granularity": (
            "torch_update_s (trainer.train_step_metrics/train_step; "
            "replay_sample_s and weight_sync_s are timed separately)"
        ),
    }


def _stats(values: Sequence[float]) -> dict[str, float]:
    numbers = [float(value) for value in values]
    if not numbers:
        return {"median_s": 0.0, "min_s": 0.0, "max_s": 0.0}
    return {
        "median_s": float(median(numbers)),
        "min_s": float(min(numbers)),
        "max_s": float(max(numbers)),
    }


def _summarize(
    kind: str, runs: Sequence[Mapping[str, Any]], stages: Sequence[str]
) -> dict[str, Any]:
    stage_stats: dict[str, dict[str, float]] = {}
    medians: dict[str, float] = {}
    for stage in stages:
        stats = _stats([float(run.get(stage, 0.0)) for run in runs])
        stage_stats[stage] = stats
        medians[stage] = stats["median_s"]
    median_total = sum(medians.values())
    for stage, stats in stage_stats.items():
        stats["share_pct"] = (
            100.0 * stats["median_s"] / median_total if median_total > 0.0 else 0.0
        )

    fields = _RL_METRIC_FIELDS if kind == "train" else _EVAL_METRIC_FIELDS
    metric_stats: dict[str, dict[str, float]] = {}
    for field in fields:
        values = []
        for run in runs:
            value = run.get(field)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                values.append(float(value))
        if values:
            metric_stats[field] = {
                "median": float(median(values)),
                "min": float(min(values)),
                "max": float(max(values)),
            }

    peak_values = []
    for run in runs:
        value = run.get("peak_rss_mb")
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise RuntimeError("worker did not report a finite positive peak_rss_mb")
        peak_values.append(float(value))
    if not peak_values:
        raise RuntimeError("no measurement runs were collected")
    peak_stats = {
        "median": float(median(peak_values)),
        "min": float(min(peak_values)),
        "max": float(max(peak_values)),
    }
    peak_median = peak_stats["median"]
    budget_mib = _MEMORY_BUDGET_GIB * 1024.0
    est_workers = int(budget_mib // peak_median) if peak_median > 0.0 else 0
    summary: dict[str, Any] = {
        "repeats": len(runs),
        "stages": stage_stats,
        "total_s": _stats([float(run.get("total_s", 0.0)) for run in runs]),
        "peak_rss_mb": peak_median,
        "peak_rss_mb_stats": peak_stats,
        "memory_budget_gib": _MEMORY_BUDGET_GIB,
        "est_max_workers_60gib": est_workers,
        "cpu_cores_reference": _CPU_CORES_REFERENCE,
        "est_max_workers_24core": min(est_workers, _CPU_CORES_REFERENCE),
        "memory_limited_vs_24cores": est_workers < _CPU_CORES_REFERENCE,
        "bottleneck": "memory" if est_workers < _CPU_CORES_REFERENCE else "cpu",
        "metrics": metric_stats,
        "conservation_ok": all(run.get("conservation_ok") is True for run in runs),
    }
    if kind == "train":
        summary["trainer_step_s"] = dict(stage_stats["torch_update_s"])
        summary["trainer_step_granularity"] = "torch_update_s"
    return summary


def profile_eval_case(
    *,
    scenario: str,
    scale: str,
    routing: str,
    overrides: Mapping[str, Any] | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    repeats: int = 3,
    seed: int = 101,
) -> dict[str, Any]:
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    overrides_payload = (
        {} if overrides is None else _serialize_payload(overrides)
    )
    config_payload = (
        {}
        if config_overrides is None
        else _serialize_payload(config_overrides)
    )
    base_payload = {
        "scenario": scenario,
        "scale": scale,
        "routing": routing,
        "overrides": overrides_payload,
        "config_overrides": config_payload,
        "seed": seed,
    }
    runs: list[dict[str, Any]] = []
    for index in range(repeats):
        payload = {**base_payload, "repeat": index}
        runs.append(_json_safe(_run_worker("eval", payload)))
    return _json_safe(
        {
            "kind": "eval",
            "scenario": scenario,
            "scale": scale,
            "routing": routing,
            "overrides": overrides_payload,
            "config_overrides": config_payload,
            "seed": seed,
            "repeats": repeats,
            "runs": runs,
            "summary": _summarize("eval", runs, EVAL_STAGES),
        }
    )


def profile_rl_train(
    *,
    scale: str = "tier1_66",
    duration_s: float = 1.0,
    episodes: int = 1,
    repeats: int = 2,
    seed: int = 601,
    observation: str = "edge_tree",
    train_every: int | None = None,
    batch_size: int | None = None,
    sync_weights_every: int = 1,
    tle_path: str | Path | None = None,
) -> dict[str, Any]:
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if train_every is not None and (type(train_every) is not int or train_every < 1):
        raise ValueError("train_every must be None or a positive integer")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be None or a positive integer")
    if type(sync_weights_every) is not int or sync_weights_every < 1:
        raise ValueError("sync_weights_every must be a positive integer")
    if (
        not isinstance(duration_s, (int, float))
        or isinstance(duration_s, bool)
        or not math.isfinite(float(duration_s))
        or float(duration_s) <= 0.0
    ):
        raise ValueError("duration_s must be a positive finite number")
    base_payload = {
        "scale": scale,
        "duration_s": float(duration_s),
        "episodes": episodes,
        "seed": seed,
        "observation": observation,
        "train_every": train_every,
        "batch_size": batch_size,
        "sync_weights_every": sync_weights_every,
        "tle_path": tle_path,
    }
    runs: list[dict[str, Any]] = []
    for index in range(repeats):
        payload = {**base_payload, "repeat": index}
        runs.append(_json_safe(_run_worker("train", payload)))
    return _json_safe(
        {
            "kind": "train",
            "scale": scale,
            "duration_s": float(duration_s),
            "episodes": episodes,
            "seed": seed,
            "observation": observation,
            "repeats": repeats,
            "runs": runs,
            "summary": _summarize("train", runs, RL_STAGES),
        }
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, os.PathLike):
        return os.fsdecode(os.fspath(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item())
    return str(value)


_STAGE_LABELS = {
    "scenario_build_s": "场景构建 scenario_build_s",
    "sim_create_s": "仿真创建 sim_create_s",
    "sim_run_s": "仿真运行 sim_run_s",
    "finalize_s": "汇总 finalize_s",
    "replay_sample_s": "回放采样 replay_sample_s",
    "torch_update_s": "torch 更新 torch_update_s",
    "weight_sync_s": "权重同步 weight_sync_s",
    "val_eval_s": "验证评估 val_eval_s",
    "io_save_s": "检查点保存 io_save_s",
    "other_s": "未归类残差 other_s",
}


def _render_part(title: str, part: Mapping[str, Any], lines: list[str]) -> None:
    summary = part.get("summary")
    runs = part.get("runs")
    lines.append(f"## {title}")
    lines.append("")
    if not isinstance(summary, Mapping) or not isinstance(runs, Sequence):
        lines.append("（无有效测量数据）")
        lines.append("")
        return
    lines.append(f"- 重复次数：{len(runs)}")
    total = summary.get("total_s", {})
    if isinstance(total, Mapping):
        lines.append(
            "- 总耗时：median={:.6f} s，min={:.6f} s，max={:.6f} s".format(
                float(total.get("median_s", 0.0)),
                float(total.get("min_s", 0.0)),
                float(total.get("max_s", 0.0)),
            )
        )
    lines.append("")
    lines.append("| 阶段 | median_s | min_s | max_s | 占比(%) |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    stages = summary.get("stages", {})
    if isinstance(stages, Mapping):
        for stage, stats in stages.items():
            if not isinstance(stats, Mapping):
                continue
            label = _STAGE_LABELS.get(str(stage), str(stage))
            lines.append(
                "| {} | {:.6f} | {:.6f} | {:.6f} | {:.2f} |".format(
                    label,
                    float(stats.get("median_s", 0.0)),
                    float(stats.get("min_s", 0.0)),
                    float(stats.get("max_s", 0.0)),
                    float(stats.get("share_pct", 0.0)),
                )
            )
    lines.append("")
    metrics = summary.get("metrics", {})
    if isinstance(metrics, Mapping) and metrics:
        if "events_per_s" in metrics:
            events_stats = metrics["events_per_s"]
            packets_stats = metrics.get("packets_per_s", {})
            lines.append(
                "- 吞吐：events_per_s median={:.2f}，packets_per_s median={:.2f}".format(
                    float(events_stats.get("median", 0.0)),
                    float(packets_stats.get("median", 0.0)),
                )
            )
        if "emitted_packets" in metrics:
            emitted_stats = metrics["emitted_packets"]
            processed_stats = metrics.get("processed_events", {})
            lines.append(
                "- 计数：emitted_packets median={:.0f}，processed_events median={:.0f}".format(
                    float(emitted_stats.get("median", 0.0)),
                    float(processed_stats.get("median", 0.0)),
                )
            )
        if "delivery_pct" in metrics:
            lines.append(
                "- delivery_pct median={:.4f}%".format(
                    float(metrics["delivery_pct"].get("median", 0.0))
                )
            )
    if "trainer_step_s" in summary:
        lines.append(
            "- 粒度说明：trainer_step_s 对应 torch_update_s；"
            "replay_sample_s、weight_sync_s 已单列，"
            "val_eval_s / io_save_s 在 profile_rl_train 中未执行（0 s）。"
        )
    lines.append(
        "- 包守恒校验：{}".format(
            "通过" if summary.get("conservation_ok") is True else "未通过"
        )
    )
    lines.append("")
    peak_stats = summary.get("peak_rss_mb_stats", {})
    if not isinstance(peak_stats, Mapping):
        peak_stats = {}
    peak_median = float(summary.get("peak_rss_mb", 0.0))
    peak_min = float(peak_stats.get("min", peak_median))
    peak_max = float(peak_stats.get("max", peak_median))
    est_workers = int(summary.get("est_max_workers_60gib", 0))
    budget_gib = float(summary.get("memory_budget_gib", _MEMORY_BUDGET_GIB))
    cpu_ref = int(summary.get("cpu_cores_reference", _CPU_CORES_REFERENCE))
    lines.append("### 峰值 RSS 与并发估算")
    lines.append("")
    lines.append(
        "- 单进程峰值 RSS：median={:.3f} MiB，min={:.3f} MiB，max={:.3f} MiB".format(
            peak_median, peak_min, peak_max
        )
    )
    lines.append(
        "- 目标内存预算：{:.1f} GiB；理论可并发 worker：{}".format(
            budget_gib, est_workers
        )
    )
    if est_workers < cpu_ref:
        lines.append(
            f"- 相对 {cpu_ref} 核判断：内存瓶颈（{est_workers} < {cpu_ref}），"
            f"建议并发不超过 {est_workers} 个 worker。"
        )
    else:
        lines.append(
            f"- 相对 {cpu_ref} 核判断：CPU 核数瓶颈（{est_workers} ≥ {cpu_ref}），"
            f"建议并发不超过 {min(est_workers, cpu_ref)} 个 worker。"
        )
    lines.append("")
    lines.append("### 每次重复明细")
    lines.append("")
    if runs and all(isinstance(run, Mapping) and "events_per_s" in run for run in runs):
        lines.append(
            "| repeat | total_s | peak_rss_mb | emitted_packets | processed_events | events_per_s | packets_per_s | conservation_ok |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for run in runs:
            lines.append(
                "| {} | {:.6f} | {:.3f} | {} | {} | {:.2f} | {:.2f} | {} |".format(
                    run.get("repeat", 0),
                    float(run.get("total_s", 0.0)),
                    float(run.get("peak_rss_mb", 0.0)),
                    run.get("emitted_packets"),
                    run.get("processed_events"),
                    float(run.get("events_per_s", 0.0) or 0.0),
                    float(run.get("packets_per_s", 0.0) or 0.0),
                    run.get("conservation_ok"),
                )
            )
    else:
        lines.append(
            "| repeat | total_s | peak_rss_mb | emitted_packets | delivery_pct | conservation_ok |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | --- |")
        for run in runs:
            lines.append(
                "| {} | {:.6f} | {:.3f} | {} | {:.4f} | {} |".format(
                    run.get("repeat", 0),
                    float(run.get("total_s", 0.0)),
                    float(run.get("peak_rss_mb", 0.0)),
                    run.get("emitted_packets"),
                    float(run.get("delivery_pct", 0.0) or 0.0),
                    run.get("conservation_ok"),
                )
            )
    lines.append("")


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a Chinese Markdown summary with stage shares and RSS concurrency."""

    lines = ["# CPU 性能探针报告", ""]
    if report.get("mode") is not None:
        lines.append(f"- 模式：{report['mode']}")
    if report.get("scale") is not None:
        lines.append(f"- 规模：{report['scale']}")
    if report.get("repeats") is not None:
        lines.append(f"- 重复次数：{report['repeats']}")
    if lines[-1] != "":
        lines.append("")
    sections: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(report.get("eval"), Mapping):
        sections.append(("评估阶段耗时占比", report["eval"]))
    if isinstance(report.get("train"), Mapping):
        sections.append(("RL 训练阶段耗时占比", report["train"]))
    if not sections:
        kind = report.get("kind")
        if kind == "eval":
            title = "评估阶段耗时占比"
        elif kind == "train":
            title = "RL 训练阶段耗时占比"
        else:
            title = "性能探针摘要"
        sections.append((title, report))
    for title, part in sections:
        _render_part(title, part, lines)
    return "\n".join(lines).rstrip() + "\n"


def _worker_main(kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    if kind == "eval":
        return _profile_eval_worker(payload)
    if kind == "train":
        return _profile_rl_worker(payload)
    raise ValueError(f"unknown worker kind: {kind!r}")


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m leo_fast.perf_probe",
        description="CPU-only wall-clock and peak-RSS probe for leo_fast eval/training",
    )
    parser.add_argument("--mode", choices=("eval", "train", "both"), default="eval")
    parser.add_argument(
        "--scale",
        choices=(
            "tier1_66",
            "tier1p5_288",
            "tier1p5_588",
            "tier2_1584",
            "tier2p5_kuiper1156",
            "tier3_tle",
        ),
        default="tier1_66",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--scenario", default="S1_gravity_corridor")
    parser.add_argument("--routing", default="shortest_delay")
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--observation", default="edge_tree")
    parser.add_argument("--train-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--sync-weights-every", type=int, default=1)
    parser.add_argument("--tle-path", default=None)
    parser.add_argument(
        "--_worker",
        dest="worker",
        choices=("eval", "train"),
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _cli_parser()
    args = parser.parse_args(argv)
    if args.worker is not None:
        payload = json.loads(sys.stdin.read())
        result = _json_safe(_worker_main(args.worker, payload))
        print(
            _WORKER_RESULT_PREFIX
            + json.dumps(
                result, ensure_ascii=True, allow_nan=False, separators=(",", ":")
            ),
            flush=True,
        )
        return 0

    duration_s = 1.0 if args.duration_s is None else float(args.duration_s)
    report: dict[str, Any] = {
        "schema_version": "leo-fast-perf-probe/v1",
        "mode": args.mode,
        "scale": args.scale,
        "repeats": args.repeats,
        "eval": None,
        "train": None,
    }
    if args.mode in ("eval", "both"):
        eval_seed = 101 if args.seed is None else int(args.seed)
        eval_overrides: dict[str, Any] = {"duration_s": duration_s}
        if args.tle_path is not None:
            eval_overrides["tle_path"] = args.tle_path
        report["eval"] = profile_eval_case(
            scenario=args.scenario,
            scale=args.scale,
            routing=args.routing,
            overrides=eval_overrides,
            repeats=args.repeats,
            seed=eval_seed,
        )
    if args.mode in ("train", "both"):
        train_seed = 601 if args.seed is None else int(args.seed)
        report["train"] = profile_rl_train(
            scale=args.scale,
            duration_s=duration_s,
            episodes=args.episodes,
            repeats=args.repeats,
            seed=train_seed,
            observation=args.observation,
            train_every=args.train_every,
            batch_size=args.batch_size,
            sync_weights_every=args.sync_weights_every,
            tle_path=args.tle_path,
        )
    report = _json_safe(report)
    if args.out_json:
        destination = Path(args.out_json)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.out_md:
        destination = Path(args.out_md)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(render_markdown(report), encoding="utf-8")
    if not args.out_json and not args.out_md:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
