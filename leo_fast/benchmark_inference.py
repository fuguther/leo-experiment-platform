"""Measure trained-policy inference cost from a V2.7 checkpoint.

This is a host-CPU measurement of the public Python inference API:

* ``q_values``       observation batch -> Q(s, .)
* ``greedy_actions`` observation batch -> legal action (includes the edge prior)
* ``module_forward_from_numpy``  NumPy observation -> Torch Q

It deliberately does not rebuild observations from a simulation.  The
observation batch is deterministic and synthetic, with the exact width the
checkpoint expects.  The number is therefore a model-forward cost, not a full
kernel-decision cost; observation construction and the C++/Python boundary are
outside this benchmark.

Supported checkpoints are deliberately narrow: V2.7 ``leo-fast-ddqn-v2``
checkpoints with ``edge_tree`` observation, ``shared`` scope, ``q_greedy``
policy mode and ``learned`` routing.  Other formats and policy families are
rejected instead of being reconstructed by guesswork.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "leo-fast-policy-inference-benchmark-v1"
SUPPORTED_FORMATS = ("leo-fast-ddqn-v2",)
DEFAULT_BATCH_SIZES = (1,)
DEFAULT_WARMUP_S = 2.0
DEFAULT_ROUNDS = 5
DEFAULT_ITERATIONS = 1000
ROUND_CAP_S = 60.0
N_ACTIONS = 5


class BenchmarkError(RuntimeError):
    """The benchmark could not run; nothing is published."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentiles(samples: Sequence[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0}
    ordered = sorted(float(value) for value in samples)
    n = len(ordered)

    def q(probability: float) -> float:
        if n == 1:
            return ordered[0]
        position = probability * (n - 1)
        low = int(math.floor(position))
        high = int(math.ceil(position))
        if low == high:
            return ordered[low]
        fraction = position - low
        return ordered[low] * (1.0 - fraction) + ordered[high] * fraction

    mean_s = statistics.fmean(ordered)
    return {
        "n": n,
        "mean_s": mean_s,
        "sd_s": statistics.stdev(ordered) if n > 1 else 0.0,
        "p50_s": q(0.50),
        "p90_s": q(0.90),
        "p95_s": q(0.95),
        "p99_s": q(0.99),
        "min_s": ordered[0],
        "max_s": ordered[-1],
        "calls_per_s": (1.0 / mean_s) if mean_s > 0.0 else None,
    }


def _timed_round(
    fn: Callable[[], Any], iterations: int, cap_s: float
) -> tuple[list[float], bool, float]:
    samples: list[float] = []
    complete = True
    start = time.perf_counter()
    for _ in range(iterations):
        before = time.perf_counter()
        fn()
        after = time.perf_counter()
        samples.append(after - before)
        if after - start > cap_s:
            complete = False
            break
    return samples, complete, time.perf_counter() - start


def _null_baseline(iterations: int = 100_000) -> dict[str, Any]:
    def empty() -> None:
        return None

    start = time.perf_counter()
    for _ in range(iterations):
        empty()
    total = time.perf_counter() - start
    return {
        "iterations": iterations,
        "total_s": total,
        "per_call_s": total / iterations,
        "note": "empty Python call; a floor, not the full wrapper overhead",
    }


def _read_first(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _cgroup_dir() -> Path | None:
    """Return the process's own cgroup directory, not the hierarchy root."""
    text = _read_first(Path("/proc/self/cgroup"))
    if not text:
        return None
    for line in text.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, path = fields
        if hierarchy == "0" and controllers == "":
            return Path("/sys/fs/cgroup") / path.lstrip("/")
        if "cpu" in controllers.split(","):
            return Path("/sys/fs/cgroup/cpu") / path.lstrip("/")
    return None


def _cpu_stat(path: Path) -> dict[str, int] | None:
    text = _read_first(path)
    if not text:
        return None
    values: dict[str, int] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2:
            try:
                values[fields[0]] = int(fields[1])
            except ValueError:
                continue
    return values or None


def _cpu_pressure(path: Path) -> int | None:
    text = _read_first(path)
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("some "):
            for field in line.split()[1:]:
                if field.startswith("total="):
                    try:
                        return int(field[len("total=") :])
                    except ValueError:
                        return None
    return None


def _cgroup_candidates() -> list[Path]:
    candidates: list[Path] = []
    process = _cgroup_dir()
    if process is not None:
        candidates.append(process)
    for path in (
        Path("/sys/fs/cgroup"),
        Path("/sys/fs/cgroup/cpu"),
        Path("/sys/fs/cgroup/cpu,cpuacct"),
        Path("/sys/fs/cgroup/memory"),
    ):
        if path not in candidates:
            candidates.append(path)
    return candidates


def _first_read(candidates: Sequence[Path], name: str) -> tuple[Path | None, str | None]:
    for directory in candidates:
        value = _read_first(directory / name)
        if value is not None:
            return directory, value
    return None, None


def _cgroup_limits() -> dict[str, Any]:
    """Report the process cgroup's effective limits and throttling evidence."""
    candidates = _cgroup_candidates()
    quota_cores = None
    quota_source = None
    quota_dir = None
    for directory in candidates:
        cpu_max = _read_first(directory / "cpu.max")
        if cpu_max:
            fields = cpu_max.split()
            if len(fields) == 2 and fields[0] != "max":
                try:
                    quota_cores = int(fields[0]) / int(fields[1])
                    quota_source = "cgroup_v2:cpu.max"
                    quota_dir = directory
                    break
                except (ValueError, ZeroDivisionError):
                    pass
        quota_us = _read_first(directory / "cpu.cfs_quota_us")
        period_us = _read_first(directory / "cpu.cfs_period_us")
        if quota_us and period_us:
            try:
                if int(quota_us) > 0:
                    quota_cores = int(quota_us) / int(period_us)
                    quota_source = "cgroup_v1:cpu.cfs_quota_us"
                    quota_dir = directory
                    break
            except (ValueError, ZeroDivisionError):
                pass
    memory_dir, memory_limit = _first_read(candidates, "memory.max")
    if memory_limit in (None, "max"):
        memory_dir, memory_limit = _first_read(candidates, "memory.limit_in_bytes")
    memory_bytes = None
    if memory_limit not in (None, "max"):
        try:
            memory_bytes = int(memory_limit)
        except ValueError:
            pass
    stat_dir, _ = _first_read(candidates, "cpu.stat")
    pressure_dir, _ = _first_read(candidates, "cpu.pressure")
    if pressure_dir is not None:
        pressure_path = pressure_dir / "cpu.pressure"
        pressure_source = "cgroup"
    else:
        pressure_path = Path("/proc/pressure/cpu")
        pressure_source = "host_proc"
    pressure = _cpu_pressure(pressure_path)
    return {
        "path": str(quota_dir or stat_dir or (candidates[0] if candidates else Path("/sys/fs/cgroup"))),
        "cpu_quota_cores": quota_cores,
        "cpu_quota_source": quota_source,
        "memory_limit_bytes": memory_bytes,
        "memory_path": str(memory_dir) if memory_dir else None,
        "cpu_stat": _cpu_stat(stat_dir / "cpu.stat") if stat_dir else None,
        "cpu_stat_path": str(stat_dir / "cpu.stat") if stat_dir else None,
        "pressure_some_total_us": pressure,
        "pressure_path": str(pressure_path),
        "pressure_source": pressure_source,
    }


def _cpu_model() -> str | None:
    text = _read_first(Path("/proc/cpuinfo")) or ""
    for line in text.splitlines():
        heading, separator, value = line.partition(":")
        if separator and heading.strip().lower() in {"model name", "hardware"}:
            value = value.strip()
            if value and value != "-":
                return value
    try:
        result = subprocess.run(
            ["lscpu"], capture_output=True, text=True, check=False
        )
    except OSError:
        result = None
    if result is not None and result.returncode == 0:
        for line in result.stdout.splitlines():
            heading, separator, value = line.partition(":")
            if separator and heading.strip().lower() in {"model name", "hardware"}:
                value = value.strip()
                if value and value != "-":
                    return value
    return platform.processor() or platform.machine() or None


def _frequency_info() -> dict[str, Any]:
    base = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    return {
        "scaling_governor": _read_first(base / "scaling_governor"),
        "scaling_cur_freq_khz": _read_first(base / "scaling_cur_freq"),
        "cpuinfo_max_freq_khz": _read_first(base / "cpuinfo_max_freq"),
        "note": "cpu0 only; post-hoc snapshot, not a per-core trace",
    }


def _git_commit() -> str | None:
    root = Path(__file__).resolve().parent.parent
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _git_dirty() -> bool | None:
    root = Path(__file__).resolve().parent.parent
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def _load_average() -> list[float] | None:
    try:
        return list(os.getloadavg())
    except (AttributeError, OSError):
        return None


def _warm_up(fn: Callable[[], Any], warmup_s: float) -> int:
    calls = 0
    start = time.perf_counter()
    while time.perf_counter() - start < warmup_s:
        fn()
        calls += 1
    return calls


def _measure_many(
    workloads: Mapping[str, Callable[[], Any]],
    *,
    warmup_s: float,
    rounds: int,
    iterations: int,
    cap_s: float,
    discard_first_round: bool = True,
) -> dict[str, dict[str, Any]]:
    warmup_calls = {name: _warm_up(fn, warmup_s) for name, fn in workloads.items()}
    per_round: dict[str, list[dict[str, Any]]] = {name: [] for name in workloads}
    samples: dict[str, list[float]] = {name: [] for name in workloads}
    discard = 1 if discard_first_round and rounds > 1 else 0
    names = list(workloads)
    for round_index in range(rounds):
        offset = round_index % len(names)
        for name in names[offset:] + names[:offset]:
            fn = workloads[name]
            values, complete, wall_s = _timed_round(fn, iterations, cap_s)
            per_round[name].append(
                {
                    "samples": len(values),
                    "wall_s": wall_s,
                    "complete": complete,
                    "stats": _percentiles(values),
                }
            )
            if complete and round_index >= discard:
                samples[name].extend(values)
    results: dict[str, dict[str, Any]] = {}
    for name in workloads:
        incomplete = [
            index
            for index, item in enumerate(per_round[name])
            if not item["complete"]
        ]
        if incomplete:
            raise BenchmarkError(
                f"round(s) {incomplete} for {name} exceeded the round cap; "
                "refusing a partial report"
            )
        if not samples[name]:
            raise BenchmarkError(
                f"no complete measurement round for {name}; increase the round "
                "cap or reduce --iterations"
            )
        joined = _percentiles(samples[name])
        round_means = [
            item["stats"]["mean_s"]
            for index, item in enumerate(per_round[name])
            if item["complete"] and index >= discard
        ]
        round_cv = (
            statistics.stdev(round_means) / statistics.fmean(round_means)
            if len(round_means) > 1 and statistics.fmean(round_means) > 0
            else 0.0
        )
        results[name] = {
            "warmup_s": float(warmup_s),
            "warmup_calls": warmup_calls[name],
            "rounds": rounds,
            "iterations": iterations,
            "round_cap_s": cap_s,
            "discarded_rounds": discard,
            "per_round": per_round[name],
            "complete_rounds": sum(1 for item in per_round[name] if item["complete"]),
            "round_mean_s": round_means,
            "round_cv": round_cv,
            "stats": joined,
        }
    return results


def _checkpoint_payload(path: Path) -> Mapping[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise BenchmarkError(
            "PyTorch is required for the policy inference benchmark"
        ) from exc
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise BenchmarkError(f"cannot load checkpoint {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise BenchmarkError("checkpoint root must be a mapping")
    if payload.get("format") not in SUPPORTED_FORMATS:
        raise BenchmarkError(
            f"unsupported checkpoint format {payload.get('format')!r}"
        )
    return payload


def _model_metadata(payload: Mapping[str, Any]) -> dict[str, Any]:
    model = dict(payload.get("model") or {})
    # The checkpoint carries this as provenance, not as a config field.
    model.pop("observation_semantics", None)
    if "observation" not in model:
        raise BenchmarkError("checkpoint model is missing observation")
    if model["observation"] != payload.get("observation"):
        raise BenchmarkError(
            "checkpoint observation and model.observation disagree"
        )
    if model.get("scope") != payload.get("scope"):
        raise BenchmarkError("checkpoint scope and model.scope disagree")
    if "policy_mode" not in model:
        raise BenchmarkError("checkpoint model is missing policy_mode")
    return model


def _config_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("format") != "leo-fast-ddqn-v2":
        raise BenchmarkError(
            "only leo-fast-ddqn-v2 checkpoints are supported; "
            f"got {payload.get('format')!r}"
        )
    options = dict(payload.get("options") or {})
    routing = options.get("routing", "learned")
    if routing != "learned":
        raise BenchmarkError(
            f"only learned routing is supported; got {routing!r}"
        )
    model = _model_metadata(payload)
    if model["observation"] != "edge_tree":
        raise BenchmarkError(
            "only edge_tree checkpoints are supported; "
            f"got {model['observation']!r}"
        )
    if model.get("scope") != "shared":
        raise BenchmarkError(
            f"only shared scope is supported; got {model.get('scope')!r}"
        )
    if model.get("policy_mode") != "q_greedy":
        raise BenchmarkError(
            "only q_greedy policies are supported; "
            f"got {model.get('policy_mode')!r}"
        )
    learning = {
        "mode": "frozen",
        "model": model,
        "edge_aux_weight": float(options.get("edge_aux_weight", 0.0)),
        "edge_switch_penalty": float(options.get("edge_switch_penalty", 0.0)),
        "edge_munchausen_tau": float(options.get("edge_munchausen_tau", 0.0)),
        "edge_popart_beta": float(options.get("edge_popart_beta", 0.0)),
    }
    return {
        "orbit": {"satellites": int(payload["satellites"]), "planes": 1},
        "routing": routing,
        "learning": learning,
        "seed": 0,
    }


def _load_trainer(checkpoint: Path) -> tuple[Any, Mapping[str, Any]]:
    from leo_fast.trainer import PyTorchDDQNTrainer

    payload = _checkpoint_payload(checkpoint)
    config = _config_from_payload(payload)
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    trainer.load_checkpoint(checkpoint)
    return trainer, payload


def _row_width(trainer: Any) -> int:
    from leo_fast.models import EDGE_ROW_WIDTH, EDGE_ROW_WIDTH_ROBUST

    return EDGE_ROW_WIDTH_ROBUST if trainer.edge_robust_agg else EDGE_ROW_WIDTH


def _observation_batch(
    trainer: Any, batch_size: int, seed: int, profile: str = "uniform"
) -> Any:
    import numpy as np

    width = int(trainer._input_width)
    if profile == "uniform":
        rng = np.random.default_rng(seed)
        return rng.uniform(0.0, 1.0, size=(batch_size, width)).astype(np.float32)
    row_width = _row_width(trainer)
    if width != 4 * row_width:
        raise BenchmarkError("edge_tree observation width is not 4 rows")
    if profile not in ("healthy", "degraded"):
        raise BenchmarkError(f"unknown observation profile {profile!r}")
    rows = np.full((batch_size, 4, row_width), 0.5, dtype=np.float32)
    rows[:, :, 0] = 1.0
    rows[:, :, 6] = 1.0
    if profile == "degraded":
        rows[:, 0, 0] = 0.0
    return rows.reshape(batch_size, width)


def _ood_gate_values(trainer: Any, observations: Any) -> list[float]:
    from leo_fast.models import edge_ood_gate_values

    gate = edge_ood_gate_values(
        observations,
        row_width=_row_width(trainer),
        ood_gate=trainer.edge_kl_ood_gate,
    )
    return [float(value) for value in gate]


def _mask_patterns(legal: Any) -> dict[str, int]:
    patterns: list[str] = []
    for row in legal:
        if row[0] and not row[1:].any():
            patterns.append("deliver_only")
        elif not row[0] and row[1:].all():
            patterns.append("edges_only")
        elif row.all():
            patterns.append("all_legal")
        elif row[0] and row[1:].any():
            patterns.append("deliver_plus_edges")
        else:
            patterns.append("partial_edges")
    return dict(Counter(patterns))


def _legal_masks(batch_size: int) -> Any:
    import numpy as np

    legal = np.zeros((batch_size, N_ACTIONS), dtype=np.bool_)
    for index in range(batch_size):
        mode = (index + 1) % 4
        if mode == 0:
            legal[index, 0] = True
        elif mode == 1:
            legal[index, 1:] = True
        elif mode == 2:
            legal[index, 0] = True
            legal[index, 1] = True
            legal[index, 2] = True
            legal[index, 4] = True
        else:
            legal[index, :] = True
    return legal


def _sat_ids(trainer: Any, batch_size: int) -> Any:
    import numpy as np

    if trainer.scope == "shared":
        return np.zeros(batch_size, dtype=np.int64)
    return np.arange(batch_size, dtype=np.int64) % int(trainer.satellites)


def _weight_snapshot(trainer: Any) -> dict[str, list[Any]]:
    torch = trainer.torch
    with torch.no_grad():
        return {
            "online": [
                network.flat_tensor().detach().cpu().clone()
                for network in trainer._online
            ],
            "target": [
                network.flat_tensor().detach().cpu().clone()
                for network in trainer._target
            ],
            "popart_mu": [
                value.detach().cpu().clone() for value in getattr(trainer, "_popart_mu", ())
            ],
            "popart_sigma": [
                value.detach().cpu().clone()
                for value in getattr(trainer, "_popart_sigma", ())
            ],
        }


def _state_unchanged(before: Mapping[str, list[Any]], after: Mapping[str, list[Any]]) -> bool:
    for name in before:
        left = before[name]
        right = after[name]
        if len(left) != len(right):
            return False
        if any(not bool((a == b).all()) for a, b in zip(left, right, strict=True)):
            return False
    return True


def _model_summary(
    trainer: Any, payload: Mapping[str, Any], checkpoint: Path
) -> dict[str, Any]:
    options = payload.get("options") or {}
    model = payload.get("model") or {}
    agent_count = 1 if trainer.scope == "shared" else int(trainer.satellites)
    return {
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "sha256": _sha256(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "format": payload.get("format"),
        },
        "model": {
            "observation": trainer.observation,
            "scope": trainer.scope,
            "satellites": int(trainer.satellites),
            "policy_mode": trainer.policy_mode,
            "hidden1": model.get("hidden1"),
            "hidden2": model.get("hidden2"),
            "edge_two_hop": bool(model.get("edge_two_hop", False)),
            "edge_robust_agg": bool(model.get("edge_robust_agg", False)),
            "edge_kl_alpha": float(model.get("edge_kl_alpha", 0.0)),
            "edge_kl_ood_gate": float(model.get("edge_kl_ood_gate", 1.0)),
            "edge_aux_weight": float(options.get("edge_aux_weight", 0.0)),
            "edge_popart_beta": float(options.get("edge_popart_beta", 0.0)),
            "edge_munchausen_tau": float(options.get("edge_munchausen_tau", 0.0)),
            "input_width": int(trainer._input_width),
            "parameters": int(trainer.weight_stride) * agent_count,
        },
    }


def run_benchmark(
    checkpoint: Path,
    *,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    warmup_s: float = DEFAULT_WARMUP_S,
    rounds: int = DEFAULT_ROUNDS,
    iterations: int = DEFAULT_ITERATIONS,
    threads: int = 1,
    seed: int = 0,
    cap_s: float = ROUND_CAP_S,
    argv: Sequence[str] | None = None,
    training_source_commit: str | None = None,
    observation_profile: str = "uniform",
) -> dict[str, Any]:
    if not checkpoint.is_file():
        raise BenchmarkError(f"checkpoint does not exist: {checkpoint}")
    if not batch_sizes or any(int(value) <= 0 for value in batch_sizes):
        raise BenchmarkError("batch sizes must be positive integers")
    if warmup_s < 0 or rounds <= 0 or iterations <= 0 or threads <= 0:
        raise BenchmarkError("warmup_s/rounds/iterations/threads are out of range")

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    try:
        import torch
    except ImportError as exc:
        raise BenchmarkError(
            "PyTorch is required for the policy inference benchmark"
        ) from exc

    torch.set_num_threads(int(threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    cgroup_before = _cgroup_limits()
    benchmark_commit = _git_commit()
    benchmark_dirty = _git_dirty()
    script_sha256 = _sha256(Path(__file__).resolve())
    try:
        trainer, payload = _load_trainer(checkpoint)
    except (KeyError, TypeError, ValueError) as exc:
        raise BenchmarkError(
            f"cannot rebuild the trainer from {checkpoint}: {exc}"
        ) from exc
    before = _weight_snapshot(trainer)
    summary = _model_summary(trainer, payload, checkpoint)
    call_overhead = _null_baseline()

    results: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        observations = _observation_batch(
            trainer, int(batch_size), seed, observation_profile
        )
        legal = _legal_masks(int(batch_size))
        sat_ids = _sat_ids(trainer, int(batch_size))
        inputs.append(
            {
                "batch_size": int(batch_size),
                "observation_profile": observation_profile,
                "observation_count": int(batch_size),
                "seed": int(seed),
                "legal_mask_patterns": _mask_patterns(legal),
                "ood_gate_values": sorted(set(_ood_gate_values(trainer, observations))),
            }
        )
        workloads = {
            "q_values": lambda: trainer.q_values(observations, sat_ids),
            "greedy_actions": lambda: trainer.greedy_actions(
                observations, legal, sat_ids
            ),
        }
        if trainer.scope == "shared":
            def raw_forward():
                tensor = torch.from_numpy(observations)
                with torch.inference_mode():
                    values = trainer._online[0](tensor)
                    if trainer._popart:
                        values = trainer._to_real_q(
                            values,
                            trainer._popart_mu[0],
                            trainer._popart_sigma[0],
                        )
                return values

            workloads["module_forward_from_numpy"] = raw_forward
        measurements = _measure_many(
            workloads,
            warmup_s=float(warmup_s),
            rounds=int(rounds),
            iterations=int(iterations),
            cap_s=float(cap_s),
        )
        for workload_name, measurement in measurements.items():
            measurement["batch_size"] = int(batch_size)
            measurement["workload"] = workload_name
            mean_s = measurement["stats"].get("mean_s")
            measurement["observations_per_s"] = (
                None
                if not mean_s
                else int(batch_size) / mean_s
            )
            results.append(measurement)

    after = _weight_snapshot(trainer)
    if not _state_unchanged(before, after):
        raise BenchmarkError("policy weights changed during the benchmark")

    cgroup_after = _cgroup_limits()
    cgroup = dict(cgroup_after)
    cgroup["before"] = cgroup_before
    cgroup["after"] = cgroup_after
    before_stat = cgroup_before.get("cpu_stat") or {}
    after_stat = cgroup_after.get("cpu_stat") or {}
    def stat_delta(key: str) -> int | None:
        before_value = before_stat.get(key)
        after_value = after_stat.get(key)
        if before_value is None or after_value is None:
            return None
        return after_value - before_value

    cgroup["nr_throttled_delta"] = stat_delta("nr_throttled")
    cgroup["throttled_time_ns_delta"] = stat_delta("throttled_time")
    throttled_usec = stat_delta("throttled_usec")
    throttled_ns = cgroup["throttled_time_ns_delta"]
    cgroup["throttled_usec_delta"] = (
        throttled_usec
        if throttled_usec is not None
        else (throttled_ns // 1000 if throttled_ns is not None else None)
    )
    before_pressure = cgroup_before.get("pressure_some_total_us")
    after_pressure = cgroup_after.get("pressure_some_total_us")
    cgroup["pressure_some_us_delta"] = (
        after_pressure - before_pressure
        if after_pressure is not None and before_pressure is not None
        else None
    )

    return {
        "schema": SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": summary["checkpoint"],
        "model": summary["model"],
        "call_overhead": call_overhead,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_model": _cpu_model(),
            "frequency": _frequency_info(),
            "host_cpu_count": os.cpu_count(),
            "cgroup": cgroup,
            "device": "cpu",
            "threads": int(threads),
            "effective_torch_threads": torch.get_num_threads(),
            "training_source_commit": training_source_commit,
            "benchmark_source_commit": benchmark_commit,
            "benchmark_worktree_dirty": benchmark_dirty,
            "benchmark_script_sha256": script_sha256,
            "load_average": _load_average(),
            "timer": "time.perf_counter",
        },
        "method": {
            "warmup_s": float(warmup_s),
            "rounds": int(rounds),
            "iterations": int(iterations),
            "discard_first_round": True,
            "batch_sizes": [int(value) for value in batch_sizes],
            "seed": int(seed),
            "argv": list(argv) if argv is not None else None,
            "observation_profile": observation_profile,
            "observation_source": "deterministic_synthetic_" + observation_profile,
            "observation_note": (
                "Synthetic batch of the checkpoint's exact input width; not a "
                "captured simulation state.  Profiles are uniform, healthy "
                "(four alive edges above the 0.85 rate threshold) and degraded "
                "(one dead edge)."
            ),
            "legal_mask": "deterministic_mixed_cover",
            "observations_per_s_note": (
                "batch_size / mean_s; at batch=1 this equals calls_per_s."
            ),
            "workload_scope": {
                "q_values": (
                    "prebuilt NumPy observation + sat_ids -> NumPy Q; includes "
                    "public checks, PopArt de-normalization when enabled, and "
                    "the output copy."
                ),
                "greedy_actions": (
                    "prebuilt NumPy observation + legal mask -> int64 action; "
                    "includes q_values, the edge prior/OOD gate, and legal "
                    "argmax."
                ),
                "module_forward_from_numpy": (
                    "NumPy observation -> Torch Q; includes torch.from_numpy "
                    "and inference_mode, and PopArt when enabled; excludes the "
                    "public checks and the final .cpu().numpy() copy."
                ),
            },
            "scope": (
                "V2.7 edge_tree/shared/q_greedy/learned checkpoint; public "
                "Python q_values/greedy_actions on the loaded online network.  "
                "Observation construction and the C++/Python boundary are "
                "excluded."
            ),
        },
        "inputs": inputs,
        "results": results,
        "limits": [
            "Host/VM CPU measurement, not on-board satellite hardware.",
            "host_cpu_count is the host's nproc; cgroup.cpu_quota_cores is the "
            "process cgroup's effective limit.  cpu.stat and PSI deltas are "
            "recorded with their sampling paths and scopes.",
            "Synthetic observations; the reported cost is conditional on the "
            "recorded input profile and does not include observation "
            "construction.",
            "This is the Python reference API, not a hardware/FLOP roofline "
            "and not an on-board claim.",
            "greedy_actions includes the edge prior and legal-action argmax; "
            "q_values is the public wrapper around the module forward.",
            "module_forward_from_numpy includes torch.from_numpy but excludes "
            "the public q_values checks and the final .cpu().numpy() copy.",
            "Python greedy_actions always computes Q; the native choose path "
            "may return through a fast path.  Use inference_probe for a native "
            "forward/choose measurement.",
            "No independent process repeats or between-process confidence "
            "interval inside this CLI; run it N times for that.",
            "Pooled percentiles are descriptive over autocorrelated samples; "
            "round_mean_s and round_cv are the stability check.",
            "Only V2.7 leo-fast-ddqn-v2 edge_tree/shared/q_greedy/learned "
            "checkpoints are supported; other checkpoints are rejected.",
            "call_overhead is a diagnostic empty-call floor and is not "
            "subtracted from the reported latency.",
        ],
    }


def _validate_destination(destination: Path, checkpoint: Path) -> Path:
    destination = destination.resolve()
    checkpoint = checkpoint.resolve()
    if destination == checkpoint:
        raise BenchmarkError("output must not be the checkpoint itself")
    if destination.is_dir():
        raise BenchmarkError(f"output is a directory: {destination}")
    if destination.exists():
        raise BenchmarkError(f"output already exists: {destination}")
    return destination


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise BenchmarkError(f"output already exists: {path}") from exc
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure trained-policy inference cost from a checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-sizes", default="1")
    parser.add_argument("--warmup-s", type=float, default=DEFAULT_WARMUP_S)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--observation-profile",
        choices=("uniform", "healthy", "degraded"),
        default="uniform",
    )
    parser.add_argument(
        "--training-source-commit", "--source-commit", dest="training_source_commit",
        default=None,
    )
    args = parser.parse_args(argv)
    effective_argv = list(sys.argv[1:] if argv is None else argv)

    try:
        batch_sizes = tuple(
            int(value) for value in str(args.batch_sizes).split(",") if value.strip()
        )
        destination = _validate_destination(args.out, args.checkpoint)
        result = run_benchmark(
            args.checkpoint,
            batch_sizes=batch_sizes,
            warmup_s=args.warmup_s,
            rounds=args.rounds,
            iterations=args.iterations,
            threads=args.threads,
            seed=args.seed,
            argv=effective_argv,
            training_source_commit=args.training_source_commit,
            observation_profile=args.observation_profile,
        )
        _write_json(destination, result)
    except (BenchmarkError, KeyError, TypeError, ValueError) as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 2

    print(f"wrote {destination}")
    for item in result["results"]:
        stats = item["stats"]
        if stats.get("n"):
            print(
                f"batch={item['batch_size']} {item['workload']}: "
                f"mean={stats['mean_s'] * 1e3:.3f}ms "
                f"p95={stats['p95_s'] * 1e3:.3f}ms "
                f"p99={stats['p99_s'] * 1e3:.3f}ms"
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
