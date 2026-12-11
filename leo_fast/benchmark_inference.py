"""Measure trained-policy inference cost from a complete checkpoint.

This is a host-CPU measurement of the public Python inference API:

* ``q_values``       observation batch -> Q(s, .)
* ``greedy_actions`` observation batch -> legal action (includes the edge prior)

It deliberately does not rebuild observations from a simulation.  The
observation batch is deterministic and synthetic, with the exact width the
checkpoint expects.  The number is therefore a model-forward cost, not a full
kernel-decision cost; observation construction and the C++/Python boundary are
outside this benchmark.

The checkpoint is loaded through the same ``PyTorchDDQNTrainer`` path used by
frozen evaluation, and the benchmark asserts that its weights are unchanged
after every measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "leo-fast-policy-inference-benchmark-v1"
SUPPORTED_FORMATS = ("leo-fast-ddqn-v1", "leo-fast-ddqn-v2")
DEFAULT_BATCH_SIZES = (1,)
DEFAULT_WARMUP = 100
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


def _cgroup_limits() -> dict[str, Any]:
    """Report the container's effective limits, not the host's nproc."""
    quota_cores = None
    quota_source = None
    cpu_max = _read_first(Path("/sys/fs/cgroup/cpu.max"))
    if cpu_max:
        fields = cpu_max.split()
        if len(fields) == 2 and fields[0] != "max":
            try:
                quota_cores = int(fields[0]) / int(fields[1])
                quota_source = "cgroup_v2:cpu.max"
            except (ValueError, ZeroDivisionError):
                pass
    if quota_cores is None:
        quota_us = _read_first(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
        period_us = _read_first(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
        if quota_us and period_us and int(quota_us) > 0:
            try:
                quota_cores = int(quota_us) / int(period_us)
                quota_source = "cgroup_v1:cpu.cfs_quota_us"
            except (ValueError, ZeroDivisionError):
                pass
    memory_limit = _read_first(Path("/sys/fs/cgroup/memory.max"))
    if memory_limit in (None, "max"):
        memory_limit = _read_first(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    memory_bytes = None
    if memory_limit not in (None, "max"):
        try:
            memory_bytes = int(memory_limit)
        except ValueError:
            pass
    return {
        "cpu_quota_cores": quota_cores,
        "cpu_quota_source": quota_source,
        "memory_limit_bytes": memory_bytes,
    }


def _measure(
    fn: Callable[[], Any],
    *,
    warmup: int,
    rounds: int,
    iterations: int,
    cap_s: float,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    per_round: list[dict[str, Any]] = []
    all_samples: list[float] = []
    for _ in range(rounds):
        samples, complete, wall_s = _timed_round(fn, iterations, cap_s)
        per_round.append(
            {
                "samples": len(samples),
                "wall_s": wall_s,
                "complete": complete,
                "stats": _percentiles(samples),
            }
        )
        if complete:
            all_samples.extend(samples)
    joined = _percentiles(all_samples)
    return {
        "warmup": warmup,
        "rounds": rounds,
        "iterations": iterations,
        "round_cap_s": cap_s,
        "per_round": per_round,
        "complete_rounds": sum(1 for item in per_round if item["complete"]),
        "stats": joined,
    }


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
    model.setdefault("policy_mode", "q_greedy")
    return model


def _config_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    options = dict(payload.get("options") or {})
    routing = options.get("routing", "learned")
    if routing == "primal_cvar":
        raise BenchmarkError(
            "Primal-CVaR checkpoints are not supported by this benchmark yet"
        )
    model = _model_metadata(payload)
    return {
        "orbit": {"satellites": int(payload["satellites"]), "planes": 1},
        "routing": routing,
        "learning": {
            "mode": "frozen",
            "model": model,
            "edge_aux_weight": float(options.get("edge_aux_weight", 0.0)),
            "edge_switch_penalty": float(options.get("edge_switch_penalty", 0.0)),
            "edge_munchausen_tau": float(options.get("edge_munchausen_tau", 0.0)),
            "edge_popart_beta": float(options.get("edge_popart_beta", 0.0)),
        },
        "seed": 0,
    }


def _load_trainer(checkpoint: Path) -> tuple[Any, Mapping[str, Any]]:
    from leo_fast.trainer import PyTorchDDQNTrainer

    payload = _checkpoint_payload(checkpoint)
    config = _config_from_payload(payload)
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    trainer.load_checkpoint(checkpoint)
    return trainer, payload


def _observation_batch(trainer: Any, batch_size: int, seed: int) -> Any:
    import numpy as np

    width = int(trainer._input_width)
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(batch_size, width)).astype(np.float32)


def _legal_masks(batch_size: int) -> Any:
    import numpy as np

    legal = np.ones((batch_size, N_ACTIONS), dtype=np.bool_)
    if batch_size > 1:
        half = batch_size // 2
        legal[:half, 0] = True
        legal[:half, 1:] = False
        legal[half:, 0] = False
        legal[half:, 1:] = True
    else:
        legal[0, 0] = False
    return legal


def _sat_ids(trainer: Any, batch_size: int) -> Any:
    import numpy as np

    if trainer.scope == "shared":
        return np.zeros(batch_size, dtype=np.int64)
    return np.arange(batch_size, dtype=np.int64) % int(trainer.satellites)


def _model_summary(
    trainer: Any, payload: Mapping[str, Any], checkpoint: Path
) -> dict[str, Any]:
    options = payload.get("options") or {}
    model = payload.get("model") or {}
    agent_count = 1 if trainer.scope == "shared" else int(trainer.satellites)
    return {
        "checkpoint": {
            "path": str(checkpoint),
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
    warmup: int = DEFAULT_WARMUP,
    rounds: int = DEFAULT_ROUNDS,
    iterations: int = DEFAULT_ITERATIONS,
    threads: int = 1,
    seed: int = 0,
    cap_s: float = ROUND_CAP_S,
) -> dict[str, Any]:
    if not checkpoint.is_file():
        raise BenchmarkError(f"checkpoint does not exist: {checkpoint}")
    if not batch_sizes or any(int(value) <= 0 for value in batch_sizes):
        raise BenchmarkError("batch sizes must be positive integers")
    if warmup < 0 or rounds <= 0 or iterations <= 0 or threads <= 0:
        raise BenchmarkError("warmup/rounds/iterations/threads are out of range")

    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    import torch

    torch.set_num_threads(int(threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    trainer, payload = _load_trainer(checkpoint)
    before = trainer.export_flat_weights().copy()
    summary = _model_summary(trainer, payload, checkpoint)
    call_overhead = _null_baseline()

    results: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        observations = _observation_batch(trainer, int(batch_size), seed)
        legal = _legal_masks(int(batch_size))
        sat_ids = _sat_ids(trainer, int(batch_size))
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

            workloads["network_forward_raw"] = raw_forward
        for workload_name, fn in workloads.items():
            measurement = _measure(
                fn,
                warmup=int(warmup),
                rounds=int(rounds),
                iterations=int(iterations),
                cap_s=float(cap_s),
            )
            measurement["batch_size"] = int(batch_size)
            measurement["workload"] = workload_name
            mean_s = measurement["stats"].get("mean_s")
            measurement["net_mean_s"] = (
                None if mean_s is None else max(0.0, mean_s - call_overhead["per_call_s"])
            )
            measurement["observations_per_s"] = (
                None
                if not mean_s
                else int(batch_size) / mean_s
            )
            results.append(measurement)

    after = trainer.export_flat_weights()
    if not (before == after).all():
        raise BenchmarkError("policy weights changed during the benchmark")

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
            "host_cpu_count": os.cpu_count(),
            "cgroup": _cgroup_limits(),
            "device": "cpu",
            "threads": int(threads),
            "timer": "time.perf_counter",
        },
        "method": {
            "warmup": int(warmup),
            "rounds": int(rounds),
            "iterations": int(iterations),
            "batch_sizes": [int(value) for value in batch_sizes],
            "seed": int(seed),
            "observation_source": "deterministic_uniform_synthetic",
            "observation_note": (
                "Uniform [0,1) batch of the checkpoint's exact input width; "
                "not a captured simulation state."
            ),
            "legal_mask": "deterministic_mixed",
            "scope": (
                "public Python q_values/greedy_actions on the loaded online "
                "network; excludes observation construction and the "
                "C++/Python boundary."
            ),
        },
        "results": results,
        "limits": [
            "Host/VM CPU measurement, not on-board satellite hardware.",
            "host_cpu_count is the host's nproc; cgroup.cpu_quota_cores is the "
            "container's effective limit and governs contention.",
            "Synthetic observations; the model forward cost is representative "
            "but does not include observation construction.",
            "greedy_actions includes the edge prior and legal-action argmax; "
            "q_values is the bare model forward plus the public wrapper.",
            "network_forward_raw is an internal PyTorch-only lower bound; it "
            "excludes the public q_values checks and the numpy conversion.",
            "call_overhead is an empty Python call floor, not the full wrapper "
            "overhead; net_mean_s subtracts only that floor.",
        ],
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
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
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch-sizes", default="1")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        batch_sizes = tuple(
            int(value) for value in str(args.batch_sizes).split(",") if value.strip()
        )
        result = run_benchmark(
            args.checkpoint,
            batch_sizes=batch_sizes,
            warmup=args.warmup,
            rounds=args.rounds,
            iterations=args.iterations,
            threads=args.threads,
            seed=args.seed,
        )
        destination = args.out
        if destination is None:
            destination = args.checkpoint.with_name(
                args.checkpoint.stem + ".inference-benchmark.json"
            )
        _write_json(destination, result)
    except BenchmarkError as exc:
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
