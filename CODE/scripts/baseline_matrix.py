"""Parallel train/validation/test matrix for the four retained baseline arms."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

from CODE.scripts.ddqn_baseline import (
    ALGORITHMS, LEARNERS, _json_write, _sha,
)

TRAIN_SCENE = "pressure_corridor_switch_fast_mid"
TRAIN_LOAD = "overload"
TRAIN_SEEDS = (201, 202, 203)
VALIDATION_SEEDS = (901, 902)
TEST_SEEDS = (41, 42)
CHECKPOINT_ROUNDS = (1, 2, 3)
LOAD_SWEEP_SCENE = "pressure_corridor_switch_fast_mid"
LOAD_SWEEP_LOADS = ("light", "medium", "edge", "overload")
_PROGRESS_LOCK = threading.Lock()

# The seven retained scenarios preserve the paired external-world contracts:
# E01/E02 share one trace; E04/E05 share offered bits and emission timing.
SCENARIOS = {
    "E01": {"scene": "pressure_corridor_switch_fast_165", "load": "overload", "age_ms": 20.0, "seeds": (41, 42, 43)},
    "E02": {"scene": "pressure_corridor_switch_fast_165", "load": "overload", "age_ms": 50.0, "seeds": (41, 42, 43)},
    "E03": {"scene": "pressure_corridor_switch_fast_mid", "load": "overload", "age_ms": 50.0, "seeds": (45, 46)},
    "E04": {"scene": "pressure", "load": "overload", "age_ms": 50.0, "seeds": (47,)},
    "E05": {"scene": "pressure_separated", "load": "overload", "age_ms": 50.0, "seeds": (47,)},
    "E06": {"scene": "pressure_corridor_switch_irregular_165", "load": "overload", "age_ms": 50.0, "seeds": (48, 49)},
    "E07": {"scene": "light", "load": "light", "age_ms": 50.0, "seeds": (50,)},
}


def _release_root() -> Path:
    tmpdir = os.environ.get("TMPDIR")
    if not tmpdir:
        raise ValueError("TMPDIR is required inside a release run")
    root = Path(tmpdir).resolve().parent
    if not (root / "run-manifest.json").is_file():
        raise ValueError("expected a T1 release-run directory")
    return root


def _cell_identity(algorithm: str, mode: str, seed: int, scene: str,
                   load: str, age_ms: float | None, checkpoint_sha: str | None) -> dict:
    return {
        "algorithm": algorithm, "mode": mode, "seed": int(seed),
        "scene": scene, "load": load,
        "age_target_ms": None if age_ms is None else float(age_ms),
        "checkpoint_sha256": checkpoint_sha,
    }


def _cell_path(root: Path, stage: str, identity: dict) -> Path:
    bits = [stage, identity["algorithm"], identity["scene"], identity["load"]]
    if identity.get("age_target_ms") is not None:
        bits.append(f"aoi{int(round(identity['age_target_ms']))}")
    bits.append(f"s{identity['seed']}")
    return root.joinpath(*bits)


def _identity_matches(summary: dict, identity: dict) -> bool:
    for key in ("algorithm", "mode", "scenario", "load"):
        if summary.get(key) != identity.get(
                { "scenario": "scene" }.get(key, key)):
            # scenario is the baseline summary's scene label
            if key == "scenario" and summary.get(key) == identity["scene"]:
                continue
            return False
    if int(summary.get("environment_seed", -1)) != identity["seed"]:
        return False
    if summary.get("age_target_ms") != identity["age_target_ms"]:
        return False
    if identity["mode"] != "train"             and summary.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
        return False
    return bool(summary.get("natural_end") and summary.get("conservation_ok"))


def _run_cell(root: Path, identity: dict, *, threads: int,
              evidence_mode: str, checkpoint: Path | None = None,
              metadata: Path | None = None,
              resume: Path | None = None, timeout_s: int = 3600) -> dict:
    cell = _cell_path(root, identity["mode"], identity)
    summary_path = cell / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if _identity_matches(summary, identity):
            return summary
        target = cell.with_name(f"{cell.name}.failed-{int(time.time() * 1000)}")
        cell.rename(target)
        _json_write(target / "identity-mismatch.json", identity)
    if cell.exists():
        target = cell.with_name(f"{cell.name}.failed-{int(time.time() * 1000)}")
        cell.rename(target)
    cell.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "CODE.scripts.ddqn_baseline",
        "--algorithm", identity["algorithm"], "--mode", identity["mode"],
        "--seed", str(identity["seed"]), "--train-seed", "11",
        "--threads", str(threads), "--output-dir", str(cell),
        "--scene", identity["scene"], "--load", identity["load"],
        "--evidence-mode", evidence_mode,
    ]
    if identity["age_target_ms"] is not None:
        command += ["--age-target-ms", str(identity["age_target_ms"])]
    if checkpoint is not None:
        command += ["--checkpoint", str(checkpoint), "--metadata", str(metadata)]
    if resume is not None:
        command += ["--resume-dir", str(resume)]
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS"):
        env[key] = str(threads)
    env["TF_NUM_INTEROP_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    started = time.time()
    result = subprocess.run(
        command, cwd=Path.cwd(), env=env, capture_output=True,
        text=True, timeout=timeout_s)
    (cell / "stdout.log").write_text(result.stdout, encoding="utf-8")
    (cell / "stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"cell failed ({result.returncode}): {' '.join(command)}\n{result.stderr[-4000:]}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["wall_seconds"] = time.time() - started
    _json_write(summary_path, summary)
    with _PROGRESS_LOCK:
        progress_path = root / "progress.jsonl"
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                **identity,
                "cell": str(cell),
                "pdr": summary.get("pdr"),
                "wall_seconds": summary["wall_seconds"],
                "completed_at": time.time(),
            }, sort_keys=True, separators=(",", ":")) + "\n")
        completed = sum(
            1 for path in root.rglob("summary.json")
            if ".failed-" not in str(path))
        _json_write(root / "progress.json", {
            "completed_cells": completed,
            "updated_at": time.time(),
        })
    return summary


def _score(summary: dict) -> float:
    pdr = summary.get("pdr")
    p99 = summary.get("p99_latency_s")
    if pdr is None or p99 is None:
        return float("-inf")
    return float(pdr) - 0.01 * float(p99)


def _train_algorithm(root: Path, algorithm: str, *, threads: int,
                     evidence_mode: str, timeout_s: int) -> dict:
    rounds = []
    resume = None
    for round_no, env_seed in zip(CHECKPOINT_ROUNDS, TRAIN_SEEDS):
        identity = _cell_identity(
            algorithm, "train", env_seed, TRAIN_SCENE, TRAIN_LOAD, 50.0, None)
        cell = _cell_path(root, "train", identity)
        summary = _run_cell(
            root, identity, threads=threads, evidence_mode=evidence_mode,
            resume=resume, timeout_s=timeout_s)
        checkpoint = cell / "sim" / "ddqn" / "online.keras"
        metadata = cell / "sim" / "ddqn" / "metadata.json"
        if not checkpoint.is_file() or not metadata.is_file():
            raise RuntimeError(f"round {round_no} did not produce a checkpoint")
        resume = cell / "sim" / "ddqn" / "resume"
        rounds.append({
            "round": round_no, "environment_seed": env_seed,
            "summary": str(cell / "summary.json"),
            "checkpoint": str(checkpoint), "metadata": str(metadata),
            "checkpoint_sha256": _sha(checkpoint),
            "train_steps": summary.get("learning", {}).get("train_steps"),
            "transitions": summary.get("learning", {}).get("transitions"),
            "last_loss": summary.get("learning", {}).get("last_loss"),
            "pdr": summary.get("pdr"),
        })
        tasks = []
        for val_seed in VALIDATION_SEEDS:
            val_identity = _cell_identity(
                algorithm, "validation", val_seed, TRAIN_SCENE, TRAIN_LOAD,
                50.0, _sha(checkpoint))
            tasks.append(val_identity)
        validation = []
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futures = {
                pool.submit(
                    _run_cell, root, task, threads=threads,
                    evidence_mode=evidence_mode, checkpoint=checkpoint,
                    metadata=metadata, timeout_s=timeout_s): task
                for task in tasks}
            for future in as_completed(futures):
                validation.append(future.result())
        rounds[-1]["validation"] = validation
        rounds[-1]["validation_score"] = statistics.fmean(
            _score(item) for item in validation)
    best = max(rounds, key=lambda item: (item["validation_score"], -item["round"]))
    scores = [item["validation_score"] for item in rounds]
    plateau = len(scores) >= 3 and (scores[-1] - scores[-2]) <= 0.002
    return {
        "algorithm": algorithm,
        "rounds": rounds,
        "selected_round": best["round"],
        "selected_checkpoint": best["checkpoint"],
        "selected_metadata": best["metadata"],
        "selected_checkpoint_sha256": best["checkpoint_sha256"],
        "validation_first": scores[0],
        "validation_last": scores[-1],
        "plateau_by_fixed_rule": bool(plateau),
        "convergence_boundary": (
            "plateau is an operational diagnostic, not proof of convergence"),
    }


def _test_jobs(include_load_sweep: bool):
    jobs = []
    for scenario, spec in SCENARIOS.items():
        for seed in spec["seeds"]:
            for algorithm in ALGORITHMS:
                jobs.append((f"{scenario}-s{seed}-{algorithm}", algorithm,
                             int(seed), spec["scene"], spec["load"],
                             spec["age_ms"]))
    if include_load_sweep:
        for load_index, load in enumerate(LOAD_SWEEP_LOADS):
            for seed_index, seed in enumerate(TEST_SEEDS):
                for algorithm in ALGORITHMS:
                    jobs.append((f"LOAD-{load}-s{seed}-{algorithm}", algorithm,
                                 int(seed), LOAD_SWEEP_SCENE, load, 50.0))
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "test", "all"), default="all")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--evidence-mode", choices=("full", "summary"), default="summary")
    parser.add_argument("--include-load-sweep", action="store_true")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.threads_per_worker < 1:
        raise ValueError("workers and threads-per-worker must be >= 1")
    if args.workers * args.threads_per_worker > 24:
        raise ValueError("workers * threads-per-worker must not exceed 24 CPUs")
    root = args.output_root or _release_root() / "baseline-matrix"
    root.mkdir(parents=True, exist_ok=True)
    _json_write(root / "matrix-contract.json", {
        "schema": "leo-four-baseline-matrix/v1",
        "algorithms": list(ALGORITHMS),
        "scenarios": SCENARIOS,
        "load_sweep_included": bool(args.include_load_sweep),
        "train_scene": TRAIN_SCENE, "train_load": TRAIN_LOAD,
        "train_seeds": TRAIN_SEEDS, "validation_seeds": VALIDATION_SEEDS,
        "checkpoint_rounds": CHECKPOINT_ROUNDS,
        "evidence_mode": args.evidence_mode,
        "workers": args.workers, "threads_per_worker": args.threads_per_worker,
    })
    selected = {}
    if args.stage in ("train", "all"):
        with ThreadPoolExecutor(max_workers=len(LEARNERS)) as pool:
            futures = {
                pool.submit(
                    _train_algorithm, root, algorithm,
                    threads=args.threads_per_worker,
                    evidence_mode=args.evidence_mode,
                    timeout_s=args.timeout_seconds): algorithm
                for algorithm in sorted(LEARNERS)}
            for future in as_completed(futures):
                item = future.result()
                selected[item["algorithm"]] = item
        _json_write(root / "checkpoint-selection.json", selected)
    else:
        selection_path = root / "checkpoint-selection.json"
        if not selection_path.is_file():
            raise ValueError("test stage requires checkpoint-selection.json")
        selected = json.loads(selection_path.read_text(encoding="utf-8"))
    if args.stage in ("test", "all"):
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for label, algorithm, seed, scene, load, age_ms in _test_jobs(
                    args.include_load_sweep):
                checkpoint = metadata = None
                checkpoint_sha = None
                if algorithm in LEARNERS:
                    chosen = selected[algorithm]
                    checkpoint = Path(chosen["selected_checkpoint"])
                    metadata = Path(chosen["selected_metadata"])
                    checkpoint_sha = chosen["selected_checkpoint_sha256"]
                identity = _cell_identity(
                    algorithm, "test", seed, scene, load, age_ms, checkpoint_sha)
                future = pool.submit(
                    _run_cell, root, identity, threads=args.threads_per_worker,
                    evidence_mode=args.evidence_mode, checkpoint=checkpoint,
                    metadata=metadata, timeout_s=args.timeout_seconds)
                futures[future] = label
            for future in as_completed(futures):
                summary = future.result()
                summary["cell_label"] = futures[future]
                rows.append(summary)
        rows.sort(key=lambda item: item["cell_label"])
        _json_write(root / "test-summaries.json", rows)
        _json_write(root / "analysis.json", _analysis(rows))
    return 0


def _median(values):
    return statistics.median(values) if values else None


def _analysis(rows):
    by_algorithm = {}
    for algorithm in ALGORITHMS:
        items = [row for row in rows if row.get("algorithm") == algorithm]
        by_algorithm[algorithm] = {
            "cells": len(items),
            "mean_pdr": statistics.fmean(row["pdr"] for row in items),
            "median_pdr": _median([row["pdr"] for row in items]),
            "worst_pdr": min(row["pdr"] for row in items),
            "median_p99_s": _median([row["p99_latency_s"] for row in items
                                     if row.get("p99_latency_s") is not None]),
            "mean_control_bits": statistics.fmean(
                row.get("control_bits", 0) for row in items),
        }
    return {
        "schema": "leo-four-baseline-analysis/v1",
        "claim_boundary": (
            "development diagnostic across frozen paired worlds; no formal-run "
            "or causal claim without independent review"),
        "by_algorithm": by_algorithm,
        "cells": rows,
    }


if __name__ == "__main__":
    raise SystemExit(main())
