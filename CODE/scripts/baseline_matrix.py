"""Parallel train/validation/test matrix for the four retained baseline arms."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time

from CODE.scripts.ddqn_baseline import (
    ALGORITHMS, LEARNERS, _json_write, _sha,
)

# Training deliberately crosses congestion geometry, load and observation
# conditions.  A round resumes parameters/replay but uses a new independent
# exogenous world.  Validation worlds remain disjoint from every train seed.
TRAIN_ROUNDS = (
    (1, 201, "pressure_corridor_switch_fast_mid", "overload", 50.0),
    (2, 202, "pressure_separated", "overload", 50.0),
    (3, 203, "light", "light", 50.0),
)
TRAIN_SCENE = TRAIN_ROUNDS[0][2]
TRAIN_LOAD = TRAIN_ROUNDS[0][3]
TRAIN_SEEDS = tuple(item[1] for item in TRAIN_ROUNDS)
# A single independent light-load world is the selection signal.  Heavy-load
# generalisation remains in the frozen test cohort and is never used for
# checkpoint selection.
VALIDATION_ROUNDS = (
    (901, "light", "light", 50.0),
)
VALIDATION_SEEDS = tuple(item[0] for item in VALIDATION_ROUNDS)
TEST_SEEDS = (41, 42)
CHECKPOINT_ROUNDS = tuple(item[0] for item in TRAIN_ROUNDS)
# Alternating corridor scenes accept overload only.  This sweep therefore
# varies the calibrated active-edge ratio through named scene contracts rather
# than relabelling lower network-wide load as a corridor-switch world.
LOAD_SWEEP_LEVELS = (
    ("1p50", "pressure_corridor_switch_fast", "overload"),
    ("1p60", "pressure_corridor_switch_fast_160", "overload"),
    ("1p65", "pressure_corridor_switch_fast_165", "overload"),
    ("1p75", "pressure_corridor_switch_fast_mid", "overload"),
    ("2p00", "pressure_corridor_switch_fast_severe", "overload"),
)
LOAD_SWEEP_LOADS = tuple(item[0] for item in LOAD_SWEEP_LEVELS)
_PROGRESS_LOCK = threading.Lock()

# The retained scenarios preserve the paired external-world contracts:
# E01/E02 share one trace; E04/E05 share offered bits and emission timing.
# E08-E11 add isolated, separated, convergent and dynamic-topology controls.
SCENARIOS = {
    "E01": {"scene": "pressure_corridor_switch_fast_165", "load": "overload", "age_ms": 20.0, "seeds": (41, 42, 43)},
    "E02": {"scene": "pressure_corridor_switch_fast_165", "load": "overload", "age_ms": 50.0, "seeds": (41, 42, 43)},
    "E03": {"scene": "pressure_corridor_switch_fast_mid", "load": "overload", "age_ms": 50.0, "seeds": (45, 46)},
    "E04": {"scene": "pressure", "load": "overload", "age_ms": 50.0, "seeds": (47,)},
    "E05": {"scene": "pressure_separated", "load": "overload", "age_ms": 50.0, "seeds": (47,)},
    "E06": {"scene": "pressure_corridor_switch_irregular_165", "load": "overload", "age_ms": 50.0, "seeds": (48, 49)},
    "E07": {"scene": "light", "load": "light", "age_ms": 50.0, "seeds": (50,)},
    "E08": {"scene": "isolated", "load": "edge", "age_ms": 50.0, "seeds": (51,)},
    "E09": {"scene": "separated", "load": "edge", "age_ms": 50.0, "seeds": (52,)},
    "E10": {"scene": "intersection", "load": "edge", "age_ms": 50.0, "seeds": (53,)},
    "E11": {"scene": "dynamic", "load": "edge", "age_ms": 50.0, "seeds": (54,)},
}


def _release_root() -> Path:
    tmpdir = os.environ.get("TMPDIR")
    if not tmpdir:
        raise ValueError("TMPDIR is required inside a release run")
    root = Path(tmpdir).resolve().parent
    if not (root / "run-manifest.json").is_file():
        raise ValueError("expected a T1 release-run directory")
    return root


def _cell_identity(algorithm: str, stage: str, mode: str, seed: int,
                   scene: str, load: str, age_ms: float | None,
                   checkpoint_sha: str | None) -> dict:
    if stage not in {"train", "validation", "test", "representative"}:
        raise ValueError("stage must be train, validation, test, or representative")
    if mode not in {"train", "eval"}:
        raise ValueError("mode must be train or eval")
    if (stage == "train") != (mode == "train"):
        raise ValueError("only the training stage may use train mode")
    return {
        "algorithm": algorithm, "stage": stage, "mode": mode,
        "seed": int(seed), "scene": scene, "load": load,
        "age_target_ms": None if age_ms is None else float(age_ms),
        "checkpoint_sha256": checkpoint_sha,
    }


def _cell_path(root: Path, identity: dict) -> Path:
    bits = [identity["stage"], identity["algorithm"], identity["scene"], identity["load"]]
    if identity.get("age_target_ms") is not None:
        bits.append(f"aoi{int(round(identity['age_target_ms']))}")
    bits.append(f"s{identity['seed']}")
    return root.joinpath(*bits)


def _scheduler_run_identity(root: Path) -> dict | None:
    path = root.parent / "run-manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        "run_manifest_sha256": _sha(path),
        "source_git_commit": manifest.get("source_git_commit"),
        "release_id": manifest.get("release_id"),
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
    }


def _evidence_intact(cell: Path, summary: dict) -> bool:
    manifest_path = cell / "evidence-manifest.json"
    if not manifest_path.is_file() or summary.get(
            "evidence_manifest_sha256") != _sha(manifest_path):
        return False
    artifacts = ((summary.get("evidence") or {}).get("artifacts") or {})
    if not artifacts:
        return False
    for artifact in artifacts.values():
        path = cell / str(artifact.get("path") or "")
        if not path.is_file() or artifact.get("sha256") != _sha(path):
            return False
    return bool(
        (summary.get("evidence") or {}).get("packet_outcomes_complete")
        and (summary.get("evidence") or {}).get(
            "future_information_used_for_evidence") is False)


def _identity_matches(summary: dict, identity: dict) -> bool:
    # The scheduler stage determines the output path; the child process only
    # knows train/eval mode. Compare that real child-mode contract here.
    if summary.get("algorithm") != identity["algorithm"]:
        return False
    if summary.get("mode") != identity["mode"]:
        return False
    if summary.get("scenario") != identity["scene"]:
        return False
    if summary.get("load") != identity["load"]:
        return False
    if int(summary.get("environment_seed", -1)) != identity["seed"]:
        return False
    if summary.get("age_target_ms") != identity["age_target_ms"]:
        return False
    if identity["mode"] != "train" and summary.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
        return False
    if identity.get("run_identity") is not None             and summary.get("run_identity") != identity["run_identity"]:
        return False
    return bool(
        summary.get("natural_end") and summary.get("conservation_ok")
        and summary.get("config_sha256") and summary.get("code_sha256"))


def _cell_command(identity: dict, cell: Path, *, threads: int,
                  evidence_mode: str, checkpoint: Path | None = None,
                  metadata: Path | None = None,
                  resume: Path | None = None) -> list[str]:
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
    return command


def _run_cell(root: Path, identity: dict, *, threads: int,
              evidence_mode: str, checkpoint: Path | None = None,
              metadata: Path | None = None,
              resume: Path | None = None, timeout_s: int = 3600) -> dict:
    identity = dict(identity)
    run_identity = _scheduler_run_identity(root)
    if run_identity is not None:
        identity["run_identity"] = run_identity
    cell = _cell_path(root, identity)
    summary_path = cell / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if _identity_matches(summary, identity) and _evidence_intact(cell, summary):
            return summary
        target = cell.with_name(f"{cell.name}.failed-{int(time.time() * 1000)}")
        cell.rename(target)
        _json_write(target / "identity-mismatch.json", identity)
    if cell.exists():
        target = cell.with_name(f"{cell.name}.failed-{int(time.time() * 1000)}")
        cell.rename(target)
    cell.parent.mkdir(parents=True, exist_ok=True)
    command = _cell_command(
        identity, cell, threads=threads, evidence_mode=evidence_mode,
        checkpoint=checkpoint, metadata=metadata, resume=resume)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS"):
        env[key] = str(threads)
    env["TF_NUM_INTEROP_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    started = time.time()
    process = subprocess.Popen(
        command, cwd=Path.cwd(), env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stop_monitor = threading.Event()
    peak_rss_mib = [None]
    status_path = Path(f"/proc/{process.pid}/status")

    def monitor_rss():
        while not stop_monitor.wait(0.25):
            try:
                text = status_path.read_text(encoding="utf-8")
            except OSError:
                continue
            for line in text.splitlines():
                if line.startswith("VmHWM:"):
                    value = float(line.split()[1]) / 1024.0
                    peak_rss_mib[0] = value if peak_rss_mib[0] is None \
                        else max(peak_rss_mib[0], value)
                    break

    monitor = threading.Thread(target=monitor_rss, daemon=True)
    monitor.start()
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.kill()
        stdout, stderr = process.communicate()
    finally:
        stop_monitor.set()
        monitor.join(timeout=1.0)
    (cell / "stdout.log").write_text(stdout, encoding="utf-8")
    (cell / "stderr.log").write_text(stderr, encoding="utf-8")
    if timed_out:
        raise RuntimeError(f"cell timed out after {timeout_s}s: {' '.join(command)}")
    if process.returncode != 0:
        raise RuntimeError(
            f"cell failed ({process.returncode}): {' '.join(command)}\n{stderr[-4000:]}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["wall_seconds"] = time.time() - started
    summary["peak_rss_mib"] = peak_rss_mib[0]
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


def _apply_checkpoint_overrides(
        selected: dict, checkpoint_specs: list[tuple[str, str]],
        metadata_specs: list[tuple[str, str]]) -> dict:
    checkpoint_overrides = {}
    for algorithm, path in checkpoint_specs:
        checkpoint_overrides.setdefault(algorithm, {})[
            "selected_checkpoint"] = Path(path)
    for algorithm, path in metadata_specs:
        checkpoint_overrides.setdefault(algorithm, {})[
            "selected_metadata"] = Path(path)
    for algorithm in LEARNERS:
        override = checkpoint_overrides.get(algorithm) or {}
        checkpoint = override.get("selected_checkpoint")
        metadata = override.get("selected_metadata")
        if checkpoint is None or metadata is None:
            raise ValueError(
                f"selected checkpoint/metadata missing for {algorithm}")
        item = selected.setdefault(algorithm, {})
        item["selected_checkpoint"] = str(checkpoint)
        item["selected_metadata"] = str(metadata)
        item["selected_checkpoint_sha256"] = _sha(checkpoint)
    return selected


def _materialize_checkpoint_pairs(root: Path, selected: dict) -> dict:
    """Copy verified selected models into sibling checkpoint/metadata layouts."""
    materialized = {}
    for algorithm, item in sorted(selected.items()):
        checkpoint = item.get("selected_checkpoint")
        metadata = item.get("selected_metadata")
        if checkpoint is None or metadata is None:
            continue
        source_checkpoint = Path(checkpoint)
        source_metadata = Path(metadata)
        expected_checkpoint_sha = _sha(source_checkpoint)
        target_dir = root / "frozen-checkpoints" / algorithm
        target_dir.mkdir(parents=True, exist_ok=True)
        target_checkpoint = target_dir / "online.keras"
        target_metadata = target_dir / "metadata.json"
        shutil.copyfile(source_checkpoint, target_checkpoint)
        shutil.copyfile(source_metadata, target_metadata)
        target_checkpoint_sha = _sha(target_checkpoint)
        if target_checkpoint_sha != expected_checkpoint_sha:
            raise RuntimeError(f"{algorithm} checkpoint snapshot copy hash mismatch")
        item["selected_checkpoint"] = str(target_checkpoint)
        item["selected_metadata"] = str(target_metadata)
        item["selected_checkpoint_sha256"] = target_checkpoint_sha
        materialized[algorithm] = {
            "source_checkpoint": str(source_checkpoint),
            "source_checkpoint_sha256": expected_checkpoint_sha,
            "source_metadata": str(source_metadata),
            "source_metadata_sha256": _sha(source_metadata),
            "materialized_checkpoint": str(target_checkpoint),
            "materialized_checkpoint_sha256": target_checkpoint_sha,
            "materialized_metadata": str(target_metadata),
            "materialized_metadata_sha256": _sha(target_metadata),
        }
    _json_write(root / "frozen-checkpoints.json", materialized)
    return selected


def _train_algorithm(root: Path, algorithm: str, *, threads: int,
                     evidence_mode: str, timeout_s: int) -> dict:
    rounds = []
    resume = None
    for round_no, env_seed, train_scene, train_load, train_age_ms in TRAIN_ROUNDS:
        identity = _cell_identity(
            algorithm, "train", "train", env_seed, train_scene, train_load,
            train_age_ms, None)
        cell = _cell_path(root, identity)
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
            "scene": train_scene, "load": train_load,
            "age_target_ms": train_age_ms,
            "summary": str(cell / "summary.json"),
            "checkpoint": str(checkpoint), "metadata": str(metadata),
            "checkpoint_sha256": _sha(checkpoint),
            "train_steps": summary.get("learning", {}).get("train_steps"),
            "transitions": summary.get("learning", {}).get("transitions"),
            "last_loss": summary.get("learning", {}).get("last_loss"),
            "pdr": summary.get("pdr"),
        })
        tasks = []
        for val_seed, val_scene, val_load, val_age_ms in VALIDATION_ROUNDS:
            val_identity = _cell_identity(
                algorithm, "validation", "eval", val_seed, val_scene,
                val_load, val_age_ms, _sha(checkpoint))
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
        scores = [item["validation_score"] for item in rounds]
        if round_no >= 3 and len(scores) >= 2                 and (scores[-1] - scores[-2]) <= 0.002:
            break
    best = max(rounds, key=lambda item: (item["validation_score"], -item["round"]))
    scores = [item["validation_score"] for item in rounds]
    plateau = len(scores) >= 2 and (scores[-1] - scores[-2]) <= 0.002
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
        "rounds_executed": len(rounds),
        "rounds_planned": len(TRAIN_ROUNDS),
        "stopped_early_by_fixed_rule": len(rounds) < len(TRAIN_ROUNDS),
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
        for load_label, scene, load in LOAD_SWEEP_LEVELS:
            for seed in TEST_SEEDS:
                for algorithm in ALGORITHMS:
                    jobs.append((f"LOAD-{load_label}-s{seed}-{algorithm}",
                                 algorithm, int(seed), scene, load, 50.0))
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("train", "test", "representative", "evaluate", "all"),
        default="all")
    parser.add_argument(
        "--checkpoint-selection-source", type=Path,
        help="frozen checkpoint-selection.json from an exact prior run")
    parser.add_argument(
        "--selected-checkpoint", action="append", default=[], nargs=2,
        metavar=("ALGORITHM", "PATH"))
    parser.add_argument(
        "--selected-metadata", action="append", default=[], nargs=2,
        metavar=("ALGORITHM", "PATH"))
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
        "checkpoint_selection_source": (
            None if args.checkpoint_selection_source is None
            else str(args.checkpoint_selection_source)),
        "selected_checkpoint_overrides": list(args.selected_checkpoint),
        "training_rounds": TRAIN_ROUNDS,
        "validation_rounds": VALIDATION_ROUNDS,
        "checkpoint_rounds": CHECKPOINT_ROUNDS,
        "load_sweep_levels": LOAD_SWEEP_LEVELS,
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
        selection_path = args.checkpoint_selection_source or (
            root / "checkpoint-selection.json")
        if not selection_path.is_file():
            raise ValueError(
                f"{args.stage} stage requires checkpoint-selection.json")
        selected = json.loads(selection_path.read_text(encoding="utf-8"))
        selected = _apply_checkpoint_overrides(
            selected, args.selected_checkpoint, args.selected_metadata)
        selected = _materialize_checkpoint_pairs(root, selected)
    if args.stage in ("test", "evaluate", "all"):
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
                    algorithm, "test", "eval", seed, scene, load, age_ms,
                    checkpoint_sha)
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
        _json_write(root / "analysis.json", _analysis(rows, selected))
    if args.stage in ("representative", "evaluate", "all"):
        representative_rows = []
        with ThreadPoolExecutor(max_workers=len(ALGORITHMS)) as pool:
            futures = {}
            scene = SCENARIOS["E03"]["scene"]
            load = SCENARIOS["E03"]["load"]
            age_ms = SCENARIOS["E03"]["age_ms"]
            seed = int(SCENARIOS["E03"]["seeds"][0])
            for algorithm in ALGORITHMS:
                checkpoint = metadata = None
                checkpoint_sha = None
                if algorithm in LEARNERS:
                    chosen = selected[algorithm]
                    checkpoint = Path(chosen["selected_checkpoint"])
                    metadata = Path(chosen["selected_metadata"])
                    checkpoint_sha = chosen["selected_checkpoint_sha256"]
                identity = _cell_identity(
                    algorithm, "representative", "eval", seed, scene, load,
                    age_ms, checkpoint_sha)
                future = pool.submit(
                    _run_cell, root, identity, threads=args.threads_per_worker,
                    evidence_mode="full", checkpoint=checkpoint,
                    metadata=metadata, timeout_s=args.timeout_seconds)
                futures[future] = f"REP-E03-s{seed}-{algorithm}"
            for future in as_completed(futures):
                summary = future.result()
                summary["cell_label"] = futures[future]
                representative_rows.append(summary)
        representative_rows.sort(key=lambda item: item["cell_label"])
        _json_write(
            root / "representative-summaries.json", representative_rows)
    return 0


def _median(values):
    return statistics.median(values) if values else None


def _mean(values):
    clean = [float(value) for value in values
             if value is not None and isinstance(value, (int, float))]
    return statistics.fmean(clean) if clean else None


def _group_rows(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return groups


def _summarize_group(items):
    region_area = {}
    for row in items:
        for region in ((row.get("evidence") or {}).get("regions") or ()):
            region_area[region["region_tag"]] = region_area.get(
                region["region_tag"], 0.0) + float(
                    region.get("queue_area_total_bits_s") or 0.0)
    return {
        "cells": len(items),
        "mean_pdr": _mean(row.get("pdr") for row in items),
        "median_pdr": _median([row.get("pdr") for row in items
                               if row.get("pdr") is not None]),
        "worst_pdr": min(
            (row["pdr"] for row in items if row.get("pdr") is not None),
            default=None),
        "mean_p99_s": _mean(row.get("p99_latency_s") for row in items),
        "median_p99_s": _median([row.get("p99_latency_s") for row in items
                                 if row.get("p99_latency_s") is not None]),
        "mean_goodput_mbps": _mean(
            ((row.get("evidence") or {}).get("goodput_mbps"))
            for row in items),
        "mean_bit_hop_efficiency": _mean(
            ((row.get("evidence") or {}).get("bit_hop_efficiency"))
            for row in items),
        "mean_control_bits": _mean(row.get("control_bits") for row in items),
        "mean_wall_seconds": _mean(row.get("wall_seconds") for row in items),
        "max_peak_rss_mib": max(
            (float(row["peak_rss_mib"]) for row in items
             if row.get("peak_rss_mib") is not None),
            default=None),
        "mean_background_same_corridor_pdr": _mean(
            ((row.get("traffic_classes") or {}).get(
                "background_same_corridor_od") or {}).get("delivery_ratio")
            for row in items),
        "mean_background_safe_pdr": _mean(
            ((row.get("traffic_classes") or {}).get(
                "background_safe") or {}).get("delivery_ratio")
            for row in items),
        "queue_area_total_bits_s_by_region": dict(sorted(region_area.items())),
    }


def _paired_deltas(rows, baseline="ShortestPath"):
    keyed = {}
    for row in rows:
        label = str(row.get("cell_label") or "")
        suffix = f"-{row.get('algorithm')}"
        if not label.endswith(suffix):
            continue
        world = label[:-len(suffix)]
        keyed.setdefault(world, {})[row["algorithm"]] = row
    evidence = []
    for world, arms in sorted(keyed.items()):
        base = arms.get(baseline)
        if base is None:
            continue
        for algorithm in ALGORITHMS:
            if algorithm == baseline or algorithm not in arms:
                continue
            row = arms[algorithm]
            base_bg = ((base.get("traffic_classes") or {}).get(
                "background_same_corridor_od") or {}).get("delivery_ratio")
            row_bg = ((row.get("traffic_classes") or {}).get(
                "background_same_corridor_od") or {}).get("delivery_ratio")
            evidence.append({
                "world": world,
                "baseline": baseline,
                "algorithm": algorithm,
                "pdr_delta": (
                    None if base.get("pdr") is None or row.get("pdr") is None
                    else float(row["pdr"]) - float(base["pdr"])),
                "p99_delta_s": (
                    None if base.get("p99_latency_s") is None
                    or row.get("p99_latency_s") is None
                    else float(row["p99_latency_s"]) - float(base["p99_latency_s"])),
                "goodput_delta_mbps": (
                    None if base.get("evidence", {}).get("goodput_mbps") is None
                    or row.get("evidence", {}).get("goodput_mbps") is None
                    else float(row["evidence"]["goodput_mbps"])
                    - float(base["evidence"]["goodput_mbps"])),
                "bit_hop_efficiency_delta": (
                    None if base.get("evidence", {}).get("bit_hop_efficiency") is None
                    or row.get("evidence", {}).get("bit_hop_efficiency") is None
                    else float(row["evidence"]["bit_hop_efficiency"])
                    - float(base["evidence"]["bit_hop_efficiency"])),
                "background_same_corridor_pdr_delta": (
                    None if base_bg is None or row_bg is None
                    else float(row_bg) - float(base_bg)),
            })
    return evidence


def _analysis(rows, selected=None):
    by_algorithm = {
        algorithm: _summarize_group(
            [row for row in rows if row.get("algorithm") == algorithm])
        for algorithm in ALGORITHMS
    }
    by_scenario = {}
    for (scenario, algorithm), items in sorted(_group_rows(
            rows, lambda row: (row.get("scenario"), row.get("algorithm"))).items()):
        by_scenario.setdefault(scenario, {})[algorithm] = _summarize_group(items)
    load_sweep = {}
    for (load, algorithm), items in sorted(_group_rows(
            rows, lambda row: (
                row.get("cell_label", "").split("-")[1]
                if str(row.get("cell_label", "")).startswith("LOAD-")
                else None,
                row.get("algorithm"))).items()):
        if load is None:
            continue
        load_sweep.setdefault(load, {})[algorithm] = _summarize_group(items)
    paired = _paired_deltas(rows)
    paired_summary = {}
    for algorithm in ALGORITHMS:
        items = [row for row in paired if row["algorithm"] == algorithm]
        paired_summary[algorithm] = {
            "worlds": len(items),
            "mean_pdr_delta": _mean(row["pdr_delta"] for row in items),
            "mean_p99_delta_s": _mean(row["p99_delta_s"] for row in items),
            "mean_goodput_delta_mbps": _mean(
                row["goodput_delta_mbps"] for row in items),
            "mean_bit_hop_efficiency_delta": _mean(
                row["bit_hop_efficiency_delta"] for row in items),
            "mean_background_same_corridor_pdr_delta": _mean(
                row["background_same_corridor_pdr_delta"] for row in items),
        }
    aoi_pair = {}
    for algorithm in ALGORITHMS:
        e01 = [row for row in rows if row.get("algorithm") == algorithm
               and str(row.get("cell_label", "")).startswith("E01-")]
        e02 = [row for row in rows if row.get("algorithm") == algorithm
               and str(row.get("cell_label", "")).startswith("E02-")]
        if e01 and e02:
            aoi_pair[algorithm] = {
                "e01_20ms": _summarize_group(e01),
                "e02_50ms": _summarize_group(e02),
            }
    spatial_pair = {}
    for algorithm in ALGORITHMS:
        shared = [row for row in rows if row.get("algorithm") == algorithm
                  and str(row.get("cell_label", "")).startswith("E04-")]
        isolated = [row for row in rows if row.get("algorithm") == algorithm
                    and str(row.get("cell_label", "")).startswith("E05-")]
        if shared and isolated:
            spatial_pair[algorithm] = {
                "shared_bottleneck": _summarize_group(shared),
                "spatially_separated": _summarize_group(isolated),
            }
    training = {}
    for algorithm, item in (selected or {}).items():
        rounds = item.get("rounds") or []
        training[algorithm] = {
            "rounds_executed": item.get("rounds_executed"),
            "rounds_planned": item.get("rounds_planned"),
            "selected_round": item.get("selected_round"),
            "validation_scores": [
                round_item.get("validation_score") for round_item in rounds],
            "plateau_by_fixed_rule": item.get("plateau_by_fixed_rule"),
            "stopped_early_by_fixed_rule": item.get(
                "stopped_early_by_fixed_rule"),
            "convergence_boundary": item.get("convergence_boundary"),
        }
    expected = {f"{label}-s{seed}-{algorithm}"
                for label, algorithm, seed, _scene, _load, _age in _test_jobs(True)}
    actual = {str(row.get("cell_label")) for row in rows}
    return {
        "schema": "leo-four-baseline-analysis/v2",
        "claim_boundary": (
            "development diagnostic across frozen paired worlds; no formal-run "
            "or causal claim without independent review"),
        "coverage": {
            "expected_cells": len(expected),
            "actual_cells": len(actual),
            "missing_labels": sorted(expected - actual),
            "unexpected_labels": sorted(actual - expected),
        },
        "by_algorithm": by_algorithm,
        "paired_vs_shortest_path": paired_summary,
        "by_scenario": by_scenario,
        "load_sweep": load_sweep,
        "aoi_20_vs_50ms": aoi_pair,
        "spatial_shared_vs_separated": spatial_pair,
        "training": training,
        "paired_world_evidence": paired,
        "not_computable": {
            "macs_per_step": "retained TF graph has no verified MAC counter",
            "peak_rss_per_cell": "present when /proc VmHWM is available on the scheduler host",
            "formal_run_eligibility": "development release is not a FORMAL_RUN",
            "causal_algorithm_attribution": "requires independent review and controlled ablation set",
        },
        "cells": rows,
    }


if __name__ == "__main__":
    raise SystemExit(main())
