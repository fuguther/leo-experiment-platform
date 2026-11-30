#!/usr/bin/env python3
"""Fixed eight-algorithm LEO routing matrix for one VM release run.

The matrix is executed inside one immutable release run.  Every cell uses the
native kernel, writes its own simulator receipt, and is persisted before the
next cell starts.  Checkpoints are selected only on validation seeds; the 104
test cells never participate in model selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.scripts import eight_routing_study as study

ROOT = Path("/data/论文/leo-t1-wt")
MODULE = "CODE.scripts.eight_routing_study"
ENV_SEEDS = {
    "E01": (42, 43, 44),
    "E02": (42, 43, 44),
    "E03": (45, 46),
    "E04": (47,),
    "E05": (47,),
    "E06": (48, 49),
    "E07": (50,),
}
TRAIN_SCENARIO = "E03"
TRAIN_SCENARIO_SEED = 11
C3_WARMSTART_SEED = 12
TRAIN_SEED = 11
TRAIN_ROUNDS = 3
VALIDATION_SCENARIO = "E01"
# Deliberately disjoint from every frozen test seed.  Checkpoint selection may
# never read a test environment on which the selected model is evaluated.
VALIDATION_SEEDS = (101, 102, 103)
ALGORITHMS = study.ALGORITHMS
CANDIDATES = tuple(alg for alg in ALGORITHMS if alg in study.FOUR)
CANDIDATE_CONTRACTS = {
    "C1": "PA_MSC_DMD_V1", "C2": "IPA_PMC_MIRROR_V1",
    "C3": "PA_MSC_PAIR_V1", "C4": "AETHER_V1",
}
CANDIDATE_VARIANTS = {
    "C1": "full", "C2": "auto", "C3": "upgrade", "C4": "full",
}
AGE_TARGETS = {"E01": 20.0, "E02": 50.0, "E03": 50.0,
               "E04": 50.0, "E05": 50.0, "E06": 50.0, "E07": 50.0}


def _json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False, default=str) + "\n")
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_dir() -> Path:
    tmp = Path(os.environ.get("TMPDIR", "/tmp")).resolve()
    return tmp.parent if (tmp.parent / "run-manifest.json").is_file() else tmp


def _cell_id(scenario: str, seed: int, alg: str,
             purpose: str = "test", extra: str = "") -> str:
    suffix = f"-{extra}" if extra else ""
    return f"{purpose}-{scenario}-s{seed}-{alg}{suffix}"


def _task_spec(scenario: str, seed: int, alg: str, *, input_dir: Path,
               mode: str, age_target: float | None,
               variant: str | None = None, threads: int = 4) -> dict:
    variant = CANDIDATE_VARIANTS.get(alg, "full") if variant is None else variant
    spec = {
        "alg": alg, "scene": study.scenario_spec(scenario)["scene"],
        "load": study.scenario_spec(scenario)["load"], "seed": int(seed),
        "train_seed": TRAIN_SEED, "scenario_id": scenario,
        "scenario_input_dir": str(input_dir), "mode": mode,
        "threads": int(threads), "allow_in_system_at_stop": True,
        "candidate_variant": variant, "age_target_ms": age_target,
        "age_band_ms": 10.0, "age_fallback": "real_async",
        "label_max": 10000, "label_horizon_ms": 100.0,
        "tau_tail_ms": 400.0, "aux_weight": 0.25,
        "candidate_certified_no_removal": False,
        "detach_ext_grad": True, "source_faithful": True,
        "fixed_variant": False, "c1_overflow_coefficient": 2.0,
        "gate_mode": "learned", "control_mode": "gated",
        "shared_state": False, "lambda_e": 1.0,
        "uncertainty": True, "externality": True,
        "team_tail_weight": 10.0, "team_loss_weight": 1.0,
        "team_good_weight": 1.0,
    }
    if alg == "C2":
        spec.update(c2_tail_mode="ru", c2_failure_penalty_ms=60_000.0,
                    c2_tail_max_ms=60_000.0, c2_ipa_mode="auto",
                    c2_failure_constraint=0.05,
                    c2_dual_cadence_rollouts=3,
                    c2_dual_step=0.1,
                    c2_dual_application="lam_drop",
                    c2_advantage_alpha=0.0)
    return spec


def _scenario_inputs(root: Path) -> dict[tuple[str, int], Path]:
    unique = set()
    for scenario, seeds in ENV_SEEDS.items():
        for seed in seeds:
            unique.add((scenario, seed))
    unique.add((TRAIN_SCENARIO, TRAIN_SCENARIO_SEED))
    unique.add((TRAIN_SCENARIO, C3_WARMSTART_SEED))
    for seed in VALIDATION_SEEDS:
        unique.add((VALIDATION_SCENARIO, seed))
    out = {}
    for scenario, seed in sorted(unique):
        path = root / "inputs" / f"{scenario}-s{seed}"
        study.build_scenario_input(path, scenario=scenario, seed=seed)
        out[(scenario, seed)] = path
    return out


def _world_identity(meta: dict) -> dict:
    return {
        "trace_sha256": meta.get("trace_sha256"),
        "packet_classes_sha256": meta.get("packet_classes_sha256"),
        "exogenous_regions_sha256": meta.get("exogenous_regions_sha256"),
        "schedule_sha256": (
            (meta.get("trace_identity") or {}).get("schedule_sha256")),
        "total_offered_bits": meta.get("total_offered_bits"),
        "packet_count": meta.get("packet_count"),
    }


def validate_paired_worlds(scenarios: dict[tuple[str, int], Path]) -> dict:
    def load(scenario, seed):
        return json.loads((scenarios[(scenario, seed)] / "scenario.json").read_text())
    pairs = {}
    for left, right in (("E01", "E02"), ("E04", "E05")):
        checks = []
        for seed in ENV_SEEDS[left]:
            a_full = _world_identity(load(left, seed))
            b_full = _world_identity(load(right, seed))
            if (left, right) == ("E01", "E02"):
                if a_full != b_full:
                    raise ValueError(
                        f"paired external world mismatch {left}/{right} "
                        f"seed={seed}: {a_full} != {b_full}")
                status = "MATCHED_EXACT_BUSINESS_TRACE"
                matched_fields = sorted(a_full)
                identity = a_full
            else:
                keys = ("schedule_sha256", "total_offered_bits", "packet_count")
                a = {key: a_full[key] for key in keys}
                b = {key: b_full[key] for key in keys}
                if a != b:
                    raise ValueError(
                        f"paired offered load/timing mismatch {left}/{right} "
                        f"seed={seed}: {a} != {b}")
                status = "MATCHED_OFFERED_BITS_AND_EMISSION_TIMING"
                matched_fields = list(keys)
                identity = {
                    **a,
                    "left_trace_sha256": a_full["trace_sha256"],
                    "right_trace_sha256": b_full["trace_sha256"],
                    "trace_hash_expected_to_differ_for_spatial_OD": True,
                }
            checks.append({"seed": seed, "identity": identity})
        pairs[f"{left}/{right}"] = {
            "status": status, "checks": checks,
            "matched_fields": matched_fields}
    return pairs


def _run_manifest() -> tuple[dict, Path] | None:
    tmp = Path(os.environ.get("TMPDIR", "/tmp")).resolve()
    for directory in (tmp, tmp.parent, tmp.parent.parent):
        path = directory / "run-manifest.json"
        if path.is_file():
            return json.loads(path.read_text()), path
    return None


def _release_identity() -> dict:
    bound = _run_manifest()
    if bound is None:
        return {
            "execution_class": "LOCAL_OR_UNBOUND_PROCESS",
            "release_id": None,
            "source_git_commit": None,
            "run_id": None,
            "formal_mode_status": "NOT_BOUND_TO_RELEASE_RUN",
        }
    manifest, manifest_path = bound
    return {
        "execution_class": manifest.get("execution_class"),
        "release_id": manifest.get("release_id"),
        "source_git_commit": manifest.get("source_git_commit"),
        "source_tree_sha256": manifest.get("source_tree_sha256"),
        "run_id": manifest.get("run_id"),
        "run_manifest_sha256": _sha(manifest_path),
        "formal_mode_status": (
            "DEVELOPMENT_OR_DIAGNOSTIC_NOT_FORMAL"
            if manifest.get("execution_class") != "formal"
            else "FORMAL_RUN_MANIFEST_PRESENT_BUT_MATRIX_GOVERNANCE_UNVERIFIED"),
    }

def _parse_cpu_list(value: str) -> list[int]:
    cpus: list[int] = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(token))
    if not cpus:
        raise ValueError("cpu list is empty")
    return sorted(set(cpus))


def _cpu_slices(value: str, *, per_cell: int, count: int) -> list[str]:
    cpus = _parse_cpu_list(value)
    per_cell = max(1, int(per_cell))
    needed = per_cell * max(1, int(count))
    if len(cpus) < needed:
        # Preserve the frozen list rather than silently pretending that
        # unavailable CPUs exist.  The scheduler reports the real thread
        # budget and the VM affinity check remains the evidence source.
        return [value] * max(1, int(count))
    return [
        ",".join(str(cpu) for cpu in cpus[index * per_cell:(index + 1) * per_cell])
        for index in range(max(1, int(count)))
    ]


def _study_argv(spec: dict, out: Path, *, checkpoint: Path | None = None,
                metadata: Path | None = None, resume: Path | None = None):
    argv = [sys.executable, "-m", MODULE, "--spec",
            json.dumps(spec, sort_keys=True, separators=(",", ":")),
            "--out", str(out)]
    if checkpoint is not None:
        argv += ["--checkpoint", str(checkpoint)]
    if metadata is not None:
        argv += ["--metadata", str(metadata)]
    if resume is not None:
        argv += ["--resume", str(resume)]
    return argv


def _quarantine_retry(cell: Path) -> None:
    if not cell.exists():
        return
    attempts = cell.parent.parent / "failed-attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        target = attempts / f"{cell.name}-attempt-{index:02d}"
        if not target.exists():
            os.replace(cell, target)
            return
        index += 1


def _execute(cell: Path, spec: dict, *, checkpoint=None, metadata=None,
             resume=None, timeout_s: int = 1800,
             global_deadline: float | None = None,
             cpu_list: str = "0-23",
             memory_limit_gib: float = 64.0) -> dict:
    summary_path = cell / "summary.json"
    requested_identity = study.request_identity(
        spec, checkpoint=checkpoint, metadata=metadata, resume=resume)
    if summary_path.is_file():
        try:
            value = json.loads(summary_path.read_text())
        except (OSError, ValueError):
            value = {}
        if value.get("status") == "passed" \
                and value.get("request_identity_sha256") == requested_identity["sha256"] \
                and value.get("code_sha256") == requested_identity["source_tree_sha256"] \
                and _valid_cell_artifacts(cell, value):
            return value
    _quarantine_retry(cell)
    cell.mkdir(parents=True, exist_ok=True)
    stdout_path = cell / "stdout.log"
    stderr_path = cell / "stderr.log"
    argv = _study_argv(spec, cell, checkpoint=checkpoint, metadata=metadata,
                       resume=resume)
    env = dict(os.environ)
    threads = int(spec.get("threads", 4))
    env.update({
        "OMP_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "TF_NUM_INTRAOP_THREADS": str(threads),
        "TF_NUM_INTEROP_THREADS": "1",
        "T1_CELL_THREADS": str(threads),
        "CUDA_VISIBLE_DEVICES": "-1",
    })
    command = list(argv)
    if cpu_list and shutil.which("taskset"):
        command = ["taskset", "-c", str(cpu_list), *command]
    memory_bytes = max(1, int(float(memory_limit_gib) * 1024 ** 3))
    if memory_bytes and shutil.which("prlimit"):
        command = ["prlimit", f"--as={memory_bytes}", "--", *command]
    started = time.monotonic()
    deadline = started + max(1, int(timeout_s))
    stdout_handle = stdout_path.open("wb")
    stderr_handle = stderr_path.open("wb")
    proc = subprocess.Popen(
        command, cwd=str(REPO_ROOT), env=env,
        stdout=stdout_handle, stderr=stderr_handle,
        start_new_session=True)
    status = "running"
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if global_deadline is not None and now >= global_deadline:
                status = "budget_exhausted"
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                break
            if now >= deadline:
                status = "timeout"
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                break
            time.sleep(0.25)
        returncode = proc.wait(timeout=30)
    finally:
        stdout_handle.close()
        stderr_handle.close()
    def tail(path):
        try:
            data = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return data[-6000:]
    if status in {"timeout", "budget_exhausted"} or returncode:
        if summary_path.is_file():
            try:
                prior = json.loads(summary_path.read_text())
            except (OSError, ValueError):
                prior = {}
        else:
            prior = {}
        value = {
            **prior,
            "schema": "four-routing-cell/v2",
            "status": prior.get("status") if prior.get("status") in {
                "timeout", "budget_exhausted"} else (
                "failed" if returncode else status),
            "cell": cell.name,
            "spec": spec,
            "elapsed_wall_s": time.monotonic() - started,
            "returncode": returncode,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "stdout_tail": tail(stdout_path),
            "stderr_tail": tail(stderr_path),
        }
        _json_write(summary_path, value)
        if status in {"timeout", "budget_exhausted"}:
            raise TimeoutError(f"cell {cell.name} {status}")
        raise RuntimeError(f"cell failed: {cell.name}\n{value['stderr_tail'][-2000:]}")
    return json.loads(summary_path.read_text())


def _valid_cell_artifacts(cell: Path, summary: dict) -> bool:
    if summary.get("schema") != "four-routing-cell/v4":
        return False
    artifacts = summary.get("artifacts_sha256") or {}
    required = {"sim/receipt.json", "sim/ledgers.json", "packet-outcomes.jsonl.gz",
                "delivery-cdf.jsonl.gz", "resource-events.jsonl.gz",
                "decisions.jsonl.gz", "timeline.jsonl.gz", "queue-windows-20ms.jsonl.gz"}
    if not required <= artifacts.keys():
        return False
    try:
        for name, digest in artifacts.items():
            path = (cell / name).resolve()
            if not path.is_relative_to(cell.resolve()) or study._sha(path) != digest:
                return False
        native = json.loads((cell / "sim/receipt.json").read_text())
        stored = summary.get("receipt") or {}
        return bool(
            native["natural_end"] and native["conservation_ok"]
            and artifacts["sim/receipt.json"] == stored["receipt_sha256"]
            and not study.receipt.verify_receipt_dir(
                str(cell / "sim"), decision_log=str(cell / "decisions.jsonl.gz"),
                timeline_log=str(cell / "timeline.jsonl.gz")))
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _checkpoint_for(root: Path, alg: str, b4: Path | None, b5: Path | None,
                    b4_metadata: Path | None = None,
                    b5_metadata: Path | None = None):
    if alg == "B4":
        if b4 is None: raise ValueError("B4 requires --b4-checkpoint")
        return b4, (b4_metadata or b4.with_name("metadata.json"))
    if alg == "B5":
        if b5 is None: raise ValueError("B5 requires --b5-checkpoint")
        return b5, (b5_metadata or b5.with_name("metadata.json"))
    return None, None


def _score(row: dict) -> tuple:
    full = row.get("full_cohort") or {}
    ratio = full.get("delivery_ratio")
    if ratio is None:
        offered = float(full.get("offered_bits") or 0.0)
        ratio = (float(full.get("delivered_bits") or 0.0) / offered
                 if offered > 0 else 0.0)
    return (
        float(ratio),
        -float(full.get("penalized_nearest_rank_p99_s") or 1e9),
        float(full.get("effective_goodput_bps") or 0.0),
    )


def _training_sufficiency(models: dict) -> dict:
    rows = {}
    all_complete = True
    for alg in CANDIDATES:
        checkpoints = models.get(alg) or []
        rounds = []
        for item in checkpoints:
            summary = json.loads(
                (Path(item["cell"]) / "summary.json").read_text())
            learning = summary.get("learning") or {}
            train_steps = int(learning.get("train_steps") or 0)
            last_loss = learning.get("last_loss")
            rounds.append({
                "round": int(item["round"]),
                "train_steps": train_steps,
                "decisions": int(learning.get("decisions") or 0),
                "transitions": int(learning.get("transitions") or 0),
                "replay_size": int(learning.get("replay_size") or 0),
                "last_loss": last_loss,
                "finite_loss": (
                    last_loss is None or (
                        isinstance(last_loss, (int, float))
                        and math.isfinite(float(last_loss)))),
            })
        complete = bool(
            len(rounds) == TRAIN_ROUNDS
            and all(row["train_steps"] > 0 and row["finite_loss"]
                    for row in rounds))
        all_complete = all_complete and complete
        rows[alg] = {
            "rounds": rounds,
            "fixed_training_rounds": TRAIN_ROUNDS,
            "training_scenario_seconds_each": 36.0,
            "completed_fixed_budget": complete,
            "convergence_established": False,
            "status": (
                "EXECUTION_COMPLETE_NOT_CONVERGENCE_CERTIFIED"
                if complete else "INSUFFICIENT_TRAINING_EXECUTION"),
        }
    return {
        "schema": "four-routing-training-sufficiency/v1",
        "common_budget": {
            "rounds_per_candidate": TRAIN_ROUNDS,
            "environment_seconds_per_round": 36.0,
            "model_seed": TRAIN_SEED,
            "selection_source": "validation_only",
        },
        "all_candidates_completed_fixed_budget": all_complete,
        "convergence_claim": None,
        "by_algorithm": rows,
    }


def _execute_training_cell(cell, spec, *, warmstart_input, resume=None,
                           global_deadline, cpu_list, memory_limit_gib):
    def run(target, cell_spec, resume_path=None):
        remaining = int(global_deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("training wall budget exhausted")
        return _execute(
            target, cell_spec, resume=resume_path, timeout_s=min(7200, remaining),
            global_deadline=global_deadline, cpu_list=cpu_list,
            memory_limit_gib=memory_limit_gib)

    if spec["alg"] == "C3" and resume is None:
        warmstart_cell = cell.parent / "C3-predictor-warmstart"
        phase = _task_spec(
            TRAIN_SCENARIO, C3_WARMSTART_SEED, "C3",
            input_dir=warmstart_input, mode="train", age_target=spec["age_target_ms"],
            variant=spec["candidate_variant"], threads=spec["threads"])
        phase["pair_phase"] = "predictor_warmstart"
        summary = run(warmstart_cell, phase)
        artifact = warmstart_cell / "predictor-warmstart.pt"
        digest = (summary.get("artifacts_sha256") or {}).get(artifact.name)
        if not digest or not artifact.is_file() or study._sha(artifact) != digest:
            raise RuntimeError("C3 predictor phase did not persist a verified warmstart")
        spec = {
            **spec, "pair_predictor_path": str(artifact), "pair_predictor_sha256": digest,
        }
    return run(cell, spec, resume)


def train_candidates(root: Path, scenarios: dict, *, workers: int,
                     deadline: float, cpu_list: str,
                     memory_limit_gib: float) -> dict:
    train_input = scenarios[(TRAIN_SCENARIO, TRAIN_SCENARIO_SEED)]
    models = {alg: [] for alg in CANDIDATES}
    progress_path = root / "training-progress.json"
    for round_no in range(1, TRAIN_ROUNDS + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("eight-hour wall budget exhausted during training")
        round_jobs = []
        for alg in CANDIDATES:
            cell = root / "training" / f"{alg}-r{round_no}"
            spec = _task_spec(
                TRAIN_SCENARIO, TRAIN_SCENARIO_SEED, alg,
                input_dir=train_input, mode="train", age_target=50.0,
                variant=CANDIDATE_VARIANTS[alg], threads=4)
            previous = None
            if round_no > 1:
                previous = Path(models[alg][-1]["resume_path"])
            round_jobs.append((alg, cell, spec, previous))
        round_workers = min(workers, len(round_jobs))
        cpu_count = len(_parse_cpu_list(cpu_list))
        train_threads = max(1, cpu_count // max(1, round_workers))
        # The scheduler owns the actual CPU partition; do not leave four
        # PyTorch threads per worker implicitly under-subscribing 24 CPUs.
        for _alg, _cell, spec, _resume in round_jobs:
            spec["threads"] = min(train_threads, cpu_count)
        slices = _cpu_slices(
            cpu_list, per_cell=train_threads, count=round_workers)
        per_cell_memory_gib = memory_limit_gib / max(1, round_workers)
        with ThreadPoolExecutor(max_workers=round_workers) as pool:
            futures = {
                pool.submit(
                    _execute_training_cell, cell, spec, resume=resume,
                    warmstart_input=scenarios[(TRAIN_SCENARIO, C3_WARMSTART_SEED)],
                    global_deadline=deadline,
                    cpu_list=slices[index],
                    memory_limit_gib=per_cell_memory_gib): (alg, cell)
                for index, (alg, cell, spec, resume) in enumerate(round_jobs)
            }
            for future in as_completed(futures):
                alg, cell = futures[future]
                future.result()
                sim = cell / "sim" / {
                    "C1": "pa_msc_dmd", "C2": "ipa_pmc_mirror",
                    "C3": "pa_msc_pair", "C4": "aether_rl"}[alg]
                checkpoint = sim / "online.pt"
                metadata = sim / "metadata.json"
                if not checkpoint.is_file() or not metadata.is_file():
                    raise RuntimeError(
                        f"missing checkpoint after {alg} round {round_no}: {sim}")
                models[alg].append({
                    "round": round_no, "cell": str(cell),
                    "checkpoint": str(checkpoint), "metadata": str(metadata),
                    "checkpoint_sha256": _sha(checkpoint),
                    "metadata_sha256": _sha(metadata),
                    "resume_path": str(sim),
                    "candidate_variant": CANDIDATE_VARIANTS[alg],
                })
                _json_write(progress_path, {
                    "schema": "four-routing-training-progress/v1",
                    "round_completed": round_no,
                    "models": models,
                })
                print(f"trained {alg} round {round_no}: {checkpoint}", flush=True)
    _json_write(root / "training-checkpoints.json", models)
    sufficiency = _training_sufficiency(models)
    _json_write(root / "training-sufficiency.json", sufficiency)
    return models


def validate_candidates(root: Path, scenarios: dict, models: dict,
                        *, deadline: float, cpu_list: str,
                        memory_limit_gib: float) -> dict:
    jobs = []
    for alg in CANDIDATES:
        for ckpt in models[alg]:
            for seed in VALIDATION_SEEDS:
                cell = root / "validation" / f"{alg}-r{ckpt['round']}-s{seed}"
                spec = _task_spec(
                    VALIDATION_SCENARIO, seed, alg,
                    input_dir=scenarios[(VALIDATION_SCENARIO, seed)],
                    mode="eval", age_target=20.0,
                    variant=ckpt["candidate_variant"], threads=2)
                jobs.append((alg, ckpt, seed, cell, spec))
    if len(jobs) != len(CANDIDATES) * TRAIN_ROUNDS * len(VALIDATION_SEEDS):
        raise AssertionError("checkpoint validation task count drift")
    rows = []
    validation_workers = min(6, len(jobs))
    cpu_count = len(_parse_cpu_list(cpu_list))
    validation_threads = max(1, cpu_count // max(1, validation_workers))
    for _alg, _ckpt, _seed, _cell, spec in jobs:
        spec["threads"] = min(validation_threads, cpu_count)
    slices = _cpu_slices(
        cpu_list, per_cell=validation_threads, count=validation_workers)
    per_cell_memory_gib = memory_limit_gib / max(1, validation_workers)
    with ThreadPoolExecutor(max_workers=validation_workers) as pool:
        futures = {
            pool.submit(
                _execute, cell, spec,
                checkpoint=Path(ckpt["checkpoint"]),
                metadata=Path(ckpt["metadata"]),
                timeout_s=max(60, min(7200, int(deadline - time.monotonic()))),
                global_deadline=deadline,
                cpu_list=slices[index],
                memory_limit_gib=per_cell_memory_gib): (alg, ckpt, seed, cell)
            for index, (alg, ckpt, seed, cell, spec) in enumerate(jobs)
        }
        for future in as_completed(futures):
            alg, ckpt, seed, cell = futures[future]
            value = future.result()
            rows.append({
                "alg": alg, "round": ckpt["round"], "seed": seed,
                "cell": str(cell), "score": list(_score(value)),
                "summary": value,
            })
    selection = {}
    for alg in CANDIDATES:
        by_round = {}
        for row in rows:
            if row["alg"] == alg:
                by_round.setdefault(int(row["round"]), []).append(row)
        aggregates = []
        for round_no, values in sorted(by_round.items()):
            ratios = [float(v["score"][0]) for v in values]
            tails = [-float(v["score"][1]) for v in values]
            goodputs = [float(v["score"][2]) for v in values]
            aggregates.append({
                "round": round_no,
                "validation_seeds": list(VALIDATION_SEEDS),
                "mean_delivery_ratio": sum(ratios) / len(ratios),
                "worst_penalized_p99_s": max(tails),
                "mean_effective_goodput_bps": sum(goodputs) / len(goodputs),
                "selection_score": [
                    sum(ratios) / len(ratios),
                    -max(tails),
                    sum(goodputs) / len(goodputs),
                    -round_no,
                ],
                "cells": [v["cell"] for v in values],
            })
        best = max(aggregates, key=lambda item: tuple(item["selection_score"]))
        model = models[alg][best["round"] - 1]
        selection[alg] = {
            **model,
            "validation_seeds": list(VALIDATION_SEEDS),
            "validation": aggregates,
            "selected_round": best["round"],
            "selection_rule": (
                "lexicographic(mean_delivery_ratio, -worst_penalized_p99, "
                "mean_goodput, -earlier_round); test cells never read"),
        }
    _json_write(root / "checkpoint-selection.json", selection)
    return selection


def run_tests(root: Path, scenarios: dict, selection: dict,
              b4: Path | None, b5: Path | None, workers: int,
              b4_metadata: Path | None, b5_metadata: Path | None,
              deadline: float, timeout_s: int, cpu_list: str,
              memory_limit_gib: float) -> list[dict]:
    jobs = []
    for scenario, seeds in ENV_SEEDS.items():
        for seed in seeds:
            for alg in ALGORITHMS:
                cell = root / "tests" / _cell_id(
                    scenario, seed, alg, purpose="eval")
                spec = _task_spec(
                    scenario, seed, alg,
                    input_dir=scenarios[(scenario, seed)],
                    mode="eval", age_target=AGE_TARGETS[scenario],
                    variant=(
                        selection.get(alg, {}).get("candidate_variant")
                        or CANDIDATE_VARIANTS.get(alg, "full")), threads=1)
                if alg in CANDIDATES:
                    ckpt = Path(selection[alg]["checkpoint"])
                    meta = Path(selection[alg]["metadata"])
                else:
                    ckpt, meta = _checkpoint_for(
                        root, alg, b4, b5, b4_metadata, b5_metadata)
                jobs.append((cell, spec, ckpt, meta))
    if len(jobs) != sum(len(v) for v in ENV_SEEDS.values()) * len(ALGORITHMS):
        raise AssertionError("test matrix task count drift")
    results = []
    test_workers = min(max(1, int(workers)), len(jobs))
    cpu_count = len(_parse_cpu_list(cpu_list))
    for _cell, spec, _ckpt, _meta in jobs:
        spec["threads"] = 1
    cpu_slices = _cpu_slices(cpu_list, per_cell=1, count=test_workers)
    per_cell_memory_gib = memory_limit_gib / max(1, test_workers)
    with ThreadPoolExecutor(max_workers=test_workers) as pool:
        futures = {
            pool.submit(
                _execute, cell, spec, checkpoint=ckpt, metadata=meta,
                timeout_s=timeout_s, global_deadline=deadline,
                cpu_list=cpu_slices[index],
                memory_limit_gib=per_cell_memory_gib): (cell, spec)
            for index, (cell, spec, ckpt, meta) in enumerate(jobs)
        }
        for future in as_completed(futures):
            cell, spec = futures[future]
            value = future.result()
            value["cell_id"] = cell.name
            results.append(value)
    _json_write(root / "test-summaries.json", results)
    return results


def _iter_queue_windows(root: Path, cell_summary: dict):
    source = cell_summary.get("queue_windows_20ms") or []
    if isinstance(source, list):
        yield from source
        return
    path = root / "tests" / cell_summary["cell_id"] / source["path"]
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _relief_spread_rows(rows, burden, coverage):
    """Paired policy-level effects on identical exogenous directed regions."""
    by_world = {(row.get("scenario_id"), row.get("seed"), row.get("alg")): row
                for row in rows}
    for (scenario, seed, alg), policy in sorted(by_world.items()):
        if alg == "SP":
            continue
        base = by_world.get((scenario, seed, "SP")) or {}
        policy_identity = policy.get("scenario_identity") or {}
        base_identity = base.get("scenario_identity")
        keys = (scenario, seed, alg), (scenario, seed, "SP")
        a_coverage, b_coverage = (coverage.get(key) or {} for key in keys)
        paired = bool(
            policy_identity.get("exogenous_regions_sha256")
            and policy_identity == base_identity
            and a_coverage.keys() == b_coverage.keys()
            and {key[0] for key in a_coverage} >= {"R0", "R1"}
            and all(math.isclose(value, b_coverage[key], abs_tol=1e-8)
                    for key, value in a_coverage.items()))
        row = {
            "scenario": scenario, "seed": seed, "alg": alg, "baseline": "SP",
            "available": paired,
            "reason": None if paired else "missing_matched_regions_or_active_link_coverage",
            "attribution": "paired_policy_level",
        }
        for threshold in study.QueueEventAggregator.THRESHOLDS:
            result = {**row, "threshold": threshold}
            if paired:
                a, b = (burden.get(key, {}) for key in keys)
                changes = {key: a.get((*key, threshold), 0.0)
                           - b.get((*key, threshold), 0.0) for key in a_coverage}
                result.update({
                    "relief_s": -math.fsum(delta for key, delta in changes.items()
                                           if key[0] == "R0"),
                    "spread_net_s": math.fsum(delta for key, delta in changes.items()
                                             if key[0] != "R0"),
                    "positive_spread_s": math.fsum(max(0.0, delta)
                                                  for key, delta in changes.items()
                                                  if key[0] != "R0"),
                })
            yield result


def export_artifacts(root: Path, training: dict, selection: dict,
                     rows: list[dict]) -> None:
    fig = root / "figure-data"
    fig.mkdir(parents=True, exist_ok=True)

    def scalar(value):
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, sort_keys=True, separators=(",", ":"),
                              allow_nan=False, default=str)
        return value

    def write(name, values):
        values = list(values)
        fieldnames = []
        for value in values:
            for key in value:
                if key not in fieldnames:
                    fieldnames.append(key)
        with (fig / name).open("w", newline="", encoding="utf-8") as fh:
            if not fieldnames:
                fh.write("\n")
                return
            writer = csv.DictWriter(fh, fieldnames=fieldnames,
                                    extrasaction="ignore")
            writer.writeheader()
            for value in values:
                writer.writerow({key: scalar(value.get(key))
                                 for key in fieldnames})

    matrix_rows = []
    for row in rows:
        full = row.get("full_cohort") or {}
        metrics = row.get("metrics") or {}
        aoi = row.get("aoi") or {}
        resources = row.get("resource_usage") or {}
        exec_info = row.get("execution") or {}
        matrix_rows.append({
            "scenario": row.get("scenario_id"), "alg": row.get("alg"),
            "seed": row.get("seed"), "cell_id": row.get("cell_id"),
            "load": row.get("load"), "mode": row.get("mode"),
            "candidate_variant": row.get("candidate_variant"),
            "age_target_ms": row.get("age_target_ms"),
            "offered_packets": full.get("offered_packets"),
            "offered_bits": full.get("offered_bits"),
            "delivered_packets": full.get("delivered_packets"),
            "delivered_bits": full.get("delivered_bits"),
            "delivery_ratio": full.get("delivery_ratio"),
            "pdr": metrics.get("pdr"),
            "tx_goodput": metrics.get("tx_goodput"),
            "delivered_p99_s": full.get("delivered_nearest_rank_p99_s"),
            "delivered_p95_s": full.get("delivered_nearest_rank_p95_s"),
            "delivered_mean_s": full.get("delivered_mean_s"),
            "delivered_cvar95_s": full.get("delivered_cvar95_s"),
            "penalized_p99_s": full.get("penalized_nearest_rank_p99_s"),
            "pending": full.get("pending_packets"),
            "pending_ratio": full.get("pending_ratio"),
            "failed": full.get("failed_packets"),
            "censored": full.get("censored_packets"),
            "unresolved": full.get("unresolved_packets"),
            "effective_goodput_bps": full.get("effective_goodput_bps"),
            "aoi_mean_ms": aoi.get("mean_ms"), "aoi_p95_ms": aoi.get("p95_ms"),
            "aoi_target_ms": aoi.get("target_ms"),
            "aoi_fallback_rate": aoi.get("fallback_rate"),
            "load_amplification": resources.get("load_amplification"),
            "checkpoint": row.get("checkpoint"),
            "checkpoint_sha256": row.get("checkpoint_sha256"),
            "receipt_sha256": (row.get("receipt") or {}).get("receipt_sha256"),
            "execution_class": exec_info.get("execution_class"),
            "release_id": exec_info.get("release_id"),
            "source_git_commit": exec_info.get("source_git_commit"),
            "performance_claim_eligible": row.get("performance_claim_eligible"),
        })

    topology_rows = []
    seen = set()
    for row in rows:
        key = (row.get("scenario_id"), row.get("seed"))
        if key in seen:
            continue
        seen.add(key)
        topology_rows.append({
            "scenario": row.get("scenario_id"), "seed": row.get("seed"),
            **(row.get("topology") or {}),
            **(row.get("scenario_identity") or {}),
            "source": "native resolved config and compiled trace",
        })
    write("F01_topology.csv", topology_rows)

    aoi_rows = []
    for row in rows:
        aoi = row.get("aoi") or {}
        base = {
            "scenario": row.get("scenario_id"), "alg": row.get("alg"),
            "seed": row.get("seed"),
            "target_ms": aoi.get("target_ms"),
            "samples": aoi.get("samples"),
            "mean_ms": aoi.get("mean_ms"), "median_ms": aoi.get("median_ms"),
            "p95_ms": aoi.get("p95_ms"), "max_ms": aoi.get("max_ms"),
            "fallback_rate": aoi.get("fallback_rate"),
            "missing_age_rate": aoi.get("missing_age_rate"),
            "feasibility_status": aoi.get("feasibility_status"),
        }
        histogram = aoi.get("histogram_5ms") or {}
        if not histogram:
            aoi_rows.append({**base, "age_bin_ms": None, "count": None})
        for bucket, count in histogram.items():
            aoi_rows.append({**base, "age_bin_ms": int(bucket), "count": count})
    write("F02_aoi.csv", aoi_rows)

    architecture = {
        "SP": "minimum propagation on the public ephemeris; legal egress",
        "ANALYTIC": "native strong analytic local/backpressure baseline",
        "B4": "native DDQN; neighbor_1hop observation; reused legal checkpoint",
        "B5": "native GAT DDQN; graph observation; reused legal checkpoint",
        "C1": "PA-MSC-DMD actor: physical residual, cascading/externality heads",
        "C2": "IPA-PMC-Mirror actor: IPA predictor plus mirror context",
        "C3": "PA-MSC-Pair actor: finite perturbation corridor cost and optional upgrades",
        "C4": "AETHER actor: evidence tokens, gated team value, central critic",
    }
    write("F03_architecture.csv", [{
        "algorithm": alg,
        "contract": CANDIDATE_CONTRACTS.get(alg, (
            "neighbor_1hop" if alg == "B4" else "GAT" if alg == "B5" else "native")),
        "candidate_variant": CANDIDATE_VARIANTS.get(alg),
        "implemented_mechanism": architecture[alg],
        "source": "checked against this exact implementation",
    } for alg in ALGORITHMS])

    training_rows = []
    for alg, checkpoints in training.items():
        for checkpoint in checkpoints:
            summary = next((row for row in rows if False), None)
            cell = Path(checkpoint["cell"])
            summary_path = cell / "summary.json"
            value = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            learning = value.get("learning") or {}
            training_rows.append({
                "stage": "train", "algorithm": alg,
                "round": checkpoint["round"], "seed": TRAIN_SEED,
                "cell": str(cell), "wall_s": value.get("elapsed_wall_s"),
                "train_steps": learning.get("train_steps"),
                "decisions": learning.get("decisions"),
                "transitions": learning.get("transitions"),
                "replay_size": learning.get("replay_size"),
                "last_loss": learning.get("last_loss"),
                "checkpoint_sha256": checkpoint.get("checkpoint_sha256"),
            })
    for alg, selected in selection.items():
        for item in selected.get("validation", []):
            training_rows.append({
                "stage": "validation", "algorithm": alg,
                "round": item.get("round"),
                "validation_seeds": item.get("validation_seeds"),
                "mean_delivery_ratio": item.get("mean_delivery_ratio"),
                "worst_penalized_p99_s": item.get("worst_penalized_p99_s"),
                "mean_effective_goodput_bps": item.get("mean_effective_goodput_bps"),
                "selected": item.get("round") == selected.get("selected_round"),
            })
    write("F04_training.csv", training_rows)

    write("F05_experiment_matrix.csv", [{
        **row,
        "external_world_sha256": (
            (row.get("scenario_identity") or {}).get("trace_sha256")),
        "model_seed": TRAIN_SEED,
        "selection_source": (
            "validation_only" if row.get("alg") in CANDIDATES else "native_baseline"),
    } for row in matrix_rows])

    write("F06_load_qos.csv", [{
        "scenario": row["scenario"], "alg": row["alg"], "seed": row["seed"],
        "load": row["load"], "offered_packets": row["offered_packets"],
        "delivery_ratio": row["delivery_ratio"],
        "pdr": row["pdr"], "tx_goodput": row["tx_goodput"],
        "effective_goodput_bps": row["effective_goodput_bps"],
        "delivered_p99_s": row["delivered_p99_s"],
        "delivered_p95_s": row["delivered_p95_s"],
        "delivered_mean_s": row["delivered_mean_s"],
        "delivered_cvar95_s": row["delivered_cvar95_s"],
        "pending_ratio": row["pending_ratio"],
        "penalized_p99_s": row["penalized_p99_s"],
    } for row in matrix_rows])

    cdf_rows = []
    ccdf_rows = []
    for row in rows:
        full = row.get("full_cohort") or {}
        for point in full.get("delivery_cdf", ()):
            if "delivery_probability" not in point:
                # Older runs used successful-packet quantiles under this key.
                continue
            cdf_rows.append({
                "scenario": row.get("scenario_id"), "alg": row.get("alg"),
                "seed": row.get("seed"), "cell_id": row.get("cell_id"),
                "exact_curve_path": (
                    (row.get("capture") or {}).get("exact_delivery_cdf") or {}
                ).get("path"), **point})
        for point in full.get("ccdf", ()):
            if row.get("schema") != "four-routing-cell/v4":
                continue
            ccdf_rows.append({
                "scenario": row.get("scenario_id"), "alg": row.get("alg"),
                "seed": row.get("seed"), **point})
    write("F07_delivery_cdf.csv", cdf_rows)
    write("F08_tail_ccdf.csv", ccdf_rows)

    latency_rows = []
    for row in rows:
        components = (row.get("full_cohort") or {}).get("latency_components") or {}
        latency_rows.append({
            "scenario": row.get("scenario_id"), "alg": row.get("alg"),
            "seed": row.get("seed"), **components,
            "packet_outcomes": (
                (row.get("capture") or {}).get("packet_outcomes") or {}).get("path"),
        })
    write("F09_latency_decomposition.csv", latency_rows)

    od_rows = []
    for row in rows:
        for item in row.get("od") or ():
            od_rows.append({
                "scenario": row.get("scenario_id"), "alg": row.get("alg"),
                "seed": row.get("seed"), "grouping": "od", **item})
        for item in row.get("traffic_cohorts") or ():
            od_rows.append({
                "scenario": row.get("scenario_id"), "alg": row.get("alg"),
                "seed": row.get("seed"), "grouping": "traffic_class", **item})
    write("F10_od_matrix.csv", od_rows)

    write("F11_performance_phase.csv", [{
        "scenario": row["scenario"], "alg": row["alg"], "seed": row["seed"],
        "target_age_ms": row["age_target_ms"],
        "observed_age_p95_ms": row["aoi_p95_ms"],
        "target_in_band_rate": (
            row.get("aoi") or {}).get("target_in_band_rate_all_offers"),
        "delivery_ratio": row["delivery_ratio"],
        "penalized_p99_s": row["penalized_p99_s"],
        "sustainability_claim": None,
        "claim_boundary": "single frozen post-hoc matrix; no convergence or significance claim",
    } for row in matrix_rows])

    pareto = []
    for scenario in ENV_SEEDS:
        candidates = [row for row in matrix_rows if row["scenario"] == scenario]
        for row in candidates:
            dominated = any(
                other["delivery_ratio"] >= row["delivery_ratio"]
                and other["penalized_p99_s"] <= row["penalized_p99_s"]
                and other["effective_goodput_bps"] >= row["effective_goodput_bps"]
                and (
                    other["delivery_ratio"] > row["delivery_ratio"]
                    or other["penalized_p99_s"] < row["penalized_p99_s"]
                    or other["effective_goodput_bps"] > row["effective_goodput_bps"])
                for other in candidates if other is not row)
            pareto.append({**row, "non_dominated": not dominated})
    write("F12_pareto.csv", pareto)

    dynamics = defaultdict(lambda: {
        "queue_link_samples": 0, "max_queue_bits": 0,
        "queue_bits_sum": 0.0, "observed_duration_s": 0.0,
    })
    burden = defaultdict(lambda: defaultdict(float))
    coverage = defaultdict(lambda: defaultdict(float))
    has_regions = False
    queue_columns = (
        "scenario", "alg", "seed", "window_start_s", "window_s", "sat",
        "direction", "peer", "generation", "mean_total_queue_bits",
        "max_total_queue_bits", "observed_duration_s", "distance_km",
        "distance_definition", "region_tag", "dist_to_R0_hops", "region_available",
        "excess_occupancy_seconds", "time_above_threshold_s",
    )
    region_columns = (*queue_columns, "available", "reason")
    with (
        (fig / "F13_congestion_spatial.csv").open(
            "w", newline="", encoding="utf-8") as spatial,
        (fig / "F14_congestion_distance_time.csv").open(
            "w", newline="", encoding="utf-8") as distance,
    ):
        spatial_writer = csv.DictWriter(spatial, fieldnames=queue_columns)
        distance_writer = csv.DictWriter(distance, fieldnames=region_columns)
        spatial_writer.writeheader()
        distance_writer.writeheader()
        for row in rows:
            for item in _iter_queue_windows(root, row):
                plot_row = {
                    **item, "scenario": row.get("scenario_id"),
                    "alg": row.get("alg"), "seed": row.get("seed"),
                }
                rendered = {key: scalar(plot_row.get(key)) for key in queue_columns}
                spatial_writer.writerow(rendered)
                region_available = bool(item.get("region_available"))
                has_regions |= region_available
                distance_writer.writerow({
                    **rendered, "available": region_available,
                    "reason": None if region_available else item.get("region_reason"),
                })
                key = (plot_row["scenario"], plot_row["alg"], plot_row["seed"],
                       item.get("window_start_s"))
                if region_available and item.get("active_generation_s", 0) > 0:
                    link = (item["region_tag"], item["sat"], item["peer"])
                    cohort = (key[0], key[2], key[1])
                    excess = item.get("excess_occupancy_seconds") or {}
                    if all(str(t) in excess for t in study.QueueEventAggregator.THRESHOLDS):
                        coverage[cohort][link] += float(item["active_generation_s"])
                        for t in study.QueueEventAggregator.THRESHOLDS:
                            burden[cohort][(*link, t)] += float(excess[str(t)])
                aggregate = dynamics[key]
                aggregate["queue_link_samples"] += 1
                aggregate["max_queue_bits"] = max(
                    aggregate["max_queue_bits"],
                    int(item.get("max_total_queue_bits") or 0))
                duration = float(item.get("observed_duration_s") or 0.0)
                aggregate["queue_bits_sum"] += float(
                    item.get("mean_total_queue_bits") or 0.0) * duration
                aggregate["observed_duration_s"] += duration

    path_rows = []
    for row in rows:
        for path, count in (row.get("paths") or {}).items():
            path_rows.append({
                "scenario": row.get("scenario_id"), "alg": row.get("alg"),
                "seed": row.get("seed"), "path": path,
                "delivered_packets": count,
                "trajectory_source": (
                    (row.get("capture") or {}).get(
                        "representative_trajectories_path")),
            })
    write("F15_flow_migration.csv", path_rows)

    relief_spread = list(_relief_spread_rows(rows, burden, coverage))
    write("F16_mitigation_spread.csv", relief_spread)

    write("F17_dynamics.csv", [{
        "scenario": key[0], "alg": key[1], "seed": key[2],
        "window_start_s": key[3],
        **value,
        "mean_total_queue_bits": (
            value["queue_bits_sum"] / value["observed_duration_s"]
            if value["observed_duration_s"] else None),
        "source": "native_queue_transition_time_integral_20ms",
    } for key, value in sorted(dynamics.items())])

    write("F18_packet_paths.csv", [{
        **row,
        "available": True,
        "note": "aggregate paths plus representative full trajectories file",
    } for row in path_rows])

    label_rows = []
    for row in rows:
        labels = row.get("labels") or {}
        capture = row.get("capture") or {}
        if labels or capture:
            label_rows.append({
                "scenario": row.get("scenario_id"), "alg": row.get("alg"),
                "seed": row.get("seed"),
                "available": True,
                **labels,
                "resource_events_path": capture.get("resource_events_path"),
                "timeline_path": capture.get("timeline_path"),
                "decisions_path": capture.get("decisions_path"),
                "topology_trace_path": capture.get("topology_trace_path"),
                "representative_trajectories_path": (
                    capture.get("representative_trajectories_path")),
                "scope": "raw native event streams; no counterfactual attribution",
            })
    write("F19_event_trace.csv", label_rows or [{
        "available": False,
        "reason": "no native resource/timeline/decision event streams",
    }])

    write("F20_prediction_calibration.csv", [{
        "scenario": row.get("scenario_id"), "alg": row.get("alg"),
        "seed": row.get("seed"),
        "labels_built": (row.get("labels") or {}).get("labels_built"),
        "c1_workload_checked": (
            row.get("labels") or {}).get("c1_workload_checked"),
        "c1_saturation_checked": (
            row.get("labels") or {}).get("c1_saturation_checked"),
        "c1_busy_checked": (row.get("labels") or {}).get("c1_busy_checked"),
        "c1_right_censored": (row.get("labels") or {}).get("c1_right_censored"),
        "c1_downstream_resource_unsupervised_ratio": (
            row.get("labels") or {}).get(
                "c1_downstream_resource_unsupervised_ratio"),
        "c1_coverage_by_load": json.dumps(
            (row.get("labels") or {}).get("c1_coverage_by_load"),
            sort_keys=True),
        "c1_coverage_by_age": json.dumps(
            (row.get("labels") or {}).get("c1_coverage_by_age"),
            sort_keys=True),
        "c1_coverage_by_congestion": json.dumps(
            (row.get("labels") or {}).get("c1_coverage_by_congestion"),
            sort_keys=True),
        "c1_coverage_by_hop": json.dumps(
            (row.get("labels") or {}).get("c1_coverage_by_hop"),
            sort_keys=True),
        "c1_b2_runtime": json.dumps(
            (row.get("learning") or {}).get("c1_b2_runtime"), sort_keys=True),
        "c1_gradient": json.dumps(
            (row.get("learning") or {}).get("c1_gradient"), sort_keys=True),
        "label_match_rate": (row.get("learning") or {}).get(
            "auxiliary_label_match_rate"),
        "auxiliary_supervision_terms": (row.get("learning") or {}).get(
            "auxiliary_supervision_terms"),
        "calibration_available": False,
        "reason": (
            "fixed-arrival labels are training auxiliaries; no independent "
            "action-intervention truth was collected for calibration claims"),
    } for row in rows if row.get("alg") in CANDIDATES])

    write("F21_resource_costs.csv", [{
        "scenario": row.get("scenario_id"), "alg": row.get("alg"),
        "seed": row.get("seed"),
        **(row.get("resource_usage") or {}),
        "control_bits": (row.get("resource_usage") or {}).get("control_bits_offered"),
    } for row in rows])

    ablation_rows = []
    for alg in CANDIDATES:
        selected = selection[alg]
        ablation_rows.append({
            "alg": alg, "variant": selected.get("candidate_variant"),
            "selected_round": selected.get("selected_round"),
            "ablation_executed": False,
            "available": False,
            "reason": (
                "required switches are implemented, but the frozen tonight "
                "matrix contains full/upgrade candidates only"),
        })
    write("F22_ablations.csv", ablation_rows)

    suff = _training_sufficiency(training)
    generalization = []
    for alg in CANDIDATES:
        generalization.append({
            "alg": alg,
            "training_status": suff["by_algorithm"][alg]["status"],
            "convergence_established": False,
            "selected_round": selection[alg]["selected_round"],
            "validation": selection[alg]["validation"],
            "test_scenarios": sorted(ENV_SEEDS),
        })
    write("F23_training_generalization.csv", generalization)

    write("F24_engineering_cost.csv", [{
        "scenario": row.get("scenario_id"), "alg": row.get("alg"),
        "seed": row.get("seed"), "elapsed_wall_s": row.get("elapsed_wall_s"),
        "decisions": (row.get("capture") or {}).get("decision_events", {}).get(
            "observed_events"),
        "train_steps": (row.get("learning") or {}).get("train_steps"),
        "torch_threads": (row.get("learning") or {}).get("torch_threads"),
        "checkpoint": row.get("checkpoint"),
        "rfc4737_available": (
            (row.get("flow_reordering") or {}).get("available")),
        "rfc4737_reason": (
            (row.get("flow_reordering") or {}).get("reason")),
        "rfc4737_delivered_packets": (
            (row.get("flow_reordering") or {}).get("delivered_packets")),
        "rfc4737_reordered_packets": (
            (row.get("flow_reordering") or {}).get("reordered_packets")),
        "rfc4737_reordered_packet_ratio": (
            (row.get("flow_reordering") or {}).get("reordered_packet_ratio")),
        "rfc4737_mean_reordering_extent": (
            (row.get("flow_reordering") or {}).get("mean_reordering_extent")),
        "rfc4737_denominator": "delivered_packets_in_receive_order",
        **(row.get("engineering_cost") or {}),
        "peak_rss_status": (
            "MEASURED_SELF_MAXRSS" if row.get("engineering_cost")
            else "NOT_MEASURED_IN_CELL_SUMMARY"),
    } for row in rows])

    coverage = {
        "F01": ("implemented", "native topology and start-of-run positions"),
        "F02": ("implemented", "AoI from arrived cache samples"),
        "F03": ("implemented", "source-checked algorithm architecture metadata"),
        "F04": ("implemented", "training/validation summaries"),
        "F05": ("implemented", "frozen external-world matrix identity"),
        "F06": ("implemented", "native cohort QoS and load"),
        "F07": ("implemented" if cdf_rows else "unavailable",
                "full offered denominator; exact step points in cell sidecars"),
        "F08": ("implemented" if ccdf_rows else "unavailable",
                "delivered and completion-penalized cohort CCDF"),
        "F09": ("implemented", "per-delivered-packet latency components"),
        "F10": ("implemented", "OD and traffic-class cohorts"),
        "F11": ("implemented", "frozen performance-phase points"),
        "F12": ("implemented", "native non-dominated table"),
        "F13": ("implemented", "native 20ms queue windows with link geometry"),
        "F14": ("implemented" if has_regions else "partial",
                "distance to a frozen hot reference region when available"),
        "F15": ("implemented", "delivered path bit/packet counts"),
        "F16": ("implemented" if any(row["available"] for row in relief_spread)
                else "unavailable", "paired policy-level excess queue area"),
        "F17": ("implemented", "native queue-transition 20ms dynamics"),
        "F18": ("implemented", "aggregate paths plus representative trajectories"),
        "F19": ("implemented", "raw native resource/timeline/decision streams"),
        "F20": ("unavailable", "requires independent intervention/calibration truth"),
        "F21": ("implemented", "actual/failed/censored bit-hop and control costs"),
        "F22": ("unavailable", "ablation experiments were not run in this matrix"),
        "F23": ("implemented", "fixed-budget training and held-out generalization"),
        "F24": ("partial", "wall time, CPU and self max-RSS"),
    }
    _json_write(fig / "metric-coverage.json", {
        "schema": "four-routing-metric-coverage/v1",
        "charts": {
            key: {"status": value[0], "evidence": value[1]}
            for key, value in coverage.items()
        },
        "rules": {
            "partial": "a real source exists but at least one requested dimension is absent",
            "unavailable": "no truthful source exists; no proxy or synthetic value was inserted",
            "claim_boundary": "coverage is not an algorithm-effectiveness result",
        },
    })
    _json_write(fig / "manifest.json", {
        "schema": "four-routing-figure-data/v2",
        "files": sorted(path.name for path in fig.glob("*.csv")),
        "status": "DERIVED_FROM_NATIVE_KERNEL_CELLS",
        "not_experimental_claim": True,
        "missing_data_is_explicit": True,
        "metric_coverage": "metric-coverage.json",
    })

def _checkpoint_identity(path: Path | None, label: str,
                        metadata: Path | None = None) -> dict | None:
    if path is None:
        return None
    path = Path(path)
    metadata = Path(metadata) if metadata is not None else path.with_name("metadata.json")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} checkpoint is missing or symbolic: {path}")
    if metadata.is_symlink() or not metadata.is_file():
        raise ValueError(f"{label} checkpoint metadata missing: {metadata}")
    value = json.loads(metadata.read_text())
    if value.get("checkpoint_sha256") not in {None, _sha(path)}:
        raise ValueError(f"{label} checkpoint metadata SHA mismatch")
    expected = {"B4": ("ddqn", "neighbor_1hop"),
                "B5": ("ddqn", "GAT")}.get(label)
    if expected is not None:
        if (value.get("algorithm"), value.get("contract")) != expected:
            raise ValueError(
                f"{label} identity mismatch: expected {expected}, got "
                f"{(value.get('algorithm'), value.get('contract'))}")
        if value.get("weights_purpose") not in {None, "trained"}:
            raise ValueError(f"{label} is not declared as trained weights")
    parts = path.resolve().parts
    source_run = parts[parts.index("runs") + 1] if "runs" in parts and         parts.index("runs") + 1 < len(parts) else None
    return {
        "path": str(path.resolve()), "sha256": _sha(path),
        "metadata_path": str(metadata.resolve()), "metadata_sha256": _sha(metadata),
        "algorithm": value.get("algorithm"), "contract": value.get("contract"),
        "weights_purpose": value.get("weights_purpose"),
        "source_run": source_run,
        "training_seed": value.get("seed"),
        "train_steps": value.get("train_steps"),
        "transitions": value.get("transitions"),
    }


def build_manifest(root: Path, b4, b5, *, b4_metadata=None, b5_metadata=None,
                   scenarios: dict | None = None,
                   workers: int = 6, budget_hours: float = 8.0,
                   cpu_list: str = "0-23",
                   memory_limit_gib: float = 64.0,
                   created_at: str | None = None,
                   write: bool = True) -> dict:
    tasks = []
    for scenario, seeds in ENV_SEEDS.items():
        for seed in seeds:
            world = {}
            if scenarios is not None:
                meta = json.loads(
                    (scenarios[(scenario, seed)] / "scenario.json").read_text())
                world = _world_identity(meta)
            for alg in ALGORITHMS:
                tasks.append({
                    "scenario": scenario, "seed": seed, "alg": alg,
                    "age_target_ms": AGE_TARGETS[scenario],
                    "cell_id": _cell_id(scenario, seed, alg),
                    "candidate_variant": CANDIDATE_VARIANTS.get(alg, "native"),
                    "external_world": world,
                })
    validation_tasks = [
        {"scenario": VALIDATION_SCENARIO, "seed": seed, "alg": alg,
         "round": round_no,
         "model_seed": TRAIN_SEED}
        for alg in CANDIDATES for round_no in range(1, TRAIN_ROUNDS + 1)
        for seed in VALIDATION_SEEDS]
    training_tasks = [
        {"scenario": TRAIN_SCENARIO, "seed": TRAIN_SCENARIO_SEED,
         "alg": alg, "round": round_no, "model_seed": TRAIN_SEED,
         "candidate_variant": CANDIDATE_VARIANTS[alg]}
        for alg in CANDIDATES for round_no in range(1, TRAIN_ROUNDS + 1)]
    pairing = validate_paired_worlds(scenarios) if scenarios is not None else None
    release = _release_identity()
    value = {
        "schema": "four-routing-matrix/v2",
        "created_at": created_at or time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen": True,
        "environment_seeds": {key: list(value)
                              for key, value in ENV_SEEDS.items()},
        "test_scenario_cells": 13,
        "algorithms": list(ALGORITHMS),
        "baseline_registry": {
            "SP": {"identity": "native_minimum_propagation_legal_egress"},
            "ANALYTIC": {"identity": "native_info_physical_analytic"},
            "B4": {"identity": "ddqn", "contract": "neighbor_1hop"},
            "B5": {"identity": "ddqn", "contract": "GAT"},
            "B6_NOT_IN_MATRIX": {"identity": "primal_cvar"},
        },
        "candidate_contracts": dict(CANDIDATE_CONTRACTS),
        "candidate_variants": dict(CANDIDATE_VARIANTS),
        "test_tasks": tasks,
        "test_task_count": len(tasks),
        "training_tasks": training_tasks,
        "predictor_warmstart": {
            "alg": "C3", "scenario": TRAIN_SCENARIO, "seed": C3_WARMSTART_SEED,
            "stage": "predictor_warmstart", "cells": 1,
        },
        "training_task_count": len(training_tasks),
        "validation_tasks": validation_tasks,
        "validation_task_count": len(validation_tasks),
        "training": {
            "candidates": list(CANDIDATES), "rounds": TRAIN_ROUNDS,
            "scenario": TRAIN_SCENARIO, "seed": TRAIN_SCENARIO_SEED,
            "train_seed": TRAIN_SEED,
            "model_seed_count": len(CANDIDATES),
            "checkpoint_count_per_candidate": TRAIN_ROUNDS,
            "selection_source": "independent_validation_only",
        },
        "validation": {
            "scenario": VALIDATION_SCENARIO,
            "seeds": list(VALIDATION_SEEDS),
            "disjoint_from_test_seeds": not bool(
                set(VALIDATION_SEEDS) & {
                    seed for values in ENV_SEEDS.values() for seed in values}),
            "max_checkpoint_tasks": len(validation_tasks),
        },
        "paired_external_worlds": pairing,
        "b4_checkpoint": _checkpoint_identity(b4, "B4", b4_metadata),
        "b5_checkpoint": _checkpoint_identity(b5, "B5", b5_metadata),
        "physical_contract": {
            "constellation": "66 satellites, 6 planes, 780 km",
            "isl_buffer_bits": 2_400_000,
            "packet_bits": 131_072,
            "duration_s": 36.0,
            "control_interval_s": 0.05,
            "deadline": "disabled",
            "retry": "disabled",
        },
        "scheduling": {
            "workers": int(workers), "threads_per_worker": 1,
            "training_threads_per_cell": 4,
            "validation_threads_per_cell": 2,
            "test_threads_per_cell": 1,
            "total_cpu_threads": int(workers),
            "cpu_budget": 24, "cpu_list": str(cpu_list),
            "memory_limit_gib": float(memory_limit_gib),
            "per_worker_memory_limit_gib": (
                float(memory_limit_gib) / max(1, int(workers))),
            "wall_budget_hours": float(budget_hours),
            "ordering": "training_rounds_then_validation_then_tests",
            "checkpoint_persistence": "per cell atomically before next dependent stage",
            "resume": "passed cells are reused; failed/partial attempts are quarantined",
        },
        "release": release,
        "release_run_dir": str(root),
        "execution_class": release.get("execution_class"),
        "formal_mode_status": release.get("formal_mode_status"),
        "research_eligible": False,
        "research_eligibility_reason": (
            "T1 canonical single-config FORMAL_RUN migration, independent review, "
            "authorization and post-run analysis recomputation are separate gates"),
        "figure_contract": {
            "source": "candidate-handoff/visualization/README.md",
            "chart_classes": 24,
            "outputs": "figure-data/F01..F24",
        },
    }
    canonical = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    value["matrix_sha256"] = hashlib.sha256(canonical).hexdigest()
    if write:
        _json_write(root / "matrix-manifest.json", value)
        _json_write(root / "matrix-frozen.json", value)
    return value


PILOT_TEST_SCENARIO = "E03"
PILOT_TEST_SEED = 45
PILOT_TRAIN_SCENARIO = "E03"
PILOT_TRAIN_SEED = 11
PILOT_VALIDATION_SCENARIO = "E01"
PILOT_VALIDATION_SEED = 101


def run_pilot(root: Path, *, b4: Path, b5: Path, b4_metadata: Path,
              b5_metadata: Path, workers: int, deadline: float,
              timeout_s: int, cpu_list: str,
              memory_limit_gib: float) -> dict:
    """Small exact-release diagnostic: 4 train, 4 validation, 8 test cells.

    This is deliberately not a substitute for the 104-cell matrix. It exercises
    every data source used by F01-F24 with real native cells while keeping the
    run small enough to inspect before an overnight launch.
    """
    scenarios = {}
    for scenario, seed in (
            (PILOT_TRAIN_SCENARIO, PILOT_TRAIN_SEED),
            (TRAIN_SCENARIO, C3_WARMSTART_SEED),
            (PILOT_VALIDATION_SCENARIO, PILOT_VALIDATION_SEED),
            (PILOT_TEST_SCENARIO, PILOT_TEST_SEED)):
        path = root / "inputs" / f"{scenario}-s{seed}"
        study.build_scenario_input(path, scenario=scenario, seed=seed)
        scenarios[(scenario, seed)] = path

    manifest = {
        "schema": "four-routing-pilot/v1",
        "scope": "diagnostic_pilot_not_formal_matrix",
        "physical_contract": {
            "constellation": "66 satellites / 6 planes / 780 km",
            "isl_buffer_bits": 2_400_000,
            "packet_bits": 131_072,
            "duration_s": 36.0,
            "control_interval_s": 0.05,
            "deadline": "disabled",
            "retry": "disabled",
        },
        "train": {"scenario": PILOT_TRAIN_SCENARIO,
                  "seed": PILOT_TRAIN_SEED,
                  "rounds_per_candidate": 1,
                  "c3_predictor_warmstart_seed": C3_WARMSTART_SEED},
        "validation": {"scenario": PILOT_VALIDATION_SCENARIO,
                       "seed": PILOT_VALIDATION_SEED},
        "test": {"scenario": PILOT_TEST_SCENARIO,
                 "seed": PILOT_TEST_SEED, "algorithms": list(ALGORITHMS)},
        "research_eligible": False,
        "claim_boundary": (
            "diagnostic plumbing and data-source exercise only; not an "
            "algorithm-effectiveness or convergence result"),
    }
    _json_write(root / "pilot-manifest.json", manifest)

    # One independent training transition per candidate. This gives a fixed
    # diagnostic budget and never feeds the test scenario into model selection.
    training = {alg: [] for alg in CANDIDATES}
    round_jobs = []
    for alg in CANDIDATES:
        cell = root / "training" / f"{alg}-pilot"
        spec = _task_spec(
            PILOT_TRAIN_SCENARIO, PILOT_TRAIN_SEED, alg,
            input_dir=scenarios[(PILOT_TRAIN_SCENARIO, PILOT_TRAIN_SEED)],
            mode="train", age_target=50.0,
            variant=CANDIDATE_VARIANTS[alg], threads=4)
        round_jobs.append((alg, cell, spec))
    per_cell_memory_gib = memory_limit_gib / max(1, min(workers, 4))
    with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        futures = {
            pool.submit(
                _execute_training_cell, cell, spec,
                warmstart_input=scenarios[(TRAIN_SCENARIO, C3_WARMSTART_SEED)],
                global_deadline=deadline, cpu_list=cpu_list,
                memory_limit_gib=per_cell_memory_gib): (alg, cell, spec)
            for alg, cell, spec in round_jobs
        }
        for future in as_completed(futures):
            alg, cell, _spec = futures[future]
            future.result()
            sim = cell / "sim" / {
                "C1": "pa_msc_dmd", "C2": "ipa_pmc_mirror",
                "C3": "pa_msc_pair", "C4": "aether_rl"}[alg]
            checkpoint = sim / "online.pt"
            metadata = sim / "metadata.json"
            if not checkpoint.is_file() or not metadata.is_file():
                raise RuntimeError(f"pilot training produced no checkpoint: {alg}")
            training[alg].append({
                "round": 1, "cell": str(cell),
                "checkpoint": str(checkpoint), "metadata": str(metadata),
                "checkpoint_sha256": _sha(checkpoint),
                "metadata_sha256": _sha(metadata),
                "resume_path": str(sim),
                "candidate_variant": CANDIDATE_VARIANTS[alg],
            })
    _json_write(root / "pilot-training-checkpoints.json", training)

    validation = {alg: [] for alg in CANDIDATES}
    validation_jobs = []
    for alg in CANDIDATES:
        ckpt = training[alg][0]
        cell = root / "validation" / f"{alg}-pilot-s{PILOT_VALIDATION_SEED}"
        spec = _task_spec(
            PILOT_VALIDATION_SCENARIO, PILOT_VALIDATION_SEED, alg,
            input_dir=scenarios[(PILOT_VALIDATION_SCENARIO,
                                 PILOT_VALIDATION_SEED)],
            mode="eval", age_target=20.0,
            variant=CANDIDATE_VARIANTS[alg], threads=2)
        validation_jobs.append((alg, ckpt, cell, spec))
    with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        futures = {
            pool.submit(
                _execute, cell, spec,
                checkpoint=Path(ckpt["checkpoint"]),
                metadata=Path(ckpt["metadata"]),
                timeout_s=max(60, min(7200, int(deadline - time.monotonic()))),
                global_deadline=deadline, cpu_list=cpu_list,
                memory_limit_gib=per_cell_memory_gib): (alg, ckpt, cell, spec)
            for alg, ckpt, cell, spec in validation_jobs
        }
        for future in as_completed(futures):
            alg, ckpt, cell, _spec = futures[future]
            summary = future.result()
            validation[alg].append({
                "round": 1, "seed": PILOT_VALIDATION_SEED,
                "cell": str(cell), "summary": summary,
                "score": list(_score(summary)),
            })
    selection = {}
    for alg in CANDIDATES:
        value = validation[alg][0]
        selection[alg] = {
            **training[alg][0],
            "selected_round": 1,
            "validation_seeds": [PILOT_VALIDATION_SEED],
            "validation": [{
                "round": 1, "validation_seeds": [PILOT_VALIDATION_SEED],
                "mean_delivery_ratio": value["score"][0],
                "worst_penalized_p99_s": -value["score"][1],
                "mean_effective_goodput_bps": value["score"][2],
                "cells": [value["cell"]],
            }],
            "selection_rule": "single-round pilot; validation-only, no test read",
        }
    _json_write(root / "pilot-checkpoint-selection.json", selection)

    test_jobs = []
    for alg in ALGORITHMS:
        cell = root / "tests" / _cell_id(
            PILOT_TEST_SCENARIO, PILOT_TEST_SEED, alg, purpose="pilot")
        spec = _task_spec(
            PILOT_TEST_SCENARIO, PILOT_TEST_SEED, alg,
            input_dir=scenarios[(PILOT_TEST_SCENARIO, PILOT_TEST_SEED)],
            mode="eval", age_target=50.0,
            variant=(selection.get(alg, {}).get("candidate_variant")
                     or CANDIDATE_VARIANTS.get(alg, "full")), threads=1)
        if alg in CANDIDATES:
            ckpt = Path(selection[alg]["checkpoint"])
            meta = Path(selection[alg]["metadata"])
        else:
            ckpt, meta = _checkpoint_for(root, alg, b4, b5,
                                          b4_metadata, b5_metadata)
        test_jobs.append((cell, spec, ckpt, meta))
    rows = []
    with ThreadPoolExecutor(max_workers=min(workers, len(test_jobs))) as pool:
        futures = {
            pool.submit(
                _execute, cell, spec, checkpoint=ckpt, metadata=meta,
                timeout_s=max(60, min(7200, int(deadline - time.monotonic()))),
                global_deadline=deadline, cpu_list=cpu_list,
                memory_limit_gib=per_cell_memory_gib): (cell, spec)
            for cell, spec, ckpt, meta in test_jobs
        }
        for future in as_completed(futures):
            cell, spec = futures[future]
            value = future.result()
            value["cell_id"] = cell.name
            rows.append(value)
    _json_write(root / "pilot-test-summaries.json", rows)
    export_artifacts(root, training, selection, rows)
    result = {
        "schema": "four-routing-pilot-result/v1",
        "status": "completed",
        "training_cells": len(CANDIDATES),
        "validation_cells": len(CANDIDATES),
        "test_cells": len(rows),
        "figure_data": "figure-data/F01..F24",
        "research_eligible": False,
    }
    _json_write(root / "pilot-result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage", choices=(
        "all", "train", "validate", "test"), default="all")
    parser.add_argument("--prefix", default="four-routing-20261130")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--budget-hours", type=float, default=8.0)
    parser.add_argument("--cpu-list", default="0-23")
    parser.add_argument("--memory-limit-gib", type=float, default=64.0)
    parser.add_argument("--min-free-gib", type=float, default=20.0)
    parser.add_argument("--b4-checkpoint", type=Path)
    parser.add_argument("--b5-checkpoint", type=Path)
    parser.add_argument("--b4-metadata", type=Path)
    parser.add_argument("--b5-metadata", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args(argv)
    root = _run_dir() / "four-routing-matrix" / args.prefix
    if args.describe:
        print(json.dumps({
            "pilot": {
                "train_tasks": len(CANDIDATES),
                "predictor_warmstart_tasks": 1,
                "validation_tasks": len(CANDIDATES),
                "test_tasks": len(ALGORITHMS),
                "train_scenario": PILOT_TRAIN_SCENARIO,
                "test_scenario": PILOT_TEST_SCENARIO,
            },
            "test_tasks": sum(len(v) for v in ENV_SEEDS.values()) * len(ALGORITHMS),
            "validation_tasks": len(CANDIDATES) * TRAIN_ROUNDS * len(VALIDATION_SEEDS),
            "training_tasks": len(CANDIDATES) * TRAIN_ROUNDS,
            "predictor_warmstart_tasks": 1,
            "validation_seeds": VALIDATION_SEEDS,
            "algorithms": ALGORITHMS,
            "candidate_variants": CANDIDATE_VARIANTS,
        }, indent=2))
        return
    if args.workers < 1 or args.workers > 24:
        raise ValueError("workers must be in [1,24]; train uses 4 threads/cell, validation 2, test 1")
    if args.budget_hours <= 0:
        raise ValueError("budget-hours must be > 0")
    if args.memory_limit_gib <= 0:
        raise ValueError("memory-limit-gib must be > 0")
    if not args.cpu_list or any(
            char not in "0123456789,-" for char in args.cpu_list):
        raise ValueError("cpu-list contains unsafe characters")
    existing_root = root.exists() and any(root.iterdir())
    if existing_root and not args.resume:
        raise ValueError(
            "matrix output already exists; pass --resume to continue an "
            "unfinished attempt or choose a new --prefix")
    b4 = args.b4_checkpoint
    b5 = args.b5_checkpoint
    if b4 is None and "T1_INPUT_B4_CHECKPOINT" in os.environ:
        b4 = Path(os.environ["T1_INPUT_B4_CHECKPOINT"])
    if b5 is None and "T1_INPUT_B5_CHECKPOINT" in os.environ:
        b5 = Path(os.environ["T1_INPUT_B5_CHECKPOINT"])
    b4_metadata = args.b4_metadata
    b5_metadata = args.b5_metadata
    if b4_metadata is None and "T1_INPUT_B4_METADATA" in os.environ:
        b4_metadata = Path(os.environ["T1_INPUT_B4_METADATA"])
    if b5_metadata is None and "T1_INPUT_B5_METADATA" in os.environ:
        b5_metadata = Path(os.environ["T1_INPUT_B5_METADATA"])
    _checkpoint_identity(b4, "B4", b4_metadata)
    _checkpoint_identity(b5, "B5", b5_metadata)
    if not args.dry_run and args.pilot and (b4 is None or b5 is None):
        raise ValueError("B4 and B5 legal checkpoints are required for the pilot")
    if not args.dry_run and not args.pilot and args.stage in {"all", "test"}             and (b4 is None or b5 is None):
        raise ValueError("B4 and B5 legal checkpoints are required for all 104 tests")
    root.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(root).free / 1024 ** 3
    if free_gib < args.min_free_gib:
        raise RuntimeError(
            f"disk free {free_gib:.1f} GiB < required {args.min_free_gib:.1f} GiB")
    deadline = time.monotonic() + args.budget_hours * 3600.0
    if args.pilot and args.dry_run:
        print(json.dumps({
            "schema": "four-routing-pilot/v1",
            "dry_run": True,
            "train": {
                "scenario": PILOT_TRAIN_SCENARIO,
                "seed": PILOT_TRAIN_SEED,
                "rounds_per_candidate": 1,
            },
            "validation": {
                "scenario": PILOT_VALIDATION_SCENARIO,
                "seed": PILOT_VALIDATION_SEED,
            },
            "test": {
                "scenario": PILOT_TEST_SCENARIO,
                "seed": PILOT_TEST_SEED,
                "algorithms": list(ALGORITHMS),
            },
            "physical_contract": {
                "constellation": "66 satellites / 6 planes / 780 km",
                "isl_buffer_bits": 2_400_000,
                "packet_bits": 131_072,
                "duration_s": 36.0,
                "control_interval_s": 0.05,
            },
        }, indent=2))
        return
    if args.pilot:
        result = run_pilot(
            root, b4=b4, b5=b5, b4_metadata=b4_metadata,
            b5_metadata=b5_metadata, workers=args.workers,
            deadline=deadline, timeout_s=args.timeout_seconds,
            cpu_list=args.cpu_list, memory_limit_gib=args.memory_limit_gib)
        print(json.dumps(result, indent=2))
        return
    scenarios = _scenario_inputs(root)
    pairing = validate_paired_worlds(scenarios)
    old_frozen = (
        json.loads((root / "matrix-frozen.json").read_text())
        if args.resume and (root / "matrix-frozen.json").is_file() else None)
    manifest = build_manifest(
        root, b4, b5, b4_metadata=b4_metadata, b5_metadata=b5_metadata,
        scenarios=scenarios, workers=args.workers,
        budget_hours=args.budget_hours, cpu_list=args.cpu_list,
        memory_limit_gib=args.memory_limit_gib,
        created_at=(None if old_frozen is None else old_frozen.get("created_at")),
        write=not args.resume)
    if old_frozen is not None and manifest["matrix_sha256"] != old_frozen.get(
            "matrix_sha256"):
        raise ValueError(
            "resume matrix identity differs from the frozen matrix; refusing "
            "to mix environments, checkpoints, seeds or budgets")
    if args.resume and old_frozen is None:
        _json_write(root / "matrix-manifest.json", manifest)
        _json_write(root / "matrix-frozen.json", manifest)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    try:
        training = None
        selection = None
        rows = None
        if args.stage in {"all", "train"}:
            _json_write(root / "stage-progress.json", {
                "schema": "four-routing-stage-progress/v1",
                "matrix_sha256": manifest["matrix_sha256"],
                "stage": "training_started",
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            training = train_candidates(
                root, scenarios, workers=min(4, args.workers),
                deadline=deadline, cpu_list=args.cpu_list,
                memory_limit_gib=args.memory_limit_gib)
            _json_write(root / "matrix-train-result.json", {
                "schema": "four-routing-train-result/v1",
                "matrix_sha256": manifest["matrix_sha256"],
                "status": "completed",
                "training_checkpoints": training,
                "training_sufficiency": _training_sufficiency(training),
            })
        else:
            training = json.loads(
                (root / "training-checkpoints.json").read_text())
        if args.stage == "train":
            print(json.dumps({
                "status": "train_completed",
                "matrix_sha256": manifest["matrix_sha256"],
                "training_tasks": len(CANDIDATES) * TRAIN_ROUNDS,
            }, indent=2))
            return
        if args.stage in {"all", "validate"}:
            _json_write(root / "stage-progress.json", {
                "schema": "four-routing-stage-progress/v1",
                "matrix_sha256": manifest["matrix_sha256"],
                "stage": "validation_started",
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            selection = validate_candidates(
                root, scenarios, training, deadline=deadline,
                cpu_list=args.cpu_list,
                memory_limit_gib=args.memory_limit_gib)
            _json_write(root / "matrix-validation-result.json", {
                "schema": "four-routing-validation-result/v1",
                "matrix_sha256": manifest["matrix_sha256"],
                "status": "completed",
                "selected_checkpoints": selection,
                "completed_validation_cells": len(
                    CANDIDATES) * TRAIN_ROUNDS * len(VALIDATION_SEEDS),
            })
        else:
            selection = json.loads(
                (root / "checkpoint-selection.json").read_text())
        if args.stage == "validate":
            print(json.dumps({
                "status": "validation_completed",
                "matrix_sha256": manifest["matrix_sha256"],
                "validation_tasks": len(
                    CANDIDATES) * TRAIN_ROUNDS * len(VALIDATION_SEEDS),
            }, indent=2))
            return
        _json_write(root / "stage-progress.json", {
            "schema": "four-routing-stage-progress/v1",
            "matrix_sha256": manifest["matrix_sha256"],
            "stage": "tests_started",
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        rows = run_tests(
            root, scenarios, selection, b4, b5, args.workers,
            b4_metadata, b5_metadata,
            deadline, args.timeout_seconds, args.cpu_list,
            args.memory_limit_gib)
        export_artifacts(root, training, selection, rows)
        _json_write(root / "stage-progress.json", {
            "schema": "four-routing-stage-progress/v1",
            "matrix_sha256": manifest["matrix_sha256"],
            "stage": "artifacts_completed",
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    except Exception as exc:
        _json_write(root / "matrix-failure.json", {
            "schema": "four-routing-matrix-failure/v1",
            "matrix_sha256": manifest["matrix_sha256"],
            "stage": args.stage,
            "failed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "partial_artifacts_preserved": True,
            "resume_supported": True,
        })
        raise

    final = {
        **manifest,
        "status": "completed",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_test_cells": len(rows),
        "completed_validation_cells": len(
            CANDIDATES) * TRAIN_ROUNDS * len(VALIDATION_SEEDS),
        "selected_checkpoints": {
            alg: {
                "round": value["selected_round"],
                "checkpoint": value["checkpoint"],
                "checkpoint_sha256": value["checkpoint_sha256"],
                "validation": value["validation"],
            } for alg, value in selection.items()},
        "training_sufficiency": _training_sufficiency(training),
        "paired_external_worlds": pairing,
        "performance_claims": [],
        "formal_research_eligible": False,
        "not_a_formal_run": manifest["execution_class"] != "formal",
    }
    _json_write(root / "matrix-result.json", final)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
