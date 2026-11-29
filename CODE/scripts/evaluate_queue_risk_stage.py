#!/usr/bin/env python3
"""Evaluate completed mean/CVaR queue-risk checkpoints without retraining."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.scripts import pigou_study
from CODE.scripts import stale_state_scenarios


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_path(rows: list[dict], path: tuple[str, ...]):
    values = []
    for row in rows:
        value = row
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    return sum(values) / len(values) if values else None


def _aggregate(rows: list[dict]) -> dict:
    return {
        "seeds": [row["seed"] for row in rows],
        "pdr": _mean_path(rows, ("delivery_rate",)),
        "queue_p99_s": _mean_path(rows, ("queue_wait", "p99_s")),
        "queue_cvar_s": _mean_path(rows, ("queue_wait", "cvar_s")),
        "queue_observation_coverage": all(
            bool(row["queue_observation"]["fair_band_coverage"])
            for row in rows),
        "runs": rows,
    }


def _audit_tail(path: str) -> dict | None:
    rolling = _load(Path(path)).get("rolling") or []
    return rolling[-1] if rolling else None


def _bounded_delta(new, old, abs_tol, rel_tol) -> bool:
    if new is None or old is None:
        return False
    return abs(float(new) - float(old)) <= max(
        float(abs_tol), float(rel_tol) * abs(float(old)))


def _convergence_between(validation, arm, previous, current,
                         arm_results, rules) -> dict:
    left = validation[arm][previous]
    right = validation[arm][current]
    queue_p99 = _bounded_delta(
        right["queue_p99_s"], left["queue_p99_s"],
        rules["queue_p99_abs_tol_s"], rules["queue_p99_rel_tol"])
    queue_cvar = _bounded_delta(
        right["queue_cvar_s"], left["queue_cvar_s"],
        rules["queue_cvar_abs_tol_s"], rules["queue_cvar_rel_tol"])
    pdr = (right["pdr"] is not None and left["pdr"] is not None
           and abs(right["pdr"] - left["pdr"]) <= rules["pdr_abs_tol"])
    previous_artifact = next(
        item for item in arm_results[arm]["checkpoints"]
        if item["step"] == previous)
    current_artifact = next(
        item for item in arm_results[arm]["checkpoints"]
        if item["step"] == current)
    previous_audit = _audit_tail(previous_artifact["audit_path"])
    current_audit = _audit_tail(current_artifact["audit_path"])
    loss_stable = gradient_stable = output_stable = False
    if previous_audit is not None and current_audit is not None:
        old_loss = float(previous_audit["total_loss"])
        new_loss = float(current_audit["total_loss"])
        loss_stable = abs(new_loss - old_loss) <= max(
            1e-12, rules["loss_rel_tol"] * abs(old_loss))
        old_grad = float(previous_audit["gradient_norm"])
        new_grad = float(current_audit["gradient_norm"])
        gradient_stable = abs(new_grad - old_grad) <= max(
            1e-12, rules["gradient_norm_rel_tol"] * abs(old_grad))
        output_stable = float(
            current_audit["probe_output_delta_linf"]) <= float(
                rules["probe_output_delta_max"])
    return {
        "from_step": int(previous),
        "to_step": int(current),
        "queue_p99_stable": bool(queue_p99),
        "queue_cvar_stable": bool(queue_cvar),
        "pdr_stable": bool(pdr),
        "loss_stable": bool(loss_stable),
        "gradient_norm_stable": bool(gradient_stable),
        "probe_output_stable": bool(output_stable),
        "passed": bool(queue_p99 and queue_cvar and pdr and loss_stable
                       and gradient_stable and output_stable),
    }


def evaluate_stage(stage_path: Path, *, scene: str, load: str,
                   validation_seeds: list[int], test_seeds: list[int],
                   eval_workers: int, stop_after: str,
                   convergence: dict) -> dict:
    root = pigou_study._release_run_dir()
    stage = _load(stage_path)
    arms = stage.get("arms")
    if not isinstance(arms, dict) or set(arms) != {
            "risk_neutral", "queue_cvar"}:
        raise ValueError("training stage must contain both paired arms")
    expected_steps = {int(step) for step in stage.get("checkpoint_steps", ())}
    for arm in arms.values():
        if {int(item["step"]) for item in arm.get("checkpoints", ())} != \
                expected_steps:
            raise ValueError("training-stage checkpoint identities disagree")

    input_by_seed = {
        seed: stale_state_scenarios.build(
            root / "validation-inputs" / f"s{seed}", seed=seed,
            scene=scene, load=load)
        for seed in validation_seeds
    }
    tasks = [
        (root, input_by_seed[seed], {
            "risk_alpha": 0.75,
            "queue_observation": {
                "age_ms": 50.0, "band_ms": 50.0, "fallback": "missing"},
        }, arm, artifact, result["objective"], seed, "validation")
        for arm, result in arms.items()
        for artifact in result["checkpoints"]
        for seed in validation_seeds
    ]
    with ProcessPoolExecutor(
            max_workers=min(eval_workers, len(tasks)),
            mp_context=get_context("spawn")) as pool:
        validation_rows = list(pool.map(
            pigou_study._evaluate_queue_risk_artifact, tasks))

    validation = {arm: {} for arm in arms}
    jobs = [(arm, artifact) for arm, result in arms.items()
            for artifact in result["checkpoints"]]
    for arm, artifact in jobs:
        step = int(artifact["step"])
        rows = [row for row in validation_rows
                if row["arm"] == arm and row["checkpoint_step"] == step]
        validation[arm][step] = _aggregate(rows)

    convergence_result = {}
    common = None
    for arm, result in arms.items():
        steps = [int(item["step"]) for item in result["checkpoints"]]
        checks = [
            _convergence_between(
                validation, arm, previous, current, arms, convergence)
            for previous, current in zip(steps, steps[1:])
        ]
        passing = {steps[0]}
        passing.update(check["to_step"] for check in checks
                       if check["passed"])
        convergence_result[arm] = {
            "checks": checks,
            "passing_steps": sorted(passing),
            "converged": len(passing) > 1,
        }
        candidates = {
            check["to_step"] for check in checks if check["passed"]
        }
        common = candidates if common is None else common & candidates
    selected_step = min(common) if common else None
    status = "VALIDATION_SELECTED" if selected_step is not None else "NOT_CONVERGED"

    tests = {}
    if selected_step is not None and stop_after == "test":
        selected = {
            arm: next(item for item in result["checkpoints"]
                      if int(item["step"]) == selected_step)
            for arm, result in arms.items()
        }
        test_tasks = [
            (root, stale_state_scenarios.build(
                root / "test-inputs" / f"s{seed}", seed=seed,
                scene=scene, load=load), {
                    "risk_alpha": 0.75,
                    "queue_observation": {
                        "age_ms": 50.0, "band_ms": 50.0,
                        "fallback": "missing"},
                }, arm, artifact, arms[arm]["objective"], seed, "test")
            for arm, artifact in selected.items()
            for seed in test_seeds
        ]
        with ProcessPoolExecutor(
                max_workers=min(eval_workers, len(test_tasks)),
                mp_context=get_context("spawn")) as pool:
            test_rows = list(pool.map(
                pigou_study._evaluate_queue_risk_artifact, test_tasks))
        tests = {
            arm: [row for row in test_rows if row["arm"] == arm]
            for arm in arms
        }

    report = {
        "schema": "leo-sim-queue-risk-evaluation-stage/v1",
        "training_stage_path": str(stage_path),
        "training_stage_sha256": pigou_study.sha(stage_path),
        "scene": scene,
        "load": load,
        "validation_seeds": validation_seeds,
        "test_seeds": test_seeds,
        "validation": validation,
        "convergence": convergence_result,
        "selected_step": selected_step,
        "status": status,
        "test": tests,
    }
    pigou_study._json_write(root / "evaluation-stage.json", report)
    print(json.dumps({
        "status": status, "selected_step": selected_step,
        "report": str(root / "evaluation-stage.json"),
    }, sort_keys=True), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-stage", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--load", default="overload")
    parser.add_argument("--validation-seeds", required=True)
    parser.add_argument("--test-seeds", required=True)
    parser.add_argument("--eval-workers", type=int, default=6)
    parser.add_argument("--stop-after", choices=("validation", "test"),
                        default="test")
    parser.add_argument("--spec", default="{}")
    args = parser.parse_args()
    override = json.loads(args.spec)
    spec = pigou_study.risk_pair_spec({
        "scene": args.scene,
        "load": args.load,
        "validation_seeds": [
            int(value) for value in args.validation_seeds.split(",")],
        "test_seeds": [int(value) for value in args.test_seeds.split(",")],
        **override,
    })
    pigou_study._set_threads(2)
    evaluate_stage(
        Path(args.training_stage),
        scene=args.scene,
        load=args.load,
        validation_seeds=spec["validation_seeds"],
        test_seeds=spec["test_seeds"],
        eval_workers=min(6, int(spec["eval_workers"])),
        stop_after=args.stop_after,
        convergence=spec["convergence"],
    )


if __name__ == "__main__":
    main()
