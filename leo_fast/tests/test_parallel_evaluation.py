"""Tests for opt-in parallel final evaluation (evaluation_workers)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "experiment_runner.py"
sys_path_added = False
import sys

if str(MODULE_PATH.parent) not in sys.path:
    sys.path.insert(0, str(MODULE_PATH.parent))
    sys_path_added = True
_SPEC = importlib.util.spec_from_file_location("parallel_eval_experiment_runner", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
er = importlib.util.module_from_spec(_SPEC)
sys.modules["parallel_eval_experiment_runner"] = er
_SPEC.loader.exec_module(er)


def _training_job() -> dict:
    return {
        "kind": "train",
        "cohort": "ddqn_mlp",
        "scenario": "S1_gravity_corridor",
        "scale": "tier1_66",
        "seed": 11,
        "arm": "default",
        "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
        "config_overrides": {
            "routing": "learned",
            "learning": {
                "mode": "train",
                "batch_size": 4,
                "model": {
                    "scope": "shared",
                    "observation": "flat_mean",
                    "hidden1": 8,
                    "hidden2": 8,
                    "gat_hidden": 8,
                    "gat_heads": 2,
                },
            },
        },
        "device": "cpu",
    }


def _plan(**overrides):
    plan = {
        "schema_version": er.PLAN_SCHEMA,
        "name": "parallel-eval-test",
        "source_commit": "0" * 40,
        "jobs": [_training_job()],
        "train_seeds": [11],
        "validation_seeds": [71, 72],
        "eval_seeds": [101, 102],
        "training": {
            "max_episodes": 5,
            "validation_every": 1,
            "min_episodes": 2,
            "patience": 1,
            "min_delta": 0.0,
            "stopping_metric": "steady_delivery_rate",
            "stopping_direction": "higher",
            "batch_size": 4,
        },
        "ood": {
            "scenario": "S6_outage_resilience",
            "scale": "tier1_66",
            "arm": "regional_damage",
            "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
            "config_overrides": {},
        },
        "metadata": {"purpose": "unit-test"},
    }
    plan.update(overrides)
    return plan


def test_evaluation_workers_default_is_one():
    parsed = er.parse_plan(_plan())
    assert parsed.evaluation_workers == 1
    assert "evaluation_workers" not in parsed.as_mapping()


def test_evaluation_workers_roundtrip():
    assert er.parse_plan(_plan(evaluation_workers=24)).evaluation_workers == 24
    parsed = er.parse_plan(_plan(evaluation_workers=4))
    assert parsed.evaluation_workers == 4
    assert parsed.as_mapping()["evaluation_workers"] == 4
    assert er.parse_plan(parsed.as_mapping()).evaluation_workers == 4


def test_evaluation_workers_rejects_invalid_values():
    with pytest.raises(er.PlanError):
        er.parse_plan(_plan(evaluation_workers=0))
    with pytest.raises(er.PlanError):
        er.parse_plan(_plan(evaluation_workers=er.MAX_EVALUATION_WORKERS + 1))
    with pytest.raises(er.PlanError):
        er.parse_plan(_plan(evaluation_workers=True))


def test_recipe_payload_excludes_non_default_workers():
    parsed = er.parse_plan(_plan(evaluation_workers=3))
    payload = er._recipe_payload(parsed, parsed.jobs[0], "0" * 64)
    assert "evaluation_workers" not in payload["execution"]


def test_parallel_rejects_non_module_apis():
    tasks = [{
        "spec": None, "plan": None, "checkpoint_dir": ".", "checkpoint_record": {},
        "seed": 1, "phase": "x", "checkpoint_role": "best",
    }]
    with pytest.raises(er.PlanError, match="importable"):
        er._evaluate_tasks_parallel(
            tasks, workers=2, runner_api=object(), scenario_api=object()
        )


def test_parallel_fails_fast_without_memory_headroom(monkeypatch):
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 128)
    fake = SimpleNamespace(__name__="leo_fast.runner")
    with pytest.raises(er.PlanError, match="headroom"):
        er._evaluate_tasks_parallel(
            [], workers=2, runner_api=fake, scenario_api=fake
        )
