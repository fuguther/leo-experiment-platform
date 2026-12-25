"""PRIMAL flat_edge_slots parity, ELB hysteresis config, and DDV preflight tests."""
from __future__ import annotations

import math

import numpy as np
import pytest

from leo_fast import design
from leo_fast import experiment_runner as runner
from leo_fast.config import ConfigError, validate_config


def _ddv_plan(*, enabled: bool, enable_ddv: bool):
    raw = {
        "schema_version": runner.PLAN_SCHEMA,
        "name": "elb-primal-parity-ddv-preflight",
        "source_commit": "a" * 40,
        "jobs": [
            {
                "kind": "analytic",
                "cohort": "ddv",
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "seed": 7,
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {
                    "routing": "ddv",
                    "duration_s": 0.2,
                    "control": {
                        "enabled": enabled,
                        "enable_ddv": enable_ddv,
                        "interval_s": 0.05,
                        "ttl_s": 2.0,
                    },
                },
                "device": "cpu",
            }
        ],
        "train_seeds": [],
        "validation_seeds": [],
        "eval_seeds": [],
    }
    return runner.parse_plan(raw)


def _primal_raw_plan(*, observation: str = "flat_edge_slots") -> dict:
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": "elb-primal-parity-primal-preflight",
        "source_commit": "a" * 40,
        "jobs": [
            {
                "kind": "train",
                "cohort": "primal_cvar",
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "seed": 11,
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {
                    "routing": "primal_cvar",
                    "control": {
                        "enabled": True,
                        "enable_ddv": True,
                    },
                    "learning": {
                        "mode": "train",
                        "batch_size": 4,
                        "model": {
                            "scope": "shared",
                            "observation": observation,
                            "hidden1": 8,
                            "hidden2": 8,
                            "gat_hidden": 8,
                            "gat_heads": 2,
                            "policy_mode": "stochastic_logits",
                        },
                        "primal": {"cvar_estimator": "mixture"},
                    },
                },
                "device": "cpu",
            }
        ],
        "train_seeds": [11],
        "validation_seeds": [71],
        "eval_seeds": [101],
        "training": {
            "max_episodes": 2,
            "validation_every": 1,
            "min_episodes": 2,
            "patience": 0,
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


def _primal_config(*, estimator: str = "mixture") -> dict:
    return {
        "orbit": {"satellites": 3, "planes": 1},
        "seed": 17,
        "routing": "primal_cvar",
        "control": {"enabled": True, "enable_ddv": True},
        "learning": {
            "mode": "train",
            "batch_size": 4,
            "model": {
                "observation": "flat_edge_slots",
                "scope": "shared",
                "hidden1": 8,
                "hidden2": 6,
                "gat_hidden": 4,
                "gat_heads": 2,
                "policy_mode": "stochastic_logits",
            },
            "primal": {"cvar_estimator": estimator},
        },
    }


def test_elb_hysteresis_config_defaults_and_bounds():
    defaults = validate_config({})
    assert defaults["elb_hysteresis"] is False
    assert defaults["elb_recovery_reduction"] == 0.15

    overridden = validate_config(
        {"elb_hysteresis": True, "elb_recovery_reduction": 1.0}
    )
    assert overridden["elb_hysteresis"] is True
    assert overridden["elb_recovery_reduction"] == 1.0
    assert validate_config({"elb_recovery_reduction": 0.0})[
        "elb_recovery_reduction"
    ] == 0.0

    for bad in ("true", 1, None):
        with pytest.raises(ConfigError):
            validate_config({"elb_hysteresis": bad})
    for bad in (-0.1, 1.1, "0.15", None, True):
        with pytest.raises(ConfigError):
            validate_config({"elb_recovery_reduction": bad})


def test_design_preflight_ddv_requires_control_and_enable_ddv():
    for enabled, enable_ddv in (
        (True, False),
        (False, True),
        (False, False),
    ):
        plan = _ddv_plan(enabled=enabled, enable_ddv=enable_ddv)
        with pytest.raises(
            design.DesignError,
            match="routing=ddv requires control.enabled=true and control.enable_ddv=true",
        ):
            design.preflight(plan)

    accepted = design.preflight(_ddv_plan(enabled=True, enable_ddv=True))
    assert set(accepted) == {"base"}


def test_primal_cvar_flat_edge_slots_cohort_and_preflight():
    raw = _primal_raw_plan(observation="flat_edge_slots")
    overrides = raw["jobs"][0]["config_overrides"]
    settings = validate_config(overrides)
    bound, semantics = runner._bind_cohort_execution(
        "train", "primal_cvar", settings
    )
    assert bound["learning"]["model"]["observation"] == "flat_edge_slots"
    assert semantics["actual_model"]["observation"] == "flat_edge_slots"

    plan = runner.parse_plan(raw)
    environments = design.preflight(plan)
    assert set(environments) == {"base", "held_out"}


def test_primal_trainer_flat_edge_slots_mixture_cpu_update_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from leo_fast.models import observation_width
    from leo_fast.primal_trainer import PrimalCVaRTrainer

    torch.set_num_threads(1)
    assert observation_width("flat_edge_slots") == 60
    trainer = PrimalCVaRTrainer(_primal_config(), device="cpu")
    assert trainer._input_width == 60
    assert tuple(trainer._state.actors[0].w1.shape)[1] == 60

    rng = np.random.default_rng(0)
    states = rng.standard_normal((4, 60)).astype(np.float32)
    next_states = rng.standard_normal((4, 60)).astype(np.float32)
    batch = {
        "states": states,
        "next_states": next_states,
        "rewards": np.asarray([1.0, 0.5, -0.2, 2.0], dtype=np.float32),
        "actions": np.asarray([0, 1, 2, 3], dtype=np.uint8),
        "dones": np.asarray([0, 1, 0, 1], dtype=np.uint8),
        "next_legal": np.asarray(
            [
                [1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0],
                [1, 0, 1, 0, 1],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
        "costs": np.asarray([0.2, 0.3, 0.4, 0.1], dtype=np.float32),
    }
    before = trainer._state.actors[0].w1.detach().clone()
    for _ in range(2):
        loss = trainer.train_step(batch, agent=0)
        assert math.isfinite(loss)
    assert trainer.train_counts == (2,)
    assert not torch.equal(before, trainer._state.actors[0].w1)
    for key in ("q_loss", "cost_loss", "actor_loss", "cvar_est", "lam", "alpha"):
        assert math.isfinite(float(trainer.last_metrics[key]))
    for module in ("actors", "reward_1", "reward_2", "cost"):
        for parameter in trainer._state.__getattribute__(module)[0].parameters():
            assert bool(torch.isfinite(parameter).all())

    checkpoint = tmp_path / "flat_edge_slots.pt"
    trainer.save_checkpoint(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["observation"] == "flat_edge_slots"
    assert "observation_semantics" not in payload["model"]
    restored = PrimalCVaRTrainer(_primal_config(), device="cpu")
    restored.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(
        trainer.export_flat_weights(), restored.export_flat_weights()
    )
