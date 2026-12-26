"""Focused regression tests for the baseline anti-handicap P0 fixes."""

from __future__ import annotations

import numpy as np
import pytest

from leo_fast.config import BoundConfig, ConfigError, validate_config
from leo_fast.experiment_runner import PlanError, _bind_cohort_execution


def _raw_config(*, mode: str = "train", primal: dict | None = None) -> dict:
    config = {
        "orbit": {"satellites": 3, "planes": 1},
        "seed": 17,
        "routing": "primal_cvar",
        "learning": {
            "mode": mode,
            "batch_size": 4,
            "model": {
                "observation": "flat_mean",
                "scope": "shared",
                "hidden1": 8,
                "hidden2": 6,
                "gat_hidden": 4,
                "gat_heads": 2,
                "policy_mode": "stochastic_logits",
            },
        },
    }
    if primal is not None:
        config["learning"]["primal"] = dict(primal)
    return config


def _primal_trainer():
    pytest.importorskip("torch")
    import leo_fast.primal_trainer as primal_trainer

    return primal_trainer


def _batch(*, terminal: bool, include_legal: bool) -> dict:
    batch = {
        "states": np.arange(4 * 14, dtype=np.float32).reshape(4, 14) * 0.01,
        "next_states": (
            np.arange(4 * 14, dtype=np.float32).reshape(4, 14) * -0.01
        ),
        "rewards": np.asarray([1.0, 0.5, -0.2, 2.0], dtype=np.float32),
        "actions": np.asarray([0, 1, 2, 3], dtype=np.uint8),
        "dones": (
            np.ones(4, dtype=np.uint8)
            if terminal
            else np.zeros(4, dtype=np.uint8)
        ),
        "next_legal": (
            np.zeros((4, 5), dtype=np.uint8)
            if terminal
            else np.ones((4, 5), dtype=np.uint8)
        ),
        "costs": np.asarray([0.2, 0.3, 0.4, 0.1], dtype=np.float32),
    }
    if include_legal:
        batch["legal"] = np.asarray(
            [
                [1, 1, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 0, 1, 1],
            ],
            dtype=np.uint8,
        )
    return batch


def test_primal_actor_uses_current_state_legal_for_all_terminal_batch():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    trainer = prime.PrimalCVaRTrainer(_raw_config(), device="cpu")
    before = trainer.export_flat_weights()
    loss = trainer.train_step(
        _batch(terminal=True, include_legal=True), agent=0
    )
    after = trainer.export_flat_weights()
    assert np.isfinite(loss)
    assert trainer.last_metrics["actor_loss"] != pytest.approx(0.0)
    assert trainer.last_metrics["entropy"] > 0.0
    assert not np.array_equal(before, after)

    # Legacy all-terminal batches without a current legal mask retain the
    # historical no-actor-update fallback.
    legacy = prime.PrimalCVaRTrainer(_raw_config(), device="cpu")
    legacy_before = legacy.export_flat_weights()
    legacy.train_step(_batch(terminal=True, include_legal=False), agent=0)
    np.testing.assert_array_equal(legacy_before, legacy.export_flat_weights())
    assert legacy.last_metrics["actor_loss"] == 0.0
    assert legacy.last_metrics["entropy"] == 0.0


def test_primal_cost_gamma_config_and_cost_targets():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    normalized = validate_config(
        _raw_config(primal={"cost_gamma": 0.97})
    )
    assert normalized["learning"]["primal"]["cost_gamma"] == pytest.approx(0.97)
    assert (
        normalized["learning"]["primal"]["gamma"]
        == pytest.approx(0.99)
    )
    trainer = prime.PrimalCVaRTrainer(
        BoundConfig(None, None, None, normalized), device="cpu"
    )
    assert trainer.cost_gamma == pytest.approx(0.97)

    default = prime.PrimalCVaRTrainer(_raw_config(), device="cpu")
    assert default.cost_gamma == pytest.approx(default.gamma)

    for bad in (0.0, -0.1, 1.01):
        with pytest.raises(ConfigError, match="cost_gamma"):
            validate_config(_raw_config(primal={"cost_gamma": bad}))

    fast = prime.PrimalCVaRTrainer(
        _bound(_raw_config(primal={"cost_gamma": 0.97})), device="cpu"
    )
    slow = prime.PrimalCVaRTrainer(
        _bound(_raw_config(primal={"cost_gamma": 0.99})), device="cpu"
    )
    batch = _batch(terminal=False, include_legal=True)
    torch.manual_seed(31)
    fast.train_step(batch, agent=0)
    torch.manual_seed(31)
    slow.train_step(batch, agent=0)
    fast_cost = [
        parameter.detach().clone()
        for parameter in fast._state.cost[0].parameters()
    ]
    slow_cost = [
        parameter.detach().clone()
        for parameter in slow._state.cost[0].parameters()
    ]
    assert any(
        not torch.equal(left, right)
        for left, right in zip(fast_cost, slow_cost, strict=True)
    )


def _bound(raw: dict) -> BoundConfig:
    normalized = validate_config(raw)
    return BoundConfig(None, None, None, normalized)


def test_frozen_primal_defaults_to_stochastic_logits():
    config = {
        "routing": "primal_cvar",
        "learning": {
            "mode": "frozen",
            "model": {
                "observation": "flat_mean",
                "scope": "shared",
                "hidden1": 8,
                "hidden2": 6,
                "gat_hidden": 4,
                "gat_heads": 2,
            },
        },
    }
    bound, semantics = _bind_cohort_execution(
        "frozen_eval", "primal_cvar", config
    )
    assert bound["learning"]["model"]["policy_mode"] == "stochastic_logits"
    assert semantics["actual_model"]["policy_mode"] == "stochastic_logits"

    explicit = {
        **config,
        "learning": {
            **config["learning"],
            "model": {**config["learning"]["model"], "policy_mode": "q_greedy"},
        },
    }
    explicit_bound, explicit_semantics = _bind_cohort_execution(
        "frozen_eval", "primal_cvar", explicit
    )
    assert explicit_bound["learning"]["model"]["policy_mode"] == "q_greedy"
    assert explicit_semantics["actual_model"]["policy_mode"] == "q_greedy"


def _gat_config(control: dict | None = None) -> dict:
    config = {
        "routing": "learned",
        "learning": {
            "mode": "train",
            "model": {
                "observation": "gat",
                "scope": "shared",
                "policy_mode": "q_greedy",
                "gat_layers": 2,
            },
        },
    }
    if control is not None:
        config["control"] = control
    return config


def test_ddqn_gat_l2_rejects_control_overrides():
    # Omitted control defaults to enabled=true, vis_k=2 in legacy configs.
    _bind_cohort_execution("train", "ddqn_gat_l2", _gat_config(None))
    _bind_cohort_execution(
        "train", "ddqn_gat_l2", _gat_config({"enabled": True, "vis_k": 2})
    )
    _bind_cohort_execution(
        "train", "ddqn_gat_l2", _gat_config({"enabled": True})
    )
    with pytest.raises(PlanError, match="control.enabled"):
        _bind_cohort_execution(
            "train", "ddqn_gat_l2", _gat_config({"enabled": False})
        )
    with pytest.raises(PlanError, match="control.vis_k"):
        _bind_cohort_execution(
            "train", "ddqn_gat_l2", _gat_config({"enabled": True, "vis_k": 1})
        )
