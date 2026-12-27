"""PR #102 semi-MDP continuous-time survival Q trainer tests."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from leo_fast.config import ConfigError, validate_config
from leo_fast.trainer import PyTorchDDQNTrainer


def _config(*, kappa: float = 0.0, gamma: float = 0.99,
            reward_kind: str = "delivery_prob", mode: str = "train",
            edge_kl_alpha: float = 0.0):
    return {
        "routing": "learned",
        "learning": {
            "mode": mode,
            "gamma": gamma,
            "reward": {"kind": reward_kind},
            "survival_kappa_per_s": kappa,
            "replay_capacity_per_agent": 64,
            "batch_size": 4,
            "train_every": 2,
            "epsilon_start": 0.0,
            "epsilon_end": 0.0,
            "model": {
                "observation": "flat_mean",
                "scope": "shared",
                "hidden1": 4,
                "hidden2": 4,
            },
            **(
                {"model": {
                    "observation": "edge_tree",
                    "scope": "shared",
                    "hidden1": 4,
                    "hidden2": 4,
                    "edge_two_hop": True,
                    "edge_kl_alpha": edge_kl_alpha,
                }}
                if edge_kl_alpha else {}
            ),
        },
    }


def _constant_target_trainer(*, kappa: float = 0.0, gamma: float = 0.99):
    cfg = validate_config(_config(kappa=kappa, gamma=gamma))
    trainer = PyTorchDDQNTrainer(cfg, device="cpu")
    with torch.no_grad():
        for module in (trainer._online[0], trainer._target[0]):
            for parameter in module.parameters():
                parameter.zero_()
        trainer._target[0].b3.fill_(1.0)
    return trainer


def _batch(*, dt_s=None, rewards=None, dones=None, count: int = 4):
    rewards_arr = np.zeros(count, dtype=np.float32) if rewards is None else np.asarray(rewards, dtype=np.float32)
    dones_arr = np.zeros(count, dtype=np.bool_) if dones is None else np.asarray(dones, dtype=np.bool_)
    next_legal = np.ones((count, 5), dtype=np.bool_)
    next_legal[dones_arr] = False
    batch = {
        "states": np.zeros((count, 14), dtype=np.float32),
        "next_states": np.zeros((count, 14), dtype=np.float32),
        "rewards": rewards_arr,
        "actions": np.zeros(count, dtype=np.int64),
        "dones": dones_arr,
        "next_legal": next_legal,
    }
    if dt_s is not None:
        batch["dt_s"] = np.asarray(dt_s, dtype=np.float32)
    return batch


def _expected_loss(expected: torch.Tensor) -> float:
    current = torch.zeros_like(expected)
    return float(torch.nn.functional.smooth_l1_loss(current, expected).item())


def test_survival_target_equals_discounted_terminal_and_bootstrap():
    torch.set_num_threads(1)
    kappa = 2.0
    dt = np.array([0.01, 0.05, 0.10, 0.20], dtype=np.float32)
    rewards = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    dones = np.array([False, False, True, True], dtype=np.bool_)
    trainer = _constant_target_trainer(kappa=kappa)
    metrics = trainer.train_step_metrics(
        _batch(dt_s=dt, rewards=rewards, dones=dones), agent=0
    )
    discount = torch.exp(-kappa * torch.as_tensor(dt, dtype=torch.float32))
    bootstrap = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    expected = discount * (
        torch.as_tensor(rewards, dtype=torch.float32) + bootstrap
    )
    assert float(metrics["q_loss"]) == pytest.approx(
        _expected_loss(expected), rel=1e-5, abs=1e-6
    )
    # The terminal delivered row still receives the final-hop discount.
    assert expected[2].item() == pytest.approx(np.exp(-kappa * 0.10), rel=1e-6)


def test_kappa_zero_reproduces_reward_plus_gamma_bootstrap():
    torch.set_num_threads(1)
    gamma = 0.75
    dt = np.array([0.01, 0.05, 0.10, 0.20], dtype=np.float32)
    rewards = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    dones = np.array([False, False, True, True], dtype=np.bool_)
    trainer = _constant_target_trainer(kappa=0.0, gamma=gamma)
    with_dt = trainer.train_step_metrics(
        _batch(dt_s=dt, rewards=rewards, dones=dones), agent=0
    )
    trainer_missing = _constant_target_trainer(kappa=0.0, gamma=gamma)
    without_dt = trainer_missing.train_step_metrics(
        _batch(rewards=rewards, dones=dones), agent=0
    )
    expected = torch.tensor(
        [gamma, gamma, 1.0, 0.0], dtype=torch.float32
    )
    expected_loss = _expected_loss(expected)
    assert float(with_dt["q_loss"]) == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    assert float(without_dt["q_loss"]) == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    assert float(with_dt["q_loss"]) == pytest.approx(float(without_dt["q_loss"]), rel=0, abs=0)


def test_dt_s_validation_and_kappa_requirement():
    torch.set_num_threads(1)
    with pytest.raises(ValueError, match="dt_s"):
        _constant_target_trainer(kappa=1.5).train_step_metrics(
            _batch(rewards=np.array([0, 0, 1, 0], dtype=np.float32),
                   dones=np.array([False, False, True, True])),
            agent=0,
        )
    positive = _constant_target_trainer(kappa=1.5)
    for bad in (
        np.full(4, -0.1, dtype=np.float32),
        np.array([0.0, float("nan"), 0.0, 0.0], dtype=np.float32),
        np.array([0.0, float("inf"), 0.0, 0.0], dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="dt_s"):
            positive.train_step_metrics(
                _batch(dt_s=bad, rewards=np.array([0, 0, 1, 0], dtype=np.float32),
                       dones=np.array([False, False, True, True])),
                agent=0,
            )
    neutral = _constant_target_trainer(kappa=0.0)
    with pytest.raises(ValueError, match="dt_s"):
        neutral.train_step_metrics(
            _batch(dt_s=np.full(4, -1.0, dtype=np.float32)), agent=0
        )


def test_survival_kappa_config_rejection():
    with pytest.raises(ConfigError, match="survival_kappa_per_s"):
        validate_config(_config(kappa=-1.0))
    with pytest.raises(ConfigError, match="delivery_prob"):
        validate_config(_config(kappa=1.0, reward_kind="queue"))
    cfg = _config(kappa=1.0)
    cfg["learning"]["model"] = {
        "observation": "edge_tree",
        "scope": "shared",
        "hidden1": 4,
        "hidden2": 4,
        "edge_two_hop": True,
        "edge_kl_alpha": 0.1,
        "edge_use_slack_and_slope": True,
    }
    cfg["control"] = {"vis_k": 2}
    with pytest.raises(ConfigError, match="edge_kl_alpha"):
        validate_config(cfg)


def test_survival_checkpoint_options_legacy_and_frozen_load(tmp_path):
    torch.set_num_threads(1)
    train_cfg = validate_config(_config(kappa=2.5))
    trainer = PyTorchDDQNTrainer(train_cfg, device="cpu")
    ckpt = tmp_path / "survival.pt"
    trainer.save_checkpoint(ckpt)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert payload["options"]["survival_kappa_per_s"] == pytest.approx(2.5)
    assert payload["options"]["reward_mode"] == "delivery_prob"
    frozen_cfg = validate_config(_config(kappa=2.5, mode="frozen"))
    frozen = PyTorchDDQNTrainer(frozen_cfg, device="cpu")
    frozen.load_checkpoint(ckpt)
    np.testing.assert_allclose(
        trainer.export_flat_weights(), frozen.export_flat_weights(),
        rtol=0, atol=0,
    )

    legacy_cfg = validate_config(_config(kappa=0.0))
    legacy = PyTorchDDQNTrainer(legacy_cfg, device="cpu")
    legacy_ckpt = tmp_path / "legacy.pt"
    legacy.save_checkpoint(legacy_ckpt)
    legacy_payload = torch.load(legacy_ckpt, map_location="cpu", weights_only=True)
    assert "survival_kappa_per_s" not in legacy_payload["options"]
    legacy_frozen_cfg = validate_config(_config(kappa=0.0, mode="frozen"))
    legacy_frozen = PyTorchDDQNTrainer(legacy_frozen_cfg, device="cpu")
    legacy_frozen.load_checkpoint(legacy_ckpt)
