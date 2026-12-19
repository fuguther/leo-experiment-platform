"""Privileged global critic (asymmetric CTDE) contract tests."""
from __future__ import annotations

from copy import deepcopy
import importlib.util

import numpy as np
import pytest

from leo_fast.config import ConfigError, validate_config
from test_edge_tree import edge_config
from test_v2_baselines_scenarios import CELLS, ring_config


def _ctde_config():
    config = edge_config(two_hop=True, alpha=0.2, auxiliary=0.0)
    config["learning"].update(
        privileged_critic=True,
        privileged_critic_hidden=16,
        privileged_critic_lr=1e-2,
        target_update_interval=2,
    )
    return config


def _privileged_batch(satellites: int, *, seed: int = 0):
    from leo_fast.models import privileged_state_width

    count = 4
    row_width = 36
    states = np.zeros((count, 4 * row_width), dtype=np.float32)
    rows = states.reshape(count, 4, row_width)
    rng = np.random.default_rng(seed)
    rows[:, :, 1:] = rng.random((count, 4, row_width - 1), dtype=np.float32)
    rows[:, :, 0] = 1.0
    legal = np.zeros((count, 5), dtype=np.uint8)
    legal[:, 1:] = 1
    prior = np.full((count, 5), -50.0, dtype=np.float32)
    prior[:, 0] = 0.0
    prior[:, 1:] = np.log(0.25)
    return {
        "states": states,
        "next_states": states.copy(),
        "rewards": np.asarray([1.0, -1.0, 0.0, 0.5], dtype=np.float32),
        "actions": np.asarray([1, 2, 1, 3], dtype=np.uint8),
        "dones": np.zeros(count, dtype=np.uint8),
        "next_legal": legal,
        "log_prior": prior,
        "next_log_prior": prior.copy(),
        "privileged_states": rng.random(
            (count, privileged_state_width(satellites)), dtype=np.float32
        ),
        "privileged_next_states": rng.random(
            (count, privileged_state_width(satellites)), dtype=np.float32
        ),
    }


def _set_linear_critic(trainer):
    import torch

    critic = trainer._state.critic_online[0]
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.w1[0, 0] = 1.0
        critic.w2[0, 0] = 1.0
        critic.w3[:, 0] = torch.arange(5, dtype=critic.w3.dtype)


def test_privileged_config_requires_edge_tree_soft_prior():
    config = _ctde_config()
    normalized = validate_config(config)
    assert normalized["learning"]["privileged_critic"] is True

    bad = deepcopy(config)
    bad["learning"]["model"]["edge_kl_alpha"] = 0.0
    with pytest.raises(ConfigError, match="positive edge_kl_alpha"):
        validate_config(bad)

    bad = deepcopy(config)
    bad["learning"]["model"]["edge_prior_gating"] = True
    with pytest.raises(ConfigError, match="edge_prior_gating"):
        validate_config(bad)

    bad = ring_config("learned")
    bad["learning"] = {"mode": "train", "privileged_critic": True}
    with pytest.raises(ConfigError, match="edge-tree parameters require"):
        validate_config(bad)


def test_privileged_critic_requires_replay_fields_and_steers_actor():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from leo_fast.trainer import PyTorchDDQNTrainer

    config = _ctde_config()
    trainer = PyTorchDDQNTrainer(config)
    assert trainer.privileged_critic
    assert trainer._critic_input_width == 62
    batch = _privileged_batch(6, seed=0)

    without = {
        key: value
        for key, value in batch.items()
        if key not in ("privileged_states", "privileged_next_states")
    }
    with pytest.raises(ValueError, match="privileged critic replay"):
        trainer.train_step_metrics(without)
    bad = dict(batch)
    bad["privileged_states"] = batch["privileged_states"][:, :-1]
    with pytest.raises(ValueError, match="must have shape"):
        trainer.train_step_metrics(bad)

    metrics = trainer.train_step_metrics(batch)
    for key in ("loss", "q_loss", "actor_loss", "critic_loss"):
        assert np.isfinite(metrics[key])
    assert np.isfinite(metrics["privileged_kl_mean"])
    assert metrics["privileged_kl_mean"] >= -1e-6

    left = PyTorchDDQNTrainer(config)
    right = PyTorchDDQNTrainer(config)
    _set_linear_critic(left)
    _set_linear_critic(right)
    left_batch = _privileged_batch(6, seed=1)
    right_batch = _privileged_batch(6, seed=1)
    left_batch["privileged_states"][:, 0] = 0.0
    right_batch["privileged_states"][:, 0] = 5.0
    left.train_step_metrics(left_batch)
    right.train_step_metrics(right_batch)
    assert not torch.equal(
        left._online[0].flat_tensor().detach(),
        right._online[0].flat_tensor().detach(),
    )


def test_privileged_checkpoint_roundtrip_and_frozen_export(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from leo_fast.trainer import PyTorchDDQNTrainer

    config = _ctde_config()
    batch = _privileged_batch(6, seed=2)
    trainer = PyTorchDDQNTrainer(config)
    trainer.train_step_metrics(batch)
    trainer.train_step_metrics(batch)
    checkpoint = tmp_path / "ctde.pt"
    trainer.save_checkpoint(checkpoint)
    saved_weights = trainer.export_flat_weights()

    restored = PyTorchDDQNTrainer(config)
    restored.load_checkpoint(checkpoint)
    assert restored.train_counts == trainer.train_counts
    assert restored.target_update_counts == trainer.target_update_counts
    np.testing.assert_array_equal(restored.export_flat_weights(), saved_weights)
    np.testing.assert_array_equal(
        restored._state.critic_online[0].flat_tensor().detach().numpy(),
        trainer._state.critic_online[0].flat_tensor().detach().numpy(),
    )

    original_metrics = trainer.train_step_metrics(batch)
    restored_metrics = restored.train_step_metrics(batch)
    for key in ("loss", "q_loss", "actor_loss", "critic_loss"):
        np.testing.assert_allclose(
            original_metrics[key], restored_metrics[key], rtol=0, atol=0
        )
    np.testing.assert_array_equal(
        restored.export_flat_weights(), trainer.export_flat_weights()
    )

    frozen = deepcopy(config)
    frozen["learning"]["mode"] = "frozen"
    deployed = PyTorchDDQNTrainer(frozen)
    deployed.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(deployed.export_flat_weights(), saved_weights)


def test_privileged_native_replay_and_ctde_step():
    if importlib.util.find_spec("_leo_core") is None:
        pytest.skip("native extension is absent from this interpreter")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from leo_fast.models import privileged_state_width
    from leo_fast.runner import TrainingRunner

    config = _ctde_config()
    config["learning"]["privileged_critic_hidden"] = 8
    trace = [(0.2 + n * 0.003, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(32)]
    runner = TrainingRunner(config, CELLS, trace, device="cpu")
    runner.simulation.sync_weights(runner.trainer.export_flat_weights())
    assert 0 in runner.simulation.run_until_train_ready()
    batch = {
        key: value.copy() if isinstance(value, np.ndarray) else value
        for key, value in runner.simulation.sample_replay(0, 8).items()
    }
    width = privileged_state_width(6)
    assert batch["privileged_states"].shape == (8, width)
    assert batch["privileged_next_states"].shape == (8, width)
    for key in ("privileged_states", "privileged_next_states"):
        assert np.isfinite(batch[key]).all()
        assert ((batch[key] >= 0) & (batch[key] <= 1)).all()
    one_hot = batch["privileged_states"][:, 9 * 6:10 * 6]
    assert (one_hot.sum(axis=1) == 1).all()
    metrics = runner.trainer.train_step_metrics(batch)
    for key in ("loss", "q_loss", "actor_loss", "critic_loss"):
        assert np.isfinite(metrics[key])

    from leo_fast.runner import create_simulation

    frozen = deepcopy(config)
    frozen["learning"]["mode"] = "frozen"
    simulation = create_simulation(frozen, CELLS, trace)
    simulation.sync_weights(runner.trainer.export_flat_weights())
    simulation.run_until(frozen["duration_s"])
    summary = simulation.finalize()
    assert summary["transitions"] == 0

    plain = edge_config(two_hop=True, alpha=0.2, auxiliary=0.0)
    plain_runner = TrainingRunner(plain, CELLS, trace, device="cpu")
    plain_runner.simulation.sync_weights(plain_runner.trainer.export_flat_weights())
    assert 0 in plain_runner.simulation.run_until_train_ready()
    plain_batch = plain_runner.simulation.sample_replay(0, 8)
    assert "privileged_states" not in plain_batch
    assert plain_runner.trainer.privileged_critic is False
