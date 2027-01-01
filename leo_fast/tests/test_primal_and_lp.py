"""CPU/HiGHS integration tests for PRIMAL-CVaR and the MCF snapshot reference.

This is a normal pytest integration test.  It imports the integrated
``leo_fast`` package (``leo_fast.config``, ``leo_fast.primal_trainer`` and
``leo_fast.mcf_lp``) and never reads candidate files by path.  Run it with the
integrated package first on ``sys.path`` (for example a /private/tmp shadow
snapshot built from the real support modules plus the candidate PRIMAL/MCF
modules).  Torch and SciPy are optional per interpreter; each group uses
``pytest.importorskip`` and Linux CI installs both dependencies.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from leo_fast.config import BoundConfig, ConfigError, validate_config


def _raw_config(
    *,
    scope: str = "shared",
    mode: str = "train",
    satellites: int = 3,
    policy_mode: str = "stochastic_logits",
):
    return {
        "orbit": {"satellites": satellites, "planes": 1},
        "seed": 17,
        "routing": "primal_cvar",
        "learning": {
            "mode": mode,
            "batch_size": 4,
            "model": {
                "observation": "flat_mean",
                "scope": scope,
                "hidden1": 8,
                "hidden2": 6,
                "gat_hidden": 4,
                "gat_heads": 2,
                "policy_mode": policy_mode,
            },
        },
    }


def _bound(raw):
    normalized = validate_config(raw)
    return BoundConfig(None, None, None, normalized), normalized


def _primal_trainer():
    pytest.importorskip("torch")
    import leo_fast.primal_trainer as primal_trainer

    return primal_trainer


def _mcf_lp():
    pytest.importorskip("scipy")
    import leo_fast.mcf_lp as mcf_lp

    return mcf_lp


def _batch(*, costs_present: bool = True):
    batch = {
        "states": np.zeros((4, 14), dtype=np.float32),
        "next_states": np.zeros((4, 14), dtype=np.float32),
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
    }
    if costs_present:
        batch["costs"] = np.asarray([0.2, 0.3, 0.4, 0.1], dtype=np.float32)
    return batch


def _batch_all_terminal():
    batch = _batch()
    batch["dones"] = np.ones(4, dtype=np.uint8)
    batch["next_legal"] = np.zeros((4, 5), dtype=np.uint8)
    return batch


# ---------------------------------------------------------------------------
# Trainer config boundary and behavior
# ---------------------------------------------------------------------------


def test_trainer_calls_config_validation_once_for_raw_mapping(monkeypatch):
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    calls = []

    def spy(raw):
        calls.append(raw)
        return validate_config(raw)

    monkeypatch.setattr(prime, "validate_config", spy)
    trainer = prime.PrimalCVaRTrainer(_raw_config(), device="cpu")
    assert len(calls) == 1
    # The trainer uses the config-normalized PRIMAL block, not a local copy.
    expected = validate_config(_raw_config())
    assert trainer.primal == expected["learning"]["primal"]
    assert trainer.config["routing"] == "primal_cvar"


def test_trainer_reuses_bound_config_without_revalidating(monkeypatch):
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    bound, normalized = _bound(_raw_config())

    def fail(_raw):
        raise AssertionError("validate_config must not run for a BoundConfig")

    monkeypatch.setattr(prime, "validate_config", fail)
    trainer = prime.PrimalCVaRTrainer(bound, device="cpu")
    assert trainer.config is bound.normalized
    assert trainer.primal == normalized["learning"]["primal"]


def test_trainer_rejects_wrong_policy_and_routing():
    prime = _primal_trainer()
    with pytest.raises(ConfigError, match="policy_mode"):
        validate_config(_raw_config(policy_mode="q_greedy"))

    normalized = validate_config(_raw_config())
    normalized["learning"]["model"]["policy_mode"] = "q_greedy"
    with pytest.raises(ConfigError, match="policy_mode"):
        prime.PrimalCVaRTrainer(
            BoundConfig(None, None, None, normalized), device="cpu"
        )

    normalized = validate_config(_raw_config())
    normalized["routing"] = "shortest_hop"
    with pytest.raises(ConfigError, match="primal_cvar"):
        prime.PrimalCVaRTrainer(
            BoundConfig(None, None, None, normalized), device="cpu"
        )

    normalized = validate_config(_raw_config())
    normalized["learning"]["primal"]["initial_lambda"] = (
        normalized["learning"]["primal"]["lambda_max"] + 1.0
    )
    with pytest.raises(ConfigError, match="initial_lambda"):
        prime.PrimalCVaRTrainer(
            BoundConfig(None, None, None, normalized), device="cpu"
        )


def test_primal_config_lambda_max_default_and_initial_bound():
    normalized = validate_config(_raw_config())
    assert normalized["learning"]["primal"]["lambda_max"] == pytest.approx(100.0)

    raw = _raw_config()
    raw["learning"]["primal"] = {"initial_lambda": 101.0}
    with pytest.raises(ConfigError, match="initial_lambda"):
        validate_config(raw)


def test_primal_config_target_entropy_default_feasible_and_rejects_uniform_bound():
    normalized = validate_config(_raw_config())
    default_target = normalized["learning"]["primal"]["target_entropy"]
    assert 0.1 < default_target < math.log(2.0)

    for bad in (math.log(5.0), math.log(5.0) + 0.1):
        raw = _raw_config()
        raw["learning"]["primal"] = {"target_entropy": bad}
        with pytest.raises(ConfigError, match="target_entropy"):
            validate_config(raw)


def test_primal_cpu_train_step_mask_terminal_and_flat_abi(tmp_path):
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    from leo_fast.models import MLPQNetwork

    bound, _ = _bound(_raw_config())
    trainer = prime.PrimalCVaRTrainer(bound, device="cpu")
    assert trainer.batch_size == 4
    assert trainer.scope == "shared"
    assert trainer.mode == "train"
    assert trainer.policy_mode == "stochastic_logits"
    reference = MLPQNetwork(14, 8, 6, seed=1)
    assert trainer.export_flat_weights().shape == (1, reference.flat_tensor().numel())

    legal = np.asarray([[1, 0, 1, 1, 0]], dtype=np.uint8)
    probabilities = trainer.action_probabilities(
        np.zeros((1, 14), dtype=np.float32), legal
    )
    assert np.isfinite(probabilities).all()
    assert probabilities[0, [1, 4]].tolist() == [0.0, 0.0]
    assert math.isclose(float(probabilities.sum()), 1.0, rel_tol=1e-6, abs_tol=1e-6)

    before = trainer.export_flat_weights()
    loss1 = trainer.train_step(_batch(), agent=0)
    loss2 = trainer.train_step(_batch(), agent=0)
    assert np.isfinite([loss1, loss2]).all()
    assert trainer.train_counts == (2,)
    metrics = trainer.last_metrics
    new_keys = ("q_loss", "cost_loss", "actor_loss", "cvar_est", "lam", "alpha", "entropy")
    old_keys = (
        "reward_critic_loss",
        "cost_iqn_loss",
        "alpha_loss",
        "cvar_cost",
        "lambda",
        "quantiles",
        "train_count",
    )
    assert all(key in metrics for key in new_keys + old_keys)
    assert metrics["quantiles"] == 64
    assert np.isfinite([metrics[key] for key in new_keys]).all()
    assert metrics["alpha"] > 0.0
    assert 0.0 <= metrics["lam"] <= trainer._lambda_max
    assert 0.0 < metrics["entropy"] <= math.log(5.0) + 1e-6
    assert metrics["q_loss"] == pytest.approx(metrics["reward_critic_loss"])
    assert metrics["cost_loss"] == pytest.approx(metrics["cost_iqn_loss"])
    assert metrics["cvar_est"] == pytest.approx(metrics["cvar_cost"])
    assert metrics["lam"] == pytest.approx(metrics["lambda"])
    assert not np.array_equal(before, trainer.export_flat_weights())

    with pytest.raises(ValueError, match="costs"):
        trainer.train_step(_batch(costs_present=False), agent=0)

    checkpoint = tmp_path / "primal.pt"
    trainer.save_checkpoint(checkpoint)
    restored = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    restored.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(
        restored.export_flat_weights(), trainer.export_flat_weights()
    )
    assert restored.train_counts == trainer.train_counts
    assert restored.alpha == pytest.approx(trainer.alpha)
    assert restored.cvarlambda == pytest.approx(trainer.cvarlambda)


def test_primal_cvar_reference_uses_worst_upper_tail():
    prime = _primal_trainer()
    import torch

    values = torch.arange(1, 65, dtype=torch.float32)
    assert float(
        prime.PrimalCVaRTrainer._cvar_from_quantiles(values, 0.25, dim=0)
    ) == pytest.approx(56.5)

    batched = torch.stack(
        [
            torch.arange(1, 65, dtype=torch.float32),
            torch.arange(65, 129, dtype=torch.float32),
        ]
    )
    result = prime.PrimalCVaRTrainer._cvar_from_quantiles(batched, 0.25, dim=1)
    assert float(result[0]) == pytest.approx(56.5)
    assert float(result[1]) == pytest.approx(120.5)


def test_primal_policy_weighted_target_uses_all_actions_per_quantile():
    prime = _primal_trainer()
    import torch

    trainer = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    next_cost = torch.zeros((1, 64, 5), dtype=torch.float32)
    for action in range(5):
        next_cost[0, :, action] = float(action + 1)
    probabilities = torch.tensor(
        [[0.1, 0.2, 0.3, 0.2, 0.2]], dtype=torch.float32
    )
    target = trainer._policy_weighted_target(next_cost, probabilities)
    assert tuple(target.shape) == (1, 64)
    assert torch.allclose(target, torch.full((1, 64), 3.2, dtype=torch.float32))


def test_primal_cost_critic_tape_uses_independent_targets_and_upper_tail():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(7)
    trainer = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    target_taus = []
    online_taus = []
    target_handle = trainer._state.target_cost[0].register_forward_hook(
        lambda module, inputs, output: target_taus.append(inputs[1].detach().clone())
    )
    online_handle = trainer._state.cost[0].register_forward_hook(
        lambda module, inputs, output: online_taus.append(inputs[1].detach().clone())
    )
    batch = _batch()
    try:
        trainer.train_step(batch, agent=0)
    finally:
        target_handle.remove()
        online_handle.remove()

    assert len(target_taus) == 1
    target = target_taus[0]
    assert tuple(target.shape) == (2, 64)
    assert float(target.std()) > 1e-6

    # Eq (30): the target critic gets a fresh independent N'=64 draw, not the
    # online cost-loss fractions sliced to nonterminal rows.
    online_cost_fractions = [
        taus
        for taus in online_taus
        if taus.shape[0] == batch["states"].shape[0]
    ]
    assert len(online_cost_fractions) == 1
    nonterminal = ~torch.as_tensor(batch["dones"], dtype=torch.bool)
    online_nonterminal = online_cost_fractions[0][nonterminal]
    assert tuple(online_nonterminal.shape) == (2, 64)
    assert not torch.equal(target, online_nonterminal)

    epsilon = trainer._cvar_epsilon
    tail_calls = [
        taus
        for taus in online_taus
        if float(taus.min()) >= (1.0 - epsilon) - 1e-6
    ]
    assert len(tail_calls) == 1
    tail = tail_calls[0]
    assert tuple(tail.shape) == (2, 64)
    assert float(tail.min()) >= (1.0 - epsilon) - 1e-6
    assert float(tail.max()) <= 1.0 + 1e-6
    assert float(tail.std()) > 1e-6


def test_primal_all_terminal_batch_keeps_metrics_and_actor_stable():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    trainer = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    before = trainer.export_flat_weights()
    loss = trainer.train_step(_batch_all_terminal(), agent=0)
    assert np.isfinite(loss)
    metrics = trainer.last_metrics
    assert metrics["entropy"] == 0.0
    assert metrics["actor_loss"] == 0.0
    assert metrics["cvar_est"] == 0.0
    assert metrics["lam"] == 0.0
    assert np.isfinite(
        [metrics["q_loss"], metrics["cost_loss"], metrics["alpha"], metrics["entropy"]]
    ).all()
    np.testing.assert_array_equal(before, trainer.export_flat_weights())


@pytest.mark.parametrize("legal_count", [1, 2])
def test_primal_temperature_tracks_feasible_entropy(legal_count):
    import torch

    torch.set_num_threads(1)
    trainer = _primal_trainer().PrimalCVaRTrainer(_raw_config(), device="cpu")
    with torch.no_grad():
        actor_params = list(trainer._state.actors[0].parameters())
        for parameter in actor_params:
            parameter.zero_()
        actor_params[-1][0] = 5.0
    batch = _batch()
    batch["next_legal"][:] = 0
    batch["next_legal"][batch["dones"] == 0, :legal_count] = 1

    initial_alpha = trainer.alpha
    trainer.train_step(batch)
    if legal_count == 1:
        assert trainer.alpha == initial_alpha
        assert trainer.last_metrics["entropy"] == 0.0
    else:
        assert trainer.last_metrics["entropy"] < math.log(legal_count)
        assert trainer.alpha > initial_alpha


def test_primal_masked_policy_handles_large_logits_stably():
    prime = _primal_trainer()
    import torch

    logits = torch.tensor(
        [[1.0e4, -1.0e4, 0.0, 1.0e4, -1.0e4]], dtype=torch.float32
    )
    legal = torch.tensor([[True, False, True, False, True]], dtype=torch.bool)
    log_probs, probabilities = prime.PrimalCVaRTrainer._masked_policy(logits, legal)
    assert bool(torch.isfinite(log_probs).all())
    assert bool(torch.isfinite(probabilities).all())
    assert probabilities[0, [1, 3]].tolist() == [0.0, 0.0]
    assert float(probabilities.sum()) == pytest.approx(1.0, abs=1e-6)


def test_primal_frozen_rejects_training_and_cuda_failure_is_explicit():
    prime = _primal_trainer()
    import torch

    bound, normalized = _bound(_raw_config(mode="frozen"))
    assert normalized["learning"]["mode"] == "frozen"
    assert normalized["learning"]["model"]["policy_mode"] == "stochastic_logits"
    frozen = prime.PrimalCVaRTrainer(bound, device="cpu")
    assert frozen.mode == "frozen"
    assert frozen.policy_mode == "stochastic_logits"
    before = frozen.export_flat_weights()
    with pytest.raises(RuntimeError, match="frozen"):
        frozen.train_step(_batch(), agent=0)
    np.testing.assert_array_equal(frozen.export_flat_weights(), before)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            prime.PrimalCVaRTrainer(
                _bound(_raw_config(mode="frozen"))[0], device="cuda"
            )


def test_primal_training_requires_stochastic_logits_and_frozen_q_greedy_loads_checkpoint(
    tmp_path,
):
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    with pytest.raises(ConfigError, match="stochastic_logits"):
        validate_config(_raw_config(mode="train", policy_mode="q_greedy"))

    train_bound, _ = _bound(_raw_config(mode="train", policy_mode="stochastic_logits"))
    trained = prime.PrimalCVaRTrainer(train_bound, device="cpu")
    trained.train_step(_batch(), agent=0)
    checkpoint = tmp_path / "stochastic_train.pt"
    trained.save_checkpoint(checkpoint)

    frozen_bound, frozen_normalized = _bound(
        _raw_config(mode="frozen", policy_mode="q_greedy")
    )
    assert frozen_normalized["learning"]["model"]["policy_mode"] == "q_greedy"
    frozen = prime.PrimalCVaRTrainer(frozen_bound, device="cpu")
    assert frozen.mode == "frozen"
    assert frozen.policy_mode == "q_greedy"
    frozen.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(
        frozen.export_flat_weights(), trained.export_flat_weights()
    )
    before = frozen.export_flat_weights()
    with pytest.raises(RuntimeError, match="frozen"):
        frozen.train_step(_batch(), agent=0)
    np.testing.assert_array_equal(frozen.export_flat_weights(), before)


def test_primal_frozen_q_greedy_checkpoint_rejects_other_model_mismatches(tmp_path):
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    trained = prime.PrimalCVaRTrainer(
        _bound(_raw_config(mode="train", policy_mode="stochastic_logits"))[0],
        device="cpu",
    )
    trained.train_step(_batch(), agent=0)
    checkpoint = tmp_path / "stochastic_train.pt"
    trained.save_checkpoint(checkpoint)

    _frozen_bound, normalized = _bound(
        _raw_config(mode="frozen", policy_mode="q_greedy")
    )
    normalized["learning"]["model"]["hidden1"] += 2
    mismatched = prime.PrimalCVaRTrainer(
        BoundConfig(None, None, None, normalized), device="cpu"
    )
    with pytest.raises(ValueError, match="checkpoint model"):
        mismatched.load_checkpoint(checkpoint)


def test_primal_checkpoint_rejects_lambda_above_max(tmp_path):
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    trainer = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    trainer.train_step(_batch(), agent=0)
    checkpoint = tmp_path / "primal_bad_lambda.pt"
    trainer.save_checkpoint(checkpoint)

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["lambda"] = torch.tensor(
        trainer._lambda_max + 1.0, dtype=torch.float32
    )
    tampered = tmp_path / "primal_bad_lambda_tampered.pt"
    torch.save(payload, tampered)

    restored = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    with pytest.raises(ValueError, match="checkpoint lambda"):
        restored.load_checkpoint(tampered)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_primal_checkpoint_roundtrip_reproduces_optimizer_and_parameters(tmp_path, device):
    prime = _primal_trainer()
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA checkpoint regression requires a GPU")
    torch.set_num_threads(1)
    bound, _ = _bound(_raw_config())
    source = prime.PrimalCVaRTrainer(bound, device=device)
    source.train_step(_batch(), agent=0)
    checkpoint = tmp_path / "primal_roundtrip.pt"
    source.save_checkpoint(checkpoint)

    restored = prime.PrimalCVaRTrainer(bound, device=device)
    restored.load_checkpoint(checkpoint)

    torch.manual_seed(2024)
    source.train_step(_batch(), agent=0)
    torch.manual_seed(17)
    restored.train_step(_batch(), agent=0)

    np.testing.assert_allclose(
        restored.export_flat_weights(),
        source.export_flat_weights(),
        rtol=0.0,
        atol=1e-7,
    )
    assert restored.train_counts == source.train_counts
    assert restored.alpha == pytest.approx(source.alpha)
    assert restored.cvarlambda == pytest.approx(source.cvarlambda)
    for key in ("q_loss", "cost_loss", "actor_loss", "cvar_est", "entropy"):
        assert restored.last_metrics[key] == pytest.approx(
            source.last_metrics[key], rel=1e-6, abs=1e-7
        )

    frozen = prime.PrimalCVaRTrainer(_bound(_raw_config(mode="frozen"))[0], device="cpu")
    frozen.load_checkpoint(checkpoint)
    legacy = torch.load(checkpoint, map_location="cpu", weights_only=True)
    legacy["format"] = "leo-fast-primal-cvar-v1"
    del legacy["quantile_rng"]
    legacy_path = tmp_path / "legacy_primal.pt"
    torch.save(legacy, legacy_path)
    frozen.load_checkpoint(legacy_path)
    with pytest.raises(ValueError, match="lacks quantile RNG state"):
        restored.load_checkpoint(legacy_path)


def test_primal_per_satellite_partial_actor_sync_updates_only_requested_shard():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    trainer = prime.PrimalCVaRTrainer(
        _bound(_raw_config(scope="per_satellite", satellites=3))[0], device="cpu"
    )
    before = trainer.export_flat_weights()
    assert before.shape[0] == 3
    assert trainer.export_flat_weights([1]).shape[0] == 1
    trainer.train_step(_batch(), agent=1)
    after = trainer.export_flat_weights()
    assert trainer.train_counts == (0, 1, 0)
    np.testing.assert_array_equal(after[[0, 2]], before[[0, 2]])
    assert not np.array_equal(after[1], before[1])
    np.testing.assert_array_equal(trainer.export_flat_weights([1])[0], after[1])


def test_primal_signature_works_with_existing_train_until_done():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    from leo_fast.runner import train_until_done

    class FakeSimulation:
        def __init__(self):
            self.finished = False
            self.ready = True
            self.sync_shapes = []

        def done(self):
            return self.finished

        def run_until_train_ready(self):
            if not self.ready:
                return []
            self.ready = False
            self.finished = True
            return [0]

        def sample_replay(self, agent, count):
            assert agent == 0
            assert count == 4
            return _batch()

        def sync_weights(self, weights, sat_ids=()):
            self.sync_shapes.append((weights.shape, tuple(sat_ids)))

        def finalize(self):
            return {"ok": True}

    trainer = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    simulation = FakeSimulation()
    assert train_until_done(simulation, trainer) == {"ok": True}
    assert trainer.train_counts == (1,)
    assert len(simulation.sync_shapes) == 2
    assert simulation.sync_shapes[0][1] == ()


def test_primal_live_replay_positive_costs_exposes_cvar_metrics():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    from leo_fast.runner import train_until_done

    batch = _batch()
    assert np.all(batch["costs"] > 0.0)

    class PositiveCostSimulation:
        def __init__(self):
            self.finished = False
            self.ready = True

        def done(self):
            return self.finished

        def run_until_train_ready(self):
            if not self.ready:
                return []
            self.ready = False
            self.finished = True
            return [0]

        def sample_replay(self, agent, count):
            assert agent == 0
            assert count == 4
            replay = _batch()
            assert np.all(replay["costs"] > 0.0)
            return replay

        def sync_weights(self, weights, sat_ids=()):
            pass

        def finalize(self):
            return {"ok": True}

    trainer = prime.PrimalCVaRTrainer(_bound(_raw_config())[0], device="cpu")
    assert train_until_done(PositiveCostSimulation(), trainer) == {"ok": True}
    metrics = trainer.last_metrics
    assert np.isfinite(
        [metrics["cvar_est"], metrics["lam"], metrics["alpha"], metrics["entropy"]]
    ).all()
    assert 0.0 <= metrics["lam"] <= trainer._lambda_max
    assert metrics["alpha"] > 0.0
    assert 0.0 < metrics["entropy"] <= math.log(5.0) + 1e-6


def test_primal_actor_loss_uses_detached_lambda_tensor():
    prime = _primal_trainer()
    import inspect

    train_source = inspect.getsource(prime.PrimalCVaRTrainer.train_step)
    assert "float(state.lambda_.detach())" not in train_source
    assert "state.lambda_.detach() * cost_cvar_per_action.detach()" in train_source


def test_primal_alpha_clamped_and_centered_q_preserves_ranking():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    raw = _raw_config()
    raw["learning"]["primal"] = {"alpha_lr": 1.0, "initial_alpha": 4.9}
    trainer = prime.PrimalCVaRTrainer(_bound(raw)[0], device="cpu")
    with torch.no_grad():
        for parameter in trainer._state.actors[0].parameters():
            parameter.zero_()
        list(trainer._state.actors[0].parameters())[-1][0] = 8.0
    for _ in range(10):
        trainer.train_step(_batch())
    assert 0.05 <= trainer.alpha <= 5.0 + 1e-6

    low = _raw_config()
    low["learning"]["primal"] = {"alpha_lr": 1.0, "initial_alpha": 0.051, "target_entropy": 0.01}
    trainer_low = prime.PrimalCVaRTrainer(_bound(low)[0], device="cpu")
    for _ in range(10):
        trainer_low.train_step(_batch())
    assert trainer_low.alpha >= 0.05 - 1e-6


def test_primal_default_target_entropy_does_not_pin_alpha_and_rejects_bound_uniform():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    normalized = validate_config(_raw_config())
    normalized["learning"]["primal"]["target_entropy"] = math.log(5.0)
    with pytest.raises(ConfigError, match="target_entropy"):
        prime.PrimalCVaRTrainer(BoundConfig(None, None, None, normalized), device="cpu")

    raw = _raw_config()
    raw["learning"]["primal"] = {"alpha_lr": 0.5, "initial_alpha": 1.0}
    trainer = prime.PrimalCVaRTrainer(_bound(raw)[0], device="cpu")
    with torch.no_grad():
        for parameter in trainer._state.actors[0].parameters():
            parameter.zero_()
    # Uniform policy has entropy log(5) / log(3) >> default target_entropy (0.25),
    # so alpha must decrease rather than climbing to the 5.0 upper clamp.
    for _ in range(5):
        trainer.train_step(_batch())
    assert trainer.alpha < 1.0
    assert trainer.alpha < 5.0


def test_primal_cvar_dual_update_projects_into_lambda_max():
    prime = _primal_trainer()
    raw = _raw_config(mode="frozen")
    raw["learning"]["primal"] = {
        "lambda_lr": 1.0,
        "cost_limit": 1.0,
        "lambda_max": 1.5,
        "initial_lambda": 0.0,
    }
    normalized = validate_config(raw)
    trainer = prime.PrimalCVaRTrainer(
        BoundConfig(None, None, None, normalized), device="cpu"
    )
    assert trainer._lambda_max == pytest.approx(1.5)
    assert trainer.cvarlambda == 0.0
    assert float(trainer._projected_lambda_update(3.0)) == pytest.approx(1.5)
    assert float(trainer._projected_lambda_update(2.0)) == pytest.approx(1.5)
    assert float(trainer._projected_lambda_update(0.0)) == pytest.approx(0.5)
    assert float(trainer._projected_lambda_update(0.0)) == pytest.approx(0.0)


def test_primal_gat_observation_and_iqn_cost_shape():
    prime = _primal_trainer()
    import torch

    torch.set_num_threads(1)
    raw = _raw_config(mode="frozen")
    raw["learning"]["model"]["observation"] = "gat"
    normalized = validate_config(raw)
    trainer = prime.PrimalCVaRTrainer(
        BoundConfig(None, None, None, normalized), device="cpu"
    )
    states = np.zeros((1, 1738), dtype=np.float32)
    states[:, 7] = 1.0
    logits = trainer.actor_logits(states, [0])
    assert logits.shape == (1, 5)
    assert np.isfinite(logits).all()
    with torch.no_grad():
        quantiles = trainer._state.cost[0](
            torch.from_numpy(states), torch.rand((1, 64))
        )
    assert tuple(quantiles.shape) == (1, 64, 5)
    assert bool(torch.isfinite(quantiles).all())


# ---------------------------------------------------------------------------
# MCF / HiGHS
# ---------------------------------------------------------------------------


def _diamond_links(lp, *, first_capacity: float = 10.0, final_capacity: float = 10.0):
    return (
        lp.Link("ab", "a", "b", first_capacity),
        lp.Link("bd", "b", "d", final_capacity),
        lp.Link("ac", "a", "c", first_capacity),
        lp.Link("cd", "c", "d", final_capacity),
    )


def test_calibrate_load_mbps_uses_the_highs_snapshot_capacity():
    pytest.importorskip("scipy")
    from leo_fast.mcf_lp import Commodity, Link, calibrate_load_mbps

    links = (Link("ab", "a", "b", 10_000_000.0),)
    commodities = (
        Commodity("od", "a", "b", 100_000_000.0, (("ab",),)),
    )
    result = calibrate_load_mbps(
        links,
        commodities,
        ratios=(0.40, 0.85, 1.15, 1.50),
    )
    assert result["capacity_bps"] == pytest.approx(10_000_000.0)
    assert result["capacity_mbps"] == pytest.approx(10.0)
    assert result["load_mbps"][0.4] == pytest.approx(4.0)
    assert result["load_mbps"][0.85] == pytest.approx(8.5)
    assert result["load_mbps"][1.15] == pytest.approx(11.5)
    assert result["load_mbps"][1.50] == pytest.approx(15.0)


def test_fixed_demand_calibration_preserves_the_offered_proportions():
    lp = _mcf_lp()
    links = (
        lp.Link("narrow", "a", "b", 10e6),
        lp.Link("wide", "c", "d", 100e6),
    )
    demand = (
        lp.Commodity("mostly-narrow", "a", "b", 80e6, (("narrow",),)),
        lp.Commodity("mostly-wide", "c", "d", 20e6, (("wide",),)),
    )
    free = lp.calibrate_load_mbps(links, demand)
    fixed = lp.calibrate_load_mbps(links, demand, demand_mode="fixed_mix")
    assert free["capacity_mbps"] == pytest.approx(30.0)
    assert fixed["capacity_mbps"] == pytest.approx(12.5)
    assert fixed["load_mbps"][0.40] == pytest.approx(5.0)
    assert fixed["solver"].accepted_bps == pytest.approx(100e6)


def test_candidate_search_reaches_long_corridor_before_enumeration_budget():
    from leo_fast.mcf_lp import Link, _generate_candidate_paths

    links = {}
    for stage in range(25):
        for branch in ("a", "b"):
            middle = f"{stage}{branch}"
            for tail, head in ((str(stage), middle), (middle, str(stage + 1))):
                link = Link(f"{tail}>{head}", tail, head, 10.0)
                links[link.link_id] = link
    paths = _generate_candidate_paths(links, "0", "25", 10)
    assert len(set(paths)) == 10
    assert {len(path) for path in paths} == {50}


def test_corridor_capacity_snapshot_uses_moving_coverage_and_shared_gsl_ports():
    from leo_fast.scenarios import build_capacity_snapshot

    kwargs = dict(name="S1_gravity_corridor", scale="tier1_66",
                  pairs=[("new-york", "london"), ("new-york", "paris")])
    start = build_capacity_snapshot(**kwargs, snapshot_s=0.0)
    later = build_capacity_snapshot(**kwargs, snapshot_s=60.0)
    assert start.metadata["uplink_anchor_by_city"]["new-york"] != (
        later.metadata["uplink_anchor_by_city"]["new-york"]
    )
    for snapshot in (start, later):
        links = {link.link_id: link for link in snapshot.links}
        assert sum(link.tail == "origin:new-york" for link in links.values()) == 1
        assert int(links["up:new-york"].head) in snapshot.metadata[
            "visible_satellites_by_city"
        ]["new-york"]
        for target in ("london", "paris"):
            for sat in snapshot.metadata["visible_satellites_by_city"][target]:
                assert links[f"down:{sat}"].head == links[f"delivery:{sat}:{target}"].tail
        assert all(not commodity.candidate_paths for commodity in snapshot.commodities)


def test_diamond_max_throughput_reports_unmet_demand():
    lp = _mcf_lp()
    links = _diamond_links(lp)
    commodity = lp.Commodity("od", "a", "d", 30.0, (("ab", "bd"), ("ac", "cd")))
    result = lp.solve_snapshot(links, (commodity,), objective="max_throughput", k=10)
    assert result.status == "optimal"
    assert result.accepted_bps == pytest.approx(20.0, abs=1e-7)
    assert result.unmet_demand_bps == pytest.approx(10.0, abs=1e-7)
    assert result.max_link_utilization == pytest.approx(1.0, abs=1e-7)
    assert not result.fully_satisfied


def test_diamond_min_mlu_balances_paths():
    lp = _mcf_lp()
    links = _diamond_links(lp)
    commodity = lp.Commodity("od", "a", "d", 15.0, (("ab", "bd"), ("ac", "cd")))
    result = lp.solve_snapshot(links, (commodity,), objective="min_mlu", k=10)
    assert result.status == "optimal"
    assert result.accepted_bps == pytest.approx(15.0, abs=1e-7)
    assert result.unmet_demand_bps == 0.0
    assert result.max_link_utilization == pytest.approx(0.75, abs=1e-7)
    assert len(result.allocations) == 2
    assert all(
        item.flow_bps == pytest.approx(7.5, abs=1e-7) for item in result.allocations
    )


def test_min_mlu_returns_overload_instead_of_infeasible():
    lp = _mcf_lp()
    links = _diamond_links(lp, first_capacity=5.0)
    commodity = lp.Commodity("od", "a", "d", 15.0, (("ab", "bd"), ("ac", "cd")))
    result = lp.solve_snapshot(links, (commodity,), objective="min_mlu", k=10)
    assert result.status == "optimal"
    assert result.accepted_bps == pytest.approx(15.0, abs=1e-7)
    assert result.unmet_demand_bps == pytest.approx(0.0, abs=1e-7)
    assert result.max_link_utilization == pytest.approx(1.5, abs=1e-7)
    assert result.max_link_utilization > 1.0


def test_min_mlu_strictly_minimizes_max_ratio_with_bottlenecks():
    lp = _mcf_lp()
    links = (
        lp.Link("ab", "a", "b", 10.0),
        lp.Link("bd", "b", "d", 4.0),
        lp.Link("ac", "a", "c", 4.0),
        lp.Link("cd", "c", "d", 10.0),
    )
    commodity = lp.Commodity("od", "a", "d", 8.0, (("ab", "bd"), ("ac", "cd")))
    result = lp.solve_snapshot(links, (commodity,), objective="min_mlu", k=10)
    assert result.max_link_utilization == pytest.approx(1.0, abs=1e-7)
    assert sorted(round(item.flow_bps, 6) for item in result.allocations) == [4.0, 4.0]


def test_unreachable_min_mlu_is_infeasible_but_max_throughput_is_zero():
    lp = _mcf_lp()
    links = (lp.Link("ab", "a", "b", 10.0), lp.Link("cd", "c", "d", 10.0))
    commodity = lp.Commodity("od", "a", "d", 5.0)
    with pytest.raises(lp.McfInfeasibleError, match="infeasible"):
        lp.solve_snapshot(links, (commodity,), objective="min_mlu", k=10)
    result = lp.solve_snapshot(links, (commodity,), objective="max_throughput", k=10)
    assert result.status == "optimal"
    assert result.accepted_bps == pytest.approx(0.0)
    assert result.unmet_demand_bps == pytest.approx(5.0)
    assert not result.fully_satisfied


def test_zero_demand_with_empty_candidates_is_trivially_feasible():
    lp = _mcf_lp()
    links = (lp.Link("ab", "a", "b", 10.0),)
    commodity = lp.Commodity("od", "a", "d", 0.0)
    result = lp.solve_snapshot(links, (commodity,), objective="min_mlu", k=10)
    assert result.status == "optimal"
    assert result.accepted_bps == 0.0
    assert result.unmet_demand_bps == 0.0
    assert result.fully_satisfied


def test_parallel_edge_auto_paths_are_deterministic():
    lp = _mcf_lp()
    links = (
        lp.Link("ab-1", "a", "b", 5.0),
        lp.Link("ab-2", "a", "b", 5.0),
        lp.Link("bd", "b", "d", 10.0),
    )
    auto = lp.Commodity("od", "a", "d", 10.0)
    first = lp.solve_snapshot(links, (auto,), objective="min_mlu", k=10)
    second = lp.solve_snapshot(links, (auto,), objective="min_mlu", k=10)

    def flows(result):
        return {item.path: item.flow_bps for item in result.allocations}

    assert first.max_link_utilization == pytest.approx(1.0, abs=1e-7)
    assert set(flows(first)) == {("ab-1", "bd"), ("ab-2", "bd")}
    assert flows(first) == pytest.approx(flows(second))

    explicit = lp.Commodity(
        "od", "a", "d", 10.0, (("ab-1", "bd"), ("ab-2", "bd"))
    )
    explicit_result = lp.solve_snapshot(links, (explicit,), objective="min_mlu", k=10)
    assert explicit_result.max_link_utilization == pytest.approx(1.0, abs=1e-7)


def test_auto_generated_paths_span_source_edges_on_a_small_grid():
    lp = _mcf_lp()

    def grid(n: int = 4):
        links = []
        for i in range(n):
            for j in range(n):
                if i + 1 < n:
                    links.append(
                        lp.Link(f"h{i}_{j}", f"{i},{j}", f"{i+1},{j}", 10.0)
                    )
                if j + 1 < n:
                    links.append(
                        lp.Link(f"v{i}_{j}", f"{i},{j}", f"{i},{j+1}", 10.0)
                    )
        return tuple(links)

    commodity = lp.Commodity("od", "0,0", "3,3", 20.0)
    result = lp.solve_snapshot(grid(), (commodity,), objective="min_mlu", k=10)
    assert result.max_link_utilization == pytest.approx(1.0, abs=1e-7)
    assert len(result.allocations) >= 2
    assert {item.path[0] for item in result.allocations} == {"h0_0", "v0_0"}


def test_max_throughput_keeps_hard_capacity_on_parallel_edges():
    lp = _mcf_lp()
    links = (
        lp.Link("ab-1", "a", "b", 5.0),
        lp.Link("ab-2", "a", "b", 5.0),
        lp.Link("bd", "b", "d", 10.0),
    )
    commodity = lp.Commodity("od", "a", "d", 15.0)
    result = lp.solve_snapshot(links, (commodity,), objective="max_throughput", k=10)
    assert result.accepted_bps == pytest.approx(10.0)
    assert result.unmet_demand_bps == pytest.approx(5.0)
    assert result.max_link_utilization == pytest.approx(1.0)
    assert not result.fully_satisfied


def test_explicit_input_contract_failures():
    lp = _mcf_lp()
    links = _diamond_links(lp)
    commodity = lp.Commodity("od", "a", "d", 15.0, (("ab", "bd"), ("ac", "cd")))

    too_many = lp.Commodity("too-many", "a", "d", 1.0, tuple([("ab", "bd")] * 11))
    with pytest.raises(lp.McfInputError, match="candidate paths"):
        lp.solve_snapshot(links, (too_many,), objective="max_throughput", k=10)

    disconnected = lp.Commodity("disconnected", "a", "d", 1.0, (("ab", "cd"),))
    with pytest.raises(lp.McfInputError, match="disconnected"):
        lp.solve_snapshot(links, (disconnected,), objective="max_throughput", k=10)

    with pytest.raises(lp.McfInputError, match=r"\[1,10\]"):
        lp.solve_snapshot(links, (commodity,), objective="max_throughput", k=11)

    duplicate = lp.Commodity(
        "duplicate", "a", "d", 1.0, (("ab", "bd"), ("ab", "bd"))
    )
    with pytest.raises(lp.McfInputError, match="duplicates"):
        lp.solve_snapshot(links, (duplicate,), objective="max_throughput", k=10)

    non_simple_links = (
        lp.Link("ab", "a", "b", 10.0),
        lp.Link("ba", "b", "a", 10.0),
        lp.Link("ad", "a", "d", 10.0),
    )
    non_simple = lp.Commodity("non-simple", "a", "d", 1.0, (("ab", "ba", "ad"),))
    with pytest.raises(lp.McfInputError, match="repeats a node"):
        lp.solve_snapshot(
            non_simple_links, (non_simple,), objective="max_throughput", k=10
        )
