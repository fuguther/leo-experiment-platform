"""PR #103 replay, episode boundaries and learning objectives."""
import gc
import hashlib
import json

import numpy as np
import pytest
import torch

from leo_fast import config, experiment_runner as er
from leo_fast.tests.test_episode_cases_replay import (
    FakeSimulation, _execute, _plan, source_manifest,
)
from leo_fast.tests.test_pr102_survival_congestion_rl import _native_simulation
from leo_fast.tests.test_survival_trainer import _batch, _config
from leo_fast.trainer import PyTorchDDQNTrainer, _checkpoint_model


def _drain(simulation, count=1):
    batches = []
    while not simulation.done():
        for agent in simulation.run_until_train_ready():
            batches.append(simulation.sample_replay(agent, count))
    return batches, simulation.finalize()


def test_owned_replay_survives_adoption_resampling_and_destruction():
    options = dict(replay_retention_mode="unbiased_equal_prob", replay_strata=2,
                   batch_size=2, replay_insert_stride=1)
    source, dest = _native_simulation(**options), _native_simulation(**options)
    with pytest.raises(RuntimeError, match="finish"):
        dest.adopt_replay_from(source)
    batches, summary = _drain(source, 2)
    first = batches[0]
    arrays = {k: v for k, v in first.items() if isinstance(v, np.ndarray)}
    expected = {k: v.copy() for k, v in arrays.items()}
    for array in arrays.values():
        assert array.flags.owndata and not array.flags.writeable and array.base is None
    for key, dtype in (
        ("terminal_delivered", np.uint8), ("dispatch_externality_cost", np.float32),
        ("regime_id", np.uint16), ("episode_id", np.uint32),
        ("cumulative_decision_time_s", np.float64), ("global_index", np.uint64),
    ):
        assert first[key].dtype == dtype and first[key].shape == (2,)
    assert sorted(first["global_index"]) == [0, 1]
    with pytest.raises(ValueError, match="schema"):
        _native_simulation(batch_size=2).adopt_replay_from(source)
    with pytest.raises(ValueError, match="schema"):
        _native_simulation(**options, cost_norm_s=0.09).adopt_replay_from(source)
    dest.set_episode_metadata(episode_id=1, regime_id=1, clock_offset_s=summary["end_s"])
    dest.adopt_replay_from(source)
    for operation in (lambda: dest.adopt_replay_from(source), source.run_until_train_ready,
                      lambda: source.sample_replay(0, 1), lambda: source.run_until(0.16)):
        with pytest.raises(RuntimeError, match="consumed"):
            operation()
    later, carried = _drain(dest, 2)
    assert carried["replay_span_s"] >= summary["end_s"]
    assert later
    for batch in later:
        assert sorted(batch["regime_id"]) == [0, 1]
        np.testing.assert_array_equal(batch["regime_id"], batch["episode_id"])
        new = batch["episode_id"] == 1
        assert np.all(batch["global_index"][new] >= summary["transitions"])
        np.testing.assert_allclose(batch["cumulative_decision_time_s"],
                                   batch["decision_time_s"] + new * summary["end_s"])
    assert dest.replay_counters(0)[1]["sampled"] == len(later)
    del dest, source, later, batches
    gc.collect()
    for key, array in arrays.items():
        np.testing.assert_array_equal(array, expected[key])


@pytest.mark.parametrize("routing", ["primal_cvar", "hybrid_table_dql"])
@pytest.mark.parametrize("key", ["survival_kappa_per_s", "externality_price_per_s"])
def test_primal_cannot_silently_ignore_objective(routing, key):
    raw = _config()
    raw["routing"] = routing
    raw["learning"]["model"]["policy_mode"] = "stochastic_logits"
    config.validate_config(raw)
    raw["learning"][key] = 1.0
    with pytest.raises(config.ConfigError, match=key):
        config.validate_config(raw)


@pytest.mark.parametrize("key,value", [
    ("replay_retention_prob", 0), ("replay_retention_prob", 1.01),
    ("replay_strata", True), ("replay_strata", 1.5), ("replay_strata", 0),
    ("replay_stratum_eviction", "unknown"), ("replay_stratum_sampling", "unknown"),
    ("replay_retention_mode", "unknown"), ("target_sync_mode", "unknown"),
    ("externality_mode", "unknown"), ("externality_time_scale_s", 0),
    ("polyak_tau", float("nan")), ("polyak_tau", 0), ("polyak_tau", 1.1),
])
def test_invalid_options(key, value):
    with pytest.raises(config.ConfigError, match=key):
        config.validate_config({"learning": {key: value}})


@pytest.mark.parametrize("mode,rows", [
    ("auto_legacy", [2, 4, 6, 8, 10]), ("carry", [2, 4, 6, 8, 10]),
    ("reset", [2, 2, 2, 2, 2]),
])
def test_persistence_and_case_clock(source_manifest, monkeypatch, mode, rows):
    raw = _plan(max_episodes=5)
    raw["training"]["replay_persistence"] = mode
    raw["jobs"][0]["config_overrides"]["learning"].update(
        replay_retention_mode="unbiased_equal_prob", replay_strata=4,
    )
    metadata = []
    monkeypatch.setattr(FakeSimulation, "set_episode_metadata",
                        lambda self, *args: metadata.append(args), raising=False)
    result = _execute(raw, source_manifest)
    assert result["status"] == "success", result["failures"]
    assert [e["replay_rows"] for e in result["receipts"][0]["episodes"]] == rows
    assert [(e, r) for e, r, t in metadata] == list(enumerate([0, 1, 2, 3, 1]))
    assert [t for e, r, t in metadata] == pytest.approx([0, 0.2, 0.4, 0.6, 0.8])
    plain = er.parse_plan(_plan(max_episodes=2, with_cases=False))
    settings = er._parse_training(raw["training"])
    assert settings.carries_replay(plain.jobs[0], {}) == (mode == "carry")


def test_polyak_per_optimizer_step_and_checkpoint(tmp_path):
    raw = _config()
    raw["learning"].update(target_sync_mode="polyak", polyak_tau=0.25)
    trainer = PyTorchDDQNTrainer(raw)
    with torch.no_grad():
        for parameter in trainer._online[0].parameters():
            parameter.zero_()
        for parameter in trainer._target[0].parameters():
            parameter.fill_(1)
    # Terminal zero rewards keep online fixed through real optimizer steps.
    for step in range(1, 6):
        metrics = trainer.train_step_metrics(_batch(dones=[True] * 4))
        assert metrics["target_sync_steps"] == step
        for parameter in trainer._target[0].parameters():
            assert torch.all(parameter == 0.75 ** step)
    path = tmp_path / "polyak.pt"
    trainer.save_checkpoint(path)
    restored = PyTorchDDQNTrainer(raw)
    restored.load_checkpoint(path)
    assert torch.equal(trainer._target[0].flat_tensor(), restored._target[0].flat_tensor())


@pytest.mark.parametrize("kappa", [0.0, 2.0])
@pytest.mark.parametrize("mode", ["legacy_reward", "dispatch_utility"])
def test_externality_target(monkeypatch, kappa, mode):
    raw = _config(kappa=kappa, gamma=0.75)
    raw["learning"].update(externality_mode=mode, externality_price_per_s=0.2)
    trainer = PyTorchDDQNTrainer(raw)
    with torch.no_grad():
        for network in (trainer._online[0], trainer._target[0]):
            for parameter in network.parameters():
                parameter.zero_()
        trainer._target[0].b3.fill_(1.0)
    dt = torch.tensor([0.01, 0.03, 0.2, 0.4])
    cost = torch.tensor([0.2, 0.3, 0.1, 0.4])
    reward = torch.tensor([0., 0., 1., 0.])
    bootstrap = torch.tensor([1., 1., 0., 0.])
    discount = torch.exp(-kappa * dt)
    if mode == "legacy_reward":
        reward = reward - cost
        expected = discount * (reward + (1.0 if kappa else 0.75) * bootstrap)
    else:
        expected = -cost + discount * (reward + bootstrap)
    batch = _batch(dt_s=dt, rewards=reward, dones=[False, False, True, True])
    if mode == "dispatch_utility":
        with pytest.raises(ValueError, match="dispatch_externality_cost"):
            trainer.train_step(batch)
    batch["dispatch_externality_cost"] = cost
    original = torch.nn.functional.smooth_l1_loss
    targets = []

    def record(current, target):
        targets.append(target.clone())
        return original(current, target)

    monkeypatch.setattr(torch.nn.functional, "smooth_l1_loss", record)
    trainer.train_step(batch)
    torch.testing.assert_close(targets[0], expected, rtol=0, atol=0)


def test_gat_semantics_and_fixed_legacy_identities():
    raw = _config()
    raw["learning"]["model"]["observation"] = "gat"
    model = _checkpoint_model(config.validate_config(raw))
    assert model["observation_semantics"] == "gat-total-queue-occupancy-v4"
    defaults = config.LEARNING_OPT_IN_DEFAULTS
    normalized = config.validate_config({"learning": defaults})
    assert normalized == config.validate_config({})
    # Captured before editing e0fff50. Fix all provenance inputs too.
    assert hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest() == (
        "65a223408375646aab7cc7427cef438d28ef37d1d210774e4fab41772596f6dc"
    )
    plan = _plan(max_episodes=3)
    plan["source_commit"] = "e0fff50e2d782967cd05e3eb5ba3035d004495a2"

    def recipe():
        parsed = er.parse_plan(plan)
        return er._recipe_id(parsed, parsed.jobs[0], "a" * 64)

    baseline = "e28b1f4b4b021481fb37b4bc8a516daf4e6287accbd0eab077fb94823de8cc60"
    assert recipe() == baseline
    plan["training"]["replay_persistence"] = "auto_legacy"
    plan["jobs"][0]["config_overrides"]["learning"].update(defaults)
    assert recipe() == baseline
    plan["training"]["replay_persistence"] = "reset"
    assert recipe() != baseline
    plan["training"]["replay_persistence"] = "unknown"
    with pytest.raises(er.PlanError, match="replay_persistence"):
        recipe()
