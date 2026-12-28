"""PR #104 SDS-RL distributional C51, utility, overtaking, and selector parity."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest
import torch

from leo_fast import config
from leo_fast.models import (
    SDSRL_LATENCY_BINS,
    SDSRL_LATENCY_BIN_CENTERS_S,
    SDSRL_ATOMS,
    project_delta_pmf,
    sdsrl_base_utility,
    sdsrl_overtake_probability,
    sdsrl_softmax,
    shift_defective_pmf,
)
from leo_fast.trainer import PyTorchDDQNTrainer


def _distributional_raw(
    *,
    hidden1: int = 8,
    hidden2: int = 4,
    two_hop: bool = True,
    sibling_mode: str = "none",
    overtaking_weight: float = 0.5,
    externality_mode: str = "dispatch_utility",
    externality_price: float = 1.0,
    utility_kind: str = "deadline_hinge",
    target_sync_mode: str = "polyak",
    polyak_tau: float = 0.05,
):
    return {
        "routing": "learned",
        "control": {"vis_k": 2},
        "learning": {
            "mode": "train",
            "reward": {"kind": "delivery_prob"},
            "replay_capacity_per_agent": 128,
            "batch_size": 4,
            "train_every": 1,
            "epsilon_start": 0.0,
            "epsilon_end": 0.0,
            "target_sync_mode": target_sync_mode,
            "polyak_tau": polyak_tau,
            "externality_mode": externality_mode,
            "externality_price_per_s": externality_price,
            "externality_time_scale_s": 0.010,
            "sdsrl_utility_kind": utility_kind,
            "sdsrl_overtaking_weight": overtaking_weight,
            "model": {
                "observation": "edge_tree",
                "scope": "shared",
                "hidden1": hidden1,
                "hidden2": hidden2,
                "edge_two_hop": two_hop,
                "edge_sibling_mode": sibling_mode,
                "edge_distributional_bins": 16,
            },
        },
    }


def _core_model(raw):
    import _leo_core as core

    model = config.validate_config(raw)["learning"]["model"]
    native = core.ModelConfig()
    native.observation = core.ObservationKind[model["observation"]]
    native.scope = core.AgentScope[model["scope"]]
    native.hidden1 = model["hidden1"]
    native.hidden2 = model["hidden2"]
    native.gat_hidden = model["gat_hidden"]
    native.gat_heads = model["gat_heads"]
    native.gat_layers = model.get("gat_layers", 1)
    native.policy_mode = core.PolicyMode[model["policy_mode"]]
    native.edge_horizon_features = bool(model.get("edge_horizon_features", False))
    native.edge_two_hop = bool(model.get("edge_two_hop", False))
    native.edge_kl_alpha = float(model.get("edge_kl_alpha", 0.0))
    native.edge_prior_floor = float(model.get("edge_prior_floor", 0.05))
    native.edge_use_slack_and_slope = bool(
        model.get("edge_use_slack_and_slope", False)
    )
    native.edge_sibling_mode = model.get("edge_sibling_mode", "none")
    native.edge_prior_gating = bool(model.get("edge_prior_gating", False))
    native.edge_sibling_context = bool(
        model.get("edge_sibling_context", False)
    )
    native.edge_distributional_bins = int(
        model.get("edge_distributional_bins", 0)
    )
    return native


def _core_engine(trainer, raw):
    import _leo_core as core

    engine = core.InferenceEngine(_core_model(raw), 1)
    weights = np.ascontiguousarray(trainer.export_flat_weights()[0], dtype=np.float32)
    engine.sync(weights)
    return engine


def _edge_observations(model, count, seed=17, valid_mask=None):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    row_width = model.row_width
    rows = torch.randn((count, 4, row_width), generator=generator) * 0.25
    if valid_mask is None:
        valid_mask = np.ones((count, 4), dtype=bool)
    rows[..., 0] = torch.as_tensor(valid_mask, dtype=torch.float32)
    return rows.flatten(1).numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# (a) Python <-> C++ 17-logit + U_base + P_overtake parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("two_hop", "sibling_mode"), [(False, "none"), (True, "best")])
def test_python_cpp_distributional_logits_pmf_utility_overtake_parity(
    two_hop, sibling_mode
):
    import _leo_core as core

    torch.set_num_threads(1)
    raw = _distributional_raw(
        hidden1=8, hidden2=4, two_hop=two_hop, sibling_mode=sibling_mode
    )
    trainer = PyTorchDDQNTrainer(raw, device="cpu")
    engine = _core_engine(trainer, raw)
    model = trainer._online[0]
    count = 6
    legal = np.zeros((count, 5), dtype=bool)
    for row in range(count):
        legal[row, 1:] = np.array([True, True, row % 2 == 0, True])
    observations = _edge_observations(
        model, count, seed=29,
        valid_mask=np.ones((count, 4), dtype=bool),
    )
    python_logits = trainer.distribution_logits(
        observations, legal_masks=legal
    )
    cpp_logits = np.stack([
        engine.forward_distributional(0, observations[row], legal[row])
        for row in range(count)
    ])
    assert cpp_logits.shape == (count, 5, 17)
    np.testing.assert_allclose(cpp_logits, python_logits, rtol=0, atol=1e-5)
    python_pmf = sdsrl_softmax(python_logits)
    for row in range(count):
        for action in range(5):
            cpp_pmf = core.sdsrl_softmax(
                cpp_logits[row, action].astype(np.float32)
            )
            np.testing.assert_allclose(
                cpp_pmf, python_pmf[row, action], rtol=0, atol=1e-5
            )
    assert np.allclose(python_pmf.sum(axis=-1), 1.0, atol=1e-12)

    rng = np.random.default_rng(7)
    random_pmf = sdsrl_softmax(rng.normal(0, 1.2, (5, 17)))
    for kind, kappa, deadline, tau, lam, alpha in (
        ("survival", 1.0 / 0.15, 0.120, 0.150, 1.0, 0.01),
        ("survival", 0.0, 0.120, 0.150, 1.0, 0.01),
        ("deadline_tail", 0.0, 0.120, 0.120, 2.5, 0.01),
        ("deadline_hinge", 0.0, 0.100, 0.150, 1.0, 0.01),
        ("deadline_hinge", 0.0, 0.200, 0.250, 2.5, 0.05),
        ("cvar", 0.0, 0.120, 0.150, 1.0, 0.05),
        ("cvar", 0.0, 0.120, 0.150, 1.0, 0.5),
    ):
        for pmf in random_pmf:
            py_utility = sdsrl_base_utility(
                pmf, kind,
                survival_kappa_per_s=kappa,
                deadline_s=deadline,
                tail_tau_s=tau,
                tail_lambda=lam,
                cvar_alpha=alpha,
            )
            cpp_utility = core.sdsrl_base_utility(
                pmf.astype(np.float64), kind, kappa, deadline, tau, lam, alpha
            )
            assert cpp_utility == pytest.approx(py_utility, abs=1e-5, rel=0)

    candidate = sdsrl_softmax(rng.normal(0, 1.0, 17))
    previous = sdsrl_softmax(rng.normal(0, 1.0, 17))
    for delta in (0.0, 0.004, 0.020, 0.150, 1.5):
        for has_prev in (False, True):
            for prev_action in (1, 2, 3):
                for action in (1, 2, 3, 4):
                    py_prob = sdsrl_overtake_probability(
                        candidate, previous, has_prev, prev_action, action,
                        delta,
                    )
                    cpp_prob = core.sdsrl_overtake_probability(
                        candidate, previous, has_prev, prev_action, action,
                        delta,
                    )
                    assert cpp_prob == pytest.approx(py_prob, abs=1e-5, rel=0)
                    if not has_prev or action == prev_action:
                        assert cpp_prob == 0.0
    brute = 0.0
    for k in range(SDSRL_LATENCY_BINS):
        suffix = 0.0
        for j in range(SDSRL_LATENCY_BINS):
            if SDSRL_LATENCY_BIN_CENTERS_S[j] > SDSRL_LATENCY_BIN_CENTERS_S[k] + 0.02:
                suffix += previous[j]
        brute += candidate[k] * suffix
    assert sdsrl_overtake_probability(
        candidate, previous, True, 1, 2, 0.02
    ) == pytest.approx(brute, abs=1e-12, rel=0)


# ---------------------------------------------------------------------------
# (b) C51 continuous-time projection/shift conservation and trainer target
# ---------------------------------------------------------------------------
def test_c51_continuous_time_shift_mass_moment_and_failure_invariance():
    centers = np.array(
        list(SDSRL_LATENCY_BIN_CENTERS_S) + [0.0], dtype=np.float64
    )
    for dt_s in (0.0, 0.002, 0.050, 0.120, 1.000, 2.350, 2.500):
        pmf = project_delta_pmf(np.array([dt_s], dtype=np.float64))[0]
        assert pmf.shape == (17,)
        assert pmf[16] == 0.0
        assert pmf.sum() == pytest.approx(1.0, abs=1e-6, rel=0)
        assert float(pmf @ centers) == pytest.approx(dt_s, abs=1e-6, rel=0)
    above = project_delta_pmf(np.array([2.6], dtype=np.float64))[0]
    assert above.sum() == pytest.approx(1.0, abs=1e-6, rel=0)
    assert float(above @ centers) == pytest.approx(2.5, abs=1e-6, rel=0)
    assert above[15] == pytest.approx(1.0, abs=1e-12, rel=0)

    delta0 = project_delta_pmf(np.array([0.0], dtype=np.float64))[0]
    for dt_s in (0.0, 0.002, 0.050, 0.100, 0.500, 1.000, 2.000, 2.350, 2.500):
        shifted = shift_defective_pmf(delta0, np.array([dt_s]))[0]
        assert shifted.sum() == pytest.approx(1.0, abs=1e-6, rel=0)
        assert float(shifted @ centers) == pytest.approx(dt_s, abs=1e-6, rel=0)
        assert shifted[16] == 0.0

    rng = np.random.default_rng(11)
    for _ in range(5):
        pmf = sdsrl_softmax(rng.normal(0, 1.0, 17))
        for dt_s in (0.0, 0.050, 0.500, 2.6):
            shifted = shift_defective_pmf(pmf, np.array([dt_s]))[0]
            assert shifted.sum() == pytest.approx(1.0, abs=1e-6, rel=0)
            assert shifted[16] == pytest.approx(pmf[16], abs=1e-12, rel=0)
        support_pmf = np.zeros(17, dtype=np.float64)
        support_pmf[:12] = rng.random(12)
        support_pmf[:12] /= support_pmf[:12].sum() * 1.2
        support_pmf[16] = 1.0 - support_pmf[:12].sum()
        old_mean = float(support_pmf @ centers)
        delivered_mass = float(support_pmf[:16].sum())
        shifted = shift_defective_pmf(support_pmf, np.array([1.0]))[0]
        assert shifted.sum() == pytest.approx(1.0, abs=1e-6, rel=0)
        assert float(shifted @ centers) == pytest.approx(
            old_mean + delivered_mass, abs=1e-6, rel=0
        )
        assert shifted[16] == pytest.approx(support_pmf[16], abs=1e-12, rel=0)


def test_trainer_c51_target_projection_terminal_failure_and_shift():
    torch.set_num_threads(1)
    raw = _distributional_raw(
        hidden1=4, hidden2=2, two_hop=False,
        overtaking_weight=0.0, externality_mode="legacy_reward",
        externality_price=0.0,
    )
    trainer = PyTorchDDQNTrainer(raw, device="cpu")
    with torch.no_grad():
        for network in (trainer._online[0], trainer._target[0]):
            for parameter in network.parameters():
                parameter.zero_()
    width = trainer._online[0].input_width
    states = np.zeros((3, width), dtype=np.float32)
    next_states = np.zeros((3, width), dtype=np.float32)
    for row in range(3):
        for edge in range(4):
            states[row, edge * (width // 4)] = 1.0
            next_states[row, edge * (width // 4)] = 1.0
    next_legal = np.zeros((3, 5), dtype=bool)
    next_legal[2, 1:5] = True
    batch = {
        "states": states,
        "next_states": next_states,
        "rewards": np.zeros(3, dtype=np.float32),
        "actions": np.ones(3, dtype=np.int64),
        "dones": np.array([True, True, False], dtype=bool),
        "next_legal": next_legal,
        "dt_s": np.array([0.050, 0.020, 0.050], dtype=np.float32),
        "terminal_delivered": np.array([1, 0, 0], dtype=np.uint8),
    }
    data = trainer._to_batch(batch)
    with torch.no_grad():
        target = trainer._c51_target_pmf(
            data, trainer._online[0], trainer._target[0]
        )
    centers = torch.tensor(
        list(SDSRL_LATENCY_BIN_CENTERS_S) + [0.0], dtype=torch.float64
    )
    delivered = target[0]
    assert float(delivered.sum()) == pytest.approx(1.0, abs=1e-6, rel=0)
    assert float(delivered[16]) == 0.0
    assert float(delivered @ centers) == pytest.approx(0.050, abs=1e-6, rel=0)
    failed = target[1]
    assert float(failed[16]) == pytest.approx(1.0, abs=1e-12, rel=0)
    assert float(failed[:16].sum()) == pytest.approx(0.0, abs=1e-12, rel=0)
    continued = target[2]
    assert float(continued.sum()) == pytest.approx(1.0, abs=1e-6, rel=0)
    # Uniform target PMF has failure atom 1/17, unchanged by the time shift.
    assert float(continued[16]) == pytest.approx(1.0 / 17.0, abs=1e-12, rel=0)
    metrics = trainer.train_step_metrics(batch)
    assert math.isfinite(metrics["loss"])
    assert float(metrics["loss"]) == pytest.approx(math.log(17.0), abs=1e-5, rel=0)
    assert float(metrics["q_mean"]) <= 1.0


# ---------------------------------------------------------------------------
# (c) Exact Double-DQN selector parity (C++ execution vs Python trainer a*)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gate", ["none", "prev_utility"])
def test_exact_double_dqn_selector_parity_with_overtaking_and_externality(gate):
    import _leo_core as core

    torch.set_num_threads(1)
    raw = _distributional_raw(
        hidden1=8, hidden2=4, two_hop=True, sibling_mode="none",
        overtaking_weight=0.5, externality_mode="dispatch_utility",
        externality_price=1.0,
    )
    if gate == "prev_utility":
        raw["learning"].update(sdsrl_utility_kind="deadline_tail", sdsrl_tail_tau_s=0.120,
                               sdsrl_overtaking_gate=gate)
        raw["learning"]["model"].update(edge_sibling_mode="best", edge_horizon_features=True)
    trainer = PyTorchDDQNTrainer(raw, device="cpu")
    engine = _core_engine(trainer, raw)
    model = trainer._online[0]
    count = 6
    states = _edge_observations(model, count, seed=41)
    next_states = _edge_observations(model, count, seed=43)
    next_legal = np.zeros((count, 5), dtype=bool)
    next_legal[:, 1:5] = True
    next_legal[5, 3:] = False
    if gate == "prev_utility":
        next_legal[1, 4] = False
        # Identical observations isolate a cost difference lost in float32.
        rows = next_states[5].reshape(4, -1)
        rows[1] = rows[0]
    legal = np.zeros((count, 5), dtype=bool)
    legal[:, 1:5] = True
    rng = np.random.default_rng(23)
    prev_pmf = sdsrl_softmax(rng.normal(0, 1.0, (count, 17))).astype(np.float32)
    has_prev = np.array([1, 1, 1, 0, 1, 0], dtype=np.uint8)
    prev_action = np.array([1, 2, 3, 0, 4, 0], dtype=np.uint8)
    delta = np.array([0.010, 0.020, 0.005, 0.0, 0.030, 0.0], dtype=np.float32)
    ext_costs = rng.uniform(0.0, 0.2, (count, 4)).astype(np.float32)
    # Force the first row's base-utility winner to be penalized out of first place.
    base_pmfs = sdsrl_softmax(
        trainer.distribution_logits(next_states, legal_masks=next_legal)
    )
    base_utility = sdsrl_base_utility(
        base_pmfs[:, 1:5, :], trainer.sdsrl_utility_kind,
        survival_kappa_per_s=trainer.survival_kappa,
        deadline_s=trainer.sdsrl_deadline_s,
        tail_tau_s=trainer.sdsrl_tail_tau_s,
        tail_lambda=trainer.sdsrl_tail_lambda,
        cvar_alpha=trainer.sdsrl_cvar_alpha,
    )
    base_winner = int(np.argmax(base_utility[0])) + 1
    ext_costs[0, base_winner - 1] = 10.0
    batch = {
        "states": states,
        "next_states": next_states,
        "rewards": np.zeros(count, dtype=np.float32),
        "actions": np.ones(count, dtype=np.int64),
        "dones": np.zeros(count, dtype=bool),
        "next_legal": next_legal,
        "legal": legal,
        "dt_s": np.full(count, 0.02, dtype=np.float32),
        "terminal_delivered": np.zeros(count, dtype=np.uint8),
        "dispatch_externality_cost": np.zeros(count, dtype=np.float32),
        "next_has_prev": has_prev,
        "next_prev_action": prev_action,
        "next_prev_delta_s": delta,
        "next_prev_pmf": prev_pmf,
        "next_edge_ext_costs": ext_costs,
    }
    if gate == "prev_utility":
        # Strict 10 ms equality would become an overtake after a float32 round trip.
        batch["next_prev_delta_s_f64"] = delta.astype(np.float64)
        batch["next_prev_delta_s_f64"][0] = 0.010
        delta = batch["next_prev_delta_s_f64"]
        prev_pmf[0] = np.eye(17)[1]
        prev_pmf[1] = np.eye(17)[15]
        prev_pmf[4] = np.eye(17)[16]
        prev_action[0] = base_winner
        prev_action[1] = 4
        ext_costs = ext_costs.astype(np.float64)
        ext_costs[5, :2] = [0.1000000001, 0.1]
        batch["next_edge_ext_costs"] = ext_costs.astype(np.float32)
        batch["next_edge_ext_costs_f64"] = ext_costs
    python_actions = trainer.distributional_selector_actions(batch)
    data = trainer._to_batch(batch)
    scores = trainer._distributional_selector_scores(torch.from_numpy(base_pmfs), data)
    with torch.no_grad():
        target = trainer._c51_target_pmf(data, model, trainer._target[0])
        target_logits = trainer._distributional_logits(
            trainer._target[0], data["next_states"], data["next_legal"]
        )
        expected = shift_defective_pmf(
            sdsrl_softmax(target_logits)[torch.arange(count), python_actions], data["dt_s"]
        )
        torch.testing.assert_close(target, expected, rtol=0, atol=1e-12)
    if gate == "prev_utility":
        assert python_actions[5] == 2
    assert python_actions[0] != base_winner
    assert np.any(python_actions != (np.argmax(base_utility, axis=-1) + 1))
    for row in range(count):
        arguments = (
            0,
            np.ascontiguousarray(next_states[row], dtype=np.float32),
            next_legal[row].astype(bool),
            trainer.sdsrl_utility_kind,
            trainer.survival_kappa,
            trainer.sdsrl_deadline_s,
            trainer.sdsrl_tail_tau_s,
            trainer.sdsrl_tail_lambda,
            trainer.sdsrl_cvar_alpha,
            trainer.sdsrl_overtaking_weight,
            bool(has_prev[row]),
            int(prev_action[row]),
            float(delta[row]),
            np.ascontiguousarray(prev_pmf[row], dtype=np.float64),
            np.ascontiguousarray(ext_costs[row], dtype=np.float64),
        )
        result = engine.choose_sdsrl(*arguments, overtaking_gate=gate)
        if gate == "none":
            legacy = engine.choose_sdsrl(*arguments)
            assert legacy["action"] == result["action"] and legacy["utility"] == result["utility"]
            np.testing.assert_array_equal(legacy["pmf"], result["pmf"])
        assert result["action"] == int(python_actions[row])
        action = int(python_actions[row])
        overtake = sdsrl_overtake_probability(
            base_pmfs[row, action],
            prev_pmf[row].astype(np.float64),
            bool(has_prev[row]),
            int(prev_action[row]),
            action,
            float(delta[row]),
        )
        scale = 1.0
        if gate == "prev_utility":
            scale = sdsrl_base_utility(prev_pmf[row], "deadline_tail", tail_tau_s=0.120)
        expected_utility = (
            float(base_utility[row, action - 1])
            - trainer.sdsrl_overtaking_weight * scale * float(overtake)
            - float(ext_costs[row, action - 1])
        )
        assert scores[row, action].item() == pytest.approx(expected_utility, rel=0, abs=1e-12)
        assert float(result["utility"]) == pytest.approx(
            expected_utility, abs=1e-5, rel=0
        )
        np.testing.assert_allclose(
            result["pmf"], base_pmfs[row, action], rtol=0, atol=1e-5
        )


# ---------------------------------------------------------------------------
# (d) End-to-end tiny native episode training smoke
# ---------------------------------------------------------------------------
def test_sdsrl_native_episode_training_polyak_checkpoint_smoke(tmp_path):
    from leo_fast.runner import TrainingRunner
    from test_v2_baselines_scenarios import ring_config

    torch.set_num_threads(1)
    raw = ring_config("learned")
    raw["max_hops"] = 3
    raw["duration_s"] = 1.0
    raw["learning"] = {
        "mode": "train",
        "reward": {"kind": "delivery_prob"},
        "replay_capacity_per_agent": 128,
        "batch_size": 8,
        "train_every": 4,
        "epsilon_start": 0.0,
        "epsilon_end": 0.0,
        "target_sync_mode": "polyak",
        "polyak_tau": 0.01,
        "externality_mode": "dispatch_utility",
        "externality_price_per_s": 1.0,
        "externality_time_scale_s": 0.010,
        "sdsrl_utility_kind": "deadline_hinge",
        "sdsrl_overtaking_weight": 0.5,
        "model": {
            "observation": "edge_tree",
            "scope": "shared",
            "hidden1": 8,
            "hidden2": 4,
            "edge_two_hop": True,
            "edge_distributional_bins": 16,
        },
    }
    raw["control"]["vis_k"] = 2
    cells = ((0.0, 0.0), (0.0, 60.0), (0.0, 180.0))
    trace = [
        (0.2 + n * 0.008, 0, 1 if n % 2 == 0 else 2, 12000, n // 2)
        for n in range(20)
    ]
    runner = TrainingRunner(raw, cells, trace, device="cpu")
    trainer = runner.trainer
    simulation = runner.simulation
    simulation.sync_weights(trainer.export_flat_weights())
    initial_target = [
        parameter.detach().clone()
        for parameter in trainer._target[0].parameters()
    ]
    batches = []
    metrics_history = []
    while not simulation.done():
        ready = list(simulation.run_until_train_ready())
        if not ready:
            break
        for agent in ready:
            batch = simulation.sample_replay(agent, trainer.batch_size)
            batches.append(batch)
            metrics_history.append(trainer.train_step_metrics(batch))
            simulation.sync_weights(trainer.export_flat_weights())
    summary = simulation.finalize()
    assert batches and len(batches) == len(metrics_history)
    assert summary["replay_terminal_delivered"] > 0
    assert summary["replay_terminal_hop_limit"] > 0
    seen_delivered_terminal = False
    seen_failed_terminal = False
    seen_nonterminal = False
    for batch in batches:
        assert "next_has_prev" in batch
        for key, dtype, shape in (
            ("next_has_prev", np.uint8, (batch["count"],)),
            ("next_prev_action", np.uint8, (batch["count"],)),
            ("next_prev_delta_s", np.float32, (batch["count"],)),
            ("next_prev_pmf", np.float32, (batch["count"], 17)),
            ("next_edge_ext_costs", np.float32, (batch["count"], 4)),
        ):
            array = batch[key]
            assert array.dtype == dtype and array.shape == shape
            assert array.flags.owndata and not array.flags.writeable
            assert array.base is None
        dones = batch["dones"].astype(bool)
        delivered = batch["terminal_delivered"].astype(bool)
        seen_delivered_terminal |= bool(np.any(dones & delivered))
        seen_failed_terminal |= bool(np.any(dones & ~delivered))
        seen_nonterminal |= bool(np.any(~dones))
    assert seen_delivered_terminal and seen_failed_terminal and seen_nonterminal
    assert all(math.isfinite(float(row["loss"])) for row in metrics_history)
    assert len(metrics_history) >= 2
    assert trainer.target_update_counts[0] == trainer.train_counts[0]
    assert any(
        not torch.equal(before.detach(), after.detach())
        for before, after in zip(
            initial_target, trainer._target[0].parameters(), strict=True
        )
    )
    checkpoint = tmp_path / "pr104_sdsrl.pt"
    trainer.save_checkpoint(checkpoint)
    restored = PyTorchDDQNTrainer(raw, device="cpu")
    restored.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(
        trainer.export_flat_weights(), restored.export_flat_weights()
    )
    for expected, actual in zip(
        trainer._target[0].parameters(), restored._target[0].parameters(),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe_batch = batches[-1]
    np.testing.assert_array_equal(
        trainer.distributional_selector_actions(probe_batch),
        restored.distributional_selector_actions(probe_batch),
    )


def test_deadline_tail_masked_native_four_strata_training(tmp_path):
    from leo_fast.runner import create_simulation
    from test_v2_baselines_scenarios import ring_config, assert_conservation

    raw = ring_config("learned")
    raw["control"].update(vis_k=2, local_telemetry_mode="snapshot", rl_use_causal_queue_pred=True)
    learning = _distributional_raw(
        utility_kind="deadline_tail", sibling_mode="best", polyak_tau=0.005,
        externality_mode="legacy_reward", externality_price=0.0, overtaking_weight=0.15,
    )["learning"]
    learning.update(
        sdsrl_tail_tau_s=0.120, sdsrl_overtaking_gate="prev_utility",
        edge_recent_hops=8, certified_hop_feasibility_mask=True,
        replay_retention_mode="unbiased_equal_prob", replay_strata=4,
        replay_insert_stride=1, replay_stratum_eviction="reservoir", train_every=4,
        replay_capacity_per_agent=32,
    )
    learning["model"]["edge_horizon_features"] = True
    raw["learning"] = learning
    trainer = PyTorchDDQNTrainer(raw, device="cpu")
    cells = ((0.0, 0.0), (0.0, 180.0))
    trace = [(0.2 + n * 0.01, 0, 1, 12000, 7) for n in range(10)]
    previous = None
    saw_predecessor = False
    for regime in range(4):
        sim = create_simulation(raw, cells, trace)
        sim.set_episode_metadata(regime, regime, regime * raw["duration_s"])
        if previous is not None:
            sim.adopt_replay_from(previous)
        sim.sync_weights(trainer.export_flat_weights())
        while not sim.done():
            for agent in sim.run_until_train_ready():
                batch = sim.sample_replay(agent, trainer.batch_size)
                for key in ("next_prev_delta_s", "next_edge_ext_costs"):
                    exact = batch[key + "_f64"]
                    assert exact.dtype == np.float64 and not exact.flags.writeable
                    np.testing.assert_array_equal(batch[key], exact.astype(np.float32))
                saw_predecessor |= bool(batch["next_has_prev"].any())
                chosen = trainer.distributional_selector_actions(batch)
                live = ~batch["dones"].astype(bool)
                assert batch["next_legal"][live, chosen[live]].all()
                assert np.all(chosen[~live] == -1)
                assert math.isfinite(trainer.train_step_metrics(batch)["loss"])
                sim.sync_weights(trainer.export_flat_weights())
        assert_conservation(sim.finalize(), trace)
        previous = sim
    assert saw_predecessor and sorted(batch["regime_id"]) == [0, 1, 2, 3]
    assert trainer.train_counts[0] == trainer.target_update_counts[0] > 0
    assert trainer._checkpoint_options()["sdsrl_overtaking_gate"] == "prev_utility"
    checkpoint = tmp_path / "cpbt.pt"
    trainer.save_checkpoint(checkpoint)
    restored = PyTorchDDQNTrainer(raw, device="cpu")
    restored.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(restored.export_flat_weights(), trainer.export_flat_weights())


def test_distributional_context_absent_when_unneeded():
    from leo_fast.runner import TrainingRunner
    from test_v2_baselines_scenarios import ring_config

    torch.set_num_threads(1)
    raw = ring_config("learned")
    raw["learning"] = {
        "mode": "train",
        "reward": {"kind": "delivery_prob"},
        "replay_capacity_per_agent": 64,
        "batch_size": 4,
        "train_every": 1,
        "epsilon_start": 0.0,
        "epsilon_end": 0.0,
        "sdsrl_overtaking_weight": 0.0,
        "externality_mode": "legacy_reward",
        "externality_price_per_s": 0.0,
        "model": {
            "observation": "edge_tree",
            "scope": "shared",
            "hidden1": 8,
            "hidden2": 4,
            "edge_two_hop": True,
            "edge_distributional_bins": 16,
        },
    }
    raw["control"]["vis_k"] = 2
    cells = ((0.0, 0.0), (0.0, 180.0))
    trace = [(0.2 + n * 0.003, 0, 1, 12000, n % 4) for n in range(16)]
    runner = TrainingRunner(raw, cells, trace, device="cpu")
    simulation = runner.simulation
    simulation.sync_weights(runner.trainer.export_flat_weights())
    assert simulation.run_until_train_ready()
    batch = simulation.sample_replay(0, 4)
    for key in (
        "next_has_prev",
        "next_prev_action",
        "next_prev_delta_s",
        "next_prev_pmf",
        "next_edge_ext_costs",
    ):
        assert key not in batch
    metrics = runner.trainer.train_step_metrics(batch)
    assert math.isfinite(metrics["loss"])


# ---------------------------------------------------------------------------
# (e) Config validation and legacy recipe identity
# ---------------------------------------------------------------------------
def test_distributional_config_validation():
    valid = _distributional_raw()
    normalized = config.validate_config(valid)
    assert normalized["learning"]["model"]["edge_distributional_bins"] == 16
    assert normalized["learning"]["sdsrl_overtaking_weight"] == 0.5

    bad = _distributional_raw()
    bad["learning"]["model"]["edge_distributional_bins"] = 8
    with pytest.raises(config.ConfigError, match="edge_distributional_bins"):
        config.validate_config(bad)
    bad["learning"]["model"]["edge_distributional_bins"] = True
    with pytest.raises(config.ConfigError, match="edge_distributional_bins"):
        config.validate_config(bad)

    non_edge = config.validate_config({})
    non_edge_learning = {
        "mode": "train",
        "reward": {"kind": "delivery_prob"},
        "model": {"observation": "flat_mean", "edge_distributional_bins": 16},
    }
    with pytest.raises(config.ConfigError, match="edge_tree"):
        config.validate_config({"routing": "learned", "learning": non_edge_learning})
    assert non_edge

    reward_bad = _distributional_raw()
    reward_bad["learning"]["reward"] = {"kind": "queue"}
    with pytest.raises(config.ConfigError, match="delivery_prob"):
        config.validate_config(reward_bad)

    alpha_bad = _distributional_raw()
    alpha_bad["learning"]["model"]["edge_kl_alpha"] = 0.1
    with pytest.raises(config.ConfigError, match="edge_kl_alpha"):
        config.validate_config(alpha_bad)

    primal = _distributional_raw()
    primal["routing"] = "primal_cvar"
    primal["learning"]["model"]["policy_mode"] = "stochastic_logits"
    with pytest.raises(config.ConfigError, match="PrimalCVaRTrainer"):
        config.validate_config(primal)

    for key, value in (
        ("sdsrl_utility_kind", "unknown"),
        ("sdsrl_overtaking_gate", "unknown"),
        ("sdsrl_deadline_s", -0.1),
        ("sdsrl_tail_tau_s", 0.0),
        ("sdsrl_tail_lambda", -0.1),
        ("sdsrl_cvar_alpha", 0.0),
        ("sdsrl_overtaking_weight", -0.1),
    ):
        raw = _distributional_raw()
        raw["learning"][key] = value
        with pytest.raises(config.ConfigError, match=key):
            config.validate_config(raw)


def test_legacy_config_and_recipe_hash_bit_identity():
    from leo_fast import experiment_runner as er
    from leo_fast.tests.test_episode_cases_replay import _plan

    defaults = config.validate_config({})
    assert "edge_distributional_bins" not in defaults["learning"]["model"]
    for key in (
        "sdsrl_utility_kind",
        "sdsrl_overtaking_gate",
        "sdsrl_deadline_s",
        "sdsrl_tail_tau_s",
        "sdsrl_tail_lambda",
        "sdsrl_cvar_alpha",
        "sdsrl_overtaking_weight",
    ):
        assert key not in defaults["learning"]
    assert hashlib.sha256(
        json.dumps(defaults, sort_keys=True).encode()
    ).hexdigest() == (
        "65a223408375646aab7cc7427cef438d28ef37d1d210774e4fab41772596f6dc"
    )
    with_defaults = config.validate_config({
        "learning": {
            "sdsrl_utility_kind": "deadline_hinge",
            "sdsrl_deadline_s": 0.120,
            "sdsrl_tail_tau_s": 0.150,
            "sdsrl_tail_lambda": 1.0,
            "sdsrl_cvar_alpha": 0.01,
            "sdsrl_overtaking_weight": 0.0,
            "sdsrl_overtaking_gate": "none",
            "model": {"edge_distributional_bins": 0},
        }
    })
    assert with_defaults == defaults

    plan = _plan(max_episodes=3)
    plan["source_commit"] = "e0fff50e2d782967cd05e3eb5ba3035d004495a2"

    def recipe():
        parsed = er.parse_plan(plan)
        return er._recipe_id(parsed, parsed.jobs[0], "a" * 64)

    baseline = "e28b1f4b4b021481fb37b4bc8a516daf4e6287accbd0eab077fb94823de8cc60"
    assert recipe() == baseline
    learning_override = plan["jobs"][0]["config_overrides"]["learning"]
    learning_override.update(
        sdsrl_utility_kind="deadline_hinge",
        sdsrl_deadline_s=0.120,
        sdsrl_tail_tau_s=0.150,
        sdsrl_tail_lambda=1.0,
        sdsrl_cvar_alpha=0.01,
        sdsrl_overtaking_weight=0.0,
        sdsrl_overtaking_gate="none",
        polyak_tau=0.005,
        externality_mode="legacy_reward",
        replay_stratum_eviction="reservoir",
    )
    learning_override["model"]["edge_distributional_bins"] = 0
    assert recipe() == baseline
    parsed = er.parse_plan(plan)
    job = parsed.jobs[0]
    identity = er._identity_payload(
        plan=parsed, job=job, source_provenance={}, config=defaults, execution_semantics={},
        material=dict.fromkeys(("cells", "arrivals", "outages", "ephemeris", "topology", "flow_classes"), []),
    )
    assert identity["job"] == er._recipe_payload(parsed, job, "a" * 64)["job"]
    assert "polyak_tau" in job.as_mapping()["config_overrides"]["learning"]
    learning_override["sdsrl_overtaking_weight"] = 0.5
    assert recipe() != baseline
    assert recipe() == "89ae7f4b2dac6a5b15d5b63cd0e54766c92cc43677d784394efa7948b84771a6"
    ungated = recipe()
    learning_override["sdsrl_overtaking_gate"] = "prev_utility"
    assert recipe() != ungated
