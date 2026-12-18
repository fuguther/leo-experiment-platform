"""CPU checks for sibling competition, gated KL and the native flat ABI."""
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest
import torch

from leo_fast.models import EdgeTreeQNetwork, edge_policy_actions
from leo_fast.trainer import PyTorchDDQNTrainer, _kl_soft_value
from test_edge_tree import edge_config


def test_legacy_mean_and_disabled_gate():
    args = dict(hidden1=8, hidden2=4, two_hop=True, seed=7)
    old = EdgeTreeQNetwork(**args, sibling_context=True)
    new = EdgeTreeQNetwork(**args, edge_sibling_mode="mean", edge_prior_gating=False)
    x = torch.ones(3, old.input_width, device="cpu")
    assert torch.equal(old.flat_tensor(), new.flat_tensor())
    assert torch.equal(old(x), new(x))


def test_best_excludes_self_and_invalid_edges():
    net = EdgeTreeQNetwork(1, 1, two_hop=False, edge_sibling_mode="best",
                           edge_prior_gating=True)
    assert net.use_slack_and_slope and net.row_width == 40
    assert net.gate.bias.item() == 2.0
    with torch.no_grad():
        net.parent2.weight.copy_(torch.tensor([[0., 1.]]))
        net.parent2.bias.fill_(5.)
        net.score.weight.fill_(1.)
        net.score.bias.zero_()
        net.gate.weight.fill_(-1.)
    h = torch.tensor([[[3.], [1.], [99.], [2.]]]).expand(3, -1, -1)
    mask = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    expected = torch.tensor([[0., 6., 3., 0., 4.], [0., 5., 0., 0., 0.], [0.] * 5])
    assert torch.equal(net.score_edges(h, mask), expected)
    torch.testing.assert_close(net.prior_gate(h, mask), torch.tensor([-1., -1., 2.]).sigmoid())


def test_gated_policy_and_soft_backup():
    rows = np.zeros((2, 4, 36), dtype=np.float32)
    rows[:, :2, 0] = 1
    rows[:, 0, 2] = 1
    legal = np.array([[False, True, True, False, False]] * 2)
    q = np.array([[0., 0., .2, 0., 0.]] * 2, dtype=np.float32)
    actions = edge_policy_actions(q, rows, legal, alpha=.2, floor=.05, terminal=None,
                                  gate=np.array([.1, .9]))
    np.testing.assert_array_equal(actions, [2, 1])
    prior = torch.tensor([[1., .75, .25, 1., 1.]] * 2).log()
    alpha = torch.tensor([.02, .18])
    values = _kl_soft_value(torch.tensor(q), prior, torch.tensor(legal),
                            torch.zeros(2, dtype=torch.bool), alpha)
    torch.testing.assert_close(values, alpha * (.75 + .25 * (.2 / alpha).exp()).log())


@pytest.mark.parametrize("mode", ["none", "best"])
def test_gate_training_and_frozen_roundtrip(mode, tmp_path):
    config = edge_config(auxiliary=0.)
    config["learning"]["model"].update(edge_sibling_mode=mode, edge_prior_gating=True)
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    net = trainer._online[0]
    states = np.ones((8, net.input_width), dtype=np.float32)
    prior = np.log(np.array([[1., .75, .25, 1., 1.]] * 8, dtype=np.float32))
    batch = dict(states=states, next_states=states, actions=np.ones(8, dtype=int),
                 rewards=np.full(8, 2.), dones=np.zeros(8, dtype=bool),
                 next_legal=prior < 0, log_prior=prior, next_log_prior=prior)
    metrics = trainer.train_step_metrics(batch)
    assert 0 < metrics["mean_prior_gate"] < 1
    assert net.gate.bias.item() != 2.
    path = tmp_path / "gated.pt"
    trainer.save_checkpoint(path)
    config["learning"]["mode"] = "frozen"
    frozen = PyTorchDDQNTrainer(config, device="cpu")
    frozen.load_checkpoint(path)
    np.testing.assert_array_equal(frozen.export_flat_weights(), trainer.export_flat_weights())
    np.testing.assert_array_equal(frozen.greedy_actions(states, prior < 0),
                                  trainer.greedy_actions(states, prior < 0))


@pytest.mark.parametrize("mode", ["none", "mean", "best", "phys"])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_native_q_equivalence(mode, gated, legacy):
    net = EdgeTreeQNetwork(16, 12, two_hop=True, edge_sibling_mode=mode,
                           sibling_context=legacy, edge_prior_gating=gated, seed=9)
    rows = torch.randn(24, 4, net.row_width, generator=torch.Generator(device="cpu").manual_seed(17))
    rows[..., 0] = (rows[..., 0] > 0).float()
    rows[..., net.parent_features:-1:7] = (rows[..., net.parent_features:-1:7] > 0).float()
    expected = net(rows.flatten(1)).detach().numpy()
    perm = [3, 0, 2, 1]
    actual = net(rows[:, perm].flatten(1)).detach().numpy()
    np.testing.assert_allclose(actual, expected[:, [0, 4, 1, 3, 2]], atol=1e-5, rtol=0)
    probe = Path(os.environ.get("LEO_INFERENCE_PROBE", "out/cpp20-release/inference_probe"))
    flags = 1 | {"none": 0, "mean": 4, "best": 10, "phys": 34}[mode] | (16 if gated else 0)
    if legacy:
        flags |= 4
    payload = (struct.pack("<5I", len(rows), 16, 12, flags, 1)
               + net.flat_tensor().detach().numpy().astype("<f4").tobytes()
               + rows.numpy().astype("<f4").tobytes())
    result = subprocess.run([str(probe.resolve().with_name("edge_probe"))], input=payload,
                            check=True, capture_output=True, timeout=20)
    scores = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 5 + int(gated))
    if gated:
        gate = net.prior_gate(*net.encode(rows.flatten(1))).detach().numpy()
        np.testing.assert_allclose(scores[:, 5], gate, atol=1e-5, rtol=0)
    np.testing.assert_allclose(scores[:, :5], expected, atol=1e-5, rtol=0)


def test_dead_end_cost_policy_and_replay():
    config = edge_config(auxiliary=0.)
    config.update(dead_end_crankback_ttl_s=0.4)
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    states = np.ones((8, 144), dtype=np.float32)
    prior = np.log(np.array([[1., .5, .5, 1., 1.]] * 8, dtype=np.float32))
    legal = prior < 0
    q = np.zeros_like(prior)
    q[:, 1] = .3
    costs = np.zeros((8, 4), dtype=np.float32)
    costs[:, 0] = 1
    actions = edge_policy_actions(q, states, legal, alpha=.2, floor=.05,
                                  terminal=None, dead_end_scores=costs)
    assert (actions == 2).all()
    prior[:, 1] -= 3.
    batch = dict(states=states, next_states=states, actions=np.ones(8, dtype=int),
                 rewards=np.full(8, 2.), dones=np.zeros(8, dtype=bool),
                 next_legal=legal, log_prior=prior, next_log_prior=prior)
    assert np.isfinite(trainer.train_step_metrics(batch)["loss"])


def test_best_sibling_survives_empty_orbital_delays_on_brick_3isl():
    """Regression: kernel.cpp must guard delays.empty() when edge_sibling_mode=best."""
    import copy
    from leo_fast.config import load_config
    from leo_fast.runner import create_simulation, train_until_done
    from leo_fast.scenarios import build_scenario

    bundle = build_scenario(
        "S5_reconfig_3isl",
        scale="tier1_66",
        seed=7,
        requested_arm="brick_3isl",
        duration_s=0.4,
        warmup_s=0.1,
        load_mbps=200.0,
    )
    cfg = copy.deepcopy(bundle.config)
    cfg.update(routing="learned", granularity="packet")
    cfg["learning"] = {
        "mode": "train",
        "batch_size": 16,
        "train_every": 64,
        "replay_capacity_per_agent": 1024,
        "edge_outage_aware_reward": True,
        "edge_clean_reward": True,
        "model": {
            "observation": "edge_tree",
            "scope": "shared",
            "hidden1": 16,
            "hidden2": 8,
            "edge_two_hop": True,
            "edge_use_slack_and_slope": True,
            "edge_sibling_mode": "best",
            "edge_prior_gating": True,
            "edge_kl_alpha": 0.1,
        },
    }
    bound = load_config(cfg, bind=True)
    sim = create_simulation(
        bound,
        list(bundle.cells),
        [r.as_mapping() for r in bundle.arrivals],
        [r.as_mapping() for r in bundle.outages],
        ephemeris=bundle.ephemeris,
        topology=bundle.topology,
    )
    trainer = PyTorchDDQNTrainer(bound, device="cpu")
    summary = train_until_done(sim, trainer)
    assert summary["events"] > 0
    assert summary["ledger"]["emitted_packets"] > 0


def test_phys_mode_compact_and_dead_end_flowlet_break():
    """Verify phys mode uses 40-wide (delta_tau, delta_q) without 2*hidden1 sibling concat,
    and dead-end crankback runs cleanly under flowlet evaluation on regional damage."""
    import copy
    from leo_fast.config import load_config
    from leo_fast.runner import create_simulation, train_until_done
    from leo_fast.scenarios import build_scenario

    net_phys = EdgeTreeQNetwork(16, 12, two_hop=True, edge_sibling_mode="phys", seed=5)
    net_best = EdgeTreeQNetwork(16, 12, two_hop=True, edge_sibling_mode="best", seed=5)
    assert net_phys.row_width == net_best.row_width == 40
    assert net_phys.parent2.in_features == 16
    assert net_best.parent2.in_features == 32

    bundle = build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=11,
        requested_arm="regional_damage",
        duration_s=0.6,
        warmup_s=0.1,
        load_mbps=200.0,
    )
    cfg = copy.deepcopy(bundle.config)
    cfg.update(
        routing="learned",
        granularity="packet",
        dead_end_crankback_ttl_s=0.4,
        dead_end_prior_penalty=15.0,
    )
    cfg["learning"] = {
        "mode": "train",
        "batch_size": 16,
        "train_every": 64,
        "replay_capacity_per_agent": 1024,
        "edge_outage_aware_reward": True,
        "edge_clean_reward": True,
        "model": {
            "observation": "edge_tree",
            "scope": "shared",
            "hidden1": 16,
            "hidden2": 8,
            "edge_two_hop": True,
            "edge_use_slack_and_slope": True,
            "edge_sibling_mode": "phys",
            "edge_kl_alpha": 0.1,
        },
    }
    bound = load_config(cfg, bind=True)
    sim = create_simulation(
        bound,
        list(bundle.cells),
        [r.as_mapping() for r in bundle.arrivals],
        [r.as_mapping() for r in bundle.outages],
        ephemeris=bundle.ephemeris,
        topology=bundle.topology,
    )
    trainer = PyTorchDDQNTrainer(bound, device="cpu")
    train_summary = train_until_done(sim, trainer)
    assert train_summary["ledger"]["emitted_packets"] > 0

    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["granularity"] = "flowlet"
    eval_cfg["learning"]["mode"] = "frozen"
    eval_bound = load_config(eval_cfg, bind=True)
    eval_sim = create_simulation(
        eval_bound,
        list(bundle.cells),
        [r.as_mapping() for r in bundle.arrivals],
        [r.as_mapping() for r in bundle.outages],
        ephemeris=bundle.ephemeris,
        topology=bundle.topology,
    )
    eval_sim.sync_weights(trainer.export_flat_weights()[0])
    eval_sim.run_until(eval_bound.normalized["duration_s"])
    eval_summary = eval_sim.finalize()
    assert eval_summary["ledger"]["emitted_packets"] > 0
    assert eval_summary["rl_actual_inferences"] > 0
