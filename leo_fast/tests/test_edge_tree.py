"""Edge-tree routing, replay, probability support, and native weight ABI."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from leo_fast.config import ConfigError, validate_config

from test_v2_baselines_scenarios import CELLS, ring_config


def edge_config(*, two_hop=True, alpha=0.2, auxiliary=0.05):
    config = ring_config("learned")
    config["control"]["vis_k"] = 2
    config["learning"] = {
        "mode": "train",
        "replay_capacity_per_agent": 128,
        "batch_size": 8,
        "train_every": 64,
        "edge_aux_weight": auxiliary,
        "model": {
            "observation": "edge_tree",
            "hidden1": 16,
            "hidden2": 12,
            "edge_two_hop": two_hop,
            "edge_kl_alpha": alpha,
        },
    }
    return config


def test_edge_tree_rejects_training_shortcuts():
    config = edge_config()
    config["routing"] = "hybrid_table_dql"
    with pytest.raises(ConfigError, match="routing=learned"):
        validate_config(config)
    config["routing"] = "learned"
    config["granularity"] = "flowlet"
    with pytest.raises(ConfigError, match="packet decisions"):
        validate_config(config)


@pytest.mark.parametrize("two_hop", [False, True])
def test_edge_tree_native_forward_and_permutations(two_hop):
    import torch
    from leo_fast.models import EdgeTreeQNetwork, EDGE_ROW_WIDTH

    generator = torch.Generator().manual_seed(39)
    rows = torch.randn((96, 4, EDGE_ROW_WIDTH), generator=generator) * 0.35
    rows[..., [0, 14, 21, 28]] = (rows[..., [0, 14, 21, 28]] > 0).float()
    model = EdgeTreeQNetwork(16, 12, two_hop=two_hop, seed=62)
    flat = model.flat_tensor().detach().numpy().astype("<f4", copy=False)
    expected = model(rows.flatten(1)).detach().numpy()
    probe = Path(os.environ.get("LEO_INFERENCE_PROBE", "out/cpp20-release/inference_probe"))
    blocks = []
    for permutation in permutations(range(4)):
        permuted = rows[:, permutation].clone()
        # Permute siblings independently of the order of parents.
        children = permuted[..., 14:35].clone().reshape(-1, 4, 3, 7)
        permuted[..., 14:35] = children[:, :, [2, 0, 1]].flatten(2)
        actual = model(permuted.flatten(1)).detach().numpy()
        np.testing.assert_array_equal(actual, expected[:, (0, *(a + 1 for a in permutation))])
        blocks.append(permuted.flatten(1).numpy())
    samples = np.concatenate([rows.flatten(1).numpy(), *blocks]).astype("<f4", copy=False)
    payload = struct.pack("<9I", 3, 0, 1, len(samples), 16, 12, 32, 4,
                          2 if two_hop else 1) + flat.tobytes() + samples.tobytes()
    result = subprocess.run([str(probe.resolve())], input=payload,
                            check=True, capture_output=True, timeout=20)
    scores = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 5)
    np.testing.assert_allclose(scores[:len(rows)], expected, rtol=0, atol=1e-6)
    for permutation, native in zip(permutations(range(4)), np.split(scores[len(rows):], 24), strict=True):
        np.testing.assert_array_equal(native, scores[:len(rows), (0, *(a + 1 for a in permutation))])


def test_edge_tree_soft_value_and_floor():
    import torch
    from leo_fast.trainer import _kl_soft_value

    log_prior = torch.tensor([[1.0, 0.975, 0.025, 1.0, 1.0], [1.0] * 5]).log()
    q = torch.tensor([[0.0, 0.0, 3.0, 1e3, 1e3], [0.0] * 5])
    legal = torch.tensor([[False, True, True, False, False], [False] * 5])
    dones = torch.tensor([False, True])
    value = _kl_soft_value(q, log_prior, legal, dones, 0.2)
    expected = 0.2 * np.logaddexp(np.log(0.975), np.log(0.025) + 15)
    np.testing.assert_allclose(value.numpy(), [expected, 0], rtol=0, atol=1e-6)
    assert value[0] > 2.0


@pytest.mark.parametrize(("two_hop", "alpha", "auxiliary"), [
    (False, 0.0, 0.0), (True, 0.0, 0.0),
    (True, 0.2, 0.0), (True, 0.2, 0.05),
])
def test_edge_tree_native_replay_and_deployment(tmp_path, two_hop, alpha, auxiliary):
    import torch
    from leo_fast.runner import TrainingRunner
    from leo_fast.trainer import PyTorchDDQNTrainer

    config = edge_config(two_hop=two_hop, alpha=alpha, auxiliary=auxiliary)
    torch.set_num_threads(1)
    trace = [(0.2 + n * 0.003, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(32)]
    run = TrainingRunner(config, CELLS, trace, device=os.environ.get("LEO_GATE_V3_DEVICE", "cpu"))
    run.simulation.sync_weights(run.trainer.export_flat_weights())
    # Stop at the first training boundary. It is still backed by native replay.
    assert 0 in run.simulation.run_until_train_ready()
    batch = {key: value.copy() if isinstance(value, np.ndarray) else value
             for key, value in run.simulation.sample_replay(0, 8).items()}
    assert batch["states"].shape == (8, 144)
    assert np.all(batch["actions"] > 0)
    assert not batch["next_legal"][:, 0].any()
    assert ("log_prior" in batch) == (alpha > 0)
    assert ("edge_queue_targets" in batch) == (auxiliary > 0)
    if alpha > 0:
        mask = batch["next_legal"].astype(bool)
        minimum = 0.05 / np.maximum(1, mask.sum(axis=1))
        assert ((np.exp(batch["next_log_prior"]) + 1e-7 >= minimum[:, None]) | ~mask).all()
    metrics = run.trainer.train_step_metrics(batch)
    assert np.isfinite(metrics["loss"])
    checkpoint = tmp_path / "edge.pt"
    run.trainer.save_checkpoint(checkpoint)
    resumed = PyTorchDDQNTrainer(config)
    resumed.load_checkpoint(checkpoint)
    if auxiliary > 0:
        probe = resumed.edge_queue_probe(batch)
        assert probe["edge_rows"] > 0
        assert all(probe[key] is None or np.isfinite(probe[key])
                   for key in ("minimum_queue_r2", "maximum_queue_r2"))
        for trained, restored in zip(run.trainer._online[0].auxiliary.parameters(),
                                     resumed._online[0].auxiliary.parameters(), strict=True):
            torch.testing.assert_close(trained.cpu(), restored.cpu(), rtol=0, atol=0)
    frozen = deepcopy(config)
    frozen.update(granularity="flowlet", flowlet_congestion_break_ratio=0.75)
    frozen["learning"]["mode"] = "frozen"
    deployed = PyTorchDDQNTrainer(frozen)
    deployed.load_checkpoint(checkpoint)
    assert deployed._online[0].auxiliary is None
    weights = deployed.export_flat_weights()
    np.testing.assert_array_equal(weights, run.trainer.export_flat_weights())
    if alpha > 0:
        from leo_fast.runner import create_simulation

        frozen["learning"]["edge_kl_diagnostics"] = True
        simulation = create_simulation(frozen, CELLS, trace)
        simulation.sync_weights(weights)
        simulation.run_until(frozen["duration_s"])
        summary = simulation.finalize()
        assert summary["transitions"] == summary["training_batches"] == 0
        kl = summary["edge_kl"]
        assert sum(kl["counts"]) == kl["count"] == summary["rl_actual_inferences"]
        assert 0 <= kl["mean"] <= np.log(4 / 0.05)


@pytest.mark.parametrize("mode", ["train", "frozen"])
def test_edge_tree_forced_deliver_without_model_inference(mode):
    from leo_fast.runner import create_simulation

    config = edge_config(two_hop=False, alpha=0.0, auxiliary=0.0)
    config["learning"]["mode"] = mode
    if mode == "frozen":
        config["granularity"] = "flowlet"
    sim = create_simulation(config, [(0.0, 0.0), (0.01, 0.01)], [(0.05, 0, 1, 800, 0)])
    # No native weights have been initialized. An inference call would fail.
    sim.run_until(config["duration_s"])
    result = sim.finalize()
    assert result["ledger"]["packets"][0] == 1
    assert result["transitions"] == result["rl_actual_inferences"] == 0


def test_edge_tree_python_policy_uses_prior_and_forces_deliver():
    from leo_fast.models import edge_policy_actions

    rows = np.zeros((3, 4, 36), dtype=np.float32)
    rows[:, :2, 0] = 1
    rows[:, 0, -1] = 1.0  # Longer orbital suffix despite a higher learned Q.
    q = np.array([[0, 0.1, 0, 0, 0]] * 3, dtype=np.float32)
    masks = [[0, 1, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]]
    result = edge_policy_actions(q, rows, masks, alpha=0.2, floor=0.05,
                                 terminal=[False, False, True])
    np.testing.assert_array_equal(result, [2, 0, -1])


@pytest.mark.parametrize(("extended", "sibling"), [
    (True, False), (False, True), (True, True),
])
def test_edge_extended_sibling_native_matches_torch(extended, sibling):
    import torch
    from leo_fast.models import EDGE_ROW_WIDTH, EDGE_EXTENDED_ROW_WIDTH, EdgeTreeQNetwork

    generator = torch.Generator().manual_seed(73)
    row_width = EDGE_EXTENDED_ROW_WIDTH if extended else EDGE_ROW_WIDTH
    parent_features = 16 if extended else 14
    rows = torch.randn((24, 4, row_width), generator=generator) * 0.3
    rows[..., 0] = (rows[..., 0] > 0).float()
    rows[..., parent_features] = (rows[..., parent_features] > 0).float()
    model = EdgeTreeQNetwork(
        16, 12, two_hop=True, seed=62,
        use_slack_and_slope=extended, sibling_context=sibling,
    )
    flat = model.flat_tensor().detach().numpy().astype("<f4", copy=False)
    expected = model(rows.flatten(1)).detach().numpy()

    permutation = [3, 0, 2, 1]
    permuted = rows[:, permutation].clone()
    actual = model(permuted.flatten(1)).detach().numpy()
    np.testing.assert_allclose(
        actual, expected[:, [0, *(value + 1 for value in permutation)]],
        rtol=0, atol=1e-5,
    )

    probe = Path(os.environ.get(
        "LEO_INFERENCE_PROBE", "out/cpp20-release/inference_probe"
    )).parent / "edge_probe"
    flags = 1 | (2 if extended else 0) | (4 if sibling else 0)
    payload = (
        struct.pack("<5I", len(rows), 16, 12, flags, 1)
        + flat.tobytes()
        + rows.flatten(1).numpy().astype("<f4", copy=False).tobytes()
    )
    result = subprocess.run(
        [str(probe.resolve())], input=payload, check=True,
        capture_output=True, timeout=20,
    )
    scores = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 5)
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-5)


def test_edge_tree_config_accepts_new_modules():
    config = edge_config(two_hop=True, alpha=0.2, auxiliary=0.05)
    config["learning"]["model"].update(
        edge_use_slack_and_slope=True, edge_sibling_context=True,
    )
    config["learning"]["edge_outage_aware_reward"] = True
    config["control"].update(enable_ddv=True, ddv_beta_q=2.0)
    config["tabu_history_len"] = 4
    config["flowlet_asymmetric_hysteresis"] = True
    normalized = validate_config(config)
    assert normalized["control"]["enable_ddv"] is True
    assert normalized["learning"]["edge_outage_aware_reward"] is True
    assert normalized["learning"]["model"]["edge_sibling_context"] is True
    assert normalized["tabu_history_len"] == 4


def test_domain_curriculum_varies_damage_and_covers_control_endpoints():
    from leo_fast.design import _domain_cases
    pairs = [["new-york","london"],["chicago","paris"]]
    cases = _domain_cases(pairs)
    assert {c["config_overrides"]["control"]["interval_s"] for c in cases} == {0.05, 0.25, 0.5, 1.0}
    assert len({c["overrides"]["region_lat_deg"] for c in cases if c["name"].startswith("damage_")}) == 3
    assert all(c["overrides"]["corridor_pairs"] == pairs for c in cases)


def test_diagnostic_edge_features_and_audit():
    from leo_fast.runner import create_simulation, TrainingRunner

    config = edge_config()
    config["learning"].update(edge_recent_hops=8, edge_pbrs_weight=0.2, edge_delta_q=True)
    bad = deepcopy(config)
    bad["learning"]["edge_recent_hops"] = 9
    with pytest.raises(ConfigError, match="edge_recent_hops"):
        validate_config(bad)
    trace = [(0.2 + n * 0.003, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(32)]
    runner = TrainingRunner(config, CELLS, trace, device="cpu")
    weights = runner.trainer.export_flat_weights()
    runner.simulation.sync_weights(weights)
    assert 0 in runner.simulation.run_until_train_ready()
    replay = runner.simulation.sample_replay(0, 8)
    assert np.isfinite(replay["rewards"]).all()
    markers = replay["states"].reshape(-1, 4, 36)[..., 0]
    assert ((markers == 0) | ((markers >= .5) & (markers <= 1.5))).all()
    config["learning"].update(mode="frozen", edge_kl_diagnostics=True)
    sim = create_simulation(config, CELLS, trace)
    sim.sync_weights(weights)
    sim.run_until(config["duration_s"])
    summary = sim.finalize()
    stats = summary["edge_audit"]
    assert stats["decisions"] == summary["rl_actual_inferences"] > 0
    assert stats["actions"] >= stats["decisions"]
    assert 0 <= stats["agreement"] <= 1
    assert all(np.isfinite(v) for v in stats.values())
    assert sum(summary["ledger"]["packets"]) == len(trace)


def test_source_and_distance_steady_cohorts():
    from leo_fast.runner import create_simulation

    cfg = ring_config("shortest_delay")
    cfg.update(warmup_s=0.1)
    trace = [(0.01, 0, 1, 800, 0), (0.15, 1, 0, 800, 1), (0.2, 0, 1, 800, 0)]
    sim = create_simulation(cfg, CELLS, trace)
    sim.run_until(cfg["duration_s"])
    summary = sim.finalize()
    assert summary["steady_source"]["emitted"] == [1, 1]
    assert summary["steady_source"]["reached_satellite"] == [1, 1]
    dist = summary["steady_distance"]
    assert dist["emitted"] == [0, 2]
    assert dist["p99_delay_s"][0] is None
    assert sum(dist["delivered"]) == summary["steady_delivery_rate"] * 2


def test_singleton_ecmp_requires_explicit_packet_compute_wall():
    from leo_fast.runner import create_simulation

    cfg = ring_config("flowlet_ecmp")
    cfg.update(granularity="packet", proc_delay_s=0.00025)
    with pytest.raises(ConfigError, match="flowlet_ecmp"):
        validate_config(cfg)
    cfg.update(flowlet_gap_s=0.)
    trace = [(0.2 + n * .003, 0, 1, 12000, 0) for n in range(12)]
    sim = create_simulation(cfg, CELLS, trace)
    sim.run_until(cfg["duration_s"])
    summary = sim.finalize()
    assert summary["flowlet_reuses"] == 0
    assert summary["decisions"] >= len(trace)
    assert sum(summary["ledger"]["packets"]) == len(trace)


def test_module_activity_on_frozen_flowlets():
    from leo_fast.runner import create_simulation
    from leo_fast.trainer import PyTorchDDQNTrainer
    config = edge_config()
    config.update(granularity="flowlet", flowlet_gap_s=.02, tabu_history_len=4,
                  flowlet_asymmetric_hysteresis=True)
    config["control"].update(enabled=True, enable_ddv=True)
    config["learning"]["model"]["edge_use_slack_and_slope"] = True
    config["learning"]["mode"] = "frozen"
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    trace = [(0.2 + n * 0.003, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(32)]
    sim = create_simulation(config, CELLS, trace)
    sim.sync_weights(trainer.export_flat_weights())
    sim.run_until(config["duration_s"])
    activity = sim.finalize()["module_activity"]
    for field in ("tabu_history_pushes", "extended_observations", "ddv_edge_potential_reads",
                  "asymmetric_hysteresis_checks"):
        assert activity[field] > 0, activity


def test_extended_edge_tree_training_with_ddv_clean_reward_and_aux():
    from leo_fast.runner import TrainingRunner
    config = edge_config()
    config.update(tabu_history_len=4)
    config["control"].update(enabled=True, enable_ddv=True)
    config["learning"].update(
        mode="train",
        batch_size=4,
        train_every=4,
        edge_aux_weight=0.05,
        edge_switch_penalty=0.02,
        edge_outage_aware_reward=True,
        edge_clean_reward=True,
        edge_mask_broken_prev_action=True,
        target_update_interval=2,
        grad_clip_norm=5.0,
    )
    config["learning"]["model"].update(
        edge_use_slack_and_slope=True,
        edge_sibling_context=True,
    )
    trace = [(0.2 + n * 0.01, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(40)]
    runner = TrainingRunner(config, CELLS, trace, device="cpu")
    summary = runner.run(batch_size=4)
    assert sum(summary["ledger"]["packets"]) == len(trace)
    assert summary["training_batches"] > 0


def test_alhfc_survives_proc_delay_and_outage():
    from leo_fast.runner import create_simulation
    from leo_fast.trainer import PyTorchDDQNTrainer
    config = edge_config()
    config.update(
        granularity="flowlet",
        flowlet_gap_s=0.02,
        flowlet_congestion_break_ratio=0.75,
        flowlet_asymmetric_hysteresis=True,
        proc_delay_s=0.00025,
        tabu_history_len=4,
    )
    config["control"].update(enabled=True, interval_s=0.01, enable_ddv=True)
    config["learning"]["mode"] = "frozen"
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    trace = [(0.2 + n * 0.001, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(48)]
    sim = create_simulation(config, CELLS, trace)
    sim.sync_weights(trainer.export_flat_weights())
    sim.run_until(config["duration_s"])
    summary = sim.finalize()
    assert sum(summary["ledger"]["packets"]) == len(trace)
    assert summary["module_activity"]["asymmetric_hysteresis_checks"] > 0


def test_flat_edge_slots_strong_mlp_training_and_excess_delay_reward():
    from leo_fast.runner import TrainingRunner
    config = ring_config("learned")
    config["control"].update(enabled=True, vis_k=2, interval_s=0.05)
    config["learning"] = dict(
        mode="train",
        batch_size=4,
        train_every=4,
        cost_norm_s=0.05,
        target_update_interval=2,
        grad_clip_norm=5.0,
        reward={"kind": "excess_delay"},
        model={
            "observation": "flat_edge_slots",
            "scope": "shared",
            "hidden1": 32,
            "hidden2": 16,
            "policy_mode": "q_greedy",
        },
    )
    trace = [(0.2 + n * 0.01, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(40)]
    runner = TrainingRunner(config, CELLS, trace, device="cpu")
    summary = runner.run(batch_size=4)
    assert sum(summary["ledger"]["packets"]) == len(trace)
    assert summary["training_batches"] > 0


def test_edgeroute_combined_native_checkpoint(tmp_path):
    from leo_fast.runner import TrainingRunner, create_simulation
    from leo_fast.trainer import PyTorchDDQNTrainer

    config = edge_config()
    config.update(dead_end_crankback_ttl_s=0.4, dead_end_crankback_capacity=8,
                  dead_end_prior_penalty=3.0)
    config["learning"].update(edge_switch_detour_weight=0.06, edge_switch_detour_norm_s=0.02)
    config["learning"]["model"].update(edge_sibling_mode="best", edge_prior_gating=True)
    trace = [(0.2 + n * 0.003, n % 2, 1 - n % 2, 12_000, n % 2) for n in range(32)]
    run = TrainingRunner(config, CELLS, trace, device="cpu")
    run.simulation.sync_weights(run.trainer.export_flat_weights())
    assert 0 in run.simulation.run_until_train_ready()
    batch = run.simulation.sample_replay(0, 8)
    assert batch["states"].shape == (8, 160)
    assert np.isfinite(run.trainer.train_step_metrics(batch)["loss"])
    path = tmp_path / "combined.pt"
    run.trainer.save_checkpoint(path)
    frozen = deepcopy(config)
    frozen["learning"].update(mode="frozen", edge_kl_diagnostics=True)
    deployed = PyTorchDDQNTrainer(frozen, device="cpu")
    deployed.load_checkpoint(path)
    weights = deployed.export_flat_weights()
    np.testing.assert_array_equal(weights, run.trainer.export_flat_weights())
    sim = create_simulation(frozen, CELLS, trace)
    sim.sync_weights(weights)
    sim.run_until(frozen["duration_s"])
    summary = sim.finalize()
    assert 0 < summary["mean_prior_gate"] < 1
    assert summary["training_batches"] == 0


@pytest.mark.parametrize("bounded,asymmetric", [(False, False), (True, False),
                                                (False, True), (True, True)])
def test_ddv_finalize_diagnostics(bounded, asymmetric):
    from leo_fast.runner import create_simulation
    from leo_fast.experiment_runner import _as_typed_summary

    config = ring_config("ddv")
    config["control"].update(enable_ddv=True, ddv_bounded_queue=bounded,
                             ddv_asymmetric_smoothing=asymmetric)
    # A one-packet fixture never fills a queue, hiding disconnected switches.
    config["links"]["isl"].update(constant_bps=8_000_000, buffer_bits=144_000)
    trace = [(0.1 + 0.0004 * i, 0, 1, 12_000, i % 4) for i in range(1100)]
    sim = create_simulation(config, CELLS, trace)
    sim.run_until(config["duration_s"])
    summary = _as_typed_summary(sim.finalize())
    typed = sim.finalize_typed().ddv_diagnostics
    if not (bounded or asymmetric):
        assert "ddv_diagnostics" not in summary
        assert typed is None
        return
    assert summary["ddv_diagnostics"] == typed
    assert set(typed) == {"bounded_calls", "saturated", "up", "down", "bypass"}
    assert (typed["bounded_calls"] > 0) == bounded
    assert 0 <= typed["saturated"] <= typed["bounded_calls"]
    if bounded:
        assert typed["saturated"] > 0
    if asymmetric:
        assert min(typed["up"], typed["down"], typed["bypass"]) > 0
    if not asymmetric:
        assert typed["up"] == typed["down"] == 0
