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


def test_edge_tree_plan_replaces_old_aoi_and_keeps_ruler_cases(tmp_path):
    import json
    from leo_fast.edge_tree_plan import compile_plan
    from leo_fast.experiment_runner import parse_plan

    cases = [
        ["E1a_1584_g48", "E1b_1584_lh24"],
        ["E2_t00", "E2_t20", "E2_t40", "E2b"],
        ["E3a", "E3b", "E3c", "E3d_S6_combined"],
        ["E4a", "E4b", "E4c_old_sweep"],
        ["E5a", "E5b"],
    ]
    paths = []
    for exam, group in enumerate(cases, 1):
        jobs = []
        for name in group:
            scenario = "S1_gravity_corridor"
            if name == "E4c_old_sweep":
                scenario = "S4_aoi_oscillation"
            elif name == "E3d_S6_combined":
                scenario = "S6_outage_resilience"
            elif name.startswith("E5"):
                scenario = "S7_onboard_compute"
            job = {
                "cohort": name + "__elb", "seed": 101, "scenario": scenario, "scale": "tier2_1584",
                "arm": "packet:0.00025s:jitter2.5" if name == "E5b" else "default",
                "overrides": {"load_mbps": 2200.0},
                "config_overrides": {"control": {"interval_s": 0.05}, "routing": "elb"},
            }
            if name == "E1a_1584_g48":
                job["overrides"]["corridor_pairs"] = [["new-york", "london"]] * 48
            jobs.append(job)
        path = tmp_path / f"exam_{exam}.json"
        path.write_text(json.dumps({"metadata": {"exam": exam}, "jobs": jobs}))
        paths.append(path)
    plan = parse_plan(compile_plan("a" * 40, paths))
    aoi = [case.scenario for case in plan.evaluation_cases if case.name.startswith("E4c")]
    assert len(plan.evaluation_cases) == 18
    assert {case.config_overrides["control"]["interval_s"] for case in aoi} == {0.05, 0.25, 0.5, 1.0}
    assert all(case.scenario == "S1_gravity_corridor" and case.scale == "tier1p5_288"
               and case.overrides["load_mbps"] == 3400.0 for case in aoi)
    assert len(plan.jobs[-1].episode_cases) == 18
    from leo_fast.scenarios import TOP_50_CITIES
    active_centers = {(city.lat_deg, city.lon_deg) for city in TOP_50_CITIES
                      if city.id in ("new-york", "london")}
    rain_cases = [case.scenario.overrides for case in plan.jobs[-1].episode_cases
                  if case.name.startswith(("rain_", "combined_"))]
    assert len(rain_cases) == 6
    assert all((case["rain_lat_deg"], case["rain_lon_deg"]) in active_centers for case in rain_cases)
    assert plan.training.max_episodes == 19
    assert plan.eval_seeds == (101, 102, 103)
    e5b = next(case.scenario for case in plan.evaluation_cases if case.name == "E5b")
    assert e5b.config_overrides["granularity"] == "packet"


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
