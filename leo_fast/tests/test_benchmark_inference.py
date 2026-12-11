from __future__ import annotations

import json
import math

import pytest

from leo_fast import benchmark_inference as bi
from leo_fast.config import validate_config


def test_percentiles_known_values():
    stats = bi._percentiles([1.0, 2.0, 3.0, 4.0])
    assert stats["n"] == 4
    assert stats["mean_s"] == pytest.approx(2.5)
    assert stats["p50_s"] == pytest.approx(2.5)
    assert stats["p95_s"] == pytest.approx(3.85)
    assert stats["p99_s"] == pytest.approx(3.97)
    assert stats["min_s"] == 1.0
    assert stats["max_s"] == 4.0
    assert math.isclose(stats["calls_per_s"], 0.4)


def _edge_payload(**overrides):
    payload = {
        "format": "leo-fast-ddqn-v2",
        "satellites": 8,
        "scope": "shared",
        "observation": "edge_tree",
        "model": {
            "observation": "edge_tree",
            "scope": "shared",
            "hidden1": 8,
            "hidden2": 8,
            "policy_mode": "q_greedy",
            "edge_two_hop": False,
            "edge_kl_alpha": 0.0,
            "edge_prior_floor": 0.05,
            "edge_kl_ood_gate": 1.0,
            "edge_robust_agg": False,
            "observation_semantics": "edge_tree_v1",
        },
        "options": {
            "routing": "learned",
            "edge_aux_weight": 0.0,
            "edge_switch_penalty": 0.0,
            "edge_munchausen_tau": 0.0,
            "edge_popart_beta": 0.0,
        },
    }
    payload.update(overrides)
    return payload


def test_config_from_edge_checkpoint_validates_and_strips_provenance():
    payload = _edge_payload()
    config = bi._config_from_payload(payload)
    validate_config(config)
    assert "observation_semantics" not in config["learning"]["model"]
    assert config["routing"] == "learned"
    assert config["learning"]["mode"] == "frozen"

    for field, value in (
        ("format", "leo-fast-ddqn-v1"),
        ("observation", "flat_mean"),
        ("scope", "per_satellite"),
    ):
        bad = _edge_payload(**{field: value})
        if field != "format":
            bad["model"] = dict(bad["model"], **{field: value})
        with pytest.raises(bi.BenchmarkError):
            bi._config_from_payload(bad)

    stochastic = _edge_payload()
    stochastic["model"] = dict(stochastic["model"], policy_mode="stochastic_logits")
    with pytest.raises(bi.BenchmarkError):
        bi._config_from_payload(stochastic)

    primal = _edge_payload(options={"routing": "primal_cvar"})
    with pytest.raises(bi.BenchmarkError):
        bi._config_from_payload(primal)


def test_legal_masks_cover_deliver_edges_partial_and_full():
    legal = bi._legal_masks(8)
    assert legal[0, 1:].all() and not legal[0, 0]
    assert legal[1, 0] and legal[1, 1] and legal[1, 2] and not legal[1, 3]
    assert legal[2].all()
    assert legal[3, 0] and not legal[3, 1:].any()
    assert bi._mask_patterns(legal) == {
        "edges_only": 2,
        "deliver_plus_edges": 2,
        "all_legal": 2,
        "deliver_only": 2,
    }


def test_observation_profiles_set_expected_ood_gate():
    class FakeTrainer:
        _input_width = 144
        edge_robust_agg = False
        edge_kl_ood_gate = 0.25

    trainer = FakeTrainer()
    healthy = bi._observation_batch(trainer, 2, 0, "healthy")
    degraded = bi._observation_batch(trainer, 2, 0, "degraded")
    assert bi._ood_gate_values(trainer, healthy) == [0.25, 0.25]
    assert bi._ood_gate_values(trainer, degraded) == [1.0, 1.0]


def test_state_unchanged_detects_a_change():
    torch = pytest.importorskip("torch")
    before = {"online": [torch.zeros(3)], "target": [torch.ones(2)]}
    after = {"online": [torch.zeros(3)], "target": [torch.ones(2)]}
    assert bi._state_unchanged(before, after)
    after["online"][0][0] = 1.0
    assert not bi._state_unchanged(before, after)


def test_changed_weights_block_publication(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    checkpoint = _tiny_checkpoint(tmp_path)
    real_snapshot = bi._weight_snapshot
    calls = {"count": 0}

    def changing_snapshot(trainer):
        calls["count"] += 1
        snapshot = real_snapshot(trainer)
        if calls["count"] == 2:
            snapshot["online"][0][0] += 1.0
        return snapshot

    monkeypatch.setattr(bi, "_weight_snapshot", changing_snapshot)
    with pytest.raises(bi.BenchmarkError, match="weights changed"):
        bi.run_benchmark(
            checkpoint,
            batch_sizes=(1,),
            warmup_s=0.0,
            rounds=1,
            iterations=1,
        )


def _tiny_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from leo_fast.trainer import PyTorchDDQNTrainer

    model = {
        "observation": "edge_tree",
        "scope": "shared",
        "hidden1": 8,
        "hidden2": 8,
        "policy_mode": "q_greedy",
        "edge_two_hop": True,
        "edge_kl_alpha": 0.2,
        "edge_prior_floor": 0.05,
        "edge_kl_ood_gate": 0.25,
        "edge_robust_agg": True,
    }
    learning = {
        "mode": "train",
        "model": model,
        "edge_aux_weight": 0.05,
        "edge_switch_penalty": 0.02,
        "edge_munchausen_tau": 0.05,
        "edge_popart_beta": 0.005,
        "batch_size": 2,
        "train_every": 1,
    }
    config = {
        "orbit": {"satellites": 8, "planes": 1},
        "routing": "learned",
        "learning": learning,
    }
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    with torch.no_grad():
        trainer._popart_mu[0].fill_(0.7)
        trainer._popart_sigma[0].fill_(1.3)
    path = tmp_path / "tiny.best.pt"
    trainer.save_checkpoint(path)
    return path


def test_cli_writes_report_and_keeps_weights_frozen(tmp_path):
    pytest.importorskip("torch")
    checkpoint = _tiny_checkpoint(tmp_path)
    before = checkpoint.read_bytes()
    destination = tmp_path / "report.json"
    code = bi.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--out",
            str(destination),
            "--batch-sizes",
            "1,4",
            "--warmup-s",
            "0.01",
            "--rounds",
            "2",
            "--iterations",
            "2",
            "--training-source-commit",
            "49b691a",
        ]
    )
    assert code == 0
    assert checkpoint.read_bytes() == before
    report = json.loads(destination.read_text(encoding="utf-8"))
    assert report["schema"] == bi.SCHEMA
    assert "cpu_quota_cores" in report["environment"]["cgroup"]
    assert "host_cpu_count" in report["environment"]
    assert report["environment"]["training_source_commit"] == "49b691a"
    assert "benchmark_source_commit" in report["environment"]
    assert report["method"]["warmup_s"] == pytest.approx(0.01)
    assert report["method"]["observation_profile"] == "uniform"
    assert len(report["inputs"]) == 2
    assert report["model"]["input_width"] > 0
    assert report["model"]["parameters"] > 0
    assert len(report["results"]) == 6
    assert {item["workload"] for item in report["results"]} == {
        "q_values",
        "greedy_actions",
        "module_forward_from_numpy",
    }
    for item in report["results"]:
        assert item["warmup_calls"] >= 1
        assert item["stats"]["n"] == 2
        assert item["stats"]["mean_s"] >= 0.0
        assert item["complete_rounds"] == 2
        assert item["discarded_rounds"] == 1
        assert len(item["round_mean_s"]) == 1


def test_output_refuses_the_checkpoint_and_existing_files(tmp_path):
    pytest.importorskip("torch")
    checkpoint = _tiny_checkpoint(tmp_path)
    before = checkpoint.read_bytes()
    code = bi.main(
        ["--checkpoint", str(checkpoint), "--out", str(checkpoint)]
    )
    assert code == 2
    assert checkpoint.read_bytes() == before

    existing = tmp_path / "existing.json"
    existing.write_text("keep me", encoding="utf-8")
    code = bi.main(
        ["--checkpoint", str(checkpoint), "--out", str(existing)]
    )
    assert code == 2
    assert existing.read_text(encoding="utf-8") == "keep me"


def test_partial_round_cap_fails_loudly(monkeypatch):
    calls = {"count": 0}

    def fake_timed_round(fn, iterations, cap_s):
        calls["count"] += 1
        return [0.001], calls["count"] % 2 == 1, 0.001

    monkeypatch.setattr(bi, "_timed_round", fake_timed_round)
    with pytest.raises(bi.BenchmarkError, match="exceeded the round cap"):
        bi._measure_many(
            {"workload": lambda: None},
            warmup_s=0.0,
            rounds=2,
            iterations=1,
            cap_s=1.0,
        )


def test_incomplete_rounds_fail_loudly(tmp_path):
    pytest.importorskip("torch")
    checkpoint = _tiny_checkpoint(tmp_path)
    with pytest.raises(bi.BenchmarkError, match="exceeded the round cap"):
        bi.run_benchmark(
            checkpoint,
            batch_sizes=(1,),
            warmup_s=0.0,
            rounds=1,
            iterations=1_000_000,
            cap_s=1e-9,
        )


def test_cli_rejects_non_checkpoint(tmp_path):
    pytest.importorskip("torch")
    bad = tmp_path / "bad.pt"
    bad.write_text("not a checkpoint", encoding="utf-8")
    code = bi.main(["--checkpoint", str(bad), "--out", str(tmp_path / "out.json")])
    assert code == 2
    assert not (tmp_path / "out.json").exists()
