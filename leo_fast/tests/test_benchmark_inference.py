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

    primal = _edge_payload(options={"routing": "primal_cvar"})
    with pytest.raises(bi.BenchmarkError):
        bi._config_from_payload(primal)


def test_config_from_non_edge_checkpoint_does_not_add_edge_keys():
    payload = {
        "format": "leo-fast-ddqn-v2",
        "satellites": 8,
        "scope": "shared",
        "observation": "flat_mean",
        "model": {
            "observation": "flat_mean",
            "scope": "shared",
            "hidden1": 8,
            "hidden2": 8,
            "policy_mode": "q_greedy",
            "observation_semantics": "flat_mean_v1",
        },
        "options": {"routing": "learned"},
    }
    config = bi._config_from_payload(payload)
    validate_config(config)
    assert "edge_aux_weight" not in config["learning"]


def test_legal_masks_cover_deliver_edges_partial_and_full():
    legal = bi._legal_masks(8)
    assert legal[0, 1:].all() and not legal[0, 0]
    assert legal[1, 0] and legal[1, 1] and legal[1, 2] and not legal[1, 3]
    assert legal[2].all()
    assert legal[3, 0] and not legal[3, 1:].any()


def _tiny_checkpoint(tmp_path, **overrides):
    pytest.importorskip("torch")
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
        "mode": "frozen",
        "model": model,
        "edge_aux_weight": 0.05,
        "edge_switch_penalty": 0.02,
        "edge_munchausen_tau": 0.05,
        "edge_popart_beta": 0.005,
        "batch_size": 2,
        "train_every": 1,
    }
    learning.update(overrides)
    config = {
        "orbit": {"satellites": 8, "planes": 1},
        "routing": "learned",
        "learning": learning,
    }
    trainer = PyTorchDDQNTrainer(config, device="cpu")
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
        ]
    )
    assert code == 0
    assert checkpoint.read_bytes() == before
    report = json.loads(destination.read_text(encoding="utf-8"))
    assert report["schema"] == bi.SCHEMA
    assert "cpu_quota_cores" in report["environment"]["cgroup"]
    assert "host_cpu_count" in report["environment"]
    assert report["method"]["warmup_s"] == pytest.approx(0.01)
    assert report["model"]["input_width"] > 0
    assert report["model"]["parameters"] > 0
    assert len(report["results"]) == 6
    for item in report["results"]:
        assert item["warmup_calls"] >= 1
        assert item["stats"]["n"] == 2
        assert item["stats"]["mean_s"] >= 0.0
        assert item["complete_rounds"] == 2
        assert item["discarded_rounds"] == 1
        assert len(item["round_mean_s"]) == 1


def test_incomplete_rounds_fail_loudly(tmp_path):
    pytest.importorskip("torch")
    checkpoint = _tiny_checkpoint(tmp_path)
    with pytest.raises(bi.BenchmarkError, match="no complete measurement round"):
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
