from __future__ import annotations

import json
import math

import pytest

from leo_fast import benchmark_inference as bi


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


def test_config_from_checkpoint_strips_provenance_and_rejects_primal():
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
    config = bi._config_from_payload(payload)
    assert "observation_semantics" not in config["learning"]["model"]
    assert config["routing"] == "learned"
    assert config["learning"]["mode"] == "frozen"

    primal = dict(payload)
    primal["options"] = dict(payload["options"], routing="primal_cvar")
    with pytest.raises(bi.BenchmarkError):
        bi._config_from_payload(primal)


def _tiny_checkpoint(tmp_path):
    pytest.importorskip("torch")
    from leo_fast.trainer import PyTorchDDQNTrainer

    config = {
        "orbit": {"satellites": 8, "planes": 1},
        "routing": "learned",
        "learning": {
            "mode": "frozen",
            "model": {
                "observation": "edge_tree",
                "scope": "shared",
                "hidden1": 8,
                "hidden2": 8,
                "policy_mode": "q_greedy",
                "edge_two_hop": False,
                "edge_kl_alpha": 0.2,
                "edge_prior_floor": 0.05,
                "edge_kl_ood_gate": 1.0,
                "edge_robust_agg": False,
            },
            "edge_aux_weight": 0.0,
            "edge_switch_penalty": 0.0,
            "edge_munchausen_tau": 0.0,
            "edge_popart_beta": 0.0,
            "batch_size": 2,
            "train_every": 1,
        },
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
            "--warmup",
            "1",
            "--rounds",
            "1",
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
    assert report["model"]["input_width"] > 0
    assert report["model"]["parameters"] > 0
    assert len(report["results"]) == 6
    for item in report["results"]:
        assert item["stats"]["n"] >= 1
        assert item["stats"]["mean_s"] >= 0.0
        assert item["complete_rounds"] == 1


def test_cli_rejects_non_checkpoint(tmp_path):
    pytest.importorskip("torch")
    bad = tmp_path / "bad.pt"
    bad.write_text("not a checkpoint", encoding="utf-8")
    code = bi.main(["--checkpoint", str(bad), "--out", str(tmp_path / "out.json")])
    assert code == 2
    assert not (tmp_path / "out.json").exists()
