"""Small end-to-end invariants for the public Python runner."""
import json

import numpy as np


def _case():
    configuration = {
        "duration_s": 1.2,
        "orbit": {"satellites": 66, "planes": 6, "min_elevation_deg": 25},
        "control": {"interval_s": 0.08, "ttl_s": 0.3, "vis_k": 2},
        "routing": "shortest_hop",
    }
    cells = [(1.505149855, 1.009204651), (26.977360568, 22.430270075)]
    trace = [(float(i) * 0.03125, i % 2, (i + 1) % 2, 12_000, i % 2)
             for i in range(24)]
    return configuration, cells, trace


def test_natural_end_conservation_control_and_determinism():
    from leo_fast.runner import create_simulation

    configuration, cells, trace = _case()

    def run():
        sim = create_simulation(configuration, cells, trace)
        sim.run_until(configuration["duration_s"])
        summary = sim.finalize()
        ledger = summary["ledger"]
        assert ledger["emitted_packets"] == len(trace)
        assert ledger["emitted_bits"] == sum(row[3] for row in trace)
        assert sum(ledger["packets"]) == ledger["emitted_packets"]
        assert sum(ledger["bits"]) == ledger["emitted_bits"]
        assert ledger["packets"][0] > 0
        assert summary["control"]["received"] > 0
        assert summary["control"]["accepted_cache_updates"] > 0
        assert summary["control"]["valid_cache_reads"] > 0
        assert 0 <= summary["control"]["max_aoi_s"] <= configuration["control"]["ttl_s"]
        assert summary["end_s"] == configuration["duration_s"]
        assert summary == sim.finalize()
        return json.dumps(summary, sort_keys=True, allow_nan=False)

    assert run() == run()


def test_frozen_per_satellite_checkpoint(tmp_path):
    from leo_fast.runner import create_simulation
    from leo_fast.trainer import PyTorchDDQNTrainer

    config, cells, trace = _case()
    config["orbit"] = {"satellites": 24, "planes": 3, "min_elevation_deg": 10}
    cells = [(0.0, 0.0), (1.0, 1.0)]
    config["routing"] = "learned"
    config["learning"] = {"mode": "frozen", "model": {"scope": "per_satellite"}}
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    weights = trainer.export_flat_weights()
    assert weights.ndim == 2 and weights.shape[0] == 24
    assert len(np.unique(weights, axis=0)) == 24
    path = tmp_path / "policy.pt"
    trainer.save_checkpoint(path)
    frozen = PyTorchDDQNTrainer(config, device="cpu")
    frozen.load_checkpoint(path)
    np.testing.assert_array_equal(frozen.export_flat_weights(), weights)
    probe = np.random.default_rng(7).normal(size=(24, 14)).astype(np.float32)
    np.testing.assert_allclose(frozen.q_values(probe, np.arange(24)),
                               trainer.q_values(probe, np.arange(24)), atol=1e-5, rtol=0)
    sim = create_simulation(config, cells, trace)
    sim.sync_weights(frozen.export_flat_weights())
    assert sim.run_until_train_ready() == []
    summary = sim.finalize()
    assert summary["decisions"] > 0
    assert summary["transitions"] == summary["training_batches"] == 0
