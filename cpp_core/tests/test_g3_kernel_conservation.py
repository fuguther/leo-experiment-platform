"""Small end-to-end invariants for the public Python runner."""
import json
import math

import numpy as np


def _same_with_nan(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _same_with_nan(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _same_with_nan(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) and math.isnan(right):
            return True
        return left == right
    return left == right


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
        assert _same_with_nan(summary, sim.finalize())
        return json.dumps(summary, sort_keys=True, allow_nan=True)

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


def _tiny_access_case():
    config = {
        "duration_s": 0.01,
        "orbit": {"satellites": 3, "planes": 1},
        "control": {"enabled": False},
        "links": {
            kind: {"constant_bps": 100_000_000}
            for kind in ("isl", "uplink", "downlink")
        },
        "packet_pool_capacity": 10,
        "max_pending_events": 1000,
    }
    return config, [(0.0, 0.0), (0.0, 1.0)]


def test_hard_gsl_outage_entirely_inside_propagation():
    from leo_fast.runner import create_simulation

    config, cells = _tiny_access_case()
    trace = [(0.0, 0, 1, 12_000, 0)]
    # At 100 Mbps serialization ends at 0.00012 s. The outage starts and
    # recovers during the following 550 km uplink flight.
    outages = [("gsl", 0, 0.0005, 0.0010, 0.0)]
    sim = create_simulation(config, cells, trace, outages)
    sim.run_until(config["duration_s"])
    ledger = sim.finalize()["ledger"]
    assert ledger["emitted_packets"] == 1
    assert ledger["packets"] == [0, 0, 0, 0, 1, 0, 0]
    assert ledger["bits"] == [0, 0, 0, 0, 12_000, 0, 0]


def test_all_arrivals_at_horizon_are_counted():
    from leo_fast.runner import create_simulation

    config, cells = _tiny_access_case()
    t = config["duration_s"]
    trace = [(t, 0, 1, 12_000, 0), (t, 0, 1, 24_000, 0)]
    sim = create_simulation(config, cells, trace)
    sim.run_until(t)
    ledger = sim.finalize()["ledger"]
    assert ledger["emitted_packets"] == 2
    assert ledger["emitted_bits"] == 36_000
    assert ledger["packets"] == [0, 0, 0, 0, 0, 0, 2]
    assert ledger["bits"] == [0, 0, 0, 0, 0, 0, 36_000]


def test_wait_and_propagation_are_separate_from_serialization():
    from leo_fast.runner import create_simulation

    config, cells = _tiny_access_case()
    packet_bits = 12_000
    serialization = 2 * packet_bits / 100_000_000  # Uplink and downlink.
    for count in (1, 2):
        trace = [(0.0, 0, 1, packet_bits, pid) for pid in range(count)]
        sim = create_simulation(config, cells, trace)
        sim.run_until(config["duration_s"])
        summary = sim.finalize()
        assert summary["ledger"]["packets"][0] == count
        queue = summary["mean_queue_s"]
        propagation = summary["mean_propagation_s"]
        assert 0.0036 < propagation < 0.0038
        if count == 1:
            assert queue == 0.0
        else:
            assert queue >= packet_bits / 100_000_000 / 2 - 1e-12
        np.testing.assert_allclose(
            summary["mean_delay_s"], queue + propagation + serialization,
            rtol=0, atol=1e-10,
        )
