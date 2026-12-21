"""Gate V3 against the bound, compiled v2 platform."""
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
from time import perf_counter

import numpy as np
import pytest

from leo_fast.config import ConfigError
from leo_fast.runner import TrainingRunner, create_simulation, run_policy


ONLINE_BASELINES = (
    "shortest_hop", "shortest_delay", "flowlet_ecmp", "composite_spf",
    "elb", "dbpr", "brace", "llb", "ti_lfa_srdt", "dtdr",
)
CONGESTION_AWARE = ("elb", "dbpr", "brace", "composite_spf")
CELLS = ((0.0, 0.0), (0.0, 180.0))


def ring_config(routing):
    return {
        "duration_s": 1.5,
        "seed": 7,
        "routing": routing,
        "orbit": {
            "satellites": 6, "planes": 1, "inclination_deg": 0.0,
            "min_elevation_deg": 0.0, "geometry_loss": False,
            "max_isl_intra_km": 20_000, "max_isl_inter_km": 20_000,
        },
        "links": {
            name: {"constant_bps": 120_000_000, "buffer_bits": 480_000}
            for name in ("isl", "uplink", "downlink")
        },
        "control": {"interval_s": 0.02, "ttl_s": 0.5, "vis_k": 3},
        "max_hops": 8,
        "packet_pool_capacity": 1200,
    }


def assert_conservation(summary, arrivals):
    ledger = summary["ledger"]
    assert ledger["emitted_packets"] == sum(ledger["packets"]) == len(arrivals)
    assert ledger["emitted_bits"] == sum(ledger["bits"]) == sum(row[3] for row in arrivals)


def analytic_run(config, arrivals, outages=()):
    sim = create_simulation(config, CELLS, arrivals, outages)
    sim.run_until(config["duration_s"])
    assert sim.done()
    result = sim.finalize()
    assert_conservation(result, arrivals)
    assert result["transitions"] == result["training_batches"] == 0
    return result


def test_global_current_snapshot_is_scoped_to_explicit_oracle():
    kernel = (Path(__file__).resolve().parents[2] / "cpp_core/src/kernel.cpp").read_text()
    # Check the current-state builder call, independently of the no-oracle-input
    # runtime guard exercised by native test_explicit_oracle_current_global_input.
    invocation = r"build_oracle_view\s*\(\s*at\s*,\s*packet\.arrival\.dst_cell\s*\)"
    assert len(re.findall(invocation, kernel)) == 1
    guarded = r"if\s*\(\s*routing_\s*==\s*RoutingKind::oracle\s*\)\s*\{\s*"
    assert re.search(guarded + invocation, kernel)
    with pytest.raises(ConfigError, match="routing"):
        create_simulation(ring_config("mcf_lp"), CELLS, [])


def test_run_policy_binds_external_ephemeris_and_custom_topology():
    from leo_fast.ephemeris import EphemerisData, TopologyData

    config = ring_config("oracle")
    config["duration_s"] = 0.2
    config["orbit"]["satellites"] = 2
    config["control"].update(enabled=False, vis_k=1)
    ephemeris = EphemerisData(
        dt_s=0.2, start_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        satellite_ids=("west", "east"),
        ecef_km=np.array([[(6921.0, 0, 0), (-6921.0, 0, 0)]] * 2),
        source="synthetic_static_fixture",
    )
    topology = TopologyData(2, ((0, 1, 13842.0),), 1, 20000.0)
    arrivals = [(0.02, 0, 1, 12_000, 3)]
    result = run_policy(config, CELLS, arrivals, ephemeris=ephemeris, topology=topology)
    assert_conservation(result, arrivals)
    assert result["ledger"]["packets"][0] == 1
    assert result["mean_hops"] == 1


@pytest.mark.parametrize("routing", ONLINE_BASELINES + (
    "dbpr_ddd", "dbpr_ddd_control", "brace_routing", "elb_periodic", "shortest_propagation",
    "dtdr_local", "elb_transition",
))
def test_analytic_online_policies_deliver_the_light_ring(routing):
    config = ring_config(routing)
    if routing == "flowlet_ecmp":
        config["granularity"] = "flowlet"
    if routing == "llb":
        config["control"]["enabled"] = False
    arrivals = [(0.2 + 0.03 * i, i % 2, 1 - i % 2, 12_000, i % 2)
                for i in range(32)]
    summary = analytic_run(config, arrivals)
    assert summary["ledger"]["packets"][0] == len(arrivals)
    if routing == "llb":
        assert summary["control"]["valid_cache_reads"] == 0
        assert summary["control"]["transmissions"] == 0


@pytest.mark.parametrize("routing", CONGESTION_AWARE)
def test_congested_isl_is_live_and_head_drop_evicts(routing):
    config = ring_config(routing)
    # Exercise the queue's drop policies by admitting attempts on full ISLs.
    config["routing_params"] = {"attempt_isl_admission": True}
    config["links"]["isl"].update(
        constant_bps=2_400_000, buffer_bits=72_000, ecn_threshold_bits=24_000,
    )
    arrivals = [(0.25 + 0.0004 * i, 0, 1, 12_000, i % 2)
                for i in range(120)]
    config["links"]["isl"]["drop_policy"] = "drop_tail"
    tail = analytic_run(config, arrivals)
    config["links"]["isl"]["drop_policy"] = "head_drop"
    head = analytic_run(config, arrivals)

    for summary in (tail, head):
        assert 0 < summary["ledger"]["packets"][0] < len(arrivals)
        assert summary["control"]["valid_cache_reads"] > 0
    assert tail["head_drop_evictions"] == 0
    assert head["head_drop_evictions"] > 0
    assert head["head_drop_bits"] == 12_000 * head["head_drop_evictions"]
    assert head["ecn_marked_rate"] > 0

    # With admission masking, packets are held and retry as capacity returns.
    config["routing_params"]["attempt_isl_admission"] = False
    config["links"]["isl"]["drop_policy"] = "drop_tail"
    held = analytic_run(config, arrivals)
    assert held["ledger"]["packets"][0] == len(arrivals)
    assert held["ledger"]["packets"][1] == 0


def test_flowlet_reduces_reordering_on_two_paths_with_different_rates():
    config = ring_config("shortest_hop")
    config.update(max_hops=6, flowlet_gap_s=0.02, tie_break="random")
    config["control"]["vis_k"] = 4
    for link in config["links"].values():
        link["buffer_bits"] = 4_800_000
    arrivals = [(0.14 + 0.001 * i, 0, 1, 12_000, 9) for i in range(50)]
    outages = ({"kind": "isl", "target_id": 0, "t_start": 0.0,
                "t_end": config["duration_s"], "rate_scale": 0.01},)
    packet = analytic_run(config, arrivals, outages)
    config["granularity"] = "flowlet"
    flowlet = analytic_run(config, arrivals, outages)
    assert packet["ledger"]["packets"][0] == flowlet["ledger"]["packets"][0] == 50
    assert packet["reordering_rate"] >= 0.2
    assert flowlet["reordering_rate"] == 0
    assert flowlet["flowlet_reuses"] > 0


def _same_with_nan(left, right):
    if isinstance(left, Mapping) and isinstance(right, Mapping):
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


class ReplayObserver:
    def __init__(self, simulation):
        self.simulation = simulation
        self.observations = None
        self.max_cost = 0.0

    def __getattr__(self, name):
        return getattr(self.simulation, name)

    def sample_replay(self, agent, count):
        batch = self.simulation.sample_replay(agent, count)
        costs = batch["costs"]
        assert not costs.flags.writeable
        assert np.isfinite(costs).all() and (costs >= 0).all()
        self.max_cost = max(self.max_cost, float(costs.max()))
        self.observations = batch["states"][:4].copy()
        return batch


def native_scores(config, observation, parameters):
    model = config["learning"]["model"]
    header = struct.pack(
        "<9I", 2 if model["observation"] == "gat" else 1, 0,
        config["orbit"]["satellites"], len(observation), model["hidden1"],
        model["hidden2"], model["gat_hidden"], model["gat_heads"],
        int(model.get("gat_layers", 1)),
    )
    payload = header + parameters.astype("<f4", copy=False).tobytes() + (
        observation.astype("<f4", copy=False).tobytes()
    )
    probe = Path(os.environ.get("LEO_INFERENCE_PROBE", "out/cpp20-release/inference_probe"))
    run = subprocess.run([str(probe.resolve())], input=payload, capture_output=True,
                         check=True, timeout=10)
    return np.frombuffer(run.stdout, dtype="<f4").reshape(-1, 5)


@pytest.mark.parametrize(("routing", "observation"), [
    ("learned", "flat_mean"),
    ("learned", "gat"),
    ("residual_bp", "flat_mean"),
    ("primal_cvar", "flat_mean"),
], ids=["ddqn_mlp", "ddqn_gat", "residual_bp", "primal_cvar"])
def test_live_replay_training_and_frozen_checkpoint(routing, observation, tmp_path):
    import torch

    torch.set_num_threads(1)
    device = os.environ.get("LEO_GATE_V3_DEVICE", "cpu")
    if device == "cuda":
        assert torch.cuda.is_available()
    config = ring_config(routing)
    config["learning"] = {
        "mode": "train", "batch_size": 16, "train_every": 8,
        "replay_capacity_per_agent": 512,
        "model": {
            "scope": "shared", "observation": observation, "hidden1": 16,
            "hidden2": 16, "gat_hidden": 12, "gat_heads": 3,
        },
    }
    primal = routing == "primal_cvar"
    if primal:
        config["learning"]["primal"] = {"initial_lambda": 0.2}
    arrivals = [(0.2 + (i // 4) * 0.006, i % 2, 1 - i % 2, 12_000, i % 2)
                for i in range(128)]
    training = TrainingRunner(config, CELLS, arrivals, device=device)
    capture = ReplayObserver(training.simulation)
    training.simulation = capture
    metrics = []
    initial_weights = training.trainer.export_flat_weights().copy()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    trained_summary = training.run(train_metrics_callback=metrics.append)
    if device == "cuda":
        torch.cuda.synchronize()
    train_wall_s = perf_counter() - started
    assert_conservation(trained_summary, arrivals)
    assert trained_summary["training_batches"] >= 8
    assert capture.observations is not None
    trained_weights = training.trainer.export_flat_weights()
    assert not np.array_equal(initial_weights, trained_weights)
    checkpoint = tmp_path / "policy.pt"
    training.trainer.save_checkpoint(checkpoint)

    frozen_config = deepcopy(config)
    frozen_config["learning"]["mode"] = "frozen"
    frozen = TrainingRunner(frozen_config, CELLS, arrivals, device="cpu")
    frozen.trainer.load_checkpoint(checkpoint)
    actual = frozen.trainer.export_flat_weights()
    np.testing.assert_array_equal(actual, trained_weights)
    if primal:
        expected = frozen.trainer.actor_logits(capture.observations)
    else:
        expected = frozen.trainer.q_values(capture.observations)
    native = native_scores(frozen.config, capture.observations, actual)
    assert native.shape == expected.shape
    max_score_error = float(np.max(np.abs(native - expected)))
    assert max_score_error < 1e-5
    before_frozen_counts = frozen.trainer.train_counts
    frozen_metrics = []
    frozen_summary = frozen.run(train_metrics_callback=frozen_metrics.append)
    assert_conservation(frozen_summary, arrivals)
    assert frozen_summary["training_batches"] == frozen_summary["transitions"] == 0
    assert not frozen_metrics
    assert frozen.trainer.train_counts == before_frozen_counts
    np.testing.assert_array_equal(frozen.trainer.export_flat_weights(), actual)
    assert _same_with_nan(
        run_policy(frozen_config, CELLS, arrivals, checkpoint=checkpoint),
        frozen_summary,
    )
    if primal:
        assert capture.max_cost > 0
        required = ("q_loss", "cost_loss", "actor_loss", "cvar_est", "lam", "alpha", "entropy")
        assert len(metrics) >= 2
        assert all(math.isfinite(float(row[key])) for row in metrics for key in required)
        assert all(0 <= row["lam"] <= training.config["learning"]["primal"]["lambda_max"]
                   and row["alpha"] > 0 and row["entropy"] >= 0 for row in metrics)
        assert metrics[0]["alpha"] != metrics[-1]["alpha"]
        greedy_config = deepcopy(frozen_config)
        greedy_config["learning"]["model"]["policy_mode"] = "q_greedy"
        greedy = run_policy(greedy_config, CELLS, arrivals, checkpoint=checkpoint)
        assert_conservation(greedy, arrivals)
        assert greedy["training_batches"] == greedy["transitions"] == 0
    serialized_input = json.dumps([training.config, CELLS, arrivals], sort_keys=True,
                                  allow_nan=False).encode()
    receipt = {
        "config_sha256": sha256(serialized_input).hexdigest(),
        "source_base_commit": os.environ.get("LEO_V3_SOURCE_BASE"),
        "source_candidate_sha256": os.environ.get("LEO_V3_SOURCE_CANDIDATE"),
        "routing": routing,
        "observation": observation,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "train_wall_s": train_wall_s,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        "training_updates": trained_summary["training_batches"],
        "frozen_updates": frozen_summary["training_batches"],
        "training_ledger": trained_summary["ledger"],
        "frozen_ledger": frozen_summary["ledger"],
        "conservation_diff": [0, 0],
        "max_replay_cost": capture.max_cost,
        "max_score_error": max_score_error,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    }
    if primal:
        receipt["primal_last"] = {key: float(metrics[-1][key]) for key in required}
    encoded = json.dumps(receipt, sort_keys=True, allow_nan=False)
    (tmp_path / "receipt.json").write_text(encoded + "\n")
    print(f"GATE_V3_RECEIPT {encoded}")


@pytest.mark.parametrize("routing", ("ti_lfa_srdt", "dtdr"))
@pytest.mark.parametrize("granularity", ("flowlet", "packet"))
def test_reliability_baselines_support_both_flowlet_and_packet_granularity(routing, granularity):
    from leo_fast.experiment_runner import _conservation_record

    config = ring_config(routing)
    config.update(granularity=granularity, duration_s=0.3)
    arrivals = [(0.05 + i * 0.01, 0, 1, 12000, 7) for i in range(6)]
    result = run_policy(config, CELLS, arrivals, device="cpu")
    conservation = _conservation_record(
        result, input_packet_count=len(arrivals), input_bit_sum=sum(a[3] for a in arrivals)
    )
    assert conservation["ok"] is True


@pytest.mark.parametrize("routing", ("ti_lfa_srdt", "dtdr", "dtdr_local", "brace_routing",
                                     "elb_periodic", "elb_transition", "shortest_propagation"))
@pytest.mark.parametrize("scenario", ("node_288", "tle"))
def test_reliability_flowlet_conservation(routing, scenario):
    from leo_fast.experiment_runner import _conservation_record

    config = ring_config(routing)
    config.update(granularity="flowlet", duration_s=0.4)
    config["control"]["dtdr_avoid_ttl_s"] = 0.15
    arrivals = [(0.05 + i * 0.01, 0, 1, 12000, 7) for i in range(8)]
    if scenario == "node_288":
        config["orbit"].update(satellites=288, planes=12, inclination_deg=53.0,
                               min_elevation_deg=10.0, epoch_s=123.0)
        # Avoid exact access ties on the symmetric Walker grid.
        cells = ((7.2, 6.1), (24.6, 43.7))
        result = run_policy(config, cells, arrivals, device="cpu", outages=[
            dict(kind="node", target_id=1, t_start=0.06, t_end=0.3, rate_scale=0.0)
        ])
    else:
        from leo_fast.ephemeris import (
            build_topology_from_ephemeris, load_tle_file, propagate_tle,
        )

        path = os.environ.get("LEO_TEST_TLE")
        if not path:
            pytest.skip("set LEO_TEST_TLE to a real constellation TLE file")
        eph = propagate_tle(load_tle_file(path), duration_s=0.4, dt_s=0.2)
        topology = build_topology_from_ephemeris(eph)
        config["orbit"].update(satellites=eph.satellites)
        result = run_policy(config, CELLS, arrivals, device="cpu",
                            ephemeris=eph, topology=topology)
    conservation = _conservation_record(
        result, input_packet_count=len(arrivals), input_bit_sum=sum(a[3] for a in arrivals)
    )
    assert conservation["ok"] is True


def test_periodic_routing_parameters():
    from leo_fast.config import bind_config, validate_config

    for route in ("brace_routing", "elb_periodic"):
        cfg = bind_config({"routing": route})
        assert cfg.sim_config.brace_kappa == 128
        assert cfg.sim_config.brace_epsilon == 1e-8
        assert cfg.sim_config.brace_period_s == 0.5
        for bad in ({"brace_period_s": 0}, {"brace_chi2": 2}, {"brace_epsilon": 0},
                    {"brace_a1": .02}, {"brace_a2": .0005}):
            with pytest.raises(ConfigError):
                validate_config({"routing": route, **bad})
    assert validate_config({"routing": "brace"})["brace_kappa"] == 4
    with pytest.raises(ConfigError):
        validate_config({"routing": "brace", "brace_chi1": .5})
    with pytest.raises(ConfigError):
        validate_config({"routing": "dbpr_ddd", "orbit": {"topology_kind": "brick_3isl"}})


def test_ddd_snapshot_transport_and_expiry():
    from leo_fast.config import validate_config

    cfg = ring_config("dbpr_ddd_control")
    cfg["control"].update(vis_k=1, packet_bits=800)
    arrivals = [(.2 + i * .001, 0, 1, 12000, 7) for i in range(50)]
    live = analytic_run(cfg, arrivals)
    assert live["control"]["valid_cache_reads"] > 0
    assert live["ledger"]["packets"][0] == len(arrivals)
    ideal = analytic_run(dict(cfg, routing="dbpr_ddd"), arrivals)
    assert live["control"]["emitted_control_bits"] > ideal["control"]["emitted_control_bits"]
    cfg["control"].update(ttl_s=.1, extra_aoi_lag_s=.3)
    expired = analytic_run(cfg, arrivals)
    assert expired["control"]["valid_cache_reads"] == 0
    assert expired["ledger"]["packets"][0] == 0
    cfg["control"]["enabled"] = False
    with pytest.raises(ConfigError):
        validate_config(cfg)
