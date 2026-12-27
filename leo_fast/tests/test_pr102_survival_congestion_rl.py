"""PR #102 config, binding, and native replay integration tests."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from leo_fast import config


_NEW_DEFAULTS = {
    "survival_kappa_per_s": 0.0,
    "replay_insert_stride": 1,
    "externality_price_per_s": 0.0,
    "externality_horizon_s": 0.050,
}


def test_pr102_config_defaults_and_validation():
    normalized = config.validate_config({})
    for key, expected in _NEW_DEFAULTS.items():
        assert normalized["learning"][key] == expected
    bad_values = {
        "survival_kappa_per_s": [-0.1, float("nan"), float("inf"), True],
        "replay_insert_stride": [0, -1, 1.5, True],
        "externality_price_per_s": [-0.1, float("nan"), float("inf")],
        "externality_horizon_s": [0.0, -0.01, float("nan"), float("inf")],
    }
    for key, values in bad_values.items():
        for value in values:
            with pytest.raises(config.ConfigError, match=key):
                config.validate_config({"learning": {key: value}})

    with pytest.raises(config.ConfigError, match="delivery_prob"):
        config.validate_config(
            {"learning": {"survival_kappa_per_s": 1.0,
                          "reward": {"kind": "queue"}}}
        )
    with pytest.raises(config.ConfigError, match="edge_kl_alpha"):
        config.validate_config(
            {
                "routing": "learned",
                "control": {"vis_k": 2},
                "learning": {
                    "mode": "train",
                    "survival_kappa_per_s": 1.0,
                    "reward": {"kind": "delivery_prob"},
                    "model": {
                        "observation": "edge_tree",
                        "scope": "shared",
                        "edge_two_hop": True,
                        "edge_use_slack_and_slope": True,
                        "edge_kl_alpha": 0.1,
                    },
                },
            }
        )


def test_pr102_bind_config_defaults_and_optional_legacy_keys(monkeypatch):
    core = pytest.importorskip("_leo_core")
    bound = config.bind_config({})
    for key, expected in _NEW_DEFAULTS.items():
        assert getattr(bound.learning_config, key) == expected
    configured = config.bind_config(
        {
            "routing": "learned",
            "learning": {
                "mode": "train",
                "survival_kappa_per_s": 6.6666667,
                "replay_insert_stride": 5,
                "externality_price_per_s": 1.0,
                "externality_horizon_s": 0.050,
                "reward": {"kind": "delivery_prob"},
            },
        }
    )
    assert configured.learning_config.survival_kappa_per_s == pytest.approx(6.6666667)
    assert configured.learning_config.replay_insert_stride == 5
    assert configured.learning_config.externality_price_per_s == 1.0
    assert configured.learning_config.externality_horizon_s == 0.050

    legacy = SimpleNamespace(**vars(core))
    values = vars(core.LearningConfig)
    setattr(
        legacy,
        "LearningConfig",
        lambda: SimpleNamespace(
            **{key: None for key in values if key not in _NEW_DEFAULTS}
        ),
    )
    monkeypatch.setattr(config, "_binding_module", lambda: legacy)
    config.bind_config({})
    with pytest.raises(config.ConfigError, match="survival_kappa_per_s"):
        config.bind_config(
            {
                "routing": "learned",
                "learning": {
                    "mode": "train",
                    "survival_kappa_per_s": 1.0,
                    "reward": {"kind": "delivery_prob"},
                },
            }
        )


def _native_simulation(**options):
    core = pytest.importorskip("_leo_core")
    cfg = core.SimConfig()
    cfg.orbit.satellites = 2
    cfg.orbit.planes = 1
    cfg.orbit.geometry_loss = False
    cfg.orbit.inclination_deg = 0.0
    cfg.orbit.min_elevation_deg = 0.0
    cfg.orbit.max_isl_intra_km = 20_000.0
    cfg.orbit.max_isl_inter_km = 20_000.0
    cfg.packet_pool_capacity = 16
    cfg.duration_s = 0.16
    links = cfg.links
    for index, link in enumerate(links):
        link.buffer_bits = 20_000 if index == 0 else 1_000_000
        link.constant_bps = 1e6 if index == 0 else 1e9
    cfg.links = links
    cfg.control.enabled = True
    cfg.control.interval_s = 0.05
    cfg.control.local_telemetry_mode = core.LocalTelemetryMode.snapshot
    cfg.control.rl_use_causal_queue_pred = True
    table = core.EphemerisTable()
    table.dt_s, table.steps, table.satellites = 0.16, 2, 2
    table.ecef_km = [core.Vec3(6921, 0, 0), core.Vec3(-6921, 0, 0)] * 2
    trace = []
    for i, time in enumerate((0.06, 0.061, 0.08)):
        packet = core.PacketArrival()
        packet.emit_time_s, packet.src_cell, packet.dst_cell = time, 0, 1
        packet.flow_id, packet.bits = i, 12_000
        trace.append(packet)
    learning = core.LearningConfig()
    learning.mode = core.LearningMode.train
    learning.model.observation = core.ObservationKind.flat_mean
    learning.model.scope = core.AgentScope.shared
    learning.model.hidden1, learning.model.hidden2 = 8, 4
    learning.batch_size = 1
    learning.train_every = 1
    learning.replay_capacity_per_agent = 16
    learning.epsilon_start = learning.epsilon_end = 0.0
    learning.reward.kind = core.RewardKind.delivery_prob
    learning.survival_kappa_per_s = 6.6666667
    learning.replay_insert_stride = 2
    learning.externality_price_per_s = 1.0
    learning.externality_horizon_s = 0.050
    for key, value in options.items():
        setattr(learning, key, value)
    topology = core.Topology(
        [[1, None, None, None], [None, 0, None, None]]
    )
    simulation = core.Simulation(
        cfg, [core.GroundPoint(0, 0), core.GroundPoint(0, 180)], trace,
        [], core.RoutingKind.learned, learning,
        ephemeris=table, topology=topology,
    )
    simulation.sync_weights(np.zeros(14 * 8 + 8 + 8 * 4 + 4 + 4 * 5 + 5,
                                     dtype=np.float32))
    return simulation


def test_native_replay_stride_dt_and_summary_bindings():
    simulation = _native_simulation()
    batches = []
    while not simulation.done():
        for agent in simulation.run_until_train_ready():
            batch = simulation.sample_replay(agent, 1)
            assert "dt_s" in batch and "decision_time_s" in batch
            assert len(batch["dt_s"]) == batch["count"]
            assert len(batch["decision_time_s"]) == batch["count"]
            assert np.isfinite(batch["dt_s"]).all()
            assert (batch["dt_s"] >= 0).all()
            assert np.isfinite(batch["decision_time_s"]).all()
            batches.append((batch, batch["dt_s"].copy(), batch["states"].copy()))
    summary = simulation.finalize()
    assert batches, "native replay never produced a batch"
    for batch, dt, states in batches:
        np.testing.assert_array_equal(batch["dt_s"], dt)
        np.testing.assert_array_equal(batch["states"], states)
    assert summary["transitions"] == summary["replay_insertions"]
    assert summary["replay_stored_rows"] <= summary["transitions"]
    assert summary["replay_terminal_delivered"] == (
        summary["ledger"]["packets"][0]
    )
    assert summary["replay_span_s"] >= 0.0
    assert np.isfinite(summary["replay_span_s"])
