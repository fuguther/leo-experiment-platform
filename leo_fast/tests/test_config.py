"""Opt-in telemetry contracts, including native replay at a fixed snapshot."""
from types import SimpleNamespace

import pytest

from leo_fast import config, experiment_runner


@pytest.mark.parametrize(("section", "name", "cls"), [
    ("control", "rl_use_causal_queue_pred", "ControlConfig"),
    ("routing_params", "skylink_snapshot_feedback", "RoutingParams"),
])
def test_telemetry_flags_fail_closed(monkeypatch, section, name, cls):
    assert config.validate_config({})[section][name] is False
    with pytest.raises(config.ConfigError, match=name):
        config.validate_config({section: {name: 1}})
    core = pytest.importorskip("_leo_core")
    request = {
        "routing": "orbital_discounted_ucb",
        "control": {"local_telemetry_mode": "snapshot"},
    }
    request.setdefault(section, {})[name] = True
    bound = config.bind_config(request)
    assert getattr(getattr(bound.sim_config, section), name) is True
    legacy = SimpleNamespace(**vars(core))
    legacy.SimConfig = lambda: SimpleNamespace(**{k: None for k in vars(core.SimConfig)})
    values = vars(getattr(core, cls))
    setattr(legacy, cls, lambda: SimpleNamespace(**{k: None for k in values if k != name}))
    monkeypatch.setattr(config, "_binding_module", lambda: legacy)
    config.bind_config({})
    with pytest.raises(config.ConfigError, match=name):
        config.bind_config(request)


def test_snapshot_feedback_scope_and_policy_transfer():
    for routing, mode in [("orbital_discounted_ucb", "live"), ("shortest_delay", "snapshot")]:
        with pytest.raises(config.ConfigError, match="skylink_snapshot_feedback"):
            config.validate_config({"routing": routing, "control": {"local_telemetry_mode": mode},
                                    "routing_params": {"skylink_snapshot_feedback": True}})
    policy = {"control": {"rl_use_causal_queue_pred": True}}
    assert experiment_runner._policy_overrides(policy) == policy


def test_local_telemetry_mode_is_inherited_without_causal_prediction():
    job = {"control": {"local_telemetry_mode": "snapshot", "interval_s": 0.05}}
    policy = experiment_runner._policy_overrides(job)
    assert policy == {"control": {"local_telemetry_mode": "snapshot"}}
    case = {"control": {"interval_s": 0.25}}
    experiment_runner._preserve_queue_policy(case, SimpleNamespace(config_overrides=job))
    assert case["control"] == {"interval_s": 0.25, "local_telemetry_mode": "snapshot"}


def _replay(flag, slow):
    core = pytest.importorskip("_leo_core")
    import numpy as np

    cfg = core.SimConfig()
    cfg.orbit.satellites = 2
    cfg.orbit.planes = 1
    cfg.orbit.geometry_loss = False
    cfg.orbit.inclination_deg = 0
    cfg.orbit.max_isl_intra_km = cfg.orbit.max_isl_inter_km = 20_000
    cfg.packet_pool_capacity = 16
    cfg.duration_s = .16
    links = cfg.links
    for i, link in enumerate(links):
        link.buffer_bits = 20_000 if i == 0 else 1_000_000
        link.constant_bps = 1e6 if i == 0 else 1e9
    cfg.links = links
    cfg.control.enabled = True
    cfg.control.interval_s = .05
    cfg.control.local_telemetry_mode = core.LocalTelemetryMode.snapshot
    if flag is not None:
        cfg.control.rl_use_causal_queue_pred = flag
    table = core.EphemerisTable()
    table.dt_s, table.steps, table.satellites = .16, 2, 2
    table.ecef_km = [core.Vec3(6921, 0, 0), core.Vec3(-6921, 0, 0)] * 2
    trace = []
    for i, time in enumerate((.06, .061, .08)):
        packet = core.PacketArrival()
        packet.emit_time_s, packet.src_cell, packet.dst_cell = time, 0, 1
        packet.flow_id, packet.bits = i, 12_000
        trace.append(packet)
    outage = core.OutageEvent()
    outage.kind, outage.target_id = core.OutageKind.isl, 0
    outage.t_start, outage.t_end, outage.rate_scale = .055, .09, .1
    learning = core.LearningConfig()
    learning.mode = core.LearningMode.train
    learning.model.observation = core.ObservationKind.flat_mean
    learning.model.scope = core.AgentScope.shared
    learning.model.hidden1, learning.model.hidden2 = 8, 4
    learning.batch_size = learning.train_every = learning.replay_capacity_per_agent = 1
    learning.epsilon_start = learning.epsilon_end = 0
    sim = core.Simulation(
        cfg, [core.GroundPoint(0, 0), core.GroundPoint(0, 180)], trace,
        [outage] if slow else [], core.RoutingKind.learned, learning,
        ephemeris=table, topology=core.Topology([[1, None, None, None], [None, 0, None, None]]),
    )
    sim.sync_weights(np.zeros(15 * 8 + 9 * 4 + 5 * 5, dtype=np.float32))
    states = []
    while not sim.done():
        for agent in sim.run_until_train_ready():
            states.append(sim.sample_replay(agent, 1)["states"][0].copy())
    summary = sim.finalize()
    assert summary["physical_fifo_service_violations"] == 0
    # Only the source has a south port marked unavailable (sentinel 1).
    source = [s for s in states if s[2] == 1]
    assert len(source) == 3
    return source, summary["ledger"]["packets"]


def test_causal_replay_and_legacy_byte_parity():
    default, _ = _replay(None, False)
    disabled, _ = _replay(False, False)
    assert [s.tobytes() for s in default] == [s.tobytes() for s in disabled]
    normal, physical = _replay(True, False)
    slowed, congested = _replay(True, True)
    assert physical != congested
    # The third packet is rejected only in the slowed run. Its first-hop
    # observation is nevertheless identical, including the aggregate load.
    assert all(s[1] == 0 for s in disabled)
    assert sorted(s.tobytes() for s in normal) == sorted(s.tobytes() for s in slowed)
    assert sorted(s[1] for s in normal) == pytest.approx([0, .05, .55], abs=.001)


def test_causal_prediction_requires_snapshot_and_survives_case_overrides():
    with pytest.raises(config.ConfigError, match="rl_use_causal_queue_pred"):
        config.validate_config({"control": {"rl_use_causal_queue_pred": True}})
    job = {"control": {"local_telemetry_mode": "snapshot", "rl_use_causal_queue_pred": True,
                       "interval_s": 0.05}}
    policy = experiment_runner._policy_overrides(job)
    assert policy["control"] == {"local_telemetry_mode": "snapshot", "rl_use_causal_queue_pred": True}
    case = {"control": {"interval_s": 0.25, "rl_use_causal_queue_pred": False}}
    experiment_runner._preserve_queue_policy(case, SimpleNamespace(config_overrides=job))
    assert case["control"] == {**policy["control"], "interval_s": 0.25}
