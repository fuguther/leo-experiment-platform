"""Focused Phase 2 tests for configuration, DDQN, masks, and runner adapters."""
from __future__ import annotations

import copy
import importlib.util
import sys
import types

import numpy as np
import pytest

from leo_fast.config import (
    ConfigError,
    bind_config,
    convert_arrivals,
    convert_cells,
    convert_outages,
    parse_yaml_text,
    validate_config,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_NATIVE = importlib.util.find_spec("_leo_core") is not None
torch_required = pytest.mark.skipif(
    not _HAS_TORCH,
    reason="Torch evidence unavailable: torch is absent from this interpreter",
)
native_required = pytest.mark.skipif(
    not _HAS_NATIVE,
    reason="Native evidence unavailable: _leo_core is absent from this interpreter",
)


def _config(*, scope="shared", observation="flat_mean", mode="train", satellites=3):
    return {
        "duration_s": 0.05,
        "orbit": {
            "satellites": satellites,
            "planes": 1,
            "min_elevation_deg": 10.0,
        },
        "control": {"vis_k": 1, "interval_s": 0.01, "ttl_s": 0.02},
        "routing": "learned",
        "learning": {
            "mode": mode,
            "replay_capacity_per_agent": 8,
            "batch_size": 4,
            "train_every": 1,
            "model": {
                "scope": scope,
                "observation": observation,
                "hidden1": 4,
                "hidden2": 4,
                "gat_hidden": 4,
                "gat_heads": 2,
            },
        },
    }


def test_strict_yaml_rejects_duplicate_unknown_type_range_finite_and_cross_fields():
    duplicate = "duration_s: 1\norbit:\n  satellites: 3\n  satellites: 4\n"
    with pytest.raises(ConfigError, match="duplicate key"):
        parse_yaml_text(duplicate)

    with pytest.raises(ConfigError, match="unknown fields"):
        validate_config({"duration_s": 1, "unexpected": True})
    with pytest.raises(ConfigError, match="unknown fields"):
        validate_config({"learning": {"model": {"what": 1}}})

    bad_cases = [
        ({"seed": True}, "seed must be an integer"),
        ({"duration_s": "1.0"}, "duration_s must be a finite number"),
        ({"duration_s": float("nan")}, "duration_s must be finite"),
        ({"orbit": {"satellites": 0}}, "orbit.satellites must be >= 1"),
        ({"orbit": {"satellites": 4, "planes": 3}}, "divisible"),
        (
            {
                "routing": "learned",
                "learning": {"mode": "frozen", "model": {"scope": "shared"}},
            },
            None,
        ),
    ]
    for bad, message in bad_cases[:-1]:
        with pytest.raises(ConfigError, match=message):
            validate_config(bad)
    # The final case is valid once vis_k is not clamped by the default four-satellite orbit.
    normalized = validate_config(
        {
            "orbit": {"satellites": 4, "planes": 2},
            "control": {"vis_k": 1},
            "routing": "learned",
            "learning": {"mode": "frozen"},
        }
    )
    assert normalized["learning"]["mode"] == "frozen"
    with pytest.raises(ConfigError, match="requires routing=learned"):
        validate_config({"learning": {"mode": "train"}})
    with pytest.raises(ConfigError, match="divisible"):
        validate_config(
            {"learning": {"model": {"gat_hidden": 5, "gat_heads": 2}}}
        )


def test_dsmd_wrh_config_validation_and_legacy_defaults():
    normalized = validate_config(
        {
            "routing": "dsmd_wrh",
            "control": {"enable_ddv": True, "dsmd_tau_s": 0.002},
        }
    )
    assert normalized["routing"] == "dsmd_wrh"
    for key in (
        "dsmd_relaxed_progress", "dsmd_live_queue",
        "dsmd_no_smoothing", "dsmd_byte_deficit", "dsmd_avoid_full",
    ):
        with pytest.raises(ConfigError, match=key):
            validate_config({"control": {key: "false"}})
    assert normalized["control"]["dsmd_tau_s"] == 0.002
    with pytest.raises(
        ConfigError, match="dsmd_wrh requires control.enable_ddv = true"
    ):
        validate_config(
            {"routing": "dsmd_wrh", "control": {"enable_ddv": False}}
        )
    default = validate_config({})
    assert not any(key.startswith("dsmd_") for key in default["control"])


def _fake_core():
    module = types.ModuleType("_leo_core")

    def enum(name, **values):
        return type(name, (), values)

    module.Walker = enum("Walker", delta=0, star=1)
    module.TopologyKind = enum("TopologyKind", grid_4isl=0, brick_3isl=1)
    module.TieBreak = enum("TieBreak", fixed=0, flow_hash=1, sida=2, random=3)
    module.DropPolicy = enum("DropPolicy", drop_tail=0, head_drop=1)
    module.DecisionGranularity = enum("DecisionGranularity", packet=0, flowlet=1)
    module.ControlTrigger = enum("ControlTrigger", periodic=0, threshold_voi=1)
    module.PolicyMode = enum("PolicyMode", q_greedy=0, stochastic_logits=1)
    module.RateModel = enum("RateModel", constant=0, dvbs2x=1)
    module.OutageKind = enum("OutageKind", isl=0, node=1, gsl=2)
    module.ObservationKind = enum("ObservationKind", neighbor_1hop=0, flat_mean=1, gat=2)
    module.RewardKind = enum("RewardKind", queue=0, distance_progress=1)
    module.AgentScope = enum("AgentScope", shared=0, per_satellite=1)
    module.LearningMode = enum("LearningMode", off=0, train=1, frozen=2)
    module.RoutingKind = enum(
        "RoutingKind", shortest_hop=0, shortest_delay=1, backpressure=2, oracle=3,
        learned=4, flowlet_ecmp=5, composite_spf=6, elb=7, dbpr=8, brace=9, llb=10,
        residual_bp=11, primal_cvar=12, hybrid_table_dql=13, skylink_mab=14, ddv=15, ti_lfa_srdt=16, dtdr=17, dsmd_wrh=18,
    )
    fields = {
        "OrbitConfig": "satellites planes altitude_km inclination_deg epoch_s "
                       "min_elevation_deg polar_lat_threshold_deg max_isl_intra_km "
                       "max_isl_inter_km walker geometry_loss cross_seam_isl topology_kind",
        "RfParams": "frequency_hz bandwidth_hz max_ptx_w antenna_diameter_tx_m "
                    "antenna_diameter_rx_m pointing_loss_db noise_figure_db "
                    "noise_temperature_k min_rate_bps",
        "LinkConfig": "buffer_bits constant_bps rate_model rf drop_policy ecn_threshold_bits",
        "AccessConfig": "hysteresis_deg min_dwell_s handover_blackout_s sync_handover_interval_s",
        "ControlConfig": "interval_s ttl_s packet_bits vis_k enabled trigger queue_delta_ratio "
                         "min_trigger_interval_s max_heartbeat_s use_orbital_target_fallback "
                         "enable_ddv ddv_beta_q ddv_tau_max_s dtdr_avoid_ttl_s ddv_eta ddv_outage_jump_s",
        "RoutingParams": "hybrid_queue_threshold hybrid_residual_prior attempt_isl_admission multi_egress_anycast",
        "SimConfig": "orbit links access control duration_s seed max_hops max_pending_events "
                     "max_processed_events packet_pool_capacity tie_break granularity "
                     "flowlet_gap_s flowlet_max_age_s flowlet_congestion_break_ratio "
                     "flowlet_break_cooldown_s proc_delay_s proc_jitter_max_scale warmup_s "
                     "filtered_fraction "
                     "cvar_alpha dbpr_rect_box dbpr_progress_bits_per_km brace_kappa routing_params "
                     "tabu_history_len flowlet_asymmetric_hysteresis flowlet_detour_break_occ "
                     "flowlet_slope_break_occ flowlet_slope_break_thresh "
                     "flowlet_detour_cooldown_s",
        "ModelConfig": "observation scope hidden1 hidden2 gat_hidden gat_heads policy_mode "
                       "gat_layers edge_two_hop edge_kl_alpha edge_prior_floor "
                       "edge_use_slack_and_slope edge_sibling_context",
        "RewardConfig": "kind queue_weight queue_beta_per_s forward_penalty delivery_reward "
                        "drop_reward progress_per_km",
        "LearningConfig": "model reward mode replay_capacity_per_agent batch_size train_every "
                          "epsilon_start epsilon_end epsilon_decay_s unbounded_queue_norm_bits "
                          "cost_norm_s residual_beta edge_outage_aware_reward",
        "GroundPoint": "lat_deg lon_deg",
        "PacketArrival": "emit_time_s src_cell dst_cell bits flow_id",
        "OutageEvent": "kind target_id t_start t_end rate_scale",
    }
    for name, attributes in fields.items():
        setattr(module, name, type(name, (), dict.fromkeys(attributes.split())))
    module._instances = []

    class Simulation:
        def __init__(self, *args):
            self.args = args
            module._instances.append(self)

    module.Simulation = Simulation
    return module


def test_binding_constructs_actual_typed_objects_and_runner_converts_inputs(monkeypatch):
    fake = _fake_core()
    monkeypatch.setitem(sys.modules, "_leo_core", fake)
    config = _config(scope="per_satellite", mode="frozen", satellites=3)
    bound = bind_config(config)
    assert isinstance(bound.sim_config, fake.SimConfig)
    assert isinstance(bound.sim_config.orbit, fake.OrbitConfig)
    assert len(bound.sim_config.links) == 3
    assert isinstance(bound.sim_config.links[0].rf, fake.RfParams)
    assert bound.sim_config.orbit.walker is fake.Walker.delta
    assert bound.learning_config.mode is fake.LearningMode.frozen
    assert bound.learning_config.model.scope is fake.AgentScope.per_satellite
    assert bound.routing_kind is fake.RoutingKind.learned

    from leo_fast import runner

    assert runner.convert_cells is convert_cells
    assert runner.convert_arrivals is convert_arrivals
    assert runner.convert_outages is convert_outages
    simulation = runner.create_simulation(
        bound,
        [(0, 0), {"lat_deg": 1, "lon_deg": 2}],
        [(0.0, 0, 1, 800, 7)],
        [{"kind": "gsl", "target_id": 1, "t_start": 0, "t_end": 0.01, "rate_scale": 1}],
    )
    assert isinstance(simulation, fake.Simulation)
    assert isinstance(simulation.args[1][0], fake.GroundPoint)
    assert isinstance(simulation.args[2][0], fake.PacketArrival)
    assert isinstance(simulation.args[3][0], fake.OutageEvent)

    with pytest.raises(ConfigError, match="unknown fields"):
        bind_config({"duration_s": 1, "bad_field": 3})
    with pytest.raises(ConfigError, match="outside the configured cells"):
        runner.create_simulation(bound, [(0, 0)], [(0, 0, 2, 800, 1)])
    with pytest.raises(ConfigError, match="missing fields"):
        runner.create_simulation(bound, [{"lat_deg": 0}], [(0, 0, 0, 800, 1)])
    with pytest.raises(ConfigError, match="unknown fields"):
        bind_config({"orbit": {"satellites": 3, "custom": 1}})


@native_required
def test_native_packet_trace_fast_path_and_strict_fallback():
    import _leo_core
    from leo_fast.runner import create_simulation

    rows = [
        {"emit_time_s": 0.0, "src_cell": 0, "dst_cell": 1, "bits": 800, "flow_id": 1},
        (0.01, 1, 0, 1200, 2),
        [0.02, 0, 1, 1600, 3],
    ]
    trace = convert_arrivals(rows, cell_count=2, core=_leo_core)
    assert isinstance(trace, _leo_core.PacketTrace)
    assert len(trace) == 3
    assert trace[0].emit_time_s == 0.0 and trace[0].bits == 800 and trace[0].flow_id == 1
    assert trace[-1].emit_time_s == 0.02 and trace[-1].dst_cell == 1 and trace[-1].flow_id == 3
    assert [pkt.flow_id for pkt in trace] == [1, 2, 3]

    # Malformed rows must fall back cleanly and preserve strict ConfigError checks.
    bad_cases = [
        ([{"emit_time_s": float("nan"), "src_cell": 0, "dst_cell": 1, "bits": 800, "flow_id": 1}], "finite"),
        ([{"emit_time_s": -0.1, "src_cell": 0, "dst_cell": 1, "bits": 800, "flow_id": 1}], ">= 0"),
        ([{"emit_time_s": 0.0, "src_cell": True, "dst_cell": 1, "bits": 800, "flow_id": 1}], "unsigned integer"),
        ([{"emit_time_s": 0.0, "src_cell": 0, "dst_cell": 2, "bits": 800, "flow_id": 1}], "outside the configured cells"),
        ([{"emit_time_s": 0.0, "src_cell": 0, "dst_cell": 1, "bits": 0, "flow_id": 1}], "> 0"),
        ([{"emit_time_s": 0.0, "src_cell": 0, "dst_cell": 1, "bits": 800}], "missing fields"),
        ([{"emit_time_s": 0.0, "src_cell": 0, "dst_cell": 1, "bits": 800, "flow_id": 1, "extra": 0}], "unknown fields"),
        ([(0.0, 0, 1, 800)], "must be"),
    ]
    for bad_rows, pattern in bad_cases:
        with pytest.raises(ConfigError, match=pattern):
            convert_arrivals(bad_rows, cell_count=2, core=_leo_core)

    # Simulation constructed via PacketTrace must match list[PacketArrival] identically.
    raw = _config(observation="flat_mean", mode="off")
    raw["routing"] = "shortest_hop"
    bound = bind_config(raw)
    cells = convert_cells([(0.0, 0.0), (1.0, 1.0)], core=_leo_core)
    sim_fast = create_simulation(bound, [(0.0, 0.0), (1.0, 1.0)], rows)
    sim_fast.run_until(bound.sim_config.duration_s)
    summary_fast = sim_fast.finalize()

    list_arrivals = [
        _leo_core.PacketArrival(0.0, 0, 1, 800, 1),
        _leo_core.PacketArrival(0.01, 1, 0, 1200, 2),
        _leo_core.PacketArrival(0.02, 0, 1, 1600, 3),
    ]
    sim_list = _leo_core.Simulation(
        bound.sim_config, cells, list_arrivals, [], bound.routing_kind, bound.learning_config
    )
    sim_list.run_until(bound.sim_config.duration_s)
    summary_list = sim_list.finalize()
    assert summary_fast.keys() == summary_list.keys()
    for key, fast_val in summary_fast.items():
        list_val = summary_list[key]
        if isinstance(fast_val, float) and np.isnan(fast_val):
            assert isinstance(list_val, float) and np.isnan(list_val), key
        else:
            assert fast_val == list_val, key


def test_runner_schedules_per_satellite_replay_and_partial_sync():
    from leo_fast.runner import train_until_done

    class FakeTrainer:
        mode = "train"
        scope = "per_satellite"
        batch_size = 4

        def __init__(self):
            self.trained = []
            self.synced = []

        def export_flat_weights(self, sat_ids=None):
            return np.asarray([] if sat_ids is not None else [[0.0]], dtype=np.float32)

        def train_step(self, batch, agent=0):
            assert batch == {"agent": agent}
            self.trained.append(agent)
            return 0.0

    class FakeSimulation:
        def __init__(self):
            self.ready = [[1, 2], [3]]
            self.syncs = []

        def sync_weights(self, weights, sat_ids=()):
            self.syncs.append(list(sat_ids))

        def done(self):
            return not self.ready

        def run_until_train_ready(self):
            return self.ready.pop(0) if self.ready else []

        def sample_replay(self, agent, count):
            assert count == 4
            return {"agent": agent}

        def finalize(self):
            return {"ok": True}

    simulation = FakeSimulation()
    trainer = FakeTrainer()
    assert train_until_done(simulation, trainer) == {"ok": True}
    assert trainer.trained == [1, 2, 3]
    assert simulation.syncs == [[], [1], [2], [3]]


@torch_required
def test_per_satellite_target_cadence_is_isolated(monkeypatch):
    import torch

    torch.set_num_threads(1)
    import leo_fast.trainer as trainer_module
    from leo_fast.trainer import PyTorchDDQNTrainer

    monkeypatch.setattr(trainer_module, "_TARGET_UPDATE_INTERVAL", 2)
    trainer = PyTorchDDQNTrainer(
        _config(scope="per_satellite", mode="train", satellites=2), device="cpu"
    )
    target_zero_before = trainer._target[0].flat_tensor().detach().clone()
    target_one_before = trainer._target[1].flat_tensor().detach().clone()
    online_one = trainer._online[1].flat_tensor().detach().clone()
    online_one[0] += 0.25
    trainer._online[1].load_flat(online_one)
    assert not torch.equal(trainer._target[1].flat_tensor(), online_one)
    assert trainer.train_counts == (0, 0)
    assert trainer.target_update_counts == (0, 0)

    batch = {
        "states": np.zeros((1, 14), dtype=np.float32),
        "next_states": np.zeros((1, 14), dtype=np.float32),
        "rewards": np.asarray([1.0], dtype=np.float32),
        "actions": np.asarray([0], dtype=np.uint8),
        "dones": np.asarray([0], dtype=np.uint8),
        "next_legal": np.asarray([[1, 1, 1, 1, 1]], dtype=np.uint8),
    }
    trainer.train_step(batch, agent=0)
    trainer.train_step(batch, agent=0)

    assert trainer.train_counts == (2, 0)
    assert trainer.target_update_counts == (2, 0)
    assert not torch.equal(trainer._target[0].flat_tensor(), target_zero_before)
    assert torch.equal(trainer._target[1].flat_tensor(), target_one_before)


@torch_required
def test_per_satellite_distinct_rows_checkpoint_reload_and_atomic_rejection(tmp_path, monkeypatch):
    import torch

    torch.set_num_threads(1)
    from leo_fast.trainer import PyTorchDDQNTrainer

    trainer = PyTorchDDQNTrainer(
        _config(scope="per_satellite", mode="frozen", satellites=4), device="cpu"
    )
    weights = trainer.export_flat_weights()
    assert weights.shape[0] == 4
    assert np.isfinite(weights).all()
    assert len({weights[row].tobytes() for row in range(4)}) == 4

    checkpoint = tmp_path / "policy.pt"
    trainer.save_checkpoint(checkpoint)
    restored = PyTorchDDQNTrainer(
        _config(scope="per_satellite", mode="frozen", satellites=4), device="cpu"
    )
    restored.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(restored.export_flat_weights(), weights)
    assert restored.train_counts == (0, 0, 0, 0)
    assert restored.target_update_counts == (0, 0, 0, 0)
    for agent in range(4):
        assert torch.equal(
            restored._online[agent].flat_tensor(), restored._target[agent].flat_tensor()
        )
    probe = np.random.default_rng(9).normal(size=(4, 14)).astype(np.float32)
    np.testing.assert_array_equal(
        restored.q_values(probe, np.arange(4)), trainer.q_values(probe, np.arange(4))
    )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["weights"] = payload["weights"][:-1]
    invalid = tmp_path / "missing-row.pt"
    torch.save(payload, invalid)
    before = restored.export_flat_weights()
    with pytest.raises(ValueError, match="shape"):
        restored.load_checkpoint(invalid)
    np.testing.assert_array_equal(restored.export_flat_weights(), before)

    larger = PyTorchDDQNTrainer(
        _config(scope="per_satellite", mode="frozen", satellites=6), device="cpu"
    )
    with pytest.raises(ValueError, match="checkpoint satellites"):
        larger.load_checkpoint(checkpoint)

    transactional = PyTorchDDQNTrainer(
        _config(scope="per_satellite", mode="train", satellites=4), device="cpu"
    )
    state_before = transactional._state
    weights_before = transactional.export_flat_weights()

    def fail_optimizer_construction(*args, **kwargs):
        raise RuntimeError("injected optimizer construction failure")

    monkeypatch.setattr(torch.optim, "Adam", fail_optimizer_construction)
    with pytest.raises(RuntimeError, match="injected"):
        transactional.load_checkpoint(checkpoint, legacy_warm_start=True)
    assert transactional._state is state_before
    np.testing.assert_array_equal(transactional.export_flat_weights(), weights_before)


@torch_required
def test_masks_terminal_without_nan_and_nonterminal_no_legal_rejected():
    import torch

    from leo_fast.models import greedy_actions

    q = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5]], dtype=torch.float32)
    no_legal = torch.zeros((1, 5), dtype=torch.bool)
    actions = greedy_actions(q, no_legal, terminal=[True])
    assert actions.tolist() == [-1]
    assert np.isfinite(q.numpy()).all()
    with pytest.raises(ValueError, match="nonterminal"):
        greedy_actions(q, no_legal)
    legal = torch.tensor([[1, 0, 1, 1, 0]], dtype=torch.bool)
    assert greedy_actions(q, legal).tolist() == [3]


@torch_required
def test_shared_ddqn_training_tiny_batch_rejects_frozen_and_bad_masks():
    import torch

    torch.set_num_threads(1)
    from leo_fast.trainer import PyTorchDDQNTrainer

    trainer = PyTorchDDQNTrainer(_config(scope="shared", mode="train"), device="cpu")
    assert trainer.export_flat_weights().shape[0] == 1
    count = 4
    batch = {
        "states": np.zeros((count, 14), dtype=np.float32),
        "next_states": np.zeros((count, 14), dtype=np.float32),
        "rewards": np.array([1, 1, 0.5, -1], dtype=np.float32),
        "actions": np.array([0, 1, 2, 3], dtype=np.uint8),
        "dones": np.array([0, 1, 1, 0], dtype=np.uint8),
        "next_legal": np.array(
            [
                [1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [1, 0, 1, 0, 1],
            ],
            dtype=np.uint8,
        ),
    }
    before = trainer.export_flat_weights()
    loss = trainer.train_step(batch, agent=0)
    assert np.isfinite(loss)
    after = trainer.export_flat_weights()
    assert not np.array_equal(before, after)
    assert trainer.train_counts == (1,)
    assert trainer.target_update_counts == (0,)

    bad = dict(batch)
    bad["dones"] = np.zeros(count, dtype=np.uint8)
    with pytest.raises(ValueError, match="nonterminal"):
        trainer.train_step(bad)

    frozen = PyTorchDDQNTrainer(_config(scope="shared", mode="frozen"), device="cpu")
    with pytest.raises(RuntimeError, match="frozen"):
        frozen.train_step(batch)


@torch_required
@pytest.mark.parametrize("routing", ["learned", "primal_cvar"])
def test_gat_checkpoint_requires_matching_observation_semantics(routing, tmp_path):
    import torch
    from leo_fast.trainer import PrimalCVaRTrainer, PyTorchDDQNTrainer

    raw = _config(observation="gat", mode="frozen")
    raw["routing"] = routing
    trainer_cls = PrimalCVaRTrainer if routing == "primal_cvar" else PyTorchDDQNTrainer
    trainer = trainer_cls(raw, device="cpu")
    current = tmp_path / "current.pt"
    trainer.save_checkpoint(current)
    trainer.load_checkpoint(current)

    payload = torch.load(current, map_location="cpu", weights_only=True)
    payload["model"].pop("observation_semantics")
    legacy = tmp_path / "legacy.pt"
    torch.save(payload, legacy)
    with pytest.raises(ValueError, match="checkpoint (GAT observation semantics|model structure)"):
        trainer.load_checkpoint(legacy)


@torch_required
def test_gat_forward_greedy_and_one_training_update():
    import torch

    torch.set_num_threads(1)
    from leo_fast.models import GATQNetwork, greedy_actions
    from leo_fast.trainer import PyTorchDDQNTrainer

    trainer = PyTorchDDQNTrainer(
        _config(scope="shared", observation="gat", mode="train"), device="cpu"
    )
    network = trainer._online[0]
    assert isinstance(network, GATQNetwork)
    assert tuple(network.node_w.shape) == (4, 18)
    assert tuple(network.wh.shape) == (2, 2, 4)
    assert tuple(network.w1.shape) == (4, 4 * 4 + 10)
    names = [name for name, _ in network.flat_shapes()]
    assert names == [
        "node_w", "node_b", "wh", "a_src", "a_dst", "self_w", "self_b",
        "w1", "b1", "w2", "b2", "w3", "b3",
    ]

    observations = np.zeros((2, 1738), dtype=np.float32)
    observations[:, : 32 * 18].reshape(2, 32, 18)[:, :, 7] = 1
    observations[:, 32 * 18 : 32 * 18 + 32 * 32].reshape(2, 32, 32)[
        :, np.arange(3), (np.arange(3) + 1) % 3
    ] = 1
    observations[:, 1600:1728].reshape(2, 4, 32)[:, :, :3] = 1
    q_values = trainer.q_values(observations, np.zeros(2, dtype=np.int64))
    assert np.isfinite(q_values).all()
    legal = np.ones((2, 5), dtype=np.bool_)
    legal[:, 0] = False
    actions = greedy_actions(q_values, legal)
    expected = np.argmax(np.where(legal, q_values, -np.inf), axis=1)
    np.testing.assert_array_equal(actions, expected)

    count = 3
    states = np.zeros((count, 1738), dtype=np.float32)
    states[:, : 32 * 18].reshape(count, 32, 18)[:, :, 7] = 1
    states[:, 1600:1728].reshape(count, 4, 32)[:, :, :3] = 1
    batch = {
        "states": states,
        "next_states": states.copy(),
        "rewards": np.array([1, 0, -1], dtype=np.float32),
        "actions": np.array([1, 2, 3], dtype=np.uint8),
        "dones": np.array([0, 1, 0], dtype=np.uint8),
        "next_legal": np.array(
            [[1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]],
            dtype=np.uint8,
        ),
    }
    loss = trainer.train_step(batch, agent=0)
    assert np.isfinite(loss)


@native_required
@pytest.mark.filterwarnings(
    "error:The given NumPy array is not writable.*:UserWarning"
)
@pytest.mark.parametrize(
    ("arm", "routing", "mode", "scope", "observation"),
    [
        ("sp", "shortest_hop", "off", "shared", "flat_mean"),
        ("bp", "backpressure", "off", "shared", "flat_mean"),
        ("shared_mlp", "learned", "train", "shared", "flat_mean"),
        ("per_satellite_mlp", "learned", "train", "per_satellite", "flat_mean"),
        ("per_satellite_gat", "learned", "train", "per_satellite", "gat"),
    ],
)
def test_actual_native_tiny_end_to_end_arms(
    arm, routing, mode, scope, observation, tmp_path
):
    import _leo_core as core

    if getattr(core, "contract_only", False):
        pytest.skip("Phase 1 contract stub has no Simulation implementation")
    from leo_fast.runner import create_simulation, train_until_done
    from leo_fast.trainer import PyTorchDDQNTrainer

    satellites = 12 if scope == "per_satellite" else 3
    config = _config(scope=scope, observation=observation, mode=mode, satellites=satellites)
    config["duration_s"] = 0.02
    config["orbit"].update(
        {
            "max_isl_intra_km": 0.001,
            "max_isl_inter_km": 0.001,
        }
    )
    config["control"]["enabled"] = False
    config["control"]["vis_k"] = 1
    config["routing"] = routing
    config["learning"].update(
        {
            "replay_capacity_per_agent": 4,
            "batch_size": 1,
            "train_every": 1,
        }
    )
    cells = [(0.0, 0.0), (0.001, -0.001)]
    trace = [(0.0, 0, 1, 800, 0), (0.001, 1, 0, 800, 1)]

    simulation = create_simulation(config, cells, trace)
    assert type(simulation) is core.Simulation
    trainer = None
    if mode == "train":
        trainer = PyTorchDDQNTrainer(config, device="cpu")
        assert type(trainer) is PyTorchDDQNTrainer
        summary = train_until_done(simulation, trainer)
    else:
        simulation.run_until(config["duration_s"])
        summary = simulation.finalize()

    ledger = summary["ledger"]
    assert summary["decisions"] > 0
    assert ledger["emitted_packets"] == 2
    assert ledger["emitted_bits"] == 1600
    assert sum(ledger["packets"]) == ledger["emitted_packets"]
    assert sum(ledger["bits"]) == ledger["emitted_bits"]
    assert ledger["packets"][0] == 2
    assert ledger["bits"][0] == 1600

    if trainer is not None:
        updates = sum(trainer.train_counts)
        assert summary["transitions"] == 2
        assert updates == 2
        assert summary["training_batches"] == updates
        expected_rows = 1 if scope == "shared" else satellites
        trained_weights = trainer.export_flat_weights()
        assert trained_weights.shape[0] == expected_rows
        if scope == "per_satellite":
            assert trained_weights.shape == (satellites, trainer.weight_stride)
            update_counts_before_transport = trainer.train_counts
            checkpoint = tmp_path / f"{arm}.pt"
            trainer.save_checkpoint(checkpoint)
            frozen_config = copy.deepcopy(config)
            frozen_config["learning"]["mode"] = "frozen"
            frozen = PyTorchDDQNTrainer(frozen_config, device="cpu")
            frozen.load_checkpoint(checkpoint)
            restored_weights = frozen.export_flat_weights()
            assert restored_weights.shape == (satellites, trainer.weight_stride)
            np.testing.assert_array_equal(restored_weights, trained_weights)
            assert trainer.train_counts == update_counts_before_transport
            assert frozen.train_counts == (0,) * satellites

            samples = 10
            rng = np.random.default_rng(9)
            sat_ids = rng.choice(satellites, size=samples, replace=False)
            if observation == "gat":
                probe = np.zeros((samples, 1738), dtype=np.float32)
                nodes = probe[:, : 32 * 18].reshape(samples, 32, 18)
                nodes[:, :, :7] = rng.uniform(-0.2, 0.2, size=(samples, 32, 7))
                nodes[:, :, 7] = 1.0
                probe[:, 1600:1728].reshape(samples, 4, 32)[:, :, 0] = 1.0
                probe[:, 1728:] = rng.uniform(-0.1, 0.1, size=(samples, 10))
            else:
                probe = rng.uniform(-0.25, 0.25, size=(samples, 14)).astype(np.float32)
            q_trained = trainer.q_values(probe, sat_ids)
            q_frozen = frozen.q_values(probe, sat_ids)
            assert np.max(np.abs(q_frozen - q_trained)) < 1e-5

            frozen_simulation = create_simulation(frozen_config, cells, trace)
            frozen_summary = train_until_done(frozen_simulation, frozen)
            assert frozen_summary["decisions"] > 0
            assert frozen_summary["ledger"]["packets"][0] == 2
            assert frozen_summary["transitions"] == frozen_summary["training_batches"] == 0
            assert frozen.train_counts == (0,) * satellites
            np.testing.assert_array_equal(frozen.export_flat_weights(), trained_weights)
            assert trainer.train_counts == update_counts_before_transport
    else:
        assert summary["training_batches"] == 0
        assert summary["transitions"] == 0
    assert summary["control"]["generated"] == 0


@native_required
def test_shared_checkpoint_transfers_to_larger_native_constellation(tmp_path):
    import _leo_core as core

    if getattr(core, "contract_only", False):
        pytest.skip("Phase 1 contract stub has no Simulation implementation")
    from leo_fast.runner import create_simulation, train_until_done
    from leo_fast.trainer import PyTorchDDQNTrainer

    source = PyTorchDDQNTrainer(_config(scope="shared", mode="train", satellites=3))
    weights = source.export_flat_weights()
    checkpoint = tmp_path / "shared.pt"
    source.save_checkpoint(checkpoint)

    config = _config(scope="shared", mode="frozen", satellites=6)
    trainer = PyTorchDDQNTrainer(config, device="cpu")
    trainer.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(trainer.export_flat_weights(), weights)
    probe = np.random.default_rng(14).normal(size=(1, 14)).astype(np.float32)
    np.testing.assert_array_equal(trainer.q_values(probe, [5]), source.q_values(probe, [2]))

    simulation = create_simulation(config, [(0, 0), (1, 1)], [(0, 0, 1, 800, 0)])
    summary = train_until_done(simulation, trainer)
    assert summary["ledger"]["emitted_packets"] == 1
    assert summary["decisions"] > 0
    assert summary["transitions"] == 0
    assert summary["training_batches"] == 0


@native_required
@torch_required
@pytest.mark.parametrize("routing", ["learned", "residual_bp", "primal_cvar"])
def test_hybrid_mounts_shared_checkpoints_and_delivers_without_compute(routing, tmp_path):
    from leo_fast.runner import TrainingRunner
    from leo_fast.trainer import PrimalCVaRTrainer, PyTorchDDQNTrainer

    config = _config(observation="gat", satellites=3)
    config["routing"] = routing
    config["learning"]["model"]["gat_layers"] = 2
    trainer_type = PrimalCVaRTrainer if routing == "primal_cvar" else PyTorchDDQNTrainer
    source = trainer_type(config, device="cpu")
    checkpoint = tmp_path / "source.pt"
    source.save_checkpoint(checkpoint)
    hybrid = validate_config(config)
    hybrid["orbit"]["satellites"] = 6
    hybrid["routing"] = "hybrid_table_dql"
    hybrid["routing_params"]["hybrid_residual_prior"] = routing == "residual_bp"
    hybrid["learning"]["mode"] = "frozen"
    hybrid["proc_delay_s"] = 0.1
    hybrid["control"]["enabled"] = False
    runner = TrainingRunner(
        hybrid, [(0, 0), (1, 1)], [(0, 0, 1, 800, 0), (0.003, 0, 1, 800, 1)],
        flow_classes=([0], [1]),
    )
    before = checkpoint.read_bytes()
    runner.trainer.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(runner.trainer.export_flat_weights(), source.export_flat_weights())
    summary = runner.run()
    assert summary["rl_fallback_rate"] == 0
    assert summary["proc_wait_p99_s"] == 0
    assert summary["elephant_delivery_rate"] == summary["mice_delivery_rate"] == 1
    assert summary["ledger"]["packets"][0] == 2
    assert summary["transitions"] == summary["training_batches"] == 0
    assert checkpoint.read_bytes() == before
