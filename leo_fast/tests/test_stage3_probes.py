"""Stage 3 falsification probe Python contract tests."""
from __future__ import annotations

import sys
import types

import pytest

from leo_fast.config import ConfigError, bind_config, validate_config
from leo_fast.ephemeris import TopologyData
from leo_fast.scenarios import ScenarioError, build_scenario


def _enum(name: str, **values: int):
    return type(name, (), values)


def _fake_binding(*, include_stage3: bool = False) -> types.ModuleType:
    module = types.ModuleType("_leo_core")
    module.Walker = _enum("Walker", delta=0, star=1)
    module.TopologyKind = _enum("TopologyKind", grid_4isl=0, brick_3isl=1)
    module.TieBreak = _enum("TieBreak", fixed=0, flow_hash=1, sida=2, random=3)
    module.DropPolicy = _enum("DropPolicy", drop_tail=0, head_drop=1)
    module.DecisionGranularity = _enum("DecisionGranularity", packet=0, flowlet=1)
    module.ControlTrigger = _enum("ControlTrigger", periodic=0, threshold_voi=1)
    module.PolicyMode = _enum("PolicyMode", q_greedy=0, stochastic_logits=1)
    module.RateModel = _enum("RateModel", constant=0, dvbs2x=1)
    module.OutageKind = _enum("OutageKind", isl=0, node=1, gsl=2)
    module.ObservationKind = _enum(
        "ObservationKind", neighbor_1hop=0, flat_mean=1, gat=2
    )
    module.RewardKind = _enum("RewardKind", queue=0, distance_progress=1)
    module.AgentScope = _enum("AgentScope", shared=0, per_satellite=1)
    module.LearningMode = _enum("LearningMode", off=0, train=1, frozen=2)
    module.RoutingKind = _enum(
        "RoutingKind",
        shortest_hop=0,
        shortest_delay=1,
        backpressure=2,
        oracle=3,
        learned=4,
        flowlet_ecmp=5,
        composite_spf=6,
        elb=7,
        dbpr=8,
        brace=9,
        llb=10,
        residual_bp=11,
        primal_cvar=12,
        hybrid_table_dql=13,
        skylink_mab=14,
        ddv=15,
        ti_lfa_srdt=16,
        dtdr=17,
    )
    if include_stage3:
        module.TabuHistoryMode = _enum("TabuHistoryMode", ring=0, full=1)
    fields = {
        "OrbitConfig": "satellites planes altitude_km inclination_deg epoch_s "
        "min_elevation_deg polar_lat_threshold_deg max_isl_intra_km "
        "max_isl_inter_km walker geometry_loss cross_seam_isl topology_kind",
        "RfParams": "frequency_hz bandwidth_hz max_ptx_w antenna_diameter_tx_m "
        "antenna_diameter_rx_m pointing_loss_db noise_figure_db "
        "noise_temperature_k min_rate_bps",
        "LinkConfig": "buffer_bits constant_bps rate_model rf drop_policy "
        "ecn_threshold_bits",
        "AccessConfig": "hysteresis_deg min_dwell_s handover_blackout_s "
        "sync_handover_interval_s",
        "ControlConfig": "interval_s ttl_s packet_bits vis_k enabled trigger "
        "queue_delta_ratio min_trigger_interval_s max_heartbeat_s "
        "use_orbital_target_fallback enable_ddv ddv_beta_q ddv_tau_max_s "
        "dtdr_avoid_ttl_s ddv_eta ddv_outage_jump_s",
        "SimConfig": "orbit links access control duration_s seed max_hops "
        "max_pending_events max_processed_events packet_pool_capacity tie_break "
        "granularity flowlet_gap_s flowlet_max_age_s "
        "flowlet_congestion_break_ratio flowlet_break_cooldown_s proc_delay_s "
        "proc_jitter_max_scale warmup_s filtered_fraction cvar_alpha "
        "dbpr_rect_box dbpr_progress_bits_per_km brace_kappa routing_params "
        "tabu_history_len flowlet_asymmetric_hysteresis "
        "flowlet_detour_break_occ flowlet_slope_break_occ "
        "flowlet_slope_break_thresh flowlet_detour_cooldown_s",
        "ModelConfig": "observation scope hidden1 hidden2 gat_hidden gat_heads "
        "policy_mode gat_layers edge_two_hop edge_kl_alpha edge_prior_floor "
        "edge_use_slack_and_slope edge_sibling_context",
        "RoutingParams": "hybrid_queue_threshold hybrid_residual_prior "
        "attempt_isl_admission multi_egress_anycast",
        "RewardConfig": "kind queue_weight queue_beta_per_s forward_penalty "
        "delivery_reward drop_reward progress_per_km",
        "LearningConfig": "model reward mode replay_capacity_per_agent "
        "batch_size train_every epsilon_start epsilon_end epsilon_decay_s "
        "unbounded_queue_norm_bits cost_norm_s residual_beta "
        "edge_outage_aware_reward",
    }
    if include_stage3:
        fields["ControlConfig"] += " canonical_peer_order ddv_local_queue_from_adv"
        fields["SimConfig"] += (
            " tabu_history_mode brace_history_len diag_track_packet_revisit"
        )
    for name, attributes in fields.items():
        setattr(
            module,
            name,
            type(name, (), dict.fromkeys(attributes.split(), None)),
        )
    return module


def _assert_reciprocal(slots) -> None:
    opposite = (1, 0, 3, 2)
    for satellite, row in enumerate(slots):
        for direction, peer in enumerate(row):
            if peer is not None:
                assert slots[peer][opposite[direction]] == satellite


def _edge_set(slots) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for satellite, row in enumerate(slots):
        for peer in row:
            if peer is not None:
                edges.add((min(satellite, peer), max(satellite, peer)))
    return edges


def test_port_permutation_is_reciprocal_distinct_and_physics_preserving():
    kwargs = dict(scale="tier1_66", seed=7, duration_s=0.2)
    base = build_scenario("S1_gravity_corridor", port_permutation_seed=0, **kwargs)
    permuted = {
        seed: build_scenario(
            "S1_gravity_corridor", port_permutation_seed=seed, **kwargs
        )
        for seed in (1, 2)
    }
    assert base.topology is None
    for seed, bundle in permuted.items():
        assert bundle.topology is not None
        assert bundle.topology.port_permutation_seed == seed
        assert bundle.config == base.config
        assert bundle.cities == base.cities
        assert bundle.ephemeris == base.ephemeris
        assert bundle.arrivals == base.arrivals
        assert bundle.outages == base.outages
        assert bundle.metadata["port_permutation_seed"] == seed
        slots = bundle.topology.to_slot_adjacency()
        _assert_reciprocal(slots)
        assert _edge_set(slots) == {
            (int(edge[0]), int(edge[1])) for edge in bundle.topology.edges
        }
        assert bundle.topology.base_slot_adjacency is not None
        _assert_reciprocal(bundle.topology.base_slot_adjacency)
        assert _edge_set(bundle.topology.base_slot_adjacency) == _edge_set(slots)
        assert slots != bundle.topology.base_slot_adjacency

    first = permuted[1].topology
    second = permuted[2].topology
    assert first is not None and second is not None
    assert first.edges == second.edges
    assert first.to_slot_adjacency() != second.to_slot_adjacency()
    assert first.to_slot_adjacency() != first.base_slot_adjacency
    assert second.to_slot_adjacency() != second.base_slot_adjacency
    assert first.as_mapping() != second.as_mapping()

    # A fresh TopologyData constructed from the same physical edges also
    # re-embeds them without changing the undirected adjacency.
    reembedded = TopologyData(
        satellites=first.satellites,
        edges=first.edges,
        max_degree=first.max_degree,
        max_range_km=first.max_range_km,
    ).to_slot_adjacency()
    _assert_reciprocal(reembedded)
    assert _edge_set(reembedded) == _edge_set(first.to_slot_adjacency())


def test_port_permutation_rejects_isl_outages_and_invalid_seed():
    with pytest.raises(ScenarioError, match="ISL outages"):
        build_scenario(
            "S6_outage_resilience",
            scale="tier1_66",
            seed=7,
            duration_s=5.0,
            failure_rate_per_s=0.5,
            random_target_count=1,
            port_permutation_seed=1,
        )
    with pytest.raises(ScenarioError, match="non-negative integer"):
        build_scenario(
            "S1_gravity_corridor",
            scale="tier1_66",
            seed=7,
            duration_s=0.2,
            port_permutation_seed=-1,
        )


def test_stage3_config_defaults_overrides_and_validation():
    defaults = validate_config({})
    assert defaults["diag_track_packet_revisit"] is False
    assert defaults["tabu_history_mode"] == "ring"
    assert defaults["brace_history_len"] == -1
    assert defaults["tabu_history_len"] == 0
    assert defaults["control"]["canonical_peer_order"] is False
    assert defaults["control"]["ddv_local_queue_from_adv"] is False

    configured = validate_config(
        {
            "diag_track_packet_revisit": True,
            "tabu_history_len": 8,
            "tabu_history_mode": "full",
            "brace_history_len": 8,
            "control": {
                "enabled": True,
                "canonical_peer_order": True,
                "ddv_local_queue_from_adv": True,
            },
        }
    )
    assert configured["diag_track_packet_revisit"] is True
    assert configured["tabu_history_len"] == 8
    assert configured["tabu_history_mode"] == "full"
    assert configured["brace_history_len"] == 8
    assert configured["control"]["canonical_peer_order"] is True
    assert configured["control"]["ddv_local_queue_from_adv"] is True

    with pytest.raises(ConfigError):
        validate_config({"tabu_history_len": 9})
    with pytest.raises(ConfigError):
        validate_config({"brace_history_len": 9})
    with pytest.raises(ConfigError):
        validate_config({"tabu_history_mode": "bogus"})
    with pytest.raises(ConfigError):
        validate_config(
            {
                "control": {
                    "enabled": False,
                    "ddv_local_queue_from_adv": True,
                }
            }
        )


def test_bind_config_legacy_fake_binding_optional_keys(monkeypatch):
    legacy = _fake_binding(include_stage3=False)
    monkeypatch.setitem(sys.modules, "_leo_core", legacy)
    bound = bind_config({})
    assert bound.normalized["tabu_history_mode"] == "ring"
    assert bound.normalized["brace_history_len"] == -1
    assert bound.normalized["diag_track_packet_revisit"] is False
    assert not hasattr(bound.sim_config, "tabu_history_mode")
    assert not hasattr(bound.sim_config, "brace_history_len")
    assert not hasattr(bound.sim_config, "diag_track_packet_revisit")
    assert not hasattr(bound.sim_config.control, "canonical_peer_order")
    assert not hasattr(bound.sim_config.control, "ddv_local_queue_from_adv")

    with pytest.raises(ConfigError, match="missing required attribute"):
        bind_config({"diag_track_packet_revisit": True})
    with pytest.raises(ConfigError, match="missing required attribute"):
        bind_config({"brace_history_len": 2})
    with pytest.raises(ConfigError, match="missing required enum TabuHistoryMode"):
        bind_config({"tabu_history_mode": "full"})
    with pytest.raises(ConfigError, match="missing required attribute"):
        bind_config({"control": {"canonical_peer_order": True}})
    with pytest.raises(ConfigError, match="missing required attribute"):
        bind_config({"control": {"ddv_local_queue_from_adv": True}})


def test_bind_config_stage3_fields_with_capable_binding(monkeypatch):
    capable = _fake_binding(include_stage3=True)
    monkeypatch.setitem(sys.modules, "_leo_core", capable)
    bound = bind_config(
        {
            "diag_track_packet_revisit": True,
            "tabu_history_len": 8,
            "tabu_history_mode": "full",
            "brace_history_len": 2,
            "control": {
                "enabled": True,
                "canonical_peer_order": True,
                "ddv_local_queue_from_adv": True,
            },
        }
    )
    assert bound.sim_config.diag_track_packet_revisit is True
    assert bound.sim_config.tabu_history_len == 8
    assert bound.sim_config.tabu_history_mode == capable.TabuHistoryMode.full
    assert bound.sim_config.brace_history_len == 2
    assert bound.sim_config.control.canonical_peer_order is True
    assert bound.sim_config.control.ddv_local_queue_from_adv is True


def test_port_permutation_preserves_walker_orbit_on_to_native():
    bundle = build_scenario(
        "S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=0.2,
        port_permutation_seed=2,
    )
    assert bundle.topology is not None
    assert bundle.topology.orbit == {
        "satellites": 66,
        "planes": 6,
        "topology_kind": "grid_4isl",
    }

    captured: dict[str, object] = {}

    class FakeTopology:
        def __init__(self, slots, orbit=None):
            captured["orbit"] = orbit
            self._slots = [tuple(row) for row in slots]
            self.size = len(self._slots)

        def neighbors(self, sat):
            return self._slots[sat]

    fake_core = _fake_binding(include_stage3=True)
    fake_core.Topology = FakeTopology
    bundle.topology.to_native(core=fake_core)
    orbit_obj = captured["orbit"]
    assert orbit_obj is not None
    assert orbit_obj.satellites == 66
    assert orbit_obj.planes == 6
    assert orbit_obj.topology_kind == fake_core.TopologyKind.grid_4isl

