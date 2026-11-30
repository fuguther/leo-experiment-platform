from types import SimpleNamespace

import pytest

from CODE.leo_sim import config, control, kernel
from CODE.leo_sim.rl.local_forward import (
    DIRS,
    EdgeReport,
    LocalForwardAdapter,
    LocalForwardView,
    Port,
    PortObservation,
    validate_adapter,
)


def _edge(peer=9, queue=0.0, work=0.0, propagation=0.0, hops=2):
    return EdgeReport(peer, queue, work, 1.0, propagation, hops)


def _sample(sample_id, generated_at, queue, *, received_at=None, expires_at=1.2,
            peer=9):
    return PortObservation(
        sample_id=sample_id,
        generated_at=generated_at,
        received_at=generated_at + 0.001 if received_at is None else received_at,
        expires_at=expires_at,
        reports=(_edge(peer, queue), None, None, None),
    )


def _port(peer, queue, reports=(), observations=(), hops=2, oracle=None,
          generated_at=None, received_at=None, horizon_pressure=0.0,
          horizon_work=0.0, horizon_origins=0):
    return Port(
        peer=peer, up=True, queue=queue, rate=1.0, propagation=0.0,
        generated_at=generated_at, received_at=received_at, expires_at=1.2,
        reports=tuple(reports), hops=hops, observations=tuple(observations),
        oracle_queue_packets=oracle, horizon_pressure=horizon_pressure,
        horizon_work=horizon_work, horizon_origins=horizon_origins,
    )


def _view(*, ports, legal=("N", "E"), shortest=("N", "E"), now=1.0, pid=7):
    return LocalForwardView(
        sat=1, now=now, pid=pid, src="src", dst="dst", emitted_at=0.9,
        bits=64_000, hops_taken=1, dst_features=(0.0, 0.0, 0.0),
        egress_count=2, ports=ports, legal=tuple(legal),
        shortest=tuple(shortest), base_order=tuple(legal),
        local_pressure=0.0, queue_capacity_packets=100.0,
    )


def _two_ports(north, east):
    return (north, _port(12, 0.0), east, _port(13, 0.0))


def _stale_cfg(**overrides):
    cfg = {
        "kind": "stale_same_info", "score_mode": "dyn_queue_advertised",
        "observation_age_ms": 0.0, "observation_age_tolerance_ms": 25.0,
        "age_source": "shadow_history", "age_fallback": "real_async",
        "detour_budget_hops": 0, "selection": "greedy", "capture": True,
        "queue_weight": 0.0, "backpressure_weight": 1.0,
        "work_weight": 0.0, "propagation_weight": 0.0,
    }
    cfg.update(overrides)
    return cfg


def test_stale_actor_selects_declared_age_and_records_real_aoi():
    ports = _two_ports(
        _port(10, 0.0, observations=(
            _sample("N-fresh", 0.999, 0.9, received_at=1.000, peer=10),
            _sample("N-50ms", 0.950, 0.1, peer=10),
            _sample("N-100ms", 0.900, 0.05, peer=10),
        )),
        _port(11, 0.0, observations=(
            _sample("E-fresh", 0.999, 0.1, received_at=1.000, peer=11),
            _sample("E-50ms", 0.950, 0.9, peer=11),
            _sample("E-100ms", 0.900, 0.95, peer=11),
        )),
    )
    view = _view(ports=ports)
    fresh = LocalForwardAdapter(_stale_cfg(observation_age_ms=0.0), seed=3)
    assert fresh.choose(view, decision_id=1) == "E"
    fresh_obs = fresh.decisions[0]["features"]["E"]["observation"]
    assert fresh_obs["sample_id"] == "E-fresh"
    assert fresh_obs["actual_age_s"] == pytest.approx(0.001)

    aged = LocalForwardAdapter(_stale_cfg(observation_age_ms=50.0), seed=3)
    assert aged.choose(view, decision_id=2) == "N"
    aged_obs = aged.decisions[0]["features"]["N"]["observation"]
    assert aged_obs["sample_id"] == "N-50ms"
    assert aged_obs["actual_age_s"] == pytest.approx(0.05)
    assert aged.audit()["stale_same_info"]["age_source_counts"] == {
        "shadow_history": 1}

    aged100 = LocalForwardAdapter(_stale_cfg(observation_age_ms=100.0), seed=3)
    assert aged100.choose(view, decision_id=2) == "N"
    aged100_obs = aged100.decisions[0]["features"]["N"]["observation"]
    assert aged100_obs["sample_id"] == "N-100ms"
    assert aged100_obs["actual_age_s"] == pytest.approx(0.1)


def test_stale_actor_falls_back_to_real_async_age_without_using_interval():
    ports = _two_ports(
        _port(10, 0.8, reports=(_edge(10, 0.9),), generated_at=0.5,
              received_at=0.55),
        _port(11, 0.8, reports=(_edge(11, 0.1),), generated_at=0.5,
              received_at=0.55),
    )
    adapter = LocalForwardAdapter(_stale_cfg(observation_age_ms=50.0), seed=5)
    assert adapter.choose(_view(ports=ports), decision_id=3) == "E"
    observation = adapter.decisions[0]["features"]["E"]["observation"]
    assert observation["source"] == "real_async"
    assert observation["fallback_reason"] == "no_valid_shadow_sample"
    assert observation["actual_age_s"] == pytest.approx(0.5)
    assert adapter.audit()["stale_same_info"]["age_fallback_counts"] == {
        "no_valid_shadow_sample": 1}


def test_explicit_privileged_fallback_is_counted_as_zero_aoi():
    ports = _two_ports(
        _port(10, 0.2, reports=(_edge(10, 0.8),), generated_at=0.5,
              received_at=0.55),
        _port(11, 0.2, reports=(_edge(11, 0.1),), generated_at=0.5,
              received_at=0.55),
    )
    adapter = LocalForwardAdapter(_stale_cfg(
        observation_age_ms=50.0, age_fallback="privileged_zero"), seed=5)
    assert adapter.choose(_view(ports=ports), decision_id=3) == "E"
    observation = adapter.decisions[0]["features"]["E"]["observation"]
    assert observation["source"] == "privileged_zero"
    audit = adapter.audit()["stale_same_info"]
    assert audit["privileged_zero_uses"] == 1
    assert audit["age_source_counts"] == {"privileged_zero": 1}


def test_detour_budget_is_cumulative_per_packet_and_zero_is_shortest_only():
    ports = _two_ports(
        _port(10, 0.0, reports=(_edge(10, 0.9),), hops=2),
        _port(11, 0.0, reports=(_edge(11, 0.1),), hops=3),
    )
    view = _view(ports=ports, shortest=("N",))

    shortest_only = LocalForwardAdapter(
        _stale_cfg(detour_budget_hops=0), seed=7)
    assert shortest_only.choose(view, decision_id=4) == "N"

    one_hop = LocalForwardAdapter(_stale_cfg(detour_budget_hops=1), seed=7)
    assert one_hop.choose(view, decision_id=5) == "E"
    assert one_hop.choose(view, decision_id=6) == "N"
    budget = one_hop.audit()["stale_same_info"]["packet_budgets"]["7"]
    assert budget["budget_hops"] == 1
    assert budget["spent_hops"] == 1
    assert budget["detour_decisions"] == 1
    assert budget["max_single_detour_hops"] == 1
    assert budget["decisions"] == 2


def test_analytical_bounded_random_stays_inside_budget_and_is_deterministic():
    ports = _two_ports(
        _port(10, 0.2, reports=(_edge(10, 0.8),), hops=2),
        _port(11, 0.8, reports=(_edge(11, 0.1),), hops=3),
    )
    cfg = _stale_cfg(
        score_mode="analytical_3feat", selection="bounded_random",
        detour_budget_hops=1, smoothing_alpha=0.5,
    )
    first = LocalForwardAdapter(cfg, seed=13)
    second = LocalForwardAdapter(cfg, seed=13)
    actions = [first.choose(_view(ports=ports, shortest=("N",)), 8) for _ in range(20)]
    replay = [second.choose(_view(ports=ports, shortest=("N",)), 8) for _ in range(20)]
    assert actions == replay
    assert set(actions) <= {"N", "E"}


def test_zero_aoi_requires_explicit_ideal_current_and_records_privilege():
    cfg = _stale_cfg(
        score_mode="zero_aoi", observation_age_ms=0.0,
        age_source="ideal_current")
    with pytest.raises(ValueError, match="ideal_current"):
        validate_adapter({**cfg, "age_source": "shadow_history"})
    validate_adapter({**_stale_cfg(), "age_source": "ideal_current"})

    ports = _two_ports(
        _port(10, 0.0, reports=(_edge(10, 0.9),), oracle=0, hops=2),
        _port(11, 0.0, reports=(_edge(11, 0.1),), oracle=100, hops=2),
    )
    adapter = LocalForwardAdapter(cfg, seed=17)
    assert adapter.choose(_view(ports=ports), decision_id=9) == "E"
    assert adapter.decisions[0]["features"]["E"]["peer_queue_fraction"] == \
        pytest.approx(0.1)
    assert adapter.audit()["stale_same_info"]["age_source_counts"] == {
        "ideal_current": 1}


class _Geometry:
    isl_available = lambda *_args: True
    isl_range_km = lambda *_args: 1000.0
    subpoint = lambda _self, sat, _now: (0.0, float(sat), 800.0)


def test_kernel_builds_bounded_shadow_history_and_excludes_future_arrival():
    sim = kernel.Kernel.__new__(kernel.Kernel)
    sim.env = SimpleNamespace(now=1.0)
    sim.cfg_links = {"isl_queue_bits": 100}
    sim.cfg_rt = {
        "policy": "hop", "ephemeris_egress_fallback": True,
        "local_forward_adapter": _stale_cfg(observation_age_ms=50.0),
    }
    sim._staged_policy = None
    sim.num_sats = 3
    sim.time_step = 0.05
    sim._planned_egress = {}
    sim.isl_rate_bps = 100
    sim._link_rate = lambda *_args, **_kwargs: 100
    sim.geometry = _Geometry()
    sim.endpoints = {"dest": SimpleNamespace(lat=0.0, lon=15.0)}
    sim._routing_reverse_adj = {0: [1], 1: [0, 2], 2: [1]}
    sim.isls = [
        {"N": SimpleNamespace(peer=1, data_bits=20, ctrl_bits=10, gen=1)},
        {},
        {},
    ]
    sim.caches = {0: control.LocalCache()}
    sim._serving_source = lambda *_args: [1]
    sim._packet_sector = lambda *_args: 0
    packet = SimpleNamespace(
        src="src", dst="dest", pid=1, bits=10, emitted_at=0.4, path=[0])

    def payload(queue):
        return {
            "serve_cells": ["dest"],
            "isl_queue_bits": {
                "N": {"peer": 2, "value": queue, "rate_bps": 100,
                      "work_ahead_bits_proxy": queue}},
            "isl_propagation_s": {"N": {"peer": 2, "value": 0.01}},
        }

    sim.caches[0].put(control.CacheEntry(1, payload(99), 0.80, 0.805, 1.2, 1))
    sim.caches[0].put(control.CacheEntry(1, payload(80), 0.90, 0.905, 1.2, 1))
    sim.caches[0].put(control.CacheEntry(1, payload(10), 0.95, 0.955, 1.2, 1))
    sim.caches[0].put(control.CacheEntry(1, payload(5), 0.99, 1.1, 1.2, 1))
    view = sim._local_forward_view(0, packet, ("N",), ("N",))
    samples = view.ports[DIRS.index("N")].observations
    assert [sample.sample_id for sample in samples] == [
        "1:0.900000000:0.905000000", "1:0.950000000:0.955000000"]
    assert samples[0].reports[0].queue == pytest.approx(0.8)
    assert samples[1].reports[0].queue == pytest.approx(0.1)


def test_ideal_current_kernel_reports_match_advertisement_fields_and_skip_history():
    sim = kernel.Kernel.__new__(kernel.Kernel)
    sim.env = SimpleNamespace(now=1.0)
    sim.cfg_links = {"isl_queue_bits": 100}
    sim.cfg_rt = {
        "policy": "hop", "ephemeris_egress_fallback": True,
        "local_forward_adapter": _stale_cfg(
            score_mode="zero_aoi", observation_age_ms=0.0,
            age_source="ideal_current", state_horizon_hops=2),
    }
    sim._staged_policy = None
    sim.num_sats = 3
    sim.time_step = 0.05
    sim._planned_egress = {}
    sim.isl_rate_bps = 100
    sim._link_rate = lambda *_args, **_kwargs: 100
    sim.geometry = _Geometry()
    sim.endpoints = {"dest": SimpleNamespace(lat=0.0, lon=15.0)}
    sim._routing_reverse_adj = {0: [1], 1: [0, 2], 2: [1]}
    sim.isls = [
        {"N": SimpleNamespace(sat=0, peer=1, data_bits=10, ctrl_bits=0,
                             current=None, gen=1)},
        {
            "N": SimpleNamespace(sat=1, peer=2, data_bits=20, ctrl_bits=0,
                                 current=None, gen=2),
            "E": SimpleNamespace(sat=1, peer=0, data_bits=40, ctrl_bits=0,
                                 current=None, gen=3),
        },
        {},
    ]
    sim.caches = {0: control.LocalCache()}
    sim._serving_source = lambda *_args: [1]
    sim._packet_sector = lambda *_args: 0
    packet = SimpleNamespace(
        src="src", dst="dest", pid=1, bits=10, emitted_at=0.4, path=[0])
    payload = {
        "serve_cells": ["dest"],
        "isl_queue_bits": {"N": {"peer": 2, "value": 90, "rate_bps": 100,
                                 "work_ahead_bits_proxy": 90}},
        "isl_propagation_s": {"N": {"peer": 2, "value": 0.01}},
    }
    sim.caches[0].put(control.CacheEntry(1, payload, 0.90, 0.905, 1.2, 1))
    view = sim._local_forward_view(0, packet, ("N",), ("N",))
    port = view.ports[DIRS.index("N")]
    assert port.observations == ()
    assert port.reports[0].peer == 2
    assert port.reports[0].queue == pytest.approx(0.2)
    assert port.reports[2].peer == 0
    assert port.reports[2].queue == pytest.approx(0.4)
    assert port.horizon_pressure == pytest.approx(0.4)
    assert port.horizon_work == pytest.approx(0.4)
    assert port.horizon_origins == 2


def test_audit_histograms_work_without_capture_and_allow_none_decision_id():
    ports = _two_ports(
        _port(10, 0.0, observations=(
            _sample("N-50ms", 0.950, 0.9, peer=10),
        )),
        _port(11, 0.0, observations=(
            _sample("E-50ms", 0.950, 0.1, peer=11),
        )),
    )
    adapter = LocalForwardAdapter(_stale_cfg(
        capture=False, observation_age_ms=50.0), seed=21)
    assert adapter.choose(_view(ports=ports), decision_id=None) == "E"
    assert adapter.decisions == []
    audit = adapter.audit()["stale_same_info"]
    assert audit["age_histogram_5ms"]["candidate"]["50"] == 2
    assert audit["age_histogram_5ms"]["chosen"]["50"] == 1
    assert audit["decision_buckets_20ms"]["1000"]["decisions"] == 1
    assert audit["decision_buckets_20ms"]["1000"]["chosen_peer_counts"] == {
        "11": 1}


def test_no_age_counts_are_collected_without_capture_rows():
    ports = _two_ports(
        _port(10, 0.0, reports=(_edge(10, 0.9),)),
        _port(11, 0.0, reports=(_edge(11, 0.1),)),
    )
    adapter = LocalForwardAdapter(_stale_cfg(
        capture=False, observation_age_ms=100.0), seed=21)
    assert adapter.choose(_view(ports=ports), decision_id=None) == "E"
    audit = adapter.audit()["stale_same_info"]
    assert audit["no_age_counts"] == {"chosen": 1, "candidate": 2}
    assert audit["age_histogram_5ms"] == {"chosen": {}, "candidate": {}}


def test_config_accepts_fixed_schedule_and_rejects_event_adverts_for_shadow():
    raw = {
        "routing": {
            "ephemeris_egress_fallback": True,
            "local_forward_adapter": _stale_cfg(observation_age_ms=50.0),
        },
        "control_plane": {"vis_k": 1, "event_advert_enabled": False},
    }
    resolved = config.resolve_config(raw)
    assert resolved["config"]["routing"]["local_forward_adapter"]["kind"] == \
        "stale_same_info"
    with pytest.raises(config.ConfigError, match="fixed periodic"):
        config.resolve_config({
            **raw,
            "control_plane": {
                "vis_k": 1, "event_advert_enabled": True,
                "event_advert_min_interval_s": 0.1,
            },
        })


def _primal_queue_sim(*, fallback="strict"):
    sim = kernel.Kernel.__new__(kernel.Kernel)
    sim.env = SimpleNamespace(now=1.0)
    sim.cfg_links = {"isl_queue_bits": 100}
    sim.cfg_learning = {
        "queue_observation_source": "arrived_history",
        "queue_observation_age_ms": 50.0,
        "queue_observation_band_ms": 50.0,
        "queue_observation_fallback": fallback,
    }
    sim.cfg_rt = {
        "policy": "hop", "ephemeris_egress_fallback": True,
        "contract": "PRIMAL",
    }
    sim._staged_policy = None
    sim.num_sats = 3
    sim.time_step = 0.05
    sim._planned_egress = {}
    sim.isl_rate_bps = 100
    sim._link_rate = lambda *_args, **_kwargs: 100
    sim.geometry = _Geometry()
    sim.endpoints = {"dest": SimpleNamespace(lat=0.0, lon=15.0)}
    sim._routing_reverse_adj = {0: [1], 1: [0, 2], 2: [1]}
    sim.isls = [
        {"N": SimpleNamespace(peer=1, data_bits=30, ctrl_bits=0, gen=1)},
        {},
        {},
    ]
    sim.caches = {0: control.LocalCache()}
    sim._serving_source = lambda *_args: [1]
    sim._packet_sector = lambda *_args: 0
    sim._primal_queue_observation_stats = {
        "requests": 0, "observations": 0, "in_band": 0,
        "missing_history": 0, "latest_arrived_fallback": 0,
        "strict_miss": 0, "by_direction": {d: 0 for d in DIRS},
        "age_histogram_5ms": {},
    }
    return sim


def _primal_payload(queue):
    return {
        "serve_cells": ["dest"],
        "isl_queue_bits": {
            "N": {"peer": 1, "value": queue, "rate_bps": 100,
                  "work_ahead_bits_proxy": queue}},
        "isl_propagation_s": {"N": {"peer": 1, "value": 0.01}},
    }


def test_primal_queue_history_replaces_only_advertised_queue_and_keeps_50_fields():
    from CODE.leo_sim.rl.local_forward import primal_observation

    sim = _primal_queue_sim()
    sim.caches[0].put(control.CacheEntry(
        1, _primal_payload(90), 0.95, 0.955, 1.2, 1))
    sim.caches[0].put(control.CacheEntry(
        1, _primal_payload(10), 0.99, 0.991, 1.2, 1))
    packet = SimpleNamespace(
        src="src", dst="dest", pid=1, bits=10, emitted_at=0.4, path=[0])
    view = sim._local_forward_view(0, packet, ("N",), ("N",))
    port = view.ports[DIRS.index("N")]
    assert port.queue_observation is not None
    assert port.queue_observation.generated_at == pytest.approx(0.95)
    assert port.reports[0].queue == pytest.approx(0.1)
    assert port.queue_observation.reports[0].queue == pytest.approx(0.9)
    obs = primal_observation(view)
    assert obs.shape == (50,)
    # 16 own-state fields then advertised queue/work/age/received for N.
    assert obs[16] == pytest.approx(0.9)
    assert obs[18] == pytest.approx(0.25)
    assert sim._primal_queue_observation_stats["in_band"] == 1
    assert sim._primal_queue_observation_stats["latest_arrived_fallback"] == 0


def test_primal_queue_history_strict_mode_refuses_current_substitution():
    sim = _primal_queue_sim()
    sim.caches[0].put(control.CacheEntry(
        1, _primal_payload(90), 0.99, 0.991, 1.2, 1))
    packet = SimpleNamespace(
        src="src", dst="dest", pid=1, bits=10, emitted_at=0.4, path=[0])
    with pytest.raises(kernel.KernelError, match="no arrived sample"):
        sim._local_forward_view(0, packet, ("N",), ("N",))


def test_primal_queue_history_missing_mode_is_explicit_and_never_uses_current():
    from CODE.leo_sim.rl.local_forward import primal_observation

    sim = _primal_queue_sim(fallback="missing")
    sim.caches[0].put(control.CacheEntry(
        1, _primal_payload(90), 0.99, 0.991, 1.2, 1))
    packet = SimpleNamespace(
        src="src", dst="dest", pid=1, bits=10, emitted_at=0.4, path=[0])
    view = sim._local_forward_view(0, packet, ("N",), ("N",))
    port = view.ports[DIRS.index("N")]
    assert port.queue_observation is None
    assert port.queue_observation_missing is True
    obs = primal_observation(view)
    # 16 own-state fields followed by advertised queue/work/age/received.
    assert obs[16] == pytest.approx(0.0)
    assert obs[17] == pytest.approx(0.0)
    assert obs[18] == pytest.approx(1.0)
    assert obs[19] == pytest.approx(0.0)
    stats = sim._primal_queue_observation_stats
    assert stats["requests"] == 1
    assert stats["missing_history"] == 1
    assert stats["observations"] == 0
    assert stats["in_band"] == 0


def test_primal_queue_history_config_is_optional_and_fair_source_only():
    raw = {
        "routing": {
            "policy": "hop", "learning_enabled": True, "contract": "PRIMAL",
        },
        "control_plane": {
            "enabled": True, "vis_k": 1, "event_advert_enabled": False},
        "learning": {
            "algorithm": "primal_cvar", "mode": "train",
            "reward": "delivery_indicator_v1", "gamma": 1.0,
            "risk_objective": "queue_delay_cvar",
            "lambda_init": 1.0, "dual_lr": 0.0,
            "queue_observation_source": "arrived_history",
            "queue_observation_age_ms": 50.0,
            "queue_observation_band_ms": 50.0,
            "queue_observation_fallback": "strict",
        },
    }
    resolved = config.resolve_config(raw)["config"]
    assert resolved["learning"]["queue_observation_age_ms"] == 50.0
    missing_raw = {
        **raw,
        "learning": {
            **raw["learning"],
            "queue_observation_fallback": "missing",
        },
    }
    assert config.resolve_config(missing_raw)["config"]["learning"][
        "queue_observation_fallback"] == "missing"
    with pytest.raises(config.ConfigError, match="arrived_history"):
        config.resolve_config({
            **raw,
            "learning": {
                **raw["learning"],
                "queue_observation_source": "ideal_current",
            },
        })


def test_random_two_choice_ewma_hysteresis_stays_inside_two_hops():
    ports = _two_ports(
        _port(10, 0.2, reports=(_edge(10, 0.8),), hops=2),
        _port(11, 0.8, reports=(_edge(11, 0.1),), hops=4),
    )
    cfg = _stale_cfg(
        selection="random_two_choice", detour_budget_hops=2,
        queue_weight=1.0, ewma_alpha=0.3,
        hysteresis_improvement=0.15, hysteresis_min_gap_s=0.05,
    )
    adapter = LocalForwardAdapter(cfg, seed=23)
    actions = [adapter.choose(_view(ports=ports, shortest=("N",)), 30 + i)
               for i in range(8)]
    assert set(actions) <= {"N", "E"}
    assert adapter.audit()["stale_same_info"]["packet_budgets"]["7"][
        "spent_hops"] <= 2
    assert all("ewma_cost" in adapter.decisions[i]["features"][d]
               for i, d in enumerate(actions))


def test_brace_slow_floor_and_fast_queue_reweight_are_explicit():
    ports = _two_ports(
        _port(10, 0.0, reports=(_edge(10, 0.0),), hops=2),
        _port(11, 0.9, reports=(_edge(11, 0.9),), hops=2),
    )
    cfg = _stale_cfg(
        selection="brace", detour_budget_hops=2,
        queue_weight=0.0, backpressure_weight=0.0, hop_penalty=0.0,
        brace_kappa=128.0, brace_floor=1e-8, brace_slow_period_s=0.5,
    )
    adapter = LocalForwardAdapter(cfg, seed=29)
    action = adapter.choose(_view(ports=ports), decision_id=31)
    features = adapter.decisions[0]["features"]
    assert action in {"N", "E"}
    assert sum(f["brace_base_weight"] for f in features.values()) == pytest.approx(1.0)
    assert adapter.decisions[0]["probability"]["N"] > \
        adapter.decisions[0]["probability"]["E"]


def test_stateless_llb_ignores_queue_and_persistent_flow_state():
    ports = _two_ports(
        _port(10, 0.99, reports=(_edge(10, 0.99),), hops=2),
        _port(11, 0.01, reports=(_edge(11, 0.01),), hops=2),
    )
    cfg = _stale_cfg(selection="stateless_llb", detour_budget_hops=2)
    first = LocalForwardAdapter(cfg, seed=37)
    replay = LocalForwardAdapter(cfg, seed=37)
    first_actions = [first.choose(_view(ports=ports), 40 + i) for i in range(12)]
    replay_actions = [replay.choose(_view(ports=ports), 40 + i) for i in range(12)]
    assert first_actions == replay_actions
    assert first.decisions[0]["probability"] == pytest.approx({"N": 0.5, "E": 0.5})
    assert not first.last_action_by_flow


def test_horizon_zero_one_two_changes_only_remote_state_use():
    ports = _two_ports(
        _port(10, 0.8, reports=(_edge(10, 0.8),), hops=2,
              horizon_pressure=0.9, horizon_origins=1),
        _port(11, 0.1, reports=(_edge(11, 0.1),), hops=2,
              horizon_pressure=0.1, horizon_origins=2),
    )
    view = _view(ports=ports)
    base = _stale_cfg(
        score_mode="horizon", detour_budget_hops=2,
        queue_weight=0.0, backpressure_weight=1.0,
    )
    k0 = LocalForwardAdapter({**base, "state_horizon_hops": 0}, seed=41)
    k2 = LocalForwardAdapter({**base, "state_horizon_hops": 2}, seed=41)
    assert k0.choose(view, 50) == "N"  # local queue is lower on N
    assert k2.choose(view, 51) == "E"  # remote horizon is lower on E
    assert k0.decisions[0]["features"]["N"]["peer_queue_fraction"] == 0.0
    assert k2.decisions[0]["features"]["E"]["neighbor_pressure"] == pytest.approx(0.1)


def test_brace_projects_cached_slow_weights_onto_new_legal_ports():
    cfg = _stale_cfg(
        selection="brace", detour_budget_hops=2, queue_weight=0.0,
        backpressure_weight=0.0, hop_penalty=0.0, brace_floor=1e-8,
        brace_slow_period_s=0.5,
    )
    adapter = LocalForwardAdapter(cfg, seed=43)
    initial = (
        _port(10, 0.1, reports=(_edge(10, 0.1),), hops=2),
        _port(11, 0.1, reports=(_edge(11, 0.1),), hops=2),
        _port(12, 0.1, reports=(_edge(12, 0.1),), hops=2),
        _port(13, 0.1, reports=(_edge(13, 0.1),), hops=2),
    )
    first = _view(ports=initial, legal=("N", "E"), shortest=("N", "E"), now=1.0)
    adapter.choose(first, 60)
    widened = _view(
        ports=initial, legal=("N", "E", "W"), shortest=("N", "E", "W"),
        now=1.1, pid=8)
    adapter.choose(widened, 61)
    last = adapter.decisions[-1]
    assert last["probability"]["W"] > 0.0
    assert sum(last["probability"][d] for d in ("N", "E", "W")) == pytest.approx(1.0)
