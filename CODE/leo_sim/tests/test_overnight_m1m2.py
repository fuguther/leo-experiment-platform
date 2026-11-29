from CODE.leo_sim.rl.local_forward import (
    DIRS,
    EdgeReport,
    LocalForwardAdapter,
    LocalForwardView,
    Port,
)


def _edge(peer, q=0.0, hops=2):
    return EdgeReport(peer, q, 0.0, 1.0, 0.01, hops)


def _view(kind):
    # N and E are the legal choices. E is less congested under every
    # information family used by the overnight policies.
    # Port order is DIRS == (N, S, E, W).
    ports = (
        Port(10, True, 0.8, 1.0, 0.01, reports=(_edge(11, 0.9, 2),),
             hops=2, sector_queue_packets=(5.0,) * 8,
             sector_queue_known=True, peer_dst_sector=0,
             oracle_queue_packets=5.0),
        Port(12, True, 0.0, 1.0, 0.01, hops=3),
        Port(11, True, 0.1, 1.0, 0.01, reports=(_edge(10, 0.1, 2),),
             hops=2, sector_queue_packets=(0.0,) * 8,
             sector_queue_known=True, peer_dst_sector=0,
             oracle_queue_packets=0.0),
        Port(13, True, 0.0, 1.0, 0.01, hops=3),
    )
    return LocalForwardView(
        sat=1, now=1.0, pid=7, src="a", dst="b", emitted_at=0.9,
        bits=64_000, hops_taken=2, dst_features=(0.1, 0.2, 0.3),
        egress_count=2, ports=ports, legal=("N", "E"),
        shortest=("N", "E"), base_order=("N", "E"),
        local_pressure=0.4, own_sector_queue_packets=(4.0,) * 8,
        oracle_own_dest_packets=6.0, dst_sector=0,
        queue_capacity_packets=100.0,
    )


def test_diagnostic_adapters_pick_the_less_congested_legal_direction():
    cases = {
        "dyn_queue_advertised": {},
        "sector8_shadow": {},
        "oracle_dest_backpressure": {},
        "oracle_zero_aoi": {},
        "ewma_queue": {"ewma_alpha": 0.3},
        "deadband_queue": {"deadband": 0.0},
        "hysteresis_queue": {"hysteresis_s": 0.0},
        "static_floop": {},
        "analytical_3feat": {},
        "ricci_flow": {"beta_ricci": 1.0},
        "trunk_reservation": {"trunk_threshold": 0.5},
    }
    for kind, extra in cases.items():
        adapter = LocalForwardAdapter(
            {"kind": kind, "queue_weight": 4.0, "hop_penalty": 0.5,
             "backpressure_gamma": 1.0, **extra}, seed=1)
        action = adapter.choose(_view(kind), decision_id=0)
        assert action in {"N", "E"}, (kind, action)
        assert action == "E", (kind, action)
        assert adapter.calls == 1
        assert adapter.diagnostic_calls == 1


def test_diagnostic_adapter_capture_records_detour_features():
    adapter = LocalForwardAdapter(
        {"kind": "oracle_dest_backpressure", "queue_weight": 4.0,
         "hop_penalty": 0.5, "capture": True}, seed=1)
    view = _view("oracle_dest_backpressure")
    adapter.choose(view, decision_id=3)
    assert adapter.decisions
    row = adapter.decisions[0]
    assert row["decision_id"] == 3
    assert "curvature_er_proxy" in row["features"]["E"]


def test_branch_sink_fingerprints_precommit_state():
    from CODE.scripts import overnight_m1m2 as overnight

    sink = overnight._BranchSink()
    row = {
        "t": 1.0, "t_decision_start": 1.0, "decision_id": 7,
        "state_version": 9, "pid": 3, "src": "a", "dst": "b", "sat": 2,
        "kind": "forward", "policy": "hop", "candidates": ["N", "E"],
        "own_queue_bits": {"N": 1, "E": 0}, "obs": None,
        "info_audit": {"candidate_truth": {}},
    }
    sink.append({**row, "chosen": "N"})
    first = sink.fingerprints[7]
    assert sink.actions[7] == "N"
    assert len(first) == 64
    # The chosen action is intentionally excluded from the precommit hash.
    other = overnight._BranchSink()
    other.append({**row, "chosen": "E"})
    assert other.fingerprints[7] == first


def test_empty_analysis_is_explicitly_kill_not_crash():
    from CODE.scripts import overnight_m1m2 as overnight

    result = overnight._analysis([], {"A": {}, "B": {}})
    assert result["exp1"]["verdict"] == "KILL"
    assert result["exp2"]["verdict"] == "DIAGNOSTIC_PROXY_ONLY"
    assert result["exp3"]["verdict"] == "KILL"
    assert result["exp4"]["verdict"] == "KILL"


def test_branch_sink_detects_earlier_route_drift():
    from CODE.scripts import overnight_m1m2 as overnight

    base = {
        "t": 1.0, "t_decision_start": 1.0, "decision_id": 1,
        "state_version": 1, "pid": 1, "src": "a", "dst": "b", "sat": 0,
        "kind": "forward", "policy": "hop", "candidates": ["N", "E"],
        "own_queue_bits": {"N": 0, "E": 0}, "obs": None, "info_audit": {},
    }
    row1_n = {**base, "chosen": "N"}
    row1_e = {**base, "chosen": "E"}
    row2 = {**base, "t": 2.0, "decision_id": 2, "chosen": "E"}
    left = overnight._BranchSink()
    right = overnight._BranchSink()
    left.append(row1_n)
    left.append(row2)
    right.append(row1_e)
    right.append(row2)
    assert left.fingerprints[2] != right.fingerprints[2]


def test_corridor_traffic_respects_short_duration(tmp_path):
    from CODE.scripts import overnight_m1m2 as overnight
    from CODE.leo_sim import config

    spec = overnight._traffic_spec(
        scene="A", seed=42, offered_mbps=1.0, packet_bits=64_000,
        multiplier=1.25, interval=0.05, duration_s=6.0, corridor=True)
    meta = overnight.ensure_traffic(tmp_path, spec)
    assert meta["config"]["demand"]["emission_end_s"] <= 6.0
    raw = overnight._configure(
        meta["config"], meta, "sp", overnight.RETRY_OFF,
        interval=0.05, capture=False, resources=False)
    resolved = config.resolve_config(raw)
    assert resolved["config"]["scenario"]["duration_s"] == 6.0


def test_analysis_accepts_real_group_keys_and_exp4_delivery_gap():
    from CODE.scripts import overnight_m1m2 as overnight

    base = {
        "scene": "A", "seed": 42, "offered_mbps": 100.0,
        "delivery_ratio": 0.8, "loss_ratio": 0.2, "misroute_rate": 0.2,
        "p99_latency_s": 0.1, "queue_variance": {"mean_variance": 1.0},
        "path_switch_rate_per_flow_s": 1.0, "corridor": True,
        "interval": 0.05,
    }
    exp1 = [
        {**base, "exp": "exp1", "policy": p, "delivery_ratio": pdr}
        for p, pdr in (("sp", 0.80), ("dyn_queue", 0.70),
                       ("sector8", 0.60), ("oracle_dest", 0.90))
    ]
    exp4 = [
        {**base, "exp": "exp4", "policy": "zero_aoi",
         "delivery_ratio": 0.40, "queue_variance": {"mean_variance": 1.0}},
        {**base, "exp": "exp4", "policy": "dyn_queue",
         "delivery_ratio": 0.10, "queue_variance": {"mean_variance": 3.0}},
        {**base, "exp": "exp4", "policy": "ewma_0.3",
         "delivery_ratio": 0.15, "queue_variance": {"mean_variance": 2.5}},
    ]
    analysis = overnight._analysis(exp1 + exp4, {"A": {}, "B": {}})
    assert set(analysis["exp1"]["scenes"]) == {"A"}
    group = analysis["exp4"]["groups"]["4a-A-a50"]
    assert group["delivery_ratio_gap_zero_aoi_over_dyn"] == 4.0
    assert group["m1_oscillation_pass"] is True
