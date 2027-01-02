"""Regression tests for Stage-1 Credibility Foundation & Fairness fixes.

Agent: Antigravity
Task: Verify radius-based regional outage filtering, strict_paper_mode interval_s
      {0.01, 0.02, 0.05}, pure-geometry orbital_excess_delay reward parity,
      dead-node/ISL queue flushing (no zombie resurrection), and wide_corridor
      strict_paper_mode fairness fixes.
Created: 2027-01-02
"""
from __future__ import annotations

import copy
import pytest

from leo_fast import config as cfg_mod, paper_contract as paper, runner, scenarios as sc


def _base_strict_cfg(routing: str = "shortest_delay", interval_s: float = 0.02) -> dict:
    return {
        "strict_paper_mode": True,
        "routing": routing,
        "granularity": "packet",
        "max_hops": 32,
        "duration_s": 0.4,
        "warmup_s": 0.1,
        "cooldown_s": 0.05,
        "seed": 7,
        "device": "cpu",
        "diag_track_packet_revisit": True,
        "orbit": {
            "topology_mode": "orbital_grid",
            "satellites": 66,
            "planes": 6,
            "altitude_km": 550.0,
            "inclination_deg": 53.0,
            "min_elevation_deg": 20.0,
            "min_isl_clearance_km": 100.0,
        },
        "links": {
            "isl": {"constant_bps": 100_000_000.0, "buffer_bits": 3_000_000},
            "uplink": {"constant_bps": 500_000_000.0, "buffer_bits": 10_000_000},
            "downlink": {"constant_bps": 500_000_000.0, "buffer_bits": 10_000_000},
        },
        "access": {
            "flow_ingress_mode": "flow_sticky_geometry",
            "max_ingress_beams": 4,
        },
        "control": {
            "enabled": True,
            "local_telemetry_mode": "snapshot",
            "interval_s": interval_s,
            "trigger": "periodic",
            "advertise_visible_egress": True,
            "extra_aoi_lag_per_hop": False,
        },
        "routing_params": {
            "multi_egress_anycast": True,
            "attempt_isl_admission": True,
        },
    }


def test_paper_contract_accepts_realistic_intervals_and_orbital_excess_delay():
    shas = set()
    for iv in (0.01, 0.02, 0.05):
        raw = _base_strict_cfg(interval_s=iv)
        norm = paper.validate_strict_paper_config(raw)
        assert norm["control"]["interval_s"] == pytest.approx(iv)
        shas.add(paper.compute_paper_contract_sha256(norm))
    assert len(shas) == 3

    bad_iv = _base_strict_cfg(interval_s=0.03)
    with pytest.raises(ValueError, match="interval_s"):
        paper.validate_strict_paper_config(bad_iv)

    # Pure-geometry orbital_excess_delay is allowed for non-edge_tree RL;
    # outage-oracle excess_delay stays strictly forbidden.
    rl_ok = _base_strict_cfg(routing="learned")
    rl_ok["learning"] = {
        "mode": "train",
        "reward": {"kind": "orbital_excess_delay"},
        "model": {"scope": "shared", "observation": "flat_edge_slots", "policy_mode": "q_greedy"},
    }
    norm_rl = paper.validate_strict_paper_config(rl_ok)
    assert norm_rl["learning"]["reward"]["kind"] == "orbital_excess_delay"

    rl_bad = copy.deepcopy(rl_ok)
    rl_bad["learning"]["reward"]["kind"] = "excess_delay"
    with pytest.raises(ValueError, match="excess_delay"):
        paper.validate_strict_paper_config(rl_bad)

    rl_bad_alias = copy.deepcopy(rl_ok)
    rl_bad_alias["learning"]["reward_mode"] = "excess_delay"
    with pytest.raises(ValueError, match="excess_delay"):
        paper.validate_strict_paper_config(rl_bad_alias)


def test_wide_corridor_non_learned_does_not_force_ddv_in_strict_paper_mode():
    strict_in = _base_strict_cfg(routing="wide_corridor", interval_s=0.02)
    strict_in["corridor"] = {"policy": "C0", "k": 8, "min_dwell_s": 0.2}
    strict_in["control"]["enable_ddv"] = False
    sim_cfg = paper.to_sim_config(paper.validate_strict_paper_config(strict_in))
    assert sim_cfg["control"]["enable_ddv"] is False
    validated = cfg_mod.validate_config(sim_cfg)
    assert validated["control"]["enable_ddv"] is False
    assert validated["control"]["ddv_local_queue_from_adv"] is False

    # Legacy (strict_paper_mode=False) keeps historical default behavior.
    legacy = copy.deepcopy(sim_cfg)
    legacy["strict_paper_mode"] = False
    validated_legacy = cfg_mod.validate_config(legacy)
    assert validated_legacy["control"]["enable_ddv"] is True


def test_regional_damage_radius_selection_mode_filters_by_angle():
    b_r20 = sc.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=11,
        requested_arm="regional_damage",
        duration_s=10.0,
        warmup_s=2.0,
        region_lat_deg=0.0,
        region_lon_deg=0.0,
        region_radius_deg=25.0,
        region_selection_mode="radius",
    )
    b_r55 = sc.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=11,
        requested_arm="regional_damage",
        duration_s=10.0,
        warmup_s=2.0,
        region_lat_deg=0.0,
        region_lon_deg=0.0,
        region_radius_deg=55.0,
        region_selection_mode="radius",
    )
    s20 = set(b_r20.metadata["selected_satellites"])
    s55 = set(b_r55.metadata["selected_satellites"])
    assert b_r20.metadata["region_selection_mode"] == "radius"
    assert s20 < s55, f"expected strictly larger outage set for larger radius: {len(s20)} vs {len(s55)}"

    with pytest.raises(sc.ScenarioError, match="region_selection_mode"):
        sc.build_scenario(
            "S6_outage_resilience",
            scale="tier1_66",
            seed=11,
            requested_arm="regional_damage",
            region_selection_mode="invalid_mode",
        )
    with pytest.raises(sc.ScenarioError, match="selected 0 satellites"):
        sc.build_scenario(
            "S6_outage_resilience",
            scale="tier1_66",
            seed=11,
            requested_arm="regional_damage",
            region_lat_deg=89.0,
            region_lon_deg=0.0,
            region_radius_deg=0.5,
            region_selection_mode="radius",
        )


def _apply_strict_snapshot(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    out["strict_paper_mode"] = True
    out["control"]["enabled"] = True
    out["control"]["local_telemetry_mode"] = "snapshot"
    out["control"]["interval_s"] = 0.02
    out["control"]["trigger"] = "periodic"
    out["control"]["advertise_visible_egress"] = True
    out["control"]["extra_aoi_lag_per_hop"] = False
    out["access"]["flow_ingress_mode"] = "flow_sticky_geometry"
    out["routing_params"]["attempt_isl_admission"] = True
    out["routing_params"]["multi_egress_anycast"] = True
    out["orbit"]["min_isl_clearance_km"] = 100.0
    out["links"]["isl"]["buffer_bits"] = 3_000_000
    return out


def test_native_strict_paper_orbital_excess_delay_and_corridor_fairness():
    pytest.importorskip("_leo_core")
    pytest.importorskip("torch")
    from leo_fast.trainer import PyTorchDDQNTrainer

    cells = [(0.0, 0.0), (0.0, 45.0)]
    arrivals = [
        {"emit_time_s": 0.12 + 0.004 * i, "src_cell": 0, "dst_cell": 1, "bits": 12000, "flow_id": 1}
        for i in range(40)
    ]

    # 1) Non-edge_tree RL with orbital_excess_delay runs cleanly under strict_paper_mode
    raw_rl = _base_strict_cfg(routing="learned", interval_s=0.02)
    raw_rl["learning"] = {
        "mode": "train",
        "reward": {"kind": "orbital_excess_delay"},
        "model": {"scope": "shared", "observation": "flat_edge_slots", "policy_mode": "q_greedy"},
    }
    sim_cfg_rl = paper.to_sim_config(paper.validate_strict_paper_config(raw_rl))
    tr = PyTorchDDQNTrainer(sim_cfg_rl, device="cpu")
    sim_rl = runner.create_simulation(raw_rl, cells, arrivals, strict_paper=True)
    sim_rl.sync_weights(tr.export_flat_weights())
    sim_rl.stop_training_triggers()
    sim_rl.run_until(0.4)
    s_rl = sim_rl.finalize()
    assert s_rl["steady_emitted_packets"] == sum(s_rl["steady_fate_packets"].values())
    assert s_rl["steady_emitted_packets"] > 0

    # 2) wide_corridor C0 under strict_paper_mode exposes steady_corridor_repair_drops
    raw_wc = _base_strict_cfg(routing="wide_corridor", interval_s=0.02)
    raw_wc["corridor"] = {"policy": "C0", "k": 8, "min_dwell_s": 0.1}
    raw_wc["control"]["enable_ddv"] = False
    sim_wc = runner.create_simulation(raw_wc, cells, arrivals, strict_paper=True)
    sim_wc.run_until(0.4)
    s_wc = sim_wc.finalize()
    assert "steady_corridor_repair_drops" in s_wc
    assert s_wc["steady_emitted_packets"] == sum(s_wc["steady_fate_packets"].values())
    assert s_wc["steady_emitted_packets"] > 0


def test_native_hard_outage_flushes_queued_waiters_no_zombie_resurrection():
    """Verify packets queued on a hard-failed satellite/ISL are dropped immediately
    under strict_paper_mode instead of being frozen for the outage duration and
    resurrected with multi-second zombie latencies when the outage ends."""
    pytest.importorskip("_leo_core")
    bundle = sc.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=7,
        requested_arm="regional_damage",
        duration_s=3.0,
        warmup_s=0.2,
        outage_start_s=0.5,
        outage_end_s=2.0,
        region_lat_deg=0.0,
        region_lon_deg=0.0,
        region_radius_deg=55.0,
        region_selection_mode="radius",
        routing="shortest_delay",
    )
    arrivals = [a.as_mapping() for a in bundle.arrivals]
    outages = [o.as_mapping() for o in bundle.outages]

    cfg_legacy = _apply_strict_snapshot(bundle.config)
    cfg_legacy["strict_paper_mode"] = False
    sim_legacy = runner.create_simulation(
        cfg_legacy, bundle.cells, arrivals, outages=outages, strict_paper=False
    )
    sim_legacy.run_until(3.0)
    s_legacy = sim_legacy.finalize()

    cfg_strict = _apply_strict_snapshot(bundle.config)
    sim_strict = runner.create_simulation(
        cfg_strict, bundle.cells, arrivals, outages=outages, strict_paper=False
    )
    sim_strict.run_until(3.0)
    s_strict = sim_strict.finalize()

    assert s_strict["steady_emitted_packets"] == sum(s_strict["steady_fate_packets"].values())
    assert s_strict["steady_fate_packets"].get("delivered", 0) > 0
    # Under strict_paper_mode, queued ISL/downlink waiters on dead satellites are flushed
    # immediately rather than freezing across the 1.5s outage and resurfacing as zombies.
    assert float(s_legacy.get("mean_queue_isl_s", 0.0)) > 0.02
    assert float(s_strict.get("mean_queue_isl_s", 0.0)) < 0.005
    assert float(s_strict.get("p95_delay_s", 0.0)) < 0.30
    assert (
        s_strict["steady_fate_packets"].get("outage_loss_in_flight", 0)
        > s_legacy["steady_fate_packets"].get("outage_loss_in_flight", 0)
    )


def test_native_pure_isl_hard_outage_flushes_in_service_and_waiters():
    """Verify pure ISL hard outages (both endpoint nodes alive) also flush
    both the in-service packet and queued waiters under strict_paper_mode."""
    pytest.importorskip("_leo_core")
    bundle = sc.build_scenario(
        "S6_outage_resilience",
        scale="tier1_66",
        seed=7,
        requested_arm="regional_damage",
        duration_s=3.0,
        warmup_s=0.2,
        outage_start_s=0.5,
        outage_end_s=2.0,
        region_lat_deg=0.0,
        region_lon_deg=0.0,
        region_radius_deg=55.0,
        region_selection_mode="radius",
        routing="shortest_delay",
    )
    isl_outages = [o.as_mapping() for o in bundle.outages if o.kind == "isl"]
    assert len(isl_outages) > 0
    cfg = _apply_strict_snapshot(bundle.config)
    sim = runner.create_simulation(
        cfg,
        bundle.cells,
        [a.as_mapping() for a in bundle.arrivals],
        outages=isl_outages,
        strict_paper=False,
    )
    sim.run_until(3.0)
    summary = sim.finalize()
    assert summary["steady_emitted_packets"] == sum(summary["steady_fate_packets"].values())
    assert summary["steady_fate_packets"].get("delivered", 0) > 0
    assert summary["steady_fate_packets"].get("outage_loss_in_flight", 0) > 0
    max_lat = float(summary.get("max_delay_s", summary.get("p99_delay_s", 0.0)))
    assert max_lat < 1.2, f"suspected zombie resurrection across 1.5s ISL outage: max_delay_s={max_lat}"
