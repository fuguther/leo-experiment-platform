"""Fast-CI tests for Stage 1B PR5+PR6: 1ms fluid simulator, Hetero Critic, COMA counterfactual, and MAPPO."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from leo_fast.corridor_constraints import (
    LagrangianRiskController,
    RiskConstraintConfig,
    compute_physical_time_gae,
)
from leo_fast.corridor_counterfactual import IncrementalComaHead
from leo_fast.corridor_fluid_env import create_fluid_simulation
from leo_fast.corridor_graph import HeteroResourceCritic, build_privileged_critic_state
from leo_fast.corridor_mappo import CorridorMAPPOConfig, CorridorMAPPOTrainer
from leo_fast.corridor_rollout import actor_policy_fn, run_corridor_episode


def _ring_cfg(policy: str = "learned", *, duration_s: float = 0.8, isl_bps: float = 100e6) -> dict:
    return {
        "duration_s": duration_s,
        "warmup_s": 0.0,
        "seed": 7,
        "max_hops": 64,
        "packet_pool_capacity": 256,
        "routing": "wide_corridor",
        "corridor": {
            "policy": policy,
            "k": 4,
            "edge_penalty": 10.0,
            "node_penalty": 2.0,
            "feedback_enabled": True,
            "repair_enabled": True,
            "min_dwell_s": 0.0,
        },
        "orbit": {
            "satellites": 6,
            "planes": 1,
            "inclination_deg": 0.0,
            "geometry_loss": False,
            "min_elevation_deg": 0.0,
            "max_isl_intra_km": 20000.0,
            "max_isl_inter_km": 20000.0,
        },
        "links": {
            "isl": {"constant_bps": isl_bps, "buffer_bits": 1_000_000},
            "uplink": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
            "downlink": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
        },
        "control": {"enabled": False},
    }


def test_incremental_coma_matches_brute_force_exactly():
    """Verify O(FKH) vectorized COMA baseline matches brute-force recomputation to < 1e-5."""
    torch.manual_seed(42)
    rng = np.random.default_rng(7)
    batch = {
        "flow_x": rng.uniform(0.1, 0.9, size=(3, 16)).astype(np.float32),
        "path_x": rng.normal(size=(3, 3, 32)).astype(np.float32),
        "valid": np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1]], dtype=np.uint8),
        "keep_slot": np.array([0, 1, 0], dtype=np.int32),
        "candidate_paths": [
            [[0, 1, 2], [0, 3, 2], [0, 1, 3, 2]],
            [[0, 1, 2], [0, 4, 2]],
            [[3, 1, 2], [3, 4, 2], [3, 2]],
        ],
        "critic": {"active_edges": [(0, 1, 0.8, 0.5, 0.1), (1, 2, 0.9, 0.7, 0.2)]},
    }
    state = build_privileged_critic_state(batch)
    critic = HeteroResourceCritic(hidden_dim=16, rounds=2)
    coma = IncrementalComaHead(hidden_dim=16)
    v_s, h_f, h_p, h_e = critic.encode(state)

    actions = torch.tensor([0, 0, 1], dtype=torch.long)
    raw_logits = torch.randn(3, 3)
    raw_logits[~state.valid] = -1e9
    probs = torch.softmax(raw_logits, dim=-1)

    q_joint, baselines, cf_adv = coma.joint_q_and_counterfactual_baselines(
        state, v_s, h_f, h_p, h_e, actions, probs
    )

    # Brute-force reference: recompute Q_w(S, (a_{-f}, k)) from scratch for every (f, k)!
    def brute_q(act_vec: torch.Tensor) -> torch.Tensor:
        L = torch.zeros((state.num_edges,), dtype=torch.float32)
        for i in range(state.inc_edge.numel()):
            fi = int(state.inc_flow[i])
            si = int(state.inc_slot[i])
            if si == int(act_vec[fi]):
                L[int(state.inc_edge[i])] += state.flow_rates[fi]
        g_sum = coma._eval_g(h_e, L).sum()
        q_sum = torch.zeros(())
        for fi in range(state.num_flows):
            ai = int(act_vec[fi])
            q_sum = q_sum + coma.flow_cand_val(torch.cat((h_f[fi], h_p[fi, ai]), dim=-1)).squeeze(-1)
        return v_s + g_sum + q_sum

    assert abs(float(q_joint.item()) - float(brute_q(actions).item())) < 1e-5
    for fi in range(state.num_flows):
        b_ref = torch.zeros(())
        for k in range(state.max_slots):
            if not state.valid[fi, k]:
                continue
            alt = actions.clone()
            alt[fi] = k
            b_ref = b_ref + probs[fi, k] * brute_q(alt)
        assert abs(float(baselines[fi].item()) - float(b_ref.item())) < 1e-4
        assert abs(float(cf_adv[fi].item()) - float((q_joint - b_ref).item())) < 1e-4


def test_physical_time_gae_and_censored_risk_constraints():
    r = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    v = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    dt = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    d = np.array([False, False, True], dtype=np.bool_)

    adv_0, ret_0 = compute_physical_time_gae(r, v, dt, d, beta=0.0, eta=0.0)
    assert ret_0[0] == pytest.approx(6.0, abs=1e-5)

    adv_p, ret_p = compute_physical_time_gae(r, v, dt, d, beta=0.5, eta=1.0)
    assert ret_p[0] < ret_0[0] and np.all(np.isfinite(adv_p))

    rc = LagrangianRiskController(RiskConstraintConfig(enabled=True, tail_delay_limit_s=0.20, drop_delay_cap_s=0.50))
    # Dropping packets must INCREASE tail_cost (cannot cheat delay by dropping slow packets!).
    tc_deliv, _, _ = rc.epoch_costs({"delta_delivered": 100, "delta_isl_drops": 0, "delta_delay_sum_s": 10.0, "delta_max_delay_s": 0.15}, 4)
    tc_drop, _, _ = rc.epoch_costs({"delta_delivered": 20, "delta_isl_drops": 80, "delta_delay_sum_s": 2.0, "delta_max_delay_s": 0.10}, 4)
    assert tc_drop > tc_deliv


def test_fluid_mappo_e2e_training_and_actor_only_deployment():
    cells = [{"lat_deg": 0.0, "lon_deg": 0.0}, {"lat_deg": 0.0, "lon_deg": 180.0}]
    arrivals = [
        {"emit_time_s": 0.005 * i, "src_cell": 0, "dst_cell": 1, "bits": 12000, "flow_id": (i % 2) + 1}
        for i in range(120)
    ]
    cfg = _ring_cfg("learned", duration_s=0.8, isl_bps=5e6)

    for mode in ("C1_ippo", "C2_ctde", "C4_full"):
        trainer = CorridorMAPPOTrainer(
            CorridorMAPPOConfig(mode=mode, hidden_dim=16, ppo_epochs=2, minibatch_epochs=8),
            seed=11,
        )
        sim = create_fluid_simulation(cfg, cells, arrivals, step_ms=1.0)
        out = run_corridor_episode(
            sim,
            actor_policy_fn(trainer.actor, deterministic=False),
            include_critic=True,
            record_trajectory=True,
        )
        assert out["summary"]["conservation_residual"] == 0
        recs = trainer.prepare_episode_records(out["trajectory"], out["summary"], warmup_s=0.0)
        assert len(recs) >= 10
        metrics = trainer.update(recs)
        assert np.isfinite(metrics["actor_loss"]) and np.isfinite(metrics["critic_loss"])

        # Pure Actor-only deployment checkpoint contains zero critic weights and runs identically.
        actor_sd = trainer.export_actor_state()
        assert not any("critic" in k or "coma" in k for k in actor_sd)
        sim_eval = create_fluid_simulation(cfg, cells, arrivals, step_ms=1.0)
        out_eval = run_corridor_episode(
            sim_eval, actor_policy_fn(trainer.actor, selection_mode="hash_cdf")
        )
        assert out_eval["summary"]["conservation_residual"] == 0


def test_hash_cdf_permutation_equivariance_and_symmetry_splitting():
    """Verify hash_cdf is permutation-equivariant and splits identical symmetric flows across corridors."""
    torch.manual_seed(0)
    from leo_fast.corridor_models import build_corridor_actor

    actor = build_corridor_actor(hidden_dim=16, device="cpu")
    # 32 identical flows with 4 valid candidate paths: argmax collapses all 32 onto 1 slot,
    # while hash_cdf splits them across multiple corridors with zero inter-flow communication!
    F = 32
    fx = np.zeros((F, 16), dtype=np.float32)
    px = np.zeros((F, 4, 32), dtype=np.float32)
    vm = np.ones((F, 4), dtype=np.bool_)
    fkeys = np.array([[0, 1, 0, fid] for fid in range(1, F + 1)], dtype=np.int64)
    cpaths = [[[0, 1, 5], [0, 2, 5], [0, 3, 5], [0, 4, 5]] for _ in range(F)]

    a_argmax, _, _ = actor.select_actions(fx, px, vm, cpaths, selection_mode="argmax", flow_keys=fkeys)
    assert len(set(a_argmax.tolist())) == 1  # deterministic argmax collapses all symmetric flows!

    a_h1, _, _ = actor.select_actions(fx, px, vm, cpaths, selection_mode="hash_cdf", flow_keys=fkeys)
    assert len(set(a_h1.tolist())) >= 3  # hash_cdf cleanly spreads symmetric flows!

    # Permute candidate slots by [2, 0, 3, 1]: physical path chosen for every flow must be IDENTICAL!
    perm = [2, 0, 3, 1]
    cpaths_p = [[row[p] for p in perm] for row in cpaths]
    a_h2, _, _ = actor.select_actions(
        fx, px[:, perm, :], vm[:, perm], cpaths_p, selection_mode="hash_cdf", flow_keys=fkeys
    )
    for i in range(F):
        assert cpaths[i][int(a_h1[i])] == cpaths_p[i][int(a_h2[i])]


def test_dwell_locked_flows_do_not_dilute_ppo_entropy():
    """Verify PPO update masks out dwell-locked flows (valid.sum == 1) when computing entropy & KL."""
    torch.manual_seed(5)
    trainer = CorridorMAPPOTrainer(
        CorridorMAPPOConfig(mode="C1_ippo", hidden_dim=16, ppo_epochs=1, minibatch_epochs=4),
        seed=5,
    )
    # 4 flows: 3 dwell-locked (1 valid slot), 1 unlocked (4 valid slots -> entropy ~ ln(4) = 1.386)
    fx = np.zeros((4, 16), dtype=np.float32)
    px = np.zeros((4, 4, 32), dtype=np.float32)
    vm = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]], dtype=np.bool_)
    ks = np.array([0, 1, 2, 0], dtype=np.int64)
    st = build_privileged_critic_state(
        {"flow_x": fx, "path_x": px, "valid": vm, "keep_slot": ks, "candidate_paths": []},
        include_edges=False,
    )
    acts = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    with torch.no_grad():
        old_lp, _ = trainer.actor.evaluate_actions(st.flow_x, st.path_x, st.valid, acts)
    rec = {
        "state": st,
        "actions": acts,
        "old_log_probs": old_lp,
        "unlocked": st.valid.sum(dim=1) > 1,
        "adv": torch.tensor([1.0, 1.0, 1.0, 2.0], dtype=torch.float32),
        "ret": 1.0,
        "tail_cost": 0.0,
        "reo_cost": 0.0,
        "sw_cost": 0.0,
    }
    metrics = trainer.update([rec])
    # Unlocked entropy should be ~ln(4) = 1.386, NOT 1.386 / 4 = 0.346!
    assert metrics["entropy"] > 1.25
