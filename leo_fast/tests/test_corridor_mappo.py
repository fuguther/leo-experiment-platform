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
from leo_fast.corridor_graph import (
    HeteroResourceCritic,
    build_privileged_critic_state,
    collate_critic_states,
)
from leo_fast.corridor_mappo import CorridorMAPPOConfig, CorridorMAPPOTrainer
from leo_fast.corridor_models import build_corridor_actor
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


def test_incremental_coma_matches_brute_force_and_batched_joint_q():
    """Verify O(FKH) COMA baseline matches brute-force AND joint_q_only_batch matches single-graph Q."""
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

    # Brute-force reference: recompute centered Q_w(S, (a_{-f}, k)) from scratch for every (f, k)!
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

    # Super-graph batching equivalence: 2 disjoint graphs must match single-graph V and joint_q_only!
    bstate = collate_critic_states([state, state], actions_list=[actions, actions])
    v_b, hf_b, hp_b, he_b = critic.encode_batch(bstate)
    q_b = coma.joint_q_only_batch(bstate, v_b, hf_b, hp_b, he_b, torch.cat([actions, actions]))
    assert torch.max(torch.abs(v_b - v_s)).item() < 1e-5
    assert torch.max(torch.abs(q_b - q_joint)).item() < 1e-5


def test_physical_time_gae_and_monotone_censored_risk_constraints():
    r = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    v = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    dt = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    d = np.array([False, False, True], dtype=np.bool_)

    adv_0, ret_0 = compute_physical_time_gae(r, v, dt, d, beta=0.0, eta=0.0)
    assert ret_0[0] == pytest.approx(6.0, abs=1e-5)

    adv_p, ret_p = compute_physical_time_gae(r, v, dt, d, beta=0.5, eta=1.0)
    assert ret_p[0] < ret_0[0] and np.all(np.isfinite(adv_p))

    # Regression P0-11: 99 packets @ 100ms + 1 packet @ 400ms vs dropping the 400ms packet!
    rc = LagrangianRiskController(RiskConstraintConfig(enabled=True, tail_delay_limit_s=0.22, drop_delay_cap_s=0.50))
    tc_deliv, _, _ = rc.epoch_costs(
        {
            "delta_steady_delivered": 100,
            "delta_steady_isl_drops": 0,
            "delta_steady_repair_drops": 0,
            "delta_steady_access_drops": 0,
            "delta_steady_delay_sum_s": 99 * 0.10 + 0.40,
            "delta_steady_tail_excess_s": 0.40 - 0.22,
        },
        4,
    )
    tc_drop, _, _ = rc.epoch_costs(
        {
            "delta_steady_delivered": 99,
            "delta_steady_isl_drops": 1,
            "delta_steady_repair_drops": 0,
            "delta_steady_access_drops": 0,
            "delta_steady_delay_sum_s": 99 * 0.10,
            "delta_steady_tail_excess_s": 0.0,
        },
        4,
    )
    assert tc_drop > tc_deliv  # Dropping the 400ms packet MUST strictly increase tail cost!

    # Signed dual ascent: positive violation increases lambda; sustained compliance decreases lambda!
    rc.update_multipliers(0.10, 0.10, 0.25)
    lam_hi = rc.lam_tail
    assert lam_hi > 0.0
    rc.update_multipliers(-0.10, 0.01, 0.01)
    assert rc.lam_tail < lam_hi


def test_fluid_mappo_e2e_training_and_actor_only_deployment():
    cells = [{"lat_deg": 0.0, "lon_deg": 0.0}, {"lat_deg": 0.0, "lon_deg": 180.0}]
    arrivals = [
        {"emit_time_s": 0.005 * i, "src_cell": 0, "dst_cell": 1, "bits": 12000, "flow_id": (i % 2) + 1}
        for i in range(120)
    ]
    cfg = _ring_cfg("learned", duration_s=0.8, isl_bps=5e6)

    for mode in ("C1_ippo", "C2_ctde", "C3_ctde_coma", "C4_full"):
        trainer = CorridorMAPPOTrainer(
            CorridorMAPPOConfig(
                mode=mode,
                hidden_dim=16,
                ppo_epochs=2,
                minibatch_epochs=8,
                mask_neighbor_ddv=True,
                use_causal_prior=True,
                use_persistence_head=True,
            ),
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


def test_hash_cdf_strict_metadata_and_permutation_equivariance():
    """Verify hash_cdf rejects missing metadata and splits identical symmetric flows equivariantly."""
    torch.manual_seed(0)
    actor = build_corridor_actor(hidden_dim=16, device="cpu")
    F = 32
    fx = np.zeros((F, 16), dtype=np.float32)
    px = np.zeros((F, 4, 32), dtype=np.float32)
    vm = np.ones((F, 4), dtype=np.bool_)
    fkeys = np.array([[0, 1, 0, fid] for fid in range(1, F + 1)], dtype=np.int64)
    cpaths = [[[0, 1, 5], [0, 2, 5], [0, 3, 5], [0, 4, 5]] for _ in range(F)]

    with pytest.raises(ValueError):
        actor.select_actions(fx, px, vm, cpaths, selection_mode="hash_cdf", flow_keys=None)
    with pytest.raises(ValueError):
        actor.select_actions(fx, px, vm, None, selection_mode="hash_cdf", flow_keys=fkeys)

    a_argmax, _, _ = actor.select_actions(fx, px, vm, cpaths, selection_mode="argmax", flow_keys=fkeys)
    assert len(set(a_argmax.tolist())) == 1

    a_h1, _, _ = actor.select_actions(fx, px, vm, cpaths, selection_mode="hash_cdf", flow_keys=fkeys)
    assert len(set(a_h1.tolist())) >= 3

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
        old_lp, _ = trainer.actor.evaluate_actions(st.flow_x, st.path_x, st.valid, acts, keep_slot=st.keep_slot)
        old_p = trainer.actor.policy_probs(st.flow_x, st.path_x, st.valid, keep_slot=st.keep_slot)
    rec = {
        "state": st,
        "actions": acts,
        "old_log_probs": old_lp,
        "old_probs": old_p,
        "unlocked": st.valid.sum(dim=1) > 1,
        "adv": torch.tensor([1.0, 1.0, 1.0, 2.0], dtype=torch.float32),
        "ret": 1.0,
        "is_steady": True,
        "tail_cost": 0.0,
        "reo_cost": 0.0,
        "sw_cost": 0.0,
    }
    metrics = trainer.update([rec])
    assert metrics["entropy"] > 1.25


def test_p0_9_and_p0_10_intervening_outcome_and_per_epoch_risk():
    """Verify intervening empty-epoch late deliveries and early risk violations are never lost."""
    trainer = CorridorMAPPOTrainer(
        CorridorMAPPOConfig(mode="C4_full", hidden_dim=16, beta=0.0, eta=0.0),
        seed=3,
    )
    fx = np.zeros((1, 16), dtype=np.float32)
    px = np.zeros((1, 2, 32), dtype=np.float32)
    vm = np.array([[1, 1]], dtype=np.bool_)
    ks = np.array([0], dtype=np.int32)
    # Active decision at pos 0, empty epoch at pos 1 (with early violation), terminal delivery at pos 2!
    traj = [
        {
            "done": False,
            "epoch": 1,
            "time_s": 0.05,
            "flow_x": fx,
            "path_x": px,
            "valid": vm,
            "keep_slot": ks,
            "actions": np.array([0], dtype=np.int64),
            "log_probs": np.array([-0.693], dtype=np.float32),
            "candidate_paths": [[[0, 1], [0, 2]]],
            "critic": {"delta_steady_delivered": 0},
        },
        {
            "done": False,
            "epoch": 2,
            "time_s": 0.10,
            "flow_x": np.zeros((0, 16), dtype=np.float32),
            "path_x": np.zeros((0, 2, 32), dtype=np.float32),
            "valid": np.zeros((0, 2), dtype=np.bool_),
            "keep_slot": np.zeros((0,), dtype=np.int32),
            "critic": {"delta_steady_delivered": 0, "delta_steady_reordered": 0, "delta_switches": 1},
        },
        {
            "done": True,
            "epoch": 3,
            "time_s": 0.15,
            "critic": {
                "delta_steady_delivered": 10,
                "delta_steady_isl_drops": 0,
                "delta_steady_repair_drops": 0,
                "delta_steady_access_drops": 0,
                "delta_steady_reordered": 0,
                "delta_steady_delay_sum_s": 4.2,
                "delta_steady_tail_excess_s": 2.0,
                "delta_switches": 0,
            },
        },
    ]
    summary = {"steady_emitted_packets": 10, "steady_delivered_packets": 10, "censored_cvar1_s": 0.42, "reordering_rate": 0.0}
    with pytest.raises(ValueError):
        trainer.prepare_episode_records(traj, summary, warmup_s=0.0)
    recs = trainer.prepare_episode_records(traj, summary, warmup_s=0.0, allow_reconstruct_behavior=True)
    assert len(recs) == 1
    # Undiscounted return with beta=eta=0 MUST capture the late terminal delivery (10/10 * 100 = 100.0)!
    assert recs[0]["ret"] == pytest.approx(100.0, abs=1e-4)
    # Early switch & violation must be aggregated into record and raise lambdas!
    assert recs[0]["sw_cost"] == pytest.approx(1.0)
    assert recs[0]["tail_cost"] > 0.15
    m = trainer.update(recs)
    assert m["lam_tail"] > 0.0 and m["lam_sw"] > 0.0


def test_blockers_111d_111f_111h_111i_regressions():
    """Verify Codex re-audit BLOCKER 111-D/F/H/I regressions directly."""
    # 111-D: Tied maxima gradient equivalence between single-graph and batched HeteroResourceCritic!
    torch.manual_seed(0)
    rng = np.random.default_rng(11)
    batch = {
        "flow_x": rng.uniform(0.1, 0.9, size=(2, 16)).astype(np.float32),
        "path_x": rng.normal(size=(2, 2, 32)).astype(np.float32),
        "valid": np.ones((2, 2), dtype=np.uint8),
        "keep_slot": np.array([0, 1], dtype=np.int32),
        "candidate_paths": [[[0, 1, 2], [0, 3, 2]], [[0, 1, 2], [0, 4, 2]]],
        "critic": {"active_edges": []},
    }
    st = build_privileged_critic_state(batch)
    c1 = HeteroResourceCritic(hidden_dim=8, rounds=2)
    with torch.no_grad():
        c1.ln_r[-1].weight[0] = 0.0  # Force tied zero channel across ALL edges!
        c1.ln_r[-1].bias[0] = 0.0
    c2 = HeteroResourceCritic(hidden_dim=8, rounds=2)
    c2.load_state_dict(c1.state_dict())

    v_single, _, _, _ = c1.encode(st)
    v_single.backward()
    bstate = collate_critic_states([st, st])
    v_batched, _, _, _ = c2.encode_batch(bstate)
    (v_batched.sum() * 0.5).backward()
    for (n1, p1), (n2, p2) in zip(c1.named_parameters(), c2.named_parameters()):
        if p1.grad is not None:
            assert torch.max(torch.abs(p1.grad - p2.grad)).item() < 1e-5, f"tied-max grad mismatch on {n1}"

    # 111-H: Cross-interval 999 fast @ 100ms + 1 slow @ 400ms monotonicity under constant denominator!
    rc = LagrangianRiskController(RiskConstraintConfig(enabled=True, tail_delay_limit_s=0.22, drop_delay_cap_s=0.50))
    rc.lam_tail = 5.0
    # Deliver all: 999 fast in ep1, 1 slow in ep2 (constant denom n_steady=1000).
    t_ep1_del, _, _ = rc.epoch_costs({"delta_steady_delivered": 999, "delta_steady_isl_drops": 0, "delta_steady_tail_excess_s": 0.0}, 1, n_steady=1000)
    t_ep2_del, _, _ = rc.epoch_costs({"delta_steady_delivered": 1, "delta_steady_isl_drops": 0, "delta_steady_tail_excess_s": 0.18}, 1, n_steady=1000)
    ret_deliver = (100.0 - 5.0 * (t_ep1_del + t_ep2_del))
    # Drop the 1 slow packet in ep1 alongside the 999 fast packets:
    t_ep1_drp, _, _ = rc.epoch_costs({"delta_steady_delivered": 999, "delta_steady_isl_drops": 1, "delta_steady_tail_excess_s": 0.0}, 1, n_steady=1000)
    ret_drop = (99.9 - 5.0 * t_ep1_drp)
    assert t_ep1_drp > (t_ep1_del + t_ep2_del)
    assert ret_deliver > ret_drop

    # 111-F: Equal-episode weighting (1 record ep A=+0.20, 9 records ep B=-0.10 -> mean=+0.05 -> lam_tail=0.0025)!
    tr = CorridorMAPPOTrainer(CorridorMAPPOConfig(mode="C4_full", hidden_dim=8), seed=1)
    dummy_recs = [
        {"constraint_only": True, "episode_id": 1, "ep_steady_eligible": True, "ep_tail_viol": 0.20, "ep_reo_rate": 0.0, "ep_sw_rate": 0.0},
    ] + [
        {"constraint_only": True, "episode_id": 2, "ep_steady_eligible": True, "ep_tail_viol": -0.10, "ep_reo_rate": 0.0, "ep_sw_rate": 0.0}
        for _ in range(9)
    ]
    m_eq = tr.update(dummy_recs)
    assert m_eq["lam_tail"] == pytest.approx(0.0025, abs=1e-6)

    # 111-I: Captured rollout behavior_log_probs at temperature=0.5 triggers exact KL early stop!
    tr_kl = CorridorMAPPOTrainer(
        CorridorMAPPOConfig(mode="C1_ippo", hidden_dim=16, use_causal_prior=True, use_persistence_head=True, target_kl_per_flow=0.015),
        seed=2,
    )
    fx = np.zeros((2, 16), dtype=np.float32)
    px = np.zeros((2, 3, 32), dtype=np.float32)
    px[:, 0, 29] = 1.0  # Strong prior logit contrast!
    vm = np.ones((2, 3), dtype=np.bool_)
    ks = np.array([0, 0], dtype=np.int32)
    acts, lp, _, beh_lp = tr_kl.actor.select_actions(
        fx, px, vm, deterministic=False, temperature=0.5, keep_slot=ks, return_behavior_logits=True
    )
    traj_kl = [
        {
            "done": False, "epoch": 1, "time_s": 0.05,
            "flow_x": fx, "path_x": px, "valid": vm, "keep_slot": ks,
            "actions": acts, "log_probs": lp, "behavior_log_probs": beh_lp,
            "candidate_paths": [], "critic": {"delta_steady_delivered": 1},
        },
        {"done": True, "epoch": 2, "time_s": 0.10, "critic": {"delta_steady_delivered": 1}},
    ]
    recs_kl = tr_kl.prepare_episode_records(traj_kl, {"steady_emitted_packets": 2, "steady_delivered_packets": 2}, warmup_s=0.0)
    m_kl = tr_kl.update(recs_kl)
    assert m_kl["kl_flow"] > 0.015 and m_kl["early_stopped"] == 1.0

    # 111-F/G2: Warmup decision MUST NOT suppress steady full-outage dual update!
    tr_mix = CorridorMAPPOTrainer(CorridorMAPPOConfig(mode="C4_full", hidden_dim=8), seed=4)
    traj_mix = [
        {
            "done": False, "epoch": 1, "time_s": 0.05,
            "flow_x": fx, "path_x": px, "valid": vm, "keep_slot": ks,
            "actions": acts, "log_probs": lp, "behavior_log_probs": beh_lp,
            "candidate_paths": [[[0, 1], [0, 2], [0, 3]], [[0, 1], [0, 2], [0, 3]]],
            "critic": {"delta_steady_delivered": 0},
        },
        {"done": True, "epoch": 2, "time_s": 0.60, "critic": {"delta_steady_delivered": 0}},
    ]
    recs_mix = tr_mix.prepare_episode_records(
        traj_mix,
        {"steady_emitted_packets": 1, "steady_delivered_packets": 0, "censored_cvar1_s": 0.50, "reordering_rate": 0.0},
        warmup_s=0.40,
    )
    assert recs_mix[0]["ep_steady_eligible"] is True
    m_mix = tr_mix.update(recs_mix)
    assert m_mix["lam_tail"] == pytest.approx(0.014, abs=1e-6)

    # 111-H2: Non-default and NaN risk thresholds rejected cleanly for native C4_full trajectories!
    for bad_lim, bad_cap in ((0.10, 0.80), (float("nan"), 0.50), (0.22, float("nan")), (float("inf"), 0.50)):
        with pytest.raises(ValueError):
            CorridorMAPPOTrainer(
                CorridorMAPPOConfig(
                    mode="C4_full",
                    hidden_dim=8,
                    risk=RiskConstraintConfig(enabled=True, tail_delay_limit_s=bad_lim, drop_delay_cap_s=bad_cap),
                ),
                seed=5,
            )

