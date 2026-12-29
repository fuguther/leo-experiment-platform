"""Stage 1B v2 (PR #115) mandatory verification tests:
- test_closed_loop_replay
- test_all_action_bruteforce
- test_window_join
- test_sampling_and_weights
- test_conditional_qos
- test_training_guards_and_deployment
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

import _leo_core
from leo_fast.corridor_constraints import LagrangianRiskController, RiskConstraintConfig
from leo_fast.corridor_counterfactual import IncrementalComaHead
from leo_fast.corridor_fluid_env import create_fluid_simulation
from leo_fast.corridor_graph import (
    HeteroResourceCritic,
    PrivilegedCriticState,
    collate_critic_states,
)
from leo_fast.corridor_mappo import CorridorMAPPOConfig, CorridorMAPPOTrainer
from leo_fast.corridor_models import CorridorActor, CouplingContext, LocalBatch
from leo_fast.corridor_rollout import (
    CoupledPolicy,
    pack_corridor_selections,
    reference_action_for_row,
    run_corridor_episode,
    run_counterfactual_branches,
)
from leo_fast.tests.test_corridor_actor_batch import _ring_learned_cfg


def _make_v2_cfg(duration_s: float = 1.4, warmup_s: float = 0.2) -> dict:
    cfg = _ring_learned_cfg(duration_s=duration_s, min_dwell_s=0.1)
    cfg["warmup_s"] = warmup_s
    cfg["corridor"].update(actor_v2=True, fluid_failure_ads=True, identity_salt=12345)
    return cfg


def test_closed_loop_replay():
    cfg = _make_v2_cfg(duration_s=1.4, warmup_s=0.2)
    cells = [dict(lat_deg=0.0, lon_deg=lon) for lon in (0.0, 180.0)]
    trace = [
        dict(emit_time_s=0.01 + 0.02 * i, src_cell=0, dst_cell=1, bits=12000, flow_id=j)
        for i in range(65)
        for j in (1, 2)
    ]
    actor = CorridorActor(
        hidden_dim=16,
        actor_v2=True,
        mask_neighbor_ddv=True,
        use_causal_prior=True,
        local_resource=True,
        coupled=True,
    )
    policy = CoupledPolicy(actor, salt=98765, eps=0.02)

    sim = create_fluid_simulation(cfg, cells, trace, step_ms=1.0)
    sim.enable_attribution()

    # Advance to t = 0.20s (epoch 4) where flows are active and >= 1.0s remains.
    root_batch = None
    root_step = None
    for _ in range(4):
        b = sim.run_until_corridor_epoch(include_critic=True)
        _ = sim.take_attribution()
        if b["num_flows"] > 0:
            st = policy.propose(LocalBatch.from_batch(b))
            if int(b["epoch"]) == 4:
                root_batch = b
                root_step = st
                break
            sim.install_corridor_actions(int(b["epoch"]), pack_corridor_selections(b["flow_keys"], st.actions))
            policy.commit(st, st.actions)
        else:
            sim.install_corridor_actions(int(b["epoch"]), [])
    assert root_batch is not None and root_step is not None
    root_acts = root_step.actions.copy()
    valid = np.asarray(root_batch["valid"], dtype=bool)
    alt_slots = np.flatnonzero(valid[0])
    assert alt_slots.size >= 2
    ref_k = reference_action_for_row(valid[0], int(root_batch["keep_slot"][0]), root_batch["candidate_path_hashes"][0])
    other_k = int([k for k in alt_slots.tolist() if k != ref_k][0])

    # Compare serial (max_workers=1) vs parallel (max_workers=2) closed-loop 1.0s branch replay.
    overrides = [(0, ref_k), (0, other_k)]
    res_serial = run_counterfactual_branches(
        sim, root_batch, policy, root_step, root_acts, overrides,
        horizon_s=1.0, include_critic=True, max_workers=1,
    )
    res_par = run_counterfactual_branches(
        sim, root_batch, policy, root_step, root_acts, overrides,
        horizon_s=1.0, include_critic=True, max_workers=2,
    )
    assert len(res_serial) == 2 and len(res_par) == 2
    for rs, rp in zip(res_serial, res_par):
        assert rs["steps_advanced"] == 20  # 1.0s / 0.05s = 20 advances (root + 19 continuation)
        assert rp["steps_advanced"] == 20
        assert rs["cum_steady_delivered"] == rp["cum_steady_delivered"]
        assert rs["end_epoch"] == rp["end_epoch"]
        np.testing.assert_array_equal(
            rs["end_batch"]["candidate_path_hashes"],
            rp["end_batch"]["candidate_path_hashes"],
        )
        np.testing.assert_array_equal(rs["end_batch"]["flow_x"], rp["end_batch"]["flow_x"])
    # Parent simulator must remain completely unmutated at root_epoch.
    sim.install_corridor_actions(int(root_batch["epoch"]), pack_corridor_selections(root_batch["flow_keys"], root_acts))


def test_all_action_bruteforce():
    torch.manual_seed(17)
    H = 16
    critic = HeteroResourceCritic(hidden_dim=H, rounds=2, v2_context=False)
    head = IncrementalComaHead(hidden_dim=H, v2_heads=True)
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(std=0.2)

    # Build two graphs with mixed M (3 and 4), shared edges, and an edge-less zero-hop slot.
    st1 = PrivilegedCriticState(
        flow_x=torch.randn(3, 16),
        path_x=torch.randn(3, 3, 32),
        valid=torch.tensor([[True, True, True], [True, True, False], [True, True, True]]),
        keep_slot=torch.tensor([0, 1, 2]),
        flow_rates=torch.tensor([0.7, 0.5, 0.9]),
        edge_x=torch.randn(4, 6),
        inc_flow=torch.tensor([0, 0, 0, 1, 1, 2, 2]),
        inc_slot=torch.tensor([0, 0, 1, 0, 1, 0, 1]),
        inc_edge=torch.tensor([0, 1, 1, 1, 2, 0, 3]),
        num_flows=3,
        max_slots=3,
        num_edges=4,
    )
    st2 = PrivilegedCriticState(
        flow_x=torch.randn(2, 16),
        path_x=torch.randn(2, 4, 32),
        valid=torch.tensor([[True, True, True, False], [True, False, True, True]]),
        keep_slot=torch.tensor([1, 0]),
        flow_rates=torch.tensor([0.6, 0.4]),
        edge_x=torch.zeros(0, 6),
        inc_flow=torch.zeros(0, dtype=torch.long),
        inc_slot=torch.zeros(0, dtype=torch.long),
        inc_edge=torch.zeros(0, dtype=torch.long),
        num_flows=2,
        max_slots=4,
        num_edges=0,
    )
    acts1 = torch.tensor([0, 1, 1])
    refs1 = torch.tensor([2, 0, 0])
    acts2 = torch.tensor([1, 2])
    refs2 = torch.tensor([0, 3])
    bstate = collate_critic_states([st1, st2], actions_list=[acts1, acts2])
    all_act = torch.cat([acts1, acts2])
    all_ref = torch.cat([refs1, refs2])

    v_vec, h_f, h_p, h_e = critic.encode_batch(bstate)
    d_hat = head.all_action_differences(bstate, v_vec, h_f, h_p, h_e, all_act, all_ref)

    # Adding 1.0301 to v must leave D_hat bytes identical!
    d_hat_shift = head.all_action_differences(bstate, v_vec + 1.0301, h_f, h_p, h_e, all_act, all_ref)
    assert d_hat.detach().numpy().tobytes() == d_hat_shift.detach().numpy().tobytes()

    # Exact 0 at reference slot and invalid slots.
    f_idx = torch.arange(bstate.total_flows)
    assert torch.equal(d_hat[f_idx, all_ref], torch.zeros(bstate.total_flows))
    assert torch.equal(d_hat[~bstate.valid], torch.zeros((~bstate.valid).sum()))

    # Brute-force check against explicit joint_q_only_batch for every flow and every valid k.
    for fi in range(bstate.total_flows):
        gi = int(bstate.flow_graph[fi].item())
        a_ref = all_act.clone()
        a_ref[fi] = all_ref[fi]
        b_ref = replace(bstate, chosen_edge_load=None)
        q_ref = head.joint_q_only_batch(b_ref, v_vec, h_f, h_p, h_e, a_ref)[gi]
        for k in range(bstate.max_slots):
            if not bool(bstate.valid[fi, k]):
                continue
            a_k = all_act.clone()
            a_k[fi] = k
            q_k = head.joint_q_only_batch(b_ref, v_vec, h_f, h_p, h_e, a_k)[gi]
            expected = (q_k - q_ref).item()
            got = d_hat[fi, k].item()
            assert got == pytest.approx(expected, abs=2e-5, rel=1e-5)

    # Empty graph check.
    empty = PrivilegedCriticState(
        flow_x=torch.zeros(0, 16), path_x=torch.zeros(0, 3, 32), valid=torch.zeros(0, 3, dtype=torch.bool),
        keep_slot=torch.zeros(0, dtype=torch.long), flow_rates=torch.zeros(0), edge_x=torch.zeros(0, 6),
        inc_flow=torch.zeros(0, dtype=torch.long), inc_slot=torch.zeros(0, dtype=torch.long),
        inc_edge=torch.zeros(0, dtype=torch.long), num_flows=0, max_slots=3, num_edges=0,
    )
    d_empty = head.all_action_differences(
        empty, torch.zeros(()), torch.zeros(0, H), torch.zeros(0, 3, H), torch.zeros(0, H),
        torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long),
    )
    assert d_empty.shape == (0, 3)


def test_window_join():
    # Construct minimal synthetic trajectory with cohort of 5 at epoch 1 (t=0.05s):
    # +0.30s -> 2 delivered, +0.95s -> 1 ISL drop, +1.10s -> 2 delivered.
    trainer = CorridorMAPPOTrainer(
        CorridorMAPPOConfig(mode="C5_all_action", hidden_dim=16, critic_warmup_iters=0, rank_gate_min_pairs=0)
    )
    fk = np.array([[0, 0, 1, 7]], dtype=np.uint32)
    valid = np.array([[True, True, False]], dtype=bool)
    hashes = np.array([[10, 20, 0]], dtype=np.uint64)
    p = np.array([[0.6, 0.4, 0.0]], dtype=np.float64)
    lp = np.array([[np.log(0.6), np.log(0.4), -np.inf]], dtype=np.float64)

    def _dd(em=0, dl=0, idr=0, rdr=0, adr=0, ro=0, dly=0.0):
        return dict(
            epoch=np.array([1], dtype=np.uint64),
            flow_key=fk.copy(),
            emitted_pkts=np.array([em], dtype=np.uint64),
            delivered_pkts=np.array([dl], dtype=np.uint64),
            isl_dropped_pkts=np.array([idr], dtype=np.uint64),
            repair_dropped_pkts=np.array([rdr], dtype=np.uint64),
            access_dropped_pkts=np.array([adr], dtype=np.uint64),
            unresolved_pkts=np.array([0], dtype=np.uint64),
            reordered_pkts=np.array([ro], dtype=np.uint64),
            delay_sum_s=np.array([dly], dtype=np.float64),
        )

    def _ew(val=1.0):
        return dict(
            edge_key=np.array([(0 << 20) | 1], dtype=np.uint64),
            offered_bits=np.array([val]), admitted_bits=np.array([val]), served_bits=np.array([val]),
            dropped_bits=np.array([0.0]), max_queue_bits=np.array([val]), eff_cap_bps=np.array([1e8]),
            overflow_ms=np.array([0.0]),
        )

    step0 = dict(
        done=False, epoch=1, time_s=0.05, actor_schema=2, flow_keys=fk,
        flow_x=np.zeros((1, 16), np.float32), path_x=np.zeros((1, 3, 32), np.float32),
        valid=valid, keep_slot=np.array([0], np.int32), actions=np.array([0], np.int64),
        flow_extra_x=np.zeros((1, 2), np.float32), path_extra_x=np.zeros((1, 3, 5), np.float32),
        candidate_path_hashes=hashes, present=valid.astype(np.uint8), reason=np.array([0], np.uint8),
        episode_generation=np.array([1], np.uint32),
        local_flow=np.array([0], np.int32), local_slot=np.array([0], np.int32), local_edge=np.array([1], np.int32),
        installed_flow=np.array([0], np.uint32), installed_edge=np.array([1], np.uint32),
        prev_p=p, old_slot=np.array([0], np.int64), reset=np.array([False]), locked=np.array([False]),
        eps=0.02, q=p, behavior_probs=p, behavior_log_probs=lp, log_probs=np.array([lp[0, 0]]),
        entropies=np.array([-(p[0, 0] * lp[0, 0] + p[0, 1] * lp[0, 1])]),
        critic=dict(
            delta_steady_emitted=0, delta_steady_delivered=0, delta_steady_reordered=0, delta_steady_delay_sum_s=0.0,
            edge_x=np.zeros((1, 6), np.float32), edge_keys=np.array([(0 << 20) | 1], np.uint64),
            inc_flow=np.array([0], np.int32), inc_slot=np.array([0], np.int32), inc_edge=np.array([0], np.int32),
        ),
        attribution=dict(window_epoch=0, window_start_s=0.0, window_end_s=0.05, decision_deltas=_dd(), edge_windows=_ew(1.0)),
    )
    traj = [
        step0,
        dict(done=False, epoch=7, time_s=0.35, flow_x=np.zeros((0, 16), np.float32), critic={},
             attribution=dict(window_epoch=1, window_start_s=0.05, window_end_s=0.35, decision_deltas=_dd(em=5, dl=2, dly=0.2), edge_windows=_ew(2.0))),
        dict(done=False, epoch=20, time_s=1.00, flow_x=np.zeros((0, 16), np.float32), critic={},
             attribution=dict(window_epoch=2, window_start_s=0.35, window_end_s=1.00, decision_deltas=_dd(idr=1), edge_windows=_ew(3.0))),
        dict(done=True, epoch=23, time_s=1.15, critic={},
             attribution=dict(window_epoch=3, window_start_s=1.00, window_end_s=1.15, decision_deltas=_dd(dl=2, dly=0.3), edge_windows=_ew(4.0))),
    ]
    summary = dict(steady_emitted_packets=5, steady_delivered_packets=4, tail1pct_mean_delay_s=0.15, reordering_rate=0.0)

    rec_1s = trainer.prepare_intervention_records(traj, summary, horizon_s=1.0, duration_s=1.15, warmup_s=0.0)
    assert rec_1s[0]["flow_targets"][0, :6].tolist() == [5.0, 2.0, 1.0, 0.0, 0.0, 2.0]

    rec_term = trainer.prepare_intervention_records(traj, summary, horizon_s=5.0, duration_s=1.15, warmup_s=0.0)
    assert rec_term[0]["flow_targets"][0, :6].tolist() == [5.0, 4.0, 1.0, 0.0, 0.0, 0.0]

    # Perturbing future labels MUST leave current critic state embedding bytes identical!
    traj_pert = copy.deepcopy(traj)
    traj_pert[1]["attribution"]["decision_deltas"]["delivered_pkts"][:] = 999
    traj_pert[1]["attribution"]["edge_windows"]["offered_bits"][:] = 999999.0
    rec_pert = trainer.prepare_intervention_records(traj_pert, summary, horizon_s=1.0, duration_s=1.15, warmup_s=0.0)
    with torch.no_grad():
        e1 = trainer.critic.encode(rec_1s[0]["state"])
        e2 = trainer.critic.encode(rec_pert[0]["state"])
    for t1, t2 in zip(e1, e2):
        assert t1.numpy().tobytes() == t2.numpy().tobytes()

    # Constant target channels & empty masks must produce finite critic gradients.
    stats = trainer.update(rec_1s)
    assert np.isfinite(stats["critic_loss"])


def test_sampling_and_weights():
    # Enumerate all 2^2 Bernoulli inclusion outcomes for rho = (0.25, 0.50).
    z = torch.tensor([0.3, -0.2, 0.5], dtype=torch.double, requires_grad=True)
    m = torch.tensor([0.0, 0.4, -0.7], dtype=torch.double)
    d_true = torch.tensor([0.0, 1.2, -0.1], dtype=torch.double)
    rhos = [0.25, 0.50]

    # Exact objective and gradient
    p_exact = torch.softmax(z, dim=0)
    g_exact = torch.autograd.grad(-(p_exact * d_true).sum(), z)[0]

    exp_dtilde = torch.zeros_like(m)
    exp_grad = torch.zeros_like(z)
    for i1 in (0, 1):
        for i2 in (0, 1):
            prob = (rhos[0] if i1 else (1.0 - rhos[0])) * (rhos[1] if i2 else (1.0 - rhos[1]))
            dt = m.clone()
            if i1:
                dt[1] += (d_true[1] - m[1]) / rhos[0]
            if i2:
                dt[2] += (d_true[2] - m[2]) / rhos[1]
            exp_dtilde += prob * dt
            p = torch.softmax(z, dim=0)
            g = torch.autograd.grad(-(p * dt.detach()).sum(), z)[0]
            exp_grad += prob * g
    torch.testing.assert_close(exp_dtilde, d_true, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(exp_grad, g_exact, atol=1e-12, rtol=0.0)

    # Reject rho == 0 and verify equal-episode weighting unaffected by chunking + zero critic grads on actor step.
    cfg = _make_v2_cfg(duration_s=0.35, warmup_s=0.0)
    cells = [dict(lat_deg=0.0, lon_deg=lon) for lon in (0.0, 180.0)]
    trace = [dict(emit_time_s=0.01 + 0.02 * i, src_cell=0, dst_cell=1, bits=12000, flow_id=1) for i in range(15)]

    trainer_a = CorridorMAPPOTrainer(CorridorMAPPOConfig(
        mode="C5_all_action", hidden_dim=16, critic_warmup_iters=0, rank_gate_min_pairs=0,
        actor_passes=1, minibatch_epochs=1, critic_epochs=1, local_resource=True, coupled=True,
    ), seed=7)
    trainer_b = CorridorMAPPOTrainer(CorridorMAPPOConfig(
        mode="C5_all_action", hidden_dim=16, critic_warmup_iters=0, rank_gate_min_pairs=0,
        actor_passes=1, minibatch_epochs=64, critic_epochs=1, local_resource=True, coupled=True,
    ), seed=7)
    sim = create_fluid_simulation(cfg, cells, trace, step_ms=1.0)
    sim.enable_attribution()
    out = run_corridor_episode(sim, trainer_a.rollout_policy(salt=11), include_critic=True, record_trajectory=True, record_attribution=True)
    valid_ep = next(
        s for s in out["trajectory"]
        if not s["done"] and len(s["valid"]) > 0 and int(np.sum(s["valid"][0])) >= 2
    )
    alt = int(np.flatnonzero(valid_ep["valid"][0])[1])
    with pytest.raises(ValueError):
        trainer_a.prepare_intervention_records(
            out["trajectory"], out["summary"],
            labels=[dict(root_epoch=int(valid_ep["epoch"]), row_idx=0, alt_slot=alt, d_replay=0.5, rho=0.0)],
        )
    recs_a = trainer_a.prepare_intervention_records(out["trajectory"], out["summary"], warmup_s=0.0)
    recs_b = trainer_b.prepare_intervention_records(out["trajectory"], out["summary"], warmup_s=0.0)
    # Use identical frozen critic so actor update sees identical Dtilde under chunk=1 vs chunk=64.
    fc = copy.deepcopy(trainer_a.critic).eval()
    fh = copy.deepcopy(trainer_a.coma_head).eval()
    st_a = trainer_a.update_all_action(recs_a, frozen_critic=fc, frozen_coma=fh)
    st_b = trainer_b.update_all_action(recs_b, frozen_critic=fc, frozen_coma=fh)
    assert st_a["actor_updated"] == 1.0 and st_b["actor_updated"] == 1.0
    assert st_a["actor_loss"] == pytest.approx(st_b["actor_loss"], abs=1e-10)
    for pa, pb in zip(trainer_a.actor.parameters(), trainer_b.actor.parameters()):
        torch.testing.assert_close(pa, pb, atol=1e-6, rtol=1e-6)


def test_conditional_qos():
    ctrl = LagrangianRiskController(RiskConstraintConfig(
        enabled=True, risk_mode="delivered", tail_delay_limit_s=0.200, reorder_limit=0.015, lr_dual=0.1, max_lambda=5.0,
    ))
    with pytest.raises(ValueError):
        ctrl.epoch_costs({}, 1)
    with pytest.raises(ValueError):
        ctrl.update_multipliers(0.0, 0.0, 0.0)

    # N=100, D=80, W1=0.10s, 1 reordered (1/80 = 0.0125) -> util=80, g_tail=-0.1, g_reo=-0.0025.
    terms = ctrl.episode_terms(dict(
        steady_emitted_packets=100, steady_delivered_packets=80,
        tail1pct_mean_delay_s=0.10, reordering_rate=1.0 / 80.0,
    ))
    assert terms is not None
    assert terms[0] == pytest.approx(80.0, abs=1e-12)
    assert terms[1] == pytest.approx(-0.10, abs=1e-12)
    assert terms[2] == pytest.approx(-0.0025, abs=1e-12)

    # N=0 excluded.
    assert ctrl.episode_terms(dict(steady_emitted_packets=0, steady_delivered_packets=0)) is None

    # D=0, N>0 infeasible fallback.
    infeas = ctrl.episode_terms(dict(steady_emitted_packets=50, steady_delivered_packets=0))
    assert infeas == pytest.approx((0.0, 0.30, 0.985), abs=1e-12)

    # Signed ascent then compliance descent.
    l1 = ctrl.update_delivered([(0.10, 0.05)])
    assert l1["lam_tail"] == pytest.approx(0.01, abs=1e-12)
    assert l1["lam_reo"] == pytest.approx(0.005, abs=1e-12)
    assert l1["lam_sw"] == 0.0
    l2 = ctrl.update_delivered([(-0.05, -0.02)])
    assert l2["lam_tail"] == pytest.approx(0.005, abs=1e-12)
    assert l2["lam_reo"] == pytest.approx(0.003, abs=1e-12)
    l3 = ctrl.update_delivered([(-1.0, -1.0)])
    assert l3["lam_tail"] == 0.0 and l3["lam_reo"] == 0.0


def test_training_guards_and_deployment():
    cfg = _make_v2_cfg(duration_s=0.45, warmup_s=0.0)
    cells = [dict(lat_deg=0.0, lon_deg=lon) for lon in (0.0, 180.0)]
    trace = [dict(emit_time_s=0.01 + 0.02 * i, src_cell=0, dst_cell=1, bits=12000, flow_id=1) for i in range(20)]

    trainer = CorridorMAPPOTrainer(CorridorMAPPOConfig(
        mode="C5_all_action", hidden_dim=16, critic_warmup_iters=5, rank_gate_min_pairs=10,
        rank_gate_min_acc=0.55, local_resource=True, coupled=True, critic_epochs=1,
    ), seed=5)
    sim = create_fluid_simulation(cfg, cells, trace, step_ms=1.0)
    sim.enable_attribution()
    pol = trainer.rollout_policy(salt=77)
    out = run_corridor_episode(sim, pol, include_critic=True, record_trajectory=True, record_attribution=True)

    # Pure actor bundle contains zero critic/branch/label/history keys.
    bundle = trainer.export_actor_bundle()
    assert set(bundle.keys()) == {"config", "state_dict"}
    assert all("critic" not in k and "coma" not in k for k in bundle["state_dict"])
    nonempty = sum(1 for s in out["trajectory"] if not s["done"] and len(s["valid"]) > 0)
    assert out["timing"]["actor_forward_calls"] == nonempty

    recs = trainer.prepare_intervention_records(out["trajectory"], out["summary"], warmup_s=0.0)
    before_bytes = {k: v.detach().numpy().tobytes() for k, v in trainer.actor.state_dict().items()}

    # First 5 iterations: warmup blocks actor updates completely.
    for _ in range(5):
        st = trainer.update(recs)
        assert st["actor_updated"] == 0.0
    for k, v in trainer.actor.state_dict().items():
        assert v.detach().numpy().tobytes() == before_bytes[k]

    # Iteration 6: warmup passed, but rank gate fails (0 val pairs < 10) -> actor still frozen!
    st6 = trainer.update(recs)
    assert st6["actor_updated"] == 0.0
    for k, v in trainer.actor.state_dict().items():
        assert v.detach().numpy().tobytes() == before_bytes[k]

    # Excessive KL rollback restores BOTH actor weights AND actor_opt state!
    trainer_rb = CorridorMAPPOTrainer(CorridorMAPPOConfig(
        mode="C5_all_action", hidden_dim=16, critic_warmup_iters=0, rank_gate_min_pairs=0,
        actor_lr=5.0, target_kl_per_flow=1e-9, local_resource=True, coupled=True, critic_epochs=1,
    ), seed=5)
    with torch.no_grad():
        for p in trainer_rb.coma_head.parameters():
            p.normal_(std=1.0)
    w_before = {k: v.detach().numpy().tobytes() for k, v in trainer_rb.actor.state_dict().items()}
    opt_before = copy.deepcopy(trainer_rb.actor_opt.state_dict())
    st_rb = trainer_rb.update(recs)
    assert st_rb["rolled_back"] == 1.0 and st_rb["actor_updated"] == 0.0
    for k, v in trainer_rb.actor.state_dict().items():
        assert v.detach().numpy().tobytes() == w_before[k]
    assert trainer_rb.actor_opt.state_dict() == opt_before
