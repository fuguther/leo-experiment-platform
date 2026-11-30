"""Adversarial contract tests for C1 PA-MSC-DMD.

These tests exercise the C1 module directly.  They intentionally do not use a
reference simulator and do not mutate shared contracts or the native kernel.
"""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from CODE.leo_sim.rl.routing_candidates.algorithms.pa_msc_dmd import (
    PAMSCDMDActorConfig,
    PAMSCDMDOnlinePolicy,
    PAMscDmdActor,
    BusyPeriodExternalityTarget,
    DualStateStore,
    busy_period_externality_target,
    c1_resource_supervision_loss,
)
from CODE.leo_sim.rl.routing_candidates.contracts import (
    CandidateObservation,
    CorridorResource,
    DecisionObservation,
    LinkSnapshot,
)


def _c1_inputs(*, batch: int = 1):
    x = torch.zeros((batch, 4, 4, 17), dtype=torch.float32)
    ctx = torch.zeros((batch, 4, 8), dtype=torch.float32)
    pair = torch.zeros((batch, 4, 4, 5), dtype=torch.float32)
    mask = torch.zeros((batch, 4), dtype=torch.bool)
    mask[:, :2] = True
    for b in range(batch):
        for k in range(2):
            # Two real resource slots per candidate.  Field 16 is the resource
            # existence mask, not the observation-valid field (which is 9).
            x[b, k, :2, 16] = 1.0
            x[b, k, 0, 0] = 0.20 + 0.03 * k
            x[b, k, 1, 0] = 0.15
            x[b, k, :2, 4] = 0.35 + 0.05 * k
            x[b, k, :2, 5] = 1.0
            x[b, k, :2, 8] = 0.30 + 0.05 * k
            x[b, k, :2, 12] = 0.25
            x[b, k, :2, 13] = 0.55
            x[b, k, :2, 14] = 1.0
            ctx[b, k] = torch.tensor(
                [0.30 + k * 0.02, 0.20, 0.15, 0.01 * k,
                 1.0 * k, 0.20, 0.25, 1.0], dtype=torch.float32)
        pair[b, 0, 1, 0] = 0.40
        pair[b, 1, 0, 0] = 0.40
        pair[b, 0, 1, 1] = 0.25
        pair[b, 1, 0, 1] = 0.25
        pair[b, 0, 1, 2] = 0.60
        pair[b, 1, 0, 2] = 0.60
        pair[b, 0, 1, 3] = 0.10
        pair[b, 1, 0, 3] = 0.10
        pair[b, torch.arange(4), torch.arange(4), 4] = 1.0
    return x, ctx, pair, mask


def _mirror_key(peer: int = 1, generation: int = 1):
    return (7, "N", peer, generation)


def _observation(now: float, decision_id: int, generation: int = 1) -> DecisionObservation:
    snapshots = []
    candidates = []
    for index, direction in enumerate(("N", "S")):
        peer = 10 + index
        resource_id = f"7:{direction}:{peer}:g{generation}"
        snap = LinkSnapshot(
            resource_id=resource_id,
            generation=generation,
            observed_at=now,
            received_at=now,
            valid_until=now + 0.05,
            rate_bps=60_000_000.0,
            queue_capacity_bits=2_400_000,
            data_wait_bits=100_000.0 + index * 10_000.0,
            control_wait_bits=2_000.0,
            current_residual_bits=30_000.0,
            propagation_s=0.02,
            remaining_contact_s=10.0,
            available=True,
            local=True,
            observed_arrival_bps=2_000_000.0,
        )
        snapshots.append(snap)
        slot = CorridorResource(
            link=snap,
            hop_index=0,
            direction=direction,
            peer=peer,
            query_time_s=now,
            horizon_s=0.1,
            valid=True,
        )
        candidates.append(CandidateObservation(
            action_index=index,
            direction=direction,
            peer=peer,
            resource_id=resource_id,
            path_nodes=(7, peer),
            path_resources=frozenset((resource_id,)),
            corridor=(slot,),
            remaining_hops=1,
            physical_remaining_s=0.02,
        ))
    return DecisionObservation(
        decision_id=decision_id,
        satellite=7,
        now_s=now,
        destination=99,
        packet_id=decision_id + 100,
        packet_bits=131_072,
        packet_generated_at_s=max(0.0, now - 0.02),
        packet_age_s=0.02,
        visited_nodes=(7,),
        candidates=tuple(candidates),
        local_control_wait_bits=0.0,
        advertisement_history={snap.resource_id: (snap,) for snap in snapshots},
        topology_version=1,
        run_id="c1-unit",
        rollout_id=1,
        event_seq=decision_id,
    )


def test_c1_full_sf_forward_executes_a_prime_b1_b2_b3_and_parameter_count():
    x, ctx, pair, mask = _c1_inputs()
    actor = PAMscDmdActor(PAMSCDMDActorConfig())
    y_prev = torch.tensor([[0.2, -0.1, 0.0, 0.0]])
    pi_prev = torch.tensor([[0.6, 0.4, 0.0, 0.0]])
    out = actor(
        x, ctx, pair, mask,
        y_prev=y_prev, pi_prev=pi_prev,
        dt_loc=torch.tensor([0.5]), eps_adm=0.0,
    )

    assert sum(p.numel() for p in actor.parameters()) == 12_480
    assert torch.isfinite(out.probs).all()
    assert torch.allclose(out.probs.sum(dim=-1), torch.ones(1))
    assert out.probs[0, 2:].eq(0).all()
    assert out.aux["variant"] == "C1-SF"
    assert out.aux["dmd_active"] is True
    assert out.aux["ext_pred"].shape == (1, 4, 4)
    assert out.aux["phi_ext"].shape == (1, 4, 4)
    assert out.aux["cf_a"].shape == (1, 4)
    assert out.aux["g_inst"].shape == (1, 4)
    assert out.aux["y_next"].shape == (1, 4)
    assert not torch.allclose(out.aux["cf_a"], torch.zeros_like(out.aux["cf_a"]))
    assert not torch.allclose(out.aux["ext_pred"], torch.zeros_like(out.aux["ext_pred"]))
    assert not torch.allclose(out.probs[:, :2], torch.full((1, 2), 0.5))


def test_c1_all_invalid_mask_is_zero_not_uniform_and_marks_fallback():
    x, ctx, pair, _mask = _c1_inputs()
    mask = torch.zeros((1, 4), dtype=torch.bool)
    actor = PAMscDmdActor()
    out = actor(x, ctx, pair, mask)
    assert torch.equal(out.probs, torch.zeros_like(out.probs))
    assert out.aux["fallback"] is True
    assert torch.isfinite(out.logits).all()


def test_c1_b2_masks_padding_and_uses_only_legal_previous_policy():
    x, ctx, pair, mask = _c1_inputs()
    actor = PAMscDmdActor()
    pi = torch.tensor([[0.6, 0.4, 0.0, 0.0]])
    clean = actor(x, ctx, pair, mask, pi_prev=pi)
    dirty_pair = pair.clone()
    dirty_pair[:, :, 2:, 0] = 100.0
    dirty_pair[:, 2:, :, 0] = 100.0
    dirty = actor(x, ctx, dirty_pair, mask, pi_prev=pi)
    assert torch.allclose(clean.aux["overlap_mat"], dirty.aux["overlap_mat"])
    assert torch.allclose(clean.aux["cf_a"], dirty.aux["cf_a"])


def test_c1_b3_sf_update_and_fixed_time_integral_are_distinct():
    x, ctx, pair, mask = _c1_inputs()
    y_prev = torch.tensor([[0.4, -0.2, 0.0, 0.0]])
    pi = torch.tensor([[0.7, 0.3, 0.0, 0.0]])
    sf = PAMscDmdActor(PAMSCDMDActorConfig(source_faithful=True))
    fixed = PAMscDmdActor(PAMSCDMDActorConfig(source_faithful=False))
    sf_out = sf(x, ctx, pair, mask, y_prev=y_prev, pi_prev=pi,
                dt_loc=torch.tensor([0.3]))
    fixed_out = fixed(x, ctx, pair, mask, y_prev=y_prev, pi_prev=pi,
                      dt_loc=torch.tensor([0.3]))
    assert sf_out.aux["variant"] == "C1-SF"
    assert fixed_out.aux["variant"] == "C1-FIX"
    assert sf_out.aux["dmd_active"] and fixed_out.aux["dmd_active"]
    decay = torch.exp(
        -torch.tensor([0.3])
        / (torch.nn.functional.softplus(fixed.log_tau_dmd).clamp_min(0.1) * 1.5))
    expected_fixed = decay * y_prev - (1.0 - decay) * fixed_out.aux["g_inst"]
    assert torch.allclose(fixed_out.aux["y_next"][:, :2], expected_fixed[:, :2], atol=1e-6)
    assert not torch.allclose(sf_out.aux["y_next"], fixed_out.aux["y_next"])


def test_c1_b3_disabled_is_explicit_instantaneous_arm_not_dmd():
    x, ctx, pair, mask = _c1_inputs()
    actor = PAMscDmdActor(PAMSCDMDActorConfig(b3_enabled=False))
    out = actor(x, ctx, pair, mask)
    assert out.y_next is None
    assert out.aux["dmd_active"] is False
    assert torch.isfinite(out.probs).all()
    assert torch.allclose(out.probs.sum(dim=-1), torch.ones(1))


def test_c1_detach_ext_grad_really_routes_gradient_only_to_ext_head():
    x, ctx, pair, mask = _c1_inputs()
    actor = PAMscDmdActor(PAMSCDMDActorConfig(detach_ext_grad=True))
    out = actor(x, ctx, pair, mask)
    loss = out.aux["ext_pred"].sum()
    loss.backward()
    assert actor.ext_head[0].weight.grad is not None
    assert actor.ext_head[0].weight.grad.abs().sum() > 0
    assert actor.res_enc[0].weight.grad is None or actor.res_enc[0].weight.grad.abs().sum() == 0

    actor2 = PAMscDmdActor(PAMSCDMDActorConfig(detach_ext_grad=False))
    out2 = actor2(x, ctx, pair, mask)
    out2.aux["ext_pred"].sum().backward()
    assert actor2.res_enc[0].weight.grad is not None
    assert actor2.res_enc[0].weight.grad.abs().sum() > 0


def test_c1_resource_supervision_uses_mask_and_empty_mask_is_zero():
    x, ctx, pair, mask = _c1_inputs()
    actor = PAMscDmdActor()
    out = actor(x, ctx, pair, mask)
    valid = torch.zeros((1, 4, 4), dtype=torch.bool)
    valid[0, 0, 0] = True
    target = torch.zeros_like(out.aux["w_casc"])
    loss = c1_resource_supervision_loss(
        out.aux["w_casc"], out.aux["psat_logit"], out.aux["ext_pred"],
        workload_target=target,
        saturation_target=torch.zeros_like(target),
        externality_target=torch.zeros_like(target),
        valid_mask=valid,
    )
    assert loss.valid_count == 1
    assert torch.isfinite(loss.total)
    grad = torch.autograd.grad(loss.externality, out.aux["ext_pred"], retain_graph=True)[0]
    assert grad[valid].abs().sum() > 0
    assert grad[~valid].eq(0).all()

    empty = c1_resource_supervision_loss(
        out.aux["w_casc"], out.aux["psat_logit"], out.aux["ext_pred"],
        workload_target=target,
        saturation_target=target,
        externality_target=target,
        valid_mask=torch.zeros_like(valid),
    )
    assert empty.valid_count == 0
    assert empty.coverage == 0.0
    assert torch.equal(empty.total.detach(), torch.tensor(0.0))

    # Each head has its own valid mask; a saturation mask cannot authorize an
    # externality target (or vice versa).
    only_work = c1_resource_supervision_loss(
        out.aux["w_casc"], out.aux["psat_logit"], out.aux["ext_pred"],
        workload_target=target,
        saturation_target=target,
        externality_target=target,
        workload_valid_mask=valid,
        saturation_valid_mask=torch.zeros_like(valid),
        externality_valid_mask=torch.zeros_like(valid),
    )
    assert only_work.valid_count == 1
    assert only_work.saturation.detach().item() == 0.0
    assert only_work.externality.detach().item() == 0.0


def test_busy_period_target_is_invalid_without_certified_end_and_reports_censor():
    valid = busy_period_externality_target(
        packet_bits=2.0,
        rate_bps=10.0,
        query_time_s=1.0,
        busy_end_s=1.2,
        query_work_bits=0.5,
        bits_ref=1.0,
        time_scale_s=0.1,
        overflow=1.0,
        overflow_coefficient=2.0,
        finite_insertion_does_not_change_busy_period=True,
    )
    assert valid.valid is True
    assert valid.value == pytest.approx(5.0)
    assert valid.censor is False
    assert valid.proxy_type == "fixed_arrival_busy_period_proxy"

    missing = busy_period_externality_target(
        packet_bits=2.0, rate_bps=10.0, query_time_s=1.0,
        busy_end_s=None, query_work_bits=0.5, bits_ref=1.0,
    )
    assert missing.valid is False
    assert missing.reason == "busy_end_missing"
    assert missing.value is None

    censored = busy_period_externality_target(
        packet_bits=2.0, rate_bps=10.0, query_time_s=1.0,
        busy_end_s=1.3, query_work_bits=0.5, bits_ref=1.0,
        horizon_s=0.2,
    )
    assert censored.valid is False
    assert censored.reason == "right_censored"
    assert censored.censor is True


def test_mirror_aligns_full_resource_key_and_normalizes_dt():
    store = DualStateStore(time_scale_s=0.1, dt_cap_norm=10.0)
    old_keys = (_mirror_key(1, 1), _mirror_key(2, 1),
                _mirror_key(3, 1), _mirror_key(4, 1))
    store.update(
        7, 99,
        torch.tensor([1.0, 2.0, 0.0, 0.0]),
        torch.tensor([0.5, 0.5, 0.0, 0.0]),
        torch.tensor([True, True, False, False]),
        0.1,
        resource_keys=old_keys,
    )
    current_keys = (_mirror_key(5, 1), _mirror_key(2, 1),
                    _mirror_key(6, 1), _mirror_key(7, 1))
    y, pi, dt = store.fetch_and_align(
        7, 99, torch.tensor([False, True, True, False]),
        0.3, resource_keys=current_keys,
    )
    assert y[0].item() == 0.0
    assert y[1].item() == pytest.approx(2.0)
    assert y[2].item() == pytest.approx(2.0)
    assert pi[1].item() == pytest.approx(1.0)
    assert pi[2].item() == pytest.approx(0.0)
    assert dt.item() == pytest.approx(2.0)

    # A generation change is a different ResourceKey; no retained state means
    # uniform legal pi and zero aligned mirror level, never a silent rematch.
    changed_keys = (_mirror_key(2, 2), _mirror_key(5, 2),
                    _mirror_key(6, 2), _mirror_key(7, 2))
    y2, pi2, dt2 = store.fetch_and_align(
        7, 99, torch.tensor([True, True, False, False]),
        0.5, resource_keys=changed_keys,
    )
    assert torch.equal(y2, torch.zeros_like(y2))
    assert torch.allclose(pi2, torch.tensor([0.5, 0.5, 0.0, 0.0]))
    assert dt2.item() == 0.0


def test_online_policy_logs_context_and_reconstructs_behaviour_probability():
    actor = PAMscDmdActor(PAMSCDMDActorConfig(exploration_floor=0.2))
    policy = PAMSCDMDOnlinePolicy(actor, deterministic=False, seed=3)
    obs = _observation(now=0.1, decision_id=1)
    decision = policy.act(obs)
    decision.validate(obs)
    trace = policy.decision_traces[1]
    assert trace["context"].legal_mask.shape == (4,)
    assert trace["context"].behaviour_probs is not None
    assert trace["old_logprob"] == pytest.approx(trace["behaviour_logprob"])
    probs = actor.behavior_probs(
        trace["output"].logits[0],
        trace["policy_legal_mask"],
        trace["behaviour_epsilon"],
    )
    assert torch.allclose(probs, trace["behaviour_distribution"], atol=1e-7)
    assert math.isclose(
        trace["behaviour_logprob"],
        float(torch.log(trace["behaviour_distribution"][decision.action_index]).item()),
        rel_tol=0.0, abs_tol=1e-7,
    )

    changed = _observation(now=0.12, decision_id=2, generation=2)
    policy.act(changed)
    second = policy.decision_traces[2]
    assert torch.equal(second["y_prev"], torch.zeros(4))
    assert torch.allclose(second["pi_prev"], torch.tensor([0.5, 0.5, 0.0, 0.0]))
