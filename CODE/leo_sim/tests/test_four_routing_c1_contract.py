"""Adversarial contract tests for C1 PA-MSC-DMD.

These tests exercise the C1 module directly.  They intentionally do not use a
reference simulator and do not mutate shared contracts or the native kernel.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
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
from CODE.leo_sim.rl.routing_candidates.labels import _c1_native_resource_targets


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


def test_c1_source_decoded_scalars_and_loss_coefficients():
    actor = PAMscDmdActor()
    assert actor.log_alpha_phys.item() == pytest.approx(0.0)
    assert actor.log_alpha_hop.item() == pytest.approx(-0.5)
    assert actor.log_alpha_cont.item() == pytest.approx(0.0)
    assert actor.log_tau_dmd.item() == pytest.approx(0.4)
    assert actor.log_eta_0.item() == pytest.approx(-1.5)
    assert actor.log_theta_aoi.item() == pytest.approx(-0.5)
    assert actor.log_theta_kappa.item() == pytest.approx(-0.5)

    predictions = torch.zeros((1, 4, 4), dtype=torch.float32)
    valid = torch.zeros_like(predictions, dtype=torch.bool)
    valid[0, 0, 0] = True
    loss = c1_resource_supervision_loss(
        predictions, predictions, predictions,
        workload_target=torch.zeros_like(predictions),
        saturation_target=torch.ones_like(predictions),
        externality_target=torch.zeros_like(predictions),
        valid_mask=valid,
    )
    assert loss.saturation.item() == pytest.approx(math.log(2.0), rel=1e-5)
    assert loss.total.item() == pytest.approx(0.5 * math.log(2.0), rel=1e-5)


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


def _c1_native_offer(**overrides):
    offer = {
        "kind": "candidate_offer",
        "event_semantics": "candidate_query",
        "at": 1.0,
        "sat": 7,
        "direction": "N",
        "peer": 10,
        "generation": 1,
        "packet_id": 3,
        "bits": 2.0,
        "rate_bps": 10.0,
        "capacity_bits": 10.0,
        "data_queue_bits": 0.5,
        "control_queue_bits": 0.0,
        "current_id": None,
        "current_bits": None,
        "current_remaining_bits": None,
    }
    offer.update(overrides)
    return offer


def _native_event(at, event, *, direction="N", peer=10, in_service=False,
                  data_queue_bits=0, control_queue_bits=0, sequence=1):
    return {
        "kind": "native_service_event",
        "at": at,
        "event": event,
        "event_sequence": sequence,
        "sat": 7,
        "direction": direction,
        "peer": peer,
        "generation": 1,
        "in_service": in_service,
        "data_queue_bits": data_queue_bits,
        "control_queue_bits": control_queue_bits,
    }


def test_c1_native_targets_keep_workload_saturation_and_busy_masks_independent():
    offer = _c1_native_offer()
    events = [
        _native_event(0.5, "service_exit", sequence=1),
        _native_event(1.1, "enqueue_data", sequence=2),
        _native_event(1.2, "service_exit", sequence=3),
        _native_event(1.2, "service_exit", direction="S", peer=11, sequence=4),
    ]
    replay = SimpleNamespace(delta_data_rejected=1, delta_control_rejected=0)
    targets = _c1_native_resource_targets(
        offer, events, replay, t=1.0, horizon_s=0.3, bits_ref=1.0,
        overflow_coefficient=2.0, saturation_threshold=0.05,
        rate_continuity_certified=True, priority_unchanged=True,
    )

    assert targets.workload_valid is True
    assert targets.workload_norm == pytest.approx(0.05)
    assert targets.saturation_valid is True
    assert targets.saturation == pytest.approx(1.0)
    assert targets.busy_end_s == pytest.approx(1.2)
    assert targets.externality_valid is True
    assert targets.externality == pytest.approx(5.0)
    fields = targets.as_label_fields()
    assert fields["c1_workload_valid"] is True
    assert fields["c1_saturation_valid"] is True
    assert fields["c1_externality_valid"] is True
    assert fields["c1_valid"] is True

    missing_current = _c1_native_resource_targets(
        _c1_native_offer(current_id=3, current_remaining_bits=None),
        events, replay, t=1.0, horizon_s=0.3, bits_ref=1.0,
        saturation_threshold=0.05,
    )
    assert missing_current.saturation_valid is True
    assert missing_current.workload_valid is False
    assert missing_current.workload_reason == "current_residual_unknown"
    assert missing_current.externality_valid is False


def test_c1_busy_end_requires_a_real_service_exit_and_rejects_changed_conditions():
    offer = _c1_native_offer()
    replay = SimpleNamespace(delta_data_rejected=0, delta_control_rejected=0)
    enqueue_only = [_native_event(1.2, "enqueue_data", sequence=1)]
    targets = _c1_native_resource_targets(
        offer, enqueue_only, replay, t=1.0, horizon_s=0.3, bits_ref=1.0,
    )
    assert targets.workload_valid is True
    assert targets.saturation_valid is True
    assert targets.externality_valid is False
    assert targets.censor is True
    assert targets.externality_reason == "right_censored"

    valid_event = [_native_event(1.2, "service_exit", sequence=1)]
    changed_rate = _c1_native_resource_targets(
        offer, valid_event, replay, t=1.0, horizon_s=0.3, bits_ref=1.0,
        rate_continuity_certified=False,
    )
    assert changed_rate.workload_valid is True
    assert changed_rate.saturation_valid is True
    assert changed_rate.externality_valid is False
    assert changed_rate.externality_reason == "rate_continuity_unverified"

    changed_priority = _c1_native_resource_targets(
        offer, valid_event, replay, t=1.0, horizon_s=0.3, bits_ref=1.0,
        priority_unchanged=False,
    )
    assert changed_priority.externality_valid is False
    assert changed_priority.externality_reason == "priority_changed"


def test_c1_supervision_counts_each_head_and_rejects_nonbinary_saturation():
    x, ctx, pair, mask = _c1_inputs()
    actor = PAMscDmdActor()
    out = actor(x, ctx, pair, mask)
    target = torch.zeros_like(out.aux["w_casc"])
    work = torch.zeros_like(target, dtype=torch.bool)
    sat = torch.zeros_like(target, dtype=torch.bool)
    ext = torch.zeros_like(target, dtype=torch.bool)
    work[0, 0, 0] = True
    sat[0, 1, 0] = True
    ext[0, 0, 1] = True
    loss = c1_resource_supervision_loss(
        out.aux["w_casc"], out.aux["psat_logit"], out.aux["ext_pred"],
        workload_target=target,
        saturation_target=target,
        externality_target=target,
        workload_valid_mask=work,
        saturation_valid_mask=sat,
        externality_valid_mask=ext,
    )
    assert loss.valid_count == 3
    assert loss.workload_valid_count == 1
    assert loss.saturation_valid_count == 1
    assert loss.externality_valid_count == 1

    invalid = target.clone()
    invalid[0, 1, 0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        c1_resource_supervision_loss(
            out.aux["w_casc"], out.aux["psat_logit"], out.aux["ext_pred"],
            saturation_target=invalid,
            saturation_valid_mask=sat,
        )


@pytest.mark.skipif(not torch, reason="dedicated PyTorch runtime unavailable")
def test_c1_agent_bce_and_regression_losses_use_independent_head_masks():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    state = build_contract_observation(
        CONTRACT_PA_MSC_DMD,
        _view(now=0.1, pid=1, decision_id=77, hop_index=0),
        decision_id=77, hop_index=0)
    action = agent.choose(state, mask, 0.1)
    agent.remember_with_cost(
        state, action, 1.0, state, mask, True,
        decision_id=77, decision_at=0.1, stable_decision_key="1:0")
    transition = agent.replay_transitions[-1]

    base_label = {
        "query_at_s": 0.1,
        "resource_scope": "first_hop_link",
        "hop_index": 0,
        "c1_workload_norm": 0.25,
        "c1_workload_valid": False,
        "c1_saturation": 1.0,
        "c1_saturation_valid": True,
        "c1_busy_externality": 3.0,
        "c1_externality_valid": False,
    }
    agent.set_auxiliary_labels({
        "1:0": {"by_action": {action: base_label}}
    })
    for parameter in agent.actor.parameters():
        parameter.grad = None
    loss = agent._update_auxiliary_loss([transition], {})
    assert loss is not None
    loss.backward()
    assert agent._last_c1_supervision_stats == {
        "workload_valid_count": 0,
        "saturation_valid_count": 1,
        "externality_valid_count": 0,
        "loss_terms": 1,
    }
    assert agent.actor.head_psat.weight.grad is not None
    assert agent.actor.head_psat.weight.grad.abs().sum() > 0
    assert agent.actor.ext_head[0].weight.grad is None or (
        agent.actor.ext_head[0].weight.grad.abs().sum() == 0)
    assert agent.actor.head_arr_resid.weight.grad is None or (
        agent.actor.head_arr_resid.weight.grad.abs().sum() == 0)

    ext_label = dict(base_label)
    ext_label.update({
        "c1_saturation_valid": False,
        "c1_externality_valid": True,
    })
    agent.set_auxiliary_labels({"1:0": {"by_action": {action: ext_label}}})
    for parameter in agent.actor.parameters():
        parameter.grad = None
    loss = agent._update_auxiliary_loss([transition], {})
    assert loss is not None
    loss.backward()
    assert agent._last_c1_supervision_stats["externality_valid_count"] == 1
    assert agent.actor.ext_head[0].weight.grad is not None
    assert agent.actor.ext_head[0].weight.grad.abs().sum() > 0
    assert agent.actor.head_psat.weight.grad is None or (
        agent.actor.head_psat.weight.grad.abs().sum() == 0)

    legacy_label = {
        "query_at_s": 0.1,
        "resource_scope": "first_hop_link",
        "hop_index": 0,
        "native_checked": True,
        "replay_checked": True,
        "q_true_norm": 0.2,
        "c1_valid": True,
        "c1_busy_externality": 1.5,
    }
    agent.set_auxiliary_labels({"1:0": {"by_action": {action: legacy_label}}})
    loss = agent._update_auxiliary_loss([transition], {})
    assert loss is not None
    assert agent._last_c1_supervision_stats == {
        "workload_valid_count": 1,
        "saturation_valid_count": 0,
        "externality_valid_count": 1,
        "loss_terms": 1,
    }


@pytest.mark.skipif(not torch, reason="dedicated PyTorch runtime unavailable")
def test_c1_source_faithful_returns_use_10ms_gamma_and_400ms_bootstrap():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _Transition
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    state = build_contract_observation(
        CONTRACT_PA_MSC_DMD,
        _view(now=0.0, pid=1, decision_id=1, hop_index=0),
        decision_id=1, hop_index=0)
    next_mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    team = torch.zeros(48, dtype=torch.float32).numpy()
    for step in range(41):
        now = step * 0.01
        team_reward = 1.0 if step == 0 else 2.0 if step == 20 else 99.0 if step == 40 else 0.0
        agent.replay_transitions.append(_Transition(
            state=state.copy(), action="N", policy_action_index=1,
            behaviour_logprob=0.0, value=0.0, reward=1000.0,
            next_state=state.copy(), next_mask=next_mask, done=False,
            cost=0.0, pid=1, now=now, rollout_id=agent.current_rollout_id,
            decision_id=step + 1, stable_decision_key=f"1:{step}",
            team_state=team.copy(), next_team_state=team.copy(),
            team_reward=team_reward, cohort_id="c1-return-fixture",
            event_seq=step,
        ))
    agent._central_value = lambda _team_state, _fallback, **_kw: torch.tensor(2.0)
    returns = agent._training_returns()
    expected = 1.0 + 0.99 ** 20 * 2.0 + 0.99 ** 40 * 2.0
    assert returns[0] == pytest.approx(expected)
    assert agent._last_return_stats["gamma"] == pytest.approx(0.99)
    assert agent._last_return_stats["time_step_s"] == pytest.approx(0.01)
    assert agent._last_return_stats["horizon_steps"] == 40
    assert agent._last_return_stats["reward_stream_exact_10ms"] is False

    terminal_agent = create_learner(
        CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    for step in range(2):
        terminal_agent.replay_transitions.append(_Transition(
            state=state.copy(), action="N", policy_action_index=1,
            behaviour_logprob=0.0, value=0.0, reward=0.0,
            next_state=state.copy(), next_mask=next_mask,
            done=step == 1, cost=0.0, pid=2, now=step * 0.01,
            rollout_id=terminal_agent.current_rollout_id,
            decision_id=step + 1, stable_decision_key=f"2:{step}",
            team_state=team.copy(), next_team_state=team.copy(),
            team_reward=1.0, cohort_id="c1-terminal-fixture", event_seq=step,
        ))
    terminal_returns = terminal_agent._training_returns()
    assert terminal_returns[0] == pytest.approx(1.0 + 0.99)

    stop_agent = create_learner(
        CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    for step, reward, done_global in ((0, 1.0, False), (40, 5.0, True)):
        stop_agent.replay_transitions.append(_Transition(
            state=state.copy(), action="N", policy_action_index=1,
            behaviour_logprob=0.0, value=0.0, reward=0.0,
            next_state=state.copy(), next_mask=next_mask, done=False,
            cost=0.0, pid=3, now=step * 0.01,
            rollout_id=stop_agent.current_rollout_id,
            decision_id=step + 1, stable_decision_key=f"3:{step}",
            team_state=team.copy(), next_team_state=team.copy(),
            team_reward=reward, cohort_id="c1-cohort-stop-fixture",
            done_global=done_global, event_seq=step,
        ))
    stop_agent._central_value = lambda _team_state, _fallback: torch.tensor(2.0)
    stop_returns = stop_agent._training_returns()
    assert stop_returns[0] == pytest.approx(1.0 + 0.99 ** 40 * 5.0)
    assert stop_agent._last_return_stats["cohort_stop_no_bootstrap_count"] >= 1


def test_c1_global_cohort_terminal_returns_use_10ms_bins_and_400ms_bootstrap():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _Transition
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    state = build_contract_observation(
        CONTRACT_PA_MSC_DMD,
        _view(now=0.0, pid=1, decision_id=1, hop_index=0),
        decision_id=1, hop_index=0)
    team = torch.zeros(48, dtype=torch.float32).numpy()
    base = dict(
        state=state.copy(), action="N", policy_action_index=1,
        behaviour_logprob=0.0, value=0.0, reward=1000.0,
        next_state=state.copy(),
        next_mask=np.asarray([False, True, True, False, False], dtype=bool),
        done=False, cost=0.0, rollout_id=agent.current_rollout_id,
        team_state=team.copy(), next_team_state=team.copy(),
        cohort_id="global-c1", event_seq=0)
    agent.replay_transitions.extend([
        _Transition(pid=1, now=0.0, decision_id=1, stable_decision_key="1:0",
                    **base),
        _Transition(pid=1, now=0.4, decision_id=2, stable_decision_key="1:1",
                    **{**base, "policy_action_index": None}),
    ])
    agent.set_cohort_terminal_rewards([
        {"packet_id": 1, "at_s": 0.1, "decision_id": 1,
         "outcome": "DELIVERED", "reward": -1.0},
        # No actor transition exists for packet 77.  It still participates in
        # the global full-cohort return.
        {"packet_id": 77, "at_s": 0.2, "decision_id": -1,
         "outcome": "ISL_QUEUE_OVERFLOW", "reward": -2.0},
    ])
    agent._central_value = lambda _team_state, _fallback, **_kw: torch.tensor(2.0)
    returns = agent._c1_source_faithful_returns()
    expected = -(0.99 ** 10) - 2.0 * (0.99 ** 20) + 2.0 * (0.99 ** 40)
    assert returns[0] == pytest.approx(expected)
    assert agent._last_return_stats["reward_stream_exact_10ms"] is True
    assert agent._last_return_stats["terminal_reward_count"] == 2

    import copy
    late_agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    late_agent.replay_transitions = copy.deepcopy(agent.replay_transitions)
    late_agent.replay_transitions[1].now = 0.405
    late_agent.set_cohort_terminal_rewards(agent._cohort_terminal_rewards)
    late_agent._central_value = lambda _team_state, _fallback, **_kw: torch.tensor(2.0)
    late_agent._c1_source_faithful_returns()
    assert late_agent._last_return_stats["reward_stream_exact_10ms"] is False
    assert late_agent._last_return_stats["late_boundary_fallback_count"] == 1


def test_c1_mirror_advances_only_after_native_commit():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    state = build_contract_observation(
        CONTRACT_PA_MSC_DMD,
        _view(now=0.1, pid=7, decision_id=1, hop_index=0),
        decision_id=1, hop_index=0)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    agent.choose(state, mask, 0.1)
    assert agent._mirror == {}
    assert 1 in agent._staged_memory
    assert agent.commit_decision(
        1, attempt_id="attempt-1", now_s=0.1, committed=True) is True
    assert 1 not in agent._staged_memory
    assert agent._mirror


def test_c1_pair_relation_keeps_physical_pressure_and_apparent_load_distinct():
    from CODE.leo_sim.rl.routing_candidates.features import build_pa_msc_dmd_inputs

    shared = LinkSnapshot(
        resource_id="isl:20:7:N:g1", generation=1, observed_at=0.1,
        received_at=0.1, valid_until=0.5, rate_bps=60_000_000.0,
        queue_capacity_bits=2_400_000, data_wait_bits=1_200_000.0,
        control_wait_bits=720_000.0, current_residual_bits=600_000.0,
        propagation_s=0.02, remaining_contact_s=1.0, available=True,
        local=False)
    shared_slot = CorridorResource(
        link=shared, hop_index=1, direction="N", peer=7,
        query_time_s=0.12, horizon_s=0.1, valid=True)
    candidates = []
    for index, direction in enumerate(("N", "S")):
        local = LinkSnapshot(
            resource_id=f"isl:7:{10 + index}:{direction}:g1", generation=1,
            observed_at=0.1, received_at=0.1, valid_until=0.5,
            rate_bps=60_000_000.0, queue_capacity_bits=2_400_000,
            data_wait_bits=(0.0 if index == 0 else 600_000.0),
            control_wait_bits=0.0,
            current_residual_bits=0.0, propagation_s=0.02,
            remaining_contact_s=1.0, available=True, local=True)
        candidates.append(CandidateObservation(
            action_index=index, direction=direction, peer=10 + index,
            resource_id=local.resource_id, path_nodes=(7, 10 + index, 7),
            path_resources=frozenset((local.resource_id, shared.resource_id)),
            corridor=(
                CorridorResource(
                    link=local, hop_index=0, direction=direction,
                    peer=10 + index, query_time_s=0.1, horizon_s=0.1,
                    valid=True),
                shared_slot,
            ), remaining_hops=2, physical_remaining_s=0.04))
    obs = DecisionObservation(
        decision_id=1, satellite=7, now_s=0.1, destination=99,
        packet_id=1, packet_bits=131_072, packet_generated_at_s=0.08,
        packet_age_s=0.02, visited_nodes=(7,), candidates=tuple(candidates),
        local_control_wait_bits=0.0, advertisement_history={}, topology_version=1)
    inputs = build_pa_msc_dmd_inputs(obs)
    physical = float(inputs.pair_rel[0, 1, 2])
    apparent = float(inputs.pair_rel[0, 1, 3])
    assert physical == pytest.approx(0.3, abs=1e-5)
    assert apparent == pytest.approx(1.0, abs=1e-5)
    assert physical != apparent
    delta = float(inputs.pair_rel[0, 1, 1])
    assert 0.0 < delta < 1.0
    actor = PAMscDmdActor(PAMSCDMDActorConfig())
    out = actor(
        inputs.res_phys_resid.unsqueeze(0), inputs.cand_ctx.unsqueeze(0),
        inputs.pair_rel.unsqueeze(0), inputs.cand_mask.unsqueeze(0))
    assert float(out.aux["b2_time_factor"][0, 0, 1]) == pytest.approx(
        1.0 - delta, abs=1e-6)


def test_c1_arrival_prior_and_endpoint_flags_do_not_reuse_queue_net_change():
    from CODE.leo_sim.rl.routing_candidates.features import build_pa_msc_dmd_inputs

    def snapshot(*, observed_arrival_bps=None):
        return LinkSnapshot(
            resource_id="isl:7:10:N:g1", generation=1, observed_at=0.1,
            received_at=0.1, valid_until=0.5, rate_bps=60_000_000.0,
            queue_capacity_bits=1_000_000, data_wait_bits=400_000.0,
            control_wait_bits=300_000.0, current_residual_bits=0.0,
            propagation_s=0.02, remaining_contact_s=1.0, available=True,
            local=True, observed_arrival_bps=observed_arrival_bps)

    older = LinkSnapshot(
        resource_id="isl:7:10:N:g1", generation=1, observed_at=0.05,
        received_at=0.05, valid_until=0.5, rate_bps=60_000_000.0,
        queue_capacity_bits=1_000_000, data_wait_bits=0.0,
        control_wait_bits=0.0, current_residual_bits=0.0,
        propagation_s=0.02, remaining_contact_s=1.0, available=True,
        local=True)

    def observation(link):
        slot = CorridorResource(
            link=link, hop_index=0, direction="N", peer=10,
            query_time_s=0.1, horizon_s=0.1, valid=True)
        candidate = CandidateObservation(
            action_index=0, direction="N", peer=10,
            resource_id=link.resource_id, path_nodes=(7, 10),
            path_resources=frozenset((link.resource_id,)),
            corridor=(slot,), remaining_hops=1, physical_remaining_s=0.02)
        return DecisionObservation(
            decision_id=1, satellite=7, now_s=0.1, destination=99,
            packet_id=1, packet_bits=131_072, packet_generated_at_s=0.08,
            packet_age_s=0.02, visited_nodes=(7,), candidates=(candidate,),
            local_control_wait_bits=0.0,
            advertisement_history={link.resource_id: (older, link)},
            topology_version=1)

    unavailable = build_pa_msc_dmd_inputs(observation(snapshot()))
    # The two-snapshot queue would imply a large net change, but it is not an
    # arrival/load measurement and therefore cannot set the B1 prior.
    assert float(unavailable.res_phys_resid[0, 0, 4]) == 0.0
    assert float(unavailable.res_phys_resid[0, 0, 5]) == 0.0
    # data=400k and control=300k.  Counting control twice would falsely mark a
    # 1.0M buffer full.
    assert float(unavailable.res_phys_resid[0, 0, 6]) == 0.0
    assert float(unavailable.res_phys_resid[0, 0, 7]) == 0.0

    available = build_pa_msc_dmd_inputs(
        observation(snapshot(observed_arrival_bps=12_000_000.0)))
    assert float(available.res_phys_resid[0, 0, 4]) == pytest.approx(0.2)
    assert float(available.res_phys_resid[0, 0, 5]) == 1.0


def test_c1_workload_range_is_explicit_and_fix_variant_extends_bound():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _Transition
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    x, ctx, pair, mask = _c1_inputs()
    x[..., 0] = 3.2
    sf = PAMscDmdActor(PAMSCDMDActorConfig())
    fixed = PAMscDmdActor(PAMSCDMDActorConfig(
        source_faithful=False, fixed_variant=True,
        workload_upper_bound=4.0))
    sf_out = sf(x, ctx, pair, mask)
    fixed_out = fixed(x, ctx, pair, mask)
    assert float(sf_out.aux["w_casc"].detach().max()) <= 1.0 + 1e-6
    assert float(fixed_out.aux["w_casc"].detach().max()) > 1.0
    assert float(fixed_out.aux["w_casc"].detach().max()) <= 4.0 + 1e-6

    def agent_and_transition(variant):
        cfg = _agent_cfg("pa_msc_dmd")
        cfg["candidate_variant"] = variant
        cfg["candidate_c1_workload_upper_bound"] = 4.0 if variant == "fix" else 1.0
        agent = create_learner(CONTRACT_PA_MSC_DMD, cfg, 11)
        state = build_contract_observation(
            CONTRACT_PA_MSC_DMD,
            _view(now=0.1, pid=1, decision_id=1, hop_index=0),
            decision_id=1, hop_index=0)
        tr = _Transition(
            state=state.copy(), action="N", policy_action_index=1,
            behaviour_logprob=0.0, value=0.0, reward=0.0,
            next_state=state.copy(),
            next_mask=np.asarray([False, True, True, False, False], dtype=bool),
            done=True, cost=0.0, context={}, pid=1, now=0.1,
            rollout_id=agent.current_rollout_id, decision_id=1,
            stable_decision_key="1:0", decision_at=0.1,
            team_state=np.zeros(48, dtype=np.float32),
            next_team_state=np.zeros(48, dtype=np.float32),
            cohort_id="c1-workload-range", event_seq=0)
        agent.set_auxiliary_labels({"1:0": {"by_action": {"N": {
            "query_at_s": 0.1, "resource_scope": "first_hop_link",
            "native_checked": True, "replay_checked": True,
            "c1_workload_norm": 1.4, "c1_workload_valid": True,
            "c1_saturation_valid": False, "c1_externality_valid": False,
        }}}})
        return agent, tr

    sf_agent, sf_tr = agent_and_transition("full")
    assert sf_agent._update_auxiliary_loss([sf_tr], {}) is None
    assert sf_agent._c1_workload_range_excluded == 1
    assert sf_agent.diagnostics()["c1_workload"]["upper_bound"] == 1.0

    fix_agent, fix_tr = agent_and_transition("fix")
    loss = fix_agent._update_auxiliary_loss([fix_tr], {})
    assert loss is not None
    assert fix_agent._last_c1_supervision_stats["workload_valid_count"] == 1
    assert fix_agent._c1_workload_range_excluded == 0
    assert fix_agent.diagnostics()["c1_workload"]["upper_bound"] == 4.0

    legacy_fix_cfg = _agent_cfg("pa_msc_dmd")
    legacy_fix_cfg["candidate_source_faithful"] = False
    legacy_fix = create_learner(CONTRACT_PA_MSC_DMD, legacy_fix_cfg, 11)
    assert legacy_fix.actor.config.variant_name == "C1-FIX"
    assert legacy_fix.diagnostics()["c1_workload"]["upper_bound"] == 4.0


def test_c1_singleton_forward_is_staged_and_committed_into_mirror():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    state = build_contract_observation(
        CONTRACT_PA_MSC_DMD,
        _view(now=0.1, pid=8, decision_id=8, hop_index=0),
        decision_id=8, hop_index=0)
    mask = {"deliver": False, "N": True, "S": False, "E": False, "W": False}
    assert agent.choose(state, mask, 0.1) == "N"
    assert 8 in agent._staged_memory
    assert agent.commit_decision(
        8, attempt_id="attempt-8", now_s=0.1, committed=True) is True
    assert agent._mirror


def test_c1_b3_sf_repeats_zero_dt_updates_but_fix_does_not():
    x, ctx, pair, mask = _c1_inputs()
    y_prev = torch.tensor([[0.4, -0.2, 0.0, 0.0]])
    pi_prev = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
    sf = PAMscDmdActor(PAMSCDMDActorConfig(source_faithful=True))
    fix = PAMscDmdActor(PAMSCDMDActorConfig(
        source_faithful=False, fixed_variant=True))
    sf_first = sf(x, ctx, pair, mask, y_prev=y_prev,
                  pi_prev=pi_prev, dt_loc=torch.tensor([0.0]))
    sf_second = sf(x, ctx, pair, mask, y_prev=sf_first.y_next,
                   pi_prev=pi_prev, dt_loc=torch.tensor([0.0]))
    fix_first = fix(x, ctx, pair, mask, y_prev=y_prev,
                    pi_prev=pi_prev, dt_loc=torch.tensor([0.0]))
    fix_second = fix(x, ctx, pair, mask, y_prev=fix_first.y_next,
                     pi_prev=pi_prev, dt_loc=torch.tensor([0.0]))
    assert sf_first.aux["b3_same_time_update_count"] == 1
    assert not torch.allclose(sf_second.y_next, sf_first.y_next)
    assert fix_first.aux["b3_same_time_update_count"] == 1
    assert torch.allclose(fix_second.y_next, y_prev, atol=1e-7)


def test_c1_random_and_argmax_execution_are_distinct():
    from CODE.leo_sim.rl.routing_candidates.algorithms.pa_msc_dmd import (
        PAMSCDMDOnlinePolicy,
    )
    obs = _observation(0.1, decision_id=1)
    actor = PAMscDmdActor(PAMSCDMDActorConfig(exploration_floor=1.0))
    deterministic = PAMSCDMDOnlinePolicy(actor)
    assert deterministic.deterministic is True
    fixed_actions = {
        deterministic.act(_observation(0.1 + i * 0.1, decision_id=i + 1)).direction
        for i in range(10)
    }
    assert len(fixed_actions) == 1

    sampled = PAMSCDMDOnlinePolicy(actor, deterministic=False, seed=7)
    sampled_actions = {
        sampled.act(_observation(0.1 + i * 0.1, decision_id=i + 1)).direction
        for i in range(100)
    }
    assert sampled_actions == {"N", "S"}
    assert sampled.decision_traces[100]["behaviour_epsilon"] == 1.0


def test_c1_ppo_clips_actor_and_central_critic_not_local_critic(monkeypatch):
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    team = np.zeros(48, dtype=np.float32)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    for decision_id in (1, 2):
        state = build_contract_observation(
            CONTRACT_PA_MSC_DMD,
            _view(now=0.1 * decision_id, pid=decision_id,
                  decision_id=decision_id, hop_index=0),
            decision_id=decision_id, hop_index=0)
        action = agent.choose(state, mask, 0.1 * decision_id)
        agent.remember_with_cost(
            state, action, 0.0, state, mask, True,
            decision_id=decision_id, decision_at=0.1 * decision_id,
            stable_decision_key=f"{decision_id}:0", team_state=team,
            next_team_state=team, cohort_id=f"pid:{decision_id}")

    captured = []
    original = agent.torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm, *args, **kwargs):
        captured.extend(list(parameters))
        return original(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(agent.torch.nn.utils, "clip_grad_norm_", spy)
    agent.finish_round(0.0)
    assert captured
    captured_ids = {id(parameter) for parameter in captured}
    actor_ids = {id(parameter) for parameter in agent.actor.parameters()}
    central_ids = {
        id(parameter) for parameter in agent.central_critic.parameters()}
    local_ids = {id(parameter) for parameter in agent.critic.parameters()}
    assert actor_ids <= captured_ids
    assert central_ids <= captured_ids
    assert not local_ids & captured_ids
    gradient = agent.diagnostics()["c1_gradient"]
    assert gradient["steps"] > 0
    assert gradient["b2_grad_norm_last"] > 0.0
    assert 0.0 < gradient["b2_grad_element_participation_rate"] <= 1.0
    assert gradient["optimized_grad_norm_last"] > 0.0
    assert gradient["central_critic_grad_norm_last"] > 0.0
    assert gradient["local_critic_grad_norm_last"] == 0.0


def test_c1_b2_nonzero_cf_has_a_real_gradient_path():
    x, ctx, pair, mask = _c1_inputs()
    actor = PAMscDmdActor(PAMSCDMDActorConfig())
    out = actor(x, ctx, pair, mask)
    assert float(out.aux["cf_a"][0, :2].max()) > 0.0
    actor.zero_grad(set_to_none=True)
    out.logits[0, 0].backward()
    first_weight = actor.grad_scorer[0].weight
    cf_column = first_weight.grad[:, first_weight.shape[1] - 2]
    assert torch.count_nonzero(cf_column).item() > 0


def test_c1_400ms_missing_late_and_episode_stop_return_semantics():
    import copy
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _Transition
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_DMD, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    def fixture():
        agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
        state = build_contract_observation(
            CONTRACT_PA_MSC_DMD,
            _view(now=0.0, pid=1, decision_id=1, hop_index=0),
            decision_id=1, hop_index=0)
        tr = _Transition(
            state=state.copy(), action="N", policy_action_index=1,
            behaviour_logprob=0.0, value=0.0, reward=0.0,
            next_state=state.copy(),
            next_mask=np.asarray([False, True, True, False, False], dtype=bool),
            done=False, cost=0.0, context={}, pid=1, now=0.0,
            rollout_id=agent.current_rollout_id, decision_id=1,
            stable_decision_key="1:0", decision_at=0.0,
            team_state=np.zeros(48, dtype=np.float32),
            next_team_state=np.zeros(48, dtype=np.float32),
            cohort_id="c1-boundary", event_seq=0)
        agent.replay_transitions.append(tr)
        agent.set_cohort_terminal_rewards([{
            "packet_id": 1, "at_s": 0.1, "decision_id": 1,
            "outcome": "DELIVERED", "reward": -1.0,
        }])
        agent._central_value = lambda _team_state, _fallback, **_kw: torch.tensor(2.0)
        return agent

    missing = fixture()
    missing_values = missing._c1_source_faithful_returns()
    assert missing_values[0] == pytest.approx(-(0.99 ** 10) + 2.0)
    assert missing._last_return_stats["bootstrap_value_fallback_count"] == 1
    assert missing._last_return_stats["reward_stream_exact_10ms"] is False

    late = fixture()
    late.replay_transitions.append(copy.deepcopy(late.replay_transitions[0]))
    late.replay_transitions[1].now = 0.405
    late.replay_transitions[1].decision_id = 2
    late.replay_transitions[1].policy_action_index = None
    late_values = late._c1_source_faithful_returns()
    assert late_values[0] == pytest.approx(
        -(0.99 ** 10) + 2.0 * (0.99 ** 40.5))
    assert late._last_return_stats["late_boundary_fallback_count"] == 1
    assert late._last_return_stats["reward_stream_exact_10ms"] is False

    stopped = fixture()
    stopped.replay_transitions[0].now = 0.0
    stopped.replay_transitions.append(copy.deepcopy(stopped.replay_transitions[0]))
    stopped.replay_transitions[1].now = 0.2
    stopped.replay_transitions[1].decision_id = 2
    stopped.replay_transitions[1].event_seq = 1
    stopped.replay_transitions[1].policy_action_index = None
    stopped.replay_transitions[1].done_global = True
    stopped.set_cohort_terminal_rewards([
        {"packet_id": 1, "at_s": 0.1, "decision_id": 1,
         "outcome": "DELIVERED", "reward": -1.0},
        {"packet_id": 2, "at_s": 0.2, "decision_id": 2,
         "outcome": "TRAINING_STOP_PENDING", "reward": -3.0},
    ])
    stopped_values = stopped._c1_source_faithful_returns()
    assert stopped_values[0] == pytest.approx(
        -(0.99 ** 10) - 3.0 * (0.99 ** 20))
    assert stopped._last_return_stats["cohort_stop_no_bootstrap_count"] == 1


def test_c1_workload_label_reports_current_residual_above_one_without_clipping():
    offer = {
        "at": 0.1, "sat": 0, "direction": "N", "peer": 1,
        "generation": 1, "packet_id": 1, "bits": 131_072,
        "capacity_bits": 1_000_000, "rate_bps": 60_000_000.0,
        "data_queue_bits": 900_000, "control_queue_bits": 0,
        "current_remaining_bits": 800_000,
        "current_id": 9, "current_control": False,
    }
    target = _c1_native_resource_targets(
        offer, [], None, t=0.1, horizon_s=0.1, bits_ref=131_072)
    assert target.workload_valid is True
    assert target.workload_norm == pytest.approx(1.7)
    assert target.as_label_fields()["c1_workload_norm"] == pytest.approx(1.7)
