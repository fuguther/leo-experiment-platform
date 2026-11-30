"""Adversarial operator tests for the C2 IPA-PMC-Mirror contract."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from CODE.leo_sim.rl.routing_candidates.algorithms.ipa_pmc_mirror import (
    C2_SOURCE_FAITHFUL_VARIANT,
    C2_FIXED_VARIANT,
    C2ThreeTimescaleConfig,
    C2ThreeTimescaleController,
    IPAActorConfig,
    IPAPMCMirrorActor,
    IPAPMCMirrorPolicy,
    MirrorDecisionContext,
    SFMIPAEvent,
    SelfDispatchLedger,
    bounded_inverse_frequency_pos_weight,
    extract_sfm_ipa_scan,
    gregoire_cap_pressure,
    ipa_shadow_loss,
    mirror_eta_coefficient,
    mirror_execution_logits,
)
from CODE.leo_sim.rl.routing_candidates.labels import build_c2_ipa_target
from CODE.leo_sim.rl.routing_candidates.contracts import (
    CandidateObservation,
    CorridorResource,
    DecisionObservation,
    LinkSnapshot,
)


def _inputs(*, batch: int = 1) -> dict[str, torch.Tensor]:
    k, m = 4, 4
    raw = torch.zeros((batch, k, m, 10), dtype=torch.float32)
    inflight = torch.zeros((batch, k, m), dtype=torch.float32)
    prop = torch.zeros((batch, k, m), dtype=torch.float32)
    maxq = torch.full((batch, k, m), 40.0, dtype=torch.float32)
    tx = torch.full((batch, k, m), 2.184533, dtype=torch.float32)
    ref_tx = tx.clone()
    earliest = torch.zeros((batch, k, m), dtype=torch.float32)
    cand_struct = torch.zeros((batch, k, 8), dtype=torch.float32)
    pair = torch.zeros((batch, k, k, 4), dtype=torch.float32)
    mask = torch.zeros((batch, k), dtype=torch.bool)
    age = torch.tensor([100.0] * batch, dtype=torch.float32)
    rem_phys = torch.zeros((batch, k), dtype=torch.float32)

    for b in range(batch):
        for i in (0, 1):
            mask[b, i] = True
            raw[b, i, :2, 0] = torch.tensor([0.30 + 0.05 * i, 0.15])
            raw[b, i, :2, 1] = torch.tensor([0.10, 0.20])
            raw[b, i, :2, 2] = 1.0
            raw[b, i, :2, 3] = torch.tensor([0.25, -0.10])
            raw[b, i, :2, 4] = torch.tensor([0.20, 0.55])
            raw[b, i, :2, 5] = 1.0
            raw[b, i, :2, 6] = torch.tensor([0.0, 1.0 / 3.0])
            raw[b, i, :2, 7] = 1.0
            raw[b, i, :2, 8] = torch.tensor([3.0, 2.5])
            raw[b, i, :2, 9] = 1.0
            prop[b, i, :2] = torch.tensor([18.0, 22.0])
            earliest[b, i, :2] = torch.tensor([0.0, 40.0])
            cand_struct[b, i] = torch.tensor(
                [18.0 + i, 80.0 + 10.0 * i, 0.0, 0.35 + 0.1 * i,
                 0.25, 1.0, 300.0, 1.0 + i])
            rem_phys[b, i] = 80.0 + 10.0 * i
        pair[b, 0, 0, -1] = 1.0
        pair[b, 1, 1, -1] = 1.0

    return {
        "raw_res_base": raw,
        "inflight_self": inflight,
        "link_prop_ms": prop,
        "link_maxq_ms": maxq,
        "link_tx_ms": tx,
        "ref_tx_ms": ref_tx,
        "earliest_eta_ms": earliest,
        "cand_struct": cand_struct,
        "pair_rel": pair,
        "cand_mask": mask,
        "pkt_age_ms": age,
        "rem_phys_ms": rem_phys,
    }


def _actor(**kwargs) -> IPAPMCMirrorActor:
    torch.manual_seed(17)
    return IPAPMCMirrorActor(IPAActorConfig(**kwargs))


def _forward(actor: IPAPMCMirrorActor, inputs: dict[str, torch.Tensor]):
    return actor(**inputs, tau_tail_ms=400.0, lam_drop=2.0)


def _link(*, generation: int, direction: str, peer: int, propagation_s: float,
          local: bool = True):
    return LinkSnapshot(
        resource_id=f"isl:0:{peer}:{direction}:g{generation}",
        generation=generation,
        observed_at=0.10,
        received_at=0.10,
        valid_until=1.0,
        rate_bps=60_000_000,
        queue_capacity_bits=2_400_000,
        data_wait_bits=100_000,
        control_wait_bits=2_000,
        current_residual_bits=20_000,
        propagation_s=propagation_s,
        remaining_contact_s=1.0,
        available=True,
        local=local,
    )


def _obs(*, now: float, decision_id: int, north_generation: int) -> DecisionObservation:
    candidates = []
    for i, (direction, peer, generation, prop_s) in enumerate((
        ("N", 1, north_generation, 0.020),
        ("S", 2, 1, 0.025),
    )):
        link = _link(
            generation=generation, direction=direction, peer=peer,
            propagation_s=prop_s)
        slot = CorridorResource(
            link=link, hop_index=0, direction=direction, peer=peer,
            query_time_s=now, horizon_s=0.1, valid=True)
        candidates.append(CandidateObservation(
            action_index=i,
            direction=direction,
            peer=peer,
            resource_id=link.resource_id,
            path_nodes=(0, peer),
            path_resources=frozenset({link.resource_id}),
            corridor=(slot,),
            remaining_hops=1,
            physical_remaining_s=prop_s,
        ))
    return DecisionObservation(
        decision_id=decision_id,
        satellite=0,
        now_s=now,
        destination=9,
        packet_id=1,
        packet_bits=131_072,
        packet_generated_at_s=0.0,
        packet_age_s=now,
        visited_nodes=(0,),
        candidates=tuple(candidates),
        local_control_wait_bits=2_000,
        run_id="c2-contract",
        rollout_id=1,
        event_seq=decision_id,
    )


def test_c2_source_identity_and_exact_parameter_counts():
    assert C2_SOURCE_FAITHFUL_VARIANT == "C2-SF"
    assert IPAActorConfig().implementation_variant == "C2-SF"
    assert IPAActorConfig(
        implementation_variant=C2_FIXED_VARIANT,
        source_faithful=False,
    ).implementation_variant == "C2-FIX"
    with pytest.raises(ValueError, match="source_faithful"):
        IPAActorConfig(implementation_variant=C2_FIXED_VARIANT).validate()
    with pytest.raises(ValueError, match="unsupported C2 implementation variant"):
        IPAActorConfig(implementation_variant="silent-fix").validate()
    assert sum(p.numel() for p in _actor().parameters()) == 31_790
    assert sum(p.numel() for p in _actor(use_overlap_attn=False).parameters()) == 14_874


def test_c2_fix_uses_work_domain_without_silently_replacing_c2_sf():
    inputs = _inputs()
    inputs["raw_res_base"][:, :2, 0, 0] = 1.0
    inputs["raw_res_base"][:, :2, 0, 1] = 0.05
    inputs["raw_res_base"][:, :2, 0, 2] = 1.0

    sf = _forward(_actor(), inputs)
    fixed = _forward(_actor(
        implementation_variant=C2_FIXED_VARIANT, source_faithful=False), inputs)
    maxq = inputs["link_maxq_ms"][:, :2, 0]
    assert torch.allclose(sf.ipa_preds["w_hat_ms"][:, :2, 0], maxq)
    assert torch.all(fixed.ipa_preds["w_hat_ms"][:, :2, 0] > maxq)
    expected_u_ratio = 1.0 + torch.maximum(
        inputs["link_tx_ms"][:, :2, 0], inputs["ref_tx_ms"][:, :2, 0]
    ) / maxq
    assert torch.allclose(
        fixed.ipa_preds["work_denominator_ratio"][:, :2, 0], expected_u_ratio)
    assert torch.allclose(
        fixed.ipa_preds["work_denominator_ratio"][:, :2],
        expected_u_ratio.unsqueeze(-1).expand(-1, -1, 4))


def test_gregoire_pressure_is_bounded_and_clips_the_source_overshoot():
    q = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0])
    pressure = gregoire_cap_pressure(q)
    assert pressure[0].item() == 0.0
    assert pressure[2].item() == pytest.approx(
        0.5 / 2.5 + 1.6 * 0.5**4 / (1.0 + 0.5**3))
    assert pressure[3].item() == 1.0
    assert pressure[4].item() == 1.0


def test_sf_recursive_cascade_and_pmc_match_the_report_algebra_exactly():
    actor = _actor()
    inputs = _inputs()
    out = _forward(actor, inputs)
    preds = out.ipa_preds
    cm = inputs["cand_mask"].bool()
    raw = inputs["raw_res_base"]
    res_mask = raw[..., 9]

    expected_eta = torch.zeros((1, 4), dtype=torch.float32)
    expected_casc = []
    expected_q = []
    for hop in range(4):
        expected_casc.append(expected_eta.clone())
        qt = (raw[:, :, hop, 0] + raw[:, :, hop, 1]).clamp(0.0, 1.0)
        delta = raw[:, :, hop, 4] + expected_eta / 100.0
        lb = (
            qt - delta * 100.0 / inputs["link_maxq_ms"][:, :, hop].clamp_min(1e-3)
        ).clamp(0.0, 1.0) * raw[:, :, hop, 5]
        clue = torch.zeros_like(qt) if hop == 0 else inputs["inflight_self"][:, :, hop]
        anchor = (qt + delta.clamp(0.0, 0.20) * raw[:, :, hop, 3] + clue).clamp(0.0, 1.0)
        anchor = torch.maximum(anchor, lb) * raw[:, :, hop, 5] + 0.15 * (1.0 - raw[:, :, hop, 5])
        if hop == 0:
            q_hat = qt
        else:
            prior = ((anchor - lb) / (1.0 - lb).clamp_min(1e-3)).clamp(0.02, 0.98)
            q_hat = lb + (1.0 - lb) * torch.sigmoid(torch.logit(prior))
        expected_q.append(q_hat)
        wait_ms = q_hat * inputs["link_maxq_ms"][:, :, hop]
        expected_eta = expected_eta + res_mask[:, :, hop] * (
            wait_ms + inputs["link_tx_ms"][:, :, hop]
            + inputs["link_prop_ms"][:, :, hop])
    expected_q = torch.stack(expected_q, dim=2)
    assert torch.allclose(preds["q_hat"], expected_q, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        preds["casc_eta_ms"], torch.stack(expected_casc, dim=2),
        atol=1e-6, rtol=1e-6)

    d_priv = inputs["rem_phys_ms"] + (
        res_mask * (preds["w_hat_ms"] + inputs["link_tx_ms"])).sum(dim=2)
    tail = F.softplus(inputs["pkt_age_ms"].unsqueeze(1) + d_priv - 400.0)
    expected_priv = d_priv + 10.0 * tail
    expected_ext = (
        res_mask * (
            inputs["link_tx_ms"] * (preds["n_bp"] + 10.0 * preds["n_tail"])
            + 2.0 * preds["p_ovf"])).sum(dim=2)
    gamma = F.softplus(actor.log_gamma_ext)
    m_hop = F.softplus(actor.log_m_hop)
    tau = F.softplus(actor.log_tau_temp) + 0.5
    expected_pmc = expected_priv + gamma * expected_ext + m_hop * inputs["cand_struct"][..., 7]
    assert torch.allclose(preds["c_priv"], expected_priv, atol=1e-6)
    assert torch.allclose(preds["c_ext"], expected_ext, atol=1e-6)
    assert torch.allclose(preds["pmc_total"], expected_pmc, atol=1e-6)
    expected_inst = (-expected_pmc / tau + preds["delta_res"]).masked_fill(~cm, -1e9)
    assert torch.allclose(out.inst_logits, expected_inst, atol=1e-6)


def test_padding_candidates_cannot_change_valid_action_logits():
    actor = _actor()
    inputs = _inputs()
    baseline = _forward(actor, inputs).inst_logits
    perturbed = {name: value.clone() for name, value in inputs.items()}
    perturbed["raw_res_base"][:, 2:] = 10_000.0
    perturbed["cand_struct"][:, 2:] = 10_000.0
    perturbed["pair_rel"][:, 2:, :, :] = 10_000.0
    perturbed["pair_rel"][:, :, 2:, :] = 10_000.0
    changed = _forward(actor, perturbed).inst_logits
    assert torch.allclose(baseline[:, :2], changed[:, :2], atol=1e-6)
    assert torch.equal(changed[:, 2:], torch.full_like(changed[:, 2:], -1e9))


def test_single_action_all_invalid_and_unknown_observation_are_not_fabricated():
    actor = _actor(implementation_variant=C2_FIXED_VARIANT, source_faithful=False)
    inputs = _inputs()
    no_action = {name: value.clone() for name, value in inputs.items()}
    no_action["cand_mask"].zero_()
    with pytest.raises(ValueError, match="each decision needs a legal action"):
        _forward(actor, no_action)

    single = {name: value.clone() for name, value in inputs.items()}
    single["cand_mask"].zero_()
    single["cand_mask"][0, 0] = True
    single["raw_res_base"][0, 0, 0, 5] = 0.0
    out = _forward(actor, single)
    assert out.inst_logits[0, 0].isfinite()
    assert torch.equal(out.inst_logits[0, 1:], torch.full_like(out.inst_logits[0, 1:], -1e9))
    assert out.ipa_preds["q_hat"][0, 0, 0].item() == 0.0
    assert out.ipa_preds["w_hat_ms"][0, 0, 0].item() == 0.0

    extreme = {name: value.clone() for name, value in inputs.items()}
    extreme["raw_res_base"][0, 0, 0, 0] = 1e12
    extreme_out = _forward(actor, extreme)
    assert torch.isfinite(extreme_out.inst_logits[0, :2]).all()


def test_detach_ipa_for_policy_isolates_all_four_prediction_channels():
    detached = _actor(detach_ipa_for_policy=True)
    detached.policy_head[-1].weight.data.zero_()
    detached.policy_head[-1].bias.data.zero_()
    out = _forward(detached, _inputs())
    out.ipa_preds["pmc_total"].sum().backward()
    for head in (
        detached.head_q_res, detached.head_n_bp,
        detached.head_tail_frac, detached.head_p_ovf,
    ):
        assert head.weight.grad is None or torch.count_nonzero(head.weight.grad) == 0

    attached = _actor(detach_ipa_for_policy=False)
    attached.policy_head[-1].weight.data.zero_()
    attached.policy_head[-1].bias.data.zero_()
    out = _forward(attached, _inputs())
    out.ipa_preds["pmc_total"].sum().backward()
    for head in (
        attached.head_q_res, attached.head_n_bp,
        attached.head_tail_frac, attached.head_p_ovf,
    ):
        assert head.weight.grad is not None
        assert torch.count_nonzero(head.weight.grad).item() > 0

    residual = _actor(detach_ipa_for_policy=True)
    with torch.no_grad():
        residual.policy_head[-1].weight.fill_(0.1)
        residual.policy_head[-1].bias.zero_()
    out = _forward(residual, _inputs())
    out.inst_logits[0, 0].backward()
    for head in (
        residual.head_q_res, residual.head_n_bp,
        residual.head_tail_frac, residual.head_p_ovf,
    ):
        assert head.weight.grad is None or torch.count_nonzero(head.weight.grad) == 0
    assert residual.head_latent.weight.grad is not None
    assert torch.count_nonzero(residual.head_latent.weight.grad).item() > 0


def test_sfm_ipa_switch_removes_fast_and_slow_externality_terms():
    actor = _actor(use_sfm_ipa=False)
    inputs = _inputs()
    out = _forward(actor, inputs)
    preds = out.ipa_preds
    res_mask = inputs["raw_res_base"][..., 9]
    assert torch.count_nonzero(preds["c_ext"]) == 0
    assert torch.count_nonzero(preds["c_ext_remote"]) == 0
    d_priv_remote = inputs["rem_phys_ms"] + (
        res_mask[:, :, 1:]
        * (preds["w_hat_ms"][:, :, 1:] + inputs["ref_tx_ms"][:, :, 1:])).sum(dim=2)
    gamma = F.softplus(actor.log_gamma_ext)
    m_hop = F.softplus(actor.log_m_hop)
    tau = F.softplus(actor.log_tau_temp) + 0.5
    expected_base = -(
        d_priv_remote + m_hop * inputs["cand_struct"][..., 7]) / tau
    expected_base = expected_base.masked_fill(~inputs["cand_mask"].bool(), -1e9)
    assert torch.allclose(out.base_logits, expected_base, atol=1e-5)


def test_sfm_ipa_reverse_scan_exact_example_binary_query_and_censor_boundary():
    events = (
        SFMIPAEvent(0.0, 0.0, 0.0, False, 0.0),
        SFMIPAEvent(1.0, 5.0, 9.0, False, 399.0),
        SFMIPAEvent(2.0, 9.0, 14.0, False, 401.0),
        SFMIPAEvent(3.0, 0.0, 0.0, False, 0.0),
    )
    scan = extract_sfm_ipa_scan(events, b_bits=100.0, tau_tail_ms=400.0)
    record = scan.query_exact(0.0)
    assert record is not None
    assert (record.n_bp, record.n_tail, record.i_ovf) == (2, 1, 0)
    assert record.bp_valid and record.tail_valid and not record.right_censored
    assert scan.query(2.5).n_bp == 0  # latest event is the empty boundary

    censored = extract_sfm_ipa_scan(events[:3], b_bits=100.0, tau_tail_ms=400.0)
    record = censored.query_exact(0.0)
    assert record is not None and not record.bp_valid and record.right_censored

    unknown_tail = extract_sfm_ipa_scan((
        SFMIPAEvent(0.0, 0.0, 0.0, False, 0.0),
        SFMIPAEvent(1.0, 5.0, 9.0, False, None),
        SFMIPAEvent(2.0, 0.0, 0.0, False, 0.0),
    ), b_bits=100.0, tau_tail_ms=400.0)
    record = unknown_tail.query_exact(0.0)
    assert record is not None and record.bp_valid and not record.tail_valid


def test_sfm_ipa_scan_ignores_unqualified_events_and_checks_order():
    events = (
        SFMIPAEvent(0.0, 0.0, 0.0, False, 0.0),
        SFMIPAEvent(1.0, 1.0, 2.0, False, 900.0, eligible=False),
        SFMIPAEvent(2.0, 0.0, 0.0, False, 0.0),
    )
    scan = extract_sfm_ipa_scan(events, b_bits=100.0, tau_tail_ms=400.0)
    assert scan.query_exact(0.0).n_bp == 0
    with pytest.raises(ValueError, match="time ordered"):
        extract_sfm_ipa_scan((
            SFMIPAEvent(2.0, 0.0, 0.0, False, 0.0),
            SFMIPAEvent(1.0, 0.0, 0.0, False, 0.0),
        ), b_bits=100.0, tau_tail_ms=400.0)


def test_ipa_shadow_loss_uses_independent_masks_and_validates_counts():
    preds = {
        "q_hat": torch.full((2, 2), 0.2),
        "n_bp": torch.full((2, 2), 1.0),
        "n_tail": torch.full((2, 2), 0.5),
        "p_ovf_logit": torch.zeros((2, 2)),
    }
    q_target = torch.tensor([[0.1, 0.3], [0.4, 0.9]])
    bp_target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    tail_target = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    overflow_target = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    q_mask = torch.tensor([[True, True], [True, False]])
    bp_mask = torch.tensor([[True, True], [True, False]])
    tail_mask = torch.tensor([[True, True], [False, False]])
    overflow_mask = torch.tensor([[True, True], [True, False]])
    loss, metrics = ipa_shadow_loss(
        preds, q_target=q_target, n_bp_target=bp_target,
        n_tail_target=tail_target, overflow_target=overflow_target,
        q_valid=q_mask, bp_valid=bp_mask, tail_valid=tail_mask,
        overflow_valid=overflow_mask)
    assert torch.isfinite(loss)
    assert metrics["q_valid_count"] == 3
    assert metrics["bp_valid_count"] == 3
    assert metrics["tail_valid_count"] == 2
    assert metrics["overflow_valid_count"] == 3

    changed = q_target.clone()
    changed[~q_mask] = -10_000.0
    loss_changed, _ = ipa_shadow_loss(
        preds, q_target=changed, n_bp_target=bp_target,
        n_tail_target=tail_target, overflow_target=overflow_target,
        q_valid=q_mask, bp_valid=bp_mask, tail_valid=tail_mask,
        overflow_valid=overflow_mask)
    assert torch.equal(loss, loss_changed)

    invalid_counts = bp_target.clone()
    invalid_counts[0, 1] = 5.0
    invalid_tail = tail_target.clone()
    invalid_tail[0, 1] = 6.0
    with pytest.raises(ValueError, match="0 <= n_tail <= n_bp"):
        ipa_shadow_loss(
            preds, q_target=q_target, n_bp_target=invalid_counts,
            n_tail_target=invalid_tail, overflow_target=overflow_target,
            q_valid=q_mask, bp_valid=bp_mask, tail_valid=tail_mask,
            overflow_valid=overflow_mask)
    weight = bounded_inverse_frequency_pos_weight(
        overflow_target, overflow_mask, minimum=1.0, maximum=10.0)
    assert 1.0 <= float(weight) <= 10.0


def test_mirror_reconstruction_recomputes_omega_and_preserves_recursion():
    inst = torch.tensor([[2.0, 0.0, -1.0, -9.0]], requires_grad=True)
    base = torch.tensor([[1.0, 0.5, -0.5, -9.0]])
    mask = torch.tensor([[True, True, True, False]])
    context1 = MirrorDecisionContext(
        y_prev=torch.tensor([[0.2, -0.4, 0.0, 0.0]]),
        same=torch.tensor([[True, True, False, False]]),
        cand_mask=mask,
        eta_coeff=torch.tensor(0.5),
    )
    logit_omega = torch.tensor(0.0, requires_grad=True)
    first = mirror_execution_logits(
        inst, base, context1, logit_omega_mir=logit_omega)
    expected_eta = torch.sigmoid(logit_omega) * 0.5
    assert torch.allclose(first.eta[:, :2], expected_eta.expand(2))
    assert torch.allclose(first.y_base[:, 2], base[:, 2])
    selected = F.log_softmax(first.logits, dim=-1)[0, 1]
    (-selected).backward()
    assert logit_omega.grad is not None and logit_omega.grad.abs().item() > 0

    context2 = MirrorDecisionContext(
        y_prev=first.y_base.detach(), same=mask.clone(), cand_mask=mask,
        eta_coeff=torch.tensor(1.0))
    second = mirror_execution_logits(
        inst.detach(), base, context2, logit_omega_mir=logit_omega.detach())
    omega = torch.sigmoid(logit_omega.detach())
    assert torch.allclose(
        second.y_base[:, 0],
        (1.0 - omega) * first.y_base.detach()[:, 0] + omega * base[:, 0])


def test_mirror_clips_only_realised_eta_and_never_masks_illegal_actions():
    coeff = mirror_eta_coefficient(20.0, 1.0, 500.0)
    assert coeff.item() == pytest.approx((math.pi / 2.0) / 40.0 * 50.0)
    inst = torch.tensor([[1.0, 0.0, 100.0]])
    base = torch.tensor([[0.0, 1.0, 100.0]])
    mask = torch.tensor([[True, True, False]])
    context = MirrorDecisionContext(
        y_prev=torch.zeros_like(base),
        same=torch.tensor([[True, True, False]]),
        cand_mask=mask,
        eta_coeff=torch.tensor(100.0),
    )
    execution = mirror_execution_logits(
        inst, base, context, logit_omega_mir=torch.tensor(0.0))
    assert torch.all(execution.eta <= 1.0)
    assert execution.logits[0, 2].item() == -1e9


def test_mirror_resource_generation_rematch_and_commit_only_ledger():
    policy = IPAPMCMirrorPolicy(deterministic=True, seed=3)
    first = _obs(now=0.10, decision_id=1, north_generation=1)
    policy.act(first)
    assert policy.ledger.current(0.10, destination=first.destination) == {}
    policy.confirm_commit(
        first.candidates[0].resource_id, first.packet_bits, 0.10,
        destination=first.destination)
    assert policy.ledger.current(
        0.10, destination=first.destination)[first.candidates[0].resource_id] == first.packet_bits
    assert policy.ledger.current(0.10, destination=99) == {}

    second = _obs(now=0.15, decision_id=2, north_generation=2)
    decision = policy.act(second)
    decision.validate(second)
    context = policy.decision_traces[2]["mirror_context"]
    assert isinstance(context, MirrorDecisionContext)
    assert context.same[:2].tolist() == [False, True]
    assert context.y_prev[1].item() == policy._mirror[(0, 9)].y[1].item()
    reconstructed = policy.reconstruct_policy_logits(2)
    assert torch.allclose(
        torch.softmax(reconstructed, dim=-1),
        policy.decision_traces[2]["probabilities"], atol=1e-6)
    assert decision.auxiliary["implementation_variant"] == "C2-SF"
    with pytest.raises(ValueError, match="time regressed"):
        policy.act(_obs(now=0.14, decision_id=3, north_generation=2))


def test_mirror_transit_uses_remote_age_and_real_two_hop_propagation_only():
    obs = _obs(now=0.20, decision_id=1, north_generation=1)
    first = obs.candidates[0]
    remote_link = replace(
        _link(generation=1, direction="N", peer=3, propagation_s=0.030, local=False),
        observed_at=0.0,
        received_at=0.10,
        valid_until=1.0,
    )
    remote_slot = CorridorResource(
        link=remote_link,
        hop_index=1,
        direction="N",
        peer=3,
        query_time_s=obs.now_s,
        horizon_s=0.1,
        valid=True,
    )
    two_hop_candidate = replace(first, corridor=(first.corridor[0], remote_slot))
    obs = replace(obs, candidates=(two_hop_candidate, obs.candidates[1]))
    mean_aoi, mean_two_hop = IPAPMCMirrorPolicy._mean_remote_aoi_and_two_hop_prop_ms(obs)
    assert mean_aoi == pytest.approx(200.0)
    assert mean_two_hop == pytest.approx(30.0)


def test_commit_ledger_expires_and_rejects_negative_bits():
    ledger = SelfDispatchLedger(window_s=0.05)
    ledger.record_commit(
        "isl:0:1:N:g1", 10.0, 1.0, destination=9, attempt_id="attempt-1")
    ledger.record_commit(
        "isl:0:1:N:g1", 10.0, 1.0, destination=9, attempt_id="attempt-1")
    assert ledger.current(1.04, destination=9) == {"isl:0:1:N:g1": 10.0}
    assert ledger.current(1.04, destination=8) == {}
    assert ledger.current(1.06, destination=9) == {}
    with pytest.raises(ValueError, match="bits must be >= 0"):
        ledger.record_commit(
            "isl:0:1:N:g1", -1.0, 1.0, destination=9)


def test_c2_three_timescale_tail_is_ru_only_with_complete_costs():
    controller = C2ThreeTimescaleController(C2ThreeTimescaleConfig(
        tail_mode="ru", tail_alpha=0.9, tail_step_ms=10.0,
        tail_min_ms=20.0, tail_max_ms=500.0,
    ), initial_tau_ms=100.0)
    waited = controller.observe_rollout(
        rollout_costs_ms=[50.0, 200.0], failure_rate=None,
        complete_cohort=False)
    assert waited["tail_status"] == "TAIL_WAIT_FOR_COMPLETE_COSTS"
    assert waited["tail_tau_ms"] == pytest.approx(100.0)
    updated = controller.observe_rollout(
        rollout_costs_ms=[50.0, 200.0], failure_rate=None,
        complete_cohort=True)
    assert updated["tail_status"] == "TAIL_UPDATED_RU"
    assert updated["tail_tau_ms"] == pytest.approx(60.0)
    assert updated["tail_updates"] == 1


def test_c2_three_timescale_dual_requires_constraint_and_three_rollout_cadence():
    disabled = C2ThreeTimescaleController(C2ThreeTimescaleConfig())
    state = disabled.observe_rollout(failure_rate=1.0, complete_cohort=True)
    assert state["dual_status"] == "DUAL_DISABLED_NO_CONSTRAINT"
    assert state["dual_lambda"] == 0.0

    controller = C2ThreeTimescaleController(C2ThreeTimescaleConfig(
        failure_constraint=0.10, dual_step=0.5,
        dual_cadence_rollouts=3,
    ))
    first = controller.observe_rollout(failure_rate=0.20, complete_cohort=True)
    second = controller.observe_rollout(failure_rate=0.20, complete_cohort=True)
    third = controller.observe_rollout(failure_rate=0.20, complete_cohort=True)
    assert first["dual_status"] == "DUAL_WAIT_FOR_CADENCE"
    assert second["dual_status"] == "DUAL_WAIT_FOR_CADENCE"
    assert third["dual_status"] == "DUAL_UPDATED_FAILURE_RATE"
    assert third["dual_lambda"] == pytest.approx(0.05)
    assert third["dual_updates"] == 1


def test_c2_ipa_producer_keeps_checked_and_whole_packet_proxy_distinct():
    offer = {
        "at": 0.0, "sat": 0, "direction": "N", "peer": 1,
        "generation": 1, "packet_id": 1, "bits": 100,
        "capacity_bits": 1000, "rate_bps": 1000.0,
        "data_queue_bits": 0, "control_queue_bits": 0,
        "current_remaining_bits": 0.0,
        "data_queue_ids": (), "data_queue_sizes": (),
        "control_queue_ids": (), "control_queue_sizes": (),
    }
    background = {
        "kind": "attempt", "at": 0.01, "sat": 0, "direction": "N",
        "peer": 1, "generation": 1, "packet_id": 2, "bits": 100,
        "control": False, "accepted": True,
        "data_queue_bits_before": 0, "control_queue_bits_before": 0,
        "current_remaining_bits_before": 0.0,
    }
    terminal = {
        "kind": "native_service_event", "event": "service_exit", "at": 0.2,
        "sat": 0, "direction": "N", "peer": 1, "generation": 1,
        "in_service": False, "data_queue_bits": 0, "control_queue_bits": 0,
    }
    args = dict(t=0.0, horizon_s=0.3, tau_tail_ms=400.0)
    proxy = build_c2_ipa_target(
        offer, [background], [terminal], {1: 500.0, 2: 100.0},
        ipa_mode="whole_packet_proxy", **args)
    assert proxy["ipa_checked"] is False
    assert proxy["ipa_proxy_valid"] is True
    assert proxy["ipa_valid"] is True
    assert proxy["ipa_domain"] == "whole_packet_proxy"
    assert all(proxy["ipa_masks"].values())

    checked = build_c2_ipa_target(
        offer, [background], [terminal], {1: 500.0, 2: 100.0},
        ipa_mode="checked_only", fluid_events=(
            SFMIPAEvent(0.0, 0.0, 0.0, False, 0.0),
            SFMIPAEvent(1.0, 5.0, 9.0, False, 399.0),
            SFMIPAEvent(2.0, 9.0, 14.0, False, 401.0),
            SFMIPAEvent(3.0, 0.0, 0.0, False, 0.0),
        ), **args)
    assert checked["ipa_checked"] is True
    assert checked["ipa_proxy_valid"] is True
    assert checked["ipa_valid"] is True
    assert checked["ipa_domain"] == "checked_fluid"
    assert checked["n_bp"] == pytest.approx(2.0)
    assert checked["n_tail"] == pytest.approx(1.0)

    control = {
        **background, "packet_id": 3, "control": True,
        "control_iid": 3,
    }
    busy_offer = {**offer, "current_remaining_bits": 100.0}
    busy_background = {**background, "current_remaining_bits_before": 100.0}
    data_only = build_c2_ipa_target(
        busy_offer, [busy_background, control], [terminal],
        {1: 500.0, 2: 100.0},
        ipa_mode="whole_packet_proxy", **args)
    assert data_only["ipa_proxy_valid"] is True
    assert data_only["n_bp"] == pytest.approx(1.0)

    missing_tail = build_c2_ipa_target(
        offer, [background], [terminal], {1: 500.0},
        ipa_mode="whole_packet_proxy", **args)
    assert missing_tail["ipa_proxy_valid"] is False
    assert missing_tail["ipa_valid"] is False

    missing_focal_only = build_c2_ipa_target(
        busy_offer, [busy_background], [terminal], {2: 100.0},
        ipa_mode="whole_packet_proxy", **args)
    assert missing_focal_only["ipa_proxy_valid"] is True
    assert missing_focal_only["ipa_valid"] is True

    checked_only_without_fluid = build_c2_ipa_target(
        offer, [background], [terminal], {1: 500.0, 2: 100.0},
        ipa_mode="checked_only", **args)
    assert checked_only_without_fluid["ipa_valid"] is False
    assert checked_only_without_fluid["ipa_proxy_valid"] is True
    assert not any(checked_only_without_fluid["ipa_masks"].values())


def test_c2_agent_wires_three_timescale_config_and_mid_scale_epochs():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg

    cfg = _agent_cfg("ipa_pmc_mirror")
    cfg.update({
        "candidate_c2_tail_mode": "ru",
        "candidate_c2_tail_alpha": 0.9,
        "candidate_c2_tail_step_ms": 5.0,
        "candidate_c2_failure_constraint": 0.05,
        "candidate_c2_dual_cadence_rollouts": 3,
        "candidate_c2_ppo_epochs": 4,
        "candidate_c2_ipa_mode": "checked_only",
        "candidate_c2_dual_application": "lam_drop",
    })
    agent = create_learner("IPA_PMC_MIRROR_V1", cfg, 11)
    assert agent._ppo_epochs() == 4
    assert agent._c2_three_timescale.config.tail_mode == "ru"
    assert agent._c2_three_timescale.config.failure_constraint == pytest.approx(0.05)
    snapshot = agent.diagnostics()["c2_three_timescale"]
    assert snapshot["ipa_mode"] == "checked_only"
    assert snapshot["ppo_epochs"] == 4
    assert snapshot["implementation_variant"] == C2_SOURCE_FAITHFUL_VARIANT
    assert snapshot["algorithm_variant"] == "full"
    assert snapshot["dual_application"] == "lam_drop"


def test_c2_agent_finish_round_advances_only_explicit_fast_and_slow_scales():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg

    cfg = _agent_cfg("ipa_pmc_mirror")
    cfg.update({
        "candidate_c2_tail_mode": "ru",
        "candidate_c2_tail_alpha": 0.9,
        "candidate_c2_tail_step_ms": 10.0,
        "candidate_c2_failure_constraint": 0.10,
        "candidate_c2_dual_step": 0.5,
        "candidate_c2_dual_cadence_rollouts": 1,
    })
    agent = create_learner("IPA_PMC_MIRROR_V1", cfg, 11)
    agent.finish_round(0.20, rollout_costs_ms=[50.0, 200.0], complete_cohort=True)
    state = agent.diagnostics()["c2_three_timescale"]
    assert state["tail_status"] == "TAIL_UPDATED_RU"
    assert state["dual_status"] == "DUAL_UPDATED_FAILURE_RATE"
    assert state["tail_tau_ms"] == pytest.approx(410.0)
    assert state["dual_lambda"] == pytest.approx(0.05)


def test_c2_online_checkpoint_persists_policy_scalars_and_roundtrips_execution(tmp_path):
    import torch
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_IPA_PMC_MIRROR, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    cfg = _agent_cfg("ipa_pmc_mirror")
    cfg.update({
        "candidate_c2_tail_mode": "ru",
        "candidate_c2_tail_alpha": 0.9,
        "candidate_c2_tail_step_ms": 10.0,
        "candidate_c2_failure_constraint": 0.10,
        "candidate_c2_dual_step": 0.5,
        "candidate_c2_dual_cadence_rollouts": 1,
        "candidate_c2_dual_application": "lam_drop",
    })
    train = create_learner(CONTRACT_IPA_PMC_MIRROR, cfg, 11)
    train.finish_round(0.20, rollout_costs_ms=[50.0, 200.0], complete_cohort=True)
    state = build_contract_observation(
        CONTRACT_IPA_PMC_MIRROR,
        _view(now=0.1, pid=1, decision_id=1, hop_index=0),
        decision_id=1, hop_index=0,
    )
    before = train._forward(state)[0].detach().clone()
    diag = train.save_and_verify(tmp_path)
    online = torch.load(tmp_path / "online.pt", weights_only=False)
    assert online["deployment_scalars"]["tau_tail_ms"] == pytest.approx(410.0)
    assert online["deployment_scalars"]["dual_lambda"] == pytest.approx(0.05)
    assert online["deployment_scalars"]["dual_application"] == "lam_drop"
    for forbidden in ("optimizer", "critic_state_dict", "target_state_dict",
                      "controller_state", "training_state"):
        assert forbidden not in online

    eval_cfg = {
        **cfg,
        "mode": "eval",
        "checkpoint_path": str(tmp_path / "online.pt"),
        "checkpoint_sha256": diag["checkpoint_sha256"],
        "checkpoint_metadata_sha256": diag["metadata_sha256"],
    }
    loaded = create_learner(CONTRACT_IPA_PMC_MIRROR, eval_cfg, 11)
    after = loaded._forward(state)[0].detach()
    assert torch.allclose(before, after, atol=1e-7, rtol=1e-6)
    assert torch.equal(torch.argmax(before), torch.argmax(after))
    assert torch.allclose(torch.softmax(before, dim=-1),
                          torch.softmax(after, dim=-1), atol=1e-7, rtol=1e-6)
    assert loaded._c2_three_timescale.tau_tail_ms == pytest.approx(410.0)
    assert loaded._c2_three_timescale.state.dual_lambda == pytest.approx(0.05)


def _credit_transition(*, state, action_index, now, pid, reward=0.0,
                       decision_id, rollout_id=None, done=False,
                       team_state=None, next_team_state=None):
    from CODE.leo_sim.rl.agents.four_routing import _Transition
    import numpy as np

    team = (np.zeros(48, dtype=np.float32)
            if team_state is None else np.asarray(team_state, dtype=np.float32))
    next_team = (team.copy() if next_team_state is None
                 else np.asarray(next_team_state, dtype=np.float32))
    return _Transition(
        state=np.asarray(state, dtype=np.float32),
        action=("N" if action_index == 1 else "S"),
        policy_action_index=action_index,
        behaviour_logprob=0.0,
        value=0.0,
        reward=float(reward),
        next_state=np.asarray(state, dtype=np.float32),
        next_mask=np.asarray([False, True, True, False, False], dtype=bool),
        done=done,
        cost=0.0,
        pid=pid,
        now=float(now),
        rollout_id=(
            int(rollout_id) if rollout_id is not None else None),
        decision_id=int(decision_id),
        stable_decision_key=f"{pid}:{decision_id}",
        team_state=team,
        next_team_state=next_team,
        cohort_id=f"run:11:pid:{pid}",
        event_seq=int(decision_id),
    )


def test_c2_global_team_returns_include_packets_without_actor_transitions():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_IPA_PMC_MIRROR, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    cfg = _agent_cfg("ipa_pmc_mirror")
    cfg["batch_size"] = 2
    agent = create_learner(CONTRACT_IPA_PMC_MIRROR, cfg, 11)
    state = build_contract_observation(
        CONTRACT_IPA_PMC_MIRROR,
        _view(now=0.0, pid=1, decision_id=1, hop_index=0),
        decision_id=1, hop_index=0,
    )
    agent.replay_transitions.extend([
        _credit_transition(
            state=state, action_index=1, now=0.0, pid=1,
            decision_id=1, rollout_id=agent.current_rollout_id),
        _credit_transition(
            state=state, action_index=2, now=0.2, pid=2,
            decision_id=2, rollout_id=agent.current_rollout_id),
    ])
    agent.set_cohort_terminal_rewards([
        # This packet never reached an actor transition but must still enter
        # the full-cohort team return.
        {"packet_id": 99, "at_s": 0.1, "decision_id": -1,
         "outcome": "ISL_QUEUE_OVERFLOW", "reward": -2.0},
        {"packet_id": 2, "at_s": 0.3, "decision_id": 2,
         "outcome": "DELIVERED", "reward": -3.0},
    ])
    returns = agent._training_returns()
    assert returns[0] == pytest.approx(-5.0)
    assert returns[1] == pytest.approx(-3.0)
    assert agent._last_return_stats["grouping"] == "global_event_order"
    assert agent._last_return_stats["terminal_events"] == 2


def test_c2_mixed_advantage_is_explicit_and_two_headed_critic_receives_gradients():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg

    cfg = _agent_cfg("ipa_pmc_mirror")
    cfg["candidate_c2_advantage_alpha"] = 0.5
    agent = create_learner("IPA_PMC_MIRROR_V1", cfg, 11)
    team_returns = torch.tensor([4.0, 1.0])
    team_values = torch.tensor([1.0, 1.0])
    local_returns = torch.tensor([3.0, 3.0])
    local_values = torch.tensor([1.0, 1.0])
    mixed = agent._compose_ppo_advantages(
        rows=[0, 1], team_returns=team_returns, team_values=team_values,
        local_returns=local_returns, local_values=local_values)
    assert torch.allclose(mixed, torch.tensor([2.5, 1.0]))
    assert agent._last_c2_advantage_stats["mode"] == "mixed_ablation"
    assert agent._last_c2_advantage_stats[
        "local_advantage_semantics"] == "generic_packet_reward_ablation_only"

    critic = agent.central_critic
    values = critic(torch.zeros((1, 48), dtype=torch.float32))
    assert values.shape == (1, 2)
    loss = values[0, 0] + values[0, 1]
    loss.backward()
    head = critic[-1]
    assert head.weight.grad is not None
    assert torch.count_nonzero(head.weight.grad) == head.weight.numel()
