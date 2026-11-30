"""Adversarial operator tests for the C3 PA-MSC-Pair contract."""
from __future__ import annotations

from math import exp

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from CODE.leo_sim.rl.routing_candidates.algorithms.pa_msc_pair import (
    PAIR_X_DIM,
    PAIR_X_FIELD,
    PAIR_X_FIELDS,
    PAMSCPairActor,
    PairActorConfig,
    PairCommitmentLedger,
    PairSlowFastControl,
    ProbePredictor,
    background_tail_target,
    probe_supervised_loss,
    recursive_eta,
    recursive_eta_query_offsets,
)
from CODE.leo_sim.rl.routing_candidates.contracts import ResourceKey


def _inputs(*, k: int = 4, r: int = 2, m: int = 3):
    x = torch.zeros((1, k, r, m, PAIR_X_DIM), dtype=torch.float32)
    ctx = torch.zeros((1, k, 6), dtype=torch.float32)
    resource_mask = torch.zeros((1, k, r, m), dtype=torch.bool)
    scenario_mask = torch.zeros((1, k, r), dtype=torch.bool)
    cand_mask = torch.zeros((1, k), dtype=torch.bool)
    suffix = torch.zeros((1, k, r), dtype=torch.float32)
    fallback = torch.tensor([[1.0, 2.0, 3.0, 4.0][:k]], dtype=torch.float32)
    cand_mask[0, 0] = True
    scenario_mask[0, 0, 0] = True
    resource_mask[0, 0, 0, 0] = True
    x[..., PAIR_X_FIELD["probe_service"]] = 0.2
    x[..., PAIR_X_FIELD["propagation"]] = 0.1
    x[..., PAIR_X_FIELD["contact_horizon"]] = 1.0
    ctx[0, 0, 2] = 1.0
    return x, ctx, resource_mask, scenario_mask, cand_mask, suffix, fallback


class _ConstantPredictor(nn.Module):
    def __init__(self, *, self_time: float = 0.2, invalid_slot_value: float = 0.0):
        super().__init__()
        self.self_time = float(self_time)
        self.invalid_slot_value = float(invalid_slot_value)

    def forward(self, x):
        pred = torch.zeros((*x.shape[:-1], 6), dtype=x.dtype, device=x.device)
        pred[..., 0] = self.self_time
        if self.invalid_slot_value:
            pred[..., -1, 4] = self.invalid_slot_value
        return {
            "hidden": torch.zeros((*x.shape[:-1], 48), dtype=x.dtype, device=x.device),
            "pred": pred,
            "failure_logit": torch.zeros_like(pred[..., 1]),
            "workload": torch.zeros_like(x[..., 0]),
            "delta_tail": torch.zeros_like(x[..., 0]),
        }


def test_pair_x_schema_is_exactly_24_resource_level_fields():
    assert PAIR_X_DIM == 24
    assert PAIR_X_FIELDS[PAIR_X_FIELD["workload_lb"]] == "workload_lb"
    assert PAIR_X_FIELDS[PAIR_X_FIELD["query_offset"]] == "query_offset"
    assert PAIR_X_FIELDS[PAIR_X_FIELD["physical_fan_in"]] == "physical_fan_in"
    assert PAIR_X_FIELDS[PAIR_X_FIELD["local"]] == "local"
    assert PAIR_X_FIELDS[-1] == "local"


def test_actor_rejects_wrong_width_and_nonprefix_resource_mask():
    actor = PAMSCPairActor()
    inputs = _inputs()
    with pytest.raises(ValueError, match="24"):
        actor(inputs[0][..., :23], *inputs[1:])
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    rm[0, 0, 0, 2] = True  # gap at slot 1
    with pytest.raises(ValueError, match="continuous prefix"):
        actor(x, ctx, rm, sm, cm, suffix, fallback)


def test_predictor_keeps_signed_exterior_heads_and_failure_probability():
    predictor = ProbePredictor()
    with torch.no_grad():
        predictor.head.bias.copy_(torch.tensor([
            0.0, -4.0, -0.3, 0.7, -0.8, 1.1,
        ]))
    out = predictor(torch.zeros((2, 4, 2, 3, PAIR_X_DIM)))
    pred = out["pred"]
    assert pred[..., 2].min().item() < 0.0
    assert pred[..., 3].max().item() > 0.0
    assert pred[..., 4].min().item() < 0.0
    assert pred[..., 5].max().item() > 0.0
    assert 0.0 <= pred[..., 1].min().item() <= pred[..., 1].max().item() <= 1.0


def test_supervision_mask_excludes_unvalidated_targets_without_head_broadcast():
    predictor = ProbePredictor()
    x = torch.zeros((1, 4, 2, 3, PAIR_X_DIM))
    y = torch.full((1, 4, 2, 3, 6), 1.0e6)
    valid = torch.zeros((1, 4, 2, 3), dtype=torch.bool)
    valid[0, 0, 0, 0] = True
    y[0, 0, 0, 0] = torch.tensor([0.1, 0.0, -0.2, 0.3, -1.0, 2.0])
    loss_a = probe_supervised_loss(predictor(x), y, valid)
    y2 = y.clone()
    y2[valid.logical_not()] = -7.0e6
    loss_b = probe_supervised_loss(predictor(x), y2, valid)
    assert torch.equal(loss_a, loss_b)
    assert int(valid.sum()) == 1


def test_predictor_is_frozen_while_residual_receives_gradient():
    actor = PAMSCPairActor(PairActorConfig(residual_bound=0.5))
    inputs = _inputs()
    out = actor(*inputs)
    out.residual.sum().backward()
    assert all(parameter.grad is None for parameter in actor.predictor.parameters())
    residual_last = actor.residual[-1]
    assert residual_last.weight.grad is not None
    assert float(residual_last.weight.grad.abs().sum()) > 0.0


def test_residual_is_bounded_and_gradient_free_fallback_is_exact():
    actor = PAMSCPairActor(PairActorConfig(residual_bound=0.5))
    with torch.no_grad():
        actor.residual[-1].bias.fill_(100.0)
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    sm.zero_()
    rm.zero_()
    out = actor(x, ctx, rm, sm, cm, suffix, fallback)
    assert torch.equal(out.cost, fallback)
    assert torch.equal(out.residual, torch.zeros_like(out.residual))
    assert torch.equal(out.probs[0, 1:], torch.zeros(3))
    valid_out = actor(*_inputs())
    assert float(valid_out.residual.detach().abs().max()) <= 0.5 + 1e-6


def test_invalid_resource_slots_do_not_contribute_to_candidate_cost():
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    rm[0, 0, 0, 1] = True
    actor = PAMSCPairActor(
        PairActorConfig(upgrade_background_tail=False),
        predictor=_ConstantPredictor(invalid_slot_value=1.0e4))
    first = actor(x, ctx, rm, sm, cm, suffix, fallback)
    actor_b = PAMSCPairActor(
        PairActorConfig(upgrade_background_tail=False),
        predictor=_ConstantPredictor(invalid_slot_value=0.0))
    second = actor_b(x, ctx, rm, sm, cm, suffix, fallback)
    assert torch.allclose(first.cost, second.cost)


def test_recursive_eta_uses_predictor_without_double_counting_tx():
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    rm[0, 0, 0, 1] = True
    rm[0, 0, 1, :2] = True
    sm[0, 0, 1] = True
    x[..., PAIR_X_FIELD["probe_service"]] = 9.0
    x[..., PAIR_X_FIELD["propagation"]] = 0.3
    refined, offsets = recursive_eta_query_offsets(
        x, rm, sm, cm, _ConstantPredictor(self_time=0.2))
    assert refined[0, 0, 0, 0, PAIR_X_FIELD["query_offset"]].item() == pytest.approx(0.0)
    assert refined[0, 0, 0, 1, PAIR_X_FIELD["query_offset"]].item() == pytest.approx(9.3)
    assert refined[0, 0, 1, 1, PAIR_X_FIELD["query_offset"]].item() == pytest.approx(0.5)
    assert offsets[0, 0, 1].item() == pytest.approx(1.0)
    # Scenario 0 remains physical: b/C + propagation, not the predictor.
    assert x[0, 0, 0, 1, PAIR_X_FIELD["query_offset"]].item() == 0.0


def test_cumulative_recursive_eta_rejects_negative_or_misaligned_terms():
    assert recursive_eta([1.0, 2.0], [3.0, 4.0], [5.0, 6.0]) == (9.0, 21.0)
    with pytest.raises(ValueError):
        recursive_eta([1.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        recursive_eta([-1.0], [1.0], [1.0])


def test_background_tail_is_signed_and_censoring_is_missing_not_zero_label():
    positive = background_tail_target(
        0.39, 0.03, 0.4,
        paired=True, base_matches_native=True,
        background_complete=True, rejected_or_censored=False)
    assert positive.valid
    assert positive.value == pytest.approx(0.2)
    negative = background_tail_target(
        0.55, -0.2, 0.4,
        paired=True, base_matches_native=True,
        background_complete=True, rejected_or_censored=False)
    assert negative.valid
    assert negative.value == pytest.approx(-1.5)
    missing = background_tail_target(
        0.55, 0.0, 0.4,
        paired=True, base_matches_native=False,
        background_complete=True, rejected_or_censored=False)
    assert not missing.valid
    assert missing.value == 0.0
    assert missing.reason == "base_native_mismatch"


def test_tail_head_is_independently_gated_and_supervised_by_tail_mask():
    predictor = ProbePredictor()
    actor = PAMSCPairActor(
        PairActorConfig(upgrade_background_tail=True), predictor=predictor)
    x = torch.zeros((1, 4, 2, 3, PAIR_X_DIM))
    y = torch.zeros((1, 4, 2, 3, 6))
    valid = torch.zeros((1, 4, 2, 3), dtype=torch.bool)
    tail_y = torch.full((1, 4, 2, 3), 100.0)
    tail_valid = torch.zeros((1, 4, 2, 3), dtype=torch.bool)
    tail_valid[0, 0, 0, 0] = True
    tail_y[0, 0, 0, 0] = -0.25
    loss = probe_supervised_loss(
        predictor(x), y, valid, tail_y=tail_y, tail_valid=tail_valid)
    loss.backward()
    assert predictor.tail.weight.grad is not None
    assert float(predictor.tail.weight.grad.abs().sum()) > 0.0
    assert bool(predictor.tail_head_ready.item())
    # The actor reads the same predictor's ready flag and can therefore use the
    # supervised signed head, while an untouched zero-initialized head is inert.
    out = actor(*_inputs())
    assert out.current_tail is not None


def test_commit_ledger_is_generation_aware_and_commit_identity_is_unique():
    ledger = PairCommitmentLedger(window_s=0.05)
    resource_g1 = ResourceKey(1, "N", 2, 1)
    resource_g2 = ResourceKey(1, "N", 2, 2)
    ledger.record_commit(
        attempt_id="a1", packet_id=7, resource=resource_g1,
        bits=10, now_s=1.0)
    ledger.record_commit(
        attempt_id="a2", packet_id=8, resource=resource_g1,
        bits=20, now_s=1.04)
    ledger.record_commit(
        attempt_id="a3", packet_id=9, resource=resource_g2,
        bits=40, now_s=1.04)
    assert ledger.recent_bits(resource_g1, 1.05) == 30
    assert ledger.recent_bits(resource_g2, 1.05) == 40
    assert ledger.recent_bits(resource_g1, 1.20) == 0
    with pytest.raises(ValueError, match="duplicate"):
        ledger.record_commit(
            attempt_id="a1", packet_id=10, resource=resource_g1,
            bits=1, now_s=1.05)


def test_slow_fast_mirror_stores_slow_base_not_executed_mixture():
    mirror = PairSlowFastControl(tau_slow_s=0.05)
    resources = (ResourceKey(1, "N", 2, 1), ResourceKey(1, "S", 3, 1))
    base = torch.tensor([0.0, 1.0])
    instant = torch.tensor([0.0, 0.0])
    first = mirror.update("scope", resources, base, instant, 1.0)
    assert torch.allclose(first.slow_base, base)
    assert torch.allclose(first.logits, instant)
    base2 = torch.tensor([1.0, 2.0])
    second = mirror.update("scope", resources, base2, instant, 1.05)
    expected = 1.0 - exp(-0.05 / 0.05)
    assert second.eta.item() == pytest.approx(expected)
    assert torch.allclose(second.slow_base, torch.tensor([expected, 1.0 + expected]))
    assert torch.allclose(second.logits, second.slow_base - base2)


def test_background_tail_is_added_once_per_candidate_not_per_resource():
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    rm[0, 0, 0, 1] = True
    ctx[0, 0, 1] = 3.9  # age/t_s = .39 s
    predictor = _ConstantPredictor(self_time=0.2)
    predictor.tail_head_ready = torch.tensor(True)
    actor = PAMSCPairActor(
        PairActorConfig(upgrade_background_tail=True), predictor=predictor)
    out = actor(x, ctx, rm, sm, cm, suffix, fallback)
    assert out.current_tail is not None
    assert out.current_tail[0, 0].item() == pytest.approx(0.01, abs=1e-7)


def test_physical_suffix_is_counted_once_and_ignored_by_fallback():
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    suffix[0, 0, 0] = 1.25
    actor = PAMSCPairActor()
    first = actor(x, ctx, rm, sm, cm, suffix, fallback)
    zero_suffix = suffix.clone()
    zero_suffix[0, 0, 0] = 0.0
    second = actor(x, ctx, rm, sm, cm, zero_suffix, fallback)
    assert first.cost[0, 0].item() == pytest.approx(second.cost[0, 0].item() + 1.25)
    sm.zero_()
    rm.zero_()
    suffix[0, 0, 0] = 999.0
    fallback_out = PAMSCPairActor()(x, ctx, rm, sm, cm, suffix, fallback)
    assert fallback_out.cost[0, 0].item() == pytest.approx(float(fallback[0, 0]))


def test_resource_tensor_validator_rejects_nonbinary_and_negative_fields():
    actor = PAMSCPairActor()
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    x[0, 0, 0, 0, PAIR_X_FIELD["observation_valid"]] = 0.5
    with pytest.raises(ValueError, match="observation_valid"):
        actor(x, ctx, rm, sm, cm, suffix, fallback)
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    x[0, 0, 0, 0, PAIR_X_FIELD["probe_service"]] = -0.1
    with pytest.raises(ValueError, match="probe_service"):
        actor(x, ctx, rm, sm, cm, suffix, fallback)


def test_valid_failure_target_must_be_binary():
    predictor = ProbePredictor()
    x = torch.zeros((1, 4, 2, 3, PAIR_X_DIM))
    y = torch.zeros((1, 4, 2, 3, 6))
    valid = torch.zeros((1, 4, 2, 3), dtype=torch.bool)
    valid[0, 0, 0, 0] = True
    y[0, 0, 0, 0, 1] = 0.25
    with pytest.raises(ValueError, match="binary"):
        probe_supervised_loss(predictor(x), y, valid)


def test_missing_age_does_not_invent_current_packet_tail_supervision():
    x, ctx, rm, sm, cm, suffix, fallback = _inputs()
    rm[0, 0, 0, 1] = True
    ctx[0, 0, 1] = 10.0
    ctx[0, 0, 2] = 0.0
    predictor = _ConstantPredictor(self_time=0.2)
    predictor.tail_head_ready = torch.tensor(True)
    out = PAMSCPairActor(
        PairActorConfig(upgrade_background_tail=True), predictor=predictor
    )(x, ctx, rm, sm, cm, suffix, fallback)
    assert out.current_tail is not None
    assert out.current_tail[0, 0].item() == pytest.approx(0.0)


def test_slow_fast_does_not_persist_illegal_candidate_as_future_evidence():
    mirror = PairSlowFastControl(tau_slow_s=0.05)
    resources = (
        ResourceKey(1, "N", 2, 1),
        ResourceKey(1, "S", 3, 1),
    )
    first = mirror.update(
        "scope", resources, torch.tensor([0.0, 1e-9]),
        torch.tensor([0.0, -5.0]), 1.0,
        cand_mask=torch.tensor([True, False]))
    assert torch.isfinite(first.logits[0])
    second = mirror.update(
        "scope", resources, torch.tensor([0.0, 2.0]),
        torch.tensor([0.0, 0.0]), 1.05,
        cand_mask=torch.tensor([True, True]))
    # The previously illegal resource has no cached base; it starts from its
    # current certified base instead of inheriting the masked sentinel.
    assert second.slow_base[1].item() == pytest.approx(2.0)


def test_c3_agent_ppo_freezes_predictor_and_updates_policy():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_PAIR, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_PAIR, _agent_cfg("pa_msc_pair"), 11)
    predictor_before = {
        name: value.detach().clone()
        for name, value in agent.actor.predictor.state_dict().items()
    }
    residual_before = agent.actor.residual[-1].weight.detach().clone()
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    for index in range(2):
        state = build_contract_observation(
            CONTRACT_PA_MSC_PAIR,
            _view(now=0.1 + index, pid=index + 1,
                  decision_id=index + 1, hop_index=0),
            decision_id=index + 1, hop_index=0, variant="full")
        action = agent.choose(state, mask, 0.1 + index)
        agent.remember(state, action, -0.1, state, mask, True)
    agent.finish_round(0.0)
    assert agent.train_steps > 0
    for name, value in agent.actor.predictor.state_dict().items():
        assert torch.equal(value, predictor_before[name])
    assert not torch.equal(
        agent.actor.residual[-1].weight.detach(), residual_before)


def test_pair_policy_ledger_waits_for_explicit_native_commit():
    from CODE.leo_sim.rl.routing_candidates.observation import _decision_observation
    from CODE.leo_sim.tests.test_four_routing_integration import _view
    from CODE.leo_sim.rl.routing_candidates.algorithms.pa_msc_pair import (
        PAMSCPairPolicy,
    )

    obs = _decision_observation(_view(now=0.1, pid=11, decision_id=11))
    policy = PAMSCPairPolicy(
        actor=PAMSCPairActor(PairActorConfig(optional_ledger=True)),
        deterministic=True, reference_contract_certified=True)
    decision = policy.act(obs)
    resource = policy._resource_key(obs, decision.action_index)
    assert policy.ledger.recent_bits(resource, obs.now_s) == 0
    policy.commit_decision(
        11, attempt_id="native-attempt-11", now_s=obs.now_s, committed=True)
    assert policy.ledger.recent_bits(resource, obs.now_s) == obs.packet_bits
