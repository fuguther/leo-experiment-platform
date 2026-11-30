"""Adversarial operator tests for the C3 PA-MSC-Pair contract."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from math import exp

import numpy as np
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
    load_predictor_warmstart_payload,
    predictor_warmstart_payload,
    probe_supervised_loss,
    recursive_eta,
    recursive_eta_query_offsets,
)
from CODE.leo_sim.rl.routing_candidates.contracts import ResourceKey
from CODE.leo_sim.rl.routing_candidates.labels import build_training_labels
from CODE.leo_sim.rl.routing_candidates.pair_replay import (
    NativeAttemptBinding,
    ProbeLabel,
    ReplayResult,
    background_tail_from_native,
)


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


def _replay_result(
    *,
    completed=(),
    rejected=(),
    started=(),
    final_data=(),
    final_control=(),
) -> ReplayResult:
    return ReplayResult(
        data_residence_s=0.0,
        control_residence_s=0.0,
        data_rejected=len(rejected),
        control_rejected=0,
        probe_time_s=None,
        probe_rejected=False,
        completed=tuple(completed),
        rejected=tuple(rejected),
        probe_unfinished=False,
        started=tuple(started),
        final_waiting_data_ids=tuple(final_data),
        final_waiting_control_ids=tuple(final_control),
    )


def _probe_label(base: ReplayResult, inserted: ReplayResult) -> ProbeLabel:
    return ProbeLabel(
        self_time_s=0.1,
        failed_or_unfinished=False,
        delta_data_residence_s=0.0,
        delta_control_residence_s=0.0,
        delta_data_rejected=0,
        delta_control_rejected=0,
        base=base,
        inserted=inserted,
        horizon_s=0.1,
    )


class _LabelCapture(list):
    def __init__(self, events, *, certificates=(), native_service=(), topology_changes=()):
        super().__init__(events)
        self.label_mode = True
        self.dropped_attempts = 0
        self.dropped_native_events = 0
        self.native_service_events = list(native_service)
        self.topology_changes = list(topology_changes)
        self.window_certificates = tuple(certificates)


def test_pair_x_schema_is_exactly_24_resource_level_fields():
    assert PAIR_X_DIM == 24
    assert PAIR_X_FIELDS[PAIR_X_FIELD["workload_lb"]] == "workload_lb"
    assert PAIR_X_FIELDS[PAIR_X_FIELD["query_offset"]] == "query_offset"
    assert PAIR_X_FIELDS[PAIR_X_FIELD["physical_fan_in"]] == "physical_fan_in"
    assert PAIR_X_FIELDS[PAIR_X_FIELD["local"]] == "local"
    assert PAIR_X_FIELDS[-1] == "local"


def test_c3_label_schema_marks_native_tail_and_certification_semantics():
    from CODE.leo_sim.rl.routing_candidates import labels
    assert labels.SCHEMA == "leo-sim-four-routing-labels/v4"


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


def test_predictor_warmstart_is_explicit_strict_and_identity_bound():
    source = ProbePredictor()
    with torch.no_grad():
        source.head.bias.copy_(torch.linspace(-0.5, 0.5, 6))
        source.workload.weight.fill_(0.125)
        source.tail_head_ready.fill_(True)
    identity = {"time_scale_s": 0.1, "bits_ref": 131072}
    payload = predictor_warmstart_payload(
        source, feature_identity=identity,
        source_checkpoint_sha256="a" * 64, source_variant="upgrade")
    target = ProbePredictor()
    loaded = load_predictor_warmstart_payload(
        target, payload, expected_feature_identity=identity)
    for name, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[name])
    assert bool(target.tail_head_ready.item())
    assert loaded["state_sha256"] == payload["state_sha256"]
    with pytest.raises(ValueError, match="feature identity"):
        load_predictor_warmstart_payload(
            ProbePredictor(), payload,
            expected_feature_identity={**identity, "bits_ref": 1})
    tampered = dict(payload)
    tampered["state_dict"] = dict(payload["state_dict"])
    tampered["state_dict"]["head.bias"] = payload["state_dict"]["head.bias"] + 1.0
    with pytest.raises(ValueError, match="digest"):
        load_predictor_warmstart_payload(
            ProbePredictor(), tampered, expected_feature_identity=identity)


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


def test_background_tail_uses_native_e2e_and_pairs_data_pid_resource():
    job_id = "attempt:2:-1:0"
    base = _replay_result(
        completed=((job_id, 0.10),), started=((job_id, 0.0),))
    inserted = _replay_result(
        completed=((job_id, 0.13),), started=((job_id, 0.0),))
    control_binding = NativeAttemptBinding(
        job_id="attempt:99:-1:1", packet_id=99,
        resource_id="isl:0:2:N:g1", offset_s=0.01,
        control=True, accepted=True)
    data_binding = NativeAttemptBinding(
        job_id=job_id, packet_id=2, resource_id="isl:0:2:N:g1",
        offset_s=0.0, control=False, accepted=True)
    result = background_tail_from_native(
        _probe_label(base, inserted),
        (control_binding, data_binding),
        {2: 0.50, 99: 2.0},
        tau_tail_s=0.50,
        t_scale_s=0.1,
    )
    assert result.valid
    # Factual D_p=.50 remains above tau; local completion .10 is irrelevant.
    assert result.records[0].native_e2e_s == pytest.approx(0.50)
    assert result.records[0].local_shift_s == pytest.approx(0.03)
    assert result.value_s == pytest.approx(0.3)
    assert len(result.records) == 1

    missing_e2e = background_tail_from_native(
        _probe_label(base, inserted), (data_binding,), {},
        tau_tail_s=0.5, t_scale_s=0.1)
    assert not missing_e2e.valid
    assert missing_e2e.reason == "native_e2e_missing_or_censored"

    censored = _probe_label(
        _replay_result(started=((job_id, 0.0),)),
        _replay_result(started=((job_id, 0.0),)))
    incomplete = background_tail_from_native(
        censored, (data_binding,), {2: 0.5},
        tau_tail_s=0.5, t_scale_s=0.1)
    assert not incomplete.valid
    assert incomplete.reason == "background_incomplete_or_censored"

    duplicate = background_tail_from_native(
        _probe_label(base, inserted), (data_binding, data_binding),
        {2: 0.5}, tau_tail_s=0.5, t_scale_s=0.1)
    assert not duplicate.valid
    assert duplicate.reason == "duplicate_native_pid_resource_pair"


def test_empty_query_window_requires_explicit_parent_certificate():
    resource_id = "isl:0:2:S:g1"
    events = [
        {
            "kind": "candidate_offer", "event_semantics": "candidate_query",
            "at": 0.0, "decision_id": 7, "hop_index": 2,
            "stable_decision_key": "11:2", "sat": 0, "direction": "S",
            "peer": 2, "generation": 1, "packet_id": 11, "bits": 100,
            "capacity_bits": 1000, "rate_bps": 1000.0,
            "admissible": True, "room": True, "chosen": None,
            "data_queue_bits": 0, "control_queue_bits": 0,
            "current_id": None, "current_bits": None,
            "current_remaining_bits": None, "current_control": None,
            "data_queue_ids": (), "data_queue_sizes": (),
            "control_queue_ids": (), "control_queue_sizes": (),
            "resource_id": resource_id, "link_up": True,
        },
        {
            "kind": "candidate_decision", "at": 0.0, "decision_id": 7,
            "packet_id": 11, "stable_decision_key": "11:2", "chosen": "N",
        },
    ]
    certificate = {
        "resource_id": resource_id,
        "start_s": 0.0,
        "end_s": 0.1,
        "trace_complete": True,
        "constant_rate": True,
        "continuous_contact": True,
        "no_queue_removal": True,
        "event_order_certified": True,
        "prestate_reconstructed": True,
        "final_state_reconstructed": True,
        "tie_order": "reject",
    }
    bundle = build_training_labels(
        {"deliveries": {}}, [], _LabelCapture(events, certificates=(certificate,)),
        horizon_s=0.1, tau_tail_ms=400.0)
    target = bundle.by_key["11:2"]["by_action"]["S"]
    assert target["replay_checked"]
    assert target["empty_replay_certified"]
    assert target["hop_index"] == 2
    assert target["tail_valid"]
    assert target["tail_finite_difference_s"] == pytest.approx(0.0)
    assert bundle.summary["empty_windows_certified"] == 1

    uncertified = build_training_labels(
        {"deliveries": {}}, [], _LabelCapture(events),
        horizon_s=0.1, tau_tail_ms=400.0)
    assert uncertified.by_key == {}
    assert uncertified.summary["empty_windows_rejected"] == 1


def test_c3_replay_keeps_factual_focal_arrival_when_inserting_probe():
    resource_id = "isl:0:1:N:g1"
    common = {
        "sat": 0, "direction": "N", "peer": 1, "generation": 1,
    }
    offer = {
        "kind": "candidate_offer", "event_semantics": "candidate_query",
        "at": 0.0, "decision_id": 31, "hop_index": 2,
        "stable_decision_key": "31:2", "packet_id": 31, "bits": 100,
        "capacity_bits": 1000, "rate_bps": 1000.0,
        "admissible": True, "room": True, "chosen": None,
        "data_queue_bits": 0, "control_queue_bits": 0,
        "current_id": None, "current_bits": None,
        "current_remaining_bits": None, "current_control": None,
        "data_queue_ids": (), "data_queue_sizes": (),
        "control_queue_ids": (), "control_queue_sizes": (),
        "resource_id": resource_id, "link_up": True, **common,
    }
    decision = {
        "kind": "candidate_decision", "at": 0.0, "decision_id": 31,
        "packet_id": 31, "stable_decision_key": "31:2", "chosen": "N",
    }
    attempt = {
        "kind": "attempt", "at": 0.0, "packet_id": 31, "bits": 100,
        "control": False, "accepted": True, **common,
    }
    start = {
        "kind": "native_service_event", "event": "dequeue_for_service",
        "event_sequence": 1, "at": 0.0, "packet_id": 31, "control": False,
        "control_iid": None, "in_service": True,
        "data_queue_bits": 0, "control_queue_bits": 0, **common,
    }
    completion = {
        "kind": "native_service_event", "event": "service_exit",
        "event_sequence": 2, "at": 0.1, "packet_id": 31, "control": False,
        "control_iid": None, "in_service": False,
        "data_queue_bits": 0, "control_queue_bits": 0, **common,
    }
    events = [offer, decision, attempt, start, completion]
    capture = _LabelCapture(
        events, native_service=(start, completion))
    bundle = build_training_labels(
        {"deliveries": {}}, [], capture,
        horizon_s=0.1, tau_tail_ms=400.0)
    target = bundle.by_key["31:2"]["by_action"]["N"]
    assert target["replay_checked"]
    assert not target["empty_replay_certified"]
    assert target["tail_valid"]
    assert target["tail_records"] == []
    # The factual focal packet is part of base replay; it is not the virtual
    # probe and therefore is excluded from background-tail aggregation.
    assert bundle.summary["chosen_attempt_matches"] == 1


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


def test_slow_fast_control_aligns_cached_base_by_resource_key_order():
    mirror = PairSlowFastControl(tau_slow_s=0.05)
    north = ResourceKey(1, "N", 2, 1)
    south = ResourceKey(1, "S", 3, 1)
    first = mirror.update(
        "scope", (north, south),
        base_logits=torch.tensor([1.0, 2.0]),
        instant_logits=torch.tensor([1.0, 2.0]), now_s=1.0)
    assert torch.allclose(first.slow_base, torch.tensor([1.0, 2.0]))
    eta = 1.0 - exp(-0.05 / 0.05)
    second = mirror.update(
        "scope", (south, north),
        base_logits=torch.tensor([3.0, 4.0]),
        instant_logits=torch.tensor([3.0, 4.0]), now_s=1.05)
    assert torch.allclose(
        second.slow_base,
        torch.tensor([
            (1.0 - eta) * 2.0 + eta * 3.0,
            (1.0 - eta) * 1.0 + eta * 4.0,
        ]), atol=1e-6)
    assert torch.allclose(second.logits, second.slow_base)


def test_live_c3_agent_uses_resource_aligned_time_decay_and_exact_ppo_replay():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _meta
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_PAIR, build_contract_observation, unpack_state,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_PAIR, _agent_cfg("pa_msc_pair"), 19)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    view1 = _view(now=0.10, pid=1, decision_id=1, hop_index=0)
    changed_ports = (
        replace(view1.ports[0], queue_bits=1_800_000, residual_bits=200_000),
        replace(view1.ports[1], queue_bits=1_600_000, residual_bits=180_000),
        *view1.ports[2:],
    )
    view2 = replace(
        _view(now=0.15, pid=2, decision_id=2, hop_index=0),
        ports=changed_ports)
    state1 = build_contract_observation(
        CONTRACT_PA_MSC_PAIR, view1,
        decision_id=1, hop_index=0, variant="full")
    state2 = build_contract_observation(
        CONTRACT_PA_MSC_PAIR, view2,
        decision_id=2, hop_index=0, variant="full")

    agent.choose(state1, mask, 0.10)
    sat, dst, _now, _pid = _meta(agent.layout, state1)
    scope = (int(sat), int(dst))
    previous = {
        resource: value.detach().clone()
        for resource, value in agent._pair_slow_fast._slow[scope].items()}

    unpacked2 = unpack_state(agent.layout, state2)
    cand2 = unpacked2["cand_mask"].astype(bool) & unpacked2["legal"].astype(bool)
    with torch.no_grad():
        out2 = agent.actor(
            torch.from_numpy(unpacked2["x"]).unsqueeze(0),
            torch.from_numpy(unpacked2["ctx"]).unsqueeze(0),
            torch.from_numpy(unpacked2["resource_mask"]).bool().unsqueeze(0),
            torch.from_numpy(unpacked2["scenario_mask"]).bool().unsqueeze(0),
            torch.from_numpy(cand2).unsqueeze(0),
            torch.from_numpy(unpacked2["suffix"]).unsqueeze(0),
            torch.from_numpy(unpacked2["fallback_cost"]).unsqueeze(0),
        )
    base2 = out2.base_logits[0]
    instant2 = out2.instant_logits[0]
    resources2 = agent._pair_resource_keys(unpacked2, cand2)
    legal_indices = np.flatnonzero(cand2)
    assert any(
        not torch.allclose(previous[resources2[index]], base2[index])
        for index in legal_indices)

    action2 = agent.choose(state2, mask, 0.15)
    pending = list(agent._pending.values())[-1]
    policy_context = pending.context["pair_policy_context"]
    eta = 1.0 - exp(-0.05 / 0.05)
    assert policy_context["pair_slow_eta"] == pytest.approx(eta, rel=1e-6)
    stored_slow = torch.from_numpy(policy_context["pair_slow_base"])
    expected_slow = torch.full_like(base2, -1e9)
    fixed_half = torch.full_like(base2, -1e9)
    for index in legal_indices:
        prior = previous[resources2[index]]
        expected_slow[index] = (1.0 - eta) * prior + eta * base2[index]
        fixed_half[index] = 0.5 * prior + 0.5 * base2[index]
    assert torch.allclose(
        stored_slow[legal_indices], expected_slow[legal_indices], atol=1e-6)
    assert not torch.allclose(
        expected_slow[legal_indices], fixed_half[legal_indices], atol=1e-5)

    expected_logits = (expected_slow + instant2 - base2).masked_fill(~torch.from_numpy(cand2), -1e9)
    expected_policy = torch.softmax(expected_logits, dim=-1)
    legal_mask = torch.from_numpy(pending.context["policy_legal_mask"])
    uniform = legal_mask.float() / legal_mask.float().sum().clamp_min(1.0)
    epsilon = float(pending.context["behaviour_epsilon"])
    expected_behavior = (1.0 - epsilon) * expected_policy + epsilon * uniform
    assert torch.allclose(
        torch.from_numpy(pending.context["behaviour_distribution"]),
        expected_behavior, atol=1e-6)

    agent.remember_with_cost(
        state2, action2, -0.1, state2, mask, True,
        decision_id=2, decision_at=0.15,
        stable_decision_key="2:0")
    rebuilt_log_probs, _value = agent._forward_train_transition(
        agent.replay_transitions[-1])
    assert torch.allclose(
        rebuilt_log_probs.exp(), expected_behavior, atol=1e-6)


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


def test_later_native_decision_hop_supervises_predictor_workload():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_PAIR, build_contract_observation,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    agent = create_learner(CONTRACT_PA_MSC_PAIR, _agent_cfg("pa_msc_pair"), 13)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    labels = {}
    workload_before = agent.actor.predictor.workload.bias.detach().clone()
    for offset in range(2):
        now = 0.1 + offset
        decision_id = 21 + offset
        state = build_contract_observation(
            CONTRACT_PA_MSC_PAIR,
            _view(now=now, pid=decision_id, decision_id=decision_id, hop_index=2),
            decision_id=decision_id, hop_index=2, variant="full")
        action = agent.choose(state, mask, now)
        agent.remember_with_cost(
            state, action, -0.1, state, mask, True,
            decision_id=decision_id, decision_at=now,
            stable_decision_key=f"{decision_id}:2")
        labels[f"{decision_id}:2"] = {
            "by_action": {
                direction: {
                    "replay_checked": True,
                    "resource_scope": "first_hop_link",
                    "query_at_s": now,
                    "hop_index": 2,
                    "self_time_s": 0.2,
                    "failure": 0.0,
                    "delta_data_residence_s": 0.0,
                    "delta_control_residence_s": 0.0,
                    "delta_data_rejected": 0,
                    "delta_control_rejected": 0,
                    "q_true_norm": 0.35 + offset,
                    "tail_valid": False,
                }
                for direction in ("N", "S")
            }
        }
    agent.set_auxiliary_labels(labels)
    agent.finish_round(0.0)
    assert agent.auxiliary_loss_terms > 0
    assert not torch.equal(
        agent.actor.predictor.workload.bias.detach(), workload_before)


def test_c3_agent_exposes_predictor_only_warmstart_interface():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import CONTRACT_PA_MSC_PAIR
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg

    agent = create_learner(CONTRACT_PA_MSC_PAIR, _agent_cfg("pa_msc_pair"), 17)
    expected = {
        name: value.detach().clone()
        for name, value in agent.actor.predictor.state_dict().items()}
    payload = agent.export_predictor_warmstart(
        source_checkpoint_sha256="b" * 64)
    with torch.no_grad():
        for parameter in agent.actor.predictor.parameters():
            parameter.add_(0.25)
    restored = agent.import_predictor_warmstart(payload)
    assert restored["source_checkpoint_sha256"] == "b" * 64
    assert restored["source_variant"] == "full"
    for name, value in agent.actor.predictor.state_dict().items():
        assert torch.equal(value, expected[name])


def test_predictor_warmstart_phase_uses_physical_prior_and_exports_only_predictor(tmp_path):
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _direction_id_to_action
    from CODE.leo_sim.rl.routing_candidates.observation import (
        CONTRACT_PA_MSC_PAIR, build_contract_observation, unpack_state,
    )
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

    export_path = tmp_path / "c3-predictor.pt"
    cfg = {
        **_agent_cfg("pa_msc_pair"),
        "candidate_pair_phase": "predictor_warmstart",
        "candidate_pair_warmstart_epsilon": 0.0,
        "candidate_pair_predictor_export_path": str(export_path),
    }
    agent = create_learner(CONTRACT_PA_MSC_PAIR, cfg, 23)
    assert agent.epsilon(0.0) == 0.0
    assert agent.epsilon(10_000.0) == 0.0
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    predictor_before = {
        name: value.detach().clone()
        for name, value in agent.actor.predictor.state_dict().items()}
    nonpredictor_before = {
        name: value.detach().clone()
        for name, value in agent.actor.named_parameters()
        if not name.startswith("predictor.")}
    labels = {}

    for offset in range(2):
        now = 0.1 + offset
        decision_id = 41 + offset
        state = build_contract_observation(
            CONTRACT_PA_MSC_PAIR,
            _view(now=now, pid=decision_id, decision_id=decision_id, hop_index=1),
            decision_id=decision_id, hop_index=1, variant="full")
        unpacked = unpack_state(agent.layout, state)
        legal = unpacked["cand_mask"].astype(bool) & unpacked["legal"].astype(bool)
        legal_indices = np.flatnonzero(legal)
        expected_index = int(legal_indices[int(np.argmin(
            np.asarray(unpacked["fallback_cost"])[legal_indices]))])
        expected_action = _direction_id_to_action(int(round(float(
            unpacked["candidate_direction_ids"][expected_index]))))

        original_forward = agent.actor.forward
        agent.actor.forward = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("predictor_warmstart must not use learned actor forward"))
        try:
            action = agent.choose(state, mask, now)
        finally:
            agent.actor.forward = original_forward
        assert action == expected_action
        pending = list(agent._pending.values())[-1]
        behavior = pending.context["behaviour_distribution"]
        assert behavior[expected_index] == pytest.approx(1.0)
        assert float(np.sum(behavior)) == pytest.approx(1.0)
        agent.remember_with_cost(
            state, action, -0.1, state, mask, True,
            decision_id=decision_id, decision_at=now,
            stable_decision_key=f"{decision_id}:1")
        labels[f"{decision_id}:1"] = {
            "by_action": {
                direction: {
                    "replay_checked": True,
                    "resource_scope": "first_hop_link",
                    "query_at_s": now,
                    "hop_index": 1,
                    "self_time_s": 0.2,
                    "failure": 0.0,
                    "delta_data_residence_s": 0.0,
                    "delta_control_residence_s": 0.0,
                    "delta_data_rejected": 0,
                    "delta_control_rejected": 0,
                    "q_true_norm": 0.3 + offset,
                    "tail_valid": False,
                }
                for direction in ("N", "S")
            }
        }

    agent.set_auxiliary_labels(labels)
    loss = agent.finish_round(0.0)
    assert loss is not None and np.isfinite(loss)
    assert agent.train_steps == 0
    assert agent.predictor_update_steps == 1
    assert export_path.is_file()
    assert agent.last_predictor_export["file_sha256"] == hashlib.sha256(
        export_path.read_bytes()).hexdigest()
    artifact_payload = torch.load(
        export_path, map_location="cpu", weights_only=True)
    assert artifact_payload["schema"] == "pa-msc-pair-predictor-warmstart/v1"
    assert set(artifact_payload["state_dict"]) == set(
        agent.actor.predictor.state_dict())
    assert any(
        not torch.equal(value, predictor_before[name])
        for name, value in agent.actor.predictor.state_dict().items())
    for name, value in agent.actor.named_parameters():
        if not name.startswith("predictor."):
            assert torch.equal(value, nonpredictor_before[name])
    diagnostic = agent.diagnostics()
    assert diagnostic["candidate_pair_phase"] == "predictor_warmstart"
    assert diagnostic["total_predictor_update_steps"] == 1


def test_standard_c3_constructor_requires_exact_predictor_artifact_sha(tmp_path):
    from CODE.leo_sim.rl import LearningUnavailable, create_learner
    from CODE.leo_sim.rl.routing_candidates.observation import CONTRACT_PA_MSC_PAIR
    from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg

    source = create_learner(
        CONTRACT_PA_MSC_PAIR, _agent_cfg("pa_msc_pair"), 29)
    artifact = tmp_path / "predictor.pt"
    exported = source.export_predictor_checkpoint(
        artifact, source_checkpoint_sha256="d" * 64)
    expected = {
        name: value.detach().clone()
        for name, value in source.actor.predictor.state_dict().items()}
    cfg = {
        **_agent_cfg("pa_msc_pair"),
        "candidate_pair_predictor_path": str(artifact),
        "candidate_pair_predictor_sha256": exported["file_sha256"],
    }
    loaded = create_learner(CONTRACT_PA_MSC_PAIR, cfg, 31)
    for name, value in loaded.actor.predictor.state_dict().items():
        assert torch.equal(value, expected[name])
    assert loaded.loaded_predictor_warmstart["source_checkpoint_sha256"] == "d" * 64

    with pytest.raises(LearningUnavailable, match="SHA mismatch"):
        create_learner(CONTRACT_PA_MSC_PAIR, {
            **cfg,
            "candidate_pair_predictor_sha256": "0" * 64,
        }, 31)
    with pytest.raises(LearningUnavailable, match="requires both path and SHA"):
        create_learner(CONTRACT_PA_MSC_PAIR, {
            **_agent_cfg("pa_msc_pair"),
            "candidate_pair_predictor_path": str(artifact),
        }, 31)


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
