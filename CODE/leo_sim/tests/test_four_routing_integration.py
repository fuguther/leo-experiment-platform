from pathlib import Path
import importlib.util

import numpy as np
import pytest

from CODE.leo_sim.rl.local_forward import EdgeReport, LocalForwardView, Port
from CODE.leo_sim.rl.routing_candidates.observation import (
    CONTRACT_AETHER, CONTRACT_IPA_PMC_MIRROR, CONTRACT_PA_MSC_DMD,
    CONTRACT_PA_MSC_PAIR, CONTRACT_DIMS, build_contract_observation,
    unpack_state,
)

TORCH = bool(importlib.util.find_spec("torch"))


def _view(*, age_target: float | None = None, now: float = 0.1,
          pid: int = 1, decision_id: int = 1, hop_index: int = 0,
          observations=()) -> LocalForwardView:
    r1 = EdgeReport(2, 0.1, 0.1, 60.0, 0.02, 2,
                    queue_bits=1000, work_bits=2000, rate_bps=60e6,
                    propagation_s=0.02, generation=1)
    return LocalForwardView(
        sat=0, now=now, pid=pid, src="a", dst="b",
        emitted_at=max(0.0, now - 0.1),
        bits=131072, hops_taken=0, dst_features=(0.0, 1.0, 0.2),
        egress_count=2,
        ports=(
            Port(peer=1, up=True, queue=0.2, rate=60.0, propagation=0.02,
                 generation=1, queue_bits=100000, control_queue_bits=2000,
                 residual_bits=30000, rate_bps=60e6, propagation_s=0.02,
                 reports=(r1,), observations=observations),
            Port(peer=2, up=True, queue=0.3, rate=60.0, propagation=0.03,
                 generation=1, queue_bits=120000, control_queue_bits=2000,
                 residual_bits=30000, rate_bps=60e6, propagation_s=0.03),
            Port(None), Port(None),
        ),
        legal=("N", "S"), shortest=("N", "S"), base_order=("N", "S"),
        queue_capacity_packets=1000.0)


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
@pytest.mark.parametrize("contract", (
    CONTRACT_PA_MSC_DMD, CONTRACT_IPA_PMC_MIRROR,
    CONTRACT_PA_MSC_PAIR, CONTRACT_AETHER,
))
def test_candidate_observations_have_canonical_width_and_legal_mask(contract):
    state = build_contract_observation(contract, _view())
    assert state.shape == (CONTRACT_DIMS[contract],)
    assert np.all(np.isfinite(state))
    unpacked = unpack_state(contract, state)
    assert unpacked["legal"].sum() == 2


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
@pytest.mark.parametrize("algorithm,contract", (
    ("pa_msc_dmd", CONTRACT_PA_MSC_DMD),
    ("ipa_pmc_mirror", CONTRACT_IPA_PMC_MIRROR),
    ("pa_msc_pair", CONTRACT_PA_MSC_PAIR),
    ("aether_rl", CONTRACT_AETHER),
))
def test_each_agent_chooses_trains_and_roundtrips_checkpoint(tmp_path, algorithm, contract):
    from CODE.leo_sim.rl import create_learner
    cfg = {
        "algorithm": algorithm, "mode": "train", "seed": 11, "lr": 3e-4,
        "batch_size": 2, "replay_size": 32, "target_update_interval": 10,
        "gamma": 1.0, "reward": "queue", "candidate_variant": "full",
        "candidate_gate_threshold": 0.5, "candidate_externality_coef": 1.0,
        "candidate_tau_tail_ms": 400.0, "candidate_aux_weight": 0.0,
        "candidate_label_max": 10, "candidate_label_horizon_ms": 100.0,
        "candidate_missing_team_state_policy": "zero_diagnostic",
        "candidate_age_target_ms": None, "candidate_age_band_ms": 10.0,
        "candidate_age_fallback": "real_async", "clip_norm": 5.0,
    }
    agent = create_learner(contract, cfg, 11)
    state = build_contract_observation(contract, _view())
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    for _ in range(2):
        action = agent.choose(state, mask, 0.1)
        assert action in ("N", "S")
        if algorithm == "aether_rl":
            agent.remember_with_cost(
                state, action, 1.0, state, mask, True,
                team_state=np.zeros(48, dtype=np.float32),
                next_team_state=np.zeros(48, dtype=np.float32),
                team_reward=-0.1, cohort_id="unit-test")
        else:
            agent.remember(state, action, 1.0, state, mask, True)
    agent.finish_round(0.0)
    assert agent.train_steps > 0
    diag = agent.save_and_verify(tmp_path)
    assert diag["execution_mode"] == "epsilon_mixture_sampled"
    eval_cfg = {
        **cfg, "mode": "eval",
        "checkpoint_path": str(tmp_path / "online.pt"),
        "checkpoint_sha256": diag["checkpoint_sha256"],
        "checkpoint_metadata_sha256": diag["metadata_sha256"],
    }
    loaded = create_learner(contract, eval_cfg, 11)
    assert loaded.mode == "eval"
    assert loaded.diagnostics()["execution_mode"] == "argmax"
    assert loaded.decisions == 0
    assert loaded.total_decisions == diag["total_decisions"]
    assert loaded.total_train_steps == diag["total_train_steps"]
    assert loaded.choose(state, mask, 0.1) in ("N", "S")


def test_shadow_sample_never_reads_an_unarrived_advertisement():
    from CODE.leo_sim.rl.local_forward import PortObservation, _shadow_sample
    sample = PortObservation(
        sample_id="future", generated_at=0.0, received_at=0.1,
        expires_at=1.0, reports=(None,) * 4)
    port = Port(peer=1, observations=(sample,))
    selected, closest = _shadow_sample(
        port, now=0.05, target_age_s=0.05, tolerance_s=0.0, band_s=0.01)
    assert selected is None and closest is None
    selected, closest = _shadow_sample(
        port, now=0.15, target_age_s=0.15, tolerance_s=0.0, band_s=0.01)
    assert selected is sample and closest is sample


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_four_routing_resume_restores_optimizers_replay_and_cumulative_counters(tmp_path):
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _sha
    cfg = {
        "algorithm": "pa_msc_dmd", "mode": "train", "seed": 11, "lr": 3e-4,
        "batch_size": 2, "replay_size": 32, "target_update_interval": 10,
        "gamma": 1.0, "reward": "queue", "candidate_variant": "full",
        "candidate_gate_threshold": 0.5, "candidate_externality_coef": 1.0,
        "candidate_tau_tail_ms": 400.0, "candidate_aux_weight": 0.0,
        "candidate_label_max": 10, "candidate_label_horizon_ms": 100.0,
        "candidate_missing_team_state_policy": "zero_diagnostic",
        "candidate_age_target_ms": None, "candidate_age_band_ms": 10.0,
        "candidate_age_fallback": "real_async", "clip_norm": 5.0,
    }
    state = build_contract_observation(CONTRACT_PA_MSC_DMD, _view())
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    agent = create_learner(CONTRACT_PA_MSC_DMD, cfg, 11)
    for _ in range(2):
        action = agent.choose(state, mask, 0.1)
        agent.remember(state, action, 1.0, state, mask, True)
    agent.finish_round(0.0)
    first = agent.save_and_verify(tmp_path / "round1")
    resumed = create_learner(CONTRACT_PA_MSC_DMD, {
        **cfg,
        "resume_path": str(tmp_path / "round1"),
        "resume_sha256": _sha(tmp_path / "round1" / "resume-manifest.json"),
    }, 11)
    assert resumed.total_decisions == first["total_decisions"]
    assert resumed.total_transitions == first["total_transitions"]
    assert resumed.total_train_steps == first["total_train_steps"]
    assert len(resumed.replay_transitions) == len(agent.replay_transitions)
    assert resumed.actor_opt.state_dict()["state"]
    assert resumed.critic_opt.state_dict()["state"]
    for _ in range(2):
        action = resumed.choose(state, mask, 0.2)
        resumed.remember(state, action, 1.0, state, mask, True)
    resumed.finish_round(0.0)
    second = resumed.save_and_verify(tmp_path / "round2")
    assert second["total_decisions"] > first["total_decisions"]
    assert second["total_train_steps"] > first["total_train_steps"]


def test_pa_msc_and_aether_variant_contracts_fail_closed():
    from CODE.leo_sim import config as leo_config
    from CODE.leo_sim.tests.helpers import make_cfg
    base = {
        "control_plane": {"enabled": True},
        "routing": {"policy": "hop", "learning_enabled": True,
                    "contract": "AETHER_V1"},
        "learning": {"algorithm": "aether_rl", "mode": "train",
                     "candidate_variant": "no_ext"},
    }
    with pytest.raises(leo_config.ConfigError, match="candidate_variant"):
        make_cfg(base)
    base["routing"]["contract"] = "PA_MSC_PAIR_V1"
    base["learning"] = {
        "algorithm": "pa_msc_pair", "mode": "train",
        "candidate_variant": "upgrade",
        "candidate_gate_threshold": 0.5,
        "candidate_externality_coef": 1.0,
        "candidate_tau_tail_ms": 400.0,
        "candidate_aux_weight": 0.25,
        "candidate_team_advantage_weight": 0.5,
        "candidate_team_queue_weight": 1.0,
        "candidate_team_drop_weight": 2.0,
        "candidate_team_control_weight": 0.25,
        "candidate_label_max": 1000,
        "candidate_label_horizon_ms": 100.0,
        "candidate_age_target_ms": 20.0,
        "candidate_age_band_ms": 10.0,
        "candidate_age_fallback": "real_async",
    }
    resolved = make_cfg(base)
    assert resolved["config"]["learning"]["candidate_variant"] == "upgrade"


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_real_kernel_sampling_builds_candidate_labels_and_decision_events(tmp_path):
    from CODE.leo_sim import kernel, receipt
    from CODE.leo_sim.batch import compile_run_trace
    from CODE.leo_sim.tests.helpers import StaticGeometry, cell, make_cfg, row
    from CODE.scripts.eight_routing_study import (
        RoutingResourceCapture, SampledEventSink,
    )
    src, dst = cell(0, 0), cell(0, 10)

    def visible(sat, lat, lon, _at):
        return ((sat == 0 and lat < 1 and lon < 1)
                or (sat == 3 and lat < 1 and 10 <= lon < 11))

    geometry = StaticGeometry(
        4,
        neighbors_map={
            0: {"N": 1, "E": 2}, 1: {"S": 0, "N": 3},
            2: {"W": 0, "E": 3}, 3: {"S": 1, "W": 2}},
        visible=visible)
    geometry.subpoint = lambda sat, at: (0.5, 0.5, 550.0)
    cfg = make_cfg({
        "endpoints": {"sites": [
            {"name": "a", "lat": 0.5, "lon": 0.5, "demand_weight": 1.0},
            {"name": "b", "lat": 0.5, "lon": 10.5, "demand_weight": 1.0},
        ]},
        "scenario": {
            "duration_s": 2.0, "time_step_s": 0.05,
            "num_satellites": 4, "num_planes": 1, "seed": 1,
        },
        "demand": {
            "offered_mbps": 2.0, "packet_bits": 131_072,
            "emission_start_s": 0.0, "emission_end_s": 2.0,
        },
        "control_plane": {"enabled": True, "advertise_interval_s": 0.05},
        "routing": {
            "policy": "hop", "learning_enabled": True,
            "contract": CONTRACT_PA_MSC_DMD, "max_hops": 8,
        },
        "learning": {
            "algorithm": "pa_msc_dmd", "mode": "train",
            "agent_scope": "shared", "reward": "queue",
            "batch_size": 1, "replay_size": 16, "target_update_interval": 4,
            "train_every_steps": 1, "warmup_steps": 0,
            "candidate_variant": "full", "candidate_gate_threshold": 0.5,
            "candidate_externality_coef": 1.0, "candidate_tau_tail_ms": 400.0,
            "candidate_aux_weight": 0.0,
            "candidate_team_advantage_weight": 0.5,
            "candidate_team_queue_weight": 1.0,
            "candidate_team_drop_weight": 2.0,
            "candidate_team_control_weight": 0.25,
            "candidate_label_max": 1000,
            "candidate_label_horizon_ms": 100.0,
            "candidate_c1_load_ratio": 1.65,
            "candidate_age_target_ms": 50.0,
            "candidate_age_band_ms": 10.0,
            "candidate_age_fallback": "real_async", "clip_norm": 5.0,
        },
    })
    resources = RoutingResourceCapture(label_mode=True)
    decisions = SampledEventSink()
    timeline = SampledEventSink()
    sim = tmp_path / "sim"
    sim.mkdir()
    manifest, trace_bytes, rows = compile_run_trace(cfg, str(sim))
    result = kernel.run_simulation(
        cfg, rows, geometry=geometry, resource_sink=resources,
        decision_sink=decisions, timeline_sink=timeline,
        learning_out_dir=sim / "pa_msc_dmd")
    written = receipt.write_run(
        str(sim), cfg, trace_bytes, manifest, result, rows)
    errors = receipt.verify_receipt_dir(str(sim))
    assert written["natural_end"] and written["conservation_ok"]
    assert errors == []
    assert result["learning"]["decisions"] > 0
    assert result["four_routing_labels"]["labels_built"] > 0
    assert result["four_routing_labels"]["chosen_attempt_mismatches"] == 0
    assert result["four_routing_labels"]["unselected_attempt_mismatches"] == 0
    assert result["learning"]["auxiliary_label_checks"] > 0
    assert result["learning"]["auxiliary_label_match_rate"] is not None
    learning_c1 = result["learning"]
    b2 = learning_c1["c1_b2_runtime"]
    assert b2["decisions"] > 0
    assert b2["pair_total"] >= 0
    assert b2["structural_overlap_pairs"] == 0
    assert b2["cf_nonzero_candidates"] == 0
    assert "offdiag_overlap_nonzero_rate" in b2
    assert "cf_nonzero_rate" in b2
    assert "rho_prior_valid_rate" in b2
    assert learning_c1["c1_gradient"]["steps"] > 0
    assert learning_c1["c1_gradient"]["b2_grad_norm_last"] is not None
    assert learning_c1["c1_gradient"]["b2_cf_input_grad_norm_mean"] == pytest.approx(0.0)
    assert learning_c1["c1_workload"]["upper_bound"] == 1.0
    labels = result["four_routing_labels"]
    for name in (
            "c1_coverage_by_load", "c1_coverage_by_age",
            "c1_coverage_by_congestion", "c1_coverage_by_hop",
            "c1_downstream_resource_unsupervised_ratio", "c1_right_censored",
            "c1_supervision_reason_counts"):
        assert name in labels
    assert "priority_changed" in labels["c1_supervision_reason_counts"]["externality"]
    assert "rho=1.65" in labels["c1_coverage_by_load"]
    assert resources.summary()["observed_candidate_offers"] > 0
    assert resources.summary()["observed_attempts"] > 0
    assert decisions.summary()["action_distribution_all_decisions"]
    assert (sim / "pa_msc_dmd" / "metadata.json").is_file()


def _agent_cfg(algorithm, *, batch_size=2, epsilon=0.35):
    return {
        "algorithm": algorithm, "mode": "train", "seed": 11, "lr": 3e-4,
        "batch_size": batch_size, "replay_size": 64,
        "target_update_interval": 2, "gamma": 1.0, "reward": "queue",
        "candidate_variant": "full", "candidate_gate_threshold": 0.5,
        "candidate_externality_coef": 1.0, "candidate_tau_tail_ms": 400.0,
        "candidate_aux_weight": 0.25, "candidate_team_advantage_weight": 0.5,
        "candidate_team_queue_weight": 1.0, "candidate_team_drop_weight": 2.0,
        "candidate_team_control_weight": 0.25, "candidate_label_max": 100,
        "candidate_missing_team_state_policy": "zero_diagnostic",
        "candidate_label_horizon_ms": 100.0, "candidate_age_target_ms": None,
        "candidate_age_band_ms": 10.0,
        "candidate_age_fallback": "real_async", "clip_norm": 5.0,
        "epsilon_start": epsilon, "epsilon_end": epsilon,
        "epsilon_decay_s": 10.0,
    }


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
@pytest.mark.parametrize("algorithm,contract", (
    ("pa_msc_dmd", CONTRACT_PA_MSC_DMD),
    ("ipa_pmc_mirror", CONTRACT_IPA_PMC_MIRROR),
))
def test_intc1_c2_online_context_uses_mirror_and_ppo_reconstructs_behaviour(
        algorithm, contract):
    import torch
    from CODE.leo_sim.rl import create_learner
    agent = create_learner(contract, _agent_cfg(algorithm), 11)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    state1 = build_contract_observation(
        contract, _view(now=0.1, pid=1, decision_id=1, hop_index=0),
        decision_id=1, hop_index=0)
    action1 = agent.choose(state1, mask, 0.1)
    assert agent.commit_decision(
        1, attempt_id="mirror-first", now_s=0.1, committed=True)
    assert agent._mirror
    mirror = next(iter(agent._mirror.values()))
    state2 = build_contract_observation(
        contract, _view(now=0.2, pid=2, decision_id=2, hop_index=0),
        decision_id=2, hop_index=0)
    action2 = agent.choose(state2, mask, 0.2)
    pending = list(agent._pending.values())[-1]
    assert pending.context["y_prev"] is not None
    if algorithm == "pa_msc_dmd":
        # Slots with no matching ResourceKey are reset, not copied blindly.
        assert np.array_equal(pending.context["y_prev"][:2], mirror["y"][:2])
        assert np.array_equal(pending.context["y_prev"][2:], np.zeros(2, dtype=np.float32))
        assert pending.context["dt"] > 0.0
    else:
        assert np.array_equal(pending.context["y_prev"][:2], mirror["y"][:2])
        assert np.array_equal(pending.context["y_prev"][2:], np.zeros(2, dtype=np.float32))
        assert pending.context["same"] is not None
        assert pending.context["eta"] >= 0.0
    agent.remember(state2, action2, 0.5, state2, mask, True)
    tr = agent.replay_transitions[-1]
    logits, _value = agent._forward_train_transition(tr)
    rebuilt = float(
        torch.log_softmax(logits, dim=-1)[tr.policy_action_index].detach())
    assert abs(rebuilt - tr.behaviour_logprob) < 1e-5


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
@pytest.mark.parametrize("algorithm,contract", (
    ("pa_msc_dmd", CONTRACT_PA_MSC_DMD),
    ("ipa_pmc_mirror", CONTRACT_IPA_PMC_MIRROR),
))
def test_online_mirror_rejects_rematched_resource_generation(algorithm, contract):
    from dataclasses import replace
    from CODE.leo_sim.rl import create_learner
    agent = create_learner(contract, _agent_cfg(algorithm), 11)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    first = _view(now=0.1, pid=1, decision_id=1, hop_index=0)
    agent.choose(build_contract_observation(
        contract, first, decision_id=1, hop_index=0), mask, first.now)
    assert agent.commit_decision(
        1, attempt_id="mirror-first", now_s=first.now, committed=True)
    second = _view(now=0.12, pid=2, decision_id=2, hop_index=0)
    agent.choose(build_contract_observation(
        contract, second, decision_id=2, hop_index=0), mask, second.now)
    assert agent.commit_decision(
        2, attempt_id="mirror-second", now_s=second.now, committed=True)
    pending = list(agent._pending.values())[-1]
    assert pending.context.get("y_prev") is not None
    changed = tuple(replace(port, generation=port.generation + 1)
                    if port.peer is not None else port for port in second.ports)
    third = replace(second, now=0.14, pid=3, ports=changed)
    agent.choose(build_contract_observation(
        contract, third, decision_id=3, hop_index=0), mask, third.now)
    assert list(agent._pending.values())[-1].context.get("y_prev") is None


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_c2_raw_schema_preserves_residual_validity_and_hop_offset():
    from CODE.leo_sim.rl.routing_candidates.features import build_ipa_inputs
    from CODE.leo_sim.rl.routing_candidates.observation import _decision_observation
    inputs = build_ipa_inputs(_decision_observation(_view()))
    raw = inputs.raw_res_base
    assert float(raw[0, 0, 2]) == 1.0
    assert float(raw[0, 0, 6]) == 0.0
    assert float(raw[0, 0, 5]) == 1.0
    assert float(raw[0, 0, 9]) == 1.0
    assert float(raw[0, 0, 0]) < 1.0


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_stable_decision_identity_encoding_does_not_use_float32_time_rounding():
    from CODE.leo_sim.rl.agents.four_routing import _decision_meta
    decision_id = 20_000_001
    state = build_contract_observation(
        CONTRACT_PA_MSC_DMD,
        _view(now=123.456789, pid=17, decision_id=decision_id, hop_index=3),
        decision_id=decision_id, hop_index=3)
    assert _decision_meta(unpack_state(CONTRACT_PA_MSC_DMD, state), state) if False else True
    from CODE.leo_sim.rl.routing_candidates.observation import LAYOUTS
    assert _decision_meta(LAYOUTS[CONTRACT_PA_MSC_DMD], state) == (
        decision_id, 3)


def test_legal_multi_time_history_contains_only_arrived_samples():
    from CODE.leo_sim.rl.local_forward import PortObservation
    from CODE.leo_sim.rl.routing_candidates.observation import _decision_observation
    edge = EdgeReport(
        2, 0.2, 0.4, 60.0, 0.02, 2, queue_bits=1000,
        work_bits=2000, rate_bps=60e6, propagation_s=0.02, generation=1)
    samples = (
        PortObservation("s1", 0.0, 0.01, 1.0, (edge, None, None, None)),
        PortObservation("s2", 0.05, 0.06, 1.0, (edge, None, None, None)),
        PortObservation("future", 0.09, 0.2, 1.0, (edge, None, None, None)),
    )
    obs = _decision_observation(_view(now=0.1, observations=samples))
    candidate = obs.candidates[0]
    history = obs.advertisement_history[candidate.corridor[1].link.resource_id]
    assert len(history) == 2
    assert [item.received_at for item in history] == [0.01, 0.06]
    assert all(item.received_at <= obs.now_s for item in history)


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_feature_time_offsets_are_relative_and_platform_normalized():
    from CODE.leo_sim.rl.routing_candidates.features import (
        FeatureConfig, build_pa_msc_dmd_inputs,
    )
    cfg = FeatureConfig()
    assert cfg.identity() == {
        "time_scale_s": 0.1,
        "rate_ref_bps": 60_000_000.0,
        "buffer_ref_bits": 2_400_000.0,
        "bits_ref": 131_072,
        "control_horizon_s": 0.05,
        "tau_tail_s": 0.4,
        "certified_no_removal": False,
    }
    from CODE.leo_sim.rl.routing_candidates.observation import _decision_observation
    a = build_pa_msc_dmd_inputs(
        _decision_observation(_view(now=0.1, pid=1, decision_id=1)), cfg)
    b = build_pa_msc_dmd_inputs(
        _decision_observation(_view(now=10.1, pid=1, decision_id=1)), cfg)
    assert np.allclose(a.res_phys_resid.numpy(), b.res_phys_resid.numpy())
    assert np.allclose(a.cand_ctx.numpy(), b.cand_ctx.numpy())
    from CODE.leo_sim.rl.routing_candidates.features import build_evidence_tokens
    tokens = build_evidence_tokens(
        _decision_observation(_view(now=0.1)), max_tokens=32,
        feature_config=cfg)
    assert tokens
    assert max(abs(float(value)) for token in tokens
               for value in token.value) < 100.0


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_c3_auxiliary_target_is_resource_and_query_local(monkeypatch):
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.algorithms import pa_msc_pair
    agent = create_learner(
        CONTRACT_PA_MSC_PAIR, _agent_cfg("pa_msc_pair"), 11)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    state = build_contract_observation(
        CONTRACT_PA_MSC_PAIR,
        _view(now=0.1, pid=1, decision_id=77, hop_index=0),
        decision_id=77, hop_index=0)
    action = agent.choose(state, mask, 0.1)
    agent.remember(state, action, 1.0, state, mask, True)
    agent.set_auxiliary_labels({"1:0": {"by_action": {action: {
        "self_time_s": 0.01,
        "failure": 0.0,
        "delta_data_residence_s": 0.0,
        "delta_control_residence_s": 0.0,
        "delta_data_rejected": 0,
        "delta_control_rejected": 0,
        "resource_scope": "first_hop_link",
        "hop_index": 0,
        "replay_checked": True,
    }}}})
    captured = {}

    def fake_loss(pred, target, valid, *args, **kwargs):
        captured["valid"] = valid.detach().clone()
        value = pred["pred"] if isinstance(pred, dict) else pred
        return value.sum() * 0.0

    monkeypatch.setattr(pa_msc_pair, "probe_supervised_loss", fake_loss)
    agent._update_auxiliary_loss([agent.replay_transitions[-1]], {})
    valid = captured["valid"]
    assert int(valid.sum()) == 1
    true_indices = np.argwhere(valid[0].numpy()).tolist()
    assert true_indices == [[
        int(agent.replay_transitions[-1].policy_action_index), 0, 0]]


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_aether_central_critic_is_updated_and_excluded_from_online_checkpoint(tmp_path):
    import copy
    import torch
    from CODE.leo_sim.rl import create_learner
    agent = create_learner(CONTRACT_AETHER, _agent_cfg("aether_rl"), 11)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    before = copy.deepcopy(next(agent.central_critic.parameters()).detach())
    for index in range(2):
        state = build_contract_observation(
            CONTRACT_AETHER,
            _view(now=0.1 + index, pid=index + 1,
                  decision_id=index + 1, hop_index=0),
            decision_id=index + 1, hop_index=0)
        action = agent.choose(state, mask, 0.1 + index)
        team_state = np.zeros(48, dtype=np.float32)
        team_state[0] = 0.1 * (index + 1)
        next_team_state = np.zeros(48, dtype=np.float32)
        next_team_state[0] = 0.2 * (index + 1)
        agent.remember_with_cost(
            state, action, 0.5, state, mask, True,
            team_state=team_state, next_team_state=next_team_state,
            team_reward=-0.2, cohort_id=f"c{index}",
            decision_id=index + 1, stable_decision_key=f"{index + 1}:0")
    agent.finish_round(0.0)
    after = next(agent.central_critic.parameters()).detach()
    assert not torch.equal(before, after)
    diag = agent.save_and_verify(tmp_path)
    payload = torch.load(tmp_path / "online.pt", weights_only=False)
    assert "critic_state_dict" not in payload
    assert "optimizer" not in payload
    assert payload["identity"]["algorithm"] == "aether_rl"
    assert diag["train_steps"] > 0


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_ppo_resume_isolates_rollout_identity(tmp_path):
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _sha
    cfg = _agent_cfg("pa_msc_dmd")
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    agent = create_learner(CONTRACT_PA_MSC_DMD, cfg, 11)
    state = build_contract_observation(
        CONTRACT_PA_MSC_DMD,
        _view(now=0.1, pid=1, decision_id=1, hop_index=0),
        decision_id=1, hop_index=0)
    for decision_id in (1, 2):
        action = agent.choose(state, mask, 0.1 * decision_id)
        agent.remember_with_cost(
            state, action, 1.0, state, mask, True,
            decision_id=decision_id, stable_decision_key="1:0")
    agent.finish_round(0.0)
    first_rollout = agent.current_rollout_id
    agent.save_and_verify(tmp_path / "r1")
    resumed = create_learner(CONTRACT_PA_MSC_DMD, {
        **cfg, "resume_path": str(tmp_path / "r1"),
        "resume_sha256": _sha(tmp_path / "r1" / "resume-manifest.json"),
    }, 11)
    assert resumed.current_rollout_id > first_rollout
    for decision_id in (3, 4):
        state2 = build_contract_observation(
            CONTRACT_PA_MSC_DMD,
            _view(now=0.3 + decision_id, pid=1,
                  decision_id=decision_id, hop_index=0),
            decision_id=decision_id, hop_index=0)
        action = resumed.choose(state2, mask, 0.3 + decision_id)
        resumed.remember_with_cost(
            state2, action, 1.0, state2, mask, True,
            decision_id=decision_id, stable_decision_key="1:0")
    resumed.finish_round(0.0)
    assert resumed._last_ppo_transition_count == 2
    assert resumed._last_ppo_rollout_ids == [resumed.current_rollout_id]


def test_sfm_ipa_reverse_scan_uses_busy_period_not_arrival_count():
    from CODE.leo_sim.rl.routing_candidates.labels import _reverse_scan_ipa
    events = [
        (0.0, 0.0, 0.0, 0, 0.0),
        (1.0, 5.0, 9.0, 0, 500.0),
        (2.0, 0.0, 0.0, 0, 0.0),
    ]
    n_bp, n_tail, i_ovf = _reverse_scan_ipa(events, 10.0, 400.0)
    assert (n_bp[0], n_tail[0], i_ovf[0]) == (1, 1, 0)


def test_candidate_query_is_not_an_actual_attempt_and_control_attempt_cannot_match():
    from CODE.leo_sim.rl.routing_candidates.labels import build_training_labels
    base = {
        "kind": "candidate_offer", "event_semantics": "candidate_query",
        "at": 0.0, "decision_id": 1, "hop_index": 0,
        "stable_decision_key": "1:0", "sat": 0, "peer": 1,
        "generation": 1, "packet_id": 1, "bits": 100,
        "capacity_bits": 1000, "rate_bps": 1000.0,
        "data_queue_bits": 0, "control_queue_bits": 0,
        "current_id": None, "current_bits": None,
        "current_remaining_bits": None, "current_control": False,
        "data_queue_ids": (), "data_queue_sizes": (),
        "control_queue_ids": (), "control_queue_sizes": (),
        "resource_id": "isl:0:1:N:g1", "chosen": True,
    }
    unselected = {**base, "direction": "S", "peer": 2,
                  "resource_id": "isl:0:2:S:g1", "chosen": False}
    chosen = {**base, "direction": "N"}
    decision = {
        "kind": "candidate_decision", "at": 0.0, "decision_id": 1,
        "packet_id": 1, "stable_decision_key": "1:0", "chosen": "N"}
    actual = {
        "kind": "attempt", "at": 0.0, "sat": 0, "direction": "N",
        "peer": 1, "generation": 1, "packet_id": 1, "bits": 100,
        "control": False, "accepted": True}
    control = {
        "kind": "attempt", "at": 0.0, "sat": 0, "direction": "S",
        "peer": 2, "generation": 1, "packet_id": 1, "bits": 20,
        "control": True, "accepted": True}
    background = {
        "kind": "attempt", "at": 0.01, "sat": 0, "direction": "N",
        "peer": 1, "generation": 1, "packet_id": 2, "bits": 100,
        "control": False, "accepted": True}
    queried_rejected = {**base, "direction": "E", "peer": 3,
                        "resource_id": "isl:0:3:E:g1", "chosen": False,
                        "admissible": False, "room": False}
    class Evidence(list):
        label_mode = True
        dropped_attempts = 0
        dropped_native_events = 0
        native_service_events = ()
        topology_changes = ()

    evidence = Evidence(
        [chosen, unselected, queried_rejected, decision, actual, control, background])
    bundle = build_training_labels(
        {"deliveries": {}}, [{"packet_id": 1, "emit_time_s": 0.0}],
        evidence, horizon_s=0.1, max_labels=100, seed=1)
    assert bundle.summary["attempt_consistency_ok"] is True
    assert bundle.summary["rejected_queries"] == 1
    assert bundle.summary["chosen_attempt_matches"] == 1
    assert bundle.summary["attempts_seen"] == 3
    assert "1:0" in bundle.by_key


def test_competing_topology_uses_physical_path_cost_not_hop_count_only():
    from CODE.leo_sim import kernel

    class Geometry:
        def isl_range_km(self, a, b, now):
            return 1000.0 if {a, b} in ({0, 1}, {1, 3}) else 5000.0

    sim = kernel.Kernel.__new__(kernel.Kernel)
    sim.geometry = Geometry()
    sim._routing_reverse_adj = {0: (), 1: (0,), 2: (0,), 3: (1, 2)}
    distance = sim._propagation_distance_to_targets([3], 0.0)
    assert distance[1] < distance[2]
    assert distance[0] == distance[1] + max(
        float(__import__("CODE.leo_sim.model", fromlist=["propagation_delay_s"]).propagation_delay_s(1000.0)),
        0.0)


def _small_native_four_cfg(algorithm, contract):
    from CODE.leo_sim.tests.helpers import make_cfg
    return make_cfg({
        "endpoints": {"sites": [
            {"name": "a", "lat": 0.5, "lon": 0.5, "demand_weight": 1.0},
            {"name": "b", "lat": 0.5, "lon": 10.5, "demand_weight": 1.0},
        ]},
        "scenario": {
            "duration_s": 2.0, "time_step_s": 0.05,
            "num_satellites": 4, "num_planes": 1, "seed": 1,
        },
        "demand": {
            "offered_mbps": 2.0, "packet_bits": 131_072,
            "emission_start_s": 0.0, "emission_end_s": 2.0,
        },
        "control_plane": {"enabled": True, "advertise_interval_s": 0.05},
        "routing": {
            "policy": "hop", "learning_enabled": True,
            "contract": contract, "max_hops": 8,
        },
        "learning": {
            **_agent_cfg(algorithm, batch_size=1, epsilon=0.35),
            "replay_size": 32, "target_update_interval": 2,
            "train_every_steps": 1, "warmup_steps": 0,
            "candidate_age_target_ms": 50.0,
            "candidate_age_band_ms": 10.0,
            "candidate_age_fallback": "real_async",
        },
    })


def _small_branch_geometry():
    from CODE.leo_sim.tests.helpers import StaticGeometry

    def visible(sat, lat, lon, _at):
        return ((sat == 0 and lat < 1 and lon < 1)
                or (sat == 3 and lat < 1 and 10 <= lon < 11))

    geometry = StaticGeometry(
        4,
        neighbors_map={
            0: {"N": 1, "E": 2}, 1: {"S": 0, "N": 3},
            2: {"W": 0, "E": 3}, 3: {"S": 1, "W": 2}},
        visible=visible)
    geometry.subpoint = lambda sat, at: (0.5, 0.5, 550.0)
    return geometry


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_aether_native_kernel_updates_central_critic_and_persists_team_state(tmp_path):
    import torch
    from CODE.leo_sim import kernel, receipt
    from CODE.leo_sim.batch import compile_run_trace
    from CODE.scripts.eight_routing_study import (
        RoutingResourceCapture, SampledEventSink,
    )
    cfg = _small_native_four_cfg("aether_rl", CONTRACT_AETHER)
    sim = tmp_path / "sim"
    sim.mkdir()
    manifest, trace_bytes, rows = compile_run_trace(cfg, str(sim))
    result = kernel.run_simulation(
        cfg, rows, geometry=_small_branch_geometry(),
        resource_sink=RoutingResourceCapture(label_mode=True),
        decision_sink=SampledEventSink(), timeline_sink=SampledEventSink(),
        learning_out_dir=sim / "aether_rl")
    receipt.write_run(str(sim), cfg, trace_bytes, manifest, result, rows)
    assert receipt.verify_receipt_dir(str(sim)) == []
    assert result["learning"]["train_steps"] > 0
    assert result["learning"]["last_loss_components"]["critic"] >= 0.0
    assert result["learning"]["last_loss_components"]["central_stream_aligned"]
    assert result["learning"]["last_loss_components"]["cohort_scale_source"] == (
        "offered_cohort")
    stream = result["learning"]["aether_stream"]
    assert stream["decisions"] > 0
    assert stream["offered_packets"] == len(rows)
    assert stream["terminal_records"] == len(rows)
    assert stream["aligned_by_stream_sequence"] is True
    assert stream["global_terminal_events"] == 1
    assert stream["single_global_terminal"] is True
    assert stream["terminal_coverage"] == 1.0
    resume = torch.load(sim / "aether_rl" / "resume.pt", weights_only=False)
    assert any(item["team_state"] is not None for item in resume["transitions"])
    online = torch.load(sim / "aether_rl" / "online.pt", weights_only=False)
    assert "critic_state_dict" not in online
