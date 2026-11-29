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


def _view(*, age_target: float | None = None) -> LocalForwardView:
    r1 = EdgeReport(2, 0.1, 0.1, 60.0, 0.02, 2,
                    queue_bits=1000, work_bits=2000, rate_bps=60e6,
                    propagation_s=0.02, generation=1)
    return LocalForwardView(
        sat=0, now=0.1, pid=1, src="a", dst="b", emitted_at=0.0,
        bits=131072, hops_taken=0, dst_features=(0.0, 1.0, 0.2),
        egress_count=2,
        ports=(
            Port(peer=1, up=True, queue=0.2, rate=60.0, propagation=0.02,
                 generation=1, queue_bits=100000, control_queue_bits=2000,
                 residual_bits=30000, rate_bps=60e6, propagation_s=0.02,
                 generated_at=0.04, received_at=0.05, expires_at=1.0,
                 reports=(r1,), reference_nodes=(0, 1, 2),
                 reference_propagation_s=0.04,
                 reference_serialization_s=2 * 131072 / 60e6),
            Port(peer=2, up=True, queue=0.3, rate=60.0, propagation=0.03,
                 generation=1, queue_bits=120000, control_queue_bits=2000,
                 residual_bits=30000, rate_bps=60e6, propagation_s=0.03),
            Port(None), Port(None),
        ),
        legal=("N", "S"), shortest=("N", "S"), base_order=("N", "S"),
        queue_capacity_packets=1000.0)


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
        "candidate_age_target_ms": None, "candidate_age_band_ms": 10.0,
        "candidate_age_fallback": "real_async", "clip_norm": 5.0,
    }
    agent = create_learner(contract, cfg, 11)
    state = build_contract_observation(contract, _view())
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    for _ in range(2):
        action = agent.choose(state, mask, 0.1)
        assert action in ("N", "S")
        agent.remember(state, action, 1.0, state, mask, True)
    agent.finish_round(0.0)
    assert agent.train_steps > 0
    diag = agent.save_and_verify(tmp_path)
    eval_cfg = {
        **cfg, "mode": "eval",
        "checkpoint_path": str(tmp_path / "online.pt"),
        "checkpoint_sha256": diag["checkpoint_sha256"],
        "checkpoint_metadata_sha256": diag["metadata_sha256"],
    }
    loaded = create_learner(contract, eval_cfg, 11)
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
def test_four_routing_resume_restores_optimizers_and_counters_not_old_ppo_rollout(tmp_path):
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _sha
    cfg = {
        "algorithm": "pa_msc_dmd", "mode": "train", "seed": 11, "lr": 3e-4,
        "batch_size": 2, "replay_size": 32, "target_update_interval": 10,
        "gamma": 1.0, "reward": "queue", "candidate_variant": "full",
        "candidate_gate_threshold": 0.5, "candidate_externality_coef": 1.0,
        "candidate_tau_tail_ms": 400.0, "candidate_aux_weight": 0.0,
        "candidate_label_max": 10, "candidate_label_horizon_ms": 100.0,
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
    # New native run starts a fresh episode at t=0.  Restoring the old
    # on-policy rollout here was the original semantic error.
    assert agent.replay_transitions
    assert resumed.replay_transitions == []
    assert resumed._mirror == {}
    assert resumed.rollout_id == agent.rollout_id + 1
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
                or (sat == 2 and lat < 1 and 10 <= lon < 11))

    geometry = StaticGeometry(
        3,
        neighbors_map={0: {"N": 1}, 1: {"S": 0, "E": 2}, 2: {"W": 1}},
        visible=visible)
    geometry.subpoint = lambda sat, at: (0.5, 0.5, 550.0)
    cfg = make_cfg({
        "endpoints": {"sites": [
            {"name": "a", "lat": 0.5, "lon": 0.5, "demand_weight": 1.0},
            {"name": "b", "lat": 0.5, "lon": 10.5, "demand_weight": 1.0},
        ]},
        "scenario": {
            "duration_s": 2.0, "time_step_s": 0.05,
            "num_satellites": 3, "num_planes": 1, "seed": 1,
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
            "candidate_aux_weight": 0.0, "candidate_label_max": 1000,
            "candidate_label_horizon_ms": 100.0,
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
    assert resources.summary()["observed_candidate_offers"] > 0
    assert resources.summary()["observed_attempts"] > 0
    assert decisions.summary()["action_distribution_all_decisions"]
    assert (sim / "pa_msc_dmd" / "metadata.json").is_file()


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
@pytest.mark.parametrize("algorithm,contract", (
    ("pa_msc_dmd", CONTRACT_PA_MSC_DMD),
    ("ipa_pmc_mirror", CONTRACT_IPA_PMC_MIRROR),
))
def test_online_mirror_reads_history_and_rejects_rematched_resource(algorithm, contract):
    from dataclasses import replace
    from CODE.leo_sim.rl import create_learner
    agent = create_learner(contract, {
        "algorithm": algorithm, "mode": "train", "seed": 11,
        "candidate_variant": "full", "batch_size": 2,
        "replay_size": 32, "epsilon_start": 0.0, "epsilon_end": 0.0,
    }, 11)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    first = _view()
    state = build_contract_observation(contract, first)
    agent.choose(state, mask, first.now)
    second = replace(first, now=0.12, pid=2)
    state2 = build_contract_observation(contract, second)
    agent.choose(state2, mask, second.now)
    pending = list(agent._pending.values())[-1]
    assert pending.context["y_prev"] is not None
    assert (pending.context["dt"] if algorithm == "pa_msc_dmd"
            else pending.context["eta"]) > 0
    # Same direction slots, but a different generation: no stale controller
    # state may be attached to the newly matched physical resource.
    changed = tuple(replace(p, generation=p.generation + 1)
                    if p.peer is not None else p for p in second.ports)
    third = replace(second, now=0.14, pid=3, ports=changed)
    agent.choose(build_contract_observation(contract, third), mask, third.now)
    assert list(agent._pending.values())[-1].context["y_prev"] is None


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_ppo_return_resets_at_terminal_even_for_reused_packet_id():
    from types import SimpleNamespace
    from CODE.leo_sim.rl.agents.four_routing import _BaseFourRoutingAgent
    fake = SimpleNamespace(gamma=1.0, replay_transitions=[
        SimpleNamespace(pid=7, now=0.1, reward=1.0, done=False),
        SimpleNamespace(pid=7, now=0.2, reward=2.0, done=True),
        SimpleNamespace(pid=7, now=0.3, reward=100.0, done=True),
    ])
    assert _BaseFourRoutingAgent._returns_by_episode(fake) == {
        0: 3.0, 1: 2.0, 2: 100.0,
    }


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_native_feature_units_and_first_hop_time():
    from dataclasses import replace
    a = _view()
    b = replace(a, now=a.now + 10.0, emitted_at=a.emitted_at + 10.0)
    for view in (a, b):
        c1 = unpack_state(CONTRACT_PA_MSC_DMD,
                          build_contract_observation(CONTRACT_PA_MSC_DMD, view))
        c2 = unpack_state(CONTRACT_IPA_PMC_MIRROR,
                          build_contract_observation(CONTRACT_IPA_PMC_MIRROR, view))
        c3 = unpack_state(CONTRACT_PA_MSC_PAIR,
                          build_contract_observation(CONTRACT_PA_MSC_PAIR, view,
                                                     variant="upgrade"))
        assert abs(c1["res_phys_resid"][0, 0, 10]) < 1e-6
        assert np.allclose(c3["x"][0, :, 0, 10], 0.0)
        cap = view.queue_capacity_packets * view.bits
        assert np.isclose(c2["raw_res_base"][0, 0, 0],
                          view.ports[0].queue_bits / cap)


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_label_time_join_survives_float32_observation_encoding():
    from dataclasses import replace
    from CODE.leo_sim.rl.agents.four_routing import _meta
    from CODE.leo_sim.rl.routing_candidates.observation import LAYOUTS
    view = replace(_view(), now=30.123456789, pid=16777217)
    state = build_contract_observation(CONTRACT_PA_MSC_DMD, view)
    sat, _dst, now, pid = _meta(LAYOUTS[CONTRACT_PA_MSC_DMD], state)
    assert sat == view.sat and pid == view.pid
    assert round(now, 9) == round(view.now, 9)


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_c3_first_link_labels_do_not_supervise_downstream_or_padding(monkeypatch):
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.agents.four_routing import _meta
    from CODE.leo_sim.rl.routing_candidates.algorithms import pa_msc_pair
    agent = create_learner(CONTRACT_PA_MSC_PAIR, {
        "algorithm": "pa_msc_pair", "mode": "train", "seed": 11,
        "candidate_variant": "upgrade", "batch_size": 2, "replay_size": 32,
    }, 11)
    state = build_contract_observation(CONTRACT_PA_MSC_PAIR, _view(),
                                       variant="upgrade")
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    action = agent.choose(state, mask, 0.1)
    agent.remember(state, action, 1.0, state, mask, True)
    tr = agent.replay_transitions[-1]
    sat, _dst, now, pid = _meta(agent.layout, state)
    label = {
        "native_checked": True,
        "self_time_s": 0.02, "failure": 0,
        "delta_data_residence_s": 0.001, "delta_control_residence_s": 0,
        "delta_data_rejected": 0, "delta_control_rejected": 0,
    }
    agent.set_auxiliary_labels({
        (pid, sat, round(now, 9)): {"by_action": {action: label}}
    })
    seen = []
    def inspect_mask(pred, target, valid):
        seen.append(valid.detach().cpu().numpy())
        return pred["pred"].sum() * 0
    monkeypatch.setattr(pa_msc_pair, "probe_supervised_loss", inspect_mask)
    loss = agent._update_auxiliary_loss([tr], {})
    assert loss is not None and len(seen) == 1
    assert seen[0].sum() == 2  # two scenario copies at the SAME first-hop instant
    assert not seen[0][..., 1:].any()
    assert seen[0][0, tr.policy_action_index, :, 0].all()


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_history_does_not_bypass_selected_age_or_generation():
    from dataclasses import replace
    from CODE.leo_sim.rl.local_forward import PortObservation
    from CODE.leo_sim.rl.routing_candidates.observation import _decision_observation
    view = _view()
    port = view.ports[0]
    edge = port.reports[0]
    def adv(generated, received, generation, sample_id):
        return PortObservation(
            sample_id=sample_id, generated_at=generated, received_at=received,
            expires_at=1.0, reports=(replace(edge, generation=generation),))
    history = (
        adv(0.01, 0.02, 1, "old_legal"),
        adv(0.03, 0.04, 2, "different_generation"),
        adv(0.08, 0.09, 1, "too_fresh_for_shadow"),
        adv(0.02, 0.11, 1, "not_arrived"),
    )
    view = replace(view, ports=(replace(port, observations=history), *view.ports[1:]))
    obs = _decision_observation(view)
    resource = obs.candidates[0].corridor[1].link.resource_id
    assert [v.observed_at for v in obs.advertisement_history[resource]] == [0.01, 0.04]


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_long_reference_corridor_keeps_observed_prefix_and_suffix():
    from dataclasses import replace
    view = _view()
    port = replace(view.ports[0], reference_nodes=(0, 1, 2, 3, 4, 5, 6, 7, 8),
                   reference_propagation_s=0.16,
                   reference_serialization_s=8 * view.bits / 60e6)
    view = replace(view, ports=(port, *view.ports[1:]))
    u = unpack_state(CONTRACT_PA_MSC_PAIR,
                     build_contract_observation(CONTRACT_PA_MSC_PAIR, view,
                                                variant="upgrade"))
    assert u["scenario_mask"][0].all()
    assert (u["resource_mask"][0].sum(axis=-1) == 2).all()
    expected = (0.16 - 0.04 + 6 * view.bits / 60e6) / 0.1
    assert np.allclose(u["suffix"][0], expected)


def test_native_replay_rejects_candidate_queries_and_requires_matching_service():
    from CODE.scripts.eight_routing_study import RoutingResourceCapture
    from CODE.leo_sim.rl.routing_candidates.labels import build_training_labels
    rid = {"sat": 0, "direction": "N", "peer": 1, "generation": 1}
    def run(mismatch=False, truncated=False):
        capture = RoutingResourceCapture(label_mode=True, modulus=1)
        capture.append(dict(rid, kind="candidate_offer", at=0.01,
            packet_id=1, bits=10, capacity_bits=100, rate_bps=1000.0,
            data_queue_bits=0, control_queue_bits=0, current_id=None,
            current_bits=None, current_remaining_bits=None,
            room=True, certified_until=0.11))
        # An inspection of a full alternative is not a background arrival.
        capture.append(dict(rid, kind="candidate_offer", at=0.02,
            packet_id=2, bits=10, capacity_bits=100, rate_bps=1000.0,
            room=False, certified_until=None))
        capture.append(dict(rid, kind="attempt", at=0.04, packet_id=3,
            bits=10, control=False, accepted=True, expiry_at=None))
        capture.append(dict(rid, kind="native_service_event",
            at=0.06 if mismatch else 0.05, event="service_exit",
            packet_id=3, control=False, outcome="ok", retired=False))
        if truncated:
            capture.dropped_attempts += 1
        return build_training_labels({}, [], capture, horizon_s=0.1)
    checked = run()
    assert checked.summary["labels_built"] == 1
    label = checked.by_key[(1, 0, 0.01)]["by_action"]["N"]
    assert label["native_checked"] and not label["ipa_valid"]
    assert label["delta_data_residence_s"] == pytest.approx(0.0)
    assert run(mismatch=True).summary["labels_built"] == 0
    assert run(truncated=True).summary["reason"] == "incomplete_native_evidence"
