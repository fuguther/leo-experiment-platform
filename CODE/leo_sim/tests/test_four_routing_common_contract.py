from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from CODE.leo_sim.rl.agents.four_routing import _Transition, _meta
from CODE.leo_sim.rl.routing_candidates.observation import (
    CONTRACT_IPA_PMC_MIRROR, CONTRACT_PA_MSC_DMD, CONTRACT_PA_MSC_PAIR,
    LAYOUTS, build_contract_observation, unpack_state,
)
from CODE.leo_sim.tests.test_four_routing_integration import _agent_cfg, _view

TORCH = bool(importlib.util.find_spec("torch"))


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_ppo_returns_reset_at_each_terminal_with_reused_pid():
    from CODE.leo_sim.rl import create_learner

    agent = create_learner(CONTRACT_PA_MSC_DMD, _agent_cfg("pa_msc_dmd"), 11)
    state = np.zeros(agent.input_dim, dtype=np.float32)
    mask = np.ones(5, dtype=bool)
    team = np.zeros(48, dtype=np.float32)
    # Two independent episodes use the same pid but must never share a reward
    # suffix across their terminal boundaries.
    specs = [
        (1.0, 1.0, False),
        (2.0, 2.0, True),
        (3.0, 10.0, False),
        (4.0, 20.0, True),
    ]
    for index, (now, reward, done) in enumerate(specs):
        agent.replay_transitions.append(_Transition(
            state=state.copy(), action="N", policy_action_index=1,
            behaviour_logprob=0.0, value=0.0, reward=reward,
            next_state=state.copy(), next_mask=mask, done=done,
            cost=0.0, pid=7, now=now, rollout_id=agent.current_rollout_id,
            decision_id=index, stable_decision_key=f"7:{index}",
            team_state=team.copy(), next_team_state=team.copy(),
            cohort_id="same-world",
        ))
    with __import__("torch").no_grad():
        # gamma=1 in the test fixture, so the expected returns are arithmetic.
        returns = agent._returns_by_episode()
    assert returns[0] == pytest.approx(3.0)
    assert returns[1] == pytest.approx(2.0)
    assert returns[2] == pytest.approx(30.0)
    assert returns[3] == pytest.approx(20.0)


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_c2_agent_caches_blended_slow_base_not_instant_base():
    from CODE.leo_sim.rl import create_learner

    agent = create_learner(
        CONTRACT_IPA_PMC_MIRROR, _agent_cfg("ipa_pmc_mirror"), 11)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    first = build_contract_observation(
        CONTRACT_IPA_PMC_MIRROR, _view(now=0.1, pid=1, decision_id=1),
        decision_id=1, hop_index=0)
    agent.choose(first, mask, 0.1)
    assert agent.commit_decision(
        1, attempt_id="c2-first", now_s=0.1, committed=True)
    second = build_contract_observation(
        CONTRACT_IPA_PMC_MIRROR, _view(now=0.2, pid=2, decision_id=2),
        decision_id=2, hop_index=0)
    # Snapshot the context before choose() advances the mirror; this is the
    # exact context the online decision and PPO reconstruction must use.
    context = agent._online_policy_context(second)
    assert context is not None and context["eta_coeff"] > 0.0
    with __import__("torch").no_grad():
        _logits, _value, aux = agent._forward(second, deterministic_context=context)
    agent.choose(second, mask, 0.2)
    assert agent.commit_decision(
        2, attempt_id="c2-second", now_s=0.2, committed=True)
    sat, dst, _now, _pid = _meta(agent.layout, second)
    expected = aux["mirror_base"].detach().cpu().numpy()
    stored = agent._mirror[(sat, dst)]["y"]
    assert np.allclose(stored, expected)
    assert "eta_coeff" in context


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
def test_c3_agent_ledger_waits_for_native_commit():
    from CODE.leo_sim.rl import create_learner
    from CODE.leo_sim.rl.routing_candidates.contracts import ResourceKey

    agent = create_learner(CONTRACT_PA_MSC_PAIR, _agent_cfg("pa_msc_pair"), 11)
    state = build_contract_observation(
        CONTRACT_PA_MSC_PAIR, _view(now=0.1, pid=1, decision_id=77),
        decision_id=77, hop_index=0)
    mask = {"deliver": False, "N": True, "S": True, "E": False, "W": False}
    assert agent.choose(state, mask, 0.1) in ("N", "S")
    u = unpack_state(agent.layout, state)
    idx = agent._selected_index
    from CODE.leo_sim.rl.agents.four_routing import _runtime_resource_identities
    identities = _runtime_resource_identities(agent.layout, state)
    direction = "N" if u["candidate_direction_ids"][idx] == 1 else "S"
    resource = ResourceKey(
        0, direction, int(identities[idx, 2]), int(identities[idx, 3]))
    assert agent._pair_commit_ledger.recent_bits(resource, 0.1) == 0
    assert agent.commit_decision(77, attempt_id="pid:1:hop:0:decision:77:test",
                                 now_s=0.1) is True
    assert agent._pair_commit_ledger.recent_bits(resource, 0.1) > 0


def test_queue_event_aggregator_is_time_weighted_not_sample_counted():
    from CODE.scripts.eight_routing_study import QueueEventAggregator

    agg = QueueEventAggregator(0.02)
    # Native queue tuple: at, sat, direction, peer, generation, retired,
    # data_bits, ctrl_bits, in_service, event, pid.
    agg.append((0.0, 0, "N", 1, 1, False, 100, 0, False, "enqueue_data", 1))
    agg.append((0.01, 0, "N", 1, 1, False, 100, 0, False, "enqueue_data", 1))
    agg.append((0.02, 0, "N", 1, 1, False, 0, 0, False, "service_exit", 1))
    rows = agg.finalize(0.03)
    first = [row for row in rows if row["window_start_s"] == 0.0][0]
    assert first["source"] == "native_queue_transition_event_time_integral"
    assert first["mean_data_queue_bits"] == pytest.approx(100.0)


@pytest.mark.skipif(not TORCH, reason="dedicated PyTorch runtime unavailable")
@pytest.mark.parametrize("algorithm,contract", (
    ("ipa_pmc_mirror", CONTRACT_IPA_PMC_MIRROR),
    ("pa_msc_pair", CONTRACT_PA_MSC_PAIR),
))
def test_native_competing_corridor_c2_c3_train_and_persist(
        tmp_path, algorithm, contract):
    from CODE.leo_sim import config, kernel, receipt
    from CODE.leo_sim.batch import compile_run_trace
    from CODE.leo_sim.tests.test_four_routing_integration import (
        _small_branch_geometry, _small_native_four_cfg,
    )
    from CODE.scripts.eight_routing_study import (
        RoutingResourceCapture, SampledEventSink,
    )
    import torch

    cfg = _small_native_four_cfg(algorithm, contract)
    if algorithm == "ipa_pmc_mirror":
        cfg["config"]["learning"].update(
            candidate_c2_tail_mode="ru", candidate_c2_failure_penalty_ms=3_000.0)
        cfg = config.resolve_config(cfg["config"])
    sim = tmp_path / algorithm
    sim.mkdir()
    manifest, trace_bytes, rows = compile_run_trace(cfg, str(sim))
    resources = RoutingResourceCapture(label_mode=True)
    result = kernel.run_simulation(
        cfg, rows, geometry=_small_branch_geometry(),
        resource_sink=resources,
        decision_sink=SampledEventSink(), timeline_sink=SampledEventSink(),
        learning_out_dir=sim / algorithm)
    receipt.write_run(str(sim), cfg, trace_bytes, manifest, result, rows)
    assert receipt.verify_receipt_dir(str(sim)) == []
    assert result["learning"]["train_steps"] > 0
    assert result["learning"]["last_loss_components"]
    if algorithm == "ipa_pmc_mirror":
        controller = result["learning"]["c2_three_timescale"]
        assert controller["tail_updates"] == 1
        assert controller["tail_cost_count"] == len(rows)
    resume = torch.load(sim / algorithm / "resume.pt", weights_only=False)
    assert resume["transitions"]
    assert resume["runtime_state"] is not None
