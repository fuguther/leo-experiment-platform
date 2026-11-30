"""Adversarial operator tests for the C4 AETHER-RL contract.

These tests deliberately exercise the failure modes that a shape-only smoke
test cannot catch: action-specific evidence routing, a hard gate with a real
straight-through gradient, score/head algebra, action-conditioned central
critic inputs, and event-centered team advantages.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from CODE.leo_sim.rl.routing_candidates.algorithms.aether_rl import (
    ACTIONS,
    AETHERCentralCritic,
    AETHERConfig,
    AETHERGlobalBudget,
    AETHERPolicy,
    AETHERActor,
    AETHERTeamBatch,
    AETHERTeamInterval,
    AETHERTeamIntervalBuffer,
    central_critic_action_values,
    counterfactual_advantage_algebra,
    gate_diagnostics,
    gate_distillation_loss,
    legal_policy_probs,
    local_advantages,
    team_td_target,
)
from CODE.leo_sim.rl.routing_candidates.features import TokenBatch


def _batch(
    *,
    kinds: tuple[int, ...] = (2, 0, 0),
    directions: tuple[int, ...] = (0, 1, 2),
    mandatory: tuple[bool, ...] | None = None,
    ages: tuple[float, ...] | None = None,
    costs: tuple[float, ...] | None = None,
) -> TokenBatch:
    n = len(kinds)
    values = torch.zeros((n, 32), dtype=torch.float32)
    for i, kind in enumerate(kinds):
        if kind == 0:
            values[i, 11] = 1.0
            values[i, 12] = 1.0
            values[i, 19] = 1.0
        elif kind == 2:
            values[i, 1] = 0.1
            values[i, 8] = 0.2
            values[i, 9] = 1.0
        elif kind == 3:
            values[i, 11] = 1.0
            values[i, 18] = 1.0
    return TokenBatch(
        values=values,
        kinds=torch.tensor(kinds, dtype=torch.long),
        mask=torch.ones(n, dtype=torch.bool),
        mandatory=torch.tensor(
            [kind == 2 for kind in kinds] if mandatory is None else mandatory,
            dtype=torch.bool,
        ),
        direction_ids=torch.tensor(directions, dtype=torch.long),
        hops=torch.zeros(n, dtype=torch.long),
        versions=torch.zeros(n, dtype=torch.long),
        ages=torch.tensor(ages or [0.0] * n, dtype=torch.float32),
        costs=torch.tensor(costs or [0.0] * n, dtype=torch.float32),
        valid_remaining=torch.ones(n, dtype=torch.float32),
        token_ids=tuple(f"t{i}" for i in range(n)),
    )


def _legal() -> torch.Tensor:
    return torch.ones((1, len(ACTIONS)), dtype=torch.bool)


def test_action_query_changes_direction_relevant_evidence_response():
    actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="off", relation_bias_bound=16.0,
    ))
    with torch.no_grad():
        actor.action_direction_bias.zero_()
        # The action slots are deliver,N,S,E,W; token direction ids use the
        # same categorical order.
        actor.action_direction_bias[:, 1, 1] = 16.0
        actor.action_direction_bias[:, 2, 2] = 16.0
    batch = _batch(kinds=(2, 0, 0), directions=(0, 1, 2))
    output = actor(batch, _legal())
    assert output.full_attention is not None
    # Mean over heads/latents gives a per-action token response.
    response = output.full_attention.mean(dim=(2, 3))
    assert response[0, 1, 1] > response[0, 2, 1]
    assert response[0, 2, 2] > response[0, 1, 2]
    assert not torch.allclose(
        output.q[0, 1], output.q[0, 2])


def test_hard_gate_preserves_mandatory_and_has_straight_through_gradient():
    torch.manual_seed(0)
    actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="learned", gate_threshold=0.5,
    ))
    # Keep the hard mask closed for optional evidence while retaining a
    # non-degenerate straight-through gate derivative.
    with torch.no_grad():
        actor.gate[-1].bias.fill_(-0.5)
    batch = _batch(
        kinds=(2, 0, 3),
        directions=(0, 1, 0),
        mandatory=(True, False, False),
        costs=(0.0, 1.0, 1.0),
    )
    actor.zero_grad(set_to_none=True)
    output = actor(batch, _legal())
    assert output.gate_mask[0, 0, 0]
    assert not output.gate_mask[0, 0, 1:].any()
    loss = output.u_gated.sum()
    loss.backward()
    gate_grad = actor.gate[-1].weight.grad
    assert gate_grad is not None
    assert torch.isfinite(gate_grad).all()
    assert float(gate_grad.abs().sum()) > 1e-12

    # The explicit off ablation uses all valid evidence and suppresses gate
    # training, while no-control removes only optional control tokens.
    off_actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="off",
    ))
    off = off_actor(batch, _legal())
    assert off.gate_mask.all()
    assert float(gate_distillation_loss(off).detach()) == 0.0
    no_control_actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        control_mode="no_control",
    ))
    no_control = no_control_actor(batch, _legal())
    assert not no_control.gate_mask[0, :, 2].any()
    diagnostics = gate_diagnostics(no_control, token_costs=batch.costs)
    assert set(diagnostics) == {
        "optional_admission", "hard_regret_mean", "soft_regret_mean",
        "top_action_agreement", "mandatory_violation",
        "admitted_optional_slots", "all_optional_slots",
        "admitted_optional_cost", "all_optional_cost",
    }


def test_local_q_externality_and_uncertainty_are_separate_and_signed():
    actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="off", rho_uncertainty=0.5,
    ))
    with torch.no_grad():
        actor.head[-1].bias.copy_(torch.tensor([0.0, -3.0, 0.0]))
    batch = _batch()
    output = actor(batch, _legal())
    assert torch.all(output.externality < 0)
    expected = (output.q + output.externality
                - 0.5 * output.uncertainty)
    assert torch.allclose(output.u_full, expected)
    assert torch.all(output.uncertainty > 0)

    q_only = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="off", lambda_e=0.0,
    ))
    q_output = q_only(batch, _legal())
    assert torch.allclose(q_output.u_full, q_output.q)

    actor.zero_grad(set_to_none=True)
    aux = output.externality[:, 1].sum() + output.logvar[:, 1].sum()
    aux.backward()
    assert actor.head[-1].weight.grad is not None
    assert torch.isfinite(actor.head[-1].weight.grad).all()
    assert float(actor.head[-1].weight.grad.abs().sum()) > 0.0
    legal = torch.tensor([[True, False, True, False, False]])
    scores = torch.tensor([[1.0, 100.0, 2.0, 100.0, 100.0]])
    probs = legal_policy_probs(scores, legal)
    assert probs[0, 0] > 0 and probs[0, 2] > 0
    assert torch.all(probs[~legal] == 0)


def test_central_critic_consumes_action_context_and_runs_real_update():
    critic = AETHERCentralCritic(
        state_dim=4, hidden_dim=12, action_context_dim=3)
    state = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    onehot = torch.eye(len(ACTIONS)).unsqueeze(0).expand(2, -1, -1)
    context = torch.tensor([
        [[0.0, 0.0, 0.0]] * len(ACTIONS),
        [[1.0, 2.0, 3.0]] * len(ACTIONS),
    ])
    values = central_critic_action_values(
        critic, state, torch.ones(2, len(ACTIONS), dtype=torch.bool),
        action_context=context)
    assert values.shape == (2, len(ACTIONS))
    assert not torch.allclose(values[0], values[1])

    target = torch.tensor([1.0, -1.0])
    selected = onehot[:, 1, :]
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)
    before = next(critic.parameters()).detach().clone()
    optimizer.zero_grad(set_to_none=True)
    prediction = critic(state, selected, action_context=context[:, 1, :])
    loss = torch.nn.functional.mse_loss(prediction, target)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, next(critic.parameters()).detach())
    with pytest.raises(ValueError, match="one selected action"):
        critic(state, torch.zeros_like(selected),
               action_context=context[:, 1, :])


def test_counterfactual_algebra_and_constant_shift_invariance():
    team = torch.tensor([[2.0, 3.0], [10.0, 10.5]])
    local = torch.tensor([[1.0, 1.0], [4.0, 5.0]])
    legal = torch.ones_like(team, dtype=torch.bool)
    probs = torch.tensor([[0.4, 0.6], [0.25, 0.75]])
    result = counterfactual_advantage_algebra(team, local, legal, probs)
    expected_team = team - (team * probs).sum(-1, keepdim=True)
    expected_local = local - (local * probs).sum(-1, keepdim=True)
    assert torch.allclose(result.team_advantage, expected_team)
    assert torch.allclose(result.self_advantage, expected_local)
    assert torch.allclose(result.externality_target,
                          expected_team - expected_local)
    shifted = counterfactual_advantage_algebra(
        team + 7.0, local + 7.0, legal, probs)
    assert torch.allclose(result.externality_target,
                          shifted.externality_target)
    # Contract A13 hand example: pi=(.25,.75), C=(4,0), Q=(1,1).
    exact_team = torch.tensor([[4.0, 0.0, 99.0, 99.0, 99.0]])
    exact_local = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]])
    exact_legal = torch.tensor([[True, True, False, False, False]])
    exact_probs = torch.tensor([[0.25, 0.75, 0.0, 0.0, 0.0]])
    exact = counterfactual_advantage_algebra(
        exact_team, exact_local, exact_legal, exact_probs)
    assert torch.allclose(exact.team_advantage[0, :2],
                          torch.tensor([3.0, -1.0]))
    assert torch.allclose(exact.self_advantage[0, :2],
                          torch.tensor([0.0, 0.0]))
    assert torch.allclose(exact.externality_target[0, :2],
                          torch.tensor([3.0, -1.0]))
    assert local_advantages(local, legal, probs).shape == local.shape


def test_team_interval_budget_and_td_interface_are_explicit():
    interval = AETHERTeamInterval(
        run_id="run", rollout_id=1, event_seq=4, decision_id=4, pid=7,
        cohort_id="cohort", state=(0.1, 0.2), next_state=(0.2, 0.3),
        action_index=1, behavior_probs=(0.2, 0.2, 0.2, 0.2, 0.2),
        team_reward=-0.4, done_global=False,
    )
    interval.validate()
    buffer = AETHERTeamIntervalBuffer()
    buffer.add(interval)
    with pytest.raises(ValueError, match="duplicate"):
        buffer.add(interval)
    second = AETHERTeamInterval(
        run_id="run", rollout_id=1, event_seq=5, decision_id=5, pid=9,
        cohort_id="cohort", state=(0.2, 0.3), next_state=(0.3, 0.4),
        action_index=2, behavior_probs=(0.2, 0.2, 0.2, 0.2, 0.2),
        team_reward=-0.1, done_global=True,
    )
    buffer.add(second)
    with pytest.raises(ValueError, match="terminal reward"):
        buffer.add(AETHERTeamInterval(
            run_id="run", rollout_id=1, event_seq=6, decision_id=6, pid=10,
            cohort_id="cohort", state=(0.3, 0.4), next_state=(0.3, 0.4),
            action_index=0, behavior_probs=(0.2, 0.2, 0.2, 0.2, 0.2),
            team_reward=0.0, done_global=True,
        ))
    budget = AETHERGlobalBudget(
        max_train_steps=10, max_transitions=100, max_episodes=2,
        max_wall_s=60.0)
    budget.validate()
    assert not budget.exhausted(train_steps=9)
    assert budget.exhausted(train_steps=10)
    reward = torch.tensor([-1.0, -2.0])
    next_values = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0],
                                [5.0, 4.0, 3.0, 2.0, 1.0]])
    target = team_td_target(
        reward, next_values, torch.ones_like(next_values, dtype=torch.bool),
        torch.ones_like(next_values) / len(ACTIONS),
        torch.tensor([False, True]), gamma=0.5)
    assert torch.allclose(target[0], torch.tensor(0.5))
    assert torch.allclose(target[1], torch.tensor(-2.0))
    batch = AETHERTeamBatch(
        global_state=torch.zeros(2, 2), next_global_state=torch.zeros(2, 2),
        action_onehot=torch.eye(5)[:2], behavior_probs=torch.ones(2, 5) / 5,
        team_reward=reward, done_global=torch.tensor([False, True]),
        legal_mask=torch.ones(2, 5, dtype=torch.bool),
        next_legal_mask=torch.ones(2, 5, dtype=torch.bool),
        next_policy_probs=torch.ones(2, 5) / 5)
    batch.validate()


def test_token_permutation_is_equivariant_for_action_evidence_and_gate():
    actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="off", relation_bias_bound=16.0,
    ))
    base = _batch(
        kinds=(2, 0, 3, 0), directions=(0, 1, 0, 2),
        mandatory=(True, False, False, False),
        ages=(0.0, 0.1, 0.2, 0.3), costs=(0.0, 1.0, 1.0, 1.0))
    perm = torch.tensor([2, 0, 3, 1])
    permuted = TokenBatch(
        values=base.values[perm], kinds=base.kinds[perm],
        mask=base.mask[perm], mandatory=base.mandatory[perm],
        direction_ids=base.direction_ids[perm], hops=base.hops[perm],
        versions=base.versions[perm], ages=base.ages[perm],
        costs=base.costs[perm], valid_remaining=base.valid_remaining[perm],
        token_ids=tuple(base.token_ids[i] for i in perm.tolist()))
    out = actor(base, _legal())
    out_permuted = actor(permuted, _legal())
    assert torch.allclose(out.q, out_permuted.q, atol=1e-6)
    assert torch.allclose(out.externality, out_permuted.externality, atol=1e-6)
    assert torch.allclose(out.logvar, out_permuted.logvar, atol=1e-6)
    assert torch.allclose(out.gate_mask[:, :, perm], out_permuted.gate_mask)


def test_random_gate_matches_learned_admission_count_and_gate_loss_updates():
    learned_cfg = AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="learned", gate_threshold=0.5)
    learned = AETHERActor(learned_cfg)
    random_actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2,
        gate_mode="random", gate_threshold=0.5))
    random_actor.load_state_dict(learned.state_dict())
    batch = _batch(kinds=(2, 0, 0, 3), directions=(0, 1, 2, 0),
                   mandatory=(True, False, False, False))
    learned_out = learned(batch, _legal())
    random_out = random_actor(batch, _legal())
    optional = batch.mask.unsqueeze(0).unsqueeze(0) & ~batch.mandatory.unsqueeze(0).unsqueeze(0)
    learned_count = int((learned_out.gate_mask & optional).sum())
    random_count = int((random_out.gate_mask & optional).sum())
    assert learned_count == random_count

    learned.zero_grad(set_to_none=True)
    loss = gate_distillation_loss(learned_out, token_costs=batch.costs)
    assert torch.isfinite(loss)
    loss.backward()
    assert learned.gate[-1].weight.grad is not None
    assert float(learned.gate[-1].weight.grad.abs().sum()) > 0.0


def test_online_policy_has_no_central_critic_or_privileged_deployment_state():
    actor = AETHERActor(AETHERConfig(
        hidden_dim=8, latent_tokens=2, max_tokens=4, n_heads=2))
    policy = AETHERPolicy(actor=actor, deterministic=True)
    assert not hasattr(policy, "central_critic")
    deployed = policy.deployment_state_dict()
    assert "actor" in deployed
    assert "central_critic" not in deployed
    assert "critic" not in deployed
