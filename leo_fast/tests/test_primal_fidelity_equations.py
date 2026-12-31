"""Independent formula and gradient checks. No source checkout needed."""
import math

import pytest
import torch
from torch import nn

from leo_fast.primal_fidelity import (
    CORRECTED, UPSTREAM, ActionQueue, FidelityConfig, NATIVE_TO_PRIMAL_ACTION,
    PRIMAL_TO_NATIVE_ACTION, access_delay_ms, initial_distance, progress, reward_cost, target_cost,
)
from leo_fast.primal_fidelity_trainer import actor_loss, quantile_huber_loss
from leo_fast.primal_networks import DiscretePolicy, IQN, TwinCritic


def test_progress_and_units():
    assert initial_distance((30, 30), (30, 30)) == 1e-6
    assert initial_distance((0, 0), (90, 0)) == pytest.approx(90)
    assert initial_distance((0, 60), (180, 60)) == pytest.approx(60)
    shortest = 100
    for distance, expected in [(70, .3), (110, 0), (70, 0), (60, .1)]:
        current, gain, shortest = progress(100, shortest, distance)
        assert current == distance / 100
        assert gain == expected
    assert access_delay_ms(299.792, .064, 1) == 1.064
    assert access_delay_ms(299.792, .064, 0) == 1


@pytest.mark.parametrize("goal,gain,elapsed,wait,expected", [
    (0, 0, 10, 0, -.1), (0, .2, 10, 0, .1), (1, .1, 20, 5, 1.014),
    (-1, .9, 20, 0, -1), (-1, .9, 20, 10, -1), (0, .05, 15, 20, .1),
    (0, .05, 15, 10, 0),
])
def test_settlement(goal, gain, elapsed, wait, expected):
    actual = reward_cost(reached_goal=goal, progress_gain=gain, current_progress=.5,
                         action_delay_ms=elapsed, queue_ms=wait, size_mbit=.064, ttl=10)
    assert actual == pytest.approx((expected, wait / 100), abs=1e-12, rel=0)


def test_wait_accounting():
    upstream = ActionQueue()
    assert upstream == ActionQueue(0, 0)
    upstream.upstream_send(10)
    assert upstream == ActionQueue(10, 0)  # interrupted before transmit end
    upstream.upstream_transmit_end(10)
    assert upstream == ActionQueue(20, 10)
    corrected = ActionQueue()
    corrected.corrected_isl_wait(.004)
    corrected.corrected_isl_wait(.006)
    assert corrected == ActionQueue(10, 10)


def test_budget_and_entropy():
    assert target_cost(64) == pytest.approx(.04466869854766394, abs=1e-15, rel=0)
    assert target_cost(64, 1.) == .1
    assert target_cost(1) == .1
    assert FidelityConfig().target_entropy == pytest.approx(.06698765724152844, abs=1e-15, rel=0)
    with pytest.raises(ValueError):
        target_cost(0)
    with pytest.raises(ValueError):
        FidelityConfig(device="cuda")


def test_permutation_excludes_delivery():
    assert PRIMAL_TO_NATIVE_ACTION == (1, 3, 2, 4)
    assert NATIVE_TO_PRIMAL_ACTION[0] is None
    assert tuple(NATIVE_TO_PRIMAL_ACTION[i] for i in PRIMAL_TO_NATIVE_ACTION) == tuple(range(4))


@pytest.mark.parametrize("profile", [CORRECTED, UPSTREAM])
def test_mask_distributions(profile):
    actor = DiscretePolicy(profile).double()
    with torch.no_grad():
        actor.output_head.bias.copy_(torch.tensor([-2., -3., 5., 6.]))
    state = torch.zeros(1, 94, dtype=torch.double)
    mask = torch.tensor([[True, True, False, False]])
    pi, log_pi = actor.distribution(state, mask)
    if profile == UPSTREAM:
        assert pi[0, 2:].sum().item() == pytest.approx(.9152805548106103, abs=1e-12, rel=0)
        assert actor.distribution(state, mask & False)[0].tolist() == [[.25]*4]
    else:
        assert torch.isneginf(actor(state, mask)[0, 2:]).all()
        assert pi[0, 2:].tolist() == log_pi[0, 2:].tolist() == [0., 0.]
        (pi * log_pi).sum().backward()
        assert torch.isfinite(actor.output_head.bias.grad).all()
        with pytest.raises(ValueError, match="empty"):
            actor(state, mask & False)


def test_huber_all_pairs_and_gradient():
    pred = torch.tensor([[[0.], [2.]]], requires_grad=True)
    target = torch.tensor([[[-1.], [.5], [3.]]])
    taus = torch.tensor([[[.25], [.75]]])
    loss = quantile_huber_loss(pred, target, taus)
    # Residuals [-1, .5, 3] and [-3, -1.5, 1].
    expected = (.75*.5 + .25*.125 + .25*2.5 + .25*2.5 + .25*1 + .75*.5)/6
    assert loss.item() == pytest.approx(expected, abs=1e-7, rel=0)
    loss.backward()
    torch.testing.assert_close(pred.grad.flatten(), torch.tensor([.375/6, -.25/6]), atol=1e-7, rtol=0)


def test_actor_gradients_stop_at_policy():
    logits = torch.zeros(1, 4, dtype=torch.double, requires_grad=True)
    reward = torch.tensor([[1., 2., 3., 4.]], requires_grad=True)
    cost = torch.tensor([[2., 0., 2., 0.]], requires_grad=True)
    alpha, lam = torch.tensor(.25, requires_grad=True), torch.tensor(.5, requires_grad=True)
    loss = actor_loss(logits.softmax(-1), logits.log_softmax(-1), reward, cost, alpha, lam)
    assert loss.item() == pytest.approx(-.25*math.log(4) - 2, abs=1e-12, rel=0)
    loss.backward()
    assert all(t.grad is None for t in (reward, cost, alpha, lam))
    torch.testing.assert_close(logits.grad, torch.tensor([[.5, 0., 0., -.5]], dtype=torch.double))


def test_layer_shapes_initialization_and_iqn_fusion():
    actor, twin, iqn = DiscretePolicy(), TwinCritic(), IQN()
    for net in (actor, twin.q1, twin.q2, iqn.state_net):
        assert sum(isinstance(m, nn.LayerNorm) for m in net.modules()) == 2
        for layer in net.modules():
            if isinstance(layer, nn.Linear):
                assert torch.count_nonzero(layer.bias) == 0
                w = layer.weight.detach()
                if w.size(0) > w.size(1):
                    w = w.T
                torch.testing.assert_close(w @ w.T, torch.eye(len(w)), atol=2e-6, rtol=0)
    assert sum(p.numel() for p in actor.parameters()) == 315396
    assert torch.count_nonzero(iqn.value_net[0].bias)
    x = torch.linspace(-1, 1, 188).view(2, 94)
    taus = torch.linspace(0, 1, 128).view(2, 64)
    embedding = torch.cos(taus.unsqueeze(-1) * (torch.arange(1, 65).float() * math.pi))
    features = iqn.state_net(x).relu().unsqueeze(1) * iqn.quantile_net(embedding)
    assert features.shape == (2, 64, 256)
    torch.testing.assert_close(iqn(x, taus), iqn.value_net(features), atol=0, rtol=0)


def test_iqn_sparse_weight_golden():
    """A fixed cosine tape distinguishes multiplicative fusion and both ReLUs."""
    net = IQN()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.state_net.net[-1].bias[:3] = torch.tensor([2., -5., 3.])
        net.quantile_net[0].weight[:3, :3] = torch.eye(3)
        net.value_net[0].weight[:3, :3] = torch.eye(3)
        net.value_net[2].weight[:3, :3] = torch.eye(3)
        net.value_net[2].bias[3] = -.25
    x = torch.zeros(1, 94)
    taus = torch.tensor([[0., 1/3, 2/3, 1.]])
    expected = torch.tensor([[[2., 0., 3., -.25], [1., 0., 0., -.25],
                              [0., 0., 3., -.25], [0., 0., 0., -.25]]])
    torch.testing.assert_close(net(x, taus), expected, rtol=0, atol=5e-7)
