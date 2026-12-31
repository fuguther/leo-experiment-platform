"""Independent sparse-load and gradient checks for the training-only loss."""
from dataclasses import replace
import math

import pytest
import torch

from leo_fast.corridor_models import CouplingContext, Transition, transition
from leo_fast.diff_ctde import DiffCTDEConfig, compute_anchored_congestion_loss
from leo_fast.tests.test_corridor_actor_batch import _local


def _fixture():
    x = _local((0, 2))  # Different ingresses sharing one physical edge.
    x.flow_x[:, 0] = torch.tensor([.75, .5])
    x.valid[:] = torch.tensor([[True, True, False], [True, False, False]])
    x.path_x[0, 1, 2] = .25
    x.path_x[~x.valid] = torch.nan
    ctx = CouplingContext(torch.zeros_like(x.valid), x.keep_slot, torch.tensor([False, False]),
                          torch.tensor([False, True]), 0.)
    p = torch.tensor([[.6, .4, torch.nan], [1., torch.nan, torch.nan]],
                     dtype=torch.double, requires_grad=True)
    q = torch.tensor([[.2, .8, torch.nan], [1., torch.nan, torch.nan]],
                     dtype=torch.double, requires_grad=True)
    tr = Transition(q, p, p.log(), torch.zeros(2))
    graph = dict(inc_flow=torch.tensor([0, 1, 0, 0]), inc_slot=torch.tensor([0, 0, 1, 2]),
                 inc_edge=torch.tensor([0, 0, 1, 0]), edge_cap=torch.tensor([1., 0.]),
                 edge_ovf=torch.tensor([.5, 0.]))
    return x, ctx, tr, graph


@pytest.mark.parametrize("mode", ["blend50", "phys_locked"])
def test_analytical_cost_and_gradients(mode):
    x, ctx, tr, graph = _fixture()
    cfg = DiffCTDEConfig(load_mode=mode, cap_margin=.75)
    loss = compute_anchored_congestion_loss(x, ctx, tr, config=cfg, **graph)
    stay = .4 if mode == "blend50" else .2
    # A locked half-capacity flow contributes background traffic on edge 0.
    slack = [.75*stay + .5 - .75, .75*(1-stay)]
    excess = [math.log1p(math.exp(20*s))/20 for s in slack]
    potential = (1.5*excess[0]**1.5 + excess[1]**1.5 + 3*slack[1]) / 1.25
    assert loss.item() == pytest.approx(potential + .05*.25*(1-stay)/2 + .08*.4, abs=1e-12)
    loss.backward()
    prices = [1.5*math.sqrt(e)/(1 + math.exp(-20*s)) for e, s in zip(excess, slack)]
    g0, g1 = 1.5*prices[0]/1.25, (prices[1]+3)/1.25
    grad = torch.tensor([[.75*g0, .75*g1+.05*.25/2, 0.], [.5*g0, 0., 0.]], dtype=torch.double)
    if mode == "blend50":
        gp, gq = grad/2, grad/2
    else:
        gp, gq = torch.zeros_like(grad), grad.clone()
        gq[1] = 0.
    gp[0, 0] -= .08
    torch.testing.assert_close(tr.probs.grad, gp, atol=1e-12, rtol=0)
    torch.testing.assert_close(tr.q.grad, gq, atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["blend50", "phys_locked"])
def test_conditional_logits_gradcheck(mode):
    x, ctx, _, graph = _fixture()
    ctx = replace(ctx, prev_p=torch.tensor([[.8, .2, 0.], [1., 0., 0.]], dtype=torch.double))
    cfg = DiffCTDEConfig(load_mode=mode)

    def objective(logits):
        tr = transition(logits, x.valid, ctx)
        return compute_anchored_congestion_loss(x, ctx, tr, config=cfg, **graph)

    logits = torch.zeros((2, 3), dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(objective, (logits,))


def test_reset_missing_or_invalid_keep_and_zero_hop():
    x, ctx, tr, graph = _fixture()
    empty = {key: value[:0] for key, value in graph.items()}
    cfg = DiffCTDEConfig(w_prop=0.)
    for keep, reset in ((0, True), (-1, False), (2, False)):
        x.keep_slot[0] = keep
        ctx.reset[0] = reset
        loss = compute_anchored_congestion_loss(x, ctx, tr, config=cfg, **empty)
        assert loss.item() == 0
        assert all(not g.count_nonzero() for g in torch.autograd.grad(loss, (tr.probs, tr.q)))


def test_bad_input_and_nonfinite_backward():
    x, ctx, tr, graph = _fixture()
    with pytest.raises(ValueError, match="load_mode"):
        DiffCTDEConfig(load_mode="other")
    with pytest.raises(ValueError, match="incidence"):
        compute_anchored_congestion_loss(x, ctx, tr, **dict(graph, inc_edge=-graph["inc_edge"]))
    with pytest.raises(ValueError, match="capacity"):
        compute_anchored_congestion_loss(x, ctx, tr, **dict(graph, edge_cap=-graph["edge_cap"]))
    with pytest.raises(FloatingPointError, match="loss"):
        compute_anchored_congestion_loss(x, ctx, replace(tr, q=tr.q*torch.nan), **graph)
    loss = compute_anchored_congestion_loss(x, ctx, tr, **graph)
    with pytest.raises(FloatingPointError, match="gradient"):
        loss.backward(torch.tensor(float("inf")))
