"""Conditional likelihood, physical alignment and PPO replay on CPU."""
from dataclasses import replace

import numpy as np
import pytest
import torch

import _leo_core
from leo_fast.corridor_fluid_env import create_fluid_simulation
from leo_fast.corridor_mappo import CorridorMAPPOConfig, CorridorMAPPOTrainer
from leo_fast.corridor_models import CouplingContext, LocalBatch, transition
from leo_fast.corridor_rollout import CoupledPolicy, keyed_uniform, run_corridor_episode
from leo_fast.tests.test_corridor_actor_batch import _local, _ring_learned_cfg, _v2_actor


def _ctx(p, old, eps=.02):
    flags = torch.zeros(len(p), dtype=torch.bool)
    return CouplingContext(p, torch.tensor(old), flags, flags, eps)


def test_marginal_tv():
    p = torch.tensor([.2, .4, .4], dtype=torch.double)
    q = torch.tensor([.1, .4, .5], dtype=torch.double)
    valid = torch.ones((3, 3), dtype=torch.bool)
    for eps, expected in [(0., .1), (.02, .1104)]:
        ctx = _ctx(p.expand(3, 3), [0, 1, 2], eps)
        t = transition(q.log().expand(3, 3), valid, ctx).probs
        torch.testing.assert_close(p @ t, q, atol=1e-12, rtol=0)
        torch.testing.assert_close(t.sum(1), torch.ones_like(p), atol=1e-12, rtol=0)
        assert abs(1 - p @ t.diag() - expected) < 1e-12
    with pytest.raises(ValueError):
        transition(torch.tensor([[0., -1000., 0.]]), valid[:1], _ctx(p[None], [0]))
    with pytest.raises(ValueError):
        transition(q[None], valid[:1], replace(_ctx(p[None], [0]), locked=torch.tensor([True])))
    identity = transition(p.log().expand(3, 3), valid, replace(ctx, eps=0.)).probs
    torch.testing.assert_close(identity, torch.eye(3, dtype=torch.double), atol=1e-12, rtol=0)


def test_history_alignment(monkeypatch):
    actor = _v2_actor()
    policy = CoupledPolicy(actor, salt=2**64-1, eps=.02)
    logits = torch.tensor([[.2, .4, .4]], dtype=torch.double).log()
    monkeypatch.setattr(actor, "proposal_logits", lambda x: logits)
    x = _local((0,))
    first = policy.propose(x)
    assert first.context.reset.item()
    np.testing.assert_array_equal(first.context.prev_p, [[1, 0, 0]])
    with pytest.raises(ValueError):
        policy.commit(first, np.array([3]))
    assert not policy.history
    policy.commit(first, np.array([0]))
    saved = policy.snapshot()
    key = first.keys[0]
    before = saved.history[key].desired.tobytes()
    for epoch in (2, 3, 4):
        lock = replace(x, valid=torch.tensor([[True, False, False]]), reason=torch.tensor([1]),
                       epoch=epoch)
        step = policy.propose(lock)
        assert step.probs[0, 0] == 1 and step.selected_logp[0] == 0
        policy.commit(step, step.actions)
        assert policy.history[key].desired.tobytes() == before
    perm = replace(x, epoch=5, candidate_path_hashes=x.candidate_path_hashes[:, [1, 2, 0]],
                   keep_slot=torch.tensor([2]))
    step = policy.propose(perm)
    np.testing.assert_allclose(step.context.prev_p, [[.4, .4, .2]], atol=1e-12, rtol=0)
    assert step.previous == [(0, 1, 0)]
    perm.candidate_path_hashes[0, 1] = 8
    step = policy.propose(perm)
    np.testing.assert_allclose(step.context.prev_p, [[2/3, 0, 1/3]], atol=1e-12, rtol=0)
    assert not step.context.reset.item()
    assert not policy.propose(replace(perm, epoch=100)).context.reset.item()
    for changed in (replace(x, keep_slot=torch.tensor([1])),
                    replace(x, reason=torch.tensor([8])),
                    replace(x, episode_generation=torch.tensor([2])),
                    replace(x, candidate_path_hashes=torch.tensor([[4, 5, 6]])),
                    replace(x, valid=torch.tensor([[False, True, True]]), reason=torch.tensor([4]))):
        step = policy.propose(changed)
        assert step.context.reset.item()
        np.testing.assert_allclose(step.probs, step.q, atol=1e-12, rtol=0)
    fallback = replace(x, reason=torch.tensor([6]), valid=torch.tensor([[True, False, False]]))
    step = policy.propose(fallback)
    assert step.actions.item() == 0
    policy.commit(step, step.actions)
    assert not policy.history
    policy.restore(saved)
    assert not policy.propose(replace(x, reason=torch.tensor([16]))).context.reset.item()
    policy.reset()
    for _ in range(3):
        policy.commit(policy.propose(lock), np.array([0]))
    assert policy.propose(x).context.reset.item()
    monkeypatch.undo()
    # A slot permutation must preserve the physical draw, including hash 0 and the top bit.
    policy.reset()
    swapped = replace(x, candidate_path_hashes=x.candidate_path_hashes[:, [1, 2, 0]],
                      keep_slot=torch.tensor([2]))
    for epoch in range(16):
        a = policy.propose(replace(x, epoch=epoch))
        b = policy.propose(replace(swapped, epoch=epoch))
        assert x.candidate_path_hashes[0, a.actions.item()] == swapped.candidate_path_hashes[0, b.actions.item()]


def _scalar(q, ctx, i):
    p = ctx.prev_p[i].numpy()
    a = ctx.old_slot[i].item()
    if ctx.locked[i]:
        return np.eye(len(q))[a]
    if ctx.reset[i] or p[a] == 0:
        return q
    r = min(1., q[a] / p[a])
    h = np.maximum(0., q - p)
    d = h / h.sum() if h.sum() else np.zeros_like(h)
    t = r * np.eye(len(q))[a] + (1-r) * d
    eps = ctx.eps[i].item()
    return (1-eps) * t + eps * q


def test_behavior_reconstruction():
    salt = 2**64-2
    keys = np.array([[2**32-1, 0, 17, 99], [3, 1, 4, 1]], dtype=np.uint32)
    for epoch in range(64):
        expected = [keyed_uniform(salt, tuple(row), epoch) for row in keys]
        np.testing.assert_array_equal(_leo_core.corridor_keyed_uniform(salt, keys, epoch), expected)
    cfg = _ring_learned_cfg(duration_s=.6)
    cfg["corridor"].update(actor_v2=True, fluid_failure_ads=True)
    cells = [dict(lat_deg=0., lon_deg=lon) for lon in (0., 180.)]
    trace = [dict(emit_time_s=.01+.02*i, src_cell=0, dst_cell=1, bits=12000, flow_id=j)
             for i in range(23) for j in range(1 + (i >= 9))]
    trainer = CorridorMAPPOTrainer(CorridorMAPPOConfig(
        actor_v2=True, coupled=True, local_resource=True, use_causal_prior=True,
        hidden_dim=16, ppo_epochs=1, minibatch_epochs=32))
    actor = trainer.actor
    with torch.no_grad():
        actor.score_head[-1].weight.normal_(std=.05)
        actor.out.weight.normal_(std=.05)
    policy = trainer.rollout_policy(salt=salt)
    result = run_corridor_episode(create_fluid_simulation(cfg, cells, trace), policy,
                                  record_trajectory=True, include_critic=True)
    steps = [s for s in result["trajectory"] if not s["done"] and len(s["valid"])]
    assert any(s["locked"].any() and not s["locked"].all() for s in steps)
    assert len(steps) == result["timing"]["actor_forward_calls"]
    records = trainer.prepare_episode_records(result["trajectory"], result["summary"], warmup_s=0.)
    missing = [dict(s) for s in result["trajectory"]]
    del missing[0]["behavior_probs"]
    with pytest.raises(ValueError):
        trainer.prepare_episode_records(missing, result["summary"], allow_reconstruct_behavior=True)
    np.random.default_rng(41).shuffle(steps)
    x = LocalBatch.collate([LocalBatch.from_batch(s) for s in steps])
    ctx = CouplingContext.collate([CouplingContext.from_record(s) for s in steps])
    cat = lambda name: torch.from_numpy(np.concatenate([s[name] for s in steps]))
    t = actor.transition(x, ctx)
    lp, ent, probs = actor.evaluate_transition(x, ctx, cat("actions"))
    old = cat("behavior_log_probs")
    assert torch.equal(old.isneginf(), t.log_probs.isneginf())
    for new, saved in [(probs, cat("behavior_probs")), (lp, cat("log_probs")),
                       (ent, cat("entropies")), (t.log_probs, old)]:
        torch.testing.assert_close(new, saved, atol=1e-12, rtol=0)
    torch.testing.assert_close((lp-cat("log_probs")).exp(), torch.ones_like(lp), atol=1e-12, rtol=0)
    assert abs((probs * (old - t.log_probs).nan_to_num()).sum().item()) < 1e-12
    stats = trainer.update(records)
    assert stats["kl_flow"] < 1e-12 and trainer.actor_updates == 1
    with torch.no_grad():
        actor.prior_weights[5] += .13
        changed = actor.transition(x, ctx)
    for i, q in enumerate(changed.q.numpy()):
        np.testing.assert_allclose(changed.probs[i], _scalar(q, ctx, i), atol=1e-10, rtol=0)
    policy.reset()
    batch = LocalBatch.from_batch(steps[0])
    np.testing.assert_array_equal(policy.propose(batch).actions, policy.propose(batch).actions)


def test_gradient():
    p = torch.tensor([[.5, .2, .3]], dtype=torch.double, requires_grad=True)
    z = torch.tensor([[.1, .45, .45]], dtype=torch.double).log().requires_grad_()
    valid = torch.ones_like(z, dtype=torch.bool)
    ctx = _ctx(p, [0])
    def fn(t):
        tr = transition(t, valid, ctx)
        return tr.probs, tr.log_probs, tr.entropy
    assert torch.autograd.gradcheck(fn, (z,), eps=1e-6, atol=1e-5, rtol=1e-4)
    fn(z)[1].sum().backward()
    assert p.grad is None and z.grad.isfinite().all()
    lock = replace(ctx, locked=torch.tensor([True]))
    t = transition(z, torch.tensor([[True, False, False]]), lock)
    grad, = torch.autograd.grad(t.entropy.sum()+t.log_probs[0, 0], z)
    assert torch.equal(grad, torch.zeros_like(z))
    equal = replace(ctx, prev_p=z.detach().softmax(1), eps=0.)
    t = transition(z, valid, equal)
    grad, = torch.autograd.grad(t.entropy.sum()+t.log_probs[0, 0], z)
    assert grad.isfinite().all() and (grad == 0).all()
    # Separate recomputed-history ablation. Derivative includes dpa, unlike rollout.
    def recomputed(v):
        prev = v.softmax(1)
        q = z.detach().softmax(1)
        h = (q-prev).relu()
        r = q[:, :1] / prev[:, :1]
        return (1-r) * h[:, 1:2] / h.sum(1, keepdim=True)
    v = p.detach().log().requires_grad_()
    assert torch.autograd.gradcheck(recomputed, (v,), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert torch.autograd.grad(recomputed(v).sum(), v)[0].abs().max() > 0
