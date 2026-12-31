"""Differentiable Scenario B reductions for a fixed replay, without a trainer."""

import math
from typing import NamedTuple

import torch

from .reference_types import indices, nonnegative


def _vectors(*args):
    x = args[0]
    if (
        x.ndim != 1
        or not len(x)
        or any(
            a.shape != x.shape
            or a.device.type != "cpu"
            or not a.is_floating_point()
            or not torch.isfinite(a).all()
            for a in args
        )
    ):
        raise ValueError("expected matching finite nonempty CPU vectors")


def physical_gae(rewards, values, durations, bootstrap, beta=0.01, eta=0.05, lam=0.95):
    _vectors(rewards, values, durations)
    if not math.isfinite(bootstrap) or not 0 <= lam <= 1 or not 0 < beta < math.inf:
        raise ValueError("invalid GAE parameters")
    dt = durations.clamp_min(0.0)
    discount = (-beta * dt).exp()
    if eta is None:
        trace = discount * lam
    else:
        nonnegative(eta)
        trace = (-(beta + eta) * dt).exp()
    nxt = torch.cat([values[1:], values.new_full((1,), float(bootstrap))])
    delta = rewards + discount * nxt - values
    acc = values.new_zeros(())
    result = []
    for error, factor in zip(delta.flip(0), trace.flip(0)):
        acc = error + factor * acc
        result.append(acc)
    adv = torch.stack(result).flip(0)
    return adv, values + adv


def normalize(*rollouts):
    if not rollouts:
        raise ValueError("no rollouts")
    for rollout in rollouts:
        _vectors(rollout)
    a = torch.cat([v.detach() for v in rollouts])
    std = a.std(unbiased=False)
    return (a - a.mean()) / (std + 1e-8) if std > 1e-8 else a


class Weights(NamedTuple):
    ranges: tuple
    scaled: torch.Tensor
    samples: torch.Tensor


def event_weights(advantages, counts):
    """Counts exclude forced choices but retain zero-action events."""
    _vectors(advantages)
    indices(*counts)
    if len(counts) != len(advantages):
        raise ValueError("one trainable count per event")
    ranges = []
    end = 0
    for n in counts:
        ranges.append((end, end + n))
        end += n
    multiplicity = torch.tensor(counts, dtype=torch.long, device="cpu")
    scale = end / max(1, sum(n > 0 for n in counts)) if end else 1.0
    scaled = advantages.detach() * (scale / multiplicity.to(advantages).clamp_min(1))
    return Weights(tuple(ranges), scaled, scaled.repeat_interleave(multiplicity))


class Surrogate(NamedTuple):
    loss: torch.Tensor
    ratio: torch.Tensor
    terms: torch.Tensor
    denominator: float


def surrogate(new, old, entropy, advantages, *, events, active, clip=0.2, coefficient=0.0004):
    _vectors(new, old, entropy, advantages)
    indices(events, active)
    nonnegative(coefficient)
    if not events or active < len(new) or not 0 <= clip < 1:
        raise ValueError("invalid PPO batch")
    ratio = (new - old.detach()).exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("nonfinite likelihood ratio")
    a = advantages.detach()
    terms = torch.minimum(a * ratio, a * ratio.clamp(1 - clip, 1 + clip))
    denom = events * (len(new) / active)
    return Surrogate((-terms.sum() - coefficient * entropy.sum()) / denom, ratio, terms, denom)


def critic_loss(values, targets):
    _vectors(values, targets)
    return 0.5 * (values - targets.detach()).square().mean()
