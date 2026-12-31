"""Training-only differentiable congestion cost on a sparse physical edge graph."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch.nn import functional as F

from .corridor_models import CouplingContext, LocalBatch, Transition


@dataclass(frozen=True)
class DiffCTDEConfig:
    load_mode: Literal["blend50", "phys_locked"] = "blend50"
    cap_margin: float = .88
    excess_power: float = 1.5
    w_ovf_boost: float = 1.
    w_prop: float = .05
    w_switch: float = .08

    def __post_init__(self) -> None:
        if self.load_mode not in ("blend50", "phys_locked"):
            raise ValueError("invalid load_mode")
        if not (0 < self.cap_margin <= 1 and 1 <= self.excess_power < math.inf):
            raise ValueError("invalid capacity margin or excess power")
        if not all(0 <= w < math.inf for w in (self.w_ovf_boost, self.w_prop, self.w_switch)):
            raise ValueError("expected nonnegative finite loss weights")


def _check_gradient(grad: torch.Tensor | None) -> None:
    if grad is not None and not torch.isfinite(grad).all():
        raise FloatingPointError("nonfinite Diff-CTDE probability gradient")


def compute_anchored_congestion_loss(
    batch: LocalBatch,
    ctx: CouplingContext,
    tr: Transition,
    *,
    inc_flow: torch.Tensor,
    inc_slot: torch.Tensor,
    inc_edge: torch.Tensor,
    edge_cap: torch.Tensor,
    edge_ovf: torch.Tensor | None = None,
    config: DiffCTDEConfig = DiffCTDEConfig(),
) -> torch.Tensor:
    """Return a scalar cost anchored to observed wire rates and edge service.

    Supply the critic's physical incidence triples (disjoint edge IDs across
    decisions), capacity divided by nominal bps and optional overflow fraction
    from the last completed window. No critic tensors enter the actor.
    """
    valid = batch.valid
    n, m = valid.shape
    if tr.probs.shape != valid.shape or tr.q.shape != valid.shape or not m:
        raise ValueError("expected probabilities and mask of shape [F, M]")
    if ctx.locked.shape != (n,) or ctx.reset.shape != (n,) or batch.keep_slot.shape != (n,):
        raise ValueError("expected one lock, reset and keep slot per flow")
    if edge_cap.ndim != 1 or (edge_ovf is not None and edge_ovf.shape != edge_cap.shape):
        raise ValueError("expected one capacity and overflow fraction per edge")
    for idx, limit in ((inc_flow, n), (inc_slot, m), (inc_edge, len(edge_cap))):
        if (idx.ndim != 1 or idx.shape != inc_flow.shape or idx.dtype not in (torch.int32, torch.int64)
                or ((idx < 0) | (idx >= limit)).any()):
            raise ValueError("invalid physical incidence index")
    if edge_ovf is not None and not torch.isfinite(edge_ovf).all():
        raise ValueError("invalid overflow fraction")
    if not torch.isfinite(edge_cap).all() or (edge_cap < 0).any():
        raise ValueError("invalid normalized capacity")

    probs = tr.probs.masked_fill(~valid, 0.)
    q = tr.q.masked_fill(~valid, 0.)
    for p in (probs, q):
        if not torch.isfinite(p).all():
            raise FloatingPointError("nonfinite probability in Diff-CTDE loss")
        if p.requires_grad:
            p.register_hook(_check_gradient)
    if config.load_mode == "blend50":
        mass = .5 * probs + .5 * q
    else:
        mass = torch.where(ctx.locked[:, None], probs.detach(), q)

    # flow_x already counts the corridor header on the wire.
    rates = batch.flow_x[:, 0].detach().to(mass)
    if not torch.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("invalid normalized wire rate")
    load = mass.new_zeros(len(edge_cap)).index_add(
        0, inc_edge, rates[inc_flow] * mass[inc_flow, inc_slot])
    cap = edge_cap.detach().to(mass)
    excess = F.softplus(load - config.cap_margin * cap, beta=20.)
    cost = excess.pow(config.excess_power)
    if edge_ovf is not None:
        cost = cost * (1. + config.w_ovf_boost * edge_ovf.detach().to(mass).clamp(0., 1.))
    wall = torch.where(cap < .05, 3. * load, 0.)
    congestion = (cost + wall).sum() / rates.sum().clamp_min(1.)

    prop = batch.path_x[..., 2].detach().masked_fill(~valid, 0.)
    propagation = (mass * prop).sum() / max(n, 1)
    keep = batch.keep_slot
    eligible = ~ctx.locked & ~ctx.reset & (keep >= 0) & (keep < m)
    rows = eligible.nonzero(as_tuple=True)[0]
    rows = rows[valid[rows, keep[rows]]]
    switching = (1. - probs[rows, keep[rows]]).sum() / max(len(rows), 1)

    loss = congestion + config.w_prop * propagation + config.w_switch * switching
    if n == 0:
        loss = loss + 0.0 * (probs.sum() + q.sum())
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite Diff-CTDE loss")
    return loss
