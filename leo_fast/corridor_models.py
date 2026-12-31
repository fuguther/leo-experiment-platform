"""Stage 1B permutation-equivariant flow-level CorridorActor (strictly CPU-safe).

Implements Section 4.2 of codex_wide_corridor_ctde_spec.md plus Codex Stage 1B
sharpening extensions (all strictly causal, zero per-packet NN, opt-in defaults
preserving backward compatibility):
- flow_x [F, 16] -> MLP(16, H, H) with LayerNorm + SiLU
- path_x [F, M, 32] -> shared MLP(32, H, H) with LayerNorm + SiLU
- masked candidate mean & max pooling -> 2H context
- concat(h_f, h_fk, mean_f, max_f) [F, M, 4H] -> shared MLP(4H, H, 1)
- Optional observation-subset alignment (`mask_neighbor_ddv=True` masks path_x[..., 18:24]
  identically across fluid training and packet-level deployment).
- Optional causal prior residual (`use_causal_prior=True`): adds strictly-causal
  C0+ prior logits (-c_prior(path_x)/tau) + near-zero-init neural residual Delta_theta.
- Optional learned persistence gate (`use_persistence_head=True`):
    pi_theta(k | o_f) = (1 - h_theta(o_f)) * 1[k == k_old] + h_theta(o_f) * p_theta(k | o_f)
  using ONE unified distribution identically for acting, log-probs, entropy, KL,
  COMA counterfactual baselines, and deployment!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

CORRIDOR_FLOW_DIM = 16
CORRIDOR_PATH_DIM = 32
_MASK_NEG_INF = -1e9
_EPS_PROB = 1e-8


@dataclass(frozen=True)
class LocalBatch:
    """CPU actor inputs only. Hashes use int64 bit views for Torch indexing."""
    flow_x: torch.Tensor
    path_x: torch.Tensor
    valid: torch.Tensor
    keep_slot: torch.Tensor
    flow_keys: torch.Tensor
    flow_extra_x: torch.Tensor
    path_extra_x: torch.Tensor
    candidate_path_hashes: torch.Tensor
    present: torch.Tensor
    reason: torch.Tensor
    episode_generation: torch.Tensor
    local_flow: torch.Tensor
    local_slot: torch.Tensor
    local_edge: torch.Tensor
    installed_flow: torch.Tensor
    installed_edge: torch.Tensor
    decision: torch.Tensor
    epoch: int = 0

    @classmethod
    def from_batch(cls, batch: dict) -> LocalBatch:
        if batch.get("actor_schema") != 2:
            raise ValueError("actor_schema=2 required")
        if "geo_flow_x" in batch or "geo_path_x" in batch:
            cls = GeoLocalBatch
        data = {}
        for field in fields(cls):
            name = field.name
            if name in ("decision", "epoch"):
                continue
            if name not in batch:
                raise ValueError(f"missing actor field {name}")
            arr = np.asarray(batch[name])
            if name == "candidate_path_hashes":
                if arr.dtype != np.uint64:
                    raise ValueError("expected uint64 path hashes")
                arr = arr.view(np.int64)
            elif name in ("local_edge", "installed_edge"):
                arr = arr.astype(np.uint32).astype(np.int64)
            dtype = (torch.float32 if name.endswith("_x") else
                     torch.bool if name in ("valid", "present") else torch.long)
            data[name] = torch.as_tensor(arr, dtype=dtype, device="cpu")
        x = cls(**data, decision=torch.zeros(len(data["valid"]), dtype=torch.long),
                epoch=int(batch["epoch"]))
        x.validate()
        return x

    def validate(self) -> None:
        f, m = self.valid.shape
        for t, shape in ((self.flow_x, (f, 16)), (self.path_x, (f, m, 32)),
                         (self.flow_keys, (f, 4)), (self.flow_extra_x, (f, 2)),
                         (self.path_extra_x, (f, m, 5)), (self.present, (f, m)),
                         (self.candidate_path_hashes, (f, m)), (self.keep_slot, (f,)),
                         (self.reason, (f,)), (self.episode_generation, (f,)),
                         (self.local_slot, self.local_flow.shape), (self.local_edge, self.local_flow.shape),
                         (self.installed_flow, self.installed_edge.shape)):
            if t.shape != shape:
                raise ValueError(f"bad local actor shape {t.shape}, expected {shape}")
        for t, limit in ((self.local_flow, f), (self.installed_flow, f), (self.local_slot, m)):
            if t.ndim != 1 or ((t < 0) | (t >= limit)).any():
                raise ValueError("invalid incidence index")
        if ((self.keep_slot < -1) | (self.keep_slot >= m)).any() or (
                self.valid & ~self.present).any() or not self.valid.any(1).all() or not (
                self.present[self.local_flow, self.local_slot].all()):
            raise ValueError("invalid actor mask")
        hashes = self.candidate_path_hashes
        equal = (hashes[:, :, None] == hashes[:, None, :]) & self.present[:, :, None] & self.present[:, None, :]
        if equal.triu(1).any():
            raise ValueError("duplicate physical path")
        if ((self.flow_keys < 0) | (self.flow_keys >= 2**32)).any():
            raise ValueError("flow key outside uint32 range")
        if len(torch.unique(self.flow_keys, dim=0)) != f:
            raise ValueError("duplicate flow key")

    @classmethod
    def collate(cls, batches: Sequence[LocalBatch]) -> LocalBatch:
        # Decision IDs are local to their input, even when epoch numbers repeat.
        cls = type(batches[0])
        if any(type(x) is not cls for x in batches):
            raise ValueError("cannot mix actor batches with and without geometry")
        parts = {field.name: [] for field in fields(cls) if field.name != "epoch"}
        offset = decision_offset = 0
        for x in batches:
            ids, group = torch.unique(x.decision, return_inverse=True)
            for name, tensors in parts.items():
                v = getattr(x, name)
                if name in ("local_flow", "installed_flow"):
                    v = v + offset
                elif name == "decision":
                    v = group + decision_offset
                tensors.append(v)
            offset += len(x.valid)
            decision_offset += len(ids)
        return cls(**{name: torch.cat(xs) for name, xs in parts.items()})


@dataclass(frozen=True, kw_only=True)
class GeoLocalBatch(LocalBatch):
    """Keep the legacy LocalBatch field list identical for v2 record consumers."""
    geo_flow_x: torch.Tensor
    geo_path_x: torch.Tensor

    def validate(self) -> None:
        super().validate()
        f, m = self.valid.shape
        if self.geo_flow_x.shape != (f, 6) or self.geo_path_x.shape != (f, m, 6):
            raise ValueError("invalid corridor geometry shape")


@dataclass(frozen=True)
class CouplingContext:
    prev_p: torch.Tensor
    old_slot: torch.Tensor
    reset: torch.Tensor
    locked: torch.Tensor
    eps: float | torch.Tensor

    @classmethod
    def from_record(cls, step: dict) -> CouplingContext:
        return cls(torch.as_tensor(step["prev_p"], dtype=torch.double).detach(),
                   torch.as_tensor(step["old_slot"], dtype=torch.long),
                   torch.as_tensor(step["reset"], dtype=torch.bool),
                   torch.as_tensor(step["locked"], dtype=torch.bool), float(step["eps"]))

    @classmethod
    def collate(cls, contexts: Sequence[CouplingContext]) -> CouplingContext:
        eps = torch.cat([torch.as_tensor(c.eps, dtype=torch.double).reshape(-1, 1)
                         .expand(len(c.prev_p), 1) for c in contexts])
        return cls(*(torch.cat([getattr(c, name) for c in contexts])
                     for name in ("prev_p", "old_slot", "reset", "locked")), eps)


@dataclass(frozen=True)
class Transition:
    q: torch.Tensor
    probs: torch.Tensor
    log_probs: torch.Tensor
    entropy: torch.Tensor


def transition(logits: torch.Tensor, valid: torch.Tensor, ctx: CouplingContext,
               *, coupled: bool = True) -> Transition:
    """Conditional likelihood with a detached, already projected desired history."""
    f, m = valid.shape
    if not f:
        z = logits.double()
        return Transition(z, z, z, z.new_empty(0))
    if not valid.any(1).all() or not torch.isfinite(logits[valid]).all():
        raise ValueError("finite logits on nonempty support required")
    q = logits.double().masked_fill(~valid, -torch.inf).softmax(-1)
    eps = torch.as_tensor(ctx.eps, dtype=torch.double).reshape(-1, 1)
    if not ((eps >= 0) & (eps <= 1)).all() or ((eps > 0) & valid & (q == 0)).any():
        raise ValueError("invalid epsilon or proposal underflow")
    p = ctx.prev_p.detach().double()
    if p.shape != q.shape or not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError("invalid desired history")
    lock = ctx.locked.reshape(f, 1)
    old = ctx.old_slot.reshape(f, 1).long()
    a = old.clamp(0, m-1)
    if (lock & ((old != a) | ~valid.gather(1, a) | (valid.sum(1, keepdim=True) != 1))).any():
        raise ValueError("malformed dwell lock")
    point = torch.zeros_like(q).scatter(1, a, 1.)

    def safe(t):
        return torch.where(t > 0, t, torch.ones_like(t))

    probs = q
    if coupled:
        pa, qa = p.gather(1, a), q.gather(1, a)
        retain = torch.where(qa < pa, qa / safe(pa), torch.ones_like(pa))
        excess = torch.relu(q - p)
        mass = excess.sum(1, keepdim=True)
        kernel = retain * point + (1 - retain) * (excess / safe(mass))
        reset = (ctx.reset.reshape(f, 1) | (old != a) | ~valid.gather(1, a) |
                 (pa <= 0) | ((mass <= 0) & (retain < 1)))
        probs = torch.where(reset, q, (1 - eps) * kernel + eps * q)
    probs = torch.where(lock, point, probs).masked_fill(~valid, 0.)
    probs = probs / probs.sum(1, keepdim=True)
    if not torch.isfinite(probs).all() or ((eps > 0) & valid & (probs == 0)).any():
        raise ValueError("invalid conditional support")
    finite_lp = safe(probs).log()
    return Transition(q, probs, finite_lp.masked_fill(probs == 0, -torch.inf),
                      -(probs * finite_lp).sum(1))


def _add(n, index, src):
    return src.new_zeros((n, *src.shape[1:])).index_add_(0, index, src)


def _bound_proposal_logits(z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not valid.any(1).all() or not torch.isfinite(z[valid]).all():
        raise ValueError("nonfinite valid proposal logits or empty support")
    z = z.masked_fill(~valid, -torch.inf)
    return torch.maximum(z, z.amax(1, keepdim=True) - 80.).masked_fill(~valid, -torch.inf)


def _dense_rows(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # Complete the last CPU tile so no row ever switches to a scalar tail
    # kernel when collating unrelated decisions. Keep padding out of reductions.
    flat = x
    pad = -len(flat) % 64
    if pad:
        flat = torch.nn.functional.pad(flat, (0, 0, 0, pad))
    y = flat
    for layer in module if isinstance(module, nn.Sequential) else (module,):
        if isinstance(layer, nn.Linear) and layer.out_features == 1:
            # GEMV changes reduction order with batch size. Sum along each row explicitly.
            y = (y * layer.weight).sum(-1, keepdim=True)
            if layer.bias is not None:
                y = y + layer.bias
        elif isinstance(layer, nn.SiLU) and y.numel() > 32768:
            # Avoid thread partitions cutting a SIMD lane and switching to scalar exp.
            tile = max(1, 32768 // y.size(1))
            y = torch.cat([layer(part) for part in y.split(tile)])
        else:
            y = layer(y)
    return y[:len(x)]


def resource_loads(r, q, f, k, arc, j, installed):
    """Exclude every alternative and installed edge of self within one ingress."""
    edges, e = torch.unique(torch.cat((arc, installed)), return_inverse=True)
    # e is a compact edge index. Scalar keys avoid the CPU row-wise unique loop.
    pairs, pair = torch.unique(torch.cat((f, j)).long() * len(edges) + e, return_inverse=True)
    ec, ej = e.split((f.numel(), j.numel()))
    pc, pj = pair.split((f.numel(), j.numel()))
    w = r[f] * q[f, k]
    a = _add(len(edges), ec, w)[ec] - _add(len(pairs), pc, w)[pc]
    b = _add(len(edges), ej, r[j])[ec] - _add(len(pairs), pj, r[j])[pc]
    return a.clamp_min(0), b.clamp_min(0)


def _ortho_linear(in_dim: int, out_dim: int, gain: float = 1.4142135623730951) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class CorridorActor(nn.Module):
    """Permutation-equivariant candidate-corridor scoring Actor for 50 ms flow-level CTDE-MARL."""

    geo_v3: bool = False
    overload_shared_only: bool = False

    def __init__(
        self,
        flow_dim: int = CORRIDOR_FLOW_DIM,
        path_dim: int = CORRIDOR_PATH_DIM,
        hidden_dim: int = 64,
        *,
        mask_neighbor_ddv: bool = False,
        use_causal_prior: bool = False,
        prior_temp: float | None = None,
        use_persistence_head: bool = False,
        actor_v2: bool = False,
        local_resource: bool = False,
        coupled: bool = False,
        identity_salt: int = 0,
        local_overload_weight: float = 0.0,
        geo_v3: bool = False,
        overload_shared_only: bool = False,
    ) -> None:
        super().__init__()
        if flow_dim != CORRIDOR_FLOW_DIM or path_dim != CORRIDOR_PATH_DIM:
            raise ValueError(
                f"Expected flow_dim={CORRIDOR_FLOW_DIM}, path_dim={CORRIDOR_PATH_DIM}, "
                f"got ({flow_dim}, {path_dim})"
            )
        if prior_temp is None:
            prior_temp = .05 if actor_v2 else .25
        if actor_v2 and (not use_causal_prior or not mask_neighbor_ddv or use_persistence_head
                         or not math.exp(-4) <= prior_temp <= math.exp(3)):
            raise ValueError("v2 requires causal prior, masked DDV, bounded temperature and no persistence")
        if type(geo_v3) is not bool or (geo_v3 and not actor_v2):
            raise ValueError("geo_v3 must be a boolean and requires actor_v2")
        self.geo_v3 = geo_v3
        if not actor_v2 and (local_resource or coupled):
            raise ValueError("local resources and coupling require actor_v2")
        if type(identity_salt) is not int or not 0 <= identity_salt < 2**64:
            raise ValueError("identity_salt must be uint64")
        if (not math.isfinite(local_overload_weight) or local_overload_weight < 0
                or (local_overload_weight and not local_resource)):
            raise ValueError("invalid local overload prior")
        if type(overload_shared_only) is not bool:
            raise ValueError("overload_shared_only must be a boolean")
        if overload_shared_only and not local_resource:
            raise ValueError("overload_shared_only requires local_resource")
        self.actor_v2, self.local_resource, self.coupled = actor_v2, local_resource, coupled
        self.overload_shared_only = overload_shared_only
        self.identity_salt = identity_salt
        self.initial_overload_weight = float(local_overload_weight)
        if prior_temp <= 0.0:
            raise ValueError("prior_temp must be positive")
        self.flow_dim = flow_dim
        self.path_dim = path_dim
        self.hidden_dim = int(hidden_dim)
        self.mask_neighbor_ddv = bool(mask_neighbor_ddv)
        self.use_causal_prior = bool(use_causal_prior)
        self.prior_temp = float(prior_temp)
        self.use_persistence_head = bool(use_persistence_head)

        self.flow_encoder = nn.Sequential(
            _ortho_linear(flow_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.path_encoder = nn.Sequential(
            _ortho_linear(path_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.score_head = nn.Sequential(
            _ortho_linear(4 * self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, 1, gain=0.01),
        )

        if self.use_causal_prior:
            # Trainable strictly-causal prior coefficients initialized at strong-role C0+ values:
            # [prop(px2), first_wait(px15), fb_wait(px24), timeout_rep(px29),
            #  overlap_hinge(px30), role_mismatch(px31), switch(px12)]
            self.prior_weights = nn.Parameter(
                torch.tensor([0.10, 0.30, 0.40, 2.50, 1.20, 0.60 if actor_v2 else 0.30, 0.02], dtype=torch.float32)
            )
            self.prior_log_inv_temp = nn.Parameter(
                torch.tensor(float(np.log(1.0 / self.prior_temp)), dtype=torch.float32)
            )
        else:
            self.register_parameter("prior_weights", None)
            self.register_parameter("prior_log_inv_temp", None)

        if self.use_persistence_head:
            # Predicts reconsider probability h_theta(o_f) in (0, 1) from (h_f, mean_ctx, max_ctx, h_old).
            # Initialized with negative bias (-1.5 -> h ~ 0.18) for smooth natural corridor persistence.
            self.persist_head = nn.Sequential(
                _ortho_linear(4 * self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                _ortho_linear(self.hidden_dim, 1, gain=0.01),
            )
            nn.init.constant_(self.persist_head[-1].bias, -1.5)
        else:
            self.persist_head = None

        if actor_v2:
            nn.init.zeros_(self.score_head[-1].weight)
            nn.init.zeros_(self.score_head[-1].bias)
            self.flow_extra = nn.Linear(2, hidden_dim, bias=False)
            self.path_extra = nn.Linear(5, hidden_dim, bias=False)
            for layer in (self.flow_extra, self.path_extra):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
        if local_resource:
            self.phi = nn.Sequential(_ortho_linear(8, 32), nn.SiLU(),
                                     _ortho_linear(32, 16), nn.SiLU())
            self.out = nn.Linear(32, 1, bias=False)
            nn.init.zeros_(self.out.weight)
            self.local_overload_weight = nn.Parameter(torch.tensor(self.initial_overload_weight))
        if geo_v3:
            self.geo_flow_encoder = nn.Linear(6, hidden_dim, bias=False)
            self.geo_path_encoder = nn.Linear(6, hidden_dim, bias=False)
            nn.init.zeros_(self.geo_flow_encoder.weight)
            nn.init.zeros_(self.geo_path_encoder.weight)

    def export_config(self) -> dict[str, object]:
        return {
            **({"geo_v3": True} if self.geo_v3 else {}),
            **(dict(actor_v2=True, local_resource=self.local_resource, coupled=self.coupled,
                    identity_salt=self.identity_salt, local_overload_weight=self.initial_overload_weight)
               if self.actor_v2 else {}),
            "flow_dim": self.flow_dim,
            "path_dim": self.path_dim,
            "hidden_dim": self.hidden_dim,
            "mask_neighbor_ddv": self.mask_neighbor_ddv,
            "use_causal_prior": self.use_causal_prior,
            "prior_temp": self.prior_temp,
            "use_persistence_head": self.use_persistence_head,
            "overload_shared_only": self.overload_shared_only,
        }

    def _causal_prior_logits(self, path_x: torch.Tensor) -> torch.Tensor:
        w = self.prior_weights
        inv_t = torch.exp(torch.clamp(self.prior_log_inv_temp, min=-3.0, max=4.0))
        overlap_hinge = torch.relu(path_x[..., 30] - 0.65).pow(2)
        role_pen = (1.0 - path_x[..., 31]) * 0.5
        sw_pen = 1.0 - path_x[..., 12]
        cost = (
            w[0] * path_x[..., 2]
            + w[1] * path_x[..., 15]
            + w[2] * path_x[..., 24]
            + w[3] * path_x[..., 29]
            + w[4] * overlap_hinge
            + w[5] * role_pen
            + w[6] * sw_pen
        )
        return -inv_t * cost

    def _encode_trunk(
        self,
        flow_x: torch.Tensor,
        path_x: torch.Tensor,
        valid: torch.Tensor,
        flow_extra_x: torch.Tensor | None = None,
        path_extra_x: torch.Tensor | None = None,
        geo_flow_x: torch.Tensor | None = None,
        geo_path_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if flow_x.ndim != 2 or flow_x.shape[1] != self.flow_dim:
            raise ValueError(f"flow_x must have shape [F, {self.flow_dim}], got {tuple(flow_x.shape)}")
        if path_x.ndim != 3 or path_x.shape[0] != flow_x.shape[0] or path_x.shape[2] != self.path_dim:
            raise ValueError(
                f"path_x must have shape [F, M, {self.path_dim}], got {tuple(path_x.shape)}"
            )
        if valid.shape != path_x.shape[:2]:
            raise ValueError(f"valid must have shape {tuple(path_x.shape[:2])}, got {tuple(valid.shape)}")

        px_in = path_x
        if self.mask_neighbor_ddv:
            px_in = path_x.clone()
            px_in[..., 18:24] = 0.0

        mask = valid.to(dtype=torch.bool)
        mask_f = mask.unsqueeze(-1).to(dtype=flow_x.dtype)

        if self.actor_v2:
            if flow_extra_x is None or path_extra_x is None:
                raise ValueError("v2 requires LocalBatch and transition context")
            # Dwell and padding can mask most slots. Encode only eligible candidates,
            # then restore the original slot axis for the exact per-flow reductions.
            rows, slots = mask.nonzero(as_tuple=True)
            h_f = _dense_rows(self.flow_encoder, flow_x) + _dense_rows(self.flow_extra, flow_extra_x)
            paths = _dense_rows(self.path_encoder, px_in[rows, slots])
            paths = paths + _dense_rows(self.path_extra, path_extra_x[rows, slots])
            if self.geo_v3:
                if geo_flow_x is None or geo_path_x is None:
                    raise ValueError("geo_v3 requires public corridor geometry")
                h_f = h_f + _dense_rows(self.geo_flow_encoder, geo_flow_x)
                paths = paths + _dense_rows(self.geo_path_encoder, geo_path_x[rows, slots])
            h_p = paths.new_zeros((*mask.shape, self.hidden_dim))
            h_p[rows, slots] = paths
        else:
            h_f = self.flow_encoder(flow_x)
            h_p = self.path_encoder(px_in)

        valid_count = mask_f.sum(dim=1).clamp(min=1.0)
        mean_ctx = (h_p * mask_f).sum(dim=1) / valid_count

        masked_h_p = h_p.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_ctx = masked_h_p.max(dim=1).values
        has_any = mask.any(dim=1, keepdim=True)
        max_ctx = torch.where(has_any, max_ctx, torch.zeros_like(max_ctx))

        if self.actor_v2:
            joint = torch.cat((h_f[rows], paths, mean_ctx[rows], max_ctx[rows]), dim=-1)
            logits = flow_x.new_zeros(mask.shape)
            logits[rows, slots] = _dense_rows(self.score_head, joint).squeeze(-1)
        else:
            num_slots = px_in.shape[1]
            h_f_exp = h_f.unsqueeze(1).expand(-1, num_slots, -1)
            mean_exp = mean_ctx.unsqueeze(1).expand(-1, num_slots, -1)
            max_exp = max_ctx.unsqueeze(1).expand(-1, num_slots, -1)
            joint = torch.cat((h_f_exp, h_p, mean_exp, max_exp), dim=-1)
            logits = self.score_head(joint).squeeze(-1)
        if self.use_causal_prior and self.prior_weights is not None:
            px_prior = px_in.masked_fill(~mask.unsqueeze(-1), 0.0)
            logits = logits + self._causal_prior_logits(px_prior)
        logits = logits.masked_fill(~mask, _MASK_NEG_INF)
        return logits, h_f, h_p, mean_ctx, max_ctx

    def _resource_delta(self, z, flow, extra, f, k, arc, j, installed):
        q0 = _bound_proposal_logits(z, ~torch.isneginf(z)).double().softmax(-1)
        r = flow[:, 0].double().clamp(0, 4)
        a, b = resource_loads(r, q0, f, k, arc, j, installed)
        msg = _dense_rows(self.phi, torch.cat((a[:, None], b[:, None], r[f, None], extra[f, k]), 1).float())
        s = f * z.shape[1] + k
        n = z.numel()
        count = _add(n, s, msg.new_ones(len(s)))
        mean = _add(n, s, msg) / count[:, None].clamp_min(1)
        mx = msg.new_full((n, 16), -torch.inf)
        mx.scatter_reduce_(0, s[:, None].expand_as(msg), msg, reduce="amax")
        mx = torch.where(count[:, None] > 0, mx, torch.zeros_like(mx))
        delta = _dense_rows(self.out, torch.cat((mean, mx), 1)).flatten()
        if self.overload_shared_only:
            other = .65 * a + .35 * b
            excess_with = torch.relu(other + r[f] - .85).square()
            excess_solo = torch.relu(r[f] - .85).square()
            overload = torch.relu(excess_with - excess_solo)
        else:
            overload = torch.relu(.65 * a + .35 * b + r[f] - .55).square()
        peak = overload.new_zeros(n).scatter_reduce_(0, s, overload, reduce="amax")
        penalty = (peak + .25 * _add(n, s, overload)).float()
        inv_t = self.prior_log_inv_temp.clamp(-3, 4).exp()
        return (delta + inv_t * self.local_overload_weight * penalty).reshape_as(z)

    def proposal_logits(self, x: LocalBatch) -> torch.Tensor:
        """Canonical batched scoring with disjoint resources per decision and ingress."""
        if not self.actor_v2:
            raise ValueError("proposal_logits requires actor_v2")
        if not len(x.valid):
            return x.flow_x.new_empty(x.valid.shape)
        if torch.is_autocast_enabled("cpu"):
            raise ValueError("v2 requires strict float32 CPU execution")
        # Sort once by decision, ingress and flow identity. Preserve native hop order.
        keys = torch.cat((x.decision[:, None], x.flow_keys), 1)
        order = torch.from_numpy(np.lexsort(keys.numpy().T[::-1]))
        inverse = order.argsort()
        group_keys = keys[order, :2]
        group = torch.zeros(len(order), dtype=torch.long)
        group[1:] = (group_keys[1:] != group_keys[:-1]).any(1).long().cumsum(0)

        def rekey(index, edge):
            row = inverse[index]
            perm = row.argsort(stable=True)
            row = row[perm]
            scoped = (group[row] << 32) | (edge[perm].long() & 0xffffffff)
            return row, perm, scoped

        valid = x.valid[order]
        flow, extra = x.flow_x[order], x.path_extra_x[order]
        geo = ()
        if self.geo_v3:
            if not isinstance(x, GeoLocalBatch):
                raise ValueError("geo_v3 requires control.corridor_geo_v3")
            geo = (x.geo_flow_x[order], x.geo_path_x[order])
            # Resource incidence also includes masked candidates.
            extra = extra.masked_fill(~valid.unsqueeze(-1), 0.)
        z = self._encode_trunk(flow, x.path_x[order], valid, x.flow_extra_x[order], extra, *geo)[0]
        z = z.masked_fill(~valid, -torch.inf)
        if self.local_resource and x.local_flow.numel():
            f, h, arc = rekey(x.local_flow, x.local_edge)
            j, _, installed = rekey(x.installed_flow, x.installed_edge)
            z = z - self._resource_delta(z, flow, extra, f, x.local_slot[h], arc, j, installed)
        return _bound_proposal_logits(z[inverse], x.valid)

    def transition(self, x: LocalBatch, ctx: CouplingContext) -> Transition:
        lock = ctx.locked.reshape(-1)
        if not torch.equal(lock, (x.reason & 1) != 0) or (
                lock & (ctx.old_slot.reshape(-1) != x.keep_slot)).any():
            raise ValueError("dwell context disagrees with native lock")
        return transition(self.proposal_logits(x), x.valid, ctx, coupled=self.coupled)

    def evaluate_transition(self, x: LocalBatch, ctx: CouplingContext,
                            actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if actions.shape != (len(x.valid),) or actions.dtype not in (torch.int32, torch.int64) or (
                (actions < 0) | (actions >= x.valid.shape[1])).any():
            raise ValueError("invalid action index")
        t = self.transition(x, ctx)
        lp = t.log_probs.gather(1, actions.long()[:, None]).squeeze(1)
        if not torch.isfinite(lp).all():
            raise ValueError("sample outside conditional support")
        return lp, t.entropy, t.probs

    def forward(
        self,
        flow_x: torch.Tensor,
        path_x: torch.Tensor,
        valid: torch.Tensor,
        keep_slot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute effective masked log-probabilities/logits of shape [F, M].

        When `use_persistence_head=False`, returns raw masked logits [F, M].
        When `use_persistence_head=True` and `keep_slot` is supplied, returns
        log(pi_theta) of the persistent mixture distribution so Categorical(logits=...)
        has exact log_prob, entropy, and sampling matching Section 1.2A!
        """
        if self.actor_v2:
            raise ValueError("use transition with a LocalBatch and CouplingContext for v2")
        num_flows = flow_x.shape[0]
        num_slots = path_x.shape[1]
        if num_flows == 0:
            return torch.empty((0, num_slots), dtype=flow_x.dtype, device=flow_x.device)

        logits, h_f, h_p, mean_ctx, max_ctx = self._encode_trunk(flow_x, path_x, valid)
        if not self.use_persistence_head or self.persist_head is None or keep_slot is None:
            return logits

        mask = valid.to(dtype=torch.bool)
        probs_p = torch.softmax(logits, dim=-1)
        ks = keep_slot.to(dtype=torch.long, device=flow_x.device)
        f_idx = torch.arange(num_flows, device=flow_x.device)
        safe_ks = ks.clamp(min=0, max=max(0, num_slots - 1))
        has_valid_keep = (ks >= 0) & (ks < num_slots) & mask[f_idx, safe_ks] & (mask.sum(dim=1) > 1)

        h_old = h_p[f_idx, safe_ks]
        h_old = torch.where(has_valid_keep.unsqueeze(-1), h_old, mean_ctx)
        h_reconsider = torch.sigmoid(
            self.persist_head(torch.cat((h_f, mean_ctx, max_ctx, h_old), dim=-1)).squeeze(-1)
        )  # [F]
        h_eff = torch.where(has_valid_keep, h_reconsider, torch.ones_like(h_reconsider))  # [F]

        keep_one_hot = torch.zeros_like(probs_p)
        keep_one_hot[f_idx, safe_ks] = has_valid_keep.to(dtype=probs_p.dtype)

        mix_probs = (1.0 - h_eff).unsqueeze(-1) * keep_one_hot + h_eff.unsqueeze(-1) * probs_p
        mix_probs = mix_probs * mask.to(dtype=probs_p.dtype)
        mix_probs = mix_probs / mix_probs.sum(dim=-1, keepdim=True).clamp(min=_EPS_PROB)
        log_mix = torch.log(mix_probs.clamp(min=_EPS_PROB))
        return log_mix.masked_fill(~mask, _MASK_NEG_INF)

    def policy_probs(
        self,
        flow_x: torch.Tensor,
        path_x: torch.Tensor,
        valid: torch.Tensor,
        keep_slot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return exact masked categorical probabilities [F, M]."""
        logits = self.forward(flow_x, path_x, valid, keep_slot=keep_slot)
        mask = valid.to(dtype=torch.bool)
        probs = torch.softmax(logits, dim=-1) * mask.to(dtype=logits.dtype)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=_EPS_PROB)

    @torch.no_grad()
    def select_actions(
        self,
        flow_x: torch.Tensor | np.ndarray,
        path_x: torch.Tensor | np.ndarray,
        valid: torch.Tensor | np.ndarray,
        candidate_paths: Sequence[Sequence[Sequence[int]]] | None = None,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        selection_mode: str | None = None,
        flow_keys: np.ndarray | None = None,
        keep_slot: torch.Tensor | np.ndarray | None = None,
        return_behavior_logits: bool = False,
    ) -> tuple[np.ndarray, ...]:
        """Select valid corridor slot indices for all active flows simultaneously.

        Returns (actions[F], log_probs[F], entropies[F]) or, when
        return_behavior_logits=True, (actions[F], log_probs[F], entropies[F], behavior_logits[F, M]).
        """
        if self.actor_v2:
            raise ValueError("use CoupledPolicy for v2 selection")
        device = next(self.parameters()).device
        fx = torch.as_tensor(flow_x, dtype=torch.float32, device=device)
        px = torch.as_tensor(path_x, dtype=torch.float32, device=device)
        vm = torch.as_tensor(valid, dtype=torch.bool, device=device)
        ks = None if keep_slot is None else torch.as_tensor(keep_slot, dtype=torch.long, device=device)

        if not np.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError("temperature must be finite and positive")

        num_flows = fx.shape[0]
        num_slots = px.shape[1]
        if num_flows == 0:
            base = (
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
            if return_behavior_logits:
                return (*base, np.zeros((0, num_slots), dtype=np.float32))
            return base

        mode = selection_mode if selection_mode is not None else ("argmax" if deterministic else "sample")
        if mode not in ("argmax", "sample", "hash_cdf"):
            raise ValueError(f"Unknown selection_mode: {mode}")

        logits = self.forward(fx, px, vm, keep_slot=ks)
        row_max = logits.masked_fill(~vm, float("-inf")).amax(dim=-1, keepdim=True)
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        scaled = ((logits - row_max) / float(temperature)).masked_fill(~vm, float("-inf"))
        dist = Categorical(logits=scaled)
        beh_logits_np = (
            torch.log_softmax(scaled, dim=-1).masked_fill(~vm, float("-inf")).detach().cpu().numpy().astype(np.float32)
            if return_behavior_logits
            else None
        )

        if mode == "argmax":
            logits_np = logits.detach().cpu().numpy()
            vm_np = vm.detach().cpu().numpy()
            chosen = np.zeros((num_flows,), dtype=np.int64)
            for i in range(num_flows):
                valid_idx = np.flatnonzero(vm_np[i])
                if valid_idx.size == 0:
                    chosen[i] = 0
                    continue
                row = logits_np[i, valid_idx]
                best_val = float(row.max())
                tied = valid_idx[np.abs(row - best_val) <= 1e-12]
                if tied.size == 1 or candidate_paths is None:
                    chosen[i] = int(tied[0])
                else:
                    slots = candidate_paths[i]
                    chosen[i] = int(min(tied, key=lambda idx: tuple(slots[int(idx)])))
            act_t = torch.as_tensor(chosen, dtype=torch.long, device=device)
            log_p = dist.log_prob(act_t).detach().cpu().numpy().astype(np.float32)
            ent = dist.entropy().detach().cpu().numpy().astype(np.float32)
            if return_behavior_logits:
                return chosen, log_p, ent, beh_logits_np
            return chosen, log_p, ent

        if mode == "hash_cdf":
            if flow_keys is None or candidate_paths is None:
                raise ValueError("selection_mode='hash_cdf' requires both flow_keys and candidate_paths")
            probs_np = torch.softmax(scaled, dim=-1).detach().cpu().numpy()
            vm_np = vm.detach().cpu().numpy()
            chosen = np.zeros((num_flows,), dtype=np.int64)
            for i in range(num_flows):
                valid_idx = np.flatnonzero(vm_np[i])
                if valid_idx.size == 0:
                    chosen[i] = 0
                    continue
                if valid_idx.size == 1:
                    chosen[i] = int(valid_idx[0])
                    continue
                slots = candidate_paths[i]
                ordered = sorted((int(idx) for idx in valid_idx), key=lambda idx: tuple(slots[idx]))
                row_k = flow_keys[i]
                x = (
                    (int(row_k[0]) * 0x9E3779B97F4A7C15)
                    ^ (int(row_k[1]) * 0xBF58476D1CE4E5B9)
                    ^ (int(row_k[2]) * 0x94D049BB133111EB)
                    ^ (int(row_k[3]) * 0x517CC1B727220A95)
                ) & 0xFFFFFFFFFFFFFFFF
                x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
                u = float(x >> 11) * (1.0 / float(1 << 53))

                p_ord = np.array([max(0.0, float(probs_np[i, idx])) for idx in ordered], dtype=np.float64)
                p_sum = float(p_ord.sum())
                if p_sum <= 0.0:
                    chosen[i] = ordered[0]
                else:
                    cdf = np.cumsum(p_ord) / p_sum
                    pos = int(np.searchsorted(cdf, u, side="right"))
                    pos = min(pos, len(ordered) - 1)
                    chosen[i] = ordered[pos]
            act_t = torch.as_tensor(chosen, dtype=torch.long, device=device)
            log_p = dist.log_prob(act_t).detach().cpu().numpy().astype(np.float32)
            ent = dist.entropy().detach().cpu().numpy().astype(np.float32)
            if return_behavior_logits:
                return chosen, log_p, ent, beh_logits_np
            return chosen, log_p, ent

        act_t = dist.sample()
        log_p = dist.log_prob(act_t).detach().cpu().numpy().astype(np.float32)
        ent = dist.entropy().detach().cpu().numpy().astype(np.float32)
        acts_np = act_t.detach().cpu().numpy().astype(np.int64)
        if return_behavior_logits:
            return acts_np, log_p, ent, beh_logits_np
        return acts_np, log_p, ent

    def evaluate_actions(
        self,
        flow_x: torch.Tensor,
        path_x: torch.Tensor,
        valid: torch.Tensor,
        actions: torch.Tensor,
        keep_slot: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable (log_prob[F], entropy[F]) for PPO updates."""
        logits = self.forward(flow_x, path_x, valid, keep_slot=keep_slot)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy()


def build_corridor_actor(
    hidden_dim: int = 64,
    *,
    device: str = "cpu",
    mask_neighbor_ddv: bool = False,
    use_causal_prior: bool = False,
    prior_temp: float | None = None,
    use_persistence_head: bool = False,
    actor_v2: bool = False,
    local_resource: bool = False,
    coupled: bool = False,
    identity_salt: int = 0,
    local_overload_weight: float = 0.0,
    geo_v3: bool = False,
    overload_shared_only: bool = False,
) -> CorridorActor:
    """Factory for Stage 1B flow-level CorridorActor (separate from legacy _FlatQNetwork)."""
    if str(device) != "cpu":
        raise ValueError("Stage 1B CorridorActor enforces strict CPU execution (device='cpu')")
    return CorridorActor(
        hidden_dim=hidden_dim,
        mask_neighbor_ddv=mask_neighbor_ddv,
        use_causal_prior=use_causal_prior,
        prior_temp=prior_temp,
        use_persistence_head=use_persistence_head,
        actor_v2=actor_v2, local_resource=local_resource, coupled=coupled, geo_v3=geo_v3,
        identity_salt=identity_salt, local_overload_weight=local_overload_weight,
        overload_shared_only=overload_shared_only,
    ).to(device="cpu")
