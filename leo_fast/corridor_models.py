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
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

CORRIDOR_FLOW_DIM = 16
CORRIDOR_PATH_DIM = 32
_MASK_NEG_INF = -1e9
_EPS_PROB = 1e-8


def _ortho_linear(in_dim: int, out_dim: int, gain: float = 1.4142135623730951) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class CorridorActor(nn.Module):
    """Permutation-equivariant candidate-corridor scoring Actor for 50 ms flow-level CTDE-MARL."""

    def __init__(
        self,
        flow_dim: int = CORRIDOR_FLOW_DIM,
        path_dim: int = CORRIDOR_PATH_DIM,
        hidden_dim: int = 64,
        *,
        mask_neighbor_ddv: bool = False,
        use_causal_prior: bool = False,
        prior_temp: float = 0.25,
        use_persistence_head: bool = False,
    ) -> None:
        super().__init__()
        if flow_dim != CORRIDOR_FLOW_DIM or path_dim != CORRIDOR_PATH_DIM:
            raise ValueError(
                f"Expected flow_dim={CORRIDOR_FLOW_DIM}, path_dim={CORRIDOR_PATH_DIM}, "
                f"got ({flow_dim}, {path_dim})"
            )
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
                torch.tensor([0.10, 0.30, 0.40, 2.50, 1.20, 0.30, 0.02], dtype=torch.float32)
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

    def export_config(self) -> dict[str, object]:
        return {
            "flow_dim": self.flow_dim,
            "path_dim": self.path_dim,
            "hidden_dim": self.hidden_dim,
            "mask_neighbor_ddv": self.mask_neighbor_ddv,
            "use_causal_prior": self.use_causal_prior,
            "prior_temp": self.prior_temp,
            "use_persistence_head": self.use_persistence_head,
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

        h_f = self.flow_encoder(flow_x)
        h_p = self.path_encoder(px_in)

        valid_count = mask_f.sum(dim=1).clamp(min=1.0)
        mean_ctx = (h_p * mask_f).sum(dim=1) / valid_count

        masked_h_p = h_p.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_ctx = masked_h_p.max(dim=1).values
        has_any = mask.any(dim=1, keepdim=True)
        max_ctx = torch.where(has_any, max_ctx, torch.zeros_like(max_ctx))

        num_slots = px_in.shape[1]
        h_f_exp = h_f.unsqueeze(1).expand(-1, num_slots, -1)
        mean_exp = mean_ctx.unsqueeze(1).expand(-1, num_slots, -1)
        max_exp = max_ctx.unsqueeze(1).expand(-1, num_slots, -1)

        joint = torch.cat((h_f_exp, h_p, mean_exp, max_exp), dim=-1)
        logits = self.score_head(joint).squeeze(-1)
        if self.use_causal_prior and self.prior_weights is not None:
            logits = logits + self._causal_prior_logits(px_in)
        logits = logits.masked_fill(~mask, _MASK_NEG_INF)
        return logits, h_f, h_p, mean_ctx, max_ctx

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
    prior_temp: float = 0.25,
    use_persistence_head: bool = False,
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
    ).to(device="cpu")
