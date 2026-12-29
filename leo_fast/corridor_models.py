"""Stage 1B permutation-equivariant flow-level CorridorActor (strictly CPU-safe).

Implements Section 4.2 of codex_wide_corridor_ctde_spec.md:
- flow_x [F, 16] -> MLP(16, 64, 64) with LayerNorm + SiLU
- path_x [F, M, 32] -> shared MLP(32, 64, 64) with LayerNorm + SiLU
- masked candidate mean & max pooling -> 128-dim context
- concat(h_f, h_fk, mean_f, max_f) [F, M, 256] -> shared MLP(256, 64, 1)
- Zero BatchNorm, zero flow_id/sat_id/city_id embeddings, strict valid masking (-1e9),
  and canonical path-lexicographic tie-breaking during deterministic evaluation.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

CORRIDOR_FLOW_DIM = 16
CORRIDOR_PATH_DIM = 32
_MASK_NEG_INF = -1e9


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
    ) -> None:
        super().__init__()
        if flow_dim != CORRIDOR_FLOW_DIM or path_dim != CORRIDOR_PATH_DIM:
            raise ValueError(
                f"Expected flow_dim={CORRIDOR_FLOW_DIM}, path_dim={CORRIDOR_PATH_DIM}, "
                f"got ({flow_dim}, {path_dim})"
            )
        self.flow_dim = flow_dim
        self.path_dim = path_dim
        self.hidden_dim = int(hidden_dim)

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

    def forward(
        self,
        flow_x: torch.Tensor,
        path_x: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked logits of shape [F, M].

        Args:
            flow_x: [F, 16] float32 causal flow features.
            path_x: [F, M, 32] float32 causal candidate-corridor features.
            valid:  [F, M] bool or uint8 causal action validity mask.
        """
        if flow_x.ndim != 2 or flow_x.shape[1] != self.flow_dim:
            raise ValueError(f"flow_x must have shape [F, {self.flow_dim}], got {tuple(flow_x.shape)}")
        if path_x.ndim != 3 or path_x.shape[0] != flow_x.shape[0] or path_x.shape[2] != self.path_dim:
            raise ValueError(
                f"path_x must have shape [F, M, {self.path_dim}], got {tuple(path_x.shape)}"
            )
        if valid.shape != path_x.shape[:2]:
            raise ValueError(f"valid must have shape {tuple(path_x.shape[:2])}, got {tuple(valid.shape)}")

        num_flows, num_slots, _ = path_x.shape
        if num_flows == 0:
            return torch.empty((0, num_slots), dtype=flow_x.dtype, device=flow_x.device)

        mask = valid.to(dtype=torch.bool)
        mask_f = mask.unsqueeze(-1).to(dtype=flow_x.dtype)

        h_f = self.flow_encoder(flow_x)  # [F, H]
        h_p = self.path_encoder(path_x)  # [F, M, H]

        valid_count = mask_f.sum(dim=1).clamp(min=1.0)  # [F, 1]
        mean_ctx = (h_p * mask_f).sum(dim=1) / valid_count  # [F, H]

        masked_h_p = h_p.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_ctx = masked_h_p.max(dim=1).values  # [F, H]
        has_any = mask.any(dim=1, keepdim=True)
        max_ctx = torch.where(has_any, max_ctx, torch.zeros_like(max_ctx))

        h_f_exp = h_f.unsqueeze(1).expand(-1, num_slots, -1)
        mean_exp = mean_ctx.unsqueeze(1).expand(-1, num_slots, -1)
        max_exp = max_ctx.unsqueeze(1).expand(-1, num_slots, -1)

        joint = torch.cat((h_f_exp, h_p, mean_exp, max_exp), dim=-1)  # [F, M, 4H]
        logits = self.score_head(joint).squeeze(-1)  # [F, M]
        return logits.masked_fill(~mask, _MASK_NEG_INF)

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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select valid corridor slot indices for all active flows simultaneously.

        Returns (actions[F] int64, log_probs[F] float32, entropies[F] float32).
        """
        device = next(self.parameters()).device
        fx = torch.as_tensor(flow_x, dtype=torch.float32, device=device)
        px = torch.as_tensor(path_x, dtype=torch.float32, device=device)
        vm = torch.as_tensor(valid, dtype=torch.bool, device=device)

        if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError("temperature must be finite and positive")

        num_flows = fx.shape[0]
        if num_flows == 0:
            return (
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        logits = self.forward(fx, px, vm)
        row_max = logits.masked_fill(~vm, float("-inf")).amax(dim=-1, keepdim=True)
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        scaled = ((logits - row_max) / float(temperature)).masked_fill(~vm, float("-inf"))
        dist = Categorical(logits=scaled)

        if deterministic:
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
                    # Canonical physical path lexicographic tie-break (Section 4.2).
                    slots = candidate_paths[i]
                    chosen[i] = int(min(tied, key=lambda idx: tuple(slots[int(idx)])))
            act_t = torch.as_tensor(chosen, dtype=torch.long, device=device)
            log_p = dist.log_prob(act_t).detach().cpu().numpy().astype(np.float32)
            ent = dist.entropy().detach().cpu().numpy().astype(np.float32)
            return chosen, log_p, ent

        act_t = dist.sample()
        log_p = dist.log_prob(act_t).detach().cpu().numpy().astype(np.float32)
        ent = dist.entropy().detach().cpu().numpy().astype(np.float32)
        return act_t.detach().cpu().numpy().astype(np.int64), log_p, ent

    def evaluate_actions(
        self,
        flow_x: torch.Tensor,
        path_x: torch.Tensor,
        valid: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable (log_prob[F], entropy[F]) for PPO updates."""
        logits = self.forward(flow_x, path_x, valid)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy()


def build_corridor_actor(hidden_dim: int = 64, *, device: str = "cpu") -> CorridorActor:
    """Factory for Stage 1B flow-level CorridorActor (separate from legacy _FlatQNetwork)."""
    if str(device) != "cpu":
        raise ValueError("Stage 1B CorridorActor enforces strict CPU execution (device='cpu')")
    return CorridorActor(hidden_dim=hidden_dim).to(device="cpu")
