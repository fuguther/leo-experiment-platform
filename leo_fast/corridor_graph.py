"""Stage 1B PR5: Sparse Heterogeneous Resource-Competition Graph & Centralized Critic.

Implements Section 4.4 of codex_wide_corridor_ctde_spec.md (inspired by 11_gnn_mappo):
  G_n = (V_F, V_P, V_R, E_FP, E_PR)
- Strictly training-only PrivilegedCriticState (completely separated from CorridorActor).
- 2-round sparse resource-competition message passing via index_add_ / scatter_reduce.
- Zero dense O(F * N_sats) attention; scales cleanly to 96 flows x 13 slots x 64 hops.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .corridor_models import CORRIDOR_FLOW_DIM, CORRIDOR_PATH_DIM

RESOURCE_FEAT_DIM = 6


def _ortho_linear(in_dim: int, out_dim: int, gain: float = 1.4142135623730951) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


@dataclass(frozen=True)
class PrivilegedCriticState:
    """Training-only sparse resource-competition graph snapshot for one 50 ms epoch."""

    flow_x: torch.Tensor          # [F, 16]
    path_x: torch.Tensor          # [F, M, 32]
    valid: torch.Tensor           # [F, M] bool
    keep_slot: torch.Tensor       # [F] int64 (-1 if none)
    flow_rates: torch.Tensor      # [F] float32 (normalized rate r_f / cap)
    edge_x: torch.Tensor          # [E, 6] float32
    inc_flow: torch.Tensor        # [NNZ] int64 (flow index f)
    inc_slot: torch.Tensor        # [NNZ] int64 (slot index k)
    inc_edge: torch.Tensor        # [NNZ] int64 (local edge index e in 0..E-1)
    num_flows: int
    max_slots: int
    num_edges: int


def build_privileged_critic_state(
    batch: dict[str, Any],
    *,
    device: str = "cpu",
    include_edges: bool = True,
) -> PrivilegedCriticState:
    """Build sparse hetero incidence graph (V_F, V_P, V_R, E_PR) from one epoch batch."""
    fx_np = np.asarray(batch["flow_x"], dtype=np.float32)
    px_np = np.asarray(batch["path_x"], dtype=np.float32)
    vm_np = np.asarray(batch["valid"], dtype=np.bool_)
    ks_np = np.asarray(batch["keep_slot"], dtype=np.int64)

    num_flows = int(fx_np.shape[0])
    max_slots = int(px_np.shape[1]) if px_np.ndim == 3 else 0
    flow_rates_np = np.clip(fx_np[:, 0], 0.0, 4.0) if num_flows > 0 else np.zeros((0,), dtype=np.float32)
    dev = torch.device(device)

    if not include_edges or num_flows == 0:
        return PrivilegedCriticState(
            flow_x=torch.as_tensor(fx_np, dtype=torch.float32, device=dev),
            path_x=torch.as_tensor(px_np, dtype=torch.float32, device=dev),
            valid=torch.as_tensor(vm_np, dtype=torch.bool, device=dev),
            keep_slot=torch.as_tensor(ks_np, dtype=torch.long, device=dev),
            flow_rates=torch.as_tensor(flow_rates_np, dtype=torch.float32, device=dev),
            edge_x=torch.zeros((0, RESOURCE_FEAT_DIM), dtype=torch.float32, device=dev),
            inc_flow=torch.zeros((0,), dtype=torch.long, device=dev),
            inc_slot=torch.zeros((0,), dtype=torch.long, device=dev),
            inc_edge=torch.zeros((0,), dtype=torch.long, device=dev),
            num_flows=num_flows,
            max_slots=max_slots,
            num_edges=0,
        )

    cand_paths = batch["candidate_paths"]

    # Map active edge telemetry from critic snapshot using packed integer keys (u << 20 | v).
    critic = batch.get("critic") or {}
    edge_stats: dict[int, tuple[float, float, float]] = {}
    for row in critic.get("active_edges", ()):
        u, v, util, occ, drp = row
        edge_stats[(int(u) << 20) | int(v)] = (float(util), float(occ), float(drp))

    # Build deduplicated sparse edge vocabulary & incidence list E_PR over valid/current slots.
    edge_to_idx: dict[int, int] = {}
    inc_f: list[int] = []
    inc_s: list[int] = []
    inc_e: list[int] = []
    installed_load: list[float] = []
    cand_count: list[int] = []
    installed_count: list[int] = []

    edge_get = edge_to_idx.get
    inc_f_app = inc_f.append
    inc_s_app = inc_s.append
    inc_e_app = inc_e.append

    for fi in range(num_flows):
        slots = cand_paths[fi]
        cur_k = int(ks_np[fi])
        rf = float(flow_rates_np[fi])
        vm_row = vm_np[fi]
        n_s = min(len(slots), max_slots)
        for si in range(n_s):
            is_cur = (si == cur_k)
            if not is_cur and not vm_row[si]:
                continue
            path = slots[si]
            plen = len(path)
            if plen < 2:
                continue
            prev = path[0]
            for j in range(1, plen):
                nxt = path[j]
                ekey = (prev << 20) | nxt
                prev = nxt
                eidx = edge_get(ekey)
                if eidx is None:
                    eidx = len(edge_to_idx)
                    edge_to_idx[ekey] = eidx
                    installed_load.append(0.0)
                    cand_count.append(0)
                    installed_count.append(0)
                inc_f_app(fi)
                inc_s_app(si)
                inc_e_app(eidx)
                cand_count[eidx] += 1
                if is_cur:
                    installed_load[eidx] += rf
                    installed_count[eidx] += 1

    num_edges = len(edge_to_idx)
    if num_edges > 0:
        edge_x_np = np.zeros((num_edges, RESOURCE_FEAT_DIM), dtype=np.float32)
        stats_get = edge_stats.get
        for ekey, eidx in edge_to_idx.items():
            st_e = stats_get(ekey)
            if st_e is not None:
                edge_x_np[eidx, 0] = min(4.0, st_e[0])
                edge_x_np[eidx, 1] = min(4.0, st_e[1])
                edge_x_np[eidx, 2] = min(4.0, st_e[2])
            edge_x_np[eidx, 3] = min(4.0, installed_load[eidx])
            edge_x_np[eidx, 4] = min(4.0, cand_count[eidx] / 16.0)
            edge_x_np[eidx, 5] = min(4.0, installed_count[eidx] / 8.0)
    else:
        edge_x_np = np.zeros((0, RESOURCE_FEAT_DIM), dtype=np.float32)

    return PrivilegedCriticState(
        flow_x=torch.as_tensor(fx_np, dtype=torch.float32, device=dev),
        path_x=torch.as_tensor(px_np, dtype=torch.float32, device=dev),
        valid=torch.as_tensor(vm_np, dtype=torch.bool, device=dev),
        keep_slot=torch.as_tensor(ks_np, dtype=torch.long, device=dev),
        flow_rates=torch.as_tensor(flow_rates_np, dtype=torch.float32, device=dev),
        edge_x=torch.as_tensor(edge_x_np, dtype=torch.float32, device=dev),
        inc_flow=torch.as_tensor(inc_f, dtype=torch.long, device=dev),
        inc_slot=torch.as_tensor(inc_s, dtype=torch.long, device=dev),
        inc_edge=torch.as_tensor(inc_e, dtype=torch.long, device=dev),
        num_flows=num_flows,
        max_slots=max_slots,
        num_edges=num_edges,
    )


class HeteroResourceCritic(nn.Module):
    """2-round sparse resource-competition Hetero-GNN Critic (Section 4.4)."""

    def __init__(self, hidden_dim: int = 64, rounds: int = 2) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rounds = int(rounds)

        self.flow_init = nn.Sequential(
            _ortho_linear(CORRIDOR_FLOW_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.path_init = nn.Sequential(
            _ortho_linear(CORRIDOR_PATH_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.edge_init = nn.Sequential(
            _ortho_linear(RESOURCE_FEAT_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )

        self.msg_pr = nn.ModuleList()
        self.upd_r = nn.ModuleList()
        self.ln_r = nn.ModuleList()
        self.upd_p = nn.ModuleList()
        self.ln_p = nn.ModuleList()
        self.upd_f = nn.ModuleList()
        self.ln_f = nn.ModuleList()

        H = self.hidden_dim
        for _ in range(self.rounds):
            self.msg_pr.append(nn.Sequential(_ortho_linear(2 * H + 2, H), nn.SiLU()))
            self.upd_r.append(nn.Sequential(_ortho_linear(2 * H, H), nn.SiLU(), _ortho_linear(H, H)))
            self.ln_r.append(nn.LayerNorm(H))
            self.upd_p.append(nn.Sequential(_ortho_linear(3 * H, H), nn.SiLU(), _ortho_linear(H, H)))
            self.ln_p.append(nn.LayerNorm(H))
            self.upd_f.append(nn.Sequential(_ortho_linear(3 * H, H), nn.SiLU(), _ortho_linear(H, H)))
            self.ln_f.append(nn.LayerNorm(H))

        self.value_head = nn.Sequential(
            _ortho_linear(3 * H, H),
            nn.LayerNorm(H),
            nn.SiLU(),
            _ortho_linear(H, 1, gain=1.0),
        )

    def encode(
        self, state: PrivilegedCriticState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 2-round hetero message passing; return (v_scalar, h_f [F,H], h_p [F,M,H], h_e [E,H])."""
        H = self.hidden_dim
        dev = state.flow_x.device
        if state.num_flows == 0:
            zero = torch.zeros((), dtype=torch.float32, device=dev)
            return (
                zero,
                torch.zeros((0, H), dtype=torch.float32, device=dev),
                torch.zeros((0, state.max_slots, H), dtype=torch.float32, device=dev),
                torch.zeros((0, H), dtype=torch.float32, device=dev),
            )

        F = state.num_flows
        M = state.max_slots
        E = state.num_edges

        h_f = self.flow_init(state.flow_x)   # [F, H]
        h_p = self.path_init(state.path_x)   # [F, M, H]
        h_e = self.edge_init(state.edge_x) if E > 0 else torch.zeros((0, H), dtype=torch.float32, device=dev)

        mask_f = state.valid.unsqueeze(-1).to(dtype=torch.float32)  # [F, M, 1]
        valid_cnt = mask_f.sum(dim=1).clamp(min=1.0)  # [F, 1]

        nnz = int(state.inc_edge.numel())
        if nnz > 0 and E > 0:
            flat_p_idx = state.inc_flow * M + state.inc_slot  # [NNZ]
            is_old_inc = (state.inc_slot == state.keep_slot[state.inc_flow]).to(dtype=torch.float32).unsqueeze(-1)
            rf_inc = state.flow_rates[state.inc_flow].unsqueeze(-1)
            # Count edges per (f, s) for mean aggregation
            edge_deg_p = torch.zeros((F * M, 1), dtype=torch.float32, device=dev)
            edge_deg_p.index_add_(0, flat_p_idx, torch.ones((nnz, 1), dtype=torch.float32, device=dev))
            edge_deg_p = edge_deg_p.clamp(min=1.0)
        else:
            flat_p_idx = None
            is_old_inc = None
            rf_inc = None
            edge_deg_p = None

        for r in range(self.rounds):
            if nnz > 0 and E > 0:
                h_p_flat = h_p.reshape(F * M, H)
                msg_in = torch.cat((h_p_flat[flat_p_idx], h_f[state.inc_flow], is_old_inc, rf_inc), dim=-1)
                msgs = self.msg_pr[r](msg_in)  # [NNZ, H]
                agg_e = torch.zeros((E, H), dtype=torch.float32, device=dev)
                agg_e.index_add_(0, state.inc_edge, msgs)
                h_e = self.ln_r[r](h_e + self.upd_r[r](torch.cat((h_e, agg_e), dim=-1)))

                gathered_e = h_e[state.inc_edge]  # [NNZ, H]
                p_sum = torch.zeros((F * M, H), dtype=torch.float32, device=dev)
                p_sum.index_add_(0, flat_p_idx, gathered_e)
                p_mean = (p_sum / edge_deg_p).reshape(F, M, H)

                p_max_flat = torch.full((F * M, H), -1e9, dtype=torch.float32, device=dev)
                p_max_flat.scatter_reduce_(
                    0,
                    flat_p_idx.unsqueeze(-1).expand(-1, H),
                    gathered_e,
                    reduce="amax",
                    include_self=True,
                )
                has_edge = (edge_deg_p > 0.0) & (p_max_flat > -1e8)
                p_max = torch.where(has_edge, p_max_flat, torch.zeros_like(p_max_flat)).reshape(F, M, H)
            else:
                p_mean = torch.zeros_like(h_p)
                p_max = torch.zeros_like(h_p)

            h_p = self.ln_p[r](h_p + self.upd_p[r](torch.cat((h_p, p_mean, p_max), dim=-1)))
            h_p = h_p * mask_f

            f_mean_p = (h_p * mask_f).sum(dim=1) / valid_cnt  # [F, H]
            safe_keep = state.keep_slot.clamp(min=0)
            f_old_p = h_p[torch.arange(F, device=dev), safe_keep]
            f_old_p = torch.where((state.keep_slot >= 0).unsqueeze(-1), f_old_p, f_mean_p)
            h_f = self.ln_f[r](h_f + self.upd_f[r](torch.cat((h_f, f_mean_p, f_old_p), dim=-1)))

        g_f = h_f.mean(dim=0)
        if E > 0:
            g_e_mean = h_e.mean(dim=0)
            g_e_max = h_e.max(dim=0).values
        else:
            g_e_mean = torch.zeros((H,), dtype=torch.float32, device=dev)
            g_e_max = torch.zeros((H,), dtype=torch.float32, device=dev)

        v_scalar = self.value_head(torch.cat((g_f, g_e_mean, g_e_max), dim=-1)).squeeze(-1)
        return v_scalar, h_f, h_p, h_e


class IndependentFlowCritic(nn.Module):
    """Simple C1 IPPO baseline critic (no hetero resource graph, per-flow local value)."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_linear(CORRIDOR_FLOW_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _ortho_linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _ortho_linear(hidden_dim, 1, gain=1.0),
        )

    def forward(self, flow_x: torch.Tensor) -> torch.Tensor:
        if flow_x.shape[0] == 0:
            return torch.zeros((), dtype=torch.float32, device=flow_x.device)
        return self.net(flow_x).squeeze(-1).mean()
