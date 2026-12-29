"""Stage 1B PR5: Sparse Heterogeneous Resource-Competition Graph & Centralized Critic.

Implements Section 4.4 of codex_wide_corridor_ctde_spec.md plus Codex Section 3
exact mathematical CPU acceleration (zero semantic change):
  1. Fast native zero-copy ingestion when C++ supplies pre-packed (edge_x, inc_flow, inc_slot, inc_edge).
  2. Per-candidate message evaluation (`msg_pr` evaluated ONCE per active (flow, slot) candidate
     instead of 35x per hop, then scatter-added to incident edges -> ~35x fewer Message MLP MACs!).
  3. Disjoint super-graph batching (`collate_critic_states` + `encode_batch`) executing B=32
     independent joint graphs in ONE vectorized forward+backward pass with zero cross-graph sharing.
"""
from __future__ import annotations

from collections.abc import Sequence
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
    edge_keys: torch.Tensor | None = None      # [E] int64 ((u << 20) | v)
    edge_history: torch.Tensor | None = None   # [E, 7] float32 completed window
    graph_context: torch.Tensor | None = None  # [1, 6] float32 causal context
    path_persist: torch.Tensor | None = None   # [F, M, 2] float32 [prev_p, is_incumbent]


@dataclass(frozen=True)
class BatchedCriticState:
    """Disjoint union super-graph of B independent joint-epoch PrivilegedCriticStates."""

    num_graphs: int
    max_slots: int
    total_flows: int
    total_edges: int
    flow_x: torch.Tensor          # [ΣF, 16]
    path_x: torch.Tensor          # [ΣF, M, 32]
    valid: torch.Tensor           # [ΣF, M] bool
    keep_slot: torch.Tensor       # [ΣF] int64
    flow_rates: torch.Tensor      # [ΣF] float32
    flow_graph: torch.Tensor      # [ΣF] int64 in 0..B-1
    flow_counts: torch.Tensor     # [B] int64
    edge_x: torch.Tensor          # [ΣE, 6] float32
    edge_graph: torch.Tensor      # [ΣE] int64 in 0..B-1
    edge_counts: torch.Tensor     # [B] int64
    inc_flow: torch.Tensor        # [ΣNNZ] int64 (global flow index)
    inc_slot: torch.Tensor        # [ΣNNZ] int64 (slot index in 0..M-1)
    inc_edge: torch.Tensor        # [ΣNNZ] int64 (global edge index)
    chosen_edge_load: torch.Tensor | None = None  # [ΣE] float32 when actions provided
    edge_keys: torch.Tensor | None = None         # [ΣE] int64
    edge_history: torch.Tensor | None = None      # [ΣE, 7] float32
    graph_context: torch.Tensor | None = None     # [B, 6] float32
    path_persist: torch.Tensor | None = None      # [ΣF, M, 2] float32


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

    # Optional v2 persistence conditioning [prev_p, is_incumbent] (strictly causal).
    path_persist_t: torch.Tensor | None = None
    if "prev_p" in batch and num_flows > 0 and max_slots > 0:
        pp = np.asarray(batch["prev_p"], dtype=np.float32)
        inc = np.zeros((num_flows, max_slots), dtype=np.float32)
        valid_ks = (ks_np >= 0) & (ks_np < max_slots)
        if np.any(valid_ks):
            inc[np.flatnonzero(valid_ks), ks_np[valid_ks]] = 1.0
        path_persist_t = torch.as_tensor(np.stack((pp, inc), axis=-1), dtype=torch.float32, device=dev)

    graph_ctx_t: torch.Tensor | None = None
    if "graph_context" in batch and batch["graph_context"] is not None:
        gc = np.asarray(batch["graph_context"], dtype=np.float32).reshape(1, 6)
        graph_ctx_t = torch.as_tensor(gc, dtype=torch.float32, device=dev)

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
            edge_keys=torch.zeros((0,), dtype=torch.long, device=dev),
            edge_history=torch.zeros((0, 7), dtype=torch.float32, device=dev) if "edge_history_map" in batch else None,
            graph_context=graph_ctx_t,
            path_persist=path_persist_t,
        )

    critic = batch.get("critic") or {}
    eh_map: dict[int, np.ndarray] | None = batch.get("edge_history_map")

    # Fast native path: C++ corridor_batch_to_py already packed exact sparse incidence arrays!
    if "inc_edge" in critic and "edge_x" in critic:
        ex_np = np.asarray(critic["edge_x"], dtype=np.float32)
        if ex_np.ndim != 2 or ex_np.shape[1] != RESOURCE_FEAT_DIM:
            ex_np = ex_np.reshape((-1, RESOURCE_FEAT_DIM))
        inc_f_np = np.asarray(critic["inc_flow"], dtype=np.int64)
        inc_s_np = np.asarray(critic["inc_slot"], dtype=np.int64)
        inc_e_np = np.asarray(critic["inc_edge"], dtype=np.int64)
        ek_t: torch.Tensor | None = None
        eh_t: torch.Tensor | None = None
        if "edge_keys" in critic:
            ek_np = np.asarray(critic["edge_keys"], dtype=np.int64)
            ek_t = torch.as_tensor(ek_np, dtype=torch.long, device=dev)
            if eh_map is not None:
                eh_np = np.zeros((ek_np.shape[0], 7), dtype=np.float32)
                for ei, k_val in enumerate(ek_np.tolist()):
                    row_h = eh_map.get(int(k_val))
                    if row_h is not None:
                        eh_np[ei] = row_h
                eh_t = torch.as_tensor(eh_np, dtype=torch.float32, device=dev)
        return PrivilegedCriticState(
            flow_x=torch.as_tensor(fx_np, dtype=torch.float32, device=dev),
            path_x=torch.as_tensor(px_np, dtype=torch.float32, device=dev),
            valid=torch.as_tensor(vm_np, dtype=torch.bool, device=dev),
            keep_slot=torch.as_tensor(ks_np, dtype=torch.long, device=dev),
            flow_rates=torch.as_tensor(flow_rates_np, dtype=torch.float32, device=dev),
            edge_x=torch.as_tensor(ex_np, dtype=torch.float32, device=dev),
            inc_flow=torch.as_tensor(inc_f_np, dtype=torch.long, device=dev),
            inc_slot=torch.as_tensor(inc_s_np, dtype=torch.long, device=dev),
            inc_edge=torch.as_tensor(inc_e_np, dtype=torch.long, device=dev),
            num_flows=num_flows,
            max_slots=max_slots,
            num_edges=int(ex_np.shape[0]),
            edge_keys=ek_t,
            edge_history=eh_t,
            graph_context=graph_ctx_t,
            path_persist=path_persist_t,
        )

    # Reference Python path (used by synthetic unit tests).
    cand_paths = batch["candidate_paths"]
    edge_stats: dict[int, tuple[float, float, float]] = {}
    for row in critic.get("active_edges", ()):
        u, v, util, occ, drp = row
        edge_stats[(int(u) << 20) | int(v)] = (float(util), float(occ), float(drp))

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
    ek_list = [0] * num_edges
    if num_edges > 0:
        edge_x_np = np.zeros((num_edges, RESOURCE_FEAT_DIM), dtype=np.float32)
        stats_get = edge_stats.get
        for ekey, eidx in edge_to_idx.items():
            ek_list[eidx] = ekey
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

    eh_t = None
    if eh_map is not None:
        eh_np = np.zeros((num_edges, 7), dtype=np.float32)
        for ei, k_val in enumerate(ek_list):
            row_h = eh_map.get(int(k_val))
            if row_h is not None:
                eh_np[ei] = row_h
        eh_t = torch.as_tensor(eh_np, dtype=torch.float32, device=dev)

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
        edge_keys=torch.as_tensor(ek_list, dtype=torch.long, device=dev),
        edge_history=eh_t,
        graph_context=graph_ctx_t,
        path_persist=path_persist_t,
    )


def collate_critic_states(
    states: Sequence[PrivilegedCriticState],
    actions_list: Sequence[torch.Tensor] | None = None,
) -> BatchedCriticState:
    """Collate B independent PrivilegedCriticStates into one disjoint union super-graph."""
    B = len(states)
    if B == 0:
        raise ValueError("collate_critic_states requires at least one state")
    dev = states[0].flow_x.device
    max_m = max(st.max_slots for st in states)

    fx_parts: list[torch.Tensor] = []
    px_parts: list[torch.Tensor] = []
    vm_parts: list[torch.Tensor] = []
    ks_parts: list[torch.Tensor] = []
    fr_parts: list[torch.Tensor] = []
    fg_parts: list[torch.Tensor] = []
    f_counts: list[int] = []

    ex_parts: list[torch.Tensor] = []
    eg_parts: list[torch.Tensor] = []
    e_counts: list[int] = []
    ek_parts: list[torch.Tensor] = []
    eh_parts: list[torch.Tensor] = []
    gc_parts: list[torch.Tensor] = []
    pp_parts: list[torch.Tensor] = []
    has_ek = any(st.edge_keys is not None for st in states)
    has_eh = any(st.edge_history is not None for st in states)
    has_gc = any(st.graph_context is not None for st in states)
    has_pp = any(st.path_persist is not None for st in states)

    inc_f_parts: list[torch.Tensor] = []
    inc_s_parts: list[torch.Tensor] = []
    inc_e_parts: list[torch.Tensor] = []

    f_off = 0
    e_off = 0
    for gi, st in enumerate(states):
        nf = st.num_flows
        ne = st.num_edges
        f_counts.append(nf)
        e_counts.append(ne)
        if has_gc:
            gc_parts.append(
                st.graph_context if st.graph_context is not None else torch.zeros((1, 6), dtype=torch.float32, device=dev)
            )
        if nf > 0:
            fx_parts.append(st.flow_x)
            if st.max_slots == max_m:
                px_parts.append(st.path_x)
                vm_parts.append(st.valid)
                if has_pp:
                    pp_parts.append(
                        st.path_persist if st.path_persist is not None
                        else torch.zeros((nf, max_m, 2), dtype=torch.float32, device=dev)
                    )
            else:
                pad_m = max_m - st.max_slots
                px_pad = torch.zeros((nf, pad_m, CORRIDOR_PATH_DIM), dtype=st.path_x.dtype, device=dev)
                vm_pad = torch.zeros((nf, pad_m), dtype=torch.bool, device=dev)
                px_parts.append(torch.cat((st.path_x, px_pad), dim=1))
                vm_parts.append(torch.cat((st.valid, vm_pad), dim=1))
                if has_pp:
                    base_pp = (
                        st.path_persist if st.path_persist is not None
                        else torch.zeros((nf, st.max_slots, 2), dtype=torch.float32, device=dev)
                    )
                    pp_pad = torch.zeros((nf, pad_m, 2), dtype=torch.float32, device=dev)
                    pp_parts.append(torch.cat((base_pp, pp_pad), dim=1))
            ks_parts.append(st.keep_slot)
            fr_parts.append(st.flow_rates)
            fg_parts.append(torch.full((nf,), gi, dtype=torch.long, device=dev))
        if ne > 0:
            ex_parts.append(st.edge_x)
            eg_parts.append(torch.full((ne,), gi, dtype=torch.long, device=dev))
            if has_ek:
                ek_parts.append(
                    st.edge_keys if st.edge_keys is not None else torch.zeros((ne,), dtype=torch.long, device=dev)
                )
            if has_eh:
                eh_parts.append(
                    st.edge_history if st.edge_history is not None else torch.zeros((ne, 7), dtype=torch.float32, device=dev)
                )
        if st.inc_edge.numel() > 0:
            inc_f_parts.append(st.inc_flow + f_off)
            inc_s_parts.append(st.inc_slot)
            inc_e_parts.append(st.inc_edge + e_off)
        f_off += nf
        e_off += ne

    flow_x = torch.cat(fx_parts, dim=0) if fx_parts else torch.zeros((0, CORRIDOR_FLOW_DIM), dtype=torch.float32, device=dev)
    path_x = torch.cat(px_parts, dim=0) if px_parts else torch.zeros((0, max_m, CORRIDOR_PATH_DIM), dtype=torch.float32, device=dev)
    valid = torch.cat(vm_parts, dim=0) if vm_parts else torch.zeros((0, max_m), dtype=torch.bool, device=dev)
    keep_slot = torch.cat(ks_parts, dim=0) if ks_parts else torch.zeros((0,), dtype=torch.long, device=dev)
    flow_rates = torch.cat(fr_parts, dim=0) if fr_parts else torch.zeros((0,), dtype=torch.float32, device=dev)
    flow_graph = torch.cat(fg_parts, dim=0) if fg_parts else torch.zeros((0,), dtype=torch.long, device=dev)

    edge_x = torch.cat(ex_parts, dim=0) if ex_parts else torch.zeros((0, RESOURCE_FEAT_DIM), dtype=torch.float32, device=dev)
    edge_graph = torch.cat(eg_parts, dim=0) if eg_parts else torch.zeros((0,), dtype=torch.long, device=dev)

    inc_flow = torch.cat(inc_f_parts, dim=0) if inc_f_parts else torch.zeros((0,), dtype=torch.long, device=dev)
    inc_slot = torch.cat(inc_s_parts, dim=0) if inc_s_parts else torch.zeros((0,), dtype=torch.long, device=dev)
    inc_edge = torch.cat(inc_e_parts, dim=0) if inc_e_parts else torch.zeros((0,), dtype=torch.long, device=dev)

    chosen_load: torch.Tensor | None = None
    if actions_list is not None:
        all_act = torch.cat(list(actions_list), dim=0) if f_off > 0 else torch.zeros((0,), dtype=torch.long, device=dev)
        chosen_load = torch.zeros((e_off,), dtype=torch.float32, device=dev)
        if e_off > 0 and inc_edge.numel() > 0:
            chosen_mask = inc_slot == all_act[inc_flow]
            if bool(chosen_mask.any()):
                chosen_load.index_add_(0, inc_edge[chosen_mask], flow_rates[inc_flow[chosen_mask]])

    return BatchedCriticState(
        num_graphs=B,
        max_slots=max_m,
        total_flows=f_off,
        total_edges=e_off,
        flow_x=flow_x,
        path_x=path_x,
        valid=valid,
        keep_slot=keep_slot,
        flow_rates=flow_rates,
        flow_graph=flow_graph,
        flow_counts=torch.tensor(f_counts, dtype=torch.long, device=dev),
        edge_x=edge_x,
        edge_graph=edge_graph,
        edge_counts=torch.tensor(e_counts, dtype=torch.long, device=dev),
        inc_flow=inc_flow,
        inc_slot=inc_slot,
        inc_edge=inc_edge,
        chosen_edge_load=chosen_load,
        edge_keys=(torch.cat(ek_parts, dim=0) if ek_parts else torch.zeros((0,), dtype=torch.long, device=dev)) if has_ek else None,
        edge_history=(torch.cat(eh_parts, dim=0) if eh_parts else torch.zeros((0, 7), dtype=torch.float32, device=dev)) if has_eh else None,
        graph_context=torch.cat(gc_parts, dim=0) if has_gc else None,
        path_persist=(torch.cat(pp_parts, dim=0) if pp_parts else torch.zeros((0, max_m, 2), dtype=torch.float32, device=dev)) if has_pp else None,
    )


class HeteroResourceCritic(nn.Module):
    """2-round sparse resource-competition Hetero-GNN Critic (Section 4.4 + Section 3 speedup)."""

    def __init__(self, hidden_dim: int = 64, rounds: int = 2, *, v2_context: bool = False) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rounds = int(rounds)
        self.v2_context = bool(v2_context)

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
        if self.v2_context:
            self.edge_hist_proj = nn.Linear(7, H, bias=False)
            self.ctx_proj = nn.Linear(6, H, bias=False)
            self.path_persist_proj = nn.Linear(2, H, bias=False)
            nn.init.orthogonal_(self.edge_hist_proj.weight)
            nn.init.orthogonal_(self.ctx_proj.weight)
            nn.init.orthogonal_(self.path_persist_proj.weight)
        else:
            self.edge_hist_proj = None
            self.ctx_proj = None
            self.path_persist_proj = None

    def encode_batch(
        self, batch: BatchedCriticState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run batched 2-round hetero message passing over B disjoint graphs in ONE pass!

        Evaluates msg_pr[r] ONCE per active (flow, slot) candidate (~35x fewer MACs than
        evaluating per-hop) while remaining mathematically identical to per-hop evaluation.

        Returns (v_vec [B], h_f [ΣF, H], h_p [ΣF, M, H], h_e [ΣE, H]).
        """
        H = self.hidden_dim
        B = batch.num_graphs
        F = batch.total_flows
        M = batch.max_slots
        E = batch.total_edges
        dev = batch.flow_x.device

        if F == 0:
            return (
                torch.zeros((B,), dtype=torch.float32, device=dev),
                torch.zeros((0, H), dtype=torch.float32, device=dev),
                torch.zeros((0, M, H), dtype=torch.float32, device=dev),
                torch.zeros((0, H), dtype=torch.float32, device=dev),
            )

        h_f = self.flow_init(batch.flow_x)
        h_p = self.path_init(batch.path_x)
        h_e = self.edge_init(batch.edge_x) if E > 0 else torch.zeros((0, H), dtype=torch.float32, device=dev)
        if self.v2_context:
            if self.edge_hist_proj is not None and batch.edge_history is not None and E > 0:
                h_e = h_e + self.edge_hist_proj(batch.edge_history)
            if self.ctx_proj is not None and batch.graph_context is not None and F > 0:
                h_f = h_f + self.ctx_proj(batch.graph_context)[batch.flow_graph]
            if self.path_persist_proj is not None and batch.path_persist is not None and F > 0:
                h_p = h_p + self.path_persist_proj(batch.path_persist)

        mask_f = batch.valid.unsqueeze(-1).to(dtype=torch.float32)
        valid_cnt = mask_f.sum(dim=1).clamp(min=1.0)
        f_arange = torch.arange(F, device=dev)

        nnz = int(batch.inc_edge.numel())
        if nnz > 0 and E > 0:
            flat_p_idx = batch.inc_flow * M + batch.inc_slot  # [NNZ]
            # Identify unique active (flow, slot) candidates once (~35x smaller than NNZ!).
            unique_p, inv_p = torch.unique(flat_p_idx, return_inverse=True)
            u_flow = torch.div(unique_p, M, rounding_mode="floor")
            u_slot = unique_p % M
            u_is_old = (u_slot == batch.keep_slot[u_flow]).to(dtype=torch.float32).unsqueeze(-1)
            u_rate = batch.flow_rates[u_flow].unsqueeze(-1)

            edge_deg_p = torch.zeros((F * M, 1), dtype=torch.float32, device=dev)
            edge_deg_p.index_add_(0, flat_p_idx, torch.ones((nnz, 1), dtype=torch.float32, device=dev))
            has_edge_p = edge_deg_p > 0.0
            edge_deg_safe = edge_deg_p.clamp(min=1.0)
            flat_p_exp = flat_p_idx.unsqueeze(-1).expand(-1, H)
        else:
            flat_p_idx = None
            unique_p = None
            inv_p = None
            u_flow = None
            u_is_old = None
            u_rate = None
            has_edge_p = None
            edge_deg_safe = None
            flat_p_exp = None

        for r in range(self.rounds):
            if nnz > 0 and E > 0:
                h_p_flat = h_p.reshape(F * M, H)
                # Exact Section 3.1 optimization: run msg_pr ONCE per unique candidate, then scatter to edges!
                p_msg_in = torch.cat((h_p_flat[unique_p], h_f[u_flow], u_is_old, u_rate), dim=-1)
                p_msgs = self.msg_pr[r](p_msg_in)  # [P_unique, H]
                agg_e = torch.zeros((E, H), dtype=torch.float32, device=dev)
                agg_e.index_add_(0, batch.inc_edge, p_msgs[inv_p])
                h_e = self.ln_r[r](h_e + self.upd_r[r](torch.cat((h_e, agg_e), dim=-1)))

                gathered_e = h_e[batch.inc_edge]
                p_sum = torch.zeros((F * M, H), dtype=torch.float32, device=dev)
                p_sum.index_add_(0, flat_p_idx, gathered_e)
                p_mean = (p_sum / edge_deg_safe).reshape(F, M, H)

                p_max_flat = torch.full((F * M, H), -1e9, dtype=torch.float32, device=dev)
                p_max_flat.scatter_reduce_(0, flat_p_exp, gathered_e, reduce="amax", include_self=True)
                p_max = torch.where(has_edge_p & (p_max_flat > -1e8), p_max_flat, torch.zeros_like(p_max_flat)).reshape(F, M, H)
            else:
                p_mean = torch.zeros_like(h_p)
                p_max = torch.zeros_like(h_p)

            h_p = self.ln_p[r](h_p + self.upd_p[r](torch.cat((h_p, p_mean, p_max), dim=-1)))
            h_p = h_p * mask_f

            f_mean_p = (h_p * mask_f).sum(dim=1) / valid_cnt
            safe_keep = batch.keep_slot.clamp(min=0, max=max(0, M - 1))
            f_old_p = h_p[f_arange, safe_keep]
            f_old_p = torch.where((batch.keep_slot >= 0).unsqueeze(-1), f_old_p, f_mean_p)
            h_f = self.ln_f[r](h_f + self.upd_f[r](torch.cat((h_f, f_mean_p, f_old_p), dim=-1)))

        # Segmented global pooling per graph b in 0..B-1 (strictly zero cross-graph leakage!).
        g_f_sum = torch.zeros((B, H), dtype=torch.float32, device=dev)
        g_f_sum.index_add_(0, batch.flow_graph, h_f)
        g_f = g_f_sum / batch.flow_counts.clamp(min=1).unsqueeze(-1).to(dtype=torch.float32)

        if E > 0:
            g_e_sum = torch.zeros((B, H), dtype=torch.float32, device=dev)
            g_e_sum.index_add_(0, batch.edge_graph, h_e)
            has_e = (batch.edge_counts > 0).unsqueeze(-1)
            g_e_mean = torch.where(
                has_e,
                g_e_sum / batch.edge_counts.clamp(min=1).unsqueeze(-1).to(dtype=torch.float32),
                torch.zeros((B, H), dtype=torch.float32, device=dev),
            )
            # Exact per-graph torch.max(dim=0) preserves first-index tie-breaking gradient semantics!
            zero_h = torch.zeros((H,), dtype=torch.float32, device=dev)
            splits = h_e.split(batch.edge_counts.tolist(), dim=0)
            g_e_max = torch.stack(
                [seg.max(dim=0).values if seg.shape[0] > 0 else zero_h for seg in splits],
                dim=0,
            )
        else:
            g_e_mean = torch.zeros((B, H), dtype=torch.float32, device=dev)
            g_e_max = torch.zeros((B, H), dtype=torch.float32, device=dev)

        v_vec = self.value_head(torch.cat((g_f, g_e_mean, g_e_max), dim=-1)).squeeze(-1)  # [B]
        v_vec = torch.where(batch.flow_counts > 0, v_vec, torch.zeros_like(v_vec))
        return v_vec, h_f, h_p, h_e

    def encode(
        self, state: PrivilegedCriticState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-graph convenience wrapper (numerically identical to encode_batch)."""
        v_vec, h_f, h_p, h_e = self.encode_batch(collate_critic_states([state]))
        return v_vec[0], h_f, h_p, h_e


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

    def forward_batch(self, batch: BatchedCriticState) -> torch.Tensor:
        B = batch.num_graphs
        dev = batch.flow_x.device
        if batch.total_flows == 0:
            return torch.zeros((B,), dtype=torch.float32, device=dev)
        per_f = self.net(batch.flow_x).squeeze(-1)
        g_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
        g_sum.index_add_(0, batch.flow_graph, per_f)
        out = g_sum / batch.flow_counts.clamp(min=1).to(dtype=torch.float32)
        return torch.where(batch.flow_counts > 0, out, torch.zeros_like(out))
