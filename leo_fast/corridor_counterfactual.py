"""Stage 1B PR5: Incremental O(FKH) Per-Flow COMA Counterfactual Credit Assignment.

Implements Section 4.7 of codex_wide_corridor_ctde_spec.md plus Codex Section 1.4 & 3.2:
  Q_w(S, a) = V_psi(S) + sum_e [g_w(h_e, L_e(a)) - g_w(h_e, 0)] + sum_f q_w(h_f, h_{f, a_f})
  b_f(S, a_{-f}) = sum_k pi_old(k | o_f) * Q_w(S, (a_{-f}, k))
  A_f^{CF} = Q_w(S, a) - b_f(S, a_{-f})
  tilde_A_f = G_n^lambda - [(1 - alpha) * V_psi(S_n) + alpha * stopgrad(b_f(S_n, a_{-f}))]

Key engineering upgrades:
- Near-zero residual initialization + zero-load centering (g_w(h_e, L) - g_w(h_e, 0)) so initial
  Q_w(S, a) starts cleanly anchored at V_psi(S) without large random sum-over-edges offsets!
- Dedicated `joint_q_only_batch(batch, v_vec, h_f, h_p, h_e, actions)` for PPO critic updates:
  skips all counterfactual baseline computations and Actor probability forwards inside PPO!
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .corridor_graph import BatchedCriticState, PrivilegedCriticState


def _ortho_linear(in_dim: int, out_dim: int, gain: float = 1.4142135623730951) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class IncrementalComaHead(nn.Module):
    """Exact incremental resource-value COMA head for shared-corridor credit assignment."""

    def __init__(self, hidden_dim: int = 64, *, v2_heads: bool = False) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.v2_heads = bool(v2_heads)
        # Edge nonlinear congestion-value contribution g_w(h_e, L_e), near-zero init final layer.
        self.edge_load_val = nn.Sequential(
            _ortho_linear(self.hidden_dim + 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, 1, gain=0.01),
        )
        # Per-flow candidate quality contribution q_w(h_f, h_{f,k}), near-zero init final layer.
        self.flow_cand_val = nn.Sequential(
            _ortho_linear(2 * self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, 1, gain=0.01),
        )
        if self.v2_heads:
            # Dense factual auxiliary heads (8 per-decision fate channels, 7 per-edge window channels).
            self.flow_out = nn.Sequential(
                _ortho_linear(2 * self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                _ortho_linear(self.hidden_dim, 8, gain=0.01),
            )
            self.edge_out = nn.Sequential(
                _ortho_linear(self.hidden_dim + 2, self.hidden_dim),
                nn.SiLU(),
                _ortho_linear(self.hidden_dim, 7, gain=0.01),
            )
        else:
            self.flow_out = None
            self.edge_out = None

    def _eval_g_raw(self, h_e: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        overload = torch.relu(load - 0.85).pow(2)
        inp = torch.cat((h_e, load.unsqueeze(-1), overload.unsqueeze(-1)), dim=-1)
        return self.edge_load_val(inp).squeeze(-1)

    def _eval_g(self, h_e: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        """Centered marginal edge load value: g_w(h_e, L) - g_w(h_e, 0).

        Ensures zero-load edges contribute identically 0.0 and removes large action-independent
        sum-over-edges offsets from Q_w(S, a) - V_psi(S)!
        """
        zeros = torch.zeros_like(load)
        return self._eval_g_raw(h_e, load) - self._eval_g_raw(h_e, zeros)

    def joint_q_only_batch(
        self,
        batch: BatchedCriticState,
        v_vec: torch.Tensor,
        h_f: torch.Tensor,
        h_p: torch.Tensor,
        h_e: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Fast batched Q_w(S_b, a_b) for PPO critic loss ONLY (skips all counterfactual work!)."""
        B = batch.num_graphs
        F = batch.total_flows
        E = batch.total_edges
        dev = v_vec.device
        out = v_vec.detach().clone()
        if F == 0:
            return out

        f_idx = torch.arange(F, device=dev)
        h_sel = h_p[f_idx, actions]  # [ΣF, H]
        q_sel = self.flow_cand_val(torch.cat((h_f, h_sel), dim=-1)).squeeze(-1)
        q_sel = q_sel * batch.valid[f_idx, actions].to(dtype=torch.float32)
        q_graph = torch.zeros((B,), dtype=torch.float32, device=dev)
        q_graph.index_add_(0, batch.flow_graph, q_sel)
        out = out + q_graph

        if E > 0:
            if batch.chosen_edge_load is not None:
                L_e = batch.chosen_edge_load
            else:
                L_e = torch.zeros((E,), dtype=torch.float32, device=dev)
                if batch.inc_edge.numel() > 0:
                    chosen_mask = batch.inc_slot == actions[batch.inc_flow]
                    if bool(chosen_mask.any()):
                        L_e.index_add_(0, batch.inc_edge[chosen_mask], batch.flow_rates[batch.inc_flow[chosen_mask]])
            g_sel = self._eval_g(h_e, L_e)
            g_graph = torch.zeros((B,), dtype=torch.float32, device=dev)
            g_graph.index_add_(0, batch.edge_graph, g_sel)
            out = out + g_graph

        return out

    def all_action_differences(
        self,
        state: PrivilegedCriticState | BatchedCriticState,
        v: torch.Tensor,
        h_f: torch.Tensor,
        h_p: torch.Tensor,
        h_e: torch.Tensor,
        actions: torch.Tensor,
        ref_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact reference-centered all-action marginal differences D_hat[F, M].

        Evaluates Q(S, (k, a_{-i})) - Q(S, (o_i, a_{-i})) for every flow i and valid candidate k
        in O(NNZ) sparse work, canceling v and shared edges identically so D_hat[i, o_i] == 0.0.
        """
        _ = v
        F, M = state.valid.shape
        if F == 0:
            return h_f.new_zeros((0, M))
        if actions.shape != (F,) or ref_actions.shape != (F,):
            raise ValueError(f"actions/ref_actions must have shape ({F},)")
        if actions.dtype not in (torch.int32, torch.int64) or ref_actions.dtype not in (torch.int32, torch.int64):
            raise ValueError("actions and ref_actions must be integer tensors")
        act = actions.long()
        ref = ref_actions.long()
        if ((act < 0) | (act >= M) | (ref < 0) | (ref >= M)).any():
            raise ValueError("actions/ref_actions out of slot range")
        f_idx = torch.arange(F, device=h_f.device)
        if not bool(state.valid[f_idx, act].all()) or not bool(state.valid[f_idx, ref].all()):
            raise ValueError("actions and ref_actions must select valid slots")

        q = self.flow_cand_val(torch.cat((h_f[:, None, :].expand(-1, M, -1), h_p), dim=-1)).squeeze(-1)
        i, k, e = state.inc_flow, state.inc_slot, state.inc_edge
        if e.numel() > 0:
            E = int(h_e.shape[0])
            triples = (i.long() * M + k.long()) * E + e.long()
            if torch.unique(triples).numel() != e.numel():
                raise ValueError("duplicate (flow, slot, edge) incidence")
            rf = state.flow_rates[i].to(dtype=h_e.dtype)
            own = rf * (k == act[i]).to(dtype=rf.dtype)
            L = rf.new_zeros(E).index_add_(0, e, own)
            keys, rev = torch.unique(i * E + e, sorted=True, return_inverse=True)
            u = keys.remainder(E)
            ri = state.flow_rates[torch.div(keys, E, rounding_mode="floor")].to(dtype=h_e.dtype)
            self_load = rf.new_zeros(keys.numel()).index_add_(0, rev, own)
            base = (L[u] - self_load).clamp_min(0.0)
            marginal = self._eval_g_raw(h_e[u], base + ri) - self._eval_g_raw(h_e[u], base)
            add = q.new_zeros(F * M).index_add_(0, i * M + k, marginal[rev])
            q = q + add.reshape(F, M)
        diff = q - q.gather(1, ref[:, None])
        return diff.masked_fill(~state.valid, 0.0)

    def factual_predictions(
        self,
        state: PrivilegedCriticState | BatchedCriticState,
        h_f: torch.Tensor,
        h_p: torch.Tensor,
        h_e: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict standardized factual per-decision (8) and per-edge (7) outcomes."""
        if not self.v2_heads or self.flow_out is None or self.edge_out is None:
            raise ValueError("factual_predictions requires v2_heads=True")
        F = int(h_f.shape[0])
        E = int(h_e.shape[0])
        dev = h_f.device
        if F > 0:
            f_idx = torch.arange(F, device=dev)
            h_sel = h_p[f_idx, actions.long()]
            flow_pred = self.flow_out(torch.cat((h_f, h_sel), dim=-1))
        else:
            flow_pred = h_f.new_zeros((0, 8))
        if E > 0:
            L = h_e.new_zeros((E,))
            if state.inc_edge.numel() > 0:
                chosen_mask = state.inc_slot == actions.long()[state.inc_flow]
                if bool(chosen_mask.any()):
                    L.index_add_(0, state.inc_edge[chosen_mask], state.flow_rates[state.inc_flow[chosen_mask]].to(h_e.dtype))
            overload = torch.relu(L - 0.85).pow(2)
            edge_pred = self.edge_out(torch.cat((h_e, L.unsqueeze(-1), overload.unsqueeze(-1)), dim=-1))
        else:
            edge_pred = h_e.new_zeros((0, 7))
        return flow_pred, edge_pred

    def joint_q_and_counterfactual_baselines(
        self,
        state: PrivilegedCriticState,
        v_scalar: torch.Tensor,
        h_f: torch.Tensor,
        h_p: torch.Tensor,
        h_e: torch.Tensor,
        actions: torch.Tensor,
        probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact Q_w(S, a) and per-flow full-K COMA baselines b_f(S, a_{-f}).

        Args:
            actions: [F] int64 chosen candidate slots.
            probs:   [F, M] float32 masked action probabilities pi(k | o_f).
        Returns:
            q_joint:    scalar tensor Q_w(S, a)
            baselines:  [F] tensor b_f(S, a_{-f})
            cf_adv:     [F] tensor Q_w(S, a) - b_f(S, a_{-f})
        """
        F = state.num_flows
        M = state.max_slots
        E = state.num_edges
        dev = v_scalar.device
        if F == 0:
            empty = torch.zeros((0,), dtype=torch.float32, device=dev)
            return v_scalar, empty, empty

        h_f_exp = h_f.unsqueeze(1).expand(-1, M, -1)
        q_fk = self.flow_cand_val(torch.cat((h_f_exp, h_p), dim=-1)).squeeze(-1)
        q_fk = q_fk * state.valid.to(dtype=torch.float32)
        f_idx = torch.arange(F, device=dev)
        q_chosen = q_fk[f_idx, actions]

        if E == 0 or state.inc_edge.numel() == 0:
            q_joint = v_scalar + q_chosen.sum()
            exp_delta_q = (probs * (q_fk - q_chosen.unsqueeze(-1))).sum(dim=-1)
            baselines = q_joint + exp_delta_q
            return q_joint, baselines, q_joint - baselines

        chosen_mask = state.inc_slot == actions[state.inc_flow]
        L_e = torch.zeros((E,), dtype=torch.float32, device=dev)
        if bool(chosen_mask.any()):
            L_e.index_add_(0, state.inc_edge[chosen_mask], state.flow_rates[state.inc_flow[chosen_mask]])

        # Note: _eval_g_raw(h_e, 0) cancels identically in g(L ± r_f) - g(L), so we only subtract
        # g_zero ONCE for g_base!
        g_zero = self._eval_g_raw(h_e, torch.zeros_like(L_e))
        g_raw_base = self._eval_g_raw(h_e, L_e)
        g_base = g_raw_base - g_zero
        q_joint = v_scalar + g_base.sum() + q_chosen.sum()

        nnz = int(state.inc_edge.numel())
        inc_e = state.inc_edge
        inc_f = state.inc_flow
        inc_s = state.inc_slot
        rf_inc = state.flow_rates[inc_f]
        h_e_inc = h_e[inc_e]
        L_inc = L_e[inc_e]
        g_raw_inc = g_raw_base[inc_e]

        chosen_pair_key = inc_f[chosen_mask] * E + inc_e[chosen_mask]
        all_pair_key = inc_f * E + inc_e
        if chosen_pair_key.numel() > 0:
            sorted_chosen, _ = torch.sort(chosen_pair_key)
            pos = torch.searchsorted(sorted_chosen, all_pair_key).clamp(max=sorted_chosen.numel() - 1)
            in_chosen_edge = sorted_chosen[pos] == all_pair_key
        else:
            in_chosen_edge = torch.zeros((nnz,), dtype=torch.bool, device=dev)

        # Evaluate g_minus ONLY on chosen edges (and shared entries), g_plus ONLY on non-chosen entries!
        contrib_inc = torch.zeros((nnz,), dtype=torch.float32, device=dev)
        if bool(in_chosen_edge.any()):
            idx_in = in_chosen_edge.nonzero(as_tuple=False).squeeze(-1)
            g_minus_in = self._eval_g_raw(h_e_inc[idx_in], torch.clamp(L_inc[idx_in] - rf_inc[idx_in], min=0.0)) - g_raw_inc[idx_in]
            # Removal delta per flow f sums g_minus over chosen_mask entries.
            contrib_inc[idx_in] = -g_minus_in
        if bool((~in_chosen_edge).any()):
            idx_out = (~in_chosen_edge).nonzero(as_tuple=False).squeeze(-1)
            g_plus_out = self._eval_g_raw(h_e_inc[idx_out], L_inc[idx_out] + rf_inc[idx_out]) - g_raw_inc[idx_out]
            contrib_inc[idx_out] = g_plus_out

        # For chosen_mask entries, contrib_inc currently holds -g_minus, so -contrib_inc[chosen_mask] == g_minus!
        delta_rem_f = torch.zeros((F,), dtype=torch.float32, device=dev)
        if bool(chosen_mask.any()):
            delta_rem_f.index_add_(0, inc_f[chosen_mask], -contrib_inc[chosen_mask])

        flat_fs = inc_f * M + inc_s
        delta_add_fs = torch.zeros((F * M,), dtype=torch.float32, device=dev)
        delta_add_fs.index_add_(0, flat_fs, contrib_inc)
        delta_add_fk = delta_add_fs.reshape(F, M)

        delta_q_fk = delta_rem_f.unsqueeze(-1) + delta_add_fk + (q_fk - q_chosen.unsqueeze(-1))
        delta_q_fk = delta_q_fk * state.valid.to(dtype=torch.float32)

        exp_delta_f = (probs * delta_q_fk).sum(dim=-1)
        baselines = q_joint + exp_delta_f
        cf_adv = -exp_delta_f
        return q_joint, baselines, cf_adv
