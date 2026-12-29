"""Stage 1B PR5: Incremental O(FKH) Per-Flow COMA Counterfactual Credit Assignment.

Implements Section 4.7 of codex_wide_corridor_ctde_spec.md:
  Q_w(S, a) = V_psi(S) + sum_e g_w(h_e, L_e(a)) + sum_f q_w(h_f, h_{f, a_f})
  b_f(S, a_{-f}) = sum_k pi_old(k | o_f) * Q_w(S, (a_{-f}, k))
  A_f^{CF} = Q_w(S, a) - b_f(S, a_{-f})
  tilde_A_f = A_n^{GAE} + V_psi(S_n) - stopgrad(b_f(S_n, a_{-f}))

Computing ALL F x K counterfactuals only evaluates edge congestion changes on
the sparse incidence edges E_PR, requiring zero full-graph re-runs!
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .corridor_graph import PrivilegedCriticState


def _ortho_linear(in_dim: int, out_dim: int, gain: float = 1.4142135623730951) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class IncrementalComaHead(nn.Module):
    """Exact incremental resource-value COMA head for shared-corridor credit assignment."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        # Edge nonlinear congestion-value contribution g_w(h_e, L_e)
        self.edge_load_val = nn.Sequential(
            _ortho_linear(self.hidden_dim + 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, 1, gain=0.1),
        )
        # Per-flow candidate quality contribution q_w(h_f, h_{f,k})
        self.flow_cand_val = nn.Sequential(
            _ortho_linear(2 * self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, 1, gain=0.1),
        )

    def _eval_g(self, h_e: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        """Evaluate g_w(h_e, L) with explicit convex overload hinge [L - 0.85]_+^2 feature."""
        overload = torch.relu(load - 0.85).pow(2)
        inp = torch.cat((h_e, load.unsqueeze(-1), overload.unsqueeze(-1)), dim=-1)
        return self.edge_load_val(inp).squeeze(-1)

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

        # 1. Per-flow candidate contribution q_w(h_f, h_{f,k}) for all [F, M].
        h_f_exp = h_f.unsqueeze(1).expand(-1, M, -1)
        q_fk = self.flow_cand_val(torch.cat((h_f_exp, h_p), dim=-1)).squeeze(-1)  # [F, M]
        q_fk = q_fk * state.valid.to(dtype=torch.float32)
        f_idx = torch.arange(F, device=dev)
        q_chosen = q_fk[f_idx, actions]  # [F]

        if E == 0 or state.inc_edge.numel() == 0:
            q_joint = v_scalar + q_chosen.sum()
            # Counterfactual change when replacing a_f -> k is simply (q_fk - q_chosen[f]).
            exp_delta_q = (probs * (q_fk - q_chosen.unsqueeze(-1))).sum(dim=-1)  # [F]
            baselines = q_joint + exp_delta_q
            return q_joint, baselines, q_joint - baselines

        # 2. Compute joint edge load L_e(a) = sum_f r_f * A_{e, a_f}.
        chosen_mask = (state.inc_slot == actions[state.inc_flow])  # [NNZ]
        L_e = torch.zeros((E,), dtype=torch.float32, device=dev)
        if chosen_mask.any():
            L_e.index_add_(
                0,
                state.inc_edge[chosen_mask],
                state.flow_rates[state.inc_flow[chosen_mask]],
            )

        g_base = self._eval_g(h_e, L_e)  # [E]
        q_joint = v_scalar + g_base.sum() + q_chosen.sum()

        # 3. Exact incremental delta for EVERY flow f and EVERY candidate k:
        #    When flow f switches from a_f -> k:
        #    - First remove flow f from edges of a_f: delta_rem(f) = sum_{e in a_f} (g(L_e - r_f) - g(L_e))
        #    - Then add flow f to edges of k (using L_e - r_f if e was ALREADY in a_f, else L_e!):
        #      Wait: if e is in BOTH a_f AND k, its net change is 0!
        #      Using exact identity:
        #      delta_g(f, k) = delta_rem(f) + sum_{e in k} [ g(L_e + r_f) - g(L_e) ]
        #                      - sum_{e in (a_f ∩ k)} [ (g(L_e + r_f) - g(L_e)) + (g(L_e - r_f) - g(L_e)) ]
        #      Look how clean and exact that is! Zero double-counting on shared prefix edges!
        nnz = int(state.inc_edge.numel())
        inc_e = state.inc_edge
        inc_f = state.inc_flow
        inc_s = state.inc_slot
        rf_inc = state.flow_rates[inc_f]
        h_e_inc = h_e[inc_e]
        L_inc = L_e[inc_e]
        g_inc = g_base[inc_e]

        # Evaluate g(L_e + r_f) and g(L_e - r_f) in two vectorized calls over [NNZ].
        g_plus = self._eval_g(h_e_inc, L_inc + rf_inc) - g_inc     # [NNZ]
        g_minus = self._eval_g(h_e_inc, torch.clamp(L_inc - rf_inc, min=0.0)) - g_inc  # [NNZ]

        # Build indicator of whether (inc_f[i], inc_e[i]) belongs to chosen action a_{inc_f[i]}.
        chosen_pair_key = inc_f[chosen_mask] * E + inc_e[chosen_mask]
        all_pair_key = inc_f * E + inc_e
        if chosen_pair_key.numel() > 0:
            # Vectorized membership check via sorted searchsorted (exact, O(NNZ log NNZ), pure tensor!).
            sorted_chosen, _ = torch.sort(chosen_pair_key)
            pos = torch.searchsorted(sorted_chosen, all_pair_key).clamp(max=sorted_chosen.numel() - 1)
            in_chosen_edge = sorted_chosen[pos] == all_pair_key
        else:
            in_chosen_edge = torch.zeros((nnz,), dtype=torch.bool, device=dev)

        # Removal delta per flow f: sum over e in a_f of g_minus.
        delta_rem_f = torch.zeros((F,), dtype=torch.float32, device=dev)
        if chosen_mask.any():
            delta_rem_f.index_add_(0, inc_f[chosen_mask], g_minus[chosen_mask])

        # Candidate edge addition delta per (f, k):
        # - If e NOT in a_f: contributes +g_plus
        # - If e IS in a_f: contributes -g_minus (canceling its earlier removal so net change on e == 0!)
        contrib_inc = torch.where(in_chosen_edge, -g_minus, g_plus)  # [NNZ]
        flat_fs = inc_f * M + inc_s
        delta_add_fs = torch.zeros((F * M,), dtype=torch.float32, device=dev)
        delta_add_fs.index_add_(0, flat_fs, contrib_inc)
        delta_add_fk = delta_add_fs.reshape(F, M)

        # Total exact counterfactual Q_w(S, (a_{-f}, k)) - Q_w(S, a) for every (f, k):
        delta_q_fk = (
            delta_rem_f.unsqueeze(-1)
            + delta_add_fk
            + (q_fk - q_chosen.unsqueeze(-1))
        )  # [F, M]
        # Guarantee exact zero on k == a_f (up to floating point rounding).
        delta_q_fk = delta_q_fk * state.valid.to(dtype=torch.float32)

        exp_delta_f = (probs * delta_q_fk).sum(dim=-1)  # [F]
        baselines = q_joint + exp_delta_f
        cf_adv = -exp_delta_f  # == Q_w(S, a) - b_f(S, a_{-f})
        return q_joint, baselines, cf_adv
