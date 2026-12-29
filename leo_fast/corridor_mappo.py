"""Stage 1B PR5: Wide-Corridor Flow-Level CTDE-MAPPO Trainer.

Implements Sections 4.5-4.9 & Section 7.1 ablation ladder plus Codex audit fixes &
Section 3 exact super-graph CPU acceleration:
  - C1_ippo:       Independent scalar critic (no hetero graph, no COMA, no risk duals)
  - C2_ctde:       Hetero Resource-Competition Critic + physical-time GAE (no COMA)
  - C3_ctde_coma:  C2 + centered Incremental O(FKH) COMA counterfactual baseline
  - C4_full:       C3 + monotone censored Lagrangian risk constraints
  (Alias `C3_ctde_ecn` maps to `C3_ctde_coma` with explicit ECN-enabled check.)

Key guarantees:
  - Strict CPU execution (device='cpu').
  - Exact COMA estimator (P0-8): A_f = G^lambda - [(1 - alpha)*V(S) + alpha*stopgrad(b_f)].
  - Exact episode-level steady-cohort DR reward & intervening-epoch aggregation (P0-10).
  - Properly indexed per-epoch & episode-level signed dual risk constraints (P0-9 & P0-11).
  - Exact categorical per-flow KL & joint KL with pre-step early stopping (P1).
  - Disjoint super-graph minibatching (`collate_critic_states` + `encode_batch` +
    `joint_q_only_batch`) preserving exact per-active-graph Actor weighting and
    equal-graph Critic weighting while eliminating ~30x Python loop overhead!
  - Pure Actor-only deployment checkpoint export (zero Critic/COMA tensors).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import copy
import math
import secrets

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .corridor_constraints import (
    LagrangianRiskController,
    RiskConstraintConfig,
    compute_physical_time_gae,
)
from .corridor_counterfactual import IncrementalComaHead
from .corridor_graph import (
    HeteroResourceCritic,
    IndependentFlowCritic,
    PrivilegedCriticState,
    build_privileged_critic_state,
    collate_critic_states,
)
from .corridor_models import CorridorActor, CouplingContext, LocalBatch, build_corridor_actor
from .corridor_rollout import CoupledPolicy, reference_action_for_row

_VALID_MODES = ("C1_ippo", "C2_ctde", "C3_ctde_coma", "C4_full", "C5_all_action")


def _aggregate_critic_snaps(snaps: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum all intervening critic deltas between consecutive active decisions (P0-10)."""
    if not snaps:
        return {}
    if len(snaps) == 1:
        return snaps[0]
    sum_keys = (
        "delta_emitted",
        "delta_delivered",
        "delta_isl_drops",
        "delta_repair_drops",
        "delta_reordered",
        "delta_switches",
        "delta_delay_sum_s",
        "delta_steady_emitted",
        "delta_steady_delivered",
        "delta_steady_isl_drops",
        "delta_steady_repair_drops",
        "delta_steady_access_drops",
        "delta_steady_reordered",
        "delta_steady_delay_sum_s",
        "delta_steady_tail_excess_s",
    )
    out: dict[str, Any] = {}
    has_steady = any("delta_steady_delivered" in s for s in snaps)
    for k in sum_keys:
        if k.startswith("delta_steady_") and not has_steady:
            continue
        out[k] = sum(s.get(k, 0) for s in snaps)
    out["delta_max_delay_s"] = max(float(s.get("delta_max_delay_s", 0.0)) for s in snaps)
    return out


@dataclass
class CorridorMAPPOConfig:
    mode: str = "C4_full"  # C1_ippo | C2_ctde | C3_ctde_coma | C4_full
    hidden_dim: int = 64
    actor_lr: float = 3e-4
    critic_lr: float = 5e-4
    ppo_epochs: int = 4
    minibatch_epochs: int = 32
    clip_eps: float = 0.15
    grad_clip_norm: float = 0.5
    entropy_coef: float = 0.01
    entropy_min: float = 0.001
    value_coef: float = 0.5
    q_coef: float = 0.5
    target_kl_per_flow: float = 0.015
    target_kl_joint: float = 2.0
    beta: float = 0.5  # physical-time discount (s^-1); 0.0 = finite-horizon ablation
    eta: float = 1.0   # physical-time GAE trace decay (s^-1)
    coma_blend: float = 0.5  # alpha in G^lambda - [(1-alpha)*V + alpha*b_f]
    coma_clip: float | None = None  # None = exact unclipped COMA estimator (BLOCKER 111-E)
    drop_shaping: float = 0.0  # optional explicit drop penalty (0.0 = exact steady DR objective)
    mask_neighbor_ddv: bool = True  # default True matches Fluid's zeroed features 18..23 (P1)
    use_causal_prior: bool = False
    prior_temp: float | None = None
    use_persistence_head: bool = False
    prep_batch_size: int = 32
    risk: RiskConstraintConfig = field(default_factory=RiskConstraintConfig)
    actor_v2: bool = False
    local_resource: bool = False
    coupled: bool = False
    identity_salt: int = 0
    local_overload_weight: float = 0.
    # C5_all_action (Stage 1B v2 PR #115) controls:
    kappa: float = 0.1
    critic_warmup_iters: int = 5
    rank_gate_min_pairs: int = 100
    rank_gate_min_acc: float = 0.55
    actor_scale: float = 1.0
    critic_epochs: int = 2
    actor_passes: int = 2
    use_sparse_correction: bool = True
    nominal_isl_bps: float = 100e6
    isl_buffer_bits: float = 525000.0

    def __post_init__(self):
        if self.mode == "C5_all_action":
            if not self.actor_v2:
                self.actor_v2 = True
            if not self.use_causal_prior:
                self.use_causal_prior = True
            if not self.mask_neighbor_ddv:
                self.mask_neighbor_ddv = True
            if self.use_persistence_head:
                raise ValueError("C5_all_action forbids legacy persistence head")
            if self.beta != 0.0:
                self.beta = 0.0
            if self.drop_shaping != 0.0:
                raise ValueError("C5_all_action requires drop_shaping=0.0")
            if self.risk.risk_mode != "delivered":
                self.risk = RiskConstraintConfig(
                    enabled=False,
                    tail_delay_limit_s=0.200,
                    drop_delay_cap_s=0.500,
                    reorder_limit=0.015,
                    lr_dual=self.risk.lr_dual,
                    max_lambda=self.risk.max_lambda,
                    risk_mode="delivered",
                )
        if self.prior_temp is None:
            self.prior_temp = .05 if self.actor_v2 else .25


class CorridorMAPPOTrainer:
    """Dedicated flow-level CTDE-MAPPO trainer (separate from legacy per-packet DDQN)."""

    def __init__(self, cfg: CorridorMAPPOConfig | None = None, *, seed: int = 0) -> None:
        self.cfg = cfg or CorridorMAPPOConfig()
        if self.cfg.mode not in _VALID_MODES:
            raise ValueError(f"Unknown CorridorMAPPO mode: {self.cfg.mode}")
        torch.manual_seed(int(seed))
        self.device = torch.device("cpu")
        self.actor: CorridorActor = build_corridor_actor(
            hidden_dim=self.cfg.hidden_dim,
            device="cpu",
            mask_neighbor_ddv=self.cfg.mask_neighbor_ddv,
            use_causal_prior=self.cfg.use_causal_prior,
            prior_temp=self.cfg.prior_temp,
            use_persistence_head=self.cfg.use_persistence_head,
            actor_v2=self.cfg.actor_v2, local_resource=self.cfg.local_resource,
            coupled=self.cfg.coupled, identity_salt=self.cfg.identity_salt,
            local_overload_weight=self.cfg.local_overload_weight,
        )

        self.use_hetero = self.cfg.mode != "C1_ippo"
        self.is_all_action = self.cfg.mode == "C5_all_action"
        self.use_coma = self.cfg.mode in ("C3_ctde_coma", "C4_full", "C5_all_action")
        if self.cfg.mode == "C4_full" and self.cfg.risk.enabled:
            lim = float(self.cfg.risk.tail_delay_limit_s)
            cap = float(self.cfg.risk.drop_delay_cap_s)
            if (
                not np.isfinite(lim)
                or not np.isfinite(cap)
                or abs(lim - 0.22) > 1e-9
                or abs(cap - 0.50) > 1e-9
            ):
                raise ValueError(
                    "C4_full native corridor risk counters use fixed tail_delay_limit_s=0.22 and "
                    "drop_delay_cap_s=0.50; non-default or non-finite thresholds are unsupported"
                )
        if self.is_all_action:
            self.risk_ctrl = LagrangianRiskController(self.cfg.risk)
        else:
            self.risk_ctrl = LagrangianRiskController(
                self.cfg.risk if self.cfg.mode == "C4_full" else RiskConstraintConfig(enabled=False)
            )

        if self.use_hetero:
            self.critic: nn.Module = HeteroResourceCritic(
                hidden_dim=self.cfg.hidden_dim, rounds=2, v2_context=self.is_all_action
            )
        else:
            self.critic = IndependentFlowCritic(hidden_dim=self.cfg.hidden_dim)

        self.coma_head = (
            IncrementalComaHead(hidden_dim=self.cfg.hidden_dim, v2_heads=self.is_all_action)
            if self.use_coma
            else None
        )

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr, eps=1e-5)
        critic_params = list(self.critic.parameters())
        if self.coma_head is not None:
            critic_params.extend(self.coma_head.parameters())
        self.critic_opt = torch.optim.Adam(critic_params, lr=self.cfg.critic_lr, eps=1e-5)
        self.update_steps = 0
        self._episode_counter = 0
        self.actor_updates = 0
        self.critic_iters = 0
        self.kappa = float(self.cfg.kappa)

    def rollout_policy(self, *, salt: int | None = None) -> CoupledPolicy:
        """Create one v2 training policy per episode. Its manifest records the draw."""
        eps = .02 - .015 * min(self.actor_updates / 100, 1.)
        return CoupledPolicy(self.actor, salt=secrets.randbits(64) if salt is None else salt, eps=eps)

    def export_actor_state(self) -> dict[str, torch.Tensor]:
        """Export pure Actor-only deployment weights (zero Critic/COMA tensors)."""
        return {k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()}

    def export_actor_bundle(self) -> dict[str, Any]:
        """Export pure Actor weights together with architecture/mask metadata (zero Critic tensors)."""
        return {
            "config": self.actor.export_config(),
            "state_dict": self.export_actor_state(),
        }

    def load_actor_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.actor.load_state_dict(state_dict, strict=True)

    def prepare_episode_records(
        self,
        trajectory: list[dict[str, Any]],
        summary: dict[str, Any],
        *,
        warmup_s: float = 3.0,
        allow_reconstruct_behavior: bool = False,
    ) -> list[dict[str, Any]]:
        """Convert one episode trajectory + critic snapshots into GAE-annotated joint-epoch records.

        Fixes P0-8, P0-9, P0-10, P0-11:
          - Aggregates ALL intervening critic outcomes between consecutive active decisions
            through the terminal snapshot so zero late deliveries are lost (P0-10).
          - Uses exact steady-cohort DR objective (undiscounted sum = 100 * steady DR).
          - Runs batched no_grad critic encoding in chunks of `prep_batch_size` and discards
            embeddings immediately after computing COMA baselines (Codex Section 3.4).
          - Uses exact COMA estimator A_f = G^lambda - [(1-alpha)*V + alpha*stopgrad(b_f)] (P0-8).
          - Indexes per-epoch risk costs properly and records episode-level signed violations (P0-9/11).
        """
        self._episode_counter += 1
        ep_id = self._episode_counter
        step_positions = [i for i, s in enumerate(trajectory) if not s.get("done") and s["flow_x"].shape[0] > 0]
        n_steady_raw = int(summary.get("steady_emitted_packets", 0))
        n_steady = float(max(1, n_steady_raw))
        scale = 100.0 / n_steady

        # Full-outage zero-decision episode with steady traffic still produces an episode constraint summary (BLOCKER 111-G).
        if not step_positions:
            if n_steady_raw > 0:
                if "censored_cvar1_s" in summary:
                    ep_tail_viol = float(summary["censored_cvar1_s"]) - self.cfg.risk.tail_delay_limit_s
                else:
                    ep_tail_viol = self.cfg.risk.drop_delay_cap_s - self.cfg.risk.tail_delay_limit_s
                if int(summary.get("steady_delivered_packets", 0)) == 0:
                    ep_tail_viol = max(ep_tail_viol, self.cfg.risk.drop_delay_cap_s - self.cfg.risk.tail_delay_limit_s)
                return [{
                    "constraint_only": True,
                    "episode_id": ep_id,
                    "ep_steady_eligible": True,
                    "ep_tail_viol": float(ep_tail_viol),
                    "ep_reo_rate": float(summary.get("reordering_rate", 0.0)),
                    "ep_sw_rate": 0.0,
                }]
            return []

        # Require rollout-captured behavior_log_probs by default so PPO KL/COMA can never be silently corrupted (111-I2).
        missing_beh = any("behavior_log_probs" not in trajectory[pos] for pos in step_positions)
        v2 = self.cfg.actor_v2
        if v2:
            required = {"prev_p", "old_slot", "reset", "locked", "eps", "q", "behavior_probs",
                        "behavior_log_probs", "log_probs", "entropies"}
            for pos in step_positions:
                step = trajectory[pos]
                if not required.issubset(step) or not 0 < step["eps"] <= 1:
                    raise ValueError("v2 training requires captured behavior and positive epsilon")
                p, lp = step["behavior_probs"], step["behavior_log_probs"]
                valid = np.asarray(step["valid"], bool)
                if (p.shape != valid.shape or lp.shape != valid.shape or
                        not np.isfinite(p).all() or not (p[valid] > 0).all() or
                        np.any(p[~valid] != 0) or not np.isneginf(lp[~valid]).all() or
                        not np.allclose(p.sum(1), 1., atol=1e-12, rtol=0.) or
                        not np.allclose(np.log(p[valid]), lp[valid], atol=1e-12, rtol=0.) or
                        not np.array_equal(lp[np.arange(len(p)), step["actions"]], step["log_probs"]) or
                        not np.array_equal(step["locked"], (step["reason"] & 1) != 0)):
                    raise ValueError("inconsistent v2 behavior distribution")
        if missing_beh and not allow_reconstruct_behavior:
            raise ValueError(
                "PPO training requires rollout-captured 'behavior_log_probs' on every decision step "
                "(keep capture_behavior_logits=True, or pass allow_reconstruct_behavior=True only for synthetic tests)"
            )

        T = len(step_positions)

        # Build compact PrivilegedCriticStates once (native zero-copy when C++ packed!).
        states = [
            build_privileged_critic_state(trajectory[pos], device="cpu", include_edges=self.use_hetero)
            for pos in step_positions
        ]
        actions_list = [torch.as_tensor(trajectory[pos]["actions"], dtype=torch.long) for pos in step_positions]

        # Batched no_grad critic evaluation + COMA baseline computation using EXACT captured behavior log-probs!
        values = np.zeros((T,), dtype=np.float32)
        baselines_list: list[torch.Tensor | None] = [None] * T
        old_logits_list: list[torch.Tensor] = [torch.zeros((0, 0), dtype=torch.float32)] * T

        bs = max(1, int(self.cfg.prep_batch_size))
        with torch.no_grad():
            for start in range(0, T, bs):
                end = min(T, start + bs)
                chunk_states = states[start:end]
                bstate = collate_critic_states(chunk_states)

                if self.use_hetero:
                    v_vec, h_f_all, h_p_all, h_e_all = self.critic.encode_batch(bstate)
                else:
                    v_vec = self.critic.forward_batch(bstate)
                    h_f_all = h_p_all = h_e_all = None

                # Fallback Actor logits ONLY for synthetic trajectories that did not capture behavior_log_probs.
                need_fallback = any("behavior_log_probs" not in trajectory[step_positions[start + bi]] for bi in range(len(chunk_states)))
                fallback_logits = (
                    self.actor(bstate.flow_x, bstate.path_x, bstate.valid, keep_slot=bstate.keep_slot)
                    if need_fallback
                    else None
                )

                f_off = 0
                e_off = 0
                for bi, st in enumerate(chunk_states):
                    idx = start + bi
                    pos = step_positions[idx]
                    v_i = v_vec[bi]
                    values[idx] = float(v_i.item())
                    nf = st.num_flows
                    ne = st.num_edges

                    if "behavior_log_probs" in trajectory[pos]:
                        beh_lp = torch.as_tensor(trajectory[pos]["behavior_log_probs"],
                                                 dtype=torch.double if v2 else torch.float32)
                    else:
                        raw_l = fallback_logits[f_off : f_off + nf, : st.max_slots]
                        beh_lp = torch.log_softmax(raw_l, dim=-1).masked_fill(~st.valid, -1e9)
                    old_logits_list[idx] = beh_lp

                    if self.use_coma and self.coma_head is not None and h_f_all is not None:
                        if v2:
                            probs_i = torch.as_tensor(trajectory[pos]["behavior_probs"], dtype=torch.double)
                        else:
                            probs_i = torch.softmax(beh_lp, dim=-1) * st.valid.to(dtype=torch.float32)
                            probs_i = probs_i / probs_i.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                        h_f_i = h_f_all[f_off : f_off + nf]
                        h_p_i = h_p_all[f_off : f_off + nf, : st.max_slots]
                        h_e_i = h_e_all[e_off : e_off + ne]
                        _, b_f, _ = self.coma_head.joint_q_and_counterfactual_baselines(
                            st, v_i, h_f_i, h_p_i, h_e_i, actions_list[idx], probs_i
                        )
                        baselines_list[idx] = b_f.detach()
                    f_off += nf
                    e_off += ne

        # Aggregate intervening critic outcomes cleanly (P0-10) and track pre-first-decision offset (BLOCKER 111-G).
        critic_by_idx = [s.get("critic") or {} for s in trajectory]
        pre_outcome = _aggregate_critic_snaps(critic_by_idx[: step_positions[0] + 1])
        pre_deliv = float(
            pre_outcome.get("delta_steady_delivered", pre_outcome.get("delta_delivered", 0))
        )
        pre_decision_dr_offset = scale * pre_deliv

        rewards = np.zeros((T,), dtype=np.float32)
        dt_s = np.full((T,), 0.05, dtype=np.float32)
        dones = np.zeros((T,), dtype=np.bool_)
        dones[-1] = True

        step_tail_costs = np.zeros((T,), dtype=np.float32)
        step_reo_costs = np.zeros((T,), dtype=np.float32)
        step_sw_costs = np.zeros((T,), dtype=np.float32)
        step_steady = np.zeros((T,), dtype=np.bool_)

        for idx, pos in enumerate(step_positions):
            step = trajectory[pos]
            t_now = float(step.get("time_s", 0.0))
            next_pos = step_positions[idx + 1] if (idx + 1) < T else (len(trajectory) - 1)
            if idx + 1 < T:
                dt_s[idx] = max(0.01, float(trajectory[next_pos].get("time_s", t_now + 0.05)) - t_now)

            if next_pos > pos:
                outcome = _aggregate_critic_snaps(critic_by_idx[pos + 1 : next_pos + 1])
            else:
                outcome = {}

            if "delta_steady_delivered" in outcome:
                deliv = float(outcome.get("delta_steady_delivered", 0))
                drops = float(
                    outcome.get("delta_steady_isl_drops", 0)
                    + outcome.get("delta_steady_repair_drops", 0)
                    + outcome.get("delta_steady_access_drops", 0)
                )
            else:
                deliv = float(outcome.get("delta_delivered", 0))
                drops = float(outcome.get("delta_isl_drops", 0) + outcome.get("delta_repair_drops", 0))

            base_r = scale * (deliv - float(self.cfg.drop_shaping) * drops)
            # Constant episode steady denominator n_steady guarantees cross-interval monotonicity (BLOCKER 111-H)!
            tc, rc, sc = self.risk_ctrl.epoch_costs(outcome, states[idx].num_flows, n_steady=n_steady)
            step_tail_costs[idx] = float(tc)
            step_reo_costs[idx] = float(rc)
            step_sw_costs[idx] = float(sc)
            step_steady[idx] = t_now >= warmup_s
            rewards[idx] = self.risk_ctrl.penalized_reward(base_r, tc, rc, sc)

        adv_gae, ret_gae = compute_physical_time_gae(
            rewards, values, dt_s, dones, last_value=0.0, beta=self.cfg.beta, eta=self.cfg.eta
        )

        # Episode-level signed constraint eligibility is independent of warmup vs steady PPO record availability (111-F/G2)!
        has_steady_recs = bool(step_steady.any())
        ep_steady_eligible = (n_steady_raw > 0) if ("steady_emitted_packets" in summary) else has_steady_recs
        if "censored_cvar1_s" in summary:
            ep_tail_viol = float(summary["censored_cvar1_s"]) - self.cfg.risk.tail_delay_limit_s
        elif has_steady_recs:
            ep_tail_viol = float(np.sum(step_tail_costs[step_steady]))
        else:
            ep_tail_viol = 0.0
        if int(summary.get("steady_delivered_packets", 1)) == 0 and n_steady_raw > 0:
            ep_tail_viol = max(ep_tail_viol, self.cfg.risk.drop_delay_cap_s - self.cfg.risk.tail_delay_limit_s)
        ep_reo_rate = float(
            summary.get("reordering_rate", float(np.mean(step_reo_costs[step_steady])) if has_steady_recs else 0.0)
        )
        ep_sw_rate = float(np.mean(step_sw_costs[step_steady])) if has_steady_recs else 0.0

        alpha = float(self.cfg.coma_blend)
        records: list[dict[str, Any]] = []
        for idx, pos in enumerate(step_positions):
            step = trajectory[pos]
            st = states[idx]
            act_t = actions_list[idx]
            old_lp = torch.as_tensor(step["log_probs"], dtype=torch.double if v2 else torch.float32)
            actor_data = {}
            if v2:
                ctx = CouplingContext.from_record(step)
                actor_data = dict(actor_batch=LocalBatch.from_batch(step), context=ctx,
                                  behavior_probs=torch.as_tensor(step["behavior_probs"], dtype=torch.double))
                unlocked = ~ctx.locked
            else:
                unlocked = st.valid.sum(dim=1) > 1

            # Exact Section 4.7 / BLOCKER 111-E unclipped COMA counterfactual advantage:
            #   A_f = G^lambda - [(1 - alpha)*V(S) + alpha*b_f(S, a_{-f})]
            #       = adv_gae[idx] + alpha * (V(S) - b_f(S, a_{-f}))
            base_adv = torch.full((st.num_flows,), float(adv_gae[idx]), dtype=torch.float32)
            if self.use_coma and baselines_list[idx] is not None and alpha > 0.0:
                cf_shift = float(values[idx]) - baselines_list[idx]
                if self.cfg.coma_clip is not None:
                    cf_shift = torch.clamp(cf_shift, min=-float(self.cfg.coma_clip), max=float(self.cfg.coma_clip))
                flow_adv = base_adv + alpha * cf_shift
            else:
                flow_adv = base_adv

            records.append({
                "constraint_only": False,
                "episode_id": ep_id,
                **actor_data,
                "state": st,
                "actions": act_t,
                "old_log_probs": old_lp,
                "behavior_log_probs": old_logits_list[idx],
                "unlocked": unlocked,
                "adv": flow_adv,
                "ret": float(ret_gae[idx]),
                "pre_decision_dr_offset": pre_decision_dr_offset,
                "is_steady": bool(step_steady[idx]),
                "ep_steady_eligible": ep_steady_eligible,
                "tail_cost": float(step_tail_costs[idx]),
                "reo_cost": float(step_reo_costs[idx]),
                "sw_cost": float(step_sw_costs[idx]),
                "ep_tail_viol": ep_tail_viol,
                "ep_reo_rate": ep_reo_rate,
                "ep_sw_rate": ep_sw_rate,
            })
        return records

    def update(self, all_records: list[dict[str, Any]], *, entropy_coef: float | None = None) -> dict[str, float]:
        """Run batched super-graph PPO epochs over joint decision-epoch records.

        Preserves exact per-active-graph Actor loss weighting and equal-graph Critic weighting
        while executing all B graphs in a minibatch in ONE vectorized forward+backward pass!
        """
        if not all_records:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "kl_flow": 0.0, "kl_joint": 0.0, "entropy": 0.0}
        if self.is_all_action:
            return self.update_all_action(all_records)

        # Separate PPO training records from constraint-only zero-decision episodes (BLOCKER 111-F/G).
        ppo_records = [r for r in all_records if not r.get("constraint_only", False)]

        # Aggregate episode-level dual summaries ONCE per unique steady-eligible episode (never weighted by record count, never fallback to warmup!).
        ep_summaries: dict[Any, tuple[float, float, float]] = {}
        for idx_r, r in enumerate(all_records):
            if not r.get("ep_steady_eligible", r.get("is_steady", True)):
                continue
            eid = r.get("episode_id", ("rec", idx_r))
            if eid not in ep_summaries:
                ep_summaries[eid] = (
                    float(r.get("ep_tail_viol", r.get("tail_cost", 0.0))),
                    float(r.get("ep_reo_rate", r.get("reo_cost", 0.0))),
                    float(r.get("ep_sw_rate", r.get("sw_cost", 0.0))),
                )

        if not ppo_records:
            if ep_summaries:
                vals = list(ep_summaries.values())
                lam_info = self.risk_ctrl.update_multipliers(
                    float(np.mean([v[0] for v in vals])),
                    float(np.mean([v[1] for v in vals])),
                    float(np.mean([v[2] for v in vals])),
                )
            else:
                lam_info = {"lam_tail": self.risk_ctrl.lam_tail, "lam_reo": self.risk_ctrl.lam_reo, "lam_sw": self.risk_ctrl.lam_sw}
            self.update_steps += 1
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "kl_flow": 0.0,
                "kl_joint": 0.0,
                "entropy": 0.0,
                "early_stopped": 0.0,
                **lam_info,
            }

        # Normalize per-flow advantages across UNLOCKED decision flows only.
        unlocked_advs = [r["adv"][r["unlocked"]] for r in ppo_records if bool(r["unlocked"].any())]
        if unlocked_advs:
            flat_adv = torch.cat(unlocked_advs, dim=0)
        else:
            flat_adv = torch.cat([r["adv"] for r in ppo_records], dim=0)
        adv_mean = float(flat_adv.mean().item())
        adv_std = float(flat_adv.std(unbiased=False).item()) + 1e-8

        ent_c = self.cfg.entropy_coef if entropy_coef is None else float(entropy_coef)
        n_recs = len(ppo_records)
        rng = np.random.default_rng(self.update_steps + 101)

        actor_losses: list[float] = []
        critic_losses: list[float] = []
        kl_flows: list[float] = []
        kl_joints: list[float] = []
        entropies: list[float] = []
        early_stopped = False

        c_params = list(self.critic.parameters())
        if self.coma_head is not None:
            c_params.extend(self.coma_head.parameters())

        for _ in range(self.cfg.ppo_epochs):
            perm = rng.permutation(n_recs)
            for start in range(0, n_recs, self.cfg.minibatch_epochs):
                mb_idx = perm[start : start + self.cfg.minibatch_epochs]
                if mb_idx.size == 0:
                    continue

                mb_recs = [ppo_records[int(ri)] for ri in mb_idx]
                mb_states = [r["state"] for r in mb_recs]
                mb_actions = [r["actions"] for r in mb_recs]
                bstate = collate_critic_states(mb_states, actions_list=mb_actions)
                B = bstate.num_graphs

                all_act = torch.cat(mb_actions, dim=0)
                all_old_lp = torch.cat([r["old_log_probs"] for r in mb_recs], dim=0)
                all_unlocked = torch.cat([r["unlocked"] for r in mb_recs], dim=0)
                all_adv = torch.cat([r["adv"] for r in mb_recs], dim=0)
                ret_vec = torch.tensor([r["ret"] for r in mb_recs], dtype=torch.float32)

                # Gather captured behavior log-probs (BLOCKER 111-I) padded with -1e9 on pad slots.
                beh_parts = []
                for r in mb_recs:
                    bl = r.get("behavior_log_probs")
                    if bl is None:
                        beh_parts = []
                        break
                    if bl.shape[1] < bstate.max_slots:
                        pad = torch.full((bl.shape[0], bstate.max_slots - bl.shape[1]), float("-inf"), dtype=bl.dtype)
                        bl = torch.cat((bl, pad), dim=1)
                    beh_parts.append(bl)
                all_beh_logits = torch.cat(beh_parts, dim=0) if beh_parts else None

                # --- 1. Batched Actor forward + EXACT PyTorch categorical KL pre-step check ---
                has_unlocked_any = bool(all_unlocked.any())
                mean_kl_f = 0.0
                mean_kl_j = 0.0
                pi_loss_val = 0.0
                ent_val = 0.0

                if has_unlocked_any:
                    u_act = all_act[all_unlocked]
                    u_old_lp = all_old_lp[all_unlocked]
                    u_adv_n = (all_adv[all_unlocked] - adv_mean) / adv_std
                    u_graph = bstate.flow_graph[all_unlocked]

                    if self.cfg.actor_v2:
                        x = LocalBatch.collate([r["actor_batch"] for r in mb_recs])
                        ctx = CouplingContext.collate([r["context"] for r in mb_recs])
                        # Locked competitors still affect every proposal and its gradient.
                        t = self.actor.transition(x, ctx)
                        lp = t.log_probs[all_unlocked]
                        new_lp = lp.gather(1, u_act[:, None]).squeeze(1)
                        ent = t.entropy[all_unlocked]
                    else:
                        u_fx = bstate.flow_x[all_unlocked]
                        u_px = bstate.path_x[all_unlocked]
                        u_vm = bstate.valid[all_unlocked]
                        u_ks = bstate.keep_slot[all_unlocked]
                        u_logits = self.actor(u_fx, u_px, u_vm, keep_slot=u_ks).masked_fill(~u_vm, float("-inf"))
                        u_dist = torch.distributions.Categorical(logits=u_logits)
                        new_lp = u_dist.log_prob(u_act)
                        ent = u_dist.entropy()
                    log_ratio = new_lp - u_old_lp
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

                    # Exact PyTorch categorical KL without 1e-8 truncation (BLOCKER 111-I!).
                    with torch.no_grad():
                        if self.cfg.actor_v2:
                            old = torch.cat([r["behavior_probs"] for r in mb_recs])[all_unlocked]
                            support = old > 0
                            if not torch.isfinite(lp[support]).all():
                                raise ValueError("new policy lost behavior support")
                            old_lp = all_beh_logits[all_unlocked].masked_fill(~support, 0.)
                            kl_per_flow = (old * (old_lp - lp.masked_fill(~support, 0.))).sum(1).clamp_min(0.)
                        elif all_beh_logits is not None:
                            u_old_dist = torch.distributions.Categorical(logits=all_beh_logits[all_unlocked])
                            kl_per_flow = torch.distributions.kl_divergence(u_old_dist, u_dist).clamp(min=0.0)
                        else:
                            kl_per_flow = ((ratio - 1.0) - log_ratio).clamp(min=0.0)
                        mean_kl_f = float(kl_per_flow.mean().item())
                        kl_per_graph = torch.zeros((B,), dtype=kl_per_flow.dtype)
                        kl_per_graph.index_add_(0, u_graph, kl_per_flow)
                        u_cnt_g = torch.zeros((B,), dtype=kl_per_flow.dtype)
                        u_cnt_g.index_add_(0, u_graph, torch.ones_like(kl_per_flow))
                        active_g = u_cnt_g > 0.0
                        mean_kl_j = float(kl_per_graph[active_g].mean().item())

                    if mean_kl_f > self.cfg.target_kl_per_flow or mean_kl_j > self.cfg.target_kl_joint:
                        kl_flows.append(mean_kl_f)
                        kl_joints.append(mean_kl_j)
                        early_stopped = True
                        break

                    surr1 = ratio * u_adv_n
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * u_adv_n
                    per_flow_pi = -torch.minimum(surr1, surr2)

                    pi_g_sum = torch.zeros((B,), dtype=kl_per_flow.dtype)
                    ent_g_sum = torch.zeros((B,), dtype=kl_per_flow.dtype)
                    u_cnt_g = torch.zeros((B,), dtype=kl_per_flow.dtype)
                    pi_g_sum.index_add_(0, u_graph, per_flow_pi)
                    ent_g_sum.index_add_(0, u_graph, ent)
                    u_cnt_g.index_add_(0, u_graph, torch.ones_like(per_flow_pi))
                    active_g = u_cnt_g > 0.0

                    pi_loss = (pi_g_sum[active_g] / u_cnt_g[active_g]).mean()
                    ent_mean = (ent_g_sum[active_g] / u_cnt_g[active_g]).mean()
                    actor_loss = pi_loss - ent_c * ent_mean

                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
                    self.actor_opt.step()
                    self.actor_updates += 1

                    pi_loss_val = float(actor_loss.item())
                    ent_val = float(ent_mean.item())

                # --- 2. Batched Super-Graph Critic + Fast joint_q_only_batch ---
                self.critic_opt.zero_grad(set_to_none=True)
                if self.use_hetero:
                    v_pred, h_f, h_p, h_e = self.critic.encode_batch(bstate)
                else:
                    v_pred = self.critic.forward_batch(bstate)
                    h_f = h_p = h_e = None

                v_loss = 0.5 * (v_pred - ret_vec).pow(2).mean()
                if self.use_coma and self.coma_head is not None and h_f is not None:
                    q_pred = self.coma_head.joint_q_only_batch(bstate, v_pred, h_f, h_p, h_e, all_act)
                    v_loss = v_loss + 0.5 * self.cfg.q_coef * (q_pred - ret_vec).pow(2).mean()

                critic_loss = self.cfg.value_coef * v_loss
                critic_loss.backward()
                nn.utils.clip_grad_norm_(c_params, self.cfg.grad_clip_norm)
                self.critic_opt.step()

                actor_losses.append(pi_loss_val)
                critic_losses.append(float(critic_loss.item()))
                kl_flows.append(mean_kl_f)
                kl_joints.append(mean_kl_j)
                entropies.append(ent_val)

            if early_stopped:
                break

        # Update dual multipliers ONCE per unique steady-eligible episode (never warmup-only!).
        if ep_summaries:
            vals = list(ep_summaries.values())
            lam_info = self.risk_ctrl.update_multipliers(
                float(np.mean([v[0] for v in vals])),
                float(np.mean([v[1] for v in vals])),
                float(np.mean([v[2] for v in vals])),
            )
        else:
            lam_info = {
                "lam_tail": self.risk_ctrl.lam_tail,
                "lam_reo": self.risk_ctrl.lam_reo,
                "lam_sw": self.risk_ctrl.lam_sw,
            }
        self.update_steps += 1

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "kl_flow": float(np.mean(kl_flows)) if kl_flows else 0.0,
            "kl_joint": float(np.mean(kl_joints)) if kl_joints else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "early_stopped": 1.0 if early_stopped else 0.0,
            **lam_info,
        }

    def _scale_edge_window_map(self, attr_chunk: dict[str, Any] | None) -> dict[int, np.ndarray]:
        """Scale completed attribution edge window into [7] normalized features keyed by uint64 edge_key."""
        if not attr_chunk or "edge_windows" not in attr_chunk:
            return {}
        ew = attr_chunk["edge_windows"]
        ek = np.asarray(ew["edge_key"], dtype=np.int64)
        if ek.size == 0:
            return {}
        dt = max(1e-6, float(attr_chunk.get("window_end_s", 0.05)) - float(attr_chunk.get("window_start_s", 0.0)))
        nom_bits = max(1.0, float(self.cfg.nominal_isl_bps) * dt)
        buf_bits = max(1.0, float(self.cfg.isl_buffer_bits))
        nom_bps = max(1.0, float(self.cfg.nominal_isl_bps))
        win_ms = max(1e-3, 1000.0 * dt)
        mat = np.stack(
            (
                np.asarray(ew["offered_bits"], dtype=np.float32) / nom_bits,
                np.asarray(ew["admitted_bits"], dtype=np.float32) / nom_bits,
                np.asarray(ew["served_bits"], dtype=np.float32) / nom_bits,
                np.asarray(ew["dropped_bits"], dtype=np.float32) / nom_bits,
                np.asarray(ew["max_queue_bits"], dtype=np.float32) / buf_bits,
                np.asarray(ew["eff_cap_bps"], dtype=np.float32) / nom_bps,
                np.asarray(ew["overflow_ms"], dtype=np.float32) / win_ms,
            ),
            axis=-1,
        )
        return {int(k): mat[idx] for idx, k in enumerate(ek.tolist())}

    def prepare_intervention_records(
        self,
        trajectory: list[dict[str, Any]],
        summary: dict[str, Any],
        *,
        labels: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        horizon_s: float = 1.0,
        duration_s: float | None = None,
        warmup_s: float = 3.0,
    ) -> list[dict[str, Any]]:
        """Prepare grounded attribution + counterfactual intervention records for C5_all_action."""
        if not self.is_all_action:
            raise ValueError("prepare_intervention_records requires mode='C5_all_action'")
        self._episode_counter += 1
        ep_id = self._episode_counter

        ep_terms = self.risk_ctrl.episode_terms(summary)
        n_steady = int(summary.get("steady_emitted_packets", 0))
        d_steady_total = int(summary.get("steady_delivered_packets", 0))

        step_positions = [i for i, s in enumerate(trajectory) if not s.get("done") and s["flow_x"].shape[0] > 0]
        if not step_positions:
            if ep_terms is not None:
                _, g_tail, g_reo = ep_terms
                return [{
                    "constraint_only": True,
                    "episode_id": ep_id,
                    "ep_steady_eligible": True,
                    "ep_g_tail": float(g_tail),
                    "ep_g_reo": float(g_reo),
                }]
            return []

        # Strictly validate captured v2 behavior distributions on every decision step.
        required = {
            "prev_p", "old_slot", "reset", "locked", "eps", "q",
            "behavior_probs", "behavior_log_probs", "log_probs", "entropies",
            "candidate_path_hashes", "reason",
        }
        for pos in step_positions:
            step = trajectory[pos]
            if not required.issubset(step) or not 0 < float(step["eps"]) <= 1:
                raise ValueError("C5_all_action requires captured v2 behavior distributions and positive epsilon")
            p, lp = step["behavior_probs"], step["behavior_log_probs"]
            valid = np.asarray(step["valid"], bool)
            if (
                p.shape != valid.shape
                or lp.shape != valid.shape
                or not np.isfinite(p).all()
                or not (p[valid] > 0).all()
                or np.any(p[~valid] != 0)
                or not np.isneginf(lp[~valid]).all()
                or not np.allclose(p.sum(1), 1.0, atol=1e-12, rtol=0.0)
                or not np.allclose(np.log(p[valid]), lp[valid], atol=1e-12, rtol=0.0)
                or not np.array_equal(lp[np.arange(len(p)), step["actions"]], step["log_probs"])
                or not np.array_equal(step["locked"], (step["reason"] & 1) != 0)
            ):
                raise ValueError("inconsistent v2 behavior distribution")

        # Determine horizon duration T_end from trajectory or explicit duration_s.
        t_end_traj = max((float(s.get("time_s", 0.0)) for s in trajectory), default=0.0)
        t_horizon = float(duration_s) if duration_s is not None else max(t_end_traj, 1e-6)

        # Build strictly causal prefix cumulative stats through each trajectory entry.
        cum_steady_emit = 0
        cum_steady_deliv = 0
        cum_steady_reo = 0
        cum_steady_delay = 0.0
        prefix_deliv_at_pos: dict[int, int] = {}
        context_at_pos: dict[int, np.ndarray] = {}
        edge_hist_at_pos: dict[int, dict[int, np.ndarray]] = {}
        for pos, entry in enumerate(trajectory):
            crit = entry.get("critic") or {}
            cum_steady_emit += int(crit.get("delta_steady_emitted", 0))
            cum_steady_deliv += int(crit.get("delta_steady_delivered", 0))
            cum_steady_reo += int(crit.get("delta_steady_reordered", 0))
            cum_steady_delay += float(crit.get("delta_steady_delay_sum_s", 0.0))
            t_cur = float(entry.get("time_s", 0.0))
            rem_frac = max(0.0, min(1.0, (t_horizon - t_cur) / max(t_horizon, 1e-6)))
            warm_frac = 1.0 if warmup_s <= 0.0 else max(0.0, min(1.0, t_cur / warmup_s))
            prefix_dly = (cum_steady_delay / float(cum_steady_deliv)) if cum_steady_deliv > 0 else 0.0
            prefix_deliv_at_pos[pos] = cum_steady_deliv
            context_at_pos[pos] = np.array(
                [
                    rem_frac,
                    warm_frac,
                    math.log1p(max(0, cum_steady_emit)),
                    math.log1p(max(0, cum_steady_deliv)),
                    math.log1p(max(0, cum_steady_reo)),
                    prefix_dly,
                ],
                dtype=np.float32,
            )
            edge_hist_at_pos[pos] = self._scale_edge_window_map(entry.get("attribution"))

        # Index replay intervention labels by root_epoch.
        labels_by_epoch: dict[int, list[dict[str, Any]]] = {}
        for lbl in labels:
            ep_key = int(lbl["root_epoch"])
            labels_by_epoch.setdefault(ep_key, []).append(lbl)

        penalty_const = 0.0
        g_tail_val = 0.0
        g_reo_val = 0.0
        if ep_terms is not None:
            _, g_tail_val, g_reo_val = ep_terms
            if self.risk_ctrl.cfg.enabled:
                penalty_const = self.risk_ctrl.lam_tail * g_tail_val + self.risk_ctrl.lam_reo * g_reo_val

        records: list[dict[str, Any]] = []
        for pos in step_positions:
            step = trajectory[pos]
            step_epoch = int(step["epoch"])
            t_cur = float(step.get("time_s", 0.0))
            cutoff = min(t_cur + float(horizon_s), t_horizon)

            # Build strictly causal critic state (zero future targets in state!).
            enriched = dict(step)
            enriched["graph_context"] = context_at_pos[pos]
            enriched["edge_history_map"] = edge_hist_at_pos[pos]
            st = build_privileged_critic_state(enriched, device="cpu", include_edges=True)
            nf = st.num_flows
            ne = st.num_edges

            # Deterministic reference action o_i per flow row.
            valid_np = np.asarray(step["valid"], dtype=bool)
            ks_np = np.asarray(step["keep_slot"], dtype=np.int64)
            hashes_np = np.asarray(step["candidate_path_hashes"], dtype=np.uint64)
            ref_np = np.array(
                [reference_action_for_row(valid_np[i], int(ks_np[i]), hashes_np[i]) for i in range(nf)],
                dtype=np.int64,
            )

            # Gather delayed per-decision 8-channel fate targets over (pos, cutoff] (future labels only!).
            flow_targets = np.zeros((nf, 8), dtype=np.float32)
            flow_mask = np.zeros((nf,), dtype=np.bool_)
            fk_np = np.asarray(step["flow_keys"], dtype=np.uint32)
            fk_to_row = {
                (int(fk_np[i, 0]), int(fk_np[i, 1]), int(fk_np[i, 2]), int(fk_np[i, 3])): i
                for i in range(nf)
            }
            saw_attr_after = False
            for fpos in range(pos + 1, len(trajectory)):
                attr = trajectory[fpos].get("attribution")
                if not attr:
                    continue
                if float(attr.get("window_end_s", 0.0)) > cutoff + 1e-9:
                    break
                saw_attr_after = True
                dd = attr.get("decision_deltas")
                if not dd:
                    continue
                d_ep = np.asarray(dd["epoch"], dtype=np.uint64)
                match_idx = np.flatnonzero(d_ep == np.uint64(step_epoch))
                if match_idx.size == 0:
                    continue
                d_fk = np.asarray(dd["flow_key"], dtype=np.uint32)
                d_em = np.asarray(dd["emitted_pkts"], dtype=np.float64)
                d_dl = np.asarray(dd["delivered_pkts"], dtype=np.float64)
                d_id = np.asarray(dd["isl_dropped_pkts"], dtype=np.float64)
                d_rd = np.asarray(dd["repair_dropped_pkts"], dtype=np.float64)
                d_ad = np.asarray(dd["access_dropped_pkts"], dtype=np.float64)
                d_ro = np.asarray(dd["reordered_pkts"], dtype=np.float64)
                d_ds = np.asarray(dd["delay_sum_s"], dtype=np.float64)
                for j in match_idx.tolist():
                    row_i = fk_to_row.get((int(d_fk[j, 0]), int(d_fk[j, 1]), int(d_fk[j, 2]), int(d_fk[j, 3])))
                    if row_i is None:
                        continue
                    flow_targets[row_i, 0] += float(d_em[j])
                    flow_targets[row_i, 1] += float(d_dl[j])
                    flow_targets[row_i, 2] += float(d_id[j])
                    flow_targets[row_i, 3] += float(d_rd[j])
                    flow_targets[row_i, 4] += float(d_ad[j])
                    flow_targets[row_i, 6] += float(d_ro[j])
                    flow_targets[row_i, 7] += float(d_ds[j])
                    flow_mask[row_i] = True
            if saw_attr_after:
                # Unresolved inventory at cutoff = max(0, emitted - delivered - drops), never fabricated drop.
                resolved = flow_targets[:, 1] + flow_targets[:, 2] + flow_targets[:, 3] + flow_targets[:, 4]
                flow_targets[:, 5] = np.maximum(0.0, flow_targets[:, 0] - resolved)
                flow_mask[:] = True

            # Gather next-window per-edge 7-channel targets joined by state.edge_keys.
            edge_targets = np.zeros((ne, 7), dtype=np.float32)
            edge_mask = np.zeros((ne,), dtype=np.bool_)
            if pos + 1 < len(trajectory) and st.edge_keys is not None and ne > 0:
                next_attr = trajectory[pos + 1].get("attribution")
                if next_attr and "edge_windows" in next_attr:
                    ew = next_attr["edge_windows"]
                    next_ek = np.asarray(ew["edge_key"], dtype=np.int64)
                    if next_ek.size > 0:
                        e_mat = np.stack(
                            (
                                np.asarray(ew["offered_bits"], dtype=np.float32),
                                np.asarray(ew["admitted_bits"], dtype=np.float32),
                                np.asarray(ew["served_bits"], dtype=np.float32),
                                np.asarray(ew["dropped_bits"], dtype=np.float32),
                                np.asarray(ew["max_queue_bits"], dtype=np.float32),
                                np.asarray(ew["eff_cap_bps"], dtype=np.float32),
                                np.asarray(ew["overflow_ms"], dtype=np.float32),
                            ),
                            axis=-1,
                        )
                        ek_map = {int(k): idx for idx, k in enumerate(next_ek.tolist())}
                        for ei, k_val in enumerate(st.edge_keys.tolist()):
                            j = ek_map.get(int(k_val))
                            if j is not None:
                                edge_targets[ei] = e_mat[j]
                                edge_mask[ei] = True

            # Validate sparse intervention replay labels for this root epoch.
            step_interventions: list[dict[str, Any]] = []
            for lbl in labels_by_epoch.get(step_epoch, ()):
                r_i = int(lbl["row_idx"])
                alt_k = int(lbl["alt_slot"])
                rho = float(lbl.get("rho", 1.0))
                if not math.isfinite(rho) or rho <= 0.0:
                    raise ValueError(f"intervention label rho must be finite and > 0, got {rho!r}")
                if r_i < 0 or r_i >= nf or alt_k < 0 or alt_k >= valid_np.shape[1] or not bool(valid_np[r_i, alt_k]):
                    raise ValueError(f"intervention label ({r_i}, {alt_k}) invalid at epoch {step_epoch}")
                if alt_k == int(ref_np[r_i]):
                    continue
                if "alt_hash" in lbl and int(lbl["alt_hash"]) != int(hashes_np[r_i, alt_k]):
                    raise ValueError("intervention label alt_hash mismatch")
                if "ref_hash" in lbl and int(lbl["ref_hash"]) != int(hashes_np[r_i, ref_np[r_i]]):
                    raise ValueError("intervention label ref_hash mismatch")
                d_val = float(lbl["d_replay"]) if "d_replay" in lbl else float(lbl["g_k"]) - float(lbl["g_o"])
                if not math.isfinite(d_val):
                    raise ValueError("intervention label difference must be finite")
                step_interventions.append({
                    "row_idx": r_i,
                    "alt_slot": alt_k,
                    "d_replay": d_val,
                    "rho": rho,
                    "split": str(lbl.get("split", "train")),
                })

            # V target: remaining steady delivery utility minus frozen QoS penalty.
            if n_steady > 0:
                rem_deliv = max(0, d_steady_total - prefix_deliv_at_pos[pos])
                v_target = 100.0 * float(rem_deliv) / float(n_steady) - penalty_const
            else:
                v_target = 0.0

            ctx = CouplingContext.from_record(step)
            unlocked = (~ctx.locked) & (st.valid.sum(dim=1) > 1)
            records.append({
                "constraint_only": False,
                "episode_id": ep_id,
                "epoch": step_epoch,
                "ep_steady_eligible": ep_terms is not None,
                "ep_g_tail": float(g_tail_val),
                "ep_g_reo": float(g_reo_val),
                "actor_batch": LocalBatch.from_batch(step),
                "context": ctx,
                "behavior_probs": torch.as_tensor(step["behavior_probs"], dtype=torch.double),
                "behavior_log_probs": torch.as_tensor(step["behavior_log_probs"], dtype=torch.double),
                "state": st,
                "actions": torch.as_tensor(step["actions"], dtype=torch.long),
                "ref_actions": torch.as_tensor(ref_np, dtype=torch.long),
                "unlocked": unlocked,
                "v_target": float(v_target),
                "v_eligible": n_steady > 0,
                "flow_targets": torch.as_tensor(flow_targets, dtype=torch.float32),
                "flow_target_mask": torch.as_tensor(flow_mask, dtype=torch.bool),
                "edge_targets": torch.as_tensor(edge_targets, dtype=torch.float32),
                "edge_target_mask": torch.as_tensor(edge_mask, dtype=torch.bool),
                "interventions": step_interventions,
            })
        return records

    @staticmethod
    def _channel_stats(vals: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not vals:
            return None
        cat = torch.cat(vals, dim=0)
        if cat.numel() == 0:
            return None
        mu = cat.mean(dim=0)
        sigma = cat.std(dim=0, unbiased=False).clamp_min(1e-6)
        return mu, sigma

    def _compute_heldout_rank_accuracy(
        self,
        recs: list[dict[str, Any]],
    ) -> tuple[float, int]:
        """Evaluate held-out within-root intervention pairwise ranking accuracy (ties score 0.5)."""
        bs = max(1, int(self.cfg.prep_batch_size))
        correct = 0.0
        n_pairs = 0
        with torch.no_grad():
            for start in range(0, len(recs), bs):
                chunk = recs[start : start + bs]
                has_val = any(
                    any(iv["split"] == "val" for iv in r.get("interventions", ()))
                    for r in chunk
                )
                if not has_val:
                    continue
                bstate = collate_critic_states([r["state"] for r in chunk])
                v_vec, h_f, h_p, h_e = self.critic.encode_batch(bstate)
                all_act = torch.cat([r["actions"] for r in chunk], dim=0)
                all_ref = torch.cat([r["ref_actions"] for r in chunk], dim=0)
                d_all = self.coma_head.all_action_differences(
                    bstate, v_vec, h_f, h_p, h_e, all_act, all_ref
                )
                f_off = 0
                for r in chunk:
                    nf = r["state"].num_flows
                    d_r = d_all[f_off : f_off + nf]
                    f_off += nf
                    by_row: dict[int, list[tuple[float, float]]] = {}
                    for iv in r.get("interventions", ()):
                        if iv["split"] != "val":
                            continue
                        pred = float(d_r[iv["row_idx"], iv["alt_slot"]].item())
                        true = float(iv["d_replay"])
                        by_row.setdefault(iv["row_idx"], []).append((pred, true))
                    for items in by_row.values():
                        # Include reference (pred=0, true=0) alongside observed alternatives.
                        pts = [(0.0, 0.0), *items]
                        for a in range(len(pts)):
                            for b in range(a + 1, len(pts)):
                                dt = pts[a][1] - pts[b][1]
                                if abs(dt) <= 1e-6:
                                    continue
                                dp = pts[a][0] - pts[b][0]
                                n_pairs += 1
                                if abs(dp) <= 1e-12:
                                    correct += 0.5
                                elif (dp > 0.0) == (dt > 0.0):
                                    correct += 1.0
        acc = (correct / float(n_pairs)) if n_pairs > 0 else 0.0
        return acc, n_pairs

    def update_all_action(
        self,
        all_records: list[dict[str, Any]],
        *,
        frozen_critic: nn.Module | None = None,
        frozen_coma: IncrementalComaHead | None = None,
    ) -> dict[str, float]:
        """Stage 1B v2 (PR #115) grounded marginal-contribution critic + all-action actor update."""
        if not self.is_all_action or self.coma_head is None:
            raise ValueError("update_all_action requires mode='C5_all_action'")
        if not all_records:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "kl_flow": 0.0, "kl_joint": 0.0}

        # Collect unique eligible episode QoS residuals ONCE per episode.
        ep_res_map: dict[Any, tuple[float, float]] = {}
        eligible_eps: set[Any] = set()
        for idx_r, r in enumerate(all_records):
            eid = r.get("episode_id", ("rec", idx_r))
            if r.get("ep_steady_eligible", False):
                eligible_eps.add(eid)
                if eid not in ep_res_map:
                    ep_res_map[eid] = (float(r.get("ep_g_tail", 0.0)), float(r.get("ep_g_reo", 0.0)))

        train_recs = [r for r in all_records if not r.get("constraint_only", False)]
        if not train_recs:
            lam_info = self.risk_ctrl.update_delivered(list(ep_res_map.values()))
            self.update_steps += 1
            return {
                "actor_loss": 0.0, "critic_loss": 0.0, "kl_flow": 0.0, "kl_joint": 0.0,
                "actor_updated": 0.0, "rank_acc": 0.0, "rank_pairs": 0.0,
                "kappa": self.kappa, **lam_info,
            }

        # Freeze predictor m BEFORE updating critic (prevents in-sample bias in sparse correction!).
        if frozen_critic is None or frozen_coma is None:
            pred_critic = copy.deepcopy(self.critic).eval()
            pred_coma = copy.deepcopy(self.coma_head).eval()
        else:
            pred_critic = frozen_critic
            pred_coma = frozen_coma

        # --- Step 1: Standardize training targets per channel ---
        d_vals = [
            torch.tensor([iv["d_replay"]], dtype=torch.float32)
            for r in train_recs
            for iv in r.get("interventions", ())
            if iv["split"] == "train"
        ]
        d_stats = self._channel_stats(d_vals)
        d_sigma = float(d_stats[1].item()) if d_stats is not None else 1.0

        v_vals = [torch.tensor([r["v_target"]], dtype=torch.float32) for r in train_recs if r.get("v_eligible", False)]
        v_stats = self._channel_stats(v_vals)
        v_sigma = float(v_stats[1].item()) if v_stats is not None else 1.0

        f_vals = [r["flow_targets"][r["flow_target_mask"]] for r in train_recs if bool(r["flow_target_mask"].any())]
        f_stats = self._channel_stats(f_vals)

        e_vals = [r["edge_targets"][r["edge_target_mask"]] for r in train_recs if bool(r["edge_target_mask"].any())]
        e_stats = self._channel_stats(e_vals)

        # --- Step 2: Multi-task Critic update (L_int + 0.5 L_flow + 0.5 L_edge + 0.1 L_V) ---
        c_params = list(self.critic.parameters()) + list(self.coma_head.parameters())
        rng = np.random.default_rng(self.update_steps + 2029)
        n_recs = len(train_recs)
        critic_losses: list[float] = []
        l_int_log: list[float] = []
        l_flow_log: list[float] = []
        l_edge_log: list[float] = []
        l_v_log: list[float] = []

        for _ in range(max(1, int(self.cfg.critic_epochs))):
            perm = rng.permutation(n_recs)
            for start in range(0, n_recs, self.cfg.minibatch_epochs):
                mb_idx = perm[start : start + self.cfg.minibatch_epochs]
                if mb_idx.size == 0:
                    continue
                mb_recs = [train_recs[int(ri)] for ri in mb_idx]
                mb_states = [r["state"] for r in mb_recs]
                mb_acts = [r["actions"] for r in mb_recs]
                mb_refs = [r["ref_actions"] for r in mb_recs]
                bstate = collate_critic_states(mb_states, actions_list=mb_acts)
                all_act = torch.cat(mb_acts, dim=0)
                all_ref = torch.cat(mb_refs, dim=0)

                self.critic_opt.zero_grad(set_to_none=True)
                v_pred, h_f, h_p, h_e = self.critic.encode_batch(bstate)
                d_pred = self.coma_head.all_action_differences(
                    bstate, v_pred, h_f, h_p, h_e, all_act, all_ref
                )
                flow_pred, edge_pred = self.coma_head.factual_predictions(bstate, h_f, h_p, h_e, all_act)

                zero_loss = v_pred.sum() * 0.0

                # L_intervention: episode-mean over observed train interventions
                ep_int_losses: dict[Any, list[torch.Tensor]] = {}
                f_off = 0
                for r in mb_recs:
                    nf = r["state"].num_flows
                    eid = r["episode_id"]
                    for iv in r.get("interventions", ()):
                        if iv["split"] != "train":
                            continue
                        pred_v = d_pred[f_off + iv["row_idx"], iv["alt_slot"]] / d_sigma
                        targ_v = torch.tensor(iv["d_replay"] / d_sigma, dtype=pred_v.dtype)
                        ep_int_losses.setdefault(eid, []).append(
                            F.smooth_l1_loss(pred_v, targ_v, beta=1.0, reduction="none")
                        )
                    f_off += nf
                if ep_int_losses:
                    l_int = torch.stack([torch.stack(v).mean() for v in ep_int_losses.values()]).mean()
                else:
                    l_int = zero_loss

                # L_flow: 8-channel standardized Huber, episode-mean
                ep_f_losses: dict[Any, list[torch.Tensor]] = {}
                if f_stats is not None:
                    f_mu, f_sig = f_stats
                    f_off = 0
                    for r in mb_recs:
                        nf = r["state"].num_flows
                        fm = r["flow_target_mask"]
                        if bool(fm.any()):
                            ft = (r["flow_targets"][fm] - f_mu) / f_sig
                            fp = flow_pred[f_off : f_off + nf][fm]
                            ep_f_losses.setdefault(r["episode_id"], []).append(
                                F.smooth_l1_loss(fp, ft, beta=1.0, reduction="none").mean()
                            )
                        f_off += nf
                l_flow = (
                    torch.stack([torch.stack(v).mean() for v in ep_f_losses.values()]).mean()
                    if ep_f_losses
                    else zero_loss
                )

                # L_edge: 7-channel standardized Huber, episode-mean
                ep_e_losses: dict[Any, list[torch.Tensor]] = {}
                if e_stats is not None:
                    e_mu, e_sig = e_stats
                    e_off = 0
                    for r in mb_recs:
                        ne = r["state"].num_edges
                        em = r["edge_target_mask"]
                        if ne > 0 and bool(em.any()):
                            et = (r["edge_targets"][em] - e_mu) / e_sig
                            ep = edge_pred[e_off : e_off + ne][em]
                            ep_e_losses.setdefault(r["episode_id"], []).append(
                                F.smooth_l1_loss(ep, et, beta=1.0, reduction="none").mean()
                            )
                        e_off += ne
                l_edge = (
                    torch.stack([torch.stack(v).mean() for v in ep_e_losses.values()]).mean()
                    if ep_e_losses
                    else zero_loss
                )

                # L_V: standardized Huber, episode-mean
                ep_v_losses: dict[Any, list[torch.Tensor]] = {}
                for gi, r in enumerate(mb_recs):
                    if r.get("v_eligible", False):
                        vt = torch.tensor(r["v_target"] / v_sigma, dtype=v_pred.dtype)
                        ep_v_losses.setdefault(r["episode_id"], []).append(
                            F.smooth_l1_loss(v_pred[gi] / v_sigma, vt, beta=1.0, reduction="none")
                        )
                l_v = (
                    torch.stack([torch.stack(v).mean() for v in ep_v_losses.values()]).mean()
                    if ep_v_losses
                    else zero_loss
                )

                total_c = l_int + 0.5 * l_flow + 0.5 * l_edge + 0.1 * l_v
                if total_c.requires_grad:
                    total_c.backward()
                    nn.utils.clip_grad_norm_(c_params, self.cfg.grad_clip_norm)
                    self.critic_opt.step()

                critic_losses.append(float(total_c.item()))
                l_int_log.append(float(l_int.item()))
                l_flow_log.append(float(l_flow.item()))
                l_edge_log.append(float(l_edge.item()))
                l_v_log.append(float(l_v.item()))

        self.critic_iters += 1

        # --- Step 3: Warmup & Held-Out Intervention Ranking Gate ---
        rank_acc, rank_pairs = self._compute_heldout_rank_accuracy(train_recs)
        warmup_blocked = self.critic_iters <= int(self.cfg.critic_warmup_iters)
        rank_blocked = (
            int(self.cfg.rank_gate_min_pairs) > 0
            and (rank_pairs < int(self.cfg.rank_gate_min_pairs) or rank_acc <= float(self.cfg.rank_gate_min_acc))
        )

        # Eligible training episodes for actor update (B = count of N > 0 episodes).
        eligible_recs = [r for r in train_recs if r.get("ep_steady_eligible", False)]
        B_eps = len(eligible_eps)
        has_free_rows = any(bool(r["unlocked"].any()) for r in eligible_recs)

        actor_updated = False
        actor_loss_val = 0.0
        kl_flow_val = 0.0
        kl_joint_val = 0.0
        rolled_back = False

        if not warmup_blocked and not rank_blocked and B_eps > 0 and has_free_rows:
            # Precompute frozen Dtilde[F, M] per eligible record using frozen predictor m + sparse unbiased correction.
            dtilde_list: list[torch.Tensor] = []
            bs = max(1, int(self.cfg.prep_batch_size))
            with torch.no_grad():
                for start in range(0, len(eligible_recs), bs):
                    chunk = eligible_recs[start : start + bs]
                    bstate = collate_critic_states([r["state"] for r in chunk])
                    v_m, hf_m, hp_m, he_m = pred_critic.encode_batch(bstate)
                    all_a = torch.cat([r["actions"] for r in chunk], dim=0)
                    all_ref = torch.cat([r["ref_actions"] for r in chunk], dim=0)
                    m_all = pred_coma.all_action_differences(bstate, v_m, hf_m, hp_m, he_m, all_a, all_ref)
                    f_off = 0
                    for r in chunk:
                        nf = r["state"].num_flows
                        m_slots = r["state"].max_slots
                        d_t = m_all[f_off : f_off + nf, :m_slots].detach().clone()
                        if self.cfg.use_sparse_correction:
                            for iv in r.get("interventions", ()):
                                if iv["split"] != "train":
                                    continue
                                ri = iv["row_idx"]
                                ak = iv["alt_slot"]
                                rho = float(iv["rho"])
                                d_t[ri, ak] = d_t[ri, ak] + (float(iv["d_replay"]) - float(d_t[ri, ak].item())) / rho
                        d_t = d_t.masked_fill(~r["state"].valid, 0.0)
                        d_t.scatter_(1, r["ref_actions"][:, None], 0.0)
                        dtilde_list.append(d_t.detach())
                        f_off += nf

            denom = float(B_eps) * float(self.cfg.actor_scale)
            chunk_sz = max(1, int(self.cfg.minibatch_epochs))

            for _pass in range(max(1, int(self.cfg.actor_passes))):
                saved_actor = copy.deepcopy(self.actor.state_dict())
                saved_opt = copy.deepcopy(self.actor_opt.state_dict())

                self.actor_opt.zero_grad(set_to_none=True)
                pass_loss_acc = 0.0
                for start in range(0, len(eligible_recs), chunk_sz):
                    chunk = eligible_recs[start : start + chunk_sz]
                    dt_chunk = dtilde_list[start : start + chunk_sz]
                    x = LocalBatch.collate([r["actor_batch"] for r in chunk])
                    ctx = CouplingContext.collate([r["context"] for r in chunk])
                    u_mask = torch.cat([r["unlocked"] for r in chunk], dim=0)
                    if not bool(u_mask.any()):
                        continue
                    tr = self.actor.transition(x, ctx)
                    old_p = torch.cat([r["behavior_probs"] for r in chunk], dim=0)[u_mask]
                    old_lp = torch.cat([r["behavior_log_probs"] for r in chunk], dim=0)[u_mask]
                    new_p = tr.probs[u_mask]
                    new_lp = tr.log_probs[u_mask]
                    d_cat = torch.cat(dt_chunk, dim=0)[u_mask].to(dtype=new_p.dtype)

                    support = old_p > 0.0
                    if not bool(torch.isfinite(new_lp[support]).all()):
                        rolled_back = True
                        break
                    kl_row = (
                        old_p * (old_lp.masked_fill(~support, 0.0) - new_lp.masked_fill(~support, 0.0))
                    ).sum(dim=1).clamp_min(0.0)
                    exp_val = (new_p * d_cat).sum(dim=1)
                    chunk_loss = (-exp_val + self.kappa * kl_row).sum() / denom
                    if not bool(torch.isfinite(chunk_loss)):
                        rolled_back = True
                        break
                    chunk_loss.backward()
                    pass_loss_acc += float(chunk_loss.item())

                if rolled_back:
                    self.actor.load_state_dict(saved_actor)
                    self.actor_opt.load_state_dict(saved_opt)
                    break

                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
                self.actor_opt.step()

                # Full-data post-update KL & finiteness check; rollback if stop violated!
                post_kl_rows: list[torch.Tensor] = []
                post_kl_epochs: list[float] = []
                bad_post = any(not bool(torch.isfinite(p).all()) for p in self.actor.parameters())
                if not bad_post:
                    with torch.no_grad():
                        for start in range(0, len(eligible_recs), chunk_sz):
                            chunk = eligible_recs[start : start + chunk_sz]
                            x = LocalBatch.collate([r["actor_batch"] for r in chunk])
                            ctx = CouplingContext.collate([r["context"] for r in chunk])
                            tr = self.actor.transition(x, ctx)
                            f_off = 0
                            for r in chunk:
                                nf = r["state"].num_flows
                                um = r["unlocked"]
                                if bool(um.any()):
                                    op = r["behavior_probs"][um]
                                    olp = r["behavior_log_probs"][um]
                                    nlp = tr.log_probs[f_off : f_off + nf][um]
                                    sup = op > 0.0
                                    if not bool(torch.isfinite(nlp[sup]).all()):
                                        bad_post = True
                                        break
                                    kr = (op * (olp.masked_fill(~sup, 0.0) - nlp.masked_fill(~sup, 0.0))).sum(dim=1).clamp_min(0.0)
                                    post_kl_rows.append(kr)
                                    post_kl_epochs.append(float(kr.sum().item()))
                                f_off += nf
                            if bad_post:
                                break
                if not bad_post and post_kl_rows:
                    kl_f_post = float(torch.cat(post_kl_rows).mean().item())
                    kl_j_post = float(np.mean(post_kl_epochs))
                else:
                    kl_f_post = float("inf") if bad_post else 0.0
                    kl_j_post = float("inf") if bad_post else 0.0

                if (
                    bad_post
                    or not math.isfinite(kl_f_post)
                    or not math.isfinite(kl_j_post)
                    or kl_f_post > float(self.cfg.target_kl_per_flow)
                    or kl_j_post > float(self.cfg.target_kl_joint)
                ):
                    self.actor.load_state_dict(saved_actor)
                    self.actor_opt.load_state_dict(saved_opt)
                    kl_flow_val = kl_f_post if math.isfinite(kl_f_post) else float(self.cfg.target_kl_per_flow)
                    kl_joint_val = kl_j_post if math.isfinite(kl_j_post) else float(self.cfg.target_kl_joint)
                    rolled_back = True
                    break

                self.actor_updates += 1
                actor_updated = True
                actor_loss_val = pass_loss_acc
                kl_flow_val = kl_f_post
                kl_joint_val = kl_j_post

            # Adapt kappa for next iteration.
            if rolled_back or kl_flow_val > 0.008:
                self.kappa = min(100.0, self.kappa * 2.0)
            elif actor_updated and kl_flow_val < 0.003:
                self.kappa = max(1e-5, self.kappa * 0.5)

        # --- Step 5: Episode-level delivered QoS dual update ---
        lam_info = self.risk_ctrl.update_delivered(list(ep_res_map.values()))
        self.update_steps += 1
        return {
            "actor_loss": float(actor_loss_val),
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "l_intervention": float(np.mean(l_int_log)) if l_int_log else 0.0,
            "l_flow": float(np.mean(l_flow_log)) if l_flow_log else 0.0,
            "l_edge": float(np.mean(l_edge_log)) if l_edge_log else 0.0,
            "l_v": float(np.mean(l_v_log)) if l_v_log else 0.0,
            "kl_flow": float(kl_flow_val),
            "kl_joint": float(kl_joint_val),
            "actor_updated": 1.0 if actor_updated else 0.0,
            "rolled_back": 1.0 if rolled_back else 0.0,
            "rank_acc": float(rank_acc),
            "rank_pairs": float(rank_pairs),
            "kappa": float(self.kappa),
            **lam_info,
        }
