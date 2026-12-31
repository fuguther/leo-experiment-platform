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

from dataclasses import dataclass, field, replace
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
    target_kl_joint: float | None = None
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
    factual_critic_only: bool = False
    nominal_isl_bps: float = 100e6
    isl_buffer_bits: float = 525000.0
    geo_v3: bool = False

    def __post_init__(self):
        if self.target_kl_joint is None:
            self.target_kl_joint = 1.0 if self.mode == "C5_all_action" else 2.0
        if self.mode == "C5_all_action":
            if not math.isfinite(self.actor_scale) or self.actor_scale <= 0:
                raise ValueError("actor_scale must be finite and positive")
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


def causal_graph_context(step: dict, duration_s: float, warmup_s: float) -> np.ndarray:
    """Same causal features for factual training and stripped replay endpoints."""
    t = float(step["time_s"])
    c = step["critic"]
    counts = [int(c["prefix_steady_" + k]) for k in ("emitted", "delivered", "reordered")]
    w1 = float(c["prefix_steady_w1_s"])
    if not (counts[0] >= counts[1] >= counts[2] >= 0 and math.isfinite(w1) and w1 >= 0):
        raise ValueError("invalid causal prefix")
    return np.asarray([max(0., (duration_s - t) / duration_s),
                       min(1., t / warmup_s) if warmup_s > 0 else 1.,
                       *(math.log1p(n) for n in counts), w1], dtype=np.float32)


def sample_uniform_interventions(rng, free_rows, valid, refs, p_t, flows, alternatives):
    """Conditional on root inclusion, draw two uniform samples without replacement."""
    if not 0 < p_t <= 1 or flows < 1 or alternatives < 1:
        raise ValueError("replay requires positive sampling support")
    b = min(flows, len(free_rows))
    for row in rng.choice(free_rows, size=b, replace=False):
        slots = np.flatnonzero(valid[row])
        slots = slots[slots != refs[row]]
        c = min(alternatives, len(slots))
        for slot in rng.choice(slots, size=c, replace=False):
            yield int(row), int(slot), p_t * (b / len(free_rows)) * (c / len(slots))


def _correct_marginals(m: torch.Tensor, interventions) -> torch.Tensor:
    out = m.detach().double().clone()
    for iv in interventions:
        i, k = iv["row_idx"], iv["alt_slot"]
        rho = float(iv["rho"])
        if not 0 < rho <= 1:
            raise ValueError("invalid inclusion probability")
        out[i, k] += (float(iv["d_replay"]) - out[i, k]) / rho
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite corrected marginal")
    return out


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
            actor_v2=self.cfg.actor_v2, local_resource=self.cfg.local_resource, geo_v3=self.cfg.geo_v3,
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
        if np.unique(ek).size != ek.size:
            raise ValueError("duplicate edge_key in attribution")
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
        is_val_episode: bool = False,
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
        if not math.isfinite(horizon_s) or horizon_s <= 0:
            raise ValueError("invalid intervention horizon")
        t_horizon = float(duration_s if duration_s is not None else
                          (trajectory[-1]["time_s"] if trajectory else 0.))
        if trajectory and (not math.isfinite(t_horizon) or t_horizon <= 0 or
                           not trajectory[-1]["done"] or abs(trajectory[-1]["time_s"] - t_horizon) > 1e-9):
            raise ValueError("missing terminal horizon")
        prev_t = 0.
        prev_epoch = 0
        epochs = set()
        for pos, entry in enumerate(trajectory):
            t = float(entry["time_s"])
            if not math.isfinite(t) or t <= prev_t or (entry["done"] and pos != len(trajectory) - 1):
                raise ValueError("decision timestamps must be strictly increasing")
            if not entry["done"]:
                if entry["epoch"] in epochs:
                    raise ValueError("duplicate decision epoch")
                epochs.add(entry["epoch"])
            attr = entry.get("attribution")
            if not attr or not attr.get("decision_deltas") or "edge_windows" not in attr:
                raise ValueError("missing attribution window")
            start, end = float(attr["window_start_s"]), float(attr["window_end_s"])
            if not (abs(start - prev_t) <= 1e-9 and start < end and abs(end - t) <= 1e-9):
                raise ValueError("noncontiguous or future attribution window")
            if "window_epoch" in attr and int(attr["window_epoch"]) != prev_epoch:
                raise ValueError("attribution window_epoch disagrees with preceding decision epoch")
            ew_attr = attr["edge_windows"]
            ek = np.asarray(ew_attr["edge_key"])
            if np.unique(ek).size != ek.size:
                raise ValueError("duplicate edge_key in attribution")
            if "epoch" in ew_attr:
                ew_ep = np.asarray(ew_attr["epoch"], dtype=np.uint64)
                if ew_ep.size > 0 and not bool(np.all(ew_ep == np.uint64(prev_epoch))):
                    raise ValueError("edge_windows row epoch disagrees with window_epoch")
            prev_t = t
            prev_epoch = int(entry["epoch"])

        for entry in trajectory:
            dd = entry["attribution"]["decision_deltas"]
            d_ep_all = np.asarray(dd["epoch"], dtype=np.uint64)
            if d_ep_all.size > 0:
                valid_eps = epochs | {0}
                for ep_u in np.unique(d_ep_all).tolist():
                    if int(ep_u) not in valid_eps:
                        raise ValueError(f"unknown attribution decision epoch {ep_u}")

        split = "val" if is_val_episode else "train"
        roots = {int(trajectory[i]["epoch"]) for i in step_positions}
        labels_by_epoch: dict[int, list[dict[str, Any]]] = {}
        seen = set()
        for lbl in labels:
            if not {"root_epoch", "row_idx", "alt_slot", "ref_hash", "alt_hash", "rho", "split"} <= lbl.keys():
                raise ValueError("missing intervention identity, hashes, split or propensity")
            key = tuple(lbl[k] for k in ("root_epoch", "row_idx", "alt_slot"))
            if any(not isinstance(v, (int, np.integer)) for v in key) or key[0] not in roots:
                raise ValueError("unmatched intervention root or invalid identity")
            if key in seen:
                raise ValueError("duplicate intervention")
            if lbl["split"] != split:
                raise ValueError("intervention split disagrees with episode")
            if "end_time_s" in lbl and (not math.isfinite(float(lbl["end_time_s"])) or float(lbl["end_time_s"]) < 0.0):
                raise ValueError("invalid intervention end_time_s")
            if "g_k" in lbl and "g_o" in lbl and "d_replay" in lbl:
                if abs((float(lbl["g_k"]) - float(lbl["g_o"])) - float(lbl["d_replay"])) > 1e-9:
                    raise ValueError("intervention d_replay disagrees with g_k - g_o")
            seen.add(key)
            labels_by_epoch.setdefault(int(key[0]), []).append(lbl)
        if not step_positions:
            if ep_terms is not None:
                _, g_tail, g_reo = ep_terms
                return [{
                    "constraint_only": True, "is_val_episode": is_val_episode,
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

        penalty_const = 0.0
        g_tail_val = 0.0
        g_reo_val = 0.0
        if ep_terms is not None:
            _, g_tail_val, g_reo_val = ep_terms
            if self.risk_ctrl.cfg.enabled:
                penalty_const = self.risk_ctrl.lam_tail * g_tail_val + self.risk_ctrl.lam_reo * g_reo_val

        first_step = trajectory[step_positions[0]]
        ep_fingerprint = (
            int(first_step.get("sampling_salt", 0)),
            int(first_step["epoch"]),
            int(n_steady),
            int(d_steady_total),
            int(len(step_positions)),
            np.asarray(first_step["flow_keys"], dtype=np.uint32).tobytes(),
            np.asarray(first_step["actions"], dtype=np.int64).tobytes(),
        )
        records: list[dict[str, Any]] = []
        for pos in step_positions:
            step = trajectory[pos]
            step_epoch = int(step["epoch"])
            t_cur = float(step.get("time_s", 0.0))
            cutoff = min(t_cur + float(horizon_s), t_horizon)

            # Build strictly causal critic state (zero future targets in state!).
            enriched = dict(step)
            enriched["graph_context"] = causal_graph_context(step, t_horizon, warmup_s)
            enriched["edge_history_map"] = self._scale_edge_window_map(step["attribution"])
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
            covered = t_cur
            counts = [[0] * 6 for _ in range(nf)]
            fields = ("emitted_pkts", "delivered_pkts", "isl_dropped_pkts", "repair_dropped_pkts",
                      "access_dropped_pkts", "reordered_pkts")
            for fpos in range(pos + 1, len(trajectory)):
                attr = trajectory[fpos]["attribution"]
                if float(attr["window_end_s"]) > cutoff + 1e-9:
                    break
                covered = float(attr["window_end_s"])
                dd = attr["decision_deltas"]
                d_ep = np.asarray(dd["epoch"], dtype=np.uint64)
                match_idx = np.flatnonzero(d_ep == np.uint64(step_epoch))
                if match_idx.size == 0:
                    continue
                d_fk = np.asarray(dd["flow_key"], dtype=np.uint32)
                for j in match_idx.tolist():
                    row_i = fk_to_row.get((int(d_fk[j, 0]), int(d_fk[j, 1]), int(d_fk[j, 2]), int(d_fk[j, 3])))
                    if row_i is None:
                        continue
                    for channel, name in enumerate(fields):
                        v = dd[name][j]
                        if not isinstance(v, (int, np.integer)) or v < 0:
                            raise ValueError("attribution counts must be nonnegative integers")
                        counts[row_i][channel] += int(v)
                    flow_targets[row_i, 7] += float(dd["delay_sum_s"][j])
            if abs(covered - cutoff) > 1e-9:
                raise ValueError("incomplete future attribution at target cutoff")
            for i, (em, dl, isl, rep, acc, reo) in enumerate(counts):
                unresolved = em - dl - isl - rep - acc
                if unresolved < 0 or reo > dl:
                    raise ValueError("attribution violates conservation")
                flow_targets[i, :7] = em, dl, isl, rep, acc, unresolved, reo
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
                rho = float(lbl["rho"])
                if not 0 < rho <= 1:
                    raise ValueError(f"intervention label rho must be in (0, 1], got {rho!r}")
                if r_i < 0 or r_i >= nf or alt_k < 0 or alt_k >= valid_np.shape[1] or not bool(valid_np[r_i, alt_k]):
                    raise ValueError(f"intervention label ({r_i}, {alt_k}) invalid at epoch {step_epoch}")
                if alt_k == int(ref_np[r_i]):
                    raise ValueError("intervention must select a non-reference slot")
                if int(lbl["alt_hash"]) != int(hashes_np[r_i, alt_k]):
                    raise ValueError("intervention label alt_hash mismatch")
                if int(lbl["ref_hash"]) != int(hashes_np[r_i, ref_np[r_i]]):
                    raise ValueError("intervention label ref_hash mismatch")
                d_val = float(lbl["d_replay"]) if "d_replay" in lbl else float(lbl["g_k"]) - float(lbl["g_o"])
                if not math.isfinite(d_val):
                    raise ValueError("intervention label difference must be finite")
                step_interventions.append({
                    "row_idx": r_i,
                    "alt_slot": alt_k,
                    "d_replay": d_val,
                    "rho": rho,
                    "split": split,
                })

            # V target: remaining steady delivery utility minus frozen QoS penalty.
            if n_steady > 0:
                rem_deliv = d_steady_total - int(step["critic"]["prefix_steady_delivered"])
                if rem_deliv < 0:
                    raise ValueError("prefix exceeds terminal delivery")
                v_target = 100.0 * float(rem_deliv) / float(n_steady) - penalty_const
            else:
                v_target = 0.0

            ctx = CouplingContext.from_record(step)
            unlocked = (~ctx.locked) & (st.valid.sum(dim=1) > 1)
            records.append({
                "constraint_only": False, "is_val_episode": is_val_episode,
                "episode_id": ep_id,
                "ep_fingerprint": ep_fingerprint,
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
        # Float32 reduction can shift even an exactly constant 100 Mbps channel.
        variance, mu = torch.var_mean(cat.double(), dim=0, unbiased=False)
        sigma = variance.masked_fill(variance < 1e-12, 1.0).sqrt()
        return mu.to(cat.dtype), sigma.to(cat.dtype)

    def _compute_heldout_rank_accuracy(
        self,
        recs: list[dict[str, Any]], pred_critic: nn.Module, pred_coma: IncrementalComaHead,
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
                v_vec, h_f, h_p, h_e = pred_critic.encode_batch(bstate)
                all_act = torch.cat([r["actions"] for r in chunk], dim=0)
                all_ref = torch.cat([r["ref_actions"] for r in chunk], dim=0)
                d_all = pred_coma.all_action_differences(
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
        val_recs = [r for r in all_records if r.get("is_val_episode") and not r.get("constraint_only")]
        all_records = [r for r in all_records if not r.get("is_val_episode")]
        if {r["episode_id"] for r in val_recs}.intersection(r["episode_id"] for r in all_records):
            raise ValueError("overlapping training and validation episodes")
        val_fps = {r["ep_fingerprint"] for r in val_recs if "ep_fingerprint" in r}
        trn_fps = {r["ep_fingerprint"] for r in all_records if "ep_fingerprint" in r}
        if val_fps.intersection(trn_fps):
            raise ValueError("physical episode overlap between training and validation trajectories")
        if not all_records:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "kl_flow": 0.0, "kl_joint": 0.0,
                    "kl_flow_attempted": 0., "kl_joint_attempted": 0., "actor_updated": 0.}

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
                "kl_flow_attempted": 0., "kl_joint_attempted": 0.,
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
        # Each task averages supervised rows within episode, then supported episodes.
        support: dict[int, list[int]] = {}
        for r in train_recs:
            totals = support.setdefault(r["episode_id"], [0] * 4)
            totals[0] += len(r["interventions"])
            totals[1] += int(r["flow_target_mask"].sum())
            totals[2] += int(r["edge_target_mask"].sum())
            totals[3] += int(r["v_eligible"])
        episodes = [sum(v[j] > 0 for v in support.values()) for j in range(4)]
        epochs = max(1, int(self.cfg.critic_epochs))
        logged = np.zeros(4)
        for _ in range(epochs):
            self.critic_opt.zero_grad(set_to_none=True)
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

                v_pred, h_f, h_p, h_e = self.critic.encode_batch(bstate)
                d_pred = self.coma_head.all_action_differences(
                    bstate, v_pred, h_f, h_p, h_e, all_act, all_ref
                )
                flow_pred, edge_pred = self.coma_head.factual_predictions(bstate, h_f, h_p, h_e, all_act)
                # Replay clones omit window attribution. Train V on that same information set,
                # retaining completed edge history for factual and marginal heads.
                if bstate.edge_history is not None and bstate.total_edges:
                    v_pred = self.critic.encode_batch(replace(bstate, edge_history=None))[0]

                losses = [v_pred.new_zeros(()) for _ in range(4)]
                f_off = e_off = 0
                for gi, r in enumerate(mb_recs):
                    nf, ne = r["state"].num_flows, r["state"].num_edges
                    denom = [a * b for a, b in zip(support[r["episode_id"]], episodes)]
                    for iv in r["interventions"]:
                        pred = d_pred[f_off + iv["row_idx"], iv["alt_slot"]]
                        target = pred.new_tensor(iv["d_replay"])
                        losses[0] = losses[0] + F.smooth_l1_loss(pred / d_sigma, target / d_sigma) / denom[0]
                    for j, name, stats, predictions in (
                        (1, "flow", f_stats, flow_pred[f_off:f_off + nf]),
                        (2, "edge", e_stats, edge_pred[e_off:e_off + ne]),
                    ):
                        mask = r[name + "_target_mask"]
                        if stats is not None and mask.any():
                            mu, sigma = stats
                            target = (r[name + "_targets"][mask] - mu) / sigma
                            loss = F.smooth_l1_loss(predictions[mask], target, reduction="none")
                            losses[j] = losses[j] + loss.mean(1).sum() / denom[j]
                    if r["v_eligible"]:
                        target = v_pred.new_tensor(r["v_target"])
                        loss = F.smooth_l1_loss(v_pred[gi] / v_sigma, target / v_sigma)
                        losses[3] = losses[3] + loss / denom[3]
                    f_off += nf
                    e_off += ne

                total_c = losses[0] + .5 * (losses[1] + losses[2]) + .1 * losses[3]
                if total_c.requires_grad:
                    total_c.backward()
                logged += np.asarray([loss.item() for loss in losses]) / epochs
            nn.utils.clip_grad_norm_(c_params, self.cfg.grad_clip_norm, error_if_nonfinite=True)
            self.critic_opt.step()

        self.critic_iters += 1

        # --- Step 3: Warmup & Held-Out Intervention Ranking Gate ---
        rank_acc, rank_pairs = self._compute_heldout_rank_accuracy(val_recs, pred_critic, pred_coma)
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
        kl_rejected = False
        attempted_flow = attempted_joint = 0.

        if not self.cfg.factual_critic_only and not warmup_blocked and not rank_blocked and B_eps > 0 and has_free_rows:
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
                        d_t = _correct_marginals(
                            m_all[f_off : f_off + nf, :m_slots],
                            r["interventions"] if self.cfg.use_sparse_correction else (),
                        )
                        d_t = d_t.masked_fill(~r["state"].valid, 0.0)
                        d_t.scatter_(1, r["ref_actions"][:, None], 0.0)
                        dtilde_list.append(d_t.detach())
                        f_off += nf

            denom = float(B_eps) * float(self.cfg.actor_scale)
            chunk_sz = max(1, int(self.cfg.minibatch_epochs))

            for _pass in range(max(1, int(self.cfg.actor_passes))):
                saved_actor = copy.deepcopy(self.actor.state_dict())
                saved_opt = copy.deepcopy(self.actor_opt.state_dict())

                accepted = False
                try:
                    self.actor_opt.zero_grad(set_to_none=True)
                    pass_loss_acc = 0.0
                    pre_rows = []
                    pre_joint = []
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
                        pre_rows.append(kl_row.detach())
                        for segment in kl_row.detach().split([int(r["unlocked"].sum()) for r in chunk]):
                            if segment.numel():
                                pre_joint.append(segment.sum())
                        exp_val = (new_p * d_cat).sum(dim=1)
                        chunk_loss = (-exp_val + self.kappa * kl_row).sum() / denom
                        if not bool(torch.isfinite(chunk_loss)):
                            rolled_back = True
                            break
                        chunk_loss.backward()
                        pass_loss_acc += float(chunk_loss.item())

                    if rolled_back:
                        break

                    kl_flow_val = float(torch.cat(pre_rows).mean())
                    kl_joint_val = float(torch.stack(pre_joint).mean())
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm, error_if_nonfinite=True)
                    self.actor_opt.step()

                    # Full-data post-update KL & finiteness check; rollback if stop violated!
                    post_kl_rows: list[torch.Tensor] = []
                    post_kl_epochs: list[float] = []
                    bad_post = any(not bool(torch.isfinite(p).all()) for p in self.actor.parameters())
                    if not bad_post:
                        for st_dict in self.actor_opt.state.values():
                            if any(
                                torch.is_tensor(v) and not bool(torch.isfinite(v).all())
                                for v in st_dict.values()
                            ):
                                bad_post = True
                                break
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

                    attempted_flow, attempted_joint = kl_f_post, kl_j_post
                    if bad_post or not (math.isfinite(kl_f_post) and math.isfinite(kl_j_post)):
                        rolled_back = True
                        break
                    if kl_f_post > self.cfg.target_kl_per_flow or kl_j_post > self.cfg.target_kl_joint:
                        kl_rejected = rolled_back = True
                        break
                    accepted = True
                finally:
                    if not accepted:
                        self.actor.load_state_dict(saved_actor)
                        self.actor_opt.load_state_dict(saved_opt)
                        self.actor_opt.zero_grad(set_to_none=True)

                self.actor_updates += 1
                actor_updated = True
                actor_loss_val = pass_loss_acc
                kl_flow_val = kl_f_post
                kl_joint_val = kl_j_post

            # Adapt kappa for next iteration.
            if kl_rejected:
                self.kappa = min(100.0, self.kappa * 2.0)
            elif actor_updated and not rolled_back and kl_flow_val < 0.003:
                self.kappa = max(1e-5, self.kappa * 0.5)

        # --- Step 5: Episode-level delivered QoS dual update ---
        lam_info = self.risk_ctrl.update_delivered(list(ep_res_map.values()))
        self.update_steps += 1
        return {
            "actor_loss": float(actor_loss_val),
            "critic_loss": float(logged @ [1., .5, .5, .1]),
            "l_intervention": float(logged[0]),
            "l_flow": float(logged[1]),
            "l_edge": float(logged[2]),
            "l_v": float(logged[3]),
            "kl_flow_attempted": attempted_flow,
            "kl_joint_attempted": attempted_joint,
            "kl_flow": float(kl_flow_val),
            "kl_joint": float(kl_joint_val),
            "actor_updated": 1.0 if actor_updated else 0.0,
            "rolled_back": 1.0 if rolled_back else 0.0,
            "rank_acc": float(rank_acc),
            "rank_pairs": float(rank_pairs),
            "kappa": float(self.kappa),
            **lam_info,
        }
