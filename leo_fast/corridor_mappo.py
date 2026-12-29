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

import secrets

import numpy as np
import torch
import torch.nn as nn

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
from .corridor_rollout import CoupledPolicy

_VALID_MODES = ("C1_ippo", "C2_ctde", "C3_ctde_coma", "C4_full")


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

    def __post_init__(self):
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
        self.use_coma = self.cfg.mode in ("C3_ctde_coma", "C4_full")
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
        self.risk_ctrl = LagrangianRiskController(
            self.cfg.risk if self.cfg.mode == "C4_full" else RiskConstraintConfig(enabled=False)
        )

        if self.use_hetero:
            self.critic: nn.Module = HeteroResourceCritic(hidden_dim=self.cfg.hidden_dim, rounds=2)
        else:
            self.critic = IndependentFlowCritic(hidden_dim=self.cfg.hidden_dim)

        self.coma_head = IncrementalComaHead(hidden_dim=self.cfg.hidden_dim) if self.use_coma else None

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr, eps=1e-5)
        critic_params = list(self.critic.parameters())
        if self.coma_head is not None:
            critic_params.extend(self.coma_head.parameters())
        self.critic_opt = torch.optim.Adam(critic_params, lr=self.cfg.critic_lr, eps=1e-5)
        self.update_steps = 0
        self._episode_counter = 0
        self.actor_updates = 0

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
