"""Stage 1B PR5: Wide-Corridor Flow-Level CTDE-MAPPO Trainer.

Implements Sections 4.5-4.9 & Section 7.1 ablation ladder:
  - C1_ippo:      Independent scalar critic (no hetero graph, no COMA)
  - C2_ctde:      Hetero Resource-Competition Critic + physical-time GAE
  - C3_ctde_ecn:  C2 + ECN causal loss/timeout feedback
  - C4_full:      C3 + Incremental O(FKH) COMA counterfactual + Lagrangian risk constraints

Key guarantees:
  - Strict CPU execution (device='cpu').
  - Joint decision-epoch minibatching (never breaks a_{-f} resource-competition graphs).
  - Monitors both per-flow KL and joint KL with early stopping.
  - Pure Actor-only deployment checkpoint export (zero Critic tensors in deployment).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
)
from .corridor_models import CorridorActor, build_corridor_actor


@dataclass
class CorridorMAPPOConfig:
    mode: str = "C4_full"  # C1_ippo | C2_ctde | C3_ctde_ecn | C4_full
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
    beta: float = 0.5  # physical-time discount (s^-1); 0.0 = finite-horizon ablation
    eta: float = 1.0   # physical-time GAE trace decay (s^-1)
    coma_blend: float = 1.0  # weight on COMA counterfactual baseline in C4_full
    risk: RiskConstraintConfig = field(default_factory=RiskConstraintConfig)


class CorridorMAPPOTrainer:
    """Dedicated flow-level CTDE-MAPPO trainer (separate from legacy per-packet DDQN)."""

    def __init__(self, cfg: CorridorMAPPOConfig | None = None, *, seed: int = 0) -> None:
        self.cfg = cfg or CorridorMAPPOConfig()
        if self.cfg.mode not in ("C1_ippo", "C2_ctde", "C3_ctde_ecn", "C4_full"):
            raise ValueError(f"Unknown CorridorMAPPO mode: {self.cfg.mode}")
        torch.manual_seed(int(seed))
        self.device = torch.device("cpu")
        self.actor: CorridorActor = build_corridor_actor(hidden_dim=self.cfg.hidden_dim, device="cpu")

        self.use_hetero = self.cfg.mode != "C1_ippo"
        self.use_coma = self.cfg.mode == "C4_full"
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

    def export_actor_state(self) -> dict[str, torch.Tensor]:
        """Export pure Actor-only deployment weights (zero Critic/COMA tensors)."""
        return {k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()}

    def load_actor_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.actor.load_state_dict(state_dict, strict=True)

    def _critic_value(self, state: PrivilegedCriticState) -> tuple[torch.Tensor, Any]:
        if self.use_hetero:
            v, h_f, h_p, h_e = self.critic.encode(state)
            return v, (h_f, h_p, h_e)
        return self.critic(state.flow_x), None

    def prepare_episode_records(
        self,
        trajectory: list[dict[str, Any]],
        summary: dict[str, Any],
        *,
        warmup_s: float = 3.0,
    ) -> list[dict[str, Any]]:
        """Convert one episode trajectory + critic snapshots into GAE-annotated joint-epoch records.

        Team reward aligns with steady delivery rate J_D = (delivered - drops) / N_steady
        plus explicit Lagrangian tail/reorder/switch risk penalties (Section 4.6 & 4.9).
        """
        active_steps = [s for s in trajectory if not s.get("done") and s["flow_x"].shape[0] > 0]
        if not active_steps:
            return []

        n_steady = float(max(1, int(summary.get("steady_emitted_packets", 1))))
        # Attach next-step critic snapshot as outcome of current decision epoch (causal attribution!).
        T = len(active_steps)
        rewards = np.zeros((T,), dtype=np.float32)
        dt_s = np.full((T,), 0.05, dtype=np.float32)
        dones = np.zeros((T,), dtype=np.bool_)
        dones[-1] = True
        values = np.zeros((T,), dtype=np.float32)

        states: list[PrivilegedCriticState] = []
        cached_v: list[torch.Tensor] = []
        cached_enc: list[Any] = []
        tail_costs: list[float] = []
        reo_costs: list[float] = []
        sw_costs: list[float] = []

        # Map step epoch -> next step's critic delta (outcome realized after action installation).
        critic_by_idx = [s.get("critic") or {} for s in trajectory]
        step_positions = [i for i, s in enumerate(trajectory) if not s.get("done") and s["flow_x"].shape[0] > 0]

        with torch.no_grad():
            for idx, pos in enumerate(step_positions):
                step = trajectory[pos]
                st = build_privileged_critic_state(step, device="cpu", include_edges=self.use_hetero)
                states.append(st)
                v_t, enc = self._critic_value(st)
                values[idx] = float(v_t.item())
                cached_v.append(v_t)
                cached_enc.append(enc)

                outcome = critic_by_idx[pos + 1] if (pos + 1) < len(critic_by_idx) else critic_by_idx[pos]
                t_now = float(step.get("time_s", 0.0))
                if idx + 1 < T:
                    dt_s[idx] = max(0.01, float(active_steps[idx + 1].get("time_s", t_now + 0.05)) - t_now)

                # Normalized throughput reward aligned with steady DR (zero denominator cheating!).
                deliv = float(outcome.get("delta_delivered", 0))
                isl_d = float(outcome.get("delta_isl_drops", 0))
                rep_d = float(outcome.get("delta_repair_drops", 0))
                scale = 100.0 / n_steady  # Episode total return ~ 100 * DR for well-scaled critic gradients
                # Downweight warmup epochs gently so steady window [3, 18) dominates objective.
                w_win = 1.0 if t_now >= warmup_s else 0.25
                base_r = w_win * scale * (deliv - 0.5 * (isl_d + rep_d))

                tc, rc, sc = self.risk_ctrl.epoch_costs(outcome, st.num_flows)
                if t_now >= warmup_s:
                    tail_costs.append(tc)
                    reo_costs.append(rc)
                    sw_costs.append(sc)
                rewards[idx] = self.risk_ctrl.penalized_reward(base_r, tc, rc, sc)

        adv_gae, ret_gae = compute_physical_time_gae(
            rewards, values, dt_s, dones, last_value=0.0, beta=self.cfg.beta, eta=self.cfg.eta
        )

        # Compute per-flow advantages (with exact COMA counterfactual credit cf_adv in C4_full).
        records: list[dict[str, Any]] = []
        with torch.no_grad():
            for idx, step in enumerate(active_steps):
                st = states[idx]
                act_t = torch.as_tensor(step["actions"], dtype=torch.long)
                old_lp = torch.as_tensor(step["log_probs"], dtype=torch.float32)
                unlocked = st.valid.sum(dim=1) > 1

                if self.use_coma and self.coma_head is not None:
                    v_t = cached_v[idx]
                    h_f, h_p, h_e = cached_enc[idx]
                    logits = self.actor(st.flow_x, st.path_x, st.valid)
                    probs = torch.softmax(logits, dim=-1)
                    _, _, cf_adv = self.coma_head.joint_q_and_counterfactual_baselines(
                        st, v_t, h_f, h_p, h_e, act_t, probs
                    )
                    # Exact COMA counterfactual credit: cf_adv = Q_w(S, a) - b_f(S, a_{-f}).
                    cf_delta = torch.clamp(cf_adv, min=-10.0, max=10.0)
                    flow_adv = torch.full((st.num_flows,), float(adv_gae[idx]), dtype=torch.float32)
                    flow_adv = flow_adv + float(self.cfg.coma_blend) * cf_delta
                else:
                    flow_adv = torch.full((st.num_flows,), float(adv_gae[idx]), dtype=torch.float32)

                records.append({
                    "state": st,
                    "actions": act_t,
                    "old_log_probs": old_lp,
                    "unlocked": unlocked,
                    "adv": flow_adv,
                    "ret": float(ret_gae[idx]),
                    "tail_cost": tail_costs[-1] if tail_costs else 0.0,
                    "reo_cost": reo_costs[-1] if reo_costs else 0.0,
                    "sw_cost": sw_costs[-1] if sw_costs else 0.0,
                })
        return records

    def update(self, all_records: list[dict[str, Any]], *, entropy_coef: float | None = None) -> dict[str, float]:
        """Run PPO epochs over joint decision-epoch records (preserving full resource graphs).

        Uses per-record gradient accumulation so peak autograd memory stays O(1) epochs
        instead of O(minibatch_epochs), and masks actor PPO/entropy/KL strictly to
        unlocked decision flows (valid.sum(dim=1) > 1) so dwell-locked flows never dilute
        policy gradients or entropy.
        """
        if not all_records:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "kl_flow": 0.0, "kl_joint": 0.0, "entropy": 0.0}

        # Normalize per-flow advantages across UNLOCKED decision flows only.
        unlocked_advs = [r["adv"][r["unlocked"]] for r in all_records if bool(r["unlocked"].any())]
        if unlocked_advs:
            flat_adv = torch.cat(unlocked_advs, dim=0)
        else:
            flat_adv = torch.cat([r["adv"] for r in all_records], dim=0)
        adv_mean = float(flat_adv.mean().item())
        adv_std = float(flat_adv.std(unbiased=False).item()) + 1e-8

        ent_c = self.cfg.entropy_coef if entropy_coef is None else float(entropy_coef)
        n_recs = len(all_records)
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

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)

                mb_n = float(mb_idx.size)
                active_actor_recs = sum(1 for ri in mb_idx if bool(all_records[int(ri)]["unlocked"].any()))
                actor_denom = float(max(1, active_actor_recs))

                pi_loss_val = 0.0
                ent_val = 0.0
                v_loss_val = 0.0
                kl_f_sum = 0.0
                kl_j_sum = 0.0
                flow_cnt = 0

                for ri in mb_idx:
                    rec = all_records[int(ri)]
                    st: PrivilegedCriticState = rec["state"]
                    act_t = rec["actions"]
                    old_lp = rec["old_log_probs"]
                    unlocked = rec["unlocked"]

                    # Actor PPO clipped objective (strictly on unlocked decision flows).
                    if bool(unlocked.any()):
                        adv_n = (rec["adv"][unlocked] - adv_mean) / adv_std
                        new_lp, ent = self.actor.evaluate_actions(
                            st.flow_x[unlocked], st.path_x[unlocked], st.valid[unlocked], act_t[unlocked]
                        )
                        log_ratio = new_lp - old_lp[unlocked]
                        ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                        surr1 = ratio * adv_n
                        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_n
                        pi_i = -torch.minimum(surr1, surr2).mean()
                        ent_i = ent.mean()
                        actor_loss_i = (pi_i - ent_c * ent_i) / actor_denom
                        actor_loss_i.backward()

                        pi_loss_val += float(actor_loss_i.item())
                        ent_val += float(ent_i.item()) / actor_denom
                        n_u = int(unlocked.sum().item())
                        with torch.no_grad():
                            approx_kl_f = float(((ratio - 1.0) - log_ratio).mean().item())
                            approx_kl_j = float(torch.abs(log_ratio.sum()).item())
                            kl_f_sum += approx_kl_f * n_u
                            kl_j_sum += approx_kl_j
                            flow_cnt += n_u

                    # Critic + COMA Q-value MSE loss against lambda-return (O(1) autograd memory).
                    target_r = torch.tensor(rec["ret"], dtype=torch.float32)
                    v_pred, enc = self._critic_value(st)
                    v_i = 0.5 * (v_pred - target_r).pow(2)

                    if self.use_coma and self.coma_head is not None and enc is not None:
                        h_f, h_p, h_e = enc
                        with torch.no_grad():
                            probs = torch.softmax(self.actor(st.flow_x, st.path_x, st.valid), dim=-1)
                        q_pred, _, _ = self.coma_head.joint_q_and_counterfactual_baselines(
                            st, v_pred.detach(), h_f, h_p, h_e, act_t, probs
                        )
                        v_i = v_i + 0.5 * self.cfg.q_coef * (q_pred - target_r).pow(2)

                    critic_loss_i = (self.cfg.value_coef / mb_n) * v_i
                    critic_loss_i.backward()
                    v_loss_val += float(critic_loss_i.item())

                if active_actor_recs > 0:
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
                    self.actor_opt.step()

                nn.utils.clip_grad_norm_(c_params, self.cfg.grad_clip_norm)
                self.critic_opt.step()

                mean_kl_f = kl_f_sum / max(1, flow_cnt)
                mean_kl_j = kl_j_sum / actor_denom
                actor_losses.append(pi_loss_val)
                critic_losses.append(v_loss_val)
                kl_flows.append(mean_kl_f)
                kl_joints.append(mean_kl_j)
                entropies.append(ent_val)

                if flow_cnt > 0 and mean_kl_f > self.cfg.target_kl_per_flow:
                    early_stopped = True
                    break
            if early_stopped:
                break

        # Update Lagrangian multipliers on batch means.
        lam_info = self.risk_ctrl.update_multipliers(
            float(np.mean([r["tail_cost"] for r in all_records])),
            float(np.mean([r["reo_cost"] for r in all_records])),
            float(np.mean([r["sw_cost"] for r in all_records])),
        )
        self.update_steps += 1
        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "kl_flow": float(np.mean(kl_flows)),
            "kl_joint": float(np.mean(kl_joints)),
            "entropy": float(np.mean(entropies)),
            "early_stopped": 1.0 if early_stopped else 0.0,
            **lam_info,
        }
