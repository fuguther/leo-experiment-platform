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
        tail_costs: list[float] = []
        reo_costs: list[float] = []
        sw_costs: list[float] = []

        # Map step epoch -> next step's critic delta (outcome realized after action installation).
        critic_by_idx = [s.get("critic") or {} for s in trajectory]
        step_positions = [i for i, s in enumerate(trajectory) if not s.get("done") and s["flow_x"].shape[0] > 0]

        with torch.no_grad():
            for idx, pos in enumerate(step_positions):
                step = trajectory[pos]
                st = build_privileged_critic_state(step, device="cpu")
                states.append(st)
                v_t, _ = self._critic_value(st)
                values[idx] = float(v_t.item())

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

        # Compute per-flow advantages (with COMA counterfactual baseline in C4_full).
        records: list[dict[str, Any]] = []
        with torch.no_grad():
            for idx, step in enumerate(active_steps):
                st = states[idx]
                act_t = torch.as_tensor(step["actions"], dtype=torch.long)
                old_lp = torch.as_tensor(step["log_probs"], dtype=torch.float32)

                if self.use_coma and self.coma_head is not None:
                    v_t, enc = self._critic_value(st)
                    h_f, h_p, h_e = enc
                    logits = self.actor(st.flow_x, st.path_x, st.valid)
                    probs = torch.softmax(logits, dim=-1)
                    _, baselines, cf_adv = self.coma_head.joint_q_and_counterfactual_baselines(
                        st, v_t, h_f, h_p, h_e, act_t, probs
                    )
                    # Section 4.7: tilde_A_f = A_n^GAE + blend * (V(S) - stopgrad(b_f))
                    # Note: (V - b_f) centers per-flow credit around team GAE cleanly!
                    cf_delta = torch.clamp(v_t - baselines, min=-10.0, max=10.0)
                    flow_adv = torch.full((st.num_flows,), float(adv_gae[idx]), dtype=torch.float32)
                    flow_adv = flow_adv + float(self.cfg.coma_blend) * cf_delta
                else:
                    flow_adv = torch.full((st.num_flows,), float(adv_gae[idx]), dtype=torch.float32)

                records.append({
                    "state": st,
                    "actions": act_t,
                    "old_log_probs": old_lp,
                    "adv": flow_adv,
                    "ret": float(ret_gae[idx]),
                    "tail_cost": tail_costs[-1] if tail_costs else 0.0,
                    "reo_cost": reo_costs[-1] if reo_costs else 0.0,
                    "sw_cost": sw_costs[-1] if sw_costs else 0.0,
                })
        return records

    def update(self, all_records: list[dict[str, Any]], *, entropy_coef: float | None = None) -> dict[str, float]:
        """Run PPO epochs over joint decision-epoch records (preserving full resource graphs)."""
        if not all_records:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "kl_flow": 0.0, "kl_joint": 0.0, "entropy": 0.0}

        # Normalize per-flow advantages across batch.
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

        for _ in range(self.cfg.ppo_epochs):
            perm = rng.permutation(n_recs)
            for start in range(0, n_recs, self.cfg.minibatch_epochs):
                mb_idx = perm[start : start + self.cfg.minibatch_epochs]
                if mb_idx.size == 0:
                    continue

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)

                pi_loss_sum = torch.zeros((), dtype=torch.float32)
                ent_sum = torch.zeros((), dtype=torch.float32)
                v_loss_sum = torch.zeros((), dtype=torch.float32)
                kl_f_sum = 0.0
                kl_j_sum = 0.0
                flow_cnt = 0

                for ri in mb_idx:
                    rec = all_records[int(ri)]
                    st: PrivilegedCriticState = rec["state"]
                    act_t = rec["actions"]
                    old_lp = rec["old_log_probs"]
                    adv_n = (rec["adv"] - adv_mean) / adv_std

                    # Actor PPO clipped objective (per-flow surrogate + joint KL monitoring).
                    new_lp, ent = self.actor.evaluate_actions(st.flow_x, st.path_x, st.valid, act_t)
                    log_ratio = new_lp - old_lp
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                    surr1 = ratio * adv_n
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_n
                    pi_loss_sum = pi_loss_sum - torch.minimum(surr1, surr2).mean()
                    ent_sum = ent_sum + ent.mean()

                    with torch.no_grad():
                        approx_kl_f = float(((ratio - 1.0) - log_ratio).mean().item())
                        approx_kl_j = float(torch.abs(log_ratio.sum()).item())
                        kl_f_sum += approx_kl_f * st.num_flows
                        kl_j_sum += approx_kl_j
                        flow_cnt += st.num_flows

                    # Critic + COMA Q-value MSE loss against lambda-return.
                    target_r = torch.tensor(rec["ret"], dtype=torch.float32)
                    v_pred, enc = self._critic_value(st)
                    v_loss_sum = v_loss_sum + 0.5 * (v_pred - target_r).pow(2)

                    if self.use_coma and self.coma_head is not None and enc is not None:
                        h_f, h_p, h_e = enc
                        with torch.no_grad():
                            probs = torch.softmax(self.actor(st.flow_x, st.path_x, st.valid), dim=-1)
                        q_pred, _, _ = self.coma_head.joint_q_and_counterfactual_baselines(
                            st, v_pred.detach(), h_f, h_p, h_e, act_t, probs
                        )
                        v_loss_sum = v_loss_sum + 0.5 * self.cfg.q_coef * (q_pred - target_r).pow(2)

                mb_n = float(mb_idx.size)
                actor_loss = (pi_loss_sum / mb_n) - ent_c * (ent_sum / mb_n)
                critic_loss = self.cfg.value_coef * (v_loss_sum / mb_n)

                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
                self.actor_opt.step()

                critic_loss.backward()
                c_params = list(self.critic.parameters())
                if self.coma_head is not None:
                    c_params.extend(self.coma_head.parameters())
                nn.utils.clip_grad_norm_(c_params, self.cfg.grad_clip_norm)
                self.critic_opt.step()

                mean_kl_f = kl_f_sum / max(1, flow_cnt)
                mean_kl_j = kl_j_sum / mb_n
                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                kl_flows.append(mean_kl_f)
                kl_joints.append(mean_kl_j)
                entropies.append(float((ent_sum / mb_n).item()))

                if mean_kl_f > self.cfg.target_kl_per_flow:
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
