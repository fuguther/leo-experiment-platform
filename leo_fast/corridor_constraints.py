"""Stage 1B PR5: Continuous Physical-Time GAE & Lagrangian CVaR/Risk Constraints.

Implements Sections 4.5, 4.6, and 4.9 of codex_wide_corridor_ctde_spec.md:
- Continuous physical-time GAE (reference: 11_gnn_mappo physical_time_gae.py:38-76)
  with beta=0.5 s^-1, eta=1.0 s^-1 (and beta=0 finite-horizon ablation support).
- Primal-dual Lagrangian constraint multipliers (reference: 02_primal primal_cvar.py)
  covering tail delay (with dropped packets penalized at delay_cap so dropping
  packets can NEVER improve tail cost!), reordering rate, and switch churn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


def compute_physical_time_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dt_s: np.ndarray,
    dones: np.ndarray,
    *,
    last_value: float = 0.0,
    beta: float = 0.5,
    eta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute continuous physical-time GAE advantages and lambda-returns.

    gamma_n = exp(-beta * dt_n), lambda_n = exp(-eta * dt_n).
    Setting beta=0.0 yields the exact finite-horizon undiscounted ablation (Section 4.5).
    """
    T = int(rewards.shape[0])
    adv = np.zeros((T,), dtype=np.float32)
    gae = 0.0
    for t in range(T - 1, -1, -1):
        dt = max(0.0, float(dt_s[t]))
        gamma = math.exp(-beta * dt) if beta > 0.0 else 1.0
        lam = math.exp(-eta * dt) if eta > 0.0 else 1.0
        non_term = 0.0 if bool(dones[t]) else 1.0
        v_next = float(last_value) if t == T - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * non_term * v_next - float(values[t])
        gae = delta + gamma * lam * non_term * gae
        adv[t] = float(gae)
    returns = adv + values.astype(np.float32)
    return adv, returns


@dataclass
class RiskConstraintConfig:
    enabled: bool = True
    tail_delay_limit_s: float = 0.22
    drop_delay_cap_s: float = 0.50
    reorder_limit: float = 0.05
    switch_limit_per_flow: float = 0.15
    lr_dual: float = 0.05
    max_lambda: float = 5.0


class LagrangianRiskController:
    """Positive projected dual multipliers for tail delay, reordering, and switch churn."""

    def __init__(self, cfg: RiskConstraintConfig | None = None) -> None:
        self.cfg = cfg or RiskConstraintConfig()
        self.lam_tail = 0.0
        self.lam_reo = 0.0
        self.lam_sw = 0.0

    def epoch_costs(self, critic_snap: dict, num_flows: int) -> tuple[float, float, float]:
        """Compute per-epoch (tail_cost, reorder_cost, switch_cost).

        Critically prevents 'dropping packets to reduce delay' by assigning every
        dropped packet the ceiling delay drop_delay_cap_s (Section 4.9)!
        """
        emitted = max(1, int(critic_snap.get("delta_emitted", 0)))
        delivered = int(critic_snap.get("delta_delivered", 0))
        drops = int(critic_snap.get("delta_isl_drops", 0)) + int(critic_snap.get("delta_repair_drops", 0))
        reordered = int(critic_snap.get("delta_reordered", 0))
        switches = int(critic_snap.get("delta_switches", 0))
        max_dly = float(critic_snap.get("delta_max_delay_s", 0.0))
        dly_sum = float(critic_snap.get("delta_delay_sum_s", 0.0))

        # Censored effective tail delay: dropped packets count at drop_delay_cap_s!
        total_resolved = max(1, delivered + drops)
        mean_eff_dly = (dly_sum + drops * self.cfg.drop_delay_cap_s) / float(total_resolved)
        eff_tail_dly = max(max_dly, mean_eff_dly)
        tail_cost = max(0.0, eff_tail_dly - self.cfg.tail_delay_limit_s)
        reo_cost = float(reordered) / float(max(1, delivered))
        sw_cost = float(switches) / float(max(1, num_flows))
        return tail_cost, reo_cost, sw_cost

    def penalized_reward(
        self,
        base_reward: float,
        tail_cost: float,
        reo_cost: float,
        sw_cost: float,
    ) -> float:
        if not self.cfg.enabled:
            return base_reward
        return float(
            base_reward
            - self.lam_tail * tail_cost
            - self.lam_reo * max(0.0, reo_cost - self.cfg.reorder_limit)
            - self.lam_sw * max(0.0, sw_cost - self.cfg.switch_limit_per_flow)
        )

    def update_multipliers(
        self,
        mean_tail_cost: float,
        mean_reo_cost: float,
        mean_sw_cost: float,
    ) -> dict[str, float]:
        if not self.cfg.enabled:
            return {"lam_tail": 0.0, "lam_reo": 0.0, "lam_sw": 0.0}
        lr = self.cfg.lr_dual
        cap = self.cfg.max_lambda
        self.lam_tail = float(np.clip(self.lam_tail + lr * mean_tail_cost, 0.0, cap))
        self.lam_reo = float(
            np.clip(self.lam_reo + lr * (mean_reo_cost - self.cfg.reorder_limit), 0.0, cap)
        )
        self.lam_sw = float(
            np.clip(self.lam_sw + lr * (mean_sw_cost - self.cfg.switch_limit_per_flow), 0.0, cap)
        )
        return {
            "lam_tail": self.lam_tail,
            "lam_reo": self.lam_reo,
            "lam_sw": self.lam_sw,
        }
