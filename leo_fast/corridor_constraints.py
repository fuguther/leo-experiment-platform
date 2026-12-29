"""Stage 1B PR5: Continuous Physical-Time GAE & Lagrangian CVaR/Risk Constraints.

Implements Sections 4.5, 4.6, and 4.9 of codex_wide_corridor_ctde_spec.md:
- Continuous physical-time GAE (reference: 11_gnn_mappo physical_time_gae.py:38-76)
  with beta=0.5 s^-1, eta=1.0 s^-1 (and beta=0 finite-horizon ablation support).
- Primal-dual Lagrangian constraint multipliers (reference: 02_primal primal_cvar.py)
  with:
  1. Strictly monotonic censored tail excess (dropping ANY packet with delay < drop_delay_cap_s
     strictly INCREASES tail cost, preventing the 99x100ms + 1x400ms drop-cheating exploit!).
  2. Signed constraint residuals for projected dual ascent so lambdas decrease cleanly under
     sustained compliance.
  3. Explicit zero-delivery episode penalty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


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
    """Projected dual multipliers for censored tail delay, reordering, and switch churn."""

    def __init__(self, cfg: RiskConstraintConfig | None = None) -> None:
        self.cfg = cfg or RiskConstraintConfig()
        self.lam_tail = 0.0
        self.lam_reo = 0.0
        self.lam_sw = 0.0

    def epoch_costs(self, critic_snap: dict, num_flows: int) -> tuple[float, float, float]:
        """Compute per-epoch (censored_tail_excess_s, reorder_rate, switch_rate_per_flow).

        Guarantees dropping a slow packet (< drop_delay_cap_s) ALWAYS strictly increases
        tail_cost, and zero-delivery epochs receive the full drop-cap excess penalty.
        """
        use_steady = "delta_steady_delivered" in critic_snap
        if use_steady:
            delivered = int(critic_snap.get("delta_steady_delivered", 0))
            drops = (
                int(critic_snap.get("delta_steady_isl_drops", 0))
                + int(critic_snap.get("delta_steady_repair_drops", 0))
                + int(critic_snap.get("delta_steady_access_drops", 0))
            )
            reordered = int(critic_snap.get("delta_steady_reordered", 0))
            dly_sum = float(critic_snap.get("delta_steady_delay_sum_s", 0.0))
            tail_exc_sum = float(critic_snap.get("delta_steady_tail_excess_s", 0.0))
        else:
            delivered = int(critic_snap.get("delta_delivered", 0))
            drops = int(critic_snap.get("delta_isl_drops", 0)) + int(critic_snap.get("delta_repair_drops", 0))
            reordered = int(critic_snap.get("delta_reordered", 0))
            dly_sum = float(critic_snap.get("delta_delay_sum_s", 0.0))
            max_dly = float(critic_snap.get("delta_max_delay_s", 0.0))
            # Synthetic fallback without per-packet excess sum: bound excess from delivered sum/max.
            mean_deliv = (dly_sum / float(delivered)) if delivered > 0 else 0.0
            tail_exc_sum = float(delivered) * max(0.0, mean_deliv - self.cfg.tail_delay_limit_s)
            if delivered > 0 and max_dly > self.cfg.tail_delay_limit_s and tail_exc_sum == 0.0:
                tail_exc_sum = max(0.0, max_dly - self.cfg.tail_delay_limit_s)

        switches = int(critic_snap.get("delta_switches", 0))
        cap_excess = max(0.0, self.cfg.drop_delay_cap_s - self.cfg.tail_delay_limit_s)
        total_resolved = delivered + drops

        if total_resolved == 0:
            # Zero resolved packets: no artificial bonus; neutral unless episode-level delivery is zero.
            tail_cost = 0.0
            reo_cost = 0.0
        else:
            # Exact per-resolved-packet censored tail excess:
            # Each delivered packet contributes max(0, delay - limit); each dropped packet contributes (cap - limit).
            # Dropping ANY packet with delay < drop_delay_cap_s strictly increases tail_cost!
            tail_cost = (tail_exc_sum + float(drops) * cap_excess) / float(total_resolved)
            reo_cost = float(reordered) / float(max(1, delivered)) if delivered > 0 else 1.0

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
        mean_tail_violation: float,
        mean_reo_rate: float,
        mean_sw_rate: float,
    ) -> dict[str, float]:
        """Projected dual ascent with SIGNED violations (lambdas decrease under compliance!).

        Args:
            mean_tail_violation: signed violation (e.g. episode censored_cvar1_s - tail_delay_limit_s).
            mean_reo_rate: realized episode steady reordering rate.
            mean_sw_rate: realized episode switches per active flow-epoch.
        """
        if not self.cfg.enabled:
            return {"lam_tail": 0.0, "lam_reo": 0.0, "lam_sw": 0.0}
        lr = self.cfg.lr_dual
        cap = self.cfg.max_lambda
        self.lam_tail = float(np.clip(self.lam_tail + lr * float(mean_tail_violation), 0.0, cap))
        self.lam_reo = float(
            np.clip(self.lam_reo + lr * (float(mean_reo_rate) - self.cfg.reorder_limit), 0.0, cap)
        )
        self.lam_sw = float(
            np.clip(self.lam_sw + lr * (float(mean_sw_rate) - self.cfg.switch_limit_per_flow), 0.0, cap)
        )
        return {
            "lam_tail": self.lam_tail,
            "lam_reo": self.lam_reo,
            "lam_sw": self.lam_sw,
        }
