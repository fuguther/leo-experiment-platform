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
    risk_mode: str = "legacy"  # "legacy" | "delivered"


class LagrangianRiskController:
    """Projected dual multipliers for censored tail delay, reordering, and switch churn."""

    def __init__(self, cfg: RiskConstraintConfig | None = None) -> None:
        self.cfg = cfg or RiskConstraintConfig()
        for name in (
            "tail_delay_limit_s",
            "drop_delay_cap_s",
            "reorder_limit",
            "switch_limit_per_flow",
            "lr_dual",
            "max_lambda",
        ):
            val = float(getattr(self.cfg, name))
            if not math.isfinite(val):
                raise ValueError(f"RiskConstraintConfig.{name} must be finite, got {val!r}")
        if self.cfg.lr_dual < 0 or self.cfg.max_lambda < 0:
            raise ValueError("lr_dual and max_lambda must be nonnegative")
        if self.cfg.risk_mode not in ("legacy", "delivered"):
            raise ValueError(f"Unknown risk_mode: {self.cfg.risk_mode!r}")
        if self.cfg.tail_delay_limit_s < 0.0 or self.cfg.drop_delay_cap_s < self.cfg.tail_delay_limit_s:
            raise ValueError("RiskConstraintConfig requires 0 <= tail_delay_limit_s <= drop_delay_cap_s")
        self.lam_tail = 0.0
        self.lam_reo = 0.0
        self.lam_sw = 0.0

    def epoch_costs(
        self,
        critic_snap: dict,
        num_flows: int,
        *,
        n_steady: float | None = None,
    ) -> tuple[float, float, float]:
        if self.cfg.risk_mode == "delivered":
            raise ValueError("epoch_costs is disabled in risk_mode='delivered' (use episode_terms)")
        """Compute per-epoch (censored_tail_excess_s, reorder_rate, switch_rate_per_flow).

        When `n_steady` (constant episode steady emission denominator) is supplied,
        tail excess is normalized by `n_steady` rather than per-epoch resolved count.
        This guarantees cross-interval monotonicity (BLOCKER 111-H): dropping or delaying
        ANY slow packet (< drop_delay_cap_s) across ANY epoch boundary ALWAYS strictly
        increases the summed episode tail cost!
        """
        use_steady = "delta_steady_delivered" in critic_snap
        if use_steady:
            if "delta_steady_tail_excess_s" in critic_snap and (
                not math.isfinite(self.cfg.tail_delay_limit_s)
                or not math.isfinite(self.cfg.drop_delay_cap_s)
                or abs(self.cfg.tail_delay_limit_s - 0.22) > 1e-9
                or abs(self.cfg.drop_delay_cap_s - 0.50) > 1e-9
            ):
                raise ValueError(
                    "Native C++ delta_steady_tail_excess_s uses fixed tail_delay_limit_s=0.22 and "
                    "drop_delay_cap_s=0.50; non-default thresholds are unsupported for native trajectories"
                )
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
            mean_deliv = (dly_sum / float(delivered)) if delivered > 0 else 0.0
            tail_exc_sum = float(delivered) * max(0.0, mean_deliv - self.cfg.tail_delay_limit_s)
            if delivered > 0 and max_dly > self.cfg.tail_delay_limit_s and tail_exc_sum == 0.0:
                tail_exc_sum = max(0.0, max_dly - self.cfg.tail_delay_limit_s)

        switches = int(critic_snap.get("delta_switches", 0))
        cap_excess = max(0.0, self.cfg.drop_delay_cap_s - self.cfg.tail_delay_limit_s)
        total_resolved = delivered + drops

        if total_resolved == 0:
            tail_cost = 0.0
            reo_cost = 0.0
        else:
            denom = float(max(1.0, n_steady)) if n_steady is not None else float(total_resolved)
            tail_cost = (tail_exc_sum + float(drops) * cap_excess) / denom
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
        if self.cfg.risk_mode == "delivered":
            raise ValueError("update_multipliers is disabled in risk_mode='delivered' (use update_delivered)")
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

    def episode_terms(self, summary: dict) -> tuple[float, float, float] | None:
        """Return (delivery_utility, g_tail, g_reo) for risk_mode='delivered', or None if N==0.

        Separates unconditional delivery utility 100*D/N from conditional delivered QoS
        residuals (tail1pct_mean_delay_s - tail_delay_limit_s, reordering_rate - reorder_limit).
        """
        if self.cfg.risk_mode != "delivered":
            raise ValueError("episode_terms requires risk_mode='delivered'")
        n_steady = int(summary.get("steady_emitted_packets", 0))
        if n_steady <= 0:
            return None
        d_steady = int(summary.get("steady_delivered_packets", 0))
        if d_steady <= 0:
            return (
                0.0,
                float(self.cfg.drop_delay_cap_s - self.cfg.tail_delay_limit_s),
                float(1.0 - self.cfg.reorder_limit),
            )
        w1 = summary.get("tail1pct_mean_delay_s")
        reo = summary.get("reordering_rate")
        if w1 is None or reo is None or not math.isfinite(float(w1)) or not math.isfinite(float(reo)):
            raise ValueError("positive delivery summary requires finite tail1pct_mean_delay_s and reordering_rate")
        util = 100.0 * float(d_steady) / float(n_steady)
        g_tail = float(w1) - float(self.cfg.tail_delay_limit_s)
        g_reo = float(reo) - float(self.cfg.reorder_limit)
        return util, g_tail, g_reo

    def episode_utility(self, summary: dict) -> float | None:
        terms = self.episode_terms(summary)
        if terms is None:
            return None
        util, g_tail, g_reo = terms
        if not self.cfg.enabled:
            return util
        return float(util - self.lam_tail * g_tail - self.lam_reo * g_reo)

    def update_delivered(self, residuals: list[tuple[float, float]]) -> dict[str, float]:
        """Projected signed dual ascent once per eligible episode (lam_sw stays 0.0)."""
        if self.cfg.risk_mode != "delivered":
            raise ValueError("update_delivered requires risk_mode='delivered'")
        self.lam_sw = 0.0
        if not self.cfg.enabled or not residuals:
            return {"lam_tail": self.lam_tail, "lam_reo": self.lam_reo, "lam_sw": 0.0}
        mean_tail = float(np.mean([float(r[0]) for r in residuals]))
        mean_reo = float(np.mean([float(r[1]) for r in residuals]))
        lr = self.cfg.lr_dual
        cap = self.cfg.max_lambda
        self.lam_tail = float(np.clip(self.lam_tail + lr * mean_tail, 0.0, cap))
        self.lam_reo = float(np.clip(self.lam_reo + lr * mean_reo, 0.0, cap))
        return {"lam_tail": self.lam_tail, "lam_reo": self.lam_reo, "lam_sw": 0.0}
