"""Contracts for the queue-delay risk baselines.

The baseline pair reuses the existing PRIMAL-shaped network solely as a fixed
architecture.  It is not a reproduction of PRIMAL.  Both arms learn the same
non-negative per-transition ISL queue-wait cost from the same replay data; one
scores an action with the mean of its predicted quantiles and the other with
the CVaR tail.
"""
from __future__ import annotations

import math

import numpy as np

FAILURE_INDICATOR_CVAR = "failure_indicator_cvar"
RISK_NEUTRAL_QUEUE_DELAY = "queue_delay_mean"
QUEUE_DELAY_CVAR = "queue_delay_cvar"
RISK_OBJECTIVES = (
    FAILURE_INDICATOR_CVAR,
    RISK_NEUTRAL_QUEUE_DELAY,
    QUEUE_DELAY_CVAR,
)
QUEUE_DELAY_OBJECTIVES = (
    RISK_NEUTRAL_QUEUE_DELAY,
    QUEUE_DELAY_CVAR,
)
RISK_ESTIMATORS = ("mean", "cvar")
PAIR_ARMS = (
    ("risk_neutral", RISK_NEUTRAL_QUEUE_DELAY),
    ("queue_cvar", QUEUE_DELAY_CVAR),
)
COST_SEMANTICS = {
    FAILURE_INDICATOR_CVAR:
        "binary terminal failure indicator; this is an explicit PRIMAL-inspired "
        "baseline, not the PRIMAL paper's algorithm",
    RISK_NEUTRAL_QUEUE_DELAY:
        "non-negative realized ISL queue wait in seconds; risk-neutral mean of "
        "quantile particles; binary delivery failure is reported separately "
        "and is not the risk target",
    QUEUE_DELAY_CVAR:
        "non-negative realized ISL queue wait in seconds; CVaR of quantile "
        "particles; binary delivery failure is reported separately and is not "
        "the risk target",
}


def normalize_risk_objective(value: str | None) -> str:
    """Return a supported objective, preserving the historical default."""
    objective = FAILURE_INDICATOR_CVAR if value is None else str(value)
    if objective not in RISK_OBJECTIVES:
        raise ValueError(
            f"unknown risk objective {objective!r}; expected one of "
            f"{', '.join(RISK_OBJECTIVES)}")
    return objective


def risk_estimator(objective: str | None) -> str:
    objective = normalize_risk_objective(objective)
    return ("mean" if objective == RISK_NEUTRAL_QUEUE_DELAY else "cvar")


def risk_cost_kind(objective: str | None) -> str:
    objective = normalize_risk_objective(objective)
    return ("binary_failure_indicator"
            if objective == FAILURE_INDICATOR_CVAR
            else "realized_isl_queue_wait_s")


def uses_queue_delay_cost(objective: str | None) -> bool:
    return normalize_risk_objective(objective) in QUEUE_DELAY_OBJECTIVES


def validate_risk_cost(value: float, objective: str | None) -> float:
    """Validate one immediate cost under the selected objective."""
    cost = float(value)
    if not math.isfinite(cost) or cost < 0.0:
        raise ValueError("transition cost must be finite and non-negative")
    if normalize_risk_objective(objective) == FAILURE_INDICATOR_CVAR \
            and cost not in (0.0, 1.0):
        raise ValueError(
            "failure_indicator_cvar transition cost must be exactly 0.0 or 1.0")
    return cost


def mean_quantile_cost(values) -> np.ndarray:
    """Expected cost under an equiprobable quantile-particle approximation."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] < 1:
        raise ValueError("mean cost input needs a non-empty quantile axis")
    return np.mean(arr, axis=-1, dtype=np.float64)


def tail_cvar(values, alpha: float = 0.75) -> np.ndarray:
    """Mean of the highest-cost ``1-alpha`` tail across the last axis."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] < 1:
        raise ValueError("CVaR input needs a non-empty quantile axis")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("CVaR alpha must be in (0, 1)")
    tail_count = max(1, int(math.ceil((1.0 - alpha) * arr.shape[-1] - 1e-12)))
    ordered = np.sort(arr, axis=-1)
    return np.mean(ordered[..., -tail_count:], axis=-1, dtype=np.float64)


def estimate_cost(values, objective: str | None, alpha: float = 0.75):
    """Apply the objective's only fairness-critical difference."""
    objective = normalize_risk_objective(objective)
    if objective == RISK_NEUTRAL_QUEUE_DELAY:
        return mean_quantile_cost(values)
    return tail_cvar(values, alpha=alpha)


def packet_queue_wait_seconds(ledgers: dict) -> np.ndarray:
    """Recompute realized ISL queue wait per offered packet from its events."""
    from collections import defaultdict

    queue_entries = {}
    waits = defaultdict(float)
    for event in ledgers["packet_events"]:
        kind = event["kind"]
        if kind == "queue_enter":
            queue_entries[event["queue_id"]] = event["at"]
        elif kind == "service_start" and event["stage"] == "isl":
            queue_id = event.get("queue_id")
            if queue_id is not None:
                wait = float(event["at"]) - float(queue_entries[queue_id])
                waits[int(event["pid"])] += validate_risk_cost(wait, QUEUE_DELAY_CVAR)
    return np.asarray([waits[pid] for pid in sorted(map(int, ledgers["packet_fates"]))],
                      dtype=np.float64)


def summarize_queue_wait(metrics: dict, alpha: float = 0.75) -> dict:
    """Summarize the held-out per-packet ISL queue-wait distribution."""
    values = packet_queue_wait_seconds(metrics)
    if not len(values):
        return {
            "count": 0, "mean_s": None, "p95_s": None, "p99_s": None,
            "cvar_s": None, "cvar_alpha": float(alpha),
        }
    return {
        "count": int(len(values)),
        "mean_s": float(np.mean(values)),
        "p95_s": float(np.quantile(values, 0.95)),
        "p99_s": float(np.quantile(values, 0.99)),
        "cvar_s": float(tail_cvar(values, alpha=alpha)),
        "cvar_alpha": float(alpha),
    }


__all__ = [
    "COST_SEMANTICS",
    "FAILURE_INDICATOR_CVAR",
    "PAIR_ARMS",
    "QUEUE_DELAY_CVAR",
    "QUEUE_DELAY_OBJECTIVES",
    "RISK_ESTIMATORS",
    "RISK_NEUTRAL_QUEUE_DELAY",
    "RISK_OBJECTIVES",
    "estimate_cost",
    "mean_quantile_cost",
    "normalize_risk_objective",
    "packet_queue_wait_seconds",
    "risk_cost_kind",
    "risk_estimator",
    "summarize_queue_wait",
    "tail_cvar",
    "uses_queue_delay_cost",
    "validate_risk_cost",
]
