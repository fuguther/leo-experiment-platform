"""Stage 1B 50 ms epoch rollout driver and strictly-causal baseline policies.

Drives _leo_core.Simulation when routing='wide_corridor' and corridor.policy='learned':
  batch = sim.run_until_corridor_epoch(include_critic=...)
  actions = policy_fn(batch)
  sim.install_corridor_actions(batch['epoch'], actions)
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .corridor_models import CorridorActor


def pack_corridor_selections(
    flow_keys: np.ndarray, actions: np.ndarray
) -> list[tuple[int, int, int, int, int]]:
    """Convert flow_keys[F, 4] and actions[F] into native 5-tuple selections."""
    out: list[tuple[int, int, int, int, int]] = []
    for i in range(int(flow_keys.shape[0])):
        row = flow_keys[i]
        out.append((int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(actions[i])))
    return out


def actor_policy_fn(
    actor: CorridorActor,
    *,
    deterministic: bool = True,
    temperature: float = 1.0,
    selection_mode: str | None = None,
    capture_behavior_logits: bool = True,
) -> Callable[[dict[str, Any]], tuple[np.ndarray, ...]]:
    """Wrap a CorridorActor into a simultaneous 50 ms batch policy callback."""

    def _fn(batch: dict[str, Any]) -> tuple[np.ndarray, ...]:
        return actor.select_actions(
            batch["flow_x"],
            batch["path_x"],
            batch["valid"],
            batch.get("candidate_paths"),
            deterministic=deterministic,
            temperature=temperature,
            selection_mode=selection_mode,
            flow_keys=batch.get("flow_keys"),
            keep_slot=batch.get("keep_slot"),
            return_behavior_logits=capture_behavior_logits,
        )

    return _fn


class LossAwareCausalPolicy:
    """Strictly causal 50 ms diagnostic policy (C0+) reading ONLY flow_x/path_x/valid.

    Directly tests the Stage 1A finding: on 100 Mbps / 1 Mbit ISLs, queue wait saturates
    at 10 ms whereas wide bypass corridors cost 30-80 ms propagation delay, so ECN probe
    timeout/repair rate (path_x[..., 29]) and local ingress overlap (path_x[..., 30])
    must dominate over raw propagation delay when congestion strikes.
    """

    def __init__(
        self,
        *,
        w_prop: float = 0.25,
        w_wait: float = 0.40,
        w_fb_wait: float = 0.30,
        w_timeout: float = 1.50,
        w_overlap: float = 0.80,
        w_role: float = 0.20,
        w_switch: float = 0.03,
    ) -> None:
        self.w_prop = float(w_prop)
        self.w_wait = float(w_wait)
        self.w_fb_wait = float(w_fb_wait)
        self.w_timeout = float(w_timeout)
        self.w_overlap = float(w_overlap)
        self.w_role = float(w_role)
        self.w_switch = float(w_switch)

    def __call__(self, batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        px = batch["path_x"]
        vm = batch["valid"].astype(bool)
        num_flows = px.shape[0]
        if num_flows == 0:
            empty_a = np.zeros((0,), dtype=np.int64)
            empty_f = np.zeros((0,), dtype=np.float32)
            return empty_a, empty_f, empty_f

        # All terms come strictly from causal path_x:
        # 2: geom_prop/0.25, 15: first_wait/0.1, 24: fb_ewma/0.1, 29: timeout_or_repaired,
        # 30: local_ingress_max_other_load/cap, 31: role_match in [-1,1], 12: is_current
        cost = (
            self.w_prop * px[:, :, 2]
            + self.w_wait * px[:, :, 15]
            + self.w_fb_wait * px[:, :, 24]
            + self.w_timeout * px[:, :, 29]
            + self.w_overlap * np.maximum(0.0, px[:, :, 30] - 0.65) ** 2
            + self.w_role * (1.0 - px[:, :, 31]) * 0.5
            + self.w_switch * (1.0 - px[:, :, 12])
        )
        cost = np.where(vm, cost, 1e18)
        actions = np.argmin(cost, axis=1).astype(np.int64)
        zeros = np.zeros((num_flows,), dtype=np.float32)
        return actions, zeros, zeros


def run_corridor_episode(
    sim: Any,
    policy_fn: Callable[[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    include_critic: bool = False,
    record_trajectory: bool = False,
) -> dict[str, Any]:
    """Execute one full learned wide_corridor episode at 50 ms epochs."""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    actor_calls = 0
    actor_rows = 0
    policy_wall_s = 0.0
    trajectory: list[dict[str, Any]] = []

    while True:
        batch = sim.run_until_corridor_epoch(include_critic=include_critic)
        if batch["done"]:
            if record_trajectory and include_critic:
                trajectory.append({"done": True, "epoch": batch["epoch"], "critic": batch["critic"]})
            break
        num_flows = int(batch["num_flows"])
        behavior_logits: np.ndarray | None = None
        if num_flows > 0:
            t_p0 = time.perf_counter()
            pol_out = policy_fn(batch)
            policy_wall_s += time.perf_counter() - t_p0
            if len(pol_out) == 4:
                actions, log_probs, entropies, behavior_logits = pol_out
            else:
                actions, log_probs, entropies = pol_out
            actor_calls += 1
            actor_rows += num_flows
            selections = pack_corridor_selections(batch["flow_keys"], actions)
        else:
            actions = np.zeros((0,), dtype=np.int64)
            log_probs = np.zeros((0,), dtype=np.float32)
            entropies = np.zeros((0,), dtype=np.float32)
            selections = []

        sim.install_corridor_actions(int(batch["epoch"]), selections)

        if record_trajectory:
            step_rec: dict[str, Any] = {
                "done": False,
                "epoch": int(batch["epoch"]),
                "time_s": float(batch["time_s"]),
                "flow_keys": batch["flow_keys"],
                "flow_x": batch["flow_x"],
                "path_x": batch["path_x"],
                "valid": batch["valid"],
                "keep_slot": batch["keep_slot"],
                "actions": actions,
                "log_probs": log_probs,
                "entropies": entropies,
            }
            if behavior_logits is not None:
                step_rec["behavior_log_probs"] = behavior_logits
            if include_critic:
                step_rec["critic"] = batch["critic"]
                if "inc_edge" not in (batch["critic"] or {}):
                    step_rec["candidate_paths"] = batch["candidate_paths"]
            trajectory.append(step_rec)

    summary = sim.finalize()
    return {
        "summary": summary,
        "trajectory": trajectory,
        "timing": {
            "episode_wall_s": time.perf_counter() - t_wall0,
            "episode_cpu_s": time.process_time() - t_cpu0,
            "policy_wall_s": policy_wall_s,
            "actor_forward_calls": actor_calls,
            "actor_forward_rows": actor_rows,
        },
    }
