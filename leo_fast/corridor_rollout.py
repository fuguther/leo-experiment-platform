"""Stage 1B 50 ms epoch rollout driver and strictly-causal baseline policies.

Drives _leo_core.Simulation when routing='wide_corridor' and corridor.policy='learned':
  batch = sim.run_until_corridor_epoch(include_critic=...)
  actions = policy_fn(batch)
  sim.install_corridor_actions(batch['epoch'], actions)
"""
from __future__ import annotations

import copy
import hashlib
import struct
import time
from dataclasses import dataclass, fields
from collections.abc import Callable
from typing import Any

import numpy as np

import torch

from .corridor_models import CorridorActor, CouplingContext, LocalBatch


def pack_corridor_selections(
    flow_keys: np.ndarray, actions: np.ndarray
) -> list[tuple[int, int, int, int, int]]:
    """Convert flow_keys[F, 4] and actions[F] into native 5-tuple selections."""
    out: list[tuple[int, int, int, int, int]] = []
    for i in range(int(flow_keys.shape[0])):
        row = flow_keys[i]
        out.append((int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(actions[i])))
    return out


def keyed_uniform(salt: int, flow_key: tuple[int, int, int, int], epoch: int) -> float:
    digest = hashlib.blake2b(struct.pack("<4IQ", *flow_key, epoch), digest_size=8,
                             key=struct.pack("<Q", salt), person=b"corridor-act-v2").digest()
    return (int.from_bytes(digest, "little") >> 11) * 2.0**-53


@dataclass(frozen=True)
class _History:
    actual: int
    hashes: np.ndarray
    desired: np.ndarray
    pointer: tuple[int, int, int] | None


@dataclass(frozen=True)
class PolicyState:
    salt: int
    eps: float
    episode: int
    history: dict[tuple[int, ...], _History]


@dataclass(frozen=True)
class PolicyStep:
    actions: np.ndarray
    selected_logp: np.ndarray
    entropy: np.ndarray
    full_logp: np.ndarray
    probs: np.ndarray
    q: np.ndarray
    context: CouplingContext
    epoch: int
    batch: LocalBatch
    keys: list[tuple[int, ...]]
    previous: list[tuple[int, int, int] | None]


class CoupledPolicy:
    """Two-phase execution. A failed native install never advances desired history."""

    def __init__(self, actor: CorridorActor, *, salt: int, eps: float):
        if not actor.actor_v2 or actor.use_persistence_head:
            raise ValueError("expected v2 actor without extra persistence")
        if type(salt) is not int or not 0 <= salt < 2**64 or not 0 <= eps <= 1:
            raise ValueError("invalid sampling salt or epsilon")
        self.actor = actor
        self.salt, self.eps = salt, float(eps)
        self.episode = 0
        self.history: dict[tuple[int, ...], _History] = {}

    def reset(self) -> None:
        self.episode += 1
        self.history.clear()

    def snapshot(self) -> PolicyState:
        return PolicyState(self.salt, self.eps, self.episode, copy.deepcopy(self.history))

    def restore(self, state: PolicyState) -> None:
        self.salt, self.eps, self.episode = state.salt, state.eps, state.episode
        self.history = copy.deepcopy(state.history)

    def deployment_manifest(self) -> dict:
        return dict(version=2, sampling_salt=self.salt, eps=self.eps,
                    selection_mode="coupled" if self.actor.coupled else "independent")

    @torch.no_grad()
    def propose(self, batch: LocalBatch) -> PolicyStep:
        import _leo_core

        x = batch
        hashes = x.candidate_path_hashes.numpy().view(np.uint64)
        keys = list(map(tuple, torch.cat((x.flow_keys, x.episode_generation[:, None]), 1).tolist()))
        old = [self.history.get(key) for key in keys]
        f, m = hashes.shape
        rows = np.arange(f)
        keep = x.keep_slot.numpy()
        safe = np.maximum(keep, 0)
        reason = x.reason.numpy()
        locked = (reason & 1) != 0
        valid = x.valid.numpy()
        legal = (keep >= 0) & valid[rows, safe] & ((reason & (2 | 4 | 8)) == 0)
        if (locked & ~legal).any():
            raise ValueError("inconsistent lock reason")
        # Pad prior supports independently. Zero is a legitimate physical hash.
        width = max((len(h.hashes) for h in old if h is not None), default=0)
        prior = np.zeros((f, width), np.uint64)
        mass = np.zeros((f, width), np.float64)
        reset = np.ones(f, bool)
        for i, h in enumerate(old):
            if h is not None and legal[i] and h.actual == hashes[i, safe[i]]:
                prior[i, :len(h.hashes)] = h.hashes
                mass[i, :len(h.hashes)] = h.desired
                reset[i] = h.pointer is None
        match = (prior[:, :, None] == hashes[:, None, :]) & valid[:, None, :]
        p = (mass[:, :, None] * match).sum(1)
        total = p.sum(1, keepdims=True)
        np.divide(p, total, out=p, where=total > 0)
        reset |= p[rows, safe] <= 0
        provisional = np.array([h is None for h in old], dtype=bool) & legal
        p[provisional] = 0
        p[provisional, safe[provisional]] = 1
        ctx = CouplingContext(torch.from_numpy(p), x.keep_slot.clone(), torch.from_numpy(reset),
                              torch.from_numpy(locked), self.eps)
        t = self.actor.transition(x, ctx)
        probs = t.probs.numpy()
        uniforms = _leo_core.corridor_keyed_uniform(self.salt, x.flow_keys.numpy().astype(np.uint32),
                                                    x.epoch)
        order = np.argsort(hashes, axis=1, kind="stable")
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cdf = sorted_p.cumsum(1)
        positive = sorted_p > 0
        if f:
            cdf[rows, m-1-positive[:, ::-1].argmax(1)] = 1.
        index = ((cdf > uniforms[:, None]) & positive).argmax(1) if f else rows
        actions = order[rows, index]
        return PolicyStep(actions, t.log_probs.numpy()[rows, actions], t.entropy.numpy(),
                          t.log_probs.numpy(), probs, t.q.numpy(), ctx, x.epoch, x, keys,
                          [h.pointer if h else None for h in old])

    def commit(self, step: PolicyStep, actions: np.ndarray) -> None:
        x = step.batch
        a = np.asarray(actions)
        if (a.shape != step.actions.shape or a.dtype.kind not in "iu" or
                ((a < 0) | (a >= x.valid.shape[1])).any() or
                not x.valid.numpy()[np.arange(len(a)), a].all()):
            raise ValueError("invalid installed action")
        hashes = x.candidate_path_hashes.numpy().view(np.uint64)
        for i, key in enumerate(step.keys):
            if x.reason[i].item() & 2:
                self.history.pop(key, None)
                continue
            actual = int(hashes[i, a[i]])
            if step.context.locked[i]:
                old = self.history.get(key)
                if old is None or old.actual != actual:
                    self.history[key] = _History(actual, hashes[i, a[i]:a[i]+1].copy(),
                                                 np.ones(1), None)
                continue
            mask = x.present[i].numpy()
            self.history[key] = _History(actual, hashes[i, mask], step.q[i, mask],
                                         (self.episode, x.epoch, i))


def actor_policy_fn(
    actor: CorridorActor,
    *,
    deterministic: bool = True,
    temperature: float = 1.0,
    selection_mode: str | None = None,
    capture_behavior_logits: bool = True,
    salt: int = 0,
    eps: float = .02,
) -> Callable[[dict[str, Any]], tuple[np.ndarray, ...]] | CoupledPolicy:
    """Wrap a CorridorActor into a simultaneous 50 ms batch policy callback."""

    if actor.actor_v2:
        expected = "coupled" if actor.coupled else "independent"
        if temperature != 1. or selection_mode not in (None, expected):
            raise ValueError(f"v2 requires {expected} sampling at temperature 1")
        return CoupledPolicy(actor, salt=salt, eps=eps)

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


def _copy_actor_payload(batch: dict, record: dict) -> None:
    if batch.get("actor_schema") == 2:
        record["actor_schema"] = 2
        if "geo_flow_x" in batch or "geo_path_x" in batch:
            record["geo_flow_x"] = batch["geo_flow_x"].copy()
            record["geo_path_x"] = batch["geo_path_x"].copy()
        for field in fields(LocalBatch):
            if field.name not in ("epoch", "decision"):
                record[field.name] = batch[field.name].copy()


def run_corridor_episode(
    sim: Any,
    policy_fn: Callable[[dict[str, Any]], tuple[np.ndarray, ...]] | CoupledPolicy,
    *,
    include_critic: bool = False,
    record_trajectory: bool = False,
    record_attribution: bool = False,
    before_install: Callable[[dict[str, Any], PolicyStep], None] | None = None,
) -> dict[str, Any]:
    """Execute one full learned wide_corridor episode at 50 ms epochs."""
    if record_attribution and not record_trajectory:
        raise ValueError("record_attribution=True requires record_trajectory=True")
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    actor_calls = 0
    actor_rows = 0
    policy_wall_s = 0.0
    trajectory: list[dict[str, Any]] = []

    v2 = isinstance(policy_fn, CoupledPolicy)
    if v2:
        policy_fn.reset()
    while True:
        batch = sim.run_until_corridor_epoch(include_critic=include_critic)
        attr_chunk = sim.take_attribution() if record_attribution else None
        if batch["done"]:
            if record_trajectory and (include_critic or record_attribution):
                terminal: dict[str, Any] = {"done": True, "epoch": batch["epoch"], "time_s": float(batch.get("time_s", 0.0))}
                if include_critic:
                    terminal["critic"] = batch["critic"]
                if attr_chunk is not None:
                    terminal["attribution"] = attr_chunk
                _copy_actor_payload(batch, terminal)
                trajectory.append(terminal)
            break
        num_flows = int(batch["num_flows"])
        behavior_logits: np.ndarray | None = None
        step = None
        if v2 and batch.get("actor_schema") != 2:
            raise ValueError("v2 requires native actor payload")
        if num_flows > 0:
            t_p0 = time.perf_counter()
            if v2:
                step = policy_fn.propose(LocalBatch.from_batch(batch))
                pol_out = step.actions, step.selected_logp, step.entropy, step.full_logp
            else:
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
            log_probs = np.zeros((0,), dtype=np.float64 if v2 else np.float32)
            entropies = np.zeros_like(log_probs)
            selections = []

        if step is not None and before_install is not None:
            before_install(batch, step)
        sim.install_corridor_actions(int(batch["epoch"]), selections)

        if step is not None:
            policy_fn.commit(step, actions)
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
                step_rec["behavior_log_probs"] = behavior_logits.copy()
            _copy_actor_payload(batch, step_rec)
            if v2 and not num_flows:
                empty = np.empty(batch["valid"].shape, np.float64)
                step_rec.update(prev_p=empty.copy(), old_slot=actions.copy(),
                                reset=np.empty(0, bool), locked=np.empty(0, bool),
                                eps=policy_fn.eps, q=empty.copy(), behavior_probs=empty.copy(),
                                behavior_log_probs=empty.copy(), previous=[],
                                sampling_salt=policy_fn.salt, episode=policy_fn.episode)
            if step is not None:
                ctx = step.context
                step_rec.update(prev_p=ctx.prev_p.numpy().copy(), old_slot=ctx.old_slot.numpy().copy(),
                                reset=ctx.reset.numpy().copy(), locked=ctx.locked.numpy().copy(),
                                eps=ctx.eps, q=step.q.copy(), behavior_probs=step.probs.copy(),
                                previous=step.previous, sampling_salt=policy_fn.salt,
                                episode=policy_fn.episode)
            if include_critic:
                step_rec["critic"] = batch["critic"]
                if "inc_edge" not in (batch["critic"] or {}):
                    step_rec["candidate_paths"] = batch["candidate_paths"]
            if attr_chunk is not None:
                step_rec["attribution"] = attr_chunk
            trajectory.append(step_rec)

    summary = sim.finalize()
    reconciliation = sim.reconciliation() if record_attribution else None
    return {
        **({"execution": policy_fn.deployment_manifest()} if v2 else {}),
        **({"reconciliation": reconciliation} if reconciliation is not None else {}),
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


def reference_action_for_row(valid_row: np.ndarray, keep_slot: int, path_hashes: np.ndarray) -> int:
    """Deterministic reference action o_i: valid keep_slot else lowest uint64 hash among valid slots."""
    v = np.asarray(valid_row, dtype=bool)
    if 0 <= int(keep_slot) < v.shape[0] and bool(v[int(keep_slot)]):
        return int(keep_slot)
    valid_idx = np.flatnonzero(v)
    if valid_idx.size == 0:
        return 0
    hashes = np.asarray(path_hashes, dtype=np.uint64)
    return int(min(valid_idx.tolist(), key=lambda idx: (int(hashes[idx]), int(idx))))


def run_counterfactual_branches(
    root_sim: Any,
    root_batch: dict[str, Any],
    policy: CoupledPolicy,
    root_step: Any,
    root_actions: np.ndarray,
    overrides: list[tuple[int, int]],
    *,
    horizon_s: float | None = 1.0,
    include_critic: bool = True,
    max_workers: int = 0,
    endpoint_value_fn: Callable[[dict[str, Any]], float] | None = None,
    advance_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Run exact closed-loop counterfactual branch replays from a paused Fluid snapshot.

    Each entry in `overrides` is `(row_idx, alt_slot)` (use `(-1, -1)` for unperturbed factual).
    Every branch starts from an independent `root_sim.clone()` and `policy.snapshot()`, applies
    the root override with identical `a_{-i}`, commits the overridden action to branch policy
    history, and advances closed-loop under the frozen `policy` with common epoch-keyed uniforms
    for `horizon_s` seconds (or to terminal if `horizon_s is None`).

    The optional callback receives a nonterminal batch enriched with branch-local prev_p.
    cum_steady_delivered is the exact endpoint minus root count, independent of snapshot resets.
    Never mutates `root_sim` or `policy`!
    """
    if not include_critic or "prefix_steady_delivered" not in (root_batch.get("critic") or {}):
        raise ValueError("branch replay requires include_critic=True at root and endpoint")
    if horizon_s is not None and (not np.isfinite(horizon_s) or horizon_s < .05 - 1e-9 or
                                  abs(horizon_s - round(horizon_s / .05) * .05) > 1e-9):
        raise ValueError("horizon must be a positive multiple of 50 ms or None")
    if not overrides:
        return []
    if advance_fn is None:
        import _leo_core
        advance_fn = _leo_core.advance_branches

    root_epoch = int(root_batch["epoch"])
    root_time = float(root_batch["time_s"])
    root_fk = root_batch["flow_keys"]
    root_valid = np.asarray(root_batch["valid"], dtype=bool)
    policy_snap = policy.snapshot()

    branches: list[Any] = []
    pol_clones: list[CoupledPolicy] = []
    init_epochs: list[int] = []
    init_sels: list[list[tuple[int, int, int, int, int]]] = []

    for row_idx, alt_slot in overrides:
        acts = np.asarray(root_actions, dtype=np.int64).copy()
        if row_idx < 0 and (row_idx, alt_slot) != (-1, -1):
            raise ValueError("invalid factual override")
        if row_idx >= 0:
            if row_idx >= acts.shape[0] or alt_slot < 0 or alt_slot >= root_valid.shape[1]:
                raise ValueError(f"invalid branch override ({row_idx}, {alt_slot})")
            if not bool(root_valid[row_idx, alt_slot]):
                raise ValueError(f"branch override ({row_idx}, {alt_slot}) violates valid mask")
            acts[row_idx] = int(alt_slot)
        b_sim = root_sim.clone(keep_attribution=False)
        b_pol = CoupledPolicy(policy.actor, salt=policy.salt, eps=policy.eps)
        b_pol.restore(policy_snap)
        b_pol.commit(root_step, acts)
        branches.append(b_sim)
        pol_clones.append(b_pol)
        init_epochs.append(root_epoch)
        init_sels.append(pack_corridor_selections(root_fk, acts))

    target_steps = None if horizon_s is None else round(horizon_s / .05)

    n_br = len(branches)
    batches = advance_fn(branches, init_epochs, init_sels, include_critic=include_critic, max_workers=max_workers)
    steps_taken = [1] * n_br
    root_delivered = int(root_batch["critic"]["prefix_steady_delivered"])
    alive = [not bool(b["done"]) for b in batches]

    while any(alive):
        active_ids = [
            bi for bi in range(n_br)
            if alive[bi] and (
                target_steps is None
                or steps_taken[bi] < target_steps
                or (endpoint_value_fn is not None and int(batches[bi]["num_flows"]) == 0)
            )
        ]
        if not active_ids:
            break
        ep_list: list[int] = []
        sel_list: list[list[tuple[int, int, int, int, int]]] = []
        sub_branches: list[Any] = []
        for bi in active_ids:
            b = batches[bi]
            ep_list.append(int(b["epoch"]))
            if int(b["num_flows"]) > 0:
                st = pol_clones[bi].propose(LocalBatch.from_batch(b))
                pol_clones[bi].commit(st, st.actions)
                sel_list.append(pack_corridor_selections(b["flow_keys"], st.actions))
            else:
                sel_list.append([])
            sub_branches.append(branches[bi])

        next_batches = advance_fn(
            sub_branches, ep_list, sel_list, include_critic=include_critic, max_workers=max_workers
        )
        for bi, nb in zip(active_ids, next_batches):
            batches[bi] = nb
            steps_taken[bi] += 1
            if bool(nb["done"]):
                alive[bi] = False

    # No action is installed at the endpoint.
    out: list[dict[str, Any]] = []
    for bi, (row_idx, alt_slot) in enumerate(overrides):
        end_b = batches[bi]
        is_term = bool(end_b["done"])
        summary = branches[bi].finalize() if is_term else None
        end_critic = end_b["critic"]
        endpoint_value = None
        if not is_term and endpoint_value_fn is not None:
            enriched = dict(end_b)
            if end_b["num_flows"]:
                proposal = pol_clones[bi].propose(LocalBatch.from_batch(end_b))
                enriched["prev_p"] = proposal.context.prev_p.numpy()
            endpoint_value = float(endpoint_value_fn(enriched))
            if not np.isfinite(endpoint_value):
                raise ValueError("nonfinite frozen endpoint value")
        out.append({
            "row_idx": int(row_idx),
            "alt_slot": int(alt_slot),
            "root_epoch": root_epoch,
            "root_time_s": root_time,
            "end_epoch": int(end_b["epoch"]),
            "end_time_s": float(end_b.get("time_s", root_time)),
            "steps_advanced": steps_taken[bi],
            "terminal": is_term,
            "cum_steady_delivered": int(end_critic["prefix_steady_delivered"]) - root_delivered,
            "end_critic": end_critic,
            "endpoint_value": endpoint_value,
            "end_batch": end_b,
            "summary": summary,
        })
    return out
