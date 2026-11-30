"""Native-platform online agents for the four routing candidates.

The simulator calls these classes through the ordinary RL agent interface.
They consume only the legal observation vector built by the kernel, sample real
actions, store behaviour probabilities and mirror context, train at round end,
and save a verified checkpoint/resume bundle.  PyTorch is imported lazily so a
TensorFlow-only host can still import the platform; a four-routing run fails
closed if the dedicated torch runtime is absent.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np

from ..persistence import LearningUnavailable
from ..registry import register_agent
from ..routing_candidates.observation import (
    CONTRACT_AETHER,
    CONTRACT_IPA_PMC_MIRROR,
    CONTRACT_PA_MSC_DMD,
    CONTRACT_PA_MSC_PAIR,
    LAYOUTS,
    OBSERVATION_SCHEMA,
    unpack_state,
)

ACTIONS = ("deliver", "N", "S", "E", "W")
DIRECTIONS = ("N", "S", "E", "W")
POLICY_ACTIONS = ("N", "S", "E", "W")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _percentile_s(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(percentile / 100.0 * len(ordered)) - 1)
    return ordered[index] * 1_000_000.0


def _action_mask(mask: Mapping[str, bool] | np.ndarray | list | tuple) -> np.ndarray:
    if isinstance(mask, Mapping):
        out = np.asarray([bool(mask.get(a, False)) for a in ACTIONS], dtype=bool)
    else:
        out = np.asarray(mask, dtype=bool)
    if out.shape != (len(ACTIONS),):
        raise ValueError(f"action mask must have shape ({len(ACTIONS)},)")
    return out


def _direction_id_to_action(value: int) -> str | None:
    return {1: "N", 2: "S", 3: "E", 4: "W"}.get(int(value))


@dataclass
class _Transition:
    state: np.ndarray
    action: str
    policy_action_index: int | None
    behaviour_logprob: float
    value: float
    reward: float
    next_state: np.ndarray
    next_mask: np.ndarray
    done: bool
    cost: float
    context: dict[str, np.ndarray] = field(default_factory=dict)
    pid: int = -1
    now: float = 0.0
    rollout_id: int = 0
    decision_id: int | None = None
    stable_decision_key: str | None = None
    decision_at: float | None = None
    team_state: np.ndarray | None = None
    next_team_state: np.ndarray | None = None
    team_reward: float | None = None
    cohort_id: str | None = None
    done_global: bool = False
    event_seq: int = -1


@dataclass
class _Pending:
    behaviour_logprob: float
    value: float
    policy_action_index: int | None
    context: dict[str, np.ndarray]
    event_seq: int = -1


def _meta(layout, state) -> tuple[int, int, float, int]:
    offset = 0
    width = 4
    for name, item_width in zip(layout.names, layout.widths):
        if name == "meta":
            width = item_width
            break
        offset += item_width
    values = np.asarray(state, dtype=np.float32)[offset:offset + width]
    return int(values[0]), int(values[1]), float(values[2]), int(values[3])


def _decision_meta(layout, state) -> tuple[int, int]:
    offset = 0
    width = 4
    for name, item_width in zip(layout.names, layout.widths):
        if name == "meta":
            width = item_width
            break
        offset += item_width
    values = np.asarray(state, dtype=np.float32)[offset:offset + width]
    from ..routing_candidates.observation import DECISION_META_START
    if values.size <= DECISION_META_START + 2:
        return (-1, 0)
    decision_id = int(round(float(values[DECISION_META_START]))) + 65_536 * int(
        round(float(values[DECISION_META_START + 1])))
    return decision_id, int(round(float(values[DECISION_META_START + 2])))


def _model_input(layout, state) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    meta_width = layout.widths[layout.names.index("meta")]
    return state[:-meta_width]


def _runtime_resource_identities_from_unpacked(unpacked) -> np.ndarray:
    from ..routing_candidates.observation import (
        RESOURCE_IDENTITY_END, RESOURCE_IDENTITY_START,
    )
    meta = np.asarray(unpacked["meta"], dtype=np.float32).reshape(-1)
    # The flattened metadata stores the three per-candidate identity fields
    # (direction, peer, generation).  The source satellite is common to the
    # decision and is restored here so callers receive the full ResourceKey
    # tuple (src_sat, direction, peer, generation).
    base = meta[RESOURCE_IDENTITY_START:RESOURCE_IDENTITY_END].reshape(-1, 3)
    return np.column_stack((
        np.full((base.shape[0],), float(meta[0]), dtype=np.float32), base,
    ))


def _runtime_resource_identities(layout, state) -> np.ndarray:
    return _runtime_resource_identities_from_unpacked(unpack_state(layout, state))


def _aligned_runtime_memory(layout, state, mirror):
    """Return candidate mask, current identities and resource-key matches."""
    u = unpack_state(layout, state)
    cand = (u["cand_mask"].astype(bool) & u["legal"].astype(bool))
    identities = _runtime_resource_identities(layout, state)
    meta = np.asarray(u["meta"], dtype=np.float32).reshape(-1)
    mem = mirror.get((int(meta[0]), int(meta[1])))
    if mem is None or "identities" not in mem or float(meta[2]) < float(mem["last_time"]):
        return u, cand, identities, None, {}, 0.0
    old = {tuple(identity): i for i, identity in enumerate(mem["identities"])
           if bool(mem["mask"][i])}
    matched = {i: old[tuple(identity)] for i, identity in enumerate(identities)
               if cand[i] and tuple(identity) in old}
    return (u, cand, identities, mem, matched,
            max(0.0, float(meta[2]) - float(mem["last_time"])))


class _CentralCriticNetwork:
    """Training-only centralized value network for C1/C2/C3.

    Head 0 is the full-cohort team value.  Head 1 is the packet/IPA baseline
    used by C2's explicit mixed-advantage variant.  Both heads share the same
    frozen training schema but have independent output parameters.
    """

    def __init__(self, torch):
        self.torch = torch

    def build(self):
        torch = self.torch
        return torch.nn.Sequential(
            torch.nn.LayerNorm(48), torch.nn.Linear(48, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 2))


class _BaseFourRoutingAgent:
    algorithm = ""
    contract = ""
    policy_only = False

    def __init__(self, contract: str, cfg: dict, seed: int):
        if contract != self.contract:
            raise ValueError(
                f"{self.algorithm} requires contract={self.contract!r}, got {contract!r}")
        try:
            import torch
        except ImportError as exc:
            raise LearningUnavailable(
                "four-routing candidates require the dedicated PyTorch CPU runtime"
            ) from exc
        from ..routing_candidates.features import FeatureConfig
        self.torch = torch
        configured_threads = int(os.environ.get("T1_CELL_THREADS", "24"))
        torch.set_num_threads(min(max(1, configured_threads),
                                  max(1, torch.get_num_threads())))
        if hasattr(torch, "set_num_interop_threads"):
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                # The process already started inter-op work; per-agent thread
                # count remains the safety bound.
                pass
        self.cfg = dict(cfg)
        self.contract = contract
        self.seed = int(seed)
        self.mode = str(cfg.get("mode", "train"))
        if self.mode not in {"train", "eval"}:
            raise ValueError(f"unsupported mode {self.mode!r}")
        self.variant = str(cfg.get("candidate_variant", "full"))
        self.layout = LAYOUTS[contract]
        self.feature_config = FeatureConfig(
            time_scale_s=float(cfg.get("candidate_time_scale_s", 0.1)),
            rate_ref_bps=float(cfg.get("candidate_rate_ref_bps", 60_000_000.0)),
            buffer_ref_bits=float(cfg.get("candidate_buffer_ref_bits", 2_400_000.0)),
            bits_ref=int(cfg.get("candidate_bits_ref", 131_072)),
            control_horizon_s=float(cfg.get("candidate_control_horizon_s", 0.05)),
            tau_tail_s=float(cfg.get("candidate_tau_tail_ms", 400.0)) / 1000.0,
            certified_no_removal=bool(cfg.get("candidate_certified_no_removal", False)),
        )
        self.input_dim = self.layout.width
        self.model_input_dim = self.layout.width - self.layout.widths[
            self.layout.names.index("meta")]
        self.gamma = float(cfg.get("gamma", 1.0))
        self.lr = float(cfg.get("lr", 3e-4))
        self.batch_size = int(cfg.get("batch_size", 64))
        self.replay_size = int(cfg.get("replay_size", 50_000))
        self.target_update_interval = int(cfg.get("target_update_interval", 500))
        self.clip_norm = cfg.get("clip_norm")
        self.rng = np.random.default_rng(self.seed)
        self.target_actor = None
        self.actor = self._build_actor()
        if getattr(self, "critic", None) is None:
            self.critic = self._build_critic(torch)
        if self.algorithm != "aether_rl":
            self.central_critic = _CentralCriticNetwork(torch).build()
        else:
            self.central_critic = getattr(self, "central_critic", None)
        actor_params = []
        predictor_params = []
        for name, parameter in self.actor.named_parameters():
            if self.algorithm == "pa_msc_pair" and name.startswith("predictor."):
                predictor_params.append(parameter)
            else:
                actor_params.append(parameter)
        self.actor_opt = torch.optim.Adam(actor_params, lr=self.lr)
        self.predictor_opt = (torch.optim.Adam(predictor_params, lr=self.lr)
                              if predictor_params else None)
        if self.central_critic is not None:
            self.critic_opt = torch.optim.Adam(
                self.central_critic.parameters(), lr=self.lr)
        elif getattr(self, "critic_opt", None) is None:
            self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self.replay_transitions: list[_Transition] = []
        self.decisions = 0
        self.transitions = 0
        self.train_steps = 0
        self.total_decisions = 0
        self.total_transitions = 0
        self.total_train_steps = 0
        self._pending: dict[tuple[int, int, float, int], _Pending] = {}
        self._staged_memory: dict[int, tuple[np.ndarray, tuple, dict, Any]] = {}
        self.transitions_seen = 0
        self.last_loss: float | None = None
        self.last_loss_components: dict[str, float] = {}
        self.auxiliary_labels: dict[tuple[int, int, float], dict[str, Any]] = {}
        self.loaded_resume_path = None
        self.loaded_resume_sha256 = None
        self.checkpoint_verified = False
        self.checkpoint_sha256 = None
        self.metadata_sha256 = None
        self.loaded_checkpoint_sha256 = None
        self.loaded_checkpoint_metadata_sha256 = None
        self._round_finished = False
        self._mirror: dict[tuple[int, int], dict[str, Any]] = {}
        self.rollout_counter = 0
        self.current_rollout_id = 0
        self._last_ppo_transition_count = 0
        self._last_ppo_rollout_ids: list[int] = []
        self._last_ppo_advantage_stats: dict[str, Any] = {}
        self._last_return_stats: dict[str, Any] = {"mode": "shared"}
        self._cohort_terminal_rewards: list[dict[str, Any]] = []
        self._inference_latency_s: list[float] = []
        self._aux_label_checks: set[tuple] = set()
        self._aux_label_matches: set[tuple] = set()
        self.auxiliary_loss_terms = 0
        if self.mode == "eval":
            self._load_eval_checkpoint()
        elif cfg.get("resume_path") is not None:
            self._load_resume_bundle(Path(cfg["resume_path"]), cfg.get("resume_sha256"))
        if self.mode == "train":
            self.rollout_counter += 1
            self.current_rollout_id = self.rollout_counter

    # ---- hooks ---------------------------------------------------------
    def _online_policy_context(self, state):
        return None

    def _build_actor(self):
        raise NotImplementedError

    def _online_deployment_scalars(self) -> dict[str, Any]:
        """Return policy-affecting, non-training state for online.pt."""
        return {}

    def _load_online_deployment_scalars(self, value) -> None:
        """Load policy-affecting, non-training state from online.pt."""
        return None

    def _forward(self, state: np.ndarray, *, deterministic_context=None):
        raise NotImplementedError

    def _compute_losses(self, batch, returns, advantages):
        raise NotImplementedError

    def _after_action(self, key, unpacked, output):
        return {}

    def set_auxiliary_labels(self, labels) -> None:
        self.auxiliary_labels = dict(labels or {})
        self._aux_label_checks.clear()
        self._aux_label_matches.clear()
        self.auxiliary_loss_terms = 0

    def set_cohort_terminal_rewards(self, events) -> None:
        """Bind training-only, full-cohort terminal rewards to this rollout.

        The kernel supplies one immutable record per offered packet.  This is
        intentionally separate from per-packet replay transitions: packets
        that never reach an actor decision still contribute to the team
        objective, and terminal rewards are never duplicated across packet
        episodes.
        """

        normalized: list[dict[str, Any]] = []
        seen: set[int] = set()
        for event in events or ():
            item = dict(event)
            pid = int(item["packet_id"])
            if pid in seen:
                raise ValueError(f"duplicate cohort terminal packet {pid}")
            seen.add(pid)
            at_s = float(item["at_s"])
            reward = float(item["reward"])
            decision_id = int(item.get("decision_id", -1))
            if not math.isfinite(at_s) or at_s < 0.0:
                raise ValueError("cohort terminal time must be finite and >= 0")
            if not math.isfinite(reward):
                raise ValueError("cohort terminal reward must be finite")
            normalized.append({
                **item,
                "packet_id": pid,
                "at_s": at_s,
                "reward": reward,
                "decision_id": decision_id,
                "outcome": str(item.get("outcome", "UNKNOWN")),
            })
        normalized.sort(key=lambda item: (
            item["at_s"], item["decision_id"], item["packet_id"]))
        self._cohort_terminal_rewards = normalized

    def _label_for(self, tr):
        identity = (
            tr.stable_decision_key if tr.stable_decision_key is not None
            else (None if tr.decision_id is None else f"decision:{tr.decision_id}"))
        key = ("transition", identity, str(tr.action))
        self._aux_label_checks.add(key)
        bucket = None
        if identity is not None:
            bucket = self.auxiliary_labels.get(identity)
        if bucket is None and tr.decision_id is not None:
            bucket = self.auxiliary_labels.get(f"decision:{tr.decision_id}")
        if not bucket:
            return None
        label = (bucket.get("by_action") or {}).get(tr.action)
        if label is not None and tr.decision_at is not None:
            query_at = label.get("query_at_s")
            if query_at is None or abs(float(query_at) - float(tr.decision_at)) > 1e-6:
                return None
        if label is not None:
            self._aux_label_matches.add(key)
        return label

    def _update_auxiliary_loss(self, batch, returns):
        return None

    # ---- public agent API ---------------------------------------------
    def epsilon(self, now: float) -> float:
        if self.mode == "eval":
            return 0.0
        start = float(self.cfg.get("epsilon_start", 0.1))
        end = float(self.cfg.get("epsilon_end", 0.01))
        decay = max(1e-9, float(self.cfg.get("epsilon_decay_s", 60.0)))
        return end + (start - end) * math.exp(-max(0.0, float(now)) / decay)

    def set_epsilon(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("epsilon must be in [0,1]")
        self.cfg["epsilon_start"] = value
        self.cfg["epsilon_end"] = value

    def _select_policy_index(self, probs, legal_indices, epsilon: float) -> int:
        if self.mode == "eval":
            return int(legal_indices[int(self.torch.argmax(
                probs[legal_indices]).item())])
        if self.rng.random() < epsilon:
            return int(self.rng.choice([int(v) for v in legal_indices]))
        return int(self.torch.multinomial(probs, 1).item())

    def _behaviour_distribution(self, probs, legal_indices, epsilon: float):
        uniform = self.torch.zeros_like(probs)
        uniform[legal_indices] = 1.0 / len(legal_indices)
        return (1.0 - epsilon) * probs + epsilon * uniform

    def choose(self, observation: np.ndarray, mask, now: float) -> str:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.input_dim,):
            raise ValueError(f"observation width {obs.shape} != {(self.input_dim,)}")
        legal = _action_mask(mask)
        legal_names = [a for i, a in enumerate(ACTIONS) if legal[i]]
        if not legal_names:
            raise ValueError("no legal action")
        sat, _dst_hash, observed_at, pid = _meta(self.layout, obs)
        decision_id, hop_index = _decision_meta(self.layout, obs)
        key = (
            sat, _dst_hash, decision_id,
            hop_index, pid) if decision_id >= 0 else (
            sat, _dst_hash, round(float(observed_at), 9), pid)
        self.decisions += 1
        self.total_decisions += 1
        if legal_names == ["deliver"]:
            pending = _Pending(0.0, 0.0, None, {}, int(self.total_decisions))
            self._pending[key] = pending
            return "deliver"
        inference_started = time.perf_counter()
        online_context = self._online_policy_context(obs)
        with self.torch.no_grad():
            logits, value, aux = self._forward(
                obs, deterministic_context=online_context)
        self._inference_latency_s.append(
            max(0.0, time.perf_counter() - inference_started))
        legal_indices = self._legal_policy_indices(obs, legal)
        if not legal_indices:
            raise ValueError("candidate model has no legal policy action")
        masked = logits.clone()
        allowed_tensor = self.torch.zeros_like(masked, dtype=self.torch.bool)
        allowed_tensor[legal_indices] = True
        masked = masked.masked_fill(~allowed_tensor, -1e9)
        probs = self.torch.softmax(masked, dim=-1)
        eps = 0.0 if self.mode == "eval" else self.epsilon(now)
        chosen_index = self._select_policy_index(probs, legal_indices, eps)
        behavior_dist = self._behaviour_distribution(
            probs, legal_indices, eps)
        behaviour_prob = float(behavior_dist[chosen_index])
        action = self._policy_index_action(obs, chosen_index)
        if decision_id >= 0:
            self._staged_memory[int(decision_id)] = (
                obs.copy(), key, aux, probs.detach().clone())
        context = dict(self._context(obs, aux))
        context["behaviour_epsilon"] = float(eps)
        context["behaviour_distribution"] = behavior_dist.detach().cpu().numpy()
        context["policy_legal_mask"] = allowed_tensor.detach().cpu().numpy()
        self._pending[key] = _Pending(
            float(math.log(max(behaviour_prob, 1e-30))), float(value),
            chosen_index, context, int(self.total_decisions))
        return action

    def remember(self, state, action: str, reward: float, next_state,
                 next_mask, done: bool) -> None:
        self.remember_with_cost(state, action, reward, next_state, next_mask,
                                done, cost=0.0)

    def remember_with_cost(self, state, action: str, reward: float, next_state,
                           next_mask, done: bool, *, cost: float = 0.0,
                           ais_target=None, decision_id: int | None = None,
                           decision_at: float | None = None,
                           stable_decision_key: str | None = None,
                           team_state=None, next_team_state=None,
                           team_reward: float | None = None,
                           cohort_id: str | None = None,
                           done_global: bool = False) -> None:
        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        sat, dst_hash, now, pid = _meta(self.layout, state)
        state_decision_id, state_hop_index = _decision_meta(self.layout, state)
        effective_decision_id = (
            int(decision_id) if decision_id is not None
            else (None if state_decision_id < 0 else state_decision_id))
        key = (
            sat, dst_hash, effective_decision_id,
            state_hop_index, pid) if effective_decision_id is not None else (
            sat, dst_hash, round(float(now), 9), pid)
        pending = self._pending.pop(key, None)
        if pending is None:
            pending = _Pending(0.0, 0.0, None, {}, int(self.transitions))
        if stable_decision_key is None and effective_decision_id is not None:
            stable_decision_key = f"{pid}:{state_hop_index}"
        self.replay_transitions.append(_Transition(
            state=state.copy(), action=str(action),
            policy_action_index=pending.policy_action_index,
            behaviour_logprob=pending.behaviour_logprob,
            value=pending.value, reward=float(reward),
            next_state=next_state.copy(), next_mask=_action_mask(next_mask),
            done=bool(done), cost=float(cost), context=pending.context,
            pid=pid, now=now, rollout_id=int(self.current_rollout_id),
            decision_id=effective_decision_id,
            stable_decision_key=stable_decision_key,
            decision_at=(None if decision_at is None else float(decision_at)),
            team_state=(
                None if team_state is None else np.asarray(team_state, dtype=np.float32)),
            next_team_state=(
                None if next_team_state is None else np.asarray(next_team_state, dtype=np.float32)),
            team_reward=None if team_reward is None else float(team_reward),
            cohort_id=cohort_id, done_global=bool(done_global),
            event_seq=int(pending.event_seq)))
        self.transitions += 1
        self.total_transitions += 1
        self.transitions_seen = self.total_transitions
        if len(self.replay_transitions) > self.replay_size:
            del self.replay_transitions[:len(self.replay_transitions) - self.replay_size]
        # C4 must observe the complete cohort terminal stream before a
        # central/e-target update, so its update is deferred to finish_round.

    def finish_round(self, observed_cost_rate: float | None = None) -> float | None:
        if self.mode == "eval" or self._round_finished:
            self._staged_memory.clear()
            return self.last_loss
        self._round_finished = True
        if len(self.replay_transitions) < self.batch_size:
            self._staged_memory.clear()
            return self.last_loss
        if self.algorithm == "aether_rl":
            self._train_dqn_batch()
        else:
            self._train_ppo()
        self._staged_memory.clear()
        return self.last_loss

    # ---- memory / action mapping --------------------------------------
    def _legal_policy_indices(self, obs: np.ndarray, legal: np.ndarray) -> list[int]:
        unpacked = unpack_state(self.layout, obs)
        if self.contract == CONTRACT_AETHER:
            return [i for i in range(5) if legal[i]]
        ids = unpacked["candidate_direction_ids"]
        legal_dirs = {a for a in DIRECTIONS if legal[ACTIONS.index(a)]}
        out = []
        for i, raw in enumerate(ids):
            d = _direction_id_to_action(int(round(float(raw))))
            if d in legal_dirs:
                out.append(i)
        return out

    def _policy_index_action(self, obs: np.ndarray, index: int) -> str:
        if self.contract == CONTRACT_AETHER:
            return ACTIONS[index]
        unpacked = unpack_state(self.layout, obs)
        direction = _direction_id_to_action(
            int(round(float(unpacked["candidate_direction_ids"][index]))))
        if direction is None:
            raise ValueError("policy selected a padded candidate")
        return direction

    def _advance_memory(self, obs, key, aux, probs):
        return None

    def commit_decision(self, decision_id: int, *, attempt_id: str,
                        now_s: float, committed: bool = True) -> bool:
        """Optional hook called only after a native enqueue succeeds."""
        staged = self._staged_memory.pop(int(decision_id), None)
        if not committed or staged is None:
            return False
        obs, key, aux, probs = staged
        self._advance_memory(obs, key, aux, probs)
        return True

    def _context(self, obs, aux) -> dict[str, np.ndarray]:
        return {}

    # ---- training ------------------------------------------------------
    def _returns_by_episode(self, *, bootstrap_head: int | None = None):
        """Compute returns inside explicit terminal-delimited episodes.

        A packet id may be reused by a later rollout or by an artificial
        diagnostic world.  Returns are therefore keyed by rollout and then
        split whenever a terminal transition appears.  A partial final segment
        gets one bootstrap from its own next state; it is never allowed to
        consume a reward from a previous segment.
        """
        groups = defaultdict(list)
        for index, tr in enumerate(self.replay_transitions):
            if tr.rollout_id != self.current_rollout_id:
                continue
            groups[(tr.rollout_id, tr.cohort_id or tr.pid)].append(index)
        returns = {}
        for indices in groups.values():
            indices.sort(key=lambda i: (
                self.replay_transitions[i].event_seq,
                self.replay_transitions[i].now,
                self.replay_transitions[i].decision_id or -1, i))
            segments: list[list[int]] = []
            segment: list[int] = []
            for index in indices:
                segment.append(index)
                if self.replay_transitions[index].done:
                    segments.append(segment)
                    segment = []
            if segment:
                segments.append(segment)
            for segment in segments:
                running = 0.0
                last = self.replay_transitions[segment[-1]]
                if not last.done and np.asarray(last.next_mask, dtype=bool).any():
                    with self.torch.no_grad():
                        if bootstrap_head is None:
                            value = self._critic_value(last.next_state)
                        else:
                            value = self._central_value(
                                last.next_team_state,
                                self._critic_value(last.next_state),
                                head=bootstrap_head)
                        bootstrap = float(value.item())
                    running = self.gamma * bootstrap
                for index in reversed(segment):
                    tr = self.replay_transitions[index]
                    if tr.done:
                        running = tr.reward
                    else:
                        running = tr.reward + self.gamma * running
                    returns[index] = running
        return returns

    def _team_returns_global(self) -> dict[int, float] | None:
        """Return full-cohort reward-to-go along the real global event order.

        A packet id is deliberately absent from the grouping key.  Terminal
        rewards from every offered packet contribute exactly once, including
        packets that never reached an actor decision.  Ties are ordered by the
        native decision id, then packet id.
        """

        if not self._cohort_terminal_rewards:
            return None
        terminals = sorted(self._cohort_terminal_rewards, key=lambda item: (
            item["at_s"], item["decision_id"], item["packet_id"]))
        keys = [(item["at_s"], item["decision_id"], item["packet_id"])
                for item in terminals]
        suffix = [0.0] * (len(terminals) + 1)
        for index in range(len(terminals) - 1, -1, -1):
            suffix[index] = suffix[index + 1] + float(terminals[index]["reward"])

        returns: dict[int, float] = {}
        for index, tr in enumerate(self.replay_transitions):
            if tr.rollout_id != self.current_rollout_id:
                continue
            if tr.policy_action_index is None:
                continue
            decision_key = (
                float(tr.now), int(tr.decision_id or -1), int(tr.pid))
            terminal_index = bisect_left(keys, decision_key)
            returns[index] = suffix[terminal_index]
        return returns

    def _local_training_returns(self) -> dict[int, float]:
        return self._returns_by_episode(bootstrap_head=1)

    def _training_returns(self):
        """Return targets used by PPO; candidates may override explicitly."""

        team_returns = self._team_returns_global()
        if team_returns is not None:
            self._last_return_stats = {
                "mode": "global_full_cohort_terminal_rewards",
                "terminal_events": len(self._cohort_terminal_rewards),
                "terminal_reward_sum": math.fsum(
                    float(item["reward"]) for item in self._cohort_terminal_rewards),
                "grouping": "global_event_order",
            }
            return team_returns
        self._last_return_stats = {
            "mode": "shared_packet_fallback",
            "reason": "no authoritative cohort terminal stream",
        }
        return self._returns_by_episode()

    def _central_value(self, team_state, fallback, *, head: int = 0):
        if self.central_critic is None:
            return fallback
        if team_state is None:
            if str(self.cfg.get(
                    "candidate_missing_team_state_policy", "fail")) == \
                    "zero_diagnostic":
                team_state = np.zeros(48, dtype=np.float32)
            else:
                raise LearningUnavailable(
                    "central critic training requires an explicit team state; "
                    "zero-state substitution is not permitted")
        tensor = self.torch.from_numpy(
            np.asarray(team_state, dtype=np.float32)).unsqueeze(0)
        values = self.central_critic(tensor).squeeze(0)
        if values.ndim == 0:
            if int(head) != 0:
                raise ValueError("single-head central critic has no local head")
            return values
        if int(head) not in (0, 1):
            raise ValueError("central critic head must be 0 (team) or 1 (local)")
        return values[int(head)]

    def _ppo_epochs(self) -> int:
        """Default PPO epoch budget; algorithms may override explicitly."""
        return 2

    def _compose_ppo_advantages(
        self,
        *,
        rows: list[int],
        team_returns: "Any",
        team_values: "Any",
        local_returns: "Any",
        local_values: "Any",
    ):
        """Return the algorithm's detached policy advantages.

        C1/C3 use the global team advantage.  C2 overrides this hook so the
        source-level ``(1-alpha) A_team + alpha A_ipa`` combination is
        explicit and auditable rather than hidden in a reward proxy.
        """

        return team_returns - team_values

    def _capture_gradient_diagnostics(self) -> None:
        return None

    def _train_ppo(self):
        torch = self.torch
        returns = self._training_returns()
        rows = [
            i for i, tr in enumerate(self.replay_transitions)
            if tr.rollout_id == self.current_rollout_id
            and tr.policy_action_index is not None]
        self._last_ppo_transition_count = len(rows)
        self._last_ppo_rollout_ids = sorted({
            self.replay_transitions[i].rollout_id for i in rows})
        if not rows:
            return
        # Stable round-level PPO: recompute current policy/value from the same
        # stored legal observations; behaviour probabilities stay untouched.
        old_lp = torch.tensor([self.replay_transitions[i].behaviour_logprob for i in rows],
                              dtype=torch.float32)
        actions = torch.tensor([self.replay_transitions[i].policy_action_index for i in rows],
                               dtype=torch.long)
        target_returns = torch.tensor([returns[i] for i in rows], dtype=torch.float32)
        local_returns_map = self._local_training_returns()
        local_target_returns = torch.tensor(
            [local_returns_map[i] for i in rows], dtype=torch.float32)
        # PPO advantages are frozen and normalized exactly once over the
        # current rollout's valid actor decisions.  Per-minibatch
        # renormalization would make the advantage scale depend on batch
        # composition and invalidate the old-policy comparison.
        with torch.no_grad():
            old_team_values = torch.stack([
                self._central_value(
                    self.replay_transitions[i].team_state, None, head=0)
                for i in rows
            ]).detach()
            old_local_values = torch.stack([
                self._central_value(
                    self.replay_transitions[i].team_state, None, head=1)
                for i in rows
            ]).detach()
            raw_advantages = self._compose_ppo_advantages(
                rows=rows,
                team_returns=target_returns,
                team_values=old_team_values,
                local_returns=local_target_returns,
                local_values=old_local_values,
            ).detach()
        advantages = ((raw_advantages - raw_advantages.mean())
                      / raw_advantages.std(unbiased=False).clamp_min(1e-6))
        self._last_ppo_advantage_stats = {
            "count": int(len(rows)),
            "mean": float(raw_advantages.mean().detach()),
            "std": float(raw_advantages.std(unbiased=False).detach()),
            "normalized": True,
            "algorithm_advantage": dict(getattr(
                self, "_last_c2_advantage_stats", {})),
            **dict(self._last_return_stats),
        }
        states = [self.replay_transitions[i].state for i in rows]
        for epoch in range(int(self._ppo_epochs())):
            order = self.rng.permutation(len(rows))
            for start in range(0, len(order), self.batch_size):
                batch_indices = order[start:start + self.batch_size]
                b_states = [states[i] for i in batch_indices]
                b_actions = actions[batch_indices]
                b_old = old_lp[batch_indices]
                b_returns = target_returns[batch_indices]
                b_local_returns = local_target_returns[batch_indices]
                b_advantages = advantages[batch_indices]
                logits = []
                values = []
                local_values = []
                for row_index in batch_indices:
                    tr = self.replay_transitions[rows[row_index]]
                    out = self._forward_train_transition(tr)
                    logits.append(out[0])
                    values.append(out[1])
                    local_values.append(self._central_value(
                        tr.team_state, None, head=1))
                logits = torch.stack(logits)
                values = torch.stack(values)
                local_values = torch.stack(local_values)
                log_probs = torch.log_softmax(logits, dim=-1)
                selected = log_probs.gather(-1, b_actions.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(selected - b_old)
                clip = float(self.cfg.get("ppo_clip", 0.2))
                policy_loss = -torch.minimum(
                    ratio * b_advantages,
                    ratio.clamp(1.0 - clip, 1.0 + clip) * b_advantages).mean()
                finite_actions = torch.isfinite(logits)
                entropy = (-(log_probs.exp() * log_probs)
                           .masked_fill(~finite_actions, 0.0).sum(dim=-1).mean())
                team_value_loss = torch.mean((values - b_returns) ** 2)
                local_value_loss = torch.mean(
                    (local_values - b_local_returns) ** 2)
                value_loss = 0.5 * (team_value_loss + local_value_loss)
                # C3's predictor is frozen during the actor/PPO phase.  Its
                # supervised update happens once after the rollout optimization
                # below, using the separate predictor optimizer.
                aux_loss = None
                if self.algorithm != "pa_msc_pair":
                    aux_loss = self._update_auxiliary_loss(
                        [self.replay_transitions[rows[i]] for i in batch_indices], returns)
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                if aux_loss is not None:
                    loss = loss + float(self.cfg.get("candidate_aux_weight", 0.25)) * aux_loss
                self.actor_opt.zero_grad()
                self.critic_opt.zero_grad()
                loss.backward()
                self._capture_gradient_diagnostics()
                if self.clip_norm is not None:
                    optimized_parameters = list(self.actor.parameters())
                    if self.central_critic is not None:
                        optimized_parameters.extend(self.central_critic.parameters())
                    else:
                        optimized_parameters.extend(self.critic.parameters())
                    torch.nn.utils.clip_grad_norm_(
                        optimized_parameters, float(self.clip_norm))
                self.actor_opt.step()
                self.critic_opt.step()
                self.train_steps += 1
                self.total_train_steps += 1
                self.last_loss = float(loss.detach())
                self.last_loss_components = {
                    "policy": float(policy_loss.detach()),
                    "value": float(value_loss.detach()),
                    "team_value": float(team_value_loss.detach()),
                    "local_value": float(local_value_loss.detach()),
                    "entropy": float(entropy.detach()),
                    "auxiliary": (
                        None if aux_loss is None else float(aux_loss.detach())),
                }
        if self.algorithm == "pa_msc_pair" and self.predictor_opt is not None:
            predictor_loss = self._update_auxiliary_loss(
                [self.replay_transitions[i] for i in rows], returns)
            if predictor_loss is not None:
                self.predictor_opt.zero_grad()
                predictor_loss.backward()
                if self.clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.actor.predictor.parameters()),
                        float(self.clip_norm))
                self.predictor_opt.step()
                self.last_loss_components["auxiliary"] = float(
                    predictor_loss.detach())

    def _train_dqn_batch(self):
        torch = self.torch
        candidates = [tr for tr in self.replay_transitions
                      if tr.policy_action_index is not None]
        if len(candidates) < self.batch_size:
            return
        take = self.rng.choice(
            len(candidates), size=min(self.batch_size, len(candidates)), replace=False)
        batch = [candidates[int(i)] for i in take]
        state_tensor = torch.from_numpy(np.stack([tr.state for tr in batch]))
        next_tensor = torch.from_numpy(np.stack([tr.next_state for tr in batch]))
        action_tensor = torch.tensor([tr.policy_action_index for tr in batch], dtype=torch.long)
        reward_tensor = torch.tensor([tr.reward for tr in batch], dtype=torch.float32)
        done_tensor = torch.tensor([tr.done for tr in batch], dtype=torch.float32)
        q_values = []
        gate_losses = []
        for state in state_tensor:
            logits, _, _ = self._forward_train(state, return_full=True)
            q_values.append(logits)
        q_values = torch.stack(q_values)
        q_selected = q_values.gather(-1, action_tensor.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            next_q = []
            for j, tr in enumerate(batch):
                legal_next = torch.tensor(
                    [bool(tr.next_mask[i]) for i in range(len(ACTIONS))],
                    dtype=torch.bool, device=state_tensor.device)
                if bool(tr.done) or not legal_next.any():
                    next_q.append(torch.zeros(len(ACTIONS), device=state_tensor.device))
                    continue
                target_out = self.target_actor(
                    self._aether_batch(next_tensor[j]), legal_next.unsqueeze(0))
                next_q.append(target_out.u_gated[0].masked_fill(~legal_next, -1e9))
            next_q = torch.stack(next_q)
            target_q = next_q.max(dim=-1).values
            target = reward_tensor + self.gamma * (1.0 - done_tensor) * target_q
        behavior_probs = []
        for tr in batch:
            stored = (tr.context or {}).get("behaviour_distribution")
            if stored is None:
                policy_probs_value = policy_probs[len(behavior_probs)]
            else:
                policy_probs_value = torch.as_tensor(
                    stored, dtype=torch.float32, device=policy_probs.device)
            behavior_probs.append(policy_probs_value)
        behavior_probs = torch.stack(behavior_probs)
        # A_team is centered by the actual behavior distribution, including
        # epsilon exploration, not by the current actor's un-mixed softmax.
        advantages = self._aether_mod.team_advantages(
            critic_all, legal_mask, behavior_probs)
        masked_policy_scores = policy_scores.masked_fill(~legal_mask, -1e9)
        log_action_probs = masked_policy_scores - torch.logsumexp(
            masked_policy_scores, dim=-1, keepdim=True)
        team_policy_loss = -(
            log_action_probs * advantages.detach() * legal_mask.float()
        ).sum(dim=-1) / legal_mask.float().sum(dim=-1).clamp_min(1.0)
        team_policy_loss = team_policy_loss.mean()
        # The central critic is trained on a one-over-cohort normalized team
        # loss, while local Q uses the platform's per-packet reward.  Rescale
        # the local action advantage by the same offered-cohort size before
        # forming e_target; otherwise the externality target is dominated by
        # an arbitrary reward denominator difference.
        cohort_scale = max(1, len(self.replay_transitions))
        local_advantage = (action_values - (
            behavior_probs * action_values).sum(dim=-1, keepdim=True)) / cohort_scale
        team_advantage = self._aether_mod.team_advantages(
            critic_all, legal_mask, behavior_probs)
        e_target = (team_advantage - local_advantage).detach()

        q_loss = torch.nn.functional.smooth_l1_loss(q_selected, target)
        gate_loss = self._aether_gate_loss(batch)
        externality_loss = self._aether_externality_loss(batch, e_target)
        loss = q_loss + gate_loss + externality_loss
        self.actor_opt.zero_grad()
        loss.backward()
        if self.clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), float(self.clip_norm))
        self.actor_opt.step()
        self.train_steps += 1
        self.total_train_steps += 1
        self.last_loss = float(loss.detach())
        self.last_loss_components = {
            "q": float(q_loss.detach()),
            "gate": float(gate_loss.detach()),
            "externality": float(externality_loss.detach()),
        }
        if self.total_train_steps % self.target_update_interval == 0:
            self.target_actor.load_state_dict(self.actor.state_dict())

    # ---- save/load -----------------------------------------------------
    def diagnostics(self) -> dict:
        return {
            "schema": "leo-sim-four-routing-agent/v1",
            "algorithm": self.algorithm,
            "contract": self.contract,
            "variant": self.variant,
            "mode": self.mode,
            "input_dim": int(self.input_dim),
            "seed": self.seed,
            "decisions": int(self.decisions),
            "transitions": int(self.transitions),
            "train_steps": int(self.train_steps),
            "total_decisions": int(self.total_decisions),
            "total_transitions": int(self.total_transitions),
            "total_train_steps": int(self.total_train_steps),
            "replay_size": len(self.replay_transitions),
            "checkpoint_decisions": int(max(0, self.total_decisions - self.decisions)),
            "checkpoint_transitions": int(max(0, self.total_transitions - self.transitions)),
            "checkpoint_train_steps": int(max(0, self.total_train_steps - self.train_steps)),
            "rollout_id": int(self.current_rollout_id),
            "rollout_counter": int(self.rollout_counter),
            "last_ppo_transition_count": int(self._last_ppo_transition_count),
            "last_ppo_rollout_ids": list(self._last_ppo_rollout_ids),
            "last_ppo_advantage_stats": dict(self._last_ppo_advantage_stats),
            "auxiliary_label_checks": len(self._aux_label_checks),
            "auxiliary_label_matches": len(self._aux_label_matches),
            "auxiliary_label_match_rate": (
                len(self._aux_label_matches) / len(self._aux_label_checks)
                if self._aux_label_checks else None),
            "auxiliary_supervision_terms": int(self.auxiliary_loss_terms),
            "auxiliary_supervision_weight": float(
                self.cfg.get("candidate_aux_weight", 0.25)),
            "last_loss": self.last_loss,
            "last_loss_components": dict(self.last_loss_components),
            "checkpoint_verified": bool(self.checkpoint_verified),
            "checkpoint_sha256": self.checkpoint_sha256,
            "metadata_sha256": self.metadata_sha256,
            "loaded_checkpoint_sha256": self.loaded_checkpoint_sha256,
            "loaded_checkpoint_metadata_sha256": self.loaded_checkpoint_metadata_sha256,
            "torch_version": str(self.torch.__version__),
            "torch_threads": int(self.torch.get_num_threads()),
            "execution_mode": (
                "argmax" if self.mode == "eval" else
                "epsilon_mixture_sampled"),
            "online_parameter_count": int(sum(
                parameter.numel() for parameter in self.actor.parameters())),
            "inference_us_p50": _percentile_s(
                self._inference_latency_s, 50.0),
            "inference_us_p99": _percentile_s(
                self._inference_latency_s, 99.0),
            "inference_timing_scope": (
                "online_context_and_actor_forward_when_model_invoked"),
            "inference_timing_samples": len(self._inference_latency_s),
        }

    def _resume_runtime_state(self) -> dict[str, Any]:
        return {"mirror": self._mirror}

    def _extra_resume_state(self) -> dict[str, Any]:
        return {}

    def _restore_extra_resume_state(self, value) -> None:
        return None

    def _restore_runtime_state(self, value: Mapping[str, Any] | None) -> None:
        if not value:
            return
        mirror = value.get("mirror")
        if isinstance(mirror, dict):
            self._mirror = dict(mirror)

    def _checkpoint_files(self):
        from dataclasses import asdict, is_dataclass
        actor_config = (
            asdict(self.actor.config)
            if getattr(self.actor, "config", None) is not None
            and is_dataclass(self.actor.config) else None)
        return {
            "algorithm": self.algorithm,
            "contract": self.contract,
            "variant": self.variant,
            "actor_config": actor_config,
            "input_dim": int(self.input_dim),
            "model_input_dim": int(self.model_input_dim),
            "actions": list(ACTIONS),
            "candidate_variant": self.variant,
            "observation_schema": OBSERVATION_SCHEMA,
            "feature_normalization": self.feature_config.identity(),
            "training_credit_schema": (
                "aether-team-context-v1" if self.algorithm == "aether_rl"
                else "full-cohort-team-local-two-head-v1"),
            "c2_advantage_alpha": float(
                self.cfg.get("candidate_c2_advantage_alpha", 0.0)),
            "c2_ipa_mode": str(
                self.cfg.get("candidate_c2_ipa_mode", "checked_only")),
            "c2_local_advantage_semantics": "generic_packet_reward_ablation_only",
            "seed": int(self.seed),
        }

    def save_and_verify(self, directory: str | Path) -> dict:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        online = out / "online.pt"
        resume = out / "resume.pt"

        def optim_state(opt):
            return None if opt is None else opt.state_dict()

        counters = {
            "decisions": self.decisions,
            "transitions": self.transitions,
            "train_steps": self.train_steps,
            "total_decisions": self.total_decisions,
            "total_transitions": self.total_transitions,
            "total_train_steps": self.total_train_steps,
            "rollout_counter": self.rollout_counter,
            "current_rollout_id": self.current_rollout_id,
            "last_loss": self.last_loss,
        }
        identity = self._checkpoint_files()
        deployment_scalars = self._online_deployment_scalars()
        online_payload = {
            "schema": "leo-sim-four-routing-online/v3",
            "state_dict": self.actor.state_dict(),
            "deployment_scalars": deployment_scalars,
            "identity": identity,
            "counters": counters,
        }
        training_payload = {
            "schema": "leo-sim-four-routing-resume-state/v3",
            "state_dict": self.actor.state_dict(),
            "optimizer": self.actor_opt.state_dict(),
            "predictor_optimizer": optim_state(self.predictor_opt),
            "critic_state_dict": (
                self.central_critic.state_dict()
                if self.central_critic is not None else self.critic.state_dict()),
            "critic_optimizer": optim_state(self.critic_opt),
            "target_state_dict": (
                None if self.target_actor is None
                else self.target_actor.state_dict()),
            "identity": identity,
            "counters": counters,
        }
        self.torch.save(online_payload, online)
        online_sha = _sha(online)

        # Verify the exact bytes written before publishing metadata.  This is a
        # read-back of the artifact, not a statement about model quality.
        reread = self.torch.load(online, map_location="cpu", weights_only=False)
        expected_actor = self.actor.state_dict()
        observed_actor = reread.get("state_dict")
        if not isinstance(observed_actor, dict)                 or set(observed_actor) != set(expected_actor):
            raise LearningUnavailable("checkpoint actor state keys mismatch")
        if any(not self.torch.equal(observed_actor[key], expected_actor[key])
               for key in expected_actor):
            raise LearningUnavailable("checkpoint actor state roundtrip mismatch")
        if reread.get("identity") != identity:
            raise LearningUnavailable("checkpoint identity roundtrip mismatch")
        if reread.get("deployment_scalars") != deployment_scalars:
            raise LearningUnavailable(
                "online checkpoint policy scalar roundtrip mismatch")
        if any(key in reread for key in (
                "critic_state_dict", "optimizer", "target_state_dict",
                "controller_state", "training_state")):
            raise LearningUnavailable(
                "online checkpoint must not contain training-only privileged state")

        meta = dict(identity)
        meta.update({
            "schema": "leo-sim-four-routing-checkpoint/v2",
            "checkpoint_file": "online.pt",
            "checkpoint_sha256": online_sha,
            "checkpoint_verified": True,
            "checkpoint_verification": "torch_readback_state_identity_policy_scalars",
            "training_counters": dict(counters),
            "deployment_scalars": deployment_scalars,
            "online_payload_scope": "actor_and_policy_scalars",
            "training_state_location": "resume.pt",
            "torch_version": str(self.torch.__version__),
        })
        meta_path = out / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        metadata_sha = _sha(meta_path)

        resume_payload = dict(training_payload)
        resume_payload["numpy_rng_state"] = self.rng.bit_generator.state
        resume_payload["torch_rng_state"] = self.torch.get_rng_state()
        resume_payload["runtime_state"] = self._resume_runtime_state()
        resume_payload["extra_training_state"] = self._extra_resume_state()
        resume_payload["transitions"] = [
            {
                "state": tr.state, "action": tr.action,
                "policy_action_index": tr.policy_action_index,
                "behaviour_logprob": tr.behaviour_logprob,
                "value": tr.value, "reward": tr.reward,
                "next_state": tr.next_state, "next_mask": tr.next_mask,
                "done": tr.done, "cost": tr.cost, "pid": tr.pid,
                "now": tr.now,
                "context": tr.context,
                "rollout_id": tr.rollout_id,
                "decision_id": tr.decision_id,
                "stable_decision_key": tr.stable_decision_key,
                "decision_at": tr.decision_at,
                "team_state": tr.team_state,
                "next_team_state": tr.next_team_state,
                "team_reward": tr.team_reward,
                "cohort_id": tr.cohort_id,
                "done_global": tr.done_global,
                "event_seq": tr.event_seq,
            }
            for tr in self.replay_transitions
        ]
        self.torch.save(resume_payload, resume)
        resume_sha = _sha(resume)
        manifest = {
            "schema": "leo-sim-four-routing-resume/v1",
            "identity": identity,
            "files": {
                "resume.pt": resume_sha,
                "online.pt": online_sha,
                "metadata.json": metadata_sha,
            },
            "counters": dict(counters),
        }
        (out / "resume-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        self.checkpoint_verified = True
        self.checkpoint_sha256 = online_sha
        self.metadata_sha256 = metadata_sha
        diag = self.diagnostics()
        diag.update({
            "checkpoint_path": str(online),
            "checkpoint_sha256": online_sha,
            "metadata_path": str(meta_path),
            "metadata_sha256": metadata_sha,
            "resume_path": str(out),
            "resume_manifest_sha256": _sha(out / "resume-manifest.json"),
        })
        return diag

    def _load_eval_checkpoint(self):
        path = Path(self.cfg["checkpoint_path"])
        metadata_path = path.with_name("metadata.json")
        expected = self.cfg.get("checkpoint_metadata_sha256")
        if expected is None or _sha(metadata_path) != expected:
            raise LearningUnavailable("checkpoint metadata SHA mismatch")
        meta = json.loads(metadata_path.read_text())
        if meta.get("algorithm") != self.algorithm or meta.get("contract") != self.contract:
            raise LearningUnavailable("checkpoint identity mismatch")
        if meta.get("input_dim") != self.input_dim:
            raise LearningUnavailable("checkpoint observation width mismatch")
        if meta.get("observation_schema") != OBSERVATION_SCHEMA:
            raise LearningUnavailable("checkpoint observation schema mismatch")
        if meta.get("feature_normalization") != self.feature_config.identity():
            raise LearningUnavailable("checkpoint feature normalization mismatch")
        from dataclasses import asdict, is_dataclass
        actor_config = (
            asdict(self.actor.config)
            if getattr(self.actor, "config", None) is not None
            and is_dataclass(self.actor.config) else None)
        if meta.get("actor_config") != actor_config:
            raise LearningUnavailable("checkpoint actor config mismatch")
        if meta.get("checkpoint_verified") is not True:
            raise LearningUnavailable("checkpoint lacks verified readback receipt")
        if meta.get("checkpoint_sha256") != self.cfg.get("checkpoint_sha256"):
            raise LearningUnavailable("checkpoint metadata SHA disagrees with eval config")
        if _sha(path) != self.cfg.get("checkpoint_sha256"):
            raise LearningUnavailable("checkpoint SHA mismatch")
        payload = self.torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("identity") != meta.get("identity", {}):
            # Older checkpoints do not carry nested identity; compare the fields
            # that exist in the metadata contract.
            identity = payload.get("identity") or {}
            for key in ("algorithm", "contract", "candidate_variant", "input_dim"):
                if identity.get(key) != meta.get(key):
                    raise LearningUnavailable(
                        f"checkpoint payload identity mismatch: {key}")
        payload_scalars = payload.get("deployment_scalars")
        if meta.get("deployment_scalars") != payload_scalars:
            raise LearningUnavailable(
                "checkpoint metadata/payload policy scalars disagree")
        try:
            self._load_online_deployment_scalars(payload_scalars)
        except (KeyError, TypeError, ValueError) as exc:
            raise LearningUnavailable(
                f"invalid online policy scalars: {exc}") from exc
        self.actor.load_state_dict(payload["state_dict"])
        counters = payload.get("counters", {})
        self.total_decisions = int(counters.get(
            "total_decisions", counters.get("decisions", 0)))
        self.total_transitions = int(counters.get(
            "total_transitions", counters.get("transitions", 0)))
        self.total_train_steps = int(counters.get(
            "total_train_steps", counters.get("train_steps", 0)))
        self.decisions = 0
        self.transitions = 0
        self.train_steps = 0
        self.transitions_seen = self.total_transitions
        self.checkpoint_verified = True
        self.checkpoint_sha256 = self.cfg.get("checkpoint_sha256")
        self.metadata_sha256 = expected
        self.rollout_counter = int(counters.get("rollout_counter", 0))
        self.current_rollout_id = int(counters.get("current_rollout_id", 0))
        self.loaded_checkpoint_sha256 = self.cfg.get("checkpoint_sha256")
        self.loaded_checkpoint_metadata_sha256 = expected

    def _load_resume_bundle(self, root: Path, expected_sha: str | None):
        manifest_path = root / "resume-manifest.json"
        if expected_sha is None or _sha(manifest_path) != expected_sha:
            raise LearningUnavailable("resume manifest SHA mismatch")
        manifest = json.loads(manifest_path.read_text())
        for name, expected in (manifest.get("files") or {}).items():
            candidate = root / name
            if candidate.is_symlink() or not candidate.is_file():
                raise LearningUnavailable(f"resume file missing: {name}")
            if _sha(candidate) != expected:
                raise LearningUnavailable(f"resume file SHA mismatch: {name}")
        payload = self.torch.load(root / "resume.pt", map_location="cpu", weights_only=False)
        identity = payload.get("identity", {})
        if identity.get("algorithm") != self.algorithm or identity.get("contract") != self.contract:
            raise LearningUnavailable("resume identity mismatch")
        if identity.get("input_dim") != self.input_dim:
            raise LearningUnavailable("resume observation width mismatch")
        if identity.get("observation_schema") != OBSERVATION_SCHEMA:
            raise LearningUnavailable("resume observation schema mismatch")
        if identity.get("feature_normalization") != self.feature_config.identity():
            raise LearningUnavailable("resume feature normalization mismatch")
        from dataclasses import asdict, is_dataclass
        actor_config = (
            asdict(self.actor.config)
            if getattr(self.actor, "config", None) is not None
            and is_dataclass(self.actor.config) else None)
        if identity.get("actor_config") != actor_config:
            raise LearningUnavailable("resume actor config mismatch")
        self.actor.load_state_dict(payload["state_dict"])
        self.actor_opt.load_state_dict(payload["optimizer"])
        if payload.get("predictor_optimizer") is not None:
            if self.predictor_opt is None:
                raise LearningUnavailable(
                    "resume contains a predictor optimizer but this agent has none")
            self.predictor_opt.load_state_dict(payload["predictor_optimizer"])
        if payload.get("critic_state_dict") is not None:
            if self.central_critic is not None:
                self.central_critic.load_state_dict(payload["critic_state_dict"])
            else:
                self.critic.load_state_dict(payload["critic_state_dict"])
        if payload.get("critic_optimizer") is not None:
            self.critic_opt.load_state_dict(payload["critic_optimizer"])
        if payload.get("target_state_dict") is not None:
            if self.target_actor is None:
                raise LearningUnavailable(
                    "resume contains a target actor but this algorithm has none")
            self.target_actor.load_state_dict(payload["target_state_dict"])
        counters = payload.get("counters", {})
        self.total_decisions = int(counters.get(
            "total_decisions", counters.get("decisions", 0)))
        self.total_transitions = int(counters.get(
            "total_transitions", counters.get("transitions", 0)))
        self.total_train_steps = int(counters.get(
            "total_train_steps", counters.get("train_steps", 0)))
        self.decisions = 0
        self.transitions = 0
        self.train_steps = 0
        self.transitions_seen = self.total_transitions
        self.last_loss = counters.get("last_loss")
        self.rollout_counter = int(counters.get("rollout_counter", 0))
        np_state = payload.get("numpy_rng_state")
        if np_state is not None:
            self.rng.bit_generator.state = np_state
        torch_state = payload.get("torch_rng_state")
        if torch_state is not None:
            self.torch.set_rng_state(torch_state)
        self._restore_runtime_state(payload.get("runtime_state"))
        self._restore_extra_resume_state(payload.get("extra_training_state"))
        for item in payload.get("transitions", []):
            self.replay_transitions.append(_Transition(**item))
        if len(self.replay_transitions) > self.replay_size:
            del self.replay_transitions[:len(self.replay_transitions) - self.replay_size]
        self.loaded_resume_path = str(root.resolve())
        self.loaded_resume_sha256 = expected_sha

    # ---- shared helpers ------------------------------------------------
    def _build_critic(self, torch):
        d = self.model_input_dim
        return torch.nn.Sequential(
            torch.nn.LayerNorm(d), torch.nn.Linear(d, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))

    def _critic_value(self, state):
        tensor = self.torch.from_numpy(_model_input(self.layout, state)).unsqueeze(0)
        return self.critic(tensor).squeeze(-1).squeeze(0)

    def _forward_train(self, state, return_full=False):
        logits, value, aux = self._forward(state)
        return logits, value

    def _forward_train_transition(self, tr):
        return self._forward_train(tr.state)

    def _apply_behaviour_mix(self, logits, context):
        if not context or context.get("policy_legal_mask") is None:
            return logits
        mask = self.torch.from_numpy(
            np.asarray(context["policy_legal_mask"], dtype=bool)).to(logits.device)
        epsilon = float(context.get("behaviour_epsilon", 0.0))
        probs = self.torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
        if epsilon > 0:
            uniform = mask.float() / mask.float().sum().clamp_min(1.0)
            probs = (1.0 - epsilon) * probs + epsilon * uniform
        return self.torch.log(probs.clamp_min(1e-30)).masked_fill(~mask, -1e9)


@register_agent("pa_msc_dmd", scope="shared")
class PAMSCDMDAgent(_BaseFourRoutingAgent):
    algorithm = "pa_msc_dmd"
    contract = CONTRACT_PA_MSC_DMD

    def _build_actor(self):
        from ..routing_candidates.algorithms.pa_msc_dmd import (
            PAMSCDMDActorConfig, PAMscDmdActor,
        )
        a_prime_only = self.variant == "a_prime"
        fixed_variant = bool(
            self.cfg.get("candidate_fixed_variant", False)
            or not bool(self.cfg.get("candidate_source_faithful", True))
            or self.variant in {"fix", "fixed", "c1_fix"})
        default_workload_bound = 4.0 if fixed_variant else 1.0
        config = PAMSCDMDActorConfig(
            mechanism_b=not a_prime_only,
            b1_enabled=(not a_prime_only and self.variant != "no_b1"),
            b2_enabled=(not a_prime_only and self.variant != "no_b2"),
            b3_enabled=(not a_prime_only and self.variant != "no_b3"),
            detach_ext_grad=bool(self.cfg.get("candidate_detach_ext_grad", True)),
            source_faithful=(
                bool(self.cfg.get("candidate_source_faithful", True))
                and not fixed_variant),
            fixed_variant=fixed_variant,
            workload_upper_bound=float(self.cfg.get(
                "candidate_c1_workload_upper_bound", default_workload_bound)),
        )
        self._c1_workload_upper_bound = float(config.workload_upper_bound)
        self._c1_b2_runtime = {
            "decisions": 0,
            "pair_total": 0,
            "structural_overlap_pairs": 0,
            "overlap_nonzero_pairs": 0,
            "cf_nonzero_candidates": 0,
            "candidate_visits": 0,
            "rho_prior_valid_slots": 0,
            "rho_prior_slots": 0,
            "b3_same_time_updates": 0,
        }
        self._c1_gradient_runtime = {
            "steps": 0,
            "b2_grad_norm_last": None,
            "b2_grad_norm_sum": 0.0,
            "b2_grad_elements_nonzero_sum": 0,
            "b2_grad_elements_total_sum": 0,
            "b2_cf_input_grad_norm_last": None,
            "b2_cf_input_grad_norm_sum": 0.0,
            "b2_cf_input_grad_elements_nonzero_sum": 0,
            "b2_cf_input_grad_elements_total": 0,
            "optimized_grad_norm_last": None,
            "central_critic_grad_norm_last": None,
            "local_critic_grad_norm_last": None,
        }
        self._c1_workload_range_excluded = 0
        self.critic = self._build_critic(self.torch)
        self.critic_opt = self.torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        return PAMscDmdActor(config)

    def _forward(self, state, *, deterministic_context=None):
        from ..routing_candidates.features import build_pa_msc_dmd_inputs
        unpacked = unpack_state(self.layout, state)
        # Rebuild the legal mask from stored candidate ids and the action mask
        # that was already appended by the observation builder.
        legal = unpacked["legal"].astype(bool)
        cand = unpacked["cand_mask"].astype(bool) & legal
        if not cand.any():
            raise ValueError("PA-MSC-DMD has no legal candidate")
        y = None if deterministic_context is None or deterministic_context.get("y_prev") is None \
            else self.torch.from_numpy(deterministic_context["y_prev"]).unsqueeze(0)
        pi = None if deterministic_context is None or deterministic_context.get("pi_prev") is None \
            else self.torch.from_numpy(deterministic_context["pi_prev"]).unsqueeze(0)
        dt = self.torch.tensor([0.0 if deterministic_context is None
                                else deterministic_context.get("dt", 0.0)], dtype=self.torch.float32)
        x = self.torch.from_numpy(unpacked["res_phys_resid"]).unsqueeze(0)
        ctx = self.torch.from_numpy(unpacked["cand_ctx"]).unsqueeze(0)
        pair = self.torch.from_numpy(unpacked["pair_rel"]).unsqueeze(0)
        mask = self.torch.from_numpy(cand).unsqueeze(0)
        out = self.actor(x, ctx, pair, mask, y_prev=y, pi_prev=pi, dt_loc=dt,
                         eps_adm=0.0)
        logits = out.logits[0].masked_fill(~mask[0], -1e9)
        value = self._critic_value(state)
        aux = {"y_next": out.y_next, "logits": logits,
               "y_prev": y, "pi_prev": pi, "dt": dt,
               "w_casc": out.aux.get("w_casc"),
               "psat_logit": out.aux.get("psat_logit"),
               "ext_pred": out.aux.get("ext_pred")}
        for name in (
                "b2_pair_total", "b2_structural_overlap_pair_count",
                "b2_overlap_nonzero_pair_count", "b2_cf_nonzero_candidate_count"):
            aux[name] = out.aux.get(name)
        aux["b3_same_time_update_count"] = out.aux.get(
            "b3_same_time_update_count")
        runtime = self._c1_b2_runtime
        runtime["decisions"] += 1
        runtime["candidate_visits"] += int(mask[0].sum().item())
        runtime["pair_total"] += int(aux.get("b2_pair_total") or 0)
        runtime["structural_overlap_pairs"] += int(
            aux.get("b2_structural_overlap_pair_count") or 0)
        runtime["overlap_nonzero_pairs"] += int(
            aux.get("b2_overlap_nonzero_pair_count") or 0)
        runtime["cf_nonzero_candidates"] += int(
            aux.get("b2_cf_nonzero_candidate_count") or 0)
        runtime["b3_same_time_updates"] += int(
            aux.get("b3_same_time_update_count") or 0)
        rho_valid = out.aux.get("rho_prior_valid")
        if isinstance(rho_valid, self.torch.Tensor):
            active = mask[0].unsqueeze(-1) & self.torch.from_numpy(
                unpacked["res_phys_resid"][..., 16] > 0.5).to(mask.device)
            runtime["rho_prior_slots"] += int(active.sum().item())
            runtime["rho_prior_valid_slots"] += int(
                (rho_valid[0].bool() & active).sum().item())
        return logits, value, aux

    def _capture_gradient_diagnostics(self) -> None:
        stats = self._c1_gradient_runtime
        def _module_grad_stats(module):
            squares = []
            nonzero = 0
            total = 0
            for parameter in module.parameters():
                total += int(parameter.numel())
                if parameter.grad is None:
                    continue
                grad = parameter.grad.detach()
                squares.append(float(grad.pow(2).sum().item()))
                nonzero += int((grad.abs() > 1e-12).sum().item())
            norm = math.sqrt(math.fsum(squares)) if squares else 0.0
            return norm, nonzero, total

        optimized_modules = [self.actor]
        if self.central_critic is not None:
            optimized_modules.append(self.central_critic)
        optimized_squares = []
        for module in optimized_modules:
            optimized_squares.extend(
                float(parameter.grad.detach().pow(2).sum().item())
                for parameter in module.parameters()
                if parameter.grad is not None)
        stats["optimized_grad_norm_last"] = (
            math.sqrt(math.fsum(optimized_squares))
            if optimized_squares else 0.0)
        stats["central_critic_grad_norm_last"] = (
            _module_grad_stats(self.central_critic)[0]
            if self.central_critic is not None else None)
        stats["local_critic_grad_norm_last"] = _module_grad_stats(self.critic)[0]
        params = list(self.actor.grad_scorer.parameters())
        squares = []
        nonzero = 0
        total = 0
        for parameter in params:
            total += int(parameter.numel())
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach()
            squares.append(float(grad.pow(2).sum().item()))
            nonzero += int((grad.abs() > 1e-12).sum().item())
        norm = math.sqrt(math.fsum(squares)) if squares else 0.0
        first_weight = self.actor.grad_scorer[0].weight
        cf_col = first_weight.shape[1] - 2
        cf_grad = (
            None if first_weight.grad is None
            else first_weight.grad.detach()[:, cf_col])
        cf_norm = (
            0.0 if cf_grad is None
            else float(cf_grad.pow(2).sum().sqrt().item()))
        cf_nonzero = (
            0 if cf_grad is None
            else int((cf_grad.abs() > 1e-12).sum().item()))
        cf_total = int(first_weight.shape[0])
        stats["steps"] += 1
        stats["b2_grad_norm_last"] = norm
        stats["b2_grad_norm_sum"] += norm
        stats["b2_grad_elements_nonzero_sum"] += nonzero
        stats["b2_grad_elements_total_sum"] += total
        stats["b2_cf_input_grad_norm_last"] = cf_norm
        stats["b2_cf_input_grad_norm_sum"] += cf_norm
        stats["b2_cf_input_grad_elements_nonzero_sum"] += cf_nonzero
        stats["b2_cf_input_grad_elements_total"] += cf_total

    def _context(self, obs, aux):
        return {
            "y_prev": None if aux["y_prev"] is None else aux["y_prev"][0].numpy(),
            "pi_prev": None if aux["pi_prev"] is None else aux["pi_prev"][0].numpy(),
            "dt": float(aux["dt"][0]),
        }

    def _advance_memory(self, obs, key, aux, probs):
        unpacked = unpack_state(self.layout, obs)
        if aux["y_next"] is None:
            return
        identities = _runtime_resource_identities(self.layout, obs)
        self._mirror[key[:2]] = {
            "y": aux["y_next"][0].detach().numpy(),
            "pi": probs.detach().numpy(),
            "mask": unpacked["cand_mask"].astype(bool) & unpacked["legal"].astype(bool),
            "identities": identities.copy(),
            "last_time": float(unpacked["meta"][2]),
        }

    def _online_policy_context(self, state):
        _u, cand, _identities, mem, matched, dt = _aligned_runtime_memory(
            self.layout, state, self._mirror)
        if mem is None or not matched:
            return None
        y = np.zeros(len(cand), dtype=np.float32)
        pi = np.zeros(len(cand), dtype=np.float32)
        for i, j in matched.items():
            y[i] = mem["y"][j]
            pi[i] = mem["pi"][j]
        kept = np.asarray([matched[i] for i in matched], dtype=int)
        current_indices = np.arange(len(cand))
        new_slots = cand & ~np.isin(current_indices, list(matched))
        if kept.size:
            y[new_slots] = float(np.mean(mem["y"][kept]))
        total = float(pi.sum())
        if total > 0:
            pi /= total
        elif cand.any():
            # A topology rematch with no retained ResourceKey starts a new
            # legal prior; it must not produce an all-zero policy vector.
            pi[cand] = 1.0 / float(cand.sum())
        return {
            "y_prev": y, "pi_prev": pi,
            "dt": float(dt) / max(1e-9, float(self.feature_config.time_scale_s)),
        }

    def _forward_train(self, state, return_full=False):
        context = self._online_policy_context(state)
        logits, value, _aux = self._forward(state, deterministic_context=context)
        return logits, value

    def _forward_train_transition(self, tr):
        context = dict(tr.context) if tr.context else None
        logits, value, _aux = self._forward(tr.state, deterministic_context=context)
        value = self._central_value(tr.team_state, value)
        return self._apply_behaviour_mix(logits, context), value

    def _training_returns(self):
        source_faithful_return = bool(self.cfg.get(
            "candidate_c1_source_faithful_returns",
            self.actor.config.source_faithful,
        ))
        if source_faithful_return:
            return self._c1_source_faithful_returns()
        self._last_return_stats = {"mode": "shared"}
        return super()._training_returns()

    def _c1_cohort_terminal_returns(self, gamma: float, dt_s: float,
                                    horizon_steps: int, stats: dict) -> dict[int, float]:
        """Apply C1's 10 ms discount and 400 ms bootstrap to full-cohort events."""

        horizon_s = float(horizon_steps) * dt_s
        tol_s = 1e-9
        terminals = sorted(self._cohort_terminal_rewards, key=lambda item: (
            item["at_s"], item["decision_id"], item["packet_id"]))
        timeline = [
            tr for tr in self.replay_transitions
            if tr.rollout_id == self.current_rollout_id
        ]
        timeline.sort(key=lambda tr: (
            tr.event_seq, tr.now, tr.decision_id or -1, tr.pid))
        returns: dict[int, float] = {}
        for index, tr in enumerate(self.replay_transitions):
            if tr.rollout_id != self.current_rollout_id:
                continue
            if tr.policy_action_index is None:
                continue
            start_s = float(tr.now)
            end_s = start_s + horizon_s
            episode_stop = next(
                (candidate for candidate in timeline
                 if start_s - tol_s <= float(candidate.now) <= end_s + tol_s
                 and (candidate.done or candidate.done_global)), None)
            reward_end_s = (
                min(end_s, float(episode_stop.now))
                if episode_stop is not None else end_s)
            running = 0.0
            for terminal in terminals:
                at_s = float(terminal["at_s"])
                if at_s < start_s - tol_s:
                    continue
                if at_s > reward_end_s + tol_s:
                    break
                if (abs(at_s - start_s) <= tol_s
                        and int(terminal["decision_id"]) < int(tr.decision_id or -1)):
                    continue
                steps = max(0, int(math.floor((at_s - start_s) / dt_s + 1e-9)))
                running += float(gamma) ** steps * float(terminal["reward"])
                stats["terminal_reward_count"] += 1

            if episode_stop is not None:
                stats[
                    "cohort_stop_no_bootstrap_count"
                    if episode_stop.done_global else
                    "terminal_no_bootstrap_count"] += 1
                returns[index] = running
                continue
            boundary = next(
                (candidate for candidate in timeline
                 if float(candidate.now) >= end_s - tol_s), None)
            if boundary is None:
                if timeline:
                    last = timeline[-1]
                    if last.done or last.done_global:
                        stats["terminal_no_bootstrap_count"] += 1
                        returns[index] = running
                        continue
                    value = self._central_value(
                        last.next_team_state, None, head=0)
                    steps = max(0, int(math.floor(
                        (float(last.now) - start_s) / dt_s + 1e-9)))
                    running += float(gamma) ** steps * float(value.item())
                    stats["bootstrap_value_fallback_count"] += 1
                else:
                    stats["horizon_state_missing_count"] += 1
            elif boundary.done_global:
                stats["cohort_stop_no_bootstrap_count"] += 1
            else:
                if abs(float(boundary.now) - end_s) > tol_s:
                    stats["late_boundary_fallback_count"] += 1
                    stats["reward_stream_exact_10ms"] = False
                value = self._central_value(
                    boundary.team_state, None, head=0)
                step = (float(boundary.now) - start_s) / dt_s
                running += float(gamma) ** step * float(value.item())
                stats["bootstrap_count"] += 1
            returns[index] = running
        if (stats["horizon_state_missing_count"]
                or stats["bootstrap_value_fallback_count"]):
            stats["reward_stream_exact_10ms"] = False
        return returns

    def _c1_source_faithful_returns(self):
        """The report's 10 ms, gamma=.99, 400 ms bootstrap return.

        The native kernel currently records event rewards and decision states,
        not a dense 10 ms team-reward stream.  This method applies the fixed
        time discount and 40-step horizon to the recorded events, uses the
        state at the first exact 400 ms boundary when available, and records
        every approximate fallback instead of presenting it as exact SF.
        """

        gamma = float(self.cfg.get("candidate_c1_gamma", 0.99))
        dt_s = float(self.cfg.get("candidate_c1_time_step_ms", 10.0)) / 1000.0
        horizon_steps = int(self.cfg.get("candidate_c1_horizon_steps", 40))
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("candidate_c1_gamma must be finite in [0,1]")
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("candidate_c1_time_step_ms must be finite and > 0")
        if horizon_steps < 1:
            raise ValueError("candidate_c1_horizon_steps must be >= 1")
        horizon_s = float(horizon_steps) * dt_s
        tol_s = 1e-9
        stats = {
            "mode": "c1_source_faithful_10ms_400ms",
            "time_step_s": dt_s,
            "gamma": gamma,
            "horizon_steps": horizon_steps,
            "horizon_s": horizon_s,
            "team_reward_fallback_count": 0,
            "terminal_reward_count": 0,
            "bootstrap_count": 0,
            "bootstrap_value_fallback_count": 0,
            "late_boundary_fallback_count": 0,
            "terminal_no_bootstrap_count": 0,
            "cohort_stop_no_bootstrap_count": 0,
            "horizon_state_missing_count": 0,
            "non_grid_discount_count": 0,
            "reward_stream_exact_10ms": bool(self._cohort_terminal_rewards),
            "residual": (
                None if self._cohort_terminal_rewards else
                "no authoritative cohort terminal stream; transition fallback"),
        }

        if self._cohort_terminal_rewards:
            returns = self._c1_cohort_terminal_returns(
                gamma, dt_s, horizon_steps, stats)
            stats["terminal_events"] = len(self._cohort_terminal_rewards)
            stats["terminal_reward_sum"] = math.fsum(
                float(item["reward"]) for item in self._cohort_terminal_rewards)
            stats["grouping"] = "global_event_order"
            self._last_return_stats = stats
            return returns

        groups = defaultdict(list)
        for index, tr in enumerate(self.replay_transitions):
            if tr.rollout_id != self.current_rollout_id:
                continue
            groups[(tr.rollout_id, tr.cohort_id or tr.pid)].append(index)

        def reward_at(tr):
            if tr.team_reward is None:
                stats["team_reward_fallback_count"] += 1
                return float(tr.reward)
            return float(tr.team_reward)

        def value_at(tr, *, use_next=False):
            team_state = tr.next_team_state if use_next else tr.team_state
            fallback = None
            with self.torch.no_grad():
                if team_state is not None:
                    value = self._central_value(team_state, fallback)
                elif tr.next_team_state is not None:
                    stats["bootstrap_value_fallback_count"] += 1
                    value = self._central_value(tr.next_team_state, fallback)
                else:
                    stats["bootstrap_value_fallback_count"] += 1
                    value = self._critic_value(tr.next_state)
            return float(value.item())

        returns = {}
        for indices in groups.values():
            indices.sort(key=lambda i: (
                self.replay_transitions[i].event_seq,
                self.replay_transitions[i].now,
                self.replay_transitions[i].decision_id or -1, i))
            segments: list[list[int]] = []
            segment: list[int] = []
            for index in indices:
                segment.append(index)
                if self.replay_transitions[index].done:
                    segments.append(segment)
                    segment = []
            if segment:
                segments.append(segment)

            for segment in segments:
                for position, index in enumerate(segment):
                    tr = self.replay_transitions[index]
                    start_s = float(tr.now)
                    end_s = start_s + horizon_s
                    running = 0.0
                    horizon_index = None
                    beyond_index = None
                    terminal_seen = False
                    terminal_global = False
                    for candidate_position in range(position, len(segment)):
                        candidate_index = segment[candidate_position]
                        candidate = self.replay_transitions[candidate_index]
                        at_s = float(candidate.now)
                        if at_s > end_s + tol_s:
                            beyond_index = candidate_index
                            break
                        if abs(at_s - end_s) <= tol_s:
                            horizon_index = candidate_index
                            break
                        step = (at_s - start_s) / dt_s
                        if abs(step - round(step)) > 1e-7:
                            stats["non_grid_discount_count"] += 1
                        running += float(gamma) ** step * reward_at(candidate)
                        if candidate.done or candidate.done_global:
                            terminal_seen = True
                            terminal_global = bool(candidate.done_global)
                            break

                    if terminal_seen:
                        key = (
                            "cohort_stop_no_bootstrap_count"
                            if terminal_global else "terminal_no_bootstrap_count"
                        )
                        stats[key] += 1
                        returns[index] = running
                        continue

                    if horizon_index is not None:
                        boundary = self.replay_transitions[horizon_index]
                        if boundary.done:
                            running += float(gamma) ** horizon_steps * reward_at(boundary)
                            stats["terminal_no_bootstrap_count"] += 1
                        elif boundary.done_global:
                            running += float(gamma) ** horizon_steps * reward_at(boundary)
                            stats["cohort_stop_no_bootstrap_count"] += 1
                        else:
                            running += (
                                float(gamma) ** horizon_steps
                                * value_at(boundary)
                            )
                            stats["bootstrap_count"] += 1
                        returns[index] = running
                        continue

                    if beyond_index is not None:
                        # The exact 400 ms state is absent.  Keep training
                        # finite by using the first later pre-decision state,
                        # but report this as a non-exact horizon fallback.
                        boundary = self.replay_transitions[beyond_index]
                        step = (float(boundary.now) - start_s) / dt_s
                        running += float(gamma) ** step * value_at(boundary)
                        stats["horizon_state_missing_count"] += 1
                        stats["bootstrap_count"] += 1
                        returns[index] = running
                        continue

                    last = self.replay_transitions[segment[-1]]
                    if not last.done and not last.done_global:
                        step = (float(last.now) - start_s) / dt_s
                        running += float(gamma) ** step * value_at(last, use_next=True)
                        stats["horizon_state_missing_count"] += 1
                        stats["bootstrap_count"] += 1
                    else:
                        stats["cohort_stop_no_bootstrap_count"] += 1
                    returns[index] = running

        self._last_return_stats = stats
        return returns

    def _update_auxiliary_loss(self, batch, returns):
        losses = []
        count_work = 0
        count_sat = 0
        count_ext = 0
        for tr in batch:
            label = self._label_for(tr)
            if not label or tr.policy_action_index is None:
                continue
            _logits, _value, aux = self._forward(
                tr.state,
                deterministic_context=(
                    dict(tr.context) if tr.context else None))
            idx = tr.policy_action_index
            if any(aux.get(name) is None for name in (
                    "w_casc", "psat_logit", "ext_pred")):
                continue
            shape = tuple(aux["w_casc"].shape)
            workload_target = self.torch.zeros(shape, dtype=self.torch.float32)
            saturation_target = self.torch.zeros(shape, dtype=self.torch.float32)
            externality_target = self.torch.zeros(shape, dtype=self.torch.float32)
            workload_mask = self.torch.zeros(shape, dtype=self.torch.bool)
            saturation_mask = self.torch.zeros(shape, dtype=self.torch.bool)
            externality_mask = self.torch.zeros(shape, dtype=self.torch.bool)
            # C1 labels describe exactly one native first-hop resource/query.
            # Padding and downstream slots never inherit the action label.
            explicit_masks = any(key in label for key in (
                "c1_workload_valid", "c1_saturation_valid",
                "c1_externality_valid"))
            if explicit_masks:
                workload_valid = bool(label.get("c1_workload_valid", False))
                saturation_valid = bool(label.get("c1_saturation_valid", False))
                externality_valid = bool(label.get("c1_externality_valid", False))
            else:
                # Preserve old evidence/variants.  The old schema had only a
                # replay-checked target dictionary and a combined c1_valid bit;
                # it never carried a native saturation target.
                workload_valid = bool(
                    label.get("native_checked", False)
                    or label.get("replay_checked", False))
                saturation_valid = False
                externality_valid = bool(label.get("c1_valid", False))
            if workload_valid:
                target_value = label.get(
                    "c1_workload_norm",
                    label.get("q_true_norm", label.get("workload_norm")),
                )
                if target_value is not None and math.isfinite(float(target_value)):
                    if float(target_value) <= self._c1_workload_upper_bound + 1e-7:
                        workload_target[0, idx, 0] = float(target_value)
                        workload_mask[0, idx, 0] = True
                    else:
                        self._c1_workload_range_excluded += 1
            if saturation_valid:
                target_value = label.get("c1_saturation")
                if target_value is not None and math.isfinite(float(target_value)):
                    saturation_target[0, idx, 0] = float(target_value)
                    saturation_mask[0, idx, 0] = True
            if externality_valid:
                target_value = label.get("c1_busy_externality")
                if target_value is not None and math.isfinite(float(target_value)):
                    externality_target[0, idx, 0] = float(target_value)
                    externality_mask[0, idx, 0] = True

            from ..routing_candidates.algorithms.pa_msc_dmd import (
                c1_resource_supervision_loss,
            )
            work_coef = float(self.cfg.get("candidate_c1_workload_coef", 1.0))
            ext_coef = float(self.cfg.get("candidate_externality_coef", 1.0))
            resource_loss = c1_resource_supervision_loss(
                aux["w_casc"], aux["psat_logit"], aux["ext_pred"],
                workload_target=workload_target,
                saturation_target=saturation_target,
                externality_target=externality_target,
                workload_valid_mask=workload_mask,
                saturation_valid_mask=saturation_mask,
                externality_valid_mask=externality_mask,
                workload_weight=work_coef,
                saturation_weight=0.5 * work_coef,
                externality_weight=ext_coef,
            )
            count_work += resource_loss.workload_valid_count
            count_sat += resource_loss.saturation_valid_count
            count_ext += resource_loss.externality_valid_count
            if resource_loss.valid_count:
                losses.append(resource_loss.total)
        if not losses:
            self._last_c1_supervision_stats = {
                "workload_valid_count": count_work,
                "saturation_valid_count": count_sat,
                "externality_valid_count": count_ext,
                "loss_terms": 0,
            }
            return None
        self.auxiliary_loss_terms += len(losses)
        self._last_c1_supervision_stats = {
            "workload_valid_count": count_work,
            "saturation_valid_count": count_sat,
            "externality_valid_count": count_ext,
            "loss_terms": len(losses),
        }
        return self.torch.stack(losses).mean()

    def diagnostics(self) -> dict:
        result = super().diagnostics()
        runtime = dict(self._c1_b2_runtime)
        pair_total = int(runtime.get("pair_total", 0))
        candidate_visits = int(runtime.get("candidate_visits", 0))
        runtime["offdiag_overlap_nonzero_rate"] = (
            runtime["overlap_nonzero_pairs"] / pair_total if pair_total else None)
        runtime["offdiag_structural_overlap_rate"] = (
            runtime["structural_overlap_pairs"] / pair_total if pair_total else None)
        runtime["cf_nonzero_rate"] = (
            runtime["cf_nonzero_candidates"] / candidate_visits
            if candidate_visits else None)
        runtime["rho_prior_valid_rate"] = (
            runtime["rho_prior_valid_slots"] / runtime["rho_prior_slots"]
            if runtime["rho_prior_slots"] else None)
        gradient = dict(self._c1_gradient_runtime)
        steps = int(gradient.get("steps", 0))
        gradient["b2_grad_norm_mean"] = (
            gradient["b2_grad_norm_sum"] / steps if steps else None)
        gradient["b2_grad_element_participation_rate"] = (
            gradient["b2_grad_elements_nonzero_sum"]
            / gradient["b2_grad_elements_total_sum"]
            if gradient["b2_grad_elements_total_sum"] else None)
        gradient["b2_cf_input_grad_norm_mean"] = (
            gradient["b2_cf_input_grad_norm_sum"] / steps if steps else None)
        gradient["b2_cf_input_grad_participation_rate"] = (
            gradient["b2_cf_input_grad_elements_nonzero_sum"]
            / gradient["b2_cf_input_grad_elements_total"]
            if gradient["b2_cf_input_grad_elements_total"] else None)
        gradient["nonzero_threshold"] = 1e-12
        result["c1_b2_runtime"] = runtime
        result["c1_gradient"] = gradient
        result["c1_workload"] = {
            "upper_bound": self._c1_workload_upper_bound,
            "range_excluded_labels": self._c1_workload_range_excluded,
            "source_faithful": self.actor.config.source_faithful,
        }
        return result


@register_agent("ipa_pmc_mirror", scope="shared")
class IPAPMCMirrorAgent(_BaseFourRoutingAgent):
    algorithm = "ipa_pmc_mirror"
    contract = CONTRACT_IPA_PMC_MIRROR

    def _build_actor(self):
        from ..routing_candidates.algorithms.ipa_pmc_mirror import (
            C2_FIXED_VARIANT, C2_SOURCE_FAITHFUL_VARIANT,
            C2ThreeTimescaleConfig, C2ThreeTimescaleController,
            IPAActorConfig, IPAPMCMirrorActor, SelfDispatchLedger,
        )
        implementation_variant = (
            C2_FIXED_VARIANT if self.variant in {"fix", "fixed", "c2_fix"}
            else C2_SOURCE_FAITHFUL_VARIANT)
        config = IPAActorConfig(
            use_overlap_attn=self.variant != "lite",
            detach_ipa_for_policy=True,
            use_sfm_ipa=True,
            mirror_enabled=self.variant != "no_mirror",
            implementation_variant=implementation_variant,
            source_faithful=implementation_variant == C2_SOURCE_FAITHFUL_VARIANT,
        )
        self.critic = self._build_critic(self.torch)
        self.critic_opt = self.torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self._c2_ledger = SelfDispatchLedger(window_s=0.05)
        self._c2_decision_obs: dict[int, np.ndarray] = {}
        self._c2_selected_index: dict[int, int] = {}
        self._c2_last_context: dict[str, Any] = {}
        initial_tau_ms = float(self.cfg.get("candidate_tau_tail_ms", 400.0))
        self._c2_three_timescale = C2ThreeTimescaleController(
            C2ThreeTimescaleConfig.from_mapping(
                self.cfg, initial_tau_ms=initial_tau_ms),
            initial_tau_ms=initial_tau_ms,
        )
        self._c2_advantage_alpha = float(
            self.cfg.get("candidate_c2_advantage_alpha", 0.0))
        if not math.isfinite(self._c2_advantage_alpha) or not (
                0.0 <= self._c2_advantage_alpha <= 1.0):
            raise ValueError("candidate_c2_advantage_alpha must be in [0,1]")
        self._last_c2_advantage_stats: dict[str, Any] = {}
        self._c2_ipa_last_event: dict[str, Any] = {}
        return IPAPMCMirrorActor(config)

    def _forward(self, state, *, deterministic_context=None):
        from ..routing_candidates.algorithms.ipa_pmc_mirror import MirrorDecisionContext
        unpacked = unpack_state(self.layout, state)
        legal = unpacked["legal"].astype(bool)
        cand = unpacked["cand_mask"].astype(bool) & legal
        if not cand.any():
            raise ValueError("IPA-PMC-Mirror has no legal candidate")
        context = dict(deterministic_context or {})
        destination = int(unpacked["meta"][1])  # hash is only a local cache key
        # The actual destination id is not part of the actor tensor.  The
        # ledger is therefore scoped by the observation's local destination
        # hash, which is stable for one decision stream.
        destination = int(unpacked["meta"][0]) * 0 + destination
        inflight = context.get("inflight_self")
        if inflight is None:
            inflight = self._c2_ledger.current(
                float(unpacked["meta"][2]), destination=destination)
        inflight_arr = np.asarray(unpacked["inflight_self"], dtype=np.float32).copy()
        ids = unpacked["candidate_direction_ids"]
        for i in np.flatnonzero(cand):
            direction = _direction_id_to_action(int(round(float(ids[i]))))
            if direction is None:
                continue
            inflight_arr[i, 1] = float(sum(
                value for resource_id, value in inflight.items()
                if str(resource_id).split(":")[3:4] == [direction]))
        inputs = {
            "raw_res_base": self.torch.from_numpy(unpacked["raw_res_base"]).unsqueeze(0),
            "inflight_self": self.torch.from_numpy(inflight_arr).unsqueeze(0),
            "link_prop_ms": self.torch.from_numpy(unpacked["link_prop_ms"]).unsqueeze(0),
            "link_maxq_ms": self.torch.from_numpy(unpacked["link_maxq_ms"]).unsqueeze(0),
            "link_tx_ms": self.torch.from_numpy(unpacked["link_tx_ms"]).unsqueeze(0),
            "ref_tx_ms": self.torch.from_numpy(unpacked["ref_tx_ms"]).unsqueeze(0),
            "earliest_eta_ms": self.torch.from_numpy(unpacked["earliest_eta_ms"]).unsqueeze(0),
            "cand_struct": self.torch.from_numpy(unpacked["cand_struct"]).unsqueeze(0),
            "pair_rel": self.torch.from_numpy(unpacked["pair_rel"]).unsqueeze(0),
            "cand_mask": self.torch.from_numpy(cand).unsqueeze(0),
            "pkt_age_ms": self.torch.from_numpy(unpacked["pkt_age_ms"]).unsqueeze(0),
            "rem_phys_ms": self.torch.from_numpy(unpacked["rem_phys_ms"]).unsqueeze(0),
        }
        lam_drop = 2.0
        if self._c2_three_timescale.config.dual_application == "lam_drop":
            lam_drop *= 1.0 + float(self._c2_three_timescale.state.dual_lambda)
        out = self.actor(
            **inputs,
            tau_tail_ms=float(self._c2_three_timescale.tau_tail_ms),
            lam_drop=lam_drop,
        )
        base = out.base_logits[0]
        execution = None
        y_prev_np = context.get("mirror_y_prev")
        if y_prev_np is not None and self.actor.config.mirror_enabled:
            same_np = np.asarray(context["mirror_same"], dtype=bool)
            ctx_m = MirrorDecisionContext(
                y_prev=self.torch.from_numpy(np.asarray(y_prev_np, dtype=np.float32)).unsqueeze(0),
                same=self.torch.from_numpy(same_np).unsqueeze(0).bool(),
                cand_mask=self.torch.from_numpy(cand).unsqueeze(0).bool(),
                eta_coeff=self.torch.tensor(float(context.get("mirror_eta_coeff", 0.0))),
            )
            execution = self.actor.reconstruct_mirror_execution(out, ctx_m)
            logits = execution.logits[0]
        else:
            logits = out.inst_logits[0]
        logits = logits.masked_fill(~self.torch.from_numpy(cand), -1e9)
        value = self._critic_value(state)
        aux = {
            "logits": logits, "base": base, "inst": out.inst_logits[0],
            "mirror_base": base if execution is None else execution.y_base[0],
            "y_prev": None if y_prev_np is None else self.torch.from_numpy(
                np.asarray(y_prev_np, dtype=np.float32)),
            "same": None if y_prev_np is None else self.torch.from_numpy(
                np.asarray(context["mirror_same"], dtype=bool)),
            "eta_coeff": float(context.get("mirror_eta_coeff", 0.0)),
            "eta_online": (
                0.0 if execution is None else float(execution.eta[0, 0].detach())),
            "inflight_self": {
                str(k): float(v) for k, v in inflight.items()},
            "ipa_preds": out.ipa_preds,
        }
        return logits, value, aux

    def _context(self, obs, aux):
        return {
            "mirror_y_prev": (
                None if aux["y_prev"] is None else aux["y_prev"].cpu().numpy()),
            "mirror_same": (
                None if aux["same"] is None else aux["same"].cpu().numpy()),
            "mirror_eta_coeff": float(aux["eta_coeff"]),
            "eta_coeff": float(aux["eta_coeff"]),
            "y_prev": None if aux["y_prev"] is None else aux["y_prev"].cpu().numpy(),
            "same": None if aux["same"] is None else aux["same"].cpu().numpy(),
            "eta": float(aux.get("eta_online", 0.0)),
            "inflight_self": dict(aux.get("inflight_self", {})),
        }

    def _advance_memory(self, obs, key, aux, probs):
        unpacked = unpack_state(self.layout, obs)
        if not self.actor.config.mirror_enabled:
            return
        y_now = aux["mirror_base"].detach().cpu().numpy()
        mask = unpacked["cand_mask"].astype(bool) & unpacked["legal"].astype(bool)
        identities = _runtime_resource_identities(self.layout, obs)
        self._mirror[key[:2]] = {
            "y": y_now, "mask": mask, "identities": identities.copy(),
            "last_time": float(unpacked["meta"][2]),
            "base": aux["base"].detach().cpu().numpy(),
        }

    def _online_policy_context(self, state):
        unpacked, cand, identities, mem, matched, dt = _aligned_runtime_memory(
            self.layout, state, self._mirror)
        if mem is None or not matched:
            return None
        # Use only m>=1 remote observations for the remote-AoI mean.
        remote = unpacked["raw_res_base"][:, 1:, :]
        remote_valid = remote[..., 9] > 0.5
        remote_aoi = remote[..., 4][remote_valid]
        mean_aoi_ms = (float(np.mean(remote_aoi)) * 1000.0
                       if remote_aoi.size else 0.0)
        remote_prop = np.asarray(unpacked["link_prop_ms"][:, 1:], dtype=np.float32)
        valid_prop = remote_prop[remote_valid]
        mean_two_hop_ms = (2.0 * float(np.mean(valid_prop))
                           if valid_prop.size else 0.0)
        mean_tr = max(20.0, mean_aoi_ms + mean_two_hop_ms)
        beta_eff = 1.0 + 9.0 * float(np.max(unpacked["cand_struct"][cand, 3]))
        eta_coeff = ((math.pi / 2.0) / (mean_tr * (1.0 + beta_eff))
                     * min(max(dt * 1000.0, 0.0), 50.0))
        same = np.zeros(len(cand), dtype=bool)
        y = np.zeros(len(cand), dtype=np.float32)
        for i, j in matched.items():
            same[i] = True
            y[i] = mem["y"][j]
        omega = float(self.torch.sigmoid(self.actor.logit_omega_mir.detach()))
        return {
            "mirror_y_prev": y, "mirror_same": same,
            "mirror_eta_coeff": float(eta_coeff),
            "eta_coeff": float(eta_coeff),
            "y_prev": y, "same": same,
            "eta": min(1.0, max(0.0, omega * eta_coeff)),
            "inflight_self": self._c2_ledger.current(
                float(unpacked["meta"][2]), destination=int(unpacked["meta"][1])),
        }

    def _policy_index_action(self, obs, index):
        self._selected_index = int(index)
        decision_id, _hop = _decision_meta(self.layout, obs)
        if decision_id >= 0:
            self._c2_decision_obs[int(decision_id)] = np.asarray(
                obs, dtype=np.float32).copy()
            self._c2_selected_index[int(decision_id)] = int(index)
        return super()._policy_index_action(obs, index)

    def commit_decision(self, decision_id: int, *, attempt_id: str,
                        now_s: float, committed: bool = True) -> bool:
        if not committed:
            return False
        state = self._c2_decision_obs.pop(int(decision_id), None)
        selected = self._c2_selected_index.pop(int(decision_id), None)
        if state is None:
            return False
        u = unpack_state(self.layout, state)
        idx = None
        for i in range(len(u["cand_mask"])):
            if u["cand_mask"][i] and u["legal"][i]:
                idx = i
                break
        # The selected action is recorded by the context, not recoverable from
        # the state alone when the base choose path has already returned.
        if selected is None:
            return False
        direction = _direction_id_to_action(
            int(round(float(u["candidate_direction_ids"][selected]))))
        if direction is None:
            return False
        bits = int(round(float(u["cand_struct"][selected, 5])
                         * self.feature_config.bits_ref))
        identity_start = 4 + selected * 3
        resource_id = (
            f"isl:{int(u['meta'][0])}:{int(round(float(u['meta'][identity_start + 1])))}:"
            f"{direction}:g{int(round(float(u['meta'][identity_start + 2])))}")
        self._c2_ledger.record_commit(
            resource_id, bits, float(now_s),
            destination=int(u["meta"][1]), attempt_id=attempt_id)
        super().commit_decision(
            decision_id, attempt_id=attempt_id, now_s=now_s,
            committed=committed)
        return True
    def _online_deployment_scalars(self) -> dict[str, Any]:
        return self._c2_three_timescale.deployment_scalars()

    def _load_online_deployment_scalars(self, value) -> None:
        self._c2_three_timescale.load_deployment_scalars(value)

    def _ppo_epochs(self) -> int:
        return int(self._c2_three_timescale.config.ppo_epochs)

    def finish_round(self, observed_cost_rate=None, *, rollout_costs_ms=None,
                     complete_cohort: bool = False):
        """Run mid-scale PPO first, then advance next-rollout scales.

        The tail scalar is part of the online policy forward.  Updating it
        before PPO would make the reconstructed behaviour policy differ from
        the policy that generated the current rollout and destroy the required
        first-iteration ratio of one.  The controller therefore advances only
        after the mid-scale actor/critic update.
        """
        if self.mode != "train" or self._round_finished:
            return super().finish_round(observed_cost_rate)
        result = super().finish_round(observed_cost_rate)
        self._c2_decision_obs.clear()
        self._c2_selected_index.clear()
        self._c2_three_timescale.observe_rollout(
            rollout_costs_ms=rollout_costs_ms,
            failure_rate=(None if observed_cost_rate is None
                          else float(observed_cost_rate)),
            complete_cohort=bool(complete_cohort),
        )
        return result

    def diagnostics(self) -> dict:
        result = super().diagnostics()
        three = self._c2_three_timescale.snapshot()
        three["implementation_variant"] = self.actor.config.implementation_variant
        three["algorithm_variant"] = self.variant
        result["c2_three_timescale"] = three
        result["c2_ipa_last_event"] = dict(self._c2_ipa_last_event)
        return result

    def _extra_resume_state(self) -> dict[str, Any]:
        from dataclasses import asdict
        return {
            "c2_ledger_events": dict(self._c2_ledger._events),
            "c2_three_timescale": self._c2_three_timescale.state_dict(),
            "c2_three_timescale_config": asdict(
                self._c2_three_timescale.config),
        }

    def _restore_extra_resume_state(self, value) -> None:
        from dataclasses import asdict
        if value and "c2_ledger_events" in value:
            self._c2_ledger._events = dict(value["c2_ledger_events"])
        expected_config = asdict(self._c2_three_timescale.config)
        saved_config = (value or {}).get("c2_three_timescale_config")
        if saved_config is not None and saved_config != expected_config:
            raise LearningUnavailable(
                "C2 three-timescale config differs from resume identity")
        if value and "c2_three_timescale" in value:
            self._c2_three_timescale.load_state_dict(
                value.get("c2_three_timescale"))

    def _forward_train(self, state, return_full=False):
        context = self._online_policy_context(state)
        logits, value, _aux = self._forward(state, deterministic_context=context)
        return logits, value

    def _forward_train_transition(self, tr):
        context = dict(tr.context) if tr.context else None
        logits, value, _aux = self._forward(tr.state, deterministic_context=context)
        value = self._central_value(tr.team_state, value)
        return self._apply_behaviour_mix(logits, context), value

    def _compose_ppo_advantages(
        self, *, rows, team_returns, team_values, local_returns, local_values,
    ):
        alpha = float(self._c2_advantage_alpha)
        team_advantage = team_returns - team_values
        local_advantage = local_returns - local_values
        mixed = (1.0 - alpha) * team_advantage + alpha * local_advantage
        self._last_c2_advantage_stats = {
            "alpha": alpha,
            "team_mean": float(team_advantage.mean().detach()),
            "local_packet_mean": float(local_advantage.mean().detach()),
            "mixed_mean": float(mixed.mean().detach()),
            "local_advantage_semantics": "generic_packet_reward_ablation_only",
            "mode": (
                "team_only" if alpha == 0.0 else
                "local_packet_only" if alpha == 1.0 else "mixed_ablation"),
        }
        return mixed

    def _update_auxiliary_loss(self, batch, returns):
        from ..routing_candidates.algorithms.ipa_pmc_mirror import ipa_shadow_loss
        losses = []
        for tr in batch:
            label = self._label_for(tr)
            if not label or tr.policy_action_index is None:
                continue
            _logits, _value, aux = self._forward(
                tr.state,
                deterministic_context=(
                    dict(tr.context) if tr.context else None))
            preds = aux.get("ipa_preds") or {}
            q = preds.get("q_hat")
            if q is None:
                continue
            idx = tr.policy_action_index
            shape = q.shape
            q_target = self.torch.zeros(shape, dtype=q.dtype)
            bp_target = self.torch.zeros(shape, dtype=q.dtype)
            tail_target = self.torch.zeros(shape, dtype=q.dtype)
            ovf_target = self.torch.zeros(shape, dtype=q.dtype)
            q_valid = self.torch.zeros(shape, dtype=self.torch.bool)
            bp_valid = self.torch.zeros(shape, dtype=self.torch.bool)
            tail_valid = self.torch.zeros(shape, dtype=self.torch.bool)
            ovf_valid = self.torch.zeros(shape, dtype=self.torch.bool)
            # Only the first resource of the concrete selected candidate is
            # certified by the first-hop local label.  All other resource and
            # padding slots remain masked.
            q_target[0, idx, 0] = float(label.get("q_true_norm", label["workload_norm"]))
            q_valid[0, idx, 0] = True
            mode = self._c2_three_timescale.config.ipa_mode
            label_mode = str(label.get("ipa_mode", mode))
            mode_mismatch = label_mode != mode and mode != "auto"
            checked = bool(label.get("ipa_checked", False))
            proxy = bool(label.get("ipa_proxy_valid", False))
            use_checked = (not mode_mismatch and checked
                           and mode in {"checked_only", "auto"})
            use_proxy = (not mode_mismatch and proxy
                         and mode in {"whole_packet_proxy", "auto"})
            use_ipa = use_checked or use_proxy
            source = "checked_fluid" if use_checked else (
                "whole_packet_proxy" if use_proxy else "unavailable")
            if mode_mismatch:
                source = "MODE_MISMATCH"
            if use_ipa:
                bp = label.get("n_bp")
                nt = label.get("n_tail")
                ov = label.get("p_ovf")
                masks = label.get("ipa_masks") or {}
                if bp is not None:
                    bp_target[0, idx, 0] = float(bp)
                    bp_valid[0, idx, 0] = bool(masks.get("n_bp", True))
                if nt is not None:
                    tail_target[0, idx, 0] = float(nt)
                    tail_valid[0, idx, 0] = bool(masks.get("n_tail", True))
                if ov is not None:
                    ovf_target[0, idx, 0] = float(ov)
                    ovf_valid[0, idx, 0] = bool(masks.get("p_ovf", True))
            self._c2_ipa_last_event = {
                "decision_id": tr.decision_id,
                "ipa_mode": mode,
                "label_mode": label_mode,
                "mode_mismatch": mode_mismatch,
                "label_checked": checked,
                "label_proxy_valid": proxy,
                "selected_source": source,
                "n_bp": label.get("n_bp"),
                "n_tail": label.get("n_tail"),
                "p_ovf": label.get("p_ovf"),
            }
            loss, metrics = ipa_shadow_loss(
                preds, q_target=q_target, n_bp_target=bp_target,
                n_tail_target=tail_target, overflow_target=ovf_target,
                q_valid=q_valid, bp_valid=bp_valid,
                tail_valid=tail_valid, overflow_valid=ovf_valid)
            losses.append(loss)
            self.auxiliary_loss_terms += int(
                metrics["q_valid_count"] + metrics["bp_valid_count"]
                + metrics["tail_valid_count"] + metrics["overflow_valid_count"])
        if not losses:
            return None
        return self.torch.stack(losses).mean()

@register_agent("pa_msc_pair", scope="shared")
class PAMSCPairAgent(_BaseFourRoutingAgent):
    algorithm = "pa_msc_pair"
    contract = CONTRACT_PA_MSC_PAIR

    def _build_actor(self):
        from ..routing_candidates.algorithms.pa_msc_pair import (
            PAMSCPairActor, PairActorConfig, PairCommitmentLedger,
            PairSlowFastControl, load_predictor_warmstart_file,
        )
        self.candidate_pair_phase = str(
            self.cfg.get("candidate_pair_phase", "standard"))
        if self.candidate_pair_phase not in {"standard", "predictor_warmstart"}:
            raise ValueError(
                f"unsupported candidate_pair_phase {self.candidate_pair_phase!r}")
        self.predictor_update_steps = 0
        self.total_predictor_update_steps = 0
        self.loaded_predictor_warmstart = None
        self.last_predictor_export = None
        upgraded = self.variant in {"upgrade", "full"}
        config = PairActorConfig(
            upgrade_recursive_eta=upgraded,
            upgrade_background_tail=upgraded,
            optional_ledger=upgraded,
            slow_fast_control=upgraded,
            tau_tail_s=float(self.cfg.get("candidate_tau_tail_ms", 400.0)) / 1000.0,
        )
        self.critic = self._build_critic(self.torch)
        self.critic_opt = self.torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self._pair_commit_ledger = PairCommitmentLedger(window_s=0.05)
        self._pair_slow_fast = PairSlowFastControl(tau_slow_s=0.05)
        self._pair_decision_obs: dict[int, np.ndarray] = {}
        self._pair_selected_index: dict[int, int] = {}
        self._pair_last_context: dict[str, Any] = {}
        self._selected_index: int | None = None
        actor = PAMSCPairActor(config)
        predictor_path = self.cfg.get("candidate_pair_predictor_path")
        predictor_sha = self.cfg.get("candidate_pair_predictor_sha256")
        if (predictor_path is None) != (predictor_sha is None):
            raise LearningUnavailable(
                "C3 predictor warmstart requires both path and SHA-256")
        if predictor_path is not None:
            try:
                self.loaded_predictor_warmstart = load_predictor_warmstart_file(
                    predictor_path, actor.predictor,
                    expected_file_sha256=str(predictor_sha),
                    expected_feature_identity=self.feature_config.identity())
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                raise LearningUnavailable(
                    f"C3 predictor warmstart rejected: {exc}") from exc
        return actor

    def _pair_policy_context(self, state, *, deterministic_context=None):
        upgraded = self.variant in {"upgrade", "full"}
        if not upgraded:
            return {}
        if deterministic_context and "pair_policy_context" in deterministic_context:
            return dict(deterministic_context["pair_policy_context"])
        u = unpack_state(self.layout, state)
        sat, dst, now, _pid = _meta(self.layout, state)
        cand = u["cand_mask"].astype(bool) & u["legal"].astype(bool)
        ids = u["candidate_direction_ids"]
        identities = _runtime_resource_identities(self.layout, state)
        adjustment = np.zeros(len(cand), dtype=np.float32)
        for i in np.flatnonzero(cand):
            direction = _direction_id_to_action(int(round(float(ids[i]))))
            if direction is None:
                continue
            from ..routing_candidates.contracts import ResourceKey
            resource = ResourceKey(
                src_sat=int(sat), direction=direction,
                peer_sat=int(round(float(identities[i, 2]))),
                generation=int(round(float(identities[i, 3]))))
            capacity = max(
                1.0, float(u["x"][i, 0, 0, 14]) * self.feature_config.buffer_ref_bits)
            adjustment[i] = (
                self._pair_commit_ledger.recent_bits(resource, now) / capacity)
        return {"ledger_adjustment": adjustment}

    def _apply_pair_context(self, logits, cand, context):
        if not context:
            return logits
        adjusted_logits = logits.clone()
        adjustment = context.get("ledger_adjustment")
        if adjustment is not None:
            adjustment = self.torch.from_numpy(
                np.asarray(adjustment, dtype=np.float32)).to(logits.device)
            adjusted_logits = adjusted_logits - 0.1 * adjustment
        mask = self.torch.from_numpy(cand).to(logits.device)
        return adjusted_logits.masked_fill(~mask, -1e9)

    def epsilon(self, now: float) -> float:
        if getattr(self, "candidate_pair_phase", "standard") == "predictor_warmstart":
            value = float(self.cfg.get(
                "candidate_pair_warmstart_epsilon", 0.0))
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    "candidate_pair_warmstart_epsilon must be in [0,1]")
            return value
        return super().epsilon(now)

    def _select_policy_index(self, probs, legal_indices, epsilon: float) -> int:
        if self.candidate_pair_phase != "predictor_warmstart":
            return super()._select_policy_index(
                probs, legal_indices, epsilon)
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.choice([int(value) for value in legal_indices]))
        return int(legal_indices[int(self.torch.argmax(
            probs[legal_indices]).item())])

    def _behaviour_distribution(self, probs, legal_indices, epsilon: float):
        if self.candidate_pair_phase != "predictor_warmstart":
            return super()._behaviour_distribution(
                probs, legal_indices, epsilon)
        distribution = self.torch.zeros_like(probs)
        greedy = int(legal_indices[int(self.torch.argmax(
            probs[legal_indices]).item())])
        distribution[greedy] = 1.0 - epsilon
        distribution[legal_indices] += epsilon / len(legal_indices)
        return distribution

    def _pair_resource_keys(self, unpacked, cand):
        from ..routing_candidates.contracts import ResourceKey
        sat = int(unpacked["meta"][0])
        ids = unpacked["candidate_direction_ids"]
        identities = _runtime_resource_identities_from_unpacked(unpacked)
        resources = []
        for i in range(len(cand)):
            if not bool(cand[i]):
                resources.append(ResourceKey(
                    src_sat=sat + 1_000_000 + i,
                    direction="N", peer_sat=0, generation=0))
                continue
            direction = _direction_id_to_action(
                int(round(float(ids[i]))))
            if direction is None:
                raise ValueError("legal C3 candidate has no direction identity")
            resources.append(ResourceKey(
                src_sat=sat, direction=direction,
                peer_sat=int(round(float(identities[i, 2]))),
                generation=int(round(float(identities[i, 3])))))
        return tuple(resources)

    def _forward(self, state, *, deterministic_context=None):
        unpacked = unpack_state(self.layout, state)
        legal = unpacked["legal"].astype(bool)
        cand = unpacked["cand_mask"].astype(bool) & legal
        if not cand.any():
            raise ValueError("PA-MSC-Pair has no legal candidate")
        if self.candidate_pair_phase == "predictor_warmstart":
            fallback = self.torch.from_numpy(
                unpacked["fallback_cost"]).to(dtype=self.torch.float32)
            cand_tensor = self.torch.from_numpy(cand)
            logits = (-fallback).masked_fill(~cand_tensor, -1e9)
            value = self.torch.zeros((), dtype=logits.dtype)
            context = {}
            return logits, value, {
                "logits": logits,
                "probs": self.torch.softmax(logits, dim=-1),
                "pair_policy_context": context,
                "predictor_warmstart_phase": True,
            }
        out = self.actor(
            self.torch.from_numpy(unpacked["x"]).unsqueeze(0),
            self.torch.from_numpy(unpacked["ctx"]).unsqueeze(0),
            self.torch.from_numpy(unpacked["resource_mask"]).to(self.torch.bool).unsqueeze(0),
            self.torch.from_numpy(unpacked["scenario_mask"]).to(self.torch.bool).unsqueeze(0),
            self.torch.from_numpy(cand).unsqueeze(0),
            self.torch.from_numpy(unpacked["suffix"]).unsqueeze(0),
            self.torch.from_numpy(unpacked["fallback_cost"]).unsqueeze(0),
        )
        context = self._pair_policy_context(
            state, deterministic_context=deterministic_context)
        if deterministic_context is None:
            self._pair_last_context = context
        # The upgrade slow/fast path caches only the slow base.  During PPO
        # reconstruction use the stored base and the current instantaneous
        # actor output; do not mutate the online slow state inside an update.
        base = out.base_logits[0]
        instant = out.instant_logits[0]
        if self.actor.config.slow_fast_control:
            stored_context = (
                deterministic_context.get(
                    "pair_policy_context", deterministic_context)
                if deterministic_context is not None else {})
            stored_slow = (
                None if deterministic_context is None
                else stored_context.get("pair_slow_base"))
            if stored_slow is not None:
                slow_base = self.torch.from_numpy(stored_slow).to(base.device)
                stored_resources = stored_context.get("pair_slow_resources")
                if stored_resources is None:
                    raise ValueError("C3 PPO context lacks slow resource identities")
                current_resources = self._pair_resource_keys(unpacked, cand)
                current_ids = tuple(
                    (int(resource.src_sat), str(resource.direction),
                     int(resource.peer_sat), int(resource.generation))
                    for resource in current_resources)
                if tuple(tuple(item) for item in stored_resources) != current_ids:
                    raise ValueError("C3 PPO slow resource identities changed")
                stored_mask = stored_context.get("pair_slow_mask")
                if stored_mask is not None and not np.array_equal(
                        np.asarray(stored_mask, dtype=bool), np.asarray(cand, dtype=bool)):
                    raise ValueError("C3 PPO slow candidate mask changed")
                logits = slow_base + (instant - base)
            else:
                sat, dst, now, _pid = _meta(self.layout, state)
                cm = self.torch.from_numpy(cand)
                resources = self._pair_resource_keys(unpacked, cand)
                slow_result = self._pair_slow_fast.update(
                    (int(sat), int(dst)), resources, base, instant, float(now), cm)
                logits = slow_result.logits
                context["pair_slow_base"] = slow_result.slow_base.detach().cpu().numpy()
                context["pair_slow_eta"] = float(slow_result.eta.detach().cpu())
                context["pair_slow_resources"] = tuple(
                    (int(resource.src_sat), str(resource.direction),
                     int(resource.peer_sat), int(resource.generation))
                    for resource in resources)
                context["pair_slow_mask"] = np.asarray(cand, dtype=bool).copy()
        else:
            logits = out.logits[0]
        logits = self._apply_pair_context(logits, cand, context)
        value = self._critic_value(state)
        return logits, value, {
            "logits": logits, "probs": self.torch.softmax(logits, dim=-1),
            "pair_slow_base": context.get("pair_slow_base"),
            "pair_slow_eta": context.get("pair_slow_eta"),
            "pair_slow_resources": context.get("pair_slow_resources"),
            "pair_slow_mask": context.get("pair_slow_mask"),
            "pair_policy_context": context,
        }

    def _forward_train(self, state, return_full=False):
        logits, value, _aux = self._forward(state)
        return logits, value

    def _forward_train_transition(self, tr):
        context = dict(tr.context) if tr.context else None
        logits, value, _aux = self._forward(
            tr.state, deterministic_context=context)
        # C3 uses the same training-only centralized value path as C1/C2.
        # Its local critic remains available for the predecision fallback,
        # but the PPO baseline is the team state when the kernel supplied it.
        value = self._central_value(tr.team_state, value)
        return self._apply_behaviour_mix(logits, context), value

    def _context(self, obs, aux):
        context = dict(aux.get("pair_policy_context") or self._pair_last_context)
        if aux.get("pair_slow_base") is not None:
            context["pair_slow_base"] = np.asarray(
                aux["pair_slow_base"], dtype=np.float32)
        if aux.get("pair_slow_eta") is not None:
            context["pair_slow_eta"] = float(aux["pair_slow_eta"])
        if aux.get("pair_slow_resources") is not None:
            context["pair_slow_resources"] = tuple(
                tuple(item) for item in aux["pair_slow_resources"])
        if aux.get("pair_slow_mask") is not None:
            context["pair_slow_mask"] = np.asarray(
                aux["pair_slow_mask"], dtype=bool)
        return {"pair_policy_context": context}

    def _policy_index_action(self, obs, index):
        self._selected_index = int(index)
        decision_id, _hop = _decision_meta(self.layout, obs)
        if decision_id >= 0:
            self._pair_decision_obs[int(decision_id)] = np.asarray(
                obs, dtype=np.float32).copy()
            self._pair_selected_index[int(decision_id)] = int(index)
        return super()._policy_index_action(obs, index)

    def _advance_memory(self, obs, key, aux, probs):
        # Ledger state is updated by commit_decision(), after the native
        # enqueue succeeds.  Sampling alone is not a commitment.
        return None

    def commit_decision(self, decision_id: int, *, attempt_id: str,
                        now_s: float, committed: bool = True) -> bool:
        if not committed or self.variant not in {"upgrade", "full"}:
            return False
        state = self._pair_decision_obs.pop(int(decision_id), None)
        idx = self._pair_selected_index.pop(int(decision_id), None)
        if state is None or idx is None:
            return False
        u = unpack_state(self.layout, state)
        direction = _direction_id_to_action(
            int(round(float(u["candidate_direction_ids"][idx]))))
        if direction is None:
            return False
        sat, _dst, _now, _pid = _meta(self.layout, state)
        identities = _runtime_resource_identities(self.layout, state)
        from ..routing_candidates.contracts import ResourceKey
        resource = ResourceKey(
            src_sat=int(sat), direction=direction,
            peer_sat=int(round(float(identities[idx, 2]))),
            generation=int(round(float(identities[idx, 3]))))
        bits = int(round(float(u["ctx"][idx, 0]) * self.feature_config.bits_ref))
        self._pair_commit_ledger.record_commit(
            attempt_id=attempt_id, packet_id=int(_pid), resource=resource,
            bits=bits, now_s=float(now_s))
        super().commit_decision(
            decision_id, attempt_id=attempt_id, now_s=now_s,
            committed=committed)
        return True

    def _resume_runtime_state(self) -> dict[str, Any]:
        return super()._resume_runtime_state()

    def _restore_runtime_state(self, value):
        super()._restore_runtime_state(value)

    def _extra_resume_state(self) -> dict[str, Any]:
        return {
            "pair_commit_records": dict(self._pair_commit_ledger._records),
            "pair_attempt_ids": set(self._pair_commit_ledger._attempt_ids),
            "pair_slow_state": dict(self._pair_slow_fast._slow),
            "pair_slow_times": dict(self._pair_slow_fast._last_time),
            "predictor_update_steps": int(self.predictor_update_steps),
            "total_predictor_update_steps": int(
                self.total_predictor_update_steps),
            "loaded_predictor_warmstart": self.loaded_predictor_warmstart,
            "last_predictor_export": self.last_predictor_export,
        }

    def export_predictor_warmstart(
        self, *, source_checkpoint_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Parent scheduler interface for predictor-only checkpoint transfer."""

        from ..routing_candidates.algorithms.pa_msc_pair import (
            predictor_warmstart_payload,
        )
        return predictor_warmstart_payload(
            self.actor.predictor,
            feature_identity=self.feature_config.identity(),
            source_checkpoint_sha256=source_checkpoint_sha256,
            source_variant=self.variant,
        )

    def import_predictor_warmstart(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Restore authorized predictor weights without transferring actor state."""

        from ..routing_candidates.algorithms.pa_msc_pair import (
            load_predictor_warmstart_payload,
        )
        return load_predictor_warmstart_payload(
            self.actor.predictor,
            payload,
            expected_feature_identity=self.feature_config.identity(),
        )

    def export_predictor_checkpoint(
        self,
        path: str | Path,
        *,
        source_checkpoint_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Write a predictor-only artifact with exact file and state hashes."""

        from ..routing_candidates.algorithms.pa_msc_pair import (
            save_predictor_warmstart_file,
        )
        diagnostic = save_predictor_warmstart_file(
            path,
            self.actor.predictor,
            feature_identity=self.feature_config.identity(),
            source_checkpoint_sha256=source_checkpoint_sha256,
            source_variant=self.variant,
        )
        self.last_predictor_export = dict(diagnostic)
        return diagnostic

    def finish_round(self, observed_cost_rate: float | None = None):
        if self.candidate_pair_phase != "predictor_warmstart":
            result = super().finish_round(observed_cost_rate)
            self._pair_decision_obs.clear()
            self._pair_selected_index.clear()
            return result
        if self.mode == "eval" or self._round_finished:
            self._pair_decision_obs.clear()
            self._pair_selected_index.clear()
            return self.last_loss
        self._round_finished = True
        rows = [
            tr for tr in self.replay_transitions
            if tr.rollout_id == self.current_rollout_id
            and tr.policy_action_index is not None]
        predictor_loss = (
            self._update_auxiliary_loss(rows, None) if rows else None)
        if self.predictor_opt is None or predictor_loss is None:
            raise LearningUnavailable(
                "C3 predictor_warmstart collected no usable predictor labels")
        self.predictor_opt.zero_grad()
        predictor_loss.backward()
        if self.clip_norm is not None:
            self.torch.nn.utils.clip_grad_norm_(
                list(self.actor.predictor.parameters()), float(self.clip_norm))
        self.predictor_opt.step()
        self.predictor_update_steps += 1
        self.total_predictor_update_steps += 1
        self.last_loss = float(predictor_loss.detach())
        self.last_loss_components = {"predictor": self.last_loss}
        export_path = self.cfg.get("candidate_pair_predictor_export_path")
        if export_path is not None:
            self.export_predictor_checkpoint(
                str(export_path),
                source_checkpoint_sha256=self.cfg.get(
                    "candidate_pair_predictor_source_sha256"))
        self._pair_decision_obs.clear()
        self._pair_selected_index.clear()
        return self.last_loss

    def diagnostics(self) -> dict:
        diagnostic = super().diagnostics()
        diagnostic.update({
            "candidate_pair_phase": self.candidate_pair_phase,
            "predictor_update_steps": int(self.predictor_update_steps),
            "total_predictor_update_steps": int(
                self.total_predictor_update_steps),
            "loaded_predictor_warmstart": self.loaded_predictor_warmstart,
            "last_predictor_export": self.last_predictor_export,
        })
        return diagnostic

    def _restore_extra_resume_state(self, value) -> None:
        if not value:
            return
        self._pair_commit_ledger._records = dict(
            value.get("pair_commit_records") or {})
        self._pair_commit_ledger._attempt_ids = set(
            value.get("pair_attempt_ids") or ())
        self._pair_slow_fast._slow = dict(value.get("pair_slow_state") or {})
        self._pair_slow_fast._last_time = dict(
            value.get("pair_slow_times") or {})
        self.predictor_update_steps = int(
            value.get("predictor_update_steps", 0))
        self.total_predictor_update_steps = int(
            value.get("total_predictor_update_steps", 0))
        self.loaded_predictor_warmstart = value.get(
            "loaded_predictor_warmstart")
        self.last_predictor_export = value.get("last_predictor_export")

    def _update_auxiliary_loss(self, batch, returns):
        from ..routing_candidates.algorithms.pa_msc_pair import probe_supervised_loss
        losses = []
        for tr in batch:
            label = self._label_for(tr)
            if not label or tr.policy_action_index is None:
                continue
            if not label.get("replay_checked", False):
                continue
            # ``resource_scope`` already binds the label to the first resource
            # of this concrete decision.  Packet hop zero is not implied: later
            # native decisions also expose a legal first-hop query.
            if label.get("resource_scope") != "first_hop_link":
                continue
            if tr.decision_at is not None and abs(
                    float(label.get("query_at_s", -1.0))
                    - float(tr.decision_at)) > 1e-9:
                continue
            u = unpack_state(self.layout, tr.state)
            x = self.torch.from_numpy(u["x"]).unsqueeze(0)
            pred = self.actor.predictor(x)
            idx = tr.policy_action_index
            # The replay label is for one concrete first-hop resource at one
            # concrete query time.  Never broadcast it across the two scenario
            # horizons or the three downstream resource slots.
            valid = self.torch.zeros((1, 4, 2, 3), dtype=self.torch.bool)
            resource_valid = bool(
                u["resource_mask"][idx, 0, 0]
                and u["scenario_mask"][idx, 0]
                and u["cand_mask"][idx]
                and u["legal"][idx]
                and abs(float(u["x"][idx, 0, 0, 10])) <= 1e-6)
            if not resource_valid:
                continue
            valid[0, idx, 0, 0] = True
            y = self.torch.zeros((1, 4, 2, 3, 6), dtype=self.torch.float32)
            target = self.torch.tensor([
                float(label["self_time_s"]) / 0.1,
                float(label["failure"]),
                float(label["delta_data_residence_s"]) / 0.1,
                float(label["delta_control_residence_s"]) / 0.1,
                float(label["delta_data_rejected"]),
                float(label["delta_control_rejected"]),
            ], dtype=self.torch.float32)
            y[0, idx, 0, 0, :] = target
            workload_value = label.get(
                "q_true_norm", label.get("workload_norm"))
            workload_y = self.torch.zeros(
                (1, 4, 2, 3), dtype=self.torch.float32)
            workload_valid = self.torch.zeros(
                (1, 4, 2, 3), dtype=self.torch.bool)
            if workload_value is not None and math.isfinite(float(workload_value)):
                workload_y[0, idx, 0, 0] = float(workload_value)
                workload_valid[0, idx, 0, 0] = True
            tail_y = self.torch.zeros((1, 4, 2, 3), dtype=self.torch.float32)
            tail_valid = self.torch.zeros((1, 4, 2, 3), dtype=self.torch.bool)
            if label.get("tail_valid", False) and label.get(
                    "tail_finite_difference_s") is not None:
                tail_y[0, idx, 0, 0] = float(label["tail_finite_difference_s"])
                tail_valid[0, idx, 0, 0] = True
                self.actor.mark_background_tail_ready()
            losses.append(probe_supervised_loss(
                pred, y, valid, workload_y=workload_y,
                workload_valid=workload_valid,
                tail_y=tail_y, tail_valid=tail_valid))
        if not losses:
            return None
        self.auxiliary_loss_terms += len(losses)
        return self.torch.stack(losses).mean()


@register_agent("aether_rl", scope="shared")
class AETHERAgent(_BaseFourRoutingAgent):
    algorithm = "aether_rl"
    contract = CONTRACT_AETHER

    def _build_actor(self):
        from ..routing_candidates.algorithms import aether_rl
        cfg = aether_rl.AETHERConfig(
            hidden_dim=96, latent_tokens=16, max_tokens=32, n_heads=2,
            gate_threshold=float(self.cfg.get("candidate_gate_threshold", 0.5)),
            rho_uncertainty=0.5,
            externality_coef=float(self.cfg.get("candidate_externality_coef", 1.0)),
            gate_enabled=self.variant != "no_gate",
            gate_mode=str(self.cfg.get(
                "candidate_gate_mode", "learned" if self.variant != "no_gate" else "off")),
            control_mode=str(self.cfg.get("candidate_control_mode", "gated")),
            shared_state=bool(self.cfg.get("candidate_shared_state", False)),
            lambda_e=float(self.cfg.get("candidate_lambda_e", 1.0)),
            uncertainty_enabled=bool(self.cfg.get("candidate_uncertainty", True)),
            externality_enabled=bool(self.cfg.get("candidate_externality", True)),
            temperature=1.0,
        )
        self.central_critic = aether_rl.AETHERCentralCritic(
            state_dim=48, hidden_dim=128, action_context_dim=8)
        self.target_central_critic = aether_rl.AETHERCentralCritic(
            state_dim=48, hidden_dim=128, action_context_dim=8)
        self.target_central_critic.load_state_dict(
            self.central_critic.state_dict())
        self.target_central_critic.eval()
        self.critic = self.central_critic
        self.critic_opt = self.torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self._aether_mod = aether_rl
        actor = aether_rl.AETHERActor(cfg)
        self.target_actor = aether_rl.AETHERActor(cfg)
        self.target_actor.load_state_dict(actor.state_dict())
        self.target_actor.eval()
        return actor

    def _ensure_aether_stream(self) -> None:
        if not hasattr(self, "_aether_decisions"):
            self._aether_decisions = []
            self._aether_terminals = []
            self._aether_terminal_pids = set()
            self._aether_next_stream_seq = 0
            self._aether_intervals = []
            self._aether_stream_diagnostics = {}
            self._aether_offered_cohort_size = None
            self._aether_finalized = False

    def _next_aether_stream_seq(self) -> int:
        self._ensure_aether_stream()
        value = self._aether_next_stream_seq
        self._aether_next_stream_seq += 1
        return value

    def _aether_behavior_for(self, state, pid: int, decision_id: int,
                             hop_index: int, action: str, legal: np.ndarray):
        sat, dst_hash, _now, state_pid = _meta(self.layout, state)
        if int(state_pid) != int(pid):
            raise LearningUnavailable("AETHER stream state/pid identity mismatch")
        key = (sat, dst_hash, int(decision_id), int(hop_index), int(pid))
        pending = self._pending.get(key)
        if pending is None:
            if int(legal.sum()) != 1:
                raise LearningUnavailable(
                    "AETHER global decision has no stored behavior distribution")
            probs = legal.astype(np.float32) / float(legal.sum())
            return tuple(float(v) for v in probs), None
        stored = pending.context.get("behaviour_distribution")
        if stored is None:
            if int(legal.sum()) != 1:
                raise LearningUnavailable(
                    "AETHER global decision lacks actual behavior probabilities")
            probs = legal.astype(np.float32) / float(legal.sum())
            return tuple(float(v) for v in probs), pending.policy_action_index
        probs = np.asarray(stored, dtype=np.float32)
        if probs.shape != (len(ACTIONS),):
            raise LearningUnavailable("AETHER stored behavior width mismatch")
        chosen = pending.policy_action_index
        actual_index = ACTIONS.index(action)
        if chosen is not None and int(chosen) != actual_index:
            raise LearningUnavailable(
                "AETHER global stream cannot train on an externally forced action")
        return tuple(float(v) for v in probs), chosen

    def record_aether_decision(self, *, state, action: str, legal, pid: int,
                               decision_id: int, decision_at: float,
                               team_state) -> None:
        """Capture one actual kernel decision without entering actor input."""
        self._ensure_aether_stream()
        state = np.asarray(state, dtype=np.float32)
        if isinstance(legal, (list, tuple)) and all(
                isinstance(item, str) for item in legal):
            legal_mask = np.asarray(
                [action_name in legal for action_name in ACTIONS], dtype=bool)
        else:
            legal_mask = _action_mask(legal)
        if action not in ACTIONS or not legal_mask[ACTIONS.index(action)]:
            raise LearningUnavailable("AETHER stream observed an illegal action")
        if team_state is None:
            raise LearningUnavailable("AETHER stream missing training team state")
        team_state = np.asarray(team_state, dtype=np.float32)
        if team_state.shape != (48,):
            raise LearningUnavailable("AETHER stream team state must be width 48")
        _decision_id, hop_index = _decision_meta(self.layout, state)
        if int(_decision_id) != int(decision_id):
            raise LearningUnavailable("AETHER stream decision identity mismatch")
        behavior_probs, _chosen = self._aether_behavior_for(
            state, int(pid), int(decision_id), int(hop_index), action, legal_mask)
        contexts = self._aether_action_context(state).detach().cpu().numpy()
        record = self._aether_mod.AETHERGlobalDecision(
            run_id=f"run:{int(self.seed)}",
            rollout_id=int(self.current_rollout_id),
            stream_seq=self._next_aether_stream_seq(),
            decision_id=int(decision_id),
            pid=int(pid),
            cohort_id=f"run:{int(self.seed)}:offered-cohort",
            at=float(decision_at),
            actor_state=tuple(float(v) for v in state),
            team_state=tuple(float(v) for v in team_state),
            action_index=ACTIONS.index(action),
            behavior_probs=behavior_probs,
            legal_mask=tuple(bool(v) for v in legal_mask),
            action_contexts=tuple(
                tuple(float(v) for v in row) for row in contexts),
        )
        record.validate()
        identity = (record.rollout_id, record.pid, record.decision_id)
        if any((item.rollout_id, item.pid, item.decision_id) == identity
               for item in self._aether_decisions):
            raise LearningUnavailable("duplicate AETHER global decision identity")
        self._aether_decisions.append(record)

    def record_aether_terminal(self, *, pid: int, fate: str,
                               team_reward: float, at: float) -> None:
        """Record one terminal contribution for one offered packet."""
        self._ensure_aether_stream()
        pid = int(pid)
        if pid in self._aether_terminal_pids:
            raise LearningUnavailable("duplicate AETHER packet terminal event")
        event = self._aether_mod.AETHERPacketTerminal(
            stream_seq=self._next_aether_stream_seq(),
            pid=pid,
            at=float(at),
            fate=str(fate),
            team_reward=float(team_reward),
        )
        event.validate()
        self._aether_terminal_pids.add(pid)
        self._aether_terminals.append(event)

    def has_aether_terminal(self, pid: int) -> bool:
        self._ensure_aether_stream()
        return int(pid) in self._aether_terminal_pids

    def finalize_aether_episode(self, *, offered_pids) -> None:
        """Freeze exact offered-cohort terminals into global TD intervals."""
        self._ensure_aether_stream()
        if self._aether_finalized:
            raise LearningUnavailable("AETHER episode stream was already finalized")
        pids = tuple(sorted({int(pid) for pid in offered_pids}))
        if not pids:
            raise LearningUnavailable("AETHER offered cohort is empty")
        state_width = (
            len(self._aether_decisions[0].team_state)
            if self._aether_decisions else 48)
        intervals, diagnostics = self._aether_mod.build_global_team_intervals(
            self._aether_decisions,
            self._aether_terminals,
            offered_pids=pids,
            global_terminal_state=tuple(0.0 for _ in range(state_width)),
        )
        buffer = self._aether_mod.AETHERTeamIntervalBuffer()
        for interval in intervals:
            buffer.add(interval)
        self._aether_intervals = list(buffer.intervals)
        self._aether_offered_cohort_size = len(pids)
        self._aether_finalized = True
        self._aether_stream_diagnostics = {
            **diagnostics,
            "offered_cohort_size": len(pids),
            "interval_count": len(self._aether_intervals),
            "terminal_fates": {
                fate: sum(1 for event in self._aether_terminals
                          if event.fate == fate)
                for fate in sorted({event.fate for event in self._aether_terminals})
            },
        }

    def aether_stream_diagnostics(self) -> dict[str, Any]:
        self._ensure_aether_stream()
        return {
            **dict(self._aether_stream_diagnostics),
            "decision_records": len(self._aether_decisions),
            "terminal_records": len(self._aether_terminals),
            "global_terminal_events": (
                int(sum(interval.done_global for interval in self._aether_intervals))
                if self._aether_intervals else 0),
        }

    def diagnostics(self) -> dict:
        result = super().diagnostics()
        result["aether_stream"] = self.aether_stream_diagnostics()
        result["aether_credit"] = {
            "e_target_definition": "offered_cohort_scaled_critic_advantage/v1",
            "e_valid_count_last_update": int(getattr(
                self, "_last_aether_e_valid_count", 0)),
            "e_skipped_count_last_update": int(getattr(
                self, "_last_aether_e_skipped_count", 0)),
            "paired_calibration_status": "NOT_COLLECTED_VM_REQUIRED",
            "central_privileged_online_leakage": False,
        }
        return result

    def _aether_batch(self, state):
        from ..routing_candidates.features import TokenBatch
        u = unpack_state(self.layout, state)
        return TokenBatch(
            values=self.torch.from_numpy(u["token_values"]).unsqueeze(0),
            kinds=self.torch.from_numpy(u["token_kinds"]).long().unsqueeze(0),
            mask=self.torch.from_numpy(u["token_mask"]).bool().unsqueeze(0),
            mandatory=self.torch.from_numpy(u["token_mandatory"]).bool().unsqueeze(0),
            direction_ids=self.torch.from_numpy(u["token_direction_ids"]).long().unsqueeze(0),
            hops=self.torch.from_numpy(u["token_hops"]).long().unsqueeze(0),
            versions=self.torch.from_numpy(u["token_versions"]).long().unsqueeze(0),
            ages=self.torch.from_numpy(u["token_ages"]).unsqueeze(0),
            costs=self.torch.from_numpy(u["token_costs"]).unsqueeze(0),
            valid_remaining=self.torch.from_numpy(u["token_valid_remaining"]).unsqueeze(0),
            token_ids=tuple(
                f"slot:{i}:kind:{int(u['token_kinds'][i])}:"
                f"dir:{int(u['token_direction_ids'][i])}:"
                f"hop:{int(u['token_hops'][i])}:ver:{int(u['token_versions'][i])}"
                for i in range(32)),
            source_ids=tuple(
                f"source-hash:{int(u['token_source_hashes'][i])}:slot:{i}"
                for i in range(32)),
            confidence_ids=self.torch.from_numpy(
                u["token_confidence_ids"]).long().unsqueeze(0),
            known_future=self.torch.from_numpy(
                u["token_known_future"]).bool().unsqueeze(0),
            conflict=self.torch.from_numpy(
                u["token_conflict"]).bool().unsqueeze(0),
        )

    def _aether_action_context(self, state) -> torch.Tensor:
        """Per-action training-only resource/evidence summary ``g_a``.

        This is deliberately derived only from the state already persisted in
        the training buffer.  It gives the central critic an action-dependent
        resource view without exposing a global future queue to the actor.
        """
        u = unpack_state(self.layout, state)
        values = np.asarray(u["token_values"], dtype=np.float32)
        kinds = np.asarray(u["token_kinds"], dtype=np.int64)
        mask = np.asarray(u["token_mask"], dtype=bool)
        direction_ids = np.asarray(u["token_direction_ids"], dtype=np.int64)
        ages = np.asarray(u["token_ages"], dtype=np.float32)
        costs = np.asarray(u["token_costs"], dtype=np.float32)
        legal = np.asarray(u["legal"], dtype=bool)
        result = np.zeros((5, 8), dtype=np.float32)
        for action in range(5):
            if action == 0:
                relevant = mask & (kinds == 2)  # packet evidence
            else:
                relevant = mask & (direction_ids == action)
            if not relevant.any():
                result[action, 7] = float(legal[action])
                continue
            selected = values[relevant]
            result[action] = np.asarray([
                relevant.sum() / max(1, mask.sum()),
                float(selected[:, 2].mean()),
                float(selected[:, 8].mean()),
                float(selected[:, 11].mean()),
                float(selected[:, 13].mean()),
                float(selected[:, 18].mean()),
                float(ages[relevant].mean()),
                float(legal[action]),
            ], dtype=np.float32)
        return self.torch.from_numpy(result)

    def _aether_legal(self, state):
        u = unpack_state(self.layout, state)
        legal = self.torch.from_numpy(u["legal"]).bool().unsqueeze(0)
        return legal

    def _forward(self, state, *, deterministic_context=None):
        batch = self._aether_batch(state)
        legal = self._aether_legal(state)
        out = self.actor(batch, legal)
        logits = out.u_gated[0]
        # The central critic is training-only and is intentionally absent from
        # the online action path.
        value = self.torch.zeros((), dtype=logits.dtype, device=logits.device)
        return logits, value, {"aether_out": out, "batch": batch}

    def _forward_train(self, state, return_full=False):
        logits, value, aux = self._forward(state)
        return (logits, value, aux) if return_full else (logits, value)

    def _forward_train_transition(self, tr):
        return self._forward_train(tr.state)

    def _aether_gate_loss(self, batch):
        outputs = []
        costs = []
        for tr in batch:
            u = unpack_state(self.layout, tr.state)
            legal = self._aether_legal(tr.state)
            out = self.actor(self._aether_batch(tr.state), legal)
            output = out
            outputs.append(self._aether_mod.gate_distillation_loss(
                output, token_costs=self.torch.from_numpy(u["token_costs"])))
        return self.torch.stack(outputs).mean() if outputs else self.torch.tensor(0.0)

    def _aether_externality_loss(self, batch, target_externality=None):
        totals = []
        valid_count = 0
        skipped_count = 0
        for index, tr in enumerate(batch):
            label = self._label_for(tr)
            if target_externality is None:
                if not label or not label.get("externality_valid"):
                    skipped_count += 1
                    continue
                target_value = float(label["externality_target"])
            else:
                if tr.policy_action_index is None:
                    skipped_count += 1
                    continue
                target_value = float(
                    target_externality[index, tr.policy_action_index].detach())
            u = unpack_state(self.layout, tr.state)
            legal = self._aether_legal(tr.state)
            out = self.actor(self._aether_batch(tr.state), legal)
            action = tr.policy_action_index
            target = self.torch.tensor([target_value], dtype=self.torch.float32)
            valid = self.torch.isfinite(target) & legal[0, int(action)].detach()
            if not bool(valid.item()):
                skipped_count += 1
                continue
            ext_values = (
                out.externality_gated
                if out.externality_gated is not None else out.externality)
            logvar_values = (
                out.logvar_gated
                if out.logvar_gated is not None else out.logvar)
            totals.append(self._aether_mod.heteroscedastic_externality_loss(
                ext_values[:, action:action + 1],
                logvar_values[:, action:action + 1], target, valid,
                lambda_e=float(self.actor.config.lambda_e)))
            valid_count += 1
        self._last_aether_e_valid_count = valid_count
        self._last_aether_e_skipped_count = skipped_count
        if not totals:
            return self.torch.tensor(0.0)
        self.auxiliary_loss_terms += len(totals)
        return self.torch.stack(totals).mean()

    def _advance_memory(self, obs, key, aux, probs):
        return None

    def finish_round(self, observed_cost_rate: float | None = None):
        if self.target_actor is None:
            self.target_actor = self._aether_mod.AETHERActor(self.actor.config)
            self.target_actor.load_state_dict(self.actor.state_dict())
        return super().finish_round(observed_cost_rate)

    def _train_dqn_batch(self):
        torch = self.torch
        if self.target_actor is None:
            self.target_actor = self._aether_mod.AETHERActor(self.actor.config)
            self.target_actor.load_state_dict(self.actor.state_dict())
        candidates = [
            tr for tr in self.replay_transitions
            if tr.policy_action_index is not None
            and tr.rollout_id == self.current_rollout_id]
        if len(candidates) < self.batch_size:
            return
        missing_team = [tr for tr in candidates if tr.team_state is None]
        if missing_team:
            raise LearningUnavailable(
                "AETHER central-critic update requires training-only team state")
        take = self.rng.choice(
            len(candidates), size=min(self.batch_size, len(candidates)),
            replace=False)
        batch = [candidates[int(i)] for i in take]
        states = torch.from_numpy(np.stack([tr.state for tr in batch]))
        next_states = torch.from_numpy(np.stack([tr.next_state for tr in batch]))
        actions = torch.tensor(
            [tr.policy_action_index for tr in batch], dtype=torch.long)
        rewards = torch.tensor(
            [tr.reward for tr in batch], dtype=torch.float32)
        done = torch.tensor([tr.done for tr in batch], dtype=torch.float32)

        intervals = list(getattr(self, "_aether_intervals", []) or [])
        aligned_stream = bool(intervals)
        interval_by_key = {
            (interval.rollout_id, interval.pid, interval.decision_id): interval
            for interval in intervals
        }
        if aligned_stream:
            missing_intervals = [
                (tr.rollout_id, tr.pid, tr.decision_id) for tr in batch
                if (tr.rollout_id, tr.pid, tr.decision_id) not in interval_by_key
            ]
            if missing_intervals:
                raise LearningUnavailable(
                    "AETHER global decision stream is misaligned with replay")
            aligned = [interval_by_key[
                (tr.rollout_id, tr.pid, tr.decision_id)] for tr in batch]
            team_states = torch.from_numpy(np.stack([
                np.asarray(item.state, dtype=np.float32) for item in aligned]))
            next_team_states = torch.from_numpy(np.stack([
                np.asarray(item.next_state, dtype=np.float32) for item in aligned]))
            team_rewards = torch.tensor(
                [item.team_reward for item in aligned], dtype=torch.float32)
            done_global = torch.tensor(
                [item.done_global for item in aligned], dtype=torch.float32)
            legal_mask = torch.as_tensor(np.stack([
                np.asarray(item.legal_mask, dtype=bool) for item in aligned]))
            next_legal_mask = torch.as_tensor(np.stack([
                np.asarray(item.next_legal_mask, dtype=bool) for item in aligned]))
            current_action_context = torch.from_numpy(np.stack([
                np.asarray(item.action_contexts, dtype=np.float32) for item in aligned]))
            next_action_context = torch.from_numpy(np.stack([
                np.asarray(item.next_action_contexts, dtype=np.float32)
                for item in aligned]))
            next_probs = torch.from_numpy(np.stack([
                np.asarray(item.next_behavior_probs, dtype=np.float32)
                for item in aligned]))
            behavior_probs = torch.from_numpy(np.stack([
                np.asarray(item.behavior_probs, dtype=np.float32)
                for item in aligned]))
        else:
            # Compatibility path for injected unit-test transitions.  Native
            # runs always finalize the real global stream before training.
            team_stream = sorted(
                candidates, key=lambda tr: (
                    tr.now, tr.decision_id if tr.decision_id is not None else -1,
                    tr.pid))
            next_by_id = {
                id(tr): team_stream[index + 1]
                for index, tr in enumerate(team_stream[:-1])
            }
            next_rows = [next_by_id.get(id(tr)) for tr in batch]
            team_states = torch.from_numpy(np.stack([
                np.asarray(tr.team_state, dtype=np.float32) for tr in batch]))
            next_team_states = torch.from_numpy(np.stack([
                np.asarray(
                    next_tr.team_state if next_tr is not None
                    else (tr.next_team_state
                          if tr.next_team_state is not None
                          else np.zeros(48, dtype=np.float32)),
                    dtype=np.float32)
                for tr, next_tr in zip(batch, next_rows)]))
            team_rewards = torch.tensor([
                tr.team_reward if tr.team_reward is not None else 0.0
                for tr in batch], dtype=torch.float32)
            done_global = torch.tensor(
                [tr.done_global for tr in batch], dtype=torch.float32)
            legal_mask = torch.as_tensor(np.stack([
                unpack_state(self.layout, tr.state)["legal"].astype(bool)
                for tr in batch]))
            next_legal_mask = torch.from_numpy(np.stack([
                np.asarray(tr.next_mask, dtype=bool) for tr in batch]))
            current_action_context = torch.stack([
                self._aether_action_context(tr.state) for tr in batch])
            next_context_states = [
                next_tr.next_state if next_tr is not None else tr.next_state
                for tr, next_tr in zip(batch, next_rows)]
            next_action_context = torch.stack([
                self._aether_action_context(state)
                for state in next_context_states])
            next_probs_rows = []
            behavior_rows = []
            for tr, next_tr in zip(batch, next_rows):
                source = next_tr if next_tr is not None else tr
                stored_next = (source.context or {}).get("behaviour_distribution")
                if stored_next is None:
                    mask = np.asarray(source.next_mask, dtype=bool)
                    if not mask.any():
                        mask = np.ones(len(ACTIONS), dtype=bool)
                    stored_next = mask.astype(np.float32) / float(mask.sum())
                next_probs_rows.append(np.asarray(stored_next, dtype=np.float32))
                stored_current = (tr.context or {}).get("behaviour_distribution")
                if stored_current is None:
                    mask = np.asarray(tr.next_mask, dtype=bool)
                    if not mask.any():
                        mask = np.ones(len(ACTIONS), dtype=bool)
                    stored_current = (
                        mask.astype(np.float32) / float(mask.sum()))
                behavior_rows.append(np.asarray(stored_current, dtype=np.float32))
            next_probs = torch.from_numpy(np.stack(next_probs_rows))
            behavior_probs = torch.from_numpy(np.stack(behavior_rows))

        q_values = []
        for state in states:
            _logits, _value, aux = self._forward_train(state, return_full=True)
            actor_out = aux["aether_out"]
            q_values.append(actor_out.q_gated[0])
        q_values = torch.stack(q_values)
        q_selected = q_values.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            online_next_scores = []
            target_next_q = []
            for index, tr in enumerate(batch):
                legal_next = next_legal_mask[index].bool()
                if bool(tr.done) or not legal_next.any():
                    online_next_scores.append(
                        torch.full((len(ACTIONS),), -1e9))
                    target_next_q.append(torch.zeros(len(ACTIONS)))
                else:
                    online_out = self.actor(
                        self._aether_batch(next_states[index]),
                        legal_next.unsqueeze(0))
                    online_next_scores.append(
                        online_out.u_gated[0].masked_fill(~legal_next, -1e9))
                    target_out = self.target_actor(
                        self._aether_batch(next_states[index]),
                        legal_next.unsqueeze(0))
                    target_next_q.append(target_out.q_gated[0])
                if bool(tr.done):
                    target_next_q[-1] = torch.zeros(len(ACTIONS))
            online_next_scores = torch.stack(online_next_scores)
            target_next_q = torch.stack(target_next_q)
            target = self._aether_mod.double_q_bootstrap(
                online_next_scores, target_next_q, next_legal_mask,
                rewards, done, gamma=self.gamma)

        current_onehot = torch.nn.functional.one_hot(
            actions, num_classes=len(ACTIONS)).float()
        selected_action_context = current_action_context[
            torch.arange(len(batch)), actions]
        with torch.no_grad():
            all_onehot = torch.nn.functional.one_hot(
                torch.arange(len(ACTIONS), device=target.device),
                num_classes=len(ACTIONS)).float()
            next_critic_values = self.target_central_critic(
                next_team_states.unsqueeze(1).expand(-1, len(ACTIONS), -1),
                all_onehot.unsqueeze(0).expand(
                    next_team_states.shape[0], -1, -1),
                action_context=next_action_context)
            expected_critic = torch.sum(
                next_probs * next_critic_values, dim=-1)
            critic_target = (
                team_rewards
                + self.gamma * (1.0 - done_global) * expected_critic)

        critic_values_current = self.central_critic(
            team_states, current_onehot,
            action_context=selected_action_context)
        critic_loss = torch.nn.functional.smooth_l1_loss(
            critic_values_current, critic_target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        if self.clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.central_critic.parameters(), float(self.clip_norm))
        self.critic_opt.step()

        action_values = []
        policy_scores = []
        for state in states:
            out = self.actor(self._aether_batch(state), self._aether_legal(state))
            legal = self._aether_legal(state)[0]
            action_values.append(out.q_gated[0].masked_fill(~legal, -1e9))
            policy_scores.append(out.u_gated[0].masked_fill(~legal, -1e9))
        action_values = torch.stack(action_values)
        policy_scores = torch.stack(policy_scores)
        all_onehot = torch.nn.functional.one_hot(
            torch.arange(len(ACTIONS), device=action_values.device),
            num_classes=len(ACTIONS)).float()
        critic_all = self.central_critic(
            team_states.unsqueeze(1).expand(-1, len(ACTIONS), -1),
            all_onehot.unsqueeze(0).expand(team_states.shape[0], -1, -1),
            action_context=current_action_context)
        advantages = self._aether_mod.team_advantages(
            critic_all, legal_mask, behavior_probs)
        offered_size = getattr(self, "_aether_offered_cohort_size", None)
        if offered_size is None:
            cohort_scale = max(1, len(self.replay_transitions))
            cohort_scale_source = "replay_fallback_non_native"
        else:
            cohort_scale = int(offered_size)
            cohort_scale_source = "offered_cohort"
        local_advantage = self._aether_mod.offered_cohort_local_advantage(
            action_values, behavior_probs,
            offered_cohort_size=cohort_scale)
        team_advantage = self._aether_mod.team_advantages(
            critic_all, legal_mask, behavior_probs)
        e_target = (team_advantage - local_advantage).detach()

        q_loss = torch.nn.functional.smooth_l1_loss(q_selected, target)
        gate_loss = self._aether_gate_loss(batch)
        externality_loss = self._aether_externality_loss(batch, e_target)
        # The replay batch is used for DQN, central TD and e-target learning.
        # A direct team-advantage policy-gradient term would require a current
        # on-policy rollout or an off-policy correction.  It is deliberately
        # not injected here; team credit reaches the actor through e_target.
        loss = q_loss + gate_loss + externality_loss
        self.actor_opt.zero_grad()
        loss.backward()
        if self.clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), float(self.clip_norm))
        self.actor_opt.step()
        self.train_steps += 1
        self.total_train_steps += 1
        self.last_loss = float(loss.detach())
        self.last_loss_components = {
            "q": float(q_loss.detach()),
            "critic": float(critic_loss.detach()),
            "gate": float(gate_loss.detach()),
            "externality": float(externality_loss.detach()),
            "team_policy": None,
            "team_policy_reason": "disabled_no_off_policy_correction",
            "actor_value_absmax": float(policy_scores.detach().abs().max()),
            "actor_legal_value_min": float(
                policy_scores.detach().masked_fill(~legal_mask, 1e9).min()),
            "advantage_absmax": float(advantages.detach().abs().max()),
            "critic_value_absmax": float(critic_all.detach().abs().max()),
            "externality_target_absmax": float(e_target.detach().abs().max()),
            "cohort_scale": int(cohort_scale),
            "cohort_scale_source": cohort_scale_source,
            "central_stream_aligned": bool(aligned_stream),
            "central_done_global_count": int(done_global.sum().item()),
        }
        if self.total_train_steps % self.target_update_interval == 0:
            self.target_actor.load_state_dict(self.actor.state_dict())
            self.target_central_critic.load_state_dict(
                self.central_critic.state_dict())

    def _extra_resume_state(self) -> dict:
        return {
            "central_critic": self.central_critic.state_dict(),
            "central_optimizer": self.critic_opt.state_dict(),
            "target_central_critic": self.target_central_critic.state_dict(),
        }

    def _restore_extra_resume_state(self, value) -> None:
        if not value:
            return
        self.central_critic.load_state_dict(value["central_critic"])
        self.critic_opt.load_state_dict(value["central_optimizer"])
        self.target_central_critic.load_state_dict(
            value["target_central_critic"])

    def _critic_value(self, state):
        # Not called by the online actor.  A zero scalar keeps the generic API
        # total without exposing the training-only critic to deployment.
        return self.torch.zeros(())
