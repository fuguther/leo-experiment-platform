"""Native-platform online agents for the four routing candidates.

The simulator calls these classes through the ordinary RL agent interface.
They consume only the legal observation vector built by the kernel, sample real
actions, store behaviour probabilities and mirror context, train at round end,
and save a verified checkpoint/resume bundle.  PyTorch is imported lazily so a
TensorFlow-only host can still import the platform; a four-routing run fails
closed if the dedicated torch runtime is absent.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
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
    RUNTIME_IDENTITY_END,
    decode_runtime_identity,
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


@dataclass
class _Pending:
    behaviour_logprob: float
    value: float
    policy_action_index: int | None
    context: dict[str, np.ndarray]


def _meta(layout, state) -> tuple[int, int, float, int]:
    offset = 0
    width = 4
    for name, item_width in zip(layout.names, layout.widths):
        if name == "meta":
            width = item_width
            break
        offset += item_width
    values = np.asarray(state, dtype=np.float32)[offset:offset + width]
    return decode_runtime_identity(values)


def _model_input(layout, state) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    meta_width = layout.widths[layout.names.index("meta")]
    return state[:-meta_width]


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
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        if getattr(self, "critic_opt", None) is None:
            self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self.replay_transitions: list[_Transition] = []
        self.decisions = 0
        self.transitions = 0
        self.train_steps = 0
        self.total_decisions = 0
        self.total_transitions = 0
        self.total_train_steps = 0
        self._pending: dict[tuple[int, int, float, int], _Pending] = {}
        self.transitions_seen = 0
        self.last_loss: float | None = None
        self.auxiliary_labels: dict[tuple[int, int, float], dict[str, Any]] = {}
        self.aux_lookup_requests = 0
        self.aux_lookup_hits = 0
        self.aux_supervised_slots = 0
        self.loaded_resume_path = None
        self.loaded_resume_sha256 = None
        self.checkpoint_verified = False
        self.checkpoint_sha256 = None
        self.metadata_sha256 = None
        self.loaded_checkpoint_sha256 = None
        self.loaded_checkpoint_metadata_sha256 = None
        self._round_finished = False
        self.rollout_id = 0
        self._mirror: dict[tuple[int, int], dict[str, Any]] = {}
        if self.mode == "eval":
            self._load_eval_checkpoint()
        elif cfg.get("resume_path") is not None:
            self._load_resume_bundle(Path(cfg["resume_path"]), cfg.get("resume_sha256"))

    # ---- hooks ---------------------------------------------------------
    def _build_actor(self):
        raise NotImplementedError

    def _forward(self, state: np.ndarray, *, deterministic_context=None):
        raise NotImplementedError

    def _online_context(self, state):
        return None

    def _aligned_memory(self, state):
        """Align only identical first-hop direction/peer/generation triples."""
        u = unpack_state(self.layout, state)
        sat, dst, now, _ = _meta(self.layout, state)
        identities = u["meta"][4:RUNTIME_IDENTITY_END].reshape(-1, 3)
        cand = u["cand_mask"].astype(bool) & u["legal"].astype(bool)
        mem = self._mirror.get((sat, dst))
        if mem is None or now < mem["last_time"] or "identities" not in mem:
            return u, cand, identities, None, {}, 0.0
        old = {tuple(identity): i for i, identity in enumerate(mem["identities"])
               if mem["mask"][i]}
        matched = {i: old[tuple(identity)] for i, identity in enumerate(identities)
                   if cand[i] and tuple(identity) in old}
        return u, cand, identities, mem, matched, max(0.0, now - mem["last_time"])

    def _compute_losses(self, batch, returns, advantages):
        raise NotImplementedError

    def _after_action(self, key, unpacked, output):
        return {}

    def set_auxiliary_labels(self, labels) -> None:
        self.auxiliary_labels = dict(labels or {})

    def _label_for(self, tr):
        sat, _dst, now, pid = _meta(self.layout, tr.state)
        self.aux_lookup_requests += 1
        bucket = self.auxiliary_labels.get((pid, sat, round(float(now), 9)))
        if tr.rollout_id != self.rollout_id or not bucket:
            return None
        label = (bucket.get("by_action") or {}).get(tr.action)
        if label is None or not label.get("native_checked", False):
            return None
        self.aux_lookup_hits += 1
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

    def choose(self, observation: np.ndarray, mask, now: float) -> str:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.input_dim,):
            raise ValueError(f"observation width {obs.shape} != {(self.input_dim,)}")
        legal = _action_mask(mask)
        legal_names = [a for i, a in enumerate(ACTIONS) if legal[i]]
        if not legal_names:
            raise ValueError("no legal action")
        sat, _dst_hash, observed_at, pid = _meta(self.layout, obs)
        key = (sat, _dst_hash, round(float(observed_at), 9), pid)
        self.decisions += 1
        self.total_decisions += 1
        if legal_names == ["deliver"]:
            pending = _Pending(0.0, 0.0, None, {})
            self._pending[key] = pending
            return "deliver"
        if legal_names == ["N"] or legal_names == ["S"] or legal_names == ["E"] or legal_names == ["W"]:
            action = legal_names[0]
            pending = _Pending(0.0, 0.0, None, {})
            self._pending[key] = pending
            return action
        with self.torch.no_grad():
            logits, value, aux = self._forward(obs, deterministic_context=self._online_context(obs))
        legal_indices = self._legal_policy_indices(obs, legal)
        if not legal_indices:
            raise ValueError("candidate model has no legal policy action")
        masked = logits.clone()
        allowed_tensor = self.torch.zeros_like(masked, dtype=self.torch.bool)
        allowed_tensor[legal_indices] = True
        masked = masked.masked_fill(~allowed_tensor, -1e9)
        probs = self.torch.softmax(masked, dim=-1)
        eps = 0.0 if self.mode == "eval" else self.epsilon(now)
        if self.mode == "eval":
            chosen_index = int(legal_indices[int(self.torch.argmax(probs[legal_indices]).item())])
        elif self.rng.random() < eps:
            chosen_index = int(self.rng.choice([int(v) for v in legal_indices]))
        else:
            chosen_index = int(self.torch.multinomial(probs, 1).item())
        uniform = 1.0 / len(legal_indices)
        behaviour_prob = (1.0 - eps) * float(probs[chosen_index]) + eps * uniform
        action = self._policy_index_action(obs, chosen_index)
        self._advance_memory(obs, key, aux, probs)
        context = dict(self._context(obs, aux))
        context["behaviour_epsilon"] = float(eps)
        context["policy_legal_mask"] = allowed_tensor.detach().cpu().numpy()
        self._pending[key] = _Pending(
            float(math.log(max(behaviour_prob, 1e-30))), float(value),
            chosen_index, context)
        return action

    def remember(self, state, action: str, reward: float, next_state,
                 next_mask, done: bool) -> None:
        self.remember_with_cost(state, action, reward, next_state, next_mask,
                                done, cost=0.0)

    def remember_with_cost(self, state, action: str, reward: float, next_state,
                           next_mask, done: bool, *, cost: float = 0.0,
                           ais_target=None) -> None:
        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        sat, dst_hash, now, pid = _meta(self.layout, state)
        key = (sat, dst_hash, round(float(now), 9), pid)
        pending = self._pending.pop(key, None)
        if pending is None:
            pending = _Pending(0.0, 0.0, None, {})
        self.replay_transitions.append(_Transition(
            state=state.copy(), action=str(action),
            policy_action_index=pending.policy_action_index,
            behaviour_logprob=pending.behaviour_logprob,
            value=pending.value, reward=float(reward),
            next_state=next_state.copy(), next_mask=_action_mask(next_mask),
            done=bool(done), cost=float(cost), context=pending.context,
            pid=pid, now=now, rollout_id=self.rollout_id))
        self.transitions += 1
        self.total_transitions += 1
        self.transitions_seen = self.total_transitions
        if self.algorithm == "aether_rl" and len(self.replay_transitions) > self.replay_size:
            del self.replay_transitions[:len(self.replay_transitions) - self.replay_size]
        if self.algorithm == "aether_rl" and self.mode == "train" \
                and self.transitions_seen % max(1, int(self.cfg.get("train_every_steps", 32))) == 0 \
                and len(self.replay_transitions) >= self.batch_size:
            self._train_dqn_batch()

    def finish_round(self, observed_cost_rate: float | None = None) -> float | None:
        if self.mode == "eval" or self._round_finished:
            return self.last_loss
        self._round_finished = True
        if len(self.replay_transitions) < self.batch_size:
            return self.last_loss
        if self.algorithm == "aether_rl":
            self._train_dqn_batch()
        else:
            self._train_ppo()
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

    def _context(self, obs, aux) -> dict[str, np.ndarray]:
        return {}

    # ---- training ------------------------------------------------------
    def _returns_by_episode(self):
        groups = defaultdict(list)
        for index, tr in enumerate(self.replay_transitions):
            groups[tr.pid].append(index)
        returns = {}
        for indices in groups.values():
            indices.sort(key=lambda i: (self.replay_transitions[i].now, i))
            running = 0.0
            for index in reversed(indices):
                tr = self.replay_transitions[index]
                running = tr.reward + self.gamma * (0.0 if tr.done else running)
                returns[index] = running
        return returns

    def _train_ppo(self):
        torch = self.torch
        returns = self._returns_by_episode()
        rows = [i for i, tr in enumerate(self.replay_transitions)
                if tr.policy_action_index is not None]
        if not rows:
            return
        # Stable round-level PPO: recompute current policy/value from the same
        # stored legal observations; behaviour probabilities stay untouched.
        old_lp = torch.tensor([self.replay_transitions[i].behaviour_logprob for i in rows],
                              dtype=torch.float32)
        actions = torch.tensor([self.replay_transitions[i].policy_action_index for i in rows],
                               dtype=torch.long)
        target_returns = torch.tensor([returns[i] for i in rows], dtype=torch.float32)
        old_values = torch.tensor([self.replay_transitions[i].value for i in rows],
                                  dtype=torch.float32)
        advantages_all = target_returns - old_values
        if len(rows) > 1:
            advantages_all = ((advantages_all - advantages_all.mean()) /
                              advantages_all.std(unbiased=False).clamp_min(1e-6))
        states = [self.replay_transitions[i].state for i in rows]
        for epoch in range(2):
            order = self.rng.permutation(len(rows))
            for start in range(0, len(order), self.batch_size):
                batch_indices = order[start:start + self.batch_size]
                b_states = [states[i] for i in batch_indices]
                b_actions = actions[batch_indices]
                b_old = old_lp[batch_indices]
                b_returns = target_returns[batch_indices]
                logits = []
                values = []
                for row_index in batch_indices:
                    out = self._forward_train_transition(self.replay_transitions[rows[row_index]])
                    logits.append(out[0])
                    values.append(out[1])
                logits = torch.stack(logits)
                values = torch.stack(values)
                advantages = advantages_all[batch_indices]
                log_probs = torch.log_softmax(logits, dim=-1)
                selected = log_probs.gather(-1, b_actions.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(selected - b_old)
                clip = float(self.cfg.get("ppo_clip", 0.2))
                policy_loss = -torch.minimum(
                    ratio * advantages,
                    ratio.clamp(1.0 - clip, 1.0 + clip) * advantages).mean()
                finite_actions = torch.isfinite(logits)
                entropy = (-(log_probs.exp() * log_probs)
                           .masked_fill(~finite_actions, 0.0).sum(dim=-1).mean())
                value_loss = torch.mean((values - b_returns) ** 2)
                aux_loss = self._update_auxiliary_loss(
                    [self.replay_transitions[rows[i]] for i in batch_indices], returns)
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                if aux_loss is not None:
                    loss = loss + float(self.cfg.get("candidate_aux_weight", 0.25)) * aux_loss
                self.actor_opt.zero_grad()
                self.critic_opt.zero_grad()
                loss.backward()
                if self.clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.critic.parameters()),
                        float(self.clip_norm))
                self.actor_opt.step()
                self.critic_opt.step()
                self.train_steps += 1
                self.total_train_steps += 1
                self.last_loss = float(loss.detach())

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
        loss = torch.nn.functional.smooth_l1_loss(q_selected, target)
        loss = loss + self._aether_gate_loss(batch)
        loss = loss + self._aether_externality_loss(batch)
        self.actor_opt.zero_grad()
        loss.backward()
        if self.clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), float(self.clip_norm))
        self.actor_opt.step()
        self.train_steps += 1
        self.total_train_steps += 1
        self.last_loss = float(loss.detach())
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
            "aux_label_lookup_requests": self.aux_lookup_requests,
            "aux_label_lookup_hits": self.aux_lookup_hits,
            "aux_supervised_slots": self.aux_supervised_slots,
            "checkpoint_decisions": int(max(0, self.total_decisions - self.decisions)),
            "checkpoint_transitions": int(max(0, self.total_transitions - self.transitions)),
            "checkpoint_train_steps": int(max(0, self.total_train_steps - self.train_steps)),
            "last_loss": self.last_loss,
            "checkpoint_verified": bool(self.checkpoint_verified),
            "checkpoint_sha256": self.checkpoint_sha256,
            "metadata_sha256": self.metadata_sha256,
            "loaded_checkpoint_sha256": self.loaded_checkpoint_sha256,
            "loaded_checkpoint_metadata_sha256": self.loaded_checkpoint_metadata_sha256,
            "torch_version": str(self.torch.__version__),
            "torch_threads": int(self.torch.get_num_threads()),
        }

    def _resume_runtime_state(self) -> dict[str, Any]:
        return {"mirror": self._mirror}

    def _restore_runtime_state(self, value: Mapping[str, Any] | None) -> None:
        if not value:
            return
        mirror = value.get("mirror")
        if isinstance(mirror, dict):
            self._mirror = dict(mirror)

    def _checkpoint_files(self):
        return {
            "algorithm": self.algorithm,
            "contract": self.contract,
            "variant": self.variant,
            "input_dim": int(self.input_dim),
            "model_input_dim": int(self.model_input_dim),
            "actions": list(ACTIONS),
            "candidate_variant": self.variant,
            "seed": int(self.seed),
        }

    def save_and_verify(self, directory: str | Path) -> dict:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        online = out / "online.pt"
        resume = out / "resume.pt"

        def optim_state(opt):
            return None if opt is None else opt.state_dict()

        payload = {
            "state_dict": self.actor.state_dict(),
            "optimizer": self.actor_opt.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "critic_optimizer": optim_state(self.critic_opt),
            "target_state_dict": (
                None if self.target_actor is None
                else self.target_actor.state_dict()),
            "identity": self._checkpoint_files(),
            "counters": {
                "decisions": self.decisions,
                "transitions": self.transitions,
                "train_steps": self.train_steps,
                "total_decisions": self.total_decisions,
                "total_transitions": self.total_transitions,
                "total_train_steps": self.total_train_steps,
                "last_loss": self.last_loss,
            },
        }
        self.torch.save(payload, online)
        online_sha = _sha(online)

        # Verify the exact bytes written before publishing metadata.  This is a
        # read-back of the artifact, not a statement about model quality.
        reread = self.torch.load(online, map_location="cpu", weights_only=False)
        for name, expected in (
                ("actor", self.actor.state_dict()),
                ("critic", self.critic.state_dict())):
            observed = reread.get(
                "state_dict" if name == "actor" else "critic_state_dict")
            if not isinstance(observed, dict) or set(observed) != set(expected):
                raise LearningUnavailable(f"checkpoint {name} state keys mismatch")
            if any(not self.torch.equal(observed[key], expected[key])
                   for key in expected):
                raise LearningUnavailable(f"checkpoint {name} state roundtrip mismatch")
        if reread.get("identity") != payload["identity"]:
            raise LearningUnavailable("checkpoint identity roundtrip mismatch")

        meta = dict(payload["identity"])
        meta.update({
            "schema": "leo-sim-four-routing-checkpoint/v1",
            "checkpoint_file": "online.pt",
            "checkpoint_sha256": online_sha,
            "checkpoint_verified": True,
            "checkpoint_verification": "torch_readback_state_identity",
            "training_counters": dict(payload["counters"]),
            "torch_version": str(self.torch.__version__),
        })
        meta_path = out / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        metadata_sha = _sha(meta_path)

        resume_payload = dict(payload)
        resume_payload["numpy_rng_state"] = self.rng.bit_generator.state
        resume_payload["torch_rng_state"] = self.torch.get_rng_state()
        resume_payload["runtime_state"] = self._resume_runtime_state()
        resume_payload["rollout_id"] = self.rollout_id
        resume_payload["transitions"] = [
            {
                "state": tr.state, "action": tr.action,
                "policy_action_index": tr.policy_action_index,
                "behaviour_logprob": tr.behaviour_logprob,
                "value": tr.value, "reward": tr.reward,
                "next_state": tr.next_state, "next_mask": tr.next_mask,
                "done": tr.done, "cost": tr.cost, "pid": tr.pid,
                "now": tr.now,
                "context": tr.context, "rollout_id": tr.rollout_id,
            }
            for tr in self.replay_transitions
        ]
        self.torch.save(resume_payload, resume)
        resume_sha = _sha(resume)
        manifest = {
            "schema": "leo-sim-four-routing-resume/v1",
            "identity": payload["identity"],
            "files": {
                "resume.pt": resume_sha,
                "online.pt": online_sha,
                "metadata.json": metadata_sha,
            },
            "counters": dict(payload["counters"]),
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
        self.actor.load_state_dict(payload["state_dict"])
        self.actor_opt.load_state_dict(payload["optimizer"])
        if payload.get("critic_state_dict") is not None:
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
        self.rollout_id = int(payload.get("rollout_id", 0)) + 1
        np_state = payload.get("numpy_rng_state")
        if np_state is not None:
            self.rng.bit_generator.state = np_state
        torch_state = payload.get("torch_rng_state")
        if torch_state is not None:
            self.torch.set_rng_state(torch_state)
        # A resumed matrix round starts a NEW world at t=0, not a continuation
        # of the old event stream.  Never import its transient controller state.
        # PPO is on-policy: restore parameters/optimizers/RNG, not old rollouts.
        # DQN may retain off-policy transitions, with stale auxiliary labels
        # excluded below by rollout identity.
        if self.algorithm == "aether_rl":
            for item in payload.get("transitions", []):
                self.replay_transitions.append(_Transition(**item))
        if self.algorithm == "aether_rl" and len(self.replay_transitions) > self.replay_size:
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
        config = PAMSCDMDActorConfig(
            mechanism_b=True,
            b1_enabled=True,
            b2_enabled=True,
            b3_enabled=self.variant != "no_ext",
            detach_ext_grad=True,
        )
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
               "ext_pred": out.aux.get("ext_pred")}
        return logits, value, aux

    def _online_context(self, state):
        _u, cand, _identities, mem, matched, dt = self._aligned_memory(state)
        if not matched:
            return None
        y = np.zeros(len(cand), dtype=np.float32)
        pi = np.zeros(len(cand), dtype=np.float32)
        mean = float(np.mean([mem["y"][j] for j in matched.values()]))
        y[cand] = mean
        for i, j in matched.items():
            y[i] = mem["y"][j]
            pi[i] = mem["pi"][j]
        total = float(pi.sum())
        if total > 0:
            pi /= total
        else:
            pi = cand.astype(np.float32) / max(1, int(cand.sum()))
        return {"y_prev": y, "pi_prev": pi, "dt": dt}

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
        self._mirror[key[:2]] = {
            "y": aux["y_next"][0].detach().numpy(),
            "pi": probs.detach().numpy(),
            "identities": unpacked["meta"][4:RUNTIME_IDENTITY_END].reshape(-1, 3).copy(),
            "mask": unpacked["cand_mask"].astype(bool) & unpacked["legal"].astype(bool),
            "last_time": _meta(self.layout, obs)[2],
        }

    def _forward_train(self, state, return_full=False):
        unpacked = unpack_state(self.layout, state)
        sat, dst, now, _pid = _meta(self.layout, state)
        state_mem = self._mirror.get((sat, dst))
        context = None
        if state_mem is not None:
            context = {
                "y_prev": state_mem["y"], "pi_prev": state_mem["pi"],
                "dt": max(0.0, now - state_mem["last_time"]),
            }
        logits, value, _aux = self._forward(state, deterministic_context=context)
        return logits, value

    def _forward_train_transition(self, tr):
        context = dict(tr.context) if tr.context else None
        logits, value, _aux = self._forward(tr.state, deterministic_context=context)
        return self._apply_behaviour_mix(logits, context), value

    def _update_auxiliary_loss(self, batch, returns):
        losses = []
        for tr in batch:
            label = self._label_for(tr)
            if not label or tr.policy_action_index is None:
                continue
            logits, _value, aux = self._forward(tr.state)
            idx = tr.policy_action_index
            if aux.get("w_casc") is not None:
                target = float(label["workload_bits"]) / (float(label["rate_bps"]) * 0.1)
                if 0.0 <= target <= 1.0:
                    losses.append(self.torch.nn.functional.smooth_l1_loss(
                        aux["w_casc"][0, idx, 0], self.torch.tensor(target)))
                    self.aux_supervised_slots += 1
            if aux.get("ext_pred") is not None and label.get("externality_valid"):
                # This head is nonnegative in the original architecture.
                target = float(label["externality_target"])
                if target >= 0.0:
                    losses.append(self.torch.nn.functional.smooth_l1_loss(
                        aux["ext_pred"][0, idx, 0], self.torch.tensor(target)))
                    self.aux_supervised_slots += 1
        return self.torch.stack(losses).mean() if losses else None


@register_agent("ipa_pmc_mirror", scope="shared")
class IPAPMCMirrorAgent(_BaseFourRoutingAgent):
    algorithm = "ipa_pmc_mirror"
    contract = CONTRACT_IPA_PMC_MIRROR

    def _build_actor(self):
        from ..routing_candidates.algorithms.ipa_pmc_mirror import (
            IPAActorConfig, IPAPMCMirrorActor,
        )
        config = IPAActorConfig(
            use_overlap_attn=self.variant != "lite",
            detach_ipa_for_policy=True,
            use_sfm_ipa=True,
            mirror_enabled=self.variant != "no_mirror",
        )
        self.critic = self._build_critic(self.torch)
        self.critic_opt = self.torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        return IPAPMCMirrorActor(config)

    def _forward(self, state, *, deterministic_context=None):
        unpacked = unpack_state(self.layout, state)
        legal = unpacked["legal"].astype(bool)
        cand = unpacked["cand_mask"].astype(bool) & legal
        if not cand.any():
            raise ValueError("IPA-PMC-Mirror has no legal candidate")
        inputs = {
            "raw_res_base": self.torch.from_numpy(unpacked["raw_res_base"]).unsqueeze(0),
            "inflight_self": self.torch.from_numpy(unpacked["inflight_self"]).unsqueeze(0),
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
        out = self.actor(**inputs, tau_tail_ms=float(self.cfg.get("candidate_tau_tail_ms", 400.0)),
                         lam_drop=2.0)
        context = deterministic_context or {}
        y_prev = context.get("y_prev")
        eta = float(context.get("eta", 0.0))
        same = context.get("same")
        base = out.base_logits[0]
        y_base = base
        if y_prev is not None and self.actor.config.mirror_enabled:
            y_prev_t = self.torch.from_numpy(y_prev)
            same_t = self.torch.from_numpy(same).to(self.torch.bool)
            y_base = self.torch.where(same_t, (1.0 - eta) * y_prev_t + eta * base, base)
            logits = (y_base + (out.inst_logits[0] - base))
        else:
            logits = out.inst_logits[0]
        logits = logits.masked_fill(~self.torch.from_numpy(cand), -1e9)
        value = self._critic_value(state)
        aux = {"logits": logits, "base": base, "inst": out.inst_logits[0],
               "y_base": y_base, "eta": eta, "y_prev": None if y_prev is None else self.torch.from_numpy(y_prev),
               "same": None if same is None else self.torch.from_numpy(same),
               "ipa_preds": out.ipa_preds}
        return logits, value, aux

    def _online_context(self, state):
        u, cand, _identities, mem, matched, dt = self._aligned_memory(state)
        if not matched or not self.actor.config.mirror_enabled:
            return None
        same = np.zeros(len(cand), dtype=bool)
        y = np.zeros(len(cand), dtype=np.float32)
        for i, j in matched.items():
            same[i] = True
            y[i] = mem["y"][j]
        # raw_res_base[..., 4] is AoI / 0.1 s; convert to ms.
        valid = u["raw_res_base"][..., 9] > 0.5
        valid &= cand[:, None]
        ages = u["raw_res_base"][..., 4][valid] * 100.0
        mean_tr = max(20.0, float(ages.mean()) if ages.size else 20.0)
        mean_tr += 4.0 * float(u["cand_struct"][cand, 0].mean())
        beta_eff = 1.0 + 9.0 * float(u["cand_struct"][cand, 3].max())
        omega = float(self.torch.sigmoid(self.actor.logit_omega_mir.detach()))
        eta = min(1.0, max(0.0, omega * (math.pi / 2.0) /
                  (mean_tr * (1.0 + beta_eff)) * min(dt * 1000.0, 50.0)))
        return {"y_prev": y, "same": same, "eta": eta}

    def _context(self, obs, aux):
        return {
            "y_prev": None if aux["y_prev"] is None else aux["y_prev"].numpy(),
            "same": None if aux["same"] is None else aux["same"].numpy(),
            "eta": float(aux["eta"]),
        }

    def _advance_memory(self, obs, key, aux, probs):
        unpacked = unpack_state(self.layout, obs)
        if not self.actor.config.mirror_enabled:
            return
        # Store only the slow base; never feed the instantaneous residual back.
        y_now = aux["y_base"].detach().numpy()
        mask = unpacked["cand_mask"].astype(bool) & unpacked["legal"].astype(bool)
        self._mirror[key[:2]] = {
            "y": y_now, "mask": mask,
            "identities": unpacked["meta"][4:RUNTIME_IDENTITY_END].reshape(-1, 3).copy(),
            "last_time": _meta(self.layout, obs)[2],
            "base": aux["base"].detach().numpy(),
        }

    def _forward_train(self, state, return_full=False):
        unpacked = unpack_state(self.layout, state)
        sat, dst, now, _pid = _meta(self.layout, state)
        mem = self._mirror.get((sat, dst))
        context = None
        if mem is not None:
            legal = unpacked["legal"].astype(bool)
            cand = unpacked["cand_mask"].astype(bool) & legal
            dt = max(0.0, now - mem["last_time"])
            mean_tr = max(20.0, float(np.mean(unpacked["raw_res_base"][..., 4][unpacked["raw_res_base"][..., 9] > 0.5])) * 1000.0)
            omega = float(self.torch.sigmoid(self.actor.logit_omega_mir.detach()))
            eta = min(1.0, max(0.0, omega * (math.pi / 2.0) / mean_tr * dt * 1000.0))
            context = {"y_prev": mem["y"], "same": (mem["mask"] & cand), "eta": eta}
        logits, value, _aux = self._forward(state, deterministic_context=context)
        return logits, value

    def _forward_train_transition(self, tr):
        context = dict(tr.context) if tr.context else None
        logits, value, _aux = self._forward(tr.state, deterministic_context=context)
        return self._apply_behaviour_mix(logits, context), value

    def _update_auxiliary_loss(self, batch, returns):
        losses = []
        for tr in batch:
            label = self._label_for(tr)
            if not label or tr.policy_action_index is None:
                continue
            _logits, _value, aux = self._forward(tr.state)
            preds = aux.get("ipa_preds") or {}
            idx = tr.policy_action_index
            q = preds.get("q_hat")
            bp = preds.get("n_bp")
            ntl = preds.get("n_tail")
            pov = preds.get("p_ovf_logit")
            if q is not None and 0.0 <= float(label["workload_norm"]) <= 1.0:
                losses.append(self.torch.nn.functional.smooth_l1_loss(
                    q[0, idx, 0], self.torch.tensor(float(label["workload_norm"]))))
                self.aux_supervised_slots += 1
            # A native-checked finite insertion is NOT the SFM derivative.
            if label.get("ipa_valid", False):
                if bp is not None:
                    losses.append(self.torch.nn.functional.smooth_l1_loss(
                        bp[0, idx, 0], self.torch.tensor(float(label["n_bp"]))))
                if ntl is not None:
                    losses.append(self.torch.nn.functional.smooth_l1_loss(
                        ntl[0, idx, 0], self.torch.tensor(float(label["n_tail"]))))
                if pov is not None:
                    losses.append(self.torch.nn.functional.binary_cross_entropy_with_logits(
                        pov[0, idx, 0], self.torch.tensor(float(label["p_ovf"]))))
                self.aux_supervised_slots += 3
        return self.torch.stack(losses).mean() if losses else None


@register_agent("pa_msc_pair", scope="shared")
class PAMSCPairAgent(_BaseFourRoutingAgent):
    algorithm = "pa_msc_pair"
    contract = CONTRACT_PA_MSC_PAIR

    def _build_actor(self):
        from ..routing_candidates.algorithms.pa_msc_pair import (
            PAMSCPairActor, PairActorConfig,
        )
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
        self._pair_ledger: dict[tuple[int, str], list[tuple[float, float]]] = {}
        self._pair_slow_probs: dict[tuple[int, int], np.ndarray] = {}
        self._pair_last_context: dict[str, Any] = {}
        self._selected_index: int | None = None
        return PAMSCPairActor(config)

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
        adjustment = np.zeros(len(cand), dtype=np.float32)
        for i in np.flatnonzero(cand):
            direction = _direction_id_to_action(int(round(float(ids[i]))))
            if direction is None:
                continue
            events = [
                (at, bits) for at, bits in self._pair_ledger.get(
                    (sat, direction), ()) if now - at <= 0.05]
            self._pair_ledger[(sat, direction)] = events
            capacity = max(
                1.0, float(u["x"][i, 0, 0, 14]) * 1_000_000.0)
            adjustment[i] = sum(bits for _at, bits in events) / capacity
        slow = self._pair_slow_probs.get((sat, dst))
        return {
            "ledger_adjustment": adjustment,
            "slow_probs": None if slow is None else slow.copy(),
        }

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
        probs = self.torch.softmax(
            adjusted_logits.masked_fill(~mask, -1e9), dim=-1)
        slow = context.get("slow_probs")
        if slow is not None and np.asarray(slow).shape == tuple(probs.shape):
            slow_tensor = self.torch.from_numpy(
                np.asarray(slow, dtype=np.float32)).to(probs.device)
            probs = 0.5 * slow_tensor + 0.5 * probs
            probs = probs.masked_fill(~mask, 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
        return self.torch.log(probs.clamp_min(1e-30)).masked_fill(~mask, -1e9)

    def _forward(self, state, *, deterministic_context=None):
        unpacked = unpack_state(self.layout, state)
        legal = unpacked["legal"].astype(bool)
        cand = unpacked["cand_mask"].astype(bool) & legal
        if not cand.any():
            raise ValueError("PA-MSC-Pair has no legal candidate")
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
        logits = self._apply_pair_context(out.logits[0], cand, context)
        value = self._critic_value(state)
        return logits, value, {"logits": logits, "probs": self.torch.softmax(logits, dim=-1)}

    def _forward_train(self, state, return_full=False):
        logits, value, _aux = self._forward(state)
        return logits, value

    def _forward_train_transition(self, tr):
        context = dict(tr.context) if tr.context else None
        logits, value, _aux = self._forward(
            tr.state, deterministic_context=context)
        return self._apply_behaviour_mix(logits, context), value

    def _context(self, obs, aux):
        return {"pair_policy_context": self._pair_last_context}

    def _policy_index_action(self, obs, index):
        self._selected_index = int(index)
        return super()._policy_index_action(obs, index)

    def _advance_memory(self, obs, key, aux, probs):
        if self.variant not in {"upgrade", "full"}:
            return
        sat, dst, now, _pid = _meta(self.layout, obs)
        unpacked = unpack_state(self.layout, obs)
        if self._selected_index is not None:
            direction = _direction_id_to_action(int(round(float(
                unpacked["candidate_direction_ids"][self._selected_index]))))
            bits = float(unpacked["ctx"][self._selected_index, 0]) * 8_000.0
            if direction is not None:
                self._pair_ledger.setdefault((sat, direction), []).append(
                    (float(now), bits))
        self._pair_slow_probs[(sat, dst)] = probs.detach().cpu().numpy().copy()

    def _resume_runtime_state(self) -> dict[str, Any]:
        return {
            **super()._resume_runtime_state(),
            "pair_ledger": self._pair_ledger,
            "pair_slow_probs": self._pair_slow_probs,
        }

    def _restore_runtime_state(self, value):
        super()._restore_runtime_state(value)
        if not value:
            return
        self._pair_ledger = dict(value.get("pair_ledger") or {})
        self._pair_slow_probs = dict(value.get("pair_slow_probs") or {})

    def _update_auxiliary_loss(self, batch, returns):
        from ..routing_candidates.algorithms.pa_msc_pair import probe_supervised_loss
        losses = []
        for tr in batch:
            label = self._label_for(tr)
            if not label or tr.policy_action_index is None:
                continue
            u = unpack_state(self.layout, tr.state)
            x = self.torch.from_numpy(u["x"]).unsqueeze(0)
            pred = self.actor.predictor(x)
            y = self.torch.zeros((1, 4, 2, 3, 6), dtype=self.torch.float32)
            idx = tr.policy_action_index
            target = self.torch.tensor([
                float(label["self_time_s"]) / 0.1,
                float(label["failure"]),
                float(label["delta_data_residence_s"]) / 0.1,
                float(label["delta_control_residence_s"]) / 0.1,
                float(label["delta_data_rejected"]),
                float(label["delta_control_rejected"]),
            ], dtype=self.torch.float32)
            # The current label producer supplies a proxy only for the first resource
            # at the decision instant.  Never broadcast into a downstream slot
            # or a later scenario query.  Other targets remain explicitly absent.
            valid = self.torch.zeros_like(y[..., 0], dtype=self.torch.bool)
            for scenario in range(2):
                if not bool(u["resource_mask"][idx, scenario, 0]):
                    continue
                if abs(float(u["x"][idx, scenario, 0, 10])) > 1e-6:
                    continue
                y[0, idx, scenario, 0] = target
                valid[0, idx, scenario, 0] = True
            if valid.any():
                losses.append(probe_supervised_loss(pred, y, valid))
                self.aux_supervised_slots += int(valid.sum())
        return self.torch.stack(losses).mean() if losses else None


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
            temperature=1.0,
        )
        self.central_critic = aether_rl.AETHERCentralCritic(
            state_dim=self.model_input_dim, hidden_dim=128)
        self.critic = self.central_critic
        self.critic_opt = self.torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self._aether_mod = aether_rl
        actor = aether_rl.AETHERActor(cfg)
        self.target_actor = aether_rl.AETHERActor(cfg)
        self.target_actor.load_state_dict(actor.state_dict())
        self.target_actor.eval()
        return actor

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
            token_ids=tuple("" for _ in range(32)),
        )

    def _aether_legal(self, state):
        u = unpack_state(self.layout, state)
        legal = self.torch.from_numpy(u["legal"]).bool().unsqueeze(0)
        return legal

    def _forward(self, state, *, deterministic_context=None):
        batch = self._aether_batch(state)
        legal = self._aether_legal(state)
        out = self.actor(batch, legal)
        logits = out.u_gated[0]
        value = self._critic_value(state)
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

    def _aether_externality_loss(self, batch):
        totals = []
        for tr in batch:
            label = self._label_for(tr)
            if not label or not label.get("team_externality_valid"):
                continue
            u = unpack_state(self.layout, tr.state)
            legal = self._aether_legal(tr.state)
            out = self.actor(self._aether_batch(tr.state), legal)
            action = tr.policy_action_index
            target = self.torch.tensor([float(label["team_externality_target"])])
            valid = self.torch.tensor([True])
            totals.append(self._aether_mod.heteroscedastic_externality_loss(
                out.externality[:, action:action + 1],
                out.logvar[:, action:action + 1], target, valid))
        return self.torch.stack(totals).mean() if totals else self.torch.tensor(0.0)

    def _advance_memory(self, obs, key, aux, probs):
        return None

    def finish_round(self, observed_cost_rate: float | None = None):
        if self.target_actor is None:
            self.target_actor = self._aether_mod.AETHERActor(self.actor.config)
            self.target_actor.load_state_dict(self.actor.state_dict())
        return super().finish_round(observed_cost_rate)

    def _train_dqn_batch(self):
        if self.target_actor is None:
            self.target_actor = self._aether_mod.AETHERActor(self.actor.config)
            self.target_actor.load_state_dict(self.actor.state_dict())
        return super()._train_dqn_batch()

    def _build_critic_value(self, state):
        # AETHER central critic consumes a compact state and an action onehot.
        u = unpack_state(self.layout, state)
        return self.central_critic(
            self.torch.from_numpy(_model_input(self.layout, state)),
            self.torch.zeros(5),
        )

    def _critic_value(self, state):
        return self._build_critic_value(state)
