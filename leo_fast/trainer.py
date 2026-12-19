"""Double-DQN trainer and complete-table checkpoint boundary."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .config import GAT_OBSERVATION_SEMANTICS, BoundConfig, ConfigError, validate_config


_TARGET_UPDATE_INTERVAL = 500
_GAMMA = 0.99
_LEARNING_RATE = 1e-3
_CHECKPOINT_FORMAT_V1 = "leo-fast-ddqn-v1"
_CHECKPOINT_FORMAT = "leo-fast-ddqn-v2"
_CHECKPOINT_FIELDS_V1 = frozenset(
    {"format", "satellites", "scope", "observation", "model", "weights"}
)
_CHECKPOINT_FIELDS = frozenset(
    {
        "format",
        "satellites",
        "scope",
        "observation",
        "model",
        "options",
        "weights",
        "target_weights",
        "optimizers",
        "train_calls",
        "target_sync_steps",
    }
)
_MODEL_FIELDS = frozenset(
    {
        "observation",
        "scope",
        "hidden1",
        "hidden2",
        "gat_hidden",
        "gat_heads",
        "policy_mode",
    }
)
_LEGACY_MODEL_FIELDS = _MODEL_FIELDS - {"policy_mode"}
_PRIVILEGED_CHECKPOINT_FIELDS = frozenset(
    {"critic_weights", "critic_target_weights", "critic_optimizer"}
)
_CRITIC_SEED_OFFSET = 0x517CC1B727220A95


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "PyTorch is required for PyTorchDDQNTrainer; install the project's torch dependency"
        ) from exc
    return torch


def _as_tensor(value: Any, torch: Any, device: Any, *, dtype: Any | None = None):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        return torch.tensor(value, device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def _checkpoint_model(normalized: dict[str, Any]) -> dict[str, Any]:
    model = normalized["learning"]["model"]
    metadata = {field: model[field] for field in _MODEL_FIELDS}
    if model["observation"] == "gat":
        metadata["gat_layers"] = model["gat_layers"]
        metadata["observation_semantics"] = GAT_OBSERVATION_SEMANTICS
    if model["observation"] == "edge_tree":
        metadata["observation_semantics"] = "edge_tree_v1"
        for field in ("edge_two_hop", "edge_kl_alpha", "edge_prior_floor"):
            metadata[field] = model[field]
        for field in ("edge_use_slack_and_slope", "edge_sibling_context"):
            if model[field]:
                metadata[field] = True
        # Keep the legacy mean-mode checkpoint metadata byte compatible.
        if model.get("edge_sibling_mode") == "mean":
            metadata["edge_sibling_context"] = True
        elif model.get("edge_sibling_mode") in ("best", "phys"):
            metadata.pop("edge_sibling_context", None)
            metadata["edge_sibling_mode"] = model["edge_sibling_mode"]
            metadata["edge_use_slack_and_slope"] = True
        if model.get("edge_prior_gating"):
            metadata["edge_prior_gating"] = True
        if normalized["learning"]["edge_outage_aware_reward"]:
            metadata["edge_outage_aware_reward"] = True
    return metadata


def _materialize_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Move metric tensors to Python scalars only at an explicit reporting edge."""

    result: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, Mapping):
            result[key] = _materialize_metrics(value)
        elif hasattr(value, "detach") and callable(value.detach):
            detached = value.detach().cpu()
            result[key] = (
                detached.item()
                if hasattr(detached, "item") and detached.numel() == 1
                else detached
            )
        elif hasattr(value, "item") and callable(value.item):
            result[key] = value.item()
        else:
            result[key] = copy.deepcopy(value)
    return result


@dataclass(slots=True)
class _TrainerState:
    online: Any
    target: Any
    optimizers: list[Any]
    train_calls: list[int]
    target_sync_steps: list[int]
    critic_online: Any = None
    critic_target: Any = None
    critic_optimizer: Any = None


def _kl_soft_value(q: Any, log_prior: Any, legal: Any, dones: Any, alpha: Any):
    """KL-regularized soft value with a finite terminal row before logsumexp."""
    torch = _torch()
    if torch.is_tensor(alpha):
        # Shift before division so saturated gates approach the hard max safely.
        maximum = q.masked_fill(~legal, -torch.inf).amax(dim=1).masked_fill(dones, 0.0)
        scale = alpha.reshape(-1).clamp_min(torch.finfo(q.dtype).tiny)
        logits = ((q - maximum[:, None]) / scale[:, None] + log_prior).masked_fill(~legal, -torch.inf)
        logits = logits.masked_fill(dones[:, None], 0.0)
        return (maximum + scale * logits.logsumexp(dim=1)).masked_fill(dones, 0.0)
    logits = (q / alpha + log_prior).masked_fill(~legal, -torch.inf)
    logits = torch.where(dones[:, None], 0.0, logits)
    return torch.where(dones, 0.0, alpha * logits.logsumexp(dim=1))


class PyTorchDDQNTrainer:
    """DDQN over shared or independent per-satellite Q-network shards."""

    def __init__(
        self,
        config: Mapping[str, Any] | BoundConfig,
        *,
        device: str = "cpu",
    ):
        normalized = config.normalized if isinstance(config, BoundConfig) else validate_config(config)
        self.config = normalized
        learning = normalized["learning"]
        model = learning["model"]
        self.routing = normalized["routing"]
        if self.routing == "primal_cvar" and type(self) is PyTorchDDQNTrainer:
            raise ValueError("routing=primal_cvar requires PrimalCVaRTrainer")
        self.mode = learning["mode"]
        self.scope = model["scope"]
        self.observation = model["observation"]
        self.policy_mode = model["policy_mode"]
        self.satellites = int(normalized["orbit"]["satellites"])
        self.batch_size = int(learning["batch_size"])
        self.cost_norm_s = float(learning["cost_norm_s"])
        self.residual_beta = float(learning["residual_beta"])
        self.edge_best = model.get("edge_sibling_mode") == "best"
        self.edge_prior_gating = bool(model.get("edge_prior_gating", False))
        self.edge_alpha = float(model.get("edge_kl_alpha", 0))
        self.edge_aux_weight = float(learning.get("edge_aux_weight", 0))
        self.privileged_critic = bool(learning.get("privileged_critic", False))
        self.privileged_critic_hidden = int(learning.get("privileged_critic_hidden", 128))
        self.privileged_critic_lr = float(learning.get("privileged_critic_lr", 1e-3))
        if self.privileged_critic:
            if self.observation != "edge_tree" or self.scope != "shared":
                raise ValueError(
                    "privileged_critic requires observation=edge_tree with shared scope"
                )
            if self.edge_alpha <= 0.0:
                raise ValueError("privileged_critic requires positive edge_kl_alpha")
            if self.edge_prior_gating:
                raise ValueError("privileged_critic does not support edge_prior_gating")
            if self.privileged_critic_hidden <= 0 or self.privileged_critic_lr <= 0.0:
                raise ValueError("privileged critic dimensions and learning rate must be positive")
        self.target_update_interval = int(
            learning.get("target_update_interval", _TARGET_UPDATE_INTERVAL)
        )
        self.grad_clip_norm = float(learning.get("grad_clip_norm", 0.0))
        self.gamma = _GAMMA
        self.torch = _torch()
        requested_device = self.torch.device(device)
        if requested_device.type not in ("cpu", "cuda"):
            raise ValueError("device must explicitly select CPU or CUDA")
        if requested_device.type == "cuda" and not self.torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
        if self.mode == "frozen" and requested_device.type != "cpu":
            raise ValueError("frozen evaluation requires device=cpu")
        self.device = requested_device
        self._agent_count = 1 if self.scope == "shared" else self.satellites
        self._network_class, self._input_width = self._network_type()
        self._stride: int | None = None
        self._critic_input_width: int | None = None
        if self.privileged_critic:
            from .models import privileged_state_width

            self._critic_input_width = privileged_state_width(self.satellites)
        self._critic_stride: int | None = None
        self._state = self._prepare_state(*self._new_network_sets())

    def _network_type(self):
        from .models import EdgeTreeQNetwork, GATQNetwork, MLPQNetwork, observation_width

        if self.observation == "edge_tree":
            from .models import EDGE_BEST_ROW_WIDTH, EDGE_EXTENDED_ROW_WIDTH, EDGE_ROW_WIDTH

            model = self.config["learning"]["model"]
            if model.get("edge_sibling_mode") in ("best", "phys"):
                return EdgeTreeQNetwork, 4 * EDGE_BEST_ROW_WIDTH
            width = 4 * (
                EDGE_EXTENDED_ROW_WIDTH
                if model.get("edge_use_slack_and_slope", False)
                else EDGE_ROW_WIDTH
            )
            return EdgeTreeQNetwork, width

        if self.observation == "gat":
            return GATQNetwork, observation_width(self.observation)
        width = observation_width(self.observation)
        if width <= 0:
            raise ConfigError("observation width must be positive")
        return MLPQNetwork, width

    def _seed_for(self, agent: int) -> int:
        base = int(self.config["seed"]) & ((1 << 63) - 1)
        return (base + (agent + 1) * 0x9E3779B1) & ((1 << 63) - 1)

    def _build_network(self, agent: int, *, target: bool = False):
        model = self.config["learning"]["model"]
        if self.observation == "edge_tree":
            return self._network_class(
                model["hidden1"], model["hidden2"], two_hop=model["edge_two_hop"],
                auxiliary=self.mode == "train" and self.edge_aux_weight > 0 and not target,
                seed=self._seed_for(agent),
                use_slack_and_slope=model.get("edge_use_slack_and_slope", False),
                sibling_context=model.get("edge_sibling_context", False),
                edge_sibling_mode=model.get("edge_sibling_mode", "none"),
                edge_prior_gating=self.edge_prior_gating,
            )
        if self.observation == "gat":
            return self._network_class(
                model["gat_hidden"],
                model["gat_heads"],
                model["hidden1"],
                model["hidden2"],
                seed=self._seed_for(agent),
                gat_layers=model["gat_layers"],
            )
        return self._network_class(
            self._input_width,
            model["hidden1"],
            model["hidden2"],
            seed=self._seed_for(agent),
        )

    def _build_critic_network(self, agent: int):
        from .models import PrivilegedCritic

        if self._critic_input_width is None:
            raise RuntimeError("privileged critic input width is not initialized")
        seed = (self._seed_for(agent) + _CRITIC_SEED_OFFSET) & ((1 << 63) - 1)
        return PrivilegedCritic(
            self._critic_input_width,
            self.privileged_critic_hidden,
            self.privileged_critic_hidden,
            seed=seed,
        )

    def _new_network_sets(self):
        online = [self._build_network(agent) for agent in range(self._agent_count)]
        target = [self._build_network(agent, target=True) for agent in range(self._agent_count)]
        for target_network, online_network in zip(target, online, strict=True):
            with self.torch.no_grad():
                target_network.load_flat(online_network.flat_tensor().detach())
        if self._stride is None:
            self._stride = int(online[0].flat_tensor().numel())
        for network in online + target:
            if network.flat_tensor().numel() != self._stride:
                raise RuntimeError("network shards disagree on flattened weight stride")
            network.to(self.device)
        critic_online: list[Any] = []
        critic_target: list[Any] = []
        if self.privileged_critic:
            critic_online = [
                self._build_critic_network(agent) for agent in range(self._agent_count)
            ]
            critic_target = [
                self._build_critic_network(agent) for agent in range(self._agent_count)
            ]
            for target_network, online_network in zip(
                critic_target, critic_online, strict=True
            ):
                with self.torch.no_grad():
                    target_network.load_flat(online_network.flat_tensor().detach())
            if self._critic_stride is None:
                self._critic_stride = int(critic_online[0].flat_tensor().numel())
            for network in critic_online + critic_target:
                if network.flat_tensor().numel() != self._critic_stride:
                    raise RuntimeError("critic shards disagree on flattened weight stride")
                network.to(self.device)
        return online, target, critic_online, critic_target

    def _prepare_state(
        self,
        online: list[Any],
        target: list[Any],
        critic_online: list[Any] | None = None,
        critic_target: list[Any] | None = None,
    ) -> _TrainerState:
        critic_online = [] if critic_online is None else critic_online
        critic_target = [] if critic_target is None else critic_target
        if len(online) != self._agent_count or len(target) != self._agent_count:
            raise RuntimeError("prepared state does not contain one shard per agent")
        if self.privileged_critic and (
            len(critic_online) != self._agent_count
            or len(critic_target) != self._agent_count
        ):
            raise RuntimeError("prepared state does not contain one critic per agent")
        torch = self.torch
        online_modules = torch.nn.ModuleList(online)
        target_modules = torch.nn.ModuleList(target)
        optimizers = []
        if self.mode == "train":
            optimizers = [
                torch.optim.Adam(network.parameters(), lr=_LEARNING_RATE)
                for network in online_modules
            ]
        critic_online_modules = torch.nn.ModuleList(critic_online)
        critic_target_modules = torch.nn.ModuleList(critic_target)
        critic_optimizer = None
        if self.mode == "train" and self.privileged_critic:
            critic_optimizer = torch.optim.Adam(
                critic_online_modules[0].parameters(), lr=self.privileged_critic_lr
            )
        return _TrainerState(
            online=online_modules,
            target=target_modules,
            optimizers=optimizers,
            train_calls=[0] * self._agent_count,
            target_sync_steps=[0] * self._agent_count,
            critic_online=critic_online_modules,
            critic_target=critic_target_modules,
            critic_optimizer=critic_optimizer,
        )

    def _sync_target_if_due(self, agent: int) -> bool:
        calls = self._state.train_calls[agent]
        last_sync = self._state.target_sync_steps[agent]
        if calls - last_sync < self.target_update_interval:
            return False
        with self.torch.no_grad():
            self._target[agent].load_flat(self._online[agent].flat_tensor().detach())
            if self.privileged_critic:
                self._state.critic_target[0].load_flat(
                    self._state.critic_online[0].flat_tensor().detach()
                )
        self._state.target_sync_steps[agent] = calls
        return True

    @property
    def _online(self):
        return self._state.online

    @property
    def _target(self):
        return self._state.target

    @property
    def _optimizers(self):
        return self._state.optimizers

    @property
    def train_counts(self) -> tuple[int, ...]:
        return tuple(self._state.train_calls)

    @property
    def target_update_counts(self) -> tuple[int, ...]:
        return tuple(self._state.target_sync_steps)

    @property
    def weight_stride(self) -> int:
        if self._stride is None:  # pragma: no cover - initialized in constructor
            raise RuntimeError("trainer weights are not initialized")
        return self._stride

    def _sat_ids(self, sat_ids: Any | None, count: int) -> np.ndarray:
        if sat_ids is None:
            if self.scope == "shared":
                return np.zeros(count, dtype=np.int64)
            if count != self.satellites:
                raise ValueError(
                    "sat_ids are required unless the observation count equals all satellites"
                )
            return np.arange(count, dtype=np.int64)
        values = np.asarray(sat_ids)
        if values.ndim == 0:
            values = np.full(count, int(values), dtype=np.int64)
        if values.ndim != 1 or values.shape[0] != count:
            raise ValueError("sat_ids must be scalar or have one entry per observation")
        if values.dtype.kind not in "iu":
            raise ValueError("sat_ids must contain integers")
        result = values.astype(np.int64, copy=True)
        if np.any(result < 0) or np.any(result >= self.satellites):
            raise ValueError("sat_ids are outside the configured satellite range")
        return result

    def q_values(self, observations: Any, sat_ids: Any | None = None) -> np.ndarray:
        torch = self.torch
        x = _as_tensor(observations, torch, self.device, dtype=torch.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("observations must be a non-empty two-dimensional array")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("observations must be finite")
        ids = self._sat_ids(sat_ids, int(x.shape[0]))
        output = torch.empty((x.shape[0], 5), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            if self.scope == "shared":
                output[:] = self._online[0](x)
            else:
                for agent in np.unique(ids):
                    rows = torch.as_tensor(np.flatnonzero(ids == agent), device=self.device)
                    output[rows] = self._online[int(agent)](x[rows])
        if not bool(torch.isfinite(output).all()):
            raise RuntimeError("Q-network produced non-finite q_values")
        return output.detach().cpu().numpy().astype(np.float32, copy=True)

    def _weight_rows(self, sat_ids: Sequence[int] | None) -> list[int]:
        if sat_ids is None:
            return list(range(self._agent_count))
        values = np.asarray(sat_ids)
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError("sat_ids must be a one-dimensional integer sequence or None")
        rows = values.astype(np.int64, copy=True).tolist()
        if not rows:
            raise ValueError("sat_ids must not be empty")
        if len(rows) != len(set(rows)):
            raise ValueError("sat_ids must be unique")
        if self.scope == "shared":
            if any(value != 0 for value in rows):
                raise ValueError("shared scope accepts only satellite id 0")
        elif any(value < 0 or value >= self.satellites for value in rows):
            raise ValueError("sat_ids are outside the configured satellite range")
        return rows

    def export_flat_weights(self, sat_ids: Sequence[int] | None = None) -> np.ndarray:
        rows = self._weight_rows(sat_ids)
        torch = self.torch
        with torch.no_grad():
            flat = torch.stack(
                [self._online[agent].flat_tensor().detach().cpu() for agent in rows], dim=0
            ).contiguous()
        if flat.dtype != self.torch.float32:
            flat = flat.float()
        result = flat.numpy().astype(np.float32, copy=True)
        if not np.isfinite(result).all():
            raise RuntimeError("network exported non-finite weights")
        return result

    def load_flat_weights(
        self, weights: Any, sat_ids: Sequence[int] | None = None
    ) -> None:
        rows = self._weight_rows(sat_ids)
        torch = self.torch
        value = _as_tensor(weights, torch, torch.device("cpu"), dtype=torch.float32)
        if value.ndim == 1:
            value = value.reshape(1, -1)
        if value.ndim != 2 or value.shape != (len(rows), self.weight_stride):
            raise ValueError(
                "weights must have shape "
                f"[{len(rows)},{self.weight_stride}], got {tuple(value.shape)}"
            )
        if not bool(torch.isfinite(value).all()):
            raise ValueError("weights must be finite")
        # Validate all networks by loading candidates before committing any live shard.
        candidates = []
        for agent, flat in zip(rows, value, strict=True):
            candidate = self._build_network(agent).to(self.device)
            candidate.load_flat(flat.to(self.device))
            candidates.append((agent, candidate))
        with torch.no_grad():
            for agent, candidate in candidates:
                self._online[agent].load_flat(candidate.flat_tensor())
                self._target[agent].load_flat(candidate.flat_tensor())

    def _to_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(batch, Mapping):
            raise ValueError("batch must be a mapping")
        required = ("states", "next_states", "rewards", "actions", "dones", "next_legal")
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"batch is missing fields: {', '.join(missing)}")
        torch = self.torch
        states = _as_tensor(batch["states"], torch, self.device, dtype=torch.float32)
        next_states = _as_tensor(
            batch["next_states"], torch, self.device, dtype=torch.float32
        )
        rewards = _as_tensor(batch["rewards"], torch, self.device, dtype=torch.float32)
        dones_raw = _as_tensor(batch["dones"], torch, self.device)
        next_legal = _as_tensor(batch["next_legal"], torch, self.device)
        actions = _as_tensor(batch["actions"], torch, self.device)
        if states.ndim != 2 or next_states.shape != states.shape:
            raise ValueError("states and next_states must have matching [count,width] shapes")
        count = int(states.shape[0])
        if count <= 0:
            raise ValueError("training batch must be non-empty")
        if rewards.shape != (count,) or dones_raw.shape != (count,) or actions.shape != (count,):
            raise ValueError("rewards, dones, and actions must have shape [count]")
        if next_legal.numel() != count * 5:
            raise ValueError("next_legal must contain five entries for every row")
        next_legal = next_legal.reshape(count, 5)
        if actions.dtype == torch.bool:
            raise ValueError("actions must be integer action indices")
        finite_ok = (
            torch.isfinite(states).all()
            & torch.isfinite(next_states).all()
            & torch.isfinite(rewards).all()
        )
        dones_ok = (
            torch.tensor(True, device=self.device)
            if dones_raw.dtype == torch.bool
            else ((dones_raw == 0) | (dones_raw == 1)).all()
        )
        dones = dones_raw if dones_raw.dtype == torch.bool else dones_raw.to(torch.bool)
        legal_ok = (
            torch.tensor(True, device=self.device)
            if next_legal.dtype == torch.bool
            else ((next_legal == 0) | (next_legal == 1)).all()
        )
        next_legal_bool = next_legal if next_legal.dtype == torch.bool else next_legal.to(torch.bool)
        actions_int_ok = (
            (actions == actions.round()).all()
            if torch.is_floating_point(actions)
            else torch.tensor(True, device=self.device)
        )
        actions_long = actions.long()
        actions_range_ok = ((actions_long >= 0) & (actions_long < 5)).all()
        nonterminal_legal_ok = (dones | next_legal_bool.any(dim=1)).all()
        all_ok = (
            finite_ok & dones_ok & legal_ok & actions_int_ok
            & actions_range_ok & nonterminal_legal_ok
        )
        if not bool(all_ok):
            if not bool(torch.isfinite(states).all() and torch.isfinite(next_states).all()):
                raise ValueError("state batches must be finite")
            if not bool(torch.isfinite(rewards).all()):
                raise ValueError("rewards must be finite")
            if dones_raw.dtype != torch.bool and not bool(dones_ok):
                raise ValueError("dones must be boolean or 0/1")
            if not bool(legal_ok):
                raise ValueError("next_legal must be boolean or 0/1")
            if torch.is_floating_point(actions) and not bool(actions_int_ok):
                raise ValueError("actions must be integer action indices")
            if not bool(actions_range_ok):
                raise ValueError("actions must be in [0,4]")
            raise ValueError("every nonterminal transition needs a legal next action")
        data = {
            "states": states,
            "next_states": next_states,
            "rewards": rewards,
            "actions": actions_long,
            "dones": dones,
            "next_legal": next_legal_bool,
            "count": count,
        }
        if self.observation == "edge_tree":
            if bool((actions_long == 0).any() | next_legal_bool[:, 0].any()):
                raise ValueError("edge_tree replay contains a forced deliver action")
            if self.edge_alpha > 0:
                action_one_hot = torch.nn.functional.one_hot(actions_long, 5).to(torch.bool)
                for key in ("log_prior", "next_log_prior"):
                    if key not in batch:
                        raise ValueError(f"edge_tree replay is missing {key}")
                    prior = _as_tensor(batch[key], torch, self.device, dtype=torch.float32)
                    if prior.shape != (count, 5):
                        raise ValueError(f"{key} must have shape [count,5]")
                    if key == "next_log_prior":
                        support = next_legal_bool
                        expected_mass = (~dones).float()
                    else:
                        support = (prior < 0) | action_one_hot
                        expected_mass = torch.ones_like(rewards)
                    masses = prior.exp().masked_fill(~support, 0.0)
                    floor = self.config["learning"]["model"]["edge_prior_floor"]
                    min_mass = floor / support.sum(dim=1, keepdim=True).clamp_min(1)
                    valid = (torch.isfinite(prior).all() &
                             ((~support) | (masses + 1e-7 >= min_mass)).all() &
                             torch.isclose(masses.sum(dim=1), expected_mass).all())
                    if self.config.get("dead_end_crankback_ttl_s", 0) > 0:
                        # A cost c subtracts c from the log prior. Its mass is
                        # multiplied by exp(-c), including for a single legal edge.
                        factor = float(np.exp(-self.config["dead_end_prior_penalty"]))
                        total = masses.sum(dim=1)
                        valid = (torch.isfinite(prior).all() &
                                 ((~support) | ((prior <= 0) &
                                  (masses + 1e-7 >= min_mass * factor))).all() &
                                 (total <= expected_mass + 1e-6).all() &
                                 (total + 1e-6 >= expected_mass * factor).all())
                    if key == "log_prior":
                        valid = valid & (~support[:, 0]).all() & (
                            (~support[:, 1:]) | (states.reshape(count, 4, -1)[:, :, 0] != 0)
                        ).all()
                        data["prior_support"] = support
                    if not bool(valid):
                        raise ValueError(f"invalid masked probability mass in {key}")
                    data[key] = prior
            if self.edge_aux_weight > 0:
                targets = _as_tensor(batch["edge_queue_targets"], torch, self.device, dtype=torch.float32)
                valid = _as_tensor(batch["edge_queue_valid"], torch, self.device)
                if targets.shape != (count, 4, 2) or valid.shape != (count, 4):
                    raise ValueError("invalid auxiliary replay tensor shape")
                if not bool((torch.isfinite(targets) & (targets >= 0) & (targets <= 1)).all() &
                            ((valid == 0) | (valid == 1)).all()):
                    raise ValueError("invalid auxiliary replay values")
                data["edge_queue_targets"] = targets
                data["edge_queue_valid"] = valid.bool()
        if self.privileged_critic:
            width = self._critic_input_width
            for key in ("privileged_states", "privileged_next_states"):
                if key not in batch:
                    raise ValueError(f"privileged critic replay is missing {key}")
                value = _as_tensor(batch[key], torch, self.device, dtype=torch.float32)
                if value.shape != (count, width):
                    raise ValueError(f"{key} must have shape [count,{width}]")
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"{key} must be finite")
                data[key] = value
        return data

    def train_step_metrics(
        self,
        batch: Mapping[str, Any],
        agent: int = 0,
        *,
        materialize: bool = True,
    ) -> dict[str, Any]:
        """Run one update and return late metrics.

        ``materialize=False`` keeps scalar losses/Q statistics as tensors so the
        runner can skip CPU synchronization when no callback or logger needs them.
        """

        if self.mode == "frozen":
            raise RuntimeError("frozen learning mode rejects training updates")
        if self.mode != "train":
            raise RuntimeError("train_step requires learning.mode=train")
        if type(agent) is not int:
            raise ValueError("agent must be an integer")
        if self.scope == "shared":
            if agent != 0:
                raise ValueError("shared scope uses agent 0")
            shard = 0
        else:
            if not 0 <= agent < self.satellites:
                raise ValueError("agent is outside the configured satellite range")
            shard = agent
        data = self._to_batch(batch)
        if self.privileged_critic:
            metrics = self._privileged_train_step(data, shard)
            self.last_metrics = metrics
            return _materialize_metrics(metrics) if materialize else metrics
        torch = self.torch
        network = self._online[shard]
        target = self._target[shard]
        network.train()
        self._optimizers[shard].zero_grad(set_to_none=True)
        auxiliary_prediction = None
        gate = None
        if self.edge_aux_weight > 0 or self.edge_prior_gating or self.edge_best:
            hidden, valid = network.encode(data["states"])
            if (self.edge_best or self.edge_prior_gating) and self.edge_alpha > 0:
                valid = valid & data["prior_support"][:, 1:]
            if self.edge_prior_gating:
                gate = network.prior_gate(hidden.detach(), valid)
            q_all = network.score_edges(hidden, valid)
            if self.edge_aux_weight > 0:
                auxiliary_prediction = network.auxiliary(hidden)
        else:
            q_all = network(data["states"])
        current = q_all.gather(1, data["actions"][:, None]).squeeze(1)
        with torch.no_grad():
            legal = data["next_legal"]
            alpha = self.edge_alpha
            if self.edge_best or (self.edge_prior_gating and self.edge_alpha > 0):
                features, mask = target.encode(data["next_states"])
                mask = mask & legal[:, 1:]
                target_next_all = target.score_edges(features, mask)
                if self.edge_prior_gating:
                    alpha = self.edge_alpha * target.prior_gate(features, mask)
            else:
                target_next_all = target(data["next_states"])
            if self.edge_alpha > 0:
                bootstrap = _kl_soft_value(target_next_all, data["next_log_prior"],
                                           legal, data["dones"], alpha)
            else:
                if self.edge_best:
                    online_hidden, _ = network.encode(data["next_states"])
                    online_next = network.score_edges(online_hidden, mask)
                else:
                    online_next = network(data["next_states"])
                masked_next = online_next.masked_fill(~legal, -torch.inf)
                next_actions = masked_next.argmax(dim=1)
                next_actions = torch.where(legal.any(dim=1), next_actions, torch.zeros_like(next_actions))
                target_next = target_next_all.gather(1, next_actions[:, None]).squeeze(1)
                bootstrap = torch.where(data["dones"], torch.zeros_like(target_next), target_next)
            expected = data["rewards"] + self.gamma * bootstrap
        q_loss = torch.nn.functional.smooth_l1_loss(current, expected)
        loss = q_loss
        if gate is not None and self.edge_alpha > 0:
            # The frozen bootstrap cannot train the gate. Use TD advantage
            # on the replay action at fixed temperature, updating only W_g/b_g.
            logits = q_all.detach() / self.edge_alpha + gate[:, None] * data["log_prior"]
            policy = logits.masked_fill(~data["prior_support"], -torch.inf).log_softmax(dim=1)
            chosen = policy.gather(1, data["actions"][:, None]).squeeze(1)
            loss = loss - ((expected - current.detach()) * chosen).mean()
        auxiliary_loss = None
        if auxiliary_prediction is not None:
            valid = data["edge_queue_valid"][..., None]
            errors = (auxiliary_prediction - data["edge_queue_targets"]).square()
            auxiliary_loss = (errors * valid).sum() / (2 * valid.sum().clamp_min(1))
            loss = loss + self.edge_aux_weight * auxiliary_loss
        loss.backward()
        if self.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(network.parameters(), self.grad_clip_norm)
        self._optimizers[shard].step()
        self._state.train_calls[shard] += 1
        self._sync_target_if_due(shard)
        steps = sum(self._state.train_calls)
        metrics = {
            "loss": loss.detach(),
            "q_loss": q_loss.detach(),
            "q_mean": q_all.detach().mean(),
            "q_max": q_all.detach().max(),
            "target_q_mean": target_next_all.detach().mean(),
            "agent": shard,
            "steps": steps,
            "train_count": self._state.train_calls[shard],
            "target_sync_steps": self._state.target_sync_steps[shard],
            "cost_loss": None,
            "actor_loss": None,
            "cvar_est": None,
            "lam": None,
            "alpha": None,
            "entropy": None,
        }
        if auxiliary_loss is not None:
            metrics["edge_aux_loss"] = auxiliary_loss.detach()
        if gate is not None:
            metrics["mean_prior_gate"] = gate.detach().mean()
        if self.edge_alpha > 0:
            scale = self.edge_alpha
            if gate is not None:
                scale = (scale * gate.detach()[:, None]).clamp_min(1e-12)
            logits = (q_all.detach() / scale + data["log_prior"]).masked_fill(
                ~data["prior_support"], -torch.inf
            )
            log_policy = logits.log_softmax(dim=1)
            ratio = (log_policy - data["log_prior"]).masked_fill(~data["prior_support"], 0.0)
            metrics["edge_kl_mean"] = (log_policy.exp() * ratio).sum(dim=1).mean()
        self.last_metrics = metrics
        return _materialize_metrics(metrics) if materialize else metrics

    def _privileged_train_step(self, data: Mapping[str, Any], shard: int) -> dict[str, Any]:
        if shard != 0 or not self.privileged_critic:
            raise RuntimeError("privileged CTDE requires the shared agent-0 shard")
        torch = self.torch
        network = self._online[shard]
        critic = self._state.critic_online[0]
        critic_target = self._state.critic_target[0]
        network.train()
        critic.train()
        self._optimizers[shard].zero_grad(set_to_none=True)
        self._state.critic_optimizer.zero_grad(set_to_none=True)

        support = data["prior_support"]
        hidden, valid = network.encode(data["states"])
        valid = valid & support[:, 1:]
        actor_scores = network.score_edges(hidden, valid)
        auxiliary_prediction = None
        if self.edge_aux_weight > 0:
            auxiliary_prediction = network.auxiliary(hidden)

        critic_q = critic(data["privileged_states"])
        critic_taken = critic_q.gather(1, data["actions"][:, None]).squeeze(1)
        with torch.no_grad():
            next_critic_q = critic_target(data["privileged_next_states"])
            bootstrap = _kl_soft_value(
                next_critic_q,
                data["next_log_prior"],
                data["next_legal"],
                data["dones"],
                self.edge_alpha,
            )
            expected = data["rewards"] + self.gamma * bootstrap
            teacher_logits = (
                critic_q.detach() / self.edge_alpha + data["log_prior"]
            ).masked_fill(~support, -torch.inf)
            teacher_prob = teacher_logits.softmax(dim=1)
        critic_loss = torch.nn.functional.smooth_l1_loss(critic_taken, expected)

        actor_logits = (
            actor_scores / self.edge_alpha + data["log_prior"]
        ).masked_fill(~support, -torch.inf)
        actor_log_prob = actor_logits.log_softmax(dim=1).masked_fill(~support, 0.0)
        teacher_prob = teacher_prob.masked_fill(~support, 0.0)
        actor_loss = -(teacher_prob * actor_log_prob).sum(dim=1).mean()

        loss = critic_loss + actor_loss
        auxiliary_loss = None
        if auxiliary_prediction is not None:
            valid_aux = data["edge_queue_valid"][..., None]
            errors = (auxiliary_prediction - data["edge_queue_targets"]).square()
            auxiliary_loss = (errors * valid_aux).sum() / (2 * valid_aux.sum().clamp_min(1))
            loss = loss + self.edge_aux_weight * auxiliary_loss
        loss.backward()
        if self.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(network.parameters(), self.grad_clip_norm)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), self.grad_clip_norm)
        self._optimizers[shard].step()
        self._state.critic_optimizer.step()
        self._state.train_calls[shard] += 1
        self._sync_target_if_due(shard)

        steps = sum(self._state.train_calls)
        with torch.no_grad():
            safe_teacher = teacher_prob.clamp_min(1e-12)
            kl = (
                teacher_prob * (safe_teacher.log() - actor_log_prob)
            ).sum(dim=1).mean()
        metrics = {
            "loss": loss.detach(),
            "q_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "critic_loss": critic_loss.detach(),
            "q_mean": actor_scores.detach().mean(),
            "q_max": actor_scores.detach().max(),
            "critic_q_mean": critic_q.detach().mean(),
            "critic_q_max": critic_q.detach().max(),
            "target_q_mean": next_critic_q.detach().mean(),
            "privileged_kl_mean": kl,
            "agent": shard,
            "steps": steps,
            "train_count": self._state.train_calls[shard],
            "target_sync_steps": self._state.target_sync_steps[shard],
            "cost_loss": None,
            "cvar_est": None,
            "lam": None,
            "alpha": None,
            "entropy": None,
        }
        if auxiliary_loss is not None:
            metrics["edge_aux_loss"] = auxiliary_loss.detach()
        return metrics

    def edge_queue_probe(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Report held-out auxiliary accuracy without updating the checkpoint."""
        head = getattr(self._online[0], "auxiliary", None)
        if head is None:
            raise ValueError("edge_queue_probe requires a train-mode auxiliary checkpoint")
        data = self._to_batch(batch)
        torch = self.torch
        with torch.inference_mode():
            hidden, _ = self._online[0].encode(data["states"])
            valid = data["edge_queue_valid"]
            observed = data["edge_queue_targets"][valid].double()
            predicted = head(hidden)[valid].double()
            count = int(observed.shape[0])
            scores = [None, None]
            if count >= 2:
                squared_errors = (observed - predicted).square().sum(dim=0)
                total_variation = (observed - observed.mean(dim=0)).square().sum(dim=0)
                scores = [float(1 - error / total) if float(total) > 0 else None
                          for error, total in zip(squared_errors, total_variation, strict=True)]
        return {"edge_rows": count, "minimum_queue_r2": scores[0], "maximum_queue_r2": scores[1]}

    def train_step(self, batch: Mapping[str, Any], agent: int = 0) -> float:
        """Preserve the public scalar-loss API for existing callers."""

        metrics = self.train_step_metrics(batch, agent=agent, materialize=False)
        return float(metrics["loss"].detach().cpu().item())

    def greedy_actions(self, observations: Any, legal_masks: Any, sat_ids: Any = 0,
                       *, terminal: Any | None = None, dead_end_scores: Any | None = None) -> np.ndarray:
        from .models import edge_policy_actions, greedy_actions

        if self.observation == "edge_tree":
            values = observations
            if isinstance(values, self.torch.Tensor):
                values = values.detach().cpu().numpy()
            gate = None
            if self.edge_best or (self.edge_prior_gating and self.edge_alpha > 0):
                from .models import _as_legal_masks

                torch = self.torch
                with torch.inference_mode():
                    x = _as_tensor(values, torch, self.device, dtype=torch.float32)
                    if x.ndim != 2 or not len(x) or not bool(torch.isfinite(x).all()):
                        raise ValueError("expected finite non-empty edge observations")
                    self._sat_ids(sat_ids, len(x))
                    legal = _as_tensor(_as_legal_masks(legal_masks), torch, self.device)
                    if legal.shape != (len(x), 5):
                        raise ValueError("expected one legal mask per observation")
                    network = self._online[0]  # edge_tree requires shared scope
                    hidden, valid = network.encode(x)
                    valid = valid & legal[:, 1:]
                    if self.edge_prior_gating:
                        gate = network.prior_gate(hidden, valid).cpu().numpy()
                    q_values = network.score_edges(hidden, valid).cpu().numpy()
            else:
                q_values = self.q_values(observations, sat_ids)
            return edge_policy_actions(
                q_values, values, legal_masks, alpha=self.edge_alpha, gate=gate,
                dead_end_scores=dead_end_scores,
                dead_end_penalty=(self.config.get("dead_end_prior_penalty", 3.0)
                                  if self.config.get("dead_end_crankback_ttl_s", 0) > 0 else 0.0),
                floor=self.config["learning"]["model"]["edge_prior_floor"], terminal=terminal,
            )
        return greedy_actions(self.q_values(observations, sat_ids), legal_masks, terminal=terminal)

    def _checkpoint_options(self) -> dict[str, Any]:
        options = {
            "routing": self.routing,
            "policy_mode": self.policy_mode,
            "gamma": self.gamma,
            "target_update_interval": self.target_update_interval,
            "learning_rate": _LEARNING_RATE,
        }
        if self.grad_clip_norm > 0.0:
            options["grad_clip_norm"] = self.grad_clip_norm
        if self.privileged_critic:
            options["privileged_critic"] = True
            options["privileged_critic_hidden"] = self.privileged_critic_hidden
            options["privileged_critic_lr"] = self.privileged_critic_lr
        if self.observation == "edge_tree":
            for key in ("edge_recent_hops", "edge_pbrs_weight", "edge_delta_q"):
                if key in self.config["learning"]:
                    options[key] = self.config["learning"][key]
            options["edge_aux_weight"] = self.edge_aux_weight
            learning = self.config["learning"]
            options["edge_switch_penalty"] = learning["edge_switch_penalty"]
            if learning["edge_switch_detour_weight"] > 0:
                for key in ("edge_switch_detour_weight", "edge_switch_detour_norm_s"):
                    options[key] = learning[key]
            if self.config.get("dead_end_crankback_ttl_s", 0) > 0:
                for key in ("dead_end_crankback_ttl_s", "dead_end_crankback_capacity",
                            "dead_end_prior_penalty"):
                    options[key] = self.config[key]
        return options

    def _checkpoint_network_weights(self, networks: Any) -> Any:
        with self.torch.no_grad():
            return self.torch.stack(
                [network.flat_tensor().detach().cpu() for network in networks], dim=0
            ).contiguous()

    def _checkpoint_payload(self) -> dict[str, Any]:
        optimizers = (
            [optimizer.state_dict() for optimizer in self._state.optimizers]
            if self.mode == "train"
            else [None] * self._agent_count
        )
        payload = {
            "format": _CHECKPOINT_FORMAT,
            "satellites": self.satellites,
            "scope": self.scope,
            "observation": self.observation,
            "model": copy.deepcopy(_checkpoint_model(self.config)),
            "options": self._checkpoint_options(),
            "weights": self._checkpoint_network_weights(self._state.online),
            "target_weights": self._checkpoint_network_weights(self._state.target),
            "optimizers": copy.deepcopy(optimizers),
            "train_calls": list(self._state.train_calls),
            "target_sync_steps": list(self._state.target_sync_steps),
        }
        if self.observation == "edge_tree" and self.edge_aux_weight > 0:
            head = self._online[0].auxiliary
            payload["edge_auxiliary"] = (
                {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
                if head is not None else None
            )
        if self.privileged_critic:
            payload["critic_weights"] = self._checkpoint_network_weights(
                self._state.critic_online
            )
            payload["critic_target_weights"] = self._checkpoint_network_weights(
                self._state.critic_target
            )
            payload["critic_optimizer"] = (
                copy.deepcopy(self._state.critic_optimizer.state_dict())
                if self.mode == "train" and self._state.critic_optimizer is not None
                else None
            )
        return payload

    def save_checkpoint(self, path: str | Path) -> None:
        destination = Path(path)
        if not destination.parent.exists():
            raise FileNotFoundError(f"checkpoint parent does not exist: {destination.parent}")
        payload = self._checkpoint_payload()
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as stream:
                temporary_name = stream.name
                self.torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, destination)
            temporary_name = None
        finally:
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass

    @staticmethod
    def _checkpoint_scalar(value: Any, field: str, expected_type: type) -> Any:
        if type(value) is not expected_type:
            raise ValueError(f"checkpoint {field} has the wrong type")
        return value

    def _checkpoint_weights(self, value: Any, field: str) -> Any:
        if not isinstance(value, self.torch.Tensor):
            raise ValueError(f"checkpoint {field} must be a tensor")
        expected_shape = (self._agent_count, self.weight_stride)
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"checkpoint {field} must have shape {expected_shape}, "
                f"got {tuple(value.shape)}"
            )
        if value.dtype != self.torch.float32:
            raise ValueError(f"checkpoint {field} must be float32")
        if not bool(self.torch.isfinite(value).all()):
            raise ValueError(f"checkpoint {field} must be finite")
        return value

    def _checkpoint_critic_weights(self, value: Any, field: str) -> Any:
        if not isinstance(value, self.torch.Tensor):
            raise ValueError(f"checkpoint {field} must be a tensor")
        expected_shape = (1, self._critic_stride)
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"checkpoint {field} must have shape {expected_shape}, "
                f"got {tuple(value.shape)}"
            )
        if value.dtype != self.torch.float32:
            raise ValueError(f"checkpoint {field} must be float32")
        if not bool(self.torch.isfinite(value).all()):
            raise ValueError(f"checkpoint {field} must be finite")
        return value

    def _validate_checkpoint_common(self, payload: Mapping[str, Any]) -> None:
        source_satellites = self._checkpoint_scalar(payload["satellites"], "satellites", int)
        if source_satellites <= 0:
            raise ValueError("checkpoint satellites must be positive")
        if self.scope == "per_satellite" and source_satellites != self.satellites:
            raise ValueError(
                f"checkpoint satellites={source_satellites} does not match {self.satellites}"
            )
        for field, expected in (("scope", self.scope), ("observation", self.observation)):
            self._checkpoint_scalar(payload[field], field, type(expected))
            if payload[field] != expected:
                raise ValueError(
                    f"checkpoint {field}={payload[field]!r} does not match {expected!r}"
                )
        if not isinstance(payload["model"], Mapping):
            raise ValueError("checkpoint model metadata must be a mapping")
        model = payload["model"]
        expected_model = _checkpoint_model(self.config)
        if self.observation in ("gat", "edge_tree"):
            if dict(model) != expected_model:
                kind = "GAT" if self.observation == "gat" else "edge tree"
                raise ValueError(f"checkpoint {kind} observation semantics or model structure do not match")
        elif set(model) == _MODEL_FIELDS:
            if dict(model) != expected_model:
                raise ValueError("checkpoint model structure does not match the trainer")
        elif set(model) == _LEGACY_MODEL_FIELDS:
            # V1 pre-policy_mode checkpoints represent the original q_greedy
            # DDQN contract.  Do not infer any other policy mode.
            if self.policy_mode != "q_greedy":
                raise ValueError("legacy checkpoint cannot load into a non-q_greedy trainer")
            legacy_expected = {
                key: value for key, value in expected_model.items() if key in _LEGACY_MODEL_FIELDS
            }
            if dict(model) != legacy_expected:
                raise ValueError("checkpoint model structure does not match the trainer")
        else:
            raise ValueError("checkpoint model metadata fields do not match the model contract")

    def _load_payload(
        self, path: str | Path, *, legacy_warm_start: bool
    ) -> Mapping[str, Any]:
        try:
            payload = self.torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"cannot load checkpoint {path}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("checkpoint root must be a mapping")
        keys = set(payload)
        if payload.get("format") == _CHECKPOINT_FORMAT:
            expected_fields = _CHECKPOINT_FIELDS
        elif payload.get("format") == _CHECKPOINT_FORMAT_V1:
            expected_fields = _CHECKPOINT_FIELDS_V1
        else:
            raise ValueError(f"unsupported checkpoint format {payload.get('format')!r}")
        if self.observation == "edge_tree" and self.edge_aux_weight > 0:
            expected_fields = expected_fields | {"edge_auxiliary"}
        if self.privileged_critic:
            expected_fields = expected_fields | _PRIVILEGED_CHECKPOINT_FIELDS
        if keys != expected_fields:
            missing = sorted(expected_fields - keys)
            extra = sorted(keys - expected_fields)
            raise ValueError(f"checkpoint fields mismatch; missing={missing}, extra={extra}")
        self._validate_checkpoint_common(payload)
        self._checkpoint_weights(payload["weights"], "weights")
        if payload["format"] == _CHECKPOINT_FORMAT_V1:
            if self.mode == "train" and not legacy_warm_start:
                raise ValueError(
                    "v1 checkpoint is evaluation/warm-start only; pass "
                    "legacy_warm_start=True to initialize a fresh train continuation"
                )
            return payload

        options = payload["options"]
        if not isinstance(options, Mapping) or dict(options) != self._checkpoint_options():
            raise ValueError("checkpoint deployment options do not match the trainer")
        self._checkpoint_weights(payload["target_weights"], "target_weights")
        if self.privileged_critic:
            self._checkpoint_critic_weights(payload["critic_weights"], "critic_weights")
            self._checkpoint_critic_weights(
                payload["critic_target_weights"], "critic_target_weights"
            )
            critic_optimizer = payload["critic_optimizer"]
            if critic_optimizer is not None and not isinstance(critic_optimizer, Mapping):
                raise ValueError("checkpoint critic_optimizer must be a mapping or None")
            if (
                self.mode == "train"
                and critic_optimizer is None
                and not legacy_warm_start
            ):
                raise ValueError(
                    "train-mode checkpoint is missing critic optimizer state; pass "
                    "legacy_warm_start=True for an explicit frozen/v1 warm start"
                )
        optimizers = payload["optimizers"]
        if not isinstance(optimizers, list) or len(optimizers) != self._agent_count:
            raise ValueError("checkpoint optimizer table has the wrong length")
        mapping_count = sum(isinstance(item, Mapping) for item in optimizers)
        none_count = sum(item is None for item in optimizers)
        if not (
            (mapping_count == self._agent_count and none_count == 0)
            or (mapping_count == 0 and none_count == self._agent_count)
        ):
            raise ValueError(
                "checkpoint optimizer table must be all mappings or all None"
            )
        if self.mode == "train":
            if mapping_count == 0:
                if not legacy_warm_start:
                    raise ValueError(
                        "train-mode checkpoint is missing optimizer state; pass "
                        "legacy_warm_start=True for an explicit frozen/v1 warm start"
                    )
        for field in ("train_calls", "target_sync_steps"):
            values = payload[field]
            if not isinstance(values, list) or len(values) != self._agent_count:
                raise ValueError(f"checkpoint {field} has the wrong length")
            if any(type(value) is not int or value < 0 for value in values):
                raise ValueError(f"checkpoint {field} must contain nonnegative integers")
        if any(
            sync > calls
            for sync, calls in zip(
                payload["target_sync_steps"], payload["train_calls"], strict=True
            )
        ):
            raise ValueError("checkpoint target_sync_steps must not exceed train_calls")
        return payload

    def _restore_optimizer_state(self, optimizer: Any, state: Mapping[str, Any]) -> None:
        # torch.load_state_dict owns device policy.  In particular, moving Adam's
        # non-capturable step tensor to CUDA would reintroduce host synchronization.
        optimizer.load_state_dict(state)

    def load_checkpoint(
        self, path: str | Path, *, legacy_warm_start: bool = False
    ) -> None:
        """Restore a checkpoint atomically.

        V2 train checkpoints resume optimizer state and counters exactly.  V1
        checkpoints and V2 frozen-evaluation checkpoints load actor/target
        weights into a train-mode trainer only with ``legacy_warm_start=True``;
        that path intentionally starts a fresh optimizer and counters.  Frozen
        trainers accept either checkpoint kind but always keep executed update
        counters at zero.
        """

        payload = self._load_payload(path, legacy_warm_start=legacy_warm_start)
        rows = [payload["weights"][row].clone() for row in range(self._agent_count)]
        target_rows = (
            [payload["target_weights"][row].clone() for row in range(self._agent_count)]
            if payload["format"] == _CHECKPOINT_FORMAT
            else rows
        )
        online_candidates = []
        target_candidates = []
        for agent, (online_flat, target_flat) in enumerate(
            zip(rows, target_rows, strict=True)
        ):
            online = self._build_network(agent)
            target = self._build_network(agent, target=True)
            online.load_flat(online_flat)
            if self.mode == "train" and self.edge_aux_weight > 0:
                auxiliary = payload["edge_auxiliary"]
                if auxiliary is not None:
                    if not isinstance(auxiliary, Mapping) or any(
                        not isinstance(v, self.torch.Tensor) or not bool(v.isfinite().all())
                        for v in auxiliary.values()
                    ):
                        raise ValueError("invalid checkpoint edge auxiliary parameters")
                    online.auxiliary.load_state_dict(auxiliary)
                elif not legacy_warm_start:
                    raise ValueError("train checkpoint is missing edge auxiliary parameters")
            target.load_flat(target_flat)
            online.to(self.device)
            target.to(self.device)
            online_candidates.append(online)
            target_candidates.append(target)
        critic_online_candidates = []
        critic_target_candidates = []
        if self.privileged_critic:
            critic_rows = payload["critic_weights"]
            critic_target_rows = payload["critic_target_weights"]
            for agent in range(self._agent_count):
                online = self._build_critic_network(agent)
                target = self._build_critic_network(agent)
                online.load_flat(critic_rows[agent])
                target.load_flat(critic_target_rows[agent])
                online.to(self.device)
                target.to(self.device)
                critic_online_candidates.append(online)
                critic_target_candidates.append(target)
        # ModuleLists, optimizers, and counters are built off-live.  The final
        # reference assignment is the only mutation after every check passes.
        prepared = self._prepare_state(
            online_candidates,
            target_candidates,
            critic_online_candidates,
            critic_target_candidates,
        )
        if payload["format"] == _CHECKPOINT_FORMAT and self.mode == "train":
            optimizer_table = payload["optimizers"]
            actor_exact = all(isinstance(item, Mapping) for item in optimizer_table)
            critic_exact = (
                not self.privileged_critic
                or isinstance(payload["critic_optimizer"], Mapping)
            )
            if actor_exact and critic_exact:
                for optimizer, optimizer_state in zip(
                    prepared.optimizers, optimizer_table, strict=True
                ):
                    self._restore_optimizer_state(optimizer, optimizer_state)
                if self.privileged_critic:
                    self._restore_optimizer_state(
                        prepared.critic_optimizer, payload["critic_optimizer"]
                    )
                prepared.train_calls = list(payload["train_calls"])
                prepared.target_sync_steps = list(payload["target_sync_steps"])
        self._state = prepared


class PrimalCVaRTrainer:
    """Runner-facing adapter for the V2-F PRIMAL-CVaR implementation.

    The implementation lives in ``leo_fast.primal_trainer`` and owns the SAC,
    IQN, CVaR, and dual-update internals.  This adapter freezes the control
    plane consumed by ``TrainingRunner`` and delegates the full trainer ABI.
    Missing implementation code is an explicit construction error, never a
    DDQN fallback.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | BoundConfig,
        *,
        device: str = "cpu",
    ):
        try:
            from . import primal_trainer
        except ImportError as exc:  # pragma: no cover - integration dependency
            raise RuntimeError(
                "PRIMAL integration requires leo_fast.primal_trainer with "
                "PrimalCVaRTrainer(config, *, device='cpu')"
            ) from exc
        implementation = getattr(primal_trainer, "PrimalCVaRTrainer", None)
        if implementation is None:
            raise RuntimeError(
                "leo_fast.primal_trainer is missing PrimalCVaRTrainer"
            )
        if implementation is type(self):
            raise RuntimeError("leo_fast.primal_trainer recursively exports the adapter")
        # BoundConfig already owns the validated mapping. Raw mappings are passed
        # through unchanged so the PRIMAL implementation performs validation once.
        self._impl = implementation(config, device=device)
        normalized = getattr(self._impl, "config", None)
        if not isinstance(normalized, Mapping):
            raise TypeError("PRIMAL trainer must expose its validated config mapping")
        expected = {
            "batch_size": normalized["learning"]["batch_size"],
            "scope": normalized["learning"]["model"]["scope"],
            "mode": normalized["learning"]["mode"],
        }
        for name, value in expected.items():
            actual = getattr(self._impl, name, None)
            if actual != value:
                raise ValueError(
                    f"PRIMAL trainer {name}={actual!r} does not match config {value!r}"
                )
        for name in ("train_step", "export_flat_weights", "save_checkpoint", "load_checkpoint"):
            if not callable(getattr(self._impl, name, None)):
                raise TypeError(f"PRIMAL trainer is missing callable {name}")

    @property
    def batch_size(self) -> int:
        return self._impl.batch_size

    @property
    def scope(self) -> str:
        return self._impl.scope

    @property
    def mode(self) -> str:
        return self._impl.mode

    def _canonical_metrics(self, loss: float) -> dict[str, Any]:
        raw = getattr(self._impl, "last_metrics", {})
        metrics = dict(raw) if isinstance(raw, Mapping) else {}

        def first(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in metrics:
                    return metrics[name]
            return default

        steps = first("steps", "train_count", default=None)
        if steps is None:
            try:
                steps = sum(self._impl.train_counts)
            except (AttributeError, TypeError):
                steps = None
        lam_default = getattr(self._impl, "cvarlambda", None)
        alpha_default = getattr(self._impl, "alpha", None)
        metrics.update(
            {
                "loss": loss,
                "q_loss": first("q_loss", "reward_critic_loss", default=loss),
                "cost_loss": first("cost_loss", "cost_iqn_loss"),
                "actor_loss": first("actor_loss"),
                "cvar_est": first("cvar_est", "cvar_cost"),
                "lam": first("lam", "lambda", default=lam_default),
                "alpha": first("alpha", default=alpha_default),
                "entropy": first("entropy"),
                "steps": steps,
            }
        )
        metrics.setdefault("q_mean", None)
        metrics.setdefault("q_max", None)
        metrics.setdefault("target_q_mean", None)
        metrics.setdefault("agent", 0)
        self._impl.last_metrics = metrics
        return metrics

    def train_step_metrics(
        self,
        batch: Mapping[str, Any],
        agent: int = 0,
        *,
        materialize: bool = True,
    ) -> dict[str, Any]:
        loss = self._impl.train_step(batch, agent=agent)
        metrics = self._canonical_metrics(float(loss))
        return _materialize_metrics(metrics) if materialize else metrics

    def train_step(self, batch: Mapping[str, Any], agent: int = 0) -> float:
        return self._impl.train_step(batch, agent=agent)

    def export_flat_weights(self, sat_ids: Sequence[int] | None = None) -> np.ndarray:
        return self._impl.export_flat_weights(sat_ids)

    def save_checkpoint(self, path: str | Path) -> None:
        return self._impl.save_checkpoint(path)

    def load_checkpoint(self, path: str | Path) -> None:
        return self._impl.load_checkpoint(path)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._impl, name)


DDQNTrainer = PyTorchDDQNTrainer


__all__ = ["DDQNTrainer", "PrimalCVaRTrainer", "PyTorchDDQNTrainer"]
