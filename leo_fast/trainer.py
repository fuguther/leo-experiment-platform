"""Double-DQN trainer and complete-table checkpoint boundary."""
from __future__ import annotations

import copy
import math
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
        # V2.7 exploration modules only appear when they leave the frozen
        # 3826ab3 defaults, so default checkpoints keep their exact metadata.
        if model.get("edge_kl_ood_gate", 1.0) != 1.0:
            metadata["edge_kl_ood_gate"] = model["edge_kl_ood_gate"]
        if model.get("edge_robust_agg", False):
            metadata["edge_robust_agg"] = True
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


def _kl_soft_value(q: Any, log_prior: Any, legal: Any, dones: Any, alpha: float,
                   gate: Any | None = None):
    """KL-regularized soft value with a finite terminal row before logsumexp.

    ``gate is None`` is the frozen 3826ab3 formula, bit for bit.  A non-None
    ``gate`` scales the prior log-probabilities per transition with the OOD gate
    ``g`` computed from the same observations.
    """
    torch = _torch()
    if gate is None:
        logits = (q / alpha + log_prior).masked_fill(~legal, -torch.inf)
    else:
        logits = (q / alpha + gate[:, None] * log_prior).masked_fill(~legal, -torch.inf)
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
        self.edge_alpha = float(model.get("edge_kl_alpha", 0))
        self.edge_aux_weight = float(learning.get("edge_aux_weight", 0))
        # V2.7 exploration modules.  Their defaults (gate 1.0, baseline
        # aggregation, tau 0, beta 0) reproduce 3826ab3 exactly.
        self.edge_kl_ood_gate = float(model.get("edge_kl_ood_gate", 1.0))
        self.edge_robust_agg = bool(model.get("edge_robust_agg", False))
        self.edge_munchausen_tau = float(learning.get("edge_munchausen_tau", 0.0))
        self.edge_popart_beta = float(learning.get("edge_popart_beta", 0.0))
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
        self.edge_row_width = self._edge_layout_width()
        self._popart = self.observation == "edge_tree" and self.edge_popart_beta > 0.0
        if self._popart:
            self._popart_mu = [
                self.torch.zeros((), dtype=self.torch.float32, device=self.device)
                for _ in range(self._agent_count)
            ]
            self._popart_sigma = [
                self.torch.ones((), dtype=self.torch.float32, device=self.device)
                for _ in range(self._agent_count)
            ]
        self._network_class, self._input_width = self._network_type()
        self._stride: int | None = None
        self._state = self._prepare_state(*self._new_network_sets())

    def _edge_layout_width(self) -> int | None:
        """Row width for edge_tree observations, or ``None`` for other kinds."""

        if self.observation != "edge_tree":
            return None
        from . import models as edge_models

        if not self.edge_robust_agg:
            return edge_models.EDGE_ROW_WIDTH
        try:
            return edge_models.EDGE_ROW_WIDTH_ROBUST
        except AttributeError as exc:
            raise RuntimeError(
                "edge_robust_agg requires leo_fast.models.EDGE_ROW_WIDTH_ROBUST"
            ) from exc

    def _ood_gate_values(self, observations: Any) -> Any | None:
        """Per-transition OOD gate, or ``None`` for the default full prior."""

        if self.edge_kl_ood_gate == 1.0:
            return None
        from .models import edge_ood_gate_values

        return edge_ood_gate_values(
            observations,
            row_width=self.edge_row_width,
            ood_gate=self.edge_kl_ood_gate,
        )

    @staticmethod
    def _to_real_q(values: Any, mu: Any, sigma: Any) -> Any:
        """Map normalized score-layer outputs to real Q.

        Action 0 (deliver) is not emitted by the score layer: ``score_edges``
        hard-codes it to the zero reference, and the folded export leaves it
        zero as well.  Only the four edge scores participate in the PopArt
        affine map, which keeps every deployed Q entry invariant.
        """

        torch = _torch()
        edges = sigma * values[..., 1:] + mu
        return torch.cat((values[..., :1], edges), dim=-1)

    def _network_type(self):
        from .models import EdgeTreeQNetwork, GATQNetwork, MLPQNetwork, observation_width

        if self.observation == "edge_tree":
            return EdgeTreeQNetwork, observation_width(
                self.observation, robust_agg=self.edge_robust_agg
            )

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
                robust=self.edge_robust_agg,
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
        return online, target

    def _prepare_state(self, online: list[Any], target: list[Any]) -> _TrainerState:
        if len(online) != self._agent_count or len(target) != self._agent_count:
            raise RuntimeError("prepared state does not contain one shard per agent")
        torch = self.torch
        online_modules = torch.nn.ModuleList(online)
        target_modules = torch.nn.ModuleList(target)
        optimizers = []
        if self.mode == "train":
            optimizers = [
                torch.optim.Adam(network.parameters(), lr=_LEARNING_RATE)
                for network in online_modules
            ]
        return _TrainerState(
            online=online_modules,
            target=target_modules,
            optimizers=optimizers,
            train_calls=[0] * self._agent_count,
            target_sync_steps=[0] * self._agent_count,
        )

    def _sync_target_if_due(self, agent: int) -> bool:
        calls = self._state.train_calls[agent]
        last_sync = self._state.target_sync_steps[agent]
        if calls - last_sync < _TARGET_UPDATE_INTERVAL:
            return False
        with self.torch.no_grad():
            self._target[agent].load_flat(self._online[agent].flat_tensor().detach())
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
                values = self._online[0](x)
                if self._popart:
                    # PopArt keeps the score layer in normalized units; the
                    # public q_values API always returns real Q.
                    values = self._to_real_q(
                        values, self._popart_mu[0], self._popart_sigma[0]
                    )
                output[:] = values
            else:
                for agent in np.unique(ids):
                    rows = torch.as_tensor(np.flatnonzero(ids == agent), device=self.device)
                    values = self._online[int(agent)](x[rows])
                    if self._popart:
                        values = self._to_real_q(
                            values,
                            self._popart_mu[int(agent)],
                            self._popart_sigma[int(agent)],
                        )
                    output[rows] = values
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

    @staticmethod
    def _score_layer_offsets(network: Any) -> tuple[int, int]:
        """Flat offsets of ``score.weight`` and ``score.bias`` in the ABI."""

        offset = 0
        weight_offset = bias_offset = -1
        for name, shape in network.flat_shapes():
            if name == "score.weight":
                weight_offset = offset
            elif name == "score.bias":
                bias_offset = offset
            offset += math.prod(shape)
        if weight_offset < 0 or bias_offset < 0:
            raise RuntimeError("network flat ABI does not expose a scalar score layer")
        return weight_offset, bias_offset

    def _folded_flat(self, agent: int) -> Any:
        """Online weights with the PopArt statistics folded into the score layer."""

        torch = self.torch
        flat = self._online[agent].flat_tensor().detach().to(
            device=torch.device("cpu"), dtype=torch.float32
        ).clone()
        if not self._popart:
            return flat
        mu = self._popart_mu[agent].detach().to(device=torch.device("cpu"), dtype=torch.float32)
        sigma = self._popart_sigma[agent].detach().to(
            device=torch.device("cpu"), dtype=torch.float32
        )
        weight_offset, bias_offset = self._score_layer_offsets(self._online[agent])
        weight_count = int(self._online[agent].score.weight.numel())
        bias_count = int(self._online[agent].score.bias.numel())
        flat[weight_offset : weight_offset + weight_count] *= sigma
        flat[bias_offset : bias_offset + bias_count] = (
            sigma * flat[bias_offset : bias_offset + bias_count] + mu
        )
        return flat

    def _unfolded_flat(self, agent: int, flat: Any) -> Any:
        """Convert score-layer-folded weights back to normalized units."""

        if not self._popart:
            return flat
        torch = self.torch
        unfolded = flat.clone()
        mu = self._popart_mu[agent].detach().to(device=torch.device("cpu"), dtype=torch.float32)
        sigma = self._popart_sigma[agent].detach().to(
            device=torch.device("cpu"), dtype=torch.float32
        )
        weight_offset, bias_offset = self._score_layer_offsets(self._online[agent])
        weight_count = int(self._online[agent].score.weight.numel())
        bias_count = int(self._online[agent].score.bias.numel())
        unfolded[weight_offset : weight_offset + weight_count] /= sigma
        unfolded[bias_offset : bias_offset + bias_count] = (
            unfolded[bias_offset : bias_offset + bias_count] - mu
        ) / sigma
        return unfolded

    def export_flat_weights(self, sat_ids: Sequence[int] | None = None) -> np.ndarray:
        rows = self._weight_rows(sat_ids)
        torch = self.torch
        with torch.no_grad():
            flat = torch.stack(
                [self._folded_flat(agent) for agent in rows], dim=0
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
            candidate.load_flat(self._unfolded_flat(agent, flat).to(self.device))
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
                    if key == "log_prior":
                        valid = valid & (~support[:, 0]).all() & (
                            (~support[:, 1:]) | (states[:, ::self.edge_row_width] != 0)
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
        torch = self.torch
        network = self._online[shard]
        target = self._target[shard]
        network.train()
        self._optimizers[shard].zero_grad(set_to_none=True)
        popart = self._popart
        mu = self._popart_mu[shard] if popart else None
        sigma = self._popart_sigma[shard] if popart else None
        auxiliary_prediction = None
        hidden = None
        q_all = None
        if not popart:
            # Frozen 3826ab3 order: the online forward precedes the target pass.
            if self.edge_aux_weight > 0:
                hidden, valid = network.encode(data["states"])
                q_all = network.score_edges(hidden, valid)
                auxiliary_prediction = network.auxiliary(hidden)
            else:
                q_all = network(data["states"])
            current = q_all.gather(1, data["actions"][:, None]).squeeze(1)
        elif self.edge_aux_weight > 0:
            # The score layer is rescaled below; encode first and score after so
            # autograd never sees a modified parameter between forward passes.
            hidden, valid = network.encode(data["states"])
        munchausen_bonus = None
        sigma_new = None
        with torch.no_grad():
            target_next_all = target(data["next_states"])
            legal = data["next_legal"]
            # PopArt keeps the score layer in normalized units; Bellman targets,
            # including the KL soft value, are always real-Q quantities.
            target_values = (
                self._to_real_q(target_next_all, mu, sigma) if popart else target_next_all
            )
            if self.edge_alpha > 0:
                gate_next = self._ood_gate_values(data["next_states"])
                bootstrap = _kl_soft_value(target_values, data["next_log_prior"],
                                           legal, data["dones"], self.edge_alpha,
                                           gate=gate_next)
            else:
                online_next = network(data["next_states"])
                masked_next = online_next.masked_fill(~legal, -torch.inf)
                next_actions = masked_next.argmax(dim=1)
                next_actions = torch.where(legal.any(dim=1), next_actions, torch.zeros_like(next_actions))
                target_next = target_values.gather(1, next_actions[:, None]).squeeze(1)
                bootstrap = torch.where(data["dones"], torch.zeros_like(target_next), target_next)
            expected = data["rewards"] + self.gamma * bootstrap
            if self.edge_munchausen_tau > 0.0:
                # D-MOMD needs one extra target forward on the current states.
                munchausen_bonus = self._munchausen_bonus(
                    shard, data["states"], data["log_prior"], data["actions"], mu, sigma
                )
                expected = expected + self.edge_munchausen_tau * munchausen_bonus
        td = expected.detach()
        if popart:
            mu_new, sigma_new, _ratio = self._popart_step(shard, td, mu, sigma)
            if self.edge_aux_weight > 0:
                q_all = network.score_edges(hidden, valid)
                auxiliary_prediction = network.auxiliary(hidden)
            else:
                q_all = network(data["states"])
            current = q_all.gather(1, data["actions"][:, None]).squeeze(1)
            normalized_target = (td - mu_new) / sigma_new
        else:
            normalized_target = td
        q_loss = torch.nn.functional.smooth_l1_loss(current, normalized_target)
        loss = q_loss
        auxiliary_loss = None
        if auxiliary_prediction is not None:
            valid = data["edge_queue_valid"][..., None]
            errors = (auxiliary_prediction - data["edge_queue_targets"]).square()
            auxiliary_loss = (errors * valid).sum() / (2 * valid.sum().clamp_min(1))
            loss = loss + self.edge_aux_weight * auxiliary_loss
        loss.backward()
        self._optimizers[shard].step()
        self._state.train_calls[shard] += 1
        self._sync_target_if_due(shard)
        steps = sum(self._state.train_calls)
        reported_q = q_all.detach()
        reported_target = target_next_all.detach()
        if popart:
            # q_all was evaluated after the rescale; the target table predates it.
            reported_q = self._to_real_q(reported_q, mu_new, sigma_new)
            reported_target = self._to_real_q(reported_target, mu, sigma)
        metrics = {
            "loss": loss.detach(),
            "q_loss": q_loss.detach(),
            "q_mean": reported_q.mean(),
            "q_max": reported_q.max(),
            "target_q_mean": reported_target.mean(),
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
        if self.edge_alpha > 0:
            # Match InferenceEngine::choose: the diagnostic prior is gated by
            # the same per-state g, and the ratio uses that gated prior.  With
            # the default gate this is the frozen baseline expression.
            gate_states = self._ood_gate_values(data["states"])
            if gate_states is None:
                prior_logits = data["log_prior"]
            else:
                prior_logits = gate_states[:, None] * data["log_prior"]
            logits = (reported_q / self.edge_alpha + prior_logits).masked_fill(
                ~data["prior_support"], -torch.inf
            )
            log_policy = logits.log_softmax(dim=1)
            kl_ratio = (log_policy - prior_logits).masked_fill(~data["prior_support"], 0.0)
            metrics["edge_kl_mean"] = (log_policy.exp() * kl_ratio).sum(dim=1).mean()
        if munchausen_bonus is not None:
            metrics["edge_munchausen_mean"] = munchausen_bonus.detach().mean()
        if sigma_new is not None:
            metrics["edge_popart_sigma"] = sigma_new.detach()
        self.last_metrics = metrics
        return _materialize_metrics(metrics) if materialize else metrics

    def _munchausen_bonus(self, shard: int, states: Any, log_prior: Any, actions: Any,
                          mu: Any, sigma: Any) -> Any:
        """D-MOMD prior log-probability bonus for the executed edge actions."""

        torch = self.torch
        target_q = self._target[shard](states)
        if self._popart:
            target_q = self._to_real_q(target_q, mu, sigma)
        rows = states.reshape(-1, 4, self.edge_row_width)
        valid = rows[..., 0] != 0
        logits = target_q[:, 1:] / self.edge_alpha
        gate = self._ood_gate_values(states)
        if gate is None:
            logits = logits + log_prior[:, 1:]
        else:
            logits = logits + gate[:, None] * log_prior[:, 1:]
        logits = logits.masked_fill(~valid, -torch.inf)
        log_policy = logits.log_softmax(dim=1)
        chosen = (actions - 1)[:, None]
        bonus = log_policy.gather(1, chosen).squeeze(1).clamp_min(-10.0)
        # Rows without a live edge have an all -inf softmax; use the floor.
        return torch.where(valid.any(dim=1), bonus, torch.full_like(bonus, -10.0))

    def _popart_step(self, shard: int, td: Any, mu: Any, sigma: Any):
        """Apply the PopArt statistics EMA and preserve the real-Q mapping."""

        torch = self.torch
        beta = self.edge_popart_beta
        mu_new = (1.0 - beta) * mu + beta * td.mean()
        variance = (1.0 - beta) * sigma.square() + beta * td.var(unbiased=False)
        sigma_new = variance.sqrt().clamp_min(1e-3)
        ratio = sigma / sigma_new
        with torch.no_grad():
            for network in (self._online[shard], self._target[shard]):
                score = network.score
                score.weight.mul_(ratio)
                score.bias.copy_((sigma * score.bias + mu - mu_new) / sigma_new)
            if self.mode == "train":
                state = self._optimizers[shard].state
                for parameter in (self._online[shard].score.weight,
                                  self._online[shard].score.bias):
                    entry = state.get(parameter)
                    if entry is not None and "exp_avg" in entry:
                        entry["exp_avg"].mul_(ratio)
                        entry["exp_avg_sq"].mul_(ratio.square())
        self._popart_mu[shard] = mu_new
        self._popart_sigma[shard] = sigma_new
        return mu_new, sigma_new, ratio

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
                       *, terminal: Any | None = None) -> np.ndarray:
        from .models import edge_policy_actions, greedy_actions

        q_values = self.q_values(observations, sat_ids)
        if self.observation == "edge_tree":
            values = observations
            if isinstance(values, self.torch.Tensor):
                values = values.detach().cpu().numpy()
            return edge_policy_actions(
                q_values, values, legal_masks, alpha=self.edge_alpha,
                floor=self.config["learning"]["model"]["edge_prior_floor"], terminal=terminal,
                robust_agg=self.edge_robust_agg, ood_gate=self.edge_kl_ood_gate,
            )
        return greedy_actions(q_values, legal_masks, terminal=terminal)

    def _checkpoint_options(self) -> dict[str, Any]:
        options = {
            "routing": self.routing,
            "policy_mode": self.policy_mode,
            "gamma": self.gamma,
            "target_update_interval": _TARGET_UPDATE_INTERVAL,
            "learning_rate": _LEARNING_RATE,
        }
        if self.observation == "edge_tree":
            options["edge_aux_weight"] = self.edge_aux_weight
            options["edge_switch_penalty"] = self.config["learning"]["edge_switch_penalty"]
            # V2.7 modules are recorded only when enabled, so default
            # checkpoints keep the exact 3826ab3 options set.
            if self.edge_munchausen_tau > 0.0:
                options["edge_munchausen_tau"] = self.edge_munchausen_tau
            if self.edge_popart_beta > 0.0:
                options["edge_popart_beta"] = self.edge_popart_beta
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
        if self._popart:
            # The stored weights stay in normalized score units; ``popart``
            # restores the statistics that interpret them.
            payload["popart"] = {
                "mu": self.torch.stack([value.detach().cpu() for value in self._popart_mu]),
                "sigma": self.torch.stack([value.detach().cpu() for value in self._popart_sigma]),
            }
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
        if self._popart and payload.get("format") == _CHECKPOINT_FORMAT:
            expected_fields = expected_fields | {"popart"}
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

    def _checkpoint_popart(self, value: Any) -> tuple[Any, Any]:
        """Validate the optional PopArt ``mu``/``sigma`` checkpoint tensors."""

        if not isinstance(value, Mapping) or set(value) != {"mu", "sigma"}:
            raise ValueError("checkpoint popart must contain exactly mu and sigma")
        tensors = []
        for field in ("mu", "sigma"):
            tensor = value[field]
            if not isinstance(tensor, self.torch.Tensor):
                raise ValueError(f"checkpoint popart.{field} must be a tensor")
            expected_shape = (self._agent_count,)
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"checkpoint popart.{field} must have shape {expected_shape}, "
                    f"got {tuple(tensor.shape)}"
                )
            if tensor.dtype != self.torch.float32:
                raise ValueError(f"checkpoint popart.{field} must be float32")
            if not bool(self.torch.isfinite(tensor).all()):
                raise ValueError(f"checkpoint popart.{field} must be finite")
            tensors.append(tensor)
        mu, sigma = tensors
        if bool((sigma < 1e-3).any()):
            raise ValueError("checkpoint popart.sigma must be >= 1e-3")
        return mu, sigma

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
        popart_state = None
        if self._popart:
            if payload["format"] == _CHECKPOINT_FORMAT:
                popart_mu, popart_sigma = self._checkpoint_popart(payload["popart"])
                popart_state = (
                    [
                        popart_mu[index].detach().to(self.device).clone()
                        for index in range(self._agent_count)
                    ],
                    [
                        popart_sigma[index].detach().to(self.device).clone()
                        for index in range(self._agent_count)
                    ],
                )
            else:
                # V1 checkpoints predate PopArt and store real-Q weights, so the
                # identity normalization interprets them exactly.
                popart_state = (
                    [
                        self.torch.zeros((), dtype=self.torch.float32, device=self.device)
                        for _ in range(self._agent_count)
                    ],
                    [
                        self.torch.ones((), dtype=self.torch.float32, device=self.device)
                        for _ in range(self._agent_count)
                    ],
                )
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
        # ModuleLists, optimizers, and counters are built off-live.  The final
        # reference assignment is the only mutation after every check passes.
        prepared = self._prepare_state(online_candidates, target_candidates)
        if payload["format"] == _CHECKPOINT_FORMAT and self.mode == "train":
            optimizer_table = payload["optimizers"]
            exact_resume = all(isinstance(item, Mapping) for item in optimizer_table)
            if exact_resume:
                for optimizer, optimizer_state in zip(
                    prepared.optimizers, optimizer_table, strict=True
                ):
                    self._restore_optimizer_state(optimizer, optimizer_state)
                prepared.train_calls = list(payload["train_calls"])
                prepared.target_sync_steps = list(payload["target_sync_steps"])
        # The stored weights are in normalized score units, so the statistics
        # are restored before the new weight set becomes live.
        if popart_state is not None:
            self._popart_mu, self._popart_sigma = popart_state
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
