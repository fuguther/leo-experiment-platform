"""Discrete SAC / IQN-CVaR trainer for the PRIMAL-CVaR policy.

The public surface intentionally mirrors ``PyTorchDDQNTrainer`` for the
methods consumed by ``leo_fast.runner.train_until_done`` and
``TrainingRunner``.  The exported actor tensor is a raw five-action logit-MLP
in exactly the C++ ``stochastic_logits`` flat ABI (W1,b1,W2,b2,W3,b3; or the
documented GAT flat ABI).

Replay contract (the current native dictionary plus ``costs``)::

    states       [N, observation_width] float32
    next_states  [N, observation_width] float32
    rewards      [N] float32
    actions      [N] uint8/int
    dones        [N] bool/uint8
    next_legal   [N, 5] bool/uint8
    legal        [N, 5] bool/uint8  # optional current-state mask
    costs        [N] float32  # native wait_s / learning.cost_norm_s

When the native replay batch includes the current-state ``legal`` mask, policy
improvement acts on the sampled current states with their current masks,
including single-hop terminal transitions.  Legacy synthetic batches without
``legal`` keep the next-state non-terminal fallback.  Bellman bootstrap still
uses ``next_states`` and ``next_legal`` only.

The cost critic is a 64-quantile IQN.  It samples quantile levels and predicts
one cost quantile for every action.  The actor is penalized by the upper-tail
CVaR of that distribution, and a projected dual variable enforces
CVaR(cost) <= learning.primal.cost_limit.  Alpha and lambda are updated
automatically from data; neither is a fixed magic constant after construction.

Configuration boundary
-----------------------
``PrimalCVaRTrainer`` accepts a raw mapping or a pre-normalized ``BoundConfig``.
A raw mapping is validated exactly once by ``leo_fast.config.validate_config``;
a ``BoundConfig`` is reused verbatim.  The central config is the single source
of PRIMAL defaults and schema; the trainer never re-applies defaults, renames
fields, or accepts synonym keys.
"""

from __future__ import annotations

import copy
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from leo_fast.config import (
    GAT_OBSERVATION_SEMANTICS,
    ORIGIN_QUEUE_OBSERVATION_SEMANTICS,
    BoundConfig,
    ConfigError,
    validate_config,
)
from leo_fast.models import N_ACTIONS, build_network, observation_width


_CHECKPOINT_FORMAT = "leo-fast-primal-cvar-v2"
_LEGACY_CHECKPOINT_FORMAT = "leo-fast-primal-cvar-v1"
_CHECKPOINT_FIELDS = frozenset(
    {
        "format",
        "satellites",
        "scope",
        "observation",
        "model",
        "primal",
        "cost_norm_s",
        "actor_weights",
        "modules",
        "optimizers",
        "log_alpha",
        "lambda",
        "train_calls",
        "quantile_rng",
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
_MODULE_NAMES = (
    "actors",
    "reward_1",
    "reward_2",
    "target_reward_1",
    "target_reward_2",
    "cost",
    "target_cost",
)


def _field(mapping: Any, key: str, path: str) -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping:
        raise ConfigError(f"normalized config is missing {path}")
    return mapping[key]


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path} must be a mapping")
    return value


def _normalized_config(config: Mapping[str, Any] | BoundConfig) -> Mapping[str, Any]:
    """Return the one centrally validated configuration mapping.

    A ``BoundConfig`` already carries the output of ``config.validate_config``
    and is reused verbatim.  A raw mapping is sent through the central boundary
    exactly once.  This module never re-applies defaults, renames fields, or
    accepts synonym keys.
    """

    if isinstance(config, BoundConfig):
        normalized = config.normalized
    elif isinstance(config, Mapping):
        normalized = validate_config(config)
    else:
        raise ConfigError("config must be a mapping or BoundConfig")
    if not isinstance(normalized, Mapping):
        raise ConfigError("normalized config must be a mapping")
    return normalized


def _checkpoint_model(config: Mapping[str, Any]) -> dict[str, Any]:
    model = config["learning"]["model"]
    metadata = {field: model[field] for field in _MODEL_FIELDS}
    if model["observation"] == "gat":
        metadata["gat_layers"] = model["gat_layers"]
        metadata["observation_semantics"] = GAT_OBSERVATION_SEMANTICS
    elif model["observation"] in ("flat_mean", "neighbor_1hop"):
        metadata["observation_semantics"] = ORIGIN_QUEUE_OBSERVATION_SEMANTICS
    return metadata


def _checkpoint_model_matches(
    source: Mapping[str, Any], target: Mapping[str, Any], *, mode: str
) -> bool:
    """Model metadata compatibility for checkpoint loading.

    Trained checkpoints are stochastic-logits checkpoints.  A frozen evaluator
    may explicitly request the native ``q_greedy`` deployment override, so that
    one policy-mode transition is allowed.  Every other model field must still
    match exactly; no other mismatch is accepted.
    """
    if source.keys() != target.keys():
        return False
    if dict(source) == dict(target):
        return True
    if (
        mode == "frozen"
        and source["policy_mode"] == "stochastic_logits"
        and target["policy_mode"] == "q_greedy"
    ):
        return all(
            source[field] == target[field]
            for field in target
            if field != "policy_mode"
        )
    return False


def _copy_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu().clone()
        elif isinstance(value, Mapping):
            result[key] = _copy_state_dict(value)
        elif isinstance(value, list):
            result[key] = [
                _copy_state_dict(item) if isinstance(item, Mapping) else item for item in value
            ]
        else:
            result[key] = copy.deepcopy(value)
    return result


class QuantileCostCritic(nn.Module):
    """IQN-style cost critic with 64 sampled quantiles per action."""

    def __init__(
        self,
        observation: str,
        hidden1: int,
        hidden2: int,
        gat_hidden: int,
        gat_heads: int,
        *,
        quantile_embedding_dim: int,
        seed: int,
        quantile_head_mode: str = "additive",
        gat_layers: int = 1,
    ):
        super().__init__()
        self.observation = observation
        self.quantile_embedding_dim = int(quantile_embedding_dim)
        self.encoder = build_network(
            observation, hidden1, hidden2, gat_hidden, gat_heads, seed=seed,
            gat_layers=gat_layers,
        )
        # The encoder's Q head is not used by the IQN head.  Do not allocate a
        # second observation encoder and do not train dead parameters.
        self.encoder.w3.requires_grad_(False)
        self.encoder.b3.requires_grad_(False)
        self.quantile_head_mode = quantile_head_mode
        if quantile_head_mode == "multiplicative":
            self.quantile_projection = nn.Linear(self.quantile_embedding_dim, hidden2)
            self.quantile_hidden = nn.Linear(hidden2, hidden2)
            self.quantile_head = nn.Linear(hidden2, N_ACTIONS)
            layers = (self.quantile_projection, self.quantile_hidden, self.quantile_head)
        elif quantile_head_mode == "additive":
            self.quantile_head = nn.Linear(hidden2 + self.quantile_embedding_dim, N_ACTIONS)
            layers = (self.quantile_head,)
        else:
            raise ValueError("invalid quantile_head_mode")
        generator = torch.Generator(device="cpu")
        generator.manual_seed((seed ^ 0x5DEECE66D) & ((1 << 63) - 1))
        with torch.no_grad():
            for layer in layers:
                bound = 1.0 / math.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.uniform_(-bound, bound, generator=generator)
        self.register_buffer(
            "_quantile_frequencies",
            torch.arange(1, self.quantile_embedding_dim + 1, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        states: torch.Tensor,
        taus: torch.Tensor,
        *,
        _validated: bool = False,
    ) -> torch.Tensor:
        if states.ndim != 2 or states.shape[1] != observation_width(self.observation):
            raise ValueError(
                f"cost critic states must have shape [batch,{observation_width(self.observation)}]"
            )
        if taus.ndim != 2 or taus.shape[0] != states.shape[0]:
            raise ValueError("quantile levels must have shape [batch, num_quantiles]")
        if states.shape[0] == 0:
            raise ValueError("cost critic requires a non-empty batch")
        if not _validated:
            ok = (
                torch.isfinite(states).all()
                & torch.isfinite(taus).all()
                & ~(taus < 0).any()
                & ~(taus > 1).any()
            )
            if not bool(ok):
                if not bool(torch.isfinite(states).all()) or not bool(torch.isfinite(taus).all()):
                    raise ValueError("cost critic inputs must be finite")
                raise ValueError("quantile levels must lie in [0, 1]")
        if self.observation == "gat":
            encoded = self.encoder.encode(states)
        else:
            encoded = states
        hidden = torch.relu(F.linear(encoded, self.encoder.w1, self.encoder.b1))
        hidden = torch.relu(F.linear(hidden, self.encoder.w2, self.encoder.b2))
        frequencies = self._quantile_frequencies.to(dtype=states.dtype, device=states.device)
        embedding = torch.cos(math.pi * taus.unsqueeze(-1) * frequencies)
        if self.quantile_head_mode == "multiplicative":
            joined = hidden.unsqueeze(1) * self.quantile_projection(embedding).relu()
            return self.quantile_head(self.quantile_hidden(joined).relu())
        joined = torch.cat((hidden.unsqueeze(1).expand(-1, taus.shape[1], -1), embedding), dim=-1)
        return self.quantile_head(joined)


@dataclass(slots=True)
class _PrimalState:
    actors: nn.ModuleList
    reward_1: nn.ModuleList
    reward_2: nn.ModuleList
    target_reward_1: nn.ModuleList
    target_reward_2: nn.ModuleList
    cost: nn.ModuleList
    target_cost: nn.ModuleList
    optimizers: dict[str, Any]
    log_alpha: nn.Parameter
    lambda_: nn.Parameter
    train_calls: list[int]
    quantile_rng: torch.Generator
    online_params: tuple[tuple[torch.Tensor, ...], ...]
    soft_target_params: tuple[tuple[torch.Tensor, ...], ...]
    soft_source_params: tuple[tuple[torch.Tensor, ...], ...]


class PrimalCVaRTrainer:
    """Discrete SAC with a 64-quantile IQN cost critic and CVaR dual update.

    Example
    -------
    >>> trainer = PrimalCVaRTrainer(config, device="cpu")
    >>> loss = trainer.train_step(replay_batch, agent=0)
    >>> weights = trainer.export_flat_weights()
    >>> simulation.sync_weights(weights)
    """

    def __init__(self, config: Mapping[str, Any] | BoundConfig, *, device: str = "cpu"):
        self.config = _normalized_config(config)
        routing = self.config.get("routing")
        if routing != "primal_cvar":
            raise ConfigError(
                f"PrimalCVaRTrainer requires routing='primal_cvar'; got {routing!r}"
            )
        learning = _require_mapping(
            _field(self.config, "learning", "learning"), "learning"
        )
        model = _require_mapping(
            _field(learning, "model", "learning.model"), "learning.model"
        )
        primal = _require_mapping(
            _field(learning, "primal", "learning.primal"), "learning.primal"
        )
        self.mode = _field(learning, "mode", "learning.mode")
        if self.mode not in ("train", "frozen"):
            raise ConfigError(
                f"learning.mode must be one of ('train', 'frozen'), got {self.mode!r}"
            )
        self.scope = _field(model, "scope", "learning.model.scope")
        if self.scope not in ("shared", "per_satellite"):
            raise ConfigError(
                "learning.model.scope must be one of ('shared', 'per_satellite'), "
                f"got {self.scope!r}"
            )
        self.observation = _field(model, "observation", "learning.model.observation")
        if self.observation not in (
            "neighbor_1hop", "flat_mean", "flat_edge_slots", "gat"
        ):
            raise ConfigError(
                "learning.model.observation must be one of "
                f"('neighbor_1hop', 'flat_mean', 'flat_edge_slots', 'gat'), "
                f"got {self.observation!r}"
            )
        self.policy_mode = _field(model, "policy_mode", "learning.model.policy_mode")
        if self.mode == "train":
            if self.policy_mode != "stochastic_logits":
                raise ConfigError(
                    "training requires learning.model.policy_mode='stochastic_logits', "
                    f"got {self.policy_mode!r}"
                )
        elif self.mode == "frozen":
            if self.policy_mode not in ("stochastic_logits", "q_greedy"):
                raise ConfigError(
                    "frozen mode requires learning.model.policy_mode in "
                    f"{{'stochastic_logits', 'q_greedy'}}, got {self.policy_mode!r}"
                )
        gat_hidden = int(_field(model, "gat_hidden", "learning.model.gat_hidden"))
        gat_heads = int(_field(model, "gat_heads", "learning.model.gat_heads"))
        if gat_heads <= 0 or gat_hidden % gat_heads:
            raise ConfigError("learning.model.gat_hidden must be divisible by gat_heads")
        if observation_width(self.observation) <= 0:
            raise ConfigError("observation width must be positive")
        num_quantiles = _field(
            primal, "num_quantiles", "learning.primal.num_quantiles"
        )
        if type(num_quantiles) is not int or num_quantiles != 64:
            raise ConfigError("learning.primal.num_quantiles must be exactly 64")
        orbit = _require_mapping(_field(self.config, "orbit", "orbit"), "orbit")
        self.satellites = int(_field(orbit, "satellites", "orbit.satellites"))
        self.batch_size = int(_field(learning, "batch_size", "learning.batch_size"))
        self.cost_norm_s = float(
            _field(learning, "cost_norm_s", "learning.cost_norm_s")
        )
        self.cost_include_propagation = bool(
            learning.get("cost_include_propagation", False)
        )
        self.primal = copy.deepcopy(dict(primal))
        alpha_min = self.primal["alpha_min"]
        self._log_alpha_min = math.log(alpha_min) if alpha_min else None
        self.gamma = float(self.primal["gamma"])
        self.cost_gamma = float(
            self.primal["gamma"]
            if self.primal.get("cost_gamma") is None
            else self.primal["cost_gamma"]
        )
        self._quantile_count = num_quantiles
        self._cvar_epsilon = float(self.primal["cvar_epsilon"])
        self._cvar_estimator = str(primal.get("cvar_estimator", "policy_weighted"))
        if self._cvar_estimator not in ("policy_weighted", "mixture"):
            raise ConfigError(
                "learning.primal.cvar_estimator must be one of "
                f"('policy_weighted', 'mixture'), got {self._cvar_estimator!r}"
            )
        self._lambda_max = float(
            _field(self.primal, "lambda_max", "learning.primal.lambda_max")
        )
        initial_lambda = float(
            _field(self.primal, "initial_lambda", "learning.primal.initial_lambda")
        )
        if not math.isfinite(self._lambda_max) or self._lambda_max <= 0.0:
            raise ConfigError("learning.primal.lambda_max must be finite and > 0")
        if not 0.0 <= initial_lambda <= self._lambda_max:
            raise ConfigError(
                "learning.primal.initial_lambda must lie in [0, lambda_max]"
            )
        target_entropy = float(
            _field(self.primal, "target_entropy", "learning.primal.target_entropy")
        )
        if not math.isfinite(target_entropy) or not (0.0 < target_entropy < math.log(N_ACTIONS)):
            raise ConfigError(
                "learning.primal.target_entropy must be finite and in (0, log(N_ACTIONS))"
            )

        requested = torch.device(device)
        if requested.type not in ("cpu", "cuda"):
            raise ValueError("PRIMAL supports CPU and CUDA devices only")
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
        self.device = requested
        self._agent_count = 1 if self.scope == "shared" else self.satellites
        self._input_width = observation_width(self.observation)
        self._stride: int | None = None
        self._state = self._build_state()
        self.last_metrics: dict[str, float | int] = {}

    def _seed_for(self, agent: int, stream: int) -> int:
        base = int(self.config["seed"]) & ((1 << 63) - 1)
        return (base + (agent + 1) * 0x9E3779B1 + stream * 0x85EBCA6B) & ((1 << 63) - 1)

    def _build_network(self, agent: int, stream: int):
        model = self.config["learning"]["model"]
        return build_network(
            self.observation,
            model["hidden1"],
            model["hidden2"],
            model["gat_hidden"],
            model["gat_heads"],
            seed=self._seed_for(agent, stream),
            gat_layers=model["gat_layers"],
            edge_horizon_features=model.get("edge_horizon_features", False),
        )

    def _build_cost_critic(self, agent: int, stream: int, head_mode: str):
        model = self.config["learning"]["model"]
        return QuantileCostCritic(
            self.observation,
            model["hidden1"],
            model["hidden2"],
            model["gat_hidden"],
            model["gat_heads"],
            quantile_embedding_dim=int(self.primal["quantile_embedding_dim"]),
            quantile_head_mode=head_mode,
            seed=self._seed_for(agent, stream),
            gat_layers=model["gat_layers"],
        )

    def _build_modules(self, head_mode: str) -> dict[str, nn.ModuleList]:
        actors = [
            self._build_network(agent, 1).to(self.device) for agent in range(self._agent_count)
        ]
        reward_1 = [
            self._build_network(agent, 2).to(self.device) for agent in range(self._agent_count)
        ]
        reward_2 = [
            self._build_network(agent, 3).to(self.device) for agent in range(self._agent_count)
        ]
        cost = [
            self._build_cost_critic(agent, 4, head_mode).to(self.device)
            for agent in range(self._agent_count)
        ]
        modules: dict[str, nn.ModuleList] = {
            "actors": nn.ModuleList(actors),
            "reward_1": nn.ModuleList(reward_1),
            "reward_2": nn.ModuleList(reward_2),
            "target_reward_1": nn.ModuleList(),
            "target_reward_2": nn.ModuleList(),
            "cost": nn.ModuleList(cost),
            "target_cost": nn.ModuleList(),
        }
        for name, source_name in (
            ("target_reward_1", "reward_1"),
            ("target_reward_2", "reward_2"),
            ("target_cost", "cost"),
        ):
            targets = []
            for source in modules[source_name]:
                target = copy.deepcopy(source)
                target.load_state_dict(source.state_dict())
                targets.append(target.to(self.device))
            modules[name] = nn.ModuleList(targets)
        if self._stride is None:
            self._stride = int(modules["actors"][0].flat_tensor().numel())
        for name in _MODULE_NAMES:
            for module in modules[name]:
                if hasattr(module, "flat_tensor") and int(module.flat_tensor().numel()) != self._stride:
                    raise RuntimeError("actor network shards disagree on flattened weight stride")
        return modules

    def _build_optimizers(self, modules: Mapping[str, nn.ModuleList], log_alpha: nn.Parameter):
        if self.mode == "frozen":
            return {"actor": None, "reward": None, "cost": None, "alpha": None}
        primal = self.primal
        return {
            "actor": torch.optim.Adam(
                modules["actors"].parameters(), lr=float(primal["actor_lr"])
            ),
            "reward": torch.optim.Adam(
                list(modules["reward_1"].parameters())
                + list(modules["reward_2"].parameters()),
                lr=float(primal["critic_lr"]),
            ),
            "cost": torch.optim.Adam(
                modules["cost"].parameters(), lr=float(primal["critic_lr"])
            ),
            "alpha": torch.optim.Adam([log_alpha], lr=float(primal["alpha_lr"])),
        }

    def _build_param_caches(
        self, modules: Mapping[str, list[nn.Module]]
    ) -> tuple[
        tuple[tuple[nn.Parameter, ...], ...],
        tuple[tuple[nn.Parameter, ...], ...],
        tuple[tuple[nn.Parameter, ...], ...],
    ]:
        online_params = tuple(
            tuple(
                parameter
                for module_name in ("actors", "reward_1", "reward_2", "cost")
                for parameter in modules[module_name][shard].parameters()
            )
            for shard in range(self._agent_count)
        )
        soft_target_params = tuple(
            tuple(
                parameter
                for module_name in ("target_reward_1", "target_reward_2", "target_cost")
                for parameter in modules[module_name][shard].parameters()
            )
            for shard in range(self._agent_count)
        )
        soft_source_params = tuple(
            tuple(
                parameter
                for module_name in ("reward_1", "reward_2", "cost")
                for parameter in modules[module_name][shard].parameters()
            )
            for shard in range(self._agent_count)
        )
        return online_params, soft_target_params, soft_source_params

    def _build_state(self) -> _PrimalState:
        modules = self._build_modules(self.primal["quantile_head_mode"])
        log_alpha = nn.Parameter(
            torch.tensor(
                math.log(float(self.primal["initial_alpha"])),
                dtype=torch.float32,
                device=self.device,
            )
        )
        lambda_ = nn.Parameter(
            torch.tensor(
                float(self.primal["initial_lambda"]),
                dtype=torch.float32,
                device=self.device,
            ),
            requires_grad=False,
        )
        online_params, soft_target_params, soft_source_params = self._build_param_caches(
            modules
        )
        return _PrimalState(
            actors=modules["actors"],
            reward_1=modules["reward_1"],
            reward_2=modules["reward_2"],
            target_reward_1=modules["target_reward_1"],
            target_reward_2=modules["target_reward_2"],
            cost=modules["cost"],
            target_cost=modules["target_cost"],
            optimizers=self._build_optimizers(modules, log_alpha),
            log_alpha=log_alpha,
            lambda_=lambda_,
            train_calls=[0] * self._agent_count,
            quantile_rng=self._new_quantile_rng(),
            online_params=online_params,
            soft_target_params=soft_target_params,
            soft_source_params=soft_source_params,
        )

    def _new_quantile_rng(self) -> torch.Generator:
        return torch.Generator(device=self.device).manual_seed(self._seed_for(0, 5))

    @property
    def weight_stride(self) -> int:
        if self._stride is None:  # pragma: no cover - initialized in constructor
            raise RuntimeError("trainer weights are not initialized")
        return self._stride

    @property
    def alpha(self) -> float:
        return float(self._state.log_alpha.exp().detach().cpu())

    @property
    def cvarlambda(self) -> float:
        return float(self._state.lambda_.detach().cpu())

    @property
    def train_counts(self) -> tuple[int, ...]:
        return tuple(self._state.train_calls)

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

    @staticmethod
    def _as_tensor(value: Any, *, device: torch.device, dtype: torch.dtype | None = None):
        if isinstance(value, torch.Tensor):
            return value.to(device=device, dtype=dtype)
        if isinstance(value, np.ndarray) and not value.flags.writeable:
            return torch.tensor(value, device=device, dtype=dtype)
        return torch.as_tensor(value, device=device, dtype=dtype)

    def _to_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(batch, Mapping):
            raise ValueError("batch must be a mapping")
        required = ("states", "next_states", "rewards", "actions", "dones", "next_legal", "costs")
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"batch is missing fields: {', '.join(missing)}")
        states = self._as_tensor(batch["states"], device=self.device, dtype=torch.float32)
        next_states = self._as_tensor(
            batch["next_states"], device=self.device, dtype=torch.float32
        )
        rewards = self._as_tensor(batch["rewards"], device=self.device, dtype=torch.float32)
        costs = self._as_tensor(batch["costs"], device=self.device, dtype=torch.float32)
        dones_raw = self._as_tensor(batch["dones"], device=self.device)
        next_legal_raw = self._as_tensor(batch["next_legal"], device=self.device)
        legal_raw = (
            self._as_tensor(batch["legal"], device=self.device)
            if "legal" in batch else None
        )
        actions_raw = self._as_tensor(batch["actions"], device=self.device)
        if states.ndim != 2 or states.shape[1] != self._input_width:
            raise ValueError(
                f"states must have shape [count,{self._input_width}], got {tuple(states.shape)}"
            )
        if next_states.shape != states.shape:
            raise ValueError("next_states must have the same shape as states")
        count = int(states.shape[0])
        if count == 0:
            raise ValueError("training batch must be non-empty")
        if rewards.shape != (count,) or costs.shape != (count,):
            raise ValueError("rewards and costs must have shape [count]")
        if dones_raw.shape != (count,) or actions_raw.shape != (count,):
            raise ValueError("dones and actions must have shape [count]")
        if next_legal_raw.numel() != count * N_ACTIONS:
            raise ValueError("next_legal must contain five entries for every row")
        next_legal = next_legal_raw.reshape(count, N_ACTIONS)
        legal: torch.Tensor | None = None
        if legal_raw is not None:
            if legal_raw.numel() != count * N_ACTIONS:
                raise ValueError("legal must contain five entries for every row")
            legal = legal_raw.reshape(count, N_ACTIONS)
        if actions_raw.dtype == torch.bool:
            raise ValueError("actions must be integer action indices")
        finite_ok = (
            torch.isfinite(states).all()
            & torch.isfinite(next_states).all()
            & torch.isfinite(rewards).all()
            & torch.isfinite(costs).all()
        )
        costs_ok = ~(costs < 0).any()
        if dones_raw.dtype == torch.bool:
            dones_ok = torch.tensor(True, device=self.device)
            dones = dones_raw
        else:
            dones_ok = ((dones_raw == 0) | (dones_raw == 1)).all()
            dones = dones_raw.to(torch.bool)
        if next_legal.dtype == torch.bool:
            next_legal_ok = torch.tensor(True, device=self.device)
            next_legal_bool = next_legal
        else:
            next_legal_ok = ((next_legal == 0) | (next_legal == 1)).all()
            next_legal_bool = next_legal.to(torch.bool)
        if legal is None:
            legal_ok = torch.tensor(True, device=self.device)
            legal_bool = None
        elif legal.dtype == torch.bool:
            legal_ok = torch.tensor(True, device=self.device)
            legal_bool = legal
        else:
            legal_ok = ((legal == 0) | (legal == 1)).all()
            legal_bool = legal.to(torch.bool)
        if torch.is_floating_point(actions_raw):
            actions_int_ok = (actions_raw == actions_raw.round()).all()
        else:
            actions_int_ok = torch.tensor(True, device=self.device)
        actions = actions_raw.long()
        actions_range_ok = ((actions >= 0) & (actions < N_ACTIONS)).all()
        nonterminal = ~dones
        has_nonterminal_t = nonterminal.any()
        all_nonterminal_t = nonterminal.all()
        nonterminal_legal_ok = (dones | next_legal_bool.any(dim=1)).all()
        all_ok_t = (
            finite_ok
            & costs_ok
            & dones_ok
            & next_legal_ok
            & legal_ok
            & actions_int_ok
            & actions_range_ok
            & nonterminal_legal_ok
        )
        all_ok, has_nonterminal, all_nonterminal = torch.stack(
            (all_ok_t, has_nonterminal_t, all_nonterminal_t)
        ).tolist()
        if not all_ok:
            if not bool(finite_ok):
                raise ValueError("state, reward, and cost tensors must be finite")
            if not bool(costs_ok):
                raise ValueError("costs are normalized queue waits and must be nonnegative")
            if dones_raw.dtype != torch.bool and not bool(dones_ok):
                raise ValueError("dones must be boolean or 0/1")
            if not bool(next_legal_ok):
                raise ValueError("next_legal must be boolean or 0/1")
            if not bool(legal_ok):
                raise ValueError("legal must be boolean or 0/1")
            if torch.is_floating_point(actions_raw) and not bool(actions_int_ok):
                raise ValueError("actions must be integer action indices")
            if not bool(actions_range_ok):
                raise ValueError("actions must be in [0,4]")
            raise ValueError("every nonterminal transition needs a legal next action")
        return {
            "states": states,
            "next_states": next_states,
            "rewards": rewards,
            "costs": costs,
            "actions": actions,
            "dones": dones,
            "nonterminal": nonterminal,
            "has_nonterminal": bool(has_nonterminal),
            "all_nonterminal": bool(all_nonterminal),
            "next_legal": next_legal_bool,
            "legal": legal_bool,
            "count": count,
        }

    @staticmethod
    def _masked_policy(
        logits: torch.Tensor,
        legal: torch.Tensor,
        *,
        _check_legal: bool = True,
        _check_finite: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.shape != legal.shape or logits.shape[-1] != N_ACTIONS:
            raise ValueError("logits and legal masks must have matching [count,5] shapes")
        if _check_legal and not bool(legal.any(dim=1).all()):
            raise ValueError("policy evaluation requires at least one legal action per row")
        masked = logits.masked_fill(~legal, -torch.inf)
        log_probs = torch.log_softmax(masked, dim=-1)
        probabilities = log_probs.exp()
        # Illegal actions have exactly zero probability.  Assign their log
        # probability zero so probability-weighted arithmetic cannot create
        # 0 * -inf = NaN downstream; legal-action values are unchanged.
        log_probs = torch.where(legal, log_probs, torch.zeros_like(log_probs))
        if _check_finite and not bool(torch.isfinite(log_probs).all() & torch.isfinite(probabilities).all()):
            raise RuntimeError("masked policy produced non-finite probabilities")
        return log_probs, probabilities

    @staticmethod
    def _cvar_from_quantiles(
        quantiles: torch.Tensor, epsilon: float, *, dim: int = -1
    ) -> torch.Tensor:
        """Reference upper-tail CVaR for already-ordered quantile values.

        ``ReplayBatch['costs']`` is a positive queue-wait cost and the
        constraint is ``CVaR_epsilon(Z^c) <= D_max``, so the worst (upper)
        tail is selected.  The training path follows Eq. (32) by querying the
        IQN directly at 64 upper-tail fractions and averaging those queries;
        it does not sort predicted values.  This helper is retained as a
        monotone-quantile reference/diagnostic and is covered by the 1..64
        regression test.
        """
        if quantiles.ndim < 1 or quantiles.shape[dim] != 64:
            raise ValueError("CVaR requires a size-64 quantile dimension")
        sorted_quantiles = torch.sort(quantiles, dim=dim).values
        tail_count = max(1, int(math.ceil(float(epsilon) * 64.0)))
        selection = [slice(None)] * quantiles.ndim
        selection[dim] = slice(-tail_count, None)
        return sorted_quantiles[tuple(selection)].mean(dim=dim)

    def _sample_tail_fractions(self, count: int) -> torch.Tensor:
        """Eq. (32): 64 direct IQN tail queries in ``[1-eps, 1)``."""
        if type(count) is not int or count < 0:
            raise ValueError("count must be a nonnegative integer")
        epsilon = self._cvar_epsilon
        return (1.0 - epsilon) + epsilon * torch.rand(
            (count, self._quantile_count), dtype=torch.float32, device=self.device,
            generator=self._state.quantile_rng,
        )

    def _policy_weighted_target(
        self, next_cost_quantiles: torch.Tensor, next_probabilities: torch.Tensor
    ) -> torch.Tensor:
        """Eq. (30): policy-weighted action dot product per target quantile."""
        if (
            next_cost_quantiles.ndim != 3
            or next_cost_quantiles.shape[1] != self._quantile_count
            or next_cost_quantiles.shape[2] != N_ACTIONS
        ):
            raise ValueError(
                "next cost quantiles must have shape [batch,64,5]"
            )
        if next_probabilities.shape != (next_cost_quantiles.shape[0], N_ACTIONS):
            raise ValueError("next probabilities must have shape [batch,5]")
        return (next_probabilities.unsqueeze(1) * next_cost_quantiles).sum(dim=2)

    @staticmethod
    def _mixture_cvar(
        quantiles_all: torch.Tensor,
        probabilities: torch.Tensor,
        epsilon: float,
    ) -> torch.Tensor:
        """Exact upper-tail CVaR over the discrete mixture of policy atoms."""
        if quantiles_all.ndim != 3:
            raise ValueError("quantiles_all must have shape [batch,N,A]")
        batch, atom_quantiles, actions = quantiles_all.shape
        if atom_quantiles <= 0 or actions <= 0:
            raise ValueError("quantiles_all must have positive quantile and action counts")
        if probabilities.shape != (batch, actions):
            raise ValueError("probabilities must have shape [batch,A]")
        values = quantiles_all.reshape(batch, atom_quantiles * actions)
        masses = (
            probabilities.unsqueeze(1)
            .expand(batch, atom_quantiles, actions)
            .reshape(batch, atom_quantiles * actions)
            / float(atom_quantiles)
        )
        order = torch.argsort(values, dim=1, descending=True)
        sorted_v = torch.gather(values, dim=1, index=order)
        sorted_w = torch.gather(masses, dim=1, index=order)
        cumulative = torch.cumsum(sorted_w, dim=1)
        previous = cumulative - sorted_w
        epsilon = float(epsilon)
        if not (0.0 < epsilon <= 1.0):
            raise ValueError("epsilon must be in (0,1]")
        tail_weight = (
            torch.clamp(cumulative, max=epsilon)
            - torch.clamp(previous, max=epsilon)
        ).clamp_min(0.0)
        return (tail_weight * sorted_v).sum(dim=1) / epsilon

    @staticmethod
    def _quantile_huber_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        taus: torch.Tensor,
        kappa: float,
    ) -> torch.Tensor:
        if prediction.shape != target.shape or prediction.ndim != 2:
            raise ValueError("quantile prediction and target must both have shape [batch,64]")
        if taus.shape != prediction.shape or taus.shape[1] != 64:
            raise ValueError("quantile levels must have shape [batch,64]")
        error = target.detach().unsqueeze(1) - prediction.unsqueeze(2)
        absolute = error.abs()
        huber = torch.where(absolute <= kappa, 0.5 * error.square(), kappa * (absolute - 0.5 * kappa))
        weight = (taus.unsqueeze(2) - (error.detach() < 0).to(taus.dtype)).abs()
        return (weight * huber).mean()

    def _check_trainable(self) -> None:
        if self.mode == "frozen":
            raise RuntimeError("frozen learning mode rejects training updates")
        if self.mode != "train":
            raise RuntimeError("train_step requires learning.mode=train")

    @staticmethod
    def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
        with torch.no_grad():
            targets = list(target.parameters())
            sources = list(source.parameters())
            if targets:
                torch._foreach_lerp_(targets, sources, tau)

    def _projected_lambda_update(
        self, cvar_cost: torch.Tensor | float, *, _check_finite: bool = True
    ) -> torch.Tensor:
        lambda_lr = float(self.primal["lambda_lr"])
        cost_limit = float(self.primal["cost_limit"])
        if isinstance(cvar_cost, torch.Tensor):
            cost_tensor = cvar_cost.detach().to(
                device=self.device, dtype=torch.float32
            )
            if _check_finite and not bool(torch.isfinite(cost_tensor).all()):
                raise RuntimeError("CVaR cost estimate must be finite")
            with torch.no_grad():
                self._state.lambda_.add_(
                    lambda_lr * (cost_tensor - cost_limit)
                ).clamp_(min=0.0, max=self._lambda_max)
        else:
            value = float(cvar_cost)
            if not math.isfinite(value):
                raise RuntimeError("CVaR cost estimate must be finite")
            with torch.no_grad():
                self._state.lambda_.add_(
                    lambda_lr * (value - cost_limit)
                ).clamp_(min=0.0, max=self._lambda_max)
        return self._state.lambda_.detach()

    def train_step(self, batch: Mapping[str, Any], agent: int = 0) -> float:
        self._check_trainable()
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
        state = self._state
        actor = state.actors[shard]
        reward_1 = state.reward_1[shard]
        reward_2 = state.reward_2[shard]
        target_reward_1 = state.target_reward_1[shard]
        target_reward_2 = state.target_reward_2[shard]
        cost_critic = state.cost[shard]
        target_cost = state.target_cost[shard]
        optimizers = state.optimizers
        if optimizers["reward"] is None or optimizers["cost"] is None or optimizers["actor"] is None:
            raise RuntimeError("train mode is missing required optimizers")
        actor.train()
        reward_1.train()
        reward_2.train()
        cost_critic.train()
        target_reward_1.eval()
        target_reward_2.eval()
        target_cost.eval()
        alpha = state.log_alpha.exp()
        nonterminal = data["nonterminal"]
        has_nonterminal = data["has_nonterminal"]
        all_nonterminal = data["all_nonterminal"]
        taus = torch.rand(
            (data["count"], self._quantile_count), dtype=torch.float32, device=self.device,
            generator=self._state.quantile_rng,
        )

        next_states: torch.Tensor | None = None
        next_legal: torch.Tensor | None = None
        next_policy_ok = torch.tensor(True, device=self.device)
        with torch.no_grad():
            target_reward = data["rewards"].clone()
            target_cost_values = data["costs"][:, None].expand(
                -1, self._quantile_count
            ).clone()
            if has_nonterminal:
                if all_nonterminal:
                    next_states = data["next_states"]
                    next_legal = data["next_legal"]
                else:
                    next_states = data["next_states"][nonterminal]
                    next_legal = data["next_legal"][nonterminal]
                next_log_probs, next_probabilities = self._masked_policy(
                    actor(next_states), next_legal,
                    _check_legal=False, _check_finite=False,
                )
                next_policy_ok = (
                    torch.isfinite(next_log_probs).all()
                    & torch.isfinite(next_probabilities).all()
                )
                q_next = torch.minimum(
                    target_reward_1(next_states), target_reward_2(next_states)
                )
                soft_value = (
                    next_probabilities * (q_next - alpha.detach() * next_log_probs)
                ).sum(dim=1)
                target_fractions = torch.rand(
                    (int(next_states.shape[0]), self._quantile_count),
                    dtype=torch.float32,
                    device=self.device,
                    generator=self._state.quantile_rng,
                )
                next_cost_quantiles = target_cost(
                    next_states, target_fractions, _validated=True
                )
                if self._cvar_estimator == "mixture":
                    u = torch.rand(
                        (int(next_states.shape[0]), 1),
                        dtype=torch.float32,
                        device=self.device,
                        generator=self._state.quantile_rng,
                    )
                    cumulative = torch.cumsum(next_probabilities, dim=1)
                    selected = (cumulative >= u) & next_legal
                    has_selected = selected.any(dim=1, keepdim=True)
                    action_grid = (
                        torch.arange(
                            N_ACTIONS, device=self.device, dtype=torch.long
                        )
                        .unsqueeze(0)
                        .expand_as(next_legal)
                    )
                    last_legal = torch.where(
                        next_legal,
                        action_grid,
                        torch.full(
                            next_legal.shape, -1, dtype=torch.long,
                            device=self.device,
                        ),
                    ).max(dim=1, keepdim=True).values.clamp_min(0)
                    fallback = torch.zeros_like(selected)
                    fallback.scatter_(1, last_legal, True)
                    selected = torch.where(
                        has_selected, selected, fallback & next_legal
                    )
                    next_actions = selected.to(torch.int8).argmax(dim=1, keepdim=True)
                    weighted_next_cost = next_cost_quantiles.gather(
                        2,
                        next_actions.unsqueeze(2).expand(
                            -1, self._quantile_count, 1
                        ),
                    ).squeeze(2)
                else:
                    weighted_next_cost = self._policy_weighted_target(
                        next_cost_quantiles, next_probabilities
                    )
                if all_nonterminal:
                    target_reward.add_(soft_value, alpha=self.gamma)
                    target_cost_values.add_(
                        weighted_next_cost, alpha=self.cost_gamma
                    )
                else:
                    target_reward[nonterminal] += self.gamma * soft_value
                    target_cost_values[nonterminal] += (
                        self.cost_gamma * weighted_next_cost
                    )

        reward_current = reward_1(data["states"]).gather(1, data["actions"][:, None]).squeeze(1)
        reward_current_2 = reward_2(data["states"]).gather(
            1, data["actions"][:, None]
        ).squeeze(1)
        reward_loss = 0.5 * (
            F.mse_loss(reward_current, target_reward)
            + F.mse_loss(reward_current_2, target_reward)
        )
        optimizers["reward"].zero_grad(set_to_none=True)
        reward_loss.backward()
        optimizers["reward"].step()

        cost_prediction_all = cost_critic(data["states"], taus, _validated=True)
        cost_prediction = cost_prediction_all.gather(
            2, data["actions"][:, None, None].expand(-1, self._quantile_count, 1)
        ).squeeze(2)
        cost_loss = self._quantile_huber_loss(
            cost_prediction,
            target_cost_values,
            taus,
            float(self.primal["huber_kappa"]),
        )
        optimizers["cost"].zero_grad(set_to_none=True)
        cost_loss.backward()
        optimizers["cost"].step()

        zero_scalar = torch.zeros((), dtype=torch.float32, device=self.device)
        actor_loss = zero_scalar
        alpha_loss = zero_scalar
        cvar_value_t = zero_scalar
        entropy_mean_t = zero_scalar
        actor_policy_ok = torch.tensor(True, device=self.device)
        states_for_policy: torch.Tensor | None = None
        legal_for_policy: torch.Tensor | None = None
        if data["legal"] is not None:
            legal_rows = data["legal"].any(dim=-1)
            if bool(legal_rows.any()):
                states_for_policy = data["states"][legal_rows]
                legal_for_policy = data["legal"][legal_rows]
        elif has_nonterminal:
            assert next_states is not None and next_legal is not None
            states_for_policy = next_states
            legal_for_policy = next_legal
        if states_for_policy is not None and legal_for_policy is not None:
            actor_logits = actor(states_for_policy)
            actor_log_probs, actor_probabilities = self._masked_policy(
                actor_logits, legal_for_policy,
                _check_legal=False, _check_finite=False,
            )
            actor_policy_ok = (
                torch.isfinite(actor_log_probs).all()
                & torch.isfinite(actor_probabilities).all()
            )
            with torch.no_grad():
                q_all = torch.minimum(
                    reward_1(states_for_policy), reward_2(states_for_policy)
                )
                legal_float = legal_for_policy.to(q_all.dtype)
                legal_counts = legal_float.sum(dim=1, keepdim=True).clamp_min(1.0)
                q_mean_legal = (q_all * legal_float).sum(dim=1, keepdim=True) / legal_counts
                advantage = q_all - q_mean_legal
                if self._cvar_estimator == "mixture":
                    u_frac = torch.rand(
                        (
                            int(states_for_policy.shape[0]),
                            self._quantile_count,
                        ),
                        dtype=torch.float32,
                        device=self.device,
                        generator=self._state.quantile_rng,
                    )
                    cost_uniform_quantiles = cost_critic(
                        states_for_policy, u_frac, _validated=True
                    )
                else:
                    tail_fractions = self._sample_tail_fractions(
                        int(states_for_policy.shape[0])
                    )
                    cost_tail_quantiles = cost_critic(
                        states_for_policy, tail_fractions, _validated=True
                    )
                    cost_cvar_per_action = cost_tail_quantiles.mean(dim=1)
            if self._cvar_estimator == "mixture":
                cvar_per_state = self._mixture_cvar(
                    cost_uniform_quantiles.detach(),
                    actor_probabilities,
                    self._cvar_epsilon,
                )
                cvar_value_t = cvar_per_state.mean()
                actor_loss = (
                    (
                        actor_probabilities
                        * (
                            alpha.detach() * actor_log_probs
                            - advantage.detach()
                        )
                    ).sum(dim=1)
                    + state.lambda_.detach() * cvar_per_state
                ).mean()
            else:
                cvar_value_t = (
                    actor_probabilities * cost_cvar_per_action.detach()
                ).sum(dim=1).mean()
                actor_loss = (
                    actor_probabilities
                    * (
                        alpha.detach() * actor_log_probs
                        - advantage.detach()
                        + state.lambda_.detach() * cost_cvar_per_action.detach()
                    )
                ).sum(dim=1).mean()
            optimizers["actor"].zero_grad(set_to_none=True)
            actor_loss.backward()
            optimizers["actor"].step()

            entropy = -(actor_probabilities.detach() * actor_log_probs.detach()).sum(dim=1)
            entropy_mean_t = entropy.mean()
            # A legal mask with k actions can realize at most log(k) entropy.
            target_entropy = legal_for_policy.sum(dim=1).to(entropy.dtype).log()
            target_entropy = target_entropy.clamp(max=float(self.primal["target_entropy"]))
            alpha_loss = state.log_alpha * (entropy - target_entropy).mean()
            optimizers["alpha"].zero_grad(set_to_none=True)
            alpha_loss.backward()
            optimizers["alpha"].step()
            with torch.no_grad():
                state.log_alpha.clamp_(min=self._log_alpha_min, max=math.log(5.0))
            self._projected_lambda_update(cvar_value_t, _check_finite=False)

        tau_soft = float(self.primal["target_update_tau"])
        with torch.no_grad():
            torch._foreach_lerp_(
                state.soft_target_params[shard],
                state.soft_source_params[shard],
                tau_soft,
            )
            param_norms = torch._foreach_norm(
                state.online_params[shard], ord=float("inf")
            )
            params_ok = torch.isfinite(torch.stack(param_norms)).all()
            losses_ok = (
                next_policy_ok
                & actor_policy_ok
                & torch.isfinite(reward_loss)
                & torch.isfinite(cost_loss)
                & torch.isfinite(actor_loss)
                & torch.isfinite(alpha_loss)
                & torch.isfinite(cvar_value_t)
                & torch.isfinite(state.lambda_)
                & params_ok
            )
            scalars = torch.stack(
                (
                    losses_ok.to(torch.float32),
                    reward_loss.detach().to(torch.float32),
                    cost_loss.detach().to(torch.float32),
                    actor_loss.detach().to(torch.float32),
                    alpha_loss.detach().to(torch.float32),
                    cvar_value_t.detach().to(torch.float32),
                    entropy_mean_t.detach().to(torch.float32),
                    state.lambda_.detach().to(torch.float32),
                    state.log_alpha.detach().exp().to(torch.float32),
                )
            ).cpu().tolist()
        state.train_calls[shard] += 1

        (
            all_finite_flag,
            q_loss_value,
            cost_loss_value,
            actor_loss_value,
            alpha_loss_value,
            cvar_value,
            entropy_value,
            lam_value,
            alpha_value,
        ) = scalars
        if all_finite_flag == 0.0:
            if not bool(next_policy_ok) or not bool(actor_policy_ok):
                raise RuntimeError("masked policy produced non-finite probabilities")
            if not math.isfinite(q_loss_value):
                raise RuntimeError("reward critic loss became non-finite")
            if not math.isfinite(cost_loss_value):
                raise RuntimeError("IQN cost critic loss became non-finite")
            if not math.isfinite(actor_loss_value):
                raise RuntimeError("actor loss became non-finite")
            if not math.isfinite(alpha_loss_value):
                raise RuntimeError("alpha loss became non-finite")
            if not math.isfinite(cvar_value):
                raise RuntimeError("CVaR cost estimate must be finite")
            if not math.isfinite(lam_value):
                raise RuntimeError("CVaR dual variable became non-finite")
            for module_name in ("actors", "reward_1", "reward_2", "cost"):
                for parameter in state.__getattribute__(module_name)[shard].parameters():
                    if not bool(torch.isfinite(parameter).all()):
                        raise RuntimeError(
                            f"PRIMAL update produced non-finite {module_name} weights"
                        )
            raise RuntimeError("PRIMAL update produced non-finite values")
        self.last_metrics = {
            # W3-B stability metrics.
            "q_loss": q_loss_value,
            "cost_loss": cost_loss_value,
            "actor_loss": actor_loss_value,
            "cvar_est": cvar_value,
            "lam": lam_value,
            "alpha": alpha_value,
            "entropy": entropy_value,
            # Existing keys retained for current callers.
            "reward_critic_loss": q_loss_value,
            "cost_iqn_loss": cost_loss_value,
            "alpha_loss": alpha_loss_value,
            "cvar_cost": cvar_value,
            "lambda": lam_value,
            "quantiles": self._quantile_count,
            "train_count": state.train_calls[shard],
        }
        return q_loss_value

    def actor_logits(self, observations: Any, sat_ids: Any | None = None) -> np.ndarray:
        x = self._as_tensor(observations, device=self.device, dtype=torch.float32)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self._input_width:
            raise ValueError(f"observations must have shape [count,{self._input_width}]")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("observations must be finite")
        ids = self._sat_ids(sat_ids, int(x.shape[0]))
        output = torch.empty((x.shape[0], N_ACTIONS), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            if self.scope == "shared":
                output[:] = self._state.actors[0](x)
            else:
                for actor_index in np.unique(ids):
                    rows = torch.as_tensor(np.flatnonzero(ids == actor_index), device=self.device)
                    output[rows] = self._state.actors[int(actor_index)](x[rows])
        if not bool(torch.isfinite(output).all()):
            raise RuntimeError("actor produced non-finite logits")
        return output.detach().cpu().numpy().astype(np.float32, copy=True)

    def action_probabilities(
        self, observations: Any, legal_masks: Any, sat_ids: Any | None = None
    ) -> np.ndarray:
        logits = self._as_tensor(
            self.actor_logits(observations, sat_ids), device=self.device, dtype=torch.float32
        )
        legal = self._as_tensor(legal_masks, device=self.device)
        if legal.ndim < 1 or legal.shape[-1] != N_ACTIONS:
            raise ValueError("legal_masks must have trailing dimension 5")
        if legal.dtype != torch.bool:
            if not bool(((legal == 0) | (legal == 1)).all()):
                raise ValueError("legal_masks must be boolean or 0/1")
            legal = legal.to(torch.bool)
        if legal.shape != logits.shape:
            raise ValueError("legal_masks must match observation rows")
        _, probabilities = self._masked_policy(logits, legal)
        return probabilities.detach().cpu().numpy().astype(np.float32, copy=True)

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
        with torch.no_grad():
            flat = torch.stack(
                [
                    self._state.actors[agent].flat_tensor().detach().cpu()
                    for agent in rows
                ],
                dim=0,
            ).contiguous()
        if flat.dtype != torch.float32:
            flat = flat.float()
        result = flat.numpy().astype(np.float32, copy=True)
        if not np.isfinite(result).all():
            raise RuntimeError("actor exported non-finite weights")
        return result

    def load_flat_weights(self, weights: Any, sat_ids: Sequence[int] | None = None) -> None:
        rows = self._weight_rows(sat_ids)
        value = self._as_tensor(weights, device=torch.device("cpu"), dtype=torch.float32)
        if value.ndim == 1:
            value = value.reshape(1, -1)
        if value.ndim != 2 or value.shape != (len(rows), self.weight_stride):
            raise ValueError(
                f"weights must have shape [{len(rows)},{self.weight_stride}], "
                f"got {tuple(value.shape)}"
            )
        if not bool(torch.isfinite(value).all()):
            raise ValueError("weights must be finite")
        candidates = []
        for agent, flat in zip(rows, value, strict=True):
            candidate = self._build_network(agent, 101).to(self.device)
            candidate.load_flat(flat.to(self.device))
            candidates.append((agent, candidate))
        with torch.no_grad():
            for agent, candidate in candidates:
                self._state.actors[agent].load_flat(candidate.flat_tensor())

    def _checkpoint_payload(self) -> dict[str, Any]:
        state = self._state
        modules = {
            name: [dict(module.state_dict()) for module in state.__getattribute__(name)]
            for name in _MODULE_NAMES
        }
        optimizers = {
            name: None if optimizer is None else optimizer.state_dict()
            for name, optimizer in state.optimizers.items()
        }
        return {
            "format": _CHECKPOINT_FORMAT,
            "satellites": self.satellites,
            "scope": self.scope,
            "observation": self.observation,
            "model": _checkpoint_model(self.config),
            "primal": copy.deepcopy(self.primal),
            "cost_norm_s": self.cost_norm_s,
            "cost_include_propagation": self.cost_include_propagation,
            "actor_weights": torch.from_numpy(self.export_flat_weights()),
            "modules": modules,
            "optimizers": optimizers,
            "log_alpha": state.log_alpha.detach().cpu(),
            "lambda": state.lambda_.detach().cpu(),
            "train_calls": list(state.train_calls),
            "quantile_rng": {
                "device_type": self.device.type,
                "state": state.quantile_rng.get_state(),
            },
        }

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
                torch.save(payload, stream)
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

    def _load_payload(self, path: str | Path) -> Mapping[str, Any]:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"cannot load checkpoint {path}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("checkpoint root must be a mapping")
        checkpoint_format = payload.get("format")
        if checkpoint_format not in (_CHECKPOINT_FORMAT, _LEGACY_CHECKPOINT_FORMAT):
            raise ValueError(f"unsupported checkpoint format {checkpoint_format!r}")
        fields = _CHECKPOINT_FIELDS
        if checkpoint_format == _LEGACY_CHECKPOINT_FORMAT:
            if self.mode == "train":
                raise ValueError("legacy checkpoint lacks quantile RNG state required for training resume")
            fields = fields - {"quantile_rng"}
        keys = set(payload)
        optional_fields = frozenset({"cost_include_propagation"})
        missing = sorted(fields - keys)
        extra = sorted(keys - fields - optional_fields)
        if missing or extra:
            raise ValueError(f"checkpoint fields mismatch; missing={missing}, extra={extra}")
        if checkpoint_format == _CHECKPOINT_FORMAT:
            rng = payload["quantile_rng"]
            if not isinstance(rng, Mapping) or set(rng) != {"device_type", "state"}:
                raise ValueError("checkpoint quantile_rng has invalid fields")
            if rng["device_type"] not in ("cpu", "cuda") or not isinstance(rng["state"], torch.Tensor):
                raise ValueError("checkpoint quantile_rng has invalid device or state")
            if rng["state"].dtype != torch.uint8 or rng["state"].ndim != 1 or rng["state"].numel() == 0:
                raise ValueError("checkpoint quantile RNG state must be a nonempty byte vector")
        satellites = self._checkpoint_scalar(payload["satellites"], "satellites", int)
        if satellites <= 0:
            raise ValueError("checkpoint satellites must be positive")
        if self.scope == "per_satellite" and satellites != self.satellites:
            raise ValueError(f"checkpoint satellites={satellites} does not match {self.satellites}")
        for field, expected in (("scope", self.scope), ("observation", self.observation)):
            value = self._checkpoint_scalar(payload[field], field, str)
            if value != expected:
                raise ValueError(f"checkpoint {field}={value!r} does not match {expected!r}")
        if not isinstance(payload["model"], Mapping) or not _checkpoint_model_matches(
            dict(payload["model"]), _checkpoint_model(self.config), mode=self.mode
        ):
            raise ValueError("checkpoint model structure does not match the trainer")
        if not isinstance(payload["primal"], Mapping):
            raise ValueError("checkpoint primal hyperparameters do not match the trainer")
        loaded_primal = {
            "cvar_estimator": "policy_weighted",
            "cost_gamma": None,
            **dict(payload["primal"]),
        }
        # Pre-IQN checkpoints have no head tag and only the concatenated
        # linear head. Strict module loading below verifies that layout.
        expected = dict(self.primal)
        loaded_primal.setdefault("quantile_head_mode", "additive")
        loaded_primal.setdefault("alpha_min", 0.05)
        loaded_primal.setdefault("eval_policy_mode", "stochastic_logits")
        if self.mode == "frozen":
            loaded_primal["eval_policy_mode"] = expected["eval_policy_mode"]
            loaded_primal["quantile_head_mode"] = expected["quantile_head_mode"]
        if loaded_primal != expected:
            raise ValueError("checkpoint primal hyperparameters do not match the trainer")
        cost_norm_s = self._checkpoint_scalar(payload["cost_norm_s"], "cost_norm_s", float)
        if cost_norm_s != self.cost_norm_s:
            raise ValueError("checkpoint cost_norm_s does not match the trainer")
        raw_cost_prop = payload.get("cost_include_propagation", False)
        if type(raw_cost_prop) is not bool:
            raise ValueError("checkpoint cost_include_propagation must be a boolean")
        if raw_cost_prop != self.cost_include_propagation:
            raise ValueError(
                "checkpoint cost_include_propagation does not match the trainer"
            )
        actor_weights = payload["actor_weights"]
        if not isinstance(actor_weights, torch.Tensor):
            raise ValueError("checkpoint actor_weights must be a tensor")
        if tuple(actor_weights.shape) != (self._agent_count, self.weight_stride):
            raise ValueError("checkpoint actor_weights has the wrong shape")
        if actor_weights.dtype != torch.float32 or not bool(torch.isfinite(actor_weights).all()):
            raise ValueError("checkpoint actor_weights must be finite float32")
        modules = payload["modules"]
        if not isinstance(modules, Mapping) or set(modules) != set(_MODULE_NAMES):
            raise ValueError("checkpoint module table does not match the trainer")
        for name in _MODULE_NAMES:
            if not isinstance(modules[name], list) or len(modules[name]) != self._agent_count:
                raise ValueError(f"checkpoint module table {name} has the wrong length")
        optimizers = payload["optimizers"]
        if not isinstance(optimizers, Mapping) or set(optimizers) != set(
            ("actor", "reward", "cost", "alpha")
        ):
            raise ValueError("checkpoint optimizer table does not match the trainer")
        if self.mode == "train" and any(value is None for value in optimizers.values()):
            raise ValueError("train-mode checkpoint is missing optimizer state")
        log_alpha = payload["log_alpha"]
        lambda_ = payload["lambda"]
        if not isinstance(log_alpha, torch.Tensor) or log_alpha.numel() != 1:
            raise ValueError("checkpoint log_alpha must be a scalar tensor")
        if not isinstance(lambda_, torch.Tensor) or lambda_.numel() != 1:
            raise ValueError("checkpoint lambda must be a scalar tensor")
        if not bool(torch.isfinite(lambda_)):
            raise ValueError("checkpoint lambda must be finite")
        lambda_scalar = float(lambda_.detach().reshape(()))
        if lambda_scalar < 0.0 or lambda_scalar > self._lambda_max:
            raise ValueError(
                f"checkpoint lambda must lie in [0, {self._lambda_max!r}], "
                f"got {lambda_scalar!r}"
            )
        train_calls = payload["train_calls"]
        if not isinstance(train_calls, list) or len(train_calls) != self._agent_count:
            raise ValueError("checkpoint train_calls has the wrong length")
        if any(type(value) is not int or value < 0 for value in train_calls):
            raise ValueError("checkpoint train_calls must contain nonnegative integers")
        return payload

    def load_checkpoint(self, path: str | Path) -> None:
        payload = self._load_payload(path)
        quantile_rng = self._new_quantile_rng()
        if self.mode == "train":
            rng = payload["quantile_rng"]
            if rng["device_type"] != self.device.type:
                raise ValueError("training resume requires the checkpoint quantile RNG device type")
            quantile_rng.set_state(rng["state"])
        head_mode = payload["primal"].get("quantile_head_mode", "additive")
        modules = self._build_modules(head_mode)
        for name in _MODULE_NAMES:
            for module, source_state in zip(modules[name], payload["modules"][name], strict=True):
                if not isinstance(source_state, Mapping):
                    raise ValueError(f"checkpoint module state {name} must be a mapping")
                module.load_state_dict(source_state, strict=True)
        log_alpha_value = payload["log_alpha"].to(device=self.device, dtype=torch.float32).reshape(())
        lambda_value = payload["lambda"].to(device=self.device, dtype=torch.float32).reshape(())
        if not bool(torch.isfinite(log_alpha_value) and torch.isfinite(lambda_value)):
            raise ValueError("checkpoint alpha/lambda must be finite")
        lambda_scalar = float(lambda_value)
        if lambda_scalar < 0.0 or lambda_scalar > self._lambda_max:
            raise ValueError(
                f"checkpoint lambda must lie in [0, {self._lambda_max!r}]"
            )
        log_alpha = nn.Parameter(log_alpha_value.clone())
        lambda_ = nn.Parameter(lambda_value.clone(), requires_grad=False)
        optimizers = self._build_optimizers(modules, log_alpha)
        if self.mode == "train":
            for name, optimizer in optimizers.items():
                optimizer_state = payload["optimizers"][name]
                if not isinstance(optimizer_state, Mapping):
                    raise ValueError(f"checkpoint optimizer {name} must be a mapping")
                optimizer.load_state_dict(optimizer_state)
        actual_weights = torch.stack(
            [module.flat_tensor().detach().cpu() for module in modules["actors"]], dim=0
        )
        if not torch.equal(actual_weights, payload["actor_weights"]):
            raise ValueError("checkpoint actor_weights disagree with serialized actor modules")
        online_params, soft_target_params, soft_source_params = self._build_param_caches(
            modules
        )
        prepared = _PrimalState(
            actors=modules["actors"],
            reward_1=modules["reward_1"],
            reward_2=modules["reward_2"],
            target_reward_1=modules["target_reward_1"],
            target_reward_2=modules["target_reward_2"],
            cost=modules["cost"],
            target_cost=modules["target_cost"],
            optimizers=optimizers,
            log_alpha=log_alpha,
            lambda_=lambda_,
            train_calls=list(payload["train_calls"]),
            quantile_rng=quantile_rng,
            online_params=online_params,
            soft_target_params=soft_target_params,
            soft_source_params=soft_source_params,
        )
        # Single reference commit after every structural and tensor check passed.
        self._state = prepared
        self.primal["quantile_head_mode"] = head_mode


PrimalTrainer = PrimalCVaRTrainer


__all__ = [
    "PrimalCVaRTrainer",
    "PrimalTrainer",
    "QuantileCostCritic",
]
