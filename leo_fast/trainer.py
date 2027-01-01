"""Double-DQN trainer and complete-table checkpoint boundary."""
from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    GAT_OBSERVATION_SEMANTICS,
    ORIGIN_QUEUE_OBSERVATION_SEMANTICS,
    BoundConfig,
    ConfigError,
    validate_config,
)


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
    elif model["observation"] in ("flat_mean", "neighbor_1hop"):
        metadata["observation_semantics"] = ORIGIN_QUEUE_OBSERVATION_SEMANTICS
    if model["observation"] == "edge_tree":
        metadata["observation_semantics"] = model.get("edge_schema", "edge_tree_v1")
        if model.get("edge_terminal"):
            metadata["edge_terminal"] = True
        for field in ("edge_two_hop", "edge_kl_alpha", "edge_prior_floor"):
            metadata[field] = model[field]
        for field in ("edge_use_slack_and_slope", "edge_sibling_context", "edge_horizon_features"):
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
        if int(model.get("edge_distributional_bins", 0)) > 0:
            metadata["edge_distributional_bins"] = int(
                model["edge_distributional_bins"]
            )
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


def _digest(network):
    return hashlib.sha256(network.flat_tensor().detach().contiguous().numpy()).hexdigest()


def _round_batch(stores, eligible, lengths, rngs, packet_ids):
    parts = []
    for regime, (store, ids, rng) in enumerate(zip(stores, eligible, rngs, strict=True)):
        rows = ids[rng.choice(len(ids), 64, replace=False)]
        if store.terminal:
            batch = store.gather(rows, [rng.integers(lengths[regime][i]) for i in rows])
            r, e = batch["regime"], batch["episode"]
        else:
            batch = store.gather(rows)
            batch["packet_trace"] = packet_ids[regime][rows]
            r, e = batch["regime_id"], batch["episode_id"]
        if not (np.all(r == regime) and np.all(e == store.episode)):
            raise ValueError("stale replay rows")
        parts.append(batch)
    return {key: np.concatenate([p[key] for p in parts])
            for key in parts[0] if key not in ("count", "width")}


def _collection_report(store, snapshot, ledger):
    """One unit per packet. Calibration is conditional on settlement and H>0."""
    import collections
    import torch
    from .models import terminal_classes

    windows = []
    for w, N in enumerate(store.emissions):
        lo = (2 if len(store.emissions) == 5 else 0) + 2*w
        group = [y for y in ledger if lo <= y[1] < lo+2]
        n = len(group)
        D = sum(y[4] == 1 for y in group)
        C = sum(y[4] == 3 for y in group)
        if n != min(N, 4096) or any(y[4] not in (1, 2, 3) or y[3] != min(y[2], 4) for y in group):
            raise ValueError("inconsistent round ledger")
        ages = collections.Counter(int((20 if lo else 2) - y[1]) for y in group)
        censored = collections.Counter(int((20 if lo else 2) - y[1]) for y in group if y[4] == 3)
        windows.append(dict(N=N, n=n, p_sample=n/N if N else 0, H=sum(y[2] for y in group),
                            k=sum(y[3] for y in group), settled=n-C, delivered=D, censored=C,
                            H0=sum(not y[2] for y in group), usable=sum(y[4] != 3 and y[2] > 0 for y in group),
                            fates=dict(collections.Counter(str(y[5]) for y in group)),
                            censor_fraction=C/n if n else None,
                            censor_by_stop_age_s={str(a): censored[a]/m for a,m in ages.items()},
                            delivery_bounds=[D/n, (D+C)/n] if n else None))
    slots = [(i, j) for i in store.eligible for j in range(ledger[i][3])]
    support = collections.defaultdict(set)
    totals = collections.defaultdict(lambda: np.zeros(4))
    with torch.no_grad():
        for start in range(0, len(slots), 256):
            indices, retained = zip(*slots[start:start+256])
            batch = store.gather(indices, retained)
            legal = torch.as_tensor(batch["legal"]).bool()
            outputs = snapshot(torch.as_tensor(batch["states"]), legal)
            chosen = outputs[torch.arange(len(indices)), torch.as_tensor(batch["actions"]).long()].double()
            q = chosen[:, :34].softmax(-1)
            p, r = q[:, :33].sum(-1), chosen[:, 34].sigmoid()
            labels = terminal_classes(batch["T_s"], batch["state"])
            for j, i in enumerate(indices):
                weight = 1 / ledger[i][3]
                mask = sum(int(b) << a for a, b in enumerate(batch["legal"][j]))
                action = batch["actions"][j]
                support[f"action_{action}_mask_{mask}"].add(i)
                if batch["explored"][j]:
                    support[f"probe_{action}_mask_{mask}"].add(i)
                for name, prob, truth in (
                    ("delivery", p[j], labels[j] != 33), ("reorder", r[j], batch["R"][j]),
                    ("overflow", q[j, 32], labels[j] == 32),
                    ("late", q[j, 14:33].sum(), 14 <= labels[j] <= 32),
                    ("raw_reorder_gt_delivery", r[j] > p[j], r[j] > p[j]),
                ):
                    prob, truth = float(prob), float(truth)
                    key = f"{name}_{min(int(prob*10),9)}"
                    for slice_name in (name, key):
                        support[slice_name].add(i)
                        totals[slice_name] += weight * np.array([1, prob, truth, (prob-truth)**2])
    for name in ("delivery", "reorder", "overflow", "late"):
        for decile in range(10):
            support.setdefault(f"{name}_{decile}", set())
    return dict(windows=windows, conditional_on="settled_H_positive",
                support={k: dict(unique=len(v), insufficient=len(v)<100) for k,v in support.items()},
                calibration={k: dict(weight=w, predicted=p/w, observed=y/w, brier=b/w)
                             for k,(w,p,y,b) in totals.items()})


class PyTorchDDQNTrainer:
    """DDQN over shared or independent per-satellite Q-network shards."""

    def __init__(
        self,
        config: Mapping[str, Any] | BoundConfig,
        *,
        device: str = "cpu",
        fast_edge_affine: bool = True,
    ):
        normalized = config.normalized if isinstance(config, BoundConfig) else validate_config(config)
        self.config = normalized
        learning = normalized["learning"]
        model = learning["model"]
        self.terminal = model.get("edge_terminal", False)
        self.v2 = model.get("edge_schema") == "edge_tree_v2"
        self.round_replay = learning.get("edge_round_replay", False)
        self.round_index = 0
        self.round_steps = 512
        self._old = self._teacher = None
        self._fitting = self._aborted = False
        if (self.v2 or self.round_replay) and str(device) != "cpu":
            raise ValueError("round and v2 trainers require CPU")
        self.routing = normalized["routing"]
        if self.routing == "primal_cvar" and type(self) is PyTorchDDQNTrainer:
            raise ValueError("routing=primal_cvar requires PrimalCVaRTrainer")
        self.mode = learning["mode"]
        self.scope = model["scope"]
        self.observation = model["observation"]
        self.policy_mode = model["policy_mode"]
        self.fast_edge_affine = bool(fast_edge_affine)
        self.satellites = int(normalized["orbit"]["satellites"])
        self.batch_size = int(learning["batch_size"])
        self.cost_norm_s = float(learning["cost_norm_s"])
        self.residual_beta = float(learning.get("residual_beta", 0.0))
        self.edge_best = model.get("edge_sibling_mode") == "best"
        self.edge_prior_gating = bool(model.get("edge_prior_gating", False))
        self.edge_alpha = float(model.get("edge_kl_alpha", 0))
        self.edge_aux_weight = float(learning.get("edge_aux_weight", 0))
        self.target_update_interval = int(
            learning.get("target_update_interval", _TARGET_UPDATE_INTERVAL)
        )
        self.target_sync_mode = learning.get("target_sync_mode", "hard")
        self.polyak_tau = float(learning.get("polyak_tau", 0.005))
        self.externality_mode = learning.get("externality_mode", "legacy_reward")
        self.grad_clip_norm = float(learning.get("grad_clip_norm", 0.0))
        self.gamma = float(learning.get("gamma", _GAMMA))
        self.survival_kappa = float(learning.get("survival_kappa_per_s", 0.0))
        if not np.isfinite(self.survival_kappa) or self.survival_kappa < 0.0:
            raise ValueError(
                "learning.survival_kappa_per_s must be finite and non-negative"
            )
        if self.survival_kappa > 0.0:
            if learning["reward"]["kind"] != "delivery_prob":
                raise ValueError(
                    "learning.survival_kappa_per_s requires "
                    "learning.reward.kind=delivery_prob"
                )
            if self.edge_alpha != 0.0:
                raise ValueError(
                    "learning.survival_kappa_per_s requires edge_kl_alpha=0"
                )
        self.edge_distributional_bins = int(
            model.get("edge_distributional_bins", 0)
        )
        if self.edge_distributional_bins not in (0, 16):
            raise ValueError(
                "learning.model.edge_distributional_bins must be 0 or 16"
            )
        self.distributional = self.edge_distributional_bins == 16
        self.sdsrl_utility_kind = learning.get(
            "sdsrl_utility_kind", "deadline_hinge"
        )
        self.sdsrl_deadline_s = float(learning.get("sdsrl_deadline_s", 0.120))
        self.sdsrl_tail_tau_s = float(learning.get("sdsrl_tail_tau_s", 0.150))
        self.sdsrl_tail_lambda = float(learning.get("sdsrl_tail_lambda", 1.0))
        self.sdsrl_cvar_alpha = float(learning.get("sdsrl_cvar_alpha", 0.01))
        self.sdsrl_overtaking_gate = learning.get("sdsrl_overtaking_gate", "none")
        if self.sdsrl_overtaking_gate not in ("none", "prev_utility"):
            raise ValueError("unknown learning.sdsrl_overtaking_gate")
        self.sdsrl_overtaking_weight = float(
            learning.get("sdsrl_overtaking_weight", 0.0)
        )
        if self.sdsrl_utility_kind not in ("survival", "deadline_hinge", "deadline_tail", "cvar"):
            raise ValueError("unknown learning.sdsrl_utility_kind")
        if (
            not np.isfinite(self.sdsrl_deadline_s)
            or self.sdsrl_deadline_s < 0.0
            or not np.isfinite(self.sdsrl_tail_tau_s)
            or self.sdsrl_tail_tau_s <= 0.0
            or not np.isfinite(self.sdsrl_tail_lambda)
            or self.sdsrl_tail_lambda < 0.0
            or not np.isfinite(self.sdsrl_cvar_alpha)
            or not 0.0 < self.sdsrl_cvar_alpha <= 1.0
            or not np.isfinite(self.sdsrl_overtaking_weight)
            or self.sdsrl_overtaking_weight < 0.0
        ):
            raise ValueError("invalid SDS-RL utility or overtaking configuration")
        self.externality_price_per_s = float(
            learning.get("externality_price_per_s", 0.0)
        )
        self.externality_time_scale_s = float(
            learning.get("externality_time_scale_s", 0.010)
        )
        self.sdsrl_dispatch_externality_active = (
            self.externality_mode == "dispatch_utility"
            and self.externality_price_per_s > 0.0
        )
        self.sdsrl_context_required = self.distributional and (
            self.sdsrl_overtaking_weight > 0.0
            or self.sdsrl_dispatch_externality_active
        )
        if self.distributional:
            if self.observation != "edge_tree":
                raise ValueError(
                    "learning.model.edge_distributional_bins requires "
                    "learning.model.observation=edge_tree"
                )
            if learning["reward"]["kind"] != "delivery_prob":
                raise ValueError(
                    "learning.model.edge_distributional_bins requires "
                    "learning.reward.kind=delivery_prob"
                )
            if self.edge_alpha != 0.0:
                raise ValueError(
                    "learning.model.edge_distributional_bins requires "
                    "learning.model.edge_kl_alpha=0"
                )
            if self.policy_mode != "q_greedy":
                raise ValueError(
                    "learning.model.edge_distributional_bins requires "
                    "learning.model.policy_mode=q_greedy"
                )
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
        self._state = self._prepare_state(*self._new_network_sets())

    def _network_type(self):
        from .models import EdgeTreeQNetwork, GATQNetwork, MLPQNetwork, observation_width

        if self.observation == "edge_tree":
            from .models import EDGE_BEST_ROW_WIDTH, EDGE_EXTENDED_ROW_WIDTH, EDGE_ROW_WIDTH, EDGE_HORIZON_FEATURES

            model = self.config["learning"]["model"]
            if model.get("edge_sibling_mode") in ("best", "phys"):
                row = EDGE_BEST_ROW_WIDTH
            elif model.get("edge_use_slack_and_slope", False):
                row = EDGE_EXTENDED_ROW_WIDTH
            else:
                row = EDGE_ROW_WIDTH
            if model.get("edge_horizon_features"):
                row += EDGE_HORIZON_FEATURES
            if self.v2:
                return EdgeTreeQNetwork, 204
            return EdgeTreeQNetwork, 4 * row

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
                edge_horizon_features=model.get("edge_horizon_features", False),
                use_slack_and_slope=model.get("edge_use_slack_and_slope", False),
                sibling_context=model.get("edge_sibling_context", False),
                edge_sibling_mode=model.get("edge_sibling_mode", "none"),
                edge_prior_gating=self.edge_prior_gating,
                fast_affine=self.fast_edge_affine if self.mode == "train" else False,
                distributional_bins=self.edge_distributional_bins,
                edge_schema=model.get("edge_schema", "edge_tree_v1"), edge_terminal=self.terminal,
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
        if self.target_sync_mode == "hard" and calls - last_sync < self.target_update_interval:
            return False
        with self.torch.no_grad():
            if self.target_sync_mode == "polyak":
                for target, online in zip(
                    self._target[agent].parameters(), self._online[agent].parameters(), strict=True
                ):
                    target.lerp_(online, self.polyak_tau)
            else:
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
        if self.terminal:
            raise ValueError("terminal policy requires terminal inference")
        if self.distributional:
            raise ValueError(
                "distributional models have no scalar q_values; use "
                "distribution_logits or distribution_pmfs"
            )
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

    def distribution_logits(
        self, observations: Any, sat_ids: Any | None = None,
        legal_masks: Any | None = None,
    ) -> np.ndarray:
        """Return [count,5,17] distributional logits for online actions."""

        if not self.distributional:
            raise ValueError("distribution_logits requires edge_distributional_bins=16")
        torch = self.torch
        x = _as_tensor(observations, torch, self.device, dtype=torch.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("observations must be a non-empty two-dimensional array")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("observations must be finite")
        self._sat_ids(sat_ids, int(x.shape[0]))
        edge_legal = None
        if legal_masks is not None:
            from .models import _as_legal_masks

            edge_legal = _as_tensor(
                _as_legal_masks(legal_masks), torch, self.device
            )
            if edge_legal.shape != (int(x.shape[0]), 5):
                raise ValueError("legal_masks must have shape [count,5]")
        with torch.inference_mode():
            logits = self._distributional_logits(
                self._online[0], x, edge_legal
            )
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("distributional network produced non-finite logits")
        return logits.detach().cpu().numpy().astype(np.float32, copy=True).reshape(
            int(x.shape[0]), 5, 17
        )

    def distribution_pmfs(
        self, observations: Any, sat_ids: Any | None = None,
        legal_masks: Any | None = None,
    ) -> np.ndarray:
        """Return [count,5,17] softmax PMFs for online actions."""

        from .models import sdsrl_softmax

        logits = self.distribution_logits(
            observations, sat_ids, legal_masks=legal_masks
        )
        return sdsrl_softmax(logits)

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
        if self._fitting or self._aborted:
            raise RuntimeError("incomplete round cannot publish weights")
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
        if self._old is not None or self._aborted:
            raise RuntimeError("cannot replace round weights")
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

    def _distributional_logits(self, network, states, edge_legal=None):
        if self.terminal:
            raise ValueError("terminal policy requires terminal inference")
        if self.v2 or self.edge_best or self.edge_prior_gating:
            hidden, valid = network.encode(states)
            if edge_legal is not None:
                valid = valid & edge_legal[:, 1:]
            return network.score_edges(hidden, valid)
        return network(states)

    def _distributional_selector_scores(self, pmf_next, data):
        if self.terminal:
            raise ValueError("terminal policy requires terminal inference")
        from .models import sdsrl_base_utility, sdsrl_overtake_probability

        torch = self.torch
        device = pmf_next.device
        count = int(pmf_next.shape[0])
        delivery = pmf_next[:, 1:5, :]
        utility_options = dict(
            utility_kind=self.sdsrl_utility_kind,
            survival_kappa_per_s=self.survival_kappa,
            deadline_s=self.sdsrl_deadline_s,
            tail_tau_s=self.sdsrl_tail_tau_s,
            tail_lambda=self.sdsrl_tail_lambda,
            cvar_alpha=self.sdsrl_cvar_alpha,
        )
        score = sdsrl_base_utility(delivery, **utility_options)
        if (
            self.sdsrl_overtaking_weight > 0.0
            and "next_prev_pmf" in data
        ):
            prev_pmf = data["next_prev_pmf"].to(
                dtype=torch.float64, device=device
            )
            prev_pmf_exp = prev_pmf[:, None, :].expand(count, 4, 17)
            has_prev = data["next_has_prev"].to(device=device)[:, None].expand(
                count, 4
            )
            prev_action = data["next_prev_action"].to(
                dtype=torch.int64, device=device
            )[:, None].expand(count, 4)
            candidate_action = torch.arange(
                1, 5, dtype=torch.int64, device=device
            ).view(1, 4).expand(count, 4)
            delta = data["next_prev_delta_s"].to(
                dtype=torch.float64, device=device
            )[:, None].expand(count, 4)
            overtake = sdsrl_overtake_probability(
                delivery,
                prev_pmf_exp,
                has_prev,
                prev_action,
                candidate_action,
                delta,
            )
            weight = self.sdsrl_overtaking_weight
            if self.sdsrl_overtaking_gate == "prev_utility":
                prev = sdsrl_base_utility(prev_pmf, **utility_options).clamp_min(0.0)
                weight = weight * prev.masked_fill(~has_prev[:, 0], 0.0)[:, None]
            score = score - weight * overtake
        if (
            self.sdsrl_dispatch_externality_active
            and "next_edge_ext_costs" in data
        ):
            ext_cost = data["next_edge_ext_costs"].to(
                dtype=torch.float64, device=device
            )
            score = score - ext_cost
        full = torch.full(
            (count, 5),
            -torch.inf,
            dtype=torch.float64,
            device=device,
        )
        full[:, 1:5] = score
        return full

    def _c51_target_pmf(self, data, network, target):
        if self.terminal:
            raise ValueError("terminal policy requires terminal inference")
        from .models import (
            project_delta_pmf,
            sdsrl_softmax,
            shift_defective_pmf,
        )

        torch = self.torch
        device = self.device
        count = int(data["count"])
        dt_s = data["dt_s"].to(dtype=torch.float64, device=device)
        dones = data["dones"]
        delivered = data["terminal_delivered"]
        target_pmf = torch.zeros(
            (count, 17), dtype=torch.float64, device=device
        )
        done_delivered = dones & delivered
        if bool(done_delivered.any()):
            target_pmf[done_delivered] = project_delta_pmf(
                dt_s[done_delivered]
            )
        done_failed = dones & ~delivered
        if bool(done_failed.any()):
            target_pmf[done_failed, 16] = 1.0
        continuing = ~dones
        if bool(continuing.any()):
            online_logits = self._distributional_logits(
                network, data["next_states"], data["next_legal"]
            )
            online_pmfs = sdsrl_softmax(online_logits)
            scores = self._distributional_selector_scores(
                online_pmfs, data
            )
            masked = scores.masked_fill(~data["next_legal"], -torch.inf)
            has_legal = data["next_legal"].any(dim=1)
            actions = masked.argmax(dim=1)
            actions = torch.where(
                has_legal, actions, torch.zeros_like(actions)
            )
            target_logits = self._distributional_logits(
                target, data["next_states"], data["next_legal"]
            )
            target_pmfs = sdsrl_softmax(target_logits)
            gathered = target_pmfs.gather(
                1, actions.view(count, 1, 1).expand(count, 1, 17)
            ).squeeze(1)
            shifted = shift_defective_pmf(gathered, dt_s)
            target_pmf[continuing] = shifted[continuing]
        return target_pmf

    def distributional_selector_actions(
        self, batch: Mapping[str, Any], agent: int = 0
    ) -> np.ndarray:
        """Double-DQN online next-action argmax using U_total."""

        if not self.distributional:
            raise ValueError(
                "distributional_selector_actions requires "
                "edge_distributional_bins=16"
            )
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
        from .models import sdsrl_softmax

        data = self._to_batch(batch)
        torch = self.torch
        with torch.no_grad():
            logits = self._distributional_logits(
                self._online[shard], data["next_states"], data["next_legal"]
            )
            pmfs = sdsrl_softmax(logits)
            scores = self._distributional_selector_scores(pmfs, data)
            masked = scores.masked_fill(~data["next_legal"], -torch.inf)
            has_legal = data["next_legal"].any(dim=1)
            actions = masked.argmax(dim=1)
            actions = torch.where(
                has_legal, actions, torch.full_like(actions, -1)
            )
        return actions.detach().cpu().numpy().astype(np.int64)

    def _train_step_distributional(
        self, data, shard: int, *, materialize: bool
    ):
        from .models import sdsrl_softmax

        torch = self.torch
        network = self._online[shard]
        target = self._target[shard]
        auxiliary_prediction = None
        if self.edge_aux_weight > 0:
            hidden, valid = network.encode(data["states"])
            if (
                (self.edge_best or self.edge_prior_gating)
                and "legal" in data
            ):
                valid = valid & data["legal"][:, 1:]
            logits_all = network.score_edges(hidden, valid)
            auxiliary_prediction = network.auxiliary(hidden)
        else:
            logits_all = self._distributional_logits(
                network, data["states"], data.get("legal")
            )
        log_probs = torch.log_softmax(logits_all, dim=-1)
        actions = data["actions"]
        chosen_log_probs = log_probs.gather(
            1,
            actions.view(-1, 1, 1).expand(-1, 1, 17),
        ).squeeze(1)
        with torch.no_grad():
            target_pmf = self._c51_target_pmf(data, network, target)
        loss = -(
            target_pmf * chosen_log_probs.to(dtype=target_pmf.dtype)
        ).sum(dim=1).mean()
        auxiliary_loss = None
        if auxiliary_prediction is not None:
            valid = data["edge_queue_valid"][..., None]
            errors = (
                auxiliary_prediction - data["edge_queue_targets"]
            ).square()
            auxiliary_loss = (errors * valid).sum() / (
                2 * valid.sum().clamp_min(1)
            )
            loss = loss + self.edge_aux_weight * auxiliary_loss
        loss.backward()
        if self.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                network.parameters(), self.grad_clip_norm
            )
        self._optimizers[shard].step()
        self._state.train_calls[shard] += 1
        self._sync_target_if_due(shard)
        steps = sum(self._state.train_calls)
        with torch.no_grad():
            chosen_probs = chosen_log_probs.exp()
            delivery = chosen_probs[:, :16].sum(dim=1)
            target_delivery = target_pmf[:, :16].sum(dim=1)
        metrics = {
            "loss": loss.detach(),
            "q_loss": loss.detach(),
            "q_mean": delivery.mean(),
            "q_max": delivery.max(),
            "target_q_mean": target_delivery.mean(),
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
            "pmf_delivery_mean": delivery.mean(),
            "pmf_failure_mean": chosen_probs[:, 16].mean(),
        }
        if auxiliary_loss is not None:
            metrics["edge_aux_loss"] = auxiliary_loss.detach()
        self.last_metrics = metrics
        return _materialize_metrics(metrics) if materialize else metrics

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
        if "dt_s" in batch:
            dt_s = _as_tensor(batch["dt_s"], torch, self.device, dtype=torch.float32)
            if dt_s.shape != (count,):
                raise ValueError("dt_s must have shape [count]")
            if not bool((torch.isfinite(dt_s) & (dt_s >= 0)).all()):
                raise ValueError("dt_s must be finite and non-negative")
        elif self.survival_kappa > 0.0 or self.distributional:
            raise ValueError(
                "distributional training or survival_kappa_per_s > 0 requires "
                "batch field dt_s"
            )
        else:
            dt_s = torch.zeros((count,), device=self.device, dtype=torch.float32)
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
            "dt_s": dt_s,
            "count": count,
        }
        if self.distributional:
            if "terminal_delivered" not in batch:
                raise ValueError(
                    "distributional training requires batch field terminal_delivered"
                )
            delivered_raw = _as_tensor(
                batch["terminal_delivered"], torch, self.device
            )
            if delivered_raw.shape != (count,):
                raise ValueError("terminal_delivered must have shape [count]")
            if delivered_raw.dtype == torch.bool:
                delivered = delivered_raw
            else:
                if not bool(((delivered_raw == 0) | (delivered_raw == 1)).all()):
                    raise ValueError(
                        "terminal_delivered must be boolean or 0/1"
                    )
                delivered = delivered_raw.to(torch.bool)
            if bool((delivered & ~dones).any()):
                raise ValueError(
                    "terminal_delivered must be zero on nonterminal rows"
                )
            data["terminal_delivered"] = delivered
            if "legal" in batch:
                legal_raw = _as_tensor(batch["legal"], torch, self.device)
                if legal_raw.numel() != count * 5:
                    raise ValueError(
                        "legal must contain five entries for every row"
                    )
                legal_raw = legal_raw.reshape(count, 5)
                if legal_raw.dtype == torch.bool:
                    legal_bool = legal_raw
                else:
                    if not bool(((legal_raw == 0) | (legal_raw == 1)).all()):
                        raise ValueError("legal must be boolean or 0/1")
                    legal_bool = legal_raw.to(torch.bool)
                data["legal"] = legal_bool
        if self.externality_mode == "dispatch_utility":
            if "dispatch_externality_cost" not in batch:
                raise ValueError("dispatch_utility requires dispatch_externality_cost")
            cost = _as_tensor(batch["dispatch_externality_cost"], torch, self.device,
                              dtype=torch.float32)
            if cost.shape != (count,) or not bool((torch.isfinite(cost) & (cost >= 0)).all()):
                raise ValueError("dispatch_externality_cost must be finite, non-negative and [count]")
            data["dispatch_externality_cost"] = cost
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
        if self.distributional:
            context_keys = (
                "next_has_prev",
                "next_prev_action",
                "next_prev_delta_s",
                "next_prev_pmf",
                "next_edge_ext_costs",
            )
            present = [key in batch for key in context_keys]
            if any(present) and not all(present):
                raise ValueError("incomplete SDS-RL selector context fields")
            if all(present):
                has_prev_raw = _as_tensor(
                    batch["next_has_prev"], torch, self.device
                )
                if has_prev_raw.shape != (count,):
                    raise ValueError("next_has_prev must have shape [count]")
                if has_prev_raw.dtype == torch.bool:
                    has_prev = has_prev_raw
                else:
                    if not bool(
                        ((has_prev_raw == 0) | (has_prev_raw == 1)).all()
                    ):
                        raise ValueError(
                            "next_has_prev must be boolean or 0/1"
                        )
                    has_prev = has_prev_raw.to(torch.bool)
                prev_action_raw = _as_tensor(
                    batch["next_prev_action"], torch, self.device
                )
                if prev_action_raw.shape != (count,):
                    raise ValueError(
                        "next_prev_action must have shape [count]"
                    )
                if prev_action_raw.dtype == torch.bool:
                    raise ValueError(
                        "next_prev_action must be integer action indices"
                    )
                if torch.is_floating_point(prev_action_raw):
                    if not bool(
                        (prev_action_raw == prev_action_raw.round()).all()
                    ):
                        raise ValueError(
                            "next_prev_action must be integer action indices"
                        )
                prev_action = prev_action_raw.long()
                if not bool(
                    ((prev_action >= 0) & (prev_action <= 4)).all()
                ):
                    raise ValueError("next_prev_action must be in [0,4]")
                delta = _as_tensor(
                    batch.get("next_prev_delta_s_f64", batch["next_prev_delta_s"]),
                    torch,
                    self.device,
                    dtype=torch.float64,
                )
                if delta.shape != (count,):
                    raise ValueError(
                        "next_prev_delta_s must have shape [count]"
                    )
                if not bool(
                    (torch.isfinite(delta) & (delta >= 0)).all()
                ):
                    raise ValueError(
                        "next_prev_delta_s must be finite and non-negative"
                    )
                prev_pmf = _as_tensor(
                    batch["next_prev_pmf"],
                    torch,
                    self.device,
                    dtype=torch.float64,
                )
                if prev_pmf.shape != (count, 17):
                    raise ValueError("next_prev_pmf must have shape [count,17]")
                if not bool(
                    (torch.isfinite(prev_pmf) & (prev_pmf >= 0)).all()
                ):
                    raise ValueError(
                        "next_prev_pmf must be finite and non-negative"
                    )
                ext_costs = _as_tensor(
                    batch.get("next_edge_ext_costs_f64", batch["next_edge_ext_costs"]),
                    torch,
                    self.device,
                    dtype=torch.float64,
                )
                if ext_costs.shape != (count, 4):
                    raise ValueError(
                        "next_edge_ext_costs must have shape [count,4]"
                    )
                if not bool(
                    (torch.isfinite(ext_costs) & (ext_costs >= 0)).all()
                ):
                    raise ValueError(
                        "next_edge_ext_costs must be finite and non-negative"
                    )
                data["next_has_prev"] = has_prev
                data["next_prev_action"] = prev_action
                data["next_prev_delta_s"] = delta
                data["next_prev_pmf"] = prev_pmf
                data["next_edge_ext_costs"] = ext_costs
            elif self.sdsrl_context_required:
                raise ValueError(
                    "SDS-RL selector context requires next_has_prev, "
                    "next_prev_action, next_prev_delta_s, next_prev_pmf and "
                    "next_edge_ext_costs"
                )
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

        if self.terminal or (self.round_replay and not self._fitting):
            raise RuntimeError("updates require round fitting")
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
        if self.distributional:
            return self._train_step_distributional(
                data, shard, materialize=materialize
            )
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
            if self.externality_mode == "dispatch_utility":
                discount = torch.exp(-self.survival_kappa * data["dt_s"])
                expected = -data["dispatch_externality_cost"] + discount * (
                    data["rewards"] + bootstrap
                )
            elif self.survival_kappa > 0.0:
                discount = torch.exp(-self.survival_kappa * data["dt_s"])
                expected = discount * (data["rewards"] + bootstrap)
            else:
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
        if self.terminal:
            raise ValueError("terminal policy requires terminal inference")
        from .models import edge_policy_actions, greedy_actions

        if self.observation == "edge_tree" and self.distributional:
            from .models import _as_legal_masks, sdsrl_base_utility, sdsrl_softmax

            torch = self.torch
            values = observations
            if isinstance(values, torch.Tensor):
                values = values.detach().cpu().numpy()
            with torch.inference_mode():
                x = _as_tensor(values, torch, self.device, dtype=torch.float32)
                if x.ndim != 2 or not len(x) or not bool(torch.isfinite(x).all()):
                    raise ValueError("expected finite non-empty edge observations")
                self._sat_ids(sat_ids, len(x))
                legal = _as_tensor(
                    _as_legal_masks(legal_masks), torch, self.device
                )
                if legal.shape != (len(x), 5):
                    raise ValueError("expected one legal mask per observation")
                legal = legal.clone()
                legal[:, 1:] &= ~legal[:, :1]
                terminal_mask = torch.zeros(
                    len(x), dtype=torch.bool, device=self.device
                )
                if terminal is not None:
                    raw = (
                        terminal.detach().cpu().numpy()
                        if isinstance(terminal, torch.Tensor)
                        else np.asarray(terminal)
                    )
                    if raw.dtype != np.bool_:
                        if not np.isin(raw, (0, 1)).all():
                            raise ValueError(
                                "terminal flags must be boolean or 0/1"
                            )
                        raw = raw.astype(np.bool_)
                    if raw.ndim == 0:
                        raw = np.full(len(x), bool(raw), dtype=np.bool_)
                    if raw.shape != (len(x),):
                        raise ValueError(
                            "terminal flags must match leading observations"
                        )
                    terminal_mask = torch.as_tensor(
                        raw, dtype=torch.bool, device=self.device
                    )
                has_legal = legal.any(dim=1)
                if bool((~has_legal & ~terminal_mask).any()):
                    raise ValueError(
                        "nonterminal observations must have at least one legal action"
                    )
                network = self._online[0]
                logits = self._distributional_logits(network, x, legal)
                pmfs = sdsrl_softmax(logits)
                base = sdsrl_base_utility(
                    pmfs[:, 1:5, :],
                    self.sdsrl_utility_kind,
                    survival_kappa_per_s=self.survival_kappa,
                    deadline_s=self.sdsrl_deadline_s,
                    tail_tau_s=self.sdsrl_tail_tau_s,
                    tail_lambda=self.sdsrl_tail_lambda,
                    cvar_alpha=self.sdsrl_cvar_alpha,
                )
                scores = torch.full(
                    (len(x), 5),
                    0.0,
                    dtype=torch.float64,
                    device=self.device,
                )
                scores[:, 1:5] = base
                masked = scores.masked_fill(~legal, -torch.inf)
                actions = masked.argmax(dim=1)
                actions = torch.where(
                    has_legal, actions, torch.full_like(actions, -1)
                )
            return actions.detach().cpu().numpy().astype(np.int64)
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

    def terminal_logits(self, observations, legal):
        if not self.terminal:
            raise ValueError("terminal network required")
        with self.torch.no_grad():
            return self._online[0](self.torch.as_tensor(observations, dtype=self.torch.float32),
                                   self.torch.as_tensor(legal, dtype=self.torch.bool)).numpy()

    def begin_round(self, index, steps=512):
        if (not self.round_replay or self._old is not None or self._aborted or index != self.round_index
                or type(steps) is not int or steps < 2 or steps % 2 or (index and self.round_steps != steps)):
            raise ValueError("invalid round barrier or update budget")
        self.round_steps = steps
        self._old = copy.deepcopy(self._online[0]).eval().requires_grad_(False)
        self._old_digest = _digest(self._old)
        return self._old.flat_tensor().detach().numpy().copy()[None, :]

    def _terminal_step(self, batch):
        from .models import terminal_loss, terminal_utility, proximal_log_target, policy_kl
        torch = self.torch
        network = self._online[0]
        optimizer = self._optimizers[0]
        optimizer.zero_grad(set_to_none=True)
        x = torch.as_tensor(batch["states"])
        mask = torch.as_tensor(batch["legal"]).bool()
        actions = torch.as_tensor(batch["actions"]).long()
        rows = torch.arange(len(x))
        if not mask[rows, actions].all():
            raise ValueError("invalid recorded action")
        logits = network(x, mask)
        critic = terminal_loss(logits[rows, actions], batch["T_s"], batch["state"], batch["R"])
        loss = critic
        actor = None
        if self._teacher is not None:
            with torch.no_grad():
                target = proximal_log_target(self._old(x, mask)[..., 35],
                                             terminal_utility(self._teacher(x, mask)), mask)
            actor = policy_kl(target, logits[..., 35], mask)
            loss = loss + actor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        self._state.train_calls[0] += 1
        return dict(loss=loss.item(), q_loss=critic.item(), actor_loss=None if actor is None else actor.item(),
                    steps=self.train_counts[0], train_count=self.train_counts[0], agent=0)

    def fit_round(self, stores, callback=None):
        from .models import masked_log_policy, policy_kl
        if self._old is None or self._fitting:
            raise RuntimeError("no round open")
        self._fitting = True
        try:
            if len(stores) != 4 or _digest(self._online[0]) != self._old_digest:
                raise ValueError("incomplete or mutated collection")
            rngs, eligible, lengths, reports = [], [], [], []
            packet_ids = []
            for r, store in enumerate(stores):
                if (store.policy_digest != self._old_digest or store.regime != r
                        or store.episode != 4*self.round_index+r or store.terminal != self.terminal):
                    raise ValueError("round policy or regime mismatch")
                ids = np.array(store.eligible)
                if len(ids) < 64:
                    raise ValueError("insufficient settled replay")
                eligible.append(ids)
                rngs.append(np.random.default_rng([self.config["seed"], self.round_index, r, 7]))
                if self.terminal:
                    ledger = store.ledger
                    lengths.append([y[3] for y in ledger])
                    reports.append(_collection_report(store, self._old, ledger))
                else:
                    packet_ids.append(np.asarray(store.packet_traces))
                    reports.append(dict(eligible_rows=len(ids), counters=store.counters))
            seen, packets = set(), set()
            start = self.train_counts[0]
            teacher_digest = None
            self._online[0].train()
            for step in range(1, self.round_steps + 1):
                batch = _round_batch(stores, eligible, lengths, rngs, packet_ids)
                if self.terminal:
                    packets.update(zip(batch["episode"], batch["trace"]))
                    seen.update(zip(batch["episode"], batch["trace"], batch["h"]))
                    metrics = self._terminal_step(batch)
                else:
                    packets.update(zip(batch["episode_id"], batch.pop("packet_trace")))
                    seen.update(zip(batch["episode_id"], batch["global_index"]))
                    metrics = self.train_step_metrics(batch)
                if self.terminal and step == self.round_steps // 2:
                    self._teacher = copy.deepcopy(self._online[0]).eval().requires_grad_(False)
                    teacher_digest = _digest(self._teacher)
                if callback:
                    callback(metrics)
            if (self.train_counts[0] - start != self.round_steps or _digest(self._old) != self._old_digest
                    or (self.terminal and _digest(self._teacher) != teacher_digest)):
                raise RuntimeError("round counters or immutable snapshot changed")
            empirical_kl = None
            if self.terminal:
                with self.torch.no_grad():
                    x = self.torch.as_tensor(batch["states"])
                    mask = self.torch.as_tensor(batch["legal"]).bool()
                    current = masked_log_policy(self._online[0](x, mask)[..., 35], mask)
                    empirical_kl = policy_kl(current, self._old(x, mask)[..., 35], mask).item()
            self.round_index += 1
            return dict(regimes=reports, old_sha256=self._old_digest, teacher_sha256=teacher_digest,
                        optimizer_steps=self.round_steps, empirical_kl_last_batch=empirical_kl,
                        unique_packets=len(packets),
                        unique_decisions=len(seen), repeats=self.round_steps*256-len(seen))
        except BaseException:
            self._aborted = True
            raise
        finally:
            self._old = self._teacher = None
            self._fitting = False
            stores.clear()

    def _checkpoint_options(self) -> dict[str, Any]:
        options = {
            "routing": self.routing,
            "policy_mode": self.policy_mode,
            "gamma": self.gamma,
            "target_update_interval": self.target_update_interval,
            "learning_rate": _LEARNING_RATE,
        }
        if self.target_sync_mode == "polyak":
            options.update(target_sync_mode=self.target_sync_mode, polyak_tau=self.polyak_tau)
        if self.externality_mode == "dispatch_utility":
            options.update(
                externality_mode=self.externality_mode,
                externality_time_scale_s=self.config["learning"].get("externality_time_scale_s", 0.010),
                externality_price_per_s=self.config["learning"]["externality_price_per_s"],
            )
        if self.config["learning"]["reward"]["kind"] == "delivery_prob":
            options["reward_mode"] = "delivery_prob"
        if self.survival_kappa > 0.0:
            options["survival_kappa_per_s"] = self.survival_kappa
        if self.distributional:
            options.update(
                edge_distributional_bins=self.edge_distributional_bins,
                sdsrl_utility_kind=self.sdsrl_utility_kind,
                sdsrl_deadline_s=self.sdsrl_deadline_s,
                sdsrl_tail_tau_s=self.sdsrl_tail_tau_s,
                sdsrl_tail_lambda=self.sdsrl_tail_lambda,
                sdsrl_cvar_alpha=self.sdsrl_cvar_alpha,
                sdsrl_overtaking_weight=self.sdsrl_overtaking_weight,
            )
            if self.sdsrl_overtaking_gate != "none":
                options["sdsrl_overtaking_gate"] = self.sdsrl_overtaking_gate
        if self.config["learning"].get("certified_hop_feasibility_mask"):
            options["certified_hop_feasibility_mask"] = True
        if self.grad_clip_norm > 0.0:
            options["grad_clip_norm"] = self.grad_clip_norm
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
        if self.v2:
            from .models import TERMINAL_MS, TAU_KL
            options["v2"] = dict(parent=29, row=51, input=204, head=36 if self.terminal else 17,
                                 scales=[6000, .025, .050, .100, .010, 8, 801, 4],
                                 control={k: self.config["control"][k] for k in (
                                     "enabled", "trigger", "interval_s", "vis_k", "enable_ddv",
                                     "local_telemetry_mode", "rl_use_causal_queue_pred", "ddv_beta_q",
                                     "ddv_tau_max_s", "ddv_local_queue_from_adv")},
                                 nominal=self.config["links"]["isl"]["constant_bps"])
            if self.terminal:
                options["v2"].update(grid_ms=list(TERMINAL_MS), head_order=["delivery_0_31",
                    "overflow", "failure", "joint_reorder", "actor"], tau_kl=TAU_KL, tau_exec=.10,
                    price_step=.25, price_limit=4, tick_s=.2, beta_bits=12000, clear_s=.001,
                    epsilon=.02, seed_version="splitmix64-fold-v1", batch_seed="PCG64-domain7",
                    utility=[.175, .01, .38, .430, .25, .10, .01, .99, 8],
                    price=learning.get("edge_capacity_price", False), marks=learning.get("edge_flow_marks", False),
                    feature_scales=dict(range_km=6000, propagation_s=.025, relative_s=.050, potential_s=.1,
                                        queue_s=.01, age_log_base=801, history=8, price=4,
                                        suffix_fallback_s=.5, orbital_fallback_s=.2))
        return options

    def _checkpoint_network_weights(self, networks: Any) -> Any:
        with self.torch.no_grad():
            return self.torch.stack(
                [network.flat_tensor().detach().cpu() for network in networks], dim=0
            ).contiguous()

    def _checkpoint_payload(self) -> dict[str, Any]:
        if self._old is not None or self._aborted:
            raise RuntimeError("checkpoint requires completed round")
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
        if self.round_replay:
            payload["round"] = self._round_contract(self.round_index, self.round_steps)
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
        if self.observation in ("gat", "edge_tree", "flat_mean", "neighbor_1hop"):
            if dict(model) != expected_model:
                kind = (
                    "GAT"
                    if self.observation == "gat"
                    else ("edge tree" if self.observation == "edge_tree" else self.observation)
                )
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

    def _round_contract(self, index, steps):
        return dict(index=index, steps=steps, teacher_step=steps//2 if self.terminal else None,
                    objective="terminal_then_joint" if self.terminal else "sdsrl",
                    episode_seed="leo-fast-training-episode-v1", windows=[2, 4096, 4],
                    batch=[4, 64], adam=[.001, .9, .999, 1e-8, 0], clip_norm=1)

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
        if self.round_replay or (self.mode == "frozen" and "round" in keys):
            expected_fields = expected_fields | {"round"}
            info = payload.get("round", {})
            if not isinstance(info, Mapping):
                raise ValueError("invalid round metadata")
            index, steps = info.get("index"), info.get("steps")
            if (not (self.distributional or self.terminal)
                    or type(index) is not int or index < 0 or type(steps) is not int or steps < 2 or steps % 2
                    or info != self._round_contract(index, steps)
                    or payload.get("train_calls") != [index * steps]):
                raise ValueError("invalid round checkpoint")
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

        if self._old is not None or self._aborted:
            raise RuntimeError("restore requires round barrier")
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
        if self.round_replay:
            info = payload["round"]
            optimizer = prepared.optimizers[0]
            if len(optimizer.param_groups) != 1 or (not info["index"] and optimizer.state):
                raise ValueError("invalid round optimizer table")
            for group in optimizer.param_groups:
                if (group["lr"], group["betas"], group["eps"], group["weight_decay"]) != (
                        .001, (.9, .999), 1e-8, 0):
                    raise ValueError("invalid Adam hyperparameters")
                for parameter in group["params"]:
                    state = optimizer.state.get(parameter)
                    if info["index"] and (not state or state["step"].item() != prepared.train_calls[0]
                            or any(state[k].shape != parameter.shape or not state[k].isfinite().all()
                                   for k in ("exp_avg", "exp_avg_sq"))):
                        raise ValueError("invalid round optimizer state")
            self.round_index, self.round_steps = info["index"], info["steps"]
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
