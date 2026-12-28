"""PyTorch Q-networks matching ``cpp_core/include/leo_core/inference.hpp``.

The flat parameter blocks are deliberate.  Their registration and concatenation
order is the cross-language ABI and must remain W1,b1,W2,b2,W3,b3 for the MLP.
For GAT the ABI is node W,b, per-head Wh, a_src, a_dst, self W, self b, then the
same MLP chain.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRAPH_NODES = 32
GRAPH_FEATURES = 18
GRAPH_ADJACENCY_OFFSET = GRAPH_NODES * GRAPH_FEATURES
GRAPH_READOUT_OFFSET = GRAPH_ADJACENCY_OFFSET + GRAPH_NODES * GRAPH_NODES
GRAPH_TAIL_OFFSET = GRAPH_READOUT_OFFSET + 4 * GRAPH_NODES
GAT_OBSERVATION_WIDTH = GRAPH_TAIL_OFFSET + 10
OBSERVATION_WIDTHS = {
    "neighbor_1hop": 26,
    "flat_mean": 14,
    "flat_edge_slots": 60,
    "gat": GAT_OBSERVATION_WIDTH,
}
EDGE_PARENT_FEATURES = 14
EDGE_EXTRA_PARENT_FEATURES = 2
EDGE_HORIZON_FEATURES = 2
EDGE_CHILD_FEATURES = 7
EDGE_CHILDREN = 3
EDGE_CHILD_HIDDEN = 8
EDGE_ROW_WIDTH = EDGE_PARENT_FEATURES + EDGE_CHILDREN * EDGE_CHILD_FEATURES + 1
EDGE_EXTENDED_ROW_WIDTH = EDGE_ROW_WIDTH + EDGE_EXTRA_PARENT_FEATURES
EDGE_BEST_ROW_WIDTH = EDGE_EXTENDED_ROW_WIDTH + 2
OBSERVATION_WIDTHS["edge_tree"] = 4 * EDGE_ROW_WIDTH
N_ACTIONS = 5
ACTION_NAMES = ("deliver", "north", "south", "east", "west")


def observation_width(kind: str) -> int:
    try:
        return OBSERVATION_WIDTHS[kind]
    except KeyError as exc:
        raise ValueError(f"unknown observation kind {kind!r}") from exc


class _FlatQNetwork(nn.Module):
    """Base class for modules with a stable flattened parameter ABI."""

    _flat_parameters: tuple[tuple[str, nn.Parameter], ...]
    input_width: int

    def flat_tensor(self) -> torch.Tensor:
        return torch.cat([parameter.reshape(-1) for _, parameter in self._flat_parameters])

    def flat_shapes(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return tuple((name, tuple(parameter.shape)) for name, parameter in self._flat_parameters)

    def load_flat(self, flat: torch.Tensor) -> None:
        flat = torch.as_tensor(flat, dtype=torch.float32, device=next(self.parameters()).device)
        if flat.ndim != 1 or flat.numel() != sum(p.numel() for _, p in self._flat_parameters):
            raise ValueError("flat weight vector has the wrong length")
        if not bool(torch.isfinite(flat).all()):
            raise ValueError("flat weights must be finite")
        offset = 0
        updated = []
        for _, parameter in self._flat_parameters:
            count = parameter.numel()
            updated.append(flat[offset : offset + count].reshape_as(parameter).clone())
            offset += count
        # All shape, length, and finiteness checks have passed before mutation.
        with torch.no_grad():
            for (_, parameter), value in zip(self._flat_parameters, updated, strict=True):
                parameter.copy_(value)


class MLPQNetwork(_FlatQNetwork):
    """Two-hidden-layer ReLU MLP with linear five-action output."""

    def __init__(self, input_width: int, hidden1: int, hidden2: int, seed: int = 0):
        super().__init__()
        if input_width <= 0 or hidden1 <= 0 or hidden2 <= 0:
            raise ValueError("network dimensions must be positive")
        self.input_width = int(input_width)
        self.w1 = nn.Parameter(torch.empty(hidden1, input_width))
        self.b1 = nn.Parameter(torch.empty(hidden1))
        self.w2 = nn.Parameter(torch.empty(hidden2, hidden1))
        self.b2 = nn.Parameter(torch.empty(hidden2))
        self.w3 = nn.Parameter(torch.empty(N_ACTIONS, hidden2))
        self.b3 = nn.Parameter(torch.empty(N_ACTIONS))
        self._flat_parameters = (
            ("w1", self.w1),
            ("b1", self.b1),
            ("w2", self.w2),
            ("b2", self.b2),
            ("w3", self.w3),
            ("b3", self.b3),
        )
        self.reset_parameters(seed)

    def reset_parameters(self, seed: int) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) & ((1 << 63) - 1))
        with torch.no_grad():
            for name, parameter in self._flat_parameters:
                if name.startswith("w"):
                    fan_in = parameter.shape[1]
                    bound = 1.0 / math.sqrt(fan_in)
                    parameter.uniform_(-bound, bound, generator=generator)
                else:
                    fan_in = next(
                        p.shape[1] for n, p in self._flat_parameters
                        if n.startswith("w") and p.shape[0] == parameter.shape[0]
                    )
                    bound = 1.0 / math.sqrt(fan_in)
                    parameter.uniform_(-bound, bound, generator=generator)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim != 2 or observations.shape[1] != self.input_width:
            raise ValueError(
                f"MLP observations must have shape [batch,{self.input_width}], "
                f"got {tuple(observations.shape)}"
            )
        hidden = torch.relu(F.linear(observations, self.w1, self.b1))
        hidden = torch.relu(F.linear(hidden, self.w2, self.b2))
        return F.linear(hidden, self.w3, self.b3)


class EdgeTreeQNetwork(_FlatQNetwork):
    """Shared scalar ISL scorer with optional masked child max aggregation."""

    def __init__(self, hidden1: int, hidden2: int, *, two_hop: bool,
                 auxiliary: bool = False, seed: int = 0,
                 use_slack_and_slope: bool = False,
                 sibling_context: bool = False,
                 edge_sibling_mode: str = "none",
                 edge_prior_gating: bool = False,
                 edge_horizon_features: bool = False,
                 fast_affine: bool = False,
                 edge_schema: str = "edge_tree_v1", edge_terminal: bool = False,
                 distributional_bins: int = 0):
        super().__init__()
        if edge_sibling_mode not in ("none", "mean", "best", "phys"):
            raise ValueError("invalid edge_sibling_mode")
        if type(distributional_bins) is not int or distributional_bins not in (0, 16):
            raise ValueError("edge_distributional_bins must be 0 or 16")
        if sibling_context and edge_sibling_mode == "none":
            edge_sibling_mode = "mean"
        self.v2 = edge_schema == "edge_tree_v2"
        if (edge_schema not in ("edge_tree_v1", "edge_tree_v2") or type(edge_terminal) is not bool
                or (edge_terminal and (not self.v2 or distributional_bins or auxiliary or edge_prior_gating))
                or (self.v2 and (not edge_horizon_features or not (edge_terminal or distributional_bins)))):
            raise ValueError("invalid edge head/schema combination")
        self.edge_terminal = edge_terminal
        self.distributional_bins = distributional_bins
        self.head_logits = 36 if edge_terminal else 17 if distributional_bins == 16 else 1
        self.fast_affine = bool(fast_affine)
        self.edge_sibling_mode = edge_sibling_mode
        self.sibling_context = edge_sibling_mode in ("mean", "best")
        self.use_slack_and_slope = use_slack_and_slope or edge_sibling_mode in ("best", "phys")
        self.row_width = EDGE_EXTENDED_ROW_WIDTH if self.use_slack_and_slope else EDGE_ROW_WIDTH
        if edge_sibling_mode in ("best", "phys"):
            self.row_width = EDGE_BEST_ROW_WIDTH
        if edge_horizon_features:
            self.row_width += EDGE_HORIZON_FEATURES
        if self.v2:
            self.row_width = 51
        self.parent_features = self.row_width - EDGE_CHILDREN * EDGE_CHILD_FEATURES - 1
        self.input_width = 4 * self.row_width
        width = self.parent_features + (EDGE_CHILD_HIDDEN if two_hop else 0)
        # Avoid perturbing the caller's RNG or letting the auxiliary module
        # change the initialization of the deployed parameters.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) & ((1 << 63) - 1))
            self.child = nn.Linear(EDGE_CHILD_FEATURES, EDGE_CHILD_HIDDEN) if two_hop else None
            self.parent1 = nn.Linear(width, hidden1)
            self.parent2 = nn.Linear(hidden1 * (2 if self.sibling_context else 1), hidden2)
            self.score = nn.Linear(hidden2, self.head_logits)
            if edge_terminal:
                with torch.no_grad():
                    self.score.weight[35].zero_()
                    self.score.bias[35].zero_()
            # Append W_g, b_g after score.bias in the deployed flat ABI.
            self.gate = nn.Linear(hidden1, 1) if edge_prior_gating else None
            if self.gate is not None:
                nn.init.constant_(self.gate.bias, 2.0)
            self._flat_parameters = tuple(self.named_parameters())
            self.auxiliary = nn.Linear(hidden1, 2) if auxiliary else None

    def _edge_affine(self, inputs: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        if self.fast_affine:
            return F.linear(inputs, layer.weight, layer.bias)
        # Accumulate along the feature axis independently for each edge.
        # A batched GEMM can round the same edge differently in another tile.
        products = inputs.unsqueeze(-2) * layer.weight
        return products.cumsum(dim=-1)[..., -1] + layer.bias

    def encode(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if observations.ndim != 2 or observations.shape[1] != self.input_width:
            raise ValueError(f"edge_tree observations must have shape [batch,{self.input_width}]")
        rows = observations.reshape(-1, 4, self.row_width)
        parent = rows[..., :self.parent_features]
        if self.child is not None:
            children = rows[..., self.parent_features:-1].reshape(
                -1, 4, EDGE_CHILDREN, EDGE_CHILD_FEATURES
            )
            child_vectors = self._edge_affine(children, self.child).relu()
            child_vectors = child_vectors.masked_fill(children[..., :1] == 0, 0.0)
            parent = torch.cat((parent, child_vectors.amax(dim=2)), dim=-1)
        return self._edge_affine(parent, self.parent1).relu(), rows[..., 0] != 0

    def prior_gate(self, encoded: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """One coefficient per state. Encoded features are nonnegative after ReLU."""
        if self.gate is None:
            return encoded.new_ones(encoded.shape[0])
        pooled = encoded.masked_fill(~valid[..., None], 0.0).amax(dim=1)
        return self._edge_affine(pooled, self.gate).squeeze(-1).sigmoid()

    def score_edges(self, encoded: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.edge_sibling_mode == "best":
            other = valid[:, None, :] & ~torch.eye(4, dtype=torch.bool, device=valid.device)
            best = encoded[:, None].masked_fill(~other[..., None], -torch.inf).amax(dim=2)
            baseline = torch.where(other.any(dim=2, keepdim=True), best, encoded)
            encoded = torch.cat((encoded, encoded - baseline), dim=-1)
        elif self.sibling_context:
            weights = valid.to(encoded.dtype).unsqueeze(-1)
            count = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (encoded * weights).sum(dim=1, keepdim=True) / count
            encoded = torch.cat((encoded, encoded - mean), dim=-1)
        hidden = self._edge_affine(encoded, self.parent2).relu()
        if self.head_logits == 1:
            scores = self._edge_affine(hidden, self.score).squeeze(-1)
            scores = scores.masked_fill(~valid, 0.0)
            return torch.cat((torch.zeros_like(scores[:, :1]), scores), dim=1)
        logits = self._edge_affine(hidden, self.score)
        logits = logits.masked_fill(~valid[..., None], 0.0)
        leading = torch.zeros_like(logits[:, :1])
        return torch.cat((leading, logits), dim=1)

    def forward(self, observations: torch.Tensor, legal=None) -> torch.Tensor:
        if self.v2 and not torch.isfinite(observations).all():
            raise ValueError("nonfinite v2 observation")
        hidden, valid = self.encode(observations)
        if legal is not None:
            if legal.shape != (len(observations), 5) or legal[:, 0].any():
                raise ValueError("invalid legal ISL mask")
            valid = valid & legal[:, 1:].bool()
        result = self.score_edges(hidden, valid)
        if self.v2 and not torch.isfinite(result).all():
            raise ValueError("nonfinite v2 logits")
        return result


class GATQNetwork(_FlatQNetwork):
    """One-to-three-layer GAT encoder followed by the contract MLP.

    The layer-1 flat parameter order is byte-for-byte compatible with the v1
    ABI. Additional layers append one ``wh, a_src, a_dst, self_w, self_b``
    block each. The node projection is shared and applied once.
    """

    def __init__(
        self,
        hidden_width: int,
        heads: int,
        hidden1: int,
        hidden2: int,
        seed: int = 0,
        *,
        gat_layers: int = 1,
    ):
        super().__init__()
        if hidden_width <= 0 or heads <= 0 or hidden_width % heads:
            raise ValueError("gat_hidden must be positive and divisible by gat_heads")
        if hidden1 <= 0 or hidden2 <= 0:
            raise ValueError("MLP hidden dimensions must be positive")
        if type(gat_layers) is not int or gat_layers not in (1, 2, 3):
            raise ValueError("gat_layers must be an integer in {1,2,3}")
        self.hidden_width = int(hidden_width)
        self.heads = int(heads)
        self.depth = self.hidden_width // self.heads
        self.gat_layers = int(gat_layers)
        self.input_width = GAT_OBSERVATION_WIDTH

        self.node_w = nn.Parameter(torch.empty(hidden_width, GRAPH_FEATURES))
        self.node_b = nn.Parameter(torch.empty(hidden_width))
        layer_parameters: list[tuple[nn.Parameter, ...]] = []
        layer_names: list[tuple[str, ...]] = []
        for layer in range(1, self.gat_layers + 1):
            suffix = "" if layer == 1 else f"_{layer}"
            parameters = (
                nn.Parameter(torch.empty(heads, self.depth, hidden_width)),
                nn.Parameter(torch.empty(heads, self.depth)),
                nn.Parameter(torch.empty(heads, self.depth)),
                nn.Parameter(torch.empty(hidden_width, hidden_width)),
                nn.Parameter(torch.empty(hidden_width)),
            )
            names = (
                f"wh{suffix}", f"a_src{suffix}", f"a_dst{suffix}",
                f"self_w{suffix}", f"self_b{suffix}",
            )
            for name, parameter in zip(names, parameters, strict=True):
                setattr(self, name, parameter)
            layer_parameters.append(parameters)
            layer_names.append(names)
        self._layers = tuple(layer_parameters)

        self.w1 = nn.Parameter(torch.empty(hidden1, 4 * hidden_width + 10))
        self.b1 = nn.Parameter(torch.empty(hidden1))
        self.w2 = nn.Parameter(torch.empty(hidden2, hidden1))
        self.b2 = nn.Parameter(torch.empty(hidden2))
        self.w3 = nn.Parameter(torch.empty(N_ACTIONS, hidden2))
        self.b3 = nn.Parameter(torch.empty(N_ACTIONS))
        flattened: list[tuple[str, nn.Parameter]] = [
            ("node_w", self.node_w),
            ("node_b", self.node_b),
        ]
        for names, parameters in zip(layer_names, self._layers, strict=True):
            flattened.extend(zip(names, parameters, strict=True))
        flattened.extend((
            ("w1", self.w1),
            ("b1", self.b1),
            ("w2", self.w2),
            ("b2", self.b2),
            ("w3", self.w3),
            ("b3", self.b3),
        ))
        self._flat_parameters = tuple(flattened)
        self.reset_parameters(seed)

    def reset_parameters(self, seed: int) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) & ((1 << 63) - 1))
        with torch.no_grad():
            for name, parameter in self._flat_parameters:
                if name.endswith("_b"):
                    fan_in = parameter.numel()
                elif "a_src" in name or "a_dst" in name:
                    fan_in = parameter.shape[-1]
                else:
                    fan_in = parameter.shape[-1]
                bound = 1.0 / math.sqrt(max(1, fan_in))
                parameter.uniform_(-bound, bound, generator=generator)

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim != 2 or observations.shape[1] != GAT_OBSERVATION_WIDTH:
            raise ValueError(
                f"GAT observations must have shape [batch,{GAT_OBSERVATION_WIDTH}], "
                f"got {tuple(observations.shape)}"
            )
        node = observations[:, :GRAPH_ADJACENCY_OFFSET].reshape(
            -1, GRAPH_NODES, GRAPH_FEATURES
        )
        adjacency = observations[:, GRAPH_ADJACENCY_OFFSET:GRAPH_READOUT_OFFSET].reshape(
            -1, GRAPH_NODES, GRAPH_NODES
        )
        readout = observations[:, GRAPH_READOUT_OFFSET:GRAPH_TAIL_OFFSET].reshape(
            -1, 4, GRAPH_NODES
        )
        tail = observations[:, GRAPH_TAIL_OFFSET:]
        valid = node[:, :, 7] != 0
        valid_mask = valid.unsqueeze(-1)
        hidden = torch.relu(F.linear(node, self.node_w, self.node_b)) * valid_mask
        edges = adjacency.bool() & valid_mask & valid.unsqueeze(1)
        edges_4d = edges.unsqueeze(1)
        invalid_edges_4d = ~edges_4d
        has_edge_4d = edges.any(dim=-1, keepdim=True).unsqueeze(1)
        for layer_index, (wh, a_src, a_dst, self_w, self_b) in enumerate(self._layers):
            projected = torch.einsum("bni,hdi->bhnd", hidden, wh)
            source = torch.einsum("bhnd,hd->bhn", projected, a_src)
            destination = torch.einsum("bhnd,hd->bhn", projected, a_dst)
            logits = F.leaky_relu(
                destination.unsqueeze(-1) + source.unsqueeze(-2), 0.2
            )
            logits = logits.masked_fill(invalid_edges_4d, -torch.inf)
            logits = torch.where(has_edge_4d, logits, 0.0)
            attention = logits.softmax(dim=-1) * edges_4d
            messages = (attention @ projected).transpose(1, 2).reshape(
                -1, GRAPH_NODES, self.hidden_width
            )
            transformed = torch.relu(F.linear(hidden, self_w, self_b) + messages)
            if layer_index > 0:
                transformed = transformed + hidden
            hidden = transformed * valid_mask
        readout = readout * valid.unsqueeze(1)
        pooled = (readout @ hidden) / readout.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.cat((pooled.flatten(1), tail), dim=1)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(observations)
        hidden = torch.relu(F.linear(encoded, self.w1, self.b1))
        hidden = torch.relu(F.linear(hidden, self.w2, self.b2))
        return F.linear(hidden, self.w3, self.b3)


MLP = MLPQNetwork
GAT = GATQNetwork


def build_network(
    observation: str,
    hidden1: int,
    hidden2: int,
    gat_hidden: int,
    gat_heads: int,
    *,
    seed: int = 0,
    gat_layers: int = 1,
    edge_two_hop: bool = False,
    edge_horizon_features: bool = False,
    edge_use_slack_and_slope: bool = False,
    edge_sibling_context: bool = False,
    edge_sibling_mode: str = "none",
    edge_prior_gating: bool = False,
    edge_distributional_bins: int = 0,
    edge_schema: str = "edge_tree_v1", edge_terminal: bool = False,
) -> _FlatQNetwork:
    if observation == "edge_tree":
        return EdgeTreeQNetwork(
            hidden1, hidden2, two_hop=edge_two_hop, seed=seed,
            use_slack_and_slope=edge_use_slack_and_slope,
            edge_horizon_features=edge_horizon_features,
            sibling_context=edge_sibling_context,
            edge_sibling_mode=edge_sibling_mode,
            edge_prior_gating=edge_prior_gating,
            distributional_bins=edge_distributional_bins,
            edge_schema=edge_schema, edge_terminal=edge_terminal,
        )
    if observation == "gat":
        return GATQNetwork(
            gat_hidden, gat_heads, hidden1, hidden2, seed,
            gat_layers=gat_layers,
        )
    return MLPQNetwork(observation_width(observation), hidden1, hidden2, seed)


def _as_legal_masks(legal_masks: Any) -> np.ndarray:
    if isinstance(legal_masks, torch.Tensor):
        legal = legal_masks.detach().cpu().numpy()
    else:
        legal = np.asarray(legal_masks)
    if legal.ndim < 1 or legal.shape[-1] != N_ACTIONS:
        raise ValueError(f"legal masks must have trailing dimension {N_ACTIONS}")
    if legal.dtype != np.bool_:
        if not np.isin(legal, (0, 1)).all():
            raise ValueError("legal masks must be boolean or 0/1")
        legal = legal.astype(np.bool_)
    return legal


def bounded_residual_scores(
    prior_scores: Any,
    residual_scores: Any,
    legal_masks: Any,
    beta: float,
) -> np.ndarray:
    """Combine a native DBPR prior with a bounded learned residual.

    This mirrors ``InferenceEngine::choose`` for the Residual-BP path.  Native
    routing owns the prior itself; this helper exists for model-side validation
    and offline inspection, not as a replacement for the native prior.
    """

    if type(beta) not in (int, float) or not math.isfinite(float(beta)) or beta < 0:
        raise ValueError("residual beta must be finite and non-negative")
    if isinstance(prior_scores, torch.Tensor):
        prior = prior_scores.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        prior = np.asarray(prior_scores, dtype=np.float64)
    if isinstance(residual_scores, torch.Tensor):
        residual = residual_scores.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        residual = np.asarray(residual_scores, dtype=np.float64)
    legal = _as_legal_masks(legal_masks)
    if prior.shape != legal.shape or residual.shape != legal.shape:
        raise ValueError("prior, residual, and legal masks must have matching shapes")
    if not np.isfinite(prior).all() or not np.isfinite(residual).all():
        raise ValueError("prior and residual scores must be finite")
    return prior + np.clip(residual, -float(beta), float(beta))


def masked_action_probabilities(
    logits: Any,
    legal_masks: Any,
    *,
    terminal: Any | None = None,
) -> np.ndarray:
    """Stable softmax over legal actions, matching the native stochastic path."""

    if isinstance(logits, torch.Tensor):
        values = logits.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        values = np.asarray(logits, dtype=np.float64)
    legal = _as_legal_masks(legal_masks)
    if values.shape != legal.shape:
        raise ValueError(f"logits shape {values.shape} does not match masks {legal.shape}")
    if not np.isfinite(values).all():
        raise ValueError("logits must be finite")
    terminal_mask = np.zeros(values.shape[:-1], dtype=np.bool_)
    if terminal is not None:
        raw = terminal.detach().cpu().numpy() if isinstance(terminal, torch.Tensor) else np.asarray(terminal)
        if raw.dtype != np.bool_:
            if not np.isin(raw, (0, 1)).all():
                raise ValueError("terminal flags must be boolean or 0/1")
            raw = raw.astype(np.bool_)
        if raw.ndim == 0:
            raw = np.full(values.shape[:-1], bool(raw), dtype=np.bool_)
        if raw.shape != values.shape[:-1]:
            raise ValueError("terminal flags must match the leading logits dimensions")
        terminal_mask = raw
    has_legal = legal.any(axis=-1)
    if np.any(~has_legal & ~terminal_mask):
        raise ValueError("nonterminal observations must have at least one legal action")
    probabilities = np.zeros(values.shape, dtype=np.float64)
    flat_values = values.reshape(-1, N_ACTIONS)
    flat_legal = legal.reshape(-1, N_ACTIONS)
    flat_probabilities = probabilities.reshape(-1, N_ACTIONS)
    for row, choices in enumerate(flat_legal):
        if not choices.any():
            continue
        legal_logits = flat_values[row, choices]
        shifted = np.exp(legal_logits - np.max(legal_logits))
        total = float(shifted.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("stochastic logits failed softmax normalization")
        flat_probabilities[row, choices] = shifted / total
    return probabilities


def sample_stochastic_actions(
    logits: Any,
    legal_masks: Any,
    *,
    rng: np.random.Generator | None = None,
    terminal: Any | None = None,
) -> np.ndarray:
    """Sample one legal action per row from the native-style softmax."""

    probabilities = masked_action_probabilities(logits, legal_masks, terminal=terminal)
    generator = rng if rng is not None else np.random.default_rng()
    flat = probabilities.reshape(-1, N_ACTIONS)
    result = np.empty(flat.shape[0], dtype=np.int64)
    for row, row_probabilities in enumerate(flat):
        total = float(row_probabilities.sum())
        if total == 0.0:
            result[row] = -1
            continue
        result[row] = int(generator.choice(N_ACTIONS, p=row_probabilities / total))
    return result.reshape(probabilities.shape[:-1])


def edge_policy_actions(q_values: Any, observations: Any, legal_masks: Any, *,
                        alpha: float, floor: float, terminal: Any | None,
                        gate: np.ndarray | None = None, dead_end_scores: Any | None = None,
                        dead_end_penalty: float = 3.0) -> np.ndarray:
    """Mirror native edge inference, including mandatory downlink service."""
    legal = _as_legal_masks(legal_masks).copy()
    legal[..., 1:] &= ~legal[..., :1]
    scores = np.asarray(q_values, dtype=np.float32).copy()
    if alpha > 0:
        observations_arr = np.asarray(observations, dtype=np.float64)
        if observations_arr.ndim == 3 and observations_arr.shape[-2] == 4:
            rows = observations_arr
        else:
            width = observations_arr.shape[-1] // 4
            rows = observations_arr.reshape(-1, 4, width)
        valid = legal.reshape(-1, N_ACTIONS)[:, 1:]
        prior = (2 * rows[..., 2] - 4 * rows[..., -1] - rows[..., 4]
                 - 2 * rows[..., 5] - rows[..., 8] + rows[..., 10] - 0.5 * rows[..., 12])
        masked = np.where(valid, prior, -np.inf)
        maximum = masked.max(axis=1, keepdims=True)
        mass = np.exp(masked - np.where(np.isfinite(maximum), maximum, 0.0))
        count = valid.sum(axis=1, keepdims=True)
        probabilities = (1 - floor) * mass / np.maximum(1.0, mass.sum(axis=1, keepdims=True))
        probabilities += floor / np.maximum(1, count)
        log_prior = np.log(np.where(valid, probabilities, 1.0)).astype(np.float32)
        if dead_end_scores is not None:
            decay = np.asarray(dead_end_scores, dtype=np.float32)
            if decay.shape != valid.shape or not np.all((decay >= 0) & (decay <= 1)):
                raise ValueError("expected four dead-end scores in [0, 1] per observation")
            log_prior -= np.float32(dead_end_penalty) * decay
        scale = np.float32(alpha)
        if gate is not None:
            scale = scale * np.asarray(gate, dtype=np.float32).reshape(-1, 1)
        scores.reshape(-1, N_ACTIONS)[:, 1:] += scale * log_prior
    return greedy_actions(scores, legal, terminal=terminal)


def greedy_actions(
    q_values: Any,
    legal_masks: Any,
    *,
    terminal: Any | None = None,
) -> np.ndarray:
    """Stable legal argmax; terminal no-legal rows return ``-1``.

    A nonterminal row with no legal action is an invariant violation and raises.
    Exhausted legal values are never converted to log probabilities, so the
    terminal sentinel cannot emit NaN.
    """

    if isinstance(q_values, torch.Tensor):
        q = q_values.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        q = np.asarray(q_values, dtype=np.float32)
    legal = _as_legal_masks(legal_masks)
    if q.shape != legal.shape:
        raise ValueError(f"q_values shape {q.shape} does not match masks {legal.shape}")
    if not np.isfinite(q).all():
        raise ValueError("q_values must be finite")
    terminal_mask = np.zeros(q.shape[:-1], dtype=np.bool_)
    if terminal is not None:
        terminal_arr = (
            terminal.detach().cpu().numpy()
            if isinstance(terminal, torch.Tensor)
            else np.asarray(terminal)
        )
        if terminal_arr.dtype != np.bool_:
            if not np.isin(terminal_arr, (0, 1)).all():
                raise ValueError("terminal flags must be boolean or 0/1")
            terminal_arr = terminal_arr.astype(np.bool_)
        if terminal_arr.ndim == 0:
            terminal_arr = np.full(q.shape[:-1], bool(terminal_arr), dtype=np.bool_)
        if terminal_arr.shape != q.shape[:-1]:
            raise ValueError("terminal flags must match the leading q_values dimensions")
        terminal_mask = terminal_arr
    has_legal = legal.any(axis=-1)
    if np.any(~has_legal & ~terminal_mask):
        raise ValueError("nonterminal observations must have at least one legal action")
    masked = np.where(legal, q, -np.inf)
    actions = np.argmax(masked, axis=-1).astype(np.int64)
    actions[~has_legal] = -1
    return actions


def epsilon_greedy_actions(
    q_values: Any,
    legal_masks: Any,
    epsilon: float,
    *,
    rng: np.random.Generator | None = None,
    terminal: Any | None = None,
) -> np.ndarray:
    if not math.isfinite(float(epsilon)) or not 0.0 <= float(epsilon) <= 1.0:
        raise ValueError("epsilon must be finite in [0, 1]")
    generator = rng if rng is not None else np.random.default_rng()
    legal = _as_legal_masks(legal_masks)
    greedy = greedy_actions(q_values, legal, terminal=terminal)
    flat_legal = legal.reshape(-1, N_ACTIONS)
    result = greedy.reshape(-1).copy()
    for row, choices in enumerate(flat_legal):
        if result[row] < 0 or generator.random() >= float(epsilon):
            continue
        legal_indices = np.flatnonzero(choices)
        result[row] = int(generator.choice(legal_indices))
    return result.reshape(greedy.shape)


SDSRL_LATENCY_BINS = 16
SDSRL_ATOMS = 17
SDSRL_LATENCY_BIN_CENTERS_S = (
    0.0, 0.010, 0.020, 0.030, 0.040, 0.055, 0.075, 0.100,
    0.130, 0.170, 0.220, 0.300, 0.450, 0.750, 1.300, 2.500,
)
SDSRL_UTILITY_DEFAULTS = {
    "utility_kind": "deadline_hinge",
    "survival_kappa_per_s": 0.0,
    "deadline_s": 0.120,
    "tail_tau_s": 0.150,
    "tail_lambda": 1.0,
    "cvar_alpha": 0.01,
}


def _sdsrl_is_torch(*values: Any) -> bool:
    return any(isinstance(value, torch.Tensor) for value in values)


def _sdsrl_as(value: Any, dtype: Any, like: Any | None = None) -> Any:
    if _sdsrl_is_torch(like):
        if isinstance(value, torch.Tensor):
            return value.to(device=like.device, dtype=dtype)
        return torch.as_tensor(value, device=like.device, dtype=dtype)
    return np.asarray(value, dtype=dtype)


def _sdsrl_centers(like: Any = None) -> Any:
    if _sdsrl_is_torch(like):
        return torch.tensor(
            SDSRL_LATENCY_BIN_CENTERS_S, dtype=torch.float64, device=like.device
        )
    return np.asarray(SDSRL_LATENCY_BIN_CENTERS_S, dtype=np.float64)


def sdsrl_softmax(logits: Any, dim: int = -1) -> Any:
    """Stable softmax of the 17 defective-delivery logits (double precision)."""

    if _sdsrl_is_torch(logits):
        values = logits.to(dtype=torch.float64)
        if values.shape[-1] != SDSRL_ATOMS:
            raise ValueError("SDS-RL softmax expects trailing dimension 17")
        if not bool(torch.isfinite(values).all()):
            raise ValueError("SDS-RL logits must be finite")
        return torch.softmax(values, dim=dim)
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] != SDSRL_ATOMS:
        raise ValueError("SDS-RL softmax expects trailing dimension 17")
    if not np.isfinite(values).all():
        raise ValueError("SDS-RL logits must be finite")
    maximum = np.max(values, axis=dim, keepdims=True)
    exponentials = np.exp(values - maximum)
    return exponentials / np.sum(exponentials, axis=dim, keepdims=True)


def sdsrl_conditional_upper_cvar(delivery_masses: Any, cvar_alpha: float = 0.01) -> Any:
    """Conditional upper-tail CVaR over the ordered delivery masses in O(K)."""

    if not math.isfinite(float(cvar_alpha)) or not 0.0 < float(cvar_alpha) <= 1.0:
        raise ValueError("SDS-RL cvar_alpha must be in (0, 1]")
    torch_backend = _sdsrl_is_torch(delivery_masses)
    if torch_backend:
        masses = delivery_masses.to(dtype=torch.float64)
        if masses.shape[-1] == SDSRL_ATOMS:
            masses = masses[..., :SDSRL_LATENCY_BINS]
        elif masses.shape[-1] != SDSRL_LATENCY_BINS:
            raise ValueError("conditional upper CVaR expects 16 delivery masses")
        if not bool(torch.isfinite(masses).all()) or bool((masses < 0).any()):
            raise ValueError("SDS-RL delivery masses must be finite and nonnegative")
        centers = _sdsrl_centers(masses)
        delivered = masses.sum(dim=-1)
        safe = delivered > 1e-8
        denominator = torch.where(safe, delivered, torch.ones_like(delivered))
        remaining = torch.full_like(delivered, float(cvar_alpha))
        weighted = torch.zeros_like(delivered)
        for index in range(SDSRL_LATENCY_BINS - 1, -1, -1):
            mass = masses[..., index] / denominator
            take = torch.minimum(mass, remaining)
            weighted = weighted + take * centers[index]
            remaining = remaining - take
        return torch.where(
            safe, weighted / float(cvar_alpha), torch.zeros_like(delivered)
        )
    masses = np.asarray(delivery_masses, dtype=np.float64)
    if masses.shape[-1] == SDSRL_ATOMS:
        masses = masses[..., :SDSRL_LATENCY_BINS]
    elif masses.shape[-1] != SDSRL_LATENCY_BINS:
        raise ValueError("conditional upper CVaR expects 16 delivery masses")
    if not np.isfinite(masses).all() or np.any(masses < 0.0):
        raise ValueError("SDS-RL delivery masses must be finite and nonnegative")
    centers = _sdsrl_centers()
    delivered = np.sum(masses, axis=-1)
    safe = delivered > 1e-8
    denominator = np.where(safe, delivered, 1.0)
    remaining = np.full_like(delivered, float(cvar_alpha))
    weighted = np.zeros_like(delivered)
    for index in range(SDSRL_LATENCY_BINS - 1, -1, -1):
        mass = masses[..., index] / denominator
        take = np.minimum(mass, remaining)
        weighted = weighted + take * centers[index]
        remaining = remaining - take
    return np.where(safe, weighted / float(cvar_alpha), 0.0)


def sdsrl_base_utility(
    pmf: Any,
    utility_kind: str = "deadline_hinge",
    *,
    survival_kappa_per_s: float = 0.0,
    deadline_s: float = 0.120,
    tail_tau_s: float = 0.150,
    tail_lambda: float = 1.0,
    cvar_alpha: float = 0.01,
) -> Any:
    """Unified SDS-RL base action utility U_base(p[0..16])."""

    if utility_kind not in ("survival", "deadline_hinge", "deadline_tail", "cvar"):
        raise ValueError(f"unknown sdsrl_utility_kind {utility_kind!r}")
    if not math.isfinite(survival_kappa_per_s) or survival_kappa_per_s < 0.0:
        raise ValueError("survival_kappa_per_s must be finite and nonnegative")
    if not math.isfinite(deadline_s) or deadline_s < 0.0:
        raise ValueError("deadline_s must be finite and nonnegative")
    if not math.isfinite(tail_tau_s) or tail_tau_s <= 0.0:
        raise ValueError("tail_tau_s must be finite and positive")
    if not math.isfinite(tail_lambda) or tail_lambda < 0.0:
        raise ValueError("tail_lambda must be finite and nonnegative")
    torch_backend = _sdsrl_is_torch(pmf)
    if torch_backend:
        values = pmf.to(dtype=torch.float64)
        if values.shape[-1] != SDSRL_ATOMS:
            raise ValueError("SDS-RL utility expects trailing dimension 17")
        if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
            raise ValueError("SDS-RL PMF must be finite and nonnegative")
        centers = _sdsrl_centers(values)
        delivery = values[..., :SDSRL_LATENCY_BINS]
        if utility_kind == "survival":
            weights = torch.exp(-float(survival_kappa_per_s) * centers)
            return (delivery * weights).sum(dim=-1)
        if utility_kind == "deadline_tail":
            z = torch.clamp(centers - float(deadline_s), min=0.0) / float(tail_tau_s)
            return (delivery * (1.0 / (1.0 + z * z))).sum(dim=-1)
        if utility_kind == "deadline_hinge":
            excess = torch.clamp(centers - float(deadline_s), min=0.0)
            weights = 1.0 - float(tail_lambda) * excess / float(tail_tau_s)
            return (delivery * weights).sum(dim=-1)
        delivered = delivery.sum(dim=-1)
        cvar = sdsrl_conditional_upper_cvar(delivery, cvar_alpha)
        utility = delivered - float(tail_lambda) * cvar / float(tail_tau_s)
        return torch.where(delivered <= 1e-8, delivered, utility)
    values = np.asarray(pmf, dtype=np.float64)
    if values.shape[-1] != SDSRL_ATOMS:
        raise ValueError("SDS-RL utility expects trailing dimension 17")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("SDS-RL PMF must be finite and nonnegative")
    centers = _sdsrl_centers()
    delivery = values[..., :SDSRL_LATENCY_BINS]
    if utility_kind == "survival":
        weights = np.exp(-float(survival_kappa_per_s) * centers)
        return np.sum(delivery * weights, axis=-1)
    if utility_kind == "deadline_tail":
        z = np.maximum(0.0, centers - float(deadline_s)) / float(tail_tau_s)
        return np.sum(delivery * (1.0 / (1.0 + z * z)), axis=-1)
    if utility_kind == "deadline_hinge":
        excess = np.maximum(0.0, centers - float(deadline_s))
        weights = 1.0 - float(tail_lambda) * excess / float(tail_tau_s)
        return np.sum(delivery * weights, axis=-1)
    delivered = np.sum(delivery, axis=-1)
    cvar = sdsrl_conditional_upper_cvar(delivery, cvar_alpha)
    utility = delivered - float(tail_lambda) * cvar / float(tail_tau_s)
    return np.where(delivered <= 1e-8, delivered, utility)


def sdsrl_overtake_probability(
    candidate_pmf: Any,
    prev_pmf: Any,
    has_prev: Any,
    prev_action: Any,
    candidate_action: Any,
    delta_s: Any,
) -> Any:
    """Causal O(K) overtaking probability via reverse suffix sums.

    The failure atoms at index 16 are excluded from both PMFs. The same
    outgoing action as the previous packet always yields zero.
    """

    torch_backend = _sdsrl_is_torch(
        candidate_pmf, prev_pmf, has_prev, prev_action, candidate_action, delta_s
    )
    if torch_backend:
        like = next(
            value for value in (candidate_pmf, prev_pmf, has_prev, prev_action,
                                candidate_action, delta_s)
            if isinstance(value, torch.Tensor)
        )
        candidate = _sdsrl_as(candidate_pmf, torch.float64, like)
        previous = _sdsrl_as(prev_pmf, torch.float64, like)
        if candidate.shape[-1] != SDSRL_ATOMS or previous.shape[-1] != SDSRL_ATOMS:
            raise ValueError("overtaking expects two 17-atom PMFs")
        if not bool(torch.isfinite(candidate).all()) or bool((candidate < 0).any()):
            raise ValueError("candidate PMF must be finite and nonnegative")
        if not bool(torch.isfinite(previous).all()) or bool((previous < 0).any()):
            raise ValueError("previous PMF must be finite and nonnegative")
        delta = torch.clamp(_sdsrl_as(delta_s, torch.float64, like), min=0.0)
        centers = _sdsrl_centers(candidate)
        previous_delivery = previous[..., :SDSRL_LATENCY_BINS]
        suffix = torch.zeros(
            previous.shape[:-1] + (SDSRL_ATOMS,),
            dtype=torch.float64,
            device=candidate.device,
        )
        suffix[..., :SDSRL_LATENCY_BINS] = torch.flip(
            torch.cumsum(torch.flip(previous_delivery, dims=[-1]), dim=-1),
            dims=[-1],
        )
        total = torch.zeros_like(delta)
        for k in range(SDSRL_LATENCY_BINS):
            threshold = centers[k] + delta
            index = torch.searchsorted(centers, threshold.contiguous(), right=True)
            suffix_broadcast = torch.broadcast_to(
                suffix, threshold.shape + (SDSRL_ATOMS,)
            )
            reached = torch.gather(
                suffix_broadcast, -1, index.unsqueeze(-1)
            ).squeeze(-1)
            total = total + candidate[..., k] * reached
        has_prev_t = _sdsrl_as(has_prev, torch.bool, like)
        prev_action_t = _sdsrl_as(prev_action, torch.int64, like)
        candidate_action_t = _sdsrl_as(candidate_action, torch.int64, like)
        masked = (~has_prev_t) | (candidate_action_t == prev_action_t)
        return torch.where(masked, torch.zeros_like(total), total)
    candidate = np.asarray(candidate_pmf, dtype=np.float64)
    previous = np.asarray(prev_pmf, dtype=np.float64)
    if candidate.shape[-1] != SDSRL_ATOMS or previous.shape[-1] != SDSRL_ATOMS:
        raise ValueError("overtaking expects two 17-atom PMFs")
    if not np.isfinite(candidate).all() or np.any(candidate < 0.0):
        raise ValueError("candidate PMF must be finite and nonnegative")
    if not np.isfinite(previous).all() or np.any(previous < 0.0):
        raise ValueError("previous PMF must be finite and nonnegative")
    delta = np.maximum(np.asarray(delta_s, dtype=np.float64), 0.0)
    centers = _sdsrl_centers()
    previous_delivery = previous[..., :SDSRL_LATENCY_BINS]
    suffix = np.zeros(previous.shape[:-1] + (SDSRL_ATOMS,), dtype=np.float64)
    suffix[..., :SDSRL_LATENCY_BINS] = np.flip(
        np.cumsum(np.flip(previous_delivery, axis=-1), axis=-1), axis=-1
    )
    total = np.zeros_like(delta)
    for k in range(SDSRL_LATENCY_BINS):
        threshold = centers[k] + delta
        index = np.searchsorted(centers, threshold, side="right")
        suffix_broadcast = np.broadcast_to(
            suffix, threshold.shape + (SDSRL_ATOMS,)
        )
        reached = np.take_along_axis(
            suffix_broadcast, index[..., None], axis=-1
        )[..., 0]
        total = total + candidate[..., k] * reached
    has_prev_b = np.asarray(has_prev, dtype=np.bool_)
    prev_action_b = np.asarray(prev_action, dtype=np.int64)
    candidate_action_b = np.asarray(candidate_action, dtype=np.int64)
    masked = (~has_prev_b) | (candidate_action_b == prev_action_b)
    return np.where(masked, 0.0, total)


def project_delta_pmf(dt_s: Any) -> Any:
    """Mass-conserving linear projection of a point mass at dt_s onto bins."""

    torch_backend = _sdsrl_is_torch(dt_s)
    if torch_backend:
        values = dt_s.to(dtype=torch.float64)
        centers = _sdsrl_centers(values)
        x = torch.clamp(values, centers[0].item(), centers[-1].item())
        index = torch.searchsorted(centers, x.contiguous(), right=True) - 1
        index = torch.clamp(index, 0, SDSRL_LATENCY_BINS - 2)
        lower = centers[index]
        upper = centers[index + 1]
        weight = (x - lower) / (upper - lower)
        output = torch.zeros(
            x.shape + (SDSRL_ATOMS,), dtype=torch.float64, device=values.device
        )
        flat_output = output.reshape(-1, SDSRL_ATOMS)
        flat_index = index.reshape(-1)
        flat_weight = weight.reshape(-1)
        rows = torch.arange(flat_index.numel(), device=values.device)
        flat_output.index_put_(
            (rows, flat_index), 1.0 - flat_weight, accumulate=True
        )
        flat_output.index_put_(
            (rows, flat_index + 1), flat_weight, accumulate=True
        )
        return output
    values = np.asarray(dt_s, dtype=np.float64)
    centers = _sdsrl_centers()
    x = np.clip(values, centers[0], centers[-1])
    index = np.searchsorted(centers, x, side="right") - 1
    index = np.clip(index, 0, SDSRL_LATENCY_BINS - 2)
    lower = centers[index]
    upper = centers[index + 1]
    weight = (x - lower) / (upper - lower)
    output = np.zeros(x.shape + (SDSRL_ATOMS,), dtype=np.float64)
    flat_output = output.reshape(-1, SDSRL_ATOMS)
    flat_index = index.reshape(-1)
    flat_weight = weight.reshape(-1)
    rows = np.arange(flat_index.size)
    np.add.at(flat_output, (rows, flat_index), 1.0 - flat_weight)
    np.add.at(flat_output, (rows, flat_index + 1), flat_weight)
    return output


def shift_defective_pmf(pmf: Any, dt_s: Any) -> Any:
    """Continuous-time rightward shift of delivery masses; failure atom fixed."""

    torch_backend = _sdsrl_is_torch(pmf, dt_s)
    if torch_backend:
        like = pmf if isinstance(pmf, torch.Tensor) else dt_s
        values = _sdsrl_as(pmf, torch.float64, like)
        if values.shape[-1] != SDSRL_ATOMS:
            raise ValueError("shift expects trailing dimension 17")
        if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
            raise ValueError("shift PMF must be finite and nonnegative")
        dt = _sdsrl_as(dt_s, torch.float64, like)
        if not bool(torch.isfinite(dt).all()) or bool((dt < 0).any()):
            raise ValueError("shift dt_s must be finite and nonnegative")
        leading = torch.broadcast_shapes(values.shape[:-1], dt.shape)
        values_b = torch.broadcast_to(values, leading + (SDSRL_ATOMS,))
        dt_b = torch.broadcast_to(dt, leading)
        centers = _sdsrl_centers(values)
        flat_values = values_b.reshape(-1, SDSRL_ATOMS)
        flat_dt = dt_b.reshape(-1)
        count = flat_values.shape[0]
        output = torch.zeros(
            (count, SDSRL_ATOMS), dtype=torch.float64, device=values.device
        )
        output[:, SDSRL_LATENCY_BINS] = flat_values[:, SDSRL_LATENCY_BINS]
        rows = torch.arange(count, device=values.device)
        last = centers[-1].item()
        for k in range(SDSRL_LATENCY_BINS):
            mass = flat_values[:, k]
            x = centers[k] + flat_dt
            overflow = x >= last
            x_clamped = torch.clamp(x, centers[0].item(), last)
            index = torch.searchsorted(centers, x_clamped.contiguous(), right=True) - 1
            index = torch.clamp(index, 0, SDSRL_LATENCY_BINS - 2)
            lower = centers[index]
            upper = centers[index + 1]
            weight = (x_clamped - lower) / (upper - lower)
            weight = torch.where(
                overflow, torch.ones_like(weight), weight
            )
            index = torch.where(
                overflow, torch.full_like(index, SDSRL_LATENCY_BINS - 2), index
            )
            output.scatter_add_(1, index.unsqueeze(-1), (mass * (1.0 - weight)).unsqueeze(-1))
            output.scatter_add_(1, (index + 1).unsqueeze(-1), (mass * weight).unsqueeze(-1))
        return output.reshape(leading + (SDSRL_ATOMS,))
    values = np.asarray(pmf, dtype=np.float64)
    if values.shape[-1] != SDSRL_ATOMS:
        raise ValueError("shift expects trailing dimension 17")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("shift PMF must be finite and nonnegative")
    dt = np.asarray(dt_s, dtype=np.float64)
    if not np.isfinite(dt).all() or np.any(dt < 0.0):
        raise ValueError("shift dt_s must be finite and nonnegative")
    leading = np.broadcast_shapes(values.shape[:-1], dt.shape)
    values_b = np.broadcast_to(values, leading + (SDSRL_ATOMS,))
    dt_b = np.broadcast_to(dt, leading)
    centers = _sdsrl_centers()
    flat_values = values_b.reshape(-1, SDSRL_ATOMS)
    flat_dt = dt_b.reshape(-1)
    count = flat_values.shape[0]
    output = np.zeros((count, SDSRL_ATOMS), dtype=np.float64)
    output[:, SDSRL_LATENCY_BINS] = flat_values[:, SDSRL_LATENCY_BINS]
    rows = np.arange(count)
    last = centers[-1]
    for k in range(SDSRL_LATENCY_BINS):
        mass = flat_values[:, k]
        x = centers[k] + flat_dt
        overflow = x >= last
        x_clamped = np.clip(x, centers[0], last)
        index = np.searchsorted(centers, x_clamped, side="right") - 1
        index = np.clip(index, 0, SDSRL_LATENCY_BINS - 2)
        lower = centers[index]
        upper = centers[index + 1]
        weight = (x_clamped - lower) / (upper - lower)
        weight = np.where(overflow, 1.0, weight)
        index = np.where(overflow, SDSRL_LATENCY_BINS - 2, index)
        np.add.at(output, (rows, index), mass * (1.0 - weight))
        np.add.at(output, (rows, index + 1), mass * weight)
    return output.reshape(leading + (SDSRL_ATOMS,))


__all__ = [
    "ACTION_NAMES",
    "GAT",
    "GATQNetwork",
    "GAT_OBSERVATION_WIDTH",
    "GRAPH_NODES",
    "MLP",
    "MLPQNetwork",
    "N_ACTIONS",
    "OBSERVATION_WIDTHS",
    "SDSRL_ATOMS",
    "SDSRL_LATENCY_BINS",
    "SDSRL_LATENCY_BIN_CENTERS_S",
    "SDSRL_UTILITY_DEFAULTS",
    "bounded_residual_scores",
    "build_network",
    "epsilon_greedy_actions",
    "greedy_actions",
    "masked_action_probabilities",
    "observation_width",
    "project_delta_pmf",
    "sample_stochastic_actions",
    "sdsrl_base_utility",
    "sdsrl_conditional_upper_cvar",
    "sdsrl_overtake_probability",
    "sdsrl_softmax",
    "shift_defective_pmf",
]

# Terminal units are whole-packet seconds and delivery probabilities.
TERMINAL_MS = (0, 10, 20, 30, 40, 55, 75, 90, 100, 115, 130, 145, 160, 175, 190, 210,
               240, 270, 300, 350, 400, 430, 500, 650, 850, 1100, 1500, 2000, 3000, 4500, 6000, 8000)
TAU_KL = .25


def terminal_classes(T_s, state):
    t = torch.as_tensor(T_s, dtype=torch.float64)
    state = torch.as_tensor(state)
    delivered = state == 1
    if (state.shape != t.shape or not (delivered | (state == 2)).all()
            or not torch.isfinite(t[delivered]).all() or (t[delivered] < 0).any()):
        raise ValueError("terminal loss requires settled packets and valid delivered times")
    grid = torch.tensor(TERMINAL_MS, dtype=torch.float64) / 1000
    return torch.where(delivered, torch.bucketize(t, grid, right=False), 33)


def terminal_loss(chosen, T_s, state, reordered):
    labels = terminal_classes(T_s, state)
    joint = ((labels != 33) & torch.as_tensor(reordered).bool()).to(chosen.dtype)
    return (F.cross_entropy(chosen[:, :34], labels)
            + F.binary_cross_entropy_with_logits(chosen[:, 34], joint))


def terminal_utility(logits):
    if logits.shape[-1] != 36 or not torch.isfinite(logits).all():
        raise ValueError("invalid terminal logits")
    logits = logits.double()
    q = logits[..., :34].softmax(-1)[..., :33]
    t = torch.tensor((*TERMINAL_MS, 8000), dtype=torch.float64) / 1000
    p = q.sum(-1)
    r = torch.minimum(p, logits[..., 34].sigmoid())
    eta = t[(q.cumsum(-1) < .99 * p[..., None]).sum(-1).clamp_max(32)]
    cd = q[..., 14:].sum(-1) - .01 * p
    cw = (q * (eta[..., None] + 100 * (t - eta[..., None]).relu() - .430)).sum(-1)
    return p - .25 * cd - .10 * (r - .38 * p) - .01 * cw


def masked_log_policy(z, legal):
    if legal[:, 0].any() or not legal.any(-1).all():
        raise ValueError("policy requires legal ISLs")
    return z.double().masked_fill(~legal, -torch.inf).log_softmax(-1)


def proximal_log_target(old_z, utility, legal):
    return masked_log_policy(masked_log_policy(old_z, legal) + utility / TAU_KL, legal)


def policy_kl(log_target, z, legal):
    log_current = masked_log_policy(z, legal)
    delta = log_target.masked_fill(~legal, 0) - log_current.masked_fill(~legal, 0)
    return (log_target.exp() * delta).sum(-1).mean()
