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
OBSERVATION_WIDTHS = {"neighbor_1hop": 26, "flat_mean": 14, "gat": GAT_OBSERVATION_WIDTH}
EDGE_PARENT_FEATURES = 14
EDGE_PARENT_FEATURES_ROBUST = EDGE_PARENT_FEATURES + 1
EDGE_CHILD_FEATURES = 7
EDGE_CHILDREN = 3
EDGE_CHILD_HIDDEN = 8
EDGE_ROW_WIDTH = EDGE_PARENT_FEATURES + EDGE_CHILDREN * EDGE_CHILD_FEATURES + 1
EDGE_ROW_WIDTH_ROBUST = EDGE_PARENT_FEATURES_ROBUST + EDGE_CHILDREN * EDGE_CHILD_FEATURES + 1
OBSERVATION_WIDTHS["edge_tree"] = 4 * EDGE_ROW_WIDTH
N_ACTIONS = 5
ACTION_NAMES = ("deliver", "north", "south", "east", "west")


def observation_width(kind: str, *, robust_agg: bool = False) -> int:
    if kind == "edge_tree":
        return 4 * (EDGE_ROW_WIDTH_ROBUST if robust_agg else EDGE_ROW_WIDTH)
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
    """Shared scalar ISL scorer with optional masked child aggregation.

    ``robust=True`` selects the PNA-Robust layout: the parent row gains a
    median child-occupancy feature and the child aggregate is the element-wise
    maximum of the eight-dimensional child encodings plus their canonically
    ordered mean, both computed on a sorted child set so that the result is
    exactly invariant to child order.
    """

    def __init__(self, hidden1: int, hidden2: int, *, two_hop: bool,
                 auxiliary: bool = False, seed: int = 0, robust: bool = False):
        super().__init__()
        self.robust = bool(robust)
        self.two_hop = bool(two_hop)
        self.row_width = EDGE_ROW_WIDTH_ROBUST if self.robust else EDGE_ROW_WIDTH
        self.parent_features = (
            EDGE_PARENT_FEATURES_ROBUST if self.robust else EDGE_PARENT_FEATURES
        )
        self.input_width = observation_width("edge_tree", robust_agg=self.robust)
        aggregate = 0
        if two_hop:
            aggregate = 2 * EDGE_CHILD_HIDDEN if self.robust else EDGE_CHILD_HIDDEN
        width = self.parent_features + aggregate
        # Avoid perturbing the caller's RNG or letting the auxiliary module
        # change the initialization of the deployed parameters.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) & ((1 << 63) - 1))
            self.child = nn.Linear(EDGE_CHILD_FEATURES, EDGE_CHILD_HIDDEN) if two_hop else None
            self.parent1 = nn.Linear(width, hidden1)
            self.parent2 = nn.Linear(hidden1, hidden2)
            self.score = nn.Linear(hidden2, 1)
            self._flat_parameters = tuple(self.named_parameters())
            self.auxiliary = nn.Linear(hidden1, 2) if auxiliary else None

    @staticmethod
    def _edge_affine(inputs: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        # Accumulate along the feature axis independently for each edge.
        # A batched GEMM can round the same edge differently in another tile.
        products = inputs.unsqueeze(-2) * layer.weight
        return products.cumsum(dim=-1)[..., -1] + layer.bias

    @staticmethod
    def _robust_child_aggregate(child_vectors: torch.Tensor,
                                valid: torch.Tensor) -> torch.Tensor:
        """Sort child encodings lexicographically, then (element-wise max, mean).

        The stable sorts run from the least to the most significant component
        (LSD radix order), so equal encodings keep their original slot order
        and the final ordering only depends on the multiset of vectors.
        """
        ordered = child_vectors
        for component in range(EDGE_CHILD_HIDDEN - 1, -1, -1):
            order = torch.argsort(ordered[..., component], dim=-1, stable=True)
            ordered = torch.gather(ordered, -2, order.unsqueeze(-1).expand_as(ordered))
        # Elementwise maximum over the (invalid-zero padded) child encodings.
        maximum = ordered.amax(dim=-2)
        # Invalid children were zeroed before the sort, so adding every slot
        # in sorted order starts from exact zeros and matches the native loop.
        total = ordered[..., 0, :] + ordered[..., 1, :] + ordered[..., 2, :]
        count = valid.sum(dim=-1, keepdim=True).to(child_vectors.dtype)
        mean = total / count.clamp_min(1.0)
        return torch.cat((maximum, mean), dim=-1)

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
            child_valid = children[..., 0] != 0
            child_vectors = child_vectors.masked_fill(~child_valid.unsqueeze(-1), 0.0)
            if self.robust:
                aggregate = self._robust_child_aggregate(child_vectors, child_valid)
            else:
                aggregate = child_vectors.amax(dim=2)
            parent = torch.cat((parent, aggregate), dim=-1)
        return self._edge_affine(parent, self.parent1).relu(), rows[..., 0] != 0

    def score_edges(self, encoded: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        hidden = self._edge_affine(encoded, self.parent2).relu()
        scores = self._edge_affine(hidden, self.score).squeeze(-1)
        scores = scores.masked_fill(~valid, 0.0)
        return torch.cat((torch.zeros_like(scores[:, :1]), scores), dim=1)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.score_edges(*self.encode(observations))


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
    edge_robust_agg: bool = False,
) -> _FlatQNetwork:
    if observation == "edge_tree":
        return EdgeTreeQNetwork(hidden1, hidden2, two_hop=edge_two_hop,
                                seed=seed, robust=edge_robust_agg)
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


def _edge_state_rows(observations: Any, row_width: int):
    """Return ``([states, 4, row_width], leading_shape)`` for flat or 3-D input."""
    shape = tuple(observations.shape)
    if not shape:
        raise ValueError("edge observations must have at least one dimension")
    if len(shape) >= 2 and shape[-2:] == (4, row_width):
        return observations.reshape(-1, 4, row_width), shape[:-2]
    if shape[-1] == 4 * row_width:
        return observations.reshape(-1, 4, row_width), shape[:-1]
    raise ValueError(
        f"edge observations must have trailing width {4 * row_width}, got {shape}"
    )


def edge_ood_gate_values(observations: Any, *, row_width: int = EDGE_ROW_WIDTH,
                         ood_gate: float = 1.0):
    """Per-state KL-prior gate ``g`` for the edge-tree OOD contract.

    ``g`` is 1.0 for out-of-distribution states (fewer than four alive edges or
    any alive edge below the 0.85 effective-rate threshold) and
    ``ood_gate`` otherwise.  The default gate short-circuits to all ones with
    no comparison or arithmetic on the observations.
    """
    gate_value = float(ood_gate)
    if not math.isfinite(gate_value) or not 0.0 <= gate_value <= 1.0:
        raise ValueError("ood_gate must be finite in [0, 1]")
    rows, leading = _edge_state_rows(observations, row_width)
    if gate_value == 1.0:
        if isinstance(observations, torch.Tensor):
            return torch.ones(leading, dtype=torch.float32, device=observations.device)
        return np.ones(leading, dtype=np.float32)
    if isinstance(observations, torch.Tensor):
        alive = rows[..., 0] != 0
        alive_count = alive.sum(dim=1)
        rate_bad = ((rows[..., 6] < 0.85) & alive).any(dim=1)
        ood = (alive_count < 4) | rate_bad
        g = torch.where(
            ood,
            torch.ones_like(alive_count, dtype=torch.float32),
            torch.full_like(alive_count, gate_value, dtype=torch.float32),
        )
        return g.reshape(leading)
    alive = rows[..., 0] != 0
    alive_count = alive.sum(axis=1)
    # Compare against the exact float32 threshold used by the native 0.85F.
    rate_bad = ((rows[..., 6] < np.float32(0.85)) & alive).any(axis=1)
    ood = (alive_count < 4) | rate_bad
    g = np.where(ood, np.float32(1.0), np.float32(gate_value))
    return g.astype(np.float32, copy=False).reshape(leading)


def edge_policy_actions(q_values: Any, observations: Any, legal_masks: Any, *,
                        alpha: float, floor: float, terminal: Any | None,
                        robust_agg: bool = False,
                        ood_gate: float = 1.0) -> np.ndarray:
    """Mirror native edge inference, including mandatory downlink service."""
    legal = _as_legal_masks(legal_masks).copy()
    legal[..., 1:] &= ~legal[..., :1]
    scores = np.asarray(q_values, dtype=np.float32).copy()
    if alpha > 0:
        row_width = EDGE_ROW_WIDTH_ROBUST if robust_agg else EDGE_ROW_WIDTH
        states = np.asarray(observations)
        rows = states.astype(np.float64, copy=False).reshape(-1, 4, row_width)
        valid = legal.reshape(-1, N_ACTIONS)[:, 1:]
        prior = (2 * rows[..., 2] - 4 * rows[..., -1] - rows[..., 4]
                 - 2 * rows[..., 5] - rows[..., 8] + rows[..., 10] - 0.5 * rows[..., 12])
        # One prior vector per state.  A nested [B, 4, row] observation with a
        # nested [B, 4, 5] score tensor scores each edge row against the same
        # four-edge state, so repeat the state prior over those action rows.
        prior = prior.reshape(-1, N_ACTIONS - 1)
        action_rows = valid.shape[0]
        if prior.shape[0] == action_rows:
            gate_repeat = 1
        elif prior.shape[0] * (N_ACTIONS - 1) == action_rows:
            prior = np.repeat(prior, N_ACTIONS - 1, axis=0)
            gate_repeat = N_ACTIONS - 1
        else:
            raise ValueError(
                "observations and q_values disagree on the state count"
            )
        masked = np.where(valid, prior, -np.inf)
        maximum = masked.max(axis=1, keepdims=True)
        mass = np.exp(masked - np.where(np.isfinite(maximum), maximum, 0.0))
        count = valid.sum(axis=1, keepdims=True)
        probabilities = (1 - floor) * mass / np.maximum(1.0, mass.sum(axis=1, keepdims=True))
        probabilities += floor / np.maximum(1, count)
        log_prior = np.log(np.where(valid, probabilities, 1.0)).astype(np.float32)
        if float(ood_gate) == 1.0:
            scores.reshape(-1, N_ACTIONS)[:, 1:] += np.float32(alpha) * log_prior
        else:
            gate = edge_ood_gate_values(rows, row_width=row_width, ood_gate=ood_gate)
            if gate_repeat != 1:
                gate = np.repeat(gate, gate_repeat)
            scores.reshape(-1, N_ACTIONS)[:, 1:] += (
                np.float32(alpha) * gate[:, None] * log_prior
            )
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


__all__ = [
    "ACTION_NAMES",
    "EDGE_ROW_WIDTH",
    "EDGE_ROW_WIDTH_ROBUST",
    "GAT",
    "GATQNetwork",
    "GAT_OBSERVATION_WIDTH",
    "GRAPH_NODES",
    "MLP",
    "MLPQNetwork",
    "N_ACTIONS",
    "OBSERVATION_WIDTHS",
    "bounded_residual_scores",
    "build_network",
    "edge_ood_gate_values",
    "edge_policy_actions",
    "epsilon_greedy_actions",
    "greedy_actions",
    "masked_action_probabilities",
    "observation_width",
    "sample_stochastic_actions",
]
