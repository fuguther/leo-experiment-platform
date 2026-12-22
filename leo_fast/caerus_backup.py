"""Fixed-SPF primary routes with Caerus-style local backup repair.

This is an isolated, pure-Python prototype.  It computes a fixed shortest-path
primary tree and explicit local backup segments for single link or node
failures.  It intentionally does not implement Caerus' global traffic
engineering allocator.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
import numbers
from typing import Any


_BACKUP_OK = "OK"
_NO_BACKUP = "NO_BACKUP"
_EPS = 1.0e-12


def _validate_num_nodes(num_nodes: int) -> int:
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 0:
        raise ValueError("num_nodes must be a non-negative integer")
    return int(num_nodes)


def _validate_node(node: int, num_nodes: int, label: str = "node") -> int:
    if isinstance(node, bool) or not isinstance(node, int):
        raise ValueError(f"{label} must be an integer")
    if not 0 <= node < num_nodes:
        raise ValueError(f"{label} {node} is outside 0..{num_nodes - 1}")
    return int(node)


def _validate_weight(weight: Any) -> float:
    if isinstance(weight, bool) or not isinstance(weight, numbers.Real):
        raise ValueError("edge weights must be real numbers")
    value = float(weight)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("edge weights must be finite and positive")
    return value


class WeightedGraph:
    """Directed or undirected positive-weight graph on nodes ``0..N-1``."""

    def __init__(
        self,
        num_nodes: int,
        edges: Iterable[tuple[int, int, Any]] = (),
        *,
        directed: bool = False,
    ) -> None:
        self._num_nodes = _validate_num_nodes(num_nodes)
        self._directed = bool(directed)
        adjacency: list[dict[int, float]] = [dict() for _ in range(self._num_nodes)]

        def add_edge(u: int, v: int, weight: float) -> None:
            old = adjacency[u].get(v)
            if old is not None and old != weight:
                raise ValueError(f"conflicting parallel edge ({u}, {v})")
            adjacency[u][v] = weight

        for index, raw in enumerate(edges):
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3:
                raise ValueError(f"edge {index} must be a (u, v, weight) triple")
            u_raw, v_raw, w_raw = raw
            u = _validate_node(u_raw, self._num_nodes, f"edge {index} source")
            v = _validate_node(v_raw, self._num_nodes, f"edge {index} target")
            if u == v:
                raise ValueError(f"edge {index} is a self-loop")
            weight = _validate_weight(w_raw)
            add_edge(u, v, weight)
            if not self._directed:
                add_edge(v, u, weight)

        self._out: tuple[tuple[tuple[int, float], ...], ...] = tuple(
            tuple(sorted(row.items(), key=lambda item: item[0])) for row in adjacency
        )
        self._weights: tuple[dict[int, float], ...] = tuple(dict(row) for row in adjacency)
        self._edges: tuple[tuple[int, int, float], ...] = tuple(
            (u, v, weight)
            for u, row in enumerate(self._out)
            for v, weight in row
        )

    @classmethod
    def from_edges(
        cls,
        num_nodes: int,
        edges: Iterable[tuple[int, int, Any]],
        *,
        directed: bool = False,
    ) -> "WeightedGraph":
        return cls(num_nodes, edges, directed=directed)

    @classmethod
    def from_adjacency(
        cls,
        adjacency_or_num_nodes: int | Mapping[int, Any] | Sequence[Any],
        adjacency: Mapping[int, Any] | Sequence[Any] | None = None,
        *,
        directed: bool = False,
    ) -> "WeightedGraph":
        """Build a graph from weighted (or unweighted) adjacency rows."""

        if adjacency is None:
            data = adjacency_or_num_nodes
            if isinstance(data, Mapping):
                rows_by_node: dict[int, Any] = {}
                max_node = -1
                for raw_u, row in data.items():
                    if isinstance(raw_u, bool) or not isinstance(raw_u, int) or raw_u < 0:
                        raise ValueError("adjacency node indices must be non-negative integers")
                    max_node = max(max_node, raw_u)
                    rows_by_node[raw_u] = row
                    for raw_v, _ in _iter_adjacency_row(row):
                        if isinstance(raw_v, bool) or not isinstance(raw_v, int) or raw_v < 0:
                            raise ValueError(
                                "adjacency neighbor indices must be non-negative integers"
                            )
                        max_node = max(max_node, raw_v)
                n = max_node + 1
                rows = rows_by_node
            elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
                n = len(data)
                rows = {index: row for index, row in enumerate(data)}
            else:
                raise ValueError("adjacency must be a mapping or a sequence of rows")
        else:
            n = _validate_num_nodes(adjacency_or_num_nodes)
            data = adjacency
            if isinstance(data, Mapping):
                rows = {u: data.get(u, ()) for u in range(n)}
            elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
                if len(data) != n:
                    raise ValueError("adjacency row count does not match num_nodes")
                rows = {index: row for index, row in enumerate(data)}
            else:
                raise ValueError("adjacency must be a mapping or a sequence of rows")

        edges: list[tuple[int, int, float]] = []
        for raw_u, row in rows.items():
            u = _validate_node(raw_u, n, "adjacency node")
            for raw_v, raw_w in _iter_adjacency_row(row):
                v = _validate_node(raw_v, n, "adjacency neighbor")
                edges.append((u, v, raw_w))
        return cls(n, edges, directed=directed)

    @classmethod
    def from_topology_data(cls, topology: Any) -> "WeightedGraph":
        """Build an undirected graph from a ``TopologyData``-like object."""

        if not hasattr(topology, "satellites") or not hasattr(topology, "edges"):
            raise ValueError("topology must expose satellites and edges")
        num_nodes = _validate_num_nodes(topology.satellites)
        edges: list[tuple[int, int, Any]] = []
        for index, raw in enumerate(topology.edges):
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3:
                raise ValueError(f"topology edge {index} must be a (u, v, weight) triple")
            u, v, weight = raw
            edges.append((u, v, weight))
        return cls(num_nodes, edges, directed=False)

    @classmethod
    def from_topology(cls, topology: Any) -> "WeightedGraph":
        return cls.from_topology_data(topology)

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def directed(self) -> bool:
        return self._directed

    @property
    def adjacency(self) -> tuple[tuple[tuple[int, float], ...], ...]:
        return self._out

    def __len__(self) -> int:
        return self._num_nodes

    def out_edges(self, node: int) -> tuple[tuple[int, float], ...]:
        u = _validate_node(node, self._num_nodes)
        return self._out[u]

    def neighbors(self, node: int) -> tuple[int, ...]:
        return tuple(v for v, _ in self.out_edges(node))

    def weight(self, u: int, v: int) -> float | None:
        source = _validate_node(u, self._num_nodes)
        target = _validate_node(v, self._num_nodes)
        return self._weights[source].get(target)

    def has_edge(self, u: int, v: int) -> bool:
        source = _validate_node(u, self._num_nodes)
        target = _validate_node(v, self._num_nodes)
        return target in self._weights[source]

    def edges(self) -> tuple[tuple[int, int, float], ...]:
        return self._edges


def _iter_adjacency_row(row: Any) -> list[tuple[int, Any]]:
    if row is None:
        return []
    if isinstance(row, Mapping):
        raw_items = list(row.items())
    elif isinstance(row, (str, bytes)):
        raise ValueError("adjacency row cannot be a string")
    else:
        try:
            raw_items = list(row)
        except TypeError as exc:
            raise ValueError("adjacency row must be iterable") from exc
        if raw_items and all(
            isinstance(item, int) and not isinstance(item, bool) for item in raw_items
        ):
            raw_items = [(item, 1.0) for item in raw_items]
    entries: list[tuple[int, Any]] = []
    for item in raw_items:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise ValueError("adjacency entries must be (neighbor, weight) pairs")
        neighbor, weight = item
        entries.append((neighbor, weight))
    return entries


def _cost_equal(a: Fraction | float, b: Fraction | float) -> bool:
    return a == b


def _path_key_better(
    cost_a: Fraction | float,
    path_a: tuple[int, ...],
    cost_b: Fraction | float,
    path_b: tuple[int, ...],
) -> bool:
    if cost_a < cost_b:
        return True
    if cost_a > cost_b:
        return False
    return path_a < path_b


def _reverse_distances(
    graph: WeightedGraph,
    dst: int,
    *,
    forbidden_nodes: frozenset[int] = frozenset(),
    forbidden_edges: frozenset[tuple[int, int]] = frozenset(),
) -> list[Fraction | None]:
    n = graph.num_nodes
    reverse: list[list[tuple[int, Fraction]]] = [[] for _ in range(n)]
    if dst in forbidden_nodes:
        return [None] * n
    for u in range(n):
        if u in forbidden_nodes:
            continue
        for v, weight in graph.out_edges(u):
            if v in forbidden_nodes or (u, v) in forbidden_edges:
                continue
            reverse[v].append((u, Fraction(weight)))
    distances: list[Fraction | None] = [None] * n
    zero = Fraction(0)
    distances[dst] = zero
    heap: list[tuple[Fraction, int]] = [(zero, dst)]
    while heap:
        distance, node = heapq.heappop(heap)
        if distance != distances[node]:
            continue
        for predecessor, weight in reverse[node]:
            candidate = distance + weight
            current = distances[predecessor]
            if current is None or candidate < current:
                distances[predecessor] = candidate
                heapq.heappush(heap, (candidate, predecessor))
    return distances


def compute_primary_next_hops(graph: WeightedGraph, dst: int) -> dict[int, int | None]:
    """Compute deterministic shortest-path primary next hops toward ``dst``.

    Equal shortest distances are broken by the smallest next-hop node ID.
    """

    target = _validate_node(dst, graph.num_nodes, "dst")
    distances = _reverse_distances(graph, target)
    next_hops: dict[int, int | None] = {}
    for u in range(graph.num_nodes):
        if u == target or distances[u] is None:
            next_hops[u] = None
            continue
        best_v: int | None = None
        best_cost: Fraction | None = None
        for v, weight in graph.out_edges(u):
            dist_v = distances[v]
            if dist_v is None:
                continue
            cost = Fraction(weight) + dist_v
            if best_v is None or best_cost is None:
                best_v, best_cost = v, cost
            elif cost < best_cost:
                best_v, best_cost = v, cost
            elif _cost_equal(cost, best_cost) and v < best_v:
                best_v, best_cost = v, cost
        next_hops[u] = best_v
    return next_hops


@dataclass(frozen=True)
class BackupEntry:
    """One precomputed local backup segment for primary edge (u, v)."""

    detection_node: int
    failed_next_hop: int
    status: str = _NO_BACKUP
    path: tuple[int, ...] = ()
    merge_node: int | None = None
    cost: float | None = None
    hop_count: int | None = None

    @property
    def available(self) -> bool:
        return self.status != _NO_BACKUP and len(self.path) >= 2

    @property
    def is_available(self) -> bool:
        return self.available

    @property
    def is_no_backup(self) -> bool:
        return self.status == _NO_BACKUP

    @property
    def source(self) -> int:
        return self.detection_node

    @property
    def failed_node(self) -> int:
        return self.failed_next_hop

    @property
    def protected_next_hop(self) -> int:
        return self.failed_next_hop

    @property
    def next_hop(self) -> int | None:
        return self.path[1] if len(self.path) >= 2 else None

    @property
    def backup_path(self) -> tuple[int, ...]:
        return self.path

    @property
    def segment(self) -> tuple[int, ...]:
        return self.path

    @property
    def hops(self) -> int:
        return max(0, len(self.path) - 1)


@dataclass(frozen=True)
class BackupTable:
    """Deterministic collection of local backup entries keyed by ``(u, v)``."""

    dst: int
    failure_mode: str
    primary_next_hops: Mapping[int, int | None]
    entries: Mapping[tuple[int, int], BackupEntry]
    bidirectional_failure: bool = True

    @property
    def primary(self) -> Mapping[int, int | None]:
        return self.primary_next_hops

    @property
    def backups(self) -> Mapping[tuple[int, int], BackupEntry]:
        return self.entries

    @property
    def local_backups(self) -> Mapping[tuple[int, int], BackupEntry]:
        return self.entries

    def get_entry(self, u: int, v: int | None = None) -> BackupEntry | None:
        if v is None:
            v = self.primary_next_hops.get(u)
            if v is None:
                return None
        return self.entries.get((u, v))

    def __getitem__(self, key: tuple[int, int] | int) -> BackupEntry:
        if isinstance(key, tuple) and len(key) == 2:
            return self.entries[key]
        if isinstance(key, int) and not isinstance(key, bool):
            v = self.primary_next_hops.get(key)
            if v is None:
                raise KeyError(key)
            return self.entries[(key, v)]
        raise KeyError(key)

    def get(
        self, key: tuple[int, int] | int, default: Any = None
    ) -> BackupEntry | Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if isinstance(key, tuple) and len(key) == 2:
            return key in self.entries
        if isinstance(key, int) and not isinstance(key, bool):
            return key in self.primary_next_hops and self.get_entry(key) is not None
        return False


def _path_to_targets(
    graph: WeightedGraph,
    start: int,
    targets: set[int],
    *,
    forbidden_nodes: frozenset[int],
    forbidden_edges: frozenset[tuple[int, int]],
    max_detour_hops: int | None,
) -> tuple[int, ...] | None:
    if start in forbidden_nodes or not targets:
        return None
    usable_targets = {target for target in targets if target not in forbidden_nodes}
    if not usable_targets:
        return None
    if start in usable_targets:
        return (start,)
    if max_detour_hops is not None and max_detour_hops <= 0:
        return None

    if max_detour_hops is None:
        # Multi-source exact distances to any merge target.
        n = graph.num_nodes
        reverse: list[list[tuple[int, Fraction]]] = [[] for _ in range(n)]
        for u in range(n):
            if u in forbidden_nodes:
                continue
            for v, weight in graph.out_edges(u):
                if v in forbidden_nodes or (u, v) in forbidden_edges:
                    continue
                reverse[v].append((u, Fraction(weight)))
        distances: list[Fraction | None] = [None] * n
        zero = Fraction(0)
        heap: list[tuple[Fraction, int]] = []
        for target in sorted(usable_targets):
            distances[target] = zero
            heap.append((zero, target))
        heapq.heapify(heap)
        while heap:
            distance, node = heapq.heappop(heap)
            if distance != distances[node]:
                continue
            for predecessor, weight in reverse[node]:
                candidate = distance + weight
                existing = distances[predecessor]
                if existing is None or candidate < existing:
                    distances[predecessor] = candidate
                    heapq.heappush(heap, (candidate, predecessor))
        if distances[start] is None:
            return None
        path = [start]
        visited = {start}
        current = start
        while current not in usable_targets:
            current_dist = distances[current]
            if current_dist is None:
                return None
            chosen: int | None = None
            for neighbor, weight in graph.out_edges(current):
                if (
                    neighbor in forbidden_nodes
                    or neighbor in visited
                    or (current, neighbor) in forbidden_edges
                ):
                    continue
                distance = distances[neighbor]
                if distance is None:
                    continue
                if _cost_equal(Fraction(weight) + distance, current_dist):
                    if chosen is None or neighbor < chosen:
                        chosen = neighbor
            if chosen is None:
                return None
            path.append(chosen)
            visited.add(chosen)
            current = chosen
            if len(path) > graph.num_nodes:
                return None
        return tuple(path)

    # Hop-bounded shortest simple path with deterministic (exact cost, path) tie-breaking.
    limit = int(max_detour_hops)
    frontier: dict[int, tuple[Fraction, tuple[int, ...]]] = {
        start: (Fraction(0), (start,))
    }
    best_complete: tuple[Fraction, tuple[int, ...]] | None = None
    for _ in range(limit):
        next_layer: dict[int, tuple[Fraction, tuple[int, ...]]] = {}
        for node in sorted(frontier):
            cost, path = frontier[node]
            for neighbor, weight in graph.out_edges(node):
                if (
                    neighbor in forbidden_nodes
                    or neighbor in path
                    or (node, neighbor) in forbidden_edges
                ):
                    continue
                candidate_cost = cost + Fraction(weight)
                candidate_path = path + (neighbor,)
                existing = next_layer.get(neighbor)
                if existing is None or _path_key_better(
                    candidate_cost, candidate_path, existing[0], existing[1]
                ):
                    next_layer[neighbor] = (candidate_cost, candidate_path)
        for target in sorted(usable_targets):
            candidate = next_layer.get(target)
            if candidate is None:
                continue
            if best_complete is None or _path_key_better(
                candidate[0], candidate[1], best_complete[0], best_complete[1]
            ):
                best_complete = candidate
        for target in usable_targets:
            next_layer.pop(target, None)
        if not next_layer:
            break
        frontier = next_layer
    return None if best_complete is None else best_complete[1]


def _fraction_to_float(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf


def _path_cost_exact(graph: WeightedGraph, path: tuple[int, ...]) -> Fraction | None:
    total = Fraction(0)
    for u, v in zip(path, path[1:]):
        weight = graph.weight(u, v)
        if weight is None:
            return None
        total += Fraction(weight)
    return total


def _path_cost(graph: WeightedGraph, path: tuple[int, ...]) -> float | None:
    total = _path_cost_exact(graph, path)
    if total is None:
        return None
    return _fraction_to_float(total)


def _validate_max_detour_hops(max_detour_hops: int | None) -> int | None:
    if max_detour_hops is None:
        return None
    if (
        isinstance(max_detour_hops, bool)
        or not isinstance(max_detour_hops, int)
        or max_detour_hops < 0
    ):
        raise ValueError("max_detour_hops must be a non-negative integer or None")
    return int(max_detour_hops)


def _precompute_backups(
    graph: WeightedGraph,
    dst: int,
    *,
    failure_mode: str,
    max_detour_hops: int | None,
    bidirectional_failure: bool,
) -> BackupTable:
    target = _validate_node(dst, graph.num_nodes, "dst")
    hop_limit = _validate_max_detour_hops(max_detour_hops)
    primary = compute_primary_next_hops(graph, target)
    entries: dict[tuple[int, int], BackupEntry] = {}

    for u in range(graph.num_nodes):
        v = primary[u]
        if v is None:
            continue
        forbidden_nodes: frozenset[int]
        forbidden_edges: frozenset[tuple[int, int]]
        if failure_mode == "node":
            if v == target:
                continue
            forbidden_nodes = frozenset({v})
            forbidden_edges = frozenset()
            merge_targets: set[int] = set()
            current: int | None = primary.get(v)
            while current is not None and current not in merge_targets:
                merge_targets.add(current)
                current = primary.get(current)
            if not merge_targets:
                merge_targets.add(target)
        else:
            forbidden_nodes = frozenset()
            edge_failures = {(u, v)}
            if bidirectional_failure:
                edge_failures.add((v, u))
            forbidden_edges = frozenset(edge_failures)
            merge_targets = set()
            current = v
            while current is not None and current not in merge_targets:
                merge_targets.add(current)
                current = primary.get(current)
            if not merge_targets:
                merge_targets.add(target)

        path = _path_to_targets(
            graph,
            u,
            merge_targets,
            forbidden_nodes=forbidden_nodes,
            forbidden_edges=forbidden_edges,
            max_detour_hops=hop_limit,
        )
        if path is None:
            entry = BackupEntry(
                detection_node=u,
                failed_next_hop=v,
                status=_NO_BACKUP,
                path=(),
                merge_node=None,
                cost=None,
                hop_count=None,
            )
        else:
            entry = BackupEntry(
                detection_node=u,
                failed_next_hop=v,
                status=_BACKUP_OK,
                path=path,
                merge_node=path[-1],
                cost=_path_cost(graph, path),
                hop_count=len(path) - 1,
            )
        entries[(u, v)] = entry

    return BackupTable(
        dst=target,
        failure_mode=failure_mode,
        primary_next_hops=dict(primary),
        entries=entries,
        bidirectional_failure=bool(bidirectional_failure),
    )


def precompute_local_backups(
    graph: WeightedGraph,
    dst: int,
    *,
    max_detour_hops: int | None = None,
    bidirectional_failure: bool = True,
) -> BackupTable:
    """Precompute explicit local backup segments for each primary edge."""

    return _precompute_backups(
        graph,
        dst,
        failure_mode="edge",
        max_detour_hops=max_detour_hops,
        bidirectional_failure=bidirectional_failure,
    )


def precompute_node_backups(
    graph: WeightedGraph,
    dst: int,
    *,
    max_detour_hops: int | None = None,
) -> BackupTable:
    """Precompute explicit local backup segments for next-hop node failures."""

    return _precompute_backups(
        graph,
        dst,
        failure_mode="node",
        max_detour_hops=max_detour_hops,
        bidirectional_failure=False,
    )


class _DeliveredStatus(str):
    def __eq__(self, other: object) -> bool:
        if isinstance(other, str) and other.lower() == "delivered" and self.lower() == "delivered":
            return True
        return str.__eq__(self, other)

    def __hash__(self) -> int:
        return str.__hash__(self)


_DELIVERED = _DeliveredStatus("delivered")
_NO_BACKUP_STATUS = "NO_BACKUP"
_BACKUP_FAILED_STATUS = "BACKUP_FAILED"
_LOOP_DETECTED_STATUS = "LOOP_DETECTED"
_HOP_LIMIT_STATUS = "HOP_LIMIT"


@dataclass(frozen=True)
class ForwardingResult:
    status: str
    path: tuple[int, ...]
    revisited_nodes: tuple[int, ...]
    stretch: float | None

    @property
    def delivered(self) -> bool:
        return self.status == "delivered"

    @property
    def ok(self) -> bool:
        return self.delivered

    @property
    def hops(self) -> int:
        return max(0, len(self.path) - 1)


def _lookup_backup_entry(
    backups: BackupTable | Mapping[Any, Any], u: int, v: int
) -> BackupEntry | None:
    if isinstance(backups, BackupTable):
        return backups.entries.get((u, v))
    if isinstance(backups, Mapping):
        entry = backups.get((u, v))
        if entry is not None:
            return entry
        entry = backups.get(u)
        if entry is not None:
            failed = getattr(entry, "failed_next_hop", None)
            if failed is None or failed == v:
                return entry
        return None
    getter = getattr(backups, "get_entry", None)
    if callable(getter):
        return getter(u, v)
    return None


def _compute_stretch(
    graph: WeightedGraph, path: tuple[int, ...], src: int, dst: int
) -> float | None:
    actual = _path_cost_exact(graph, path)
    if actual is None:
        return None
    if src == dst:
        return 1.0
    baseline = _reverse_distances(graph, dst)[src]
    if baseline is None or baseline <= 0:
        return None
    return _fraction_to_float(actual / baseline)


def simulate_forwarding(
    graph: WeightedGraph,
    primary: Mapping[int, int | None],
    backups: BackupTable,
    src: int,
    dst: int,
    *,
    failed_edges: Collection[tuple[int, int]] = (),
    failed_nodes: Collection[int] = (),
    max_hops: int = 64,
) -> ForwardingResult:
    """Simulate data-plane forwarding with explicit local backup repair."""

    source = _validate_node(src, graph.num_nodes, "src")
    target = _validate_node(dst, graph.num_nodes, "dst")
    if isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 0:
        raise ValueError("max_hops must be a non-negative integer")

    failed_edge_set = {(int(u), int(v)) for u, v in failed_edges}
    if backups.bidirectional_failure:
        failed_edge_set |= {(v, u) for u, v in list(failed_edge_set)}
    failed_node_set = {int(node) for node in failed_nodes}

    path: list[int] = [source]
    visited_states: set[tuple[int, tuple[int, ...]]] = set()
    remaining: tuple[int, ...] = ()
    current = source

    def finish(status: str) -> ForwardingResult:
        path_tuple = tuple(path)
        seen: set[int] = set()
        revisited: list[int] = []
        for node in path_tuple:
            if node in seen and node not in revisited:
                revisited.append(node)
            seen.add(node)
        return ForwardingResult(
            status=status,
            path=path_tuple,
            revisited_nodes=tuple(revisited),
            stretch=_compute_stretch(graph, path_tuple, source, target),
        )

    while True:
        state = (current, remaining)
        if state in visited_states:
            return finish(_LOOP_DETECTED_STATUS)
        visited_states.add(state)

        if current == target:
            return finish(_DELIVERED)

        if len(path) - 1 >= max_hops:
            return finish(_HOP_LIMIT_STATUS)

        if remaining:
            next_node = remaining[0]
            next_remaining = remaining[1:]
            if (
                next_node in failed_node_set
                or (current, next_node) in failed_edge_set
                or not graph.has_edge(current, next_node)
            ):
                return finish(_BACKUP_FAILED_STATUS)
            remaining = next_remaining
            current = next_node
            path.append(current)
            continue

        next_hop = primary.get(current)
        if next_hop is None:
            return finish(_NO_BACKUP_STATUS)

        if next_hop in failed_node_set or (current, next_hop) in failed_edge_set:
            entry = _lookup_backup_entry(backups, current, next_hop)
            if entry is None or not entry.available:
                return finish(_NO_BACKUP_STATUS)
            if entry.path[0] != current or len(entry.path) < 2:
                return finish(_NO_BACKUP_STATUS)
            remaining = tuple(entry.path[1:])
            continue

        current = next_hop
        path.append(current)
