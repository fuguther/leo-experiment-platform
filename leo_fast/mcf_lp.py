"""K-candidate-path multicommodity-flow snapshot bounds via HiGHS.

The solver is intentionally offline/oracle-only.  It takes an already frozen
directed-link snapshot and up to ``k`` (default and hard maximum 10) simple
candidate paths per commodity.  It does not inspect live queues, routes, or
future ephemeris state.

Candidate paths
---------------
``Commodity.candidate_paths`` is the deterministic candidate set for one
commodity:

* a non-empty sequence is used after validation (simple, connected, unique,
  at most ``k`` entries); parallel links are distinct link-id options;
* an empty sequence means "generate from the topology".  Generation uses only
  links with positive capacity, enumerates a bounded pool of simple paths by
  hop count then lexicographic link-id sequence, and chooses up to ``k`` paths
  with a deterministic greedy diversity rule.  The search is deterministic and
  bounded; reachability is checked independently by BFS, so hitting the
  enumeration budget never turns a reachable commodity into an "unreachable"
  one (the deterministic shortest-hop BFS path is returned).

If generation yields no path for a positive-demand commodity, that commodity is
*unreachable* (no usable connection).  Min-MLU rejects such a snapshot as
infeasible.  Max-Throughput keeps it as an unmet-demand row and returns an
optimal zero-acceptance solution for it.

Objectives
----------
``max_throughput``
    Maximize accepted offered load subject to per-commodity demand upper bounds
    and hard link capacities.  This problem is always feasible (zero accepted
    load), so an optimal result may still report unmet demand.

``min_mlu``
    Require every commodity's full demand and minimize the maximum link
    utilization ``max_l(load_l / capacity_l)``.  There is no absolute-capacity
    row here: a reachable but overloaded snapshot returns
    ``max_link_utilization > 1`` instead of being rejected.  Only an
    unreachable positive-demand commodity (or a path forced through a
    zero-capacity link) is infeasible.

Example
-------
>>> links = (
...     Link("ab", "a", "b", 10.0),
...     Link("bd", "b", "d", 10.0),
...     Link("ac", "a", "c", 10.0),
...     Link("cd", "c", "d", 10.0),
... )
>>> demands = (
...     Commodity("od", "a", "d", 15.0, (("ab", "bd"), ("ac", "cd"))),
... )
>>> result = solve_snapshot(links, demands, objective="min_mlu", k=10)
>>> result.status, result.max_link_utilization
('optimal', 0.75)
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np


MAX_CANDIDATE_PATHS = 10
Objective = Literal["max_throughput", "min_mlu"]
FullObjective = Literal["max_throughput", "max_concurrent_flow"]

# The deterministic simple-path enumeration is bounded so an adversarial
# topology cannot stall the offline oracle.  Reachability is checked by BFS
# independently, so hitting the budget never creates a false "unreachable".
_PATH_SEARCH_MIN_BUDGET = 4096
_PATH_SEARCH_BUDGET_FACTOR = 64
_PATH_SEARCH_BUDGET_CAP = 200_000


class McfInputError(ValueError):
    """The snapshot is malformed or violates the candidate-path contract."""


class McfSolverError(RuntimeError):
    """HiGHS failed to return a usable optimal solution."""


class McfInfeasibleError(McfSolverError):
    """The requested full-demand Min-MLU problem is infeasible."""


@dataclass(frozen=True, slots=True)
class Link:
    """A directed link with a snapshot capacity in bit/s."""

    link_id: str
    tail: str
    head: str
    capacity_bps: float


@dataclass(frozen=True, slots=True)
class Commodity:
    """One offered load and its deterministic path candidates.

    ``candidate_paths`` may be empty, in which case up to ``k`` simple
    source->target paths are generated deterministically from the topology.
    """

    commodity_id: str
    source: str
    target: str
    demand_bps: float
    candidate_paths: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class PathAllocation:
    commodity_id: str
    path_index: int
    path: tuple[str, ...]
    flow_bps: float


@dataclass(frozen=True, slots=True)
class LinkLoad:
    link_id: str
    load_bps: float
    capacity_bps: float
    utilization: float | None


@dataclass(frozen=True, slots=True)
class FullMcfResult:
    objective: FullObjective
    bound_kind: Literal["full_graph_upper_bound"]
    status: str
    total_demand_bps: float
    accepted_bps: float
    unmet_demand_bps: float
    delivery_upper_bound: float
    concurrent_flow_ratio: float | None
    min_mlu: float | None
    max_link_utilization: float
    link_loads: tuple[LinkLoad, ...]
    solver_message: str
    aggregation_axis: Literal["destination", "source"]
    num_groups: int


@dataclass(frozen=True, slots=True)
class McfResult:
    objective: Objective
    status: str
    total_demand_bps: float
    accepted_bps: float
    unmet_demand_bps: float
    max_link_utilization: float
    allocations: tuple[PathAllocation, ...]
    link_loads: tuple[LinkLoad, ...]
    solver_message: str
    candidate_path_limit: int

    @property
    def fully_satisfied(self) -> bool:
        return math.isclose(
            self.accepted_bps,
            self.total_demand_bps,
            rel_tol=1.0e-9,
            abs_tol=1.0e-6,
        )


def _finite_nonnegative(value: Any, path: str, *, allow_zero: bool = True) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise McfInputError(f"{path} must be a finite number")
    result = float(value)
    if result < 0.0 or (not allow_zero and result == 0.0):
        relation = "positive" if not allow_zero else "nonnegative"
        raise McfInputError(f"{path} must be {relation}")
    return result


def _nonempty_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise McfInputError(f"{path} must be a nonempty string")
    return value


def _normalize_links(links: Sequence[Link]) -> tuple[Link, ...]:
    if isinstance(links, (str, bytes)) or not isinstance(links, Sequence):
        raise McfInputError("links must be a sequence of Link objects")
    normalized: list[Link] = []
    by_id: dict[str, Link] = {}
    for index, link in enumerate(links):
        if not isinstance(link, Link):
            raise McfInputError(f"links[{index}] must be a Link")
        link_id = _nonempty_string(link.link_id, f"links[{index}].link_id")
        if link_id in by_id:
            raise McfInputError(f"duplicate link_id {link_id!r}")
        tail = _nonempty_string(link.tail, f"links[{index}].tail")
        head = _nonempty_string(link.head, f"links[{index}].head")
        if tail == head:
            raise McfInputError(f"link {link_id!r} must not be a self-loop")
        capacity = _finite_nonnegative(link.capacity_bps, f"links[{index}].capacity_bps")
        value = Link(link_id, tail, head, capacity)
        by_id[link_id] = value
        normalized.append(value)
    if not normalized:
        raise McfInputError("links must not be empty")
    return tuple(normalized)


def _usable_adjacency(
    links_by_id: Mapping[str, Link],
) -> dict[str, list[tuple[str, str]]]:
    """Build sorted ``tail -> (link_id, head)`` adjacency for usable links."""

    adjacency: dict[str, list[tuple[str, str]]] = {}
    for link in links_by_id.values():
        if link.capacity_bps <= 0.0:
            continue
        adjacency.setdefault(link.tail, []).append((link.link_id, link.head))
        adjacency.setdefault(link.head, [])
    for neighbours in adjacency.values():
        neighbours.sort()
    return adjacency


def _bfs_shortest_path(
    adjacency: Mapping[str, Sequence[tuple[str, str]]],
    source: str,
    target: str,
) -> tuple[str, ...] | None:
    """Return a deterministic shortest-hop source->target link path, if any."""

    if source == target:
        return ()
    predecessor: dict[str, tuple[str, str]] = {}
    visited = {source}
    queue: deque[str] = deque([source])
    while queue:
        node = queue.popleft()
        for link_id, head in adjacency.get(node, ()):
            if head in visited:
                continue
            visited.add(head)
            predecessor[head] = (node, link_id)
            if head == target:
                path: list[str] = []
                cursor = target
                while cursor != source:
                    previous, parent_link = predecessor[cursor]
                    path.append(parent_link)
                    cursor = previous
                path.reverse()
                return tuple(path)
            queue.append(head)
    return None


def _select_diverse_paths(
    pool: Sequence[tuple[str, ...]],
    k: int,
) -> tuple[tuple[str, ...], ...]:
    """Greedily pick up to ``k`` paths that spread across distinct links."""

    if len(pool) <= k:
        return tuple(pool)
    selected: list[tuple[str, ...]] = []
    remaining = list(pool)
    edge_usage: dict[str, int] = {}
    while remaining and len(selected) < k:

        def key(path: tuple[str, ...]):
            shares = [edge_usage.get(link_id, 0) for link_id in path]
            return (max(shares, default=0), sum(shares), len(path), path)

        best = min(remaining, key=key)
        remaining.remove(best)
        selected.append(best)
        for link_id in best:
            edge_usage[link_id] = edge_usage.get(link_id, 0) + 1
    return tuple(selected)


def _generate_candidate_paths(
    links_by_id: Mapping[str, Link],
    source: str,
    target: str,
    k: int,
) -> tuple[tuple[str, ...], ...]:
    """Deterministically generate up to ``k`` simple usable paths.

    A bounded pool of simple paths is enumerated by hop count and then by the
    lexicographic link-id sequence.  Up to ``k`` paths are then chosen from the
    pool with a deterministic greedy diversity rule, so a K-path oracle does not
    spend every slot on paths that share the same bottleneck link.  Parallel
    links are distinct candidates because candidates are link-id sequences, not
    node sequences.  Zero-capacity links are excluded: they cannot carry an
    offered load.
    """

    if source == target:
        return ()
    adjacency = _usable_adjacency(links_by_id)
    if source not in adjacency or target not in adjacency:
        return ()
    fallback = _bfs_shortest_path(adjacency, source, target)
    if fallback is None:
        return ()
    predecessors: dict[str, list[str]] = defaultdict(list)
    for node, edges in adjacency.items():
        for _, head in edges:
            predecessors[head].append(node)
    distance_to_target = {target: 0}
    frontier = deque([target])
    while frontier:
        node = frontier.popleft()
        for predecessor in predecessors[node]:
            if predecessor not in distance_to_target:
                distance_to_target[predecessor] = 1 + distance_to_target[node]
                frontier.append(predecessor)
    max_hops = max(1, len(adjacency) - 1)
    pool_limit = max(k * 16, 64)
    budget = min(
        _PATH_SEARCH_BUDGET_CAP,
        max(
            _PATH_SEARCH_MIN_BUDGET,
            _PATH_SEARCH_BUDGET_FACTOR
            * pool_limit
            * max(1, len(links_by_id)),
        ),
    )
    pool: list[tuple[str, ...]] = []
    heap: list[tuple[int, tuple[str, ...], tuple[str, ...]]] = [
        (distance_to_target[source], (), (source,))
    ]
    expansions = 0
    while heap and len(pool) < pool_limit and expansions < budget:
        _, path, nodes = heapq.heappop(heap)
        expansions += 1
        if nodes[-1] == target:
            pool.append(path)
            continue
        if len(path) >= max_hops:
            continue
        for link_id, head in adjacency.get(nodes[-1], ()):
            if head in nodes or head not in distance_to_target:
                continue
            lower_bound = len(path) + 1 + distance_to_target[head]
            heapq.heappush(heap, (lower_bound, path + (link_id,), nodes + (head,)))
    if not pool:
        pool.append(fallback)
    return _select_diverse_paths(pool, k)


def _normalize_explicit_paths(
    commodity_id: str,
    source: str,
    target: str,
    paths_raw: Sequence[Sequence[str]],
    links_by_id: Mapping[str, Link],
) -> tuple[tuple[str, ...], ...]:
    paths: list[tuple[str, ...]] = []
    seen_paths: set[tuple[str, ...]] = set()
    for path_index, raw_path in enumerate(paths_raw):
        if isinstance(raw_path, (str, bytes)) or not isinstance(raw_path, Sequence):
            raise McfInputError(
                f"commodity {commodity_id!r} path {path_index} must be a link-id sequence"
            )
        path = tuple(raw_path)
        if not path:
            raise McfInputError(f"commodity {commodity_id!r} path {path_index} is empty")
        if any(not isinstance(link_id, str) or not link_id for link_id in path):
            raise McfInputError(
                f"commodity {commodity_id!r} path {path_index} contains an invalid link id"
            )
        if len(path) != len(set(path)):
            raise McfInputError(
                f"commodity {commodity_id!r} path {path_index} repeats a link"
            )
        missing = [link_id for link_id in path if link_id not in links_by_id]
        if missing:
            raise McfInputError(
                f"commodity {commodity_id!r} path {path_index} references unknown links "
                f"{missing}"
            )
        first_link = links_by_id[path[0]]
        if first_link.tail != source:
            raise McfInputError(
                f"commodity {commodity_id!r} path {path_index} does not connect "
                f"{source!r}->{target!r}"
            )
        visited = {source}
        cursor = source
        for link_id in path:
            link = links_by_id[link_id]
            if link.tail != cursor:
                raise McfInputError(
                    f"commodity {commodity_id!r} path {path_index} is disconnected "
                    f"between {cursor!r} and {link.tail!r}"
                )
            if link.head in visited:
                raise McfInputError(
                    f"commodity {commodity_id!r} path {path_index} repeats a node"
                )
            visited.add(link.head)
            cursor = link.head
        if cursor != target:
            raise McfInputError(
                f"commodity {commodity_id!r} path {path_index} does not connect "
                f"{source!r}->{target!r}"
            )
        if path in seen_paths:
            raise McfInputError(
                f"commodity {commodity_id!r} duplicates candidate path {path_index}"
            )
        seen_paths.add(path)
        paths.append(path)
    return tuple(paths)


def _normalize_commodities(
    commodities: Sequence[Commodity],
    links_by_id: Mapping[str, Link],
    k: int,
) -> tuple[Commodity, ...]:
    if isinstance(commodities, (str, bytes)) or not isinstance(commodities, Sequence):
        raise McfInputError("commodities must be a sequence of Commodity objects")
    normalized: list[Commodity] = []
    ids: set[str] = set()
    for commodity_index, commodity in enumerate(commodities):
        if not isinstance(commodity, Commodity):
            raise McfInputError(f"commodities[{commodity_index}] must be a Commodity")
        commodity_id = _nonempty_string(
            commodity.commodity_id, f"commodities[{commodity_index}].commodity_id"
        )
        if commodity_id in ids:
            raise McfInputError(f"duplicate commodity_id {commodity_id!r}")
        ids.add(commodity_id)
        source = _nonempty_string(
            commodity.source, f"commodities[{commodity_index}].source"
        )
        target = _nonempty_string(
            commodity.target, f"commodities[{commodity_index}].target"
        )
        if source == target:
            raise McfInputError(
                f"commodity {commodity_id!r} must have distinct endpoints"
            )
        demand = _finite_nonnegative(
            commodity.demand_bps, f"commodities[{commodity_index}].demand_bps"
        )
        paths_raw = commodity.candidate_paths
        if isinstance(paths_raw, (str, bytes)) or not isinstance(paths_raw, Sequence):
            raise McfInputError(
                f"commodities[{commodity_index}].candidate_paths must be a sequence"
            )
        if len(paths_raw) > k:
            raise McfInputError(
                f"commodity {commodity_id!r} supplies {len(paths_raw)} candidate paths; "
                f"expected at most {k}"
            )
        if paths_raw:
            paths = _normalize_explicit_paths(
                commodity_id, source, target, paths_raw, links_by_id
            )
        else:
            paths = _generate_candidate_paths(links_by_id, source, target, k)
        normalized.append(Commodity(commodity_id, source, target, demand, paths))
    if not normalized:
        raise McfInputError("commodities must not be empty")
    return tuple(normalized)


def _validate_request(links: Sequence[Link], commodities: Sequence[Commodity], k: int):
    if type(k) is not int or not 1 <= k <= MAX_CANDIDATE_PATHS:
        raise McfInputError(f"k must be an integer in [1,{MAX_CANDIDATE_PATHS}]")
    normalized_links = _normalize_links(links)
    links_by_id = {link.link_id: link for link in normalized_links}
    normalized_commodities = _normalize_commodities(commodities, links_by_id, k)
    return normalized_links, normalized_commodities, links_by_id


def _path_variables(commodities: Sequence[Commodity]):
    variables: list[tuple[int, int, tuple[str, ...]]] = []
    for commodity_index, commodity in enumerate(commodities):
        for path_index, path in enumerate(commodity.candidate_paths):
            variables.append((commodity_index, path_index, path))
    return variables


def _solve_highs(objective: np.ndarray, **constraints: Any):
    # Graph construction and path selection do not require the solver.
    from scipy.optimize import linprog

    return linprog(objective, method="highs", **constraints)


def _solve_max_throughput(links, commodities, links_by_id):
    from scipy.sparse import csc_matrix

    variables = _path_variables(commodities)
    path_count = len(variables)
    if path_count == 0:
        return SimpleNamespace(
            x=np.zeros(0, dtype=np.float64),
            message="no candidate paths; zero-flow solution",
        ), variables
    commodity_count = len(commodities)
    row_count = commodity_count + len(links)
    b_ub = np.zeros(row_count, dtype=np.float64)
    for commodity_index, commodity in enumerate(commodities):
        b_ub[commodity_index] = commodity.demand_bps
    link_rows = {link.link_id: commodity_count + index for index, link in enumerate(links)}
    for link in links:
        b_ub[link_rows[link.link_id]] = link.capacity_bps
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for variable_index, (owner, _, path) in enumerate(variables):
        rows.append(owner)
        cols.append(variable_index)
        data.append(1.0)
        for link_id in path:
            rows.append(link_rows[link_id])
            cols.append(variable_index)
            data.append(1.0)
    a_ub = csc_matrix(
        (np.asarray(data, dtype=np.float64), (rows, cols)),
        shape=(row_count, path_count),
    )
    objective = -np.ones(path_count, dtype=np.float64)
    result = _solve_highs(
        objective,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=[(0.0, None)] * path_count,
    )
    if result.status != 0 or result.x is None:
        raise McfSolverError(
            f"HiGHS max-throughput failed with status={result.status}: {result.message}"
        )
    return result, variables


def _solve_min_mlu(links, commodities, links_by_id):
    from scipy.sparse import csc_matrix

    variables = _path_variables(commodities)
    path_count = len(variables)
    if path_count == 0:
        # Callers reject unreachable positive-demand commodities before this
        # point; the only remaining case is a zero-demand snapshot.
        return SimpleNamespace(
            x=np.zeros(0, dtype=np.float64),
            message="no flow required",
        ), variables
    variable_count = path_count + 1
    z_index = path_count
    b_eq = np.array(
        [commodity.demand_bps for commodity in commodities],
        dtype=np.float64,
    )
    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_data: list[float] = []
    link_rows = {link.link_id: index for index, link in enumerate(links)}
    for variable_index, (owner, _, path) in enumerate(variables):
        eq_rows.append(owner)
        eq_cols.append(variable_index)
        eq_data.append(1.0)
        for link_id in path:
            ub_rows.append(link_rows[link_id])
            ub_cols.append(variable_index)
            ub_data.append(1.0)
    for index, link in enumerate(links):
        if link.capacity_bps > 0.0:
            # load_l - capacity_l * z <= 0.  z may exceed 1, so an overloaded
            # but reachable snapshot yields MLU > 1 instead of being rejected
            # by an absolute-capacity row.
            ub_rows.append(index)
            ub_cols.append(z_index)
            ub_data.append(-link.capacity_bps)
        # capacity == 0 leaves load_l <= 0, i.e. no flow on that link.
    a_eq = csc_matrix(
        (np.asarray(eq_data, dtype=np.float64), (eq_rows, eq_cols)),
        shape=(len(commodities), variable_count),
    )
    a_ub = csc_matrix(
        (np.asarray(ub_data, dtype=np.float64), (ub_rows, ub_cols)),
        shape=(len(links), variable_count),
    )
    b_ub = np.zeros(len(links), dtype=np.float64)
    objective = np.zeros(variable_count, dtype=np.float64)
    objective[z_index] = 1.0
    result = _solve_highs(
        objective,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(0.0, None)] * variable_count,
    )
    if result.status == 2:
        raise McfInfeasibleError(
            f"full-demand Min-MLU snapshot is infeasible: {result.message}"
        )
    if result.status != 0 or result.x is None:
        raise McfSolverError(
            f"HiGHS Min-MLU failed with status={result.status}: {result.message}"
        )
    return result, variables


def _materialize_result(
    *,
    objective: Objective,
    solver_result: Any,
    variables: Sequence[tuple[int, int, tuple[str, ...]]],
    links: Sequence[Link],
    commodities: Sequence[Commodity],
    k: int,
) -> McfResult:
    flows = np.asarray(solver_result.x[: len(variables)], dtype=np.float64)
    maximum_abs_flow = max((abs(float(value)) for value in flows), default=0.0)
    tolerance = 1.0e-8 * max(1.0, maximum_abs_flow)
    if bool((flows < -tolerance).any()):
        raise McfSolverError("HiGHS returned a materially negative path allocation")
    flows = np.where(flows < 0.0, 0.0, flows)
    link_load = {link.link_id: 0.0 for link in links}
    allocations: list[PathAllocation] = []
    accepted_by_commodity = {commodity.commodity_id: 0.0 for commodity in commodities}
    for flow, (commodity_index, path_index, path) in zip(flows, variables, strict=True):
        flow_value = float(flow)
        if flow_value > tolerance:
            commodity = commodities[commodity_index]
            allocations.append(
                PathAllocation(commodity.commodity_id, path_index, path, flow_value)
            )
            accepted_by_commodity[commodity.commodity_id] += flow_value
            for link_id in path:
                link_load[link_id] += flow_value
    total_demand = float(sum(commodity.demand_bps for commodity in commodities))
    accepted = float(sum(accepted_by_commodity.values()))
    if objective == "min_mlu":
        demand_tolerance = 1.0e-8 * max(1.0, total_demand)
        if not math.isclose(accepted, total_demand, rel_tol=0.0, abs_tol=demand_tolerance):
            raise McfSolverError(
                f"HiGHS Min-MLU solution accepted {accepted!r} of {total_demand!r} bit/s"
            )
    unmet = max(0.0, total_demand - accepted)
    link_loads: list[LinkLoad] = []
    utilizations: list[float] = []
    for link in links:
        load = float(link_load[link.link_id])
        capacity = float(link.capacity_bps)
        if capacity == 0.0:
            utilization = 0.0 if load <= tolerance else math.inf
        else:
            utilization = load / capacity
        if math.isfinite(utilization):
            utilizations.append(float(utilization))
        else:
            utilizations.append(math.inf)
        link_loads.append(LinkLoad(link.link_id, load, capacity, utilization))
    max_utilization = max(utilizations, default=0.0)
    return McfResult(
        objective=objective,
        status="optimal",
        total_demand_bps=total_demand,
        accepted_bps=accepted,
        unmet_demand_bps=unmet,
        max_link_utilization=max_utilization,
        allocations=tuple(allocations),
        link_loads=tuple(link_loads),
        solver_message=str(solver_result.message),
        candidate_path_limit=k,
    )


def solve_snapshot(
    links: Sequence[Link],
    commodities: Sequence[Commodity],
    *,
    objective: Objective | str = "max_throughput",
    k: int = MAX_CANDIDATE_PATHS,
) -> McfResult:
    """Solve one frozen snapshot with at most ``k`` candidate paths per commodity.

    ``k`` defaults to 10 and is capped at 10.  Explicit candidate paths must be
    simple, connected, unique, and at most ``k`` in number.  An empty candidate
    sequence auto-generates up to ``k`` deterministic simple paths from the
    positive-capacity topology.

    Max-Throughput maximises accepted load under hard link capacities and
    treats an unreachable commodity as zero-accepted (unmet) demand.  Min-MLU
    enforces every offered demand and minimises the maximum link load ratio; it
    raises :class:`McfInfeasibleError` only when a positive-demand commodity has
    no usable connection (or a forced zero-capacity link makes the full demand
    impossible).  A reachable overloaded snapshot is a valid Min-MLU solution
    with ``max_link_utilization > 1``.
    """

    if objective not in ("max_throughput", "min_mlu"):
        raise McfInputError("objective must be 'max_throughput' or 'min_mlu'")
    normalized_links, normalized_commodities, links_by_id = _validate_request(
        links, commodities, k
    )
    if objective == "min_mlu":
        unreachable = [
            commodity.commodity_id
            for commodity in normalized_commodities
            if commodity.demand_bps > 0.0 and not commodity.candidate_paths
        ]
        if unreachable:
            raise McfInfeasibleError(
                "full-demand Min-MLU snapshot is infeasible: no usable connection for "
                + ", ".join(repr(item) for item in unreachable)
            )
        solver_result, variables = _solve_min_mlu(
            normalized_links, normalized_commodities, links_by_id
        )
    else:
        solver_result, variables = _solve_max_throughput(
            normalized_links, normalized_commodities, links_by_id
        )
    return _materialize_result(
        objective=objective,
        solver_result=solver_result,
        variables=variables,
        links=normalized_links,
        commodities=normalized_commodities,
        k=k,
    )


solve_mcf_snapshot = solve_snapshot


def _normalize_full_demands(
    commodities: Sequence[Commodity],
) -> tuple[tuple[str, str, float], ...]:
    if isinstance(commodities, (str, bytes)) or not isinstance(
        commodities, Sequence
    ):
        raise McfInputError("commodities must be a sequence of Commodity objects")
    rows: list[tuple[str, str, float]] = []
    for index, commodity in enumerate(commodities):
        if not isinstance(commodity, Commodity):
            raise McfInputError(f"commodities[{index}] must be a Commodity")
        source = _nonempty_string(
            commodity.source, f"commodities[{index}].source"
        )
        target = _nonempty_string(
            commodity.target, f"commodities[{index}].target"
        )
        demand = _finite_nonnegative(
            commodity.demand_bps, f"commodities[{index}].demand_bps"
        )
        rows.append((source, target, demand))
    return tuple(rows)


def _full_link_loads(
    links: Sequence[Link],
    usable_links: Sequence[tuple[int, Link]],
    edge_loads: Sequence[float],
) -> tuple[tuple[LinkLoad, ...], float]:
    load_by_id = {link.link_id: 0.0 for link in links}
    for (_, link), raw_load in zip(usable_links, edge_loads, strict=True):
        load = float(raw_load)
        if load < 0.0:
            load = 0.0
        load_by_id[link.link_id] = load
    link_loads: list[LinkLoad] = []
    max_utilization = 0.0
    for link in links:
        load = load_by_id[link.link_id]
        capacity = float(link.capacity_bps)
        if capacity == 0.0:
            utilization = 0.0 if load == 0.0 else math.inf
        else:
            utilization = load / capacity
        if math.isfinite(utilization):
            max_utilization = max(max_utilization, float(utilization))
        else:
            max_utilization = math.inf
        link_loads.append(LinkLoad(link.link_id, load, capacity, utilization))
    return tuple(link_loads), float(max_utilization)


def _build_full_lp(
    *,
    axis: Literal["destination", "source"],
    anchors: Sequence[str],
    active_pairs: Sequence[tuple[tuple[str, str], float]],
    nodes: Sequence[str],
    usable_links: Sequence[tuple[int, Link]],
    objective: FullObjective,
):
    from scipy.sparse import csc_matrix

    edge_count = len(usable_links)
    group_count = len(anchors)
    pair_count = len(active_pairs)
    flow_variables = group_count * edge_count
    variable_count = flow_variables + (
        pair_count if objective == "max_throughput" else 1
    )
    anchor_group = {anchor: group for group, anchor in enumerate(anchors)}
    off_edges: dict[str, list[int]] = defaultdict(list)
    in_edges: dict[str, list[int]] = defaultdict(list)
    for edge_index, (_, link) in enumerate(usable_links):
        off_edges[link.tail].append(edge_index)
        in_edges[link.head].append(edge_index)

    if objective == "max_throughput":
        y_start = flow_variables
        terms: dict[tuple[int, str], tuple[int, float]] = {}
        bounds: list[tuple[float, float | None]] = [
            (0.0, None)
        ] * variable_count
        for pair_index, ((source, target), demand) in enumerate(active_pairs):
            y_column = y_start + pair_index
            bounds[y_column] = (0.0, demand)
            if axis == "destination":
                group = anchor_group[target]
                terms[(group, source)] = (y_column, -1.0)
            else:
                group = anchor_group[source]
                terms[(group, target)] = (y_column, 1.0)
    else:
        lambda_column = variable_count - 1
        terms = {}
        bounds = [(0.0, None)] * variable_count
        for (source, target), demand in active_pairs:
            if axis == "destination":
                group = anchor_group[target]
                terms[(group, source)] = (lambda_column, -demand)
            else:
                group = anchor_group[source]
                terms[(group, target)] = (lambda_column, demand)

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    row_count = 0
    for group, anchor in enumerate(anchors):
        base = group * edge_count
        for node in nodes:
            if node == anchor:
                continue
            row_has_entries = False
            for edge_index in off_edges.get(node, ()):
                eq_rows.append(row_count)
                eq_cols.append(base + edge_index)
                eq_data.append(1.0)
                row_has_entries = True
            for edge_index in in_edges.get(node, ()):
                eq_rows.append(row_count)
                eq_cols.append(base + edge_index)
                eq_data.append(-1.0)
                row_has_entries = True
            term = terms.get((group, node))
            if term is not None:
                column, coefficient = term
                eq_rows.append(row_count)
                eq_cols.append(column)
                eq_data.append(float(coefficient))
                row_has_entries = True
            if row_has_entries:
                row_count += 1
    a_eq = csc_matrix(
        (
            np.asarray(eq_data, dtype=np.float64),
            (np.asarray(eq_rows, dtype=np.int64), np.asarray(eq_cols, dtype=np.int64)),
        ),
        shape=(row_count, variable_count),
    )
    b_eq = np.zeros(row_count, dtype=np.float64)

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_data: list[float] = []
    for group in range(group_count):
        base = group * edge_count
        for edge_index in range(edge_count):
            ub_rows.append(edge_index)
            ub_cols.append(base + edge_index)
            ub_data.append(1.0)
    a_ub = csc_matrix(
        (
            np.asarray(ub_data, dtype=np.float64),
            (np.asarray(ub_rows, dtype=np.int64), np.asarray(ub_cols, dtype=np.int64)),
        ),
        shape=(edge_count, variable_count),
    )
    b_ub = np.asarray(
        [link.capacity_bps for _, link in usable_links], dtype=np.float64
    )
    costs = np.zeros(variable_count, dtype=np.float64)
    if objective == "max_throughput":
        costs[flow_variables:] = -1.0
    else:
        costs[-1] = -1.0
    constraints: dict[str, Any] = {
        "A_eq": a_eq,
        "b_eq": b_eq,
        "bounds": bounds,
    }
    if edge_count > 0:
        constraints["A_ub"] = a_ub
        constraints["b_ub"] = b_ub
    result = _solve_highs(costs, **constraints)
    if result.status != 0 or result.x is None:
        raise McfSolverError(
            f"HiGHS full-graph {objective} failed with status={result.status}: "
            f"{result.message}"
        )
    return result, flow_variables, variable_count


def solve_full_graph_mcf(
    links: Sequence[Link],
    commodities: Sequence[Commodity],
    *,
    objective: FullObjective | str = "max_throughput",
) -> FullMcfResult:
    """Solve the exact edge-variable multicommodity-flow relaxation.

    The returned objective is an upper bound on deliverable throughput because
    it ignores routing granularity, hop limits, and queueing.  Commodity flow
    is aggregated by destination or source node, which is exact by flow
    decomposition while keeping the LP sparse on large satellite graphs.
    """

    if objective not in ("max_throughput", "max_concurrent_flow"):
        raise McfInputError(
            "objective must be 'max_throughput' or 'max_concurrent_flow'"
        )
    normalized_links = _normalize_links(links)
    demands = _normalize_full_demands(commodities)
    total_demand = float(sum(demand for _, _, demand in demands))
    if not math.isfinite(total_demand):
        raise McfInputError("total demand must be finite")
    active_demands: dict[tuple[str, str], float] = {}
    self_pair_demand = 0.0
    nodes: set[str] = set()
    for link in normalized_links:
        nodes.add(link.tail)
        nodes.add(link.head)
    for source, target, demand in demands:
        nodes.add(source)
        nodes.add(target)
        if source == target:
            self_pair_demand += demand
        elif demand > 0.0:
            active_demands[(source, target)] = (
                active_demands.get((source, target), 0.0) + demand
            )
    active_pairs = tuple(sorted(active_demands.items()))
    active_demand = float(sum(demand for _, demand in active_pairs))
    unique_targets = {target for (_, target), _ in active_pairs}
    unique_sources = {source for (source, _), _ in active_pairs}
    if len(unique_targets) <= len(unique_sources):
        aggregation_axis: Literal["destination", "source"] = "destination"
        anchors = tuple(sorted(unique_targets))
    else:
        aggregation_axis = "source"
        anchors = tuple(sorted(unique_sources))
    num_groups = len(anchors)
    usable_links = tuple(
        (index, link)
        for index, link in enumerate(normalized_links)
        if link.capacity_bps > 0.0
    )

    def zero_result(
        *,
        concurrent_flow_ratio: float | None,
        min_mlu: float | None,
        accepted: float,
        solver_message: str,
    ) -> FullMcfResult:
        link_loads, max_utilization = _full_link_loads(
            normalized_links, usable_links, [0.0] * len(usable_links)
        )
        accepted = min(max(float(accepted), 0.0), total_demand)
        unmet = max(0.0, total_demand - accepted)
        delivery = accepted / total_demand if total_demand > 0.0 else 1.0
        return FullMcfResult(
            objective=objective,
            bound_kind="full_graph_upper_bound",
            status="optimal",
            total_demand_bps=total_demand,
            accepted_bps=accepted,
            unmet_demand_bps=unmet,
            delivery_upper_bound=float(delivery),
            concurrent_flow_ratio=concurrent_flow_ratio,
            min_mlu=min_mlu,
            max_link_utilization=float(max_utilization),
            link_loads=link_loads,
            solver_message=solver_message,
            aggregation_axis=aggregation_axis,
            num_groups=num_groups,
        )

    if objective == "max_concurrent_flow":
        if not active_pairs:
            return zero_result(
                concurrent_flow_ratio=0.0,
                min_mlu=math.inf,
                accepted=self_pair_demand,
                solver_message="no positive inter-cell demand; zero concurrent flow",
            )
        adjacency: dict[str, list[str]] = defaultdict(list)
        for _, link in usable_links:
            adjacency[link.tail].append(link.head)
        reachable_cache: dict[str, set[str]] = {}

        def reachable(source: str, target: str) -> bool:
            if source == target:
                return True
            seen = reachable_cache.get(source)
            if seen is None:
                seen = {source}
                stack = [source]
                while stack:
                    node = stack.pop()
                    for head in adjacency.get(node, ()):
                        if head not in seen:
                            seen.add(head)
                            stack.append(head)
                reachable_cache[source] = seen
            return target in seen

        if any(
            not reachable(source, target)
            for (source, target), _ in active_pairs
        ):
            return zero_result(
                concurrent_flow_ratio=0.0,
                min_mlu=math.inf,
                accepted=self_pair_demand,
                solver_message=(
                    "disconnected positive-demand pair; zero concurrent flow"
                ),
            )

    if not active_pairs:
        return zero_result(
            concurrent_flow_ratio=None,
            min_mlu=None,
            accepted=self_pair_demand,
            solver_message="no positive inter-cell demand; zero-flow solution",
        )

    # Optimize a rate z = lambda * reference_bps instead of a dimensionless
    # lambda. Otherwise the LP mixes unit incidence entries with ~1e8 demand
    # coefficients and HiGHS may incorrectly accept z = 0 as optimal. Scale
    # by the smallest positive demand to keep every nonzero coefficient >= 1.
    # Only this one column changes units. Edge flows stay in bit/s.
    reference_bps = 1.0
    if objective == "max_concurrent_flow":
        reference_bps = min(demand for _, demand in active_pairs)
        active_pairs = tuple(
            (pair, demand / reference_bps) for pair, demand in active_pairs
        )

    node_list = tuple(sorted(nodes))
    solver_result, flow_variables, variable_count = _build_full_lp(
        axis=aggregation_axis,
        anchors=anchors,
        active_pairs=active_pairs,
        nodes=node_list,
        usable_links=usable_links,
        objective=objective,
    )
    solution = np.asarray(solver_result.x, dtype=np.float64)
    maximum_abs = max(
        (abs(float(value)) for value in solution), default=0.0
    )
    tolerance = 1.0e-8 * max(1.0, maximum_abs)
    if bool((solution < -tolerance).any()):
        raise McfSolverError(
            f"HiGHS full-graph {objective} returned a negative variable"
        )
    solution = np.where(solution < 0.0, 0.0, solution)
    group_count = len(anchors)
    edge_count = len(usable_links)
    if flow_variables > 0:
        flows = solution[:flow_variables].reshape(
            group_count, edge_count
        )
        raw_edge_loads = flows.sum(axis=0)
    else:
        raw_edge_loads = np.zeros(0, dtype=np.float64)

    if objective == "max_throughput":
        y_values = solution[flow_variables:]
        demands_vector = np.asarray(
            [demand for _, demand in active_pairs], dtype=np.float64
        )
        y_values = np.minimum(y_values, demands_vector)
        accepted = float(np.sum(y_values)) + self_pair_demand
        accepted = min(max(accepted, 0.0), total_demand)
        unmet = max(0.0, total_demand - accepted)
        delivery = accepted / total_demand if total_demand > 0.0 else 1.0
        link_loads, max_utilization = _full_link_loads(
            normalized_links, usable_links, raw_edge_loads
        )
        return FullMcfResult(
            objective=objective,
            bound_kind="full_graph_upper_bound",
            status="optimal",
            total_demand_bps=total_demand,
            accepted_bps=float(accepted),
            unmet_demand_bps=float(unmet),
            delivery_upper_bound=float(delivery),
            concurrent_flow_ratio=None,
            min_mlu=None,
            max_link_utilization=float(max_utilization),
            link_loads=link_loads,
            solver_message=str(solver_result.message),
            aggregation_axis=aggregation_axis,
            num_groups=num_groups,
        )

    lambda_star = float(solution[variable_count - 1]) / reference_bps
    # Disconnected pairs were handled above. A finite set of reachable
    # positive demands always admits some strictly positive common fraction.
    if not math.isfinite(lambda_star) or lambda_star <= 0.0:
        raise McfSolverError("invalid concurrent flow ratio for reachable demands")
    min_mlu = 1.0 / lambda_star
    accepted = (
        min(1.0, lambda_star) * active_demand + self_pair_demand
    )
    accepted = min(max(accepted, 0.0), total_demand)
    unmet = max(0.0, total_demand - accepted)
    delivery = accepted / total_demand if total_demand > 0.0 else 1.0
    scale = 1.0 / lambda_star if lambda_star > 1.0 else 1.0
    edge_loads = raw_edge_loads * scale
    link_loads, max_utilization = _full_link_loads(
        normalized_links, usable_links, edge_loads
    )
    return FullMcfResult(
        objective=objective,
        bound_kind="full_graph_upper_bound",
        status="optimal",
        total_demand_bps=total_demand,
        accepted_bps=float(accepted),
        unmet_demand_bps=float(unmet),
        delivery_upper_bound=float(delivery),
        concurrent_flow_ratio=float(lambda_star),
        min_mlu=float(min_mlu),
        max_link_utilization=float(max_utilization),
        link_loads=link_loads,
        solver_message=str(solver_result.message),
        aggregation_axis=aggregation_axis,
        num_groups=num_groups,
    )


def calibrate_load_mbps(
    links: Sequence[Link],
    commodities: Sequence[Commodity],
    *,
    ratios: Sequence[float] = (0.40, 0.85, 1.15, 1.50),
    k: int = MAX_CANDIDATE_PATHS,
    demand_mode: Literal["max_throughput", "fixed_mix"] = "max_throughput",
) -> dict[str, Any]:
    """Calibrate offered load for a frozen graph and a declared demand model.

    In fixed_mix mode each positive OD demand is scaled by the same factor.
    The minimum MLU for the supplied load determines that factor at unit
    capacity. The max_throughput mode may serve different fractions by OD.
    """

    if demand_mode not in ("max_throughput", "fixed_mix"):
        raise McfInputError("demand_mode must be 'max_throughput' or 'fixed_mix'")
    normalized_ratios = tuple(_finite_nonnegative(value, f"ratios[{index}]")
                               for index, value in enumerate(ratios))
    if not normalized_ratios or any(value <= 0.0 for value in normalized_ratios):
        raise McfInputError("calibration ratios must be a nonempty positive sequence")
    objective = "min_mlu" if demand_mode == "fixed_mix" else "max_throughput"
    result = solve_snapshot(links, commodities, objective=objective, k=k)
    if result.status != "optimal":
        raise McfSolverError(f"{demand_mode} calibration did not return optimal: {result.status}")
    capacity_bps = result.accepted_bps
    if demand_mode == "fixed_mix":
        if not math.isfinite(result.max_link_utilization) or result.max_link_utilization <= 0.0:
            raise McfSolverError("fixed-mix calibration requires a positive finite demand and MLU")
        capacity_bps /= result.max_link_utilization
    if not math.isfinite(capacity_bps) or capacity_bps <= 0.0:
        raise McfSolverError(f"calibration snapshot has zero {demand_mode} capacity")
    return {
        "demand_mode": demand_mode,
        "capacity_bps": capacity_bps,
        "capacity_mbps": capacity_bps / 1_000_000.0,
        "ratios": normalized_ratios,
        "load_mbps": {
            float(ratio): float(ratio) * capacity_bps / 1_000_000.0
            for ratio in normalized_ratios
        },
        "solver": result,
    }


__all__ = [
    "calibrate_load_mbps",
    "Commodity",
    "FullMcfResult",
    "Link",
    "LinkLoad",
    "MAX_CANDIDATE_PATHS",
    "McfInfeasibleError",
    "McfInputError",
    "McfResult",
    "McfSolverError",
    "PathAllocation",
    "solve_mcf_snapshot",
    "solve_full_graph_mcf",
    "solve_snapshot",
]
