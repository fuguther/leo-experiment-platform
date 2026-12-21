from __future__ import annotations

import random
from collections.abc import Iterable, Mapping

import pytest

from leo_fast.caerus_backup import (
    BackupTable,
    WeightedGraph,
    compute_primary_next_hops,
    precompute_local_backups,
    precompute_node_backups,
    simulate_forwarding,
)


def _grid_graph(rows: int, cols: int, *, weight: float = 1.0) -> WeightedGraph:
    edges: list[tuple[int, int, float]] = []
    for row in range(rows):
        for col in range(cols):
            node = row * cols + col
            if col + 1 < cols:
                edges.append((node, node + 1, weight))
            if row + 1 < rows:
                edges.append((node, node + cols, weight))
    return WeightedGraph(rows * cols, edges)


def _assert_continuous(
    graph: WeightedGraph,
    path: tuple[int, ...],
    *,
    forbidden_edges: set[tuple[int, int]] = set(),
    forbidden_nodes: set[int] = set(),
) -> None:
    for node in path:
        assert node in range(graph.num_nodes)
        assert node not in forbidden_nodes
    for u, v in zip(path, path[1:]):
        assert graph.has_edge(u, v)
        assert (u, v) not in forbidden_edges


def _primary_uses_edge(
    primary: Mapping[int, int | None],
    src: int,
    dst: int,
    edge: tuple[int, int],
) -> bool:
    current = src
    visited: set[int] = set()
    while current != dst and current not in visited:
        visited.add(current)
        next_hop = primary.get(current)
        if next_hop is None:
            return False
        if (current, next_hop) == edge:
            return True
        current = next_hop
    return False


def _bfs_reachable(
    graph: WeightedGraph,
    start: int,
    target: int,
    *,
    forbidden_nodes: set[int] = set(),
    forbidden_edges: set[tuple[int, int]] = set(),
) -> bool:
    if start in forbidden_nodes or target in forbidden_nodes:
        return False
    stack = [start]
    seen = {start}
    while stack:
        node = stack.pop()
        if node == target:
            return True
        for neighbor, _ in graph.out_edges(node):
            if neighbor in forbidden_nodes or (node, neighbor) in forbidden_edges:
                continue
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    return False


def test_grid_exhaustive_single_edge_failures() -> None:
    graph = _grid_graph(3, 4)
    n = graph.num_nodes
    undirected_edges = sorted(
        {
            (min(u, v), max(u, v))
            for u in range(n)
            for v, _ in graph.out_edges(u)
        }
    )
    assert len(undirected_edges) == 17

    simulations = 0
    for dst in range(n):
        primary = compute_primary_next_hops(graph, dst)
        backups = precompute_local_backups(graph, dst)
        assert isinstance(backups, BackupTable)
        for (u, v), entry in backups.entries.items():
            assert entry.detection_node == u
            assert entry.failed_next_hop == v
            assert v == primary[u]
            assert entry.available
            assert entry.status != "NO_BACKUP"
            assert entry.path[0] == u
            assert len(entry.path) == len(set(entry.path))
            assert entry.path[-1] == entry.merge_node
            _assert_continuous(
                graph,
                entry.path,
                forbidden_edges={(u, v), (v, u)},
            )

        for src in range(n):
            for a, b in undirected_edges:
                result = simulate_forwarding(
                    graph,
                    primary,
                    backups,
                    src,
                    dst,
                    failed_edges={(a, b)},
                )
                simulations += 1
                assert result.status != "LOOP_DETECTED"
                assert result.delivered
                assert result.status == "delivered"
                assert result.path[0] == src
                assert result.path[-1] == dst
                _assert_continuous(
                    graph,
                    result.path,
                    forbidden_edges={(a, b), (b, a)},
                )
                if src != dst:
                    assert result.stretch is not None
                    assert result.stretch >= 1.0
    assert simulations == n * n * len(undirected_edges)


def test_grid_upstream_revisit_is_not_a_loop() -> None:
    graph = _grid_graph(3, 4)
    dst = 4
    src = 1
    primary = compute_primary_next_hops(graph, dst)
    assert primary[1] == 0
    assert primary[0] == 4

    backups = precompute_local_backups(graph, dst)
    entry = backups[(0, 4)]
    assert entry.available
    assert entry.path == (0, 1, 5, 4)

    result = simulate_forwarding(
        graph,
        primary,
        backups,
        src,
        dst,
        failed_edges={(0, 4)},
    )
    assert result.delivered
    assert result.path == (1, 0, 1, 5, 4)
    assert result.revisited_nodes == (1,)
    assert result.stretch == pytest.approx(2.0)


def test_bridge_and_cut_node_have_explicit_no_backup() -> None:
    # Two triangles connected by the unique bridge (2, 3).
    graph = WeightedGraph(
        6,
        [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (0, 2, 1.0),
            (2, 3, 1.0),
            (3, 4, 1.0),
            (4, 5, 1.0),
            (3, 5, 1.0),
        ],
    )
    dst = 5
    primary = compute_primary_next_hops(graph, dst)
    assert primary[2] == 3

    backups = precompute_local_backups(graph, dst)
    entry = backups[(2, 3)]
    assert entry.status == "NO_BACKUP"
    assert not entry.available
    assert entry.path == ()

    result = simulate_forwarding(
        graph,
        primary,
        backups,
        0,
        dst,
        failed_edges={(2, 3)},
    )
    assert result.status == "NO_BACKUP"
    assert result.path == (0, 2)

    node_backups = precompute_node_backups(graph, dst)
    node_entry = node_backups[(2, 3)]
    assert node_entry.status == "NO_BACKUP"
    assert not node_entry.available
    node_result = simulate_forwarding(
        graph,
        primary,
        node_backups,
        0,
        dst,
        failed_nodes={3},
    )
    assert node_result.status == "NO_BACKUP"
    assert node_result.path == (0, 2)


def test_directed_dead_end_is_local_no_backup() -> None:
    # s -> u -> d is primary, s -> d is an expensive direct edge.
    # Failure of u -> d leaves u with no alternate outgoing edge.
    graph = WeightedGraph(
        3,
        [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 3.0)],
        directed=True,
    )
    dst = 2
    primary = compute_primary_next_hops(graph, dst)
    assert primary == {0: 1, 1: 2, 2: None}

    backups = precompute_local_backups(graph, dst)
    entry = backups[(1, 2)]
    assert entry.status == "NO_BACKUP"
    assert not entry.available

    result = simulate_forwarding(
        graph,
        primary,
        backups,
        0,
        dst,
        failed_edges={(1, 2)},
    )
    assert result.status == "NO_BACKUP"
    assert result.path == (0, 1)
    assert result.status != "LOOP_DETECTED"


def test_node_failure_backup_avoids_failed_node_and_unreachable_fails() -> None:
    # Primary: 0 -> 1 -> 2 -> 3.  Alternate around failed node 2: 1 -> 4 -> 3.
    graph = WeightedGraph(
        5,
        [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
            (1, 4, 1.0),
            (4, 3, 2.0),
        ],
    )
    dst = 3
    primary = compute_primary_next_hops(graph, dst)
    assert primary[0] == 1
    assert primary[1] == 2
    assert primary[2] == 3

    node_backups = precompute_node_backups(graph, dst)
    entry = node_backups[(1, 2)]
    assert entry.available
    assert entry.path == (1, 4, 3)
    assert entry.path[0] == 1
    assert len(entry.path) == len(set(entry.path))
    assert 2 not in entry.path
    _assert_continuous(graph, entry.path, forbidden_nodes={2})
    # Primary next hop equals dst is excluded from node-failure protection.
    assert (2, 3) not in node_backups.entries

    result = simulate_forwarding(
        graph,
        primary,
        node_backups,
        0,
        dst,
        failed_nodes={2},
    )
    assert result.delivered
    assert result.path == (0, 1, 4, 3)
    assert 2 not in result.path
    assert result.revisited_nodes == ()
    assert result.status != "LOOP_DETECTED"

    # Line graph: removing the next-hop node disconnects u from dst.
    line = WeightedGraph(4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)])
    line_dst = 3
    line_primary = compute_primary_next_hops(line, line_dst)
    line_backups = precompute_node_backups(line, line_dst)
    line_entry = line_backups[(1, 2)]
    assert line_entry.status == "NO_BACKUP"
    assert not line_entry.available
    line_result = simulate_forwarding(
        line,
        line_primary,
        line_backups,
        0,
        line_dst,
        failed_nodes={2},
    )
    assert line_result.status == "NO_BACKUP"
    assert line_result.status != "LOOP_DETECTED"


def _irregular_graph() -> WeightedGraph:
    rows, cols = 4, 5
    rng = random.Random(10)
    raw_edges: list[tuple[int, int]] = []
    for row in range(rows):
        for col in range(cols):
            node = row * cols + col
            if col + 1 < cols:
                raw_edges.append((node, node + 1))
            if row + 1 < rows:
                raw_edges.append((node, node + cols))
    kept = [edge for edge in raw_edges if rng.random() > 0.35]
    weighted = [
        (u, v, float(rng.choice([1, 2, 3, 4]))) for u, v in kept
    ]
    return WeightedGraph(rows * cols, weighted)


def test_irregular_holed_graph_matches_exhaustive_bfs() -> None:
    graph = _irregular_graph()
    n = graph.num_nodes
    degrees = [len(graph.neighbors(node)) for node in range(n)]
    assert min(degrees) == 1
    assert max(degrees) == 4
    assert set(degrees) == {1, 2, 3, 4}

    solvable_entries = 0
    unsolvable_entries = 0
    simulations = 0
    for dst in range(n):
        primary = compute_primary_next_hops(graph, dst)
        backups = precompute_local_backups(graph, dst)
        for u in range(n):
            v = primary[u]
            if v is None:
                continue
            forbidden_edges = {(u, v), (v, u)}
            reachable = _bfs_reachable(
                graph,
                u,
                dst,
                forbidden_edges=forbidden_edges,
            )
            entry = backups[(u, v)]
            if reachable:
                solvable_entries += 1
                assert entry.available
                assert entry.path[0] == u
                assert len(entry.path) == len(set(entry.path))
                _assert_continuous(
                    graph,
                    entry.path,
                    forbidden_edges=forbidden_edges,
                )
            else:
                unsolvable_entries += 1
                assert entry.status == "NO_BACKUP"
                assert not entry.available
                assert entry.path == ()

            for src in range(n):
                uses_failed_edge = _primary_uses_edge(
                    primary, src, dst, (u, v)
                )
                result = simulate_forwarding(
                    graph,
                    primary,
                    backups,
                    src,
                    dst,
                    failed_edges={(u, v)},
                )
                simulations += 1
                assert result.status != "LOOP_DETECTED"
                if uses_failed_edge and not reachable:
                    assert result.status == "NO_BACKUP"
                else:
                    assert result.delivered
                    assert result.path[0] == src
                    assert result.path[-1] == dst
                    _assert_continuous(
                        graph,
                        result.path,
                        forbidden_edges=forbidden_edges,
                    )
    assert solvable_entries > 0
    assert unsolvable_entries > 0
    assert simulations > 0


def test_double_failure_breaks_backup_and_unidirectional_flag() -> None:
    graph = _grid_graph(3, 4)
    dst = 4
    primary = compute_primary_next_hops(graph, dst)
    backups = precompute_local_backups(graph, dst)

    # First failure (0, 4) selects backup 0 -> 1 -> 5 -> 4; the concurrent
    # failure (1, 5) breaks that explicit backup segment.
    result = simulate_forwarding(
        graph,
        primary,
        backups,
        1,
        dst,
        failed_edges={(0, 4), (1, 5)},
    )
    assert result.status == "BACKUP_FAILED"
    assert result.path == (1, 0, 1)
    assert result.status != "LOOP_DETECTED"

    # Precomputing with only the directed failure removed still produces
    # valid simple backups for the primary edge.
    unidirectional = precompute_local_backups(
        graph,
        dst,
        bidirectional_failure=False,
    )
    for (u, v), entry in unidirectional.entries.items():
        assert entry.available
        assert entry.path[0] == u
        assert len(entry.path) == len(set(entry.path))
        _assert_continuous(graph, entry.path, forbidden_edges={(u, v)})

    uni_result = simulate_forwarding(
        graph,
        primary,
        unidirectional,
        1,
        dst,
        failed_edges={(0, 4)},
    )
    assert uni_result.delivered
    assert uni_result.path == (1, 0, 1, 5, 4)
    assert uni_result.status != "LOOP_DETECTED"

    # A directed graph with an explicit reverse edge diverges between
    # bidirectional and unidirectional failure models.
    directed = WeightedGraph(
        4,
        [
            (0, 1, 1.0),
            (1, 0, 1.0),
            (0, 2, 1.0),
            (2, 1, 1.0),
            (1, 3, 1.0),
            (0, 3, 10.0),
        ],
        directed=True,
    )
    directed_primary = compute_primary_next_hops(directed, 3)
    assert directed_primary[0] == 1
    both = precompute_local_backups(directed, 3, bidirectional_failure=True)
    one = precompute_local_backups(directed, 3, bidirectional_failure=False)
    assert both.bidirectional_failure is True
    assert one.bidirectional_failure is False
    # Under bidirectional_failure=True, failing (1, 0) also blocks (0, 1).
    both_rev_fail = simulate_forwarding(
        directed, directed_primary, both, 0, 3, failed_edges={(1, 0)}
    )
    one_rev_fail = simulate_forwarding(
        directed, directed_primary, one, 0, 3, failed_edges={(1, 0)}
    )
    assert both_rev_fail.delivered
    assert both_rev_fail.path == (0, 2, 1, 3)
    assert one_rev_fail.delivered
    assert one_rev_fail.path == (0, 1, 3)

    # Undirected 2-node graph: unidirectional failure of (1, 0) must not block (0, 1).
    two_node = WeightedGraph(2, [(0, 1, 1.0)], directed=False)
    two_primary = compute_primary_next_hops(two_node, 1)
    two_uni = precompute_local_backups(two_node, 1, bidirectional_failure=False)
    two_bi = precompute_local_backups(two_node, 1, bidirectional_failure=True)
    uni_two_res = simulate_forwarding(
        two_node, two_primary, two_uni, 0, 1, failed_edges={(1, 0)}
    )
    bi_two_res = simulate_forwarding(
        two_node, two_primary, two_bi, 0, 1, failed_edges={(1, 0)}
    )
    assert uni_two_res.delivered
    assert uni_two_res.path == (0, 1)
    assert bi_two_res.status == "NO_BACKUP"

    # Directed backup segment using the reverse of a failed edge succeeds only
    # when bidirectional_failure=False.
    reverse_detour = WeightedGraph(
        4,
        [
            (0, 1, 1.0),
            (1, 0, 1.0),
            (0, 2, 1.0),
            (2, 1, 5.0),
            (2, 3, 1.0),
            (1, 3, 10.0),
            (0, 3, 20.0),
        ],
        directed=True,
    )
    rev_primary = compute_primary_next_hops(reverse_detour, 3)
    assert rev_primary[1] == 0
    rev_bi = precompute_local_backups(reverse_detour, 3, bidirectional_failure=True)
    rev_uni = precompute_local_backups(reverse_detour, 3, bidirectional_failure=False)
    assert rev_bi[(1, 0)].path == (1, 3)
    assert rev_uni[(1, 0)].path == (1, 3)
    # Failing (0, 1) blocks (1, 0) under bidirectional_failure=True, forcing backup.
    rev_bi_sim = simulate_forwarding(
        reverse_detour, rev_primary, rev_bi, 1, 3, failed_edges={(0, 1)}
    )
    rev_uni_sim = simulate_forwarding(
        reverse_detour, rev_primary, rev_uni, 1, 3, failed_edges={(0, 1)}
    )
    assert rev_bi_sim.path == (1, 3)
    assert rev_uni_sim.path == (1, 0, 2, 3)


def test_extreme_weight_precision_no_loop_or_non_simple_backup() -> None:
    # IEEE-754 float addition collapses 1.0 + 1e17 == 1e17; exact arithmetic
    # must still produce a loop-free primary tree and simple backup paths.
    chain = WeightedGraph(3, [(0, 1, 1.0), (1, 2, 1.0e17)])
    chain_primary = compute_primary_next_hops(chain, 2)
    assert chain_primary == {0: 1, 1: 2, 2: None}
    chain_backups = precompute_local_backups(chain, 2)
    chain_result = simulate_forwarding(chain, chain_primary, chain_backups, 0, 2)
    assert chain_result.delivered
    assert chain_result.path == (0, 1, 2)

    triangle = WeightedGraph(3, [(0, 1, 1.0), (1, 2, 1.0e17), (0, 2, 1.0)])
    tri_primary = compute_primary_next_hops(triangle, 2)
    assert tri_primary == {0: 2, 1: 0, 2: None}
    for limit in (None, 4):
        tri_backups = precompute_local_backups(triangle, 2, max_detour_hops=limit)
        entry = tri_backups[(0, 2)]
        assert entry.available
        assert entry.path == (0, 1, 2)
        assert len(entry.path) == len(set(entry.path))
        sim = simulate_forwarding(
            triangle, tri_primary, tri_backups, 0, 2, failed_edges={(0, 2)}
        )
        assert sim.delivered
        assert sim.path == (0, 1, 2)

    # Unreachable destination must return NO_BACKUP with stretch=None (no TypeError).
    disconnected = WeightedGraph(2)
    disc_backups = precompute_local_backups(disconnected, 1)
    disc_res = simulate_forwarding(disconnected, disc_backups.primary, disc_backups, 0, 1)
    assert not disc_res.delivered
    assert disc_res.status == "NO_BACKUP"
    assert disc_res.stretch is None

    # Finite large edge weights whose sum overflows float64 must not raise
    # OverflowError during backup precomputation or forwarding stretch calculation.
    huge = WeightedGraph(
        3,
        [(0, 2, 1.0), (0, 1, 1.0e308), (1, 2, 1.0e308)],
        directed=True,
    )
    for cap in (None, 2):
        huge_backups = precompute_local_backups(huge, 2, max_detour_hops=cap)
        assert huge_backups[(0, 2)].available
        assert huge_backups[(0, 2)].path == (0, 1, 2)
        assert huge_backups[(0, 2)].cost == float("inf")

    huge_chain = WeightedGraph(3, [(0, 1, 1.0e308), (1, 2, 1.0e308)], directed=True)
    hc_primary = compute_primary_next_hops(huge_chain, 2)
    hc_backups = precompute_local_backups(huge_chain, 2)
    hc_res = simulate_forwarding(huge_chain, hc_primary, hc_backups, 0, 2)
    assert hc_res.delivered
    assert hc_res.path == (0, 1, 2)
    assert hc_res.stretch == pytest.approx(1.0)


def test_positive_loop_detected_and_hop_limit_outcomes() -> None:
    # Explicit cyclic primary table triggers LOOP_DETECTED.
    ring = WeightedGraph(3, [(0, 1, 1.0), (1, 0, 1.0), (1, 2, 1.0)], directed=True)
    cyclic_primary = {0: 1, 1: 0, 2: None}
    empty_backups = BackupTable(
        dst=2,
        failure_mode="edge",
        primary_next_hops=cyclic_primary,
        entries={},
    )
    loop_res = simulate_forwarding(ring, cyclic_primary, empty_backups, 0, 2, max_hops=10)
    assert not loop_res.delivered
    assert loop_res.status == "LOOP_DETECTED"
    assert loop_res.revisited_nodes == (0,)

    # Valid path exceeding max_hops triggers HOP_LIMIT.
    line = WeightedGraph(4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)])
    line_primary = compute_primary_next_hops(line, 3)
    line_backups = precompute_local_backups(line, 3)
    hop_res = simulate_forwarding(line, line_primary, line_backups, 0, 3, max_hops=2)
    assert not hop_res.delivered
    assert hop_res.status == "HOP_LIMIT"
    assert hop_res.path == (0, 1, 2)


def test_deterministic_tie_break_hop_limit_and_validation() -> None:
    # Equal-cost paths 0 -> 1 -> 5 and 0 -> 2 -> 5 and 0 -> 3 -> 5.
    graph = WeightedGraph(
        6,
        [
            (0, 1, 1.0),
            (1, 5, 1.0),
            (0, 2, 1.0),
            (2, 5, 1.0),
            (0, 3, 1.0),
            (3, 5, 1.0),
        ],
        directed=True,
    )
    dst = 5
    primary = compute_primary_next_hops(graph, dst)
    assert primary[0] == 1

    backups = precompute_local_backups(graph, dst)
    entry = backups[(0, 1)]
    assert entry.available
    assert entry.path == (0, 2, 5)

    limited = precompute_local_backups(graph, dst, max_detour_hops=1)
    assert limited[(0, 1)].status == "NO_BACKUP"
    allowed = precompute_local_backups(graph, dst, max_detour_hops=2)
    assert allowed[(0, 1)].path == (0, 2, 5)

    primary_again = compute_primary_next_hops(graph, dst)
    backups_again = precompute_local_backups(graph, dst)
    assert primary_again == primary
    assert backups_again == backups
    assert backups_again.entries == backups.entries

    result_a = simulate_forwarding(
        graph,
        primary,
        backups,
        0,
        dst,
        failed_edges={(0, 1)},
    )
    result_b = simulate_forwarding(
        graph,
        primary,
        backups,
        0,
        dst,
        failed_edges={(0, 1)},
    )
    assert result_a == result_b
    assert result_a.status == "delivered"
    assert result_a.path == (0, 2, 5)

    for bad_weight in (-1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            WeightedGraph(2, [(0, 1, bad_weight)])
    with pytest.raises(ValueError):
        WeightedGraph(2, [(0, 0, 1.0)])
    with pytest.raises(ValueError):
        WeightedGraph(2, [(0, 2, 1.0)])

    from_adjacency = WeightedGraph.from_adjacency(
        3,
        {0: [(1, 1.0)], 1: [(2, 2.0)]},
    )
    assert from_adjacency.has_edge(1, 0)
    assert from_adjacency.has_edge(2, 1)
    inferred = WeightedGraph.from_adjacency({0: {1: 1.0}, 1: {2: 2.0}}, directed=True)
    assert inferred.num_nodes == 3
    assert inferred.has_edge(0, 1)
    assert not inferred.has_edge(1, 0)

    from leo_fast.ephemeris import TopologyData

    topology = TopologyData(
        satellites=4,
        edges=((0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.0)),
        max_degree=4,
        max_range_km=100.0,
    )
    topology_graph = WeightedGraph.from_topology_data(topology)
    assert topology_graph.num_nodes == 4
    topology_primary = compute_primary_next_hops(topology_graph, 3)
    assert topology_primary == {0: 1, 1: 2, 2: 3, 3: None}
    topology_backups = precompute_local_backups(topology_graph, 3)
    assert topology_backups[(1, 2)].status == "NO_BACKUP"
    topology_result = simulate_forwarding(
        topology_graph,
        topology_primary,
        topology_backups,
        0,
        3,
        failed_edges={(1, 2)},
    )
    assert topology_result.status == "NO_BACKUP"
    assert topology_result.status != "LOOP_DETECTED"
