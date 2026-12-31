"""Self-contained distance, ranking, topology-round and source-credit goldens.

These exercise the Python stream domain. No physical packet adapter is involved.
"""

import math

import pytest

from leo_fast import skylink_contextual as sky
from leo_fast.skylink_contextual import (
    ContextualUCB,
    Link,
    Reward,
    Stream,
    TileStats,
    allocate,
    distance_bins_twice,
    distance_m,
    gsl_capacity,
    isl_capacity,
    source_reward,
    upstream_stream_reference,
)


@pytest.mark.parametrize(
    "distance, expected",
    [
        (0, (0, -1)),
        (499999, (0, -1)),
        (500000, (0, 1)),
        (999999, (0, 1)),
        (1000000, (2, 1)),
        (1499999, (2, 1)),
        (1500000, (2, 3)),
        (2000000, (4, 3)),
    ],
)
def test_full_context_and_compressed_bins(distance, expected):
    assert distance_bins_twice(distance) == expected
    first, second = ContextualUCB(2).rank(0, [(1, distance)])[0].tiles
    assert first.context == (expected[0] / 2, 0, 0, 0, 0, 0, 0, 0)
    assert second.context == (expected[1] / 2, -0.5, -0.5, -0.5, 0, 0, -0.5, -0.5)


@pytest.mark.parametrize(
    "boundary, below, above",
    [
        # At 500 km even the preceding float rounds up when the offset is added.
        (500000, (0, 1), (0, 1)),
        (1000000, (0, 1), (2, 1)),
        (1500000, (2, 1), (2, 3)),
        (2000000, (2, 3), (4, 3)),
    ],
)
def test_float_neighbors(boundary, below, above):
    assert distance_bins_twice(math.nextafter(boundary, 0)) == below
    assert distance_bins_twice(math.nextafter(boundary, math.inf)) == above


def test_stable_isl_then_assigned_gsl_and_identity():
    ucb = ContextualUCB(4)
    assert ucb.rank(0, []) == ()
    ucb.learn((), 10)
    ranking = ucb.rank(0, [(3, 10), (1, 10)], [(5, 10), (4, 10)])
    assert [r.target for r in ranking] == [3, 1, 5, 4]
    assert all(r.score == -math.inf for r in ranking)
    ucb.learn(ranking, 0)
    ucb.learn(ranking, -1)
    assert all(s.count == 0 for s in ucb.stats.values())
    ucb.learn(ranking, 4)
    assert ucb.rank(2, [(3, 10)])[0].score == -math.inf
    assert ucb.rank(0, [(2, 10)])[0].score == -math.inf
    assert ucb.rank(0, [(3, 10)])[0].score == 4
    ucb.learn(ucb.rank(0, [(1, 10)]), 4)
    tied = ucb.rank(0, [(3, 10), (1, 10)])
    assert [r.target for r in tied] == [3, 1]
    assert tied[0].score == tied[1].score == 4 - math.sqrt(2 * math.log(2))


def test_current_context_denominators_no_decay_or_exploration_cap():
    ucb = ContextualUCB(4)
    a, b = ucb.rank(0, [(1, 600000), (2, 10)])
    ucb.learn([a], 8)
    ucb.learn([b], 2)
    # Only the first grid overlaps at 100 km. Only the second overlaps at 1100 km.
    for distance in (100000, 1100000):
        assert ucb.rank(0, [(1, distance)])[0].score == -math.inf
    ucb.learn(ucb.rank(0, [(1, 100000)]), 4)
    frozen = dict(ucb.stats)
    other = ucb.rank(0, [(3, 10)])
    for _ in range(10):
        ucb.learn(other, 100)
    assert frozen.items() <= ucb.stats.items()
    second, first = ucb.rank(0, [(1, 600000), (2, 10)])
    assert (second.target, first.target) == (2, 1)
    assert first.score == ((6 - math.sqrt(math.log(3))) + (8 - math.sqrt(2 * math.log(2)))) / 2
    assert second.score == ((2 - math.sqrt(2 * math.log(3))) + (2 - math.sqrt(2 * math.log(2)))) / 2


def test_decision_time_credit_and_counter_saturation():
    ucb = ContextualUCB(2)
    original = ucb.rank(0, [(1, 0)])
    later = ucb.rank(0, [(1, 2000000)])
    cap = 10**10
    for key in original[0].tiles:
        ucb.stats[key] = TileStats(10, cap)
    mean = 10
    for count in (cap, cap + 1):
        ucb.learn(original, 200)
        updated = (count * mean + 200) / (count + 1)
        assert updated > mean
        assert all(ucb.stats[k] == TileStats(updated, cap + 1) for k in original[0].tiles)
        mean = updated
    assert all(ucb.stats[k] == TileStats() for k in later[0].tiles)


def test_multi_egress_and_primary_only_learning():
    ucb = ContextualUCB(1)
    ranking = ucb.rank(0, [], [(2, 1000), (1, 2000)])
    links = [Link(2, 100, 50), Link(1, 200, 200)]
    result = upstream_stream_reference(
        [100],
        [links],
        [(0, 0, 0), (2000, 0, 0), (1000, 0, 0)],
        [5e10, 5e10],
    )
    assert list(result.outgoing[0]) == [2, 1]
    assert result.outgoing[2]["core"] == (Stream((0, 2, "core"), 45),)
    assert result.outgoing[1]["core"][0].rate == pytest.approx(55, rel=0, abs=1e-12)
    expected = (45 * (1000 / 299792.458) + 55 * (2000 / 299792.458)) / 100
    cost = result.rewards[0].cost
    assert abs(cost - expected) < 1e-12
    ucb.learn(ranking, cost)
    assert all(ucb.stats[k] == TileStats(cost, 1) for k in ranking[0].tiles)
    assert all(ucb.stats[k] == TileStats() for k in ranking[1].tiles)


@pytest.mark.parametrize(
    "mode, residual, missing",
    [
        ("upstream_stream_reference", [6, 4], 40),
        ("conserving", [30, 20], 0),
    ],
)
def test_throughput_limited_split(mode, residual, missing):
    streams = [Stream((0, 2), 60), Stream((1, 2), 40)]
    result = allocate(streams, [Link(3, 50, 100)], mode=mode)
    assert result.sent[3] == (Stream((0, 2, 3), 30), Stream((1, 2, 3), 20))
    assert [s.rate for s in result.remaining] == pytest.approx(residual, rel=0, abs=1e-12)
    assert abs(result.discrepancy - missing) < 1e-12


def test_loop_exclusion_break_and_corrected_continue():
    blocked = Stream((1, 2), 20)
    free = Stream((0, 2), 40)
    links = [Link(1, 100, 100), Link(3, 100, 100)]
    result = allocate([blocked, free], links)
    assert result.sent == {1: (Stream((0, 2, 1), 40),), 3: (Stream((1, 2, 3), 20),)}
    assert result.remaining == ()
    assert allocate([blocked], links).sent == {}
    assert allocate([blocked], links, mode="conserving").sent == {3: (Stream((1, 2, 3), 20),)}


def test_zero_capacity_and_unallocated_traffic():
    stream = Stream((0,), 40)
    result = allocate([stream], [Link(1, 100, 0)])
    assert result.sent[1] == (Stream((0, 1), 0),)
    assert result.remaining == (stream,)
    assert allocate([stream], [Link(1, 0, 100)]).discrepancy == 40
    assert allocate([stream], [Link(1, 0, 100)], mode="conserving").remaining == (stream,)
    assert allocate([], []).sent == {}


def test_requeue_replaces_sender_and_core_splits_shared_link():
    # Node 0 sends once, then receives 60 from node 1. The core must see 100, not 140.
    result = upstream_stream_reference(
        [40, 60],
        [[Link(2, 200, 200)], [Link(0, 200, 200)]],
        [(0, 0, 0), (1, 0, 0), (2, 0, 0)],
        [50],
    )
    assert result.visits == [0, 1, 2, 0, 2]
    assert result.kill_counter == 4
    assert result.outgoing[2]["core"] == (
        Stream((0, 2, "core"), 20),
        Stream((1, 0, 2, "core"), 30),
    )
    assert result.buffers == [0, 0, 8e9]
    assert result.rewards == [Reward(1, 200, 200)] * 2


def test_cycle_no_repeated_nodes_or_secondary_after_break():
    result = upstream_stream_reference(
        [10, 0],
        [[Link(1, 100, 100)], [Link(0, 100, 100), Link(2, 100, 100)]],
        [(0, 0, 0)] * 3,
        [5e10],
    )
    assert result.outgoing == [{1: (Stream((0, 1), 10),)}, {}, {}]
    assert result.rewards == [Reward(1, 0, 200), Reward(0, 0, 0)]


@pytest.mark.parametrize("rate, visits", [(0, [0]), (0.99, [0]), (1, [0, 1])])
def test_requeue_threshold_and_zero_generation(rate, visits):
    result = upstream_stream_reference([rate], [[Link(1, 10, 10)]], [(0, 0, 0)] * 2, [5e10])
    assert result.visits == visits
    if not rate:
        assert result.outgoing == [{}, {}]
        assert result.rewards == [Reward(0, 0, 0)]
    elif rate < 1:
        assert result.outgoing[1] == {}
        assert result.rewards == [Reward(1, 0, 200)]
    else:
        assert result.outgoing[1]["core"] == (Stream((0, 1, "core"), 1),)


def test_kill_guard_checked_strictly_between_dequeues(monkeypatch):
    assert sky._KILL_LIMIT == 100000
    monkeypatch.setattr(sky, "_KILL_LIMIT", 1)
    result = upstream_stream_reference(
        [10, 10],
        [[Link(1, 100, 100)], [Link(2, 100, 100)]],
        [(0, 0, 0)] * 3,
        [100],
    )
    assert result.visits == [0, 1]
    assert result.kill_counter == 3 and result.terminated_by_guard
    assert result.outgoing[2] == {}


@pytest.mark.parametrize(
    "generated, deliveries, expected",
    [
        (0, [], (0, 0, 0)),
        (100, [(100, 20)], (0, 20, 20)),
        (100, [(50, 20)], (0.5, 10, 105)),
        (100, [], (1, 0, 200)),
        (100, [(100, 200)], (1, 200, 200)),
        (100, [(100, 250)], (1, 200, 200)),
        (100, [(30, 10), (20, 50)], (0.5, 13, 106.5)),
    ],
)
def test_generated_normalized_reward(generated, deliveries, expected):
    assert source_reward(generated, deliveries) == expected


def test_buffer_thresholds_and_stream_delay_excludes_gs_delay():
    assert distance_m((1, 2, 3), (4, 6, 15)) == 13
    positions = [(0, 0, 0), (299792.458, 0, 0)]
    for sample, core, buffers, delay in [
        (2e9, 5e10, [0, 0], 1),
        (1e9, 5e10, [4e8, 0], 1.4),
        (1e9, 1e9, [4e8, 8e9], 9.4),
    ]:
        result = upstream_stream_reference([1e9], [[Link(1, 2e9, 2e9, sample)]], positions, [core])
        assert result.buffers == buffers
        assert result.rewards[0] == (0, delay, delay)


def test_physical_goldens_from_pinned_satellite():
    row = [1 + i / 100 for i in range(700)]
    assert abs(isl_capacity(1e6) - 6069633300.761546) < 1e-6
    assert abs(gsl_capacity((45, 50), (30, 10), row, (1.03, 0.99)) - 6231977249.581624) < 1e-6
    assert isl_capacity(1e6, failed=True) == 1
    assert gsl_capacity((45, 50), (30, 10), row, (1.03, 0.99), failed=True) == 1


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf, -math.inf, True])
def test_invalid_numeric_inputs(bad):
    for operation in (
        lambda: distance_bins_twice(bad),
        lambda: Link(1, bad, 10),
        lambda: Link(1, 10, bad),
        lambda: allocate([Stream((0,), bad)], []),
        lambda: source_reward(bad, []),
        lambda: source_reward(1, [(1, bad)]),
        lambda: source_reward(1, [(bad, 1)]),
    ):
        with pytest.raises(ValueError):
            operation()


@pytest.mark.parametrize(
    "operation",
    [
        lambda: ContextualUCB(2).rank(0, [(2, 0)]),
        lambda: ContextualUCB(2).rank(0, [], [(1, 0)]),
        lambda: ContextualUCB(2).rank(0, [(1, 0), (1, 0)]),
        lambda: ContextualUCB(2).rank(0, [(0, 0)]),
        lambda: ContextualUCB(2).rank(2, []),
        lambda: allocate([], [], mode="unknown"),
        lambda: allocate([Stream((0, 1, 0), 1)], []),
        lambda: allocate([], [Link(1, 0, 0)] * 2),
        lambda: upstream_stream_reference([1], [[]], [], []),
        lambda: upstream_stream_reference([1], [[Link(1, 10, 10)]], [(0, 0, 0)], []),
        lambda: source_reward(1, [(2, 1)]),
        lambda: ContextualUCB(1).learn((), math.nan),
        lambda: ContextualUCB(1).learn((), math.inf),
        lambda: isl_capacity(0),
        lambda: gsl_capacity((1, 2), (2, 3), [1] * 700, (math.nan, 1)),
        lambda: gsl_capacity((1, 2), (1, 2), [], (1, 1)),
    ],
)
def test_invalid_topology_or_inputs(operation):
    with pytest.raises(ValueError):
        operation()


def test_below_threshold_replacement_can_leave_stale_downstream_credit():
    result = upstream_stream_reference(
        [1.5, 0, 20],
        [
            [Link(1, 100, 4), Link(3, 100, 100)],
            [Link(2, 100, 100)],
            [Link(0, 100, 100), Link(3, 100, 100)],
        ],
        [(i * 1000, 0, 0) for i in range(4)],
        [100],
    )
    # After 2 sends to 0, the revised 1->2 stream is too small to requeue 2.
    assert result.outgoing[1][2][0].rate < 1
    assert result.outgoing[2][3][0].rate == 1.5
    assert result.rewards[0].drop_rate == -0.8325581395348838
    assert abs(result.rewards[0].cost - (-166.47802196481416)) < 1e-12
