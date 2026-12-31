"""Direct 19_skylink@4ad8d69 differential gate. Only the live test needs a checkout."""

import json
import math
from collections import Counter

import pytest

from leo_fast import skylink_reference as oracle
from leo_fast.skylink_contextual import (
    ContextualUCB,
    Link,
    TileKey,
    TileStats,
    distance_m,
    gsl_capacity,
    isl_capacity,
    upstream_stream_reference,
)


@pytest.mark.parametrize("flag", ["REQUIRE_UPSTREAM_PARITY", "SKYLINK_ORACLE_PYTHON"])
def test_missing_checkout_is_fatal_in_strict_mode(monkeypatch, tmp_path, flag):
    monkeypatch.delenv("REQUIRE_UPSTREAM_PARITY", raising=False)
    monkeypatch.delenv("SKYLINK_ORACLE_PYTHON", raising=False)
    monkeypatch.setenv("SKYLINK_UPSTREAM_ROOT", str(tmp_path / "absent"))
    assert not oracle.parity_required()
    monkeypatch.setenv(flag, "1" if flag == "REQUIRE_UPSTREAM_PARITY" else "python")
    assert oracle.parity_required()
    with pytest.raises(FileNotFoundError):
        oracle.run_upstream([], [])


def _tape(generated, links, core, positions=None):
    if positions is None:
        positions = [(i * 400000, i * i * 100000, i * 3) for i in range(len(generated) + len(core))]
    return {"generated": generated, "links": links, "core": core, "positions": positions}


def _scenarios():
    # All boundary neighbors, including the offset-addition rounding at 500 km.
    distances = [0, 499999, 999999, 1499999]
    for d in (500000, 1000000, 1500000, 2000000):
        distances.extend((math.nextafter(d, 0), d, math.nextafter(d, math.inf)))
    yield [_tape([10], [[(1, 100, 100)]], [5e10], [(0, 0, 0), (d, 0, 0)]) for d in distances]

    # Two updates straddling the inclusive counter cap. Use complete upstream keys.
    cap = _tape([10], [[(1, 100, 100)]], [100], [(0, 0, 0), (1000, 0, 0)])
    yield [
        {
            **cap,
            "initial_tiles": [
                (0, 1, (0, 0, 0, 0, 0, 0, 0, 0), 10, 10**10),
                (0, 1, (-0.5, -0.5, -0.5, -0.5, 0, 0, -0.5, -0.5), 10, 10**10),
            ],
        },
        cap,
    ]

    # Repeated feedback, a partially overlapping tile, and a disappearing ISL.
    changing = []
    for step in range(12):
        links = [(2, 1e9, 1.5e9), (1, 2e9, 2e9), (4, 4e9, 4e9)]
        if step in (6, 7):
            links.pop(1)
        x = 600000 if step in (4, 5, 6) else 100000
        changing.append(
            _tape(
                [3e9, 1e9, 2e9],
                [links, [(3, 5e9, 5e9)], [(3, 4e9, 4e9), (4, 5e9, 5e9)]],
                [3e9, 5e10],
                [(0, 0, 0), (0, 1e6, 3), (x, 0, 0), (0, 2e6, 0), (3e6, 0, 0)],
            )
        )
    yield changing

    # Physical vs outgoing cap, replacement on revisit, core saturation, cycle, break.
    yield [_tape([60, 40], [[(1, 100, 200)], [(2, 50, 100), (3, 100, 100)]], [100, 100])]
    yield [_tape([40, 60], [[(2, 200, 200)], [(0, 200, 200)]], [50])]
    yield [_tape([10, 0], [[(1, 100, 100)], [(0, 100, 100), (2, 100, 100)]], [100])]
    yield [_tape([8, 5], [[(1, 4, 5), (2, 20, 20)], [(0, 5, 6), (2, 20, 20)]], [100])]
    yield [_tape([rate], [[(1, 100, 100)]], [100]) for rate in (0, 0.99, 1, 100)]
    yield [_tape([10], [[(1, 0, 0)]], [100])]
    # Stale downstream copy yields a negative cost. No credit is allowed.
    yield [
        _tape(
            [1.5, 0, 20],
            [[(1, 100, 4), (3, 100, 100)], [(2, 100, 100)], [(0, 100, 100), (3, 100, 100)]],
            [100],
            [(i * 1000, 0, 0) for i in range(4)],
        )
    ]
    yield [_tape([10, 0], [[], []], [])]
    # Ground capacity scales both sources. Choose path length to include a nonzero delay.
    yield [
        _tape(
            [1e9, 1e9],
            [[(2, 2e9, 2e9)], [(2, 2e9, 2e9)]],
            [1e9],
            [(0, 0, 0), (0, 0, 0), (12 * 299792.458, 0, 0)],
        )
    ]
    for delay in (20, 200, 250):
        yield [_tape([100], [[(1, 200, 200)]], [5e10], [(0, 0, 0), (delay * 299792.458, 0, 0)])]
    # Requeued satellite consuming fresh GSL capacity samples across visits (audit P1 regression).
    yield [
        _tape(
            [100, 100],
            [
                [(1, 100, 100), (2, 100, [50, 120, 100])],
                [(0, 100, 100), (3, 100, [40, 110, 100])],
            ],
            [500, 500],
            [(0, 0, 0), (10 * 299792.458, 0, 0), (5 * 299792.458, 0, 0), (15 * 299792.458, 0, 0)],
        )
    ]


def _physical_probes():
    for sat, gs, distance, draws in [
        ((45, 50), (30, 10), 1e6, (1.03, 0.99)),
        ((45, 50), (0, 0), 1e6, (1.03, 0.99)),
        ((-15, 40), (10, 10), 3.25e6, (0.94, 1.02)),
        ((150, 25), (80, 15), 750000, (1.02, 1.01)),
    ]:
        for failures in [(False, False, False), (True, True, False), (False, False, True)]:
            yield {
                "sat": sat,
                "gs": gs,
                "distance": distance,
                "draws": draws,
                "failures": failures,
                "attenuation": [1 + i / 100 for i in range(700)],
            }


def _compare_round(ucb, tape, ref, check):
    positions = tape["positions"]
    rankings, rows = [], []
    for source, links in enumerate(tape["links"]):
        by_id = {}
        for target, outgoing, capacity in links:
            if isinstance(capacity, (list, tuple)):
                by_id[target] = Link(target, outgoing, capacity[0], physical_samples=tuple(capacity))
            else:
                by_id[target] = Link(target, outgoing, capacity)
        isls, gsls = [], []
        for target in by_id:
            candidates = isls if target < ucb.satellite_count else gsls
            candidates.append((target, distance_m(positions[source], positions[target])))
        ranking = ucb.rank(source, isls, gsls)
        rankings.append(ranking)
        rows.append([by_id[r.target] for r in ranking])

    assert [[r.target for r in ranking] for ranking in rankings] == ref["order"]
    for ranking, scores in zip(rankings, ref["scores"], strict=True):
        for r, score in zip(ranking, scores, strict=True):
            if score == "-inf":
                assert r.score == -math.inf
            else:
                check("ucb", r.score, score)

    result = upstream_stream_reference(tape["generated"], rows, positions, tape["core"])
    assert result.visits == ref["visits"]
    assert not result.terminated_by_guard
    for row, expected in zip(result.outgoing, ref["outgoing"], strict=True):
        for (target, batch), (expected_target, expected_batch) in zip(
            row.items(), expected, strict=True
        ):
            assert target == expected_target
            for stream, (path, rate) in zip(batch, expected_batch, strict=True):
                assert list(stream.path) == path
                check("rate", stream.rate, rate)
    for value, expected in zip(result.buffers, ref["buffers"], strict=True):
        check("buffer", value, expected)
    for ranking, reward, expected in zip(rankings, result.rewards, ref["rewards"], strict=True):
        for name, value, target in zip(reward._fields, reward, expected, strict=True):
            check(name, value, target)
        ucb.learn(ranking, reward.cost)

    tiles = sorted((k.source, k.target, list(k.context), s.mean, s.count) for k, s in ucb.stats.items())
    for actual, expected in zip(tiles, ref["tiles"], strict=True):
        assert actual[:3] == tuple(expected[:3])
        assert actual[4] == expected[4]
        check("tile_mean", actual[3], expected[3])


def test_live_upstream_differential():
    root = oracle.upstream_root()
    if not root.exists() and not oracle.parity_required():
        pytest.skip(f"external SkyLink checkout absent at {root}")
    scenarios = list(_scenarios())
    probes = list(_physical_probes())
    reference = oracle.run_upstream(scenarios, probes)
    errors, counts = {}, Counter()

    def check(name, value, expected):
        assert math.isfinite(value) and math.isfinite(expected)
        error = abs(float(value) - float(expected))
        assert error < 1e-6, (name, value, expected, error)
        errors[name] = max(errors.get(name, 0.0), error)
        counts[name] += 1

    for scenario, expected in zip(scenarios, reference["scenarios"], strict=True):
        ucb = ContextualUCB(len(scenario[0]["generated"]))
        for source, target, context, mean, count in scenario[0].get("initial_tiles", []):
            key = TileKey(source, target, int(-2 * context[1]), int(2 * context[0]))
            assert key.context == context
            ucb.stats[key] = TileStats(mean, count)
        for tape, ref in zip(scenario, expected, strict=True):
            _compare_round(ucb, tape, ref, check)

    for probe, (isl, gsl) in zip(probes, reference["physical"], strict=True):
        fail_isl, fail_gsl, fail_station = probe["failures"]
        check("isl_capacity", isl_capacity(probe["distance"], failed=fail_isl), isl)
        check(
            "gsl_capacity",
            gsl_capacity(
                probe["sat"],
                probe["gs"],
                probe["attenuation"],
                probe["draws"],
                failed=fail_gsl or fail_station,
            ),
            gsl,
        )
    print(
        json.dumps(
            {
                "sha": oracle.UPSTREAM_SHA,
                "scenarios": len(scenarios),
                "rounds": sum(map(len, scenarios)),
                "probes": len(probes),
                "max_abs_error": errors,
                "comparisons": counts,
            },
            sort_keys=True,
        )
    )
