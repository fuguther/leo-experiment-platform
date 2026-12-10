"""Gate V3 W3-C regressions for ephemeris and topology binding seams."""
from __future__ import annotations

import importlib.util
import itertools
import math
from datetime import datetime, timezone

import numpy as np
import pytest

import leo_fast.ephemeris as ephemeris


def _tle_pair(norad: str, raan_deg: float = 10.0) -> tuple[str, str]:
    line1 = (
        f"1 {norad:>5}U 98067A   26001.50000000  .00000000  "
        "00000-0  00000-0 0  999"
    )[:68].ljust(68, " ")
    line2 = (
        f"2 {norad:>5} {51.6400:8.4f} {raan_deg:8.4f} {5000:07d} "
        f"{20.0:8.4f} {340.0:8.4f} {15.5:11.8f}{12345:5d}"
    )[:68].ljust(68, " ")
    return (
        line1 + str(ephemeris.tle_checksum(line1 + "0")),
        line2 + str(ephemeris.tle_checksum(line2 + "0")),
    )


def test_parse_2le_3le_and_reject_bad_checksum():
    line1a, line2a = _tle_pair("00001")
    line1b, line2b = _tle_pair("00002", raan_deg=20.0)
    three_line = f"SAT-A\n{line1a}\n{line2a}\nSAT-B\n{line1b}\n{line2b}\n"
    records = ephemeris.parse_tle_text(three_line)
    assert [record.name for record in records] == ["SAT-A", "SAT-B"]
    assert [record.norad_id for record in records] == ["00001", "00002"]

    two_line = f"{line1a}\n{line2a}\n"
    assert ephemeris.parse_tle_text(two_line)[0].name == "NORAD-00001"

    bad_line1 = line1a[:-1] + str((int(line1a[-1]) + 1) % 10)
    with pytest.raises(ephemeris.EphemerisError, match="checksum mismatch"):
        ephemeris.parse_tle_text(f"{bad_line1}\n{line2a}\n")
    assert ephemeris.parse_tle_text(
        f"{bad_line1}\n{line2a}\n", validate_checksums=False
    )


def test_tle_epoch_respects_leap_year_length():
    line1, line2 = _tle_pair("00001")
    def parse(epoch):
        updated = line1[:18] + epoch + line1[32:68]
        checked = updated + str(ephemeris.tle_checksum(updated + "0"))
        return ephemeris.parse_tle_text(f"{checked}\n{line2}")[0].epoch_utc
    with pytest.raises(ephemeris.EphemerisError, match="out of range for 2026"):
        parse("26366.00000000")
    assert parse("24366.50000000") == datetime(2024, 12, 31, 12, tzinfo=timezone.utc)


def test_synthetic_multi_shell_is_deterministic_and_not_sgp4():
    shells = (
        ephemeris.SyntheticShell("low", 6, 2, 550.0, 53.0),
        ephemeris.SyntheticShell("high", 4, 2, 1200.0, 70.0, 15.0, 25.0),
    )
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    first = ephemeris.synthetic_multi_shell_ephemeris(
        shells, start_utc=start, duration_s=0.3, dt_s=0.1
    )
    second = ephemeris.synthetic_multi_shell_ephemeris(
        shells, start_utc=start, duration_s=0.3, dt_s=0.1
    )
    assert np.array_equal(first.ecef_km, second.ecef_km)
    assert first.satellite_ids == second.satellite_ids
    assert first.source == "synthetic_multi_shell"
    assert first.frame == "ECEF_GMST_APPROX"
    assert first.metadata["sgp4_used"] is False
    assert first.ecef_km.shape == (4, 10, 3)
    assert np.isfinite(first.ecef_km).all()
    assert np.all(np.linalg.norm(first.ecef_km, axis=2) > 6378.0)


@pytest.mark.parametrize(
    "shell",
    [
        ephemeris.SyntheticShell("zero", 0, 1, 550.0, 53.0),
        ephemeris.SyntheticShell("planes", 5, 2, 550.0, 53.0),
        ephemeris.SyntheticShell("alt", 2, 1, 0.0, 53.0),
        ephemeris.SyntheticShell("inc", 2, 1, 550.0, 181.0),
    ],
)
def test_synthetic_shell_boundaries_are_rejected(shell):
    with pytest.raises(ephemeris.EphemerisError):
        ephemeris.synthetic_multi_shell_ephemeris(
            (shell,),
            start_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
            duration_s=0.2,
            dt_s=0.1,
        )


def test_ephemeris_table_boundaries_are_rejected():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    nonfinite = np.ones((2, 2, 3))
    nonfinite[1, 0, 0] = np.nan
    overflow = np.full((2, 2, 3), np.finfo(np.float64).max)
    for bad in (
        np.asarray(1.0),
        np.ones(2),
        np.zeros((2, 2, 2)),
        np.ones((1, 2, 3)),
        np.ones((2, 3, 3)),
        np.zeros((2, 2, 3)),
        nonfinite,
        overflow,
    ):
        with pytest.raises(ephemeris.EphemerisError):
            ephemeris.EphemerisData(0.1, start, ("a", "b"), bad)
    with pytest.raises(ephemeris.EphemerisError):
        ephemeris.EphemerisData(0.1, start, ("a", "a"), np.ones((2, 2, 3)))
    with pytest.raises(ephemeris.EphemerisError):
        ephemeris.EphemerisData(0.1, None, ("a", "b"), np.ones((2, 2, 3)))
    with pytest.raises(ephemeris.EphemerisError):
        ephemeris.EphemerisData(0.0, start, ("a",), np.ones((2, 1, 3)))
    valid = ephemeris.EphemerisData(
        0.1, start, ("a", "b"), np.ones((2, 2, 3)).tolist()
    )
    assert valid.ecef_km.shape == (2, 2, 3)


def test_tle_synthetic_backend_is_explicit_and_labelled(tmp_path):
    line1, line2 = _tle_pair("00001")
    text = f"SAT-A\n{line1}\n{line2}\n"
    records = ephemeris.parse_tle_text(text)
    data = ephemeris.propagate_tle_synthetic(records, duration_s=0.2, dt_s=0.1)
    assert data.source == "tle_synthetic_kepler_approx"
    assert data.frame == "ECEF_GMST_APPROX"
    assert data.metadata["sgp4_used"] is False
    assert data.ecef_km.shape == (3, 1, 3)

    path = tmp_path / "one.tle"
    path.write_text(text, encoding="utf-8")
    loaded = ephemeris.load_tle_ephemeris(
        path, duration_s=0.2, dt_s=0.1, backend="synthetic_kepler"
    )
    assert np.array_equal(loaded.ecef_km, data.ecef_km)
    with pytest.raises(ephemeris.EphemerisError, match="backend must be"):
        ephemeris.load_tle_ephemeris(path, backend="implicit_fallback")


def test_sgp4_is_never_an_implicit_fallback():
    line1, line2 = _tle_pair("00001")
    records = ephemeris.parse_tle_text(f"{line1}\n{line2}\n")
    if importlib.util.find_spec("sgp4") is None:
        with pytest.raises(ephemeris.EphemerisError, match="requires the 'sgp4'"):
            ephemeris.propagate_tle(records, duration_s=0.2, dt_s=0.1)


def test_optional_real_sgp4_backend_when_installed():
    pytest.importorskip("sgp4")
    line1, line2 = _tle_pair("00001")
    records = ephemeris.parse_tle_text(f"{line1}\n{line2}\n")
    data = ephemeris.propagate_tle(records, duration_s=0.2, dt_s=0.1)
    assert data.source == "sgp4"
    assert data.frame == "ECEF_GMST"
    assert data.metadata["sgp4_gravity_model"] == "WGS72"
    assert data.ecef_km.shape == (3, 1, 3)


def _max_degree_four_edges() -> tuple[tuple[int, int, float], ...]:
    edges = [(first, second, 100.0) for first, second in itertools.combinations(range(5), 2)]
    edges.extend(((5, 6, 50.0), (6, 7, 50.0), (7, 8, 50.0)))
    return tuple(edges)


def _observed_edges(slots) -> set[tuple[int, int]]:
    observed: set[tuple[int, int]] = set()
    for satellite, row in enumerate(slots):
        for direction, peer in enumerate(row):
            if peer is None:
                continue
            assert slots[peer][(1, 0, 3, 2)[direction]] == satellite
            observed.add((min(satellite, peer), max(satellite, peer)))
    return observed


def test_max_degree_four_slot_embedding_is_deterministic_and_exact():
    edges = _max_degree_four_edges()
    first = ephemeris.TopologyData(9, edges, 4, 100.0)
    shuffled = tuple(
        (target, source, distance) for source, target, distance in reversed(edges)
    )
    second = ephemeris.TopologyData(9, shuffled, 4, 100.0)
    assert first.edges == second.edges
    slots = first.to_slot_adjacency()
    assert slots == second.to_slot_adjacency()
    assert _observed_edges(slots) == {(source, target) for source, target, _ in edges}
    assert max(sum(peer is not None for peer in row) for row in slots) == 4


def test_nearest_candidate_tie_cutoff_is_satellite_id_deterministic():
    distances = np.asarray([5.0, 1.0, 1.0, 1.0, 2.0])
    assert ephemeris._nearest_candidate_ids(
        distances, limit=3, max_range_km=10.0
    ) == (1, 2, 3)
    assert ephemeris._nearest_candidate_ids(
        distances, limit=4, max_range_km=1.5
    ) == (1, 2, 3)


@pytest.mark.parametrize(
    "edges",
    [
        ((0, 0, 1.0),),
        ((0, 3, 1.0),),
        ((0, 1, 1.0), (1, 0, 1.0)),
        ((0, 1, 11.0),),
    ],
)
def test_topology_boundaries_are_rejected(edges):
    with pytest.raises(ephemeris.EphemerisError):
        ephemeris.TopologyData(3, edges, 4, 10.0)
    with pytest.raises(ephemeris.EphemerisError):
        ephemeris.TopologyData(9, _max_degree_four_edges(), 3, 100.0)


def test_missing_native_dependency_is_reported(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    data = ephemeris.synthetic_multi_shell_ephemeris(
        (ephemeris.SyntheticShell("low", 2, 1, 550.0, 53.0),),
        start_utc=start,
        duration_s=0.2,
        dt_s=0.1,
    )
    topology = ephemeris.TopologyData(2, ((0, 1, 100.0),), 1, 100.0)

    def missing(_name):
        raise ImportError("missing _leo_core")

    monkeypatch.setattr(ephemeris.importlib, "import_module", missing)
    with pytest.raises(ephemeris.EphemerisError, match="native _leo_core"):
        data.to_native()
    with pytest.raises(ephemeris.EphemerisError, match="native _leo_core"):
        topology.to_native()


def test_native_ephemeris_and_topology_round_trip():
    core = pytest.importorskip("_leo_core")
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    data = ephemeris.synthetic_multi_shell_ephemeris(
        (ephemeris.SyntheticShell("low", 2, 1, 550.0, 53.0),),
        start_utc=start,
        duration_s=0.2,
        dt_s=0.1,
    )
    native_table = data.to_native(core)
    assert int(native_table.steps) == 3
    assert int(native_table.satellites) == 2
    assert len(native_table.ecef_km) == 6
    expected_rows = data.ecef_km.reshape(-1, 3)
    for row_index, vec in enumerate(native_table.ecef_km):
        assert (vec.x, vec.y, vec.z) == tuple(float(v) for v in expected_rows[row_index])
    bad = data.ecef_km.copy()
    bad[0, 0, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        core.EphemerisTable.from_array(0.1, bad)
    with pytest.raises(ValueError, match="shape"):
        core.EphemerisTable.from_array(0.1, np.zeros((3, 2), dtype=np.float64))

    topology = ephemeris.TopologyData(9, _max_degree_four_edges(), 4, 100.0)
    native_topology = topology.to_native(core)
    assert int(native_topology.size) == 9
    for satellite, row in enumerate(topology.to_slot_adjacency()):
        assert tuple(native_topology.neighbors(satellite)) == row


def test_mcf_candidate_public_semantics_and_ownership_seam():
    pytest.importorskip("scipy")
    import leo_fast.mcf_lp as mcf

    assert mcf.MAX_CANDIDATE_PATHS == 10
    links = (mcf.Link("ab", "a", "b", 4.0),)
    commodity = mcf.Commodity("od", "a", "b", 10.0, (("ab",),))
    min_mlu = mcf.solve_snapshot(links, (commodity,), objective="min_mlu", k=10)
    assert min_mlu.max_link_utilization == pytest.approx(2.5)
    max_throughput = mcf.solve_snapshot(
        links, (commodity,), objective="max_throughput", k=10
    )
    assert max_throughput.accepted_bps == pytest.approx(4.0)
    assert max_throughput.unmet_demand_bps == pytest.approx(6.0)
    assert max_throughput.max_link_utilization == pytest.approx(1.0)
    with pytest.raises(mcf.McfInputError, match="k must be"):
        mcf.solve_snapshot(links, (commodity,), k=11)

    diamond = (
        mcf.Link("ab", "a", "b", 10.0),
        mcf.Link("bd", "b", "d", 10.0),
        mcf.Link("ac", "a", "c", 10.0),
        mcf.Link("cd", "c", "d", 10.0),
    )
    generated = mcf._generate_candidate_paths(
        {link.link_id: link for link in diamond}, "a", "d", 2
    )
    assert len(generated) == 2
    assert len(set(generated)) == 2
    assert generated[0][0] != generated[1][0]
    for path in generated:
        assert all(len(link_id) > 0 for link_id in path)
        assert len(path) == len(set(path))
