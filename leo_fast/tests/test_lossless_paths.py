"""Check scheduling metadata and canonical bytes independently of run speed."""
import pytest
from leo_fast import experiment_runner as er, pool


@pytest.mark.parametrize("count", [0, 1, 1023, 1024, 1025, 2049])
def test_chunked_identity(count):
    rows = [dict(bits=12000, flow_id=i, src_cell=0, dst_cell=1,
                 emit_time_s=i / 1e7) for i in range(count)]
    material = dict(arrivals=rows, cells=[], outages=[], topology=None,
                    ephemeris=None, flow_classes=None)
    assert er._input_sha256(material) == er._sha256_value(material)
    assert er._arrival_count_and_bits(rows) == (count, count * 12000)


@pytest.mark.parametrize("path,expected", [
    ("${LEO_TLE_1584_PATH}", 1584), ("${LEO_TLE_PATH}", 360), ("/large", 1584)
])
def test_tle_resource(monkeypatch, path, expected):
    from leo_fast import design
    monkeypatch.setenv("LEO_TLE_1584_PATH", "/large")
    monkeypatch.setattr(design, "_environment", lambda *_: dict(
        scale="tier3_tle", arguments={"tle_path": path}, packets=100))
    assert pool._resource(None, None) == (expected, 100)


@pytest.mark.parametrize("count", [0, 1, 1024, 1025, 2049])
def test_native_arrivals_match_full_materialization(count):
    import hashlib
    from leo_fast import scenarios as sc
    arrivals = tuple(sc.Arrival(i / 1e6, 1, 0, 12000, i % 7) for i in range(count))
    expected = er._as_mapping_rows(arrivals)
    rows = er._arrival_rows(arrivals)
    assert rows == expected
    digest = hashlib.sha256()
    sc._update_arrival_digest(digest, arrivals)
    assert digest.digest() == hashlib.sha256(sc._canonical_json(expected).encode()).digest()


def test_hash_retains_nonfinite_tags_and_custom_conversions():
    from leo_fast import scenarios as sc

    class Scalar:
        def item(self):
            return 2

    arrivals = (sc.Arrival(-0.0, 1, 0, 12000, Scalar()),
                {1: float("inf"), "bits": 64, "meta": [float("nan"), "星"]})
    rows = er._arrival_rows(arrivals)
    assert rows[0]["flow_id"] == 2
    material = dict(arrivals=rows, cells=[], outages=[], topology=None,
                    ephemeris=None, flow_classes=None)
    assert er._input_sha256(material) == er._sha256_value(material)


def test_estimate_snapshot_reuses_percentiles_and_refreshes(tmp_path, monkeypatch):
    from dataclasses import replace
    task = pool.Task("a", "eval_learned", 1584, 2000000, 1, (), (), tmp_path, 1)
    key = pool._profile_key(task)
    history = {key: {"peak_rss_mib": [1000, 2000, 3000], "wall_s": [11, 12, 13]}}
    expected = pool.estimate(task, history)
    original = pool._percentile
    calls = []

    def counted(values, fraction):
        calls.append(fraction)
        return original(values, fraction)

    monkeypatch.setattr(pool, "_percentile", counted)
    snapshot = pool._ProfileSnapshot(history)
    for i in range(1000):
        assert pool.estimate(replace(task, key=str(i)), snapshot) == expected
    assert calls == [0.95, 0.90]
    assert pool.estimate(replace(task, key="a-finalize"), snapshot) == (256, 5.0)
    assert pool.estimate(replace(task, scale=288), snapshot) != expected
    new = {key: {"peak_rss_mib": [4000, 5000, 6000], "wall_s": [20, 30, 40]}}
    refreshed = pool.estimate(task, pool._ProfileSnapshot(new))
    assert refreshed == pool.estimate(task, new)
    assert refreshed != expected
