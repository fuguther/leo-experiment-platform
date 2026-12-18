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
    ("${LEO_TLE_1584_PATH}", 1584), ("${LEO_TLE_PATH}", 360), ("/large", 1584), ("/./large", 1584)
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


def test_frozen_cache_isolated_inputs_and_tampering(tmp_path):
    from dataclasses import replace
    from leo_fast import evaluation_inputs as cache, scenarios
    spec = er.JobSpec(kind="train", cohort="edge_tree", scenario="S1_gravity_corridor",
                      scale="tier1_66", seed=601, overrides={"duration_s": 1., "warmup_s": .1,
                                                         "load_mbps": 20.})
    def read(job=spec, seed=101, commit="a"*40):
        return cache.frozen_inputs(er, job, seed, scenarios, commit, tmp_path)

    _, original, cold = read()
    _, config, warm = read(replace(spec, config_overrides={"control": {"extra_aoi_lag_s": .25}}))
    assert "extra_aoi_lag_s" not in original["control"] or original["control"]["extra_aoi_lag_s"] != .25
    assert config["control"]["extra_aoi_lag_s"] == .25
    assert isinstance(warm["arrivals"], cache.Packed)
    assert er._input_sha256(cold) == er._input_sha256(warm)
    assert er._arrival_count_and_bits(cold["arrivals"]) == warm["arrivals"].counts()
    assert [tuple(r[k] for k in cache._FIELDS) for r in cold["arrivals"]] == warm["arrivals"].native_rows()
    path, = [p for p in tmp_path.iterdir() if not p.suffix]
    assert not isinstance(read(seed=102)[2]["arrivals"], cache.Packed)
    assert not isinstance(read(commit="b"*40)[2]["arrivals"], cache.Packed)
    assert not isinstance(read(replace(spec, overrides=dict(spec.overrides, load_mbps=10.)))[2]["arrivals"], cache.Packed)
    raw = bytearray(path.read_bytes())
    raw[-33] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum"):
        read()


def test_fine_memory_prior_and_recent_spike(tmp_path):
    from dataclasses import replace
    base = pool.Task("a", "eval_learned", 288, 2000000, 1, (), (), tmp_path, 1)
    a, b = replace(base, workload="edge:rain"), replace(base, workload="edge:shift")
    h = {pool._profile_key(base): dict(peak_rss_mib=[3000]*10, wall_s=[120]*10),
         pool._profile_key(a): dict(peak_rss_mib=[1400]*30+[2100], wall_s=[50]*31)}
    history = pool._ProfileSnapshot(h)
    assert pool.estimate(a, history) == (2310, 50)
    assert pool.estimate(b, history) == (3450, 120)


def test_custom_tle_size_uses_runtime_parser(tmp_path, monkeypatch):
    from leo_fast import design, ephemeris
    source = tmp_path / "custom.tle"
    source.write_text("fixture")
    monkeypatch.setattr(design, "_environment", lambda *_: dict(
        scale="tier3_tle", arguments={"tle_path": str(source)}))
    monkeypatch.setattr(ephemeris, "load_tle_file", lambda path: range(1300))
    assert pool._resource(None, None)[0] == 1300


def test_city_table_content_invalidates_frozen_inputs(tmp_path, monkeypatch):
    from leo_fast import evaluation_inputs as cache, scenarios
    cities = tmp_path / "cities.csv"
    calls = []

    def load(path):
        calls.append(cities.read_bytes())
        return scenarios.TOP_50_CITIES

    monkeypatch.setattr(scenarios, "load_cities_csv", load)
    spec = er.JobSpec(kind="train", cohort="edge_tree", scenario="S1_gravity_corridor",
                      scale="tier1_66", seed=601, overrides={
                          "cities_csv": str(cities), "duration_s": 1., "warmup_s": .1,
                          "load_mbps": 20.})
    for data in (b"A", b"A", b"B"):
        cities.write_bytes(data)
        cache.frozen_inputs(er, spec, 101, scenarios, "a" * 40, tmp_path / "cache")
    assert calls == [b"A", b"B"]

    def change_during_load(path):
        cities.write_bytes(b"D")
        return scenarios.TOP_50_CITIES

    cities.write_bytes(b"C")
    monkeypatch.setattr(scenarios, "load_cities_csv", change_during_load)
    with pytest.raises(ValueError, match="inputs changed"):
        cache.frozen_inputs(er, spec, 101, scenarios, "a" * 40, tmp_path / "cache")
