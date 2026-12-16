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
