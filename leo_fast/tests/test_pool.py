import os
import subprocess
import sys

import pytest
from leo_fast import pool


@pytest.mark.parametrize("v2", [False, True])
def test_limits(tmp_path, v2):
    m = pool.MIB
    files = ({"cpu.max": "2400000 100000", "memory.current": 48*m,
              "memory.max": 64*m, "memory.stat": f"inactive_file {16*m}"}
             if v2 else {"cpu/cpu.cfs_quota_us": 2400000, "cpu/cpu.cfs_period_us": 100000,
                         "memory/memory.usage_in_bytes": 48*m, "memory/memory.limit_in_bytes": 64*m,
                         "memory/memory.stat": f"total_inactive_file {16*m}"})
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(str(data))
    assert pool.capacity(tmp_path) == (20, 64)
    assert pool.working_set(tmp_path) == 32
    assert pool.reservation(123, 40, tmp_path) == 40
    (tmp_path / "123").mkdir()
    (tmp_path / "123/status").write_text("RssAnon: 32768 kB")
    assert pool.reservation(123, 40, tmp_path) == 8
    assert pool.choose([("large", 5), ("small", 1)], 6, 24, lambda n: n*10) == 1


def test_lock_and_cleanup(tmp_path):
    path = tmp_path / "lock"
    with pool.exclusive(path):
        with pytest.raises(RuntimeError):
            with pool.exclusive(path):
                pytest.fail("second owner admitted")
    with pool.exclusive(path):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             start_new_session=True)
        with pool.supervise([("test", tmp_path, p, 0, 1)]):
            assert p.poll() is None
        assert p.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.killpg(p.pid, 0)
