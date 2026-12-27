import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from leo_fast import pool


def _write_stat(proc: Path, pid: int, pgid: int) -> None:
    entry = proc / str(pid)
    entry.mkdir(parents=True)
    entry.joinpath("stat").write_text(f"{pid} (python) S {max(1, pid - 1)} {pgid} 0 0\n")


def _task(root: Path, key: str, script: str, *, priority=1, deps=(), timeout=3, kind="analytic"):
    return pool.Task(
        key=key,
        kind=kind,
        scale=288,
        packets=1000,
        priority=priority,
        command=(sys.executable, "-c", script),
        dependencies=tuple(deps),
        log=root / f"{key}.log",
        timeout=timeout,
    )


@pytest.fixture
def small_vm(monkeypatch):
    monkeypatch.setattr(pool, "capacity", lambda: (2, 1000))
    monkeypatch.setattr(pool, "working_set", lambda: 100)
    monkeypatch.setattr(pool, "_oom_kill_count", lambda: 0)
    monkeypatch.setattr(pool, "_default_memory", lambda kind, scale, bucket: 100)
    monkeypatch.setattr(pool, "_default_wall", lambda kind, scale, bucket: 0.1)


@pytest.mark.parametrize("v2", [False, True])
def test_container_limits_and_working_set(tmp_path, v2):
    m = pool.MIB
    files = (
        {"cpu.max": "2400000 100000", "memory.current": 48 * m, "memory.max": 64 * m,
         "memory.stat": f"inactive_file {16 * m}"}
        if v2 else
        {"cpu/cpu.cfs_quota_us": 2400000, "cpu/cpu.cfs_period_us": 100000,
         "memory/memory.usage_in_bytes": 48 * m, "memory/memory.limit_in_bytes": 64 * m,
         "memory/memory.stat": f"total_inactive_file {16 * m}"}
    )
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(str(data))
    assert pool.capacity(tmp_path) == (24, 64)
    assert pool.working_set(tmp_path) == 32


def test_process_group_memory_sums_anonymous_pss_and_fallback(tmp_path):
    proc = tmp_path / "proc"
    _write_stat(proc, 10, 900)
    _write_stat(proc, 11, 900)
    _write_stat(proc, 12, 901)
    proc.joinpath("10/smaps_rollup").write_text("Rss_Anon: 40960 kB\nPss_Anon: 20480 kB\n")
    proc.joinpath("11/smaps_rollup").write_text("Pss_Anon: 10240 kB\n")
    proc.joinpath("12/status").write_text("RssAnon: 5120 kB\n")
    assert pool.process_group_memory(900, proc) == 30
    assert pool.process_group_memory(901, proc) == 5
    assert pool.reservation(900, 40, proc) == 10


def test_reservation_legacy_status_path(tmp_path):
    _write_stat(tmp_path, 123, 123)
    tmp_path.joinpath("123/status").write_text("RssAnon: 32768 kB")
    assert pool.reservation(123, 40, tmp_path) == 8


def test_profiles_aggregate_by_three_dimensions(tmp_path, small_vm):
    task = _task(tmp_path, "one", "pass")
    assert pool.run([task], tmp_path) == 0
    document = json.loads((tmp_path / "runtime_profiles.json").read_text())
    group = document["groups"]["analytic|288|lt1m"]
    assert group["sample_count"] == 1
    assert group["packet_bucket"] == "lt1m"
    assert {"p95_peak_rss_mib", "p50_wall_s", "p90_wall_s"} <= set(group)


def test_priority_and_dependency_order(tmp_path, small_vm):
    events = tmp_path / "events.txt"
    def script(label):
        return f"from pathlib import Path; Path({str(events)!r}).open('a').write({label!r}+'\\n')"
    tasks = [
        _task(tmp_path, "low", script("low"), priority=2),
        _task(tmp_path, "high", script("high"), priority=0),
        _task(tmp_path, "after", script("after"), priority=1, deps=("high",)),
    ]
    assert pool.run(tasks, tmp_path, max_active=1) == 0
    assert events.read_text().splitlines() == ["high", "after", "low"]


def test_dry_run_predicts_dependencies_without_execution(tmp_path, small_vm, capsys):
    marker = tmp_path / "ran"
    tasks = [
        _task(tmp_path, "train", f"open({str(marker)!r}, 'w').write('x')", kind="train"),
        _task(tmp_path, "eval", f"open({str(marker)!r}, 'w').write('x')", deps=("train",), kind="eval_learned"),
    ]
    assert pool.run(tasks, tmp_path, dry_run=True) == 0
    output = capsys.readouterr().out
    assert "DRY-RUN total_wall_s=" in output
    assert "eval\tkind=eval_learned\tscale=288\tpriority=1" in output
    assert not marker.exists()


def test_failed_task_is_skipped_until_retry_requested(tmp_path, small_vm):
    attempts = tmp_path / "attempts.txt"
    code = (
        f"from pathlib import Path; Path({str(attempts)!r}).open('a').write('x\\n'); "
        "raise ValueError('bad config')"
    )
    task = _task(tmp_path, "bad", code)
    assert pool.run([task], tmp_path) == 1
    assert pool.run([task], tmp_path) == 1
    assert len(attempts.read_text().splitlines()) == 1
    assert pool.run([task], tmp_path, retry_failed=True) == 1
    assert len(attempts.read_text().splitlines()) == 2
    state = json.loads((tmp_path / "pool_state.json").read_text())
    assert state["tasks"]["bad"]["failure_class"] == "config_error"


def test_oom_retries_once_then_maps_signal_without_oom_evidence(tmp_path, monkeypatch, small_vm):
    attempts = tmp_path / "oom-attempts.txt"
    counts = iter([0, 1])
    monkeypatch.setattr(pool, "_oom_kill_count", lambda: next(counts, 1))
    code = (
        f"from pathlib import Path; import os, signal; "
        f"Path({str(attempts)!r}).open('a').write('x\\n'); os.kill(os.getpid(), signal.SIGKILL)"
    )
    assert pool.run([_task(tmp_path, "killed", code)], tmp_path) == 1
    assert len(attempts.read_text().splitlines()) == 2
    state = json.loads((tmp_path / "pool_state.json").read_text())
    assert state["tasks"]["killed"]["failure_class"] == "signal_error"


@pytest.mark.parametrize(
    ("rc", "text", "evidence", "expected"),
    [
        (-9, "", {"oom_delta": 1}, "oom"),
        (-9, "", {}, "signal_error"),
        (1, "PlanError: bad", {}, "config_error"),
        (75, "temporarily unavailable", {}, "transient_error"),
        (2, "ordinary failure", {}, "command_error"),
        (1, "dependency failed", {}, "dependency_error"),
        (None, "", {"timed_out": True}, "timeout"),
        (None, "", {"interrupted": True}, "signal_error"),
    ],
)
def test_seven_class_failure_attribution(rc, text, evidence, expected):
    assert pool.failure_class(rc, text, **evidence) in pool.FAILURE_CLASSES
    assert pool.failure_class(rc, text, **evidence) == expected
    assert len(pool.FAILURE_CLASSES) == 7


def test_timeout_is_recorded_and_group_is_terminated(tmp_path, small_vm):
    code = "import time; time.sleep(60)"
    task = _task(tmp_path, "slow", code, timeout=0.25)
    started = time.monotonic()
    assert pool.run([task], tmp_path) == 1
    assert time.monotonic() - started < 5
    state = json.loads((tmp_path / "pool_state.json").read_text())
    assert state["tasks"]["slow"]["failure_class"] == "timeout"
    assert "class=timeout" in (tmp_path / "FAILURES.txt").read_text()


def test_dependency_waits_for_running_task_even_with_spare_capacity(tmp_path, small_vm):
    events = tmp_path / "dependency-events.txt"
    first = _task(
        tmp_path,
        "first",
        f"from pathlib import Path; import time; p=Path({str(events)!r}); "
        "p.open('a').write('first-start\\n'); time.sleep(0.25); p.open('a').write('first-end\\n')",
        priority=0,
    )
    second = _task(
        tmp_path,
        "second",
        f"from pathlib import Path; Path({str(events)!r}).open('a').write('second\\n')",
        priority=1,
        deps=("first",),
    )
    assert pool.run([first, second], tmp_path, max_active=2) == 0
    assert events.read_text().splitlines() == ["first-start", "first-end", "second"]


def test_run_passes_container_lock_fd_to_child(tmp_path, monkeypatch, small_vm):
    real_popen = subprocess.Popen
    captured = []
    def recording_popen(*args, **kwargs):
        captured.append(kwargs)
        return real_popen(*args, **kwargs)
    monkeypatch.setattr(pool.subprocess, "Popen", recording_popen)
    assert pool.run([_task(tmp_path, "fd", "pass")], tmp_path) == 0
    assert captured and len(captured[0]["pass_fds"]) == 1
    assert isinstance(captured[0]["pass_fds"][0], int)


def test_run_uses_shared_container_lock(tmp_path, small_vm):
    with pool.exclusive(tmp_path / ".pool.lock"):
        assert pool.run([_task(tmp_path, "blocked", "pass")], tmp_path) == 3


def test_supervise_terminates_process_group(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    with pool.supervise([("test", tmp_path, p, 0, 1)]):
        assert p.poll() is None
    assert p.returncode is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(p.pid, 0)

def test_single_survivor_discounts_prior_oom(tmp_path, monkeypatch, small_vm):
    readings = iter([0, 1])
    monkeypatch.setattr(pool, "_oom_kill_count", lambda: next(readings, 1))
    marker = tmp_path / "attempts"
    command = (f"from pathlib import Path; import time, os, signal; "
               f"Path({str(marker)!r}).open('a').write('x'); "
               "time.sleep(.4); os.kill(os.getpid(), signal.SIGKILL)")
    assert pool.run([_task(tmp_path, "survivor", command)], tmp_path) == 1
    state = json.loads((tmp_path / "pool_state.json").read_text())
    assert marker.read_text() == "x"
    assert state["tasks"]["survivor"]["failure_class"] == "signal_error"


def test_large_memory_defaults():
    assert pool._default_memory("analytic", 1584, "1m_5m") == 2800
    assert pool._default_memory("eval_learned", "1584", "1m_5m") == 4200
    assert pool._default_memory("train", 1584, "1m_5m") == 4500


def test_estimate_adapts_downward_after_three_profile_samples(tmp_path):
    t_train = pool.Task("job-train", "train", 288, 2_000_000, 1, ("true",), (), tmp_path / "a.log", 60.0)
    t_fin = pool.Task("job-finalize", "train", 288, 2_000_000, 1, ("true",), (), tmp_path / "f.log", 60.0)
    assert pool.estimate(t_fin, {}) == (256, 5.0)
    key = pool._profile_key(t_train)
    # Fewer than 3 samples keeps conservative default floor (2560 MiB)
    mem_2, _ = pool.estimate(t_train, {key: {"peak_rss_mib": [1000, 1100], "wall_s": [10.0, 12.0]}})
    assert mem_2 == 2560
    # 3+ samples adapts downward to ceil(p95 * 1.15)
    mem_3, wall_3 = pool.estimate(t_train, {key: {"peak_rss_mib": [1000, 1100, 1200], "wall_s": [10.0, 12.0, 15.0]}})
    assert mem_3 == 1380
    assert wall_3 == 15.0


def test_pool_writes_live_status_and_telemetry_with_effective_cores(tmp_path, small_vm):
    obs_dir = tmp_path / "batch_obs"
    tasks = [
        _task(tmp_path, "job1-train", "import time; time.sleep(0.15)", kind="train"),
        _task(tmp_path, "job1-eval0", "import time; time.sleep(0.1)", kind="eval_learned", deps=("job1-train",)),
        _task(tmp_path, "job1-finalize", "pass", kind="train", deps=("job1-eval0",)),
    ]
    assert pool.run(tasks, tmp_path, max_active=2, status_dir=obs_dir, status_interval_s=0.05, telemetry_interval_s=0.05) == 0
    status = json.loads((obs_dir / "pool_status.json").read_text())
    assert status["counts"]["completed"] == 3
    assert status["counts"]["failed"] == 0
    assert status["stages"]["train"]["done"] == 1
    assert status["stages"]["eval_other"]["done"] == 1
    assert status["stages"]["finalize"]["done"] == 1
    assert status["resources"]["avg_effective_cores"] > 0
    assert status["idle_reason"] == "done"
    lines = [json.loads(line) for line in (obs_dir / "pool_telemetry.jsonl").read_text().splitlines() if line.strip()]
    assert len(lines) >= 1
    assert lines[-1]["done"] == 3


def test_ready_since_does_not_block_backfill_when_large_task_becomes_ready_late(tmp_path, monkeypatch, small_vm):
    # Container has 2000 MiB total, 512 safety -> 1488 MiB usable.
    # hold (prio=0, 600 MiB) starts first. While hold runs, large (prio=1, 1000 MiB) cannot fit,
    # but small (prio=1, 400 MiB) CAN fit alongside hold and MUST backfill before hold finishes.
    mem_map = {"prep": 200, "hold": 600, "large": 1000, "small": 400}
    monkeypatch.setattr(pool, "capacity", lambda: (4, 2000))
    monkeypatch.setattr(pool, "working_set", lambda: 0)
    monkeypatch.setattr(pool, "estimate", lambda task, prof: (mem_map[task.key], 10.0 if task.key == "large" else 1.0))
    order_file = tmp_path / "order.txt"
    tasks = [
        _task(tmp_path, "prep", "pass", priority=0),
        _task(tmp_path, "hold", "import time; time.sleep(0.35)", priority=0, deps=("prep",)),
        _task(tmp_path, "large", f"from pathlib import Path; Path({str(order_file)!r}).open('a').write('large\\n')", priority=1, deps=("prep",)),
        _task(tmp_path, "small", f"from pathlib import Path; Path({str(order_file)!r}).open('a').write('small\\n')", priority=1, deps=("prep",)),
    ]
    assert pool.run(tasks, tmp_path, max_active=4) == 0
    lines = order_file.read_text().splitlines()
    assert lines == ["small", "large"]


@pytest.mark.parametrize("quota,expected", [(1200000, 12), (2400000, 24), (3200000, 24)])
def test_cpu_budget_respects_smaller_quotas(tmp_path, quota, expected):
    (tmp_path / "cpu.max").write_text(f"{quota} 100000")
    (tmp_path / "memory.max").write_text(str(65536 * pool.MIB))
    assert pool.capacity(tmp_path) == (expected, 65536)


@pytest.mark.parametrize("kind,scale,limit", [
    ("train", 288, 24), ("eval_learned", 288, 24),
    ("analytic", 288, 24), ("eval_learned", 1584, 24), ("analytic", 1584, 24),
])
def test_global_cpu_and_memory_limits(tmp_path, small_vm, kind, scale, limit):
    from dataclasses import replace
    tasks = [replace(_task(tmp_path, str(i), "pass", kind=kind), scale=scale) for i in range(30)]
    assert pool.admission_budget(tasks, 24) == limit
    assert pool.admission_budget(tasks, 8) == 8
    for memory, expected in [(65536, limit), (500, 5)]:
        rows, _ = pool._simulate({t.key: t for t in tasks}, {}, 24, memory)
        assert len(rows) == 30
        assert sum(start == 0 for _, start, _, _ in rows) == expected


def test_memory_bound_large_tasks_allow_light_backfill(tmp_path, small_vm, monkeypatch):
    from dataclasses import replace
    large = [replace(_task(tmp_path, f"heavy{i}", "pass", priority=0, kind="eval_learned"),
                     scale=1584) for i in range(24)]
    light = [_task(tmp_path, f"other{i}", "pass", kind="train") for i in range(12)]
    tasks = large + light
    monkeypatch.setattr(pool, "_default_memory", lambda kind, scale, bucket: 4000 if scale == 1584 else 100)
    assert pool.admission_budget(tasks, 24) == 24
    rows, _ = pool._simulate({t.key: t for t in tasks}, {}, 24, 65536)
    first = [t.scale for t, start, _, _ in rows if start == 0]
    assert first.count(1584) == 16 and first.count(288) == 8
    assert len(rows) == len(tasks)
    assert pool.run(tasks, tmp_path, dry_run=True, max_active=25) == 2


def test_runtime_fills_24_slots_across_former_class_limits(tmp_path, small_vm, monkeypatch):
    from dataclasses import replace
    tasks = [replace(_task(tmp_path, f"big{i}", "pass", priority=0), scale=1584)
             for i in range(18)]
    tasks += [_task(tmp_path, f"small{i}", "pass") for i in range(9)]
    tasks += [_task(tmp_path, f"fit{i}", "pass", priority=2, kind="train") for i in range(8)]
    monkeypatch.setattr(pool, "capacity", lambda: (24, 65536))
    monkeypatch.setattr(pool, "_process_groups", lambda wanted: {})
    tick = [0]
    launched = []

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 10000 + len(launched)
            self.started = tick[0]
            launched.append((self.started, Path(kwargs["stdout"].name).stem))

        def poll(self):
            return 0 if tick[0] - self.started >= 28 else None

    monkeypatch.setattr(pool.subprocess, "Popen", Process)
    monkeypatch.setattr(pool.time, "sleep", lambda _: tick.__setitem__(0, tick[0]+1))
    assert pool.run(tasks, tmp_path) == 0
    first = [name for when, name in launched if when < 28]
    assert len(first) == 24
    assert sum(name.startswith("big") for name in first) == 18
    assert sum(name.startswith("small") for name in first) == 6
    assert sum(name.startswith("fit") for name in first) == 0
    assert len(launched) == len(tasks)


def _family_task(root, label, kind="eval_learned", cells=1, config=None):
    from dataclasses import replace

    size = (1584, 2_000_000)
    family = pool._memory_family(kind, size, "tier3_tle", config or {}, cells)
    return replace(_task(root, label, "pass", kind=kind), scale=size[0], packets=size[1],
                   workload=label, memory_family=family, eval_cells=cells)


@pytest.mark.parametrize(("kind", "broad", "cold"), [
    ("analytic", 4094, 4709), ("eval_learned", 4887, 5621),
])
def test_compatible_family_replaces_only_stale_memory(tmp_path, kind, broad, cold):
    from dataclasses import replace

    task = _family_task(tmp_path, "new", kind)
    prior = {pool._broad_profile_key(task): {"peak_rss_mib": [broad] * 200, "wall_s": [19]}}
    pool._atomic_json(tmp_path / "runtime_profiles.json", {"groups": prior})
    for i in range(8):
        sibling = replace(task, workload=f"arm{i // 3}")
        assert pool.estimate(task, pool.load_profiles(tmp_path)) == (cold, 19)
        pool._record_profile(tmp_path, sibling, 1100, 70)
    history = pool._ProfileSnapshot(pool.load_profiles(tmp_path))
    assert pool.estimate(task, history) == (1320, 19)
    assert pool.estimate(replace(task, memory_family=""), history) == (cold, 19)
    assert pool.estimate(replace(task, memory_family="dense"), history) == (cold, 19)
    pool._record_profile(tmp_path, task, 3000, 90)
    assert pool.estimate(task, pool.load_profiles(tmp_path)) == (3600, 90)
    assert pool.load_profiles(tmp_path)[pool._broad_profile_key(task)] == next(iter(prior.values()))


def test_memory_layout_isolation_and_invalid_samples(tmp_path):
    base = _family_task(tmp_path, "a")
    for other in (
        _family_task(tmp_path, "multi", cells=3),
        _family_task(tmp_path, "fit", "train"),
        _family_task(tmp_path, "diagnostic", config={"diag_track_packet_revisit": True}),
        _family_task(tmp_path, "ddv", config={"control": {"enable_ddv": True}}),
        _family_task(tmp_path, "gat", config={"learning": {"model": {"observation": "gat"}}}),
    ):
        assert other.memory_family != base.memory_family
    for _ in range(9):
        pool._record_profile(tmp_path, base, 0, 1)
    profiles = pool.load_profiles(tmp_path)
    assert profiles[pool._profile_key(base)]["peak_rss_mib"] == []
    assert pool._family_key(base) not in profiles
    assert pool.estimate(base, profiles)[0] == 3200


def _workers(tmp_path, estimates, footprints):
    from types import SimpleNamespace

    return {i: pool._Running(_family_task(tmp_path, str(i)), SimpleNamespace(pid=i),
                             None, 0, launch, footprints[i], 0, valid_polls=3)
            for i, launch in enumerate(estimates)}


def test_growth_telemetry_and_guarded_repricing(tmp_path):
    # Actual 12-worker sample and a reconstruction from the 18-worker totals.
    footprints = dict(enumerate([888, 884, 873, 843, 845, 839, 844, 853, 849, 847, 843, 843]))
    workers = _workers(tmp_path, [1081] * 3 + [5621] * 9, footprints)
    profiles = {pool._profile_key(w.task): {"peak_rss_mib": [900] * 3}
                for w in list(workers.values())[:3]}
    profiles[pool._broad_profile_key(workers[0].task)] = {"peak_rss_mib": [4887]}
    # Keep the three historic 1081 MiB launches during startup.
    for w in workers.values():
        w.valid_polls = 1
    assert pool._refresh_reservations(workers, profiles, footprints) == 43581
    assert 65536 - 13063 - 43581 - 4096 == 4796
    footprints = dict(enumerate([850] * 17 + [968]))
    workers = _workers(tmp_path, [1081] * 10 + [5621] * 8, footprints)
    # 10 warm launches + 8 cold launches, total footprint 15,418 MiB.
    for w in list(workers.values())[:10]:
        profiles[pool._profile_key(w.task)] = {"peak_rss_mib": [900] * 3}
        w.valid_polls = 1
    reserved = pool._refresh_reservations(workers, profiles, footprints)
    assert reserved == 40360
    assert 65536 - 18125 - reserved - 4096 == 2955
    profiles[pool._family_key(workers[0].task)] = {"peak_rss_mib": [1100] * 8}
    assert pool._refresh_reservations(workers, profiles, {}) == 55778
    workers[10].peak_mib = 3000
    workers[11].retry_floor_mib = 4000
    growth = pool._refresh_reservations(workers, profiles, footprints)
    assert workers[10].reservation["effective_estimate_mib"] == 3000
    assert workers[11].reservation["effective_estimate_mib"] == 4000
    assert workers[12].reservation["effective_estimate_mib"] == 1320
    assert workers[12].estimate_mib == 5621
    assert 65536 - 18125 - growth - 4096 >= 6 * 1320


def test_memory_floor_survives_restart_and_recovers(tmp_path):
    task = _family_task(tmp_path, "oom")
    sibling = _family_task(tmp_path, "sibling")
    pool._record_oom(tmp_path, task, 4000)
    for i in range(8):
        history = pool.load_profiles(tmp_path)
        assert pool.estimate(sibling, history)[0] == 6000
        assert history[pool._profile_key(task)]["last_oom"]["task"] == "oom"
        pool._record_profile(tmp_path, task, 1000, 30)
    assert pool.estimate(sibling, pool.load_profiles(tmp_path))[0] == 1200


def test_incomplete_child_and_pressure_block(tmp_path, monkeypatch, small_vm):
    _write_stat(tmp_path, 10, 10)
    _write_stat(tmp_path, 11, 10)
    (tmp_path / "10/status").write_text("RssAnon: 102400 kB")
    assert pool._process_groups(tmp_path, wanted={10}) == {}
    (tmp_path / "memory.pressure").write_text("full avg10=1.5 avg60=0.5 total=100")
    assert pool._under_pressure(tmp_path)
    monkeypatch.setattr(pool, "_under_pressure", lambda: True)
    assert pool.run([_task(tmp_path, "blocked", "pass")], tmp_path) == 1
    assert not (tmp_path / "blocked.log").exists()


def test_qualified_family_fills_24_slots_mid_run(tmp_path, monkeypatch):
    tasks = [_family_task(tmp_path, f"arm{i:02}") for i in range(32)]
    prior = {pool._broad_profile_key(tasks[0]): {"peak_rss_mib": [4887] * 200}}
    pool._atomic_json(tmp_path / "runtime_profiles.json", {"groups": prior})
    tick = [0]
    alive = set()
    peak = [0]

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 100 + tick[0]
            self.end = tick[0] + (10 if tick[0] < 8 else 60)
            alive.add(self.pid)
            peak[0] = max(peak[0], len(alive))

        def poll(self):
            if tick[0] >= self.end:
                alive.discard(self.pid)
                return 0
            return None

    monkeypatch.setattr(pool, "capacity", lambda: (24, 65536))
    monkeypatch.setattr(pool, "working_set", lambda: 3000 + 850 * len(alive))
    monkeypatch.setattr(pool, "_process_groups", lambda wanted: {pid: 850 for pid in wanted})
    monkeypatch.setattr(pool.subprocess, "Popen", Process)
    monkeypatch.setattr(pool.time, "sleep", lambda _: tick.__setitem__(0, tick[0] + 1))
    assert pool.run(tasks, tmp_path) == 0
    assert peak[0] == 24


def test_memory_family_separates_trace_sizes_and_respects_incomplete_polls(tmp_path):
    families = [pool._memory_family("eval_learned", (1584, n), "tier3_tle", {}, 1)
                for n in (1_000_000, 5_000_000)]
    assert all(families) and families[0] != families[1]
    from types import SimpleNamespace
    assert len({pool._memory_family("analytic", (1584, 1_000_000), "tier3_tle", {},
                                    case=SimpleNamespace(overrides={"control_vis_k": k}))
                for k in (1, 4)}) == 2
    workers = _workers(tmp_path, [5621], {0: 820})
    worker = workers[0]
    worker.incomplete = True
    task = worker.task
    for _ in range(8):
        pool._record_profile(tmp_path, task, 900, 1)
    assert pool._refresh_reservations(workers, pool.load_profiles(tmp_path), {0: 820}) == 4801
    pool._record_profile(tmp_path, task, 3800, 1, incomplete=True)
    profiles = pool.load_profiles(tmp_path)
    assert pool.estimate(task, profiles)[0] >= 3800
    assert len(profiles[pool._family_key(task)]["peak_rss_mib"]) == 8


def test_finalize_oom_and_corrupt_history_fail_closed(tmp_path):
    from dataclasses import replace

    task = _family_task(tmp_path, "fit", "train")
    final = replace(task, key="fit-finalize", memory_family="")
    pool._record_oom(tmp_path, final, 1000)
    assert pool.estimate(final, pool.load_profiles(tmp_path))[0] == 1500
    path = tmp_path / "runtime_profiles.json"
    path.write_text("{")
    with pytest.raises(ValueError):
        pool._record_profile(tmp_path, task, 200, 1)
    assert path.read_text() == "{"


def test_reprice_18_workers_after_compatible_completions(tmp_path):
    footprints = dict(enumerate([850] * 17 + [968]))
    workers = _workers(tmp_path, [1081] * 10 + [5621] * 8, footprints)
    task = workers[0].task
    profiles = {pool._broad_profile_key(task): {"peak_rss_mib": [4887]}}
    for w in list(workers.values())[:10]:
        profiles[pool._profile_key(w.task)] = {"peak_rss_mib": [900] * 3}
        w.valid_polls = 1
    assert pool._refresh_reservations(workers, profiles, footprints) == 40360
    profiles[pool._family_key(task)] = {"peak_rss_mib": [1100] * 8}
    assert pool._refresh_reservations(workers, profiles, footprints) == 5952


def test_measured_rss_exceeding_working_set_preserves_full_reservation(tmp_path, monkeypatch, small_vm):
    # Reproduces Linux /proc vs cgroup sampling skew (or mocked working_set=0):
    # must neither emit false POOL CAPACITY ERROR nor under-charge hold's 600 MiB reserve.
    mem_map = {"hold": 600, "large": 1000, "small": 400}
    monkeypatch.setattr(pool, "capacity", lambda: (4, 2000))
    monkeypatch.setattr(pool, "working_set", lambda: 0)
    monkeypatch.setattr(pool, "_process_groups", lambda wanted: {pid: 50 for pid in wanted})
    monkeypatch.setattr(pool, "estimate", lambda task, prof: (mem_map[task.key], 10.0 if task.key == "large" else 1.0))
    order_file = tmp_path / "order.txt"
    tasks = [
        _task(tmp_path, "hold", "import time; time.sleep(0.30)", priority=0),
        _task(tmp_path, "large", f"from pathlib import Path; Path({str(order_file)!r}).open('a').write('large\\n')", priority=1),
        _task(tmp_path, "small", f"from pathlib import Path; Path({str(order_file)!r}).open('a').write('small\\n')", priority=1),
    ]
    assert pool.run(tasks, tmp_path, max_active=4) == 0
    assert order_file.read_text().splitlines() == ["small", "large"]
