from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from leo_fast import pool


def _task(
    root: Path,
    key: str,
    kind: str = "analytic",
    *,
    scale: int | str = 1584,
    packets: int = 2_000_000,
    priority: int = 1,
    deps=(),
    timeout: float = 1000.0,
    workload: str = "",
    profile_tags: str = "",
    eval_cells: int = 0,
    replay_bucket: str = "",
) -> pool.Task:
    return pool.Task(
        key=key,
        kind=kind,
        scale=scale,
        packets=packets,
        priority=priority,
        command=("true",),
        dependencies=tuple(deps),
        log=root / f"{key}.log",
        timeout=timeout,
        workload=workload,
        profile_tags=profile_tags,
        eval_cells=eval_cells,
        replay_bucket=replay_bucket,
    )


def test_calibrated_large_defaults_and_task_refinements(tmp_path, monkeypatch):
    assert pool._default_memory("analytic", 1584, "1m_5m") == 2800
    assert pool._default_memory("eval_learned", "1584", "1m_5m") == 4200
    assert pool._default_memory("train", 1584, "1m_5m") == 4500

    assert pool.estimate(_task(tmp_path, "analytic", "analytic"), {})[0] == 2800
    assert pool.estimate(_task(tmp_path, "e1", "eval_learned", eval_cells=1), {})[0] == 3200
    assert pool.estimate(_task(tmp_path, "e2", "eval_learned", eval_cells=2), {})[0] == 4200
    assert pool.estimate(_task(tmp_path, "e9", "eval_learned", eval_cells=9), {})[0] == 4200
    assert pool.estimate(
        _task(tmp_path, "t_le", "train", replay_bucket="le32k"), {}
    )[0] == 3800
    assert pool.estimate(_task(tmp_path, "t_def", "train"), {})[0] == 4500

    calls = []

    def patched(kind, scale, bucket):
        calls.append((kind, scale, bucket))
        return 1234

    monkeypatch.setattr(pool, "_default_memory", patched)
    assert pool.estimate(
        _task(tmp_path, "m_eval", "eval_learned", eval_cells=1), {}
    )[0] == 1234
    assert pool.estimate(
        _task(tmp_path, "m_train", "train", replay_bucket="le32k"), {}
    )[0] == 1234
    assert calls == [("eval_learned", 1584, "1m_5m"), ("train", 1584, "1m_5m")]


def test_profile_key_legacy_and_frozen_cell_isolation(tmp_path):
    base = _task(tmp_path, "base", "eval_learned", scale=288)
    assert pool._profile_key(base) == "eval_learned|288|1m_5m"
    with_workload = _task(
        tmp_path, "with_workload", "eval_learned", scale=288, workload="edge:rain"
    )
    assert pool._profile_key(with_workload) == "eval_learned|288|1m_5m|edge:rain"

    one = _task(
        tmp_path,
        "frozen_one",
        "eval_learned",
        scale=288,
        eval_cells=1,
        profile_tags="obs=flat_mean,ddv=ddv0,cells=c1",
    )
    nine = _task(
        tmp_path,
        "frozen_nine",
        "eval_learned",
        scale=288,
        eval_cells=9,
        profile_tags="obs=flat_mean,ddv=ddv0,cells=c5p",
    )
    assert pool._profile_key(one) != pool._profile_key(nine)
    history = {
        pool._profile_key(one): {"peak_rss_mib": [1500] * 10, "wall_s": [20] * 10}
    }
    assert pool.estimate(one, history) == (1725, 20)
    assert pool.estimate(nine, history) == (1200, 300)


def test_structural_broad_prior_fallback(tmp_path):
    broad_key = "eval_learned|288|1m_5m"
    history = {broad_key: {"peak_rss_mib": [3000] * 10, "wall_s": [120] * 10}}
    task = _task(
        tmp_path,
        "fine",
        "eval_learned",
        scale=288,
        workload="edge:rain",
        profile_tags="obs=flat_mean,ddv=ddv0,cells=c1",
    )
    assert pool._profile_key(task) == (
        "eval_learned|288|1m_5m|edge:rain|obs=flat_mean,ddv=ddv0,cells=c1"
    )
    assert pool.estimate(task, history) == (3450, 120)

    tagged_only = _task(
        tmp_path,
        "fine_only",
        "eval_learned",
        scale=288,
        profile_tags="obs=flat_mean,ddv=ddv0,cells=c1",
    )
    assert pool.estimate(tagged_only, history) == (3450, 120)


def test_expand_frozen_eval_profile_tags_and_isolation(tmp_path, monkeypatch):
    from leo_fast import design, experiment_runner as er

    monkeypatch.setattr(er, "_load_json", lambda path: {"jobs": [{"device": "cpu"}]})
    monkeypatch.setattr(er, "_recipe_id", lambda *args, **kwargs: "r" * 64)
    monkeypatch.setattr(er, "_runner_sha256", lambda: "s" * 64)
    monkeypatch.setattr(design, "preflight", lambda _: None)
    monkeypatch.setattr(pool, "_resource", lambda case, fallback: (1584, 2_000_000))
    state = {}
    monkeypatch.setattr(er, "parse_plan", lambda raw: state["plan"])
    job = SimpleNamespace(
        kind="frozen_eval",
        cohort="ddqn_mlp",
        scenario="S1_gravity_corridor",
        scale="tier1p5_588",
        arm="default",
        config_overrides={
            "learning": {"model": {"observation": "flat_mean"}},
            "control": {"enable_ddv": True},
        },
        episode_cases=(),
    )

    def tasks_for(cases, seeds):
        state["plan"] = er.ExperimentPlan(
            name="frozen-test",
            source_commit="a" * 40,
            jobs=(job,),
            evaluation_cases=tuple(SimpleNamespace(scenario=None) for _ in range(cases)),
            eval_seeds=tuple(range(seeds)),
        )
        return list(
            pool.expand(
                "plan.json",
                tmp_path / f"out_{cases}_{seeds}",
                "manifest.json",
                "dev",
                600.0,
                local=True,
            )
        )

    one = tasks_for(1, 1)[0]
    nine = tasks_for(3, 3)[0]
    assert one.kind == "eval_learned" and one.eval_cells == 1
    assert nine.kind == "eval_learned" and nine.eval_cells == 9
    assert "obs=flat_mean" in one.profile_tags
    assert "ddv=ddv1" in one.profile_tags
    assert "cells=c1" in one.profile_tags
    assert "cells=c5p" in nine.profile_tags
    assert pool._profile_key(one) != pool._profile_key(nine)
    assert pool.estimate(one, {})[0] == 3200
    assert pool.estimate(nine, {})[0] == 4200


def test_drain_allows_light_backfill_and_blocks_rivals(tmp_path, monkeypatch):
    memory = {
        "holder": 3000,
        "gate": 100,
        "large": 5000,
        "medium": 2200,
        "light": 1000,
        "slow": 500,
    }
    wall = {
        "holder": 200.0,
        "gate": 130.0,
        "large": 10.0,
        "medium": 10.0,
        "light": 5.0,
        "slow": 121.0,
    }
    monkeypatch.setattr(pool, "capacity", lambda: (4, 8000))
    monkeypatch.setattr(pool, "working_set", lambda: 0)
    monkeypatch.setattr(pool, "_oom_kill_count", lambda: 0)
    monkeypatch.setattr(pool, "_process_groups", lambda wanted=None: {})
    monkeypatch.setattr(
        pool, "estimate", lambda task, profiles: (memory[task.key], wall[task.key])
    )
    tick = [0]
    monkeypatch.setattr(pool.time, "monotonic", lambda: float(tick[0]))
    monkeypatch.setattr(pool.time, "sleep", lambda _: tick.__setitem__(0, tick[0] + 1))
    launched = []

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 10000 + len(launched)
            self.started = tick[0]
            self.name = Path(kwargs["stdout"].name).stem
            launched.append((tick[0], self.name))

        def poll(self):
            return 0 if tick[0] - self.started >= wall[self.name] else None

    monkeypatch.setattr(pool.subprocess, "Popen", Process)
    tasks = [
        _task(tmp_path, "holder", priority=0),
        _task(tmp_path, "gate", priority=0),
        _task(tmp_path, "large", priority=1),
        _task(tmp_path, "medium", priority=1, deps=("gate",)),
        _task(tmp_path, "light", priority=1, deps=("gate",)),
        _task(tmp_path, "slow", priority=1, deps=("gate",)),
    ]
    assert pool.run(tasks, tmp_path, max_active=4) == 0
    starts = {}
    for when, name in launched:
        starts.setdefault(name, when)
    assert set(starts) == set(memory)
    assert starts["light"] < 200
    assert starts["medium"] >= 200
    assert starts["slow"] >= 200
    assert starts["light"] < starts["medium"]


def test_frozen_cache_environment_by_channel_and_part(tmp_path, monkeypatch):
    from leo_fast import experiment_runner as er

    @dataclass(frozen=True)
    class _Plan:
        jobs: tuple
        source_commit: str = "a" * 40
        evaluation_workers: int = 1

    class Stop(Exception):
        pass

    captured = {}
    monkeypatch.setattr(er, "_load_json", lambda path: {})
    monkeypatch.setattr(
        er, "parse_plan", lambda raw: _Plan(jobs=(SimpleNamespace(kind="analytic"),))
    )
    monkeypatch.setattr(er, "_force_single_thread_environment", lambda: None)

    def stop(*args, **kwargs):
        captured["cache"] = os.environ.get("LEO_FROZEN_CACHE")
        captured["stage_log"] = os.environ.get("LEO_STAGE_LOG")
        raise Stop

    monkeypatch.setattr(er, "_source_manifest_provenance", stop)
    monkeypatch.setenv("LEO_CPU_POOL", "1")
    monkeypatch.delenv("LEO_PROFILE_REPLAY", raising=False)
    monkeypatch.setenv("LEO_STAGE_LOG", "0")
    output = tmp_path / "run" / "out"
    default_cache = str(tmp_path / ".frozen_inputs")

    def run_case(channel, part, explicit):
        if explicit is None:
            monkeypatch.delenv("LEO_FROZEN_CACHE", raising=False)
        else:
            monkeypatch.setenv("LEO_FROZEN_CACHE", explicit)
        captured.clear()
        with pytest.raises(Stop):
            pool.worker(
                "plan.json", output, "manifest.json", channel, 0, "recipe", part
            )
        return captured["cache"]

    assert run_case("dev", "frozen_eval", None) == default_cache
    assert run_case("dev", "frozen_eval", "/explicit/cache") == "/explicit/cache"
    assert run_case("canonical", "frozen_eval", "/explicit/cache") is None
    assert run_case("canonical", "0", "/explicit/cache") is None
    assert run_case("dev", "0", "/explicit/cache") == "/explicit/cache"
    monkeypatch.setenv("LEO_PROFILE_REPLAY", "1")
    assert run_case("dev", "0", None) == default_cache


def test_oom_bucket_backoff_raises_sibling_floor(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pool, "capacity", lambda: (2, 650))
    monkeypatch.setattr(pool, "working_set", lambda: 0)
    monkeypatch.setattr(pool, "_process_groups", lambda wanted=None: {})
    monkeypatch.setattr(pool, "estimate", lambda task, profiles: (100, 1.0))
    monkeypatch.setattr(pool.time, "sleep", lambda _: None)
    readings = iter([0, 1])
    monkeypatch.setattr(pool, "_oom_kill_count", lambda: next(readings, 1))
    launched = []

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 10000 + len(launched)
            self.name = Path(kwargs["stdout"].name).stem
            launched.append(self.name)

        def poll(self):
            return -9 if self.name == "a" else 0

    monkeypatch.setattr(pool.subprocess, "Popen", Process)
    first = _task(tmp_path, "a", "analytic", scale=288, packets=1000, timeout=30.0)
    sibling = _task(tmp_path, "b", "analytic", scale=288, packets=1000, timeout=30.0)
    assert pool._profile_key(first) == pool._profile_key(sibling)
    assert pool.run([first, sibling], tmp_path, max_active=2) == 1
    assert launched == ["a"]
    assert "POOL RESOURCE BLOCK" in capsys.readouterr().out


def test_frozen_eval_cache_atomic_and_checksum_fail_closed(tmp_path):
    from leo_fast import evaluation_inputs as cache, experiment_runner as er, scenarios

    spec = er.JobSpec(
        kind="frozen_eval",
        cohort="ddqn_mlp",
        scenario="S1_gravity_corridor",
        scale="tier1_66",
        seed=601,
        overrides={"duration_s": 1.0, "warmup_s": 0.1, "load_mbps": 20.0},
    )
    root = tmp_path / "cache"

    def read():
        return cache.frozen_inputs(er, spec, 101, scenarios, "a" * 40, root)

    _, _, cold = read()
    _, _, warm = read()
    assert isinstance(warm["arrivals"], cache.Packed)
    assert er._input_sha256(cold) == er._input_sha256(warm)
    path, = [p for p in root.iterdir() if not p.suffix]
    raw = bytearray(path.read_bytes())
    raw[-33] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum"):
        read()


def test_frozen_cache_relative_single_level_output(tmp_path, monkeypatch):
    from leo_fast import experiment_runner as er

    @dataclass(frozen=True)
    class _Plan:
        jobs: tuple
        source_commit: str = "a" * 40
        evaluation_workers: int = 1

    class Stop(Exception):
        pass

    captured = {}
    monkeypatch.setattr(er, "_load_json", lambda path: {})
    monkeypatch.setattr(
        er, "parse_plan", lambda raw: _Plan(jobs=(SimpleNamespace(kind="analytic"),))
    )
    monkeypatch.setattr(er, "_force_single_thread_environment", lambda: None)

    def stop(*args, **kwargs):
        captured["cache"] = os.environ.get("LEO_FROZEN_CACHE")
        raise Stop

    monkeypatch.setattr(er, "_source_manifest_provenance", stop)
    monkeypatch.setenv("LEO_CPU_POOL", "1")
    monkeypatch.delenv("LEO_PROFILE_REPLAY", raising=False)
    monkeypatch.delenv("LEO_FROZEN_CACHE", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Stop):
        pool.worker(
            "plan.json", "out", "manifest.json", "dev", 0, "recipe", "frozen_eval"
        )
    expected = (tmp_path / "out").resolve().parents[1] / ".frozen_inputs"
    assert captured["cache"] == str(expected)


def test_fine_analytic_drops_stale_broad_prior_after_two_samples(tmp_path):
    broad_key = "analytic|1584|1m_5m"
    task = _task(
        tmp_path,
        "tle_a2",
        "analytic",
        scale=1584,
        workload="ddv:S1_gravity_corridor:default:2175000",
        profile_tags="ddv=ddv1",
    )
    fine_key = pool._profile_key(task)
    stale_broad = {broad_key: {"peak_rss_mib": [4094] * 20, "wall_s": [300.0] * 20}}
    # 1 fine sample keeps conservative broad floor
    one_mem, _ = pool.estimate(task, {**stale_broad, fine_key: {"peak_rss_mib": [1100], "wall_s": [120.0]}})
    assert one_mem >= 4700
    # 2 fine samples trust real sparse-cache RSS instead of locking 3-seed buckets at 4709 MiB
    two_mem, _ = pool.estimate(task, {**stale_broad, fine_key: {"peak_rss_mib": [1100, 1120], "wall_s": [120.0, 125.0]}})
    assert two_mem == 1288
