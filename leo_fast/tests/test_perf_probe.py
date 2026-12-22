"""CPU-only unit tests for the perf probe."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
import weakref

import pytest


_HAS_TORCH = importlib.util.find_spec("torch") is not None
torch_required = pytest.mark.skipif(
    not _HAS_TORCH,
    reason="Torch evidence unavailable: torch is absent from this interpreter",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _native_core_compatible() -> bool:
    try:
        import _leo_core
    except ImportError:
        return False
    control_cls = getattr(_leo_core, "ControlConfig", None)
    if control_cls is None or not hasattr(_leo_core, "Simulation"):
        return False
    control = control_cls()
    return hasattr(control, "enable_ddv") and hasattr(control, "extra_aoi_lag_s")


def _ensure_native_core() -> bool:
    if "_leo_core" in sys.modules:
        return _native_core_compatible()
    try:
        import _leo_core  # noqa: F401
    except ImportError:
        pass
    else:
        if _native_core_compatible():
            return True
        sys.modules.pop("_leo_core", None)
    from importlib.machinery import EXTENSION_SUFFIXES

    for root in (_REPO_ROOT, *_REPO_ROOT.parents):
        for relative in (
            "out/build-release/python",
            "out/cpp20-v21-release/python",
            "out/v21-release/python",
        ):
            directory = root / relative
            if not directory.is_dir():
                continue
            for suffix in EXTENSION_SUFFIXES:
                candidate = directory / f"_leo_core{suffix}"
                if not candidate.is_file():
                    continue
                spec = importlib.util.spec_from_file_location("_leo_core", candidate)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                sys.modules["_leo_core"] = module
                try:
                    spec.loader.exec_module(module)
                except (ImportError, OSError):
                    sys.modules.pop("_leo_core", None)
                    continue
                if _native_core_compatible():
                    return True
                sys.modules.pop("_leo_core", None)
    return False


def _native_subprocess_environment() -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(_REPO_ROOT)]
    core = sys.modules.get("_leo_core")
    core_file = getattr(core, "__file__", None) if core is not None else None
    if core_file:
        paths.append(str(Path(core_file).resolve().parent))
    existing = env.get("PYTHONPATH")
    if existing:
        paths.extend(part for part in existing.split(os.pathsep) if part)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    return env


def test_peak_rss_mb_is_positive_and_reasonable():
    from leo_fast.perf_probe import peak_rss_mb

    value = peak_rss_mb()
    assert isinstance(value, float)
    assert math.isfinite(value)
    assert 1.0 < value < 1024 * 1024


def test_profile_eval_case_light_scenario():
    if not _ensure_native_core():
        pytest.skip("native _leo_core extension is not available")
    from leo_fast.perf_probe import EVAL_STAGES, profile_eval_case

    report = profile_eval_case(
        scenario="S1_gravity_corridor",
        scale="tier1_66",
        routing="shortest_delay",
        overrides={"duration_s": 0.5, "warmup_s": 0.1, "load_mbps": 20.0},
        repeats=2,
        seed=101,
    )
    assert report["repeats"] == 2
    runs = report["runs"]
    assert len(runs) == 2
    pids = {run["pid"] for run in runs}
    assert len(pids) == 2
    assert os.getpid() not in pids
    for run in runs:
        assert run["conservation_ok"] is True
        assert run["emitted_packets"] > 0
        assert run["processed_events"] > 0
        assert run["events_per_s"] >= 0.0
        assert run["packets_per_s"] >= 0.0
        assert run["peak_rss_mb"] > 1.0
        for stage in EVAL_STAGES:
            assert run[stage] >= 0.0
        assert run["total_s"] >= sum(run[stage] for stage in EVAL_STAGES)
    stages = report["summary"]["stages"]
    assert set(stages) == set(EVAL_STAGES)
    assert sum(stage["share_pct"] for stage in stages.values()) == pytest.approx(
        100.0, abs=1e-6
    )
    for stats in stages.values():
        assert stats["min_s"] <= stats["median_s"] <= stats["max_s"]
        assert stats["share_pct"] >= 0.0
    assert report["summary"]["peak_rss_mb"] > 1.0
    assert report["summary"]["est_max_workers_60gib"] >= 1


@torch_required
def test_profile_rl_train_zero_semantic_drift():
    if not _ensure_native_core():
        pytest.skip("native _leo_core extension is not available")
    import torch

    from leo_fast.perf_probe import RL_STAGES, _prepare_rl_case, profile_rl_train
    from leo_fast.runner import create_simulation, train_until_done
    from leo_fast.trainer import PyTorchDDQNTrainer

    torch.set_num_threads(1)
    report = profile_rl_train(
        scale="tier1_66",
        duration_s=0.5,
        episodes=1,
        repeats=1,
        seed=601,
        observation="edge_tree",
    )
    assert report["repeats"] == 1
    assert len(report["runs"]) == 1
    wrapped = report["runs"][0]
    assert wrapped["emitted_packets"] > 0
    assert wrapped["conservation_ok"] is True
    assert wrapped["peak_rss_mb"] > 1.0
    for stage in RL_STAGES:
        assert wrapped[stage] >= 0.0
    assert wrapped["total_s"] >= 0.0
    assert wrapped["trainer_step_s"] == wrapped["torch_update_s"]
    assert report["summary"]["est_max_workers_60gib"] >= 1

    setup = _prepare_rl_case(
        scale="tier1_66", duration_s=0.5, seed=601, observation="edge_tree"
    )
    bundle = setup["bundle"]
    simulation = create_simulation(
        setup["config"],
        setup["cells"],
        setup["arrivals"],
        setup["outages"],
        ephemeris=bundle.ephemeris,
        topology=bundle.topology,
        flow_classes=setup["flow_classes"],
    )
    trainer = PyTorchDDQNTrainer(setup["config"], device="cpu")
    summary = train_until_done(simulation, trainer)
    ledger = summary["ledger"]
    direct_emitted = int(ledger["emitted_packets"])
    direct_delivered = int(ledger["packets"][0])
    direct_delivery_pct = (
        100.0 * direct_delivered / direct_emitted if direct_emitted > 0 else 0.0
    )
    assert wrapped["emitted_packets"] == direct_emitted
    assert wrapped["delivery_pct"] == direct_delivery_pct


def test_cli_smoke_json_and_markdown(tmp_path):
    if not _ensure_native_core():
        pytest.skip("native _leo_core extension is not available")
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    command = [
        sys.executable,
        "-m",
        "leo_fast.perf_probe",
        "--mode",
        "eval",
        "--scale",
        "tier1_66",
        "--repeats",
        "1",
        "--duration-s",
        "0.5",
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
    ]
    completed = subprocess.run(
        command,
        cwd=_REPO_ROOT,
        env=_native_subprocess_environment(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert out_json.is_file()
    assert out_md.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "eval"
    assert data["scale"] == "tier1_66"
    assert data["repeats"] == 1
    assert data["eval"] is not None
    assert data["train"] is None
    eval_report = data["eval"]
    assert len(eval_report["runs"]) == 1
    summary = eval_report["summary"]
    for key in ("stages", "total_s", "peak_rss_mb", "est_max_workers_60gib"):
        assert key in summary
    run = eval_report["runs"][0]
    for stage in ("scenario_build_s", "sim_create_s", "sim_run_s", "finalize_s"):
        assert stage in run
        assert stage in summary["stages"]
    markdown = out_md.read_text(encoding="utf-8")
    assert "scenario_build_s" in markdown
    assert "峰值 RSS" in markdown
    assert "并发" in markdown


def test_pathlike_overrides_and_parent_env_isolation(monkeypatch, tmp_path):
    from leo_fast import perf_probe

    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "gpu-sentinel")
    captured: list[tuple[dict, dict]] = []

    def fake_subprocess_run(command, *, input, text, capture_output, env, check):
        assert os.environ["OMP_NUM_THREADS"] == "7"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "gpu-sentinel"
        assert env["OMP_NUM_THREADS"] == "1"
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        # Mirror real text-mode subprocess stdin encoding (rejects unescaped surrogates).
        input.encode("utf-8", errors="strict")
        parsed = json.loads(input)
        captured.append((parsed, dict(env)))
        worker_out = {
            "repeat": parsed["repeat"],
            "pid": 99900 + parsed["repeat"],
            "scenario_build_s": 0.01,
            "sim_create_s": 0.01,
            "sim_run_s": 0.02,
            "finalize_s": 0.01,
            "total_s": 0.05,
            "emitted_packets": 10,
            "delivered_packets": 10,
            "processed_events": 100,
            "events_per_s": 2000.0,
            "packets_per_s": 200.0,
            "delivery_pct": 100.0,
            "conservation_ok": True,
            "peak_rss_mb": 64.0,
        }
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=f"{perf_probe._WORKER_RESULT_PREFIX}{json.dumps(worker_out)}\n",
            stderr="",
        )

    real_subprocess_run = subprocess.run
    monkeypatch.setattr(perf_probe.subprocess, "run", fake_subprocess_run)

    class BytesPath(os.PathLike):
        def __fspath__(self) -> bytes:
            return b"cities_bytes.csv"

    class NonUtf8BytesPath(os.PathLike):
        def __fspath__(self) -> bytes:
            return b"cities_\xff.csv"

    cities_path = tmp_path / "cities.csv"
    cities_path.write_text("id\n", encoding="utf-8")
    with os.scandir(tmp_path) as it:
        dir_entry = next(it)

    report = perf_probe.profile_eval_case(
        scenario="S1_gravity_corridor",
        scale="tier1_66",
        routing="shortest_delay",
        overrides={
            "cities_csv": cities_path,
            "bytes_path": BytesPath(),
            "non_utf8_path": NonUtf8BytesPath(),
            "dir_entry": dir_entry,
            "nested": {"path": tmp_path},
        },
        config_overrides={
            "extra_path": BytesPath(),
            "non_utf8_path": NonUtf8BytesPath(),
            "dir_entry": dir_entry,
        },
        repeats=1,
        seed=101,
    )
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "gpu-sentinel"
    assert len(captured) == 1
    assert captured[0][0]["overrides"]["cities_csv"] == str(cities_path)
    assert captured[0][0]["overrides"]["bytes_path"] == "cities_bytes.csv"
    assert os.fsencode(captured[0][0]["overrides"]["non_utf8_path"]) == b"cities_\xff.csv"
    assert captured[0][0]["overrides"]["dir_entry"] == os.fsdecode(dir_entry)
    assert captured[0][0]["overrides"]["nested"]["path"] == str(tmp_path)
    assert captured[0][0]["config_overrides"]["extra_path"] == "cities_bytes.csv"
    assert (
        os.fsencode(captured[0][0]["config_overrides"]["non_utf8_path"])
        == b"cities_\xff.csv"
    )
    assert captured[0][0]["config_overrides"]["dir_entry"] == os.fsdecode(dir_entry)
    assert report["overrides"]["cities_csv"] == str(cities_path)
    assert report["overrides"]["bytes_path"] == "cities_bytes.csv"
    assert os.fsencode(report["overrides"]["non_utf8_path"]) == b"cities_\xff.csv"
    assert report["config_overrides"]["dir_entry"] == os.fsdecode(dir_entry)

    # Also verify real subprocess stdin/stdout encoding round-trips non-UTF-8 byte paths.
    encoded = json.dumps(
        perf_probe._serialize_payload({"p": NonUtf8BytesPath()}), ensure_ascii=True
    )
    sub = real_subprocess_run(
        [
            sys.executable,
            "-B",
            "-c",
            "import json, sys; data = json.loads(sys.stdin.read()); "
            "print(json.dumps(data, ensure_ascii=True))",
        ],
        input=encoded,
        text=True,
        capture_output=True,
        check=True,
    )
    roundtripped = json.loads(sub.stdout)
    assert os.fsencode(roundtripped["p"]) == b"cities_\xff.csv"


def test_profile_rl_worker_releases_previous_simulation_between_episodes(monkeypatch):
    from leo_fast import perf_probe, runner, trainer as trainer_mod

    live_sims: list[weakref.ReferenceType] = []
    max_live_at_create = 0

    class FakeSim:
        pass

    class FakeTrainer:
        def __init__(self, config, device="cpu"):
            self.config = config
            self.device = device

    def fake_prepare_rl_case(**kwargs):
        return {
            "bundle": types.SimpleNamespace(ephemeris=None, topology=None),
            "config": {"duration_s": 0.5},
            "cells": [],
            "arrivals": [{"bits": 12000}],
            "outages": [],
            "flow_classes": [],
        }

    def fake_create_simulation(*args, **kwargs):
        nonlocal max_live_at_create
        sim = FakeSim()
        live_sims.append(weakref.ref(sim))
        current_live = sum(1 for ref in live_sims if ref() is not None)
        max_live_at_create = max(max_live_at_create, current_live)
        return sim

    def fake_train_until_done(sim, trainer_obj):
        return {
            "ledger": {
                "emitted_packets": 1,
                "emitted_bits": 12000,
                "packets": [1, 0, 0, 0, 0, 0, 0],
                "bits": [12000, 0, 0, 0, 0, 0, 0],
            },
            "processed_events": 10,
        }

    monkeypatch.setattr(perf_probe, "_configure_cpu_only", lambda **kw: None)
    monkeypatch.setattr(perf_probe, "_prepare_rl_case", fake_prepare_rl_case)
    monkeypatch.setattr(runner, "create_simulation", fake_create_simulation)
    monkeypatch.setattr(runner, "train_until_done", fake_train_until_done)
    monkeypatch.setattr(trainer_mod, "PyTorchDDQNTrainer", FakeTrainer)

    result = perf_probe._profile_rl_worker(
        {
            "scale": "tier1_66",
            "duration_s": 0.5,
            "episodes": 3,
            "seed": 601,
            "observation": "edge_tree",
            "repeat": 0,
        }
    )
    assert result["emitted_packets"] == 3
    assert result["conservation_ok"] is True
    assert len(live_sims) == 3
    assert max_live_at_create == 1
    assert all(ref() is None for ref in live_sims)
