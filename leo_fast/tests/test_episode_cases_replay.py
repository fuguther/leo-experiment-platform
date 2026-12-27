"""PR #102 episode_cases replay persistence, update cap, and receipt tests."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import pytest

from leo_fast import experiment_runner as er
from leo_fast import runner as native_runner


def _commit() -> str:
    root = Path(__file__).resolve().parents[2]
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


@pytest.fixture
def source_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = Path(__file__).resolve().parents[2].resolve()
    runner = Path(er.__file__).resolve()
    test_file = Path(__file__).resolve()
    native_path = tmp_path / "fake_leo_core.py"
    native_path.write_text("FAKE_NATIVE = True\n", encoding="utf-8")
    native = types.ModuleType("_leo_core")
    native.__file__ = str(native_path)
    monkeypatch.setitem(sys.modules, "_leo_core", native)
    source_paths = [root / path for path in er.REQUIRED_SOURCE_MANIFEST_PATHS]
    source_paths.extend([runner, test_file])
    source_files = {
        path.resolve().relative_to(root).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }
    manifest = {
        "schema_version": er.SOURCE_MANIFEST_SCHEMA,
        "source_commit": _commit(),
        "base_commit": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD^"], text=True
        ).strip(),
        "source_root": str(root),
        "source_files": source_files,
        "native_binding": {
            "module": "_leo_core",
            "path": str(native_path),
            "sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        },
        "trust_semantics": er.TRUST_SEMANTICS,
    }
    path = tmp_path / "source-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@dataclasses.dataclass(frozen=True)
class FakeArrival:
    emit_time_s: float
    src_cell: int
    dst_cell: int
    bits: int
    flow_id: int

    def as_mapping(self) -> dict[str, int | float]:
        return {
            "emit_time_s": self.emit_time_s,
            "src_cell": self.src_cell,
            "dst_cell": self.dst_cell,
            "bits": self.bits,
            "flow_id": self.flow_id,
        }


@dataclasses.dataclass(frozen=True)
class FakeBundle:
    name: str
    scale: str
    seed: int
    config: dict[str, Any]
    cells: tuple[dict[str, float], ...]
    arrivals: tuple[tuple[float, int, int, int, int], ...]
    outages: tuple[Any, ...] = ()
    ephemeris: Any = None
    topology: Any = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


class FakeScenarioAPI:
    def __init__(self):
        self.__file__ = str(Path(__file__).resolve())
        self.calls: list[tuple[str, str, int]] = []

    def build_scenario(self, name, scale="tier1_66", seed=7, **overrides):
        self.calls.append((name, scale, seed))
        config = {
            "duration_s": float(overrides.get("duration_s", 0.2)),
            "seed": seed,
            "routing": "learned",
            "learning": {
                "mode": "off",
                "batch_size": 4,
                "model": {
                    "scope": "shared",
                    "observation": "flat_mean",
                    "hidden1": 8,
                    "hidden2": 8,
                    "gat_hidden": 8,
                    "gat_heads": 2,
                },
            },
        }
        arrivals = tuple(
            FakeArrival(0.01 * index, 0, 1, 100, index) for index in range(2)
        )
        return FakeBundle(name, scale, seed, config, ({"lat_deg": 0.0, "lon_deg": 0.0},
                                                     {"lat_deg": 0.0, "lon_deg": 1.0}),
                          arrivals, metadata={"arm": "default"})

    def __call__(self, *args, **kwargs):
        return self.build_scenario(*args, **kwargs)


@dataclasses.dataclass
class FakeTrainer:
    trainer_id: int
    episode_calls: int = 0
    train_counts: list[int] = dataclasses.field(default_factory=lambda: [0])

    def save_checkpoint(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "trainer_id": self.trainer_id,
                    "episode_calls": self.episode_calls,
                    "train_calls": list(self.train_counts),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )


@dataclasses.dataclass
class FakeSimulation:
    simulation_id: int
    seed: int
    arrivals: tuple[Any, ...]
    carried_rows: int = 0
    adopted_from: int | None = None
    replay_span_s: float = 0.0

    def adopt_replay_from(self, previous: "FakeSimulation") -> None:
        self.adopted_from = previous.simulation_id
        self.carried_rows = previous.carried_rows
        self.replay_span_s = previous.replay_span_s


class FakeRunnerAPI:
    def __init__(self):
        self.__file__ = str(Path(__file__).resolve())
        self.trainers: list[FakeTrainer] = []
        self.simulations: list[FakeSimulation] = []
        self.training_trainer_ids: list[int] = []
        self.run_policy_calls: list[dict[str, Any]] = []
        api = self

        class TrainingRunner:
            def __init__(self, config, cells, arrivals, outages=(), *,
                         device="cpu", ephemeris=None, topology=None):
                self.config = copy.deepcopy(config)
                self.trainer = FakeTrainer(len(api.trainers))
                api.trainers.append(self.trainer)
                self.simulation = api.create_simulation(
                    config, cells, arrivals, outages,
                    ephemeris=ephemeris, topology=topology,
                )

            def run(self, *, batch_size=None, train_metrics_callback=None,
                    max_grad_updates_per_episode=0):
                return api.train_until_done(
                    self.simulation, self.trainer, batch_size=batch_size,
                    train_metrics_callback=train_metrics_callback,
                    max_grad_updates_per_episode=max_grad_updates_per_episode,
                )

        self.TrainingRunner = TrainingRunner

    def create_simulation(self, config, cells, arrivals, outages=(),
                          *, ephemeris=None, topology=None):
        simulation = FakeSimulation(
            len(self.simulations), int(config["seed"]), tuple(arrivals)
        )
        simulation.replay_span_s = 0.25
        self.simulations.append(simulation)
        return simulation

    def train_until_done(self, simulation, trainer, *, batch_size=None,
                         train_metrics_callback=None,
                         max_grad_updates_per_episode=0, **kwargs):
        self.training_trainer_ids.append(trainer.trainer_id)
        trainer.episode_calls += 1
        updates = 4
        if max_grad_updates_per_episode > 0:
            updates = min(updates, max_grad_updates_per_episode)
        trainer.train_counts[0] += updates
        for index in range(updates):
            metrics = {
                "loss": 0.5 - index * 0.01,
                "q_loss": 0.4 - index * 0.01,
                "q_mean": 0.1,
                "q_max": 0.2,
                "entropy": 0.3,
                "lam": 0.1,
                "alpha": 0.2,
                "cvar_est": 0.05,
            }
            if train_metrics_callback is not None:
                train_metrics_callback(metrics)
        count = len(simulation.arrivals)
        bits = sum(int(row["bits"]) if isinstance(row, dict) else int(row[3]) for row in simulation.arrivals)
        carried_rows = simulation.carried_rows
        simulation.carried_rows = carried_rows + 2
        simulation.replay_span_s = max(simulation.replay_span_s, 0.3)
        return {
            "end_s": 0.2,
            "training_batches": updates,
            "transitions": 16,
            "replay_stored_rows": simulation.carried_rows,
            "replay_span_s": simulation.replay_span_s,
            "mean_delay_s": 0.02,
            "p95_delay_s": 0.03,
            "p99_delay_s": 0.04,
            "max_delay_s": 0.05,
            "steady_delivery_rate": 0.75,
            "filtered_delay_s": 0.03,
            "cvar_delay_s": 0.04,
            "goodput_bps": 1_000_000.0,
            "reordering_rate": 0.01,
            "ledger": {
                "emitted_packets": count,
                "emitted_bits": bits,
                "packets": [count],
                "bits": [bits],
            },
            "control": {},
        }

    def run_policy(self, config, cells, arrivals, outages=(), *,
                   device="cpu", ephemeris=None, topology=None,
                   batch_size=None, checkpoint=None):
        self.run_policy_calls.append(
            {"config": copy.deepcopy(config), "checkpoint": checkpoint}
        )
        count = len(arrivals)
        bits = sum(int(row["bits"]) if isinstance(row, dict) else int(row[3]) for row in arrivals)
        return {
            "end_s": 0.2,
            "training_batches": 0,
            "transitions": 0,
            "steady_delivery_rate": 0.75,
            "filtered_delay_s": 0.03,
            "cvar_delay_s": 0.04,
            "goodput_bps": 1_000_000.0,
            "reordering_rate": 0.01,
            "ledger": {
                "emitted_packets": count,
                "emitted_bits": bits,
                "packets": [count],
                "bits": [bits],
            },
            "control": {},
        }


def _plan(*, max_episodes: int, max_grad_updates: int = 0,
          with_cases: bool = True, scale_override: str | None = None):
    job = {
        "kind": "train",
        "cohort": "ddqn_mlp",
        "scenario": "S1_gravity_corridor",
        "scale": "tier1_66",
        "seed": 11,
        "arm": "default",
        "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
        "config_overrides": {
            "routing": "learned",
            "learning": {
                "mode": "train",
                "batch_size": 4,
                "reward": {"kind": "delivery_prob"},
                "survival_kappa_per_s": 1.0,
                "replay_insert_stride": 5,
                "externality_price_per_s": 0.0,
                "externality_horizon_s": 0.05,
                "model": {
                    "scope": "shared",
                    "observation": "flat_mean",
                    "hidden1": 8,
                    "hidden2": 8,
                    "gat_hidden": 8,
                    "gat_heads": 2,
                },
            },
        },
        "device": "cpu",
    }
    if with_cases:
        job["episode_cases"] = [
            {
                "name": name,
                "scenario": "S6_outage_resilience",
                "scale": scale_override or "tier1_66",
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {},
            }
            for name in ("regime_a", "regime_b", "regime_c")
        ]
    return {
        "schema_version": er.PLAN_SCHEMA,
        "name": "pr102-episode-replay",
        "source_commit": _commit(),
        "jobs": [job],
        "train_seeds": [11],
        "validation_seeds": [71],
        "eval_seeds": [101],
        "training": {
            "max_episodes": max_episodes,
            "validation_every": 10,
            "min_episodes": max_episodes,
            "patience": 0,
            "min_delta": 0.0,
            "stopping_metric": "steady_delivery_rate",
            "stopping_direction": "higher",
            "batch_size": 4,
            "max_grad_updates_per_episode": max_grad_updates,
        },
        "ood": {
            "scenario": "S6_outage_resilience",
            "scale": "tier1_66",
            "arm": "default",
            "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
            "config_overrides": {},
        },
        "metadata": {"purpose": "unit-test"},
    }


def _execute(job: dict[str, Any], source_manifest: Path) -> dict[str, Any]:
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()

    def executor(payload: dict[str, Any]) -> dict[str, Any]:
        return er._execute_job(
            payload, runner_api=runner_api, scenario_api=scenario_api
        )

    result = er.run_experiment(
        job,
        job_tmp := Path(source_manifest).parent / "batch",
        workers=1,
        executor=executor,
        source_manifest=source_manifest,
    )
    return result


def test_episode_cases_order_drift_and_replay_receipts(tmp_path, source_manifest):
    result = _execute(_plan(max_episodes=4), source_manifest)
    assert result["status"] == "success", result["failures"][0].get("traceback")
    receipt = result["receipts"][0]
    episodes = receipt["episodes"]
    assert [episode.get("case", {}).get("name") for episode in episodes] == [
        None, "regime_a", "regime_b", "regime_c"
    ]
    for episode in episodes:
        for key in (
            "survival_kappa_per_s", "replay_insert_stride", "replay_rows",
            "replay_span_s", "grad_updates_this_episode",
        ):
            assert key in episode, f"missing receipt field {key}"
        assert episode["survival_kappa_per_s"] == pytest.approx(1.0)
        assert episode["replay_insert_stride"] == 5
        assert episode["replay_rows"] > 0
        assert episode["replay_span_s"] >= 0.25
    rows = [episode["replay_rows"] for episode in episodes]
    assert rows == sorted(rows) and len(set(rows)) == len(rows)
    training = receipt["training"]
    assert training["survival_kappa_per_s"] == pytest.approx(1.0)
    assert training["replay_insert_stride"] == 5
    assert training["replay_rows"] == rows[-1]
    assert training["settings"].get("max_grad_updates_per_episode", 0) == 0


def test_episode_cases_learning_and_scale_drift_rejected(source_manifest):
    raw = _plan(max_episodes=2)
    raw["jobs"][0]["episode_cases"][0]["config_overrides"] = {"learning": {"mode": "frozen"}}
    with pytest.raises(er.PlanError, match="vary the environment"):
        er.parse_plan(raw)
    scaled = _execute(
        _plan(max_episodes=2, scale_override="tier1p5_288"), source_manifest
    )
    assert scaled["status"] == "failed"
    failure = scaled["failures"][0]
    assert failure["error_kind"] == "PlanError"
    assert "episode_cases must preserve training scale and learning settings" in failure["traceback"]


def test_max_grad_updates_per_episode_cap_no_carryover(tmp_path, source_manifest):
    result = _execute(
        _plan(max_episodes=2, max_grad_updates=2), source_manifest
    )
    assert result["status"] == "success", result["failures"][0].get("traceback")
    receipt = result["receipts"][0]
    assert all(
        episode["grad_updates_this_episode"] == 2
        for episode in receipt["episodes"]
    )
    assert receipt["training"]["settings"]["max_grad_updates_per_episode"] == 2
    # The next episode starts from a fresh cap budget, never consuming carryover.
    assert receipt["training"]["grad_updates_this_episode"] == 2

    with pytest.raises(er.PlanError, match="max_grad_updates_per_episode"):
        er.parse_plan(_plan(max_episodes=1, max_grad_updates=-1))


class _ReadySimulation:
    def __init__(self, triggers: int):
        self.remaining = triggers
        self.pending = 0
        self.sampled = 0
        self.synced = 0

    def done(self) -> bool:
        return self.remaining == 0 and self.pending == 0

    def run_until_train_ready(self):
        if self.pending == 0 and self.remaining > 0:
            self.remaining -= 1
            self.pending = 1
            return [0]
        return []

    def sample_replay(self, agent, count):
        self.pending -= 1
        self.sampled += 1
        return {}

    def sync_weights(self, weights, sat_ids=()):
        self.synced += 1

    def finalize(self):
        return {"ok": True}


class _CountingTrainer:
    mode = "train"
    scope = "shared"
    batch_size = 1
    survival_kappa = 0.0
    config = {"learning": {"replay_insert_stride": 1}}

    def __init__(self):
        self.calls = 0

    def train_step_metrics(self, batch, agent=0, *, materialize=True):
        self.calls += 1
        return {"loss": 0.1}

    def export_flat_weights(self):
        return None


def test_native_train_until_done_cap_drains_ready_batches():
    simulation = _ReadySimulation(6)
    trainer = _CountingTrainer()
    metrics = []
    summary = native_runner.train_until_done(
        simulation, trainer, train_metrics_callback=metrics.append,
        max_grad_updates_per_episode=2,
    )
    assert summary == {"ok": True}
    assert trainer.calls == 2
    assert simulation.sampled == 6
    assert len(metrics) == 2
    assert metrics[-1]["grad_updates_this_episode"] == 2

    unlimited_sim = _ReadySimulation(6)
    unlimited_trainer = _CountingTrainer()
    native_runner.train_until_done(unlimited_sim, unlimited_trainer)
    assert unlimited_trainer.calls == 6
    assert unlimited_sim.sampled == 6
