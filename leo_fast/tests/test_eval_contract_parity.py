"""CPU-only contract tests for eval TTL, packet granularity and frozen evaluation."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
from collections.abc import Mapping
from typing import Any

import pytest

from leo_fast import benchmark_v3, design, experiment_runner as runner
from leo_fast.benchmark_v3 import _validate, _validated_raw


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(_repo_root()), "rev-parse", "HEAD"], text=True
    ).strip()


@pytest.fixture
def source_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _repo_root().resolve()
    test_file = Path(__file__).resolve()
    native_path = tmp_path / "fake_leo_core.py"
    native_path.write_text("FAKE_NATIVE = True\n", encoding="utf-8")
    native = types.ModuleType("_leo_core")
    native.__file__ = str(native_path)
    monkeypatch.setitem(sys.modules, "_leo_core", native)
    source_paths = [root / path for path in runner.REQUIRED_SOURCE_MANIFEST_PATHS]
    source_paths.append(test_file)
    source_files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }
    manifest = {
        "schema_version": runner.SOURCE_MANIFEST_SCHEMA,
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
        "trust_semantics": runner.TRUST_SEMANTICS,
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

    def as_mapping(self) -> dict[str, Any]:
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
    arrivals: tuple[FakeArrival, ...]
    outages: tuple[Any, ...] = ()
    ephemeris: Any = None
    topology: Any = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def variant(self, arm: str) -> "FakeBundle":
        config = copy.deepcopy(self.config)
        config["variant_marker"] = arm
        return dataclasses.replace(
            self, config=config, metadata={**self.metadata, "arm": arm}
        )


class FakeScenarioAPI:
    def __init__(self):
        self.__file__ = str(Path(__file__).resolve())

    def build_scenario(
        self, name: str, scale: str = "tier1_66", seed: int = 7, **overrides: Any
    ) -> FakeBundle:
        config = {
            "duration_s": float(overrides.get("duration_s", 0.1)),
            "seed": seed,
            "routing": overrides.get("routing", "learned"),
            "granularity": "packet",
            "control": {"ttl_s": 10.0, "interval_s": 0.05},
            "learning": {
                "mode": "frozen",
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
            "filtered_fraction": 0.7,
            "cvar_alpha": 0.25,
        }
        arrivals = tuple(
            FakeArrival(0.01 * index, 0, 1, 100, index) for index in range(2)
        )
        return FakeBundle(
            name=name,
            scale=scale,
            seed=seed,
            config=config,
            cells=({"lat_deg": 0.0, "lon_deg": 0.0}, {"lat_deg": 0.0, "lon_deg": 1.0}),
            arrivals=arrivals,
            metadata={"arm": "default", "scenario": name},
        )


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
                    "optimizer": "complete",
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


class FakeRunnerAPI:
    def __init__(self):
        self.__file__ = str(Path(__file__).resolve())
        self.trainers: list[FakeTrainer] = []
        self.simulations: list[FakeSimulation] = []
        self.run_policy_calls: list[dict[str, Any]] = []
        api = self

        class TrainingRunner:
            def __init__(
                self,
                config: dict[str, Any],
                cells: Any,
                arrivals: Any,
                outages: Any = (),
                *,
                device: str = "cpu",
                ephemeris: Any = None,
                topology: Any = None,
            ):
                self.trainer = FakeTrainer(len(api.trainers))
                api.trainers.append(self.trainer)
                self.simulation = api.create_simulation(
                    config,
                    cells,
                    arrivals,
                    outages,
                    ephemeris=ephemeris,
                    topology=topology,
                )

            def run(self, *, batch_size: int | None = None, train_metrics_callback=None):
                return api.train_until_done(
                    self.simulation,
                    self.trainer,
                    batch_size=batch_size,
                    train_metrics_callback=train_metrics_callback,
                )

        self.TrainingRunner = TrainingRunner

    def create_simulation(
        self,
        config: dict[str, Any],
        cells: Any,
        arrivals: Any,
        outages: Any = (),
        *,
        ephemeris: Any = None,
        topology: Any = None,
    ) -> FakeSimulation:
        simulation = FakeSimulation(
            len(self.simulations), int(config["seed"]), tuple(arrivals)
        )
        self.simulations.append(simulation)
        return simulation

    @staticmethod
    def _bits(arrivals: Any) -> int:
        return sum(
            int(row["bits"]) if isinstance(row, Mapping) else int(row[3])
            for row in arrivals
        )

    def train_until_done(
        self,
        simulation: FakeSimulation,
        trainer: FakeTrainer,
        *,
        batch_size: int | None = None,
        train_metrics_callback=None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        trainer.episode_calls += 1
        trainer.train_counts[0] += 4
        for index in range(4):
            if train_metrics_callback is not None:
                train_metrics_callback(
                    {
                        "loss": 0.5 - index * 0.01,
                        "q_loss": 0.4 - index * 0.01,
                        "q_mean": 0.1 + index * 0.01,
                        "q_max": 0.2 + index * 0.02,
                        "entropy": 0.3 + index * 0.01,
                        "lam": 0.1,
                        "alpha": 0.2,
                        "cvar_est": 0.05,
                    }
                )
        count = len(simulation.arrivals)
        bits = self._bits(simulation.arrivals)
        return {
            "end_s": 0.2,
            "training_batches": 4,
            "transitions": 16,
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

    def run_policy(
        self,
        config: dict[str, Any],
        cells: Any,
        arrivals: Any,
        outages: Any = (),
        *,
        device: str = "cpu",
        ephemeris: Any = None,
        topology: Any = None,
        batch_size: int | None = None,
        checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        if config["learning"]["mode"] != "frozen":
            raise AssertionError("checkpoint evaluation must use frozen config")
        if device != "cpu":
            raise AssertionError("checkpoint evaluation must use CPU")
        if checkpoint is None:
            raise AssertionError("checkpoint evaluation requires checkpoint")
        path = Path(checkpoint)
        checkpoint_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.run_policy_calls.append(
            {
                "mode": config["learning"]["mode"],
                "device": device,
                "checkpoint_sha256": checkpoint_sha,
                "seed": config["seed"],
                "granularity": config.get("granularity"),
                "ttl_s": config.get("control", {}).get("ttl_s"),
            }
        )
        count = len(arrivals)
        bits = self._bits(arrivals)
        return {
            "end_s": float(config["duration_s"]),
            "transitions": 0,
            "training_batches": 0,
            "mean_delay_s": 0.02,
            "p95_delay_s": 0.03,
            "p99_delay_s": 0.035,
            "max_delay_s": 0.04,
            "steady_delivery_rate": 0.80,
            "filtered_delay_s": 0.025,
            "cvar_delay_s": 0.035,
            "goodput_bps": 900_000.0,
            "reordering_rate": 0.02,
            "ledger": {
                "emitted_packets": count,
                "emitted_bits": bits,
                "packets": [count],
                "bits": [bits],
            },
            "control": {},
        }


def _executor(runner_api: FakeRunnerAPI, scenario_api: FakeScenarioAPI):
    def execute(payload: dict[str, Any]) -> dict[str, Any]:
        return runner._execute_job(
            payload, runner_api=runner_api, scenario_api=scenario_api
        )

    return execute


def _training_job() -> dict[str, Any]:
    return {
        "kind": "train",
        "cohort": "ddqn_mlp",
        "scenario": "S1_gravity_corridor",
        "scale": "tier1_66",
        "seed": 11,
        "arm": "default",
        "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
        "config_overrides": {
            "routing": "learned",
            "granularity": "packet",
            "control": {"ttl_s": 2.0},
            "learning": {
                "mode": "train",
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
        },
        "device": "cpu",
    }


def _packet_training_plan() -> dict[str, Any]:
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": "packet-granularity-contract",
        "source_commit": _commit(),
        "jobs": [_training_job()],
        "train_seeds": [11],
        "validation_seeds": [71],
        "eval_seeds": [101],
        "training": {
            "max_episodes": 1,
            "validation_every": 1,
            "min_episodes": 1,
            "patience": 0,
            "min_delta": 0.0,
            "stopping_metric": "steady_delivery_rate",
            "stopping_direction": "higher",
            "batch_size": 4,
        },
        "ood": {
            "scenario": "S6_outage_resilience",
            "scale": "tier1_66",
            "arm": "regional_damage",
            "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
            "config_overrides": {},
        },
        "evaluation_cases": [
            {
                "name": "packet_phase",
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {
                    "control": {"ttl_s": 2.0, "interval_s": 0.25}
                },
            }
        ],
        "metadata": {"purpose": "unit-test"},
    }


def _frozen_eval_plan(
    checkpoint_path: Path, checkpoint_sha256: str, *, eval_seeds: tuple[int, ...] = (101, 102)
) -> dict[str, Any]:
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": "frozen-eval-contract",
        "source_commit": _commit(),
        "jobs": [
            {
                "kind": "frozen_eval",
                "cohort": "ddqn_mlp",
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "seed": 11,
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {
                    "routing": "learned",
                    "granularity": "packet",
                    "control": {"ttl_s": 2.0},
                    "learning": {
                        "mode": "frozen",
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
                },
                "device": "cpu",
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_role": "best",
                "origin_commit": "a" * 40,
                "origin_plan_sha256": "b" * 64,
            }
        ],
        "train_seeds": [],
        "validation_seeds": [],
        "eval_seeds": list(eval_seeds),
        "training": None,
        "evaluation_cases": [
            {
                "name": "packet_a",
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {"control": {"interval_s": 0.25}},
            },
            {
                "name": "packet_b",
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {"control": {"ttl_s": 2.0, "interval_s": 0.5}},
            },
        ],
        "metadata": {"purpose": "unit-test"},
    }


def test_benchmark_v3_cases_declare_control_ttl_and_validator_enforces_it():
    raw = _validated_raw()
    assert raw["physical_contract"]["control_ttl_s"] == 2.0
    assert len(raw["cases"]) == 18
    for cid, case in raw["cases"].items():
        assert case["config_overrides"]["control"]["ttl_s"] == 2.0, cid
    benchmark_v3.validate()

    missing = copy.deepcopy(raw)
    missing["cases"]["A2_load_1p0x"]["config_overrides"]["control"].pop("ttl_s")
    with pytest.raises(ValueError, match="ttl_s"):
        _validate(missing)

    changed = copy.deepcopy(raw)
    changed["cases"]["B2c_pure_aoi_lag_300ms"]["config_overrides"]["control"][
        "ttl_s"
    ] = 10.0
    with pytest.raises(ValueError, match="ttl_s"):
        _validate(changed)


def test_packet_granularity_survives_matrix_validation_and_challenge(tmp_path, source_manifest):
    raw = _packet_training_plan()
    plan = runner.parse_plan(raw)
    assert runner.parse_plan(plan.as_mapping()) == plan
    design.preflight(plan)

    api = FakeRunnerAPI()
    result = runner.run_experiment(
        plan,
        tmp_path / "packet",
        workers=1,
        executor=_executor(api, FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert result["status"] == "success", result.get("failures")
    receipt = result["receipts"][0]
    validation_rows = [
        row
        for history in receipt["validation_history"]
        for row in history["rows"]
        if row["phase"] == "validation"
    ]
    challenge_rows = [
        row for row in receipt["final_evaluation"] if row["phase"].startswith("challenge_")
    ]
    assert validation_rows
    assert challenge_rows
    for row in [*validation_rows, *challenge_rows]:
        effective = row["identity"]["effective_config"]
        assert effective["granularity"] == "packet"
        assert effective["control"]["ttl_s"] == 2.0

    legacy_raw = copy.deepcopy(raw)
    legacy_raw["jobs"][0]["config_overrides"].pop("granularity")
    legacy_plan = runner.parse_plan(legacy_raw)
    legacy_api = FakeRunnerAPI()
    legacy = runner.run_experiment(
        legacy_plan,
        tmp_path / "legacy",
        workers=1,
        executor=_executor(legacy_api, FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert legacy["status"] == "success", legacy.get("failures")
    legacy_receipt = legacy["receipts"][0]
    legacy_validation = [
        row
        for history in legacy_receipt["validation_history"]
        for row in history["rows"]
        if row["phase"] == "validation"
    ]
    legacy_challenge = [
        row
        for row in legacy_receipt["final_evaluation"]
        if row["phase"].startswith("challenge_")
    ]
    assert legacy_validation and legacy_challenge
    for row in [*legacy_validation, *legacy_challenge]:
        assert row["identity"]["effective_config"]["granularity"] == "flowlet"


def test_policy_overrides_carry_history_keys_but_not_control_ttl():
    values = {
        "routing": "learned",
        "routing_params": {"attempt_isl_admission": True},
        "learning": {"mode": "frozen"},
        "tabu_history_len": 4,
        "tabu_history_mode": "lru",
        "brace_history_len": 6,
        "flowlet_gap_s": 0.02,
        "dead_end_crankback_ttl_s": 0.4,
        "max_hops": 48,
        "granularity": "packet",
        "control": {
            "ttl_s": 2.0,
            "interval_s": 0.05,
            "enable_ddv": True,
            "ddv_local_queue_from_adv": True,
            "extra_aoi_lag_s": 0.3,
        },
    }
    policy = runner._policy_overrides(values)
    assert policy["tabu_history_mode"] == "lru"
    assert policy["brace_history_len"] == 6
    assert policy["tabu_history_len"] == 4
    assert policy["control"]["enable_ddv"] is True
    assert policy["control"]["ddv_local_queue_from_adv"] is True
    assert "ttl_s" not in policy["control"]
    assert "ttl_s" not in policy
    assert "max_hops" not in policy
    assert "granularity" not in policy


def test_frozen_eval_end_to_end_receipt_and_resume(tmp_path, source_manifest):
    checkpoint = tmp_path / "origin-checkpoint.pt"
    checkpoint.write_bytes(b"sealed frozen checkpoint bytes")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    raw = _frozen_eval_plan(checkpoint, checkpoint_sha)
    plan = runner.parse_plan(raw)
    assert runner.parse_plan(plan.as_mapping()) == plan
    environments = design.preflight(plan)
    assert "evaluation/packet_a" in environments
    assert "evaluation/packet_b" in environments

    api = FakeRunnerAPI()
    output = tmp_path / "frozen-out"
    kwargs = dict(
        workers=1,
        executor=_executor(api, FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    result = runner.run_experiment(plan, output, **kwargs)
    assert result["status"] == "success", result.get("failures")
    receipt = result["receipts"][0]
    receipt_path = Path(result["job_statuses"][0]["receipt_path"])
    verified = runner._verify_receipt(
        receipt_path,
        expected_recipe_id=receipt["recipe_id"],
        expected_identity=receipt["identity"],
        checkpoint_dir=output / "checkpoints",
    )
    assert verified["status"] == "success"
    assert receipt["provenance"]["origin_commit"] == "a" * 40
    assert receipt["provenance"]["origin_plan_sha256"] == "b" * 64
    assert receipt["provenance"]["checkpoint_role"] == "best"
    assert receipt["provenance"]["checkpoint_sha256"] == checkpoint_sha

    rows = receipt["final_evaluation"]
    expected_pairs = {
        (f"challenge_{case['name']}", seed)
        for case in raw["evaluation_cases"]
        for seed in raw["eval_seeds"]
    }
    assert {(row["phase"], row["seed"]) for row in rows} == expected_pairs
    assert len(rows) == len(expected_pairs)
    for row in rows:
        assert row["optimizer_updates"] == 0
        assert row["checkpoint_role"] == "best"
        assert row["checkpoint_sha256_before"] == checkpoint_sha
        assert row["checkpoint_sha256_after"] == checkpoint_sha
        assert row["identity"]["checkpoint_sha256"] == checkpoint_sha
        assert row["identity"]["actual_execution"]["kind"] == "frozen_eval"
        effective = row["identity"]["effective_config"]
        assert effective["learning"]["mode"] == "frozen"
        assert effective["granularity"] == "packet"
        assert effective["control"]["ttl_s"] == 2.0
    assert len(api.run_policy_calls) == len(expected_pairs)
    assert all(call["mode"] == "frozen" for call in api.run_policy_calls)
    assert all(call["device"] == "cpu" for call in api.run_policy_calls)
    assert all(call["checkpoint_sha256"] == checkpoint_sha for call in api.run_policy_calls)

    calls_before_resume = len(api.run_policy_calls)
    resumed = runner.run_experiment(plan, output, **kwargs)
    assert resumed["status"] == "success", resumed.get("failures")
    assert len(api.run_policy_calls) == calls_before_resume


def test_frozen_eval_fails_closed_on_bad_checksum_and_missing_checkpoint(
    tmp_path, source_manifest
):
    checkpoint = tmp_path / "origin-checkpoint.pt"
    checkpoint.write_bytes(b"sealed frozen checkpoint bytes")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    bad_sha_plan = runner.parse_plan(_frozen_eval_plan(checkpoint, "0" * 64))
    api = FakeRunnerAPI()
    bad = runner.run_experiment(
        bad_sha_plan,
        tmp_path / "bad-sha",
        workers=1,
        executor=_executor(api, FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert bad["status"] == "failed"
    assert bad["failures"][0]["error_kind"] == "ReceiptError"
    assert "SHA-256 mismatch" in bad["failures"][0]["error"]
    assert api.run_policy_calls == []

    missing_path = tmp_path / "does-not-exist.pt"
    missing_plan = runner.parse_plan(_frozen_eval_plan(missing_path, checkpoint_sha))
    api_missing = FakeRunnerAPI()
    missing = runner.run_experiment(
        missing_plan,
        tmp_path / "missing-file",
        workers=1,
        executor=_executor(api_missing, FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert missing["status"] == "failed"
    assert missing["failures"][0]["error_kind"] == "ReceiptError"
    assert "missing" in missing["failures"][0]["error"]
    assert api_missing.run_policy_calls == []


def test_frozen_eval_pool_expand_and_ood_preflight_without_learning_key(tmp_path, source_manifest):
    from leo_fast import pool

    checkpoint = tmp_path / "origin-checkpoint.pt"
    checkpoint.write_bytes(b"sealed frozen checkpoint bytes")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    raw = _frozen_eval_plan(checkpoint, checkpoint_sha)
    raw["ood"] = {
        "scenario": "S6_outage_resilience",
        "scale": "tier1_66",
        "arm": "isl_flicker",
        "overrides": {"duration_s": 1.0, "warmup_s": 0.2},
        "config_overrides": {},
    }
    raw["jobs"][0]["config_overrides"].pop("learning", None)
    raw["jobs"][0]["config_overrides"]["routing"] = "learned"
    # Verify design.preflight succeeds even when job.config_overrides omits 'learning' and ood is set
    plan = runner.parse_plan(raw)
    design.preflight(plan)

    # Verify pool.expand dispatches frozen_eval cleanly without touching plan.training
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(raw), encoding="utf-8")
    tasks = list(pool.expand(plan_file, tmp_path / "out", source_manifest, "dev", 600.0))
    assert len(tasks) == 1
    assert tasks[0].kind == "eval_learned"
    assert tasks[0].command[-1] == "frozen_eval"


def test_frozen_eval_receipt_rejects_tampered_training_batches_and_seed_spoofing(
    tmp_path, source_manifest
):
    checkpoint = tmp_path / "origin-checkpoint.pt"
    checkpoint.write_bytes(b"sealed frozen checkpoint bytes")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    raw = _frozen_eval_plan(checkpoint, checkpoint_sha)
    plan = runner.parse_plan(raw)
    output = tmp_path / "out"
    result = runner.run_experiment(
        plan,
        output,
        workers=1,
        executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert result["status"] == "success"
    receipt = result["receipts"][0]
    receipt_path = Path(result["job_statuses"][0]["receipt_path"])

    # 1) Reject optimizer_updates=0 when summary.training_batches=1 or missing even if resealed.
    tampered_batches = copy.deepcopy(receipt)
    tampered_batches["final_evaluation"][0]["summary"]["training_batches"] = 1
    tampered_batches = runner._seal_receipt(tampered_batches)
    bad_batches_path = tmp_path / "bad_batches.json"
    bad_batches_path.write_text(json.dumps(tampered_batches), encoding="utf-8")
    with pytest.raises(runner.ReceiptError, match="training batches"):
        runner._verify_receipt(
            bad_batches_path,
            expected_recipe_id=receipt["recipe_id"],
            expected_identity=receipt["identity"],
            checkpoint_dir=output / "checkpoints",
        )

    missing_batches = copy.deepcopy(receipt)
    missing_batches["final_evaluation"][0]["summary"].pop("training_batches", None)
    missing_batches = runner._seal_receipt(missing_batches)
    missing_batches_path = tmp_path / "missing_batches.json"
    missing_batches_path.write_text(json.dumps(missing_batches), encoding="utf-8")
    with pytest.raises(runner.ReceiptError, match="missing training_batches"):
        runner._verify_receipt(
            missing_batches_path,
            expected_recipe_id=receipt["recipe_id"],
            expected_identity=receipt["identity"],
            checkpoint_dir=output / "checkpoints",
        )

    # 2) Reject duplicating seed-1 row and rewriting only outer row["seed"] to seed 2.
    tampered_seed = copy.deepcopy(receipt)
    rows = tampered_seed["final_evaluation"]
    first_phase = rows[0]["phase"]
    seed_rows = [r for r in rows if r["phase"] == first_phase]
    assert len(seed_rows) == 2
    spoofed = copy.deepcopy(seed_rows[0])
    spoofed["seed"] = seed_rows[1]["seed"]
    for idx, row in enumerate(rows):
        if row["phase"] == first_phase and row["seed"] == seed_rows[1]["seed"]:
            rows[idx] = spoofed
            break
    tampered_seed = runner._seal_receipt(tampered_seed)
    bad_seed_path = tmp_path / "bad_seed.json"
    bad_seed_path.write_text(json.dumps(tampered_seed), encoding="utf-8")
    with pytest.raises(runner.ReceiptError, match="seed/phase mismatch"):
        runner._verify_receipt(
            bad_seed_path,
            expected_recipe_id=receipt["recipe_id"],
            expected_identity=receipt["identity"],
            checkpoint_dir=output / "checkpoints",
        )


def test_design_preflight_rejects_full_tabu_with_edge_recent_hops(monkeypatch):
    # Verify design.preflight treats tabu_history_mode='full' as an active history
    # filter even when tabu_history_len=0, preventing double-filtering with edge_recent_hops.
    example = design._read(Path(__file__).with_name("recent_node_exclusion.json"))
    raw = next(iter(design.compile_design(example, "a" * 40).values()))["plan"]
    raw["jobs"][0]["config_overrides"]["tabu_history_len"] = 0
    raw["jobs"][0]["config_overrides"]["learning"]["edge_recent_hops"] = 2
    plan = runner.parse_plan(raw)
    import leo_fast.config as config_mod
    real_validate = config_mod.validate_config

    def _validate_with_full_mode(cfg):
        cleaned = {k: v for k, v in cfg.items() if k != "tabu_history_mode"}
        out = real_validate(cleaned)
        out["tabu_history_mode"] = "full"
        return out

    monkeypatch.setattr(config_mod, "validate_config", _validate_with_full_mode)
    monkeypatch.setattr(design, "validate_config", _validate_with_full_mode)
    with pytest.raises(ValueError, match="choose one history filter"):
        design.preflight(plan)


