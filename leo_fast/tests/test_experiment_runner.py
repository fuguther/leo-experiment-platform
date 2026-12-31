"""Focused, dependency-light tests for the W4-B experiment runner."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import time
import types
from collections.abc import Mapping
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from typing import Any, get_type_hints

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "experiment_runner.py"
sys.path.insert(0, str(MODULE_PATH.parent))
_SPEC = importlib.util.spec_from_file_location("experiment_runner", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
er = importlib.util.module_from_spec(_SPEC)
sys.modules["experiment_runner"] = er
_SPEC.loader.exec_module(er)


def _commit() -> str:
    root = subprocess.check_output(
        ["git", "-C", str(MODULE_PATH.parent), "rev-parse", "--show-toplevel"],
        text=True,
    ).strip()
    return subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()


def _repo_root() -> Path:
    return Path(
        subprocess.check_output(
            ["git", "-C", str(MODULE_PATH.parent), "rev-parse", "--show-toplevel"],
            text=True,
        ).strip()
    )


_M4_RELEASE_EXTENSION: Path | None = None


def _preload_m4_release_extension() -> Path | None:
    configured = os.environ.get("LEO_M4_EXTENSION")
    if configured:
        candidates = [Path(configured)]
    else:
        candidates = sorted(
            (_repo_root() / "out/cpp20-v21-release/python").glob("_leo_core*.so")
        ) or sorted((_repo_root() / "out/m4-release/python").glob("_leo_core*.so"))
    if candidates:
        extension = candidates[0].resolve()
    else:
        try:
            import _leo_core as imported_native
        except ImportError:
            return None
        extension = Path(imported_native.__file__).resolve()
    if not extension.is_file():
        raise RuntimeError(f"M4 native extension does not exist: {extension}")
    current = sys.modules.get("_leo_core")
    if current is not None and getattr(current, "__file__", None):
        if Path(current.__file__).resolve() == extension:
            # The repository conftest already pinned this exact build. Do not
            # replace the module and create a second extension identity.
            return extension
    spec = importlib.util.spec_from_file_location("_leo_core", extension)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load M4 release extension from {extension}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_leo_core"] = module
    spec.loader.exec_module(module)
    return extension


_M4_RELEASE_EXTENSION = _preload_m4_release_extension()


def _fake_native_core() -> types.ModuleType:
    module = types.ModuleType("_leo_core")

    def enum(name: str, **values: int):
        return type(name, (), values)

    module.Walker = enum("Walker", delta=0, star=1)
    module.TopologyKind = enum("TopologyKind", grid_4isl=0, brick_3isl=1)
    module.TieBreak = enum("TieBreak", fixed=0, flow_hash=1, sida=2, random=3)
    module.DropPolicy = enum("DropPolicy", drop_tail=0, head_drop=1)
    module.DecisionGranularity = enum("DecisionGranularity", packet=0, flowlet=1)
    module.ControlTrigger = enum("ControlTrigger", periodic=0, threshold_voi=1)
    module.PolicyMode = enum("PolicyMode", q_greedy=0, stochastic_logits=1)
    module.RateModel = enum("RateModel", constant=0, dvbs2x=1)
    module.OutageKind = enum("OutageKind", isl=0, node=1, gsl=2)
    module.ObservationKind = enum("ObservationKind", neighbor_1hop=0, flat_mean=1, gat=2)
    module.RewardKind = enum("RewardKind", queue=0, distance_progress=1)
    module.AgentScope = enum("AgentScope", shared=0, per_satellite=1)
    module.LearningMode = enum("LearningMode", off=0, train=1, frozen=2)
    module.RoutingKind = enum(
        "RoutingKind",
        shortest_hop=0,
        shortest_delay=1,
        backpressure=2,
        oracle=3,
        learned=4,
        flowlet_ecmp=5,
        composite_spf=6,
        elb=7,
        dbpr=8,
        brace=9,
        llb=10,
        residual_bp=11,
        primal_cvar=12,
        hybrid_table_dql=13,
        skylink_mab=14,
        ddv=15, ti_lfa_srdt=16, dtdr=17,
    )
    fields = {
        "OrbitConfig": "satellites planes altitude_km inclination_deg epoch_s min_elevation_deg "
        "polar_lat_threshold_deg max_isl_intra_km max_isl_inter_km walker geometry_loss "
        "cross_seam_isl topology_kind",
        "RfParams": "frequency_hz bandwidth_hz max_ptx_w antenna_diameter_tx_m "
        "antenna_diameter_rx_m pointing_loss_db noise_figure_db noise_temperature_k min_rate_bps",
        "LinkConfig": "buffer_bits constant_bps rate_model rf drop_policy ecn_threshold_bits",
        "AccessConfig": "hysteresis_deg min_dwell_s handover_blackout_s sync_handover_interval_s",
        "ControlConfig": "interval_s ttl_s packet_bits vis_k enabled trigger queue_delta_ratio "
        "min_trigger_interval_s max_heartbeat_s use_orbital_target_fallback enable_ddv "
        "ddv_beta_q ddv_tau_max_s dtdr_avoid_ttl_s ddv_eta ddv_outage_jump_s",
        "SimConfig": "orbit links access control duration_s seed max_hops max_pending_events "
        "max_processed_events packet_pool_capacity tie_break granularity flowlet_gap_s "
        "flowlet_max_age_s flowlet_congestion_break_ratio flowlet_break_cooldown_s "
        "proc_delay_s proc_jitter_max_scale warmup_s filtered_fraction cvar_alpha dbpr_rect_box "
        "dbpr_progress_bits_per_km brace_kappa routing_params tabu_history_len "
        "flowlet_asymmetric_hysteresis flowlet_detour_break_occ flowlet_slope_break_occ "
        "flowlet_slope_break_thresh flowlet_detour_cooldown_s",
        "ModelConfig": "observation scope hidden1 hidden2 gat_hidden gat_heads policy_mode "
        "gat_layers edge_two_hop edge_kl_alpha edge_prior_floor "
        "edge_use_slack_and_slope edge_sibling_context",
        "RoutingParams": "hybrid_queue_threshold hybrid_residual_prior attempt_isl_admission multi_egress_anycast",
        "RewardConfig": "kind queue_weight queue_beta_per_s forward_penalty delivery_reward "
        "drop_reward progress_per_km",
        "LearningConfig": "model reward mode replay_capacity_per_agent batch_size train_every "
        "epsilon_start epsilon_end epsilon_decay_s unbounded_queue_norm_bits cost_norm_s "
        "residual_beta edge_outage_aware_reward",
        "GroundPoint": "lat_deg lon_deg",
        "PacketArrival": "emit_time_s src_cell dst_cell bits flow_id",
        "OutageEvent": "kind target_id t_start t_end rate_scale",
    }
    for name, attributes in fields.items():
        setattr(module, name, type(name, (), dict.fromkeys(attributes.split())))

    class Simulation:
        def __init__(self, *args: Any):
            self.args = args
            self._final = None

        def run_until(self, end_s: float) -> None:
            assert end_s == self.args[0].duration_s

        def finalize(self) -> dict[str, Any]:
            arrivals = self.args[2]
            packets = len(arrivals)
            bits = sum(int(row.bits) for row in arrivals)
            return {
                "end_s": self.args[0].duration_s,
                "transitions": 0,
                "training_batches": 0,
                "steady_delivery_rate": 1.0,
                "filtered_delay_s": 0.01,
                "cvar_delay_s": 0.02,
                "ledger": {
                    "emitted_packets": packets,
                    "emitted_bits": bits,
                    "packets": [packets],
                    "bits": [bits],
                },
                "control": {},
            }

    module.Simulation = Simulation
    return module


@pytest.fixture
def source_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _repo_root().resolve()
    runner = Path(er.__file__).resolve()
    test_file = Path(__file__).resolve()

    def relative(path: Path) -> str:
        return path.relative_to(root).as_posix()

    native_path = tmp_path / "fake_leo_core.py"
    native_path.write_text("FAKE_NATIVE = True\n", encoding="utf-8")
    native = types.ModuleType("_leo_core")
    native.__file__ = str(native_path)
    monkeypatch.setitem(sys.modules, "_leo_core", native)
    source_paths = [root / path for path in er.REQUIRED_SOURCE_MANIFEST_PATHS]
    source_paths.extend([runner, test_file])
    source_files = {
        relative(path): hashlib.sha256(path.read_bytes()).hexdigest()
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


def _analytic_job(seed: int = 101, cohort: str = "shortest_delay") -> dict[str, Any]:
    return {
        "kind": "analytic",
        "cohort": cohort,
        "scenario": "S1_gravity_corridor",
        "scale": "tier1_66",
        "seed": seed,
        "arm": "default",
        "overrides": {"duration_s": 0.1, "load_mbps": 1.0},
        "config_overrides": {"learning": {"mode": "off"}},
        "device": "cpu",
    }


def _training_job(seed: int = 11, arm: str = "default") -> dict[str, Any]:
    return {
        "kind": "train",
        "cohort": "ddqn_mlp",
        "scenario": "S1_gravity_corridor",
        "scale": "tier1_66",
        "seed": seed,
        "arm": arm,
        "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
        "config_overrides": {
            "routing": "learned",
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


def _training_plan(**training_overrides: Any) -> dict[str, Any]:
    training = {
        "max_episodes": 5,
        "validation_every": 1,
        "min_episodes": 2,
        "patience": 1,
        "min_delta": 0.0,
        "stopping_metric": "steady_delivery_rate",
        "stopping_direction": "higher",
        "batch_size": 4,
    }
    training.update(training_overrides)
    return {
        "schema_version": er.PLAN_SCHEMA,
        "name": "training-smoke",
        "source_commit": _commit(),
        "jobs": [_training_job()],
        "train_seeds": [11],
        "validation_seeds": [71, 72],
        "eval_seeds": [101, 102],
        "training": training,
        "ood": {
            "scenario": "S6_outage_resilience",
            "scale": "tier1_66",
            "arm": "regional_damage",
            "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
            "config_overrides": {},
        },
        "metadata": {"purpose": "unit-test"},
    }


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

    def variant(self, arm: str) -> "FakeBundle":
        config = copy.deepcopy(self.config)
        config["variant_marker"] = arm
        return dataclasses.replace(self, config=config, metadata={**self.metadata, "arm": arm})

    def data_digest(self) -> str:
        return hashlib.sha256(er._canonical_json(self.config).encode()).hexdigest()

    def trace_digest(self) -> str:
        return er._sha256_value([self.cells, self.arrivals])


class FakeScenarioAPI:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls: list[tuple[str, str, int, dict[str, Any]]] = []
        self.__file__ = str(Path(__file__).resolve())

    def build_scenario(
        self,
        name: str,
        scale: str = "tier1_66",
        seed: int = 7,
        **overrides: Any,
    ) -> FakeBundle:
        if self.fail:
            raise RuntimeError("scenario boom")
        self.calls.append((name, scale, seed, copy.deepcopy(overrides)))
        config = {
            "duration_s": float(overrides.get("duration_s", 0.1)),
            "seed": seed,
            "routing": overrides.get("routing", "shortest_delay"),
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


def _assert_plain_rows(arrivals: Any, outages: Any = ()) -> None:
    for collection in (arrivals, outages):
        for row in collection:
            assert not hasattr(row, "as_mapping")
            assert isinstance(row, (Mapping, list, tuple))


def _row_bits(row: Any) -> int:
    if isinstance(row, Mapping):
        return int(row["bits"])
    return int(row[3])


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
    def __init__(self, *, frozen_updates: int = 0):
        self.__file__ = str(Path(__file__).resolve())
        self.frozen_updates = frozen_updates
        self.trainers: list[FakeTrainer] = []
        self.simulations: list[FakeSimulation] = []
        self.training_trainer_ids: list[int] = []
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
                self.config = copy.deepcopy(config)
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
        _assert_plain_rows(arrivals, outages)
        simulation = FakeSimulation(len(self.simulations), int(config["seed"]), tuple(arrivals))
        self.simulations.append(simulation)
        return simulation

    def train_until_done(
        self,
        simulation: FakeSimulation,
        trainer: FakeTrainer,
        *,
        batch_size: int | None = None,
        train_metrics_callback=None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.training_trainer_ids.append(trainer.trainer_id)
        trainer.episode_calls += 1
        trainer.train_counts[0] += 4
        for index in range(4):
            metrics = {
                "loss": 0.5 - index * 0.01,
                "q_loss": 0.4 - index * 0.01,
                "q_mean": 0.1 + index * 0.01,
                "q_max": 0.2 + index * 0.02,
                "entropy": 0.3 + index * 0.01,
                "lam": 0.1,
                "alpha": 0.2,
                "cvar_est": 0.05,
            }
            if train_metrics_callback is not None:
                train_metrics_callback(metrics)
        count = len(simulation.arrivals)
        bits = sum(_row_bits(row) for row in simulation.arrivals)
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
        _assert_plain_rows(arrivals, outages)
        mode = config["learning"]["mode"]
        checkpoint_sha = None
        episode_calls = 0
        if checkpoint is not None:
            path = Path(checkpoint)
            checkpoint_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            state = json.loads(path.read_text(encoding="utf-8"))
            episode_calls = int(state["episode_calls"])
            if mode != "frozen":
                raise AssertionError("checkpoint evaluation must use frozen config")
            if device != "cpu":
                raise AssertionError("checkpoint evaluation must use CPU")
        self.run_policy_calls.append(
            {
                "mode": mode,
                "device": device,
                "checkpoint_sha256": checkpoint_sha,
                "episode_calls": episode_calls,
                "seed": config["seed"],
            }
        )
        count = len(arrivals)
        bits = sum(_row_bits(row) for row in arrivals)
        if mode == "frozen":
            delivery_schedule = {1: 0.70, 2: 0.80, 3: 0.80}
            delivery = delivery_schedule.get(episode_calls, 0.80)
            training_batches = self.frozen_updates
            transitions = self.frozen_updates
        else:
            delivery = 0.90
            training_batches = 0
            transitions = 0
        return {
            "end_s": float(config["duration_s"]),
            "transitions": transitions,
            "training_batches": training_batches,
            "mean_delay_s": 0.02,
            "p95_delay_s": 0.03,
            "p99_delay_s": 0.035,
            "max_delay_s": 0.04,
            "steady_delivery_rate": delivery,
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
        return er._execute_job(payload, runner_api=runner_api, scenario_api=scenario_api)

    return execute


def _base_plan(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": er.PLAN_SCHEMA,
        "name": "analytic-smoke",
        "source_commit": _commit(),
        "jobs": jobs,
        "train_seeds": [],
        "validation_seeds": [],
        "eval_seeds": [],
        "metadata": {"purpose": "unit-test"},
    }


def test_plan_parser_is_strict_and_declares_disjoint_seed_sets():
    valid = er.parse_plan(_training_plan())
    assert valid.training is not None
    assert valid.ood is not None
    assert valid.train_seeds == (11,)
    assert valid.validation_seeds == (71, 72)
    assert valid.eval_seeds == (101, 102)

    overlap = _training_plan()
    overlap["validation_seeds"] = [11]
    with pytest.raises(er.PlanError, match="disjoint"):
        er.parse_plan(overlap)

    unknown = _base_plan([_analytic_job()])
    unknown["jobs"][0]["implicit_fallback"] = True
    with pytest.raises(er.PlanError, match="unknown fields"):
        er.parse_plan(unknown)

    empty = _base_plan([])
    with pytest.raises(er.PlanError, match="implicit jobs"):
        er.parse_plan(empty)

    undeclared = _training_plan()
    undeclared["train_seeds"] = [12]
    with pytest.raises(er.PlanError, match="not declared"):
        er.parse_plan(undeclared)

    wrong_ood = _training_plan()
    wrong_ood["ood"]["scenario"] = "S1_gravity_corridor"
    with pytest.raises(er.PlanError, match="S6_outage_resilience"):
        er.parse_plan(wrong_ood)

    duplicate = _base_plan([_analytic_job(), _analytic_job()])
    with pytest.raises(er.PlanError, match="duplicate jobs"):
        er.parse_plan(duplicate)


def test_aggregate_preserves_infinities_missing_and_avoids_single_sample_ci():
    aggregate = er._aggregate_metric([1.0, 2.0, 3.0, None, float("inf")], "higher")
    assert aggregate["sample_count"] == 5
    assert aggregate["n"] == 4
    assert aggregate["missing"] == 1
    assert math.isinf(aggregate["mean"])
    assert aggregate["median"] == 2.5
    assert aggregate["worst"] == 1.0
    assert aggregate["sd"] is None
    assert aggregate["ci95_low"] is None
    assert aggregate["ci95_high"] is None
    assert "sd_ci_unavailable_with_infinity" in aggregate["notes"]

    single = er._aggregate_metric([5.0], "lower")
    assert single["mean"] == 5.0
    assert single["median"] == 5.0
    assert single["worst"] == 5.0
    assert single["sd"] is None
    assert single["ci95_low"] is None
    assert single["ci95_high"] is None
    assert "ci_unavailable_n_lt_2" in single["notes"]

    lower = er._aggregate_metric([4.0, 2.0, 8.0], "lower")
    assert lower["worst"] == 8.0
    higher = er._aggregate_metric([4.0, 2.0, 8.0], "higher")
    assert higher["worst"] == 2.0
    assert lower["ci_method"] == "student_t_95"


def test_measurement_premise_is_explicit_and_analytic_only():
    job = _analytic_job()
    job["measurement_premise"] = "routing_isl_bottleneck"
    parsed = er.parse_plan(_base_plan([job]))
    assert parsed.jobs[0].as_mapping()["measurement_premise"] == "routing_isl_bottleneck"

    s3 = copy.deepcopy(job)
    s3["scenario"] = "S3_regional_surge"
    with pytest.raises(er.PlanError, match="declared-arm eligibility"):
        er.parse_plan(_base_plan([s3]))

    train = _training_plan()
    train["jobs"][0]["measurement_premise"] = "routing_isl_bottleneck"
    with pytest.raises(er.PlanError, match="only valid for analytic"):
        er.parse_plan(train)


def test_cohort_eligibility_preserves_all_samples_and_counts_reasons():
    job = _analytic_job(cohort="t1__rho1.00__shortest_delay")
    job["measurement_premise"] = "routing_isl_bottleneck"

    def receipt(seed, status, constraint, attribution=True):
        identity_job = dict(job, seed=seed)
        result = {
            "status": "success",
            "job_id": f"job-{seed}",
            "identity": {"job": identity_job, "source_commit": "1" * 40},
            "summary": {
                "steady_delivery_rate": 0.5,
                "steady_emitted_packets": 100,
                "steady_in_system_at_stop_packets": 10,
            },
        }
        if attribution:
            result["bottleneck_attribution"] = {
                "status": status,
                "constraint": constraint,
                "semantics": er.STEADY_ISL_ATTRIBUTION,
            }
        return result

    rows = er.aggregate_receipts(
        [
            receipt(101, "pass", "inter_satellite_network"),
            receipt(102, "bottleneck_misattributed", "access_uplink"),
            receipt(103, None, None, attribution=False),
        ]
    )
    [row] = [item for item in rows if item["metric"] == "steady_delivery_rate"]
    assert row["sample_count"] == row["n"] == 3
    assert row["mean"] == 0.5
    eligibility = row["measurement_eligibility"]
    assert eligibility["status"] == "ineligible"
    assert eligibility["sample_count"] == 3
    assert eligibility["eligible"] == 1
    assert eligibility["invalid"] == 1
    assert eligibility["unknown"] == 1
    assert eligibility["coverage_scope"] == "supplied_rows_only"
    assert eligibility["planned_sample_count"] is None
    assert eligibility["reason_counts"] == {
        "constraint_access_uplink": 1,
        "isl_bottleneck_confirmed": 1,
        "attribution_missing": 1,
    }

    all_pass = receipt(105, "pass", "inter_satellite_network")
    [provisional] = [
        item
        for item in er.aggregate_receipts([all_pass])
        if item["metric"] == "steady_delivery_rate"
    ]
    assert provisional["measurement_eligibility"]["status"] == "provisional"
    assert (
        provisional["measurement_eligibility"]["reason_counts"][
            "cohort_coverage_unverified"
        ]
        == 1
    )


def test_planned_cohort_coverage_marks_failed_and_missing_seeds_incomplete():
    first = _analytic_job(101, cohort="t1__rho1.00__shortest_delay")
    second = _analytic_job(102, cohort="t1__rho1.00__shortest_delay")
    skipped = _analytic_job(104, cohort="t1__rho1.00__shortest_delay")
    absent = _analytic_job(103, cohort="t1__rho1.00__flowlet_ecmp")
    for job in (first, second, skipped, absent):
        job["measurement_premise"] = "routing_isl_bottleneck"
    planned = er.parse_plan(_base_plan([first, second, skipped, absent])).jobs
    receipt = {
        "status": "success",
        "job_id": "job-101",
        "identity": {"job": first, "source_commit": "1" * 40},
        "summary": {"steady_delivery_rate": 0.5},
        "bottleneck_attribution": {
            "status": "pass",
            "constraint": "inter_satellite_network",
            "semantics": er.STEADY_ISL_ATTRIBUTION,
        },
    }
    statuses = [
        {"job": first, "status": "success"},
        {"job": second, "status": "failure"},
        {"job": skipped, "status": "skipped_unsupported_topology"},
    ]

    aggregates = er.aggregate_receipts(
        [receipt], planned_jobs=planned, job_statuses=statuses
    )
    [row] = [item for item in aggregates if item["metric"] == "steady_delivery_rate"]
    eligibility = row["measurement_eligibility"]
    assert row["sample_count"] == row["n"] == 1
    assert eligibility["status"] == "incomplete"
    assert eligibility["coverage_scope"] == "planned_cohort"
    assert eligibility["planned_sample_count"] == 3
    assert eligibility["observed_sample_count"] == 1
    assert eligibility["failed"] == 1
    assert eligibility["skipped"] == 1
    assert eligibility["missing"] == 0

    eligibility_rows = er.measurement_cohort_eligibility(
        [receipt], planned_jobs=planned, job_statuses=statuses
    )
    absent_row = next(
        item
        for item in eligibility_rows
        if item["cohort"] == "t1__rho1.00__flowlet_ecmp"
    )
    assert absent_row["measurement_eligibility"]["status"] == "incomplete"
    assert absent_row["measurement_eligibility"]["planned_sample_count"] == 1
    assert absent_row["measurement_eligibility"]["observed_sample_count"] == 0


def test_legacy_undeclared_analytic_jobs_do_not_claim_planned_coverage():
    first = _analytic_job(101, cohort="t1__rho1.00__shortest_delay")
    second = _analytic_job(102, cohort="t1__rho1.00__shortest_delay")
    planned = er.parse_plan(_base_plan([first, second])).jobs
    receipt = {
        "status": "success",
        "job_id": "job-101",
        "identity": {"job": first, "source_commit": "1" * 40},
        "summary": {"steady_delivery_rate": 0.5},
    }
    [row] = er.aggregate_receipts(
        [receipt],
        planned_jobs=planned,
        job_statuses=[
            {"job": first, "status": "success"},
            {"job": second, "status": "failure"},
        ],
    )
    eligibility = row["measurement_eligibility"]
    assert eligibility["status"] == "not_declared"
    assert eligibility["coverage_scope"] == "supplied_rows_only"
    assert eligibility["planned_sample_count"] is None
    assert eligibility["observed_sample_count"] == 1


def test_steady_delivery_upper_bound_is_labeled_descriptive_and_never_rankable():
    job = _analytic_job(cohort="t1__rho1.00__shortest_delay")

    def receipt(seed, rate, in_system):
        identity_job = dict(job, seed=seed)
        return {
            "status": "success",
            "job_id": f"job-{seed}",
            "identity": {"job": identity_job, "source_commit": "1" * 40},
            "summary": {
                "steady_delivery_rate": rate,
                "steady_emitted_packets": 100,
                "steady_in_system_at_stop_packets": in_system,
            },
        }

    rows = er.aggregate_receipts([receipt(101, 0.4, 20), receipt(102, 0.6, 10)])
    [row] = [item for item in rows if item["metric"] == "steady_delivery_rate"]
    assert row["mean"] == 0.5
    bound = row["steady_delivery_eventual_upper_bound"]
    assert bound["label"] == "possible_eventual_delivery_upper_bound_not_forecast"
    assert bound["sample_count"] == bound["n"] == 2
    assert bound["mean"] == pytest.approx(0.65)
    assert bound["min"] == pytest.approx(0.6)
    assert bound["max"] == pytest.approx(0.7)
    assert bound["ranking_eligible"] is False

    incomplete = receipt(103, 0.5, 5)
    incomplete["summary"].pop("steady_in_system_at_stop_packets")
    rows = er.aggregate_receipts([receipt(101, 0.4, 20), incomplete])
    [without_bound] = [item for item in rows if item["metric"] == "steady_delivery_rate"]
    assert "steady_delivery_eventual_upper_bound" not in without_bound
    for rate in (0.0, 1.0):
        sparse = receipt(104, rate, 0)
        sparse["summary"] = {"steady_delivery_rate": rate}
        [sparse_row] = [
            item
            for item in er.aggregate_receipts([sparse])
            if item["metric"] == "steady_delivery_rate"
        ]
        assert "steady_delivery_eventual_upper_bound" not in sparse_row


def test_distinct_model_widths_cannot_share_a_cohort():
    raw = _training_plan()
    first = raw["jobs"][0]
    second = copy.deepcopy(first)
    second["seed"] += 1
    for job, width in ((first, 8), (second, 64)):
        job["config_overrides"]["learning"].setdefault("model", {})["hidden1"] = width
    raw["jobs"] = [first, second]
    raw["train_seeds"] = [first["seed"], second["seed"]]
    with pytest.raises(er.PlanError, match="different settings"):
        er.parse_plan(raw)

    records = [{
        "status": "success", "identity": {"job": job}, "job_id": str(job["seed"]),
        "final_evaluation": [{
            "phase": "heldout_final", "checkpoint_role": "best",
            "scenario": job["scenario"], "scale": job["scale"], "arm": "default", "seed": 301,
            "summary": {"steady_delivery_rate": value},
        }],
    } for job, value in ((first, 0.3), (second, 0.9))]
    with pytest.raises(er.PlanError, match="different settings"):
        er.aggregate_receipts(records)
    second["cohort"] = first["cohort"] + "_width64"
    assert len(er.aggregate_receipts(records)) == 2


def test_spawn_pool_sets_numeric_thread_env_and_uses_multiple_processes():
    results = er._parallel_map_spawn(
        er._probe_payload,
        [{"sleep_s": 0.15}, {"sleep_s": 0.15}],
        workers=2,
    )
    assert len(results) == 2
    assert len({row["pid"] for row in results}) == 2
    for row in results:
        for name in er.THREAD_ENV:
            assert row["thread_environment"][name] == "1"
    pooled = er._worker_memory_metadata(pooled_worker=True)
    assert pooled["measurement_scope"] == "worker_process_lifetime_peak"
    assert pooled["pooled_worker_peak_is_lifetime_not_per_task"] is True
    assert pooled["worker_process_lifetime_peak_rss_mib"] > 0.0


def test_cli_writes_exact_receipts_and_resumes_without_rerunning(tmp_path, capsys, source_manifest, monkeypatch):
    monkeypatch.setattr(er, "_git", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("git called in manifest mode")))
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    plan = _base_plan([_analytic_job(101), _analytic_job(102)])
    plan_path = tmp_path / "plan.json"
    out_dir = tmp_path / "out"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    executor = _executor(runner_api, scenario_api)

    first = er.main(
        [
            "--plan",
            str(plan_path),
            "--out",
            str(out_dir),
            "--workers",
            "1",
            "--source-manifest",
            str(source_manifest),
        ],
        executor=executor,
    )
    assert first == 0
    assert len(runner_api.run_policy_calls) == 2
    first_receipts = list((out_dir / "receipts").glob("*.json"))
    assert len(first_receipts) == 2
    receipt = er._load_json(first_receipts[0])
    assert receipt["status"] == "success"
    assert receipt["identity"]["config_sha256"]
    assert receipt["identity"]["input_sha256"]
    assert receipt["identity"]["actual_routing"] == "shortest_delay"
    assert receipt["provenance"]["mode"] == "source_manifest"
    assert receipt["provenance"]["trust_semantics"] == er.TRUST_SEMANTICS
    assert receipt["provenance"]["source_commit"] == plan["source_commit"]
    assert receipt["provenance"]["runner_sha256"] == er._runner_sha256()
    assert receipt["provenance"]["manifest_sha256"] == hashlib.sha256(
        source_manifest.read_bytes()
    ).hexdigest()
    assert "source_tree_sha256" not in receipt["provenance"]
    assert receipt["integrity"]["packet_sum_equal"] is True
    assert receipt["integrity"]["bit_sum_equal"] is True
    assert receipt["job_id"] == er._job_id(receipt["identity"])
    assert isinstance(receipt["wall_s"], float) and receipt["wall_s"] >= 0.0
    memory = receipt["metadata"]["memory"]
    assert memory["measurement_scope"] == "worker_process_lifetime_peak"
    assert memory["pooled_worker"] is False
    assert memory["pooled_worker_peak_is_lifetime_not_per_task"] is True
    assert memory["worker_process_lifetime_peak_rss_mib"] > 0.0
    if sys.platform == "darwin":
        assert memory["worker_process_lifetime_peak_rss_raw_unit"] == "bytes"
    elif sys.platform.startswith("linux"):
        assert memory["worker_process_lifetime_peak_rss_raw_unit"] == "KiB"
    assert (out_dir / "cohort_summary.json").is_file()
    assert (out_dir / "cohort_summary.csv").is_file()
    assert (out_dir / "cohort_summary.md").is_file()

    second = er.main(
        [
            "--plan",
            str(plan_path),
            "--out",
            str(out_dir),
            "--workers",
            "1",
            "--source-manifest",
            str(source_manifest),
        ],
        executor=executor,
    )
    assert second == 0
    assert len(runner_api.run_policy_calls) == 2  # resume performed no native run
    second_receipts = {path.name: er._load_json(path) for path in (out_dir / "receipts").glob("*.json")}
    assert len(second_receipts) == 2
    assert sorted(path.name for path in first_receipts) == sorted(second_receipts)


def test_tampered_receipt_is_rejected_without_execution_or_overwrite(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    plan = er.parse_plan(_base_plan([_analytic_job()]))
    first = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert first["status"] == "success"
    receipt_path = Path(first["paths"]["receipts_dir"]) / next(
        path.name for path in (tmp_path / "receipts").glob("*.json")
    )
    os.chmod(receipt_path, 0o644)
    tampered = er._load_json(receipt_path)
    tampered["integrity"]["packet_sum"] += 1
    er._atomic_write_json(receipt_path, tampered, mode=0o644)

    before_calls = len(runner_api.run_policy_calls)
    second = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert second["status"] == "failed"
    assert second["failures"][0]["error_kind"] == "ReceiptError"
    assert len(runner_api.run_policy_calls) == before_calls
    assert er._load_json(receipt_path)["integrity"]["packet_sum"] == tampered["integrity"]["packet_sum"]


def test_failure_receipt_surfaces_traceback_and_stable_provenance(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI(fail=True)
    plan = er.parse_plan(_base_plan([_analytic_job()]))
    result = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert result["status"] == "failed"
    failure = result["failures"][0]
    assert failure["error_kind"] == "RuntimeError"
    assert "scenario boom" in failure["traceback"]
    path = Path(failure["receipt_path"])
    receipt = er._load_json(path)
    assert receipt["status"] == "failure"
    assert receipt["provenance"]["mode"] == "source_manifest"
    assert receipt["provenance"]["source_commit"] == plan.source_commit
    assert receipt["provenance"]["runner_sha256"] == er._runner_sha256()
    assert receipt["provenance"]["manifest_sha256"] == hashlib.sha256(
        source_manifest.read_bytes()
    ).hexdigest()
    assert "scenario boom" in receipt["error"]["traceback"]
    assert receipt["metadata"]["python"]
    assert receipt["metadata"]["platform"]
    assert receipt["metadata"]["thread_environment"]["OMP_NUM_THREADS"] == "1"
    assert receipt["metadata"]["memory"]["measurement_scope"] == "worker_process_lifetime_peak"
    assert receipt["metadata"]["memory"]["pooled_worker"] is False
    assert receipt["metadata"]["memory"]["worker_process_lifetime_peak_rss_mib"] > 0.0
    assert receipt["identity"] is None
    assert result["job_statuses"][0]["job"] == receipt["recipe_identity"]["job"]


def test_retry_failed_archives_bytes_and_keeps_successful_receipts(tmp_path, source_manifest, capsys):
    execute = _executor(FakeRunnerAPI(), FakeScenarioAPI())
    plan = _base_plan([_analytic_job(101), _analytic_job(102)])

    def fail_one(payload):
        if payload["spec"].seed == 102:
            checkpoint = tmp_path / "checkpoints" / f"{payload['recipe_id']}.validation-0001.pt"
            checkpoint.write_bytes(b"partial diagnostic checkpoint")
            raise RuntimeError("recoverable worker problem")
        return execute(payload)

    first = er.run_experiment(
        plan, tmp_path, executor=fail_one, source_manifest=source_manifest,
    )
    failed = Path(first["failures"][0]["receipt_path"])
    raw_failure = failed.read_bytes()
    raw_success = next(path.read_bytes() for path in failed.parent.glob("*.json") if path != failed)
    second = er.run_experiment(
        plan, tmp_path, executor=execute, source_manifest=source_manifest,
        retry_failed=True, progress=True,
    )
    assert second["status"] == "success"
    assert {row["status"] for row in second["job_statuses"]} == {"success", "resumed"}
    assert er._load_json(failed)["status"] == "success"
    archive = tmp_path / "failed-attempts" / failed.stem / hashlib.sha256(raw_failure).hexdigest()
    assert (archive / failed.name).read_bytes() == raw_failure
    assert (archive / f"{failed.stem}.validation-0001.pt").read_bytes() == b"partial diagnostic checkpoint"
    assert next(path.read_bytes() for path in failed.parent.glob("*.json") if path != failed) == raw_success
    assert "seed=102 success" in capsys.readouterr().err


def test_s3_bottleneck_gate_identifies_mixed_loss_and_gateway_order():
    summary = {
        **_steady_summary(isl=25, access=10, utilization=0.97),
        "steady_shared_gateway_queue_full": 0,
        "first_steady_isl_queue_drop_s": 5.0,
        "first_steady_shared_gateway_drop_s": math.nan,
    }
    mixed = er.assess_s3_bottleneck(summary, "isl_only")
    assert mixed["status"] == "bottleneck_misattributed"
    assert mixed["other_access_queue_drops"] == 10
    summary["steady_access_queue_drops"] = 0
    assert er.assess_s3_bottleneck(summary, "isl_only")["status"] == "pass"
    summary.update(
        steady_access_queue_drops=10, steady_shared_gateway_queue_full=9,
        first_isl_queue_drop_s=0.5, first_steady_shared_gateway_drop_s=3.0,
    )
    gateway = er.assess_s3_bottleneck(summary, "gsl_coupled")
    assert gateway["status"] == "pass"
    assert gateway["semantics"] == er.STEADY_S3_ATTRIBUTION
    assert gateway["other_access_queue_drops"] == 1
    summary["first_steady_shared_gateway_drop_s"] = 6.0
    assert er.assess_s3_bottleneck(summary, "gsl_coupled")["status"] == "bottleneck_misattributed"
    summary["first_steady_shared_gateway_drop_s"] = math.nan
    assert er.assess_s3_bottleneck(summary, "gsl_coupled")["status"] == "insufficient_evidence"


def test_s3_gate_rejects_a_bottleneck_confined_to_pre_warmup_packets():
    summary = {
        "ledger": {"packets": [65, 25, 10, 0, 0, 0, 0]},
        "shared_gateway_queue_full": 9,
        "max_isl_utilization": 0.97,
        "first_isl_queue_drop_s": 1.0,
        "first_shared_gateway_drop_s": 0.5,
        **_steady_summary(utilization=0.4),
        "steady_shared_gateway_queue_full": 0,
        "first_steady_isl_queue_drop_s": math.nan,
        "first_steady_shared_gateway_drop_s": math.nan,
    }
    gateway = er.assess_s3_bottleneck(summary, "gsl_coupled")
    assert gateway["status"] == "bottleneck_misattributed"
    assert gateway["shared_gateway_queue_drops"] == 0
    isl_summary = dict(summary, ledger={"packets": [65, 25, 0, 0, 0, 0, 0]},
                       shared_gateway_queue_full=0, first_shared_gateway_drop_s=math.nan)
    isl = er.assess_s3_bottleneck(isl_summary, "isl_only")
    assert isl["status"] == "bottleneck_misattributed"
    assert isl["isl_queue_drops"] == 0

    legacy = dict(summary)
    del legacy["steady_shared_gateway_queue_full"]
    assert er.assess_s3_bottleneck(legacy, "gsl_coupled")["status"] == "insufficient_evidence"


def _steady_summary(isl=0, access=0, stop=0, utilization=0.9, delivered=50, **other):
    return {
        "steady_emitted_packets": delivered + isl + access + stop,
        "steady_in_system_at_stop_packets": stop,
        "steady_isl_queue_drops": isl,
        "steady_access_queue_drops": access,
        "steady_max_isl_utilization": utilization,
        **other,
    }


def test_bottleneck_attribution_requires_isl_congestion_without_access_loss():
    """A routing comparison is only valid when the router is the bottleneck."""
    # Access uplink saturates first: every policy queues behind the same gate.
    access_bound = _steady_summary(access=55, utilization=0.60)
    verdict = er.assess_bottleneck_attribution(access_bound)
    assert verdict["status"] == "bottleneck_misattributed"
    assert verdict["constraint"] == "access_network"
    assert verdict["checks"]["isl_drops_dominate_access_drops"] is False
    assert verdict["checks"]["isl_queue_saturated"] is False

    # The same run with the access link widened: now the ISL is the constraint.
    isl_bound = _steady_summary(isl=55, utilization=0.99)
    isl_verdict = er.assess_bottleneck_attribution(isl_bound)
    assert isl_verdict["status"] == "pass"
    assert isl_verdict["constraint"] == "inter_satellite_network"

    # A small uplink residue does not disqualify a run whose ISL carries the
    # congestion; this is the regime measured runs actually sit in.
    slight_access = _steady_summary(isl=428947, access=14788, utilization=0.99)
    assert er.assess_bottleneck_attribution(slight_access)["status"] == "pass"

    # An even split means the uplink still shapes the outcome.
    tied = _steady_summary(isl=100, access=100, utilization=0.99)
    assert er.assess_bottleneck_attribution(tied)["status"] == "bottleneck_misattributed"

    # ISL drops alone are not enough: an idle network never reaches the ranking
    # regime the experiment claims to study. Nothing constrained this run.
    idle = _steady_summary(isl=1, utilization=0.40)
    idle_verdict = er.assess_bottleneck_attribution(idle)
    assert idle_verdict["status"] == "bottleneck_misattributed"
    assert idle_verdict["constraint"] == "none"
    assert idle_verdict["checks"]["max_isl_utilization_ge_0_8"] is False
    assert idle_verdict["checks"]["isl_drops_ge_min_constraint"] is False

    # ...but a whole-window peak below 0.8 does not disqualify a run whose ISL
    # carries thousands of drops. S7 compute wall and S9 hotspot shift flood one
    # link only briefly, so the peak stays low while the congestion is real -
    # measured cells rejected on utilisation carried 13,662+ drops and spent at
    # most 2.6% of their delay on a processor, none of them processor-bound.
    bursty = _steady_summary(isl=13662, utilization=0.72)
    bursty_verdict = er.assess_bottleneck_attribution(bursty)
    assert bursty_verdict["status"] == "pass"
    assert bursty_verdict["constraint"] == "inter_satellite_network"
    assert bursty_verdict["checks"]["max_isl_utilization_ge_0_8"] is False
    assert bursty_verdict["checks"]["isl_drops_ge_min_constraint"] is True

    # The measured ledger survives unchanged whatever the verdict.
    assert er.assess_bottleneck_attribution(access_bound)["access_queue_drops"] == 55


def test_isl_gate_rejects_truncated_and_warmup_only_congestion():
    truncated = _steady_summary(isl=1, stop=90, utilization=0.80, delivered=9)
    verdict = er.assess_bottleneck_attribution(truncated)
    assert verdict["status"] == "window_truncated"
    assert verdict["steady_in_system_at_stop_rate"] == 0.90
    assert verdict["constraint"] == "inter_satellite_network"

    old_summary = {"ledger": {"packets": [9, 1, 0, 0, 0, 0, 90]}, "max_isl_utilization": 0.80}
    assert er.assess_bottleneck_attribution(old_summary)["status"] == "insufficient_evidence"
    warmup_only = _steady_summary(isl=0, utilization=0.40, **old_summary)
    assert er.assess_bottleneck_attribution(warmup_only)["status"] == "bottleneck_misattributed"


def test_bottleneck_attribution_names_the_processor_when_it_is_the_constraint():
    """A processor-bound run is not a routing comparison, whatever its name.

    E7v2 is the measured case this guard is built from: the network sits at 13%
    utilization and drops nothing, so the loss-based tests all fail, and the
    packets' time is spent in a serial on-board processor.
    """
    compute_bound = _steady_summary(
        utilization=0.135, mean_proc_wait_s=2.95, mean_queue_s=9.07, mean_delay_s=9.20,
    )
    verdict = er.assess_bottleneck_attribution(compute_bound)
    assert verdict["status"] == "bottleneck_misattributed"
    assert verdict["constraint"] == "onboard_processor"

    burst_loss = _steady_summary(
        isl=er.MIN_ISL_DROPS_CONSTRAINT, utilization=0.024,
        mean_proc_wait_s=1.5, mean_delay_s=3.5,
    )
    burst_verdict = er.assess_bottleneck_attribution(burst_loss)
    assert burst_verdict["checks"]["isl_drops_ge_min_constraint"] is True
    assert burst_verdict["status"] == "bottleneck_misattributed"
    assert burst_verdict["constraint"] == "onboard_processor"

    # The same idle network with a fast processor: the delay collapses to flight
    # time and nothing constrained the run at all. The two cases must not
    # collapse into one verdict, because they call for different responses --
    # raise the processor in one, raise the load in the other.
    fast_processor = dict(compute_bound, mean_proc_wait_s=0.0, mean_delay_s=0.14)
    assert er.assess_bottleneck_attribution(fast_processor)["constraint"] == "none"


def test_an_idle_network_names_the_processor_without_a_ratio_boundary():
    """Three measured main_light runs sit at exactly 25% with the network at 2.4%.

    A bare ratio test flips on floating-point noise there. The network being
    idle is itself decisive: a link at 2.4% utilisation is not what delayed
    these packets.
    """
    boundary = _steady_summary(
        utilization=0.024, mean_proc_wait_s=3.5371, mean_delay_s=14.1433,
    )
    verdict = er.assess_bottleneck_attribution(boundary)
    assert verdict["constraint"] == "onboard_processor"
    assert verdict["mean_proc_wait_s"] / verdict["mean_delay_s"] == pytest.approx(
        0.250, abs=1e-3
    )

    # An idle network with no processor wait constrained nothing; the idle link
    # must not be read as a processor verdict on its own.
    idle_only = dict(boundary, mean_proc_wait_s=0.0)
    assert er.assess_bottleneck_attribution(idle_only)["constraint"] == "none"


def test_a_small_processor_wait_keeps_the_routing_verdict():
    """S7 sweeps proc_delay, so a processor wait must not by itself void a run.

    Judging every run with any processor wait as compute-bound would leave the
    whole S7 sweep without a routing verdict, which is the one thing the sweep
    exists to produce. What matters is which constraint sets the delay, so a
    congested network whose packets still spend most of their time in flight is
    a routing comparison.
    """
    # 40 ms of processor wait inside a 1.2 s end-to-end delay: the processor is
    # a component of the result, not the result.
    mostly_network = _steady_summary(
        isl=900, access=5, utilization=0.97, mean_proc_wait_s=0.040, mean_delay_s=1.200,
    )
    verdict = er.assess_bottleneck_attribution(mostly_network)
    assert verdict["status"] == "pass"
    assert verdict["constraint"] == "inter_satellite_network"
    assert verdict["mean_proc_wait_s"] == pytest.approx(0.040)

    # The same processor wait on an empty cohort cannot be read as dominance.
    empty = dict(mostly_network, mean_delay_s=0.0)
    assert er.assess_bottleneck_attribution(empty)["status"] == "pass"


def test_s6_exposure_counts_only_observed_port_time():
    outages = [
        {"kind": "isl", "t_start": 1.0, "t_end": 5.0},
        {"kind": "isl", "t_start": 11.1, "t_end": 20.1},
        {"kind": "isl", "t_start": 0.0, "t_end": 2.0},
        {"kind": "gsl", "t_start": 3.0, "t_end": 5.0},
    ]
    exposure = er._s6_failure_exposure(outages, warmup_s=3, duration_s=12)
    assert exposure["directed_outages_in_steady_window"] == 2
    assert exposure["steady_disrupted_directed_link_seconds"] == pytest.approx(2.9)


def test_cgroup_worker_memory_budget_checks_nested_headroom(tmp_path, monkeypatch):
    root = tmp_path / "cgroup"
    leaf = root / "analysis"
    leaf.mkdir(parents=True)
    membership = tmp_path / "membership"
    membership.write_text("0::/analysis\n")
    for path, limit, usage in ((root, 4096, 2048), (leaf, 3072, 512)):
        (path / "memory.max").write_text(str(limit * 2**20))
        (path / "memory.current").write_text(str(usage * 2**20))
    assert er._cgroup_memory_headroom_mib(root, membership) == 2048
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 2048)
    with pytest.raises(er.PlanError, match="at most 1 workers"):
        er.run_experiment(
            _base_plan([_analytic_job()]), tmp_path / "uncreated",
            workers=2, worker_memory_mib=1024, memory_reserve_mib=512,
        )
    assert not (tmp_path / "uncreated").exists()


def test_auto_worker_memory_caps_to_headroom_and_caller_ceiling(
    tmp_path, monkeypatch, source_manifest
):
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 2560)
    result = er.run_experiment(
        _base_plan([_analytic_job(101), _analytic_job(102), _analytic_job(103)]),
        tmp_path / "auto_cap",
        workers=4,
        worker_memory_mib=1024,
        memory_reserve_mib=512,
        auto_worker_memory=True,
        worker_memory_budget_dir=tmp_path / "memory-budget",
        worker_memory_budget_slots=4,
        executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
        source_manifest=source_manifest,
    )

    assert result["workers"] == 2
    assert result["memory_admission"] == {
        "mode": "automatic_cap",
        "requested_workers": 4,
        "admitted_workers": 2,
        "headroom_mib": 2560,
        "reserve_mib": 512,
        "per_worker_mib": 1024,
        "max_workers": 2,
        "shared_budget_dir": str(tmp_path / "memory-budget"),
        "shared_budget_slots": 4,
        "shared_budget_estimate": "caller_measured_worker_peak_mib",
        "shared_budget_accounting": (
            "headroom_minus_reserve_minus_active_slots_times_estimate"
        ),
        "global_oom_protection": False,
        "shared_budget_scope": "cooperating_runner_jobs",
    }


def test_auto_worker_memory_never_exceeds_caller_workers(tmp_path, monkeypatch, source_manifest):
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 10240)
    result = er.run_experiment(
        _base_plan([_analytic_job(101), _analytic_job(102), _analytic_job(103)]),
        tmp_path / "caller-ceiling",
        workers=2,
        worker_memory_mib=1024,
        memory_reserve_mib=0,
        auto_worker_memory=True,
        executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert result["workers"] == 2
    assert result["memory_admission"]["max_workers"] == 10
    assert result["memory_admission"]["admitted_workers"] == 2


def test_auto_worker_memory_caps_process_pool_to_fixed_shared_slots(
    tmp_path, monkeypatch, source_manifest
):
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 10240)
    result = er.run_experiment(
        _base_plan([_analytic_job(101), _analytic_job(102), _analytic_job(103)]),
        tmp_path / "shared-slot-ceiling",
        workers=4,
        worker_memory_mib=1024,
        memory_reserve_mib=0,
        auto_worker_memory=True,
        worker_memory_budget_dir=tmp_path / "memory-budget",
        worker_memory_budget_slots=2,
        executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert result["workers"] == 2
    assert result["memory_admission"]["max_workers"] == 10
    assert result["memory_admission"]["shared_budget_slots"] == 2


def test_auto_worker_memory_fails_zero_before_output_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 1024)
    output = tmp_path / "zero-headroom"
    with pytest.raises(er.PlanError, match="allows no workers"):
        er.run_experiment(
            _base_plan([_analytic_job()]),
            output,
            workers=4,
            worker_memory_mib=1024,
            memory_reserve_mib=1024,
            auto_worker_memory=True,
        )
    assert not output.exists()


def test_worker_memory_is_unbounded_without_an_admission_mode(
    tmp_path, monkeypatch, source_manifest
):
    monkeypatch.setattr(
        er,
        "_cgroup_memory_headroom_mib",
        lambda: (_ for _ in ()).throw(AssertionError("headroom must not be observed")),
    )
    result = er.run_experiment(
        _base_plan([_analytic_job(101), _analytic_job(102), _analytic_job(103)]),
        tmp_path / "unbounded",
        workers=3,
        executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert result["workers"] == 3
    assert "memory_admission" not in result


def test_shared_worker_memory_slot_uses_fixed_slots_under_changing_headroom(tmp_path):
    budget_dir = tmp_path / "shared-budget"
    headroom = tmp_path / "headroom-mib"
    headroom.write_text("2048")
    holder_code = (
        "import importlib.util,pathlib,sys,time;"
        "s=importlib.util.spec_from_file_location('experiment_runner',sys.argv[1]);"
        "m=importlib.util.module_from_spec(s);sys.modules['experiment_runner']=m;"
        "s.loader.exec_module(m);"
        "m._cgroup_memory_headroom_mib=lambda: int(pathlib.Path(sys.argv[3]).read_text());"
        "print('started',flush=True);"
        "ctx=m._shared_worker_memory_slot(pathlib.Path(sys.argv[2]),capacity_slots=2,"
        "per_worker_mib=1024,reserve_mib=0);"
        "slot=ctx.__enter__();print('locked:'+str(slot['slot']),flush=True);time.sleep(30)"
    )

    def start_holder():
        return subprocess.Popen(
            [sys.executable, "-c", holder_code, str(MODULE_PATH),
             str(budget_dir), str(headroom)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def read_line(process, expected, timeout):
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], timeout)
        assert ready, f"no {expected!r} within {timeout}s"
        assert process.stdout.readline().strip() == expected

    first = start_holder()
    second = None
    try:
        read_line(first, "started", 5)
        read_line(first, "locked:0", 5)
        headroom.write_text("1536")
        second = start_holder()
        read_line(second, "started", 5)
        assert second.stdout is not None
        assert select.select([second.stdout], [], [], 0.3)[0] == []

        # The worker polls concurrently. Publish only complete integer values,
        # just as a single read of the kernel counter would observe.
        updated = headroom.with_suffix(".next")
        updated.write_text("2560")
        updated.replace(headroom)
        read_line(second, "locked:1", 5)
    finally:
        for process in (first, second):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=5)


def test_shared_worker_memory_slot_releases_after_holder_exit(tmp_path):
    budget_dir = tmp_path / "shared-budget"
    headroom = tmp_path / "headroom-mib"
    headroom.write_text("1024")
    holder_code = (
        "import importlib.util,pathlib,sys,time;"
        "s=importlib.util.spec_from_file_location('experiment_runner',sys.argv[1]);"
        "m=importlib.util.module_from_spec(s);sys.modules['experiment_runner']=m;"
        "s.loader.exec_module(m);"
        "m._cgroup_memory_headroom_mib=lambda: int(pathlib.Path(sys.argv[3]).read_text());"
        "print('started',flush=True);"
        "ctx=m._shared_worker_memory_slot(pathlib.Path(sys.argv[2]),capacity_slots=1,"
        "per_worker_mib=1024,reserve_mib=0);"
        "slot=ctx.__enter__();print('locked:'+str(slot['slot']),flush=True);time.sleep(30)"
    )

    def start_holder():
        return subprocess.Popen(
            [sys.executable, "-c", holder_code, str(MODULE_PATH),
             str(budget_dir), str(headroom)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def read_line(process, expected, timeout):
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], timeout)
        assert ready, f"no {expected!r} within {timeout}s"
        assert process.stdout.readline().strip() == expected

    first = start_holder()
    second = None
    try:
        read_line(first, "started", 5)
        read_line(first, "locked:0", 5)
        second = start_holder()
        read_line(second, "started", 5)
        assert second.stdout is not None
        assert select.select([second.stdout], [], [], 0.3)[0] == []

        first.terminate()
        first.wait(timeout=5)
        read_line(second, "locked:0", 5)
    finally:
        for process in (first, second):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=5)


def test_shared_worker_memory_budget_rejects_identity_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 2048)
    budget_dir = tmp_path / "shared-budget"
    with er._shared_worker_memory_slot(
        budget_dir,
        capacity_slots=1,
        per_worker_mib=1024,
        reserve_mib=0,
    ):
        with pytest.raises(er.PlanError, match="identity mismatch"):
            with er._shared_worker_memory_slot(
                budget_dir,
                capacity_slots=2,
                per_worker_mib=1024,
                reserve_mib=0,
            ):
                pass


def test_shared_worker_memory_budget_fails_with_free_slots_and_no_headroom(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(er, "_cgroup_memory_headroom_mib", lambda: 512)
    with pytest.raises(er.PlanError, match="cannot admit one worker"):
        with er._shared_worker_memory_slot(
            tmp_path / "shared-budget",
            capacity_slots=2,
            per_worker_mib=1024,
            reserve_mib=0,
        ):
            pass


def test_shared_worker_memory_budget_refuses_legacy_dynamic_range_domain(tmp_path):
    budget_dir = tmp_path / "shared-budget"
    budget_dir.mkdir()
    (budget_dir / er.LEGACY_MEMORY_BUDGET_LOCK_NAME).touch()
    with pytest.raises(er.PlanError, match="legacy dynamic-range lock"):
        er._prepare_worker_memory_budget_dir(budget_dir)


def test_training_continues_one_trainer_and_uses_frozen_cpu_evaluation(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    plan = er.parse_plan(_training_plan())
    result = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert result["status"] == "success", result["failures"]
    assert len(runner_api.trainers) == 1
    assert runner_api.training_trainer_ids == [0, 0, 0]
    assert len(runner_api.simulations) == 3
    assert len({simulation.simulation_id for simulation in runner_api.simulations}) == 3
    assert all(call["mode"] == "frozen" for call in runner_api.run_policy_calls)
    assert all(call["device"] == "cpu" for call in runner_api.run_policy_calls)
    assert len(runner_api.run_policy_calls) == 14  # 3x2 validation + 2 roles x (2 final + 2 OOD)

    receipt_path = next((tmp_path / "receipts").glob("*.json"))
    receipt = er._load_json(receipt_path)
    assert receipt["status"] == "success"
    assert receipt["training"]["stop_reason"] == "validation_plateau"
    assert receipt["training"]["episodes_completed"] == 3
    assert receipt["training"]["continuing_trainer_instances"] == 1
    assert len(receipt["validation_history"]) == 3
    assert all(len(item["rows"]) == 2 for item in receipt["validation_history"])
    assert len({item["checkpoint"]["path"] for item in receipt["validation_history"]}) == 3
    for item in receipt["validation_history"]:
        artifact = tmp_path / "checkpoints" / item["checkpoint"]["path"]
        assert er._sha256_file(artifact) == item["checkpoint"]["sha256"]
        assert all(row["checkpoint_sha256_before"] == item["checkpoint"]["sha256"]
                   for row in item["rows"])
        assert set(er._VALIDATION_METRIC_KEYS).issubset(item["metrics"])
        assert item["metrics"]["steady_delivery_rate"]["sample_level"] == "seed"
    for episode in receipt["episodes"]:
        stats = episode["training_metrics"]
        for key in ("loss", "q_mean", "entropy", "lam", "alpha"):
            assert {"mean", "p95", "max", "n", "missing"}.issubset(stats[key])
    assert {item["phase"] for item in receipt["final_evaluation"]} == {
        "heldout_final",
        "ood_final",
    }
    assert {item["checkpoint_role"] for item in receipt["final_evaluation"]} == {"best", "last"}
    assert sum(item["phase"] == "heldout_final" for item in receipt["final_evaluation"]) == 4
    ood_rows = [item for item in receipt["final_evaluation"] if item["phase"] == "ood_final"]
    assert len(ood_rows) == 4
    assert {item["scenario"] for item in ood_rows} == {"S6_outage_resilience"}
    assert {item["arm"] for item in ood_rows} == {"regional_damage"}
    assert all(item["optimizer_updates"] == 0 for item in receipt["final_evaluation"])
    assert all(
        item["checkpoint_sha256_before"] == item["checkpoint_sha256_after"]
        for item in receipt["final_evaluation"]
    )
    best = tmp_path / "checkpoints" / receipt["checkpoints"]["best"]["path"]
    last = tmp_path / "checkpoints" / receipt["checkpoints"]["last"]["path"]
    assert best.is_file() and last.is_file()
    assert er._sha256_file(best) == receipt["checkpoints"]["best"]["sha256"]
    assert er._sha256_file(last) == receipt["checkpoints"]["last"]["sha256"]
    assert receipt["integrity_semantics"] == "checksum_only_not_authentication"
    assert receipt["identity"]["actual_routing"] == "learned"
    assert receipt["identity"]["actual_execution"] == {
        "kind": "train",
        "cohort": "ddqn_mlp",
        "cohort_suffix": None,
        "routing": "learned",
        "dbpr_rect_box": False,
        "actual_model": {
            "observation": "flat_mean",
            "scope": "shared",
            "policy_mode": "q_greedy",
        },
        "learning_mode": "train",
    }
    assert receipt["training"]["resume_scope"] == "job_level_only"
    assert receipt["training"]["intra_job_resume_supported"] is False
    assert receipt["integrity"]["all_runs_conserved"] is True
    assert receipt["integrity"]["packet_sum"] == receipt["integrity"]["expected_packet_sum"]
    assert receipt["integrity"]["bit_sum"] == receipt["integrity"]["expected_bit_sum"]

    phases = {(row["phase"], row["metric"]) for row in result["aggregates"]}
    assert ("heldout_final", "steady_delivery_rate") in phases
    assert ("ood_final", "filtered_delay_s") in phases
    assert all(
        row["sample_count"] == 2
        for row in result["aggregates"]
        if row["phase"] in ("heldout_final", "ood_final")
        and row["metric"] == "steady_delivery_rate"
    )


def test_nonzero_frozen_evaluation_updates_fail_loudly(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI(frozen_updates=1)
    scenario_api = FakeScenarioAPI()
    plan = er.parse_plan(
        _training_plan(max_episodes=1, min_episodes=1, patience=0)
    )
    plan_dict = plan.as_mapping()
    plan_dict["validation_seeds"] = [71]
    plan_dict["eval_seeds"] = [101]
    result = er.run_experiment(
        plan_dict,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert result["status"] == "failed"
    failure = result["failures"][0]
    assert failure["error_kind"] == "EvaluationInvariantError"
    assert "training_batches==0" in failure["traceback"]


def test_job_selection_and_cohort_output_are_order_independent(tmp_path, source_manifest):
    first_job = _analytic_job(101)
    first_job["arm"] = "arm_a"
    second_job = _analytic_job(102)
    second_job["arm"] = "arm_a"
    jobs = [first_job, second_job]
    first_plan = _base_plan(jobs)
    runner_api_first = FakeRunnerAPI()
    runner_api_second = FakeRunnerAPI()
    submitted_default = []
    submitted_plan = []
    execute_first = _executor(runner_api_first, FakeScenarioAPI())
    execute_second = _executor(runner_api_second, FakeScenarioAPI())

    def record_default(payload):
        submitted_default.append(payload["spec"].seed)
        return execute_first(payload)

    def record_plan(payload):
        submitted_plan.append(payload["spec"].seed)
        return execute_second(payload)

    first = er.run_experiment(
        first_plan,
        tmp_path / "first",
        workers=1,
        executor=record_default,
        source_manifest=source_manifest,
    )
    plan_order = list(reversed(submitted_default))
    by_seed = {job["seed"]: job for job in jobs}
    second_plan = _base_plan([by_seed[seed] for seed in plan_order])
    second = er.run_experiment(
        second_plan,
        tmp_path / "second",
        workers=1,
        job_order="plan",
        executor=record_plan,
        source_manifest=source_manifest,
    )
    assert first["status"] == second["status"] == "success"
    assert submitted_plan == plan_order
    first_ids = sorted(receipt["job_id"] for receipt in first["receipts"])
    second_ids = sorted(receipt["job_id"] for receipt in second["receipts"])
    assert first_ids == second_ids
    first_aggregate = [
        row for row in first["aggregates"] if row["metric"] == "steady_delivery_rate"
    ][0]
    second_aggregate = [
        row for row in second["aggregates"] if row["metric"] == "steady_delivery_rate"
    ][0]
    assert first_aggregate["mean"] == second_aggregate["mean"] == 0.9
    assert first_aggregate["sample_count"] == 2
    [eligibility] = first["measurement_cohort_eligibility"]
    assert eligibility["measurement_eligibility"]["status"] == "not_declared"
    assert (
        eligibility["measurement_eligibility"]["coverage_scope"]
        == "supplied_rows_only"
    )


def test_real_build_scenario_and_real_run_policy_accept_canonical_rows(tmp_path, monkeypatch):
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import leo_fast.runner as real_runner

    try:
        import leo_fast.scenarios as real_scenarios
    except ImportError:
        scenario_path = root / "out/worker-v4-a/leo_fast/scenarios.py"
        if not scenario_path.is_file():
            pytest.skip("actual W4-A scenarios are not available in this isolated overlay")
        spec = importlib.util.spec_from_file_location("leo_fast.scenarios", scenario_path)
        assert spec is not None and spec.loader is not None
        real_scenarios = importlib.util.module_from_spec(spec)
        sys.modules["leo_fast.scenarios"] = real_scenarios
        spec.loader.exec_module(real_scenarios)

    native = _fake_native_core()
    monkeypatch.setitem(sys.modules, "_leo_core", native)
    job = er.JobSpec(
        kind="analytic",
        cohort="shortest_delay",
        scenario="S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        overrides={"duration_s": 0.02, "load_mbps": 1.0},
        config_overrides={"learning": {"mode": "off"}},
    )
    bundle, config = er._materialize_bundle(job, 7, real_scenarios)
    material = er._bundle_material(bundle, config)
    cells, arrivals, outages = er._runner_inputs(material)
    assert isinstance(cells, list)
    assert isinstance(arrivals, list) and all(isinstance(row, dict) for row in arrivals)
    assert isinstance(outages, list) and all(isinstance(row, dict) for row in outages)
    assert not any(hasattr(row, "as_mapping") for row in arrivals + outages)

    packet_count, bit_sum = er._arrival_count_and_bits(arrivals)
    run = er._run_analytic(
        config,
        bundle,
        material,
        cohort=job.cohort,
        runner_api=real_runner,
        input_packet_count=packet_count,
        input_bit_sum=bit_sum,
    )
    assert run["conservation"]["ok"] is True
    assert run["summary"]["ledger"]["emitted_packets"] == packet_count
    assert run["summary"]["ledger"]["emitted_bits"] == bit_sum
    assert run["summary"]["steady_delivery_rate"] == 1.0


def test_source_manifest_missing_hash_native_and_origin_mismatches_fail(tmp_path, source_manifest):
    raw = json.loads(source_manifest.read_text(encoding="utf-8"))
    commit = _commit()
    valid = er._source_manifest_provenance(commit, source_manifest)
    assert valid["manifest_sha256"] == hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    assert valid["native_binding"]["sha256"] == raw["native_binding"]["sha256"]

    bad_hash = copy.deepcopy(raw)
    first_file = sorted(bad_hash["source_files"])[0]
    bad_hash["source_files"][first_file] = "0" * 64
    bad_hash_path = tmp_path / "bad-hash.json"
    bad_hash_path.write_text(json.dumps(bad_hash), encoding="utf-8")
    with pytest.raises(er.PlanError, match="SHA-256 mismatch"):
        er._source_manifest_provenance(commit, bad_hash_path)

    missing = copy.deepcopy(raw)
    missing["source_files"]["missing/not_there.py"] = "1" * 64
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(er.PlanError, match="missing"):
        er._source_manifest_provenance(commit, missing_path)

    bad_native = copy.deepcopy(raw)
    bad_native["native_binding"]["sha256"] = "2" * 64
    bad_native_path = tmp_path / "bad-native.json"
    bad_native_path.write_text(json.dumps(bad_native), encoding="utf-8")
    with pytest.raises(er.PlanError, match="native binding SHA-256 mismatch"):
        er._source_manifest_provenance(commit, bad_native_path)

    rogue_api = FakeRunnerAPI()
    rogue_file = tmp_path / "rogue_runner.py"
    rogue_file.write_text("ROGUE = True\n", encoding="utf-8")
    rogue_api.__file__ = str(rogue_file)
    with pytest.raises(er.PlanError, match="outside source_root|absent from source manifest"):
        er._assert_module_origin(rogue_api, valid, "rogue.runner")


def test_git_mode_without_build_receipt_is_rejected():
    with pytest.raises(er.PlanError):
        er._git_provenance(_commit(), build_receipt=None)


def test_worker_count_is_bounded_and_commit_mismatch_fails_before_execution(tmp_path, source_manifest):
    with pytest.raises(er.PlanError, match="workers"):
        er.run_experiment(_base_plan([_analytic_job()]), tmp_path, workers=17)
    with pytest.raises(er.PlanError, match="provenance cannot be disabled"):
        er.run_experiment(
            _base_plan([_analytic_job()]),
            tmp_path / "no-provenance",
            workers=1,
            verify_git=False,
        )
    bad_plan = _base_plan([_analytic_job()])
    bad_plan["source_commit"] = "0" * 40
    with pytest.raises(er.PlanError, match="does not match"):
        er.run_experiment(
            bad_plan,
            tmp_path,
            workers=1,
            executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
            source_manifest=source_manifest,
        )


def test_explicit_gpu_workers_reaches_the_locked_scheduler(tmp_path, source_manifest):
    plan = _training_plan()
    for job in plan["jobs"]:
        job["device"] = "cuda"
    with pytest.raises(er.PlanError, match="set gpu_workers explicitly"):
        er.run_experiment(plan, tmp_path, workers=4, source_manifest=source_manifest)
    results = er.run_experiment(
        plan, tmp_path, gpu_workers=4, source_manifest=source_manifest,
        executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
    )
    assert results["workers"] == 4
    assert results["status"] == "success"


def test_auto_worker_memory_cannot_bypass_cuda_guard(tmp_path, source_manifest):
    plan = _training_plan()
    for job in plan["jobs"]:
        job["device"] = "cuda"
    with pytest.raises(er.PlanError, match="set gpu_workers explicitly"):
        er.run_experiment(
            plan,
            tmp_path,
            workers=4,
            worker_memory_mib=1024,
            auto_worker_memory=True,
            source_manifest=source_manifest,
        )


def test_brick_llb_gets_a_resumable_skip_receipt(tmp_path, source_manifest):
    job = _analytic_job(cohort="llb")
    job["config_overrides"].update(routing="llb", orbit={"topology_kind": "brick_3isl"})
    runner = FakeRunnerAPI()
    plan = _base_plan([job])
    kwargs = dict(
        source_manifest=source_manifest, executor=_executor(runner, FakeScenarioAPI())
    )
    for _ in range(2):
        results = er.run_experiment(plan, tmp_path, **kwargs)
        assert results["status"] == "success"
        assert results["receipts"] == []
        [row] = results["job_statuses"]
        assert row["status"] == "skipped_unsupported_topology"
        receipt = er._load_json(row["receipt_path"])
        er._verify_seal(receipt)
        assert receipt["skip"] == {"routing": "llb", "topology_kind": "brick_3isl"}
    assert not runner.run_policy_calls


def test_parent_accepts_verified_resume_with_nonfinite_metrics(tmp_path):
    path = tmp_path / "receipt.json"
    receipt = er._seal_receipt({"summary": {"mice_mean_fct_s": float("nan")}})
    er.write_receipt(path, receipt)
    er._persist_job_result({
        "status": "resumed", "receipt_path": str(path), "receipt": er._load_json(path)
    })


def test_all_native_scalar_metrics_have_report_directions():
    metrics = {
        key for key, value_type in get_type_hints(er.NativeSummary).items()
        if value_type in (int, float)
    }
    assert metrics <= er.METRIC_DIRECTIONS.keys()


def test_matrix_binds_capacity_artifact_to_scale_load_and_stimulus(tmp_path):
    from cpp_core.benchmarks import v21_matrix as matrix

    capacities = {}
    details = {}
    target_capacities = dict(zip(matrix.S1_AVAILABLE_SCALES, (120.0, 160.0, 200.0, 240.0), strict=True))
    for label, scale, scenario, pairs, hour in matrix._capacity_scopes(matrix.S1_AVAILABLE_SCALES):
        capacity = target_capacities.get(label)
        capacities[label] = capacity
        details[label] = {
            "status": "infeasible" if capacity is None else "optimal",
            "graph": {
                "name": scenario, "scale": scale, "pairs": [list(pair) for pair in pairs],
                "snapshot_epoch_s": 0.0, "demand_utc_start_hour": hour, "demand_bin_midpoint_s": 0.5,
                "isl_mbps": 100.0, "access_mbps": 300.0,
            },
            "solution": {
                "objective": "min_mlu", "calibrated_load_mbps": capacity,
                "target_link_utilization": 1.0, "candidate_path_limit": 10,
                "metadata": {"demand_mode": "fixed_mix"},
            },
        }
    commit = _commit()
    artifact = {**capacities, "source_commit": commit, "demand_mode": "fixed_mix",
                "snapshot_evidence": details}
    path = tmp_path / "capacity.json"
    path.write_text(json.dumps(artifact))
    values, calibration = matrix._load_fixed_mix_capacity(path, commit, s1_scales=matrix.S1_AVAILABLE_SCALES)
    assert calibration["artifact_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    plan = matrix.analytic_plan(
        commit, "fast", values, calibration=calibration, s1_scales=matrix.S1_AVAILABLE_SCALES
    )
    parsed = er.parse_plan(plan)
    ratio_jobs = [
        job for job in parsed.jobs
        if job.cohort == "t1__rho0.85__shortest_delay" and job.seed == 101
    ]
    assert [(job.scale, job.overrides["load_mbps"]) for job in ratio_jobs] == [
        (matrix.SMALL, 102.0), ("tier1p5_288", 136.0), ("tier1p5_588", 170.0), (matrix.LARGE, 204.0),
    ]
    assert all(job.fixed_mix_load == {"reference": job.scale, "rho": 0.85} for job in ratio_jobs)
    assert set(parsed.metadata["delivery_comparisons"]) == {"s3_isl_only", "s3_gsl_coupled"}

    for key, value, message in (
        ("load_mbps", 204.0, "capacity_mbps"),
        ("isl_mbps", 200.0, "differs"),
        ("corridor_pairs", [["sydney", "tokyo"]], "differs"),
    ):
        altered = copy.deepcopy(plan)
        altered["jobs"][0]["overrides"][key] = value
        with pytest.raises(er.PlanError, match=message):
            er.parse_plan(altered)
    altered = copy.deepcopy(plan)
    altered["jobs"][0]["fixed_mix_load"]["reference"] = matrix.LARGE
    with pytest.raises(er.PlanError, match="does not cover"):
        er.parse_plan(altered)

    details[matrix.LARGE]["graph"]["scale"] = matrix.SMALL
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="snapshot scope"):
        matrix._load_fixed_mix_capacity(path, commit)


def test_delivery_comparison_report_pairs_seed_inputs_and_applies_declared_effect(
    tmp_path, source_manifest,
):
    routes = ("shortest_delay", "composite_spf")
    jobs = [_analytic_job(seed, route) for route in routes for seed in (101, 102)]
    for job in jobs:
        job["config_overrides"]["routing"] = job["cohort"]
        job["config_overrides"]["control"] = {
            "interval_s": 0.005 if job["cohort"] == routes[0] else 0.05,
        }
    plan = _base_plan(jobs)
    plan["metadata"]["delivery_comparisons"] = {"pair": {
        "scenario": jobs[0]["scenario"], "scale": jobs[0]["scale"], "arm": jobs[0]["arm"],
        "cohorts": list(routes), "minimum_effect_pp": 0.5,
    }}

    class SmallEffectRunner(FakeRunnerAPI):
        def run_policy(self, config, *args, **kwargs):
            summary = super().run_policy(config, *args, **kwargs)
            summary["steady_emitted_packets"] = 10_000
            if config["routing"] == routes[1]:
                summary["steady_delivery_rate"] += 0.0016
            return summary

    result = er.run_experiment(
        plan, tmp_path / "paired", workers=1,
        executor=_executor(SmallEffectRunner(), FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert result["status"] == "success", result["failures"]
    [comparison] = result["delivery_comparisons"]
    assert comparison["status"] == "observed_separation_below_threshold"
    assert comparison["max_absolute_matched_mean_pp"] == pytest.approx(0.16)
    assert comparison["spread_pp_by_seed"] == pytest.approx({"101": 0.16, "102": 0.16})
    assert er._load_json(Path(result["paths"]["cohort_summary_json"]))["delivery_comparisons"] == [
        comparison
    ]
    evidence = result["measurement_cohort_eligibility"]
    receipts = result["receipts"]
    parsed = er.parse_plan(plan)
    [missing] = er._assess_delivery_comparisons(parsed, receipts[:-1], evidence)
    assert missing["status"] == "incomplete"
    assert len(missing["missing"]) == 1

    unmatched = copy.deepcopy(receipts)
    unmatched[0]["identity"]["input_sha256"] = "a" * 64
    [mismatch] = er._assess_delivery_comparisons(parsed, unmatched, evidence)
    assert mismatch["status"] == "incomparable"
    assert mismatch["unmatched_input_seeds"] == [unmatched[0]["identity"]["job"]["seed"]]

    unverifiable_physics = copy.deepcopy(receipts)
    del unverifiable_physics[0]["identity"]["comparison_physics"]
    [old_receipt] = er._assess_delivery_comparisons(parsed, unverifiable_physics, evidence)
    assert old_receipt["status"] == "incomparable"
    assert old_receipt["unmatched_physics_seeds"] == [
        unverifiable_physics[0]["identity"]["job"]["seed"]
    ]

    different_exposure = copy.deepcopy(receipts)
    different_exposure[0]["summary"]["steady_emitted_packets"] = 9_999
    [unequal] = er._assess_delivery_comparisons(parsed, different_exposure, evidence)
    assert unequal["status"] == "incomparable"
    assert unequal["unmatched_denominator_seeds"] == [
        different_exposure[0]["identity"]["job"]["seed"]
    ]

    plan["metadata"]["delivery_comparisons"]["pair"]["minimum_effect_pp"] = None
    [descriptive] = er._assess_delivery_comparisons(er.parse_plan(plan), receipts, evidence)
    assert descriptive["status"] == "threshold_undeclared"

    with pytest.raises(er.PlanError, match="same planned seeds"):
        er.parse_plan({**plan, "jobs": jobs[:-1]})


def test_s3_delivery_comparison_requires_steady_attribution_even_for_old_pass():
    scenario, scale, arm = "S3_regional_surge", "tier1_66", "gsl_coupled"
    routes = ("shortest_delay", "composite_spf")
    jobs = [_analytic_job(101, route) for route in routes]
    for job in jobs:
        job.update(scenario=scenario, scale=scale, arm=arm)
    raw_plan = _base_plan(jobs)
    raw_plan["metadata"]["delivery_comparisons"] = {"pair": {
        "scenario": scenario, "scale": scale, "arm": arm,
        "cohorts": list(routes), "minimum_effect_pp": 0.5,
    }}
    plan = er.parse_plan(raw_plan)
    summary = {
        **_steady_summary(access=1, delivered=50),
        "steady_delivery_rate": 50 / 51,
        "steady_shared_gateway_queue_full": 1,
        "first_steady_isl_queue_drop_s": math.nan,
        "first_steady_shared_gateway_drop_s": 3.0,
    }
    receipts = [{
        "status": "success",
        "identity": {"job": job, "input_sha256": "a" * 64, "comparison_physics": {"links": {}}},
        "summary": summary,
        "bottleneck_attribution": er.assess_s3_bottleneck(summary, arm),
    } for job in jobs]
    eligibility = [{
        "cohort": route, "scenario": scenario, "scale": scale, "arm": arm,
        "phase": "analytic", "measurement_eligibility": {"premise": None},
    } for route in routes]

    [steady] = er._assess_delivery_comparisons(plan, receipts, eligibility)
    assert steady["status"] == "observed_separation_below_threshold"
    receipts[0]["bottleneck_attribution"] = {"declared_arm": arm, "status": "pass"}
    [legacy] = er._assess_delivery_comparisons(plan, receipts, eligibility)
    assert legacy["status"] == "measurement_premise_unmet"
    assert legacy["s3_premise_unmet"] == [{"cohort": routes[0], "seed": 101}]


def test_delivery_comparison_rejects_different_physical_link_rates(tmp_path, source_manifest):
    routes = ("shortest_delay", "composite_spf")
    jobs = [_analytic_job(101, route) for route in routes]
    for job, rate in zip(jobs, (100_000_000, 400_000_000), strict=True):
        job["config_overrides"]["routing"] = job["cohort"]
        job["config_overrides"]["links"] = {"isl": {"constant_bps": rate}}
    plan = _base_plan(jobs)
    plan["metadata"]["delivery_comparisons"] = {"pair": {
        "scenario": jobs[0]["scenario"], "scale": jobs[0]["scale"], "arm": jobs[0]["arm"],
        "cohorts": list(routes), "minimum_effect_pp": 0.5,
    }}
    class LinkRateRunner(FakeRunnerAPI):
        def run_policy(self, config, *args, **kwargs):
            summary = super().run_policy(config, *args, **kwargs)
            summary["steady_emitted_packets"] = 2
            summary["steady_delivery_rate"] = (
                0.6 if config["links"]["isl"]["constant_bps"] == 100_000_000 else 0.9
            )
            return summary

    result = er.run_experiment(
        plan, tmp_path / "different-link-rates", workers=1,
        executor=_executor(LinkRateRunner(), FakeScenarioAPI()),
        source_manifest=source_manifest,
    )
    assert result["status"] == "success", result["failures"]
    assert len({r["identity"]["input_sha256"] for r in result["receipts"]}) == 1
    [comparison] = result["delivery_comparisons"]
    assert comparison["status"] == "incomparable"
    assert comparison["unmatched_physics_seeds"] == [101]
    assert "matched_pair_effects" not in comparison


def test_s7_matrix_requires_a_declared_load_and_matches_controls():
    from collections import Counter
    from cpp_core.benchmarks.v21_matrix import SMALL, LARGE, analytic_plan

    calibration = {
        SMALL: 300.0, LARGE: 300.0, "s4_tier1_66": None, "s7_tier1_66": None,
        **{f"utc{hour:02}_tier1_66": None for hour in (2, 8, 14, 20)},
    }
    uncalibrated = analytic_plan(_commit(), "fast", calibration)
    assert "s7_tier1_66" in uncalibrated["metadata"]["omitted_strata_without_fixed_mix_capacity"]
    assert not any(job["cohort"].startswith("t5__") for job in uncalibrated["jobs"])
    plan = analytic_plan(_commit(), "fast", calibration, s7_absolute_mbps=1100.0)
    jobs = [job for job in plan["jobs"] if job["cohort"].startswith("t5__")]
    assert len(jobs) == 525
    assert plan["metadata"]["s7_load_basis"] == "absolute_mbps"
    assert {job["overrides"]["load_mbps"] for job in jobs} == {1100.0}
    for job in jobs:
        cfg = job["config_overrides"]
        assert cfg["control"] == {"enabled": True, "interval_s": 0.005, "vis_k": 2}
        assert cfg["packet_pool_capacity"] == 1_500_000
        assert cfg["routing_params"]["attempt_isl_admission"] is False
    assert Counter(job["config_overrides"]["routing"] for job in jobs) == {
        policy: 105 for policy in ("shortest_delay", "composite_spf", "elb", "dbpr", "brace")
    }
    treatments = Counter(
        next(
            prefix for prefix in ("flowlet_classic", "flowlet_cong_break", "flowlet_max_age", "flowlet_guarded", "packet")
            if job["cohort"].split("__", 2)[1].startswith(prefix + "_")
        )
        for job in jobs
    )
    assert treatments == {
        "packet": 105,
        "flowlet_classic": 105,
        "flowlet_cong_break": 105,
        "flowlet_max_age": 105,
        "flowlet_guarded": 105,
    }
    guarded = next(
        job
        for job in jobs
        if job["cohort"].split("__", 2)[1].startswith("flowlet_guarded_")
    )
    assert {
        "granularity": "flowlet",
        "flowlet_congestion_break_ratio": 0.75,
        "flowlet_break_cooldown_s": 0.05,
        "flowlet_max_age_s": 0.2,
    }.items() <= guarded["config_overrides"].items()
    er.parse_plan(plan)


def test_v21_training_plan_binds_all_six_distinct_model_cohorts():
    from cpp_core.benchmarks.v21_matrix import SMALL, training_plan

    plan = er.parse_plan(training_plan(_commit(), "fast", {SMALL: 100.0}, 0.5))
    assert len({job.cohort for job in plan.jobs}) == 6
    assert {job.overrides["control_vis_k"] for job in plan.jobs} == {2}
    for job in plan.jobs:
        config = job.config_overrides
        bound, semantics = er._bind_cohort_execution(job.kind, job.cohort, config)
        assert bound["routing"] == config["routing"]
        model = config["learning"]["model"]
        assert semantics["actual_model"]["observation"] == model["observation"]
        if model["observation"] == "gat":
            assert semantics["actual_model"]["gat_layers"] == model["gat_layers"]
    gat_job = next(job for job in plan.jobs if job.cohort == "ddqn_gat_l2")
    mismatched = copy.deepcopy(gat_job.config_overrides)
    mismatched["learning"]["model"]["gat_layers"] = 1
    with pytest.raises(er.PlanError, match="gat_layers=2"):
        er._bind_cohort_execution(gat_job.kind, gat_job.cohort, mismatched)


def test_g7_uses_full_paired_inputs_and_requires_every_training_job(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from cpp_core.benchmarks.v21_matrix import SMALL, run_g7_frozen, training_plan
    from leo_fast import experiment_runner, runner, scenarios

    training_commit = "1" * 40
    evaluation_commit = "2" * 40
    raw_plan = training_plan(training_commit, "fast", {SMALL: 100.0}, 0.5)
    raw_plan["jobs"] = [job for job in raw_plan["jobs"] if job["cohort"] == "residual_bp"]
    for job in raw_plan["jobs"]:
        job["scenario"] = "S10_solar_rain_lfa"
        job["overrides"] = {"duration_s": 12.0}
    path = tmp_path / "training.json"
    path.write_text(json.dumps(raw_plan))
    plan = experiment_runner.parse_plan(raw_plan)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()

    provenance = {
        "mode": "git", "source_commit": training_commit, "runner_sha256": "3" * 64,
        "native_binding": {"sha256": "4" * 64}, "runtime_dependencies": {},
        "trust_semantics": experiment_runner.TRUST_SEMANTICS,
        "source_tree_git_sha1": "5" * 40, "native_build_receipt": {"sha256": "6" * 64},
    }
    provenance_identity = {
        "mode": "git", "source_commit": training_commit, "runner_sha256": "3" * 64,
        "native_binding_sha256": "4" * 64, "runtime_dependencies": {},
        "trust_semantics": experiment_runner.TRUST_SEMANTICS,
        "source_tree_git_sha1": "5" * 40, "native_build_receipt_sha256": "6" * 64,
    }

    def write_receipt(job):
        name = f"{job.seed}.pt"
        weights = f"best-weight-data-{job.seed}".encode()
        (checkpoints / name).write_bytes(weights)
        recipe = experiment_runner._recipe_payload(plan, job, provenance["runner_sha256"])
        identity = {
            "job": job.as_mapping(), "source_commit": training_commit,
            "source_provenance": provenance, "runner_sha256": provenance["runner_sha256"],
            "execution": recipe["execution"],
        }
        stamp = "2026-12-04T00:00:00+00:00"
        conservation = experiment_runner._conservation_record(
            {"ledger": {"emitted_packets": 1, "emitted_bits": 12000, "packets": [1], "bits": [12000]}},
            input_packet_count=1, input_bit_sum=12000,
        )
        receipt = experiment_runner._success_receipt(
            recipe_id=experiment_runner._recipe_id(plan, job, provenance["runner_sha256"], provenance_identity),
            identity=identity, started_at=stamp, finished_at=stamp, wall_s=1.0,
            runs=[{"label": "train_episode_0000", "conservation": conservation}],
            checkpoints={"best": {
                "path": name, "bytes": len(weights), "sha256": hashlib.sha256(weights).hexdigest(),
            }},
        )
        (receipts / f"{job.seed}.json").write_text(json.dumps(receipt))

    outage = {"kind": "gsl", "target_id": 0, "t_start": 1.0, "t_end": 2.0, "rate_scale": 0.0}
    ephemeris = types.SimpleNamespace(
        dt_s=1.0, start_utc=datetime(2026, 12, 4, tzinfo=timezone.utc),
        satellite_ids=("a",), ecef_km=[[[7000, 0, 0]], [[7000, 1, 0]]],
    )
    topology = types.SimpleNamespace(as_mapping=lambda: {"satellites": 1, "edges": []})
    calls = []

    def build_scenario(scenario, scale, seed, **overrides):
        return types.SimpleNamespace(
            name=scenario, scale=scale, seed=seed,
            config={"seed": seed}, cells=[[0.0, 0.0]],
            arrivals=[{"bits": 12000}], outages=[outage],
            ephemeris=ephemeris, topology=topology,
            metadata={"elephant_flow_ids": [7], "mice_flow_ids": [8]},
        )

    def run_policy(cfg, cells, trace, outages, **kwargs):
        assert cfg["seed"] == 301 and cfg["learning"]["mode"] == "frozen"
        assert outages == [outage] and kwargs["ephemeris"] is ephemeris
        assert kwargs["topology"] is topology and kwargs["flow_classes"] == ((7,), (8,))
        assert cfg["routing_params"]["hybrid_residual_prior"] == (cfg["routing"] == "hybrid_table_dql")
        calls.append((cfg, Path(kwargs["checkpoint"]).name))
        direct = cfg["routing"] == "residual_bp"
        flowlet = cfg["granularity"] == "flowlet"
        return {
            "steady_delivery_rate": 0.8 if direct else 1.0,
            "mean_proc_wait_s": 0.001 if flowlet else 0.01,
            "proc_wait_p99_s": 0.02, "rl_fallback_rate": 0.2,
            "rl_actual_inferences": 3 if flowlet else 6, "filtered_delay_s": 0.2,
            "transitions": 0, "training_batches": 0,
            "ledger": {"emitted_packets": 1, "emitted_bits": 12000, "packets": [1], "bits": [12000]},
        }

    monkeypatch.setattr(scenarios, "build_scenario", build_scenario)
    monkeypatch.setattr(runner, "run_policy", run_policy)
    monkeypatch.setattr(experiment_runner, "_git_provenance", lambda commit, **kw: {"source_commit": commit})
    monkeypatch.setattr(experiment_runner, "_assert_runtime_origins", lambda *args: None)
    monkeypatch.setattr(experiment_runner, "_assert_module_origin", lambda *args: None)

    write_receipt(plan.jobs[0])
    with pytest.raises(ValueError, match="1 of 2 jobs missing"):
        run_g7_frozen(tmp_path, training_plan_path=path, evaluation_commit=evaluation_commit)
    assert not calls

    write_receipt(plan.jobs[1])
    changed_settings = copy.deepcopy(raw_plan)
    changed_settings["training"]["min_delta"] *= 2
    changed = tmp_path / "changed-training.json"
    changed.write_text(json.dumps(changed_settings))
    with pytest.raises(ValueError, match="does not bind the declared plan"):
        run_g7_frozen(tmp_path, training_plan_path=changed, evaluation_commit=evaluation_commit)
    assert not calls

    result = run_g7_frozen(tmp_path, training_plan_path=path, evaluation_commit=evaluation_commit)
    assert result["status"] == "pass"
    assert len(calls) == len(result["receipts"]) == 6
    assert len(result["summary"]) == 2
    for row in result["receipts"]:
        experiment_runner._verify_seal(row)
        assert row["source_commit"] == evaluation_commit
        assert row["training_source_commit"] == training_commit
    assert len({row["input_sha256"] for row in result["receipts"]}) == 1


def test_training_derived_episode_seed_cannot_overlap_heldout_sets():
    for target in ("validation_seeds", "eval_seeds"):
        plan = _training_plan()
        plan[target] = [er._derive_episode_seed(11, 1)]
        with pytest.raises(er.PlanError, match="derived training episode seed overlaps"):
            er.parse_plan(plan)


def test_analytic_cohort_routing_contract_rejects_oracle_escape():
    plan = _base_plan([_analytic_job()])
    plan["jobs"][0]["config_overrides"] = {
        "learning": {"mode": "off"},
        "routing": "oracle",
    }
    parsed = er.parse_plan(plan)
    with pytest.raises(er.PlanError, match="requires routing"):
        er._run_analytic(
            parsed.jobs[0].config_overrides,
            types.SimpleNamespace(ephemeris=None, topology=None),
            {"cells": [], "arrivals": [{"bits": 8}], "outages": []},
            cohort="shortest_delay",
            runner_api=FakeRunnerAPI(),
            input_packet_count=1,
            input_bit_sum=8,
        )

    unknown = _base_plan([_analytic_job()])
    unknown["jobs"][0]["cohort"] = "not-a-cohort"
    with pytest.raises(er.PlanError, match="recognized analytic routing suffix"):
        er.parse_plan(unknown)


@pytest.mark.parametrize("bad_value", [1.9, "2", True, -1])
def test_conservation_ledger_requires_exact_nonnegative_int(bad_value):
    summary = {
        "ledger": {
            "emitted_packets": 1,
            "emitted_bits": 1,
            "packets": [bad_value],
            "bits": [bad_value],
        }
    }
    with pytest.raises(er.ConservationError, match="exact int|non-negative"):
        er._conservation_record(summary, input_packet_count=1, input_bit_sum=1)


@pytest.mark.parametrize("bad_value", [1.9, "1", True])
def test_receipt_integrity_rejects_coerced_conservation_fields(bad_value):
    run = {
        "label": "bad",
        "conservation": {
            "ok": True,
            "packet_sum": bad_value,
            "bit_sum": 1,
            "expected_packets": 1,
            "expected_bits": 1,
            "packet_diff": 0,
            "bit_diff": 0,
            "ingress_packet_diff": 0,
            "ingress_bit_diff": 0,
        },
    }
    with pytest.raises(er.ConservationError, match="exact int|non-negative"):
        er._receipt_integrity([run])


def _training_result_with_bad_stopping_metric(monkeypatch, tmp_path, source_manifest, mode: str):
    runner_api = FakeRunnerAPI()
    original_run_policy = runner_api.run_policy

    def run_policy(config, cells, arrivals, outages=(), **kwargs):
        result = original_run_policy(config, cells, arrivals, outages, **kwargs)
        if config["learning"]["mode"] == "frozen" and config["seed"] == 72:
            if mode == "missing":
                result.pop("steady_delivery_rate")
            else:
                result["steady_delivery_rate"] = float("inf")
        return result

    monkeypatch.setattr(runner_api, "run_policy", run_policy)
    plan = er.parse_plan(_training_plan(max_episodes=1, min_episodes=1, patience=0))
    plan_dict = plan.as_mapping()
    plan_dict["validation_seeds"] = [71, 72]
    plan_dict["eval_seeds"] = [101]
    return er.run_experiment(
        plan_dict,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, FakeScenarioAPI()),
        source_manifest=source_manifest,
    )


def test_stopping_metric_missing_for_one_validation_seed_fails(tmp_path, source_manifest, monkeypatch):
    result = _training_result_with_bad_stopping_metric(
        monkeypatch, tmp_path, source_manifest, "missing"
    )
    assert result["status"] == "failed"
    assert result["failures"][0]["error_kind"] == "EvaluationInvariantError"
    assert "every validation seed" in result["failures"][0]["traceback"]


def test_stopping_metric_infinite_for_one_validation_seed_fails(tmp_path, source_manifest, monkeypatch):
    result = _training_result_with_bad_stopping_metric(
        monkeypatch, tmp_path, source_manifest, "infinite"
    )
    assert result["status"] == "failed"
    assert result["failures"][0]["error_kind"] == "EvaluationInvariantError"
    assert "missing/non-finite" in result["failures"][0]["traceback"]


def test_checkpoint_missing_on_resume_is_rejected(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    plan = er.parse_plan(_training_plan(max_episodes=1, min_episodes=1, patience=0))
    plan_dict = plan.as_mapping()
    plan_dict["validation_seeds"] = [71]
    plan_dict["eval_seeds"] = [101]
    first = er.run_experiment(
        plan_dict,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert first["status"] == "success", first["failures"]
    receipt = first["receipts"][0]
    last_path = tmp_path / "checkpoints" / receipt["checkpoints"]["last"]["path"]
    last_path.unlink()
    second = er.run_experiment(
        plan_dict,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert second["status"] == "failed"
    assert second["failures"][0]["error_kind"] == "ReceiptError"
    assert "missing" in second["failures"][0]["error"]


def test_checkpoint_artifacts_reject_path_escape_and_hash_mismatch(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with pytest.raises(er.ReceiptError, match="escapes|within"):
        er._checkpoint_record_path(
            checkpoint_dir,
            "best",
            {"path": "../escape.pt", "sha256": digest, "bytes": checkpoint.stat().st_size},
        )
    checkpoint.write_bytes(b"changed")
    with pytest.raises(er.ReceiptError, match="size mismatch|SHA-256 mismatch"):
        er._checkpoint_record_path(
            checkpoint_dir,
            "best",
            {"path": "best.pt", "sha256": digest, "bytes": len(b"checkpoint")},
        )


def test_native_build_receipt_binds_tree_and_binding(tmp_path, monkeypatch):
    native = tmp_path / "_leo_core.so"
    native.write_bytes(b"native")
    native_sha = hashlib.sha256(native.read_bytes()).hexdigest()
    commit = "a" * 40
    tree = "b" * 40
    native_record = {"path": str(native), "sha256": native_sha}
    receipt = {
        "schema_version": er.BUILD_RECEIPT_SCHEMA,
        "source_commit": commit,
        "source_tree_git_sha1": tree,
        "native_binding_sha256": native_sha,
        "native_binding_path": str(native),
        "build_id": "test-build",
        "build_command": ["cmake", "--build", "out/m4-release"],
        "trust_semantics": er.TRUST_SEMANTICS,
    }
    path = tmp_path / "build-receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.delenv("LEO_FAST_BUILD_RECEIPT", raising=False)
    with pytest.raises(er.PlanError, match="requires --build-receipt"):
        er._native_build_receipt_provenance(
            source_commit=commit,
            source_tree_git_sha1=tree,
            native_binding=native_record,
            build_receipt=None,
        )
    provenance = er._native_build_receipt_provenance(
        source_commit=commit,
        source_tree_git_sha1=tree,
        native_binding=native_record,
        build_receipt=path,
    )
    assert provenance["native_binding_sha256"] == native_sha
    assert provenance["build_command"] == ["cmake", "--build", "out/m4-release"]
    assert provenance["trust_semantics"] == er.TRUST_SEMANTICS
    bad = dict(receipt)
    bad["source_tree_git_sha1"] = "c" * 40
    bad_path = tmp_path / "bad-build-receipt.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(er.PlanError, match="source_tree_git_sha1"):
        er._native_build_receipt_provenance(
            source_commit=commit,
            source_tree_git_sha1=tree,
            native_binding=native_record,
            build_receipt=bad_path,
        )
    missing_command = dict(receipt)
    missing_command.pop("build_command")
    missing_command_path = tmp_path / "missing-command.json"
    missing_command_path.write_text(json.dumps(missing_command), encoding="utf-8")
    with pytest.raises(er.PlanError, match="missing fields: build_command"):
        er._native_build_receipt_provenance(
            source_commit=commit,
            source_tree_git_sha1=tree,
            native_binding=native_record,
            build_receipt=missing_command_path,
        )
    bad_trust = dict(receipt)
    bad_trust["trust_semantics"] = "authenticated"
    bad_trust_path = tmp_path / "bad-trust.json"
    bad_trust_path.write_text(json.dumps(bad_trust), encoding="utf-8")
    with pytest.raises(er.PlanError, match="trust_semantics"):
        er._native_build_receipt_provenance(
            source_commit=commit,
            source_tree_git_sha1=tree,
            native_binding=native_record,
            build_receipt=bad_trust_path,
        )


def test_git_mode_requires_matching_build_receipt(tmp_path, monkeypatch):
    root = _repo_root()
    head = _commit()
    tree = "d" * 40
    native = tmp_path / "_leo_core.so"
    native.write_bytes(b"native")
    native_sha = hashlib.sha256(native.read_bytes()).hexdigest()
    native_record = {"path": str(native), "sha256": native_sha}

    def fake_git(_repo, *args):
        if args == ("rev-parse", "--show-toplevel"):
            return str(root)
        if args == ("rev-parse", "HEAD"):
            return head
        if args == ("rev-parse", "HEAD^{tree}"):
            return tree
        if args and args[0] == "status":
            return ""
        if args and args[0] == "ls-files":
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(er, "_git", fake_git)
    monkeypatch.setattr(er, "_native_binding_record", lambda **_kwargs: native_record)
    monkeypatch.delenv("LEO_FAST_BUILD_RECEIPT", raising=False)
    with pytest.raises(er.PlanError, match="requires --build-receipt"):
        er._git_provenance(head)
    build = {
        "schema_version": er.BUILD_RECEIPT_SCHEMA,
        "source_commit": head,
        "source_tree_git_sha1": tree,
        "native_binding_sha256": native_sha,
        "native_binding_path": str(native),
        "build_id": "git-test-build",
        "build_command": "cmake --build out/m4-release",
        "trust_semantics": er.TRUST_SEMANTICS,
    }
    build_path = tmp_path / "build.json"
    build_path.write_text(json.dumps(build), encoding="utf-8")
    provenance = er._git_provenance(head, build_receipt=build_path)
    assert provenance["native_build_receipt"]["sha256"] == hashlib.sha256(
        build_path.read_bytes()
    ).hexdigest()


def test_cohort_markdown_includes_scale_arm_sample_count_and_checkpoint_role(tmp_path):
    row = {
        "cohort": "shortest_delay",
        "scenario": "S1_gravity_corridor",
        "phase": "heldout_final",
        "checkpoint_role": "last",
        "scale": "tier2_1584",
        "arm": "arm_a",
        "metric": "goodput_bps",
        "direction": "higher",
        "sample_level": "seed",
        "sample_count": 3,
        "n": 2,
        "missing": 1,
        "mean": 10.0,
        "sd": 1.0,
        "ci95_low": 9.0,
        "ci95_high": 11.0,
        "median": 10.0,
        "worst": 9.0,
        "ci_method": "student_t_95",
        "notes": [],
    }
    er._write_cohort_reports(tmp_path, aggregates=[row], failures=[])
    markdown = (tmp_path / "cohort_summary.md").read_text(encoding="utf-8")
    header = next(line for line in markdown.splitlines() if line.startswith("| cohort"))
    assert "checkpoint_role" in header
    assert "scale" in header
    assert "arm" in header
    assert "sample_count" in header
    data_row = next(line for line in markdown.splitlines() if "tier2_1584" in line)
    assert "arm_a" in data_row
    assert "| 3 |" in data_row


def test_bundle_missing_outages_fails_loudly(tmp_path):
    bundle = types.SimpleNamespace(
        name="S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        config={"seed": 7},
        cells=(),
        arrivals=(),
        ephemeris=None,
        topology=None,
        variant=lambda _name: bundle,
    )
    scenario_api = types.SimpleNamespace(build_scenario=lambda *args, **kwargs: bundle)
    spec = er.JobSpec(
        kind="analytic",
        cohort="shortest_delay",
        scenario="S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        config_overrides={},
    )
    _, config = er._materialize_bundle(spec, 7, scenario_api)
    with pytest.raises(er.PlanError, match="outages"):
        er._bundle_material(bundle, config)


def test_single_thread_context_restores_torch_thread_count(monkeypatch):
    class FakeTorch:
        def __init__(self):
            self.threads = 4

        def get_num_threads(self):
            return self.threads

        def set_num_threads(self, value):
            self.threads = int(value)

    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    with er._single_thread_parent_environment():
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == 4


def test_training_metric_stats_accepts_known_event_and_nested_numeric_fields():
    stats = er._training_metric_stats([
        {
            "event": "train",
            "loss": 1.5,
            "timing_s": {"train_step": 0.25},
            "checkpoint": {
                "steps": 7,
                "load_s": 0.1,
                "path": "/tmp/checkpoint.pt",
                "saved": False,
            },
        }
    ])
    assert stats["categorical"] == {"event": {"train": 1}}
    assert stats["timing_s.train_step"]["mean"] == 0.25
    assert stats["checkpoint.steps"]["mean"] == 7.0
    assert stats["checkpoint.load_s"]["mean"] == 0.1
    assert "checkpoint.path" not in stats
    assert "checkpoint.saved" not in stats


def test_non_numeric_training_metric_fails_loudly():
    with pytest.raises(TypeError, match="must be numeric or None"):
        er._training_metric_stats([{"loss": "not-a-number"}])


def test_m4_release_extension_is_loaded_and_exposes_v2_binding():
    module = sys.modules.get("_leo_core")
    assert module is not None
    extension = Path(module.__file__).resolve()
    assert _M4_RELEASE_EXTENSION is not None
    assert extension == _M4_RELEASE_EXTENSION
    assert hasattr(module, "TopologyKind")
    assert hasattr(module.Simulation, "set_probe_flows")



def test_complete_training_receipt_resumes_with_verified_best_and_last_artifacts(
    tmp_path, source_manifest
):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    plan = er.parse_plan(_training_plan(max_episodes=1, min_episodes=1, patience=0))
    plan_dict = plan.as_mapping()
    plan_dict["validation_seeds"] = [71]
    plan_dict["eval_seeds"] = [101]
    first = er.run_experiment(
        plan_dict,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert first["status"] == "success", first["failures"]
    calls_after_first = len(runner_api.run_policy_calls)
    second = er.run_experiment(
        plan_dict,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert second["status"] == "success", second["failures"]
    assert len(runner_api.run_policy_calls) == calls_after_first
    receipt = second["receipts"][0]
    assert receipt["training"]["resume_scope"] == "job_level_only"
    assert receipt["integrity_semantics"] == "checksum_only_not_authentication"
    assert {
        (row["phase"], row["checkpoint_role"])
        for row in receipt["final_evaluation"]
    } == {
        ("heldout_final", "best"),
        ("heldout_final", "last"),
        ("ood_final", "best"),
        ("ood_final", "last"),
    }


def test_run_experiment_revalidates_even_explicit_experiment_plan_objects(tmp_path):
    base = er.parse_plan(_base_plan([_analytic_job()]))
    empty = er.ExperimentPlan(
        name="empty",
        source_commit=_commit(),
        jobs=(),
        train_seeds=(),
        validation_seeds=(),
        eval_seeds=(),
    )
    with pytest.raises(er.PlanError, match="implicit jobs"):
        er.run_experiment(empty, tmp_path / "empty")

    duplicate = dataclasses.replace(base, jobs=(base.jobs[0], base.jobs[0]))
    with pytest.raises(er.PlanError, match="duplicate jobs"):
        er.run_experiment(duplicate, tmp_path / "duplicate")

    training = er.parse_plan(_training_plan())
    conflicting = dataclasses.replace(training, validation_seeds=(11,))
    with pytest.raises(er.PlanError, match="disjoint"):
        er.run_experiment(conflicting, tmp_path / "seed-conflict")


def test_analytic_cohort_suffix_enforces_routing_and_dbpr_rect_box():
    config = {
        "routing": "dbpr",
        "dbpr_rect_box": False,
        "learning": {"mode": "off"},
    }
    bound, semantics = er._bind_cohort_execution(
        "analytic", "matrix__dbpr_rect_box", config
    )
    assert bound["dbpr_rect_box"] is True
    assert semantics["cohort_suffix"] == "dbpr_rect_box"
    assert semantics["routing"] == "dbpr"

    slash_bound, slash_semantics = er._bind_cohort_execution(
        "analytic",
        "S1_gravity_corridor/default/shortest_delay",
        {"routing": "shortest_delay", "learning": {"mode": "off"}},
    )
    assert slash_bound["routing"] == "shortest_delay"
    assert slash_semantics["cohort_suffix"] == "shortest_delay"

    with pytest.raises(er.PlanError, match="requires routing"):
        er._bind_cohort_execution(
            "analytic",
            "matrix__shortest_delay",
            {"routing": "dbpr", "learning": {"mode": "off"}},
        )


@pytest.mark.parametrize("routing", ["orbital_discounted_ucb", "skylink_mab"])
def test_orbital_discounted_ucb_preserves_legacy_alias(routing, monkeypatch):
    from leo_fast import config

    core = _fake_native_core()
    monkeypatch.setitem(sys.modules, "_leo_core", core)
    assert er.ANALYTIC_ROUTE_BY_COHORT_SUFFIX[routing] == routing
    cohort = f"matrix__{routing}"
    bound, semantics = er._bind_cohort_execution("analytic", cohort, {"routing": routing})
    assert bound["routing"] == semantics["routing"] == semantics["cohort_suffix"] == routing
    assert config.bind_config(bound).routing_kind == core.RoutingKind.skylink_mab
    other = "skylink_mab" if routing == "orbital_discounted_ucb" else "orbital_discounted_ucb"
    with pytest.raises(er.PlanError, match="requires routing"):
        er._bind_cohort_execution("analytic", cohort, {"routing": other})


@pytest.mark.parametrize("routing", ["orbital_discounted_ucb", "skylink_mab"])
def test_orbital_discounted_ucb_actual_execution_identity(routing, tmp_path, source_manifest):
    cohort = f"matrix/{routing}"
    job = _analytic_job(cohort=cohort)
    job["config_overrides"]["routing"] = routing
    result = er.run_experiment(
        er.parse_plan(_base_plan([job])), tmp_path, workers=1,
        executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()), source_manifest=source_manifest,
    )
    assert result["status"] == "success"
    receipt, = (tmp_path / "receipts").glob("*.json")
    identity = er._load_json(receipt)["identity"]
    assert identity["actual_routing"] == identity["effective_config"]["routing"] == routing
    actual = identity["actual_execution"]
    expected = {
        "requested_routing": routing,
        "canonical_algorithm": "orbital_discounted_ucb",
        "native_routing": "skylink_mab",
        "algorithm_family": "discounted_ucb_next_hop",
        "contextual_tile_coding": False,
        "ranked_multi_egress": False,
        "feedback_scope": "local_dispatch",
        "upstream_skylink_equivalent": False,
        "legacy_alias": routing == "skylink_mab",
    }
    assert er._validate_execution_semantics("analytic", cohort, actual) == actual
    for key, value in expected.items():
        assert actual[key] == value and type(actual[key]) is type(value)
        missing = dict(actual)
        del missing[key]
        with pytest.raises(er.PlanError, match=key):
            er._validate_execution_semantics("analytic", cohort, missing)
        # JSON numbers 0/1 must not pass as booleans.
        for invalid in ((not value, int(value)) if isinstance(value, bool) else ("forged",)):
            with pytest.raises(er.PlanError, match=key):
                er._validate_execution_semantics("analytic", cohort, {**actual, key: invalid})


@pytest.mark.parametrize("routing", ["orbital_discounted_ucb", "skylink_mab"])
def test_skylink_contextual_cannot_bind_scalar_native_route(routing):
    with pytest.raises(er.PlanError, match="no recognized routing suffix"):
        er._bind_cohort_execution("analytic", "skylink_contextual_wf", {"routing": routing})


def test_training_cohort_whitelist_and_model_contract_are_enforced():
    unknown = _training_plan()
    unknown["jobs"][0]["cohort"] = "forged_ddqn"
    with pytest.raises(er.PlanError, match="recognized training cohort"):
        er.parse_plan(unknown)

    def config(routing: str, observation: str, policy_mode: str):
        return {
            "routing": routing,
            "learning": {
                "mode": "train",
                "model": {
                    "observation": observation,
                    "scope": "shared",
                    "policy_mode": policy_mode,
                },
            },
        }

    with pytest.raises(er.PlanError, match="observation"):
        er._bind_cohort_execution(
            "train", "ddqn_gat", config("learned", "flat_mean", "q_greedy")
        )
    with pytest.raises(er.PlanError, match="routing"):
        er._bind_cohort_execution(
            "train", "residual_bp", config("learned", "flat_mean", "q_greedy")
        )
    with pytest.raises(er.PlanError, match="policy_mode"):
        er._bind_cohort_execution(
            "train", "primal_cvar", config("primal_cvar", "flat_mean", "q_greedy")
        )
    bound, semantics = er._bind_cohort_execution(
        "train", "ddqn_gat", config("learned", "gat", "q_greedy")
    )
    assert bound["routing"] == "learned"
    assert semantics["actual_model"]["observation"] == "gat"


def test_source_manifest_requires_execution_module_coverage_and_trust_semantics(
    tmp_path, source_manifest
):
    raw = json.loads(source_manifest.read_text(encoding="utf-8"))
    missing_module = copy.deepcopy(raw)
    missing_module["source_files"].pop("leo_fast/config.py")
    missing_path = tmp_path / "missing-required-module.json"
    missing_path.write_text(json.dumps(missing_module), encoding="utf-8")
    with pytest.raises(er.PlanError, match="missing required execution modules"):
        er._source_manifest_provenance(_commit(), missing_path)

    no_trust = copy.deepcopy(raw)
    no_trust.pop("trust_semantics")
    no_trust_path = tmp_path / "missing-trust.json"
    no_trust_path.write_text(json.dumps(no_trust), encoding="utf-8")
    with pytest.raises(er.PlanError, match="missing fields: trust_semantics"):
        er._source_manifest_provenance(_commit(), no_trust_path)


def test_run_experiment_rejects_receipt_with_wrong_job_id(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    plan = _base_plan([_analytic_job()])
    first = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert first["status"] == "success", first["failures"]
    receipt_path = next((tmp_path / "receipts").glob("*.json"))
    os.chmod(receipt_path, 0o644)
    tampered = er._load_json(receipt_path)
    tampered["job_id"] = "0" * 64
    er._atomic_write_json(receipt_path, er._seal_receipt(tampered), mode=0o644)
    second = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert second["status"] == "failed"
    assert second["failures"][0]["error_kind"] == "ReceiptError"
    assert "job_id" in second["failures"][0]["error"]


def test_run_experiment_rejects_training_pointer_mismatch(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    plan = _training_plan(max_episodes=1, min_episodes=1, patience=0)
    plan["validation_seeds"] = [71]
    plan["eval_seeds"] = [101]
    first = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert first["status"] == "success", first["failures"][0]["traceback"]
    receipt_path = next((tmp_path / "receipts").glob("*.json"))
    os.chmod(receipt_path, 0o644)
    tampered = er._load_json(receipt_path)
    tampered["training"]["best_checkpoint"]["sha256"] = "0" * 64
    er._atomic_write_json(receipt_path, er._seal_receipt(tampered), mode=0o644)
    second = er.run_experiment(
        plan,
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert second["status"] == "failed"
    assert second["failures"][0]["error_kind"] == "ReceiptError"
    assert "best_checkpoint pointer" in second["failures"][0]["error"]


def test_aggregate_receipts_summarizes_dependent_train_eval_pairs(tmp_path):
    def receipt(train_seed: int, eval_seed: int, value: float):
        return {
            "status": "success",
            "job_id": f"job-{train_seed}-{eval_seed}",
            "identity": {
                "job": {
                    "kind": "train",
                    "cohort": "ddqn_mlp",
                    "scenario": "S1_gravity_corridor",
                    "scale": "tier1_66",
                    "arm": "default",
                    "seed": train_seed,
                }
            },
            "final_evaluation": [
                {
                    "phase": "heldout_final",
                    "checkpoint_role": "best",
                    "scenario": "S1_gravity_corridor",
                    "scale": "tier1_66",
                    "arm": "default",
                    "seed": eval_seed,
                    "summary": {"steady_delivery_rate": value},
                }
            ],
        }

    aggregates = er.aggregate_receipts(
        [receipt(11, 301, 0.5), receipt(12, 301, 0.7)]
    )
    row = next(item for item in aggregates if item["metric"] == "steady_delivery_rate")
    assert row["n"] == 2
    assert row["sample_level"] == "train_eval_pair"
    assert row["mean"] == pytest.approx(0.6)

    repeated = er.aggregate_receipts([
        receipt(train_seed, eval_seed, value)
        for train_seed, value in ((11, 0.5), (12, 0.7))
        for eval_seed in range(301, 321)
    ])
    [repeated_row] = repeated
    assert repeated_row["n"] == 40
    assert repeated_row["mean"] == pytest.approx(0.6)
    assert repeated_row["train_seed_count"] == row["train_seed_count"] == 2
    assert repeated_row["evaluation_seed_count"] == 20
    assert row["evaluation_seed_count"] == 1
    for item in (row, repeated_row):
        assert item["ci95_low"] is None and item["ci95_high"] is None
        assert item["ci_method"] is None
        assert "ci_unavailable_dependent_samples" in item["notes"]

    er._write_cohort_reports(tmp_path, aggregates=repeated, failures=[])
    report = er._load_json(tmp_path / "cohort_summary.json")
    assert report["sample_level"] == "train_eval_pair"
    assert report["aggregates"] == repeated
    markdown = (tmp_path / "cohort_summary.md").read_text()
    assert "train_seed_count" in (tmp_path / "cohort_summary.csv").read_text().splitlines()[0]
    assert "train_eval_pair | 2 | 20 | 40 | 40" in markdown


@pytest.mark.parametrize("bad_value", ["bad", True, []])
def test_aggregate_receipts_rejects_invalid_known_metric_type(bad_value):
    receipt = {
        "status": "success",
        "job_id": "job-1",
        "identity": {
            "job": {
                "kind": "analytic",
                "cohort": "shortest_delay",
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "arm": "default",
                "seed": 101,
            }
        },
        "summary": {"steady_delivery_rate": bad_value},
    }
    with pytest.raises(TypeError, match="metric value must be numeric"):
        er.aggregate_receipts([receipt])


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
def test_training_metric_stats_reject_nonfinite_values(nonfinite):
    with pytest.raises(ValueError, match="must be finite"):
        er._training_metric_stats([{"loss": nonfinite}])


def test_recipe_identity_includes_plan_name_metadata_and_metric_directions():
    base = er.parse_plan(_base_plan([_analytic_job()]))
    runner_sha = er._runner_sha256()
    base_id = er._recipe_id(base, base.jobs[0], runner_sha)
    renamed = dataclasses.replace(base, name="renamed")
    remetadata = dataclasses.replace(base, metadata={"purpose": "different"})
    redirected = dataclasses.replace(
        base, metric_directions={"steady_delivery_rate": "higher"}
    )
    assert len(
        {
            base_id,
            er._recipe_id(renamed, renamed.jobs[0], runner_sha),
            er._recipe_id(remetadata, remetadata.jobs[0], runner_sha),
            er._recipe_id(redirected, redirected.jobs[0], runner_sha),
        }
    ) == 4


def test_output_directory_process_lock_rejects_second_runner(tmp_path, source_manifest):
    lock_path = tmp_path / ".leo-fast-runner.lock"
    code = (
        "import fcntl,sys,time;"
        "f=open(sys.argv[1],'a+b');"
        "fcntl.flock(f.fileno(),fcntl.LOCK_EX);"
        "print('ready',flush=True);"
        "time.sleep(10)"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", code, str(lock_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "ready"
        with pytest.raises(er.ExperimentRunnerError, match="already locked"):
            er.run_experiment(
                _base_plan([_analytic_job()]),
                tmp_path,
                workers=1,
                executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()),
                source_manifest=source_manifest,
            )
    finally:
        holder.terminate()
        holder.wait(timeout=5)


@pytest.mark.parametrize(
    ("exc_type", "message"),
    [
        (SystemExit, "worker exited"),
        (BrokenProcessPool, "pool broken"),
    ],
)
def test_broken_pool_or_system_exit_preserves_all_job_failures(
    exc_type, message, tmp_path, source_manifest
):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    jobs = [_analytic_job(101), _analytic_job(102)]
    calls = {"count": 0}

    def executor(payload):
        calls["count"] += 1
        if calls["count"] == 2:
            raise exc_type(message)
        return er._execute_job(payload, runner_api=runner_api, scenario_api=scenario_api)

    result = er.run_experiment(
        _base_plan(jobs),
        tmp_path,
        workers=2,
        executor=executor,
        source_manifest=source_manifest,
    )
    assert result["status"] == result["batch_status"] == "failed"
    assert len(result["job_statuses"]) == 2
    assert {item["status"] for item in result["job_statuses"]} == {"success", "failure"}
    assert len(result["failures"]) == 1
    assert result["failures"][0]["parent_generated"] is True
    failure_path = Path(result["failures"][0]["receipt_path"])
    assert failure_path.is_file()
    assert er._load_json(failure_path)["status"] == "failure"
    report = er._load_json(tmp_path / "cohort_summary.json")
    assert report["batch_status"] == "failed"
    assert len(report["job_statuses"]) == 2


def test_completed_job_survives_interrupted_batch(tmp_path, source_manifest):
    execute = _executor(FakeRunnerAPI(), FakeScenarioAPI())
    plan = _base_plan([_analytic_job(101), _analytic_job(102)])
    calls = 0

    def interrupt_after_first(payload):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return execute(payload)

    with pytest.raises(KeyboardInterrupt):
        er.run_experiment(
            plan, tmp_path, executor=interrupt_after_first, source_manifest=source_manifest
        )
    receipts = list((tmp_path / "receipts").glob("*.json"))
    assert len(receipts) == 1
    assert er._load_json(receipts[0])["status"] == "success"
    result = er.run_experiment(
        plan, tmp_path, executor=execute, source_manifest=source_manifest
    )
    assert result["status"] == "success"
    assert {item["status"] for item in result["job_statuses"]} == {"resumed", "success"}


def test_process_pool_broken_failure_marks_every_unfinished_payload(tmp_path, monkeypatch):
    class FakePool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, _function, _payload):
            future = Future()
            future.set_exception(BrokenProcessPool("simulated pool break"))
            return future

    monkeypatch.setattr(er, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(
        er.multiprocessing,
        "get_context",
        lambda _name: types.SimpleNamespace(),
    )
    payloads = [
        {
            "recipe_id": "recipe-a",
            "output_dir": str(tmp_path),
            "recipe_identity": {
                "source_provenance": {},
                "source_commit": "a" * 40,
                "runner_sha256": "b" * 64,
            },
        },
        {
            "recipe_id": "recipe-b",
            "output_dir": str(tmp_path),
            "recipe_identity": {
                "source_provenance": {},
                "source_commit": "a" * 40,
                "runner_sha256": "b" * 64,
            },
        },
    ]
    results = er._execute_jobs_resilient(payloads, workers=2, executor=None)
    assert len(results) == 2
    assert all(result["status"] == "failure" for result in results)
    assert all(result["parent_generated"] is True for result in results)
    assert {result["error_kind"] for result in results} == {"BrokenProcessPool"}


def _isolated_fixture(payload, result_path):
    if payload["recipe_id"] == "timeout":
        time.sleep(60)
    elif payload["recipe_id"] == "aborted":
        os._exit(7)
    result_path.write_text(json.dumps({"status": "success"}), encoding="utf-8")


def test_isolated_timeout_and_worker_exit_leave_other_jobs_running(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "_write_isolated_job_result", _isolated_fixture)
    payloads = [{
        "recipe_id": recipe,
        "output_dir": str(tmp_path),
        "recipe_identity": {
            "source_provenance": {}, "source_commit": "a" * 40, "runner_sha256": "b" * 64,
        },
    } for recipe in ("timeout", "aborted", "successful")]
    results = er._execute_jobs_resilient(
        payloads, workers=2, executor=None, job_timeout_s=3,
    )
    assert results[0]["error_kind"] == "TimeoutError"
    assert results[0]["receipt"]["wall_s"] >= 3
    assert results[1]["error_kind"] == "ChildProcessError"
    assert results[2]["status"] == "success"
    assert list(tmp_path.iterdir()) == []


def test_isolated_job_transport_preserves_nonfinite_metrics(tmp_path, monkeypatch):
    result = {"status": "success", "receipt": {"summary": {
        "filtered_delay_s": math.inf, "filtered_delay_served_s": math.nan,
    }}}
    monkeypatch.setattr(er, "_execute_job_with_memory_admission", lambda _payload: result)
    path = tmp_path / "result.json"
    er._write_isolated_job_result({}, path)
    summary = er._load_json(path)["receipt"]["summary"]
    assert summary["filtered_delay_s"] == math.inf
    assert math.isnan(summary["filtered_delay_served_s"])


def test_invalid_scenario_fields_fail_before_creating_batch(tmp_path):
    job = _analytic_job()
    output = tmp_path / "uncreated"
    job["overrides"]["not_a_scenario_override"] = 123
    with pytest.raises(er.PlanError, match="not_a_scenario_override"):
        er.run_experiment(_base_plan([job]), output)
    assert not output.exists()


def test_manifest_and_build_receipt_are_each_read_once(tmp_path, source_manifest, monkeypatch):
    native = tmp_path / "_leo_core.so"
    native.write_bytes(b"native")
    native_sha = hashlib.sha256(native.read_bytes()).hexdigest()
    commit = "a" * 40
    tree = "b" * 40
    build_path = tmp_path / "build-receipt.json"
    build_path.write_text(
        json.dumps(
            {
                "schema_version": er.BUILD_RECEIPT_SCHEMA,
                "source_commit": commit,
                "source_tree_git_sha1": tree,
                "native_binding_sha256": native_sha,
                "native_binding_path": str(native),
                "build_id": "single-read",
                "build_command": ["cmake", "--build", "out/m4-release"],
                "trust_semantics": er.TRUST_SEMANTICS,
            }
        ),
        encoding="utf-8",
    )

    original_read_bytes = Path.read_bytes
    counts = {source_manifest.resolve(): 0, build_path.resolve(): 0}

    def counted_read_bytes(path):
        resolved = path.resolve()
        if resolved in counts:
            counts[resolved] += 1
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read_bytes)
    er._source_manifest_provenance(_commit(), source_manifest)
    er._native_build_receipt_provenance(
        source_commit=commit,
        source_tree_git_sha1=tree,
        native_binding={"path": str(native), "sha256": native_sha},
        build_receipt=build_path,
    )
    assert counts[source_manifest.resolve()] == 1
    assert counts[build_path.resolve()] == 1


def test_dbpr_rect_box_receipt_records_forced_execution_semantics(tmp_path, source_manifest):
    runner_api = FakeRunnerAPI()
    scenario_api = FakeScenarioAPI()
    job = _analytic_job(cohort="matrix__dbpr_rect_box")
    job["config_overrides"] = {
        "learning": {"mode": "off"},
        "routing": "dbpr",
        "dbpr_rect_box": False,
    }
    result = er.run_experiment(
        _base_plan([job]),
        tmp_path,
        workers=1,
        executor=_executor(runner_api, scenario_api),
        source_manifest=source_manifest,
    )
    assert result["status"] == "success", result["failures"]
    receipt = result["receipts"][0]
    assert receipt["identity"]["actual_routing"] == "dbpr"
    assert receipt["identity"]["actual_execution"]["cohort_suffix"] == "dbpr_rect_box"
    assert receipt["identity"]["actual_execution"]["dbpr_rect_box"] is True


@pytest.mark.parametrize(
    ("cohort", "routing", "observation", "policy_mode"),
    [
        ("ddqn_mlp", "learned", "flat_mean", "q_greedy"),
        ("ddqn_gat", "learned", "gat", "q_greedy"),
        ("residual_bp", "residual_bp", "flat_mean", "q_greedy"),
        ("primal_cvar", "primal_cvar", "flat_mean", "stochastic_logits"),
    ],
)
def test_training_cohort_contracts_accept_only_declared_model_semantics(
    cohort, routing, observation, policy_mode
):
    config = {
        "routing": routing,
        "learning": {
            "mode": "train",
            "model": {
                "observation": observation,
                "scope": "shared",
                "policy_mode": policy_mode,
            },
        },
    }
    bound, semantics = er._bind_cohort_execution("train", cohort, config)
    assert bound["routing"] == routing
    assert semantics["actual_model"] == {
        "observation": observation,
        "scope": "shared",
        "policy_mode": policy_mode,
    }


def test_edge_tree_matrix_uses_the_best_frozen_checkpoint(tmp_path, source_manifest):
    raw = _training_plan(max_episodes=2, min_episodes=2)
    job = raw["jobs"][0]
    job["cohort"] = "edge_tree_b2"
    job["config_overrides"].update(control={"ttl_s": 2.0}, max_hops=48)
    job["config_overrides"]["learning"]["model"].update(
        observation="edge_tree", edge_two_hop=True, edge_kl_alpha=0.2,
    )
    raw["evaluation_cases"] = [
        {"name": "aoi_250", "scenario": job["scenario"],
         "config_overrides": {"control": {"interval_s": 0.25}}},
        {"name": "aoi_500", "scenario": job["scenario"],
         "config_overrides": {"control": {"interval_s": 0.5}}},
    ]
    plan = er.parse_plan(raw)
    assert er.parse_plan(plan.as_mapping()) == plan
    class RulerScenarios(FakeScenarioAPI):
        def build_scenario(self, *args, **kwargs):
            bundle = super().build_scenario(*args, **kwargs)
            bundle.config.update(control={"ttl_s": 10.0}, max_hops=32)
            return bundle

    class ConfigCapture(FakeRunnerAPI):
        def __init__(self):
            super().__init__()
            self.frozen_configs = []

        def run_policy(self, config, *args, **kwargs):
            self.frozen_configs.append(config)
            return super().run_policy(config, *args, **kwargs)

    runner = ConfigCapture()
    scenario = RulerScenarios()
    kwargs = {"source_manifest": source_manifest, "executor": _executor(runner, scenario)}
    result = er.run_experiment(plan, tmp_path / "batch", **kwargs)
    assert result["status"] == "success", result.get("failures")
    receipt = result["receipts"][0]
    challenge = [row for row in receipt["final_evaluation"] if row["phase"].startswith("challenge_")]
    assert {(row["phase"], row["seed"]) for row in challenge} == {
        (name, seed) for name in ("challenge_aoi_250", "challenge_aoi_500")
        for seed in raw["eval_seeds"]
    }
    assert {row["checkpoint_sha256_before"] for row in challenge} == {
        receipt["checkpoints"]["best"]["sha256"]
    }
    assert len({row["identity"]["config_sha256"] for row in challenge}) == 4
    assert all(row["optimizer_updates"] == 0 for row in challenge)
    challenge_configs = [cfg for cfg in runner.frozen_configs
                         if cfg["control"].get("interval_s") in (0.25, 0.5)]
    assert len(challenge_configs) == 4
    assert all(cfg["control"]["ttl_s"] == 10.0 and cfg["max_hops"] == 32
               for cfg in challenge_configs)
    number_of_calls = len(runner.run_policy_calls)
    assert er.run_experiment(plan, tmp_path / "batch", **kwargs)["status"] == "success"
    assert len(runner.run_policy_calls) == number_of_calls


def test_edge_tree_plan_preserves_b3_domain_cases():
    raw = _training_plan()
    job = raw["jobs"][0]
    job["cohort"] = "edge_tree_b3"
    job["episode_cases"] = [{
        "name": "flicker_3000", "scenario": "S6_outage_resilience",
        "arm": "isl_flicker", "scale": "tier1p5_288",
        "overrides": {"load_mbps": 3000, "outage_profile": "isl_flicker"},
        "config_overrides": {"control": {"interval_s": 0.5}},
    }]
    first = er.parse_plan(raw)
    assert er.parse_plan(first.as_mapping()) == first
    assert first.jobs[0].episode_cases[0].name == "flicker_3000"
    job["episode_cases"][0]["config_overrides"]["learning"] = {"mode": "frozen"}
    with pytest.raises(er.PlanError, match="vary the environment"):
        er.parse_plan(raw)


def test_configured_resume_preserves_fit_and_completed_cells(tmp_path, source_manifest):
    raw = _training_plan(max_episodes=1, min_episodes=1)
    raw.update(validation_seeds=[71], eval_seeds=[101])
    raw["ood"]["arm"] = "default"  # fake variants inject a non-schema marker
    job = raw["jobs"][0]
    job["cohort"] = "edge_tree"
    job["config_overrides"]["learning"]["model"].update(
        observation="edge_tree", edge_two_hop=True, edge_kl_alpha=0.2)
    job["config_overrides"].update(tabu_history_len=4, control={"enable_ddv": True},
                                    flowlet_asymmetric_hysteresis=True)

    overrides = job["config_overrides"]
    overrides.update(dead_end_crankback_ttl_s=0.4, dead_end_crankback_capacity=37,
                     dead_end_prior_penalty=2.5)
    overrides["learning"].update(edge_switch_detour_weight=0.06, edge_switch_detour_norm_s=0.03)
    overrides["learning"]["model"].update(edge_sibling_mode="best", edge_prior_gating=True)

    class Interrupt(FakeRunnerAPI):
        calls = 0

        def run_policy(self, config, *args, **kwargs):
            self.calls += 1
            assert config["dead_end_crankback_ttl_s"] == 0.4
            assert config["dead_end_crankback_capacity"] == 37
            assert config["dead_end_prior_penalty"] == 2.5
            learning = config["learning"]
            assert learning["mode"] == "frozen"
            assert learning["edge_switch_detour_weight"] == 0.06
            assert learning["edge_switch_detour_norm_s"] == 0.03
            assert learning["model"]["edge_sibling_mode"] == "best"
            assert learning["model"]["edge_use_slack_and_slope"] is True
            assert learning["model"]["edge_prior_gating"] is True
            assert config["control"]["enable_ddv"] and config["tabu_history_len"] == 4
            assert config["flowlet_asymmetric_hysteresis"] and config["granularity"] == "flowlet"
            if self.calls == 3:
                raise RuntimeError("injected cell failure")
            return super().run_policy(config, *args, **kwargs)

    api = Interrupt()
    options = dict(executor=_executor(api, FakeScenarioAPI()), source_manifest=source_manifest)
    first = er.run_experiment(raw, tmp_path, **options)
    assert first["status"] != "success" and api.calls == 3, first.get("failures")
    retry = er.run_experiment(raw, tmp_path, retry_failed=True, **options)
    assert retry["status"] == "success", retry.get("failures")
    assert len(api.trainers) == 1 and api.calls == 6
    assert len(list(tmp_path.glob("stages/*/evaluation/*.json"))) == 4
    assert er.run_experiment(raw, tmp_path, **options)["status"] == "success"
    assert api.calls == 6

@pytest.mark.parametrize("cohort,observation", [
    ("ddqn_mlp", "flat_mean"), ("ddqn_gat", "gat"), ("edge_tree_b2", "edge_tree"),
])
def test_challenge_both_roles(tmp_path, source_manifest, cohort, observation):
    raw = _training_plan(max_episodes=2, min_episodes=2)
    job = raw["jobs"][0]
    job["cohort"] = cohort
    model = job["config_overrides"]["learning"]["model"]
    model["observation"] = observation
    if observation == "edge_tree":
        model.update(edge_two_hop=True, edge_kl_alpha=0.2)
    raw["evaluation_cases"] = [{"name": "packet", "scenario": job["scenario"],
                                 "config_overrides": {"granularity": "packet"}}]
    raw["challenge_last"] = True
    plan = er.parse_plan(raw)
    assert er.parse_plan(plan.as_mapping()) == plan
    kwargs = dict(source_manifest=source_manifest, executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()))
    result = er.run_experiment(plan, tmp_path / "batch", **kwargs)
    assert result["status"] == "success", result.get("failures")
    receipt = result["receipts"][0]
    rows = [r for r in receipt["final_evaluation"] if r["phase"] == "challenge_packet"]
    assert len(rows) == 2 * len(raw["eval_seeds"])
    assert {(r["checkpoint_role"], r["seed"]) for r in rows} == {
        (role, seed) for role in ("best", "last") for seed in raw["eval_seeds"]
    }
    for row in rows:
        assert row["optimizer_updates"] == 0
        assert row["checkpoint_sha256_after"] == receipt["checkpoints"][row["checkpoint_role"]]["sha256"]
    assert er.run_experiment(plan, tmp_path / "batch", **kwargs)["status"] == "success"


def test_challenge_last_requires_cases():
    with pytest.raises(er.PlanError, match="challenge_last"):
        er.parse_plan(dict(_training_plan(), challenge_last=True))


def test_guarded_multi_case_schedule(tmp_path, source_manifest):
    raw = _training_plan(max_episodes=4, min_episodes=4)
    job = raw["jobs"][0]
    job["cohort"] = "edge_tree_b2"
    job["config_overrides"]["learning"]["model"].update(
        observation="edge_tree", edge_two_hop=True, edge_kl_alpha=0.2)
    raw["validation_cases"] = [
        dict(name=f"regime_{n}", scenario=job["scenario"], overrides={"load_mbps": n+1.0})
        for n in range(4)
    ]
    raw["validation_points"] = [1, 3]
    raw["validation_limits"] = dict(p99_delay_s=.25, reordering_rate=.1)
    plan = er.parse_plan(raw)
    assert er.parse_plan(plan.as_mapping()) == plan
    kwargs = dict(source_manifest=source_manifest, executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()))
    result = er.run_experiment(plan, tmp_path / "batch", **kwargs)
    assert result["status"] == "success", result.get("failures")
    history = result["receipts"][0]["validation_history"]
    assert [h["episode"] for h in history] == [1, 3]
    for h in history:
        assert len(h["rows"]) == 4 * len(plan.validation_seeds)
        assert h["score"] == er._guarded_delivery(h["rows"], plan.validation_limits)
    assert er.run_experiment(plan, tmp_path / "batch", **kwargs)["status"] == "success"
    with pytest.raises(er.PlanError, match="validation_points"):
        er.parse_plan(dict(raw, validation_points=[1, 2]))


def test_three_validation_environments_use_joint_mean():
    raw = _training_plan()
    raw["validation_cases"] = ["N1_288_normal", "F1_S6_regional_damage", "D1_S9_hotspot_shift"]
    raw["validation_limits"] = dict(p99_delay_s=.25, reordering_rate=.1)
    plan = er.parse_plan(raw)
    assert er.parse_plan(plan.as_mapping()) == plan
    assert [case.name for case in plan.validation_cases] == raw["validation_cases"]
    assert all(not er._policy_overrides(case.scenario.config_overrides)
               for case in plan.validation_cases)
    rows = [dict(phase=case.name, summary=dict(steady_delivery_rate=x,
                 p99_delay_s=.1, reordering_rate=.02))
            for case, x in zip(plan.validation_cases, [.6, .9, .9], strict=True)]
    assert er._guarded_delivery(rows, plan.validation_limits) == pytest.approx(.8)
    rows[0]["summary"]["p99_delay_s"] = .5
    assert er._guarded_delivery(rows, plan.validation_limits) == pytest.approx(-1.)


def test_edge_module_config_defaults_and_legacy_mode():
    from leo_fast.config import ConfigError, validate_config

    config = _training_job()["config_overrides"]
    model = config["learning"]["model"]
    model["observation"] = "edge_tree"
    settings = validate_config(config)
    learning = settings["learning"]
    assert learning["model"]["edge_sibling_mode"] == "none"
    assert learning["model"]["edge_prior_gating"] is False
    assert learning["edge_switch_detour_weight"] == 0.
    assert learning["edge_switch_detour_norm_s"] == .02
    assert settings["dead_end_crankback_ttl_s"] == 0.
    assert settings["dead_end_crankback_capacity"] == 128
    assert settings["dead_end_prior_penalty"] == 3.
    model["edge_sibling_context"] = True
    assert validate_config(config)["learning"]["model"]["edge_sibling_mode"] == "mean"
    config["learning"]["edge_switch_detour_norm_s"] = 0.
    with pytest.raises(ConfigError, match="edge_switch_detour_norm_s"):
        validate_config(config)


def test_guarded_score_protects_worst_case():
    rows = [dict(phase=str(i), summary=dict(steady_delivery_rate=x, p99_delay_s=.1,
                                         reordering_rate=.02))
            for i, x in enumerate([.8, .9, .9, 1.])]
    limits = dict(p99_delay_s=.2, reordering_rate=.05)
    assert er._guarded_delivery(rows, limits) == pytest.approx(.85)
    rows[0]["summary"]["p99_delay_s"] = .3
    assert er._guarded_delivery(rows, limits) == pytest.approx(-.5)
    rows[0]["summary"]["reordering_rate"] = float("nan")
    with pytest.raises(er.EvaluationInvariantError):
        er._guarded_delivery(rows, limits)


def test_extended_dr_preserves_budget_and_excludes_holdouts():
    from leo_fast.design import _domain_cases
    pairs = [["new-york", "london"], ["chicago", "paris"]]
    base = _domain_cases(pairs)
    extended = _domain_cases(pairs, extended=True)
    assert len(base) == len(extended) == 18
    assert sum(a != b for a, b in zip(base, extended)) == 3
    assert all(c["scale"] == "tier1p5_288" for c in extended)
    assert {"persistent_random_isl_holes", "S9_hotspot_shift_overflow",
            "S10_solar_rain_lfa"} <= {c["name"] for c in extended}
    assert len(er._parse_scenario_cases(extended, "episode_cases")) == 18


def test_challenge_only_exact_count(tmp_path, source_manifest):
    raw = _training_plan(max_episodes=2, min_episodes=2)
    raw.update(challenge_last=True, challenge_only=True,
               evaluation_cases=[dict(raw["ood"], name="unseen")])
    plan = er.parse_plan(raw)
    assert er.parse_plan(plan.as_mapping()) == plan
    kwargs = dict(source_manifest=source_manifest, executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()))
    result = er.run_experiment(plan, tmp_path / "batch", **kwargs)
    assert result["status"] == "success", result.get("failures")
    rows = result["receipts"][0]["final_evaluation"]
    assert len(rows) == 2 * len(plan.eval_seeds)
    assert all(row["phase"] == "challenge_unseen" for row in rows)
    with pytest.raises(er.PlanError, match="challenge_only"):
        er.parse_plan(dict(raw, challenge_last=False))


def test_ddqn_mlp_accepts_episode_cases_dr(tmp_path, source_manifest):
    raw = _training_plan(max_episodes=2, min_episodes=2)
    raw["jobs"][0]["episode_cases"] = [{
        "name": "flicker_2200",
        "scenario": "S6_outage_resilience",
        "scale": raw["jobs"][0]["scale"],
        "arm": "flicker_only",
        "overrides": {"duration_s": 6.0, "warmup_s": 1.0, "load_mbps": 2200.0},
        "config_overrides": {},
    }]
    plan = er.parse_plan(raw)
    assert plan.jobs[0].cohort == "ddqn_mlp"
    assert len(plan.jobs[0].episode_cases) == 1
    assert er.parse_plan(plan.as_mapping()) == plan
    kwargs = dict(source_manifest=source_manifest, executor=_executor(FakeRunnerAPI(), FakeScenarioAPI()))
    result = er.run_experiment(plan, tmp_path / "batch", **kwargs)
    assert result["status"] == "success", result.get("failures")
    assert result["receipts"][0]["training"]["episodes_completed"] == 2

def test_global_pool_fanout_resume_and_sealing(tmp_path, monkeypatch, source_manifest):
    from leo_fast import pool, experiment_runner as er
    import torch
    raw = _training_plan(max_episodes=1, min_episodes=1)
    raw.update(validation_seeds=[71], eval_seeds=[101], execution={"priority": 0})
    raw["ood"]["arm"] = "default"
    plan_path, out = tmp_path / "plan.json", tmp_path / "out"
    plan_path.write_text(json.dumps(raw))
    monkeypatch.setenv("LEO_CPU_POOL", "1")
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    api = FakeRunnerAPI()
    monkeypatch.setattr(er, "_resolve_runner_api", lambda _: api)
    monkeypatch.setattr(er, "_resolve_scenario_api", lambda _: FakeScenarioAPI())

    def pending():
        return list(pool.expand(plan_path, out, source_manifest, "dev", 60))

    train, *cells, finalize = pending()
    assert train.kind == "train" and train.priority == 0
    assert len(cells) == 4 and all(t.dependencies == (train.key,) for t in cells)
    assert finalize.dependencies == tuple(t.key for t in cells)
    pool.worker(*train.command[4:])
    pool.worker(*cells[0].command[4:])
    assert len(pending()) == 4
    with pytest.raises(RuntimeError, match="incomplete evaluation"):
        pool.worker(*finalize.command[4:])
    for task in cells[1:]:
        pool.worker(*task.command[4:])
    pool.worker(*finalize.command[4:])
    assert len(api.trainers) == 1
    assert pending() == []
    receipt = json.loads(next((out / "receipts").glob("*.json")).read_bytes())
    assert receipt["channel"] == "dev"
    assert not {"priority","channel","evaluation_workers"} & receipt["identity"]["execution"].keys()
    with pytest.raises(er.ReceiptError, match="channel"):
        list(pool.expand(plan_path, out, source_manifest, "canonical", 60))
