"""CPU-only contract tests for Wave 2.5B (PRIMAL, scenarios, audit, benchmark)."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from leo_fast import benchmark_v3, design, experiment_runner as runner, scenarios
from leo_fast.config import BoundConfig, ConfigError, validate_config
from leo_fast.scenario_audit import _audit_demand, audit_scenario_bundle


_UNSET = object()


def _primal_raw_plan(
    *,
    estimator: str = "policy_weighted",
    cohort: str = "primal_cvar",
    routing: str = "primal_cvar",
    device: str = "cpu",
    bad_estimator: object = _UNSET,
) -> dict:
    primal: dict = {"cvar_estimator": estimator}
    if bad_estimator is not _UNSET:
        primal["cvar_estimator"] = bad_estimator
    return {
        "schema_version": runner.PLAN_SCHEMA,
        "name": "wave2p5b-primal-preflight",
        "source_commit": "a" * 40,
        "jobs": [
            {
                "kind": "train",
                "cohort": cohort,
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "seed": 11,
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {
                    "routing": routing,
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
                            "policy_mode": "stochastic_logits",
                        },
                        "primal": primal,
                    },
                },
                "device": device,
            }
        ],
        "train_seeds": [11],
        "validation_seeds": [71],
        "eval_seeds": [101],
        "training": {
            "max_episodes": 2,
            "validation_every": 1,
            "min_episodes": 2,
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
        "metadata": {"purpose": "unit-test"},
    }


def _primal_config(*, estimator: str = "policy_weighted", mode: str = "train") -> dict:
    return {
        "orbit": {"satellites": 3, "planes": 1},
        "seed": 17,
        "routing": "primal_cvar",
        "learning": {
            "mode": mode,
            "batch_size": 4,
            "model": {
                "observation": "flat_mean",
                "scope": "shared",
                "hidden1": 8,
                "hidden2": 6,
                "gat_hidden": 4,
                "gat_heads": 2,
                "policy_mode": (
                    "stochastic_logits" if mode == "train" else "q_greedy"
                ),
            },
            "primal": {"cvar_estimator": estimator},
        },
    }


def _primal_batch() -> dict:
    return {
        "states": np.zeros((4, 14), dtype=np.float32),
        "next_states": np.zeros((4, 14), dtype=np.float32),
        "rewards": np.asarray([1.0, 0.5, -0.2, 2.0], dtype=np.float32),
        "actions": np.asarray([0, 1, 2, 3], dtype=np.uint8),
        "dones": np.asarray([0, 1, 0, 1], dtype=np.uint8),
        "next_legal": np.asarray(
            [
                [1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0],
                [1, 0, 1, 0, 1],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
        "costs": np.asarray([0.2, 0.3, 0.4, 0.1], dtype=np.float32),
    }


def test_primal_preflight_accepts_estimators_and_rejects_invalid_inputs():
    for estimator in ("policy_weighted", "mixture"):
        plan = runner.parse_plan(_primal_raw_plan(estimator=estimator))
        environments = design.preflight(plan)
        assert set(environments) == {"base", "held_out"}
        normalized = validate_config(
            _primal_raw_plan(estimator=estimator)["jobs"][0]["config_overrides"]
        )
        assert normalized["learning"]["primal"]["cvar_estimator"] == estimator

    assert validate_config(
        _primal_raw_plan()["jobs"][0]["config_overrides"]
    )["learning"]["primal"]["cvar_estimator"] == "policy_weighted"

    plan = runner.parse_plan(_primal_raw_plan())
    with pytest.raises(ValueError, match="routing"):
        design.preflight(
            replace(plan, jobs=(replace(plan.jobs[0], cohort="unknown_cohort"),))
        )
    with pytest.raises(ValueError, match="CPU only"):
        design.preflight(
            replace(plan, jobs=(replace(plan.jobs[0], device="cuda"),))
        )
    for bad in (True, 3, None, "unknown"):
        with pytest.raises(ConfigError, match="cvar_estimator"):
            validate_config(
                _primal_raw_plan(bad_estimator=bad)["jobs"][0]["config_overrides"]
            )


def test_primal_mixture_cvar_exact_counterexample_and_gradient():
    pytest.importorskip("torch")
    import torch
    from leo_fast.primal_trainer import PrimalCVaRTrainer

    values = torch.tensor([[[0.0, 100.0]]], dtype=torch.float32)  # [batch=1, N=1, A=2]
    probabilities = torch.tensor([[0.5, 0.5]], requires_grad=True)
    assert PrimalCVaRTrainer._mixture_cvar(
        values, probabilities, 0.25
    ).item() == pytest.approx(100.0)
    assert PrimalCVaRTrainer._mixture_cvar(
        values, probabilities, 1.0
    ).item() == pytest.approx(50.0)

    p = torch.tensor([[0.5, 0.5]], dtype=torch.float32, requires_grad=True)
    cvar = PrimalCVaRTrainer._mixture_cvar(values, p, 0.75)
    assert cvar.item() == pytest.approx(200.0 / 3.0)
    cvar.backward()
    assert torch.isfinite(p.grad).all()
    assert float(p.grad[0, 1]) == pytest.approx(100.0 / 0.75)

    # Multi-quantile N=64 non-zero cost mixture: exact piecewise-linear gradient
    # d(CVaR_0.75)/dp_1 = (100 - 20) / 0.75, and reject transposed [batch, A, N].
    q64 = torch.full((1, 64, 2), 20.0, dtype=torch.float32)
    q64[:, :, 1] = 100.0
    p64 = torch.tensor([[0.5, 0.5]], dtype=torch.float32, requires_grad=True)
    cvar64 = PrimalCVaRTrainer._mixture_cvar(q64, p64, 0.75)
    assert cvar64.item() == pytest.approx((0.5 * 100.0 + 0.25 * 20.0) / 0.75)
    cvar64.backward()
    assert float(p64.grad[0, 1]) == pytest.approx(80.0 / 0.75, rel=1e-5)
    with pytest.raises(ValueError, match="probabilities must have shape"):
        PrimalCVaRTrainer._mixture_cvar(
            torch.tensor([[[0.0], [100.0]]], dtype=torch.float32), p64.detach(), 0.25
        )

    normalized = validate_config(_primal_config())
    trainer = PrimalCVaRTrainer(
        BoundConfig(None, None, None, normalized),
        device="cpu",
    )
    quantiles = torch.zeros((1, 64, 5), dtype=torch.float32)
    quantiles[:, :, 1] = 100.0
    target = trainer._policy_weighted_target(
        quantiles, torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0]])
    )
    assert float(target.mean()) == pytest.approx(50.0)


def test_primal_mixture_train_step_and_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("torch")
    import torch
    from leo_fast.primal_trainer import PrimalCVaRTrainer

    torch.set_num_threads(1)
    mixture_bound = BoundConfig(
        None, None, None, validate_config(_primal_config(estimator="mixture"))
    )
    trainer = PrimalCVaRTrainer(mixture_bound, device="cpu")
    for _ in range(2):
        loss = trainer.train_step(_primal_batch(), agent=0)
        assert math.isfinite(loss)
    for key in ("q_loss", "cost_loss", "actor_loss", "cvar_est", "lam", "alpha", "entropy"):
        assert math.isfinite(float(trainer.last_metrics[key]))
    for module in ("actors", "reward_1", "reward_2", "cost"):
        for parameter in trainer._state.__getattribute__(module)[0].parameters():
            assert bool(torch.isfinite(parameter).all())

    checkpoint = tmp_path / "mixture.pt"
    trainer.save_checkpoint(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["primal"]["cvar_estimator"] == "mixture"

    restored = PrimalCVaRTrainer(mixture_bound, device="cpu")
    restored.load_checkpoint(checkpoint)
    assert restored._cvar_estimator == "mixture"

    policy_bound = BoundConfig(
        None, None, None, validate_config(_primal_config(estimator="policy_weighted"))
    )
    with pytest.raises(ValueError, match="checkpoint primal hyperparameters"):
        PrimalCVaRTrainer(policy_bound, device="cpu").load_checkpoint(checkpoint)

    payload["primal"].pop("cvar_estimator")
    legacy_checkpoint = tmp_path / "legacy_default.pt"
    torch.save(payload, legacy_checkpoint)
    policy_trainer = PrimalCVaRTrainer(policy_bound, device="cpu")
    policy_trainer.load_checkpoint(legacy_checkpoint)
    assert policy_trainer._cvar_estimator == "policy_weighted"
    with pytest.raises(ValueError, match="checkpoint primal hyperparameters"):
        PrimalCVaRTrainer(mixture_bound, device="cpu").load_checkpoint(legacy_checkpoint)


def _flow_stats(rows) -> tuple[float, float]:
    by_flow: dict[int, list[float]] = {}
    for row in rows:
        by_flow.setdefault(row.flow_id, []).append(row.emit_time_s)
    cvs: list[float] = []
    for times in by_flow.values():
        if len(times) < 3:
            continue
        gaps = np.diff(np.asarray(times, dtype=np.float64))
        cvs.append(float(gaps.std() / gaps.mean()))
    adjacent_same = sum(
        1 for left, right in zip(rows, rows[1:]) if left.flow_id == right.flow_id
    )
    return float(np.mean(cvs)), adjacent_same / max(1, len(rows) - 1)


def _aggregate(rows) -> list[tuple[float, int, int, int]]:
    return [(row.emit_time_s, row.src_cell, row.dst_cell, row.bits) for row in rows]


@pytest.mark.parametrize(
    "name",
    ["S1_gravity_corridor", "S6_outage_resilience"],
)
def test_independent_poisson_thinning_preserves_trace_and_spreads_flows(name):
    common = {
        "scale": "tier1_66",
        "seed": 7,
        "duration_s": 10.0,
        "warmup_s": 1.0,
        "load_mbps": 20.0,
        "corridor_pairs": [("new-york", "london")],
    }
    if name == "S6_outage_resilience":
        common["random_target_count"] = 4
    single = scenarios.build_scenario(name, **common)
    round_robin = scenarios.build_scenario(
        name, flows_per_pair=4, flow_assignment="round_robin", **common
    )
    poisson = scenarios.build_scenario(
        name, flows_per_pair=4, flow_assignment="independent_poisson", **common
    )
    assert _aggregate(single.arrivals) == _aggregate(round_robin.arrivals)
    assert _aggregate(single.arrivals) == _aggregate(poisson.arrivals)
    assert poisson.metadata["flow_assignment"] == "independent_poisson"

    rr_cv, rr_adjacent = _flow_stats(round_robin.arrivals)
    ip_cv, ip_adjacent = _flow_stats(poisson.arrivals)
    assert ip_cv > 0.85
    assert rr_cv < 0.65
    assert ip_adjacent > 0.15
    assert rr_adjacent == 0.0

    with pytest.raises(scenarios.ScenarioError, match="flow_assignment"):
        scenarios.build_scenario(name, flow_assignment="invalid", **common)
    if name == "S1_gravity_corridor":
        with pytest.raises(scenarios.ScenarioError, match="packets_per_flowlet"):
            scenarios.build_scenario(
                name,
                flows_per_pair=4,
                packets_per_flowlet=2,
                flow_assignment="independent_poisson",
                **common,
            )


def test_s6_explicit_rain_window_bounds_and_validation():
    common = {
        "scale": "tier1p5_288",
        "seed": 23,
        "duration_s": 18.0,
        "warmup_s": 3.0,
        "load_mbps": 1.0,
        "outage_profile": "rain_fade",
        "rain_lat_deg": 51.5,
        "rain_lon_deg": -0.12,
        "rain_radius_deg": 12.0,
        "rain_min_scale": 0.10,
        "rain_step_s": 0.5,
        "rain_drift_deg_per_s": 0.04,
        "access_rate_model": "constant",
    }
    bundle = scenarios.build_scenario(
        "S6_outage_resilience", rain_start_s=6.0, rain_end_s=14.0, **common
    )
    assert bundle.outages
    assert all(row.kind == "gsl" for row in bundle.outages)
    assert all(6.0 <= row.t_start < row.t_end <= 14.0 for row in bundle.outages)
    assert not any(row.t_end <= 6.0 or row.t_start >= 14.0 for row in bundle.outages)
    assert bundle.config["links"]["uplink"]["rate_model"] == "constant"
    assert bundle.config["links"]["downlink"]["rate_model"] == "constant"
    assert bundle.metadata["rain_start_s"] == 6.0
    assert bundle.metadata["rain_end_s"] == 14.0

    for invalid in (
        {"rain_start_s": 2.0},
        {"rain_start_s": 6.0, "rain_end_s": 6.0},
        {"rain_start_s": 7.0, "rain_end_s": 6.0},
        {"rain_start_s": 6.0, "rain_end_s": 19.0},
        {"rain_start_s": float("nan")},
        {"rain_start_s": True},
    ):
        with pytest.raises(scenarios.ScenarioError):
            scenarios.build_scenario("S6_outage_resilience", **common, **invalid)


def test_scenario_audit_downlink_pressure_uses_downlink_rate():
    config = {"duration_s": 2.0, "warmup_s": 0.0}
    arrivals = [
        {"bits": 12_000, "emit_time_s": 0.5, "src_cell": 0, "dst_cell": 1}
    ]
    report = _audit_demand(
        config,
        arrivals,
        ["cell-a", "cell-b"],
        access_mbps=1000.0,
        downlink_mbps=200.0,
    )
    max_downlink = report["max_cell_downlink_mbps"]
    assert report["max_cell_downlink_pressure_ratio"] == pytest.approx(
        max_downlink / 200.0, rel=1e-12
    )
    assert report["max_cell_downlink_pressure_ratio"] != pytest.approx(
        max_downlink / 1000.0, rel=1e-6
    )

    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier1_66",
        seed=7,
        duration_s=2.0,
        warmup_s=0.5,
        load_mbps=10.0,
        corridor_pairs=[("new-york", "london")],
    )
    bundle.config["links"]["downlink"]["constant_bps"] = 200_000_000
    audited = audit_scenario_bundle(bundle, case_id="downlink-rate")["demand"]
    assert audited["max_cell_downlink_pressure_ratio"] == pytest.approx(
        audited["max_cell_downlink_mbps"] / 200.0, rel=1e-12
    )


def test_benchmark_v3_calibrated_packet_contract():
    benchmark_v3.validate()
    cases = benchmark_v3.cases()
    assert len(cases) == 18
    assert all(case["config_overrides"]["granularity"] == "packet" for case in cases.values())
    for case in cases.values():
        for key in (
            "flowlet_gap_s",
            "flowlet_congestion_break_ratio",
            "flowlet_break_cooldown_s",
            "flowlet_max_age_s",
        ):
            assert key not in case["config_overrides"]
    loads = [
        cases[cid]["overrides"]["load_mbps"]
        for cid in (
            "A0_gatekeeper_0p6x",
            "A1_load_0p8x",
            "A2_load_1p0x",
            "A3_load_1p2x",
            "A4_load_1p5x",
        )
    ]
    assert loads == [900.0, 1200.0, 1500.0, 1800.0, 2250.0]
    assert cases["A6_mega1584_longhaul_1p4x"]["overrides"]["load_mbps"] == 3200.0
    assert cases["A5_hotspot_shift_1p6x"]["overrides"]["duration_s"] == 65.0
    assert cases["B2c_pure_aoi_lag_300ms"]["overrides"]["load_mbps"] == 1500.0
    for cid in ("B2c_pure_aoi_lag_300ms", "B2d_flicker_plus_aoi_300ms"):
        assert cases[cid]["config_overrides"]["control"]["extra_aoi_lag_per_hop"] is False
    b2e = cases["B2e_rainfade_onset_recovery"]["overrides"]
    assert b2e["rain_lat_deg"] == 51.5
    assert b2e["rain_lon_deg"] == -0.12
    assert b2e["rain_step_s"] == 0.5
    assert b2e["access_rate_model"] == "constant"
    assert b2e["rain_start_s"] == 6.0
    assert b2e["rain_end_s"] == 14.0
    assert cases["OOD2_unseen_pairs_fault_rain"]["overrides"]["access_rate_model"] == "constant"
    for cid, case in cases.items():
        if case["overrides"].get("flows_per_pair", 1) > 1:
            assert case["overrides"]["flow_assignment"] == "independent_poisson", cid
