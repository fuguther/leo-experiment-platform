"""Contracts for the fair queue-delay DRL baseline pair."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from CODE.leo_sim import kernel
from CODE.leo_sim.queue_risk import (
    QUEUE_DELAY_CVAR,
    RISK_NEUTRAL_QUEUE_DELAY,
    estimate_cost,
    normalize_risk_objective,
    summarize_queue_wait,
    validate_risk_cost,
)
from CODE.leo_sim.rl.agents.primal_cvar import (
    ACTION_COUNT,
    INPUT_DIM,
    PACKET_INPUT_DIM,
    RISK_QUANTILES,
    SATELLITE_INPUT_DIM,
    NumpyPrimalCVaR,
)
from CODE.leo_sim.rl.observations import ACTIONS


def _zero_weights():
    return {
        "satellite_w": np.zeros((SATELLITE_INPUT_DIM, 64), dtype=np.float32),
        "satellite_b": np.zeros(64, dtype=np.float32),
        "packet_w": np.zeros((PACKET_INPUT_DIM, 32), dtype=np.float32),
        "packet_b": np.zeros(32, dtype=np.float32),
        "trunk128_w": np.zeros((96, 128), dtype=np.float32),
        "trunk128_b": np.zeros(128, dtype=np.float32),
        "trunk64_w": np.zeros((128, 64), dtype=np.float32),
        "trunk64_b": np.zeros(64, dtype=np.float32),
        "utility_w": np.zeros((64, ACTION_COUNT), dtype=np.float32),
        "utility_b": np.zeros(ACTION_COUNT, dtype=np.float32),
        "risk_w": np.zeros((64, ACTION_COUNT * RISK_QUANTILES),
                           dtype=np.float32),
        "risk_b": np.zeros(ACTION_COUNT * RISK_QUANTILES, dtype=np.float32),
    }


def test_mean_and_cvar_can_choose_different_actions_with_same_weights(tmp_path):
    weights = _zero_weights()
    risk = weights["risk_b"].reshape(ACTION_COUNT, RISK_QUANTILES)
    risk[1, :-1] = -5.0
    risk[1, -1] = 5.0
    risk[2, :] = 0.0
    risk[3:, :] = 10.0
    path = tmp_path / "online.npz"
    np.savez_compressed(path, **weights)
    mask = {action: action != "deliver" for action in ACTIONS}
    obs = np.zeros(INPUT_DIM, dtype=np.float32)

    mean_policy = NumpyPrimalCVaR(
        path, risk_objective=RISK_NEUTRAL_QUEUE_DELAY, lambda_pd=1.0)
    cvar_policy = NumpyPrimalCVaR(
        path, risk_objective=QUEUE_DELAY_CVAR, lambda_pd=1.0,
        cvar_alpha=0.75)
    assert mean_policy.choose(obs, mask) == "N"
    assert cvar_policy.choose(obs, mask) == "S"
    assert mean_policy.counters()["risk_estimator"] == "mean"
    assert cvar_policy.counters()["risk_estimator"] == "cvar"
    assert mean_policy.counters()["paper_reproduction"] is False


def test_queue_cost_accepts_seconds_while_legacy_cost_stays_binary():
    assert validate_risk_cost(0.25, QUEUE_DELAY_CVAR) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="0.0 or 1.0"):
        validate_risk_cost(0.25, "failure_indicator_cvar")
    with pytest.raises(ValueError, match="finite and non-negative"):
        validate_risk_cost(-0.1, QUEUE_DELAY_CVAR)
    with pytest.raises(ValueError, match="unknown risk objective"):
        normalize_risk_objective("not-an-objective")


def test_estimate_cost_uses_mean_or_tail_of_the_same_quantiles():
    values = np.asarray([[0.1] * 15 + [5.0]])
    assert estimate_cost(values, RISK_NEUTRAL_QUEUE_DELAY)[0] < \
        estimate_cost(values, QUEUE_DELAY_CVAR, alpha=0.75)[0]


def test_queue_wait_summary_uses_only_isl_service_and_keeps_offered_cohort():
    ledgers = {
        "packet_fates": {"1": ["DELIVERED", 1], "2": ["NO_ROUTE", 1]},
        "packet_events": [
            {"kind": "queue_enter", "queue_id": 1, "at": 0.0},
            {"kind": "service_start", "stage": "uplink", "queue_id": 1,
             "pid": 1, "at": 0.25},
            {"kind": "queue_enter", "queue_id": 2, "at": 0.5},
            {"kind": "service_start", "stage": "isl", "queue_id": 2,
             "pid": 1, "at": 0.625},
        ],
    }
    summary = summarize_queue_wait(ledgers, alpha=0.75)
    assert summary["count"] == 2
    assert summary["mean_s"] == pytest.approx(0.0625)
    assert summary["cvar_s"] == pytest.approx(0.125)


def test_terminal_total_is_not_reused_as_transition_cost():
    pkt = kernel.DataPacket(
        1, "src", "dst", 100, None, 0.0, research_deadline_at=None)
    pkt.learning_state = np.zeros(INPUT_DIM, dtype=np.float32)
    pkt.learning_action = "N"
    pkt.learning_sat = 3
    pkt.learning_queue_wait_pending_s = 0.25
    pkt.queue_wait_total_s = 3.5
    remembered = {}
    learner = object()

    def remember(*args, **kwargs):
        remembered["args"] = args
        remembered["kwargs"] = kwargs

    runner = object.__new__(kernel.Kernel)
    runner.learner = learner
    runner.timeline_sink = None
    runner._learning_open = {pkt}
    runner._learning_state_dim = lambda: INPUT_DIM
    runner._learner_remember = remember
    assert runner._finish_queue_risk_transition(pkt, "delivered")
    assert remembered["kwargs"]["terminal_cost"] == pytest.approx(0.25)
    assert pkt.learning_queue_wait_pending_s == 0.0
    assert pkt.queue_wait_total_s == pytest.approx(3.5)
    assert not runner._finish_queue_risk_transition(pkt, "delivered")


def test_risk_pair_cli_contract_and_builder_have_no_deadlines(tmp_path):
    from CODE.scripts import stale_state_scenarios
    from CODE.scripts.pigou_study import (
        _risk_pair_offline_config, risk_pair_spec)

    smoke = risk_pair_spec({}, smoke=True)
    assert smoke["train_seed"] == 11
    assert smoke["validation_seeds"] == [43]
    assert smoke["test_seeds"] == [42]
    assert smoke["collect"]["train_every_steps"] >= 512
    assert smoke["offline"]["checkpoint_steps"]
    assert smoke["offline"]["steps"] > 0
    assert smoke["queue_observation"]["age_ms"] == 50.0
    assert smoke["queue_observation"]["band_ms"] == 50.0
    assert smoke["queue_observation"]["fallback"] == "missing"
    assert smoke["offline"]["steps"] == 128
    assert smoke["stop_after"] == "test"
    with pytest.raises(ValueError, match="stop_after"):
        risk_pair_spec({"stop_after": "test-before-validation"})
    with pytest.raises(ValueError, match="disjoint"):
        risk_pair_spec({"train_seed": 11, "validation_seeds": [11],
                        "test_seeds": [42]})
    with pytest.raises(ValueError, match="36 s"):
        risk_pair_spec({"train_seed": 11, "validation_seeds": [43],
                        "test_seeds": [42], "duration_s": 30.0})
    alternating = risk_pair_spec({
        "scene": "pressure_alternating", "load": "overload",
        "train_seed": 11, "validation_seeds": [43],
        "test_seeds": [42],
    })
    assert alternating["queue_observation"]["fallback"] == "missing"
    offline = _risk_pair_offline_config(
        alternating, QUEUE_DELAY_CVAR, replay_rows=100, batch_size=2)
    assert offline["queue_observation_source"] == "arrived_history"
    assert offline["queue_observation_age_ms"] == 50.0
    assert offline["queue_observation_band_ms"] == 50.0
    assert offline["queue_observation_fallback"] == "missing"
    stress = risk_pair_spec({
        "scene": "pressure_alternating_stress", "load": "overload",
        "train_seed": 11, "validation_seeds": [43],
        "test_seeds": [42],
    })
    assert stress["scene"] == "pressure_alternating_stress"
    severe = risk_pair_spec({
        "scene": "pressure_alternating_severe", "load": "overload",
        "train_seed": 11, "validation_seeds": [43],
        "test_seeds": [42],
    })
    assert severe["scene"] == "pressure_alternating_severe"
    fixed = risk_pair_spec({
        "scene": "pressure_corridor_switch", "load": "overload",
        "train_seed": 11, "validation_seeds": [43],
        "test_seeds": [42],
    })
    assert fixed["scene"] == "pressure_corridor_switch"
    fast = risk_pair_spec({
        "scene": "pressure_corridor_switch_fast", "load": "overload",
        "train_seed": 11, "validation_seeds": [43],
        "test_seeds": [42],
    })
    assert fast["scene"] == "pressure_corridor_switch_fast"
    for scene in ("pressure_corridor_switch_fast_160",
                  "pressure_corridor_switch_fast_165",
                  "pressure_corridor_switch_fast_mid_buffer4",
                  "pressure_corridor_switch_fast_mid",
                  "pressure_corridor_switch_fast_severe",
                  "pressure_corridor_switch_target20",
                  "pressure_corridor_switch_buffer1m6",
                  "pressure_corridor_switch_severe",
                  "pressure_corridor_switch_buffer16",
                  "pressure_corridor_switch_mid"):
        accepted = risk_pair_spec({
            "scene": scene, "load": "overload",
            "train_seed": 11, "validation_seeds": [43],
            "test_seeds": [42],
        })
        assert accepted["scene"] == scene

    built = stale_state_scenarios.build(
        tmp_path / "scenario", seed=11, scene="intersection", load="medium")
    assert built["config"]["scenario"]["duration_s"] == 36.0
    assert built["config"]["scenario"]["seed"] == 11
    assert built["config"]["demand"]["deadline_s"] is None
    assert built["config"]["demand"]["research_deadline_s"] is None
    assert built["config"]["routing"]["max_hops"] == 64
    assert built["trace_identity"]["deadline_policy"] == "none"
    assert Path(built["trace_path"]).is_file()
    json.dumps(built["config"], allow_nan=False)


def test_production_queue_risk_learning_config_resolves(tmp_path):
    from CODE.leo_sim import config
    from CODE.scripts import pigou_study, stale_state_scenarios

    spec = pigou_study.risk_pair_spec({"scene": "intersection"})
    scenario = stale_state_scenarios.build(
        tmp_path, seed=11, scene="intersection", load="medium")
    raw = scenario["config"]
    raw["routing"].update(learning_enabled=True, contract="PRIMAL")
    raw["learning"].update(pigou_study._risk_learning_config(
        spec, QUEUE_DELAY_CVAR, mode="train", seed=11))
    resolved = config.resolve_config(raw)["config"]
    assert resolved["learning"]["queue_observation_source"] == "arrived_history"
    assert resolved["learning"]["queue_observation_age_ms"] == 50
    assert resolved["learning"]["queue_observation_band_ms"] == 50
    assert resolved["learning"]["queue_observation_fallback"] == "missing"
