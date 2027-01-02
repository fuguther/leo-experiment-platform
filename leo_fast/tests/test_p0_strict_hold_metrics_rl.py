"""Regression tests for P0 strict_paper_mode hold, censored metrics, cooldown_s, and RL runner fixes."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from leo_fast import config as prod_config, experiment_runner as er, paper_contract as pc, runner


def _base_strict_cfg(routing: str = "shortest_delay") -> dict:
    return {
        "routing": routing,
        "granularity": "packet",
        "max_hops": 32,
        "duration_s": 10.0,
        "warmup_s": 1.0,
        "cooldown_s": 0.5,
        "seed": 7,
        "device": "cpu",
        "diag_track_packet_revisit": True,
        "strict_paper_mode": True,
        "orbit": {
            "satellites": 16,
            "planes": 4,
            "topology_mode": "orbital_grid",
            "min_isl_clearance_km": 100.0,
            "min_elevation_deg": 25.0,
        },
        "links": {
            "isl": {"constant_bps": 100e6, "buffer_bits": 1_200_000},
            "uplink": {"constant_bps": 500e6, "buffer_bits": 10_000_000},
            "downlink": {"constant_bps": 500e6, "buffer_bits": 10_000_000},
        },
        "access": {
            "flow_ingress_mode": "flow_sticky_geometry",
            "max_ingress_beams": 4,
        },
        "control": {
            "enabled": True,
            "local_telemetry_mode": "snapshot",
            "interval_s": 0.05,
            "trigger": "periodic",
            "vis_k": 2,
            "advertise_visible_egress": True,
            "extra_aoi_lag_per_hop": False,
        },
        "routing_params": {
            "multi_egress_anycast": True,
            "attempt_isl_admission": True,
        },
    }


def test_cooldown_s_validation_and_contract():
    cfg = _base_strict_cfg()
    validated = pc.validate_strict_paper_config(cfg)
    assert validated["cooldown_s"] == 0.5
    sim_cfg = pc.to_sim_config(validated)
    prod = prod_config.validate_config(sim_cfg)
    assert prod["cooldown_s"] == 0.5

    bad = _base_strict_cfg()
    bad["cooldown_s"] = 9.0  # warmup_s(1.0) + cooldown_s(9.0) == duration_s(10.0)
    with pytest.raises(ValueError, match="cooldown_s"):
        pc.validate_strict_paper_config(bad)

    # Omitting cooldown_s keeps legacy normalized config keys untouched.
    legacy = prod_config.validate_config({"duration_s": 10.0, "warmup_s": 1.0})
    assert "cooldown_s" not in legacy


def test_b1_edge_tree_strict_paper_does_not_inject_legacy_keys():
    cfg = _base_strict_cfg(routing="learned")
    cfg.pop("device")
    cfg["orbit"].pop("topology_mode")
    cfg["learning"] = {
        "mode": "train",
        "model": {"observation": "edge_tree", "edge_two_hop": True},
        "reward": {"kind": "queue"},
    }
    bound, semantics = er._bind_cohort_execution("train", "edge_tree", cfg)
    assert semantics["routing"] == "learned"
    paper_view = copy.deepcopy(bound)
    paper_view["device"] = "cpu"
    paper_view["orbit"]["topology_mode"] = "orbital_grid"
    # Must still pass strict paper SHA computation without forbidden legacy keys!
    digest = pc.compute_paper_contract_sha256(paper_view)
    assert len(digest) == 64


def test_b2_policy_overrides_preserves_strict_paper_and_vis_k():
    cfg = _base_strict_cfg(routing="learned")
    policy = er._policy_overrides(cfg)
    assert policy["strict_paper_mode"] is True
    assert policy["diag_track_packet_revisit"] is True
    assert policy["cooldown_s"] == 0.5
    assert policy["control"]["vis_k"] == 2
    assert policy["control"]["advertise_visible_egress"] is True
    assert policy["control"]["extra_aoi_lag_per_hop"] is False


def test_b3_frozen_eval_materializes_cleanly_under_strict_paper_mode():
    cfg = _base_strict_cfg(routing="learned")
    cfg.pop("device")
    cfg["orbit"].pop("topology_mode")
    cfg["learning"] = {
        "mode": "off",  # typical default from scenario before frozen_eval merge
        "model": {"observation": "flat_edge_slots"},
        "reward": {"kind": "queue"},
    }
    plan = er.parse_plan(
        {
            "name": "frozen_strict_regression",
            "schema_version": "leo-fast-experiment-plan-v1",
            "source_commit": "0" * 40,
            "train_seeds": [],
            "validation_seeds": [],
            "eval_seeds": [101],
            "jobs": [
                {
                    "kind": "frozen_eval",
                    "device": "cpu",
                    "cohort": "ddqn_mlp",
                    "seed": 101,
                    "scenario": "S1_gravity_corridor",
                    "arm": "default",
                    "scale": "tier1_66",
                    "checkpoint_path": "dummy.pt",
                    "checkpoint_sha256": "a" * 64,
                    "checkpoint_role": "best",
                    "origin_commit": "0" * 40,
                    "origin_plan_sha256": "b" * 64,
                    "overrides": {"ephemeris_topology_mode": "orbital_grid"},
                    "config_overrides": {"strict_paper_mode": True},
                }
            ],
            "evaluation_cases": [
                {
                    "name": "eval_s1",
                    "scenario": "S1_gravity_corridor",
                    "arm": "default",
                    "scale": "tier1_66",
                    "overrides": {"ephemeris_topology_mode": "orbital_grid"},
                    "config_overrides": {"strict_paper_mode": True},
                }
            ],
            "execution": {"priority": 1},
        }
    )

    class _FakeScenarioAPI:
        def build_scenario(self, scenario, scale, seed, **overrides):
            c = copy.deepcopy(cfg)
            c["seed"] = seed
            return SimpleNamespace(name=scenario, scale=scale, seed=seed, config=c)

    _, out_cfg = er._materialize_bundle(plan.jobs[0], 101, _FakeScenarioAPI())
    assert out_cfg["strict_paper_mode"] is True


def test_b5_train_until_done_stops_sampling_immediately_on_cap():
    class _FakeSim:
        def __init__(self):
            self._done = False
            self.samples = 0
            self.run_until_calls = []
            self.sync_calls = 0
            self.stopped = 0

        def stop_training_triggers(self):
            self.stopped += 1

        def done(self):
            return self._done

        def run_until_train_ready(self):
            return [0, 0, 0, 0, 0]

        def sample_replay(self, agent, count):
            self.samples += 1
            return {"agent": agent, "count": count}

        def sync_weights(self, weights, sat_ids=None):
            self.sync_calls += 1

        def run_until(self, t):
            self.run_until_calls.append(t)
            self._done = True

        def finalize(self):
            return {"training_batches": self.samples}

    class _FakeTrainer:
        batch_size = 32
        scope = "shared"
        mode = "train"
        config = {
            "duration_s": 6.0,
            "learning": {"mode": "train", "batch_size": 32, "model": {"scope": "shared"}},
        }

        def export_flat_weights(self):
            return [0.0]

        def train_step(self, batch, agent=0, materialize=True):
            return {"loss": 0.1}

    sim = _FakeSim()
    summary = runner.train_until_done(
        sim, _FakeTrainer(), max_grad_updates_per_episode=2
    )
    assert sim.samples == 2
    assert summary["training_batches"] == 2
    assert sim.run_until_calls == [6.0]


def test_native_strict_paper_censored_metrics_and_zero_strategy_hold():
    pytest.importorskip("_leo_core")
    raw = _base_strict_cfg(routing="flowlet_ecmp")
    raw["granularity"] = "flowlet"
    raw["duration_s"] = 0.4
    raw["warmup_s"] = 0.1
    raw["cooldown_s"] = 0.1
    raw["orbit"] = {
        "topology_mode": "orbital_grid",
        "satellites": 66,
        "planes": 6,
        "altitude_km": 550.0,
        "inclination_deg": 53.0,
        "min_elevation_deg": 20.0,
        "min_isl_clearance_km": 100.0,
    }
    sim = runner.create_simulation(
        raw,
        [(0.0, 0.0), (0.0, 45.0)],
        [],
        strict_paper=True,
    )
    sim.stop_training_triggers()
    sim.run_until(0.4)
    summary = sim.finalize()
    for key in (
        "censored_cvar1_s",
        "censored_p99_delay_s",
        "deadline_delivery_rate_100ms",
        "deadline_delivery_rate_150ms",
        "deadline_delivery_rate_200ms",
    ):
        assert key in summary, f"missing {key} in strict_paper_mode finalize dict"
    assert summary.get("held_policy_calls", 0) == 0
