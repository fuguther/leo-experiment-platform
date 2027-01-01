from copy import deepcopy
from dataclasses import replace
from itertools import product
import math
from pathlib import Path

import numpy as np
import pytest

from leo_fast import design
from leo_fast import experiment_runner as runner
from leo_fast.trainer import PyTorchDDQNTrainer


@pytest.fixture
def example():
    return design._read(Path(__file__).with_name("recent_node_exclusion.json"))


def test_design_reconstruction_and_tamper(example, tmp_path):
    target = tmp_path / "plans"
    assert design.materialize(example, "a"*40, target) == 6
    design.materialize(example, "a"*40, target, verify=True)
    tasks = design._read(target / "manifest.json")["tasks"]
    assert {(v["seed"], v["factors"]["config_overrides.tabu_history_len"])
            for v in tasks.values()} == set(product([11,12,13], [0,4]))
    next(target.glob("*/plan.json")).write_text("{}")
    with pytest.raises(ValueError, match="modified"):
        design.materialize(example, "a"*40, target, verify=True)


def test_factorial_and_one_at_a_time(example):
    example["job"]["config_overrides"]["control"]["interval_s"] = 0.05
    example["factors"]["config_overrides.control.interval_s"] = [0.05, 1.0]
    assert len(design.compile_design(example, "a"*40)) == 9
    example["method"] = "factorial"
    assert len(design.compile_design(example, "a"*40)) == 12
    example["factors"]["config_overrides.unknown"] = [0, 1]
    with pytest.raises(ValueError, match="unknown factor"):
        design.compile_design(example, "a"*40)


def test_resource_and_holdout_checks(example):
    example["job"]["device"] = "cuda"
    with pytest.raises(ValueError, match="cpu"):
        design.compile_design(example, "a"*40)
    example["job"]["device"] = "cpu"
    example["protocol"]["validation_cases"] = [dict(example["protocol"]["ood"], name="renamed")]
    with pytest.raises(ValueError, match="duplicate held-out"):
        design.compile_design(example, "a"*40)
    example["job"].update(scenario="S9_hotspot_shift_overflow",
                          overrides=dict(duration_s=50, load_mbps=3600))
    with pytest.raises(ValueError, match="packet estimate"):
        design.compile_design(example, "a"*40)


def test_identity_and_policy(example):
    raw = next(iter(design.compile_design(example, "a"*40).values()))["plan"]
    p = runner.parse_plan(raw)
    key = runner._recipe_id(p, p.jobs[0], "r")
    assert runner._recipe_id(replace(p, evaluation_workers=2), p.jobs[0], "r") == key
    raw["validation_cases"] = [dict(raw["ood"], name="validation")]
    changed = runner.parse_plan(raw)
    assert runner._recipe_id(changed, changed.jobs[0], "r") != key
    policy = dict(control=dict(enable_ddv=True, ddv_beta_q=2, interval_s=1),
                  routing_params=dict(attempt_isl_admission=True), tabu_history_len=4,
                  flowlet_asymmetric_hysteresis=True, flowlet_detour_cooldown_s=0.015)
    carried = runner._policy_overrides(policy)
    policy["control"].pop("interval_s")
    assert carried == policy


@pytest.mark.parametrize("rows", [[], [{"z": 1, "a": "测"}, {"bits": 12000}]])
def test_stream_digest_preserves_canonical_bytes(rows):
    data = dict(arrivals=rows, cells=[], topology=None, ephemeris=None, outages=[], flow_classes=None)
    assert runner._input_sha256(data) == runner._sha256_value(data)


@pytest.mark.parametrize("extended,siblings,reward", list(product([False, True], repeat=3)))
def test_training_checkpoint_roundtrip(example, tmp_path, extended, siblings, reward):
    config = deepcopy(example["job"]["config_overrides"])
    config["learning"]["model"].update(edge_use_slack_and_slope=extended,
                                       edge_sibling_context=siblings)
    config["learning"]["edge_outage_aware_reward"] = reward
    t = PyTorchDDQNTrainer(config, device="cpu")
    x = np.ones((8, 152 if extended else 144), dtype=np.float32)
    prior = np.tile([0, *([-math.log(4)]*4)], (8,1))
    batch = dict(states=x, next_states=x, rewards=np.ones(8), dones=np.zeros(8),
                 actions=np.ones(8,dtype=int), next_legal=prior<0,
                 log_prior=prior, next_log_prior=prior)
    for _ in range(2):
        assert math.isfinite(t.train_step_metrics(batch)["loss"])
    path = tmp_path / "model.pt"
    t.save_checkpoint(path)
    config["learning"]["mode"] = "frozen"
    frozen = PyTorchDDQNTrainer(config, device="cpu")
    frozen.load_checkpoint(path)
    np.testing.assert_array_equal(t.export_flat_weights(), frozen.export_flat_weights())


def test_cross_family_matrix_and_held_out_geometry(example):
    job = example["job"]
    job["cohort"] = "ddqn_mlp"
    job["config_overrides"]["learning"] = dict(
        mode="train", model=dict(observation="flat_mean", scope="shared"))
    example["protocol"]["evaluation_cases"] = [dict(example["protocol"]["ood"], name="damage")]
    example["protocol"]["ood"] = dict(scenario=job["scenario"], scale="tier1p5_288",
                                      overrides=job["overrides"])
    tasks = design.compile_design(example, "a"*40)
    assert len(tasks) == 6
    raw = next(iter(tasks.values()))["plan"]
    raw["jobs"][0]["config_overrides"]["tabu_history_len"] = 5
    with pytest.raises(ValueError, match="factor does not match"):
        design.preflight(runner.parse_plan(raw))


def test_on_demand_compute_matches_full_matrix(monkeypatch):
    from leo_fast import scenarios
    options = dict(duration_s=0.1, load_mbps=0.2)
    matrix = scenarios.build_scenario("S7_onboard_compute", **options)
    original = scenarios._bundle
    calls = []

    def record(**kwargs):
        calls.append(kwargs["metadata"]["arm"])
        return original(**kwargs)

    monkeypatch.setattr(scenarios, "_bundle", record)
    for name in matrix.arm_names:
        selected = scenarios.build_scenario(matrix.name, requested_arm=name, **options)
        assert selected.data_digest() == matrix.variant(name).data_digest()
        assert not selected.variants
    assert len(calls) == 40
    with pytest.raises(scenarios.ScenarioError):
        scenarios.build_scenario(matrix.name, requested_arm="invalid", **options)

def test_benchmark_multi_algorithm_and_isolation(example):
    job = example.pop("job")
    example["protocol"].pop("ood")
    ddqn = deepcopy(job)
    ddqn["cohort"] = "ddqn_mlp"
    ddqn["config_overrides"]["learning"] = dict(mode="train", model=dict(scope="shared", observation="flat_mean"))
    example.update(benchmark="benchmark.json", seeds=[11], algorithms=[
        dict(job=dict(kind="analytic", cohort="shortest_delay", device="cpu",
                      config_overrides=dict(routing="shortest_delay"))),
        dict(job=ddqn), dict(job=ddqn),
        dict(job=job, factors=example.pop("factors"), method=example.pop("method"))])
    tasks = design.compile_design(example, "a"*40)
    assert len(tasks) == 25
    learned = [runner.parse_plan(t["plan"]) for t in tasks.values() if t["plan"]["training"]]
    assert len(learned) == 3
    for plan in learned:
        assert len(list(runner._final_tasks(plan, plan.jobs[0], Path("."), {}))) == 22
        changed = replace(plan, priority=0, evaluation_workers=5)
        assert runner._recipe_payload(plan, plan.jobs[0], "r") == runner._recipe_payload(changed, changed.jobs[0], "r")
    ddqn["scale"] = "tier1p5_588"
    with pytest.raises(ValueError, match="leakage"):
        design.compile_design(example, "a"*40)
