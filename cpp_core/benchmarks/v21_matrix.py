"""Generate explicit V2.1 plans for the existing resumable experiment runner."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

from leo_fast.experiment_runner import (
    PLAN_SCHEMA, _encode_nonfinite, _job_id, _load_json, _verify_seal,
    assess_s3_bottleneck, parse_plan,
)

SMALL = "tier1_66"
LARGE = "tier2_1584"
S1_BASE_SCALES = (SMALL, LARGE)
S1_AVAILABLE_SCALES = (SMALL, "tier1p5_288", "tier1p5_588", LARGE)
SCENARIOS = {
    1: "S1_gravity_corridor", 2: "S2_microburst_aqm", 3: "S3_regional_surge",
    4: "S4_aoi_oscillation", 5: "S5_reconfig_3isl", 6: "S6_outage_resilience",
    7: "S7_onboard_compute", 9: "S9_hotspot_shift_overflow", 10: "S10_solar_rain_lfa",
}
ONLINE = (
    "shortest_hop", "shortest_delay", "backpressure", "flowlet_ecmp", "composite_spf",
    "elb", "dbpr", "dbpr_rect_box", "brace", "llb", "skylink_mab",
)
CORE = ("shortest_delay", "composite_spf", "elb", "dbpr", "brace", "skylink_mab")
TRAINERS = (
    ("ddqn_mlp", "learned", "flat_mean", 1, 2),
    ("ddqn_gat", "learned", "gat", 1, 2),
    ("ddqn_gat", "learned", "gat", 2, 2),
    ("ddqn_gat", "learned", "gat", 3, 2),
    ("residual_bp", "residual_bp", "flat_mean", 1, 2),
    ("primal_cvar", "primal_cvar", "gat", 2, 2),
)


def analytic_job(table, label, number, policy, seed, *, scale=SMALL, arm="default",
                 overrides=None, config=None):
    routing = "dbpr" if policy == "dbpr_rect_box" else policy
    patch = {"routing": routing, **(config or {})}
    control = dict(patch.get("control", {}))
    if policy in ("llb", "skylink_mab"):
        control["enabled"] = False
    if policy == "elb":
        control.setdefault("interval_s", 0.005)
    if control:
        patch["control"] = control
    if policy in ("flowlet_ecmp", "brace"):
        patch.setdefault("granularity", "flowlet")
    routing_params = dict(patch.get("routing_params", {}))
    routing_params.setdefault("attempt_isl_admission", True)
    patch["routing_params"] = routing_params
    patch.setdefault("max_pending_events", 10_000_000)
    patch.setdefault("max_processed_events", 600_000_000)
    return {
        "kind": "analytic", "cohort": f"{table}__{label}__{policy}",
        "scenario": SCENARIOS[number], "scale": scale, "seed": seed, "arm": arm,
        "overrides": overrides or {}, "config_overrides": patch,
    }


def _plan(commit, name, jobs, metadata):
    return {
        "schema_version": PLAN_SCHEMA, "source_commit": commit, "name": name, "jobs": jobs,
        "train_seeds": [], "validation_seeds": [], "eval_seeds": [], "metadata": metadata,
    }


def _bind_fixed_mix_load(job, calibration, reference, rho):
    if calibration is None:
        return
    record = calibration["references"][reference]
    for key, value in record["scenario_overrides"].items():
        if key in job["overrides"] and job["overrides"][key] != value:
            raise ValueError(f"{job['cohort']} stimulus disagrees with capacity reference {reference}")
        job["overrides"][key] = value
    job["fixed_mix_load"] = {"reference": reference, "rho": rho}


def analytic_plan(commit, tier, capacity_mbps, *, s7_absolute_mbps=None,
                  calibration=None, s3_minimum_effect_pp=None, s1_scales=S1_BASE_SCALES):
    is_health = tier == "health"
    duration, warmup = (60.0, 10.0) if tier == "paper" else (30.0, 5.0)
    seeds = {"health": (101,), "fast": (101, 102, 103), "paper": tuple(range(101, 106))}[tier]
    window = {"duration_s": duration, "warmup_s": warmup}
    jobs = []
    omitted_strata = []

    def add(table, label, scenario, policy, seed, *, scale=SMALL, arm="default",
            config=None, reference=None, require_isl=False, **overrides):
        job = analytic_job(table, label, scenario, policy, seed, scale=scale, arm=arm,
                           overrides={**window, **overrides}, config=config)
        if require_isl:
            job["measurement_premise"] = "routing_isl_bottleneck"
        if reference is not None:
            _bind_fixed_mix_load(job, calibration, *reference)
        jobs.append(job)

    for scale, seed in itertools.product(s1_scales, seeds):
        if scale == SMALL:
            policies = CORE if is_health else ONLINE
            ratios = (0.40, 0.85, 1.15, 1.50)
        else:
            policies = CORE[:-1] if is_health else CORE
            ratios = (0.40,) if is_health else (0.40, 0.85, 1.15)
        for policy, rho in itertools.product(policies, ratios):
            add("t1", f"rho{rho:.2f}", 1, policy, seed, scale=scale,
                load_mbps=rho * capacity_mbps[scale], utc_start_hour=14.0,
                reference=(scale, rho),
                require_isl=rho > 1.0,
                corridor_pairs=[["new-york", "london"]], control_vis_k=2,
                flows_per_pair=64,
                config={"control": {"enabled": True, "interval_s": 0.125}}
                if scale != SMALL else None)
    if not is_health:
        for hour in (2, 8, 14, 20):
            label = f"utc{hour:02}_tier1_66"
            capacity = capacity_mbps[label]
            if capacity is None:
                omitted_strata.append(label)
                continue
            for seed, policy in itertools.product(seeds, ONLINE):
                add("t1", f"rho1.15_utc{hour:02}", 1, policy, seed, utc_start_hour=float(hour),
                    load_mbps=1.15 * capacity, reference=(label, 1.15), require_isl=True)
    aqm_arms = ("default", "head_drop_ecn_1x") if is_health else (
        "drop_tail_0p5x", "default", "drop_tail_2x",
        "head_drop_ecn_0p5x", "head_drop_ecn_1x", "head_drop_ecn_2x",
    )
    for seed, policy, arm in itertools.product(seeds, CORE[:1] if is_health else CORE, aqm_arms):
        add("t2", "aqm", 2, policy, seed, arm=arm, require_isl=True)
    if not is_health and capacity_mbps["s4_tier1_66"] is None:
        omitted_strata.append("s4_tier1_66")
    if not is_health and capacity_mbps["s4_tier1_66"] is not None:
        load_s4 = 1.10 * capacity_mbps["s4_tier1_66"]
        for seed, policy, period in itertools.product(seeds, ("composite_spf", "elb", "dbpr", "brace"),
                                                     (0.002, 0.010, 0.050, 0.250)):
            add("t3", f"periodic{period:g}", 4, policy, seed, load_mbps=load_s4,
                reference=("s4_tier1_66", 1.10), require_isl=True,
                config={"packet_pool_capacity": 1_500_000,
                        "control": {"trigger": "periodic", "interval_s": period}})
        for seed, policy in itertools.product(seeds, ("composite_spf", "elb", "dbpr", "brace")):
            add("t3", "voi", 4, policy, seed, load_mbps=load_s4,
                reference=("s4_tier1_66", 1.10), require_isl=True,
                config={"packet_pool_capacity": 1_500_000,
                        "control": {"trigger": "threshold_voi", "min_trigger_interval_s": 0.002}})
        for seed in seeds:
            add("t3", "elb5ms", 4, "elb", seed, load_mbps=load_s4,
                reference=("s4_tier1_66", 1.10), require_isl=True,
                config={"packet_pool_capacity": 1_500_000,
                        "control": {"trigger": "periodic", "interval_s": 0.005}})
    case_policies = CORE[:1] if is_health else CORE
    for seed, policy in itertools.product(seeds, case_policies):
        for scenario, arms in (
            (3, ("isl_only", "gsl_coupled")), (6, ("no_outage", "regional_damage")),
            (9, ("default", "atlantic_no_shift")),
            (10, ("no_disturbance", "sun_rain_correlated", "lfa_flood")),
        ):
            scenario_window = (
                {"duration_s": 60.0, "warmup_s": 10.0}
                if scenario in (9, 10) else {"paired_traffic": True} if scenario == 3 else {}
            )
            for arm in arms:
                config = None
                add("t4", f"s{scenario}", scenario, policy, seed, arm=arm,
                    config=config, **scenario_window)
        for planes, arm in itertools.product((72, 24), ("default", "brick_3isl")):
            add("t4", f"s5_{planes}planes", 5, policy, seed, scale=LARGE, arm=arm, planes=planes,
                config={"control": {"enabled": False}})
    s7_load_basis = None
    if not is_health:
        capacity = capacity_mbps["s7_tier1_66"]
        load = s7_absolute_mbps if s7_absolute_mbps is not None else capacity
        if load is None:
            omitted_strata.append("s7_tier1_66")
        else:
            s7_load_basis = "absolute_mbps" if s7_absolute_mbps is not None else "fixed_mix_rho1"
            policies = ("shortest_delay", "composite_spf", "elb", "dbpr", "brace")
            treatments = (
                ("packet", {"granularity": "packet"}),
                ("flowlet_classic", {"granularity": "flowlet"}),
                ("flowlet_cong_break", {"granularity": "flowlet",
                                       "flowlet_congestion_break_ratio": 0.75,
                                       "flowlet_break_cooldown_s": 0.050}),
                ("flowlet_max_age", {"granularity": "flowlet", "flowlet_max_age_s": 0.200}),
                ("flowlet_guarded", {"granularity": "flowlet",
                                    "flowlet_congestion_break_ratio": 0.75,
                                    "flowlet_break_cooldown_s": 0.050,
                                    "flowlet_max_age_s": 0.200}),
            )
            timing = ((0.0, 1.0), *itertools.product((0.00025, 0.001, 0.003), (1.0, 2.5)))
            for seed, policy, (proc, jitter), (arm, guard) in itertools.product(
                seeds, policies, timing, treatments,
            ):
                add("t5", f"{arm}_{proc:g}s_jitter{jitter:g}", 7, policy, seed, load_mbps=load,
                    reference=("s7_tier1_66", 1.0) if s7_absolute_mbps is None else None,
                    config={
                        **guard, "packet_pool_capacity": 1_500_000,
                        "routing_params": {"attempt_isl_admission": False},
                        "control": {"enabled": True, "interval_s": 0.005, "vis_k": 2},
                        "proc_delay_s": proc, "proc_jitter_max_scale": jitter,
                    })
    metadata = {
        "snapshot_capacity_mbps": capacity_mbps,
        "omitted_strata_without_fixed_mix_capacity": omitted_strata,
        "s7_load_basis": s7_load_basis,
        "seed_unit": "traffic_seed", "target_control_hops": 2,
    }
    if calibration is not None:
        metadata["fixed_mix_calibration"] = calibration
    if not is_health:
        metadata["delivery_comparisons"] = {
            f"s3_{arm}": {
                "scenario": SCENARIOS[3], "scale": SMALL, "arm": arm,
                "cohorts": [f"t4__s3__{policy}" for policy in case_policies],
                "minimum_effect_pp": s3_minimum_effect_pp,
            }
            for arm in ("isl_only", "gsl_coupled")
        }
    return _plan(commit, f"v21-{tier}-analytic", jobs, metadata)


def training_plan(commit, tier, capacity_mbps, cost_limit, *, calibration=None):
    is_health = tier == "health"
    sources = tuple(row for row in TRAINERS if row[0] == "primal_cvar" or row[:4] ==
                    ("ddqn_gat", "learned", "gat", 2)) if is_health else TRAINERS
    train_seeds = {"health": [101], "fast": [11, 22], "paper": [11, 22, 33]}[tier]
    episodes = {"health": 8, "fast": 20, "paper": 30}[tier]
    rho = 1.15 if is_health else 1.0
    load_mbps = rho * capacity_mbps[SMALL]
    jobs = []
    for (cohort, routing, observation, layers, vis_k), seed in itertools.product(sources, train_seeds):
        if cohort == "ddqn_gat":
            cohort = f"ddqn_gat_l{layers}"
        learning = {
            "mode": "train", "model": {"observation": observation, "gat_layers": layers},
            "batch_size": 128, "train_every": 16,
        }
        if routing == "primal_cvar":
            learning["model"]["policy_mode"] = "stochastic_logits"
            learning["primal"] = {"cost_limit": cost_limit}
        jobs.append({
            "kind": "train", "cohort": cohort, "scenario": SCENARIOS[1], "scale": SMALL,
            "seed": seed, "device": "cuda", "overrides": {
                "duration_s": 12.0, "warmup_s": 2.0, "load_mbps": load_mbps,
                "corridor_pairs": [["new-york", "london"]], "control_vis_k": vis_k,
                "flows_per_corridor": 96, "packets_per_flowlet": 6,
            },
            "config_overrides": {"routing": routing, "granularity": "flowlet", "learning": learning},
        })
    metadata = {"cost_limit": cost_limit}
    if calibration is not None:
        metadata["fixed_mix_calibration"] = calibration
        for job in jobs:
            _bind_fixed_mix_load(job, calibration, SMALL, rho)
    return {
        **_plan(commit, f"v21-{tier}-training", jobs, metadata),
        "train_seeds": train_seeds,
        "validation_seeds": [201] if is_health else [201, 202],
        "eval_seeds": [301] if is_health else list(range(301, 306 if tier == "paper" else 304)),
        "training": {
            "max_episodes": episodes, "min_episodes": 8, "patience": 5, "validation_every": 2,
            "min_delta": 0.005, "stopping_metric": "steady_delivery_rate", "stopping_direction": "higher",
        },
        "ood": {"scenario": SCENARIOS[6], "arm": "regional_damage", "overrides": {
            "duration_s": 12.0 if is_health else 60.0 if tier == "paper" else 30.0,
            "warmup_s": 2.0 if is_health else 10.0 if tier == "paper" else 5.0,
        }},
    }


def health_analytic(plan, receipts):
    """Check every observed analytical doctor receipt and retain incomplete jobs."""

    by_cohort = {}
    terminal = {}
    expected = {
        (job.scale, job.cohort, job.arm, job.seed): job.as_mapping()
        for job in parse_plan(plan).jobs
    }
    for receipt in receipts:
        _verify_seal(receipt)
        status = receipt["status"]
        identity = receipt["identity"] if status == "success" else receipt["recipe_identity"]
        if identity["source_commit"] != plan["source_commit"]:
            raise ValueError("health receipt source commit differs from the plan")
        job = identity["job"]
        key = job["scale"], job["cohort"], job["arm"], job["seed"]
        if expected.get(key) != job or key in terminal:
            raise ValueError(f"unexpected or duplicate health receipt for {key}")
        terminal[key] = status
        if status != "success":
            continue
        if receipt["integrity"]["all_runs_conserved"] is not True:
            raise ValueError("health receipt violates packet or bit conservation")
        if receipt["job_id"] != _job_id(identity):
            raise ValueError("health receipt job identity differs from the plan")
        by_cohort[key] = receipt

    def require_same_inputs(rows):
        groups = {}
        for cohort, _, receipt in rows:
            identity = receipt["identity"]
            key = cohort.rsplit("__", 1)[0], identity["job"]["seed"]
            digest = identity["input_sha256"]
            if groups.setdefault(key, digest) != digest:
                raise ValueError(f"unpaired input hash for {key}")

    def rows(table, scale, *, filter_label=None):
        return [(cohort, arm, receipt) for (s, cohort, arm, _), receipt in by_cohort.items()
                if s == scale and cohort.startswith(f"{table}__")
                and (filter_label is None or filter_label in cohort)]

    def done(pass_condition, complete):
        if not complete:
            return "incomplete"
        return "pass" if pass_condition else "fail"

    large = rows("t1", LARGE, filter_label="rho0.40")
    require_same_inputs(large)
    long_range = {
        cohort.split("__")[-1]: {
            "delivery": receipt["summary"]["steady_delivery_rate"],
            "wall_s": receipt["wall_s"],
            "control_transmissions": receipt["summary"]["control"]["transmissions"],
        }
        for cohort, _, receipt in large
    }
    status_1 = done(
        all(
            row["delivery"] > 0.95 and row["wall_s"] <= 45.0
            and row["control_transmissions"] > 0
            for row in long_range.values()
        ),
        set(long_range) == set(CORE[:-1]),
    )

    small = rows("t1", SMALL)
    require_same_inputs(small)
    phase = {}
    for cohort, _, receipt in small:
        _, ratio, policy = cohort.split("__")
        raw = receipt["summary"]
        phase.setdefault(ratio, {})[policy] = {
            metric: raw[metric] for metric in (
                "steady_delivery_rate", "goodput_bps", "p99_delay_s", "max_isl_utilization",
            )
        }
    correct_phase_count = all(len(phase.get(ratio, {})) == len(CORE) for ratio in
                              ("rho0.40", "rho0.85", "rho1.15", "rho1.50"))
    status_2 = "incomplete"
    if correct_phase_count:
        expected = {"shortest_delay", "elb", "dbpr", "brace", "skylink_mab"}
        transition = False
        for ratio in ("rho0.85", "rho1.15"):
            values = [phase[ratio][name] for name in expected]
            rounded = {tuple(round(value, 6) for value in item.values()) for item in values}
            transition |= len(rounded) == len(expected) and any(
                item["max_isl_utilization"] >= 0.80 for item in values)
        status_2 = done(transition and all(item["steady_delivery_rate"] > 0.95
                                          for item in phase["rho0.40"].values()), True)

    aqm_rows = rows("t2", SMALL)
    require_same_inputs(aqm_rows)
    aqm = {arm: r["summary"] for _, arm, r in aqm_rows}
    status_3 = "incomplete"
    if set(aqm) == {"default", "head_drop_ecn_1x"}:
        tail, head = (aqm[arm] for arm in ("default", "head_drop_ecn_1x"))
        # Fate order is frozen by leo_core::Fate (delivered, isl_queue_full, …).
        status_3 = done(tail["ledger"]["packets"][1] > 0 and head["isl_head_drop_evictions"] > 0
                        and head["ecn_marked_rate"] > 0
                        and all(math.isfinite(summary[key]) for summary in (tail, head)
                                for key in ("elephant_delivery_rate", "mice_delivery_rate",
                                            "elephant_mean_fct_s", "mice_mean_fct_s",
                                            "elephant_p99_delay_s", "mice_p99_delay_s"))
                        and all(not math.isnan(summary["filtered_delay_s"])
                                for summary in (tail, head)), True)

    surge_rows = rows("t4", SMALL, filter_label="__s3__")
    require_same_inputs(surge_rows)
    surge = {arm: r["summary"] for _, arm, r in surge_rows}
    bottleneck_attribution = {
        arm: assess_s3_bottleneck(summary, arm) for arm, summary in surge.items()
    }
    status_4 = "incomplete"
    if set(surge) == {"isl_only", "gsl_coupled"}:
        isl, gw = (surge[arm] for arm in ("isl_only", "gsl_coupled"))
        status_4 = done(all(row["status"] == "pass" for row in bottleneck_attribution.values())
                        and gw["p99_delay_s"] > isl["p99_delay_s"], True)

    topology = {}
    for cohort, arm, receipt in rows("t4", LARGE, filter_label="__s5_"):
        topology.setdefault(cohort.split("__")[1], {})[arm] = receipt["summary"]
    status_5 = "incomplete"
    if all(set(topology.get(f"s5_{planes}planes", {})) == {"default", "brick_3isl"}
           for planes in (24, 72)):
        metrics = ("mean_hops", "mean_delay_s")
        increases = {}
        for key, pair in topology.items():
            increases[key] = [pair["brick_3isl"][m] / pair["default"][m] - 1.0
                              if pair["default"][m] > 0.0 else math.nan for m in metrics]
        status_5 = done(all(large_delta > small_delta and large_delta > 0
                             for large_delta, small_delta in zip(increases["s5_72planes"],
                                                                 increases["s5_24planes"], strict=True))
                        and all(arm["access_handover_count"] > 0 for pair in topology.values()
                                for arm in pair.values()), True)
    return {"status": {"G1": status_1, "G2": status_2, "G3": status_3, "G4": status_4, "G5": status_5},
            "observed": len(by_cohort), "expected": len(expected),
            "s3_bottleneck_attribution": bottleneck_attribution,
            "missing_jobs": [expected[key] for key in expected if key not in terminal],
            "unsuccessful_jobs": [
                {"job": expected[key], "status": terminal[key]}
                for key in terminal if terminal[key] != "success"
            ],
            "long_range": long_range, "phase": phase,
            "aqm": aqm, "surge": surge, "topology": topology}


def run_g7_frozen(
    training_dir: Path,
    *,
    training_plan_path: Path,
    evaluation_commit: str,
    eval_seed: int = 301,
    source_manifest: Path | None = None,
    build_receipt: Path | None = None,
) -> dict[str, Any]:
    """Evaluate every training job on a paired trace and a verified best checkpoint."""
    from leo_fast import runner, scenarios
    from leo_fast.experiment_runner import (
        _arrival_count_and_bits, _assert_module_origin, _assert_runtime_origins,
        _bundle_material, _checkpoint_record_path, _deep_merge, _git_provenance,
        _input_sha256, _materialize_bundle, _parse_json_bytes, _recipe_id,
        _recipe_payload, _recipe_provenance_identity,
        _run_frozen_policy, _seal_receipt, _sha256_bytes, _sha256_value,
        _source_manifest_provenance,
    )

    plan = parse_plan(_load_json(training_plan_path))
    if eval_seed not in plan.eval_seeds or any(job.kind != "train" for job in plan.jobs):
        raise ValueError("G7 requires a training-only plan and a declared evaluation seed")
    expected = {_sha256_value(job.as_mapping()): job for job in plan.jobs}
    if not expected or len(expected) != len(plan.jobs):
        raise ValueError("G7 requires a nonempty plan with unique training jobs")

    training_by_job = {}
    checkpoint_dir = training_dir / "checkpoints"
    for receipt_path in sorted((training_dir / "receipts").glob("*.json")):
        receipt_bytes = receipt_path.read_bytes()
        training = _parse_json_bytes(receipt_bytes, str(receipt_path))
        _verify_seal(training)
        if training["status"] != "success" or not training["integrity"]["all_runs_conserved"]:
            raise ValueError(f"training receipt {receipt_path} is not conserved success")
        identity = training["identity"]
        job_key = _sha256_value(identity["job"])
        if job_key not in expected or job_key in training_by_job:
            raise ValueError(f"unexpected or duplicate G7 training job in {receipt_path}")
        job = expected[job_key]
        runner_sha = identity["runner_sha256"]
        training_provenance = identity["source_provenance"]
        recipe = _recipe_payload(plan, job, runner_sha)
        if (
            training["job_id"] != _job_id(identity)
            or identity["source_commit"] != plan.source_commit
            or training_provenance["source_commit"] != plan.source_commit
            or training_provenance["runner_sha256"] != runner_sha
            or identity["execution"] != recipe["execution"]
            or training["recipe_id"] != _recipe_id(
                plan, job, runner_sha, _recipe_provenance_identity(training_provenance)
            )
        ):
            raise ValueError(f"training receipt {receipt_path} does not bind the declared plan")
        checkpoint = _checkpoint_record_path(
            checkpoint_dir, "best", training["checkpoints"]["best"]
        )
        training_by_job[job_key] = (training["job_id"], _sha256_bytes(receipt_bytes), checkpoint)

    missing = expected.keys() - training_by_job.keys()
    if missing:
        raise ValueError(f"G7 training cohort incomplete: {len(missing)} of {len(expected)} jobs missing")

    if source_manifest is not None:
        if build_receipt is not None:
            raise ValueError("source manifest already binds the native build")
        provenance = _source_manifest_provenance(evaluation_commit, source_manifest)
    else:
        provenance = _git_provenance(evaluation_commit, build_receipt=build_receipt)
    _assert_runtime_origins(runner, scenarios, provenance)
    _assert_module_origin(sys.modules[__name__], provenance, "G7 evaluator")
    provenance_hash = _sha256_value(provenance)

    records = []
    by_job = {}
    g7_checks = {}
    for key, spec in expected.items():
        job_id, training_receipt_hash, checkpoint_record = training_by_job[key]
        bundle, base_config = _materialize_bundle(spec, eval_seed, scenarios)
        material = _bundle_material(bundle, base_config)
        input_hash = _input_sha256(material)
        input_counts = _arrival_count_and_bits(material["arrivals"])
        direct_routing = base_config["routing"]
        arms = {}
        for arm, routing, granularity in (
            ("direct", direct_routing, "packet"),
            ("hybrid", "hybrid_table_dql", "packet"),
            ("hybrid_flowlet", "hybrid_table_dql", "flowlet"),
        ):
            cfg = _deep_merge(base_config, {
                "learning": {"mode": "frozen"},
                "routing": routing,
                "granularity": granularity,
                "proc_delay_s": 0.001,
                "routing_params": {
                    "hybrid_residual_prior": routing == "hybrid_table_dql"
                    and direct_routing == "residual_bp",
                },
            })
            evaluation = _run_frozen_policy(
                runner_api=runner, bundle=bundle, config=cfg, material=material,
                input_counts=input_counts, checkpoint_dir=checkpoint_dir,
                checkpoint_role="best", checkpoint_record=checkpoint_record,
            )
            summary = evaluation.summary
            records.append(_seal_receipt({
                "source_commit": provenance["source_commit"],
                "source_provenance_sha256": provenance_hash,
                "training_source_commit": plan.source_commit,
                "training_receipt_sha256": training_receipt_hash,
                "source_job_id": job_id,
                "checkpoint_sha256": evaluation.checkpoint_sha256,
                "config_sha256": _sha256_value(cfg),
                "input_sha256": input_hash,
                "cohort": spec.cohort,
                "scenario": spec.scenario,
                "scale": spec.scale,
                "training_seed": spec.seed,
                "eval_seed": eval_seed,
                "deployment": arm,
                "granularity": granularity,
                "wall_s": evaluation.wall_s,
                "summary": summary,
                "conservation": evaluation.conservation,
            }))
            arms[arm] = {
                name: summary[name]
                for name in (
                    "steady_delivery_rate", "mean_proc_wait_s", "proc_wait_p99_s",
                    "rl_fallback_rate", "rl_actual_inferences", "filtered_delay_s",
                )
            }
            arms[arm]["wall_s"] = evaluation.wall_s

        by_job[job_id] = {"job": spec.as_mapping(), "arms": arms}
        direct, hybrid, flowlet = (arms[name] for name in ("direct", "hybrid", "hybrid_flowlet"))
        g7_checks[job_id] = {
            "hybrid_delivery_gt_85pct": hybrid["steady_delivery_rate"] > 0.85
            and hybrid["steady_delivery_rate"] > direct["steady_delivery_rate"],
            "hybrid_fallback_in_range": 0.0 < hybrid["rl_fallback_rate"] < 0.5,
            "hybrid_flowlet_delivery_gt_85pct": flowlet["steady_delivery_rate"] > 0.85,
            "hybrid_flowlet_fallback_in_range": 0.0 < flowlet["rl_fallback_rate"] < 0.5,
            "flowlet_reduces_proc_wait": flowlet["mean_proc_wait_s"] < hybrid["mean_proc_wait_s"],
            "flowlet_reduces_actual_inferences":
                flowlet["rl_actual_inferences"] < hybrid["rl_actual_inferences"],
        }

    passed = all(all(checks.values()) for checks in g7_checks.values())
    return {
        "status": "pass" if passed else "fail",
        "scope": "frozen_deployment_only",
        "eval_seed": eval_seed,
        "source_provenance": provenance,
        "training_plan_sha256": _sha256_value(plan.as_mapping()),
        "checks": g7_checks,
        "summary": by_job,
        "receipts": records,
    }


def _capacity_scopes(s1_scales=S1_BASE_SCALES):
    from leo_fast.scenarios import (
        _DEFAULT_LONG_HAUL, _DEFAULT_SYMMETRIC_PAIRS,
        _DEFAULT_TRANSATLANTIC, _DEFAULT_TRANSPACIFIC,
    )

    corridor = (("new-york", "london"),)
    utc_pairs = _DEFAULT_TRANSATLANTIC + _DEFAULT_TRANSPACIFIC
    return (
        *((scale, scale, SCENARIOS[1], corridor, 14.0) for scale in s1_scales),
        ("s4_tier1_66", SMALL, SCENARIOS[4], _DEFAULT_SYMMETRIC_PAIRS, 0.0),
        ("s7_tier1_66", SMALL, SCENARIOS[7], _DEFAULT_LONG_HAUL, 0.0),
        *((f"utc{hour:02}_tier1_66", SMALL, SCENARIOS[1], utc_pairs, float(hour))
          for hour in (2, 8, 14, 20)),
    )


def _load_fixed_mix_capacity(path, commit, *, s1_scales=S1_BASE_SCALES):
    contents = path.read_bytes()
    artifact = json.loads(contents)
    if (not isinstance(artifact, dict) or artifact.get("source_commit") != commit
            or artifact.get("demand_mode") != "fixed_mix"):
        raise ValueError("capacity artifact must use the plan source commit and fixed_mix calibration")
    details = artifact["snapshot_evidence"]
    capacities = {}
    references = {}
    for label, scale, scenario, pairs, hour in _capacity_scopes(s1_scales):
        capacity = artifact[label]
        evidence = details[label]
        expected = {
            "name": scenario, "scale": scale, "pairs": [list(pair) for pair in pairs],
            "snapshot_epoch_s": 0.0, "demand_utc_start_hour": hour,
            "demand_bin_midpoint_s": 0.5,
        }
        graph = evidence["graph"]
        if any(graph.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{label} snapshot scope does not match the matrix")
        capacities[label] = capacity
        if capacity is None and label not in s1_scales and evidence["status"] == "infeasible":
            continue
        if type(capacity) not in (int, float) or not math.isfinite(capacity) or capacity <= 0.0:
            raise ValueError(f"{label} capacity must be positive and finite")
        solution = evidence.get("solution", {})
        if (evidence["status"] != "optimal" or solution.get("calibrated_load_mbps") != capacity
                or solution.get("target_link_utilization") != 1.0
                or solution.get("objective") != "min_mlu"
                or solution.get("candidate_path_limit") != 10
                or solution.get("metadata", {}).get("demand_mode") != "fixed_mix"):
            raise ValueError(f"{label} capacity does not match its fixed-mix solver record")
        stimulus = {field: graph[field] for field in ("isl_mbps", "access_mbps")}
        if scenario == SCENARIOS[1]:
            stimulus.update(corridor_pairs=expected["pairs"], utc_start_hour=hour,
                            gravity_alpha=1.0, use_tide=True)
        references[label] = {
            "scenario": scenario, "scale": scale, "capacity_mbps": capacity,
            "scenario_overrides": stimulus, "snapshot_epoch_s": graph["snapshot_epoch_s"],
            "candidate_path_limit": solution["candidate_path_limit"],
            "max_utilization_link_kind_counts": solution["metadata"].get(
                "max_utilization_link_kind_counts"
            ),
        }
    return capacities, {
        "source_commit": commit, "artifact_sha256": hashlib.sha256(contents).hexdigest(),
        "basis": "fixed_mix_snapshot_bounded_paths_including_shared_access",
        "references": references,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("health", "fast", "paper"))
    parser.add_argument("kind", choices=("calibrate", "analytic", "training", "g7-frozen"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--capacity", type=Path, help="verified MCF capacities in Mbps by scale")
    parser.add_argument("--s7-load-mbps", type=float, help="explicit absolute S7 offered load")
    parser.add_argument("--s1-scales", nargs="+", choices=S1_AVAILABLE_SCALES,
                        help="constellation scales for S1 capacity snapshots and fast/paper analytic sweeps")
    parser.add_argument("--s3-minimum-effect-pp", type=float,
                        help="predeclared S3 cutoff delivery separation in percentage points")
    parser.add_argument("--cost-limit", type=float, help="calibrated PRIMAL-CVaR cost limit")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, help="assess analytical health receipts instead of emitting a plan")
    parser.add_argument("--training-plan", type=Path, help="exact training plan for G7")
    parser.add_argument("--eval-seed", type=int, default=301, help="declared G7 evaluation seed")
    provenance = parser.add_mutually_exclusive_group()
    provenance.add_argument("--source-manifest", type=Path, help="G7 evaluation source manifest")
    provenance.add_argument("--build-receipt", type=Path, help="G7 native build receipt in Git mode")
    args = parser.parse_args()
    if args.s1_scales is not None and (
        args.kind not in ("calibrate", "analytic")
        or (args.kind == "analytic" and args.tier == "health")
        or len(args.s1_scales) != len(set(args.s1_scales))
    ):
        parser.error("--s1-scales requires unique scales and a calibration or fast/paper analytic plan")
    s1_scales = tuple(args.s1_scales) if args.s1_scales else S1_BASE_SCALES
    if args.s3_minimum_effect_pp is not None and (
        args.kind != "analytic" or args.tier == "health"
        or not 0.0 < args.s3_minimum_effect_pp <= 100.0
    ):
        parser.error("--s3-minimum-effect-pp requires a value in (0,100] and a fast/paper analytic plan")
    if args.s7_load_mbps is not None and (
        args.kind != "analytic" or args.tier == "health"
        or not math.isfinite(args.s7_load_mbps) or args.s7_load_mbps <= 0.0
    ):
        parser.error("--s7-load-mbps requires a positive absolute load and a fast/paper analytic plan")
    if args.kind == "g7-frozen":
        if args.receipts is None or args.training_plan is None:
            parser.error("g7-frozen requires --receipts and --training-plan")
        result = _encode_nonfinite(run_g7_frozen(
            args.receipts, training_plan_path=args.training_plan,
            evaluation_commit=args.commit, eval_seed=args.eval_seed,
            source_manifest=args.source_manifest, build_receipt=args.build_receipt,
        ))
        with args.out.open("x") as output:
            json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
        if result["status"] != "pass":
            raise SystemExit(1)
        return
    if args.kind == "calibrate":
        from leo_fast.mcf_lp import McfInfeasibleError
        from leo_fast.scenarios import build_capacity_snapshot

        calibrations = {}
        details = {}
        for label, scale, scenario, pairs, utc_hour in _capacity_scopes(s1_scales):
            snapshot = build_capacity_snapshot(
                scenario, scale, seed=101, pairs=pairs, utc_start_hour=utc_hour
            )
            try:
                record = snapshot.calibrate(target_link_utilization=1.0, k=10)
            except McfInfeasibleError as error:
                calibrations[label] = None
                details[label] = {"graph": snapshot.metadata, "status": "infeasible", "reason": str(error)}
            else:
                calibrations[label] = record.calibrated_load_mbps
                details[label] = {"graph": snapshot.metadata, "status": "optimal", "solution": asdict(record)}
        with args.out.open("x") as output:
            json.dump({**calibrations, "source_commit": args.commit, "demand_mode": "fixed_mix",
                       "snapshot_evidence": details}, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
        return
    if args.capacity is None:
        parser.error("--capacity is required for an experiment plan")
    try:
        capacities, calibration = _load_fixed_mix_capacity(args.capacity, args.commit, s1_scales=s1_scales)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        parser.error(f"invalid capacity artifact: {error}")
    if args.kind == "training":
        if args.cost_limit is None or not math.isfinite(args.cost_limit) or args.cost_limit <= 0:
            parser.error("training requires a measured positive --cost-limit")
        plan = training_plan(args.commit, args.tier, capacities, args.cost_limit, calibration=calibration)
    else:
        plan = analytic_plan(
            args.commit, args.tier, capacities, s7_absolute_mbps=args.s7_load_mbps,
            calibration=calibration, s3_minimum_effect_pp=args.s3_minimum_effect_pp, s1_scales=s1_scales,
        )
    parse_plan(plan)
    if args.receipts is not None:
        if (args.tier, args.kind) != ("health", "analytic"):
            parser.error("--receipts requires the analytical health plan")
        receipt_paths = sorted((args.receipts / "receipts").glob("*.json"))
        plan = _encode_nonfinite(health_analytic(plan, map(_load_json, receipt_paths)))
    with args.out.open("x") as output:
        json.dump(plan, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
