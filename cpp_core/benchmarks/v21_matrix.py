"""Generate explicit V2.1 plans for the existing resumable experiment runner."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import itertools
import json
import math
from pathlib import Path

from leo_fast.experiment_runner import (
    PLAN_SCHEMA, _encode_nonfinite, _job_id, _load_json, _verify_seal, parse_plan,
)

SMALL = "tier1_66"
LARGE = "tier2_1584"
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
    ("ddqn_gat", "learned", "gat", 2, 3),
    ("ddqn_gat", "learned", "gat", 3, 3),
    ("residual_bp", "residual_bp", "flat_mean", 1, 2),
    ("primal_cvar", "primal_cvar", "gat", 2, 3),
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


def analytic_plan(commit, tier, capacity_mbps):
    is_health = tier == "health"
    duration, warmup = (60.0, 10.0) if tier == "paper" else (30.0, 5.0)
    seeds = {"health": (101,), "fast": (101, 102, 103), "paper": tuple(range(101, 106))}[tier]
    window = {"duration_s": duration, "warmup_s": warmup}
    jobs = []

    def add(table, label, scenario, policy, seed, *, scale=SMALL, arm="default",
            config=None, **overrides):
        jobs.append(analytic_job(table, label, scenario, policy, seed, scale=scale, arm=arm,
                                 overrides={**window, **overrides}, config=config))

    for scale, seed in itertools.product((SMALL, LARGE), seeds):
        if scale == SMALL:
            policies = CORE if is_health else ONLINE
            ratios = (0.40, 0.85, 1.15, 1.50)
        else:
            policies = CORE[:-1] if is_health else CORE
            ratios = (0.40,) if is_health else (0.40, 0.85, 1.15)
        for policy, rho in itertools.product(policies, ratios):
            add("t1", f"rho{rho:.2f}", 1, policy, seed, scale=scale,
                load_mbps=rho * capacity_mbps[scale], utc_start_hour=14.0,
                corridor_pairs=[["new-york", "london"]], control_vis_k=2,
                flows_per_pair=64,
                config={"control": {"enabled": True, "interval_s": 0.125}}
                if scale == LARGE else None)
    if not is_health:
        for seed, policy, hour in itertools.product(seeds, ONLINE, (2, 8, 14, 20)):
            add("t1", f"rho1.15_utc{hour:02}", 1, policy, seed, utc_start_hour=float(hour),
                load_mbps=1.15 * capacity_mbps["utc_tier1_66"])
    aqm_arms = ("default", "head_drop_ecn_1x") if is_health else (
        "drop_tail_0p5x", "default", "drop_tail_2x",
        "head_drop_ecn_0p5x", "head_drop_ecn_1x", "head_drop_ecn_2x",
    )
    for seed, policy, arm in itertools.product(seeds, CORE[:1] if is_health else CORE, aqm_arms):
        add("t2", "aqm", 2, policy, seed, arm=arm)
    if not is_health:
        load_s4 = 1.10 * capacity_mbps["s4_tier1_66"]
        for seed, policy, period in itertools.product(seeds, ("composite_spf", "elb", "dbpr", "brace"),
                                                     (0.002, 0.010, 0.050, 0.250)):
            add("t3", f"periodic{period:g}", 4, policy, seed, load_mbps=load_s4,
                config={"packet_pool_capacity": 1_500_000,
                        "control": {"trigger": "periodic", "interval_s": period}})
        for seed, policy in itertools.product(seeds, ("composite_spf", "elb", "dbpr", "brace")):
            add("t3", "voi", 4, policy, seed, load_mbps=load_s4,
                config={"packet_pool_capacity": 1_500_000,
                        "control": {"trigger": "threshold_voi", "min_trigger_interval_s": 0.002}})
        for seed in seeds:
            add("t3", "elb5ms", 4, "elb", seed, load_mbps=load_s4,
                config={"packet_pool_capacity": 1_500_000,
                        "control": {"trigger": "periodic", "interval_s": 0.005}})
    case_policies = CORE[:1] if is_health else CORE
    for seed, policy in itertools.product(seeds, case_policies):
        for scenario, arms in (
            (3, ("isl_only", "gsl_coupled")), (6, ("regional_damage",)),
            (9, ("default",)), (10, ("sun_rain_correlated", "lfa_flood")),
        ):
            scenario_window = (
                {"duration_s": 60.0, "warmup_s": 10.0}
                if scenario in (9, 10) else {}
            )
            for arm in arms:
                config = None
                add("t4", f"s{scenario}", scenario, policy, seed, arm=arm,
                    config=config, **scenario_window)
        for planes, arm in itertools.product((72, 24), ("default", "brick_3isl")):
            add("t4", f"s5_{planes}planes", 5, policy, seed, scale=LARGE, arm=arm, planes=planes,
                config={"control": {"enabled": False}})
    if not is_health:
        for seed, proc, granularity, jitter in itertools.product(
            seeds, (0.0, 0.00025, 0.001, 0.003), ("packet", "flowlet"), (1.0, 2.5),
        ):
            add("t5", f"{granularity}_{proc:g}s_jitter{jitter:g}", 7, "elb", seed,
                load_mbps=capacity_mbps["s7_tier1_66"],
                config={"packet_pool_capacity": 1_500_000,
                        "granularity": granularity, "proc_delay_s": proc,
                        "proc_jitter_max_scale": jitter})
    return _plan(commit, f"v21-{tier}-analytic", jobs, {
        "snapshot_capacity_mbps": capacity_mbps,
        "seed_unit": "traffic_seed", "target_control_hops": 2,
    })


def training_plan(commit, tier, capacity_mbps, cost_limit):
    is_health = tier == "health"
    sources = tuple(row for row in TRAINERS if row[0] == "primal_cvar" or row[:4] ==
                    ("ddqn_gat", "learned", "gat", 2)) if is_health else TRAINERS
    train_seeds = {"health": [101], "fast": [11, 22], "paper": [11, 22, 33]}[tier]
    episodes = {"health": 8, "fast": 20, "paper": 30}[tier]
    load_mbps = (1.15 if is_health else 1.0) * capacity_mbps[SMALL]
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
    return {
        **_plan(commit, f"v21-{tier}-training", jobs, {"cost_limit": cost_limit}),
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
    expected = [job.as_mapping() for job in parse_plan(plan).jobs]
    for receipt in receipts:
        _verify_seal(receipt)
        if receipt["status"] != "success":
            continue
        identity = receipt["identity"]
        if identity["source_commit"] != plan["source_commit"]:
            raise ValueError("health receipt source commit differs from the plan")
        if receipt["integrity"]["all_runs_conserved"] is not True:
            raise ValueError("health receipt violates packet or bit conservation")
        job = identity["job"]
        if job not in expected or receipt["job_id"] != _job_id(identity):
            raise ValueError("health receipt job identity differs from the plan")
        key = job["scale"], job["cohort"], job["arm"], job["seed"]
        if key in by_cohort:
            raise ValueError(f"duplicate health receipt for {key}")
        by_cohort[key] = receipt

    def rows(table, scale, *, filter_label=None):
        return [(cohort, arm, receipt) for (s, cohort, arm, _), receipt in by_cohort.items()
                if s == scale and cohort.startswith(f"{table}__")
                and (filter_label is None or filter_label in cohort)]

    def done(pass_condition, complete):
        if not complete:
            return "incomplete"
        return "pass" if pass_condition else "fail"

    large = rows("t1", LARGE, filter_label="rho0.40")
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
            row["delivery"] > 0.95 and row["wall_s"] <= 75.0
            and row["control_transmissions"] > 0
            for row in long_range.values()
        ),
        set(long_range) == set(CORE[:-1]),
    )

    small = rows("t1", SMALL)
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

    aqm = {arm: r["summary"] for _, arm, r in rows("t2", SMALL)}
    status_3 = "incomplete"
    if set(aqm) == {"default", "head_drop_ecn_1x"}:
        tail, head = (aqm[arm] for arm in ("default", "head_drop_ecn_1x"))
        # Fate order is frozen by leo_core::Fate (delivered, isl_queue_full, …).
        status_3 = done(tail["ledger"]["packets"][1] > 0 and head["isl_head_drop_evictions"] > 0
                        and head["ecn_marked_rate"] > 0
                        and any(math.isfinite(tail[key]) and math.isfinite(head[key])
                                and not math.isclose(tail[key], head[key], abs_tol=1e-6)
                                for key in ("mice_mean_fct_s", "mice_p99_delay_s", "filtered_delay_s")), True)

    surge = {arm: r["summary"] for _, arm, r in rows("t4", SMALL, filter_label="__s3__")}
    status_4 = "incomplete"
    if set(surge) == {"isl_only", "gsl_coupled"}:
        isl, gw = (surge[arm] for arm in ("isl_only", "gsl_coupled"))
        gateway_first = math.isnan(gw["first_isl_queue_drop_s"]) or (
            gw["first_shared_gateway_drop_s"] < gw["first_isl_queue_drop_s"])
        status_4 = done(isl["ledger"]["packets"][1] > 0 and gw["shared_gateway_queue_full"] > 0
                        and gateway_first and gw["p99_delay_s"] > isl["p99_delay_s"], True)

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
            "observed": len(by_cohort), "long_range": long_range, "phase": phase,
            "aqm": aqm, "surge": surge, "topology": topology}


def run_g7_frozen(training_dir: Path, *, eval_seed: int = 301) -> dict[str, Any]:
    """Run G7 frozen comparison (direct, hybrid packet, hybrid flowlet) on best checkpoints."""
    from hashlib import sha256
    import time

    from leo_fast.experiment_runner import (
        _conservation_record, _deep_merge, _seal_receipt, _sha256_value, _zero_update_check,
    )
    from leo_fast.runner import run_policy
    from leo_fast.scenarios import build_scenario

    receipts = sorted((training_dir / "receipts").glob("*.json"))
    if not receipts:
        raise ValueError(f"no training receipts found under {training_dir}")
    records = []
    by_cohort: dict[str, dict[str, Any]] = {}
    for receipt_path in receipts:
        training = _load_json(receipt_path)
        _verify_seal(training)
        if training["status"] != "success" or not training["integrity"]["all_runs_conserved"]:
            raise ValueError(f"training receipt {receipt_path} is not conserved success")
        job = training["identity"]["job"]
        checkpoint_record = training["checkpoints"]["best"]
        checkpoint = training_dir / "checkpoints" / checkpoint_record["path"]
        expected = checkpoint_record["sha256"]
        bundle = build_scenario(job["scenario"], job["scale"], seed=eval_seed, **job["overrides"])
        trace = [row.as_mapping() for row in bundle.arrivals]
        input_bits = sum(row["bits"] for row in trace)
        cohort_rows = {}
        for arm, routing, granularity in (
            ("direct", job["config_overrides"]["routing"], "packet"),
            ("hybrid", "hybrid_table_dql", "packet"),
            ("hybrid_flowlet", "hybrid_table_dql", "flowlet"),
        ):
            cfg = _deep_merge(bundle.config, job["config_overrides"])
            cfg["learning"]["mode"] = "frozen"
            cfg["routing"] = routing
            cfg["granularity"] = granularity
            cfg["proc_delay_s"] = 0.001
            if sha256(checkpoint.read_bytes()).hexdigest() != expected:
                raise ValueError(f"checkpoint hash mismatch before eval: {checkpoint}")
            before = time.perf_counter()
            summary = run_policy(cfg, bundle.cells, trace, checkpoint=checkpoint)
            elapsed = time.perf_counter() - before
            if sha256(checkpoint.read_bytes()).hexdigest() != expected:
                raise ValueError(f"checkpoint hash mutated during frozen eval: {checkpoint}")
            _zero_update_check(summary)
            conservation = _conservation_record(
                summary, input_packet_count=len(trace), input_bit_sum=input_bits
            )
            record = _seal_receipt({
                "source_commit": training["identity"]["source_commit"],
                "training_receipt_sha256": sha256(receipt_path.read_bytes()).hexdigest(),
                "source_job_id": training["job_id"],
                "checkpoint_sha256": expected,
                "config_sha256": _sha256_value(cfg),
                "input_sha256": bundle.trace_digest(),
                "cohort": job["cohort"],
                "training_seed": job["seed"],
                "eval_seed": eval_seed,
                "deployment": arm,
                "granularity": granularity,
                "wall_s": elapsed,
                "summary": summary,
                "conservation": conservation,
            })
            records.append(record)
            cohort_rows[arm] = {
                "steady_delivery_rate": summary["steady_delivery_rate"],
                "mean_proc_wait_s": summary["mean_proc_wait_s"],
                "proc_wait_p99_s": summary["proc_wait_p99_s"],
                "rl_fallback_rate": summary["rl_fallback_rate"],
                "filtered_delay_s": summary["filtered_delay_s"],
                "wall_s": elapsed,
            }
        by_cohort[job["cohort"]] = cohort_rows
    g7_checks = {}
    for cohort, arms in by_cohort.items():
        d, h, hf = arms["direct"], arms["hybrid"], arms["hybrid_flowlet"]
        g7_checks[cohort] = {
            "hybrid_delivery_gt_85pct": h["steady_delivery_rate"] > 0.85
            and h["steady_delivery_rate"] > d["steady_delivery_rate"],
            "hybrid_fallback_in_range": 0.0 < h["rl_fallback_rate"] < 0.5,
            "hybrid_flowlet_fallback_in_range": 0.0 < hf["rl_fallback_rate"] < 0.5,
            "flowlet_reduces_proc_wait": hf["mean_proc_wait_s"] < h["mean_proc_wait_s"],
        }
    passed = all(all(checks.values()) for checks in g7_checks.values())
    return {
        "status": "pass" if passed else "fail",
        "eval_seed": eval_seed,
        "checks": g7_checks,
        "summary": by_cohort,
        "receipts": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("health", "fast", "paper"))
    parser.add_argument("kind", choices=("calibrate", "analytic", "training", "g7-frozen"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--capacity", type=Path, help="verified MCF capacities in Mbps by scale")
    parser.add_argument("--cost-limit", type=float, help="calibrated PRIMAL-CVaR cost limit")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, help="assess analytical health receipts instead of emitting a plan")
    args = parser.parse_args()
    if args.kind == "g7-frozen":
        if args.receipts is None:
            parser.error("g7-frozen requires --receipts pointing to training output dir")
        result = _encode_nonfinite(run_g7_frozen(args.receipts))
        with args.out.open("x") as output:
            json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
        return
    if args.kind == "calibrate":
        from leo_fast.scenarios import (
            _DEFAULT_TRANSATLANTIC, _DEFAULT_TRANSPACIFIC, build_capacity_snapshot,
        )

        calibrations = {}
        details = {}
        for label, scale, scenario, pairs in (
            (SMALL, SMALL, SCENARIOS[1], [["new-york", "london"]]),
            (LARGE, LARGE, SCENARIOS[1], [["new-york", "london"]]),
            ("utc_tier1_66", SMALL, SCENARIOS[1], _DEFAULT_TRANSATLANTIC + _DEFAULT_TRANSPACIFIC),
            ("s4_tier1_66", SMALL, SCENARIOS[4], None),
            ("s7_tier1_66", SMALL, SCENARIOS[7], None),
        ):
            snapshot = build_capacity_snapshot(scenario, scale, seed=101, pairs=pairs)
            record = snapshot.calibrate(target_link_utilization=1.0, k=10)
            calibrations[label] = record.calibrated_load_mbps
            details[label] = {"graph": snapshot.metadata, "solution": asdict(record)}
        with args.out.open("x") as output:
            json.dump({**calibrations, "source_commit": args.commit, "snapshot_evidence": details},
                      output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
        return
    if args.capacity is None:
        parser.error("--capacity is required for an experiment plan")
    capacities = json.loads(args.capacity.read_text())
    if capacities.pop("source_commit") != args.commit:
        parser.error("capacity artifact must use the plan source commit")
    capacities.pop("snapshot_evidence")
    for scale in (SMALL, LARGE, "utc_tier1_66", "s4_tier1_66", "s7_tier1_66"):
        if not math.isfinite(capacities[scale]) or capacities[scale] <= 0.0:
            parser.error(f"{scale} capacity must be positive and finite")
    if args.kind == "training":
        if args.cost_limit is None or not math.isfinite(args.cost_limit) or args.cost_limit <= 0:
            parser.error("training requires a measured positive --cost-limit")
        plan = training_plan(args.commit, args.tier, capacities, args.cost_limit)
    else:
        plan = analytic_plan(args.commit, args.tier, capacities)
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
