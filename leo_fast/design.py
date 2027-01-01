"""Compile a fixed plan template and explicit factors into paired CPU tasks."""
from __future__ import annotations

import argparse
import random
from typing import Any
from .scenarios import TOP_50_CITIES
from copy import deepcopy
from inspect import signature, Parameter
from itertools import product
import json
import math
from pathlib import Path
import tempfile

from . import experiment_runner as runner
from . import scenarios
from .config import ConfigError, validate_config


class DesignError(ValueError):
    """Raised when a plan violates a preflight safety contract."""


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field {key}")
        result[key] = value
    return result


def _read(path):
    value = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=_object)
    json.dumps(value, allow_nan=False)
    return value


def _location(job, path):
    parts = path.split(".")
    if parts[0] not in {"overrides", "config_overrides"} or len(parts) < 2:
        raise ValueError(f"factor must target an explicit job parameter: {path}")
    parent = job
    for position, key in enumerate(parts):
        if not isinstance(parent, dict) or key not in parent:
            raise ValueError(f"unknown factor {path}")
        if position == len(parts) - 1 and isinstance(parent[key], (float, int, str, bool)):
            break
        parent = parent[key]
    else:
        raise ValueError(f"expected scalar factor {path}")
    return parent, parts[-1]


def _assignments(job, factors, method):
    names = sorted(factors)
    baseline = {}
    for name in names:
        parent, field = _location(job, name)
        base = baseline[name] = parent[field]
        values = factors[name]
        if not isinstance(values, list) or len(values) < 2 or base != values[0]:
            raise ValueError(f"{name}: first value must equal baseline, followed by alternatives")
        if len(set(values)) != len(values) or any(type(v) != type(base) for v in values):
            raise ValueError(f"{name}: duplicate or wrong type")
    if method == "factorial":
        for point in product(*(factors[n] for n in names)):
            yield dict(zip(names, point))
    elif method == "one_at_a_time":
        yield baseline
        for name in names:
            for alternative in factors[name][1:]:
                yield {**baseline, name: alternative}
    else:
        raise ValueError("unsupported design method")


def _environment(case, scale):
    scenarios.validate_scenario_overrides(case.scenario, case.overrides)
    params = signature(scenarios._BUILDERS[case.scenario]).parameters
    args = {k: p.default for k, p in params.items() if p.default is not Parameter.empty and k != "requested_arm"}
    args.update(case.overrides)
    estimate = 0
    if "load_mbps" in args and "packet_bits" in args:
        seconds = args["duration_s"]
        if case.scenario == "S3_regional_surge" and case.arm != "no_surge":
            warm = args["warmup_s"]
            start = args["surge_start_s"] if args["surge_start_s"] is not None else warm + .2*(seconds-warm)
            end = args["surge_end_s"] if args["surge_end_s"] is not None else warm + .6*(seconds-warm)
            seconds += (end - start) * (args["surge_multiplier"] - 1)
        if case.scenario == "S9_hotspot_shift_overflow":
            if seconds <= 45:
                raise ValueError("S9 requires all three phases")
            if case.arm != "atlantic_no_shift":
                seconds += 40
        if case.scenario == "S10_solar_rain_lfa" and case.arm in {"lfa_flood", "sun_rain_lfa_flood"}:
            seconds += 0.8 * (seconds - args["warmup_s"])
        if args["packet_bits"] <= 0 or args["load_mbps"] <= 0 or seconds <= 0:
            raise ValueError("invalid traffic parameters")
        estimate = seconds * args["load_mbps"] * 1e6 / args["packet_bits"]
        if not math.isfinite(estimate) or estimate > 5_000_000:
            raise ValueError(f"packet estimate exceeds diagnostic limit: {estimate}")
    return dict(scenario=case.scenario, arm=case.arm, scale=case.scale or scale, arguments=args, packets=math.ceil(estimate))


def _baseline_environment(case):
    return deepcopy(case["config_overrides"])


def preflight(plan):
    runner._check_plan_requests(plan)
    if plan.evaluation_workers != 1:
        raise ValueError("compiled tasks use a single evaluation worker")
    if len(plan.jobs) != 1:
        raise ValueError("compiled plans require exactly one job")
    job, = plan.jobs
    if job.device != "cpu":
        raise ValueError("CPU only")
    if job.kind == "frozen_eval":
        if plan.training is not None:
            raise ValueError("frozen_eval requires training=None")
        if not plan.evaluation_cases or not plan.eval_seeds:
            raise ValueError("frozen_eval requires non-empty evaluation_cases and eval_seeds")
        if not (
            job.checkpoint_path
            and job.checkpoint_sha256
            and job.checkpoint_role
            and job.origin_commit
        ):
            raise ValueError(
                "frozen_eval requires explicit checkpoint_path, checkpoint_sha256, "
                "checkpoint_role and origin_commit"
            )
    if job.kind in ("train", "frozen_eval"):
        contract = runner.TRAINING_COHORT_CONTRACTS.get(job.cohort)
        if contract is None or contract["routing"] not in {
            "learned", "primal_cvar"
        }:
            raise ValueError(
                "paired training requires learned or primal_cvar routing"
            )
    for path, expected in plan.metadata.get("paired_design", {}).get("values", {}).items():
        parent, key = _location(job.as_mapping(), path)
        if runner._canonical_json(parent[key]) != runner._canonical_json(expected):
            raise ValueError(f"declared factor does not match job: {path}")
    config_overrides = job.config_overrides
    if job.kind == "frozen_eval":
        config_overrides = deepcopy(dict(job.config_overrides))
        learning_config = config_overrides.get("learning")
        if learning_config is None:
            learning_config = {}
        elif isinstance(learning_config, dict):
            learning_config = deepcopy(learning_config)
        if isinstance(learning_config, dict):
            learning_config["mode"] = "frozen"
            config_overrides["learning"] = learning_config
    try:
        settings = validate_config(config_overrides)
    except ConfigError as error:
        raw_routing = (
            config_overrides.get("routing")
            if hasattr(config_overrides, "get") else None
        )
        if (
            raw_routing in (
                "ddv_causal_pred", "ddv_loop_escape"
            )
            and "requires control.enabled=true and control.enable_ddv=true"
            in str(error)
        ):
            raise DesignError(str(error)) from error
        raise
    if settings["routing"] in (
        "ddv", "ddv_causal_pred", "ddv_loop_escape"
    ) and not (
        settings["control"]["enabled"] is True
        and settings["control"]["enable_ddv"] is True
    ):
        raise DesignError(
            f"routing={settings['routing']} requires control.enabled=true "
            "and control.enable_ddv=true"
        )
    if any(c.scenario.scale not in (None, job.scale) for c in job.episode_cases):
        raise ValueError("episode_cases must preserve training scale")
    runner._bind_cohort_execution(job.kind, job.cohort, settings)
    learning = settings.get("learning", {})
    tabu_active = bool(settings.get("tabu_history_len")) or (
        settings.get("tabu_history_mode") == "full"
    )
    if (learning.get("edge_recent_hops") and tabu_active or
            learning.get("edge_delta_q") and learning.get("model", {}).get("edge_use_slack_and_slope")):
        raise ValueError("choose one history filter and one queue slope encoding")
    selected = {case.name for case in plan.validation_cases} & runner._VALIDATION_ENVIRONMENTS
    if selected and (plan.metadata.get("benchmark_roles") or
                     selected.intersection(case.name for case in plan.evaluation_cases)):
        raise ValueError("validation cases cannot double as held-out benchmark cases")
    environments = {"base": _environment(job, job.scale)}
    for phase, cases in (("training", job.episode_cases), ("validation", plan.validation_cases),
                         ("evaluation", plan.evaluation_cases)):
        for case in cases:
            overrides = case.scenario.config_overrides
            if runner._policy_overrides(overrides) and not (
                phase == "evaluation"
                and (plan.metadata.get("benchmark_roles") or job.kind == "frozen_eval")
            ):
                raise ValueError(f"{phase}/{case.name} overrides policy")
            inherited = job.config_overrides
            patch = runner._deep_merge(inherited, overrides)
            if phase != "training":
                if "learning" not in patch:
                    patch["learning"] = {}
                patch["learning"]["mode"] = "frozen"
                patch["learning"].pop("edge_round_replay", None)
            validated = validate_config(patch)
            environments[f"{phase}/{case.name}"] = _environment(case.scenario, job.scale)
    if "benchmark_case" in plan.metadata:
        key = plan.metadata["benchmark_case"]
        from . import benchmark

        suite = benchmark
        case = suite.cases()[key]
        base = job.as_mapping()
        if (
            job.kind != "analytic"
            or plan.metadata.get("role") != suite.roles()[key]
            or any(case[k] != base[k] for k in ("scenario", "arm", "scale", "overrides"))
            or runner._deep_merge(
                job.config_overrides, _baseline_environment(case)
            ) != job.config_overrides
        ):
            raise ValueError("analytic benchmark drift")
    if plan.metadata.get("benchmark_roles"):
        _isolate_benchmark(plan, environments)
        return environments
    if plan.ood and not plan.challenge_only:
        if runner._policy_overrides(plan.ood.config_overrides):
            raise ValueError("held-out case overrides policy")
        patch = runner._deep_merge(job.config_overrides, plan.ood.config_overrides)
        patch.setdefault("learning", {})["mode"] = "frozen"
        validate_config(patch)
        held = _environment(plan.ood, job.scale)
        if held in environments.values():
            raise ValueError("duplicate held-out environment")
        environments["held_out"] = held
    return environments


FIT_SEED = 601
CONTROL_PERIODS = (0.05, 0.25, 0.50, 1.0)
DOMAIN_LOADS = (2200.0, 3000.0, 3600.0)

def _domain_cases(pairs: list[list[str]], *, extended=False) -> list[dict[str, Any]]:
    rng = random.Random(FIT_SEED)
    endpoints = {city for pair in pairs for city in pair}
    weather_centers = [city for city in TOP_50_CITIES if city.id in endpoints]
    profiles = [
        ("global", "S1_gravity_corridor", "default", {}),
        ("brick", "S5_reconfig_3isl", "brick_3isl",
         {"inclination_deg": 87.0}),
        ("damage", "S6_outage_resilience", "regional_damage",
         {}),
        ("flicker", "S6_outage_resilience", "isl_flicker",
         {"outage_profile": "isl_flicker", "random_target_count": 100}),
        ("rain", "S6_outage_resilience", "rain_fade",
         {"outage_profile": "rain_fade", "rain_min_scale": 0.15}),
        ("combined", "S6_outage_resilience", "rain_fade_combined",
         {"outage_profile": "rain_fade_combined", "random_target_count": 100}),
    ]
    cases = []
    for index, (name, scenario, arm, extra) in enumerate(profiles):
        for level, load in enumerate(DOMAIN_LOADS):
            interval = CONTROL_PERIODS[(index + level) % len(CONTROL_PERIODS)]
            overrides = {"duration_s": 6.0, "warmup_s": 1.0,
                         "load_mbps": load, "isl_mbps": 200.0,
                         "access_mbps": 900.0, "corridor_pairs": pairs,
                         "control_vis_k": 2, **extra}
            if name == "damage":
                overrides.update(region_lat_deg=rng.uniform(-30, 45),
                                 region_lon_deg=rng.uniform(-180, 180),
                                 node_fraction=rng.uniform(0.10, 0.20))
            if name != "brick":
                overrides["flows_per_pair"] = 4
            if name in ("rain", "combined"):
                center = rng.choice(weather_centers)
                overrides.update(rain_lat_deg=center.lat_deg,
                                 rain_lon_deg=center.lon_deg)
            cases.append({
                "name": f"{name}_{int(load)}", "scenario": scenario,
                "arm": arm, "scale": "tier1p5_288", "overrides": overrides,
                "config_overrides": {"control": {"interval_s": interval,
                                                 "ttl_s": 2.0}},
            })
    if extended:
        # Keep the 18-case budget. Retain at least two loads of each old family.
        for name, scenario, arm, load, duration in [
            ("global_2200", "S9_hotspot_shift_overflow", "default", 175.0, 46.0),
            ("rain_2200", "S10_solar_rain_lfa", "lfa_flood", 190.0, 6.0),
        ]:
            case = next(c for c in cases if c["name"] == name)
            case.update(name=scenario, scenario=scenario, arm=arm)
            case["overrides"] = dict(duration_s=duration, warmup_s=1.0, load_mbps=load,
                                     flows_per_pair=8, control_vis_k=2, isl_mbps=200.0,
                                     access_mbps=600.0)
        holes = next(c for c in cases if c["name"] == "flicker_3000")
        holes["name"] = "persistent_random_isl_holes"
        holes["overrides"].update(random_target_count=140, flicker_rate_per_s=0.7,
                                  flicker_min_s=2.5, flicker_max_s=4.0)
    rng.shuffle(cases)
    return cases


def _scenario_spec(case):
    return {k: deepcopy(case[k]) for k in
            ("scenario", "scale", "arm", "overrides", "config_overrides")}


def _benchmark_design(design, commit, skipped=None):
    from . import benchmark
    if set(design) != {"question", "benchmark", "algorithms", "seeds", "protocol"}:
        raise ValueError("expected one benchmark.json benchmark design")
    if design["benchmark"] != "benchmark.json":
        raise ValueError("expected one benchmark.json benchmark design")
    cases, roles = benchmark.cases(), benchmark.roles()
    protocol = deepcopy(design["protocol"])
    if {"ood", "evaluation_cases", "challenge_only", "challenge_last"} & protocol.keys():
        raise ValueError("benchmark owns the complete evaluation grid")
    protocol["challenge_only"] = True
    protocol.setdefault("metadata", {})["benchmark_roles"] = roles
    tasks = {}
    for algorithm in design["algorithms"]:
        if set(algorithm) - {"job", "method", "factors"}:
            raise ValueError("unexpected algorithm fields")
        job = algorithm["job"]
        if job["kind"] == "analytic":
            if set(job) != {"kind", "cohort", "device", "config_overrides"} or set(algorithm) != {"job"}:
                raise ValueError("analytic algorithms use benchmark inputs and evaluation seeds")
            policy = job["config_overrides"]
            if runner._policy_overrides(policy) != policy:
                raise ValueError("analytic policy cannot change the benchmark")
            for key, case in cases.items():
                base = _scenario_spec(case)
                base.update(job, config_overrides=runner._deep_merge(_baseline_environment(case), policy))
                analytic = dict(name=protocol["name"], validation_seeds=[], eval_seeds=[],
                                execution=protocol.get("execution", {}),
                                metadata={"benchmark_case": key, "role": roles[key]})
                tasks.update(compile_design(dict(question=design["question"], method="fixed",
                    factors={}, seeds=protocol["eval_seeds"], job=base, protocol=analytic), commit))
        else:
            grid = list(cases.values())
            protocol["evaluation_cases"] = grid
            held = next(c for c in grid if roles[c["name"]] == "ood")
            protocol["ood"] = _scenario_spec(held)
            tasks.update(compile_design(dict(question=design["question"], job=job,
                factors=algorithm.get("factors", {}), method=algorithm.get("method", "fixed"),
                seeds=design["seeds"], protocol=protocol), commit))
    if not tasks:
        raise ValueError("no applicable algorithms")
    unique = {}
    for key, item in tasks.items():
        parsed = runner.parse_plan(item["plan"])
        payload = runner._recipe_payload(parsed, parsed.jobs[0], "")
        unique.setdefault(runner._sha256_value([payload["job"], payload["execution"]]), (key, item))
    return dict(unique.values())


def _isolate_benchmark(plan, environments):
    from . import benchmark
    declared = benchmark.cases()
    if (plan.metadata["benchmark_roles"] != benchmark.roles() or not plan.challenge_only
            or plan.challenge_last or plan.ood.scale != "tier1p5_588"
            or tuple(c.as_mapping() for c in plan.evaluation_cases) !=
            tuple(c.as_mapping() for c in runner._parse_scenario_cases(list(declared.values()), "benchmark"))):
        raise ValueError("benchmark grid drift")
    exams = [v for k, v in environments.items() if k.startswith("evaluation/")]
    unseen = next(v for k, v in declared.items() if benchmark.roles()[k] == "ood"
                  and v["scale"] != "tier1p5_588")["overrides"]
    def pairs(args):
        return {tuple(sorted(p)) for p in args.get("corridor_pairs") or ()}
    for case in (*plan.jobs[0].episode_cases, *plan.validation_cases):
        if case.name in declared:
            raise ValueError(f"benchmark case cannot participate in training or validation: {case.name}")
    for name, env in environments.items():
        if name.startswith("evaluation/"):
            continue
        args = env["arguments"]
        if env in exams or env["scale"] == "tier1p5_588" or pairs(args) & pairs(unseen):
            raise ValueError(f"benchmark leakage: {name}")
        if all(args.get(k) == unseen[k] for k in ("rain_lat_deg", "rain_lon_deg")):
            raise ValueError("OOD rain center reused")

def compile_design(design, commit):
    if "algorithms" in design:
        return _benchmark_design(design, commit)
    if set(design) != {"question", "method", "factors", "seeds", "job", "protocol"}:
        raise ValueError("missing or unexpected design fields")
    seeds, job, protocol = design["seeds"], design["job"], design["protocol"]
    if (not isinstance(seeds, list) or not seeds or any(type(v) is not int or v < 0 for v in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("expected distinct paired seeds")
    if "seed" in job or job.get("device") != "cpu":
        raise ValueError("job requires explicit cpu and uses paired seeds")
    if set(protocol) & {"jobs", "source_commit", "train_seeds", "schema_version"}:
        raise ValueError("protocol overrides generated fields")
    if not isinstance(design["question"], str) or not design["question"].strip():
        raise ValueError("missing research question")
    factors = design["factors"]
    if not isinstance(factors, dict) or (not factors and design["method"] != "fixed"):
        raise ValueError("declare at least one factor")
    tasks = {}
    for assignment in (_assignments(job, factors, design["method"]) if factors else [{}]):
        for seed in seeds:
            task = deepcopy(job)
            task["seed"] = seed
            for path, value in assignment.items():
                parent, field = _location(task, path)
                parent[field] = value
            raw = dict(protocol, schema_version=runner.PLAN_SCHEMA, source_commit=commit,
                       jobs=[task], train_seeds=[seed] if task["kind"] == "train" else [])
            metadata = deepcopy(protocol.get("metadata", {}))
            if "paired_design" in metadata:
                raise ValueError("paired_design is generated")
            metadata["paired_design"] = {"question": design["question"],
                                         "method": design["method"], "values": assignment}
            raw["metadata"] = metadata
            parsed = runner.parse_plan(raw)
            environments = preflight(parsed)
            plan = parsed.as_mapping()
            runner.parse_plan(plan)
            key = runner._sha256_value(plan)
            if key in tasks:
                raise ValueError("duplicate normalized task")
            tasks[key] = dict(seed=seed, factors=assignment, plan=plan,
                              environments=environments)
    return tasks


def _files(design, commit):
    skipped = []
    tasks = (_benchmark_design(design, commit, skipped) if "algorithms" in design
             else compile_design(design, commit))
    records = {"experiment.json": design}
    index = {}
    for key, value in tasks.items():
        # Human-readable topic and paired seed; the digest disambiguates treatments.
        code = key[:12].translate(str.maketrans("0123456789", "ghijklmnop"))
        label = f"{value['plan']['name']}_seed{value['seed']}_config{code}"
        if not label.isascii() or not label.replace("_", "").isalnum():
            raise ValueError("use a semantic underscore-separated protocol name")
        records[f"{label}/plan.json"] = value["plan"]
        value["directory"] = label
        index[key] = {k: v for k, v in value.items() if k != "plan"}
    records["manifest.json"] = dict(source_commit=commit, design_sha256=runner._sha256_value(design),
                                    tasks=index, not_applicable=skipped)
    return {k: (json.dumps(v, allow_nan=False, ensure_ascii=False, sort_keys=True, indent=2)
                + "\n").encode() for k, v in records.items()}


def materialize(design, commit, target, *, verify=False):
    files = _files(design, commit)
    if verify:
        actual = {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}
        if actual != set(files):
            raise ValueError("missing or extra files")
        for name, data in files.items():
            if (target / name).read_bytes() != data:
                raise ValueError(f"modified file: {name}")
    else:
        if target.exists():
            raise FileExistsError(target)
        with tempfile.TemporaryDirectory(dir=target.parent) as root:
            stage = Path(root) / "compiled"
            for name, data in files.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            stage.rename(target)
    return len(files) - 2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("design", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--commit", required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    count = materialize(_read(args.design), args.commit, args.target, verify=args.verify)
    print(f"{count} tasks")


if __name__ == "__main__":
    main()
