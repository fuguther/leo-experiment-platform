"""Compile a fixed plan template and explicit factors into paired CPU tasks."""
from __future__ import annotations

import argparse
import random
from collections.abc import Mapping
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
from .config import ORBITAL_UCB_ROUTES, ConfigError, validate_config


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


def _baseline_environment(case, routing):
    config = deepcopy(case["config_overrides"])
    if routing == "llb":
        config["control"]["enabled"] = False
    return config


_V4_AOI_CASES = frozenset({"B5_pure_aoi_300ms", "B6_flicker_aoi_300ms"})
_V4_MARKERS = frozenset(
    {"v4", "v4_real_tle", "benchmark_v4_real_tle.json", "benchmark_v4"}
)


def _v4_benchmark_requested(metadata):
    if not isinstance(metadata, Mapping):
        return False
    from . import benchmark_v4

    if metadata.get("benchmark_roles") and metadata["benchmark_roles"] == benchmark_v4.roles():
        return True
    marker = metadata.get("benchmark_suite") or metadata.get("benchmark")
    if isinstance(marker, str) and marker in _V4_MARKERS:
        return True
    case_id = metadata.get("benchmark_case")
    if isinstance(case_id, str):
        from . import benchmark

        if case_id in benchmark_v4.roles() and case_id not in benchmark.roles():
            return True
    return False


def _v4_scenario_config(case, patch):
    """Supply scenario link defaults before applying explicit runtime overrides."""
    params = signature(scenarios._BUILDERS[case.scenario]).parameters
    args = case.overrides

    def link(key):
        rate = args.get(key, params[key].default if key in params else None)
        if rate is None:
            raise ValueError(f"V4 requires explicit {key} for {case.scenario}")
        rate = scenarios._finite_real(rate, path=key, minimum=1.0, maximum=1000.0)
        return {"constant_bps": int(rate * 1_000_000), "rate_model": "constant"}

    access = link("access_mbps")
    if case.scenario == "S6_outage_resilience":
        rain = args.get("outage_profile") in {"rain_fade", "rain_fade_combined"}
        access["rate_model"] = args.get("access_rate_model") or ("dvbs2x" if rain else "constant")
    defaults = {"links": {"isl": link("isl_mbps"), "uplink": access, "downlink": access}}
    return runner._deep_merge(defaults, patch)


def _validate_v4_contract(settings, label, *, extra_aoi_lag_s):
    def fail(message):
        raise ValueError(f"{label}: V4 strict telemetry contract: {message}")

    if settings.get("routing") in {"oracle", "brace_oracle"}:
        fail("oracle routing is forbidden")
    if settings.get("granularity") != "packet":
        fail("granularity must be packet")
    if settings.get("max_hops") != 64:
        fail("max_hops must be 64")
    control = settings.get("control")
    if not isinstance(control, Mapping):
        fail("control mapping missing")
    if control.get("enabled") is not True:
        fail("control.enabled must be true")
    if control.get("trigger") != "periodic":
        fail("control.trigger must be periodic")
    if control.get("interval_s") != 0.05:
        fail("control.interval_s must be 0.05")
    if control.get("ttl_s") != 2.0:
        fail("control.ttl_s must be 2.0")
    if control.get("vis_k") != 2:
        fail("control.vis_k must be 2")
    if control.get("packet_bits") != 800:
        fail("control.packet_bits must be 800")
    if control.get("local_telemetry_mode") != "snapshot":
        fail("control.local_telemetry_mode must be snapshot")
    if control.get("extra_aoi_lag_per_hop") is not False:
        fail("control.extra_aoi_lag_per_hop must be false")
    lag = control.get("extra_aoi_lag_s", 0.0)
    if not isinstance(lag, (int, float)) or isinstance(lag, bool) or abs(float(lag) - extra_aoi_lag_s) > 1e-12:
        fail(f"control.extra_aoi_lag_s must be {extra_aoi_lag_s}")
    links = settings.get("links")
    if not isinstance(links, Mapping):
        fail("links mapping missing")
    for link_name, expected_bits in (
        ("isl", 525000),
        ("uplink", 10000000),
        ("downlink", 10000000),
    ):
        link = links.get(link_name)
        if not isinstance(link, Mapping) or link.get("buffer_bits") != expected_bits:
            fail(f"links.{link_name}.buffer_bits must be {expected_bits}")
        expected_rate = 100_000_000 if link_name == "isl" else 500_000_000
        if link.get("constant_bps") != expected_rate or link.get("rate_model") != "constant":
            fail(f"links.{link_name} requires constant_bps={expected_rate} and rate_model=constant")
    learning = settings.get("learning")
    if (
        not isinstance(learning, Mapping)
        or learning.get("unbounded_queue_norm_bits") != 105000
    ):
        fail("learning.unbounded_queue_norm_bits must be 105000")
    routing_params = settings.get("routing_params")
    if (
        not isinstance(routing_params, Mapping)
        or routing_params.get("attempt_isl_admission") is not True
        or routing_params.get("multi_egress_anycast") is not True
    ):
        fail("routing_params must enable attempt_isl_admission and multi_egress_anycast")
    if (settings.get("routing") in ORBITAL_UCB_ROUTES
            and routing_params.get("skylink_snapshot_feedback") is not True):
        fail("discounted UCB requires routing_params.skylink_snapshot_feedback=true")
    for key, expected in (
        ("max_pending_events", 15000000),
        ("max_processed_events", 1500000000),
        ("packet_pool_capacity", 5000000),
    ):
        if settings.get(key) != expected:
            fail(f"{key} must be {expected}")


def preflight(plan):
    runner._check_plan_requests(plan)
    v4_plan = _v4_benchmark_requested(plan.metadata)
    if plan.evaluation_workers != 1:
        raise ValueError("compiled tasks use a single evaluation worker")
    if len(plan.jobs) != 1:
        raise ValueError("compiled plans require exactly one job")
    job, = plan.jobs
    if v4_plan:
        from . import benchmark_v4

        if job.kind == "analytic":
            if plan.metadata.get("benchmark_case") not in benchmark_v4.roles():
                raise ValueError("V4 analytic benchmark requires a declared benchmark_case")
        elif plan.metadata.get("benchmark_roles") != benchmark_v4.roles():
            raise ValueError("V4 requires complete benchmark_roles")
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
            "learned", "primal_cvar", "residual_bp"
        }:
            raise ValueError(
                "paired training requires learned, primal_cvar, or residual_bp routing"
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
    if v4_plan:
        config_overrides = _v4_scenario_config(job, config_overrides)
    try:
        settings = validate_config(config_overrides)
    except ConfigError as error:
        raw_routing = (
            config_overrides.get("routing")
            if hasattr(config_overrides, "get") else None
        )
        if (
            raw_routing in (
                "ddv_causal_pred", "ddv_loop_escape", "ddv_selective_escape"
            )
            and "requires control.enabled=true and control.enable_ddv=true"
            in str(error)
        ):
            raise DesignError(str(error)) from error
        raise
    if v4_plan:
        base_lag = (
            0.3
            if plan.metadata.get("benchmark_case") in _V4_AOI_CASES
            else 0.0
        )
        _validate_v4_contract(settings, "base", extra_aoi_lag_s=base_lag)
    if settings["routing"] in (
        "ddv", "ddv_causal_pred", "ddv_loop_escape", "ddv_selective_escape"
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
            if v4_plan and phase != "training" and job.kind == "train":
                # _evaluate_checkpoint transfers policy and granularity only.
                inherited = runner._policy_overrides(job.config_overrides)
                inherited["granularity"] = job.config_overrides.get("granularity", "flowlet")
            patch = runner._deep_merge(inherited, overrides)
            if v4_plan:
                patch = _v4_scenario_config(case.scenario, patch)
            if phase != "training":
                if "learning" not in patch:
                    patch["learning"] = {}
                patch["learning"]["mode"] = "frozen"
                patch["learning"].pop("edge_round_replay", None)
            validated = validate_config(patch)
            if v4_plan:
                expected_lag = (
                    0.3
                    if phase == "evaluation" and case.name in _V4_AOI_CASES
                    else 0.0
                )
                _validate_v4_contract(
                    validated,
                    f"{phase}/{case.name}",
                    extra_aoi_lag_s=expected_lag,
                )
            environments[f"{phase}/{case.name}"] = _environment(case.scenario, job.scale)
    if "benchmark_case" in plan.metadata:
        key = plan.metadata["benchmark_case"]
        from . import benchmark, benchmark_v4

        suite = benchmark_v4 if v4_plan else benchmark
        case = suite.cases()[key]
        base = job.as_mapping()
        if (
            job.kind != "analytic"
            or plan.metadata.get("role") != suite.roles()[key]
            or any(case[k] != base[k] for k in ("scenario", "arm", "scale", "overrides"))
            or runner._deep_merge(
                job.config_overrides, _baseline_environment(case, settings["routing"])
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


def _v4_evaluation_cases(cases, kind):
    grid = []
    for name, case in cases.items():
        spec = _scenario_spec(case)
        if kind == "train":
            # The sole validated learning field is inherited from the training job.
            del spec["config_overrides"]["learning"]
        grid.append(dict(name=name, **spec))
    return grid


def _benchmark_design(design, commit, skipped=None):
    from . import benchmark
    if set(design) != {"question", "benchmark", "algorithms", "seeds", "protocol"}:
        raise ValueError("expected one benchmark.json benchmark design")
    if design["benchmark"] == "benchmark.json":
        benchmark_module = benchmark
    elif isinstance(design["benchmark"], str) and design["benchmark"] in _V4_MARKERS:
        from . import benchmark_v4

        benchmark_module = benchmark_v4
    else:
        raise ValueError("expected one benchmark.json benchmark design")
    cases, roles = benchmark_module.cases(), benchmark_module.roles()
    protocol = deepcopy(design["protocol"])
    if {"ood", "evaluation_cases", "challenge_only", "challenge_last"} & protocol.keys():
        raise ValueError("benchmark owns the complete evaluation grid")
    protocol["challenge_only"] = True
    protocol.setdefault("metadata", {})["benchmark_roles"] = roles
    v4 = benchmark_module is not benchmark
    if v4:
        protocol["metadata"]["benchmark_suite"] = "v4"
        # Validation receives only policy from the training job. Write the
        # mandatory environment into the case itself, preserving user overrides.
        reference = cases["A1_load_0p8x"]["config_overrides"]
        policy_keys = runner._policy_overrides(reference)
        environment = {k: v for k, v in reference.items() if k not in policy_keys}
        for case in protocol.get("validation_cases", []):
            if isinstance(case, dict):
                case["config_overrides"] = runner._deep_merge(
                    environment, case.get("config_overrides", {})
                )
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
                if policy.get("routing") == "llb" and case["scale"] == "tier3_tle":
                    if skipped is not None:
                        skipped.append(dict(cohort=job["cohort"], case=key, seeds=protocol["eval_seeds"],
                                            status="NOT_APPLICABLE", reason="irregular topology"))
                    continue
                base = _scenario_spec(case)
                base.update(job, config_overrides=runner._deep_merge(_baseline_environment(case, policy["routing"]), policy))
                analytic = dict(name=protocol["name"], validation_seeds=[], eval_seeds=[],
                                execution=protocol.get("execution", {}),
                                metadata={"benchmark_case": key, "role": roles[key]})
                tasks.update(compile_design(dict(question=design["question"], method="fixed",
                    factors={}, seeds=protocol["eval_seeds"], job=base, protocol=analytic), commit))
        else:
            grid = _v4_evaluation_cases(cases, job["kind"]) if v4 else list(cases.values())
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
    if _v4_benchmark_requested(plan.metadata):
        _isolate_benchmark_v4(plan, environments)
        return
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


def _isolate_benchmark_v4(plan, environments):
    from . import benchmark_v4

    declared = benchmark_v4.cases()
    roles = benchmark_v4.roles()
    grid = _v4_evaluation_cases(declared, plan.jobs[0].kind)
    expected = runner._parse_scenario_cases(
        grid, "benchmark", allow_policy_config=plan.jobs[0].kind == "frozen_eval"
    )
    if (
        plan.metadata.get("benchmark_roles") != roles
        or not plan.challenge_only
        or plan.challenge_last
        or plan.evaluation_cases != expected
        or not any(c.scenario == plan.ood for c in expected if roles[c.name] == "ood")
    ):
        raise ValueError("benchmark grid drift")
    ood_cases = [case for case in grid if roles[case["name"]] == "ood"]
    reserved_epochs = {benchmark_v4._T00, benchmark_v4._T15}
    unseen = set()
    for case in ood_cases:
        if case["name"] != "OOD1_polar_shell":
            unseen.update(benchmark_v4._od_set(case["scenario"], case["arm"], case["overrides"]))
    for case in (*plan.jobs[0].episode_cases, *plan.validation_cases):
        if case.name in declared:
            raise ValueError(
                f"benchmark case cannot participate in training or validation: {case.name}"
            )
    for name, env in environments.items():
        if name.startswith("evaluation/"):
            continue
        args = env["arguments"]
        if (
            env["scale"] != "tier3_tle"
            or args.get("tle_path") != "${LEO_TLE_1584_PATH}"
            or benchmark_v4._parse_utc(args.get("start_utc"), name) in reserved_epochs
            or benchmark_v4._od_set(env["scenario"], env["arm"], args) & unseen
        ):
            raise ValueError(f"benchmark leakage: {name}")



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
