"""Compile a fixed plan template and explicit factors into paired CPU tasks."""
from __future__ import annotations

import argparse
from copy import deepcopy
from inspect import signature, Parameter
from itertools import product
import json
import math
from pathlib import Path
import tempfile

from . import experiment_runner as runner
from . import scenarios
from .config import validate_config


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
    if "load_mbps" in args and "packet_bits" in args:
        seconds = args["duration_s"]
        if case.scenario == "S9_hotspot_shift_overflow":
            if seconds <= 45:
                raise ValueError("S9 requires all three phases")
            seconds += 40
        if case.scenario == "S10_solar_rain_lfa" and case.arm == "lfa_flood":
            seconds += 0.8 * (seconds - args["warmup_s"])
        if args["packet_bits"] <= 0 or args["load_mbps"] <= 0 or seconds <= 0:
            raise ValueError("invalid traffic parameters")
        estimate = seconds * args["load_mbps"] * 1e6 / args["packet_bits"]
        if not math.isfinite(estimate) or estimate > 5_000_000:
            raise ValueError(f"packet estimate exceeds diagnostic limit: {estimate}")
    return dict(scenario=case.scenario, arm=case.arm, scale=case.scale or scale, arguments=args)


def preflight(plan):
    runner._check_plan_requests(plan)
    if plan.evaluation_workers != 1:
        raise ValueError("compiled tasks use a single evaluation worker")
    if len(plan.jobs) != 1:
        raise ValueError("compiled plans require exactly one job")
    job, = plan.jobs
    if job.device != "cpu":
        raise ValueError("CPU only")
    if job.kind == "train" and runner.TRAINING_COHORT_CONTRACTS[job.cohort]["routing"] != "learned":
        raise ValueError("paired training requires learned routing")
    for path, expected in plan.metadata.get("paired_design", {}).get("values", {}).items():
        parent, key = _location(job.as_mapping(), path)
        if runner._canonical_json(parent[key]) != runner._canonical_json(expected):
            raise ValueError(f"declared factor does not match job: {path}")
    settings = validate_config(job.config_overrides)
    runner._bind_cohort_execution(job.kind, job.cohort, settings)
    environments = {"base": _environment(job, job.scale)}
    for phase, cases in (("training", job.episode_cases), ("validation", plan.validation_cases),
                         ("evaluation", plan.evaluation_cases)):
        for case in cases:
            overrides = case.scenario.config_overrides
            if runner._policy_overrides(overrides):
                raise ValueError(f"{phase}/{case.name} overrides policy")
            patch = runner._deep_merge(job.config_overrides, overrides)
            if phase != "training":
                patch["learning"]["mode"] = "frozen"
            validate_config(patch)
            environments[f"{phase}/{case.name}"] = _environment(case.scenario, job.scale)
    if plan.ood:
        if runner._policy_overrides(plan.ood.config_overrides):
            raise ValueError("held-out case overrides policy")
        patch = runner._deep_merge(job.config_overrides, plan.ood.config_overrides)
        patch["learning"]["mode"] = "frozen"
        validate_config(patch)
        held = _environment(plan.ood, job.scale)
        if held in environments.values():
            raise ValueError("duplicate held-out environment")
        environments["held_out"] = held
    return environments


def compile_design(design, commit):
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
    if not isinstance(factors, dict) or not factors:
        raise ValueError("declare at least one factor")
    tasks = {}
    for assignment in _assignments(job, factors, design["method"]):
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
    tasks = compile_design(design, commit)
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
                                    tasks=index)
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
