"""Compile the V2.6 ablation plan from the verified V2.5 ruler plans."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from .experiment_runner import PLAN_SCHEMA, parse_plan
from .scenarios import TOP_50_CITIES


EVALUATION_SEEDS = [101, 102, 103]
VALIDATION_SEEDS = [701, 702, 703]
FIT_SEED = 601
CONTROL_PERIODS = (0.05, 0.25, 0.50, 1.0)
VARIANTS = {
    "edge_tree_a": (False, 0.0, 0.0, 0.0),
    "edge_tree_b1": (True, 0.0, 0.0, 0.0),
    "edge_tree_b2": (True, 0.2, 0.0, 0.0),
    "edge_tree_b3": (True, 0.2, 0.05, 0.02),
}


def _case(job: dict[str, Any], name: str) -> dict[str, Any]:
    case = {key: deepcopy(job[key]) for key in
            ("scenario", "scale", "arm", "overrides", "config_overrides")}
    case["config_overrides"].pop("routing", None)
    case["name"] = name
    return case


def _domain_cases(pairs: list[list[str]], *, extended: bool = False) -> list[dict[str, Any]]:
    rng = random.Random(FIT_SEED)
    endpoints = {city for pair in pairs for city in pair}
    weather_centers = [city for city in TOP_50_CITIES if city.id in endpoints]
    profiles = [
        ("global", "S1_gravity_corridor", "default", {}),
        ("brick", "S5_reconfig_3isl", "brick_3isl", {"inclination_deg": 87.0}),
        ("damage", "S6_outage_resilience", "regional_damage",
         {"region_lat_deg": rng.uniform(-30, 45), "region_lon_deg": rng.uniform(-180, 180),
          "node_fraction": rng.uniform(0.10, 0.20)}),
        ("flicker", "S6_outage_resilience", "isl_flicker",
         {"outage_profile": "isl_flicker", "random_target_count": 100}),
        ("rain", "S6_outage_resilience", "rain_fade",
         {"outage_profile": "rain_fade", "rain_min_scale": 0.15}),
        ("combined", "S6_outage_resilience", "rain_fade_combined",
         {"outage_profile": "rain_fade_combined", "random_target_count": 100}),
    ]
    cases = []
    for index, (name, scenario, arm, extra) in enumerate(profiles):
        for level, load in enumerate((2200.0, 3000.0, 3600.0)):
            interval = CONTROL_PERIODS[(index + level) % 3]
            overrides = {"duration_s": 6.0, "warmup_s": 1.0,
                         "load_mbps": load, "isl_mbps": 200.0, "access_mbps": 900.0,
                         "corridor_pairs": pairs, "control_vis_k": 2, **extra}
            if name != "brick":
                overrides["flows_per_pair"] = 4
            if name in ("rain", "combined"):
                center = rng.choice(weather_centers)
                overrides.update(rain_lat_deg=center.lat_deg, rain_lon_deg=center.lon_deg)
            cases.append({
                "name": f"{name}_{int(load)}", "scenario": scenario, "arm": arm,
                "scale": "tier1p5_288", "overrides": overrides,
                "config_overrides": {"control": {"interval_s": interval, "ttl_s": 2.0}},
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


def compile_plan(source_commit: str, ruler_plans: list[Path], *, development: bool = False):
    if len(ruler_plans) != 5:
        raise ValueError("provide the five V2.5 ruler plan.json files")
    seen_exams = set()
    digests = {}
    cases: dict[str, dict[str, Any]] = {}
    for source in ruler_plans:
        payload = source.read_bytes()
        ruler = json.loads(payload)
        exam = ruler["metadata"]["exam"]
        if exam in seen_exams or exam not in range(1, 6):
            raise ValueError("ruler plans must cover exams 1 through 5 exactly once")
        seen_exams.add(exam)
        digests[str(exam)] = hashlib.sha256(payload).hexdigest()
        for job in ruler["jobs"]:
            name, sep, routing = job["cohort"].rpartition("__")
            if not sep or routing != "elb" or job["seed"] != EVALUATION_SEEDS[0]:
                continue
            if job["scenario"] == "S4_aoi_oscillation":
                continue
            if name in cases:
                raise ValueError(f"duplicate ruler case {name}")
            cases[name] = _case(job, name)
    base = cases["E1a_1584_g48"]
    pairs = base["overrides"]["corridor_pairs"]
    if len(pairs) != 48 or len(cases) != 14:
        raise ValueError("ruler plans must contain GLOBAL_48 and 14 non-S4 cases")
    for seconds in CONTROL_PERIODS:
        name = f"E4c_global48_aoi_{round(seconds * 1000)}ms"
        case = deepcopy(base)
        case.update(name=name, scale="tier1p5_288")
        case["overrides"].update(load_mbps=3400.0, access_mbps=900.0)
        case["config_overrides"]["control"].update(interval_s=seconds, ttl_s=2.0)
        cases[name] = case

    short = 0.4 if development else 6.0
    warmup = 0.05 if development else 1.0
    train_overrides = {
        "duration_s": short, "warmup_s": warmup, "load_mbps": 2200.0,
        "isl_mbps": 200.0, "access_mbps": 900.0, "corridor_pairs": pairs,
        "flows_per_pair": 4, "gravity_alpha": 0.5, "control_vis_k": 2,
    }
    domain = _domain_cases(pairs)
    if development:
        case = next(case for case in domain if case["name"] == "combined_3000")
        domain = [{**case, "overrides": {**case["overrides"], "duration_s": short, "warmup_s": warmup}}]
    jobs = []
    for cohort, (two_hop, alpha, auxiliary, switching) in VARIANTS.items():
        job = {
            "kind": "train", "cohort": cohort, "scenario": "S1_gravity_corridor",
            "scale": "tier1p5_288", "seed": FIT_SEED, "device": "cuda",
            "overrides": train_overrides,
            "config_overrides": {
                "routing": "learned",
                "routing_params": {"multi_egress_anycast": True, "attempt_isl_admission": True},
                "control": {"enabled": True, "vis_k": 2, "interval_s": 0.05, "ttl_s": 2.0},
                "max_hops": 48, "packet_pool_capacity": 600_000,
                "max_pending_events": 15_000_000, "max_processed_events": 1_500_000_000,
                "granularity": "packet", "proc_delay_s": 0.0,
                "learning": {
                    "mode": "train", "batch_size": 128, "train_every": 4096,
                    "replay_capacity_per_agent": 65_536, "epsilon_decay_s": short,
                    "edge_aux_weight": auxiliary, "edge_switch_penalty": switching,
                    "model": {"observation": "edge_tree", "scope": "shared", "hidden1": 16,
                              "hidden2": 16, "edge_two_hop": two_hop, "edge_kl_alpha": alpha},
                },
            },
        }
        if cohort == "edge_tree_b3":
            job["episode_cases"] = domain
        jobs.append(job)
    episode_count = len(domain) + 1
    ood = deepcopy(cases["E3d_S6_combined"])
    ood.pop("name")
    for case in cases.values():
        # Preserve S7's arm-specific processing delay and packet comparator.
        if case["scenario"] == "S7_onboard_compute":
            case["config_overrides"]["proc_delay_s"] = 0.00025
            case["config_overrides"]["proc_jitter_max_scale"] = 2.5
            if case["arm"].startswith("packet:"):
                case["config_overrides"].update(
                    granularity="packet", flowlet_congestion_break_ratio=0.0
                )
    if development:
        ood["overrides"].update(duration_s=short, warmup_s=warmup)
        cases = {}
    raw = {
        "schema_version": PLAN_SCHEMA, "name": "edge_tree_v26_development" if development else "edge_tree_v26",
        "source_commit": source_commit, "jobs": jobs, "train_seeds": [FIT_SEED],
        "validation_seeds": VALIDATION_SEEDS[:1] if development else VALIDATION_SEEDS,
        "eval_seeds": EVALUATION_SEEDS[:1] if development else EVALUATION_SEEDS,
        "training": {
            "max_episodes": episode_count, "min_episodes": episode_count,
            "validation_every": 1 if development else 4, "patience": 0, "min_delta": 0.0,
            "stopping_metric": "steady_delivery_rate", "stopping_direction": "higher",
        },
        "ood": ood, "evaluation_cases": [cases[key] for key in sorted(cases)],
        "metadata": {
            "ruler_plan_sha256": digests,
            "primary_metric": "steady_delivery_rate",
            "guard_metrics": ["p99_delay_s", "reordering_rate", "steady_isl_queue_drops",
                              "steady_access_queue_drops", "proc_wait_p99_s", "ledger"],
            "e1b_reordering_ceiling": 0.02,
            "interpretation": "one training seed per arm; paired evaluation seeds; B3 is a bundled increment",
        },
    }
    parse_plan(raw)
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--ruler", type=Path, nargs=5, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    payload = compile_plan(args.commit, args.ruler, development=args.development)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
