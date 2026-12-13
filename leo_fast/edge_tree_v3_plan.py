"""Compile the D-DV / RelEdge / Tabu-4 / ALH-FC training plan.

The frozen V2.6 plan remains untouched.  This compiler reuses its ruler-derived
eighteen challenge cases for evaluation and replaces the training curriculum:

* two deterministic DR rounds over the 288-satellite domain (36 episodes),
* three additional 288-star cases: S9 burst shift, S10 LFA flood, and a
  one-second control period,
* multi-scenario validation (brick + regional damage + shift),
* no 1584-satellite, TLE360 or OOD case inside the training curriculum.
"""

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
DOMAIN_LOADS = (2200.0, 3000.0, 3600.0)

# name -> (ddv, reledge, tabu, alh)
ARMS: dict[str, dict[str, bool]] = {
    "edge_tree_b0": {"ddv": False, "reledge": False, "tabu": False, "alh": False},
    "edge_tree_ddv_reledge": {"ddv": True, "reledge": True, "tabu": True, "alh": False},
    "edge_tree_full": {"ddv": True, "reledge": True, "tabu": True, "alh": True},
}


def _case(job: dict[str, Any], name: str) -> dict[str, Any]:
    case = {key: deepcopy(job[key]) for key in
            ("scenario", "scale", "arm", "overrides", "config_overrides")}
    case["config_overrides"].pop("routing", None)
    case["name"] = name
    return case


def _domain_cases(pairs: list[list[str]]) -> list[dict[str, Any]]:
    rng = random.Random(FIT_SEED)
    endpoints = {city for pair in pairs for city in pair}
    weather_centers = [city for city in TOP_50_CITIES if city.id in endpoints]
    profiles = [
        ("global", "S1_gravity_corridor", "default", {}),
        ("brick", "S5_reconfig_3isl", "brick_3isl",
         {"inclination_deg": 87.0}),
        ("damage", "S6_outage_resilience", "regional_damage",
         {"outage_profile": "regional_damage"}),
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
    rng.shuffle(cases)
    return cases


def _extra_domain_cases(pairs: list[list[str]]) -> list[dict[str, Any]]:
    """Three 288-star additions that are deliberately not duplicated."""
    return [
        {
            "name": "shift_300", "scenario": "S9_hotspot_shift_overflow",
            "arm": "default", "scale": "tier1p5_288",
            "overrides": {
                "duration_s": 50.0, "warmup_s": 5.0, "load_mbps": 300.0,
                "isl_mbps": 200.0, "access_mbps": 900.0,
                "flows_per_pair": 4, "control_vis_k": 2,
            },
            "config_overrides": {"control": {"interval_s": 0.05, "ttl_s": 2.0}},
        },
        {
            "name": "lfa_flood_300", "scenario": "S10_solar_rain_lfa",
            "arm": "lfa_flood", "scale": "tier1p5_288",
            "overrides": {
                "duration_s": 6.0, "warmup_s": 1.0, "load_mbps": 300.0,
                "isl_mbps": 200.0, "access_mbps": 900.0,
                "flows_per_pair": 4, "control_vis_k": 2,
            },
            "config_overrides": {"control": {"interval_s": 1.0, "ttl_s": 4.0}},
        },
        {
            "name": "global_aoi_1000ms", "scenario": "S1_gravity_corridor",
            "arm": "default", "scale": "tier1p5_288",
            "overrides": {
                "duration_s": 6.0, "warmup_s": 1.0, "load_mbps": 3000.0,
                "isl_mbps": 200.0, "access_mbps": 900.0,
                "corridor_pairs": pairs, "flows_per_pair": 4,
                "control_vis_k": 2,
            },
            "config_overrides": {"control": {"interval_s": 1.0, "ttl_s": 4.0}},
        },
    ]


def _validation_cases() -> list[dict[str, Any]]:
    return [
        {
            "name": "val_brick", "scenario": "S5_reconfig_3isl",
            "scale": "tier1p5_288", "arm": "brick_3isl",
            "overrides": {
                "duration_s": 6.0, "warmup_s": 1.0, "load_mbps": 3000.0,
                "isl_mbps": 200.0, "access_mbps": 900.0,
                "inclination_deg": 87.0, "control_vis_k": 2,
            },
            "config_overrides": {"control": {"interval_s": 0.05, "ttl_s": 2.0}},
        },
        {
            "name": "val_regdmg", "scenario": "S6_outage_resilience",
            "scale": "tier1p5_288", "arm": "regional_damage",
            "overrides": {
                "duration_s": 6.0, "warmup_s": 1.0, "load_mbps": 3000.0,
                "isl_mbps": 200.0, "access_mbps": 900.0,
                "outage_profile": "regional_damage", "node_fraction": 0.15,
                "region_lat_deg": 20.0, "region_lon_deg": 0.0,
                "control_vis_k": 2,
            },
            "config_overrides": {"control": {"interval_s": 0.05, "ttl_s": 2.0}},
        },
        {
            "name": "val_shift", "scenario": "S9_hotspot_shift_overflow",
            "scale": "tier1p5_288", "arm": "default",
            "overrides": {
                "duration_s": 50.0, "warmup_s": 5.0, "load_mbps": 300.0,
                "isl_mbps": 200.0, "access_mbps": 900.0,
                "flows_per_pair": 2, "control_vis_k": 2,
            },
            "config_overrides": {"control": {"interval_s": 0.05, "ttl_s": 2.0}},
        },
    ]


def _arm_config(arm: str) -> dict[str, Any]:
    flags = ARMS[arm]
    model: dict[str, Any] = {
        "observation": "edge_tree", "scope": "shared", "hidden1": 16,
        "hidden2": 16, "edge_two_hop": True, "edge_kl_alpha": 0.2,
    }
    if flags["reledge"]:
        model.update(edge_use_slack_and_slope=True, edge_sibling_context=True)
    learning: dict[str, Any] = {
        "edge_aux_weight": 0.05, "edge_switch_penalty": 0.02,
        "model": model,
    }
    if flags["reledge"]:
        learning["edge_outage_aware_reward"] = True
    control: dict[str, Any] = {
        "enabled": True, "vis_k": 2, "interval_s": 0.05, "ttl_s": 2.0,
    }
    if flags["ddv"]:
        control.update(enable_ddv=True, ddv_beta_q=2.0,
                       ddv_tau_max_s=0.015, ddv_eta=0.30,
                       ddv_outage_jump_s=0.010)
    config: dict[str, Any] = {
        "routing": "learned",
        "routing_params": {"multi_egress_anycast": True,
                           "attempt_isl_admission": True},
        "control": control,
        "max_hops": 48, "packet_pool_capacity": 600_000,
        "max_pending_events": 15_000_000,
        "max_processed_events": 1_500_000_000,
        "granularity": "packet", "proc_delay_s": 0.0,
        "learning": learning,
    }
    if flags["tabu"]:
        config["tabu_history_len"] = 4
    if flags["alh"]:
        config.update(
            flowlet_asymmetric_hysteresis=True,
            flowlet_detour_break_occ=0.55,
            flowlet_slope_break_occ=0.35,
            flowlet_slope_break_thresh=0.25,
            flowlet_detour_cooldown_s=0.015,
        )
    return config


def _compiled_config(arm: str, episode_seconds: float) -> dict[str, Any]:
    config = _arm_config(arm)
    config["learning"].update(
        mode="train", batch_size=128, train_every=4096,
        replay_capacity_per_agent=65_536, epsilon_decay_s=episode_seconds,
    )
    return config


def compile_plan(source_commit: str, ruler_plans: list[Path], *,
                 development: bool = False) -> dict[str, Any]:
    if len(ruler_plans) != 5:
        raise ValueError("provide the five ruler plan.json files")
    seen_exams = set()
    digests: dict[str, str] = {}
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
    domain = _domain_cases(pairs)
    extra = _extra_domain_cases(pairs)
    # Two deterministic DR rounds plus the three one-off curriculum additions.
    second_round = [{**case, "name": case["name"] + "_r2"} for case in domain]
    episode_cases = domain + second_round + extra
    for case in episode_cases:
        if case["scale"] != "tier1p5_288":
            raise ValueError("training curriculum must stay at tier1p5_288")
        if "TLE360" in case["name"] or case["scenario"] == "S8_tcp_corridor_replay":
            raise ValueError("training curriculum must not contain TLE/OOD cases")
    if development:
        case = next(item for item in domain if item["name"] == "combined_3000")
        episode_cases = [{**case, "overrides": {
            **case["overrides"], "duration_s": short, "warmup_s": warmup}}]
    validation_cases = _validation_cases()
    for case in validation_cases[:2]:
        case["overrides"]["corridor_pairs"] = pairs
    if development:
        validation_cases = validation_cases[:1]

    jobs = []
    for arm in ARMS:
        config = _compiled_config(arm, episode_cases[0]["overrides"]["duration_s"]
                                  if not development else short)
        jobs.append({
            "kind": "train", "cohort": arm, "scenario": "S1_gravity_corridor",
            "scale": "tier1p5_288", "seed": FIT_SEED, "device": "cpu",
            "overrides": {
                "duration_s": short, "warmup_s": warmup, "load_mbps": 2200.0,
                "isl_mbps": 200.0, "access_mbps": 900.0,
                "corridor_pairs": pairs, "flows_per_pair": 4,
                "gravity_alpha": 0.5, "control_vis_k": 2,
            },
            "config_overrides": config,
            "episode_cases": episode_cases,
        })

    ood = deepcopy(cases["E3d_S6_combined"])
    ood.pop("name")
    for case in cases.values():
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

    max_episodes = 1 + len(episode_cases)
    raw = {
        "schema_version": PLAN_SCHEMA,
        "name": "edge_tree_v27_development" if development else "edge_tree_v27",
        "source_commit": source_commit,
        "jobs": jobs,
        "train_seeds": [FIT_SEED],
        "validation_seeds": VALIDATION_SEEDS[:1] if development else VALIDATION_SEEDS,
        "eval_seeds": EVALUATION_SEEDS[:1] if development else EVALUATION_SEEDS,
        "training": {
            "max_episodes": max_episodes, "min_episodes": max_episodes,
            "validation_every": 1 if development else 4,
            "patience": 0, "min_delta": 0.0,
            "stopping_metric": "steady_delivery_rate",
            "stopping_direction": "higher",
        },
        "ood": ood,
        "evaluation_cases": [cases[key] for key in sorted(cases)],
        "validation_cases": validation_cases,
        "metadata": {
            "ruler_plan_sha256": digests,
            "primary_metric": "steady_delivery_rate",
            "guard_metrics": [
                "p99_delay_s", "reordering_rate", "steady_isl_queue_drops",
                "steady_access_queue_drops", "proc_wait_p99_s", "ledger",
            ],
            "e1b_reordering_ceiling": 0.02,
            "validation_cases": [case["name"] for case in validation_cases],
            "validation_rule": "mean over brick + regional-damage + shift",
            "training_episodes": len(episode_cases),
            "training_domain": "288 satellites only; no 1584, TLE360 or OOD",
            "sparse_wakeup_note": (
                "Sparse-wakeup is a frozen-evaluation switch: the full arm trains "
                "with routing=learned, and evaluation may bind "
                "hybrid_table_dql only in frozen mode."
            ),
            "interpretation": (
                "one training seed per arm; paired evaluation seeds; "
                "arms are cumulative increments"
            ),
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
