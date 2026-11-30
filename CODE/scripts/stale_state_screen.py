#!/usr/bin/env python3
"""Run paired stale-information routing diagnostics on the existing packet kernel."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.leo_sim import config, kernel
from CODE.leo_sim.batch import compile_run_trace
from CODE.scripts import pigou_study
from CODE.scripts import stale_state_scenarios as scenarios
from CODE.scripts.overnight_m1m2 import _json_write, _pct, _sha256


def plan(stage, seeds, detour_budget=6):
    for seed in seeds:
        if stage == "calibration":
            for scene, load in (
                ("light", "light"),
                ("isolated", "medium"),
                ("separated", "medium"),
                ("intersection", "light"),
                ("intersection", "medium"),
                ("intersection", "edge"),
                ("dynamic", "medium"),
            ):
                yield scene, load, seed, "sp", 50, 0
        elif stage == "p0-randomization":
            for age in (0, 50):
                yield "pressure", "overload", seed, "softmax", age, detour_budget
        elif stage == "p0-alternating":
            yield "pressure_alternating", "overload", seed, "sp", 50, 0
            for policy in ("queue", "softmax"):
                for age in (0, 50, 100):
                    yield ("pressure_alternating", "overload", seed, policy,
                           age, detour_budget)
        elif stage in ("p0-alternating-stress", "p0-alternating-severe",
                       "p0-alternating-buffer8", "p0-corridor-switch",
                       "p0-corridor-switch-fast",
                       "p0-corridor-switch-fast-160",
                       "p0-corridor-switch-fast-165",
                       "p0-corridor-switch-fast-mid-buffer4",
                       "p0-corridor-switch-fast-mid",
                       "p0-corridor-switch-fast-severe",
                       "p0-corridor-switch-target20",
                       "p0-corridor-switch-buffer1m6",
                       "p0-corridor-switch-severe",
                       "p0-corridor-switch-buffer16",
                       "p0-corridor-switch-mid"):
            scene = {
                "p0-alternating-stress": "pressure_alternating_stress",
                "p0-alternating-severe": "pressure_alternating_severe",
                "p0-alternating-buffer8": "pressure_alternating_buffer8",
                "p0-corridor-switch": "pressure_corridor_switch",
                "p0-corridor-switch-fast": "pressure_corridor_switch_fast",
                "p0-corridor-switch-fast-160":
                    "pressure_corridor_switch_fast_160",
                "p0-corridor-switch-fast-165":
                    "pressure_corridor_switch_fast_165",
                "p0-corridor-switch-fast-mid-buffer4":
                    "pressure_corridor_switch_fast_mid_buffer4",
                "p0-corridor-switch-fast-mid":
                    "pressure_corridor_switch_fast_mid",
                "p0-corridor-switch-fast-severe":
                    "pressure_corridor_switch_fast_severe",
                "p0-corridor-switch-target20":
                    "pressure_corridor_switch_target20",
                "p0-corridor-switch-buffer1m6":
                    "pressure_corridor_switch_buffer1m6",
                "p0-corridor-switch-severe":
                    "pressure_corridor_switch_severe",
                "p0-corridor-switch-buffer16":
                    "pressure_corridor_switch_buffer16",
                "p0-corridor-switch-mid": "pressure_corridor_switch_mid",
            }[stage]
            yield scene, "overload", seed, "sp", 50, 0
            for policy in ("queue", "softmax"):
                for age in (0, 50, 100):
                    yield (scene, "overload", seed, policy, age,
                           detour_budget)
        elif stage == "p0-strong-baselines":
            for policy in ("same_signal_sp", "r2c_ewma_hysteresis",
                           "brace", "llb"):
                yield ("pressure_corridor_switch_fast_mid", "overload",
                       seed, policy, 50, 2)
        elif stage == "p0-horizon-k":
            for policy in ("horizon_k0", "horizon_k1", "horizon_k2"):
                yield ("pressure_corridor_switch_fast_mid", "overload",
                       seed, policy, 50, 2)
        elif stage in ("pressure", "p0-calibration", "p0-screen"):
            load = "medium" if stage == "pressure" else "overload"
            for scene in ("pressure_separated", "pressure"):
                yield scene, load, seed, "sp", 50, 0
                if stage == "p0-calibration":
                    continue
                yield scene, load, seed, "smooth", 50, detour_budget
                ages = (0, 50, 100) if scene == "pressure" else (50,)
                for age in ages:
                    for budget in (0, detour_budget):
                        yield scene, load, seed, "queue", age, budget
        else:
            for scene, load in (
                ("light", "light"),
                ("isolated", "medium"),
                ("separated", "medium"),
                ("intersection", "medium"),
                ("intersection", "edge"),
                ("dynamic", "medium"),
            ):
                yield scene, load, seed, "sp", 50, 0
                for policy in ("queue", "smooth"):
                    yield scene, load, seed, policy, 50, detour_budget
                if scene == "intersection" and load == "medium":
                    for age in (0, 50, 100):
                        for budget in (0, detour_budget):
                            if (age, budget) != (50, detour_budget):
                                yield scene, load, seed, "queue", age, budget


def resolved_input(raw, policy, age, budget, seed):
    cfg = deepcopy(raw)
    cfg["routing"].update(
        policy="hop",
        contract="C3",
        learning_enabled=False,
        ephemeris_egress_fallback=True,
    )
    strong = {
        "same_signal_sp", "r2c_ewma_hysteresis", "brace", "llb",
        "horizon_k0", "horizon_k1", "horizon_k2",
    }
    cfg["control_plane"].update(
        enabled=True, vis_k=2 if policy in strong else 1, ttl_s=2.0,
        advertise_interval_s=scenarios.CONTROL_INTERVAL_S,
        advertisement_protocol_version=2,
    )
    cfg["execution"].update(max_events=12_000_000, available_capacity_interval_s=0.1)
    if policy != "sp" and policy != "same_signal_sp":
        randomized = policy in ("smooth", "softmax")
        selection = {
            "r2c_ewma_hysteresis": "random_two_choice",
            "brace": "brace",
            "llb": "stateless_llb",
        }.get(policy, "bounded_softmax" if randomized else "greedy")
        horizon = {
            "horizon_k0": 0, "horizon_k1": 1, "horizon_k2": 2,
        }.get(policy, 2)
        adapter = {
            "kind": "stale_same_info",
            "score_mode": ("horizon" if policy.startswith("horizon_") else
                           "zero_aoi" if age == 0 else "dyn_queue_advertised"),
            "observation_age_ms": age,
            "observation_age_tolerance_ms": 25,
            "age_source": "ideal_current" if age == 0 else "shadow_history",
            "age_fallback": "real_async",
            "detour_budget_hops": budget,
            "selection": selection,
            "state_horizon_hops": horizon,
            "queue_weight": 2.0,
            "backpressure_weight": 2.0,
            "hop_penalty": 0.50,
            "smoothing_alpha": 0.5 if policy == "smooth" else 1.0,
            "temperature": 0.08,
            "seed": seed,
        }
        if policy == "r2c_ewma_hysteresis":
            adapter.update(
                queue_weight=1.0,
                backpressure_weight=1.0,
                neighbor_pressure_weight=1.0,
                ewma_alpha=0.3,
                hysteresis_improvement=0.15,
                hysteresis_min_gap_s=0.05,
            )
        elif policy == "brace":
            adapter.update(
                score_mode="dyn_queue_advertised",
                state_horizon_hops=1,
                queue_weight=0.0,
                backpressure_weight=0.0,
                hop_penalty=0.0,
                brace_kappa=128.0,
                brace_floor=1e-8,
                brace_slow_period_s=0.5,
            )
        elif policy == "llb":
            # No queue reports, EWMA, slow table, hysteresis or per-flow state.
            adapter.update(
                score_mode="dyn_queue_advertised",
                state_horizon_hops=0,
            )
        cfg["routing"]["local_forward_adapter"] = adapter
    return cfg


class QueueExposure:
    """Read-only sink for buffer occupancy and pre-buffer routing demand."""

    def __init__(self, limit, monitored_links=(), *, window_s=0.5,
                 origin_s=0.0):
        self.limit = limit
        self.window_s = float(window_s)
        self.origin_s = float(origin_s)
        if self.window_s <= 0.0:
            raise ValueError("QueueExposure window_s must be positive")
        self.busy_edges = set()
        self.by_sat = Counter()
        self.affected_sats = set()
        self.peak_sats = 0
        self.monitored_links = frozenset(monitored_links)
        self.offers = defaultdict(Counter)
        self.offers_by_od = defaultdict(Counter)
        self.queue_max_bits = defaultdict(int)

    def _bucket(self, at):
        return int(math.floor((float(at) - self.origin_s) / self.window_s))

    def record_isl_offer(self, now, satellite, peer, packet, kind):
        link = f"isl:{satellite}:{peer}"
        if link not in self.monitored_links:
            return
        bucket = self._bucket(now)
        self.offers[(link, bucket)][kind] += packet.bits
        if kind == "prebuffer_first":
            self.offers_by_od[(link, bucket)][(packet.src, packet.dst)] += packet.bits

    def link_pressure(self, result, steady_windows):
        service = defaultdict(Counter)

        def add(link, start, stop, rate, field):
            if link not in self.monitored_links:
                return
            start = max(float(start), self.origin_s)
            if stop <= start:
                return
            for bucket in range(self._bucket(start), self._bucket(stop) + 1):
                bucket_start = self.origin_s + bucket * self.window_s
                overlap = (min(stop, bucket_start + self.window_s)
                           - max(start, bucket_start))
                if overlap > 0:
                    service[(link, bucket)][field] += overlap * rate

        for row in result["link_available_windows"]:
            if row["stage"] == "isl":
                add(row["link_id"], row["start"], row["end"],
                    row["rate_bps"], "physical_capacity_bits")
        for row in result["link_service_windows"]:
            if row["stage"] == "isl":
                add(row["link_id"], row["start"], row["end"],
                    row["rate_bps"], "data_busy_bit_time")
        for link, start, stop, rate in result.get("local_routing_measurements", {}).get(
                "control_wire_windows", ()):
            add(link, start, stop, rate, "control_busy_bit_time")

        detail = defaultdict(list)
        for link, bucket in sorted(set(service) | set(self.offers)):
            observed = service[(link, bucket)]
            requests = self.offers[(link, bucket)]
            capacity = observed["physical_capacity_bits"]
            demand = requests["prebuffer_first"]
            start = self.origin_s + bucket * self.window_s
            end = start + self.window_s
            detail[link].append({
                "start_s": start, "end_s": end,
                "in_steady_window": any(a <= start and end <= b for a, b in steady_windows),
                "physical_capacity_bits": capacity,
                "first_choice_bits_before_buffer": demand,
                "committed_queue_bits": requests["committed"],
                "peak_waiting_data_bits": self.queue_max_bits[(link, bucket)],
                "first_choice_load": demand / capacity if capacity > 0 else None,
                "data_service_util": observed["data_busy_bit_time"] / capacity if capacity > 0 else None,
                "control_service_util": observed["control_busy_bit_time"] / capacity if capacity > 0 else None,
                "first_choice_bits_by_od": [
                    {"source": src, "destination": dst, "bits": bits}
                    for (src, dst), bits in sorted(self.offers_by_od[(link, bucket)].items())
                ],
            })
        return detail

    def append(self, row):
        if row[0] == "topology":
            current = row[2]
            for edge in tuple(self.busy_edges):
                if edge[2] not in current[edge[0]]:
                    self._update(edge, False)
            return
        at, sat, direction, peer, generation, retired, data_bits, *_ = row
        if self.monitored_links:
            link = f"isl:{sat}:{peer}"
            if link in self.monitored_links and not retired:
                key = link, self._bucket(at)
                self.queue_max_bits[key] = max(self.queue_max_bits[key], data_bits)
        self._update((sat, direction, peer, generation),
                     not retired and data_bits >= self.limit)

    def _update(self, edge, busy):
        sat = edge[0]
        if busy and edge not in self.busy_edges:
            self.busy_edges.add(edge)
            self.by_sat[sat] += 1
            self.affected_sats.add(sat)
            self.peak_sats = max(self.peak_sats, len(self.by_sat))
        elif not busy and edge in self.busy_edges:
            self.busy_edges.remove(edge)
            self.by_sat[sat] -= 1
            if not self.by_sat[sat]:
                del self.by_sat[sat]


def _window_link_loads(result, windows):
    """Count data and control service separately within physical availability."""
    loads = {name: defaultdict(Counter) for name in windows}

    def add(link, start, stop, field):
        for name, (left, right) in windows.items():
            overlap = min(stop, right) - max(start, left)
            if overlap > 0:
                loads[name][link][field] += overlap

    for key, field in (("link_service_windows", "data_service_s"),
                       ("link_available_windows", "available_s")):
        for window in result[key]:
            if window["stage"] == "isl":
                add(window["link_id"], window["start"], window["end"], field)
    for link, start, stop, _rate in result.get("local_routing_measurements", {}).get(
            "control_wire_windows", ()):
        add(link, start, stop, "control_service_s")
    return loads


def summarize(result, rows, cfg, out, queue, meta):
    fates = {int(pid): fate for pid, fate in result["fates"].items()}
    packets = result["congestion_metrics"]["packets"]
    counts = Counter(fates.values())
    if not result["natural_end"] or set(fates) != {int(r["packet_id"]) for r in rows}:
        raise ValueError("interrupted kernel or incomplete packet fate ledger")
    totals = result["totals"]
    offered = sum(int(row["bits"]) for row in rows)
    if offered != totals["offered_bits"] or offered != sum(totals.get(k, 0) for k in
            ("delivered_bits", "terminal_loss_bits", "in_system_bits_at_stop")):
        raise ValueError("bit conservation failed")
    if counts["DATA_DEADLINE_EXPIRED"]:
        raise ValueError("deadline expiration in deadline-free screen")

    hop_counts = Counter()
    for event in result["packet_events"]:
        if event["kind"] == "service_start" and event["stage"] == "isl":
            hop_counts[int(event["pid"])] += 1
    latency = [packets[str(pid)]["e2e_s"] for pid in result["deliveries"]]
    reorder = 0
    latest_emission = {}
    with gzip.open(out / "cohort.jsonl.gz", "wt", encoding="utf-8") as output:
        for row in rows:
            pid = int(row["packet_id"])
            record = dict(pid=pid, source=row["src_grid_id"], destination=row["dst_grid_id"],
                          bits=int(row["bits"]), fate=fates[pid],
                          isl_service_starts=hop_counts[pid], **packets[str(pid)])
            output.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    flow_by_pid = {int(r["packet_id"]): (r["src_grid_id"], r["dst_grid_id"]) for r in rows}
    for pid in sorted(result["deliveries"], key=lambda p: (
            packets[str(p)]["delivered_at"], packets[str(p)]["emitted_at"], int(p))):
        flow = flow_by_pid[int(pid)]
        emitted = packets[str(pid)]["emitted_at"]
        prior = latest_emission.get(flow, -1.)
        reorder += int(emitted < prior)
        latest_emission[flow] = max(prior, emitted)

    start, stop = (cfg["demand"][k] for k in ("emission_start_s", "emission_end_s"))
    windows = {"emission": [start, stop], **meta["phase_windows_s"]}
    if meta["migration"]["outage"]:
        outage = meta["migration"]["outage"]
        windows["outage"] = [outage["start_s"], outage["end_s"]]
    link_loads = _window_link_loads(result, windows)
    _json_write(out / "isl-service.json", link_loads)
    utilization = sorted(item["data_service_s"] / item["available_s"]
                         for item in link_loads["emission"].values() if item["available_s"] > 0)
    if queue.monitored_links:
        steady = (
            ((start, stop),) if meta.get("alternating_audit") is not None
            else ((2.0, 14.5), (16.0, 29.5)))
        _json_write(out / "isl-offered-pressure.json", queue.link_pressure(result, steady))
    actor = result.get("local_forward_adapter")
    if actor is not None:
        details = actor.get("stale_same_info", {})
        budgets = details.pop("packet_budgets", None)
        if budgets is not None:
            _json_write(out / "packet-routing-budget.json", budgets)

    failure_by_boundary = defaultdict(Counter)
    failure_hops = defaultdict(Counter)
    for pid, fate in fates.items():
        if fate == "DELIVERED":
            continue
        if packets[str(pid)]["admitted_at"] is None:
            boundary = "before_ingress"
        elif hop_counts[pid] <= 4:
            boundary = "after_ingress_0_to_4_isl_service_starts"
        else:
            boundary = "after_ingress_over_4_isl_service_starts"
        failure_by_boundary[boundary][fate] += 1
        if boundary != "before_ingress":
            depth = str(hop_counts[pid]) if hop_counts[pid] <= 4 else "over_4"
            failure_hops[depth][fate] += 1
    n = len(rows)
    work = pigou_study.compute_cohort_metrics(
        rows, result, nominal_hops=pigou_study._nominal_hops(cfg, rows),
        measurement_window_s=stop - start,
    )
    if work["pdr"] != counts["DELIVERED"] / n:
        raise ValueError("cohort metrics disagree on delivered packets")
    return {
        **{name: work[name] for name in (
            "pdr", "tx_goodput", "first_attempt_pdr", "delivered_bits_per_s",
            "actual_isl_service_bit_hops", "delivered_isl_bit_hops",
            "failed_isl_bit_hops", "censored_isl_bit_hops", "load_amplification",
            "load_amplification_reason", "nominal_zero_queue_isl_bit_hops",
            "nominal_reference_covered_packets", "retry_injection_amplification",
        )},
        "offered_packets": n, "offered_bits": offered,
        "delivery_ratio": counts["DELIVERED"] / n,
        "loss_ratio": totals["terminal_loss_bits"] / offered,
        "unfinished_ratio": counts["IN_SYSTEM_AT_STOP"] / n,
        "goodput_mbps": totals["delivered_bits"] / (stop - start) / 1e6,
        "delivered_p99_s": _pct(latency, 0.99),
        "delivered_mean_s": sum(latency) / len(latency) if latency else None,
        "isl_service_starts_per_offered": sum(hop_counts.values()) / n,
        "ever_congested_satellites": sorted(queue.affected_sats),
        "peak_congested_satellites": queue.peak_sats,
        "peak_directed_isl_data_util": max(utilization, default=None),
        "p95_directed_isl_data_util": _pct(utilization, 0.95),
        "admitted_packets": result["congestion_metrics"]["admitted_at_satellite_ingress_packets"],
        "od_delivery_reorder_count": reorder,
        "fate_counts": dict(counts),
        "failure_fates_by_boundary": failure_by_boundary,
        "failure_fates_by_isl_starts_after_ingress": failure_hops,
        "control_bits": result["control"]["bits"],
        "actor": actor,
        "natural_end": True,
        "conservation_ok": True,
    }


def _run(task):
    root, key, meta, policy, age, budget, seed = task
    started = time.monotonic()
    out = root / "cells" / key
    out.mkdir(parents=True, exist_ok=False)
    cfg = resolved_input(meta["config"], policy, age, budget, seed)
    cfg["outputs"]["out_dir"] = str(out)
    resolved = config.resolve_config(cfg)
    cfg = resolved["config"]
    manifest, trace, rows = compile_run_trace(resolved, str(out))
    if _sha256(Path(meta["trace_path"])) != meta["trace_sha256"]:
        raise ValueError("offered trace differs from frozen input")
    if any(row.get(field) is not None for row in rows
           for field in ("deadline_at_s", "research_deadline_at_s")):
        raise ValueError("stale-state screen requires a deadline-free cohort")
    if (cfg["demand"].get("retry") or {}).get("enabled"):
        raise ValueError("stale-state screen requires retries disabled")
    pressure = getattr(scenarios, "PRESSURE_GEOMETRY", {}).get(
        meta["scene"], {})
    critical = [pressure.get("primary", {}), *pressure.get("backup_shared_edges", ())]
    edges = [item["directed_edge"] for item in critical if item.get("directed_edge")]
    links = [f"isl:{a}:{b}" for a, b in edges]
    alternating = meta.get("alternating_audit") is not None
    queue = QueueExposure(
        cfg["links"]["isl_queue_bits"] * 0.7,
        monitored_links=links if meta["load"] == "overload" else (),
        window_s=(meta["alternating_audit"]["half_period_s"]
                  if alternating else 0.5),
        origin_s=(scenarios.EMISSION_START_S if alternating else 0.0),
    )
    result = kernel.run_simulation(resolved, rows, resource_sink=queue)
    summary = summarize(result, rows, cfg, out, queue, meta)
    summary.update(case=key, seed=seed, policy=policy,
                   requested_age_ms=age if policy != "sp" else None,
                   detour_budget=budget if policy != "sp" else None,
                   input_trace_sha256=meta["trace_sha256"],
                   compiled_trace_sha256=hashlib.sha256(trace).hexdigest(),
                   schedule_sha256=meta["trace_identity"]["schedule_sha256"],
                   elapsed_s=time.monotonic() - started)
    _json_write(out / "kernel-manifest.json", manifest)
    _json_write(out / "config.json", cfg)
    _json_write(out / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibration", "screen", "pressure", "p0-calibration",
        "p0-screen", "p0-randomization", "p0-alternating",
        "p0-alternating-stress", "p0-alternating-severe",
        "p0-alternating-buffer8", "p0-corridor-switch",
        "p0-corridor-switch-fast", "p0-corridor-switch-fast-mid",
        "p0-corridor-switch-fast-160",
        "p0-corridor-switch-fast-165",
        "p0-corridor-switch-fast-mid-buffer4",
        "p0-corridor-switch-fast-severe", "p0-corridor-switch-target20",
        "p0-corridor-switch-buffer1m6",
        "p0-corridor-switch-severe",
        "p0-corridor-switch-buffer16", "p0-corridor-switch-mid",
        "p0-strong-baselines", "p0-horizon-k"),
        required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--detour-budget", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--case", action="append", help="Restrict a probe to exact cell names")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8 or len(args.seeds) != len(set(args.seeds)):
        parser.error("use 1–8 workers and distinct seeds")
    root = Path(os.environ["TMPDIR"]).resolve().parent / "stale-state"
    root.mkdir(exist_ok=False)
    workloads = {}
    tasks = []
    for scene, load, seed, policy, age, budget in plan(args.stage, args.seeds, args.detour_budget):
        key = f"{scene}-{load}-s{seed}-{policy}-a{age}-h{budget}"
        if args.case and key not in args.case:
            continue
        label = (scene, load, seed)
        if label not in workloads:
            input_dir = root / "inputs" / f"{scene}-{load}-s{seed}"
            workloads[label] = scenarios.build(input_dir, seed=seed, scene=scene, load=load)
            _json_write(input_dir / "workload.json", workloads[label])
        tasks.append((root, key, workloads[label], policy, age, budget, seed))
    if not tasks or (args.case and {task[1] for task in tasks} != set(args.case)):
        parser.error("selected case does not exist in this stage")
    _json_write(root / "plan.json", {"stage": args.stage, "cells": [t[1] for t in tasks]})
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            summaries.append(row)
            print(row["case"], row["delivery_ratio"], row["delivered_p99_s"], flush=True)
    identity_by_case = {task[1]: task[2]["trace_sha256"] for task in tasks}
    compiled_by_input = defaultdict(set)
    for row in summaries:
        source = row["input_trace_sha256"]
        if identity_by_case[row["case"]] != source:
            raise ValueError("cell did not use its assigned demand trace")
        compiled_by_input[source].add(row["compiled_trace_sha256"])
    if any(len(hashes) != 1 for hashes in compiled_by_input.values()):
        raise ValueError("paired policies did not use identical compiled cohorts")
    _json_write(root / "summary.json", sorted(summaries, key=lambda row: row["case"]))


if __name__ == "__main__":
    main()
