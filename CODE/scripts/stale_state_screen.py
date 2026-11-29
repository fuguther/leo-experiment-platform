#!/usr/bin/env python3
"""Run paired stale-information routing diagnostics on the existing packet kernel."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.leo_sim import config, kernel
from CODE.leo_sim.batch import compile_run_trace
from CODE.scripts import stale_state_scenarios as scenarios
from CODE.scripts.overnight_m1m2 import _json_write, _pct, _sha256


def plan(stage, seeds):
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
                    yield scene, load, seed, policy, 50, 2
                if scene == "intersection" and load == "medium":
                    for age in (0, 50, 100):
                        for budget in (0, 2):
                            if (age, budget) != (50, 2):
                                yield scene, load, seed, "queue", age, budget


def resolved_input(raw, policy, age, budget, seed):
    cfg = deepcopy(raw)
    cfg["routing"].update(
        policy="hop",
        contract="C3",
        learning_enabled=False,
        ephemeris_egress_fallback=True,
    )
    cfg["control_plane"].update(
        enabled=True, vis_k=1, ttl_s=2.0, advertise_interval_s=scenarios.CONTROL_INTERVAL_S,
        advertisement_protocol_version=2,
    )
    cfg["execution"].update(max_events=12_000_000, available_capacity_interval_s=0.1)
    if policy != "sp":
        cfg["routing"]["policy"] = "hop"
        cfg["routing"]["local_forward_adapter"] = {
            "kind": "stale_state_screen", "observation_age_ms": age,
            "detour_budget": budget, "rule": policy, "seed": seed,
        }
    return cfg


class QueueExposure:
    """Active directed links whose waiting data reached 70% of buffer."""

    def __init__(self, limit):
        self.limit = limit
        self.busy_edges = set()
        self.by_sat = Counter()
        self.affected_sats = set()
        self.peak_sats = 0

    def append(self, row):
        if row[0] == "topology":
            current = row[2]
            for edge in tuple(self.busy_edges):
                if edge[2] not in current[edge[0]]:
                    self._update(edge, False)
            return
        _, sat, direction, peer, generation, retired, data_bits, *_ = row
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


def _window_link_loads(result, start, stop):
    """Use actual busy data-service time and sampled physical availability."""
    directed = {}
    for key, field in (("link_service_windows", "data_service_s"),
                       ("link_available_windows", "available_s")):
        for window in result[key]:
            if window["stage"] != "isl":
                continue
            overlap = min(stop, window["end"]) - max(start, window["start"])
            if overlap > 0:
                stats = directed.setdefault(window["link_id"],
                                            dict(data_service_s=0., available_s=0.))
                stats[field] += overlap
    return directed


def summarize(result, rows, cfg, out, queue):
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
    link_loads = _window_link_loads(result, start, stop)
    _json_write(out / "isl-service.json", link_loads)
    utilization = sorted(item["data_service_s"] / item["available_s"]
                         for item in link_loads.values() if item["available_s"] > 0)
    n = len(rows)
    return {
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
        "control_bits": result["control"]["bits"],
        "actor": result.get("local_forward_adapter"),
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
    for row in rows:
        deadline = row.get("deadline_at_s")
        if deadline is not None and deadline <= cfg["scenario"]["duration_s"]:
            raise ValueError("deadline cuts through the measurement/drain window")
    queue = QueueExposure(cfg["links"]["isl_queue_bits"] * 0.7)
    result = kernel.run_simulation(resolved, rows, resource_sink=queue)
    summary = summarize(result, rows, cfg, out, queue)
    summary.update(case=key, seed=seed, policy=policy,
                   requested_age_ms=age if policy != "sp" else None,
                   detour_budget=budget if policy != "sp" else None,
                   input_trace_sha256=meta["trace_sha256"],
                   compiled_trace_sha256=hashlib.sha256(trace).hexdigest(),
                   elapsed_s=time.monotonic() - started)
    _json_write(out / "kernel-manifest.json", manifest)
    _json_write(out / "config.json", cfg)
    _json_write(out / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibration", "screen"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--case", action="append", help="Restrict a probe to exact cell names")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8 or len(args.seeds) != len(set(args.seeds)):
        parser.error("use 1–8 workers and distinct seeds")
    root = Path(os.environ["TMPDIR"]).resolve().parent / "stale-state"
    root.mkdir(exist_ok=False)
    workloads = {}
    tasks = []
    for scene, load, seed, policy, age, budget in plan(args.stage, args.seeds):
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
    identities = {}
    for task in tasks:
        key = task[1]
        meta = task[2]
        identities[key] = meta["trace_sha256"]
    if any(identities[row["case"]] != row["input_trace_sha256"] for row in summaries):
        raise ValueError("paired cells used distinct demand traces")
    _json_write(root / "summary.json", sorted(summaries, key=lambda row: row["case"]))


if __name__ == "__main__":
    main()
