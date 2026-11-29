#!/usr/bin/env python3
"""Zero-training M1/M2 existence validation for four LEO routing directions.

This is an experiment driver, not a new simulator. Every data packet is served
by the existing discrete-event kernel and receipt writer. Exp-0 calibrates a
heavy-load operating point; Exp-1..4 only change routing information/selection
through auditable adapters, except for the explicit privileged oracle arms.

The command is intended for a T1 diagnostic/development run. It refuses to
train a learner and writes an aggregate summary plus raw per-run receipts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import gzip
import hashlib
import json
import math
import os

import numpy as np
from pathlib import Path
import statistics
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.leo_sim import config as leo_config  # noqa: E402
from CODE.leo_sim import kernel, model, receipt  # noqa: E402
from CODE.leo_sim.batch import compile_run_trace  # noqa: E402
from CODE.leo_sim.rl import local_forward  # noqa: E402
from CODE.scripts import build_three_phase_trace as tracegen  # noqa: E402
from CODE.scripts import pigou_study  # noqa: E402


SEEDS = (42, 43, 44)
PILOT_SEEDS = (42,)
SCENES = ("A", "B")
SCALE_LOADS = (0.6, 0.8, 1.0, 1.2, 1.4)
EXP0_BASE_MBPS = {"A": 900.0, "B": 500.0}
EXP0_MULTIPLIER = 2.2
TARGET_LOSS = 0.175
TARGET_LOSS_BAND = (0.10, 0.25)
WINDOW_S = 9.3

RETRY_OFF = {
    "enabled": False,
    "max_retries": 2,
    "retry_fraction": 0.65,
    "backoff_s": 0.240,
    "jitter_s": 0.0,
    "attempt_timeout_s": 0.240,
    "stop_reinject_at_s": 9.3,
    "discovery": "endpoint_timeout",
    "backoff_policy": "fixed",
    "deadline_policy": "endpoint_only",
}
RETRY_FIXED = {**RETRY_OFF, "enabled": True, "backoff_policy": "fixed"}
RETRY_EXP = {**RETRY_OFF, "enabled": True, "backoff_policy": "exponential"}


def _json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_root() -> Path:
    tmp = Path(os.environ.get("TMPDIR", "/tmp")).resolve()
    parent = tmp.parent if (tmp.parent / "run-manifest.json").is_file() else tmp
    return parent / "overnight-m1m2"


def _adapter(policy: str, **options):
    if policy == "sp":
        return None
    return options


def _policy_options(policy: str) -> dict:
    if policy == "sp":
        return {}
    common = {"kind": policy, "capture": False}
    if policy == "dyn_queue":
        return {**common, "kind": "dyn_queue_advertised", "queue_weight": 4.0,
                "hop_penalty": 0.5}
    if policy == "sector8":
        return {**common, "kind": "sector8_shadow", "queue_weight": 4.0,
                "hop_penalty": 0.5}
    if policy == "oracle_dest":
        return {**common, "kind": "oracle_dest_backpressure",
                "backpressure_gamma": 1.0, "queue_weight": 4.0,
                "hop_penalty": 0.5}
    if policy == "zero_aoi":
        return {**common, "kind": "oracle_zero_aoi", "queue_weight": 4.0,
                "hop_penalty": 0.5}
    if policy == "static_floop":
        return {**common, "kind": "static_floop", "queue_weight": 4.0,
                "hop_penalty": 0.5, "loop_weight": 1.0}
    if policy.startswith("ricci_"):
        beta = float(policy.split("_", 1)[1])
        return {**common, "kind": "ricci_flow", "queue_weight": 4.0,
                "hop_penalty": 0.5, "beta_ricci": beta}
    if policy == "trunk":
        return {**common, "kind": "trunk_reservation", "queue_weight": 4.0,
                "hop_penalty": 0.5, "trunk_threshold": 0.25}
    if policy == "threefeat":
        return {**common, "kind": "analytical_3feat", "queue_weight": 2.0,
                "hop_penalty": 0.75, "loop_weight": 1.0,
                "rconf_weight": 1.0, "z_u_weight": 1.0}
    if policy.startswith("ewma_"):
        alpha = float(policy.split("_", 1)[1])
        return {**common, "kind": "ewma_queue", "queue_weight": 4.0,
                "hop_penalty": 0.5, "ewma_alpha": alpha}
    if policy.startswith("deadband_"):
        deadband = float(policy.split("_", 1)[1])
        return {**common, "kind": "deadband_queue", "queue_weight": 4.0,
                "hop_penalty": 0.5, "deadband": deadband}
    if policy.startswith("hysteresis_"):
        dwell_ms = float(policy.split("_", 1)[1])
        return {**common, "kind": "hysteresis_queue", "queue_weight": 4.0,
                "hop_penalty": 0.5, "hysteresis_s": dwell_ms / 1000.0}
    raise ValueError(f"unknown policy {policy!r}")


def _traffic_id(spec: dict) -> str:
    fields = (
        spec["scene"], spec["seed"], spec["offered_mbps"], spec["multiplier"],
        spec["packet_bits"], spec["interval"], spec.get("duration_s", 11.5),
        int(bool(spec.get("corridor"))),
    )
    return "-".join(str(x).replace(".", "p") for x in fields)


def _arrival_id(spec: dict) -> str:
    """Identity of the packet stream, independent of control advertisement cadence."""
    fields = (
        spec["scene"], spec["seed"], spec["offered_mbps"], spec["multiplier"],
        spec["packet_bits"], spec.get("duration_s", 11.5),
        int(bool(spec.get("corridor"))),
    )
    return "-".join(str(x).replace(".", "p") for x in fields)


def _build_corridor_traffic(out_dir: Path, *, seed: int, offered_mbps: float,
                            packet_bits: int = 64_000,
                            interval: float = 0.05,
                            duration_s: float = 11.5) -> dict:
    """Build the 4A corridor-only workload over the full Scene-A topology."""
    spec = tracegen._scene_spec("A")
    spec = tracegen.replace(spec, packet_bits=packet_bits)
    sites = {site.name: site for site in spec.sites}
    route_names = (
        ("Beijing", "NewYork", 1.0), ("Tokyo", "NewYork", 1.0),
        ("Beijing", "London", 0.8), ("Tokyo", "London", 0.8),
        ("NewYork", "Beijing", 0.8), ("NewYork", "Tokyo", 0.8),
    )
    routes = tuple((a, b, w) for a, b, w in route_names)
    rows: list[dict] = []
    start, end = tracegen.EMISSION_WINDOW_S
    emission_end = min(end, duration_s - 2.0)
    background_count = tracegen._expected_packet_count(
        offered_mbps, packet_bits, emission_end - start)
    for at in tracegen._midpoint_times(background_count, start, emission_end):
        pid = len(rows) + 1
        src, dst = tracegen._choose_route(routes, seed=seed,
                                           stream="corridor-bg", index=pid)
        rows.append(tracegen._packet_row(
            packet_id=pid, emit_time_s=at, source=sites[src],
            destination=sites[dst], packet_bits=packet_bits,
            hard_deadline_s=spec.hard_deadline_s, layer="background"))
    pulse_start, pulse_end = tracegen.PULSE_WINDOW_S
    pulse_count = tracegen._expected_packet_count(
        offered_mbps * 0.25, packet_bits, pulse_end - pulse_start)
    for at in tracegen._midpoint_times(pulse_count, pulse_start, pulse_end):
        pid = len(rows) + 1
        src, dst = tracegen._choose_route(routes, seed=seed,
                                           stream="corridor-pulse", index=pid)
        rows.append(tracegen._packet_row(
            packet_id=pid, emit_time_s=at, source=sites[src],
            destination=sites[dst], packet_bits=packet_bits,
            hard_deadline_s=spec.hard_deadline_s, layer="pulse"))
    out_dir.mkdir(parents=True, exist_ok=False)
    trace_path = out_dir / tracegen.TRACE_FILENAME
    tracegen._write_trace(trace_path, rows)
    raw = tracegen._make_config(
        spec=spec, seed=seed, interval=interval, offered_mbps=offered_mbps,
        duration_s=duration_s, trace_path=trace_path,
        max_packets=len(rows))
    return {
        "config": raw, "trace_path": str(trace_path), "scene": "A",
        "seed": seed, "multiplier": 1.25, "interval": interval,
        "offered_mbps": offered_mbps, "packet_bits": packet_bits,
        "packet_count": len(rows), "trace_sha256": _sha256(trace_path),
        "mode": "corridor", "pulse_fraction": 0.25,
    }


def ensure_traffic(root: Path, spec: dict) -> dict:
    tid = _traffic_id(spec)
    folder = root / tid
    meta_path = folder / "traffic.json"
    if meta_path.is_file():
        cached = json.loads(meta_path.read_text())
        if _sha256(Path(cached["trace_path"])) != cached["trace_sha256"]:
            raise ValueError(f"cached trace hash mismatch: {cached['trace_path']}")
        return cached
    if spec.get("corridor"):
        meta = _build_corridor_traffic(
            folder, seed=int(spec["seed"]), offered_mbps=float(spec["offered_mbps"]),
            packet_bits=int(spec["packet_bits"]), interval=float(spec["interval"]),
            duration_s=float(spec.get("duration_s", 11.5)))
    else:
        meta = tracegen.build(
            folder, scene=spec["scene"], seed=int(spec["seed"]),
            multiplier=float(spec["multiplier"]),
            interval=float(spec["interval"]),
            offered_mbps=float(spec["offered_mbps"]),
            packet_bits=int(spec["packet_bits"]),
            duration_s=float(spec.get("duration_s", 11.5)))
        meta["packet_bits"] = int(spec["packet_bits"])
    duration = float(spec.get("duration_s", 11.5))
    meta["config"]["demand"]["emission_end_s"] = min(
        duration,
        max(float(meta["config"]["demand"]["emission_end_s"]),
            min(tracegen.PULSE_WINDOW_S[1], duration - 0.1)),
    )
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    serial = {
        "config": meta["config"], "trace_path": str(meta["trace_path"]),
        "scene": meta["scene"], "seed": meta["seed"],
        "multiplier": meta["multiplier"], "interval": meta["interval"],
        "offered_mbps": meta["offered_mbps"], "packet_bits": meta["packet_bits"],
        "packet_count": meta["packet_count"], "trace_sha256": meta["trace_sha256"],
        "duration_s": float(spec.get("duration_s", 11.5)),
        "mode": meta.get("mode", "full"), "pulse_fraction": meta.get("pulse_fraction"),
    }
    _json_write(meta_path, serial)
    return serial


def _pct(values, q):
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(math.ceil(q * len(vals))) - 1))
    return vals[idx]


def _successful_latency(result: dict, rows: list[dict], fates: dict) -> list[float]:
    emit = {int(r["packet_id"]): float(r["emit_time_s"]) for r in rows}
    return [
        float(item["delivered_at"]) - emit[int(pid)]
        for pid, item in result["deliveries"].items()
        if fates.get(int(pid)) == "DELIVERED" and int(pid) in emit
    ]


def _failure_sets(result: dict) -> set[int]:
    return {int(pid) for pid, fate in result["fates"].items()
            if fate not in ("DELIVERED", "IN_SYSTEM_AT_STOP")}


def _resource_queue_series(resources, sample_s=0.05):
    edges = defaultdict(list)
    for raw in resources:
        if not raw or raw[0] == "topology":
            continue
        at, sat, direction, peer, generation, retired, data_bits, ctrl_bits, *rest = raw
        key = (int(sat), int(peer))
        edges[key].append((float(at), float(data_bits + ctrl_bits)))
    series = {}
    for key, events in edges.items():
        events.sort()
        vals = []
        for at, q in events:
            vals.append((at, q))
        series[key] = vals
    return series


def _sample_edge_queues(resources, sample_s=0.05):
    series = _resource_queue_series(resources)
    horizon = max((evs[-1][0] for evs in series.values() if evs), default=0.0)
    out = []
    j = {k: 0 for k in series}
    last = {k: 0.0 for k in series}
    t = 0.0
    while t <= horizon + 1e-12:
        row = {}
        for key, events in series.items():
            idx = j[key]
            while idx < len(events) and events[idx][0] <= t + 1e-12:
                last[key] = events[idx][1]
                idx += 1
            j[key] = idx
            row[key] = last[key]
        out.append((t, row))
        t += sample_s
    return out


def _edge_weight(geometry, sat, peer, at, q_bits, rate_bps):
    propagation = model.propagation_delay_s(geometry.isl_range_km(sat, peer, at))
    return max(1e-6, propagation + float(q_bits) / max(1.0, rate_bps))


def _topology_at(result: dict, at: float):
    trace = result.get("topology_trace") or []
    best = None
    for item in trace:
        if float(item["at"]) <= at + 1e-12:
            best = item
        else:
            break
    return best


def curvature_diagnostic(result: dict, env: dict, *, sample_s=0.05):
    """Compute a 2-hop effective-resistance proxy and failure lead/lag."""
    sc = env["scenario"]
    geometry = model.Constellation(
        sc["num_satellites"], sc["num_planes"], sc["altitude_km"],
        sc["inclination_deg"], sc["min_elevation_deg"],
        max_isl_km=env["links"]["max_isl_km"],
        geometry_epoch_s=sc["geometry_epoch_s"])
    sampled = _sample_edge_queues(result.get("resources", []), sample_s)
    rate = float(env["links"]["isl_rate_mbps"]) * 1e6
    samples = []
    for at, queues in sampled:
        topo_snap = _topology_at(result, at)
        if topo_snap is None:
            continue
        topo = {
            int(sat): {str(d): int(peer) for d, peer in peers.items()}
            for sat, peers in topo_snap["peer_by_satellite"].items()
        }
        curvatures = {}
        for sat, neighbors in topo.items():
            for peer in neighbors.values():
                key = (sat, int(peer))
                if key not in queues:
                    continue
                weight = _edge_weight(geometry, sat, int(peer), at,
                                      queues[key], rate)
                # Two-hop induced graph around this directed edge.
                nodes = {sat, int(peer)}
                for n in (sat, int(peer)):
                    nodes.update(int(v) for v in topo.get(n, {}).values())
                index = {n: i for i, n in enumerate(sorted(nodes))}
                edges = {}
                for a in sorted(nodes):
                    for b in topo.get(a, {}).values():
                        b = int(b)
                        if b not in index:
                            continue
                        u, v = sorted((index[a], index[b]))
                        w = _edge_weight(geometry, a, b, at,
                                         queues.get((a, b), 0.0), rate)
                        edges[(u, v)] = min(w, edges.get((u, v), math.inf))
                u, v = sorted((index[sat], index[int(peer)]))
                without = local_forward._effective_resistance(
                    sorted(nodes), edges, u, v, excluded=(u, v))
                if not math.isfinite(without):
                    kappa = -1.0
                else:
                    kappa = (weight - without) / max(weight, without, 1e-9)
                curvatures[key] = float(kappa)
        vals = sorted(curvatures.values())
        cutoff = vals[max(0, int(math.ceil(0.15 * len(vals))) - 1)] if vals else math.inf
        top_cut = vals[max(0, int(math.ceil(0.20 * len(vals))) - 1)] if vals else math.inf
        samples.append({
            "at": float(at),
            "curvatures": curvatures,
            "negative15": {e for e, v in curvatures.items() if v <= cutoff},
            "most_negative20": {e for e, v in curvatures.items() if v <= top_cut},
        })

    # Only ISL admission failures have a unique participating edge family.
    # Deadline and access failures have mixed causal sites and are excluded
    # from the edge-attribution headline.
    failure_fates = {"ISL_QUEUE_OVERFLOW"}
    failures = [ev for ev in result.get("fate_events", [])
                if ev.get("fate") in failure_fates and ev.get("sat") is not None]
    failure_rows = []
    lead_values = []
    for ev in failures:
        at = float(ev["at"])
        prior = [s for s in samples if at - 0.300 <= s["at"] <= at + 1e-12]
        incident = set()
        snap = _topology_at(result, at)
        sat = int(ev["sat"])
        if snap is not None:
            peers = snap["peer_by_satellite"].get(str(sat), {})
            incident = {(sat, int(p)) for p in peers.values()}
        carrier = None
        for s in reversed(prior):
            hit = incident & s["negative15"]
            if hit:
                carrier = (s, hit)
                break
        failure_rows.append({
            "at": at, "sat": sat, "fate": ev["fate"],
            "carrier": bool(carrier),
            "lead_s": (None if carrier is None else at - carrier[0]["at"]),
        })
        if carrier is not None:
            lead_values.append(at - carrier[0]["at"])
    carrier_share = (sum(1 for r in failure_rows if r["carrier"]) /
                     len(failure_rows) if failure_rows else None)
    return {
        "schema": "overnight-ricci-proxy/v1",
        "sample_s": sample_s,
        "sample_count": len(samples),
        "failure_count": len(failure_rows),
        "negative_edge_failure_carrier_share": carrier_share,
        "median_lead_s": statistics.median(lead_values) if lead_values else None,
        "lead_fraction_ge_50ms": (sum(v >= 0.05 for v in lead_values) /
                                  len(lead_values) if lead_values else None),
        "failures": failure_rows,
    }


def queue_variance_diagnostic(result: dict, *, sample_s=0.05):
    sampled = _sample_edge_queues(result.get("resources", []), sample_s)
    by_edge = defaultdict(list)
    for _at, row in sampled:
        for key, value in row.items():
            by_edge[key].append(float(value))
    variances = {f"{k[0]}->{k[1]}": statistics.pvariance(v) if len(v) > 1 else 0.0
                 for k, v in by_edge.items()}
    lag1 = {}
    dominant = {}
    for key, values in by_edge.items():
        name = f"{key[0]}->{key[1]}"
        arr = list(map(float, values))
        if len(arr) < 3:
            lag1[name] = None
            dominant[name] = None
            continue
        mean = statistics.fmean(arr)
        denom = sum((v - mean) ** 2 for v in arr)
        numerator = sum((arr[i] - mean) * (arr[i - 1] - mean)
                        for i in range(1, len(arr)))
        lag1[name] = numerator / denom if denom else None
        spectrum = np.abs(np.fft.rfft(np.asarray(arr) - mean))
        if spectrum.size > 1:
            idx = 1 + int(np.argmax(spectrum[1:]))
            dominant[name] = idx / (len(arr) * sample_s)
        else:
            dominant[name] = None
    lag_vals = [v for v in lag1.values() if v is not None]
    freq_vals = [v for v in dominant.values() if v is not None]
    return {
        "mean_variance": statistics.fmean(variances.values()) if variances else None,
        "median_variance": statistics.median(variances.values()) if variances else None,
        "median_lag1_autocorrelation": (
            statistics.median(lag_vals) if lag_vals else None),
        "median_dominant_frequency_hz": (
            statistics.median(freq_vals) if freq_vals else None),
        "edge_variances": variances,
    }


def _policy_audit(result: dict) -> dict:
    return result.get("local_forward_adapter") or {}


def summarize_result(result: dict, rows: list[dict], env: dict, *,
                     exp: str, case_id: str, meta: dict, resources=None) -> dict:
    fates = {int(k): v for k, v in result.get("fates", {}).items()}
    delivered = sum(1 for v in fates.values() if v == "DELIVERED")
    counts = defaultdict(int)
    for fate in fates.values():
        counts[fate] += 1
    latencies = _successful_latency(result, rows, fates)
    offered = len(rows)
    overflow = sum(counts[k] for k in (
        "ISL_QUEUE_OVERFLOW", "ACCESS_QUEUE_OVERFLOW",
        "HOLDING_QUEUE_OVERFLOW"))
    timeout = counts["DATA_DEADLINE_EXPIRED"]
    measurement_start = float(env["demand"].get("emission_start_s") or 0.0)
    measurement_end = float(env["demand"].get("emission_end_s") or env["scenario"]["duration_s"])
    measurement_window = max(1e-9, measurement_end - measurement_start)
    try:
        nominal = pigou_study._nominal_hops(env, rows)
    except Exception:
        nominal = {"hops": None}
    legacy = pigou_study.compute_cohort_metrics(
        rows, result, nominal_hops=nominal,
        measurement_window_s=measurement_window)
    delivered = int(legacy["delivered_packets"])
    pdr = legacy["pdr"]
    loss = legacy["dropped_packets"] / offered if offered else None
    isl_attempts = int(legacy["hop_attempts_total"])
    policy_audit = _policy_audit(result)
    calls = int(policy_audit.get("diagnostic_calls", policy_audit.get("calls", 0)))
    flows = {(r["src_grid_id"], r["dst_grid_id"]) for r in rows}
    summary = {
        "case_id": case_id, "exp": exp, **meta,
        "policy": meta.get("policy_name", env["routing"]["policy"]),
        "retry": meta.get("retry"),
        "offered_packets": offered,
        "offered_bits": sum(int(r["bits"]) for r in rows),
        "delivered_packets": delivered,
        "delivery_ratio": pdr,
        "pdr": pdr,
        "tx_goodput": legacy["tx_goodput"],
        "first_attempt_pdr": legacy["first_attempt_pdr"],
        "first_attempt_tx_goodput": legacy["first_attempt_tx_goodput"],
        "dropped_packets": legacy["dropped_packets"],
        "censored_packets": legacy["censored_packets"],
        "unresolved_packets": legacy["unresolved_packets"],
        "deadline_miss_packets": legacy["deadline_miss_packets"],
        "loss_ratio": loss,
        "censored_ratio": (counts["IN_SYSTEM_AT_STOP"] / offered
                           if offered else None),
        "overflow_rate": overflow / offered if offered else None,
        "timeout_rate": timeout / offered if offered else None,
        "delivered_bits": legacy["delivered_bits"],
        "delivered_bits_per_s": legacy["delivered_bits_per_s"],
        "on_time_delivered_bits_per_s": legacy["on_time_delivered_bits_per_s"],
        "goodput_mbps": (None if legacy["delivered_bits_per_s"] is None
                         else legacy["delivered_bits_per_s"] / 1e6),
        "p50_latency_s": _pct(latencies, 0.50),
        "p95_latency_s": _pct(latencies, 0.95),
        "p99_latency_s": _pct(latencies, 0.99),
        "hir": ((isl_attempts / nominal["hops"])
                if nominal.get("hops") else None),
        "isl_attempt_count": isl_attempts,
        "actual_isl_service_bit_hops": legacy["actual_isl_service_bit_hops"],
        "actual_isl_service_hops_per_packet": legacy[
            "actual_isl_service_hops_per_packet"],
        "delivered_isl_bit_hops": legacy["delivered_isl_bit_hops"],
        "late_isl_bit_hops": legacy["late_isl_bit_hops"],
        "failed_isl_bit_hops": legacy["failed_isl_bit_hops"],
        "censored_isl_bit_hops": legacy["censored_isl_bit_hops"],
        "fate_counts": dict(sorted(counts.items())),
        "retry_reinjections": legacy["retry_reinjections"],
        "retry_injection_rate": legacy["retry_injection_rate"],
        "retry_injection_amplification": legacy[
            "retry_injection_amplification"],
        "load_amplification": legacy["load_amplification"],
        "load_amplification_reason": legacy["load_amplification_reason"],
        "nominal_zero_queue_isl_bit_hops": legacy[
            "nominal_zero_queue_isl_bit_hops"],
        "nominal_reference_covered_packets": legacy[
            "nominal_reference_covered_packets"],
        "nominal_reference_covered_bits": legacy[
            "nominal_reference_covered_bits"],
        "nominal_reference_missing_packets": legacy[
            "nominal_reference_missing_packets"],
        "nominal_reference_missing_bits": legacy[
            "nominal_reference_missing_bits"],
        "load_unit": legacy["load_unit"],
        "load_numerator": legacy["load_numerator"],
        "load_denominator": legacy["load_denominator"],
        "load_numerator_includes": legacy["load_numerator_includes"],
        "t_rec_onset_s": legacy.get("t_rec_onset_s"),
        "t_rec_clear_s": legacy.get("t_rec_clear_s"),
        "t_rec_right_censored": legacy.get("t_rec_right_censored"),
        "rgd_fraction_seconds": legacy.get("rgd_fraction_seconds"),
        "whr": legacy.get("whr"),
        "adapter_kind": policy_audit.get("kind"),
        "adapter_calls": calls,
        "detour_calls": int(policy_audit.get("detours", 0)),
        "detour_rate": (int(policy_audit.get("detours", 0)) / calls
                        if calls else None),
        "misroute_rate": (int(policy_audit.get("misroutes", 0)) / calls
                          if calls else None),
        "switch_count": int(policy_audit.get("switches", 0)),
        "path_switch_rate_per_flow_s": (
            int(policy_audit.get("switches", 0)) /
            max(1e-9, len(flows) * measurement_window)),
        "trace_sha256": meta.get("trace_sha256"),
        "source_trace_path": meta.get("trace_path"),
        "control_bits": result.get("control", {}).get("bits", {}),
        "natural_end": bool(result.get("natural_end")),
        "conservation_ok": bool(result.get("totals", {}).get("offered_bits")
                                == result.get("totals", {}).get("delivered_bits", 0)
                                + result.get("totals", {}).get("terminal_loss_bits", 0)
                                + result.get("totals", {}).get("in_system_bits_at_stop", 0)),
    }
    if resources is not None:
        summary["queue_variance"] = queue_variance_diagnostic(result)
    if exp == "exp2":
        summary["ricci"] = curvature_diagnostic(result, env)
    captured = policy_audit.get("decisions") or []
    if captured:
        detours = [d for d in captured
                   if d.get("shortest")
                   and d.get("action") not in set(d.get("shortest") or ())
                   and d.get("action") in set(d.get("legal") or ())]
        shortest = [d for d in captured
                    if d.get("action") in set(d.get("shortest") or ())
                    and len(d.get("legal", ())) > 1]
        def spaced(items):
            out = []
            for item in items:
                if all(abs(float(item["at"]) - float(old["at"])) >= 0.5 for old in out):
                    out.append(item)
                if len(out) >= 3:
                    break
            return out
        summary["sampled_detours"] = spaced(detours)
        summary["sampled_shortest"] = spaced(shortest)
    return summary


def _configure(raw: dict, meta: dict, policy: str, retry: dict, *,
               interval: float, capture: bool, resources: bool) -> dict:
    cfg = deepcopy(raw)
    cfg["routing"]["policy"] = "hop"
    cfg["routing"]["ephemeris_egress_fallback"] = True
    cfg["routing"]["contract"] = "C3"
    cfg["routing"]["learning_enabled"] = False
    cfg["control_plane"]["vis_k"] = 1
    cfg["control_plane"]["ttl_s"] = 2.0
    cfg["control_plane"]["advertise_interval_s"] = float(interval)
    cfg["control_plane"]["advertisement_protocol_version"] = 2
    cfg["time_alignment"] = {"enabled": False}
    cfg["learning"] = {"algorithm": "none"}
    retry_cfg = deepcopy(retry)
    retry_cfg["stop_reinject_at_s"] = min(
        float(retry_cfg["stop_reinject_at_s"]),
        max(0.0, float(cfg["scenario"]["duration_s"]) - 0.2),
    )
    cfg["demand"]["retry"] = retry_cfg
    cfg["execution"]["max_events"] = 50_000_000
    cfg["execution"]["available_capacity_interval_s"] = 1.0
    options = _policy_options(policy)
    if options:
        options["capture"] = bool(capture)
        cfg["routing"]["local_forward_adapter"] = options
    return cfg


_PRECOMMIT_FIELDS = (
    "t", "t_decision_start", "decision_id", "state_version",
    "pid", "src", "dst", "sat", "kind", "policy",
    "candidates", "own_queue_bits", "obs", "info_audit",
)


class _BranchSink:
    """Compact decision stream used for strict branch-point fingerprints."""

    def __init__(self):
        self.chain = hashlib.sha256(b"overnight-m1m2-branch/v1").hexdigest()
        self.fingerprints = {}
        self.actions = {}
        self.candidates = {}

    def append(self, row):
        decision_id = row.get("decision_id")
        if decision_id is None:
            return
        before = self.chain
        pre = {name: row.get(name) for name in _PRECOMMIT_FIELDS}
        pre_payload = json.dumps(
            pre, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, default=str).encode("utf-8")
        self.fingerprints[int(decision_id)] = hashlib.sha256(
            bytes.fromhex(before) + pre_payload).hexdigest()
        self.actions[int(decision_id)] = row.get("chosen")
        self.candidates[int(decision_id)] = tuple(row.get("candidates") or ())
        full_payload = json.dumps(
            row, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, default=str).encode("utf-8")
        self.chain = hashlib.sha256(
            bytes.fromhex(before) + full_payload).hexdigest()


def run_one(task: dict) -> dict:
    started = time.monotonic()
    run_dir = Path(task["run_dir"])
    if run_dir.exists():
        raise ValueError(f"run directory already exists: {run_dir}")
    sim = run_dir / "sim"
    sim.mkdir(parents=True)
    meta = json.loads((Path(task["traffic_dir"]) / "traffic.json").read_text())
    raw = _configure(deepcopy(meta["config"]), meta, task["policy"], task["retry"],
                     interval=float(task["interval"]), capture=bool(task.get("capture")),
                     resources=bool(task.get("resources")))
    raw["outputs"]["out_dir"] = str(sim)
    resolved = leo_config.resolve_config(raw)
    manifest, trace_bytes, rows = compile_run_trace(resolved, str(sim))
    resources = [] if task.get("resources") else None
    timeline = None
    # Decision IDs are needed only for compact counterfactual capture or a
    # forced replay. Ordinary mechanism runs must not pay the full truth-audit
    # cost merely to allocate IDs they never use.
    branch_sink = (_BranchSink()
                   if task.get("capture") or task.get("forced_actions")
                   else None)
    result = kernel.run_simulation(
        resolved, rows, resource_sink=resources, timeline_sink=timeline,
        decision_sink=branch_sink, forced_actions=task.get("forced_actions"))
    if task.get("forced_actions"):
        target = int(next(iter(task["forced_actions"])))
        expected = task.get("expected_branch_fingerprint")
        forced = next(iter(task["forced_actions"].values()))
        if branch_sink is None or branch_sink.fingerprints.get(target) != expected:
            raise ValueError(
                f"{task['case_id']} counterfactual branch mismatch at decision {target}")
        if branch_sink.actions.get(target) != forced:
            raise ValueError(
                f"{task['case_id']} forced action did not change decision {target}")
    totals = result.get("totals") or {}
    if not result.get("natural_end"):
        raise ValueError(f"{task['case_id']} did not end naturally: {result.get('error')}")
    if totals.get("offered_bits") != (
            totals.get("delivered_bits", 0) + totals.get("terminal_loss_bits", 0)
            + totals.get("in_system_bits_at_stop", 0)):
        raise ValueError(f"{task['case_id']} violated bit conservation: {totals}")
    # IN_SYSTEM_AT_STOP is a valid ledger fate, but it is reported separately
    # as censoring and never counted as a successful delivery.
    curvature_input = dict(result)
    curvature_input["resources"] = list(resources or [])
    summary_meta = dict(meta)
    summary_meta["policy_name"] = task["policy"]
    summary_meta["retry"] = task["retry"]
    summary_meta["traffic_id"] = task["traffic_id"]
    summary_meta["arrival_id"] = task["arrival_id"]
    summary = summarize_result(
        curvature_input, rows, resolved["config"], exp=task["exp"],
        case_id=task["case_id"], meta=summary_meta, resources=resources)
    summary.update(
        corridor=bool(task.get("traffic_spec", {}).get("corridor")),
        run_id=task["case_id"], run_dir=str(sim),
        config_sha256=resolved.get("sha256"),
        kernel_manifest_sha256=hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        offered_pid_sha256=hashlib.sha256(
            json.dumps([[int(r["packet_id"]), int(r["bits"])] for r in rows],
                       separators=(",", ":")).encode()).hexdigest(),
        elapsed_s=time.monotonic() - started,
        forced_actions=task.get("forced_actions"),
    )
    if task.get("failed_pids"):
        summary["failed_pids"] = sorted(_failure_sets(result))
    if branch_sink is not None:
        for key in ("sampled_detours", "sampled_shortest"):
            for sample in summary.get(key, []):
                did = sample.get("decision_id")
                if did is not None:
                    sample["branch_fingerprint"] = branch_sink.fingerprints.get(int(did))
    if task.get("forced_actions"):
        target = int(next(iter(task["forced_actions"])))
        summary["counterfactual_verification"] = {
            "target_decision_id": target,
            "branch_states_identical": True,
            "baseline_action": task.get("baseline_action"),
            "forced_action": next(iter(task["forced_actions"].values())),
            "action_changed": task.get("baseline_action") != next(iter(task["forced_actions"].values())),
        }
    _json_write(run_dir / "summary.json", summary)
    _json_write(run_dir / "resolved-config.json", resolved["config"])
    return summary


def _traffic_spec(*, scene, seed, offered_mbps, packet_bits, multiplier,
                  interval, duration_s=11.5, corridor=False) -> dict:
    return {
        "scene": scene, "seed": int(seed), "offered_mbps": float(offered_mbps),
        "packet_bits": int(packet_bits), "multiplier": float(multiplier),
        "interval": float(interval), "duration_s": float(duration_s),
        "corridor": bool(corridor),
    }


def _prepare(root: Path, traffic_specs: list[dict]) -> dict[str, Path]:
    paths = {}
    for spec in traffic_specs:
        tid = _traffic_id(spec)
        ensure_traffic(root / "traffic", spec)
        paths[tid] = root / "traffic" / tid
    return paths


def _execute(root: Path, cases: list[dict], traffic_specs: list[dict],
             workers: int) -> list[dict]:
    paths = _prepare(root, traffic_specs)
    tasks = []
    for case in cases:
        tid = case["traffic_id"]
        task = dict(case)
        task["traffic_dir"] = str(paths[tid])
        task["run_dir"] = str(root / "runs" / case["case_id"])
        tasks.append(task)
    out = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            row = future.result()
            out.append(row)
            print(f"[{len(out)}/{len(tasks)}] {task['case_id']} "
                  f"pdr={row.get('delivery_ratio')} detour={row.get('detour_rate')}",
                  flush=True)
    order = {case["case_id"]: i for i, case in enumerate(cases)}
    out.sort(key=lambda row: order[row["case_id"]])
    for arrival_id, group in _group(out, "arrival_id").items():
        traces = {r.get("trace_sha256") for r in group}
        pids = {r.get("offered_pid_sha256") for r in group}
        if len(traces) != 1 or len(pids) != 1:
            raise ValueError(f"shared-arrival invariant failed for {arrival_id}: "
                             f"traces={traces}, pid_sets={pids}")
    return out


def _case(exp, scene, seed, policy, load, *, multiplier, packet_bits,
          interval, retry, duration_s=11.5, corridor=False, capture=False,
          resources=False, case_id=None, forced_actions=None,
          failed_pids=False):
    traffic = _traffic_spec(
        scene=scene, seed=seed, offered_mbps=load, packet_bits=packet_bits,
        multiplier=multiplier, interval=interval, duration_s=duration_s,
        corridor=corridor)
    cid = case_id or (
        f"{exp}-{scene}-s{seed}-{policy}-l{load:g}-p{packet_bits//1000}k-"
        f"a{int(round(interval*1000))}")
    return {
        "case_id": cid, "exp": exp, "scene": scene, "seed": int(seed),
        "policy": policy, "interval": float(interval), "retry": deepcopy(retry),
        "traffic_id": _traffic_id(traffic),
        "arrival_id": _arrival_id(traffic), "traffic_spec": traffic,
        "capture": bool(capture), "resources": bool(resources),
        "forced_actions": forced_actions, "failed_pids": bool(failed_pids),
    }


def _group(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row.get(k) for k in keys)].append(row)
    return out


def _mean_metric(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.fmean(vals) if vals else None


def _mean_nested(rows, outer, inner):
    vals = [r[outer][inner] for r in rows
            if isinstance(r.get(outer), dict)
            and r[outer].get(inner) is not None]
    return statistics.fmean(vals) if vals else None


def _select_heavy(exp0: list[dict]) -> dict:
    result = {}
    for scene in SCENES:
        candidates = []
        for scale in SCALE_LOADS:
            load = EXP0_BASE_MBPS[scene] * scale
            cell = [r for r in exp0 if r["scene"] == scene
                    and abs(r["offered_mbps"] - load) < 1e-9
                    and r["policy"] == "sp"]
            if cell:
                candidates.append({
                    "scale": scale, "offered_mbps": load,
                    "mean_loss_ratio": _mean_metric(cell, "loss_ratio"),
                    "mean_overflow_rate": _mean_metric(cell, "overflow_rate"),
                    "mean_timeout_rate": _mean_metric(cell, "timeout_rate"),
                    "delivery_ratio": _mean_metric(cell, "delivery_ratio"),
                })
        eligible = [c for c in candidates
                    if TARGET_LOSS_BAND[0] <= float(c["mean_loss_ratio"] or 0)
                    <= TARGET_LOSS_BAND[1]]
        if eligible:
            chosen = min(eligible, key=lambda c: abs(c["mean_loss_ratio"] - TARGET_LOSS))
            status = "TARGET_BAND"
        else:
            chosen = max(candidates, key=lambda c: c["mean_loss_ratio"] or -1)
            status = "NO_TARGET_BAND"
        chosen["selection_status"] = status
        result[scene] = chosen
    return result


def _analysis(rows: list[dict], heavy: dict) -> dict:
    by = {}
    # Exp-1
    exp1 = [r for r in rows if r["exp"] == "exp1"]
    by_scene = _group(exp1, "scene")
    exp1_scene = {}
    for (scene,), vals in by_scene.items():
        bypol = {p: [r for r in vals if r["policy"] == p]
                 for p in ("sp", "dyn_queue", "sector8", "oracle_dest")}
        means = {p: _mean_metric(v, "delivery_ratio") for p, v in bypol.items()}
        loss = {p: _mean_metric(v, "loss_ratio") for p, v in bypol.items()}
        detour = _mean_metric(bypol["oracle_dest"], "detour_rate")
        delta_dyn = means["oracle_dest"] - means["dyn_queue"]
        delta_sp = means["oracle_dest"] - means["sp"]
        relative_dyn = (delta_dyn / means["dyn_queue"]
                        if means["dyn_queue"] else None)
        relative_sp = (delta_sp / means["sp"] if means["sp"] else None)
        loss_reduction_dyn = (
            (loss["dyn_queue"] - loss["oracle_dest"]) / loss["dyn_queue"]
            if loss["dyn_queue"] else None)
        loss_reduction_sp = (
            (loss["sp"] - loss["oracle_dest"]) / loss["sp"]
            if loss["sp"] else None)
        residual_sector = means["oracle_dest"] - means["sector8"]
        relative_sector = (residual_sector / means["sector8"]
                           if means["sector8"] else None)
        misroute = _mean_metric(bypol["oracle_dest"], "misroute_rate")
        exp1_scene[scene] = {
            "delivery_ratio": means,
            "delta_vs_dyn_queue": delta_dyn,
            "delta_vs_sp_hop": delta_sp,
            "relative_gain_vs_dyn_queue": relative_dyn,
            "relative_gain_vs_sp_hop": relative_sp,
            "relative_loss_reduction_vs_dyn_queue": loss_reduction_dyn,
            "relative_loss_reduction_vs_sp_hop": loss_reduction_sp,
            "oracle_detour_rate": detour,
            "oracle_misroute_rate": misroute,
            "residual_vs_sector8": residual_sector,
            "relative_residual_vs_sector8": relative_sector,
            "m1_pass": bool(
                ((relative_dyn or -1) >= 0.10 or (loss_reduction_dyn or -1) >= 0.30)
                and ((relative_sp or -1) >= 0.10 or (loss_reduction_sp or -1) >= 0.30)
                and (misroute or 0) >= 0.10),
            "m2_pass": bool((relative_sector or -1) >= 0.05),
        }
    by["exp1"] = {
        "scenes": exp1_scene,
        "verdict": ("PASS" if exp1_scene and all(
            v["m1_pass"] and v["m2_pass"] for v in exp1_scene.values()) else "KILL"),
    }

    # Exp-2
    exp2 = [r for r in rows if r["exp"] == "exp2"]
    exp2_scene = {}
    for (scene,), vals in _group(exp2, "scene").items():
        bypol = defaultdict(list)
        for r in vals:
            bypol[r["policy"]].append(r)
        carrier = _mean_metric(bypol["sp"] + bypol["dyn_queue"],
                               "ricci") if False else None
        ricci_stats = [r["ricci"] for r in bypol["sp"] + bypol["dyn_queue"]
                       if r.get("ricci")]
        carrier_share = statistics.fmean(
            [x["negative_edge_failure_carrier_share"] for x in ricci_stats
             if x.get("negative_edge_failure_carrier_share") is not None]
        ) if any(x.get("negative_edge_failure_carrier_share") is not None
                 for x in ricci_stats) else None
        lead_frac = statistics.fmean(
            [x["lead_fraction_ge_50ms"] for x in ricci_stats
             if x.get("lead_fraction_ge_50ms") is not None]
        ) if any(x.get("lead_fraction_ge_50ms") is not None
                 for x in ricci_stats) else None
        median_lead = statistics.fmean(
            [x["median_lead_s"] for x in ricci_stats
             if x.get("median_lead_s") is not None]
        ) if any(x.get("median_lead_s") is not None for x in ricci_stats) else None
        pdr = {p: _mean_metric(v, "delivery_ratio") for p, v in bypol.items()}
        ricci_best = max((p for p in pdr if p.startswith("ricci_")),
                         key=lambda p: pdr[p] if pdr[p] is not None else -math.inf,
                         default=None)
        m1 = bool((carrier_share or 0) >= 0.50 and (lead_frac or 0) >= 0.50)
        exp2_scene[scene] = {
            "negative_edge_failure_carrier_share": carrier_share,
            "lead_fraction_ge_50ms": lead_frac,
            "median_lead_s": median_lead,
            "delivery_ratio_by_policy": pdr,
            "best_ricci_policy": ricci_best,
            "delta_ricci_vs_static_floop": (
                pdr[ricci_best] - pdr["static_floop"]
                if ricci_best and pdr.get("static_floop") is not None else None),
            "m1_warning_pass": m1,
        }
    by["exp2"] = {
        "scenes": exp2_scene,
        "verdict": ("DIAGNOSTIC_PROXY_ONLY"),
        "kill_condition_observed": bool(exp2_scene and all(
            not v["m1_warning_pass"] for v in exp2_scene.values())),
        "semantic_limit": ("effective-resistance curvature proxy; not a frozen "
                           "Ollivier-Ricci definition"),
    }

    # Exp-3
    exp3 = [r for r in rows if r["exp"] == "exp3_main"]
    main_compare = {}
    for (scene, packet_bits), vals in _group(exp3, "scene", "packet_bits").items():
        bykey = defaultdict(list)
        for r in vals:
            bykey[(r["policy"], bool(r["retry"]["enabled"]),
                   r["retry"].get("backoff_policy"))].append(r)
        retry_dyn = bykey.get(("dyn_queue", True, "exponential"), [])
        retry_sp = bykey.get(("sp", True, "exponential"), [])
        off_dyn = bykey.get(("dyn_queue", False, "fixed"), [])
        off_sp = bykey.get(("sp", False, "fixed"), [])
        dyn_gp = _mean_metric(retry_dyn, "goodput_mbps")
        sp_gp = _mean_metric(retry_sp, "goodput_mbps")
        off_dyn_gp = _mean_metric(off_dyn, "goodput_mbps")
        off_sp_gp = _mean_metric(off_sp, "goodput_mbps")
        deficit = (sp_gp - dyn_gp) / sp_gp if sp_gp and dyn_gp is not None else None
        off_deficit = ((off_sp_gp - off_dyn_gp) / off_sp_gp
                       if off_sp_gp and off_dyn_gp is not None else None)
        per_seed = {}
        for seed in SEEDS:
            d = next((r for r in retry_dyn if r["seed"] == seed), None)
            srow = next((r for r in retry_sp if r["seed"] == seed), None)
            if d and srow and srow.get("goodput_mbps"):
                per_seed[str(seed)] = (
                    srow["goodput_mbps"] - d["goodput_mbps"]
                ) / srow["goodput_mbps"]
        main_compare[f"{scene}-{packet_bits}"] = {
            "dyn_vs_sp_goodput_deficit_retry_on": deficit,
            "dyn_vs_sp_goodput_deficit_retry_off": off_deficit,
            "retry_interaction": ((deficit - off_deficit)
                                  if deficit is not None and off_deficit is not None
                                  else None),
            "per_seed_deficit_retry_on": per_seed,
            "dyn_mean_recovery_onset_s": _mean_metric(retry_dyn, "t_rec_onset_s"),
            "sp_mean_recovery_onset_s": _mean_metric(retry_sp, "t_rec_onset_s"),
            "dyn_load_amplification": _mean_metric(retry_dyn, "load_amplification"),
            "sp_load_amplification": _mean_metric(retry_sp, "load_amplification"),
        }
    cf = [r for r in rows if r["exp"] == "exp3_cf"]
    causal = {}
    for kind in ("sampled_detours", "sampled_shortest"):
        vals = [int(r.get("net_extra_failures_if_detour") or 0)
                for r in cf if r.get("sample_kind") == kind]
        causal[kind] = {
            "replays": len(vals),
            "net_extra_failures": sum(vals),
            "mean_net_extra_failures": statistics.fmean(vals) if vals else None,
        }
    m2 = [r for r in rows if r["exp"] == "exp3_m2"]
    m2_cells = {}
    for (multiplier, interval), vals in _group(m2, "multiplier", "interval").items():
        bypol = defaultdict(list)
        for r in vals:
            bypol[r["policy"]].append(r)
        cell = {}
        for policy in ("sp", "dyn_queue", "trunk", "threefeat"):
            cell[policy] = {
                "delivery_ratio": _mean_metric(bypol[policy], "delivery_ratio"),
                "goodput_mbps": _mean_metric(bypol[policy], "goodput_mbps"),
                "load_amplification": _mean_metric(bypol[policy], "load_amplification"),
                "p99_latency_s": _mean_metric(bypol[policy], "p99_latency_s"),
            }
        m2_cells[f"m{multiplier:g}-a{int(round(interval * 1000))}"] = cell
    static_dominance = {}
    for policy in ("trunk", "threefeat"):
        wins = []
        for cell in m2_cells.values():
            dyn = cell["dyn_queue"]
            val = cell[policy]
            wins.append(
                val["delivery_ratio"] is not None and dyn["delivery_ratio"] is not None
                and val["delivery_ratio"] >= dyn["delivery_ratio"]
                and val["load_amplification"] is not None
                and dyn["load_amplification"] is not None
                and val["load_amplification"] <= dyn["load_amplification"])
        static_dominance[policy] = (sum(wins), len(wins))
    perf_main = [v for key, v in main_compare.items() if key.endswith("-64000")]
    perf_pass = any((v["dyn_vs_sp_goodput_deficit_retry_on"] or -1) >= 0.05
                    and (v["retry_interaction"] or -1) > 0 for v in perf_main)
    causal_pass = ((causal["sampled_detours"]["mean_net_extra_failures"] or 0)
                   > (causal["sampled_shortest"]["mean_net_extra_failures"] or 0)
                   and causal["sampled_detours"]["replays"] > 0)
    m2_cannot_cross_fit = not any(wins == total and total > 0
                                  for wins, total in static_dominance.values())
    by["exp3"] = {
        "main": main_compare,
        "counterfactual": causal,
        "m2_cells": m2_cells,
        "m2_static_dominance": static_dominance,
        "m1_performance_pass": bool(perf_pass),
        "m1_causal_pass": bool(causal_pass),
        "m2_cannot_cross_fit": bool(m2_cannot_cross_fit),
        "verdict": ("PASS" if perf_pass and causal_pass and m2_cannot_cross_fit
                    else "KILL"),
        "semantic_limit": ("source-side attempt clock; no ACK/RTT/PTO/reassembly/"
                           "duplicate-suppression stack"),
    }

    # Exp-4
    exp4 = [r for r in rows if r["exp"] == "exp4"]
    exp4_groups = {}
    static_capture = defaultdict(list)
    for (corridor, scene, interval), vals in _group(exp4, "corridor", "scene", "interval").items():
        bypol = defaultdict(list)
        for r in vals:
            bypol[r["policy"]].append(r)
        oracle = bypol.get("zero_aoi", [])
        dyn = bypol.get("dyn_queue", [])
        ov = (_mean_nested(oracle, "queue_variance", "mean_variance")
              if oracle else None)
        dv = (_mean_nested(dyn, "queue_variance", "mean_variance")
              if dyn else None)
        var_ratio = dv / ov if ov and dv is not None else None
        oracle_p99 = _mean_metric(oracle, "p99_latency_s")
        dyn_p99 = _mean_metric(dyn, "p99_latency_s")
        p99_ratio = dyn_p99 / oracle_p99 if oracle_p99 and dyn_p99 is not None else None
        oracle_pdr = _mean_metric(oracle, "delivery_ratio")
        dyn_pdr = _mean_metric(dyn, "delivery_ratio")
        delivery_ratio_gap = (oracle_pdr / dyn_pdr
                              if oracle_pdr is not None and dyn_pdr else None)
        static_policies = [p for p in bypol
                           if p.startswith(("ewma_", "deadband_", "hysteresis_"))]
        statics = {}
        for policy in static_policies:
            pdr = _mean_metric(bypol[policy], "delivery_ratio")
            gain = ((pdr - dyn_pdr) / (oracle_pdr - dyn_pdr)
                    if pdr is not None and oracle_pdr is not None
                    and dyn_pdr is not None and oracle_pdr > dyn_pdr else None)
            statics[policy] = {
                "delivery_ratio": pdr,
                "oracle_gain_capture": gain,
                "path_switch_rate_per_flow_s": _mean_metric(
                    bypol[policy], "path_switch_rate_per_flow_s"),
            }
            if gain is not None:
                static_capture[policy].append(gain)
        best_static = max(statics, key=lambda p: statics[p]["delivery_ratio"]
                          if statics[p]["delivery_ratio"] is not None else -1,
                          default=None)
        key = f"{'4a' if corridor else '4b'}-{scene}-a{int(round(interval * 1000))}"
        exp4_groups[key] = {
            "queue_variance_ratio_dyn_vs_zero_aoi": var_ratio,
            "p99_ratio_dyn_vs_zero_aoi": p99_ratio,
            "dyn_delivery_ratio": dyn_pdr,
            "zero_aoi_delivery_ratio": oracle_pdr,
            "dyn_switch_rate_per_flow_s": _mean_metric(
                dyn, "path_switch_rate_per_flow_s"),
            "delivery_ratio_gap_zero_aoi_over_dyn": delivery_ratio_gap,
            "statically_damped": statics,
            "best_static_policy": best_static,
            "m1_oscillation_pass": bool(
                (var_ratio or 0) >= 1.5
                and ((p99_ratio or 0) >= 1.15
                     or (delivery_ratio_gap or 0) >= 1.15)),
        }
    cross_fit = {
        policy: {
            "cells": len(vals),
            "min_oracle_gain_capture": min(vals) if vals else None,
            "mean_oracle_gain_capture": statistics.fmean(vals) if vals else None,
            "cross_workload_90pct": bool(vals and min(vals) >= 0.90),
        }
        for policy, vals in static_capture.items()
    }
    exp4_required = (len(exp4_groups) // 2 + 1) if exp4_groups else 1
    m1_exp4 = bool(
        exp4_groups
        and sum(v["m1_oscillation_pass"] for v in exp4_groups.values())
        >= exp4_required)
    m2_static_covers = any(
        item["cross_workload_90pct"] for item in cross_fit.values())
    by["exp4"] = {
        "groups": exp4_groups,
        "static_cross_fit": cross_fit,
        "m1_phenomenon_pass": m1_exp4,
        "m2_single_static_covers_all": m2_static_covers,
        "verdict": ("PASS" if m1_exp4 and not m2_static_covers else "KILL"),
    }
    by["heavy_load"] = heavy
    return by


def build_cases(root: Path) -> tuple[list[dict], list[dict]]:
    cases = []
    traffic = []
    # Exp-0: three seeds at every load; full shared traces.
    for scene in SCENES:
        for scale in SCALE_LOADS:
            load = EXP0_BASE_MBPS[scene] * scale
            for seed in PILOT_SEEDS:
                for policy in ("sp", "dyn_queue"):
                    c = _case(
                        "exp0", scene, seed, policy, load,
                        multiplier=EXP0_MULTIPLIER, packet_bits=64_000,
                        interval=0.05, retry=RETRY_OFF, duration_s=4.0,
                        case_id=(f"exp0-{scene}-s{seed}-{policy}-"
                                 f"x{str(scale).replace('.', 'p')}"),
                        resources=False)
                    cases.append(c); traffic.append(c["traffic_spec"])
    return cases, traffic


def _load_prior_rows(path: Path | None) -> list[dict]:
    if path is None:
        return []
    root = path.resolve()
    rows = []
    seen = set()
    for name in ("exp1.json", "exp2.json", "exp3-main.json",
                 "exp3-counterfactual.json", "exp3-m2.json", "exp4.json"):
        file = root / name
        if not file.is_file():
            continue
        data = json.loads(file.read_text())
        for row in data:
            cid = row.get("case_id")
            if cid and cid not in seen:
                rows.append(row)
                seen.add(cid)
    for file in sorted((root / "runs").glob("*/summary.json")):
        row = json.loads(file.read_text())
        cid = row.get("case_id")
        if cid and cid not in seen:
            rows.append(row)
            seen.add(cid)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--stage", choices=("all", "exp0", "exp1", "exp2", "exp3", "exp4"),
                        default="all")
    parser.add_argument("--skip-exp0", action="store_true")
    parser.add_argument("--heavy-a", type=float)
    parser.add_argument("--heavy-b", type=float)
    parser.add_argument("--resume-root", type=Path, action="append", default=[])
    parser.add_argument("--exp4-corridor-only", action="store_true")
    args = parser.parse_args(argv)
    root = (args.root or _run_root()).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"experiment root must be absent or empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    resume_paths = list(args.resume_root)
    if os.environ.get("T1_INPUT_PRIOR_RUN"):
        resume_paths.append(Path(os.environ["T1_INPUT_PRIOR_RUN"]))
    prior_rows = []
    seen_prior = set()
    for resume_path in resume_paths:
        for row in _load_prior_rows(resume_path):
            cid = row.get("case_id")
            if cid and cid not in seen_prior:
                prior_rows.append(row)
                seen_prior.add(cid)
    prior_by_id = {r["case_id"]: r for r in prior_rows if r.get("case_id")}

    def execute_cases(cases):
        new_cases = [c for c in cases if c["case_id"] not in prior_by_id]
        new_rows = (_execute(root, new_cases,
                             [c["traffic_spec"] for c in new_cases], args.workers)
                    if new_cases else [])
        new_by_id = {r["case_id"]: r for r in new_rows}
        for row in new_rows:
            prior_by_id[row["case_id"]] = row
        missing = [c["case_id"] for c in cases
                   if c["case_id"] not in prior_by_id]
        if missing:
            raise ValueError(f"resume did not produce cases: {missing[:5]}")
        return [prior_by_id[c["case_id"]] for c in cases]

    started = time.time()
    cases, traffic = build_cases(root)
    if args.skip_exp0:
        if args.stage == "exp0" or args.heavy_a is None or args.heavy_b is None:
            raise ValueError("--skip-exp0 requires --heavy-a and --heavy-b and a later stage")
        heavy = {
            "A": {"offered_mbps": float(args.heavy_a),
                  "selection_status": "FROZEN_FROM_PRIOR_EXP0_RUN"},
            "B": {"offered_mbps": float(args.heavy_b),
                  "selection_status": "FROZEN_FROM_PRIOR_EXP0_RUN"},
        }
        exp0 = []
        for scene in SCENES:
            for seed in SEEDS:
                # Confirm the frozen load with SP-Hop only. Dyn-Queue at the
                # same point is measured three times immediately in Exp-1; a
                # duplicate confirmation batch would only consume VM time.
                for policy in ("sp",):
                    exp0.append(_case(
                        "exp0_confirm", scene, seed, policy,
                        heavy[scene]["offered_mbps"],
                        multiplier=EXP0_MULTIPLIER, packet_bits=64_000,
                        interval=0.05, retry=RETRY_OFF, duration_s=4.0,
                        case_id=f"exp0-confirm-{scene}-s{seed}-{policy}"))
        exp0 = execute_cases(exp0)
    else:
        # Execute Exp-0 first so later loads are frozen from data, not preference.
        exp0_cases = [c for c in cases if c["exp"] == "exp0"]
        exp0 = execute_cases(exp0_cases)
        heavy = _select_heavy(exp0)
        confirm = []
        for scene in SCENES:
            load = heavy[scene]["offered_mbps"]
            for seed in SEEDS:
                if seed == PILOT_SEEDS[0]:
                    continue
                for policy in ("sp", "dyn_queue"):
                    confirm.append(_case(
                        "exp0_confirm", scene, seed, policy, load,
                        multiplier=EXP0_MULTIPLIER, packet_bits=64_000,
                        interval=0.05, retry=RETRY_OFF, duration_s=4.0,
                        case_id=f"exp0-confirm-{scene}-s{seed}-{policy}"))
        if confirm:
            exp0.extend(execute_cases(confirm))
    all_rows = list(exp0)
    with (root / "exp0.jsonl").open("w", encoding="utf-8") as fh:
        for row in exp0:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    if args.stage in ("all", "exp1"):
        exp1 = []
        for scene in SCENES:
            load = heavy[scene]["offered_mbps"]
            for seed in SEEDS:
                for policy in ("sp", "dyn_queue", "sector8", "oracle_dest"):
                    exp1.append(_case(
                        "exp1", scene, seed, policy, load,
                        multiplier=EXP0_MULTIPLIER, packet_bits=64_000,
                        interval=0.05, retry=RETRY_OFF, duration_s=4.0,
                        resources=False))
        rows = execute_cases(exp1)
        all_rows.extend(rows)
        _json_write(root / "exp1.json", rows)

    if args.stage in ("all", "exp2"):
        exp2 = []
        policies = ("sp", "dyn_queue", "static_floop",
                    "ricci_0.5", "ricci_1.0", "ricci_2.0", "ricci_4.0")
        for scene in SCENES:
            load = heavy[scene]["offered_mbps"]
            for seed in SEEDS:
                for policy in policies:
                    exp2.append(_case(
                        "exp2", scene, seed, policy, load,
                        multiplier=EXP0_MULTIPLIER, packet_bits=64_000,
                        interval=0.05, retry=RETRY_OFF, duration_s=4.0,
                        resources=True,
                        case_id=(f"exp2-{scene}-s{seed}-{policy}-"
                                 f"b{str(policy).replace('.', 'p')}")))
        rows = execute_cases(exp2)
        all_rows.extend(rows)
        _json_write(root / "exp2.json", rows)

    if args.stage in ("all", "exp3"):
        load = heavy["A"]["offered_mbps"]
        exp3 = []
        for seed in SEEDS:
            for packet_bits, packet_load, packet_multiplier in (
                    (64_000, load, EXP0_MULTIPLIER),
                    (12_000, min(load, 250.0), 1.0)):
                for policy in ("sp", "dyn_queue"):
                    retries = (("off", RETRY_OFF), ("fixed", RETRY_FIXED),
                               ("exp", RETRY_EXP)) if packet_bits == 64_000 else (
                                   ("off", RETRY_OFF), ("exp", RETRY_EXP))
                    for retry_name, retry in retries:
                        exp3.append(_case(
                            "exp3_main", "A", seed, policy, packet_load,
                            multiplier=packet_multiplier, packet_bits=packet_bits,
                            interval=0.05, retry=retry, duration_s=11.5,
                            case_id=(f"exp3-main-s{seed}-{policy}-"
                                     f"p{packet_bits//1000}k-r{retry_name}"),
                            capture=(policy == "dyn_queue" and retry_name == "exp"),
                            failed_pids=(policy == "dyn_queue" and retry_name == "exp")))
        rows = execute_cases(exp3)
        all_rows.extend(rows)
        _json_write(root / "exp3-main.json", rows)

        # 3B: direct one-action counterfactual replay on detour and shortest
        # controls. This is more expensive but avoids claiming a proxy.
        causal_rows = []
        for base in [r for r in rows if r["policy"] == "dyn_queue"
                     and bool(r["retry"]["enabled"])
                     and int(r["packet_bits"]) == 12_000]:
            for kind in ("sampled_detours", "sampled_shortest"):
                for idx, decision in enumerate((base.get(kind) or [])[:3]):
                    if kind == "sampled_detours":
                        alternatives = [d for d in decision.get("shortest", [])
                                        if d in decision.get("legal", ())
                                        and d != decision["action"]]
                    else:
                        alternatives = [d for d in decision.get("legal", [])
                                        if d != decision["action"]]
                    if not alternatives:
                        continue
                    forced = {int(decision["decision_id"]): alternatives[0]}
                    cid = f"exp3-cf-s{base['seed']}-{kind}-{idx}"
                    cf_load = float(base["offered_mbps"])
                    cf_multiplier = float(base["multiplier"])
                    cf = _case(
                        "exp3_cf", "A", base["seed"], "dyn_queue", cf_load,
                        multiplier=cf_multiplier, packet_bits=12_000,
                        interval=0.05, retry=RETRY_EXP, duration_s=11.5,
                        case_id=cid,
                        forced_actions=forced, failed_pids=True, capture=False)
                    cf["expected_branch_fingerprint"] = decision["branch_fingerprint"]
                    cf["baseline_action"] = decision["action"]
                    causal_rows.append((cf, base, kind, decision))
        if causal_rows:
            cf_cases = [item[0] for item in causal_rows]
            cf_rows = execute_cases(cf_cases)
            by_id = {r["case_id"]: r for r in cf_rows}
            for cf, base, kind, decision in causal_rows:
                got = by_id[cf["case_id"]]
                base_failed = set(base.get("failed_pids") or [])
                cf_failed = set(got.get("failed_pids") or [])
                got.update({
                    "baseline_case_id": base["case_id"],
                    "sample_kind": kind,
                    "sampled_decision": decision,
                    "net_extra_failures_if_detour": len(base_failed - cf_failed)
                    - len(cf_failed - base_failed),
                })
            all_rows.extend(cf_rows)
            _json_write(root / "exp3-counterfactual.json", cf_rows)

        # Exp-3 M2: burst x AoI sensitivity for zero-signal heuristics.
        m2 = []
        # The 12 kbit arm is packet-budget matched rather than pretending to
        # preserve the 64 kbit offered load exactly.
        m2_load = min(load, 250.0)
        for multiplier in (1.0, 1.6):
            for interval in (0.010, 0.050, 0.100):
                for policy in ("sp", "dyn_queue", "trunk", "threefeat"):
                    for seed in SEEDS:
                        m2.append(_case(
                            "exp3_m2", "A", seed, policy, m2_load,
                            multiplier=multiplier, packet_bits=12_000,
                            interval=interval, retry=RETRY_EXP, duration_s=6.0,
                            case_id=(f"exp3-m2-s{seed}-m{str(multiplier).replace('.', 'p')}-"
                                     f"a{int(interval*1000)}-{policy}")))
        rows2 = execute_cases(m2)
        all_rows.extend(rows2)
        _json_write(root / "exp3-m2.json", rows2)

    if args.stage in ("all", "exp4"):
        exp4 = []
        policies = ("zero_aoi", "sp", "dyn_queue", "ewma_0.3",
                    "deadband_0.10", "hysteresis_100")
        for corridor in ((True,) if args.exp4_corridor_only else (False, True)):
            scene = "A"
            load = heavy["A"]["offered_mbps"]
            for interval in (0.010, 0.050, 0.100):
                for policy in policies:
                    for seed in SEEDS:
                        tag = "4a" if corridor else "4b"
                        exp4.append(_case(
                            "exp4", scene, seed, policy, load,
                            multiplier=EXP0_MULTIPLIER if not corridor else 1.25,
                            packet_bits=64_000, interval=interval,
                            retry=RETRY_OFF, duration_s=6.0, corridor=corridor,
                            resources=True,
                            case_id=(f"exp4-{tag}-s{seed}-a{int(interval*1000)}-{policy}")))
        rows = execute_cases(exp4)
        all_rows.extend(rows)
        _json_write(root / "exp4.json", rows)

    for arrival_id, group in _group(all_rows, "arrival_id").items():
        traces = {r.get("trace_sha256") for r in group}
        pids = {r.get("offered_pid_sha256") for r in group}
        if len(traces) != 1 or len(pids) != 1:
            raise ValueError(f"final shared-arrival invariant failed for {arrival_id}")
    analysis = _analysis(all_rows, heavy)
    analysis["elapsed_s"] = time.time() - started
    analysis["seed_count"] = len(SEEDS)
    analysis["zero_training"] = True
    _json_write(root / "analysis.json", analysis)
    with (root / "raw_results.jsonl").open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with (root / "raw_results.csv").open("w", encoding="utf-8", newline="") as fh:
        fields = ["exp", "case_id", "scene", "seed", "policy", "offered_mbps",
                  "packet_bits", "interval", "delivery_ratio", "loss_ratio",
                  "censored_ratio", "overflow_rate", "timeout_rate",
                  "goodput_mbps", "p95_latency_s",
                  "p99_latency_s", "hir", "detour_rate", "switch_count",
                  "path_switch_rate_per_flow_s", "load_amplification"]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)
    lines = [
        "# Overnight M1/M2 Summary",
        "",
        f"- Generated: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
        f"- Seeds: {', '.join(map(str, SEEDS))}",
        f"- Training: none",
        f"- Heavy-load calibration: {json.dumps(heavy, sort_keys=True)}",
        "",
        "| Experiment | M1 evidence | M2 evidence | Verdict |",
        "|---|---|---|---|",
    ]
    e1 = analysis["exp1"]
    e2 = analysis["exp2"]
    e3 = analysis["exp3"]
    e4 = analysis["exp4"]
    lines.append(f"| Exp-1 | {json.dumps(e1['scenes'], sort_keys=True)} | "
                 f"same payload | **{e1['verdict']}** |")
    lines.append(f"| Exp-2 | {json.dumps(e2['scenes'], sort_keys=True)} | "
                 f"same payload | **{e2['verdict']}** |")
    lines.append(f"| Exp-3 | {json.dumps(e3['main'], sort_keys=True)} | "
                 f"counterfactual + sensitivity in JSON | **{e3['verdict']}** |")
    lines.append(f"| Exp-4 | {json.dumps(e4['groups'], sort_keys=True)} | "
                 f"static-policy comparison in JSON | **{e4['verdict']}** |")
    lines += ["", "Raw per-run values: `raw_results.csv` / `raw_results.jsonl`.", ""]
    (root / "overnight_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "root": str(root), "run_count": len(all_rows), "analysis": analysis,
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
