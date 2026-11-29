"""Execute isolated Pigou study cells with the native T1 simulator and receipts."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


ALGORITHMS = ("B1", "B2", "B4", "B5", "B6", "Ours")
LEARNERS = ("B4", "B5", "B6")
CADENCES = (0.010, 0.050, 0.100)
TRAIN_SEEDS = (11,)
VAL_SEEDS = (41, 42)
TEST_SEEDS = (101, 102, 103)
CORRIDOR_EDGES = ((2, 90), (90, 82), (82, 74))
MODULE = "CODE.scripts.pigou_study"


def _json_write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _release_run_dir():
    # The existing T1 release runner provisions a TMPDIR within this exact run.
    root = Path(os.environ["TMPDIR"]).resolve().parent
    if not (root / "run-manifest.json").is_file():
        raise ValueError("expected a T1 release-run directory")
    return root


def _input(name):
    return Path(os.environ["T1_INPUT_" + name.upper().replace(".", "_").replace("-", "_")])


def _set_threads(threads):
    for name in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS",
                 "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def cell_config(cfg, spec, checkpoint=None, metadata=None, resume=None):
    cfg = deepcopy(cfg)
    alg = spec["alg"]
    if spec.get("retry") is not None:
        cfg["demand"]["retry"] = deepcopy(spec["retry"])
    cfg["routing"].update(policy="hop", ephemeris_egress_fallback=True)
    cfg["control_plane"].update(vis_k=1)
    delay = spec.get("compute_delay_s", 0.0)
    cfg["execution"].update(compute_delay_s=delay, compute_servers_per_satellite=int(delay > 0),
                            decision_observation_mode="refresh",
                            available_capacity_interval_s=0.1)
    if alg == "B2":
        cfg["time_alignment"].update(
            enabled=True, arm="candidate", predictor="hold_last",
            state_source="advertised", queue_weight=4.0)
    if spec.get("time_alignment") is not None:
        cfg["time_alignment"].update(deepcopy(spec["time_alignment"]))
    if "ephemeris_egress_fallback" in spec:
        cfg["routing"]["ephemeris_egress_fallback"] = bool(
            spec["ephemeris_egress_fallback"])
    if alg in ("B3", "Collect"):
        cfg["time_alignment"].update(
            enabled=True, arm="candidate", predictor="ou_shrink",
            state_source="advertised", ou_tau_s=0.10)
    if alg == "B3":
        cfg["routing"]["local_forward_adapter"] = {
            "kind": "static_guard", "threshold": spec.get("threshold", 0.50),
        }
    if alg == "Collect":
        cfg["routing"]["local_forward_adapter"] = {
            "kind": "explore", "capture": True, "exploration": spec.get("exploration", 0.33),
        }
    if alg == "Ours" and spec.get("online_ours"):
        cfg["routing"].update(learning_enabled=True, contract="PIGOU_V2")
        cfg["learning"].update(
            algorithm="pigou_online", seed=spec["train_seed"], obs_hops=1,
            include_last_hop=False, replay_size=50_000,
            warmup_steps=spec.get("warmup_steps", 128), batch_size=32,
            train_every_steps=spec.get("train_every_steps", 32),
            lr=0.001, clip_norm=10.0, gamma=1.0, reward="deadline_loss_v1",
            epsilon_start=0.35, epsilon_end=0.02, epsilon_decay_s=15.0,
            target_update_interval=500,
            pigou_variant=spec.get("variant", "full"),
        )
        if "telemetry_sat" in spec:
            cfg["learning"]["pigou_telemetry_sat"] = int(spec["telemetry_sat"])
        if checkpoint is not None:
            if metadata is None or Path(metadata) != Path(checkpoint).with_name("metadata.json"):
                raise ValueError("pigou_online checkpoint requires sibling metadata.json")
            cfg["learning"].update(
                mode="eval", checkpoint_path=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                checkpoint_metadata_sha256=sha(metadata), fixed_inference=True,
                epsilon_start=0.0, epsilon_end=0.0,
            )
        elif resume is not None:
            cfg["learning"].update(resume_path=str(resume),
                                   resume_sha256=sha(resume / "manifest.json"))
    elif alg == "Ours":
        if checkpoint is None:
            raise ValueError("Pigou evaluation/rollout requires a frozen checkpoint")
        options = {
            "kind": "pigou_metadrl", "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sha(checkpoint), "beta_ext": spec.get("beta_ext", 0.50),
            "temperature": spec.get("temperature", 0.08), "shield": spec.get("shield", True),
            "argmax": spec.get("argmax", False), "capture": spec.get("capture", False),
            "exploration": spec.get("exploration", 0.10),
        }
        for name in ("telemetry_sat", "hop_guard", "hop_penalty"):
            if name in spec:
                options[name] = spec[name]
        cfg["routing"]["local_forward_adapter"] = options
    if alg in LEARNERS:
        alg_name = "primal_cvar" if alg == "B6" else "ddqn"
        cfg["routing"].update(learning_enabled=True,
                              contract={"B4": "neighbor_1hop", "B5": "GAT", "B6": "PRIMAL"}[alg])
        cfg["learning"].update(
            algorithm=alg_name, seed=spec["train_seed"], obs_hops=1,
            include_last_hop=alg != "B6", replay_size=50_000,
            warmup_steps=spec.get("warmup_steps", 128), batch_size=32,
            train_every_steps=spec.get("train_every_steps", 32),
            lr=0.001, clip_norm=10.0, gamma=spec.get("gamma", 1.0),
            reward=spec.get("reward", "deadline_loss_v1"),
            epsilon_start=0.35, epsilon_end=0.02, epsilon_decay_s=15.0,
            target_update_interval=500,
        )
        for name in (
                "risk_objective", "cvar_alpha", "lambda_init", "dual_max",
                "dual_lr", "dual_constraint", "dual_update_on_done",
                "risk_loss_weight", "quantile_huber_delta"):
            if name in spec:
                cfg["learning"][name] = spec[name]
        if checkpoint is not None:
            if metadata is None or Path(metadata) != Path(checkpoint).with_name("metadata.json"):
                raise ValueError("learning checkpoint requires sibling metadata.json")
            cfg["learning"].update(
                mode="eval", checkpoint_path=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                checkpoint_metadata_sha256=sha(metadata), fixed_inference=True,
                epsilon_start=0.0, epsilon_end=0.0,
            )
        elif resume is not None:
            cfg["learning"].update(resume_path=str(resume),
                                   resume_sha256=sha(resume / "manifest.json"))
    if spec.get("outage"):
        cfg["links"]["scheduled_isl_outages"] = [
            {"a": min(a, b), "b": max(a, b), "start_s": 2.0, "end_s": 3.5}
            for a, b in CORRIDOR_EDGES
        ]
    if spec.get("large"):
        cfg["scenario"].update(num_satellites=280, num_planes=14, altitude_km=550.0)
    return cfg


def _cohort_delivery_status(row, results, fates):
    """Return (delivered_to_horizon, on_time_at_original_deadline).

    Only the original trace row owns the transaction deadline. Retry attempt or
    queue deadlines are never substituted here. At exact equality, the kernel's
    terminal fate decides success, matching the service-path boundary.
    """
    pid = int(row["packet_id"])
    delivery = (results.get("deliveries") or {}).get(pid)
    fate = fates.get(pid)
    delivered = (fate == "DELIVERED" if fate is not None
                 else delivery is not None)
    if not delivered:
        return False, False
    deadline = row.get("deadline_at_s")
    if deadline is None:
        return True, True
    delivered_at = None if delivery is None else delivery.get("delivered_at")
    if delivered_at is None:
        return True, False
    delivered_at = float(delivered_at)
    deadline = float(deadline)
    if delivered_at < deadline:
        return True, True
    if delivered_at > deadline:
        return True, False
    return True, fate == "DELIVERED"


def compute_cohort_metrics(rows, results, *, nominal_hops=None,
                           measurement_window_s=None,
                           burst_end=3.5, recovery_end=9.5):
    """Compute original-cohort delivery, deadline and routing-load metrics.

    ``rows`` is the immutable offered cohort. The returned ratios always use
    its original packet identities and bit lengths. Load amplification is an
    ISL bit-hop ratio. Its numerator includes every actual in-cohort ISL service
    start, including retries, failed starts and censored packets. Its
    denominator is the zero-queue shortest-path ISL bit-hop reference for the
    same offered cohort. Retry amplification is reported separately and is not
    multiplied into load amplification a second time.
    """
    deliveries = {int(pid): delivery for pid, delivery in
                  (results.get("deliveries") or {}).items()}
    fates = {int(pid): str(fate)
             for pid, fate in (results.get("fates") or {}).items()}
    offered_pids = [int(row["packet_id"]) for row in rows]
    offered_pid_set = set(offered_pids)
    status = {int(row["packet_id"]): _cohort_delivery_status(
        row, {"deliveries": deliveries}, fates) for row in rows}
    delivered_success = {pid for pid, (delivered, _on_time) in status.items()
                         if delivered}
    on_time_success = {pid for pid, (_delivered, on_time) in status.items()
                       if on_time}
    late_success = delivered_success - on_time_success
    retry_events = list(results.get("retry_events") or [])
    retried_pids = {
        int(event["pid"]) for event in results.get("packet_events", ())
        if event.get("kind") == "retry_reinject" and "pid" in event
    }
    retried_pids.update(int(event["pid"]) for event in retry_events
                        if "pid" in event)
    first_attempt_success = delivered_success - retried_pids
    first_attempt_on_time = on_time_success - retried_pids
    pdr_counts = {"steady": [0, 0], "burst": [0, 0], "recovery": [0, 0]}
    tx_counts = {"steady": [0, 0], "burst": [0, 0], "recovery": [0, 0]}
    tx_buckets = [[0, 0] for _ in range(round((recovery_end - burst_end) / 0.1))]
    for row in rows:
        when = row["emit_time_s"]
        pid = int(row["packet_id"])
        delivered_ok = pid in delivered_success
        on_time_ok = pid in on_time_success
        if 0.5 <= when < 2.0:
            mark = "steady"
        elif 2.0 <= when < burst_end:
            mark = "burst"
        elif burst_end <= when < recovery_end:
            mark = "recovery"
            index = min(len(tx_buckets) - 1, int((when - burst_end) / 0.1))
            tx_buckets[index][0] += on_time_ok
            tx_buckets[index][1] += 1
        else:
            continue
        pdr_counts[mark][0] += delivered_ok
        pdr_counts[mark][1] += 1
        tx_counts[mark][0] += on_time_ok
        tx_counts[mark][1] += 1
    pdr_rates = {name: ok / n if n else None
                 for name, (ok, n) in pdr_counts.items()}
    tx_rates = {name: ok / n if n else None
                for name, (ok, n) in tx_counts.items()}
    recovery_bucket_s = 0.1
    recovery_streak_buckets = 8
    recovery_ratio = 0.95
    onset_index = None
    if tx_rates["steady"] is not None and tx_rates["steady"] > 0.0:
        threshold = recovery_ratio * tx_rates["steady"]
        for i in range(len(tx_buckets) - recovery_streak_buckets + 1):
            streak = tx_buckets[i:i + recovery_streak_buckets]
            if all(n and ok / n >= threshold for ok, n in streak):
                onset_index = i
                break
    t_onset = (None if onset_index is None
               else round(onset_index * recovery_bucket_s, 9))
    t_clear = (None if onset_index is None else round(
        (onset_index + recovery_streak_buckets) * recovery_bucket_s, 9))
    recovery_window_s = recovery_end - burst_end
    censor_onset_s = recovery_window_s - (
        recovery_streak_buckets * recovery_bucket_s)
    # The manuscript's T_rec is the start of the sustained-recovery interval,
    # not the end of that interval. Immediate recovery is therefore T_rec=0.
    offered = len(rows)
    pdr = len(delivered_success) / offered if offered else None
    tx_goodput = len(on_time_success) / offered if offered else None
    score = (None if tx_goodput is None else tx_goodput - 0.02 * (
        t_onset if t_onset is not None else censor_onset_s))
    recovery_rates = [
        None if not n else ok / n for ok, n in tx_buckets
    ]
    observed_recovery_buckets = sum(rate is not None for rate in recovery_rates)
    rgd = None
    if (tx_rates["steady"] is not None and tx_rates["steady"] > 0.0
            and observed_recovery_buckets):
        rgd = sum(
            recovery_bucket_s * max(0.0, tx_rates["steady"] - rate)
            for rate in recovery_rates if rate is not None
        )
    isl_attempts = [
        event for event in results.get("packet_events", [])
        if event.get("kind") == "service_start"
        and event.get("stage") == "isl"
        and int(event.get("pid", -1)) in offered_pid_set
    ]
    hop_attempts_total = len(isl_attempts)
    hop_attempts_wasted = sum(
        int(event["pid"]) not in on_time_success for event in isl_attempts
    )
    whr = (None if not hop_attempts_total
           else hop_attempts_wasted / hop_attempts_total)
    row_by_pid = {int(row["packet_id"]): row for row in rows}
    actual_isl_bit_hops = sum(
        int(event.get("bits", row_by_pid[int(event["pid"])].get("bits", 0)))
        for event in isl_attempts)
    delivered_isl_bit_hops = sum(
        int(event.get("bits", row_by_pid[int(event["pid"])].get("bits", 0)))
        for event in isl_attempts
        if int(event["pid"]) in delivered_success)
    on_time_isl_bit_hops = sum(
        int(event.get("bits", row_by_pid[int(event["pid"])].get("bits", 0)))
        for event in isl_attempts
        if int(event["pid"]) in on_time_success)
    late_isl_bit_hops = sum(
        int(event.get("bits", row_by_pid[int(event["pid"])].get("bits", 0)))
        for event in isl_attempts if int(event["pid"]) in late_success)
    failed_isl_bit_hops = sum(
        int(event.get("bits", row_by_pid[int(event["pid"])].get("bits", 0)))
        for event in isl_attempts
        if int(event["pid"]) not in delivered_success
        and fates.get(int(event["pid"])) != "IN_SYSTEM_AT_STOP")
    censored_isl_bit_hops = sum(
        int(event.get("bits", row_by_pid[int(event["pid"])].get("bits", 0)))
        for event in isl_attempts
        if fates.get(int(event["pid"])) == "IN_SYSTEM_AT_STOP")
    nominal = dict(nominal_hops or {})
    nominal_bit_hops = nominal.get("bit_hops")
    if nominal_bit_hops is None:
        load_amplification = None
        load_reason = "missing_or_incomplete_nominal_shortest_reference"
    elif float(nominal_bit_hops) <= 0.0:
        load_amplification = None
        load_reason = "nonpositive_nominal_shortest_bit_hops"
    else:
        load_amplification = actual_isl_bit_hops / float(nominal_bit_hops)
        load_reason = None
    offered_bits = sum(int(row.get("bits", 0)) for row in rows)
    censored_packets = sum(
        1 for pid in offered_pid_set
        if fates.get(pid) == "IN_SYSTEM_AT_STOP")
    unresolved_packets = sum(
        1 for pid in offered_pid_set
        if pid not in fates and pid not in deliveries)
    dropped_packets = max(0, offered - len(delivered_success)
                          - censored_packets - unresolved_packets)
    delivered_bits = sum(int(row_by_pid[pid].get("bits", 0))
                         for pid in delivered_success)
    on_time_delivered_bits = sum(int(row_by_pid[pid].get("bits", 0))
                                 for pid in on_time_success)
    if measurement_window_s is None:
        measurement_window_s = results.get("horizon_s")
    window_s = (None if measurement_window_s is None
                else float(measurement_window_s))
    if window_s is not None and window_s <= 0.0:
        window_s = None
    retry_injections = int(results.get("retry_reinjections", len(retry_events)))
    retry_injections = max(retry_injections, len(retry_events))
    return {
        "pdr": pdr,
        "tx_goodput": tx_goodput,
        "first_attempt_pdr": (len(first_attempt_success) / offered
                              if offered else None),
        "first_attempt_tx_goodput": (len(first_attempt_on_time) / offered
                                     if offered else None),
        "delivered_packets": len(delivered_success),
        "on_time_delivered_packets": len(on_time_success),
        "late_delivered_packets": len(late_success),
        "dropped_packets": dropped_packets,
        "censored_packets": censored_packets,
        "unresolved_packets": unresolved_packets,
        "deadline_miss_packets": max(0, offered - len(on_time_success)),
        "offered_bits": offered_bits,
        "delivered_bits": delivered_bits,
        "delivered_bits_per_s": (delivered_bits / window_s
                                 if window_s is not None else None),
        "on_time_delivered_bits_per_s": (on_time_delivered_bits / window_s
                                         if window_s is not None else None),
        "phase_pdr": pdr_rates,
        "phase_tx_goodput": tx_rates,
        # T_onset is when the fixed recovery streak starts. T_clear is the
        # elapsed time from pulse end to the end of that complete streak.
        "t_rec_onset_s": t_onset,
        "t_rec_clear_s": t_clear,
        "t_rec_right_censored": onset_index is None,
        "t_rec_censor_onset_s": censor_onset_s,
        "t_rec_window_s": recovery_window_s,
        "t_rec_threshold_ratio": recovery_ratio,
        "t_rec_bucket_s": recovery_bucket_s,
        "t_rec_streak_buckets": recovery_streak_buckets,
        "rgd_fraction_seconds": rgd,
        "rgd_observed_buckets": observed_recovery_buckets,
        "rgd_observed_coverage_s": (
            observed_recovery_buckets * recovery_bucket_s),
        "hop_attempts_total": hop_attempts_total,
        "hop_attempts_wasted": hop_attempts_wasted,
        "actual_isl_service_bit_hops": actual_isl_bit_hops,
        "actual_isl_service_hops_per_packet": (
            hop_attempts_total / offered if offered else None),
        "delivered_isl_bit_hops": delivered_isl_bit_hops,
        "on_time_isl_bit_hops": on_time_isl_bit_hops,
        "late_isl_bit_hops": late_isl_bit_hops,
        "failed_isl_bit_hops": failed_isl_bit_hops,
        "censored_isl_bit_hops": censored_isl_bit_hops,
        "nominal_zero_queue_isl_bit_hops": nominal_bit_hops,
        "load_amplification": load_amplification,
        "load_amplification_reason": load_reason,
        "load_unit": "isl_bit_hops",
        "load_numerator": "actual_isl_service_bit_hops",
        "load_denominator": "nominal_zero_queue_isl_bit_hops",
        "load_numerator_includes": "retries_failures_late_censored",
        "nominal_reference_covered_packets": nominal.get("covered_packets"),
        "nominal_reference_offered_packets": nominal.get("offered_packets", offered),
        "nominal_reference_covered_bits": nominal.get("covered_bits"),
        "nominal_reference_offered_bits": nominal.get("offered_bits", offered_bits),
        "nominal_reference_missing_packets": nominal.get("missing_packets"),
        "nominal_reference_missing_bits": nominal.get("missing_bits"),
        "retry_reinjections": retry_injections,
        "retry_injection_rate": (retry_injections / offered
                                 if offered else None),
        "retry_injection_amplification": (
            (offered + retry_injections) / offered if offered else None),
        "whr": whr,
        "val_score": score,
    }


def _metric_components(rows, results, *, burst_end=3.5, recovery_end=9.5):
    """Backward-compatible wrapper used by existing study callers/tests."""
    return compute_cohort_metrics(
        rows, results, burst_end=burst_end, recovery_end=recovery_end)


def _steady_utilization(result):
    """Peak directed data plus control serialization relative to available ISL capacity."""
    from collections import defaultdict

    def clip(row):
        return max(0.0, min(2.0, row["end"]) - max(0.5, row["start"]))

    cap = defaultdict(float)
    used = defaultdict(float)
    for row in result["link_available_windows"]:
        if row["stage"] == "isl":
            cap[row["link_id"]] += clip(row) * row["rate_bps"]
    for row in result["link_service_windows"]:
        if row["stage"] == "isl":
            used[row["link_id"]] += clip(row) * row["rate_bps"]
    measurements = result.get("local_routing_measurements")
    if measurements is not None:
        for link, start, end, rate in measurements["control_wire_windows"]:
            used[link] += max(0.0, min(2.0, end) - max(0.5, start)) * rate
    return max((used[key] / bits for key, bits in cap.items() if bits > 0), default=None)


def _nominal_hops(cfg, rows):
    """Apply the zero-queue graph with current-time nearest nominal egress.

    Egress selection uses only public ephemeris at each packet's deterministic
    simulation-time bucket.  Topology and egress caches are keyed by time so a
    packet emitted after a pass is never scored against the time-zero plan.
    """
    from CODE.leo_sim import grid, model, routing

    sc = cfg["scenario"]
    lk = cfg["links"]
    geometry = model.Constellation(sc["num_satellites"], sc["num_planes"],
        sc["altitude_km"], sc["inclination_deg"], sc["min_elevation_deg"],
        max_isl_km=lk["max_isl_km"], geometry_epoch_s=sc["geometry_epoch_s"])
    egress_step = float(sc["time_step_s"])
    topology_step = float(cfg["topology"]["recompute_interval_s"])

    def bucket(now, step):
        return int(math.floor(float(now) / step))

    graph_cache = {}
    reverse_cache = {}
    egress_cache = {}
    distance_cache = {}
    by_od = {}
    offered_bits = 0
    missing_bit_packets = 0
    for row in rows:
        bits = int(row.get("bits", 0))
        if bits <= 0:
            bits = 0
            missing_bit_packets += 1
        offered_bits += bits
        key = (row["src_grid_id"], row["dst_grid_id"],
               bucket(row["emit_time_s"], egress_step))
        count, bit_sum = by_od.get(key, (0, 0))
        by_od[key] = (count + 1, bit_sum + bits)
    covered = total = covered_bits = total_bit_hops = 0
    for (src, dst, time_bucket), (count, bit_sum) in by_od.items():
        at = time_bucket * egress_step
        topo_bucket = bucket(at, topology_step)
        topo_at = topo_bucket * topology_step
        if topo_bucket not in graph_cache:
            graph = routing.build_topology(
                geometry, sc["num_satellites"], lk["isl_dirs"], topo_at)
            available = {
                sat: {direction: peer for direction, peer in ports.items()
                      if geometry.isl_available(sat, peer, topo_at)}
                for sat, ports in graph.items()
            }
            graph_cache[topo_bucket] = graph
            reverse_cache[topo_bucket] = routing._reverse_adj(available)
        graph = graph_cache[topo_bucket]
        reverse = reverse_cache[topo_bucket]

        def nearest_egress(cell):
            key = (time_bucket, cell)
            if key not in egress_cache:
                lat, lon = grid.grid_center(cell)
                visible = [
                    (geometry.slant_range_km(sat, lat, lon, at), sat)
                    for sat in graph
                    if geometry.ground_visible(sat, lat, lon, at)
                ]
                visible.sort(key=lambda item: (item[0], item[1]))
                egress_cache[key] = visible[0][1] if visible else None
            return egress_cache[key]

        src_sat = nearest_egress(src)
        dst_sat = nearest_egress(dst)
        if src_sat is None or dst_sat is None:
            continue
        distance_key = (topo_bucket, dst_sat)
        if distance_key not in distance_cache:
            distance_cache[distance_key] = routing._multi_source_bfs(
                reverse, [dst_sat])
        hops = distance_cache[distance_key].get(src_sat)
        if hops is not None:
            total += count * hops
            total_bit_hops += bit_sum * hops
            covered += count
            covered_bits += bit_sum
    return {"hops": total if covered == len(rows) else None,
            "bit_hops": (total_bit_hops
                         if covered == len(rows) and covered_bits == offered_bits
                         and missing_bit_packets == 0
                         else None),
            "covered_packets": covered, "offered_packets": len(rows),
            "covered_bits": covered_bits, "offered_bits": offered_bits,
            "missing_packets": max(0, len(rows) - covered),
            "missing_bits": max(0, offered_bits - covered_bits),
            "missing_bit_packets": missing_bit_packets,
            "basis": "current_time_nearest_nominal_egress_min_hops"}


def simulate(out, spec, *, checkpoint=None, metadata=None, resume=None):
    from CODE.leo_sim import config, kernel, receipt
    from CODE.leo_sim.batch import compile_run_trace
    from CODE.scripts.build_three_phase_trace import build, build_staircase

    start = time.monotonic()
    out = Path(out)
    sim = out / "sim"
    sim.mkdir(parents=True)
    if spec.get("sweep"):
        workload = build_staircase(out / "traffic", seed=spec["seed"],
                                   interval=spec["interval"], offered_mbps=spec["offered_mbps"])
    else:
        workload = build(out / "traffic", scene=spec["scene"], seed=spec["seed"],
                         interval=spec.get("interval", 0.05), multiplier=spec.get("multiplier", 2.5),
                         offered_mbps=spec.get("offered_mbps"),
                         duration_s=spec.get("duration_s"),
                         packet_bits=spec.get("packet_bits"))
    raw = cell_config(workload["config"], spec, checkpoint=checkpoint, metadata=metadata, resume=resume)
    raw["outputs"]["out_dir"] = str(sim)
    resolved = config.resolve_config(raw)
    manifest, trace_bytes, rows = compile_run_trace(resolved, str(sim))
    env = resolved["config"]
    resources = [] if env["routing"].get("local_forward_adapter", {}).get("capture") else None
    algorithm = env["learning"]["algorithm"]
    result = kernel.run_simulation(resolved, rows, resource_sink=resources,
                                   learning_out_dir=sim / algorithm if algorithm != "none" else None)
    rcp = receipt.write_run(str(sim), resolved, trace_bytes, manifest, result, rows)
    errors = receipt.verify_receipt_dir(str(sim))
    if not rcp["natural_end"] or not rcp["conservation_ok"] or errors:
        raise ValueError(f"unverified simulation {spec['alg']}: {rcp.get('error') or errors}")
    in_system_at_stop = int(rcp["fate_counts"].get("IN_SYSTEM_AT_STOP", 0))
    if in_system_at_stop and not spec.get("allow_in_system_at_stop"):
        raise ValueError("some offered data remains unsettled after the hard deadline and drain")
    if (spec["alg"] in LEARNERS or spec.get("online_ours")) \
            and not rcp["mechanisms"]["effective"]["learning"]:
        raise ValueError(f"{spec['alg']} made no train/eval decision updates under this workload")
    policy = result.get("local_forward_adapter")
    if policy and policy["calls"] == 0:
        raise ValueError("local forwarding adapter never handled a legal choice")
    telemetry_rows = (
        policy["telemetry"] if (policy and policy.get("telemetry"))
        else result.get("pigou_online_telemetry")
    )
    if telemetry_rows:
        with (sim / "telemetry.jsonl").open("x", encoding="utf-8") as stream:
            for row in telemetry_rows:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    audit = None
    if resources is not None:
        import gzip
        import numpy as np
        from CODE.leo_sim.rl.pigou_labels import build_dataset

        snaps, pkts, audit = build_dataset(result, resources, rows, env)
        np.savez_compressed(out / "snaps.npz", **snaps)
        np.savez_compressed(out / "pkts.npz", **pkts)
        with gzip.open(out / "resource-events.jsonl.gz", "wt", encoding="utf-8") as stream:
            for event in resources:
                stream.write(json.dumps(event, separators=(",", ":")) + "\n")
        audit.update(snapshots_sha256=sha(out / "snaps.npz"),
                     packets_sha256=sha(out / "pkts.npz"),
                     raw_events_sha256=sha(out / "resource-events.jsonl.gz"))
    import gzip
    import statistics

    measurements = result.get("local_routing_measurements")
    raw_measurements = sim / "routing-measurements.json.gz"
    if measurements is not None:
        with gzip.open(raw_measurements, "wt", encoding="utf-8") as handle:
            json.dump(measurements, handle, separators=(",", ":"), allow_nan=False)
        samples = [age for row in measurements["neighbor_age_samples"]
                   for age in row[4]]
    else:
        samples = []
    ages = [age for age in samples if age is not None]
    nominal_hops = _nominal_hops(env, rows)
    measurement_window_s = max(
        1e-9, float(env["demand"].get("emission_end_s")
                    or env["scenario"]["duration_s"])
        - float(env["demand"].get("emission_start_s") or 0.0))
    vals = compute_cohort_metrics(
        rows, result, nominal_hops=nominal_hops,
        measurement_window_s=measurement_window_s)
    vals["hir"] = (vals["hop_attempts_total"] / nominal_hops["hops"]
                   if nominal_hops["hops"] not in (None, 0) else None)
    offered_packets = len(rows)
    retry_reinjections = int(result.get("retry_reinjections", 0))
    retry_rate_by_100ms = {}
    for event in result.get("retry_events", []):
        at = float(event["inject_at_s"])
        bucket = math.floor(at / 0.1) * 0.1
        key = f"{bucket:.1f}"
        retry_rate_by_100ms[key] = retry_rate_by_100ms.get(key, 0) + 1
    if policy:
        _json_write(sim / "policy-audit.json", {
            "adapter": policy["kind"], "forwarding_calls": policy["calls"],
            "options": env["routing"]["local_forward_adapter"],
            "telemetry_sha256": sha(sim / "telemetry.jsonl") if (sim / "telemetry.jsonl").is_file() else None,
        })
    observed_success = int(rcp["fate_counts"].get("DELIVERED", 0))
    summary = {**spec, **vals, "trace_sha256": rcp["trace_sha256"],
               "run_dir": str(sim), "offered_packets": len(rows),
               "in_system_at_stop": in_system_at_stop,
               "observed_success_count": observed_success,
               "censored_fraction_at_stop": (
                   in_system_at_stop / len(rows) if rows else None),
               "tx_goodput_if_censored_miss": (
                   observed_success / len(rows) if rows else None),
               "tx_goodput_if_censored_success": (
                   (observed_success + in_system_at_stop) / len(rows)
                   if rows else None),
               "receipt_sha256": sha(sim / "receipt.json"),
               "background_sha256": workload["background_packet_sha256"],
               "fate_counts": rcp["fate_counts"], "audit": audit,
               "policy_calls": None if policy is None else policy["calls"],
               "control_bits": rcp["control"]["totals"].get("offered_bits"),
               "retry_reinjections": retry_reinjections,
               "load_amplification": vals["load_amplification"],
               "retry_reinjections_by_100ms": retry_rate_by_100ms,
               "steady_utilization_peak": _steady_utilization(result),
               "measured_neighbor_aoi_p50_s": statistics.median(ages) if ages else None,
               "measured_neighbor_aoi_p95_s": (sorted(ages)[int(0.95 * (len(ages) - 1))]
                                               if ages else None),
               "measured_neighbor_aoi_obs_fraction": len(ages) / len(samples) if samples else None,
               "routing_measurements_present": measurements is not None,
               "routing_measurements_sha256": (
                   sha(raw_measurements) if measurements is not None else None),
               "nominal_shortest_hops": nominal_hops,
               "plateaus": workload.get("plateaus"),
               "wall_seconds": time.monotonic() - start,
               "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                   1024 if sys.platform.startswith("linux") else 1)}
    _json_write(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("alg", "scene", "seed", "offered_packets",
                                              "trace_sha256", "wall_seconds", "pdr")}), flush=True)
    return summary


RISK_PAIR_SCHEMA = "leo-sim-queue-risk-pair/v1"


def _risk_pair_default_spec():
    """Small but meaningful first-pass smoke on the supplied 36 s workload."""
    return {
        "scene": "intersection",
        "load": "medium",
        "train_seed": 11,
        "heldout_seed": 42,
        "duration_s": 36.0,
        "threads": 2,
        "risk_alpha": 0.75,
        "collect": {
            "warmup_steps": 1024,
            "batch_size": 2,
            "train_every_steps": 1024,
            "target_update_interval": 4096,
            "lr": 0.0001,
            "epsilon_start": 0.35,
            "epsilon_end": 0.05,
            "epsilon_decay_s": 15.0,
        },
        "offline": {
            "steps": 8,
            "batch_size": 2,
            "lr": 0.0001,
            "target_update_interval": 4,
            "fast_train": True,
        },
    }


def _merge_mapping(base, override):
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_mapping(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def risk_pair_spec(spec, *, smoke=False):
    """Validate the explicit train-11 / held-out-42 pair contract."""
    if smoke:
        spec = _merge_mapping(_risk_pair_default_spec(), spec or {})
    if not isinstance(spec, dict):
        raise ValueError("queue-risk-pair spec must be an object")
    scene = str(spec.get("scene", "intersection"))
    load = str(spec.get("load", "medium"))
    if scene not in {"separated", "intersection", "dynamic"}:
        raise ValueError("queue-risk-pair scene must be separated, intersection, or dynamic")
    if load not in {"light", "medium", "edge"}:
        raise ValueError("queue-risk-pair load must be light, medium, or edge")
    train_seed = int(spec.get("train_seed", 11))
    heldout_seed = int(spec.get("heldout_seed", 42))
    if train_seed == heldout_seed:
        raise ValueError("training and held-out seeds must be disjoint")
    duration = float(spec.get("duration_s", 36.0))
    if duration != 36.0:
        raise ValueError("queue-risk-pair requires the supplied 36 s scenario")
    alpha = float(spec.get("risk_alpha", 0.75))
    if not 0.0 < alpha < 1.0:
        raise ValueError("risk_alpha must be in (0, 1)")
    return {
        **deepcopy(spec), "scene": scene, "load": load,
        "train_seed": train_seed, "heldout_seed": heldout_seed,
        "duration_s": duration, "risk_alpha": alpha,
        "collect": deepcopy(spec.get("collect", {})),
        "offline": deepcopy(spec.get("offline", {})),
    }


def _risk_learning_config(spec, objective, *, mode, seed, checkpoint=None,
                          metadata=None):
    collect = dict(spec.get("collect", {}))
    cfg = {
        "algorithm": "primal_cvar",
        "mode": mode,
        "seed": int(seed),
        "obs_hops": 1,
        "include_last_hop": False,
        "replay_size": int(collect.get("replay_size", 50_000)),
        "warmup_steps": int(collect.get("warmup_steps", 1024)),
        "batch_size": int(collect.get("batch_size", 2)),
        "train_every_steps": int(collect.get("train_every_steps", 1024)),
        "target_update_interval": int(collect.get("target_update_interval", 4096)),
        "lr": float(collect.get("lr", 1e-4)),
        "gamma": 1.0,
        "clip_norm": float(collect.get("clip_norm", 10.0)),
        "fast_train": bool(collect.get("fast_train", True)),
        "reward": "delivery_indicator_v1",
        "epsilon_start": float(collect.get("epsilon_start", 0.35)),
        "epsilon_end": float(collect.get("epsilon_end", 0.05)),
        "epsilon_decay_s": float(collect.get("epsilon_decay_s", 15.0)),
        "agent_scope": "shared",
        "risk_objective": objective,
        "cvar_alpha": float(spec["risk_alpha"]),
        "lambda_init": 1.0,
        "dual_max": 1.0,
        "dual_lr": 0.0,
        "dual_constraint": 0.0,
        "dual_update_on_done": False,
        "risk_loss_weight": 1.0,
        "quantile_huber_delta": 1.0,
    }
    if checkpoint is not None:
        cfg.update(
            mode="eval", fixed_inference=True,
            checkpoint_path=str(checkpoint), checkpoint_sha256=sha(checkpoint),
            checkpoint_metadata_sha256=sha(metadata),
            epsilon_start=0.0, epsilon_end=0.0)
    return cfg


def _run_built_scenario(out, scenario, learning, *, checkpoint=None, metadata=None):
    """Execute one builder-produced 36 s trace and verify its receipt."""
    from CODE.leo_sim import config, kernel, receipt
    from CODE.leo_sim.batch import compile_run_trace

    out = Path(out)
    sim = out / "sim"
    sim.mkdir(parents=True)
    raw = deepcopy(scenario["config"])
    raw["outputs"]["out_dir"] = str(sim)
    raw["outputs"]["trace_path"] = None
    raw["routing"].update(
        policy="hop", ephemeris_egress_fallback=True,
        learning_enabled=True, contract="PRIMAL")
    raw["learning"].update(deepcopy(learning))
    if checkpoint is not None:
        raw["learning"].update(
            checkpoint_path=str(checkpoint),
            checkpoint_sha256=sha(checkpoint),
            checkpoint_metadata_sha256=sha(metadata))
    resolved = config.resolve_config(raw)
    env = resolved["config"]
    if float(env["scenario"]["duration_s"]) != 36.0:
        raise ValueError("queue-risk-pair must run the exact 36 s scenario")
    if env["demand"].get("deadline_s") is not None \
            or env["demand"].get("research_deadline_s") is not None:
        raise ValueError("queue-risk baseline must not use origin/target deadlines")
    manifest, trace_bytes, rows = compile_run_trace(resolved, str(sim))
    algorithm = env["learning"]["algorithm"]
    result = kernel.run_simulation(
        resolved, rows, learning_out_dir=sim / algorithm)
    rcp = receipt.write_run(
        str(sim), resolved, trace_bytes, manifest, result, rows)
    errors = receipt.verify_receipt_dir(str(sim))
    if errors or not rcp["natural_end"] or not rcp["conservation_ok"]:
        raise ValueError(
            f"queue-risk run failed verification: {errors or rcp.get('error')}")
    if rcp["fate_counts"].get("IN_SYSTEM_AT_STOP", 0):
        raise ValueError("queue-risk run has censored packets at stop")
    if not rcp["mechanisms"]["effective"]["learning"]:
        raise ValueError("queue-risk run made no effective learning decision")
    return {
        "run_dir": str(sim),
        "receipt": rcp,
        "trace_sha256": manifest["__trace_sha256"],
        "trace_identity_sha256": manifest.get("trace_identity_sha256"),
        "artifact_dir": str(sim / algorithm),
    }


def risk_pair_main(spec, *, smoke=False):
    """Collect seed 11 once, train both arms on it, evaluate on seed 42."""
    spec = risk_pair_spec(spec, smoke=smoke)
    _set_threads(spec.get("threads", 2))
    import numpy as np
    from CODE.leo_sim.queue_risk import (
        PAIR_ARMS, QUEUE_DELAY_CVAR, summarize_queue_wait)
    from CODE.scripts import stale_state_scenarios

    root = _release_run_dir()
    train_seed = int(spec["train_seed"])
    heldout_seed = int(spec["heldout_seed"])
    scene = str(spec["scene"])
    load = str(spec["load"])

    train_scenario = stale_state_scenarios.build(
        root / "shared-train-scenario", seed=train_seed,
        scene=scene, load=load)
    collected = _run_built_scenario(
        root / "shared-train-run", train_scenario,
        _risk_learning_config(
            spec, QUEUE_DELAY_CVAR, mode="train", seed=train_seed))
    replay = Path(collected["artifact_dir"]) / "resume" / "replay.npz"
    if replay.is_symlink() or not replay.is_file():
        raise ValueError("shared queue-risk replay was not produced")
    shared_replay = root / "shared-train-replay.npz"
    shared_replay.write_bytes(replay.read_bytes())
    replay_sha = sha(shared_replay)

    from CODE.leo_sim.rl.agents.primal_cvar import TensorflowPrimalCVaR

    offline = dict(spec.get("offline", {}))
    steps = int(offline.get("steps", 8))
    batch_size = int(offline.get("batch_size", 2))
    with np.load(shared_replay, allow_pickle=False) as payload:
        replay_rows = len(payload["states"])
    if replay_rows < batch_size:
        raise ValueError("shared replay is smaller than the offline batch")

    def offline_cfg(objective):
        return {
            "mode": "train",
            "replay_size": int(max(batch_size, replay_rows)),
            "batch_size": batch_size,
            "warmup_steps": 0,
            "train_every_steps": 1,
            "target_update_interval": int(
                offline.get("target_update_interval", 4)),
            "lr": float(offline.get("lr", 1e-4)),
            "gamma": 1.0,
            "clip_norm": float(offline.get("clip_norm", 10.0)),
            "fast_train": bool(offline.get("fast_train", True)),
            "epsilon_start": 0.0,
            "epsilon_end": 0.0,
            "epsilon_decay_s": 1.0,
            "cvar_alpha": float(spec["risk_alpha"]),
            "risk_objective": objective,
            "lambda_init": 1.0,
            "dual_max": 1.0,
            "dual_lr": 0.0,
            "dual_constraint": 0.0,
            "dual_update_on_done": False,
            "risk_loss_weight": 1.0,
            "quantile_huber_delta": 1.0,
            "agent_scope": "shared",
            "weights_purpose": "trained",
        }

    learners = {}
    first_objective = PAIR_ARMS[0][1]
    first = TensorflowPrimalCVaR(
        "PRIMAL", offline_cfg(first_objective), seed=train_seed)
    initial_weights = [value.copy() for value in first.online.get_weights()]
    initial_sha = first.parameter_sha256()
    learners[PAIR_ARMS[0][0]] = first
    for arm_name, objective in PAIR_ARMS[1:]:
        learner = TensorflowPrimalCVaR(
            "PRIMAL", offline_cfg(objective), seed=train_seed)
        learner.online.set_weights(initial_weights)
        learner.target.set_weights(initial_weights)
        if learner.parameter_sha256() != initial_sha:
            raise RuntimeError("paired arms did not start from identical weights")
        learners[arm_name] = learner

    arm_results = {}
    for arm_name, objective in PAIR_ARMS:
        learner = learners[arm_name]
        learner.train_from_replay_file(shared_replay, steps=steps)
        if learner.train_steps != steps:
            raise RuntimeError(
                f"{arm_name} offline training did not execute all steps")
        artifact_dir = root / "policies" / arm_name
        metadata = learner.save_and_verify(artifact_dir)
        checkpoint = artifact_dir / "online.keras"
        arm_results[arm_name] = {
            "objective": objective,
            "risk_estimator": learner.risk_estimator,
            "artifact_dir": str(artifact_dir),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha(checkpoint),
            "metadata": str(artifact_dir / "metadata.json"),
            "metadata_sha256": sha(artifact_dir / "metadata.json"),
            "numpy_checkpoint_sha256": sha(artifact_dir / "online.npz"),
            "offline_train_steps": int(learner.train_steps),
            "initial_parameter_sha256": initial_sha,
            "trained_parameter_sha256": metadata["parameter_sha256"],
        }

    heldout_scenario = stale_state_scenarios.build(
        root / "heldout-scenario", seed=heldout_seed,
        scene=scene, load=load)
    evaluation = {}
    trace_hashes = {}
    for arm_name, objective in PAIR_ARMS:
        arm = arm_results[arm_name]
        run = _run_built_scenario(
            root / "heldout" / arm_name, heldout_scenario,
            _risk_learning_config(
                spec, objective, mode="eval", seed=heldout_seed,
                checkpoint=Path(arm["checkpoint"]),
                metadata=Path(arm["metadata"])))
        trace_hashes[arm_name] = run["trace_sha256"]
        ledgers = json.loads(
            (Path(run["run_dir"]) / "ledgers.json").read_text(encoding="utf-8"))
        offered = len(ledgers["packet_fates"])
        delivered = ledgers["congestion_metrics"].get("delivered_packets")
        failure_count = offered - int(delivered)
        delays = sorted(row["e2e_s"]
                        for row in ledgers["congestion_metrics"]["packets"].values()
                        if "e2e_s" in row)
        demand = heldout_scenario["config"]["demand"]
        interval = demand["emission_end_s"] - demand["emission_start_s"]
        evaluation[arm_name] = {
            "run_dir": run["run_dir"],
            "receipt_sha256": sha(Path(run["run_dir"]) / "receipt.json"),
            "trace_sha256": run["trace_sha256"],
            "offered_packets": offered,
            "delivered_packets": int(delivered),
            "delivery_rate": float(delivered) / offered if offered else None,
            "binary_failure_count": int(failure_count),
            "binary_failure_rate": (
                float(failure_count) / offered if offered else None),
            "binary_failure_cost_is_objective": False,
            "delivered_p99_s": delays[math.ceil(len(delays) * 0.99) - 1] if delays else None,
            "goodput_mbps": ledgers["congestion_metrics"]["delivered_bits"] / interval / 1e6,
            "queue_wait": summarize_queue_wait(ledgers, alpha=spec["risk_alpha"]),
        }
    if len(set(trace_hashes.values())) != 1:
        raise ValueError("held-out arms did not share the same trace")
    scenario_hashes = {
        train_scenario["trace_sha256"], heldout_scenario["trace_sha256"]}
    if len(scenario_hashes) != 2:
        raise ValueError("training and held-out traces are not independent")

    report = {
        "schema": RISK_PAIR_SCHEMA,
        "paper_reproduction": False,
        "implementation": (
            "same PRIMAL-shaped backbone, same shared replay, same 50-field "
            "observation, same legal-action mask; only mean-vs-CVaR risk "
            "reduction differs"),
        "scenario": {
            "scene": scene, "load": load, "duration_s": 36.0,
            "deadline_s": None, "research_deadline_s": None,
            "train_seed": train_seed, "heldout_seed": heldout_seed,
            "train_trace_sha256": train_scenario["trace_sha256"],
            "heldout_trace_sha256": heldout_scenario["trace_sha256"],
            "action_guardrails": {
                "platform_loop_guard": (
                    "a packet may never revisit a satellite already in its "
                    "lifetime path"),
                "platform_max_hops": 64,
                "analytical_plus_six_hops_equivalent": False,
                "disclosure": (
                    "kernel evaluation uses its platform loop-free mask and "
                    "64-hop lifetime cap; this is not an analytical shortest-"
                    "path-plus-six detour mask"),
            },
        },
        "cost_contract": {
            "training_unit": "realized ISL queue wait for one transition",
            "training_accumulation": (
                "gamma=1 sums per-transition pending increments through "
                "Bellman cost-to-go; terminal queue_wait_total_s is evaluation "
                "only and is never fed to the replay target"),
            "evaluation_unit": "realized ISL queue wait per offered packet from event ledger",
            "risk_alpha": float(spec["risk_alpha"]),
            "risk_neutral": "mean of 16 predicted quantile particles",
            "queue_cvar": "mean of highest 1-alpha predicted quantiles",
            "binary_failure": (
                "reported as a separate delivery outcome; it is not the "
                "queue-baseline risk target and is not a PRIMAL reproduction"),
        },
        "fairness": {
            "same_shared_replay": True,
            "shared_replay_sha256": replay_sha,
            "shared_replay_rows": replay_rows,
            "same_initial_parameter_sha256": initial_sha,
            "same_observation_contract": True,
            "same_action_mask": True,
            "same_architecture": True,
            "same_offline_steps": steps,
            "heldout_trace_equal_across_arms": True,
            "collection_train_every_steps": int(
                spec.get("collect", {}).get("train_every_steps", 1024)),
            "collection_warmup_steps": int(
                spec.get("collect", {}).get("warmup_steps", 1024)),
            "offline_train_steps": steps,
            "offline_batch_size": batch_size,
            "heldout_evaluations_per_arm": 1,
            "train_seed": train_seed,
            "heldout_seed": heldout_seed,
        },
        "collection_run_dir": collected["run_dir"],
        "arms": arm_results,
        "evaluation": evaluation,
    }
    _json_write(root / "risk-pair.json", report)
    print(json.dumps({
        "status": "completed",
        "root": str(root),
        "report": str(root / "risk-pair.json"),
        "replay_sha256": replay_sha,
    }, sort_keys=True), flush=True)
    return report


def _cell_main(spec):
    _set_threads(spec.get("threads", 2))
    root = _release_run_dir()
    checkpoint = _input("online.keras") if "T1_INPUT_ONLINE_KERAS" in os.environ else (
        _input("frozen.npz") if "T1_INPUT_FROZEN_NPZ" in os.environ else None)
    metadata = _input("metadata.json") if "T1_INPUT_METADATA_JSON" in os.environ else None
    resume = None
    if "T1_INPUT_RESUME_TAR" in os.environ:
        import tarfile
        resume = root / "unpacked-resume"
        resume.mkdir()
        with tarfile.open(_input("resume.tar"), "r:") as archive:
            members = archive.getmembers()
            if any(not item.isfile() or Path(item.name).name != item.name for item in members):
                raise ValueError("unexpected member in native learner resume bundle")
            archive.extractall(resume, members)
    summary = simulate(root / "cell", spec, checkpoint=checkpoint, metadata=metadata, resume=resume)
    if (spec["alg"] in LEARNERS or spec.get("online_ours")) and checkpoint is None:
        import tarfile
        algorithm = ("pigou_online" if spec.get("online_ours")
                     else ("primal_cvar" if spec["alg"] == "B6" else "ddqn"))
        learner = Path(summary["run_dir"]) / algorithm
        with tarfile.open(root / "resume.tar", "x") as archive:
            for item in sorted((learner / "resume").iterdir()):
                archive.add(item, arcname=item.name, recursive=False)


def _fit(out, bundles, spec, previous=None):
    import numpy as np
    from CODE.leo_sim.rl import pigou_model
    from CODE.leo_sim.rl.pigou_labels import merge_dataset

    snap, pkt = merge_dataset(bundles)
    if not np.array_equal(np.flatnonzero(np.bincount(pkt["action"], minlength=4) > 0),
                          np.arange(4)):
        raise ValueError("collection has no samples in at least one physical direction")
    model, stats = pigou_model.train(
        snap, pkt, seed=spec["seed"], steps=spec["steps"], batch_size=spec.get("batch_size", 512),
        lr=spec["lr"], variant=spec.get("variant", "full"), previous_weights=previous)
    if not (stats["stage_i_changed_parameters"] and stats["stage_ii_changed_parameters"]):
        raise ValueError("gradient updates did not change both stages")
    weights = out / "frozen.npz"
    model.save(weights)
    restored = pigou_model.NumpyPigou.load(weights)
    sid = int(pkt["snap_id"][0])
    obs = snap["x_2hop"][sid], snap["snap_cur"][sid], snap["hist_seq"][sid]
    fast = pkt["x_pkt_global"][0], pkt["x_pkt_port"][0]
    encoded = model.encode(*obs)
    before = model.score(encoded, *fast)
    after = restored.score(restored.encode(*obs), *fast)
    for original, saved in zip(before, after):
        np.testing.assert_array_equal(original, saved)
    import tensorflow as tf

    observed = pigou_model._tensorflow_forward(
        tf, {k: tf.convert_to_tensor(v) for k, v in restored.parameters.items()},
        restored.variant, *(tf.convert_to_tensor(v[None]) for v in (*obs, *fast)),
        include_aux=False)
    for name, numpy_value in zip(("ego", "ext"), after):
        np.testing.assert_allclose(observed[name].numpy()[0], numpy_value, rtol=4e-5, atol=4e-6)
    stats.update(weights_sha256=sha(weights),
                 input_shas=[(sha(a), sha(b)) for a, b in bundles])
    _json_write(out / "fit.json", stats)
    return weights, stats


def fit_main(spec):
    _set_threads(spec.get("threads", 8))
    root = _release_run_dir()
    paths = [(_input(f"snap-{i}.npz"), _input(f"pkt-{i}.npz"))
             for i in range(spec["datasets"])]
    previous = _input("previous.npz") if "T1_INPUT_PREVIOUS_NPZ" in os.environ else None
    _fit(root, paths, spec, previous)


def preflight(spec):
    _set_threads(2)
    root = _release_run_dir()
    import tensorflow as tf
    if not tf.__version__.startswith("2.13.") or tf.config.list_physical_devices("GPU"):
        raise RuntimeError("expected TensorFlow CPU 2.13")
    seed = int(spec.get("seed", 29001))
    small = {"scene": "A", "seed": seed, "interval": 0.1, "multiplier": 1.6,
             "offered_mbps": 2.5, "warmup_steps": 32, "exp": "preflight"}
    summaries = []
    for alg in ("B1", "B2", "Collect"):
        summaries.append(simulate(root / alg, {**small, "alg": alg}))
    for alg in ("B6", "B4", "B5", "Ours"):
        online = alg == "Ours"
        train_spec = {**small, "alg": alg, "train_seed": 11, "train_every_steps": 32}
        if online:
            train_spec.update(online_ours=True, variant="full")
        train = simulate(root / alg, train_spec)
        artifact_name = ("pigou_online" if online
                         else ("primal_cvar" if alg == "B6" else "ddqn"))
        artifact = Path(train["run_dir"]) / artifact_name
        summaries.append(simulate(root / (alg + "-eval"), train_spec,
                                  checkpoint=artifact / "online.keras",
                                  metadata=artifact / "metadata.json"))
    if len({row["trace_sha256"] for row in summaries}) != 1:
        raise ValueError("preflight arms used different packet cohorts")
    b = simulate(root / "scene-b", {**small, "scene": "B", "alg": "B1"})
    fault = simulate(root / "outage", {**small, "alg": "B2", "outage": True,
                                      "multiplier": 1.0})
    staircase = simulate(root / "staircase", {**small, "alg": "B1", "sweep": True,
                                             "multiplier": 1.0})
    summaries.extend((b, fault, staircase))
    _json_write(root / "preflight.json", {
        "status": "passed", "tensorflow": tf.__version__,
        "online_ours": True, "arms": summaries,
    })


def export_main():
    import csv
    from collections import defaultdict
    from tempfile import TemporaryDirectory

    from CODE.scripts.export_eval_artifacts import export
    from CODE.scripts.remote.release_protocol import verify_run_directory

    root = _release_run_dir()
    index = json.loads(_input("index.json").read_text())
    release_id = json.loads((root / "run-manifest.json").read_text())["release_id"]
    verified = set()

    def require_source(record, directory):
        expected = root.parent / record["run_id"]
        if expected.name != record["run_id"] or directory != expected:
            raise ValueError(f"export row is outside its receipted source run: {record['run_id']}")
        receipt_path = directory / "run-receipt.json"
        if sha(receipt_path) != record["outer_receipt_sha256"]:
            raise ValueError(f"export source receipt changed: {record['run_id']}")
        if directory not in verified:
            evidence = verify_run_directory(directory, expected_run_id=record["run_id"],
                                            expected_release_id=release_id)
            if evidence["status"] != "completed":
                raise ValueError("plot sources must be completed runs")
            verified.add(directory)

    for item in index["cells"]:
        sim = Path(item["run_dir"])
        require_source(item, sim.parent.parent)
        if sha(sim / "receipt.json") != item["receipt_sha256"]:
            raise ValueError(f"plot source simulator receipt changed: {item['run_id']}")
    for item in index["fit_index"]:
        parent = Path(item["fit_path"]).parent
        require_source(item, parent)
        if sha(parent / "frozen.npz") != item["weights_sha256"]:
            raise ValueError(f"plot source checkpoint changed: {item['run_id']}")
    cohorts = {}
    batches = defaultdict(list)
    for item in index["cells"]:
        exp = item["exp"]
        key = (exp, item["scene"], item["seed"], item["interval"],
               item["multiplier"], item.get("offered_mbps"), item.get("outage"), item.get("large"))
        if exp in {"exp2", "exp3_outage", "exp3_zeroshot", "exp4_ablation", "exp4_compute"}:
            if cohorts.setdefault(key, item["trace_sha256"]) != item["trace_sha256"]:
                raise ValueError(f"held-out cohorts differ by algorithm or checkpoint: {key}")
        batches[(exp, item["scene"], item["alg"], item.get("train_seed"), item["interval"],
                 item.get("variant"), item.get("compute_delay_s"))].append(item)

    plots = root / "figures-data"
    plots.mkdir()
    by_file = defaultdict(list)
    with TemporaryDirectory(dir=root / "tmp", prefix="plot-groups-") as tmp:
        for i, group in enumerate(batches.values()):
            # Bound memory by one policy/seed family and allow existing export
            # code to perform the independent-seed summaries within the group.
            directory = Path(tmp) / str(i)
            info = export(directory, group)
            for name, count in info["row_counts"].items():
                if count:
                    by_file[name].append(directory / name)
        for name, group_files in sorted(by_file.items()):
            columns = {}
            for group_file in group_files:
                with group_file.open(newline="") as source:
                    columns.update(dict.fromkeys(csv.DictReader(source).fieldnames))
            with (plots / name).open("x", newline="") as target:
                writer = csv.DictWriter(target, columns)
                writer.writeheader()
                for group_file in group_files:
                    with group_file.open(newline="") as source:
                        writer.writerows(csv.DictReader(source))
    if index["fit_index"]:
        with (plots / "exp1_pigou_fit_steps.csv").open("x", newline="") as target:
            fields = ("scene", "train_seed", "round", "variant", "step", "loss", "weights_sha256")
            writer = csv.DictWriter(target, fields)
            writer.writeheader()
            for record in index["fit_index"]:
                stats = json.loads(Path(record["fit_path"]).read_text())
                for i, loss in enumerate(stats["loss_history"], 1):
                    writer.writerow({**{key: record[key] for key in fields if key in record},
                                     "step": i, "loss": loss})
    _json_write(root / "figure-manifest.json",
                {"files": {p.name: sha(p) for p in sorted(plots.iterdir())},
                 "input_index_sha256": sha(_input("index.json")), "cells": len(index["cells"])})


def _pinned_env():
    quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    limit = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if sys.platform != "linux" or not quota.is_file() or not limit.is_file():
        raise RuntimeError("Pigou execution requires the pinned T1 Linux VM")
    if int(quota.read_text()) < 1 or int(limit.read_text()) < 22 * 2**30:
        raise RuntimeError("VM cgroup does not meet the declared resource budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=("cell", "preflight", "fit", "export", "queue-risk-pair"))
    parser.add_argument("--spec", default="{}")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-seed", type=int)
    parser.add_argument("--heldout-seed", type=int)
    parser.add_argument("--scene", choices=("separated", "intersection", "dynamic"))
    parser.add_argument("--load", choices=("light", "medium", "edge"))
    parser.add_argument("--collection-train-every-steps", type=int)
    parser.add_argument("--offline-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--risk-alpha", type=float)
    args = parser.parse_args()
    spec = json.loads(args.spec)
    if args.operation == "queue-risk-pair":
        if args.train_seed is not None:
            spec["train_seed"] = args.train_seed
        if args.heldout_seed is not None:
            spec["heldout_seed"] = args.heldout_seed
        if args.scene is not None:
            spec["scene"] = args.scene
        if args.load is not None:
            spec["load"] = args.load
        if args.threads is not None:
            spec["threads"] = args.threads
        if args.risk_alpha is not None:
            spec["risk_alpha"] = args.risk_alpha
        collect = dict(spec.get("collect", {}))
        offline = dict(spec.get("offline", {}))
        if args.collection_train_every_steps is not None:
            collect["train_every_steps"] = args.collection_train_every_steps
        if args.offline_steps is not None:
            offline["steps"] = args.offline_steps
        if args.batch_size is not None:
            collect["batch_size"] = args.batch_size
            offline["batch_size"] = args.batch_size
        if collect:
            spec["collect"] = collect
        if offline:
            spec["offline"] = offline
    _pinned_env()
    if args.operation == "cell":
        _cell_main(spec)
    elif args.operation == "fit":
        fit_main(spec)
    elif args.operation == "export":
        export_main()
    elif args.operation == "queue-risk-pair":
        risk_pair_main(spec, smoke=args.smoke)
    else:
        preflight(spec)


if __name__ == "__main__":
    main()
