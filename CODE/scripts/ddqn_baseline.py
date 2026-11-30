"""Run the four retained baseline arms on the native T1 simulator.

The retained study surface is deliberately small:

* ``ShortestPath``       - deterministic hop routing with no learner;
* ``QueueBackpressure``  - the queue-aware time-alignment policy;
* ``NeighborDDQN``       - per-satellite DDQN with directional one-hop state;
* ``GATDDQN``            - shared DDQN with the GAT graph observation.

No other learning algorithm is accepted.  Physical deadlines and retry are
forbidden, and the scenario is the calibrated 66-satellite, 6-plane, 780 km,
36 s, 2.4 Mbit ISL, 131072 bit workload used by the retained baseline study.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.leo_sim import experiment_evidence as evidence

ALGORITHMS = ("ShortestPath", "QueueBackpressure", "NeighborDDQN", "GATDDQN")
LEARNERS = frozenset({"NeighborDDQN", "GATDDQN"})
CONTRACTS = {"NeighborDDQN": "DirectionalNeighbor", "GATDDQN": "GAT"}
SCENE = "pressure_corridor_switch_fast_mid"
LOAD = "overload"
EVIDENCE_MODES = ("full", "summary")
DURATION_S = 36.0
ISL_BUFFER_BITS = 2_400_000
PACKET_BITS = 131_072
CONTROL_INTERVAL_S = 0.05


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _set_threads(threads: int) -> None:
    if threads < 1:
        raise ValueError("threads must be >= 1")
    for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS"):
        os.environ[name] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def _release_run_root() -> Path:
    tmpdir = os.environ.get("TMPDIR")
    if not tmpdir:
        raise ValueError("TMPDIR is required outside an explicit --output-dir")
    root = Path(tmpdir).resolve().parent
    if not (root / "run-manifest.json").is_file():
        raise ValueError("expected a T1 release-run directory")
    return root


def _run_identity() -> dict[str, Any]:
    root = _release_run_root()
    path = root / "run-manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        "run_manifest_sha256": _sha(path),
        "source_git_commit": manifest.get("source_git_commit"),
        "release_id": manifest.get("release_id"),
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
    }


def _input(name: str) -> Path | None:
    value = os.environ.get("T1_INPUT_" + name.upper().replace(".", "_").replace("-", "_"))
    return None if not value else Path(value)


def _build_config(output: Path, *, algorithm: str, seed: int,
                  train_seed: int, mode: str, threads: int,
                  checkpoint: Path | None, metadata: Path | None,
                  scene: str = SCENE, load: str = LOAD,
                  resume: Path | None = None,
                  age_target_ms: float | None = None,
                  scenario_out: dict[str, Any] | None = None) -> dict[str, Any]:
    from CODE.leo_sim import config as leo_config
    from CODE.scripts import stale_state_scenarios

    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    if mode not in {"train", "eval"}:
        raise ValueError("mode must be train or eval")
    if mode == "eval" and algorithm in LEARNERS and checkpoint is None:
        raise ValueError(f"{algorithm} eval requires a checkpoint")
    if mode == "train" and algorithm not in LEARNERS:
        raise ValueError(f"{algorithm} is a non-learning baseline; use eval mode")
    if checkpoint is not None and metadata is None:
        raise ValueError("checkpoint requires sibling metadata")
    if checkpoint is not None and metadata != checkpoint.with_name("metadata.json"):
        raise ValueError("checkpoint metadata must be the sibling metadata.json")

    scenario = stale_state_scenarios.build(
        output / "traffic", seed=int(seed), scene=str(scene), load=str(load))
    if scenario_out is not None:
        scenario_out.clear()
        scenario_out.update(scenario)
    raw = scenario["config"]
    raw["scenario"]["name"] = f"ddqn-baseline-{algorithm.lower()}-s{seed}"
    raw["outputs"]["out_dir"] = str(output / "sim")
    raw["demand"]["deadline_s"] = None
    raw["demand"]["research_deadline_s"] = None
    raw["demand"].pop("retry", None)
    raw["demand"]["packet_bits"] = PACKET_BITS
    raw["routing"].update(
        policy="hop", max_hops=64, ephemeris_egress_fallback=True,
        learning_enabled=algorithm in LEARNERS,
    )
    raw["control_plane"].update(
        enabled=True, vis_k=1, advertise_interval_s=CONTROL_INTERVAL_S,
        advertisement_protocol_version=2,
    )
    raw["execution"].update(
        decision_observation_mode="refresh", compute_delay_s=0.0,
        compute_servers_per_satellite=0,
    )
    raw["links"]["isl_queue_bits"] = ISL_BUFFER_BITS
    raw["learning"].pop("candidate_age_target_ms", None)
    raw["learning"].pop("candidate_age_band_ms", None)
    raw["learning"].pop("candidate_age_fallback", None)
    raw["time_alignment"]["min_observation_age_s"] = (
        None if age_target_ms is None else float(age_target_ms) / 1000.0)
    raw["time_alignment"].update(
        # Only the queue-aware analytic arm uses the shared TA scorer to
        # reorder candidates.  Learning arms receive the same age intervention
        # through their observation builder; topology-only shortest path uses
        # no control state and therefore cannot legitimately be age-reordered.
        enabled=(algorithm == "QueueBackpressure"),
        arm="candidate",
        predictor="hold_last",
        state_source="advertised",
        queue_weight=4.0,
        execution_mode="per_packet",
    )
    if algorithm in LEARNERS:
        raw["routing"]["contract"] = CONTRACTS[algorithm]
        scope = ("per_satellite" if algorithm == "NeighborDDQN" else "shared")
        raw["learning"].update(
            algorithm="ddqn", agent_scope=scope, seed=int(train_seed), obs_hops=1,
            include_last_hop=True, replay_size=50_000,
            warmup_steps=128, batch_size=32, train_every_steps=32,
            lr=0.001, clip_norm=10.0, gamma=1.0,
            reward="distance_progress_v1", distance_progress_weight=20.0,
            destination_neighbor_shortcut=True,
            epsilon_start=0.35 if mode == "train" else 0.0,
            epsilon_end=0.02 if mode == "train" else 0.0,
            epsilon_decay_s=15.0, target_update_interval=500,
        )
        if checkpoint is not None:
            raw["learning"].update(
                mode="eval", checkpoint_path=str(checkpoint),
                checkpoint_sha256=_sha(checkpoint),
                checkpoint_metadata_sha256=_sha(metadata),
                fixed_inference=True,
            )
        elif resume is not None:
            resume_manifest = Path(resume) / "manifest.json"
            if resume_manifest.is_symlink() or not resume_manifest.is_file():
                raise ValueError("resume directory lacks manifest.json")
            raw["learning"].update(
                resume_path=str(Path(resume)),
                resume_sha256=_sha(resume_manifest),
            )
        raw["learning"]["mode"] = "eval" if checkpoint is not None else "train"
    else:
        # ``none`` has no learner lifecycle; the top-level cell mode remains
        # eval, while the inert learning block keeps the simulator's canonical
        # training default so config validation does not invent a learner.
        raw["learning"].update(algorithm="none", mode="train")

    resolved = leo_config.resolve_config(raw)
    env = resolved["config"]
    if env["scenario"]["num_satellites"] != 66 or env["scenario"]["num_planes"] != 6:
        raise ValueError("baseline must use 66 satellites and 6 planes")
    if float(env["scenario"]["altitude_km"]) != 780.0:
        raise ValueError("baseline must use 780 km altitude")
    if float(env["scenario"]["duration_s"]) != DURATION_S:
        raise ValueError("baseline must use a 36 s simulation")
    if int(env["links"]["isl_queue_bits"]) != ISL_BUFFER_BITS:
        raise ValueError("baseline must use a 2.4 Mbit ISL buffer")
    if int(env["demand"]["packet_bits"]) != PACKET_BITS:
        raise ValueError("baseline must use 131072 bit packets")
    if float(env["control_plane"]["advertise_interval_s"]) != CONTROL_INTERVAL_S:
        raise ValueError("baseline must use a 50 ms advertisement interval")
    if env["demand"].get("deadline_s") is not None \
            or env["demand"].get("research_deadline_s") is not None:
        raise ValueError("baseline must disable physical and research deadlines")
    if "retry" in env["demand"] and env["demand"]["retry"] is not None:
        raise ValueError("baseline must disable retry")
    return resolved


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def _cohort_summary(rows: list[dict[str, Any]], result: dict[str, Any],
                    output_dir: Path) -> dict[str, Any]:
    fates = {int(pid): str(fate) for pid, fate in result["fates"].items()}
    deliveries = result.get("deliveries") or {}
    emitted = {
        int(row["packet_id"]): float(row["emit_time_s"])
        for row in rows
    }
    latencies = [
        float(event["delivered_at"]) - emitted[pid]
        for pid, event in deliveries.items()
        if pid in emitted and "delivered_at" in event
    ]
    offered = len(rows)
    delivered = len(deliveries)
    pending = sum(fate == "IN_SYSTEM_AT_STOP" for fate in fates.values())
    failed = offered - delivered - pending
    classes: dict[str, dict[str, Any]] = {}
    class_path = output_dir / "traffic" / "packet-classes.csv"
    if class_path.is_file():
        with class_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                pid = int(row["packet_id"])
                name = str(row.get("traffic_class") or "unknown")
                item = classes.setdefault(name, {
                    "offered_packets": 0, "delivered_packets": 0,
                    "failed_packets": 0, "pending_packets": 0,
                    "latencies_s": [],
                })
                item["offered_packets"] += 1
                fate = fates.get(pid, "IN_SYSTEM_AT_STOP")
                if fate == "DELIVERED" and pid in deliveries:
                    item["delivered_packets"] += 1
                    if pid in emitted:
                        item["latencies_s"].append(
                            float(deliveries[pid]["delivered_at"]) - emitted[pid])
                elif fate == "IN_SYSTEM_AT_STOP":
                    item["pending_packets"] += 1
                else:
                    item["failed_packets"] += 1
    for item in classes.values():
        group_latencies = item.pop("latencies_s")
        item["delivery_ratio"] = (
            item["delivered_packets"] / item["offered_packets"]
            if item["offered_packets"] else None)
        item["mean_latency_s"] = (
            sum(group_latencies) / len(group_latencies)
            if group_latencies else None)
        item["p99_latency_s"] = _percentile(group_latencies, 0.99)
    congestion = result.get("congestion_metrics") or {}
    congestion_summary = {
        key: value for key, value in congestion.items() if key != "packets"
    }
    return {
        "pdr": delivered / offered if offered else None,
        "pending_ratio": pending / offered if offered else None,
        "failed_packets": failed,
        "mean_latency_s": (
            sum(latencies) / len(latencies) if latencies else None),
        "p50_latency_s": _percentile(latencies, 0.50),
        "p95_latency_s": _percentile(latencies, 0.95),
        "p99_latency_s": _percentile(latencies, 0.99),
        "cvar95_latency_s": (
            sum(sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1):])
            / max(1, len(latencies) - max(
                0, math.ceil(0.95 * len(latencies)) - 1))
            if latencies else None),
        "traffic_classes": classes,
        "queue_area_bits_s": result.get("queue_area_bits_s"),
        "occupied": result.get("occupied"),
        "congestion_metrics_summary": congestion_summary,
        "topology_trace_events": len(result.get("topology_trace") or ()),
        "retry_reinjections": int(result.get("retry_reinjections", 0)),
    }


def _write_evidence(output_dir: Path, result: dict[str, Any],
                    rows: list[dict[str, Any]], scenario: dict[str, Any], *,
                    evidence_mode: str, packet_classes: dict[int, dict],
                    decisions: evidence.DecisionAggregator,
                    queues: evidence.QueueStateAggregator,
                    run_started: float) -> dict[str, Any]:
    """Persist compact scientific evidence and return its manifest."""
    stop_time = float(result.get("stop_time_s") or result.get("horizon_s") or DURATION_S)
    queues.finalize(stop_time)
    queues.close()
    decisions.close()

    packets = evidence.packet_outcome_rows(rows, result, packet_classes)
    services = evidence.service_window_rows(result)
    available = evidence.available_window_rows(result)
    topology = evidence.topology_rows(result)
    queue_rows = evidence.enrich_queue_summary(
        queues.summary_rows(), result, evidence.build_region_map(
            scenario, [row["link_id"] for row in queues.summary_rows()]),
        stop_time)
    region_map = evidence.build_region_map(
        scenario, [row["link_id"] for row in queue_rows])
    regions = evidence.aggregate_regions(queue_rows, stop_time)
    queue_window_count = queues.window_count

    packet_fields = [
        "pkt_id", "flow_id", "seq_num", "flow_type", "traffic_class",
        "layer", "od_phase", "source", "destination", "src_grid_id",
        "dst_grid_id", "size_bit", "t_gen_s", "t_ingress_s", "status",
        "raw_fate", "t_deliver_s", "e2e_delay_s", "queue_delay_s",
        "tx_delay_s", "prop_delay_s", "hop_count", "successful_isl_hops",
        "bit_hops_consumed", "failed_service_windows", "path",
        "sp_ref_hops", "detour_flag",
    ]
    service_fields = [
        "window_index", "pid", "status", "stage", "link_id", "start_s",
        "end_s", "duration_s", "rate_bps", "capacity_bits", "bits",
        "served_bits", "outcome",
    ]
    available_fields = [
        "window_index", "stage", "link_id", "start_s", "end_s",
        "duration_s", "rate_bps", "capacity_bits",
    ]
    topology_fields = ["at_s", "reason", "sat", "N", "S", "E", "W"]
    queue_fields = [
        "link_id", "sat", "direction", "peer", "generation_max",
        "region_tag", "dist_to_R0_hops", "observed_event_count",
        "observed_duration_s", "area_data_bits_s", "area_ctrl_bits_s",
        "area_total_bits_s", "mean_total_bits_full_horizon",
        "mean_total_bits_observed", "in_service_s", "max_data_bits",
        "max_ctrl_bits", "max_total_bits", "time_above_0_5_s",
        "time_above_0_7_s", "time_above_0_8_s", "served_bits",
        "available_capacity_bits", "available_time_s", "utilization",
        "service_windows", "stage", "retired_time_s",
    ]
    queue_window_fields = [
        "link_id", "window_index", "window_start_s", "window_end_s", "sat",
        "direction", "peer", "coverage_s", "data_area_bits_s",
        "ctrl_area_bits_s", "total_area_bits_s", "mean_data_bits",
        "mean_ctrl_bits", "mean_total_bits", "mean_occupancy_ratio",
        "in_service_s", "max_total_bits", "event_count", "complete_window",
    ]
    region_fields = [
        "region_tag", "link_count", "observed_link_count",
        "queue_area_data_bits_s", "queue_area_ctrl_bits_s",
        "queue_area_total_bits_s", "mean_queue_total_bits_full_horizon",
        "in_service_s", "served_bits", "available_capacity_bits",
        "utilization", "time_above_0_5_s", "time_above_0_7_s",
        "time_above_0_8_s",
    ]
    artifact_paths = {
        "packets": output_dir / "packets.csv.gz",
        "hop_windows": output_dir / "link-service-windows.csv.gz",
        "available_windows": output_dir / "link-available-windows.csv.gz",
        "topology": output_dir / "topology.csv.gz",
        "queue_summary": output_dir / "isl-queue-summary.csv.gz",
        "queue_windows_20ms": output_dir / "isl-queue-windows-20ms.csv.gz",
        "region_summary": output_dir / "region-summary.csv.gz",
        "region_map": output_dir / "exogenous-regions.json",
    }
    evidence.write_csv_gz(artifact_paths["packets"], packets, packet_fields)
    evidence.write_csv_gz(artifact_paths["hop_windows"], services, service_fields)
    evidence.write_csv_gz(
        artifact_paths["available_windows"], available, available_fields)
    evidence.write_csv_gz(artifact_paths["topology"], topology, topology_fields)
    evidence.write_csv_gz(
        artifact_paths["queue_summary"], queue_rows, queue_fields)
    evidence.write_csv_gz(
        artifact_paths["queue_windows_20ms"], queues.iter_window_rows(),
        queue_window_fields)
    evidence.write_csv_gz(
        artifact_paths["region_summary"], regions, region_fields)
    evidence.write_json(artifact_paths["region_map"], region_map)

    delivered_bits = sum(
        int(row["size_bit"]) for row in packets
        if row["status"] == "delivered")
    bit_hops = sum(int(row["bit_hops_consumed"]) for row in packets)
    by_flow: dict[str, list[tuple[int, float]]] = {}
    for row in packets:
        if row["status"] == "delivered" and row["flow_id"]:
            by_flow.setdefault(str(row["flow_id"]), []).append(
                (int(row["seq_num"]), float(row["t_deliver_s"])))
    reordered = 0
    reorder_extent = 0
    observed_seq = 0
    for values in by_flow.values():
        highest = None
        for seq_num, _ in sorted(values, key=lambda item: item[1]):
            observed_seq += 1
            if highest is not None and seq_num < highest:
                reordered += 1
                reorder_extent += highest - seq_num
            highest = seq_num if highest is None else max(highest, seq_num)
    latency_curve = sorted(
        float(row["e2e_delay_s"]) for row in packets
        if row["e2e_delay_s"] is not None)
    decision_summary = decisions.summary()
    if evidence_mode == "full":
        decision_summary["raw_decisions_path"] = "decisions.jsonl.gz"
    learning = result.get("learning") or {}
    horizon = float(result.get("horizon_s") or DURATION_S)
    control_bits = int(((result.get("control") or {}).get("totals") or {}).get(
        "offered_bits", 0))
    overhead = {
        "schema": "leo-baseline-overhead/v1",
        "wall_time_s": time.perf_counter() - run_started,
        "simulated_s": horizon,
        "wall_to_sim_ratio": (
            (time.perf_counter() - run_started) / horizon if horizon else None),
        "param_count_per_agent": learning.get("param_count_per_agent"),
        "param_count_total": learning.get("param_count_total"),
        "learning_train_steps": learning.get("train_steps"),
        "learning_transitions": learning.get("transitions"),
        "learning_decisions": learning.get("decisions"),
        "learning_action_timing": result.get("learning_action_timing"),
        "control_bits": control_bits,
        "control_bit_rate_mbps": control_bits / horizon / 1e6 if horizon else None,
        "macs_per_step": "NOT_AVAILABLE",
        "macs_per_step_reason": (
            "the retained TF graph does not expose a verified MAC counter; "
            "do not substitute a shape-only estimate"),
        "memory_rss_mib": None,
        "memory_rss_reason": "per-cell peak RSS is captured by the scheduler runner",
    }
    identity = {
        "schema": "leo-baseline-cell-evidence/v1",
        "algorithm": learning.get("algorithm") or "native_policy",
        "contract": learning.get("contract") or "native_policy",
        "objective": "distance_progress_v1" if learning.get("contract") else "native_policy",
        "packet_outcomes_complete": len(packets) == len(rows),
        "packet_count": len(packets),
        "hop_window_count": len(services),
        "available_window_count": len(available),
        "topology_snapshot_count": len(topology),
        "queue_window_s": queues.window_s,
        "queue_window_count": queue_window_count,
        "region_definition": "scenario_corridor_metadata_exogenous",
        "decision_source": "kernel_decision_sink_legal_mask",
        "future_information_used_for_evidence": False,
        "goodput_mbps": delivered_bits / horizon / 1e6 if horizon else None,
        "bit_hop_efficiency": (
            bit_hops / delivered_bits if delivered_bits else None),
        "reordered_packets": reordered,
        "delivered_sequence_incidence": observed_seq,
        "reordered_packet_ratio": (
            reordered / observed_seq if observed_seq else None),
        "mean_reordering_extent": (
            reorder_extent / reordered if reordered else None),
        "delivery_curve_s": latency_curve,
        "decisions": decision_summary,
        "regions": regions,
        "overhead": overhead,
        "not_computable": {
            "link_accepted_and_overflow_bits_by_window": (
                "the retained kernel does not expose pre-admission link offers; "
                "uses exact queue state, service windows and packet fates instead"),
            "macs_per_step": "no verified MAC counter",
        },
        "artifacts": {},
    }
    for key, path in artifact_paths.items():
        identity["artifacts"][key] = {
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": _sha(path),
        }
    if evidence_mode == "full":
        for key, raw in (
                ("decisions", output_dir / "decisions.jsonl.gz"),
                ("queue_events", output_dir / "isl-queue-events.jsonl.gz")):
            identity["artifacts"][key] = {
                "path": raw.name, "bytes": raw.stat().st_size,
                "sha256": _sha(raw)}
    evidence.write_json(output_dir / "evidence-manifest.json", identity)
    return identity


def run(*, output_dir: Path, algorithm: str, seed: int, train_seed: int,
        mode: str, threads: int, checkpoint: Path | None = None,
        metadata: Path | None = None, scene: str = SCENE, load: str = LOAD,
        resume: Path | None = None, evidence_mode: str = "full",
        age_target_ms: float | None = None) -> dict[str, Any]:
    if evidence_mode not in EVIDENCE_MODES:
        raise ValueError(f"evidence_mode must be one of {EVIDENCE_MODES}")
    _set_threads(threads)
    from CODE.leo_sim import kernel, receipt
    from CODE.leo_sim.batch import compile_run_trace

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    scenario_metadata: dict[str, Any] = {}
    resolved = _build_config(
        output_dir, algorithm=algorithm, seed=seed, train_seed=train_seed,
        mode=mode, threads=threads, checkpoint=checkpoint, metadata=metadata,
        scene=scene, load=load, resume=resume,
        age_target_ms=age_target_ms, scenario_out=scenario_metadata)
    sim = output_dir / "sim"
    sim.mkdir()
    manifest, trace_bytes, rows = compile_run_trace(resolved, str(sim))
    packet_classes = evidence.load_packet_classes(
        output_dir / "traffic" / "packet-classes.csv")
    traffic_classes = {
        pid: str(item.get("traffic_class") or "unknown")
        for pid, item in packet_classes.items()
    }
    raw_decisions = (
        output_dir / "decisions.jsonl.gz"
        if evidence_mode == "full" else None)
    decisions = evidence.DecisionAggregator(
        raw_path=raw_decisions, traffic_classes=traffic_classes)
    queues = evidence.QueueStateAggregator(
        buffer_bits=int(resolved["config"]["links"]["isl_queue_bits"]),
        window_s=0.02,
        raw_path=(output_dir / "isl-queue-events.jsonl.gz"
                  if evidence_mode == "full" else None))
    learner_dir = sim / "ddqn" if algorithm in LEARNERS else None
    run_started = time.perf_counter()
    result = kernel.run_simulation(
        resolved, rows, learning_out_dir=learner_dir,
        decision_sink=decisions, resource_sink=queues)
    if evidence_mode == "full":
        rcp = receipt.write_run(
            str(sim), resolved, trace_bytes, manifest, result, rows)
        errors = receipt.verify_receipt_dir(str(sim))
        if errors or not rcp["natural_end"] or not rcp["conservation_ok"]:
            raise RuntimeError(
                f"baseline receipt failed: {errors or rcp.get('error') or rcp}")
        receipt_sha = _sha(sim / "receipt.json")
    else:
        rcp = {
            "natural_end": bool(result["natural_end"]),
            "conservation_ok": bool(
                result.get("totals")
                and result["totals"].get("offered_bits")
                == result["totals"].get("delivered_bits", 0)
                + result["totals"].get("terminal_loss_bits", 0)
                + result["totals"].get("in_system_bits_at_stop", 0)),
            "fate_counts": result["fate_counts"],
            "totals": result["totals"],
        }
        if not rcp["natural_end"] or not rcp["conservation_ok"]:
            raise RuntimeError("summary-mode run did not conserve the offered cohort")
        receipt_sha = None

    evidence_manifest = _write_evidence(
        output_dir, result, rows, scenario_metadata,
        evidence_mode=evidence_mode, packet_classes=packet_classes,
        decisions=decisions, queues=queues, run_started=run_started)
    learning = result.get("learning") or {}
    checkpoint_path = metadata_path = checkpoint_sha = None
    if algorithm in LEARNERS:
        checkpoint_path = sim / "ddqn" / "online.keras"
        metadata_path = sim / "ddqn" / "metadata.json"
        if not checkpoint_path.is_file() or not metadata_path.is_file():
            raise RuntimeError(f"{algorithm} did not produce a checkpoint")
        checkpoint_sha = _sha(checkpoint_path)
    fate = rcp["fate_counts"]
    offered = int((rcp.get("totals") or {}).get("offered_bits", 0))
    delivered = int(fate.get("DELIVERED", 0))
    config_sha256 = hashlib.sha256(json.dumps(
        resolved, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")).hexdigest()
    summary = {
        "schema": "leo-ddqn-baseline-cell/v1",
        "algorithm": algorithm,
        "contract": CONTRACTS.get(algorithm, "native_policy"),
        "mode": mode,
        "environment_seed": int(seed),
        "train_seed": int(train_seed),
        "scenario": str(scene),
        "load": str(load),
        "age_target_ms": age_target_ms,
        "physical_contract": {
            "num_satellites": int(resolved["config"]["scenario"]["num_satellites"]),
            "num_planes": int(resolved["config"]["scenario"]["num_planes"]),
            "altitude_km": float(resolved["config"]["scenario"]["altitude_km"]),
            "duration_s": float(resolved["config"]["scenario"]["duration_s"]),
            "packet_bits": int(resolved["config"]["demand"]["packet_bits"]),
            "isl_queue_bits": int(resolved["config"]["links"]["isl_queue_bits"]),
            "advertise_interval_s": float(
                resolved["config"]["control_plane"]["advertise_interval_s"]),
            "deadline_s": resolved["config"]["demand"].get("deadline_s"),
            "research_deadline_s": resolved["config"]["demand"].get(
                "research_deadline_s"),
            "retry": resolved["config"]["demand"].get("retry"),
        },
        "receipt_sha256": receipt_sha,
        "trace_sha256": _sha(sim / "trace.csv"),
        "config_sha256": config_sha256,
        "code_sha256": receipt.code_sha256(),
        "run_identity": _run_identity(),
        "natural_end": bool(rcp["natural_end"]),
        "conservation_ok": bool(rcp["conservation_ok"]),
        "fate_counts": fate,
        "offered_packets": len(rows),
        "offered_bits": offered,
        "delivered_packets": delivered,
        "delivery_ratio": delivered / len(rows) if rows else None,
        "control_bits": int(((result.get("control") or {}).get("totals") or {}).get(
            "offered_bits", 0)),
        "learning": learning,
        "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "metadata": None if metadata_path is None else str(metadata_path),
        "performance_claim_eligible": False,
        "evidence_mode": evidence_mode,
        "evidence": evidence_manifest,
        "evidence_manifest_sha256": _sha(
            output_dir / "evidence-manifest.json"),
        "claim_boundary": (
            "single-cell baseline smoke/diagnostic; not a formal run, convergence "
            "result, or multi-seed performance comparison"),
    }
    summary.update(_cohort_summary(rows, result, output_dir))
    history = list(learning.get("training_history") or ())
    history_path = output_dir / "training-history.jsonl.gz"
    with gzip.open(history_path, "wt", encoding="utf-8", compresslevel=6) as stream:
        for row in history:
            stream.write(json.dumps(
                row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    summary["training_history_path"] = history_path.name
    summary["training_history_rows"] = len(history)
    _json_write(output_dir / "summary.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--mode", choices=("train", "eval"), required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--load", choices=("light", "medium", "edge", "overload"), default=LOAD)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--evidence-mode", choices=EVIDENCE_MODES, default="full")
    parser.add_argument("--age-target-ms", type=float)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    checkpoint = args.checkpoint or _input("online.keras")
    metadata = args.metadata or _input("metadata.json")
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = _release_run_root() / "baseline" / f"{args.algorithm}-{args.mode}"
    summary = run(
        output_dir=output_dir, algorithm=args.algorithm, seed=args.seed,
        train_seed=args.train_seed, mode=args.mode, threads=args.threads,
        checkpoint=checkpoint, metadata=metadata, scene=args.scene,
        load=args.load, resume=args.resume_dir,
        evidence_mode=args.evidence_mode, age_target_ms=args.age_target_ms)
    print(json.dumps({
        "algorithm": summary["algorithm"],
        "mode": summary["mode"],
        "delivery_ratio": summary["delivery_ratio"],
        "receipt_sha256": summary["receipt_sha256"],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "summary": str(output_dir / "summary.json"),
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
