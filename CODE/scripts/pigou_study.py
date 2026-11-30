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
FOUR_ALGORITHMS = ("C1", "C2", "C3", "C4")
FOUR_CONTRACTS = {
    "C1": "PA_MSC_DMD_V1", "C2": "IPA_PMC_MIRROR_V1",
    "C3": "PA_MSC_PAIR_V1", "C4": "AETHER_V1",
}
FOUR_ALGORITHM_NAMES = {
    "C1": "pa_msc_dmd", "C2": "ipa_pmc_mirror",
    "C3": "pa_msc_pair", "C4": "aether_rl",
}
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
    cfg["learning"].update(
        candidate_age_target_ms=spec.get("age_target_ms"),
        candidate_age_band_ms=float(spec.get("age_band_ms", 10.0)),
        candidate_age_fallback=str(spec.get("age_fallback", "real_async")),
    )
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
    if alg == "ANALYTIC":
        cfg["routing"]["policy"] = "info_physical"
        cfg["time_alignment"].update(
            enabled=True, arm="candidate", predictor="hold_last",
            state_source="advertised", queue_weight=4.0)
    if alg in FOUR_ALGORITHMS:
        contract = FOUR_CONTRACTS[alg]
        cfg["routing"].update(learning_enabled=True, contract=contract)
        cfg["learning"].update(
            algorithm=FOUR_ALGORITHM_NAMES[alg], seed=spec["train_seed"],
            obs_hops=1, include_last_hop=False, replay_size=int(spec.get("replay_size", 20000)),
            warmup_steps=int(spec.get("warmup_steps", 32)),
            batch_size=int(spec.get("batch_size", 32)),
            train_every_steps=int(spec.get("train_every_steps", 32)),
            lr=float(spec.get("lr", 3e-4)), clip_norm=spec.get("clip_norm", 5.0),
            gamma=float(spec.get("gamma", 1.0)), reward=spec.get("reward", "queue"),
            epsilon_start=float(spec.get("epsilon_start", 0.35)),
            epsilon_end=float(spec.get("epsilon_end", 0.02)),
            epsilon_decay_s=float(spec.get("epsilon_decay_s", 15.0)),
            target_update_interval=int(spec.get("target_update_interval", 200)),
            candidate_variant=str(spec.get("candidate_variant", "full")),
            candidate_gate_threshold=float(spec.get("gate_threshold", 0.5)),
            candidate_externality_coef=float(spec.get("externality_coef", 1.0)),
            candidate_tau_tail_ms=float(spec.get("tau_tail_ms", 400.0)),
            candidate_aux_weight=float(spec.get("aux_weight", 0.25)),
            candidate_team_advantage_weight=float(
                spec.get("team_advantage_weight", 0.5)),
            candidate_team_queue_weight=float(spec.get("team_queue_weight", 1.0)),
            candidate_team_drop_weight=float(spec.get("team_drop_weight", 2.0)),
            candidate_team_control_weight=float(
                spec.get("team_control_weight", 0.25)),
            candidate_team_tail_weight=float(
                spec.get("team_tail_weight", 10.0)),
            candidate_team_loss_weight=float(
                spec.get("team_loss_weight", 1.0)),
            candidate_team_good_weight=float(
                spec.get("team_good_weight", 1.0)),
            candidate_certified_no_removal=bool(
                spec.get("candidate_certified_no_removal", False)),
            candidate_detach_ext_grad=bool(
                spec.get("detach_ext_grad", True)),
            candidate_source_faithful=bool(
                spec.get("source_faithful", True)),
            candidate_fixed_variant=bool(spec.get("fixed_variant", False)),
            candidate_c1_overflow_coefficient=float(
                spec.get("c1_overflow_coefficient", 2.0)),
            candidate_gate_mode=str(spec.get("gate_mode", "learned")),
            candidate_control_mode=str(spec.get("control_mode", "gated")),
            candidate_shared_state=bool(spec.get("shared_state", False)),
            candidate_lambda_e=float(spec.get("lambda_e", 1.0)),
            candidate_uncertainty=bool(spec.get("uncertainty", True)),
            candidate_externality=bool(spec.get("externality", True)),
            candidate_label_max=int(spec.get("label_max", 10000)),
            candidate_label_horizon_ms=float(spec.get("label_horizon_ms", 100.0)),
            candidate_age_target_ms=spec.get("age_target_ms"),
            candidate_age_band_ms=float(spec.get("age_band_ms", 10.0)),
            candidate_age_fallback=str(spec.get("age_fallback", "real_async")),
        )
        if alg == "C2":
            for key in (
                    "tail_mode", "tail_alpha", "tail_step_ms", "tail_min_ms",
                    "tail_max_ms", "failure_constraint", "dual_cadence_rollouts",
                    "dual_step", "dual_max", "ipa_mode", "dual_application",
                    "ppo_epochs", "failure_penalty_ms", "advantage_alpha"):
                if f"c2_{key}" in spec:
                    cfg["learning"][f"candidate_c2_{key}"] = spec[f"c2_{key}"]
        if alg == "C1" and "c1_saturation_threshold" in spec:
            cfg["learning"]["candidate_c1_saturation_threshold"] = float(
                spec["c1_saturation_threshold"])
        if checkpoint is not None:
            if metadata is None or Path(metadata) != Path(checkpoint).with_name("metadata.json"):
                raise ValueError("four-routing checkpoint requires sibling metadata.json")
            cfg["learning"].update(
                mode="eval", checkpoint_path=str(checkpoint),
                checkpoint_sha256=sha(checkpoint),
                checkpoint_metadata_sha256=sha(metadata), fixed_inference=False,
                epsilon_start=0.0, epsilon_end=0.0,
            )
        elif resume is not None:
            manifest = Path(resume) / "resume-manifest.json"
            if not manifest.is_file():
                raise ValueError("four-routing resume requires resume-manifest.json")
            cfg["learning"].update(resume_path=str(resume), resume_sha256=sha(manifest))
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
            candidate_age_target_ms=spec.get("age_target_ms"),
            candidate_age_band_ms=float(spec.get("age_band_ms", 10.0)),
            candidate_age_fallback=str(spec.get("age_fallback", "real_async")),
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


def _nominal_hops(cfg, rows, *, per_packet=False):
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
    topology_step = cfg["topology"]["recompute_interval_s"]

    def bucket(now, step):
        return int(math.floor(float(now) / step))

    graph_cache = {}
    reverse_cache = {}
    egress_cache = {}
    distance_cache = {}
    by_od = {}
    packet_od = {}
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
        if per_packet:
            packet_od[int(row["packet_id"])] = key
    hops_by_od = {}
    covered = total = covered_bits = total_bit_hops = 0
    for (src, dst, time_bucket), (count, bit_sum) in by_od.items():
        at = time_bucket * egress_step
        topo_bucket = bucket(at, topology_step) if topology_step else time_bucket
        topo_at = topo_bucket * topology_step if topology_step else at
        if topo_bucket not in graph_cache:
            graph = routing.build_topology(
                geometry, sc["num_satellites"], lk["isl_dirs"],
                topo_at if topology_step else None)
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
            if per_packet:
                hops_by_od[(src, dst, time_bucket)] = hops
            total += count * hops
            total_bit_hops += bit_sum * hops
            covered += count
            covered_bits += bit_sum
    result = {"hops": total if covered == len(rows) else None,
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
    if per_packet:
        result["hops_by_pid"] = {
            pid: hops_by_od.get(key) for pid, key in packet_od.items()}
    return result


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
    algorithm = env["learning"]["algorithm"]
    four_candidate = spec["alg"] in FOUR_ALGORITHMS
    resources = [] if (four_candidate or env["routing"].get("local_forward_adapter", {}).get("capture")) else None
    timeline = [] if four_candidate else None
    decisions = [] if four_candidate else None
    result = kernel.run_simulation(
        resolved, rows, resource_sink=resources,
        learning_out_dir=sim / algorithm if algorithm != "none" else None,
        timeline_sink=timeline, decision_sink=decisions)
    rcp = receipt.write_run(str(sim), resolved, trace_bytes, manifest, result, rows)
    errors = receipt.verify_receipt_dir(str(sim))
    if not rcp["natural_end"] or not rcp["conservation_ok"] or errors:
        raise ValueError(f"unverified simulation {spec['alg']}: {rcp.get('error') or errors}")
    in_system_at_stop = int(rcp["fate_counts"].get("IN_SYSTEM_AT_STOP", 0))
    if in_system_at_stop and not spec.get("allow_in_system_at_stop"):
        raise ValueError("some offered data remains unsettled after the hard deadline and drain")
    if (spec["alg"] in LEARNERS or spec["alg"] in FOUR_ALGORITHMS or spec.get("online_ours")) \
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
    if four_candidate and resources is not None:
        import gzip
        with gzip.open(out / "resource-events.jsonl.gz", "wt", encoding="utf-8") as stream:
            for event in resources:
                stream.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
        if timeline is not None:
            with gzip.open(out / "timeline.jsonl.gz", "wt", encoding="utf-8") as stream:
                for event in timeline:
                    stream.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
        if decisions is not None:
            with gzip.open(out / "decisions.jsonl.gz", "wt", encoding="utf-8") as stream:
                for event in decisions:
                    stream.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
    elif resources is not None:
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
        "validation_seeds": [43, 44],
        "test_seeds": [42, 45],
        "duration_s": 36.0,
        "threads": 2,
        "risk_alpha": 0.75,
        "stop_after": "test",
        "queue_observation": {
            "source": "arrived_history",
            "age_ms": 50.0,
            "band_ms": 50.0,
            "fallback": "missing",
        },
        "convergence": {
            "queue_p99_abs_tol_s": 0.005,
            "queue_p99_rel_tol": 0.02,
            "queue_cvar_abs_tol_s": 0.005,
            "queue_cvar_rel_tol": 0.02,
            "pdr_abs_tol": 0.005,
            "loss_rel_tol": 0.02,
            "gradient_norm_rel_tol": 0.25,
            "probe_output_delta_max": 0.001,
        },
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
            "steps": 128,
            "checkpoint_steps": [128],
            "batch_size": 2,
            "lr": 0.0001,
            "target_update_interval": 16,
            "fast_train": True,
            "training_audit_every_steps": 16,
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
    """Validate training, validation-only selection, and untouched test splits."""
    if smoke:
        spec = _merge_mapping(
            _merge_mapping(_risk_pair_default_spec(), {
                "validation_seeds": [43], "test_seeds": [42]}),
            spec or {})
    if not isinstance(spec, dict):
        raise ValueError("queue-risk-pair spec must be an object")
    scene = str(spec.get("scene", "intersection"))
    load = str(spec.get("load", "medium"))
    if scene not in {
            "separated", "intersection", "dynamic", "pressure",
            "pressure_separated", "pressure_alternating",
            "pressure_alternating_stress", "pressure_alternating_severe",
            "pressure_alternating_buffer8", "pressure_corridor_switch",
            "pressure_corridor_switch_fast",
            "pressure_corridor_switch_fast_160",
            "pressure_corridor_switch_fast_165",
            "pressure_corridor_switch_fast_mid_buffer4",
            "pressure_corridor_switch_fast_mid",
            "pressure_corridor_switch_fast_severe",
            "pressure_corridor_switch_target20",
            "pressure_corridor_switch_buffer1m6",
            "pressure_corridor_switch_severe",
            "pressure_corridor_switch_buffer16",
            "pressure_corridor_switch_mid"}:
        raise ValueError("queue-risk-pair scene must use a supported stale-state workload")
    if load not in {"light", "medium", "edge", "overload"}:
        raise ValueError("queue-risk-pair load must be light, medium, edge, or overload")
    if load == "overload" and scene not in {
            "pressure", "pressure_separated", "pressure_alternating",
            "pressure_alternating_stress", "pressure_alternating_severe",
            "pressure_alternating_buffer8", "pressure_corridor_switch",
            "pressure_corridor_switch_fast",
            "pressure_corridor_switch_fast_160",
            "pressure_corridor_switch_fast_165",
            "pressure_corridor_switch_fast_mid_buffer4",
            "pressure_corridor_switch_fast_mid",
            "pressure_corridor_switch_fast_severe",
            "pressure_corridor_switch_target20",
            "pressure_corridor_switch_buffer1m6",
            "pressure_corridor_switch_severe",
            "pressure_corridor_switch_buffer16",
            "pressure_corridor_switch_mid"}:
        raise ValueError("overload is defined only for the pressure workload pair")
    train_seed = int(spec.get("train_seed", 11))
    validation_seeds = [int(value) for value in spec.get(
        "validation_seeds", [43, 44])]
    test_seeds = [int(value) for value in spec.get(
        "test_seeds", [42, 45])]
    if (len(set(validation_seeds)) != len(validation_seeds)
            or len(set(test_seeds)) != len(test_seeds)):
        raise ValueError("validation and test seeds must be unique")
    if train_seed in validation_seeds or train_seed in test_seeds:
        raise ValueError("training, validation, and test seeds must be disjoint")
    if set(validation_seeds) & set(test_seeds):
        raise ValueError("validation and test seeds must be disjoint")
    duration = float(spec.get("duration_s", 36.0))
    if duration != 36.0:
        raise ValueError("queue-risk-pair requires the supplied 36 s scenario")
    alpha = float(spec.get("risk_alpha", 0.75))
    if not 0.0 < alpha < 1.0:
        raise ValueError("risk_alpha must be in (0, 1)")
    eval_workers = int(spec.get("eval_workers", 4))
    if not 1 <= eval_workers <= 6:
        raise ValueError("eval_workers must be in [1, 6]")
    stop_after = str(spec.get("stop_after", "test"))
    if stop_after not in {"train", "validation", "test"}:
        raise ValueError("stop_after must be train, validation, or test")
    queue_observation = _merge_mapping({
        "source": "arrived_history",
        "age_ms": 50.0,
        "band_ms": 50.0,
        "fallback": "missing",
    }, spec.get("queue_observation", {}))
    if queue_observation.get("source") != "arrived_history":
        raise ValueError(
            "P0 queue observation source must be arrived_history; "
            "ideal_current is privileged and is not a fair arm")
    age_ms = float(queue_observation.get("age_ms", 50.0))
    band_ms = float(queue_observation.get("band_ms", 50.0))
    if not math.isfinite(age_ms) or age_ms < 0.0:
        raise ValueError("queue_observation.age_ms must be finite and >= 0")
    if not math.isfinite(band_ms) or band_ms <= 0.0:
        raise ValueError("queue_observation.band_ms must be finite and > 0")
    if str(queue_observation.get("fallback", "strict")) not in {
            "strict", "latest_arrived", "missing"}:
        raise ValueError(
            "queue_observation.fallback must be strict, latest_arrived, "
            "or missing")
    convergence = _merge_mapping({
        "queue_p99_abs_tol_s": 0.005,
        "queue_p99_rel_tol": 0.02,
        "queue_cvar_abs_tol_s": 0.005,
        "queue_cvar_rel_tol": 0.02,
        "pdr_abs_tol": 0.005,
        "loss_rel_tol": 0.02,
        "gradient_norm_rel_tol": 0.25,
        "probe_output_delta_max": 0.001,
    }, spec.get("convergence", {}))
    for name, value in convergence.items():
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(
                f"convergence.{name} must be finite and non-negative")
    offline = deepcopy(spec.get("offline", {}))
    steps = int(offline.get("steps", 8))
    checkpoint_steps = [int(value) for value in offline.get(
        "checkpoint_steps", [steps])]
    if not checkpoint_steps or checkpoint_steps != sorted(set(checkpoint_steps)):
        raise ValueError("offline.checkpoint_steps must be strictly increasing")
    if checkpoint_steps[-1] > steps:
        raise ValueError("offline.checkpoint_steps cannot exceed offline.steps")
    offline["steps"] = steps
    offline["checkpoint_steps"] = checkpoint_steps
    return {
        **deepcopy(spec), "scene": scene, "load": load,
        "train_seed": train_seed,
        "validation_seeds": validation_seeds, "test_seeds": test_seeds,
        "duration_s": duration, "risk_alpha": alpha,
        "stop_after": stop_after, "eval_workers": eval_workers,
        "queue_observation": {
            **queue_observation,
            "age_ms": age_ms, "band_ms": band_ms,
        },
        "convergence": convergence,
        "collect": deepcopy(spec.get("collect", {})),
        "offline": offline,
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
        "training_audit_every_steps": int(
            collect.get("training_audit_every_steps", 1000)),
        "queue_observation_source": "arrived_history",
        "queue_observation_age_ms": float(
            spec["queue_observation"]["age_ms"]),
        "queue_observation_band_ms": float(
            spec["queue_observation"]["band_ms"]),
        "queue_observation_fallback": str(
            spec["queue_observation"]["fallback"]),
    }
    if checkpoint is not None:
        cfg.update(
            mode="eval", fixed_inference=True,
            checkpoint_path=str(checkpoint), checkpoint_sha256=sha(checkpoint),
            checkpoint_metadata_sha256=sha(metadata),
            epsilon_start=0.0, epsilon_end=0.0)
    return cfg


def _risk_pair_offline_config(spec, objective, *, replay_rows, batch_size):
    """Build one offline training arm on the shared arrived-history contract."""
    offline = dict(spec.get("offline", {}))
    queue_observation = spec["queue_observation"]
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
        "training_audit_every_steps": int(
            offline.get("training_audit_every_steps", 1000)),
        "queue_observation_source": "arrived_history",
        "queue_observation_age_ms": float(queue_observation["age_ms"]),
        "queue_observation_band_ms": float(queue_observation["band_ms"]),
        "queue_observation_fallback": str(queue_observation["fallback"]),
    }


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


def _evaluate_queue_risk_artifact(task):
    root, scenario, spec, arm, artifact, objective, seed, split = task
    _set_threads(1)
    from CODE.leo_sim.queue_risk import summarize_queue_wait

    run = _run_built_scenario(
        root / "evaluation-runs" / split / f"s{seed}" / arm / (
            f"step-{artifact['step']}"),
        scenario,
        _risk_learning_config(
            spec, objective, mode="eval", seed=seed,
            checkpoint=Path(artifact["checkpoint"]),
            metadata=Path(artifact["metadata"])))
    ledgers = json.loads(
        (Path(run["run_dir"]) / "ledgers.json").read_text(
            encoding="utf-8"))
    offered = len(ledgers["packet_fates"])
    delivered = int(ledgers["congestion_metrics"]["delivered_packets"])
    failure_count = offered - delivered
    delays = sorted(
        row["e2e_s"]
        for row in ledgers["congestion_metrics"]["packets"].values()
        if "e2e_s" in row)
    demand = scenario["config"]["demand"]
    interval = demand["emission_end_s"] - demand["emission_start_s"]
    queue_observation = (ledgers.get("learning") or {}).get(
        "queue_observation")
    if not isinstance(queue_observation, dict):
        raise ValueError("queue-history run did not record observation audit")
    if not queue_observation.get("fair_band_coverage"):
        raise ValueError(
            "queue-history run contains observations outside the declared "
            "arrived-history age band")
    isl_starts = [event for event in ledgers["packet_events"]
                  if event["kind"] == "service_start" and event["stage"] == "isl"]
    return {
        "arm": arm,
        "checkpoint_step": int(artifact["step"]),
        "isl_starts_per_offered_packet": len(isl_starts) / offered,
        "isl_start_bit_hops": sum(event["bits"] for event in isl_starts),
        "split": split,
        "seed": seed,
        "run_dir": run["run_dir"],
        "receipt_sha256": sha(Path(run["run_dir"]) / "receipt.json"),
        "trace_sha256": run["trace_sha256"],
        "offered_packets": offered,
        "delivered_packets": delivered,
        "delivery_rate": float(delivered) / offered if offered else None,
        "binary_failure_count": int(failure_count),
        "binary_failure_rate": (
            float(failure_count) / offered if offered else None),
        "binary_failure_cost_is_objective": False,
        "delivered_p99_s": (
            delays[math.ceil(len(delays) * 0.99) - 1] if delays else None),
        "goodput_mbps": (
            ledgers["congestion_metrics"]["delivered_bits"] / interval / 1e6),
        "queue_wait": summarize_queue_wait(
            ledgers, alpha=spec["risk_alpha"]),
        "queue_observation": queue_observation,
    }


def risk_pair_main(spec, *, smoke=False):
    """Collect training seed once, train both arms, validate, then test."""
    spec = risk_pair_spec(spec, smoke=smoke)
    _set_threads(spec.get("threads", 2))

    import numpy as np
    from CODE.leo_sim.queue_risk import PAIR_ARMS, QUEUE_DELAY_CVAR
    from CODE.scripts import stale_state_scenarios
    root = _release_run_dir()
    train_seed = int(spec["train_seed"])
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
        return _risk_pair_offline_config(
            spec, objective, replay_rows=replay_rows,
            batch_size=batch_size)

    learners = {}
    first_objective = PAIR_ARMS[0][1]
    first = TensorflowPrimalCVaR(
        "PRIMAL", offline_cfg(first_objective), seed=train_seed)
    initial_weights = [value.copy() for value in first.online.get_weights()]
    initial_sha = first._parameter_sha256()
    learners[PAIR_ARMS[0][0]] = first
    for arm_name, objective in PAIR_ARMS[1:]:
        learner = TensorflowPrimalCVaR(
            "PRIMAL", offline_cfg(objective), seed=train_seed)
        learner.online.set_weights(initial_weights)
        learner.target.set_weights(initial_weights)
        if learner._parameter_sha256() != initial_sha:
            raise RuntimeError("paired arms did not start from identical weights")
        learners[arm_name] = learner

    checkpoint_steps = tuple(int(value) for value in offline["checkpoint_steps"])
    action_counts = [0] * 5
    with np.load(shared_replay, allow_pickle=False) as payload:
        sample_counts = np.bincount(
            np.asarray(payload["actions"], dtype=np.int64), minlength=5)
        action_counts = [int(value) for value in sample_counts]

    arm_results = {}
    for arm_name, objective in PAIR_ARMS:
        learner = learners[arm_name]
        saved = []

        def save_checkpoint(trained, *, _arm_name=arm_name):
            artifact_dir = root / "policies" / _arm_name / (
                f"step-{int(trained.train_steps)}")
            metadata = trained.save_and_verify(artifact_dir)
            audit_path = artifact_dir / "training-audit.json"
            _json_write(audit_path, {
                "schema": "leo-sim-primal-training-audit/v1",
                "train_seed": train_seed,
                "offline_steps": int(trained.train_steps),
                "batch_size": batch_size,
                "action_counts": action_counts,
                "action_fraction": [
                    count / max(1, sum(action_counts))
                    for count in action_counts],
                "audit_every_steps": int(trained.audit_every_steps),
                "rolling": list(trained.training_audit),
                "last_gradient_norm": trained.last_gradient_norm,
                "last_output_delta": trained.last_output_delta,
                "last_parameter_delta": trained.last_parameter_delta,
            })
            saved.append({
                "step": int(trained.train_steps),
                "artifact_dir": str(artifact_dir),
                "checkpoint": str(artifact_dir / "online.keras"),
                "checkpoint_sha256": sha(artifact_dir / "online.keras"),
                "metadata": str(artifact_dir / "metadata.json"),
                "metadata_sha256": sha(artifact_dir / "metadata.json"),
                "numpy_checkpoint_sha256": sha(artifact_dir / "online.npz"),
                "audit_path": str(audit_path),
                "audit_sha256": sha(audit_path),
                "trained_parameter_sha256": metadata["parameter_sha256"],
                "last_gradient_norm": trained.last_gradient_norm,
                "last_output_delta": trained.last_output_delta,
                "last_parameter_delta": trained.last_parameter_delta,
            })

        learner.train_from_replay_file(
            shared_replay, steps=steps,
            checkpoint_steps=checkpoint_steps,
            checkpoint_callback=save_checkpoint)
        if learner.train_steps != steps:
            raise RuntimeError(
                f"{arm_name} offline training did not execute all steps")
        arm_results[arm_name] = {
            "objective": objective,
            "risk_estimator": learner.risk_estimator,
            "initial_parameter_sha256": initial_sha,
            "requested_steps": steps,
            "checkpoints": saved,
        }

    # Durable stage boundary: a training-only invocation has already produced
    # verified weights and metadata, so later validation/evaluation can start as
    # an independently bounded stage.
    training_stage = {
        "schema": "leo-sim-queue-risk-training-stage/v1",
        "status": "completed",
        "train_seed": train_seed,
        "scene": scene,
        "load": load,
        "shared_replay_sha256": replay_sha,
        "shared_replay_rows": replay_rows,
        "checkpoint_steps": list(checkpoint_steps),
        "action_counts": action_counts,
        "arms": arm_results,
    }
    _json_write(root / "training-stage.json", training_stage)
    if spec["stop_after"] == "train":
        print(json.dumps({
            "status": "training_completed",
            "root": str(root),
            "report": str(root / "training-stage.json"),
        }, sort_keys=True), flush=True)
        return training_stage

    def evaluate_artifacts(artifacts, seeds, split):
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        input_by_seed = {
            seed: stale_state_scenarios.build(
                root / "evaluation-scenarios" / f"{split}-s{seed}",
                seed=seed, scene=scene, load=load)
            for seed in seeds
        }
        tasks = [
            (root, input_by_seed[seed], spec, arm, artifact,
             arm_results[arm]["objective"], seed, split)
            for arm, artifact in artifacts for seed in seeds
        ]
        if not tasks:
            return []
        with ProcessPoolExecutor(
                max_workers=min(spec["eval_workers"], len(tasks)),
                mp_context=get_context("spawn")) as pool:
            return list(pool.map(_evaluate_queue_risk_artifact, tasks))

    def aggregate(rows):
        def mean(path):
            values = []
            for row in rows:
                value = row
                for key in path:
                    value = value.get(key) if isinstance(value, dict) else None
                if value is not None and math.isfinite(float(value)):
                    values.append(float(value))
            return sum(values) / len(values) if values else None
        return {
            "seeds": [row["seed"] for row in rows],
            "pdr": mean(("delivery_rate",)),
            "queue_p99_s": mean(("queue_wait", "p99_s")),
            "queue_cvar_s": mean(("queue_wait", "cvar_s")),
            "queue_observation_coverage": all(
                bool(row["queue_observation"]["fair_band_coverage"])
                for row in rows),
            "runs": rows,
        }

    validation_jobs = [(arm, artifact) for arm, _ in PAIR_ARMS
                       for artifact in arm_results[arm]["checkpoints"]]
    validation_rows = evaluate_artifacts(
        validation_jobs, spec["validation_seeds"], "validation")
    validation = {arm: {} for arm, _ in PAIR_ARMS}
    for arm, artifact in validation_jobs:
        step = artifact["step"]
        rows = [row for row in validation_rows
                if row["arm"] == arm and row["checkpoint_step"] == step]
        validation[arm][step] = aggregate(rows)

    def audit_tail(path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rolling = payload.get("rolling") or []
        if not rolling:
            return None
        return rolling[-1]

    def convergence_between(arm_name, previous, current):
        left = validation[arm_name][previous]
        right = validation[arm_name][current]
        rules = spec["convergence"]

        def bounded_delta(new, old, abs_tol, rel_tol):
            if new is None or old is None:
                return False
            return abs(float(new) - float(old)) <= max(
                float(abs_tol), float(rel_tol) * abs(float(old)))

        queue_p99 = bounded_delta(
            right["queue_p99_s"], left["queue_p99_s"],
            rules["queue_p99_abs_tol_s"], rules["queue_p99_rel_tol"])
        queue_cvar = bounded_delta(
            right["queue_cvar_s"], left["queue_cvar_s"],
            rules["queue_cvar_abs_tol_s"], rules["queue_cvar_rel_tol"])
        pdr = (right["pdr"] is not None and left["pdr"] is not None
               and abs(right["pdr"] - left["pdr"]) <= rules["pdr_abs_tol"])
        previous_artifact = next(
            item for item in arm_results[arm_name]["checkpoints"]
            if item["step"] == previous)
        current_artifact = next(
            item for item in arm_results[arm_name]["checkpoints"]
            if item["step"] == current)
        previous_audit = audit_tail(previous_artifact["audit_path"])
        current_audit = audit_tail(current_artifact["audit_path"])
        loss_stable = gradient_stable = output_stable = False
        if previous_audit is not None and current_audit is not None:
            old_loss = float(previous_audit["total_loss"])
            new_loss = float(current_audit["total_loss"])
            loss_stable = abs(new_loss - old_loss) <= max(
                1e-12, rules["loss_rel_tol"] * abs(old_loss))
            old_grad = float(previous_audit["gradient_norm"])
            new_grad = float(current_audit["gradient_norm"])
            gradient_stable = abs(new_grad - old_grad) <= max(
                1e-12, rules["gradient_norm_rel_tol"] * abs(old_grad))
            output_stable = float(
                current_audit["probe_output_delta_linf"]) <= float(
                    rules["probe_output_delta_max"])
        return {
            "from_step": int(previous),
            "to_step": int(current),
            "queue_p99_stable": bool(queue_p99),
            "queue_cvar_stable": bool(queue_cvar),
            "pdr_stable": bool(pdr),
            "loss_stable": bool(loss_stable),
            "gradient_norm_stable": bool(gradient_stable),
            "probe_output_stable": bool(output_stable),
            "passed": bool(queue_p99 and queue_cvar and pdr and loss_stable
                           and gradient_stable and output_stable),
        }

    convergence = {}
    common_converged_steps = None
    for arm_name, _objective in PAIR_ARMS:
        steps = [
            int(item["step"])
            for item in arm_results[arm_name]["checkpoints"]]
        arm_checks = []
        passing = {steps[0]}
        for previous, current in zip(steps, steps[1:]):
            check = convergence_between(arm_name, previous, current)
            arm_checks.append(check)
            if check["passed"]:
                passing.add(current)
        convergence[arm_name] = {
            "checks": arm_checks,
            "passing_steps": sorted(passing),
            "converged": len(passing) > 1,
        }
        arm_steps = {
            int(item["step"])
            for item in arm_results[arm_name]["checkpoints"]}
        candidates = [step for step in sorted(arm_steps)
                      if all(
                          validation[other][step]["queue_observation_coverage"]
                          for other, _ in PAIR_ARMS)
                      and any(
                          isinstance(check, dict) and
                          check["to_step"] == step and check["passed"]
                          for check in convergence[arm_name]["checks"])]
        common_converged_steps = (
            candidates if common_converged_steps is None
            else [step for step in common_converged_steps if step in candidates])

    selected_step = (
        min(common_converged_steps) if common_converged_steps else None)
    if smoke and selected_step is None:
        selected_step = int(offline["checkpoint_steps"][-1])
        selection_status = "SMOKE_ONLY_CONVERGENCE_NOT_ASSESSED"
    elif selected_step is None:
        selection_status = "NOT_CONVERGED"
    else:
        selection_status = "VALIDATION_SELECTED"

    selected_artifacts = {
        arm: next(item for item in arm_results[arm]["checkpoints"]
                  if int(item["step"]) == int(selected_step))
        for arm, _objective in PAIR_ARMS
    } if selected_step is not None else {}
    test_results = {}
    if selected_step is not None and spec["stop_after"] == "test":
        rows = evaluate_artifacts(
            list(selected_artifacts.items()), spec["test_seeds"], "test")
        test_results = {arm: [row for row in rows if row["arm"] == arm]
                        for arm, _ in PAIR_ARMS}

    heldout_trace_hashes = {
        seed: {
            row["trace_sha256"]
            for arm in validation
            for step in validation[arm]
            for row in validation[arm][step]["runs"]
            if row["seed"] == seed
        }
        for seed in spec["validation_seeds"]
    }
    if any(len(values) != 1 for values in heldout_trace_hashes.values()):
        raise ValueError("validation arms/checkpoints did not share each trace")
    if test_results:
        test_trace_hashes = {
            seed: {row["trace_sha256"] for rows in test_results.values()
                   for row in rows if row["seed"] == seed}
            for seed in spec["test_seeds"]
        }
        if any(len(values) != 1 for values in test_trace_hashes.values()):
            raise ValueError("test arms did not share each trace")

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
            "train_seed": train_seed,
            "validation_seeds": spec["validation_seeds"],
            "test_seeds": spec["test_seeds"],
            "train_trace_sha256": train_scenario["trace_sha256"],
            "validation_trace_sha256_by_seed": {
                str(seed): next(iter(values))
                for seed, values in heldout_trace_hashes.items()},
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
            "validation_trace_equal_across_arms_checkpoints": True,
            "test_used_for_model_selection": False,
            "queue_observation_source": "arrived_history",
            "queue_observation_age_ms": float(
                spec["queue_observation"]["age_ms"]),
            "queue_observation_band_ms": float(
                spec["queue_observation"]["band_ms"]),
            "zero_age_arm_is_fair": False,
            "zero_age_limitation": (
                "no fair zero-age arm is emitted: exact current peer queue "
                "would use information that had not arrived through the "
                "advertised control contract"),
            "collection_train_every_steps": int(
                spec.get("collect", {}).get("train_every_steps", 1024)),
            "collection_warmup_steps": int(
                spec.get("collect", {}).get("warmup_steps", 1024)),
            "offline_train_steps": steps,
            "offline_checkpoint_steps": list(checkpoint_steps),
            "offline_batch_size": batch_size,
            "validation_evaluations_per_checkpoint": len(
                spec["validation_seeds"]),
            "train_seed": train_seed,
        },
        "stage_boundaries": {
            "training_completed_before_validation": True,
            "validation_completed_before_test": True,
            "stop_after": spec["stop_after"],
            "training_report": str(root / "training-stage.json"),
        },
        "convergence_contract": {
            "rules": spec["convergence"],
            "probing_split": "validation_only",
            "status": selection_status,
            "selected_step": selected_step,
            "arms": convergence,
            "test_not_used_for_selection": True,
        },
        "collection_run_dir": collected["run_dir"],
        "arms": arm_results,
        "validation": validation,
        "test": {
            "selection": selection_status,
            "selected_step": selected_step,
            "runs": test_results,
        },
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
    parser.add_argument("--validation-seeds", help="comma-separated, e.g. 43,44")
    parser.add_argument("--test-seeds", help="comma-separated, e.g. 42,45")
    parser.add_argument("--scene", choices=(
        "separated", "intersection", "dynamic", "pressure",
        "pressure_separated", "pressure_alternating",
        "pressure_alternating_stress", "pressure_alternating_severe",
        "pressure_alternating_buffer8", "pressure_corridor_switch",
        "pressure_corridor_switch_fast",
        "pressure_corridor_switch_fast_160",
        "pressure_corridor_switch_fast_165",
        "pressure_corridor_switch_fast_mid_buffer4",
        "pressure_corridor_switch_fast_mid",
        "pressure_corridor_switch_fast_severe",
        "pressure_corridor_switch_target20",
        "pressure_corridor_switch_buffer1m6",
        "pressure_corridor_switch_severe",
        "pressure_corridor_switch_buffer16", "pressure_corridor_switch_mid"))
    parser.add_argument("--load", choices=("light", "medium", "edge", "overload"))
    parser.add_argument("--collection-train-every-steps", type=int)
    parser.add_argument("--offline-steps", type=int)
    parser.add_argument("--checkpoint-steps", help="comma-separated cumulative steps")
    parser.add_argument("--queue-age-ms", type=float)
    parser.add_argument("--queue-band-ms", type=float)
    parser.add_argument(
        "--queue-fallback", choices=("strict", "latest_arrived", "missing"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--risk-alpha", type=float)
    parser.add_argument("--training-audit-every-steps", type=int)
    parser.add_argument(
        "--stop-after", choices=("train", "validation", "test"))
    args = parser.parse_args()
    spec = json.loads(args.spec)
    if args.operation == "queue-risk-pair":
        if args.train_seed is not None:
            spec["train_seed"] = args.train_seed
        if args.validation_seeds is not None:
            spec["validation_seeds"] = [
                int(value) for value in args.validation_seeds.split(",")
                if value.strip()]
        if args.test_seeds is not None:
            spec["test_seeds"] = [
                int(value) for value in args.test_seeds.split(",")
                if value.strip()]
        if args.scene is not None:
            spec["scene"] = args.scene
        if args.load is not None:
            spec["load"] = args.load
        if args.threads is not None:
            spec["threads"] = args.threads
        if args.risk_alpha is not None:
            spec["risk_alpha"] = args.risk_alpha
        if args.stop_after is not None:
            spec["stop_after"] = args.stop_after
        queue_observation = dict(spec.get("queue_observation", {}))
        if args.queue_age_ms is not None:
            queue_observation["age_ms"] = args.queue_age_ms
        if args.queue_band_ms is not None:
            queue_observation["band_ms"] = args.queue_band_ms
        if args.queue_fallback is not None:
            queue_observation["fallback"] = args.queue_fallback
        if queue_observation:
            spec["queue_observation"] = queue_observation
        collect = dict(spec.get("collect", {}))
        if args.training_audit_every_steps is not None:
            collect["training_audit_every_steps"] = args.training_audit_every_steps
        offline = dict(spec.get("offline", {}))
        if args.collection_train_every_steps is not None:
            collect["train_every_steps"] = args.collection_train_every_steps
        if args.offline_steps is not None:
            offline["steps"] = args.offline_steps
        if args.checkpoint_steps is not None:
            offline["checkpoint_steps"] = [
                int(value) for value in args.checkpoint_steps.split(",")
                if value.strip()]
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
