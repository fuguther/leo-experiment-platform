"""Training-only labels derived from the native kernel event trace.

No label is visible to an online observation.  Candidate offers are replayed
against the *actual* later attempted arrivals on the same directed resource;
the probe is virtual and its insertion is the only counterfactual.  The result
is a fixed-arrival local sensitivity label, not a whole-network do(a) oracle.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable

import numpy as np

from .pair_replay import (
    Arrival, Job, ServerState, background_tail_finite_difference,
    replay_probe_pair,
)

SCHEMA = "leo-sim-four-routing-labels/v1"


@dataclass(frozen=True)
class LabelBundle:
    by_key: dict[tuple[int, int, float], dict]
    summary: dict


def _resource(ev):
    return (int(ev["sat"]), str(ev["direction"]), int(ev["peer"]),
            int(ev["generation"]))


def _provenance(ev, horizon_s):
    payload = {
        "schema": SCHEMA,
        "sat": int(ev["sat"]),
        "direction": str(ev["direction"]),
        "peer": int(ev["peer"]),
        "generation": int(ev["generation"]),
        "decision_at": float(ev["at"]),
        "horizon_s": float(horizon_s),
        "scope": "fixed_arrival_single_isl",
    }
    return hashlib.sha256(
        (repr(sorted(payload.items()))).encode("utf-8")).hexdigest()


def _delivery_e2e_ms(results, rows):
    delivered = results.get("deliveries") or {}
    emitted = {int(row["packet_id"]): float(row["emit_time_s"]) for row in rows}
    out = {}
    for pid, rec in delivered.items():
        at = rec.get("delivered_at") if isinstance(rec, dict) else None
        if at is not None and int(pid) in emitted:
            out[int(pid)] = max(0.0, (float(at) - emitted[int(pid)]) * 1000.0)
    return out


def build_training_labels(
    result,
    rows,
    resource_events,
    *,
    horizon_s: float = 0.1,
    tau_tail_ms: float = 400.0,
    max_labels: int = 10_000,
    seed: int = 0,
) -> LabelBundle:
    if horizon_s <= 0 or tau_tail_ms < 0 or max_labels < 0:
        raise ValueError("invalid horizon/tail/max label settings")
    events = [ev for ev in resource_events if isinstance(ev, dict)]
    offers = [ev for ev in events if ev.get("kind") == "candidate_offer"]
    attempts = [ev for ev in events if ev.get("kind") == "attempt"]
    by_resource_attempts = {}
    # Candidate inspection is not a committed arrival, even if room=False.
    for ev in attempts:
        by_resource_attempts.setdefault(_resource(ev), []).append(ev)
    for values in by_resource_attempts.values():
        # Stable time sort retains the original arrival ordering on ties.
        values.sort(key=lambda item: float(item["at"]))
    e2e = _delivery_e2e_ms(result, rows)
    rng = np.random.default_rng(int(seed))
    if max_labels and len(offers) > max_labels:
        chosen = rng.choice(len(offers), size=max_labels, replace=False)
        offers = [offers[int(i)] for i in sorted(chosen)]
    labels = {}
    rows_by_pid = {int(row["packet_id"]): row for row in rows}
    accepted = 0
    for offer in offers:
        rid = _resource(offer)
        t = float(offer["at"])
        pid = int(offer["packet_id"])
        bits = int(offer["bits"])
        capacity = int(offer["capacity_bits"])
        rate = float(offer["rate_bps"])
        if capacity <= 0 or rate <= 0:
            continue
        current_id = offer.get("current_id")
        current_bits = offer.get("current_bits")
        current_remaining = offer.get("current_remaining_bits")
        current_control = bool(offer.get("current_control") or False)
        if current_id is None or current_bits is None:
            current = None
            current_remaining_int = 0
        else:
            current = Job(f"current:{current_id}", int(current_bits), current_control)
            if current_remaining is None:
                continue
            current_remaining_int = int(round(float(current_remaining)))
        waiting_data = tuple(
            Job(f"data:{i}", int(b)) for i, b in
            zip(offer.get("data_queue_ids", ()), offer.get("data_queue_sizes", ())))
        waiting_control = tuple(
            Job(f"ctrl:{i}", int(b), True) for i, b in
            zip(offer.get("control_queue_ids", ()), offer.get("control_queue_sizes", ())))
        future = []
        source = by_resource_attempts.get(rid, ())
        times = [float(ev["at"]) for ev in source]
        start = bisect_left(times, t)
        for ev in source[start:]:
            at = float(ev["at"])
            if at >= t + horizon_s:
                break
            if at < t:
                continue
            future_pid = int(ev.get("packet_id", -1))
            is_control = bool(ev.get("control", False))
            if not is_control and future_pid == pid:
                continue
            future.append(Arrival(
                max(0.0, at - t),
                Job(f"attempt:{'ctrl' if is_control else 'data'}:{future_pid}:{at:.9f}",
                    int(ev["bits"]), is_control)))
        state = ServerState(
            rate_bps=rate, waiting_capacity_bits=capacity,
            current=current, current_remaining_bits=current_remaining_int,
            waiting_data=waiting_data, waiting_control=waiting_control)
        try:
            label = replay_probe_pair(
                state, future, Job(f"probe:{pid}", bits), horizon_s,
                certified_contract=True, tie_order="completion_first")
        except ValueError:
            continue
        waiting_known = (
            float(offer.get("data_queue_bits", 0))
            + float(offer.get("control_queue_bits", 0))
            + (0.0 if offer.get("current_remaining_bits") is None
               else float(offer["current_remaining_bits"])))
        workload_norm = min(2.0, waiting_known / max(1.0, capacity))
        background_accepts = sum(
            1 for ev in future if bool(ev.job.control) is False)
        tails = 0
        for ev in future:
            if ev.job.control:
                continue
            qid = int(ev.job.id.split(":")[2])
            value = e2e.get(qid)
            if value is not None and value > tau_tail_ms:
                tails += 1
        overflow = int(label.delta_data_rejected + label.delta_control_rejected > 0)
        ext = (label.delta_data_residence_s + label.delta_control_residence_s
               + 2.0 * label.delta_data_rejected + 2.0 * label.delta_control_rejected)
        tail_delta = background_tail_finite_difference(
            float(label.self_time_s), ext, tau_tail_ms / 1000.0)
        target = {
            "self_time_s": float(label.self_time_s),
            "failure": float(label.failed_or_unfinished),
            "delta_data_residence_s": float(label.delta_data_residence_s),
            "delta_control_residence_s": float(label.delta_control_residence_s),
            "delta_data_rejected": int(label.delta_data_rejected),
            "delta_control_rejected": int(label.delta_control_rejected),
            "workload_norm": float(workload_norm),
            "n_bp": float(background_accepts),
            "n_tail": float(tails),
            "p_ovf": float(overflow),
            "externality_target": float(ext),
            "externality_valid": bool(math.isfinite(ext)),
            "tail_finite_difference_s": float(tail_delta),
            "provenance": _provenance(offer, horizon_s),
            "candidate_offset_s": 0.0,
        }
        key = (pid, int(offer["sat"]), round(t, 9))
        bucket = labels.setdefault(key, {"by_action": {}, "provenance": {}})
        bucket["by_action"][str(offer["direction"])] = target
        bucket["provenance"][str(offer["direction"])] = target["provenance"]
        accepted += 1
    summary = {
        "schema": SCHEMA,
        "offers_seen": len(offers),
        "attempts_seen": len(attempts),
        "labels_built": accepted,
        "keys": len(labels),
        "horizon_s": float(horizon_s),
        "tau_tail_ms": float(tau_tail_ms),
        "max_labels": int(max_labels),
        "scope": "fixed_arrival_single_isl_diagnostic",
        "not_a_whole_network_counterfactual": True,
    }
    return LabelBundle(labels, summary)
