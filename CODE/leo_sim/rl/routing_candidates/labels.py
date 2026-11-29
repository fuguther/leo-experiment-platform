"""Training-only labels derived from the native kernel event trace.

No label is visible to an online observation.  Candidate offers are replayed
against the *actual* later attempted arrivals on the same directed resource;
the probe is virtual and its insertion is the only counterfactual.  The result
is a fixed-arrival local sensitivity label, not a whole-network do(a) oracle.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import json
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable

import numpy as np

from .pair_replay import (
    Arrival, Job, ServerState, background_tail_finite_difference,
    replay_probe_pair,
)

SCHEMA = "leo-sim-four-routing-labels/v2"


@dataclass(frozen=True)
class LabelBundle:
    by_key: dict[tuple[int, int, float], dict]
    summary: dict


def _resource(ev):
    return (int(ev["sat"]), str(ev["direction"]), int(ev["peer"]),
            int(ev["generation"]))


def _provenance(ev, horizon_s, attempts, service_events):
    payload = {
        "schema": SCHEMA,
        "sat": int(ev["sat"]),
        "direction": str(ev["direction"]),
        "peer": int(ev["peer"]),
        "generation": int(ev["generation"]),
        "decision_at": float(ev["at"]),
        "horizon_s": float(horizon_s),
        "scope": "native_checked_fixed_arrival_single_isl",
        "snapshot": ev,
        "attempts": attempts,
        "service_events": service_events,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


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
    # A sampled/truncated future arrival or service stream is not a valid
    # background trajectory. A plain iterable has no completeness guarantee.
    complete = (hasattr(resource_events, "native_service_events")
                and hasattr(resource_events, "topology_changes")
                and getattr(resource_events, "label_mode", False)
                and getattr(resource_events, "dropped_attempts", 1) == 0
                and getattr(resource_events, "dropped_native_events", 1) == 0)
    if not complete:
        return LabelBundle({}, {"schema": SCHEMA, "labels_built": 0,
            "keys": 0, "reason": "incomplete_native_evidence", "trace_complete": False})
    events = [ev for ev in resource_events if isinstance(ev, dict)]
    offers = [ev for ev in events if ev.get("kind") == "candidate_offer"]
    attempts = [ev for ev in events if ev.get("kind") == "attempt"]
    services = [ev for ev in events if ev.get("kind") == "native_service_event"]
    by_resource_services = {}
    for ev in services:
        by_resource_services.setdefault(_resource(ev), []).append(ev)
    for values in by_resource_services.values():
        values.sort(key=lambda ev: (float(ev["at"]), int(ev["event_sequence"])))
    service_keys = {rid: [(float(e["at"]), int(e["event_sequence"])) for e in values]
                    for rid, values in by_resource_services.items()}
    topology_changes = sorted(resource_events.topology_changes)
    by_resource_attempts = {}
    # Candidate inspection is not a committed arrival, even if room=False.
    for ev in attempts:
        by_resource_attempts.setdefault(_resource(ev), []).append(ev)
    for values in by_resource_attempts.values():
        # Stable time sort retains the original arrival ordering on ties.
        values.sort(key=lambda item: (float(item["at"]), int(item["event_sequence"])))
    attempt_keys = {rid: [(float(e["at"]), int(e["event_sequence"])) for e in values]
                    for rid, values in by_resource_attempts.items()}
    e2e = _delivery_e2e_ms(result, rows)
    rng = np.random.default_rng(int(seed))
    if max_labels == 0:
        return LabelBundle({}, {"schema": SCHEMA, "labels_built": 0,
                                "keys": 0, "reason": "disabled"})
    if len(offers) > max_labels:
        chosen = rng.choice(len(offers), size=max_labels, replace=False)
        offers = [offers[int(i)] for i in sorted(chosen)]
    labels = {}
    rows_by_pid = {int(row["packet_id"]): row for row in rows}
    accepted = 0
    invalid = Counter()
    seen = Counter((int(ev["packet_id"]), int(ev["sat"]), round(float(ev["at"]), 9),
                    str(ev["direction"])) for ev in offers)
    for offer in offers:
        rid = _resource(offer)
        t = float(offer["at"])
        pid = int(offer["packet_id"])
        bits = int(offer["bits"])
        capacity = int(offer["capacity_bits"])
        rate = float(offer["rate_bps"])
        end = t + horizon_s
        if offer.get("certified_until") is None or float(offer["certified_until"]) + 1e-12 < end:
            invalid["physical_window_not_certified"] += 1
            continue
        if seen[(pid, int(offer["sat"]), round(t, 9), str(offer["direction"]))] != 1:
            invalid["ambiguous_decision_key"] += 1
            continue
        i = bisect_right(topology_changes, t)
        if i < len(topology_changes) and topology_changes[i] <= end:
            invalid["topology_change"] += 1
            continue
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
            current = Job(f"{'ctrl' if current_control else 'data'}:{current_id}", int(current_bits), current_control)
            if current_remaining is None:
                continue
            current_remaining_int = int(round(float(current_remaining)))
        waiting_data = tuple(
            Job(f"data:{i}", int(b)) for i, b in
            zip(offer.get("data_queue_ids", ()), offer.get("data_queue_sizes", ())))
        waiting_control = tuple(
            Job(f"ctrl:{i}", int(b), True) for i, b in
            zip(offer.get("control_queue_ids", ()), offer.get("control_queue_sizes", ())))
        # Baseline is the ACTUAL observed background, including the factual
        # selected focal enqueue if it occurred here.  Insert a distinct virtual
        # probe only in the second replay. This is not do(selected vs unselected).
        future = []
        source = by_resource_attempts.get(rid, ())
        order_key = (t, int(offer["event_sequence"]))
        start = bisect_right(attempt_keys.get(rid, ()), order_key)
        future_events = []
        for ev in source[start:]:
            if float(ev["at"]) >= end:
                break
            future_events.append(ev)
        if any(ev.get("expiry_at") is not None and float(ev["expiry_at"]) <= end
               for ev in future_events):
            invalid["expiry_in_window"] += 1
            continue
        for ev in future_events:
            at = float(ev["at"])
            future_pid = int(ev["packet_id"])
            is_control = bool(ev.get("control", False))
            future.append(Arrival(max(0.0, at - t),
                Job(f"{'ctrl' if is_control else 'data'}:{future_pid}",
                    int(ev["bits"]), is_control)))
        observed_service = []
        start_service = bisect_right(service_keys.get(rid, ()), order_key)
        for ev in by_resource_services.get(rid, ())[start_service:]:
            if float(ev["at"]) > end:
                break
            observed_service.append(ev)
        if any(ev.get("retired") or ev["event"] not in {
                "enqueue_data", "enqueue_control", "dequeue_for_service",
                "transmission_start", "service_exit"} or
               (ev["event"] == "service_exit" and ev.get("outcome") != "ok")
               for ev in observed_service):
            invalid["unsupported_native_event"] += 1
            continue
        state = ServerState(
            rate_bps=rate, waiting_capacity_bits=capacity,
            current=current, current_remaining_bits=current_remaining_int,
            waiting_data=waiting_data, waiting_control=waiting_control)
        try:
            label = replay_probe_pair(
                state, future, Job(f"probe:{pid}", bits), horizon_s,
                certified_contract=True, tie_order="reject")
        except ValueError:
            invalid["replay_precondition_or_tie"] += 1
            continue
        # Validate the factual/base replay against native completions AND
        # rejected attempts. Compare identifiers and times, not only totals.
        native_done = [(f"{'ctrl' if ev['control'] else 'data'}:{ev['packet_id']}",
                        float(ev["at"]) - t) for ev in observed_service
                       if ev["event"] == "service_exit"]
        native_rejected = [(a.job.id, a.offset_s)
                           for a, ev in zip(future, future_events)
                           if not bool(ev["accepted"])]
        def same_events(left, right):
            left, right = sorted(left), sorted(right)
            return (len(left) == len(right) and all(
                a == b and abs(x - y) <= max(1e-9, 1.0 / rate)
                for (a, x), (b, y) in zip(left, right)))
        if (not same_events(label.base.completed, native_done)
                or not same_events(label.base.rejected, native_rejected)):
            invalid["native_base_mismatch"] += 1
            continue
        waiting_known = (
            float(offer.get("data_queue_bits", 0))
            + float(offer.get("control_queue_bits", 0))
            + (0.0 if offer.get("current_remaining_bits") is None
               else float(offer["current_remaining_bits"])))
        workload_norm = min(2.0, waiting_known / max(1.0, capacity))
        # A finite packet insertion is not the fluid IPA derivative.
        # Do not generate fabricated busy-period counts or global tail labels.
        overflow = int(label.delta_data_rejected + label.delta_control_rejected > 0)
        ext = (label.delta_data_residence_s + label.delta_control_residence_s
               + 2.0 * label.delta_data_rejected + 2.0 * label.delta_control_rejected)
        # This cost is local and signed; it does not equal a team advantage.
        target = {
            "self_time_s": float(label.self_time_s),
            "failure": float(label.failed_or_unfinished),
            "delta_data_residence_s": float(label.delta_data_residence_s),
            "delta_control_residence_s": float(label.delta_control_residence_s),
            "delta_data_rejected": int(label.delta_data_rejected),
            "delta_control_rejected": int(label.delta_control_rejected),
            "workload_norm": float(workload_norm),
            "workload_bits": float(waiting_known),
            "rate_bps": float(rate),
            "native_checked": True,
            "ipa_valid": False,
            "n_bp": None,
            "n_tail": None,
            "p_ovf": None,
            "finite_probe_overflow": float(overflow),
            "externality_target": float(ext),
            "externality_valid": bool(math.isfinite(ext)),
            "tail_finite_difference_s": None,
            "provenance": _provenance(offer, horizon_s, future_events, observed_service),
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
        "trace_complete": True,
        "invalid_reasons": dict(invalid),
        "native_checked_labels": accepted,
        "ipa_labels_available": False,
    }
    return LabelBundle(labels, summary)
