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

from .pair_replay import Arrival, Job, ServerState, replay_probe_pair

SCHEMA = "leo-sim-four-routing-labels/v2"


def _reverse_scan_ipa(
    link_events: list[tuple[float, float, float, int, float]],
    b_bits: float,
    tau_tail_ms: float,
) -> tuple[list[int], list[int], list[int]]:
    """Source-faithful S2 reverse scan for one ordered link window."""
    if b_bits <= 0 or tau_tail_ms < 0:
        raise ValueError("invalid IPA buffer/tail scale")
    n = len(link_events)
    n_bp, n_tail, i_ovf = [0] * n, [0] * n, [0] * n
    for k in range(n - 2, -1, -1):
        _t, _w_before_next, w_after_next, drop_next, e2e_next = link_events[k + 1]
        if _w_before_next <= 1e-9:
            n_bp[k], n_tail[k], i_ovf[k] = 0, 0, 0
        elif drop_next or w_after_next >= b_bits - 1e-9:
            n_bp[k], n_tail[k], i_ovf[k] = 0, 0, 1
        else:
            n_bp[k] = 1 + n_bp[k + 1]
            n_tail[k] = (1 if e2e_next > tau_tail_ms else 0) + n_tail[k + 1]
            i_ovf[k] = i_ovf[k + 1]
    return n_bp, n_tail, i_ovf


def _c1_busy_target_for_offer(offer, native_service, replay_label, *, t,
                                horizon_s, bits_ref):
    """SF C1 busy-period proxy from a certified empty native boundary."""
    rid = _resource(offer)
    query_wait = (
        float(offer.get("data_queue_bits", 0))
        + float(offer.get("control_queue_bits", 0))
        + (0.0 if offer.get("current_remaining_bits") is None
           else float(offer["current_remaining_bits"])))
    boundary = None
    for ev in sorted(native_service,
                     key=lambda item: (float(item["at"]),
                                       int(item.get("event_sequence", -1)))):
        if _resource(ev) != rid or float(ev["at"]) < t:
            continue
        if float(ev["at"]) > t + horizon_s:
            break
        if not bool(ev.get("in_service", True)) and (
                int(ev.get("data_queue_bits", 1)) == 0
                and int(ev.get("control_queue_bits", 1)) == 0):
            boundary = float(ev["at"])
            break
    if boundary is None:
        return None
    rate = float(offer["rate_bps"])
    bits = float(offer["bits"])
    idle_work = max(0.0, rate * max(0.0, boundary - t) - query_wait)
    term = (bits / (rate * 0.1)) * idle_work / max(1, int(bits_ref))
    overflow = (float(replay_label.delta_data_rejected)
                + float(replay_label.delta_control_rejected))
    return {
        "c1_busy_externality": float(term + 2.0 * overflow),
        "c1_busy_end_s": float(boundary),
        "c1_valid": True,
        "c1_source": "native_empty_boundary_fixed_arrival_proxy",
    }


def _ipa_target_for_offer(offer, attempts, native_service, e2e, *, t,
                          horizon_s, tau_tail_ms):
    """Produce S2 counts only when a complete terminal native window exists."""
    rid = _resource(offer)
    query_wait = (
        float(offer.get("data_queue_bits", 0))
        + float(offer.get("control_queue_bits", 0))
        + (0.0 if offer.get("current_remaining_bits") is None
           else float(offer["current_remaining_bits"])))
    focal_e2e = e2e.get(int(offer.get("packet_id", -1)))
    if focal_e2e is None:
        return None
    window_attempts = sorted(
        (ev for ev in attempts
         if _resource(ev) == rid and t <= float(ev["at"]) < t + horizon_s
         and int(ev.get("packet_id", -1)) != int(offer.get("packet_id", -1))),
        key=lambda ev: (float(ev["at"]), int(ev.get("event_sequence", -1))))
    window_native = sorted(
        (ev for ev in native_service if _resource(ev) == rid
         and t <= float(ev["at"]) <= t + horizon_s),
        key=lambda ev: (float(ev["at"]), int(ev.get("event_sequence", -1))))
    if not window_native:
        return None
    terminal = window_native[-1]
    if bool(terminal.get("in_service", True)) or (
            int(terminal.get("data_queue_bits", 1)) != 0
            or int(terminal.get("control_queue_bits", 1)) != 0):
        return None
    events = [(0.0, query_wait, query_wait, 0, float(focal_e2e))]
    for ev in window_attempts:
        bits = int(ev.get("bits", 0))
        current = ev.get("current_remaining_bits_before")
        before = (float(ev.get("data_queue_bits_before", 0))
                  + float(ev.get("control_queue_bits_before", 0))
                  + (0.0 if current is None else float(current)))
        accepted = bool(ev.get("accepted", False))
        if accepted and not bool(ev.get("control", False)):
            tail_e2e = e2e.get(int(ev.get("packet_id", -1)))
            if tail_e2e is None:
                return None
        else:
            tail_e2e = 0.0
        events.append((float(ev["at"]) - t, before,
                       before + (bits if accepted else 0.0),
                       0 if accepted else 1, float(tail_e2e)))
    # A real empty boundary is required; otherwise this window is right-censored.
    events.append((horizon_s, 0.0, 0.0, 0, 0.0))
    n_bp, n_tail, i_ovf = _reverse_scan_ipa(
        events, float(offer["capacity_bits"]), float(tau_tail_ms))
    return {
        "ipa_valid": True,
        "n_bp": float(n_bp[0]),
        "n_tail": float(n_tail[0]),
        "p_ovf": float(i_ovf[0]),
        "ipa_source": "native_reverse_scan_s2",
    }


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
    bits_ref: int = 131_072,
) -> LabelBundle:
    if horizon_s <= 0 or tau_tail_ms < 0 or max_labels < 0:
        raise ValueError("invalid horizon/tail/max label settings")
    evidence_complete = bool(
        getattr(resource_events, "label_mode", False)
        and getattr(resource_events, "dropped_attempts", 1) == 0
        and getattr(resource_events, "dropped_native_events", 1) == 0
        and hasattr(resource_events, "native_service_events")
        and hasattr(resource_events, "topology_changes"))
    if not evidence_complete:
        return LabelBundle({}, {
            "schema": SCHEMA, "labels_built": 0, "keys": 0,
            "reason": "incomplete_native_evidence",
            "trace_complete": False,
            "native_service_events": int(len(getattr(
                resource_events, "native_service_events", ())))
        })
    events = [ev for ev in resource_events if isinstance(ev, dict)]
    offers = [
        ev for ev in events
        if ev.get("kind") == "candidate_offer"
        and ev.get("event_semantics", "candidate_query") == "candidate_query"]
    decisions = [
        ev for ev in events if ev.get("kind") == "candidate_decision"]
    # Only an actual accepted enqueue is a future background arrival.  A
    # candidate query (including one rejected by a full buffer) is not an
    # arrival and must never be replayed as if the packet reached the link.
    attempts = [
        ev for ev in events if ev.get("kind") == "attempt"]
    native_service = [
        ev for ev in events if ev.get("kind") == "native_service_event"]
    by_resource_attempts = {}
    for ev in attempts:
        by_resource_attempts.setdefault(_resource(ev), []).append(ev)
    for values in by_resource_attempts.values():
        values.sort(key=lambda item: (float(item["at"]),
                                      str(item.get("kind")), int(item.get("packet_id", -1))))
    e2e = _delivery_e2e_ms(result, rows)
    rng = np.random.default_rng(int(seed))
    if max_labels and len(offers) > max_labels:
        chosen = rng.choice(len(offers), size=max_labels, replace=False)
        offers = [offers[int(i)] for i in sorted(chosen)]
    labels = {}
    decision_by_key = {}
    for event in decisions:
        key = event.get("stable_decision_key")
        if key is None and event.get("packet_id") is not None:
            key = f"{int(event['packet_id'])}:{int(event.get('hop_index', 0))}"
        if key is not None:
            decision_by_key[key] = event
    chosen_attempt_matches = 0
    chosen_attempt_mismatches = 0
    unselected_attempt_mismatches = 0
    mismatch_details = []
    rejected_queries = 0
    chosen_queries = 0
    accepted = 0
    for offer in offers:
        if offer.get("admissible") is False or offer.get("room") is False:
            rejected_queries += 1
            continue
        stable_key = offer.get("stable_decision_key")
        decision_event = decision_by_key.get(stable_key)
        chosen = (
            offer.get("chosen") if offer.get("chosen") is not None
            else (None if decision_event is None else decision_event.get("chosen")))
        pid_for_query = int(offer["packet_id"])
        same_attempt = next(
            (ev for ev in attempts
             if ev.get("control") is False
             and int(ev.get("packet_id", -1)) == pid_for_query
             and _resource(ev) == _resource(offer)
             and abs(float(ev.get("at", -1.0)) - float(offer["at"])) <= 1e-9),
            None)
        is_chosen = bool(
            chosen is True or (
                isinstance(chosen, str) and chosen == str(offer["direction"])))
        if chosen is not None and is_chosen:
            chosen_queries += 1
            if same_attempt is None or int(same_attempt.get("bits", -1)) != int(offer["bits"]):
                chosen_attempt_mismatches += 1
            else:
                chosen_attempt_matches += 1
        elif chosen is not None and same_attempt is not None:
            unselected_attempt_mismatches += 1
            if len(mismatch_details) < 8:
                mismatch_details.append({
                    "packet_id": pid_for_query,
                    "decision_id": offer.get("decision_id"),
                    "stable_decision_key": stable_key,
                    "query_direction": offer.get("direction"),
                    "chosen": chosen,
                    "attempt_direction": same_attempt.get("direction"),
                    "attempt_control": same_attempt.get("control"),
                    "at": float(offer.get("at")),
                })
        if chosen is None:
            # A query in a no-legal-action branch has no committed action and
            # therefore no legal training label.
            continue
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
            if future_pid == pid:
                continue
            future.append(Arrival(
                max(0.0, at - t),
                Job(f"attempt:{future_pid}:{at:.9f}",
                    int(ev["bits"]), bool(ev.get("control", False)))))
        if not future:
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
            continue
        # The replay is not admitted to training merely because the Python
        # model returned a number.  Compare the factual base branch against the
        # native service exits for the background attempts in this window.
        future_by_id = {}
        for ev in future:
            future_by_id[ev.job.id] = float(ev.offset_s)
        native_done = []
        for ev in native_service:
            if ev.get("event") != "service_exit" or bool(ev.get("control", False)):
                continue
            if _resource(ev) != _resource(offer) or int(ev.get("packet_id", -1)) <= 0:
                continue
            relative = float(ev["at"]) - t
            if -1e-9 <= relative <= horizon_s + 1e-9:
                native_done.append((int(ev["packet_id"]), relative))
        base_done = [
            (job_id, completion)
            for job_id, completion in label.base.completed
            if job_id in future_by_id]
        done_match = True
        for pid_native, relative in native_done:
            match = next((completion for job_id, completion in base_done
                          if job_id.startswith(f"attempt:{pid_native}:")), None)
            if match is None or abs(float(match) - relative) > 1e-6:
                done_match = False
                break
        replay_checked = bool(future and native_done and done_match)
        ipa_target = _ipa_target_for_offer(
            offer, attempts, native_service, e2e,
            t=t, horizon_s=horizon_s, tau_tail_ms=tau_tail_ms)
        c1_target = _c1_busy_target_for_offer(
            offer, native_service, label, t=t, horizon_s=horizon_s,
            bits_ref=bits_ref)
        waiting_known = (
            float(offer.get("data_queue_bits", 0))
            + float(offer.get("control_queue_bits", 0))
            + (0.0 if offer.get("current_remaining_bits") is None
               else float(offer["current_remaining_bits"])))
        workload_norm = min(2.0, waiting_known / max(1.0, capacity))
        # IPA counts and tail finite differences are not inferred from the
        # background-arrival count.  Their producer is a separate certified
        # scan and remains masked until that producer exists.
        ext = (label.delta_data_residence_s + label.delta_control_residence_s
               + 2.0 * label.delta_data_rejected + 2.0 * label.delta_control_rejected)
        target = {
            "self_time_s": float(label.self_time_s),
            "resource_id": str(offer.get("resource_id", "")),
            "resource_scope": "first_hop_link",
            "query_at_s": float(t),
            "candidate_direction": str(offer["direction"]),
            "decision_id": offer.get("decision_id"),
            "stable_decision_key": stable_key,
            "hop_index": int(offer.get("hop_index", 0)),
            "sat": int(offer["sat"]),
            "peer": int(offer["peer"]),
            "generation": int(offer["generation"]),
            "horizon_s": float(horizon_s),
            "failure": float(label.failed_or_unfinished),
            "delta_data_residence_s": float(label.delta_data_residence_s),
            "delta_control_residence_s": float(label.delta_control_residence_s),
            "delta_data_rejected": int(label.delta_data_rejected),
            "delta_control_rejected": int(label.delta_control_rejected),
            "workload_norm": float(workload_norm),
            "n_bp": None if ipa_target is None else ipa_target["n_bp"],
            "n_tail": None if ipa_target is None else ipa_target["n_tail"],
            "p_ovf": None if ipa_target is None else ipa_target["p_ovf"],
            "ipa_valid": bool(ipa_target is not None),
            "ipa_source": None if ipa_target is None else ipa_target["ipa_source"],
            "replay_checked": replay_checked,
            "native_checked": replay_checked,
            "native_evidence_present": bool(native_service),
            "externality_target": float(ext),
            "externality_valid": bool(math.isfinite(ext)),
            "c1_busy_externality": (
                None if c1_target is None else c1_target["c1_busy_externality"]),
            "c1_busy_end_s": None if c1_target is None else c1_target["c1_busy_end_s"],
            "c1_valid": bool(c1_target is not None),
            "c1_source": None if c1_target is None else c1_target["c1_source"],
            "tail_finite_difference_s": None,
            "provenance": _provenance(offer, horizon_s),
            "candidate_offset_s": 0.0,
        }
        if not stable_key:
            stable_key = f"decision:{offer.get('decision_id')}"
        bucket = labels.setdefault(stable_key, {"by_action": {}, "provenance": {}})
        bucket["by_action"][str(offer["direction"])] = target
        bucket["provenance"][str(offer["direction"])] = target["provenance"]
        if offer.get("decision_id") is not None:
            labels.setdefault(f"decision:{offer['decision_id']}", bucket)
        accepted += 1
    consistency_error = (chosen_attempt_mismatches + unselected_attempt_mismatches) > 0
    summary = {
        "schema": SCHEMA,
        "offers_seen": len(offers),
        "admissible_queries": len(offers) - rejected_queries,
        "rejected_queries": rejected_queries,
        "chosen_queries": chosen_queries,
        "candidate_decisions_seen": len(decisions),
        "attempts_seen": len(attempts),
        "native_service_events": len(native_service),
        "replay_checked": sum(1 for bucket in labels.values()
                              for value in bucket.get("by_action", {}).values()
                              if value.get("replay_checked")),
        "c1_busy_checked": sum(1 for bucket in labels.values()
                               for value in bucket.get("by_action", {}).values()
                               if value.get("c1_valid")),
        "ipa_checked": sum(1 for bucket in labels.values()
                           for value in bucket.get("by_action", {}).values()
                           if value.get("ipa_valid")),
        "chosen_attempt_matches": chosen_attempt_matches,
        "chosen_attempt_mismatches": chosen_attempt_mismatches,
        "unselected_attempt_mismatches": unselected_attempt_mismatches,
        "attempt_consistency_ok": not consistency_error,
        "labels_built": accepted,
        "keys": len(labels),
        "horizon_s": float(horizon_s),
        "tau_tail_ms": float(tau_tail_ms),
        "max_labels": int(max_labels),
        "scope": "fixed_arrival_single_isl_first_hop_diagnostic",
        "not_a_whole_network_counterfactual": True,
        "candidate_queries_are_not_attempts": True,
        "proxy_fields_masked": True,
        "tie_order": "reject",
        "tie_order_certified": False,
        "mismatch_details": mismatch_details,
    }
    if consistency_error:
        raise ValueError(
            "candidate-query/attempt consistency failed: "
            f"chosen={chosen_attempt_mismatches}, "
            f"unselected={unselected_attempt_mismatches}, "
            f"details={mismatch_details}")
    return LabelBundle(labels, summary)
