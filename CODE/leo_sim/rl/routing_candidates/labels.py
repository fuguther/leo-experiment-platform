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
from typing import Iterable, Mapping, Sequence

import numpy as np

from .pair_replay import (
    Arrival, Job, ServerState, background_tail_finite_difference,
    replay_probe_pair,
)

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
                                horizon_s, bits_ref, overflow_coefficient=2.0):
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
        "c1_busy_externality": float(term + overflow_coefficient * overflow),
        "c1_busy_end_s": float(boundary),
        "c1_overflow_count": float(overflow),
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
    # The reverse scan needs a real terminal service boundary.  A queue
    # snapshot merely being present is not enough: the last event must be an
    # actual service exit that leaves both waiting queues empty and no packet
    # in service.  Otherwise the window is right-censored and has no suffix
    # reset to anchor the backward recursion.
    if (str(terminal.get("event")) != "service_exit"
            or bool(terminal.get("in_service", True))
            or int(terminal.get("data_queue_bits", 1)) != 0
            or int(terminal.get("control_queue_bits", 1)) != 0):
        return None
    events = [(0.0, query_wait, query_wait, 0, float(focal_e2e))]
    terminal_at = float(terminal["at"])
    for ev in window_attempts:
        if float(ev["at"]) > terminal_at + 1e-12:
            continue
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
    # Use the actual native empty boundary.  Adding a synthetic empty event at
    # H would overwrite a real earlier reset and manufacture busy-period counts.
    events.append((max(0.0, terminal_at - t), 0.0, 0.0, 0, 0.0))
    events.sort(key=lambda event: event[0])
    n_bp, n_tail, i_ovf = _reverse_scan_ipa(
        events, float(offer["capacity_bits"]), float(tau_tail_ms))
    return {
        "ipa_valid": True,
        "n_bp": float(n_bp[0]),
        "n_tail": float(n_tail[0]),
        "p_ovf": float(i_ovf[0]),
        "ipa_source": "native_reverse_scan_s2",
    }


C2_IPA_MODES = ("checked_only", "whole_packet_proxy", "auto")


def build_c2_ipa_target(
    offer: Mapping,
    attempts: Sequence[Mapping],
    native_service: Sequence[Mapping],
    e2e: Mapping[int, float],
    *,
    t: float,
    horizon_s: float,
    tau_tail_ms: float,
    fluid_events: Sequence[object] | None = None,
    ipa_mode: str = "checked_only",
) -> dict:
    """Build one C2 target with an explicit evidence domain.

    ``checked_fluid`` is produced only from caller-supplied eligible fluid
    events through the source-faithful ``extract_sfm_ipa_scan``.  The native
    whole-packet reverse scan is retained as a separately named proxy and is
    never silently promoted to checked IPA evidence.
    """
    if ipa_mode not in C2_IPA_MODES:
        raise ValueError(f"unsupported C2 IPA mode {ipa_mode!r}")
    proxy = _ipa_target_for_offer(
        offer, attempts, native_service, e2e,
        t=t, horizon_s=horizon_s, tau_tail_ms=tau_tail_ms)
    proxy_valid = proxy is not None

    checked: dict | None = None
    if fluid_events is not None:
        from .algorithms.ipa_pmc_mirror import SFMIPAEvent, extract_sfm_ipa_scan
        events = []
        for event in fluid_events:
            if isinstance(event, SFMIPAEvent):
                events.append(event)
            elif isinstance(event, (tuple, list)):
                events.append(SFMIPAEvent(*event))
            else:
                raise ValueError("fluid_events must contain SFMIPAEvent or tuples")
        scan = extract_sfm_ipa_scan(
            events, b_bits=float(offer["capacity_bits"]),
            tau_tail_ms=float(tau_tail_ms))
        record = scan.query_exact(float(t) * 1000.0)
        if record is not None and (record.bp_valid or record.tail_valid or record.overflow_valid):
            checked = {
                "n_bp": float(record.n_bp) if record.bp_valid else None,
                "n_tail": float(record.n_tail) if record.tail_valid else None,
                "p_ovf": float(record.i_ovf) if record.overflow_valid else None,
                "ipa_masks": {
                    "n_bp": bool(record.bp_valid),
                    "n_tail": bool(record.tail_valid),
                    "p_ovf": bool(record.overflow_valid),
                },
                "ipa_censored": bool(record.right_censored),
                "ipa_boundary_event_index": record.boundary_event_index,
                "ipa_source": "checked_fluid_reverse_scan_s2",
            }

    if ipa_mode == "checked_only":
        selected = checked
    elif ipa_mode == "whole_packet_proxy":
        selected = None if proxy is None else {
            "n_bp": proxy["n_bp"], "n_tail": proxy["n_tail"],
            "p_ovf": proxy["p_ovf"],
            "ipa_masks": {"n_bp": True, "n_tail": True, "p_ovf": True},
            "ipa_censored": False,
            "ipa_boundary_event_index": None,
            "ipa_source": "native_whole_packet_reverse_scan_proxy",
        }
    else:  # auto is an explicit, recorded fallback mode
        selected = checked if checked is not None else (
            None if proxy is None else {
                "n_bp": proxy["n_bp"], "n_tail": proxy["n_tail"],
                "p_ovf": proxy["p_ovf"],
                "ipa_masks": {"n_bp": True, "n_tail": True, "p_ovf": True},
                "ipa_censored": False,
                "ipa_boundary_event_index": None,
                "ipa_source": "native_whole_packet_reverse_scan_proxy",
            })

    domain = "unavailable"
    if selected is not None:
        domain = (
            "checked_fluid" if selected["ipa_source"].startswith("checked_fluid")
            else "whole_packet_proxy")
    result = {
        "ipa_mode": ipa_mode,
        "ipa_checked": checked is not None,
        "ipa_proxy_valid": proxy_valid,
        "ipa_valid": selected is not None,
        "ipa_domain": domain,
        "ipa_masks": dict(selected["ipa_masks"]) if selected is not None else {
            "n_bp": False, "n_tail": False, "p_ovf": False},
        "ipa_source": None if selected is None else selected["ipa_source"],
        "ipa_censored": None if selected is None else selected["ipa_censored"],
        "ipa_boundary_event_index": (
            None if selected is None else selected["ipa_boundary_event_index"]),
        "ipa_tau_tail_ms": float(tau_tail_ms),
    }
    if selected is not None:
        result.update({
            "n_bp": selected["n_bp"],
            "n_tail": selected["n_tail"],
            "p_ovf": selected["p_ovf"],
        })
    else:
        result.update({"n_bp": None, "n_tail": None, "p_ovf": None})
    return result


@dataclass(frozen=True)
class LabelBundle:
    by_key: dict[tuple[int, int, float], dict]
    summary: dict


def _resource(ev):
    return (int(ev["sat"]), str(ev["direction"]), int(ev["peer"]),
            int(ev["generation"]))


def _provenance(ev, horizon_s, trace_hash: str | None = None):
    payload = {
        "schema": SCHEMA,
        "sat": int(ev["sat"]),
        "direction": str(ev["direction"]),
        "peer": int(ev["peer"]),
        "generation": int(ev["generation"]),
        "decision_at": float(ev["at"]),
        "horizon_s": float(horizon_s),
        "native_trace_sha256": trace_hash,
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
    c1_overflow_coefficient: float = 2.0,
    c2_ipa_mode: str = "checked_only",
    ipa_fluid_events_by_resource: Mapping[tuple[int, str, int, int], Sequence[object]] | None = None,
) -> LabelBundle:
    if c1_overflow_coefficient < 0 or not math.isfinite(c1_overflow_coefficient):
        raise ValueError("c1 overflow coefficient must be finite and >= 0")
    if c2_ipa_mode not in C2_IPA_MODES:
        raise ValueError(f"unsupported C2 IPA mode {c2_ipa_mode!r}")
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
                Job(
                    f"attempt:{future_pid}:{int(ev.get('event_sequence', -1))}:"
                    f"{len(future)}",
                    int(ev["bits"]), bool(ev.get("control", False))),
            ))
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
        tol_s = max(1e-6, 1.0 / max(1.0, rate))
        done_match = True
        for pid_native, relative in native_done:
            match = next((completion for job_id, completion in base_done
                          if job_id.startswith(f"attempt:{pid_native}:")), None)
            if match is None or abs(float(match) - relative) > tol_s:
                done_match = False
                break
        native_rejected = []
        for ev in attempts:
            if _resource(ev) != _resource(offer) or bool(ev.get("accepted", False)):
                continue
            at = float(ev["at"])
            if not (t <= at < t + horizon_s):
                continue
            if ev.get("control") is not None:
                native_rejected.append((int(ev.get("packet_id", -1)),
                                         at - t))
        base_rejected = [
            (job_id, rejected_at)
            for job_id, rejected_at in label.base.rejected
            if job_id in future_by_id]
        reject_match = True
        for pid_native, relative in native_rejected:
            match = next((rejected_at for job_id, rejected_at in base_rejected
                          if job_id.startswith(f"attempt:{pid_native}:")), None)
            if match is None or abs(float(match) - relative) > tol_s:
                reject_match = False
                break
        terminal = native_service[-1] if native_service else None
        terminal_window = sorted(
            (ev for ev in native_service if _resource(ev) == _resource(offer)
             and t <= float(ev["at"]) <= t + horizon_s),
            key=lambda ev: (float(ev["at"]), int(ev.get("event_sequence", -1))))
        terminal = terminal_window[-1] if terminal_window else None
        terminal_state_ok = bool(
            terminal is not None
            and terminal.get("event") == "service_exit"
            and not bool(terminal.get("in_service", True))
            and int(terminal.get("data_queue_bits", 1)) == 0
            and int(terminal.get("control_queue_bits", 1)) == 0
            and label.base.final_waiting_data_bits == 0
            and label.base.final_waiting_control_bits == 0
            and label.base.final_current_id is None)
        topology_stable = not any(
            t - 1e-12 <= float(change_at) < t + horizon_s + 1e-12
            for change_at in getattr(resource_events, "topology_changes", ()))
        replay_checked = bool(
            future and native_done and done_match and reject_match
            and terminal_state_ok and topology_stable)
        trace_payload = []
        for ev in events:
            if not all(key in ev for key in ("sat", "direction", "peer", "generation")):
                continue
            if _resource(ev) != _resource(offer):
                continue
            at = float(ev.get("at", -1.0))
            if t - 1e-12 <= at <= t + horizon_s + 1e-12:
                trace_payload.append(ev)
        trace_hash = hashlib.sha256(
            repr(sorted(trace_payload, key=lambda item: (
                float(item.get("at", -1.0)),
                int(item.get("event_sequence", -1)),
                str(item.get("kind")),
                int(item.get("packet_id", -1) or -1),
            ))).encode("utf-8")).hexdigest()
        fluid_events = (
            None if ipa_fluid_events_by_resource is None
            else ipa_fluid_events_by_resource.get(rid))
        ipa_target = build_c2_ipa_target(
            offer, attempts, native_service, e2e,
            t=t, horizon_s=horizon_s, tau_tail_ms=tau_tail_ms,
            fluid_events=fluid_events, ipa_mode=c2_ipa_mode)
        c1_target = _c1_busy_target_for_offer(
            offer, native_service, label, t=t, horizon_s=horizon_s,
            bits_ref=bits_ref,
            overflow_coefficient=float(c1_overflow_coefficient))
        waiting_known = (
            float(offer.get("data_queue_bits", 0))
            + float(offer.get("control_queue_bits", 0))
            + (0.0 if offer.get("current_remaining_bits") is None
               else float(offer["current_remaining_bits"])))
        # q_true shares the actor's B denominator.  Do not clamp it: a
        # residual plus waiting work can legitimately exceed one buffer.
        q_true_norm = waiting_known / max(1.0, capacity)
        workload_norm = q_true_norm
        # IPA counts and tail finite differences are not inferred from the
        # background-arrival count.  Their producer is a separate certified
        # scan and remains masked until that producer exists.
        # C3 background-tail supervision is a paired finite difference only
        # when every admitted background job has a complete completion in both
        # branches.  A rejected, right-censored, or mismatched job makes the
        # whole resource/query target missing, never a zero target.
        tail_valid = bool(future)
        tail_reason = None
        tail_target_s = 0.0
        base_by_id = dict(label.base.completed)
        inserted_by_id = dict(label.inserted.completed)
        if tail_valid:
            for job_id in future_by_id:
                base_done_at = base_by_id.get(job_id)
                inserted_done_at = inserted_by_id.get(job_id)
                if base_done_at is None or inserted_done_at is None:
                    tail_valid = False
                    tail_reason = "background_incomplete_or_censored"
                    break
                delta = float(inserted_done_at) - float(base_done_at)
                tail_target_s += float(background_tail_finite_difference(
                    float(base_done_at), delta, float(tau_tail_ms) / 1000.0))
        tail_target_s /= 0.1 if tail_valid else 1.0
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
            "q_true_norm": float(q_true_norm),
            "n_bp": ipa_target["n_bp"],
            "n_tail": ipa_target["n_tail"],
            "p_ovf": ipa_target["p_ovf"],
            "ipa_valid": bool(ipa_target["ipa_valid"]),
            "ipa_checked": bool(ipa_target["ipa_checked"]),
            "ipa_proxy_valid": bool(ipa_target["ipa_proxy_valid"]),
            "ipa_mode": ipa_target["ipa_mode"],
            "ipa_domain": ipa_target["ipa_domain"],
            "ipa_masks": dict(ipa_target["ipa_masks"]),
            "ipa_source": ipa_target["ipa_source"],
            "ipa_censored": ipa_target["ipa_censored"],
            "ipa_boundary_event_index": ipa_target["ipa_boundary_event_index"],
            "ipa_tau_tail_ms": ipa_target["ipa_tau_tail_ms"],
            "replay_checked": replay_checked,
            "native_checked": replay_checked,
            "native_evidence_present": bool(native_service),
            "native_trace_sha256": trace_hash,
            "topology_stable_in_window": bool(topology_stable),
            "externality_target": float(ext),
            "externality_valid": bool(replay_checked and math.isfinite(ext)),
            "c1_busy_externality": (
                None if c1_target is None or not replay_checked
                else c1_target["c1_busy_externality"]),
            "c1_busy_end_s": (
                None if c1_target is None or not replay_checked
                else c1_target["c1_busy_end_s"]),
            "c1_valid": bool(c1_target is not None and replay_checked),
            "c1_source": (
                None if c1_target is None or not replay_checked
                else c1_target["c1_source"]),
            "c1_overflow_count": (
                None if c1_target is None or not replay_checked
                else c1_target.get("c1_overflow_count")),
            "c1_censored": bool(c1_target is None),
            "c1_overflow_coefficient": float(c1_overflow_coefficient),
            "c1_overflow_coefficient_status": "OPEN_FIX_DEFAULT",
            "tail_finite_difference_s": (
                None if not tail_valid else float(tail_target_s)),
            "tail_valid": bool(tail_valid),
            "tail_reason": tail_reason,
            "provenance": _provenance(offer, horizon_s, trace_hash),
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
        "tie_order_certified": False,
        "terminal_state_checked": True,
        "replay_checked": sum(1 for bucket in labels.values()
                              for value in bucket.get("by_action", {}).values()
                              if value.get("replay_checked")),
        "c1_busy_checked": sum(1 for bucket in labels.values()
                               for value in bucket.get("by_action", {}).values()
                               if value.get("c1_valid")),
        "ipa_checked": sum(1 for bucket in labels.values()
                           for value in bucket.get("by_action", {}).values()
                           if value.get("ipa_checked")),
        "ipa_proxy_checked": sum(1 for bucket in labels.values()
                                 for value in bucket.get("by_action", {}).values()
                                 if value.get("ipa_proxy_valid")),
        "ipa_selected_checked": sum(1 for bucket in labels.values()
                                    for value in bucket.get("by_action", {}).values()
                                    if value.get("ipa_valid")),
        "ipa_mode": c2_ipa_mode,
        "chosen_attempt_matches": chosen_attempt_matches,
        "chosen_attempt_mismatches": chosen_attempt_mismatches,
        "unselected_attempt_mismatches": unselected_attempt_mismatches,
        "attempt_consistency_ok": not consistency_error,
        "labels_built": accepted,
        "keys": len(labels),
        "horizon_s": float(horizon_s),
        "tau_tail_ms": float(tau_tail_ms),
        "max_labels": int(max_labels),
        "c1_overflow_coefficient": float(c1_overflow_coefficient),
        "scope": "fixed_arrival_single_isl_first_hop_diagnostic",
        "not_a_whole_network_counterfactual": True,
        "candidate_queries_are_not_attempts": True,
        "proxy_fields_masked": True,
        "q_target_denominator": "waiting_bits/queue_capacity_bits_unclamped",
        "tie_order": "reject",
        "tie_order_certified": False,
        "native_terminal_required_for_ipa": True,
        "mismatch_details": mismatch_details,
    }
    if consistency_error:
        raise ValueError(
            "candidate-query/attempt consistency failed: "
            f"chosen={chosen_attempt_mismatches}, "
            f"unselected={unselected_attempt_mismatches}, "
            f"details={mismatch_details}")
    return LabelBundle(labels, summary)
