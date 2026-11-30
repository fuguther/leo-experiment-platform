"""Training-only labels derived from the native kernel event trace.

No label is visible to an online observation.  Candidate offers are replayed
against the *actual* later attempted arrivals on the same directed resource;
the probe is virtual and its insertion is the only counterfactual.  The result
is a fixed-arrival local sensitivity label, not a whole-network do(a) oracle.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from .pair_replay import (
    Arrival, Job, NativeAttemptBinding, ServerState,
    background_tail_from_native, replay_probe_pair,
)

SCHEMA = "leo-sim-four-routing-labels/v4"


@dataclass(frozen=True)
class _FutureAttempt:
    binding: NativeAttemptBinding
    is_focal: bool


def _window_certificate_candidates(resource_events) -> Sequence[Mapping]:
    certificates = getattr(resource_events, "window_certificates", ())
    if isinstance(certificates, Mapping):
        values = []
        for value in certificates.values():
            if isinstance(value, Mapping):
                values.append(value)
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                values.extend(item for item in value if isinstance(item, Mapping))
        return tuple(values)
    if isinstance(certificates, Sequence) and not isinstance(certificates, (str, bytes)):
        return tuple(item for item in certificates if isinstance(item, Mapping))
    return ()


def _empty_window_certificate(resource_events, resource_id: str, t: float,
                              horizon_s: float) -> Mapping | None:
    """Return a parent-issued certificate for a truly empty query window.

    Parent data code must emit this record only after verifying complete event
    order, fixed rate, continuous contact, no removal, and a reconstructed
    pre-state.  Missing evidence is deliberately indistinguishable from no
    certificate and yields no label.
    """

    certifier = getattr(resource_events, "certify_native_window", None)
    if callable(certifier):
        value = certifier(resource_id, float(t), float(horizon_s))
        if isinstance(value, Mapping):
            certificates = (value,)
        else:
            certificates = ()
    else:
        certificates = _window_certificate_candidates(resource_events)
    required = (
        "trace_complete", "constant_rate", "continuous_contact",
        "no_queue_removal", "event_order_certified",
        "prestate_reconstructed", "final_state_reconstructed",
    )
    for certificate in certificates:
        if str(certificate.get("resource_id", resource_id)) != resource_id:
            continue
        start = certificate.get("start_s")
        end = certificate.get("end_s")
        if start is None or end is None:
            continue
        if abs(float(start) - float(t)) > 1e-9 \
                or abs(float(end) - (float(t) + float(horizon_s))) > 1e-9:
            continue
        if not all(bool(certificate.get(name, False)) for name in required):
            continue
        tie_order = str(certificate.get("tie_order", "reject"))
        if tie_order not in {"reject", "completion_first"}:
            continue
        return certificate
    return None


@dataclass(frozen=True)
class C1NativeResourceTargets:
    """Independent C1 resource targets with source-provenance masks.

    Workload, saturation and busy-period externality are not interchangeable.
    In particular, a missing/censored busy-period end must not suppress the
    factual workload or saturation target for the same native query.
    """

    workload_norm: float | None
    workload_valid: bool
    workload_reason: str | None
    waiting_norm: float | None
    saturation: float | None
    saturation_valid: bool
    saturation_reason: str | None
    externality: float | None
    externality_valid: bool
    externality_reason: str | None
    busy_end_s: float | None
    censor: bool
    overflow_count: float
    proxy_type: str
    saturation_threshold: float
    rate_continuity_certified: bool
    priority_unchanged: bool

    def as_label_fields(self) -> dict[str, object]:
        """Return additive fields for the existing label dictionary."""

        return {
            "c1_workload_norm": self.workload_norm,
            "c1_workload_valid": self.workload_valid,
            "c1_workload_reason": self.workload_reason,
            "c1_waiting_norm": self.waiting_norm,
            "c1_saturation": self.saturation,
            "c1_saturation_valid": self.saturation_valid,
            "c1_saturation_reason": self.saturation_reason,
            "c1_saturation_threshold": self.saturation_threshold,
            "c1_busy_externality": self.externality,
            "c1_externality_valid": self.externality_valid,
            "c1_externality_reason": self.externality_reason,
            "c1_busy_end_s": self.busy_end_s,
            "c1_censored": self.censor,
            "c1_overflow_count": self.overflow_count,
            "c1_overflow_coefficient_status": "OPEN_FIX_DEFAULT",
            "c1_source": self.proxy_type,
            "c1_saturation_threshold_status": "FIX_DEFAULT_NOT_DECODED",
            "c1_rate_continuity_certified": self.rate_continuity_certified,
            "c1_priority_unchanged": self.priority_unchanged,
            # Backward-compatible alias: this alias denotes externality
            # participation only, never workload or saturation participation.
            "c1_valid": self.externality_valid,
        }


def _c1_native_resource_targets(
    offer,
    native_service,
    replay_label,
    *,
    t,
    horizon_s,
    bits_ref,
    overflow_coefficient=2.0,
    saturation_threshold=1.0,
    rate_continuity_certified=True,
    priority_unchanged=True,
) -> C1NativeResourceTargets:
    """Build C1 workload/saturation/externality targets from native evidence.

    ``saturation_threshold`` is a frozen adaptation parameter, not a value
    recovered from the original report.  The default 1.0 means the actual
    waiting buffer is full; this is deliberately separate from workload, which
    includes the current residual and is not clamped to the waiting capacity.
    """

    if not math.isfinite(float(bits_ref)) or float(bits_ref) <= 0:
        raise ValueError("bits_ref must be finite and > 0")
    if not math.isfinite(float(overflow_coefficient)) or float(overflow_coefficient) < 0:
        raise ValueError("overflow_coefficient must be finite and >= 0")
    if not math.isfinite(float(t)) or float(t) < 0.0:
        raise ValueError("query time must be finite and >= 0")
    if not math.isfinite(float(horizon_s)) or float(horizon_s) < 0.0:
        raise ValueError("horizon_s must be finite and >= 0")
    if not math.isfinite(float(saturation_threshold)) or not (
            0.0 <= float(saturation_threshold) <= 1.0):
        raise ValueError("saturation_threshold must be finite in [0,1]")

    data_bits = offer.get("data_queue_bits")
    control_bits = offer.get("control_queue_bits")
    current_bits = offer.get("current_remaining_bits")
    current_id = offer.get("current_id")
    capacity = offer.get("capacity_bits", offer.get("queue_capacity_bits"))

    waiting_bits = None
    waiting_reason = None
    if data_bits is None or control_bits is None:
        waiting_reason = "waiting_queue_unknown"
    else:
        try:
            waiting_bits = float(data_bits) + float(control_bits)
        except (TypeError, ValueError):
            waiting_reason = "waiting_queue_nonfinite"
    if waiting_bits is not None and (
            not math.isfinite(waiting_bits) or waiting_bits < 0.0):
        waiting_bits = None
        waiting_reason = "waiting_queue_nonfinite"

    capacity_value = None
    capacity_reason = None
    try:
        capacity_value = float(capacity)
    except (TypeError, ValueError):
        capacity_reason = "capacity_unknown"
    if capacity_value is not None and (
            not math.isfinite(capacity_value) or capacity_value <= 0.0):
        capacity_value = None
        capacity_reason = "capacity_nonpositive"

    waiting_norm = None
    saturation = None
    saturation_reason = waiting_reason or capacity_reason
    if waiting_bits is not None and capacity_value is not None:
        waiting_norm = waiting_bits / capacity_value
        saturation = float(waiting_norm + 1e-12 >= float(saturation_threshold))

    current_known = current_id is None and current_bits is None
    if current_id is None and current_bits is not None:
        current_known = True
    if current_id is not None and current_bits is not None:
        current_known = True
    current_value = 0.0
    if current_bits is not None:
        try:
            current_value = float(current_bits)
        except (TypeError, ValueError):
            current_known = False
        if not math.isfinite(current_value) or current_value < 0.0:
            current_known = False

    workload_norm = None
    workload_reason = None
    if waiting_bits is None:
        workload_reason = waiting_reason
    elif capacity_value is None:
        workload_reason = capacity_reason
    elif not current_known:
        workload_reason = "current_residual_unknown"
    else:
        workload_norm = (waiting_bits + current_value) / capacity_value

    rate = None
    try:
        rate = float(offer.get("rate_bps"))
    except (TypeError, ValueError):
        pass
    rate_valid = rate is not None and math.isfinite(rate) and rate > 0.0
    packet_bits = None
    try:
        packet_bits = float(offer.get("bits"))
    except (TypeError, ValueError):
        pass
    packet_valid = packet_bits is not None and math.isfinite(packet_bits) and packet_bits > 0.0

    rid = _resource(offer)
    boundary = None
    events = sorted(
        native_service,
        key=lambda item: (float(item["at"]),
                          int(item.get("event_sequence", -1))),
    )
    for event in events:
        if _resource(event) != rid:
            continue
        at = float(event["at"])
        if at < float(t) - 1e-12:
            continue
        if at > float(t) + float(horizon_s) + 1e-12:
            break
        if (str(event.get("event")) == "service_exit"
                and not bool(event.get("in_service", True))
                and int(event.get("data_queue_bits", 1)) == 0
                and int(event.get("control_queue_bits", 1)) == 0):
            boundary = at
            break

    overflow_count = 0.0
    overflow_known = replay_label is not None
    if overflow_known:
        overflow_count = (
            float(replay_label.delta_data_rejected)
            + float(replay_label.delta_control_rejected))
        if not math.isfinite(overflow_count) or overflow_count < 0.0:
            overflow_known = False

    externality = None
    externality_reason = None
    censor = boundary is None
    if workload_norm is None:
        externality_reason = workload_reason
    elif not rate_valid or not packet_valid:
        externality_reason = "rate_or_packet_invalid"
    elif not bool(rate_continuity_certified):
        externality_reason = "rate_continuity_unverified"
    elif not bool(priority_unchanged):
        externality_reason = "priority_changed"
    elif boundary is None:
        externality_reason = "right_censored"
    elif not overflow_known:
        externality_reason = "overflow_label_missing"
    else:
        idle_work = max(
            0.0,
            rate * max(0.0, boundary - float(t))
            - (waiting_bits + current_value),
        )
        term = (
            packet_bits / (rate * 0.1)
            * idle_work / float(bits_ref)
        )
        externality = float(
            term + float(overflow_coefficient) * overflow_count)

    return C1NativeResourceTargets(
        workload_norm=None if workload_norm is None else float(workload_norm),
        workload_valid=workload_norm is not None,
        workload_reason=workload_reason,
        waiting_norm=None if waiting_norm is None else float(waiting_norm),
        saturation=saturation,
        saturation_valid=saturation is not None,
        saturation_reason=saturation_reason,
        externality=externality,
        externality_valid=externality is not None,
        externality_reason=externality_reason,
        busy_end_s=boundary,
        censor=censor,
        overflow_count=float(overflow_count),
        proxy_type="fixed_arrival_busy_period_proxy",
        saturation_threshold=float(saturation_threshold),
        rate_continuity_certified=bool(rate_continuity_certified),
        priority_unchanged=bool(priority_unchanged),
    )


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
    targets = _c1_native_resource_targets(
        offer, native_service, replay_label, t=t, horizon_s=horizon_s,
        bits_ref=bits_ref, overflow_coefficient=overflow_coefficient)
    if not targets.externality_valid:
        return None
    fields = targets.as_label_fields()
    fields["c1_source"] = "native_empty_boundary_fixed_arrival_proxy"
    return fields


def _ipa_target_for_offer(offer, attempts, native_service, e2e, *, t,
                          horizon_s, tau_tail_ms):
    """Produce the explicitly named whole-packet S2 reverse-scan proxy.

    This is not the fluid ``ipa_checked`` mechanism.  It keeps every data
    attempt in the native window, excludes control packets from the counted
    class, and requires a real empty service boundary plus a complete terminal
    fate for every background data packet whose tail count is used.
    """
    rid = _resource(offer)
    current_remaining = offer.get("current_remaining_bits")
    query_wait = (
        float(offer.get("data_queue_bits", 0))
        + float(offer.get("control_queue_bits", 0))
        + (0.0 if current_remaining is None else float(current_remaining)))
    focal_e2e = e2e.get(int(offer.get("packet_id", -1)))
    # The reverse scan at the query index reads only subsequent events.  The
    # focal packet's own terminal fate is therefore neither required nor used;
    # keep the query valid when the background suffix is complete.
    focal_event_e2e = 0.0 if focal_e2e is None else float(focal_e2e)
    window_attempts = sorted(
        (ev for ev in attempts
         if _resource(ev) == rid and t <= float(ev["at"]) < t + horizon_s
         and not bool(ev.get("control", False))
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
    events = [(0.0, query_wait, query_wait, 0, focal_event_e2e)]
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
        if accepted:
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
        "ipa_source": "native_whole_packet_data_reverse_scan_proxy_s2",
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
            "ipa_source": "native_whole_packet_data_reverse_scan_proxy_s2",
        }
    else:  # auto is an explicit, recorded fallback mode
        selected = checked if checked is not None else (
            None if proxy is None else {
                "n_bp": proxy["n_bp"], "n_tail": proxy["n_tail"],
                "p_ovf": proxy["p_ovf"],
                "ipa_masks": {"n_bp": True, "n_tail": True, "p_ovf": True},
                "ipa_censored": False,
                "ipa_boundary_event_index": None,
                "ipa_source": "native_whole_packet_data_reverse_scan_proxy_s2",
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


def _event_tapes(events):
    by_resource = defaultdict(list)
    for event in events:
        if all(key in event for key in ("sat", "direction", "peer", "generation")):
            by_resource[_resource(event)].append(event)
    for tape in by_resource.values():
        tape.sort(key=lambda event: (float(event["at"]),
                                    int(event.get("resource_event_order",
                                                  event.get("event_sequence", -1))),
                                    str(event.get("kind", "")),
                                    int(event.get("packet_id", -1) or -1)))
    return {resource: ([float(event["at"]) for event in tape], tape)
            for resource, tape in by_resource.items()}


def _tape_window(tapes, resource, start, end):
    times, entries = tapes.get(resource, ((), ()))
    return entries[bisect_left(times, start):bisect_right(times, end)]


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


def _native_service_identity(event) -> tuple[bool, int] | None:
    control = bool(event.get("control", False))
    if control:
        value = event.get("control_iid")
    else:
        value = event.get("packet_id")
    if value is None:
        return None
    return control, int(value)


def _certify_pair_replay(
    resource_id: str,
    t: float,
    horizon_s: float,
    future_attempts: Sequence[_FutureAttempt],
    native_service: Sequence[Mapping],
    label,
    *,
    initial_empty: bool,
    topology_stable: bool,
    tol_s: float,
) -> tuple[bool, str | None]:
    """Require exact base-branch agreement with native accepted/start/end events."""

    if not topology_stable:
        return False, "topology_changed_in_window"

    by_native: dict[tuple[bool, int], _FutureAttempt] = {}
    for attempt in future_attempts:
        key = (bool(attempt.binding.control), int(attempt.binding.packet_id))
        if key in by_native and by_native[key].binding.job_id != attempt.binding.job_id:
            return False, "ambiguous_duplicate_native_pid"
        by_native[key] = attempt

    native_accepted = {
        attempt.binding.job_id for attempt in future_attempts
        if bool(attempt.binding.accepted)}
    native_rejected = {
        attempt.binding.job_id for attempt in future_attempts
        if not bool(attempt.binding.accepted)}
    future_job_ids = {attempt.binding.job_id for attempt in future_attempts}
    base_started = {
        job_id: started_at for job_id, started_at in label.base.started
        if job_id in future_job_ids}
    base_accepted = set(base_started)
    base_accepted.update(
        job_id for job_id in label.base.final_waiting_data_ids
        if job_id in future_job_ids)
    base_accepted.update(
        job_id for job_id in label.base.final_waiting_control_ids
        if job_id in future_job_ids)
    base_rejected = {
        job_id for job_id, _at in label.base.rejected
        if job_id in future_job_ids}
    if base_accepted != native_accepted:
        return False, "accepted_id_set_mismatch"
    if base_rejected != native_rejected:
        return False, "rejected_id_set_mismatch"
    base_admitted = {
        job_id: admitted_at for job_id, admitted_at in label.base.admitted
        if job_id in future_job_ids}
    native_admitted = {
        attempt.binding.job_id: attempt.binding.offset_s
        for attempt in future_attempts if attempt.binding.accepted}
    if set(base_admitted) != set(native_admitted) or any(
            abs(base_admitted[job_id] - native_admitted[job_id]) > tol_s
            for job_id in native_admitted):
        return False, "accepted_time_mismatch"
    base_rejected_at = {
        job_id: rejected_at for job_id, rejected_at in label.base.rejected
        if job_id in future_job_ids}
    native_rejected_at = {
        attempt.binding.job_id: attempt.binding.offset_s
        for attempt in future_attempts if not attempt.binding.accepted}
    if any(abs(base_rejected_at[job_id] - native_rejected_at[job_id]) > tol_s
           for job_id in native_rejected_at):
        return False, "rejected_time_mismatch"

    window_events = sorted(
        (ev for ev in native_service if _resource(ev) == resource_id
         and t - tol_s <= float(ev["at"]) <= t + horizon_s + tol_s),
        key=lambda ev: (float(ev["at"]), int(ev.get("event_sequence", -1))))
    removal_events = {
        "drop_expired_data", "drop_expired_control", "requeue_stalled_data",
    }
    if any(str(ev.get("event")) in removal_events for ev in window_events):
        return False, "queue_removal_or_requeue_in_window"

    native_started: dict[str, float] = {}
    native_completed: dict[str, float] = {}
    for event in window_events:
        event_name = str(event.get("event"))
        if event_name not in {"dequeue_for_service", "service_exit"}:
            continue
        key = _native_service_identity(event)
        if key is None or key not in by_native:
            continue
        attempt = by_native[key]
        relative = float(event["at"]) - float(t)
        destination = native_started if event_name == "dequeue_for_service" \
            else native_completed
        if attempt.binding.job_id in destination:
            return False, "duplicate_native_service_event"
        destination[attempt.binding.job_id] = relative

    base_completed = {
        job_id: completed_at for job_id, completed_at in label.base.completed
        if job_id in future_job_ids}
    if set(native_started) != set(base_started) or any(
            abs(native_started[job_id] - base_started[job_id]) > tol_s
            for job_id in native_started):
        return False, "service_start_mismatch"
    if set(native_completed) != set(base_completed) or any(
            abs(native_completed[job_id] - base_completed[job_id]) > tol_s
            for job_id in native_completed):
        return False, "service_completion_mismatch"

    if window_events:
        terminal = window_events[-1]
        terminal_empty = bool(
            not bool(terminal.get("in_service", True))
            and int(terminal.get("data_queue_bits", 1)) == 0
            and int(terminal.get("control_queue_bits", 1)) == 0)
    else:
        terminal_empty = initial_empty
    replay_empty = bool(
        label.base.final_current_id is None
        and label.base.final_waiting_data_bits == 0
        and label.base.final_waiting_control_bits == 0)
    if not terminal_empty or not replay_empty:
        return False, "final_state_not_exactly_reconstructible"
    return True, None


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
    c1_saturation_threshold: float = 1.0,
    c1_load_ratio: float | None = None,
    c2_ipa_mode: str = "checked_only",
    algorithm: str | None = None,
    ipa_fluid_events_by_resource: Mapping[tuple[int, str, int, int], Sequence[object]] | None = None,
) -> LabelBundle:
    if c1_overflow_coefficient < 0 or not math.isfinite(c1_overflow_coefficient):
        raise ValueError("c1 overflow coefficient must be finite and >= 0")
    if c1_load_ratio is not None and (
            not math.isfinite(float(c1_load_ratio)) or float(c1_load_ratio) < 0.0):
        raise ValueError("c1_load_ratio must be null or finite and >= 0")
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
    # The replay starts from actual accepted and rejected attempts. Candidate
    # queries cannot contribute arrivals.
    attempts = [
        ev for ev in events if ev.get("kind") == "attempt"]
    native_service = [
        ev for ev in events if ev.get("kind") == "native_service_event"]
    attempt_tapes = _event_tapes(attempts)
    native_tapes = _event_tapes(native_service)
    all_tapes = _event_tapes(events)
    topology_changes = sorted(float(at) for at in resource_events.topology_changes)
    e2e = _delivery_e2e_ms(result, rows)
    e2e_s = {pid: value / 1000.0 for pid, value in e2e.items()}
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
    empty_windows_certified = 0
    empty_windows_rejected = 0

    def store_label(offer, key, target):
        decision_alias = f"decision:{offer.get('decision_id')}"
        bucket = labels.setdefault(key or decision_alias, {"by_action": {}, "provenance": {}})
        bucket["by_action"][str(offer["direction"])] = target
        bucket["provenance"][str(offer["direction"])] = target["provenance"]
        if offer.get("decision_id") is not None:
            labels.setdefault(decision_alias, bucket)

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
        rid = _resource(offer)
        t = float(offer["at"])
        nearby = _tape_window(attempt_tapes, rid, t - 1e-9, t + 1e-9)
        same_attempt = next(
            (ev for ev in nearby
             if ev.get("control") is False
             and int(ev.get("packet_id", -1)) == pid_for_query),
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
        pid = int(offer["packet_id"])
        bits = int(offer["bits"])
        capacity = int(offer["capacity_bits"])
        rate = float(offer["rate_bps"])
        if capacity <= 0 or rate <= 0:
            continue
        native_window = _tape_window(
            native_tapes, rid, t - 1e-6, t + horizon_s + 1e-6)
        if algorithm == "pa_msc_dmd":
            observed = _c1_native_resource_targets(
                offer, native_window, None, t=t, horizon_s=horizon_s, bits_ref=bits_ref,
                saturation_threshold=c1_saturation_threshold,
                rate_continuity_certified=False).as_label_fields()
            snapshot_digest = hashlib.sha256(repr(offer).encode("utf-8")).hexdigest()
            identity = _provenance(offer, horizon_s, snapshot_digest)
            store_label(offer, stable_key, {
                "query_at_s": t, "resource_scope": "first_hop_link",
                "resource_id": str(offer.get("resource_id", "")),
                "provenance": identity, "replay_checked": False, **observed})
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
        initial_empty = bool(
            current is None and not waiting_data and not waiting_control)
        future = []
        future_attempts: list[_FutureAttempt] = []
        source = _tape_window(attempt_tapes, rid, t, t + horizon_s)
        for ordinal, ev in enumerate(source):
            at = float(ev["at"])
            if at >= t + horizon_s:
                break
            if at < t:
                continue
            future_pid = int(ev.get("packet_id", -1))
            event_sequence = int(ev.get("event_sequence", -1))
            job_id = f"attempt:{future_pid}:{event_sequence}:{ordinal}"
            binding = NativeAttemptBinding(
                job_id=job_id,
                packet_id=future_pid,
                resource_id=rid,
                offset_s=max(0.0, at - t),
                control=bool(ev.get("control", False)),
                accepted=bool(ev.get("accepted", False)),
            )
            future.append(Arrival(
                max(0.0, at - t),
                Job(job_id, int(ev["bits"]), binding.control),
            ))
            future_attempts.append(_FutureAttempt(
                binding=binding, is_focal=future_pid == pid))
        state = ServerState(
            rate_bps=rate, waiting_capacity_bits=capacity,
            current=current, current_remaining_bits=current_remaining_int,
            waiting_data=waiting_data, waiting_control=waiting_control)
        empty_certificate = None
        tie_order = "reject"
        if not future:
            empty_certificate = _empty_window_certificate(
                resource_events,
                str(offer.get("resource_id") or (
                    f"isl:{rid[0]}:{rid[2]}:{rid[1]}:g{rid[3]}")),
                t, horizon_s)
            if empty_certificate is None or not initial_empty:
                empty_windows_rejected += 1
                continue
            tie_order = str(empty_certificate.get("tie_order", "reject"))
        try:
            label = replay_probe_pair(
                state, future, Job(f"probe:{pid}", bits), horizon_s,
                certified_contract=True, tie_order=tie_order)
        except ValueError:
            if empty_certificate is not None:
                empty_windows_rejected += 1
            continue
        tol_s = max(1e-6, 1.0 / max(1.0, rate))
        topology_stable = (bisect_left(topology_changes, t - 1e-12)
                           == bisect_left(topology_changes, t + horizon_s + 1e-12))
        replay_checked, replay_reason = _certify_pair_replay(
            rid, t, horizon_s, future_attempts, native_window, label,
            initial_empty=initial_empty, topology_stable=topology_stable,
            tol_s=tol_s)
        empty_replay_certified = bool(empty_certificate is not None and replay_checked)
        if empty_certificate is not None:
            if empty_replay_certified:
                empty_windows_certified += 1
            else:
                empty_windows_rejected += 1
        trace_payload = _tape_window(all_tapes, rid, t - 1e-12, t + horizon_s + 1e-12)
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
            offer, source, native_window, e2e,
            t=t, horizon_s=horizon_s, tau_tail_ms=tau_tail_ms,
            fluid_events=fluid_events, ipa_mode=c2_ipa_mode)
        priority_unchanged = not any(
            bool(event.get("control", False))
            or str(event.get("event", "")).startswith(("enqueue_control", "drop_expired_control"))
            for event in native_window)
        c1_targets = _c1_native_resource_targets(
            offer, native_window, label if replay_checked else None, t=t, horizon_s=horizon_s,
            bits_ref=bits_ref,
            overflow_coefficient=float(c1_overflow_coefficient),
            saturation_threshold=c1_saturation_threshold,
            rate_continuity_certified=replay_checked,
            priority_unchanged=priority_unchanged)
        ipa_provenance = hashlib.sha256(repr(sorted((
            ("trace_sha256", trace_hash),
            ("ipa_domain", ipa_target.get("ipa_domain")),
            ("ipa_source", ipa_target.get("ipa_source")),
            ("ipa_masks", ipa_target.get("ipa_masks")),
            ("ipa_boundary_event_index", ipa_target.get(
                "ipa_boundary_event_index")),
        ))).encode("utf-8")).hexdigest()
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
        # Distinguish the local completion shift from the factual downstream
        # terminal: D_p is the native data-packet E2E, while replay supplies
        # only delta_p under a frozen downstream extension.
        background_bindings = [
            attempt.binding for attempt in future_attempts
            if not attempt.is_focal]
        tail_result = background_tail_from_native(
            label, background_bindings, e2e_s,
            tau_tail_s=float(tau_tail_ms) / 1000.0,
            t_scale_s=0.1,
        )
        if not replay_checked:
            tail_valid = False
            tail_reason = replay_reason or "replay_not_certified"
            tail_target_s = 0.0
            tail_records = ()
        else:
            tail_valid = bool(tail_result.valid)
            tail_reason = tail_result.reason
            tail_target_s = float(tail_result.value_s)
            tail_records = tail_result.records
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
            "observation_age_ms": offer.get("observation_age_ms"),
            "q_true_norm": float(q_true_norm),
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
            "ipa_provenance_sha256": ipa_provenance,
            "ipa_tau_tail_ms": ipa_target["ipa_tau_tail_ms"],
            "replay_checked": replay_checked,
            "native_checked": replay_checked,
            "replay_certification_reason": replay_reason,
            "empty_replay_certified": empty_replay_certified,
            "native_evidence_present": bool(native_window),
            "native_trace_sha256": trace_hash,
            "topology_stable_in_window": bool(topology_stable),
            "externality_target": float(ext),
            "externality_valid": bool(replay_checked and math.isfinite(ext)),
            **c1_targets.as_label_fields(),
            "c1_overflow_coefficient": float(c1_overflow_coefficient),
            "c1_overflow_coefficient_status": "OPEN_FIX_DEFAULT",
            "tail_finite_difference_s": (
                None if not tail_valid else float(tail_target_s)),
            "tail_valid": bool(tail_valid),
            "tail_reason": tail_reason,
            "tail_source": "factual_native_e2e_plus_local_completion_shift",
            "tail_pairing": "native_pid_resource",
            "tail_control_excluded": True,
            "tail_records": [
                {
                    "packet_id": int(record.packet_id),
                    "resource_id": str(record.resource_id),
                    "native_e2e_s": float(record.native_e2e_s),
                    "base_local_completion_s": float(
                        record.base_local_completion_s),
                    "inserted_local_completion_s": float(
                        record.inserted_local_completion_s),
                    "local_shift_s": float(record.local_shift_s),
                    "contribution_s": float(record.contribution_s),
                }
                for record in tail_records
            ],
            "provenance": _provenance(offer, horizon_s, trace_hash),
            "candidate_offset_s": 0.0,
        }
        store_label(offer, stable_key, target)
        accepted += 1
    consistency_error = (chosen_attempt_mismatches + unselected_attempt_mismatches) > 0
    unique_buckets = {id(bucket): bucket for bucket in labels.values()}
    targets = [target for bucket in unique_buckets.values()
               for target in bucket["by_action"].values()]
    coverage = Counter(
        field for field in ("replay_checked", "tail_valid", "c1_workload_valid",
                             "c1_saturation_valid", "c1_valid", "ipa_checked",
                             "ipa_proxy_valid", "ipa_valid")
        for target in targets if target.get(field))

    def _coverage_groups(key_fn):
        groups = defaultdict(lambda: {
            "total": 0, "workload_valid": 0,
            "saturation_valid": 0, "externality_valid": 0})
        for target in targets:
            key = key_fn(target)
            if key is None:
                continue
            group = groups[str(key)]
            group["total"] += 1
            group["workload_valid"] += int(bool(
                target.get("c1_workload_valid")))
            group["saturation_valid"] += int(bool(
                target.get("c1_saturation_valid")))
            group["externality_valid"] += int(bool(
                target.get("c1_valid")))
        return dict(sorted(groups.items()))

    def age_bucket(target):
        age = target.get("observation_age_ms")
        if age is None or not math.isfinite(float(age)):
            return "missing"
        if float(age) < 20.0:
            return "lt20ms"
        if float(age) < 50.0:
            return "20to50ms"
        return "ge50ms"

    def congestion_bucket(target):
        q = target.get("q_true_norm")
        if q is None or not math.isfinite(float(q)):
            return "missing"
        if float(q) < 0.5:
            return "lt0.5"
        if float(q) < 0.8:
            return "0.5to0.8"
        return "ge0.8"

    supervised_first_hops = sum(
        1 for target in targets
        if target.get("c1_workload_valid")
        or target.get("c1_saturation_valid")
        or target.get("c1_valid"))
    resource_positions = len(targets) * 4
    workload_over_one = sum(
        1 for target in targets
        if target.get("c1_workload_valid")
        and target.get("c1_workload_norm") is not None
        and float(target["c1_workload_norm"]) > 1.0)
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
        "empty_windows_certified": empty_windows_certified,
        "empty_windows_rejected": empty_windows_rejected,
        "replay_checked": coverage["replay_checked"],
        "replay_certification_reasons": dict(Counter(
            target["replay_certification_reason"] for target in targets
            if target.get("replay_certification_reason") is not None)),
        "tail_valid": coverage["tail_valid"],
        "tail_native_background_packets": sum(
            len(target.get("tail_records") or ()) for target in targets),
        "c1_workload_checked": coverage["c1_workload_valid"],
        "c1_saturation_checked": coverage["c1_saturation_valid"],
        "c1_busy_checked": coverage["c1_valid"],
        "c1_workload_over_one": workload_over_one,
        "c1_supervised_first_hop_resources": supervised_first_hops,
        "c1_resource_positions": resource_positions,
        "c1_downstream_resource_unsupervised_ratio": (
            1.0 - supervised_first_hops / resource_positions
            if resource_positions else None),
        "c1_right_censored": sum(
            1 for target in targets if target.get("c1_censored")),
        "c1_supervision_reason_counts": {
            "workload": dict(Counter(
                target.get("c1_workload_reason") for target in targets
                if target.get("c1_workload_reason") is not None)),
            "saturation": dict(Counter(
                target.get("c1_saturation_reason") for target in targets
                if target.get("c1_saturation_reason") is not None)),
            "externality": dict(Counter(
                target.get("c1_externality_reason") for target in targets
                if target.get("c1_externality_reason") is not None)),
        },
        "c1_coverage_by_age": _coverage_groups(age_bucket),
        "c1_coverage_by_congestion": _coverage_groups(congestion_bucket),
        "c1_coverage_by_hop": _coverage_groups(
            lambda target: f"hop{int(target.get('hop_index', 0))}"),
        "c1_coverage_by_load": _coverage_groups(
            lambda target: (
                "unknown" if c1_load_ratio is None
                else f"rho={float(c1_load_ratio):.6g}")),
        "ipa_checked": coverage["ipa_checked"],
        "ipa_proxy_checked": coverage["ipa_proxy_valid"],
        "ipa_selected_checked": coverage["ipa_valid"],
        "ipa_checked_selected": sum(
            1 for target in targets
            if target.get("ipa_valid")
            and target.get("ipa_domain") == "checked_fluid"),
        "ipa_proxy_selected": sum(
            1 for target in targets
            if target.get("ipa_valid")
            and target.get("ipa_domain") == "whole_packet_proxy"),
        "ipa_mode": c2_ipa_mode,
        "chosen_attempt_matches": chosen_attempt_matches,
        "chosen_attempt_mismatches": chosen_attempt_mismatches,
        "unselected_attempt_mismatches": unselected_attempt_mismatches,
        "attempt_consistency_ok": not consistency_error,
        "labels_built": len(targets),
        "localized_replays_built": accepted,
        "keys": len(labels),
        "horizon_s": float(horizon_s),
        "tau_tail_ms": float(tau_tail_ms),
        "max_labels": int(max_labels),
        "c1_overflow_coefficient": float(c1_overflow_coefficient),
        "scope": "fixed_arrival_single_isl_first_hop_diagnostic",
        "not_a_whole_network_counterfactual": True,
        "candidate_queries_are_not_attempts": True,
        "proxy_fields_masked": True,
        "q_target_denominator": "native_waiting_plus_known_residual_over_queue_capacity",
        "tie_order": "reject",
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
