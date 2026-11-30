"""Discrete single-link pair replay for PA-MSC-Pair.

This is a correctness implementation of the supplied reference core.  It is a
*local, fixed-arrival* sensitivity label generator, not a whole-network
counterfactual.  Callers must certify the real server contract before labels
are admitted to training.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import inf, isfinite
from typing import Sequence


@dataclass(frozen=True)
class Job:
    id: str
    bits: int
    control: bool = False


@dataclass(frozen=True)
class Arrival:
    offset_s: float
    job: Job


@dataclass(frozen=True)
class ServerState:
    rate_bps: float
    waiting_capacity_bits: int
    current: Job | None
    current_remaining_bits: int
    waiting_data: tuple[Job, ...] = ()
    waiting_control: tuple[Job, ...] = ()


@dataclass(frozen=True)
class ReplayResult:
    data_residence_s: float
    control_residence_s: float
    data_rejected: int
    control_rejected: int
    probe_time_s: float | None
    probe_rejected: bool
    completed: tuple[tuple[str, float], ...]
    rejected: tuple[tuple[str, float], ...]
    probe_unfinished: bool
    final_waiting_data_bits: int = 0
    final_waiting_control_bits: int = 0
    final_current_id: str | None = None
    final_current_remaining_bits: int = 0


@dataclass(frozen=True)
class ProbeLabel:
    self_time_s: float
    failed_or_unfinished: bool
    delta_data_residence_s: float
    delta_control_residence_s: float
    delta_data_rejected: int
    delta_control_rejected: int
    base: ReplayResult
    inserted: ReplayResult
    horizon_s: float
    signed_residence_delta: bool = True
    signed_rejection_delta: bool = True


def physical_workload_lb(
    known_bits: float,
    capacity_integral_bits: float,
    certified_no_removal: bool,
) -> float:
    """Physical lower bound on remaining work.

    Returns zero unless the caller certifies that no existing work is removed
    by link failure, deadline, migration or another non-service event.
    """
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and isfinite(float(v)) and float(v) >= 0
               for v in (known_bits, capacity_integral_bits)):
        raise ValueError("invalid workload/capacity")
    if not certified_no_removal:
        return 0.0
    return max(0.0, float(known_bits) - float(capacity_integral_bits))


def _validate(
    state: ServerState,
    arrivals: Sequence[Arrival],
    probe: Job,
    horizon_s: float,
) -> None:
    if not isfinite(state.rate_bps) or state.rate_bps <= 0:
        raise ValueError("positive rate required")
    if not isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("positive horizon required")
    if isinstance(state.waiting_capacity_bits, bool) \
            or not isinstance(state.waiting_capacity_bits, int) \
            or state.waiting_capacity_bits < 0:
        raise ValueError("invalid waiting capacity")
    if isinstance(state.current_remaining_bits, bool) \
            or not isinstance(state.current_remaining_bits, int) \
            or state.current_remaining_bits < 0:
        raise ValueError("invalid current residual")
    if (state.current is None) != (state.current_remaining_bits == 0):
        raise ValueError("inconsistent current")
    if state.current is not None and state.current_remaining_bits > state.current.bits:
        raise ValueError("remaining exceeds packet size")
    if any(j.control for j in state.waiting_data) or any(
            not j.control for j in state.waiting_control):
        raise ValueError("queue class mismatch")
    if sum(j.bits for j in (*state.waiting_data, *state.waiting_control)) \
            > state.waiting_capacity_bits:
        raise ValueError("initial waiting queue exceeds capacity")
    if state.current is None and (state.waiting_data or state.waiting_control):
        raise ValueError("initial state must be after service selection")
    jobs = (
        ([state.current] if state.current else [])
        + list(state.waiting_data)
        + list(state.waiting_control)
        + [a.job for a in arrivals]
        + [probe]
    )
    if any(not j.id or isinstance(j.bits, bool) or not isinstance(j.bits, int)
           or j.bits <= 0 for j in jobs):
        raise ValueError("jobs need non-empty ids and positive integer bits")
    if len({j.id for j in jobs}) != len(jobs):
        raise ValueError("jobs need unique attempt IDs")
    if probe.control:
        raise ValueError("probe must be data")
    times = [a.offset_s for a in arrivals]
    if any(not isfinite(t) or not 0 <= t < horizon_s for t in times):
        raise ValueError("arrival attempts must be in [0,H)")
    if times != sorted(times):
        raise ValueError("arrival attempts must be time ordered")


def _replay(
    state: ServerState,
    arrivals: Sequence[Arrival],
    probe: Job,
    horizon_s: float,
    insert: bool,
    *,
    tie_order: str,
) -> ReplayResult:
    """Exact event replay under the certified reference service contract.

    Contract: admission is capacity-checked; current service is non-preemptive;
    queued control wins the next service selection; data/control share capacity.
    Completion exactly at H is counted; arrivals are in [0,H).
    """
    q = [deque(state.waiting_data), deque(state.waiting_control)]
    waiting = sum(j.bits for v in q for j in v)
    current = state.current
    end = state.current_remaining_bits / state.rate_bps if current else inf
    n = [len(q[0]), len(q[1])]
    if current is not None:
        n[int(current.control)] += 1
    area = [0.0, 0.0]
    rejected_count = [0, 0]
    completed: list[tuple[str, float]] = []
    rejected: list[tuple[str, float]] = []
    probe_time: float | None = None
    probe_rejected = False
    t = 0.0

    def start() -> None:
        nonlocal waiting, current, end
        if current is None and (q[0] or q[1]):
            current = (q[1] if q[1] else q[0]).popleft()
            waiting -= current.bits
            end = t + current.bits / state.rate_bps

    def admit(job: Job) -> None:
        nonlocal waiting, probe_rejected
        k = int(job.control)
        if waiting + job.bits > state.waiting_capacity_bits:
            rejected.append((job.id, t))
            if job.id == probe.id:
                probe_rejected = True
            else:
                rejected_count[k] += 1
        else:
            q[k].append(job)
            waiting += job.bits
            if job.id != probe.id:
                n[k] += 1
            start()

    if insert:
        admit(probe)

    i = 0
    while True:
        at = arrivals[i].offset_s if i < len(arrivals) else inf
        if at < horizon_s and end < inf and abs(end - at) <= 1e-12:
            if tie_order != "completion_first" or end != at:
                raise ValueError("completion/arrival event ordering not certified")
        next_t = min(at, end, horizon_s)
        if next_t < t:
            raise ValueError("non-monotone event time")
        for k in (0, 1):
            area[k] += n[k] * (next_t - t)
        t = next_t

        if end <= at and end <= horizon_s and current is not None:
            job = current
            completed.append((job.id, t))
            if job.id == probe.id:
                probe_time = t
            else:
                n[int(job.control)] -= 1
            current, end = None, inf
            if t < horizon_s:
                start()
        elif at < horizon_s:
            admit(arrivals[i].job)
            i += 1
        else:
            break
        if t >= horizon_s:
            break

    unfinished = bool(insert and probe_time is None and not probe_rejected)
    current_remaining = 0
    if current is not None and end < inf:
        current_remaining = max(0, int(round((end - t) * state.rate_bps)))
    return ReplayResult(
        area[0], area[1], rejected_count[0], rejected_count[1],
        probe_time, probe_rejected, tuple(completed), tuple(rejected), unfinished,
        sum(j.bits for j in q[0]), sum(j.bits for j in q[1]),
        None if current is None else current.id, current_remaining,
    )


def replay_probe_pair(
    state: ServerState,
    attempts: Sequence[Arrival],
    probe: Job,
    horizon_s: float,
    *,
    certified_contract: bool = False,
    tie_order: str = "reject",
) -> ProbeLabel:
    """Insert one virtual packet into a frozen attempted-arrival trace.

    ``certified_contract`` is deliberately mandatory.  A label must never be
    manufactured against an unchecked simulator or from incomplete attempt
    logs.
    """
    if not certified_contract:
        raise ValueError("uncertified server contract; no label")
    if tie_order not in ("reject", "completion_first"):
        raise ValueError("unsupported tie ordering")
    _validate(state, attempts, probe, horizon_s)
    base = _replay(state, attempts, probe, horizon_s, False, tie_order=tie_order)
    inserted = _replay(state, attempts, probe, horizon_s, True, tie_order=tie_order)
    failed = inserted.probe_rejected or inserted.probe_time_s is None
    return ProbeLabel(
        self_time_s=horizon_s if failed else float(inserted.probe_time_s),
        failed_or_unfinished=failed,
        delta_data_residence_s=inserted.data_residence_s - base.data_residence_s,
        delta_control_residence_s=inserted.control_residence_s - base.control_residence_s,
        delta_data_rejected=inserted.data_rejected - base.data_rejected,
        delta_control_rejected=inserted.control_rejected - base.control_rejected,
        base=base,
        inserted=inserted,
        horizon_s=float(horizon_s),
    )


def background_tail_finite_difference(
    completion_s: float,
    delta_s: float,
    tau_tail_s: float,
) -> float:
    """Finite difference of (D-tau)_+ under a fixed downstream extension."""
    for value, name in ((completion_s, "completion_s"),
                        (delta_s, "delta_s"),
                        (tau_tail_s, "tau_tail_s")):
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")
    if completion_s < 0 or tau_tail_s < 0:
        raise ValueError("completion/tail scale must be non-negative")
    before = max(0.0, completion_s - tau_tail_s)
    after = max(0.0, completion_s + delta_s - tau_tail_s)
    return after - before
