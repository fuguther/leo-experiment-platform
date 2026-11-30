"""Legal feature construction shared by the four candidates.

All builders consume the same algorithm-neutral ``DecisionObservation``.  They
may add deterministic physical/topological calculations, but may not consult
future packet outcomes, remote live queues, or training-only truth.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Mapping, Sequence

import torch

from .contracts import (
    CandidateObservation, Confidence, CorridorResource, DecisionObservation,
    EvidenceToken, LinkSnapshot, TokenKind,
)


@dataclass(frozen=True)
class FeatureConfig:
    # Platform-adapted normalization.  These values match the frozen T1
    # platform (60 Mbit/s ISL, 2.4 Mbit buffer, 131072 bit packet, 50 ms
    # control interval) rather than the reference simulator's smaller units.
    time_scale_s: float = 0.1
    rate_ref_bps: float = 60_000_000.0
    buffer_ref_bits: float = 2_400_000.0
    bits_ref: int = 131_072
    control_horizon_s: float = 0.05
    tau_tail_s: float = 0.4
    certified_no_removal: bool = False
    preview_slots: int = 4

    def validate(self) -> None:
        for value, name in (
            (self.time_scale_s, "time_scale_s"),
            (self.rate_ref_bps, "rate_ref_bps"),
            (self.buffer_ref_bits, "buffer_ref_bits"),
            (self.bits_ref, "bits_ref"),
            (self.control_horizon_s, "control_horizon_s"),
            (self.tau_tail_s, "tau_tail_s"),
        ):
            if not isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be finite and > 0")
        if self.preview_slots < 1:
            raise ValueError("preview_slots must be >= 1")

    def identity(self) -> dict:
        return {
            "time_scale_s": float(self.time_scale_s),
            "rate_ref_bps": float(self.rate_ref_bps),
            "buffer_ref_bits": float(self.buffer_ref_bits),
            "bits_ref": int(self.bits_ref),
            "control_horizon_s": float(self.control_horizon_s),
            "tau_tail_s": float(self.tau_tail_s),
            "certified_no_removal": bool(self.certified_no_removal),
        }


@dataclass(frozen=True)
class PAMSCDMDInputs:
    res_phys_resid: torch.Tensor
    cand_ctx: torch.Tensor
    pair_rel: torch.Tensor
    cand_mask: torch.Tensor


@dataclass(frozen=True)
class IPAInputs:
    raw_res_base: torch.Tensor
    inflight_self: torch.Tensor
    link_prop_ms: torch.Tensor
    link_maxq_ms: torch.Tensor
    link_tx_ms: torch.Tensor
    ref_tx_ms: torch.Tensor
    earliest_eta_ms: torch.Tensor
    cand_struct: torch.Tensor
    pair_rel: torch.Tensor
    cand_mask: torch.Tensor
    pkt_age_ms: torch.Tensor
    rem_phys_ms: torch.Tensor


@dataclass(frozen=True)
class PairInputs:
    x: torch.Tensor
    ctx: torch.Tensor
    resource_mask: torch.Tensor
    scenario_mask: torch.Tensor
    cand_mask: torch.Tensor
    suffix: torch.Tensor
    fallback_cost: torch.Tensor


@dataclass(frozen=True)
class TokenBatch:
    values: torch.Tensor
    kinds: torch.Tensor
    mask: torch.Tensor
    mandatory: torch.Tensor
    direction_ids: torch.Tensor
    hops: torch.Tensor
    versions: torch.Tensor
    ages: torch.Tensor
    costs: torch.Tensor
    valid_remaining: torch.Tensor
    token_ids: tuple[str, ...]
    source_ids: tuple[str, ...] = ()
    confidence_ids: torch.Tensor | None = None
    known_future: torch.Tensor | None = None
    conflict: torch.Tensor | None = None


_CONFIDENCE_IDS = {
    Confidence.FACT: 0,
    Confidence.MEASUREMENT: 1,
    Confidence.COMMITMENT: 2,
    Confidence.PREDICTION: 3,
    Confidence.MISSING: 4,
}


_DIRECTION_IDS = {"deliver": 0, "N": 1, "S": 2, "E": 3, "W": 4}
_KIND_IDS = {
    TokenKind.CONTACT: 0,
    TokenKind.SERVICE: 1,
    TokenKind.PACKET: 2,
    TokenKind.CONTROL: 3,
    TokenKind.MEMORY: 4,
}


def _snapshots_for(obs: DecisionObservation, resource_id: str) -> tuple[LinkSnapshot, ...]:
    return tuple(obs.advertisement_history.get(resource_id, ()))


def _w_known(snap: LinkSnapshot) -> float:
    return (float(snap.data_wait_bits or 0.0)
            + float(snap.control_wait_bits or 0.0)
            + float(snap.current_residual_bits or 0.0))


def _queue_known(snap: LinkSnapshot) -> bool:
    return snap.data_wait_bits is not None or snap.control_wait_bits is not None


def _slope(obs: DecisionObservation, resource_id: str, generation: int,
           now: float) -> tuple[float | None, bool]:
    snaps = [
        s for s in _snapshots_for(obs, resource_id)
        if s.generation == generation and s.received_at is not None
        and now - s.observed_at >= 0
    ]
    snaps = sorted({(s.observed_at, s.received_at, _w_known(s)): s
                    for s in snaps}.values(), key=lambda s: (s.observed_at, s.received_at))
    if len(snaps) < 2:
        return None, False
    a, b = snaps[-2], snaps[-1]
    dt = b.observed_at - a.observed_at
    if dt <= 0 or a.received_at is None or b.received_at is None:
        return None, False
    if a.received_at > now or b.received_at > now:
        return None, False
    if not (a.data_wait_bits is not None or a.current_residual_bits is not None):
        return None, False
    if not (b.data_wait_bits is not None or b.current_residual_bits is not None):
        return None, False
    return (_w_known(b) - _w_known(a)) / (dt * b.rate_bps), True


def _work_lb(snap: LinkSnapshot, now: float, cfg: FeatureConfig) -> tuple[float, bool]:
    if not _queue_known(snap):
        return 0.0, False
    if not cfg.certified_no_removal:
        # The platform can remove queued work via TTL/deadline/link failure.
        # Until a caller certifies the window, a positive lower bound would be
        # stronger than the observed system supports.
        return 0.0, False
    horizon = snap.remaining_contact_s
    horizon = cfg.control_horizon_s if horizon is None else min(horizon, cfg.control_horizon_s)
    cap_integral = snap.rate_bps * max(0.0, horizon)
    return max(0.0, _w_known(snap) - cap_integral), True


def _physical_slot_features(
    obs: DecisionObservation,
    cand: CandidateObservation,
    slot: CorridorResource,
    fan_in: int,
    cfg: FeatureConfig,
) -> list[float]:
    snap = slot.link
    now = obs.now_s
    c = snap.rate_bps
    wait = float(snap.data_wait_bits or 0.0) if snap.data_wait_bits is not None else None
    ctrl = float(snap.control_wait_bits or 0.0) if snap.control_wait_bits is not None else None
    residual = snap.current_residual_bits
    w_lb, lb_valid = _work_lb(snap, now, cfg)
    slope, slope_valid = _slope(
        obs, snap.resource_id, snap.generation, now)
    observation_valid = bool(
        snap.local or (snap.received_at is not None and snap.valid_at(now)))
    endpoint_empty = int(_queue_known(snap) and (wait or 0.0) + (ctrl or 0.0) <= 0.0)
    endpoint_full = int(
        (wait if wait is not None else 0.0) + (ctrl if ctrl is not None else 0.0)
        >= snap.queue_capacity_bits)
    h_e = slot.horizon_s
    if snap.remaining_contact_s is not None:
        h_e = min(h_e, snap.remaining_contact_s)
    local_rate = snap.observed_arrival_bps
    return [
        w_lb / (c * cfg.time_scale_s),
        (wait or 0.0) / (c * cfg.time_scale_s),
        (residual or 0.0) / (c * cfg.time_scale_s),
        float(snap.residual_valid),
        (slope or 0.0) if slope_valid else 0.0,
        float(slope_valid),
        float(endpoint_empty),
        float(endpoint_full),
        0.0 if snap.local else max(0.0, now - snap.observed_at) / cfg.time_scale_s,
        float(observation_valid),
        (slot.query_time_s - obs.now_s) / cfg.time_scale_s,
        slot.hop_index / 3.0,
        obs.packet_bits / (c * cfg.time_scale_s),
        c / cfg.rate_ref_bps,
        snap.queue_capacity_bits / cfg.buffer_ref_bits,
        h_e / cfg.time_scale_s,
        snap.propagation_s / cfg.time_scale_s,
        float(lb_valid),
        (local_rate or 0.0) / c if snap.local else 0.0,
        float(snap.local and local_rate is not None),
        (ctrl or 0.0) / (c * cfg.time_scale_s),
        float(snap.control_wait_bits is not None),
        fan_in / max(1, len(obs.candidates)),
        float(snap.local),
    ]



def _c1_slot_features(
    obs: DecisionObservation,
    slot: CorridorResource,
    fan_in: int,
    cfg: FeatureConfig,
) -> list[float]:
    """Exactly the 17 fields listed in the C1 report's A' table."""
    snap = slot.link
    now = obs.now_s
    c = snap.rate_bps
    data_wait = snap.data_wait_bits
    ctrl = snap.control_wait_bits
    wait = (float((data_wait or 0.0) + (ctrl or 0.0))
            if data_wait is not None or ctrl is not None else None)
    residual = snap.current_residual_bits
    w_lb, lb_valid = _work_lb(snap, now, cfg)
    observation_valid = bool(
        snap.local or (snap.received_at is not None and snap.valid_at(now)))
    # ``wait`` already contains data plus control occupancy.  Do not add
    # control a second time when classifying buffer endpoints.
    endpoint_empty = int(_queue_known(snap) and (wait or 0.0) <= 0.0)
    endpoint_full = int(
        wait is not None and wait >= snap.queue_capacity_bits)
    # B1's rho_raw is an arrival/load ratio.  A queue delta is
    # arrival-minus-service, not arrival load, so it must never be used as a
    # substitute here.  Use a true measured arrival count only when the native
    # observation carries one; otherwise leave the physical prior invalid.
    arrival_bps = snap.observed_arrival_bps
    if (arrival_bps is None
            and snap.arrival_attempt_bits_window is not None
            and snap.arrival_window_s is not None
            and snap.arrival_window_s > 0.0):
        arrival_bps = (float(snap.arrival_attempt_bits_window)
                       / float(snap.arrival_window_s))
    arrival_prior_valid = bool(
        arrival_bps is not None and isfinite(float(arrival_bps))
        and float(arrival_bps) >= 0.0)
    rho_arrival = (
        float(arrival_bps) / c if arrival_prior_valid and c > 0.0 else 0.0)
    h_e = slot.horizon_s
    if snap.remaining_contact_s is not None:
        h_e = min(h_e, snap.remaining_contact_s)
    del fan_in, lb_valid
    return [
        w_lb / max(1.0, float(snap.queue_capacity_bits)),
        (wait or 0.0) / max(1.0, float(snap.queue_capacity_bits)),
        (residual or 0.0) / max(1.0, float(snap.queue_capacity_bits)),
        float(snap.residual_valid),
        rho_arrival,
        float(arrival_prior_valid),
        float(endpoint_empty),
        float(endpoint_full),
        0.0 if snap.local else max(0.0, now - snap.observed_at) / cfg.time_scale_s,
        float(observation_valid),
        (slot.query_time_s - obs.now_s) / cfg.time_scale_s,
        slot.hop_index / 3.0,
        obs.packet_bits / (c * cfg.time_scale_s),
        c / cfg.rate_ref_bps,
        snap.queue_capacity_bits / cfg.buffer_ref_bits,
        h_e / cfg.time_scale_s,
        float(slot.valid),
    ]

def _path_time_s(slot: CorridorResource, bits: int) -> float:
    snap = slot.link
    return (snap.propagation_s
            + float(snap.data_wait_bits or 0.0) / snap.rate_bps
            + float(snap.control_wait_bits or 0.0) / snap.rate_bps
            + float(snap.current_residual_bits or 0.0) / snap.rate_bps
            + bits / snap.rate_bps)


def _path_eta_s(obs: DecisionObservation, cand: CandidateObservation) -> float:
    return sum(_path_time_s(slot, obs.packet_bits) for slot in cand.corridor)


def _pair_relations(
    obs: DecisionObservation, width: int, dims: int,
    *, time_scale_s: float = 0.1,
) -> torch.Tensor:
    out = torch.zeros((width, width, dims), dtype=torch.float32)
    etas = [_path_eta_s(obs, c) for c in obs.candidates]
    for i, a in enumerate(obs.candidates):
        for j, b in enumerate(obs.candidates):
            inter = a.path_resources & b.path_resources
            union = a.path_resources | b.path_resources
            overlap = len(inter) / len(union) if union else 0.0
            shared_physical_pressure = 0.0
            shared_apparent_load = 0.0
            shared_eta_delta = None
            if inter:
                a_slots = {slot.link.resource_id: slot for slot in a.corridor}
                b_slots = {slot.link.resource_id: slot for slot in b.corridor}
                shared_ids = [
                    rid for rid in inter if rid in a_slots and rid in b_slots]
                if shared_ids:
                    def _access_times(candidate):
                        access = {}
                        elapsed = 0.0
                        for slot in candidate.corridor:
                            elapsed += _path_time_s(slot, obs.packet_bits)
                            access.setdefault(slot.link.resource_id, elapsed)
                        return access

                    a_access = _access_times(a)
                    b_access = _access_times(b)
                    shared_eta_delta = min(
                        abs(a_access[rid] - b_access[rid])
                        for rid in shared_ids
                        if rid in a_access and rid in b_access)
                    shared_physical_pressure = max(
                        min(1.0, (
                            float(a_slots[rid].link.data_wait_bits or 0.0)
                            + float(a_slots[rid].link.current_residual_bits or 0.0))
                            / max(1.0, a_slots[rid].link.rate_bps)
                            / max(1e-9, float(time_scale_s)))
                        for rid in shared_ids)
                    shared_apparent_load = max(
                        min(1.0, (
                            float(a_slots[rid].link.data_wait_bits or 0.0)
                            + float(a_slots[rid].link.control_wait_bits or 0.0)
                            + float(a_slots[rid].link.current_residual_bits or 0.0))
                            / max(1.0, float(a_slots[rid].link.queue_capacity_bits)))
                        for rid in shared_ids)
            # Field 1 is the normalized absolute difference between the two
            # candidates' cumulative access times to the shared resource.  The
            # actor applies 1-field1 exactly once.  Store raw difference here;
            # do not pre-invert it into a proximity.
            access_time_delta = (
                min(1.0, abs(shared_eta_delta) / max(1e-9, time_scale_s))
                if shared_eta_delta is not None else 0.0)
            if dims == 5:
                out[i, j] = torch.tensor(
                    [overlap, access_time_delta, shared_physical_pressure,
                     shared_apparent_load,
                     1.0 if i == j else 0.0], dtype=torch.float32)
            elif dims == 4:
                out[i, j] = torch.tensor(
                    [overlap, access_time_delta, shared_physical_pressure,
                     1.0 if i == j else 0.0], dtype=torch.float32)
            else:
                raise ValueError("pair relation width must be 4 or 5")
    return out


def _candidate_ctx(obs: DecisionObservation, cand: CandidateObservation,
                   min_physical_s: float, cfg: FeatureConfig) -> list[float]:
    first = cand.corridor[0]
    exact_first = _path_time_s(first, obs.packet_bits)
    physical_remaining = cand.physical_remaining_s
    if physical_remaining is None:
        physical_remaining = first.link.propagation_s
    # Use the complete deterministic physical suffix when the kernel supplied
    # it; the visible four-slot corridor is only a lower-resolution prefix.
    continuation = max(0.0, physical_remaining - first.link.propagation_s)
    detour_delta = max(0.0, physical_remaining - min_physical_s)
    # A conservative soft-min over either legal physical suffix.  This is a
    # deterministic topology preview, not a future queue observation.
    import math
    soft_costs = [
        max(0.0, (c.physical_remaining_s or 0.0)) for c in obs.candidates]
    if soft_costs:
        mu = 10.0
        min_cost = min(soft_costs)
        soft_cont = min_cost - math.log(
            sum(math.exp(-mu * (c - min_cost)) for c in soft_costs)) / mu
    else:
        soft_cont = continuation
    age = obs.packet_age_s if obs.packet_age_s is not None else 0.0
    age_valid = obs.packet_age_s is not None
    # Tail slack is a physical remaining-time budget, not merely a packet-age
    # quantity.  Remove the known first-hop serialization/queueing component
    # and the physical path remainder so the feature is comparable across
    # candidates with different corridor lengths.
    first_nonprop = max(0.0, exact_first - first.link.propagation_s)
    tail_slack = max(
        0.0, cfg.tau_tail_s - age - first_nonprop - physical_remaining
    ) / cfg.time_scale_s
    return [
        exact_first / cfg.time_scale_s,
        continuation / cfg.time_scale_s,
        soft_cont / cfg.time_scale_s,
        detour_delta / cfg.time_scale_s,
        float(max(0, cand.remaining_hops - 1)) / 3.0,
        age / cfg.time_scale_s,
        tail_slack if age_valid else 0.0,
        float(age_valid),
    ]


def build_pa_msc_dmd_inputs(
    obs: DecisionObservation, cfg: FeatureConfig = FeatureConfig()
) -> PAMSCDMDInputs:
    obs.validate()
    cfg.validate()
    k = max(4, len(obs.candidates))
    m = 4
    res = torch.zeros((k, m, 17), dtype=torch.float32)
    cand_mask = torch.zeros(k, dtype=torch.bool)
    physical = []
    for cand in obs.candidates:
        physical.append(cand.physical_remaining_s or 0.0)
    min_physical = min(physical) if physical else 0.0
    ctx = torch.zeros((k, 8), dtype=torch.float32)
    for i, cand in enumerate(obs.candidates):
        cand_mask[i] = True
        fan_map: dict[str, int] = {}
        for c2 in obs.candidates:
            for rid in c2.path_resources:
                fan_map[rid] = fan_map.get(rid, 0) + 1
        for j, slot in enumerate(cand.corridor[:m]):
            fan = fan_map.get(slot.link.resource_id, 1)
            res[i, j] = torch.tensor(
                _c1_slot_features(obs, slot, fan, cfg),
                dtype=torch.float32)
        ctx[i] = torch.tensor(
            _candidate_ctx(obs, cand, min_physical, cfg), dtype=torch.float32)
    return PAMSCDMDInputs(
        res_phys_resid=res, cand_ctx=ctx,
        pair_rel=_pair_relations(
            obs, k, 5, time_scale_s=cfg.time_scale_s), cand_mask=cand_mask,
    )


def build_ipa_inputs(
    obs: DecisionObservation,
    cfg: FeatureConfig = FeatureConfig(),
    *,
    inflight_self: Mapping[str, float] | None = None,
) -> IPAInputs:
    obs.validate()
    cfg.validate()
    inflight_self = inflight_self or {}
    k = max(4, len(obs.candidates))
    m = 4
    raw = torch.zeros((k, m, 10), dtype=torch.float32)
    clue = torch.zeros((k, m), dtype=torch.float32)
    prop_ms = torch.zeros((k, m), dtype=torch.float32)
    maxq_ms = torch.ones((k, m), dtype=torch.float32)
    tx_ms = torch.zeros((k, m), dtype=torch.float32)
    ref_tx_ms = torch.zeros((k, m), dtype=torch.float32)
    earliest = torch.zeros((k, m), dtype=torch.float32)
    cand_mask = torch.zeros(k, dtype=torch.bool)
    cand_struct = torch.zeros((k, 8), dtype=torch.float32)
    rem_phys_ms = torch.zeros(k, dtype=torch.float32)
    physical = [c.physical_remaining_s or 0.0 for c in obs.candidates]
    min_physical = min(physical) if physical else 0.0
    ts = cfg.time_scale_s

    for i, cand in enumerate(obs.candidates):
        cand_mask[i] = True
        eta_ms = 0.0
        for j, slot in enumerate(cand.corridor[:m]):
            snap = slot.link
            # C2's raw snapshot schema is fixed by the contract: waiting
            # occupancy, residual occupancy, residual validity, slope, AoI,
            # observation validity, hop offset, capacity ratio, contact
            # remaining, and structural resource mask.  Do not reuse field 2
            # as q_total; the actor derives q_total from fields 0 and 1.
            wait_norm = (
                float(snap.data_wait_bits or 0.0)
                + float(snap.control_wait_bits or 0.0)
            ) / max(1.0, float(snap.queue_capacity_bits))
            residual_norm = float(snap.current_residual_bits or 0.0) / max(
                1.0, float(snap.queue_capacity_bits))
            slope, slope_valid = _slope(
                obs, snap.resource_id, snap.generation, obs.now_s)
            observed_valid = bool(snap.local or (
                snap.received_at is not None and snap.valid_at(obs.now_s)))
            raw[i, j, 0] = wait_norm
            raw[i, j, 1] = residual_norm
            raw[i, j, 2] = float(snap.current_residual_bits is not None)
            raw[i, j, 3] = slope if slope_valid else 0.0
            raw[i, j, 4] = (0.0 if snap.local else
                            max(0.0, obs.now_s - snap.observed_at) / ts)
            raw[i, j, 5] = float(observed_valid)
            raw[i, j, 6] = float(slot.hop_index) / 3.0
            raw[i, j, 7] = snap.rate_bps / cfg.rate_ref_bps
            raw[i, j, 8] = (
                float(snap.remaining_contact_s) / ts
                if snap.remaining_contact_s is not None else 0.0)
            raw[i, j, 9] = float(slot.valid and snap.rate_bps > 0)
            # Only the second hop is a potential local self dispatch clue.
            clue[i, j] = (inflight_self.get(snap.resource_id, 0.0) /
                           (snap.rate_bps * ts) if j == 1 else 0.0)
            prop_ms[i, j] = snap.propagation_s * 1000.0
            maxq_ms[i, j] = max(
                1e-3, snap.queue_capacity_bits / snap.rate_bps * 1000.0)
            tx_ms[i, j] = obs.packet_bits / snap.rate_bps * 1000.0
            ref_tx_ms[i, j] = cfg.bits_ref / snap.rate_bps * 1000.0
            earliest[i, j] = eta_ms
            eta_ms += (prop_ms[i, j] + tx_ms[i, j]) * float(raw[i, j, 9])
        first = cand.corridor[0]
        local_pressure = min(
            1.0,
            (float(first.link.data_wait_bits or 0.0)
             + float(first.link.control_wait_bits or 0.0))
            / max(1.0, float(first.link.queue_capacity_bits)))
        age_ms = (obs.packet_age_s or 0.0) * 1000.0
        physical_remaining_s = float(
            cand.physical_remaining_s or first.link.propagation_s)
        first_serialization_s = max(
            0.0,
            float(first.link.data_wait_bits or 0.0) / first.link.rate_bps
            + float(first.link.current_residual_bits or 0.0) / first.link.rate_bps
            + obs.packet_bits / first.link.rate_bps)
        tail_slack_ms = max(
            0.0,
            cfg.tau_tail_s - (obs.packet_age_s or 0.0)
            - first_serialization_s - physical_remaining_s,
        ) * 1000.0
        cand_struct[i] = torch.tensor([
            first.link.propagation_s * 1000.0,
            physical_remaining_s * 1000.0,
            max(0.0, physical_remaining_s - min_physical) * 1000.0,
            local_pressure,
            age_ms / (cfg.tau_tail_s * 1000.0),
            obs.packet_bits / cfg.bits_ref,
            tail_slack_ms,
            float(max(0, cand.remaining_hops - 1)),
        ], dtype=torch.float32)
        rem_phys_ms[i] = (cand.physical_remaining_s or 0.0) * 1000.0
    return IPAInputs(
        raw_res_base=raw, inflight_self=clue, link_prop_ms=prop_ms,
        link_maxq_ms=maxq_ms, link_tx_ms=tx_ms, ref_tx_ms=ref_tx_ms,
        earliest_eta_ms=earliest, cand_struct=cand_struct,
        pair_rel=_pair_relations(
            obs, k, 4, time_scale_s=cfg.time_scale_s), cand_mask=cand_mask,
        pkt_age_ms=torch.tensor((obs.packet_age_s or 0.0) * 1000.0),
        rem_phys_ms=rem_phys_ms,
    )


def build_pair_inputs(
    obs: DecisionObservation,
    cfg: FeatureConfig = FeatureConfig(),
    *,
    tau_tail_s: float | None = None,
    certified_contract: bool = False,
    recursive_eta: bool = False,
) -> PairInputs:
    """Build C3 tensors, marking invalid scenarios instead of inventing slots."""
    obs.validate()
    cfg.validate()
    k = max(4, len(obs.candidates))
    r = 2
    m = 3
    x = torch.zeros((k, r, m, 24), dtype=torch.float32)
    resource_mask = torch.zeros((k, r, m), dtype=torch.bool)
    scenario_mask = torch.zeros((k, r), dtype=torch.bool)
    cand_mask = torch.zeros(k, dtype=torch.bool)
    suffix = torch.zeros((k, r), dtype=torch.float32)
    fallback = torch.zeros(k, dtype=torch.float32)
    ctx = torch.zeros((k, 6), dtype=torch.float32)
    physical = [c.physical_remaining_s or 0.0 for c in obs.candidates]
    min_physical = min(physical) if physical else 0.0

    for i, cand in enumerate(obs.candidates):
        cand_mask[i] = True
        age = obs.packet_age_s or 0.0
        ctx[i] = torch.tensor([
            obs.packet_bits / cfg.bits_ref,
            age / cfg.time_scale_s,
            float(obs.packet_age_s is not None),
            max(0.0, (cand.physical_remaining_s or 0.0) - min_physical) / cfg.time_scale_s,
            (cand.physical_remaining_s or 0.0) / cfg.time_scale_s,
            float(max(0, cand.remaining_hops - 1)),
        ], dtype=torch.float32)
        fallback[i] = ((cand.physical_remaining_s or 0.0) / cfg.time_scale_s
                       + float(cand.corridor[0].link.data_wait_bits or 0.0)
                       / (cand.corridor[0].link.rate_bps * cfg.time_scale_s))
        covered_prop = 0.0
        for scenario in range(r):
            query_shift = 0.0 if scenario == 0 else max(
                0.0, float(cand.corridor[0].link.data_wait_bits or 0.0)
                / cand.corridor[0].link.rate_bps)
            recursive_query_s = obs.now_s + query_shift
            for j, slot in enumerate(cand.corridor[:m]):
                snap = slot.link
                query_time_s = recursive_query_s if recursive_eta else slot.query_time_s + query_shift
                adjusted = CorridorResource(
                    link=snap, hop_index=slot.hop_index, direction=slot.direction,
                    peer=slot.peer, query_time_s=query_time_s,
                    horizon_s=slot.horizon_s, valid=slot.valid,
                    missing_reason=slot.missing_reason)
                row = _physical_slot_features(obs, cand, adjusted, 1, cfg)
                x[i, scenario, j] = torch.tensor(row, dtype=torch.float32)
                observed = bool(snap.local or (snap.received_at is not None
                                               and snap.valid_at(obs.now_s)))
                # Continuous prefix: once a slot is missing, later slots are 0.
                if observed and all(resource_mask[i, scenario, :j]):
                    resource_mask[i, scenario, j] = True
                else:
                    x[i, scenario, j] = 0.0
                if j < len(cand.corridor):
                    covered_prop += snap.propagation_s
                recursive_query_s += (
                    float(snap.data_wait_bits or 0.0) / snap.rate_bps
                    + float(snap.current_residual_bits or 0.0) / snap.rate_bps
                    + obs.packet_bits / snap.rate_bps
                    + snap.propagation_s)
            remaining_physical = cand.physical_remaining_s
            if remaining_physical is None:
                remaining_physical = max(0.0, covered_prop)
            suffix_value = max(0.0, remaining_physical - covered_prop) / cfg.time_scale_s
            # A long legal path may still have a valid scenario when the
            # kernel supplied a complete physical remaining-time suffix.  The
            # old hop-count cutoff silently discarded exactly those paths.
            physical_suffix_known = (
                cand.physical_remaining_s is not None
                and cand.physical_remaining_s + 1e-9 >= covered_prop)
            valid_scenario = bool(
                resource_mask[i, scenario, 0]
                and certified_contract
                and (cand.remaining_hops <= m or physical_suffix_known))
            scenario_mask[i, scenario] = valid_scenario
            suffix[i, scenario] = suffix_value if valid_scenario else 0.0
    return PairInputs(
        x=x, ctx=ctx, resource_mask=resource_mask, scenario_mask=scenario_mask,
        cand_mask=cand_mask, suffix=suffix, fallback_cost=fallback,
    )


def _pad(value: Sequence[float], width: int = 32) -> tuple[float, ...]:
    if len(value) > width:
        raise ValueError("token value exceeds model width")
    return tuple(float(v) for v in value) + tuple(0.0 for _ in range(width - len(value)))


def _direction_id(direction: str | None) -> int:
    return _DIRECTION_IDS.get(direction or "", 0)


def _direction_onehot(direction: str | None) -> list[float]:
    out = [0.0] * 5
    out[_DIRECTION_IDS.get(direction or "", 0)] = 1.0
    return out


def _token_values_contact(snap: LinkSnapshot, now: float, cfg: FeatureConfig,
                          *, direction: str | None = None,
                          hop: int = 0) -> tuple[float, ...]:
    rem = snap.remaining_contact_s
    known_contact = rem is not None and snap.available is not None
    observed = bool(snap.local or snap.received_at is not None)
    values = [
        *_direction_onehot(direction),
        float(snap.local), float(hop) / 3.0,
        snap.propagation_s / cfg.time_scale_s,
        snap.rate_bps / cfg.rate_ref_bps,
        0.0, 0.0 if rem is None else rem / cfg.time_scale_s,
        0.0 if rem is None else rem / cfg.time_scale_s,
        float(known_contact), float(snap.available is True),
        float(snap.available is True), float(snap.available is not None),
        float(snap.generation >= 0), float(snap.rate_bps > 0),
        float(hop <= 3), 0.0, 0.0, 0.0, 0.0, 0.0,
        float(snap.remaining_contact_s is not None),
        float(snap.data_wait_bits is not None or snap.control_wait_bits is not None),
        float(snap.current_residual_bits is not None),
        0.0, 0.0, float(observed), 0.0, float(observed),
        float(snap.available is True), 0.0, float(snap.local),
    ]
    return _pad(values[:32])


def _token_values_service(snap: LinkSnapshot, packet_bits: int,
                          cfg: FeatureConfig, *, now: float | None = None) -> tuple[float, ...]:
    c = snap.rate_bps
    capacity = max(1.0, float(snap.queue_capacity_bits))
    wait = float(snap.data_wait_bits or 0.0)
    ctrl = float(snap.control_wait_bits or 0.0)
    residual = float(snap.current_residual_bits or 0.0)
    check_time = snap.observed_at if now is None else now
    observed = bool(snap.local or (snap.received_at is not None and snap.valid_at(check_time)))
    values = [
        wait / capacity, float(snap.data_wait_bits is not None),
        ctrl / capacity, float(snap.control_wait_bits is not None),
        residual / capacity, float(snap.current_residual_bits is not None),
        0.0, float(snap.current_residual_bits is not None),
        snap.queue_capacity_bits / cfg.buffer_ref_bits,
        c / cfg.rate_ref_bps,
        (wait + ctrl + residual) / (c * cfg.time_scale_s),
        float(observed), wait / capacity, float(snap.data_wait_bits is not None),
        0.0, float(snap.observed_arrival_bps is not None),
        0.0, 0.0,
        float(wait <= 0.0), float(wait + ctrl >= capacity),
        0.0, 0.0, float(snap.local), float(observed),
    ]
    return _pad(values[:24])


def _token_values_packet(obs: DecisionObservation,
                         cfg: FeatureConfig) -> tuple[float, ...]:
    values = [
        obs.packet_bits / cfg.bits_ref,
        (obs.packet_age_s or 0.0) / cfg.time_scale_s,
        float(obs.packet_age_s is not None),
        len(obs.visited_nodes) / 16.0,
        len(obs.candidates) / 4.0, float(len(obs.candidates) > 0),
        0.0, 0.0,
        0.0, 0.0,
        float(False), len(obs.candidates) / 4.0,
        0.0, 0.0, len(obs.visited_nodes) / 16.0, 0.0,
    ]
    return _pad(values[:16])


def _token_values_control(snap: LinkSnapshot, now: float,
                          cfg: FeatureConfig, *, direction: str | None = None,
                          hop: int = 0) -> tuple[float, ...]:
    age = max(0.0, now - snap.observed_at)
    valid = bool(snap.local or (snap.received_at is not None and snap.valid_at(now)))
    values = [
        *_direction_onehot(direction), float(hop) / 3.0,
        float(snap.data_wait_bits or 0.0) / cfg.buffer_ref_bits,
        float(snap.data_wait_bits is not None),
        float(snap.control_wait_bits or 0.0) / cfg.buffer_ref_bits,
        float(snap.control_wait_bits is not None),
        float(snap.current_residual_bits or 0.0) / cfg.buffer_ref_bits,
        float(snap.current_residual_bits is not None),
        snap.rate_bps / cfg.rate_ref_bps,
        snap.queue_capacity_bits / cfg.buffer_ref_bits,
        age / cfg.time_scale_s,
        age / cfg.time_scale_s,
        0.0 if snap.valid_until is None else max(0.0, snap.valid_until - now) / cfg.time_scale_s,
        1.0, 0.0, float(valid), float(not valid),
    ]
    return _pad(values[:20])


def _token_values_memory(history: Sequence[LinkSnapshot], now: float,
                         cfg: FeatureConfig, *, direction: str | None = None) -> tuple[float, ...]:
    recent = list(history)[-4:]
    if not recent:
        return _pad([0.0] * 16)
    capacity = max(1.0, float(recent[0].queue_capacity_bits))
    vals = [float(s.data_wait_bits or 0.0) / capacity for s in recent]
    slopes = [(vals[i + 1] - vals[i]) / max(1e-9, recent[i + 1].observed_at - recent[i].observed_at)
              for i in range(len(vals) - 1)]
    ages = [max(0.0, now - s.observed_at) for s in recent]
    same_generation = all(s.generation == recent[-1].generation for s in recent)
    values = [
        *_direction_onehot(direction),
        ages[-1] / cfg.time_scale_s,
        ages[-2] / cfg.time_scale_s if len(ages) > 1 else 0.0,
        slopes[-1] if slopes else 0.0, float(bool(slopes)),
        sum(vals) / len(vals), max(vals),
        0.0, 0.0,
        len(recent) / 8.0,
        (recent[-1].observed_at - recent[0].observed_at) / cfg.time_scale_s,
        float(same_generation), 1.0,
    ]
    return _pad(values[:16])


def build_evidence_tokens(
    obs: DecisionObservation, *, max_tokens: int = 32,
    feature_config: FeatureConfig | None = None,
) -> tuple[EvidenceToken, ...]:
    """Build legal AETHER tokens from one decision observation."""
    obs.validate()
    cfg = feature_config or FeatureConfig()
    tokens: list[EvidenceToken] = [
        EvidenceToken(
            kind=TokenKind.PACKET, source_id=f"packet:{obs.packet_id}",
            t_generate=obs.packet_generated_at_s or obs.now_s,
            t_arrive=obs.packet_generated_at_s or obs.now_s,
            t_valid_until=None, version=obs.topology_version,
            confidence=Confidence.FACT, cost=0.0, mandatory=True,
            value=_token_values_packet(obs, cfg), direction=None,
            hop=len(obs.visited_nodes),
            token_id=f"packet:{obs.packet_id}",
        )
    ]
    for cand in obs.candidates:
        for slot in cand.corridor:
            snap = slot.link
            base = (
                TokenKind.CONTACT if slot.hop_index == 0 else TokenKind.CONTROL)
            val = (_token_values_contact(
                snap, obs.now_s, cfg, direction=slot.direction,
                hop=slot.hop_index)
                   if slot.hop_index == 0 else _token_values_control(
                       snap, obs.now_s, cfg, direction=slot.direction,
                       hop=slot.hop_index))
            confidence = (
                Confidence.MEASUREMENT if snap.local
                else (Confidence.MEASUREMENT if snap.received_at is not None
                      else Confidence.MISSING))
            tokens.append(EvidenceToken(
                kind=base, source_id=snap.resource_id,
                t_generate=snap.observed_at,
                t_arrive=snap.received_at if not snap.local else obs.now_s,
                t_valid_until=snap.valid_until,
                version=snap.generation, confidence=confidence,
                cost=0.0 if snap.local else 1.0,
                mandatory=bool(snap.local and slot.hop_index == 0),
                value=val, direction=slot.direction, hop=slot.hop_index,
                token_id=f"{base.value}:{snap.resource_id}:{slot.hop_index}",
                known_future=bool(
                    base == TokenKind.CONTACT
                    and snap.remaining_contact_s is not None),
            ))
            tokens.append(EvidenceToken(
                kind=TokenKind.SERVICE, source_id=snap.resource_id,
                t_generate=snap.observed_at,
                t_arrive=snap.received_at if not snap.local else obs.now_s,
                t_valid_until=snap.valid_until,
                version=snap.generation, confidence=confidence,
                cost=0.0 if snap.local else 1.0,
                mandatory=bool(snap.local and slot.hop_index == 0),
                value=_token_values_service(snap, obs.packet_bits, cfg,
                                                  now=obs.now_s),
                direction=slot.direction, hop=slot.hop_index,
                token_id=f"service:{snap.resource_id}:{slot.hop_index}",
            ))
    resource_direction = {c.resource_id: c.direction for c in obs.candidates}
    def _resource_direction(resource_id):
        parts = str(resource_id).split(":")
        return parts[3] if len(parts) >= 4 and parts[3] in DIRECTIONS else None
    for resource_id, history in sorted(obs.advertisement_history.items()):
        if len(history) < 2:
            continue
        recent_direction = resource_direction.get(
            resource_id, _resource_direction(resource_id))
        tokens.append(EvidenceToken(
            kind=TokenKind.MEMORY, source_id=f"memory:{resource_id}",
            t_generate=history[-1].observed_at,
            t_arrive=history[-1].received_at or obs.now_s,
            t_valid_until=history[-1].valid_until,
            version=history[-1].generation,
            confidence=Confidence.MEASUREMENT, cost=0.5, mandatory=False,
            value=_token_values_memory(
                history, obs.now_s, cfg, direction=recent_direction),
            direction=None, hop=0, token_id=f"memory:{resource_id}",
        ))
    # Resolve duplicate provenance deterministically.  Exact duplicates carry
    # no extra information; contradictory versions of the same source remain
    # visible and are marked conflict=True for the learned metadata channel.
    unique: list[EvidenceToken] = []
    by_identity: dict[tuple[TokenKind, str, int], int] = {}
    for token in tokens:
        identity = (token.kind, token.source_id, token.version)
        existing_index = by_identity.get(identity)
        if existing_index is None:
            by_identity[identity] = len(unique)
            unique.append(token)
            continue
        existing = unique[existing_index]
        if existing.value == token.value and existing.hop == token.hop:
            continue
        unique[existing_index] = replace(existing, conflict=True)
        unique.append(replace(token, conflict=True))
    tokens = unique
    # Keep legal mandatory evidence first, then deterministic source ordering.
    tokens.sort(key=lambda t: (
        not t.mandatory, _KIND_IDS[t.kind], t.source_id, t.hop, t.token_id))
    if len(tokens) > max_tokens:
        mandatory = [t for t in tokens if t.mandatory]
        optional = [t for t in tokens if not t.mandatory]
        tokens = (mandatory + optional)[:max_tokens]
    for token in tokens:
        token.validate(obs.now_s)
    return tuple(tokens)


def tokens_to_batch(
    tokens: Sequence[EvidenceToken], *, max_tokens: int = 32,
    decision_time: float | None = None,
) -> TokenBatch:
    width = max_tokens
    values = torch.zeros((width, 32), dtype=torch.float32)
    kinds = torch.zeros(width, dtype=torch.long)
    mask = torch.zeros(width, dtype=torch.bool)
    mandatory = torch.zeros(width, dtype=torch.bool)
    direction_ids = torch.zeros(width, dtype=torch.long)
    hops = torch.zeros(width, dtype=torch.long)
    versions = torch.zeros(width, dtype=torch.long)
    ages = torch.zeros(width, dtype=torch.float32)
    costs = torch.zeros(width, dtype=torch.float32)
    valid_remaining = torch.zeros(width, dtype=torch.float32)
    confidence_ids = torch.zeros(width, dtype=torch.long)
    known_future = torch.zeros(width, dtype=torch.bool)
    conflict = torch.zeros(width, dtype=torch.bool)
    ids: list[str] = []
    source_ids: list[str] = []
    now = (decision_time if decision_time is not None
           else max((t.t_generate for t in tokens), default=0.0))
    for i, token in enumerate(tokens[:width]):
        values[i] = torch.tensor(_pad(token.value), dtype=torch.float32)
        kinds[i] = _KIND_IDS[token.kind]
        mask[i] = True
        mandatory[i] = token.mandatory
        direction_ids[i] = _direction_id(token.direction)
        hops[i] = token.hop
        versions[i] = token.version
        ages[i] = max(0.0, now - token.t_generate)
        costs[i] = token.cost
        valid_remaining[i] = (
            0.0 if token.t_valid_until is None
            else max(0.0, token.t_valid_until - now))
        confidence_ids[i] = _CONFIDENCE_IDS[token.confidence]
        known_future[i] = bool(token.known_future)
        conflict[i] = bool(token.conflict)
        ids.append(token.token_id)
        source_ids.append(token.source_id)
    return TokenBatch(
        values=values, kinds=kinds, mask=mask, mandatory=mandatory,
        direction_ids=direction_ids, hops=hops, versions=versions,
        ages=ages, costs=costs, valid_remaining=valid_remaining,
        token_ids=tuple(ids),
        source_ids=tuple(source_ids), confidence_ids=confidence_ids,
        known_future=known_future, conflict=conflict,
    )
