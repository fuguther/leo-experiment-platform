"""Shared, algorithm-neutral contracts for the four routing candidates.

The online contract is intentionally smaller than the simulator's internal
state.  It contains only measurements that a node can legally read: its own
link state, locally cached arrived advertisements, packet metadata, and static
topology plans.  Training-only truth never appears here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any, Mapping, Sequence


class Fate(str, Enum):
    DELIVERED = "delivered"
    DROP_QUEUE_FULL = "drop_queue_full"
    DROP_NO_ROUTE = "drop_no_route"
    DROP_MAX_HOPS = "drop_max_hops"
    DROP_DEADLINE = "drop_deadline"
    DROP_STALE_ACTION = "drop_stale_action"
    PENDING = "pending"


class TokenKind(str, Enum):
    CONTACT = "contact"
    SERVICE = "service"
    PACKET = "packet"
    CONTROL = "control"
    MEMORY = "memory"


class Confidence(str, Enum):
    FACT = "fact"
    MEASUREMENT = "measurement"
    COMMITMENT = "commitment"
    PREDICTION = "prediction"
    MISSING = "missing"


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _nonnegative(value: float, name: str) -> float:
    value = _finite(value, name)
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


@dataclass(frozen=True)
class ResourceKey:
    """Stable directed-ISL identity; generation is part of the key."""
    src_sat: int
    direction: str
    peer_sat: int
    generation: int

    def validate(self) -> None:
        if self.src_sat < 0 or self.peer_sat < 0:
            raise ValueError("resource satellite ids must be >= 0")
        if self.direction not in ("N", "S", "E", "W"):
            raise ValueError("resource direction must be N/S/E/W")
        if self.generation < 0:
            raise ValueError("resource generation must be >= 0")


@dataclass(frozen=True)
class DecisionKey:
    run_id: str
    rollout_id: int
    event_seq: int
    decision_id: int
    pid: int
    hop_index: int
    actor_sat: int

    def validate(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        if min(self.rollout_id, self.event_seq, self.decision_id,
               self.pid, self.hop_index, self.actor_sat) < -1:
            raise ValueError("decision identity contains an invalid negative value")


@dataclass(frozen=True)
class AttemptKey:
    run_id: str
    event_seq: int
    packet_kind: str
    packet_id: int
    attempt_no: int
    resource: ResourceKey

    def validate(self) -> None:
        if not self.run_id or not self.packet_kind:
            raise ValueError("attempt identity strings must be non-empty")
        if min(self.event_seq, self.packet_id, self.attempt_no) < -1:
            raise ValueError("attempt identity contains an invalid negative value")
        self.resource.validate()


@dataclass(frozen=True)
class LinkSnapshot:
    """One observation of a directional link.

    ``data_wait_bits`` excludes the packet currently in service, while
    ``current_residual_bits`` is the amount still to transmit for that packet.
    Either remote term may be ``None`` when the arrived advertisement did not
    carry it.  Missing is therefore distinguishable from an observed zero.
    """

    resource_id: str
    generation: int
    observed_at: float
    received_at: float | None
    valid_until: float | None
    rate_bps: float
    queue_capacity_bits: int
    data_wait_bits: float | None
    control_wait_bits: float | None
    current_residual_bits: float | None
    propagation_s: float
    remaining_contact_s: float | None
    available: bool | None
    local: bool
    observed_arrival_bps: float | None = None
    arrival_attempt_bits_window: int | None = None
    arrival_window_s: float | None = None
    scope_version: str = "isl-snapshot/v1"

    def validate(self, now: float | None = None) -> None:
        if not self.resource_id or not isinstance(self.resource_id, str):
            raise ValueError("resource_id must be a non-empty string")
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) \
                or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")
        _finite(self.observed_at, "observed_at")
        if self.received_at is not None:
            _finite(self.received_at, "received_at")
            if self.received_at < self.observed_at:
                raise ValueError("received_at precedes observed_at")
        if self.valid_until is not None:
            _finite(self.valid_until, "valid_until")
            if self.valid_until < self.observed_at:
                raise ValueError("valid_until precedes observed_at")
        if _finite(self.rate_bps, "rate_bps") <= 0:
            raise ValueError("rate_bps must be > 0")
        if isinstance(self.queue_capacity_bits, bool) \
                or not isinstance(self.queue_capacity_bits, int) \
                or self.queue_capacity_bits < 0:
            raise ValueError("queue_capacity_bits must be a non-negative integer")
        for name in ("data_wait_bits", "control_wait_bits", "current_residual_bits"):
            value = getattr(self, name)
            if value is not None:
                _nonnegative(value, name)
        _nonnegative(self.propagation_s, "propagation_s")
        if self.remaining_contact_s is not None:
            _nonnegative(self.remaining_contact_s, "remaining_contact_s")
        if self.observed_arrival_bps is not None:
            _nonnegative(self.observed_arrival_bps, "observed_arrival_bps")
        if self.arrival_attempt_bits_window is not None:
            _nonnegative(self.arrival_attempt_bits_window,
                         "arrival_attempt_bits_window")
        if self.arrival_window_s is not None:
            _nonnegative(self.arrival_window_s, "arrival_window_s")
        if not self.scope_version:
            raise ValueError("scope_version must be non-empty")
        if now is not None and not self.valid_at(now):
            raise ValueError(f"snapshot is not valid at {now}: {self.resource_id}")

    def valid_at(self, now: float) -> bool:
        now = _finite(now, "now")
        if self.received_at is None or now < self.received_at:
            return False
        return self.valid_until is None or now <= self.valid_until

    @property
    def known_work_bits(self) -> float:
        return (float(self.data_wait_bits or 0.0)
                + float(self.control_wait_bits or 0.0)
                + float(self.current_residual_bits or 0.0))

    @property
    def residual_valid(self) -> bool:
        return self.current_residual_bits is not None


@dataclass(frozen=True)
class CorridorResource:
    """A resource slot along a candidate's legal physical reference preview."""

    link: LinkSnapshot
    hop_index: int
    direction: str
    peer: int
    query_time_s: float
    horizon_s: float
    valid: bool
    missing_reason: str | None = None

    def validate(self) -> None:
        self.link.validate()
        if self.hop_index < 0:
            raise ValueError("hop_index must be >= 0")
        _nonnegative(self.query_time_s, "query_time_s")
        if _nonnegative(self.horizon_s, "horizon_s") <= 0:
            raise ValueError("horizon_s must be > 0")


@dataclass(frozen=True)
class CandidateObservation:
    action_index: int
    direction: str
    peer: int
    resource_id: str
    path_nodes: tuple[int, ...]
    path_resources: frozenset[str]
    corridor: tuple[CorridorResource, ...]
    remaining_hops: int
    physical_remaining_s: float | None = None

    def validate(self) -> None:
        if self.action_index < 0:
            raise ValueError("action_index must be >= 0")
        if not self.direction or not self.resource_id:
            raise ValueError("candidate direction/resource_id must be non-empty")
        if self.remaining_hops < 0:
            raise ValueError("remaining_hops must be >= 0")
        if self.physical_remaining_s is not None:
            _nonnegative(self.physical_remaining_s, "physical_remaining_s")
        for slot in self.corridor:
            slot.validate()


@dataclass(frozen=True)
class DecisionObservation:
    decision_id: int
    satellite: int
    now_s: float
    destination: int
    packet_id: int
    packet_bits: int
    packet_generated_at_s: float | None
    packet_age_s: float | None
    visited_nodes: tuple[int, ...]
    candidates: tuple[CandidateObservation, ...]
    local_control_wait_bits: float
    advertisement_history: Mapping[str, tuple[LinkSnapshot, ...]] = field(
        default_factory=dict)
    topology_version: int = 0
    run_id: str = ""
    rollout_id: int = -1
    event_seq: int = -1

    @property
    def decision_key(self) -> DecisionKey:
        return DecisionKey(
            run_id=self.run_id, rollout_id=self.rollout_id,
            event_seq=self.event_seq, decision_id=self.decision_id,
            pid=self.packet_id, hop_index=len(self.visited_nodes),
            actor_sat=self.satellite,
        )

    def validate(self) -> None:
        if self.decision_id < 0:
            raise ValueError("decision_id must be >= 0")
        if self.satellite < 0 or self.destination < 0:
            raise ValueError("satellite/destination must be non-negative")
        _nonnegative(self.now_s, "now_s")
        if isinstance(self.packet_bits, bool) or not isinstance(self.packet_bits, int) \
                or self.packet_bits <= 0:
            raise ValueError("packet_bits must be a positive integer")
        if self.packet_generated_at_s is not None:
            _finite(self.packet_generated_at_s, "packet_generated_at_s")
        if self.packet_age_s is not None:
            _nonnegative(self.packet_age_s, "packet_age_s")
        _nonnegative(self.local_control_wait_bits, "local_control_wait_bits")
        for i, cand in enumerate(self.candidates):
            if cand.action_index != i:
                raise ValueError("candidate action_index must equal tuple position")
            cand.validate()
        if len({c.direction for c in self.candidates}) != len(self.candidates):
            raise ValueError("candidate directions must be unique")

    def legal_mask(self) -> tuple[bool, ...]:
        return tuple(True for _ in self.candidates)


@dataclass(frozen=True)
class RoutingDecision:
    action_index: int
    direction: str
    probabilities: tuple[float, ...]
    log_probability: float
    auxiliary: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, observation: DecisionObservation) -> None:
        observation.validate()
        if not observation.candidates:
            raise ValueError("cannot validate a decision without legal candidates")
        if not 0 <= self.action_index < len(observation.candidates):
            raise ValueError("action index is outside the legal candidate set")
        if self.direction != observation.candidates[self.action_index].direction:
            raise ValueError("direction and action index disagree")
        if len(self.probabilities) != len(observation.candidates):
            raise ValueError("probability vector has the wrong length")
        if any((not isfinite(p) or p < 0) for p in self.probabilities):
            raise ValueError("probabilities must be finite and non-negative")
        if abs(sum(self.probabilities) - 1.0) > 1e-5:
            raise ValueError("probabilities must sum to one")
        _finite(self.log_probability, "log_probability")


@dataclass(frozen=True)
class DecisionOutcome:
    decision_id: int
    satellite: int
    packet_id: int
    action_index: int
    direction: str
    probabilities: tuple[float, ...]
    auxiliary: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceToken:
    """AETHER evidence token with mandatory online provenance."""

    kind: TokenKind
    source_id: str
    t_generate: float
    t_arrive: float | None
    t_valid_until: float | None
    version: int
    confidence: Confidence
    cost: float
    mandatory: bool
    value: tuple[float, ...]
    direction: str | None = None
    hop: int = 0
    token_id: str = ""
    known_future: bool = False
    conflict: bool = False

    def validate(self, decision_time: float) -> None:
        if not self.source_id or not isinstance(self.source_id, str):
            raise ValueError("token source_id must be non-empty")
        _nonnegative(self.t_generate, "t_generate")
        _nonnegative(decision_time, "decision_time")
        if self.t_generate > decision_time:
            raise ValueError("token was generated after the decision")
        if self.t_arrive is not None:
            _nonnegative(self.t_arrive, "t_arrive")
            if self.t_arrive > decision_time:
                raise ValueError("token has not arrived at decision time")
        if self.t_valid_until is not None:
            _finite(self.t_valid_until, "t_valid_until")
            if self.t_valid_until < decision_time:
                raise ValueError("token is expired at decision time")
        if isinstance(self.version, bool) or not isinstance(self.version, int) \
                or self.version < 0:
            raise ValueError("token version must be a non-negative integer")
        _nonnegative(self.cost, "cost")
        if self.hop < 0:
            raise ValueError("token hop must be >= 0")
        if not self.value or len(self.value) > 32:
            raise ValueError("token value must contain 1..32 finite entries")
        for v in self.value:
            _finite(v, "token value")

    def age_at(self, decision_time: float) -> float:
        decision_time = _nonnegative(decision_time, "decision_time")
        if decision_time < self.t_generate:
            raise ValueError("decision time precedes token generation")
        return decision_time - self.t_generate


def coerce_legal_action(probabilities: Sequence[float], mask: Sequence[bool],
                        action_index: int) -> tuple[float, ...]:
    """Apply a strict legal mask without allowing epsilon to leak probability."""
    if len(probabilities) != len(mask) or len(mask) != len(probabilities):
        raise ValueError("probability/mask length mismatch")
    allowed = [i for i, ok in enumerate(mask) if ok]
    if not allowed:
        raise ValueError("no legal action")
    if action_index not in allowed:
        raise ValueError("selected action is illegal")
    total = sum(float(probabilities[i]) for i in allowed)
    if total <= 0 or not isfinite(total):
        uniform = 1.0 / len(allowed)
        return tuple(uniform if ok else 0.0 for ok in mask)
    return tuple(float(probabilities[i]) / total if ok else 0.0
                 for i, ok in enumerate(mask))
