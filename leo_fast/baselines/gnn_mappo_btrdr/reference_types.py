"""Immutable observations. All durations are seconds, distances metres and rates bit/s."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple


def nonnegative(*values):
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("expected nonnegative finite measurements")


def indices(*values):
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError("expected nonnegative integer identifiers")


@dataclass(frozen=True, order=True)
class Edge:
    i: int
    k: int
    j: int
    m: int

    def __post_init__(self):
        indices(*self.key)
        if self.i >= self.j:
            raise ValueError("edge endpoints must be canonical")

    @property
    def key(self):
        return self.i, self.k, self.j, self.m

    @property
    def ports(self):
        return ((self.i, self.k), (self.j, self.m))


Path = tuple[Edge, ...]


@dataclass(frozen=True)
class Descriptor:
    p: float
    period: float
    scans: int = 10

    def __post_init__(self):
        indices(self.scans)
        nonnegative(self.period)
        if self.period == 0 or not 0 < self.p <= 1 or not self.scans:
            raise ValueError("invalid scan budget")


@dataclass(frozen=True)
class Link:
    distance: float
    life: float
    status: str = "OFF"
    setup: float = 0.0  # nominal OFF or observed PAT residual, never a hidden draw
    age: float = 0.0
    descriptor: Descriptor | None = None
    omega: float = 0.0
    available: bool = True
    bandwidth: float | None = None

    def __post_init__(self):
        nonnegative(self.distance, self.life, self.setup, self.age, self.omega)
        if self.available and not self.distance:
            raise ValueError("visible edge needs positive distance")
        if self.bandwidth is not None:
            nonnegative(self.bandwidth)
            if not self.bandwidth:
                raise ValueError("nonpositive bandwidth")
        if self.status not in ("OFF", "PAT", "ACTIVE"):
            raise ValueError("invalid link state")


@dataclass(frozen=True)
class Flow:
    id: int
    source: int
    destination: int
    total: float
    remaining: float
    rate: float
    arrival: float = 0.0
    served: bool = False
    service: Path = ()
    target: Path = ()
    candidates: tuple[Path, ...] = ()

    def __post_init__(self):
        indices(self.id, self.source, self.destination)
        nonnegative(self.total, self.remaining, self.rate, self.arrival)
        if (
            self.source == self.destination
            or self.remaining > self.total
            or not min(self.total, self.rate)
        ):
            raise ValueError("invalid flow")
        object.__setattr__(self, "service", tuple(self.service))
        object.__setattr__(self, "target", tuple(self.target))
        object.__setattr__(self, "candidates", tuple(map(tuple, self.candidates)))

    @property
    def held(self):
        return frozenset(self.service + self.target)


@dataclass(frozen=True)
class Snapshot:
    links: Mapping[Edge, Link]
    flows: tuple[Flow, ...]
    slots: int = 4
    time: float = 0.0
    horizon: float = 300.0
    phases: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ground: frozenset[int] = frozenset()
    processing: float = 0.005
    heartbeat: float = 1.0
    speed: float = 299792458.0
    used: Mapping[Edge, int] = field(default_factory=dict)
    active: Mapping[Edge, int] = field(default_factory=dict)

    def __post_init__(self):
        indices(self.slots, *self.ground)
        nonnegative(self.time, self.processing, self.heartbeat, self.horizon, self.speed, *self.phases)
        if len(self.phases) != 3 or min(self.slots, self.heartbeat, self.horizon, self.speed) <= 0:
            raise ValueError("invalid snapshot constants")
        for name in ("used", "active", "links"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name, cast in (("ground", frozenset), ("flows", tuple), ("phases", tuple)):
            object.__setattr__(self, name, cast(getattr(self, name)))
        if len({f.id for f in self.flows}) != len(self.flows):
            raise ValueError("duplicate flow")
        for f in self.flows:
            if not f.held.union(*f.candidates) <= self.links.keys():
                raise ValueError("unknown path edge")
        for e in self.used.keys() | self.active.keys():
            n = self.used.get(e, 0)
            indices(n, self.active.get(e, 0))
            if e not in self.links or not self.active.get(e, 0) <= n <= self.slots:
                raise ValueError("inconsistent slot counts")


class Incidence(NamedTuple):
    path_owner_flow: tuple
    path_action_slot: tuple
    pe_path_idx: tuple
    pe_edge_idx: tuple
    pe_demand_idx: tuple
    demand_flow_idx: tuple
    demand_edge_idx: tuple
    edge_terminal_idx: tuple
