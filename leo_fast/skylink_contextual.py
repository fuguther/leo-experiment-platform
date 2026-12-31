"""Distance-only SkyLink and its topology-round stream equations (19_skylink@4ad8d69).

Water filling here means sequential proportional capacity filling in rank order.
Only the local split has a conserving variant. The topology oracle deliberately
retains the upstream residual, queue threshold, and same-round source feedback.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np


def _nonnegative(value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"expected a finite nonnegative value, got {value!r}")


def _node(node: int) -> None:
    if type(node) is not int or node < 0:
        raise ValueError(f"invalid node ID {node!r}")


def distance_m(a: Sequence[float], b: Sequence[float]) -> float:
    x, y, z = a
    u, v, w = b
    return math.sqrt((x - u) ** 2 + (y - v) ** 2 + (z - w) ** 2)


def distance_bins_twice(distance: float) -> tuple[int, int]:
    """Keep upstream division and addition order, including boundary rounding."""
    _nonnegative(distance)
    scaled = distance / 1_000_000
    return 2 * int(scaled), 2 * int(scaled + 0.5) - 1


class TileKey(NamedTuple):
    source: int
    target: int
    grid: int
    bin_twice: int

    @property
    def context(self) -> tuple[float, ...]:
        offset = -self.grid / 2
        return (self.bin_twice / 2, offset, offset, offset, 0, 0, offset, offset)


class TileStats(NamedTuple):
    mean: float = 0.0
    count: int = 0


class RankedTarget(NamedTuple):
    target: int
    score: float
    tiles: tuple[TileKey, TileKey]


class ContextualUCB:
    """Ground IDs start at satellite_count. Only pass assigned GSLs to rank."""

    def __init__(self, satellite_count: int):
        _node(satellite_count)
        if not satellite_count:
            raise ValueError("expected at least one satellite")
        self.satellite_count = satellite_count
        self.stats: dict[TileKey, TileStats] = {}

    def rank(
        self,
        source: int,
        isls: Iterable[tuple[int, float]],
        gsls: Iterable[tuple[int, float]] = (),
    ) -> tuple[RankedTarget, ...]:
        """Freeze (target ID, distance in metres) pairs in ISL then GSL order."""
        _node(source)
        if source >= self.satellite_count:
            raise ValueError("expected a satellite source")
        candidates = {}
        for ground, links in ((False, isls), (True, gsls)):
            for target, distance in links:
                _node(target)
                if target == source or target in candidates:
                    raise ValueError("self or duplicate target")
                if (target >= self.satellite_count) != ground:
                    raise ValueError("target outside link namespace")
                a, b = distance_bins_twice(distance)
                candidates[target] = (TileKey(source, target, 0, a), TileKey(source, target, 1, b))

        totals = [0, 0]
        for keys in candidates.values():
            for key in keys:
                totals[key.grid] += self.stats.setdefault(key, TileStats()).count

        ranked = []
        for target, keys in candidates.items():
            score = 0.0
            for key in keys:
                mean, count = self.stats[key]
                if not count:
                    score = -math.inf
                    break
                score += mean - math.sqrt(2 * math.log(totals[key.grid]) / count)
            ranked.append(RankedTarget(target, score / 2, keys))
        return tuple(sorted(ranked, key=lambda item: item.score))

    def learn(self, ranking: Sequence[RankedTarget], cost: float) -> None:
        """Credit the saved decision-time primary, even if geometry has changed."""
        if isinstance(cost, bool) or not math.isfinite(cost):
            raise ValueError("expected a finite cost")
        if not ranking or cost <= 0:
            return
        for key in ranking[0].tiles:
            mean, count = self.stats[key]
            self.stats[key] = TileStats(
                (count * mean + cost) / (count + 1), count + int(count <= 10**10)
            )


@dataclass(frozen=True)
class Link:
    target: int
    outgoing: float
    physical: float
    # Optional fresh capacity sample for buffer settlement.
    buffer_capacity: float | None = None
    # Optional per-eligible-visit capacity tape (matches fresh gsl_capacity() draws on requeues).
    physical_samples: tuple[float, ...] = ()

    def __post_init__(self):
        _node(self.target)
        _nonnegative(self.outgoing)
        _nonnegative(self.physical)
        if self.buffer_capacity is not None:
            _nonnegative(self.buffer_capacity)
        if self.physical_samples:
            samples = tuple(float(x) for x in self.physical_samples)
            for sample in samples:
                _nonnegative(sample)
            object.__setattr__(self, "physical_samples", samples)


class Stream(NamedTuple):
    path: tuple[int | str, ...]
    rate: float


@dataclass(frozen=True)
class Allocation:
    sent: dict[int, tuple[Stream, ...]]
    transmitted: dict[int, float]
    remaining: tuple[Stream, ...]
    discrepancy: float


def allocate(
    streams: Sequence[Stream],
    links: Sequence[Link],
    *,
    mode: Literal["upstream_stream_reference", "conserving"] = "upstream_stream_reference",
    sample_cursors: dict[int, int] | None = None,
) -> Allocation:
    """Split eligible streams across ranked links. Inputs use common rate/budget units."""
    if mode not in ("upstream_stream_reference", "conserving"):
        raise ValueError("unknown allocation mode")
    if len({link.target for link in links}) != len(links):
        raise ValueError("duplicate target")
    for path, rate in streams:
        _nonnegative(rate)
        if not path or len(set(path)) != len(path):
            raise ValueError("expected a nonempty loop-free path")
        for node in path:
            _node(node)

    reference = mode == "upstream_stream_reference"
    remaining = list(streams)
    sent = {}
    transmitted = {}
    for link in links:
        eligible = [s for s in remaining if link.target not in s.path]
        total = sum(s.rate for s in eligible)
        if not total:
            if reference:
                break
            continue
        if link.physical_samples:
            idx = 0 if sample_cursors is None else sample_cursors.get(link.target, 0)
            if idx >= len(link.physical_samples):
                raise ValueError(f"exhausted physical_samples tape for target {link.target}")
            physical = link.physical_samples[idx]
            if sample_cursors is not None:
                sample_cursors[link.target] = idx + 1
        else:
            physical = link.physical
        capacity = 0.9 * physical
        transmitted[link.target] = min(link.outgoing, capacity, total)
        share = transmitted[link.target] / total
        estimate = min(1, capacity / total)
        # Ineligible streams stay at the front. Residuals are appended in input order.
        remaining = [s for s in remaining if link.target in s.path]
        transfers = []
        for path, rate in eligible:
            amount = share * rate
            transfers.append(Stream(path + (link.target,), amount))
            if reference and estimate < 1:
                remaining.append(Stream(path, (1 - estimate) * rate))
            elif not reference and rate > amount:
                remaining.append(Stream(path, rate - amount))
        sent[link.target] = tuple(transfers)

    delta = (
        sum(s.rate for s in streams)
        - sum(s.rate for group in sent.values() for s in group)
        - sum(s.rate for s in remaining)
    )
    return Allocation(sent, transmitted, tuple(remaining), delta)


class Reward(NamedTuple):
    drop_rate: float
    delay: float
    cost: float


def source_reward(generated: float, deliveries: Iterable[tuple[float, float]]) -> Reward:
    """Settle (rate, delay_ms) pairs from a consistent delivery ledger."""
    return _settle(generated, deliveries, allow_stale=False)


def _settle(generated: float, deliveries: Iterable[tuple[float, float]], *, allow_stale: bool) -> Reward:
    # A sub-threshold replacement may leave an older stream downstream.
    # PaketManager counts both copies, even if this makes the drop rate negative.
    _nonnegative(generated)
    delivered = delay = 0.0
    for rate, latency in deliveries:
        _nonnegative(rate)
        _nonnegative(latency)
        delivered += rate
        if generated:
            delay += rate * latency / generated
    if (
        not allow_stale
        and delivered > generated
        and not math.isclose(delivered, generated, rel_tol=1e-12)
    ):
        raise ValueError("delivered rate exceeds generation")
    drop = 1 - delivered / generated if generated else 0.0
    if delay >= 200:
        drop, delay = 1.0, 200.0
    return Reward(drop, delay, drop * 200 + (1 - drop) * delay)


@dataclass(frozen=True)
class StreamRound:
    outgoing: list[dict[int | str, tuple[Stream, ...]]]
    buffers: list[float]
    rewards: list[Reward]
    allocations: dict[int, Allocation]
    visits: list[int]
    kill_counter: int
    terminated_by_guard: bool


_KILL_LIMIT = 100_000


def upstream_stream_reference(
    generated: Sequence[float],
    ranked_links: Sequence[Sequence[Link]],
    positions: Sequence[Sequence[float]],
    core_capacities: Sequence[float],
) -> StreamRound:
    """Replay one PaketManager round. Nodes are satellites followed by ground stations."""
    n = len(generated)
    if len(ranked_links) != n or len(positions) != n + len(core_capacities):
        raise ValueError("inconsistent topology dimensions")
    for xyz in positions:
        if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
            raise ValueError("expected finite 3D coordinates")
    for capacity in core_capacities:
        _nonnegative(capacity)
    incoming = [{} for _ in positions]
    outgoing = [{} for _ in positions]
    for node, rate in enumerate(generated):
        _nonnegative(rate)
        if rate:
            incoming[node]["generation"] = (Stream((node,), rate),)
        for link in ranked_links[node]:
            if link.target == node or link.target >= len(positions):
                raise ValueError("invalid topology target")

    queue = deque(range(n))
    allocations = {}
    cursors: list[dict[int, int]] = [{} for _ in range(n)]
    visits = []
    counter = 0
    while queue and counter <= _KILL_LIMIT:
        node = queue.popleft()
        visits.append(node)
        streams = [s for group in incoming[node].values() for s in group]
        if node >= n:
            total = sum(s.rate for s in streams)
            share = min(core_capacities[node - n], total) / total if total else 0
            outgoing[node]["core"] = tuple(Stream(s.path + ("core",), share * s.rate) for s in streams)
            continue

        allocation = allocations[node] = allocate(
            streams, ranked_links[node], sample_cursors=cursors[node]
        )
        for target, batch in allocation.sent.items():
            counter += len(batch)
            previous = incoming[target].get(node)
            outgoing[node][target] = incoming[target][node] = batch
            if previous != batch and allocation.transmitted[target] >= 1 and target not in queue:
                queue.append(target)

    traffic = [sum(s.rate for group in row.values() for s in group) for row in outgoing]
    # Match Satellite.update_buffer's left-to-right addition at the binary threshold.
    capacities = [0.0] * n + list(core_capacities)
    for node, row in enumerate(ranked_links):
        for link in row:
            if link.buffer_capacity is not None:
                sample = link.buffer_capacity
            elif link.physical_samples:
                idx = cursors[node].get(link.target, 0)
                if idx >= len(link.physical_samples):
                    raise ValueError(f"exhausted physical_samples tape for buffer on ({node}, {link.target})")
                sample = link.physical_samples[idx]
                cursors[node][link.target] = idx + 1
            else:
                sample = link.physical
            capacities[node] += min(link.outgoing, sample)
    buffers = [
        (4e8 if i < n else 8e9) if rate >= capacities[i] else 0.0 for i, rate in enumerate(traffic)
    ]

    deliveries = [[] for _ in generated]
    for row in outgoing[n:]:
        for path, rate in row.get("core", ()):
            nodes = path[:-1]
            delay = 0.0
            for i in nodes:
                if buffers[i] and traffic[i]:
                    delay += buffers[i] / traffic[i]
            for source, target in itertools.pairwise(nodes):
                delay += distance_m(positions[source], positions[target]) / 299792.458
            deliveries[nodes[0]].append((rate, delay))
    rewards = [
        _settle(rate, batch, allow_stale=True) for rate, batch in zip(generated, deliveries, strict=True)
    ]
    return StreamRound(outgoing, buffers, rewards, allocations, visits, counter, bool(queue))


def isl_capacity(distance: float, *, failed: bool = False) -> float:
    _nonnegative(distance)
    if not distance:
        raise ValueError("ISL distance must be positive")
    area = math.pi * (0.1 / 2) ** 2
    density = 0.1 / (math.pi * (distance * 1.744e-5) ** 2)
    noise = 1.38e-23 * 290 * 5e9
    return 1 if failed else float(0.08 * 5e9 * np.log2(1 + density * area * 0.9 / noise))


def gsl_capacity(
    satellite_lon_lat: Sequence[float],
    ground_lon_lat: Sequence[float],
    attenuation_row: Sequence[float],
    normal_draws: tuple[float, float],
    *,
    failed: bool = False,
) -> float:
    """Reproduce State.as_vector() geometry and both normal multipliers from a tape."""
    if len(satellite_lon_lat) != 2 or len(ground_lon_lat) != 2:
        raise ValueError("expected longitude and latitude")
    attenuation_draw, noise_draw = normal_draws
    if not all(math.isfinite(x) and x > 0 for x in normal_draws):
        raise ValueError("expected positive finite multipliers")
    ground = np.asarray(ground_lon_lat, dtype=float)
    delta = np.asarray(satellite_lon_lat, dtype=float) - ground
    if ground.shape != (2,) or delta.shape != (2,) or not (np.isfinite(ground).all() and np.isfinite(delta).all()):
        raise ValueError("invalid GSL geometry")
    distance = float(np.linalg.norm(delta))
    if not distance or not math.isfinite(distance):
        raise ValueError("invalid GSL geometry")
    norm = distance * float(np.linalg.norm(ground))
    # Match upstream src/satellite.py:127-131 where zero ground norm yields NaN elevation -> el_i=0.
    with np.errstate(divide="ignore", invalid="ignore"):
        angle = np.arccos(np.sum(delta * ground) / norm)
        elevation = 90 - 180 * angle / math.pi
    grid = np.arange(20, 90, 0.1)
    if len(attenuation_row) != len(grid):
        raise ValueError("expected one attenuation sample per elevation")
    attenuation = np.float64(attenuation_row[np.argmin(np.abs(grid - elevation))]) * attenuation_draw
    _nonnegative(attenuation)
    loss = 20 * math.log10(4 * math.pi * distance * 19 * 1e9 / 299792458)
    transmission = 10 ** (-attenuation / 10)
    temperature = 275 * (1 - transmission) + 2.7 * transmission
    noise = 1.38e-23 * 250e6 * temperature * noise_draw
    received = 10 ** ((34.6 - loss + 10.8 - attenuation) / 10)
    return 1 if failed else 250e6 * math.log2(1 + received / noise)
