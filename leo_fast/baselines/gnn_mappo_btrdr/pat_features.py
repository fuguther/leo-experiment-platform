"""FOU prediction using only the frozen scan law and elapsed acquisition time."""

import itertools
import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .reference_types import Descriptor, Link, Path, Snapshot, nonnegative


def fou_descriptor(distance, omega, *, scale=1.0):
    nonnegative(distance, scale)
    if not math.isfinite(omega):
        raise ValueError("nonfinite angular velocity")
    sigma = scale * math.sqrt(1e-8 + (50 / max(distance, 1)) ** 2 + (0.035 * max(omega, 0)) ** 2)
    points = min(400, max(4, math.ceil((6 * sigma / 0.00015) ** 2)))
    radius = min(3.0, math.sqrt(points) * 0.000075 / sigma) if sigma else 3.0
    return Descriptor(max(1e-6, -math.expm1(-(radius**2) / 2)), points * 0.005)


class Law(NamedTuple):
    # Uniform success intervals (start, end, mass), plus one failure atom.
    intervals: tuple
    deadline: float
    failure: float

    def mass(self, t):
        return sum(w * min(1.0, max(0.0, (t - a) / (b - a))) for a, b, w in self.intervals)

    def mean(self):
        return self.deadline * self.failure + sum((a + b) * w / 2 for a, b, w in self.intervals)

    def before(self, t):
        pieces = [(a, min(t, b), w * (min(t, b) - a) / (b - a)) for a, b, w in self.intervals if t > a]
        p = sum(x[2] for x in pieces)
        return min(1.0, p), Law(
            tuple((a, b, w / p) for a, b, w in pieces if p), min(t, self.deadline), 0.0
        )


@lru_cache(maxsize=4096)
def residual(d: Descriptor, age: float = 0.0) -> Law:
    nonnegative(age)
    stop = d.period * d.scans - age
    if stop <= 1e-12:
        return Law((), 0.0, 1.0)
    miss = 1 - d.p
    k0 = min(d.scans - 1, int(age // d.period))
    r0 = age - k0 * d.period
    pieces = []
    first_mass = (miss**k0) * d.p * ((d.period - r0) / d.period)
    if first_mass > 0.0 and d.period - r0 > 0.0:
        pieces.append((0.0, d.period - r0, first_mass))
    for scan in range(k0 + 1, d.scans):
        mass = (miss**scan) * d.p
        if mass > 0.0:
            left = (scan - k0) * d.period - r0
            pieces.append((left, left + d.period, mass))
    fail_mass = miss**d.scans
    survival = sum(w for _, _, w in pieces) + fail_mass
    if not survival:
        return Law((), 0.0, 1.0)
    return Law(tuple((a, b, w / survival) for a, b, w in pieces), max(0.0, stop), fail_mass / survival)


def conditional_stats(d, age, window):
    law = residual(d, age)
    q = law.deadline
    cumulative = 0.0
    for a, b, w in law.intervals:
        if cumulative + w >= 0.9:
            q = a + (b - a) * (0.9 - cumulative) / w
            break
        cumulative += w
    return min(1.0, law.mass(window)), law.mean(), q


def setup(link: Link):
    if link.status == "ACTIVE":
        return 0.0, 1.0
    if link.descriptor is None:
        return link.setup, 1.0
    if link.status == "OFF":
        d = link.descriptor
        if d.p == 1:
            return d.period / 2, 1.0
        probability = -math.expm1(d.scans * math.log1p(-d.p))
        miss = 1 - d.p
        if d.p < 0.01:
            scans = sum((i + 0.5) * miss**i for i in range(d.scans)) * d.p / probability
        else:
            failure = miss**d.scans
            scans = 0.5 + miss / d.p - d.scans * failure / (1 - failure)
        return scans * d.period, probability
    p, success = residual(link.descriptor, link.age).before(math.inf)
    return success.mean(), p


@lru_cache(maxsize=32)
def quadrature(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return tuple(zip(((x + 1) / 2).tolist(), (w / 2).tolist()))


def parallel(laws, floor):
    """Match upstream 5-point Gauss-Legendre rule, bisecting subintervals when len(laws) > 9."""
    if not laws:
        return floor, floor
    cuts = sorted({floor} | {b for law in laws for _, b, _ in law.intervals if b > floor})

    def cdf(t):
        return math.prod(law.mass(t) for law in laws)

    rule = quadrature(5)

    def _gl5(a, b):
        return (b - a) * sum(w * (1 - cdf(a + (b - a) * x)) for x, w in rule)

    bisect = len(laws) > 9
    mean = floor
    for a, b in itertools.pairwise(cuts):
        if b - a <= 1e-15:
            continue
        if bisect:
            m = 0.5 * (a + b)
            mean += _gl5(a, m) + _gl5(m, b)
        else:
            mean += _gl5(a, b)
    low, high = floor, cuts[-1]
    for _ in range(60):
        mid = (low + high) / 2
        if cdf(mid) < 0.9:
            low = mid
        else:
            high = mid
    return mean, high


class Readiness(NamedTuple):
    life: float
    probability: float
    mean: float
    p90: float


def _acquisition(s, path, window):
    fixed = 0.0
    laws = []
    prob = 1.0
    for e in path:
        link = s.links[e]
        if link.status == "ACTIVE":
            continue
        if link.descriptor is None:
            fixed = max(fixed, link.setup)
            if fixed >= window:
                return 0.0, 0.0, 0.0
        else:
            p, conditional = residual(link.descriptor, link.age).before(window)
            if not p:
                return 0.0, 0.0, 0.0
            laws.append(conditional)
            prob *= p
    return prob, *parallel(laws, fixed)


def readiness(s: Snapshot, path: Path, lookahead=True):
    if not path:
        return Readiness(0.0, 1.0, 0.0, 0.0)
    window = min(s.links[e].life for e in path) if lookahead else math.inf
    p, mean, p90 = _acquisition(s, path, window)
    if not p:
        mean = p90 = window if lookahead else 0.0
    return Readiness(window if lookahead else 0.0, p if lookahead else 0.0, mean, p90)


def reservation(s: Snapshot, path: Path, tx, lookahead=True):
    """Expected hold until first failure, completed delivery or visibility cutoff."""
    if not path:
        return 0.0
    nonnegative(tx)
    end = min([s.horizon] + [s.links[e].life for e in path if lookahead])
    failures = []
    for e in path:
        link = s.links[e]
        if link.descriptor and link.status != "ACTIVE":
            law = residual(link.descriptor, link.age)
            if law.deadline < end:
                failures.append((law.deadline, law.failure))
    # Subtract the time saved by disjoint outcomes from the full window.
    hold = end
    alive = 1.0
    for t, p in sorted(failures):
        hold -= alive * p * (end - t)
        alive *= 1 - p
    if end > tx:
        p, mean, _ = _acquisition(s, path, end - tx)
        hold -= p * (end - tx - mean)
    return min(end, max(0.0, hold))
