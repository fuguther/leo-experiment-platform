"""Value-only single-hop forwarding extensions for the Pigou study.

The simulator constructs these views from local measurements, the accepted
one-hop cache, immutable packet fields and the nominal ephemeris. Policies
never receive live link, endpoint, packet, geometry or cache objects.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import zlib

import numpy as np

DIRS = ("N", "S", "E", "W")
STAGE_S = 0.020
FLOWLET_S = 0.010
STALE_AGE_BAND_S = 0.050


@dataclass(frozen=True, slots=True)
class EdgeReport:
    peer: int
    queue: float
    work: float
    rate: float
    propagation: float
    remaining_hops: int | None = None


@dataclass(frozen=True, slots=True)
class PortObservation:
    """One advertisement that actually arrived at the acting satellite.

    ``generated_at`` and ``received_at`` are retained verbatim so the actor can
    select a bounded-age shadow sample and report the real AoI at use time. The
    configured advertisement interval is never substituted for either stamp.
    """

    sample_id: str
    generated_at: float
    received_at: float
    expires_at: float
    reports: tuple[EdgeReport | None, ...] = (None,) * 4
    sector_queue_packets: tuple[float, ...] = (0.0,) * 8
    sector_queue_known: bool = False


@dataclass(frozen=True, slots=True)
class Port:
    peer: int | None
    up: bool = False
    queue: float = 0.0
    rate: float = 0.0
    propagation: float = 0.0
    generated_at: float | None = None
    received_at: float | None = None
    expires_at: float | None = None
    reports: tuple[EdgeReport | None, ...] = (None,) * 4
    hops: int | None = None
    progress_km: float = 0.0
    last_hop: bool = False
    generation: int = 0
    sector_queue_packets: tuple[float, ...] = (0.0,) * 8
    sector_queue_known: bool = False
    peer_dst_sector: int | None = None
    oracle_queue_packets: float | None = None
    loop_margin: float = 0.0
    observations: tuple[PortObservation, ...] = ()
    # Optional queue-only history.  When set, PRIMAL reads queue/work and the
    # actual age metadata from this arrived sample while retaining every other
    # current-contract field on the port.
    queue_observation: PortObservation | None = None
    # True only when arrived-history mode found no in-band sample and the
    # configured policy explicitly represents that fact as missing.  It must
    # never trigger a fallback to current queue state.
    queue_observation_missing: bool = False
    # Control-plane neighbourhood summaries computed from *arrived* cache
    # entries only.  The configured horizon selects which origins the policy
    # may read; the advertisement rate itself is unchanged.
    horizon_pressure: float = 0.0
    horizon_work: float = 0.0
    horizon_origins: int = 0


@dataclass(frozen=True, slots=True)
class LocalForwardView:
    sat: int
    now: float
    pid: int
    src: str
    dst: str
    emitted_at: float
    bits: int
    hops_taken: int
    dst_features: tuple[float, float, float]
    egress_count: int
    ports: tuple[Port, ...]
    legal: tuple[str, ...]
    shortest: tuple[str, ...]
    # Used as first choice and fallback in the static and data-collection arms.
    base_order: tuple[str, ...]
    local_pressure: float = 0.0
    own_sector_queue_packets: tuple[float, ...] = (0.0,) * 8
    oracle_own_dest_packets: float | None = None
    dst_sector: int = 0
    queue_capacity_packets: float = 1.0


def distance_to_cell_km(geometry, sat, lat, lon, at):
    slat, slon, _ = geometry.subpoint(sat, at)
    dlat = math.radians(lat - slat)
    dlon = math.radians(lon - slon)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(slat)) * math.cos(math.radians(lat))
         * math.sin(dlon / 2) ** 2)
    return 12742.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _mean(values):
    values = tuple(values)
    return sum(values) / len(values) if values else 0.0


def _not_empty(port):
    return tuple(edge for edge in port.reports if edge is not None)


def _relative_hop(view):
    best = min((p.hops for p in view.ports if p.hops is not None), default=0)
    return [max(0, p.hops - best) if p.hops is not None else 0 for p in view.ports]


def primal_observation(view):
    own = []
    advertised = []
    for port in view.ports:
        own.extend((port.queue, port.rate, port.propagation, float(port.up)))
        if port.queue_observation_missing:
            records = ()
            age = 0.2
            received = False
        else:
            sample = port.queue_observation
            records = _not_empty(port if sample is None else sample)
            generated_at = (port.generated_at if sample is None
                            else sample.generated_at)
            received = (port.received_at is not None if sample is None
                        else True)
            age = 0.0 if generated_at is None else view.now - generated_at
        advertised.extend((_mean(edge.queue for edge in records),
                           _mean(edge.work for edge in records),
                           min(1.0, age / 0.2), float(received)))
    packet = [min(4.0, view.bits / 250_000), min(2.0, view.hops_taken / 16),
              min(2.0, (view.now - view.emitted_at) / 0.3)]
    packet.extend(min(2.0, p.hops / 16) if p.hops is not None else 2.0
                  for p in view.ports)
    packet.extend(float(np.clip(p.progress_km / 6000.0, -1, 1)) for p in view.ports)
    packet.extend(float(p.last_hop) for p in view.ports)
    packet.extend(view.dst_features)
    return np.asarray(own + advertised + packet, dtype=np.float32)


def validate_adapter(options):
    allowed = {"kind", "threshold", "beta_ext", "temperature", "argmax", "shield",
               "checkpoint_path", "checkpoint_sha256", "capture", "telemetry_sat",
               "exploration", "seed", "hop_guard", "hop_penalty", "queue_weight",
               "backpressure_gamma", "beta_ricci", "loop_weight", "rconf_weight",
               "z_u_weight", "ewma_alpha", "deadband", "hysteresis_s",
               "trunk_threshold", "burst_scope", "score_mode",
               "observation_age_ms", "observation_age_tolerance_ms",
               "age_source", "age_fallback", "detour_budget_hops", "selection",
               "smoothing_alpha", "backpressure_weight", "work_weight",
               "propagation_weight", "state_horizon_hops",
               "neighbor_pressure_weight", "hysteresis_improvement",
               "hysteresis_min_gap_s", "brace_kappa", "brace_floor",
               "brace_slow_period_s", "brace_a1", "brace_a2",
               "brace_chi1", "brace_chi2"}
    if set(options) - allowed:
        raise ValueError("unknown adapter options")
    kind = options.get("kind")
    supported = {
        "static_guard", "pigou_metadrl", "explore", "dyn_queue_advertised",
        "sector8_shadow", "oracle_dest_backpressure", "ricci_flow", "static_floop",
        "analytical_3feat", "ewma_queue", "deadband_queue",
        "hysteresis_queue", "oracle_zero_aoi", "trunk_reservation",
        "stale_same_info",
    }
    if kind not in supported:
        raise ValueError("unsupported adapter kind")
    for name, default, lo, hi in (
            ("threshold", 0.50, 0.0, 1.0), ("beta_ext", 0.50, 0.0, 2.0),
            ("temperature", 0.08, 0.001, 2.0), ("exploration", 0.33, 0.0, 1.0),
            ("hop_penalty", 0.0, 0.0, 8.0), ("queue_weight", 1.0, 0.0, 100.0),
            ("backpressure_gamma", 1.0, 0.0, 8.0),
            ("beta_ricci", 1.0, 0.0, 8.0), ("loop_weight", 1.0, 0.0, 100.0),
            ("rconf_weight", 1.0, 0.0, 100.0), ("z_u_weight", 1.0, 0.0, 100.0),
            ("ewma_alpha", 0.3, 0.001, 1.0), ("deadband", 0.10, 0.0, 1.0),
            ("hysteresis_s", 0.10, 0.0, 10.0), ("trunk_threshold", 0.50, 0.0, 1.0),
            ("observation_age_tolerance_ms", 25.0, 0.0, 500.0),
            ("smoothing_alpha", 1.0, 0.0, 1.0),
            ("backpressure_weight", 1.0, 0.0, 100.0),
            ("work_weight", 0.0, 0.0, 100.0),
            ("propagation_weight", 0.0, 0.0, 100.0),
            ("neighbor_pressure_weight", 1.0, 0.0, 100.0),
            ("hysteresis_improvement", 0.15, 0.0, 10.0),
            ("hysteresis_min_gap_s", 0.0, 0.0, 10.0),
            ("brace_kappa", 128.0, 0.0, 512.0),
            ("brace_floor", 1e-8, 0.0, 1.0),
            ("brace_slow_period_s", 0.5, 0.01, 10.0),
            ("brace_a1", 5e-4, 0.0, 1.0),
            ("brace_a2", 0.01, 0.0, 1.0),
            ("brace_chi1", 0.2, 0.0, 1.0),
            ("brace_chi2", 0.3, 0.0, 1.0)):
        value = options.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise ValueError(f"{name} must be a number in [{lo}, {hi}]")
    for name in ("argmax", "shield", "capture"):
        if name in options and not isinstance(options[name], bool):
            raise ValueError(f"{name} must be boolean")
    horizon = options.get("state_horizon_hops")
    if horizon is not None and (type(horizon) is not int or horizon not in (0, 1, 2)):
        raise ValueError("state_horizon_hops must be one of 0, 1, 2")
    for name in ("telemetry_sat", "seed", "hop_guard"):
        if name in options and (type(options[name]) is not int or options[name] < 0):
            raise ValueError(f"{name} must be a non-negative integer")
    if "burst_scope" in options and options["burst_scope"] not in ("steady", "burst", "all"):
        raise ValueError("burst_scope must be steady, burst, or all")
    if kind == "stale_same_info":
        age = options.get("observation_age_ms", 0.0)
        if age not in (0.0, 50.0, 100.0):
            raise ValueError("observation_age_ms must be one of 0, 50, or 100")
        if options.get("score_mode", "dyn_queue_advertised") not in (
                "dyn_queue_advertised", "zero_aoi", "analytical_3feat",
                "horizon"):
            raise ValueError("unsupported stale-same-info score_mode")
        if options.get("age_source", "shadow_history") not in (
                "shadow_history", "ideal_current"):
            raise ValueError("age_source must be shadow_history or ideal_current")
        if options.get("age_fallback", "real_async") not in (
                "real_async", "privileged_zero"):
            raise ValueError("age_fallback must be real_async or privileged_zero")
        if options.get("selection", "greedy") not in (
                "greedy", "bounded_softmax", "bounded_random",
                "random_two_choice", "brace", "stateless_llb"):
            raise ValueError("unsupported stale-same-info selection")
        budget = options.get("detour_budget_hops", 0)
        if type(budget) is not int or not 0 <= budget <= 8:
            raise ValueError("detour_budget_hops must be an integer in [0, 8]")
        if options.get("score_mode") == "zero_aoi" and (
                age != 0.0 or options.get("age_source") != "ideal_current"):
            raise ValueError(
                "score_mode=zero_aoi requires observation_age_ms=0 and "
                "age_source=ideal_current")
    path, digest = options.get("checkpoint_path"), options.get("checkpoint_sha256")
    if kind == "pigou_metadrl":
        if not isinstance(path, str) or not path or not isinstance(digest, str) \
                or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("pigou_metadrl requires a checkpoint path and lowercase SHA-256")
    elif path is not None or digest is not None:
        raise ValueError("only pigou_metadrl loads weights")


@dataclass
class _SatelliteState:
    frames: deque = field(default_factory=lambda: deque(maxlen=8))
    timestamps: deque = field(default_factory=lambda: deque(maxlen=8))
    last_refresh: float = -math.inf
    peers: tuple = ()
    signatures: tuple = ()
    spill: np.ndarray = field(default_factory=lambda: np.zeros(4))
    total: np.ndarray = field(default_factory=lambda: np.zeros(4))
    residual: np.ndarray = field(default_factory=lambda: np.full(4, 0.05))
    previous_report: dict = field(default_factory=dict)
    phi: float = 0.0
    shield_state: float = 0.0
    encoded: np.ndarray | None = None
    snap_id: int | None = None
    flowlets: dict = field(default_factory=dict)
    bucket: int | None = None


def _bypasses(view, index):
    port = view.ports[index]
    direct = {p.peer for p in view.ports if p.up and p.peer is not None}
    reported = {edge.peer for j, p in enumerate(view.ports)
                if j != index and p.peer in direct for edge in _not_empty(p)}
    flags = tuple(edge is not None and edge.peer != view.sat
                  and (edge.peer in direct or edge.peer in reported)
                  for edge in port.reports)
    # Bypass directions are u -> w -> z -> v and u -> w -> v.
    # The last edge z -> v may be unseen in a one-hop control domain. A
    # topological closure with only v -> z is useful as a cycle feature,
    # but is not credited as an observed available directed bypass.
    strength = 0.0
    for j, alt in enumerate(view.ports):
        if j == index or not alt.up:
            continue
        for edge in _not_empty(alt):
            if edge.rate > 0 and edge.peer == port.peer:
                strength += 1.5 * math.sqrt((1 - alt.queue) * (1 - edge.queue))
        for z in sorted(direct - {port.peer, alt.peer}):
            incoming = next((e for e in _not_empty(alt) if e.peer == z and e.rate > 0), None)
            z_port = next(p for p in view.ports if p.peer == z and p.up)
            outgoing = next((e for e in _not_empty(z_port) if e.peer == port.peer and e.rate > 0), None)
            if incoming is not None and outgoing is not None:
                strength += ((1 - alt.queue) * (1 - incoming.queue) * (1 - outgoing.queue)) ** (1 / 3)
    return flags, max(0.0, 2.0 - strength) / 2.0


DIAGNOSTIC_KINDS = frozenset({
    "dyn_queue_advertised", "sector8_shadow", "oracle_dest_backpressure", "ricci_flow",
    "static_floop", "analytical_3feat", "ewma_queue", "deadband_queue",
    "hysteresis_queue", "oracle_zero_aoi", "trunk_reservation",
})


def _port(view, direction):
    return view.ports[DIRS.index(direction)]


def _peer_pressure(port):
    """Advertised pressure on the peer's best downstream egress.

    The value is normalized queue occupancy. Unknown state is returned as 1.0
    (the capacity-normalized upper bound), never silently as an empty queue.
    """
    return _records_pressure(port.reports)


def _records_pressure(records):
    """Capacity-normalized pressure from one advertisement's edge records."""
    records = tuple(edge for edge in records if edge is not None)
    if not records:
        return 1.0
    observed_hops = [e.remaining_hops for e in records
                     if e.remaining_hops is not None]
    if observed_hops:
        best = min(observed_hops)
        records = tuple(e for e in records
                        if e.remaining_hops is None or e.remaining_hops == best)
    return _mean(e.queue for e in records)


def _records_mean(records, name, default=0.0):
    values = [float(getattr(edge, name)) for edge in records if edge is not None]
    return _mean(values) if values else float(default)


def _shadow_sample(port, *, now, target_age_s, tolerance_s,
                   band_s: float = STALE_AGE_BAND_S):
    """Choose a still-valid received sample without inventing age.

    With the recommended 50 ms announcement schedule, positive targets use a
    50 ms half-open age floor: 50 targets select 50-100 ms and 100 targets
    select 100-150 ms. The oldest eligible boundary is included. If that floor
    is unavailable, the configured explicit fallback is used rather than
    silently accepting a younger sample. Target zero remains a point target
    with an absolute tolerance.
    """
    valid = [
        sample for sample in port.observations
        if sample.received_at <= now <= sample.expires_at
    ]
    if not valid:
        return None, None
    closest = min(
        valid,
        key=lambda sample: (abs((now - sample.generated_at) - target_age_s),
                            -sample.generated_at, sample.sample_id),
    )
    if target_age_s <= 0.0:
        if abs(now - closest.generated_at) <= tolerance_s:
            return closest, closest
        return None, closest

    band_s = float(band_s)
    if not math.isfinite(band_s) or band_s <= 0.0:
        raise ValueError("history age band must be finite and > 0")
    upper_ms = (target_age_s + band_s) * 1000.0
    band = [
        sample for sample in valid
        if (target_age_s - 1e-12 <= now - sample.generated_at
            <= band_s + target_age_s + 1e-12)
    ]
    if band:
        # Prefer the age floor, then the newest generated sample is the smaller
        # actual age.
        chosen = min(band, key=lambda sample: (now - sample.generated_at,
                                               sample.sample_id))
        actual_ms = (now - chosen.generated_at) * 1000.0
        if actual_ms <= upper_ms:
            return chosen, chosen
    return None, closest


def _local_graph(view):
    """Weighted undirected two-hop graph built only from the local view."""
    nodes = [view.sat]
    for port in view.ports:
        if port.up and port.peer is not None and port.peer not in nodes:
            nodes.append(port.peer)
    for port in view.ports:
        for edge in _not_empty(port):
            if edge.peer not in nodes:
                nodes.append(edge.peer)
    index = {node: i for i, node in enumerate(nodes)}
    edges = {}

    def add(a, b, weight):
        if a == b or a not in index or b not in index:
            return
        u, v = sorted((index[a], index[b]))
        w = max(1e-6, float(weight))
        edges[(u, v)] = min(w, edges.get((u, v), math.inf))

    for port in view.ports:
        if port.up and port.peer is not None:
            add(view.sat, port.peer, port.propagation + port.queue)
    for port in view.ports:
        for edge in _not_empty(port):
            add(port.peer, edge.peer, edge.propagation + edge.queue)
    return nodes, edges


def _effective_resistance(nodes, edges, source, target, excluded=None):
    """Graph effective resistance; math.inf when the endpoints disconnect."""
    if source == target:
        return 0.0
    n = len(nodes)
    lap = [[0.0] * n for _ in range(n)]
    for (u, v), weight in edges.items():
        if excluded is not None and (u, v) == excluded:
            continue
        conductance = 1.0 / max(1e-9, weight)
        lap[u][u] += conductance
        lap[v][v] += conductance
        lap[u][v] -= conductance
        lap[v][u] -= conductance
    keep = [i for i in range(n) if i != target]
    reduced = np.asarray([[lap[i][j] for j in keep] for i in keep],
                         dtype=np.float64)
    source_pos = keep.index(source)
    rhs = np.zeros(len(keep), dtype=np.float64)
    rhs[source_pos] = 1.0
    try:
        voltage = np.linalg.solve(reduced, rhs)
    except np.linalg.LinAlgError:
        voltage = np.linalg.pinv(reduced).dot(rhs)
    return float(voltage[source_pos])


def _local_curvature(view, direction):
    """Negative-curvature proxy for a first-hop edge.

    The proxy compares the edge's local weight with the effective resistance
    of the same two-hop graph after deleting that edge. A bridge-like edge
    approaches -1; a richly bypassed edge approaches 0. This is deliberately
    named a local effective-resistance proxy, not an exact sphere Ricci tensor.
    """
    port = _port(view, direction)
    if port.peer is None or not port.up:
        return -1.0
    nodes, edges = _local_graph(view)
    index = {node: i for i, node in enumerate(nodes)}
    u, v = sorted((index[view.sat], index[port.peer]))
    weight = edges.get((u, v))
    if weight is None:
        return -1.0
    without = _effective_resistance(nodes, edges, u, v, excluded=(u, v))
    if not math.isfinite(without):
        return -1.0
    return float((weight - without) / max(weight, without, 1e-9))


def _loop_margin(view, direction):
    """Static 3-/4-hop redundancy proxy for the first-hop edge."""
    if direction not in view.shortest:
        return 0.0
    port = _port(view, direction)
    if port.peer is None:
        return 0.0
    direct = {p.peer for p in view.ports if p.up and p.peer is not None}
    reports = {e.peer for p in view.ports for e in _not_empty(p)
               if p.peer in direct}
    if view.sat in reports or any(p.peer == view.sat for p in view.ports
                                 if p.peer is not None):
        return 1.0
    three_hop = any(e.peer in direct for p in view.ports
                    if p.up and p.peer not in (None, view.sat)
                    for e in _not_empty(p)
                    if e.peer not in (None, view.sat, p.peer))
    return 0.5 if three_hop else 0.0


def _softmax(values, temperature):
    logits = (values - np.max(values)) / temperature
    probs = np.exp(logits)
    return probs / probs.sum()


class LocalForwardAdapter:
    def __init__(self, cfg, seed, model=None):
        self.cfg = cfg
        self.kind = cfg["kind"]
        self.model = model
        self.rng = np.random.default_rng(np.random.SeedSequence([cfg.get("seed", seed), 20261128]))
        self.sats = {}
        self.snapshots = []
        self.decisions = []
        self.traces = []
        self.calls = 0
        self.excess_hops = {}
        self.queue_ewma = {}
        self.queue_ewma_generated_at = {}
        self.flow_action = {}
        self.flow_switched_at = {}
        self.detours = 0
        self.misroutes = 0
        self.switches = 0
        self.diagnostic_calls = 0
        self.packet_budget = {}
        self.stale_age_source_counts = {}
        self.stale_age_fallback_counts = {}
        self.stale_zero_aoi_uses = 0
        self.stale_budget_violations = 0
        self.stale_age_histogram = {
            "chosen_5ms": {}, "candidate_5ms": {},
        }
        self.stale_no_age_counts = {"chosen": 0, "candidate": 0}
        self.stale_20ms_buckets = {}
        # Slow-layer split table and per-flow hysteresis state.  Keys are
        # semantic (satellite, destination, direction), never live objects.
        self.slow_weights = {}
        self.slow_updated_at = {}
        self.last_action_by_flow = {}
        self.last_switch_at = {}

    def _sat(self, sat):
        if sat not in self.sats:
            self.sats[sat] = _SatelliteState()
        return self.sats[sat]

    def arrive(self, sat, inbound, bits, is_spill):
        if inbound in DIRS:
            state = self._sat(sat)
            index = DIRS.index(inbound)
            state.total[index] += bits
            if is_spill:
                state.spill[index] += bits

    def _refresh(self, view, state, spatial):
        peers = tuple((p.peer, p.generation, bool(p.up))
                      if p.received_at is not None else (p.peer, p.generation, None) for p in view.ports)
        signatures = tuple(p.generated_at for p in view.ports)
        due = view.now - state.last_refresh >= STAGE_S
        newer = signatures != state.signatures and view.now - state.last_refresh >= 0.002
        if not (due or newer or peers != state.peers):
            return
        for i, peer in enumerate(peers):
            if state.peers and peer != state.peers[i]:
                for frame in state.frames:
                    frame[i, 2:5] = 0.0
                    frame[i, 7] = 0.05
                state.previous_report.pop(i, None)
                state.residual[i] = 0.05
        state.phi = float(state.spill.sum() / max(1e-6, state.total.sum()))
        qmean = _mean(p.queue for p in view.ports if p.up)
        state.shield_state = min(3.0, max(
            0.0, state.shield_state + 0.15 * state.phi * (qmean > 0.65)
            - 0.30 * state.shield_state * (qmean <= 0.25)))
        current = np.zeros((4, 8), dtype=np.float32)
        x_graph = np.zeros((4, 4, 8), dtype=np.float32)
        for i, (port, (cycles, _)) in enumerate(zip(view.ports, spatial)):
            records = _not_empty(port)
            qn = _mean(edge.queue for edge in records)
            if port.generated_at is not None:
                prior = state.previous_report.get(i)
                if prior is None or port.generated_at > prior[0]:
                    if prior is not None:
                        prediction = prior[1] * math.exp(-(port.generated_at - prior[0]) / 0.10)
                        e = abs(qn - prediction)
                        state.residual[i] = np.clip(state.residual[i] + 0.05 * (
                            float(e > state.residual[i]) - 0.10), 0.0, 1.0)
                    state.previous_report[i] = (port.generated_at, qn)
            age = 0.0 if port.generated_at is None else min(1.0, (view.now - port.generated_at) / 0.20)
            current[i] = [port.up, port.queue, qn, _mean(e.work for e in records),
                          age, port.rate, state.spill[i] / max(1e-6, state.total[i]),
                          state.residual[i]]
            for j, edge in enumerate(port.reports):
                if edge is not None and edge.rate > 0:
                    x_graph[i, j] = [1, edge.queue, edge.work, edge.rate,
                                     edge.propagation, age, edge.peer == view.sat, cycles[j]]
        state.frames.append(current.copy())
        state.timestamps.append(view.now)
        history = np.zeros((4, 8, 9), dtype=np.float32)
        first = 8 - len(state.frames)
        prior_time = state.timestamps[0]
        for i, (frame, timestamp) in enumerate(zip(state.frames, state.timestamps), first):
            history[:, i, :8] = frame
            history[:, i, 8] = math.log1p((timestamp - prior_time) / STAGE_S)
            prior_time = timestamp
        if self.model is not None:
            state.encoded = self.model.encode(x_graph, current, history)
        if self.cfg.get("capture"):
            state.snap_id = len(self.snapshots)
            # The trainer uses peers and graph ids only to join offline truth.
            self.snapshots.append((view.now, view.sat, tuple(p.peer if p.up else None for p in view.ports),
                                   x_graph, current, history))
        state.spill.fill(0)
        state.total.fill(0)
        state.last_refresh = view.now
        state.signatures = signatures
        state.peers = peers

    def _stale_observation(self, view, direction):
        port = _port(view, direction)
        target_age_s = float(self.cfg.get("observation_age_ms", 0.0)) / 1000.0
        tolerance_s = float(
            self.cfg.get("observation_age_tolerance_ms", 5.0)) / 1000.0
        source = str(self.cfg.get("age_source", "shadow_history"))
        fallback = str(self.cfg.get("age_fallback", "real_async"))
        if source == "ideal_current":
            return {
                "sample_id": None,
                "source": "ideal_current",
                "fallback_reason": None,
                "generated_at": float(view.now),
                "received_at": float(view.now),
                "actual_age_s": 0.0,
                "reports": port.reports,
                "sector_queue_packets": port.sector_queue_packets,
                "sector_queue_known": port.sector_queue_known,
            }

        selected, closest = _shadow_sample(
            port, now=view.now, target_age_s=target_age_s,
            tolerance_s=tolerance_s)
        if selected is not None:
            return {
                "sample_id": selected.sample_id,
                "source": "shadow_history",
                "fallback_reason": None,
                "generated_at": float(selected.generated_at),
                "received_at": float(selected.received_at),
                "actual_age_s": float(view.now - selected.generated_at),
                "reports": selected.reports,
                "sector_queue_packets": selected.sector_queue_packets,
                "sector_queue_known": selected.sector_queue_known,
            }

        reason = ("target_age_not_available"
                  if closest is not None else "no_valid_shadow_sample")
        if fallback == "privileged_zero":
            return {
                "sample_id": None,
                "source": "privileged_zero",
                "fallback_reason": reason,
                "generated_at": float(view.now),
                "received_at": float(view.now),
                "actual_age_s": 0.0,
                "reports": port.reports,
                "sector_queue_packets": port.sector_queue_packets,
                "sector_queue_known": port.sector_queue_known,
            }
        actual_age = (None if port.generated_at is None
                      else float(view.now - port.generated_at))
        return {
            "sample_id": None,
            "source": "real_async",
            "fallback_reason": reason,
            "generated_at": port.generated_at,
            "received_at": port.received_at,
            "actual_age_s": actual_age,
            "reports": port.reports,
            "sector_queue_packets": port.sector_queue_packets,
            "sector_queue_known": port.sector_queue_known,
        }

    def _ewma_signal(self, key, value, at, alpha):
        """Update one per-resource EWMA without re-counting the same stamp."""
        prior = self.queue_ewma.get(key)
        prior_stamp = self.queue_ewma_generated_at.get(key)
        if prior_stamp == at:
            return float(prior if prior is not None else value)
        value = float(value)
        smoothed = value if prior is None else alpha * value + (1.0 - alpha) * prior
        self.queue_ewma[key] = smoothed
        self.queue_ewma_generated_at[key] = at
        return smoothed

    def _brace_weights(self, view, features, eligible, detour_cost):
        """Paper-style slow split, recomputed on a fixed period only."""
        table_key = (int(view.sat), str(view.dst))
        period = float(self.cfg.get("brace_slow_period_s", 0.5))
        last = self.slow_updated_at.get(table_key)
        if last is not None and view.now - last < period:
            cached = self.slow_weights[table_key]
            current = set(eligible)
            if set(cached) == current:
                return cached
            epsilon = float(self.cfg.get("brace_floor", 1e-8))
            projected = {d: float(cached.get(d, epsilon)) for d in eligible}
            total = sum(projected.values())
            if not math.isfinite(total) or total <= 0.0:
                projected = {d: 1.0 / len(eligible) for d in eligible}
            else:
                projected = {d: value / total for d, value in projected.items()}
            self.slow_weights[table_key] = projected
            return projected

        shortest = [d for d in eligible if d in view.shortest]
        if not shortest:
            shortest = [d for d in eligible
                        if detour_cost[d] == min(detour_cost[x] for x in eligible)]
        raw = {d: 0.0 for d in eligible}
        share = 1.0 / len(shortest)
        for d in shortest:
            raw[d] = share

        a1 = float(self.cfg.get("brace_a1", 5e-4))
        a2 = float(self.cfg.get("brace_a2", 0.01))
        idle = [d for d in eligible if features[d]["neighbor_pressure"] < a1]
        if idle and shortest:
            diverted = 0.0
            for d in shortest:
                u = features[d]["neighbor_pressure"]
                fraction = (0.0 if u < a1 else
                            float(self.cfg.get("brace_chi1", 0.2)) if u < a2 else
                            float(self.cfg.get("brace_chi2", 0.3)))
                if fraction:
                    moved = raw[d] * fraction
                    raw[d] -= moved
                    diverted += moved
            if diverted > 0.0:
                weights = [math.exp(-float(detour_cost[d])) for d in idle]
                total = sum(weights)
                for d, weight in zip(idle, weights):
                    raw[d] += diverted * weight / max(total, 1e-15)

        epsilon = float(self.cfg.get("brace_floor", 1e-8))
        floored = {d: raw[d] + epsilon for d in eligible}
        total = sum(floored.values())
        result = {d: floored[d] / total for d in eligible}
        self.slow_weights[table_key] = result
        self.slow_updated_at[table_key] = view.now
        return result

    def _stale_same_info_choose(self, view, decision_id):
        legal = tuple(view.legal)
        hops = _relative_hop(view)
        by_dir = {d: i for i, d in enumerate(DIRS)}
        legal_base_hops = min(hops[by_dir[d]] for d in legal)
        budget = int(self.cfg.get("detour_budget_hops", 0))
        spent_before = int(self.packet_budget.get(view.pid, {}).get("spent_hops", 0))
        remaining_budget = max(0, budget - spent_before)
        qw = float(self.cfg.get("queue_weight", 1.0))
        hp = float(self.cfg.get("hop_penalty", 0.0))
        bw = float(self.cfg.get("neighbor_pressure_weight",
                                self.cfg.get("backpressure_weight", 1.0)))
        ww = float(self.cfg.get("work_weight", 0.0))
        pw = float(self.cfg.get("propagation_weight", 0.0))
        requested_score_mode = str(
            self.cfg.get("score_mode", "dyn_queue_advertised"))
        # zero_aoi is retained as a configuration alias. It now uses exactly the
        # same EdgeReport pressure and scoring formula as every stale arm. The
        # privilege, when any, comes only from kernel-built ideal-current peer
        # reports and is labelled by observation.source.
        score_mode = ("dyn_queue_advertised"
                      if requested_score_mode == "zero_aoi"
                      else requested_score_mode)
        if score_mode not in ("dyn_queue_advertised", "analytical_3feat",
                              "horizon"):
            raise ValueError("unknown stale-same-info score mode")
        scores = {}
        features = {}
        detour_cost = {}
        for direction in legal:
            port = _port(view, direction)
            h = int(hops[by_dir[direction]])
            added_hops = max(0, h - legal_base_hops)
            observation = self._stale_observation(view, direction)
            actual_age = observation["actual_age_s"]
            if actual_age is None:
                self.stale_no_age_counts["candidate"] += 1
            else:
                age_bin_ms = int(math.floor(float(actual_age) * 1000.0 / 5.0) * 5)
                key = str(age_bin_ms)
                histogram = self.stale_age_histogram["candidate_5ms"]
                histogram[key] = histogram.get(key, 0) + 1
            records = tuple(edge for edge in observation["reports"] if edge is not None)
            direct_pressure = _records_pressure(records)
            direct_work = _records_mean(records, "work", 0.0)
            direct_propagation = _records_mean(records, "propagation", 0.0)
            horizon = int(self.cfg.get("state_horizon_hops", 2))
            if score_mode == "horizon":
                if horizon == 0:
                    peer_q = 0.0
                    remote_work = 0.0
                elif port.horizon_origins > 0:
                    peer_q = float(port.horizon_pressure)
                    remote_work = float(port.horizon_work)
                else:
                    peer_q = 1.0
                    remote_work = 0.0
            else:
                peer_q = direct_pressure
                remote_work = direct_work
            remote_propagation = direct_propagation
            local_q = float(port.queue)

            smoothing = float(self.cfg.get("smoothing_alpha", 1.0))
            if smoothing < 1.0:
                key = (int(view.sat), port.peer)
                stamp = observation["generated_at"]
                prior = self.queue_ewma.get(key)
                prior_stamp = self.queue_ewma_generated_at.get(key)
                if stamp is not None and stamp != prior_stamp:
                    peer_q = (peer_q if prior is None else
                              smoothing * peer_q + (1.0 - smoothing) * prior)
                    self.queue_ewma[key] = peer_q
                    self.queue_ewma_generated_at[key] = stamp
                elif prior is not None:
                    peer_q = prior

            # The analytical arm uses only the selected port/sample. Calling
            # _loop_margin(view, ...) here would read current reports from other
            # ports and silently mix a fresh information source into an aged
            # counterfactual sample.
            loop = (float(port.loop_margin)
                    if score_mode == "analytical_3feat" else 0.0)
            congestion_price = qw * local_q + bw * peer_q + ww * remote_work
            score = -(congestion_price + pw * remote_propagation + hp * h)
            if score_mode == "analytical_3feat":
                score += float(self.cfg.get("loop_weight", 1.0)) * loop
                score -= float(self.cfg.get("rconf_weight", 1.0)) * view.local_pressure
            scores[direction] = float(score)
            detour_cost[direction] = int(added_hops)
            features[direction] = {
                "hops": h,
                "added_hops": int(added_hops),
                "local_queue_fraction": local_q,
                "peer_queue_fraction": float(peer_q),
                "neighbor_pressure": float(peer_q),
                "horizon_origins": int(port.horizon_origins),
                "remote_work_fraction": float(remote_work),
                "remote_propagation_norm": float(remote_propagation),
                "congestion_price": float(congestion_price),
                "loop_margin": float(loop),
                "observation": observation,
            }

        eligible = [d for d in legal
                    if detour_cost[d] <= remaining_budget]
        if not eligible:
            raise ValueError("stale-same-info actor found no action inside detour budget")
        selection = str(self.cfg.get("selection", "greedy"))
        if selection == "greedy":
            action = max(eligible, key=lambda d: (scores[d], -legal.index(d)))
            probability = {d: float(d == action) for d in legal}
        elif selection == "bounded_random":
            probability = {d: (1.0 / len(eligible) if d in eligible else 0.0)
                           for d in legal}
            pick = int(self.rng.choice(len(eligible)))
            action = eligible[pick]
        elif selection == "bounded_softmax":
            values = np.asarray([scores[d] for d in eligible], dtype=np.float64)
            probs = _softmax(values, float(self.cfg.get("temperature", 0.08)))
            explore = float(self.cfg.get("exploration", 0.0))
            if explore:
                probs = (1.0 - explore) * probs + explore / len(eligible)
            probability = {d: 0.0 for d in legal}
            for direction, p in zip(eligible, probs):
                probability[direction] = float(p)
            action = eligible[int(self.rng.choice(len(eligible), p=probs))]
        elif selection == "random_two_choice":
            alpha = float(self.cfg.get("ewma_alpha", 0.3))
            costs = {}
            for d in eligible:
                key = ("r2c", int(view.sat), int(_port(view, d).peer))
                observed = (float(features[d]["local_queue_fraction"])
                            + float(features[d]["neighbor_pressure"]))
                smoothed = self._ewma_signal(key, observed, float(view.now), alpha)
                costs[d] = (smoothed
                            + hp * float(detour_cost[d])
                            + pw * float(features[d]["remote_propagation_norm"]))
                features[d]["ewma_cost"] = float(costs[d])
            flow_key = (int(view.sat), str(view.dst))
            previous = self.last_action_by_flow.get(flow_key)
            if len(eligible) == 1:
                action = eligible[0]
            else:
                picks = [eligible[int(i)] for i in
                         self.rng.choice(len(eligible), size=2, replace=False)]
                challenger = min(picks, key=lambda d: (costs[d], -eligible.index(d)))
                if previous in eligible:
                    min_gap = float(self.cfg.get("hysteresis_min_gap_s", 0.0))
                    switched = self.last_switch_at.get(flow_key, -math.inf)
                    threshold = float(self.cfg.get("hysteresis_improvement", 0.15))
                    incumbent = float(costs[previous])
                    improvement = ((incumbent - costs[challenger])
                                   / max(1e-15, abs(incumbent)))
                    if view.now - switched < min_gap or improvement < threshold:
                        action = previous
                    else:
                        action = challenger
                else:
                    action = challenger
            if previous != action:
                self.last_switch_at[flow_key] = float(view.now)
                self.switches += 1
            self.last_action_by_flow[flow_key] = action
            probability = {d: float(d == action) for d in legal}
        elif selection == "brace":
            weights = self._brace_weights(view, features, eligible, detour_cost)
            kappa = float(self.cfg.get("brace_kappa", 128.0))
            values = np.asarray([
                weights[d] * math.exp(-kappa * float(features[d]["local_queue_fraction"]))
                for d in eligible], dtype=np.float64)
            total = float(values.sum())
            if not math.isfinite(total) or total <= 0.0:
                values = np.full(len(eligible), 1.0 / len(eligible), dtype=np.float64)
            else:
                values /= total
            probability = {d: 0.0 for d in legal}
            for direction, p in zip(eligible, values):
                probability[direction] = float(p)
            action = eligible[int(self.rng.choice(len(eligible), p=values))]
            for direction in eligible:
                features[direction]["brace_base_weight"] = float(weights[direction])
        elif selection == "stateless_llb":
            # Stateless local load balancing: every packet is independently
            # assigned over the currently admissible legal ports, with no
            # history, EWMA, slow table or per-flow state.
            probability = {d: (1.0 / len(eligible) if d in eligible else 0.0)
                           for d in legal}
            action = eligible[int(self.rng.choice(len(eligible)))]
        else:
            raise ValueError("unknown stale-same-info selection")

        spent_by_action = detour_cost[action]
        spent_after = spent_before + spent_by_action
        if spent_after > budget:
            self.stale_budget_violations += 1
            raise ValueError("stale-same-info actor exceeded detour budget")
        record = self.packet_budget.setdefault(int(view.pid), {
            "pid": int(view.pid), "budget_hops": budget,
            "spent_hops": 0, "decisions": 0, "detour_decisions": 0,
            "max_single_detour_hops": 0, "last_action": None,
        })
        record["spent_hops"] = spent_after
        record["decisions"] += 1
        record["detour_decisions"] += int(spent_by_action > 0)
        record["max_single_detour_hops"] = max(
            record["max_single_detour_hops"], spent_by_action)
        record["last_action"] = action
        if spent_by_action:
            self.detours += 1
            shortest = [d for d in legal if d in view.shortest]
            if shortest and any(_peer_pressure(_port(view, d)) <= 0.25 for d in shortest):
                self.misroutes += 1

        source = features[action]["observation"]["source"]
        selected_age = features[action]["observation"]["actual_age_s"]
        if selected_age is None:
            self.stale_no_age_counts["chosen"] += 1
        else:
            age_bin_ms = int(math.floor(float(selected_age) * 1000.0 / 5.0) * 5)
            key = str(age_bin_ms)
            histogram = self.stale_age_histogram["chosen_5ms"]
            histogram[key] = histogram.get(key, 0) + 1
        if source == "privileged_zero":
            self.stale_zero_aoi_uses += 1
        fallback_reason = features[action]["observation"]["fallback_reason"]
        self.stale_age_source_counts[source] = \
            self.stale_age_source_counts.get(source, 0) + 1
        if fallback_reason is not None:
            self.stale_age_fallback_counts[fallback_reason] = \
                self.stale_age_fallback_counts.get(fallback_reason, 0) + 1
        bucket_ms = int(math.floor(float(view.now) / 0.020) * 20)
        bucket = self.stale_20ms_buckets.setdefault(str(bucket_ms), {
            "bucket_start_ms": bucket_ms,
            "decisions": 0,
            "detours": 0,
            "chosen_peer_counts": {},
            "chosen_sat_counts": {},
        })
        bucket["decisions"] += 1
        bucket["detours"] += int(spent_by_action > 0)
        peer_key = str(_port(view, action).peer)
        sat_key = str(int(view.sat))
        bucket["chosen_peer_counts"][peer_key] = \
            bucket["chosen_peer_counts"].get(peer_key, 0) + 1
        bucket["chosen_sat_counts"][sat_key] = \
            bucket["chosen_sat_counts"].get(sat_key, 0) + 1
        self.diagnostic_calls += 1
        decision_identity = (None if decision_id is None
                             else int(decision_id))
        decision = {
            "at": float(view.now), "decision_id": decision_identity,
            "pid": int(view.pid), "sat": int(view.sat),
            "src": str(view.src), "dst": str(view.dst),
            "action": action, "legal": list(legal), "shortest": list(view.shortest),
            "delta_h": int(hops[by_dir[action]]), "scores": dict(scores),
            "features": features, "probability": probability,
            "budget": {
                "limit_hops": budget, "spent_before": spent_before,
                "spent_by_action": int(spent_by_action),
                "spent_after": spent_after, "remaining_after": budget - spent_after,
                "shortest_excluded": bool(view.shortest and action not in view.shortest),
                "violation": False,
            },
            "dst_sector": int(view.dst_sector),
            "policy_audit": {
                "schema": "leo-sim-stale-policy-audit/v1",
                "score_mode": requested_score_mode,
                "score_formula_mode": score_mode,
                "target_observation_age_ms": float(
                    self.cfg.get("observation_age_ms", 0.0)),
                "configured_age_source": self.cfg.get("age_source", "shadow_history"),
                "configured_age_fallback": self.cfg.get("age_fallback", "real_async"),
                "selection": selection,
                "selected_observation": dict(features[action]["observation"]),
                "action_probability": float(probability[action]),
                "eligible": list(eligible),
                "detour_cost_hops": dict(detour_cost),
                "budget_before": spent_before,
                "budget_spent_by_action": int(spent_by_action),
                "budget_after": spent_after,
                "budget_violation": False,
            },
        }
        if self.cfg.get("capture"):
            self.decisions.append(decision)
        if self.cfg.get("telemetry_sat") == view.sat:
            self.traces.append(decision)
        return action

    def _diagnostic_choose(self, view, decision_id):
        legal = view.legal
        hops = _relative_hop(view)
        by_dir = {d: i for i, d in enumerate(DIRS)}
        own_pressure = view.local_pressure
        qw = float(self.cfg.get("queue_weight", 1.0))
        hp = float(self.cfg.get("hop_penalty", 0.0))
        scores = {}
        features = {}
        for direction in legal:
            port = _port(view, direction)
            h = hops[by_dir[direction]]
            peer_q = _peer_pressure(port)
            loop = (_loop_margin(view, direction)
                    if self.kind in ("static_floop", "analytical_3feat")
                    else 0.0)
            curvature = (_local_curvature(view, direction)
                         if self.kind == "ricci_flow" else 0.0)
            if self.kind == "sector8_shadow":
                sector_q = (port.sector_queue_packets[port.peer_dst_sector]
                            if port.sector_queue_known
                            and port.peer_dst_sector is not None else 1e6)
                score = -(qw * (sector_q / view.queue_capacity_packets) + hp * h)
            elif self.kind == "oracle_dest_backpressure":
                own_d = (1e6 if view.oracle_own_dest_packets is None
                         else view.oracle_own_dest_packets)
                peer_d = (1e6 if port.oracle_queue_packets is None
                          else port.oracle_queue_packets)
                score = ((own_d - peer_d) / view.queue_capacity_packets
                         - float(self.cfg.get("backpressure_gamma", 1.0)) * h)
            elif self.kind == "ricci_flow":
                base = max(1e-6, float(h) + qw * peer_q)
                score = -base * math.exp(
                    -float(self.cfg.get("beta_ricci", 1.0)) * curvature)
            elif self.kind == "static_floop":
                score = -(h + qw * peer_q
                          - float(self.cfg.get("loop_weight", 1.0)) * loop)
            elif self.kind == "analytical_3feat":
                score = -(h + qw * peer_q
                          + float(self.cfg.get("rconf_weight", 1.0)) * port.queue
                          + float(self.cfg.get("z_u_weight", 1.0)) * own_pressure
                          - float(self.cfg.get("loop_weight", 1.0)) * loop)
            elif self.kind == "ewma_queue":
                key = (view.sat, port.peer)
                alpha = float(self.cfg.get("ewma_alpha", 0.3))
                prior = self.queue_ewma.get(key)
                stamp = port.generated_at
                prior_stamp = self.queue_ewma_generated_at.get(key)
                if stamp is not None and stamp != prior_stamp:
                    smoothed = (peer_q if prior is None else
                                alpha * peer_q + (1.0 - alpha) * prior)
                    self.queue_ewma[key] = smoothed
                    self.queue_ewma_generated_at[key] = stamp
                else:
                    smoothed = peer_q if prior is None else prior
                peer_q = smoothed
                score = -(qw * peer_q + hp * h)
            elif self.kind in (
                    "dyn_queue_advertised", "deadband_queue", "hysteresis_queue"):
                score = -(qw * peer_q + hp * h)
            elif self.kind == "oracle_zero_aoi":
                peer_exact = (1e6 if port.oracle_queue_packets is None
                              else port.oracle_queue_packets)
                score = -(qw * (port.queue
                                + peer_exact / view.queue_capacity_packets)
                          + hp * h)
            elif self.kind == "trunk_reservation":
                score = -(qw * peer_q + hp * h)
            else:
                raise ValueError("unknown diagnostic adapter kind")
            scores[direction] = float(score)
            features[direction] = {
                "hops": int(h), "queue": float(port.queue),
                "peer_queue": float(peer_q), "loop_margin": float(loop),
                "curvature_er_proxy": float(curvature),
                "sector_queue": (
                    float(port.sector_queue_packets[port.peer_dst_sector])
                    if port.sector_queue_known
                    and port.peer_dst_sector is not None else None),
                "oracle_peer_dest_packets": port.oracle_queue_packets,
            }

        flow = (int(view.sat), str(view.src), str(view.dst))
        prior = self.flow_action.get(flow)
        shortest = [d for d in legal if d in view.shortest]
        if self.kind == "trunk_reservation" and shortest:
            threshold = float(self.cfg.get("trunk_threshold", 0.50))
            if own_pressure > threshold or any(
                    _port(view, d).queue > threshold for d in shortest):
                legal_scored = shortest
            else:
                legal_scored = list(legal)
        else:
            legal_scored = list(legal)
        best = max(legal_scored, key=lambda d: (scores[d], -legal.index(d)))
        action = best
        if prior in legal and len(legal_scored) > 1:
            if self.kind == "deadband_queue":
                if scores[best] - scores[prior] <= float(
                        self.cfg.get("deadband", 0.10)):
                    action = prior
            elif self.kind == "hysteresis_queue":
                last = self.flow_switched_at.get(flow, -math.inf)
                if view.now - last < float(self.cfg.get("hysteresis_s", 0.10)):
                    action = prior
        if prior is not None and action != prior:
            self.switches += 1
            self.flow_switched_at[flow] = view.now
        self.flow_action[flow] = action
        if view.shortest and action not in view.shortest:
            self.detours += 1
            if any(_peer_pressure(_port(view, d)) <= 0.25
                   for d in view.shortest if d in legal):
                self.misroutes += 1
        self.diagnostic_calls += 1
        if self.cfg.get("capture"):
            self.decisions.append({
                "at": float(view.now), "decision_id": decision_id,
                "pid": int(view.pid), "sat": int(view.sat),
                "src": str(view.src), "dst": str(view.dst),
                "action": action, "legal": list(legal),
                "shortest": list(view.shortest),
                "delta_h": int(hops[by_dir[action]]),
                "scores": dict(scores), "features": features,
                "dst_sector": int(view.dst_sector),
            })
        if self.cfg.get("telemetry_sat") == view.sat:
            self.traces.append({
                "at": float(view.now), "sat": int(view.sat),
                "pid": int(view.pid), "decision_id": decision_id,
                "action": action, "legal": list(legal),
                "shortest": list(view.shortest),
                "scores": dict(scores), "features": features,
            })
        return action

    def choose(self, view, decision_id):
        self.calls += 1
        legal = view.legal
        if not legal:
            raise ValueError("a forwarding policy needs a nonempty legal mask")
        if self.kind == "stale_same_info":
            return self._stale_same_info_choose(view, decision_id)
        if self.kind in DIAGNOSTIC_KINDS:
            return self._diagnostic_choose(view, decision_id)
        hops = _relative_hop(view)
        prior_debt = self.excess_hops.get(view.pid, 0)
        if self.kind == "static_guard":
            shortest = [d for d in view.base_order if d in view.shortest]
            full = any(p.queue > self.cfg.get("threshold", 0.50)
                       for d, p in zip(DIRS, view.ports) if d in view.shortest)
            action = shortest[0] if shortest and (full or prior_debt >= 2) else legal[0]
            self.excess_hops[view.pid] = prior_debt + hops[DIRS.index(action)]
            return action

        state = self._sat(view.sat)
        spatial = tuple(_bypasses(view, i) for i in range(4))
        self._refresh(view, state, spatial)
        qmean = _mean(p.queue for p in view.ports if p.up)
        g = np.asarray([*view.dst_features, (view.now - view.emitted_at) / 0.3,
                        view.hops_taken / 16.0, view.bits / 250_000.0, len(legal) / 4.0,
                        view.egress_count / 8.0, qmean, state.shield_state / 3.0],
                       dtype=np.float32)
        x = np.asarray([
            [d in legal, p.last_hop, p.queue, _mean(e.queue for e in _not_empty(p)),
             p.propagation, hops[i], np.clip(p.progress_km / 6000.0, -1, 1),
             0.0 if p.generated_at is None else min(1.0, (view.now - p.generated_at) / 0.2),
             spatial[i][1], d in view.shortest]
            for i, (d, p) in enumerate(zip(DIRS, view.ports))], dtype=np.float32)
        ids = [DIRS.index(d) for d in legal]
        eligible_positions = list(range(len(legal)))
        guard_hops = int(self.cfg.get("hop_guard", 0))
        if guard_hops and view.hops_taken >= guard_hops:
            shortest_positions = [
                index for index, direction in enumerate(legal)
                if direction in view.shortest
            ]
            if shortest_positions:
                eligible_positions = shortest_positions
        eligible_ids = [ids[index] for index in eligible_positions]
        ego = costs = None
        if self.model is None:
            explore = self.cfg.get("exploration", 0.33)
            prob = np.full(len(eligible_positions), explore / len(eligible_positions))
            prob[0] += 1.0 - explore
            local_choice = int(self.rng.choice(len(eligible_positions), p=prob))
            choice = eligible_positions[local_choice]
        else:
            ego, quantile = self.model.score(state.encoded, g, x)
            costs = quantile[:, -4:].mean(axis=1)
            charge = 2.0 * max(0.0, state.shield_state - 1.0) if self.cfg.get("shield", True) else 0.0
            score = (ego[ids]
                     - self.cfg.get("beta_ext", 0.50) * costs[ids]
                     - charge * np.asarray(hops)[ids]
                     - self.cfg.get("hop_penalty", 0.0) * np.asarray(hops)[ids])
            if self.cfg.get("argmax"):
                local_choice = int(np.argmax(score[eligible_positions]))
                choice = eligible_positions[local_choice]
                prob = np.zeros(len(legal), dtype=np.float64)
                prob[choice] = 1.0
            else:
                eligible_prob = _softmax(
                    score[eligible_positions], self.cfg.get("temperature", 0.08))
                prob = np.zeros(len(legal), dtype=np.float64)
                prob[eligible_positions] = eligible_prob
                if self.cfg.get("capture"):
                    explore = self.cfg.get("exploration", 0.10)
                    prob = (1 - explore) * prob
                    prob[eligible_positions] += explore / len(eligible_positions)
                    choice = int(self.rng.choice(len(legal), p=prob))
                else:
                    bucket = int(view.now / FLOWLET_S)
                    if bucket != state.bucket:
                        state.flowlets.clear()
                        state.bucket = bucket
                    flow = (view.src, view.dst)
                    pinned = state.flowlets.get(flow)
                    if pinned in legal and pinned in [legal[p] for p in eligible_positions]:
                        choice = legal.index(pinned)
                    else:
                        key = f"{view.src}|{view.dst}|{bucket}|{view.sat}".encode()
                        u = zlib.crc32(key) / 2**32
                        choice = min(len(legal) - 1, int(np.searchsorted(prob.cumsum(), u, side="right")))
                        state.flowlets[flow] = legal[choice]
        action = legal[choice]
        index = ids[choice]
        if self.cfg.get("capture"):
            self.decisions.append((state.snap_id, view.pid, view.now, view.sat,
                                   view.ports[index].peer, view.ports[index].generation, view.hops_taken, g, x, index,
                                   float(prob[choice]), hops[index]))
        if self.cfg.get("telemetry_sat") == view.sat:
            self.traces.append({
                "at": view.now, "sat": view.sat, "pid": view.pid, "decision_id": decision_id,
                "action": action, "legal": list(legal), "directions": list(DIRS),
                "queues": [p.queue for p in view.ports], "phi_spill": state.phi,
                "z": state.shield_state, "delta_h": hops, "ego": None if ego is None else ego.tolist(),
                "cvar": None if costs is None else costs.tolist(),
                "aoi_s": [None if p.generated_at is None else view.now - p.generated_at for p in view.ports],
            })
        return action

    def audit(self):
        result = {"kind": self.kind, "calls": self.calls, "telemetry": self.traces,
                  "snapshots": self.snapshots, "decisions": self.decisions,
                  "detours": self.detours, "misroutes": self.misroutes,
                  "switches": self.switches,
                  "diagnostic_calls": self.diagnostic_calls}
        if self.kind == "stale_same_info":
            packet_budgets = {str(pid): dict(value)
                              for pid, value in sorted(self.packet_budget.items())}
            result["stale_same_info"] = {
                "schema": "leo-sim-stale-same-info/v1",
                "score_mode": self.cfg.get("score_mode", "dyn_queue_advertised"),
                "observation_age_ms": float(
                    self.cfg.get("observation_age_ms", 0.0)),
                "age_source": self.cfg.get("age_source", "shadow_history"),
                "age_fallback": self.cfg.get("age_fallback", "real_async"),
                "detour_budget_hops": int(
                    self.cfg.get("detour_budget_hops", 0)),
                "detour_budget_scope": "packet_total",
                "selection": self.cfg.get("selection", "greedy"),
                "age_source_counts": dict(self.stale_age_source_counts),
                "age_fallback_counts": dict(self.stale_age_fallback_counts),
                "age_histogram_5ms": {
                    "chosen": dict(sorted(
                        self.stale_age_histogram["chosen_5ms"].items(),
                        key=lambda item: int(item[0]))),
                    "candidate": dict(sorted(
                        self.stale_age_histogram["candidate_5ms"].items(),
                        key=lambda item: int(item[0]))),
                },
                "no_age_counts": dict(self.stale_no_age_counts),
                "privileged_zero_uses": int(self.stale_zero_aoi_uses),
                "budget_violations": int(self.stale_budget_violations),
                "packet_budget_summary": {
                    "packets": len(self.packet_budget),
                    "packets_with_detour": sum(
                        int(record["detour_decisions"] > 0)
                        for record in self.packet_budget.values()),
                    "detour_decisions": sum(
                        int(record["detour_decisions"])
                        for record in self.packet_budget.values()),
                    "max_packet_spent_hops": max(
                        (int(record["spent_hops"])
                         for record in self.packet_budget.values()), default=0),
                },
                "packet_budgets": packet_budgets,
                "decision_buckets_20ms": {
                    key: {
                        **dict(value),
                        "chosen_peer_counts": dict(value["chosen_peer_counts"]),
                        "chosen_sat_counts": dict(value["chosen_sat_counts"]),
                    }
                    for key, value in sorted(
                        self.stale_20ms_buckets.items(),
                        key=lambda item: int(item[1]["bucket_start_ms"]))
                },
            }
        return result


def build_adapter(cfg, seed):
    validate_adapter(cfg)
    model = None
    if cfg["kind"] == "pigou_metadrl":
        from .pigou_model import NumpyPigou
        path = Path(cfg["checkpoint_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["checkpoint_sha256"]:
            raise ValueError("Pigou checkpoint SHA-256 mismatch")
        model = NumpyPigou.load(path)
    return LocalForwardAdapter(cfg, seed, model)
