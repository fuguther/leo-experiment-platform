"""Build one native, nonlegacy Scenario B observation from immutable inputs."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import cos, log, log1p, sin, tau

import torch

from .manifest import WIDTHS
from .pat_features import Readiness, readiness, reservation, setup
from .reference_types import Flow, Incidence, Snapshot


@dataclass(frozen=True)
class Graph:
    flows: tuple
    edges: tuple
    actions: tuple
    masks: tuple
    incidence: Incidence
    flow_features: torch.Tensor
    path_features: torch.Tensor
    edge_features: torch.Tensor
    terminal_features: torch.Tensor
    demand_features: torch.Tensor
    pe_features: torch.Tensor
    global_features: torch.Tensor

    def __post_init__(self):
        rel = self.incidence
        nf, ne, nt = len(self.flows), len(self.edges), len(self.terminal_features)
        np, nd, nh = len(rel.path_owner_flow), len(rel.demand_flow_idx), len(rel.pe_path_idx)
        features = (
            self.flow_features,
            self.path_features,
            self.edge_features,
            self.terminal_features,
            self.demand_features,
            self.pe_features,
            self.global_features,
        )
        for x, n, w in zip(features, (nf, np, ne, nt, nd, nh, None), WIDTHS, strict=True):
            expected = (n, w) if n is not None else (w,)
            if (
                x.shape != expected
                or x.dtype != torch.float32
                or x.device.type != "cpu"
                or not torch.isfinite(x).all()
            ):
                raise ValueError("invalid graph features")
        if (
            len(self.masks) != nf
            or len(self.actions) != nf
            or any(
                len(a) != len(mask) or not mask or not mask[0]
                for a, mask in zip(self.actions, self.masks)
            )
        ):
            raise ValueError("action support mismatch")
        for f, j in zip(rel.path_owner_flow, rel.path_action_slot, strict=True):
            if (
                not 0 <= f < nf
                or not 0 < j < len(self.actions[f])
                or not isinstance(self.actions[f][j], tuple)
            ):
                raise ValueError("invalid route slot")
        demands = list(zip(rel.demand_flow_idx, rel.demand_edge_idx, strict=True))
        if len(set(demands)) != nd or any(not (0 <= f < nf and 0 <= e < ne) for f, e in demands):
            raise ValueError("invalid flow-edge demand")
        for p, e, d in zip(rel.pe_path_idx, rel.pe_edge_idx, rel.pe_demand_idx, strict=True):
            if not (0 <= p < np and 0 <= d < nd and demands[d] == (rel.path_owner_flow[p], e)):
                raise ValueError("invalid path incidence")
        if len(rel.edge_terminal_idx) != ne or any(
            not (0 <= a < nt and 0 <= b < nt and a != b) for a, b in rel.edge_terminal_idx
        ):
            raise ValueError("invalid terminal incidence")

    def index(self, name):
        return torch.tensor(getattr(self.incidence, name), dtype=torch.long, device="cpu")


def occupancy(s):
    used = Counter(s.used)
    if not used:
        for f in s.flows:
            used.update(f.held)
        if len(s.links) <= 500:
            for e, link in s.links.items():
                if link.status != "OFF":
                    used.setdefault(e, 1)
    return used, {t: e for e, n in used.items() if n for t in e.ports}


def blockers(s, f, path, resources):
    """None means structural failure. Otherwise return full edges and busy ports."""
    used, owners = resources
    node = f.source
    visited = {node}
    ports = set()
    full, busy = set(), set()
    removable = set(f.target) - set(f.service) - set(path)
    for e in path:
        if not s.links[e].available or node not in (e.i, e.j):
            return None
        node = e.i + e.j - node
        if node in visited or (node in s.ground and node != f.destination):
            return None
        visited.add(node)
        if not ports.isdisjoint(e.ports):
            return None
        ports.update(e.ports)
        if e in f.held:
            continue
        if used[e] >= s.slots:
            full.add(e)
        for t in e.ports:
            other = owners.get(t, e)
            if other != e and (other not in removable or used[other] > 1):
                busy.add((t, other))
    if node == f.destination:
        return full, busy


def feasible(s, f, path, resources):
    return blockers(s, f, path, resources) == (set(), set())


def preview(s: Snapshot, f: Flow, action):
    """One recorded make-before-break choice, without any event dynamics."""
    if f not in s.flows:
        raise ValueError("stale flow")
    used, _ = resources = occupancy(s)
    if action == "KEEP":
        target = f.target
    elif action == "CANCEL" and f.target:
        target = ()
    elif (
        isinstance(action, tuple)
        and action in f.candidates
        and action != f.target
        and (action != f.service or f.target)
        and feasible(s, f, action, resources)
    ):
        target = action
    else:
        raise ValueError("unavailable action")
    updated = replace(f, target=target, candidates=())
    used.subtract(f.held)
    used.update(updated.held)
    links = dict(s.links)
    for e in f.held | updated.held:
        if not used[e]:
            links[e] = replace(links[e], status="OFF")
        elif links[e].status == "OFF":
            links[e] = replace(links[e], status="PAT")
    return replace(s, links=links, used=+used, flows=tuple(updated if x == f else x for x in s.flows))


def _holds(s, look):
    holds = defaultdict(list)
    data = {}
    for f in s.flows:
        tx = f.remaining / max(f.rate, 1e-6)
        life = min((s.links[e].life for e in f.service), default=0.0) if look else s.horizon
        service = min(tx, s.horizon, life) if f.service else 0.0
        target = reservation(s, f.target, tx, look)
        r = Readiness(0.0, 0.0, 0.0, 0.0)
        if f.target:
            r = readiness(s, f.target, look)
            service -= max(0.0, service - r.mean) * (r.probability if look else 1.0)
        times = {
            e: max(service if e in f.service else 0.0, target if e in f.target else 0.0) for e in f.held
        }
        for e, t in times.items():
            holds[e].append(t)
        data[f.id] = (times, r, min(1.0, life / s.horizon) if look else 0.0)
    return holds, data


def _path(s, p, f, look):
    links = [s.links[e] for e in p]
    n = len(p)
    dist = sum(link.distance for link in links)
    latency = dist / s.speed + n * s.processing
    counts = Counter(link.status for link in links)
    free = 1 - max(s.used.get(e, 0) for e in p) / s.slots
    r = readiness(s, p, look)
    risk = -log(max(0.001, r.probability)) if look else 0.0
    return [
        n / 10,
        dist / 1e7,
        latency,
        counts["ACTIVE"] / n,
        counts["PAT"] / n,
        counts["OFF"] / n,
        free,
        r.probability,
        log1p(r.mean),
        log1p(r.p90),
        min(1.0, r.life / s.horizon),
        counts["ACTIVE"] == n,
        not set(p).isdisjoint(f.service),
        not set(p).isdisjoint(f.target),
    ], r.mean + latency + risk


def _options(s, f, look, resources, holds):
    rows = {}
    costs = {}
    waits = []
    for p in dict.fromkeys(f.candidates):
        if (
            not p
            or p == f.target
            or (p == f.service and not f.target)
            or any(not s.links[e].available for e in p)
        ):
            continue
        rows[p], cost = _path(s, p, f, look)
        blocked = blockers(s, f, p, resources)
        if blocked is None:
            continue
        full, busy = blocked
        if full or busy:
            wait = max(
                [0.0]
                + [min(holds[e], default=0.0) for e in full]
                + [max(holds[e], default=0.0) for _, e in busy]
            )
            waits.append((wait, wait + cost))
        else:
            costs[p] = cost
    best = min(costs.values(), default=0.0)
    stranded = min(s.horizon, max(s.heartbeat, f.remaining / max(1e-6, f.rate)))

    def regret(chosen):
        other = [c for p, c in costs.items() if p not in chosen]
        if not other:
            return log1p(stranded), True
        return log1p(max(0.0, min(other) - min(costs[p] for p in chosen))), False

    for p, row in rows.items():
        row.extend([1, log1p(costs[p] - best), *regret({p})] if p in costs else [0] * 4)
    demand = defaultdict(set)
    for p in costs:
        for e in p:
            demand[e].add(p)
    summary = [
        len(costs) / 8,
        min((rows[p][8] for p in costs), default=0.0),
        log1p(min((w for w, _ in waits), default=0.0)),
        log1p(max(0.0, best - min((c for _, c in waits), default=best))),
    ]
    return rows, {e: regret(paths) for e, paths in demand.items()}, summary


def _phase(x):
    return sin(tau * x), cos(tau * x)


def build_graph(s: Snapshot, *, lookahead=True, compact=False):
    holds, data = _holds(s, lookahead)
    used, owners = resources = occupancy(s)
    occupied = {t for e, link in s.links.items() if link.status != "OFF" for t in e.ports} or set(owners)
    flows = tuple(sorted(s.flows, key=lambda f: f.id))
    support = set(s.links)
    if compact:
        support = {e for e, link in s.links.items() if link.status != "OFF" or s.used.get(e, 0)}
        for f in flows:
            support.update(f.held.union(*f.candidates))
    edges = tuple(sorted(support))
    edge_id = {e: i for i, e in enumerate(edges)}
    terms = sorted({t for e in edges for t in e.ports})
    term_id = {t: i for i, t in enumerate(terms)}
    xf, xp, xe, xt, xd, xpe = ([] for _ in range(6))
    owner, slot, pi, ei, di, df, de, et = ([] for _ in range(8))
    for t in terms:
        node, port = t
        e = owners.get(t)
        xt.append(
            [
                t in occupied,
                node in s.ground,
                bool(s.ground) and node not in s.ground and port == 4,
                *_phase(port / 8),
                log1p(max(holds[e], default=0.0)),
                min(1.0, used[e] / s.slots),
            ]
        )
    for e in edges:
        et.append(tuple(term_id[t] for t in e.ports))
        link = s.links[e]
        n = s.used.get(e, 0)
        delay, prob = setup(link)
        xe.append(
            [
                link.status == "OFF",
                link.status == "PAT",
                link.status == "ACTIVE",
                log1p(link.age if link.status == "PAT" else 0.0),
                min(10.0, link.setup / s.horizon) if link.status == "PAT" else 0.0,
                link.descriptor.p if link.descriptor else 1.0,
                link.distance / 1e7,
                log1p(link.omega * 1000),
                s.active.get(e, 0) / s.slots,
                n / s.slots,
                (s.slots - n) / s.slots,
                min(1.0, link.life / s.horizon) if lookahead else 0.0,
                link.available,
                e.i in s.ground or e.j in s.ground,
                log1p(delay),
                prob,
                log1p(min(holds[e], default=0.0)) if n == s.slots else 0.0,
                log1p(max(holds[e], default=0.0)),
            ]
        )
    total = Counter()
    visible = Counter()
    for e, link in s.links.items():
        total.update((e.i, e.j))
        if link.available:
            visible.update((e.i, e.j))
    actions, masks = [], []
    for i, f in enumerate(flows):
        times, r, life = data[f.id]
        rows, regrets, (ratio, ready, wait, gain) = _options(s, f, lookahead, resources, holds)
        xf.append(
            [
                f.remaining / f.total,
                log1p(f.rate) / 20,
                log1p(f.remaining / f.rate),
                log1p(max(0.0, s.time - f.arrival)),
                not f.service and not f.served,
                bool(f.service),
                not f.service and f.served,
                bool(f.target),
                *(visible[v] / max(1, total[v]) for v in (f.source, f.destination)),
                life,
                min(1.0, r.life / s.horizon),
                r.probability,
                log1p(r.mean),
                log1p(r.p90),
                ratio,
                ready,
                log1p(max(times.values(), default=0.0)),
                wait,
                gain,
            ]
        )
        fixed = ("KEEP", "CANCEL") if f.target else ("KEEP",)
        actions.append(fixed + tuple(rows))
        masks.append((True,) * len(fixed) + tuple(bool(row[14]) for row in rows.values()))
        demand = {}
        for e in sorted(f.held | regrets.keys()):
            demand[e] = len(xd)
            df.append(i)
            de.append(edge_id[e])
            xd.append(
                [
                    e in f.service,
                    e in f.target,
                    e in regrets,
                    log1p(times.get(e, 0.0)),
                    *regrets.get(e, (0.0, 0.0)),
                ]
            )
        for j, (p, row) in enumerate(rows.items(), len(fixed)):
            owner.append(i)
            slot.append(j)
            if row[14]:
                n = len(p)
                for h, e in enumerate(p):
                    pi.append(len(xp))
                    ei.append(edge_id[e])
                    di.append(demand[e])
                    xpe.append([h / n, (h + 1) / n, 1 / n, h in (0, n - 1)])
            xp.append(row)
    a, b, c = s.phases
    xg = [
        *_phase(a),
        log1p(s.horizon),
        *_phase(b),
        *_phase(c),
        log1p(len(flows)),
        log1p(sum(row[4] for row in xf)),
        log1p(sum(row[6] for row in xf)),
    ]
    incidence = Incidence(*map(tuple, (owner, slot, pi, ei, di, df, de, et)))
    tensors = [
        torch.tensor(rows, dtype=torch.float32, device="cpu").reshape(-1, w)
        for rows, w in zip((xf, xp, xe, xt, xd, xpe, xg), WIDTHS)
    ]
    return Graph(flows, edges, tuple(actions), tuple(masks), incidence, *tensors[:-1], tensors[-1][0])
