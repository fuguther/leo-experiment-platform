"""Terminal-aware best-first search with an additive reverse distance bound."""

from bisect import insort
from collections import defaultdict
from dataclasses import replace
from heapq import heappop, heappush
from itertools import count
from math import inf, log

from .pat_features import setup
from .reference_types import Snapshot, indices


def costs(s: Snapshot, lookahead=True, probabilities=None):
    result = {}
    for e, link in s.links.items():
        if not link.available or (lookahead and link.life <= 0):
            continue
        if probabilities is not None and link.status != "ACTIVE":
            delay, p = link.setup, probabilities[e]
        else:
            delay, p = setup(link)
        if not 0 <= p <= 1:
            raise ValueError("invalid capture probability")
        if p:
            result[e] = (
                link.distance / s.speed + s.processing - log(p),
                delay + (1 / link.life if lookahead else 0.0),
            )
    return result


def score(path, weights):
    return sum(weights[e][0] for e in path) + max(weights[e][1] for e in path)


def _bounds(adj, source, dest, ground):
    best = {dest: 0.0}
    todo = [(0.0, dest)]
    while todo:
        d, v = heappop(todo)
        if d > best[v] or (v in ground and v != dest):
            continue
        for u, _, a, _, _ in adj[v]:
            if u in ground and u != source:
                continue
            if d + a < best.get(u, inf):
                best[u] = d + a
                heappush(todo, (d + a, u))
    return best


def _search(adj, occupied, s, src, dst, limit, hops, fast):
    bound = _bounds(adj, src, dst, s.ground)
    labels = defaultdict(list)
    capacity = max(8, limit) if fast else limit
    queue = []
    tickets = count()

    def offer(v, port, path, nodes, ports, total, peak, life, blocked):
        key = (v, port) if fast else (v, port, nodes, peak, life)
        ranks = labels[key]
        ticket = next(tickets)
        rank = (total + peak if fast else total, blocked, ticket)
        insort(ranks, rank)
        if len(ranks) > capacity and ranks.pop() == rank:
            return
        priority = (total + bound[v] + peak, blocked, -total, ticket)
        heappush(queue, (priority, key, rank, path, nodes, ports, peak, life))

    if src in bound:
        offer(src, None, (), frozenset([src]), frozenset(), 0.0, 0.0, inf, 0)
    found = []
    expanded = 0
    while queue and len(found) < limit:
        (_, blocked, negative, _), key, rank, path, nodes, ports, peak, life = heappop(queue)
        if rank not in labels[key]:
            continue
        v = key[0]
        if v == dst:
            found.append(path)
            continue
        if len(path) >= hops:
            continue
        expanded += 1
        if fast and expanded > 6000:
            break
        for u, e, a, b, ttl in adj[v]:
            if (
                u not in bound
                or u in nodes
                or (u in s.ground and u != dst)
                or not ports.isdisjoint(e.ports)
            ):
                continue
            conflicts = sum(occupied.get(t, e) != e for t in e.ports)
            offer(
                u,
                e.k if u == e.i else e.m,
                path + (e,),
                nodes | {u},
                ports.union(e.ports),
                a - negative,
                max(peak, b),
                min(life, ttl),
                blocked + conflicts,
            )
    return found


def candidates(s: Snapshot, *, k=8, hops=24, fast=None, lookahead=True, probabilities=None):
    indices(k, hops)
    if not min(k, hops):
        raise ValueError("positive search limits required")
    if fast is None:
        fast = len(s.links) > 500
    adj = defaultdict(list)
    for e, (a, b) in costs(s, lookahead, probabilities).items():
        ttl = s.links[e].life if lookahead else inf
        for u, v in ((e.i, e.j), (e.j, e.i)):
            adj[u].append((v, e, a, b, ttl))
    occupied = {t: e for e, link in s.links.items() if link.status != "OFF" for t in e.ports}
    cache = {}
    flows = []
    for f in s.flows:
        held = {f.service, f.target} - {()}
        query = (f.source, f.destination, k + (2 if fast else len(held)))
        if query not in cache:
            cache[query] = _search(adj, occupied, s, *query, hops, fast)
        paths = tuple(p for p in cache[query] if p not in held)[:k]
        flows.append(replace(f, candidates=paths))
    return replace(s, flows=tuple(flows))
