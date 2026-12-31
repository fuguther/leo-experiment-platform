"""Peer displacement, relief and bandwidth on a pre-action snapshot."""

from math import log1p

import torch

from .pat_features import readiness
from .reference_graph import blockers, occupancy


def _rates(s, f, path):
    bottleneck = min(
        (s.links[e].bandwidth for e in path if s.links[e].bandwidth is not None), default=f.rate
    )
    rate = min(f.rate, bottleneck)
    return rate, f.remaining / max(1e-6, rate), bottleneck


def critic_bandwidth(s, g):
    rows = []
    for f in g.flows:
        rate, tx, _ = _rates(s, f, f.service)
        req = max(1e-6, f.rate)
        ratio = rate / req if f.service else 0.0
        best = max([ratio] + [_rates(s, f, p)[0] / req for p in f.candidates if p])
        rows.append([ratio, log1p(tx), log1p(max(0.0, tx - f.remaining / req)), best])
    return torch.tensor(rows, dtype=torch.float32, device="cpu").reshape(-1, 4)


def _expiry(s, f, look, trigger):
    if look and f.service and not f.target:
        life = min(s.links[e].life for e in f.service)
        if life <= trigger and life < _rates(s, f, f.service)[1]:
            return True, 1 - life / trigger
    return False, 0.0


def peer_features(s, g, index, *, lookahead=True):
    f = g.flows[index]
    out = torch.zeros((len(g.actions[index]), 13), device="cpu")
    routes = {j: p for j, p in enumerate(g.actions[index]) if isinstance(p, tuple) and g.masks[index][j]}
    if not routes:
        return out
    resources = occupancy(s)

    def ready(p):
        return readiness(s, p, lookahead).mean

    peers = []
    for other in s.flows:
        if other == f or other.target or (other.service and not _expiry(s, other, lookahead, 5.0)[0]):
            continue
        valid, relief = [], []
        for q in other.candidates:
            blocked = blockers(s, other, q, resources)
            if blocked is None:
                continue
            full, busy = blocked
            needed = set(q) - other.held
            if not (full or busy):
                valid.append((needed, ready(q), _rates(s, other, q)[1]))
            elif full.issubset(f.service) and all(
                e in f.service and s.used.get(e, 0) <= 1 for t, e in busy
            ):
                relief.append((needed, full | {e for t, e in busy}, {t for t, e in busy}))
        peers.append((valid, relief))
    options = {j: (ready(p), *_rates(s, f, p)) for j, p in routes.items()}
    earliest = min(r[0] for r in options.values())
    fastest = min(r[2] for r in options.values())
    req = max(1e-6, f.rate)
    ceiling = max([req] + [r[3] for r in options.values()])
    current = _rates(s, f, f.service)[0]
    for j, p in routes.items():
        delay, rate, tx, bw = options[j]
        new = set(p) - f.held
        added = {t: e for e in new for t in e.ports}
        retained = {t for e in p for t in e.ports}
        released = set(f.service) - set(p)

        def conflicts(edges, new=new, added=added):
            return any(
                (e in new and s.used.get(e, 0) + 1 >= s.slots)
                or any(added.get(t, e) != e for t in e.ports)
                for e in edges
            )

        release = min([s.horizon, delay + tx] + [s.links[e].life for e in p if lookahead])
        wait = lost = stranded = unlocked = slow = 0.0
        for valid, relief in peers:
            unlocked += any(
                required <= released and ports.isdisjoint(retained) and not conflicts(edges)
                for edges, required, ports in relief
            )
            left = [row for row in valid if not conflicts(row[0])]
            if len(left) == len(valid):
                continue
            lost += 1 - len(left) / len(valid)
            if not left:
                stranded += 1
                wait += release
            else:

                def increase(col, left=left, valid=valid):
                    return min(x[col] for x in left) - min(x[col] for x in valid)

                wait += min(release, increase(1))
                slow += increase(2)
        upgrade = bool(f.service) and not f.target and rate > current * 1.01
        out[j] = out.new_tensor(
            [
                log1p(delay - earliest),
                log1p(wait),
                min(4.0, lost),
                min(4.0, stranded),
                lost > 0,
                *_expiry(s, f, lookahead, 10.0),
                log1p(min(8.0, unlocked)),
                rate / req,
                log1p(tx - fastest),
                max(0.0, bw - f.rate) / ceiling,
                log1p(slow),
                (rate - current) / req if upgrade else 0.0,
            ]
        )
    return out
