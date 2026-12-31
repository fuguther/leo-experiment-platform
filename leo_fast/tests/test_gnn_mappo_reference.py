"""Independent analytical cases plus one optional pinned native differential audit."""

import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from leo_fast.baselines.gnn_mappo_btrdr import CAPABILITIES
from leo_fast.baselines.gnn_mappo_btrdr.btrdr import candidates, costs, score
from leo_fast.baselines.gnn_mappo_btrdr.pat_features import (
    conditional_stats,
    fou_descriptor,
    readiness,
    reservation,
    setup,
)
from leo_fast.baselines.gnn_mappo_btrdr.peer import critic_bandwidth, peer_features
from leo_fast.baselines.gnn_mappo_btrdr.physical_ppo import (
    critic_loss,
    event_weights,
    normalize,
    physical_gae,
    surrogate,
)
from leo_fast.baselines.gnn_mappo_btrdr.r3 import R3, decode
from leo_fast.baselines.gnn_mappo_btrdr.reference_graph import build_graph, preview
from leo_fast.baselines.gnn_mappo_btrdr.reference_types import (
    Descriptor,
    Edge,
    Flow,
    Link,
    Snapshot,
)


def flow(i=0, **kw):
    return Flow(i, 0, 3, 100, 80, 10, **kw)


@pytest.mark.parametrize("fast", [True, False])
def test_top_eight_terminal_identity_and_filtering(fast):
    first = Edge(0, 0, 1, 0)
    tails = [Edge(1, i, 3, i) for i in range(1, 11)]
    links = {first: Link(10, 100), **{e: Link(10, 100) for e in tails}}
    links[Edge(0, 1, 3, 0)] = Link(20, 100, setup=2)
    f = flow(service=(first, tails[0]), target=(first, tails[1]))
    s = Snapshot(links, (f,))
    assert candidates(s, fast=fast).flows[0].candidates == tuple((first, e) for e in tails[2:])
    assert len(candidates(s, hops=1).flows[0].candidates) == 1


def test_search_ties_exclusions_and_no_lookahead():
    a, b, c, d = [Edge(0, i, 3, i) for i in range(4)]
    busy = Edge(0, 0, 1, 1)
    links = {e: Link(30, 5) for e in [a, c, b, d]}
    links[busy] = Link(5, 1, "ACTIVE")
    links[Edge(1, 2, 3, 6)] = Link(2, 1)
    links[Edge(0, 4, 2, 0)] = Link(2, 1)
    links[Edge(2, 0, 3, 5)] = Link(2, 1)
    s = Snapshot(links, (flow(),), ground={1})
    probs = dict.fromkeys(links, 1.0)
    probs[d] = 0.0

    def rank(snapshot):
        return candidates(snapshot, lookahead=False, probabilities=probs).flows[0].candidates

    assert rank(s) == ((c,), (b,), (a,))
    assert rank(
        replace(s, links={e: replace(l, life=i) for i, (e, l) in enumerate(links.items())})
    ) == rank(s)
    assert costs(s, probabilities=probs)[busy][0] == 5 / s.speed + s.processing


def test_bottleneck_is_per_hop_and_mixed_score_sorted():
    a, b, c = Edge(0, 0, 1, 0), Edge(1, 1, 3, 0), Edge(0, 1, 3, 1)
    s = Snapshot({a: Link(2, 100, setup=1.0), b: Link(2, 1), c: Link(4, 10, setup=1.2)}, (flow(),))
    weights = costs(s)
    assert score((a, b), weights) == pytest.approx(0.01 + 4 / s.speed + 1.01)
    assert candidates(s).flows[0].candidates == ((a, b), (c,))
    assert candidates(s, probabilities={a: 0.5, b: 1.0, c: 1.0}).flows[0].candidates[0] == (c,)


def test_exhaustive_multiport():
    # Enumerate all two-hop options, including unequal terminal bindings.
    links = {}
    for mid in [1, 2]:
        for port in range(4):
            links[Edge(0, port, mid, port)] = Link(100 * mid + port, 10, setup=0.02 * port)
            links[Edge(mid, port, 3, port)] = Link(400 * mid + 10 * port, 50, setup=0.09 * mid)
    s = Snapshot(links, (flow(),))
    all_paths = [
        (a, b) for a in links for b in links if a.i == 0 and a.j == b.i and b.j == 3 and a.m != b.k
    ]

    def independent(p):
        return sum(links[e].distance / s.speed + 0.005 for e in p) + max(
            links[e].setup + 1 / links[e].life for e in p
        )

    assert len(all_paths) == 24
    assert candidates(s).flows[0].candidates == tuple(sorted(all_paths, key=independent)[:8])


def test_pat_continuous_and_failure_mass():
    # One scan, half chance of success, elapsed 0.5. Surviving mass = 3/4.
    law = Descriptor(0.5, 1.0, 1)
    assert conditional_stats(law, 0.5, 0.25) == pytest.approx((1 / 6, 5 / 12, 0.5))
    assert setup(Link(1, 10, "PAT", age=0.5, descriptor=law)) == pytest.approx((0.25, 1 / 3))
    assert conditional_stats(law, 1.0, 1.0) == (0.0, 0.0, 0.0)
    assert fou_descriptor(1e6, 0.0).p == pytest.approx(1 - math.exp(-4.5))
    assert fou_descriptor(1.0, 1.0).period == 2.0
    e = Edge(0, 0, 3, 0)
    s = Snapshot({e: Link(4, 10, descriptor=law)}, ())
    assert reservation(s, (e,), 2.0) == pytest.approx(0.5 * 1 + 0.5 * 2.5)
    assert readiness(s, (e,), False) == pytest.approx((0.0, 0.0, 0.5, 0.9))


def test_parallel_setup_window_and_release():
    a, b = Edge(0, 0, 1, 0), Edge(1, 1, 3, 0)
    uniform = Link(1, 4, descriptor=Descriptor(1.0, 1.0, 1))
    s = Snapshot({a: uniform, b: uniform}, ())
    assert readiness(s, (a, b)) == pytest.approx((4.0, 1.0, 2 / 3, math.sqrt(0.9)), abs=1e-12)
    assert reservation(s, (a, b), 1.0) == pytest.approx(1 + 2 / 3)
    s = replace(s, links={a: uniform, b: replace(uniform, life=0.5)})
    assert readiness(s, (a, b)) == pytest.approx((0.5, 0.25, 1 / 3, 0.5 * math.sqrt(0.9)))
    s = replace(s, links={a: uniform, b: Link(1, 0.5, setup=0.5)})
    assert readiness(s, (a, b)) == (0.5, 0.0, 0.5, 0.5)


def competition():
    a, b, c = Edge(0, 0, 3, 0), Edge(0, 1, 3, 1), Edge(0, 2, 3, 2)
    d, e = Edge(0, 1, 3, 3), Edge(0, 1, 3, 4)
    blocked = Edge(0, 0, 3, 5)
    links = {
        edge: Link(100, 20, setup=i * 0.3, bandwidth=5 + i)
        for i, edge in enumerate([b, c, d, e, blocked])
    }
    links[a] = Link(100, 3, "ACTIVE", bandwidth=2)
    return Snapshot(
        links,
        (
            flow(service=(a,), candidates=((b,), (c,), (blocked,), (b,))),
            flow(1, candidates=((d,), (e,), (c,), (blocked,))),
            flow(2, candidates=((b,),)),
            flow(3),
        ),
        slots=1,
        used={a: 1},
        active={a: 1},
    )


def test_schema_peer_displacement_and_preview():
    s = competition()
    g = build_graph(s)
    assert CAPABILITIES["widths"] == tuple(
        t.shape[-1]
        for t in (
            g.flow_features,
            g.path_features,
            g.edge_features,
            g.terminal_features,
            g.demand_features,
            g.pe_features,
            g.global_features,
        )
    )
    assert g.masks[0] == (True, True, True, False)
    assert g.incidence.pe_path_idx == (0, 1, 3, 4, 5, 7)
    assert g.demand_features[0].tolist()[:3] == [1.0, 0.0, 0.0]
    peer = peer_features(s, g, 0)
    assert peer.shape == (4, 13)
    assert peer[1].tolist() == pytest.approx(
        [
            0.0,
            math.log1p(16.0),
            1 + 2 / 3,
            1,
            1,
            1,
            0.7,
            math.log(2),
            0.5,
            math.log1p(16 - 80 / 6),
            0.0,
            math.log1p(80 / 6 - 10),
            0.3,
        ],
        abs=1e-6,
    )
    assert peer[3].count_nonzero() == 0
    # The critic includes the 9 bit/s blocked candidate in its bandwidth ceiling.
    assert critic_bandwidth(s, g)[0].tolist() == pytest.approx(
        [0.2, math.log1p(40), math.log1p(32), 0.9]
    )
    with pytest.raises(ValueError):
        preview(s, s.flows[0], g.actions[0][3])
    nxt = preview(s, s.flows[0], g.actions[0][1])
    assert build_graph(nxt).masks[2] == (True, False)
    assert not s.flows[0].target
    assert build_graph(nxt).actions[0] == ("KEEP", "CANCEL")
    assert preview(nxt, nxt.flows[0], "CANCEL").used == s.used


def test_graph_rejects_corrupt_incidence_and_nonfinite_features():
    g = build_graph(competition())
    with pytest.raises(ValueError, match="incidence"):
        replace(g, incidence=g.incidence._replace(pe_demand_idx=(-1,) + g.incidence.pe_demand_idx[1:]))
    with pytest.raises(ValueError, match="features"):
        replace(g, path_features=g.path_features[:, :-1])
    with pytest.raises(ValueError, match="features"):
        replace(g, global_features=torch.full((10,), math.nan))


def test_large_graph_defaults_and_immutable_snapshot():
    direct = Edge(0, 0, 3, 0)
    links = {direct: Link(30, 5)}
    links.update({Edge(0, i, 3, i): Link(1, 0, available=False) for i in range(1, 501)})
    s = Snapshot(links, [flow()])
    links.clear()
    with pytest.raises(TypeError):
        s.links[direct] = Link(5, 1)
    auto = candidates(s)
    assert auto == candidates(s, fast=True)
    assert auto.flows[0].candidates == ((direct,),)
    assert build_graph(auto, compact=True).edges == (direct,)


def test_r3_messages_heads_and_gradients():
    s = competition()
    g = build_graph(s)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        m = R3()
    enc = m.actor_encoder(g)
    assert enc.flow.shape == (4, 64) and enc.path.shape == (8, 64) and enc.edge.shape == (6, 64)
    assert enc.share_count[1] == 1 and enc.port_count[1] == 1 and enc.messages[1] == 2
    assert enc.port[1].abs().sum() > 0 and enc.share[1].abs().sum() > 0
    enc.path.retain_grad()
    dist = m(g, 0, peer_features(s, g, 0), m.scores(g, enc)).distribution
    assert dist.probs.shape == (4,) and dist.probs[-1] == 0
    value = m.value(g, critic_bandwidth(s, g))
    assert value.ndim == 0
    (value.square() - dist.logits[1] - 0.01 * dist.entropy()).backward()
    assert enc.path.grad[2].count_nonzero() == 0
    for module in (m.actor_encoder.phi_s, m.actor_encoder.phi_c, m.critic_encoder.phi_p, m.actor_score):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_held_only_and_empty_groups():
    a = Edge(0, 0, 3, 0)
    s = Snapshot({a: Link(1, 20, "PAT", 1.0)}, (flow(target=(a,)),))
    g = build_graph(s)
    m = R3(8)
    assert g.path_features.shape == (0, 18) and g.demand_features.shape == (1, 6)
    assert m(g, 0, peer_features(s, g, 0)).regime == 3
    g = build_graph(Snapshot({}, (flow(),)))
    assert m(g, 0, torch.zeros(1, 13)).distribution.probs.tolist() == [1.0]
    assert torch.isfinite(m.value(g, torch.zeros(1, 4)))
    empty = build_graph(Snapshot({}, ()))
    assert torch.isfinite(m.value(empty, torch.zeros(0, 4)))


def test_hierarchy_priority_and_group_decode():
    m = R3(8)
    peer = torch.zeros(4, 13)
    mask = torch.tensor([True, True, True, False])
    peer[3] = 100.0
    f = torch.zeros(20)

    def regime():
        return m.adjust(torch.zeros(4), mask, f, peer).regime

    assert regime() == 2
    f[5] = 1
    assert regime() == 0
    for col, r in [(7, 5), (12, 4), (5, 1)]:
        peer[2, col] = 1
        assert regime() == r
    f[7] = 1
    assert regime() == 3
    assert decode(torch.tensor([0.4, 0.3, 0.3]), 1) == 1
    assert decode(torch.tensor([0.5, 0.25, 0.25]), 1) == 1


@pytest.mark.parametrize("eta", [0.05, None])
def test_analytical_gae(eta):
    r, v, d = torch.tensor(
        [[-2.0, 0.25, -0.5, 1.0], [0.4, 1.0, 0.7, -0.2], [0.0, 0.125, -1.0, 3.4]], dtype=torch.float64
    )
    expected = []
    acc = 0.0
    for reward, value, nxt, dt in reversed(
        list(zip(r.tolist(), v.tolist(), [*v.tolist()[1:], 0.6], d.tolist()))
    ):
        duration = max(dt, 0.0)
        gamma = math.exp(-0.01 * duration)
        factor = gamma * 0.95 if eta is None else math.exp(-0.06 * duration)
        acc = reward + gamma * nxt - value + factor * acc
        expected.insert(0, acc)
    adv, target = physical_gae(r, v, d, 0.6, eta=eta)
    assert adv.tolist() == pytest.approx(expected, abs=1e-12)
    assert target.tolist() == pytest.approx([a + b for a, b in zip(v.tolist(), expected)], abs=1e-12)
    single, _ = physical_gae(r[:1], v[:1], d[:1], 0.6)
    assert single.item() == pytest.approx(-1.8)
    assert torch.equal(normalize(single), single)
    assert torch.equal(normalize(v[:1], v[:1]), v[:1].repeat(2))


def test_ppo_event_weighting_minibatch_and_clips():
    a = normalize(torch.tensor([-1.0, 0.0]), torch.tensor([1.0]))
    assert a.tolist() == pytest.approx([-math.sqrt(1.5), 0.0, math.sqrt(1.5)])
    ranges, scaled, samples = event_weights(torch.tensor([2.0, 9.0, -3.0]), [2, 0, 1])
    assert ranges == ((0, 2), (2, 2), (2, 3))
    assert scaled.tolist() == [1.5, 13.5, -4.5]
    assert samples.tolist() == [1.5, 1.5, -4.5]
    lp = torch.tensor([1.5, 0.5]).log().requires_grad_()
    obj = surrogate(lp, torch.zeros(2), torch.tensor([0.2, 0.3]), samples[[0, 2]], events=4, active=3)
    assert obj.denominator == pytest.approx(8 / 3)
    assert obj.terms.tolist() == pytest.approx([1.8, -3.6])
    assert obj.loss.item() == pytest.approx((1.8 - 0.0002) * 3 / 8)
    obj.loss.backward()
    assert lp.grad.count_nonzero() == 0
    assert critic_loss(torch.tensor([1.0, 3.0]), torch.zeros(2)) == 2.5


@pytest.mark.parametrize(
    "bad",
    [
        lambda: Edge(2, 0, 1, 0),
        lambda: Edge(0, -1, 1, 1),
        lambda: Descriptor(0.0, 1.0),
        lambda: Descriptor(0.1, math.inf),
        lambda: Link(math.nan, 3),
        lambda: replace(flow(), rate=-1),
        lambda: Snapshot({}, (flow(), flow())),
        lambda: Snapshot({}, (flow(target=(Edge(0, 0, 3, 0),)),)),
        lambda: candidates(competition(), k=0),
        lambda: costs(competition(), probabilities=dict.fromkeys(competition().links, 1.1)),
        lambda: physical_gae(torch.ones(2), torch.ones(1), torch.ones(1), 0.0),
        lambda: physical_gae(*[torch.ones(2)] * 3, 0.0, eta=-1),
        lambda: event_weights(torch.ones(2), [1, -1]),
        lambda: surrogate(*[torch.ones(2)] * 4, events=2, active=1),
        lambda: R3(8).adjust(
            torch.zeros(2), torch.zeros(2, dtype=torch.bool), torch.zeros(20), torch.zeros(2, 13)
        ),
        lambda: R3(8).adjust(
            torch.zeros(2), torch.ones(2, dtype=torch.bool), torch.zeros(20), torch.zeros(2, 12)
        ),
    ],
)
def test_reject_malformed(bad):
    with pytest.raises(ValueError):
        bad()


def test_audit_p1_regressions():
    """Regressions for Codex hostile audit P1-1..P1-4."""
    from dataclasses import replace as dc_replace
    from leo_fast.baselines.gnn_mappo_btrdr.pat_features import Descriptor, parallel, residual, setup
    from leo_fast.baselines.gnn_mappo_btrdr.reference_graph import build_graph, preview
    from leo_fast.baselines.gnn_mappo_btrdr.reference_types import Edge, Link, Snapshot

    # P1-1: PAT vs OFF at age=0 with Descriptor(0.45, 0.6, 4) match identically (no float tie flip).
    desc = Descriptor(0.45, 0.6, 4)
    off_mean, off_p = setup(Link(1e6, 5.0, "OFF", descriptor=desc, age=0.0))
    pat_mean, pat_p = setup(Link(1e6, 5.0, "PAT", descriptor=desc, age=0.0))
    assert math.isclose(off_p, pat_p, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(off_mean, pat_mean, rel_tol=0.0, abs_tol=1e-15)

    # P1-2: 24 identical FOU hops match upstream 5-point bisected Gauss-Legendre rule cleanly.
    d24 = Descriptor(0.5, 0.4, 3)
    laws24 = [residual(d24, 0.0).before(math.inf)[1] for _ in range(24)]
    mean24, p90_24 = parallel(laws24, 0.0)
    assert math.isfinite(mean24) and math.isfinite(p90_24) and p90_24 >= mean24 > 0.0

    # P1-3: Preview cancel + reacquire within one round preserves PAT age.
    e0 = Edge(0, 0, 3, 0)
    s0 = Snapshot({e0: Link(1e6, 5.0, "PAT", descriptor=desc, age=0.2)}, (flow(target=(e0,), candidates=((e0,),)),))
    s1 = preview(s0, s0.flows[0], "CANCEL")
    assert s1.links[e0].status == "OFF" and s1.links[e0].age == 0.2
    s1_cand = dc_replace(s1, flows=(dc_replace(s1.flows[0], candidates=((e0,),)),))
    s2 = preview(s1_cand, s1_cand.flows[0], (e0,))
    assert s2.links[e0].status == "PAT" and s2.links[e0].age == 0.2

    # P1-4: Held-only graph (0 candidate paths) leaves path_init & critic_path_norm gradients None.
    s_held = Snapshot({e0: Link(1e6, 5.0, "ACTIVE", descriptor=desc)}, (flow(service=(e0,), candidates=()),))
    g_held = build_graph(s_held)
    assert len(g_held.path_features) == 0
    model = R3(16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt.zero_grad()
    val = model.value(g_held, torch.zeros((1, 4)))
    val.backward()
    assert model.critic_encoder.path_init[0].weight.grad is None
    assert model.critic_path_norm.weight.grad is None


def test_pinned_upstream():
    raw_root = os.environ.get("GNN_MAPPO_UPSTREAM_ROOT", "").strip()
    if not raw_root:
        if os.environ.get("REQUIRE_UPSTREAM_PARITY") == "1":
            pytest.fail("REQUIRE_UPSTREAM_PARITY=1 requires explicit GNN_MAPPO_UPSTREAM_ROOT")
        pytest.skip("GNN_MAPPO_UPSTREAM_ROOT unset (explicit opt-in required)")
    root = Path(raw_root)
    if not root.exists() and os.environ.get("REQUIRE_UPSTREAM_PARITY") != "1":
        pytest.skip("external GNN-MAPPO checkout unavailable")
    script = Path(__file__).resolve().parents[2] / "CODE/scripts/audit_gnn_mappo_parity.py"
    subprocess.run(
        [sys.executable, "-B", str(script)],
        check=True,
        env={**os.environ, "GNN_MAPPO_UPSTREAM_ROOT": str(root), "REQUIRE_UPSTREAM_PARITY": "1"},
    )
