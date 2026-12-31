"""Offline CPU differential audit. Only the isolated child imports the native package."""

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def fixture():
    # Edge rows: endpoints, distance (km), lifetime, nominal/residual PAT, bandwidth.
    edges = [
        [(0, 0, 3, 0), 300, 4, 0, 4],
        [(0, 1, 3, 1), 500, 50, 0.72, 8],
        [(0, 2, 3, 2), 400, 80, 0.1, 16],
        [(0, 2, 1, 0), 250, 60, 0.4, 6],
        [(1, 1, 3, 3), 350, 75, 0.7, 15],
        [(0, 2, 2, 0), 510, 12, 0.5, 7],
        [(2, 1, 3, 4), 200, 42, 0.9, 10],
        [(0, 0, 3, 6), 130, 25, 0.1, 5],
        [(0, 5, 3, 5), 420, 22, 1.0, 5],
        [(1, 2, 2, 2), 360, 40, 0.6, 8],
    ] + [[(0, i, 3, i), 100 + i, 60, 1 + i / 20, 9] for i in range(7, 14)]
    # Explicit alternative sets include a duplicate, a blocked path and two
    # different edges of the same competitor touching the same physical port.
    return {
        "edges": edges,
        "alternatives": [
            [[0], [2], [3, 4], [5, 6], [8], [7], [2]],
            [[1], [2], [8]],
            [[2], [3, 4], [5, 6], [7], [8]],
            [[2]],
            [],
        ],
        "descriptors": {"1": [0.4, 0.6, 4], "3": [0.35, 0.5, 3], "4": [0.6, 0.3, 5]},
        "scans": [[0.002, 0.4, 6, 0.77, 0.9], [0.4, 0.6, 4, 0.2, 0.51], [1.0, 1.0, 2, 2.0, 3.0]],
        "geo": [[1000000, 0.002], [80000, 0.04], [2300000, 0.0]],
        "times": [[-0.75, 0.3, -0.6], [0.4, -0.1, 0.5], [0.0, 1.25, 0.375]],
        "bootstrap": 0.27,
        "samples": [[[0, 1, -1.3], [1, 1, -0.8]], [[4, 0, 0.0]], [[2, 2, -1.2]]],
        "choices": [[1, 1], [0, 1], [2, 0], [3, 0], [4, 0]],
    }


def _capture(function, *args, **kwargs):
    """Observe intermediates at return from the pinned Python function, without replacing it."""
    state = {}
    code = function.__code__
    previous = sys.getprofile()

    def collect(frame, event, arg):
        if event == "return" and frame.f_code is code:
            state.update(frame.f_locals)

    sys.setprofile(collect)
    try:
        result = function(*args, **kwargs)
    finally:
        sys.setprofile(previous)
    return result, state


def observation(x, native):
    if native:
        from src.core.config import EnvConfig
        from src.core.environment import RoutingEnv
        from src.core.fou_pat import PATDescriptor
        from src.core.models import Edge, Flow, LinkState, LinkStatus, Snapshot
        from src.scenario.geometry import Contact, ContactPlan
        from src.scenario.traffic import ScriptedTraffic
    else:
        from leo_fast.baselines.gnn_mappo_btrdr.reference_types import (
            Descriptor,
            Edge,
            Flow,
            Link,
            Snapshot,
        )
    edges = [Edge(*row[0]) for row in x["edges"]]
    active = {edges[0]: 1}
    used = {**active, edges[1]: 1}
    links, desc, dist, life, pat, bw = {}, {}, {}, {}, {}, {}
    for i, (e, (_, km, ttl, delay, rate)) in enumerate(zip(edges, x["edges"])):
        dist[e], life[e], pat[e], bw[e] = km * 1000.0, ttl, delay, rate
        status = {0: "ACTIVE", 1: "PAT"}.get(i, "OFF")
        spec = x["descriptors"].get(str(i))
        if spec:
            desc[e] = PATDescriptor(*spec, 10, 0.0002) if native else Descriptor(*spec)
        if native:
            links[e] = LinkState(e, LinkStatus(status), delay if i == 1 else 0.0)
        else:
            links[e] = Link(
                dist[e], ttl, status, delay, 0.2 if i == 1 else 0.0, desc.get(e), 0.001, bandwidth=rate
            )
    flows = {}
    paths = {}
    for i, options in enumerate(x["alternatives"]):
        paths[i] = [tuple(edges[j] for j in p) for p in options]
        service = (edges[0],) if i == 0 else ()
        target = (edges[1],) if i == 1 else ()
        if native:
            flows[i] = Flow(i, 0, 3, 0, 120, 100, 10, service or None, target or None, i in (0, 2))
        else:
            flows[i] = Flow(
                i,
                0,
                3,
                120,
                100,
                10,
                served=i in (0, 2),
                service=service,
                target=target,
                candidates=paths[i],
            )
    if not native:
        return Snapshot(
            links, tuple(flows.values()), slots=1, phases=(0.2, 0.4, 0.5), active=active, used=used
        ), None
    env = RoutingEnv(
        EnvConfig(channel_slots=1, allow_rejection=False, link_bandwidth_profile={"edge_overrides": bw}),
        ContactPlan((0, 1, 2, 3), tuple(Contact(e, dist[e]) for e in edges)),
        ScriptedTraffic(),
    )
    snap = Snapshot(
        0.0,
        0,
        links,
        flows,
        paths,
        dict.fromkeys(edges, True),
        life,
        300.0,
        0.2,
        distance_m=dist,
        exogenous_phases=(0.4, 0.5),
        pat_duration_s=pat,
        active_slots=active,
        occupied_slots=used,
        channel_slots=1,
        pat_elapsed_s={edges[1]: 0.2},
        angular_rate_rad_s=dict.fromkeys(edges, 0.001),
        pat_descriptors=desc,
        relay_processing_s=0.005,
    )
    return snap, env


def physics(out, x, s, native):
    edges = list(s.links)
    if native:
        from src.core import btrdr_candidates as b
        from src.core.fou_pat import FOUPATModel, PATDescriptor
    else:
        from leo_fast.baselines.gnn_mappo_btrdr import btrdr as b
        from leo_fast.baselines.gnn_mappo_btrdr import pat_features as pat
        from leo_fast.baselines.gnn_mappo_btrdr.reference_types import Descriptor
    for fast in (False, True):
        for look in (False, True):
            key = f"search/{fast}/{look}"
            if native:
                result, local = _capture(
                    b.btrdr_candidate_snapshot,
                    s,
                    max_hops=24,
                    fast_mode=fast,
                    use_lookahead=look,
                    use_cpp=False,
                )
                paths = result.candidates
                weights = local["costs"]
            else:
                result = b.candidates(s, fast=fast, lookahead=look)
                paths = {f.id: f.candidates for f in result.flows}
                weights = b.costs(s, look)
            if not look:
                # The same observations with permuted future lifetimes must rank identically.
                if native:
                    alt = replace(
                        s, future_lifetime=dict(zip(edges, reversed(list(s.future_lifetime.values()))))
                    )
                    again = b.btrdr_candidate_snapshot(
                        alt, max_hops=24, fast_mode=fast, use_lookahead=False, use_cpp=False
                    ).candidates
                else:
                    alt = replace(
                        s,
                        links={
                            e: replace(s.links[e], life=s.links[rev].life)
                            for e, rev in zip(edges, reversed(edges))
                        },
                    )
                    again = {
                        f.id: f.candidates for f in b.candidates(alt, fast=fast, lookahead=False).flows
                    }
                if again != paths:
                    raise AssertionError("future lifetime influenced no-lookahead ranking")
            out[key + "/cost"] = np.array([weights[e] for e in edges])
            for i, routes in paths.items():
                out[key + f"/paths/{i}"] = json.dumps([[edges.index(e) for e in p] for p in routes])
                out[key + f"/scores/{i}"] = [
                    sum(weights[e][0] for e in p) + max(weights[e][1] for e in p)
                    if native
                    else b.score(p, weights)
                    for p in routes
                ]
    for i, (p, t, n, age, window) in enumerate(x["scans"]):
        out[f"pat/scan{i}"] = (
            PATDescriptor(p, t, n, 10, 0.0002).conditional_stats(age, window)
            if native
            else pat.conditional_stats(Descriptor(p, t, n), age, window)
        )
    for i, args in enumerate(x["geo"]):
        if native:
            d = FOUPATModel().descriptor(*args)
            row = d.scan_success_prob, d.scan_fail_s, d.max_scans
        else:
            d = pat.fou_descriptor(*args)
            row = d.p, d.period, d.scans
        out[f"pat/geo{i}"] = row
    for look in (False, True):
        for group in ((1,), (3, 4), (0,), (5, 6)):
            path = tuple(edges[i] for i in group)
            if native:
                r = b.path_readiness_features(s, path, use_lookahead=look)
                row = [r[k] for k in ("min_lifetime_s", "ready_prob", "expected_ready_s", "p90_ready_s")]
                hold = b.expected_reservation_s(s, path, 1.3, s.horizon, use_lookahead=look)
            else:
                row = pat.readiness(s, path, look)
                hold = pat.reservation(s, path, 1.3, look)
            out[f"readiness/{look}/{group}"] = [*row, hold]


def graph_checks(out, x, s, env):
    native = env is not None
    if native:
        from src.learning.peer_opportunity import (
            compute_critic_bw_flow_features,
            compute_peer_opp_features,
        )
        from src.learning.resource_graph import build_hetero_graph
    else:
        from leo_fast.baselines.gnn_mappo_btrdr.peer import (
            critic_bandwidth,
            peer_features,
        )
        from leo_fast.baselines.gnn_mappo_btrdr.reference_graph import (
            build_graph,
            preview,
        )
    edges = list(s.links)

    def path(p):
        return [edges.index(e) for e in p or ()]

    for look in (False, True):
        g = (
            build_hetero_graph(s, use_lookahead=look, compact_edges=not look)
            if native
            else build_graph(s, lookahead=look, compact=not look)
        )
        for name in ["flow", "path", "edge", "terminal", "demand", "pe", "global"]:
            out[f"graph/{look}/{name}"] = getattr(g, name + "_features")
        for name in [
            "path_owner_flow",
            "path_action_slot",
            "pe_path_idx",
            "pe_edge_idx",
            "pe_demand_idx",
            "demand_flow_idx",
            "demand_edge_idx",
            "edge_terminal_idx",
        ]:
            out[f"indices/{look}/{name}"] = getattr(g, name) if native else g.index(name)
        out[f"indices/{look}/edges"] = [
            edges.index(e) for e in (g.physical_edges if native else g.edges)
        ]
        peers, masks = [], []
        for i, actions in enumerate(g.actions):
            if native:
                mask = env.can_preview_actions(s, i, actions)
                features = compute_peer_opp_features(
                    env, s, i, actions, mask, out_dim=13, use_lookahead=look
                )
                ids = [path(a.path) if a.path else a.kind.value for a in actions]
            else:
                mask = g.masks[i]
                features = peer_features(s, g, i, lookahead=look)
                ids = [path(a) if isinstance(a, tuple) else a for a in actions]
            out[f"indices/{look}/actions{i}"] = json.dumps(ids)
            out[f"indices/{look}/mask{i}"] = mask
            out[f"peer/{look}/{i}"] = features
            masks.append(torch.tensor(mask))
            peers.append(features)
    bw = compute_critic_bw_flow_features(env, s, g.flow_ids) if native else critic_bandwidth(s, g)
    out["peer/bw"] = bw
    if native:
        g.critic_bw_flow_features = bw
    for i, j in x["choices"]:
        actions = g.actions[i]
        if native:
            valid = env.can_preview_actions(s, i, actions)
            s = env.preview_action(s, i, actions[j])
            s.candidates.pop(i, None)
            used = s.occupied_slots
            plan = [(path(f.service_path), path(f.target_path)) for f in s.flows.values()]
        else:
            valid = build_graph(s).masks[i]
            s = preview(s, s.flows[i], actions[j])
            used = s.used
            plan = [(path(f.service), path(f.target)) for f in s.flows]
        out[f"preview/mask{i}"] = valid
        out[f"preview/slots{i}"] = [used.get(e, 0) for e in edges]
        out[f"preview/plan{i}"] = json.dumps(plan)
    return g, masks, peers, bw


def network(out, m, g, masks, peers, bw, native):
    if native:
        from src.learning.hetero_mappo import apply_peer_and_hierarchical_logits
        from src.learning.mappo_trainer import _select_action_index

        _, state = _capture(m.actor_encoder.encode_with_demand_ctx, g)
        fields = (
            "h_flow h_path h_edge z_demand m_share m_port demand_edge_ctx n_share n_port total_port_cnt"
        )
        enc = [state[name] for name in fields.split()]
        scores = m.score_all_actions(g)[:3]
        owner = g.path_owner_flow
        parts = []

        def record(module, args, result):
            parts.append(result)

        hooks = [
            head.register_forward_hook(record)
            for head in (
                m.critic_head,
                m.critic_flow_self_head,
                m.critic_bw_flow_head,
                m.critic_flow_comp_head,
            )
        ]
        value = m.value(g)
        for hook in hooks:
            hook.remove()
    else:
        enc = m.actor_encoder(g)
        scores = m.scores(g, enc)
        owner = g.index("path_owner_flow")
        parts = m.components(g, bw)
        value = m.value(g, bw)
    for key, v in zip(
        [
            "flow",
            "path",
            "edge",
            "demand",
            "share",
            "port",
            "context",
            "share_count",
            "port_count",
            "messages",
        ],
        enc,
        strict=True,
    ):
        out["encoder/" + key] = v
    for key, v in zip(("keep", "cancel", "route"), scores, strict=True):
        out["actor/" + key] = v
    out["critic/value"] = value.reshape(())
    for key, v in zip(("base", "self", "bandwidth", "competition"), parts, strict=True):
        out["critic/" + key] = v

    def check(key, raw, mask, features, peer):
        if native:
            cancel = bool(features[7])
            logits, state = _capture(
                apply_peer_and_hierarchical_logits, m, raw, mask, cancel, features, peer
            )
            dist = torch.distributions.Categorical(logits=logits.masked_fill(~mask, -torch.inf))
            action = _select_action_index(
                torch.distributions.Categorical(probs=dist.probs.detach()),
                deterministic=True,
                enable_hierarchical_head=True,
                has_cancel=cancel,
            )
            regime = int(state["regime"].item())
            count = int(state["valid_route_mask"].sum())
        else:
            logits, dist, regime, count, action = m.adjust(raw, mask, features, peer)
        out["hierarchy/" + key] = [regime, count, int(action)]
        out["actor/logits" + key] = logits
        out["actor/prob" + key] = dist.probs
        out["actor/logp" + key] = dist.logits[mask]
        out["actor/entropy" + key] = dist.entropy()

    for i, (mask, peer) in enumerate(zip(masks, peers)):
        fixed = [head[i : i + 1] for head in scores[: 1 + int(g.flow_features[i, 7])]]
        check(str(i), torch.cat([*fixed, scores[2][owner == i]]), mask, g.flow_features[i], peer)
        distribution = (
            m.masked_distribution(g, i, mask, peer_opp_features=peer)
            if native
            else m(g, i, peer, scores).distribution
        )
        out[f"actor/forward{i}"] = distribution.probs
    for regime in range(6):
        f = torch.zeros(20)
        f[5] = regime != 2
        f[7] = regime == 3
        peer = torch.zeros(5, 13)
        for col, flag in ((5, regime in (1, 2, 3)), (12, regime in (1, 4)), (7, regime in (4, 5))):
            peer[2:, col] = float(flag)
        peer[-1, :] = 1
        check(f"r{regime}", torch.linspace(-0.3, 0.7, 5), torch.tensor([True] * 4 + [False]), f, peer)


def update(out, x, m, g, masks, peers, bw, native):
    rewards, values, dt = torch.tensor(x["times"]).unbind()
    boot = x["bootstrap"]
    if native:
        from src.learning.mappo_trainer import (
            FlowSample,
            TrainConfig,
            split_actor_critic_params,
        )
        from src.learning.parallel_trainer import (
            _actor_groups,
            update_mappo_from_rollouts,
        )
        from src.learning.physical_time_gae import Rollout, continuous_time_gae

        actor, critic = split_actor_critic_params(m)
        groups = _actor_groups(m, actor, 1.0, peer_head_lr_scale=3.0)
        for group in groups:
            group["lr"] = 0.0005 * group["lr_scale"]
        (adv, target), info = _capture(
            continuous_time_gae, rewards, values, dt, boot, 0.01, gae_decay_rate=0.05
        )
        discount, delta, trace = [info[k] for k in ("discounts", "deltas", "trace_factors")]
    else:
        from leo_fast.baselines.gnn_mappo_btrdr import physical_ppo as ppo

        actor = [v for k, v in m.named_parameters() if k.startswith("actor_")]
        critic = [v for k, v in m.named_parameters() if k.startswith("critic_")]
        groups = [
            {
                "params": [
                    p
                    for k, p in m.named_parameters()
                    if k.startswith("actor_") and k.startswith("actor_peer_head.") == peer
                ],
                "lr": rate,
            }
            for peer, rate in [(False, 0.0005), (True, 0.0015)]
        ]
        (adv, target), info = _capture(ppo.physical_gae, rewards, values, dt, boot)
        discount, delta, trace = [info[k] for k in ("discount", "delta", "trace")]
    out.update(
        {
            "gae/adv": adv,
            "gae/target": target,
            "gae/discount": discount,
            "gae/delta": delta,
            "gae/trace": trace,
        }
    )

    # A post-accumulation copy preserves the final gradient before norm clipping.
    def snapshot_gradient(param, *, key):
        out["raw_gradient/" + key] = param.grad.detach().clone()

    handles = [
        param.register_post_accumulate_grad_hook(partial(snapshot_gradient, key=name))
        for name, param in m.named_parameters()
    ]
    ao = torch.optim.Adam(groups)
    co = torch.optim.Adam(critic, lr=0.002)
    if native:
        samples = [
            [FlowSample(i, g, i, masks[i], j, old, peer_opp_features=peers[i]) for i, j, old in event]
            for event in x["samples"]
        ]
        rollout = Rollout(
            graphs=[g] * len(dt),
            rewards=rewards.tolist(),
            values=values.tolist(),
            durations=dt.tolist(),
            bootstrap_value=boot,
            flow_samples=samples,
        )
        config = TrainConfig(
            arch="r3_hetero",
            hidden_dim=64,
            epochs=1,
            device="cpu",
            use_amp_bf16=False,
            gae_decay_rate=0.05,
            advantage_mode="pooled",
            actor_equal_active_event_weight=True,
            entropy_coefficient=0.0004,
            max_grad_norm=2.0,
            clip_mode="per_flow",
        )
        # Check packed reductions separately from the fixed-order Adam step.
        packed = deepcopy(m)
        pa, pc = split_actor_critic_params(packed)
        _, state = _capture(
            update_mappo_from_rollouts,
            packed,
            torch.optim.Adam(pa),
            torch.optim.Adam(pc),
            pa,
            pc,
            [rollout],
            config,
            chunk_size=32,
        )
        update_mappo_from_rollouts(
            m, ao, co, actor, critic, [rollout], config, chunk_size=1, coalesce_minibatches=False
        )
        ranges, norm, scaled, denom, ratio, entropy, loss, vloss = [
            state[k]
            for k in [
                "active_event_ranges",
                "base_event_advantages",
                "actor_advantages",
                "mb_denom",
                "ratio",
                "ents",
                "mb_loss_term",
                "mb_v_loss",
            ]
        ]
        terms = torch.minimum(ratio * state["adv"], state["clipped"] * state["adv"])
        loss = loss / denom
        vloss = vloss * 0.5
    else:
        norm = ppo.normalize(adv)
        active = [[row for row in event if masks[row[0]].sum() > 1] for event in x["samples"]]
        ranges, scaled, weights = ppo.event_weights(norm, list(map(len, active)))
        vterms = []
        for y in target:
            v = ppo.critic_loss(m.value(g, bw).reshape(1), y.reshape(1)) / len(dt)
            v.backward()
            vterms.append(v.detach())
        vloss = sum(vterms)
        torch.nn.utils.clip_grad_norm_(critic, 2.0, error_if_nonfinite=True)
        co.step()
        new, old, ent = [], [], []
        for event in active:
            for i, j, lp in event:
                decision = m(g, i, peers[i])
                raw = decision.logits.masked_fill(~masks[i], -torch.inf).unsqueeze(0)
                logp = (raw - raw.logsumexp(dim=-1, keepdim=True))[0]
                new.append(logp[j])
                old.append(lp)
                ent.append(-(logp.exp() * logp.masked_fill(~masks[i], 0.0)).sum())
                term = ppo.surrogate(
                    new[-1][None],
                    torch.tensor([lp]),
                    ent[-1][None],
                    weights[len(new) - 1 : len(new)],
                    events=len(dt),
                    active=1,
                )
                term.loss.backward()
        entropy = torch.stack(ent)
        loss, ratio, terms, denom = ppo.surrogate(
            torch.stack(new), torch.tensor(old), entropy, weights, events=len(dt), active=len(old)
        )
        torch.nn.utils.clip_grad_norm_(actor, 2.0, error_if_nonfinite=True)
        ao.step()
    out.update(
        {
            "ppo/ranges": ranges,
            "ppo/normalized": norm,
            "ppo/scaled": scaled,
            "ppo/denominator": denom,
            "ppo/ratio": ratio,
            "ppo/entropy": entropy,
            "ppo/terms": terms,
            "ppo/loss": loss,
            "ppo/critic": vloss,
        }
    )
    for handle in handles:
        handle.remove()
    for name, param in m.named_parameters():
        if param.grad is not None:
            out["gradient/" + name] = param.grad
            optimizer = ao if name.startswith("actor_") else co
            for k, v in optimizer.state[param].items():
                out["adam/" + k + "/" + name] = v
        out["parameter/" + name] = param


def evaluate(x, m, native):
    out = {}
    s, env = observation(x, native)
    physics(out, x, s, native)
    graph = graph_checks(out, x, s, env)
    network(out, m, *graph, native)
    update(out, x, m, *graph, native)
    return {k: v.detach().numpy() if torch.is_tensor(v) else np.asarray(v) for k, v in out.items()}


def child(folder):
    sys.path.insert(0, str(Path.cwd()))
    from src.core.btrdr_candidates import has_cpp_btrdr
    from src.core.fou_pat import has_cpp_pat
    from src.learning.hetero_mappo import HeteroFlowActorCritic, has_cpp_r3_actor
    from src.learning.resource_graph import has_cpp_graph

    print(
        json.dumps(
            {
                "compiled_available": {
                    "btrdr": has_cpp_btrdr(),
                    "pat": has_cpp_pat(),
                    "graph": has_cpp_graph(),
                    "actor": has_cpp_r3_actor(),
                }
            }
        )
    )
    profile = json.loads((folder / "fixture.json").read_text())
    config = profile["training"]
    names = "hidden_dim enable_peer_opp_head peer_opp_dim peer_opp_bw_prior_scale center_expiring_peer_opp enable_hierarchical_head hier_route_bias_init enable_critic_bw_head"
    model = HeteroFlowActorCritic(**{k: config[k] for k in names.split()}).cpu()
    with np.load(folder / "synthetic.npz", allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data}, strict=True)
    np.savez(folder / "native.npz", **evaluate(profile, model, True))


def verify(root):
    from leo_fast.baselines.gnn_mappo_btrdr.manifest import (
        PROFILE,
        PROFILE_SHA256,
        UPSTREAM_SHA,
    )

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if (
        Path(git("rev-parse", "--show-toplevel")).resolve() != root
        or git("rev-parse", "HEAD") != UPSTREAM_SHA
    ):
        raise RuntimeError("wrong upstream checkout or commit")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("upstream tracked changes")
    if git("ls-files", "--others", "--", "src/*.py", "src/**/*.py"):
        raise RuntimeError("untracked source in native package")
    raw = (root / PROFILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROFILE_SHA256:
        raise RuntimeError("profile digest mismatch")
    return json.loads(raw)["training"]


def compare(actual, expected):
    if actual.keys() != set(expected.files):
        raise AssertionError(f"output schema differs: {actual.keys() ^ set(expected.files)}")
    errors = {}
    failures = []
    for name, a in actual.items():
        b = expected[name]
        group = name.split("/")[0]
        if a.shape != b.shape:
            raise AssertionError(f"{name}: {a.shape} != {b.shape}")
        if a.dtype.kind != "f" or group == "indices" or name.endswith(("count", "messages")):
            np.testing.assert_array_equal(a, b, err_msg=name)
            errors.setdefault(group, 0.0)
            continue
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError(f"nonfinite {name}")
        error = float(np.max(np.abs(a.astype(float) - b), initial=0.0))
        errors[group] = max(errors.get(group, 0.0), error)
        atol = {
            "pat": 1e-10,
            "search": 1e-10,
            "readiness": 1e-9,
            "graph": 1e-6,
            "peer": 1e-6,
            "gae": 1e-6,
        }.get(group, 1e-5)
        rtol = {"gradient": 1e-4, "raw_gradient": 1e-4, "readiness": 1e-9}.get(group, 0.0)
        if not np.allclose(a, b, atol=atol, rtol=rtol):
            failures.append((name, error))
    print(json.dumps({"max_abs": errors, "arrays": len(actual)}, sort_keys=True), flush=True)
    if failures:
        raise AssertionError(f"parity errors {failures[:10]}")


def audit(root):
    from leo_fast.baselines.gnn_mappo_btrdr.manifest import PROFILE_SHA256, UPSTREAM_SHA
    from leo_fast.baselines.gnn_mappo_btrdr.r3 import R3

    config = verify(root)
    print(
        json.dumps(
            {"sha": UPSTREAM_SHA, "profile": PROFILE_SHA256, "device": "cpu", "backend": "python"}
        ),
        flush=True,
    )
    model = R3().cpu()
    # Independent generated input, including nonzero residual and bandwidth outputs.
    with torch.no_grad():
        for layer in (model.actor_peer_head.mlp[-1], model.critic_bw_flow_head[-1]):
            layer.weight.normal_(std=0.08)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        data = folder / "fixture.json"
        data.write_text(json.dumps(dict(fixture(), training=config), allow_nan=False))
        np.savez(folder / "synthetic.npz", **{k: v.numpy() for k, v in model.state_dict().items()})
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            LEO_DISABLE_CPP_ACTOR="1",
            LEO_DISABLE_CPP_PAT="1",
            LEO_DISABLE_CPP_GRAPH="1",
        )
        subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--child", tmp],
            check=True,
            cwd=root,
            env=env,
        )
        verify(root)
        actual = evaluate(json.loads(data.read_text()), model, False)
        with np.load(folder / "native.npz", allow_pickle=False) as expected:
            compare(actual, expected)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(7)
    if sys.argv[1:2] == ["--child"]:
        child(Path(sys.argv[2]))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        directory = os.environ.get("GNN_MAPPO_UPSTREAM_ROOT", "").strip()
        if not directory:
            if os.environ.get("REQUIRE_UPSTREAM_PARITY") == "1":
                raise FileNotFoundError("REQUIRE_UPSTREAM_PARITY=1 requires explicit GNN_MAPPO_UPSTREAM_ROOT")
            print("SKIP unset GNN_MAPPO_UPSTREAM_ROOT")
        elif not Path(directory).exists() and os.environ.get("REQUIRE_UPSTREAM_PARITY") != "1":
            print("SKIP missing upstream checkout")
        else:
            audit(Path(directory).resolve(strict=True))
