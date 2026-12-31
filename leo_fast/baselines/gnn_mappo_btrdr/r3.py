"""CPU R3 numerical model. Parameter names identify the synthetic parity inputs."""

from collections import defaultdict
from typing import NamedTuple

import torch
from torch import nn
from torch.distributions import Categorical

from .reference_graph import Graph


def cat(*xs):
    return torch.cat(xs, dim=-1)


def projection(n, h, out, *, bias=True, kaiming=True, scale=1.0):
    layers = nn.Sequential(nn.Linear(n, h, bias=bias), nn.LeakyReLU(0.1), nn.Linear(h, out, bias=bias))
    with torch.no_grad():
        if kaiming:
            for layer in layers[::2]:
                nn.init.kaiming_normal_(layer.weight, a=0.1)
                if bias:
                    layer.bias.zero_()
        layers[-1].weight.mul_(scale)
        if scale != 1 and bias:
            layers[-1].bias.zero_()
    return layers


def total(x, idx, n):
    return x.new_zeros((n, x.size(1))).index_add(0, idx, x)


def mean(x, idx, n):
    counts = total(x.new_ones((len(x), 1)), idx, n)
    return total(x, idx, n) / counts.clamp_min(1), counts


def maximum(x, idx, n):
    result = x.new_zeros((n, x.size(1)))
    return result.scatter_reduce(0, idx[:, None].expand_as(x), x, "amax", include_self=False)


class Pool(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.attn_score = nn.Linear(h, 1, bias=False)
        nn.init.kaiming_normal_(self.attn_score.weight, a=0.1)
        self.res_proj = projection(2 * h, h, h, bias=False, scale=0.2)

    def forward(self, x, idx, n):
        avg, count = mean(x, idx, n)
        multi = count > 1
        if not multi.any():
            return avg
        logits = self.attn_score(x)
        weights = (logits - maximum(logits, idx, n)[idx]).clamp(-60, 0).exp()
        weighted = total(x * weights, idx, n) / total(weights, idx, n).clamp_min(1e-12)
        return avg + multi * self.res_proj(cat(maximum(x, idx, n) - avg, weighted - avg) * multi)


class Encoding(NamedTuple):
    flow: torch.Tensor
    path: torch.Tensor
    edge: torch.Tensor
    demand: torch.Tensor
    share: torch.Tensor
    port: torch.Tensor
    context: torch.Tensor
    share_count: torch.Tensor
    port_count: torch.Tensor
    messages: torch.Tensor


def distinct_peers(g):
    """Count each competing flow once across both endpoints and all alternatives."""
    rel = g.incidence
    demands = list(zip(rel.demand_flow_idx, rel.demand_edge_idx))
    at = defaultdict(list)
    for f, e in demands:
        for t in rel.edge_terminal_idx[e]:
            at[t].append((f, e))
    counts = [
        len(
            {
                other
                for t in rel.edge_terminal_idx[e]
                for other, edge in at[t]
                if edge != e and other != f
            }
        )
        for f, e in demands
    ]
    return g.flow_features.new_tensor(counts).reshape(-1, 1)


class Encoder(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.path_init = projection(18, h, h)
        self.edge_init = projection(18, h, h)
        for letter, width in {
            "f": 20 + h,
            "z": 2 * h + 22,
            "d": h + 24,
            "s": h + 18,
            "c": h + 25,
            "r": 2 * h + 20,
            "p": 3 * h,
        }.items():
            setattr(self, "phi_" + letter, projection(width, h, h))
        for name in ("flow", "demand", "hop"):
            setattr(self, name + "_pool_ext", Pool(h))
        for name in ("path_init", "edge_init", "flow", "demand", "edge_ctx", "path"):
            setattr(self, "norm_" + name, nn.LayerNorm(h))

    def _competition(self, g, z, df, de):
        # Append a count coordinate so the same reductions count message entries.
        ne = len(g.edges)
        nt = len(g.terminal_features)
        x = cat(z, g.edge_features[de])
        unit = x.new_ones((len(x), 1))
        same = cat(self.phi_s(x), unit)
        others = total(same, de, ne)[de] - same
        ns = others[:, -1:]
        share = others[:, :-1] / ns.clamp_min(1)
        term = g.index("edge_terminal_idx").reshape(-1, 2)[de].T.flatten()
        side = cat(2 * de, 2 * de + 1)
        groups, inverse = torch.unique(df.repeat(2) * nt + term, return_inverse=True)
        msg = self.phi_c(cat(x.repeat(2, 1), g.terminal_features[term]))
        packed = cat(msg, unit.repeat(2, 1))

        def by(idx, n):
            return total(packed, idx, n)[idx]

        valid = by(term, nt) - by(side, ne * 2) - by(inverse, len(groups)) + packed
        valid = valid * (valid[:, -1:] > 0)
        combined = valid.reshape(2, len(z), packed.size(1)).sum(0)
        entries = combined[:, -1:]
        return share, combined[:, :-1] / entries.clamp_min(1), ns, distinct_peers(g), entries

    def forward(self, g: Graph):
        owner = g.index("path_owner_flow")
        df, de = g.index("demand_flow_idx"), g.index("demand_edge_idx")
        p, e, d = map(g.index, ("pe_path_idx", "pe_edge_idx", "pe_demand_idx"))
        num_paths = len(g.path_features)
        he = self.norm_edge_init(self.edge_init(g.edge_features))
        hidden = he.shape[-1]
        if num_paths > 0:
            h0 = self.norm_path_init(self.path_init(g.path_features))
            ok = g.path_features[:, 14] > 0.5
            if bool(ok.any()):
                options = self.flow_pool_ext(h0[ok], owner[ok], len(g.flows))
            else:
                options = g.flow_features.new_zeros((len(g.flows), hidden))
        else:
            h0 = g.flow_features.new_zeros((0, hidden))
            options = g.flow_features.new_zeros((len(g.flows), hidden))
        hf = self.norm_flow(self.phi_f(cat(g.flow_features, options)))
        if num_paths > 0 and len(p) > 0:
            incidence = self.phi_z(cat(h0[p], hf[owner[p]], g.edge_features[e], g.pe_features))
            z_cand = self.demand_pool_ext(incidence, d, len(df))
        else:
            z_cand = g.flow_features.new_zeros((len(df), hidden))
        held = self.phi_d(cat(hf[df], g.edge_features[de], g.demand_features))
        z = self.norm_demand(z_cand + held)
        share, port, ns, nc, entries = self._competition(g, z, df, de)
        r = self.norm_edge_ctx(self.phi_r(cat(g.edge_features[de], share, port, ns.log1p(), nc.log1p())))
        if num_paths > 0:
            hops = self.hop_pool_ext(r[d], p, num_paths)
            hp = self.norm_path(h0 + self.phi_p(cat(h0, hf[owner], hops)))
        else:
            hp = g.flow_features.new_zeros((0, hidden))
        return Encoding(hf, hp, he, z, share, port, r, ns, nc, entries)


class PeerResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(13, 1, bias=False)
        self.mlp = projection(13, 16, 1, bias=False, scale=0.0)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.weight[0, [0, 8, 9, 12]] = torch.tensor([-0.3, 0.5, -1.0, 0.8])

    def forward(self, x):
        return (self.linear(x) + self.mlp(x)).squeeze(-1)


class Decision(NamedTuple):
    logits: torch.Tensor
    distribution: Categorical
    regime: int
    routes: int
    choice: int


def decode(probs, start):
    routes = probs[start:]
    if len(routes) and routes.sum() >= probs[:start].max() and routes.sum() > 0:
        return start + int(routes.argmax())
    return int(probs[:start].argmax())


class R3(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        if type(h) is not int or h < 1:
            raise ValueError("positive hidden width required")
        self.actor_encoder = Encoder(h)
        self.critic_encoder = Encoder(h)
        self.actor_flow_norm = nn.LayerNorm(h)
        self.actor_path_norm = nn.LayerNorm(h)
        self.actor_w_flow = nn.Linear(h, h)
        self.actor_w_path = nn.Linear(h, h, bias=False)
        self.actor_score = nn.Linear(h, 1, bias=False)
        self.actor_u_norm = nn.LayerNorm(h, elementwise_affine=False)
        self.actor_post_cand_pool = Pool(h)
        for prefix in ("actor_keep_", "actor_cancel_"):
            setattr(self, prefix + "head", projection(h, h, 1, kaiming=False))
            setattr(self, prefix + "act_proj", projection(4 * h, h, h))
            setattr(self, prefix + "act_norm", nn.LayerNorm(h))
            setattr(self, prefix + "ctx_head", projection(3 * h, h, 1))
            setattr(self, prefix + "uni_scale", nn.Parameter(torch.ones(())))
        self.actor_peer_head = PeerResidual()
        self.actor_hier_route_bias = nn.Parameter(torch.tensor([-3.5, 3.0, 2.0, -2.5, 0.5, -1.0]))
        width = max(16, h // 2)
        self.critic_head = projection(2 * h + 10, h, 1, kaiming=False)
        self.critic_flow_self_head = projection(h, width, 1, kaiming=False, scale=0.2)
        self.critic_path_norm = nn.LayerNorm(h)
        self.critic_dem_norm = nn.LayerNorm(h)
        self.critic_flow_comp_head = projection(2 * h, width, 1, kaiming=False, scale=0.05)
        self.critic_bw_flow_head = projection(4, 16, 1, kaiming=False, scale=0.0)

    def _score(self, f, p):
        u = self.actor_w_flow(self.actor_flow_norm(f)) + self.actor_w_path(self.actor_path_norm(p))
        return self.actor_score(self.actor_u_norm(u).tanh()).flatten()

    def scores(self, g, encoded=None):
        enc = encoded or self.actor_encoder(g)
        f, p, r = enc.flow, enc.path, enc.context
        df = g.index("demand_flow_idx")
        owner = g.index("path_owner_flow")

        def held(column):
            sel = g.demand_features[:, column] > 0.5
            args = r[sel], df[sel], len(f)
            return 0.5 * (mean(*args)[0] + maximum(*args))

        ok = g.path_features[:, 14] > 0.5
        tri = cat(held(0), held(1), self.actor_post_cand_pool(p[ok], owner[ok], len(f)))

        normalized = self.actor_flow_norm(f)

        def fixed(prefix):
            def head(name):
                return getattr(self, prefix + name)

            act = head("act_norm")(head("act_proj")(cat(f, tri)))
            base = head("head")(normalized).flatten()
            return base + head("uni_scale") * self._score(f, act) + head("ctx_head")(tri).flatten()

        return fixed("actor_keep_"), fixed("actor_cancel_"), self._score(f[owner], p)

    def adjust(self, raw, mask, flow, peer):
        if (
            raw.ndim != 1
            or not len(raw)
            or mask.shape != raw.shape
            or mask.dtype != torch.bool
            or not mask[0]
            or peer.shape != (len(raw), 13)
            or not torch.isfinite(peer).all()
            or flow.shape != (20,)
            or not torch.isfinite(flow).all()
            or not torch.isfinite(raw).all()
        ):
            raise ValueError("malformed action inputs")
        target = bool(flow[7] > 0.5)
        start = 1 + int(target)
        if len(raw) < start:
            raise ValueError("missing CANCEL")
        routes = mask.clone()
        routes[:start] = False
        expiring = routes & (peer[:, 5] > 0.5)
        residual = self.actor_peer_head(peer) * mask
        center = (residual * expiring).sum() / expiring.sum().clamp_min(1)
        logits = raw + torch.where(expiring, residual - center, residual)
        if target:
            regime = 3
        elif flow[5] <= 0.5:
            regime = 2
        elif expiring.any():
            regime = 1
        elif (peer[routes, 12] > 1e-4).any():
            regime = 4
        elif (peer[routes, 7] > 1e-4).any():
            regime = 5
        else:
            regime = 0
        count = routes.sum()
        shift = self.actor_hier_route_bias[regime] - count.clamp_min(1).to(raw).log()
        logits = logits + routes * shift
        dist = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
        return Decision(logits, dist, regime, int(count), decode(dist.probs, start))

    def forward(self, g, index, peer, scores=None):
        keep, cancel, route = scores or self.scores(g)
        fixed = (
            torch.stack((keep[index], cancel[index]))
            if g.flows[index].target
            else keep[index : index + 1]
        )
        raw = cat(fixed, route[g.index("path_owner_flow") == index])
        return self.adjust(raw, torch.tensor(g.masks[index], device="cpu"), g.flow_features[index], peer)

    def components(self, g, bandwidth):
        if bandwidth.shape != (len(g.flows), 4) or not torch.isfinite(bandwidth).all():
            raise ValueError("invalid critic bandwidth input")
        enc = self.critic_encoder(g)
        f, p, e = enc.flow, enc.path, enc.edge

        def pool(x):
            return mean(x, torch.zeros(len(x), dtype=torch.long, device="cpu"), 1)[0]

        base = self.critic_head(cat(pool(f), pool(e), g.global_features[None]))

        def context(x, idx, norm):
            if len(x) == 0:
                return f.new_zeros((len(f), f.shape[-1]))
            avg, count = mean(x, idx, len(f))
            return norm(avg) * (count > 0)

        if len(p) > 0:
            ok = g.path_features[:, 14] > 0.5
            paths = context(p[ok], g.index("path_owner_flow")[ok], self.critic_path_norm)
        else:
            paths = f.new_zeros((len(f), f.shape[-1]))
        demands = context(enc.context, g.index("demand_flow_idx"), self.critic_dem_norm)
        return (
            base,
            self.critic_flow_self_head(f),
            self.critic_bw_flow_head(bandwidth),
            self.critic_flow_comp_head(cat(paths, demands)),
        )

    def value(self, g, bandwidth):
        base, own, bw, comp = self.components(g, bandwidth)
        return base.squeeze() + (own + bw + comp).sum()
