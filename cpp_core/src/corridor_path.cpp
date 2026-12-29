#include "leo_core/corridor_path.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>

namespace leo_core {

void CorridorGenerator::validate() const {
    if (!k || k > 64 || hops > corridor_limit ||
        !std::isfinite(edge_penalty) || edge_penalty < 1 ||
        !std::isfinite(node_penalty) || node_penalty < 1)
        throw std::invalid_argument("invalid corridor generator parameters");
}

Direction corridor_port(const Topology& topology, unsigned from, unsigned to) {
    for (auto d : directions)
        if (topology.neighbors(SatId{from})[index(d)] == SatId{to}) return d;
    throw std::invalid_argument("corridor path contains a non-edge");
}

CorridorGraph public_corridor_graph(const Geometry& geometry, const Topology& topology,
                                    GroundPoint site, Time at) {
    if (at < 0 || !std::isfinite(at)) throw std::invalid_argument("invalid corridor time");
    const Time t = std::floor(at * 4) / 4;
    CorridorGraph g(topology.size());
    geometry.positions(t, g.positions);
    for (unsigned u = 0; u < topology.size(); ++u) {
        auto a = g.positions[u];
        const auto look = geometry.ground_look(SatId{u}, site, t, a);
        if (look.visible) g.exits[u] = look.range_km / light_km_per_s;
        for (auto v : topology.neighbors(SatId{u})) {
            if (!v) continue;
            auto r = geometry.available_isl_range(SatId{u}, *v, t, g.positions);
            if (!r) continue;
            auto b = g.positions[v->value];
            const double norm = std::hypot(a.x+b.x, a.y+b.y, a.z+b.z);
            g.edges[u].push_back({v->value, std::max(*r / light_km_per_s, 1e-15),
                                  norm > 0 ? (a.z+b.z)/norm : 0});
        }
        std::ranges::sort(g.edges[u], {}, &CorridorGraph::Edge::to);
    }
    return g;
}

double CorridorGraph::cost(const CorridorPath& p) const {
    if (p.empty()) return infinity;
    double total = 0;
    for (std::size_t j = 1; j < p.size(); ++j) {
        const auto& row = edges.at(p[j-1]);
        auto edge = std::ranges::find(row, p[j], &Edge::to);
        if (edge == row.end()) return infinity;
        total += edge->seconds;
    }
    return total + exits.at(p.back());
}

CorridorPath corridor_hsp(const CorridorGraph& g, unsigned s, unsigned limit) {
    if (limit > corridor_limit || s >= g.edges.size())
        throw std::invalid_argument("corridor HSP bounds");
    const auto n = g.edges.size();
    for (const auto& row : g.edges)
        for (auto e : row)
            if (!(e.seconds > 0) || e.to >= n)
                throw std::invalid_argument("HSP needs positive edges");
    // Unconstrained optimum is a certificate only if it fits the hop budget.
    using Label = std::tuple<double, unsigned, unsigned>;
    std::priority_queue<Label, std::vector<Label>, std::greater<>> queue;
    std::vector<double> dist(n, infinity);
    std::vector<unsigned> depth(n), prev(n);
    dist[s] = 0;
    queue.emplace(0, 0, s);
    Label best{infinity, 0, s};
    while (!queue.empty()) {
        auto [d, h, u] = queue.top();
        queue.pop();
        if (d > std::get<0>(best)) break;
        if (d != dist[u] || depth[u] != h) continue;
        best = std::min(best, Label{d + g.exits[u], h, u});
        for (auto [v, weight, lat] : g.edges[u]) {
            if (!std::isfinite(weight)) continue;
            if (Label{d + weight, h+1, u} < Label{dist[v], depth[v], prev[v]}) {
                dist[v] = d + weight;
                prev[v] = u;
                depth[v] = h+1;
                queue.emplace(dist[v], h+1, v);
            }
        }
    }
    if (!std::isfinite(std::get<0>(best))) return {};
    const bool layered = std::get<1>(best) > limit;
    if (layered) {
        // Exact D_h, two distance rows and one predecessor per layer/vertex.
        best = {g.exits[s], 0, s};
        prev.assign(n * (limit+1), 0);
        dist.assign(n, infinity);
        dist[s] = 0;
        std::vector<double> next(n);
        for (unsigned h = 1; h <= limit; ++h) {
            std::ranges::fill(next, infinity);
            for (unsigned u = 0; u < n; ++u) {
                if (!std::isfinite(dist[u])) continue;
                for (auto e : g.edges[u]) {
                    if (dist[u] + e.seconds < next[e.to]) {
                        next[e.to] = dist[u] + e.seconds;
                        prev[h*n+e.to] = u;
                    }
                }
            }
            for (unsigned v = 0; v < n; ++v)
                best = std::min(best, Label{next[v]+g.exits[v], h, v});
            dist.swap(next);
        }
    }
    auto [cost, h, v] = best;
    if (!std::isfinite(cost)) return {};
    CorridorPath path(h+1);
    for (; h; --h) {
        path[h] = v;
        v = prev[(layered ? h*n : 0)+v];
    }
    path[0] = s;
    return path;
}

namespace {
std::vector<unsigned> distances(const CorridorGraph& g, unsigned s, bool reverse) {
    std::vector<std::vector<unsigned>> adj(g.edges.size());
    std::vector<unsigned> d(adj.size(), corridor_limit+1);
    std::queue<unsigned> q;
    for (unsigned u = 0; u < adj.size(); ++u) {
        for (auto e : g.edges[u])
            adj[reverse ? e.to : u].push_back(reverse ? u : e.to);
        if (reverse ? std::isfinite(g.exits[u]) : u == s) {
            d[u] = 0;
            q.push(u);
        }
    }
    while (!q.empty()) {
        auto u = q.front();
        q.pop();
        for (auto v : adj[u]) if (d[v] > d[u]+1) {
            d[v] = d[u]+1;
            q.push(v);
        }
    }
    return d;
}
} // namespace

CorridorPool corridor_candidates(const CorridorGraph& g, unsigned s, CorridorGenerator cfg) {
    cfg.validate();
    auto shortest = corridor_hsp(g, s, cfg.hops);
    if (shortest.empty()) return {};
    const auto hs = distances(g, s, false), hx = distances(g, s, true);
    auto mid = [&](unsigned u, unsigned v) { return hs[u] >= 3 && hx[v] >= 3; };
    std::set<CorridorPath> pool;
    CorridorPool selected{shortest};
    auto add = [&](CorridorPath p) {
        if (!p.empty() && std::ranges::find(selected, p) == selected.end())
            pool.insert(std::move(p));
    };
    if (cfg.hops) {
        auto tmp = g;
        tmp.edges[s].clear();
        tmp.exits[s] = infinity;
        for (const auto& e : g.edges[s]) {
            auto p = corridor_hsp(tmp, e.to, cfg.hops-1);
            if (!p.empty()) {
                p.insert(p.begin(), s);
                add(std::move(p));
            }
        }
        for (const auto& p : pool) selected.push_back(p);
        pool.clear();
    }
    auto work = g;
    for (auto& row : work.edges) for (auto& e : row) e.seconds = 1;
    for (auto& x : work.exits) if (std::isfinite(x)) x = 0;
    add(corridor_hsp(work, s, cfg.hops));
    for (double bias : {-0.35, 0., 0.35}) {
        auto penalties = g;
        for (auto& row : penalties.edges) for (auto& e : row) e.seconds = 1;
        std::vector<double> nodes(g.edges.size(), 1);
        for (unsigned round = 0; round < 16; ++round) {
            for (unsigned u = 0; u < g.edges.size(); ++u) {
                for (unsigned i = 0; i < g.edges[u].size(); ++i) {
                    auto e = g.edges[u][i];
                    const auto cap = mid(u,e.to) ? 256. : 16.;
                    work.edges[u][i].seconds = (e.seconds + .00005) *
                        (1+bias*e.latitude_sine) *
                        std::min(cap, penalties.edges[u][i].seconds*nodes[e.to]);
                }
            }
            work.exits = g.exits;
            auto p = corridor_hsp(work, s, cfg.hops);
            if (p.size() <= 1) break;
            for (unsigned j = 1; j < p.size(); ++j) {
                auto u = p[j-1], v = p[j];
                for (auto& e : penalties.edges[u]) if (e.to == v)
                    e.seconds = std::min(256., e.seconds * cfg.edge_penalty);
                if (j+1 < p.size()) nodes[v] = std::min(256., nodes[v]*cfg.node_penalty);
            }
            add(std::move(p));
        }
    }
    auto band = [&](const CorridorPath& p) { return std::min(4U, (unsigned(p.size())-1-hx[s])/8); };
    auto overlap = [&](const CorridorPath& p, const CorridorPath& q) {
        for (bool inner : {true, false}) {
            unsigned a = 0, b = 0, both = 0;
            for (unsigned i = 1; i < p.size(); ++i) {
                if (inner && !mid(p[i-1], p[i])) continue;
                ++a;
                for (unsigned j = 1; j < q.size(); ++j)
                    both += p[i-1] == q[j-1] && p[i] == q[j];
            }
            for (unsigned j = 1; j < q.size(); ++j)
                b += !inner || mid(q[j-1],q[j]);
            if (a+b) return double(both)/(a+b-both);
        }
        return 0.;
    };
    while (!pool.empty() && selected.size() < cfg.k) {
        auto best = pool.begin();
        double score = -infinity;
        for (auto it = pool.begin(); it != pool.end(); ++it) {
            bool exit = true, fresh = true;
            double shared = 0;
            unsigned same = 0;
            for (const auto& q : selected) {
                exit &= it->back() != q.back();
                fresh &= band(*it) != band(q);
                same += it->size()>1 && q.size()>1 && (*it)[1]==q[1];
                shared = std::max(shared, overlap(*it, q));
            }
            double value = 1-shared + .15*(exit+fresh) - .10*(it->size()-1)/64;
            if (same >= (selected.size()+2)/2) value -= 2;
            if (value > score) { best = it; score = value; }
        }
        selected.push_back(*best);
        pool.erase(best);
    }
    if (selected.size() > cfg.k) selected.resize(cfg.k);
    return selected;
}

} // namespace leo_core
