#pragma once
#include "leo_core/routing.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace leo_core {
using Ports = std::array<double, 4>;

// Eq. 23 and Algorithm 1. Missing paths have infinite length.
inline Ports brace_split(const Ports& hops, const Ports& load, const SimConfig& cfg,
                         bool floor = true) {
    Ports w{}, idle{};
    const double best = *std::min_element(hops.begin(), hops.end());
    if (!std::isfinite(best)) return w;
    const double share = 1.0 / std::count(hops.begin(), hops.end(), best);
    double mass = 0;
    for (unsigned i = 0; i < 4; ++i) {
        if (std::isfinite(hops[i]) && (best != 1 || hops[i] == 1) &&
            load[i] < cfg.brace_a1) {
            idle[i] = std::exp(best - hops[i]);
            mass += idle[i];
        }
    }
    double removed = 0;
    for (unsigned i = 0; i < 4; ++i) {
        if (hops[i] != best) continue;
        const double fraction = !mass || load[i] < cfg.brace_a1 ? 0 :
            (load[i] < cfg.brace_a2 ? cfg.brace_chi1 : cfg.brace_chi2);
        removed += share * fraction;
        w[i] = share * (1 - fraction);
    }
    double total = 0;
    for (unsigned i = 0; i < 4; ++i) {
        if (!std::isfinite(hops[i]) || (best == 1 && hops[i] != 1)) continue;
        if (mass) w[i] += removed * idle[i] / mass;
        if (floor) w[i] += cfg.brace_epsilon;
        total += w[i];
    }
    for (double& x : w) x /= total;
    return w;
}

struct QueueIntegral {
    double last{}, area{}, mean{};
    void advance(double t, double occupancy) {
        area += (t - last) * occupancy;
        last = t;
    }
    void close(double t, double occupancy, double period) {
        advance(t, occupancy);
        mean = area / period;
        area = 0;
    }
};

// All sources see the same frozen directed graph and previous-period queues.
// Destination BFS is lazy, but never reads live state within an epoch.
struct BraceEpoch {
    std::vector<std::array<QueueIntegral, 4>> queues;
    std::vector<Neighbors> next;
    std::vector<std::vector<unsigned>> incoming;
    std::unordered_map<unsigned, std::vector<double>> rows;
    std::unordered_map<unsigned, std::vector<SatId>> visited;
    std::uint64_t tick{};

    void reset(unsigned n) {
        queues.resize(n);
        next.assign(n, {});
        incoming.resize(n);
        for (auto& v : incoming) v.clear();
        rows.clear();
    }
    void connect(unsigned u, unsigned i, SatId v) {
        next[u][i] = v;
        incoming[v.value].push_back(u);
    }
    Ports weights(unsigned src, unsigned dst, const SimConfig& cfg, bool floor,
                  Ports* hop_costs = nullptr) {
        auto [row, fresh] = rows.try_emplace(dst);
        auto& h = row->second;
        if (fresh) {
            h.assign(next.size(), infinity);
            h.at(dst) = 0;
            std::vector<unsigned> q{dst};
            for (std::size_t i = 0; i < q.size(); ++i) {
                for (auto u : incoming[q[i]]) {
                    if (std::isfinite(h[u])) continue;
                    h[u] = h[q[i]] + 1;
                    q.push_back(u);
                }
            }
        }
        Ports paths{}, load{};
        paths.fill(infinity);
        for (unsigned i = 0; i < 4; ++i) {
            if (!next[src][i]) continue;
            const unsigned v = next[src][i]->value;
            if (!std::isfinite(h[v])) continue;
            paths[i] = 1 + h[v];
            if (v == dst) continue;
            load[i] = infinity;
            for (unsigned j = 0; j < 4; ++j) {
                auto x = next[v][j];
                if (x && h[x->value] + 1 == h[v])
                    load[i] = std::min(load[i], queues[v][j].mean);
            }
        }
        if (hop_costs) *hop_costs = paths;
        return brace_split(paths, load, cfg, floor);
    }
};
} // namespace leo_core
