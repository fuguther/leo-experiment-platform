#include "leo_core/corridor_forwarding.hpp"

#include <algorithm>

namespace leo_core {

bool CorridorRepair::repair(CorridorPacketState& packet, const Topology& t,
                            const CorridorGraph& graph, unsigned sat, unsigned cell,
                            const CorridorLocal& local, unsigned limit, Time now) {
    using H = CorridorPacketState;
    const unsigned j = packet.wire[H::cursor], n = packet.wire[H::hops];
    if (packet.wire[H::repairs] >= 2 || j > limit || j > n) return false;
    const auto path = packet.reconstruct(t, n);
    if (path[j] != sat) throw std::logic_error("incorrect corridor prefix");
    const std::set<unsigned> visited(path.begin(), path.begin()+j);
    const auto failed = j == n ? 4U : unsigned(index(packet.direction(j)));
    Key key{unsigned(now*4), sat, cell, failed, limit-j, local.failed, local.exit_down};
    auto it = cache_.find(key);
    if (it == cache_.end() || now-it->second.at >= .05) {
        std::erase_if(cache_, [now](const auto& row){ return now-row.second.at >= .05; });
        auto& entry = cache_[key];
        entry.at = now;
        auto g = graph;
        for (auto [u,v] : local.failed)
            std::erase_if(g.edges.at(u), [v](auto e){return e.to == v;});
        if (local.exit_down) g.exits[sat] = infinity;
        for (auto u : visited) {
            g.edges[u].clear();
            g.exits[u] = infinity;
        }
        for (unsigned delta : {2U,4U,8U}) {
            if (j+delta > n || n > limit) continue;
            CorridorPath tail(path.begin()+j+delta, path.end());
            if (!std::isfinite(g.cost(tail))) continue;
            auto join = g;
            std::ranges::fill(join.exits, infinity);
            join.exits[tail.front()] = 0;
            for (unsigned i = 1; i < tail.size(); ++i) join.edges[tail[i]].clear();
            auto p = corridor_hsp(join, sat, limit-j-(tail.size()-1));
            if (p.empty()) continue;
            p.insert(p.end(), tail.begin()+1, tail.end());
            entry.suffixes.push_back(std::move(p));
        }
        auto p = corridor_hsp(g, sat, limit-j);
        if (!p.empty()) entry.suffixes.push_back(std::move(p));
        it = cache_.find(key);
    }
    for (const auto& suffix : it->second.suffixes) {
        if (std::ranges::any_of(suffix, [&](auto u){return visited.contains(u);})) continue;
        packet.install(t, suffix, j);
        packet.wire[H::flags] |= H::repaired;
        ++packet.wire[H::repairs];
        return true;
    }
    return false;
}

} // namespace leo_core
