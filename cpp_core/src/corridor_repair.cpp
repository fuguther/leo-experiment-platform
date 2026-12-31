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
    const auto search_suffixes = [&]() {
        auto g = graph;
        for (auto [u,v] : local.failed)
            std::erase_if(g.edges.at(u), [v](auto e){return e.to == v;});
        if (local.exit_down) g.exits[sat] = infinity;
        for (auto u : visited) {
            g.edges[u].clear();
            g.exits[u] = infinity;
        }
        CorridorPool found;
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
            found.push_back(std::move(p));
        }
        auto p = corridor_hsp(g, sat, limit-j);
        if (!p.empty()) found.push_back(std::move(p));
        return found;
    };

    auto it = cache_.find(key);
    bool searched_this_call = false;
    if (it == cache_.end() || now-it->second.at >= .05) {
        std::erase_if(cache_, [now](const auto& row){ return now-row.second.at >= .05; });
        constexpr std::size_t kMaxCacheEntries = 4096;
        if (cache_.size() >= kMaxCacheEntries && !cache_.contains(key)) {
            cache_.clear();
        }
        auto& entry = cache_[key];
        entry.at = now;
        entry.suffixes = search_suffixes();
        it = cache_.find(key);
        searched_this_call = true;
    }
    auto try_suffixes = [&](const CorridorPool& suffixes) {
        for (const auto& suffix : suffixes) {
            if (std::ranges::any_of(suffix, [&](auto u){return visited.contains(u);})) continue;
            packet.install(t, suffix, j);
            packet.wire[H::flags] |= H::repaired;
            ++packet.wire[H::repairs];
            return true;
        }
        return false;
    };
    if (try_suffixes(it->second.suffixes)) return true;
    if (searched_this_call) return false;

    // Cache hit had only suffixes conflicting with this packet's visited prefix:
    // search deterministically for a loop-free suffix for the actual visited set,
    // and retain up to 8 distinct suffixes in cache for O(1) reuse by subsequent
    // packets sharing this prefix.
    auto fallback = search_suffixes();
    constexpr std::size_t kMaxCachedSuffixes = 8;
    for (const auto& s : fallback) {
        if (it->second.suffixes.size() >= kMaxCachedSuffixes) break;
        if (std::ranges::find(it->second.suffixes, s) == it->second.suffixes.end()) {
            it->second.suffixes.push_back(s);
        }
    }
    return try_suffixes(fallback);
}

} // namespace leo_core
