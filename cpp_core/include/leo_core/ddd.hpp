#pragma once
#include "leo_core/types.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <unordered_map>

namespace leo_core {
// Deng et al., TVT 2023, Eqs. 13-14. Each packet preserves its arrival
// distance until departure, even if the satellite moves while queued.
class DddQueues {
    struct Entry {
        SatId source;
        std::uint64_t key{};
        double seconds{};
        bool active{};
    };
    struct Sum { double seconds{}; unsigned count{}; };
    std::unordered_map<unsigned, Entry> entries_;
    std::unordered_map<std::uint64_t, Sum> sums_;
    static std::uint64_t key(SatId node, FlowId flow) {
        return (std::uint64_t{node.value} << 32) | flow.value;
    }
public:
    void arrive(PacketId id, SatId node, FlowId flow, Vec3 a, Vec3 b) {
        auto& e = entries_.try_emplace(id.value, Entry{node}).first->second;
        if (e.active) throw std::logic_error("duplicate DDD arrival");
        e.key = key(node, flow);
        e.seconds = std::hypot(a.x-b.x, a.y-b.y, a.z-b.z) / light_km_per_s;
        e.active = true;
        auto& s = sums_[e.key];
        s.seconds += e.seconds;
        ++s.count;
    }
    void depart(PacketId id, bool terminal = false) {
        auto it = entries_.find(id.value);
        if (it == entries_.end()) return;
        auto& e = it->second;
        if (e.active) {
            auto& s = sums_.at(e.key);
            s.seconds -= e.seconds;
            if (!--s.count) sums_.erase(e.key);
            e.active = false;
        }
        if (terminal) entries_.erase(it);
    }
    double backlog(SatId node, FlowId flow) const {
        auto it = sums_.find(key(node, flow));
        return it == sums_.end() ? 0 : it->second.seconds;
    }
    SatId source(PacketId id) const { return entries_.at(id.value).source; }
};

inline bool grid_rectangle(SatId src, SatId dst, SatId peer, const OrbitConfig& orbit) {
    const auto width = orbit.satellites / orbit.planes;
    auto inside = [](unsigned a, unsigned b, unsigned x, unsigned n, bool wraps) {
        auto delta = [=](unsigned u, unsigned v) {
            const unsigned d = u > v ? u-v : v-u;
            return wraps ? std::min(d,n-d) : d;
        };
        return delta(a,x) + delta(x,b) == delta(a,b);
    };
    return inside(src.value/width, dst.value/width, peer.value/width,
                  orbit.planes, orbit.cross_seam_isl) &&
           inside(src.value%width, dst.value%width, peer.value%width, width, true);
}
} // namespace leo_core
