#pragma once

#include "leo_core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace leo_core {

// Immutable, sparse one-hop payload. A complete snapshot supersedes the
// preceding one, so an absent flow in a fresh snapshot has zero backlog.
struct DddReport {
    std::unordered_map<unsigned, float> seconds{};

    [[nodiscard]] Bits wire_bits() const {
        // Record count, then 32-bit flow ID and 32-bit DDD per entry.
        return 32 + static_cast<Bits>(seconds.size()) * 64;
    }

    [[nodiscard]] double get(FlowId flow) const {
        const auto it = seconds.find(flow.value);
        return it == seconds.end() ? 0.0 : static_cast<double>(it->second);
    }
};
using DddSnapshot = std::shared_ptr<const DddReport>;

// Deng et al., TVT 2023, Eqs. 13-14. Each packet preserves its arrival
// distance until departure, even if the satellite moves while queued.
class DddQueues {
    struct Entry {
        SatId source{};
        std::uint64_t key{};
        double seconds{};
        bool active{};
    };
    struct Sum {
        double seconds{};
        unsigned count{};
    };
    std::unordered_map<unsigned, Entry> entries_;
    std::unordered_map<unsigned, std::unordered_map<unsigned, Sum>> sums_;

    static std::uint64_t key(SatId node, FlowId flow) {
        return (static_cast<std::uint64_t>(node.value) << 32U) | flow.value;
    }

public:
    void arrive(PacketId id, SatId node, FlowId flow, Vec3 a, Vec3 b) {
        auto& entry = entries_.try_emplace(id.value, Entry{node, 0, 0.0, false})
                          .first->second;
        if (entry.active) {
            throw std::logic_error("duplicate DDD arrival");
        }
        entry.key = key(node, flow);
        entry.seconds =
            std::hypot(a.x - b.x, a.y - b.y, a.z - b.z) / light_km_per_s;
        entry.active = true;
        auto& sum = sums_[node.value][flow.value];
        sum.seconds += entry.seconds;
        ++sum.count;
    }

    void depart(PacketId id, bool terminal = false) {
        const auto it = entries_.find(id.value);
        if (it == entries_.end()) {
            return;
        }
        auto& entry = it->second;
        if (entry.active) {
            auto& flows = sums_.at(static_cast<unsigned>(entry.key >> 32U));
            const auto flow = static_cast<unsigned>(entry.key);
            auto& sum = flows.at(flow);
            sum.seconds -= entry.seconds;
            if (!--sum.count) {
                flows.erase(flow);
            }
            entry.active = false;
        }
        if (terminal) {
            entries_.erase(it);
        }
    }

    [[nodiscard]] bool contains(PacketId id) const {
        return entries_.find(id.value) != entries_.end();
    }

    [[nodiscard]] double backlog(SatId node, FlowId flow) const {
        const auto origin = sums_.find(node.value);
        if (origin == sums_.end()) {
            return 0.0;
        }
        const auto it = origin->second.find(flow.value);
        return it == origin->second.end() ? 0.0
                                          : static_cast<double>(it->second.seconds);
    }

    [[nodiscard]] DddSnapshot snapshot(SatId node) const {
        auto report = std::make_shared<DddReport>();
        const auto origin = sums_.find(node.value);
        if (origin != sums_.end()) {
            for (const auto& [flow, sum] : origin->second) {
                report->seconds.emplace(
                    flow, static_cast<float>(std::max(0.0, sum.seconds)));
            }
        }
        return report;
    }

    [[nodiscard]] SatId source(PacketId id) const {
        return entries_.at(id.value).source;
    }
};

// True when peer lies in the rectangular grid span between src and dst.
inline bool grid_rectangle(SatId src, SatId dst, SatId peer,
                           const OrbitConfig& orbit) {
    if (orbit.planes == 0U || orbit.satellites % orbit.planes != 0U) {
        return false;
    }
    const std::uint32_t width = orbit.satellites / orbit.planes;
    auto inside = [](unsigned a, unsigned b, unsigned x, unsigned n,
                     bool wraps) {
        auto delta = [=](unsigned u, unsigned v) {
            const unsigned d = u > v ? u - v : v - u;
            return wraps ? std::min(d, n - d) : d;
        };
        return delta(a, x) + delta(x, b) == delta(a, b);
    };
    return inside(src.value / width, dst.value / width, peer.value / width,
                  orbit.planes, orbit.cross_seam_isl) &&
           inside(src.value % width, dst.value % width, peer.value % width,
                  width, true);
}

} // namespace leo_core
