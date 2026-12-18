#pragma once

#include "leo_core/routing.hpp"

namespace leo_core {

// Per-satellite fixed slots. Only a packet's immediate sender receives feedback.
class DeadEndCache {
public:
    DeadEndCache(std::size_t satellites, const SimConfig& config);
    bool observe(const RouteView& route, Vec3 here, const std::array<Vec3, 4>& peers);
    std::array<float, 5> penalties(SatId sat, CellId dst, Time now);
    [[nodiscard]] bool is_marked(SatId sat, CellId dst, std::size_t dir, Time now) const;

private:
    struct Slot {
        CellId dst{};
        std::size_t dir{};
        Time expiry{};
        std::uint64_t used{};
    };
    std::vector<std::vector<Slot>> tables_;
    std::vector<Time> max_expiry_;
    std::uint64_t clock_{};
    Time ttl_;
    float penalty_;
    double score(SatId sat, CellId dst, std::size_t dir, Time now);
};

} // namespace leo_core
