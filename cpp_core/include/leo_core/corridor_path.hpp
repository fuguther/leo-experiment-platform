#pragma once

#include "leo_core/geometry.hpp"
#include "leo_core/routing.hpp"

namespace leo_core {

using CorridorPath = std::vector<std::uint32_t>;
using CorridorPool = std::vector<CorridorPath>;
inline constexpr unsigned corridor_limit = 64;

struct CorridorGenerator {
    unsigned k = 12;
    double edge_penalty = 10;
    double node_penalty = 2;
    unsigned hops = corridor_limit;
    void validate() const;
};

// Destination-specific public snapshot. No access to Kernel or its live state.
struct CorridorGraph {
    struct Edge {
        std::uint32_t to;
        double seconds;
        double latitude_sine = 0;
    };
    std::vector<std::vector<Edge>> edges;
    std::vector<double> exits;  // downlink seconds, infinity if invisible
    std::vector<Vec3> positions;
    explicit CorridorGraph(std::size_t n) : edges(n), exits(n, infinity), positions(n) {}
    [[nodiscard]] double cost(const CorridorPath&) const;
};

CorridorGraph public_corridor_graph(const Geometry&, const Topology&, GroundPoint, Time);
CorridorPath corridor_hsp(const CorridorGraph&, unsigned source, unsigned hops);
CorridorPool corridor_candidates(const CorridorGraph&, unsigned source, CorridorGenerator = {});
Direction corridor_port(const Topology&, unsigned from, unsigned to);

} // namespace leo_core
