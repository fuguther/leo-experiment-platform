#pragma once

#include "leo_core/control_cache.hpp"

#include <array>
#include <optional>
#include <span>
#include <vector>

namespace leo_core {

using Neighbors = std::array<std::optional<SatId>, 4>;

class Topology {
public:
    explicit Topology(const OrbitConfig& orbit);
    // Test and plugin entry point for an already-resolved reciprocal grid.
    explicit Topology(std::vector<Neighbors> adjacency);
    [[nodiscard]] const Neighbors& neighbors(SatId sat) const;
    [[nodiscard]] std::uint32_t size() const;

private:
    std::vector<Neighbors> adjacency_;
    void verify() const;
};

struct LinkState {
    Bits waiting_bits;
    Bits buffer_bits;
    double delay_s;
    bool available;
};

struct RouteView {
    SatId sat;
    CellId dst;
    Time now;
    Bits packet_bits;
    bool direct_delivery; // Current downlink visible, available and admitting the packet.
    std::optional<SatId> previous;
    std::array<LinkState, 4> links;
    const Topology& topology;
    const LocalCache& cache;
};

struct OracleView {
    // All arrays are indexed by satellite. Current information only.
    std::span<const std::array<LinkState, 4>> links;
    std::span<const std::uint8_t> serving; // 0/1.
};

[[nodiscard]] ActionMask legal_actions(const RouteView& view);
enum class RoutingKind : std::uint8_t { shortest_hop, shortest_delay, backpressure, oracle, learned };

class RouteScratch {
public:
    explicit RouteScratch(std::uint32_t satellites);
    // Reuse stamp arrays, O(1) logical reset except epoch wrap.
    void hops(const Topology& topology, std::span<const SatId> targets);
    [[nodiscard]] std::optional<std::uint32_t> hop_distance(SatId sat) const;

    // Source-directed costs from arrived advertisements, except directly
    // observed links at the root and global live links for explicit oracle.
    // Backpressure uses own directional backlog minus the arrived neighbor's
    // total ISL backlog; consider only candidates that can reach a serving
    // target. Stable ties follow action order. Direct delivery has priority
    // for built-in baselines; the learned policy receives the whole mask.
    [[nodiscard]] std::optional<Action> select(
        RoutingKind kind, const RouteView& view, ActionMask legal,
        const OracleView* oracle = nullptr);

private:
    std::vector<std::uint32_t> distance_, stamp_;
    std::vector<SatId> frontier_, targets_;
    std::vector<double> delay_;
    std::vector<std::uint8_t> settled_;
    std::uint32_t epoch_{};
};

// The kernel calls the plugin with local information and the same action mask
// as built-ins. nullopt means hold until state changes.
using RoutingPlugin = std::optional<Action> (*)(const RouteView&, ActionMask, void*);

} // namespace leo_core
