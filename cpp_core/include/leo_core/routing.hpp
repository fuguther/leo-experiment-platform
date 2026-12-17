#pragma once

#include "leo_core/control_cache.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <array>
#include <optional>
#include <random>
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
    [[nodiscard]] const std::optional<OrbitConfig>& orbit() const noexcept { return orbit_; }

private:
    std::vector<Neighbors> adjacency_;
    std::optional<OrbitConfig> orbit_;
    void verify() const;
};

struct LinkState {
    Bits waiting_bits;
    Bits buffer_bits;
    double delay_s;
    bool available;
    Bits waiting_control_bits{};
    DropPolicy drop_policy = DropPolicy::drop_tail;
    double effective_rate_bps{};
    double propagation_s{infinity};
    bool operator==(const LinkState&) const = default;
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
    FlowId flow_id{};
    std::uint32_t hop_count{};
    TieBreak tie_break = TieBreak::flow_hash;
    std::uint64_t flowlet_id{};
    GroundPoint source{}, destination{}, subpoint{};
    // Static precomputed destination anchor (for queue-blind routing only).
    std::optional<SatId> destination_anchor;
    bool dbpr_rect_box{};
    double dbpr_progress_bits_per_km = 100.0;
    double brace_kappa = 4.0;
    // Causal orbital snapshot at or before now. Indexed by satellite and
    // direction, +inf denotes physical unavailability. The snapshot must be
    // independent of queues, traffic, control messages and outage events.
    std::optional<SatId> orbital_destination_sat{};
    std::span<const std::array<double, 4>> orbital_link_delay_s{};
    Time orbital_snapshot_at{};
    // Allow a physically usable hop to attempt enqueue even when the queue is full.
    bool attempt_isl_admission{};
    std::span<const SatId> orbital_destination_sats{};
    // Oldest-to-newest satellites visited by this packet. Empty disables the
    // Tabu mask. history_len is the number of trailing entries to mask.
    std::span<const SatId> recent_sats{};
    std::uint8_t tabu_history_len{};
    // Local D-DV potential V_u(d) for every destination cell.
    std::span<const float> cell_potential{};
    double beta_q{2.0};
    double beta_tau_max_s{0.015};
    double dtdr_avoid_ttl_s{0.4};
    bool ddv_bounded_queue{};
    double ddv_queue_cap_s{0.024};
    DdvDiagnostics* ddv_diagnostics{};
};

// B=0 means unlimited buffering. Use capped actual wait without a fill ratio.
inline double ddv_queue_cost(double waiting, double rate, Bits buffer,
                             double beta, double tau, bool bounded, double cap,
                             DdvDiagnostics* stats = nullptr) {
    if (!bounded) return beta * std::min(tau, waiting / rate);
    if (!(rate > 0) || !std::isfinite(rate) || buffer < 0 ||
        !(waiting >= 0) || !std::isfinite(waiting) || !(cap > 0) || !std::isfinite(cap))
        return std::numeric_limits<double>::infinity();
    double cost = 0;
    if (buffer == 0) {
        cost = std::min(waiting / rate, cap);
    } else if (waiting > 0) {
        const double capacity = static_cast<double>(buffer);
        const double t = capacity / rate;
        const double u = std::clamp(waiting / capacity, 0.0, 1.0);
        const double a = std::min(0.1 * t, cap);
        if (u <= 0.20) cost = std::min(0.5 * u * t, cap);
        else if (u < 0.70) cost = std::min(cap, a + (cap - a) * (u - 0.20) / 0.50);
        else cost = cap;
    }
    if (stats) {
        ++stats->bounded_calls;
        if (cost == cap) ++stats->saturated;
    }
    return cost;
}

inline double ddv_neighbor_queue_cost(double waiting, double rate, Bits buffer,
                                      const ControlConfig& c, DdvDiagnostics& stats) {
    return ddv_queue_cost(waiting, rate, buffer, c.ddv_beta_q, c.ddv_tau_max_s,
                          c.ddv_bounded_queue, c.ddv_queue_cap_s, &stats);
}

inline float ddv_update(float field, float raw, const ControlConfig& c,
                        DdvDiagnostics& stats) {
    if (std::abs(static_cast<double>(raw - field)) > c.ddv_outage_jump_s) {
        ++stats.bypass;
        return raw;
    }
    double eta = c.ddv_eta;
    if (c.ddv_asymmetric_smoothing && raw != field) {
        if (raw > field) {
            ++stats.up;
            eta = c.ddv_eta_up;
        } else {
            ++stats.down;
            eta = c.ddv_eta_down;
        }
    }
    return static_cast<float>((1.0 - eta) * field + eta * raw);
}

struct OracleView {
    // All arrays are indexed by satellite. Current information only.
    std::span<const std::array<LinkState, 4>> links;
    std::span<const std::uint8_t> serving; // 0/1.
};

[[nodiscard]] ActionMask legal_actions(const RouteView& view);
enum class RoutingKind : std::uint8_t {
    shortest_hop, shortest_delay, backpressure, oracle, learned,
    flowlet_ecmp, composite_spf, elb, dbpr, brace, llb, residual_bp, primal_cvar,
    hybrid_table_dql, skylink_mab, ddv, ti_lfa_srdt, dtdr
};

struct RoutePrior {
    std::array<float, 5> scores{};  // Supported DBPR scores normalized to [-1, 1].
    ActionMask support{};
};

class RouteScratch {
public:
    explicit RouteScratch(std::uint32_t satellites, std::uint32_t cells = 0);
    // Reuse stamp arrays, O(1) logical reset except epoch wrap.
    void hops(const Topology& topology, std::span<const SatId> targets);
    [[nodiscard]] std::optional<std::uint32_t> hop_distance(SatId sat) const;

    // Source-directed costs from arrived advertisements, except directly
    // observed links at the root and global live links for explicit oracle.
    // Backpressure uses own directional backlog minus the arrived neighbor's
    // total ISL backlog; consider only candidates that can reach a serving
    // target. Tie order follows RouteView::tie_break. Direct delivery has priority
    // for built-in baselines; the learned policy receives the whole mask.
    [[nodiscard]] std::optional<Action> select(
        RoutingKind kind, const RouteView& view, ActionMask legal,
        const OracleView* oracle = nullptr, std::mt19937_64* prng = nullptr);
    // An action is supported only with causal evidence for the prior.
    [[nodiscard]] std::span<const double> orbital_delays(const RouteView& view);
    [[nodiscard]] RoutePrior dbpr_prior(const RouteView& view, ActionMask legal);
    // SkyLink feedback from a local physical transmit or local queue drop.
    // The nonnegative sample cost is measured in seconds.
    void observe_mab(SatId sat, Direction direction, double cost_s);

private:
    std::vector<std::uint32_t> distance_, stamp_;
    std::vector<SatId> frontier_, targets_;
    std::vector<double> delay_;
    std::vector<std::uint8_t> settled_;
    // Indexed binary min-heap; at most one outstanding entry per satellite.
    std::vector<SatId> heap_;
    std::vector<std::uint32_t> heap_position_;
    struct AvoidEntry {
        CellId dst;
        SatId next;
        Time expires;
    };
    // Per-satellite LRU, least recently used first.
    std::vector<std::vector<AvoidEntry>> avoid_;
    struct BraceState {
        Time computed_at = -infinity;
        std::array<double, 4> weights{};
    };
    std::uint32_t cells_{};
    std::vector<BraceState> brace_;
    struct MabState {
        std::array<double, 4> counts{};
        std::array<double, 4> cost_sums{};
    };
    std::vector<MabState> mab_;
    // Reusable destination-indexed orbital suffixes. Each row is stamped
    // with the snapshot time and the geometric target used to build it.
    struct OrbitalPathRow {
        Time snapshot_at = -infinity;
        std::optional<SatId> target;
        bool multi_egress = false;
        std::vector<double> delay;
        std::vector<std::uint32_t> hops;
    };
    std::vector<OrbitalPathRow> orbital_paths_;
    std::uint32_t epoch_{};
};

// The kernel calls the plugin with local information and the same action mask
// as built-ins. nullopt means hold until state changes.
using RoutingPlugin = std::optional<Action> (*)(const RouteView&, ActionMask, void*);

} // namespace leo_core
