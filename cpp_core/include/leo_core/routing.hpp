#pragma once

#include "leo_core/control_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
    // Continuous split weights p_i(d) over (N, S, E, W) for RoutingKind::dsmd_wrh.
    std::array<float, 4> dsmd_weights{};
};

struct OracleView {
    // All arrays are indexed by satellite. Current information only.
    std::span<const std::array<LinkState, 4>> links;
    std::span<const std::uint8_t> serving; // 0/1.
};

[[nodiscard]] ActionMask legal_actions(const RouteView& view);
[[nodiscard]] ActionMask dsmd_admitting_actions(const RouteView& view, const ActionMask& legal);
enum class RoutingKind : std::uint8_t {
    shortest_hop, shortest_delay, backpressure, oracle, learned,
    flowlet_ecmp, composite_spf, elb, dbpr, brace, llb, residual_bp, primal_cvar,
    hybrid_table_dql, skylink_mab, ddv, ti_lfa_srdt, dtdr, dsmd_wrh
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

// 1) Smooth bounded rational-quadratic dead-zone impedance Z_bnd(u) (seconds).
[[nodiscard]] inline double dsmd_bounded_impedance(
    double u, double u0, double gamma, double z_max_s) {
    if (!std::isfinite(u) || !std::isfinite(u0) || !std::isfinite(gamma) ||
        !std::isfinite(z_max_s) || !(gamma > 0.0) || !(z_max_s > 0.0) ||
        !(u0 >= 0.0 && u0 < 1.0)) {
        return 0.0;
    }
    const double u_clamped = std::clamp(u, 0.0, 1.0);
    if (u_clamped <= u0) {
        return 0.0;
    }
    const double u_tilde = (u_clamped - u0) / (1.0 - u0);
    const double sq = u_tilde * u_tilde;
    return z_max_s * ((1.0 + gamma) * sq) / (gamma + sq);
}

// 2) Exact Euclidean simplex projection (sparsemax) over the active subset:
//    argmin_{p in Delta_A} <c, p> + (tau/2)||p||_2^2. Inactive directions are
//    strictly zero. Zero heap allocation.
[[nodiscard]] inline std::array<float, 4> dsmd_sparsemax_project(
    const std::array<double, 4>& costs,
    const std::array<bool, 4>& active,
    double tau_s) {
    std::array<float, 4> out{0.0F, 0.0F, 0.0F, 0.0F};
    std::array<std::size_t, 4> idx{};
    std::array<double, 4> z{};
    std::size_t m = 0;
    double min_c = infinity;
    for (std::size_t i = 0; i < 4; ++i) {
        if (active[i] && std::isfinite(costs[i])) {
            idx[m] = i;
            z[m] = costs[i];
            ++m;
            min_c = std::min(min_c, costs[i]);
        }
    }
    if (m == 0) {
        return out;
    }
    if (m == 1 || !(tau_s > 0.0) || !std::isfinite(tau_s)) {
        std::size_t best = idx[0];
        for (std::size_t j = 1; j < m; ++j) {
            if (costs[idx[j]] < costs[best]) best = idx[j];
        }
        out[best] = 1.0F;
        return out;
    }
    // z_i = -(c_i - min_c) / tau_s <= 0, sorted descending (cost ascending),
    // carrying the original direction index. Insertion sort of at most four.
    for (std::size_t j = 0; j < m; ++j) {
        z[j] = -(z[j] - min_c) / tau_s;
    }
    for (std::size_t a = 1; a < m; ++a) {
        const std::size_t key_i = idx[a];
        const double key_z = z[a];
        std::size_t b = a;
        while (b > 0 && z[b - 1] < key_z) {
            idx[b] = idx[b - 1];
            z[b] = z[b - 1];
            --b;
        }
        idx[b] = key_i;
        z[b] = key_z;
    }
    // Duchi closed form: largest r in [1, m] with
    // 1 + r * z[r-1] > sum_{j<r} z[j].
    double cumsum = 0.0;
    std::size_t rho = 1;
    double rho_sum = z[0];
    for (std::size_t r = 1; r <= m; ++r) {
        cumsum += z[r - 1];
        if (1.0 + static_cast<double>(r) * z[r - 1] > cumsum) {
            rho = r;
            rho_sum = cumsum;
        }
    }
    const double theta = (rho_sum - 1.0) / static_cast<double>(rho);
    double sum = 0.0;
    std::array<double, 4> w{0.0, 0.0, 0.0, 0.0};
    for (std::size_t j = 0; j < m; ++j) {
        const double v = std::max(0.0, z[j] - theta);
        w[idx[j]] = v;
        sum += v;
    }
    if (sum > 0.0) {
        for (std::size_t i = 0; i < 4; ++i) {
            out[i] = static_cast<float>(w[i] / sum);
        }
    } else {
        out[idx[0]] = 1.0F;
    }
    return out;
}

// 3) Deterministic stateless weighted rendezvous hashing (WRH):
//    argmin_{k legal, w[k] > 0} (-ln U(key,k)) / w[k].
[[nodiscard]] inline std::uint64_t dsmd_splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Weighted deficit in bits per satellite/destination. Discard stale
// credits when a port disappears and center the remaining credits.
inline std::optional<Direction> dsmd_deficit_select(
    std::array<double, 4>& credit, const std::array<float, 4>& weights,
    double bits) noexcept {
    double sum = 0, total = 0;
    int count = 0;
    for (std::size_t d = 0; d < 4; ++d) {
        if (weights[d] > 0) {
            sum += weights[d];
            total += credit[d];
            ++count;
        } else {
            credit[d] = 0;
        }
    }
    if (!count) return std::nullopt;
    std::optional<Direction> best;
    for (Direction dir : directions) {
        const auto d = index(dir);
        if (!(weights[d] > 0)) continue;
        credit[d] += bits * weights[d] / sum - total / count;
        if (!best || credit[d] > credit[index(*best)]) best = dir;
    }
    credit[index(*best)] -= bits;
    return best;
}


[[nodiscard]] inline std::optional<Direction> dsmd_wrh_select(
    std::uint64_t flow_key, std::uint32_t sat_id, std::uint32_t dst_cell,
    const std::array<float, 4>& weights, const ActionMask& legal) noexcept {
    std::optional<Direction> best;
    double best_score = infinity;
    for (Direction dir : directions) {
        const std::size_t d = index(dir);
        if (!legal[index(action(dir))] || !(weights[d] > 0.0F) ||
            !std::isfinite(weights[d])) {
            continue;
        }
        std::uint64_t seed = flow_key;
        seed = dsmd_splitmix64(seed ^ (static_cast<std::uint64_t>(sat_id) << 32U) ^ dst_cell);
        seed = dsmd_splitmix64(
            seed ^ (static_cast<std::uint64_t>(d) + 1U) * 0xD6E8FEB86659FD93ULL);
        // Strictly map into the open interval (0, 1); never U == 0 or U == 1.
        const double u = (static_cast<double>(seed >> 11U) + 0.5) *
                         (1.0 / 9007199254740992.0);
        const double score = -std::log(u) / static_cast<double>(weights[d]);
        if (!best.has_value() || score < best_score) {
            best_score = score;
            best = dir;
        }
    }
    return best;
}

// The kernel calls the plugin with local information and the same action mask
// as built-ins. nullopt means hold until state changes.
using RoutingPlugin = std::optional<Action> (*)(const RouteView&, ActionMask, void*);

} // namespace leo_core
