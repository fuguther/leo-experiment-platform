#pragma once

#include "leo_core/control_cache.hpp"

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
    explicit Topology(std::vector<Neighbors> adjacency,
                      std::optional<OrbitConfig> orbit = std::nullopt);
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

struct BraceDiagnostics {
    std::uint64_t decisions{};
    std::uint64_t idle_exists_count{};
    std::uint64_t mass_zero_count{};
    std::uint64_t idle_best_no_split_count{};
    std::uint64_t no_port_below_a1_count{};
    std::uint64_t epsilon_only_selected_count{};
    std::uint64_t visited_fallback_count{};
    std::uint64_t missing_adv_count{};
};

struct DdvDiagnostics {
    std::uint64_t decisions{};
    std::uint64_t peer_cache_hits{};
    std::uint64_t peer_cache_misses{};
    double mean_local_queue_age_s{};
    double local_queue_age_sum{};
    std::uint64_t local_queue_age_samples{};
    std::uint64_t p04_revisit_penalties{};
    std::uint64_t p04_stagnation_penalties{};
    std::uint64_t p04_congestion_gated{};
    std::uint64_t p04_emergency_rescues{};
    std::uint64_t p04_flow_sticky_kept{};
    std::uint64_t p04_flow_sticky_broken{};
    std::uint64_t p04_slack_pruned{};
    std::uint64_t p04_slack_all_infeasible{};
    std::uint64_t p04_flow_progress_vetoed{};
    std::uint64_t p04_revisit_changed_action{};
    std::uint64_t p04_flow_affinity_changed_action{};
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
    // Wave-2C control-plane baseline inputs.
    std::array<unsigned, 4> elb_states{};
    double elb_warning{0.55};
    double elb_busy{0.80};
    double elb_reduction{0.30};
    bool elb_hysteresis{false};
    double elb_recovery_reduction{0.15};
    double brace_a1{0.0005};
    double brace_a2{0.01};
    double brace_chi1{0.2};
    double brace_chi2{0.3};
    double brace_epsilon{1e-8};
    std::uint32_t brace_max_detour_hops{2};
    std::uint32_t detour_radius{2};
    int brace_history_len{-1};
    // Per-packet visited satellites for periodic control/oracle baselines.
    std::span<const SatId> visited_sats{};
    // Local DDD pressure per direction for dbpr_ddd_control; -inf excludes.
    std::array<double, 4> ddd_pressure{-infinity, -infinity, -infinity, -infinity};
    // Ideal global previous-period port occupancy for brace_oracle only.
    std::span<const std::array<float, 4>> oracle_period_means{};
    std::optional<std::array<double, 4>> brace_frozen_slow_weights{};
    BraceDiagnostics* brace_diag = nullptr;
    DdvDiagnostics* ddv_diag = nullptr;
    // Opt-in full visited-history tabu mask over active-packet history.
    bool tabu_history_full = false;
    std::uint64_t* tabu_fallback_count = nullptr;
    // Opt-in D-DV local advertisement queue snapshot (never mutates links).
    std::array<Bits, 4> ddv_waiting_bits{};
    double ddv_snapshot_age_s = 0.0;
    bool ddv_local_queue_from_adv = false;
    // Causal self-dispatch queue prediction for ddv_causal_pred/loop_escape.
    std::array<Bits, 4> ddv_predicted_waiting_bits{};
    std::uint32_t max_hops = 32;
    std::uint8_t p04_stagnation_hops = 0;
    float* p04_best_orbital_delay_s = nullptr;
    std::uint8_t* p04_stagnation_hops_ptr = nullptr;
    std::uint32_t* p04_last_stag_hop_ptr = nullptr;
    bool p04_flow_preferred_valid = false;
    Direction p04_flow_preferred_dir = Direction::north;
    RoutingParams p04_params{};
};

struct OracleView {
    // All arrays are indexed by satellite. Current information only.
    std::span<const std::array<LinkState, 4>> links;
    std::span<const std::uint8_t> serving; // 0/1.
};

[[nodiscard]] ActionMask legal_actions(const RouteView& view);
enum class RoutingKind : std::uint8_t {
    shortest_hop, shortest_delay, backpressure, oracle, learned,
    flowlet_ecmp, composite_spf, elb, dbpr, brace, llb, residual_bp, primal_cvar,
    hybrid_table_dql, skylink_mab, ddv, ti_lfa_srdt, dtdr,
    brace_control, elb_periodic_control, elb_transition_control,
    dbpr_ddd_control, dtdr_local, shortest_propagation, brace_oracle,
    ddv_causal_pred, ddv_loop_escape, ddv_selective_escape, wide_corridor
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
    [[nodiscard]] std::span<const std::uint32_t> orbital_hops(const RouteView& view);
    [[nodiscard]] RoutePrior dbpr_prior(const RouteView& view, ActionMask legal);
    // Frozen BRACE slow-layer port weights over all finite topology neighbors,
    // independent of per-packet visited satellites.
    [[nodiscard]] std::array<double, 4> brace_slow_weights(
        const RouteView& view, RoutingKind kind);
    // SkyLink feedback from a local physical transmit or local queue drop.
    // The nonnegative sample cost is measured in seconds.
    void observe_mab(SatId sat, Direction direction, double cost_s);
    [[nodiscard]] bool is_avoided(SatId sat, CellId dst, SatId peer,
                                  Time now) const;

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
    std::vector<std::uint8_t> elb_peer_state_;
    // Reusable destination-indexed orbital suffixes. Each row is stamped
    // with the snapshot time and the geometric target used to build it.
    struct OrbitalPathRow {
        Time snapshot_at = -infinity;
        std::optional<SatId> target;
        bool multi_egress = false;
        std::vector<SatId> destination_sats;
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
