#pragma once

#include "leo_core/event_queue.hpp"
#include "leo_core/corridor_observation.hpp"
#include "leo_core/geometry.hpp"
#include "leo_core/inference.hpp"
#include "leo_core/link_budget.hpp"
#include "leo_core/replay_buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <span>

namespace leo_core {

enum class LearningMode : std::uint8_t { off, train, frozen };
struct LearningConfig {
    ModelConfig model;
    RewardConfig reward;
    LearningMode mode = LearningMode::off;
    std::size_t replay_capacity_per_agent = 10'000;
    std::size_t batch_size = 32;
    // For each agent, request the first batch at batch_size settled rows,
    // then every train_every additional settled rows for that agent.
    std::uint32_t train_every = 4;
    float epsilon_start = 0.2f;
    float epsilon_end = 0.05f;
    Time epsilon_decay_s = 60;
    Bits unbounded_queue_norm_bits = 120000;
    Time cost_norm_s = 0.020;
    // Include the hop's physical propagation delay in the normalized wait cost.
    bool cost_include_propagation = false;
    // Collapse legal actions to {deliver} during training for all inference
    // policies when direct delivery is legal (always enforced in frozen mode).
    bool force_direct_delivery = false;
    float edge_aux_weight = 0.0F;
    float edge_switch_penalty = 0.0F;
    bool edge_kl_diagnostics = false;
    // Use the topology shortest propagation delay after removing currently
    // failed nodes/links in the edge-tree training reward. Off by default.
    bool edge_outage_aware_reward = false;
    // Normalize edge-tree wait+excess delay by cost_norm_s with clamping so
    // detour delivery always beats immediate drop and avoids hidden source_delay_s.
    bool edge_clean_reward = false;
    // Clear row[13] previous-action hint when a flowlet broke due to congestion.
    bool edge_mask_broken_prev_action = false;

    std::uint32_t edge_recent_hops{};
    float edge_pbrs_weight{};
    bool edge_delta_q{};
    float edge_switch_detour_weight{};
    double edge_switch_detour_norm_s = 0.020;
    double gamma = 0.99;
    bool certified_hop_feasibility_mask = false;
    double survival_kappa_per_s = 0.0;
    std::size_t replay_insert_stride = 1;
    double externality_price_per_s = 0.0;
    double externality_horizon_s = 0.050;
    std::string externality_mode = "legacy_reward";
    double externality_time_scale_s = 0.010;
    std::string replay_retention_mode = "legacy_stride";
    double replay_retention_prob = 0.2;
    std::size_t replay_strata = 1;
    std::string replay_stratum_eviction = "reservoir";
    std::string replay_stratum_sampling = "balanced";
    // Opt-in SDS-RL utility and causal overtaking configuration. Defaults
    // leave the legacy scalar Q objective bit-identical.
    std::string sdsrl_utility_kind = "deadline_hinge";
    double sdsrl_deadline_s = 0.120;
    double sdsrl_tail_tau_s = 0.150;
    double sdsrl_tail_lambda = 1.0;
    double sdsrl_cvar_alpha = 0.01;
    double sdsrl_overtaking_weight = 0.0;
    std::string sdsrl_overtaking_gate = "none";
    bool edge_capacity_price{}, edge_flow_marks{}, edge_round_replay{};

    [[nodiscard]] SdsrlUtilityConfig sdsrl_utility() const {
        return {sdsrl_utility_kind, survival_kappa_per_s, sdsrl_deadline_s,
                sdsrl_tail_tau_s, sdsrl_tail_lambda, sdsrl_cvar_alpha,
                sdsrl_overtaking_weight, sdsrl_overtaking_gate};
    }
    [[nodiscard]] bool sdsrl_selector_context() const {
        return model.distributional() &&
            (sdsrl_overtaking_weight > 0.0 ||
             (externality_mode == "dispatch_utility" &&
              externality_price_per_s > 0.0));
    }

    [[nodiscard]] ReplayOptions replay_options() const {
        return {replay_retention_mode, replay_retention_prob, replay_strata,
                replay_stratum_eviction, replay_stratum_sampling};
    }

    [[nodiscard]] float edge_switch_cost(double current_s, double previous_s) const {
        const double jump = std::abs(current_s - previous_s);
        return edge_switch_penalty + edge_switch_detour_weight *
            static_cast<float>(std::min(1.0, jump / edge_switch_detour_norm_s));
    }
};

ActionMask certified_edges(const ActionMask& physical, const Neighbors& peers,
                           std::span<const std::uint32_t> hops, std::uint32_t remaining);

struct Price {
    double L{}, offered{}, service{}, C{}, last_s{}, lambda{};
    std::uint64_t tick{1};
    bool interrupted{};
    void advance(double at, std::vector<std::array<double, 6>>* trace = nullptr,
                 std::size_t port = 0);
    void observe(double rate, double backlog);
    void dispatch(double bits);
};

struct EdgeDiagnostics {
    std::vector<std::array<double, 6>> ticks; // port, time, workload, offered, service, price
    std::unordered_map<std::string, double> counts;
    std::vector<std::array<double, 6>> sweep;
};

struct FateLedger {
    std::uint64_t emitted_packets{};
    Bits emitted_bits{};
    std::array<std::uint64_t, fate_count> packets{};
    std::array<Bits, fate_count> bits{};
};
struct HeldReasonDiagnostics {
    std::array<std::uint64_t, 6> hold_calls{};
    std::array<std::uint64_t, 6> unique_held_packets{};
    std::array<double, 6> held_wait_s{};
    std::array<double, 6> tail1pct_held_wait_s{};
};
struct ControlStats {
    std::uint64_t generated{}, transmissions{}, received{}, expired{}, dropped{};
    std::uint64_t accepted_cache_updates{}, valid_cache_reads{};
    double max_aoi_s{};
    std::uint64_t emitted_control_bits{};
    double control_overhead_bps{};
};
inline constexpr std::array edge_kl_bin_edges{0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0};

struct RunSummary {
    Time end_s;
    std::uint64_t events, decisions, transitions, training_batches;
    FateLedger ledger;
    std::uint64_t replay_insertions{}, replay_terminal_delivered{}, replay_terminal_hop_limit{};
    std::uint64_t replay_terminal_isl_drop{}, replay_terminal_other{};
    std::uint64_t replay_stored_rows{};
    double replay_span_s{};
    std::uint64_t peak_live_packets{};
    std::uint64_t peak_pending_events{};
    std::uint64_t held_policy_calls{}, held_policy_miss_reuses{};
    std::uint64_t steady_emitted_packets{}, steady_in_system_at_stop_packets{};
    std::uint64_t steady_isl_queue_drops{}, steady_access_queue_drops{};
    std::array<std::uint64_t, fate_count> steady_fate_packets{};
    double steady_max_isl_utilization{};
    double steady_in_system_at_stop_rate{};
    ControlStats control;
    // Empty delivered cohort or zero capacity renders ordinary aggregates zero
    // by definition; filtered_delay_served_s is the explicit missing exception.
    double mean_delay_s, p95_delay_s, p99_delay_s, max_delay_s;
    double mean_queue_s, mean_propagation_s, max_utilization, mean_utilization;
    double mean_queue_uplink_s{};
    double mean_queue_isl_s{};
    double mean_queue_downlink_s{};
    double mean_serialization_s{};
    double mean_held_s{};
    double load_balance_jain, mean_hops, goodput_bps, reordering_rate;
    std::uint64_t head_drop_evictions{}, flowlet_reuses{};
    Bits head_drop_bits{};
    double steady_delivery_rate{}, filtered_delay_s{}, cvar_delay_s{};
    // Same survivorship correction as filtered_delay_s, but with the retained
    // fraction taken over delivered packets instead of emitted ones, so heavy
    // loss does not make the target unreachable. It is conditional on at least
    // one delivered packet; an empty delivered cohort is missing (NaN).
    double filtered_delay_served_s{};
    double ecn_marked_rate{}, mean_proc_wait_s{};
    // The steady delivery cohort is selected by packet emission time.
    double p50_delay_s{}, proc_wait_p99_s{};
    double tail1pct_mean_delay_s = std::numeric_limits<double>::quiet_NaN();
    double censored_cvar1_s = 0.50;
    double censored_p99_delay_s = 0.50;
    double deadline_delivery_rate_100ms{};
    double deadline_delivery_rate_150ms{};
    double deadline_delivery_rate_200ms{};
    double tail1pct_mean_propagation_s = std::numeric_limits<double>::quiet_NaN();
    double tail1pct_mean_queue_s = std::numeric_limits<double>::quiet_NaN();
    double tail1pct_mean_serialization_s = std::numeric_limits<double>::quiet_NaN();
    double tail1pct_mean_held_s = std::numeric_limits<double>::quiet_NaN();
    double tail1pct_mean_proc_wait_s = std::numeric_limits<double>::quiet_NaN();
    // OLS over the last 200 steady deliveries in delivery order. The signed
    // Student t statistic tests for positive slope. Insufficient data is NaN.
    double tail200_delay_slope = std::numeric_limits<double>::quiet_NaN();
    double tail200_slope_t_stat = std::numeric_limits<double>::quiet_NaN();
    // Exclude colocated endpoints from stretch. Churn counts first-hop changes
    // in emission-order steady traffic for participating flows.
    double mean_path_stretch{}, route_churn_per_flow_s{};
    std::uint64_t rl_actual_inferences{};
    std::array<std::uint64_t, edge_kl_bin_edges.size() + 1> edge_kl_histogram{};
    double edge_kl_sum{};
    std::array<std::uint64_t, 4> module_activity{};
    EdgeAudit edge_audit{};
    // Steady source cohorts, indexed by immutable source cell.
    std::vector<std::uint64_t> source_emitted, source_rejected, source_connected;
    std::array<std::uint64_t, 2> range_emitted{}, range_delivered{};
    std::array<double, 2> range_p99_s{};
    std::uint64_t access_handover_count{};
    double max_isl_utilization{};
    std::uint64_t isl_head_drop_evictions{}, shared_gateway_queue_full{};
    Time first_isl_queue_drop_s = std::numeric_limits<double>::quiet_NaN();
    Time first_shared_gateway_drop_s = std::numeric_limits<double>::quiet_NaN();
    // Group delivery rates are packet based. Mean FCT uses complete flows
    // (first steady emission to last delivery); P99 uses delivered packets.
    // NaN identifies an empty cohort for the corresponding metric.
    double elephant_delivery_rate = std::numeric_limits<double>::quiet_NaN();
    double elephant_mean_fct_s = std::numeric_limits<double>::quiet_NaN();
    double elephant_p99_delay_s = std::numeric_limits<double>::quiet_NaN();
    double mice_delivery_rate = std::numeric_limits<double>::quiet_NaN();
    double mice_mean_fct_s = std::numeric_limits<double>::quiet_NaN();
    double mice_p99_delay_s = std::numeric_limits<double>::quiet_NaN();
    // Only packets emitted at or after warmup contribute to these fields.
    std::uint64_t steady_shared_gateway_queue_full{};
    Time first_steady_isl_queue_drop_s = std::numeric_limits<double>::quiet_NaN();
    Time first_steady_shared_gateway_drop_s = std::numeric_limits<double>::quiet_NaN();
    std::uint64_t steady_delivered_with_prev_in_flow{};
    std::uint64_t steady_path_switches{};
    std::uint64_t steady_reordered_after_switch{};
    std::uint64_t steady_reordered_same_path{};
    std::uint64_t steady_same_path_fifo_pairs{};
    std::uint64_t steady_same_path_fifo_violations{};
    double same_path_fifo_violation_rate =
        std::numeric_limits<double>::quiet_NaN();
    double path_switch_rate{};
    double reorder_given_switch_rate = std::numeric_limits<double>::quiet_NaN();
    double reorder_given_same_path_rate = std::numeric_limits<double>::quiet_NaN();
    BraceDiagnostics brace_diag{};
    DdvDiagnostics ddv_diag{};
    std::uint64_t steady_hop_limit_with_revisit_packets{};
    double steady_hop_limit_mean_unique_sats{};
    std::uint64_t tabu_fallback_count{};
    HeldReasonDiagnostics held_reason_diag{};
    std::uint64_t pat_started{};
    std::uint64_t pat_completed{};
    std::uint64_t pat_aborted{};
    // Full-run diagnostics, including warmup.
    std::uint64_t physical_fifo_service_violations{};
    std::shared_ptr<const struct CorridorDiagnostics> corridor{};
};

struct PacketProbeSample {
    Time emit_time_s{};
    FlowId flow_id{};
    std::uint64_t flow_sequence{};
    Fate fate = Fate::in_system_at_stop;
    std::optional<Time> one_way_delay_s;
    bool reordered{};
};

class Kernel {
public:
    // Resources share a non-preemptive priority queue: control before data
    // at service selection, with buffer_bits limiting combined waiting bits.
    // Each service segment accounts actual bits at its physical rate.
    // Geometry/outage/blackout boundaries stop or split service. In-flight
    // physical geometry or hard outage losses receive distinct fates.
    // Access ranks available candidates by elevation, then satellite id.
    // Retain a visible incumbent unless a challenger exceeds the hysteresis
    // threshold and dwell has elapsed. Asynchronous access schedules
    // relative-elevation crossings as well as visibility and dwell events.
    // Synchronous elective changes use ticks. Blackout follows a switch.
    // Control follows a single deterministic breadth-first tree per origin,
    // sharing ISLs. Receipt/expiry follow physical events, not decision times.
    //
    // Constructor consumes already-validated immutable inputs. Stable arrival
    // order breaks time ties, preserving per-flow emission sequence.
    Kernel(SimConfig config, std::span<const GroundPoint> cells,
           std::span<const PacketArrival> trace, std::span<const OutageEvent> outages,
           RoutingKind routing, LearningConfig learning = {},
           RoutingPlugin plugin = nullptr, void* plugin_state = nullptr,
           std::optional<EphemerisTable> ephemeris = std::nullopt,
           std::optional<Topology> topology = std::nullopt,
           std::shared_ptr<const struct CorridorConfig> corridor = {});
    ~Kernel();
    Kernel(Kernel&&) noexcept;
    Kernel& operator=(Kernel&&) noexcept;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    // Configure one nonempty set of distinct flow IDs before processing any
    // simulation events. Allocate probe storage here. No probes run by default.
    void set_probe_flows(std::span<const FlowId> flow_ids);
    // Fixed disjoint flow cohorts, configured before processing any events.
    void set_flow_classes(std::span<const FlowId> elephant, std::span<const FlowId> mice);

    // Process all events through t, capped at the configured horizon. Time
    // never moves backward. Training callers use the readiness-based entry.
    void run_until(Time t);
    // Stage 1B flow-level learned corridor epoch stepping (50 ms cadence).
    [[nodiscard]] CorridorEpochBatch run_until_corridor_epoch(bool include_critic = false);
    void install_corridor_actions(std::uint64_t epoch, std::span<const CorridorSelection> actions);
    // Stops at the first completed training trigger or horizon. IDs reference
    // agent shards (shared uses SatId{0}). Same-time events are still ordered.
    // Each call reports at most one pending batch per agent, in ID order.
    // Further triggers on the same agent remain pending after a sample.
    // Ready ids remain valid until the next advance or sampling call.
    [[nodiscard]] std::span<const SatId> run_until_train_ready();
    [[nodiscard]] ReplayBatch sample_replay(SatId agent, std::size_t count);
    void stop_training_triggers();
    void sync_weights(std::span<const float> weights, std::span<const SatId> sat_ids = {});
    void set_episode_metadata(std::uint32_t episode_id, std::uint16_t regime_id, Time clock_offset_s);
    [[nodiscard]] std::span<const ReplayCounters> replay_counters(SatId agent) const;
    // Move retained replay buffers from a completed kernel into this one.
    bool round_enabled() const;
    std::unique_ptr<RoundStore> take_round_store();
    const EdgeDiagnostics& edge_diagnostics() const;
    void adopt_replay_from(Kernel& other);
    // The horizon has been processed, including all same-time events, and
    // no completed training trigger is awaiting sampling.
    [[nodiscard]] bool done() const;
    [[nodiscard]] bool strict_paper_mode() const noexcept;
    [[nodiscard]] Time now() const;
    // Exact visible-cell count used by observation builds at (sat, at).
    [[nodiscard]] std::uint32_t visible_cells(SatId sat, Time at) const;
    // Idempotent after horizon. Finalize checks packet AND bit conservation.
    [[nodiscard]] RunSummary finalize();
    // Available after finalize in stable emission order. Undelivered packets
    // have no one-way delay. Reordering uses delivery order within each flow.
    [[nodiscard]] std::span<const PacketProbeSample> probe_trace() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leo_core
