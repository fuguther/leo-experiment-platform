#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace leo_core {

template<class Tag>
struct Id {
    std::uint32_t value;
    constexpr auto operator<=>(const Id&) const = default;
};
using SatId = Id<struct SatelliteTag>;
using CellId = Id<struct CellTag>;
using FlowId = Id<struct FlowTag>;
using PacketId = Id<struct PacketTag>;

using Bits = std::int64_t;
using Time = double;
using ActionMask = std::array<bool, 5>;
inline constexpr double earth_radius_km = 6371.0;
inline constexpr double light_km_per_s = 299792.458;
inline constexpr double infinity = std::numeric_limits<double>::infinity();

enum class Direction : std::uint8_t { north, south, east, west };
enum class Action : std::uint8_t { deliver, north, south, east, west };
inline constexpr std::array directions{Direction::north, Direction::south,
                                      Direction::east, Direction::west};
constexpr std::size_t index(Direction d) { return static_cast<std::size_t>(d); }
constexpr std::size_t index(Action a) { return static_cast<std::size_t>(a); }
constexpr Action action(Direction d) { return static_cast<Action>(index(d) + 1); }
constexpr Direction opposite(Direction d) { return static_cast<Direction>(index(d) ^ 1); }

struct Vec3 { double x, y, z; };
struct GroundPoint { double lat_deg, lon_deg; };
enum class TopologyKind : std::uint8_t { grid_4isl, brick_3isl };
enum class TieBreak : std::uint8_t { fixed, flow_hash, sida, random };
enum class DropPolicy : std::uint8_t { drop_tail, head_drop };
enum class DecisionGranularity : std::uint8_t { packet, flowlet };
enum class BraceSamplingMode : std::uint8_t { flow_hash, packet_sample };
enum class TabuHistoryMode : std::uint8_t { ring, full };
enum class ControlTrigger : std::uint8_t { periodic, threshold_voi };
enum class LocalTelemetryMode : std::uint8_t { live, snapshot };
enum class HoldReason : std::uint8_t {
    no_physical_exit = 0,
    downlink_full = 1,
    sp_no_path = 2,
    strict_progress_failed = 3,
    other = 4,
    pat_acquiring = 5
};

enum class Walker : std::uint8_t { delta, star };
struct OrbitConfig {
    std::uint32_t satellites = 66;
    std::uint32_t planes = 6;
    double altitude_km = 550;
    double inclination_deg = 53;
    double epoch_s = 0;
    double min_elevation_deg = 10;
    double polar_lat_threshold_deg = 90;
    double max_isl_intra_km = 6000;
    double max_isl_inter_km = 6000;
    Walker walker = Walker::delta;
    bool geometry_loss = true;
    bool cross_seam_isl = true;
    TopologyKind topology_kind = TopologyKind::grid_4isl;
    Time isl_pat_acquisition_s = 0.0;
    double min_isl_clearance_km = 0.0;
};

struct GroundLook {
    double range_km;
    double elevation_deg;
    double cos_z;  // Raw normalized dot product before roundoff correction for asin.
    bool visible;
};

struct RfParams {
    double frequency_hz, bandwidth_hz, max_ptx_w;
    double antenna_diameter_tx_m, antenna_diameter_rx_m;
    double pointing_loss_db, noise_figure_db, noise_temperature_k, min_rate_bps;
};

enum class RateModel : std::uint8_t { constant, dvbs2x };
enum class LinkKind : std::uint8_t { isl, uplink, downlink };
enum class FlowIngressMode : std::uint8_t {
    single_highest = 0,
    flow_sticky_geometry = 1
};
struct LinkConfig {
    Bits buffer_bits = 120000;  // Waiting data bits. Zero denotes unbounded.
    double constant_bps = 1e6;
    RateModel rate_model = RateModel::constant;
    RfParams rf{};
    DropPolicy drop_policy = DropPolicy::drop_tail;
    Bits ecn_threshold_bits = 0;  // On admission, inclusive combined waiting bits. Zero disables ECN.
};

struct SharedGatewayConfig {
    // One FIFO after the physical downlinks of all listed destination cells.
    std::vector<std::uint32_t> destination_cells;
    LinkConfig link;
};

struct AccessConfig {
    double hysteresis_deg = 0;
    Time min_dwell_s = 0;
    Time handover_blackout_s = 0;
    Time sync_handover_interval_s = 0;
    std::optional<SharedGatewayConfig> shared_gateway;
    FlowIngressMode flow_ingress_mode = FlowIngressMode::single_highest;
    std::uint32_t max_ingress_beams = 4;
};
struct ControlConfig {
    Time interval_s = 0.05;
    Time ttl_s = 10;
    Bits packet_bits = 800;
    std::uint32_t vis_k = 2;
    bool enabled = true;
    ControlTrigger trigger = ControlTrigger::periodic;
    double queue_delta_ratio = 0.15;
    Time min_trigger_interval_s = 0.005;
    Time max_heartbeat_s = 0.500;
    bool use_orbital_target_fallback = true;
    // Damped distributed congestion-failure potential. Off by default; when
    // enabled the advertised cell-potential array is charged as real bits.
    bool enable_ddv = false;
    double ddv_beta_q = 2.0;
    double dtdr_avoid_ttl_s = 0.4;
    double ddv_tau_max_s = 0.015;
    double ddv_eta = 0.30;
    double ddv_outage_jump_s = 0.010;
    // Pure matched-bandwidth staleness lag injected at control delivery (seconds).
    Time extra_aoi_lag_s = 0.0;
    // Apply extra_aoi_lag_s at every control hop (legacy) or only once at depth 1.
    bool extra_aoi_lag_per_hop = true;
    // Deterministic control-tree neighbor order by physical peer id.
    bool canonical_peer_order = false;
    // D-DV queue_s uses local advertisement snapshots instead of live queues.
    bool ddv_local_queue_from_adv = false;
    // Strict periodic causal local telemetry. Snapshot mode requires enabled
    // control advertisements and uses LocalTelemetrySnapshot everywhere.
    LocalTelemetryMode local_telemetry_mode = LocalTelemetryMode::live;
    bool rl_use_causal_queue_pred = false;
    bool corridor_geo_v3 = false;
    bool advertise_visible_egress = false;
};

struct RoutingParams {
    double hybrid_queue_threshold = 0.70;
    bool hybrid_residual_prior = false;
    bool attempt_isl_admission = false;
    bool multi_egress_anycast = false;
    double p04_revisit_penalty_s = 0.030;
    std::uint8_t p04_revisit_window = 8;
    std::uint8_t p04_stagnation_grace = 4;
    double p04_stagnation_step_s = 0.008;
    double p04_stagnation_cap_s = 0.120;
    double p04_congestion_gate_occ = 0.85;
    std::uint8_t p04_emergency_margin_hops = 12;
    double p04_flow_hysteresis_s = 0.0;
    double p04_flow_break_occ = 0.65;
    double p04_flow_idle_s = 0.025;
    bool p04_flow_adaptive_hysteresis = false;
    bool p04_flow_progress_veto = false;
    bool p04_slack_feasibility = false;
    bool skylink_snapshot_feedback = false;
};

enum class OutageKind : std::uint8_t { isl, node, gsl };
struct OutageEvent {
    OutageKind kind;
    // ISL: 4 * sat + direction, directed. NODE: satellite. GSL: cell, both directions.
    std::uint32_t target_id;
    Time t_start, t_end;  // Half-open [start, end).
    double rate_scale;    // Concurrent applicable scales multiply.
};

struct SimConfig {
    OrbitConfig orbit;
    std::array<LinkConfig, 3> links; // ISL, uplink, downlink.
    AccessConfig access;
    ControlConfig control;
    double duration_s = 60;
    std::uint64_t seed = 7;
    std::uint32_t max_hops = 32;
    std::size_t max_pending_events = 1'000'000;
    std::uint64_t max_processed_events = 50'000'000;
    std::uint32_t packet_pool_capacity = 250'000;
    TieBreak tie_break = TieBreak::flow_hash;
    DecisionGranularity granularity = DecisionGranularity::packet;
    Time flowlet_gap_s = 0.020;
    Time flowlet_max_age_s = 0.0;
    double flowlet_congestion_break_ratio = 0.0;
    Time flowlet_break_cooldown_s = 0.050;
    // Tabu-4 short-window loop mask. Zero preserves the historical mask.
    std::uint8_t tabu_history_len = 0;
    // Ring history or full visited set (active packets only).
    TabuHistoryMode tabu_history_mode = TabuHistoryMode::ring;
    // BRACE visited check cap: -1 uses full visited_sats, 0..8 last K.
    int brace_history_len = -1;
    // Active-packet hop-limit revisit diagnostics (opt-in).
    bool diag_track_packet_revisit = false;
    // Direction-asymmetric hysteresis flowlet breaker. Off by default.
    bool flowlet_asymmetric_hysteresis = false;
    // Break cached flowlet when converged D-DV gradient reverses uphill (peer_pot >= own + margin).
    bool flowlet_ddv_reversal_break = false;
    Time flowlet_ddv_reversal_margin_s = 0.015;
    double flowlet_detour_break_occ = 0.55;
    double flowlet_slope_break_occ = 0.35;
    double flowlet_slope_break_thresh = 0.25;
    double flowlet_detour_cooldown_s = 0.015;
    Time proc_delay_s = 0.0;
    double proc_jitter_max_scale = 1.0;
    Time warmup_s = 0.0;
    double filtered_fraction = 0.70;
    double cvar_alpha = 0.25;
    bool dbpr_rect_box = false;
    double dbpr_progress_bits_per_km = 100.0;
    double brace_kappa = 4.0;
    // Wave-2C periodic/control-plane baseline configuration.
    double brace_period_s = 0.5;
    double brace_a1 = 0.0005;
    double brace_a2 = 0.01;
    double brace_chi1 = 0.2;
    double brace_chi2 = 0.3;
    double brace_epsilon = 1e-8;
    std::uint32_t brace_max_detour_hops = 2;
    BraceSamplingMode brace_sampling_mode = BraceSamplingMode::flow_hash;
    bool brace_freeze_slow_weights = false;
    double elb_warning = 0.55;
    double elb_busy = 0.80;
    double elb_reduction = 0.30;
    bool elb_hysteresis = false;
    double elb_recovery_reduction = 0.15;
    RoutingParams routing_params;
    Time dead_end_crankback_ttl_s = 0.0;
    std::uint32_t dead_end_crankback_capacity = 128;
    float dead_end_prior_penalty = 3.0F;
};

struct PacketArrival {
    Time emit_time_s;
    CellId src_cell, dst_cell;
    Bits bits;
    FlowId flow_id;
};

enum class Fate : std::uint8_t {
    delivered, isl_queue_full, access_queue_full, geometry_loss_in_flight,
    outage_loss_in_flight, hop_limit, in_system_at_stop, count
};
inline constexpr std::size_t fate_count = static_cast<std::size_t>(Fate::count);

} // namespace leo_core
