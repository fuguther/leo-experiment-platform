#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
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
struct LinkConfig {
    Bits buffer_bits = 120000;  // Waiting data bits. Zero denotes unbounded.
    double constant_bps = 1e6;
    RateModel rate_model = RateModel::constant;
    RfParams rf{};
};

struct AccessConfig {
    double hysteresis_deg = 0;
    Time min_dwell_s = 0;
    Time handover_blackout_s = 0;
    Time sync_handover_interval_s = 0;
};
struct ControlConfig {
    Time interval_s = 0.05;
    Time ttl_s = 10;
    Bits packet_bits = 800;
    std::uint32_t vis_k = 2;
    bool enabled = true;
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
