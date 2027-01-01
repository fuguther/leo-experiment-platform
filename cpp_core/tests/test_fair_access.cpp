#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace leo_core;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __FILE__ << ':' << __LINE__                            \
                      << ": check failed: " #condition << '\n';                 \
            return false;                                                       \
        }                                                                       \
    } while (false)

constexpr double kPi = 3.141592653589793238462643383279502884;

std::vector<Vec3> equatorial_positions(
    std::initializer_list<double> longitudes_deg, double radius_km) {
    std::vector<Vec3> positions;
    for (double longitude : longitudes_deg) {
        const double radians = longitude * kPi / 180.0;
        positions.push_back(
            Vec3{radius_km * std::cos(radians),
                 radius_km * std::sin(radians), 0.0});
    }
    return positions;
}

EphemerisTable static_ephemeris(Time duration_s,
                                const std::vector<Vec3>& positions) {
    EphemerisTable table{duration_s, 2,
                         static_cast<std::uint32_t>(positions.size()), {}};
    table.ecef_km.reserve(
        static_cast<std::size_t>(table.steps) * positions.size());
    for (std::uint32_t step = 0; step < table.steps; ++step) {
        for (const Vec3& position : positions) {
            table.ecef_km.push_back(position);
        }
    }
    return table;
}

SimConfig fair_access_config(std::uint32_t satellites, Time duration_s,
                             double min_elevation_deg = 0.0) {
    SimConfig config;
    config.orbit.satellites = satellites;
    config.orbit.planes = 1;
    config.orbit.altitude_km = 3000.0;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = min_elevation_deg;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.control.enabled = false;
    config.duration_s = duration_s;
    config.max_hops = 16;
    config.max_pending_events = 200'000;
    config.max_processed_events = 2'000'000;
    config.packet_pool_capacity = 512;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 100'000'000.0;
        link.buffer_bits = 20'000'000;
    }
    config.access.flow_ingress_mode = FlowIngressMode::flow_sticky_geometry;
    config.access.max_ingress_beams = 4;
    return config;
}

std::vector<Neighbors> empty_topology(std::uint32_t satellites) {
    return std::vector<Neighbors>(satellites);
}

std::vector<Neighbors> two_satellite_link() {
    std::vector<Neighbors> adjacency(2);
    adjacency[0][index(Direction::east)] = SatId{1};
    adjacency[1][index(Direction::west)] = SatId{0};
    return adjacency;
}

std::vector<Neighbors> line_topology(std::uint32_t satellites) {
    std::vector<Neighbors> adjacency(satellites);
    for (std::uint32_t sat = 0; sat < satellites; ++sat) {
        if (sat > 0U) {
            adjacency[sat][index(Direction::west)] = SatId{sat - 1U};
        }
        if (sat + 1U < satellites) {
            adjacency[sat][index(Direction::east)] = SatId{sat + 1U};
        }
    }
    return adjacency;
}

struct IngressCapture {
    struct Sample {
        std::uint32_t flow;
        std::uint32_t sat;
    };
    std::vector<Sample> samples;
};

std::optional<Action> capture_ingress_plugin(
    const RouteView& view, ActionMask legal, void* opaque) {
    auto& capture = *static_cast<IngressCapture*>(opaque);
    if (!legal[index(Action::deliver)]) {
        return std::nullopt;
    }
    capture.samples.push_back(
        IngressCapture::Sample{view.flow_id.value, view.sat.value});
    return Action::deliver;
}

std::vector<IngressCapture::Sample> run_ingress(
    SimConfig config, std::span<const GroundPoint> cells,
    std::span<const PacketArrival> trace, RoutingKind routing,
    std::span<const OutageEvent> outages,
    std::vector<Neighbors> adjacency,
    std::vector<Vec3> positions) {
    const Time horizon = config.duration_s;
    IngressCapture capture;
    Topology topology(std::move(adjacency));
    Kernel kernel(
        std::move(config), cells, trace, outages, routing, LearningConfig{},
        capture_ingress_plugin, &capture,
        static_ephemeris(horizon, positions), std::move(topology));
    kernel.run_until(horizon);
    const RunSummary summary = kernel.finalize();
    std::uint64_t conserved = 0;
    for (std::uint64_t count : summary.ledger.packets) {
        conserved += count;
    }
    if (conserved != summary.ledger.emitted_packets) {
        throw std::runtime_error("ingress test ledger did not conserve");
    }
    return capture.samples;
}

bool test_flow_sticky_geometry_spreads_flows_and_respects_capacity() {
    const std::vector<Vec3> positions =
        equatorial_positions({-15.0, -5.0, 5.0, 15.0}, 9371.0);
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 2.0}};
    SimConfig config = fair_access_config(4, 0.5);
    std::vector<PacketArrival> trace;
    for (Time emit : {0.0, 0.1}) {
        for (std::uint32_t flow = 0; flow < 16U; ++flow) {
            trace.push_back(PacketArrival{
                emit, CellId{0}, CellId{1}, 12'000, FlowId{flow}});
        }
    }
    const auto samples = run_ingress(
        config, cells, trace, RoutingKind::shortest_delay, {},
        empty_topology(4), positions);
    CHECK(samples.size() == trace.size());
    std::map<std::uint32_t, std::vector<std::uint32_t>> by_flow;
    for (const auto& sample : samples) {
        by_flow[sample.flow].push_back(sample.sat);
    }
    std::vector<std::uint32_t> used_sats;
    for (const auto& [flow, sats] : by_flow) {
        (void)flow;
        CHECK(sats.size() == 2U);
        CHECK(sats[0] == sats[1]);
        used_sats.push_back(sats[0]);
    }
    std::sort(used_sats.begin(), used_sats.end());
    used_sats.erase(std::unique(used_sats.begin(), used_sats.end()), used_sats.end());
    CHECK(used_sats.size() >= 2U);

    // The city uplink remains one aggregate constant-rate resource even when
    // sticky flows fan out over multiple visible beams.
    SimConfig capped = fair_access_config(4, 0.5);
    capped.links[1].constant_bps = 1'000'000.0;
    capped.links[1].buffer_bits = 20'000'000;
    std::vector<PacketArrival> burst;
    for (std::uint32_t flow = 0; flow < 100U; ++flow) {
        burst.push_back(PacketArrival{
            0.0, CellId{0}, CellId{1}, 12'000, FlowId{flow}});
    }
    IngressCapture capture;
    Topology topology(empty_topology(4));
    Kernel capped_kernel(
        capped, cells, burst, {}, RoutingKind::shortest_delay,
        LearningConfig{}, capture_ingress_plugin, &capture,
        static_ephemeris(capped.duration_s, positions), std::move(topology));
    capped_kernel.run_until(capped.duration_s);
    const RunSummary capped_summary = capped_kernel.finalize();
    const std::uint64_t delivered =
        capped_summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)];
    CHECK(delivered > 0U && delivered <= 45U);
    return true;
}

bool test_flow_sticky_geometry_policy_invariance_and_peer_loss() {
    const std::vector<Vec3> positions =
        equatorial_positions({-15.0, -5.0, 5.0, 15.0}, 9371.0);
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 2.0}};
    std::vector<PacketArrival> trace;
    for (Time emit : {0.0, 0.3}) {
        for (std::uint32_t flow = 0; flow < 8U; ++flow) {
            trace.push_back(PacketArrival{
                emit, CellId{0}, CellId{1}, 12'000, FlowId{flow}});
        }
    }
    const SimConfig base = fair_access_config(4, 0.8);
    const auto shortest = run_ingress(
        base, cells, trace, RoutingKind::shortest_delay, {},
        empty_topology(4), positions);
    const auto ddv = run_ingress(
        base, cells, trace, RoutingKind::ddv, {},
        empty_topology(4), positions);
    CHECK(shortest.size() == trace.size());
    CHECK(ddv.size() == shortest.size());
    for (std::size_t i = 0; i < shortest.size(); ++i) {
        CHECK(shortest[i].flow == ddv[i].flow);
        CHECK(shortest[i].sat == ddv[i].sat);
    }
    std::map<std::uint32_t, std::uint32_t> baseline_sat;
    for (const auto& sample : shortest) {
        const auto [it, inserted] =
            baseline_sat.emplace(sample.flow, sample.sat);
        if (!inserted) {
            CHECK(it->second == sample.sat);
        }
    }
    CHECK(!baseline_sat.empty());
    const std::uint32_t failed_sat = baseline_sat.begin()->second;
    const std::uint32_t failed_flow = baseline_sat.begin()->first;
    SimConfig outage_config = base;
    std::array<OutageEvent, 1> outages{
        OutageEvent{OutageKind::node, failed_sat, 0.15, 0.45, 0.0}};
    const auto lost_peer = run_ingress(
        outage_config, cells, trace, RoutingKind::shortest_delay, outages,
        empty_topology(4), positions);
    CHECK(lost_peer.size() == trace.size());
    std::map<std::uint32_t, std::vector<std::uint32_t>> by_flow;
    for (const auto& sample : lost_peer) {
        by_flow[sample.flow].push_back(sample.sat);
    }
    for (const auto& [flow, sats] : by_flow) {
        CHECK(sats.size() == 2U);
        if (baseline_sat.at(flow) == failed_sat) {
            CHECK(sats[1] != failed_sat);
        } else {
            CHECK(sats[1] == baseline_sat.at(flow));
        }
    }
    CHECK(by_flow.at(failed_flow)[1] != failed_sat);
    return true;
}

struct ServedCapture {
    bool saw_origin = false;
    bool serves_cell0 = false;
    bool serves_cell1 = false;
};

std::optional<Action> capture_served_plugin(
    const RouteView& view, ActionMask legal, void* opaque) {
    auto& capture = *static_cast<ServedCapture*>(opaque);
    if (view.sat.value == 1U) {
        const auto entry = view.cache.lookup(SatId{0}, view.now);
        if (entry.has_value()) {
            capture.saw_origin = true;
            capture.serves_cell0 = entry->serves(CellId{0});
            capture.serves_cell1 = entry->serves(CellId{1});
        }
    }
    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    return std::nullopt;
}

bool test_advertise_visible_egress_served_cells() {
    const std::vector<Vec3> positions =
        equatorial_positions({0.0, 20.0}, 9371.0);
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 20.0}};
    const std::array trace{
        PacketArrival{0.2, CellId{1}, CellId{1}, 800, FlowId{0}}};
    const auto run = [&](bool advertise) {
        SimConfig config = fair_access_config(2, 0.4);
        config.access.flow_ingress_mode = FlowIngressMode::single_highest;
        config.control.enabled = true;
        config.control.interval_s = 0.05;
        config.control.ttl_s = 1.0;
        config.control.vis_k = 1;
        config.control.advertise_visible_egress = advertise;
        ServedCapture capture;
        Topology topology(two_satellite_link());
        Kernel kernel(
            config, cells, trace, {}, RoutingKind::shortest_hop,
            LearningConfig{}, capture_served_plugin, &capture,
            static_ephemeris(config.duration_s, positions),
            std::move(topology));
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        if (summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] != 1U) {
            throw std::runtime_error("advertise fixture did not deliver");
        }
        return capture;
    };
    const ServedCapture hidden = run(false);
    CHECK(hidden.saw_origin);
    CHECK(hidden.serves_cell0);
    CHECK(!hidden.serves_cell1);
    const ServedCapture visible = run(true);
    CHECK(visible.saw_origin);
    CHECK(visible.serves_cell0);
    CHECK(visible.serves_cell1);
    return true;
}

std::array<LinkState, 4> available_links() {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 10'000, 0.01, true};
    }
    return links;
}

RouteView make_orbital_view(const Topology& topology, LocalCache& cache,
                            std::optional<SatId> target,
                            std::span<const SatId> destination_sats,
                            std::span<const std::array<double, 4>> orbital,
                            Time snapshot_at) {
    RouteView view{
        SatId{0}, CellId{0}, snapshot_at, 100, false, std::nullopt,
        available_links(), topology, cache, FlowId{}, 0U,
        TieBreak::flow_hash, 0U, GroundPoint{}, GroundPoint{}, GroundPoint{},
        std::nullopt, false, 100.0, 4.0};
    view.orbital_destination_sat = target;
    view.orbital_destination_sats = destination_sats;
    view.orbital_link_delay_s = orbital;
    view.orbital_snapshot_at = snapshot_at;
    return view;
}

bool test_orbital_suffix_cache_invalidates_destination_sats() {
    Topology topology(line_topology(4));
    LocalCache cache(4, 1);
    RouteScratch scratch(4, 1);
    std::vector<std::array<double, 4>> orbital(4);
    for (auto& row : orbital) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 3U; ++sat) {
        orbital[sat][index(Direction::east)] = 0.1;
        orbital[sat + 1U][index(Direction::west)] = 0.1;
    }
    const std::array<SatId, 1> first_destinations{SatId{3}};
    const std::array<SatId, 1> second_destinations{SatId{1}};
    const RouteView first = make_orbital_view(
        topology, cache, SatId{0}, first_destinations, orbital, 1.0);
    const auto first_delays = scratch.orbital_delays(first);
    CHECK(first_delays.size() == 4U);
    CHECK(std::abs(first_delays[1] - 0.2) < 1e-12);
    CHECK(std::abs(first_delays[3]) < 1e-12);
    const RouteView second = make_orbital_view(
        topology, cache, SatId{0}, second_destinations, orbital, 1.0);
    const auto second_delays = scratch.orbital_delays(second);
    CHECK(second_delays.size() == 4U);
    CHECK(std::abs(second_delays[1]) < 1e-12);
    CHECK(std::abs(second_delays[3] - 0.2) < 1e-12);
    return true;
}

bool test_flow_sticky_geometry_caps_dvbs2x_uplink_at_constant_bps() {
    SimConfig config{};
    config.duration_s = 1.0;
    config.warmup_s = 0.0;
    config.orbit.satellites = 12;
    config.orbit.planes = 3;
    config.orbit.altitude_km = 550.0;
    config.orbit.inclination_deg = 53.0;
    config.orbit.min_elevation_deg = 10.0;
    config.orbit.max_isl_intra_km = 20000.0;
    config.orbit.max_isl_inter_km = 20000.0;
    config.control.enabled = false;
    config.links[0].constant_bps = 100e6;
    config.links[1].rate_model = RateModel::dvbs2x;
    config.links[1].constant_bps = 1e6;
    config.links[1].rf = RfParams{
        14.0e9, 250.0e6, 20.0, 0.7, 0.7, 0.5, 3.0, 290.0, 1e6};
    config.links[1].buffer_bits = 10000000;
    config.links[2].constant_bps = 500e6;
    config.access.flow_ingress_mode = FlowIngressMode::single_highest;

    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 0.0}};
    std::vector<PacketArrival> arrivals;
    // Inject 200 packets * 10000 bits = 2 Mbit in [0, 0.4s].
    for (int i = 0; i < 200; ++i) {
        PacketArrival a{};
        a.emit_time_s = 0.002 * i;
        a.src_cell = CellId{0};
        a.dst_cell = CellId{1};
        a.bits = 10000;
        a.flow_id = FlowId{static_cast<std::uint32_t>(i % 4)};
        arrivals.push_back(a);
    }
    const std::vector<OutageEvent> no_outages;
    {
        Kernel legacy_kernel(config, cells, arrivals, no_outages,
                             RoutingKind::shortest_delay);
        legacy_kernel.run_until(config.duration_s);
        const auto legacy_summary = legacy_kernel.finalize();
        // Legacy single_highest uses physical DVB-S2X rate (> 1 Mbps), delivering > 1.5 Mbit.
        CHECK(legacy_summary.ledger.bits[static_cast<std::size_t>(Fate::delivered)] >
              1500000U);
    }
    config.access.flow_ingress_mode = FlowIngressMode::flow_sticky_geometry;
    config.access.max_ingress_beams = 4;
    Kernel kernel(config, cells, arrivals, no_outages,
                  RoutingKind::shortest_delay);
    kernel.run_until(config.duration_s);
    const auto summary = kernel.finalize();
    const std::uint64_t delivered_bits =
        summary.ledger.bits[static_cast<std::size_t>(Fate::delivered)];
    // Under flow_sticky_geometry, aggregate uplink is strictly capped at constant_bps = 1 Mbps.
    CHECK(delivered_bits > 500000U);
    CHECK(delivered_bits <= 1050000U);
    return true;
}

} // namespace

int main() {
    try {
        if (!test_flow_sticky_geometry_spreads_flows_and_respects_capacity()) {
            return 1;
        }
        if (!test_flow_sticky_geometry_policy_invariance_and_peer_loss()) {
            return 1;
        }
        if (!test_advertise_visible_egress_served_cells()) {
            return 1;
        }
        if (!test_orbital_suffix_cache_invalidates_destination_sats()) {
            return 1;
        }
        if (!test_flow_sticky_geometry_caps_dvbs2x_uplink_at_constant_bps()) {
            return 1;
        }
        std::cout << "fair_access=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "fair_access=fail: " << error.what() << '\n';
        return 1;
    }
}
