#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::array<LinkState, 4> available_links() {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 10'000, 0.01, true};
    }
    return links;
}

std::vector<Neighbors> two_branch_topology() {
    std::vector<Neighbors> adjacency(5);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{1};
    adjacency[2][index(Direction::east)] = SatId{4};
    adjacency[4][index(Direction::west)] = SatId{2};
    adjacency[4][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{4};
    return adjacency;
}

std::vector<std::array<double, 4>> orbital_table(const Topology& topology) {
    std::vector<std::array<double, 4>> table(5);
    for (auto& row : table) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 5; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)].has_value()) {
                table[sat][index(direction)] = 0.01;
            }
        }
    }
    return table;
}

void advertise(LocalCache& cache, SatId origin, double utilization,
               Time generated_at) {
    std::array<std::uint64_t, 1> words{};
    Advertisement the_advertisement{};
    the_advertisement.origin = origin;
    the_advertisement.generated_at = generated_at;
    the_advertisement.expires_at = generated_at + 100.0;
    the_advertisement.queue_bits.fill(0);
    the_advertisement.delay_s.fill(infinity);
    the_advertisement.position_km = Vec3{1.0, 2.0, 3.0};
    the_advertisement.access_load = 0.0F;
    the_advertisement.serve_cells = words;
    the_advertisement.buffer_bits.fill(10'000);
    the_advertisement.queue_bits[index(Direction::east)] =
        static_cast<Bits>(std::llround(utilization * 10'000.0));
    require(cache.receive(the_advertisement, generated_at, 1),
            "cached ELB advertisement was rejected");
}

RouteView make_view(const Topology& topology, const LocalCache& cache, Time now,
                    const std::vector<std::array<double, 4>>& table) {
    RouteView view{
        .sat = SatId{0},
        .dst = CellId{0},
        .now = now,
        .packet_bits = 100,
        .direct_delivery = false,
        .previous = std::nullopt,
        .links = available_links(),
        .topology = topology,
        .cache = cache,
    };
    view.tie_break = TieBreak::fixed;
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 5.0;
    view.elb_warning = 0.55;
    view.elb_busy = 0.80;
    view.elb_reduction = 1.0;
    view.elb_recovery_reduction = 1.0;
    return view;
}

void test_elb_hysteresis_disabled_preserves_legacy() {
    const Topology topology(two_branch_topology());
    const auto table = orbital_table(topology);
    LocalCache cache(5, 64);
    advertise(cache, SatId{1}, 0.85, 5.0);
    advertise(cache, SatId{2}, 0.20, 5.0);
    RouteScratch scratch(5, 64);
    RouteView view = make_view(topology, cache, 5.0, table);
    view.elb_hysteresis = false;
    const ActionMask legal = legal_actions(view);
    require(scratch.select(RoutingKind::elb_transition_control, view, legal) ==
                Action::south,
            "legacy ELB BUSY primary did not divert");

    advertise(cache, SatId{1}, 0.65, 6.0);
    view.now = 6.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "legacy ELB diverted in the WARNING band after BUSY");
}

void test_elb_hysteresis_four_state_transitions() {
    const Topology topology(two_branch_topology());
    const auto table = orbital_table(topology);
    LocalCache cache(5, 64);
    advertise(cache, SatId{1}, 0.20, 5.0);
    advertise(cache, SatId{2}, 0.20, 5.0);
    RouteScratch scratch(5, 64);
    RouteView view = make_view(topology, cache, 5.0, table);
    view.elb_hysteresis = true;

    // Rising FREE -> WARNING: no diversion even with unit reduction.
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "FREE primary did not stay primary");
    advertise(cache, SatId{1}, 0.65, 6.0);
    view.now = 6.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "WARNING primary was diverted");

    // Rising WARNING -> BUSY: divert to the lower-severity alternate.
    advertise(cache, SatId{1}, 0.85, 7.0);
    view.now = 7.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::south,
            "BUSY primary did not divert");

    // Falling BUSY -> RECOVERY at the exact same 0.65 occupancy.
    advertise(cache, SatId{1}, 0.65, 8.0);
    view.now = 8.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::south,
            "RECOVERY primary did not divert with unit recovery reduction");
    view.elb_recovery_reduction = 0.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "RECOVERY primary diverted with zero recovery reduction");
    view.elb_recovery_reduction = 1.0;

    // Falling RECOVERY -> FREE -> WARNING clears recovery hysteresis.
    advertise(cache, SatId{1}, 0.20, 9.0);
    view.now = 9.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "FREE primary did not stay primary");
    advertise(cache, SatId{1}, 0.65, 10.0);
    view.now = 10.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "returning to WARNING after FREE still diverted as RECOVERY");

    // Expired cache resets state to FREE; subsequent WARNING is not RECOVERY.
    advertise(cache, SatId{1}, 0.85, 11.0);
    view.now = 11.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::south,
            "BUSY primary did not divert");
    view.now = 1'000.0;
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "expired cache decision did not fall back to primary");
    advertise(cache, SatId{1}, 0.65, 1'000.0);
    require(scratch.select(RoutingKind::elb_transition_control, view,
                           legal_actions(view)) == Action::north,
            "expired cache did not reset the RECOVERY state to FREE/WARNING");

    // Absent cache entry also resets cleanly to FREE.
    LocalCache empty(5, 64);
    RouteScratch fresh_scratch(5, 64);
    RouteView empty_view = make_view(topology, empty, 1'000.0, table);
    empty_view.elb_hysteresis = true;
    require(fresh_scratch.select(RoutingKind::elb_transition_control,
                                 empty_view, legal_actions(empty_view)) ==
                Action::north,
            "absent cache decision did not fall back to primary");
    advertise(empty, SatId{1}, 0.65, 1'000.0);
    require(fresh_scratch.select(RoutingKind::elb_transition_control,
                                 empty_view, legal_actions(empty_view)) ==
                Action::north,
            "absent cache did not reset state to FREE before WARNING");
}

EphemerisTable static_ephemeris(Time duration_s,
                                const std::vector<Vec3>& positions) {
    EphemerisTable table{duration_s, 2,
                         static_cast<std::uint32_t>(positions.size()), {}};
    for (std::uint32_t step = 0; step < table.steps; ++step) {
        for (const Vec3& position : positions) {
            table.ecef_km.push_back(position);
        }
    }
    return table;
}

std::vector<Neighbors> diamond_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[1][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{1};
    adjacency[2][index(Direction::south)] = SatId{3};
    adjacency[3][index(Direction::north)] = SatId{2};
    return adjacency;
}

EphemerisTable diamond_ephemeris(Time duration_s) {
    const double z2 = std::sqrt(6921.0 * 6921.0 - 2000.0 * 2000.0
                                - 4000.0 * 4000.0);
    return static_ephemeris(
        duration_s,
        {Vec3{6921.0, 0.0, 0.0},
         Vec3{0.0, 6921.0, 0.0},
         Vec3{2000.0, 4000.0, z2},
         Vec3{-6921.0, 0.0, 0.0}});
}

SimConfig ddv_config() {
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.control.enabled = true;
    config.control.enable_ddv = true;
    config.control.interval_s = 0.05;
    config.control.ttl_s = 10.0;
    config.control.vis_k = 2;
    config.duration_s = 1.0;
    config.max_hops = 8;
    config.packet_pool_capacity = 512;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 120'000'000.0;
        link.buffer_bits = 480'000;
    }
    return config;
}

RunSummary run_ddv(Time extra_aoi_lag_s) {
    SimConfig config = ddv_config();
    config.control.extra_aoi_lag_s = extra_aoi_lag_s;
    std::vector<PacketArrival> trace;
    trace.reserve(200);
    for (std::uint32_t i = 0; i < 200; ++i) {
        trace.push_back(PacketArrival{
            0.01 + 0.004 * static_cast<Time>(i),
            CellId{0}, CellId{1}, 800, FlowId{0}});
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    Kernel kernel(config, cells, trace, {}, RoutingKind::ddv,
                  LearningConfig{}, nullptr, nullptr,
                  diamond_ephemeris(config.duration_s),
                  Topology(diamond_topology()));
    kernel.run_until(config.duration_s);
    return kernel.finalize();
}

void test_ddv_diagnostics_in_kernel() {
    const RunSummary normal = run_ddv(0.0);
    require(normal.ddv_diag.decisions > 0,
            "normal DDV run produced no DDV decisions");
    require(normal.ddv_diag.peer_cache_hits > 0,
            "normal DDV run produced no peer cache hits");

    const RunSummary delayed = run_ddv(5.0);
    require(delayed.ddv_diag.decisions > 0,
            "lagged DDV run produced no DDV decisions");
    require(delayed.ddv_diag.peer_cache_misses > 0,
            "lagged DDV run produced no peer cache misses");
    require(delayed.ddv_diag.peer_cache_hits == 0,
            "lagged DDV run unexpectedly hit the peer cache");
}

} // namespace

int main() {
    try {
        test_elb_hysteresis_disabled_preserves_legacy();
        test_elb_hysteresis_four_state_transitions();
        test_ddv_diagnostics_in_kernel();
        std::cout << "elb_ddv_parity=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "elb_ddv_parity=fail: " << error.what() << '\n';
        return 1;
    }
}
