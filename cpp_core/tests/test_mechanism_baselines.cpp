#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class Exception, class Function>
void expect_throw(Function&& function, const char* message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

std::array<LinkState, 4> available_links(double propagation_s = 0.01,
                                         double rate_bps = 1e6) {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 1'000'000, propagation_s, true, 0,
                         DropPolicy::drop_tail, rate_bps, propagation_s};
    }
    return links;
}

Advertisement make_advertisement(SatId origin, Time generated_at,
                                 std::span<const std::uint64_t> serve_cells,
                                 std::span<const float> potential) {
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = generated_at + 100.0;
    advertisement.queue_bits.fill(0);
    advertisement.delay_s.fill(infinity);
    advertisement.position_km = Vec3{1.0, 2.0, 3.0};
    advertisement.access_load = 0.0F;
    advertisement.serve_cells = serve_cells;
    advertisement.buffer_bits.fill(1'000'000);
    advertisement.cell_potential = potential;
    return advertisement;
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

// Triangle cycle 0-1-2-0 plus strict-progress exit 0->3.
std::vector<Neighbors> trap_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{2};
    adjacency[2][index(Direction::west)] = SatId{1};
    adjacency[0][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{0};
    return adjacency;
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

EphemerisTable symmetric_diamond_ephemeris(Time duration_s) {
    return static_ephemeris(
        duration_s,
        {Vec3{6921.0, 0.0, 0.0},
         Vec3{0.0, 6921.0, 0.0},
         Vec3{0.0, -6921.0, 0.0},
         Vec3{-6921.0, 0.0, 0.0}});
}

EphemerisTable trap_ephemeris(Time duration_s) {
    return static_ephemeris(
        duration_s,
        {Vec3{6921.0, 0.0, 0.0},
         Vec3{6921.0, 100.0, 0.0},
         Vec3{6921.0, 0.0, 100.0},
         Vec3{-6921.0, 0.0, 0.0}});
}

RouteView make_view(SatId sat, Time now, const Topology& topology,
                    const LocalCache& cache, std::uint32_t cells,
                    std::array<LinkState, 4> links) {
    RouteView view{
        sat, CellId{0}, now, 1000, false, std::nullopt, links,
        topology, cache, FlowId{}, 0U, TieBreak::fixed, 0U,
        GroundPoint{}, GroundPoint{}, GroundPoint{}, std::nullopt,
        false, 100.0, 4.0};
    view.tie_break = TieBreak::fixed;
    view.beta_q = 2.0;
    view.beta_tau_max_s = 0.015;
    (void)cells;
    return view;
}

void test_causal_prediction_ignores_live_queues() {
    const Topology topology(diamond_topology());
    const std::array<std::uint64_t, 1> served{1};
    LocalCache cache(4, 4, true);
    std::array<float, 4> potential{};
    potential.fill(0.1F);
    Advertisement north_ad =
        make_advertisement(SatId{1}, 0.0, served, potential);
    Advertisement south_ad =
        make_advertisement(SatId{2}, 0.0, served, potential);
    require(cache.receive(north_ad, 0.0, 1), "north ad rejected");
    require(cache.receive(south_ad, 0.0, 1), "south ad rejected");

    RouteScratch scratch(4, 4);
    auto links = available_links();
    auto view_a = make_view(SatId{0}, 1.0, topology, cache, 4, links);
    view_a.ddv_predicted_waiting_bits[index(Direction::north)] = 0;
    view_a.ddv_predicted_waiting_bits[index(Direction::south)] = 0;
    auto view_b = view_a;
    // External live queue perturbation: not produced by forward_action().
    view_b.links[index(Direction::north)].waiting_bits = 90'000;
    view_b.links[index(Direction::north)].waiting_control_bits = 5'000;

    const auto causal_a = scratch.select(
        RoutingKind::ddv_causal_pred, view_a, legal_actions(view_a));
    const auto causal_b = scratch.select(
        RoutingKind::ddv_causal_pred, view_b, legal_actions(view_b));
    require(causal_a.has_value() && causal_b.has_value(),
            "causal prediction returned no action");
    require(*causal_a == *causal_b,
            "causal prediction changed under external live queue perturbation");
    require(*causal_a == Action::north,
            "causal prediction ignored its snapshot tie order");

    const auto plain_a = scratch.select(
        RoutingKind::ddv, view_a, legal_actions(view_a));
    const auto plain_b = scratch.select(
        RoutingKind::ddv, view_b, legal_actions(view_b));
    require(plain_a == Action::north && plain_b == Action::south,
            "plain ddv did not react to the external live queue perturbation");

    // The predicted bits, not the live link queue, decide the causal exit.
    RouteView predicted = view_a;
    predicted.ddv_predicted_waiting_bits[index(Direction::north)] = 60'000;
    const auto diverted = scratch.select(
        RoutingKind::ddv_causal_pred, predicted, legal_actions(predicted));
    require(diverted == Action::south,
            "causal prediction did not use predicted waiting bits");
}

void test_loop_escape_prefers_strict_progress_after_threshold() {
    const Topology topology(trap_topology());
    const std::array<std::uint64_t, 1> served{1};
    LocalCache cache(4, 4, true);
    std::array<float, 4> cycle_potential{};
    cycle_potential.fill(0.001F);
    std::array<float, 4> progress_potential{};
    progress_potential.fill(0.5F);
    Advertisement north_ad =
        make_advertisement(SatId{1}, 0.0, served, cycle_potential);
    Advertisement south_ad =
        make_advertisement(SatId{2}, 0.0, served, cycle_potential);
    Advertisement progress_ad =
        make_advertisement(SatId{3}, 0.0, served, progress_potential);
    require(cache.receive(north_ad, 0.0, 1), "north ad rejected");
    require(cache.receive(south_ad, 0.0, 1), "south ad rejected");
    require(cache.receive(progress_ad, 0.0, 1), "progress ad rejected");

    // Orbital geometry: 0->3 is strict progress; the 0-1-2 cycle is detour.
    std::vector<std::array<double, 4>> orbital(4);
    for (auto& row : orbital) {
        row.fill(infinity);
    }
    auto set_edge = [&](SatId from, Direction direction, double delay) {
        orbital[from.value][index(direction)] = delay;
    };
    set_edge(SatId{0}, Direction::north, 0.001);
    set_edge(SatId{1}, Direction::south, 0.001);
    set_edge(SatId{0}, Direction::south, 0.001);
    set_edge(SatId{2}, Direction::north, 0.001);
    set_edge(SatId{1}, Direction::east, 0.002);
    set_edge(SatId{2}, Direction::west, 0.002);
    set_edge(SatId{0}, Direction::east, 0.04);
    set_edge(SatId{3}, Direction::west, 0.04);

    auto links = available_links();
    links[index(Direction::north)].propagation_s = 0.001;
    links[index(Direction::south)].propagation_s = 0.001;
    links[index(Direction::east)].propagation_s = 0.04;
    links[index(Direction::north)].delay_s = 0.001;
    links[index(Direction::south)].delay_s = 0.001;
    links[index(Direction::east)].delay_s = 0.04;
    RouteView view = make_view(SatId{0}, 1.0, topology, cache, 4, links);
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = orbital;
    view.orbital_snapshot_at = 1.0;

    RouteScratch scratch(4, 4);
    // Soft penalty regime (hop_count = 10 -> 0.010s penalty): when a congested
    // progress exit is far worse (0.538s > 0.010s), long-haul detouring stays
    // allowed instead of blindly slamming into a congested link.
    view.hop_count = 10;
    require(scratch.select(RoutingKind::ddv_loop_escape, view,
                           legal_actions(view)) == Action::north,
            "loop escape hard-blocked a legitimate detour at hop 10");

    // Soft penalty breaks a small stale-potential cycle margin (0.004s < 0.010s)
    // already at hop 10 without needing emergency rescue.
    LocalCache soft_cache(4, 4, true);
    std::array<float, 4> small_gap_potential{};
    small_gap_potential.fill(0.005F);
    require(soft_cache.receive(make_advertisement(SatId{1}, 0.0, served, cycle_potential), 0.0, 1),
            "soft north ad rejected");
    require(soft_cache.receive(make_advertisement(SatId{2}, 0.0, served, cycle_potential), 0.0, 1),
            "soft south ad rejected");
    require(soft_cache.receive(make_advertisement(SatId{3}, 0.0, served, small_gap_potential), 0.0, 1),
            "soft progress ad rejected");
    auto soft_links = links;
    soft_links[index(Direction::east)].propagation_s = 0.001;
    soft_links[index(Direction::east)].delay_s = 0.001;
    RouteView soft_view = make_view(SatId{0}, 1.0, topology, soft_cache, 4, soft_links);
    soft_view.orbital_destination_sat = SatId{3};
    soft_view.orbital_link_delay_s = orbital;
    soft_view.orbital_snapshot_at = 1.0;
    soft_view.hop_count = 10;
    require(scratch.select(RoutingKind::ddv, soft_view, legal_actions(soft_view)) == Action::north,
            "plain ddv unexpectedly escaped small stale margin");
    require(scratch.select(RoutingKind::ddv_loop_escape, soft_view, legal_actions(soft_view)) == Action::east,
            "soft escalating penalty failed to escape small stale margin at hop 10");

    // Emergency loop rescue (hop_count >= 28): breaks even a large 0.5s stale
    // potential trap well before max_hops=64.
    view.hop_count = 28;
    require(scratch.select(RoutingKind::ddv, view,
                           legal_actions(view)) == Action::north,
            "plain ddv unexpectedly left the cyclic trap");
    require(scratch.select(RoutingKind::ddv_loop_escape, view,
                           legal_actions(view)) == Action::east,
            "loop escape did not rescue trapped packet at hop 28");

    // Only detour exits exist: never deadlock or invent an illegal action.
    view.links[index(Direction::east)].available = false;
    const ActionMask detour_mask = legal_actions(view);
    require(detour_mask[index(Action::north)] &&
                detour_mask[index(Action::south)],
            "detour exits not legal");
    const auto detour = scratch.select(RoutingKind::ddv_loop_escape, view,
                                       detour_mask);
    require(detour.has_value() &&
                (*detour == Action::north || *detour == Action::south),
            "loop escape deadlocked without a strict-progress exit");
}

SimConfig burst_config(RoutingKind routing) {
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.links[0].buffer_bits = 60'000;
    config.links[0].constant_bps = 1'000'000.0;
    config.links[1].buffer_bits = 1'000'000;
    config.links[1].constant_bps = 1'000'000'000.0;
    config.links[2].buffer_bits = 1'000'000;
    config.links[2].constant_bps = 1'000'000'000.0;
    config.control.enabled = true;
    config.control.enable_ddv = true;
    config.control.interval_s = 0.05;
    config.control.ttl_s = 10.0;
    config.control.vis_k = 2;
    config.control.local_telemetry_mode = LocalTelemetryMode::snapshot;
    config.duration_s = 0.2;
    config.max_hops = 16;
    config.tie_break = TieBreak::fixed;
    config.max_pending_events = 200'000;
    config.max_processed_events = 2'000'000;
    config.packet_pool_capacity = 256;
    (void)routing;
    return config;
}

RunSummary run_burst(RoutingKind routing) {
    const SimConfig config = burst_config(routing);
    std::vector<PacketArrival> trace;
    for (std::uint32_t i = 0; i < 10; ++i) {
        trace.push_back(PacketArrival{
            0.06, CellId{0}, CellId{1}, 12'000, FlowId{0}});
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    Kernel kernel(config, cells, trace, {}, routing, LearningConfig{},
                  nullptr, nullptr,
                  symmetric_diamond_ephemeris(config.duration_s),
                  Topology(diamond_topology()));
    kernel.run_until(config.duration_s);
    return kernel.finalize();
}

void test_snapshot_burst_distribution_and_conservation() {
    const RunSummary plain = run_burst(RoutingKind::ddv);
    const RunSummary causal = run_burst(RoutingKind::ddv_causal_pred);
    const std::size_t drops = static_cast<std::size_t>(Fate::isl_queue_full);
    require(causal.ledger.emitted_packets == 10 &&
                causal.ledger.emitted_bits == 120'000,
            "causal burst emission accounting mismatch");
    require(causal.ledger.packets[drops] < plain.ledger.packets[drops],
            "causal prediction did not reduce snapshot herd overflow");
    std::uint64_t packets = 0;
    Bits bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        packets += causal.ledger.packets[i];
        bits += causal.ledger.bits[i];
    }
    require(packets == causal.ledger.emitted_packets &&
                bits == causal.ledger.emitted_bits,
            "causal burst violated packet/bit conservation");
}

SimConfig trap_config() {
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 10.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    for (LinkConfig& link : config.links) {
        link.buffer_bits = 1'000'000;
        link.constant_bps = 1'000'000'000.0;
    }
    config.control.enabled = true;
    config.control.enable_ddv = true;
    config.control.interval_s = 1.0;
    config.control.ttl_s = 10.0;
    config.control.vis_k = 1;
    config.duration_s = 0.2;
    config.max_hops = 64;
    config.tie_break = TieBreak::fixed;
    config.max_pending_events = 200'000;
    config.max_processed_events = 2'000'000;
    config.packet_pool_capacity = 128;
    return config;
}

RunSummary run_trap(RoutingKind routing) {
    const SimConfig config = trap_config();
    const std::vector<PacketArrival> trace{
        PacketArrival{0.001, CellId{0}, CellId{1}, 1'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    Kernel kernel(config, cells, trace, {}, routing, LearningConfig{},
                  nullptr, nullptr, trap_ephemeris(config.duration_s),
                  Topology(trap_topology()));
    kernel.run_until(config.duration_s);
    return kernel.finalize();
}

void test_loop_escape_breaks_kernel_cycle_trap() {
    const RunSummary plain = run_trap(RoutingKind::ddv);
    const RunSummary escaping = run_trap(RoutingKind::ddv_loop_escape);
    const std::size_t delivered = static_cast<std::size_t>(Fate::delivered);
    const std::size_t hop_limit = static_cast<std::size_t>(Fate::hop_limit);
    require(plain.ledger.packets[delivered] == 0 &&
                plain.ledger.packets[hop_limit] == 1,
            "plain ddv did not hit the synthetic cyclic potential trap");
    require(escaping.ledger.packets[delivered] == 1,
            "loop escape did not deliver the trapped packet");
    require(escaping.ledger.emitted_packets == 1 &&
                escaping.ledger.emitted_bits == 1'000,
            "loop escape emission accounting mismatch");
    std::uint64_t packets = 0;
    Bits bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        packets += escaping.ledger.packets[i];
        bits += escaping.ledger.bits[i];
    }
    require(packets == escaping.ledger.emitted_packets &&
                bits == escaping.ledger.emitted_bits,
            "loop escape violated packet/bit conservation");
}

void test_validation_rejects_new_kinds_without_ddv_control() {
    const std::vector<PacketArrival> empty_trace;
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    for (RoutingKind routing :
         {RoutingKind::ddv_causal_pred, RoutingKind::ddv_loop_escape}) {
        for (const bool enabled : {true, false}) {
            SimConfig config = trap_config();
            config.control.enabled = enabled;
            config.control.enable_ddv = !enabled;
            expect_throw<std::invalid_argument>(
                [&] {
                    Kernel kernel(config, cells, empty_trace, {}, routing,
                                  LearningConfig{}, nullptr, nullptr,
                                  trap_ephemeris(config.duration_s),
                                  Topology(trap_topology()));
                    (void)kernel;
                },
                "missing control or enable_ddv was accepted");
        }
        SimConfig config = trap_config();
        config.control.enabled = false;
        config.control.enable_ddv = false;
        expect_throw<std::invalid_argument>(
            [&] {
                Kernel kernel(config, cells, empty_trace, {}, routing,
                              LearningConfig{}, nullptr, nullptr,
                              trap_ephemeris(config.duration_s),
                              Topology(trap_topology()));
                (void)kernel;
            },
            "disabled control and enable_ddv was accepted");
    }
}

} // namespace

int main() {
    try {
        test_causal_prediction_ignores_live_queues();
        test_loop_escape_prefers_strict_progress_after_threshold();
        test_snapshot_burst_distribution_and_conservation();
        test_loop_escape_breaks_kernel_cycle_trap();
        test_validation_rejects_new_kinds_without_ddv_control();
    } catch (const std::exception& error) {
        std::cerr << "test_mechanism_baselines=fail: " << error.what() << '\n';
        return 1;
    }
    std::cout << "test_mechanism_baselines=pass\n";
    return 0;
}
