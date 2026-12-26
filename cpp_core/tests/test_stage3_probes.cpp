#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Exception, class Function>
void expect_throw(Function&& function, const char* message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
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

SimConfig base_config(std::uint32_t satellites) {
    SimConfig config;
    config.orbit.satellites = satellites;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.control.enabled = false;
    config.duration_s = 0.2;
    config.max_hops = 12;
    config.max_pending_events = 10'000;
    config.max_processed_events = 1'000'000;
    config.packet_pool_capacity = 128;
    config.links[0].constant_bps = 120'000'000.0;
    config.links[0].buffer_bits = 480'000;
    config.links[1].constant_bps = 120'000'000.0;
    config.links[1].buffer_bits = 48'000;
    config.links[2].constant_bps = 120'000'000.0;
    config.links[2].buffer_bits = 48'000;
    return config;
}

std::vector<Neighbors> triangle_topology() {
    std::vector<Neighbors> adjacency(3);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{2};
    adjacency[2][index(Direction::west)] = SatId{1};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    return adjacency;
}

std::vector<Neighbors> link_topology() {
    std::vector<Neighbors> adjacency(2);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    return adjacency;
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

std::vector<Neighbors> long_detour_topology() {
    std::vector<Neighbors> adjacency(6);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[1][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{1};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[2][index(Direction::south)] = SatId{4};
    adjacency[4][index(Direction::north)] = SatId{2};
    adjacency[4][index(Direction::south)] = SatId{5};
    adjacency[5][index(Direction::north)] = SatId{4};
    adjacency[5][index(Direction::south)] = SatId{3};
    adjacency[3][index(Direction::north)] = SatId{5};
    return adjacency;
}

std::array<LinkState, 4> available_links(Bits waiting = 0,
                                         Bits buffer = 10'000) {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{waiting, buffer, 0.01, true, 0, DropPolicy::drop_tail,
                         1'000'000.0, 0.002};
    }
    return links;
}

void advertise_period(LocalCache& cache, SatId origin, float load,
                      Time generated_at) {
    const std::array<std::uint64_t, 1> words{0};
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = generated_at + 100.0;
    advertisement.queue_bits.fill(0);
    advertisement.delay_s.fill(infinity);
    advertisement.position_km = Vec3{1.0, 2.0, 3.0};
    advertisement.access_load = 0.0F;
    advertisement.serve_cells = words;
    advertisement.has_period_mean_occupancy = true;
    advertisement.period_mean_occupancy.fill(load);
    require(cache.receive(advertisement, generated_at, 1),
            "stage3 BRACE advertisement rejected");
}

std::optional<Action> loop_plugin(const RouteView& view, ActionMask legal,
                                  void*) {
    const std::array<Direction, 3> sequence{
        Direction::north, Direction::east, Direction::north};
    if (view.sat.value < sequence.size()) {
        const Action choice = action(sequence[view.sat.value]);
        if (legal[index(choice)]) {
            return choice;
        }
    }
    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    return std::nullopt;
}

void test_packet_revisit_diagnostics() {
    SimConfig config = base_config(3);
    config.max_hops = 10;
    config.tabu_history_len = 0;
    config.duration_s = 0.5;
    config.diag_track_packet_revisit = true;
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{1}, 1'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::vector<Vec3> positions{
        Vec3{6921.0, 0.0, 0.0}, Vec3{6900.0, 300.0, 0.0},
        Vec3{6900.0, -300.0, 0.0}};
    const Topology topology(triangle_topology());
    {
        Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                      LearningConfig{}, loop_plugin, nullptr,
                      static_ephemeris(config.duration_s, positions), topology);
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require(summary.ledger.packets[static_cast<std::size_t>(Fate::hop_limit)] > 0,
                "loop fixture did not produce hop_limit drops");
        require(summary.steady_hop_limit_with_revisit_packets > 0,
                "revisit diagnostic missed a cycling packet");
        require(summary.steady_hop_limit_mean_unique_sats > 0.0 &&
                    summary.steady_hop_limit_mean_unique_sats < 64.0,
                "revisit unique-satellite mean was outside expectation");
    }
    {
        config.diag_track_packet_revisit = false;
        Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                      LearningConfig{}, loop_plugin, nullptr,
                      static_ephemeris(config.duration_s, positions), topology);
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require(summary.ledger.packets[static_cast<std::size_t>(Fate::hop_limit)] > 0,
                "off-mode loop fixture did not produce hop_limit drops");
        require(summary.steady_hop_limit_with_revisit_packets == 0,
                "off-mode revisit count was nonzero");
        require(summary.steady_hop_limit_mean_unique_sats == 0.0,
                "off-mode revisit mean was nonzero");
    }
}

void test_hold_reason_attribution() {
    const std::vector<Vec3> positions{
        Vec3{6921.0, 0.0, 0.0}, Vec3{6900.0, 300.0, 0.0}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{1}, 1'000, FlowId{0}}};
    const Topology topology(link_topology());
    {
        SimConfig config = base_config(2);
        config.duration_s = 0.05;
        Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_delay,
                      LearningConfig{}, nullptr, nullptr,
                      static_ephemeris(config.duration_s, positions), topology);
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        const auto& diag = summary.held_reason_diag;
        const std::size_t reason =
            static_cast<std::size_t>(HoldReason::sp_no_path);
        require(diag.hold_calls[reason] >= 1,
                "shortest_delay no-route hold was not classified as sp_no_path");
        require(diag.unique_held_packets[reason] == 1,
                "sp_no_path unique packet count was wrong");
        require(diag.held_wait_s[reason] > 0.0,
                "sp_no_path held wait was not attributed");
        require(diag.hold_calls[static_cast<std::size_t>(
                    HoldReason::strict_progress_failed)] == 0,
                "sp_no_path hold contaminated strict_progress_failed");
    }
    {
        SimConfig config = base_config(2);
        config.duration_s = 0.05;
        Kernel kernel(config, cells, trace, {}, RoutingKind::skylink_mab,
                      LearningConfig{}, nullptr, nullptr,
                      static_ephemeris(config.duration_s, positions), topology);
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        const auto& diag = summary.held_reason_diag;
        const std::size_t reason =
            static_cast<std::size_t>(HoldReason::strict_progress_failed);
        require(diag.hold_calls[reason] >= 1,
                "progress fallback hold was not classified as strict_progress_failed");
        require(diag.unique_held_packets[reason] == 1,
                "strict_progress_failed unique packet count was wrong");
        require(diag.held_wait_s[reason] > 0.0,
                "strict_progress_failed held wait was not attributed");
    }
    {
        SimConfig config = base_config(1);
        config.duration_s = 0.5;
        config.links[2].constant_bps = 1'000.0;
        config.links[2].buffer_bits = 1'000;
        const std::array downlink_cells{GroundPoint{0.0, 0.0}};
        const std::array downlink_trace{
            PacketArrival{0.0, CellId{0}, CellId{0}, 1'000, FlowId{0}},
            PacketArrival{0.001, CellId{0}, CellId{0}, 1'000, FlowId{0}},
            PacketArrival{0.002, CellId{0}, CellId{0}, 1'000, FlowId{0}}};
        Kernel kernel(config, downlink_cells, downlink_trace, {},
                      RoutingKind::shortest_hop, LearningConfig{}, nullptr,
                      nullptr,
                      static_ephemeris(config.duration_s, {Vec3{6921.0, 0.0, 0.0}}),
                      Topology(std::vector<Neighbors>(1)));
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        const auto& diag = summary.held_reason_diag;
        const std::size_t reason =
            static_cast<std::size_t>(HoldReason::downlink_full);
        require(diag.hold_calls[reason] >= 1,
                "full downlink hold was not classified as downlink_full");
        require(diag.unique_held_packets[reason] >= 1,
                "downlink_full unique packet count was zero");
        require(diag.held_wait_s[reason] > 0.0,
                "downlink_full held wait was not attributed");
    }
}

void test_tabu_history_and_full_mode() {
    SimConfig config = base_config(3);
    config.tabu_history_len = 8;
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{1}, 1'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::vector<Vec3> positions{
        Vec3{6921.0, 0.0, 0.0}, Vec3{6900.0, 300.0, 0.0},
        Vec3{6900.0, -300.0, 0.0}};
    {
        Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                      LearningConfig{}, nullptr, nullptr,
                      static_ephemeris(config.duration_s, positions),
                      Topology(triangle_topology()));
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require(summary.ledger.emitted_packets == 1,
                "tabu_history_len=8 fixture did not emit");
    }
    SimConfig too_large = config;
    too_large.tabu_history_len = 9;
    expect_throw<std::invalid_argument>(
        [&] {
            Kernel kernel(too_large, cells, trace, {}, RoutingKind::shortest_hop,
                          LearningConfig{}, nullptr, nullptr,
                          static_ephemeris(too_large.duration_s, positions),
                          Topology(triangle_topology()));
        },
        "tabu_history_len=9 was accepted");

    // Full-history mode on ddv with a cyclic plugin forces tabu fallbacks.
    SimConfig full = base_config(3);
    full.max_hops = 12;
    full.duration_s = 0.5;
    full.tabu_history_len = 8;
    full.tabu_history_mode = TabuHistoryMode::full;
    full.control.enabled = true;
    full.control.enable_ddv = true;
    Kernel full_kernel(full, cells, trace, {}, RoutingKind::ddv,
                       LearningConfig{}, loop_plugin, nullptr,
                       static_ephemeris(full.duration_s, positions),
                       Topology(triangle_topology()));
    full_kernel.run_until(full.duration_s);
    const RunSummary full_summary = full_kernel.finalize();
    require(full_summary.tabu_fallback_count > 0,
            "full tabu history never counted an all-visited fallback");

    const Topology topology(diamond_topology());
    LocalCache cache(4, 1);
    RouteView view{
        .sat = SatId{0},
        .dst = CellId{0},
        .now = 1.0,
        .packet_bits = 100,
        .direct_delivery = false,
        .previous = std::nullopt,
        .links = available_links(),
        .topology = topology,
        .cache = cache,
    };
    view.tabu_history_full = true;
    const std::array visited_one{SatId{0}, SatId{1}};
    view.visited_sats = visited_one;
    std::uint64_t fallbacks = 0;
    view.tabu_fallback_count = &fallbacks;
    ActionMask mask = legal_actions(view);
    require(mask[index(Action::north)] == false &&
                mask[index(Action::south)] == true &&
                fallbacks == 0,
            "full tabu history did not exclude a visited peer");
    const std::array visited_all{SatId{0}, SatId{1}, SatId{2}};
    view.visited_sats = visited_all;
    mask = legal_actions(view);
    require(mask[index(Action::north)] && mask[index(Action::south)] &&
                fallbacks == 1,
            "full tabu history did not fall back to the unmasked mask");
}

void test_brace_history_len_cap() {
    const Topology topology(diamond_topology());
    LocalCache cache(4, 1);
    std::vector<std::array<double, 4>> table(4);
    for (auto& row : table) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 4; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)]) {
                table[sat][index(direction)] = 0.01;
            }
        }
    }
    RouteView view{
        .sat = SatId{0},
        .dst = CellId{0},
        .now = 1.0,
        .packet_bits = 100,
        .direct_delivery = false,
        .previous = std::nullopt,
        .links = available_links(),
        .topology = topology,
        .cache = cache,
    };
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 1.0;
    view.brace_kappa = 0.0;
    view.tie_break = TieBreak::fixed;
    view.brace_frozen_slow_weights =
        std::array<double, 4>{0.999, 1e-8, 0.0, 0.0};
    const std::array visited{SatId{1}, SatId{3}, SatId{3}, SatId{0}};
    view.visited_sats = visited;
    RouteScratch scratch(4, 1);
    view.brace_history_len = 2;
    const auto capped =
        scratch.select(RoutingKind::brace_control, view, legal_actions(view));
    require(capped == action(Direction::north),
            "brace_history_len=2 still masked an older visited satellite");
    view.brace_history_len = -1;
    const auto legacy =
        scratch.select(RoutingKind::brace_control, view, legal_actions(view));
    require(legacy == action(Direction::south),
            "legacy BRACE history did not keep masking the old visited satellite");
}

void test_ddv_local_queue_snapshot() {
    std::vector<Neighbors> adjacency(3);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    const Topology topology(adjacency);
    LocalCache cache(3, 1, true);
    const std::array<float, 1> potential{0.0F};
    for (SatId origin : {SatId{1}, SatId{2}}) {
        Advertisement advertisement{};
        advertisement.origin = origin;
        advertisement.generated_at = 0.0;
        advertisement.expires_at = 100.0;
        advertisement.queue_bits.fill(0);
        advertisement.delay_s.fill(infinity);
        advertisement.position_km = Vec3{1.0, 2.0, 3.0};
        advertisement.access_load = 0.0F;
        const std::array<std::uint64_t, 1> words{0};
        advertisement.serve_cells = words;
        advertisement.cell_potential = potential;
        require(cache.receive(advertisement, 0.5, 1),
                "DDV snapshot advertisement rejected");
    }
    RouteView view{
        .sat = SatId{0},
        .dst = CellId{0},
        .now = 1.0,
        .packet_bits = 100,
        .direct_delivery = false,
        .previous = std::nullopt,
        .links = available_links(0, 100'000),
        .topology = topology,
        .cache = cache,
    };
    view.tie_break = TieBreak::fixed;
    view.ddv_waiting_bits = std::array<Bits, 4>{0, 15'000, 0, 0};
    view.ddv_snapshot_age_s = 0.020;
    view.ddv_local_queue_from_adv = true;
    DdvDiagnostics diagnostics{};
    view.ddv_diag = &diagnostics;
    RouteScratch scratch(3, 1);
    const auto saved_links = view.links;
    const ActionMask legal = legal_actions(view);
    require(scratch.select(RoutingKind::ddv, view, legal) ==
                action(Direction::north),
            "DDV snapshot did not prefer the empty snapshot port");
    for (std::size_t i = 0; i < 4; ++i) {
        require(view.links[i].waiting_bits == saved_links[i].waiting_bits,
                "DDV snapshot mutated RouteView link waiting bits");
    }
    require(diagnostics.mean_local_queue_age_s == 0.020,
            "DDV mean local queue age was not recorded");

    RouteView live = view;
    live.ddv_local_queue_from_adv = false;
    live.links[0].waiting_bits = 15'000;
    live.links[1].waiting_bits = 0;
    require(scratch.select(RoutingKind::ddv, live, legal_actions(live)) ==
                action(Direction::south),
            "legacy DDV did not use live link queues");

    SimConfig bad = base_config(3);
    bad.control.ddv_local_queue_from_adv = true;
    bad.control.enabled = false;
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{1}, 1'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.1, 0.1}};
    expect_throw<std::invalid_argument>(
        [&] {
            Kernel kernel(bad, cells, trace, {}, RoutingKind::ddv,
                          LearningConfig{}, nullptr, nullptr,
                          static_ephemeris(bad.duration_s,
                                           {Vec3{6921.0, 0.0, 0.0},
                                            Vec3{6900.0, 300.0, 0.0},
                                            Vec3{6900.0, -300.0, 0.0}}),
                          Topology(adjacency));
        },
        "ddv_local_queue_from_adv with disabled control was accepted");

    SimConfig kernel_config = base_config(3);
    kernel_config.duration_s = 0.35;
    kernel_config.control.enabled = true;
    kernel_config.control.enable_ddv = true;
    kernel_config.control.ddv_local_queue_from_adv = true;
    kernel_config.control.interval_s = 0.05;
    kernel_config.routing_params.attempt_isl_admission = true;
    const std::array kernel_trace{
        PacketArrival{0.0, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.011, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.022, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.033, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.044, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.061, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.072, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.083, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.094, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.111, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.122, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.133, CellId{0}, CellId{1}, 1'000, FlowId{0}}};
    const std::array kernel_cells{GroundPoint{0.0, 0.0},
                                  GroundPoint{0.0, 180.0}};
    Kernel kernel(
        kernel_config, kernel_cells, kernel_trace, {}, RoutingKind::ddv,
        LearningConfig{}, nullptr, nullptr,
        static_ephemeris(kernel_config.duration_s,
                         {Vec3{6921.0, 0.0, 0.0}, Vec3{6900.0, 300.0, 0.0},
                          Vec3{6900.0, -300.0, 0.0}}),
        Topology(adjacency));
    kernel.run_until(kernel_config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.ddv_diag.decisions > 0,
            "DDV snapshot kernel fixture made no decisions");
    require(summary.ddv_diag.mean_local_queue_age_s > 0.0,
            "kernel DDV mean local queue age was not positive");
}

std::vector<Neighbors> swap_axes(std::vector<Neighbors> adjacency) {
    std::vector<Neighbors> permuted(adjacency.size());
    for (std::size_t sat = 0; sat < adjacency.size(); ++sat) {
        for (std::size_t direction = 0; direction < 4; ++direction) {
            const std::size_t mapped = direction == 0 ? 1
                                       : direction == 1 ? 0
                                       : direction == 2 ? 3
                                                        : 2;
            permuted[sat][mapped] = adjacency[sat][direction];
        }
    }
    return permuted;
}

void test_canonical_peer_order_control_invariance() {
    const auto adjacency = diamond_topology();
    const auto permuted = swap_axes(adjacency);
    SimConfig config = base_config(4);
    config.duration_s = 0.2;
    config.control.enabled = true;
    config.control.interval_s = 0.05;
    config.control.canonical_peer_order = true;
    const std::array trace{
        PacketArrival{0.01, CellId{0}, CellId{1}, 1'000, FlowId{0}},
        PacketArrival{0.05, CellId{0}, CellId{1}, 1'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.1, 0.1}};
    const std::vector<Vec3> positions{
        Vec3{6921.0, 0.0, 0.0}, Vec3{6900.0, 300.0, 0.0},
        Vec3{6900.0, -300.0, 0.0}, Vec3{6900.0, 0.0, 300.0}};
    Kernel base(config, cells, trace, {}, RoutingKind::shortest_hop,
                LearningConfig{}, nullptr, nullptr,
                static_ephemeris(config.duration_s, positions),
                Topology(adjacency));
    Kernel relabeled(config, cells, trace, {}, RoutingKind::shortest_hop,
                     LearningConfig{}, nullptr, nullptr,
                     static_ephemeris(config.duration_s, positions),
                     Topology(permuted));
    base.run_until(config.duration_s);
    relabeled.run_until(config.duration_s);
    const RunSummary lhs = base.finalize();
    const RunSummary rhs = relabeled.finalize();
    require(lhs.control.generated == rhs.control.generated &&
                lhs.control.transmissions == rhs.control.transmissions &&
                lhs.control.received == rhs.control.received &&
                lhs.control.expired == rhs.control.expired &&
                lhs.control.dropped == rhs.control.dropped &&
                lhs.control.accepted_cache_updates ==
                    rhs.control.accepted_cache_updates &&
                lhs.control.max_aoi_s == rhs.control.max_aoi_s &&
                lhs.control.emitted_control_bits ==
                    rhs.control.emitted_control_bits,
            "canonical peer order control plane changed under reciprocal relabeling");
}

void test_brace_frozen_detour_limit_and_missing_adv() {
    // Missing-advertisement port must not be counted as no-port-below-a1.
    {
        const Topology topology(diamond_topology());
        LocalCache cache(4, 1);
        advertise_period(cache, SatId{2}, 0.9F, 0.5);
        std::vector<std::array<double, 4>> table(4);
        for (auto& row : table) {
            row.fill(infinity);
        }
        for (std::uint32_t sat = 0; sat < 4; ++sat) {
            for (Direction direction : directions) {
                if (topology.neighbors(SatId{sat})[index(direction)]) {
                    table[sat][index(direction)] = 0.01;
                }
            }
        }
        RouteView view{
            .sat = SatId{0},
            .dst = CellId{0},
            .now = 1.0,
            .packet_bits = 100,
            .direct_delivery = false,
            .previous = std::nullopt,
            .links = available_links(),
            .topology = topology,
            .cache = cache,
        };
        view.orbital_destination_sat = SatId{3};
        view.orbital_link_delay_s = table;
        view.orbital_snapshot_at = 0.5;
        view.brace_kappa = 0.0;
        BraceDiagnostics diagnostics{};
        view.brace_diag = &diagnostics;
        RouteScratch scratch(4, 1);
        (void)scratch.select(RoutingKind::brace_control, view,
                             legal_actions(view));
        require(diagnostics.missing_adv_count > 0,
                "BRACE diagnostics did not count the missing advertisement");
        require(diagnostics.no_port_below_a1_count == 0,
                "BRACE diagnostics counted a missing advertisement as saturated");
    }
    // Frozen slow weights must still enforce brace_max_detour_hops.
    {
        const Topology topology(long_detour_topology());
        LocalCache cache(6, 1);
        std::vector<std::array<double, 4>> table(6);
        for (auto& row : table) {
            row.fill(infinity);
        }
        for (std::uint32_t sat = 0; sat < 6; ++sat) {
            for (Direction direction : directions) {
                if (topology.neighbors(SatId{sat})[index(direction)]) {
                    table[sat][index(direction)] = 0.01;
                }
            }
        }
        RouteView view{
            .sat = SatId{0},
            .dst = CellId{0},
            .now = 1.0,
            .packet_bits = 100,
            .direct_delivery = false,
            .previous = std::nullopt,
            .links = available_links(),
            .topology = topology,
            .cache = cache,
        };
        view.orbital_destination_sat = SatId{3};
        view.orbital_link_delay_s = table;
        view.orbital_snapshot_at = 1.0;
        view.brace_kappa = 0.0;
        view.tie_break = TieBreak::fixed;
        view.brace_frozen_slow_weights =
            std::array<double, 4>{1e-8, 0.99999999, 0.0, 0.0};
        view.brace_max_detour_hops = 1;
        RouteScratch scratch(6, 1);
        require(scratch.select(RoutingKind::brace_control, view,
                               legal_actions(view)) == action(Direction::north),
                "frozen BRACE weights bypassed brace_max_detour_hops");
        view.brace_max_detour_hops = 2;
        require(scratch.select(RoutingKind::brace_control, view,
                               legal_actions(view)) == action(Direction::south),
                "frozen BRACE weights did not allow a port within the detour limit");
    }
}

void test_full_tabu_with_zero_ring_len_survives_dead_end() {
    // 2-satellite line 0 -- 1: packet arrives at 0, hops to 1 (dead end where
    // the only available exit is immediate reverse hop back to 0). With
    // tabu_history_mode=full and tabu_history_len=0, legal_actions falls back
    // to the reverse hop and mask_for_route_view must NOT throw logic_error.
    SimConfig config = base_config(2);
    config.duration_s = 1.0;
    config.tabu_history_mode = TabuHistoryMode::full;
    config.tabu_history_len = 0;
    config.max_hops = 6;
    const Topology topology(link_topology());
    const std::vector<Vec3> positions{
        Vec3{6921.0, 0.0, 0.0}, Vec3{6900.0, 300.0, 0.0}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.1, CellId{0}, CellId{1}, 1'000, FlowId{1}},
    };
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr,
                  static_ephemeris(config.duration_s, positions), topology);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.ledger.emitted_packets == 1,
            "full-tabu dead-end test did not emit packet");
}

void test_hold_reason_transition_preserves_tail_held_conservation() {
    // Force a single delivered packet to transition between two hold reasons
    // while continuously held on a 3-satellite chain 0 -- 1 -- 2:
    //  t in [0.05, 0.12]: sat 0 ISL down -> no_physical_exit
    //  t in [0.12, 0.26]: sat 0--1 ISL up, sat 2 node down -> sp_no_path
    //  t >= 0.26: sat 2 up & advertises dst cell -> delivered!
    SimConfig config = base_config(3);
    config.duration_s = 1.0;
    config.control.enabled = true;
    config.control.interval_s = 0.02;
    config.control.ttl_s = 0.05;
    config.control.vis_k = 3;
    config.warmup_s = 0.0;
    std::vector<Neighbors> chain(3);
    chain[0][index(Direction::north)] = SatId{1};
    chain[1][index(Direction::south)] = SatId{0};
    chain[1][index(Direction::north)] = SatId{2};
    chain[2][index(Direction::south)] = SatId{1};
    const Topology topology(chain);
    const std::vector<Vec3> positions{
        Vec3{6921.0, 0.0, 0.0},
        Vec3{0.0, 6921.0, 0.0},
        Vec3{-6921.0, 0.0, 0.0},
    };
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::vector<OutageEvent> outages{
        OutageEvent{OutageKind::isl, 0, 0.0, 0.12, 0.0},
        OutageEvent{OutageKind::isl, 1, 0.0, 0.12, 0.0},
        OutageEvent{OutageKind::isl, 2, 0.0, 0.12, 0.0},
        OutageEvent{OutageKind::isl, 3, 0.0, 0.12, 0.0},
        OutageEvent{OutageKind::node, 2, 0.0, 0.26, 0.0},
    };
    const std::array trace{
        PacketArrival{0.05, CellId{0}, CellId{1}, 1'000, FlowId{1}},
    };
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_delay,
                  LearningConfig{}, nullptr, nullptr,
                  static_ephemeris(config.duration_s, positions), topology);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    const std::uint64_t delivered =
        summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)];
    require(delivered == 1,
            "hold-reason transition test packet was not delivered");
    const std::size_t no_exit =
        static_cast<std::size_t>(HoldReason::no_physical_exit);
    const std::size_t sp_no =
        static_cast<std::size_t>(HoldReason::sp_no_path);
    require(summary.held_reason_diag.tail1pct_held_wait_s[no_exit] > 0.01 &&
                summary.held_reason_diag.tail1pct_held_wait_s[sp_no] > 0.01,
            "expected nonzero held wait in both no_physical_exit and sp_no_path");
    double reason_tail_sum = 0.0;
    for (double value : summary.held_reason_diag.tail1pct_held_wait_s) {
        reason_tail_sum += value;
    }
    require(std::abs(summary.tail1pct_mean_held_s - reason_tail_sum) < 1e-9,
            "tail1pct_mean_held_s diverged from sum(tail1pct_held_wait_s) after hold-reason transition");
}

void test_permuted_walker_topology_preserves_orbit_for_llb_and_dbpr_ddd() {
    OrbitConfig orbit{};
    orbit.satellites = 6;
    orbit.planes = 2;
    orbit.topology_kind = TopologyKind::grid_4isl;
    const Topology canonical(orbit);
    // Swap N<->E and S<->W reciprocally on every satellite (valid automorphism of port labels).
    std::vector<Neighbors> permuted(orbit.satellites);
    for (std::uint32_t sat = 0; sat < orbit.satellites; ++sat) {
        const Neighbors& row = canonical.neighbors(SatId{sat});
        permuted[sat][index(Direction::north)] = row[index(Direction::east)];
        permuted[sat][index(Direction::south)] = row[index(Direction::west)];
        permuted[sat][index(Direction::east)] = row[index(Direction::north)];
        permuted[sat][index(Direction::west)] = row[index(Direction::south)];
    }
    Topology permuted_topology(permuted, orbit);
    require(permuted_topology.orbit().has_value(),
            "permuted Walker topology lost orbit metadata");

    // 1) Verify LLB selects the exact same physical neighbor SatId under port permutation.
    LocalCache cache(orbit.satellites, 2, false);
    const auto links = available_links();
    RouteScratch scratch(orbit.satellites, 2);
    for (std::uint32_t sat = 0; sat < orbit.satellites; ++sat) {
        for (std::uint32_t anchor = 0; anchor < orbit.satellites; ++anchor) {
            if (sat == anchor) {
                continue;
            }
            RouteView view_c{
                .sat = SatId{sat},
                .dst = CellId{0},
                .now = 0.5,
                .packet_bits = 1'000,
                .direct_delivery = false,
                .previous = std::nullopt,
                .links = links,
                .topology = canonical,
                .cache = cache,
            };
            view_c.destination_anchor = SatId{anchor};
            view_c.flow_id = FlowId{7};
            const auto act_c = scratch.select(RoutingKind::llb, view_c,
                                              legal_actions(view_c));
            RouteView view_p{
                .sat = SatId{sat},
                .dst = CellId{0},
                .now = 0.5,
                .packet_bits = 1'000,
                .direct_delivery = false,
                .previous = std::nullopt,
                .links = links,
                .topology = permuted_topology,
                .cache = cache,
            };
            view_p.destination_anchor = SatId{anchor};
            view_p.flow_id = FlowId{7};
            const auto act_p = scratch.select(RoutingKind::llb, view_p,
                                              legal_actions(view_p));
            require(act_c.has_value() && act_p.has_value(),
                    "LLB failed to choose a hop on Walker grid");
            const auto next_c = canonical.neighbors(SatId{sat})[index(*act_c) - 1U];
            const auto next_p = permuted_topology.neighbors(SatId{sat})[index(*act_p) - 1U];
            require(next_c.has_value() && next_p.has_value() &&
                        next_c->value == next_p->value,
                    "LLB chose a different physical neighbor under reciprocal port permutation");
        }
    }

    // 2) Verify dbpr_ddd_control runs cleanly on the permuted Walker topology.
    SimConfig ddd_config = base_config(6);
    ddd_config.orbit.planes = 2;
    ddd_config.orbit.topology_kind = TopologyKind::grid_4isl;
    ddd_config.duration_s = 0.6;
    ddd_config.control.enabled = true;
    ddd_config.control.vis_k = 1;
    const std::array cells{
        GroundPoint{0.0, 0.0},
        GroundPoint{20.0, 120.0},
    };
    const std::array trace{
        PacketArrival{0.1, CellId{0}, CellId{1}, 1'000, FlowId{1}},
    };
    Kernel ddd_kernel(ddd_config, cells, trace, {},
                      RoutingKind::dbpr_ddd_control, LearningConfig{}, nullptr,
                      nullptr, std::nullopt, permuted_topology);
    ddd_kernel.run_until(ddd_config.duration_s);
    const RunSummary ddd_summary = ddd_kernel.finalize();
    require(ddd_summary.ledger.emitted_packets == 1,
            "dbpr_ddd_control did not emit packet on permuted Walker topology");

    // 3) Verify declaring a Walker orbit on a non-Walker graph throws invalid_argument.
    std::vector<Neighbors> non_walker(6);
    non_walker[0][index(Direction::east)] = SatId{1};
    non_walker[1][index(Direction::west)] = SatId{0};
    expect_throw<std::invalid_argument>(
        [&]() { (void)Topology(non_walker, orbit); },
        "non-Walker adjacency with declared orbit was not rejected");
}

} // namespace

int main() {
    try {
        test_packet_revisit_diagnostics();
        test_hold_reason_attribution();
        test_tabu_history_and_full_mode();
        test_brace_history_len_cap();
        test_ddv_local_queue_snapshot();
        test_canonical_peer_order_control_invariance();
        test_brace_frozen_detour_limit_and_missing_adv();
        test_full_tabu_with_zero_ring_len_survives_dead_end();
        test_hold_reason_transition_preserves_tail_held_conservation();
        test_permuted_walker_topology_preserves_orbit_for_llb_and_dbpr_ddd();
        std::cout << "stage3_probes=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "stage3_probes=fail: " << error.what() << '\n';
        return 1;
    }
}
