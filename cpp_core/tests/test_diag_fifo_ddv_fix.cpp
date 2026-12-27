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
#include <utility>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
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

std::vector<Neighbors> empty_topology(std::uint32_t satellites) {
    return std::vector<Neighbors>(satellites);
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

std::array<LinkState, 4> available_links() {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 10'000, 0.01, true, 0, DropPolicy::drop_tail,
                         1e6, 0.002};
    }
    return links;
}

void test_held_packets_preserve_fifo_order() {
    SimConfig config;
    config.orbit.satellites = 1;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.control.enabled = false;
    config.duration_s = 0.12;
    config.max_pending_events = 10'000;
    config.packet_pool_capacity = 16;
    config.links[0].constant_bps = 120'000'000.0;
    config.links[0].buffer_bits = 480'000;
    config.links[1].constant_bps = 1'000'000'000.0;
    config.links[1].buffer_bits = 48'000;
    config.links[2].constant_bps = 1'000'000.0;
    config.links[2].buffer_bits = 12'000;
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.0005, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.001, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.0015, CellId{0}, CellId{0}, 12'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}};
    EphemerisTable ephemeris =
        static_ephemeris(config.duration_s, {Vec3{6921.0, 0.0, 0.0}});
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                  Topology(empty_topology(1)));
    const std::array flow_ids{FlowId{0}};
    kernel.set_probe_flows(flow_ids);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] ==
                4,
            "held-packet fixture did not deliver all four packets");
    require(summary.peak_live_packets == 4,
            "held-packet fixture did not hold all four packets concurrently");
    require(summary.steady_same_path_fifo_pairs == 3,
            "held-packet run did not report same-path FIFO pairs");
    require(summary.steady_same_path_fifo_violations == 0,
            "held packets were flushed out of FIFO order");
    require(summary.same_path_fifo_violation_rate == 0.0,
            "held-packet same-path FIFO violation rate was nonzero");
    const auto probe = kernel.probe_trace();
    require(probe.size() == 4, "held-packet probe count was wrong");
    for (std::size_t i = 0; i < probe.size(); ++i) {
        require(probe[i].fate == Fate::delivered,
                "held-packet probe sample was not delivered");
        require(!probe[i].reordered,
                "held-packet probe detected intra-flow reordering");
        require(probe[i].flow_sequence == i,
                "held-packet probe sequence order was wrong");
    }
}

void test_held_retry_can_invert_delivery_without_inverting_service() {
    SimConfig config;
    config.orbit.satellites = config.orbit.planes = 1;
    config.orbit.inclination_deg = config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = config.control.enabled = false;
    config.duration_s = 0.12;
    config.packet_pool_capacity = 16;
    config.links[1].constant_bps = 1e9;
    config.links[1].buffer_bits = 48'000;
    config.links[2].constant_bps = 1e6;
    config.links[2].buffer_bits = 12'000;
    // First in service, second waiting, third held. The fourth fits in
    // the remaining 4 kbit before the third is retried.
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.0005, CellId{0}, CellId{0}, 8'000, FlowId{0}},
        PacketArrival{0.001, CellId{0}, CellId{0}, 8'000, FlowId{0}},
        PacketArrival{0.0015, CellId{0}, CellId{0}, 4'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}};
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr,
                  static_ephemeris(config.duration_s, {Vec3{6921, 0, 0}}),
                  Topology(empty_topology(1)));
    kernel.run_until(config.duration_s);
    const auto summary = kernel.finalize();
    require(summary.steady_same_path_fifo_pairs == 3 &&
            summary.steady_same_path_fifo_violations == 1,
            "younger packet should overtake exactly one held retry");
    require(summary.physical_fifo_service_violations == 0,
            "retry must enter the physical FIFO at its successful admission");
}

struct PathChoiceState {
    std::uint32_t source_calls{};
};

std::optional<Action> cross_path_plugin(const RouteView& view,
                                        ActionMask legal, void* opaque) {
    auto& state = *static_cast<PathChoiceState*>(opaque);
    if (view.sat.value == 0U) {
        const std::uint32_t call = state.source_calls++;
        const Direction choice =
            call < 2U ? Direction::north : Direction::south;
        if (legal[index(action(choice))]) {
            return action(choice);
        }
    }
    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    for (Direction direction : directions) {
        if (legal[index(action(direction))]) {
            return action(direction);
        }
    }
    return std::nullopt;
}

void test_cross_path_overtaking_isolates_same_path_fifo() {
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.control.enabled = false;
    config.duration_s = 0.2;
    config.max_hops = 8;
    config.packet_pool_capacity = 64;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 120'000'000.0;
        link.buffer_bits = 480'000;
    }
    const std::array trace{
        PacketArrival{0.010, CellId{0}, CellId{1}, 800, FlowId{0}},
        PacketArrival{0.011, CellId{0}, CellId{1}, 800, FlowId{0}},
        PacketArrival{0.012, CellId{0}, CellId{1}, 800, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const double z2 =
        std::sqrt(6921.0 * 6921.0 - 5000.0 * 5000.0 - 4500.0 * 4500.0);
    EphemerisTable ephemeris = static_ephemeris(
        config.duration_s,
        {Vec3{6921.0, 0.0, 0.0}, Vec3{0.0, -6921.0, 0.0},
         Vec3{5000.0, 4500.0, z2}, Vec3{-6921.0, 0.0, 0.0}});
    PathChoiceState state{};
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, cross_path_plugin, &state,
                  std::move(ephemeris), Topology(diamond_topology()));
    const std::array flow_ids{FlowId{0}};
    kernel.set_probe_flows(flow_ids);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(state.source_calls == 3,
            "cross-path fixture made unexpected source decisions");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] ==
                3,
            "cross-path fixture did not deliver all packets");
    require(summary.steady_reordered_same_path > 0,
            "cross-path fixture did not produce legacy same-path reordering");
    require(summary.steady_same_path_fifo_pairs > 0,
            "cross-path fixture reported no same-path FIFO pairs");
    require(summary.steady_same_path_fifo_violations == 0,
            "cross-path overtaking produced an intra-path FIFO violation");
    require(summary.same_path_fifo_violation_rate == 0.0,
            "cross-path overtaking produced a nonzero same-path FIFO rate");
}

BraceDiagnostics run_brace_diag_case(float port_load) {
    const Topology topology(diamond_topology());
    std::vector<std::array<double, 4>> table(4);
    for (auto& row : table) {
        row.fill(infinity);
    }
    table[0][index(Direction::north)] = 0.01;
    table[0][index(Direction::south)] = 0.01;
    table[1][index(Direction::north)] = 0.01;
    table[1][index(Direction::south)] = 0.01;
    table[2][index(Direction::north)] = 0.01;
    table[2][index(Direction::south)] = 0.01;
    table[3][index(Direction::south)] = 0.01;
    table[3][index(Direction::north)] = 0.01;
    LocalCache cache(4, 1);
    const std::array<std::uint64_t, 1> words{0};
    for (std::uint32_t origin = 1U; origin <= 2U; ++origin) {
        Advertisement advertisement{};
        advertisement.origin = SatId{origin};
        advertisement.generated_at = 0.0;
        advertisement.expires_at = 10.0;
        advertisement.queue_bits.fill(0);
        advertisement.delay_s.fill(infinity);
        advertisement.position_km = Vec3{1.0, 2.0, 3.0};
        advertisement.access_load = 0.0F;
        advertisement.serve_cells = words;
        advertisement.has_period_mean_occupancy = true;
        advertisement.period_mean_occupancy.fill(port_load);
        require(cache.receive(advertisement, 0.5, 1),
                "BRACE diagnostic advertisement was rejected");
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
    view.tie_break = TieBreak::fixed;
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 0.5;
    view.brace_kappa = 0.0;
    BraceDiagnostics diagnostics{};
    view.brace_diag = &diagnostics;
    RouteScratch scratch(4, 1);
    const auto selected =
        scratch.select(RoutingKind::brace_control, view, legal_actions(view));
    require(selected.has_value(), "BRACE diagnostic decision was missing");
    return diagnostics;
}

void test_brace_diagnostics_disambiguate_no_split_causes() {
    const BraceDiagnostics idle = run_brace_diag_case(0.0F);
    require(idle.decisions == 1, "BRACE idle diagnostic decision count was wrong");
    require(idle.idle_best_no_split_count == 1,
            "BRACE idle best-hop no-split was not classified");
    require(idle.no_port_below_a1_count == 0,
            "BRACE idle best-hop run falsely reported no port below a1");
    require(idle.mass_zero_count == 1,
            "BRACE idle best-hop run changed legacy mass_zero_count");

    const BraceDiagnostics saturated = run_brace_diag_case(0.9F);
    require(saturated.decisions == 1,
            "BRACE saturated diagnostic decision count was wrong");
    require(saturated.idle_best_no_split_count == 0,
            "BRACE saturated run falsely reported idle best-hop no-split");
    require(saturated.no_port_below_a1_count == 1,
            "BRACE saturated run did not report no port below a1");
    require(saturated.mass_zero_count == 1,
            "BRACE saturated run changed legacy mass_zero_count");
}

void test_ddv_tie_breaking_follows_tie_policy() {
    std::vector<Neighbors> adjacency(3);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    const Topology topology(adjacency);
    LocalCache cache(3, 1);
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
    RouteScratch scratch(3, 1);
    const ActionMask legal = legal_actions(view);

    view.tie_break = TieBreak::fixed;
    for (std::uint32_t flow = 0; flow < 16U; ++flow) {
        view.flow_id = FlowId{flow};
        require(scratch.select(RoutingKind::ddv, view, legal) ==
                    action(Direction::north),
                "DDV fixed tie-break did not keep the first direction");
    }

    view.tie_break = TieBreak::flow_hash;
    std::array<std::uint64_t, 2> counts{};
    for (std::uint32_t flow = 0; flow < 64U; ++flow) {
        view.flow_id = FlowId{flow};
        const auto selected = scratch.select(RoutingKind::ddv, view, legal);
        require(selected.has_value(), "DDV flow_hash decision was missing");
        if (*selected == action(Direction::north)) {
            ++counts[index(Direction::north)];
        } else if (*selected == action(Direction::south)) {
            ++counts[index(Direction::south)];
        } else {
            throw std::runtime_error("DDV selected an unexpected direction");
        }
    }
    require(counts[index(Direction::north)] > 0 &&
                counts[index(Direction::south)] > 0,
            "DDV flow_hash did not distribute across tied directions");
}

} // namespace

int main() {
    try {
        test_held_packets_preserve_fifo_order();
        test_held_retry_can_invert_delivery_without_inverting_service();
        test_cross_path_overtaking_isolates_same_path_fifo();
        test_brace_diagnostics_disambiguate_no_split_causes();
        test_ddv_tie_breaking_follows_tie_policy();
        std::cout << "diag_fifo_ddv_fix=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "diag_fifo_ddv_fix=fail: " << error.what() << '\n';
        return 1;
    }
}
