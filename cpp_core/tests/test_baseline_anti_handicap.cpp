#include "leo_core/brace.hpp"
#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/observations.hpp"
#include "leo_core/replay_buffer.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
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

std::array<LinkState, 4> available_links(double delay_s = 0.01) {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 1'000'000, delay_s, true};
    }
    return links;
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

RouteView make_view(SatId sat, CellId dst, Time now, const Topology& topology,
                    const LocalCache& cache,
                    std::array<LinkState, 4> links) {
    RouteView view{
        .sat = sat,
        .dst = dst,
        .now = now,
        .packet_bits = 100,
        .direct_delivery = false,
        .previous = std::nullopt,
        .links = links,
        .topology = topology,
        .cache = cache,
        .destination_anchor = std::nullopt,
    };
    return view;
}

Advertisement make_neighbor_ad(SatId origin, Time generated_at,
                               std::span<const std::uint64_t> serve_cells) {
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = generated_at + 10.0;
    advertisement.queue_bits.fill(0);
    advertisement.delay_s.fill(1.0);
    advertisement.propagation_s.fill(1.0);
    advertisement.position_km = Vec3{7000.0, 0.0, 0.0};
    advertisement.access_load = 0.0F;
    advertisement.serve_cells = serve_cells;
    advertisement.buffer_bits.fill(1000);
    return advertisement;
}

void test_replay_legal_mask_roundtrip_and_kernel_capture() {
    ReplayBuffer replay(3, 2, 3);
    const std::array<float, 2> state_a{1.0F, 2.0F};
    const std::array<float, 2> next_a{3.0F, 4.0F};
    const std::array<float, 2> state_b{5.0F, 6.0F};
    const std::array<float, 2> next_b{7.0F, 8.0F};
    const ActionMask next_legal{true, true, true, true, true};
    const ActionMask legal_a{true, false, true, false, true};
    const ActionMask legal_b{false, true, false, true, false};
    replay.add(Transition{state_a, next_a, Action::north, 1.0F, next_legal,
                          false, 0.25F, {}, {}, {}, {}, legal_a});
    replay.add(Transition{state_b, next_b, Action::south, 0.5F, next_legal,
                          true, 0.50F, {}, {}, {}, {}, legal_b});
    const std::array<std::size_t, 2> indices{0, 1};
    const ReplayBatch batch = replay.sample(indices);
    require(batch.count == 2 && batch.legal.size() == 10,
            "replay batch did not expose a complete legal mask");
    for (std::size_t action_index = 0; action_index < 5; ++action_index) {
        require((batch.legal[action_index] != 0) ==
                    legal_a[action_index],
                "replay legal mask row 0 mismatch");
        require((batch.legal[5 + action_index] != 0) ==
                    legal_b[action_index],
                "replay legal mask row 1 mismatch");
    }

    // Existing positional aggregate initializers without the new trailing
    // member must still compile and default to an all-false mask.
    ReplayBuffer legacy(1, 2, 1);
    legacy.add(Transition{state_a, next_a, Action::deliver, 0.0F, next_legal,
                          true});
    const std::array<std::size_t, 1> one{0};
    const ReplayBatch legacy_batch = legacy.sample(one);
    require(legacy_batch.legal.size() == 5, "legacy replay legal shape mismatch");
    for (std::size_t action_index = 0; action_index < 5; ++action_index) {
        require(legacy_batch.legal[action_index] == 0,
                "legacy transition legal mask was not zero-initialized");
    }

    // The kernel must capture the current-state legal mask at decision time,
    // including single-hop terminal transitions whose next_legal is empty.
    SimConfig config;
    config.orbit.satellites = 6;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.control.enabled = false;
    config.duration_s = 0.2;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 100'000'000.0;
    }
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}}};
    LearningConfig training;
    training.mode = LearningMode::train;
    training.model.scope = AgentScope::shared;
    training.model.hidden1 = 4;
    training.model.hidden2 = 4;
    training.batch_size = 1;
    training.train_every = 1;
    training.replay_capacity_per_agent = 8;
    Kernel kernel(config, cells, trace, {}, RoutingKind::learned, training);
    std::vector<float> weights(weights_per_agent(training.model), 0.0F);
    kernel.sync_weights(weights);
    bool captured = false;
    while (!kernel.done()) {
        const std::span<const SatId> ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            continue;
        }
        const ReplayBatch captured_batch = kernel.sample_replay(SatId{0}, 1);
        require(captured_batch.legal.size() == 5,
                "kernel replay batch legal mask has the wrong shape");
        require(captured_batch.legal[index(Action::deliver)] != 0,
                "kernel transition did not capture the legal deliver action");
        bool any_next_legal = false;
        for (std::size_t action_index = 0; action_index < 5; ++action_index) {
            any_next_legal = any_next_legal ||
                captured_batch.next_legal[action_index] != 0;
        }
        require(!any_next_legal,
                "terminal transition unexpectedly carried next_legal");
        captured = true;
        break;
    }
    require(captured, "kernel training run produced no replay transition");
}

void test_ddv_wire_quantization_via_control_cache() {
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
    config.control.ddv_eta = 0.3;
    config.control.ddv_outage_jump_s = 100.0;
    config.duration_s = 1.0;
    config.max_hops = 8;
    config.packet_pool_capacity = 512;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 120'000'000.0;
        link.buffer_bits = 480'000;
    }
    struct Capture {
        std::vector<float> values;
        std::size_t advertisements{};
    } capture;
    const auto plugin = [](const RouteView& view, ActionMask legal,
                           void* state) -> std::optional<Action> {
        auto* captured = static_cast<Capture*>(state);
        for (SatId origin : view.cache.known_origins()) {
            const auto entry = view.cache.lookup(origin, view.now);
            if (!entry.has_value() ||
                entry->advertisement.cell_potential.empty()) {
                continue;
            }
            ++captured->advertisements;
            for (float value : entry->advertisement.cell_potential) {
                captured->values.push_back(value);
            }
        }
        for (Direction direction : directions) {
            if (legal[index(action(direction))]) {
                return action(direction);
            }
        }
        return legal[index(Action::deliver)] ? std::optional<Action>{Action::deliver}
                                             : std::nullopt;
    };
    std::vector<PacketArrival> trace;
    trace.reserve(40);
    for (std::uint32_t i = 0; i < 40; ++i) {
        trace.push_back(PacketArrival{
            0.02 + 0.02 * static_cast<Time>(i),
            CellId{0}, CellId{1}, 800, FlowId{0}});
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const double z2 = std::sqrt(6921.0 * 6921.0 - 2000.0 * 2000.0 -
                                4000.0 * 4000.0);
    EphemerisTable ephemeris = static_ephemeris(
        config.duration_s,
        {Vec3{6921.0, 0.0, 0.0}, Vec3{0.0, 6921.0, 0.0},
         Vec3{2000.0, 4000.0, z2}, Vec3{-6921.0, 0.0, 0.0}});
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_delay,
                  LearningConfig{}, plugin, &capture, std::move(ephemeris),
                  Topology(diamond_topology()));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.ledger.emitted_packets == trace.size(),
            "DDV quantization fixture emitted the wrong packet count");
    require(capture.advertisements > 0 && !capture.values.empty(),
            "DDV quantization fixture observed no advertised potentials");
    constexpr float wire_step = 0.5F / 65535.0F;
    bool saw_interior = false;
    for (float value : capture.values) {
        require(std::isfinite(value) && value >= 0.0F && value <= 0.5F,
                "advertised D-DV potential is out of wire range");
        const long code = std::lround(
            static_cast<double>(value) / static_cast<double>(wire_step));
        const float dequantized = static_cast<float>(
            static_cast<double>(code) * static_cast<double>(wire_step));
        require(std::abs(value - dequantized) <= 1.0e-6F,
                "advertised D-DV potential is not on the 16-bit wire grid");
        saw_interior = saw_interior || (value > 0.0F && value < 0.5F);
    }
    require(saw_interior,
            "D-DV quantization fixture produced only endpoint potentials");
}

void test_elb_periodic_brace_floor_symmetry() {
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
    const Topology topology(adjacency);
    std::vector<std::array<double, 4>> orbital(5);
    for (auto& row : orbital) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 5; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)].has_value()) {
                orbital[sat][index(direction)] = 0.01;
            }
        }
    }
    LocalCache cache(5, 64);
    const std::array<std::uint64_t, 1> served{1};
    Advertisement north = make_neighbor_ad(SatId{1}, 5.0, served);
    Advertisement south = make_neighbor_ad(SatId{2}, 5.0, served);
    north.has_period_mean_occupancy = true;
    north.period_mean_occupancy.fill(0.5F);
    south.has_period_mean_occupancy = true;
    south.period_mean_occupancy.fill(0.5F);
    require(cache.receive(north, 5.0, 1), "north period advertisement rejected");
    require(cache.receive(south, 5.0, 1), "south period advertisement rejected");
    RouteView view = make_view(SatId{0}, CellId{0}, 5.0, topology, cache,
                               available_links());
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = orbital;
    view.orbital_snapshot_at = 5.0;
    RouteScratch scratch(5, 64);
    const std::array<double, 4> brace =
        scratch.brace_slow_weights(view, RoutingKind::brace_control);
    const std::array<double, 4> elb =
        scratch.brace_slow_weights(view, RoutingKind::elb_periodic_control);
    require(elb[index(Direction::south)] == 0.0,
            "ELB periodic slow weights unexpectedly included the epsilon floor");
    require(brace[index(Direction::south)] > 0.0,
            "BRACE control slow weights omitted the epsilon floor");
    double elb_total = 0.0;
    for (double weight : elb) {
        require(std::isfinite(weight) && weight >= 0.0,
                "ELB periodic slow weight is invalid");
        elb_total += weight;
    }
    require(std::abs(elb_total - 1.0) < 1e-12,
            "ELB periodic slow weights are not normalized");
    const ActionMask legal = legal_actions(view);
    require(scratch.select(RoutingKind::elb_periodic_control, view, legal)
                .has_value(),
            "ELB periodic control selection returned no action");
}

void test_brace_failed_port_filtering_and_freeze_smoke() {
    std::vector<Neighbors> adjacency(5);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[0][index(Direction::west)] = SatId{3};
    adjacency[3][index(Direction::east)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{4};
    adjacency[4][index(Direction::west)] = SatId{1};
    adjacency[2][index(Direction::south)] = SatId{4};
    adjacency[4][index(Direction::north)] = SatId{2};
    adjacency[3][index(Direction::north)] = SatId{4};
    adjacency[4][index(Direction::south)] = SatId{3};
    const Topology topology(adjacency);
    std::vector<std::array<double, 4>> orbital(5);
    for (auto& row : orbital) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 5; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)].has_value()) {
                orbital[sat][index(direction)] = 0.01;
            }
        }
    }
    LocalCache cache(5, 64);
    const std::array<std::uint64_t, 1> served{1};
    Advertisement north = make_neighbor_ad(SatId{1}, 5.0, served);
    Advertisement south = make_neighbor_ad(SatId{2}, 5.0, served);
    Advertisement west = make_neighbor_ad(SatId{3}, 5.0, served);
    north.has_period_mean_occupancy = true;
    north.period_mean_occupancy.fill(0.0F);
    north.delay_s.fill(infinity);
    north.delay_s[index(Direction::north)] = 1.0;
    south.has_period_mean_occupancy = true;
    south.period_mean_occupancy.fill(0.0F);
    south.period_mean_occupancy[index(Direction::south)] = 0.5F;
    west.has_period_mean_occupancy = true;
    west.period_mean_occupancy.fill(0.0F);
    require(cache.receive(north, 5.0, 1), "filtered north advertisement rejected");
    require(cache.receive(south, 5.0, 1), "filtered south advertisement rejected");
    require(cache.receive(west, 5.0, 1), "filtered west advertisement rejected");
    RouteView view = make_view(SatId{0}, CellId{0}, 5.0, topology, cache,
                               available_links());
    view.orbital_destination_sat = SatId{4};
    view.orbital_link_delay_s = orbital;
    view.orbital_snapshot_at = 5.0;
    view.brace_epsilon = 1e-8;
    RouteScratch scratch(5, 64);
    const std::array<double, 4> actual =
        scratch.brace_slow_weights(view, RoutingKind::brace_control);
    std::array<double, 4> paths{infinity, infinity, infinity, infinity};
    paths[index(Direction::north)] = 2.0;
    paths[index(Direction::south)] = 2.0;
    paths[index(Direction::west)] = 2.0;
    std::array<double, 4> loads{infinity, infinity, infinity, infinity};
    // The failed east port on north is skipped, leaving no finite downstream
    // load for north. It must not be mistaken for an idle zero-occupancy port.
    loads[index(Direction::north)] = infinity;
    loads[index(Direction::south)] = 0.5;
    loads[index(Direction::west)] = 0.0;
    const BraceParams params{view.brace_a1, view.brace_a2, view.brace_chi1,
                             view.brace_chi2, view.brace_epsilon};
    const std::array<double, 4> expected =
        brace_split(paths, loads, params, true);
    for (std::size_t i = 0; i < 4; ++i) {
        require(std::abs(actual[i] - expected[i]) < 1e-12,
                "BRACE failed-port load filtering did not match expected split");
    }
}

void test_dtdr_is_avoided_exposed() {
    auto graph = diamond_topology();
    graph.resize(5);
    graph[1][index(Direction::east)] = SatId{4};
    graph[4][index(Direction::west)] = SatId{1};
    const Topology topology(graph);
    std::vector<std::array<double, 4>> orbital(5);
    for (auto& row : orbital) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 5; ++sat) {
        for (Direction direction : directions) {
            const auto& peer = topology.neighbors(SatId{sat})[index(direction)];
            if (!peer.has_value()) {
                continue;
            }
            const bool via_two = sat == 2U || peer->value == 2U;
            orbital[sat][index(direction)] = via_two ? 0.15 : 0.1;
        }
    }
    LocalCache cache(5, 64);
    RouteScratch scratch(5, 64);
    RouteView rim = make_view(SatId{1}, CellId{0}, 1.0, topology, cache,
                              available_links());
    rim.previous = SatId{0};
    rim.orbital_destination_sat = SatId{3};
    rim.orbital_link_delay_s = orbital;
    rim.orbital_snapshot_at = 1.0;
    rim.links[index(Direction::north)].available = false;
    (void)scratch.select(RoutingKind::dtdr, rim, legal_actions(rim));
    require(scratch.is_avoided(SatId{0}, CellId{0}, SatId{1}, 1.0),
            "DTDR avoidance entry was not exposed by is_avoided");
    require(!scratch.is_avoided(SatId{0}, CellId{0}, SatId{1}, 1.41),
            "DTDR avoidance entry did not expire");
}

void test_skylink_mab_units_and_bonus_cap() {
    const Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    std::vector<std::array<double, 4>> orbital(4);
    for (auto& row : orbital) {
        row.fill(infinity);
    }
    auto set_edge = [&](SatId from, Direction direction, double seconds) {
        orbital[from.value][index(direction)] = seconds;
    };
    // North has a long orbital suffix (5.0 s), south a short suffix (0.2 s),
    // while the local south link delay is larger so both paths progress.
    set_edge(SatId{0}, Direction::north, 0.01);
    set_edge(SatId{1}, Direction::south, 0.01);
    set_edge(SatId{1}, Direction::north, 5.0);
    set_edge(SatId{3}, Direction::south, 5.0);
    set_edge(SatId{0}, Direction::south, 0.01);
    set_edge(SatId{2}, Direction::north, 0.01);
    set_edge(SatId{2}, Direction::south, 0.2);
    set_edge(SatId{3}, Direction::north, 0.2);
    RouteView view = make_view(SatId{0}, CellId{0}, 1.0, topology, cache,
                               available_links());
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = orbital;
    view.orbital_snapshot_at = 1.0;
    view.links[index(Direction::south)].delay_s = 4.85;
    view.links[index(Direction::south)].propagation_s = 4.85;
    RouteScratch scratch(4, 64);
    scratch.observe_mab(view.sat, Direction::north, 0.2);
    require(scratch.select(RoutingKind::skylink_mab, view,
                           legal_actions(view)) == Action::south,
            "SkyLink sampled arm omitted its orbital suffix from the rank");

    // Symmetric paths: seed south with one 0.2 s cost sample, then decay its
    // tiny discounted count with many north pulls. Without the 0.05 s bonus
    // cap, the near-zero-count south arm would receive an unbounded bonus.
    LocalCache symmetric_cache(4, 64);
    std::vector<std::array<double, 4>> symmetric(4);
    for (auto& row : symmetric) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 4; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)].has_value()) {
                symmetric[sat][index(direction)] = 0.1;
            }
        }
    }
    RouteView symmetric_view = make_view(SatId{0}, CellId{0}, 1.0, topology,
                                         symmetric_cache, available_links());
    symmetric_view.orbital_destination_sat = SatId{3};
    symmetric_view.orbital_link_delay_s = symmetric;
    symmetric_view.orbital_snapshot_at = 1.0;
    RouteScratch capped(4, 64);
    capped.observe_mab(SatId{0}, Direction::south, 0.2);
    for (int i = 0; i < 1300; ++i) {
        capped.observe_mab(SatId{0}, Direction::north, 0.1);
    }
    require(capped.select(RoutingKind::skylink_mab, symmetric_view,
                          legal_actions(symmetric_view)) == Action::north,
            "SkyLink discounted-UCB bonus was not capped at 0.05 s");
}

void test_gat_causal_edge_availability() {
    std::vector<Neighbors> star(3);
    star[0][index(Direction::north)] = SatId{1};
    star[1][index(Direction::south)] = SatId{0};
    star[0][index(Direction::south)] = SatId{2};
    star[2][index(Direction::north)] = SatId{0};
    const Topology star_topology(star);
    LocalCache cache(3, 1);
    const std::array<std::uint64_t, 1> served{1};
    require(cache.receive(make_neighbor_ad(SatId{1}, 0.0, served), 1.0, 1),
            "GAT star north advertisement rejected");
    require(cache.receive(make_neighbor_ad(SatId{2}, 0.0, served), 1.0, 1),
            "GAT star south advertisement rejected");
    std::array<LinkState, 4> links = available_links();
    links[index(Direction::north)].available = false;
    links[index(Direction::north)].delay_s = infinity;
    RouteView route = make_view(SatId{0}, CellId{0}, 2.0, star_topology,
                                cache, links);
    const ObservationView view{route, {}, {}, {7000.0, 0.0, 0.0}, 0.5F,
                               1, 1, 10.0, 2, 20};
    ObservationBuilder builder(3);
    std::vector<float> output(observation_width(ObservationKind::gat));
    builder.build(ObservationKind::gat, view, output);
    const float* adjacency = output.data() + graph_adjacency_offset;
    const float* readout = output.data() + graph_readout_offset;
    require(adjacency[0 * graph_nodes + 1] == 0.0F,
            "GAT adjacency retained an unavailable root north edge");
    require(adjacency[0 * graph_nodes + 2] == 1.0F,
            "GAT adjacency dropped an available root south edge");
    require(readout[index(Direction::north) * graph_nodes + 1] == 0.0F &&
                output[1 * graph_features + 8 + index(Direction::north)] == 0.0F,
            "GAT BFS grouped an unreachable origin under an unavailable root edge");
    require(readout[index(Direction::south) * graph_nodes + 2] == 1.0F,
            "GAT BFS missed the available root south edge");

    // Remote edge between two cached advertised neighbors: a failed port on
    // the origin advertisement must remove both the adjacency and BFS grouping.
    std::vector<Neighbors> chain(3);
    chain[0][index(Direction::north)] = SatId{1};
    chain[1][index(Direction::south)] = SatId{0};
    chain[1][index(Direction::east)] = SatId{2};
    chain[2][index(Direction::west)] = SatId{1};
    const Topology chain_topology(chain);
    auto build_chain = [&](bool finite_delay, bool received = true) {
        LocalCache chain_cache(3, 1);
        Advertisement north = make_neighbor_ad(SatId{1}, 0.0, served);
        if (finite_delay) {
            north.delay_s.fill(infinity);
            north.delay_s[index(Direction::north)] = 1.0;
        } else {
            north.delay_s.fill(infinity);
        }
        if (received) {
            require(chain_cache.receive(north, 1.0, 1),
                    "GAT chain north advertisement rejected");
        }
        require(chain_cache.receive(make_neighbor_ad(SatId{2}, 0.0, served),
                                    1.0, 1),
                "GAT chain east advertisement rejected");
        RouteView chain_route = make_view(SatId{0}, CellId{0}, 2.0,
                                          chain_topology, chain_cache,
                                          available_links());
        const ObservationView chain_view{
            chain_route, {}, {}, {7000.0, 0.0, 0.0}, 0.5F, 1, 1, 10.0, 2, 20};
        ObservationBuilder chain_builder(3);
        std::vector<float> result(observation_width(ObservationKind::gat));
        chain_builder.build(ObservationKind::gat, chain_view, result);
        return result;
    };
    const std::vector<float> failed = build_chain(true);
    const float* failed_adj = failed.data() + graph_adjacency_offset;
    const float* failed_readout = failed.data() + graph_readout_offset;
    require(failed_adj[1 * graph_nodes + 2] == 0.0F,
            "GAT adjacency retained a failed advertised remote edge");
    require(failed[2 * graph_features + 8 + index(Direction::north)] == 0.0F &&
                failed_readout[index(Direction::north) * graph_nodes + 2] ==
                    0.0F,
            "GAT BFS traversed a failed advertised remote edge");
    const auto down = build_chain(false);
    for (std::size_t src = 0; src < graph_nodes; ++src) {
        require(down[graph_adjacency_offset + graph_nodes + src] == 0.0F,
                "all-down remote advertisement produced fictitious adjacency");
    }
    require(down[graph_readout_offset + index(Direction::north) * graph_nodes + 2] == 0.0F,
            "GAT BFS traversed an all-down advertisement");
    const auto missing = build_chain(false, false);
    require(missing[graph_readout_offset + index(Direction::north) * graph_nodes + 1] == 1.0F,
            "missing advertisement must retain static BFS connectivity");
}

} // namespace

int main() {
    try {
        test_replay_legal_mask_roundtrip_and_kernel_capture();
        test_ddv_wire_quantization_via_control_cache();
        test_elb_periodic_brace_floor_symmetry();
        test_brace_failed_port_filtering_and_freeze_smoke();
        test_dtdr_is_avoided_exposed();
        test_skylink_mab_units_and_bonus_cap();
        test_gat_causal_edge_availability();
        std::cout << "baseline_anti_handicap=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "baseline_anti_handicap=fail: " << error.what() << '\n';
        return 1;
    }
}
