#include "leo_core/control_cache.hpp"
#include "leo_core/geometry.hpp"
#include "leo_core/inference.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/observations.hpp"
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

void require_conservation(const RunSummary& summary) {
    std::uint64_t packets = 0;
    Bits bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        packets += summary.ledger.packets[i];
        bits += summary.ledger.bits[i];
    }
    require(packets == summary.ledger.emitted_packets,
            "packet fate ledger does not conserve");
    require(bits == summary.ledger.emitted_bits,
            "bit fate ledger does not conserve");
}

Vec3 spherical(double lat_deg, double lon_deg, double radius_km = 6921.0) {
    constexpr double pi = 3.141592653589793238462643383279502884;
    const double lat = lat_deg * pi / 180.0;
    const double lon = lon_deg * pi / 180.0;
    return {radius_km * std::cos(lat) * std::cos(lon),
            radius_km * std::cos(lat) * std::sin(lon),
            radius_km * std::sin(lat)};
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

std::vector<float> constant_output_weights(const ModelConfig& model,
                                           const QValues& output) {
    std::vector<float> weights(weights_per_agent(model), 0.0F);
    require(weights.size() >= output.size(),
            "constant-output model is smaller than its action head");
    std::copy(output.begin(), output.end(), weights.end() - output.size());
    return weights;
}

void test_servicing_uplink_loss_does_not_freeze_queue() {
    SimConfig config;
    config.orbit.satellites = 2;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.control.enabled = false;
    config.duration_s = 0.5;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    config.links[0].constant_bps = 100'000'000;
    config.links[1].constant_bps = 100'000;
    config.links[2].constant_bps = 100'000'000;
    for (LinkConfig& link : config.links) {
        link.buffer_bits = 240'000;
    }
    const std::vector<Vec3> positions{
        spherical(0.0, 0.0), spherical(0.0, 10.0)};
    EphemerisTable ephemeris = static_ephemeris(config.duration_s, positions);
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{1}}};
    const std::array outages{
        OutageEvent{OutageKind::node, 0, 0.01, 0.30, 0.0}};
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                  Topology(empty_topology(2)));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[
                static_cast<std::size_t>(Fate::outage_loss_in_flight)] == 1,
            "servicing uplink loss did not terminate the old packet");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "queued uplink packet did not resume through the new access peer");
}

void test_servicing_downlink_and_isl_loss_does_not_freeze() {
    const std::vector<Vec3> positions{
        spherical(0.0, 0.0), spherical(0.0, 30.0)};
    std::vector<Neighbors> adjacency(2);
    adjacency[0][index(Direction::east)] = SatId{1};
    adjacency[1][index(Direction::west)] = SatId{0};

    const auto run_case = [&](bool downlink_case) {
        SimConfig config;
        config.orbit.satellites = 2;
        config.orbit.planes = 1;
        config.orbit.min_elevation_deg = 20.0;
        config.orbit.geometry_loss = true;
        config.orbit.max_isl_intra_km = 20'000.0;
        config.orbit.max_isl_inter_km = 20'000.0;
        config.control.enabled = false;
        config.duration_s = 0.5;
        config.packet_pool_capacity = 8;
        config.max_pending_events = 10'000;
        config.links[0].constant_bps = downlink_case ? 100'000'000 : 100'000;
        config.links[1].constant_bps = 100'000'000;
        config.links[2].constant_bps = downlink_case ? 100'000 : 100'000'000;
        for (LinkConfig& link : config.links) {
            link.buffer_bits = 240'000;
        }
        EphemerisTable ephemeris = static_ephemeris(config.duration_s, positions);
        const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 30.0}};
        const std::array trace{
            PacketArrival{0.0, CellId{0}, CellId{1}, 12'000, FlowId{0}},
            PacketArrival{0.001, CellId{0}, CellId{1}, 12'000, FlowId{1}}};
        const std::array outages{
            OutageEvent{OutageKind::node, 1, 0.03, 0.07, 0.0}};
        Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                      LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                      Topology(adjacency));
        kernel.run_until(config.duration_s);
        return kernel.finalize();
    };

    const RunSummary downlink_summary = run_case(true);
    require_conservation(downlink_summary);
    require(downlink_summary.ledger.packets[
                static_cast<std::size_t>(Fate::outage_loss_in_flight)] == 1,
            "servicing downlink loss did not terminate the old packet");
    require(downlink_summary.ledger.packets[
                static_cast<std::size_t>(Fate::delivered)] == 1,
            "queued downlink packet did not resume after the outage");

    const RunSummary isl_summary = run_case(false);
    require_conservation(isl_summary);
    require(isl_summary.ledger.packets[
                static_cast<std::size_t>(Fate::outage_loss_in_flight)] == 1,
            "servicing ISL loss did not terminate the old packet");
    require(isl_summary.ledger.packets[
                static_cast<std::size_t>(Fate::delivered)] == 1,
            "queued ISL packet did not resume after the outage");
}

struct PolarCapture {
    std::optional<SatId> first_sat;
    std::vector<SatId> routed;
};

std::optional<Action> capture_first_sat_plugin(const RouteView& view,
                                               ActionMask legal, void* opaque) {
    auto& state = *static_cast<PolarCapture*>(opaque);
    if (!state.first_sat) {
        state.first_sat = view.sat;
    }
    state.routed.push_back(view.sat);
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

void test_polar_access_prefers_isl_connected_satellite() {
    SimConfig config;
    config.orbit.satellites = 588;
    config.orbit.planes = 12;
    config.orbit.altitude_km = 1200.0;
    config.orbit.inclination_deg = 87.9;
    config.orbit.polar_lat_threshold_deg = 70.0;
    config.control.enabled = false;
    config.duration_s = 0.2;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 240'000;
    }
    const GroundPoint site{-88.0, 0.0};
    const Geometry geometry(config.orbit);
    const Topology topology(config.orbit);
    std::optional<SatId> highest;
    double highest_elevation = -infinity;
    std::optional<SatId> highest_connected;
    double highest_connected_elevation = -infinity;
    for (std::uint32_t sat = 0; sat < config.orbit.satellites; ++sat) {
        const SatId candidate{sat};
        const GroundLook look = geometry.ground_look(candidate, site, 0.0);
        if (!look.visible) {
            continue;
        }
        bool has_isl = false;
        for (Direction direction : directions) {
            const auto peer = topology.neighbors(candidate)[index(direction)];
            if (peer && geometry.isl_available(candidate, *peer, 0.0)) {
                has_isl = true;
                break;
            }
        }
        if (look.elevation_deg > highest_elevation) {
            highest = candidate;
            highest_elevation = look.elevation_deg;
        }
        if (has_isl && look.elevation_deg > highest_connected_elevation) {
            highest_connected = candidate;
            highest_connected_elevation = look.elevation_deg;
        }
    }
    require(highest.has_value() && highest_connected.has_value() &&
                highest->value != highest_connected->value,
            "polar fixture did not separate polar and connected access candidates");

    const std::array cells{site};
    const std::array trace{
        PacketArrival{0.001, CellId{0}, CellId{0}, 12'000, FlowId{0}}};
    PolarCapture capture;
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, capture_first_sat_plugin, &capture);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(capture.first_sat.has_value() &&
                capture.first_sat->value == highest_connected->value,
            "polar threshold access preferred a satellite without an available ISL");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "packet was not delivered through the connected polar access satellite");
}

void test_origin_features_uses_finite_buffer_capacity() {
    constexpr Bits buffer_bits = 1'000'000;
    constexpr Bits unbounded_norm_bits = 200'000;
    std::vector<Neighbors> graph(2);
    graph[0][index(Direction::north)] = SatId{1};
    graph[1][index(Direction::south)] = SatId{0};
    const Topology topology(graph);
    std::array<float, 3> observed{};
    std::array<double, 3> fractions{0.2, 0.5, 0.9};
    for (std::size_t i = 0; i < fractions.size(); ++i) {
        LocalCache cache(2, 1);
        const std::array<std::uint64_t, 1> served{0};
        Advertisement advertisement{};
        advertisement.origin = SatId{1};
        advertisement.generated_at = 0.0;
        advertisement.expires_at = 10.0;
        const Bits queue_bits =
            static_cast<Bits>(fractions[i] * static_cast<double>(buffer_bits));
        advertisement.queue_bits.fill(queue_bits);
        advertisement.delay_s.fill(1.0);
        advertisement.propagation_s.fill(1.0);
        advertisement.position_km = Vec3{7000.0, 0.0, 0.0};
        advertisement.access_load = 0.0F;
        advertisement.buffer_bits.fill(buffer_bits);
        advertisement.serve_cells = served;
        require(cache.receive(advertisement, 1.0, 1),
                "finite-buffer advertisement was not cached");
        std::array<LinkState, 4> links{};
        for (LinkState& link : links) {
            link = LinkState{0, 100'000, 1.0, true};
        }
        const RouteView route{
            .sat = SatId{0}, .dst = CellId{0}, .now = 2.0, .packet_bits = 100,
            .direct_delivery = false, .previous = std::nullopt, .links = links,
            .topology = topology, .cache = cache,
            .destination_anchor = std::nullopt};
        const ObservationView view{route, GroundPoint{0.0, 0.0},
                                   GroundPoint{10.0, 20.0},
                                   Vec3{7000.0, 0.0, 0.0}, 0.5F, 1, 1,
                                   10.0, 1, unbounded_norm_bits};
        ObservationBuilder builder(2);
        std::vector<float> output(observation_width(ObservationKind::flat_mean));
        builder.build(ObservationKind::flat_mean, view, output);
        observed[i] = output[7];
    }
    require(std::abs(observed[0] - 0.2F) < 1e-5F &&
                std::abs(observed[1] - 0.5F) < 1e-5F &&
                std::abs(observed[2] - 0.9F) < 1e-5F,
            "origin feature did not normalize by finite advertised buffer capacity");
    require(observed[0] < observed[1] && observed[1] < observed[2],
            "origin feature saturates early across finite-buffer occupancies");
}

void test_deliver_mask_unified_for_flat_mean_and_gat() {
    const std::vector<Vec3> positions{
        spherical(0.0, 0.0), spherical(0.0, 5.0)};
    std::vector<Neighbors> adjacency(2);
    adjacency[0][index(Direction::east)] = SatId{1};
    adjacency[1][index(Direction::west)] = SatId{0};
    for (ObservationKind observation :
         {ObservationKind::flat_mean, ObservationKind::gat}) {
        SimConfig config;
        config.orbit.satellites = 2;
        config.orbit.planes = 1;
        config.orbit.min_elevation_deg = 0.0;
        config.orbit.geometry_loss = false;
        config.control.enabled = false;
        config.duration_s = 0.1;
        config.packet_pool_capacity = 4;
        config.max_pending_events = 1'000;
        for (LinkConfig& link : config.links) {
            link.constant_bps = 100'000'000;
            link.buffer_bits = 240'000;
        }
        EphemerisTable ephemeris = static_ephemeris(config.duration_s, positions);
        const std::array cells{GroundPoint{0.0, 0.0}};
        const std::array trace{
            PacketArrival{0.0, CellId{0}, CellId{0}, 800, FlowId{0}}};
        LearningConfig learning;
        learning.mode = LearningMode::frozen;
        learning.model.observation = observation;
        learning.model.scope = AgentScope::shared;
        learning.model.hidden1 = 2;
        learning.model.hidden2 = 2;
        learning.model.gat_hidden = 8;
        learning.model.gat_heads = 2;
        learning.model.policy_mode = PolicyMode::q_greedy;
        Kernel kernel(config, cells, trace, {}, RoutingKind::learned, learning,
                      nullptr, nullptr, std::move(ephemeris),
                      Topology(adjacency));
        kernel.sync_weights(constant_output_weights(
            learning.model, QValues{0.0F, 100.0F, 100.0F, 100.0F, 100.0F}));
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
                "inference policy failed to deliver with a legal deliver action");
        require(summary.mean_hops == 0.0,
                "inference policy escaped through ISL despite a legal deliver action");
    }
}

void test_extra_aoi_lag_applied_once_across_two_hops() {
    constexpr double pi = 3.141592653589793238462643383279502884;
    const double radius = 6921.0;
    const std::vector<Vec3> positions{
        Vec3{radius, 0.0, 0.0},
        Vec3{radius * std::cos(5.0 * pi / 180.0),
             radius * std::sin(5.0 * pi / 180.0), 0.0},
        Vec3{radius * std::cos(10.0 * pi / 180.0),
             radius * std::sin(10.0 * pi / 180.0), 0.0}};
    std::vector<Neighbors> adjacency(3);
    adjacency[0][index(Direction::east)] = SatId{1};
    adjacency[1][index(Direction::west)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{2};
    adjacency[2][index(Direction::west)] = SatId{1};

    const auto run = [&](bool per_hop) {
        SimConfig config;
        config.orbit.satellites = 3;
        config.orbit.planes = 1;
        config.orbit.min_elevation_deg = 0.0;
        config.orbit.max_isl_intra_km = 6'000.0;
        config.orbit.max_isl_inter_km = 6'000.0;
        config.control.enabled = true;
        config.control.interval_s = 1.0;
        config.control.ttl_s = 5.0;
        config.control.packet_bits = 800;
        config.control.vis_k = 2;
        config.control.extra_aoi_lag_s = 0.3;
        config.control.extra_aoi_lag_per_hop = per_hop;
        config.duration_s = 0.8;
        config.packet_pool_capacity = 1;
        config.max_pending_events = 10'000;
        for (LinkConfig& link : config.links) {
            link.constant_bps = 100'000'000;
            link.buffer_bits = 480'000;
        }
        EphemerisTable ephemeris =
            static_ephemeris(config.duration_s, positions);
        const std::array cells{GroundPoint{0.0, 0.0}};
        const std::span<const PacketArrival> trace;
        const std::span<const OutageEvent> outages;
        Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                      LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                      Topology(adjacency));
        kernel.run_until(config.duration_s);
        return kernel.finalize();
    };

    const RunSummary once = run(false);
    const RunSummary legacy = run(true);
    require_conservation(once);
    require_conservation(legacy);
    require(once.control.received > 0 && legacy.control.received > 0,
            "two-hop control advertisements were not received");
    require(once.control.max_aoi_s >= 0.3 &&
                once.control.max_aoi_s < 0.45,
            "one-time extra AoI lag did not produce ~0.3 s two-hop AoI");
    require(legacy.control.max_aoi_s >= 0.6 &&
                legacy.control.max_aoi_s < 0.75,
            "legacy per-hop extra AoI lag did not produce ~0.6 s two-hop AoI");
    require(legacy.control.max_aoi_s - once.control.max_aoi_s > 0.25,
            "per-hop and one-time extra AoI lag modes did not separate");
}

// Static line 0 -> 1 -> 2, with an optional detour from 1 to 3. Each
// cell is served exclusively by its overhead satellite.
void test_rl_terminal_settlement() {
    const std::vector<Vec3> positions{spherical(0, 0), spherical(0, 20),
                                      spherical(0, 40), spherical(20, 20)};
    const std::array cells{GroundPoint{0, 0}, GroundPoint{0, 20}, GroundPoint{0, 40}};
    const auto run = [&](ObservationKind kind, RewardKind reward_kind, Fate fate,
                         Time processing, bool horizon = false, bool dead_end = false) {
        SimConfig config;
        config.orbit.satellites = 4;
        config.orbit.planes = 1;
        config.orbit.min_elevation_deg = 20;
        config.orbit.max_isl_intra_km = config.orbit.max_isl_inter_km = 20'000;
        config.control.enabled = false;
        config.duration_s = 0.3;
        config.packet_pool_capacity = 8;
        config.max_pending_events = 10'000;
        config.proc_delay_s = processing;
        const bool overflow = fate == Fate::isl_queue_full;
        const bool two_hops = overflow || (horizon && fate == Fate::delivered);
        config.max_hops = two_hops ? 2 : 1;
        for (auto& link : config.links) {
            link.constant_bps = 100'000'000;
            link.buffer_bits = 240'000;
        }
        std::vector<Neighbors> graph(4);
        graph[0][index(Direction::east)] = SatId{1};
        graph[1][index(Direction::west)] = SatId{0};
        if (!dead_end) {
            graph[1][index(Direction::east)] = SatId{2};
            graph[2][index(Direction::west)] = SatId{1};
        }
        if (horizon) {
            graph[1][index(Direction::north)] = SatId{3};
            graph[3][index(Direction::south)] = SatId{1};
        }
        std::vector<PacketArrival> trace;
        if (overflow) {
            // Hold one packet in service and one in the FIFO on 1 -> 2
            // while the shorter probe traverses 0 -> 1.
            config.links[0].constant_bps = 1'000'000;
            config.links[0].buffer_bits = 24'000;
            config.routing_params.attempt_isl_admission = true;
            for (unsigned i = 0; i < 2; ++i) {
                trace.push_back({0, CellId{1}, CellId{2}, 24'000, FlowId{i}});
            }
        }
        const bool direct = fate == Fate::delivered && !two_hops;
        trace.push_back({0, CellId{0}, CellId{direct ? 1U : 2U}, 800, FlowId{2}});
        std::vector<OutageEvent> outages;
        if (fate == Fate::outage_loss_in_flight) {
            outages.push_back({OutageKind::node, 1, 0.006, 0.08, 0.0});
        }
        LearningConfig learning;
        learning.mode = LearningMode::train;
        learning.model.observation = kind;
        learning.model.hidden1 = learning.model.hidden2 = 4;
        learning.model.edge_horizon_features = horizon;
        learning.certified_hop_feasibility_mask = horizon;
        learning.reward.kind = reward_kind;
        learning.edge_clean_reward = kind == ObservationKind::edge_tree;
        learning.epsilon_start = learning.epsilon_end = 0;
        learning.batch_size = overflow ? 4 : two_hops ? 2 : 1;
        learning.replay_capacity_per_agent = 8;
        Kernel kernel(config, cells, trace, outages, RoutingKind::learned, learning,
                      nullptr, nullptr, static_ephemeris(config.duration_s, positions),
                      Topology(graph));
        kernel.sync_weights(std::vector<float>(weights_per_agent(learning.model), 0.0F));
        require(!kernel.run_until_train_ready().empty(), "missing RL settlement");
        const auto batch = kernel.sample_replay(SatId{0}, learning.batch_size);
        std::size_t terminals = 0;
        for (std::size_t i = 0; i < batch.count; ++i) {
            const auto next = batch.next_legal.subspan(5 * i, 5);
            require(batch.actions[i] == index(Action::east), "wrong or synthetic delivery action");
            if (batch.dones[i]) {
                ++terminals;
                require(std::none_of(next.begin(), next.end(), [](auto v) { return v; }),
                        "terminal row retained bootstrap support");
                if (!overflow && !dead_end) {
                    // No queueing or detour on the line, hence p = 0.
                    const float expected = fate == Fate::delivered ? 1.0F :
                        reward_kind == RewardKind::delivery_prob ? 0.0F : -1.0F;
                    require(batch.rewards[i] == expected, "incorrect terminal outcome");
                }
            } else {
                require(two_hops && batch.rewards[i] == 0.0F, "phantom continuation");
                require(next[index(Action::east)] && !next[index(Action::north)],
                        "infeasible detour in Bellman support");
                const auto state = batch.next_states.subspan(i * batch.width, batch.width);
                const auto width = edge_row_width + edge_horizon_width;
                require(state[14] == 0.5F && state[15] == -1.0F &&
                        state[2 * width + 14] == 0.5F && state[2 * width + 15] == 0.0F,
                        "wrong remaining budget or signed candidate slack");
            }
        }
        require(terminals == trace.size(), "expected exactly one terminal per packet");
        while (!kernel.done()) {
            require(kernel.run_until_train_ready().empty(), "duplicate training trigger");
        }
        const auto summary = kernel.finalize();
        require_conservation(summary);
        require(summary.ledger.packets[static_cast<std::size_t>(fate)] == 1 &&
                summary.replay_insertions == learning.batch_size &&
                summary.transitions == summary.replay_insertions &&
                summary.replay_terminal_hop_limit == (fate == Fate::hop_limit) &&
                summary.replay_terminal_delivered == (overflow ? 2U : fate == Fate::delivered) &&
                summary.replay_terminal_isl_drop == overflow &&
                summary.replay_terminal_other == (fate == Fate::outage_loss_in_flight),
                "replay did not reconcile with packet fates");
    };
    for (auto kind : {ObservationKind::flat_edge_slots, ObservationKind::edge_tree,
                      ObservationKind::gat, ObservationKind::neighbor_1hop, ObservationKind::flat_mean}) {
        for (auto reward_kind : {RewardKind::excess_delay, RewardKind::delivery_prob}) {
            for (Time delay : {0.0, 0.001}) {
                run(kind, reward_kind, Fate::hop_limit, delay);
                run(kind, reward_kind, Fate::delivered, delay);
                run(kind, reward_kind, Fate::outage_loss_in_flight, delay);
            }
            run(kind, reward_kind, Fate::hop_limit, 0.0, false, true);
        }
    }
    for (auto fate : {Fate::delivered, Fate::hop_limit, Fate::isl_queue_full}) {
        run(ObservationKind::edge_tree, RewardKind::delivery_prob, fate, 0.001, true);
    }
}

void test_cost_include_propagation_flag() {
    const std::vector<Vec3> positions{spherical(0.0, 0.0)};
    const auto run = [&](bool include_propagation) {
        SimConfig config;
        config.orbit.satellites = 1;
        config.orbit.planes = 1;
        config.orbit.min_elevation_deg = 0.0;
        config.control.enabled = false;
        config.duration_s = 0.2;
        config.packet_pool_capacity = 4;
        config.max_pending_events = 1'000;
        for (LinkConfig& link : config.links) {
            link.constant_bps = 100'000'000;
            link.buffer_bits = 240'000;
        }
        EphemerisTable ephemeris = static_ephemeris(config.duration_s, positions);
        const std::array cells{GroundPoint{0.0, 0.0}};
        const std::array trace{
            PacketArrival{0.0, CellId{0}, CellId{0}, 800, FlowId{0}}};
        LearningConfig learning;
        learning.mode = LearningMode::train;
        learning.model.observation = ObservationKind::flat_mean;
        learning.model.scope = AgentScope::shared;
        learning.model.hidden1 = 2;
        learning.model.hidden2 = 2;
        learning.model.policy_mode = PolicyMode::q_greedy;
        learning.batch_size = 1;
        learning.train_every = 1;
        learning.replay_capacity_per_agent = 16;
        learning.cost_norm_s = 0.02;
        learning.cost_include_propagation = include_propagation;
        Kernel kernel(config, cells, trace, {}, RoutingKind::learned, learning,
                      nullptr, nullptr, std::move(ephemeris),
                      Topology(empty_topology(1)));
        kernel.sync_weights(constant_output_weights(
            learning.model, QValues{0.0F, 1.0F, 2.0F, 3.0F, 4.0F}));
        std::vector<float> costs;
        while (!kernel.done()) {
            const auto ready = kernel.run_until_train_ready();
            if (ready.empty()) {
                continue;
            }
            const ReplayBatch batch = kernel.sample_replay(SatId{0}, 1);
            costs.insert(costs.end(), batch.costs.begin(), batch.costs.end());
        }
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.transitions > 0, "cost fixture produced no transition");
        return costs;
    };
    const std::vector<float> queue_only = run(false);
    const std::vector<float> with_propagation = run(true);
    require(!queue_only.empty() &&
                queue_only.size() == with_propagation.size(),
            "cost_include_propagation changed the replay row count");
    double queue_sum = 0.0;
    double propagation_sum = 0.0;
    for (std::size_t i = 0; i < queue_only.size(); ++i) {
        require(with_propagation[i] >= queue_only[i],
                "propagation-inclusive cost fell below queue-only cost");
        queue_sum += queue_only[i];
        propagation_sum += with_propagation[i];
    }
    require(propagation_sum > queue_sum,
            "cost_include_propagation did not add the physical hop propagation delay");
}

void test_healthy_handover_terminates_old_servicing_uplink() {
    // Codex B1 counterexample: A and B are both visible; A starts servicing a
    // slow packet while B moves to higher elevation and triggers a healthy
    // handover (even with positive handover_blackout_s). The old-peer packet
    // must terminate instead of continuing to transmit to A.
    SimConfig config;
    config.orbit.satellites = 2;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.access.handover_blackout_s = 0.02;
    config.control.enabled = false;
    config.duration_s = 0.6;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    config.links[0].constant_bps = 100'000'000;
    config.links[1].constant_bps = 100'000;
    config.links[2].constant_bps = 100'000'000;
    for (LinkConfig& link : config.links) {
        link.buffer_bits = 240'000;
    }
    EphemerisTable ephemeris{0.1, 7, 2, {}};
    for (std::uint32_t step = 0; step < ephemeris.steps; ++step) {
        // Sat 0 drifts away from (0, 0) while Sat 1 moves overhead by t=0.1s.
        const double lon0 = 2.0 + 4.0 * static_cast<double>(step);
        const double lon1 = std::max(0.0, 10.0 - 10.0 * static_cast<double>(step));
        ephemeris.ecef_km.push_back(spherical(0.0, lon0));
        ephemeris.ecef_km.push_back(spherical(0.0, lon1));
    }
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 20'000, FlowId{0}},
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{1}}};
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                  Topology(empty_topology(2)));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.access_handover_count >= 1,
            "healthy handover fixture did not trigger a handover");
    require(summary.ledger.packets[
                static_cast<std::size_t>(Fate::geometry_loss_in_flight)] == 1,
            "healthy handover did not terminate the old-peer servicing uplink");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "queued packet did not deliver through the new handover satellite");
}

void test_shared_downlink_fifo_purges_dead_heads_for_healthy_tail() {
    // Codex B2 counterexample: satellite downlink FIFO holds
    // [P1(A lost), P2(A lost), P3(B healthy)]. Terminating P1 must also purge
    // dead head P2 so healthy P3 is delivered instead of freezing until horizon.
    SimConfig config;
    config.orbit.satellites = 1;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 70.0;
    config.orbit.geometry_loss = false;
    config.control.enabled = false;
    config.duration_s = 0.6;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    config.links[0].constant_bps = 100'000'000;
    config.links[1].constant_bps = 100'000'000;
    config.links[2].constant_bps = 100'000;
    for (LinkConfig& link : config.links) {
        link.buffer_bits = 240'000;
    }
    EphemerisTable ephemeris{0.05, 13, 1, {}};
    for (std::uint32_t step = 0; step < ephemeris.steps; ++step) {
        // Sat starts near (0, 0) visible to both A(0, -1) and B(0, 1), then
        // moves east to (0, +1.5) so A drops below 70 deg elevation while B
        // stays visible overhead.
        const double lon = std::min(1.5, 0.6 * static_cast<double>(step));
        ephemeris.ecef_km.push_back(spherical(0.0, lon));
    }
    const std::array cells{GroundPoint{0.0, -1.0}, GroundPoint{0.0, 1.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{1}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.001, CellId{1}, CellId{0}, 12'000, FlowId{1}},
        PacketArrival{0.002, CellId{1}, CellId{1}, 12'000, FlowId{2}}};
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                  Topology(empty_topology(1)));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[
                static_cast<std::size_t>(Fate::geometry_loss_in_flight)] == 2,
            "shared downlink FIFO did not purge both geometrically dead A packets");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "healthy tail packet P3 froze behind dead downlink heads");
}

void test_polar_incumbent_hands_over_when_last_isl_drops() {
    // Codex M2 counterexample: high-elevation incumbent sat 0 loses its only
    // ISL (node 2 fails), while lower-elevation sat 1 has an active ISL to
    // sat 2? Use 4 sats: sat 0 <-> sat 2 (fails at t=0.05), sat 1 <-> sat 3
    // (healthy). Even with high hysteresis_deg, cell must hand over from 0 to 1.
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.polar_lat_threshold_deg = 70.0;
    config.orbit.geometry_loss = false;
    config.access.hysteresis_deg = 30.0;
    config.access.min_dwell_s = 1.0;
    config.control.enabled = false;
    config.duration_s = 0.3;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 100'000'000;
        link.buffer_bits = 240'000;
    }
    const std::vector<Vec3> positions{
        spherical(0.0, 0.0), spherical(0.0, 12.0),
        spherical(0.0, 2.0), spherical(0.0, 14.0)};
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::east)] = SatId{2};
    adjacency[2][index(Direction::west)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{1};
    EphemerisTable ephemeris = static_ephemeris(config.duration_s, positions);
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 1'200, FlowId{0}},
        PacketArrival{0.08, CellId{0}, CellId{0}, 1'200, FlowId{1}}};
    const std::array outages{
        OutageEvent{OutageKind::node, 2, 0.04, 0.25, 0.0}};
    PolarCapture capture;
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                  LearningConfig{}, capture_first_sat_plugin, &capture,
                  std::move(ephemeris), Topology(adjacency));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 2,
            "polar incumbent failover fixture failed to deliver both packets");
    require(capture.routed.size() >= 2 &&
                capture.routed.front().value == 0U &&
                capture.routed.back().value == 1U,
            "incumbent satellite without usable ISL did not hand over under polar threshold");
}

void test_origin_features_mixed_finite_and_unbounded_ports() {
    // Codex m1 counterexample: buffer_bits = {1000, 0, 0, 0},
    // queue_bits = {0, 1000, 0, 0}, unbounded_norm = 1000 -> 1000 / 4000 = 0.25.
    std::vector<Neighbors> graph(2);
    graph[0][index(Direction::north)] = SatId{1};
    graph[1][index(Direction::south)] = SatId{0};
    const Topology topology(graph);
    LocalCache cache(2, 1);
    const std::array<std::uint64_t, 1> served{0};
    Advertisement ad{};
    ad.origin = SatId{1};
    ad.generated_at = 0.0;
    ad.expires_at = 10.0;
    ad.buffer_bits = {1000, 0, 0, 0};
    ad.queue_bits = {0, 1000, 0, 0};
    ad.delay_s.fill(1.0);
    ad.propagation_s.fill(1.0);
    ad.position_km = Vec3{7000.0, 0.0, 0.0};
    ad.serve_cells = served;
    require(cache.receive(ad, 1.0, 1), "mixed advertisement was not cached");
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 100'000, 1.0, true};
    }
    const RouteView route{
        .sat = SatId{0}, .dst = CellId{0}, .now = 2.0, .packet_bits = 100,
        .direct_delivery = false, .previous = std::nullopt, .links = links,
        .topology = topology, .cache = cache, .destination_anchor = std::nullopt};
    const ObservationView view{route, GroundPoint{0.0, 0.0},
                               GroundPoint{10.0, 20.0},
                               Vec3{7000.0, 0.0, 0.0}, 0.5F, 1, 1,
                               10.0, 1, 1000};
    ObservationBuilder builder(2);
    std::vector<float> output(observation_width(ObservationKind::flat_mean));
    builder.build(ObservationKind::flat_mean, view, output);
    require(std::abs(output[7] - 0.25F) < 1e-5F,
            "mixed finite/unbounded port normalization did not equal 0.25");
}

void test_codex_r2_b2_repeated_pump_preserves_queued_during_node_outage() {
    // Codex r2 B2 counterexample: sync_handover_interval_s = 0.02 triggers
    // repeated pump_resource() calls during [0.03, 0.07) node outage.
    // Queued P2 must NOT be promoted to 0-rate active service and killed.
    const std::vector<Vec3> positions{
        spherical(0.0, 0.0), spherical(0.0, 30.0)};
    std::vector<Neighbors> adjacency(2);
    adjacency[0][index(Direction::east)] = SatId{1};
    adjacency[1][index(Direction::west)] = SatId{0};
    for (bool downlink_case : {true, false}) {
        SimConfig config;
        config.orbit.satellites = 2;
        config.orbit.planes = 1;
        config.orbit.min_elevation_deg = 20.0;
        config.orbit.geometry_loss = true;
        config.orbit.max_isl_intra_km = 20'000.0;
        config.orbit.max_isl_inter_km = 20'000.0;
        config.access.sync_handover_interval_s = 0.02;
        config.control.enabled = false;
        config.duration_s = 0.5;
        config.packet_pool_capacity = 8;
        config.max_pending_events = 10'000;
        config.links[0].constant_bps = downlink_case ? 100'000'000 : 100'000;
        config.links[1].constant_bps = 100'000'000;
        config.links[2].constant_bps = downlink_case ? 100'000 : 100'000'000;
        for (LinkConfig& link : config.links) {
            link.buffer_bits = 240'000;
        }
        EphemerisTable ephemeris = static_ephemeris(config.duration_s, positions);
        const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 30.0}};
        const std::array trace{
            PacketArrival{0.0, CellId{0}, CellId{1}, 12'000, FlowId{0}},
            PacketArrival{0.001, CellId{0}, CellId{1}, 12'000, FlowId{1}}};
        const std::array outages{
            OutageEvent{OutageKind::node, 1, 0.03, 0.07, 0.0}};
        Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                      LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                      Topology(adjacency));
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.ledger.packets[
                    static_cast<std::size_t>(Fate::outage_loss_in_flight)] == 1,
                "repeated pump during node outage killed a queued packet");
        require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
                "queued packet did not survive repeated pump during node outage");
    }
}

void test_codex_r2_m2_standalone_isl_outage_triggers_polar_handover() {
    // Codex r2 M2 counterexample: standalone bidirectional OutageKind::isl on
    // incumbent sat 0's sole ISL with sync_handover_interval_s = 0 must still
    // trigger polar access re-evaluation and switch cell 0 to sat 1.
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.polar_lat_threshold_deg = 70.0;
    config.orbit.geometry_loss = false;
    config.access.hysteresis_deg = 30.0;
    config.access.min_dwell_s = 1.0;
    config.access.sync_handover_interval_s = 0.0;
    config.control.enabled = false;
    config.duration_s = 0.3;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 100'000'000;
        link.buffer_bits = 240'000;
    }
    const std::vector<Vec3> positions{
        spherical(0.0, 0.0), spherical(0.0, 12.0),
        spherical(0.0, 2.0), spherical(0.0, 14.0)};
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::east)] = SatId{2};
    adjacency[2][index(Direction::west)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{1};
    EphemerisTable ephemeris = static_ephemeris(config.duration_s, positions);
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 1'200, FlowId{0}},
        PacketArrival{0.08, CellId{0}, CellId{0}, 1'200, FlowId{1}}};
    const std::array outages{
        OutageEvent{OutageKind::isl, 0U * 4U + index(Direction::east), 0.04, 0.25, 0.0},
        OutageEvent{OutageKind::isl, 2U * 4U + index(Direction::west), 0.04, 0.25, 0.0}};
    PolarCapture capture;
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                  LearningConfig{}, capture_first_sat_plugin, &capture,
                  std::move(ephemeris), Topology(adjacency));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 2,
            "standalone ISL outage polar handover fixture did not deliver both packets");
    require(capture.routed.size() >= 2 &&
                capture.routed.front().value == 0U &&
                capture.routed.back().value == 1U,
            "standalone ISL outage did not trigger polar access handover");
}

void test_codex_r3_m2_simultaneous_isl_geometry_changes_trigger_polar_handover() {
    // Codex r3 M2 counterexample: two ISL pairs (0,1) and (2,3) fail
    // geometrically at the exact same timestamp (t=0.15s, crossing 201 km),
    // while pair (4,5) stays healthy. Cell 0 starts attached to sat 2 and must
    // hand over to sat 4 even though (0,1) is the primary scheduled group.
    SimConfig config;
    config.orbit.satellites = 6;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.polar_lat_threshold_deg = 70.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 201.0;
    config.orbit.max_isl_inter_km = 201.0;
    config.access.hysteresis_deg = 30.0;
    config.access.min_dwell_s = 1.0;
    config.access.sync_handover_interval_s = 0.0;
    config.control.enabled = false;
    config.duration_s = 0.3;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 100'000'000;
        link.buffer_bits = 240'000;
    }
    std::vector<Neighbors> adjacency(6);
    adjacency[0][index(Direction::east)] = SatId{1};
    adjacency[1][index(Direction::west)] = SatId{0};
    adjacency[2][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{2};
    adjacency[4][index(Direction::east)] = SatId{5};
    adjacency[5][index(Direction::west)] = SatId{4};

    // Two time samples (t=0 and t=0.3s): pairs (0,1) and (2,3) separate from
    // 200 km to 202 km (crossing 201 km simultaneously at t=0.15s).
    // Place (0,1) on the opposite side of Earth (-180 deg) and (2,3) near (0,0)
    // with (4,5) slightly offset at (0, 8 deg) staying 100 km apart.
    EphemerisTable ephemeris{0.3, 2, 6, {}};
    const Vec3 p0_t0{-6921.0, 0.0, 0.0};
    const Vec3 p1_t0{-6921.0, 200.0, 0.0};
    const Vec3 p2_t0{6921.0, 0.0, 0.0};
    const Vec3 p3_t0{6921.0, 200.0, 0.0};
    const Vec3 p4_t0 = spherical(0.0, 8.0);
    const Vec3 p5_t0{p4_t0.x, p4_t0.y + 100.0, p4_t0.z};
    for (const Vec3& p : {p0_t0, p1_t0, p2_t0, p3_t0, p4_t0, p5_t0}) {
        ephemeris.ecef_km.push_back(p);
    }
    const Vec3 p0_t1{-6921.0, 0.0, 0.0};
    const Vec3 p1_t1{-6921.0, 202.0, 0.0};
    const Vec3 p2_t1{6921.0, 0.0, 0.0};
    const Vec3 p3_t1{6921.0, 202.0, 0.0};
    for (const Vec3& p : {p0_t1, p1_t1, p2_t1, p3_t1, p4_t0, p5_t0}) {
        ephemeris.ecef_km.push_back(p);
    }

    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 1'200, FlowId{0}},
        PacketArrival{0.22, CellId{0}, CellId{0}, 1'200, FlowId{1}}};
    PolarCapture capture;
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, capture_first_sat_plugin, &capture,
                  std::move(ephemeris), Topology(adjacency));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 2,
            "simultaneous ISL geometry polar handover fixture failed to deliver both packets");
    require(capture.routed.size() >= 2 &&
                capture.routed.front().value == 2U &&
                capture.routed.back().value == 4U,
            "simultaneous ISL geometry changes missed polar access handover");
}

} // namespace

int main() {
    try {
        test_servicing_uplink_loss_does_not_freeze_queue();
        test_servicing_downlink_and_isl_loss_does_not_freeze();
        test_polar_access_prefers_isl_connected_satellite();
        test_origin_features_uses_finite_buffer_capacity();
        test_deliver_mask_unified_for_flat_mean_and_gat();
        test_extra_aoi_lag_applied_once_across_two_hops();
        test_rl_terminal_settlement();
        test_cost_include_propagation_flag();
        test_healthy_handover_terminates_old_servicing_uplink();
        test_shared_downlink_fifo_purges_dead_heads_for_healthy_tail();
        test_polar_incumbent_hands_over_when_last_isl_drops();
        test_origin_features_mixed_finite_and_unbounded_ports();
        test_codex_r2_b2_repeated_pump_preserves_queued_during_node_outage();
        test_codex_r2_m2_standalone_isl_outage_triggers_polar_handover();
        test_codex_r3_m2_simultaneous_isl_geometry_changes_trigger_polar_handover();
        std::cout << "wave2p5_fixes=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "wave2p5_fixes=fail: " << error.what() << '\n';
        return 1;
    }
}
