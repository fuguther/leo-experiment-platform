#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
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

std::vector<GroundPoint> cells() {
    return {GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0},
            GroundPoint{10.0, 180.0}};
}

EphemerisTable ephemeris(Time duration_s) {
    return static_ephemeris(
        duration_s,
        {Vec3{6921.0, 0.0, 0.0}, Vec3{6921.0, 100.0, 0.0},
         Vec3{6921.0, -100.0, 0.0}, Vec3{-6921.0, 0.0, 0.0}});
}

struct CaseSpec {
    LocalTelemetryMode mode = LocalTelemetryMode::live;
    RoutingKind routing = RoutingKind::shortest_delay;
    ObservationKind observation = ObservationKind::flat_mean;
    PolicyMode policy_mode = PolicyMode::q_greedy;
    bool enable_ddv = false;
    bool ddv_local_queue_from_adv = false;
    bool edge_extended = false;
    bool edge_delta_q = false;
    std::uint32_t gat_layers = 1;
};

SimConfig make_config(const CaseSpec& spec) {
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.links[0].buffer_bits = 20'000;
    config.links[0].constant_bps = 1'000'000.0;
    config.links[1].buffer_bits = 1'000'000;
    config.links[1].constant_bps = 1'000'000'000.0;
    config.links[2].buffer_bits = 1'000'000;
    config.links[2].constant_bps = 1'000'000'000.0;
    config.control.enabled = true;
    config.control.interval_s = 0.05;
    config.control.vis_k = 2;
    config.control.enable_ddv = spec.enable_ddv;
    config.control.ddv_local_queue_from_adv = spec.ddv_local_queue_from_adv;
    config.control.local_telemetry_mode = spec.mode;
    config.duration_s = 0.14;
    config.max_hops = 4;
    config.max_pending_events = 100'000;
    config.max_processed_events = 1'000'000;
    config.packet_pool_capacity = 128;
    return config;
}

LearningConfig make_learning(const CaseSpec& spec) {
    LearningConfig learning;
    learning.mode = LearningMode::train;
    learning.model.observation = spec.observation;
    learning.model.scope = AgentScope::shared;
    learning.model.hidden1 = 8;
    learning.model.hidden2 = 4;
    learning.model.gat_hidden = 8;
    learning.model.gat_heads = 2;
    learning.model.gat_layers = spec.gat_layers;
    learning.model.policy_mode = spec.policy_mode;
    learning.model.edge_use_slack_and_slope = spec.edge_extended;
    learning.batch_size = 1;
    learning.train_every = 1;
    learning.replay_capacity_per_agent = 1;
    learning.epsilon_start = 0.0F;
    learning.epsilon_end = 0.0F;
    learning.epsilon_decay_s = 1.0;
    learning.edge_delta_q = spec.edge_delta_q;
    learning.edge_pbrs_weight = 0.0F;
    return learning;
}

std::vector<float> initial_weights(const LearningConfig& learning,
                                   RoutingKind routing) {
    const std::size_t stride = weights_per_agent(learning.model);
    std::vector<float> weights(stride, 0.01F);
    if (routing == RoutingKind::primal_cvar) {
        std::fill(weights.begin(), weights.end(), 0.0F);
        // The final MLP bias vector is the tail of the parameter layout.
        weights[stride - 5U + index(action(Direction::north))] = 1000.0F;
    }
    return weights;
}

std::vector<PacketArrival> probe_only_trace() {
    return {PacketArrival{0.07, CellId{0}, CellId{2}, 12'000, FlowId{0}}};
}

std::vector<PacketArrival> burst_plus_probe_trace() {
    std::vector<PacketArrival> trace;
    trace.reserve(9);
    for (std::uint32_t i = 0; i < 8; ++i) {
        trace.push_back(PacketArrival{
            0.06, CellId{0}, CellId{1}, 12'000, FlowId{10 + i}});
    }
    const std::vector<PacketArrival> probe = probe_only_trace();
    trace.insert(trace.end(), probe.begin(), probe.end());
    return trace;
}

struct ReplayRow {
    std::vector<float> state;
    std::uint8_t action{};
};

struct RunResult {
    std::vector<ReplayRow> rows;
    RunSummary summary;
};

RunResult run_and_collect(
    const SimConfig& config, const LearningConfig& learning,
    const std::vector<PacketArrival>& trace,
    const std::vector<OutageEvent>& outages, RoutingKind routing) {
    const std::vector<GroundPoint> ground_cells = cells();
    Kernel kernel(config, ground_cells, trace, outages, routing, learning,
                  nullptr, nullptr, ephemeris(config.duration_s),
                  Topology(diamond_topology()));
    kernel.sync_weights(initial_weights(learning, routing));
    RunResult result;
    while (!kernel.done()) {
        const std::span<const SatId> ready = kernel.run_until_train_ready();
        for (const SatId agent : ready) {
            const ReplayBatch batch = kernel.sample_replay(agent, 1);
            for (std::size_t row = 0; row < batch.count; ++row) {
                ReplayRow captured;
                captured.state.assign(
                    batch.states.begin() + row * batch.width,
                    batch.states.begin() + (row + 1U) * batch.width);
                captured.action = batch.actions[row];
                result.rows.push_back(std::move(captured));
            }
        }
    }
    result.summary = kernel.finalize();
    return result;
}

bool same_float_bits(const std::vector<float>& lhs,
                     const std::vector<float>& rhs) {
    return lhs.size() == rhs.size() &&
           (lhs.empty() ||
            std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(float)) == 0);
}

bool same_row(const ReplayRow& lhs, const ReplayRow& rhs) {
    return lhs.action == rhs.action && same_float_bits(lhs.state, rhs.state);
}

std::vector<std::size_t> probe_key_offsets(ObservationKind kind,
                                           std::size_t width) {
    switch (kind) {
    case ObservationKind::neighbor_1hop:
        return {23, 24, 25};
    case ObservationKind::flat_mean:
        return {11, 12, 13};
    case ObservationKind::gat:
        return {graph_tail_offset + 7, graph_tail_offset + 8,
                graph_tail_offset + 9};
    case ObservationKind::edge_tree: {
        require(width % 4U == 0U && width / 4U >= 5U,
                "edge_tree observation width is invalid");
        const std::size_t row_width = width / 4U;
        std::vector<std::size_t> offsets;
        offsets.reserve(8);
        for (std::size_t dir = 0; dir < 4U; ++dir) {
            offsets.push_back(dir * row_width + 2U);
            offsets.push_back(dir * row_width + 3U);
        }
        return offsets;
    }
    case ObservationKind::flat_edge_slots:
        return {1, 2, 3};
    }
    throw std::runtime_error("unsupported observation kind for probe key");
}

bool same_key(const ReplayRow& row, const ReplayRow& reference,
              const std::vector<std::size_t>& offsets) {
    if (row.state.size() != reference.state.size()) {
        return false;
    }
    for (const std::size_t offset : offsets) {
        if (std::memcmp(&row.state[offset], &reference.state[offset],
                        sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

bool find_probe_first_decision(const std::vector<ReplayRow>& rows,
                               const ReplayRow& reference,
                               ObservationKind kind, ReplayRow& match) {
    const std::vector<std::size_t> offsets =
        probe_key_offsets(kind, reference.state.size());
    std::size_t matches = 0;
    for (const ReplayRow& row : rows) {
        if (same_key(row, reference, offsets)) {
            ++matches;
            match = row;
        }
    }
    return matches == 1U;
}

void require_conservation(const RunSummary& summary,
                          std::size_t expected_packets, Bits expected_bits,
                          const char* label) {
    const FateLedger& ledger = summary.ledger;
    require(ledger.emitted_packets == expected_packets, label);
    require(ledger.emitted_bits == expected_bits, label);
    std::uint64_t packets = 0;
    Bits bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        packets += ledger.packets[i];
        bits += ledger.bits[i];
    }
    require(packets == ledger.emitted_packets, label);
    require(bits == ledger.emitted_bits, label);
}

void test_snapshot_config_validation() {
    CaseSpec spec;
    spec.mode = LocalTelemetryMode::snapshot;
    SimConfig config = make_config(spec);
    require(config.control.local_telemetry_mode == LocalTelemetryMode::snapshot,
            "snapshot configuration did not retain its mode");
    config.control.enabled = false;
    const std::vector<GroundPoint> ground_cells = cells();
    const std::vector<PacketArrival> empty_trace;
    const std::vector<OutageEvent> no_outages;
    bool threw = false;
    try {
        Kernel kernel(config, ground_cells, empty_trace, no_outages,
                      RoutingKind::shortest_delay, LearningConfig{}, nullptr,
                      nullptr, ephemeris(0.1), Topology(diamond_topology()));
        (void)kernel;
    } catch (const std::invalid_argument& error) {
        threw = std::string(error.what()).find("local_telemetry_mode") !=
                std::string::npos;
    }
    require(threw,
            "snapshot mode with disabled control did not throw invalid_argument");

    config.control.enabled = true;
    config.control.local_telemetry_mode = LocalTelemetryMode::live;
    config.control.rl_use_causal_queue_pred = true;
    threw = false;
    try {
        (void)run_and_collect(config, make_learning(spec), probe_only_trace(),
                              no_outages, RoutingKind::learned);
    } catch (const std::invalid_argument& error) {
        threw = std::string(error.what()).find("rl_use_causal_queue_pred") != std::string::npos;
    }
    require(threw, "causal RL silently used live telemetry");
    config.control.rl_use_causal_queue_pred = false;
    config.control.local_telemetry_mode = LocalTelemetryMode::snapshot;
    config.control.trigger = ControlTrigger::threshold_voi;
    threw = false;
    try {
        Kernel kernel(config, ground_cells, empty_trace, no_outages,
                      RoutingKind::shortest_delay, LearningConfig{}, nullptr,
                      nullptr, ephemeris(0.1), Topology(diamond_topology()));
        (void)kernel;
    } catch (const std::invalid_argument& error) {
        threw = std::string(error.what()).find("local_telemetry_mode") !=
                std::string::npos;
    }
    require(threw,
            "snapshot mode with non-periodic trigger did not throw invalid_argument");
}

void test_counterfactual_observation_and_action_parity(
    const char* label, const CaseSpec& spec) {
    const SimConfig config = make_config(spec);
    const LearningConfig learning = make_learning(spec);
    const std::vector<OutageEvent> no_outages;
    const std::vector<PacketArrival> probe = probe_only_trace();
    const std::vector<PacketArrival> burst = burst_plus_probe_trace();
    const RunResult result_a = run_and_collect(
        config, learning, probe, no_outages, spec.routing);
    const RunResult result_b = run_and_collect(
        config, learning, burst, no_outages, spec.routing);
    require(!result_a.rows.empty(), label);
    require(!result_b.rows.empty(), label);
    require_conservation(result_a.summary, probe.size(),
                         static_cast<Bits>(probe.size()) * 12'000, label);
    require_conservation(result_b.summary, burst.size(),
                         static_cast<Bits>(burst.size()) * 12'000, label);
    const std::size_t isl_drops =
        static_cast<std::size_t>(Fate::isl_queue_full);
    const FateLedger& ledger_a = result_a.summary.ledger;
    const FateLedger& ledger_b = result_b.summary.ledger;
    require(ledger_b.packets[isl_drops] > ledger_a.packets[isl_drops] &&
                ledger_b.packets[isl_drops] > 0U,
            label);
    require(ledger_b.bits[isl_drops] > ledger_a.bits[isl_drops], label);
    ReplayRow probe_first;
    require(find_probe_first_decision(result_b.rows, result_a.rows.front(),
                                      learning.model.observation, probe_first),
            label);
    require(same_row(probe_first, result_a.rows.front()), label);
}

void test_causal_observation(const CaseSpec& spec) {
    auto config = make_config(spec);
    const auto learning = make_learning(spec);
    auto trace = burst_plus_probe_trace();
    trace.back().emit_time_s = 0.077;
    const auto run = [&](const std::vector<OutageEvent>& outages) {
        return run_and_collect(config, learning, trace, outages, spec.routing);
    };
    const auto reference = run_and_collect(
        config, learning, probe_only_trace(), {}, spec.routing).rows.front();
    const auto original = run({});
    config.control.rl_use_causal_queue_pred = false;
    const auto disabled = run({});
    require(original.rows.size() == disabled.rows.size(), "default replay length");
    for (std::size_t i = 0; i < original.rows.size(); ++i) {
        require(same_row(original.rows[i], disabled.rows[i]), "disabled replay changed");
    }
    config.control.rl_use_causal_queue_pred = true;
    const auto normal = run({});
    // Normal service drains the physical queue between the burst and
    // probe. The 50 ms snapshot and locally issued actions are unchanged.
    const auto slowed = run({{OutageKind::isl, 0, 0.055, 0.09, 0.1},
                             {OutageKind::isl, 1, 0.055, 0.09, 0.1}});
    require(normal.summary.ledger.packets != slowed.summary.ledger.packets,
            "service perturbation must change the physical outcome");
    ReplayRow a, b;
    require(find_probe_first_decision(normal.rows, reference, spec.observation, a) &&
            find_probe_first_decision(slowed.rows, reference, spec.observation, b),
            "causal probe missing");
    require(same_row(a, b), "hidden service affected predicted replay");
    const auto offset = spec.observation == ObservationKind::gat ? graph_tail_offset + 1U :
        (spec.observation == ObservationKind::edge_tree ||
         spec.observation == ObservationKind::flat_edge_slots) ? 5U : 1U;
    require(a.state[offset] > reference.state[offset] && a.state[offset] < 1.0F,
            "local dispatch and drain missing from observation");
}

void test_skylink_snapshot_feedback() {
    CaseSpec spec;
    spec.mode = LocalTelemetryMode::snapshot;
    auto config = make_config(spec);
    config.orbit.satellites = 2;
    config.links[0].buffer_bits = 12'000;
    std::vector<Neighbors> peers(2);
    peers[0][0] = SatId{1};
    peers[1][1] = SatId{0};
    const auto run = [&](double start, double last, bool slow) {
        const std::array trace{
            PacketArrival{start, CellId{0}, CellId{1}, 12'000, FlowId{0}},
            PacketArrival{start + 0.001, CellId{0}, CellId{1}, 12'000, FlowId{1}},
            PacketArrival{last, CellId{0}, CellId{1}, 12'000, FlowId{2}}};
        std::vector<OutageEvent> outages;
        if (slow) outages.push_back({OutageKind::isl, 0, 0.055, 0.09, 0.1});
        const auto ground = cells();
        Kernel kernel(config, ground, trace, outages, RoutingKind::skylink_mab,
                      LearningConfig{}, nullptr, nullptr,
                      static_ephemeris(config.duration_s, {{6921, 0, 0}, {-6921, 0, 0}}),
                      Topology(peers));
        kernel.run_until(config.duration_s);
        auto summary = kernel.finalize();
        require_conservation(summary, 3, 36'000, "MAB conservation");
        require(summary.physical_fifo_service_violations == 0, "MAB service order");
        return summary;
    };
    for (auto policy : {DropPolicy::drop_tail, DropPolicy::head_drop}) {
        config.links[0].drop_policy = policy;
        config.routing_params.skylink_snapshot_feedback = false;
        const auto legacy = run(0.06, 0.08, true);
        require(legacy.skylink_feedback_penalties == 1 &&
                run(0.06, 0.08, false).skylink_feedback_penalties == 0,
                "legacy MAB must observe live rejection or eviction");
        config.routing_params.skylink_snapshot_feedback = true;
        const auto slow = run(0.06, 0.08, true);
        const auto fast = run(0.06, 0.08, false);
        require(slow.ledger.packets == legacy.ledger.packets &&
                slow.ledger.packets != fast.ledger.packets &&
                slow.isl_head_drop_evictions == (policy == DropPolicy::head_drop),
                "hidden physical outcomes did not differ as expected");
        require(slow.skylink_feedback_penalties == 0 &&
                fast.skylink_feedback_penalties == 0, "physical outcome leaked");
        const auto drained = run(0.044, 0.08, false);
        require(drained.skylink_feedback_penalties == 1 &&
                drained.ledger.packets[static_cast<std::size_t>(Fate::isl_queue_full)] == 0,
                "full snapshot must predict rejection or eviction after drain");
    }
    config.links[0].buffer_bits = 0;
    require(run(0.044, 0.08, false).skylink_feedback_penalties == 0,
            "unlimited buffer must never penalize");
}

struct PluginCapture {
    Time now{};
    std::uint32_t sat{};
    bool direct_delivery{};
    bool attempt_isl_admission{};
    std::array<Bits, 4> waiting_data{};
    std::array<Bits, 4> waiting_control{};
    std::array<bool, 4> available{};
    std::array<double, 4> delay{};
    std::array<double, 4> rate{};
    std::array<double, 4> propagation{};
    ActionMask legal{};
    Action chosen = Action::deliver;
};

struct PluginState {
    std::vector<PluginCapture> captures;
};

std::optional<Action> capture_plugin(const RouteView& view, ActionMask legal,
                                     void* opaque) {
    auto& state = *static_cast<PluginState*>(opaque);
    Action chosen = Action::deliver;
    bool found = false;
    for (std::size_t i = 0; i < legal.size(); ++i) {
        if (legal[i]) {
            chosen = static_cast<Action>(i);
            found = true;
            break;
        }
    }
    if (!found) {
        return std::nullopt;
    }
    if (view.sat.value == 0U && view.now >= 0.07 && view.now < 0.075) {
        PluginCapture capture;
        capture.now = view.now;
        capture.sat = view.sat.value;
        capture.direct_delivery = view.direct_delivery;
        capture.attempt_isl_admission = view.attempt_isl_admission;
        capture.legal = legal;
        capture.chosen = chosen;
        for (Direction direction : directions) {
            const std::size_t dir = index(direction);
            capture.waiting_data[dir] = view.links[dir].waiting_bits;
            capture.waiting_control[dir] = view.links[dir].waiting_control_bits;
            capture.available[dir] = view.links[dir].available;
            capture.delay[dir] = view.links[dir].delay_s;
            capture.rate[dir] = view.links[dir].effective_rate_bps;
            capture.propagation[dir] = view.links[dir].propagation_s;
        }
        state.captures.push_back(capture);
    }
    return chosen;
}

bool same_double_bits(double lhs, double rhs) {
    return std::memcmp(&lhs, &rhs, sizeof(double)) == 0;
}

bool same_capture(const PluginCapture& lhs, const PluginCapture& rhs) {
    if (!same_double_bits(lhs.now, rhs.now) || lhs.sat != rhs.sat ||
        lhs.direct_delivery != rhs.direct_delivery ||
        lhs.attempt_isl_admission != rhs.attempt_isl_admission ||
        lhs.legal != rhs.legal || lhs.chosen != rhs.chosen) {
        return false;
    }
    for (std::size_t dir = 0; dir < 4U; ++dir) {
        if (lhs.waiting_data[dir] != rhs.waiting_data[dir] ||
            lhs.waiting_control[dir] != rhs.waiting_control[dir] ||
            lhs.available[dir] != rhs.available[dir] ||
            !same_double_bits(lhs.delay[dir], rhs.delay[dir]) ||
            !same_double_bits(lhs.rate[dir], rhs.rate[dir]) ||
            !same_double_bits(lhs.propagation[dir], rhs.propagation[dir])) {
            return false;
        }
    }
    return true;
}

bool capture_differs_in_queues(const PluginCapture& lhs,
                               const PluginCapture& rhs) {
    if (lhs.waiting_data != rhs.waiting_data ||
        lhs.waiting_control != rhs.waiting_control) {
        return true;
    }
    return false;
}

std::vector<PluginCapture> run_plugin_probe(
    const CaseSpec& spec, const std::vector<PacketArrival>& trace,
    const std::vector<OutageEvent>& outages) {
    const SimConfig config = make_config(spec);
    const std::vector<GroundPoint> ground_cells = cells();
    PluginState state;
    Kernel kernel(config, ground_cells, trace, outages,
                  RoutingKind::shortest_delay, LearningConfig{},
                  capture_plugin, &state, ephemeris(config.duration_s),
                  Topology(diamond_topology()));
    kernel.run_until(config.duration_s);
    return state.captures;
}

void test_snapshot_route_view_and_link_availability_parity() {
    CaseSpec snapshot;
    snapshot.mode = LocalTelemetryMode::snapshot;
    const std::vector<OutageEvent> no_outages;
    const std::vector<PacketArrival> trace = probe_only_trace();
    const auto snapshot_a =
        run_plugin_probe(snapshot, trace, no_outages);
    const auto snapshot_b =
        run_plugin_probe(snapshot, burst_plus_probe_trace(), no_outages);
    require(!snapshot_a.empty() && snapshot_a.size() == snapshot_b.size(),
            "snapshot plugin probe count mismatch");
    require(same_capture(snapshot_a.front(), snapshot_b.front()),
            "snapshot route view changed under a between-tick queue burst");

    OutageEvent isl_outage{};
    isl_outage.kind = OutageKind::isl;
    isl_outage.target_id =
        SatId{0}.value * 4U + static_cast<std::uint32_t>(index(Direction::north));
    isl_outage.t_start = 0.06;
    isl_outage.t_end = 0.09;
    isl_outage.rate_scale = 0.0;
    const std::vector<OutageEvent> isl_outages{isl_outage};
    const auto snapshot_outage =
        run_plugin_probe(snapshot, trace, isl_outages);
    require(!snapshot_outage.empty(), "snapshot outage probe missing");
    require(same_capture(snapshot_a.front(), snapshot_outage.front()),
            "snapshot route view changed under a between-tick ISL outage");

    CaseSpec live;
    live.mode = LocalTelemetryMode::live;
    const auto live_a = run_plugin_probe(live, trace, no_outages);
    const auto live_b =
        run_plugin_probe(live, burst_plus_probe_trace(), no_outages);
    const auto live_outage =
        run_plugin_probe(live, trace, isl_outages);
    require(!live_a.empty() && !live_b.empty() && !live_outage.empty(),
            "live plugin probe missing");
    require(capture_differs_in_queues(live_a.front(), live_b.front()),
            "live mode no longer observes the live local queue");
    require(live_a.front().available != live_outage.front().available,
            "live mode no longer observes the live link availability");

    CaseSpec live_training;
    live_training.mode = LocalTelemetryMode::live;
    live_training.routing = RoutingKind::shortest_delay;
    const SimConfig config = make_config(live_training);
    const LearningConfig learning = make_learning(live_training);
    const RunResult live_rows_a = run_and_collect(
        config, learning, probe_only_trace(), no_outages,
        live_training.routing);
    const RunResult live_rows_b = run_and_collect(
        config, learning, burst_plus_probe_trace(), no_outages,
        live_training.routing);
    require(!live_rows_a.rows.empty() && !live_rows_b.rows.empty(),
            "live training probe transitions missing");
    ReplayRow live_probe_first;
    require(find_probe_first_decision(live_rows_b.rows,
                                      live_rows_a.rows.front(),
                                      learning.model.observation,
                                      live_probe_first),
            "live probe first decision was missing or ambiguous");
    require(!same_row(live_probe_first, live_rows_a.rows.front()),
            "live counterfactual unexpectedly masked the local queue burst");
}

void test_default_live_and_ddv_compat() {
    const SimConfig defaults;
    require(!defaults.control.rl_use_causal_queue_pred &&
            !defaults.routing_params.skylink_snapshot_feedback,
            "causal upgrades must be opt-in");
    require(defaults.control.local_telemetry_mode == LocalTelemetryMode::live,
            "default local telemetry mode must remain live");

    CaseSpec ddv_from_adv;
    ddv_from_adv.mode = LocalTelemetryMode::snapshot;
    ddv_from_adv.routing = RoutingKind::ddv;
    ddv_from_adv.enable_ddv = true;
    ddv_from_adv.ddv_local_queue_from_adv = true;
    test_counterfactual_observation_and_action_parity(
        "snapshot DDV with legacy local-queue-from-adv option leaked live queues",
        ddv_from_adv);
}

} // namespace

int main() {
    try {
        test_snapshot_config_validation();
        test_default_live_and_ddv_compat();

        CaseSpec ddv;
        ddv.mode = LocalTelemetryMode::snapshot;
        ddv.routing = RoutingKind::ddv;
        ddv.enable_ddv = true;
        test_counterfactual_observation_and_action_parity(
            "snapshot ddv counterfactual mismatch", ddv);

        CaseSpec shortest_delay;
        shortest_delay.mode = LocalTelemetryMode::snapshot;
        shortest_delay.routing = RoutingKind::shortest_delay;
        test_counterfactual_observation_and_action_parity(
            "snapshot shortest_delay counterfactual mismatch", shortest_delay);

        CaseSpec mlp;
        mlp.mode = LocalTelemetryMode::snapshot;
        mlp.routing = RoutingKind::learned;
        mlp.observation = ObservationKind::flat_mean;
        mlp.enable_ddv = true;
        test_counterfactual_observation_and_action_parity(
            "snapshot ddqn_mlp +D-DV counterfactual mismatch", mlp);

        CaseSpec edge;
        edge.mode = LocalTelemetryMode::snapshot;
        edge.routing = RoutingKind::learned;
        edge.observation = ObservationKind::edge_tree;
        edge.enable_ddv = true;
        edge.edge_extended = true;
        edge.edge_delta_q = true;
        test_counterfactual_observation_and_action_parity(
            "snapshot edgeroute_tree +D-DV counterfactual mismatch", edge);

        CaseSpec gat;
        gat.mode = LocalTelemetryMode::snapshot;
        gat.routing = RoutingKind::learned;
        gat.observation = ObservationKind::gat;
        gat.gat_layers = 2;
        test_counterfactual_observation_and_action_parity(
            "snapshot ddqn_gat_l2 counterfactual mismatch", gat);

        CaseSpec primal;
        primal.mode = LocalTelemetryMode::snapshot;
        primal.routing = RoutingKind::primal_cvar;
        primal.observation = ObservationKind::flat_mean;
        primal.policy_mode = PolicyMode::stochastic_logits;
        test_counterfactual_observation_and_action_parity(
            "snapshot primal_cvar counterfactual mismatch", primal);

        test_skylink_snapshot_feedback();
        CaseSpec slots = mlp;
        slots.observation = ObservationKind::flat_edge_slots;
        CaseSpec neighbor = mlp;
        neighbor.observation = ObservationKind::neighbor_1hop;
        for (const auto& spec : {mlp, edge, gat, primal, slots, neighbor}) {
            test_causal_observation(spec);
        }
        test_snapshot_route_view_and_link_availability_parity();

        CaseSpec live_ddv;
        live_ddv.mode = LocalTelemetryMode::live;
        live_ddv.routing = RoutingKind::ddv;
        live_ddv.enable_ddv = true;
    const SimConfig config = make_config(live_ddv);
    const LearningConfig learning = make_learning(live_ddv);
    const std::vector<OutageEvent> no_outages;
    const RunResult live_result = run_and_collect(
        config, learning, probe_only_trace(), no_outages,
        live_ddv.routing);
    require(!live_result.rows.empty(),
                "live mode did not record a probe transition");
    } catch (const std::exception& error) {
        std::cerr << "test_strict_local_telemetry failed: " << error.what()
                  << "\n";
        return 1;
    }
    std::cout << "test_strict_local_telemetry=pass\n";
    return 0;
}
