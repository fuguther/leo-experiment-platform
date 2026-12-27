#include "leo_core/geometry.hpp"
#include "leo_core/kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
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

SimConfig make_training_config(Time duration) {
    SimConfig config;
    config.orbit.satellites = 6;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000;
    config.orbit.max_isl_inter_km = 20'000;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 480'000;
    }
    config.control.enabled = false;
    config.duration_s = duration;
    config.max_hops = 8;
    config.max_pending_events = 200'000;
    config.max_processed_events = 2'000'000;
    config.packet_pool_capacity = 256;
    return config;
}

std::vector<PacketArrival> make_training_trace() {
    std::vector<PacketArrival> trace;
    trace.reserve(8);
    for (std::uint32_t i = 0; i < 8; ++i) {
        trace.push_back(PacketArrival{
            0.005 + 0.008 * static_cast<Time>(i),
            CellId{0}, CellId{1}, 12'000, FlowId{i % 2U}});
    }
    return trace;
}

LearningConfig make_training_learning(ObservationKind observation,
                                      AgentScope scope, PolicyMode policy) {
    LearningConfig learning;
    learning.mode = LearningMode::train;
    learning.model.observation = observation;
    learning.model.scope = scope;
    learning.model.gat_layers = 2;
    learning.model.hidden1 = 8;
    learning.model.hidden2 = 4;
    learning.model.policy_mode = policy;
    learning.batch_size = 4;
    learning.train_every = 4;
    learning.replay_capacity_per_agent = 128;
    learning.epsilon_start = 0.1F;
    learning.epsilon_end = 0.05F;
    if (observation == ObservationKind::edge_tree) {
        learning.edge_outage_aware_reward = true;
        learning.edge_clean_reward = true;
        learning.edge_pbrs_weight = 0.25F;
        learning.model.edge_kl_alpha = 0.10F;
    }
    if (observation == ObservationKind::flat_edge_slots) {
        learning.reward.kind = RewardKind::excess_delay;
    }
    return learning;
}

std::vector<float> constant_output_weights(const ModelConfig& model,
                                           std::uint32_t agents,
                                           const QValues& output) {
    const std::size_t stride = weights_per_agent(model);
    std::vector<float> weights(stride * agents, 0.0F);
    for (std::uint32_t agent = 0; agent < agents; ++agent) {
        float* tail = weights.data() + (agent + 1U) * stride - output.size();
        std::copy(output.begin(), output.end(), tail);
    }
    return weights;
}

struct CapturedRun {
    RunSummary summary{};
    std::vector<float> states;
    std::vector<float> next_states;
    std::vector<float> rewards;
    std::vector<float> costs;
    std::vector<float> log_prior;
    std::vector<float> next_log_prior;
    std::vector<std::uint8_t> actions;
    std::vector<std::uint8_t> dones;
    std::vector<std::uint8_t> next_legal;
};

CapturedRun run_training(const SimConfig& config,
                         const std::vector<GroundPoint>& cells,
                         const std::vector<PacketArrival>& trace,
                         const std::vector<OutageEvent>& outages,
                         RoutingKind routing, LearningConfig learning) {
    const std::uint32_t agents =
        learning.model.scope == AgentScope::shared
            ? 1U
            : config.orbit.satellites;
    Kernel kernel(config, cells, trace, outages, routing, learning);
    kernel.sync_weights(
        std::vector<float>(weights_per_agent(learning.model) * agents, 0.01F));
    CapturedRun run;
    const std::size_t width = model_observation_width(learning.model);
    while (!kernel.done()) {
        const std::span<const SatId> ready = kernel.run_until_train_ready();
        for (const SatId agent : ready) {
            const ReplayBatch batch =
                kernel.sample_replay(agent, learning.batch_size);
            require(batch.count > 0 && batch.width == width,
                    "training replay batch shape mismatch");
            require(batch.states.size() == batch.count * width &&
                        batch.next_states.size() == batch.count * width,
                    "training replay state storage mismatch");
            for (const float value : batch.states) {
                require(std::isfinite(value),
                        "training replay state contains NaN/Inf");
            }
            for (const float value : batch.next_states) {
                require(std::isfinite(value),
                        "training replay next_state contains NaN/Inf");
            }
            for (const float value : batch.rewards) {
                require(std::isfinite(value),
                        "training replay reward contains NaN/Inf");
            }
            for (const float value : batch.costs) {
                require(std::isfinite(value) && value >= 0.0F,
                        "training replay cost is invalid");
            }
            for (const float value : batch.log_prior) {
                require(std::isfinite(value),
                        "training replay log_prior contains NaN/Inf");
            }
            for (const float value : batch.next_log_prior) {
                require(std::isfinite(value),
                        "training replay next_log_prior contains NaN/Inf");
            }
            for (std::size_t row = 0; row < batch.count; ++row) {
                require(batch.actions[row] < 5U,
                        "training replay action is out of range");
                if (batch.dones[row] == 0) {
                    bool any_legal = false;
                    for (std::size_t action_index = 0; action_index < 5U;
                         ++action_index) {
                        any_legal = any_legal ||
                            batch.next_legal[row * 5U + action_index] != 0;
                    }
                    require(any_legal,
                            "nonterminal training transition has empty next mask");
                }
            }
            run.states.insert(run.states.end(), batch.states.begin(),
                              batch.states.end());
            run.next_states.insert(run.next_states.end(),
                                   batch.next_states.begin(),
                                   batch.next_states.end());
            run.rewards.insert(run.rewards.end(), batch.rewards.begin(),
                               batch.rewards.end());
            run.costs.insert(run.costs.end(), batch.costs.begin(),
                             batch.costs.end());
            run.log_prior.insert(run.log_prior.end(), batch.log_prior.begin(),
                                 batch.log_prior.end());
            run.next_log_prior.insert(run.next_log_prior.end(),
                                      batch.next_log_prior.begin(),
                                      batch.next_log_prior.end());
            run.actions.insert(run.actions.end(), batch.actions.begin(),
                               batch.actions.end());
            run.dones.insert(run.dones.end(), batch.dones.begin(),
                             batch.dones.end());
            run.next_legal.insert(run.next_legal.end(),
                                  batch.next_legal.begin(),
                                  batch.next_legal.end());
        }
    }
    run.summary = kernel.finalize();
    std::uint64_t fate_packets = 0;
    Bits fate_bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        fate_packets += run.summary.ledger.packets[i];
        fate_bits += run.summary.ledger.bits[i];
    }
    require(fate_packets == run.summary.ledger.emitted_packets,
            "training run violated packet conservation");
    require(fate_bits == run.summary.ledger.emitted_bits,
            "training run violated bit conservation");
    require(run.summary.ledger.emitted_packets == trace.size(),
            "training run did not emit every trace row");
    require(run.summary.transitions > 0 && run.summary.decisions > 0,
            "training run produced no transitions");
    return run;
}

bool same_double(double lhs, double rhs) {
    return (std::isnan(lhs) && std::isnan(rhs)) || lhs == rhs;
}

void require_same_run(const CapturedRun& lhs, const CapturedRun& rhs,
                      const char* label) {
    require(lhs.states == rhs.states && lhs.next_states == rhs.next_states &&
                lhs.rewards == rhs.rewards && lhs.costs == rhs.costs &&
                lhs.log_prior == rhs.log_prior &&
                lhs.next_log_prior == rhs.next_log_prior &&
                lhs.actions == rhs.actions && lhs.dones == rhs.dones &&
                lhs.next_legal == rhs.next_legal,
            (std::string(label) + " replay contents diverged between seeds")
                .c_str());
    const RunSummary& a = lhs.summary;
    const RunSummary& b = rhs.summary;
    const bool equal =
        a.end_s == b.end_s && a.events == b.events &&
        a.decisions == b.decisions && a.transitions == b.transitions &&
        a.training_batches == b.training_batches &&
        a.ledger.emitted_packets == b.ledger.emitted_packets &&
        a.ledger.emitted_bits == b.ledger.emitted_bits &&
        a.ledger.packets == b.ledger.packets &&
        a.ledger.bits == b.ledger.bits &&
        a.control.generated == b.control.generated &&
        a.control.transmissions == b.control.transmissions &&
        a.control.received == b.control.received &&
        a.control.expired == b.control.expired &&
        a.control.dropped == b.control.dropped &&
        a.control.accepted_cache_updates ==
            b.control.accepted_cache_updates &&
        a.control.valid_cache_reads == b.control.valid_cache_reads &&
        a.control.emitted_control_bits == b.control.emitted_control_bits &&
        same_double(a.control.control_overhead_bps,
                    b.control.control_overhead_bps) &&
        same_double(a.mean_delay_s, b.mean_delay_s) &&
        same_double(a.p95_delay_s, b.p95_delay_s) &&
        same_double(a.p99_delay_s, b.p99_delay_s) &&
        same_double(a.max_delay_s, b.max_delay_s) &&
        same_double(a.mean_queue_s, b.mean_queue_s) &&
        same_double(a.mean_propagation_s, b.mean_propagation_s) &&
        same_double(a.max_utilization, b.max_utilization) &&
        same_double(a.mean_utilization, b.mean_utilization) &&
        same_double(a.load_balance_jain, b.load_balance_jain) &&
        same_double(a.mean_hops, b.mean_hops) &&
        same_double(a.goodput_bps, b.goodput_bps) &&
        same_double(a.reordering_rate, b.reordering_rate) &&
        same_double(a.steady_delivery_rate, b.steady_delivery_rate) &&
        same_double(a.filtered_delay_s, b.filtered_delay_s) &&
        same_double(a.cvar_delay_s, b.cvar_delay_s) &&
        same_double(a.mean_proc_wait_s, b.mean_proc_wait_s);
    require(equal, (std::string(label) + " summary diverged between seeds")
                       .c_str());
}

void test_training_reuse_parity_and_determinism() {
    struct Case {
        const char* label;
        ObservationKind observation;
        AgentScope scope;
        PolicyMode policy;
        RoutingKind routing;
        Time proc_delay_s;
    };
    const std::array<Case, 7> cases{{
        {"ddqn_gat_l2_shared_proc0", ObservationKind::gat,
         AgentScope::shared, PolicyMode::q_greedy, RoutingKind::learned, 0.0},
        {"ddqn_gat_l2_shared_proc_pos", ObservationKind::gat,
         AgentScope::shared, PolicyMode::q_greedy, RoutingKind::learned,
         0.0005},
        {"ddqn_gat_l2_per_sat_proc0", ObservationKind::gat,
         AgentScope::per_satellite, PolicyMode::q_greedy,
         RoutingKind::learned, 0.0},
        {"ddqn_gat_l2_per_sat_proc_pos", ObservationKind::gat,
         AgentScope::per_satellite, PolicyMode::q_greedy,
         RoutingKind::learned, 0.0005},
        {"primal_cvar_flat_edge_slots", ObservationKind::flat_edge_slots,
         AgentScope::shared, PolicyMode::stochastic_logits,
         RoutingKind::primal_cvar, 0.0},
        {"ddqn_mlp", ObservationKind::flat_mean, AgentScope::shared,
         PolicyMode::q_greedy, RoutingKind::learned, 0.0},
        {"edge_tree", ObservationKind::edge_tree, AgentScope::shared,
         PolicyMode::q_greedy, RoutingKind::learned, 0.0},
    }};
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {20.0, 20.0}};
    const std::vector<PacketArrival> trace = make_training_trace();
    for (const Case& item : cases) {
        SimConfig config = make_training_config(0.22);
        config.seed = 41;
        config.proc_delay_s = item.proc_delay_s;
        const LearningConfig learning =
            make_training_learning(item.observation, item.scope, item.policy);
        const CapturedRun first = run_training(
            config, cells, trace, {}, item.routing, learning);
        const CapturedRun second = run_training(
            config, cells, trace, {}, item.routing, learning);
        require_same_run(first, second, item.label);
    }
}

struct OrderedTransition {
    SatId agent{};
    std::vector<float> state;
    std::vector<float> next_state;
    std::uint8_t action{};
    std::uint8_t done{};
};

void test_per_satellite_non_aliasing() {
    SimConfig config = make_training_config(0.20);
    config.seed = 17;
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {20.0, 20.0}};
    const std::vector<PacketArrival> trace{
        PacketArrival{0.005, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    LearningConfig learning =
        make_training_learning(ObservationKind::gat,
                               AgentScope::per_satellite,
                               PolicyMode::q_greedy);
    learning.batch_size = 1;
    learning.train_every = 1;
    learning.replay_capacity_per_agent = 1;
    learning.epsilon_start = 0.0F;
    learning.epsilon_end = 0.0F;
    Kernel kernel(config, cells, trace, {}, RoutingKind::learned, learning);
    const std::size_t stride = weights_per_agent(learning.model);
    kernel.sync_weights(
        std::vector<float>(stride * config.orbit.satellites, 0.01F));

    std::vector<OrderedTransition> transitions;
    while (!kernel.done()) {
        const std::span<const SatId> ready = kernel.run_until_train_ready();
        for (const SatId agent : ready) {
            const ReplayBatch batch = kernel.sample_replay(agent, 1);
            require(batch.count == 1, "ordered replay sample count mismatch");
            OrderedTransition row;
            row.agent = agent;
            row.state.assign(batch.states.begin(), batch.states.end());
            row.next_state.assign(batch.next_states.begin(),
                                  batch.next_states.end());
            row.action = batch.actions[0];
            row.done = batch.dones[0];
            transitions.push_back(std::move(row));
        }
    }
    const RunSummary summary = kernel.finalize();
    require(summary.transitions == transitions.size() &&
                summary.training_batches == transitions.size(),
            "ordered per-satellite replay missed a settled transition");
    require(transitions.size() >= 2,
            "per-satellite non-aliasing fixture produced too few transitions");
    bool changed_agent = false;
    std::size_t compared = 0;
    for (std::size_t i = 0; i + 1U < transitions.size(); ++i) {
        if (transitions[i].done != 0) {
            continue;
        }
        require(transitions[i].next_state.size() ==
                    transitions[i + 1U].state.size(),
                "per-satellite next_state width mismatch");
        require(std::memcmp(transitions[i].next_state.data(),
                            transitions[i + 1U].state.data(),
                            transitions[i].next_state.size() * sizeof(float)) ==
                    0,
                "per-satellite next_state differed from the following state");
        changed_agent = changed_agent ||
            transitions[i].agent.value != transitions[i + 1U].agent.value;
        ++compared;
    }
    require(compared > 0 && changed_agent,
            "per-satellite non-aliasing check saw no previous/current agent change");
}

std::uint32_t expected_visible_cells(
    const SimConfig& config, const std::vector<GroundPoint>& cells,
    SatId sat, Time at, const std::vector<OutageEvent>& outages) {
    const Geometry geometry(config.orbit);
    double node_scale = 1.0;
    for (const OutageEvent& outage : outages) {
        if (outage.kind == OutageKind::node &&
            outage.target_id == sat.value && at >= outage.t_start &&
            at < outage.t_end) {
            node_scale *= outage.rate_scale;
        }
    }
    std::uint32_t count = 0;
    if (node_scale > 0.0) {
        for (std::uint32_t cell = 0; cell < cells.size(); ++cell) {
            double gsl_scale = 1.0;
            for (const OutageEvent& outage : outages) {
                if (outage.kind == OutageKind::gsl &&
                    outage.target_id == cell && at >= outage.t_start &&
                    at < outage.t_end) {
                    gsl_scale *= outage.rate_scale;
                }
            }
            if (gsl_scale <= 0.0) {
                continue;
            }
            const GroundLook look =
                geometry.ground_look(sat, cells[cell], at);
            if (look.visible &&
                config.links[2].constant_bps * node_scale * gsl_scale > 0.0) {
                ++count;
            }
        }
    }
    return count;
}

SatId initial_access_satellite(const SimConfig& config,
                               const GroundPoint& site) {
    const Geometry geometry(config.orbit);
    SatId best{};
    double best_elevation = -infinity;
    for (std::uint32_t sat = 0; sat < config.orbit.satellites; ++sat) {
        const GroundLook look = geometry.ground_look(SatId{sat}, site, 0.0);
        if (look.visible && look.elevation_deg > best_elevation) {
            best_elevation = look.elevation_deg;
            best = SatId{sat};
        }
    }
    require(best_elevation > -infinity,
            "visibility fixture has no initial access satellite");
    return best;
}

SimConfig make_visibility_config(Time duration, Time proc_delay_s) {
    SimConfig config = make_training_config(duration);
    config.proc_delay_s = proc_delay_s;
    config.max_hops = 8;
    config.packet_pool_capacity = 64;
    return config;
}

struct VisibilityOutcome {
    bool has_state{};
    std::uint32_t visible_cells{};
    Time first_decision_s{};
    RunSummary summary{};
};

VisibilityOutcome run_visibility(
    const SimConfig& config, const std::vector<GroundPoint>& cells,
    const std::vector<PacketArrival>& trace,
    const std::vector<OutageEvent>& outages, const LearningConfig& learning) {
    Kernel kernel(config, cells, trace, outages, RoutingKind::learned,
                  learning);
    kernel.sync_weights(constant_output_weights(
        learning.model, 1U, QValues{10.0F, 1.0F, 1.0F, 1.0F, 1.0F}));
    VisibilityOutcome outcome;
    while (!kernel.done()) {
        const std::span<const SatId> ready = kernel.run_until_train_ready();
        for (const SatId agent : ready) {
            const ReplayBatch batch = kernel.sample_replay(agent, 1);
            if (!outcome.has_state && batch.count > 0) {
                const float ratio = batch.states[5];
                require(std::isfinite(ratio),
                        "visible-cell ratio observation is non-finite");
                const double raw =
                    static_cast<double>(ratio) *
                    static_cast<double>(cells.size());
                const auto decoded =
                    static_cast<std::uint32_t>(std::lround(raw));
                require(std::abs(raw - static_cast<double>(decoded)) < 1e-5,
                        "visible-cell ratio does not decode to an exact count");
                outcome.visible_cells = decoded;
                outcome.first_decision_s = batch.cumulative_decision_time_s[0];
                outcome.has_state = true;
            }
        }
    }
    outcome.summary = kernel.finalize();
    return outcome;
}

void test_visible_cells_exact_boundaries() {
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {1.0, 0.0}};
    const std::vector<PacketArrival> trace{
        PacketArrival{0.0, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    const Time proc_delay_s = 0.5;
    const Time eps = 1e-3;
    const SimConfig geometry_config = make_visibility_config(1.0, proc_delay_s);
    const SatId sat =
        initial_access_satellite(geometry_config, cells[0]);
    const Geometry geometry(geometry_config.orbit);
    const Time service_s =
        static_cast<Time>(trace[0].bits) / geometry_config.links[1].constant_bps;
    const Time arrival_s =
        service_s + geometry.ground_look(sat, cells[0], service_s).range_km /
                        light_km_per_s;
    const Time decision_s = arrival_s + proc_delay_s;
    // When GSL is down the first decision sends over ISL. Let the next
    // processor complete so that first state actually enters replay.
    const Time baseline_duration = decision_s + proc_delay_s + 0.15;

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
    learning.epsilon_start = 0.0F;
    learning.epsilon_end = 0.0F;

    const SimConfig baseline_config =
        make_visibility_config(baseline_duration, proc_delay_s);
    const std::uint32_t baseline_expected =
        expected_visible_cells(baseline_config, cells, sat, decision_s, {});
    require(baseline_expected > 0,
            "visibility fixture has no visible cells at the decision time");
    const VisibilityOutcome baseline = run_visibility(
        baseline_config, cells, trace, {}, learning);
    require(baseline.has_state && baseline.visible_cells == baseline_expected,
            "baseline visible-cell count does not match exact geometry");

    const auto check_gsl = [&](Time start, Time end, bool expect_change) {
        const std::vector<OutageEvent> outages{
            OutageEvent{OutageKind::gsl, 1U, start, end, 0.0}};
        const VisibilityOutcome outcome =
            run_visibility(baseline_config, cells, trace, outages, learning);
        const std::uint32_t expected = expected_visible_cells(
            baseline_config, cells, sat, decision_s, outages);
        require(expect_change ? expected != baseline_expected
                              : expected == baseline_expected,
                "GSL boundary fixture expectation mismatch");
        require(outcome.has_state && outcome.visible_cells == expected,
                "GSL outage boundary visible-cell count mismatch");
        require(std::abs(outcome.first_decision_s - decision_s) < 1e-12,
                "GSL check must observe the original decision instant");
    };
    // t_start - eps: decision precedes the outage start.
    check_gsl(decision_s + eps, decision_s + 1.0, false);
    // t_start: half-open interval includes the exact start.
    check_gsl(decision_s, decision_s + 1.0, true);
    // t_end: half-open interval excludes the exact end.
    check_gsl(decision_s - 0.1, decision_s, false);
    // Just before t_end: the outage is still active at the decision instant.
    check_gsl(decision_s - 0.1, decision_s + eps, true);

    const auto check_node_visible = [&](Time start, Time end) {
        const std::vector<OutageEvent> outages{
            OutageEvent{OutageKind::node, sat.value, start, end, 0.0}};
        const VisibilityOutcome outcome =
            run_visibility(baseline_config, cells, trace, outages, learning);
        const std::uint32_t expected = expected_visible_cells(
            baseline_config, cells, sat, decision_s, outages);
        require(expected == baseline_expected,
                "node boundary fixture expectation mismatch");
        require(outcome.has_state && outcome.visible_cells == expected,
                "node outage boundary visible-cell count mismatch");
    };
    // t_start - eps: decision precedes the node outage start.
    check_node_visible(decision_s + eps, decision_s + 1.0);
    // t_end: half-open interval excludes the exact end (node recovered).
    check_node_visible(decision_s - 0.1, decision_s);

    // At and just inside a hard node outage the satellite has no legal
    // action, so no observation/decision is started at the decision instant.
    const auto check_node_blocks_decision = [&](Time start, Time end,
                                                Time duration) {
        const std::vector<OutageEvent> outages{
            OutageEvent{OutageKind::node, sat.value, start, end, 0.0}};
        const VisibilityOutcome outcome = run_visibility(
            make_visibility_config(duration, proc_delay_s), cells, trace,
            outages, learning);
        require(!outcome.has_state && outcome.summary.decisions == 0 &&
                    outcome.summary.transitions == 0,
                "node outage start did not include the decision instant");
    };
    check_node_blocks_decision(decision_s, decision_s + 1.0,
                               baseline_duration);
    check_node_blocks_decision(decision_s - 0.1, decision_s + eps,
                               decision_s + 0.5 * eps);

    // Directly read the actual visible-cell count from one Kernel across
    // sequential timestamps on the same satellite, covering both node and GSL
    // outage boundaries and cache reuse between timestamps.
    const Time node_start = decision_s - 0.05;
    const Time node_end = decision_s - 0.02;
    const Time gsl_start = decision_s + 0.02;
    const Time gsl_end = decision_s + 0.05;
    const std::vector<OutageEvent> combined_outages{
        OutageEvent{OutageKind::node, sat.value, node_start, node_end, 0.0},
        OutageEvent{OutageKind::gsl, 1U, gsl_start, gsl_end, 0.0}};
    Kernel direct_kernel(baseline_config, cells, trace, combined_outages,
                         RoutingKind::learned, learning);
    struct BoundaryProbe {
        Time at;
        std::uint32_t expected;
    };
    const std::array<BoundaryProbe, 9> probes{{
        {node_start - eps, baseline_expected},
        {node_start, 0U},
        {node_start, 0U},
        {node_end, baseline_expected},
        {gsl_start - eps, baseline_expected},
        {gsl_start, baseline_expected - 1U},
        {gsl_end, baseline_expected},
        {node_start, 0U},
        {gsl_end - eps, baseline_expected - 1U},
    }};
    for (const BoundaryProbe& probe : probes) {
        const std::uint32_t expected = expected_visible_cells(
            baseline_config, cells, sat, probe.at, combined_outages);
        require(expected == probe.expected,
                "direct visibility fixture expectation mismatch");
        require(direct_kernel.visible_cells(sat, probe.at) == expected,
                "direct visible-cell count mismatch across outage boundary");
    }
}

}  // namespace

int main() {
    try {
        test_training_reuse_parity_and_determinism();
        test_per_satellite_non_aliasing();
        test_visible_cells_exact_boundaries();
        std::cout << "kernel_obs_reuse_parity=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "kernel_obs_reuse_parity=fail: " << error.what() << '\n';
        return 1;
    }
}
