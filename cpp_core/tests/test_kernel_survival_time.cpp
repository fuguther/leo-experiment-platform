#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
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

std::vector<Neighbors> line_topology() {
    std::vector<Neighbors> graph(4);
    graph[0][index(Direction::east)] = SatId{1};
    graph[1][index(Direction::west)] = SatId{0};
    graph[1][index(Direction::east)] = SatId{2};
    graph[2][index(Direction::west)] = SatId{1};
    return graph;
}

struct Fixture {
    SimConfig config;
    std::vector<GroundPoint> cells;
    std::vector<PacketArrival> trace;
    LearningConfig learning;
    std::vector<Vec3> positions;

    Fixture(std::vector<PacketArrival> trace_in, std::uint32_t max_hops,
            std::uint32_t batch_size, std::size_t stride)
        : cells{GroundPoint{0, 0}, GroundPoint{0, 20}, GroundPoint{0, 40},
                GroundPoint{0, 60}},
          trace(std::move(trace_in)),
          positions{spherical(0, 0), spherical(0, 20), spherical(0, 40),
                    spherical(0, 60)} {
        config.orbit.satellites = 4;
        config.orbit.planes = 1;
        config.orbit.min_elevation_deg = 20;
        config.orbit.max_isl_intra_km = 20'000;
        config.orbit.max_isl_inter_km = 20'000;
        config.control.enabled = false;
        config.duration_s = 0.4;
        config.max_hops = max_hops;
        config.packet_pool_capacity = 16;
        config.max_pending_events = 10'000;
        for (auto& link : config.links) {
            link.constant_bps = 100'000'000;
            link.buffer_bits = 240'000;
        }
        learning.mode = LearningMode::train;
        learning.model.observation = ObservationKind::flat_mean;
        learning.model.scope = AgentScope::shared;
        learning.model.hidden1 = 4;
        learning.model.hidden2 = 4;
        learning.reward.kind = RewardKind::delivery_prob;
        learning.batch_size = batch_size;
        learning.train_every = 1;
        learning.replay_capacity_per_agent = 32;
        learning.replay_insert_stride = stride;
        learning.epsilon_start = 0.0F;
        learning.epsilon_end = 0.0F;
        learning.epsilon_decay_s = 1.0;
    }

    Kernel make_kernel(std::span<const OutageEvent> outages = {}) {
        Kernel kernel(config, cells, trace, outages, RoutingKind::learned, learning,
                      nullptr, nullptr,
                      static_ephemeris(config.duration_s, positions),
                      Topology(line_topology()));
        kernel.sync_weights(std::vector<float>(
            weights_per_agent(learning.model), 0.0F));
        return kernel;
    }
};

void test_physical_dt_and_delivery_rewards() {
    const std::array<FlowId, 1> probe_flows{FlowId{7}};
    Fixture fixture({PacketArrival{0.0, CellId{0}, CellId{2}, 800, FlowId{7}}},
                    2, 2, 1);
    Kernel kernel = fixture.make_kernel();
    kernel.set_probe_flows(probe_flows);
    require(!kernel.run_until_train_ready().empty(),
            "delivered line path produced no replay trigger");
    const ReplayBatch batch = kernel.sample_replay(SatId{0}, 2);
    require(batch.count == 2, "expected nonterminal and terminal rows");
    require(batch.dt_s.size() == 2 && batch.decision_time_s.size() == 2,
            "missing dt_s/decision_time_s in kernel replay");
    bool saw_nonterminal = false;
    bool saw_terminal = false;
    float nonterminal_time = 0.0F;
    float nonterminal_dt = 0.0F;
    float terminal_time = 0.0F;
    float terminal_dt = 0.0F;
    for (std::size_t row = 0; row < batch.count; ++row) {
        require(std::isfinite(batch.dt_s[row]) && batch.dt_s[row] >= 0.0F,
                "invalid kernel dt_s");
        require(std::isfinite(batch.decision_time_s[row]),
                "invalid kernel decision_time_s");
        if (batch.dones[row] == 0) {
            saw_nonterminal = true;
            require(batch.rewards[row] == 0.0F,
                    "nonterminal delivery_prob reward must be zero");
            nonterminal_time = batch.decision_time_s[row];
            nonterminal_dt = batch.dt_s[row];
        } else {
            saw_terminal = true;
            require(batch.rewards[row] == 1.0F,
                    "delivered terminal reward must be one");
            terminal_time = batch.decision_time_s[row];
            terminal_dt = batch.dt_s[row];
        }
    }
    require(saw_nonterminal && saw_terminal,
            "line path did not settle both transitions");
    require(std::abs(nonterminal_time + nonterminal_dt - terminal_time) <
                2e-5F,
            "dt_s did not equal next decision minus previous decision");
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            break;
        }
        for (const SatId agent : ready) {
            (void)kernel.sample_replay(agent, 2);
        }
    }
    const RunSummary summary = kernel.finalize();
    require(summary.transitions == 2 &&
                summary.replay_terminal_delivered == 1 &&
                summary.ledger.packets[static_cast<std::size_t>(
                    Fate::delivered)] == 1,
            "delivered terminal reconciliation mismatch");
    const auto probes = kernel.probe_trace();
    require(probes.size() == 1 && probes[0].one_way_delay_s.has_value(),
            "probe delivery delay missing");
    const double delivery_time =
        probes[0].emit_time_s + *probes[0].one_way_delay_s;
    require(std::abs(static_cast<double>(terminal_time + terminal_dt) -
                     delivery_time) < 2e-4,
            "terminal dt_s did not equal delivery time minus decision time");
}

void test_serial_decision_clock(ObservationKind kind, bool hold) {
    Fixture fixture({PacketArrival{0, CellId{0}, CellId{2}, 800, FlowId{7}},
                     PacketArrival{0, CellId{0}, CellId{2}, 800, FlowId{8}}}, 2, 4, 1);
    fixture.learning.model.observation = kind;
    fixture.config.proc_delay_s = 0.005;
    fixture.config.proc_jitter_max_scale = 1.4;
    // At the intermediate node block both directions until a retry.
    std::vector<OutageEvent> outages;
    if (hold) {
        for (auto dir : {Direction::east, Direction::west}) {
            outages.push_back({OutageKind::isl, static_cast<std::uint32_t>(4 + index(dir)),
                               0.014, 0.05, 0.0});
        }
    }
    Kernel kernel = fixture.make_kernel(outages);
    kernel.set_probe_flows(std::array{FlowId{7}, FlowId{8}});
    require(!kernel.run_until_train_ready().empty(), "missing serial replay");
    const auto batch = kernel.sample_replay(SatId{0}, 4);
    kernel.run_until(fixture.config.duration_s);
    const auto summary = kernel.finalize();
    require(summary.transitions == 4 && summary.replay_terminal_delivered == 2,
            "serial line must deliver both packets");
    if (hold) {
        const auto& waits = summary.held_reason_diag.held_wait_s;
        require(*std::max_element(waits.begin(), waits.end()) > 0.01, "retry was not exercised");
    }
    const auto probes = kernel.probe_trace();
    require(probes.size() == 2, "missing packet diagnostics");
    // Serial service and the shared FIFO line preserve emission order at
    // both hops. Match the two first and two last decisions independently.
    std::array<std::vector<std::size_t>, 2> hops;
    for (std::size_t i = 0; i < 4; ++i) {
        require(batch.dones[i] == batch.terminal_delivered[i], "physical outcome mismatch");
        hops[batch.dones[i]].push_back(i);
    }
    for (auto& rows : hops) {
        require(rows.size() == 2, "wrong hop count");
        std::sort(rows.begin(), rows.end(), [&](auto a, auto b) {
            return batch.cumulative_decision_time_s[a] < batch.cumulative_decision_time_s[b];
        });
    }
    for (std::size_t i = 0; i < 2; ++i) {
        const auto first = hops[0][i], last = hops[1][i];
        const double start = batch.cumulative_decision_time_s[first];
        const double end = probes[i].emit_time_s + probes[i].one_way_delay_s.value();
        require(std::abs(start + batch.dt_s[first] - batch.cumulative_decision_time_s[last]) < 1e-8,
                "processor wait missing from interval");
        require(std::abs(start + batch.dt_s[first] + batch.dt_s[last] - end) < 1e-8,
                "per-packet intervals do not telescope to physical delivery");
    }
}

template<class Error>
void must_reject(auto operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("unsafe replay adoption or consumed-source access accepted");
}

void test_adopted_clock_and_guards() {
    Fixture fixture({PacketArrival{1.985, CellId{0}, CellId{0}, 800, FlowId{1}}}, 2, 1, 1);
    fixture.config.duration_s = 2.0;
    fixture.learning.force_direct_delivery = true;
    auto source = fixture.make_kernel();
    fixture.trace[0].emit_time_s = 0.005;
    auto dest = fixture.make_kernel();
    must_reject<std::logic_error>([&] { dest.adopt_replay_from(source); });
    source.run_until(2.0);
    must_reject<std::logic_error>([&] { dest.adopt_replay_from(source); });
    must_reject<std::invalid_argument>([&] { (void)source.sample_replay(SatId{0}, 0); });
    (void)source.sample_replay(SatId{0}, 1);
    (void)source.finalize();
    fixture.learning.replay_capacity_per_agent = 64;
    auto incompatible = fixture.make_kernel();
    must_reject<std::invalid_argument>([&] { incompatible.adopt_replay_from(source); });
    fixture.learning.replay_capacity_per_agent = 32;
    fixture.learning.externality_mode = "dispatch_utility";
    auto different_objective = fixture.make_kernel();
    must_reject<std::invalid_argument>([&] { different_objective.adopt_replay_from(source); });
    fixture.learning.externality_mode = "legacy_reward";
    auto used = fixture.make_kernel();
    used.run_until(2.0);
    must_reject<std::logic_error>([&] { used.adopt_replay_from(source); });
    dest.set_episode_metadata(1, 0, 2.0);
    dest.adopt_replay_from(source);
    must_reject<std::logic_error>([&] { incompatible.adopt_replay_from(source); });
    must_reject<std::logic_error>([&] { (void)source.sample_replay(SatId{0}, 1); });
    must_reject<std::logic_error>([&] { (void)source.run_until_train_ready(); });
    dest.run_until(2.0);
    (void)dest.sample_replay(SatId{0}, 1);
    const auto summary = dest.finalize();
    require(summary.replay_stored_rows == 2 &&
            std::abs(summary.replay_span_s - 0.02) < 1e-12, "adopted clock span incorrect");
}

void test_terminal_failure_reward_zero() {
    Fixture fixture({PacketArrival{0.0, CellId{0}, CellId{3}, 800, FlowId{2}}},
                    1, 1, 1);
    Kernel kernel = fixture.make_kernel();
    require(!kernel.run_until_train_ready().empty(),
            "hop-limit failure produced no replay trigger");
    const ReplayBatch batch = kernel.sample_replay(SatId{0}, 1);
    require(batch.count == 1 && batch.dones[0] == 1,
            "hop-limit transition was not terminal");
    require(batch.rewards[0] == 0.0F,
            "failed terminal reward must be zero");
    require(batch.dt_s[0] >= 0.0F && std::isfinite(batch.dt_s[0]),
            "hop-limit dt_s invalid");
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            break;
        }
        for (const SatId agent : ready) {
            (void)kernel.sample_replay(agent, 1);
        }
    }
    const RunSummary summary = kernel.finalize();
    require(summary.transitions == 1 &&
                summary.replay_terminal_hop_limit == 1 &&
                summary.replay_terminal_delivered == 0 &&
                summary.ledger.packets[static_cast<std::size_t>(
                    Fate::hop_limit)] == 1,
            "hop-limit terminal reconciliation mismatch");
}

void test_stride_five_terminal_reconciliation() {
    Fixture fixture({PacketArrival{0.0, CellId{0}, CellId{2}, 800, FlowId{1}},
                     PacketArrival{0.001, CellId{0}, CellId{3}, 800, FlowId{2}},
                     PacketArrival{0.002, CellId{0}, CellId{2}, 800, FlowId{3}},
                     PacketArrival{0.003, CellId{0}, CellId{3}, 800, FlowId{4}},
                     PacketArrival{0.004, CellId{0}, CellId{2}, 800, FlowId{5}}},
                    2, 2, 5);
    Kernel kernel = fixture.make_kernel();
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            break;
        }
        for (const SatId agent : ready) {
            const ReplayBatch batch = kernel.sample_replay(agent, 2);
            require(batch.count == 2, "stride replay batch size mismatch");
            for (std::size_t row = 0; row < batch.count; ++row) {
                require(std::isfinite(batch.dt_s[row]) &&
                            batch.dt_s[row] >= 0.0F &&
                            std::isfinite(batch.decision_time_s[row]),
                        "stride replay timing metadata invalid");
                require(batch.dones[row] == 0 || batch.rewards[row] == 0.0F ||
                            batch.rewards[row] == 1.0F,
                        "stride terminal outcome invalid");
            }
        }
    }
    const RunSummary summary = kernel.finalize();
    const std::size_t delivered = static_cast<std::size_t>(Fate::delivered);
    const std::size_t hop_limit = static_cast<std::size_t>(Fate::hop_limit);
    require(summary.transitions == 10 &&
                summary.replay_insertions == summary.transitions,
            "physical/replay settled transition counters diverged");
    require(summary.replay_stored_rows < summary.transitions,
            "stride=5 failed to skip any nonterminal row");
    require(summary.ledger.packets[delivered] == 3 &&
                summary.replay_terminal_delivered ==
                    summary.ledger.packets[delivered],
            "DelPhys != DelRepl under stride=5");
    require(summary.ledger.packets[hop_limit] == 2 &&
                summary.replay_terminal_hop_limit ==
                    summary.ledger.packets[hop_limit],
            "HopPhys != HopRepl under stride=5");
    require(summary.replay_terminal_isl_drop == 0 &&
                summary.replay_terminal_other == 0 &&
                summary.replay_span_s >= 0.0,
            "stride terminal accounting or span invalid");
}

} // namespace

int main() {
    try {
        test_physical_dt_and_delivery_rewards();
        for (auto kind : {ObservationKind::flat_mean, ObservationKind::edge_tree, ObservationKind::gat}) {
            test_serial_decision_clock(kind, false);
            test_serial_decision_clock(kind, true);
        }
        test_adopted_clock_and_guards();
        test_terminal_failure_reward_zero();
        test_stride_five_terminal_reconciliation();
        std::cout << "kernel_survival_time=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "kernel_survival_time=fail: " << error.what() << '\n';
        return 1;
    }
}
