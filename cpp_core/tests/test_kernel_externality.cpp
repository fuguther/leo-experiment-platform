#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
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

struct Captured {
    std::size_t count{};
    std::vector<float> rewards, dt_s, decision_time_s;
    std::vector<std::uint8_t> dones;
    std::vector<float> dispatch_cost;
};

Captured run_downlink(const std::vector<PacketArrival>& trace,
                      double price, double horizon_s = 0.050, bool dispatch = false) {
    SimConfig config;
    config.orbit.satellites = 1;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.control.enabled = false;
    config.duration_s = 0.8;
    config.packet_pool_capacity = 16;
    config.max_pending_events = 10'000;
    config.links[0].constant_bps = 100'000'000;
    config.links[1].constant_bps = 100'000'000;
    config.links[2].constant_bps = 100'000;
    config.links[0].buffer_bits = 240'000;
    config.links[1].buffer_bits = 240'000;
    config.links[2].buffer_bits = 240'000;
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::vector<Vec3> positions{spherical(0.0, 0.0)};
    LearningConfig learning;
    learning.mode = LearningMode::train;
    learning.model.observation = ObservationKind::flat_mean;
    learning.model.scope = AgentScope::shared;
    learning.model.hidden1 = 4;
    learning.model.hidden2 = 4;
    learning.reward.kind = RewardKind::delivery_prob;
    learning.batch_size = static_cast<std::size_t>(trace.size());
    learning.train_every = 1;
    learning.replay_capacity_per_agent = 32;
    learning.epsilon_start = learning.epsilon_end = 0.0F;
    learning.epsilon_decay_s = 1.0;
    learning.externality_price_per_s = price;
    if (dispatch) learning.externality_mode = "dispatch_utility";
    learning.externality_horizon_s = horizon_s;
    Kernel kernel(config, cells, trace, {}, RoutingKind::learned, learning,
                  nullptr, nullptr,
                  static_ephemeris(config.duration_s, positions),
                  Topology(empty_topology(1)));
    kernel.sync_weights(constant_output_weights(learning.model, {}));
    Captured captured;
    bool sampled = false;
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            break;
        }
        for (const SatId agent : ready) {
            const ReplayBatch batch = kernel.sample_replay(agent, captured.count == 0
                ? learning.batch_size : learning.batch_size);
            if (!sampled) {
                sampled = true;
                captured.count = batch.count;
                captured.dispatch_cost.assign(batch.dispatch_externality_cost.begin(),
                                              batch.dispatch_externality_cost.end());
                require(std::all_of(batch.terminal_delivered.begin(), batch.terminal_delivered.end(),
                                    [](auto flag) { return flag == 1; }),
                        "priced delivery lost its physical outcome");
                captured.rewards.assign(batch.rewards.begin(), batch.rewards.end());
                captured.dt_s.assign(batch.dt_s.begin(), batch.dt_s.end());
                captured.decision_time_s.assign(batch.decision_time_s.begin(),
                                                batch.decision_time_s.end());
                captured.dones.assign(batch.dones.begin(), batch.dones.end());
            }
        }
    }
    const RunSummary summary = kernel.finalize();
    require(summary.transitions == trace.size(),
            "downlink trace did not settle one transition per packet");
    require(summary.replay_terminal_delivered == trace.size(),
            "downlink trace did not deliver every packet");
    require(sampled && captured.count == trace.size(),
            "downlink replay sample missing");
    return captured;
}

std::size_t latest_row(const Captured& captured) {
    std::size_t best = 0;
    for (std::size_t row = 1; row < captured.count; ++row) {
        if (captured.decision_time_s[row] >
            captured.decision_time_s[best]) {
            best = row;
        }
    }
    return best;
}

double expected_externality(double bits, double backlog_bits,
                            double rate_bps, double horizon_s) {
    if (!(rate_bps > 0.0) || !(backlog_bits > 0.0)) {
        return 0.0;
    }
    return (bits / rate_bps) *
           (backlog_bits / (backlog_bits + rate_bps * horizon_s));
}

void test_empty_queue_zero_and_lambda_zero_bit_identical() {
    const std::vector<PacketArrival> trace{
        PacketArrival{0.003, CellId{0}, CellId{0}, 12'000, FlowId{0}}};
    const Captured legacy = run_downlink(trace, 0.0, 0.050);
    const Captured neutral = run_downlink(trace, 0.0, 0.125);
    require(legacy.count == 1 && legacy.dones[0] == 1,
            "empty-queue probe row missing");
    require(legacy.rewards == neutral.rewards &&
                legacy.dt_s == neutral.dt_s &&
                legacy.decision_time_s == neutral.decision_time_s,
            "lambda=0 was not bit-identical across unused horizon values");
    require(std::memcmp(&legacy.rewards[0], &neutral.rewards[0],
                        sizeof(float)) == 0,
            "lambda=0 replay reward bits changed");
    const Captured priced = run_downlink(trace, 1.0);
    require(priced.rewards[0] == 1.0F,
            "empty-queue externality was not zero");
    require(priced.rewards == legacy.rewards,
            "empty-queue priced reward diverged from legacy");
}

void test_monotone_backlog_and_packet_bits() {
    const double rate = 100'000.0;
    const double tau = 0.050;
    const PacketArrival probe{0.003, CellId{0}, CellId{0}, 12'000, FlowId{9}};
    const std::vector<PacketArrival> one_waiting{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.001, CellId{0}, CellId{0}, 12'000, FlowId{1}}, probe};
    const std::vector<PacketArrival> two_waiting{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.0005, CellId{0}, CellId{0}, 12'000, FlowId{1}},
        PacketArrival{0.001, CellId{0}, CellId{0}, 12'000, FlowId{2}}, probe};
    const Captured backlog1 = run_downlink(one_waiting, 1.0);
    const Captured backlog2 = run_downlink(two_waiting, 1.0);
    const std::size_t row1 = latest_row(backlog1);
    const std::size_t row2 = latest_row(backlog2);
    require(backlog1.rewards[row1] < 1.0F,
            "queued downlink did not produce an externality penalty");
    require(backlog2.rewards[row2] < backlog1.rewards[row1],
            "externality did not increase monotonically with backlog");
    const double m1 = expected_externality(12'000.0, 12'000.0, rate, tau);
    const double m2 = expected_externality(12'000.0, 24'000.0, rate, tau);
    const auto dispatched = run_downlink(one_waiting, 2.0, tau, true);
    const auto row = latest_row(dispatched);
    require(dispatched.rewards[row] == 1.0F && backlog1.dispatch_cost[row1] == 0 &&
            std::abs(dispatched.dispatch_cost[row] - 2 * m1 / 0.010) < 2e-5,
            "dispatch penalty was discounted, mis-scaled or included in reward");
    const double r1 = 1.0 - m1;
    const double r2 = 1.0 - m2;
    require(std::abs(static_cast<double>(backlog1.rewards[row1]) - r1) <
                2e-5,
            "backlog=1 reward difference was not exactly -lambda*M_e");
    require(std::abs(static_cast<double>(backlog2.rewards[row2]) - r2) <
                2e-5,
            "backlog=2 reward difference was not exactly -lambda*M_e");
    const std::vector<PacketArrival> larger_bits{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.001, CellId{0}, CellId{0}, 12'000, FlowId{1}},
        PacketArrival{0.003, CellId{0}, CellId{0}, 24'000, FlowId{9}}};
    const Captured bigger = run_downlink(larger_bits, 1.0);
    const std::size_t big_row = latest_row(bigger);
    const double big_m = expected_externality(24'000.0, 12'000.0, rate, tau);
    require(bigger.rewards[big_row] < backlog1.rewards[row1],
            "externality did not increase with packet bits / service rate");
    require(std::abs(static_cast<double>(bigger.rewards[big_row]) -
                     (1.0 - big_m)) < 2e-5,
            "b_i/C_e reward difference was not exactly -lambda*M_e");
    const Captured zero = run_downlink(two_waiting, 0.0);
    const double legacy_reward = static_cast<double>(zero.rewards[row2]);
    require(std::abs((static_cast<double>(backlog2.rewards[row2]) -
                      legacy_reward) + m2) < 2e-5,
            "reward difference from legacy was not -lambda*M_e");
}

void test_remote_queue_isolation() {
    SimConfig config;
    config.orbit.satellites = 2;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 20.0;
    config.orbit.max_isl_intra_km = 20'000;
    config.orbit.max_isl_inter_km = 20'000;
    config.control.enabled = false;
    config.duration_s = 0.5;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    config.max_hops = 4;
    config.links[0].constant_bps = 100'000;
    config.links[1].constant_bps = 100'000'000;
    config.links[2].constant_bps = 100'000'000;
    for (auto& link : config.links) {
        link.buffer_bits = 240'000;
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 20.0}};
    const std::vector<Vec3> positions{spherical(0.0, 0.0), spherical(0.0, 20.0)};
    std::vector<Neighbors> graph(2);
    graph[0][index(Direction::east)] = SatId{1};
    graph[1][index(Direction::west)] = SatId{0};
    LearningConfig learning;
    learning.mode = LearningMode::train;
    learning.model.observation = ObservationKind::flat_mean;
    learning.model.scope = AgentScope::shared;
    learning.model.hidden1 = 4;
    learning.model.hidden2 = 4;
    learning.reward.kind = RewardKind::delivery_prob;
    learning.batch_size = 1;
    learning.train_every = 1;
    learning.replay_capacity_per_agent = 16;
    learning.epsilon_start = learning.epsilon_end = 0.0F;
    learning.epsilon_decay_s = 1.0;
    learning.externality_price_per_s = 1.0;
    const auto run = [&](const std::vector<PacketArrival>& trace) {
        Kernel kernel(config, cells, trace, {}, RoutingKind::learned, learning,
                      nullptr, nullptr,
                      static_ephemeris(config.duration_s, positions),
                      Topology(graph));
        kernel.sync_weights(constant_output_weights(learning.model, {}));
        float probe_reward = -1.0F;
        float probe_time = -1.0F;
        while (!kernel.done()) {
            const auto ready = kernel.run_until_train_ready();
            if (ready.empty()) {
                break;
            }
            for (const SatId agent : ready) {
                const ReplayBatch batch = kernel.sample_replay(agent, 1);
                for (std::size_t row = 0; row < batch.count; ++row) {
                    if (batch.dones[row] && batch.decision_time_s[row] >
                                                probe_time) {
                        probe_time = batch.decision_time_s[row];
                        probe_reward = batch.rewards[row];
                    }
                }
            }
        }
        (void)kernel.finalize();
        return probe_reward;
    };
    const std::vector<PacketArrival> probe_only{
        PacketArrival{0.003, CellId{0}, CellId{0}, 12'000, FlowId{9}}};
    const std::vector<PacketArrival> remote_first{
        PacketArrival{0.0, CellId{0}, CellId{1}, 12'000, FlowId{1}},
        PacketArrival{0.003, CellId{0}, CellId{0}, 12'000, FlowId{9}}};
    const float isolated = run(probe_only);
    const float with_remote = run(remote_first);
    require(isolated == 1.0F, "isolated downlink probe was penalized");
    require(with_remote == isolated,
            "unrelated remote queue changed local M_e");
}

} // namespace

int main() {
    try {
        test_empty_queue_zero_and_lambda_zero_bit_identical();
        test_monotone_backlog_and_packet_bits();
        test_remote_queue_isolation();
        std::cout << "kernel_externality=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "kernel_externality=fail: " << error.what() << '\n';
        return 1;
    }
}
