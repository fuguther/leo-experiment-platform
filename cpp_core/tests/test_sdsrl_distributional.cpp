#include "leo_core/kernel.hpp"
#include "leo_core/replay_buffer.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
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

template<class Function>
void expect_throw(Function&& function, const char* message) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, message);
}

bool close(double a, double b, double tolerance = 1e-6) {
    return std::abs(a - b) <= tolerance;
}

SdsrlUtilityConfig utility_config() {
    SdsrlUtilityConfig config;
    config.utility_kind = "deadline_hinge";
    config.survival_kappa_per_s = 1.0 / 0.15;
    config.deadline_s = 0.120;
    config.tail_tau_s = 0.150;
    config.tail_lambda = 1.0;
    config.cvar_alpha = 0.01;
    config.overtaking_weight = 0.0;
    return config;
}

SdsrlPmf interpolated_pmf(
    std::initializer_list<std::pair<double, double>> points,
    double failure_mass = 0.0) {
    SdsrlPmf pmf{};
    for (const auto& [mass, time] : points) {
        if (time <= sdsrl_bin_centers_s.front()) {
            pmf[0] += mass;
        } else if (time >= sdsrl_bin_centers_s.back()) {
            pmf[sdsrl_latency_bins - 1] += mass;
        } else {
            std::size_t j = 0;
            while (j + 2 < sdsrl_latency_bins &&
                   sdsrl_bin_centers_s[j + 1] < time) {
                ++j;
            }
            const double lower = sdsrl_bin_centers_s[j];
            const double upper = sdsrl_bin_centers_s[j + 1];
            const double weight = (time - lower) / (upper - lower);
            pmf[j] += mass * (1.0 - weight);
            pmf[j + 1] += mass * weight;
        }
    }
    pmf[sdsrl_latency_bins] = failure_mass;
    return pmf;
}

void test_softmax_and_utility() {
    std::array<float, 17> logits{};
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(static_cast<int>(i) - 8) * 0.35F;
    }
    const SdsrlPmf pmf = sdsrl_softmax(logits);
    double sum = 0.0;
    double delivered = 0.0;
    for (std::size_t i = 0; i < sdsrl_atoms; ++i) {
        require(std::isfinite(pmf[i]) && pmf[i] >= 0.0 &&
                    pmf[i] <= 1.0,
                "softmax atom outside [0,1]");
        sum += pmf[i];
        if (i < sdsrl_latency_bins) delivered += pmf[i];
    }
    require(close(sum, 1.0, 1e-12), "softmax PMF does not sum to one");
    require(close(delivered + pmf[sdsrl_latency_bins], 1.0, 1e-12),
            "defective delivery mass and failure atom disagree");
    double cdf = 0.0;
    double previous = 0.0;
    for (std::size_t i = 0; i < sdsrl_latency_bins; ++i) {
        cdf += pmf[i];
        require(cdf >= previous && cdf <= 1.0 + 1e-12,
                "defective CDF is not monotone or bounded");
        previous = cdf;
    }
    const std::array<float, 17> extreme{
        1000.0F, -1000.0F, -1000.0F, -1000.0F, -1000.0F, -1000.0F,
        -1000.0F, -1000.0F, -1000.0F, -1000.0F, -1000.0F, -1000.0F,
        -1000.0F, -1000.0F, -1000.0F, -1000.0F, -1000.0F};
    const SdsrlPmf extreme_pmf = sdsrl_softmax(extreme);
    require(close(extreme_pmf[0], 1.0, 1e-12) &&
                extreme_pmf[16] == 0.0,
            "stable softmax failed on extreme logits");
    expect_throw([&] {
        std::array<float, 16> bad{};
        (void)sdsrl_softmax(bad);
    }, "softmax accepted 16 logits");
    expect_throw([&] {
        std::array<float, 17> bad{};
        bad[3] = std::numeric_limits<float>::quiet_NaN();
        (void)sdsrl_softmax(bad);
    }, "softmax accepted NaN logits");

    // Codex counterexample: A = 98% @ 50 ms + 2% @ 1 s, B = 100% @ 80 ms.
    const SdsrlPmf route_a = interpolated_pmf({{0.98, 0.050}, {0.02, 1.000}});
    const SdsrlPmf route_b = interpolated_pmf({{1.0, 0.080}});
    SdsrlUtilityConfig config = utility_config();
    config.utility_kind = "survival";
    const double survival_a = sdsrl_base_utility(route_a, config);
    const double survival_b = sdsrl_base_utility(route_b, config);
    require(close(survival_a, 0.7031, 5e-4) &&
                close(survival_b, 0.5879, 5e-4),
            "survival utility counterexample values changed");
    require(survival_a > survival_b,
            "survival utility must prefer the 1 s tail over 80 ms delivery");
    config.utility_kind = "deadline_hinge";
    const double hinge_a = sdsrl_base_utility(route_a, config);
    const double hinge_b = sdsrl_base_utility(route_b, config);
    require(close(hinge_a, 0.8826666667, 1e-6) &&
                close(hinge_b, 1.0, 1e-12),
            "deadline-hinge counterexample values changed");
    require(hinge_b > hinge_a,
            "deadline-hinge utility must prefer the deadline-safe route");

    // N3 long 90 ms path with 92.61% delivery vs failing 60% short path.
    const SdsrlPmf n3_long = interpolated_pmf({{0.9261, 0.090}}, 0.0739);
    const SdsrlPmf n3_failing =
        interpolated_pmf({{0.6000, 0.025}}, 0.4000);
    const double n3_hinge_long = sdsrl_base_utility(n3_long, config);
    const double n3_hinge_fail = sdsrl_base_utility(n3_failing, config);
    require(close(n3_hinge_long, 0.9261, 1e-6) &&
                close(n3_hinge_fail, 0.6000, 1e-6),
            "N3 deadline-hinge values changed");
    require(n3_hinge_long > n3_hinge_fail,
            "deadline-hinge must preserve the N3 long-distance path");
    config.utility_kind = "survival";
    const double n3_survival_long = sdsrl_base_utility(n3_long, config);
    const double n3_survival_fail = sdsrl_base_utility(n3_failing, config);
    require(close(n3_survival_long, 0.5100, 5e-4) &&
                close(n3_survival_fail, 0.5082, 5e-4),
            "N3 survival values changed");
    require(std::abs(n3_survival_long - n3_survival_fail) < 0.005,
            "N3 survival counterexample margin changed");

    // B3 2350 ms tail with 1% failure.
    const SdsrlPmf b3_tail = interpolated_pmf({{0.99, 2.350}}, 0.01);
    config.utility_kind = "deadline_hinge";
    require(close(sdsrl_base_utility(b3_tail, config), -13.7280, 1e-3),
            "B3 2350 ms tail deadline-hinge value changed");

    auto tail = utility_config();
    tail.utility_kind = "deadline_tail";
    tail.tail_tau_s = 0.120;
    const auto u = [&](const SdsrlPmf& p) { return sdsrl_base_utility(p, tail); };
    SdsrlPmf uniform{};
    uniform.fill(1.0 / sdsrl_atoms);
    require(close(u(uniform), 0.641623629528, 1e-12) &&
                u(interpolated_pmf({}, 1.0)) == 0.0, "wrong cold-start or failure score");
    for (double t : sdsrl_bin_centers_s) {
        const double value = u(interpolated_pmf({{1.0, t}}));
        require(value > 0.0 && value <= 1.0, "delivery score outside (0,1]");
    }
    require(close(u(route_a), 0.980474992052, 1e-12) && u(route_b) == 1.0,
            "deadline-tail counterexample changed");
    require(close(u(interpolated_pmf({{0.926, 0.090}}, 0.074)), 0.926, 1e-12) &&
                close(u(n3_failing), 0.600, 1e-12), "N3 deadline-tail scores changed");
    require(close(u(b3_tail), 0.003463295407, 1e-12) &&
                close(u(interpolated_pmf({{0.85, 0.120}}, 0.15)), 0.846091954023, 1e-12),
            "B3 deadline-tail scores changed");

    // CVaR utility and safe P_del <= 1e-8 handling.
    const SdsrlPmf all_fail = interpolated_pmf({}, 1.0);
    config.utility_kind = "cvar";
    require(sdsrl_base_utility(all_fail, config) == 0.0,
            "cvar utility must safely handle zero delivery mass");
    const SdsrlPmf cvar_dist = interpolated_pmf({{0.5, 0.0}, {0.5, 0.75}});
    const double expected_cvar = sdsrl_conditional_upper_cvar(
        std::span<const double>(cvar_dist.data(), sdsrl_latency_bins), 0.5);
    require(close(expected_cvar, 0.75, 1e-12),
            "conditional upper CVaR of top half changed");
    require(close(sdsrl_base_utility(cvar_dist, config),
                 1.0 - 1.0 * 0.75 / 0.15, 1e-12),
            "cvar utility formula changed");
}

void test_overtaking_suffix_and_causality() {
    std::array<float, 17> candidate_logits{};
    std::array<float, 17> previous_logits{};
    for (std::size_t i = 0; i < 17; ++i) {
        candidate_logits[i] = static_cast<float>(i % 5) * 0.2F - 0.3F;
        previous_logits[i] = static_cast<float>((i * 3) % 7) * 0.15F - 0.4F;
    }
    const SdsrlPmf candidate = sdsrl_softmax(candidate_logits);
    const SdsrlPmf previous = sdsrl_softmax(previous_logits);
    for (const double delta : {0.0, 0.005, 0.020, 0.100, 1.000}) {
        for (const std::uint8_t action : {1, 2, 3, 4}) {
            double brute = 0.0;
            for (std::size_t k = 0; k < sdsrl_latency_bins; ++k) {
                double suffix = 0.0;
                for (std::size_t j = 0; j < sdsrl_latency_bins; ++j) {
                    if (sdsrl_bin_centers_s[j] >
                        sdsrl_bin_centers_s[k] + delta) {
                        suffix += previous[j];
                    }
                }
                brute += candidate[k] * suffix;
            }
            const double fast = sdsrl_overtake_probability(
                std::span<const double>(candidate.data(), sdsrl_atoms), true,
                1, action, delta,
                std::span<const double>(previous.data(), sdsrl_atoms));
            const double expected = action == 1 ? 0.0 : brute;
            require(close(fast, expected, 1e-12),
                    "O(K) suffix-sum overtaking differs from brute force");
        }
    }
    require(sdsrl_overtake_probability(
                std::span<const double>(candidate.data(), sdsrl_atoms), false,
                2, 3, 0.5,
                std::span<const double>(previous.data(), sdsrl_atoms)) == 0.0,
            "no-prev context produced a non-zero overtaking penalty");
    SdsrlPmf modified_previous = previous;
    modified_previous[16] = 0.99;
    require(sdsrl_overtake_probability(
                std::span<const double>(candidate.data(), sdsrl_atoms), true,
                2, 3, 0.02,
                std::span<const double>(modified_previous.data(), sdsrl_atoms)) ==
                sdsrl_overtake_probability(
                    std::span<const double>(candidate.data(), sdsrl_atoms), true,
                    2, 3, 0.02,
                    std::span<const double>(previous.data(), sdsrl_atoms)),
            "previous failure atom leaked into overtaking probability");
    SdsrlPmf modified_candidate = candidate;
    modified_candidate[16] = 0.99;
    require(sdsrl_overtake_probability(
                std::span<const double>(modified_candidate.data(), sdsrl_atoms),
                true, 2, 3, 0.02,
                std::span<const double>(previous.data(), sdsrl_atoms)) ==
                sdsrl_overtake_probability(
                    std::span<const double>(candidate.data(), sdsrl_atoms), true,
                    2, 3, 0.02,
                    std::span<const double>(previous.data(), sdsrl_atoms)),
            "candidate failure atom leaked into overtaking probability");
    // Equal deterministic latency with positive delta is harmless.
    const SdsrlPmf equal_latency = interpolated_pmf({{1.0, 0.100}});
    require(sdsrl_overtake_probability(
                std::span<const double>(equal_latency.data(), sdsrl_atoms), true,
                1, 2, 0.010,
                std::span<const double>(equal_latency.data(), sdsrl_atoms)) == 0.0,
            "equal-latency switch produced a nonzero overtaking penalty");
    // Causal invariance: repeated evaluation depends only on the passed local
    // context and does not change when an unrelated PMF is mutated.
    const double before = sdsrl_overtake_probability(
        std::span<const double>(candidate.data(), sdsrl_atoms), true, 2, 3,
        0.02, std::span<const double>(previous.data(), sdsrl_atoms));
    modified_previous[3] = 0.2;
    const double after = sdsrl_overtake_probability(
        std::span<const double>(candidate.data(), sdsrl_atoms), true, 2, 3,
        0.02, std::span<const double>(previous.data(), sdsrl_atoms));
    require(before == after,
            "overtaking probability is not a pure causal local function");
}

ModelConfig distributional_model() {
    ModelConfig config;
    config.observation = ObservationKind::edge_tree;
    config.scope = AgentScope::shared;
    config.policy_mode = PolicyMode::q_greedy;
    config.hidden1 = 1;
    config.hidden2 = 1;
    config.edge_distributional_bins = 16;
    return config;
}

std::vector<float> distributional_weights(const ModelConfig& config) {
    // parent1 W[1,14], b1[1], parent2 W[1,1], b2[1], head W[17,1], b3[17]
    const std::size_t parent_width = config.parent_width();
    require(weights_per_agent(config) ==
                parent_width + 1 + 1 + 1 + 17 + 17,
            "distributional edge-tree weight layout size changed");
    std::vector<float> weights(weights_per_agent(config), 0.0F);
    // hidden1 = relu(row[1]); hidden2 = relu(hidden1); logit[k] = row[1] * w3[k]
    weights[1] = 1.0F;
    std::size_t offset = parent_width + 1;
    weights[offset] = 1.0F;
    offset += 2;  // parent2 weight + bias
    for (std::size_t k = 0; k < 17; ++k) {
        weights[offset + k] = (static_cast<float>(k) - 8.0F) * 0.25F;
    }
    offset += 17;
    for (std::size_t k = 0; k < 17; ++k) {
        weights[offset + k] = 0.0F;
    }
    return weights;
}

void test_inference_distributional_and_selection() {
    const ModelConfig config = distributional_model();
    InferenceEngine engine(config, 1);
    const std::vector<float> weights = distributional_weights(config);
    engine.sync(weights);
    const std::size_t row_width = model_observation_width(config) / 4U;
    std::vector<float> observation(model_observation_width(config), 0.0F);
    const std::array<float, 4> edge_levels{0.0F, 0.5F, 1.0F, 2.0F};
    for (std::size_t edge = 0; edge < 4; ++edge) {
        observation[edge * row_width] = 1.0F;
        observation[edge * row_width + 1] = edge_levels[edge];
    }
    const SdsrlLogits logits =
        engine.forward_distributional(SatId{0}, observation);
    for (std::size_t atom = 0; atom < 17; ++atom) {
        require(logits[0][atom] == 0.0F,
                "distributional action 0 must remain unused");
    }
    std::array<SdsrlPmf, 5> pmfs{};
    for (std::size_t action = 1; action < 5; ++action) {
        pmfs[action] = sdsrl_softmax(logits[action]);
        double mass = 0.0;
        for (const double value : pmfs[action]) mass += value;
        require(close(mass, 1.0, 1e-12),
                "distributional PMF did not normalize");
    }
    SdsrlUtilityConfig utility = utility_config();
    utility.utility_kind = "deadline_hinge";
    utility.overtaking_weight = 0.75;
    SdsrlFlowContext context;
    context.has_prev = true;
    context.prev_action = 1;
    context.delta_s = 0.015;
    context.prev_pmf = pmfs[1];
    const std::array<double, 5> ext_costs{0.0, 0.05, 0.0, 0.0, 0.0};
    const ActionMask legal{false, true, true, true, true};
    const SdsrlChooseResult result = engine.choose_sdsrl(
        SatId{0}, observation, legal, utility, context, ext_costs);
    double best = -std::numeric_limits<double>::infinity();
    std::size_t best_action = 0;
    for (std::size_t action = 1; action < 5; ++action) {
        const double score =
            sdsrl_base_utility(pmfs[action], utility) -
            utility.overtaking_weight *
                sdsrl_overtake_probability(
                    std::span<const double>(pmfs[action].data(), sdsrl_atoms),
                    true, 1, static_cast<std::uint8_t>(action),
                    context.delta_s,
                    std::span<const double>(context.prev_pmf.data(),
                                            sdsrl_atoms)) -
            ext_costs[action];
        if (score > best) {
            best = score;
            best_action = action;
        }
    }
    require(index(result.action) == best_action,
            "choose_sdsrl did not select the U_total argmax");
    require(close(result.utility, best, 1e-12),
            "choose_sdsrl reported the wrong selected utility");
    for (std::size_t atom = 0; atom < 17; ++atom) {
        require(close(result.pmf[atom], pmfs[best_action][atom], 1e-12),
                "choose_sdsrl returned the wrong chosen PMF");
    }
    utility.utility_kind = "deadline_tail";
    utility.tail_tau_s = 0.120;
    utility.overtaking_gate = "prev_utility";
    const ActionMask only_second{false, false, true, false, false};
    const auto penalty = [&](SdsrlPmf previous, double epsilon = 0.0) {
        context.prev_pmf = previous;
        std::mt19937_64 rng(42);
        const auto choice = engine.choose_sdsrl(
            SatId{0}, observation, only_second, utility, context, {}, &rng, epsilon);
        const double loss = sdsrl_base_utility(pmfs[2], utility) - choice.utility;
        const double expected = utility.overtaking_weight *
            std::max(0.0, sdsrl_base_utility(previous, utility)) *
            sdsrl_overtake_probability(pmfs[2], context, 2);
        require(close(loss, expected, 1e-12), "incorrect gated ordering penalty");
        return loss;
    };
    const auto healthy = interpolated_pmf({{1.0, 0.100}});
    const auto congested = interpolated_pmf({{1.0, 2.500}});
    require(penalty(healthy) > 0.01 && penalty(healthy, 1.0) > 0.01,
            "healthy predecessor did not activate gate");
    require(penalty(congested) > 0.0 && penalty(congested) < 0.002 &&
                penalty(interpolated_pmf({}, 1.0)) == 0.0 && penalty({}) == 0.0,
            "congestion or failure did not suppress penalty");
    utility.utility_kind = "deadline_hinge";
    require(penalty(congested) == 0.0, "negative predecessor utility rewarded overtaking");
    context.has_prev = false;
    require(penalty(healthy) == 0.0, "absent predecessor penalized");
    utility.overtaking_gate = "invalid";
    expect_throw([&] {
        (void)engine.choose_sdsrl(SatId{0}, observation, legal, utility, context, {});
    }, "accepted unknown overtaking gate");
    utility.overtaking_gate = "none";
    // The direct-delivery legal mask forces deliver and leaves the PMF zero.
    const ActionMask deliver_legal{true, true, true, true, true};
    const SdsrlChooseResult delivered = engine.choose_sdsrl(
        SatId{0}, observation, deliver_legal, utility, context, ext_costs);
    require(delivered.action == Action::deliver,
            "choose_sdsrl ignored forced direct delivery");
    // Non-distributional configs must reject distributional forwarding.
    ModelConfig legacy = config;
    legacy.edge_distributional_bins = 0;
    InferenceEngine legacy_engine(legacy, 1);
    expect_throw([&] {
        legacy_engine.sync(std::vector<float>(weights_per_agent(legacy), 0.0F));
        (void)legacy_engine.forward_distributional(SatId{0}, observation);
    }, "legacy model accepted distributional forward");
    ModelConfig invalid = config;
    invalid.edge_distributional_bins = 8;
    expect_throw([&] {
        InferenceEngine bad(invalid, 1);
    }, "invalid edge_distributional_bins accepted");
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
    graph[2][index(Direction::east)] = SatId{3};
    graph[3][index(Direction::west)] = SatId{2};
    return graph;
}

struct DistributionalFixture {
    SimConfig config;
    std::vector<GroundPoint> cells;
    std::vector<PacketArrival> trace;
    LearningConfig learning;
    std::vector<Vec3> positions;

    DistributionalFixture(std::vector<PacketArrival> trace_in,
                          std::uint32_t batch_size = 4)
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
        config.duration_s = 0.6;
        config.max_hops = 8;
        config.packet_pool_capacity = 16;
        config.max_pending_events = 10'000;
        for (auto& link : config.links) {
            link.constant_bps = 100'000'000;
            link.buffer_bits = 240'000;
        }
        learning.mode = LearningMode::train;
        learning.model.observation = ObservationKind::edge_tree;
        learning.model.scope = AgentScope::shared;
        learning.model.hidden1 = 2;
        learning.model.hidden2 = 2;
        learning.model.edge_distributional_bins = 16;
        learning.reward.kind = RewardKind::delivery_prob;
        learning.batch_size = batch_size;
        learning.train_every = 1;
        learning.replay_capacity_per_agent = 64;
        learning.epsilon_start = 0.0F;
        learning.epsilon_end = 0.0F;
        learning.epsilon_decay_s = 1.0;
        learning.sdsrl_utility_kind = "deadline_hinge";
        learning.sdsrl_overtaking_weight = 0.5;
        learning.externality_mode = "dispatch_utility";
        learning.externality_price_per_s = 1.0;
        learning.externality_time_scale_s = 0.010;
    }

    Kernel make_kernel() {
        Kernel kernel(config, cells, trace, {}, RoutingKind::learned, learning,
                      nullptr, nullptr,
                      static_ephemeris(config.duration_s, positions),
                      Topology(line_topology()));
        std::vector<float> weights(weights_per_agent(learning.model), 0.0F);
        kernel.sync_weights(weights);
        return kernel;
    }
};

void test_kernel_flow_cache_and_schema() {
    // Two packets of the same flow traverse the shared line; the second's
    // successor context must see the first packet's local dispatch cache.
    DistributionalFixture fixture(
        {PacketArrival{0.0, CellId{0}, CellId{3}, 800, FlowId{7}},
         PacketArrival{0.02, CellId{0}, CellId{3}, 800, FlowId{7}}});
    Kernel kernel = fixture.make_kernel();
    bool saw_has_prev = false;
    bool saw_none_prev = false;
    std::size_t total_rows = 0;
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) break;
        for (const SatId agent : ready) {
            const ReplayBatch batch = kernel.sample_replay(agent, 4);
            std::size_t rows = batch.count;
            for (std::size_t row = 0; row < rows; ++row) {
                require(batch.next_prev_pmf.size() == rows * 17 &&
                            batch.next_edge_ext_costs.size() == rows * 4 &&
                            batch.next_has_prev.size() == rows &&
                            batch.next_prev_action.size() == rows &&
                            batch.next_prev_delta_s.size() == rows,
                        "SDS-RL replay context arrays are missing");
                const bool has_prev = batch.next_has_prev[row] != 0;
                if (has_prev) {
                    saw_has_prev = true;
                    require(batch.next_prev_action[row] >= 1 &&
                                batch.next_prev_action[row] <= 4 &&
                                batch.next_prev_delta_s[row] >= 0.0F,
                            "malformed SDS-RL prev action/delta");
                    double pmf_sum = 0.0;
                    for (std::size_t atom = 0; atom < 17; ++atom) {
                        const float mass =
                            batch.next_prev_pmf[row * 17 + atom];
                        require(std::isfinite(mass) && mass >= 0.0F,
                                "malformed SDS-RL previous PMF");
                        pmf_sum += static_cast<double>(mass);
                    }
                    require(close(pmf_sum, 1.0, 1e-4),
                            "cached previous PMF did not normalize");
                } else {
                    saw_none_prev = true;
                }
                for (std::size_t edge = 0; edge < 4; ++edge) {
                    const double cost =
                        batch.next_edge_ext_costs[row * 4 + edge];
                    require(std::isfinite(cost) && cost >= 0.0F,
                            "malformed SDS-RL externality cost");
                }
            }
            total_rows += rows;
        }
    }
    const RunSummary summary = kernel.finalize();
    require(total_rows > 0 && summary.transitions > 0,
            "distributional kernel produced no replay rows");
    require(saw_has_prev && saw_none_prev,
            "flow dispatch cache successor context was not exercised");

    // ReplaySchema must reject adoption when overtaking configuration differs.
    DistributionalFixture source_fixture(
        {PacketArrival{0.0, CellId{0}, CellId{2}, 800, FlowId{7}}});
    Kernel source = source_fixture.make_kernel();
    source.run_until(source_fixture.config.duration_s);
    (void)source.finalize();
    source_fixture.learning.sdsrl_overtaking_gate = "prev_utility";
    Kernel gated = source_fixture.make_kernel();
    expect_throw([&] { gated.adopt_replay_from(source); },
                 "ReplaySchema accepted mismatched ordering gate");
    source_fixture.learning.sdsrl_overtaking_gate = "none";
    source_fixture.learning.certified_hop_feasibility_mask = true;
    Kernel masked = source_fixture.make_kernel();
    expect_throw([&] { masked.adopt_replay_from(source); },
                 "ReplaySchema accepted mismatched hop mask");
    source_fixture.learning.certified_hop_feasibility_mask = false;
    source_fixture.learning.sdsrl_overtaking_weight = 0.25;
    Kernel destination = source_fixture.make_kernel();
    expect_throw([&] { destination.adopt_replay_from(source); },
                 "ReplaySchema accepted mismatched SDS-RL overtaking weight");
    DistributionalFixture other_bins(
        {PacketArrival{0.0, CellId{0}, CellId{2}, 800, FlowId{7}}});
    other_bins.learning.sdsrl_utility_kind = "survival";
    Kernel other = other_bins.make_kernel();
    expect_throw([&] { other.adopt_replay_from(source); },
                 "ReplaySchema accepted mismatched SDS-RL utility kind");
}

void test_combined_masks() {
    // Zero logits select north at 0 then east at 1. At 2, north revisits
    // 0 (feasible via 0->3), south goes to 4 (over budget), west reverses.
    std::vector<Neighbors> graph(5);
    const auto link = [&](unsigned a, Direction d, unsigned b) {
        graph[a][index(d)] = SatId{b};
        graph[b][index(opposite(d))] = SatId{a};
    };
    link(0, Direction::north, 1);
    link(1, Direction::east, 2);
    link(2, Direction::east, 3);
    link(2, Direction::north, 0);
    link(2, Direction::south, 4);
    link(0, Direction::west, 3);
    for (double delay : {0.0, 0.001}) {
        DistributionalFixture f({{0.0, CellId{0}, CellId{3}, 800, FlowId{7}}}, 3);
        f.config.orbit.satellites = 5;
        f.config.max_hops = 4;
        f.config.proc_delay_s = delay;
        f.cells[3] = GroundPoint{0, 36};
        f.positions = {spherical(0, 0), spherical(0, 12), spherical(0, 24),
                       spherical(0, 36), spherical(0, 48)};
        f.learning.model.edge_sibling_mode = "best";
        f.learning.model.edge_horizon_features = true;
        f.learning.edge_recent_hops = 8;
        f.learning.certified_hop_feasibility_mask = true;
        f.learning.sdsrl_utility_kind = "deadline_tail";
        f.learning.sdsrl_overtaking_gate = "prev_utility";
        Kernel kernel(f.config, f.cells, f.trace, {}, RoutingKind::learned, f.learning,
                      nullptr, nullptr, static_ephemeris(f.config.duration_s, f.positions),
                      Topology(graph));
        kernel.sync_weights(std::vector<float>(weights_per_agent(f.learning.model), 0.0F));
        require(!kernel.run_until_train_ready().empty(), "missing masked replay");
        const auto batch = kernel.sample_replay(SatId{0}, 3);
        require(batch.count == 3, "expected all three decisions in replay");
        const std::array<Action, 3> actions{Action::north, Action::east, Action::east};
        const std::array<ActionMask, 4> masks{{
            {false, true, true, false, true}, {false, false, false, true, false},
            {false, false, false, true, false}, {}}};
        for (std::size_t i = 0; i < batch.count; ++i) {
            const auto step = batch.global_index[i];
            require(step < 3 && batch.actions[i] == index(actions[step]) &&
                        batch.dones[i] == (step == 2), "masked dispatch diverged");
            for (std::size_t a = 0; a < 5; ++a) {
                require(batch.legal[5 * i + a] == masks[step][a] &&
                            batch.next_legal[5 * i + a] == masks[step + 1][a],
                        "successor mask differs from executed support");
            }
        }
    }
}

void test_replay_context_roundtrip() {
    ReplayBuffer buffer(8, 2, 4, false, false, 1, {}, 3, true);
    const std::array<float, 2> state{0.0F, 1.0F};
    Transition transition{state, state, Action::north, 0.0F, ActionMask{}, false, 0.0F};
    transition.terminal_delivered = 0;
    transition.dt_s = 0.01F;
    transition.next_has_prev = 1;
    transition.next_prev_action = 3;
    transition.next_prev_delta_s = 0.02;
    std::array<float, 17> pmf{};
    pmf[0] = 1.0F;
    std::array<double, 4> ext{0.1, 0.2, 0.3, 0.4};
    transition.next_prev_pmf = pmf;
    transition.next_edge_ext_costs = ext;
    ActionMask next_legal{};
    next_legal[index(Action::north)] = true;
    transition.next_legal = next_legal;
    buffer.add(transition);
    const std::vector<std::size_t> indices{0};
    const ReplayBatch batch = buffer.sample(indices);
    require(batch.next_has_prev.size() == 1 &&
                batch.next_has_prev[0] == 1 &&
                batch.next_prev_action[0] == 3 &&
                close(batch.next_prev_delta_s[0], 0.02F, 1e-6F) &&
                close(batch.next_prev_pmf[0], 1.0F, 1e-6F) &&
                batch.next_prev_pmf.size() == 17 &&
                batch.next_edge_ext_costs.size() == 4 &&
                close(batch.next_edge_ext_costs[2], 0.3F, 1e-6F),
            "SDS-RL replay context round-trip failed");
    require(batch.next_edge_ext_costs[2] == ext[2], "replay rounded a dispatch cost");
    require(batch.next_prev_delta_s[0] == 0.02,
            "replay rounded delta across a strict overtaking threshold");
    // Context fields are rejected when the buffer was not configured for them.
    ReplayBuffer legacy(8, 2, 4);
    expect_throw([&] { legacy.add(transition); },
                 "legacy replay accepted SDS-RL context fields");
}

}  // namespace

int main() {
    try {
        test_softmax_and_utility();
        test_overtaking_suffix_and_causality();
        test_inference_distributional_and_selection();
        test_kernel_flow_cache_and_schema();
        test_combined_masks();
        test_replay_context_roundtrip();
        std::cout << "sdsrl_distributional=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sdsrl_distributional=fail: " << error.what() << '\n';
        return 1;
    }
}
