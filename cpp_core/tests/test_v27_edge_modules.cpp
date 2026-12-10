// V2.7 edge-tree module contract: robust aggregate invariance, weight strides
// and the OOD-gated KL prior.  Standalone executable, mirroring test_inference.
#include "leo_core/inference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace leo_core;

namespace {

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

ModelConfig edge_config(bool two_hop, bool robust, float alpha, float gate) {
    ModelConfig config;
    config.observation = ObservationKind::edge_tree;
    config.hidden1 = 12;
    config.hidden2 = 8;
    config.edge_two_hop = two_hop;
    config.edge_robust_agg = robust;
    config.edge_kl_alpha = alpha;
    config.edge_kl_ood_gate = gate;
    return config;
}

std::size_t parent_width(bool robust) {
    return robust ? edge_parent_features_robust : edge_parent_features;
}

std::size_t row_width(bool robust) {
    return robust ? edge_row_width_robust : edge_row_width;
}

std::vector<float> random_weights(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25F, 0.25F);
    std::vector<float> weights(count);
    for (auto& value : weights) {
        value = dist(rng);
    }
    return weights;
}

std::vector<float> random_observation(bool robust, std::uint64_t seed) {
    const std::size_t width = row_width(robust);
    const std::size_t parent = parent_width(robust);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> observation(4 * width, 0.0F);
    for (std::size_t edge = 0; edge < 4; ++edge) {
        float* r = observation.data() + edge * width;
        r[0] = 1.0F;
        for (std::size_t feature : {2U, 3U, 4U, 5U, 8U, 10U, 12U}) {
            r[feature] = dist(rng);
        }
        r[6] = 0.85F + 0.15F * dist(rng);
        r[width - 1] = dist(rng);
        if (robust) {
            r[edge_parent_features] = dist(rng);
        }
        for (std::size_t child = 0; child < edge_children; ++child) {
            if (dist(rng) < 0.3F) {
                continue;
            }
            float* branch = r + parent + child * edge_child_features;
            branch[0] = 1.0F;
            for (std::size_t feature = 1; feature < edge_child_features; ++feature) {
                branch[feature] = dist(rng);
            }
        }
    }
    return observation;
}

void require_bitwise(const std::array<float, 5>& lhs,
                     const std::array<float, 5>& rhs, const char* message) {
    double total_variation = 0.0;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        total_variation += std::abs(static_cast<double>(lhs[index]) - rhs[index]);
    }
    require(total_variation == 0.0, message);
}

std::vector<float> permute_parents(const std::vector<float>& observation, bool robust,
                                   const std::array<std::size_t, 4>& order) {
    const std::size_t width = row_width(robust);
    std::vector<float> permuted(observation.size());
    for (std::size_t edge = 0; edge < 4; ++edge) {
        std::copy_n(observation.begin() + order[edge] * width, width,
                    permuted.begin() + edge * width);
    }
    return permuted;
}

std::vector<float> rotate_children(const std::vector<float>& observation, bool robust) {
    const std::size_t width = row_width(robust);
    const std::size_t parent = parent_width(robust);
    std::vector<float> rotated = observation;
    for (std::size_t edge = 0; edge < 4; ++edge) {
        for (std::size_t child = 0; child < edge_children; ++child) {
            const std::size_t source = (child + 1) % edge_children;
            for (std::size_t feature = 0; feature < edge_child_features; ++feature) {
                rotated[edge * width + parent + child * edge_child_features + feature] =
                    observation[edge * width + parent + source * edge_child_features + feature];
            }
        }
    }
    return rotated;
}

void test_edge_median_occupancy() {
    const std::array<float, edge_children> sorted{0.1F, 0.6F, 0.9F};
    require(edge_median_occupancy(sorted, 0) == 0.0F,
            "median of an empty child set must be zero");
    require(edge_median_occupancy(sorted, 1) == 0.1F,
            "median of one child must be that child");
    require(edge_median_occupancy(sorted, 2) == 0.5F * (0.1F + 0.6F),
            "median of two children must average the central pair");
    require(edge_median_occupancy(sorted, 3) == 0.6F,
            "median of three children must be the middle value");
}

void test_weight_strides() {
    require(observation_width(ObservationKind::edge_tree) == 144,
            "baseline edge observation width changed");
    ModelConfig baseline = edge_config(false, false, 0.0F, 1.0F);
    ModelConfig robust = edge_config(false, true, 0.0F, 1.0F);
    require(observation_width(baseline) == 144 && observation_width(robust) == 148,
            "model observation width does not follow the robust flag");
    require(weights_per_agent(robust) - weights_per_agent(baseline) == 12,
            "single-hop robust stride is not one extra parent feature");
    baseline = edge_config(true, false, 0.0F, 1.0F);
    robust = edge_config(true, true, 0.0F, 1.0F);
    require(weights_per_agent(robust) - weights_per_agent(baseline) == 9 * 12,
            "two-hop robust stride is not nine extra parent inputs");
}

void test_robust_permutation_invariance() {
    for (const bool robust : {false, true}) {
        ModelConfig config = edge_config(true, robust, 0.0F, 1.0F);
        const std::vector<float> weights =
            random_weights(weights_per_agent(config), 7301 + robust);
        InferenceEngine engine(config, 1);
        engine.sync(weights);
        const std::vector<float> observation = random_observation(robust, 9101 + robust);
        const QValues reference = engine.forward(SatId{0}, observation);
        for (const std::array<std::size_t, 4>& order : {
                 std::array<std::size_t, 4>{1, 0, 3, 2},
                 std::array<std::size_t, 4>{3, 2, 1, 0},
                 std::array<std::size_t, 4>{2, 0, 3, 1}}) {
            const QValues permuted = engine.forward(
                SatId{0}, permute_parents(observation, robust, order));
            require(permuted[0] == reference[0],
                    "parent permutation changed the deliver constant");
            double total_variation = 0.0;
            for (std::size_t edge = 0; edge < 4; ++edge) {
                total_variation += std::abs(static_cast<double>(permuted[edge + 1]) -
                                            reference[order[edge] + 1]);
            }
            require(total_variation == 0.0,
                    "parent permutation did not commute with edge scoring");
        }
        const QValues rotated = engine.forward(SatId{0}, rotate_children(observation, robust));
        require_bitwise(rotated, reference,
                        "child slot rotation changed the edge score");
    }
}

void test_robust_elementwise_max() {
    // Crafted child encodings where the lexicographically last vector differs
    // from the elementwise maximum: v0=(1,5,0,...), v1=(1,4,10,0,...).
    // Elementwise amax keeps component 2 = 10; the lexicographic last drops it.
    constexpr std::size_t hidden1 = 4;
    constexpr std::size_t hidden2 = 2;
    ModelConfig config = edge_config(true, true, 0.0F, 1.0F);
    config.hidden1 = hidden1;
    config.hidden2 = hidden2;
    std::vector<float> weights(weights_per_agent(config), 0.0F);
    std::size_t offset = 0;
    for (std::size_t feature = 0; feature < edge_child_features; ++feature) {
        weights[offset + feature * edge_child_features + feature] = 1.0F;
    }
    offset += edge_child_hidden * edge_child_features + edge_child_hidden;
    constexpr std::size_t parent_width = edge_parent_features_robust + 2 * edge_child_hidden;
    // Units read [amax2, amax0, mean2, mean0] from the aggregate channels.
    const std::array<std::size_t, hidden1> aggregate_index{17, 15, 25, 23};
    for (std::size_t unit = 0; unit < hidden1; ++unit) {
        weights[offset + unit * parent_width + aggregate_index[unit]] = 1.0F;
    }
    offset += hidden1 * parent_width + hidden1;
    weights[offset + 0] = weights[offset + 2] = 1.0F;
    weights[offset + hidden1 + 1] = weights[offset + hidden1 + 3] = 1.0F;
    offset += hidden2 * hidden1 + hidden2;
    weights[offset + 0] = weights[offset + 1] = 1.0F;
    offset += hidden2 + 1;
    require(offset == weights.size(), "crafted robust weights have the wrong size");

    std::vector<float> observation(edge_observation_width_robust, 0.0F);
    float* row = observation.data();
    row[0] = 1.0F;
    row[edge_parent_features_robust] = 1.0F;       // child 0 valid flag
    row[edge_parent_features_robust + 1] = 5.0F;
    const std::size_t child1 = edge_parent_features_robust + edge_child_features;
    row[child1] = 1.0F;
    row[child1 + 1] = 4.0F;
    row[child1 + 2] = 10.0F;

    InferenceEngine engine(config, 1);
    engine.sync(weights);
    const QValues result = engine.forward(SatId{0}, observation);

    // Independent reference: identity child encoder, lexicographic mean order,
    // elementwise maximum, then the crafted parent MLP.
    std::array<std::array<float, edge_child_hidden>, edge_children> encodings{};
    encodings[0] = {1.0F, 5.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    encodings[1] = {1.0F, 4.0F, 10.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    std::sort(encodings.begin(), encodings.end());
    std::array<float, edge_child_hidden> mean{};
    std::array<float, edge_child_hidden> amax{};
    float sum = 0.0F;
    for (std::size_t h = 0; h < edge_child_hidden; ++h) {
        amax[h] = std::max(encodings[0][h], std::max(encodings[1][h], encodings[2][h]));
        sum = encodings[0][h] + encodings[1][h] + encodings[2][h];
        mean[h] = sum / 2.0F;
    }
    const std::array<float, hidden1> hidden{amax[2], amax[0], mean[2], mean[0]};
    const float expected = (hidden[0] + hidden[2]) + (hidden[1] + hidden[3]);
    require(expected == 17.0F, "reference amax/mean did not exercise the discriminator");
    const std::array<float, hidden1> lex_hidden{
        encodings[2][2], encodings[2][0], mean[2], mean[0]};
    const float lexicographic = (lex_hidden[0] + lex_hidden[2]) +
                                (lex_hidden[1] + lex_hidden[3]);
    require(lexicographic == 7.0F,
            "lexicographic-last fixture does not differ from elementwise max");
    require(result[1] == expected,
            "robust aggregate did not use the elementwise child maximum");
    require(result[2] == 0.0F && result[3] == 0.0F && result[4] == 0.0F,
            "dead edge rows produced scores");
}

void test_ood_gated_choice() {
    ModelConfig config = edge_config(true, true, 0.2F, 0.25F);
    config.hidden1 = 16;
    config.hidden2 = 12;
    const std::vector<float> weights =
        random_weights(weights_per_agent(config), 4409);
    InferenceEngine gated(config, 1);
    gated.sync(weights);
    ModelConfig ungated = config;
    ungated.edge_kl_ood_gate = 1.0F;
    InferenceEngine plain(ungated, 1);
    plain.sync(weights);

    ActionMask legal{};
    legal[1] = legal[2] = legal[3] = legal[4] = true;
    std::mt19937_64 prng(0);

    const auto check = [&](const std::vector<float>& observation, float gate) {
        const QValues raw = gated.forward(SatId{0}, observation);
        const std::size_t width = row_width(true);
        const QValues log_prior =
            edge_log_prior(observation, legal, config.edge_prior_floor, width);
        QValues adjusted = raw;
        for (std::size_t action = 1; action < adjusted.size(); ++action) {
            adjusted[action] += config.edge_kl_alpha * gate * log_prior[action];
        }
        const Action expected = legal_argmax(adjusted, legal);
        const std::size_t best = static_cast<std::size_t>(expected);
        const double max_logit =
            adjusted[best] / static_cast<double>(config.edge_kl_alpha);
        double partition = 0.0;
        double weighted_ratio = 0.0;
        for (std::size_t action = 1; action < adjusted.size(); ++action) {
            if (legal[action]) {
                const double centered =
                    adjusted[action] / static_cast<double>(config.edge_kl_alpha) - max_logit;
                const double mass = std::exp(centered);
                const double gated_prior =
                    static_cast<double>(gate * log_prior[action]);
                partition += mass;
                weighted_ratio += mass * (centered - gated_prior);
            }
        }
        const double expected_kl =
            std::max(0.0, weighted_ratio / partition - std::log(partition));
        double edge_kl = -1.0;
        const Action actual = gated.choose(SatId{0}, observation, legal, prng,
                                           std::nullopt, &edge_kl);
        require(actual == expected, "gated choice disagreed with the manual Q adjustment");
        require(std::abs(edge_kl - expected_kl) <= 1e-12,
                "gated edge_kl disagreed with the manual KL diagnostic");
        return std::pair{actual, edge_kl};
    };

    // Healthy: four alive edges at or above the rate threshold keep g=0.25.
    std::vector<float> healthy = random_observation(true, 6607);
    for (std::size_t edge = 0; edge < 4; ++edge) {
        healthy[edge * edge_row_width_robust + 6] = 0.95F;
    }
    const auto [healthy_action, healthy_kl] = check(healthy, config.edge_kl_ood_gate);
    static_cast<void>(healthy_action);

    // Broken edge: fewer than four alive edges forces g=1.
    std::vector<float> broken = healthy;
    broken[1 * edge_row_width_robust] = 0.0F;
    const auto [broken_action, broken_kl] = check(broken, 1.0F);
    static_cast<void>(broken_action);

    // Rain fade on an alive edge also forces g=1.
    std::vector<float> faded = healthy;
    faded[2 * edge_row_width_robust + 6] = 0.5F;
    const auto [faded_action, faded_kl] = check(faded, 1.0F);
    static_cast<void>(faded_action);

    require(healthy_kl != broken_kl && healthy_kl != faded_kl,
            "OOD gate did not change the reported edge_kl");

    // A near-tie between the two strongest priors makes the gate observable in
    // the selected action; sweep deterministic seeds until it appears.
    bool observed_gate_action = false;
    for (std::uint64_t seed = 1; seed <= 200 && !observed_gate_action; ++seed) {
        std::vector<float> observation = random_observation(true, seed);
        for (std::size_t edge = 0; edge < 4; ++edge) {
            observation[edge * edge_row_width_robust + 6] = 0.95F;
        }
        const QValues raw = gated.forward(SatId{0}, observation);
        const QValues log_prior = edge_log_prior(
            observation, legal, config.edge_prior_floor, edge_row_width_robust);
        QValues with_gate = raw;
        QValues without_gate = raw;
        for (std::size_t action = 1; action < 5; ++action) {
            with_gate[action] += config.edge_kl_alpha * 0.25F * log_prior[action];
            without_gate[action] += config.edge_kl_alpha * log_prior[action];
        }
        if (legal_argmax(with_gate, legal) == legal_argmax(without_gate, legal)) {
            continue;
        }
        observed_gate_action = true;
        const auto gated_choice = check(observation, 0.25F);
        require(gated_choice.first == legal_argmax(with_gate, legal),
                "gated action ignored the near-tie gate");
        double ignored_kl = -1.0;
        const Action plain_choice =
            plain.choose(SatId{0}, observation, legal, prng, std::nullopt, &ignored_kl);
        require(plain_choice == legal_argmax(without_gate, legal),
                "default gate did not reproduce the ungated action");
        require(ignored_kl != gated_choice.second,
                "default and gated edge_kl were indistinguishable");
    }
    require(observed_gate_action, "could not construct a gate-sensitive near tie");
}

void test_validation() {
    ModelConfig bad_gate = edge_config(false, false, 0.0F, 1.5F);
    expect_throw([&] { static_cast<void>(weights_per_agent(bad_gate)); },
                 "OOD gate above one was accepted");
    ModelConfig negative_gate = edge_config(false, false, 0.0F, -0.1F);
    expect_throw([&] { static_cast<void>(weights_per_agent(negative_gate)); },
                 "negative OOD gate was accepted");
    ModelConfig robust_mlp;
    robust_mlp.observation = ObservationKind::flat_mean;
    robust_mlp.edge_robust_agg = true;
    expect_throw([&] { static_cast<void>(weights_per_agent(robust_mlp)); },
                 "robust aggregate accepted outside edge_tree");
}

} // namespace

int main() {
    test_edge_median_occupancy();
    test_weight_strides();
    test_robust_permutation_invariance();
    test_robust_elementwise_max();
    test_ood_gated_choice();
    test_validation();
    std::cout << "v2.7 edge modules native tests passed\n";
}
