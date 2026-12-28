#include "leo_core/inference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace leo_core {
namespace {

[[noreturn]] void contract_error(std::string_view message) {
    throw std::invalid_argument(std::string(message));
}

std::size_t checked_add(std::size_t a, std::size_t b, std::string_view what) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        contract_error(what);
    }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, std::string_view what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        contract_error(what);
    }
    return a * b;
}

void validate_model(const ModelConfig& config) {
    switch (config.observation) {
    case ObservationKind::neighbor_1hop:
    case ObservationKind::flat_mean:
    case ObservationKind::gat:
    case ObservationKind::edge_tree:
    case ObservationKind::flat_edge_slots:
        break;
    default:
        contract_error("unknown observation kind");
    }
    switch (config.scope) {
    case AgentScope::shared:
    case AgentScope::per_satellite:
        break;
    default:
        contract_error("unknown agent scope");
    }
    switch (config.policy_mode) {
    case PolicyMode::q_greedy:
    case PolicyMode::stochastic_logits:
        break;
    default:
        contract_error("unknown policy mode");
    }
    if (config.edge_sibling_mode != "none" && config.edge_sibling_mode != "mean" &&
        !config.phys_rel()) {
        contract_error("unknown edge_sibling_mode");
    }
    if (!std::isfinite(config.edge_kl_alpha) || config.edge_kl_alpha < 0.0F ||
        (config.edge_kl_alpha > 0.0F && config.edge_kl_alpha < 0.001F) ||
        !std::isfinite(config.edge_prior_floor) || config.edge_prior_floor <= 0.0F ||
        config.edge_prior_floor > 1.0F) {
        contract_error("invalid edge-tree KL configuration");
    }
    if (config.observation == ObservationKind::edge_tree) {
        if (config.scope != AgentScope::shared ||
            config.policy_mode != PolicyMode::q_greedy) {
            contract_error("edge_tree requires shared q_greedy");
        }
    } else if (config.edge_two_hop || config.edge_horizon_features || config.edge_kl_alpha != 0.0F ||
               config.extended() || config.siblings() || config.edge_prior_gating) {
        contract_error("edge options require edge_tree observations");
    }
    if (config.hidden1 == 0 || config.hidden2 == 0) {
        contract_error("MLP hidden widths must be positive");
    }
    if (config.gat_layers < 1 || config.gat_layers > 3) {
        contract_error("GAT layer count must be in [1, 3]");
    }
    if ((!config.v2() && config.edge_schema != "edge_tree_v1") ||
        (config.edge_terminal && (!config.v2() || config.edge_distributional_bins ||
                                 config.edge_prior_gating || config.edge_kl_alpha != 0)) ||
        (config.v2() && (config.observation != ObservationKind::edge_tree ||
                        config.scope != AgentScope::shared ||
                        config.policy_mode != PolicyMode::q_greedy ||
                        !config.edge_horizon_features ||
                        (!config.edge_terminal && !config.distributional())))) {
        contract_error("invalid edge_tree_v2 model contract");
    }
    if (config.edge_distributional_bins != 0U &&
        config.edge_distributional_bins != 16U) {
        contract_error("edge_distributional_bins must be 0 or 16");
    }
    if (config.edge_distributional_bins != 0U) {
        if (config.observation != ObservationKind::edge_tree) {
            contract_error("edge_distributional_bins requires edge_tree observations");
        }
        if (config.edge_kl_alpha != 0.0F) {
            contract_error("edge_distributional_bins requires edge_kl_alpha=0");
        }
    }
    if (config.observation == ObservationKind::gat) {
        if (config.gat_hidden == 0 || config.gat_heads == 0) {
            contract_error("GAT hidden width and heads must be positive");
        }
        if (config.gat_hidden % config.gat_heads != 0) {
            contract_error("GAT hidden width must be divisible by heads");
        }
    }
}

void validate_sdsrl_utility(const SdsrlUtilityConfig& config) {
    if (config.overtaking_gate != "none" &&
        config.overtaking_gate != "prev_utility") {
        contract_error("invalid sdsrl_overtaking_gate");
    }
    if (config.utility_kind != "survival" &&
        config.utility_kind != "deadline_hinge" &&
        config.utility_kind != "deadline_tail" &&
        config.utility_kind != "cvar") {
        contract_error("unknown sdsrl_utility_kind");
    }
    if (!std::isfinite(config.survival_kappa_per_s) ||
        config.survival_kappa_per_s < 0.0) {
        contract_error("invalid sdsrl survival_kappa_per_s");
    }
    if (!std::isfinite(config.deadline_s) || config.deadline_s < 0.0) {
        contract_error("invalid sdsrl deadline_s");
    }
    if (!std::isfinite(config.tail_tau_s) || config.tail_tau_s <= 0.0) {
        contract_error("invalid sdsrl tail_tau_s");
    }
    if (!std::isfinite(config.tail_lambda) || config.tail_lambda < 0.0) {
        contract_error("invalid sdsrl tail_lambda");
    }
    if (!std::isfinite(config.cvar_alpha) || config.cvar_alpha <= 0.0 ||
        config.cvar_alpha > 1.0) {
        contract_error("invalid sdsrl cvar_alpha");
    }
    if (!std::isfinite(config.overtaking_weight) ||
        config.overtaking_weight < 0.0) {
        contract_error("invalid sdsrl overtaking_weight");
    }
}

std::size_t mlp_parameters(std::size_t input, const ModelConfig& config,
                           std::size_t outputs = QValues{}.size()) {
    std::size_t total = 0;
    total = checked_add(total, checked_mul(config.hidden1, input, "weight size overflow"),
                        "weight size overflow");
    total = checked_add(total, config.hidden1, "weight size overflow");
    total = checked_add(
        total, checked_mul(config.hidden2, config.hidden1, "weight size overflow"),
        "weight size overflow");
    total = checked_add(total, config.hidden2, "weight size overflow");
    total = checked_add(total, checked_mul(outputs, config.hidden2,
                                           "weight size overflow"),
                        "weight size overflow");
    total = checked_add(total, outputs, "weight size overflow");
    return total;
}

struct ScratchLayout {
    std::size_t edge_mean{};
    std::size_t node_h{};
    std::size_t node_projected{};
    std::size_t src_scores{};
    std::size_t dst_scores{};
    std::size_t message{};
    std::size_t pooled{};
    std::size_t mlp_first{};
    std::size_t mlp_second{};
    std::size_t total{};
};

ScratchLayout scratch_layout(const ModelConfig& config) {
    ScratchLayout layout;
    std::size_t offset = 0;
    if (config.observation == ObservationKind::gat) {
        const std::size_t graph_h = graph_nodes * config.gat_hidden;
        const std::size_t head_scores = checked_mul(
            config.gat_heads, graph_nodes, "scratch size overflow");
        layout.node_h = offset;
        offset = checked_add(offset, graph_h, "scratch size overflow");
        layout.node_projected = offset;
        offset = checked_add(offset, graph_h, "scratch size overflow");
        layout.src_scores = offset;
        offset = checked_add(offset, head_scores, "scratch size overflow");
        layout.dst_scores = offset;
        offset = checked_add(offset, head_scores, "scratch size overflow");
        layout.message = offset;
        offset = checked_add(offset, graph_h, "scratch size overflow");
        layout.pooled = offset;
        offset = checked_add(offset, 4 * config.gat_hidden + observation_tail,
                             "scratch size overflow");
    }
    if (config.observation == ObservationKind::edge_tree &&
        (config.siblings() || config.edge_prior_gating)) {
        layout.edge_mean = offset;
        const auto rows = config.best() || config.edge_prior_gating ? 5U : 1U;
        offset = checked_add(offset, checked_mul(rows, config.hidden1, "scratch size overflow"),
                             "scratch size overflow");
    }
    const std::size_t hidden = std::max(config.hidden1, config.hidden2);
    layout.mlp_first = offset;
    offset = checked_add(offset, hidden, "scratch size overflow");
    layout.mlp_second = offset;
    offset = checked_add(offset, hidden, "scratch size overflow");
    layout.total = offset;
    return layout;
}

#if defined(__GNUC__) || defined(__clang__)
#define LEO_CORE_RESTRICT __restrict__
#else
#define LEO_CORE_RESTRICT
#endif

void accumulate_scaled(float* LEO_CORE_RESTRICT dst,
                       const float* LEO_CORE_RESTRICT src,
                       float scale, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] += scale * src[i];
    }
}

void accumulate_vector(float* LEO_CORE_RESTRICT dst,
                       const float* LEO_CORE_RESTRICT src,
                       std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] += src[i];
    }
}

void require_finite(std::span<const float> values, std::string_view what) {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            contract_error(what);
        }
    }
}

void dense(std::span<const float> input, std::size_t input_width,
           const float* LEO_CORE_RESTRICT weights,
           const float* LEO_CORE_RESTRICT bias, std::size_t output_width,
           float* LEO_CORE_RESTRICT output) {
    const float* LEO_CORE_RESTRICT x = input.data();
    std::size_t out = 0;
    for (; out + 4U <= output_width; out += 4U) {
        const float* LEO_CORE_RESTRICT r0 = weights + (out + 0U) * input_width;
        const float* LEO_CORE_RESTRICT r1 = weights + (out + 1U) * input_width;
        const float* LEO_CORE_RESTRICT r2 = weights + (out + 2U) * input_width;
        const float* LEO_CORE_RESTRICT r3 = weights + (out + 3U) * input_width;
        float s0 = bias[out + 0U];
        float s1 = bias[out + 1U];
        float s2 = bias[out + 2U];
        float s3 = bias[out + 3U];
        for (std::size_t in = 0; in < input_width; ++in) {
            const float xv = x[in];
            s0 += r0[in] * xv;
            s1 += r1[in] * xv;
            s2 += r2[in] * xv;
            s3 += r3[in] * xv;
        }
        output[out + 0U] = s0;
        output[out + 1U] = s1;
        output[out + 2U] = s2;
        output[out + 3U] = s3;
    }
    for (; out < output_width; ++out) {
        const float* LEO_CORE_RESTRICT row = weights + out * input_width;
        float sum = bias[out];
        for (std::size_t in = 0; in < input_width; ++in) {
            sum += row[in] * x[in];
        }
        output[out] = sum;
    }
}

template <std::size_t OutputWidth>
void dense_transposed_fixed(const float* LEO_CORE_RESTRICT input,
                            std::size_t input_width,
                            const float* LEO_CORE_RESTRICT weights_t,
                            const float* LEO_CORE_RESTRICT bias,
                            float* LEO_CORE_RESTRICT output,
                            const float* LEO_CORE_RESTRICT extra = nullptr) {
    if (bias != nullptr && extra != nullptr) {
        for (std::size_t out = 0; out < OutputWidth; ++out) {
            output[out] = bias[out] + extra[out];
        }
    } else if (bias != nullptr) {
        for (std::size_t out = 0; out < OutputWidth; ++out) {
            output[out] = bias[out];
        }
    } else if (extra != nullptr) {
        for (std::size_t out = 0; out < OutputWidth; ++out) {
            output[out] = extra[out];
        }
    } else {
        for (std::size_t out = 0; out < OutputWidth; ++out) {
            output[out] = 0.0F;
        }
    }
    // Each output lane keeps the original left-to-right input summation order.
    for (std::size_t in = 0; in < input_width; ++in) {
        const float value = input[in];
        const float* row = weights_t + in * OutputWidth;
        for (std::size_t out = 0; out < OutputWidth; ++out) {
            output[out] += row[out] * value;
        }
    }
}

void dense_transposed_dynamic(const float* LEO_CORE_RESTRICT input,
                              std::size_t input_width,
                              const float* LEO_CORE_RESTRICT weights_t,
                              const float* LEO_CORE_RESTRICT bias,
                              std::size_t output_width,
                              float* LEO_CORE_RESTRICT output,
                              const float* LEO_CORE_RESTRICT extra = nullptr) {
    if (bias != nullptr && extra != nullptr) {
        for (std::size_t out = 0; out < output_width; ++out) {
            output[out] = bias[out] + extra[out];
        }
    } else if (bias != nullptr) {
        for (std::size_t out = 0; out < output_width; ++out) {
            output[out] = bias[out];
        }
    } else if (extra != nullptr) {
        for (std::size_t out = 0; out < output_width; ++out) {
            output[out] = extra[out];
        }
    } else {
        for (std::size_t out = 0; out < output_width; ++out) {
            output[out] = 0.0F;
        }
    }
    for (std::size_t in = 0; in < input_width; ++in) {
        const float value = input[in];
        const float* row = weights_t + in * output_width;
        for (std::size_t out = 0; out < output_width; ++out) {
            output[out] += row[out] * value;
        }
    }
}

void relu(float* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < 0.0F) {
            values[i] = 0.0F;
        }
    }
}

float leaky_relu(float value) {
    return value >= 0.0F ? value : 0.2F * value;
}

bool binary(float value) {
    return value == 0.0F || value == 1.0F;
}

Action stochastic_action(const QValues& logits, const ActionMask& legal,
                         std::mt19937_64& prng) {
    bool found = false;
    double maximum = -std::numeric_limits<double>::infinity();
    for (std::size_t action_index = 0; action_index < logits.size();
         ++action_index) {
        if (!std::isfinite(logits[action_index])) {
            contract_error("inference logits must be finite");
        }
        if (!legal[action_index]) {
            continue;
        }
        found = true;
        maximum = std::max(maximum, static_cast<double>(logits[action_index]));
    }
    if (!found) {
        contract_error("at least one action must be legal");
    }

    std::array<double, 5> probabilities{};
    double denominator = 0.0;
    for (std::size_t action_index = 0; action_index < logits.size();
         ++action_index) {
        if (!legal[action_index]) {
            continue;
        }
        probabilities[action_index] =
            std::exp(static_cast<double>(logits[action_index]) - maximum);
        denominator += probabilities[action_index];
    }
    if (!std::isfinite(denominator) || denominator <= 0.0) {
        contract_error("inference softmax normalization failed");
    }

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const double target = unit(prng) * denominator;
    double cumulative = 0.0;
    std::size_t last_legal = 0;
    for (std::size_t action_index = 0; action_index < logits.size();
         ++action_index) {
        if (!legal[action_index]) {
            continue;
        }
        last_legal = action_index;
        cumulative += probabilities[action_index];
        if (target < cumulative) {
            return static_cast<Action>(action_index);
        }
    }
    return static_cast<Action>(last_legal);
}

QValues mlp_forward(std::span<const float> input, const float* parameters,
                    const ModelConfig& config,
                    std::span<float> first, std::span<float> second) {
    const std::size_t input_width = observation_width(config.observation);
    std::size_t offset = 0;
    dense(input, input_width, parameters + offset,
          parameters + offset + config.hidden1 * input_width, config.hidden1,
          first.data());
    offset += config.hidden1 * input_width + config.hidden1;
    relu(first.data(), config.hidden1);
    dense(first.first(config.hidden1), config.hidden1, parameters + offset,
          parameters + offset + config.hidden2 * config.hidden1, config.hidden2,
          second.data());
    offset += config.hidden2 * config.hidden1 + config.hidden2;
    relu(second.data(), config.hidden2);
    QValues result{};
    dense(second.first(config.hidden2), config.hidden2, parameters + offset,
          parameters + offset + QValues{}.size() * config.hidden2,
          QValues{}.size(), result.data());
    return result;
}

constexpr std::size_t edge_child_weights =
    edge_child_hidden * (edge_child_features + 1);

void deterministic_edge_mean(const float* hidden_rows, std::size_t hidden_width,
                             const std::array<bool, 4>& valid,
                             std::size_t valid_edges, float* mean_out) {
    std::array<float, 4> samples{};
    for (std::size_t i = 0; i < hidden_width; ++i) {
        std::size_t sample_count = 0;
        for (std::size_t edge = 0; edge < 4; ++edge) {
            if (valid[edge]) {
                samples[sample_count++] = hidden_rows[edge * hidden_width + i];
            }
        }
        std::sort(samples.begin(), samples.begin() + sample_count);
        double sum = 0.0;
        for (std::size_t j = 0; j < sample_count; ++j) {
            sum += static_cast<double>(samples[j]);
        }
        mean_out[i] = static_cast<float>(sum / static_cast<double>(valid_edges));
    }
}

template <std::size_t OutputWidth>
std::array<std::array<float, OutputWidth>, 4> edge_tree_forward_edges(
    std::span<const float> input, const float* parameters,
    const ModelConfig& config, std::span<float> first,
    std::span<float> second, std::span<float> mean_scratch, float* gate,
    const ActionMask* legal) {
    std::array<std::array<float, OutputWidth>, 4> result{};
    const std::size_t parent_count = config.parent_width();
    const std::size_t first_input =
        parent_count + (config.edge_two_hop ? edge_child_hidden : 0U);
    const std::size_t second_input =
        config.siblings() ? 2U * config.hidden1 : config.hidden1;
    const float* mlp = parameters + (config.edge_two_hop ? edge_child_weights : 0);
    const float* w1 = mlp;
    const float* b1 = w1 + first_input * config.hidden1;
    const float* w2 = b1 + config.hidden1;
    const float* b2 = w2 + second_input * config.hidden2;
    const float* w3 = b2 + config.hidden2;
    const float* b3 = w3 + OutputWidth * config.hidden2;
    const std::size_t row_width = input.size() / 4U;

    const auto encode = [&](std::span<const float> row, float* out) {
        std::array<float, 29 + edge_child_hidden>
            features{};
        std::copy_n(row.begin(), parent_count, features.begin());
        if (config.edge_two_hop) {
            for (std::size_t i = 0; i < edge_children; ++i) {
                const auto child = row.subspan(
                    parent_count + i * edge_child_features, edge_child_features);
                if (child[0] == 0.0F) {
                    continue;
                }
                std::array<float, edge_child_hidden> encoded{};
                dense(child, edge_child_features, parameters,
                      parameters + edge_child_hidden * edge_child_features,
                      edge_child_hidden, encoded.data());
                for (std::size_t h = 0; h < edge_child_hidden; ++h) {
                    auto& best = features[parent_count + h];
                    best = std::max(best, encoded[h]);
                }
            }
        }
        dense(std::span<const float>(features.data(), first_input), first_input,
              w1, b1, config.hidden1, out);
        relu(out, config.hidden1);
    };

    const auto score_hidden = [&](const float* hidden, const float* mean,
                                  float* score_out) {
        if (!config.siblings()) {
            dense(std::span<const float>(hidden, config.hidden1), config.hidden1,
                  w2, b2, config.hidden2, second.data());
            relu(second.data(), config.hidden2);
            dense(second.first(config.hidden2), config.hidden2, w3, b3,
                  OutputWidth,
                  score_out);
            return;
        }
        const std::size_t hidden_width = config.hidden1;
        std::size_t out_index = 0;
        for (; out_index + 4U <= config.hidden2; out_index += 4U) {
            const float* r0 = w2 + (out_index + 0U) * second_input;
            const float* r1 = w2 + (out_index + 1U) * second_input;
            const float* r2 = w2 + (out_index + 2U) * second_input;
            const float* r3 = w2 + (out_index + 3U) * second_input;
            float s0 = b2[out_index + 0U];
            float s1 = b2[out_index + 1U];
            float s2 = b2[out_index + 2U];
            float s3 = b2[out_index + 3U];
            // Keep the per-output feature accumulation order unchanged so
            // sibling-edge permutations remain bit-identical.
            for (std::size_t i = 0; i < hidden_width; ++i) {
                const float xv = hidden[i];
                s0 += r0[i] * xv;
                s1 += r1[i] * xv;
                s2 += r2[i] * xv;
                s3 += r3[i] * xv;
            }
            for (std::size_t i = 0; i < hidden_width; ++i) {
                const float dv = hidden[i] - mean[i];
                s0 += r0[hidden_width + i] * dv;
                s1 += r1[hidden_width + i] * dv;
                s2 += r2[hidden_width + i] * dv;
                s3 += r3[hidden_width + i] * dv;
            }
            second[out_index + 0U] = std::max(0.0F, s0);
            second[out_index + 1U] = std::max(0.0F, s1);
            second[out_index + 2U] = std::max(0.0F, s2);
            second[out_index + 3U] = std::max(0.0F, s3);
        }
        for (; out_index < config.hidden2; ++out_index) {
            float sum = b2[out_index];
            const float* row = w2 + out_index * second_input;
            for (std::size_t i = 0; i < hidden_width; ++i) {
                sum += row[i] * hidden[i];
            }
            for (std::size_t i = 0; i < hidden_width; ++i) {
                sum += row[hidden_width + i] * (hidden[i] - mean[i]);
            }
            second[out_index] = std::max(0.0F, sum);
        }
        dense(second.first(config.hidden2), config.hidden2, w3, b3,
              OutputWidth, score_out);
    };

    if (config.best() || config.edge_prior_gating) {
        // Cache the four post-ReLU embeddings. Zero is neutral for max.
        const std::size_t h = config.hidden1;
        auto context = mean_scratch.first(h);
        auto rows = mean_scratch.subspan(h);
        std::array<bool, 4> valid{};
        std::size_t count = 0;
        std::fill(context.begin(), context.end(), 0.0F);
        for (std::size_t e = 0; e < 4; ++e) {
            auto row = input.subspan(e * row_width, row_width);
            if (!row[0] || (legal && !(*legal)[e + 1])) continue;
            valid[e] = true;
            ++count;
            encode(row, rows.data() + e * h);
            for (std::size_t i = 0; i < h; ++i) {
                context[i] = std::max(context[i], rows[e * h + i]);
            }
        }
        if (config.edge_prior_gating && gate) {
            const float* weights = b3 + OutputWidth;
            float logit = weights[h];
            for (std::size_t i = 0; i < h; ++i) logit += weights[i] * context[i];
            *gate = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(logit))));
        }
        if (!count) return result;
        if (config.siblings() && !config.best()) {
            deterministic_edge_mean(rows.data(), h, valid, count, context.data());
        }
        for (std::size_t e = 0; e < 4; ++e) {
            if (!valid[e]) continue;
            const float* hidden = rows.data() + e * h;
            if (config.best()) {
                std::fill(context.begin(), context.end(), 0.0F);
                if (count == 1) std::copy_n(hidden, h, context.begin());
                for (std::size_t j = 0; j < 4; ++j) {
                    if (!valid[j] || j == e) continue;
                    for (std::size_t i = 0; i < h; ++i) {
                        context[i] = std::max(context[i], rows[j * h + i]);
                    }
                }
            }
            score_hidden(hidden, context.data(), result[e].data());
        }
        return result;
    }

    if (!config.siblings()) {
        for (std::size_t edge = 0; edge < 4; ++edge) {
            const auto row = input.subspan(edge * row_width, row_width);
            if (row[0] == 0.0F || (config.v2() && legal && !(*legal)[edge + 1])) {
                continue;
            }
            encode(row, first.data());
            score_hidden(first.data(), nullptr, result[edge].data());
        }
        return result;
    }

    if (mean_scratch.size() != config.hidden1) {
        contract_error("edge sibling scratch has the wrong size");
    }
    const std::size_t hidden_width = config.hidden1;
    constexpr std::size_t stack_hidden_limit = 256;
    std::array<float, 4 * stack_hidden_limit> stack_hidden;
    std::vector<float> heap_hidden;
    float* hidden_rows = stack_hidden.data();
    if (hidden_width > stack_hidden_limit) {
        heap_hidden.resize(4U * hidden_width);
        hidden_rows = heap_hidden.data();
    }
    std::array<bool, 4> valid{};
    std::size_t valid_edges = 0;
    for (std::size_t edge = 0; edge < 4; ++edge) {
        const auto row = input.subspan(edge * row_width, row_width);
        if (row[0] == 0.0F || (config.v2() && legal && !(*legal)[edge + 1])) {
            continue;
        }
        valid[edge] = true;
        ++valid_edges;
        encode(row, hidden_rows + edge * hidden_width);
    }
    if (valid_edges == 0) {
        return result;
    }
    // Accumulate each coordinate from a permutation-independent order: slot
    // order would make floating-point mean rounding depend on edge placement.
    deterministic_edge_mean(hidden_rows, hidden_width, valid, valid_edges,
                            mean_scratch.data());
    for (std::size_t edge = 0; edge < 4; ++edge) {
        if (!valid[edge]) {
            continue;
        }
        score_hidden(hidden_rows + edge * hidden_width, mean_scratch.data(),
                     result[edge].data());
    }
    return result;
}

QValues edge_tree_forward(std::span<const float> input, const float* parameters,
                          const ModelConfig& config,
                          std::span<float> first, std::span<float> second,
                          std::span<float> mean_scratch, float* gate,
                          const ActionMask* legal) {
    const auto edges = edge_tree_forward_edges<1>(
        input, parameters, config, first, second, mean_scratch, gate, legal);
    QValues result{};
    for (std::size_t edge = 0; edge < 4; ++edge) {
        result[edge + 1] = edges[edge][0];
    }
    return result;
}

SdsrlLogits edge_tree_forward_distributional(
    std::span<const float> input, const float* parameters,
    const ModelConfig& config, std::span<float> first,
    std::span<float> second, std::span<float> mean_scratch, float* gate,
    const ActionMask* legal) {
    const auto edges = edge_tree_forward_edges<17>(
        input, parameters, config, first, second, mean_scratch, gate, legal);
    SdsrlLogits result{};
    for (std::size_t edge = 0; edge < 4; ++edge) {
        result[edge + 1] = edges[edge];
    }
    return result;
}

void pack_gat_weights(const float* weights, float* packed,
                      const ModelConfig& config) {
    const std::size_t hidden = config.gat_hidden;
    const std::size_t heads = config.gat_heads;
    const std::size_t depth = hidden / heads;
    const float* node_weights = weights;
    float* node_weights_t = packed;
    for (std::size_t out = 0; out < hidden; ++out) {
        const float* row = node_weights + out * graph_features;
        for (std::size_t in = 0; in < graph_features; ++in) {
            node_weights_t[in * hidden + out] = row[in];
        }
    }
    std::size_t raw_offset = graph_features * hidden;
    std::size_t packed_offset = raw_offset;
    std::copy_n(weights + raw_offset, hidden, packed + packed_offset);
    raw_offset += hidden;
    packed_offset += hidden;
    for (std::uint32_t layer = 0; layer < config.gat_layers; ++layer) {
        const float* head_weights = weights + raw_offset;
        raw_offset += heads * depth * hidden;
        float* head_weights_t = packed + packed_offset;
        packed_offset += heads * depth * hidden;
        for (std::size_t head = 0; head < heads; ++head) {
            for (std::size_t d = 0; d < depth; ++d) {
                const float* row = head_weights + (head * depth + d) * hidden;
                float* column = head_weights_t + head * hidden * depth + d;
                for (std::size_t in = 0; in < hidden; ++in) {
                    column[in * depth] = row[in];
                }
            }
        }
        std::copy_n(weights + raw_offset, hidden, packed + packed_offset);
        raw_offset += hidden;
        packed_offset += hidden;
        std::copy_n(weights + raw_offset, hidden, packed + packed_offset);
        raw_offset += hidden;
        packed_offset += hidden;
        const float* self_weights = weights + raw_offset;
        raw_offset += hidden * hidden;
        float* self_weights_t = packed + packed_offset;
        packed_offset += hidden * hidden;
        for (std::size_t out = 0; out < hidden; ++out) {
            const float* row = self_weights + out * hidden;
            for (std::size_t in = 0; in < hidden; ++in) {
                self_weights_t[in * hidden + out] = row[in];
            }
        }
        std::copy_n(weights + raw_offset, hidden, packed + packed_offset);
        raw_offset += hidden;
        packed_offset += hidden;
    }
    const std::size_t pooled_width = 4 * hidden + observation_tail;
    const std::size_t hidden1 = config.hidden1;
    const std::size_t hidden2 = config.hidden2;
    const float* w1 = weights + raw_offset;
    raw_offset += hidden1 * pooled_width;
    float* w1_t = packed + packed_offset;
    packed_offset += hidden1 * pooled_width;
    for (std::size_t out = 0; out < hidden1; ++out) {
        const float* row = w1 + out * pooled_width;
        for (std::size_t in = 0; in < pooled_width; ++in) {
            w1_t[in * hidden1 + out] = row[in];
        }
    }
    std::copy_n(weights + raw_offset, hidden1, packed + packed_offset);
    raw_offset += hidden1;
    packed_offset += hidden1;
    const float* w2 = weights + raw_offset;
    raw_offset += hidden2 * hidden1;
    float* w2_t = packed + packed_offset;
    packed_offset += hidden2 * hidden1;
    for (std::size_t out = 0; out < hidden2; ++out) {
        const float* row = w2 + out * hidden1;
        for (std::size_t in = 0; in < hidden1; ++in) {
            w2_t[in * hidden2 + out] = row[in];
        }
    }
    std::copy_n(weights + raw_offset, hidden2, packed + packed_offset);
    raw_offset += hidden2;
    packed_offset += hidden2;
    const float* w3 = weights + raw_offset;
    raw_offset += QValues{}.size() * hidden2;
    float* w3_t = packed + packed_offset;
    packed_offset += QValues{}.size() * hidden2;
    for (std::size_t out = 0; out < QValues{}.size(); ++out) {
        const float* row = w3 + out * hidden2;
        for (std::size_t in = 0; in < hidden2; ++in) {
            w3_t[in * QValues{}.size() + out] = row[in];
        }
    }
    std::copy_n(weights + raw_offset, QValues{}.size(), packed + packed_offset);
}

struct GatGraph {
    std::array<std::size_t, graph_nodes> valid_nodes{};
    std::size_t valid_count{};
    std::array<std::array<std::uint8_t, graph_nodes>, graph_nodes> in_edges{};
    std::array<std::uint8_t, graph_nodes> in_degree{};
    std::array<std::array<std::uint8_t, graph_nodes>, 4> readout_nodes{};
    std::array<std::uint8_t, 4> readout_count{};
};

void parse_gat_graph(const float* input, GatGraph& graph) {
    const float* nodes = input;
    const float* adjacency = input + graph_adjacency_offset;
    const float* readout = input + graph_readout_offset;
    // Compact active rows even when the external mask has holes after padding.
    // All computation below walks only this prefix.
    for (std::size_t node = 0; node < graph_nodes; ++node) {
        const float valid = nodes[node * graph_features + graph_valid_feature];
        if (!binary(valid)) {
            contract_error("GAT valid-node flag must be binary");
        }
        if (valid != 0.0F) {
            graph.valid_nodes[graph.valid_count++] = node;
        }
    }
    // Keep the v1 contract checks for every diagonal and every readout entry,
    // including padded rows. Off-diagonal padding is never inspected.
    for (std::size_t node = 0; node < graph_nodes; ++node) {
        const float value = adjacency[node * graph_nodes + node];
        if (!binary(value)) {
            contract_error("GAT adjacency must be binary");
        }
    }
    for (std::size_t dst_index = 0; dst_index < graph.valid_count; ++dst_index) {
        const std::size_t dst = graph.valid_nodes[dst_index];
        const float* row = adjacency + dst * graph_nodes;
        std::uint8_t degree = 0;
        for (std::size_t src_index = 0; src_index < graph.valid_count; ++src_index) {
            const std::size_t src = graph.valid_nodes[src_index];
            const float value = row[src];
            if (dst != src && !binary(value)) {
                contract_error("GAT adjacency must be binary");
            }
            if (value != 0.0F) {
                graph.in_edges[dst][degree++] = static_cast<std::uint8_t>(src);
            }
        }
        graph.in_degree[dst] = degree;
    }
    for (std::size_t dir = 0; dir < 4; ++dir) {
        const float* row = readout + dir * graph_nodes;
        for (std::size_t node = 0; node < graph_nodes; ++node) {
            if (!binary(row[node])) {
                contract_error("GAT readout must be binary");
            }
        }
        std::uint8_t count = 0;
        for (std::size_t node_index = 0; node_index < graph.valid_count; ++node_index) {
            const std::size_t node = graph.valid_nodes[node_index];
            if (row[node] != 0.0F) {
                graph.readout_nodes[dir][count++] = static_cast<std::uint8_t>(node);
            }
        }
        graph.readout_count[dir] = count;
    }
}

template <std::size_t Heads, std::size_t Depth>
void aggregate_gat_messages_fixed(const GatGraph& graph,
                                  const float* node_projected,
                                  const float* src_scores,
                                  const float* dst_scores, float* message) {
    constexpr std::size_t hidden = Heads * Depth;
    for (std::size_t dst_index = 0; dst_index < graph.valid_count; ++dst_index) {
        const std::size_t dst = graph.valid_nodes[dst_index];
        float* node_message = message + dst * hidden;
        const std::uint8_t degree = graph.in_degree[dst];
        if (degree == 0) {
            std::fill_n(node_message, hidden, 0.0F);
            continue;
        }
        const std::uint8_t* neighbors = graph.in_edges[dst].data();
        for (std::size_t head = 0; head < Heads; ++head) {
            const float d_score = dst_scores[head * graph_nodes + dst];
            const float* head_src_scores = src_scores + head * graph_nodes;
            std::array<float, graph_nodes> edge_weights{};
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t edge = 0; edge < degree; ++edge) {
                const float logit = leaky_relu(
                    d_score + head_src_scores[neighbors[edge]]);
                edge_weights[edge] = logit;
                maximum = std::max(maximum, logit);
            }
            float denominator = 0.0F;
            for (std::size_t edge = 0; edge < degree; ++edge) {
                const float weight = std::exp(edge_weights[edge] - maximum);
                edge_weights[edge] = weight;
                denominator += weight;
            }
            if (!std::isfinite(denominator) || denominator <= 0.0F) {
                contract_error("GAT attention normalization failed");
            }
            const float inverse = 1.0F / denominator;
            float* head_message = node_message + head * Depth;
            std::fill_n(head_message, Depth, 0.0F);
            const float* head_projected =
                node_projected + head * graph_nodes * Depth;
            for (std::size_t edge = 0; edge < degree; ++edge) {
                accumulate_scaled(
                    head_message,
                    head_projected +
                        static_cast<std::size_t>(neighbors[edge]) * Depth,
                    edge_weights[edge] * inverse, Depth);
            }
        }
    }
}

void aggregate_gat_messages_dynamic(const GatGraph& graph,
                                    const float* node_projected,
                                    const float* src_scores,
                                    const float* dst_scores, std::size_t hidden,
                                    std::size_t heads, std::size_t depth,
                                    float* message) {
    for (std::size_t dst_index = 0; dst_index < graph.valid_count; ++dst_index) {
        const std::size_t dst = graph.valid_nodes[dst_index];
        float* node_message = message + dst * hidden;
        const std::uint8_t degree = graph.in_degree[dst];
        if (degree == 0) {
            std::fill_n(node_message, hidden, 0.0F);
            continue;
        }
        const std::uint8_t* neighbors = graph.in_edges[dst].data();
        for (std::size_t head = 0; head < heads; ++head) {
            const float d_score = dst_scores[head * graph_nodes + dst];
            const float* head_src_scores = src_scores + head * graph_nodes;
            std::array<float, graph_nodes> edge_weights{};
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t edge = 0; edge < degree; ++edge) {
                const float logit = leaky_relu(
                    d_score + head_src_scores[neighbors[edge]]);
                edge_weights[edge] = logit;
                maximum = std::max(maximum, logit);
            }
            float denominator = 0.0F;
            for (std::size_t edge = 0; edge < degree; ++edge) {
                const float weight = std::exp(edge_weights[edge] - maximum);
                edge_weights[edge] = weight;
                denominator += weight;
            }
            if (!std::isfinite(denominator) || denominator <= 0.0F) {
                contract_error("GAT attention normalization failed");
            }
            const float inverse = 1.0F / denominator;
            float* head_message = node_message + head * depth;
            std::fill_n(head_message, depth, 0.0F);
            const float* head_projected =
                node_projected + head * graph_nodes * depth;
            for (std::size_t edge = 0; edge < degree; ++edge) {
                accumulate_scaled(
                    head_message,
                    head_projected +
                        static_cast<std::size_t>(neighbors[edge]) * depth,
                    edge_weights[edge] * inverse, depth);
            }
        }
    }
}

void pool_gat_readout(const GatGraph& graph, const float* hidden_rows,
                      std::size_t hidden, float* pooled, const float* tail) {
    for (std::size_t dir = 0; dir < 4; ++dir) {
        float* out_dir = pooled + dir * hidden;
        std::fill_n(out_dir, hidden, 0.0F);
        const std::uint8_t count = graph.readout_count[dir];
        if (count == 0) {
            continue;
        }
        for (std::size_t i = 0; i < count; ++i) {
            accumulate_vector(
                out_dir,
                hidden_rows +
                    static_cast<std::size_t>(graph.readout_nodes[dir][i]) * hidden,
                hidden);
        }
        const float denom = static_cast<float>(count);
        for (std::size_t feature = 0; feature < hidden; ++feature) {
            out_dir[feature] /= denom;
        }
    }
    std::copy_n(tail, observation_tail, pooled + 4 * hidden);
}

QValues gat_mlp_readout(const float* pooled, std::size_t pooled_width,
                        const float* packed, const ModelConfig& config,
                        std::span<float> first, std::span<float> second) {
    const std::size_t hidden1 = config.hidden1;
    const std::size_t hidden2 = config.hidden2;
    const float* w1 = packed;
    const float* b1 = w1 + pooled_width * hidden1;
    const float* w2 = b1 + hidden1;
    const float* b2 = w2 + hidden1 * hidden2;
    const float* w3 = b2 + hidden2;
    const float* b3 = w3 + hidden2 * QValues{}.size();
    dense_transposed_dynamic(pooled, pooled_width, w1, b1, hidden1, first.data());
    relu(first.data(), hidden1);
    dense_transposed_dynamic(first.data(), hidden1, w2, b2, hidden2, second.data());
    relu(second.data(), hidden2);
    QValues result{};
    dense_transposed_dynamic(second.data(), hidden2, w3, b3, QValues{}.size(),
                             result.data());
    return result;
}

template <std::size_t Hidden, std::size_t Heads>
QValues gat_forward_fixed(std::span<const float> input, const float* packed,
                          const ModelConfig& config, const ScratchLayout& layout,
                          std::span<float> scratch, std::span<float> first,
                          std::span<float> second) {
    static_assert(Hidden % Heads == 0);
    constexpr std::size_t hidden = Hidden;
    constexpr std::size_t heads = Heads;
    constexpr std::size_t depth = Hidden / Heads;
    GatGraph graph;
    parse_gat_graph(input.data(), graph);

    float* node_h = scratch.data() + layout.node_h;
    float* node_projected = scratch.data() + layout.node_projected;
    float* src_scores = scratch.data() + layout.src_scores;
    float* dst_scores = scratch.data() + layout.dst_scores;
    float* message = scratch.data() + layout.message;
    float* pooled = scratch.data() + layout.pooled;
    const float* nodes = input.data();
    const float* tail = input.data() + graph_tail_offset;

    const float* node_weights_t = packed;
    const float* node_bias = node_weights_t + graph_features * hidden;
    const float* packed_cursor = node_bias + hidden;
    for (std::size_t node_index = 0; node_index < graph.valid_count; ++node_index) {
        const std::size_t node = graph.valid_nodes[node_index];
        float* out_row = node_h + node * hidden;
        dense_transposed_fixed<hidden>(nodes + node * graph_features, graph_features,
                                       node_weights_t, node_bias, out_row);
        for (std::size_t out = 0; out < hidden; ++out) {
            out_row[out] = std::max(0.0F, out_row[out]);
        }
    }
    for (std::uint32_t layer = 0; layer < config.gat_layers; ++layer) {
        const float* head_weights = packed_cursor;
        packed_cursor += heads * depth * hidden;
        const float* attention_src = packed_cursor;
        packed_cursor += hidden;
        const float* attention_dst = packed_cursor;
        packed_cursor += hidden;
        const float* self_weights = packed_cursor;
        packed_cursor += hidden * hidden;
        const float* self_bias = packed_cursor;
        packed_cursor += hidden;

        for (std::size_t node_index = 0; node_index < graph.valid_count; ++node_index) {
            const std::size_t node = graph.valid_nodes[node_index];
            const float* source = node_h + node * hidden;
            for (std::size_t head = 0; head < heads; ++head) {
                const float* src_weights = attention_src + head * depth;
                const float* dst_weights = attention_dst + head * depth;
                float* projected =
                    node_projected + (head * graph_nodes + node) * depth;
                dense_transposed_fixed<depth>(
                    source, hidden, head_weights + head * hidden * depth, nullptr,
                    projected);
                float s_score = 0.0F;
                float d_score = 0.0F;
                for (std::size_t d = 0; d < depth; ++d) {
                    const float sum = projected[d];
                    s_score += sum * src_weights[d];
                    d_score += sum * dst_weights[d];
                }
                src_scores[head * graph_nodes + node] = s_score;
                dst_scores[head * graph_nodes + node] = d_score;
            }
        }

        aggregate_gat_messages_fixed<Heads, Hidden / Heads>(
            graph, node_projected, src_scores, dst_scores, message);

        for (std::size_t dst_index = 0; dst_index < graph.valid_count; ++dst_index) {
            const std::size_t dst = graph.valid_nodes[dst_index];
            const float* current = node_h + dst * hidden;
            const float* msg = message + dst * hidden;
            float* output = node_projected + dst * hidden;
            dense_transposed_fixed<hidden>(current, hidden, self_weights, self_bias,
                                           output, msg);
            for (std::size_t out = 0; out < hidden; ++out) {
                float value = std::max(0.0F, output[out]);
                if (layer > 0) {
                    value += current[out];
                }
                output[out] = value;
            }
        }
        std::swap(node_h, node_projected);
    }
    pool_gat_readout(graph, node_h, hidden, pooled, tail);
    constexpr std::size_t pooled_width = 4 * hidden + observation_tail;
    return gat_mlp_readout(pooled, pooled_width, packed_cursor, config, first,
                           second);
}

QValues gat_forward_generic(std::span<const float> input, const float* packed,
                            const ModelConfig& config, const ScratchLayout& layout,
                            std::span<float> scratch, std::span<float> first,
                            std::span<float> second) {
    const std::size_t hidden = config.gat_hidden;
    const std::size_t heads = config.gat_heads;
    const std::size_t depth = hidden / heads;
    GatGraph graph;
    parse_gat_graph(input.data(), graph);

    float* node_h = scratch.data() + layout.node_h;
    float* node_projected = scratch.data() + layout.node_projected;
    float* src_scores = scratch.data() + layout.src_scores;
    float* dst_scores = scratch.data() + layout.dst_scores;
    float* message = scratch.data() + layout.message;
    float* pooled = scratch.data() + layout.pooled;
    const float* nodes = input.data();
    const float* tail = input.data() + graph_tail_offset;

    const float* node_weights_t = packed;
    const float* node_bias = node_weights_t + graph_features * hidden;
    const float* packed_cursor = node_bias + hidden;
    for (std::size_t node_index = 0; node_index < graph.valid_count; ++node_index) {
        const std::size_t node = graph.valid_nodes[node_index];
        float* out_row = node_h + node * hidden;
        dense_transposed_dynamic(nodes + node * graph_features, graph_features,
                                 node_weights_t, node_bias, hidden, out_row);
        for (std::size_t out = 0; out < hidden; ++out) {
            out_row[out] = std::max(0.0F, out_row[out]);
        }
    }
    for (std::uint32_t layer = 0; layer < config.gat_layers; ++layer) {
        const float* head_weights = packed_cursor;
        packed_cursor += heads * depth * hidden;
        const float* attention_src = packed_cursor;
        packed_cursor += hidden;
        const float* attention_dst = packed_cursor;
        packed_cursor += hidden;
        const float* self_weights = packed_cursor;
        packed_cursor += hidden * hidden;
        const float* self_bias = packed_cursor;
        packed_cursor += hidden;

        for (std::size_t node_index = 0; node_index < graph.valid_count; ++node_index) {
            const std::size_t node = graph.valid_nodes[node_index];
            const float* source = node_h + node * hidden;
            for (std::size_t head = 0; head < heads; ++head) {
                const float* src_weights = attention_src + head * depth;
                const float* dst_weights = attention_dst + head * depth;
                float* projected =
                    node_projected + (head * graph_nodes + node) * depth;
                dense_transposed_dynamic(source, hidden,
                                         head_weights + head * hidden * depth,
                                         nullptr, depth, projected);
                float s_score = 0.0F;
                float d_score = 0.0F;
                for (std::size_t d = 0; d < depth; ++d) {
                    const float sum = projected[d];
                    s_score += sum * src_weights[d];
                    d_score += sum * dst_weights[d];
                }
                src_scores[head * graph_nodes + node] = s_score;
                dst_scores[head * graph_nodes + node] = d_score;
            }
        }

        aggregate_gat_messages_dynamic(graph, node_projected, src_scores,
                                       dst_scores, hidden, heads, depth,
                                       message);

        for (std::size_t dst_index = 0; dst_index < graph.valid_count; ++dst_index) {
            const std::size_t dst = graph.valid_nodes[dst_index];
            const float* current = node_h + dst * hidden;
            const float* msg = message + dst * hidden;
            float* output = node_projected + dst * hidden;
            dense_transposed_dynamic(current, hidden, self_weights, self_bias,
                                     hidden, output, msg);
            for (std::size_t out = 0; out < hidden; ++out) {
                float value = std::max(0.0F, output[out]);
                if (layer > 0) {
                    value += current[out];
                }
                output[out] = value;
            }
        }
        std::swap(node_h, node_projected);
    }
    pool_gat_readout(graph, node_h, hidden, pooled, tail);
    const std::size_t pooled_width = 4 * hidden + observation_tail;
    return gat_mlp_readout(pooled, pooled_width, packed_cursor, config, first,
                           second);
}

QValues gat_forward(std::span<const float> input, const float* packed,
                    const ModelConfig& config, const ScratchLayout& layout,
                    std::span<float> scratch, std::span<float> first,
                    std::span<float> second) {
    if (config.gat_hidden == 32 && config.gat_heads == 4) {
        return gat_forward_fixed<32, 4>(input, packed, config, layout, scratch,
                                        first, second);
    }
    return gat_forward_generic(input, packed, config, layout, scratch, first,
                               second);
}

} // namespace

SdsrlPmf sdsrl_softmax(std::span<const float> logits) {
    if (logits.size() != sdsrl_atoms) {
        contract_error("sdsrl_softmax expects 17 logits");
    }
    double maximum = -std::numeric_limits<double>::infinity();
    for (const float value : logits) {
        if (!std::isfinite(value)) {
            contract_error("sdsrl logits must be finite");
        }
        maximum = std::max(maximum, static_cast<double>(value));
    }
    SdsrlPmf pmf{};
    double denominator = 0.0;
    for (std::size_t i = 0; i < sdsrl_atoms; ++i) {
        pmf[i] = std::exp(static_cast<double>(logits[i]) - maximum);
        denominator += pmf[i];
    }
    if (!std::isfinite(denominator) || denominator <= 0.0) {
        contract_error("sdsrl softmax normalization failed");
    }
    for (double& value : pmf) {
        value /= denominator;
    }
    return pmf;
}

double sdsrl_conditional_upper_cvar(std::span<const double> delivery_masses,
                                    double alpha) {
    if (delivery_masses.size() != sdsrl_latency_bins) {
        contract_error("conditional upper CVaR expects 16 delivery masses");
    }
    if (!std::isfinite(alpha) || alpha <= 0.0 || alpha > 1.0) {
        contract_error("invalid sdsrl cvar alpha");
    }
    double delivered = 0.0;
    for (const double mass : delivery_masses) {
        if (!std::isfinite(mass) || mass < 0.0) {
            contract_error("invalid sdsrl delivery mass");
        }
        delivered += mass;
    }
    if (delivered <= 1e-8) {
        return 0.0;
    }
    double remaining = alpha;
    double weighted = 0.0;
    for (std::size_t index = sdsrl_latency_bins; index-- > 0;) {
        if (remaining <= 0.0) {
            break;
        }
        const double mass = delivery_masses[index] / delivered;
        const double take = std::min(mass, remaining);
        weighted += take * sdsrl_bin_centers_s[index];
        remaining -= take;
    }
    return weighted / alpha;
}

double sdsrl_base_utility(const SdsrlPmf& pmf,
                          const SdsrlUtilityConfig& config) {
    validate_sdsrl_utility(config);
    for (const double mass : pmf) {
        if (!std::isfinite(mass) || mass < 0.0) {
            contract_error("invalid sdsrl PMF mass");
        }
    }
    if (config.utility_kind == "survival") {
        double utility = 0.0;
        for (std::size_t k = 0; k < sdsrl_latency_bins; ++k) {
            utility += pmf[k] *
                std::exp(-config.survival_kappa_per_s * sdsrl_bin_centers_s[k]);
        }
        return utility;
    }
    if (config.utility_kind == "deadline_tail") {
        double utility = 0.0;
        for (std::size_t k = 0; k < sdsrl_latency_bins; ++k) {
            const double z = std::max(0.0, sdsrl_bin_centers_s[k] - config.deadline_s)
                             / config.tail_tau_s;
            utility += pmf[k] * (1.0 / (1.0 + z * z));
        }
        return utility;
    }
    if (config.utility_kind == "deadline_hinge") {
        double utility = 0.0;
        for (std::size_t k = 0; k < sdsrl_latency_bins; ++k) {
            const double excess =
                std::max(0.0, sdsrl_bin_centers_s[k] - config.deadline_s);
            const double factor =
                1.0 - config.tail_lambda * excess / config.tail_tau_s;
            utility += pmf[k] * factor;
        }
        return utility;
    }
    double delivered = 0.0;
    for (std::size_t k = 0; k < sdsrl_latency_bins; ++k) {
        delivered += pmf[k];
    }
    if (delivered <= 1e-8) {
        return delivered;
    }
    const double cvar = sdsrl_conditional_upper_cvar(
        std::span<const double>(pmf.data(), sdsrl_latency_bins),
        config.cvar_alpha);
    return delivered - config.tail_lambda * cvar / config.tail_tau_s;
}

double sdsrl_overtake_probability(std::span<const double> candidate_pmf,
                                  bool has_prev, std::uint8_t prev_action,
                                  std::uint8_t candidate_action, double delta_s,
                                  std::span<const double> prev_pmf) {
    if (candidate_pmf.size() != sdsrl_atoms ||
        prev_pmf.size() != sdsrl_atoms) {
        contract_error("sdsrl overtaking expects two 17-atom PMFs");
    }
    if (!std::isfinite(delta_s)) {
        contract_error("sdsrl overtaking delta must be finite");
    }
    if (!has_prev || candidate_action == prev_action) {
        return 0.0;
    }
    for (std::size_t i = 0; i < sdsrl_atoms; ++i) {
        if (!std::isfinite(candidate_pmf[i]) || candidate_pmf[i] < 0.0 ||
            !std::isfinite(prev_pmf[i]) || prev_pmf[i] < 0.0) {
            contract_error("invalid sdsrl PMF mass in overtaking");
        }
    }
    const double delta = std::max(0.0, delta_s);
    // Reverse suffix sums over the previous delivery atoms only; the failure
    // atom at index 16 is deliberately excluded.
    std::array<double, sdsrl_atoms> suffix{};
    suffix[sdsrl_latency_bins] = 0.0;
    for (std::size_t j = sdsrl_latency_bins; j-- > 0;) {
        suffix[j] = suffix[j + 1] + prev_pmf[j];
    }
    double probability = 0.0;
    std::size_t first = 0;
    for (std::size_t k = 0; k < sdsrl_latency_bins; ++k) {
        const double threshold = sdsrl_bin_centers_s[k] + delta;
        while (first < sdsrl_latency_bins &&
               sdsrl_bin_centers_s[first] <= threshold) {
            ++first;
        }
        probability += candidate_pmf[k] * suffix[first];
    }
    return probability;
}

double sdsrl_overtake_probability(const SdsrlPmf& candidate_pmf,
                                  const SdsrlFlowContext& context,
                                  std::uint8_t candidate_action) {
    return sdsrl_overtake_probability(
        std::span<const double>(candidate_pmf.data(), sdsrl_atoms),
        context.has_prev, context.prev_action, candidate_action,
        context.delta_s,
        std::span<const double>(context.prev_pmf.data(), sdsrl_atoms));
}

std::size_t model_observation_width(const ModelConfig& config) {
    if (config.observation == ObservationKind::edge_tree) {
        return 4 * (config.parent_width() + edge_children * edge_child_features + 1);
    }
    return observation_width(config.observation);
}

std::size_t weights_per_agent(const ModelConfig& config) {
    validate_model(config);
    const std::size_t flat_input = model_observation_width(config);
    if (config.observation == ObservationKind::edge_tree) {
        const auto input = config.parent_width() +
            (config.edge_two_hop ? edge_child_hidden : 0U);
        const std::size_t second_input = config.siblings()
            ? 2U * config.hidden1 : config.hidden1;
        const std::size_t head_width = config.edge_head_width();
        std::size_t total = 0;
        total = checked_add(total,
                            checked_mul(config.hidden1, input, "weight size overflow"),
                            "weight size overflow");
        total = checked_add(total, config.hidden1, "weight size overflow");
        total = checked_add(
            total, checked_mul(config.hidden2, second_input, "weight size overflow"),
            "weight size overflow");
        total = checked_add(total, config.hidden2, "weight size overflow");
        total = checked_add(
            total, checked_mul(head_width, config.hidden2, "weight size overflow"),
            "weight size overflow");
        total = checked_add(total, head_width, "weight size overflow");
        if (config.edge_prior_gating) {
            total = checked_add(total, std::size_t{config.hidden1} + 1, "weight size overflow");
        }
        if (config.edge_two_hop) {
            total = checked_add(total, edge_child_weights, "weight size overflow");
        }
        return total;
    }
    if (config.observation != ObservationKind::gat) {
        return mlp_parameters(flat_input, config);
    }
    const std::size_t hidden = config.gat_hidden;
    const std::size_t heads = config.gat_heads;
    const std::size_t depth = hidden / heads;
    std::size_t total = 0;
    total = checked_add(total, graph_features * hidden, "weight size overflow");
    total = checked_add(total, hidden, "weight size overflow");
    for (std::uint32_t layer = 0; layer < config.gat_layers; ++layer) {
        total = checked_add(
            total,
            checked_mul(checked_mul(heads, depth, "weight size overflow"), hidden,
                        "weight size overflow"),
            "weight size overflow");
        total = checked_add(total, hidden, "weight size overflow");
        total = checked_add(total, hidden, "weight size overflow");
        total = checked_add(total, checked_mul(hidden, hidden, "weight size overflow"),
                            "weight size overflow");
        total = checked_add(total, hidden, "weight size overflow");
    }
    return checked_add(total, mlp_parameters(4 * hidden + observation_tail, config),
                       "weight size overflow");
}

InferenceEngine::InferenceEngine(ModelConfig config, std::uint32_t satellites)
    : config_(config), satellites_(satellites),
      stride_(weights_per_agent(config)),
      weights_(checked_mul(
                   stride_, config.scope == AgentScope::shared ? 1 : satellites,
                   "weight pool size overflow"),
               0.0F),
      scratch_(scratch_layout(config).total, 0.0F),
      packed_weights_(
          config.observation == ObservationKind::gat
              ? checked_mul(stride_,
                            config.scope == AgentScope::shared ? 1 : satellites,
                            "packed weight pool size overflow")
              : 0U,
          0.0F),
      initialized_(config.scope == AgentScope::shared ? 1 : satellites, 0) {
    if (satellites_ == 0) {
        contract_error("satellite count must be positive");
    }
}

void InferenceEngine::sync(std::span<const float> weights,
                           std::span<const SatId> sat_ids) {
    require_finite(weights, "weights must be finite");
    const auto pack_agent = [&](std::size_t agent) {
        if (config_.observation == ObservationKind::gat) {
            pack_gat_weights(weights_.data() + agent * stride_,
                             packed_weights_.data() + agent * stride_, config_);
        }
    };
    if (config_.scope == AgentScope::shared) {
        if (!sat_ids.empty()) {
            contract_error("shared weights do not accept satellite shards");
        }
        if (weights.size() != stride_) {
            contract_error("shared weight span has the wrong size");
        }
        std::copy(weights.begin(), weights.end(), weights_.begin());
        pack_agent(0);
        initialized_[0] = 1;
        return;
    }

    if (sat_ids.empty()) {
        const std::size_t expected =
            checked_mul(stride_, satellites_, "weight pool size overflow");
        if (weights.size() != expected) {
            contract_error("complete per-satellite weight span has the wrong size");
        }
        std::copy(weights.begin(), weights.end(), weights_.begin());
        std::fill(initialized_.begin(), initialized_.end(), 1);
        for (std::size_t agent = 0; agent < satellites_; ++agent) {
            pack_agent(agent);
        }
        return;
    }

    const std::size_t expected = checked_mul(stride_, sat_ids.size(),
                                             "weight shard size overflow");
    if (weights.size() != expected) {
        contract_error("partial weight span has the wrong size");
    }
    for (std::size_t i = 0; i < sat_ids.size(); ++i) {
        if (sat_ids[i].value >= satellites_) {
            contract_error("weight shard satellite id is out of range");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (sat_ids[j].value == sat_ids[i].value) {
                contract_error("weight shard satellite ids must be unique");
            }
        }
    }
    for (std::size_t i = 0; i < sat_ids.size(); ++i) {
        const std::size_t agent = sat_ids[i].value;
        std::copy_n(weights.data() + i * stride_, stride_,
                    weights_.data() + agent * stride_);
        pack_agent(agent);
        initialized_[agent] = 1;
    }
}

QValues InferenceEngine::forward(SatId sat, std::span<const float> input,
                                 float* gate, const ActionMask* legal) {
    if (config_.edge_terminal) contract_error("terminal model has no scalar Q");
    if (gate) *gate = 1.0F;
    if (sat.value >= satellites_) {
        contract_error("forward satellite id is out of range");
    }
    const std::size_t expected = model_observation_width(config_);
    if (input.size() != expected) {
        contract_error("observation span has the wrong size");
    }
    require_finite(input, "observation values must be finite");
    const std::size_t agent =
        config_.scope == AgentScope::shared ? 0 : std::size_t{sat.value};
    if (!initialized_[agent]) {
        contract_error("model shard is not initialized");
    }

    const ScratchLayout layout = scratch_layout(config_);
    const std::span<float> scratch(scratch_);
    const std::span<float> first =
        scratch.subspan(layout.mlp_first, config_.hidden1);
    const std::span<float> second =
        scratch.subspan(layout.mlp_second, config_.hidden2);
    const std::span<float> edge_mean = (config_.siblings() || config_.edge_prior_gating)
        ? scratch.subspan(layout.edge_mean, layout.mlp_first - layout.edge_mean)
        : std::span<float>{};
    const float* parameters = weights_.data() + agent * stride_;
    QValues result{};
    switch (config_.observation) {
    case ObservationKind::edge_tree:
        result = edge_tree_forward(input, parameters, config_, first, second,
                                   edge_mean, gate, legal);
        break;
    case ObservationKind::gat:
        result = gat_forward(input, packed_weights_.data() + agent * stride_,
                             config_, layout, scratch, first, second);
        break;
    default:
        result = mlp_forward(input, parameters, config_, first, second);
        break;
    }
    for (const float value : result) {
        if (!std::isfinite(value)) {
            contract_error("inference produced a non-finite Q value");
        }
    }
    return result;
}

TerminalLogits InferenceEngine::forward_terminal(
    SatId sat, std::span<const float> input, const ActionMask& legal) {
    if (!config_.edge_terminal || legal[0]) contract_error("invalid terminal forward");
    if (sat.value >= satellites_) {
        contract_error("forward satellite id is out of range");
    }
    const std::size_t expected = model_observation_width(config_);
    if (input.size() != expected) {
        contract_error("observation span has the wrong size");
    }
    require_finite(input, "observation values must be finite");
    const std::size_t agent =
        config_.scope == AgentScope::shared ? 0 : std::size_t{sat.value};
    if (!initialized_[agent]) {
        contract_error("model shard is not initialized");
    }

    const ScratchLayout layout = scratch_layout(config_);
    const std::span<float> scratch(scratch_);
    const std::span<float> first =
        scratch.subspan(layout.mlp_first, config_.hidden1);
    const std::span<float> second =
        scratch.subspan(layout.mlp_second, config_.hidden2);
    const std::span<float> edge_mean = (config_.siblings() || config_.edge_prior_gating)
        ? scratch.subspan(layout.edge_mean, layout.mlp_first - layout.edge_mean)
        : std::span<float>{};
    const float* parameters = weights_.data() + agent * stride_;
    const auto edges = edge_tree_forward_edges<36>(
        input, parameters, config_, first, second, edge_mean, nullptr, &legal);
    TerminalLogits result{};
    for (std::size_t i = 0; i < 4; ++i) {
        require_finite(edges[i], "nonfinite terminal logits");
        result[i + 1] = edges[i];
    }
    return result;
}

SdsrlLogits InferenceEngine::forward_distributional(
    SatId sat, std::span<const float> input, float* gate,
    const ActionMask* legal) {
    if (gate) *gate = 1.0F;
    if (!config_.distributional() ||
        config_.observation != ObservationKind::edge_tree) {
        contract_error(
            "distributional forward requires edge_tree with edge_distributional_bins=16");
    }
    if (sat.value >= satellites_) {
        contract_error("forward satellite id is out of range");
    }
    const std::size_t expected = model_observation_width(config_);
    if (input.size() != expected) {
        contract_error("observation span has the wrong size");
    }
    require_finite(input, "observation values must be finite");
    const std::size_t agent =
        config_.scope == AgentScope::shared ? 0 : std::size_t{sat.value};
    if (!initialized_[agent]) {
        contract_error("model shard is not initialized");
    }

    const ScratchLayout layout = scratch_layout(config_);
    const std::span<float> scratch(scratch_);
    const std::span<float> first =
        scratch.subspan(layout.mlp_first, config_.hidden1);
    const std::span<float> second =
        scratch.subspan(layout.mlp_second, config_.hidden2);
    const std::span<float> edge_mean = (config_.siblings() || config_.edge_prior_gating)
        ? scratch.subspan(layout.edge_mean, layout.mlp_first - layout.edge_mean)
        : std::span<float>{};
    const float* parameters = weights_.data() + agent * stride_;
    const SdsrlLogits result = edge_tree_forward_distributional(
        input, parameters, config_, first, second, edge_mean, gate, legal);
    for (const auto& logits : result) {
        for (const float value : logits) {
            if (!std::isfinite(value)) {
                contract_error("inference produced a non-finite distributional logit");
            }
        }
    }
    return result;
}

SdsrlChooseResult InferenceEngine::choose_sdsrl(
    SatId sat, std::span<const float> input, const ActionMask& legal,
    const SdsrlUtilityConfig& utility, const SdsrlFlowContext& flow_context,
    const std::array<double, 5>& edge_externality_costs,
    std::mt19937_64* exploration_prng, double epsilon) {
    if (!config_.distributional() ||
        config_.observation != ObservationKind::edge_tree) {
        contract_error("choose_sdsrl requires distributional edge_tree model");
    }
    validate_sdsrl_utility(utility);
    if (!std::isfinite(epsilon) || epsilon < 0.0 || epsilon > 1.0) {
        contract_error("invalid sdsrl epsilon");
    }
    for (const double cost : edge_externality_costs) {
        if (!std::isfinite(cost) || cost < 0.0) {
            contract_error("invalid sdsrl edge externality cost");
        }
    }
    if (legal[index(Action::deliver)]) {
        return SdsrlChooseResult{Action::deliver, SdsrlPmf{}, 0.0};
    }
    const SdsrlLogits logits = forward_distributional(sat, input, nullptr, &legal);
    std::array<SdsrlPmf, 5> pmfs{};
    for (std::size_t action_index = 1; action_index < 5; ++action_index) {
        if (legal[action_index]) {
            pmfs[action_index] = sdsrl_softmax(logits[action_index]);
        }
    }
    Action chosen = Action::deliver;
    bool found = false;
    if (exploration_prng != nullptr) {
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        if (unit(*exploration_prng) < epsilon) {
            std::size_t legal_count = 0;
            for (std::size_t action_index = 1; action_index < 5; ++action_index) {
                if (legal[action_index]) ++legal_count;
            }
            if (legal_count == 0) {
                contract_error("at least one action must be legal");
            }
            std::uniform_int_distribution<std::size_t> pick(0, legal_count - 1);
            const std::size_t target = pick(*exploration_prng);
            std::size_t seen = 0;
            for (std::size_t action_index = 1; action_index < 5; ++action_index) {
                if (legal[action_index] && seen++ == target) {
                    chosen = static_cast<Action>(action_index);
                    found = true;
                    break;
                }
            }
        }
    }
    double weight = utility.overtaking_weight;
    if (utility.overtaking_gate == "prev_utility") {
        weight *= flow_context.has_prev
            ? std::max(0.0, sdsrl_base_utility(flow_context.prev_pmf, utility)) : 0.0;
    }
    const auto score_action = [&](std::size_t i) {
        return sdsrl_base_utility(pmfs[i], utility) -
            weight * sdsrl_overtake_probability(
                pmfs[i], flow_context, static_cast<std::uint8_t>(i)) -
            edge_externality_costs[i];
    };
    double chosen_utility = 0.0;
    if (!found) {
        bool have_best = false;
        double best = -std::numeric_limits<double>::infinity();
        for (std::size_t action_index = 1; action_index < 5; ++action_index) {
            if (!legal[action_index]) continue;
            const double score = score_action(action_index);
            if (!std::isfinite(score)) {
                contract_error("non-finite sdsrl action score");
            }
            if (!have_best || score > best) {
                best = score;
                chosen = static_cast<Action>(action_index);
                chosen_utility = score;
                have_best = true;
            }
        }
        if (!have_best) {
            contract_error("at least one action must be legal");
        }
    }
    if (found) {
        const std::size_t action_index = index(chosen);
        chosen_utility = score_action(action_index);
    }
    SdsrlChooseResult result;
    result.action = chosen;
    result.pmf = pmfs[index(chosen)];
    result.utility = chosen_utility;
    return result;
}

QValues edge_log_prior(std::span<const float> input, const ActionMask& legal,
                        float floor, const QValues& penalties) {
    if (input.empty() || input.size() % 4U != 0U ||
        input.size() / 4U < edge_row_width ||
        !std::isfinite(floor) || floor <= 0.0F || floor > 1.0F) {
        contract_error("invalid edge-tree prior input");
    }
    const std::size_t row_width = input.size() / 4U;
    QValues log_prior{};
    if (legal[index(Action::deliver)]) {
        return log_prior;
    }
    std::array<double, 5> masses{};
    double maximum = -infinity;
    std::size_t count = 0;
    for (std::size_t a = 1; a < legal.size(); ++a) {
        if (!legal[a]) {
            continue;
        }
        const auto row = input.subspan((a - 1) * row_width, row_width);
        // Causal local distance (expressed in light time), ISL propagation,
        // queue occupancy and the peer's last advertised egress pressure.
        masses[a] = 2.0 * row[2] - 4.0 * row.back() - row[4] -
                    2.0 * row[5] - row[8] + row[10] - 0.5 * row[12];
        maximum = std::max(maximum, masses[a]);
        ++count;
    }
    double sum = 0.0;
    for (std::size_t a = 1; a < legal.size(); ++a) {
        if (legal[a]) {
            masses[a] = std::exp(masses[a] - maximum);
            sum += masses[a];
        }
    }
    for (std::size_t a = 1; a < legal.size(); ++a) {
        if (legal[a]) {
            log_prior[a] = static_cast<float>(std::log(
                (1.0 - floor) * masses[a] / sum + static_cast<double>(floor) / count));
        }
    }
    for (std::size_t a = 1; a < legal.size(); ++a) {
        if (legal[a] && penalties[a] > 0.0F) log_prior[a] -= penalties[a];
    }
    return log_prior;
}

Action InferenceEngine::choose(
    SatId sat, std::span<const float> input, const ActionMask& legal,
    std::mt19937_64& prng, const std::optional<ResidualPrior>& prior,
    double* edge_kl, EdgeAudit* audit, const QValues& penalties) {
    if (config_.edge_terminal) contract_error("terminal model has no scalar Q");
    if (config_.observation == ObservationKind::edge_tree) {
        if (prior) {
            contract_error("edge_tree does not accept a residual prior");
        }
        if (legal[index(Action::deliver)]) {
            return Action::deliver;
        }
        float gate = 1.0F;
        QValues q = forward(sat, input, &gate, &legal);
        if (audit && config_.edge_prior_gating) {
            audit->gate_sum += gate;
            ++audit->gate_count;
        }
        const float alpha = config_.edge_kl_alpha * gate;
        if (alpha > 0.0F) {
            const QValues log_prior = edge_log_prior(input, legal, config_.edge_prior_floor, penalties);
            for (std::size_t a = 1; a < q.size(); ++a) {
                if (audit && legal[a]) {
                    const double bias = alpha * log_prior[a];
                    audit->q_sum += q[a];
                    audit->q_sq += static_cast<double>(q[a]) * q[a];
                    audit->prior_sum += bias;
                    audit->prior_sq += bias * bias;
                    ++audit->actions;
                }
                q[a] += alpha * log_prior[a];
            }
            if (audit) {
                ++audit->decisions;
                audit->agreements += legal_argmax(q, legal) == legal_argmax(log_prior, legal);
            }
            if (edge_kl != nullptr) {
                const auto best = index(legal_argmax(q, legal));
                const double max_logit = q[best] / static_cast<double>(alpha);
                double partition = 0.0;
                double weighted_ratio = 0.0;
                for (std::size_t a = 1; a < q.size(); ++a) {
                    if (legal[a]) {
                        const double centered = q[a] / static_cast<double>(alpha) -
                                                max_logit;
                        const double mass = std::exp(centered);
                        partition += mass;
                        weighted_ratio += mass * (centered - log_prior[a]);
                    }
                }
                *edge_kl = std::max(0.0, weighted_ratio / partition - std::log(partition));
            }
        }
        return legal_argmax(q, legal);
    }
    if (config_.policy_mode == PolicyMode::stochastic_logits) {
        if (prior) {
            contract_error("stochastic_logits does not accept a residual prior");
        }
        const QValues q = forward(sat, input);
        return stochastic_action(q, legal, prng);
    }

    const QValues q = forward(sat, input);
    if (!prior) {
        return legal_argmax(q, legal);
    }
    if (!std::isfinite(prior->beta) || prior->beta < 0.0F) {
        contract_error("residual prior beta must be finite and non-negative");
    }
    for (const float score : prior->scores) {
        if (!std::isfinite(score)) {
            contract_error("residual prior scores must be finite");
        }
    }
    double legal_sum = 0.0;
    std::size_t legal_count = 0;
    for (std::size_t action_index = 0; action_index < q.size(); ++action_index) {
        if (legal[action_index]) {
            legal_sum += static_cast<double>(q[action_index]);
            ++legal_count;
        }
    }
    // Subtracting two finite float values can exceed the float range.
    const double q_mean = legal_count > 0 ? legal_sum / static_cast<double>(legal_count) : 0.0;
    double max_abs_dev = 1.0;
    for (std::size_t action_index = 0; action_index < q.size(); ++action_index) {
        if (legal[action_index]) {
            max_abs_dev = std::max(max_abs_dev, std::abs(q[action_index] - q_mean));
        }
    }
    QValues total{};
    const double beta = prior->beta;
    for (std::size_t action_index = 0; action_index < total.size(); ++action_index) {
        if (!legal[action_index]) {
            continue;
        }
        const double centered = (q[action_index] - q_mean) / max_abs_dev;
        const auto residual = static_cast<float>(std::clamp(centered * beta, -beta, beta));
        total[action_index] = prior->scores[action_index] + residual;
    }
    return legal_argmax(total, legal);
}

std::span<const float> InferenceEngine::weights() const {
    return weights_;
}

Action legal_argmax(const QValues& q, const ActionMask& legal) {
    std::size_t best = 0;
    bool found = false;
    for (std::size_t action_index = 0; action_index < q.size(); ++action_index) {
        if (!std::isfinite(q[action_index])) {
            contract_error("Q values must be finite");
        }
        if (!legal[action_index]) {
            continue;
        }
        if (!found || q[action_index] > q[best]) {
            best = action_index;
            found = true;
        }
    }
    if (!found) {
        contract_error("at least one action must be legal");
    }
    return static_cast<Action>(best);
}

} // namespace leo_core

namespace leo_core {
std::uint64_t edge_fold(std::uint64_t seed, std::initializer_list<std::uint64_t> fields) {
    for (auto field : fields) {
        auto x = (seed ^ field) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        seed = x ^ (x >> 31);
    }
    return seed;
}

std::uint64_t edge_draw(std::uint64_t seed, std::uint64_t n,
                        std::initializer_list<std::uint64_t> fields) {
    if (!n) contract_error("empty discrete draw");
    const auto root = edge_fold(seed, fields);
    for (std::uint64_t retry = 0;; ++retry) {
        auto h = edge_fold(root, {retry});
        if (h >= (-n % n)) return h % n;
    }
}

double terminal_utility(const std::array<float, 36>& logits) {
    require_finite(logits, "invalid terminal logits");
    constexpr int ms[]{0,10,20,30,40,55,75,90,100,115,130,145,160,175,190,210,
        240,270,300,350,400,430,500,650,850,1100,1500,2000,3000,4500,6000,8000,8000};
    const double peak = *std::max_element(logits.begin(), logits.begin() + 34);
    double q[34], total = 0, p = 0, late = 0, sum = 0, cw = 0, eta = 0;
    for (int i = 0; i < 34; ++i) total += (q[i] = std::exp(logits[i] - peak));
    for (int i = 0; i < 33; ++i) {
        p += (q[i] /= total);
        if (ms[i] > 175) late += q[i];
    }
    for (int i = 0; i < 33; ++i) {
        sum += q[i];
        if (sum >= .99 * p) { eta = ms[i] / 1000.; break; }
    }
    for (int i = 0; i < 33; ++i)
        cw += q[i] * (eta + 100 * std::max(ms[i] / 1000. - eta, 0.) - .430);
    const double r = std::min(p, 1. / (1. + std::exp(-double(logits[34]))));
    return p - .25 * (late - .01*p) - .10 * (r - .38*p) - .01*cw;
}

TerminalChoice terminal_choice(const TerminalLogits& logits, const ActionMask& legal,
    const PortValues& rate, const PortValues& wait, const PortValues& tau,
    const PortValues& price, double nominal, double bits, bool priced, bool persistent,
    bool training, std::uint64_t seed, std::uint32_t flow, std::uint32_t sat,
    std::uint32_t trace, std::uint32_t ordinal) {
    if (legal[0] || !ordinal || !std::isfinite(nominal) || nominal <= 0 ||
        !std::isfinite(bits) || bits <= 0) contract_error("invalid execution inputs");
    TerminalChoice result{};
    std::array<unsigned, 4> dirs{};
    unsigned n = 0;
    const double beta = priced ? .25 * nominal / 12000. : 0.;
    if (!std::all_of(rate.begin(), rate.end(), [](double x){ return std::isfinite(x); })) contract_error("nonfinite rate");
    for (unsigned d = 0; d < 4; ++d) {
        if (!legal[d+1]) continue;
        dirs[n++] = d;
        require_finite(logits[d+1], "nonfinite logits");
        if (rate[d] <= 0 || !std::isfinite(tau[d]) || !std::isfinite(wait[d]) ||
            wait[d] < 0 || !(price[d] >= 0 && price[d] <= 4))
            contract_error("invalid terminal port");
        const auto h = persistent ? edge_fold(seed, {1, flow, sat, d+1})
            : edge_fold(seed, {2, flow, sat, d+1, trace, ordinal});
        result.marks[d] = -std::log(-std::log(((h >> 32) + .5) / 4294967296.));
        result.actor[d] = logits[d+1][35];
        result.charge[d] = beta * price[d] * bits / rate[d];
        result.score[d] = result.actor[d] - result.charge[d];
    }
    if (!n) contract_error("no legal terminal ISL");
    if (!std::all_of(result.score.begin(), result.score.end(), [](double x){ return std::isfinite(x); })) contract_error("invalid terminal score");
    auto best = [&] {
        unsigned b = dirs[0];
        for (unsigned i = 1; i < n; ++i) {
            unsigned d = dirs[i];
            if (result.score[d] > result.score[b] ||
                (result.score[d] == result.score[b] && tau[d] < tau[b])) b = d;
        }
        return b;
    };
    result.sigma = n == 1 || wait[best()] < .001 ? 0. : .10;
    for (auto d : std::span(dirs).first(n)) result.score[d] += result.sigma * result.marks[d];
    result.proposal = static_cast<Action>(best() + 1);
    result.explored = training && !edge_draw(seed, 50, {5, trace, ordinal});
    result.action = result.explored
        ? static_cast<Action>(dirs[edge_draw(seed, n, {6, trace, ordinal})] + 1)
        : result.proposal;
    const double eps = training ? .02 : 0.;
    result.probability = (1. - eps) * (result.action == result.proposal) + eps / n;
    return result;
}
} // namespace leo_core
