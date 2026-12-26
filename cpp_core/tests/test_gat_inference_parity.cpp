#include "leo_core/inference.hpp"
#include "leo_core/observations.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct ReferenceWorkspace {
    std::vector<float> node_h;
    std::vector<float> node_projected;
    std::vector<float> src_scores;
    std::vector<float> dst_scores;
    std::vector<float> message;
    std::vector<float> pooled;
    std::vector<float> first;
    std::vector<float> second;
};

void resize_if_needed(std::vector<float>& values, std::size_t size) {
    if (values.size() != size) {
        values.resize(size);
    }
}

void dense_reference(const float* input, std::size_t input_width,
                     const float* weights, const float* bias,
                     std::size_t output_width, float* output) {
    for (std::size_t out = 0; out < output_width; ++out) {
        const float* row = weights + out * input_width;
        float sum = bias[out];
        for (std::size_t in = 0; in < input_width; ++in) {
            sum += row[in] * input[in];
        }
        output[out] = sum;
    }
}

void relu_reference(float* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < 0.0F) {
            values[i] = 0.0F;
        }
    }
}

// Scalar, row-major reference matching the original gat_forward arithmetic.
QValues reference_gat(const ModelConfig& config,
                      const std::vector<float>& weights,
                      const std::vector<float>& input,
                      ReferenceWorkspace& workspace) {
    const std::size_t hidden = config.gat_hidden;
    const std::size_t heads = config.gat_heads;
    const std::size_t depth = hidden / heads;
    const float* parameters = weights.data();
    const float* node_weights = parameters;
    std::size_t offset = graph_features * hidden;
    const float* node_bias = parameters + offset;
    offset += hidden;

    const float* nodes = input.data();
    const float* adjacency = input.data() + graph_adjacency_offset;
    const float* readout = input.data() + graph_readout_offset;
    const float* tail = input.data() + graph_tail_offset;

    std::array<std::size_t, graph_nodes> valid_nodes{};
    std::size_t valid_count = 0;
    for (std::size_t node = 0; node < graph_nodes; ++node) {
        if (nodes[node * graph_features + graph_valid_feature] != 0.0F) {
            valid_nodes[valid_count++] = node;
        }
    }
    std::array<std::array<std::uint8_t, graph_nodes>, graph_nodes> in_edges{};
    std::array<std::uint8_t, graph_nodes> in_degree{};
    for (std::size_t dst_index = 0; dst_index < valid_count; ++dst_index) {
        const std::size_t dst = valid_nodes[dst_index];
        const float* row = adjacency + dst * graph_nodes;
        std::uint8_t degree = 0;
        for (std::size_t src_index = 0; src_index < valid_count; ++src_index) {
            const std::size_t src = valid_nodes[src_index];
            if (row[src] != 0.0F) {
                in_edges[dst][degree++] = static_cast<std::uint8_t>(src);
            }
        }
        in_degree[dst] = degree;
    }
    std::array<std::array<std::uint8_t, graph_nodes>, 4> readout_nodes{};
    std::array<std::uint8_t, 4> readout_count{};
    for (std::size_t dir = 0; dir < 4; ++dir) {
        const float* row = readout + dir * graph_nodes;
        std::uint8_t count = 0;
        for (std::size_t node_index = 0; node_index < valid_count; ++node_index) {
            const std::size_t node = valid_nodes[node_index];
            if (row[node] != 0.0F) {
                readout_nodes[dir][count++] = static_cast<std::uint8_t>(node);
            }
        }
        readout_count[dir] = count;
    }

    const std::size_t graph_h = graph_nodes * hidden;
    const std::size_t head_scores = heads * graph_nodes;
    resize_if_needed(workspace.node_h, graph_h);
    resize_if_needed(workspace.node_projected, graph_h);
    resize_if_needed(workspace.src_scores, head_scores);
    resize_if_needed(workspace.dst_scores, head_scores);
    resize_if_needed(workspace.message, graph_h);
    resize_if_needed(workspace.pooled, 4 * hidden + observation_tail);
    resize_if_needed(workspace.first, config.hidden1);
    resize_if_needed(workspace.second, config.hidden2);
    float* node_h = workspace.node_h.data();
    float* node_projected = workspace.node_projected.data();
    float* src_scores = workspace.src_scores.data();
    float* dst_scores = workspace.dst_scores.data();
    float* message = workspace.message.data();
    float* pooled = workspace.pooled.data();
    float* first = workspace.first.data();
    float* second = workspace.second.data();

    for (std::size_t node_index = 0; node_index < valid_count; ++node_index) {
        const std::size_t node = valid_nodes[node_index];
        const float* features = nodes + node * graph_features;
        float* out_row = node_h + node * hidden;
        for (std::size_t out = 0; out < hidden; ++out) {
            const float* weight_row = node_weights + out * graph_features;
            float sum = node_bias[out];
            for (std::size_t in = 0; in < graph_features; ++in) {
                sum += weight_row[in] * features[in];
            }
            out_row[out] = std::max(0.0F, sum);
        }
    }

    for (std::uint32_t layer = 0; layer < config.gat_layers; ++layer) {
        const float* head_weights = parameters + offset;
        offset += heads * depth * hidden;
        const float* attention_src = parameters + offset;
        offset += heads * depth;
        const float* attention_dst = parameters + offset;
        offset += heads * depth;
        const float* self_weights = parameters + offset;
        offset += hidden * hidden;
        const float* self_bias = parameters + offset;
        offset += hidden;

        for (std::size_t node_index = 0; node_index < valid_count; ++node_index) {
            const std::size_t node = valid_nodes[node_index];
            const float* source = node_h + node * hidden;
            for (std::size_t head = 0; head < heads; ++head) {
                const float* src_weights = attention_src + head * depth;
                const float* dst_weights = attention_dst + head * depth;
                float* projected =
                    node_projected + (head * graph_nodes + node) * depth;
                float s_score = 0.0F;
                float d_score = 0.0F;
                for (std::size_t d = 0; d < depth; ++d) {
                    float sum = 0.0F;
                    const float* row =
                        head_weights + (head * depth + d) * hidden;
                    for (std::size_t in = 0; in < hidden; ++in) {
                        sum += row[in] * source[in];
                    }
                    projected[d] = sum;
                    s_score += sum * src_weights[d];
                    d_score += sum * dst_weights[d];
                }
                src_scores[head * graph_nodes + node] = s_score;
                dst_scores[head * graph_nodes + node] = d_score;
            }
        }

        for (std::size_t dst_index = 0; dst_index < valid_count; ++dst_index) {
            const std::size_t dst = valid_nodes[dst_index];
            float* node_message = message + dst * hidden;
            const std::uint8_t degree = in_degree[dst];
            if (degree == 0) {
                std::fill_n(node_message, hidden, 0.0F);
                continue;
            }
            const std::uint8_t* neighbors = in_edges[dst].data();
            for (std::size_t head = 0; head < heads; ++head) {
                const float d_score = dst_scores[head * graph_nodes + dst];
                const float* head_src_scores = src_scores + head * graph_nodes;
                std::array<float, graph_nodes> edge_weights{};
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t edge = 0; edge < degree; ++edge) {
                    const float value = d_score + head_src_scores[neighbors[edge]];
                    const float logit = value >= 0.0F ? value : 0.2F * value;
                    edge_weights[edge] = logit;
                    maximum = std::max(maximum, logit);
                }
                float denominator = 0.0F;
                for (std::size_t edge = 0; edge < degree; ++edge) {
                    const float weight = std::exp(edge_weights[edge] - maximum);
                    edge_weights[edge] = weight;
                    denominator += weight;
                }
                require(std::isfinite(denominator) && denominator > 0.0F,
                        "reference GAT attention normalization failed");
                const float inverse = 1.0F / denominator;
                float* head_message = node_message + head * depth;
                std::fill_n(head_message, depth, 0.0F);
                const float* head_projected =
                    node_projected + head * graph_nodes * depth;
                for (std::size_t edge = 0; edge < degree; ++edge) {
                    const float scale = edge_weights[edge] * inverse;
                    const float* source =
                        head_projected +
                        static_cast<std::size_t>(neighbors[edge]) * depth;
                    for (std::size_t d = 0; d < depth; ++d) {
                        head_message[d] += scale * source[d];
                    }
                }
            }
        }

        for (std::size_t dst_index = 0; dst_index < valid_count; ++dst_index) {
            const std::size_t dst = valid_nodes[dst_index];
            const float* current = node_h + dst * hidden;
            const float* msg = message + dst * hidden;
            float* output = node_projected + dst * hidden;
            for (std::size_t out = 0; out < hidden; ++out) {
                const float* row = self_weights + out * hidden;
                float sum = self_bias[out] + msg[out];
                for (std::size_t in = 0; in < hidden; ++in) {
                    sum += row[in] * current[in];
                }
                float value = std::max(0.0F, sum);
                if (layer > 0) {
                    value += current[out];
                }
                output[out] = value;
            }
        }
        std::swap(node_h, node_projected);
    }

    for (std::size_t dir = 0; dir < 4; ++dir) {
        float* out_dir = pooled + dir * hidden;
        std::fill_n(out_dir, hidden, 0.0F);
        const std::uint8_t count = readout_count[dir];
        if (count == 0) {
            continue;
        }
        for (std::size_t i = 0; i < count; ++i) {
            const float* source =
                node_h +
                static_cast<std::size_t>(readout_nodes[dir][i]) * hidden;
            for (std::size_t feature = 0; feature < hidden; ++feature) {
                out_dir[feature] += source[feature];
            }
        }
        const float denom = static_cast<float>(count);
        for (std::size_t feature = 0; feature < hidden; ++feature) {
            out_dir[feature] /= denom;
        }
    }
    std::copy_n(tail, observation_tail, pooled + 4 * hidden);

    const std::size_t pooled_width = 4 * hidden + observation_tail;
    std::size_t mlp_offset = offset;
    dense_reference(pooled, pooled_width, parameters + mlp_offset,
                    parameters + mlp_offset + config.hidden1 * pooled_width,
                    config.hidden1, first);
    mlp_offset += config.hidden1 * pooled_width + config.hidden1;
    relu_reference(first, config.hidden1);
    dense_reference(first, config.hidden1, parameters + mlp_offset,
                    parameters + mlp_offset + config.hidden2 * config.hidden1,
                    config.hidden2, second);
    mlp_offset += config.hidden2 * config.hidden1 + config.hidden2;
    relu_reference(second, config.hidden2);
    QValues result{};
    dense_reference(second, config.hidden2, parameters + mlp_offset,
                    parameters + mlp_offset +
                        QValues{}.size() * config.hidden2,
                    QValues{}.size(), result.data());
    return result;
}

void make_sample_observation(std::mt19937_64& rng, std::size_t valid_count,
                             std::vector<float>& observation) {
    observation.assign(gat_observation_width, 0.0F);
    std::uniform_real_distribution<float> feature_dist(-1.0F, 1.0F);
    std::uniform_int_distribution<int> binary_dist(0, 1);
    std::uniform_int_distribution<int> edge_dist(0, 3);
    std::uniform_int_distribution<int> readout_dist(0, 9);
    std::array<std::size_t, graph_nodes> order{};
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::shuffle(order.begin(), order.end(), rng);
    std::array<bool, graph_nodes> valid{};
    for (std::size_t i = 0; i < valid_count; ++i) {
        valid[order[i]] = true;
    }
    for (std::size_t node = 0; node < graph_nodes; ++node) {
        for (std::size_t feature = 0; feature < graph_features; ++feature) {
            observation[node * graph_features + feature] = feature_dist(rng);
        }
        observation[node * graph_features + graph_valid_feature] =
            valid[node] ? 1.0F : 0.0F;
    }
    for (std::size_t dst = 0; dst < graph_nodes; ++dst) {
        for (std::size_t src = 0; src < graph_nodes; ++src) {
            const std::size_t index =
                graph_adjacency_offset + dst * graph_nodes + src;
            if (valid[dst] && valid[src]) {
                observation[index] =
                    src == dst
                        ? static_cast<float>(binary_dist(rng))
                        : (edge_dist(rng) == 0 ? 1.0F : 0.0F);
            } else if (dst == src) {
                observation[index] = 0.0F;
            } else {
                // Padded off-diagonal entries are contractually unread.
                observation[index] = 0.5F;
            }
        }
    }
    for (std::size_t dir = 0; dir < 4; ++dir) {
        for (std::size_t node = 0; node < graph_nodes; ++node) {
            observation[graph_readout_offset + dir * graph_nodes + node] =
                readout_dist(rng) == 0 ? 1.0F : 0.0F;
        }
    }
    for (std::size_t i = 0; i < observation_tail; ++i) {
        observation[graph_tail_offset + i] = feature_dist(rng);
    }
}

void run_parity_cases() {
    constexpr int case_count = 1000;
    const std::array<std::uint32_t, 3> hidden_choices{16, 32, 64};
    std::mt19937_64 rng(0x5A71E5C0DEULL);
    std::uniform_real_distribution<float> weight_dist(-0.04F, 0.04F);
    ReferenceWorkspace workspace;
    float max_abs_diff = 0.0F;
    int action_mismatches = 0;
    int covered_hidden[3] = {0, 0, 0};
    int covered_heads[2] = {0, 0};
    int covered_layers[3] = {0, 0, 0};
    int covered_valid[graph_nodes] = {};
    const ActionMask all_legal{true, true, true, true, true};
    for (int case_index = 0; case_index < case_count; ++case_index) {
        ModelConfig config;
        config.observation = ObservationKind::gat;
        config.scope = AgentScope::shared;
        config.policy_mode = PolicyMode::q_greedy;
        config.gat_layers =
            static_cast<std::uint32_t>(1 + (case_index % 3));
        const int hidden_index = (case_index / 3) % 3;
        const int heads_index = (case_index / 9) % 2;
        config.gat_hidden = hidden_choices[static_cast<std::size_t>(hidden_index)];
        config.gat_heads = heads_index == 0 ? 2U : 4U;
        config.hidden1 = (case_index % 7 == 0) ? 17U : 64U;
        config.hidden2 = (case_index % 11 == 0) ? 9U : 64U;
        const std::size_t valid_count =
            1U + static_cast<std::size_t>(case_index % 32);
        std::vector<float> weights(weights_per_agent(config));
        for (float& value : weights) {
            value = weight_dist(rng);
        }
        std::vector<float> observation;
        make_sample_observation(rng, valid_count, observation);
        InferenceEngine engine(config, 1);
        engine.sync(weights);
        const QValues actual = engine.forward(SatId{0}, observation);
        const QValues expected =
            reference_gat(config, weights, observation, workspace);
        for (std::size_t action = 0; action < QValues{}.size(); ++action) {
            const float diff = std::abs(actual[action] - expected[action]);
            max_abs_diff = std::max(max_abs_diff, diff);
            if (!(diff <= 1.0e-6F)) {
                std::cerr << "parity failure case " << case_index
                          << " action " << action << " actual "
                          << actual[action] << " expected " << expected[action]
                          << " diff " << diff << '\n';
                throw std::runtime_error("optimized GAT differs from scalar reference");
            }
        }
        if (legal_argmax(actual, all_legal) !=
            legal_argmax(expected, all_legal)) {
            ++action_mismatches;
        }
        ++covered_hidden[hidden_index];
        ++covered_heads[heads_index];
        ++covered_layers[config.gat_layers - 1U];
        ++covered_valid[valid_count - 1U];
    }
    require(action_mismatches == 0,
            "optimized GAT argmax action differs from scalar reference");
    for (const int count : covered_hidden) require(count > 0, "hidden coverage gap");
    for (const int count : covered_heads) require(count > 0, "heads coverage gap");
    for (const int count : covered_layers) require(count > 0, "layer coverage gap");
    for (const int count : covered_valid) require(count > 0, "V coverage gap");
    std::cout << "GAT parity cases: " << case_count
              << ", max_abs_diff: " << max_abs_diff
              << ", argmax mismatches: " << action_mismatches << '\n';
}

void run_throughput_benchmark() {
    ModelConfig config;
    config.observation = ObservationKind::gat;
    config.scope = AgentScope::shared;
    config.policy_mode = PolicyMode::q_greedy;
    config.gat_hidden = 32;
    config.gat_heads = 4;
    config.gat_layers = 2;
    config.hidden1 = 64;
    config.hidden2 = 64;
    std::vector<float> weights(weights_per_agent(config));
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<float>(0.025 * std::sin(static_cast<double>(i) * 0.37));
    }
    std::mt19937_64 rng(0xB31C4ULL);
    std::vector<float> observation;
    make_sample_observation(rng, 17, observation);
    InferenceEngine engine(config, 1);
    engine.sync(weights);
    ReferenceWorkspace workspace;
    const QValues optimized = engine.forward(SatId{0}, observation);
    const QValues baseline =
        reference_gat(config, weights, observation, workspace);
    for (std::size_t action = 0; action < QValues{}.size(); ++action) {
        require(std::abs(optimized[action] - baseline[action]) <= 1.0e-6F,
                "benchmark sample parity failed");
    }
    constexpr int iterations = 2000;
    volatile float sink = 0.0F;
    for (int warm = 0; warm < 10; ++warm) {
        const QValues q = engine.forward(SatId{0}, observation);
        sink = q[0];
    }
    const auto optimized_start = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const QValues q = engine.forward(SatId{0}, observation);
        sink = q[0] + q[1] + q[2] + q[3] + q[4];
    }
    const auto optimized_end = std::chrono::steady_clock::now();
    for (int warm = 0; warm < 10; ++warm) {
        const QValues q =
            reference_gat(config, weights, observation, workspace);
        sink = q[0];
    }
    const auto baseline_start = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const QValues q =
            reference_gat(config, weights, observation, workspace);
        sink = q[0] + q[1] + q[2] + q[3] + q[4];
    }
    const auto baseline_end = std::chrono::steady_clock::now();
    const double optimized_seconds =
        std::chrono::duration<double>(optimized_end - optimized_start).count();
    const double baseline_seconds =
        std::chrono::duration<double>(baseline_end - baseline_start).count();
    const double optimized_calls_per_sec =
        static_cast<double>(iterations) / optimized_seconds;
    const double baseline_calls_per_sec =
        static_cast<double>(iterations) / baseline_seconds;
    std::cout << "GAT throughput (" << iterations << " calls each, hidden=32 heads=4 "
              << "layers=2 V=17): baseline scalar "
              << baseline_calls_per_sec << " calls/sec, optimized "
              << optimized_calls_per_sec << " calls/sec, speedup "
              << optimized_calls_per_sec / baseline_calls_per_sec << "x\n";
    (void)sink;
}

} // namespace

int main() {
    run_parity_cases();
    run_throughput_benchmark();
    std::cout << "GAT inference parity and throughput test passed\n";
}
