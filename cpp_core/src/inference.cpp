#include "leo_core/inference.hpp"

#include <algorithm>
#include <cmath>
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
    if (config.hidden1 == 0 || config.hidden2 == 0) {
        contract_error("MLP hidden widths must be positive");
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

std::size_t mlp_parameters(std::size_t input, const ModelConfig& config) {
    std::size_t total = 0;
    total = checked_add(total, checked_mul(config.hidden1, input, "weight size overflow"),
                        "weight size overflow");
    total = checked_add(total, config.hidden1, "weight size overflow");
    total = checked_add(
        total, checked_mul(config.hidden2, config.hidden1, "weight size overflow"),
        "weight size overflow");
    total = checked_add(total, config.hidden2, "weight size overflow");
    total = checked_add(total, checked_mul(QValues{}.size(), config.hidden2,
                                           "weight size overflow"),
                        "weight size overflow");
    total = checked_add(total, QValues{}.size(), "weight size overflow");
    return total;
}

struct ScratchLayout {
    std::size_t node_h{};
    std::size_t node_projected{};
    std::size_t attention{};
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
        const std::size_t attention = checked_mul(
            checked_mul(config.gat_heads, graph_nodes, "scratch size overflow"),
            graph_nodes, "scratch size overflow");
        layout.node_h = offset;
        offset = checked_add(offset, graph_h, "scratch size overflow");
        layout.node_projected = offset;
        offset = checked_add(offset, graph_h, "scratch size overflow");
        layout.attention = offset;
        offset = checked_add(offset, attention, "scratch size overflow");
        layout.message = offset;
        offset = checked_add(offset, graph_h, "scratch size overflow");
        layout.pooled = offset;
        offset = checked_add(offset, 4 * config.gat_hidden + observation_tail,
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

void require_finite(std::span<const float> values, std::string_view what) {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            contract_error(what);
        }
    }
}

void dense(std::span<const float> input, std::size_t input_width,
           const float* weights, const float* bias, std::size_t output_width,
           float* output) {
    for (std::size_t out = 0; out < output_width; ++out) {
        const float* row = weights + out * input_width;
        float sum = bias[out];
        for (std::size_t in = 0; in < input_width; ++in) {
            sum += row[in] * input[in];
        }
        output[out] = sum;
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

QValues gat_forward(std::span<const float> input, const float* parameters,
                    const ModelConfig& config, const ScratchLayout& layout,
                    std::span<float> scratch, std::span<float> first,
                    std::span<float> second) {
    const std::size_t hidden = config.gat_hidden;
    const std::size_t heads = config.gat_heads;
    const std::size_t depth = hidden / heads;

    const float* node_weights = parameters;
    std::size_t offset = graph_features * hidden;
    const float* node_bias = parameters + offset;
    offset += hidden;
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

    float* node_h = scratch.data() + layout.node_h;
    float* node_projected = scratch.data() + layout.node_projected;
    float* attention = scratch.data() + layout.attention;
    float* message = scratch.data() + layout.message;
    float* pooled = scratch.data() + layout.pooled;

    const float* nodes = input.data();
    const float* adjacency = input.data() + graph_adjacency_offset;
    const float* readout = input.data() + graph_readout_offset;
    const float* tail = input.data() + graph_tail_offset;

    for (std::size_t dst = 0; dst < graph_nodes; ++dst) {
        if (!binary(adjacency[dst * graph_nodes + dst])) {
            contract_error("GAT adjacency must be binary");
        }
    }
    for (std::size_t dir = 0; dir < 4; ++dir) {
        for (std::size_t node = 0; node < graph_nodes; ++node) {
            if (!binary(readout[dir * graph_nodes + node])) {
                contract_error("GAT readout must be binary");
            }
        }
    }

    for (std::size_t node = 0; node < graph_nodes; ++node) {
        const float valid = nodes[node * graph_features + 7];
        if (!binary(valid)) {
            contract_error("GAT valid-node flag must be binary");
        }
        float* output = node_projected + node * hidden;
        if (valid == 0.0F) {
            std::fill_n(node_h + node * hidden, hidden, 0.0F);
            std::fill_n(output, hidden, 0.0F);
            continue;
        }
        dense(std::span<const float>(nodes + node * graph_features, graph_features),
              graph_features, node_weights, node_bias, hidden, output);
        relu(output, hidden);
        std::copy_n(output, hidden, node_h + node * hidden);
    }

    for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t node = 0; node < graph_nodes; ++node) {
            for (std::size_t d = 0; d < depth; ++d) {
                const float* projection =
                    head_weights + (head * depth + d) * hidden;
                float sum = 0.0F;
                for (std::size_t in = 0; in < hidden; ++in) {
                    sum += projection[in] * node_h[node * hidden + in];
                }
                node_projected[((head * graph_nodes + node) * depth) + d] = sum;
            }
        }
    }

    for (std::size_t head = 0; head < heads; ++head) {
        const float* src_weights = attention_src + head * depth;
        const float* dst_weights = attention_dst + head * depth;
        for (std::size_t dst = 0; dst < graph_nodes; ++dst) {
            const float* dst_projection =
                node_projected + (head * graph_nodes + dst) * depth;
            float* logits = attention + (head * graph_nodes + dst) * graph_nodes;
            bool has_edge = false;
            for (std::size_t src = 0; src < graph_nodes; ++src) {
                const bool valid_edge =
                    binary(adjacency[dst * graph_nodes + src]) &&
                    adjacency[dst * graph_nodes + src] != 0.0F &&
                    nodes[dst * graph_features + 7] != 0.0F &&
                    nodes[src * graph_features + 7] != 0.0F;
                if (!valid_edge) {
                    logits[src] = 0.0F;
                    continue;
                }
                const float* src_projection =
                    node_projected + (head * graph_nodes + src) * depth;
                float dst_score = 0.0F;
                float src_score = 0.0F;
                for (std::size_t d = 0; d < depth; ++d) {
                    dst_score += dst_projection[d] * dst_weights[d];
                    src_score += src_projection[d] * src_weights[d];
                }
                logits[src] = leaky_relu(dst_score + src_score + 0.0F);
                has_edge = true;
            }
            if (!has_edge) {
                continue;
            }
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t src = 0; src < graph_nodes; ++src) {
                if (binary(adjacency[dst * graph_nodes + src]) &&
                    adjacency[dst * graph_nodes + src] != 0.0F &&
                    nodes[dst * graph_features + 7] != 0.0F &&
                    nodes[src * graph_features + 7] != 0.0F) {
                    maximum = std::max(maximum, logits[src]);
                }
            }
            float denominator = 0.0F;
            for (std::size_t src = 0; src < graph_nodes; ++src) {
                if (binary(adjacency[dst * graph_nodes + src]) &&
                    adjacency[dst * graph_nodes + src] != 0.0F &&
                    nodes[dst * graph_features + 7] != 0.0F &&
                    nodes[src * graph_features + 7] != 0.0F) {
                    logits[src] = std::exp(logits[src] - maximum);
                    denominator += logits[src];
                }
            }
            if (!std::isfinite(denominator) || denominator <= 0.0F) {
                contract_error("GAT attention normalization failed");
            }
            const float inverse = 1.0F / denominator;
            for (std::size_t src = 0; src < graph_nodes; ++src) {
                logits[src] *= inverse;
            }
        }
    }

    for (std::size_t dst = 0; dst < graph_nodes; ++dst) {
        float* node_message = message + dst * hidden;
        std::fill_n(node_message, hidden, 0.0F);
        if (nodes[dst * graph_features + 7] == 0.0F) {
            continue;
        }
        for (std::size_t head = 0; head < heads; ++head) {
            const float* weights =
                attention + (head * graph_nodes + dst) * graph_nodes;
            for (std::size_t d = 0; d < depth; ++d) {
                float sum = 0.0F;
                for (std::size_t src = 0; src < graph_nodes; ++src) {
                    if (binary(adjacency[dst * graph_nodes + src]) &&
                        adjacency[dst * graph_nodes + src] != 0.0F &&
                        nodes[src * graph_features + 7] != 0.0F) {
                        const float projected =
                            node_projected[((head * graph_nodes + src) * depth) + d];
                        sum += weights[src] * projected;
                    }
                }
                node_message[head * depth + d] = sum;
            }
        }
    }

    float* transformed = node_projected;
    for (std::size_t dst = 0; dst < graph_nodes; ++dst) {
        float* output = transformed + dst * hidden;
        if (nodes[dst * graph_features + 7] == 0.0F) {
            std::fill_n(output, hidden, 0.0F);
            continue;
        }
        for (std::size_t out = 0; out < hidden; ++out) {
            float sum = self_bias[out] + message[dst * hidden + out];
            for (std::size_t in = 0; in < hidden; ++in) {
                sum += self_weights[out * hidden + in] *
                       node_h[dst * hidden + in];
            }
            output[out] = std::max(0.0F, sum);
        }
    }

    for (std::size_t dir = 0; dir < 4; ++dir) {
        float count = 0.0F;
        for (std::size_t node = 0; node < graph_nodes; ++node) {
            if (readout[dir * graph_nodes + node] != 0.0F &&
                nodes[node * graph_features + 7] != 0.0F) {
                count += 1.0F;
            }
        }
        for (std::size_t feature = 0; feature < hidden; ++feature) {
            float sum = 0.0F;
            if (count > 0.0F) {
                for (std::size_t node = 0; node < graph_nodes; ++node) {
                    if (readout[dir * graph_nodes + node] != 0.0F &&
                        nodes[node * graph_features + 7] != 0.0F) {
                        sum += transformed[node * hidden + feature];
                    }
                }
                sum /= count;
            }
            pooled[dir * hidden + feature] = sum;
        }
    }
    std::copy_n(tail, observation_tail, pooled + 4 * hidden);

    const std::size_t pooled_width = 4 * hidden + observation_tail;
    std::size_t mlp_offset = offset;
    dense(std::span<const float>(pooled, pooled_width), pooled_width,
          parameters + mlp_offset, parameters + mlp_offset +
          config.hidden1 * pooled_width, config.hidden1, first.data());
    mlp_offset += config.hidden1 * pooled_width + config.hidden1;
    relu(first.data(), config.hidden1);
    dense(first.first(config.hidden1), config.hidden1,
          parameters + mlp_offset, parameters + mlp_offset +
          config.hidden2 * config.hidden1, config.hidden2, second.data());
    mlp_offset += config.hidden2 * config.hidden1 + config.hidden2;
    relu(second.data(), config.hidden2);
    QValues result{};
    dense(second.first(config.hidden2), config.hidden2,
          parameters + mlp_offset, parameters + mlp_offset +
          QValues{}.size() * config.hidden2, QValues{}.size(), result.data());
    return result;
}

} // namespace

std::size_t weights_per_agent(const ModelConfig& config) {
    validate_model(config);
    const std::size_t flat_input = observation_width(config.observation);
    if (config.observation != ObservationKind::gat) {
        return mlp_parameters(flat_input, config);
    }
    const std::size_t hidden = config.gat_hidden;
    const std::size_t heads = config.gat_heads;
    const std::size_t depth = hidden / heads;
    std::size_t total = 0;
    total = checked_add(total, graph_features * hidden, "weight size overflow");
    total = checked_add(total, hidden, "weight size overflow");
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
      initialized_(config.scope == AgentScope::shared ? 1 : satellites, 0) {
    if (satellites_ == 0) {
        contract_error("satellite count must be positive");
    }
}

void InferenceEngine::sync(std::span<const float> weights,
                           std::span<const SatId> sat_ids) {
    require_finite(weights, "weights must be finite");
    if (config_.scope == AgentScope::shared) {
        if (!sat_ids.empty()) {
            contract_error("shared weights do not accept satellite shards");
        }
        if (weights.size() != stride_) {
            contract_error("shared weight span has the wrong size");
        }
        std::copy(weights.begin(), weights.end(), weights_.begin());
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
        initialized_[agent] = 1;
    }
}

QValues InferenceEngine::forward(SatId sat, std::span<const float> input) {
    if (sat.value >= satellites_) {
        contract_error("forward satellite id is out of range");
    }
    const std::size_t expected = observation_width(config_.observation);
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
    const float* parameters = weights_.data() + agent * stride_;
    const QValues result =
        config_.observation == ObservationKind::gat
            ? gat_forward(input, parameters, config_, layout, scratch, first, second)
            : mlp_forward(input, parameters, config_, first, second);
    for (const float value : result) {
        if (!std::isfinite(value)) {
            contract_error("inference produced a non-finite Q value");
        }
    }
    return result;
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
