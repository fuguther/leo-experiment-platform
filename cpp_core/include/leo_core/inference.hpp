#pragma once

#include "leo_core/observations.hpp"

#include <array>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace leo_core {

enum class PolicyMode : std::uint8_t { q_greedy, stochastic_logits };
enum class AgentScope : std::uint8_t { shared, per_satellite };
struct EdgeAudit {
    std::uint64_t decisions{}, agreements{}, actions{};
    double gate_sum{};
    std::uint64_t gate_count{};
    double q_sum{}, q_sq{}, prior_sum{}, prior_sq{};
};
struct ModelConfig {
    ObservationKind observation = ObservationKind::flat_mean;
    AgentScope scope = AgentScope::shared;
    std::uint32_t hidden1 = 64;
    std::uint32_t hidden2 = 64;
    std::uint32_t gat_hidden = 32;
    std::uint32_t gat_heads = 4;
    PolicyMode policy_mode = PolicyMode::q_greedy;
    std::uint32_t gat_layers = 1;
    bool edge_two_hop = false;
    float edge_kl_alpha = 0.0F;
    float edge_prior_floor = 0.05F;
    // Promote the potential slack and local queue slope from the prior-only
    // tail into the parent input row. Off by default (36-wide rows).
    bool edge_use_slack_and_slope = false;
    // Mean-centered sibling-edge interaction layer. Off by default.
    bool edge_sibling_context = false;
    std::string edge_sibling_mode = "none";
    bool edge_prior_gating = false;
    bool edge_horizon_features = false;

    bool best() const { return edge_sibling_mode == "best"; }
    bool phys() const { return edge_sibling_mode == "phys"; }
    bool phys_rel() const { return best() || phys(); }
    bool siblings() const {
        // Match EdgeTreeQNetwork: the legacy flag only upgrades "none".
        return (edge_sibling_context && edge_sibling_mode == "none") ||
               edge_sibling_mode == "mean" || best();
    }
    bool extended() const { return edge_use_slack_and_slope || phys_rel(); }
    std::size_t parent_width() const {
        return edge_parent_features + (extended() ? edge_extra_parent_features : 0U)
            + (phys_rel() ? 2U : 0U) + (edge_horizon_features ? edge_horizon_width : 0U);
    }
};

using QValues = std::array<float, 5>;

// Observation width for this model, including the optional edge parent-row
// extension. The historical width is returned when the new flags are off.
[[nodiscard]] std::size_t model_observation_width(const ModelConfig& config);

// Illegal entries are zero sentinels and must always be masked by the caller.
[[nodiscard]] QValues edge_log_prior(std::span<const float> input,
                                      const ActionMask& legal, float floor,
                                      const QValues& penalties = {});

struct ResidualPrior {
    QValues scores;
    float beta;
};

// Flat float32 layout, O(out,in) row-major affine matrices:
// MLP: W1,b1,W2,b2,W3,b3. ReLU after the first two affine layers.
// Edge tree: optional child W[8,7], b[8], then the MLP chain with
// input [parent features, masked child max] and a scalar output. Optional gate W[1,hidden1], b[1] last.
// GAT: node W,b, per-head projection W[heads,head_dim,H], a_src[heads,head_dim],
// a_dst[heads,head_dim], self W[H,H], self b[H], repeated as a group for each
// GAT layer (1 to 3), then the same MLP with input
// [mean of N, S, E, W node embeddings, own/destination tail]. Edges softmax
// over valid incoming neighbors using LeakyReLU(0.2), no implicit self-loop;
// an empty neighbor set contributes zero message. ReLU after node projection
// and after self + message + bias. Layers 2 and 3 add the incoming node
// embedding after ReLU. Padded rows never contribute.
[[nodiscard]] std::size_t weights_per_agent(const ModelConfig& config);

class InferenceEngine {
public:
    InferenceEngine(ModelConfig config, std::uint32_t satellites);
    // Empty sat_ids means complete table. Per-satellite partial updates
    // use the order supplied. Shared uses exactly one model.
    void sync(std::span<const float> weights, std::span<const SatId> sat_ids = {});
    // Uninitialized model shards, non-finite weights/output and wrong spans
    // are contract errors. Forward uses this engine's preallocated scratch.
    [[nodiscard]] QValues forward(SatId sat, std::span<const float> input,
                                  float* gate = nullptr, const ActionMask* legal = nullptr);
    // Sample a masked categorical in stochastic_logits mode; otherwise
    // select legal argmax of Q or prior plus a bounded residual.
    // Raw forward remains available for weight round-trip comparisons.
    [[nodiscard]] Action choose(
        SatId sat, std::span<const float> input, const ActionMask& legal,
        std::mt19937_64& prng, const std::optional<ResidualPrior>& prior = std::nullopt,
        double* edge_kl = nullptr, EdgeAudit* audit = nullptr,
        const QValues& penalties = {});
    [[nodiscard]] std::span<const float> weights() const;

private:
    ModelConfig config_;
    std::uint32_t satellites_;
    std::size_t stride_;
    std::vector<float> weights_, scratch_;
    std::vector<float> packed_weights_;
    std::vector<std::uint8_t> initialized_;
};

// Stable maximum over the legal actions (deliver, N, S, E, W).
[[nodiscard]] Action legal_argmax(const QValues& q, const ActionMask& legal);

} // namespace leo_core
