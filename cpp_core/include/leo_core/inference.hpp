#pragma once

#include "leo_core/observations.hpp"

#include <array>
#include <cstdint>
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
    // Opt-in SDS-RL defective delivery-time distribution head. Zero keeps the
    // legacy scalar Q output and identical weight layout. Sixteen emits
    // K+1 = 17 logits per edge (16 ordered latency bins + failure atom).
    std::uint32_t edge_distributional_bins = 0;

    std::string edge_schema = "edge_tree_v1";
    bool edge_terminal{};
    bool v2() const { return edge_schema == "edge_tree_v2"; }
    bool distributional() const { return edge_distributional_bins == 16; }
    std::size_t edge_head_width() const { return edge_terminal ? 36U : distributional() ? 17U : 1U; }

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
        if (v2()) return 29;
        return edge_parent_features + (extended() ? edge_extra_parent_features : 0U)
            + (phys_rel() ? 2U : 0U) + (edge_horizon_features ? edge_horizon_width : 0U);
    }
};

using QValues = std::array<float, 5>;

// Fixed SDS-RL latency bin centers (seconds). Bin 16 is the explicit failure
// atom and has no finite center.
inline constexpr std::size_t sdsrl_latency_bins = 16;
inline constexpr std::size_t sdsrl_atoms = sdsrl_latency_bins + 1;
inline constexpr std::array<double, sdsrl_latency_bins> sdsrl_bin_centers_s{
    0.0, 0.010, 0.020, 0.030, 0.040, 0.055, 0.075, 0.100,
    0.130, 0.170, 0.220, 0.300, 0.450, 0.750, 1.300, 2.500};

using SdsrlPmf = std::array<double, sdsrl_atoms>;
using SdsrlLogits = std::array<std::array<float, sdsrl_atoms>, 5>;

using TerminalLogits = std::array<std::array<float, 36>, 5>;
using PortValues = std::array<double, 4>;
struct TerminalChoice {
    Action action{}, proposal{};
    double probability{}, sigma{};
    bool explored{};
    PortValues actor{}, charge{}, score{}, marks{};
};
std::uint64_t edge_fold(std::uint64_t seed, std::initializer_list<std::uint64_t> fields);
std::uint64_t edge_draw(std::uint64_t seed, std::uint64_t n,
                        std::initializer_list<std::uint64_t> fields);
double terminal_utility(const std::array<float, 36>& logits);
TerminalChoice terminal_choice(const TerminalLogits& logits, const ActionMask& legal,
    const PortValues& rate, const PortValues& wait, const PortValues& tau,
    const PortValues& price, double nominal, double bits, bool priced, bool persistent,
    bool training, std::uint64_t seed, std::uint32_t flow, std::uint32_t sat,
    std::uint32_t trace, std::uint32_t ordinal);

struct SdsrlUtilityConfig {
    std::string utility_kind = "deadline_hinge";
    double survival_kappa_per_s = 0.0;
    double deadline_s = 0.120;
    double tail_tau_s = 0.150;
    double tail_lambda = 1.0;
    double cvar_alpha = 0.01;
    double overtaking_weight = 0.0;
    std::string overtaking_gate = "none";
};

struct SdsrlFlowContext {
    bool has_prev = false;
    std::uint8_t prev_action = 0;
    double delta_s = 0.0;
    SdsrlPmf prev_pmf{};
};

struct SdsrlChooseResult {
    Action action{Action::deliver};
    SdsrlPmf pmf{};
    double utility{};
};

// Stable softmax of the 17 logits into a defective PMF: p[0..15] delivery
// latency masses, p[16] failure mass.
[[nodiscard]] SdsrlPmf sdsrl_softmax(std::span<const float> logits);
// Conditional upper-tail CVaR of the delivery-time distribution (p[0..15])
// normalized by P_del. Returns 0 when P_del <= 1e-8.
[[nodiscard]] double sdsrl_conditional_upper_cvar(
    std::span<const double> delivery_masses, double alpha);
[[nodiscard]] double sdsrl_base_utility(const SdsrlPmf& pmf,
                                        const SdsrlUtilityConfig& config);
// Causal O(K) overtaking probability using reverse suffix sums of the
// previous packet's delivery masses. The failure atoms are excluded and the
// same outgoing edge always yields zero.
[[nodiscard]] double sdsrl_overtake_probability(
    std::span<const double> candidate_pmf, bool has_prev,
    std::uint8_t prev_action, std::uint8_t candidate_action, double delta_s,
    std::span<const double> prev_pmf);
[[nodiscard]] double sdsrl_overtake_probability(
    const SdsrlPmf& candidate_pmf, const SdsrlFlowContext& context,
    std::uint8_t candidate_action);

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
    [[nodiscard]] TerminalLogits forward_terminal(
        SatId sat, std::span<const float> input, const ActionMask& legal);
    // Opt-in 17-logit distributional forward for edge_tree models. Action 0
    // is unused/zero; actions 1..4 contain the per-edge logits.
    [[nodiscard]] SdsrlLogits forward_distributional(
        SatId sat, std::span<const float> input, float* gate = nullptr,
        const ActionMask* legal = nullptr);
    // U_total = U_base - omega * gate * P_overtake - c_ext.
    // The default gate is one. Return the action and its predicted PMF.
    [[nodiscard]] SdsrlChooseResult choose_sdsrl(
        SatId sat, std::span<const float> input, const ActionMask& legal,
        const SdsrlUtilityConfig& utility,
        const SdsrlFlowContext& flow_context,
        const std::array<double, 5>& edge_externality_costs,
        std::mt19937_64* exploration_prng = nullptr, double epsilon = 0.0);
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
