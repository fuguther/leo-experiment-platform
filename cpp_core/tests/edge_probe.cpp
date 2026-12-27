#include "leo_core/inference.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

using namespace leo_core;

template<class T>
void read(std::span<T> values) {
    if (!std::cin.read(reinterpret_cast<char*>(values.data()),
                       static_cast<std::streamsize>(values.size_bytes()))) {
        throw std::runtime_error("incomplete edge-probe input");
    }
}

int main() {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    std::ios::sync_with_stdio(false);
    std::array<std::uint32_t, 5> header;
    read(std::span<std::uint32_t>(header));
    const auto [n, hidden1, hidden2, flags, satellites] = header;
    ModelConfig config;
    config.observation = ObservationKind::edge_tree;
    config.scope = AgentScope::shared;
    config.policy_mode = PolicyMode::q_greedy;
    config.hidden1 = hidden1;
    config.hidden2 = hidden2;
    config.edge_two_hop = (flags & 1U) != 0U;
    config.edge_use_slack_and_slope = (flags & 2U) != 0U;
    config.edge_sibling_context = (flags & 4U) != 0U;

    if (flags & 8U) config.edge_sibling_mode = "best";
    if (flags & 32U) config.edge_sibling_mode = "phys";
    config.edge_horizon_features = (flags & 64U) != 0U;
    config.edge_prior_gating = (flags & 16U) != 0U;

    InferenceEngine engine(config, satellites == 0U ? 1U : satellites);
    std::vector<float> parameters(weights_per_agent(config));
    read(std::span<float>(parameters));
    engine.sync(parameters);
    std::vector<float> observation(model_observation_width(config));
    for (std::uint32_t i = 0; i < n; ++i) {
        read(std::span<float>(observation));
        float gate{};
        const QValues q = engine.forward(SatId{0}, observation, &gate);
        std::cout.write(reinterpret_cast<const char*>(q.data()), sizeof(q));
        if (config.edge_prior_gating) {
            std::cout.write(reinterpret_cast<const char*>(&gate), sizeof(gate));
        }
    }
    if (!std::cout) {
        throw std::runtime_error("could not write edge-probe output");
    }
}
