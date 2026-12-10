#include "leo_core/inference.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace leo_core;

namespace {

float option_value(int argc, char** argv, int& index, std::string_view name) {
    if (index + 1 >= argc) {
        throw std::runtime_error("missing value for " + std::string(name));
    }
    return std::stof(argv[++index]);
}

template<class T>
void read(std::span<T> values) {
    if (!std::cin.read(reinterpret_cast<char*>(values.data()),
                       static_cast<std::streamsize>(values.size_bytes()))) {
        throw std::runtime_error("incomplete G2 input");
    }
}

} // namespace

int main(int argc, char** argv) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    bool choose = false;
    bool edge_robust = false;
    float ood_gate = 1.0F;
    float alpha = 0.0F;
    float floor = 0.05F;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument = argv[index];
        if (argument == "--choose") {
            choose = true;
        } else if (argument == "--edge-robust") {
            edge_robust = true;
        } else if (argument == "--ood-gate") {
            ood_gate = option_value(argc, argv, index, argument);
        } else if (argument == "--alpha") {
            alpha = option_value(argc, argv, index, argument);
        } else if (argument == "--floor") {
            floor = option_value(argc, argv, index, argument);
        } else {
            throw std::runtime_error("unknown inference-probe option");
        }
    }
    std::ios::sync_with_stdio(false);
    std::array<std::uint32_t, 9> header;
    read(std::span<std::uint32_t>(header));
    const auto [kind, scope, sats, n, h1, h2, gat_hidden, heads, layers] = header;
    ModelConfig cfg{static_cast<ObservationKind>(kind), static_cast<AgentScope>(scope),
                    h1, h2, gat_hidden, heads};
    if (cfg.observation == ObservationKind::edge_tree) {
        cfg.edge_two_hop = layers == 2;
    } else {
        cfg.gat_layers = layers;
    }
    cfg.edge_robust_agg = edge_robust;
    cfg.edge_kl_ood_gate = ood_gate;
    cfg.edge_kl_alpha = alpha;
    cfg.edge_prior_floor = floor;
    InferenceEngine engine(cfg, sats);
    const auto agents = cfg.scope == AgentScope::shared ? 1 : sats;
    std::vector<float> parameters(weights_per_agent(cfg) * agents);
    read(std::span<float>(parameters));
    engine.sync(parameters);
    std::vector<float> observation(observation_width(cfg));
    std::mt19937_64 prng(0);
    for (std::uint32_t i = 0; i < n; ++i) {
        read(std::span<float>(observation));
        if (!choose) {
            const QValues q = engine.forward(SatId{i % sats}, observation);
            std::cout.write(reinterpret_cast<const char*>(q.data()), sizeof(q));
            continue;
        }
        std::array<std::uint32_t, 5> mask{};
        read(std::span<std::uint32_t>(mask));
        ActionMask legal{};
        for (std::size_t action_index = 0; action_index < legal.size(); ++action_index) {
            legal[action_index] = mask[action_index] != 0;
        }
        double edge_kl = 0.0;
        const Action action = engine.choose(SatId{i % sats}, observation, legal, prng,
                                            std::nullopt, &edge_kl);
        const auto action_value = static_cast<std::int32_t>(action);
        std::cout.write(reinterpret_cast<const char*>(&action_value),
                        sizeof(action_value));
        std::cout.write(reinterpret_cast<const char*>(&edge_kl), sizeof(edge_kl));
    }
    if (!std::cout) {
        throw std::runtime_error("could not write G2 output");
    }
    return EXIT_SUCCESS;
}
