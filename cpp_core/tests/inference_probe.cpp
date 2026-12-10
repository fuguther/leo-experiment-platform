#include "leo_core/inference.hpp"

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
        throw std::runtime_error("incomplete G2 input");
    }
}

int main() {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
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
    InferenceEngine engine(cfg, sats);
    const auto agents = cfg.scope == AgentScope::shared ? 1 : sats;
    std::vector<float> parameters(weights_per_agent(cfg) * agents);
    read(std::span<float>(parameters));
    engine.sync(parameters);
    std::vector<float> observation(observation_width(cfg.observation));
    for (std::uint32_t i = 0; i < n; ++i) {
        read(std::span<float>(observation));
        const QValues q = engine.forward(SatId{i % sats}, observation);
        std::cout.write(reinterpret_cast<const char*>(q.data()), sizeof(q));
    }
    if (!std::cout) {
        throw std::runtime_error("could not write G2 output");
    }
}
