#pragma once

#include "leo_core/types.hpp"

#include <array>
#include <random>
#include <span>
#include <vector>

namespace leo_core {

struct Transition {
    std::span<const float> state, next_state;
    Action action;
    float reward;
    ActionMask next_legal;
    bool done;
    float cost{};
};

struct ReplayBatch {
    std::size_t count, width;
    std::span<const float> states, next_states, rewards;
    std::span<const std::uint8_t> actions, dones, next_legal;
    std::span<const float> costs;
};

class ReplayBuffer {
public:
    ReplayBuffer(std::size_t capacity, std::size_t width, std::size_t max_batch);
    void add(const Transition& transition);
    [[nodiscard]] std::size_t size() const;
    // Indices refer to current logical rows, oldest first. Both overloads
    // gather into preallocated contiguous storage. Random sampling draws
    // without replacement. Views are overwritten by the next sample call.
    [[nodiscard]] ReplayBatch sample(std::span<const std::size_t> indices);
    [[nodiscard]] ReplayBatch sample(std::size_t count, std::mt19937_64& prng);

private:
    std::size_t capacity_, width_, max_batch_, size_{}, cursor_{};
    std::vector<float> states_, next_states_, rewards_, costs_;
    std::vector<std::uint8_t> actions_, dones_, next_legal_;
    std::vector<float> sample_states_, sample_next_states_, sample_rewards_, sample_costs_;
    std::vector<std::uint8_t> sample_actions_, sample_dones_, sample_next_legal_;
    std::vector<std::size_t> sample_indices_, permutation_;
};

} // namespace leo_core
