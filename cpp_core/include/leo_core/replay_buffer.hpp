#pragma once

#include "leo_core/types.hpp"

#include <array>
#include <random>
#include <span>
#include <vector>

namespace leo_core {

// Privileged global state recorded for the training-only centralized critic.
// Per satellite: 4 link queue occupancies, 4 link availability flags, and one
// downstream delay-to-destination from the configured delay source. Trailing
// scalars are hop progress and current queue residence, each saturated to unit
// range.
inline constexpr std::size_t privileged_state_features_per_satellite = 10;
inline constexpr std::size_t privileged_state_scalars = 2;
[[nodiscard]] constexpr std::size_t privileged_state_width(std::size_t satellites) {
    return satellites * privileged_state_features_per_satellite +
           privileged_state_scalars;
}

struct Transition {
    std::span<const float> state, next_state;
    Action action;
    float reward;
    ActionMask next_legal;
    bool done;
    float cost{};
    std::span<const float> log_prior{}, next_log_prior{}, edge_queue_targets{};
    std::span<const std::uint8_t> edge_queue_valid{};
    std::span<const float> privileged_state{}, privileged_next_state{};
};

struct ReplayBatch {
    std::size_t count, width;
    std::span<const float> states, next_states, rewards;
    std::span<const std::uint8_t> actions, dones, next_legal;
    std::span<const float> costs;
    std::span<const float> log_prior{}, next_log_prior{}, edge_queue_targets{};
    std::span<const std::uint8_t> edge_queue_valid{};
    std::span<const float> privileged_states{}, privileged_next_states{};
};

class ReplayBuffer {
public:
    ReplayBuffer(std::size_t capacity, std::size_t width, std::size_t max_batch,
                 bool with_prior = false, bool with_edge_targets = false,
                 std::size_t privileged_width = 0);
    void add(const Transition& transition);
    [[nodiscard]] std::size_t size() const;
    // Indices refer to current logical rows, oldest first. Both overloads
    // gather into preallocated contiguous storage. Random sampling draws
    // without replacement. Views are overwritten by the next sample call.
    [[nodiscard]] ReplayBatch sample(std::span<const std::size_t> indices);
    [[nodiscard]] ReplayBatch sample(std::size_t count, std::mt19937_64& prng);
    [[nodiscard]] std::span<const std::size_t> last_physical_indices(std::size_t count) const;

private:
    template<class T, std::size_t Width>
    struct OptionalRows {
        std::vector<T> storage, sampled;

        OptionalRows(bool enabled, std::size_t capacity, std::size_t max_batch);
        void add(std::size_t row, std::span<const T> values);
        void gather(std::size_t source, std::size_t dest);
        [[nodiscard]] std::span<const T> batch(std::size_t count) const;
    };
    std::size_t capacity_, width_, max_batch_, size_{}, cursor_{};
    std::vector<float> states_, next_states_, rewards_, costs_;
    std::vector<std::uint8_t> actions_, dones_, next_legal_;
    std::vector<float> sample_states_, sample_next_states_, sample_rewards_, sample_costs_;
    std::vector<std::uint8_t> sample_actions_, sample_dones_, sample_next_legal_;
    std::vector<std::size_t> sample_indices_, permutation_, last_physical_indices_;
    OptionalRows<float, 5> log_prior_, next_log_prior_;
    OptionalRows<float, 8> edge_queue_targets_;
    OptionalRows<std::uint8_t, 4> edge_queue_valid_;
    std::size_t privileged_width_;
    std::vector<float> privileged_states_, privileged_next_states_;
    std::vector<float> sample_privileged_states_, sample_privileged_next_states_;
};

} // namespace leo_core
