#include "leo_core/replay_buffer.hpp"

#include <algorithm>
#include <cmath>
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

void require_finite(std::span<const float> values, std::string_view what) {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            contract_error(what);
        }
    }
}

} // namespace

template<class T, std::size_t Width>
ReplayBuffer::OptionalRows<T, Width>::OptionalRows(
    bool enabled, std::size_t capacity, std::size_t max_batch)
    : storage(enabled ? checked_mul(capacity, Width, "replay metadata overflow") : 0),
      sampled(enabled ? checked_mul(max_batch, Width, "replay metadata overflow") : 0) {}

template<class T, std::size_t Width>
void ReplayBuffer::OptionalRows<T, Width>::add(
    std::size_t row, std::span<const T> values) {
    if (!storage.empty()) {
        std::copy(values.begin(), values.end(), storage.begin() + row * Width);
    }
}

template<class T, std::size_t Width>
void ReplayBuffer::OptionalRows<T, Width>::gather(std::size_t source, std::size_t dest) {
    if (!storage.empty()) {
        std::copy_n(storage.begin() + source * Width, Width, sampled.begin() + dest * Width);
    }
}

template<class T, std::size_t Width>
std::span<const T> ReplayBuffer::OptionalRows<T, Width>::batch(std::size_t count) const {
    return {sampled.data(), storage.empty() ? 0 : count * Width};
}

ReplayBuffer::ReplayBuffer(std::size_t capacity, std::size_t width,
                           std::size_t max_batch, bool with_prior, bool with_edge_targets,
                           std::size_t privileged_width)
    : capacity_(capacity), width_(width), max_batch_(max_batch),
      states_(checked_mul(capacity, width, "replay storage size overflow"), 0.0F),
      next_states_(checked_mul(capacity, width, "replay storage size overflow"), 0.0F),
      rewards_(capacity, 0.0F), costs_(capacity, 0.0F), actions_(capacity, 0),
      dones_(capacity, 0), next_legal_(checked_mul(capacity, 5,
                                                       "replay storage size overflow"),
                                         0),
      sample_states_(checked_mul(max_batch, width,
                                 "replay batch size overflow"), 0.0F),
      sample_next_states_(checked_mul(max_batch, width,
                                      "replay batch size overflow"), 0.0F),
      sample_rewards_(max_batch, 0.0F), sample_costs_(max_batch, 0.0F),
      sample_actions_(max_batch, 0),
      sample_dones_(max_batch, 0),
      sample_next_legal_(checked_mul(max_batch, 5,
                                     "replay batch size overflow"), 0),
      sample_indices_(checked_add(max_batch,
                                  checked_mul(2, max_batch,
                                              "replay swap storage overflow"),
                                  "replay swap storage overflow"),
                      0),
      permutation_(capacity, 0),
      last_physical_indices_(max_batch, 0),
      log_prior_(with_prior, capacity, max_batch),
      next_log_prior_(with_prior, capacity, max_batch),
      edge_queue_targets_(with_edge_targets, capacity, max_batch),
      edge_queue_valid_(with_edge_targets, capacity, max_batch),
      privileged_width_(privileged_width),
      privileged_states_(checked_mul(capacity, privileged_width,
                                     "replay storage size overflow"), 0.0F),
      privileged_next_states_(checked_mul(capacity, privileged_width,
                                          "replay storage size overflow"), 0.0F),
      sample_privileged_states_(checked_mul(max_batch, privileged_width,
                                            "replay batch size overflow"), 0.0F),
      sample_privileged_next_states_(checked_mul(max_batch, privileged_width,
                                                 "replay batch size overflow"), 0.0F) {
    if (capacity_ == 0 || width_ == 0 || max_batch_ == 0) {
        contract_error("replay capacity, width, and max batch must be positive");
    }
    if (max_batch_ > capacity_) {
        contract_error("replay max batch cannot exceed capacity");
    }
    for (std::size_t i = 0; i < capacity_; ++i) {
        permutation_[i] = i;
    }
}

void ReplayBuffer::add(const Transition& transition) {
    if (transition.state.size() != width_ ||
        transition.next_state.size() != width_) {
        contract_error("replay transition state width is malformed");
    }
    if (index(transition.action) >= 5) {
        contract_error("replay transition action is invalid");
    }
    if (!std::isfinite(transition.reward)) {
        contract_error("replay transition reward must be finite");
    }
    if (!std::isfinite(transition.cost) || transition.cost < 0.0F) {
        contract_error("replay transition cost must be finite and non-negative");
    }
    if (!transition.done) {
        bool has_legal_next = false;
        for (const bool legal : transition.next_legal) {
            has_legal_next = has_legal_next || legal;
        }
        if (!has_legal_next) {
            contract_error("non-terminal replay transition must have a legal next action");
        }
    }
    require_finite(transition.state, "replay state must be finite");
    require_finite(transition.next_state, "replay next state must be finite");

    if (transition.log_prior.size() != (log_prior_.storage.empty() ? 0 : 5) ||
        transition.next_log_prior.size() != transition.log_prior.size() ||
        transition.edge_queue_targets.size() != (edge_queue_targets_.storage.empty() ? 0 : 8) ||
        transition.edge_queue_valid.size() != (edge_queue_valid_.storage.empty() ? 0 : 4) ||
        transition.privileged_state.size() != privileged_width_ ||
        transition.privileged_next_state.size() != privileged_width_) {
        contract_error("malformed optional replay fields");
    }
    require_finite(transition.log_prior, "replay prior must be finite");
    require_finite(transition.next_log_prior, "replay next prior must be finite");
    require_finite(transition.edge_queue_targets, "replay auxiliary targets must be finite");
    require_finite(transition.privileged_state, "replay privileged state must be finite");
    require_finite(transition.privileged_next_state,
                   "replay privileged next state must be finite");
    const std::size_t physical = cursor_;
    log_prior_.add(physical, transition.log_prior);
    next_log_prior_.add(physical, transition.next_log_prior);
    edge_queue_targets_.add(physical, transition.edge_queue_targets);
    edge_queue_valid_.add(physical, transition.edge_queue_valid);
    if (privileged_width_ != 0) {
        std::copy_n(transition.privileged_state.data(), privileged_width_,
                    privileged_states_.data() + physical * privileged_width_);
        std::copy_n(transition.privileged_next_state.data(), privileged_width_,
                    privileged_next_states_.data() + physical * privileged_width_);
    }
    std::copy_n(transition.state.data(), width_,
                states_.data() + physical * width_);
    std::copy_n(transition.next_state.data(), width_,
                next_states_.data() + physical * width_);
    rewards_[physical] = transition.reward;
    costs_[physical] = transition.cost;
    actions_[physical] = static_cast<std::uint8_t>(transition.action);
    dones_[physical] = transition.done ? 1 : 0;
    for (std::size_t i = 0; i < 5; ++i) {
        next_legal_[physical * 5 + i] =
            transition.next_legal[i] ? 1 : 0;
    }

    if (size_ < capacity_) {
        ++size_;
    }
    cursor_ = (cursor_ + 1) % capacity_;
}

std::size_t ReplayBuffer::size() const {
    return size_;
}

ReplayBatch ReplayBuffer::sample(std::span<const std::size_t> indices) {
    if (indices.size() > max_batch_) {
        contract_error("replay sample exceeds maximum batch size");
    }
    if (indices.size() > size_) {
        contract_error("replay sample exceeds available rows");
    }
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= size_) {
            contract_error("replay sample index is out of range");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (indices[i] == indices[j]) {
                contract_error("replay sample indices must be unique");
            }
        }
    }

    const std::size_t count = indices.size();
    for (std::size_t row = 0; row < count; ++row) {
        const std::size_t logical = indices[row];
        const std::size_t physical =
            size_ == capacity_ ? (cursor_ + logical) % capacity_ : logical;
        last_physical_indices_[row] = physical;
        std::copy_n(states_.data() + physical * width_, width_,
                    sample_states_.data() + row * width_);
        std::copy_n(next_states_.data() + physical * width_, width_,
                    sample_next_states_.data() + row * width_);
        log_prior_.gather(physical, row);
        next_log_prior_.gather(physical, row);
        edge_queue_targets_.gather(physical, row);
        edge_queue_valid_.gather(physical, row);
        if (privileged_width_ != 0) {
            std::copy_n(privileged_states_.data() + physical * privileged_width_,
                        privileged_width_,
                        sample_privileged_states_.data() + row * privileged_width_);
            std::copy_n(privileged_next_states_.data() + physical * privileged_width_,
                        privileged_width_,
                        sample_privileged_next_states_.data() + row * privileged_width_);
        }
        sample_rewards_[row] = rewards_[physical];
        sample_costs_[row] = costs_[physical];
        sample_actions_[row] = actions_[physical];
        sample_dones_[row] = dones_[physical];
        std::copy_n(next_legal_.data() + physical * 5, 5,
                    sample_next_legal_.data() + row * 5);
    }

    return ReplayBatch{count, width_,
                       std::span<const float>(sample_states_.data(), count * width_),
                       std::span<const float>(sample_next_states_.data(),
                                              count * width_),
                       std::span<const float>(sample_rewards_.data(), count),
                       std::span<const std::uint8_t>(sample_actions_.data(), count),
                       std::span<const std::uint8_t>(sample_dones_.data(), count),
                       std::span<const std::uint8_t>(sample_next_legal_.data(),
                                                    count * 5),
                       std::span<const float>(sample_costs_.data(), count),
                       log_prior_.batch(count), next_log_prior_.batch(count),
                       edge_queue_targets_.batch(count), edge_queue_valid_.batch(count),
                       std::span<const float>(
                           sample_privileged_states_.data(),
                           privileged_width_ == 0 ? 0 : count * privileged_width_),
                       std::span<const float>(
                           sample_privileged_next_states_.data(),
                           privileged_width_ == 0 ? 0 : count * privileged_width_)};
}

ReplayBatch ReplayBuffer::sample(std::size_t count, std::mt19937_64& prng) {
    if (count > max_batch_) {
        contract_error("replay sample exceeds maximum batch size");
    }
    if (count > size_) {
        contract_error("replay sample exceeds available rows");
    }
    // A partial Fisher-Yates shuffle samples logical rows without replacement.
    // permutation_ remains identity between calls; swaps are recorded and undone
    // in O(batch), avoiding an O(capacity) reset on every training update.
    for (std::size_t i = 0; i < count; ++i) {
        std::uniform_int_distribution<std::size_t> distribution(i, size_ - 1);
        const std::size_t selected = distribution(prng);
        std::swap(permutation_[i], permutation_[selected]);
        sample_indices_[i] = permutation_[i];
        sample_indices_[max_batch_ + 2 * i] = i;
        sample_indices_[max_batch_ + 2 * i + 1] = selected;
    }
    const ReplayBatch batch =
        sample(std::span<const std::size_t>(sample_indices_.data(), count));
    for (std::size_t i = count; i > 0; --i) {
        const std::size_t swap_index = i - 1;
        const std::size_t first = sample_indices_[max_batch_ + 2 * swap_index];
        const std::size_t second = sample_indices_[max_batch_ + 2 * swap_index + 1];
        std::swap(permutation_[first], permutation_[second]);
    }
    return batch;
}

std::span<const std::size_t> ReplayBuffer::last_physical_indices(std::size_t count) const {
    if (count > max_batch_) {
        contract_error("replay physical index view exceeds maximum batch size");
    }
    return {last_physical_indices_.data(), count};
}

} // namespace leo_core
