#include "leo_core/replay_buffer.hpp"
#include "leo_core/inference.hpp"
#include <numeric>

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

template<class T>
void require_finite(std::span<const T> values, std::string_view what) {
    for (const T value : values) {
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
                           std::size_t insert_stride, ReplayOptions options,
                           std::uint64_t seed, bool with_sdsrl_context)
    : capacity_(capacity), width_(width), max_batch_(max_batch),
      options_(std::move(options)),
      retention_rng_(seed ^ 0xD1B54A32D192ED03ULL),
      sampling_rng_(seed ^ 0x94D049BB133111EBULL),
      insert_stride_(insert_stride),
      states_(checked_mul(capacity, width, "replay storage size overflow"), 0.0F),
      next_states_(checked_mul(capacity, width, "replay storage size overflow"), 0.0F),
      rewards_(capacity, 0.0F), costs_(capacity, 0.0F),
      dt_s_(capacity, 0.0F), decision_time_s_(capacity, 0.0F),
      actions_(capacity, 0),
      dones_(capacity, 0), next_legal_(checked_mul(capacity, 5,
                                                       "replay storage size overflow"),
                                         0),
      legal_(checked_mul(capacity, 5, "replay storage size overflow"), 0),
      sample_states_(checked_mul(max_batch, width,
                                 "replay batch size overflow"), 0.0F),
      sample_next_states_(checked_mul(max_batch, width,
                                      "replay batch size overflow"), 0.0F),
      sample_rewards_(max_batch, 0.0F), sample_costs_(max_batch, 0.0F),
      sample_dt_s_(max_batch, 0.0F), sample_decision_time_s_(max_batch, 0.0F),
      sample_actions_(max_batch, 0),
      sample_dones_(max_batch, 0),
      sample_next_legal_(checked_mul(max_batch, 5,
                                     "replay batch size overflow"), 0),
      sample_legal_(checked_mul(max_batch, 5, "replay batch size overflow"), 0),
      sample_indices_(checked_add(max_batch,
                                  checked_mul(2, max_batch,
                                              "replay swap storage overflow"),
                                  "replay swap storage overflow"),
                      0),
      permutation_(capacity, 0),
      terminal_delivered_(true, capacity, max_batch),
      dispatch_externality_cost_(true, capacity, max_batch),
      regime_id_(true, capacity, max_batch),
      episode_id_(true, capacity, max_batch),
      cumulative_decision_time_s_(true, capacity, max_batch),
      global_index_(true, capacity, max_batch),
      log_prior_(with_prior, capacity, max_batch),
      next_log_prior_(with_prior, capacity, max_batch),
      edge_queue_targets_(with_edge_targets, capacity, max_batch),
      edge_queue_valid_(with_edge_targets, capacity, max_batch),
      with_sdsrl_context_(with_sdsrl_context),
      next_has_prev_(with_sdsrl_context, capacity, max_batch),
      next_prev_action_(with_sdsrl_context, capacity, max_batch),
      next_prev_delta_s_(with_sdsrl_context, capacity, max_batch),
      next_prev_pmf_(with_sdsrl_context, capacity, max_batch),
      next_edge_ext_costs_(with_sdsrl_context, capacity, max_batch) {
    if (capacity_ == 0 || width_ == 0 || max_batch_ == 0) {
        contract_error("replay capacity, width, and max batch must be positive");
    }
    if (insert_stride_ == 0) {
        contract_error("replay insert stride must be positive");
    }
    if (options_.strata == 0 || options_.strata > capacity ||
        options_.strata > 65536 ||
        (options_.retention_mode == "legacy_stride" && options_.strata != 1) ||
        (options_.retention_mode != "legacy_stride" && options_.retention_mode != "unbiased_equal_prob") ||
        !(options_.retention_prob > 0 && options_.retention_prob <= 1) ||
        (options_.eviction != "ring" && options_.eviction != "reservoir") ||
        (options_.sampling != "balanced" && options_.sampling != "proportional")) {
        contract_error("invalid replay retention or stratification options");
    }
    quota_ = capacity / options_.strata;
    strata_.resize(options_.strata);
    counters_.resize(options_.strata);
    if (max_batch_ > quota_ * options_.strata) {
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
    const auto regime = transition.regime_id;
    if (regime >= strata_.size()) {
        contract_error("replay regime_id out of range");
    }
    auto& stratum = strata_[regime];
    auto& stats = counters_[regime];
    // Decide before even validating outcome-dependent fields. Algorithm R
    // draws from [0, n-1] including the incoming row as the nth candidate.
    std::size_t slot = stratum.cursor;
    const bool legacy = options_.retention_mode == "legacy_stride";
    if (!legacy) {
        if (options_.eviction == "reservoir") {
            slot = stratum.size < quota_ ? stratum.size :
                std::uniform_int_distribution<std::size_t>(0, stats.attempted)(retention_rng_);
        } else if (!std::bernoulli_distribution(options_.retention_prob)(retention_rng_)) {
            slot = quota_;
        }
    } else if (insert_stride_ > 1 && !transition.done && seen_ % insert_stride_ != 0) {
        slot = quota_;
    }
    if (!std::isfinite(transition.dispatch_externality_cost) ||
        transition.dispatch_externality_cost < 0 ||
        !std::isfinite(transition.cumulative_decision_time_s) ||
        transition.terminal_delivered > static_cast<unsigned>(transition.done)) {
        contract_error("malformed replay timing, outcome or externality");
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
    if (!std::isfinite(transition.dt_s) || transition.dt_s < 0.0F) {
        contract_error("replay transition dt_s must be finite and non-negative");
    }
    if (!std::isfinite(transition.decision_time_s)) {
        contract_error("replay transition decision_time_s must be finite");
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
        transition.edge_queue_valid.size() != (edge_queue_valid_.storage.empty() ? 0 : 4)) {
        contract_error("malformed optional replay fields");
    }
    require_finite(transition.log_prior, "replay prior must be finite");
    require_finite(transition.next_log_prior, "replay next prior must be finite");
    require_finite(transition.edge_queue_targets, "replay auxiliary targets must be finite");
    if (transition.next_prev_pmf.size() != (with_sdsrl_context_ ? 17U : 0U) ||
        transition.next_edge_ext_costs.size() != (with_sdsrl_context_ ? 4U : 0U)) {
        contract_error("malformed SDS-RL replay context");
    }
    if (with_sdsrl_context_) {
        if (transition.next_has_prev > 1U || transition.next_prev_action > 4U ||
            !std::isfinite(transition.next_prev_delta_s) ||
            transition.next_prev_delta_s < 0.0F) {
            contract_error("malformed SDS-RL replay prev-action context");
        }
        require_finite(transition.next_prev_pmf,
                       "SDS-RL replay previous PMF must be finite");
        require_finite(transition.next_edge_ext_costs,
                       "SDS-RL replay externality costs must be finite");
        for (const float mass : transition.next_prev_pmf) {
            if (mass < 0.0F || mass > 1.0001F) {
                contract_error("SDS-RL replay previous PMF mass out of range");
            }
        }
        for (const double cost : transition.next_edge_ext_costs) {
            if (cost < 0.0F) {
                contract_error("SDS-RL replay externality cost must be non-negative");
            }
        }
    }
    ++seen_;
    ++stats.attempted;
    stats.attempted_terminal += transition.done;
    if (slot >= quota_) {
        return;
    }
    ++stats.retained;
    stats.retained_terminal += transition.done;
    const std::size_t physical = regime * quota_ + slot;
    log_prior_.add(physical, transition.log_prior);
    next_log_prior_.add(physical, transition.next_log_prior);
    edge_queue_targets_.add(physical, transition.edge_queue_targets);
    edge_queue_valid_.add(physical, transition.edge_queue_valid);
    if (with_sdsrl_context_) {
        next_has_prev_.storage[physical] = transition.next_has_prev;
        next_prev_action_.storage[physical] = transition.next_prev_action;
        next_prev_delta_s_.storage[physical] = transition.next_prev_delta_s;
        next_prev_pmf_.add(physical, transition.next_prev_pmf);
        next_edge_ext_costs_.add(physical, transition.next_edge_ext_costs);
    }
    std::copy_n(transition.state.data(), width_,
                states_.data() + physical * width_);
    std::copy_n(transition.next_state.data(), width_,
                next_states_.data() + physical * width_);
    rewards_[physical] = transition.reward;
    costs_[physical] = transition.cost;
    dt_s_[physical] = transition.dt_s;
    decision_time_s_[physical] = transition.decision_time_s;
    terminal_delivered_.storage[physical] = transition.terminal_delivered;
    dispatch_externality_cost_.storage[physical] = transition.dispatch_externality_cost;
    regime_id_.storage[physical] = transition.regime_id;
    episode_id_.storage[physical] = transition.episode_id;
    cumulative_decision_time_s_.storage[physical] = transition.cumulative_decision_time_s;
    global_index_.storage[physical] = transition.global_index;
    if (!packet_traces_.empty()) packet_traces_[physical] = transition.packet_trace;
    // Legacy C++ callers supply just the local decision time.
    if (transition.cumulative_decision_time_s == 0.0) {
        cumulative_decision_time_s_.storage[physical] = transition.decision_time_s;
    }
    actions_[physical] = static_cast<std::uint8_t>(transition.action);
    dones_[physical] = transition.done ? 1 : 0;
    for (std::size_t i = 0; i < 5; ++i) {
        next_legal_[physical * 5 + i] =
            transition.next_legal[i] ? 1 : 0;
        legal_[physical * 5 + i] =
            transition.legal[i] ? 1 : 0;
    }

    if (stratum.size < quota_) {
        ++stratum.size;
        ++size_;
    }
    if (legacy || options_.eviction == "ring") {
        stratum.cursor = (slot + 1) % quota_;
    }
}

std::size_t ReplayBuffer::physical_row(std::size_t logical) const {
    for (std::size_t r = 0; r < strata_.size(); ++r) {
        const auto& stratum = strata_[r];
        if (logical < stratum.size) {
            return r * quota_ + (stratum.size == quota_
                ? (stratum.cursor + logical) % quota_ : logical);
        }
        logical -= stratum.size;
    }
    throw std::logic_error("invalid logical replay index");
}

std::size_t ReplayBuffer::size() const {
    return size_;
}

double ReplayBuffer::span_s() const {
    if (size_ < 2) {
        return 0.0;
    }
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    bool legacy_local = options_.retention_mode == "legacy_stride";
    for (std::size_t r = 0; r < strata_.size(); ++r) {
        for (std::size_t slot = 0; slot < strata_[r].size; ++slot) {
            const auto row = r * quota_ + slot;
            const double time = cumulative_decision_time_s_.storage[row];
            legacy_local = legacy_local && episode_id_.storage[row] == 0 &&
                static_cast<float>(time) == decision_time_s_[row];
            low = std::min(low, time);
            high = std::max(high, time);
        }
    }
    // Preserve the original float endpoint rounding for an unshifted
    // legacy episode. Shifted clocks retain double precision at both ends.
    if (legacy_local) {
        low = static_cast<float>(low);
        high = static_cast<float>(high);
    }
    return high - low;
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

    return gather(indices);
}

ReplayBatch ReplayBuffer::gather(std::span<const std::size_t> indices) {
    const std::size_t count = indices.size();
    for (std::size_t row = 0; row < count; ++row) {
        const std::size_t logical = indices[row];
        const std::size_t physical = physical_row(logical);
        ++counters_[physical / quota_].sampled;
        terminal_delivered_.gather(physical, row);
        dispatch_externality_cost_.gather(physical, row);
        regime_id_.gather(physical, row);
        episode_id_.gather(physical, row);
        cumulative_decision_time_s_.gather(physical, row);
        global_index_.gather(physical, row);
        next_has_prev_.gather(physical, row);
        next_prev_action_.gather(physical, row);
        next_prev_delta_s_.gather(physical, row);
        next_prev_pmf_.gather(physical, row);
        next_edge_ext_costs_.gather(physical, row);
        std::copy_n(states_.data() + physical * width_, width_,
                    sample_states_.data() + row * width_);
        std::copy_n(next_states_.data() + physical * width_, width_,
                    sample_next_states_.data() + row * width_);
        log_prior_.gather(physical, row);
        next_log_prior_.gather(physical, row);
        edge_queue_targets_.gather(physical, row);
        edge_queue_valid_.gather(physical, row);
        sample_rewards_[row] = rewards_[physical];
        sample_costs_[row] = costs_[physical];
        sample_dt_s_[row] = dt_s_[physical];
        sample_decision_time_s_[row] = decision_time_s_[physical];
        sample_actions_[row] = actions_[physical];
        sample_dones_[row] = dones_[physical];
        std::copy_n(next_legal_.data() + physical * 5, 5,
                    sample_next_legal_.data() + row * 5);
        std::copy_n(legal_.data() + physical * 5, 5,
                    sample_legal_.data() + row * 5);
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
                       std::span<const std::uint8_t>(sample_legal_.data(), count * 5),
                       std::span<const float>(sample_dt_s_.data(), count),
                       std::span<const float>(sample_decision_time_s_.data(), count),
                       terminal_delivered_.batch(count),
                       dispatch_externality_cost_.batch(count),
                       regime_id_.batch(count),
                       episode_id_.batch(count),
                       cumulative_decision_time_s_.batch(count),
                       global_index_.batch(count),
                       next_has_prev_.batch(count),
                       next_prev_action_.batch(count),
                       next_prev_delta_s_.batch(count),
                       next_prev_pmf_.batch(count),
                       next_edge_ext_costs_.batch(count)};
}

void ReplayBuffer::draw_indices(std::size_t count, std::mt19937_64& rng) {
    if (count == 0) return;  // Empty proportional draws have no denominator.
    // Partial Fisher-Yates over each contiguous logical range. Undo swaps
    // after gathering so the next draw starts from the identity permutation.
    std::size_t row = 0;
    auto draw = [&](std::size_t begin, std::size_t size, std::size_t take) {
        for (std::size_t i = begin; i < begin + take; ++i, ++row) {
            const auto selected = std::uniform_int_distribution<std::size_t>(
                i, begin + size - 1)(rng);
            std::swap(permutation_[i], permutation_[selected]);
            sample_indices_[row] = permutation_[i];
            sample_indices_[max_batch_ + 2 * row] = i;
            sample_indices_[max_batch_ + 2 * row + 1] = selected;
        }
    };
    if (strata_.size() == 1) {
        draw(0, size_, count);
        return;
    }
    std::vector<std::size_t> takes(strata_.size());
    if (options_.sampling == "balanced") {
        std::vector<std::size_t> active;
        for (std::size_t r = 0; r < strata_.size(); ++r) {
            if (strata_[r].size) active.push_back(r);
        }
        std::shuffle(active.begin(), active.end(), rng);
        while (count) {
            for (const auto r : active) {
                if (takes[r] < strata_[r].size) {
                    ++takes[r];
                    if (--count == 0) break;
                }
            }
        }
    } else {
        // Randomized systematic rounding keeps each expected quota exact.
        auto remainder = std::uniform_int_distribution<std::size_t>(0, size_ - 1)(rng);
        for (std::size_t r = 0; r < strata_.size(); ++r) {
            remainder += count * strata_[r].size;
            takes[r] = remainder / size_;
            remainder %= size_;
        }
    }
    std::size_t begin = 0;
    for (std::size_t r = 0; r < strata_.size(); ++r) {
        draw(begin, strata_[r].size, takes[r]);
        begin += strata_[r].size;
    }
}

ReplayBatch ReplayBuffer::sample(std::size_t count, std::mt19937_64& prng) {
    if (count > max_batch_) {
        contract_error("replay sample exceeds maximum batch size");
    }
    if (count > size_) {
        contract_error("replay sample exceeds available rows");
    }
    draw_indices(count, options_.retention_mode == "legacy_stride" ? prng : sampling_rng_);
    const ReplayBatch batch =
        gather(std::span<const std::size_t>(sample_indices_.data(), count));
    for (std::size_t i = count; i > 0; --i) {
        const std::size_t swap_index = i - 1;
        const std::size_t first = sample_indices_[max_batch_ + 2 * swap_index];
        const std::size_t second = sample_indices_[max_batch_ + 2 * swap_index + 1];
        std::swap(permutation_[first], permutation_[second]);
    }
    return batch;
}

} // namespace leo_core

namespace leo_core {
// Once sealed the single occupied stratum is read only. Preserve physical slot
// order (including reservoir replacements) and release all unoccupied storage.
void ReplayBuffer::compact(std::size_t regime) {
    if (strata_.at(regime).size != size_) contract_error("mixed round replay");
    const auto trim = [&](auto& data, std::size_t width) {
        if (data.empty()) return;
        auto start = data.begin() + regime * quota_ * width;
        if (regime) std::move(start, start + size_ * width, data.begin());
        data.resize(size_ * width);
        data.shrink_to_fit();
    };
    trim(packet_traces_, 1);
    trim(states_, width_); trim(next_states_, width_);
    trim(legal_, 5); trim(next_legal_, 5);
    trim(rewards_, 1); trim(costs_, 1); trim(actions_, 1); trim(dones_, 1);
    trim(dt_s_, 1); trim(decision_time_s_, 1);
    trim(terminal_delivered_.storage, 1); trim(dispatch_externality_cost_.storage, 1);
    trim(regime_id_.storage, 1); trim(episode_id_.storage, 1);
    trim(cumulative_decision_time_s_.storage, 1); trim(global_index_.storage, 1);
    trim(log_prior_.storage, 5); trim(next_log_prior_.storage, 5);
    trim(edge_queue_targets_.storage, 8); trim(edge_queue_valid_.storage, 4);
    trim(next_has_prev_.storage, 1); trim(next_prev_action_.storage, 1);
    trim(next_prev_delta_s_.storage, 1); trim(next_prev_pmf_.storage, 17);
    trim(next_edge_ext_costs_.storage, 4);
    strata_.assign(1, Stratum{size_, 0});
    counters_.assign(1, ReplayCounters(counters_[regime]));
    quota_ = capacity_ = size_;
}

bool ReceiverOrder::observe(std::uint32_t flow, std::uint64_t sequence, bool steady) {
    if (!steady) return false;
    auto& maximum = maxima[flow];
    const bool reordered = sequence < maximum;
    maximum = std::max(maximum, sequence);
    return reordered;
}

void RoundStore::select(std::span<const PacketArrival> trace, double warmup, double horizon) {
    if (!emissions.empty() || !((warmup == 0 && horizon == 2) ||
                                (warmup == 2 && horizon == 20)))
        contract_error("invalid round collection windows");
    emissions.resize(horizon == 2 ? 1 : 5);
    std::vector<std::vector<std::uint32_t>> ids(emissions.size());
    for (std::size_t i = 0; i < trace.size(); ++i) {
        const auto t = trace[i].emit_time_s;
        if (t < warmup || t >= warmup + 2 * emissions.size()) continue;
        const auto w = static_cast<std::size_t>((t - warmup) / 2);
        const auto rank = ++emissions.at(w);
        if (rank <= 4096) ids[w].push_back(i);
        else if (auto j = edge_draw(seed, rank, {3, w, rank}); j < 4096) ids[w][j] = i;
    }
    std::vector<std::uint32_t> selected;
    for (const auto& window : ids) selected.insert(selected.end(), window.begin(), window.end());
    std::sort(selected.begin(), selected.end());
    samples.resize(selected.size());
    for (std::size_t i = 0; i < selected.size(); ++i) {
        auto& y = samples[i].y;
        y.trace = selected[i];
        y.flow = trace[y.trace].flow_id.value;
        y.emit_s = trace[y.trace].emit_time_s;
        y.episode = episode;
        y.regime = regime;
    }
}

Sample* RoundStore::find(std::uint32_t trace) {
    auto it = std::lower_bound(samples.begin(), samples.end(), trace,
        [](const Sample& x, auto id) { return x.y.trace < id; });
    return it == samples.end() || it->y.trace != trace ? nullptr : &*it;
}

void RoundStore::record(Sample& sample, double at, std::span<const float> x,
                        const ActionMask& legal, Action action, double probability, bool explored) {
    auto& y = sample.y;
    const auto a = static_cast<std::uint8_t>(action);
    if (closed || y.state || x.size() != 204 || legal[0] || a == 0 || !legal.at(a) ||
        !std::isfinite(at) || at < y.emit_s || !(probability > 0 && probability <= 1))
        contract_error("invalid terminal decision");
    const auto h = ++y.H;
    const auto slot = h <= 4 ? h - 1 : edge_draw(seed, h, {4, y.trace, h});
    if (slot >= 4) return;
    if (h <= 4) ++y.k;
    auto& d = sample.d[slot];
    std::copy(x.begin(), x.end(), d.x);
    d.age_s = at - y.emit_s;
    d.p_exec = probability;
    d.h = h;
    d.mask = 0;
    for (unsigned i = 1; i < 5; ++i) d.mask |= legal[i] << i;
    d.a = a;
    d.explored = explored;
}

void RoundStore::settle(Sample& sample, Fate fate, double at, bool reordered) {
    auto& y = sample.y;
    if (closed || y.state || fate >= Fate::count || !std::isfinite(at) || at < y.emit_s)
        contract_error("invalid or duplicate terminal outcome");
    y.fate = static_cast<std::uint8_t>(fate);
    y.state = fate == Fate::delivered ? 1 : fate == Fate::in_system_at_stop ? 3 : 2;
    if (y.state == 1) { y.T_s = at - y.emit_s; y.R = reordered; }
}

void RoundStore::close() {
    if (closed) return;
    if (replay) {
        replay->compact(regime);
        eligible.resize(replay->size());
        std::iota(eligible.begin(), eligible.end(), 0);
    } else {
        for (std::size_t i = 0; i < samples.size(); ++i) {
            auto& sample = samples[i];
            if (!sample.y.state)
                settle(sample, Fate::in_system_at_stop, sample.y.emit_s, false);
            if (sample.y.state != 3 && sample.y.k) eligible.push_back(i);
        }
    }
    closed = true;
}
} // namespace leo_core
