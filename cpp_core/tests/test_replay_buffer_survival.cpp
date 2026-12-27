#include "leo_core/replay_buffer.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Exception, class Function>
void expect_throw(Function&& function, const char* message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

Transition make_transition(std::span<const float> state,
                           std::span<const float> next,
                           bool done, float dt_s,
                           float decision_time_s,
                           float reward) {
    ActionMask next_legal{};
    next_legal[index(Action::deliver)] = true;
    Transition transition{state, next, Action::deliver, reward, next_legal, done};
    transition.dt_s = dt_s;
    transition.decision_time_s = decision_time_s;
    return transition;
}

void test_stride_and_terminal_retention() {
    ReplayBuffer buffer(32, 2, 8, false, false, 5);
    const std::array<float, 2> state{1.0F, 2.0F};
    const std::array<float, 2> next{3.0F, 4.0F};
    for (std::uint32_t i = 0; i < 11; ++i) {
        const Transition transition = make_transition(
            state, next, false, 0.01F + 0.001F * static_cast<float>(i),
            0.1F * static_cast<float>(i), 0.0F);
        buffer.add(transition);
    }
    require(buffer.size() == 3,
            "stride=5 did not retain the first, sixth, and eleventh nonterminal rows");
    const std::vector<std::size_t> indices{0, 1, 2};
    const ReplayBatch batch = buffer.sample(indices);
    require(batch.dt_s.size() == 3 && batch.decision_time_s.size() == 3,
            "survival timing metadata missing from replay batch");
    require(std::abs(batch.dt_s[0] - 0.01F) < 1e-7F &&
                std::abs(batch.dt_s[1] - 0.015F) < 1e-7F &&
                std::abs(batch.dt_s[2] - 0.02F) < 1e-7F,
            "dt_s round-trip or stride selection mismatch");
    require(std::abs(batch.decision_time_s[0] - 0.0F) < 1e-7F &&
                std::abs(batch.decision_time_s[1] - 0.5F) < 1e-7F &&
                std::abs(batch.decision_time_s[2] - 1.0F) < 1e-7F,
            "decision_time_s round-trip or stride selection mismatch");
    require(std::abs(buffer.span_s() - 1.0) < 1e-6,
            "span_s did not cover retained nonterminal rows");

    const Transition terminal = make_transition(
        state, next, true, 0.2F, 1.5F, 1.0F);
    buffer.add(terminal);
    require(buffer.size() == 4,
            "terminal transition was skipped by the stride gate");
    const std::vector<std::size_t> terminal_index{3};
    const ReplayBatch terminal_batch = buffer.sample(terminal_index);
    require(terminal_batch.dones[0] == 1 &&
                terminal_batch.rewards[0] == 1.0F,
            "terminal transition did not retain its outcome");
    require(terminal_batch.dt_s[0] == 0.2F &&
                terminal_batch.decision_time_s[0] == 1.5F,
            "terminal dt_s/decision_time_s round-trip mismatch");
    require(std::abs(buffer.span_s() - 1.5) < 1e-6,
            "span_s ignored a retained terminal row");
}

void test_span_ring_wrap_and_defaults() {
    ReplayBuffer wrapped(3, 2, 2);
    const std::array<float, 2> state{0.0F, 0.0F};
    const std::array<float, 2> next{1.0F, 1.0F};
    ActionMask mask{};
    mask[index(Action::deliver)] = true;
    Transition legacy{state, next, Action::deliver, 1.0F, mask, true};
    require(legacy.dt_s == 0.0F && legacy.decision_time_s == 0.0F,
            "legacy Transition aggregate defaults changed");
    wrapped.add(legacy);
    for (std::uint32_t i = 1; i < 4; ++i) {
        wrapped.add(make_transition(
            state, next, true, 0.01F, 0.25F * static_cast<float>(i), 1.0F));
    }
    require(wrapped.size() == 3, "ring capacity mismatch");
    require(std::abs(wrapped.span_s() - 0.5) < 1e-6,
            "span_s must use retained ring rows only");
    const std::vector<std::size_t> oldest{0};
    const ReplayBatch batch = wrapped.sample(oldest);
    require(batch.decision_time_s[0] == 0.25F,
            "ring logical oldest row mismatch");
}

void test_outcome_independent_retention() {
    const std::array<float, 1> state{};
    std::mt19937_64 outcomes(103), sampling(9);
    const auto initial_rng = sampling;
    std::size_t terminals = 0, legacy_terminals = 0, legacy_size = 0;
    for (std::size_t seed = 0; seed < 64; ++seed) {
        ReplayOptions options;
        options.retention_mode = "unbiased_equal_prob";
        ReplayBuffer reservoir(200, 1, 200, false, false, 5, options, seed);
        ReplayBuffer inverse(200, 1, 200, false, false, 5, options, seed);
        ReplayBuffer legacy(2000, 1, 1, false, false, 5);
        for (std::size_t i = 0; i < 2000; ++i) {
            const bool done = std::bernoulli_distribution(0.1)(outcomes);
            auto row = make_transition(state, state, done, 0, 0, 0);
            row.global_index = i;
            reservoir.add(row);
            legacy.add(row);
            row.done = !done;
            row.terminal_delivered = row.done;
            row.reward = -2;
            row.action = Action::north;
            inverse.add(row);
            if (i % 100 == 0) (void)inverse.sample(1, sampling);
        }
        const auto batch = reservoir.sample(200, sampling);
        const auto flipped = inverse.sample(200, sampling);
        std::set<std::uint64_t> ids(batch.global_index.begin(), batch.global_index.end());
        require(ids.size() == 200 &&
                ids == std::set<std::uint64_t>(flipped.global_index.begin(), flipped.global_index.end()),
                "retention depends on outcomes or sampling");
        terminals += std::count(batch.dones.begin(), batch.dones.end(), 1);
        legacy_terminals += legacy.counters()[0].retained_terminal;
        legacy_size += legacy.size();
        require(reservoir.counters()[0].attempted == 2000 &&
                reservoir.counters()[0].attempted_terminal == legacy.counters()[0].retained_terminal,
                "attempt counters disagree");
    }
    require(sampling == initial_rng, "unbiased replay consumed exploration RNG");
    require(std::abs(terminals / 12800.0 - 0.1) < 0.012, "biased reservoir terminal fraction");
    require(std::abs(static_cast<double>(legacy_terminals) / legacy_size - 0.357) < 0.012,
            "legacy stride-5 distortion changed");
}

void test_legacy_span_rounding() {
    const std::array<float, 1> state{};
    ReplayBuffer buffer(2, 1, 2);
    for (double time : {0.01, 1.99}) {
        auto row = make_transition(state, state, true, 0, static_cast<float>(time), 0);
        row.cumulative_decision_time_s = time;
        buffer.add(row);
    }
    require(buffer.span_s() == static_cast<double>(1.99F) - 0.01F,
            "legacy single-episode telemetry changed bits");
    const auto batch = buffer.sample(std::array<std::size_t, 2>{0, 1});
    require(batch.cumulative_decision_time_s[1] == 1.99,
            "cumulative column lost precision");
}

void test_stratified_sampling() {
    const std::array<float, 1> state{};
    std::mt19937_64 rng(9);
    for (const auto* eviction : {"ring", "reservoir"}) {
        for (const auto* sampling : {"balanced", "proportional"}) {
            ReplayOptions options{"unbiased_equal_prob", 1.0, 4, eviction, sampling};
            ReplayBuffer buffer(32, 1, 12, false, false, 1, options, 42);
            require(buffer.sample(0, rng).count == 0, "empty stratified draw failed");
            for (unsigned i = 0; i < 104; ++i) {
                auto row = make_transition(state, state, true, 0, 0, 0);
                row.regime_id = i < 4 ? 3 : 0;
                row.global_index = i;
                buffer.add(row);
            }
            auto batch = buffer.sample(6, rng);
            const auto expected = options.sampling == "balanced" ? 3U : 2U;
            require(buffer.counters()[3].sampled == expected &&
                    std::count(batch.regime_id.begin(), batch.regime_id.end(), 3) == expected,
                    "incorrect stratum quota");
            batch = buffer.sample(12, rng);
            std::set<std::uint64_t> ids(batch.global_index.begin(), batch.global_index.end());
            require(ids.size() == 12 && *ids.begin() == 0 && ids.count(1) &&
                    ids.count(2) && ids.count(3), "stratum overwrite or duplicate draw");
            require(buffer.counters()[3].sampled == expected + 4 &&
                    buffer.counters()[0].attempted == 100, "shortfall redistribution failed");
        }
    }
    ReplayOptions options{"unbiased_equal_prob", 0.2, 1, "ring", "balanced"};
    ReplayBuffer ring(32, 1, 8, false, false, 1, options, 42);
    for (int i = 0; i < 50000; ++i) {
        ring.add(make_transition(state, state, i % 10 == 0, 0, 0, 0));
    }
    const auto stats = ring.counters()[0];
    require(std::abs(stats.retained / 50000.0 - 0.2) < 0.01 &&
            std::abs(stats.retained_terminal / 5000.0 - 0.2) < 0.02,
            "ring retention rate depends on terminal status");
}

void test_validation_and_constructor_contracts() {
    const std::array<float, 2> state{0.0F, 1.0F};
    const std::array<float, 2> next{2.0F, 3.0F};
    ReplayBuffer buffer(4, 2, 2);
    Transition negative = make_transition(state, next, false, -0.1F, 0.0F, 0.0F);
    expect_throw<std::invalid_argument>(
        [&] { buffer.add(negative); },
        "negative dt_s was accepted");
    Transition nan_dt = make_transition(
        state, next, false, std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F);
    expect_throw<std::invalid_argument>(
        [&] { buffer.add(nan_dt); },
        "NaN dt_s was accepted");
    Transition bad_time = make_transition(
        state, next, false, 0.0F, std::numeric_limits<float>::infinity(), 0.0F);
    expect_throw<std::invalid_argument>(
        [&] { buffer.add(bad_time); },
        "non-finite decision_time_s was accepted");
    expect_throw<std::invalid_argument>(
        [] { ReplayBuffer invalid(4, 2, 2, false, false, 0); },
        "zero insert stride was accepted");
    require(buffer.size() == 0,
            "rejected transitions mutated replay storage");
}

} // namespace

int main() {
    try {
        test_outcome_independent_retention();
        test_legacy_span_rounding();
        test_stratified_sampling();
        test_stride_and_terminal_retention();
        test_span_ring_wrap_and_defaults();
        test_validation_and_constructor_contracts();
        std::cout << "replay_buffer_survival=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "replay_buffer_survival=fail: " << error.what() << '\n';
        return 1;
    }
}
