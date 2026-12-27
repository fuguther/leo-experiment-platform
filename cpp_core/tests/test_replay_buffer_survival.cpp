#include "leo_core/replay_buffer.hpp"

#include <array>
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
