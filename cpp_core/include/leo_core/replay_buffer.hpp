#pragma once

#include "leo_core/types.hpp"

#include <array>
#include <memory>
#include <unordered_map>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace leo_core {

struct ReplayOptions {
    std::string retention_mode = "legacy_stride";
    double retention_prob = 0.2;
    std::size_t strata = 1;
    std::string eviction = "reservoir";
    std::string sampling = "balanced";
    bool operator==(const ReplayOptions&) const = default;
};

struct ReplayCounters {
    // Cumulative admissions count replacements too, not just resident rows.
    std::uint64_t attempted{}, retained{}, attempted_terminal{}, retained_terminal{}, sampled{};
};

struct Transition {
    std::span<const float> state, next_state;
    Action action;
    float reward;
    ActionMask next_legal;
    bool done;
    float cost{};
    std::span<const float> log_prior{}, next_log_prior{}, edge_queue_targets{};
    std::span<const std::uint8_t> edge_queue_valid{};
    ActionMask legal{};
    float dt_s = 0.0F;             // decision -> settlement/next decision, seconds
    float decision_time_s = 0.0F;  // absolute sim time at decision, span telemetry
    std::uint8_t terminal_delivered{};
    float dispatch_externality_cost{};
    std::uint16_t regime_id{};
    std::uint32_t episode_id{};
    double cumulative_decision_time_s{};
    std::uint64_t global_index{};
    std::uint32_t packet_trace{};
    // Optional SDS-RL successor selector context. Only populated when the
    // replay buffer was created with with_sdsrl_context=true.
    std::uint8_t next_has_prev{};
    std::uint8_t next_prev_action{};
    double next_prev_delta_s{};
    std::span<const float> next_prev_pmf{};
    std::span<const double> next_edge_ext_costs{};
};

struct ReplayBatch {
    std::size_t count, width;
    std::span<const float> states, next_states, rewards;
    std::span<const std::uint8_t> actions, dones, next_legal;
    std::span<const float> costs;
    std::span<const float> log_prior{}, next_log_prior{}, edge_queue_targets{};
    std::span<const std::uint8_t> edge_queue_valid{};
    std::span<const std::uint8_t> legal;
    std::span<const float> dt_s{}, decision_time_s{};
    std::span<const std::uint8_t> terminal_delivered{};
    std::span<const float> dispatch_externality_cost{};
    std::span<const std::uint16_t> regime_id{};
    std::span<const std::uint32_t> episode_id{};
    std::span<const double> cumulative_decision_time_s{};
    std::span<const std::uint64_t> global_index{};
    std::span<const std::uint8_t> next_has_prev{}, next_prev_action{};
    std::span<const double> next_prev_delta_s{};
    std::span<const float> next_prev_pmf{};
    std::span<const double> next_edge_ext_costs{};
};

class ReplayBuffer {
public:
    ReplayBuffer(std::size_t capacity, std::size_t width, std::size_t max_batch,
                 bool with_prior = false, bool with_edge_targets = false,
                 std::size_t insert_stride = 1, ReplayOptions options = {},
                 std::uint64_t seed = 0, bool with_sdsrl_context = false);
    [[nodiscard]] std::span<const ReplayCounters> counters() const { return counters_; }
    [[nodiscard]] std::size_t seen() const { return seen_; }
    void compact(std::size_t regime);
    void track_packets() { packet_traces_.resize(capacity_); }
    const std::vector<std::uint32_t>& packet_traces() const { return packet_traces_; }
    void add(const Transition& transition);
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] double span_s() const;
    // Logical rows grouped by stratum, oldest first within rings. Both overloads
    // gather into preallocated contiguous storage. Random sampling draws
    // without replacement. Views are overwritten by the next sample call.
    [[nodiscard]] ReplayBatch sample(std::span<const std::size_t> indices);
    [[nodiscard]] ReplayBatch sample(std::size_t count, std::mt19937_64& prng);

private:
    template<class T, std::size_t Width>
    struct OptionalRows {
        std::vector<T> storage, sampled;

        OptionalRows(bool enabled, std::size_t capacity, std::size_t max_batch);
        void add(std::size_t row, std::span<const T> values);
        void gather(std::size_t source, std::size_t dest);
        [[nodiscard]] std::span<const T> batch(std::size_t count) const;
    };
    struct Stratum {
        std::size_t size{}, cursor{};
    };
    std::size_t physical_row(std::size_t logical) const;
    ReplayBatch gather(std::span<const std::size_t> indices);
    void draw_indices(std::size_t count, std::mt19937_64& rng);

    std::size_t capacity_, width_, max_batch_, size_{}, quota_{};
    ReplayOptions options_;
    std::vector<Stratum> strata_;
    std::vector<ReplayCounters> counters_;
    std::mt19937_64 retention_rng_, sampling_rng_;
    std::size_t insert_stride_{1}, seen_{};
    std::vector<float> states_, next_states_, rewards_, costs_;
    std::vector<float> dt_s_, decision_time_s_;
    std::vector<std::uint8_t> actions_, dones_, next_legal_, legal_;
    std::vector<float> sample_states_, sample_next_states_, sample_rewards_, sample_costs_;
    std::vector<float> sample_dt_s_, sample_decision_time_s_;
    std::vector<std::uint8_t> sample_actions_, sample_dones_, sample_next_legal_,
        sample_legal_;
    std::vector<std::uint32_t> packet_traces_;
    std::vector<std::size_t> sample_indices_, permutation_;
    OptionalRows<std::uint8_t, 1> terminal_delivered_;
    OptionalRows<float, 1> dispatch_externality_cost_;
    OptionalRows<std::uint16_t, 1> regime_id_;
    OptionalRows<std::uint32_t, 1> episode_id_;
    OptionalRows<double, 1> cumulative_decision_time_s_;
    OptionalRows<std::uint64_t, 1> global_index_;
    OptionalRows<float, 5> log_prior_, next_log_prior_;
    OptionalRows<float, 8> edge_queue_targets_;
    OptionalRows<std::uint8_t, 4> edge_queue_valid_;
    bool with_sdsrl_context_{};
    OptionalRows<std::uint8_t, 1> next_has_prev_, next_prev_action_;
    OptionalRows<double, 1> next_prev_delta_s_;
    OptionalRows<float, 17> next_prev_pmf_;
    OptionalRows<double, 4> next_edge_ext_costs_;
};


struct Decision {
    float x[204]{};
    double age_s{}, p_exec{};
    std::uint32_t h{};
    std::uint8_t mask{}, a{}, explored{}, pad{};
};
struct PacketLabel {
    double emit_s{}, T_s{};
    std::uint32_t trace{}, episode{}, H{}, flow{};
    std::uint16_t regime{};
    std::uint8_t state{}, fate{}, R{}, k{};
    std::uint16_t pad{};
};
struct Sample { PacketLabel y{}; Decision d[4]{}; };
static_assert(sizeof(Decision)==840 && sizeof(PacketLabel)==40 && sizeof(Sample)==3400);

struct ReceiverOrder {
    std::unordered_map<std::uint32_t, std::uint64_t> maxima;
    bool observe(std::uint32_t flow, std::uint64_t sequence, bool steady);
};

struct RoundStore {
    std::uint64_t seed{};
    std::uint32_t episode{};
    std::uint16_t regime{};
    std::string digest;
    std::vector<std::size_t> emissions, eligible;
    std::vector<Sample> samples;
    std::unique_ptr<ReplayBuffer> replay;
    bool closed{};

    void select(std::span<const PacketArrival> trace, double warmup, double horizon);
    Sample* find(std::uint32_t trace);
    void record(Sample& sample, double at, std::span<const float> x,
                const ActionMask& legal, Action action, double probability, bool explored);
    void settle(Sample& sample, Fate fate, double at, bool reordered);
    void close();
};
} // namespace leo_core
