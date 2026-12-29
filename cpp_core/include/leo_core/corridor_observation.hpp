#pragma once

#include "leo_core/corridor_path.hpp"

#include <array>
#include <cstdint>
#include <vector>
#include <optional>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace leo_core {

inline constexpr unsigned corridor_flow_features = 16;
inline constexpr unsigned corridor_path_features = 32;

struct CorridorSelection {
    unsigned sat{};
    unsigned src_cell{};
    unsigned dst_cell{};
    unsigned flow_id{};
    unsigned action{};
};

struct CorridorEdgeSnapshot {
    unsigned u{};
    unsigned v{};
    float util_frac{};
    float queue_occ{};
    float drop_rate{};
};

struct CorridorCriticSnapshot {
    std::uint64_t epoch{};
    Time time_s{};
    std::uint64_t delta_emitted{};
    std::uint64_t delta_delivered{};
    std::uint64_t delta_isl_drops{};
    std::uint64_t delta_repair_drops{};
    std::uint64_t delta_reordered{};
    std::uint64_t delta_switches{};
    double delta_delay_sum_s{};
    double delta_max_delay_s{};
    // Steady-cohort (emit_time_s >= warmup_s) exact counters for zero-leakage DR & risk reward.
    std::uint64_t delta_steady_emitted{};
    std::uint64_t delta_steady_delivered{};
    std::uint64_t delta_steady_isl_drops{};
    std::uint64_t delta_steady_repair_drops{};
    std::uint64_t delta_steady_access_drops{};
    std::uint64_t delta_steady_reordered{};
    double delta_steady_delay_sum_s{};
    double delta_steady_tail_excess_s{}; // Sum over steady delivered of max(0, delay - 0.22s)
    std::vector<CorridorEdgeSnapshot> active_edges;
};

struct CorridorActorExtras {
    std::vector<float> flow_extra_x, path_extra_x;
    std::vector<std::uint64_t> candidate_path_hashes;
    std::vector<std::uint8_t> present, reason;
    std::vector<std::int32_t> local_flow, local_slot, local_edge;
    std::vector<std::uint32_t> installed_flow, installed_edge, episode_generation;
};

struct CorridorEpochBatch {
    bool done{false};
    std::uint64_t epoch{};
    Time time_s{};
    unsigned num_flows{};
    unsigned max_slots{};
    std::vector<std::array<unsigned, 4>> flow_keys;
    std::vector<float> flow_x;
    std::vector<float> path_x;
    std::vector<std::uint8_t> valid;
    std::vector<std::int32_t> keep_slot;
    std::vector<std::vector<CorridorPath>> candidate_paths;
    CorridorCriticSnapshot critic;
    std::optional<CorridorActorExtras> actor;
};

struct CorridorPathTelemetry {
    double ewma_wait{};
    double slope{};
    double bottleneck_frac{};
    double timeout_ewma{};
    Time sampled{-infinity};
    Time received{-infinity};
    Time last_timeout{-infinity};
    bool repaired{false};
    bool localized_wait{false};
    std::uint32_t probes_sent{};
    std::uint32_t probes_received{};
    std::uint32_t probes_timed_out{};
};

[[nodiscard]] std::uint64_t corridor_path_hash(const CorridorPath& path) noexcept;
[[nodiscard]] float corridor_clip_feature(double value) noexcept;

struct IngressMemory {
    std::map<std::uint64_t, CorridorPath> paths;
    std::map<std::tuple<unsigned, unsigned, unsigned, std::uint64_t>, CorridorPathTelemetry> reports;
    void remember(std::uint64_t hash, const CorridorPath&);
    void snapshot(unsigned src, unsigned dst, unsigned flow,
                  const std::map<std::uint64_t, CorridorPathTelemetry>&, Time now);
};

bool legal_from_ingress(const CorridorPath&, bool exit_down,
                        const std::set<std::pair<unsigned, unsigned>>& failed);
void init_actor(CorridorEpochBatch&);
void append_actor_row(CorridorEpochBatch&, unsigned row, const CorridorPath& installed,
                      const IngressMemory&, Time now, std::uint64_t salt,
                      const std::vector<std::uint8_t>& legal, bool locked, bool repaired,
                      bool expiring, std::uint32_t generation);

} // namespace leo_core
