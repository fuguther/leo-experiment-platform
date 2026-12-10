#pragma once

#include "leo_core/routing.hpp"

#include <array>
#include <span>
#include <stdexcept>

namespace leo_core {

enum class ObservationKind : std::uint8_t { neighbor_1hop, flat_mean, gat, edge_tree };
enum class RewardKind : std::uint8_t { queue, distance_progress };
// Four parent rows in action transport order, each with three child rows.
inline constexpr std::size_t edge_parent_features = 14;
inline constexpr std::size_t edge_child_features = 7;
inline constexpr std::size_t edge_children = 3;
inline constexpr std::size_t edge_row_width =
    edge_parent_features + edge_children * edge_child_features + 1; // prior-only orbital slack
inline constexpr std::size_t edge_observation_width = 4 * edge_row_width;
// Robust layout: one extra parent feature (median downstream occupancy) and
// therefore three extra floats of trailing orbital slack shift per row.
inline constexpr std::size_t edge_parent_features_robust = edge_parent_features + 1;
inline constexpr std::size_t edge_row_width_robust =
    edge_parent_features_robust + edge_children * edge_child_features + 1;
inline constexpr std::size_t edge_observation_width_robust = 4 * edge_row_width_robust;
inline constexpr std::size_t edge_child_hidden = 8;

// Median of the already-sorted child occupancies.  A zero count is a physical
// absence and contributes zero; an even count uses the mean of the two central
// values, mirroring the robust parent feature in the Python layout.
[[nodiscard]] inline float edge_median_occupancy(
    const std::array<float, edge_children>& sorted_occupancies, std::size_t count) {
    if (count == 0) {
        return 0.0F;
    }
    const std::size_t middle = count / 2;
    return count % 2 != 0
        ? sorted_occupancies[middle]
        : 0.5F * (sorted_occupancies[middle - 1] + sorted_occupancies[middle]);
}
inline constexpr std::size_t graph_nodes = 32;
inline constexpr std::size_t graph_features = 18;
inline constexpr std::size_t graph_valid_feature = 7;
inline constexpr std::size_t observation_tail = 10;
inline constexpr std::size_t graph_adjacency_offset = graph_nodes * graph_features;
inline constexpr std::size_t graph_readout_offset = graph_adjacency_offset + graph_nodes * graph_nodes;
inline constexpr std::size_t graph_tail_offset = graph_readout_offset + 4 * graph_nodes;
inline constexpr std::size_t gat_observation_width = graph_tail_offset + observation_tail;

[[nodiscard]] constexpr std::size_t observation_width(ObservationKind kind) {
    switch (kind) {
    case ObservationKind::neighbor_1hop: return 26;
    case ObservationKind::flat_mean: return 14;
    case ObservationKind::gat: return gat_observation_width;
    case ObservationKind::edge_tree: return edge_observation_width;
    }
    throw std::logic_error("unknown observation kind");
}

struct ObservationView {
    const RouteView& route;
    GroundPoint subpoint, destination;
    Vec3 position_km;
    float access_load;
    std::uint32_t visible_cells, total_cells;
    Time control_ttl_s;
    std::uint32_t vis_k;
    Bits unbounded_queue_norm_bits;  // Positive scale used only for observations.
    bool edge_two_hop{};
    std::array<Vec3, 4> edge_peer_positions{};
    std::array<Bits, 4> edge_bits_since_adv{};
    double nominal_isl_rate_bps{};
    std::optional<Action> edge_previous_action{};
    std::array<float, 4> edge_orbital_slack{};
};

// Tail: [access load, qN, qS, qE, qW, visible fraction, 1,
// destination bearing sin/cos, distance / 20000 km]. For flat contracts,
// keep the own-state seven features first, then cache groups, then destination.
// Each cache group is [mean ISL queue ratio, access load, visible count / 10,
// AoI / TTL]. Missing cache groups are all zero, a physical absence.
// GAT blocks: features[32,18], adjacency[dst,src], readout[4,32], tail[10].
// Root index 0, then arrived origins ordered by (hops, AoI, id). Feature layout
// follows the old Py model. Readout uses a deterministic static first direction.
class ObservationBuilder {
public:
    explicit ObservationBuilder(std::uint32_t satellites,
                                bool edge_robust_agg = false);
    void build(ObservationKind kind, const ObservationView& view,
               std::span<float> output);

private:
    bool edge_robust_agg_{false};
    std::vector<SatId> queue_;
    std::vector<std::int8_t> first_direction_;
    std::vector<std::uint32_t> bfs_stamp_;
    std::vector<std::uint32_t> selected_stamp_;
    std::vector<std::uint8_t> selected_slot_;
    std::uint32_t bfs_epoch_{0};
    std::uint32_t selected_epoch_{0};
};

struct RewardConfig {
    RewardKind kind = RewardKind::queue;
    float queue_weight = 20;
    float queue_beta_per_s = 200;
    float forward_penalty = -20;
    float delivery_reward = 50;
    float drop_reward = -50;
    float progress_per_km = 0.01f;
};

struct RewardInput {
    Time wait_s;
    double distance_before_km, distance_after_km;
    std::optional<Fate> terminal;
};
[[nodiscard]] float reward(const RewardConfig& config, const RewardInput& input);
[[nodiscard]] float normalized_wait_cost(Time wait_s, Time norm_s);

} // namespace leo_core
