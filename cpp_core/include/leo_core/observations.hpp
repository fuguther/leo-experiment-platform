#pragma once

#include "leo_core/routing.hpp"

#include <array>
#include <span>
#include <stdexcept>

namespace leo_core {

enum class ObservationKind : std::uint8_t { neighbor_1hop, flat_mean, gat, edge_tree, flat_edge_slots };
enum class RewardKind : std::uint8_t { queue, distance_progress, excess_delay, delivery_prob, orbital_excess_delay };
inline constexpr std::size_t flat_edge_slot_features = 14;
inline constexpr std::size_t flat_edge_slots_observation_width = 4 + 4 * flat_edge_slot_features; // 60
// Four parent rows in action transport order, each with three child rows.
inline constexpr std::size_t edge_parent_features = 14;
inline constexpr std::size_t edge_child_features = 7;
inline constexpr std::size_t edge_children = 3;
inline constexpr std::size_t edge_row_width =
    edge_parent_features + edge_children * edge_child_features + 1; // prior-only orbital slack
inline constexpr std::size_t edge_observation_width = 4 * edge_row_width;
// Optional parent-row extension: [potential slack, local queue slope] after the
// fourteen base parent features. The trailing prior-only slack is retained.
inline constexpr std::size_t edge_extra_parent_features = 2;
inline constexpr std::size_t edge_extended_row_width =
    edge_row_width + edge_extra_parent_features;
inline constexpr std::size_t edge_extended_observation_width =
    4 * edge_extended_row_width;
inline constexpr std::size_t edge_best_row_width = edge_extended_row_width + 2;
inline constexpr std::size_t edge_horizon_width = 2;
inline constexpr std::size_t edge_child_hidden = 8;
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
    case ObservationKind::flat_edge_slots: return flat_edge_slots_observation_width;
    }
    throw std::logic_error("unknown observation kind");
}

struct EdgeHistory {
    std::uint32_t sat[8]{};
    std::uint8_t next{}, count{};
    void push(SatId id) {
        sat[next] = id.value;
        next = (next + 1) % 8;
        if (count < 8) ++count;
    }
    std::pair<unsigned, unsigned> visits(SatId id) const {
        unsigned n = 0, nearest = 0;
        for (unsigned lag = 1; lag <= count; ++lag) {
            if (sat[(next + 8 - lag) % 8] == id.value) {
                if (!n++) nearest = lag;
            }
        }
        return {n, nearest};
    }
};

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
    bool edge_use_slack_and_slope{};
    std::array<float, 4> edge_queue_slope{};

    std::array<float, 4> edge_delta_q{};
    bool edge_best{};
    bool edge_mask_illegal{};
    ActionMask edge_legal{false, true, true, true, true};
    std::array<double, 4> edge_tau_s{};
    // The predictor already includes control bits. Keep RouteView links intact
    // for action masks, routing, and auxiliary targets.
    bool use_predicted_queue{};
    bool edge_horizon_features{};
    std::span<const std::uint32_t> orbital_hops{};

    const EdgeHistory* history{};
    double age_s{}, ddv_tau_max_s{};
    std::array<double, 4> prices{};
    [[nodiscard]] std::size_t edge_width() const {
        if (history) return 51;
        return (edge_best ? edge_best_row_width :
                edge_use_slack_and_slope ? edge_extended_row_width : edge_row_width)
            + (edge_horizon_features ? edge_horizon_width : 0U);
    }

    [[nodiscard]] double local_waiting(std::size_t dir, bool include_control) const {
        if (use_predicted_queue) {
            return static_cast<double>(route.ddv_predicted_waiting_bits[dir]);
        }
        const auto& link = route.links[dir];
        return static_cast<double>(link.waiting_bits) +
               (include_control ? static_cast<double>(link.waiting_control_bits) : 0.0);
    }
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
    explicit ObservationBuilder(std::uint32_t satellites);
    void build(ObservationKind kind, const ObservationView& view,
               std::span<float> output);

private:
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
    double excess_delay_s = 0.0;
    Time cost_norm_s = 0.050;
};
[[nodiscard]] float reward(const RewardConfig& config, const RewardInput& input);
[[nodiscard]] float normalized_wait_cost(Time wait_s, Time norm_s);

} // namespace leo_core
