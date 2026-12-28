#include "leo_core/dead_end.hpp"
#include "leo_core/observations.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace leo_core {
namespace {

constexpr double distance_scale_km = 20'000.0;
constexpr double earth_radius_km_observation = 6371.0;
constexpr double position_scale_km = 7000.0;

[[noreturn]] void contract_error(std::string_view message) {
    throw std::invalid_argument(std::string(message));
}

bool finite(double value) {
    return std::isfinite(value);
}

std::size_t visible_count(std::span<const std::uint64_t> words) {
    std::size_t count = 0;
    for (const std::uint64_t word : words) {
        count += static_cast<std::size_t>(std::popcount(word));
    }
    return count;
}

float saturated_unit_ratio(double numerator, double denominator,
                            std::string_view what) {
    if (!finite(numerator) || !finite(denominator) || numerator < 0.0 ||
        denominator <= 0.0) {
        contract_error(what);
    }
    // Saturation is part of the documented normalized observation contract.
    return static_cast<float>(std::min(1.0, numerator / denominator));
}

void validate_view(const ObservationView& view) {
    // Parsed configuration and Worker 2 cache payloads are trusted here. These
    // checks cover internal state needed for safe arithmetic and indexing.
    if (!finite(view.position_km.x) || !finite(view.position_km.y) ||
        !finite(view.position_km.z) || !finite(view.access_load) ||
        !finite(view.route.now)) {
        contract_error("observation geometry or load is non-finite");
    }
    if (view.access_load < 0.0F) {
        contract_error("access load is negative");
    }
    if (view.total_cells == 0 || view.visible_cells > view.total_cells) {
        contract_error("visible cell count is inconsistent with total cells");
    }
}

float normalized_queue(double waiting_bits, Bits buffer_bits, bool available,
                       Bits unbounded_norm) {
    if (waiting_bits < 0 || buffer_bits < 0) {
        contract_error("link queue values cannot be negative");
    }
    if (!available) {
        return 1.0F;
    }
    const Bits denominator = buffer_bits > 0 ? buffer_bits : unbounded_norm;
    return saturated_unit_ratio(waiting_bits, static_cast<double>(denominator),
                                "link queue ratio is invalid");
}

std::array<float, 7> own_features(const ObservationView& view,
                                   bool include_control = false) {
    std::array<float, 7> features{};
    features[0] = view.access_load;
    for (std::size_t direction = 0; direction < 4; ++direction) {
        const LinkState& link = view.route.links[direction];
        if (link.waiting_bits < 0 || (include_control && link.waiting_control_bits < 0)) {
            contract_error("link queue values cannot be negative");
        }
        const double waiting = view.local_waiting(direction, include_control);
        const bool available = link.available && (!include_control || std::isfinite(link.delay_s));
        features[direction + 1] = normalized_queue(
            waiting, link.buffer_bits, available, view.unbounded_queue_norm_bits);
    }
    features[5] = saturated_unit_ratio(
        static_cast<double>(view.visible_cells),
        static_cast<double>(view.total_cells), "visible-cell ratio is invalid");
    features[6] = 1.0F;
    return features;
}

std::array<float, 4> origin_features(const CacheEntry& entry,
                                     const ObservationView& view) {
    const Advertisement& advertisement = entry.advertisement;
    if (advertisement.access_load < 0.0F) {
        contract_error("advertised access load is negative");
    }
    Bits queue_sum = 0;
    Bits effective_buffer_sum = 0;
    for (std::size_t port = 0; port < advertisement.queue_bits.size(); ++port) {
        const Bits queue = advertisement.queue_bits[port];
        if (queue > std::numeric_limits<Bits>::max() - queue_sum) {
            contract_error("advertised queue sum overflows");
        }
        queue_sum += queue;
        const Bits port_capacity =
            advertisement.buffer_bits[port] > 0
                ? advertisement.buffer_bits[port]
                : view.unbounded_queue_norm_bits;
        if (port_capacity >
            std::numeric_limits<Bits>::max() - effective_buffer_sum) {
            contract_error("advertised effective buffer sum overflows");
        }
        effective_buffer_sum += port_capacity;
    }
    const double aoi = entry.aoi(view.route.now);
    const double ttl = advertisement.expires_at - advertisement.generated_at;
    const double denominator = static_cast<double>(effective_buffer_sum);
    return {saturated_unit_ratio(
                static_cast<double>(queue_sum), denominator,
                "advertised queue ratio is invalid"),
            advertisement.access_load,
            saturated_unit_ratio(
                static_cast<double>(visible_count(advertisement.serve_cells)), 10.0,
                "advertised visible-cell count is invalid"),
            saturated_unit_ratio(aoi, ttl, "advertised AoI is invalid")};
}

std::array<float, 3> destination_features(const ObservationView& view) {
    constexpr double degrees_to_radians =
        3.141592653589793238462643383279502884 / 180.0;
    const double sat_lat = view.subpoint.lat_deg * degrees_to_radians;
    const double sat_lon = view.subpoint.lon_deg * degrees_to_radians;
    const double dst_lat = view.destination.lat_deg * degrees_to_radians;
    const double dst_lon = view.destination.lon_deg * degrees_to_radians;

    const double dx =
        earth_radius_km_observation * std::cos(dst_lat) * std::cos(dst_lon) -
        earth_radius_km_observation * std::cos(sat_lat) * std::cos(sat_lon);
    const double dy =
        earth_radius_km_observation * std::cos(dst_lat) * std::sin(dst_lon) -
        earth_radius_km_observation * std::cos(sat_lat) * std::sin(sat_lon);
    const double dz =
        earth_radius_km_observation * std::sin(dst_lat) -
        earth_radius_km_observation * std::sin(sat_lat);
    const double east = -std::sin(sat_lon) * dx + std::cos(sat_lon) * dy;
    const double north =
        -std::sin(sat_lat) * std::cos(sat_lon) * dx -
        std::sin(sat_lat) * std::sin(sat_lon) * dy + std::cos(sat_lat) * dz;
    const double bearing = std::atan2(east, north);

    const double delta_lat = dst_lat - sat_lat;
    const double delta_lon = dst_lon - sat_lon;
    const double haversine =
        std::sin(delta_lat / 2.0) * std::sin(delta_lat / 2.0) +
        std::cos(sat_lat) * std::cos(dst_lat) *
            std::sin(delta_lon / 2.0) * std::sin(delta_lon / 2.0);
    // Haversine bounds absorb floating-point roundoff at antipodal points.
    const double haversine_roundoff_bounded =
        std::clamp(haversine, 0.0, 1.0);
    const double distance = 2.0 * earth_radius_km_observation *
                            std::asin(std::sqrt(haversine_roundoff_bounded));
    return {static_cast<float>(std::sin(bearing)),
            static_cast<float>(std::cos(bearing)),
            static_cast<float>(std::min(1.0, distance / distance_scale_km))};
}

std::optional<CacheEntry> valid_lookup(const ObservationView& view, SatId origin,
                                       std::uint32_t max_hops) {
    std::optional<CacheEntry> entry = view.route.cache.lookup(origin, view.route.now);
    if (!entry) {
        return std::nullopt;
    }
    if (entry->hops > max_hops) {
        return std::nullopt;
    }
    return entry;
}

void fill_destination(std::span<float> output, std::size_t offset,
                      const ObservationView& view) {
    const std::array<float, 3> destination = destination_features(view);
    std::copy(destination.begin(), destination.end(), output.data() + offset);
}

void build_neighbor(const ObservationView& view, std::span<float> output) {
    std::fill(output.begin(), output.end(), 0.0F);
    const std::array<float, 7> own = own_features(view);
    std::copy(own.begin(), own.end(), output.begin());

    // Cache-group slots are fixed coordinates in natural N/S/E/W order.
    const Neighbors& neighbors = view.route.topology.neighbors(view.route.sat);
    for (std::size_t direction = 0; direction < neighbors.size(); ++direction) {
        if (!neighbors[direction]) {
            continue;
        }
        const std::optional<CacheEntry> entry =
            valid_lookup(view, *neighbors[direction], 1);
        if (!entry) {
            continue;
        }
        const std::array<float, 4> features = origin_features(*entry, view);
        std::copy(features.begin(), features.end(),
                  output.data() + 7 + direction * 4);
    }
    fill_destination(output, 23, view);
}

void build_flat_mean(const ObservationView& view, std::span<float> output) {
    std::fill(output.begin(), output.end(), 0.0F);
    const std::array<float, 7> own = own_features(view);
    std::copy(own.begin(), own.end(), output.begin());

    std::array<double, 4> sum{};
    std::size_t count = 0;
    for (SatId origin : view.route.cache.known_origins()) {
        if (origin == view.route.sat) {
            continue;
        }
        const std::optional<CacheEntry> entry =
            valid_lookup(view, origin, view.vis_k);
        if (!entry) {
            continue;
        }
        const std::array<float, 4> features = origin_features(*entry, view);
        for (std::size_t i = 0; i < features.size(); ++i) {
            sum[i] += features[i];
        }
        ++count;
    }
    if (count != 0) {
        for (std::size_t i = 0; i < sum.size(); ++i) {
            output[7 + i] = static_cast<float>(sum[i] / static_cast<double>(count));
        }
    }
    fill_destination(output, 11, view);
}

std::uint32_t degree(const Topology& topology, SatId sat) {
    std::uint32_t count = 0;
    for (const std::optional<SatId>& neighbor : topology.neighbors(sat)) {
        if (neighbor) {
            ++count;
        }
    }
    return count;
}

struct SelectedOrigin {
    SatId origin{};
    CacheEntry entry{};
    Time aoi = 0.0;
};

std::uint32_t next_epoch(std::uint32_t& epoch, std::span<std::uint32_t> stamps) {
    if (++epoch == 0U) {
        std::fill(stamps.begin(), stamps.end(), 0U);
        epoch = 1U;
    }
    return epoch;
}

void build_graph(const ObservationView& view, std::span<float> output,
                 std::span<SatId> queue, std::span<std::int8_t> first_direction,
                 std::span<std::uint32_t> bfs_stamp,
                 std::span<std::uint32_t> selected_stamp,
                 std::span<std::uint8_t> selected_slot,
                 std::uint32_t& bfs_epoch, std::uint32_t& selected_epoch) {
    std::fill(output.begin(), output.end(), 0.0F);
    // Graph nodes use total buffer occupancy, including control traffic.
    const std::array<float, 7> own = own_features(view, true);

    // Select root plus at most 31 arrived origins ordered by (hops, AoI, id),
    // caching each valid lookup once instead of re-querying during insertion.
    std::array<SelectedOrigin, graph_nodes> chosen{};
    chosen[0].origin = view.route.sat;
    std::size_t selected = 1;
    for (SatId origin : view.route.cache.known_origins()) {
        if (origin == view.route.sat) {
            continue;
        }
        std::optional<CacheEntry> candidate =
            valid_lookup(view, origin, view.vis_k);
        if (!candidate) {
            continue;
        }
        const Time candidate_aoi = candidate->aoi(view.route.now);
        std::size_t position = selected;
        for (std::size_t i = 1; i < selected; ++i) {
            const SelectedOrigin& existing = chosen[i];
            if (candidate->hops < existing.entry.hops ||
                (candidate->hops == existing.entry.hops &&
                 candidate_aoi < existing.aoi) ||
                (candidate->hops == existing.entry.hops &&
                 candidate_aoi == existing.aoi && origin < existing.origin)) {
                position = i;
                break;
            }
        }
        if (selected < graph_nodes) {
            for (std::size_t i = selected; i > position; --i) {
                chosen[i] = chosen[i - 1];
            }
            chosen[position] = SelectedOrigin{origin, *candidate, candidate_aoi};
            ++selected;
        } else if (position < graph_nodes) {
            for (std::size_t i = graph_nodes - 1; i > position; --i) {
                chosen[i] = chosen[i - 1];
            }
            chosen[position] = SelectedOrigin{origin, *candidate, candidate_aoi};
        }
    }

    const std::uint32_t sel_epoch = next_epoch(selected_epoch, selected_stamp);
    selected_stamp[view.route.sat.value] = sel_epoch;
    selected_slot[view.route.sat.value] = 0U;
    std::size_t remaining = 0;
    for (std::size_t i = 1; i < selected; ++i) {
        const std::uint32_t id = chosen[i].origin.value;
        if (selected_stamp[id] != sel_epoch) {
            selected_stamp[id] = sel_epoch;
            selected_slot[id] = static_cast<std::uint8_t>(i);
            ++remaining;
        }
    }

    // Compute deterministic first-hop directions with an early-exit stamped
    // static-topology BFS that terminates once all selected origins are reached.
    const auto remote_edge_available =
        [&](SatId from, std::size_t direction) {
            if (selected_stamp[from.value] != sel_epoch) {
                return true;
            }
            const std::size_t slot = selected_slot[from.value];
            if (slot == 0U || slot >= selected) {
                return true;
            }
            const Advertisement& advertisement =
                chosen[slot].entry.advertisement;
            // A received all-down advertisement is still authoritative.
            return std::isfinite(advertisement.delay_s[direction]);
        };
    const std::uint32_t visit_epoch =
        remaining > 0 ? next_epoch(bfs_epoch, bfs_stamp) : 0U;
    if (remaining > 0) {
        bfs_stamp[view.route.sat.value] = visit_epoch;
        first_direction[view.route.sat.value] = -2;
        queue[0] = view.route.sat;
        std::size_t head = 0;
        std::size_t tail = 1;
        while (head < tail && remaining > 0) {
            const SatId current = queue[head++];
            const Neighbors& neighbors = view.route.topology.neighbors(current);
            const std::int8_t current_first = first_direction[current.value];
            const bool at_root = current.value == view.route.sat.value;
            for (std::size_t direction = 0; direction < neighbors.size(); ++direction) {
                if (!neighbors[direction]) {
                    continue;
                }
                if (at_root) {
                    if (!view.route.links[direction].available) {
                        continue;
                    }
                } else if (!remote_edge_available(current, direction)) {
                    continue;
                }
                const SatId neighbor = *neighbors[direction];
                if (bfs_stamp[neighbor.value] == visit_epoch) {
                    continue;
                }
                bfs_stamp[neighbor.value] = visit_epoch;
                first_direction[neighbor.value] =
                    at_root ? static_cast<std::int8_t>(direction) : current_first;
                if (selected_stamp[neighbor.value] == sel_epoch &&
                    --remaining == 0) {
                    break;
                }
                if (tail >= queue.size()) {
                    contract_error("topology traversal exceeded satellite count");
                }
                queue[tail++] = neighbor;
            }
        }
    }

    float* nodes = output.data();
    float* adjacency = output.data() + graph_adjacency_offset;
    float* readout = output.data() + graph_readout_offset;
    nodes[4] = 0.0F;
    nodes[5] = saturated_unit_ratio(
        static_cast<double>(degree(view.route.topology, view.route.sat)), 4.0,
        "root node degree is invalid");
    nodes[6] = 1.0F;
    nodes[7] = 1.0F;
    // own_features() is [access_load, qN, qS, qE, qW, ...]; node slots [0..3]
    // are the four directional queues, so skip the access-load prefix.
    std::copy_n(own.data() + 1, 4, nodes);
    nodes[15] = own[0];
    nodes[16] = saturated_unit_ratio(
        static_cast<double>(view.visible_cells), 10.0,
        "visible-cell feature is invalid");
    nodes[17] = 0.0F;

    for (std::size_t node_index = 1; node_index < selected; ++node_index) {
        const SelectedOrigin& item = chosen[node_index];
        const SatId origin = item.origin;
        const CacheEntry& entry = item.entry;
        const Advertisement& advertisement = entry.advertisement;
        float* features = nodes + node_index * graph_features;
        for (std::size_t direction = 0; direction < 4; ++direction) {
            features[direction] = normalized_queue(
                static_cast<double>(advertisement.queue_bits[direction]),
                advertisement.buffer_bits[direction],
                std::isfinite(advertisement.delay_s[direction]),
                view.unbounded_queue_norm_bits);
        }
        features[4] = saturated_unit_ratio(static_cast<double>(entry.hops), 4.0,
                                           "advertised hop count is invalid");
        features[5] = saturated_unit_ratio(
            static_cast<double>(degree(view.route.topology, origin)), 4.0,
            "node degree is invalid");
        features[6] = 0.0F;
        features[7] = 1.0F;
        const std::int8_t first =
            visit_epoch != 0U && bfs_stamp[origin.value] == visit_epoch
                ? first_direction[origin.value]
                : static_cast<std::int8_t>(-1);
        if (first >= 0 && first < 4) {
            features[8 + static_cast<std::size_t>(first)] = 1.0F;
        }
        features[12] = static_cast<float>(
            (advertisement.position_km.x - view.position_km.x) / position_scale_km);
        features[13] = static_cast<float>(
            (advertisement.position_km.y - view.position_km.y) / position_scale_km);
        features[14] = static_cast<float>(
            (advertisement.position_km.z - view.position_km.z) / position_scale_km);
        if (advertisement.access_load < 0.0F) {
            contract_error("advertised access load is negative");
        }
        features[15] = advertisement.access_load;
        features[16] = saturated_unit_ratio(
            static_cast<double>(visible_count(advertisement.serve_cells)), 10.0,
            "advertised visible-cell count is invalid");
        features[17] = saturated_unit_ratio(
            item.aoi,
            advertisement.expires_at - advertisement.generated_at,
            "advertised AoI is invalid");
        if (first >= 0 && first < 4) {
            readout[static_cast<std::size_t>(first) * graph_nodes + node_index] =
                1.0F;
        }
    }

    for (std::size_t dst = 0; dst < selected; ++dst) {
        const Neighbors& neighbors =
            view.route.topology.neighbors(chosen[dst].origin);
        for (std::size_t direction = 0; direction < neighbors.size(); ++direction) {
            const std::optional<SatId>& neighbor = neighbors[direction];
            if (!neighbor) {
                continue;
            }
            const std::uint32_t id = neighbor->value;
            if (selected_stamp[id] == sel_epoch) {
                const std::size_t src = selected_slot[id];
                if (src != dst) {
                    const bool available = dst == 0U
                        ? view.route.links[direction].available
                        : remote_edge_available(chosen[dst].origin,
                                                direction);
                    if (!available) {
                        continue;
                    }
                    adjacency[dst * graph_nodes + src] = 1.0F;
                }
            }
        }
    }

    std::copy(own.begin(), own.end(), output.begin() + graph_tail_offset);
    const std::array<float, 3> destination = destination_features(view);
    std::copy(destination.begin(), destination.end(),
              output.begin() + graph_tail_offset + own.size());
}

Vec3 difference(Vec3 lhs, Vec3 rhs) {
    return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 tangent(Vec3 vector, Vec3 radial) {
    const double length2 = dot(radial, radial);
    if (length2 == 0.0) {
        return {};
    }
    const double projection = dot(vector, radial) / length2;
    return {vector.x - projection * radial.x,
            vector.y - projection * radial.y,
            vector.z - projection * radial.z};
}

std::array<float, 2> edge_geometry(Vec3 from, Vec3 to, Vec3 target) {
    const auto range_before = difference(target, from);
    const auto range_after = difference(target, to);
    const auto edge = tangent(difference(to, from), from);
    const auto heading = tangent(range_before, from);
    const double denominator = std::sqrt(dot(edge, edge) * dot(heading, heading));
    return {
        static_cast<float>(std::clamp(
            (std::sqrt(dot(range_before, range_before)) -
             std::sqrt(dot(range_after, range_after))) / 6000.0, -1.0, 1.0)),
        denominator > 1e-9
            ? static_cast<float>(std::clamp(dot(edge, heading) / denominator, -1.0, 1.0))
            : 0.0F
    };
}

// Local terms never depend on the availability of a branch advertisement.
void build_edge_v2_parent(const ObservationView& view, std::span<float> row,
                          SatId peer, std::size_t dir) {
    const auto& route = view.route;
    if (route.dst.value >= route.cell_potential.size() ||
        !std::isfinite(route.cell_potential[route.dst.value]))
        contract_error("missing local DDV potential");
    const double own = route.cell_potential[route.dst.value];
    const auto entry = route.cache.lookup(peer, route.now);
    const bool hit = entry && entry->advertisement.cell_potential.size() == view.total_cells &&
        std::all_of(entry->advertisement.cell_potential.begin(),
                    entry->advertisement.cell_potential.end(),
                    [](double x) { return std::isfinite(x); });
    const double suffix = hit ? entry->advertisement.cell_potential[route.dst.value] : .5;
    const double prop = route.orbital_link_delay_s.empty() ? route.links[dir].propagation_s
        : route.orbital_link_delay_s[route.sat.value][dir];
    const double wait = route.ddv_predicted_waiting_bits[dir] / route.links[dir].effective_rate_bps;
    const double innovation = prop + 4 * std::min(wait, view.ddv_tau_max_s) + suffix - own;
    const auto [n, lag] = view.history->visits(peer);
    row[14] = row[50] = std::clamp(innovation / std::max(.010, own), 0., 1.);
    row[15] = view.edge_queue_slope[dir];
    row[20] = own / .100;
    row[21] = suffix / .100;
    row[22] = innovation / .100;
    row[23] = wait / .010;
    row[24] = hit;
    row[25] = n / 8.F;
    row[26] = lag ? (9 - lag) / 8.F : 0.F;
    row[27] = std::log1p(view.age_s / .010) / std::log(801.);
    row[28] = view.prices[dir] / 4.;
}

template<bool V2>
void build_edge_tree(const ObservationView& view, std::span<float> output) {
    constexpr double rad = 3.14159265358979323846 / 180.0;
    const bool extended = view.edge_use_slack_and_slope || (V2 || view.edge_best);
    const std::size_t row_width = view.edge_width();
    const std::size_t parent_count =
        edge_parent_features + (row_width - edge_row_width);
    double min_tau = infinity;
    float min_queue = 1.0F;
    const double lat = view.destination.lat_deg * rad;
    const double lon = view.destination.lon_deg * rad;
    const Vec3 target{earth_radius_km_observation * std::cos(lat) * std::cos(lon),
                      earth_radius_km_observation * std::cos(lat) * std::sin(lon),
                      earth_radius_km_observation * std::sin(lat)};
    const auto& route = view.route;
    const auto& peers = route.topology.neighbors(route.sat);
    std::fill(output.begin(), output.end(), 0.0F);
    for (std::size_t dir = 0; dir < peers.size(); ++dir) {
        const auto& link = route.links[dir];
        if (!peers[dir] || !link.available || !(link.effective_rate_bps > 0.0)) {
            continue;
        }
        const SatId peer = *peers[dir];
        auto row = output.subspan(dir * row_width, row_width);
        if (((V2 || view.edge_best) || view.edge_mask_illegal) && !view.edge_legal[dir + 1]) {
            continue;
        }
        // Preserve the zero sentinel and tensor width. The constant valid-edge
        // feature carries a signed slope in [0.5,1.5] only when enabled.
        row[0] = 1.0F + 0.5F * view.edge_delta_q[dir];
        const Vec3 peer_position = view.edge_peer_positions[dir];
        const auto geometry = edge_geometry(view.position_km, peer_position, target);
        row[2] = geometry[0];
        row[3] = geometry[1];
        row[4] = static_cast<float>(std::min(link.propagation_s / 0.025, 1.0));
        row[5] = normalized_queue(view.local_waiting(dir, true), link.buffer_bits, true, view.unbounded_queue_norm_bits);
        row[6] = saturated_unit_ratio(link.effective_rate_bps,
            view.nominal_isl_rate_bps, "effective ISL rate");
        row[13] = view.edge_previous_action == static_cast<Action>(dir + 1);
        if ((V2 || view.edge_best)) {
            min_tau = std::min(min_tau, view.edge_tau_s[dir]);
            min_queue = std::min(min_queue, row[5]);
        }
        row.back() = view.edge_orbital_slack[dir];
        if (extended) {
            row[edge_parent_features] = view.edge_orbital_slack[dir];
            row[edge_parent_features + 1] = view.edge_queue_slope[dir];
        }
        if (V2 || view.edge_horizon_features) {
            const double scale = std::max(1U, route.max_hops);
            const double remaining = static_cast<double>(route.max_hops) - route.hop_count;
            const auto hops = view.orbital_hops.empty() ? UINT32_MAX : view.orbital_hops[peer.value];
            row[(V2 ? 20 : parent_count) - 2] = static_cast<float>(std::clamp(remaining / scale, 0.0, 1.0));
            row[(V2 ? 20 : parent_count) - 1] = hops == UINT32_MAX ? -1.0F :
                static_cast<float>(std::clamp((remaining - 1.0 - hops) / scale, -1.0, 1.0));
        }
        if constexpr (V2) build_edge_v2_parent(view, row, peer, dir);
        const auto ad = valid_lookup(view, peer, 1);
        if (!ad) {
            continue;
        }
        row[1] = 1.0F;
        row[10] = ad->serves(route.dst);
        row[11] = saturated_unit_ratio(ad->aoi(route.now),
            ad->advertisement.expires_at - ad->advertisement.generated_at, "peer AoI");
        row[12] = normalized_queue(view.edge_bits_since_adv[dir],
            link.buffer_bits, true, view.unbounded_queue_norm_bits);
        const auto& snapshot = ad->advertisement;
        const auto& downstream = route.topology.neighbors(peer);
        std::array<float, edge_children> occupancies{1.0F, 1.0F, 1.0F};
        std::size_t count = 0;
        for (std::size_t next = 0; next < downstream.size(); ++next) {
            const auto child = downstream[next];
            if (!child || *child == route.sat || !std::isfinite(snapshot.delay_s[next])) {
                continue;
            }
            const float q = normalized_queue(snapshot.queue_bits[next],
                snapshot.buffer_bits[next], true, view.unbounded_queue_norm_bits);
            occupancies.at(count) = q;
            if (view.edge_two_hop) {
                auto branch = row.subspan(parent_count + count * edge_child_features,
                                          edge_child_features);
                branch[0] = 1.0F;
                branch[3] = static_cast<float>(std::min(snapshot.propagation_s[next] / 0.025, 1.0));
                branch[4] = q;
                if (const auto remote = valid_lookup(view, *child, 2)) {
                    const auto child_geometry = edge_geometry(snapshot.position_km,
                        remote->advertisement.position_km, target);
                    branch[1] = child_geometry[0];
                    branch[2] = child_geometry[1];
                    branch[5] = remote->serves(route.dst);
                    branch[6] = 1.0F;
                }
            }
            ++count;
        }
        if (count > 0) {
            // Canonical summation order keeps the parent row permutation invariant.
            std::sort(occupancies.begin(), occupancies.end());
            float sum = 0.0F;
            for (std::size_t n = 0; n < count; ++n) {
                sum += occupancies[n];
            }
            row[7] = occupancies[0];
            row[8] = sum / count;
            row[9] = static_cast<float>(count) / edge_children;
        }
    }
    if ((V2 || view.edge_best)) {
        for (std::size_t dir = 0; dir < peers.size(); ++dir) {
            auto row = output.subspan(dir * row_width, row_width);
            if (row[0] == 0.0F) continue;
            const double tau = view.edge_tau_s[dir];
            row[edge_parent_features + edge_extra_parent_features] = (!std::isfinite(tau) || !std::isfinite(min_tau)) ? 2.0F :
                (tau == min_tau ? 0.0F :
                 static_cast<float>(std::clamp((tau - min_tau) / 0.05, 0.0, 2.0)));
            row[edge_parent_features + edge_extra_parent_features + 1] = row[5] - min_queue;
        }
    }
}

void build_flat_edge_slots(const ObservationView& view, std::span<float> output) {
    constexpr double rad = 3.14159265358979323846 / 180.0;
    const double lat = view.destination.lat_deg * rad;
    const double lon = view.destination.lon_deg * rad;
    const Vec3 target{earth_radius_km_observation * std::cos(lat) * std::cos(lon),
                      earth_radius_km_observation * std::cos(lat) * std::sin(lon),
                      earth_radius_km_observation * std::sin(lat)};
    std::fill(output.begin(), output.end(), 0.0F);
    output[0] = view.access_load;
    fill_destination(output, 1, view);
    const auto& route = view.route;
    const auto& peers = route.topology.neighbors(route.sat);
    for (std::size_t dir = 0; dir < peers.size(); ++dir) {
        const auto& link = route.links[dir];
        if (!peers[dir] || !link.available || !(link.effective_rate_bps > 0.0)) {
            continue;
        }
        const SatId peer = *peers[dir];
        auto slot = output.subspan(4 + dir * flat_edge_slot_features,
                                   flat_edge_slot_features);
        slot[0] = 1.0F;
        slot[1] = normalized_queue(view.local_waiting(dir, true), link.buffer_bits, true,
            view.unbounded_queue_norm_bits);
        slot[2] = saturated_unit_ratio(link.effective_rate_bps,
            view.nominal_isl_rate_bps, "effective ISL rate");
        slot[3] = static_cast<float>(std::min(link.propagation_s / 0.025, 1.0));
        const auto geometry =
            edge_geometry(view.position_km, view.edge_peer_positions[dir], target);
        slot[4] = geometry[0];
        slot[5] = geometry[1];
        slot[12] = normalized_queue(view.edge_bits_since_adv[dir],
            link.buffer_bits, true, view.unbounded_queue_norm_bits);
        slot[13] = view.edge_orbital_slack[dir];
        const auto ad = valid_lookup(view, peer, 1);
        if (!ad) {
            continue;
        }
        const auto& snapshot = ad->advertisement;
        for (std::size_t next = 0; next < 4; ++next) {
            const bool up = std::isfinite(snapshot.delay_s[next]);
            slot[6 + next] = normalized_queue(snapshot.queue_bits[next],
                snapshot.buffer_bits[next], up, view.unbounded_queue_norm_bits);
        }
        slot[10] = ad->serves(route.dst);
        slot[11] = saturated_unit_ratio(ad->aoi(route.now),
            snapshot.expires_at - snapshot.generated_at, "peer AoI");
    }
}

} // namespace

ObservationBuilder::ObservationBuilder(std::uint32_t satellites)
    : queue_(satellites, SatId{0}),
      first_direction_(satellites, -1),
      bfs_stamp_(satellites, 0U),
      selected_stamp_(satellites, 0U),
      selected_slot_(satellites, 0U) {
    if (satellites == 0) {
        contract_error("observation builder requires at least one satellite");
    }
}

void ObservationBuilder::build(ObservationKind kind, const ObservationView& view,
                               std::span<float> output) {
    validate_view(view);
    const std::size_t expected =
        kind == ObservationKind::edge_tree ? 4 * view.edge_width() : observation_width(kind);
    if (output.size() != expected) {
        contract_error("observation output span has the wrong width");
    }
    switch (kind) {
    case ObservationKind::neighbor_1hop:
        build_neighbor(view, output);
        break;
    case ObservationKind::flat_mean:
        build_flat_mean(view, output);
        break;
    case ObservationKind::edge_tree:
        if (view.history) build_edge_tree<true>(view, output);
        else build_edge_tree<false>(view, output);
        break;
    case ObservationKind::flat_edge_slots:
        build_flat_edge_slots(view, output);
        break;
    case ObservationKind::gat:
        build_graph(view, output, queue_, first_direction_, bfs_stamp_,
                    selected_stamp_, selected_slot_, bfs_epoch_,
                    selected_epoch_);
        break;
    default:
        contract_error("unknown observation kind");
    }
    for (const float value : output) {
        if (!std::isfinite(value)) {
            contract_error("observation produced a non-finite value");
        }
    }
}

float reward(const RewardConfig& config, const RewardInput& input) {
    if (!finite(input.wait_s) || input.wait_s < 0.0 ||
        !finite(input.distance_before_km) || !finite(input.distance_after_km) ||
        input.distance_before_km < 0.0 || input.distance_after_km < 0.0) {
        contract_error("reward inputs must be finite with non-negative wait and distances");
    }
    if (!finite(config.queue_weight) || !finite(config.queue_beta_per_s) ||
        !finite(config.forward_penalty) || !finite(config.delivery_reward) ||
        !finite(config.drop_reward) || !finite(config.progress_per_km) ||
        config.queue_beta_per_s < 0.0F || config.progress_per_km < 0.0F) {
        contract_error("reward configuration contains invalid finite values");
    }
    if (input.terminal && static_cast<std::size_t>(*input.terminal) >= fate_count) {
        contract_error("reward terminal fate is invalid");
    }

    float value = config.forward_penalty;
    switch (config.kind) {
    case RewardKind::delivery_prob:
        return input.terminal == Fate::delivered ? 1.0F : 0.0F;
    case RewardKind::queue:
        value += config.queue_weight * static_cast<float>(
                     std::exp(-static_cast<double>(config.queue_beta_per_s) *
                              input.wait_s));
        break;
    case RewardKind::distance_progress:
        value += config.progress_per_km *
                 static_cast<float>(input.distance_before_km -
                                    input.distance_after_km);
        break;
    case RewardKind::excess_delay: {
        if (!finite(input.excess_delay_s) || input.excess_delay_s < 0.0 ||
            !finite(input.cost_norm_s) || !(input.cost_norm_s > 0.0)) {
            contract_error("excess_delay reward inputs must be finite and valid");
        }
        const float outcome = !input.terminal
            ? 0.0F
            : (*input.terminal == Fate::delivered ? 1.0F : -1.0F);
        const double penalty = std::clamp(
            (input.wait_s + input.excess_delay_s) / input.cost_norm_s, 0.0, 0.8);
        return outcome - static_cast<float>(penalty);
    }
    default:
        contract_error("unknown reward kind");
    }

    if (input.terminal) {
        if (*input.terminal == Fate::delivered) {
            value += config.delivery_reward;
        } else if (*input.terminal != Fate::in_system_at_stop) {
            value += config.drop_reward;
        }
    }
    if (!std::isfinite(value)) {
        contract_error("reward produced a non-finite value");
    }
    return value;
}

float normalized_wait_cost(Time wait_s, Time norm_s) {
    if (!finite(wait_s) || wait_s < 0.0 || !finite(norm_s) || norm_s <= 0.0) {
        contract_error("normalized wait cost requires finite non-negative wait and positive norm");
    }
    const double normalized = wait_s / norm_s;
    if (!std::isfinite(normalized) ||
        normalized > static_cast<double>(std::numeric_limits<float>::max())) {
        contract_error("normalized wait cost is not representable as finite float");
    }
    return static_cast<float>(normalized);
}

DeadEndCache::DeadEndCache(std::size_t satellites, const SimConfig& config)
    : ttl_(config.dead_end_crankback_ttl_s), penalty_(config.dead_end_prior_penalty) {
    if (!std::isfinite(ttl_) || ttl_ < 0 || !std::isfinite(penalty_) ||
        penalty_ < 0 || (ttl_ > 0 && !config.dead_end_crankback_capacity)) {
        throw std::invalid_argument("invalid dead-end crankback settings");
    }
    if (ttl_ > 0) {
        tables_.resize(satellites);
        max_expiry_.assign(satellites, -infinity);
        for (auto& table : tables_) table.resize(config.dead_end_crankback_capacity);
    }
}

bool DeadEndCache::is_marked(SatId sat, CellId dst, std::size_t dir, Time now) const {
    if (ttl_ <= 0 || sat.value >= max_expiry_.size() || now >= max_expiry_[sat.value]) {
        return false;
    }
    for (const auto& slot : tables_[sat.value]) {
        if (slot.used && slot.dst == dst && slot.dir == dir && slot.expiry > now) {
            return true;
        }
    }
    return false;
}

double DeadEndCache::score(SatId sat, CellId dst, std::size_t dir, Time now) {
    if (sat.value >= max_expiry_.size() || now >= max_expiry_[sat.value]) {
        return 0.0;
    }
    for (auto& slot : tables_.at(sat.value)) {
        if (slot.used && slot.dst == dst && slot.dir == dir && slot.expiry > now) {
            slot.used = ++clock_;
            return std::min(1.0, (slot.expiry - now) / ttl_);
        }
    }
    return 0.0;
}

std::array<float, 5> DeadEndCache::penalties(SatId sat, CellId dst, Time now) {
    std::array<float, 5> result{};
    if (ttl_ > 0) {
        for (std::size_t dir = 0; dir < 4; ++dir) {
            result[dir + 1] = penalty_ * static_cast<float>(score(sat, dst, dir, now));
        }
    }
    return result;
}

bool DeadEndCache::observe(const RouteView& route, Vec3 here,
                           const std::array<Vec3, 4>& peers) {
    if (!route.previous || route.direct_delivery || ttl_ <= 0) return false;
    constexpr double rad = 3.14159265358979323846 / 180.0;
    const double lat = route.destination.lat_deg * rad;
    const double lon = route.destination.lon_deg * rad;
    const Vec3 target{earth_radius_km * std::cos(lat) * std::cos(lon),
                      earth_radius_km * std::cos(lat) * std::sin(lon),
                      earth_radius_km * std::sin(lat)};
    const auto range_sq = [&](Vec3 p) {
        const auto delta = difference(target, p);
        return dot(delta, delta);
    };
    // Include failed neighbors in the geometric comparison. Admission masks,
    // tabu, waiting bits and advertised queue delays must never close an edge.
    const auto& neighbors = route.topology.neighbors(route.sat);
    bool forward = false;
    for (std::size_t dir = 0; dir < neighbors.size(); ++dir) {
        if (!neighbors[dir] || !(range_sq(peers[dir]) < range_sq(here))) continue;
        forward = true;
        if (route.links[dir].available &&
            score(route.sat, route.dst, dir, route.now) == 0.0) return false;
    }
    if (!forward) return false;

    const auto& incoming = route.topology.neighbors(*route.previous);
    const auto it = std::find(incoming.begin(), incoming.end(), route.sat);
    if (it == incoming.end()) return false;
    const auto dir = static_cast<std::size_t>(it - incoming.begin());
    auto& table = tables_.at(route.previous->value);
    auto* victim = &table.front();
    for (auto& slot : table) {
        if (slot.used && slot.dst == route.dst && slot.dir == dir) {
            victim = &slot;
            break;
        }
        if (slot.expiry <= route.now ||
            (victim->expiry > route.now && slot.used < victim->used)) victim = &slot;
    }
    const Time expiry = route.now + ttl_;
    *victim = Slot{route.dst, dir, expiry, ++clock_};
    if (expiry > max_expiry_[route.previous->value]) {
        max_expiry_[route.previous->value] = expiry;
    }
    return true;
}

} // namespace leo_core
