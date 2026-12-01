#include "leo_core/routing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace leo_core {
namespace {

void require_route_time(Time now) {
    if (!std::isfinite(now)) {
        throw std::logic_error("route time must be finite");
    }
}

bool link_admits(const LinkState& link, Bits packet_bits) {
    if (link.waiting_bits < 0 || link.buffer_bits < 0) {
        throw std::logic_error("link queue lengths must be non-negative");
    }
    if (std::isnan(link.delay_s) || link.delay_s < 0.0 || link.delay_s == -infinity) {
        throw std::logic_error("link delay must be non-negative or positive infinity");
    }
    if (link.available && !std::isfinite(link.delay_s)) {
        throw std::logic_error("available link delay must be finite");
    }
    if (link.buffer_bits == 0) {
        return true;
    }
    if (link.waiting_bits > link.buffer_bits) {
        throw std::logic_error("finite-buffer waiting_bits exceed buffer capacity");
    }
    return packet_bits <= link.buffer_bits - link.waiting_bits;
}

void validate_route_view(const RouteView& view, std::size_t scratch_size) {
    if (view.sat.value >= view.topology.size() || view.sat.value >= scratch_size) {
        throw std::out_of_range("route satellite is outside topology or scratch arrays");
    }
    if (view.topology.size() != scratch_size ||
        view.cache.satellite_count() != view.topology.size()) {
        throw std::logic_error("route topology, scratch, and cache sizes disagree");
    }
    require_route_time(view.now);
    if (view.packet_bits < 0) {
        throw std::logic_error("route packet_bits must be non-negative");
    }
    if (view.previous.has_value()) {
        if (view.previous->value >= view.topology.size()) {
            throw std::out_of_range("route previous satellite is outside topology");
        }
        if (view.previous->value == view.sat.value) {
            throw std::invalid_argument("route previous satellite cannot be the current satellite");
        }
    }
}

void begin_epoch(std::uint32_t& epoch, std::span<std::uint32_t> stamp) {
    if (epoch == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(stamp.begin(), stamp.end(), 0U);
        epoch = 1U;
    } else {
        ++epoch;
    }
}

class InvalidateStampsOnExit {
public:
    InvalidateStampsOnExit(std::uint32_t& epoch, std::span<std::uint32_t> stamp)
        : epoch_(epoch), stamp_(stamp) {}

    InvalidateStampsOnExit(const InvalidateStampsOnExit&) = delete;
    InvalidateStampsOnExit& operator=(const InvalidateStampsOnExit&) = delete;

    ~InvalidateStampsOnExit() {
        begin_epoch(epoch_, stamp_);
    }

private:
    std::uint32_t& epoch_;
    std::span<std::uint32_t> stamp_;
};

bool is_routable_target(SatId target, std::uint32_t root,
                        const std::optional<SatId>& previous) {
    return target.value != root &&
        (!previous.has_value() || target.value != previous->value);
}

void reverse_hop_search(const Topology& topology, std::span<const SatId> targets,
                        std::uint32_t root, const std::optional<SatId>& previous,
                        std::uint32_t& epoch, std::vector<std::uint32_t>& stamp,
                        std::vector<std::uint32_t>& distance,
                        std::vector<SatId>& frontier) {
    begin_epoch(epoch, stamp);
    frontier.clear();
    for (SatId target : targets) {
        if (!is_routable_target(target, root, previous) ||
            stamp[target.value] == epoch) {
            continue;
        }
        stamp[target.value] = epoch;
        distance[target.value] = 0U;
        frontier.push_back(target);
    }
    for (std::size_t head = 0; head < frontier.size(); ++head) {
        const SatId sat = frontier[head];
        if (sat.value == root ||
            (previous.has_value() && sat.value == previous->value)) {
            continue;
        }
        const Neighbors& peers = topology.neighbors(sat);
        const std::uint32_t next_distance = distance[sat.value] + 1U;
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!peer.has_value() || peer->value == root ||
                (previous.has_value() && peer->value == previous->value) ||
                stamp[peer->value] == epoch) {
                continue;
            }
            stamp[peer->value] = epoch;
            distance[peer->value] = next_distance;
            frontier.push_back(*peer);
        }
    }
}

template<class EdgeCost>
void reverse_delay_search(const Topology& topology, std::span<const SatId> targets,
                          std::uint32_t root, const std::optional<SatId>& previous,
                          std::uint32_t& epoch, std::vector<std::uint32_t>& stamp,
                          std::vector<double>& distance,
                          std::vector<std::uint8_t>& settled, EdgeCost edge_cost) {
    begin_epoch(epoch, stamp);
    for (SatId target : targets) {
        if (!is_routable_target(target, root, previous) ||
            stamp[target.value] == epoch) {
            continue;
        }
        stamp[target.value] = epoch;
        distance[target.value] = 0.0;
        settled[target.value] = 0U;
    }

    for (std::size_t iteration = 0; iteration < stamp.size(); ++iteration) {
        std::optional<SatId> current;
        double current_distance = std::numeric_limits<double>::infinity();
        for (std::uint32_t sat = 0; sat < stamp.size(); ++sat) {
            if (stamp[sat] != epoch || settled[sat] != 0U) {
                continue;
            }
            if (!current.has_value() || distance[sat] < current_distance) {
                current = SatId{sat};
                current_distance = distance[sat];
            }
        }
        if (!current.has_value()) {
            break;
        }
        settled[current->value] = 1U;
        if (current->value == root ||
            (previous.has_value() && current->value == previous->value)) {
            continue;
        }

        const Neighbors& peers = topology.neighbors(*current);
        for (Direction direction : directions) {
            const auto& predecessor = peers[index(direction)];
            if (!predecessor.has_value() || predecessor->value == root ||
                (previous.has_value() && predecessor->value == previous->value)) {
                continue;
            }
            const auto edge_delay = edge_cost(*predecessor, opposite(direction));
            if (!edge_delay.has_value()) {
                continue;
            }
            const double candidate = current_distance + *edge_delay;
            if (!std::isfinite(candidate)) {
                throw std::logic_error("routing cost overflowed or became non-finite");
            }
            if (stamp[predecessor->value] != epoch ||
                candidate < distance[predecessor->value]) {
                stamp[predecessor->value] = epoch;
                distance[predecessor->value] = candidate;
                settled[predecessor->value] = 0U;
            }
        }
    }
}

std::optional<double> advertised_delay(const LocalCache& cache, SatId origin,
                                       Direction direction, Time now) {
    const auto entry = cache.lookup(origin, now);
    if (!entry.has_value()) {
        return std::nullopt;
    }
    const double delay = entry->advertisement.delay_s[index(direction)];
    if (!std::isfinite(delay) || delay < 0.0) {
        return std::nullopt;
    }
    return delay;
}

} // namespace

Topology::Topology(const OrbitConfig& orbit) {
    if (orbit.satellites == 0 || orbit.planes == 0 ||
        orbit.satellites % orbit.planes != 0) {
        throw std::invalid_argument(
            "orbit satellites and planes must be positive, with satellites divisible by planes");
    }

    const auto per_plane = orbit.satellites / orbit.planes;
    adjacency_.resize(orbit.satellites);
    for (std::uint32_t sat = 0; sat < orbit.satellites; ++sat) {
        const std::uint32_t plane = sat / per_plane;
        const std::uint32_t within = sat % per_plane;
        if (per_plane > 1) {
            const std::uint32_t north = plane * per_plane + (within + 1U) % per_plane;
            const std::uint32_t south = plane * per_plane + (within + per_plane - 1U) % per_plane;
            adjacency_[sat][index(Direction::north)] = SatId{north};
            adjacency_[sat][index(Direction::south)] = SatId{south};
        }
        if (orbit.planes > 1) {
            const std::uint32_t east_plane = (plane + 1U) % orbit.planes;
            const std::uint32_t west_plane = (plane + orbit.planes - 1U) % orbit.planes;
            adjacency_[sat][index(Direction::east)] =
                SatId{east_plane * per_plane + within};
            adjacency_[sat][index(Direction::west)] =
                SatId{west_plane * per_plane + within};
        }
    }
    verify();
}

Topology::Topology(std::vector<Neighbors> adjacency)
    : adjacency_(std::move(adjacency)) {
    if (adjacency_.empty()) {
        throw std::invalid_argument("topology requires at least one satellite");
    }
    verify();
}

const Neighbors& Topology::neighbors(SatId sat) const {
    if (sat.value >= adjacency_.size()) {
        throw std::out_of_range("topology satellite is outside adjacency");
    }
    return adjacency_[sat.value];
}

std::uint32_t Topology::size() const {
    return static_cast<std::uint32_t>(adjacency_.size());
}

void Topology::verify() const {
    for (std::uint32_t sat = 0; sat < adjacency_.size(); ++sat) {
        const Neighbors& edges = adjacency_[sat];
        for (Direction direction : directions) {
            const auto& peer = edges[index(direction)];
            if (!peer.has_value()) {
                continue;
            }
            if (peer->value >= adjacency_.size()) {
                throw std::invalid_argument("topology neighbor is outside adjacency");
            }
            if (peer->value == sat) {
                throw std::invalid_argument("topology cannot contain self-links");
            }
            const auto& reverse = adjacency_[peer->value][index(opposite(direction))];
            if (!reverse.has_value() || reverse->value != sat) {
                throw std::invalid_argument(
                    "topology edges must be reciprocal in opposite directions");
            }
        }
    }
}

ActionMask legal_actions(const RouteView& view) {
    validate_route_view(view, view.topology.size());
    if (view.previous.has_value() && view.previous->value == view.sat.value) {
        throw std::logic_error("route previous satellite cannot be current");
    }

    ActionMask mask{};
    mask[index(Action::deliver)] = view.direct_delivery;
    const Neighbors& peers = view.topology.neighbors(view.sat);
    for (Direction direction : directions) {
        const auto& peer = peers[index(direction)];
        if (!peer.has_value() || !link_admits(view.links[index(direction)], view.packet_bits)) {
            continue;
        }
        const LinkState& link = view.links[index(direction)];
        if (!link.available) {
            continue;
        }
        if (view.previous.has_value() && peer->value == view.previous->value) {
            continue;
        }
        mask[index(action(direction))] = true;
    }
    return mask;
}

RouteScratch::RouteScratch(std::uint32_t satellites)
    : distance_(satellites),
      stamp_(satellites, std::numeric_limits<std::uint32_t>::max()),
      delay_(satellites),
      settled_(satellites) {
    if (satellites == 0) {
        throw std::invalid_argument("RouteScratch requires at least one satellite");
    }
    frontier_.reserve(satellites);
    targets_.reserve(satellites);
}

void RouteScratch::hops(const Topology& topology, std::span<const SatId> targets) {
    if (topology.size() != distance_.size()) {
        throw std::logic_error("BFS topology and scratch sizes disagree");
    }
    for (SatId target : targets) {
        if (target.value >= distance_.size()) {
            throw std::out_of_range("BFS target is outside topology");
        }
    }

    const std::uint32_t no_root = std::numeric_limits<std::uint32_t>::max();
    reverse_hop_search(topology, targets, no_root, std::nullopt, epoch_, stamp_,
                       distance_, frontier_);
}

std::optional<std::uint32_t> RouteScratch::hop_distance(SatId sat) const {
    if (sat.value >= distance_.size()) {
        throw std::out_of_range("hop-distance satellite is outside scratch arrays");
    }
    if (stamp_[sat.value] != epoch_) {
        return std::nullopt;
    }
    return distance_[sat.value];
}

std::optional<Action> RouteScratch::select(RoutingKind kind, const RouteView& view,
                                           ActionMask legal,
                                           const OracleView* oracle) {
    validate_route_view(view, distance_.size());

    if (kind == RoutingKind::learned) {
        throw std::invalid_argument(
            "learned policy consumes the action mask and is not selected by RouteScratch");
    }
    if (kind != RoutingKind::shortest_hop && kind != RoutingKind::shortest_delay &&
        kind != RoutingKind::backpressure && kind != RoutingKind::oracle) {
        throw std::invalid_argument("unknown routing kind");
    }
    if (kind == RoutingKind::oracle) {
        if (oracle == nullptr) {
            throw std::invalid_argument("oracle routing requires current global input");
        }
        if (oracle->links.size() != view.topology.size() ||
            oracle->serving.size() != view.topology.size()) {
            throw std::invalid_argument("oracle input sizes must match topology");
        }
    } else if (oracle != nullptr) {
        throw std::invalid_argument("only explicit oracle routing may use global current input");
    }

    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }

    targets_.clear();
    if (kind == RoutingKind::oracle) {
        for (std::uint32_t sat = 0; sat < oracle->serving.size(); ++sat) {
            if (oracle->serving[sat] > 1U) {
                throw std::logic_error("oracle serving entries must be 0 or 1");
            }
            if (oracle->serving[sat] != 0U) {
                targets_.push_back(SatId{sat});
            }
        }
    } else {
        for (std::uint32_t origin = 0; origin < view.cache.satellite_count(); ++origin) {
            const auto entry = view.cache.lookup(SatId{origin}, view.now);
            if (entry.has_value() && entry->serves(view.dst)) {
                targets_.push_back(SatId{origin});
            }
        }
    }

    bool has_target = false;
    for (SatId target : targets_) {
        if (is_routable_target(target, view.sat.value, view.previous)) {
            has_target = true;
            break;
        }
    }
    if (!has_target) {
        return std::nullopt;
    }

    if (kind == RoutingKind::shortest_hop) {
        reverse_hop_search(view.topology, targets_, view.sat.value, view.previous,
                           epoch_, stamp_, distance_, frontier_);

        std::optional<Direction> best;
        std::uint32_t best_distance = std::numeric_limits<std::uint32_t>::max();
        const Neighbors& peers = view.topology.neighbors(view.sat);
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!legal[index(action(direction))] || !peer.has_value() ||
                stamp_[peer->value] != epoch_) {
                continue;
            }
            if (!best.has_value() || distance_[peer->value] < best_distance) {
                best = direction;
                best_distance = distance_[peer->value];
            }
        }
        return best.has_value() ? std::optional<Action>(action(*best)) : std::nullopt;
    }

    if (kind == RoutingKind::shortest_delay) {
        InvalidateStampsOnExit invalidate{epoch_, stamp_};
        const auto edge_cost = [&](SatId predecessor, Direction direction)
            -> std::optional<double> {
            return advertised_delay(view.cache, predecessor, direction, view.now);
        };
        reverse_delay_search(view.topology, targets_, view.sat.value, view.previous,
                             epoch_, stamp_, delay_, settled_, edge_cost);

        std::optional<Direction> best;
        double best_delay = std::numeric_limits<double>::infinity();
        const Neighbors& peers = view.topology.neighbors(view.sat);
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!legal[index(action(direction))] || !peer.has_value() ||
                stamp_[peer->value] != epoch_) {
                continue;
            }
            const double total = view.links[index(direction)].delay_s + delay_[peer->value];
            if (!std::isfinite(total)) {
                throw std::logic_error("routing cost overflowed or became non-finite");
            }
            if (!best.has_value() || total < best_delay) {
                best = direction;
                best_delay = total;
            }
        }
        return best.has_value() ? std::optional<Action>(action(*best)) : std::nullopt;
    }

    if (kind == RoutingKind::backpressure) {
        reverse_hop_search(view.topology, targets_, view.sat.value, view.previous,
                           epoch_, stamp_, distance_, frontier_);

        std::optional<Direction> best;
        __int128 best_score = 0;
        const Neighbors& peers = view.topology.neighbors(view.sat);
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!legal[index(action(direction))] || !peer.has_value() ||
                stamp_[peer->value] != epoch_) {
                continue;
            }
            const auto peer_entry = view.cache.lookup(*peer, view.now);
            if (!peer_entry.has_value()) {
                continue;
            }
            __int128 peer_backlog = 0;
            for (Bits bits : peer_entry->advertisement.queue_bits) {
                peer_backlog += static_cast<__int128>(bits);
            }
            const __int128 score =
                static_cast<__int128>(view.links[index(direction)].waiting_bits) - peer_backlog;
            if (!best.has_value() || score > best_score) {
                best = direction;
                best_score = score;
            }
        }
        return best.has_value() ? std::optional<Action>(action(*best)) : std::nullopt;
    }

    // Explicit oracle: perfect current global link and serving state, shortest
    // current delay, with the same no-backtrack rule as every built-in.
    InvalidateStampsOnExit invalidate{epoch_, stamp_};
    const auto oracle_edge_cost = [&](SatId predecessor, Direction direction)
        -> std::optional<double> {
        const LinkState& link = oracle->links[predecessor.value][index(direction)];
        if (!link.available || !std::isfinite(link.delay_s) ||
            !link_admits(link, view.packet_bits)) {
            return std::nullopt;
        }
        return link.delay_s;
    };
    reverse_delay_search(view.topology, targets_, view.sat.value, view.previous,
                         epoch_, stamp_, delay_, settled_, oracle_edge_cost);

    std::optional<Direction> best;
    double best_delay = std::numeric_limits<double>::infinity();
    const Neighbors& peers = view.topology.neighbors(view.sat);
    for (Direction direction : directions) {
        const auto& peer = peers[index(direction)];
        if (!legal[index(action(direction))] || !peer.has_value() ||
            stamp_[peer->value] != epoch_) {
            continue;
        }
        const double total = oracle->links[view.sat.value][index(direction)].delay_s +
            delay_[peer->value];
        if (!std::isfinite(total)) {
            throw std::logic_error("routing cost overflowed or became non-finite");
        }
        if (!best.has_value() || total < best_delay) {
            best = direction;
            best_delay = total;
        }
    }
    return best.has_value() ? std::optional<Action>(action(*best)) : std::nullopt;
}

} // namespace leo_core
