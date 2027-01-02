#include "leo_core/brace.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace leo_core {
namespace {

void require_route_time(Time now) {
    if (!std::isfinite(now)) {
        throw std::logic_error("route time must be finite");
    }
}

bool link_admits(const LinkState& link, Bits packet_bits) {
    if (link.waiting_bits < 0 || link.buffer_bits < 0 ||
        link.waiting_control_bits < 0 || packet_bits < 0) {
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
    if (link.waiting_bits > link.buffer_bits ||
        link.waiting_control_bits > link.buffer_bits - link.waiting_bits) {
        throw std::logic_error("finite-buffer waiting bits exceed buffer capacity");
    }
    const Bits data_room =
        link.buffer_bits - link.waiting_bits - link.waiting_control_bits;
    switch (link.drop_policy) {
    case DropPolicy::drop_tail:
        return packet_bits <= data_room;
    case DropPolicy::head_drop:
        return packet_bits <= link.buffer_bits - link.waiting_control_bits;
    default:
        throw std::invalid_argument("unknown link drop policy");
    }
}

void validate_tie_break(TieBreak tie_break) {
    switch (tie_break) {
    case TieBreak::fixed:
    case TieBreak::flow_hash:
    case TieBreak::sida:
    case TieBreak::random:
        return;
    default:
        throw std::invalid_argument("unknown tie-break policy");
    }
}

std::uint64_t mix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

std::uint64_t flow_hash(FlowId flow, SatId sat) {
    const std::uint64_t joined =
        (static_cast<std::uint64_t>(flow.value) << 32U) | sat.value;
    return mix64(joined);
}

constexpr double progress_epsilon = 1e-12;

// Strict forward progress on the cached pure-orbital field.  The tuple
// (delay, hops) must decrease lexicographically; a finite target therefore
// cannot be revisited and the walk terminates in at most N hops.
bool orbital_progress(Time next_delay_s, std::uint32_t next_hops,
                      Time current_delay_s, std::uint32_t current_hops) {
    if (!std::isfinite(current_delay_s) || !std::isfinite(next_delay_s)) {
        return false;
    }
    if (next_delay_s < current_delay_s - progress_epsilon) {
        return true;
    }
    return next_delay_s <= current_delay_s + progress_epsilon &&
        next_hops < current_hops;
}

Direction choose_tied_direction(const RouteView& view,
                                std::span<const Direction> tied,
                                std::mt19937_64* prng) {
    if (tied.empty()) {
        throw std::logic_error("tie selection requires at least one candidate");
    }
    switch (view.tie_break) {
    case TieBreak::fixed:
        return tied.front();
    case TieBreak::flow_hash:
        return tied[flow_hash(view.flow_id, view.sat) % tied.size()];
    case TieBreak::sida: {
        const std::uint64_t turn = static_cast<std::uint64_t>(view.flow_id.value) +
            view.hop_count;
        return tied[turn % tied.size()];
    }
    case TieBreak::random:
        if (prng == nullptr) {
            throw std::invalid_argument("random tie break requires a deterministic prng");
        }
        {
            std::uniform_int_distribution<std::size_t> distribution(0, tied.size() - 1U);
            return tied[distribution(*prng)];
        }
    default:
        throw std::invalid_argument("unknown tie-break policy");
    }
}

std::optional<Action> choose_tied_action(const RouteView& view,
                                         std::span<const Direction> tied,
                                         std::mt19937_64* prng) {
    if (tied.empty()) {
        return std::nullopt;
    }
    return action(choose_tied_direction(view, tied, prng));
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

constexpr std::uint32_t no_heap_entry = std::numeric_limits<std::uint32_t>::max();

bool heap_less(const std::vector<double>& distance, SatId left, SatId right) {
    return distance[left.value] < distance[right.value] ||
        (distance[left.value] == distance[right.value] && left.value < right.value);
}

void heap_swap(std::vector<SatId>& heap, std::vector<std::uint32_t>& position,
               std::size_t left, std::size_t right) {
    std::swap(heap[left], heap[right]);
    position[heap[left].value] = static_cast<std::uint32_t>(left);
    position[heap[right].value] = static_cast<std::uint32_t>(right);
}

void heap_sift_up(const std::vector<double>& distance, std::vector<SatId>& heap,
                  std::vector<std::uint32_t>& position, std::size_t index) {
    while (index != 0U) {
        const std::size_t parent = (index - 1U) / 2U;
        if (!heap_less(distance, heap[index], heap[parent])) {
            return;
        }
        heap_swap(heap, position, index, parent);
        index = parent;
    }
}

void heap_sift_down(const std::vector<double>& distance, std::vector<SatId>& heap,
                    std::vector<std::uint32_t>& position, std::size_t index) {
    while (true) {
        const std::size_t left = index * 2U + 1U;
        if (left >= heap.size()) {
            return;
        }
        const std::size_t right = left + 1U;
        const std::size_t child =
            right < heap.size() && heap_less(distance, heap[right], heap[left])
                ? right
                : left;
        if (!heap_less(distance, heap[child], heap[index])) {
            return;
        }
        heap_swap(heap, position, index, child);
        index = child;
    }
}

void heap_insert_or_decrease(const std::vector<double>& distance,
                             std::vector<SatId>& heap,
                             std::vector<std::uint32_t>& position, SatId sat) {
    std::uint32_t& stored = position[sat.value];
    if (stored == no_heap_entry) {
        stored = static_cast<std::uint32_t>(heap.size());
        heap.push_back(sat);
    }
    heap_sift_up(distance, heap, position, stored);
}

SatId heap_pop(std::vector<double>& distance, std::vector<SatId>& heap,
               std::vector<std::uint32_t>& position) {
    const SatId top = heap.front();
    position[top.value] = no_heap_entry;
    const SatId last = heap.back();
    heap.pop_back();
    if (!heap.empty()) {
        heap.front() = last;
        position[last.value] = 0U;
        heap_sift_down(distance, heap, position, 0U);
    }
    return top;
}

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
                          std::vector<std::uint8_t>& settled,
                          std::vector<SatId>& heap,
                          std::vector<std::uint32_t>& heap_position,
                          EdgeCost edge_cost) {
    begin_epoch(epoch, stamp);
    heap.clear();
    const auto reset_heap = [&] {
        for (SatId sat : heap) {
            heap_position[sat.value] = no_heap_entry;
        }
        heap.clear();
    };

    try {
        for (SatId target : targets) {
            if (!is_routable_target(target, root, previous) ||
                stamp[target.value] == epoch) {
                continue;
            }
            stamp[target.value] = epoch;
            distance[target.value] = 0.0;
            settled[target.value] = 0U;
            heap_insert_or_decrease(distance, heap, heap_position, target);
        }

        while (!heap.empty()) {
            const SatId current = heap_pop(distance, heap, heap_position);
            settled[current.value] = 1U;
            if (current.value == root ||
                (previous.has_value() && current.value == previous->value)) {
                continue;
            }

            const Neighbors& peers = topology.neighbors(current);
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
                const double candidate = distance[current.value] + *edge_delay;
                if (!std::isfinite(candidate)) {
                    throw std::logic_error("routing cost overflowed or became non-finite");
                }
                if (stamp[predecessor->value] != epoch ||
                    candidate < distance[predecessor->value]) {
                    stamp[predecessor->value] = epoch;
                    distance[predecessor->value] = candidate;
                    settled[predecessor->value] = 0U;
                    heap_insert_or_decrease(distance, heap, heap_position, *predecessor);
                }
            }
        }
    } catch (...) {
        reset_heap();
        throw;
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

double link_utilization(const LinkState& link) {
    if (link.waiting_bits < 0 || link.waiting_control_bits < 0 || link.buffer_bits < 0) {
        throw std::logic_error("link utilization requires non-negative queue and buffer bits");
    }
    if (link.buffer_bits == 0) {
        return 0.0;
    }
    if (link.waiting_bits > link.buffer_bits ||
        link.waiting_control_bits > link.buffer_bits - link.waiting_bits) {
        throw std::logic_error("link queue exceeds finite buffer capacity");
    }
    return static_cast<double>(link.waiting_bits) / static_cast<double>(link.buffer_bits) +
        static_cast<double>(link.waiting_control_bits) /
            static_cast<double>(link.buffer_bits);
}

bool has_finite_advertised_delay(const Advertisement& advertisement) {
    for (Direction direction : directions) {
        if (std::isfinite(advertisement.delay_s[index(direction)])) {
            return true;
        }
    }
    return false;
}

std::uint64_t flowlet_tie_key(const RouteView& view) {
    // The kernel encodes flowlet_id as (flow_id << 32) ^ flowlet_seq. Mix it
    // nonlinearly before combining with an independent flow/sat key so the two
    // flow-id copies cannot cancel by XOR.
    const std::uint64_t flowlet_key = mix64(view.flowlet_id);
    return mix64(flow_hash(view.flow_id, view.sat) ^ flowlet_key);
}

std::optional<Action> choose_weighted_action(
    std::span<const Direction> candidates, std::span<const double> weights,
    std::uint64_t key) {
    if (candidates.size() != weights.size()) {
        throw std::logic_error("weighted route candidates and weights disagree");
    }
    long double total = 0.0L;
    for (double weight : weights) {
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::logic_error("route weights must be finite and non-negative");
        }
        total += static_cast<long double>(weight);
    }
    if (!(total > 0.0L)) {
        return std::nullopt;
    }
    const double unit = std::ldexp(static_cast<double>(key >> 11U), -53);
    long double threshold = static_cast<long double>(unit) * total;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        threshold -= static_cast<long double>(weights[i]);
        if (threshold < 0.0L) {
            return action(candidates[i]);
        }
    }
    return action(candidates.back());
}

} // namespace

Topology::Topology(const OrbitConfig& orbit) {
    if (orbit.satellites == 0 || orbit.planes == 0 ||
        orbit.satellites % orbit.planes != 0) {
        throw std::invalid_argument(
            "orbit satellites and planes must be positive, with satellites divisible by planes");
    }
    switch (orbit.topology_kind) {
    case TopologyKind::grid_4isl:
        break;
    case TopologyKind::brick_3isl:
        if (orbit.planes < 2 || orbit.planes % 2U != 0U) {
            throw std::invalid_argument(
                "brick_3isl topology requires an even number of at least two planes");
        }
        break;
    default:
        throw std::invalid_argument("unknown topology kind");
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
            if (orbit.topology_kind == TopologyKind::grid_4isl) {
                const std::uint32_t east_plane = (plane + 1U) % orbit.planes;
                const std::uint32_t west_plane = (plane + orbit.planes - 1U) % orbit.planes;
                adjacency_[sat][index(Direction::east)] =
                    SatId{east_plane * per_plane + within};
                adjacency_[sat][index(Direction::west)] =
                    SatId{west_plane * per_plane + within};
            } else if ((plane + within) % 2U == 0U) {
                const std::uint32_t east_plane = (plane + 1U) % orbit.planes;
                adjacency_[sat][index(Direction::east)] =
                    SatId{east_plane * per_plane + within};
            } else {
                const std::uint32_t west_plane = (plane + orbit.planes - 1U) % orbit.planes;
                adjacency_[sat][index(Direction::west)] =
                    SatId{west_plane * per_plane + within};
            }
        }
    }
    orbit_ = orbit;
    verify();
}

Topology::Topology(std::vector<Neighbors> adjacency,
                   std::optional<OrbitConfig> orbit)
    : adjacency_(std::move(adjacency)) {
    if (adjacency_.empty()) {
        throw std::invalid_argument("topology requires at least one satellite");
    }
    verify();
    if (orbit.has_value()) {
        const Topology canonical(*orbit);
        if (canonical.size() != adjacency_.size()) {
            throw std::invalid_argument(
                "topology orbit satellite count does not match adjacency");
        }
        for (std::uint32_t sat = 0; sat < adjacency_.size(); ++sat) {
            std::array<std::uint32_t, 4> actual{};
            std::array<std::uint32_t, 4> expected{};
            std::size_t actual_count = 0;
            std::size_t expected_count = 0;
            for (const auto& peer : adjacency_[sat]) {
                if (peer.has_value()) {
                    actual[actual_count++] = peer->value;
                }
            }
            for (const auto& peer : canonical.neighbors(SatId{sat})) {
                if (peer.has_value()) {
                    expected[expected_count++] = peer->value;
                }
            }
            std::sort(actual.begin(), actual.begin() + static_cast<std::ptrdiff_t>(actual_count));
            std::sort(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(expected_count));
            if (actual_count != expected_count ||
                !std::equal(actual.begin(),
                            actual.begin() + static_cast<std::ptrdiff_t>(actual_count),
                            expected.begin())) {
                throw std::invalid_argument(
                    "topology adjacency is not a port permutation of the declared orbit");
            }
        }
        orbit_ = *orbit;
    }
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
        if (orbit_.has_value() && orbit_->topology_kind == TopologyKind::brick_3isl) {
            const auto degree = static_cast<std::uint32_t>(std::count_if(
                edges.begin(), edges.end(),
                [](const std::optional<SatId>& peer) { return peer.has_value(); }));
            if (degree != 3U) {
                throw std::invalid_argument(
                    "brick_3isl topology requires exactly three ISLs per satellite");
            }
        }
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
        if (!peer.has_value()) {
            continue;
        }
        const LinkState& link = view.links[index(direction)];
        if (!link.available ||
            (!view.attempt_isl_admission && !link_admits(link, view.packet_bits))) {
            continue;
        }
        if (view.previous.has_value() && peer->value == view.previous->value) {
            continue;
        }
        mask[index(action(direction))] = true;
    }

    const auto any = [](const ActionMask& candidate) {
        for (bool value : candidate) {
            if (value) {
                return true;
            }
        }
        return false;
    };
    if (view.tabu_history_full && !view.visited_sats.empty()) {
        ActionMask tabu = mask;
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!peer.has_value()) {
                continue;
            }
            for (SatId seen : view.visited_sats) {
                if (seen.value == peer->value) {
                    tabu[index(action(direction))] = false;
                    break;
                }
            }
        }
        if (any(tabu)) {
            return tabu;
        }
        if (any(mask)) {
            if (view.tabu_fallback_count != nullptr) {
                ++*view.tabu_fallback_count;
            }
            return mask;
        }
    } else if (view.tabu_history_len != 0 && !view.recent_sats.empty()) {
        // Exclude trailing self-entry (pushed on arrival at view.sat) so
        // tabu_history_len genuinely masks the last K previously visited hops.
        std::size_t recent_end = view.recent_sats.size();
        if (recent_end > 0 &&
            view.recent_sats[recent_end - 1U].value == view.sat.value) {
            --recent_end;
        }
        if (recent_end != 0) {
            const std::size_t history = std::min<std::size_t>(
                view.tabu_history_len, recent_end);
            const std::size_t first = recent_end - history;
            ActionMask tabu = mask;
            for (Direction direction : directions) {
                const auto& peer = peers[index(direction)];
                if (!peer.has_value()) {
                    continue;
                }
                for (std::size_t i = first; i < recent_end; ++i) {
                    if (view.recent_sats[i].value == peer->value) {
                        tabu[index(action(direction))] = false;
                        break;
                    }
                }
            }
            if (any(tabu)) {
                return tabu;
            }
            if (any(mask)) {
                if (view.tabu_fallback_count != nullptr) {
                    ++*view.tabu_fallback_count;
                }
                return mask;
            }
        } else if (any(mask)) {
            return mask;
        }
    } else {
        return mask;
    }
    // Degrade to the immediate-reverse-only mask before ever deadlocking.
    if (any(mask)) {
        return mask;
    }
    ActionMask fallback{};
    fallback[index(Action::deliver)] = view.direct_delivery;
    for (Direction direction : directions) {
        const auto& peer = peers[index(direction)];
        if (!peer.has_value()) {
            continue;
        }
        const LinkState& link = view.links[index(direction)];
        if (!link.available) {
            continue;
        }
        if (!view.attempt_isl_admission && !link_admits(link, view.packet_bits)) {
            continue;
        }
        fallback[index(action(direction))] = true;
    }
    return fallback;
}

RouteScratch::RouteScratch(std::uint32_t satellites, std::uint32_t cells)
    : distance_(satellites),
      stamp_(satellites, std::numeric_limits<std::uint32_t>::max()),
      delay_(satellites),
      settled_(satellites),
      heap_(),
      heap_position_(satellites, std::numeric_limits<std::uint32_t>::max()),
      cells_(cells),
      elb_peer_state_(static_cast<std::size_t>(satellites) * directions.size()),
      orbital_paths_(cells == 0U ? 1U : cells) {
    if (satellites == 0) {
        throw std::invalid_argument("RouteScratch requires at least one satellite");
    }
    // One suffix row per destination cell (one fallback row when the caller
    // did not request cell-indexed storage).  Both arrays are sized here so
    // snapshot/target changes only overwrite memory, never allocate.
    for (OrbitalPathRow& row : orbital_paths_) {
        if (static_cast<std::size_t>(satellites) >
            std::numeric_limits<std::size_t>::max() / 2U) {
            throw std::length_error(
                "RouteScratch orbital suffix storage size overflows size_t");
        }
        row.delay.assign(satellites, infinity);
        row.hops.assign(satellites,
                        std::numeric_limits<std::uint32_t>::max());
    }
    frontier_.reserve(satellites);
    targets_.reserve(satellites);
    heap_.reserve(satellites);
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

template <typename Row>
Row* ensure_orbital_row_impl(
    const RouteView& view,
    std::optional<SatId> target,
    std::uint32_t cells,
    std::vector<Row>& orbital_paths,
    std::vector<SatId>& frontier,
    std::uint32_t& epoch,
    std::vector<std::uint32_t>& stamp,
    std::vector<std::uint8_t>& settled,
    std::vector<SatId>& heap,
    std::vector<std::uint32_t>& heap_position) {
    if (view.orbital_link_delay_s.empty()) {
        return nullptr;
    }
    if (view.orbital_link_delay_s.size() != view.topology.size()) {
        throw std::invalid_argument(
            "orbital delay table size must match topology");
    }
    if (!std::isfinite(view.orbital_snapshot_at) ||
        view.orbital_snapshot_at < 0.0 || view.orbital_snapshot_at > view.now) {
        throw std::invalid_argument("orbital snapshot must be causal and finite");
    }
    if (!target.has_value() || target->value >= view.topology.size()) {
        throw std::out_of_range("orbital target is outside topology");
    }
    if (cells != 0U && view.dst.value >= cells) {
        throw std::out_of_range(
            "destination cell is outside orbital suffix storage");
    }
    const std::size_t row_index =
        cells != 0U ? static_cast<std::size_t>(view.dst.value) : 0U;
    Row& row = orbital_paths.at(row_index);
    if (row.snapshot_at != -infinity &&
        view.orbital_snapshot_at < row.snapshot_at) {
        throw std::logic_error("orbital snapshot moved backward");
    }
    const bool use_multi = !view.orbital_destination_sats.empty();
    if (row.snapshot_at == view.orbital_snapshot_at &&
        row.target == target &&
        row.multi_egress == use_multi &&
        row.destination_sats.size() == view.orbital_destination_sats.size() &&
        std::equal(row.destination_sats.begin(), row.destination_sats.end(),
                   view.orbital_destination_sats.begin())) {
        return &row;
    }
    row.snapshot_at = -infinity;
    row.target.reset();
    row.multi_egress = false;
    row.destination_sats.clear();
    for (SatId sat{0}; sat.value < view.topology.size(); ++sat.value) {
        for (Direction direction : directions) {
            const double value =
                view.orbital_link_delay_s[sat.value][index(direction)];
            if (std::isnan(value) || value < 0.0) {
                throw std::logic_error(
                    "orbital link delay must be non-negative or +infinity");
            }
        }
    }

    const std::array<SatId, 1> single_target{*target};
    const std::span<const SatId> targets_span =
        use_multi ? view.orbital_destination_sats : std::span<const SatId>{single_target};
    std::fill(row.delay.begin(), row.delay.end(), infinity);
    std::fill(row.hops.begin(), row.hops.end(),
              std::numeric_limits<std::uint32_t>::max());
    frontier.clear();
    for (SatId t : targets_span) {
        if (t.value >= view.topology.size()) {
            throw std::out_of_range("orbital target is outside topology");
        }
        if (row.hops[t.value] == std::numeric_limits<std::uint32_t>::max()) {
            row.hops[t.value] = 0U;
            frontier.push_back(t);
        }
    }
    for (std::size_t head = 0; head < frontier.size(); ++head) {
        const SatId current = frontier[head];
        const Neighbors& peers = view.topology.neighbors(current);
        for (Direction direction : directions) {
            const auto& predecessor = peers[index(direction)];
            if (!predecessor.has_value()) {
                continue;
            }
            const double propagation =
                view.orbital_link_delay_s[predecessor->value]
                    [index(opposite(direction))];
            if (!std::isfinite(propagation)) {
                continue;
            }
            if (row.hops[predecessor->value] !=
                std::numeric_limits<std::uint32_t>::max()) {
                continue;
            }
            if (row.hops[current.value] ==
                std::numeric_limits<std::uint32_t>::max() - 1U) {
                throw std::overflow_error(
                    "orbital hop distance overflowed");
            }
            row.hops[predecessor->value] =
                row.hops[current.value] + 1U;
            frontier.push_back(*predecessor);
        }
    }
    frontier.clear();

    reverse_delay_search(
        view.topology, targets_span, no_heap_entry, std::nullopt,
        epoch, stamp, row.delay, settled, heap, heap_position,
        [&](SatId predecessor, Direction direction)
            -> std::optional<double> {
            const auto& neighbor =
                view.topology.neighbors(predecessor)[index(direction)];
            if (!neighbor.has_value()) {
                return std::nullopt;
            }
            const double value =
                view.orbital_link_delay_s[predecessor.value]
                    [index(direction)];
            if (!std::isfinite(value)) {
                return std::nullopt;
            }
            return value;
        });
    row.snapshot_at = view.orbital_snapshot_at;
    row.target = target;
    row.multi_egress = use_multi;
    row.destination_sats.assign(view.orbital_destination_sats.begin(),
                                view.orbital_destination_sats.end());
    return &row;
}

std::span<const double> RouteScratch::orbital_delays(const RouteView& view) {
    if (!view.orbital_destination_sat) {
        return {};
    }
    const auto* row = ensure_orbital_row_impl(
        view, view.orbital_destination_sat, cells_, orbital_paths_,
        frontier_, epoch_, stamp_, settled_, heap_, heap_position_);
    return row ? std::span<const double>(row->delay) : std::span<const double>{};
}

std::span<const std::uint32_t> RouteScratch::orbital_hops(const RouteView& view) {
    if (!view.orbital_destination_sat) {
        return {};
    }
    const auto* row = ensure_orbital_row_impl(
        view, view.orbital_destination_sat, cells_, orbital_paths_,
        frontier_, epoch_, stamp_, settled_, heap_, heap_position_);
    return row ? std::span<const std::uint32_t>(row->hops)
               : std::span<const std::uint32_t>{};
}

std::optional<Action> RouteScratch::select(RoutingKind kind, const RouteView& view,
                                           ActionMask legal,
                                           std::mt19937_64* prng) {
    validate_route_view(view, distance_.size());
    validate_tie_break(view.tie_break);

    if (kind == RoutingKind::learned) {
        throw std::invalid_argument(
            "learned policy consumes the action mask and is not selected by RouteScratch");
    }
    if (kind == RoutingKind::primal_cvar) {
        throw std::invalid_argument(
            "primal_cvar requires its learning path and is not implemented by RouteScratch");
    }
    if (kind != RoutingKind::shortest_hop && kind != RoutingKind::shortest_delay &&
        kind != RoutingKind::flowlet_ecmp &&
        kind != RoutingKind::ddv &&
        kind != RoutingKind::ti_lfa_srdt &&
        kind != RoutingKind::brace_control &&
        kind != RoutingKind::elb_transition_control &&
        kind != RoutingKind::shortest_propagation &&
        kind != RoutingKind::ddv_causal_pred &&
        kind != RoutingKind::ddv_loop_escape) {
        throw std::invalid_argument("unknown routing kind");
    }
    if (kind == RoutingKind::brace_control &&
        (!std::isfinite(view.brace_kappa) || view.brace_kappa < 0.0)) {
        throw std::invalid_argument("brace kappa must be finite and non-negative");
    }
    if (kind == RoutingKind::brace_control &&
        (!std::isfinite(view.brace_a1) || view.brace_a1 < 0.0 ||
         !std::isfinite(view.brace_a2) || view.brace_a2 > 1.0 ||
         !(view.brace_a1 < view.brace_a2) ||
         !std::isfinite(view.brace_chi1) || view.brace_chi1 < 0.0 ||
         view.brace_chi1 > 1.0 ||
         !std::isfinite(view.brace_chi2) || view.brace_chi2 < 0.0 ||
         view.brace_chi2 > 1.0 ||
         !std::isfinite(view.brace_epsilon) || !(view.brace_epsilon > 0.0) ||
         view.brace_epsilon > 1.0)) {
        throw std::invalid_argument("invalid BRACE periodic split parameters");
    }
    if (kind == RoutingKind::elb_transition_control &&
        (!std::isfinite(view.elb_warning) || view.elb_warning < 0.0 ||
         view.elb_warning > 1.0 ||
         !std::isfinite(view.elb_busy) || view.elb_busy < 0.0 ||
         view.elb_busy > 1.0 ||
         !(view.elb_warning < view.elb_busy) ||
         !std::isfinite(view.elb_reduction) || view.elb_reduction < 0.0 ||
         view.elb_reduction > 1.0 ||
         !std::isfinite(view.elb_recovery_reduction) ||
         view.elb_recovery_reduction < 0.0 ||
         view.elb_recovery_reduction > 1.0)) {
        throw std::invalid_argument("invalid ELB transition thresholds or reduction");
    }

    BraceDiagnostics* const brace_diag =
        kind == RoutingKind::brace_control ? view.brace_diag : nullptr;
    if (brace_diag != nullptr) {
        ++brace_diag->decisions;
    }
    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    const auto min_legal_action = [&]() -> std::optional<Action> {
        std::array<Direction, directions.size()> tied{};
        std::size_t tied_count = 0;
        double best_cost = infinity;
        const Neighbors& peers = view.topology.neighbors(view.sat);
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!peer.has_value() || !legal[index(action(direction))]) {
                continue;
            }
            double cost = infinity;
            if (view.orbital_link_delay_s.size() == view.topology.size()) {
                cost = view.orbital_link_delay_s[view.sat.value][index(direction)];
            }
            if (!std::isfinite(cost)) {
                cost = view.links[index(direction)].delay_s;
            }
            if (!std::isfinite(cost)) {
                cost = view.links[index(direction)].propagation_s;
            }
            if (!std::isfinite(cost)) {
                cost = 0.0;
            }
            if (tied_count == 0U || cost < best_cost - 1e-12) {
                tied[0] = direction;
                tied_count = 1;
                best_cost = cost;
            } else if (cost <= best_cost + 1e-12) {
                tied[tied_count++] = direction;
            }
        }
        return choose_tied_action(
            view, std::span<const Direction>{tied.data(), tied_count}, prng);
    };
    const auto strict_orbital_legal_fallback =
        [&](ActionMask action_legal, bool flowlet_hash) -> std::optional<Action> {
        const auto dist = orbital_delays(view);
        if (!dist.empty()) {
            const Neighbors& peers = view.topology.neighbors(view.sat);
            std::array<Direction, directions.size()> tied{};
            std::size_t tied_count = 0;
            double best_cost = infinity;
            for (Direction direction : directions) {
                const auto& peer = peers[index(direction)];
                if (!peer.has_value() || !action_legal[index(action(direction))]) {
                    continue;
                }
                const double suffix = dist[peer->value];
                if (!std::isfinite(suffix)) {
                    continue;
                }
                double hop_cost = infinity;
                if (view.orbital_link_delay_s.size() == view.topology.size()) {
                    hop_cost = view.orbital_link_delay_s[view.sat.value][index(direction)];
                }
                if (!std::isfinite(hop_cost)) {
                    hop_cost = view.links[index(direction)].propagation_s;
                }
                if (!std::isfinite(hop_cost)) {
                    hop_cost = view.links[index(direction)].delay_s;
                }
                if (!std::isfinite(hop_cost)) {
                    continue;
                }
                const double total = hop_cost + suffix;
                if (!std::isfinite(total)) {
                    continue;
                }
                if (tied_count == 0U || total < best_cost - 1e-12) {
                    tied[0] = direction;
                    tied_count = 1;
                    best_cost = total;
                } else if (total <= best_cost + 1e-12) {
                    tied[tied_count++] = direction;
                }
            }
            if (tied_count > 0U) {
                RouteView tie_view = view;
                if (flowlet_hash) {
                    tie_view.flow_id =
                        FlowId{static_cast<std::uint32_t>(flowlet_tie_key(view))};
                }
                const auto chosen = choose_tied_action(
                    tie_view, std::span<const Direction>{tied.data(), tied_count}, prng);
                if (chosen.has_value()) {
                    return chosen;
                }
            }
        }
        return min_legal_action();
    };
    if (kind == RoutingKind::ti_lfa_srdt) {
        const auto& peers = view.topology.neighbors(view.sat);
        const auto local = view.cache.lookup(view.sat, view.now);
        auto up = [&](Direction d) {
            return view.links[index(d)].available &&
                (!local || std::isfinite(local->advertisement.delay_s[index(d)]));
        };
        // Reconstruct the nominal first hop without feeding the failure mask
        // into SPF. Never admit a reconstructed edge to the forwarding path.
        RouteView nominal = view;
        ActionMask mask = legal;
        if (view.orbital_link_delay_s.size() == view.topology.size()) {
            for (Direction d : directions) {
                const auto peer = peers[index(d)];
                if (!peer || peer == view.previous || legal[index(action(d))]) continue;
                const double cost = view.orbital_link_delay_s[view.sat.value][index(d)];
                if (!std::isfinite(cost)) continue;
                nominal.links[index(d)].available = true;
                nominal.links[index(d)].delay_s = cost;
                mask[index(action(d))] = true;
            }
        }
        const auto primary = select(RoutingKind::shortest_delay, nominal, mask, prng);
        for (Direction d : directions) {
            if (primary == action(d) && legal[index(action(d))] && up(d)) return primary;
        }
        // Reuse only the queue- and outage-independent orbital metric.
        const auto dist = orbital_delays(view);
        if (dist.empty()) {
            return view.strict_paper_mode ? min_legal_action() : std::nullopt;
        }
        const double here = dist[view.sat.value];
        std::optional<Action> best;
        int best_rank = 3;
        double best_cost = infinity;
        for (Direction d : directions) {
            const auto peer = peers[index(d)];
            if (!peer || peer == view.previous) continue;
            const double remaining = dist[peer->value];
            const bool downstream = remaining < here;
            if (!legal[index(action(d))] || !up(d)) continue;
            // Strict downstream implies LFA for positive link costs. At a
            // hole boundary allow a non-returning, non-progressing escape.
            int rank = downstream ? 0 : 1;
            const double hop_cost = (view.orbital_link_delay_s.size() == view.topology.size())
                ? view.orbital_link_delay_s[view.sat.value][index(d)]
                : view.links[index(d)].propagation_s;
            const double cost = remaining + hop_cost;
            if (rank < best_rank || (rank == best_rank && cost < best_cost)) {
                best = action(d);
                best_rank = rank;
                best_cost = cost;
            }
        }
        if (best.has_value()) {
            return best;
        }
        return view.strict_paper_mode ? strict_orbital_legal_fallback(legal, false)
                                      : std::nullopt;
    }
    if (kind == RoutingKind::ddv ||
        kind == RoutingKind::ddv_causal_pred ||
        kind == RoutingKind::ddv_loop_escape) {
        if (cells_ == 0U || view.dst.value >= cells_) {
            throw std::invalid_argument("ddv destination is outside its cell grid");
        }
        if (view.ddv_diag != nullptr) {
            ++view.ddv_diag->decisions;
            if (view.ddv_local_queue_from_adv) {
                view.ddv_diag->local_queue_age_sum +=
                    view.ddv_snapshot_age_s;
                ++view.ddv_diag->local_queue_age_samples;
                view.ddv_diag->mean_local_queue_age_s =
                    view.ddv_diag->local_queue_age_sum /
                    static_cast<double>(view.ddv_diag->local_queue_age_samples);
            }
        }
        const Neighbors& peers = view.topology.neighbors(view.sat);
        const auto peer_potential = [&](SatId peer) -> std::optional<float> {
            const auto entry = view.cache.lookup(peer, view.now);
            if (!entry.has_value() ||
                entry->advertisement.cell_potential.size() != cells_) {
                return std::nullopt;
            }
            return entry->advertisement.cell_potential[view.dst.value];
        };
        std::span<const double> orbital_suffix{};
        double own_orbital_delay = infinity;
        if (kind == RoutingKind::ddv_loop_escape) {
            orbital_suffix = orbital_delays(view);
            if (view.sat.value < orbital_suffix.size()) {
                own_orbital_delay = orbital_suffix[view.sat.value];
            }
        }
        const auto strict_progress = [&](SatId peer) -> bool {
            const double peer_delay = peer.value < orbital_suffix.size()
                ? orbital_suffix[peer.value] : infinity;
            return std::isfinite(own_orbital_delay) &&
                std::isfinite(peer_delay) &&
                peer_delay < own_orbital_delay - 1e-6;
        };
        struct Ties {
            std::array<Direction, directions.size()> ports{};
            std::size_t count{};
            double best = infinity;

            void consider(Direction direction, double cost) {
                if (count == 0 || cost < best - 1e-12) {
                    ports[0] = direction;
                    count = 1;
                    best = cost;
                } else if (cost <= best + 1e-12) {
                    ports[count++] = direction;
                }
            }
            std::span<const Direction> span() const { return {ports.data(), count}; }
        };
        Ties tied, progress_tied;
        for (Direction direction : directions) {
            const std::size_t action_index = index(action(direction));
            const auto& peer = peers[index(direction)];
            if (!legal[action_index] || !peer.has_value()) {
                continue;
            }
            const LinkState& link = view.links[index(direction)];
            double propagation = link.propagation_s;
            if (!std::isfinite(propagation) && !view.orbital_link_delay_s.empty()) {
                propagation = view.orbital_link_delay_s[view.sat.value][index(direction)];
            }
            if (!std::isfinite(propagation)) {
                continue;
            }
            if (!std::isfinite(link.effective_rate_bps) ||
                !(link.effective_rate_bps > 0.0)) {
                continue;
            }
            const bool causal_queue = kind != RoutingKind::ddv;
            const double waiting = causal_queue
                ? static_cast<double>(std::max<Bits>(
                      0, view.ddv_predicted_waiting_bits[index(direction)]))
                : view.ddv_local_queue_from_adv
                      ? static_cast<double>(
                            view.ddv_waiting_bits[index(direction)])
                      : static_cast<double>(link.waiting_bits) +
                            static_cast<double>(link.waiting_control_bits);
            const double queue_s = std::min(view.beta_tau_max_s,
                                            waiting / link.effective_rate_bps);
            const auto suffix = peer_potential(*peer);
            if (view.ddv_diag != nullptr) {
                if (suffix.has_value()) {
                    ++view.ddv_diag->peer_cache_hits;
                } else {
                    ++view.ddv_diag->peer_cache_misses;
                }
            }
            // A missing advertisement is a causal cache miss, not evidence.
            const double suffix_s = suffix.has_value()
                ? static_cast<double>(*suffix) : 0.5;
            double cost = propagation + view.beta_q * queue_s + suffix_s;
            if (!std::isfinite(cost)) {
                continue;
            }
            if (kind == RoutingKind::ddv_loop_escape) {
                if (strict_progress(*peer)) {
                    progress_tied.consider(direction, cost);
                } else if (view.hop_count > 8U) {
                    cost += std::min(0.15, 0.005 * (view.hop_count - 8U));
                }
            }
            tied.consider(direction, cost);
        }
        const bool rescue = kind == RoutingKind::ddv_loop_escape &&
            view.hop_count >= 28U && progress_tied.count != 0;
        const auto selected = choose_tied_action(
            view, rescue ? progress_tied.span() : tied.span(), prng);
        if (selected.has_value() || !view.strict_paper_mode) {
            return selected;
        }
        return min_legal_action();
    }
    // ---- V2.1 reusable orbital field helpers -------------------------
    // The header is frozen, so these helpers are defined once in this member
    // function instead of as private methods.  They use only preallocated
    // scratch state and are shared by SkyLink, the phase-1 critical-route
    // fallbacks, and the legacy geographic path.
    const auto ensure_orbital_row =
        [&](std::optional<SatId> target) -> OrbitalPathRow* {
        return ensure_orbital_row_impl(
            view, target, cells_, orbital_paths_, frontier_, epoch_, stamp_,
            settled_, heap_, heap_position_);
    };

    const auto orbital_anchor = [&]() -> std::optional<SatId> {
        if (view.orbital_destination_sat.has_value() &&
            is_routable_target(*view.orbital_destination_sat, view.sat.value,
                               view.previous)) {
            return view.orbital_destination_sat;
        }
        return std::nullopt;
    };

    // Rank only the fixed four legal directions. Each candidate must make
    // strict pure-orbital progress; the model cost is local link delay plus
    // the orbital remainder. Baseline fallbacks use the deterministic cost.
    // No LocalCache or remote instantaneous state is read here.
    const auto orbital_progress_action =
        [&](OrbitalPathRow& row, ActionMask action_legal,
            bool consult_fresh_peer) -> std::optional<Action> {
        const double root_delay = row.delay[view.sat.value];
        if (!std::isfinite(root_delay)) {
            return std::nullopt;
        }
        const bool hop_policy =
            kind == RoutingKind::shortest_hop || kind == RoutingKind::flowlet_ecmp;
        const auto progresses = [&](SatId from, SatId to) {
            return hop_policy ? row.hops[to.value] < row.hops[from.value]
                              : orbital_progress(row.delay[to.value], row.hops[to.value],
                                                 row.delay[from.value], row.hops[from.value]);
        };
        if (consult_fresh_peer) {
            // Restrict the local overlay to the orbital progress DAG. In
            // increasing potential order, each fresh origin can apply its
            // cached edge sample without searching the constellation again.
            begin_epoch(epoch_, stamp_);
            frontier_.clear();
            for (SatId origin : view.cache.known_origins()) {
                if (std::isfinite(row.delay[origin.value])) {
                    frontier_.push_back(origin);
                }
            }
            std::sort(frontier_.begin(), frontier_.end(), [&](SatId a, SatId b) {
                if (hop_policy) {
                    return row.hops[a.value] < row.hops[b.value];
                }
                if (row.delay[a.value] != row.delay[b.value]) {
                    return row.delay[a.value] < row.delay[b.value];
                }
                return row.hops[a.value] < row.hops[b.value];
            });
            for (SatId origin : frontier_) {
                const auto fresh = view.cache.lookup(origin, view.now);
                if (!fresh || row.hops[origin.value] == 0U) {
                    continue;
                }
                double best = infinity;
                for (Direction dir : directions) {
                    const auto next = view.topology.neighbors(origin)[index(dir)];
                    const double edge = fresh->advertisement.delay_s[index(dir)];
                    if (!next || !std::isfinite(edge) || !progresses(origin, *next)) {
                        continue;
                    }
                    const double suffix = stamp_[next->value] == epoch_
                                              ? delay_[next->value] : row.delay[next->value];
                    best = std::min(best, edge + suffix);
                }
                stamp_[origin.value] = epoch_;
                delay_[origin.value] = best;
            }
            frontier_.clear();
        }
        std::array<Direction, directions.size()> tied{};
        std::size_t tied_count = 0;
        double best_rank = infinity;
        const Neighbors& peers = view.topology.neighbors(view.sat);
        for (Direction direction : directions) {
            const std::size_t action_index = index(action(direction));
            const auto& peer = peers[index(direction)];
            if (!action_legal[action_index] || !peer.has_value()) {
                continue;
            }
            if (!progresses(view.sat, *peer)) {
                continue;
            }
            const LinkState& local_link = view.links[index(direction)];
            if (!local_link.available ||
                !std::isfinite(local_link.delay_s)) {
                throw std::logic_error(
                    "orbital legal local link is unavailable or non-finite");
            }
            const double suffix = consult_fresh_peer && stamp_[peer->value] == epoch_
                                      ? delay_[peer->value] : row.delay[peer->value];
            if (!std::isfinite(suffix)) {
                continue;
            }
            const double model_cost_s = local_link.delay_s + suffix;
            if (!std::isfinite(model_cost_s)) {
                throw std::logic_error("orbital model cost became non-finite");
            }
            const double rank = hop_policy ? static_cast<double>(row.hops[peer->value])
                                           : model_cost_s;
            if (tied_count == 0 || rank < best_rank - progress_epsilon) {
                tied[0] = direction;
                tied_count = 1;
                best_rank = rank;
            } else if (std::abs(rank - best_rank) <= progress_epsilon) {
                tied[tied_count++] = direction;
            }
        }
        if (tied_count == 0U) {
            return std::nullopt;
        }
        RouteView tie_view = view;
        if (kind == RoutingKind::flowlet_ecmp) {
            tie_view.flow_id =
                FlowId{static_cast<std::uint32_t>(flowlet_tie_key(view))};
        }
        return choose_tied_action(tie_view, std::span<const Direction>{tied.data(), tied_count}, prng);
    };

    // Critical-route fallback.  The normal caller has already populated
    // targets_ from fresh serving advertisements; use those first, then the
    // geometric anchor. Suffixes never incorporate live state.
    const auto orbital_fallback_action =
        [&](ActionMask action_legal) -> std::optional<Action> {
        if (view.orbital_link_delay_s.empty()) {
            return std::nullopt;
        }
        // Fresh serving advertisements are preferred; try them in satellite
        // order, then the moving geometric anchor.
        for (SatId candidate : targets_) {
            if (!is_routable_target(candidate, view.sat.value,
                                    view.previous)) {
                continue;
            }
            OrbitalPathRow* row = ensure_orbital_row(candidate);
            if (row == nullptr) {
                continue;
            }
            const auto selected =
                orbital_progress_action(*row, action_legal, true);
            if (selected.has_value()) {
                return selected;
            }
        }
        const std::optional<SatId> anchor = orbital_anchor();
        if (!anchor.has_value()) {
            return std::nullopt;
        }
        OrbitalPathRow* row = ensure_orbital_row(anchor);
        return row == nullptr
                   ? std::nullopt
                   : orbital_progress_action(*row, action_legal, true);
    };

    if (kind == RoutingKind::shortest_propagation) {
        const auto pure_propagation_fallback = [&]() -> std::optional<Action> {
            const Neighbors& peers = view.topology.neighbors(view.sat);
            std::array<Direction, directions.size()> tied{};
            std::size_t tied_count = 0;
            double best_cost = infinity;
            for (Direction direction : directions) {
                const auto& peer = peers[index(direction)];
                if (!peer.has_value() || !legal[index(action(direction))]) {
                    continue;
                }
                double propagation = infinity;
                if (view.orbital_link_delay_s.size() == view.topology.size()) {
                    propagation =
                        view.orbital_link_delay_s[view.sat.value][index(direction)];
                }
                if (!std::isfinite(propagation)) {
                    propagation = view.links[index(direction)].propagation_s;
                }
                if (!std::isfinite(propagation)) {
                    continue;
                }
                if (tied_count == 0U || propagation < best_cost - 1e-12) {
                    tied[0] = direction;
                    tied_count = 1;
                    best_cost = propagation;
                } else if (propagation <= best_cost + 1e-12) {
                    tied[tied_count++] = direction;
                }
            }
            if (tied_count == 0U) {
                for (Direction direction : directions) {
                    const auto& peer = peers[index(direction)];
                    if (peer.has_value() && legal[index(action(direction))]) {
                        return action(direction);
                    }
                }
                return std::nullopt;
            }
            // Pure physical deterministic tie break: lowest port index wins.
            return action(tied[0]);
        };
        const auto suffix = orbital_delays(view);
        if (suffix.empty()) {
            return pure_propagation_fallback();
        }
        const Neighbors& peers = view.topology.neighbors(view.sat);
        std::array<Direction, directions.size()> tied{};
        std::size_t tied_count = 0;
        double best_cost = infinity;
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!peer.has_value() || !legal[index(action(direction))]) {
                continue;
            }
            double propagation = infinity;
            if (view.orbital_link_delay_s.size() == view.topology.size()) {
                propagation =
                    view.orbital_link_delay_s[view.sat.value][index(direction)];
            }
            if (!std::isfinite(propagation)) {
                propagation = view.links[index(direction)].propagation_s;
            }
            if (!std::isfinite(propagation)) {
                continue;
            }
            const double total = propagation + suffix[peer->value];
            if (!std::isfinite(total)) {
                continue;
            }
            if (tied_count == 0U || total < best_cost - 1e-12) {
                tied[0] = direction;
                tied_count = 1;
                best_cost = total;
            } else if (total <= best_cost + 1e-12) {
                tied[tied_count++] = direction;
            }
        }
        if (tied_count == 0U) {
            return pure_propagation_fallback();
        }
        return choose_tied_action(
            view, std::span<const Direction>{tied.data(), tied_count}, prng);
    }

    if (kind == RoutingKind::elb_transition_control) {
        const auto suffix = orbital_delays(view);
        const bool has_suffix = !suffix.empty();
        struct Candidate {
            Direction direction;
            SatId peer;
            double cost;
            unsigned state;
        };
        std::array<Candidate, directions.size()> candidates{};
        std::size_t candidate_count = 0;
        const Neighbors& peers = view.topology.neighbors(view.sat);
        const auto severity = [](unsigned state) -> unsigned {
            switch (state) {
            case 0U: return 0U;
            case 1U: return 1U;
            case 3U: return 2U;
            case 2U: return 3U;
            default: return 3U;
            }
        };
        const auto neighbor_state = [&](Direction direction, SatId peer) -> unsigned {
            const std::size_t state_index =
                static_cast<std::size_t>(view.sat.value) * directions.size() +
                index(direction);
            const auto entry = view.cache.lookup(peer, view.now);
            unsigned computed = 0U;
            if (entry.has_value()) {
                const Advertisement& advertisement = entry->advertisement;
                double worst = 0.0;
                bool has_finite_port = false;
                for (std::size_t port = 0; port < directions.size(); ++port) {
                    const Bits buffer = advertisement.buffer_bits[port];
                    const Bits queue = advertisement.queue_bits[port];
                    if (buffer < 0 || queue < 0) {
                        throw std::logic_error(
                            "advertised queue state must be non-negative");
                    }
                    if (buffer == 0) {
                        continue;
                    }
                    if (queue > buffer) {
                        throw std::logic_error(
                            "advertised queue exceeds finite buffer capacity");
                    }
                    worst = std::max(
                        worst, static_cast<double>(queue) /
                                   static_cast<double>(buffer));
                    has_finite_port = true;
                }
                if (has_finite_port) {
                    if (worst >= view.elb_busy) {
                        computed = 2U;
                    } else if (worst >= view.elb_warning) {
                        computed = 1U;
                    }
                }
            }
            if (!view.elb_hysteresis) {
                return computed;
            }
            unsigned next = computed;
            if (computed == 1U) {
                const std::uint8_t prev = elb_peer_state_[state_index];
                next = (prev == 2U || prev == 3U) ? 3U : 1U;
            }
            elb_peer_state_[state_index] = static_cast<std::uint8_t>(next);
            return next;
        };
        const auto local_cost = [&](Direction direction) -> double {
            double cost = view.links[index(direction)].delay_s;
            if (!std::isfinite(cost)) {
                cost = view.links[index(direction)].propagation_s;
            }
            if (!std::isfinite(cost)) {
                cost = 0.0;
            }
            return cost;
        };
        const auto orbital_cost = [&](Direction direction, SatId peer) -> double {
            double edge = infinity;
            if (view.orbital_link_delay_s.size() == view.topology.size()) {
                edge = view.orbital_link_delay_s[view.sat.value][index(direction)];
            }
            if (!std::isfinite(edge)) {
                edge = view.links[index(direction)].propagation_s;
            }
            if (!std::isfinite(edge) || !std::isfinite(suffix[peer.value])) {
                return infinity;
            }
            return edge + suffix[peer.value];
        };
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!peer.has_value() || !legal[index(action(direction))]) {
                continue;
            }
            double cost = has_suffix ? orbital_cost(direction, *peer) : infinity;
            if (!std::isfinite(cost)) {
                if (has_suffix) {
                    continue;
                }
                cost = local_cost(direction);
            }
            candidates[candidate_count++] = Candidate{
                direction, *peer, cost, neighbor_state(direction, *peer)};
        }
        if (candidate_count == 0U && has_suffix) {
            for (Direction direction : directions) {
                const auto& peer = peers[index(direction)];
                if (!peer.has_value() || !legal[index(action(direction))]) {
                    continue;
                }
                candidates[candidate_count++] = Candidate{
                    direction, *peer, local_cost(direction),
                    neighbor_state(direction, *peer)};
            }
        }
        if (candidate_count == 0U) {
            return min_legal_action();
        }
        const auto choose_with = [&](const auto& accept) -> std::optional<Candidate> {
            std::array<Direction, directions.size()> tied{};
            std::size_t tied_count = 0;
            double best_cost = infinity;
            for (std::size_t i = 0; i < candidate_count; ++i) {
                const Candidate& candidate = candidates[i];
                if (!accept(candidate)) {
                    continue;
                }
                if (tied_count == 0U || candidate.cost < best_cost - 1e-12) {
                    tied[0] = candidate.direction;
                    tied_count = 1;
                    best_cost = candidate.cost;
                } else if (candidate.cost <= best_cost + 1e-12) {
                    tied[tied_count++] = candidate.direction;
                }
            }
            const auto selected = choose_tied_action(
                view, std::span<const Direction>{tied.data(), tied_count}, prng);
            if (!selected.has_value()) {
                return std::nullopt;
            }
            const Direction direction =
                static_cast<Direction>(index(*selected) - 1U);
            for (const Candidate& candidate : candidates) {
                if (candidate.direction == direction) {
                    return candidate;
                }
            }
            return std::nullopt;
        };
        const auto primary = choose_with([](const Candidate&) { return true; });
        if (!primary.has_value()) {
            return min_legal_action();
        }
        if (view.elb_hysteresis) {
            if (primary->state == 2U || primary->state == 3U) {
                const unsigned primary_severity = severity(primary->state);
                unsigned best_severity = primary_severity;
                for (std::size_t i = 0; i < candidate_count; ++i) {
                    const Candidate& candidate = candidates[i];
                    if (candidate.direction != primary->direction &&
                        severity(candidate.state) < primary_severity) {
                        best_severity =
                            std::min(best_severity, severity(candidate.state));
                    }
                }
                if (best_severity < primary_severity) {
                    const auto alternate = choose_with(
                        [&](const Candidate& candidate) {
                            return candidate.direction != primary->direction &&
                                   severity(candidate.state) == best_severity;
                        });
                    if (alternate.has_value()) {
                        const std::uint64_t draw =
                            prng != nullptr ? (*prng)() : flowlet_tie_key(view);
                        const double unit =
                            std::ldexp(static_cast<double>(draw >> 11U), -53);
                        const double divert_prob =
                            primary->state == 2U
                                ? view.elb_reduction
                                : view.elb_recovery_reduction;
                        if (unit < divert_prob) {
                            return action(alternate->direction);
                        }
                    }
                }
            }
        } else if (primary->state == 2U) {
            unsigned best_state = primary->state;
            for (std::size_t i = 0; i < candidate_count; ++i) {
                const Candidate& candidate = candidates[i];
                if (candidate.direction != primary->direction &&
                    candidate.state < primary->state) {
                    best_state = std::min(best_state, candidate.state);
                }
            }
            if (best_state < primary->state) {
                const auto alternate = choose_with(
                    [&](const Candidate& candidate) {
                        return candidate.direction != primary->direction &&
                               candidate.state == best_state;
                    });
                if (alternate.has_value()) {
                    const std::uint64_t draw =
                        prng != nullptr ? (*prng)() : flowlet_tie_key(view);
                    const double unit =
                        std::ldexp(static_cast<double>(draw >> 11U), -53);
                    if (unit < view.elb_reduction) {
                        return action(alternate->direction);
                    }
                }
            }
        }
        return action(primary->direction);
    }

    if (kind == RoutingKind::brace_control) {
        // brace_control reads neighbor state strictly through LocalCache plus
        // causal orbital geometry.
        std::optional<SatId> target = view.orbital_destination_sat;
        OrbitalPathRow* orbital_row = nullptr;
        if (target.has_value() && !view.orbital_link_delay_s.empty()) {
            orbital_row = ensure_orbital_row(target);
        }
        if (orbital_row == nullptr) {
            targets_.clear();
            for (SatId origin : view.cache.known_origins()) {
                const auto entry = view.cache.lookup(origin, view.now);
                if (entry.has_value() && entry->serves(view.dst)) {
                    targets_.push_back(origin);
                }
            }
            reverse_hop_search(view.topology, targets_, view.sat.value,
                               std::nullopt, epoch_, stamp_, distance_,
                               frontier_);
        }
        const auto hop_of = [&](SatId sat) -> double {
            if (orbital_row != nullptr) {
                const std::uint32_t hops = orbital_row->hops[sat.value];
                return hops == std::numeric_limits<std::uint32_t>::max()
                           ? infinity
                           : static_cast<double>(hops);
            }
            return stamp_[sat.value] == epoch_
                       ? static_cast<double>(distance_[sat.value])
                       : infinity;
        };
        const Neighbors& peers = view.topology.neighbors(view.sat);
        std::size_t visited_start = 0;
        std::size_t visited_end = view.visited_sats.size();
        if (view.brace_history_len >= 0) {
            if (visited_end > 0 &&
                view.visited_sats[visited_end - 1U].value == view.sat.value) {
                --visited_end;
            }
            const std::size_t keep =
                static_cast<std::size_t>(view.brace_history_len);
            visited_start = visited_end > keep ? visited_end - keep : 0;
        }
        struct DirectionInfo {
            Direction direction;
            SatId peer;
            double hops;
            bool visited;
        };
        std::array<DirectionInfo, directions.size()> infos{};
        std::size_t legal_count = 0;
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!peer.has_value() || !legal[index(action(direction))]) {
                continue;
            }
            const double peer_hops = hop_of(*peer);
            const double hops =
                std::isfinite(peer_hops) ? 1.0 + peer_hops : infinity;
            bool visited = false;
            for (std::size_t seen_index = visited_start;
                 seen_index < visited_end; ++seen_index) {
                if (view.visited_sats[seen_index].value == peer->value) {
                    visited = true;
                    break;
                }
            }
            infos[legal_count++] = DirectionInfo{direction, *peer, hops, visited};
        }
        if (legal_count == 0U) {
            return std::nullopt;
        }
        const bool has_frozen_slow_weights =
            view.brace_frozen_slow_weights.has_value();
        bool has_unvisited_finite = false;
        bool has_unvisited_legal = false;
        double best_unvisited = infinity;
        for (std::size_t i = 0; i < legal_count; ++i) {
            const DirectionInfo& info = infos[i];
            if (!info.visited) {
                has_unvisited_legal = true;
            }
            if (!info.visited && std::isfinite(info.hops)) {
                has_unvisited_finite = true;
                best_unvisited = std::min(best_unvisited, info.hops);
            }
        }
        if (!has_unvisited_finite &&
            !(has_frozen_slow_weights && has_unvisited_legal)) {
            if (brace_diag != nullptr) {
                ++brace_diag->visited_fallback_count;
            }
            double best_hops = infinity;
            bool any_finite = false;
            for (std::size_t i = 0; i < legal_count; ++i) {
                if (std::isfinite(infos[i].hops)) {
                    any_finite = true;
                    best_hops = std::min(best_hops, infos[i].hops);
                }
            }
            if (!any_finite) {
                return min_legal_action();
            }
            std::array<Direction, directions.size()> tied{};
            std::size_t tied_count = 0;
            for (std::size_t i = 0; i < legal_count; ++i) {
                if (std::isfinite(infos[i].hops) &&
                    infos[i].hops <= best_hops + 1e-12) {
                    tied[tied_count++] = infos[i].direction;
                }
            }
            return choose_tied_action(
                view, std::span<const Direction>{tied.data(), tied_count}, prng);
        }
        const double detour_limit =
            best_unvisited + static_cast<double>(view.brace_max_detour_hops);
        Ports paths{};
        Ports loads{};
        paths.fill(infinity);
        loads.fill(infinity);
        std::array<bool, 4> allowed{};
        std::size_t missing_adv_ports = 0;
        for (std::size_t i = 0; i < legal_count; ++i) {
            const DirectionInfo& info = infos[i];
            const std::size_t direction_index = index(info.direction);
            if (info.visited) {
                continue;
            }
            if (!std::isfinite(info.hops)) {
                if (!has_frozen_slow_weights || has_unvisited_finite) {
                    continue;
                }
            } else if (info.hops > detour_limit + 1e-12) {
                continue;
            }
            allowed[direction_index] = true;
            paths[direction_index] = info.hops;
            if (has_frozen_slow_weights && brace_diag == nullptr) {
                continue;
            }
            const double peer_hops = hop_of(info.peer);
            if (!std::isfinite(peer_hops) || peer_hops <= 0.0) {
                if (!std::isfinite(peer_hops) &&
                    std::isfinite(info.hops)) {
                    ++missing_adv_ports;
                }
                loads[direction_index] = 0.0;
                continue;
            }
            double minimum_load = infinity;
            const auto entry = view.cache.lookup(info.peer, view.now);
            if (entry.has_value() &&
                entry->advertisement.has_period_mean_occupancy) {
                const bool any_finite_delay = has_finite_advertised_delay(
                    entry->advertisement);
                const Neighbors& peer_peers =
                    view.topology.neighbors(info.peer);
                for (Direction direction : directions) {
                    if (any_finite_delay &&
                        !std::isfinite(
                            entry->advertisement.delay_s[index(direction)])) {
                        continue;
                    }
                    const auto& next = peer_peers[index(direction)];
                    if (!next.has_value()) {
                        continue;
                    }
                    const double next_hops = hop_of(*next);
                    if (std::isfinite(next_hops) &&
                        next_hops == peer_hops - 1.0) {
                        const double value =
                            entry->advertisement
                                .period_mean_occupancy[index(direction)];
                        if (std::isfinite(value) && value >= 0.0) {
                            minimum_load = std::min(minimum_load, value);
                        }
                    }
                }
            } else {
                ++missing_adv_ports;
            }
            if (std::isfinite(minimum_load)) {
                loads[direction_index] = minimum_load;
            }
        }
        const BraceParams params{
            view.brace_a1, view.brace_a2, view.brace_chi1,
            view.brace_chi2, view.brace_epsilon};
        Ports weights{};
        if (has_frozen_slow_weights) {
            weights = *view.brace_frozen_slow_weights;
        } else {
            weights = brace_split(paths, loads, params, true);
        }
        if (brace_diag != nullptr) {
            brace_diag->missing_adv_count += missing_adv_ports;
            const double best =
                *std::min_element(paths.begin(), paths.end());
            double mass = 0.0;
            std::size_t best_count = 0;
            bool idle_exists = false;
            bool best_missing_adv = false;
            if (std::isfinite(best)) {
                for (std::size_t i = 0; i < 4U; ++i) {
                    if (paths[i] == best) {
                        ++best_count;
                        if (!std::isfinite(loads[i])) {
                            best_missing_adv = true;
                        }
                    }
                }
                for (std::size_t i = 0; i < 4U; ++i) {
                    if (std::isfinite(paths[i]) &&
                        loads[i] < params.a1) {
                        idle_exists = true;
                    }
                    if (std::isfinite(paths[i]) &&
                        (best != 1.0 || paths[i] == 1.0) &&
                        loads[i] < params.a1) {
                        mass += std::exp(best - paths[i]);
                    }
                }
            }
            if (idle_exists) {
                ++brace_diag->idle_exists_count;
            }
            double removed = 0.0;
            if (std::isfinite(best)) {
                const double share =
                    1.0 / static_cast<double>(best_count);
                for (std::size_t i = 0; i < 4U; ++i) {
                    if (paths[i] != best) {
                        continue;
                    }
                    const double fraction =
                        !(mass > 0.0) || loads[i] < params.a1
                            ? 0.0
                            : (loads[i] < params.a2 ? params.chi1
                                                    : params.chi2);
                    removed += share * fraction;
                }
            }
            if (std::isfinite(best)) {
                if (!(mass > 0.0)) {
                    if (!best_missing_adv) {
                        ++brace_diag->no_port_below_a1_count;
                    }
                } else if (removed == 0.0) {
                    if (!best_missing_adv) {
                        ++brace_diag->idle_best_no_split_count;
                    }
                }
            }
            if (removed == 0.0) {
                ++brace_diag->mass_zero_count;
            }
        }
        std::array<Direction, directions.size()> candidates{};
        std::array<double, directions.size()> logits{};
        std::size_t candidate_count = 0;
        double peak = -infinity;
        for (std::size_t i = 0; i < legal_count; ++i) {
            const std::size_t direction_index =
                index(infos[i].direction);
            if (!allowed[direction_index]) {
                continue;
            }
            const double weight = weights[direction_index];
            if (!(weight > 0.0) || !std::isfinite(weight)) {
                continue;
            }
            const double utilization =
                link_utilization(view.links[direction_index]);
            const double logit =
                std::log(weight) - view.brace_kappa * utilization;
            if (!std::isfinite(logit)) {
                throw std::logic_error(
                    "brace periodic control logit became invalid");
            }
            candidates[candidate_count] = infos[i].direction;
            logits[candidate_count] = logit;
            peak = std::max(peak, logit);
            ++candidate_count;
        }
        if (candidate_count > 0U) {
            for (std::size_t i = 0; i < candidate_count; ++i) {
                logits[i] = std::exp(logits[i] - peak);
            }
            const auto chosen = choose_weighted_action(
                std::span<const Direction>{candidates.data(), candidate_count},
                std::span<const double>{logits.data(), candidate_count},
                flowlet_tie_key(view));
            if (chosen.has_value() && brace_diag != nullptr) {
                const Direction chosen_direction =
                    directions[index(*chosen) - 1U];
                if (weights[index(chosen_direction)] <=
                    view.brace_epsilon * (1.0 + 1e-9)) {
                    ++brace_diag->epsilon_only_selected_count;
                }
            }
            return chosen;
        }
        double best_hops = infinity;
        std::array<Direction, directions.size()> tied{};
        std::size_t tied_count = 0;
        for (std::size_t i = 0; i < legal_count; ++i) {
            if (!allowed[index(infos[i].direction)] ||
                (!has_frozen_slow_weights &&
                 !std::isfinite(infos[i].hops))) {
                continue;
            }
            if (tied_count == 0U || infos[i].hops < best_hops - 1e-12) {
                tied[0] = infos[i].direction;
                tied_count = 1;
                best_hops = infos[i].hops;
            } else if (infos[i].hops <= best_hops + 1e-12) {
                tied[tied_count++] = infos[i].direction;
            }
        }
        if (tied_count > 0U) {
            return choose_tied_action(
                view, std::span<const Direction>{tied.data(), tied_count}, prng);
        }
        return min_legal_action();
    }

    targets_.clear();
    targets_.clear();
    for (SatId origin : view.cache.known_origins()) {
        const auto entry = view.cache.lookup(origin, view.now);
        if (entry.has_value() && entry->serves(view.dst)) {
            targets_.push_back(SatId{origin});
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
        const auto fallback = orbital_fallback_action(legal);
        if (fallback.has_value() || !view.strict_paper_mode) {
            return fallback;
        }
        return strict_orbital_legal_fallback(
            legal, kind == RoutingKind::flowlet_ecmp);
    }

    if (kind == RoutingKind::shortest_hop) {
        reverse_hop_search(view.topology, targets_, view.sat.value, view.previous,
                           epoch_, stamp_, distance_, frontier_);

        std::array<Direction, directions.size()> tied{};
        std::size_t tied_count = 0;
        std::uint32_t best_distance = std::numeric_limits<std::uint32_t>::max();
        const Neighbors& peers = view.topology.neighbors(view.sat);
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!legal[index(action(direction))] || !peer.has_value() ||
                stamp_[peer->value] != epoch_) {
                continue;
            }
            if (tied_count == 0U || distance_[peer->value] < best_distance) {
                tied[0] = direction;
                tied_count = 1;
                best_distance = distance_[peer->value];
            } else if (distance_[peer->value] == best_distance) {
                tied[tied_count++] = direction;
            }
        }
        const auto chosen = choose_tied_action(
            view, std::span<const Direction>{tied.data(), tied_count}, prng);
        if (chosen.has_value() || !view.strict_paper_mode) {
            return chosen;
        }
        return strict_orbital_legal_fallback(legal, false);
    }

    if (kind == RoutingKind::flowlet_ecmp) {
        reverse_hop_search(view.topology, targets_, view.sat.value, view.previous,
                           epoch_, stamp_, distance_, frontier_);

        std::array<Direction, directions.size()> tied{};
        std::size_t tied_count = 0;
        std::uint32_t best_distance = std::numeric_limits<std::uint32_t>::max();
        const Neighbors& peers = view.topology.neighbors(view.sat);
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!legal[index(action(direction))] || !peer.has_value() ||
                stamp_[peer->value] != epoch_) {
                continue;
            }
            if (tied_count == 0U || distance_[peer->value] < best_distance) {
                tied[0] = direction;
                tied_count = 1;
                best_distance = distance_[peer->value];
            } else if (distance_[peer->value] == best_distance) {
                tied[tied_count++] = direction;
            }
        }
        RouteView flowlet_view = view;
        flowlet_view.flow_id =
            FlowId{static_cast<std::uint32_t>(flowlet_tie_key(view))};
        const auto chosen = choose_tied_action(
            flowlet_view,
            std::span<const Direction>{tied.data(), tied_count}, prng);
        if (chosen.has_value() || !view.strict_paper_mode) {
            return chosen;
        }
        return strict_orbital_legal_fallback(legal, true);
    }

    if (kind == RoutingKind::shortest_delay) {
        InvalidateStampsOnExit invalidate{epoch_, stamp_};
        const auto edge_cost = [&](SatId predecessor, Direction direction)
            -> std::optional<double> {
            return advertised_delay(view.cache, predecessor, direction, view.now);
        };
        reverse_delay_search(view.topology, targets_, view.sat.value, view.previous,
                             epoch_, stamp_, delay_, settled_, heap_, heap_position_,
                             edge_cost);

        std::array<Direction, directions.size()> tied{};
        std::size_t tied_count = 0;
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
            if (tied_count == 0U || total < best_delay - 1e-12) {
                tied[0] = direction;
                tied_count = 1;
                best_delay = total;
            } else if (total <= best_delay + 1e-12) {
                tied[tied_count++] = direction;
            }
        }
        if (tied_count == 0U) {
            const auto fallback = orbital_fallback_action(legal);
            if (fallback.has_value()) {
                return fallback;
            }
            if (view.strict_paper_mode) {
                return strict_orbital_legal_fallback(legal, false);
            }
        }
        return choose_tied_action(
            view, std::span<const Direction>{tied.data(), tied_count}, prng);
    }

    return std::nullopt;
}

std::array<double, 4> RouteScratch::brace_slow_weights(
    const RouteView& view) {
    validate_route_view(view, distance_.size());
    const std::optional<SatId> target = view.orbital_destination_sat;
    OrbitalPathRow* orbital_row = nullptr;
    if (target.has_value()) {
        orbital_row = ensure_orbital_row_impl(
            view, target, cells_, orbital_paths_, frontier_, epoch_, stamp_,
            settled_, heap_, heap_position_);
    }
    if (orbital_row == nullptr) {
        targets_.clear();
        for (SatId origin : view.cache.known_origins()) {
            const auto entry = view.cache.lookup(origin, view.now);
            if (entry.has_value() && entry->serves(view.dst)) {
                targets_.push_back(origin);
            }
        }
        reverse_hop_search(view.topology, targets_, view.sat.value,
                           std::nullopt, epoch_, stamp_, distance_, frontier_);
    }
    const auto hop_of = [&](SatId sat) -> double {
        if (orbital_row != nullptr) {
            const std::uint32_t hops = orbital_row->hops[sat.value];
            return hops == std::numeric_limits<std::uint32_t>::max()
                       ? infinity
                       : static_cast<double>(hops);
        }
        return stamp_[sat.value] == epoch_
                   ? static_cast<double>(distance_[sat.value])
                   : infinity;
    };
    const Neighbors& peers = view.topology.neighbors(view.sat);
    std::array<double, 4> paths{};
    std::array<double, 4> loads{};
    paths.fill(infinity);
    loads.fill(infinity);
    for (Direction direction : directions) {
        const std::size_t direction_index = index(direction);
        const auto& peer = peers[direction_index];
        if (!peer.has_value()) {
            continue;
        }
        const double peer_hops = hop_of(*peer);
        if (!std::isfinite(peer_hops)) {
            continue;
        }
        paths[direction_index] = 1.0 + peer_hops;
        if (!(peer_hops > 0.0)) {
            loads[direction_index] = 0.0;
            continue;
        }
        double minimum_load = infinity;
        const auto entry = view.cache.lookup(*peer, view.now);
        if (entry.has_value() &&
            entry->advertisement.has_period_mean_occupancy) {
            const bool any_finite_delay = has_finite_advertised_delay(
                entry->advertisement);
            const Neighbors& peer_peers =
                view.topology.neighbors(*peer);
            for (Direction next_direction : directions) {
                if (any_finite_delay &&
                    !std::isfinite(entry->advertisement
                                       .delay_s[index(next_direction)])) {
                    continue;
                }
                const auto& next = peer_peers[index(next_direction)];
                if (!next.has_value()) {
                    continue;
                }
                const double next_hops = hop_of(*next);
                if (std::isfinite(next_hops) &&
                    next_hops == peer_hops - 1.0) {
                    const double value =
                        entry->advertisement
                            .period_mean_occupancy[index(next_direction)];
                    if (std::isfinite(value) && value >= 0.0) {
                        minimum_load = std::min(minimum_load, value);
                    }
                }
            }
        }
        if (std::isfinite(minimum_load)) {
            loads[direction_index] = minimum_load;
        }
    }
    const BraceParams params{
        view.brace_a1, view.brace_a2, view.brace_chi1,
        view.brace_chi2, view.brace_epsilon};
    return brace_split(paths, loads, params, true);
}

} // namespace leo_core
