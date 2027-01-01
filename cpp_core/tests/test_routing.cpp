#include "leo_core/control_cache.hpp"
#include "leo_core/routing.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace leo_core;

namespace {
std::atomic<std::size_t> allocation_count{0};
}

void* operator new(std::size_t size) {
    allocation_count.fetch_add(1, std::memory_order_relaxed);
    if (void* memory = std::malloc(size)) {
        return memory;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    allocation_count.fetch_add(1, std::memory_order_relaxed);
    if (void* memory = std::malloc(size)) {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }

namespace {

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __FILE__ << ':' << __LINE__                            \
                      << ": check failed: " #condition << '\n';                \
            return false;                                                       \
        }                                                                       \
    } while (false)

template<class Function>
bool throws(Function&& function) {
    try {
        function();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

std::array<LinkState, 4> available_links(Bits waiting = 0, Bits buffer = 10'000,
                                         double delay = 0.01) {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{waiting, buffer, delay, true};
    }
    return links;
}

Advertisement make_advertisement(SatId origin, Time generated_at, Time expires_at,
                                 std::span<const std::uint64_t> serve_cells) {
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = expires_at;
    advertisement.queue_bits.fill(0);
    advertisement.delay_s.fill(infinity);
    advertisement.position_km = Vec3{1.0, 2.0, 3.0};
    advertisement.access_load = 0.0F;
    advertisement.serve_cells = serve_cells;
    return advertisement;
}

RouteView make_route_view(SatId sat, CellId dst, Time now, Bits packet_bits,
                          bool direct_delivery, std::optional<SatId> previous,
                          std::array<LinkState, 4> links, const Topology& topology,
                          const LocalCache& cache) {
    return RouteView{
        sat, dst, now, packet_bits, direct_delivery, previous, links, topology, cache,
        FlowId{}, 0U, TieBreak::flow_hash, 0U,
        GroundPoint{}, GroundPoint{}, GroundPoint{}, 4.0};
}

Direction direction_of(Action action) {
    if (action == Action::deliver) {
        throw std::invalid_argument("deliver has no direction");
    }
    return static_cast<Direction>(index(action) - 1U);
}

RouteView make_sky_route_view(
    SatId sat, CellId dst, Time now, Bits packet_bits, bool direct_delivery,
    std::optional<SatId> previous, std::array<LinkState, 4> links,
    const Topology& topology, const LocalCache& cache,
    std::optional<SatId> orbital_destination_sat,
    std::span<const std::array<double, 4>> orbital_link_delay_s,
    Time orbital_snapshot_at) {
    RouteView view = make_route_view(sat, dst, now, packet_bits,
                                     direct_delivery, previous, links,
                                     topology, cache);
    view.orbital_destination_sat = orbital_destination_sat;
    view.orbital_link_delay_s = orbital_link_delay_s;
    view.orbital_snapshot_at = orbital_snapshot_at;
    return view;
}

std::vector<std::array<double, 4>> unavailable_orbital_table(
    std::uint32_t satellites) {
    std::vector<std::array<double, 4>> table(satellites);
    for (auto& row : table) {
        row.fill(infinity);
    }
    return table;
}

void set_orbital_edge(std::vector<std::array<double, 4>>& table, SatId from,
                      Direction direction, double seconds) {
    table[from.value][index(direction)] = seconds;
}

std::vector<Neighbors> line_topology(std::uint32_t satellites) {
    std::vector<Neighbors> adjacency(satellites);
    for (std::uint32_t sat = 0; sat < satellites; ++sat) {
        if (sat > 0U) {
            adjacency[sat][index(Direction::west)] = SatId{sat - 1U};
        }
        if (sat + 1U < satellites) {
            adjacency[sat][index(Direction::east)] = SatId{sat + 1U};
        }
    }
    return adjacency;
}

void set_service(std::vector<std::uint64_t>& words, CellId cell) {
    words[static_cast<std::size_t>(cell.value) / 64U] |=
        std::uint64_t{1} << (cell.value % 64U);
}

std::uint64_t encoded_flowlet_id(std::uint32_t flow_id, std::uint32_t seq) {
    return (static_cast<std::uint64_t>(flow_id) << 32U) ^ seq;
}

std::vector<Neighbors> diamond_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[1][index(Direction::north)] = SatId{3};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[2][index(Direction::south)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{1};
    adjacency[3][index(Direction::north)] = SatId{2};
    return adjacency;
}

std::vector<Neighbors> branched_topology() {
    std::vector<Neighbors> adjacency(6);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[1][index(Direction::north)] = SatId{2};
    adjacency[2][index(Direction::south)] = SatId{1};
    adjacency[2][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{2};
    adjacency[3][index(Direction::north)] = SatId{4};
    adjacency[4][index(Direction::south)] = SatId{3};
    return adjacency;
}

std::vector<Neighbors> dead_branch_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[2][index(Direction::south)] = SatId{3};
    adjacency[3][index(Direction::north)] = SatId{2};
    return adjacency;
}

bool test_grid_topology_and_strict_reciprocity() {
    OrbitConfig orbit{};
    orbit.satellites = 12;
    orbit.planes = 3;
    Topology grid(orbit);
    CHECK(grid.size() == 12);
    for (std::uint32_t sat = 0; sat < grid.size(); ++sat) {
        for (Direction direction : directions) {
            const auto peer = grid.neighbors(SatId{sat})[index(direction)];
            CHECK(peer.has_value());
            CHECK(grid.neighbors(*peer)[index(opposite(direction))] == SatId{sat});
        }
    }

    auto one_way = diamond_topology();
    one_way[1][index(Direction::south)].reset();
    CHECK(throws([&] { Topology invalid(one_way); }));

    auto wrong_reverse = diamond_topology();
    wrong_reverse[1][index(Direction::south)].reset();
    wrong_reverse[1][index(Direction::east)] = SatId{0};
    CHECK(throws([&] { Topology invalid(wrong_reverse); }));

    auto self_link = diamond_topology();
    self_link[0][index(Direction::north)] = SatId{0};
    CHECK(throws([&] { Topology invalid(self_link); }));

    orbit.satellites = 11;
    CHECK(throws([&] { Topology invalid(orbit); }));
    return true;
}

bool test_cache_ownership_order_causality_and_expiry() {
    std::vector<std::uint64_t> source_words{0b101U};
    LocalCache cache(2, 64);
    Advertisement first = make_advertisement(SatId{0}, 10.0, 11.0, source_words);
    first.queue_bits.fill(7);
    CHECK(cache.receive(first, 10.1, 1));
    const auto first_entry = cache.lookup(SatId{0}, 10.1);
    CHECK(first_entry.has_value());
    CHECK(first_entry->serves(CellId{0}));
    CHECK(!first_entry->serves(CellId{1}));
    CHECK(first_entry->serves(CellId{2}));
    CHECK(first_entry->advertisement.serve_cells.data() != source_words.data());

    source_words[0] = 0;
    CHECK(cache.lookup(SatId{0}, 10.2)->serves(CellId{2}));

    Advertisement duplicate = make_advertisement(SatId{0}, 10.0, 10.5, source_words);
    duplicate.queue_bits.fill(99);
    CHECK(!cache.receive(duplicate, 10.2, 1));
    CHECK(cache.lookup(SatId{0}, 10.2)->advertisement.queue_bits[0] == 7);

    source_words[0] = 0b010U;
    Advertisement older = make_advertisement(SatId{0}, 9.0, 20.0, source_words);
    CHECK(!cache.receive(older, 10.3, 1));
    Advertisement newer = make_advertisement(SatId{0}, 10.5, 11.5, source_words);
    CHECK(cache.receive(newer, 10.6, 2));
    CHECK(cache.lookup(SatId{0}, 10.6)->advertisement.generated_at == 10.5);
    CHECK(cache.lookup(SatId{0}, 10.6)->serves(CellId{1}));

    CHECK(throws([&] { (void)cache.lookup(SatId{0}, 10.5); }));
    CHECK(throws([&] { (void)cache.lookup(SatId{0},
        std::numeric_limits<double>::quiet_NaN()); }));
    CHECK(cache.lookup(SatId{0}, 11.5).has_value());
    CHECK(!cache.lookup(SatId{0}, 11.500001).has_value());
    CHECK(!cache.lookup(SatId{0}, 12.0).has_value());
    CHECK(throws([&] { (void)cache.lookup(SatId{7}, 10.6); }));
    CHECK(throws([&] { (void)cache.lookup(SatId{0}, 10.55); }));

    LocalCache moved(std::move(cache));
    CHECK(moved.lookup(SatId{0}, 10.6)->serves(CellId{1}));
    LocalCache destination(1, 64);
    destination = std::move(moved);
    CHECK(destination.lookup(SatId{0}, 10.6).has_value());

    std::vector<std::uint64_t> second_level{0};
    LocalCache boundary(1, 64);
    Advertisement at_ten = make_advertisement(SatId{0}, 10.0, 11.0, second_level);
    CHECK(boundary.receive(at_ten, 10.0, 1));
    CHECK(boundary.lookup(SatId{0}, 10.0)->aoi(10.25) == 0.25);
    CHECK(boundary.lookup(SatId{0}, 10.0).has_value());
    CHECK(boundary.lookup(SatId{0}, 11.0).has_value());
    CHECK(!boundary.lookup(SatId{0}, 11.000001).has_value());
    CHECK(throws([&] { (void)boundary.lookup(SatId{0}, 10.0)->aoi(9.0); }));

    std::vector<std::uint64_t> late_words{0};
    Advertisement late = make_advertisement(SatId{0}, 20.0, 21.0, late_words);
    CHECK(boundary.receive(late, 20.0, 1));
    CHECK(boundary.lookup(SatId{0}, 20.5).has_value());

    LocalCache inclusive(1, 64);
    Advertisement arrives_at_expiry =
        make_advertisement(SatId{0}, 30.0, 31.0, late_words);
    CHECK(inclusive.receive(arrives_at_expiry, 31.0, 1));
    CHECK(inclusive.lookup(SatId{0}, 31.0).has_value());
    CHECK(inclusive.lookup(SatId{0}, 31.0)->aoi(31.0) == 1.0);
    CHECK(!inclusive.lookup(SatId{0}, 31.000001).has_value());

    static_assert(!std::is_copy_constructible_v<LocalCache>);
    static_assert(std::is_nothrow_move_constructible_v<LocalCache>);
    return true;
}

bool test_cache_rejects_invalid_state_and_full_masks() {
    std::vector<std::uint64_t> full{std::numeric_limits<std::uint64_t>::max()};
    LocalCache cache(1, 64);
    Advertisement valid = make_advertisement(SatId{0}, 1.0, 2.0, full);
    CHECK(cache.receive(valid, 1.0, 1));
    const auto entry = cache.lookup(SatId{0}, 1.5);
    CHECK(entry.has_value());
    for (std::uint32_t cell = 0; cell < 64; ++cell) {
        CHECK(entry->serves(CellId{cell}));
    }
    CHECK(throws([&] { (void)entry->serves(CellId{64}); }));

    auto invalid = valid;
    invalid.generated_at = invalid.expires_at;
    CHECK(throws([&] { (void)cache.receive(invalid, 1.0, 1); }));
    invalid = valid;
    invalid.generated_at = 1.1;
    CHECK(throws([&] { (void)cache.receive(invalid, 1.0, 1); }));
    invalid = valid;
    invalid.queue_bits[0] = -1;
    CHECK(throws([&] { (void)cache.receive(invalid, 1.0, 1); }));
    invalid = valid;
    invalid.delay_s[0] = -1.0;
    CHECK(throws([&] { (void)cache.receive(invalid, 1.0, 1); }));
    invalid = valid;
    invalid.serve_cells = {};
    CHECK(throws([&] { (void)cache.receive(invalid, 1.0, 1); }));
    CHECK(throws([&] { (void)cache.receive(valid, 1.0, 0); }));
    CHECK(!cache.receive(valid, 2.0, 1));

    LocalCache empty_mask(1, 0);
    std::vector<std::uint64_t> empty_words;
    Advertisement no_cells = make_advertisement(SatId{0}, 1.0, 2.0, empty_words);
    CHECK(empty_mask.receive(no_cells, 1.0, 1));
    CHECK(throws([&] { (void)empty_mask.lookup(SatId{0}, 1.1)->serves(CellId{0}); }));
    return true;
}

bool test_legal_mask_and_capacity() {
    OrbitConfig orbit{};
    orbit.satellites = 12;
    orbit.planes = 3;
    Topology topology(orbit);
    LocalCache cache(12, 8);
    const auto links = available_links();
    RouteView full = make_route_view(SatId{7}, CellId{0}, 1.0, 100, true,
                                     std::nullopt, links, topology, cache);
    const ActionMask full_mask = legal_actions(full);
    for (bool allowed : full_mask) {
        CHECK(allowed);
    }

    auto constrained_links = links;
    constrained_links[index(Direction::north)] = LinkState{100, 150, 0.01, true};
    RouteView constrained = make_route_view(
        SatId{7}, CellId{0}, 1.0, 50, false,
        SatId{topology.neighbors(SatId{7})[index(Direction::north)]->value},
        constrained_links, topology, cache);
    const ActionMask constrained_mask = legal_actions(constrained);
    CHECK(!constrained_mask[index(Action::north)]);
    CHECK(constrained_mask[index(Action::south)]);
    CHECK(constrained_mask[index(Action::east)]);
    CHECK(constrained_mask[index(Action::west)]);

    constrained_links[index(Direction::north)] = LinkState{100, 151, 0.01, true};
    constrained.links = constrained_links;
    constrained.previous = topology.neighbors(SatId{7})[index(Direction::east)];
    CHECK(legal_actions(constrained)[index(Action::north)]);
    constrained.packet_bits = 52;
    CHECK(!legal_actions(constrained)[index(Action::north)]);

    constrained_links[index(Direction::north)] = LinkState{0, 0, 0.01, true};
    constrained.links = constrained_links;
    constrained.packet_bits = 1'000'000;
    CHECK(legal_actions(constrained)[index(Action::north)]);

    constrained_links[index(Direction::north)] = LinkState{151, 150, 0.01, true};
    constrained.links = constrained_links;
    CHECK(throws([&] { (void)legal_actions(constrained); }));

    constrained_links[index(Direction::north)] = LinkState{0, 1, 0.01, false};
    constrained.links = constrained_links;
    CHECK(!legal_actions(constrained)[index(Action::north)]);

    constrained_links[index(Direction::north)] =
        LinkState{100, 150, 0.01, true, 20, DropPolicy::drop_tail};
    constrained.links = constrained_links;
    constrained.packet_bits = 40;
    CHECK(!legal_actions(constrained)[index(Action::north)]);
    constrained.attempt_isl_admission = true;
    const ActionMask attempt_mask = legal_actions(constrained);
    CHECK(attempt_mask[index(Action::north)]);
    CHECK(!attempt_mask[index(Action::east)]); // Previous hop.
    constrained.links[index(Direction::north)].available = false;
    CHECK(!legal_actions(constrained)[index(Action::north)]);
    constrained.attempt_isl_admission = false;

    constrained_links[index(Direction::north)] =
        LinkState{100, 150, 0.01, true, 20, DropPolicy::head_drop};
    constrained.links = constrained_links;
    CHECK(legal_actions(constrained)[index(Action::north)]);
    constrained.packet_bits = 130;
    CHECK(legal_actions(constrained)[index(Action::north)]);
    constrained.packet_bits = 131;
    CHECK(!legal_actions(constrained)[index(Action::north)]);

    constrained_links[index(Direction::north)] =
        LinkState{100, 150, 0.01, true, -1, DropPolicy::head_drop};
    constrained.links = constrained_links;
    CHECK(throws([&] { (void)legal_actions(constrained); }));
    return true;
}

bool test_brick_3isl_topology() {
    OrbitConfig orbit{};
    orbit.satellites = 12;
    orbit.planes = 2;
    orbit.topology_kind = TopologyKind::brick_3isl;
    Topology topology(orbit);
    CHECK(topology.size() == orbit.satellites);
    CHECK(topology.orbit().has_value());
    CHECK(topology.orbit()->topology_kind == TopologyKind::brick_3isl);

    constexpr std::uint32_t per_plane = 6;
    for (std::uint32_t sat = 0; sat < orbit.satellites; ++sat) {
        const std::uint32_t plane = sat / per_plane;
        const std::uint32_t within = sat % per_plane;
        const Neighbors& peers = topology.neighbors(SatId{sat});
        std::uint32_t degree = 0;
        for (const auto& peer : peers) {
            degree += peer.has_value() ? 1U : 0U;
        }
        CHECK(degree == 3);
        CHECK(peers[index(Direction::north)] ==
              SatId{plane * per_plane + (within + 1U) % per_plane});
        CHECK(peers[index(Direction::south)] ==
              SatId{plane * per_plane + (within + per_plane - 1U) % per_plane});
        if ((plane + within) % 2U == 0U) {
            CHECK(peers[index(Direction::east)] ==
                  SatId{((plane + 1U) % orbit.planes) * per_plane + within});
            CHECK(!peers[index(Direction::west)].has_value());
        } else {
            CHECK(!peers[index(Direction::east)].has_value());
            CHECK(peers[index(Direction::west)] ==
                  SatId{((plane + orbit.planes - 1U) % orbit.planes) * per_plane + within});
        }
    }

    orbit.satellites = 12;
    orbit.planes = 3;
    CHECK(throws([&] { (void)Topology(orbit); }));
    return true;
}

bool test_stamp_bfs_multi_source_reuse_and_disconnected() {
    Topology topology(branched_topology());
    RouteScratch scratch(6);
    const std::array<SatId, 2> targets{SatId{3}, SatId{1}};
    CHECK(!scratch.hop_distance(SatId{0}).has_value());
    scratch.hops(topology, targets);
    CHECK(scratch.hop_distance(SatId{0}) == 1);
    CHECK(scratch.hop_distance(SatId{1}) == 0);
    CHECK(scratch.hop_distance(SatId{2}) == 1);
    CHECK(scratch.hop_distance(SatId{3}) == 0);
    CHECK(scratch.hop_distance(SatId{4}) == 1);
    CHECK(!scratch.hop_distance(SatId{5}).has_value());

    const std::array<SatId, 1> second_targets{SatId{3}};
    scratch.hops(topology, second_targets);
    CHECK(scratch.hop_distance(SatId{0}) == 3);
    CHECK(scratch.hop_distance(SatId{1}) == 2);
    CHECK(scratch.hop_distance(SatId{2}) == 1);
    CHECK(!scratch.hop_distance(SatId{5}).has_value());

    scratch.hops(topology, {});
    CHECK(!scratch.hop_distance(SatId{0}).has_value());
    CHECK(!scratch.hop_distance(SatId{3}).has_value());
    const std::array<SatId, 1> invalid{SatId{6}};
    CHECK(throws([&] { scratch.hops(topology, invalid); }));
    return true;
}

RouteView diamond_view(const Topology& topology, LocalCache& cache, Time now) {
    return make_route_view(SatId{0}, CellId{0}, now, 100, false, std::nullopt,
                           available_links(), topology, cache);
}

bool test_shortest_hop_ties_empty_targets_and_delivery_priority() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> words(1);
    set_service(words, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 10.0, words);
    CHECK(cache.receive(target, 5.0, 1));

    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::fixed;
    view.direct_delivery = true;
    const ActionMask mask = legal_actions(view);
    CHECK(scratch.select(RoutingKind::shortest_hop, view, mask) == Action::deliver);
    view.direct_delivery = false;
    const ActionMask without_delivery = legal_actions(view);
    CHECK(scratch.select(RoutingKind::shortest_hop, view, without_delivery) == Action::north);

    LocalCache empty(4, 64);
    RouteView no_target = diamond_view(topology, empty, 5.0);
    CHECK(!scratch.select(RoutingKind::shortest_hop, no_target,
                          legal_actions(no_target)).has_value());
    no_target.direct_delivery = true;
    CHECK(scratch.select(RoutingKind::shortest_hop, no_target,
                         legal_actions(no_target)) == Action::deliver);

    Topology dead_branch(dead_branch_topology());
    LocalCache dead_cache(4, 64);
    CHECK(dead_cache.receive(target, 5.0, 1));
    RouteView dead_view = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(), dead_branch, dead_cache);
    dead_view.tie_break = TieBreak::fixed;
    const auto dead_entry = dead_cache.lookup(SatId{3}, 5.0);
    CHECK(dead_entry.has_value());
    CHECK(scratch.select(RoutingKind::shortest_hop, dead_view,
                         legal_actions(dead_view)) == Action::south);
    return true;
}

bool test_tie_break_policies() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> words(1);
    set_service(words, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, words);
    CHECK(cache.receive(target, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    const ActionMask mask = legal_actions(view);

    view.tie_break = TieBreak::fixed;
    CHECK(scratch.select(RoutingKind::shortest_hop, view, mask) == Action::north);

    bool saw_north = false;
    bool saw_south = false;
    view.tie_break = TieBreak::flow_hash;
    for (std::uint32_t flow = 0; flow < 32; ++flow) {
        view.flow_id = FlowId{flow};
        const auto first = scratch.select(RoutingKind::shortest_hop, view, mask);
        const auto second = scratch.select(RoutingKind::shortest_hop, view, mask);
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::south);
        saw_north = saw_north || first == Action::north;
        saw_south = saw_south || first == Action::south;
    }
    CHECK(saw_north && saw_south);

    view.tie_break = TieBreak::sida;
    view.hop_count = 0;
    view.flow_id = FlowId{0};
    CHECK(scratch.select(RoutingKind::shortest_hop, view, mask) == Action::north);
    view.flow_id = FlowId{1};
    CHECK(scratch.select(RoutingKind::shortest_hop, view, mask) == Action::south);

    view.tie_break = TieBreak::random;
    std::mt19937_64 first_prng(77);
    std::mt19937_64 second_prng(77);
    saw_north = false;
    saw_south = false;
    for (std::uint32_t draw = 0; draw < 32; ++draw) {
        const auto first = scratch.select(
            RoutingKind::shortest_hop, view, mask, &first_prng);
        const auto second = scratch.select(
            RoutingKind::shortest_hop, view, mask, &second_prng);
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::south);
        saw_north = saw_north || first == Action::north;
        saw_south = saw_south || first == Action::south;
    }
    CHECK(saw_north && saw_south);
    CHECK(throws([&] {
        (void)scratch.select(RoutingKind::shortest_hop, view, mask);
    }));

    view.tie_break = static_cast<TieBreak>(255);
    CHECK(throws([&] {
        (void)scratch.select(RoutingKind::shortest_hop, view, mask);
    }));
    return true;
}

bool test_shortest_delay_information_boundary_and_tie_breaks() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> words(1);
    std::vector<std::uint64_t> no_service_words(1, 0);
    set_service(words, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, words);
    CHECK(cache.receive(target, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::fixed;

    CHECK(!scratch.select(RoutingKind::shortest_delay, view,
                          legal_actions(view)).has_value());

    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service_words);
    north_state.delay_s[index(Direction::north)] = 0.5;
    CHECK(cache.receive(north_state, 5.0, 1));
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service_words);
    south_state.delay_s[index(Direction::south)] = 0.1;
    CHECK(cache.receive(south_state, 5.0, 1));
    CHECK(scratch.select(RoutingKind::shortest_delay, view,
                         legal_actions(view)) == Action::south);

    south_state.generated_at = 5.1;
    south_state.delay_s[index(Direction::south)] = 0.5;
    CHECK(cache.receive(south_state, 5.1, 1));
    view.now = 5.1;
    CHECK(scratch.select(RoutingKind::shortest_delay, view,
                         legal_actions(view)) == Action::north);

    Topology dead_topology(dead_branch_topology());
    LocalCache dead_cache(4, 64);
    CHECK(dead_cache.receive(target, 5.0, 1));
    Advertisement dead_path = make_advertisement(
        SatId{2}, 5.0, 20.0, no_service_words);
    dead_path.delay_s[index(Direction::south)] = 0.1;
    CHECK(dead_cache.receive(dead_path, 5.0, 1));
    RouteView dead_view = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(), dead_topology, dead_cache);
    CHECK(scratch.select(RoutingKind::shortest_delay, dead_view,
                         legal_actions(dead_view)) == Action::south);

    std::vector<Neighbors> chain(4);
    chain[0][index(Direction::north)] = SatId{1};
    chain[1][index(Direction::south)] = SatId{0};
    chain[1][index(Direction::north)] = SatId{2};
    chain[2][index(Direction::south)] = SatId{1};
    chain[2][index(Direction::north)] = SatId{3};
    chain[3][index(Direction::south)] = SatId{2};
    Topology chain_topology(chain);
    LocalCache overflow_cache(4, 64);
    CHECK(overflow_cache.receive(target, 5.0, 1));
    Advertisement middle_one = make_advertisement(
        SatId{1}, 5.0, 20.0, no_service_words);
    middle_one.delay_s[index(Direction::north)] = std::numeric_limits<double>::max();
    Advertisement middle_two = make_advertisement(
        SatId{2}, 5.0, 20.0, no_service_words);
    middle_two.delay_s[index(Direction::north)] = std::numeric_limits<double>::max();
    CHECK(overflow_cache.receive(middle_one, 5.0, 1));
    CHECK(overflow_cache.receive(middle_two, 5.0, 1));
    RouteView overflow = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(), chain_topology, overflow_cache);
    CHECK(throws([&] {
        (void)scratch.select(RoutingKind::shortest_delay, overflow,
                             legal_actions(overflow));
    }));
    return true;
}

bool test_flowlet_ecmp_equal_hop_flowlet_split() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    CHECK(cache.receive(target, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::flow_hash;
    const ActionMask mask = legal_actions(view);

    bool saw_north = false;
    bool saw_south = false;
    for (std::uint32_t flowlet = 1; flowlet <= 64; ++flowlet) {
        view.flowlet_id = flowlet;
        const auto first = scratch.select(RoutingKind::flowlet_ecmp, view, mask);
        const auto second = scratch.select(RoutingKind::flowlet_ecmp, view, mask);
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::south);
        saw_north = saw_north || first == Action::north;
        saw_south = saw_south || first == Action::south;
    }
    CHECK(saw_north && saw_south);
    return true;
}

bool test_flowlet_ecmp_distinguishes_flows_at_same_seq() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    CHECK(cache.receive(target, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::flow_hash;
    const ActionMask mask = legal_actions(view);

    bool saw_north = false;
    bool saw_south = false;
    constexpr std::uint32_t seq = 19;
    for (std::uint32_t flow_id = 1; flow_id <= 64; ++flow_id) {
        view.flow_id = FlowId{flow_id};
        view.flowlet_id = encoded_flowlet_id(flow_id, seq);
        const auto first = scratch.select(RoutingKind::flowlet_ecmp, view, mask);
        const auto second = scratch.select(RoutingKind::flowlet_ecmp, view, mask);
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::south);
        saw_north = saw_north || first == Action::north;
        saw_south = saw_south || first == Action::south;
    }
    CHECK(saw_north && saw_south);
    return true;
}

bool test_flowlet_ecmp_distinguishes_seqs_within_flow() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    CHECK(cache.receive(target, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::flow_hash;
    view.flow_id = FlowId{23};
    const ActionMask mask = legal_actions(view);

    bool saw_north = false;
    bool saw_south = false;
    for (std::uint32_t seq = 1; seq <= 64; ++seq) {
        view.flowlet_id = encoded_flowlet_id(view.flow_id.value, seq);
        const auto first = scratch.select(RoutingKind::flowlet_ecmp, view, mask);
        const auto second = scratch.select(RoutingKind::flowlet_ecmp, view, mask);
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::south);
        saw_north = saw_north || first == Action::north;
        saw_south = saw_south || first == Action::south;
    }
    CHECK(saw_north && saw_south);
    return true;
}

bool test_previous_hop_and_learned_mask_boundary() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> words(1);
    set_service(words, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, words);
    CHECK(cache.receive(target, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.previous = SatId{1};
    const ActionMask mask = legal_actions(view);
    CHECK(!mask[index(Action::north)]);
    CHECK(mask[index(Action::south)]);
    CHECK(scratch.select(RoutingKind::shortest_hop, view, mask) == Action::south);
    CHECK(throws([&] { (void)scratch.select(RoutingKind::learned, view,
                                              legal_actions(view)); }));
    return true;
}

bool test_hot_search_and_decision_do_not_allocate() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> words(1);
    std::vector<std::uint64_t> no_service_words(1, 0);
    set_service(words, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, words);
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service_words);
    north_state.delay_s[index(Direction::north)] = 0.5;
    north_state.queue_bits[index(Direction::north)] = 50;
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service_words);
    south_state.delay_s[index(Direction::south)] = 0.1;
    south_state.queue_bits[index(Direction::south)] = 10;
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::fixed;
    const ActionMask mask = legal_actions(view);
    const std::array<SatId, 1> targets{SatId{3}};
    scratch.hops(topology, targets);

    const std::size_t before = allocation_count.load(std::memory_order_relaxed);
    scratch.hops(topology, targets);
    CHECK(scratch.hop_distance(SatId{0}) == 2);
    CHECK(legal_actions(view)[index(Action::south)]);
    CHECK(scratch.select(RoutingKind::shortest_hop, view, mask) == Action::north);
    CHECK(scratch.select(RoutingKind::shortest_delay, view, mask) == Action::south);
    CHECK(!scratch.hop_distance(SatId{0}).has_value());
    const std::size_t after = allocation_count.load(std::memory_order_relaxed);
    CHECK(after == before);
    return true;
}


bool test_local_repair_and_dead_end_feedback() {
    auto graph = diamond_topology();
    graph.resize(5);
    graph[1][index(Direction::east)] = SatId{4};
    graph[4][index(Direction::west)] = SatId{1};
    Topology topology(graph);
    auto orbital = unavailable_orbital_table(5);
    for (std::uint32_t u = 0; u < graph.size(); ++u) {
        for (Direction d : {Direction::north, Direction::south, Direction::east, Direction::west}) {
            if (graph[u][index(d)]) {
                const bool via_two = u == 2 || graph[u][index(d)] == SatId{2};
                set_orbital_edge(orbital, SatId{u}, d, via_two ? 0.15 : 0.1);
            }
        }
    }
    LocalCache cache(5, 64);
    RouteScratch scratch(5, 64);
    auto root = make_sky_route_view(SatId{0}, CellId{0}, 1.0, 100, false,
        std::nullopt, available_links(), topology, cache, SatId{3}, orbital, 1.0);
    auto choose = [&](RoutingKind kind, const RouteView& view) {
        return scratch.select(kind, view, legal_actions(view));
    };
    CHECK(choose(RoutingKind::shortest_delay, root) == Action::north);
    CHECK(choose(RoutingKind::ti_lfa_srdt, root) == Action::north);
    root.links[0].available = false;
    CHECK(choose(RoutingKind::ti_lfa_srdt, root) == Action::south);
    root.links[0].available = true;
    return true;
}

bool test_critical_routes_fallback_to_orbital_anchor() {
    Topology topology(diamond_topology());
    auto orbital = unavailable_orbital_table(4);
    // Orbital anchor sat3 with a cheap north path.
    set_orbital_edge(orbital, SatId{0}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{1}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{1}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{3}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{0}, Direction::south, 1.0);
    set_orbital_edge(orbital, SatId{2}, Direction::north, 1.0);
    set_orbital_edge(orbital, SatId{2}, Direction::south, 1.0);
    set_orbital_edge(orbital, SatId{3}, Direction::north, 1.0);

    {
        LocalCache cache(4, 64); // Empty: normal target discovery fails.
        RouteScratch scratch(4, 64);
        RouteView view = make_sky_route_view(
            SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt,
            available_links(), topology, cache, SatId{3}, orbital, 1.0);
        view.tie_break = TieBreak::fixed;
        CHECK(scratch.select(RoutingKind::shortest_delay, view,
                             legal_actions(view)) == Action::north);
        view.orbital_destination_sat.reset();
        CHECK(!scratch.select(RoutingKind::shortest_delay, view,
                              legal_actions(view)).has_value());
    }

    // Target preference: when a fresh serving advertisement exists, the
    // normal baseline route must use it instead of substituting the orbital
    // anchor's cheaper path.
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    set_service(service, CellId{0});
    Advertisement fresh_target =
        make_advertisement(SatId{1}, 5.0, 6.0, service);
    CHECK(cache.receive(fresh_target, 5.0, 1));
    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 5.5, 100, false, std::nullopt, available_links(),
        topology, cache, SatId{3}, orbital, 1.0);
    view.tie_break = TieBreak::fixed;
    CHECK(scratch.select(RoutingKind::shortest_delay, view,
                         legal_actions(view)) == Action::north);
    return true;
}

bool test_critical_route_respects_fresh_outage_until_ttl() {
    Topology topology(diamond_topology());
    auto orbital = unavailable_orbital_table(4);
    // Equal pure-orbital paths to sat3 so both first hops are progress
    // candidates; the fixed hash selects one deterministically.
    set_orbital_edge(orbital, SatId{0}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{1}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{1}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{3}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{0}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{3}, Direction::north, 0.1);

    // Baseline orbital tie choice with no fresh records.
    LocalCache empty_cache(4, 64);
    RouteScratch baseline_scratch(4, 64);
    RouteView baseline_view = make_sky_route_view(
        SatId{0}, CellId{0}, 5.5, 100, false, std::nullopt, available_links(),
        topology, empty_cache, SatId{3}, orbital, 1.0);
    baseline_view.tie_break = TieBreak::fixed;
    const auto baseline = baseline_scratch.select(
        RoutingKind::shortest_delay, baseline_view,
        legal_actions(baseline_view));
    CHECK(baseline.has_value());
    CHECK(*baseline == Action::north || *baseline == Action::south);
    const Direction blocked = direction_of(*baseline);
    const Direction allowed = opposite(blocked);

    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 6.0, service);
    const SatId blocked_peer{
        static_cast<std::uint32_t>(blocked == Direction::north ? 1U : 2U)};
    const SatId allowed_peer{
        static_cast<std::uint32_t>(allowed == Direction::north ? 1U : 2U)};
    Advertisement blocked_state =
        make_advertisement(blocked_peer, 5.0, 6.0, no_service);
    blocked_state.delay_s[index(blocked)] = infinity;
    Advertisement allowed_state =
        make_advertisement(allowed_peer, 5.0, 6.0, no_service);
    allowed_state.delay_s[index(allowed)] = 0.1;
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(blocked_state, 5.0, 1));
    CHECK(cache.receive(allowed_state, 5.0, 1));

    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 5.5, 100, false, std::nullopt, available_links(),
        topology, cache, SatId{3}, orbital, 1.0);
    view.tie_break = TieBreak::fixed;
    // The fresh outage on the baseline direction must not be overridden by
    // the deterministic orbital prior.
    CHECK(scratch.select(RoutingKind::shortest_delay, view,
                         legal_actions(view)) == action(allowed));

    // TTL expiry removes the fresh records and restores the orbital tie.
    view.now = 6.5;
    CHECK(scratch.select(RoutingKind::shortest_delay, view,
                         legal_actions(view)) == *baseline);
    return true;
}

bool test_tabu_mask_degrades_without_deadlock() {
    const Topology topology(line_topology(4));
    LocalCache cache(4, 64);
    const auto links = available_links(0, 10'000, 0.01);
    RouteView view = make_route_view(SatId{2}, CellId{0}, 1.0, 1000, false,
                                     SatId{1}, links, topology, cache);
    const std::array<SatId, 3> recent{SatId{0}, SatId{1}, SatId{3}};
    view.recent_sats = recent;
    view.tabu_history_len = 3;
    ActionMask mask = legal_actions(view);
    CHECK(mask[index(Action::east)]);
    CHECK(!mask[index(Action::west)]);

    RouteView blocked = view;
    blocked.links[index(Direction::east)].available = false;
    // The only usable port is the immediate reverse hop. Tabu must not turn a
    // cut vertex into a silent hold.
    CHECK(legal_actions(blocked)[index(Action::west)]);
    return true;
}

bool test_ddv_selects_minimum_potential_and_survives_cache_miss() {
    std::vector<Neighbors> adjacency = line_topology(3);
    const Topology topology(adjacency);
    LocalCache cache(3, 4, true);
    std::array<std::uint64_t, 1> served{1};
    Advertisement west = make_advertisement(SatId{0}, 0.0, 10.0, served);
    Advertisement east = make_advertisement(SatId{2}, 0.0, 10.0, served);
    std::array<float, 4> west_potential{0.001F, 0.0F, 0.0F, 0.0F};
    std::array<float, 4> east_potential{0.040F, 0.0F, 0.0F, 0.0F};
    west.cell_potential = west_potential;
    east.cell_potential = east_potential;
    CHECK(cache.receive(west, 0.5, 1));
    CHECK(cache.receive(east, 0.5, 1));

    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 10'000, 0.01, true, 0, DropPolicy::drop_tail,
                         1e6, 0.002};
    }
    RouteView view = make_route_view(SatId{1}, CellId{0}, 1.0, 1000, false,
                                     std::nullopt, links, topology, cache);
    RouteScratch scratch(3, 4);
    CHECK(scratch.select(RoutingKind::ddv, view, legal_actions(view)) ==
          Action::west);

    // After expiry both suffixes are causal cache misses worth the same finite
    // penalty, so the default flow_hash tie policy selects among east and west.
    view.now = 11.0;
    CHECK(scratch.select(RoutingKind::ddv, view, legal_actions(view)) ==
          Action::west);

    // Zero-rate links must be skipped rather than scored with zero queue wait.
    view.now = 1.0;
    view.links[index(Direction::west)].effective_rate_bps = 0.0;
    CHECK(scratch.select(RoutingKind::ddv, view, legal_actions(view)) ==
          Action::east);
    return true;
}

bool test_tabu_skips_trailing_self_entry() {
    // 4-cycle: 0 - 1 - 2 - 3 - 0, plus extra spur 2 -> 4 so east/west/north exist.
    std::vector<Neighbors> adj(5);
    adj[0][index(Direction::east)] = SatId{1};
    adj[1][index(Direction::west)] = SatId{0};
    adj[1][index(Direction::east)] = SatId{2};
    adj[2][index(Direction::west)] = SatId{1};
    adj[2][index(Direction::north)] = SatId{3};
    adj[3][index(Direction::south)] = SatId{2};
    adj[2][index(Direction::east)] = SatId{4};
    adj[4][index(Direction::west)] = SatId{2};
    const Topology topology(adj);
    LocalCache cache(5, 8);
    const auto links = available_links(0, 10'000, 0.01);
    RouteView view = make_route_view(SatId{2}, CellId{0}, 1.0, 1000, false,
                                     SatId{1}, links, topology, cache);
    // Packet visited 3 -> 0 -> 1 -> 2 (self is at the tail). With tabu_history_len=3,
    // SatId{3} must still be excluded (not evicted by self SatId{2}).
    const std::array<SatId, 4> recent{SatId{3}, SatId{0}, SatId{1}, SatId{2}};
    view.recent_sats = recent;
    view.tabu_history_len = 3;
    const ActionMask mask = legal_actions(view);
    CHECK(!mask[index(Action::north)]); // SatId{3} masked!
    CHECK(!mask[index(Action::west)]);  // SatId{1} masked!
    CHECK(mask[index(Action::east)]);   // SatId{4} open!
    return true;
}

bool test_brace_control_uses_cached_period_occupancy_and_visited_fallback() {
    std::vector<Neighbors> adjacency(5);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{1};
    adjacency[2][index(Direction::east)] = SatId{4};
    adjacency[4][index(Direction::west)] = SatId{2};
    adjacency[4][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{4};
    const Topology topology(adjacency);
    std::vector<std::array<double, 4>> table(5);
    for (auto& row : table) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 5; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)].has_value()) {
                table[sat][index(direction)] = 0.01;
            }
        }
    }
    LocalCache cache(5, 64);
    std::array<std::uint64_t, 1> words{};
    Advertisement north = make_advertisement(SatId{1}, 5.0, 10.0, words);
    Advertisement south = make_advertisement(SatId{2}, 5.0, 10.0, words);
    north.has_period_mean_occupancy = true;
    north.period_mean_occupancy.fill(0.0F);
    north.period_mean_occupancy[index(Direction::east)] = 0.5F;
    south.has_period_mean_occupancy = true;
    south.period_mean_occupancy.fill(0.0F);
    CHECK(cache.receive(north, 5.0, 1));
    CHECK(cache.receive(south, 5.0, 1));

    RouteView view = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(), topology, cache);
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 5.0;
    view.brace_kappa = 0.0;
    view.brace_a1 = 0.0005;
    view.brace_a2 = 0.01;
    view.brace_chi1 = 0.2;
    view.brace_chi2 = 1.0;
    view.brace_epsilon = 1e-8;
    view.brace_max_detour_hops = 2;
    RouteScratch scratch(5, 64);
    const ActionMask legal = legal_actions(view);

    const std::uint64_t reads_before = cache.valid_reads();
    for (std::uint32_t flow = 0; flow < 32; ++flow) {
        view.flow_id = FlowId{flow};
        const auto selected =
            scratch.select(RoutingKind::brace_control, view, legal);
        CHECK(selected.has_value());
        CHECK(*selected == Action::south);
    }
    CHECK(cache.valid_reads() > reads_before);

    // Expired advertisements are a cache miss: no global/live snapshot is
    // consulted and the control-cache-dependent choice reverts to the
    // shortest remaining-hop exit.
    RouteView stale = view;
    stale.now = 11.0;
    stale.flow_id = FlowId{0};
    CHECK(scratch.select(RoutingKind::brace_control, stale, legal) == Action::north);

    // Visited exhaustion must fall back to the unmasked legal minimum-hop exit
    // rather than returning nullopt and holding the packet forever.
    const std::array<SatId, 2> all_visited{SatId{1}, SatId{2}};
    view.visited_sats = all_visited;
    const auto exhausted = scratch.select(RoutingKind::brace_control, view, legal);
    CHECK(exhausted.has_value());
    CHECK(*exhausted == Action::north);
    const std::array<SatId, 1> best_visited{SatId{1}};
    view.visited_sats = best_visited;
    const auto detour = scratch.select(RoutingKind::brace_control, view, legal);
    CHECK(detour.has_value());
    CHECK(*detour == Action::south);
    return true;
}

bool test_elb_transition_control_reads_cached_neighbor_state() {
    std::vector<Neighbors> adjacency(5);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{1};
    adjacency[2][index(Direction::east)] = SatId{4};
    adjacency[4][index(Direction::west)] = SatId{2};
    adjacency[4][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{4};
    const Topology topology(adjacency);
    std::vector<std::array<double, 4>> table(5);
    for (auto& row : table) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 5; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)].has_value()) {
                table[sat][index(direction)] = 0.01;
            }
        }
    }
    LocalCache cache(5, 64);
    std::array<std::uint64_t, 1> words{};
    Advertisement north = make_advertisement(SatId{1}, 5.0, 10.0, words);
    Advertisement south = make_advertisement(SatId{2}, 5.0, 10.0, words);
    for (Advertisement* advertisement : {&north, &south}) {
        advertisement->buffer_bits.fill(10'000);
        advertisement->queue_bits.fill(0);
    }
    north.queue_bits[index(Direction::east)] = 9'000;
    CHECK(cache.receive(north, 5.0, 1));
    CHECK(cache.receive(south, 5.0, 1));

    RouteView view = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(), topology, cache);
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 5.0;
    view.elb_warning = 0.5;
    view.elb_busy = 0.8;
    view.elb_reduction = 1.0;
    RouteScratch scratch(5, 64);
    const ActionMask legal = legal_actions(view);

    const std::uint64_t reads_before = cache.valid_reads();
    CHECK(scratch.select(RoutingKind::elb_transition_control, view, legal) ==
          Action::south);
    CHECK(cache.valid_reads() > reads_before);

    LocalCache empty(5, 64);
    RouteView no_control = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(), topology, empty);
    no_control.orbital_destination_sat = SatId{3};
    no_control.orbital_link_delay_s = table;
    no_control.orbital_snapshot_at = 5.0;
    no_control.elb_warning = 0.5;
    no_control.elb_busy = 0.8;
    no_control.elb_reduction = 1.0;
    CHECK(scratch.select(RoutingKind::elb_transition_control, no_control,
                         legal_actions(no_control)) == Action::north);
    RouteView expired = view;
    expired.now = 11.0;
    CHECK(scratch.select(RoutingKind::elb_transition_control, expired, legal) ==
          Action::north);
    north.generated_at = 5.1;
    north.expires_at = 10.0;
    north.queue_bits[index(Direction::east)] = 6'000;
    CHECK(cache.receive(north, 5.1, 1));
    view.now = 5.1;
    CHECK(scratch.select(RoutingKind::elb_transition_control, view, legal) ==
          Action::north);
    return true;
}

bool test_shortest_delay_uses_tie_policy() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> words(1);
    std::vector<std::uint64_t> no_service_words(1, 0);
    set_service(words, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, words);
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service_words);
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service_words);
    north_state.delay_s[index(Direction::north)] = 0.5;
    south_state.delay_s[index(Direction::south)] = 0.5;
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    const ActionMask mask = legal_actions(view);

    view.tie_break = TieBreak::fixed;
    CHECK(scratch.select(RoutingKind::shortest_delay, view, mask) == Action::north);

    view.tie_break = TieBreak::sida;
    view.flow_id = FlowId{1};
    view.hop_count = 0;
    CHECK(scratch.select(RoutingKind::shortest_delay, view, mask) == Action::south);
    return true;
}

bool test_flowlet_ecmp_orbital_fallback_uses_flowlet_hash() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);  // Empty cache: forces orbital_fallback_action.
    RouteScratch scratch(4);
    RouteView view = diamond_view(topology, cache, 5.0);
    view.orbital_destination_sat = SatId{3};
    std::vector<std::array<double, 4>> table(4);
    for (auto& row : table) {
        row.fill(infinity);
    }
    table[0][index(Direction::north)] = 0.01;
    table[0][index(Direction::south)] = 0.01;
    table[1][index(Direction::north)] = 0.01;
    table[1][index(Direction::south)] = 0.01;
    table[2][index(Direction::north)] = 0.01;
    table[2][index(Direction::south)] = 0.01;
    table[3][index(Direction::north)] = 0.01;
    table[3][index(Direction::south)] = 0.01;
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 5.0;
    view.flow_id = FlowId{23};
    view.hop_count = 0;
    view.tie_break = TieBreak::sida;
    const ActionMask mask = legal_actions(view);

    std::size_t north_count = 0;
    std::size_t south_count = 0;
    for (std::uint64_t seq = 0; seq < 64; ++seq) {
        view.flowlet_id = (static_cast<std::uint64_t>(23) << 32U) ^ seq;
        const auto selected = scratch.select(RoutingKind::flowlet_ecmp, view, mask);
        CHECK(selected.has_value());
        if (*selected == Action::north) {
            ++north_count;
        } else if (*selected == Action::south) {
            ++south_count;
        }
    }
    CHECK(north_count > 10 && south_count > 10 && north_count + south_count == 64);
    return true;
}

} // namespace

int main() {
    const std::array tests{
        test_grid_topology_and_strict_reciprocity,
        test_cache_ownership_order_causality_and_expiry,
        test_cache_rejects_invalid_state_and_full_masks,
        test_legal_mask_and_capacity,
        test_brick_3isl_topology,
        test_stamp_bfs_multi_source_reuse_and_disconnected,
        test_shortest_hop_ties_empty_targets_and_delivery_priority,
        test_tie_break_policies,
        test_shortest_delay_uses_tie_policy,
        test_shortest_delay_information_boundary_and_tie_breaks,
        test_flowlet_ecmp_equal_hop_flowlet_split,
        test_flowlet_ecmp_distinguishes_flows_at_same_seq,
        test_flowlet_ecmp_distinguishes_seqs_within_flow,
        test_flowlet_ecmp_orbital_fallback_uses_flowlet_hash,
        test_previous_hop_and_learned_mask_boundary,
        test_hot_search_and_decision_do_not_allocate,
        test_local_repair_and_dead_end_feedback,
        test_critical_routes_fallback_to_orbital_anchor,
        test_critical_route_respects_fresh_outage_until_ttl,
        test_tabu_mask_degrades_without_deadlock,
        test_ddv_selects_minimum_potential_and_survives_cache_miss,
        test_tabu_skips_trailing_self_entry,
        test_brace_control_uses_cached_period_occupancy_and_visited_fallback,
        test_elb_transition_control_reads_cached_neighbor_state,
    };
    for (const auto& test : tests) {
        if (!test()) {
            return 1;
        }
    }
    std::cout << "routing tests passed: " << tests.size() << '\n';
    return 0;
}
