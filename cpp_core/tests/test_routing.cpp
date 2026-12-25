#include "leo_core/control_cache.hpp"
#include "leo_core/ddd.hpp"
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
        GroundPoint{}, GroundPoint{}, GroundPoint{}, std::nullopt,
        false, 100.0, 4.0};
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

Vec3 ecef_from_ground(GroundPoint point) {
    constexpr double pi = 3.141592653589793238462643383279502884;
    const double lat = point.lat_deg * pi / 180.0;
    const double lon = point.lon_deg * pi / 180.0;
    return Vec3{
        earth_radius_km * std::cos(lat) * std::cos(lon),
        earth_radius_km * std::cos(lat) * std::sin(lon),
        earth_radius_km * std::sin(lat)};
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

std::vector<Neighbors> west_east_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::west)] = SatId{1};
    adjacency[0][index(Direction::east)] = SatId{2};
    adjacency[1][index(Direction::east)] = SatId{0};
    adjacency[1][index(Direction::west)] = SatId{3};
    adjacency[2][index(Direction::west)] = SatId{0};
    adjacency[2][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::east)] = SatId{1};
    adjacency[3][index(Direction::west)] = SatId{2};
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
    std::vector<std::array<LinkState, 4>> forbidden_links(4, available_links());
    std::vector<std::uint8_t> no_serving(4, 0);
    OracleView not_allowed{forbidden_links, no_serving};
    CHECK(throws([&] {
        (void)scratch.select(RoutingKind::shortest_hop, view, without_delivery,
                             &not_allowed);
    }));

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
            RoutingKind::shortest_hop, view, mask, nullptr, &first_prng);
        const auto second = scratch.select(
            RoutingKind::shortest_hop, view, mask, nullptr, &second_prng);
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

bool test_delay_oracle_backpressure_use_tie_policy() {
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
    north_state.queue_bits[index(Direction::north)] = 100;
    south_state.queue_bits[index(Direction::south)] = 100;
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    const ActionMask mask = legal_actions(view);

    view.tie_break = TieBreak::fixed;
    CHECK(scratch.select(RoutingKind::shortest_delay, view, mask) == Action::north);
    CHECK(scratch.select(RoutingKind::backpressure, view, mask) == Action::north);

    view.tie_break = TieBreak::sida;
    view.flow_id = FlowId{1};
    view.hop_count = 0;
    CHECK(scratch.select(RoutingKind::shortest_delay, view, mask) == Action::south);
    CHECK(scratch.select(RoutingKind::backpressure, view, mask) == Action::south);

    std::vector<std::array<LinkState, 4>> links(4, available_links());
    links[0][index(Direction::north)].delay_s = 0.01;
    links[0][index(Direction::south)].delay_s = 0.01;
    links[1][index(Direction::north)].delay_s = 0.5;
    links[2][index(Direction::south)].delay_s = 0.5;
    std::vector<std::uint8_t> serving{0, 0, 0, 1};
    OracleView oracle{links, serving};
    view.tie_break = TieBreak::fixed;
    CHECK(scratch.select(RoutingKind::oracle, view, mask, &oracle) == Action::north);
    view.tie_break = TieBreak::sida;
    view.flow_id = FlowId{1};
    CHECK(scratch.select(RoutingKind::oracle, view, mask, &oracle) == Action::south);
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

bool test_backpressure_differential_and_ties() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> words(1);
    std::vector<std::uint64_t> no_service_words(1, 0);
    set_service(words, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, words);
    CHECK(cache.receive(target, 5.0, 1));
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service_words);
    north_state.queue_bits[index(Direction::north)] = 100;
    CHECK(cache.receive(north_state, 5.0, 1));
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service_words);
    south_state.queue_bits[index(Direction::south)] = 10;
    CHECK(cache.receive(south_state, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::fixed;
    view.links = available_links(20);
    CHECK(scratch.select(RoutingKind::backpressure, view,
                         legal_actions(view)) == Action::south);

    south_state.generated_at = 5.1;
    south_state.queue_bits[index(Direction::south)] = 100;
    CHECK(cache.receive(south_state, 5.1, 1));
    view.now = 5.1;
    view.links[index(Direction::north)].waiting_bits = 1;
    view.links[index(Direction::south)].waiting_bits = 50;
    view.links[index(Direction::south)].waiting_control_bits = 25;
    // Both peers advertise the same total workload. The local total is the
    // same in both differentials, so the configured tie policy decides.
    CHECK(scratch.select(RoutingKind::backpressure, view,
                         legal_actions(view)) == Action::north);
    return true;
}

bool test_explicit_oracle_current_global_input() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    RouteView view = diamond_view(topology, cache, 5.0);

    std::vector<std::array<LinkState, 4>> links(4, available_links());
    links[0][index(Direction::north)].delay_s = 0.01;
    links[0][index(Direction::south)].delay_s = 0.01;
    links[1][index(Direction::north)].delay_s = 0.5;
    links[2][index(Direction::south)].delay_s = 0.1;
    std::vector<std::uint8_t> serving{0, 0, 0, 1};
    OracleView oracle{links, serving};
    const ActionMask mask = legal_actions(view);
    const std::array<SatId, 1> hop_targets{SatId{3}};
    scratch.hops(topology, hop_targets);
    CHECK(scratch.hop_distance(SatId{0}) == 2);
    CHECK(scratch.select(RoutingKind::oracle, view, mask, &oracle) == Action::south);
    CHECK(!scratch.hop_distance(SatId{0}).has_value());
    CHECK(throws([&] { (void)scratch.select(RoutingKind::oracle, view, mask); }));

    links[2][index(Direction::south)].available = false;
    links[2][index(Direction::south)].delay_s = infinity;
    links[1][index(Direction::north)].delay_s = 0.5;
    CHECK(scratch.select(RoutingKind::oracle, view, mask, &oracle) == Action::north);

    links[1][index(Direction::north)].delay_s = 0.5;
    links[1][index(Direction::north)].waiting_bits = 10'050;
    links[1][index(Direction::north)].buffer_bits = 10'050;
    links[1][index(Direction::north)].available = true;
    view.packet_bits = 100;
    CHECK(!scratch.select(RoutingKind::oracle, view, legal_actions(view), &oracle).has_value());
    links[1][index(Direction::north)].waiting_bits = 10'051;
    CHECK(throws([&] {
        (void)scratch.select(RoutingKind::oracle, view, legal_actions(view), &oracle);
    }));
    return true;
}

bool test_dbpr_prior_scores_distance_and_rect_box() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service);
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    north_state.queue_bits[index(Direction::north)] = 1000;
    north_state.position_km = ecef_from_ground(GroundPoint{5.0, 5.0});
    south_state.queue_bits[index(Direction::south)] = 0;
    south_state.position_km = ecef_from_ground(GroundPoint{5.0, 5.0});
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));

    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::fixed;
    view.source = GroundPoint{-5.0, -5.0};
    view.destination = GroundPoint{10.0, 10.0};
    view.subpoint = GroundPoint{0.0, 0.0};
    ActionMask mask = legal_actions(view);
    RoutePrior prior = scratch.dbpr_prior(view, mask);
    CHECK(!prior.support[index(Action::deliver)]);
    CHECK(prior.support[index(Action::north)]);
    CHECK(prior.support[index(Action::south)]);
    CHECK(!prior.support[index(Action::east)]);
    CHECK(!prior.support[index(Action::west)]);
    CHECK(prior.scores[index(Action::north)] >= -1.0F);
    CHECK(prior.scores[index(Action::south)] <= 1.0F);
    CHECK(prior.scores[index(Action::south)] > prior.scores[index(Action::north)]);
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::south);

    north_state.generated_at = 5.1;
    north_state.queue_bits[index(Direction::north)] = 0;
    north_state.position_km = ecef_from_ground(GroundPoint{9.0, 9.0});
    south_state.generated_at = 5.1;
    south_state.queue_bits[index(Direction::south)] = 0;
    south_state.position_km = ecef_from_ground(GroundPoint{-25.0, -25.0});
    CHECK(cache.receive(north_state, 5.1, 1));
    CHECK(cache.receive(south_state, 5.1, 1));
    view.now = 5.1;
    mask = legal_actions(view);
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::north);

    north_state.generated_at = 5.2;
    north_state.position_km = ecef_from_ground(GroundPoint{5.0, 5.0});
    south_state.generated_at = 5.2;
    south_state.queue_bits[index(Direction::south)] = 1000;
    south_state.position_km = ecef_from_ground(GroundPoint{-25.0, -25.0});
    CHECK(cache.receive(north_state, 5.2, 1));
    CHECK(cache.receive(south_state, 5.2, 1));
    view.now = 5.2;
    view.dbpr_rect_box = true;
    mask = legal_actions(view);
    prior = scratch.dbpr_prior(view, mask);
    CHECK(prior.support[index(Action::north)]);
    CHECK(!prior.support[index(Action::south)]);
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::north);

    view.direct_delivery = true;
    mask = legal_actions(view);
    prior = scratch.dbpr_prior(view, mask);
    CHECK(prior.support[index(Action::deliver)]);
    CHECK(prior.scores[index(Action::deliver)] == 1.0F);
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::deliver);

    view.dbpr_progress_bits_per_km = 0.0;
    CHECK(throws([&] { (void)scratch.dbpr_prior(view, mask); }));
    view.dbpr_progress_bits_per_km = 100.0;
    view.tie_break = static_cast<TieBreak>(255);
    CHECK(throws([&] { (void)scratch.select(RoutingKind::dbpr, view, mask); }));
    return true;
}

bool test_dbpr_west_congestion_equal_distance_fairness() {
    Topology topology(west_east_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{0});

    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    Advertisement west_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service);
    Advertisement east_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    west_state.position_km = ecef_from_ground(GroundPoint{5.0, 5.0});
    east_state.position_km = west_state.position_km;
    west_state.buffer_bits.fill(10'000);
    east_state.buffer_bits.fill(10'000);
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(west_state, 5.0, 1));
    CHECK(cache.receive(east_state, 5.0, 1));

    RouteView view = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(0, 10'000), topology, cache);
    view.source = GroundPoint{-5.0, -5.0};
    view.destination = GroundPoint{10.0, 10.0};
    view.subpoint = GroundPoint{0.0, 0.0};
    view.tie_break = TieBreak::fixed;

    // A real west edge is scored through Action::west (slot 4), and a
    // congested local egress must lose to an otherwise identical east edge.
    view.links[index(Direction::west)].waiting_bits = 900;
    view.links[index(Direction::west)].waiting_control_bits = 100;
    ActionMask mask = legal_actions(view);
    RoutePrior prior = scratch.dbpr_prior(view, mask);
    CHECK(prior.support[index(Action::west)]);
    CHECK(prior.support[index(Action::east)]);
    CHECK(prior.scores[index(Action::east)] > prior.scores[index(Action::west)]);
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::east);

    // The received peer backlog is also a cost, not a reward.
    view.links = available_links(0, 10'000);
    west_state.generated_at = 5.1;
    west_state.queue_bits.fill(0);
    west_state.queue_bits[index(Direction::west)] = 1000;
    east_state.generated_at = 5.1;
    east_state.queue_bits.fill(0);
    CHECK(cache.receive(west_state, 5.1, 1));
    CHECK(cache.receive(east_state, 5.1, 1));
    view.now = 5.1;
    mask = legal_actions(view);
    prior = scratch.dbpr_prior(view, mask);
    CHECK(prior.scores[index(Action::east)] > prior.scores[index(Action::west)]);
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::east);

    // Equal distance and equal queues produce a true tie, distributed by the
    // normal tie-break policy rather than by direction-specific bias.
    west_state.generated_at = 5.2;
    west_state.queue_bits.fill(0);
    east_state.generated_at = 5.2;
    east_state.queue_bits.fill(0);
    CHECK(cache.receive(west_state, 5.2, 1));
    CHECK(cache.receive(east_state, 5.2, 1));
    view.now = 5.2;
    view.tie_break = TieBreak::sida;
    view.flow_id = FlowId{0};
    mask = legal_actions(view);
    prior = scratch.dbpr_prior(view, mask);
    CHECK(prior.scores[index(Action::east)] == prior.scores[index(Action::west)]);
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::east);
    view.flow_id = FlowId{1};
    CHECK(scratch.select(RoutingKind::dbpr, view, mask) == Action::west);
    return true;
}

bool test_brace_slow_cache_ignores_packet_previous() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 2);
    RouteScratch scratch(4, 2);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{1});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service);
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));

    RouteView view = make_route_view(
        SatId{0}, CellId{1}, 5.0, 100, false, SatId{1},
        available_links(0, 1000), topology, cache);
    CHECK(scratch.select(RoutingKind::brace, view, legal_actions(view)) == Action::south);

    // The shared slow cache must still contain north after the first packet
    // arrived from north. A packet arriving from south then legitimately uses it.
    view.previous = SatId{2};
    view.now = 5.1;
    CHECK(scratch.select(RoutingKind::brace, view, legal_actions(view)) == Action::north);
    return true;
}

bool test_brace_early_missing_peer_advertisements_recompute() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 2);
    RouteScratch scratch(4, 2);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{1});
    Advertisement target = make_advertisement(SatId{3}, 0.0, 20.0, service);
    CHECK(cache.receive(target, 0.0, 1));

    RouteView view = make_route_view(
        SatId{0}, CellId{1}, 0.0, 100, false, std::nullopt,
        available_links(0, 1000), topology, cache);
    CHECK(!scratch.select(RoutingKind::brace, view, legal_actions(view)).has_value());

    Advertisement north_state = make_advertisement(SatId{1}, 0.05, 20.0, no_service);
    Advertisement south_state = make_advertisement(SatId{2}, 0.05, 20.0, no_service);
    CHECK(cache.receive(north_state, 0.1, 1));
    CHECK(cache.receive(south_state, 0.1, 1));
    view.now = 0.1;
    const auto action = scratch.select(RoutingKind::brace, view, legal_actions(view));
    CHECK(action == Action::north || action == Action::south);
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

bool test_composite_spf_uses_local_delay_and_cached_propagation() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service);
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    north_state.delay_s[index(Direction::north)] = 0.1;
    north_state.propagation_s[index(Direction::north)] = 0.8;
    south_state.delay_s[index(Direction::south)] = 0.5;
    south_state.propagation_s[index(Direction::south)] = 0.2;
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::fixed;
    const ActionMask mask = legal_actions(view);

    CHECK(scratch.select(RoutingKind::shortest_delay, view, mask) == Action::north);
    CHECK(scratch.select(RoutingKind::composite_spf, view, mask) == Action::south);

    view.links[index(Direction::north)].delay_s = 0.7;
    view.links[index(Direction::south)].delay_s = 0.01;
    CHECK(scratch.select(RoutingKind::composite_spf, view, legal_actions(view)) ==
          Action::south);
    return true;
}

bool test_elb_states_progress_and_capacity_weighting() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service);
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));
    RouteView view = diamond_view(topology, cache, 5.0);
    view.tie_break = TieBreak::flow_hash;
    view.packet_bits = 100;
    view.links = available_links(0, 1000);
    const Neighbors& peers = topology.neighbors(SatId{0});
    CHECK(peers[index(Direction::north)] == SatId{1});
    CHECK(peers[index(Direction::south)] == SatId{2});

    view.links[index(Direction::north)] = LinkState{500, 1000, 0.01, true};
    view.links[index(Direction::south)] = LinkState{560, 1000, 0.01, true};
    CHECK(scratch.select(RoutingKind::elb, view, legal_actions(view)) == Action::north);

    north_state.generated_at = 5.1;
    north_state.queue_bits.fill(900);
    north_state.buffer_bits.fill(1000);
    south_state.generated_at = 5.1;
    south_state.queue_bits.fill(0);
    south_state.buffer_bits.fill(1000);
    CHECK(cache.receive(north_state, 5.1, 1));
    CHECK(cache.receive(south_state, 5.1, 1));
    view.now = 5.1;
    CHECK(scratch.select(RoutingKind::elb, view, legal_actions(view)) == Action::south);

    north_state.generated_at = 5.2;
    north_state.queue_bits.fill(0);
    south_state.generated_at = 5.2;
    CHECK(cache.receive(north_state, 5.2, 1));
    CHECK(cache.receive(south_state, 5.2, 1));
    view.now = 5.2;

    view.links[index(Direction::north)] = LinkState{600, 1000, 0.01, true};
    view.links[index(Direction::south)] = LinkState{700, 1000, 0.01, true};
    bool saw_north = false;
    bool saw_south = false;
    for (std::uint32_t flow = 0; flow < 64; ++flow) {
        view.flow_id = FlowId{flow};
        const auto first = scratch.select(RoutingKind::elb, view, legal_actions(view));
        const auto second = scratch.select(RoutingKind::elb, view, legal_actions(view));
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::south);
        saw_north = saw_north || first == Action::north;
        saw_south = saw_south || first == Action::south;
    }
    CHECK(saw_north && saw_south);

    std::vector<Neighbors> progress(5);
    progress[0][index(Direction::north)] = SatId{1};
    progress[1][index(Direction::south)] = SatId{0};
    progress[1][index(Direction::north)] = SatId{3};
    progress[3][index(Direction::south)] = SatId{1};
    progress[0][index(Direction::south)] = SatId{2};
    progress[2][index(Direction::north)] = SatId{0};
    progress[2][index(Direction::south)] = SatId{4};
    progress[4][index(Direction::north)] = SatId{2};
    Topology progress_topology(progress);
    LocalCache progress_cache(5, 64);
    Advertisement progress_north = make_advertisement(SatId{1}, 5.0, 20.0, no_service);
    Advertisement progress_south = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    CHECK(progress_cache.receive(target, 5.0, 1));
    CHECK(progress_cache.receive(progress_north, 5.0, 1));
    CHECK(progress_cache.receive(progress_south, 5.0, 1));
    RouteView progress_view = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
        available_links(0, 1000), progress_topology, progress_cache);
    RouteScratch progress_scratch(5, 64);
    CHECK(progress_scratch.select(RoutingKind::elb, progress_view,
                                  legal_actions(progress_view)) == Action::north);
    return true;
}

bool test_brace_sat_cell_storage_fast_split_and_no_alloc() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 2);
    RouteScratch scratch(4, 2);
    std::vector<std::uint64_t> service(1);
    std::vector<std::uint64_t> no_service(1, 0);
    set_service(service, CellId{1});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    Advertisement north_state = make_advertisement(SatId{1}, 5.0, 20.0, no_service);
    Advertisement south_state = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    CHECK(cache.receive(target, 5.0, 1));
    CHECK(cache.receive(north_state, 5.0, 1));
    CHECK(cache.receive(south_state, 5.0, 1));
    RouteView view = make_route_view(
        SatId{0}, CellId{1}, 5.0, 100, false, std::nullopt,
        available_links(0, 1000), topology, cache);
    view.brace_kappa = 4.0;
    const ActionMask mask = legal_actions(view);

    bool saw_north = false;
    bool saw_south = false;
    for (std::uint32_t flowlet = 1; flowlet <= 64; ++flowlet) {
        view.flowlet_id = flowlet;
        const auto first = scratch.select(RoutingKind::brace, view, mask);
        const auto second = scratch.select(RoutingKind::brace, view, mask);
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::south);
        saw_north = saw_north || first == Action::north;
        saw_south = saw_south || first == Action::south;
    }
    CHECK(saw_north && saw_south);

    const std::size_t before = allocation_count.load(std::memory_order_relaxed);
    view.flowlet_id = 9;
    CHECK(scratch.select(RoutingKind::brace, view, mask).has_value());
    const std::size_t after = allocation_count.load(std::memory_order_relaxed);
    CHECK(after == before);

    view.now = 4.9;
    CHECK(throws([&] { (void)scratch.select(RoutingKind::brace, view, mask); }));
    view.now = 5.0;
    view.brace_kappa = -1.0;
    CHECK(throws([&] { (void)scratch.select(RoutingKind::brace, view, mask); }));
    // Brace validation must run before the direct-delivery early return.
    view.direct_delivery = true;
    CHECK(throws([&] { (void)scratch.select(RoutingKind::brace, view,
                                                  legal_actions(view)); }));
    view.direct_delivery = false;
    view.brace_kappa = 4.0;
    view.dst = CellId{2};
    CHECK(throws([&] { (void)scratch.select(RoutingKind::brace, view,
                                                  legal_actions(view)); }));
    view.direct_delivery = true;
    CHECK(throws([&] { (void)scratch.select(RoutingKind::brace, view,
                                                  legal_actions(view)); }));
    view.direct_delivery = false;

    LocalCache slow_cache(4, 2);
    Advertisement slow_north = make_advertisement(SatId{1}, 5.0, 5.3, no_service);
    Advertisement slow_south = make_advertisement(SatId{2}, 5.0, 20.0, no_service);
    CHECK(slow_cache.receive(target, 5.0, 1));
    CHECK(slow_cache.receive(slow_north, 5.0, 1));
    CHECK(slow_cache.receive(slow_south, 5.0, 1));
    RouteScratch slow_scratch(4, 2);
    RouteView slow_view = make_route_view(
        SatId{0}, CellId{1}, 5.0, 100, false, std::nullopt,
        available_links(0, 1000), topology, slow_cache);
    std::uint32_t north_flowlet = 0;
    for (std::uint32_t flowlet = 1; flowlet <= 64; ++flowlet) {
        slow_view.flowlet_id = flowlet;
        if (slow_scratch.select(RoutingKind::brace, slow_view,
                                legal_actions(slow_view)) == Action::north) {
            north_flowlet = flowlet;
            break;
        }
    }
    CHECK(north_flowlet != 0U);
    slow_view.flowlet_id = north_flowlet;
    slow_view.now = 5.4;
    CHECK(slow_scratch.select(RoutingKind::brace, slow_view,
                              legal_actions(slow_view)) == Action::north);
    slow_view.now = 5.5;
    CHECK(slow_scratch.select(RoutingKind::brace, slow_view,
                              legal_actions(slow_view)) == Action::south);
    return true;
}

bool test_llb_uses_static_anchor_without_cache_reads() {
    OrbitConfig orbit{};
    orbit.satellites = 16;
    orbit.planes = 4;
    Topology topology(orbit);
    LocalCache cache(16, 64);
    RouteScratch scratch(16, 64);
    RouteView view = make_route_view(
        SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt,
        available_links(), topology, cache);
    view.destination_anchor = SatId{5};
    const ActionMask mask = legal_actions(view);
    const std::uint64_t reads_before = cache.valid_reads();

    bool saw_north = false;
    bool saw_east = false;
    for (std::uint32_t flow = 0; flow < 64; ++flow) {
        view.flow_id = FlowId{flow};
        const auto first = scratch.select(RoutingKind::llb, view, mask);
        const auto second = scratch.select(RoutingKind::llb, view, mask);
        CHECK(first == second);
        CHECK(first == Action::north || first == Action::east);
        saw_north = saw_north || first == Action::north;
        saw_east = saw_east || first == Action::east;
    }
    CHECK(saw_north && saw_east);
    CHECK(cache.valid_reads() == reads_before);

    view.destination_anchor = SatId{0};
    CHECK(!scratch.select(RoutingKind::llb, view, mask).has_value());
    view.destination_anchor.reset();
    CHECK(throws([&] { (void)scratch.select(RoutingKind::llb, view, mask); }));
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
    CHECK(scratch.select(RoutingKind::backpressure, view, mask) == Action::south);
    const std::size_t after = allocation_count.load(std::memory_order_relaxed);
    CHECK(after == before);
    return true;
}


bool test_skylink_uses_orbital_anchor_without_cache() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    auto orbital = unavailable_orbital_table(4);
    // A fresh advertisement would suggest north, but SkyLink must ignore all
    // arrived telemetry and follow the orbital anchor through south.
    set_orbital_edge(orbital, SatId{0}, Direction::north, 10.0);
    set_orbital_edge(orbital, SatId{1}, Direction::south, 10.0);
    set_orbital_edge(orbital, SatId{1}, Direction::north, 10.0);
    set_orbital_edge(orbital, SatId{3}, Direction::south, 10.0);
    set_orbital_edge(orbital, SatId{0}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{3}, Direction::north, 0.1);

    std::vector<std::uint64_t> service(1);
    set_service(service, CellId{0});
    Advertisement fresh_target =
        make_advertisement(SatId{1}, 5.0, 6.0, service);
    CHECK(cache.receive(fresh_target, 5.0, 1));

    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 5.5, 100, false, std::nullopt, available_links(),
        topology, cache, SatId{3}, orbital, 1.0);
    const std::uint64_t reads_before = cache.valid_reads();
    CHECK(scratch.select(RoutingKind::skylink_mab, view,
                         legal_actions(view)) == Action::south);
    CHECK(cache.valid_reads() == reads_before);

    // TTL expiry cannot change a cache-free SkyLink decision.
    view.now = 6.5;
    CHECK(scratch.select(RoutingKind::skylink_mab, view,
                         legal_actions(view)) == Action::south);
    CHECK(cache.valid_reads() == reads_before);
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
    auto rim = make_sky_route_view(SatId{1}, CellId{0}, 1.0, 100, false,
        SatId{0}, available_links(), topology, cache, SatId{3}, orbital, 1.0);
    rim.links[0].waiting_bits = rim.links[0].buffer_bits;
    CHECK(choose(RoutingKind::dtdr, rim) == Action::east);
    CHECK(choose(RoutingKind::dtdr, root) == Action::north);
    rim.links[0].waiting_bits = 0;
    rim.links[0].available = false;
    CHECK(choose(RoutingKind::dtdr, rim) == Action::east);
    root.now = 1.39;
    CHECK(choose(RoutingKind::dtdr, root) == Action::south);
    root.now = 1.41;
    CHECK(choose(RoutingKind::dtdr, root) == Action::north);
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

    const std::array<RoutingKind, 5> critical{
        RoutingKind::shortest_delay, RoutingKind::composite_spf,
        RoutingKind::elb, RoutingKind::brace, RoutingKind::dbpr};
    for (RoutingKind kind : critical) {
        LocalCache cache(4, 64); // Empty: normal target discovery fails.
        RouteScratch scratch(4, 64);
        RouteView view = make_sky_route_view(
            SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt,
            available_links(), topology, cache, SatId{3}, orbital, 1.0);
        view.tie_break = TieBreak::fixed;
        CHECK(scratch.select(kind, view, legal_actions(view)) == Action::north);
        view.destination_anchor = SatId{3};
        view.orbital_destination_sat.reset();
        CHECK(!scratch.select(kind, view, legal_actions(view)).has_value());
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

bool test_skylink_line_converges_through_visibility_gap() {
    constexpr std::uint32_t satellites = 64;
    Topology topology(line_topology(satellites));
    LocalCache cache(satellites, 1);
    RouteScratch scratch(satellites, 1);
    auto orbital = unavailable_orbital_table(satellites);
    for (std::uint32_t sat = 0; sat + 1U < satellites; ++sat) {
        set_orbital_edge(orbital, SatId{sat}, Direction::east, 0.01);
        set_orbital_edge(orbital, SatId{sat + 1U}, Direction::west, 0.01);
    }
    const SatId target{satellites - 1U};
    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt, available_links(),
        topology, cache, target, orbital, 1.0);

    const std::size_t before = allocation_count.load(std::memory_order_relaxed);
    std::uint32_t hops = 0;
    while (view.sat.value != target.value) {
        const ActionMask mask = legal_actions(view);
        CHECK(!mask[index(Action::deliver)]);
        const auto selected =
            scratch.select(RoutingKind::skylink_mab, view, mask);
        CHECK(selected.has_value());
        CHECK(*selected == Action::east);
        const auto peer =
            topology.neighbors(view.sat)[index(Direction::east)];
        CHECK(peer.has_value());
        view.previous = view.sat;
        view.sat = *peer;
        ++hops;
        CHECK(hops <= satellites);
    }
    CHECK(hops == satellites - 1U);

    // At the geometrically visible destination the packet may deliver.
    view.direct_delivery = true;
    CHECK(scratch.select(RoutingKind::skylink_mab, view,
                         legal_actions(view)) == Action::deliver);

    CHECK(cache.valid_reads() == 0);
    const std::size_t after = allocation_count.load(std::memory_order_relaxed);
    CHECK(after == before);
    return true;
}

bool test_skylink_mab_feedback_and_discount() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    RouteScratch fresh_scratch(4, 64);
    auto orbital = unavailable_orbital_table(4);
    // Symmetric cheap paths to sat3.
    set_orbital_edge(orbital, SatId{0}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{1}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{1}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{3}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{0}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{3}, Direction::north, 0.1);

    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt, available_links(),
        topology, cache, SatId{3}, orbital, 1.0);
    // SkyLink tie-breaking must not depend on the host tie policy or a PRNG.
    view.tie_break = TieBreak::random;

    const std::size_t before = allocation_count.load(std::memory_order_relaxed);
    const ActionMask mask = legal_actions(view);
    const auto baseline = scratch.select(RoutingKind::skylink_mab, view, mask);
    CHECK(baseline.has_value());
    CHECK(*baseline != Action::deliver);
    const Direction baseline_direction = direction_of(*baseline);

    scratch.observe_mab(view.sat, baseline_direction, 10.0);
    const auto after_bad = scratch.select(RoutingKind::skylink_mab, view, mask);
    CHECK(after_bad.has_value());
    CHECK(*after_bad != *baseline);
    const Direction other_direction = direction_of(*after_bad);
    scratch.observe_mab(view.sat, other_direction, 0.0);

    // The single 10 s penalty must be discounted away after many zero-cost
    // samples; a non-discounted mean would still favor the other arm.
    const auto expected =
        fresh_scratch.select(RoutingKind::skylink_mab, view, mask);
    for (int i = 0; i < 2000; ++i) {
        scratch.observe_mab(view.sat, baseline_direction, 0.0);
        scratch.observe_mab(view.sat, other_direction, 0.0);
    }
    CHECK(scratch.select(RoutingKind::skylink_mab, view, mask) == expected);
    CHECK(scratch.select(RoutingKind::skylink_mab, view, mask) == expected);

    // Ensure 40,000 consecutive pulls of one arm never underflow the idle arm
    // into subnormal division / non-finite UCB bonus.
    for (int i = 0; i < 40000; ++i) {
        scratch.observe_mab(view.sat, baseline_direction, 0.02);
    }
    CHECK(scratch.select(RoutingKind::skylink_mab, view, mask).has_value());
    CHECK(cache.valid_reads() == 0);

    const std::size_t after = allocation_count.load(std::memory_order_relaxed);
    CHECK(after == before);

    CHECK(throws([&] {
        scratch.observe_mab(SatId{9}, Direction::north, 0.0);
    }));
    CHECK(throws([&] {
        scratch.observe_mab(SatId{0}, Direction::north, -1.0);
    }));
    CHECK(throws([&] {
        scratch.observe_mab(SatId{0}, Direction::north, infinity);
    }));
    return true;
}

bool test_oracle_isolated_from_orbital_and_mab() {
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4, 64);
    auto orbital = unavailable_orbital_table(4);
    // Orbital prior prefers south to sat3.
    set_orbital_edge(orbital, SatId{0}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{2}, Direction::south, 0.1);
    set_orbital_edge(orbital, SatId{3}, Direction::north, 0.1);
    set_orbital_edge(orbital, SatId{0}, Direction::north, 10.0);
    set_orbital_edge(orbital, SatId{1}, Direction::south, 10.0);
    set_orbital_edge(orbital, SatId{1}, Direction::north, 10.0);
    set_orbital_edge(orbital, SatId{3}, Direction::south, 10.0);

    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt, available_links(),
        topology, cache, SatId{3}, orbital, 1.0);
    CHECK(scratch.select(RoutingKind::skylink_mab, view,
                         legal_actions(view)) == Action::south);
    CHECK(cache.valid_reads() == 0);
    scratch.observe_mab(SatId{0}, Direction::south, 100.0);

    std::vector<std::array<LinkState, 4>> links(4, available_links());
    links[0][index(Direction::north)].delay_s = 0.01;
    links[1][index(Direction::north)].delay_s = 0.01;
    links[0][index(Direction::south)].delay_s = 1.0;
    links[2][index(Direction::south)].delay_s = 1.0;
    std::vector<std::uint8_t> serving{0, 0, 0, 1};
    OracleView oracle{links, serving};

    // Oracle uses only current global links/serving: north is chosen even
    // though the orbital prior and MAB strongly prefer south.
    CHECK(scratch.select(RoutingKind::oracle, view, legal_actions(view),
                         &oracle) == Action::north);
    scratch.observe_mab(SatId{0}, Direction::north, 1000.0);
    CHECK(scratch.select(RoutingKind::oracle, view, legal_actions(view),
                         &oracle) == Action::north);

    // Non-oracle routing must reject global oracle input.
    CHECK(throws([&] {
        (void)scratch.select(RoutingKind::skylink_mab, view,
                             legal_actions(view), &oracle);
    }));

    // Oracle must not read the LocalCache.
    const std::uint64_t reads_before = cache.valid_reads();
    CHECK(scratch.select(RoutingKind::oracle, view, legal_actions(view),
                         &oracle) == Action::north);
    CHECK(cache.valid_reads() == reads_before);

    // Oracle must not inspect/validate the orbital table.  A NaN entry is
    // ignored by oracle but rejected by a fresh SkyLink snapshot build.
    orbital[1][index(Direction::north)] =
        std::numeric_limits<double>::quiet_NaN();
    CHECK(scratch.select(RoutingKind::oracle, view, legal_actions(view),
                         &oracle) == Action::north);
    view.orbital_snapshot_at = 2.0;
    CHECK(throws([&] {
        (void)scratch.select(RoutingKind::skylink_mab, view,
                             legal_actions(view));
    }));
    return true;
}

bool test_skylink_geographic_fallback_progress() {
    OrbitConfig orbit{};
    orbit.satellites = 16;
    orbit.planes = 4;
    Topology topology(orbit);
    LocalCache cache(16, 64);
    RouteScratch scratch(16, 64);
    RouteView view = make_route_view(
        SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt, available_links(),
        topology, cache);
    view.destination_anchor = SatId{5};
    view.orbital_destination_sat = SatId{5};

    const std::uint64_t reads_before = cache.valid_reads();
    const auto first =
        scratch.select(RoutingKind::skylink_mab, view, legal_actions(view));
    CHECK(first.has_value());
    CHECK(*first == Action::north || *first == Action::east);
    CHECK(cache.valid_reads() == reads_before);

    std::uint32_t hops = 0;
    while (view.sat.value != 5U) {
        const auto selected =
            scratch.select(RoutingKind::skylink_mab, view, legal_actions(view));
        CHECK(selected.has_value());
        CHECK(*selected != Action::deliver);
        const Direction direction = direction_of(*selected);
        const auto peer = topology.neighbors(view.sat)[index(direction)];
        CHECK(peer.has_value());
        view.previous = view.sat;
        view.sat = *peer;
        ++hops;
        CHECK(hops <= 2U);
    }
    CHECK(hops == 2U);
    CHECK(!scratch.select(RoutingKind::skylink_mab, view,
                          legal_actions(view)).has_value());
    CHECK(cache.valid_reads() == reads_before);
    return true;
}

bool test_skylink_legacy_when_orbital_table_empty() {
    Topology topology(dead_branch_topology());
    LocalCache cache(4, 64);
    RouteScratch scratch(4);
    std::vector<std::uint64_t> service(1);
    set_service(service, CellId{0});
    Advertisement target = make_advertisement(SatId{3}, 5.0, 20.0, service);
    CHECK(cache.receive(target, 5.0, 1));
    RouteView view = make_route_view(
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt, available_links(),
        topology, cache);
    view.tie_break = TieBreak::fixed;
    // No orbital table, no regular grid, and no destination anchor: use the
    // legacy cache shortest-hop route.
    CHECK(scratch.select(RoutingKind::skylink_mab, view,
                         legal_actions(view)) == Action::south);
    return true;
}

bool test_local_peer_policies_use_orbital_anchor_beyond_vis_k() {
    Topology topology(diamond_topology());
    auto orbital = unavailable_orbital_table(4);
    // North path is strictly shorter in orbital delay than south path, so pure
    // orbital fallback would always pick north.
    set_orbital_edge(orbital, SatId{0}, Direction::north, 0.05);
    set_orbital_edge(orbital, SatId{1}, Direction::south, 0.05);
    set_orbital_edge(orbital, SatId{1}, Direction::north, 0.05);
    set_orbital_edge(orbital, SatId{3}, Direction::south, 0.05);
    set_orbital_edge(orbital, SatId{0}, Direction::south, 0.20);
    set_orbital_edge(orbital, SatId{2}, Direction::north, 0.20);
    set_orbital_edge(orbital, SatId{2}, Direction::south, 0.20);
    set_orbital_edge(orbital, SatId{3}, Direction::north, 0.20);

    // Cache holds ONLY 1-hop peers (sat1 and sat2), NOT serving target sat3
    // (simulating destination beyond vis_k). sat1 (north) is heavily congested;
    // sat2 (south) is idle.
    LocalCache cache(4, 64);
    std::vector<std::uint64_t> no_service(1, 0);
    Advertisement congested = make_advertisement(SatId{1}, 1.0, 10.0, no_service);
    congested.buffer_bits.fill(100'000);
    congested.queue_bits.fill(90'000);
    congested.delay_s.fill(0.05);
    congested.position_km = Vec3{6921.0, 0.0, 0.0};
    Advertisement idle = make_advertisement(SatId{2}, 1.0, 10.0, no_service);
    idle.buffer_bits.fill(100'000);
    idle.queue_bits.fill(0);
    idle.delay_s.fill(0.20);
    idle.position_km = Vec3{6921.0, 0.0, 0.0};
    CHECK(cache.receive(congested, 1.0, 1));
    CHECK(cache.receive(idle, 1.0, 1));

    auto links = available_links(0, 100'000, 0.01);
    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 1.5, 100, false, std::nullopt, links, topology,
        cache, SatId{3}, orbital, 1.0);
    view.tie_break = TieBreak::fixed;
    view.subpoint = GroundPoint{0.0, 0.0};
    view.destination = GroundPoint{10.0, 0.0};
    view.dbpr_progress_bits_per_km = 100.0;

    // DBPR must divert away from congested sat1 to idle sat2 despite sat3
    // being absent from the local cache.
    {
        RouteScratch scratch(4, 64);
        CHECK(scratch.select(RoutingKind::dbpr, view, legal_actions(view)) ==
              Action::south);
    }
    // ELB must divert away from BS sat1 (util 0.9) to FS sat2 (util 0.0).
    {
        RouteScratch scratch(4, 64);
        CHECK(scratch.select(RoutingKind::elb, view, legal_actions(view)) ==
              Action::south);
    }
    // Backpressure must prefer idle sat2 (0 backlog) over congested sat1.
    {
        RouteScratch scratch(4, 64);
        CHECK(scratch.select(RoutingKind::backpressure, view,
                             legal_actions(view)) == Action::south);
    }
    // BRACE must compute real peer-weighted scores (not collapse to north-only
    // orbital fallback) so idle south receives traffic across flow hashes.
    {
        RouteScratch scratch(4, 64);
        int south_hits = 0;
        for (std::uint32_t f = 0; f < 32; ++f) {
            RouteView v = view;
            v.flow_id = FlowId{f};
            v.flowlet_id = f;
            if (scratch.select(RoutingKind::brace, v, legal_actions(v)) ==
                Action::south) {
                ++south_hits;
            }
        }
        CHECK(south_hits > 0);
    }
    return true;
}

bool test_composite_spf_beyond_vis_k_uses_local_delay_and_remote_propagation() {
    // 4-hop two-branch graph:
    //   North: 0 -N-> 1 -E-> 3 -E-> 5 -S-> 7
    //   South: 0 -S-> 2 -E-> 4 -E-> 6 -N-> 7
    std::vector<Neighbors> adjacency(8);
    auto connect = [&](std::uint32_t u, Direction dir, std::uint32_t v) {
        adjacency[u][index(dir)] = SatId{v};
        adjacency[v][index(opposite(dir))] = SatId{u};
    };
    connect(0, Direction::north, 1);
    connect(1, Direction::east, 3);
    connect(3, Direction::east, 5);
    connect(5, Direction::south, 7);
    connect(0, Direction::south, 2);
    connect(2, Direction::east, 4);
    connect(4, Direction::east, 6);
    connect(6, Direction::north, 7);
    Topology topology(adjacency);

    auto orbital = unavailable_orbital_table(8);
    auto set_bidir = [&](std::uint32_t u, Direction dir, std::uint32_t v, double d) {
        set_orbital_edge(orbital, SatId{u}, dir, d);
        set_orbital_edge(orbital, SatId{v}, opposite(dir), d);
    };
    // Both branches make strict pure-orbital progress from sat 0
    // (row.delay[0]=0.20, row.delay[1]=0.15, row.delay[2]=0.165), with north
    // slightly faster in pure propagation.
    set_bidir(0, Direction::north, 1, 0.05);
    set_bidir(1, Direction::east, 3, 0.05);
    set_bidir(3, Direction::east, 5, 0.05);
    set_bidir(5, Direction::south, 7, 0.05);
    set_bidir(0, Direction::south, 2, 0.055);
    set_bidir(2, Direction::east, 4, 0.055);
    set_bidir(4, Direction::east, 6, 0.055);
    set_bidir(6, Direction::north, 7, 0.055);

    // Cache holds only 1..2 hop peers (simulating vis_k=2); sat 7 is absent.
    // North peers advertise heavy remote queueing (delay_s=0.50) with fast
    // propagation (0.05); south peers are idle (delay_s=propagation_s=0.055).
    LocalCache cache(8, 64);
    std::vector<std::uint64_t> no_service(1, 0);
    auto add_peer = [&](std::uint32_t sat, std::uint32_t hops, double delay_s,
                        double prop_s) {
        Advertisement adv = make_advertisement(SatId{sat}, 1.0, 10.0, no_service);
        adv.delay_s[index(Direction::east)] = delay_s;
        adv.propagation_s[index(Direction::east)] = prop_s;
        CHECK(cache.receive(adv, 1.0, hops));
        return true;
    };
    CHECK(add_peer(1, 1, 0.50, 0.05));
    CHECK(add_peer(3, 2, 0.50, 0.05));
    CHECK(add_peer(2, 1, 0.055, 0.055));
    CHECK(add_peer(4, 2, 0.055, 0.055));

    auto links = available_links(0, 100'000, 0.01);
    RouteView view = make_sky_route_view(
        SatId{0}, CellId{0}, 1.5, 100, false, std::nullopt, links, topology,
        cache, SatId{7}, orbital, 1.0);
    view.tie_break = TieBreak::fixed;

    // 1. Remote queue congestion diverts shortest_delay to south, whereas
    //    composite_spf ignores remote queues and stays on the faster north prop.
    {
        RouteScratch scratch(8, 64);
        CHECK(scratch.select(RoutingKind::shortest_delay, view,
                             legal_actions(view)) == Action::south);
    }
    {
        RouteScratch scratch(8, 64);
        CHECK(scratch.select(RoutingKind::composite_spf, view,
                             legal_actions(view)) == Action::north);
    }

    // 2. Local queueing on north still moves composite_spf to south.
    view.links[index(Direction::north)].delay_s = 0.10;
    {
        RouteScratch scratch(8, 64);
        CHECK(scratch.select(RoutingKind::composite_spf, view,
                             legal_actions(view)) == Action::south);
    }

    // 3. A fresh remote outage on sat 1 (propagation_s = infinity) still moves
    //    composite_spf around the failed branch to south.
    view.links[index(Direction::north)].delay_s = 0.01;
    Advertisement outage = make_advertisement(SatId{1}, 1.2, 10.0, no_service);
    outage.delay_s[index(Direction::east)] = infinity;
    outage.propagation_s[index(Direction::east)] = infinity;
    CHECK(cache.receive(outage, 1.2, 1));
    {
        RouteScratch scratch(8, 64);
        CHECK(scratch.select(RoutingKind::composite_spf, view,
                             legal_actions(view)) == Action::south);
    }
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

bool test_llb_nonempty_legal_mask_never_returns_nullopt() {
    OrbitConfig orbit{};
    orbit.satellites = 16;
    orbit.planes = 4;
    const Topology topology(orbit);
    LocalCache cache(16, 64);
    RouteScratch scratch(16, 64);
    std::vector<std::array<double, 4>> table(16);
    for (auto& row : table) {
        row.fill(infinity);
    }
    for (std::uint32_t sat = 0; sat < 16; ++sat) {
        for (Direction direction : directions) {
            if (topology.neighbors(SatId{sat})[index(direction)].has_value()) {
                table[sat][index(direction)] = 0.01;
            }
        }
    }
    for (Direction direction : directions) {
        RouteView view = make_route_view(
            SatId{0}, CellId{0}, 1.0, 100, false, std::nullopt,
            available_links(), topology, cache);
        view.destination_anchor = SatId{5};
        view.orbital_destination_sat = SatId{5};
        view.orbital_link_delay_s = table;
        view.orbital_snapshot_at = 1.0;
        if (!topology.neighbors(SatId{0})[index(direction)].has_value()) {
            continue;
        }
        ActionMask legal{};
        legal[index(action(direction))] = true;
        const auto selected = scratch.select(RoutingKind::llb, view, legal);
        CHECK(selected.has_value());
        CHECK(*selected == action(direction));
    }
    return true;
}

bool test_ddd_report_wire_bits_and_backlog_lifecycle() {
    DddQueues queues;
    queues.arrive(PacketId{1}, SatId{0}, FlowId{2}, Vec3{0.0, 0.0, 0.0},
                  Vec3{light_km_per_s, 0.0, 0.0});
    CHECK(queues.contains(PacketId{1}));
    CHECK(queues.source(PacketId{1}) == SatId{0});
    CHECK(queues.backlog(SatId{0}, FlowId{2}) == 1.0);
    const DddSnapshot snapshot = queues.snapshot(SatId{0});
    CHECK(snapshot->get(FlowId{2}) == 1.0);
    CHECK(snapshot->wire_bits() == 96);
    queues.depart(PacketId{1});
    CHECK(queues.backlog(SatId{0}, FlowId{2}) == 0.0);
    queues.depart(PacketId{1}, true);
    CHECK(!queues.contains(PacketId{1}));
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
        test_delay_oracle_backpressure_use_tie_policy,
        test_shortest_delay_information_boundary_and_tie_breaks,
        test_backpressure_differential_and_ties,
        test_explicit_oracle_current_global_input,
        test_dbpr_prior_scores_distance_and_rect_box,
        test_dbpr_west_congestion_equal_distance_fairness,
        test_flowlet_ecmp_equal_hop_flowlet_split,
        test_flowlet_ecmp_distinguishes_flows_at_same_seq,
        test_flowlet_ecmp_distinguishes_seqs_within_flow,
        test_composite_spf_uses_local_delay_and_cached_propagation,
        test_elb_states_progress_and_capacity_weighting,
        test_brace_sat_cell_storage_fast_split_and_no_alloc,
        test_brace_slow_cache_ignores_packet_previous,
        test_brace_early_missing_peer_advertisements_recompute,
        test_llb_uses_static_anchor_without_cache_reads,
        test_previous_hop_and_learned_mask_boundary,
        test_hot_search_and_decision_do_not_allocate,
        test_skylink_uses_orbital_anchor_without_cache,
        test_local_repair_and_dead_end_feedback,
        test_critical_routes_fallback_to_orbital_anchor,
        test_critical_route_respects_fresh_outage_until_ttl,
        test_skylink_line_converges_through_visibility_gap,
        test_skylink_mab_feedback_and_discount,
        test_oracle_isolated_from_orbital_and_mab,
        test_skylink_geographic_fallback_progress,
        test_skylink_legacy_when_orbital_table_empty,
        test_local_peer_policies_use_orbital_anchor_beyond_vis_k,
        test_composite_spf_beyond_vis_k_uses_local_delay_and_remote_propagation,
        test_tabu_mask_degrades_without_deadlock,
        test_ddv_selects_minimum_potential_and_survives_cache_miss,
        test_tabu_skips_trailing_self_entry,
        test_brace_control_uses_cached_period_occupancy_and_visited_fallback,
        test_elb_transition_control_reads_cached_neighbor_state,
        test_llb_nonempty_legal_mask_never_returns_nullopt,
        test_ddd_report_wire_bits_and_backlog_lifecycle,
    };
    for (const auto& test : tests) {
        if (!test()) {
            return 1;
        }
    }
    std::cout << "routing tests passed: " << tests.size() << '\n';
    return 0;
}
