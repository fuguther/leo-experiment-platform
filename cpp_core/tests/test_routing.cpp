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

void set_service(std::vector<std::uint64_t>& words, CellId cell) {
    words[static_cast<std::size_t>(cell.value) / 64U] |=
        std::uint64_t{1} << (cell.value % 64U);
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
    RouteView full{SatId{7}, CellId{0}, 1.0, 100, true, std::nullopt,
                   links, topology, cache};
    const ActionMask full_mask = legal_actions(full);
    for (bool allowed : full_mask) {
        CHECK(allowed);
    }

    auto constrained_links = links;
    constrained_links[index(Direction::north)] = LinkState{100, 150, 0.01, true};
    RouteView constrained{SatId{7}, CellId{0}, 1.0, 50, false,
                          SatId{topology.neighbors(SatId{7})[index(Direction::north)]->value},
                          constrained_links, topology, cache};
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
    return RouteView{SatId{0}, CellId{0}, now, 100, false, std::nullopt,
                     available_links(), topology, cache};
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
    RouteView dead_view{SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
                        available_links(), dead_branch, dead_cache};
    const auto dead_entry = dead_cache.lookup(SatId{3}, 5.0);
    CHECK(dead_entry.has_value());
    CHECK(scratch.select(RoutingKind::shortest_hop, dead_view,
                         legal_actions(dead_view)) == Action::south);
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
    RouteView dead_view{SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
                        available_links(), dead_topology, dead_cache};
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
    RouteView overflow{SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt,
                       available_links(), chain_topology, overflow_cache};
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
    view.links = available_links(20);
    CHECK(scratch.select(RoutingKind::backpressure, view,
                         legal_actions(view)) == Action::south);

    south_state.generated_at = 5.1;
    south_state.queue_bits[index(Direction::south)] = 100;
    CHECK(cache.receive(south_state, 5.1, 1));
    view.now = 5.1;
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

} // namespace

int main() {
    const std::array tests{
        test_grid_topology_and_strict_reciprocity,
        test_cache_ownership_order_causality_and_expiry,
        test_cache_rejects_invalid_state_and_full_masks,
        test_legal_mask_and_capacity,
        test_stamp_bfs_multi_source_reuse_and_disconnected,
        test_shortest_hop_ties_empty_targets_and_delivery_priority,
        test_shortest_delay_information_boundary_and_tie_breaks,
        test_backpressure_differential_and_ties,
        test_explicit_oracle_current_global_input,
        test_previous_hop_and_learned_mask_boundary,
        test_hot_search_and_decision_do_not_allocate,
    };
    for (const auto& test : tests) {
        if (!test()) {
            return 1;
        }
    }
    std::cout << "routing tests passed: " << tests.size() << '\n';
    return 0;
}
