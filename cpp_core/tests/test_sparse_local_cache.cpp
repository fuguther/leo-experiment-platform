#include "leo_core/control_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

// Heap tracker used by the memory-footprint regression test. Every allocation
// in this executable goes through the replacement operators below, so the
// live-byte delta around cache construction measures cache storage exactly.
struct AllocationHeader {
    void* base;
    std::size_t bytes;
};

std::atomic<std::size_t> g_live_bytes{0};

void* allocate_tracked(std::size_t alignment, std::size_t size) {
    const std::size_t align =
        alignment == 0 ? alignof(std::max_align_t) : alignment;
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    if (size > max - sizeof(AllocationHeader) - align) {
        throw std::bad_alloc();
    }
    void* raw = std::malloc(sizeof(AllocationHeader) + align + size);
    if (raw == nullptr) {
        throw std::bad_alloc();
    }
    const auto start = reinterpret_cast<std::uintptr_t>(raw) +
                       sizeof(AllocationHeader);
    const auto aligned =
        (start + align - 1U) & ~(static_cast<std::uintptr_t>(align) - 1U);
    auto* header = reinterpret_cast<AllocationHeader*>(
        aligned - sizeof(AllocationHeader));
    header->base = raw;
    header->bytes = size;
    g_live_bytes.fetch_add(size, std::memory_order_relaxed);
    return reinterpret_cast<void*>(aligned);
}

void release_tracked(void* pointer) noexcept {
    if (pointer == nullptr) {
        return;
    }
    auto* header = reinterpret_cast<AllocationHeader*>(
        static_cast<unsigned char*>(pointer) - sizeof(AllocationHeader));
    g_live_bytes.fetch_sub(header->bytes, std::memory_order_relaxed);
    std::free(header->base);
}

[[nodiscard]] std::size_t live_bytes() {
    return g_live_bytes.load(std::memory_order_relaxed);
}

} // namespace

void* operator new(std::size_t size) {
    return allocate_tracked(alignof(std::max_align_t), size);
}
void* operator new[](std::size_t size) {
    return allocate_tracked(alignof(std::max_align_t), size);
}
void* operator new(std::size_t size, std::align_val_t alignment) {
    return allocate_tracked(static_cast<std::size_t>(alignment), size);
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return allocate_tracked(static_cast<std::size_t>(alignment), size);
}
void operator delete(void* pointer) noexcept { release_tracked(pointer); }
void operator delete[](void* pointer) noexcept { release_tracked(pointer); }
void operator delete(void* pointer, std::size_t) noexcept {
    release_tracked(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
    release_tracked(pointer);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
    release_tracked(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
    release_tracked(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
    release_tracked(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
    release_tracked(pointer);
}

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Exception, class Function>
void expect_throw(Function&& function, const char* message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

Advertisement make_simple_advertisement(SatId origin, Time generated_at,
                                        Time expires_at,
                                        std::span<const std::uint64_t> words,
                                        std::span<const float> potentials) {
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = expires_at;
    advertisement.queue_bits.fill(1);
    advertisement.delay_s.fill(0.1);
    advertisement.propagation_s.fill(0.01);
    advertisement.buffer_bits.fill(0);
    advertisement.position_km = Vec3{1.0, 2.0, 3.0};
    advertisement.access_load = 0.25F;
    advertisement.serve_cells = words;
    advertisement.cell_potential = potentials;
    return advertisement;
}

Advertisement make_random_advertisement(
    SatId origin, Time generated_at, Time expires_at,
    std::span<const std::uint64_t> words,
    std::span<const float> potentials, bool include_potentials,
    std::mt19937_64& rng) {
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = expires_at;
    for (Bits& bits : advertisement.queue_bits) {
        bits = static_cast<Bits>(rng() % 1000U);
    }
    for (double& delay : advertisement.delay_s) {
        delay = (rng() % 17U == 0U)
                    ? infinity
                    : static_cast<double>(rng() % 1000U) / 100.0;
    }
    for (double& propagation : advertisement.propagation_s) {
        propagation = (rng() % 19U == 0U)
                          ? infinity
                          : static_cast<double>(rng() % 1000U) / 100.0;
    }
    for (Bits& bits : advertisement.buffer_bits) {
        bits = static_cast<Bits>(rng() % 500U);
    }
    advertisement.position_km =
        Vec3{static_cast<double>(rng() % 2000U) - 1000.0,
             static_cast<double>(rng() % 2000U) - 1000.0,
             static_cast<double>(rng() % 2000U) - 1000.0};
    advertisement.access_load = static_cast<float>(rng() % 1000U) / 100.0F;
    advertisement.serve_cells = words;
    if (rng() % 5U == 0U) {
        advertisement.has_period_mean_occupancy = true;
        for (float& occupancy : advertisement.period_mean_occupancy) {
            occupancy = static_cast<float>(rng() % 1000U) / 10.0F;
        }
    }
    if (include_potentials) {
        advertisement.cell_potential = potentials;
    }
    if (rng() % 7U == 0U) {
        auto report = std::make_shared<DddReport>();
        report->seconds.emplace(static_cast<unsigned>(rng() % 5U),
                                static_cast<float>(rng() % 100U));
        advertisement.ddd_report = report;
    }
    return advertisement;
}

struct RefSlot {
    bool has = false;
    Advertisement meta{};
    Time received_at = 0.0;
    std::uint32_t hops = 0;
    std::vector<std::uint64_t> cells;
    std::vector<float> potentials;
};

struct ReferenceCache {
    std::uint32_t satellites;
    std::uint32_t cells;
    std::uint32_t cell_words;
    bool store_potentials;
    std::vector<RefSlot> slots;
    std::vector<SatId> origins;
    std::uint64_t valid_reads = 0;

    ReferenceCache(std::uint32_t satellites_in, std::uint32_t cells_in,
                   bool store_potentials_in)
        : satellites(satellites_in),
          cells(cells_in),
          cell_words((cells_in + 63U) / 64U),
          store_potentials(store_potentials_in),
          slots(satellites_in) {}

    bool receive(const Advertisement& payload, Time received_at,
                 std::uint32_t hops) {
        if (received_at > payload.expires_at) {
            return false;
        }
        RefSlot& slot = slots[payload.origin.value];
        if (slot.has &&
            slot.meta.generated_at >= payload.generated_at) {
            return false;
        }
        if (!slot.has) {
            origins.insert(
                std::lower_bound(origins.begin(), origins.end(), payload.origin),
                payload.origin);
            slot.has = true;
        }
        slot.meta = payload;
        slot.meta.serve_cells = {};
        slot.meta.cell_potential = {};
        slot.cells.assign(payload.serve_cells.begin(), payload.serve_cells.end());
        if (store_potentials) {
            slot.potentials.assign(payload.cell_potential.begin(),
                                   payload.cell_potential.end());
        } else {
            slot.potentials.clear();
        }
        slot.received_at = received_at;
        slot.hops = hops;
        return true;
    }
};

void compare_origins(const LocalCache& cache, const ReferenceCache& ref) {
    const std::span<const SatId> span = cache.known_origins();
    require(span.size() == ref.origins.size(),
            "known_origins size diverged from reference");
    for (std::size_t i = 0; i < span.size(); ++i) {
        require(span[i].value == ref.origins[i].value,
                "known_origins order diverged from reference");
        if (i != 0) {
            require(span[i - 1].value < span[i].value,
                    "known_origins is not sorted ascending");
        }
    }
}

void compare_entry(const CacheEntry& got, const RefSlot& ref,
                   std::uint32_t cells_count, std::uint32_t cell_words) {
    const Advertisement& ad = got.advertisement;
    const Advertisement& expected = ref.meta;
    require(ad.origin.value == expected.origin.value,
            "entry origin diverged from reference");
    require(ad.generated_at == expected.generated_at,
            "entry generated_at diverged from reference");
    require(ad.expires_at == expected.expires_at,
            "entry expires_at diverged from reference");
    require(ad.queue_bits == expected.queue_bits,
            "entry queue_bits diverged from reference");
    require(ad.delay_s == expected.delay_s,
            "entry delay_s diverged from reference");
    require(ad.propagation_s == expected.propagation_s,
            "entry propagation_s diverged from reference");
    require(ad.buffer_bits == expected.buffer_bits,
            "entry buffer_bits diverged from reference");
    require(ad.position_km.x == expected.position_km.x &&
                ad.position_km.y == expected.position_km.y &&
                ad.position_km.z == expected.position_km.z,
            "entry position_km diverged from reference");
    require(ad.access_load == expected.access_load,
            "entry access_load diverged from reference");
    require(ad.has_period_mean_occupancy ==
                expected.has_period_mean_occupancy,
            "entry period occupancy presence diverged from reference");
    require(ad.period_mean_occupancy == expected.period_mean_occupancy,
            "entry period occupancy diverged from reference");
    require(ad.ddd_report.get() == expected.ddd_report.get(),
            "entry ddd_report diverged from reference");
    require(got.received_at == ref.received_at,
            "entry received_at diverged from reference");
    require(got.hops == ref.hops, "entry hops diverged from reference");

    require(ad.serve_cells.size() == cell_words,
            "entry serve_cells word count diverged");
    require(ad.serve_cells.size() == ref.cells.size(),
            "entry serve_cells size diverged from reference");
    if (!ref.cells.empty()) {
        require(std::memcmp(ad.serve_cells.data(), ref.cells.data(),
                            ref.cells.size() * sizeof(std::uint64_t)) == 0,
                "entry serve_cells bits diverged from reference");
    }
    require(ad.cell_potential.size() == ref.potentials.size(),
            "entry cell_potential size diverged from reference");
    if (!ref.potentials.empty()) {
        require(std::memcmp(ad.cell_potential.data(),
                            ref.potentials.data(),
                            ref.potentials.size() * sizeof(float)) == 0,
                "entry cell_potential bits diverged from reference");
    }
    for (std::uint32_t cell = 0; cell < cells_count; ++cell) {
        const bool expected_bit =
            ((ref.cells[cell / 64U] >> (cell % 64U)) & std::uint64_t{1}) != 0;
        require(got.serves(CellId{cell}) == expected_bit,
                "entry serves() diverged from reference");
    }
    if (cell_words != 0) {
        expect_throw<std::out_of_range>(
            [&] { (void)got.serves(CellId{cell_words * 64U}); },
            "entry serves() accepted an out-of-range cell");
    } else {
        expect_throw<std::out_of_range>(
            [&] { (void)got.serves(CellId{0}); },
            "empty entry bitmap accepted a cell");
    }
}

void check_lookup(LocalCache& cache, ReferenceCache& ref, SatId origin,
                  Time now) {
    require(origin.value < ref.satellites,
            "test lookup origin outside cache");
    const RefSlot& slot = ref.slots[origin.value];
    const bool before_arrival = slot.has && now < slot.received_at;
    const bool expired = slot.has && now > slot.meta.expires_at;
    if (before_arrival) {
        expect_throw<std::logic_error>(
            [&] { (void)cache.lookup(origin, now); },
            "lookup before arrival did not throw logic_error");
        require(cache.valid_reads() == ref.valid_reads,
                "valid_reads changed on causal violation");
        return;
    }
    if (!slot.has || expired) {
        const std::optional<CacheEntry> got = cache.lookup(origin, now);
        require(!got.has_value(), "lookup did not report a cache miss");
        require(cache.valid_reads() == ref.valid_reads,
                "valid_reads changed on cache miss");
        return;
    }
    const std::optional<CacheEntry> got = cache.lookup(origin, now);
    require(got.has_value(), "lookup unexpectedly missed a valid entry");
    ++ref.valid_reads;
    require(cache.valid_reads() == ref.valid_reads,
            "valid_reads diverged on cache hit");
    compare_entry(*got, slot, ref.cells, ref.cell_words);
}

void test_randomized_parity() {
    struct Variant {
        std::uint32_t cells;
        bool store_potentials;
    };
    const std::array<Variant, 4> variants{{
        {50, true},
        {70, true},
        {1, true},
        {50, false},
    }};
    for (std::size_t variant = 0; variant < variants.size(); ++variant) {
        const std::uint32_t satellites = 80;
        const std::uint32_t cells = variants[variant].cells;
        const bool store_potentials = variants[variant].store_potentials;
        const std::uint32_t words = (cells + 63U) / 64U;
        LocalCache cache(satellites, cells, store_potentials);
        ReferenceCache ref(satellites, cells, store_potentials);
        std::mt19937_64 rng(0xC0FFEEULL + variant * 9973ULL);
        std::vector<std::uint32_t> order(satellites);
        std::iota(order.begin(), order.end(), 0U);
        std::shuffle(order.begin(), order.end(), rng);

        for (std::size_t op = 0; op < 1600; ++op) {
            const std::uint64_t choice = rng() % 100U;
            if (choice < 46U) {
                std::uint32_t origin_index = 0;
                if (op < satellites) {
                    origin_index = order[op];
                } else {
                    origin_index = static_cast<std::uint32_t>(rng() % satellites);
                }
                const RefSlot& existing = ref.slots[origin_index];
                Time generated_at = 0.0;
                if (existing.has && rng() % 4U == 0U) {
                    if (rng() % 2U == 0U) {
                        generated_at = existing.meta.generated_at;
                    } else {
                        generated_at =
                            existing.meta.generated_at -
                            static_cast<Time>(rng() % 5U + 1U) * 0.25;
                    }
                } else {
                    generated_at =
                        100.0 + static_cast<Time>(rng() % 2000U) / 10.0;
                }
                const Time expires_at =
                    generated_at + 0.5 +
                    static_cast<Time>(rng() % 80U) / 10.0;
                Time received_at =
                    generated_at + static_cast<Time>(rng() % 50U) / 100.0;
                if (rng() % 12U == 0U) {
                    received_at =
                        expires_at + 0.1 + static_cast<Time>(rng() % 5U);
                }
                const std::uint32_t hops =
                    1U + static_cast<std::uint32_t>(rng() % 7U);
                std::vector<std::uint64_t> word_data(words);
                for (std::uint64_t& word : word_data) {
                    word = rng();
                }
                std::vector<float> potential_data;
                if (store_potentials) {
                    potential_data.resize(cells);
                    for (float& value : potential_data) {
                        value = static_cast<float>(rng() % 100000U) / 37.0F;
                    }
                }
                const Advertisement advertisement = make_random_advertisement(
                    SatId{origin_index}, generated_at, expires_at, word_data,
                    potential_data, store_potentials, rng);
                const bool expected =
                    ref.receive(advertisement, received_at, hops);
                const bool actual =
                    cache.receive(advertisement, received_at, hops);
                require(actual == expected,
                        "receive acceptance diverged from reference");
                require(cache.valid_reads() == ref.valid_reads,
                        "valid_reads changed during receive");
                compare_origins(cache, ref);
            } else if (choice < 78U) {
                const std::uint32_t origin_index =
                    static_cast<std::uint32_t>(rng() % satellites);
                const RefSlot& slot = ref.slots[origin_index];
                Time now = 0.0;
                if (!slot.has) {
                    now = static_cast<Time>(rng() % 2000U) / 10.0;
                } else {
                    switch (rng() % 5U) {
                    case 0U:
                        now = slot.received_at;
                        break;
                    case 1U:
                        now = slot.meta.expires_at;
                        break;
                    case 2U:
                        now = std::nextafter(slot.meta.expires_at, infinity);
                        break;
                    case 3U:
                        now = slot.received_at - 0.001;
                        break;
                    default: {
                        const Time span =
                            slot.meta.expires_at - slot.received_at;
                        const double fraction =
                            static_cast<double>(rng() % 101U) / 100.0;
                        now = slot.received_at + span * fraction;
                        break;
                    }
                    }
                }
                check_lookup(cache, ref, SatId{origin_index}, now);
            } else if (choice < 88U) {
                compare_origins(cache, ref);
                require(cache.satellite_count() == satellites,
                        "satellite_count diverged from reference");
                require(cache.valid_reads() == ref.valid_reads,
                        "valid_reads diverged from reference");
            } else if (choice < 96U) {
                const std::uint64_t reads = rng() % 13U;
                cache.account_reused_reads(reads);
                ref.valid_reads += reads;
                require(cache.valid_reads() == ref.valid_reads,
                        "account_reused_reads diverged from reference");
            } else {
                const std::uint32_t origin_index =
                    static_cast<std::uint32_t>(rng() % satellites);
                const RefSlot& slot = ref.slots[origin_index];
                const Time now = slot.has ? slot.meta.expires_at : 0.0;
                check_lookup(cache, ref, SatId{origin_index}, now);
            }
        }
        compare_origins(cache, ref);
        require(cache.valid_reads() == ref.valid_reads,
                "final valid_reads diverged from reference");
    }
}

void test_address_stability() {
    constexpr std::uint32_t satellites = 128;
    constexpr std::uint32_t cells = 50;
    constexpr std::uint32_t words = (cells + 63U) / 64U;
    LocalCache cache(satellites, cells, true);
    std::array<std::uint64_t, words> original_words{};
    original_words[0] = (std::uint64_t{1} << 0U) |
                        (std::uint64_t{1} << 7U) |
                        (std::uint64_t{1} << 49U);
    std::array<float, cells> original_potential{};
    for (std::uint32_t i = 0; i < cells; ++i) {
        original_potential[i] = static_cast<float>(i) + 0.25F;
    }
    const Advertisement original =
        make_simple_advertisement(SatId{0}, 10.0, 100.0, original_words,
                                  original_potential);
    require(cache.receive(original, 10.5, 1),
            "original advertisement was rejected");
    const std::optional<CacheEntry> entry = cache.lookup(SatId{0}, 11.0);
    require(entry.has_value(), "original advertisement lookup missed");
    const std::uint64_t* const cells_pointer =
        entry->advertisement.serve_cells.data();
    const float* const potential_pointer =
        entry->advertisement.cell_potential.data();
    require(cells_pointer != original_words.data(),
            "cache did not own its bitmap storage");
    require(potential_pointer != original_potential.data(),
            "cache did not own its potential storage");

    const auto verify_original = [&]() {
        require(entry->advertisement.serve_cells.size() == words,
                "retained serve_cells span changed size");
        require(entry->advertisement.cell_potential.size() == cells,
                "retained cell_potential span changed size");
        require(entry->advertisement.serve_cells[0] == original_words[0],
                "retained serve_cells bitmap was corrupted");
        require(std::memcmp(entry->advertisement.cell_potential.data(),
                            original_potential.data(),
                            sizeof(float) * cells) == 0,
                "retained cell_potential values were corrupted");
        for (std::uint32_t cell = 0; cell < cells; ++cell) {
            const bool served =
                ((original_words[cell / 64U] >> (cell % 64U)) &
                 std::uint64_t{1}) != 0;
            require(entry->serves(CellId{cell}) == served,
                    "retained entry serves() changed its answer");
        }
    };
    verify_original();

    std::array<std::uint64_t, words> other_words{};
    other_words[0] = ~original_words[0];
    std::array<float, cells> other_potential{};
    for (std::uint32_t origin = 1; origin < 80; ++origin) {
        for (std::uint32_t i = 0; i < cells; ++i) {
            other_potential[i] =
                static_cast<float>(origin * 1000U + i);
        }
        const Advertisement advertisement =
            make_simple_advertisement(SatId{origin}, 10.0,
                                      static_cast<Time>(origin) + 100.0,
                                      other_words, other_potential);
        require(cache.receive(advertisement, 10.5, 1),
                "additional origin advertisement was rejected");
        verify_original();
    }

    for (const std::uint32_t origin :
         {1U, 15U, 16U, 17U, 31U, 32U, 63U, 64U, 79U}) {
        const std::optional<CacheEntry> got =
            cache.lookup(SatId{origin}, 11.0);
        require(got.has_value(), "additional origin lookup missed");
        require(got->advertisement.serve_cells[0] == other_words[0],
                "additional origin bitmap was not stored");
        require(got->advertisement.cell_potential.size() == cells,
                "additional origin potential length is wrong");
        for (std::uint32_t i = 0; i < cells; ++i) {
            require(got->advertisement.cell_potential[i] ==
                        static_cast<float>(origin * 1000U + i),
                    "additional origin potential was not stored");
        }
    }

    LocalCache moved = std::move(cache);
    verify_original();
    const std::optional<CacheEntry> moved_entry =
        moved.lookup(SatId{0}, 11.0);
    require(moved_entry.has_value(), "moved cache lost original origin");
    require(moved_entry->advertisement.serve_cells.data() == cells_pointer,
            "move construction changed retained bitmap address");
    require(moved_entry->advertisement.cell_potential.data() ==
                potential_pointer,
            "move construction changed retained potential address");
    require(moved_entry->advertisement.serve_cells[0] == original_words[0],
            "moved cache changed bitmap contents");
    require(std::memcmp(moved_entry->advertisement.cell_potential.data(),
                        original_potential.data(),
                        sizeof(float) * cells) == 0,
            "moved cache changed potential contents");

    LocalCache destination(1, cells, true);
    destination = std::move(moved);
    verify_original();
    const std::optional<CacheEntry> destination_entry =
        destination.lookup(SatId{0}, 11.0);
    require(destination_entry.has_value(),
            "move-assigned cache lost original origin");
    require(destination_entry->advertisement.serve_cells.data() ==
                cells_pointer,
            "move assignment changed retained bitmap address");
    require(destination_entry->advertisement.cell_potential.data() ==
                potential_pointer,
            "move assignment changed retained potential address");

    std::array<std::uint64_t, words> replacement_words{};
    replacement_words[0] = std::uint64_t{1} << 5U;
    std::array<float, cells> replacement_potential{};
    for (std::uint32_t i = 0; i < cells; ++i) {
        replacement_potential[i] = 42.0F + static_cast<float>(i);
    }
    const Advertisement replacement =
        make_simple_advertisement(SatId{0}, 12.0, 100.0, replacement_words,
                                  replacement_potential);
    require(destination.receive(replacement, 12.5, 2),
            "fresher advertisement for an existing origin was rejected");
    const std::optional<CacheEntry> replaced =
        destination.lookup(SatId{0}, 13.0);
    require(replaced.has_value(), "fresher advertisement lookup missed");
    require(replaced->advertisement.serve_cells.data() == cells_pointer,
            "re-receive replaced the existing bitmap slot");
    require(replaced->advertisement.cell_potential.data() == potential_pointer,
            "re-receive replaced the existing potential slot");
    require(replaced->advertisement.serve_cells[0] == replacement_words[0],
            "re-receive did not overwrite bitmap contents");
    for (std::uint32_t i = 0; i < cells; ++i) {
        require(replaced->advertisement.cell_potential[i] ==
                    replacement_potential[i],
                "re-receive did not overwrite potential contents");
    }
}

void test_validation_and_boundaries() {
    expect_throw<std::invalid_argument>(
        [] { LocalCache invalid(0, 10); },
        "zero-satellite LocalCache was accepted");

    LocalCache cache(4, 3);
    std::array<std::uint64_t, 1> words{0b101ULL};
    std::array<float, 3> potentials{1.0F, 2.0F, 3.0F};
    Advertisement advertisement =
        make_simple_advertisement(SatId{1}, 1.0, 5.0, words, {});
    require(cache.receive(advertisement, 1.5, 1),
            "valid advertisement was rejected");
    require(cache.known_origins().size() == 1,
            "received origin was not recorded");

    Advertisement out_of_bounds = advertisement;
    out_of_bounds.origin = SatId{4};
    expect_throw<std::out_of_range>(
        [&] { (void)cache.receive(out_of_bounds, 1.5, 1); },
        "out-of-range receive origin was accepted");
    expect_throw<std::out_of_range>(
        [&] { (void)cache.lookup(SatId{4}, 1.5); },
        "out-of-range lookup origin was accepted");

    Advertisement bad_words = advertisement;
    bad_words.serve_cells = {};
    expect_throw<std::invalid_argument>(
        [&] { (void)cache.receive(bad_words, 1.6, 1); },
        "wrong serve_cells word count was accepted");
    Advertisement unexpected_potential = advertisement;
    unexpected_potential.cell_potential = potentials;
    expect_throw<std::invalid_argument>(
        [&] { (void)cache.receive(unexpected_potential, 1.6, 1); },
        "potentials on a non-storing cache were accepted");
    expect_throw<std::invalid_argument>(
        [&] { (void)cache.lookup(SatId{1}, std::numeric_limits<Time>::quiet_NaN()); },
        "NaN lookup time was accepted");
    expect_throw<std::logic_error>(
        [&] { (void)cache.lookup(SatId{1}, 1.4); },
        "lookup before arrival was accepted");
    require(cache.valid_reads() == 0,
            "failed lookup incremented valid_reads");
    const std::optional<CacheEntry> hit = cache.lookup(SatId{1}, 1.5);
    require(hit.has_value(), "valid lookup missed");
    expect_throw<std::logic_error>(
        [&] { (void)hit->aoi(1.4); },
        "aoi before arrival was accepted");
    require(cache.valid_reads() == 1, "hit did not increment valid_reads");
    cache.account_reused_reads(5);
    require(cache.valid_reads() == 6,
            "account_reused_reads did not increment valid_reads");

    require(cache.lookup(SatId{1}, 5.0).has_value(),
            "inclusive expiry boundary missed");
    require(!cache.lookup(SatId{1}, std::nextafter(5.0, infinity)).has_value(),
            "entry survived past inclusive expiry");

    Advertisement expired_arrival =
        make_simple_advertisement(SatId{2}, 1.0, 2.0, words, {});
    require(!cache.receive(expired_arrival, 2.1, 1),
            "expired arrival was accepted");
    require(!cache.lookup(SatId{2}, 2.1).has_value(),
            "expired arrival created a cache entry");

    Advertisement equal_generation =
        make_simple_advertisement(SatId{1}, 1.0, 9.0, words, {});
    equal_generation.queue_bits.fill(99);
    require(!cache.receive(equal_generation, 1.6, 1),
            "equal-generation advertisement replaced state");
    require(cache.lookup(SatId{1}, 1.6)->advertisement.queue_bits[0] == 1,
            "equal-generation advertisement mutated state");

    LocalCache potential_cache(3, 3, true);
    Advertisement bad_count =
        make_simple_advertisement(SatId{0}, 1.0, 2.0, words, {});
    expect_throw<std::invalid_argument>(
        [&] { (void)potential_cache.receive(bad_count, 1.5, 1); },
        "wrong cell_potential count was accepted");
    std::array<float, 3> negative_potential{1.0F, -1.0F, 2.0F};
    Advertisement negative =
        make_simple_advertisement(SatId{0}, 1.0, 2.0, words,
                                  negative_potential);
    expect_throw<std::invalid_argument>(
        [&] { (void)potential_cache.receive(negative, 1.5, 1); },
        "negative cell_potential was accepted");

    LocalCache empty_mask(1, 0, true);
    Advertisement no_cells =
        make_simple_advertisement(SatId{0}, 1.0, 2.0, {}, {});
    require(empty_mask.receive(no_cells, 1.0, 1),
            "zero-cell advertisement was rejected");
    const std::optional<CacheEntry> empty_hit = empty_mask.lookup(SatId{0}, 1.5);
    require(empty_hit.has_value(), "zero-cell lookup missed");
    require(empty_hit->advertisement.serve_cells.empty(),
            "zero-cell serve_cells is not empty");
    require(empty_hit->advertisement.cell_potential.empty(),
            "zero-cell cell_potential is not empty");
    expect_throw<std::out_of_range>(
        [&] { (void)empty_hit->serves(CellId{0}); },
        "zero-cell entry served a cell");
}

void test_sparse_memory_footprint() {
    constexpr std::uint32_t satellites = 1584;
    constexpr std::uint32_t cells = 50;
    constexpr std::uint32_t active_origins = 16;
    constexpr std::uint32_t words = (cells + 63U) / 64U;
    std::array<std::uint64_t, words> serve_words{};
    serve_words[0] = 0x0000FFFFFFFFFFFFULL;
    std::array<float, cells> potential{};
    for (std::uint32_t i = 0; i < cells; ++i) {
        potential[i] = static_cast<float>(i) * 0.5F;
    }

    const std::size_t before = live_bytes();
    std::size_t delta = 0;
    {
        std::vector<LocalCache> caches;
        caches.reserve(satellites);
        for (std::uint32_t index = 0; index < satellites; ++index) {
            LocalCache cache(satellites, cells, true);
            for (std::uint32_t k = 0; k < active_origins; ++k) {
                const SatId origin{(index + k) % satellites};
                const Advertisement advertisement =
                    make_simple_advertisement(origin, 5.0, 50.0, serve_words,
                                              potential);
                require(cache.receive(advertisement, 5.5, 1),
                        "stress cache rejected a fresh advertisement");
            }
            caches.push_back(std::move(cache));
        }
        const std::size_t after = live_bytes();
        require(after >= before, "heap accounting underflowed");
        delta = after - before;
        constexpr std::size_t limit = 50ULL * 1024ULL * 1024ULL;
        require(delta < limit,
                "sparse cache memory footprint exceeds 50 MiB");

        for (std::uint32_t index = 0; index < satellites; index += 137U) {
            const SatId origin{(index + 3U) % satellites};
            const std::optional<CacheEntry> got =
                caches[index].lookup(origin, 6.0);
            require(got.has_value(), "stress cache lost an active origin");
            require(got->advertisement.serve_cells.size() == words,
                    "stress cache lost bitmap storage");
            require(got->advertisement.cell_potential.size() == cells,
                    "stress cache lost potential storage");
            require(got->advertisement.cell_potential[7] == potential[7],
                    "stress cache potential contents changed");
            const std::span<const SatId> origins =
                caches[index].known_origins();
            require(origins.size() == active_origins,
                    "stress cache lost known origins");
            for (std::size_t i = 1; i < origins.size(); ++i) {
                require(origins[i - 1].value < origins[i].value,
                        "stress cache known_origins is not sorted");
            }
        }
    }
    std::cout << "sparse_local_cache memory delta bytes=" << delta << '\n';
}

} // namespace

int main() {
    try {
        std::cout << "sparse_local_cache=start\n";
        test_randomized_parity();
        test_address_stability();
        test_validation_and_boundaries();
        test_sparse_memory_footprint();
        std::cout << "sparse_local_cache=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sparse_local_cache=fail: " << error.what() << '\n';
        return 1;
    }
}
