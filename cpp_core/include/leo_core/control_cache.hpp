#pragma once

#include "leo_core/types.hpp"

#include <optional>
#include <span>
#include <vector>

namespace leo_core {

struct Advertisement {
    SatId origin;
    Time generated_at;
    Time expires_at;
    std::array<Bits, 4> queue_bits;
    std::array<double, 4> delay_s; // Infinity denotes a link down at generation.
    Vec3 position_km;
    float access_load;
    std::span<const std::uint64_t> serve_cells; // ceil(cells/64) words.
    // Pure propagation, without egress queueing. Infinity denotes an unavailable link.
    std::array<double, 4> propagation_s{infinity, infinity, infinity, infinity};
    std::array<Bits, 4> buffer_bits{};  // Zero means unbounded.
    // D-DV potential V_u(d) for every destination cell, in seconds. Empty when
    // the feature is disabled. The receiving cache copies it into its own
    // preallocated arena, so the sender's span only needs to live through
    // LocalCache::receive.
    std::span<const float> cell_potential{};
    // DSMD-WRH smoothed congestion increment potential V_cong(d), in
    // seconds. Empty unless store_cong_potentials is enabled on LocalCache.
    std::span<const float> cell_cong_potential{};
};

struct CacheEntry {
    Advertisement advertisement;
    Time received_at;
    std::uint32_t hops;
    [[nodiscard]] Time aoi(Time now) const;
    [[nodiscard]] bool serves(CellId cell) const;
};

class LocalCache {
public:
    LocalCache(std::uint32_t satellites, std::uint32_t cells,
               bool store_potentials = false,
               bool store_cong_potentials = false);
    LocalCache(LocalCache&&) noexcept = default;
    LocalCache& operator=(LocalCache&&) noexcept = default;
    LocalCache(const LocalCache&) = delete;
    LocalCache& operator=(const LocalCache&) = delete;

    // Copies into preallocated origin slot. Equal/older or expired messages
    // leave the cache unchanged and return false. Supplied event times and hop
    // metadata must respect generated <= received, generated < expires, hops > 0.
    bool receive(const Advertisement& payload, Time received_at, std::uint32_t hops);
    // Missing/expired is an ordinary cache miss. A future sample/read is a
    // causal invariant violation. Expiry is inclusive at exactly expires_at.
    [[nodiscard]] std::optional<CacheEntry> lookup(SatId origin, Time now) const;
    // Origins with at least one arrived advertisement, in satellite order.
    // Consumers still call lookup for the current time and TTL.
    [[nodiscard]] std::span<const SatId> known_origins() const noexcept { return origins_; }
    [[nodiscard]] std::uint32_t satellite_count() const;
    [[nodiscard]] std::uint64_t valid_reads() const noexcept { return valid_reads_; }
    // Count the logical hits of an equivalent routing retry served from a memo.
    void account_reused_reads(std::uint64_t reads) const noexcept { valid_reads_ += reads; }

private:
    struct Slot {
        std::optional<CacheEntry> entry;
    };
    std::uint32_t cell_words_;
    std::uint32_t cell_count_{};
    bool store_potentials_{};
    bool store_cong_potentials_{};
    std::vector<Slot> slots_;
    std::vector<std::uint64_t> cells_;
    std::vector<SatId> origins_;
    // satellites * cells when enabled, otherwise empty.
    std::vector<float> potentials_;
    std::vector<float> cong_potentials_;
    mutable std::uint64_t valid_reads_{};
};

} // namespace leo_core
