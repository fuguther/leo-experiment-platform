#include "leo_core/control_cache.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace leo_core {
namespace {

void require_finite(Time value, const char* field) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(field);
    }
}

void validate_advertisement(const Advertisement& payload) {
    require_finite(payload.generated_at, "advertisement generated_at must be finite");
    require_finite(payload.expires_at, "advertisement expires_at must be finite");
    if (!(payload.generated_at < payload.expires_at)) {
        throw std::invalid_argument("advertisement generated_at must be before expires_at");
    }
    for (Bits bits : payload.queue_bits) {
        if (bits < 0) {
            throw std::invalid_argument("advertisement queue_bits must be non-negative");
        }
    }
    for (double delay : payload.delay_s) {
        if (std::isnan(delay) || delay < 0.0 || delay == -infinity) {
            throw std::invalid_argument(
                "advertisement delay_s must be non-negative or positive infinity");
        }
    }
    for (double delay : payload.propagation_s) {
        if (std::isnan(delay) || delay < 0.0 || delay == -infinity) {
            throw std::invalid_argument(
                "advertisement propagation_s must be non-negative or positive infinity");
        }
    }
    for (Bits bits : payload.buffer_bits) {
        if (bits < 0) {
            throw std::invalid_argument("advertisement buffer_bits must be non-negative");
        }
    }
    if (!std::isfinite(payload.position_km.x) ||
        !std::isfinite(payload.position_km.y) ||
        !std::isfinite(payload.position_km.z)) {
        throw std::invalid_argument("advertisement position_km must be finite");
    }
    if (!std::isfinite(payload.access_load) || payload.access_load < 0.0F) {
        throw std::invalid_argument("advertisement access_load must be finite and non-negative");
    }
}

} // namespace

Time CacheEntry::aoi(Time now) const {
    require_finite(now, "cache age sample must be finite");
    if (now < received_at) {
        throw std::logic_error("cache age sample precedes advertisement arrival");
    }
    return now - advertisement.generated_at;
}

bool CacheEntry::serves(CellId cell) const {
    const auto bit = static_cast<std::size_t>(cell.value);
    const auto word = bit / 64U;
    if (word >= advertisement.serve_cells.size()) {
        throw std::out_of_range("served cell is outside advertisement bitmap");
    }
    return ((advertisement.serve_cells[word] >> (bit % 64U)) & std::uint64_t{1}) != 0;
}

LocalCache::LocalCache(std::uint32_t satellites, std::uint32_t cells,
                       bool store_potentials,
                       bool store_cong_potentials)
    : cell_words_((static_cast<std::size_t>(cells) + 63U) / 64U),
      cell_count_(cells),
      store_potentials_(store_potentials),
      store_cong_potentials_(store_cong_potentials),
      slots_(satellites) {
    if (satellites == 0) {
        throw std::invalid_argument("LocalCache requires at least one satellite");
    }
    if (cell_words_ != 0 &&
        static_cast<std::size_t>(satellites) >
            std::numeric_limits<std::size_t>::max() / cell_words_) {
        throw std::length_error("LocalCache bitmap storage size overflows size_t");
    }
    cells_.resize(static_cast<std::size_t>(satellites) * cell_words_);
    if (store_potentials_ && cells != 0U &&
        static_cast<std::size_t>(satellites) >
            std::numeric_limits<std::size_t>::max() /
                static_cast<std::size_t>(cells)) {
        throw std::length_error("LocalCache potential storage size overflows size_t");
    }
    if (store_potentials_) {
        potentials_.assign(
            static_cast<std::size_t>(satellites) *
                static_cast<std::size_t>(cells),
            0.0F);
    }
    if (store_cong_potentials_) {
        if (cells != 0U &&
            static_cast<std::size_t>(satellites) >
                std::numeric_limits<std::size_t>::max() /
                    static_cast<std::size_t>(cells)) {
            throw std::length_error(
                "LocalCache congestion potential storage size overflows size_t");
        }
        cong_potentials_.assign(
            static_cast<std::size_t>(satellites) *
                static_cast<std::size_t>(cells),
            0.0F);
    }
    origins_.reserve(satellites);
}

bool LocalCache::receive(const Advertisement& payload, Time received_at,
                         std::uint32_t hops) {
    if (payload.origin.value >= slots_.size()) {
        throw std::out_of_range("advertisement origin is outside LocalCache");
    }
    require_finite(received_at, "advertisement received_at must be finite");
    if (!(payload.generated_at <= received_at)) {
        throw std::invalid_argument("advertisement generated_at must not follow received_at");
    }
    if (hops == 0) {
        throw std::invalid_argument("advertisement hops must be positive");
    }
    validate_advertisement(payload);
    if (payload.serve_cells.size() != cell_words_) {
        throw std::invalid_argument("advertisement serve_cells word count is inconsistent");
    }
    if (store_potentials_) {
        if (payload.cell_potential.size() != cell_count_) {
            throw std::invalid_argument(
                "advertisement cell_potential count is inconsistent");
        }
        for (float value : payload.cell_potential) {
            if (!std::isfinite(value) || value < 0.0F) {
                throw std::invalid_argument(
                    "advertisement cell_potential must be finite and non-negative");
            }
        }
    } else if (!payload.cell_potential.empty()) {
        throw std::invalid_argument(
            "advertisement carries potentials but this cache does not store them");
    }
    if (store_cong_potentials_) {
        if (payload.cell_cong_potential.size() != cell_count_) {
            throw std::invalid_argument(
                "advertisement cell_cong_potential count is inconsistent");
        }
        for (float value : payload.cell_cong_potential) {
            if (!std::isfinite(value) || value < 0.0F) {
                throw std::invalid_argument(
                    "advertisement cell_cong_potential must be finite and non-negative");
            }
        }
    } else if (!payload.cell_cong_potential.empty()) {
        throw std::invalid_argument(
            "advertisement carries congestion potentials but this cache does not store them");
    }
    if (cell_words_ != 0 && cells_.empty()) {
        throw std::logic_error("LocalCache bitmap storage is missing");
    }

    // The expiry instant is valid. Arrivals strictly after it carry no usable
    // control state; that is an ordinary physical miss, not an invariant fault.
    if (received_at > payload.expires_at) {
        return false;
    }

    Slot& slot = slots_[payload.origin.value];
    if (slot.entry.has_value() &&
        slot.entry->advertisement.generated_at >= payload.generated_at) {
        return false;
    }

    const std::size_t offset = static_cast<std::size_t>(payload.origin.value) * cell_words_;
    std::copy(payload.serve_cells.begin(), payload.serve_cells.end(), cells_.begin() + offset);

    Advertisement owned = payload;
    if (cell_words_ == 0) {
        owned.serve_cells = {};
    } else {
        owned.serve_cells =
            std::span<const std::uint64_t>(cells_.data() + offset, cell_words_);
    }
    if (store_potentials_ && cell_count_ != 0) {
        const std::size_t potential_offset =
            static_cast<std::size_t>(payload.origin.value) * cell_count_;
        std::copy(payload.cell_potential.begin(), payload.cell_potential.end(),
                  potentials_.begin() + potential_offset);
        owned.cell_potential =
            std::span<const float>(potentials_.data() + potential_offset, cell_count_);
    } else {
        owned.cell_potential = {};
    }
    if (store_cong_potentials_ && cell_count_ != 0) {
        const std::size_t potential_offset =
            static_cast<std::size_t>(payload.origin.value) * cell_count_;
        std::copy(payload.cell_cong_potential.begin(),
                  payload.cell_cong_potential.end(),
                  cong_potentials_.begin() + potential_offset);
        owned.cell_cong_potential =
            std::span<const float>(cong_potentials_.data() + potential_offset,
                                   cell_count_);
    } else {
        owned.cell_cong_potential = {};
    }
    if (!slot.entry) {
        origins_.insert(std::lower_bound(origins_.begin(), origins_.end(), payload.origin),
                        payload.origin);
    }
    slot.entry.emplace(CacheEntry{owned, received_at, hops});
    return true;
}

std::optional<CacheEntry> LocalCache::lookup(SatId origin, Time now) const {
    if (origin.value >= slots_.size()) {
        throw std::out_of_range("cache lookup origin is outside LocalCache");
    }
    require_finite(now, "cache lookup time must be finite");
    const auto& entry = slots_[origin.value].entry;
    if (!entry.has_value()) {
        return std::nullopt;
    }
    if (now < entry->received_at) {
        throw std::logic_error("cache lookup precedes advertisement arrival");
    }
    if (now > entry->advertisement.expires_at) {
        return std::nullopt;
    }
    ++valid_reads_;
    return entry;
}

std::uint32_t LocalCache::satellite_count() const {
    return static_cast<std::uint32_t>(slots_.size());
}

} // namespace leo_core
