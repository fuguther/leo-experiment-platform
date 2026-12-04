#pragma once

#include "leo_core/types.hpp"

#include <array>
#include <span>

namespace leo_core {

inline constexpr std::size_t mcs_threshold_count = 46;

class LinkBudget {
public:
    explicit LinkBudget(LinkConfig config);
    // Zero is a physical result when no modulation meets the SNR/rate floor.
    [[nodiscard]] double rate_bps(double distance_km) const;
    // Strictly increasing distances of all physical rate changes. Constant
    // model has no boundaries. The endmost modulation can disappear at a floor.
    [[nodiscard]] std::span<const double> thresholds_km() const;

private:
    LinkConfig config_;
    double tx_gain_db_{}, noise_db_{};
    std::array<double, mcs_threshold_count> thresholds_{};
    std::size_t threshold_count_{};
};

} // namespace leo_core
