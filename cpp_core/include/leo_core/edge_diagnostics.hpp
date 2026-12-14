#pragma once

#include "leo_core/routing.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace leo_core {

// A trail of completed ISL departures. Never enlarge the kernel's physical mask.
struct RecentHops {
    std::array<SatId, 8> trail{};
    std::uint8_t size{};

    void push(SatId sat, std::uint32_t k) {
        if (!k || k > trail.size()) throw std::invalid_argument("invalid trail length");
        if (size < k) ++size;
        std::move_backward(trail.begin(), trail.begin() + size - 1, trail.begin() + size);
        trail[0] = sat;
    }

    [[nodiscard]] ActionMask filter(ActionMask legal, const Neighbors& peers) const {
        auto result = legal;
        const auto end = trail.begin() + size;
        for (std::size_t i = 0; i < peers.size(); ++i) {
            if (legal[i + 1] && peers[i] && std::find(trail.begin(), end, *peers[i]) != end)
                result[i + 1] = false;
        }
        return std::any_of(result.begin(), result.end(), [](bool x) { return x; })
            ? result : legal;
    }
};

// Scheduled graph shortest propagation time in 100 ms units. As in the
// excess-delay reward, use 200 ms when no path is available.
inline double topology_potential(std::span<const double> delays, SatId sat) {
    return sat.value < delays.size() && std::isfinite(delays[sat.value])
        ? -delays[sat.value] / 0.1 : -2.0;
}

// Since the previous local control emission, in units of nominal ISL rate.
inline float queue_slope(Bits delta, Time elapsed, double rate) {
    if (!(elapsed > 0) || !std::isfinite(elapsed) || !(rate > 0)) return 0.0F;
    return static_cast<float>(std::clamp(delta / (elapsed * rate), -1.0, 1.0));
}

} // namespace leo_core
