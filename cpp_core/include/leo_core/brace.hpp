#pragma once

#include "leo_core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace leo_core {

using Ports = std::array<double, 4>;

struct BraceParams {
    double a1 = 0.0005;
    double a2 = 0.01;
    double chi1 = 0.2;
    double chi2 = 0.3;
    double epsilon = 1e-8;
};

// BRACE Eq. 23 split. Missing paths have infinite length. When floor is false
// the additive epsilon floor is omitted (ELB periodic control adaptation).
inline Ports brace_split(const Ports& hops, const Ports& load,
                         const BraceParams& params, bool floor = true) {
    Ports weights{};
    Ports idle{};
    const double best = *std::min_element(hops.begin(), hops.end());
    if (!std::isfinite(best)) {
        return weights;
    }
    std::size_t best_count = 0;
    for (double value : hops) {
        if (value == best) {
            ++best_count;
        }
    }
    const double share = 1.0 / static_cast<double>(best_count);
    double mass = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        if (std::isfinite(hops[i]) && (best != 1.0 || hops[i] == 1.0) &&
            load[i] < params.a1) {
            idle[i] = std::exp(best - hops[i]);
            mass += idle[i];
        }
    }
    double removed = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        if (hops[i] != best) {
            continue;
        }
        const double fraction =
            !(mass > 0.0) || load[i] < params.a1
                ? 0.0
                : (load[i] < params.a2 ? params.chi1 : params.chi2);
        removed += share * fraction;
        weights[i] = share * (1.0 - fraction);
    }
    double total = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        if (!std::isfinite(hops[i]) || (best == 1.0 && hops[i] != 1.0)) {
            continue;
        }
        if (mass > 0.0) {
            weights[i] += removed * idle[i] / mass;
        }
        if (floor) {
            weights[i] += params.epsilon;
        }
        total += weights[i];
    }
    if (!(total > 0.0)) {
        return Ports{};
    }
    for (double& weight : weights) {
        weight /= total;
    }
    return weights;
}

// Convenience overload using the shared SimConfig parameters.
inline Ports brace_split(const Ports& hops, const Ports& load,
                         const SimConfig& config, bool floor = true) {
    const BraceParams params{config.brace_a1, config.brace_a2,
                             config.brace_chi1, config.brace_chi2,
                             config.brace_epsilon};
    return brace_split(hops, load, params, floor);
}

// Continuous-time queue occupancy accumulator for one ISL port.
struct QueueIntegral {
    double last{};
    double area{};
    double mean{};

    void advance(double at, double occupancy) {
        if (std::isfinite(last) && at > last) {
            area += (at - last) * occupancy;
        }
        last = at;
    }

    void close(double at, double occupancy, double period) {
        advance(at, occupancy);
        mean = period > 0.0 ? area / period : 0.0;
        area = 0.0;
    }
};

} // namespace leo_core
