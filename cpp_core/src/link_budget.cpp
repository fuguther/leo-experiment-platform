#include "leo_core/link_budget.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace leo_core {
namespace {

constexpr double c_m_per_s = 299'792'458.0;
constexpr double boltzmann = 1.38e-23;
constexpr double antenna_efficiency = 0.55;

// Exact legacy-dvbs2x tables. Entry zero is the physical zero-rate fallback;
// the remaining entries are tested with the old bisect_right convention.
constexpr std::array<double, mcs_threshold_count + 1> speff{
    0.0, 0.434841, 0.490243, 0.567805, 0.656448, 0.789412, 0.889135,
    0.988858, 1.088581, 1.188304, 1.322253, 1.487473, 1.587196,
    1.647211, 1.713601, 1.779991, 1.972253, 2.10485, 2.193247,
    2.370043, 2.458441, 2.524739, 2.635236, 2.637201, 2.745734,
    2.856231, 2.966728, 3.077225, 3.165623, 3.289502, 3.300184,
    3.510192, 3.620536, 3.703295, 3.841226, 3.951571, 4.206428,
    4.338659, 4.603122, 4.735354, 4.933701, 5.06569, 5.241514,
    5.417338, 5.593162, 5.768987, 5.900855,
};
constexpr std::array<double, mcs_threshold_count + 1> snr_thresholds{
    1e-10, 0.5188000389, 0.5821032178, 0.6266138647, 0.751622894,
    0.9332543008, 1.051961874, 1.258925412, 1.396368361, 1.671090614,
    2.041737945, 2.529297996, 2.937649652, 2.971666032, 3.25836701,
    3.548133892, 3.953666201, 4.518559444, 4.83058802, 5.508076964,
    6.45654229, 6.886522963, 6.966265141, 7.888601176, 8.452788452,
    9.354056741, 10.49542429, 11.61448614, 12.67651866, 12.88249552,
    14.48771854, 14.96235656, 16.48162392, 18.74994508, 20.18366364,
    23.1206479, 25.00345362, 30.26913428, 35.2370871, 38.63669771,
    45.18559444, 49.88844875, 52.96634439, 64.5654229, 72.27698036,
    76.55966069, 90.57326009,
};

void require_finite_positive(double value, const char* name) {
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string("LinkBudget: ") + name
                                    + " must be finite and positive");
    }
}

void require_finite_nonnegative(double value, const char* name) {
    if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(std::string("LinkBudget: ") + name
                                    + " must be finite and nonnegative");
    }
}

struct Derived {
    double max_ptx_db;
    double gain_db;
    double noise_db;
};

Derived derive(const RfParams& rf) {
    const double max_ptx_db = 10.0 * std::log10(rf.max_ptx_w);
    const double gtx = 10.0 * std::log10(
        antenna_efficiency
        * std::pow(std::numbers::pi * rf.antenna_diameter_tx_m
                       * rf.frequency_hz / c_m_per_s,
                   2.0));
    const double grx = 10.0 * std::log10(
        antenna_efficiency
        * std::pow(std::numbers::pi * rf.antenna_diameter_rx_m
                       * rf.frequency_hz / c_m_per_s,
                   2.0));
    const double gain_db = gtx + grx - 2.0 * rf.pointing_loss_db;
    const double effective_temperature =
        290.0 + (rf.noise_temperature_k - 290.0)
                    * std::pow(10.0, -rf.noise_figure_db / 10.0);
    if (!(effective_temperature > 0.0) || !std::isfinite(effective_temperature)) {
        throw std::invalid_argument(
            "LinkBudget: effective noise temperature must be finite and positive");
    }
    const double noise_db =
        10.0 * std::log10(rf.bandwidth_hz * boltzmann)
        + rf.noise_figure_db + 10.0 * std::log10(effective_temperature);
    return {max_ptx_db, gain_db, noise_db};
}

double threshold_range_km(const RfParams& rf, const Derived& derived,
                          double snr_target) {
    const double path_loss_db =
        derived.max_ptx_db + derived.gain_db - derived.noise_db
        - 10.0 * std::log10(snr_target);
    const double distance_m =
        std::pow(10.0, path_loss_db / 20.0) * c_m_per_s
        / (4.0 * std::numbers::pi * rf.frequency_hz);
    return distance_m / 1000.0;
}

} // namespace

LinkBudget::LinkBudget(LinkConfig config) : config_(config) {
    if (config_.rate_model == RateModel::constant) {
        require_finite_nonnegative(config_.constant_bps, "constant_bps");
        return;
    }
    if (config_.rate_model != RateModel::dvbs2x) {
        throw std::invalid_argument("LinkBudget: unsupported rate model");
    }

    require_finite_positive(config_.rf.frequency_hz, "frequency_hz");
    require_finite_positive(config_.rf.bandwidth_hz, "bandwidth_hz");
    require_finite_positive(config_.rf.max_ptx_w, "max_ptx_w");
    require_finite_positive(config_.rf.antenna_diameter_tx_m,
                            "antenna_diameter_tx_m");
    require_finite_positive(config_.rf.antenna_diameter_rx_m,
                            "antenna_diameter_rx_m");
    require_finite_nonnegative(config_.rf.pointing_loss_db, "pointing_loss_db");
    require_finite_nonnegative(config_.rf.noise_figure_db, "noise_figure_db");
    require_finite_positive(config_.rf.noise_temperature_k,
                            "noise_temperature_k");
    require_finite_nonnegative(config_.rf.min_rate_bps, "min_rate_bps");

    const Derived derived = derive(config_.rf);
    tx_gain_db_ = derived.gain_db;
    noise_db_ = derived.noise_db;
    tx_gain_db_ += derived.max_ptx_db;

    for (std::size_t index = 1; index < snr_thresholds.size(); ++index) {
        const double near_rate =
            config_.rf.bandwidth_hz * speff[index];
        const double far_rate =
            config_.rf.bandwidth_hz * speff[index - 1];
        const bool near_meets_floor = near_rate >= config_.rf.min_rate_bps;
        const bool far_meets_floor = far_rate >= config_.rf.min_rate_bps;
        const double effective_near = near_meets_floor ? near_rate : 0.0;
        const double effective_far = far_meets_floor ? far_rate : 0.0;
        if (effective_near == effective_far) {
            continue;
        }
        const double distance =
            threshold_range_km(config_.rf, derived, snr_thresholds[index]);
        if (!std::isfinite(distance) || distance <= 0.0) {
            throw std::logic_error(
                "LinkBudget: RF configuration produced an invalid MCS threshold");
        }
        thresholds_[threshold_count_++] = distance;
    }
    std::sort(thresholds_.begin(), thresholds_.begin() + threshold_count_);
    const auto unique_end = std::unique(
        thresholds_.begin(), thresholds_.begin() + threshold_count_);
    threshold_count_ = static_cast<std::size_t>(unique_end - thresholds_.begin());
}

double LinkBudget::rate_bps(double distance_km) const {
    if (!std::isfinite(distance_km) || distance_km < 0.0) {
        throw std::invalid_argument(
            "LinkBudget::rate_bps requires finite, nonnegative distance");
    }
    if (config_.rate_model == RateModel::constant) {
        return config_.constant_bps;
    }
    if (distance_km == 0.0) {
        throw std::invalid_argument(
            "LinkBudget::rate_bps requires a positive physical distance");
    }

    const double distance_m = distance_km * 1000.0;
    const double path_loss_db = 10.0 * std::log10(
        std::pow(4.0 * std::numbers::pi * distance_m
                     * config_.rf.frequency_hz / c_m_per_s,
                 2.0));
    const double snr = std::pow(
        10.0, (tx_gain_db_ - path_loss_db - noise_db_) / 10.0);
    const auto upper = std::upper_bound(snr_thresholds.begin(),
                                        snr_thresholds.end(), snr);
    if (upper == snr_thresholds.begin()) {
        return 0.0;
    }
    const std::size_t index =
        static_cast<std::size_t>(upper - snr_thresholds.begin()) - 1;
    const double rate = config_.rf.bandwidth_hz * speff[index];
    return rate < config_.rf.min_rate_bps ? 0.0 : rate;
}

std::span<const double> LinkBudget::thresholds_km() const {
    return {thresholds_.data(), threshold_count_};
}

} // namespace leo_core
