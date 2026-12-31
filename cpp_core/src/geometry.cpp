#include "leo_core/geometry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace leo_core {
namespace {

constexpr double earth_rotation_rad_s = 7.2921159e-5;
constexpr double gravitational_parameter_km3_s2 = 398'600.4418;
constexpr double change_tolerance_s = 1e-7;
constexpr std::size_t max_change_iterations = 1'000'000;

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string("Geometry: ") + name
                                    + " must be finite");
    }
}

void require_finite_positive(double value, const char* name) {
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string("Geometry: ") + name
                                    + " must be finite and positive");
    }
}

Vec3 spherical_to_ecef(double lat_deg, double lon_deg, double radius_km) {
    const double lat = lat_deg * std::numbers::pi / 180.0;
    const double lon = lon_deg * std::numbers::pi / 180.0;
    return {
        radius_km * std::cos(lat) * std::cos(lon),
        radius_km * std::cos(lat) * std::sin(lon),
        radius_km * std::sin(lat),
    };
}

double vector_norm(Vec3 value) {
    return std::sqrt(value.x * value.x + value.y * value.y + value.z * value.z);
}

Vec3 subtract(Vec3 lhs, Vec3 rhs) {
    return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

double dot_product(Vec3 lhs, Vec3 rhs) {
    return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
}

double segment_min_radius(Vec3 first, Vec3 second) {
    const Vec3 delta = subtract(second, first);
    const double length_squared = dot_product(delta, delta);
    if (length_squared == 0.0) {
        return vector_norm(first);
    }
    const double fraction =
        std::clamp(-dot_product(first, delta) / length_squared, 0.0, 1.0);
    return vector_norm({first.x + fraction * delta.x,
                        first.y + fraction * delta.y,
                        first.z + fraction * delta.z});
}

Time ephemeris_domain_end(const EphemerisTable& table) {
    return static_cast<Time>(table.steps - 1U) * table.dt_s;
}

Vec3 ephemeris_position(const EphemerisTable& table, SatId sat, Time t) {
    const Time end = ephemeris_domain_end(table);
    if (t < 0.0 || t > end) {
        throw std::out_of_range(
            "Geometry: ephemeris query lies outside its closed table domain");
    }

    std::uint32_t step = 0;
    if (t == end) {
        step = table.steps - 2U;
    } else {
        const double raw_step = std::floor(t / table.dt_s);
        if (raw_step >= static_cast<double>(table.steps - 2U)) {
            step = table.steps - 2U;
        } else {
            step = static_cast<std::uint32_t>(raw_step);
        }
    }

    const std::size_t stride = table.satellites;
    const std::size_t first_index = static_cast<std::size_t>(step) * stride
                                    + sat.value;
    const std::size_t second_index = first_index + stride;
    const Vec3 first = table.ecef_km[first_index];
    const Vec3 second = table.ecef_km[second_index];
    const Time segment_start = static_cast<Time>(step) * table.dt_s;
    const double fraction = (t - segment_start) / table.dt_s;
    return {
        first.x + fraction * (second.x - first.x),
        first.y + fraction * (second.y - first.y),
        first.z + fraction * (second.z - first.z),
    };
}

GroundPoint ecef_to_ground(Vec3 position) {
    const double horizontal =
        std::hypot(position.x, position.y);
    const double latitude = std::atan2(position.z, horizontal);
    const double longitude = std::atan2(position.y, position.x);
    return {
        latitude * 180.0 / std::numbers::pi,
        longitude * 180.0 / std::numbers::pi,
    };
}

void validate_ephemeris(const OrbitConfig& config,
                        const EphemerisTable& table,
                        double& maximum_speed_km_s,
                        double& minimum_radius_km) {
    require_finite_positive(table.dt_s, "ephemeris dt_s");
    if (table.steps < 2U) {
        throw std::invalid_argument(
            "Geometry: ephemeris requires at least two time samples");
    }
    if (table.satellites == 0) {
        throw std::invalid_argument(
            "Geometry: ephemeris requires at least one satellite");
    }
    if (table.satellites != config.satellites) {
        throw std::invalid_argument(
            "Geometry: ephemeris satellite count must match orbit config");
    }
    const std::size_t expected =
        static_cast<std::size_t>(table.steps) * table.satellites;
    if (table.ecef_km.size() != expected) {
        throw std::invalid_argument(
            "Geometry: ephemeris sample storage does not match [steps, satellites]");
    }
    if (!std::isfinite(ephemeris_domain_end(table))) {
        throw std::invalid_argument(
            "Geometry: ephemeris duration must be finite");
    }

    for (const Vec3 sample : table.ecef_km) {
        require_finite(sample.x, "ephemeris ecef x");
        require_finite(sample.y, "ephemeris ecef y");
        require_finite(sample.z, "ephemeris ecef z");
    }

    maximum_speed_km_s = 0.0;
    minimum_radius_km = std::numeric_limits<double>::infinity();
    for (std::uint32_t step = 0; step + 1U < table.steps; ++step) {
        for (std::uint32_t sat = 0; sat < table.satellites; ++sat) {
            const std::size_t first_index =
                static_cast<std::size_t>(step) * table.satellites + sat;
            const std::size_t second_index = first_index + table.satellites;
            const Vec3 first = table.ecef_km[first_index];
            const Vec3 second = table.ecef_km[second_index];
            const double segment_speed_km_s =
                vector_norm(subtract(second, first)) / table.dt_s;
            require_finite(segment_speed_km_s,
                           "ephemeris derived maximum speed");
            maximum_speed_km_s =
                std::max(maximum_speed_km_s, segment_speed_km_s);

            const double segment_radius_km =
                segment_min_radius(first, second);
            require_finite(segment_radius_km,
                           "ephemeris derived minimum radius");
            minimum_radius_km =
                std::min(minimum_radius_km, segment_radius_km);
        }
    }
    if (!(minimum_radius_km > earth_radius_km)) {
        throw std::invalid_argument(
            "Geometry: ephemeris samples must remain outside the Earth");
    }
}

Vec3 orbit_ecef(std::uint32_t per_plane, std::uint32_t planes,
                double radius_km, double period_s, double epoch_s,
                double sin_inclination, double cos_inclination,
                Walker walker, SatId sat, Time t) {
    const Time at = t + epoch_s;
    const std::uint32_t plane = sat.value / per_plane;
    const std::uint32_t index = sat.value % per_plane;
    const double raan_span =
        walker == Walker::star ? std::numbers::pi : 2.0 * std::numbers::pi;
    const double raan = raan_span * static_cast<double>(plane)
                        / static_cast<double>(planes);
    const double phase = 2.0 * std::numbers::pi
                         * (static_cast<double>(index)
                                / static_cast<double>(per_plane)
                            + at / period_s);
    const double lon_shift = raan - earth_rotation_rad_s * at;
    if (sin_inclination == 0.0) {
        double longitude = std::fmod(phase + lon_shift + std::numbers::pi,
                                     2.0 * std::numbers::pi);
        if (longitude < 0.0) {
            longitude += 2.0 * std::numbers::pi;
        }
        longitude -= std::numbers::pi;
        return {
            radius_km * std::cos(longitude),
            radius_km * std::sin(longitude),
            0.0,
        };
    }
    const double sin_phase = std::sin(phase);
    const double cos_phase = std::cos(phase);
    const double sin_shift = std::sin(lon_shift);
    const double cos_shift = std::cos(lon_shift);
    const double x_orb = radius_km * cos_phase;
    const double y_orb = radius_km * cos_inclination * sin_phase;
    return {
        x_orb * cos_shift - y_orb * sin_shift,
        x_orb * sin_shift + y_orb * cos_shift,
        radius_km * sin_inclination * sin_phase,
    };
}

GroundPoint orbit_subpoint(std::uint32_t per_plane, std::uint32_t planes,
                           double period_s, double epoch_s,
                           double sin_inclination, double cos_inclination,
                           Walker walker, SatId sat, Time t) {
    const Time at = t + epoch_s;
    const std::uint32_t plane = sat.value / per_plane;
    const std::uint32_t index = sat.value % per_plane;
    const double raan_span =
        walker == Walker::star ? std::numbers::pi : 2.0 * std::numbers::pi;
    const double raan = raan_span * static_cast<double>(plane)
                        / static_cast<double>(planes);
    const double phase = 2.0 * std::numbers::pi
                         * (static_cast<double>(index)
                                / static_cast<double>(per_plane)
                            + at / period_s);
    const double sin_phase = std::sin(phase);
    const double cos_phase = std::cos(phase);
    const double latitude = std::asin(sin_inclination * sin_phase);
    double longitude = std::atan2(cos_inclination * sin_phase, cos_phase)
                       + raan - earth_rotation_rad_s * at;
    longitude = std::fmod(longitude + std::numbers::pi,
                          2.0 * std::numbers::pi);
    if (longitude < 0.0) {
        longitude += 2.0 * std::numbers::pi;
    }
    longitude -= std::numbers::pi;
    return {
        latitude * 180.0 / std::numbers::pi,
        longitude * 180.0 / std::numbers::pi,
    };
}

bool isl_policy_enabled(const OrbitConfig& config, std::uint32_t per_plane,
                        SatId from, SatId to) {
    if (from.value == to.value) {
        return false;
    }
    if (!config.cross_seam_isl && config.planes > 1) {
        const std::uint32_t first_plane = from.value / per_plane;
        const std::uint32_t second_plane = to.value / per_plane;
        const bool is_seam =
            std::min(first_plane, second_plane) == 0
            && std::max(first_plane, second_plane) == config.planes - 1;
        return !is_seam;
    }
    return true;
}

bool ground_range_is_provably_constant(const OrbitConfig& config,
                                       GroundPoint site) {
    // An equatorial circular orbit projects to a fixed-radius equatorial
    // circle in ECEF while Earth rotates. At a pole, every point on that circle
    // has the same distance and elevation, so the ground link is stationary.
    return config.inclination_deg == 0.0
           && std::abs(site.lat_deg) == 90.0;
}

bool gsl_preference_is_provably_constant(const OrbitConfig& config,
                                         std::uint32_t per_plane,
                                         SatId incumbent, SatId challenger,
                                         GroundPoint site) {
    if (incumbent.value == challenger.value) {
        return true;
    }
    const bool at_pole = std::abs(site.lat_deg) == 90.0;
    // At an exact pole, range and elevation depend on the along-track phase,
    // not RAAN. Equal in-plane indices therefore have identical elevation for
    // all time in every plane.
    if (at_pole
        && incumbent.value % per_plane == challenger.value % per_plane) {
        return true;
    }
    // An equatorial orbit has q=0 at either pole, making every satellite's
    // polar ground geometry independent of both RAAN and along-track index.
    return at_pole && config.inclination_deg == 0.0;
}

bool isl_range_is_provably_constant(const OrbitConfig& config,
                                    std::uint32_t per_plane, SatId from,
                                    SatId to) {
    if (from.value == to.value) {
        return true;
    }
    const std::uint32_t first_plane = from.value / per_plane;
    const std::uint32_t second_plane = to.value / per_plane;
    if (first_plane == second_plane) {
        // Same-plane relative phase is fixed because every plane shares one
        // along-track phase schedule.
        return true;
    }
    // Every circular equatorial position lies on the same ECEF circle. The
    // fixed RAAN separation and fixed along-track phase separation therefore
    // determine one constant chord, independent of Walker family, plane count,
    // or the two satellite indices.
    return config.inclination_deg == 0.0;
}

bool isl_availability_is_provably_constant(const OrbitConfig& config,
                                           std::uint32_t per_plane,
                                           SatId from, SatId to) {
    if (!isl_policy_enabled(config, per_plane, from, to)
        || !isl_range_is_provably_constant(config, per_plane, from, to)) {
        return false;
    }
    // Constant-range links also have constant Earth clearance. Polar
    // latitude can still move unless polar gating is disabled or the Walker
    // orbit is equatorial.
    return config.polar_lat_threshold_deg == 90.0
           || config.inclination_deg == 0.0;
}

// Availability uses strict margin > 0 throughout. The caller supplies a
// conservative Lipschitz bound in margin-units per second. Consecutive probes
// are therefore certified: no crossing can occur before |margin| / bound.
// A nonconstant exact-zero sample is advanced at the documented 1e-7 s local
// resolution; it is never treated as stationary merely because two rounded
// evaluations agree.
template<class Margin>
std::optional<Time> first_change(Margin&& margin, Time t0, Time limit,
                                 double rate_bound, bool provably_constant) {
    require_finite(t0, "query time");
    require_finite(limit, "search limit");
    if (limit < t0) {
        throw std::invalid_argument(
            "Geometry: search limit must not precede the query time");
    }
    if (limit == t0 || provably_constant) {
        return std::nullopt;
    }
    // Constant predicates need no speed bound. Nonconstant predicates must
    // fail rather than scan with an overflowed or otherwise invalid bound.
    require_finite_positive(rate_bound, "certified rate bound");

    auto checked_margin = [&margin](Time t) {
        const double value = margin(t);
        if (!std::isfinite(value)) {
            throw std::logic_error(
                "Geometry: non-finite margin while certifying a transition");
        }
        return value;
    };

    Time previous_t = t0;
    double previous_margin = checked_margin(t0);

    for (std::size_t iteration = 0; iteration < max_change_iterations;
         ++iteration) {
        if (previous_margin == 0.0) {
            Time probe = std::min(previous_t + change_tolerance_s, limit);
            if (!(probe > previous_t)) {
                probe = std::nextafter(previous_t, limit);
            }
            if (!(probe > previous_t)) {
                throw std::logic_error(
                    "Geometry: query interval is below Time resolution");
            }
            const double probe_margin = checked_margin(probe);
            if (probe_margin > 0.0) {
                // Strict false at the zero sample becomes true on the right.
                return probe;
            }
            if (probe_margin < 0.0) {
                previous_t = probe;
                previous_margin = probe_margin;
                continue;
            }
            if (probe == limit) {
                throw std::logic_error(
                    "Geometry: nonconstant zero margin at the search limit "
                    "cannot be certified");
            }
            previous_t = probe;
            previous_margin = 0.0;
            continue;
        }

        // A margin with a certified Lipschitz speed cannot cross before the
        // bound reaches zero. This is a certified transition step, not a
        // coarse sign sample.
        double step = std::abs(previous_margin) / rate_bound;
        if (step < change_tolerance_s) {
            step = change_tolerance_s;
        }
        Time candidate = previous_t + step;
        if (!(candidate > previous_t)) {
            throw std::logic_error(
                "Geometry: certified step is below Time resolution");
        }
        if (candidate > limit) {
            candidate = limit;
        }

        const double candidate_margin = checked_margin(candidate);
        const bool initial_positive = previous_margin > 0.0;
        if (candidate_margin == 0.0) {
            if (initial_positive) {
                // Strict availability is false at the threshold, so this is
                // the first true-to-false transition.
                return candidate;
            }
            if (candidate == limit) {
                throw std::logic_error(
                    "Geometry: nonconstant zero margin at the search limit "
                    "cannot be certified");
            }
            previous_t = candidate;
            previous_margin = 0.0;
            continue;
        }
        if ((candidate_margin > 0.0) != initial_positive) {
            double low = previous_t;
            double high = candidate;
            while (high - low > change_tolerance_s) {
                const double middle = low + (high - low) / 2.0;
                if (!(middle > low && middle < high)) {
                    break;
                }
                const double middle_margin = checked_margin(middle);
                if ((middle_margin > 0.0) == initial_positive) {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            return high;
        }
        if (candidate == limit) {
            return std::nullopt;
        }
        previous_t = candidate;
        previous_margin = candidate_margin;
    }
    throw std::logic_error(
        "Geometry: certified transition search exhausted its iteration budget");
}

} // namespace

Geometry::Geometry(OrbitConfig config) : config_(config) {
    if (config_.satellites == 0 || config_.planes == 0
        || config_.satellites % config_.planes != 0) {
        throw std::invalid_argument(
            "Geometry: satellites must be positive and divisible by planes");
    }
    require_finite_positive(config_.altitude_km, "altitude_km");
    require_finite(config_.inclination_deg, "inclination_deg");
    if (std::abs(config_.inclination_deg) > 90.0) {
        throw std::invalid_argument(
            "Geometry: inclination_deg must be in [-90, 90]");
    }
    require_finite(config_.epoch_s, "epoch_s");
    require_finite(config_.min_elevation_deg, "min_elevation_deg");
    if (config_.min_elevation_deg < 0.0
        || config_.min_elevation_deg > 90.0) {
        throw std::invalid_argument(
            "Geometry: min_elevation_deg must be in [0, 90]");
    }
    require_finite_positive(config_.max_isl_intra_km, "max_isl_intra_km");
    require_finite_positive(config_.max_isl_inter_km, "max_isl_inter_km");
    require_finite(config_.min_isl_clearance_km, "min_isl_clearance_km");
    if (config_.min_isl_clearance_km < 0.0) {
        throw std::invalid_argument(
            "Geometry: min_isl_clearance_km must be >= 0");
    }
    require_finite(config_.polar_lat_threshold_deg,
                   "polar_lat_threshold_deg");
    if (config_.polar_lat_threshold_deg < 0.0
        || config_.polar_lat_threshold_deg > 90.0) {
        throw std::invalid_argument(
            "Geometry: polar_lat_threshold_deg must be in [0, 90]");
    }
    if (config_.walker != Walker::delta && config_.walker != Walker::star) {
        throw std::invalid_argument("Geometry: unsupported Walker constellation");
    }

    per_plane_ = config_.satellites / config_.planes;
    radius_km_ = earth_radius_km + config_.altitude_km;
    period_s_ = 2.0 * std::numbers::pi
                * std::sqrt(std::pow(radius_km_, 3.0)
                            / gravitational_parameter_km3_s2);
    const double inclination_rad =
        config_.inclination_deg * std::numbers::pi / 180.0;
    sin_inclination_ = std::sin(inclination_rad);
    cos_inclination_ = std::cos(inclination_rad);
    sin_min_elevation_ =
        std::sin(config_.min_elevation_deg * std::numbers::pi / 180.0);
    ecef_cache_t_.assign(config_.satellites, -infinity);
    ecef_cache_pos_.resize(config_.satellites);
}

Geometry::Geometry(OrbitConfig config, EphemerisTable ephemeris)
    : config_(std::move(config)),
      ephemeris_(std::make_shared<const EphemerisTable>(std::move(ephemeris))) {
    if (config_.satellites == 0 || config_.planes == 0
        || config_.satellites % config_.planes != 0) {
        throw std::invalid_argument(
            "Geometry: satellites must be positive and divisible by planes");
    }
    require_finite_positive(config_.altitude_km, "altitude_km");
    require_finite(config_.inclination_deg, "inclination_deg");
    if (std::abs(config_.inclination_deg) > 90.0) {
        throw std::invalid_argument(
            "Geometry: inclination_deg must be in [-90, 90]");
    }
    require_finite(config_.epoch_s, "epoch_s");
    require_finite(config_.min_elevation_deg, "min_elevation_deg");
    if (config_.min_elevation_deg < 0.0
        || config_.min_elevation_deg > 90.0) {
        throw std::invalid_argument(
            "Geometry: min_elevation_deg must be in [0, 90]");
    }
    require_finite_positive(config_.max_isl_intra_km, "max_isl_intra_km");
    require_finite_positive(config_.max_isl_inter_km, "max_isl_inter_km");
    require_finite(config_.min_isl_clearance_km, "min_isl_clearance_km");
    if (config_.min_isl_clearance_km < 0.0) {
        throw std::invalid_argument(
            "Geometry: min_isl_clearance_km must be >= 0");
    }
    require_finite(config_.polar_lat_threshold_deg,
                   "polar_lat_threshold_deg");
    if (config_.polar_lat_threshold_deg < 0.0
        || config_.polar_lat_threshold_deg > 90.0) {
        throw std::invalid_argument(
            "Geometry: polar_lat_threshold_deg must be in [0, 90]");
    }
    if (config_.walker != Walker::delta && config_.walker != Walker::star) {
        throw std::invalid_argument("Geometry: unsupported Walker constellation");
    }

    per_plane_ = config_.satellites / config_.planes;
    radius_km_ = earth_radius_km + config_.altitude_km;
    period_s_ = 2.0 * std::numbers::pi
                * std::sqrt(std::pow(radius_km_, 3.0)
                            / gravitational_parameter_km3_s2);
    const double inclination_rad =
        config_.inclination_deg * std::numbers::pi / 180.0;
    sin_inclination_ = std::sin(inclination_rad);
    cos_inclination_ = std::cos(inclination_rad);
    sin_min_elevation_ =
        std::sin(config_.min_elevation_deg * std::numbers::pi / 180.0);
    ecef_cache_t_.assign(config_.satellites, -infinity);
    ecef_cache_pos_.resize(config_.satellites);

    double minimum_radius_km = 0.0;
    validate_ephemeris(config_, *ephemeris_,
                       ephemeris_max_speed_km_s_, minimum_radius_km);
    // The external path needs a certified minimum slant range for elevation
    // rate bounds. The frozen class stores that derived radius here; analytic
    // Walker geometry does not use the external branch.
    radius_km_ = minimum_radius_km;
}

const Geometry::GroundEcefCacheEntry& Geometry::cached_ground_ecef(
    GroundPoint site) const {
    const std::uint64_t lat_bits = std::bit_cast<std::uint64_t>(site.lat_deg);
    const std::uint64_t lon_bits = std::bit_cast<std::uint64_t>(site.lon_deg);
    const std::size_t slot =
        static_cast<std::size_t>((lat_bits ^ (lon_bits * 0x9E3779B97F4A7C15ULL)) >> 49U) &
        (ground_ecef_cache_.size() - 1U);
    GroundEcefCacheEntry& entry = ground_ecef_cache_[slot];
    if (entry.valid && entry.lat_deg == site.lat_deg && entry.lon_deg == site.lon_deg) {
        return entry;
    }
    const Vec3 ground = spherical_to_ecef(site.lat_deg, site.lon_deg, earth_radius_km);
    const Vec3 up{
        ground.x / earth_radius_km,
        ground.y / earth_radius_km,
        ground.z / earth_radius_km,
    };
    entry = GroundEcefCacheEntry{site.lat_deg, site.lon_deg, ground, up, true};
    return entry;
}

Vec3 Geometry::ecef(SatId sat, Time t) const {
    if (sat.value >= config_.satellites) {
        throw std::out_of_range("Geometry::ecef satellite id out of range");
    }
    if (ecef_cache_t_[sat.value] == t) {
        return ecef_cache_pos_[sat.value];
    }
    require_finite(t, "query time");
    const Vec3 pos = ephemeris_
        ? ephemeris_position(*ephemeris_, sat, t)
        : orbit_ecef(per_plane_, config_.planes, radius_km_, period_s_,
                     config_.epoch_s, sin_inclination_, cos_inclination_,
                     config_.walker, sat, t);
    ecef_cache_t_[sat.value] = t;
    ecef_cache_pos_[sat.value] = pos;
    return pos;
}

GroundPoint Geometry::subpoint(SatId sat, Time t) const {
    if (sat.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::subpoint satellite id out of range");
    }
    require_finite(t, "query time");
    if (ephemeris_) {
        return ecef_to_ground(ephemeris_position(*ephemeris_, sat, t));
    }
    return orbit_subpoint(per_plane_, config_.planes, period_s_,
                          config_.epoch_s, sin_inclination_, cos_inclination_,
                          config_.walker, sat, t);
}

std::vector<Vec3> Geometry::eci_positions(Time t) const {
    std::vector<Vec3> result(config_.satellites);
    positions(t, result);
    const double angle = earth_rotation_rad_s * (t + config_.epoch_s);
    const double c = std::cos(angle), s = std::sin(angle);
    for (auto& p : result)
        p = {c*p.x - s*p.y, s*p.x + c*p.y, p.z};
    return result;
}

void Geometry::positions(Time t, std::span<Vec3> output) const {
    require_finite(t, "query time");
    if (output.size() < config_.satellites) {
        throw std::invalid_argument(
            "Geometry::positions output span is smaller than the constellation");
    }
    if (ephemeris_) {
        for (std::uint32_t satellite = 0; satellite < config_.satellites;
             ++satellite) {
            output[satellite] = ephemeris_position(*ephemeris_, SatId{satellite}, t);
        }
        return;
    }
    // Factor along-track trig (by index) and RAAN trig (by plane) so full
    // Walker snapshots evaluate O(planes + per_plane) trig pairs instead of O(N).
    constexpr std::uint32_t stack_limit = 256U;
    if (sin_inclination_ != 0.0 && per_plane_ <= stack_limit) {
        std::array<double, stack_limit> x_orb{};
        std::array<double, stack_limit> y_orb{};
        std::array<double, stack_limit> z_orb{};
        const Time at = t + config_.epoch_s;
        const double time_phase = at / period_s_;
        for (std::uint32_t index = 0; index < per_plane_; ++index) {
            const double phase = 2.0 * std::numbers::pi
                                 * (static_cast<double>(index)
                                        / static_cast<double>(per_plane_)
                                    + time_phase);
            const double sin_phase = std::sin(phase);
            const double cos_phase = std::cos(phase);
            x_orb[index] = radius_km_ * cos_phase;
            y_orb[index] = radius_km_ * cos_inclination_ * sin_phase;
            z_orb[index] = radius_km_ * sin_inclination_ * sin_phase;
        }
        const double raan_span = config_.walker == Walker::star
                                     ? std::numbers::pi
                                     : 2.0 * std::numbers::pi;
        const double earth_rot = earth_rotation_rad_s * at;
        for (std::uint32_t plane = 0; plane < config_.planes; ++plane) {
            const double lon_shift = raan_span * static_cast<double>(plane)
                                         / static_cast<double>(config_.planes)
                                     - earth_rot;
            const double sin_shift = std::sin(lon_shift);
            const double cos_shift = std::cos(lon_shift);
            const std::uint32_t base = plane * per_plane_;
            for (std::uint32_t index = 0; index < per_plane_; ++index) {
                output[base + index] = {
                    x_orb[index] * cos_shift - y_orb[index] * sin_shift,
                    x_orb[index] * sin_shift + y_orb[index] * cos_shift,
                    z_orb[index],
                };
            }
        }
        return;
    }
    for (std::uint32_t satellite = 0; satellite < config_.satellites;
         ++satellite) {
        output[satellite] = orbit_ecef(
            per_plane_, config_.planes, radius_km_, period_s_,
            config_.epoch_s, sin_inclination_, cos_inclination_,
            config_.walker, SatId{satellite}, t);
    }
}

GroundLook Geometry::ground_look(SatId sat, GroundPoint site, Time t) const {
    return ground_look_at(sat, site, t, nullptr);
}

GroundLook Geometry::ground_look(SatId sat, GroundPoint site, Time t,
                                  const Vec3& position) const {
    if (sat.value >= config_.satellites) {
        throw std::out_of_range("ground look satellite id out of range");
    }
    require_finite(t, "query time");
    return ground_look_at(sat, site, t, &position);
}

GroundLook Geometry::ground_look_at(SatId sat, GroundPoint site, Time t,
                                     const Vec3* position) const {
    if (!ephemeris_ && std::abs(site.lat_deg) == 90.0) {
        if (sat.value >= config_.satellites) {
            throw std::out_of_range(
                "Geometry::ecef satellite id out of range");
        }
        require_finite(t, "query time");
        const Time at = t + config_.epoch_s;
        const std::uint32_t index = sat.value % per_plane_;
        const double phase = 2.0 * std::numbers::pi
                             * (static_cast<double>(index)
                                    / static_cast<double>(per_plane_)
                                + at / period_s_);
        const double pole_sign = site.lat_deg > 0.0 ? 1.0 : -1.0;
        // At the exact pole, RAAN rotates the satellite within a cone of
        // constant latitude. This scalar form is therefore invariant to RAAN
        // and avoids ECEF dot-product roundoff creating phantom inequalities.
        const double q = pole_sign * sin_inclination_ * std::sin(phase);
        const double radial_difference = radius_km_ - earth_radius_km;
        const double range_squared =
            radial_difference * radial_difference
            + 2.0 * radius_km_ * earth_radius_km * (1.0 - q);
        const double range = std::sqrt(range_squared);
        const double cos_z =
            (radius_km_ * q - earth_radius_km) / range;
        const double elevation_deg =
            std::asin(std::clamp(cos_z, -1.0, 1.0))
            * 180.0 / std::numbers::pi;
        return {
            range,
            elevation_deg,
            cos_z,
            elevation_deg > config_.min_elevation_deg,
        };
    }

    const Vec3 satellite = position == nullptr ? ecef(sat, t) : *position;
    const GroundEcefCacheEntry& g = cached_ground_ecef(site);
    const Vec3 delta{
        satellite.x - g.ground.x,
        satellite.y - g.ground.y,
        satellite.z - g.ground.z,
    };
    const double range = vector_norm(delta);
    if (range == 0.0) {
        throw std::logic_error(
            "Geometry::ground_look: positive-altitude ground range cannot be zero");
    }
    const double cos_z = (delta.x * g.up.x + delta.y * g.up.y + delta.z * g.up.z)
                         / range;
    const double elevation_deg =
        std::asin(std::clamp(cos_z, -1.0, 1.0)) * 180.0 / std::numbers::pi;
    return {
        range,
        elevation_deg,
        cos_z,
        elevation_deg > config_.min_elevation_deg,
    };
}

std::pair<bool, double> Geometry::ground_visible_and_range(
    SatId sat, GroundPoint site, Time t) const {
    if (!ephemeris_ && std::abs(site.lat_deg) == 90.0) {
        const GroundLook look = ground_look_at(sat, site, t, nullptr);
        return {look.visible, look.range_km};
    }
    const Vec3 satellite = ecef(sat, t);
    const GroundEcefCacheEntry& g = cached_ground_ecef(site);
    const Vec3 delta{
        satellite.x - g.ground.x,
        satellite.y - g.ground.y,
        satellite.z - g.ground.z,
    };
    const double range = vector_norm(delta);
    if (range == 0.0) {
        throw std::logic_error(
            "Geometry::ground_look: positive-altitude ground range cannot be zero");
    }
    const double cos_z = (delta.x * g.up.x + delta.y * g.up.y + delta.z * g.up.z)
                         / range;
    bool visible;
    if (cos_z > sin_min_elevation_ + 1.0e-12) {
        visible = true;
    } else if (cos_z < sin_min_elevation_ - 1.0e-12) {
        visible = false;
    } else {
        const double elevation_deg =
            std::asin(std::clamp(cos_z, -1.0, 1.0)) * 180.0 / std::numbers::pi;
        visible = elevation_deg > config_.min_elevation_deg;
    }
    return {visible, range};
}

double Geometry::isl_range_km(SatId from, SatId to, Time t) const {
    const Vec3 first = ecef(from, t);
    const Vec3 second = ecef(to, t);
    return vector_norm({second.x - first.x, second.y - first.y,
                        second.z - first.z});
}

double Geometry::isl_margin(SatId from, SatId to, Time t,
                             std::span<const Vec3> positions, double* range_km) const {
    if (ephemeris_) {
        // In external-table mode the caller's reciprocal Topology is the
        // authority on which links exist, so Walker seam policy is not applied.
        if (from.value == to.value) {
            return -infinity;
        }
    } else if (!isl_policy_enabled(config_, per_plane_, from, to)) {
        return -infinity;
    }
    const std::uint32_t first_plane = from.value / per_plane_;
    const std::uint32_t second_plane = to.value / per_plane_;
    const Vec3 first = positions.empty() ? ecef(from, t) : positions[from.value];
    const Vec3 second = positions.empty() ? ecef(to, t) : positions[to.value];
    const Vec3 delta{
        second.x - first.x,
        second.y - first.y,
        second.z - first.z,
    };
    const double range = vector_norm(delta);
    if (range_km != nullptr) {
        *range_km = range;
    }
    if (range == 0.0) {
        // The old reference rejects a zero range for two distinct
        // satellites. Represent that exact physical condition as the strict
        // predicate's false boundary (predicate iff margin > 0).
        return 0.0;
    }
    const double range_limit = first_plane == second_plane
                                   ? config_.max_isl_intra_km
                                   : config_.max_isl_inter_km;
    double margin = range_limit - range;

    if (config_.geometry_loss) {
        const double dot_ab = first.x * delta.x + first.y * delta.y
                              + first.z * delta.z;
        const double dot_ba = -(second.x * delta.x + second.y * delta.y
                                + second.z * delta.z);
        double closest_r = 0.0;
        if (dot_ab < 0.0 && dot_ba < 0.0) {
            const Vec3 cross{
                first.y * second.z - first.z * second.y,
                first.z * second.x - first.x * second.z,
                first.x * second.y - first.y * second.x,
            };
            closest_r = vector_norm(cross) / range;
        } else {
            closest_r = std::min(vector_norm(first), vector_norm(second));
        }
        margin = std::min(margin, closest_r
                                 - (earth_radius_km
                                    + config_.min_isl_clearance_km));
    }

    if (config_.polar_lat_threshold_deg < 90.0) {
        const double sin_threshold =
            std::sin(config_.polar_lat_threshold_deg
                     * std::numbers::pi / 180.0);
        if (ephemeris_) {
            const auto polar_margin = [sin_threshold](Vec3 position) {
                const double radius = vector_norm(position);
                return radius
                       * (sin_threshold - std::abs(position.z) / radius);
            };
            margin = std::min(margin, polar_margin(first));
            margin = std::min(margin, polar_margin(second));
        } else {
            const auto polar_margin = [this, sin_threshold](
                                          SatId satellite, Time time) {
                const Time at = time + config_.epoch_s;
                const std::uint32_t index = satellite.value % per_plane_;
                const double phase = 2.0 * std::numbers::pi
                                     * (static_cast<double>(index)
                                            / static_cast<double>(per_plane_)
                                        + at / period_s_);
                const double sin_latitude =
                    sin_inclination_ * std::sin(phase);
                return radius_km_ * (sin_threshold - std::abs(sin_latitude));
            };
            margin = std::min(margin, polar_margin(from, t));
            margin = std::min(margin, polar_margin(to, t));
        }
    }
    return margin;
}

bool Geometry::isl_available(SatId from, SatId to, Time t) const {
    if (from.value >= config_.satellites || to.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::isl_available satellite id out of range");
    }
    require_finite(t, "query time");
    return isl_margin(from, to, t) > 0.0;
}

std::optional<double> Geometry::available_isl_range(
    SatId from, SatId to, Time t) const {
    if (from.value >= config_.satellites || to.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::available_isl_range satellite id out of range");
    }
    require_finite(t, "query time");
    double range_km{};
    const double margin = isl_margin(from, to, t, {}, &range_km);
    if (std::isnan(margin)) {
        throw std::logic_error("ISL geometry query produced a NaN margin");
    }
    if (margin <= 0.0) {
        return std::nullopt;
    }
    return range_km;
}

std::optional<double> Geometry::available_isl_range(
    SatId from, SatId to, Time t, std::span<const Vec3> positions) const {
    if (from.value >= config_.satellites || to.value >= config_.satellites ||
        positions.size() < config_.satellites) {
        throw std::invalid_argument("ISL endpoints and position snapshot must cover the orbit");
    }
    require_finite(t, "query time");
    double range_km{};
    const double margin = isl_margin(from, to, t, positions, &range_km);
    if (std::isnan(margin)) {
        throw std::logic_error("ISL position snapshot produced a NaN margin");
    }
    if (margin <= 0.0) {
        return std::nullopt;
    }
    return range_km;
}

std::optional<Time> Geometry::next_gsl_change(
    SatId sat, GroundPoint site, Time t, Time limit) const {
    if (sat.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::next_gsl_change satellite id out of range");
    }

    double certified_bound = 1.0;
    bool provably_constant = false;
    if (ephemeris_) {
        // Angle between the line of sight and local up changes no faster than
        // ECEF endpoint speed divided by the certified minimum slant range.
        const double minimum_slant_km = radius_km_ - earth_radius_km;
        certified_bound =
            ephemeris_max_speed_km_s_ * 180.0
            / (std::numbers::pi * minimum_slant_km);
        provably_constant = ephemeris_max_speed_km_s_ == 0.0;
    } else {
        // A zenith pass at the current altitude bounds the elevation rate:
        // (r/h) * (orbital angular rate + Earth rotation), in degrees/s.
        const double orbital_rate = 2.0 * std::numbers::pi / period_s_;
        const double altitude_km = radius_km_ - earth_radius_km;
        const double elevation_rate_deg_s =
            (radius_km_ / altitude_km) * (orbital_rate + earth_rotation_rad_s)
            * 180.0 / std::numbers::pi;
        certified_bound = std::max(2.0, elevation_rate_deg_s);
        provably_constant = ground_range_is_provably_constant(config_, site);
    }
    return first_change(
        [this, sat, site](Time time) {
            return ground_look(sat, site, time).elevation_deg
                   - config_.min_elevation_deg;
        },
        t, limit, certified_bound, provably_constant);
}

std::optional<Time> Geometry::next_gsl_preference_change(
    SatId incumbent, SatId challenger, GroundPoint site,
    double hysteresis_deg, Time t, Time limit) const {
    if (incumbent.value >= config_.satellites
        || challenger.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::next_gsl_preference_change satellite id out of range");
    }
    require_finite(hysteresis_deg, "hysteresis_deg");

    double single_elevation_rate_deg_s = 0.0;
    bool provably_constant = false;
    if (ephemeris_) {
        const double minimum_slant_km = radius_km_ - earth_radius_km;
        single_elevation_rate_deg_s =
            ephemeris_max_speed_km_s_ * 180.0
            / (std::numbers::pi * minimum_slant_km);
        provably_constant =
            ephemeris_max_speed_km_s_ == 0.0
            || incumbent.value == challenger.value;
    } else {
        const double orbital_rate = 2.0 * std::numbers::pi / period_s_;
        const double altitude_km = radius_km_ - earth_radius_km;
        single_elevation_rate_deg_s =
            (radius_km_ / altitude_km) * (orbital_rate + earth_rotation_rad_s)
            * 180.0 / std::numbers::pi;
        provably_constant = gsl_preference_is_provably_constant(
            config_, per_plane_, incumbent, challenger, site);
    }
    // The difference of two elevation functions is no faster than the sum of
    // their individual Lipschitz bounds.
    double certified_bound = std::max(2.0, 2.0 * single_elevation_rate_deg_s);
    return first_change(
        [this, incumbent, challenger, site,
         hysteresis_deg](Time time) {
            const double incumbent_elevation =
                ground_look(incumbent, site, time).elevation_deg;
            const double challenger_elevation =
                ground_look(challenger, site, time).elevation_deg;
            // Preserve the declaration's comparison order and rounded
            // threshold exactly: challenger > incumbent + hysteresis.
            return challenger_elevation
                   - (incumbent_elevation + hysteresis_deg);
        },
        t, limit, certified_bound, provably_constant);
}

std::optional<Time> Geometry::next_isl_change(
    SatId from, SatId to, Time t, Time limit) const {
    if (from.value >= config_.satellites || to.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::next_isl_change satellite id out of range");
    }
    if (from.value == to.value) {
        return std::nullopt;
    }
    if (!ephemeris_
        && !isl_policy_enabled(config_, per_plane_, from, to)) {
        return std::nullopt;
    }

    double certified_bound = 1.0;
    bool provably_constant = false;
    if (ephemeris_) {
        // Range is 2-Lipschitz in its endpoint positions; clearance and polar
        // margins are no faster than the same endpoint speed budget.
        certified_bound =
            std::max(1.0, 2.0 * ephemeris_max_speed_km_s_);
        provably_constant = ephemeris_max_speed_km_s_ == 0.0;
    } else {
        const double inertial_speed =
            std::sqrt(gravitational_parameter_km3_s2 / radius_km_);
        const double endpoint_speed =
            inertial_speed + earth_rotation_rad_s * radius_km_;
        const double orbital_rate = 2.0 * std::numbers::pi / period_s_;
        // Relative range changes no faster than twice one endpoint speed.
        // Segment clearance is a distance to a moving segment, bounded by one
        // endpoint speed. Polar margin is
        // radius_km * (sin(threshold)-abs(sin(latitude))), so its conservative
        // speed bound is radius_km * orbital_rate in km/s. min(...) margins
        // inherit the largest component bound. Geometry-loss bypass is handled
        // inside isl_margin.
        certified_bound =
            std::max({1.0, 2.0 * endpoint_speed,
                      radius_km_ * orbital_rate});
        provably_constant = isl_availability_is_provably_constant(
            config_, per_plane_, from, to);
    }
    return first_change(
        [this, from, to](Time time) {
            return isl_margin(from, to, time);
        },
        t, limit, certified_bound, provably_constant);
}

std::optional<Time> Geometry::next_gsl_rate_crossing(
    SatId sat, GroundPoint site, double range_km, Time t, Time limit) const {
    if (sat.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::next_gsl_rate_crossing satellite id out of range");
    }
    require_finite_positive(range_km, "rate crossing range");
    double certified_bound = 1.0;
    bool provably_constant = false;
    if (ephemeris_) {
        certified_bound =
            std::max(1.0, ephemeris_max_speed_km_s_);
        provably_constant = ephemeris_max_speed_km_s_ == 0.0;
    } else {
        // Ground-range speed is bounded by inertial speed plus the largest
        // ECEF Earth-rotation contribution.
        const double inertial_speed =
            std::sqrt(gravitational_parameter_km3_s2 / radius_km_);
        certified_bound =
            inertial_speed + earth_rotation_rad_s * radius_km_;
        provably_constant = ground_range_is_provably_constant(config_, site);
    }
    return first_change(
        [this, sat, site, range_km](Time time) {
            return range_km - ground_look(sat, site, time).range_km;
        },
        t, limit, certified_bound, provably_constant);
}

std::optional<Time> Geometry::next_isl_rate_crossing(
    SatId from, SatId to, double range_km, Time t, Time limit) const {
    if (from.value >= config_.satellites || to.value >= config_.satellites) {
        throw std::out_of_range(
            "Geometry::next_isl_rate_crossing satellite id out of range");
    }
    require_finite_positive(range_km, "rate crossing range");
    if (from.value == to.value) {
        return std::nullopt;
    }
    double certified_bound = 1.0;
    bool provably_constant = false;
    if (ephemeris_) {
        // Two independently moving endpoints bound relative ISL range speed.
        certified_bound =
            std::max(1.0, 2.0 * ephemeris_max_speed_km_s_);
        provably_constant = ephemeris_max_speed_km_s_ == 0.0;
    } else {
        const double inertial_speed =
            std::sqrt(gravitational_parameter_km3_s2 / radius_km_);
        const double endpoint_speed =
            inertial_speed + earth_rotation_rad_s * radius_km_;
        certified_bound = std::max(1.0, 2.0 * endpoint_speed);
        provably_constant = isl_range_is_provably_constant(
            config_, per_plane_, from, to);
    }
    return first_change(
        [this, from, to, range_km](Time time) {
            return range_km - isl_range_km(from, to, time);
        },
        t, limit, certified_bound, provably_constant);
}

} // namespace leo_core
