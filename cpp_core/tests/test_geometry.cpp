#include "leo_core/geometry.hpp"
#include "leo_core/link_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace leo_core;

int failures = 0;

void require(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

void near(double actual, double expected, double tolerance,
          const std::string& message) {
    require(std::abs(actual - expected) <= tolerance,
            message + " actual=" + std::to_string(actual)
                + " expected=" + std::to_string(expected));
}

template<class Function>
void require_throws(Function&& function, const std::string& message) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    require(false, message);
}

template<class Function>
void require_throws_with(Function&& function, const std::string& expected,
                         const std::string& message) {
    try {
        function();
    } catch (const std::exception& error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                message + " actual=" + error.what());
        return;
    }
    require(false, message);
}

OrbitConfig base_orbit() {
    OrbitConfig config;
    config.satellites = 24;
    config.planes = 3;
    config.altitude_km = 550.0;
    config.inclination_deg = 53.0;
    config.min_elevation_deg = 5.0;
    config.max_isl_intra_km = 6000.0;
    config.max_isl_inter_km = 6000.0;
    config.polar_lat_threshold_deg = 90.0;
    config.walker = Walker::delta;
    config.geometry_loss = true;
    return config;
}

RfParams legacy_isl_rf() {
    return {
        26e9, 500e6, 10.0, 0.26, 0.26, 0.3, 2.0, 290.0, 10'000.0,
    };
}

void test_ephemeris_validation_and_stationary_gsl() {
    OrbitConfig config = base_orbit();
    config.satellites = 1;
    config.planes = 1;
    config.min_elevation_deg = 30.0;
    const double radius = earth_radius_km + 550.0;

    const EphemerisTable stationary{
        1.0,
        3,
        1,
        {{radius, 0.0, 0.0}, {radius, 0.0, 0.0}, {radius, 0.0, 0.0}},
    };
    const Geometry stationary_geometry(config, stationary);
    OrbitConfig below_horizon = config;
    below_horizon.min_elevation_deg = -1.0;
    require_throws_with([&] { (void)Geometry(below_horizon); },
                        "min_elevation_deg", "analytic geometry rejects a negative elevation mask");
    require_throws_with([&] { (void)Geometry(below_horizon, stationary); },
                        "min_elevation_deg", "external geometry rejects a negative elevation mask");
    require(!stationary_geometry.next_gsl_change(
                 SatId{0}, GroundPoint{0.0, 0.0}, 0.0, 2.0)
                 .has_value(),
            "zero-speed external ephemeris remains stationary");

    const double max_coordinate = std::numeric_limits<double>::max();
    // The endpoints are below a 30-degree mask while the midpoint is above it.
    // The removed 1 deg/s fallback sampled both endpoints and missed both roots.
    const EphemerisTable speed_overflow{
        1.0,
        3,
        1,
        {{radius, -max_coordinate, 0.0},
         {radius, 0.0, 0.0},
         {radius, max_coordinate, 0.0}},
    };
    require_throws_with(
        [&] { const Geometry probe(config, speed_overflow); (void)probe; },
        "ephemeris derived maximum speed",
        "non-finite derived ephemeris speed is rejected");

    const EphemerisTable radius_overflow{
        1.0,
        2,
        1,
        {{1e308, 0.0, 0.0}, {1e308, 1e154, 0.0}},
    };
    require_throws_with(
        [&] { const Geometry probe(config, radius_overflow); (void)probe; },
        "ephemeris derived minimum radius",
        "non-finite derived ephemeris minimum radius is rejected");

    const EphemerisTable tiny_dt_overflow{
        std::numeric_limits<double>::denorm_min(),
        2,
        1,
        {{radius, 0.0, 0.0}, {radius + 1.0, 0.0, 0.0}},
    };
    require_throws_with(
        [&] { const Geometry probe(config, tiny_dt_overflow); (void)probe; },
        "ephemeris derived maximum speed",
        "tiny finite dt cannot overflow derived ephemeris speed silently");

    const EphemerisTable duration_overflow{
        std::numeric_limits<double>::max(),
        3,
        1,
        {{radius, 0.0, 0.0}, {radius, 0.0, 0.0}, {radius, 0.0, 0.0}},
    };
    require_throws_with(
        [&] { const Geometry probe(config, duration_overflow); (void)probe; },
        "ephemeris duration must be finite",
        "oversized finite dt cannot overflow the ephemeris duration silently");
}

void test_ephemeris_rejects_overflowed_gsl_bound() {
    OrbitConfig config = base_orbit();
    config.satellites = 2;
    config.planes = 1;
    config.min_elevation_deg = 0.0;
    const double radius = earth_radius_km + 1e-9;
    const double dt = 1e-308;
    const EphemerisTable table{
        dt,
        2,
        2,
        {{radius, 0.0, 0.0},
         {radius, 0.0, 0.0},
         {radius, 1.0, 0.0},
         {radius, 1.0, 0.0}},
    };
    const Geometry geometry(config, table);
    const GroundPoint site{0.0, 0.0};

    require_throws_with(
        [&] { (void)geometry.next_gsl_change(SatId{0}, site, 0.0, dt); },
        "certified rate bound",
        "overflowed external GSL rate bound is rejected");
    require_throws_with(
        [&] {
            (void)geometry.next_gsl_preference_change(
                SatId{0}, SatId{1}, site, 0.0, 0.0, dt);
        },
        "certified rate bound",
        "overflowed external GSL preference rate bound is rejected");
}

void test_link_budget() {
    LinkConfig constant;
    constant.rate_model = RateModel::constant;
    constant.constant_bps = 1.25e6;
    const LinkBudget constant_budget(constant);
    near(constant_budget.rate_bps(1.0), 1.25e6, 0.0,
         "constant near rate");
    near(constant_budget.rate_bps(1e100), 1.25e6, 0.0,
         "constant far rate");
    require(constant_budget.thresholds_km().empty(),
            "constant model has no MCS boundaries");

    LinkConfig mcs;
    mcs.rate_model = RateModel::dvbs2x;
    mcs.rf = legacy_isl_rf();
    const LinkBudget mcs_budget(mcs);
    const auto thresholds = mcs_budget.thresholds_km();
    require(thresholds.size() == 46, "legacy table has 46 positive thresholds");
    require(std::is_sorted(thresholds.begin(), thresholds.end()),
            "MCS thresholds sorted ascending");
    require(std::adjacent_find(thresholds.begin(), thresholds.end())
                == thresholds.end(),
            "MCS thresholds strictly unique");
    require(mcs_budget.rate_bps(1e20) == 0.0,
            "sub-first-threshold SNR returns zero, not size_t underflow");
    require(mcs_budget.rate_bps(thresholds.front() * (1.0 + 1e-9))
                < mcs_budget.rate_bps(thresholds.front() * (1.0 - 1e-9)),
            "near threshold loses modulation with distance");
    require_throws([&] { (void)mcs_budget.rate_bps(0.0); },
                   "zero MCS distance is rejected");

    LinkConfig floored = mcs;
    floored.rf.min_rate_bps = 1e20;
    const LinkBudget floored_budget(floored);
    require(floored_budget.thresholds_km().empty(),
            "floor above every modulation yields no physical boundaries");
    require(floored_budget.rate_bps(100.0) == 0.0,
            "configured floor above all capacities yields exactly zero");
}

void test_walker_shapes() {
    OrbitConfig delta = base_orbit();
    OrbitConfig star = delta;
    star.walker = Walker::star;
    const Geometry delta_geometry(delta);
    const Geometry star_geometry(star);
    const Vec3 delta_plane = delta_geometry.ecef(SatId{8}, 0.0);
    const Vec3 star_plane = star_geometry.ecef(SatId{8}, 0.0);
    require(std::hypot(delta_plane.x - star_plane.x,
                       delta_plane.y - star_plane.y) > 1.0,
            "Star RAAN spacing differs materially from Delta");
    for (std::uint32_t satellite = 0; satellite < star.satellites;
         ++satellite) {
        const Vec3 position = star_geometry.ecef(SatId{satellite}, 1234.5);
        near(std::sqrt(position.x * position.x + position.y * position.y
                       + position.z * position.z),
             earth_radius_km + star.altitude_km, 2e-11,
             "Star ECEF radius");
    }
}

std::vector<std::pair<Time, bool>> scan_visibility(
    const Geometry& geometry, SatId sat, GroundPoint site, Time start,
    Time stop, Time step) {
    std::vector<std::pair<Time, bool>> result;
    for (Time t = start; t <= stop + step * 0.25; t += step) {
        result.emplace_back(t, geometry.ground_look(sat, site, t).visible);
    }
    return result;
}

template<class Predicate>
std::vector<std::pair<Time, bool>> scan_predicate(
    Predicate predicate, Time start, Time stop, Time step) {
    std::vector<std::pair<Time, bool>> result;
    for (Time t = start; t <= stop + step * 0.25; t += step) {
        result.emplace_back(t, predicate(t));
    }
    return result;
}

template<class Search>
void require_two_direction_transitions(
    const std::vector<std::pair<Time, bool>>& scan, Search&& search,
    const std::string& label) {
    std::size_t found = 0;
    for (std::size_t i = 1; i < scan.size() && found < 2; ++i) {
        if (scan[i - 1].second == scan[i].second) {
            continue;
        }
        const auto transition = search(scan[i - 1].first, scan[i].first);
        require(transition.has_value(), label + " reports a scanned transition");
        if (transition) {
            require(*transition >= scan[i - 1].first
                        && *transition <= scan[i].first,
                    label + " transition lies inside the bracketing interval");
            const bool left =
                scan[i - 1].second;
            const bool right =
                scan[i].second;
            require(left != right, label + " direction is observable");
        }
        ++found;
    }
    require(found == 2, label + " exercises both directions (found="
                                   + std::to_string(found) + ")");
}

void test_ground_changes() {
    const OrbitConfig config = base_orbit();
    const Geometry geometry(config);
    const GroundPoint site = geometry.subpoint(SatId{5}, 1000.0);
    const auto scan = scan_visibility(geometry, SatId{5}, site, 0.0, 3000.0, 1.0);
    require_two_direction_transitions(
        scan,
        [&](Time from, Time to) {
            return geometry.next_gsl_change(SatId{5}, site, from, to);
        },
        "ground visibility");

    std::size_t first_transition = 0;
    for (std::size_t i = 1; i < scan.size(); ++i) {
        if (scan[i - 1].second != scan[i].second) {
            first_transition = i;
            break;
        }
    }
    require(first_transition != 0, "ground pass exists");
    if (first_transition > 1) {
        require(!geometry.next_gsl_change(SatId{5}, site, 0.0,
                                           scan[first_transition - 1].first
                                               * 0.5),
                "ground no-change interval is certified null");
    }

    const auto range_crossing = scan_predicate(
        [&](Time t) { return geometry.ground_look(SatId{5}, site, t).range_km < 3000.0; },
        0.0, 3000.0, 1.0);
    require_two_direction_transitions(
        range_crossing,
        [&](Time from, Time to) {
            return geometry.next_gsl_rate_crossing(SatId{5}, site, 3000.0,
                                                    from, to);
        },
        "ground rate");
}

void test_gsl_preference_changes() {
    OrbitConfig config;
    config.satellites = 8;
    config.planes = 1;
    config.altitude_km = 550.0;
    config.inclination_deg = 0.0;
    config.min_elevation_deg = 0.0;
    config.polar_lat_threshold_deg = 90.0;
    config.max_isl_intra_km = 20'000.0;
    config.max_isl_inter_km = 20'000.0;
    config.geometry_loss = false;
    const Geometry geometry(config);
    const GroundPoint site{0.0, 22.6};
    constexpr Time limit = 3.0;

    const auto elevation = [&](SatId sat, Time time) {
        return geometry.ground_look(sat, site, time).elevation_deg;
    };
    const auto preferred = [&](SatId incumbent, SatId challenger,
                               double hysteresis_deg, Time time) {
        return elevation(challenger, time)
               > elevation(incumbent, time) + hysteresis_deg;
    };

    for (Time time = 0.0; time < limit; time += 0.125) {
        require(geometry.ground_look(SatId{0}, site, time).visible
                    && geometry.ground_look(SatId{1}, site, time).visible,
                "preference fixture keeps both satellites visible");
    }
    require(geometry.ground_look(SatId{0}, site, limit).visible
                && geometry.ground_look(SatId{1}, site, limit).visible,
            "preference fixture remains visible at the search limit");

    constexpr double hysteresis_deg = 0.05;
    require(!preferred(SatId{1}, SatId{0}, hysteresis_deg, 0.0),
            "preference fixture starts with satellite 1 ahead");
    require(preferred(SatId{1}, SatId{0}, hysteresis_deg, limit),
            "satellite 0 clears the positive hysteresis by the limit");
    const auto rising = geometry.next_gsl_preference_change(
        SatId{1}, SatId{0}, site, hysteresis_deg, 0.0, limit);
    require(rising.has_value(),
            "positive-hysteresis preference rise is reported");
    if (rising) {
        require(*rising > 0.0 && *rising <= limit,
                "preference rise lies in the requested interval");
        require(preferred(SatId{1}, SatId{0}, hysteresis_deg, *rising),
                "preference rise crosses the strict rounded comparison");
    }

    require(preferred(SatId{0}, SatId{1}, hysteresis_deg, 0.0),
            "reversed preference fixture starts with satellite 1 ahead");
    require(!preferred(SatId{0}, SatId{1}, hysteresis_deg, limit),
            "reversed preference fixture loses satellite 1 by the limit");
    const auto falling = geometry.next_gsl_preference_change(
        SatId{0}, SatId{1}, site, hysteresis_deg, 0.0, limit);
    require(falling.has_value(),
            "reversed-direction preference change is reported");
    if (falling) {
        require(*falling > 0.0 && *falling <= limit,
                "reversed preference change lies in the requested interval");
        require(!preferred(SatId{0}, SatId{1}, hysteresis_deg, *falling),
                "reversed preference change clears the strict comparison");
    }

    require(!geometry.next_gsl_preference_change(
                 SatId{1}, SatId{0}, site, 0.25, 0.0, limit),
            "positive hysteresis above the fixture gain certifies no crossing");

    const double incumbent_elevation = elevation(SatId{1}, limit);
    const double challenger_elevation = elevation(SatId{0}, limit);
    const double equality_hysteresis =
        challenger_elevation - incumbent_elevation;
    require(challenger_elevation
                == incumbent_elevation + equality_hysteresis,
            "rounded equality fixture is exact in binary64");
    require(!preferred(SatId{1}, SatId{0}, equality_hysteresis, limit),
            "strict comparison treats rounded equality as false");
    const auto after_equality = geometry.next_gsl_preference_change(
        SatId{1}, SatId{0}, site, equality_hysteresis, limit, limit + 1.0);
    require(after_equality.has_value(),
            "rounded equality is not mistaken for a stationary tie");
    if (after_equality) {
        require(*after_equality > limit && *after_equality <= limit + 1e-7,
                "rounded-equality departure respects local time resolution");
    }

    require(!geometry.next_gsl_preference_change(
                 SatId{0}, SatId{0}, site, hysteresis_deg, 0.0, limit),
            "same-satellite preference is provably constant");
    const GroundPoint pole{90.0, 0.0};
    require(!geometry.next_gsl_preference_change(
                 SatId{0}, SatId{1}, pole, 0.0, 0.0, limit),
            "equatorial polar-site elevations are provably tied");
}

void test_polar_gsl_preference_tie() {
    OrbitConfig config;
    config.inclination_deg = 86.4;
    config.walker = Walker::star;
    config.min_elevation_deg = 10.0;
    const Geometry geometry(config);
    const std::uint32_t per_plane = config.satellites / config.planes;
    require(SatId{3}.value % per_plane == SatId{14}.value % per_plane,
            "polar tie fixture shares an along-track index");

    for (const GroundPoint pole : {GroundPoint{90.0, 0.0},
                                   GroundPoint{-90.0, 0.0}}) {
        for (const Time time : {0.0, 1.0, 3.0, 8.0, 60.0}) {
            const GroundLook first = geometry.ground_look(SatId{3}, pole, time);
            const GroundLook second = geometry.ground_look(SatId{14}, pole, time);
            require(first.range_km == second.range_km,
                    "same-index polar range is exactly RAAN invariant");
            require(first.elevation_deg == second.elevation_deg,
                    "same-index polar elevation is exactly RAAN invariant");
            require(first.cos_z == second.cos_z,
                    "same-index polar cos_z is exactly RAAN invariant");
            require(first.visible == second.visible,
                    "same-index polar visibility is exactly RAAN invariant");
        }
        require(!geometry.next_gsl_preference_change(
                     SatId{3}, SatId{14}, pole, 0.0, 0.0, 60.0),
                "same-index Walker Star polar preference is constant");
        require(!geometry.next_gsl_preference_change(
                     SatId{14}, SatId{3}, pole, 0.0, 0.0, 60.0),
                "reversed same-index Walker Star polar preference is constant");
    }

    const GroundPoint near_pole{std::nextafter(90.0, 0.0), 0.0};
    const GroundLook near_first =
        geometry.ground_look(SatId{3}, near_pole, 1.0);
    const GroundLook near_second =
        geometry.ground_look(SatId{14}, near_pole, 1.0);
    require(near_first.range_km != near_second.range_km
                || near_first.cos_z != near_second.cos_z,
            "near-pole geometry remains on the ordinary ECEF path");
}

void test_isl_policy_and_rate() {
    OrbitConfig config = base_orbit();
    config.satellites = 4;
    config.planes = 2;
    config.polar_lat_threshold_deg = 90.0;
    config.geometry_loss = false;
    config.max_isl_intra_km = 10'000.0;
    config.max_isl_inter_km = 15'000.0;
    Geometry geometry(config);
    require(!geometry.isl_available(SatId{0}, SatId{1}, 0.0),
            "intra limit independently rejects a long same-plane link");
    require(geometry.isl_available(SatId{0}, SatId{2}, 0.0),
            "inter limit remains viable for the cross-plane link");
    config.max_isl_intra_km = 20'000.0;
    config.max_isl_inter_km = 9'000.0;
    geometry = Geometry(config);
    require(geometry.isl_available(SatId{0}, SatId{1}, 0.0),
            "intra limit independently accepts a long same-plane link");
    require(!geometry.isl_available(SatId{0}, SatId{2}, 0.0),
            "inter limit independently rejects a viable same-time link");

    OrbitConfig seam_config = base_orbit();
    seam_config.satellites = 8;
    seam_config.planes = 4;
    seam_config.geometry_loss = false;
    seam_config.max_isl_intra_km = 1e6;
    seam_config.max_isl_inter_km = 1e6;
    seam_config.cross_seam_isl = false;
    Geometry seam(seam_config);
    require(seam.isl_available(SatId{0}, SatId{2}, 0.0),
            "non-seam adjacent planes remain available with seam disabled");
    require(!seam.isl_available(SatId{0}, SatId{6}, 0.0),
            "plane zero to last plane is disabled as the seam");
    require(seam.isl_available(SatId{4}, SatId{6}, 0.0),
            "last-to-penultimate plane is not the seam");

    OrbitConfig pass = base_orbit();
    pass.satellites = 6;
    pass.planes = 2;
    pass.geometry_loss = false;
    pass.max_isl_intra_km = 20'000.0;
    pass.max_isl_inter_km = 20'000.0;
    Geometry isl(pass);
    double minimum_range = std::numeric_limits<double>::infinity();
    double maximum_range = 0.0;
    for (Time time = 0.0; time <= 7000.0; time += 1.0) {
        const double range = isl.isl_range_km(SatId{0}, SatId{3}, time);
        minimum_range = std::min(minimum_range, range);
        maximum_range = std::max(maximum_range, range);
    }
    const double target = (minimum_range + maximum_range) / 2.0;
    const auto range = scan_predicate(
        [&](Time t) { return isl.isl_range_km(SatId{0}, SatId{3}, t) < target; },
        0.0, 7000.0, 1.0);
    require_two_direction_transitions(
        range,
        [&](Time from, Time to) {
            return isl.next_isl_rate_crossing(SatId{0}, SatId{3}, target,
                                               from, to);
        },
        "ISL rate");

    OrbitConfig occultation = pass;
    occultation.geometry_loss = true;
    Geometry occulted(occultation);
    const auto availability = scan_predicate(
        [&](Time t) { return occulted.isl_available(SatId{0}, SatId{4}, t); },
        0.0, 12'000.0, 1.0);
    require_two_direction_transitions(
        availability,
        [&](Time from, Time to) {
            return occulted.next_isl_change(SatId{0}, SatId{4}, from, to);
        },
        "ISL availability");

}

void test_polar_changes() {
    OrbitConfig config;
    config.satellites = 4;
    config.planes = 2;
    config.altitude_km = 550.0;
    config.inclination_deg = 60.0;
    config.min_elevation_deg = 5.0;
    config.polar_lat_threshold_deg = 40.0;
    config.max_isl_intra_km = 20'000.0;
    config.max_isl_inter_km = 20'000.0;
    config.geometry_loss = false;
    config.walker = Walker::star;
    const Geometry geometry(config);
    const auto scan = scan_predicate(
        [&](Time t) { return geometry.isl_available(SatId{0}, SatId{1}, t); },
        0.0, 6000.0, 1.0);
    require_two_direction_transitions(
        scan,
        [&](Time from, Time to) {
            return geometry.next_isl_change(SatId{0}, SatId{1}, from, to);
        },
        "polar ISL");
}

void test_rounded_zero_threshold_origin() {
    OrbitConfig config;
    config.satellites = 1;
    config.planes = 1;
    config.altitude_km = 550.0;
    config.inclination_deg = 0.0;
    config.polar_lat_threshold_deg = 90.0;
    config.max_isl_intra_km = 6000.0;
    config.max_isl_inter_km = 6000.0;
    const GroundPoint site{0.0, 0.0};
    const double radius = earth_radius_km + config.altitude_km;
    const double orbital_rate =
        std::sqrt(398'600.4418 / (radius * radius * radius));
    const Time threshold_origin =
        2.0 * 3.14159265358979323846
            / (orbital_rate - 7.2921159e-5)
        - 1.0;

    Geometry probe(config);
    config.min_elevation_deg =
        probe.ground_look(SatId{0}, site, threshold_origin).elevation_deg;
    const Geometry geometry(config);
    require(!geometry.ground_look(SatId{0}, site, threshold_origin).visible,
            "rounded threshold origin starts strictly invisible");
    require(geometry.ground_look(SatId{0}, site, threshold_origin + 1.0).visible,
            "rounded threshold origin becomes visible one second later");
    const auto transition = geometry.next_gsl_change(
        SatId{0}, site, threshold_origin, threshold_origin + 1.0);
    require(transition.has_value(),
            "rounded zero threshold origin is not a stationary plateau");
    if (transition) {
        require(*transition > threshold_origin
                    && *transition <= threshold_origin + 1e-7,
                "rounded zero threshold transition respects local resolution");
    }

    config.inclination_deg = 0.0;
    config.min_elevation_deg = 0.0;
    const Geometry polar_site_geometry(config);
    const GroundPoint pole{90.0, 0.0};
    require(!polar_site_geometry.next_gsl_change(
                 SatId{0}, pole, 0.0, 100.0).has_value(),
            "analytically constant equatorial polar-site link has no change");
}

void test_constant_geometry_zero_margin() {
    OrbitConfig config;
    config.satellites = 2;
    config.planes = 1;
    config.altitude_km = 550.0;
    config.inclination_deg = 53.0;
    config.polar_lat_threshold_deg = 90.0;
    config.max_isl_intra_km = 20'000.0;
    config.max_isl_inter_km = 20'000.0;
    config.geometry_loss = false;
    const Geometry geometry(config);
    const double range = geometry.isl_range_km(SatId{0}, SatId{1}, 0.0);
    require(!geometry.next_isl_rate_crossing(SatId{0}, SatId{1}, range,
                                              0.0, 100.0).has_value(),
            "constant geometry exactly at a range threshold has no change");
    require(!geometry.next_isl_rate_crossing(SatId{0}, SatId{1}, range + 1.0,
                                              0.0, 100.0).has_value(),
            "constant geometry away from a range threshold has no change");
    require(!geometry.next_isl_change(SatId{0}, SatId{1}, 0.0, 100.0)
                 .has_value(),
            "constant constant-availability geometry has no time transition");

    OrbitConfig equatorial;
    equatorial.satellites = 4;
    equatorial.planes = 2;
    equatorial.altitude_km = 550.0;
    equatorial.inclination_deg = 0.0;
    equatorial.polar_lat_threshold_deg = 90.0;
    equatorial.max_isl_intra_km = 20'000.0;
    equatorial.max_isl_inter_km = 20'000.0;
    equatorial.geometry_loss = false;
    const Geometry collocated(equatorial);
    const Vec3 first = collocated.ecef(SatId{0}, 0.0);
    const Vec3 symmetric = collocated.ecef(SatId{3}, 0.0);
    near(first.x, symmetric.x, 0.0, "collocated equatorial x");
    near(first.y, symmetric.y, 0.0, "collocated equatorial y");
    near(first.z, symmetric.z, 0.0, "collocated equatorial z");
    require(collocated.isl_range_km(SatId{0}, SatId{3}, 0.0) == 0.0,
            "distinct collocated equatorial range is exactly zero");
    require(!collocated.isl_available(SatId{0}, SatId{3}, 0.0),
            "distinct zero-range ISL is physically unavailable");
    require(!collocated.next_isl_change(SatId{0}, SatId{3}, 0.0, 100.0)
                 .has_value(),
            "stationary collocated link has no availability transition");
    require(!collocated.next_isl_rate_crossing(
                 SatId{0}, SatId{3}, 6000.0, 0.0, 100.0)
                 .has_value(),
            "stationary collocated link has no rate transition");
    const double antipodal_range =
        collocated.isl_range_km(SatId{0}, SatId{2}, 0.0);
    near(collocated.isl_range_km(SatId{0}, SatId{2}, 1234.5),
         antipodal_range, 2e-11, "equatorial cross-plane range is constant");
    require(!collocated.next_isl_rate_crossing(
                 SatId{0}, SatId{2}, antipodal_range, 0.0, 100.0)
                 .has_value(),
            "general equatorial range constancy covers arbitrary RAAN/index");
}

void test_shared_snapshot_matches_individual_geometry() {
    OrbitConfig config = base_orbit();
    config.inclination_deg = 87.0;
    config.polar_lat_threshold_deg = 70.0;
    config.cross_seam_isl = false;
    const Geometry geometry(config);
    std::vector<Vec3> positions(config.satellites);
    for (Time at : {0.0, 135.25, 2500.0}) {
        geometry.positions(at, positions);
        for (std::uint32_t index = 0; index < config.satellites; ++index) {
            const SatId sat{index};
            for (GroundPoint site : {GroundPoint{12.0, -73.0}, GroundPoint{-90.0, 0.0}}) {
                const GroundLook individual = geometry.ground_look(sat, site, at);
                const GroundLook snapshot = geometry.ground_look(sat, site, at, positions[index]);
                require(snapshot.range_km == individual.range_km &&
                            snapshot.cos_z == individual.cos_z &&
                            snapshot.visible == individual.visible,
                        "snapshot ground look must match the individual query");
            }
            for (std::uint32_t peer = 0; peer < config.satellites; ++peer) {
                const auto range = geometry.available_isl_range(sat, SatId{peer}, at, positions);
                require(range.has_value() == geometry.isl_available(sat, SatId{peer}, at),
                        "snapshot must preserve ISL availability");
                if (range) {
                    require(*range == geometry.isl_range_km(sat, SatId{peer}, at),
                            "snapshot must preserve ISL range");
                }
            }
        }
    }
}

} // namespace

int main() {
    try {
        test_link_budget();
        test_walker_shapes();
        test_ephemeris_validation_and_stationary_gsl();
        test_ephemeris_rejects_overflowed_gsl_bound();
        test_ground_changes();
        test_gsl_preference_changes();
        test_polar_gsl_preference_tie();
        test_isl_policy_and_rate();
        test_polar_changes();
        test_rounded_zero_threshold_origin();
        test_constant_geometry_zero_margin();
        test_shared_snapshot_matches_individual_geometry();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    if (failures != 0) {
        std::cerr << failures << " geometry test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "geometry/link-budget candidate tests passed\n";
    return EXIT_SUCCESS;
}
