#include "leo_core/geometry.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using namespace leo_core;

int failures = 0;

void require(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

OrbitConfig clearance_config(double min_clearance_km) {
    OrbitConfig config;
    config.satellites = 2;
    config.planes = 1;
    config.altitude_km = 550.0;
    config.inclination_deg = 53.0;
    config.min_elevation_deg = 5.0;
    config.max_isl_intra_km = 6000.0;
    config.max_isl_inter_km = 6000.0;
    config.polar_lat_threshold_deg = 90.0;
    config.geometry_loss = true;
    config.min_isl_clearance_km = min_clearance_km;
    return config;
}

EphemerisTable horizontal_link_table(double closest_altitude_km) {
    const double radius = earth_radius_km + closest_altitude_km;
    constexpr double half_span_km = 100.0;
    const Vec3 first{radius, -half_span_km, 0.0};
    const Vec3 second{radius, half_span_km, 0.0};
    return EphemerisTable{
        1.0,
        2,
        2,
        {first, second, first, second},
    };
}

void require_availability(double closest_altitude_km, double clearance_km,
                          bool expected, const std::string& label) {
    const OrbitConfig config = clearance_config(clearance_km);
    const EphemerisTable table = horizontal_link_table(closest_altitude_km);
    const Geometry geometry(config, table);
    require(geometry.isl_available(SatId{0}, SatId{1}, 0.0) == expected,
            label);
}

} // namespace

int main() {
    try {
        // Default-constructed OrbitConfig has min_isl_clearance_km == 0.0.
        OrbitConfig default_cfg;
        require(default_cfg.min_isl_clearance_km == 0.0,
                "default-constructed min_isl_clearance_km is zero");
        require_availability(99.9, 0.0, true,
                             "default clearance accepts 99.9 km limb altitude");
        require_availability(0.1, 0.0, true,
                             "default clearance accepts a low Earth-limb link");

        require_availability(99.9, 100.0, false,
                             "99.9 km limb altitude is below 100 km clearance");
        require_availability(100.0, 100.0, false,
                             "100.0 km limb altitude has zero margin and is unavailable");
        require_availability(100.1, 100.0, true,
                             "100.1 km limb altitude clears the 100 km clearance");

        // NaN and negative clearance must be rejected at Geometry construction.
        for (double bad : {std::numeric_limits<double>::quiet_NaN(), -1.0,
                           std::numeric_limits<double>::infinity()}) {
            bool threw = false;
            try {
                const Geometry g(clearance_config(bad), horizontal_link_table(200.0));
                (void)g;
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            require(threw, "Geometry rejects invalid min_isl_clearance_km");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    if (failures != 0) {
        std::cerr << failures << " orbital clearance test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "orbital clearance tests passed\n";
    return EXIT_SUCCESS;
}
