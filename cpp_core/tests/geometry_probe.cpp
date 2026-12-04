#include "leo_core/geometry.hpp"
#include "leo_core/link_budget.hpp"

#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace leo_core;

template<class... Fields>
void read(std::istream& input, Fields&... fields) {
    if (!(input >> ... >> fields)) {
        throw std::runtime_error("incomplete G1 input");
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout << std::setprecision(17);
    std::size_t cases, samples, rf_cases, ranges;
    read(std::cin, cases, samples, rf_cases, ranges);
    std::vector<Geometry> geometries;
    geometries.reserve(cases);
    for (std::size_t i = 0; i < cases; ++i) {
        OrbitConfig cfg;
        read(std::cin, cfg.satellites, cfg.planes, cfg.altitude_km, cfg.inclination_deg,
             cfg.min_elevation_deg, cfg.max_isl_intra_km, cfg.epoch_s);
        cfg.max_isl_inter_km = cfg.max_isl_intra_km;
        geometries.emplace_back(cfg);
    }
    for (std::size_t i = 0; i < samples; ++i) {
        std::size_t config;
        SatId sat, other;
        GroundPoint site;
        double t;
        read(std::cin, config, sat.value, other.value, t, site.lat_deg, site.lon_deg);
        const auto& geom = geometries.at(config);
        const auto p = geom.ecef(sat, t);
        const auto look = geom.ground_look(sat, site, t);
        std::cout << p.x << ' ' << p.y << ' ' << p.z << ' ' << look.elevation_deg << ' '
                  << look.cos_z << ' ' << look.range_km << ' '
                  << geom.isl_range_km(sat, other, t) << ' '
                  << look.visible << ' ' << geom.isl_available(sat, other, t) << '\n';
    }
    for (std::size_t row = 0; row < rf_cases; ++row) {
        LinkConfig cfg;
        cfg.rate_model = RateModel::dvbs2x;
        auto& rf = cfg.rf;
        read(std::cin, rf.frequency_hz, rf.bandwidth_hz, rf.max_ptx_w,
             rf.antenna_diameter_tx_m, rf.antenna_diameter_rx_m, rf.pointing_loss_db,
             rf.noise_figure_db, rf.noise_temperature_k, rf.min_rate_bps);
        const LinkBudget budget(cfg);
        for (std::size_t i = 0; i < ranges; ++i) {
            double distance;
            read(std::cin, distance);
            std::cout << budget.rate_bps(distance) << '\n';
        }
    }
}
