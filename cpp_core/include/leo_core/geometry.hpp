#pragma once

#include "leo_core/types.hpp"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace leo_core {

// Row-major [step, satellite] samples at t = step * dt_s, in ECEF km.
// The [0, (steps - 1) * dt_s] domain is closed. No extrapolation.
struct EphemerisTable {
    Time dt_s;
    std::uint32_t steps, satellites;
    std::vector<Vec3> ecef_km;
};

class Geometry {
public:
    explicit Geometry(OrbitConfig config);
    Geometry(OrbitConfig config, EphemerisTable ephemeris);

    // Circular Walker orbits. RAAN spans 360° (Delta) or 180° (Star);
    // planes share the same along-track phase. IDs are plane-major.
    [[nodiscard]] Vec3 ecef(SatId sat, Time t) const;
    [[nodiscard]] GroundPoint subpoint(SatId sat, Time t) const;
    void positions(Time t, std::span<Vec3> output) const;
    // Inertial axes coincide with ECEF at simulation epoch zero.
    [[nodiscard]] std::vector<Vec3> eci_positions(Time t) const;

    [[nodiscard]] GroundLook ground_look(SatId sat, GroundPoint site, Time t) const;
    // The supplied position is the satellite's ECEF sample at t.
    [[nodiscard]] GroundLook ground_look(SatId sat, GroundPoint site, Time t,
                                         const Vec3& position) const;
    // Fast visibility + slant range query: skips std::asin away from the
    // exact min_elevation_deg boundary while remaining bit-for-bit identical.
    [[nodiscard]] std::pair<bool, double> ground_visible_and_range(
        SatId sat, GroundPoint site, Time t) const;
    [[nodiscard]] double isl_range_km(SatId from, SatId to, Time t) const;
    // Strict positive clearance/range margins, no self links. Turning off
    // geometry_loss bypasses Earth occultation only; range and policy still apply.
    [[nodiscard]] bool isl_available(SatId from, SatId to, Time t) const;
    // Returns the exact ISL slant range when the link is available at t,
    // computing availability and range in a single geometry evaluation.
    [[nodiscard]] std::optional<double> available_isl_range(
        SatId from, SatId to, Time t) const;
    // Uses one constellation-wide ECEF snapshot at t and returns the same
    // range and availability as the individual queries.
    [[nodiscard]] std::optional<double> available_isl_range(
        SatId from, SatId to, Time t, std::span<const Vec3> positions) const;

    // First sign change of the corresponding strict availability predicate
    // in (t, limit], localized to 1e-7 s or adjacent doubles. No change is nullopt.
    [[nodiscard]] std::optional<Time> next_gsl_change(
        SatId sat, GroundPoint site, Time t, Time limit) const;
    // First transition of challenger elevation > incumbent elevation + hysteresis
    // in (t, limit], localized to 1e-7 s or adjacent doubles. Visibility is
    // scheduled separately; callers bound the search by the next physical
    // change that can alter the set of eligible candidates. Equal elevation
    // alone retains a still-eligible incumbent when hysteresis is zero.
    [[nodiscard]] std::optional<Time> next_gsl_preference_change(
        SatId incumbent, SatId challenger, GroundPoint site, double hysteresis_deg,
        Time t, Time limit) const;
    [[nodiscard]] std::optional<Time> next_isl_change(
        SatId from, SatId to, Time t, Time limit) const;
    [[nodiscard]] std::optional<Time> next_gsl_rate_crossing(
        SatId sat, GroundPoint site, double range_km, Time t, Time limit) const;
    [[nodiscard]] std::optional<Time> next_isl_rate_crossing(
        SatId from, SatId to, double range_km, Time t, Time limit) const;

private:
    [[nodiscard]] GroundLook ground_look_at(
        SatId sat, GroundPoint site, Time t, const Vec3* position) const;
    [[nodiscard]] double isl_margin(
        SatId from, SatId to, Time t, std::span<const Vec3> positions = {},
        double* range_km = nullptr) const;
    struct GroundEcefCacheEntry {
        double lat_deg{};
        double lon_deg{};
        Vec3 ground{};
        Vec3 up{};
        bool valid{};
    };
    [[nodiscard]] const GroundEcefCacheEntry& cached_ground_ecef(
        GroundPoint site) const;
    OrbitConfig config_;
    std::shared_ptr<const EphemerisTable> ephemeris_;
    double ephemeris_max_speed_km_s_{};
    std::uint32_t per_plane_;
    double radius_km_, period_s_, sin_inclination_, cos_inclination_;
    double sin_min_elevation_{};
    mutable std::vector<Time> ecef_cache_t_;
    mutable std::vector<Vec3> ecef_cache_pos_;
    mutable std::array<GroundEcefCacheEntry, 128> ground_ecef_cache_{};
};

} // namespace leo_core
