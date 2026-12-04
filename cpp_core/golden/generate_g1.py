"""Export the old Python geometry and MCS reference for G1.

Run from the platform root with python -m cpp_core.golden.generate_g1.
"""
import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np

from CODE.leo_sim.link_budget import (
    LEGACY_DOWNLINK_RF,
    LEGACY_ISL_RF,
    LEGACY_UPLINK_RF,
    RFParams,
    mcs_rate_bps,
    mcs_rate_threshold_ranges_km,
)
from CODE.leo_sim.model import Constellation


def generate(out: Path, samples: int, seed: int) -> None:
    rng = np.random.Generator(np.random.PCG64(seed))
    # Columns follow the Constellation constructor, including epoch.
    cases = np.array([
        (24, 3, 300, 30, 25, 6000, 0),
        (66, 6, 550, 53, 10, 6000, 0),
        (66, 6, 780, 86.4, 10, 5000, 120),
        (1584, 72, 550, 53, 25, 3500, 7200),
    ], dtype=np.float64)
    models = [Constellation(int(n), int(p), h, i, el, limit, epoch)
              for n, p, h, i, el, limit, epoch in cases]
    config = rng.integers(len(models), size=samples, dtype=np.int16)
    sat = rng.integers(cases[config, 0].astype(np.int16), dtype=np.int16)
    other = rng.integers(cases[config, 0].astype(np.int16), dtype=np.int16)
    t = rng.uniform(0, 86400, samples)
    ground = np.column_stack((rng.uniform(-90, 90, samples),
                              rng.uniform(-180, 180, samples)))
    # Force high-elevation and self-ISL cases alongside arbitrary links.
    for i in range(0, samples, 8):
        ground[i, :] = models[config[i]].subpoint(int(sat[i]), t[i])[:2]
    other[::16] = sat[::16]
    ecef = np.empty((samples, 3))
    elevation = np.empty(samples)
    gsl = np.empty(samples)
    isl = np.empty(samples)
    visible = np.empty(samples, dtype=np.bool_)
    available = np.empty(samples, dtype=np.bool_)
    for i, (index, a, b, time_s, (lat, lon)) in enumerate(
        zip(config, sat, other, t, ground)
    ):
        model = models[index]
        a, b = int(a), int(b)
        ecef[i] = model.ecef(a, time_s)
        elevation[i] = model.elevation_deg(a, lat, lon, time_s)
        gsl[i] = model.slant_range_km(a, lat, lon, time_s)
        isl[i] = model.isl_range_km(a, b, time_s)
        visible[i] = model.ground_visible(a, lat, lon, time_s)
        available[i] = model.isl_available(a, b, time_s)

    rf_cases = (LEGACY_ISL_RF, LEGACY_UPLINK_RF, LEGACY_DOWNLINK_RF)
    rf_names = [field.name for field in fields(RFParams)]
    rf_parameters = [[getattr(rf, name) for name in rf_names] for rf in rf_cases]
    distances = rng.uniform(100, 12000, samples)
    # Probe both sides of each threshold with finite relative separation.
    boundaries = np.array([
        mcs_rate_threshold_ranges_km(rf) for rf in rf_cases
    ])
    probes = (boundaries[:, :, None] * np.array([1 - 1e-9, 1 + 1e-9])).reshape(3, -1)
    mcs_probes = np.column_stack((np.broadcast_to(distances, (3, samples)), probes))
    mcs_rates = [[mcs_rate_bps(distance, rf) for distance in row]
                 for rf, row in zip(rf_cases, mcs_probes)]
    with out.open("xb") as stream:
        np.savez_compressed(
            stream, seed=seed, geometry_cases=cases, geometry_case_index=config,
            sat_id=sat, other_sat_id=other, time_s=t, ground_lat_lon_deg=ground,
            ecef_km=ecef, elevation_deg=elevation, gsl_range_km=gsl,
            isl_range_km=isl, ground_visible=visible, isl_available=available,
            rf_field_names=rf_names, rf_parameters=rf_parameters,
            mcs_distance_km=mcs_probes, mcs_rate_bps=mcs_rates,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=62020)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    generate(args.out, args.samples, args.seed)
