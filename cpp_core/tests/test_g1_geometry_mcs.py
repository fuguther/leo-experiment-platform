"""Compare the native geometry probe to the old Python model on this host."""
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from CODE.leo_sim.model import EARTH_RADIUS_KM, _sph_to_ecef
from cpp_core.golden.generate_g1 import generate


def test_local_python_geometry_and_mcs(tmp_path):
    fixture = tmp_path / "g1.npz"
    generate(fixture, 100_000, 62020)
    probe = Path(os.environ.get("LEO_GEOMETRY_PROBE", "out/cpp20-release/geometry_probe"))
    with np.load(fixture, allow_pickle=False) as data:
        cases = data["geometry_cases"]
        distance = data["mcs_distance_km"]
        sample_count = len(data["sat_id"])
        request = tmp_path / "g1.txt"
        with request.open("w") as stream:
            stream.write(f"{len(cases)} {sample_count} {distance.shape[0]} {distance.shape[1]}\n")
            np.savetxt(stream, cases, fmt=("%d", "%d", "%.17g", "%.17g", "%.17g", "%.17g", "%.17g"))
            np.savetxt(
                stream,
                np.column_stack((
                    data["geometry_case_index"], data["sat_id"], data["other_sat_id"],
                    data["time_s"], data["ground_lat_lon_deg"],
                )),
                fmt=("%d", "%d", "%d", "%.17g", "%.17g", "%.17g"),
            )
            for rf, row in zip(data["rf_parameters"], distance):
                np.savetxt(stream, rf[None], fmt="%.17g")
                np.savetxt(stream, row, fmt="%.17g")
        result = tmp_path / "native.txt"
        with request.open("rb") as source, result.open("wb") as target:
            subprocess.run([str(probe.resolve())], stdin=source, stdout=target,
                           check=True, timeout=60)
        with result.open() as stream:
            geo = np.loadtxt(stream, max_rows=sample_count)
            mcs = np.loadtxt(stream).reshape(distance.shape)
        np.testing.assert_allclose(geo[:, :3], data["ecef_km"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(geo[:, 3], data["elevation_deg"], atol=1e-5, rtol=0)
        cos_z = []
        for pos, site in zip(data["ecef_km"], data["ground_lat_lon_deg"]):
            x, y, z = map(float, pos)
            sx, sy, sz = _sph_to_ecef(*map(float, site), EARTH_RADIUS_KM)
            dx, dy, dz = x - sx, y - sy, z - sz
            cos_z.append(
                (dx * (sx / EARTH_RADIUS_KM) + dy * (sy / EARTH_RADIUS_KM)
                 + dz * (sz / EARTH_RADIUS_KM)) / math.sqrt(dx * dx + dy * dy + dz * dz)
            )
        np.testing.assert_allclose(geo[:, 4], cos_z, atol=1e-9, rtol=0)
        np.testing.assert_allclose(geo[:, 5], data["gsl_range_km"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(geo[:, 6], data["isl_range_km"], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(geo[:, 7], data["ground_visible"])
        np.testing.assert_array_equal(geo[:, 8], data["isl_available"])
        np.testing.assert_array_equal(mcs, data["mcs_rate_bps"])
        for label, actual, expected in (
            ("ECEF km", geo[:, :3], data["ecef_km"]),
            ("elevation deg", geo[:, 3], data["elevation_deg"]),
            ("cos_z", geo[:, 4], cos_z),
            ("GSL km", geo[:, 5], data["gsl_range_km"]),
            ("ISL km", geo[:, 6], data["isl_range_km"]),
        ):
            print(f"{label} max abs {np.max(np.abs(actual - expected)):.17g}")
