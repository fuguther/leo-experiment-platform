"""Load and validate the calibrated 12-scenario (15 sub-case) clean benchmark."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

BENCHMARK_V2_SCHEMA = "leo-fast-benchmark/v2-clean12"
BENCHMARK_V2_PATH = Path(__file__).resolve().parents[1] / "configs" / "benchmark_v2_clean12.json"
_ROLES = frozenset({"main", "ood"})


def _known_pairs(case: Mapping[str, Any]) -> set[tuple[str, str]]:
    rows = case.get("overrides", {}).get("corridor_pairs", ())
    return {tuple(sorted((str(row[0]), str(row[1])))) for row in rows}


def _validate(raw: Mapping[str, Any]) -> None:
    expected_top = {
        "schema_version", "selection_policy", "physical_contract",
        "tle_sha256", "tle_1584_sha256", "cases",
    }
    if set(raw) != expected_top:
        raise ValueError(f"benchmark_v2 top-level keys mismatch: {sorted(set(raw) ^ expected_top)}")
    if raw["schema_version"] != BENCHMARK_V2_SCHEMA:
        raise ValueError("unsupported benchmark_v2 schema")
    if raw["selection_policy"] != {"aggregate_roles": ["main"], "selectable_roles": []}:
        raise ValueError("benchmark_v2 roles cannot select checkpoints")

    contract = raw["physical_contract"]
    cases_map = raw["cases"]
    if not isinstance(cases_map, dict) or len(cases_map) != 15:
        raise ValueError("benchmark_v2 requires exactly 15 calibrated sub-cases (12 main + 3 OOD)")

    from .experiment_runner import SCENARIO_NAMES, SUPPORTED_SCALES
    from . import scenarios

    seen_pairs: set[tuple[str, str]] = set()
    for constant in (
        "_DEFAULT_TRANSATLANTIC", "_DEFAULT_TRANSPACIFIC", "_DEFAULT_LONG_HAUL",
        "_DEFAULT_MICRO_PAIRS", "_DEFAULT_SYMMETRIC_PAIRS",
    ):
        seen_pairs.update(tuple(sorted(pair)) for pair in getattr(scenarios, constant))

    main_ids: set[str] = set()
    ood_ids: set[str] = set()
    for cid, case in cases_map.items():
        role = case.get("role")
        if role not in _ROLES:
            raise ValueError(f"{cid}: invalid role {role!r}")
        if not case.get("display_name_zh") or not case.get("regime_zh"):
            raise ValueError(f"{cid}: display_name_zh and regime_zh are required")
        if case["scenario"] not in SCENARIO_NAMES or case["scale"] not in SUPPORTED_SCALES:
            raise ValueError(f"{cid}: unsupported scenario or scale")

        ov = case["overrides"]
        cov = case["config_overrides"]
        if ov.get("isl_mbps") != contract["isl_mbps"]:
            raise ValueError(f"{cid}: isl_mbps must match unified contract ({contract['isl_mbps']})")
        if ov.get("access_mbps") != contract["access_mbps"]:
            raise ValueError(f"{cid}: access_mbps must match unified contract ({contract['access_mbps']})")
        if cov.get("max_hops") != contract["max_hops"]:
            raise ValueError(f"{cid}: max_hops must match unified contract ({contract['max_hops']})")
        if cov.get("granularity") != contract["granularity"]:
            raise ValueError(f"{cid}: granularity must match unified contract ({contract['granularity']})")
        if cov.get("control", {}).get("interval_s") != contract["control_interval_s"]:
            raise ValueError(f"{cid}: control.interval_s must stay fixed at {contract['control_interval_s']}")
        if "rain_drift_deg_per_s" in ov and ov["rain_drift_deg_per_s"] > contract["max_rain_drift_deg_per_s"]:
            raise ValueError(f"{cid}: unrealistic rain_drift_deg_per_s={ov['rain_drift_deg_per_s']}")
        if "flicker_rate_per_s" in ov and ov["flicker_rate_per_s"] > contract["max_flicker_rate_per_s"]:
            raise ValueError(f"{cid}: unrealistic flicker_rate_per_s={ov['flicker_rate_per_s']}")

        if role == "main":
            main_ids.add(cid)
            seen_pairs.update(_known_pairs(case))
            if case["scale"] == "tier1p5_588":
                raise ValueError(f"{cid}: OOD 588-sat shell leaked into main suite")
        else:
            ood_ids.add(cid)

    if len(main_ids) != 12 or len(ood_ids) != 3:
        raise ValueError(f"expected 12 main + 3 OOD sub-cases, got {len(main_ids)} + {len(ood_ids)}")

    # Verify M09 vs M11 matched-bandwidth pure AoI lag pairing
    m09 = deepcopy(cases_map["M09_isl_flicker_realistic"])
    m11 = deepcopy(cases_map["M11_pure_aoi_lag_300ms"])
    lag = m11["config_overrides"]["control"].pop("extra_aoi_lag_s", None)
    if lag != 0.30 or m09["overrides"] != m11["overrides"] or m09["config_overrides"] != m11["config_overrides"]:
        raise ValueError("M11_pure_aoi_lag_300ms must match M09_isl_flicker_realistic except control.extra_aoi_lag_s=0.30")

    # Verify strict OOD pair disjointness
    ood2_pairs = _known_pairs(cases_map["OOD02_unseen_pairs_rain_flicker"])
    ood3_pairs = _known_pairs(cases_map["OOD03_highlat_polar_unseen"])
    if ood2_pairs & seen_pairs:
        raise ValueError(f"OOD02 overlaps seen pairs: {sorted(ood2_pairs & seen_pairs)}")
    if ood3_pairs & (seen_pairs | ood2_pairs):
        raise ValueError(f"OOD03 overlaps seen/OOD02 pairs: {sorted(ood3_pairs & (seen_pairs | ood2_pairs))}")


@lru_cache(maxsize=1)
def _validated_raw() -> dict[str, Any]:
    raw = json.loads(BENCHMARK_V2_PATH.read_text(encoding="utf-8"))
    _validate(raw)
    return raw


def cases() -> dict[str, dict[str, Any]]:
    raw = _validated_raw()
    out: dict[str, dict[str, Any]] = {}
    for cid, case in raw["cases"].items():
        item = {k: deepcopy(case[k]) for k in ("scenario", "scale", "arm", "overrides", "config_overrides")}
        item["name"] = cid
        out[cid] = item
    return out


def metadata() -> dict[str, dict[str, str]]:
    raw = _validated_raw()
    return {
        cid: {
            "role": str(case["role"]),
            "regime_zh": str(case["regime_zh"]),
            "display_name_zh": str(case["display_name_zh"]),
        }
        for cid, case in raw["cases"].items()
    }


def validate() -> None:
    _validated_raw()


def tle_1584_input() -> str:
    """Resolve and verify the frozen 1,584-satellite real Starlink Shell-1 TLE."""
    path = Path(os.environ.get("LEO_TLE_1584_PATH", ""))
    if not path.is_absolute() or not path.is_file():
        raise ValueError("LEO_TLE_1584_PATH must point to the frozen 1584-satellite Starlink TLE")
    if hashlib.sha256(path.read_bytes()).hexdigest() != _validated_raw()["tle_1584_sha256"]:
        raise ValueError("1584-satellite benchmark ephemeris checksum mismatch")
    return str(path)
