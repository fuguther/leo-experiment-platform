"""Load and validate the repository's single frozen experiment benchmark."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

BENCHMARK_SCHEMA = "leo-fast-benchmark/v1"
BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "configs" / "benchmark.json"
_ROLES = frozenset({"main", "ood", "boundary"})
_ANALYSIS_GROUPS = frozenset({"compute_wall", "time_of_day", "ground_gateway"})
_CASE_ID = re.compile(r"[A-Za-z0-9_-]+")
_REQUIRED_RETIRED = frozenset({"legacy_18", "TLE360_t20", "steady_aoi", "S5_brick3isl", "S2", "S8"})
_REQUIRED_OOD = frozenset({"OOD1_588_shell", "OOD2_unseen_pairs_rain_flicker"})


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate benchmark field: {key}")
        result[key] = value
    return result


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _runner_fields(case: Mapping[str, Any]) -> dict[str, Any]:
    return {key: deepcopy(case[key]) for key in ("scenario", "scale", "arm", "overrides", "config_overrides")}


def _known_pairs(case: Mapping[str, Any]) -> set[tuple[str, str]]:
    rows = case.get("overrides", {}).get("corridor_pairs", ())
    return {tuple(sorted((str(row[0]), str(row[1])))) for row in rows}  # type: ignore[index]


def _without_utc(case: Mapping[str, Any]) -> dict[str, Any]:
    value = _runner_fields(case)
    overrides = value["overrides"]
    overrides.pop("utc_start_hour", None)
    return value


@lru_cache(maxsize=1)
def _validated_raw() -> dict[str, Any]:
    path = BENCHMARK_PATH
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    _validate(raw)
    return raw


def _validate(raw: Mapping[str, Any]) -> None:
    if set(raw) != {"schema_version", "selection_policy", "cases", "retired", "tle_sha256"}:
        raise ValueError("benchmark has missing or unexpected top-level fields")
    if raw["schema_version"] != BENCHMARK_SCHEMA:
        raise ValueError("unsupported benchmark schema")
    if raw["selection_policy"] != {"aggregate_roles": ["main"], "selectable_roles": []}:
        raise ValueError("benchmark roles cannot select checkpoints")
    cases = raw["cases"]
    if not isinstance(cases, dict) or any(type(key) is not str or not _CASE_ID.fullmatch(key) for key in cases):
        raise ValueError("benchmark case ids must be unique alphanumeric identifiers")

    from .experiment_runner import SCENARIO_NAMES, SUPPORTED_SCALES
    normalized: dict[str, str] = {}
    seen_roles: dict[str, set[str]] = {role: set() for role in _ROLES}
    non_ood_pairs: set[tuple[str, str]] = set()
    from . import scenarios
    for constant in ("_DEFAULT_TRANSATLANTIC", "_DEFAULT_TRANSPACIFIC", "_DEFAULT_LONG_HAUL", "_DEFAULT_MICRO_PAIRS", "_DEFAULT_SYMMETRIC_PAIRS"):
        non_ood_pairs.update(tuple(sorted(pair)) for pair in getattr(scenarios, constant))

    for case_id, case in cases.items():
        required = {"role", "scenario", "scale", "arm", "overrides", "config_overrides"}
        if not isinstance(case, dict) or not required <= set(case) or set(case) - required - {"analysis_groups"}:
            raise ValueError(f"{case_id}: invalid flat case fields")
        role = case["role"]
        if role not in _ROLES:
            raise ValueError(f"{case_id}: invalid role {role!r}")
        seen_roles[role].add(case_id)
        analysis_groups = case.get("analysis_groups", [])
        if not isinstance(analysis_groups, list) or any(group not in _ANALYSIS_GROUPS for group in analysis_groups):
            raise ValueError(f"{case_id}: invalid analysis groups")
        if role == "boundary" and not analysis_groups:
            raise ValueError(f"{case_id}: boundary cases require an analysis group")
        if role != "boundary" and analysis_groups:
            # A main case may be reused for a boundary view without duplication.
            if case_id != "H1_1584_g48_high" or analysis_groups != ["time_of_day"]:
                raise ValueError(f"{case_id}: only the UTC14 main anchor may be reused in boundary analysis")
        runner_fields = _runner_fields(case)
        if runner_fields["scenario"] not in SCENARIO_NAMES or runner_fields["scale"] not in SUPPORTED_SCALES:
            raise ValueError(f"{case_id}: unsupported scenario or scale")
        if type(runner_fields["arm"]) is not str or not runner_fields["arm"]:
            raise ValueError(f"{case_id}: arm must be nonempty")
        if not isinstance(runner_fields["overrides"], dict) or not isinstance(runner_fields["config_overrides"], dict):
            raise ValueError(f"{case_id}: overrides must be objects")
        key = _canonical(runner_fields)
        if key in normalized:
            raise ValueError(f"duplicate benchmark content: {normalized[key]} and {case_id}")
        normalized[key] = case_id
        if role != "ood":
            non_ood_pairs.update(_known_pairs(runner_fields))

    if len(seen_roles["main"]) != 14:
        raise ValueError("expected fourteen main cases")
    if seen_roles["ood"] != _REQUIRED_OOD:
        raise ValueError(f"OOD role mismatch: {sorted(seen_roles['ood'] ^ _REQUIRED_OOD)}")
    if len(seen_roles["boundary"]) != 6:
        raise ValueError("expected six distinct boundary configurations")
    for name in ("B5_S3_isl_limited_paired", "B6_S3_gsl_limited_paired"):
        if cases[name]["overrides"].get("paired_traffic") is not True:
            raise ValueError("S3 requires paired traffic")
    for left, right in (("F2_S6_isl_flicker", "C1_isl_flicker_1000ms"),
                        ("D1_S9_hotspot_shift", "C2_hotspot_shift_1000ms")):
        a, b = (_runner_fields(cases[key]) for key in (left, right))
        if (a["config_overrides"]["control"].pop("interval_s") != 0.05
                or b["config_overrides"]["control"].pop("interval_s") != 1.0 or a != b):
            raise ValueError("control comparison must isolate the update interval")

    groups: dict[str, set[str]] = {name: set() for name in _ANALYSIS_GROUPS}
    for case_id, case in cases.items():
        for group in case.get("analysis_groups", []):
            groups[group].add(case_id)
    expected_groups = {
        "compute_wall": {"B1_S7_flowlet_250us", "B2_S7_packet_250us"},
        "time_of_day": {"H1_1584_g48_high", "B3_S1_utc00_high", "B4_S1_utc06_high"},
        "ground_gateway": {"B5_S3_isl_limited_paired", "B6_S3_gsl_limited_paired"},
    }
    if groups != expected_groups:
        raise ValueError("analysis group membership drifted")

    utc14 = cases["H1_1584_g48_high"]
    for case_id in ("B3_S1_utc00_high", "B4_S1_utc06_high"):
        if _canonical(_without_utc(utc14)) != _canonical(_without_utc(cases[case_id])):
            raise ValueError(f"{case_id} must differ from the UTC14 anchor only by utc_start_hour")

    ood1, ood2 = cases["OOD1_588_shell"], cases["OOD2_unseen_pairs_rain_flicker"]
    if _runner_fields(ood1)["scenario"] != "S1_gravity_corridor" or _runner_fields(ood1)["scale"] != "tier1p5_588":
        raise ValueError("OOD1 must use the isolated 588-satellite shell")
    if any(case["scale"] == "tier1p5_588" for case_id, case in cases.items() if case_id not in _REQUIRED_OOD):
        raise ValueError("OOD1 shell leaks into the seen suite")
    unseen = _known_pairs(ood2)
    if len(unseen) != 24:
        raise ValueError("OOD2 must declare exactly 24 unseen undirected city pairs")
    if overlap := unseen & non_ood_pairs:
        raise ValueError(f"OOD2 city pairs overlap the seen suite: {sorted(overlap)}")

    retired = raw["retired"]
    if not isinstance(retired, dict) or not _REQUIRED_RETIRED <= set(retired):
        raise ValueError("retirement rationale is incomplete")
    evidence = retired["TLE360_t20"].get("evidence", {})
    if evidence.get("line") != 33 or not str(evidence.get("path", "")).endswith("标定说明.md"):
        raise ValueError("TLE360_t20 retirement must cite source-side coverage evidence")


def cases() -> dict[str, dict[str, Any]]:
    """Return ``{case_id: runner_case_dict}`` for every flat benchmark case."""
    raw = _validated_raw()
    result: dict[str, dict[str, Any]] = {}
    for case_id, case in raw["cases"].items():
        runner_case = _runner_fields(case)
        runner_case["name"] = case_id
        result[case_id] = runner_case
    return result


def roles() -> dict[str, str]:
    """Return ``{case_id: role}`` with role in main, ood, boundary."""
    return {case_id: str(case["role"]) for case_id, case in _validated_raw()["cases"].items()}


def boundary_groups() -> dict[str, tuple[str, ...]]:
    """Return the three analysis-only boundary groups, including reused UTC14."""
    result = {name: [] for name in _ANALYSIS_GROUPS}
    for case_id, case in _validated_raw()["cases"].items():
        for group in case.get("analysis_groups", []):
            result[group].append(case_id)
    return {name: tuple(ids) for name, ids in result.items()}


def validate() -> None:
    """Validate all flat-case, role, OOD isolation, UTC pairing and retirement invariants."""
    _validated_raw()


def tle_input():
    """Resolve the external ephemeris only on the execution machine."""
    import hashlib
    path = Path(os.environ.get("LEO_TLE_PATH", ""))
    if not path.is_absolute() or not path.is_file():
        raise ValueError("LEO_TLE_PATH must point to the frozen 360-satellite TLE")
    if hashlib.sha256(path.read_bytes()).hexdigest() != _validated_raw()["tle_sha256"]:
        raise ValueError("benchmark ephemeris checksum mismatch")
    return str(path)
