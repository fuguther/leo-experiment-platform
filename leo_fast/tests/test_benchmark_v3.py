"""CPU-only tests for the wave-2B two-axis benchmark (benchmark_v3)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from leo_fast import benchmark_v3
from leo_fast.scenario_audit import audit_benchmark_v3_cases


WORKSPACE = Path(__file__).resolve().parents[2]
S6_ARM_PROFILE = {
    "regional_damage": "default",
    "isl_flicker": "isl_flicker",
    "rain_fade": "rain_fade",
    "rain_fade_combined": "rain_fade_combined",
}


def _non_tle_case_ids() -> list[str]:
    return [
        cid
        for cid, case in benchmark_v3.cases().items()
        if case["scale"] != "tier3_tle"
    ]


def _audit_one_case(case_id: str) -> dict:
    return audit_benchmark_v3_cases(
        [case_id],
        skip_missing_tle=True,
        run_reference_sim=False,
    )


@pytest.fixture(scope="module")
def v3_audit_report() -> dict:
    import os
    from concurrent.futures import ProcessPoolExecutor

    ids = _non_tle_case_ids()
    workers = max(1, int(os.getenv("V3_AUDIT_WORKERS", "1")))
    if workers == 1:
        return audit_benchmark_v3_cases(
            ids,
            skip_missing_tle=True,
            run_reference_sim=False,
        )

    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_audit_one_case, ids))

    cases: dict = {}
    counts = {"ok": 0, "skipped_missing_tle": 0}
    for cid, part in zip(ids, parts, strict=True):
        assert part["case_ids"] == [cid]
        assert list(part["cases"]) == [cid]
        assert cid not in cases
        assert part["schema_version"] == parts[0]["schema_version"]
        cases[cid] = part["cases"][cid]
        for key in counts:
            counts[key] += part["counts"][key]

    assert list(cases) == ids
    assert counts == {"ok": len(ids), "skipped_missing_tle": 0}
    return {
        "schema_version": parts[0]["schema_version"],
        "case_ids": ids,
        "counts": counts,
        "cases": cases,
    }


def test_benchmark_v3_structure_contract_and_pairing():
    benchmark_v3.validate()
    assert benchmark_v3.BENCHMARK_V3_SCHEMA == "leo-fast-benchmark/v3-two-axis"
    assert benchmark_v3.BENCHMARK_V3_PATH.is_file()

    cases = benchmark_v3.cases()
    metadata = benchmark_v3.metadata()
    assert len(cases) == 18
    assert set(metadata) == set(cases)

    axis_a = benchmark_v3.cases_by_axis("axis_a_load_burst")
    axis_b = benchmark_v3.cases_by_axis("axis_b_topology_disruption")
    ood = benchmark_v3.cases_by_axis("ood")
    assert len(axis_a) == 7
    assert len(axis_b) == 8
    assert len(ood) == 3
    assert {cid for cid, case in axis_a.items() if case["role"] == "main"} == set(axis_a)
    assert {cid for cid, case in axis_b.items() if case["role"] == "main"} == set(axis_b)
    assert {cid for cid, case in ood.items() if case["role"] == "ood"} == set(ood)
    with pytest.raises(ValueError):
        benchmark_v3.cases_by_axis("unknown_axis")

    required = {
        "role",
        "axis",
        "sub_axis",
        "topology_family",
        "load_tier",
        "regime_zh",
        "display_name_zh",
        "scenario",
        "scale",
        "arm",
        "overrides",
        "config_overrides",
    }
    for cid, case in cases.items():
        assert required <= set(case), cid
        assert case["name"] == cid
        assert metadata[cid]["axis"] == case["axis"]
        assert metadata[cid]["load_tier"] == case["load_tier"]
        if case["scenario"] == "S6_outage_resilience":
            assert case["arm"] in S6_ARM_PROFILE, cid
            assert case["overrides"]["outage_profile"] == S6_ARM_PROFILE[case["arm"]], cid
        if case["scale"] == "tier3_tle":
            assert case["overrides"]["tle_path"] == "${LEO_TLE_1584_PATH}", cid
            assert case["topology_family"] == "starlink_1584_tle", cid
        else:
            assert case["topology_family"] == "walker_regular", cid

    assert all(
        case["scale"] != "tier1p5_588"
        for case in cases.values()
        if case["role"] == "main"
    )
    assert cases["B2c_pure_aoi_lag_300ms"]["overrides"] == cases["A2_load_1p0x"]["overrides"]
    assert cases["B2b_isl_flicker"]["overrides"] == cases["B2d_flicker_plus_aoi_300ms"]["overrides"]
    blob = json.dumps(cases, ensure_ascii=False)
    assert "starlink360" not in blob
    assert "brick_3isl" not in blob


def test_audit_non_tle_cases_scaling_demand_and_no_skips(v3_audit_report):
    non_tle = _non_tle_case_ids()
    assert v3_audit_report["counts"]["ok"] == len(non_tle)
    assert v3_audit_report["counts"]["skipped_missing_tle"] == 0

    report_cases = v3_audit_report["cases"]
    ratios: list[float] = []
    for cid in non_tle:
        item = report_cases[cid]
        assert item["status"] == "ok", cid
        scaling = item["scaling"]
        demand = item["demand"]
        assert scaling["duration_over_15s"] >= 1.0, cid
        assert scaling["isl_rtt_s"] is not None and scaling["isl_rtt_s"] > 0.0, cid
        assert scaling["isl_rtt_source"] == "orbital_hop_estimate", cid
        assert scaling["bdp_packets"] is not None and scaling["bdp_packets"] > 0.0, cid
        assert scaling["bdp_packets"] == pytest.approx(
            scaling["isl_mbps"]
            * 1_000_000.0
            * scaling["isl_rtt_s"]
            / scaling["reference_packet_bits"],
            rel=1e-9,
        ), cid
        assert scaling["buffer_over_bdp"] == pytest.approx(
            scaling["buffer_packets"] / scaling["bdp_packets"], rel=1e-9
        ), cid
        assert 5.0 <= scaling["q_max_ms"] <= 12.0, cid
        ratio = scaling["unbounded_queue_norm_bits_over_buffer_bits"]
        assert 0.15 <= ratio <= 0.35, cid
        ratios.append(ratio)
        assert demand["total_injected_mbps"] > 0.0, cid
        assert demand["max_cell_downlink_pressure_ratio"] < 0.95, cid

    assert max(ratios) - min(ratios) <= 1e-6

    # 1200 km 588-sat OOD shells scale consistently with the 550 km 288-sat main
    # baseline: deeper Q_max_ms but identical learning normaliser ratio.
    base_scaling = report_cases["A2_load_1p0x"]["scaling"]
    for cid in ("OOD1_shell588_highload", "OOD3_highlat_unseen"):
        scaling = report_cases[cid]["scaling"]
        assert scaling["q_max_ms"] > base_scaling["q_max_ms"]
        assert scaling["q_max_ms"] == pytest.approx(11.0, rel=1e-9)
        assert base_scaling["q_max_ms"] == pytest.approx(5.25, rel=1e-9)
        assert scaling["unbounded_queue_norm_bits_over_buffer_bits"] == pytest.approx(
            base_scaling["unbounded_queue_norm_bits_over_buffer_bits"], rel=1e-9
        )


def test_audit_outages_pure_aoi_and_rain_dynamics(v3_audit_report):
    report_cases = v3_audit_report["cases"]
    assert report_cases["B2c_pure_aoi_lag_300ms"]["outages"]["outage_event_count"] == 0
    assert report_cases["B2c_pure_aoi_lag_300ms"]["outages"]["outage_counts_by_kind"] == {}

    for cid in (
        "B2a_regional_damage",
        "B2b_isl_flicker",
        "B2d_flicker_plus_aoi_300ms",
        "B2e_rainfade_onset_recovery",
        "OOD2_unseen_pairs_fault_rain",
    ):
        outages = report_cases[cid]["outages"]
        assert outages["outage_event_count"] > 0, cid
        assert outages["outage_counts_by_kind"], cid

    assert report_cases["B2e_rainfade_onset_recovery"]["outages"]["outage_counts_by_kind"] == {
        "gsl": 32
    }
    rain = report_cases["B2e_rainfade_onset_recovery"]["outages"]["rain_fade"]
    assert 0.0 < rain["gsl_steady_window_time_coverage"] < 1.0
    assert rain["storm_start_s"] >= 6.0
    assert rain["storm_end_s"] <= 14.0

    ood2_kinds = report_cases["OOD2_unseen_pairs_fault_rain"]["outages"][
        "outage_counts_by_kind"
    ]
    assert ood2_kinds.get("gsl", 0) > 0
    assert ood2_kinds.get("isl", 0) > 0


def test_load_ladder_ratios_and_poisson_measured_injection(v3_audit_report):
    cases = benchmark_v3.cases()
    ladder = [
        "A1_load_0p8x",
        "A2_load_1p0x",
        "A3_load_1p2x",
        "A4_load_1p5x",
    ]
    loads = [float(cases[cid]["overrides"]["load_mbps"]) for cid in ladder]
    base = loads[1]
    assert [load / base for load in loads] == pytest.approx(
        [0.8, 1.0, 1.2, 1.5], rel=1e-9
    )

    measured = [
        v3_audit_report["cases"][cid]["demand"]["total_injected_mbps"]
        for cid in ladder
    ]
    assert measured == sorted(measured)
    assert len(set(measured)) == 4
    for expected, actual in zip(loads, measured, strict=True):
        assert abs(actual / expected - 1.0) <= 0.05


def test_cli_v3_single_case_end_to_end(tmp_path):
    out_json = tmp_path / "v3_a0.json"
    out_md = tmp_path / "v3_a0.md"
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "leo_fast.scenario_audit",
            "--suite",
            "v3",
            "--cases",
            "A0_gatekeeper_0p6x",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        cwd=WORKSPACE,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["counts"] == {"ok": 1, "skipped_missing_tle": 0}
    item = parsed["cases"]["A0_gatekeeper_0p6x"]
    assert item["status"] == "ok"
    assert item["outages"]["outage_event_count"] == 0
    assert item["scaling"]["bdp_packets"] > 0.0
    assert item["scaling"]["isl_rtt_source"] == "orbital_hop_estimate"
    markdown = out_md.read_text(encoding="utf-8")
    assert "A0_gatekeeper_0p6x" in markdown
    assert "| Case |" in markdown


def test_validator_rejects_nan_rain_drift_and_a5_phase2_access_overload():
    from copy import deepcopy
    from leo_fast.benchmark_v3 import _validate, _validated_raw

    raw_nan = deepcopy(_validated_raw())
    raw_nan["cases"]["B2e_rainfade_onset_recovery"]["overrides"]["rain_drift_deg_per_s"] = float("nan")
    with pytest.raises(ValueError, match="rain_drift_deg_per_s"):
        _validate(raw_nan)

    raw_a5 = deepcopy(_validated_raw())
    raw_a5["cases"]["A5_hotspot_shift_1p6x"]["overrides"]["pairs_per_phase"] = 1
    with pytest.raises(ValueError, match="access demand exceeds"):
        _validate(raw_a5)

    raw_a5_omitted = deepcopy(_validated_raw())
    raw_a5_omitted["cases"]["A5_hotspot_shift_1p6x"]["overrides"].pop("pairs_per_phase", None)
    with pytest.raises(ValueError, match="access demand exceeds"):
        _validate(raw_a5_omitted)
