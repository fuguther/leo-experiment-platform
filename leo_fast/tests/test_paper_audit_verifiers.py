"""Tests for the two paper-audit "banknote verifier" reports."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from leo_fast import paper_audit_verifiers as verifiers


def test_hand_arithmetic_matches_eight_sat_geometry() -> None:
    assert len(verifiers.SHORT_PATH) - 1 == 5
    assert verifiers.GRAPH_EDGES == (
        (0, 1), (1, 3), (3, 5), (5, 6), (6, 7),
        (0, 2), (2, 4), (4, 5),
    )
    positions = verifiers.satellite_positions_ecef_km()
    assert len(positions) == 8

    def distance_km(first: int, second: int) -> float:
        a = positions[first]
        b = positions[second]
        return math.dist(a, b)

    # Every short-branch hop is an exact 30-degree chord on the common circle.
    expected_short_chord = 2.0 * verifiers.ORBIT_RADIUS_KM * math.sin(math.radians(15.0))
    for first, second in zip(verifiers.SHORT_PATH, verifiers.SHORT_PATH[1:]):
        assert distance_km(first, second) == pytest.approx(expected_short_chord, rel=1e-12)
    assert verifiers.short_hop_propagation_s() == pytest.approx(
        expected_short_chord / verifiers.LIGHT_KM_PER_S, rel=1e-15
    )
    assert verifiers.isl_serialization_s() == pytest.approx(0.001, abs=1e-15)
    expected_delay = 5.0 * (0.001 + verifiers.short_hop_propagation_s())
    assert verifiers.short_path_theoretical_delay_s() == pytest.approx(
        expected_delay, rel=1e-15
    )
    # Short branch must be strictly cheaper than the long branch on propagation.
    assert verifiers.short_path_theoretical_delay_s() < (
        5.0 * 0.001
        + verifiers.long_branch_propagation_s()
        + 2.0 * verifiers.short_hop_propagation_s()
    )
    # Access overhead is deliberately negligible compared with the 10 us tolerance.
    assert 0.0 <= verifiers.access_overhead_theoretical_s() < 1.0e-6


def test_check_row_and_numeric_check_contracts() -> None:
    manual = verifiers.make_check(
        "x", "人工核验", "3 包", "3 包", error="0 包", passed=True, section="b"
    )
    assert manual == {
        "id": "x",
        "section": "b",
        "item": "人工核验",
        "expected": "3 包",
        "actual": "3 包",
        "error": "0 包",
        "passed": True,
        "detail": "",
    }
    numeric = verifiers.numeric_check(
        "n",
        "数值核验",
        expected_value=1.0,
        actual_value=1.25,
        tolerance=0.5,
        unit="ms",
        section="a",
    )
    assert numeric["passed"] is True
    assert numeric["error"].endswith("ms")
    failing = verifiers.numeric_check(
        "n2",
        "超差核验",
        expected_value=1.0,
        actual_value=2.0,
        tolerance=0.1,
        unit="ms",
    )
    assert failing["passed"] is False


def test_render_table_and_reports_structure() -> None:
    checks = [
        verifiers.make_check(
            "a", "核验项一", "5 跳", "5 跳", error="0 跳", passed=True, section="a"
        ),
        verifiers.make_check(
            "b", "核验项二", "3 包", "2 包", error="1 包", passed=False, section="b"
        ),
    ]
    table = verifiers.render_check_table(checks)
    assert "| 核验项 | 手算理论值 | 仿真器实测值 | 误差 | 结论(PASS/FAIL) |" in table
    assert "| 核验项一 | 5 跳 | 5 跳 | 0 跳 | PASS |" in table
    assert "| 核验项二 | 3 包 | 2 包 | 1 包 | FAIL |" in table

    ledger_md = verifiers.build_ledger_markdown(checks)
    assert "# 《8 星小图算术验钞流水账》" in ledger_md
    assert "存在失败（FAIL）" in ledger_md
    assert "通过项：1/2" in ledger_md
    assert "5×(串行化+传播)" in ledger_md

    twin_md = verifiers.build_twin_markdown(checks)
    assert "# 《双胞胎反事实盲测成绩单》" in twin_md
    assert "测试 (a)：纯物理 `shortest_propagation` 队列盲双胞胎" in twin_md
    assert "测试 (b)：严格 50 ms 快照模式 + `ddv` 双胞胎" in twin_md
    assert "存在失败（FAIL）" in twin_md


def test_report_builders_handle_all_pass_and_empty_checks() -> None:
    good = [
        verifiers.make_check(
            "ok", "全通过项", "1", "1", error="0", passed=True
        )
    ]
    assert "全部通过（PASS）" in verifiers.build_ledger_markdown(good)
    assert "全部通过（PASS）" in verifiers.build_twin_markdown(good)
    # Empty checks must fail closed rather than silently pass.
    assert verifiers.make_check("x", "y", "1", "1")["passed"] is True
    empty_ledger = verifiers.build_ledger_markdown([])
    assert "存在失败（FAIL）" in empty_ledger
    assert verifiers._overall_status([]) == (False, "存在失败（FAIL）")


def test_write_verifier_reports_writes_both_markdown_files(tmp_path, monkeypatch) -> None:
    def fake_ledger() -> dict:
        return {
            "passed": True,
            "checks": [],
            "markdown_report": "# ledger\n",
        }

    def fake_twin() -> dict:
        return {
            "passed": True,
            "checks": [],
            "markdown_report": "# twin\n",
        }

    monkeypatch.setattr(verifiers, "run_eight_sat_ledger", fake_ledger)
    monkeypatch.setattr(verifiers, "run_twin_world_counterfactual", fake_twin)
    target = tmp_path / "reports"
    result = verifiers.write_verifier_reports(target)
    assert result["passed"] is True
    ledger_path = Path(result["paths"]["ledger"])
    twin_path = Path(result["paths"]["twin"])
    assert ledger_path == target / "eight_sat_ledger.md"
    assert twin_path == target / "twin_world_counterfactual.md"
    assert ledger_path.read_text(encoding="utf-8") == "# ledger\n"
    assert twin_path.read_text(encoding="utf-8") == "# twin\n"


def test_write_verifier_reports_propagates_failure_status(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        verifiers,
        "run_eight_sat_ledger",
        lambda: {"passed": True, "checks": [], "markdown_report": "ok"},
    )
    monkeypatch.setattr(
        verifiers,
        "run_twin_world_counterfactual",
        lambda: {"passed": False, "checks": [], "markdown_report": "bad"},
    )
    result = verifiers.write_verifier_reports(tmp_path)
    assert result["passed"] is False


def test_run_verifiers_require_native_core_when_missing(monkeypatch) -> None:
    def missing(name: str):
        raise ImportError("no native extension")

    monkeypatch.setattr(verifiers.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="_leo_core"):
        verifiers.run_eight_sat_ledger()
    with pytest.raises(RuntimeError, match="_leo_core"):
        verifiers.run_twin_world_counterfactual()


def test_eight_sat_ledger_runs_on_native_core() -> None:
    pytest.importorskip("_leo_core")
    result = verifiers.run_eight_sat_ledger()
    assert result["passed"] is True, result["markdown_report"]
    assert isinstance(result["checks"], list) and len(result["checks"]) >= 9
    assert all(check["passed"] is True for check in result["checks"])
    assert "# 《8 星小图算术验钞流水账》" in result["markdown_report"]
    assert "| 核验项 | 手算理论值 | 仿真器实测值 | 误差 | 结论(PASS/FAIL) |" in result[
        "markdown_report"
    ]
    assert result["observed"]["a"]["ledger_packets"][0] == 1
    assert result["observed"]["b"]["ledger_packets"][0] == 3
    assert result["observed"]["b"]["ledger_packets"][1] == 1
    assert result["observed"]["c"]["ledger_packets"][6] == 1


def test_twin_world_counterfactual_runs_on_native_core() -> None:
    pytest.importorskip("_leo_core")
    result = verifiers.run_twin_world_counterfactual()
    assert result["passed"] is True, result["markdown_report"]
    assert isinstance(result["checks"], list) and len(result["checks"]) >= 6
    assert all(check["passed"] is True for check in result["checks"])
    assert "# 《双胞胎反事实盲测成绩单》" in result["markdown_report"]
    assert result["observed"]["physical_twin"]["world_a_probe_fate"] == "delivered"
    assert result["observed"]["physical_twin"]["world_b_probe_fate"] == "isl_queue_full"
    assert result["observed"]["physical_twin"]["world_b_isl_queue_full"] >= 2
    assert result["observed"]["snapshot_twin"]["world_a_probe_fate"] == "delivered"
    assert result["observed"]["snapshot_twin"]["world_b_probe_fate"] == "isl_queue_full"


def test_twin_world_positive_control_cheating_policies_must_fail() -> None:
    """Negative (cheating positive-control) verification:
    - Injecting queue-aware `shortest_delay` into 3(a) MUST FAIL (it detours onto
      the long branch instead of hitting physical isl_queue_full on A->B).
    - Injecting `local_telemetry_mode="live"` into 3(b) MUST FAIL (DDV sees the
      live full A->B queue and detours instead of hitting isl_queue_full).
    """
    pytest.importorskip("_leo_core")

    cheating_phys = verifiers.run_twin_world_counterfactual(
        physical_routing_override="shortest_delay",
    )
    assert cheating_phys["passed"] is False
    assert cheating_phys["observed"]["physical_twin"]["world_b_probe_fate"] == "delivered"

    cheating_snap = verifiers.run_twin_world_counterfactual(
        snapshot_telemetry_override="live",
    )
    assert cheating_snap["passed"] is False
    assert cheating_snap["observed"]["snapshot_twin"]["world_b_probe_fate"] == "delivered"
