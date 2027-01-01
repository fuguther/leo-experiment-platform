"""Two non-engineer "banknote verifiers" for the LEO simulator paper audit.

The module intentionally keeps every arithmetic check small enough to be
recomputed by hand in about two minutes.  All simulation checks use the real
native ``_leo_core`` extension through :func:`leo_fast.runner.create_simulation`
or :func:`leo_fast.runner.run_policy`; nothing here re-implements packet
forwarding in Python.

Verifiers
---------
* :func:`run_eight_sat_ledger` -- 8-satellite two-branch ledger covering
  no-congestion hand arithmetic, a 4-packet FIFO burst boundary, and horizon
  stop conservation.
* :func:`run_twin_world_counterfactual` -- twin-world blind tests for pure
  physical ``shortest_propagation`` routing and 50 ms snapshot telemetry with
  D-DV.
"""
from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Hand-calculable geometry and link constants
# ---------------------------------------------------------------------------

EARTH_RADIUS_KM = 6371.0
ALTITUDE_KM = 0.001
ORBIT_RADIUS_KM = EARTH_RADIUS_KM + ALTITUDE_KM
LIGHT_KM_PER_S = 299792.458

ISL_RATE_BPS = 1_000_000
PACKET_BITS = 1000
ISL_BUFFER_BITS = 2000
ACCESS_RATE_BPS = 1_000_000_000_000
SHORT_HOP_ANGLE_DEG = 30.0

# Short branch: A=0 -> B=1 -> D=3 -> F=5 -> G=6 -> H=7  (5 hops, 30 deg each)
SHORT_PATH = (0, 1, 3, 5, 6, 7)
# Long branch: A=0 -> C=2 -> E=4 -> F=5
LONG_BRANCH = (0, 2, 4, 5)

# 8 satellites on one equatorial circle, all angles are exact multiples of 30 deg.
SATELLITE_ANGLES_DEG: dict[int, float] = {
    0: 0.0,      # A
    1: 30.0,     # B
    2: -60.0,    # C
    3: 60.0,     # D
    4: 180.0,    # E
    5: 90.0,     # F
    6: 120.0,    # G
    7: 150.0,    # H
}
SATELLITE_NAMES = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H"}

GRAPH_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 3), (3, 5), (5, 6), (6, 7),  # short branch plus shared tail
    (0, 2), (2, 4), (4, 5),                    # long branch joining at F
)

# Ground cells directly under selected satellites (lat_deg, lon_deg).
CELLS_A_H: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.0, 150.0))
CELLS_A_H_C_E: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.0, 150.0),
    (0.0, -60.0),
    (0.0, 180.0),
)


def satellite_positions_ecef_km() -> list[tuple[float, float, float]]:
    """Return the 8 static ECEF positions on an equatorial circle."""

    positions: list[tuple[float, float, float]] = []
    for index in range(8):
        angle = math.radians(SATELLITE_ANGLES_DEG[index])
        positions.append(
            (
                ORBIT_RADIUS_KM * math.cos(angle),
                ORBIT_RADIUS_KM * math.sin(angle),
                0.0,
            )
        )
    return positions


def _chord_km(angle_deg: float) -> float:
    return 2.0 * ORBIT_RADIUS_KM * math.sin(math.radians(angle_deg) / 2.0)


def short_hop_propagation_s() -> float:
    """One-way propagation time of a 30 degree short-branch hop."""

    return _chord_km(SHORT_HOP_ANGLE_DEG) / LIGHT_KM_PER_S


def isl_serialization_s() -> float:
    """Serialization time of one 1,000-bit packet on a 1 Mb/s ISL."""

    return PACKET_BITS / ISL_RATE_BPS


def long_branch_propagation_s() -> float:
    """Hand-calculable propagation sum along A->C->E->F (60 + 120 + 90 deg)."""

    total = 0.0
    for first, second in zip(LONG_BRANCH, LONG_BRANCH[1:]):
        delta = abs(SATELLITE_ANGLES_DEG[first] - SATELLITE_ANGLES_DEG[second])
        delta = min(delta, 360.0 - delta)
        total += _chord_km(delta) / LIGHT_KM_PER_S
    return total


def short_path_theoretical_delay_s() -> float:
    """The hand formula 5 * (serialization + ISL propagation)."""

    return (len(SHORT_PATH) - 1) * (
        isl_serialization_s() + short_hop_propagation_s()
    )


def access_overhead_theoretical_s() -> float:
    """Tiny ground-access contribution deliberately below the check tolerance."""

    one_way = PACKET_BITS / ACCESS_RATE_BPS + ALTITUDE_KM / LIGHT_KM_PER_S
    return 2.0 * one_way


# ---------------------------------------------------------------------------
# Native bindings and scenario builders
# ---------------------------------------------------------------------------


def _require_core() -> Any:
    try:
        return importlib.import_module("_leo_core")
    except ImportError as exc:  # pragma: no cover - exercised by absence checks
        raise RuntimeError(
            "native _leo_core extension is unavailable; build the extension to run "
            "paper audit simulations"
        ) from exc


def _build_ephemeris(core: Any) -> Any:
    import numpy as np

    positions = np.asarray(satellite_positions_ecef_km(), dtype=np.float64)
    # Static geostationary-style table: two identical samples cover [0, 10] s.
    ecef_km = np.stack([positions, positions], axis=0)
    return core.EphemerisTable.from_array(10.0, ecef_km)


def _build_topology(core: Any) -> Any:
    adjacency: list[list[int | None]] = [[None, None, None, None] for _ in range(8)]
    for first, second in GRAPH_EDGES:
        placed = False
        for slot in range(4):
            if adjacency[first][slot] is None and adjacency[second][slot ^ 1] is None:
                adjacency[first][slot] = second
                adjacency[second][slot ^ 1] = first
                placed = True
                break
        if not placed:
            raise RuntimeError(f"cannot place reciprocal ISL edge {first}-{second}")
    return core.Topology(adjacency)


def _base_orbit() -> dict[str, Any]:
    return {
        "satellites": 8,
        "planes": 1,
        "altitude_km": ALTITUDE_KM,
        "inclination_deg": 0.0,
        "min_elevation_deg": 0.0,
        "geometry_loss": False,
        "max_isl_intra_km": 20_000.0,
        "max_isl_inter_km": 20_000.0,
    }


def _scenario_config(
    *,
    routing: str,
    duration_s: float,
    isl_rate_bps: int = ISL_RATE_BPS,
    isl_buffer_bits: int = ISL_BUFFER_BITS,
    control: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    links = {
        "isl": {
            "rate_model": "constant",
            "constant_bps": isl_rate_bps,
            "buffer_bits": isl_buffer_bits,
            "drop_policy": "drop_tail",
        },
        "uplink": {
            "rate_model": "constant",
            "constant_bps": ACCESS_RATE_BPS,
            "buffer_bits": 1_000_000,
            "drop_policy": "drop_tail",
        },
        "downlink": {
            "rate_model": "constant",
            "constant_bps": ACCESS_RATE_BPS,
            "buffer_bits": 1_000_000,
            "drop_policy": "drop_tail",
        },
    }
    return {
        "duration_s": duration_s,
        "seed": 7,
        "routing": routing,
        "orbit": _base_orbit(),
        "links": links,
        "control": dict(control) if control is not None else {"enabled": False},
        "routing_params": {"attempt_isl_admission": True},
        "max_hops": 16,
        "packet_pool_capacity": 512,
    }


def _run_simulation(
    config: Mapping[str, Any],
    cells: Sequence[Sequence[float]],
    arrivals: Sequence[Sequence[Any]],
    *,
    ephemeris: Any,
    topology: Any,
) -> dict[str, Any]:
    from .runner import create_simulation

    simulation = create_simulation(
        config,
        cells,
        arrivals,
        ephemeris=ephemeris,
        topology=topology,
    )
    simulation.run_until(float(config["duration_s"]))
    summary = simulation.finalize()
    return dict(summary)


# ---------------------------------------------------------------------------
# Check rows and Markdown rendering
# ---------------------------------------------------------------------------


def make_check(
    check_id: str,
    item: str,
    expected: str,
    actual: str,
    *,
    error: str = "0",
    passed: bool | None = None,
    section: str = "",
    detail: str = "",
) -> dict[str, Any]:
    """Create one uniformly shaped audit check row."""

    if passed is None:
        passed = expected == actual and error in ("0", "0.0", "0.000000")
    return {
        "id": str(check_id),
        "section": str(section),
        "item": str(item),
        "expected": str(expected),
        "actual": str(actual),
        "error": str(error),
        "passed": bool(passed),
        "detail": str(detail),
    }


def numeric_check(
    check_id: str,
    item: str,
    *,
    expected_value: float,
    actual_value: float,
    tolerance: float,
    unit: str = "",
    expected_text: str | None = None,
    actual_text: str | None = None,
    error_text: str | None = None,
    section: str = "",
    detail: str = "",
) -> dict[str, Any]:
    """Create a numeric check row and compare with an explicit tolerance."""

    difference = abs(float(actual_value) - float(expected_value))
    passed = math.isfinite(difference) and difference <= float(tolerance)
    suffix = f" {unit}" if unit else ""
    return make_check(
        check_id,
        item,
        expected_text
        if expected_text is not None
        else f"{float(expected_value):.9f}{suffix}",
        actual_text
        if actual_text is not None
        else f"{float(actual_value):.9f}{suffix}",
        error=error_text
        if error_text is not None
        else f"{difference:.9f}{suffix}",
        passed=passed,
        section=section,
        detail=detail,
    )


def _fmt_ms(seconds: float) -> str:
    return f"{seconds * 1000.0:.6f} ms"


def render_check_table(checks: Sequence[Mapping[str, Any]]) -> str:
    """Render the mandated 5-column Markdown audit table."""

    lines = [
        "| 核验项 | 手算理论值 | 仿真器实测值 | 误差 | 结论(PASS/FAIL) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for check in checks:
        status = "PASS" if bool(check.get("passed")) else "FAIL"
        item = str(check.get("item", "")).replace("|", "\\|")
        expected = str(check.get("expected", "")).replace("|", "\\|")
        actual = str(check.get("actual", "")).replace("|", "\\|")
        error = str(check.get("error", "")).replace("|", "\\|")
        lines.append(f"| {item} | {expected} | {actual} | {error} | {status} |")
    return "\n".join(lines)


def _overall_status(checks: Sequence[Mapping[str, Any]]) -> tuple[bool, str]:
    passed = bool(checks) and all(bool(check.get("passed")) for check in checks)
    return passed, "全部通过（PASS）" if passed else "存在失败（FAIL）"


def build_ledger_markdown(checks: Sequence[Mapping[str, Any]]) -> str:
    """Build the Chinese Markdown report for verifier 2."""

    passed, verdict = _overall_status(checks)
    short_prop = short_hop_propagation_s()
    lines = [
        "# 《8 星小图算术验钞流水账》",
        "",
        f"> 总结论：**{verdict}**",
        "",
        "## 一眼看懂的手算底稿",
        "",
        "- 图：A=0 → B=1 → D=3 → F=5 → G=6 → H=7 为短支路（5 跳，每跳圆心角 30°）；"
        "A=0 → C=2 → E=4 → F=5 为长支路（每跳圆心角 60°、120°、90°）。",
        f"- 8 颗星位于半径 R = {ORBIT_RADIUS_KM:.3f} km 的赤道圆上（地面高度 {ALTITUDE_KM:.3f} km），"
        f"光速 c = {LIGHT_KM_PER_S} km/s。",
        f"- 30° 短支路单跳弦长 d = 2R·sin(15°) = {_chord_km(30.0):.9f} km；"
        f"单跳传播时延 d/c = {short_prop * 1000.0:.9f} ms。",
        f"- 1 Mb/s 星间链路、{PACKET_BITS} bit 包：单跳串行化 = {PACKET_BITS}/{ISL_RATE_BPS} = "
        f"{isl_serialization_s() * 1000.0:.3f} ms；短支路 5 跳手算时延 "
        f"5×(串行化+传播) = {_fmt_ms(short_path_theoretical_delay_s())}。",
        f"- 地面上下行链路按 1 Tb/s 配置、星下点距离仅 {ALTITUDE_KM:.3f} km，"
        f"上下行合计理论附加时延约 {access_overhead_theoretical_s() * 1e9:.3f} ns，"
        "远小于 10 µs 判定容差，故不改变 5 跳手算公式。",
        f"- 缓存边界：{ISL_BUFFER_BITS} bit 缓存 = 2 个等待中的 {PACKET_BITS} bit 包；"
        "首包正在 1 Mb/s 链路上发送（1 ms），0/0.1/0.2/0.3 ms 连发 4 包时，"
        "前 3 包进入系统、第 4 包在尾部队列满时被 `isl_queue_full` 丢弃。",
        "- 所有仿真均由真实 `_leo_core` 执行；无拥塞场景关闭控制面，避免控制比特干扰手算。",
        "",
        "## 验钞流水账",
        "",
        render_check_table(checks),
        "",
        "## 结论",
        "",
        f"- 自动判定：**{verdict}**",
        f"- 通过项：{sum(1 for c in checks if c.get('passed'))}/{len(checks)}",
        "",
    ]
    return "\n".join(lines)


def build_twin_markdown(checks: Sequence[Mapping[str, Any]]) -> str:
    """Build the Chinese Markdown report for verifier 3."""

    passed, verdict = _overall_status(checks)
    lines = [
        "# 《双胞胎反事实盲测成绩单》",
        "",
        f"> 总结论：**{verdict}**",
        "",
        "## 盲测设计（人工 8 星双支路拓扑上的因果隔离验钞）",
        "",
        "- 世界甲：只有探针包（A 星下点 → H 星下点，flow_id=0）。",
        "- 世界乙：同一时刻、同一探针包，另在**短支路首跳 A→B** 注入突发流塞满真实队列；只改变物理队列，不改变策略的合法输入。",
        "",
        "### 测试 (a)：纯物理 `shortest_propagation` 队列盲双胞胎（短支路直接打拥塞）",
        "",
        "- 世界乙直接把突发流打在探针的**短支路首跳 A→B** 上（10 kb/s、2000 bit 缓存 → 满队列等待 200 ms，显著大于长支路多出的 ~55 ms 传播时延），且故意开启控制面、实时本地遥测与默认 `attempt_isl_admission=False`。",
        "- 若路由策略偷读实时队列（如阳性作弊对照 `shortest_delay`），会立刻避开满队列的 A→B 改走长支路 A→C→E→F→G→H 并送达（判定 FAIL）；",
        "- 真正队列盲的 `shortest_propagation` 在世界甲沿短支路送达、在世界乙仍坚持发往 A→B 并在物理执行层因队列真实已满而 `isl_queue_full` 丢弃（判定 PASS）。",
        "",
        "### 测试 (b)：严格 50 ms 快照模式 + `ddv` 双胞胎（短支路快照窗口内突塞）",
        "",
        "- 两世界在 t=0 ms 捕获同一份空队列快照；控制周期 50 ms，下一拍快照在 50 ms。",
        "- 世界乙在 t=5 ms 注入 4 包突发流塞满 A→B 队列（1 包占线 100 ms + 2 包填满 2000 bit 缓存）；探针在 t=10 ms（下一拍快照前）发出。",
        "- 探针在 `ddv` 下依据 0 ms 快照仍沿与世界甲相同的 A→B 方向尝试发送；物理执行层中，"
        "世界甲真实送达，世界乙因 A→B 队列真实已满而被 `isl_queue_full` 丢弃"
        "（阳性对照：将遥测改为 `live` 后探针会改走长支路并送达，本测试将其拦截为 FAIL；"
        "策略层零读取实时队列由 C++ 源码隔离与单元测试共同保障）。",
        "",
        "## 盲测成绩单",
        "",
        render_check_table(checks),
        "",
        "## 结论",
        "",
        f"- 自动判定：**{verdict}**",
        f"- 通过项：{sum(1 for c in checks if c.get('passed'))}/{len(checks)}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Verifier 2: 8-satellite arithmetic ledger
# ---------------------------------------------------------------------------


def run_eight_sat_ledger() -> dict[str, Any]:
    """Run verifier 2 against the real native simulation core."""

    core = _require_core()
    ephemeris = _build_ephemeris(core)
    topology = _build_topology(core)
    checks: list[dict[str, Any]] = []
    observed: dict[str, Any] = {}

    # (a) No-congestion shortest-propagation hand arithmetic.
    config_a = _scenario_config(routing="shortest_propagation", duration_s=0.2)
    arrivals_a = [(0.01, 0, 1, PACKET_BITS, 0)]
    summary_a = _run_simulation(
        config_a, CELLS_A_H, arrivals_a, ephemeris=ephemeris, topology=topology
    )
    ledger_a = summary_a["ledger"]
    expected_delay = short_path_theoretical_delay_s()
    actual_delay = float(summary_a["mean_delay_s"])
    actual_hops = float(summary_a["mean_hops"])
    delivery_rate = float(summary_a["steady_delivery_rate"])
    delay_tolerance = 1.0e-5
    observed["a"] = {
        "expected_delay_s": expected_delay,
        "mean_delay_s": actual_delay,
        "mean_hops": actual_hops,
        "steady_delivery_rate": delivery_rate,
        "ledger_packets": list(ledger_a["packets"]),
    }

    checks.append(
        numeric_check(
            "a_hops",
            "(a) 无拥塞最短传播选路跳数",
            expected_value=float(len(SHORT_PATH) - 1),
            actual_value=actual_hops,
            tolerance=1.0e-6,
            unit="跳",
            expected_text=f"{len(SHORT_PATH) - 1} 跳",
            actual_text=f"{actual_hops:.6f} 跳",
            error_text=f"{abs(actual_hops - (len(SHORT_PATH) - 1)):.6f} 跳",
            section="a",
            detail="短支路 A→B→D→F→G→H 共 5 条 ISL",
        )
    )
    checks.append(
        numeric_check(
            "a_delay",
            "(a) 端到端时延 = 5×(串行化+单跳传播)",
            expected_value=expected_delay,
            actual_value=actual_delay,
            tolerance=delay_tolerance,
            expected_text=f"{_fmt_ms(expected_delay)}（手算 5×(1 ms+{short_hop_propagation_s() * 1000.0:.6f} ms)）",
            actual_text=_fmt_ms(actual_delay),
            error_text=_fmt_ms(abs(actual_delay - expected_delay)),
            section="a",
            detail="容差 10 µs；上下行附加时延约 9 ns",
        )
    )
    checks.append(
        make_check(
            "a_delivery",
            "(a) 无拥塞送达率",
            "100.0000%",
            f"{delivery_rate * 100.0:.4f}%",
            error="0.0000%",
            passed=(
                abs(delivery_rate - 1.0) <= 1.0e-9
                and int(ledger_a["packets"][0]) == 1
                and int(ledger_a["packets"][6]) == 0
            ),
            section="a",
            detail=f"ledger 送达={ledger_a['packets'][0]}，在系统={ledger_a['packets'][6]}",
        )
    )

    # (b) 4-packet burst FIFO boundary, per-packet queuing delays, and conservation.
    from .runner import run_policy

    config_b = _scenario_config(routing="shortest_propagation", duration_s=0.2)
    arrivals_b = [
        (index * 0.0001, 0, 1, PACKET_BITS, 0) for index in range(4)
    ]
    summary_b = dict(
        run_policy(
            config_b,
            CELLS_A_H,
            arrivals_b,
            (),
            device="cpu",
            ephemeris=ephemeris,
            topology=topology,
            probe_flow_ids=[0],
        )
    )
    ledger_b = summary_b["ledger"]
    packets_b = [int(value) for value in ledger_b["packets"]]
    bits_b = [int(value) for value in ledger_b["bits"]]
    emitted_b = int(ledger_b["emitted_packets"])
    emitted_bits_b = int(ledger_b["emitted_bits"])
    non_delivered_b = sum(packets_b[1:6])
    total_packets_b = packets_b[0] + non_delivered_b + packets_b[6]
    total_bits_b = sum(bits_b)
    rows_b = list(summary_b["probe_trace"]["rows"])
    expected_burst_fates = ["delivered", "delivered", "delivered", "isl_queue_full"]
    actual_burst_fates = [str(row["fate"]) for row in rows_b]
    expected_burst_delays = [
        expected_delay + 0.0,
        expected_delay + 0.0009,
        expected_delay + 0.0018,
    ]
    actual_burst_delays = [
        float(row["one_way_delay_s"])
        for row in rows_b[:3]
        if row.get("one_way_delay_s") is not None
    ]
    max_burst_delay_err = (
        max(
            abs(act - exp)
            for act, exp in zip(actual_burst_delays, expected_burst_delays)
        )
        if len(actual_burst_delays) == 3
        else math.inf
    )
    observed["b"] = {
        "ledger_packets": packets_b,
        "ledger_bits": bits_b,
        "emitted_packets": emitted_b,
        "emitted_bits": emitted_bits_b,
        "arrivals": arrivals_b,
        "per_packet_fates": actual_burst_fates,
        "per_packet_delays_s": actual_burst_delays,
        "max_burst_delay_err_s": max_burst_delay_err,
    }

    checks.append(
        make_check(
            "b_per_packet_fifo",
            "(b) 4 包突发逐包命运与 FIFO 排队时延（0 / +0.9 / +1.8 ms，第 4 包尾丢）",
            "seq0-2 delivered (+0/+0.9/+1.8 ms), seq3 isl_queue_full",
            f"fates={actual_burst_fates}，最大时延误差={_fmt_ms(max_burst_delay_err)}",
            error=_fmt_ms(max_burst_delay_err),
            passed=(
                actual_burst_fates == expected_burst_fates
                and len(actual_burst_delays) == 3
                and max_burst_delay_err <= delay_tolerance
            ),
            section="b",
            detail="逐包核对排队序号、串行化等待时延与第 4 包精确定点尾丢",
        )
    )

    checks.append(
        numeric_check(
            "b_delivered",
            "(b) 4 包突发 FIFO 送达包数",
            expected_value=3.0,
            actual_value=float(packets_b[0]),
            tolerance=0.0,
            unit="包",
            expected_text="3 包",
            actual_text=f"{packets_b[0]} 包",
            error_text=f"{abs(packets_b[0] - 3)} 包",
            section="b",
            detail="0, 0.1, 0.2, 0.3 ms 连发 4 包",
        )
    )
    checks.append(
        numeric_check(
            "b_tail_drop",
            "(b) 4 包突发第 4 包尾丢数（isl_queue_full）",
            expected_value=1.0,
            actual_value=float(packets_b[1]),
            tolerance=0.0,
            unit="包",
            expected_text="1 包",
            actual_text=f"{packets_b[1]} 包",
            error_text=f"{abs(packets_b[1] - 1)} 包",
            section="b",
            detail=f"其他丢包 fate 合计={sum(packets_b[2:6])}",
        )
    )
    checks.append(
        make_check(
            "b_packet_conservation",
            "(b) 突发包数严格守恒：delivered + drops + in_system_at_stop",
            f"emitted={emitted_b} 包",
            f"delivered+drops+in_system={total_packets_b} 包"
            f"（{packets_b[0]}+{non_delivered_b}+{packets_b[6]}）",
            error=f"{total_packets_b - emitted_b} 包",
            passed=(total_packets_b == emitted_b and emitted_b == 4),
            section="b",
            detail="ledger 七类 fate 全量求和",
        )
    )
    checks.append(
        make_check(
            "b_bit_conservation",
            "(b) 突发比特严格守恒",
            f"emitted_bits={emitted_bits_b} bit",
            f"sum(ledger.bits)={total_bits_b} bit",
            error=f"{total_bits_b - emitted_bits_b} bit",
            passed=(
                total_bits_b == emitted_bits_b
                and emitted_bits_b == 4 * PACKET_BITS
            ),
            section="b",
            detail="4 × 1,000 bit = 4,000 bit",
        )
    )

    # (c) Horizon-stop conservation with real in_system_at_stop packets.
    config_c = _scenario_config(routing="shortest_propagation", duration_s=0.02)
    arrivals_c = [(0.001, 0, 1, PACKET_BITS, 0)]
    summary_c = _run_simulation(
        config_c, CELLS_A_H, arrivals_c, ephemeris=ephemeris, topology=topology
    )
    ledger_c = summary_c["ledger"]
    packets_c = [int(value) for value in ledger_c["packets"]]
    bits_c = [int(value) for value in ledger_c["bits"]]
    emitted_c = int(ledger_c["emitted_packets"])
    emitted_bits_c = int(ledger_c["emitted_bits"])
    non_delivered_c = sum(packets_c[1:6])
    total_packets_c = packets_c[0] + non_delivered_c + packets_c[6]
    total_bits_c = sum(bits_c)
    steady_stop_c = int(summary_c.get("steady_in_system_at_stop_packets", -1))
    observed["c"] = {
        "ledger_packets": packets_c,
        "ledger_bits": bits_c,
        "emitted_packets": emitted_c,
        "emitted_bits": emitted_bits_c,
        "steady_in_system_at_stop_packets": steady_stop_c,
    }

    checks.append(
        make_check(
            "c_in_system",
            "(c) 极短 duration_s 截止时刻真实在系统包数",
            "1 包（在途未送达）",
            f"{packets_c[6]} 包（steady={steady_stop_c}）",
            error=f"{abs(packets_c[6] - 1)} 包",
            passed=(packets_c[6] == 1 and steady_stop_c == 1),
            section="c",
            detail=f"duration_s=0.02 s，emit=0.001 s，理论完整时延约 "
            f"{short_path_theoretical_delay_s() * 1000.0:.3f} ms",
        )
    )
    checks.append(
        make_check(
            "c_packet_conservation",
            "(c) 截止时刻包数守恒：delivered + drops + in_system_at_stop == emitted",
            f"emitted={emitted_c} 包",
            f"delivered+drops+in_system={total_packets_c} 包"
            f"（{packets_c[0]}+{non_delivered_c}+{packets_c[6]}）",
            error=f"{total_packets_c - emitted_c} 包",
            passed=(total_packets_c == emitted_c and emitted_c == 1),
            section="c",
            detail="截止时刻只允许把未完成包计入 in_system_at_stop",
        )
    )
    checks.append(
        make_check(
            "c_bit_conservation",
            "(c) 截止时刻比特守恒",
            f"emitted_bits={emitted_bits_c} bit",
            f"sum(ledger.bits)={total_bits_c} bit",
            error=f"{total_bits_c - emitted_bits_c} bit",
            passed=(
                total_bits_c == emitted_bits_c
                and emitted_bits_c == PACKET_BITS
            ),
            section="c",
            detail="1 × 1,000 bit = 1,000 bit",
        )
    )

    passed = all(check["passed"] for check in checks)
    report = build_ledger_markdown(checks)
    return {
        "passed": bool(passed),
        "checks": checks,
        "markdown_report": report,
        "observed": observed,
        "geometry": {
            "orbit_radius_km": ORBIT_RADIUS_KM,
            "short_hop_chord_km": _chord_km(SHORT_HOP_ANGLE_DEG),
            "short_hop_propagation_s": short_hop_propagation_s(),
            "isl_serialization_s": isl_serialization_s(),
            "theoretical_delay_s": short_path_theoretical_delay_s(),
            "long_branch_propagation_s": long_branch_propagation_s(),
        },
    }


# ---------------------------------------------------------------------------
# Verifier 3: Twin-world counterfactual blind tests
# ---------------------------------------------------------------------------


def _probe_rows_equivalent(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
    *,
    atol: float = 1.0e-12,
) -> tuple[bool, float]:
    if len(first) != len(second):
        return False, math.inf
    max_delay_diff = 0.0
    for left, right in zip(first, second):
        for key in ("emit_time_s", "flow_id", "flow_sequence", "fate", "reordered"):
            if left.get(key) != right.get(key):
                return False, math.inf
        left_delay = left.get("one_way_delay_s")
        right_delay = right.get("one_way_delay_s")
        if (left_delay is None) != (right_delay is None):
            return False, math.inf
        if left_delay is not None and right_delay is not None:
            difference = abs(float(left_delay) - float(right_delay))
            max_delay_diff = max(max_delay_diff, difference)
            if difference > atol:
                return False, max_delay_diff
    return True, max_delay_diff


def _mean_probe_delay(rows: Sequence[Mapping[str, Any]]) -> float | None:
    delays = [
        float(row["one_way_delay_s"])
        for row in rows
        if row.get("one_way_delay_s") is not None
    ]
    if len(delays) != len(rows) or not delays:
        return None
    return sum(delays) / len(delays)


def run_twin_world_counterfactual(
    *,
    physical_routing_override: str = "shortest_propagation",
    snapshot_telemetry_override: str = "snapshot",
) -> dict[str, Any]:
    """Run verifier 3 against the real native simulation core.

    Optional override parameters allow negative (cheating positive-control)
    tests to inject queue-aware routing (``shortest_delay``) or ``live``
    telemetry and assert that the verifier catches them with ``passed=False``.
    """

    core = _require_core()
    ephemeris = _build_ephemeris(core)
    topology = _build_topology(core)
    checks: list[dict[str, Any]] = []
    observed: dict[str, Any] = {}

    from .runner import run_policy

    # ------------------------------------------------------------------
    # (a) Pure physical shortest_propagation queue-blind twin test:
    #     Congest the SHORT branch A->B directly (10 kb/s, 2000-bit buffer ->
    #     200 ms queue wait > 55 ms long-branch extra propagation delay) with
    #     live control plane enabled. Any queue-reading policy (e.g.
    #     shortest_delay) detours to A->C->E->F->G->H and delivers (FAIL);
    #     only a truly queue-blind policy still picks A->B and hits physical
    #     isl_queue_full (PASS).
    # ------------------------------------------------------------------
    physical_control = {
        "enabled": True,
        "trigger": "periodic",
        "interval_s": 0.05,
        "local_telemetry_mode": "live",
        "enable_ddv": False,
        "vis_k": 4,
        "packet_bits": 1,
        "ttl_s": 0.5,
    }
    config_physical = _scenario_config(
        routing=physical_routing_override,
        duration_s=2.0,
        isl_rate_bps=10_000,
        isl_buffer_bits=ISL_BUFFER_BITS,
        control=physical_control,
    )
    # Intentionally leave attempt_isl_admission=False here so that default
    # legal_actions() masking is ALSO tested (shortest_propagation must remain
    # queue-blind even under default attempt_isl_admission=False).
    config_physical["routing_params"] = {"attempt_isl_admission": False}
    probe_physical = [(0.010, 0, 1, PACKET_BITS, 0)]
    short_branch_burst = [
        (0.005 + index * 0.0001, 0, 1, PACKET_BITS, 1) for index in range(4)
    ]
    world_a_physical = dict(
        run_policy(
            config_physical,
            CELLS_A_H,
            probe_physical,
            (),
            device="cpu",
            ephemeris=ephemeris,
            topology=topology,
            probe_flow_ids=[0],
        )
    )
    world_b_physical = dict(
        run_policy(
            config_physical,
            CELLS_A_H,
            list(probe_physical) + short_branch_burst,
            (),
            device="cpu",
            ephemeris=ephemeris,
            topology=topology,
            probe_flow_ids=[0],
        )
    )
    rows_a = list(world_a_physical["probe_trace"]["rows"])
    rows_b = list(world_b_physical["probe_trace"]["rows"])
    phys_fate_a = rows_a[0]["fate"] if rows_a else "missing"
    phys_fate_b = rows_b[0]["fate"] if rows_b else "missing"
    expected_10k_short_delay = (len(SHORT_PATH) - 1) * (
        PACKET_BITS / 10_000.0 + short_hop_propagation_s()
    )
    delay_a_phys = rows_a[0]["one_way_delay_s"] if rows_a else None
    world_b_isl_drops = int(world_b_physical["ledger"]["packets"][1])

    observed["physical_twin"] = {
        "routing": physical_routing_override,
        "world_a_probe_fate": phys_fate_a,
        "world_b_probe_fate": phys_fate_b,
        "world_a_probe_delay_s": delay_a_phys,
        "expected_10k_short_delay_s": expected_10k_short_delay,
        "world_b_isl_queue_full": world_b_isl_drops,
    }

    checks.append(
        make_check(
            "a_world_a_short_branch",
            "(a) 世界甲无拥塞探针沿 5 跳短支路送达（10 kb/s 手算对照）",
            f"delivered，时延≈{_fmt_ms(expected_10k_short_delay)}",
            (
                f"fate={phys_fate_a}，时延={_fmt_ms(float(delay_a_phys))}"
                if delay_a_phys is not None
                else f"fate={phys_fate_a}"
            ),
            error=(
                _fmt_ms(abs(float(delay_a_phys) - expected_10k_short_delay))
                if delay_a_phys is not None
                else "N/A"
            ),
            passed=(
                phys_fate_a == "delivered"
                and delay_a_phys is not None
                and abs(float(delay_a_phys) - expected_10k_short_delay) <= 0.005
            ),
            section="a",
            detail="短支路 5×(100 ms 串行化 + 11.0005 ms 传播) ≈ 555.0 ms",
        )
    )
    checks.append(
        make_check(
            "a_world_b_short_branch_drop",
            "(a) 世界乙短支路 A→B 塞满时仍坚持选短支路并物理尾丢（绝不偷看队列绕长支路）",
            "fate=isl_queue_full（若绕长支路送达则判定作弊 FAIL）",
            f"fate={phys_fate_b}，ledger isl_queue_full={world_b_isl_drops}",
            error="—",
            passed=(phys_fate_b == "isl_queue_full" and world_b_isl_drops >= 2),
            section="a",
            detail="默认 attempt_isl_admission=False + live 控制面下，阳性对照 shortest_delay 会改走长支路并送达从而失败",
        )
    )
    checks.append(
        make_check(
            "a_counterfactual_split",
            "(a) 纯物理双胞胎反事实分裂：甲短支路送达 / 乙短支路尾丢",
            "世界甲 delivered / 世界乙 isl_queue_full",
            f"世界甲 {phys_fate_a} / 世界乙 {phys_fate_b}",
            error="—",
            passed=(phys_fate_a == "delivered" and phys_fate_b == "isl_queue_full"),
            section="a",
            detail="直接把拥塞打在探针必经首跳 A→B，彻底堵死“打错支路让作弊策略蒙混过关”的漏洞",
        )
    )

    # ------------------------------------------------------------------
    # (b) Strict 50 ms snapshot-mode DDV twin test
    # ------------------------------------------------------------------
    snapshot_control = {
        "enabled": True,
        "trigger": "periodic",
        "interval_s": 0.05,
        "local_telemetry_mode": snapshot_telemetry_override,
        "enable_ddv": True,
        "vis_k": 1,
        "packet_bits": 1,
        "ttl_s": 0.5,
    }
    config_snapshot = _scenario_config(
        routing="ddv",
        duration_s=2.0,
        isl_rate_bps=10_000,
        isl_buffer_bits=ISL_BUFFER_BITS,
        control=snapshot_control,
    )
    probe_snapshot = [(0.010, 0, 1, PACKET_BITS, 0)]
    # 4-packet burst at t=5 ms (after the t=0 control frame drains at ~3.3 ms):
    # packet 0 occupies the 10 kb/s wire for 100 ms ([5 ms, 105 ms]), packets 1-2
    # fill the 2,000-bit waiting buffer completely, packet 3 tail-drops, and the
    # probe arriving at t=10 ms deterministically hits a 2,000/2,000 full queue.
    burst_snapshot = [
        (0.005 + index * 0.0001, 0, 1, PACKET_BITS, 1) for index in range(4)
    ]

    world_a_snapshot = dict(
        run_policy(
            config_snapshot,
            CELLS_A_H,
            probe_snapshot,
            (),
            device="cpu",
            ephemeris=ephemeris,
            topology=topology,
            probe_flow_ids=[0],
        )
    )
    world_b_snapshot = dict(
        run_policy(
            config_snapshot,
            CELLS_A_H,
            list(probe_snapshot) + burst_snapshot,
            (),
            device="cpu",
            ephemeris=ephemeris,
            topology=topology,
            probe_flow_ids=[0],
        )
    )
    probe_a = list(world_a_snapshot["probe_trace"]["rows"])
    probe_b = list(world_b_snapshot["probe_trace"]["rows"])
    fate_a = probe_a[0]["fate"] if probe_a else "missing"
    fate_b = probe_b[0]["fate"] if probe_b else "missing"
    snapshot_drops_b = int(world_b_snapshot["ledger"]["packets"][1])
    snapshot_delivered_b = int(world_b_snapshot["ledger"]["packets"][0])
    snapshot_delivered_a = int(world_a_snapshot["ledger"]["packets"][0])
    probe_emitted_a = float(probe_a[0]["emit_time_s"]) if probe_a else math.nan
    probe_emit_before_next_snapshot = probe_emitted_a < float(
        snapshot_control["interval_s"]
    )

    observed["snapshot_twin"] = {
        "probe_emit_time_s": probe_emitted_a,
        "snapshot_interval_s": snapshot_control["interval_s"],
        "world_a_probe_fate": fate_a,
        "world_b_probe_fate": fate_b,
        "world_a_delivered_packets": snapshot_delivered_a,
        "world_b_delivered_packets": snapshot_delivered_b,
        "world_b_isl_queue_full": snapshot_drops_b,
        "world_a_probe_delay_s": (
            probe_a[0]["one_way_delay_s"] if probe_a else None
        ),
    }

    checks.append(
        make_check(
            "b_snapshot_window",
            "(b) 探针发出时刻早于 50 ms 下一拍快照",
            "emit_time_s = 0.010 s < 快照间隔 0.050 s",
            f"emit_time_s = {probe_emitted_a:.3f} s < 快照间隔 "
            f"{float(snapshot_control['interval_s']):.3f} s",
            error="—",
            passed=probe_emit_before_next_snapshot,
            section="b",
            detail="世界甲/乙在 t=0 ms 捕获同一份空队列快照",
        )
    )
    checks.append(
        make_check(
            "b_world_a_delivered",
            "(b) 世界甲探针在物理执行层真实送达",
            "fate=delivered",
            f"fate={fate_a}，ledger delivered={snapshot_delivered_a}",
            error="—",
            passed=(fate_a == "delivered" and snapshot_delivered_a == 1),
            section="b",
            detail="世界甲无 5 ms 突发流，A→B 真实队列为空",
        )
    )
    checks.append(
        make_check(
            "b_world_b_physical_drop",
            "(b) 世界乙探针沿同一 A→B 方向尝试发送后被真实满队列丢弃",
            "fate=isl_queue_full（A→B 真实队列满）",
            f"fate={fate_b}，ledger isl_queue_full={snapshot_drops_b}",
            error="—",
            passed=(fate_b == "isl_queue_full" and snapshot_drops_b >= 1),
            section="b",
            detail="t=0 ms 快照为空，DDV 在 t=10 ms 仍选 A→B；物理层 admits() 失败后尾丢",
        )
    )
    checks.append(
        make_check(
            "b_counterfactual_split",
            "(b) 双胞胎反事实分裂：相同快照与路径尝试，甲送达、乙丢包",
            "世界甲 delivered / 世界乙 isl_queue_full",
            f"世界甲 {fate_a} / 世界乙 {fate_b}",
            error="—",
            passed=(fate_a == "delivered" and fate_b == "isl_queue_full"),
            section="b",
            detail="对照结论：在 A→B 满队列干预下，snapshot DDV 维持原方向并触发真实 isl_queue_full；阳性对照 live DDV 则改走长支路并送达（已由负测试锁定为 FAIL）",
        )
    )

    passed = all(check["passed"] for check in checks)
    report = build_twin_markdown(checks)
    return {
        "passed": bool(passed),
        "checks": checks,
        "markdown_report": report,
        "observed": observed,
    }


# ---------------------------------------------------------------------------
# File output and CLI
# ---------------------------------------------------------------------------


def write_verifier_reports(output_dir: str | Path) -> dict[str, Any]:
    """Run both verifiers and write their Chinese Markdown reports."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    ledger = run_eight_sat_ledger()
    twin = run_twin_world_counterfactual()
    ledger_path = destination / "eight_sat_ledger.md"
    twin_path = destination / "twin_world_counterfactual.md"
    ledger_path.write_text(ledger["markdown_report"], encoding="utf-8")
    twin_path.write_text(twin["markdown_report"], encoding="utf-8")
    return {
        "ledger": ledger,
        "twin": twin,
        "paths": {
            "ledger": str(ledger_path),
            "twin": str(twin_path),
        },
        "passed": bool(ledger["passed"] and twin["passed"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the two paper-audit verifiers and write Markdown reports."
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="paper_audit_reports",
        help="directory for eight_sat_ledger.md and twin_world_counterfactual.md",
    )
    args = parser.parse_args(argv)
    result = write_verifier_reports(args.output_dir)
    for label, key in (("8-star ledger", "ledger"), ("twin-world", "twin")):
        status = "PASS" if result[key]["passed"] else "FAIL"
        print(f"{label}: {status}")
    print(f"ledger report: {result['paths']['ledger']}")
    print(f"twin report:   {result['paths']['twin']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
