"""Controlled Linux TCP corridor replay over two network namespaces.

This harness validates the S8 trace on every platform.  It only creates
network state on Linux after explicit confirmation, runs ``iperf3`` inside
private ``netns``/``veth`` endpoints shaped by ``tc netem``, and removes every
resource in a ``finally`` block.  macOS performs data validation only and
records an explicit skip; it never emulates TCP.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .scenarios import (
    NativeProbeTraceRow,
    ReplayTraceRow,
    ScenarioError,
    load_native_probe_trace,
    load_replay_trace,
    validate_native_probe_trace,
    validate_replay_trace,
)


class ReplayError(RuntimeError):
    """Raised when a requested isolated replay cannot be executed safely."""


@dataclass(frozen=True, slots=True)
class TraceSegment:
    start_s: float
    end_s: float
    delay_ms: float | None
    raw_p50_delay_ms: float | None
    delay_floor_applied: bool
    jitter_ms: float | None
    loss_percent: float
    reorder_percent: float
    sample_count: int
    delivered_count: int
    dropped_count: int

    def as_mapping(self) -> dict[str, float | int | None]:
        return {
            "start_s": self.start_s,
            "end_s": self.end_s,
            "delay_ms": self.delay_ms,
            "raw_p50_delay_ms": self.raw_p50_delay_ms,
            "delay_floor_applied": self.delay_floor_applied,
            "jitter_ms": self.jitter_ms,
            "loss_percent": self.loss_percent,
            "reorder_percent": self.reorder_percent,
            "sample_count": self.sample_count,
            "delivered_count": self.delivered_count,
            "dropped_count": self.dropped_count,
        }


def _positive_finite(value: Any, *, path: str) -> float:
    if type(value) not in (int, float):
        raise ReplayError(f"{path} must be a finite number, not {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ReplayError(f"{path} must be finite and > 0")
    return result


def _nonnegative_finite(value: Any, *, path: str) -> float:
    if type(value) not in (int, float):
        raise ReplayError(f"{path} must be a finite number, not {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ReplayError(f"{path} must be finite and >= 0")
    return result


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ReplayError("cannot take a quantile of an empty sequence")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


TraceEvidenceRow = ReplayTraceRow | NativeProbeTraceRow


def _validate_evidence_rows(rows: Sequence[TraceEvidenceRow]) -> None:
    if all(isinstance(row, NativeProbeTraceRow) for row in rows):
        validate_native_probe_trace(rows)
        return
    if all(isinstance(row, ReplayTraceRow) for row in rows):
        validate_replay_trace(rows)
        return
    raise ReplayError("trace cannot mix native probe rows and legacy replay rows")


def _row_time_s(row: TraceEvidenceRow) -> float:
    return row.emit_time_s if isinstance(row, NativeProbeTraceRow) else row.t_s


def _row_delay_s(row: TraceEvidenceRow) -> float | None:
    if not row.delivered:
        return None
    if isinstance(row, NativeProbeTraceRow):
        return row.one_way_delay_s
    return row.one_way_delay_ms / 1000.0


def compile_trace_segments(
    rows: Sequence[TraceEvidenceRow],
    *,
    window_s: float = 0.050,
    max_segments: int = 1000,
) -> tuple[TraceSegment, ...]:
    """Compile per-packet trace evidence into bounded netem control windows.

    This is segment-level replay, not an assertion of packet-for-packet netem
    equivalence.  Each window retains median delay, p10-p90 spread, delivery
    loss and reorder fraction, and records exactly how many trace rows it used.
    """

    _validate_evidence_rows(rows)
    window_s = _positive_finite(window_s, path="window_s")
    if type(max_segments) is not int or max_segments < 1:
        raise ReplayError("max_segments must be a positive integer")
    buckets: dict[int, list[TraceEvidenceRow]] = {}
    for row in rows:
        buckets.setdefault(
            int(math.floor((_row_time_s(row) + 1e-12) / window_s)), []
        ).append(row)
    if len(buckets) > max_segments:
        raise ReplayError(
            f"trace would produce {len(buckets)} netem windows > max_segments={max_segments}"
        )
    segments: list[TraceSegment] = []
    for bucket in sorted(buckets):
        bucket_rows = buckets[bucket]
        delivered_rows = [row for row in bucket_rows if row.delivered]
        delays = [
            delay_s * 1000.0
            for row in delivered_rows
            if (delay_s := _row_delay_s(row)) is not None
        ]
        if len(delays) != len(delivered_rows):
            raise ReplayError("delivered trace row is missing its one-way delay")
        if delays:
            p10 = _quantile(delays, 0.10)
            p50 = _quantile(delays, 0.50)
            p90 = _quantile(delays, 0.90)
            raw_p50_delay_ms: float | None = p50
            delay_floor_applied = p50 < 0.100
            delay_ms: float | None = max(0.100, p50)
            jitter_ms: float | None = max(0.0, (p90 - p10) * 0.5)
        else:
            raw_p50_delay_ms = None
            delay_floor_applied = False
            delay_ms = None
            jitter_ms = None
        reordered = sum(1 for row in delivered_rows if row.reordered)
        count = len(bucket_rows)
        delivered_count = len(delivered_rows)
        dropped_count = count - delivered_count
        segments.append(
            TraceSegment(
                start_s=bucket * window_s,
                end_s=(bucket + 1) * window_s,
                delay_ms=delay_ms,
                raw_p50_delay_ms=raw_p50_delay_ms,
                delay_floor_applied=delay_floor_applied,
                jitter_ms=jitter_ms,
                loss_percent=max(
                    0.0, min(100.0, 100.0 * dropped_count / count)
                ),
                reorder_percent=max(
                    0.0,
                    min(
                        100.0,
                        100.0 * reordered / delivered_count,
                    ),
                )
                if delivered_count
                else 0.0,
                sample_count=count,
                delivered_count=delivered_count,
                dropped_count=dropped_count,
            )
        )
    return tuple(segments)


def _netem_args(segment: TraceSegment) -> list[str]:
    arguments = [
        "tc",
        "qdisc",
        "replace",
        "dev",
        "{server_if}",
        "root",
        "netem",
    ]
    if segment.delay_ms is not None:
        if segment.jitter_ms is None:
            raise ReplayError("netem delay segment is missing jitter aggregation")
        arguments.extend(
            [
                "delay",
                f"{segment.delay_ms:.3f}ms",
                f"{segment.jitter_ms:.3f}ms",
            ]
        )
    elif segment.loss_percent < 100.0:
        raise ReplayError("netem cannot synthesize delay for a partially delivered window")
    arguments.extend(["loss", f"{segment.loss_percent:.5f}%"])
    if segment.reorder_percent > 0:
        arguments.extend(
            ["reorder", f"{segment.reorder_percent:.5f}%", "50%"]
        )
    return arguments


def _command_text(command: Sequence[str]) -> str:
    return " ".join(command)


def _run(
    command: Sequence[str],
    *,
    timeout_s: float,
    log: list[dict[str, Any]],
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    timeout_s = _positive_finite(timeout_s, path="timeout_s")
    started = time.monotonic()
    completed = subprocess.run(
        list(command),
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    log.append(
        {
            "command": _command_text(command),
            "returncode": completed.returncode,
            "elapsed_s": time.monotonic() - started,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }
    )
    if check and completed.returncode != 0:
        raise ReplayError(
            f"command failed ({completed.returncode}): {_command_text(command)}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return completed


def _namespaces() -> tuple[str, str, str, str]:
    suffix = f"{os.getpid() % 10000:04d}"
    client_ns = f"leo2gc{suffix}"
    server_ns = f"leo2gs{suffix}"
    client_if = f"lc{suffix}"
    server_if = f"ls{suffix}"
    if max(map(len, (client_ns, server_ns, client_if, server_if))) > 15:
        raise ReplayError("generated netns/veth name exceeds Linux IFNAMSIZ")
    return client_ns, server_ns, client_if, server_if


def _exec(ns: str, *command: str) -> list[str]:
    return ["ip", "netns", "exec", ns, *command]


def _setup_namespaces(
    *,
    client_ns: str,
    server_ns: str,
    client_if: str,
    server_if: str,
    log: list[dict[str, Any]],
) -> None:
    commands = [
        ["ip", "netns", "add", client_ns],
        ["ip", "netns", "add", server_ns],
        ["ip", "link", "add", client_if, "type", "veth", "peer", "name", server_if],
        ["ip", "link", "set", client_if, "netns", client_ns],
        ["ip", "link", "set", server_if, "netns", server_ns],
        _exec(client_ns, "ip", "addr", "add", "10.253.0.1/24", "dev", client_if),
        _exec(server_ns, "ip", "addr", "add", "10.253.0.2/24", "dev", server_if),
        _exec(client_ns, "ip", "link", "set", "lo", "up"),
        _exec(client_ns, "ip", "link", "set", client_if, "up"),
        _exec(server_ns, "ip", "link", "set", "lo", "up"),
        _exec(server_ns, "ip", "link", "set", server_if, "up"),
    ]
    for command in commands:
        _run(command, timeout_s=10.0, log=log)


def _cleanup_namespaces(
    *,
    client_ns: str,
    server_ns: str,
    client_if: str,
    server_if: str,
    log: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cleanup_log: list[dict[str, Any]] = []
    # Deleting a namespace also removes interfaces that were moved into it.
    # Delete the peer interface explicitly only if setup failed before the move.
    for command in (
        ["ip", "netns", "del", client_ns],
        ["ip", "netns", "del", server_ns],
        ["ip", "link", "del", client_if],
        ["ip", "link", "del", server_if],
    ):
        # ENOENT is acceptable during idempotent cleanup; all other nonzero
        # statuses remain visible in the report.
        _run(command, timeout_s=10.0, log=cleanup_log, check=False)
    return cleanup_log


def _apply_segment(
    *,
    server_ns: str,
    server_if: str,
    segment: TraceSegment,
    log: list[dict[str, Any]],
) -> None:
    command = _netem_args(segment)
    command = [server_if if item == "{server_if}" else item for item in command]
    _run(_exec(server_ns, *command), timeout_s=10.0, log=log)


def _parse_iperf_client(
    stdout: str,
    *,
    expected_bytes: int | None = None,
) -> dict[str, Any]:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ReplayError(f"iperf3 client did not return JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReplayError("iperf3 client JSON root must be an object")
    if "error" in payload:
        raise ReplayError(f"iperf3 error: {payload['error']}")

    def mapping(parent: dict[str, Any], key: str, path: str) -> dict[str, Any]:
        value = parent.get(key)
        if not isinstance(value, dict):
            raise ReplayError(f"iperf3 JSON is missing object field {path}")
        return value

    def number(
        parent: dict[str, Any],
        key: str,
        path: str,
        *,
        integer: bool = False,
        positive: bool = False,
    ) -> float:
        if key not in parent:
            raise ReplayError(f"iperf3 JSON is missing required field {path}")
        value = parent[key]
        if integer:
            if type(value) is not int:
                raise ReplayError(f"iperf3 field {path} must be an integer")
            result = float(value)
        else:
            if type(value) not in (int, float):
                raise ReplayError(f"iperf3 field {path} must be numeric")
            result = float(value)
        valid = result > 0.0 if positive else result >= 0.0
        if not math.isfinite(result) or not valid:
            qualifier = "positive" if positive else "non-negative"
            raise ReplayError(f"iperf3 field {path} must be finite and {qualifier}")
        return result

    end = mapping(payload, "end", "end")
    sent = mapping(end, "sum_sent", "end.sum_sent")
    received = mapping(end, "sum_received", "end.sum_received")
    bytes_sent = number(sent, "bytes", "end.sum_sent.bytes", integer=True, positive=True)
    bytes_received = number(
        received,
        "bytes",
        "end.sum_received.bytes",
        integer=True,
        positive=True,
    )
    received_bps = number(
        received,
        "bits_per_second",
        "end.sum_received.bits_per_second",
        positive=True,
    )
    retransmits = number(sent, "retransmits", "end.sum_sent.retransmits", integer=True)
    timesecs = (
        number(received, "seconds", "end.sum_received.seconds", positive=True)
        if "seconds" in received
        else number(payload, "timesecs", "timesecs", positive=True)
    )
    if bytes_received > bytes_sent:
        raise ReplayError(
            "iperf3 received bytes exceed sent bytes: "
            f"{int(bytes_received)} > {int(bytes_sent)}"
        )
    if expected_bytes is not None:
        if type(expected_bytes) is not int or expected_bytes <= 0:
            raise ReplayError("expected_bytes must be a positive integer")
        if int(bytes_sent) != expected_bytes:
            raise ReplayError(
                f"iperf3 bytes_sent={int(bytes_sent)} does not match "
                f"requested transfer_bytes={expected_bytes}"
            )
    expected_mbps = bytes_received * 8.0 / timesecs / 1_000_000.0
    reported_mbps = received_bps / 1_000_000.0
    tolerance_mbps = max(0.5, expected_mbps * 0.10)
    if abs(reported_mbps - expected_mbps) > tolerance_mbps:
        raise ReplayError(
            "iperf3 goodput is inconsistent with received bytes and timesecs: "
            f"reported={reported_mbps:.6f} Mbps, expected={expected_mbps:.6f} Mbps, "
            f"tolerance={tolerance_mbps:.6f} Mbps"
        )
    packet_estimate = max(1.0, bytes_sent / 1448.0)
    return {
        "bytes_sent": int(bytes_sent),
        "bytes_received": int(bytes_received),
        "goodput_mbps": reported_mbps,
        "expected_goodput_mbps_from_bytes_time": expected_mbps,
        "retransmits": int(retransmits),
        "retransmission_rate_per_packet_est": retransmits / packet_estimate,
        "iperf_timesecs": timesecs,
        "retransmission_metric_note": "packet count estimated with 1448-byte MSS",
    }


def _trace_coverage(
    segments: Sequence[TraceSegment], applied_at_s: Sequence[float], observed_until_s: float,
) -> dict[str, Any]:
    ends = [*applied_at_s[1:], observed_until_s]
    exposure = [max(0.0, min(end, observed_until_s) - start)
                for start, end in zip(applied_at_s, ends, strict=True)]
    installed = len(applied_at_s) == len(segments)
    final_declared_s = segments[-1].end_s - segments[-1].start_s
    return {
        "segments_applied": len(applied_at_s),
        "all_segments_applied": installed,
        "segment_applied_at_s": list(applied_at_s),
        "segment_observed_s": exposure,
        "trace_observed_until_s": observed_until_s,
        "trace_window_covered": installed and all(value > 0.0 for value in exposure)
            and exposure[-1] >= final_declared_s,
    }


def _run_one_cc(
    *,
    cc: str,
    segments: Sequence[TraceSegment],
    server_ns: str,
    client_ns: str,
    server_if: str,
    transfer_bytes: int,
    finish_timeout_s: float,
    log: list[dict[str, Any]],
) -> dict[str, Any]:
    port = str(5201 + os.getpid() % 1000)
    _apply_segment(server_ns=server_ns, server_if=server_if, segment=segments[0], log=log)
    server = subprocess.Popen(
        _exec(server_ns, "iperf3", "-s", "-1", "-J", "-p", port),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Let the one-shot server enter listen state before the client starts.
        time.sleep(0.10)
        client_command = _exec(
            client_ns,
            "iperf3",
            "-c",
            "10.253.0.2",
            "-p",
            port,
            "-n",
            str(transfer_bytes),
            "-C",
            cc,
            "-J",
            "--connect-timeout",
            "2000",
        )
        client = subprocess.Popen(
            client_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        started = time.monotonic()
        last_confirmed_alive_s = 0.0
        applied_at_s = [0.0]
        next_segment = 1
        try:
            while True:
                elapsed = time.monotonic() - started
                if client.poll() is not None:
                    break
                last_confirmed_alive_s = elapsed
                while next_segment < len(segments) and elapsed >= segments[next_segment].start_s:
                    _apply_segment(
                        server_ns=server_ns,
                        server_if=server_if,
                        segment=segments[next_segment],
                        log=log,
                    )
                    applied_at_s.append(time.monotonic() - started)
                    next_segment += 1
                if elapsed > finish_timeout_s:
                    client.kill()
                    client.wait(timeout=2.0)
                    raise ReplayError(f"iperf3 {cc} exceeded finish_timeout_s={finish_timeout_s}")
                time.sleep(0.005)
            client_stdout, client_stderr = client.communicate(timeout=5.0)
            wall_fct_s = time.monotonic() - started
            log.append(
                {
                    "command": _command_text(client_command),
                    "returncode": client.returncode,
                    "elapsed_s": wall_fct_s,
                    "stdout": client_stdout[-8000:],
                    "stderr": client_stderr[-8000:],
                }
            )
            if client.returncode != 0:
                raise ReplayError(
                    f"iperf3 {cc} failed ({client.returncode}): {client_stderr.strip()}"
                )
            server_stdout, server_stderr = server.communicate(timeout=5.0)
            log.append(
                {
                    "command": "server iperf3",
                    "returncode": server.returncode,
                    "stdout": server_stdout[-8000:],
                    "stderr": server_stderr[-8000:],
                }
            )
            if server.returncode != 0:
                raise ReplayError(
                    f"iperf3 server failed ({server.returncode}): {server_stderr.strip()}"
                )
            result = _parse_iperf_client(client_stdout, expected_bytes=transfer_bytes)
            result.update(
                {
                    "cc": cc,
                    "wall_fct_s": wall_fct_s,
                    **_trace_coverage(
                        segments, applied_at_s,
                        min(last_confirmed_alive_s, result["iperf_timesecs"]),
                    ),
                }
            )
            return result
        finally:
            if client.poll() is None:
                client.kill()
                client.wait(timeout=2.0)
    finally:
        if server.poll() is None:
            server.kill()
            server.wait(timeout=2.0)


def _trace_is_native(path: Path) -> bool:
    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("schema") == "leo-native-probe-trace-v1":
                return True
            rows = payload.get("rows") if isinstance(payload, dict) else payload
            return bool(
                isinstance(rows, list)
                and rows
                and isinstance(rows[0], dict)
                and "emit_time_s" in rows[0]
            )
        if suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as handle:
                fieldnames = csv.DictReader(handle).fieldnames or []
            return "emit_time_s" in fieldnames
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayError(f"cannot inspect trace {path}: {exc}") from exc
    return False


def _load_trace_evidence(path: str | Path) -> tuple[TraceEvidenceRow, ...]:
    source = Path(path)
    if _trace_is_native(source):
        return load_native_probe_trace(source)
    return load_replay_trace(source)


def _available_congestion_controls() -> frozenset[str]:
    path = Path("/proc/sys/net/ipv4/tcp_available_congestion_control")
    try:
        text = path.read_text(encoding="ascii").strip()
    except OSError as exc:
        raise ReplayError(f"cannot read {path}: {exc}") from exc
    controls = frozenset(token for token in text.split() if token)
    if not controls:
        raise ReplayError(f"{path} is empty")
    return controls


_CAP_NET_ADMIN_BIT = 12


def _cap_net_admin_status() -> dict[str, Any]:
    path = Path("/proc/self/status")
    try:
        text = path.read_text(encoding="ascii")
    except OSError as exc:
        raise ReplayError(f"cannot read {path}: {exc}") from exc
    cap_line = next((line for line in text.splitlines() if line.startswith("CapEff:")), None)
    if cap_line is None:
        raise ReplayError(f"{path} has no CapEff field")
    value_text = cap_line.split(":", 1)[1].strip()
    try:
        cap_eff = int(value_text, 16)
    except ValueError as exc:
        raise ReplayError(f"{path} has invalid CapEff={value_text!r}") from exc
    return {
        "path": str(path),
        "cap_eff_hex": f"{cap_eff:016x}",
        "cap_net_admin_bit": _CAP_NET_ADMIN_BIT,
        "cap_net_admin": bool(cap_eff & (1 << _CAP_NET_ADMIN_BIT)),
    }


def _looks_like_cap_net_admin_failure(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "operation not permitted",
            "permission denied",
            "cap_net_admin",
        )
    )


def run_replay(
    trace_path: str | Path,
    *,
    confirm_isolated: bool = False,
    check_only: bool = False,
    congestion_controls: Sequence[str] = ("cubic", "bbr"),
    transfer_bytes: int = 8 * 1024 * 1024,
    window_s: float = 0.050,
    max_segments: int = 1000,
    finish_timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Validate a trace and optionally run the isolated Linux replay."""

    rows = _load_trace_evidence(trace_path)
    segments = compile_trace_segments(rows, window_s=window_s, max_segments=max_segments)
    controls = tuple(congestion_controls)
    if not controls or any(type(item) is not str or item not in ("cubic", "bbr", "reno") for item in controls):
        raise ReplayError("congestion_controls must be a non-empty subset of cubic,bbr,reno")
    if type(transfer_bytes) is not int or transfer_bytes <= 0:
        raise ReplayError("transfer_bytes must be a positive integer")
    finish_timeout_s = _positive_finite(finish_timeout_s, path="finish_timeout_s")
    report: dict[str, Any] = {
        "status": "validated",
        "platform": platform.system(),
        "trace": str(Path(trace_path)),
        "trace_schema": (
            "native_probe_v1"
            if rows and all(isinstance(row, NativeProbeTraceRow) for row in rows)
            else "legacy_replay_v1"
        ),
        "trace_rows": len(rows),
        "trace_segments": [segment.as_mapping() for segment in segments],
        "segments_requested": len(segments),
        "congestion_controls": list(controls),
        "transfer_bytes": transfer_bytes,
        "finish_timeout_s": finish_timeout_s,
        "scope_note": (
            "netem windows are compiled from trace evidence; exact packet-level "
            "scheduling is not claimed"
        ),
        "initial_condition_note": (
            "the first trace window is applied before iperf3 starts; if its "
            "start_s is nonzero, the preceding unobserved state is not replayed"
        ),
    }
    if platform.system() != "Linux":
        report.update(
            {
                "status": "skipped",
                "reason": "linux_netns_required",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
                "message": "Trace data validated; macOS cannot provide netns/tc measurements.",
            }
        )
        return report
    if check_only:
        report.update(
            {
                "status": "skipped",
                "reason": "check_only",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
            }
        )
        return report
    if not confirm_isolated:
        report.update(
            {
                "status": "skipped",
                "reason": "confirmation_required",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
                "message": "Pass --confirm-isolated to allow private netns/veth/tc creation.",
            }
        )
        return report
    if os.geteuid() != 0:
        report.update(
            {
                "status": "skipped",
                "reason": "permission_denied_root_required",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
                "message": "No sudo or host-network fallback is attempted.",
            }
        )
        return report
    try:
        capability = _cap_net_admin_status()
    except ReplayError as exc:
        report.update(
            {
                "status": "skipped",
                "reason": "permission_denied_cap_net_admin",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
                "capability_check_error": str(exc),
                "stderr": str(exc),
            }
        )
        return report
    report["capability_check"] = capability
    if not capability["cap_net_admin"]:
        report.update(
            {
                "status": "skipped",
                "reason": "permission_denied_cap_net_admin",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
                "message": "Root alone is insufficient; CAP_NET_ADMIN is required.",
            }
        )
        return report
    missing = [tool for tool in ("ip", "tc", "iperf3") if shutil.which(tool) is None]
    if missing:
        report.update(
            {
                "status": "skipped",
                "reason": "required_tool_missing",
                "tcp_measurement_status": "skipped",
                "missing_tools": missing,
                "tcp_measurement_claimed": False,
            }
        )
        return report
    try:
        available_controls = _available_congestion_controls()
    except ReplayError as exc:
        report.update(
            {
                "status": "skipped",
                "reason": "congestion_control_probe_unavailable",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
                "error": str(exc),
            }
        )
        return report
    unavailable_controls = sorted(set(controls) - set(available_controls))
    if unavailable_controls:
        report.update(
            {
                "status": "skipped",
                "reason": "congestion_control_unavailable",
                "tcp_measurement_status": "skipped",
                "requested_controls": list(controls),
                "available_controls": sorted(available_controls),
                "unavailable_controls": unavailable_controls,
                "tcp_measurement_claimed": False,
            }
        )
        return report

    client_ns, server_ns, client_if, server_if = _namespaces()
    setup_log: list[dict[str, Any]] = []
    run_log: list[dict[str, Any]] = []
    cleanup_log: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    caught: Exception | None = None
    try:
        _setup_namespaces(
            client_ns=client_ns,
            server_ns=server_ns,
            client_if=client_if,
            server_if=server_if,
            log=setup_log,
        )
        for cc in controls:
            measurements.append(
                _run_one_cc(
                    cc=cc,
                    segments=segments,
                    server_ns=server_ns,
                    client_ns=client_ns,
                    server_if=server_if,
                    transfer_bytes=transfer_bytes,
                    finish_timeout_s=finish_timeout_s,
                    log=run_log,
                )
            )
    except Exception as exc:
        caught = exc
    finally:
        cleanup_log = _cleanup_namespaces(
            client_ns=client_ns,
            server_ns=server_ns,
            client_if=client_if,
            server_if=server_if,
            log=cleanup_log,
        )
    cleanup_failures = [
        item
        for item in cleanup_log
        if item["returncode"] != 0 and "Cannot find device" not in item.get("stderr", "")
    ]
    partial_measurements = [
        measurement
        for measurement in measurements
        if not measurement["trace_window_covered"]
    ]
    complete_measurements = caught is None and not cleanup_failures and not partial_measurements
    report.update(
        {
            "isolation": {
                "client_namespace": client_ns,
                "server_namespace": server_ns,
                "client_veth": client_if,
                "server_veth": server_if,
            },
            "setup_log": setup_log,
            "run_log": run_log,
            "cleanup_log": cleanup_log,
            "cleanup_failures": cleanup_failures,
            "measurements": measurements,
            "partial_measurements": len(partial_measurements),
            "tcp_measurement_status": (
                "failed"
                if caught is not None
                else "cleanup_failed"
                if cleanup_failures
                else "partial"
                if partial_measurements
                else "completed"
            ),
            "tcp_measurement_claimed": complete_measurements,
        }
    )
    permission_failure = (
        caught is not None and _looks_like_cap_net_admin_failure(str(caught))
    )
    if permission_failure and not cleanup_failures:
        preserved_stderr = "\n".join(
            item.get("stderr", "")
            for item in (*setup_log, *run_log)
            if item.get("stderr")
        )
        report.update(
            {
                "status": "skipped",
                "reason": "permission_denied_cap_net_admin",
                "tcp_measurement_status": "skipped",
                "tcp_measurement_claimed": False,
                "error": str(caught),
                "stderr": preserved_stderr,
            }
        )
    elif caught is not None:
        report.update({"status": "failed", "reason": type(caught).__name__, "error": str(caught)})
    elif cleanup_failures:
        report.update({"status": "cleanup_failed", "reason": "isolated resources may remain"})
    elif partial_measurements:
        unapplied = any(not measurement["all_segments_applied"] for measurement in partial_measurements)
        report.update(
            {
                "status": "partial",
                "reason": "not_all_trace_segments_applied" if unapplied else "trace_tail_not_covered",
                "message": "At least one iperf3 run did not observe the full replay trace window.",
            }
        )
    else:
        report.update({"status": "completed"})
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, help="S8 JSON or CSV trace")
    parser.add_argument("--report", help="optional JSON report path")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--confirm-isolated", action="store_true")
    parser.add_argument("--cc", action="append", default=None, choices=("cubic", "bbr", "reno"))
    parser.add_argument("--transfer-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--window-s", type=float, default=0.050)
    parser.add_argument("--max-segments", type=int, default=1000)
    parser.add_argument("--finish-timeout-s", type=float, default=60.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = run_replay(
            args.trace,
            confirm_isolated=args.confirm_isolated,
            check_only=args.check_only,
            congestion_controls=tuple(args.cc or ("cubic", "bbr")),
            transfer_bytes=args.transfer_bytes,
            window_s=args.window_s,
            max_segments=args.max_segments,
            finish_timeout_s=args.finish_timeout_s,
        )
    except (ReplayError, ScenarioError) as exc:
        report = {"status": "failed", "error": str(exc), "tcp_measurement_claimed": False}
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if report["status"] in ("completed", "skipped") else 1


__all__ = [
    "ReplayError",
    "TraceSegment",
    "compile_trace_segments",
    "main",
    "run_replay",
]


if __name__ == "__main__":
    raise SystemExit(main())
