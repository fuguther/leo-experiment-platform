"""Compact, event-driven evidence for baseline routing experiments.

The full receipt path retains the kernel's raw event lists, but a large
multi-scenario matrix cannot afford dozens of gigabyte-scale ledgers in every
cell.  This module keeps the scientific inputs needed for offline analysis:
all packet fates, per-hop service records, topology snapshots, decision
aggregates (or full decisions in representative cells), and exact
queue-state integrals over fixed windows.

All classes implement only output sinks consumed by the kernel.  They never
feed a value back into routing, timing, admission, or fates.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from typing import Iterable


_ACTIONS = ("deliver", "N", "S", "E", "W")
_THRESHOLDS = (0.5, 0.7, 0.8)


class AgeHistogram:
    """Streaming millisecond histogram with explicit overflow accounting."""

    def __init__(self, *, max_ms: int = 2000, bin_ms: int = 1):
        self.max_ms = int(max_ms)
        self.bin_ms = int(bin_ms)
        self.bins = [0] * (self.max_ms // self.bin_ms + 1)
        self.count = 0
        self.overflow = 0
        self.total_ms = 0.0
        self.maximum_ms = None

    def add(self, value_ms: float) -> None:
        value = max(0.0, float(value_ms))
        self.count += 1
        self.total_ms += value
        self.maximum_ms = value if self.maximum_ms is None \
            else max(self.maximum_ms, value)
        index = int(value // self.bin_ms)
        if index >= len(self.bins):
            self.overflow += 1
            index = len(self.bins) - 1
        self.bins[index] += 1

    def _quantile(self, fraction: float) -> float | None:
        if not self.count:
            return None
        target = max(1, math.ceil(fraction * self.count))
        cumulative = 0
        for index, count in enumerate(self.bins):
            cumulative += count
            if cumulative >= target:
                # Report the upper edge of a one-millisecond bucket.  Overflow
                # values use the observed maximum and are flagged separately.
                return min(self.maximum_ms, (index + 1) * self.bin_ms)
        return self.maximum_ms

    def summary(self) -> dict:
        return {
            "count": self.count,
            "mean_ms": self.total_ms / self.count if self.count else None,
            "p50_ms": self._quantile(0.50),
            "p95_ms": self._quantile(0.95),
            "p99_ms": self._quantile(0.99),
            "max_ms": self.maximum_ms,
            "overflow_count": self.overflow,
            "bin_ms": self.bin_ms,
        }


class DecisionAggregator:
    """Bounded-memory decision summary, with optional raw JSONL evidence."""

    def __init__(self, *, raw_path: Path | None = None,
                 traffic_classes: dict[int, str] | None = None):
        self.raw_path = None if raw_path is None else Path(raw_path)
        self._raw = None
        self._traffic_classes = traffic_classes or {}
        self.decisions = 0
        self.kinds = Counter()
        self.actions = Counter()
        self.kind_actions: dict[str, Counter] = defaultdict(Counter)
        self.class_actions: dict[str, Counter] = defaultdict(Counter)
        self.admissible_counts = Counter()
        self.invalid_choices = 0
        self.obs_modes = Counter()
        self.no_neighbour_observations = 0
        self.forward_decisions = 0
        self.forward_switches = 0
        self.forward_switch_opportunities = 0
        self.neighbour_age = AgeHistogram()
        self._last_forward_action: dict[int, str] = {}
        if self.raw_path is not None:
            self.raw_path.parent.mkdir(parents=True, exist_ok=True)
            self._raw = gzip.open(
                self.raw_path, "wt", encoding="utf-8", compresslevel=1)

    def append(self, row: dict) -> None:
        self.decisions += 1
        kind = str(row.get("kind") or "unknown")
        chosen = str(row.get("chosen") or "unknown")
        candidates = [str(item) for item in row.get("candidates") or ()]
        pid = row.get("pid")
        self.kinds[kind] += 1
        self.actions[chosen] += 1
        self.kind_actions[kind][chosen] += 1
        traffic_class = self._traffic_classes.get(pid, "unknown")
        self.class_actions[traffic_class][chosen] += 1
        self.admissible_counts[len(candidates)] += 1
        if chosen not in candidates:
            self.invalid_choices += 1
        self.obs_modes[str(row.get("obs_mode") or "unknown")] += 1
        observation = row.get("observation_at_start") or {}
        neighbours = observation.get("neighbours") or {}
        if not neighbours:
            self.no_neighbour_observations += 1
        for neighbour in neighbours.values():
            age = neighbour.get("age_s")
            if isinstance(age, (int, float)) and not isinstance(age, bool):
                self.neighbour_age.add(float(age) * 1000.0)
        if kind == "forward" and isinstance(pid, int):
            self.forward_decisions += 1
            previous = self._last_forward_action.get(pid)
            if previous is not None:
                self.forward_switch_opportunities += 1
                if previous != chosen:
                    self.forward_switches += 1
            self._last_forward_action[pid] = chosen
        if self._raw is not None:
            self._raw.write(json.dumps(
                row, sort_keys=True, separators=(",", ":"),
                allow_nan=False) + "\n")

    def summary(self) -> dict:
        return {
            "decisions": self.decisions,
            "forward_decisions": self.forward_decisions,
            "kinds": dict(sorted(self.kinds.items())),
            "actions": dict(sorted(self.actions.items())),
            "kind_actions": {
                key: dict(sorted(value.items()))
                for key, value in sorted(self.kind_actions.items())
            },
            "traffic_class_actions": {
                key: dict(sorted(value.items()))
                for key, value in sorted(self.class_actions.items())
            },
            "admissible_action_counts": {
                str(key): value
                for key, value in sorted(self.admissible_counts.items())
            },
            "invalid_choices": self.invalid_choices,
            "obs_modes": dict(sorted(self.obs_modes.items())),
            "no_neighbour_observations": self.no_neighbour_observations,
            "forward_action_switches": self.forward_switches,
            "forward_switch_opportunities": self.forward_switch_opportunities,
            "forward_action_switch_rate": (
                self.forward_switches / self.forward_switch_opportunities
                if self.forward_switch_opportunities else None),
            "neighbour_age": self.neighbour_age.summary(),
            "raw_decisions_path": (
                None if self.raw_path is None else self.raw_path.name),
        }

    def close(self) -> None:
        if self._raw is not None:
            self._raw.close()
            self._raw = None


class QueueStateAggregator:
    """Exact ISL queue integrals plus fixed-window time weighting.

    The kernel emits one post-transition resource tuple for every queue-state
    change.  Intervals between changes are therefore exact state durations;
    they do not depend on candidate queries or policy sampling.
    """

    def __init__(self, *, buffer_bits: int, window_s: float = 0.02,
                 thresholds: Iterable[float] = _THRESHOLDS,
                 raw_path: Path | None = None):
        if buffer_bits <= 0:
            raise ValueError("buffer_bits must be positive")
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self.buffer_bits = int(buffer_bits)
        self.window_s = float(window_s)
        self.thresholds = tuple(float(value) for value in thresholds)
        self._last: dict[str, dict] = {}
        self._summary: dict[str, dict] = {}
        self._windows: dict[tuple[str, int], dict] = {}
        self.topology_snapshots = 0
        self.raw_path = None if raw_path is None else Path(raw_path)
        self._raw = None
        if self.raw_path is not None:
            self.raw_path.parent.mkdir(parents=True, exist_ok=True)
            self._raw = gzip.open(
                self.raw_path, "wt", encoding="utf-8", compresslevel=1)

    def append(self, event) -> None:
        if not isinstance(event, tuple):
            raise TypeError("resource event must be a tuple")
        if event and event[0] == "topology":
            self.topology_snapshots += 1
            return
        if len(event) != 11:
            raise ValueError("unexpected ISL resource event shape")
        (at, sat, direction, peer, generation, retired, data_bits,
         ctrl_bits, in_service, phase, pid) = event
        now = float(at)
        link_id = f"isl:{int(sat)}->{int(peer)}"
        state = {
            "at": now, "sat": int(sat), "direction": str(direction),
            "peer": int(peer), "generation": int(generation),
            "retired": bool(retired), "data_bits": int(data_bits),
            "ctrl_bits": int(ctrl_bits), "in_service": bool(in_service),
            "phase": str(phase), "trigger_pid": pid,
        }
        if self._raw is not None:
            self._raw.write(json.dumps({
                **state, "link_id": link_id,
                "queued_data_bits": int(data_bits),
                "queued_control_bits": int(ctrl_bits),
                "queued_total_bits": int(data_bits) + int(ctrl_bits),
                "buffer_bits": self.buffer_bits,
            }, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        previous = self._last.get(link_id)
        if previous is not None:
            self._observe_interval(link_id, previous, now)
        self._last[link_id] = state

    def _summary_for(self, link_id: str, state: dict) -> dict:
        item = self._summary.get(link_id)
        if item is None:
            item = {
                "link_id": link_id,
                "sat": state["sat"], "direction": state["direction"],
                "peer": state["peer"],
                "generation_max": state["generation"],
                "observed_event_count": 0,
                "observed_duration_s": 0.0,
                "area_data_bits_s": 0.0,
                "area_ctrl_bits_s": 0.0,
                "area_total_bits_s": 0.0,
                "in_service_s": 0.0,
                "max_data_bits": 0,
                "max_ctrl_bits": 0,
                "max_total_bits": 0,
                "time_above": {value: 0.0 for value in self.thresholds},
                "retired_time_s": 0.0,
            }
            self._summary[link_id] = item
        return item

    def _observe_interval(self, link_id: str, state: dict, end: float) -> None:
        start = float(state["at"])
        duration = float(end) - start
        if duration <= 0.0:
            return
        item = self._summary_for(link_id, state)
        data_bits = int(state["data_bits"])
        ctrl_bits = int(state["ctrl_bits"])
        total_bits = data_bits + ctrl_bits
        area_data = data_bits * duration
        area_ctrl = ctrl_bits * duration
        area_total = total_bits * duration
        item["observed_event_count"] += 1
        item["observed_duration_s"] += duration
        item["area_data_bits_s"] += area_data
        item["area_ctrl_bits_s"] += area_ctrl
        item["area_total_bits_s"] += area_total
        item["generation_max"] = max(item["generation_max"], state["generation"])
        item["max_data_bits"] = max(item["max_data_bits"], data_bits)
        item["max_ctrl_bits"] = max(item["max_ctrl_bits"], ctrl_bits)
        item["max_total_bits"] = max(item["max_total_bits"], total_bits)
        if state["in_service"]:
            item["in_service_s"] += duration
        if state["retired"]:
            item["retired_time_s"] += duration
        ratio = total_bits / self.buffer_bits
        for threshold in self.thresholds:
            if ratio > threshold:
                item["time_above"][threshold] += duration

        cursor = start
        while cursor < float(end) - 1e-12:
            index = int(math.floor(cursor / self.window_s))
            window_end = min(float(end), (index + 1) * self.window_s)
            if window_end <= cursor + 1e-15:
                # Binary floating point can place an exact boundary a few ulps
                # below the next quotient.  Advance to the next window instead
                # of emitting a zero-length interval forever.
                index += 1
                window_end = min(float(end), (index + 1) * self.window_s)
            overlap = window_end - cursor
            key = (link_id, index)
            window = self._windows.get(key)
            if window is None:
                window = {
                    "link_id": link_id, "window_index": index,
                    "window_start_s": index * self.window_s,
                    "window_end_s": (index + 1) * self.window_s,
                    "sat": state["sat"], "direction": state["direction"],
                    "peer": state["peer"],
                    "coverage_s": 0.0,
                    "data_area_bits_s": 0.0,
                    "ctrl_area_bits_s": 0.0,
                    "total_area_bits_s": 0.0,
                    "in_service_s": 0.0,
                    "max_total_bits": 0,
                    "event_count": 0,
                }
                self._windows[key] = window
            window["coverage_s"] += overlap
            window["data_area_bits_s"] += data_bits * overlap
            window["ctrl_area_bits_s"] += ctrl_bits * overlap
            window["total_area_bits_s"] += total_bits * overlap
            window["in_service_s"] += overlap if state["in_service"] else 0.0
            window["max_total_bits"] = max(window["max_total_bits"], total_bits)
            window["event_count"] += 1
            cursor = window_end

    def finalize(self, stop_time_s: float) -> None:
        for link_id, state in self._last.items():
            self._observe_interval(link_id, state, float(stop_time_s))

    def close(self) -> None:
        if self._raw is not None:
            self._raw.close()
            self._raw = None

    def summary_rows(self) -> list[dict]:
        return [self._summary[key] for key in sorted(self._summary)]

    @property
    def window_count(self) -> int:
        return len(self._windows)

    def iter_window_rows(self):
        for key in sorted(self._windows):
            item = self._windows[key]
            coverage = item["coverage_s"]
            row = dict(item)
            row["mean_data_bits"] = (
                item["data_area_bits_s"] / coverage if coverage else None)
            row["mean_ctrl_bits"] = (
                item["ctrl_area_bits_s"] / coverage if coverage else None)
            row["mean_total_bits"] = (
                item["total_area_bits_s"] / coverage if coverage else None)
            row["mean_occupancy_ratio"] = (
                row["mean_total_bits"] / self.buffer_bits
                if coverage else None)
            row["complete_window"] = bool(
                coverage >= self.window_s - 1e-12)
            yield row

    def window_rows(self) -> list[dict]:
        return list(self.iter_window_rows())


def _region_for_link(link_id: str, primary: set[str], backup: set[str]) -> str:
    if link_id in primary:
        return "R0"
    if link_id in backup:
        return "R1"
    return "R2"


def _path_edge_ids(path, edge_ids=None) -> set[str]:
    out = {str(item) for item in (edge_ids or ())}
    if isinstance(path, dict):
        path = path.get("path") or ()
    for edge in path or ():
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            out.add(f"isl:{int(edge[0])}->{int(edge[1])}")
    return out


def build_region_map(scenario: dict, link_ids: Iterable[str]) -> dict:
    """Tag links using the scenario's frozen reference and backup paths."""
    metadata = scenario.get("corridor_metadata") or {}
    primary_meta = metadata.get("primary") or {}
    backup_meta = metadata.get("backup") or {}
    primary = _path_edge_ids(
        primary_meta.get("reference_path"), [primary_meta.get("edge_id")])
    backup = _path_edge_ids(backup_meta.get("path"), backup_meta.get("edge_ids"))
    # A physical edge cannot occupy two disjoint regions in one frozen map.
    backup -= primary
    rows = []
    for link_id in sorted(set(link_ids) | primary | backup):
        region = _region_for_link(link_id, primary, backup)
        distance = 0 if region == "R0" else 1 if region == "R1" else 2
        rows.append({
            "link_id": str(link_id),
            "region_tag": region,
            "dist_to_R0_hops": distance,
        })
    return {
        "schema": "leo-exogenous-regions/v1",
        "definition": {
            "source": "scenario.corridor_metadata frozen before routing",
            "R0": "primary minimum-propagation reference path",
            "R1": "frozen backup corridor outside R0",
            "R2": "all other ISL links",
            "strategy_dependent": False,
        },
        "primary_edges": sorted(primary),
        "backup_edges": sorted(backup),
        "links": rows,
    }


def write_csv_gz(path: Path, rows: Iterable[dict], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="",
                   compresslevel=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_packet_classes(path: Path) -> dict[int, dict]:
    out = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            pid = int(row["packet_id"])
            out[pid] = {
                "traffic_class": row.get("traffic_class") or "unknown",
                "layer": row.get("layer") or "unknown",
                "od_phase": row.get("od_phase") or "unknown",
                "source": row.get("source") or "",
                "destination": row.get("destination") or "",
                "flow_id": row.get("flow_id") or "",
                "seq_num": int(row["seq_num"]) if row.get("seq_num") else None,
                "flow_type": row.get("flow_type") or "unknown",
            }
    return out


def packet_outcome_rows(rows: list[dict], result: dict,
                        packet_classes: dict[int, dict]) -> list[dict]:
    """Build one full-cohort row per offered packet from raw simulator events."""
    trace = {int(row["packet_id"]): row for row in rows}
    fates = {int(pid): str(value) for pid, value in result["fates"].items()}
    deliveries = {int(pid): value
                  for pid, value in (result.get("deliveries") or {}).items()}
    ingress: dict[int, float] = {}
    queue_open: dict[int, float] = {}
    queue_wait: defaultdict[int, float] = defaultdict(float)
    propagation: defaultdict[int, float] = defaultdict(float)
    for event in result.get("packet_events") or ():
        pid = event.get("pid")
        if not isinstance(pid, int):
            continue
        if event.get("kind") == "satellite_ingress":
            ingress[pid] = float(event["at"])
        elif event.get("kind") == "queue_enter":
            queue_id = event.get("queue_id")
            if isinstance(queue_id, int):
                queue_open[queue_id] = float(event["at"])
        elif event.get("kind") == "service_start":
            queue_id = event.get("queue_id")
            if isinstance(queue_id, int) and queue_id in queue_open:
                queue_wait[pid] += max(
                    0.0, float(event["at"]) - queue_open.pop(queue_id))
        elif event.get("kind") == "propagation_start":
            propagation[pid] += max(0.0, float(event.get("delay_s", 0.0)))

    tx: defaultdict[int, float] = defaultdict(float)
    successful_isl_hops: Counter[int] = Counter()
    failed_service_windows: Counter[int] = Counter()
    for window in result.get("link_service_windows") or ():
        pid = window.get("pid")
        if not isinstance(pid, int):
            continue
        duration = max(0.0, float(window["end"]) - float(window["start"]))
        if window.get("outcome") == "ok":
            tx[pid] += duration
            if window.get("stage") == "isl":
                successful_isl_hops[pid] += 1
        else:
            failed_service_windows[pid] += 1

    status_map = {
        "DELIVERED": "delivered",
        "ISL_QUEUE_OVERFLOW": "dropped_overflow",
        "HOLDING_QUEUE_OVERFLOW": "dropped_overflow",
        "ACCESS_QUEUE_OVERFLOW": "dropped_overflow",
        "ACCESS_REJECTED": "dropped_access",
        "NO_ROUTE": "dropped_no_route",
        "GEOMETRY_LOSS_IN_FLIGHT": "dropped_link",
        "RANDOM_OUTAGE_IN_FLIGHT": "dropped_link",
        "DATA_DEADLINE_EXPIRED": "dropped_deadline",
        "IN_SYSTEM_AT_STOP": "pending",
    }
    out = []
    for pid in sorted(trace):
        raw = trace[pid]
        meta = packet_classes.get(pid, {})
        fate = fates.get(pid, "IN_SYSTEM_AT_STOP")
        delivery = deliveries.get(pid)
        emit_time = float(raw["emit_time_s"])
        delivered_at = None if delivery is None else float(delivery["delivered_at"])
        path = [] if delivery is None else list(delivery.get("path") or ())
        latency = (None if delivered_at is None else delivered_at - emit_time)
        bits = int(raw["bits"])
        hop_count = max(0, len(path) - 1) if path else successful_isl_hops[pid]
        out.append({
            "pkt_id": pid,
            "flow_id": meta.get("flow_id", ""),
            "seq_num": meta.get("seq_num"),
            "flow_type": meta.get("flow_type", "unknown"),
            "traffic_class": meta.get("traffic_class", "unknown"),
            "layer": meta.get("layer", "unknown"),
            "od_phase": meta.get("od_phase", "unknown"),
            "source": meta.get("source", ""),
            "destination": meta.get("destination", ""),
            "src_grid_id": raw.get("src_grid_id", ""),
            "dst_grid_id": raw.get("dst_grid_id", ""),
            "size_bit": bits,
            "t_gen_s": emit_time,
            "t_ingress_s": ingress.get(pid),
            "status": status_map.get(fate, fate.lower()),
            "raw_fate": fate,
            "t_deliver_s": delivered_at,
            "e2e_delay_s": latency,
            "queue_delay_s": queue_wait[pid],
            "tx_delay_s": tx[pid],
            "prop_delay_s": propagation[pid],
            "hop_count": hop_count,
            "successful_isl_hops": successful_isl_hops[pid],
            "bit_hops_consumed": bits * successful_isl_hops[pid],
            "failed_service_windows": failed_service_windows[pid],
            "path": ">".join(str(value) for value in path),
            "sp_ref_hops": None,
            "detour_flag": None,
        })
    return out


def service_window_rows(result: dict) -> list[dict]:
    rows = []
    fates = {int(pid): str(value) for pid, value in result["fates"].items()}
    for index, window in enumerate(result.get("link_service_windows") or ()):
        start = float(window["start"])
        end = float(window["end"])
        pid = int(window["pid"])
        rows.append({
            "window_index": index,
            "pid": pid,
            "status": fates.get(pid),
            "stage": window.get("stage"),
            "link_id": window.get("link_id"),
            "start_s": start,
            "end_s": end,
            "duration_s": max(0.0, end - start),
            "rate_bps": window.get("rate_bps"),
            "capacity_bits": window.get("capacity_bits"),
            "bits": window.get("bits"),
            "served_bits": window.get("served_bits"),
            "outcome": window.get("outcome"),
        })
    return rows


def available_window_rows(result: dict) -> list[dict]:
    rows = []
    for index, window in enumerate(result.get("link_available_windows") or ()):
        start = float(window["start"])
        end = float(window["end"])
        rows.append({
            "window_index": index,
            "stage": window.get("stage"),
            "link_id": window.get("link_id"),
            "start_s": start,
            "end_s": end,
            "duration_s": max(0.0, end - start),
            "rate_bps": window.get("rate_bps"),
            "capacity_bits": window.get("capacity_bits"),
        })
    return rows


def topology_rows(result: dict) -> list[dict]:
    rows = []
    for snapshot in result.get("topology_trace") or ():
        peer_by_satellite = snapshot.get("peer_by_satellite") or {}
        for sat, peers in sorted(peer_by_satellite.items(), key=lambda kv: int(kv[0])):
            rows.append({
                "at_s": snapshot.get("at"),
                "reason": snapshot.get("reason"),
                "sat": int(sat),
                "N": peers.get("N"),
                "S": peers.get("S"),
                "E": peers.get("E"),
                "W": peers.get("W"),
            })
    return rows


def enrich_queue_summary(queue_rows: list[dict], result: dict,
                         region_map: dict, stop_time_s: float) -> list[dict]:
    regions = {row["link_id"]: row for row in region_map.get("links") or ()}
    congestion_links = ((result.get("congestion_metrics") or {}).get("links") or {})
    by_link = {row["link_id"]: dict(row) for row in queue_rows}
    all_links = set(by_link) | set(congestion_links) | set(regions)
    duration = max(float(stop_time_s), 1e-12)
    rows = []
    for link_id in sorted(all_links):
        queue = by_link.get(link_id) or {
            "link_id": link_id, "observed_event_count": 0,
            "observed_duration_s": 0.0, "area_data_bits_s": 0.0,
            "area_ctrl_bits_s": 0.0, "area_total_bits_s": 0.0,
            "in_service_s": 0.0, "max_data_bits": 0, "max_ctrl_bits": 0,
            "max_total_bits": 0, "time_above": {value: 0.0 for value in _THRESHOLDS},
            "retired_time_s": 0.0, "sat": None, "direction": None, "peer": None,
            "generation_max": None,
        }
        capacity = congestion_links.get(link_id) or {}
        region = regions.get(link_id) or {
            "region_tag": "R2", "dist_to_R0_hops": 2}
        observed_duration = float(queue["observed_duration_s"])
        area_total = float(queue["area_total_bits_s"])
        row = {
            **queue,
            "region_tag": region["region_tag"],
            "dist_to_R0_hops": region["dist_to_R0_hops"],
            "mean_total_bits_full_horizon": area_total / duration,
            "mean_total_bits_observed": (
                area_total / observed_duration if observed_duration else None),
            "served_bits": capacity.get("served_bits"),
            "available_capacity_bits": capacity.get("available_capacity_bits"),
            "available_time_s": capacity.get("available_time_s"),
            "utilization": capacity.get("utilization"),
            "service_windows": capacity.get("service_windows"),
            "stage": capacity.get("stage") or "isl",
        }
        for threshold in _THRESHOLDS:
            row[f"time_above_{str(threshold).replace('.', '_')}_s"] = float(
                (queue.get("time_above") or {}).get(threshold, 0.0))
        row.pop("time_above", None)
        rows.append(row)
    return rows


def aggregate_regions(link_rows: list[dict], stop_time_s: float) -> list[dict]:
    duration = max(float(stop_time_s), 1e-12)
    out = {}
    for row in link_rows:
        region = row["region_tag"]
        item = out.setdefault(region, {
            "region_tag": region,
            "link_count": 0,
            "observed_link_count": 0,
            "queue_area_data_bits_s": 0.0,
            "queue_area_ctrl_bits_s": 0.0,
            "queue_area_total_bits_s": 0.0,
            "in_service_s": 0.0,
            "served_bits": 0.0,
            "available_capacity_bits": 0.0,
            "time_above_0_5_s": 0.0,
            "time_above_0_7_s": 0.0,
            "time_above_0_8_s": 0.0,
        })
        item["link_count"] += 1
        item["observed_link_count"] += int(
            int(row.get("observed_event_count") or 0) > 0)
        item["queue_area_data_bits_s"] += float(
            row.get("area_data_bits_s") or 0.0)
        item["queue_area_ctrl_bits_s"] += float(
            row.get("area_ctrl_bits_s") or 0.0)
        item["queue_area_total_bits_s"] += float(
            row.get("area_total_bits_s") or 0.0)
        item["in_service_s"] += float(row.get("in_service_s") or 0.0)
        item["served_bits"] += float(row.get("served_bits") or 0.0)
        item["available_capacity_bits"] += float(
            row.get("available_capacity_bits") or 0.0)
        for threshold in _THRESHOLDS:
            key = f"time_above_{str(threshold).replace('.', '_')}_s"
            item[key] += float(row.get(key) or 0.0)
    for item in out.values():
        item["mean_queue_total_bits_full_horizon"] = (
            item["queue_area_total_bits_s"] / duration)
        item["utilization"] = (
            item["served_bits"] / item["available_capacity_bits"]
            if item["available_capacity_bits"] else None)
    return [out[key] for key in sorted(out)]
