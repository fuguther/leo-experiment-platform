#!/usr/bin/env python3
"""Native-kernel cell runner for the eight-algorithm routing experiment."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import resource
import shutil
import statistics
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.leo_sim import config as leo_config
from CODE.experiment_platform import scene_load_calibration as calibration
from CODE.leo_sim import grid, kernel, model, receipt, routing
from CODE.leo_sim.batch import compile_run_trace
from CODE.scripts import pigou_study, stale_state_scenarios


def _pid_of(value):
    if isinstance(value, dict):
        pid = value.get("pid", value.get("trigger_pid"))
        if pid is not None:
            return int(pid)
    if isinstance(value, tuple) and len(value) >= 11:
        return None if value[-1] is None else int(value[-1])
    return None


def _deterministic_sample(pid: int, modulus: int) -> bool:
    if modulus <= 1 or pid < 20:
        return True
    return int.from_bytes(
        hashlib.blake2s(str(int(pid)).encode("ascii"), digest_size=4).digest(),
        "big") % modulus == 0


class SampledEventSink:
    """Deterministic packet-stratified event sample with exhaustive counters."""

    def __init__(self, *, modulus: int = 97, max_records: int = 50_000):
        self.modulus = max(1, int(modulus))
        self.max_records = max(1, int(max_records))
        self.items = []
        self.total = 0
        self.dropped_for_cap = 0
        self.by_milestone = defaultdict(int)
        self.by_action = defaultdict(int)
        self.by_candidate_count = defaultdict(int)
        self.decision_events_total = 0
        self.by_decision_kind = defaultdict(int)
        self.switched_decisions = 0
        self.repeated_decisions = 0
        self.action_legality_violations = 0
        self.missing_observation_summaries = 0
        self._last_action_by_packet = {}

    def append(self, value) -> None:
        self.total += 1
        if isinstance(value, dict):
            key = str(value.get("milestone") or value.get("kind") or "event")
        elif isinstance(value, tuple) and value:
            key = str(value[0])
        else:
            key = type(value).__name__
        self.by_milestone[key] += 1
        if isinstance(value, dict) and value.get("chosen") is not None:
            chosen = str(value["chosen"])
            self.by_action[chosen] += 1
            candidates = list(value.get("candidates") or ())
            if str(value.get("kind")) == "forward" and candidates \
                    and chosen not in candidates:
                self.action_legality_violations += 1
            pid = value.get("pid")
            if str(value.get("kind")) == "forward" and pid is not None:
                key = int(pid)
                previous = self._last_action_by_packet.get(key)
                if previous is not None:
                    if previous != chosen:
                        self.switched_decisions += 1
                    else:
                        self.repeated_decisions += 1
                self._last_action_by_packet[key] = chosen
        if isinstance(value, dict) and value.get("decision_id") is not None:
            self.decision_events_total += 1
            self.by_decision_kind[str(
                value.get("kind") or value.get("milestone") or "decision")] += 1
            self.by_candidate_count[str(len(value.get("candidates") or ()))] += 1
            if value.get("obs") is None:
                self.missing_observation_summaries += 1
        pid = _pid_of(value)
        if pid is not None and not _deterministic_sample(pid, self.modulus):
            return
        if len(self.items) >= self.max_records:
            self.dropped_for_cap += 1
            return
        self.items.append(value)

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def write_jsonl_gz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as stream:
            for value in self.items:
                stream.write(json.dumps(
                    value, allow_nan=False, separators=(",", ":"), default=list) + "\n")

    def summary(self) -> dict:
        return {
            "observed_events": int(self.total),
            "persisted_events": int(len(self.items)),
            "sample_modulus_by_packet_id": int(self.modulus),
            "retention_rule": "packet_id<20 or deterministic_blake2s(pid)%modulus==0",
            "dropped_after_record_cap": int(self.dropped_for_cap),
            "by_milestone": dict(sorted(self.by_milestone.items())),
            "decision_events_total": int(self.decision_events_total),
            "decision_distribution_by_kind": dict(sorted(self.by_decision_kind.items())),
            "action_distribution_all_decisions": dict(sorted(self.by_action.items())),
            "candidate_count_distribution": dict(
                sorted(self.by_candidate_count.items(), key=lambda item: int(item[0]))),
            "switched_decisions": int(self.switched_decisions),
            "repeated_decisions": int(self.repeated_decisions),
            "action_legality_violations": int(self.action_legality_violations),
            "missing_observation_summaries": int(
                self.missing_observation_summaries),
        }


class QueueEventAggregator:
    """Time-weighted directed-ISL queue windows from native queue transitions."""

    THRESHOLDS = (0.5, 0.7, 0.8)

    def __init__(self, window_s: float = 0.02, *, buffer_bits: int | None = None):
        if window_s <= 0:
            raise ValueError("queue window must be > 0")
        if buffer_bits is not None and buffer_bits <= 0:
            raise ValueError("queue buffer must be > 0")
        self.window_s = float(window_s)
        self.buffer_bits = buffer_bits
        self.last = {}
        self.buckets = {}
        self._finalized = None

    @staticmethod
    def _key(event):
        return (int(event[1]), str(event[2]), int(event[3]), int(event[4]))

    def _bucket(self, key, start):
        index = max(0, int(math.floor(
            (float(start) + 1e-12) / self.window_s)))
        bucket_start = index * self.window_s
        bucket = self.buckets.setdefault((key, bucket_start), {
            "duration_s": 0.0, "data_area": 0.0, "control_area": 0.0,
            "max_data_bits": 0, "max_control_bits": 0, "max_total_bits": 0,
            "active_generation_s": 0.0, "retired_generation_s": 0.0,
            "above_s": dict.fromkeys(self.THRESHOLDS, 0.0),
            "excess_occupancy_s": dict.fromkeys(self.THRESHOLDS, 0.0),
            "active_occupancy_durations": {},
            "offered_bits": 0, "accepted_bits": 0, "rejected_bits": 0,
            "overflow_bits": 0, "dequeued_bits": 0, "removed_bits": 0,
        })
        return bucket_start, bucket

    def _integrate(self, key, start, end, data_bits, control_bits, retired):
        cursor = max(0.0, float(start))
        end = max(cursor, float(end))
        while cursor < end:
            bucket_start, bucket = self._bucket(key, cursor)
            boundary = (int(round(bucket_start / self.window_s)) + 1) * self.window_s
            stop = min(end, boundary)
            if stop <= cursor:
                stop = min(end, cursor + self.window_s)
            duration = max(0.0, stop - cursor)
            bucket["duration_s"] += duration
            bucket["data_area"] += duration * float(data_bits)
            bucket["control_area"] += duration * float(control_bits)
            bucket["max_data_bits"] = max(
                bucket["max_data_bits"], int(data_bits))
            bucket["max_control_bits"] = max(
                bucket["max_control_bits"], int(control_bits))
            total = data_bits + control_bits
            bucket["max_total_bits"] = max(bucket["max_total_bits"], total)
            lifetime = "retired_generation_s" if retired else "active_generation_s"
            bucket[lifetime] += duration
            if self.buffer_bits is not None and not retired:
                occupancy = total / self.buffer_bits
                durations = bucket["active_occupancy_durations"]
                durations[total] = durations.get(total, 0.0) + duration
                for threshold in self.THRESHOLDS:
                    if occupancy > threshold:
                        bucket["above_s"][threshold] += duration
                        bucket["excess_occupancy_s"][threshold] += (
                            duration * (occupancy - threshold))
            cursor = stop

    def record_attempt(self, event: dict) -> None:
        """Record real enqueue attempts on the matching directed generation."""
        key = (int(event["sat"]), str(event["direction"]), int(event["peer"]),
               int(event["generation"]))
        _, bucket = self._bucket(key, float(event["at"]))
        bits = int(event["bits"])
        bucket["offered_bits"] += bits
        if event["accepted"]:
            bucket["accepted_bits"] += bits
        else:
            bucket["rejected_bits"] += bits
            if event.get("reason") in {"overflow", "buffer_full"}:
                bucket["overflow_bits"] += bits

    def append(self, event) -> None:
        if not isinstance(event, tuple) or len(event) < 11 or event[0] == "topology":
            return
        at = float(event[0])
        key = self._key(event)
        data_bits = int(event[6])
        control_bits = int(event[7])
        retired = bool(event[5])
        previous = self.last.get(key)
        if previous is not None:
            prev_at, prev_data, prev_control, prev_retired = previous
            self._integrate(
                key, prev_at, at, prev_data, prev_control, prev_retired)
            removed = prev_data + prev_control - data_bits - control_bits
            if removed > 0:
                _, bucket = self._bucket(key, at)
                if event[9] == "dequeue_for_service":
                    bucket["dequeued_bits"] += removed
                else:
                    bucket["removed_bits"] += removed
        if event[9] == "retired_drained":
            self.last.pop(key, None)
        else:
            self.last[key] = (at, data_bits, control_bits, retired)

    def finalize(self, stop_time_s: float):
        if self._finalized is not None:
            return self._finalized
        for key, (at, data_bits, control_bits, retired) in self.last.items():
            self._integrate(
                key, at, float(stop_time_s), data_bits, control_bits, retired)
        rows = []
        for (key, bucket_start), value in sorted(
                self.buckets.items(), key=lambda item: (item[0][1], item[0][0])):
            duration = value["duration_s"]
            if duration <= 0 and not any(value[field] for field in (
                    "offered_bits", "dequeued_bits", "removed_bits")):
                continue
            sat, direction, peer, generation = key
            rows.append({
                "window_start_s": bucket_start,
                "window_s": self.window_s,
                "sat": sat, "direction": direction, "peer": peer,
                "generation": generation,
                "observed_duration_s": duration,
                "buffer_bits": self.buffer_bits,
                "active_generation_s": value["active_generation_s"],
                "retired_generation_s": value["retired_generation_s"],
                "data_queue_bit_seconds": value["data_area"],
                "control_queue_bit_seconds": value["control_area"],
                "mean_data_queue_bits": value["data_area"] / duration if duration else None,
                "mean_control_queue_bits": value["control_area"] / duration if duration else None,
                "mean_total_queue_bits": (
                    (value["data_area"] + value["control_area"]) / duration
                    if duration else None),
                "max_data_queue_bits": value["max_data_bits"],
                "max_control_queue_bits": value["max_control_bits"],
                "max_total_queue_bits": value["max_total_bits"],
                "time_above_threshold_s": (
                    value["above_s"] if self.buffer_bits is not None else None),
                "excess_occupancy_seconds": (
                    value["excess_occupancy_s"] if self.buffer_bits is not None else None),
                "active_duration_by_queue_bits_s": sorted(
                    value["active_occupancy_durations"].items()),
                **{field: value[field] for field in (
                    "offered_bits", "accepted_bits", "rejected_bits",
                    "overflow_bits", "dequeued_bits", "removed_bits")},
                "source": "native_queue_transition_event_time_integral",
            })
        self._finalized = rows
        return rows

class RoutingResourceCapture:
    """Resource event sink for labels, exact attempts, and window aggregates.

    Candidate offers are sampled for labels and full-event retention, while all
    ISL enqueue attempts are retained because they are the local future-arrival
    backbone of the fixed-arrival probe label.  Aggregates use every offer even
    when the raw event is not persisted.
    """

    def __init__(self, *, label_mode: bool, modulus: int = 16,
                 max_attempts: int = 2_000_000,
                 max_full_events: int = 150_000,
                 queue_buffer_bits: int | None = None):
        self.label_mode = bool(label_mode)
        self.modulus = max(1, int(modulus))
        self.max_attempts = max(1, int(max_attempts))
        self.max_full_events = max(1, int(max_full_events))
        self.offers = []
        self.attempts = []
        self.candidate_decisions = []
        self.other_events = []
        self.native_service_events = []
        self.topology_changes = []
        self.dropped_native_events = 0
        self.total_offers = 0
        self.total_attempts = 0
        self.total_rejected_attempts = 0
        self.total_queue_states = 0
        self.event_order = 0
        self.dropped_attempts = 0
        self.dropped_offers = 0
        self.age_samples = []
        self.age_target_requests = 0
        self.age_target_in_band = 0
        self.age_target_fallback = 0
        self.age_target_missing = 0
        self.queue_aggregator = QueueEventAggregator(
            0.02, buffer_bits=queue_buffer_bits)

    def _offer_retained(self, event) -> bool:
        pid = int(event.get("packet_id", -1))
        return bool(not event.get("room", True)) or _deterministic_sample(
            pid, self.modulus)

    def append(self, event) -> None:
        self.event_order += 1
        if isinstance(event, dict):
            # Candidate-query records gain their committed decision identity
            # after this call, so the sink retains the same record.
            event["resource_event_order"] = self.event_order
            kind = str(event.get("kind"))
            if kind == "candidate_offer":
                self._append_offer(event)
            elif kind == "attempt":
                self._append_attempt(event)
            elif kind == "candidate_decision":
                self.candidate_decisions.append(event)
            elif kind == "native_service_event":
                self.native_service_events.append(event)
            elif kind == "topology":
                self.topology_changes.append(float(event.get("at", 0.0)))
                self.other_events.append(event)
            else:
                if len(self.other_events) < self.max_full_events:
                    self.other_events.append(event)
                return
            return
        if isinstance(event, tuple):
            if event and event[0] == "topology":
                if float(event[1]) > 0.0:
                    self.topology_changes.append(float(event[1]))
                self.other_events.append(event)
                return
            self.total_queue_states += 1
            self.queue_aggregator.append(event)
            pid = event[-1] if len(event) >= 11 else None
            if pid is None or _deterministic_sample(int(pid), self.modulus):
                if len(self.other_events) < self.max_full_events:
                    self.other_events.append(event)

    def _append_offer(self, event) -> None:
        self.total_offers += 1
        sat = int(event["sat"])
        direction = str(event["direction"])
        peer = int(event["peer"])
        at = float(event["at"])
        age = event.get("observation_age_ms")
        fallback = bool(event.get("observation_age_fallback"))
        if event.get("observation_age_target_ms") is not None:
            self.age_target_requests += 1
            self.age_target_fallback += int(fallback)
            self.age_target_missing += int(age is None)
            self.age_target_in_band += int(age is not None and not fallback)
        if age is not None:
            self.age_samples.append({
                "at": at, "packet_id": int(event.get("packet_id", -1)),
                "sat": sat, "direction": direction, "peer": peer,
                "age_ms": float(age), "fallback": fallback,
                "generated_at": event.get("observation_generated_at"),
                "received_at": event.get("observation_received_at"),
            })
        if self._offer_retained(event):
            if len(self.offers) < self.max_full_events:
                self.offers.append(event)
            else:
                self.dropped_offers += 1

    def _append_attempt(self, event) -> None:
        self.total_attempts += 1
        self.queue_aggregator.record_attempt(event)
        self.total_rejected_attempts += int(not event["accepted"])
        if len(self.attempts) >= self.max_attempts:
            self.dropped_attempts += 1
            return
        self.attempts.append(event)

    def iter_label_events(self):
        for event in self.offers:
            yield event
        for event in self.candidate_decisions:
            yield event
        for event in self.attempts:
            yield event
        for event in self.native_service_events:
            yield event

    def __iter__(self):
        if self.label_mode:
            return self.iter_label_events()
        return self.iter_persisted_events()

    @staticmethod
    def _event_time(item):
        if isinstance(item, dict):
            return float(item.get("at", 0.0))
        if isinstance(item, tuple) and len(item) > 1:
            return float(item[1])
        return 0.0

    @staticmethod
    def _event_key(item):
        if isinstance(item, dict):
            return str(item.get("kind", ""))
        if isinstance(item, tuple) and item:
            return str(item[0])
        return ""

    def iter_persisted_events(self):
        # Training evidence keeps the attempted-arrival tape for label
        # recomputation. Evaluation keeps a packet-stratified event sample.
        persisted_attempts = self.attempts if self.label_mode else [
            event for event in self.attempts
            if _deterministic_sample(int(event.get("packet_id", -1)), self.modulus)
        ]
        groups = [sorted(values, key=lambda item: (
            self._event_time(item), self._event_key(item)))
            for values in (
                self.other_events, self.candidate_decisions,
                self.offers, persisted_attempts, self.native_service_events)]
        return heapq.merge(*groups, key=lambda item: (
            self._event_time(item), self._event_key(item)))

    def write_jsonl_gz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as stream:
            for event in self.iter_persisted_events():
                stream.write(json.dumps(
                    event, allow_nan=False, separators=(",", ":"), default=list) + "\n")

    def age_summary(self, target_ms: float | None) -> dict:
        ages = [item["age_ms"] for item in self.age_samples]
        fallback = sum(int(item["fallback"]) for item in self.age_samples)
        missing = sum(int(item.get("generated_at") is None) for item in self.age_samples)
        histogram = defaultdict(int)
        for age in ages:
            histogram[str(int(math.floor(age / 5.0) * 5))] += 1
        return {
            "samples": len(ages),
            "source": "candidate_offer_selected_arrived_observation",
            "target_ms": target_ms,
            "mean_ms": statistics.fmean(ages) if ages else None,
            "median_ms": statistics.median(ages) if ages else None,
            "p95_ms": _percentile(ages, 95),
            "max_ms": max(ages) if ages else None,
            "fallback_count": fallback,
            "fallback_rate": fallback / len(ages) if ages else None,
            "missing_age_count": missing,
            "missing_age_rate": missing / len(ages) if ages else None,
            "histogram_5ms": dict(sorted(histogram.items(), key=lambda kv: int(kv[0]))),
            "target_requests_all_offers": int(self.age_target_requests),
            "target_in_band_all_offers": int(self.age_target_in_band),
            "target_fallback_all_offers": int(self.age_target_fallback),
            "target_missing_all_offers": int(self.age_target_missing),
            "target_in_band_rate_all_offers": (
                self.age_target_in_band / self.age_target_requests
                if self.age_target_requests else None),
            "feasibility_status": (
                "NO_TARGET_CONFIGURED" if target_ms is None else
                "NO_OBSERVATIONS" if not self.age_target_requests else
                "OBSERVED_IN_BAND_AND_FALLBACK" if self.age_target_in_band else
                "OBSERVED_NO_IN_BAND_SAMPLE"),
        }

    def queue_windows(self, stop_time_s: float) -> list[dict]:
        return self.queue_aggregator.finalize(stop_time_s)

    def summary(self) -> dict:
        persisted_attempts = len(self.attempts) if self.label_mode else sum(
            1 for event in self.attempts
            if _deterministic_sample(int(event.get("packet_id", -1)), self.modulus))
        return {
            "observed_candidate_offers": int(self.total_offers),
            "persisted_candidate_offers": int(len(self.offers)),
            "observed_attempts": int(self.total_attempts),
            "observed_rejected_attempts": int(self.total_rejected_attempts),
            "persisted_attempts": int(persisted_attempts),
            "observed_queue_states": int(self.total_queue_states),
            "persisted_other_events": int(len(self.other_events)),
            "candidate_decisions": int(len(self.candidate_decisions)),
            "native_service_events": int(len(self.native_service_events)),
            "dropped_native_events": int(self.dropped_native_events),
            "candidate_sample_modulus_by_packet_id": int(self.modulus),
            "candidate_retention_rule": (
                "all queue-rejected offers plus packet_id<20 or "
                "deterministic_blake2s(pid)%modulus==0"),
            "dropped_attempts_after_cap": int(self.dropped_attempts),
            "dropped_offers_after_cap": int(self.dropped_offers),
        }


ALGORITHMS = ("SP", "ANALYTIC", "B4", "B5", "C1", "C2", "C3", "C4")
FOUR = frozenset(pigou_study.FOUR_ALGORITHMS)


def _json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False, default=str) + "\n")
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _constellation_geometry(env: dict):
    """Rebuild the exact Walker geometry from the resolved scenario config."""
    sc = env["scenario"]
    links = env.get("links") or {}
    return model.Constellation(
        num_satellites=int(sc["num_satellites"]),
        num_planes=int(sc["num_planes"]),
        altitude_km=float(sc["altitude_km"]),
        inclination_deg=float(sc["inclination_deg"]),
        min_elevation_deg=float(sc.get("min_elevation_deg", 25.0)),
        max_isl_km=float(links.get("max_isl_km", 6000.0)),
        geometry_epoch_s=float(sc.get("geometry_epoch_s", 0.0)),
    )


def _topology_positions(env: dict, at_s: float = 0.0) -> list[dict]:
    geometry = _constellation_geometry(env)
    rows = []
    for sat in range(geometry.num_satellites):
        lat, lon, alt = geometry.subpoint(sat, float(at_s))
        rows.append({
            "sat": sat,
            "plane": sat // geometry.per_plane,
            "slot_in_plane": sat % geometry.per_plane,
            "lat_deg": float(lat),
            "lon_deg": float(lon),
            "altitude_km": float(alt),
        })
    return rows


def _freeze_exogenous_regions(env: dict, hot_ods) -> dict:
    """Partition the reference graph before any policy can observe or alter it."""
    horizon = float(env["scenario"]["duration_s"])
    cadence = env["topology"]["recompute_interval_s"]
    step = float(cadence or horizon)
    if env["links"].get("scheduled_isl_outages"):
        raise ValueError("scheduled outages require a separate region partition")
    geometry = _constellation_geometry(env)
    count = geometry.num_satellites
    sites = {site.name: grid.grid_center(grid.grid_id(site.lat, site.lon))
             for site in stale_state_scenarios.tracegen.SCENE_B_SITES}
    slices = []
    for index in range(math.ceil(horizon / step)):
        at = index * step
        topology = routing.build_topology(
            geometry, count, env["links"]["isl_dirs"], t=at if cadence else None)
        links = {
            (sat, peer): geometry.isl_range_km(sat, peer, at)
            for sat, ports in topology.items() for peer in ports.values()
            if geometry.isl_available(sat, peer, at)
        }
        r0 = set()
        missing_paths = []
        if hot_ods:
            reference = calibration.ExplicitTopology(
                count, {f"{sat},{peer}": km for (sat, peer), km in links.items()})
            distances, predecessors, _ = calibration.all_pairs_reference(
                reference, at, count)
            visible = {
                name: sorted(
                    (geometry.slant_range_km(sat, *sites[name], at), sat)
                    for sat in range(count)
                    if geometry.ground_visible(sat, *sites[name], at))
                for name in {name for pair in hot_ods for name in pair}
            }
            for src, dst in hot_ods:
                if not visible[src]:
                    missing_paths.append([src, dst])
                    continue
                origin = visible[src][0][1]
                reachable = [(distances[origin][sat], sat) for _, sat in visible[dst]
                             if sat in distances[origin]]
                if not reachable:
                    missing_paths.append([src, dst])
                    continue
                end = min(reachable)[1]
                r0.update(calibration.path_edges(predecessors, origin, end))
        adjacency = defaultdict(set)
        for sat, peer in links:
            adjacency[sat].add(peer)
            adjacency[peer].add(sat)
        hop_distances = routing._multi_source_bfs(
            adjacency, sorted({sat for edge in r0 for sat in edge}))
        link_regions = {}
        for sat, peer in sorted(links):
            if not r0:
                region, hops = None, None
            elif (sat, peer) in r0:
                region, hops = "R0", 0
            else:
                nearest = min(hop_distances.get(sat, math.inf),
                              hop_distances.get(peer, math.inf))
                hops = int(nearest) + 1 if math.isfinite(nearest) else None
                region = "R1" if hops == 1 else "R2"
            link_regions[f"isl:{sat}:{peer}"] = {
                "region_tag": region, "dist_to_R0_hops": hops,
            }
        slices.append({
            "start_s": at, "end_s": min(horizon, at + step),
            "missing_hot_reference_paths": missing_paths, "links": link_regions,
        })
    return {
        "schema": "four-routing-exogenous-regions/v1",
        "definition": "hot_minimum_propagation_path_union_and_adjacent_link_hops",
        "hot_od_pairs": hot_ods,
        "slices": slices,
    }


def _enrich_queue_windows(queue_windows, env: dict, regions=None) -> list[dict]:
    """Attach geometry to native queue windows without changing queue values."""
    geometry = _constellation_geometry(env)
    slices = (regions or {}).get("slices", [])
    boundaries = [item["start_s"] for item in slices]
    out = []
    geometry_at = None
    subpoints = {}
    for item in queue_windows:
        row = dict(item)
        try:
            at = float(row["window_start_s"])
            sat = int(row["sat"])
            peer = int(row["peer"])
            if at != geometry_at:
                subpoints.clear()
                geometry_at = at
            idx = bisect_right(boundaries, at + 1e-12) - 1
            segment = slices[idx] if idx >= 0 else None
            region = (segment["links"].get(f"isl:{sat}:{peer}", {})
                      if segment is not None else {})
            for node in (sat, peer):
                if node not in subpoints:
                    subpoints[node] = geometry.subpoint(node, at)
            sat_lat, sat_lon, sat_alt = subpoints[sat]
            peer_lat, peer_lon, peer_alt = subpoints[peer]
            row.update({
                "sat_lat_deg": float(sat_lat),
                "sat_lon_deg": float(sat_lon),
                "peer_lat_deg": float(peer_lat),
                "peer_lon_deg": float(peer_lon),
                "distance_km": float(geometry.isl_range_km(sat, peer, at)),
                "distance_definition": (
                    "straight_line_isl_range_at_window_start_s"),
                "region_tag": region.get("region_tag"),
                "dist_to_R0_hops": region.get("dist_to_R0_hops"),
                "region_available": region.get("region_tag") is not None,
                "region_reason": (
                    None if region.get("region_tag") is not None else
                    "no hot reference region for this link and time"),
            })
        except (KeyError, TypeError, ValueError):
            row.update({
                "distance_km": None,
                "distance_definition": None,
                "region_tag": None,
                "dist_to_R0_hops": None,
                "region_available": False,
                "region_reason": "queue window lacks a resolvable directed link",
            })
        out.append(row)
    return out


def _engineering_cost() -> dict:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports ru_maxrss in KiB; macOS reports bytes. Keep both explicit.
    peak_rss_kb = int(usage.ru_maxrss)
    if sys.platform == "darwin":
        peak_rss_kb = int(peak_rss_kb / 1024)
    return {
        "peak_rss_kb": peak_rss_kb,
        "cpu_user_s": float(usage.ru_utime),
        "cpu_system_s": float(usage.ru_stime),
        "cpu_affinity_count": (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity") else None),
    }


def _overhead_contract(env: dict, spec: dict, learning: dict | None,
                       elapsed_wall_s: float) -> dict:
    """Complete schema with explicit provenance for unavailable measurements."""

    process = _engineering_cost()
    cp = env.get("control_plane") or {}
    interval = float(cp.get("advertise_interval_s") or 0.0)
    beacon_bits = int(cp.get("packet_bits") or 0)
    learning = learning or {}
    return {
        "schema": "leo-cell-overhead/v1",
        "algorithm": spec.get("alg"),
        "mode": spec.get("mode"),
        "param_count": learning.get("online_parameter_count"),
        "param_count_source": (
            "actor.parameters_numel" if learning.get("online_parameter_count") is not None
            else "not_applicable_or_checkpoint_not_loaded"),
        "macs_per_step": None,
        "macs_per_step_reason": "not_instrumented_no_synthetic_estimate",
        "feat_build_us_p50": None,
        "feat_build_us_p99": None,
        "feat_build_reason": "full_feature_builder_not_separately_timed_in_this_cell",
        "corridor_lookup_us": None,
        "corridor_lookup_reason": "candidate_corridor_lookup_not_separately_timed",
        "infer_us_p50": learning.get("inference_us_p50"),
        "infer_us_p99": learning.get("inference_us_p99"),
        "infer_timing_scope": learning.get("inference_timing_scope"),
        "infer_timing_samples": learning.get("inference_timing_samples", 0),
        "ctrl_beacon_nominal_bps_per_isl": (
            beacon_bits / interval
            if interval > 0.0 and beacon_bits > 0 else None),
        "ctrl_beacon_rate_source": "nominal_config_not_native_measurement",
        "ram_mb": process["peak_rss_kb"] / 1024.0,
        "cpu_user_s": process["cpu_user_s"],
        "cpu_system_s": process["cpu_system_s"],
        "cpu_affinity_count": process["cpu_affinity_count"],
        "train_wall_time_s": None,
        "train_wall_time_reason": (
            "cell wall includes compile/simulation/output and is not training-only"),
        "cell_wall_time_s": float(elapsed_wall_s),
        "train_env_steps": (
            int(learning.get("total_transitions") or learning.get("transitions") or 0)
            if spec.get("mode") == "train" else 0),
        "eval_env_decisions": int(learning.get("decisions") or 0),
    }


def request_identity(spec: dict, *, checkpoint=None, metadata=None,
                     resume=None) -> dict:
    input_dir = Path(spec.get("scenario_input_dir", ""))
    scenario_path = input_dir / "scenario.json"
    scenario = json.loads(scenario_path.read_text()) if scenario_path.is_file() else {}
    inputs = {
        name: _sha(Path(path)) for name, path in (
            ("trace", scenario.get("trace_path")),
            ("packet_classes", scenario.get("packet_classes_path")),
            ("exogenous_regions", scenario.get("exogenous_regions_path")),
        ) if path is not None
    }
    for name, digest in inputs.items():
        if scenario.get(f"{name}_sha256") != digest:
            raise ValueError(f"scenario input {name} differs from its frozen hash")
    predictor_path = spec.get("pair_predictor_path")
    predictor_hash = _sha(Path(predictor_path)) if predictor_path else None
    if predictor_hash != spec.get("pair_predictor_sha256"):
        raise ValueError("C3 predictor differs from the declared warmstart hash")
    resume_path = Path(resume) / "resume-manifest.json" if resume is not None else None
    resume_hash = None
    if resume_path is not None and resume_path.is_file():
        resume_hash = _sha(resume_path)
        resume_files = json.loads(resume_path.read_text())["files"]
        for name, digest in resume_files.items():
            path = (resume_path.parent / name).resolve()
            if not path.is_relative_to(resume_path.parent.resolve()) or _sha(path) != digest:
                raise ValueError(f"resume payload {name} differs from its manifest")
    payload = {
        "spec": spec,
        "checkpoint_sha256": (
            None if checkpoint is None or not Path(checkpoint).is_file()
            else _sha(Path(checkpoint))),
        "metadata_sha256": (
            None if metadata is None or not Path(metadata).is_file()
            else _sha(Path(metadata))),
        "resume_manifest_sha256": resume_hash,
        "source_tree_sha256": receipt.code_sha256(),
        "pair_predictor_sha256": predictor_hash,
        "source_execution": _execution_context(),
        "scenario_data_sha256": inputs,
        "scenario_manifest_sha256": (
            _sha(scenario_path) if scenario_path.is_file() else None),
        "config_sha256": (
            _sha(input_dir / "config.json")
            if (input_dir / "config.json").is_file() else None),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
        allow_nan=False, default=str).encode("utf-8")
    return {
        **payload,
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }

def scenario_spec(scene: str, load: str | None = None) -> dict:
    """Map the frozen experiment IDs to native calibrated scenarios."""
    mapping = {
        "E01": ("pressure_corridor_switch_fast_165", "overload"),
        "E02": ("pressure_corridor_switch_fast_165", "overload"),
        "E03": ("pressure_corridor_switch_fast_mid", "overload"),
        "E04": ("pressure", "overload"),
        "E05": ("pressure_separated", "overload"),
        "E06": ("pressure_corridor_switch_irregular_165", "overload"),
        "E07": ("light", "light"),
    }
    if scene not in mapping:
        raise ValueError(f"unknown scenario {scene}")
    actual_scene, actual_load = mapping[scene]
    if load is not None and load != actual_load:
        raise ValueError(f"scenario {scene} has frozen load {actual_load!r}, got {load!r}")
    return {"scene": actual_scene, "load": actual_load}


def build_scenario_input(input_dir: str | Path, *, scenario: str, seed: int) -> dict:
    mapping = scenario_spec(scenario)
    out = Path(input_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "scenario.json"
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text())
        if not existing.get("exogenous_regions_sha256"):
            raise ValueError("old scenario inputs require a fresh matrix run directory")
        return existing
    built = stale_state_scenarios.build(
        out / "trace", seed=int(seed), scene=mapping["scene"],
        load=mapping["load"])
    _json_write(out / "config.json", built["config"])
    regions_path = out / "exogenous-regions.json"
    _json_write(regions_path, _freeze_exogenous_regions(
        built["config"], built["declared_hot_od_pairs"]))
    result = {
        **built,
        "scenario_id": scenario,
        "scenario_input_dir": str(out.resolve()),
        "config_path": str((out / "config.json").resolve()),
        "exogenous_regions_path": str(regions_path.resolve()),
        "exogenous_regions_sha256": _sha(regions_path),
        "scenario_seed": int(seed),
        "calibrated_scene": mapping["scene"],
        "calibrated_load": mapping["load"],
    }
    _json_write(meta_path, result)
    return result


def _spec_for_algorithm(scenario_meta: dict, *, scenario: str, seed: int,
                        alg: str, mode: str = "eval", **overrides) -> dict:
    selected = scenario_spec(scenario)
    spec = {
        "alg": alg, "scene": selected["scene"], "load": selected["load"],
        "seed": int(seed), "train_seed": int(overrides.pop("train_seed", 11)),
        "scenario_id": scenario, "scenario_input_dir": scenario_meta["scenario_input_dir"],
        "threads": int(overrides.pop("threads", 4)),
        "mode": mode, "allow_in_system_at_stop": True,
        "candidate_variant": overrides.pop("candidate_variant", "full"),
        "age_target_ms": overrides.pop("age_target_ms", None),
        "age_band_ms": overrides.pop("age_band_ms", 10.0),
        "age_fallback": overrides.pop("age_fallback", "real_async"),
        "label_max": int(overrides.pop("label_max", 10000)),
        "label_horizon_ms": float(overrides.pop("label_horizon_ms", 100.0)),
        "tau_tail_ms": float(overrides.pop("tau_tail_ms", 400.0)),
        "aux_weight": float(overrides.pop("aux_weight", 0.25)),
        "candidate_certified_no_removal": bool(
            overrides.pop("candidate_certified_no_removal", False)),
        "detach_ext_grad": bool(overrides.pop("detach_ext_grad", True)),
        "source_faithful": bool(overrides.pop("source_faithful", True)),
        "fixed_variant": bool(overrides.pop("fixed_variant", False)),
        "c1_overflow_coefficient": float(
            overrides.pop("c1_overflow_coefficient", 2.0)),
        "gate_mode": str(overrides.pop("gate_mode", "learned")),
        "control_mode": str(overrides.pop("control_mode", "gated")),
        "shared_state": bool(overrides.pop("shared_state", False)),
        "lambda_e": float(overrides.pop("lambda_e", 1.0)),
        "uncertainty": bool(overrides.pop("uncertainty", True)),
        "externality": bool(overrides.pop("externality", True)),
        "team_tail_weight": float(overrides.pop("team_tail_weight", 10.0)),
        "team_loss_weight": float(overrides.pop("team_loss_weight", 1.0)),
        "team_good_weight": float(overrides.pop("team_good_weight", 1.0)),
    }
    spec.update(overrides)
    return spec


def _execution_context() -> dict:
    tmp = Path(os.environ.get("TMPDIR", "/tmp")).resolve()
    candidates = [tmp, tmp.parent, tmp.parent.parent]
    for directory in candidates:
        manifest_path = directory / "run-manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text())
            except (OSError, ValueError):
                break
            return {
                "execution_class": manifest.get("execution_class"),
                "run_id": manifest.get("run_id"),
                "release_id": manifest.get("release_id"),
                "source_git_commit": manifest.get("source_git_commit"),
                "run_manifest_sha256": _sha(manifest_path),
                "formal_research_eligible": False,
                "formal_blocker": (
                    "matrix is not a canonically authorized single-config "
                    "FORMAL_RUN; results retain per-cell receipts only"),
            }
    return {
        "execution_class": "LOCAL_OR_UNBOUND_PROCESS",
        "run_id": None,
        "release_id": None,
        "source_git_commit": None,
        "run_manifest_sha256": None,
        "formal_research_eligible": False,
        "formal_blocker": "no enclosing release run manifest",
    }


def _packet_classes(scenario_meta: dict) -> dict[int, dict]:
    path_value = scenario_meta.get("packet_classes_path")
    if not path_value:
        return {}
    path = Path(path_value)
    if not path.is_file():
        return {}
    import csv
    out = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            out[int(row["packet_id"])] = dict(row)
    return out


def _od_matrix(rows, classes, deliveries, fates, emitted) -> list[dict]:
    groups = {}
    for row in rows:
        pid = int(row["packet_id"])
        klass = classes.get(pid, {})
        source = klass.get("source") or str(row.get("src_grid_id"))
        destination = klass.get("destination") or str(row.get("dst_grid_id"))
        key = (source, destination, str(klass.get("traffic_class") or "unknown"),
               str(klass.get("layer") or "unknown"))
        item = groups.setdefault(key, {
            "source": source, "destination": destination,
            "traffic_class": key[2], "layer": key[3],
            "offered_packets": 0, "offered_bits": 0,
            "delivered_packets": 0, "delivered_bits": 0,
            "failed_packets": 0, "pending_packets": 0,
            "latency_s_sum": 0.0, "latency_samples": 0,
        })
        bits = int(row["bits"])
        item["offered_packets"] += 1
        item["offered_bits"] += bits
        rec = deliveries.get(pid)
        if isinstance(rec, dict) and rec.get("delivered_at") is not None:
            item["delivered_packets"] += 1
            item["delivered_bits"] += bits
            item["latency_s_sum"] += max(
                0.0, float(rec["delivered_at"]) - emitted[pid])
            item["latency_samples"] += 1
        else:
            fate = fates.get(pid, "UNRESOLVED")
            if fate == "IN_SYSTEM_AT_STOP":
                item["pending_packets"] += 1
            else:
                item["failed_packets"] += 1
    out = []
    for item in groups.values():
        n = max(1, item["offered_packets"])
        item["delivery_ratio"] = item["delivered_packets"] / n
        item["mean_delivered_latency_s"] = (
            None if not item["latency_samples"]
            else item["latency_s_sum"] / item["latency_samples"])
        out.append(item)
    return sorted(out, key=lambda x: (
        x["traffic_class"], x["layer"], x["source"], x["destination"]))


def _latency_components(rows, deliveries, packet_events, service_windows,
                        emitted, queue_packets) -> tuple[list[dict], dict]:
    prop = defaultdict(float)
    for event in packet_events:
        if event.get("kind") == "propagation_start":
            prop[int(event["pid"])] += float(event.get("delay_s", 0.0))
    service = defaultdict(float)
    for event in service_windows:
        service[int(event["pid"])] += max(
            0.0, float(event["end"]) - float(event["start"]))
    per_packet = []
    for row in rows:
        pid = int(row["packet_id"])
        rec = deliveries.get(pid)
        delivered = isinstance(rec, dict) and rec.get("delivered_at") is not None
        e2e = (
            None if not delivered
            else max(0.0, float(rec["delivered_at"]) - emitted[pid]))
        queue_s = (queue_packets.get(str(pid)) or {}).get("total_queue_wait_s")
        components = {
            "packet_id": pid, "bits": int(row["bits"]),
            "delivered": bool(delivered), "e2e_s": e2e,
            "propagation_s": float(prop.get(pid, 0.0)),
            "serialization_service_s": float(service.get(pid, 0.0)),
            "queue_wait_s": queue_s,
            "other_wait_and_processing_s": (
                None if e2e is None else max(
                    0.0, float(e2e) - prop.get(pid, 0.0) - service.get(pid, 0.0))),
        }
        per_packet.append(components)
    delivered = [row for row in per_packet if row["delivered"]]
    summary = {
        "delivered_samples": len(delivered),
        "propagation_s_sum_per_delivered_packet": (
            statistics.fmean(row["propagation_s"] for row in delivered)
            if delivered else None),
        "serialization_service_s_sum_per_delivered_packet": (
            statistics.fmean(row["serialization_service_s"] for row in delivered)
            if delivered else None),
        "other_wait_and_processing_s_per_delivered_packet": (
            statistics.fmean(row["other_wait_and_processing_s"] for row in delivered)
            if delivered else None),
        "warning": (
            "component means are not P99 components and are not additive at a "
            "tail quantile"),
    }
    return per_packet, summary


def _delivery_curve_row(t, cumulative, offered):
    return {
        "latency_s": t,
        "delivered_by_t": cumulative,
        "offered_packets": offered,
        "delivery_probability": cumulative / offered if offered else None,
    }


def _write_delivery_curve(path, values, offered, horizon_s):
    """Persist every jump and the observation endpoint with the full denominator."""
    jumps = Counter(values)
    jumps.setdefault(0.0, 0)
    jumps.setdefault(float(horizon_s), 0)
    delivered = 0
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=4) as stream:
        for t in sorted(jumps):
            delivered += jumps[t]
            stream.write(json.dumps(
                _delivery_curve_row(t, delivered, offered),
                allow_nan=False, separators=(",", ":")) + "\n")
    return len(jumps)


def _cohort_curves(values, offered, horizon_s, failure_penalty_s):
    """Bounded plotting rows. The per-cell delivery sidecar has every exact jump."""
    total = len(values)
    if total > offered:
        raise ValueError("more delivered packets than offered packets")
    delivery_grid = {0.0, float(horizon_s)}
    if total:
        delivery_grid.update(
            values[max(0, (q * total + 99) // 100 - 1)]
            for q in range(0, 101))
    cdf = [_delivery_curve_row(t, bisect_right(values, t), offered)
           for t in sorted(delivery_grid)]
    ccdf = []
    for t in sorted(delivery_grid | {failure_penalty_s}):
        delivered_after_t = total - bisect_right(values, t)
        penalized_after_t = delivered_after_t + (
            offered - total if t < failure_penalty_s else 0)
        ccdf.append({
            "latency_s": t,
            "ccdf_delivered": delivered_after_t / total if total else None,
            "ccdf_complete_cohort": penalized_after_t / offered if offered else None,
            "undelivered_packets": offered - total,
            "at_failure_penalty": t == failure_penalty_s,
        })
    return cdf, ccdf


def _conditional_cvar95(values):
    if not values:
        return None
    # Integrate the empirical upper 5%, including fractional mass at the cut.
    full, remainder = divmod(len(values), 20)
    tail_sum = math.fsum(values[len(values) - full:])
    if remainder:
        tail_sum += values[-full - 1] * remainder / 20
    return tail_sum * 20 / len(values)


def _flow_reordering(packet_outcomes):
    if any(row["flow_id"] is None or row["seq_num"] is None
           for row in packet_outcomes):
        delivered = sum(1 for row in packet_outcomes if row["delivered"])
        return {
            "available": False,
            "reason": "missing_frozen_flow_identity",
            "delivered_packets": delivered,
            "reordered_packets": None,
            "reordered_packet_ratio": None,
            "mean_reordering_extent": None,
            "extent_basis": "rfc4737_section_4_2_arrival_position_distance",
            "denominator": "delivered_packets_in_receive_order",
        }
    prefix_maxima = defaultdict(list)
    maxima_positions = defaultdict(list)
    arrivals = Counter()
    reordered = 0
    extent = 0
    delivered = sorted(
        (row for row in packet_outcomes if row["delivered"]),
        key=lambda row: (row["delivered_at_s"], row["delivery_event_order"]))
    for row in delivered:
        flow, seq = row["flow_id"], row["seq_num"]
        position = arrivals[flow]
        arrivals[flow] += 1
        maxima = prefix_maxima[flow]
        if maxima and seq < maxima[-1]:
            # RFC 4737 §4.2 uses receiver positions and the earliest
            # prior strictly larger source sequence number.
            first_higher = bisect_right(maxima, seq)
            reordered += 1
            extent += position - maxima_positions[flow][first_higher]
        elif not maxima or seq > maxima[-1]:
            maxima.append(seq)
            maxima_positions[flow].append(position)
    return {
        "available": True,
        "delivered_packets": len(delivered),
        "reordered_packets": reordered,
        "reordered_packet_ratio": reordered / len(delivered) if delivered else None,
        "mean_reordering_extent": extent / reordered if reordered else None,
        "extent_basis": "rfc4737_section_4_2_arrival_position_distance",
        "denominator": "delivered_packets_in_receive_order",
    }


def _traffic_cohorts(packet_outcomes):
    groups = defaultdict(lambda: {"total": 0, "delays": [], "pending": 0})
    for row in packet_outcomes:
        if row["flow_type"] is None:
            continue
        keys = [(row["flow_type"], "all")]
        if row["traffic_class"] is not None:
            keys.append((row["flow_type"], row["traffic_class"]))
        for key in keys:
            group = groups[key]
            group["total"] += 1
            if row["delivered"]:
                group["delays"].append(row["e2e_s"])
            group["pending"] += int(row["fate"] == "IN_SYSTEM_AT_STOP")
    return [{
        "flow_type": flow_type,
        "traffic_class": traffic_class,
        "offered_packets": group["total"],
        "delivered_packets": len(group["delays"]),
        "pending_packets": group["pending"],
        "pdr": len(group["delays"]) / group["total"],
        "delivered_p99_s": _percentile(group["delays"], 99),
    } for (flow_type, traffic_class), group in sorted(groups.items())]


def _packet_link_work(events, windows):
    """Match each started ISL transmission to its observed wire interval."""
    starts = Counter(
        (int(event["pid"]), event["link_id"], float(event["at"]))
        for event in events
        if event.get("kind") == "service_start" and event["stage"] == "isl")
    by_pid = defaultdict(float)
    hops = Counter()
    for window in windows:
        if window["stage"] != "isl":
            continue
        pid = int(window["pid"])
        key = (pid, window["link_id"], float(window["start"]))
        starts[key] -= 1
        by_pid[pid] += min(float(window["bits"]), float(window["capacity_bits"]))
        hops[pid] += int(window["outcome"] == "ok")
    incomplete = {pid for (pid, _link, _at), difference in starts.items()
                  if difference}
    return by_pid, hops, incomplete


def _generic_age_summary(result, target_ms: float | None,
                         band_ms: float = 10.0) -> dict:
    values = []
    missing = 0
    source = result.get("routing_information_age") or {}
    kinds = set()
    for sample in source.get("samples", ()):
        kinds.add(sample.get("sample_kind"))
        for age in sample.get("age_ms", ()):
            if age is None:
                missing += 1
            else:
                values.append(float(age))
    histogram = defaultdict(int)
    for age in values:
        histogram[str(int(math.floor(age / 5.0) * 5))] += 1
    projected = bool(kinds and kinds <= {"analytical_used_state", "arrived_cache_projection"})
    in_band = None
    if target_ms is not None and projected:
        high = target_ms + band_ms if target_ms > 0 else 0.0
        in_band = sum(target_ms - 1e-8 <= age <= high + 1e-8 for age in values)
    return {
        "samples": len(values),
        "source": "arrived_cache_at_decision_generic",
        "target_ms": target_ms,
        "mean_ms": statistics.fmean(values) if values else None,
        "median_ms": statistics.median(values) if values else None,
        "p95_ms": _percentile(values, 95),
        "max_ms": max(values) if values else None,
        "fallback_count": len(values) - in_band if in_band is not None else None,
        "fallback_rate": ((len(values) - in_band) / (len(values) + missing)
                          if in_band is not None and (values or missing) else None),
        "target_in_band_samples": in_band,
        "missing_age_count": missing,
        "missing_age_rate": missing / max(1, len(values) + missing),
        "histogram_5ms": dict(sorted(histogram.items(), key=lambda kv: int(kv[0]))),
        "feasibility_status": (
            "NO_TARGET_CONFIGURED" if target_ms is None
            else "SAMPLED_ACTUAL_PROJECTION" if projected
            else "GENERIC_ARRIVED_CACHE_SAMPLE_TARGET_NOT_APPLIED"),
    }

def _representative_trajectories(deliveries, emitted, timeline, decisions, limit=100):
    by_pid = defaultdict(list)
    for event in timeline.items:
        if not isinstance(event, dict):
            continue
        pid = event.get("pid", event.get("trigger_pid"))
        if pid is None:
            continue
        by_pid[int(pid)].append(event)
    decision_by_pid = defaultdict(list)
    for event in decisions.items:
        if isinstance(event, dict) and event.get("pid") is not None:
            decision_by_pid[int(event["pid"])].append(event)
    out = []
    for pid, rec in sorted(deliveries.items(), key=lambda kv: int(kv[0]))[:limit]:
        if not isinstance(rec, dict) or rec.get("delivered_at") is None:
            continue
        out.append({
            "packet_id": int(pid),
            "emit_time_s": emitted.get(int(pid)),
            "delivered_at_s": float(rec["delivered_at"]),
            "path": list(rec.get("path") or ()),
            "decision_events": sorted(
                decision_by_pid.get(int(pid), ()), key=lambda x: float(x.get("t", 0.0))),
            "timeline_events": sorted(
                by_pid.get(int(pid), ()), key=lambda x: float(x.get("at", 0.0))),
        })
    return out

def simulate_cell(out: str | Path, spec: dict, *, checkpoint=None,
                  metadata=None, resume=None) -> dict:
    started = time.monotonic()
    request = request_identity(
        spec, checkpoint=checkpoint, metadata=metadata, resume=resume)
    pigou_study._set_threads(int(spec.get("threads", 4)))
    out = Path(out)
    cell = out
    sim = cell / "sim"
    sim.mkdir(parents=True, exist_ok=True)
    scenario_meta = json.loads((Path(spec["scenario_input_dir"]) / "scenario.json").read_text())
    base = json.loads((Path(spec["scenario_input_dir"]) / "config.json").read_text())
    raw = pigou_study.cell_config(
        base, spec, checkpoint=checkpoint, metadata=metadata, resume=resume)
    predictor_export = cell / "predictor-warmstart.pt"
    if spec["alg"] == "C3":
        phase = spec.get("pair_phase", "standard")
        raw["learning"]["candidate_pair_phase"] = phase
        if phase == "predictor_warmstart":
            raw["learning"]["candidate_pair_predictor_export_path"] = str(predictor_export)
        if spec.get("pair_predictor_path"):
            raw["learning"].update(
                candidate_pair_predictor_path=spec["pair_predictor_path"],
                candidate_pair_predictor_sha256=request["pair_predictor_sha256"],
            )
    if spec["alg"] == "SP":
        raw["routing"]["policy"] = "ephemeris_delay"
    if spec["alg"] == "C1" and scenario_meta.get("target_rho") is not None:
        raw["learning"]["candidate_c1_load_ratio"] = float(
            scenario_meta["target_rho"])
    raw["outputs"]["out_dir"] = str(sim)
    raw["scenario"]["name"] = f"four-routing-{spec['scenario_id']}-{spec['alg']}-s{spec['seed']}"
    raw["demand"]["deadline_s"] = None
    raw["demand"]["research_deadline_s"] = None
    raw["demand"].pop("retry", None)
    resolved = leo_config.resolve_config(raw)
    manifest, trace_bytes, rows = compile_run_trace(resolved, str(sim))
    env = resolved["config"]
    algorithm = env["learning"]["algorithm"]
    four = spec["alg"] in FOUR
    resources = RoutingResourceCapture(
        label_mode=bool(four and spec.get("mode") == "train"),
        queue_buffer_bits=int(env["links"]["isl_queue_bits"]))
    timeline = SampledEventSink(modulus=97, max_records=50_000)
    decisions = SampledEventSink(modulus=97, max_records=50_000)
    result = kernel.run_simulation(
        resolved, rows, resource_sink=resources, timeline_sink=timeline,
        decision_sink=decisions,
        learning_out_dir=(sim / algorithm if algorithm != "none" else None),
    )
    resources.write_jsonl_gz(cell / "resource-events.jsonl.gz")
    timeline.write_jsonl_gz(cell / "timeline.jsonl.gz")
    decisions.write_jsonl_gz(cell / "decisions.jsonl.gz")
    decisions_path = cell / "decisions.jsonl.gz"
    timeline_path = cell / "timeline.jsonl.gz"
    rcp = receipt.write_run(
        str(sim), resolved, trace_bytes, manifest, result, rows,
        decision_log_sha256=_sha(decisions_path), timeline_log_sha256=_sha(timeline_path))
    errors = receipt.verify_receipt_dir(
        str(sim), decision_log=str(decisions_path), timeline_log=str(timeline_path))
    if not rcp["natural_end"] or not rcp["conservation_ok"] or errors:
        raise ValueError(f"unverified simulation {spec['alg']}: {rcp.get('error') or errors}")
    if int(rcp["fate_counts"].get("IN_SYSTEM_AT_STOP", 0)) and not spec.get(
            "allow_in_system_at_stop", False):
        raise ValueError("unsettled offered packets at stop")
    nominal = pigou_study._nominal_hops(env, rows, per_packet=True)
    nominal_by_pid = nominal.pop("hops_by_pid")
    horizon_s = float(env["scenario"]["duration_s"])
    metrics = pigou_study.compute_cohort_metrics(
        rows, result, nominal_hops=nominal, measurement_window_s=horizon_s)

    deliveries = {
        int(pid): rec for pid, rec in (result.get("deliveries") or {}).items()}
    fates = {int(pid): str(fate)
             for pid, fate in (result.get("fates") or {}).items()}
    emitted = {int(row["packet_id"]): float(row["emit_time_s"]) for row in rows}
    delivered_e2e = []
    path_counts = {}
    for pid, rec in deliveries.items():
        if not isinstance(rec, dict) or rec.get("delivered_at") is None:
            continue
        delivered_e2e.append(max(
            0.0, float(rec["delivered_at"]) - emitted[int(pid)]))
        path = tuple(rec.get("path") or ())
        path_counts[str(path)] = path_counts.get(str(path), 0) + 1
    failure_penalty = float(spec.get("failure_penalty_s", max(60.0, horizon_s + 1.0)))
    if not math.isfinite(failure_penalty) or failure_penalty <= horizon_s:
        raise ValueError("failure penalty must be finite and exceed the horizon")
    penalized = [
        (max(0.0, float((deliveries.get(int(row["packet_id"])) or {}).get(
            "delivered_at", float("inf"))) - float(row["emit_time_s"]))
         if int(row["packet_id"]) in deliveries else failure_penalty)
        for row in rows
    ]
    p99 = _percentile(delivered_e2e, 99)
    penalized_p99 = _percentile(penalized, 99)
    ordered = sorted(delivered_e2e)
    cdf_points, ccdf_points = _cohort_curves(
        ordered, len(rows), horizon_s, failure_penalty)
    delivery_curve_file = cell / "delivery-cdf.jsonl.gz"
    delivery_curve_rows = _write_delivery_curve(
        delivery_curve_file, ordered, len(rows), horizon_s)
    classes = _packet_classes(scenario_meta)
    od_rows = _od_matrix(rows, classes, deliveries, fates, emitted)
    packet_events = result.get("packet_events", ())
    service_windows = result.get("link_service_windows", ())
    bit_hops, hop_counts, incomplete_link_work = _packet_link_work(
        packet_events, service_windows)
    delivery_order = {int(event["pid"]): i for i, event in enumerate(packet_events)
                      if event.get("kind") == "delivered"}
    per_packet_latency, latency_summary = _latency_components(
        rows, deliveries, packet_events, service_windows, emitted,
        (result.get("congestion_metrics") or {}).get("packets", {}))
    latency_by_pid = {int(row["packet_id"]): row for row in per_packet_latency}
    packet_outcomes = []
    for row in rows:
        pid = int(row["packet_id"])
        klass = classes.get(pid, {})
        rec = deliveries.get(pid)
        delivered = isinstance(rec, dict) and rec.get("delivered_at") is not None
        packet_outcomes.append({
            "packet_id": pid,
            "flow_id": klass.get("flow_id"),
            "seq_num": (
                None if klass.get("seq_num") is None
                else int(klass["seq_num"])),
            "flow_type": klass.get("flow_type"),
            "emit_time_s": emitted[pid],
            "bits": int(row["bits"]),
            "source": klass.get("source"),
            "destination": klass.get("destination"),
            "traffic_class": klass.get("traffic_class"),
            "layer": klass.get("layer"),
            "od_phase": klass.get("od_phase"),
            "fate": "DELIVERED" if delivered else fates.get(pid, "UNRESOLVED"),
            "delivered": bool(delivered),
            "delivered_at_s": (
                None if not delivered else float(rec["delivered_at"])),
            "delivery_event_order": delivery_order.get(pid),
            "e2e_s": latency_by_pid[pid]["e2e_s"],
            "propagation_s": latency_by_pid[pid]["propagation_s"],
            "serialization_service_s": latency_by_pid[pid][
                "serialization_service_s"],
            "other_wait_and_processing_s": latency_by_pid[pid][
                "other_wait_and_processing_s"],
            "queue_wait_s": latency_by_pid[pid]["queue_wait_s"],
            "completed_isl_hops": hop_counts[pid],
            "nominal_min_isl_hops": nominal_by_pid[pid],
            "detour_flag": (hop_counts[pid] > nominal_by_pid[pid]
                            if delivered and nominal_by_pid[pid] is not None
                            else None),
            "bit_hops_consumed": (
                None if pid in incomplete_link_work else bit_hops.get(pid, 0.0)),
            "recorded_isl_bit_hops": bit_hops.get(pid, 0.0),
            "path": list((rec or {}).get("path") or ()) if delivered else [],
        })
    with gzip.open(cell / "packet-outcomes.jsonl.gz", "wt",
                   encoding="utf-8", compresslevel=6) as stream:
        for event in packet_outcomes:
            stream.write(json.dumps(
                event, allow_nan=False, separators=(",", ":")) + "\n")
    topology_trace = result.get("topology_trace") or []
    with gzip.open(cell / "topology-trace.jsonl.gz", "wt",
                   encoding="utf-8", compresslevel=6) as stream:
        for event in topology_trace:
            stream.write(json.dumps(
                event, allow_nan=False, separators=(",", ":"), default=list) + "\n")
    representative = _representative_trajectories(
        deliveries, emitted, timeline, decisions)
    _json_write(cell / "representative-trajectories.json", representative)

    regions_path = scenario_meta.get("exogenous_regions_path")
    regions = json.loads(Path(regions_path).read_text()) if regions_path else None
    queue_windows = _enrich_queue_windows(
        resources.queue_windows(horizon_s), env, regions)
    queue_windows_file = cell / "queue-windows-20ms.jsonl.gz"
    with gzip.open(queue_windows_file, "wt", encoding="utf-8", compresslevel=4) as stream:
        for window in queue_windows:
            stream.write(json.dumps(
                window, allow_nan=False, separators=(",", ":")) + "\n")
    age = resources.age_summary(spec.get("age_target_ms"))
    if not age.get("samples"):
        age = _generic_age_summary(
            result, spec.get("age_target_ms"), float(spec.get("age_band_ms", 10.0)))
    action_counts = dict(decisions.summary()["action_distribution_all_decisions"])
    offered_bits = sum(int(r["bits"]) for r in rows)
    delivered_bits = sum(int(r["bits"]) for r in rows
                         if int(r["packet_id"]) in deliveries)
    resource_bit_hops = math.fsum(bit_hops.values())
    execution = _execution_context()
    elapsed_wall_s = float(time.monotonic() - started)
    overhead = _overhead_contract(
        env, spec, result.get("learning"), elapsed_wall_s)
    _json_write(cell / "overhead.json", overhead)
    artifacts = (
        "packet-outcomes.jsonl.gz", "delivery-cdf.jsonl.gz", "timeline.jsonl.gz",
        queue_windows_file.name,
        "decisions.jsonl.gz", "resource-events.jsonl.gz", "topology-trace.jsonl.gz",
        "representative-trajectories.json", "overhead.json",
        "sim/receipt.json", "sim/ledgers.json",
        "sim/manifest.json", "sim/trace.csv", "sim/resolved_config.json",
    )
    if predictor_export.is_file():
        artifacts += (predictor_export.name,)
    checkpoint_artifacts = (
        path.relative_to(cell).as_posix()
        for path in (sim / algorithm).glob("*")
        if path.is_file()
    ) if four else ()
    artifact_digests = {
        name: _sha(cell / name) for name in (*artifacts, *checkpoint_artifacts)}
    summary = {
        "schema": "four-routing-cell/v4",
        "status": "passed",
        "request_identity": request,
        "request_identity_sha256": request["sha256"],
        "artifacts_sha256": artifact_digests,
        "scenario_id": spec["scenario_id"],
        "scenario": spec["scene"], "load": spec["load"],
        "alg": spec["alg"], "seed": int(spec["seed"]),
        "mode": spec.get("mode", "eval"),
        "train_seed": spec.get("train_seed"),
        "candidate_variant": spec.get("candidate_variant"),
        "age_target_ms": spec.get("age_target_ms"),
        "age_band_ms": spec.get("age_band_ms"),
        "algorithm": algorithm,
        "observation_contract": env["routing"].get("contract"),
        "baseline_identity": {
            "SP": "native_minimum_propagation_legal_egress",
            "ANALYTIC": "native_info_physical_analytic",
            "B4": "ddqn:neighbor_1hop",
            "B5": "ddqn:GAT",
            "B6_NOT_IN_MATRIX": "primal_cvar",
        }.get(spec["alg"], f"candidate:{spec['alg']}"),
        "execution": execution,
        "learning": result.get("learning"),
        "labels": result.get("four_routing_labels"),
        "checkpoint": None if checkpoint is None else str(Path(checkpoint).resolve()),
        "checkpoint_sha256": None if checkpoint is None else _sha(Path(checkpoint)),
        "metadata_sha256": None if metadata is None else _sha(Path(metadata)),
        "receipt": {
            "run_id": execution.get("run_id"),
            "receipt_sha256": artifact_digests["sim/receipt.json"],
            "fate_counts": rcp.get("fate_counts"),
            "natural_end": rcp.get("natural_end"),
            "conservation_ok": rcp.get("conservation_ok"),
            "learning": rcp.get("learning"),
            "research_eligible": bool(result.get("research_eligible")),
        },
        "metrics": metrics,
        "full_cohort": {
            "offered_packets": len(rows),
            "offered_bits": offered_bits,
            "delivered_packets": len(deliveries),
            "delivered_bits": delivered_bits,
            "delivery_ratio": delivered_bits / offered_bits if offered_bits else None,
            "pending_packets": int(rcp["fate_counts"].get("IN_SYSTEM_AT_STOP", 0)),
            "pending_ratio": (int(rcp["fate_counts"].get("IN_SYSTEM_AT_STOP", 0))
                              / len(rows) if rows else None),
            "failed_packets": int(metrics.get("dropped_packets") or 0),
            "censored_packets": int(metrics.get("censored_packets") or 0),
            "unresolved_packets": int(metrics.get("unresolved_packets") or 0),
            "delivered_nearest_rank_p99_s": p99,
            "delivered_nearest_rank_p95_s": _percentile(ordered, 95),
            "delivered_mean_s": statistics.fmean(ordered) if ordered else None,
            "delivered_cvar95_s": _conditional_cvar95(ordered),
            "penalized_nearest_rank_p99_s": penalized_p99,
            "failure_penalty_s": failure_penalty,
            "effective_goodput_bps": delivered_bits / float(
                env["scenario"]["duration_s"]),
            "delivery_cdf": cdf_points,
            "ccdf": ccdf_points,
            "latency_components": latency_summary,
        },
        "paths": path_counts,
        "od": od_rows,
        "flow_reordering": _flow_reordering(packet_outcomes),
        "traffic_cohorts": _traffic_cohorts(packet_outcomes),
        "queue_windows_20ms": {"path": queue_windows_file.name, "rows": len(queue_windows)},
        "aoi": age,
        "aoi_contract": {
            "cell_target_ms": spec.get("age_target_ms"),
            "band_ms": spec.get("age_band_ms"),
            "observer": "arrived_cache_at_decision",
            "future_arrival_forbidden": True,
            "routing_query_projection": spec.get("age_target_ms") is not None,
            "candidate_feature_projection": spec["alg"] in FOUR,
            "baseline_feature_projection": spec["alg"] in {"B4", "B5"},
            "metric_sample": "selected_observation_or_generic_arrived_cache",
        },
        "action_counts": dict(sorted(action_counts.items())),
        "resource_usage": {
            "isl_service_bit_hops": metrics.get("actual_isl_service_bit_hops"),
            "isl_bit_hops_from_wire_intervals": resource_bit_hops,
            "isl_bit_hops_incomplete_packets": len(incomplete_link_work),
            "isl_bit_hops_per_delivered_bit": (
                resource_bit_hops / delivered_bits
                if delivered_bits and not incomplete_link_work else None),
            "delivered_isl_bit_hops": metrics.get("delivered_isl_bit_hops"),
            "failed_isl_bit_hops": metrics.get("failed_isl_bit_hops"),
            "censored_isl_bit_hops": metrics.get("censored_isl_bit_hops"),
            "nominal_zero_queue_isl_bit_hops": metrics.get(
                "nominal_zero_queue_isl_bit_hops"),
            "load_amplification": metrics.get("load_amplification"),
            "control_bits_offered": (
                (result.get("control") or {}).get("totals") or {}).get("offered_bits"),
        },
        "topology": {
            "num_satellites": int(env["scenario"]["num_satellites"]),
            "num_planes": int(env["scenario"]["num_planes"]),
            "altitude_km": float(env["scenario"]["altitude_km"]),
            "inclination_deg": float(env["scenario"]["inclination_deg"]),
            "isl_rate_mbps": float(env["links"]["isl_rate_mbps"]),
            "isl_queue_bits": int(env["links"]["isl_queue_bits"]),
            "control_interval_s": float(env["control_plane"]["advertise_interval_s"]),
            "duration_s": float(env["scenario"]["duration_s"]),
            "topology_positions": _topology_positions(env),
        },
        "engineering_cost": overhead,
        "demand_contract": {
            "packet_bits": int(env["demand"]["packet_bits"]),
            "deadline_s": env["demand"].get("deadline_s"),
            "research_deadline_s": env["demand"].get("research_deadline_s"),
            "retry": env["demand"].get("retry"),
            "emission_start_s": env["demand"].get("emission_start_s"),
            "emission_end_s": env["demand"].get("emission_end_s"),
        },
        "traffic": {
            "mean_offered_mbps": scenario_meta.get("mean_offered_mbps"),
            "target_rho": scenario_meta.get("target_rho"),
            "packet_count": scenario_meta.get("packet_count"),
            "total_offered_bits": scenario_meta.get("total_offered_bits"),
            "traffic_class_counts": scenario_meta.get("traffic_class_counts"),
        },
        "capture": {
            "resource_events": resources.summary(),
            "timeline_events": timeline.summary(),
            "decision_events": decisions.summary(),
            "packet_outcomes": {
                "rows": len(packet_outcomes), "path": "packet-outcomes.jsonl.gz"},
            "exact_delivery_cdf": {
                "rows": delivery_curve_rows, "path": delivery_curve_file.name},
            "representative_trajectories": len(representative),
            "representative_trajectories_path": "representative-trajectories.json",
            "timeline_path": "timeline.jsonl.gz",
            "decisions_path": "decisions.jsonl.gz",
            "resource_events_path": "resource-events.jsonl.gz",
            "topology_trace_path": "topology-trace.jsonl.gz",
            "topology_trace_events": len(topology_trace),
        },
        "scenario_identity": {
            "trace_sha256": scenario_meta.get("trace_sha256"),
            "schedule_sha256": (
                (scenario_meta.get("trace_identity") or {}).get("schedule_sha256")),
            "packet_classes_sha256": scenario_meta.get("packet_classes_sha256"),
            "exogenous_regions_sha256": scenario_meta.get("exogenous_regions_sha256"),
            "total_offered_bits": scenario_meta.get("total_offered_bits"),
        },
        "configuration_sha256": _sha(
            Path(spec["scenario_input_dir"]) / "config.json"),
        "resolved_config_sha256": resolved.get("sha256"),
        "code_sha256": receipt.code_sha256(),
        "elapsed_wall_s": elapsed_wall_s,
        "performance_claim_eligible": False,
        "performance_claim_reason": (
            "cell receipt is engineering evidence; canonical FORMAL_RUN, "
            "independent review, authorization and analysis recomputation are "
            "not established by this matrix"),
    }
    _json_write(cell / "summary.json", summary)
    return summary


def _percentile(values, p):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[max(0, math.ceil(p / 100.0 * len(ordered)) - 1)]


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="JSON cell spec")
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--metadata")
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    spec = json.loads(args.spec)
    result = simulate_cell(
        args.out, spec, checkpoint=args.checkpoint,
        metadata=args.metadata, resume=args.resume)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
