import gzip
import json

import pytest

from CODE.leo_sim import experiment_evidence as evidence


def test_queue_state_aggregator_is_time_weighted_and_region_exact():
    queue = evidence.QueueStateAggregator(buffer_bits=100, window_s=0.02)
    queue.append((0.0, 1, "N", 2, 0, False, 0, 0, False, "init", None))
    queue.append((0.01, 1, "N", 2, 0, False, 60, 0, True, "enqueue", 1))
    queue.append((0.03, 1, "N", 2, 0, False, 80, 0, True, "enqueue", 2))
    queue.append((0.05, 1, "N", 2, 0, False, 0, 0, False, "service", None))
    queue.finalize(0.06)
    summary = queue.summary_rows()[0]
    assert summary["area_total_bits_s"] == pytest.approx(0.02 * 60 + 0.02 * 80)
    assert summary["time_above"][0.5] == pytest.approx(0.04)
    assert summary["time_above"][0.7] == pytest.approx(0.02)
    windows = queue.window_rows()
    assert [row["window_index"] for row in windows] == [0, 1, 2]
    assert sum(row["total_area_bits_s"] for row in windows) == pytest.approx(
        summary["area_total_bits_s"])
    assert sum(row["coverage_s"] for row in windows) == pytest.approx(0.06)


def test_decision_aggregator_uses_legal_mask_and_real_observation_ages(tmp_path):
    aggregator = evidence.DecisionAggregator(
        raw_path=tmp_path / "decisions.jsonl.gz",
        traffic_classes={1: "background_safe"})
    base = {
        "pid": 1, "candidates": ["N", "S"], "obs_mode": "refresh",
        "observation_at_start": {"neighbours": {
            "2": {"age_s": 0.02}, "3": {"age_s": 0.05}}},
    }
    aggregator.append({**base, "kind": "forward", "chosen": "N"})
    aggregator.append({**base, "kind": "forward", "chosen": "S"})
    aggregator.append({**base, "kind": "forward", "chosen": "E"})
    aggregator.close()
    summary = aggregator.summary()
    assert summary["decisions"] == 3
    assert summary["invalid_choices"] == 1
    assert summary["forward_action_switches"] == 2
    assert summary["neighbour_age"]["count"] == 6
    assert summary["neighbour_age"]["p50_ms"] == pytest.approx(21.0)
    with gzip.open(tmp_path / "decisions.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 3


def test_packet_outcomes_cover_every_fate_and_count_upstream_bit_hops():
    rows = [
        {"packet_id": 1, "emit_time_s": 0.0, "bits": 10,
         "src_grid_id": "a", "dst_grid_id": "b"},
        {"packet_id": 2, "emit_time_s": 1.0, "bits": 20,
         "src_grid_id": "a", "dst_grid_id": "b"},
    ]
    result = {
        "fates": {1: "DELIVERED", 2: "ISL_QUEUE_OVERFLOW"},
        "deliveries": {1: {"delivered_at": 0.5, "path": [1, 2, 3]}},
        "packet_events": [
            {"kind": "satellite_ingress", "pid": 1, "at": 0.1},
            {"kind": "queue_enter", "pid": 1, "at": 0.1, "queue_id": 7},
            {"kind": "service_start", "pid": 1, "at": 0.2, "queue_id": 7},
            {"kind": "propagation_start", "pid": 1, "at": 0.2, "delay_s": 0.02},
            {"kind": "satellite_ingress", "pid": 2, "at": 1.1},
        ],
        "link_service_windows": [
            {"pid": 1, "stage": "isl", "start": 0.2, "end": 0.3,
             "outcome": "ok", "bits": 10, "served_bits": 10,
             "rate_bps": 100, "capacity_bits": 10, "link_id": "isl:1->2"},
            {"pid": 1, "stage": "isl", "start": 0.32, "end": 0.42,
             "outcome": "ok", "bits": 10, "served_bits": 10,
             "rate_bps": 100, "capacity_bits": 10, "link_id": "isl:2->3"},
            {"pid": 2, "stage": "isl", "start": 1.2, "end": 1.3,
             "outcome": "ok", "bits": 20, "served_bits": 20,
             "rate_bps": 100, "capacity_bits": 20, "link_id": "isl:1->2"},
        ],
    }
    classes = {
        1: {"flow_id": "f1", "seq_num": 1, "flow_type": "bg",
            "traffic_class": "background_safe"},
        2: {"flow_id": "f2", "seq_num": 1, "flow_type": "hot",
            "traffic_class": "declared_target"},
    }
    packets = evidence.packet_outcome_rows(rows, result, classes)
    first, second = packets
    assert first["status"] == "delivered"
    assert first["queue_delay_s"] == pytest.approx(0.1)
    assert first["tx_delay_s"] == pytest.approx(0.2)
    assert first["prop_delay_s"] == pytest.approx(0.02)
    assert first["bit_hops_consumed"] == 20
    assert second["status"] == "dropped_overflow"
    assert second["bit_hops_consumed"] == 20


def test_region_map_is_exogenous_and_partitions_reference_backup_other():
    scenario = {
        "corridor_metadata": {
            "primary": {"reference_path": [[1, 2], [2, 3]]},
            "backup": {"path": [[1, 4], [4, 3]]},
        }
    }
    region_map = evidence.build_region_map(
        scenario, ["isl:1->2", "isl:2->3", "isl:1->4", "isl:4->3", "isl:9->8"])
    tags = {row["link_id"]: row["region_tag"] for row in region_map["links"]}
    assert tags["isl:1->2"] == "R0"
    assert tags["isl:4->3"] == "R1"
    assert tags["isl:9->8"] == "R2"


def test_baseline_evidence_writer_emits_complete_manifest(tmp_path):
    import time
    from CODE.scripts import ddqn_baseline

    rows = [
        {"packet_id": 1, "emit_time_s": 0.0, "bits": 10,
         "src_grid_id": "a", "dst_grid_id": "b"},
    ]
    result = {
        "fates": {1: "DELIVERED"},
        "deliveries": {1: {"delivered_at": 0.5, "path": [1, 2]}},
        "packet_events": [],
        "link_service_windows": [],
        "link_available_windows": [],
        "topology_trace": [],
        "congestion_metrics": {"links": {}},
        "queue_area_bits_s": {},
        "stop_time_s": 1.0,
        "horizon_s": 1.0,
        "learning": {},
    }
    decisions = evidence.DecisionAggregator()
    decisions.append({
        "pid": 1, "kind": "forward", "chosen": "N",
        "candidates": ["N"], "obs_mode": "refresh",
        "observation_at_start": {"neighbours": {}},
    })
    queues = evidence.QueueStateAggregator(buffer_bits=100, window_s=0.02)
    queues.append((0.0, 1, "N", 2, 0, False, 0, 0, False, "init", None))
    queues.append((0.1, 1, "N", 2, 0, False, 50, 0, True, "enqueue", 1))
    scenario = {"corridor_metadata": {
        "primary": {"reference_path": [[1, 2]]},
        "backup": {"path": [[2, 3]]},
    }}
    manifest = ddqn_baseline._write_evidence(
        tmp_path, result, rows, scenario, evidence_mode="summary",
        packet_classes={1: {"traffic_class": "background_safe", "flow_id": "f",
                            "seq_num": 1, "flow_type": "bg"}},
        decisions=decisions, queues=queues, run_started=time.perf_counter())
    assert manifest["packet_outcomes_complete"] is True
    assert manifest["queue_window_count"] > 0
    assert (tmp_path / "packets.csv.gz").is_file()
    assert (tmp_path / "isl-queue-summary.csv.gz").is_file()
    assert (tmp_path / "evidence-manifest.json").is_file()
    assert "decisions" not in manifest["artifacts"]
