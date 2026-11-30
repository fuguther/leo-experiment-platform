import pytest

from CODE.scripts import baseline_matrix, ddqn_baseline


def test_core_matrix_has_four_algorithms_and_paired_world_counts():
    jobs = baseline_matrix._test_jobs(False)
    assert len(jobs) == 52
    assert {job[1] for job in jobs} == set(baseline_matrix.ALGORITHMS)
    e01 = {job[2] for job in jobs if job[0].startswith("E01-")}
    e02 = {job[2] for job in jobs if job[0].startswith("E02-")}
    e04 = {job[2] for job in jobs if job[0].startswith("E04-")}
    e05 = {job[2] for job in jobs if job[0].startswith("E05-")}
    assert e01 == e02
    assert e04 == e05


def test_load_sweep_adds_32_cells_with_four_loads():
    core = baseline_matrix._test_jobs(False)
    sweep = baseline_matrix._test_jobs(True)
    assert len(sweep) == len(core) + 32
    loads = {
        job[4] for job in sweep if job[0].startswith("LOAD-")}
    assert loads == set(baseline_matrix.LOAD_SWEEP_LOADS)


def test_cell_identity_reuses_only_matching_completed_cells():
    identity = baseline_matrix._cell_identity(
        "NeighborDDQN", "test", 42, "pressure", "overload", 50.0, "a" * 64)
    summary = {
        "algorithm": "NeighborDDQN", "mode": "test", "scenario": "pressure",
        "load": "overload", "environment_seed": 42,
        "age_target_ms": 50.0, "checkpoint_sha256": "a" * 64,
        "natural_end": True, "conservation_ok": True,
    }
    assert baseline_matrix._identity_matches(summary, identity)
    summary["checkpoint_sha256"] = "b" * 64
    assert not baseline_matrix._identity_matches(summary, identity)


def test_training_identity_does_not_require_preexisting_checkpoint_hash():
    identity = baseline_matrix._cell_identity(
        "GATDDQN", "train", 201, "pressure", "overload", 50.0, None)
    summary = {
        "algorithm": "GATDDQN", "mode": "train", "scenario": "pressure",
        "load": "overload", "environment_seed": 201,
        "age_target_ms": 50.0, "checkpoint_sha256": "c" * 64,
        "natural_end": True, "conservation_ok": True,
    }
    assert baseline_matrix._identity_matches(summary, identity)


def test_summary_mode_computes_full_cohort_and_tail_metrics(tmp_path):
    traffic = tmp_path / "traffic"
    traffic.mkdir()
    (traffic / "packet-classes.csv").write_text(
        "packet_id,traffic_class\n1,hot\n2,bg\n3,bg\n", encoding="utf-8")
    rows = [
        {"packet_id": 1, "emit_time_s": 1.0},
        {"packet_id": 2, "emit_time_s": 2.0},
        {"packet_id": 3, "emit_time_s": 3.0},
    ]
    result = {
        "fates": {1: "DELIVERED", 2: "ISL_QUEUE_OVERFLOW", 3: "IN_SYSTEM_AT_STOP"},
        "deliveries": {1: {"delivered_at": 1.2, "path": [0, 1]}},
        "congestion_metrics": {"packets": {"huge": True}, "links": {"l": 1}},
        "queue_area_bits_s": {"isl_data": 10.0},
        "occupied": {"isl_s": 1.0},
        "topology_trace": [],
        "retry_reinjections": 0,
    }
    summary = ddqn_baseline._cohort_summary(rows, result, tmp_path)
    assert summary["pdr"] == pytest.approx(1 / 3)
    assert summary["pending_ratio"] == pytest.approx(1 / 3)
    assert summary["failed_packets"] == 1
    assert summary["mean_latency_s"] == pytest.approx(0.2)
    assert summary["traffic_classes"]["hot"]["delivered_packets"] == 1
    assert summary["traffic_classes"]["bg"]["failed_packets"] == 1
    assert "packets" not in summary["congestion_metrics_summary"]
