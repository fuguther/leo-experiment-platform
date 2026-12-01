import pytest

from CODE.scripts import baseline_matrix, ddqn_baseline


def test_core_matrix_has_four_algorithms_and_paired_world_counts():
    jobs = baseline_matrix._test_jobs(False)
    assert len(jobs) == 68
    assert {job[1] for job in jobs} == set(baseline_matrix.ALGORITHMS)
    e01 = {job[2] for job in jobs if job[0].startswith("E01-")}
    e02 = {job[2] for job in jobs if job[0].startswith("E02-")}
    e04 = {job[2] for job in jobs if job[0].startswith("E04-")}
    e05 = {job[2] for job in jobs if job[0].startswith("E05-")}
    assert e01 == e02
    assert e04 == e05


def test_load_sweep_adds_40_cells_with_five_calibrated_levels():
    core = baseline_matrix._test_jobs(False)
    sweep = baseline_matrix._test_jobs(True)
    assert len(sweep) == len(core) + 40
    loads = {
        job[0].split("-")[1]
        for job in sweep if job[0].startswith("LOAD-")}
    assert loads == set(baseline_matrix.LOAD_SWEEP_LOADS)


def test_cell_identity_reuses_only_matching_completed_cells():
    identity = baseline_matrix._cell_identity(
        "NeighborDDQN", "test", "eval", 42, "pressure", "overload", 50.0,
        "a" * 64)
    summary = {
        "algorithm": "NeighborDDQN", "mode": "eval", "scenario": "pressure",
        "load": "overload", "environment_seed": 42,
        "age_target_ms": 50.0, "checkpoint_sha256": "a" * 64,
        "config_sha256": "1" * 64, "code_sha256": "2" * 64,
        "natural_end": True, "conservation_ok": True,
    }
    assert baseline_matrix._identity_matches(summary, identity)
    summary["checkpoint_sha256"] = "b" * 64
    assert not baseline_matrix._identity_matches(summary, identity)


def test_training_identity_does_not_require_preexisting_checkpoint_hash():
    identity = baseline_matrix._cell_identity(
        "GATDDQN", "train", "train", 201, "pressure", "overload", 50.0, None)
    summary = {
        "algorithm": "GATDDQN", "mode": "train", "scenario": "pressure",
        "load": "overload", "environment_seed": 201,
        "age_target_ms": 50.0, "checkpoint_sha256": "c" * 64,
        "config_sha256": "1" * 64, "code_sha256": "2" * 64,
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


def test_validation_and_test_stages_use_eval_mode_distinct_paths():
    validation = baseline_matrix._cell_identity(
        "NeighborDDQN", "validation", "eval", 901, "pressure", "overload",
        50.0, "a" * 64)
    test = baseline_matrix._cell_identity(
        "NeighborDDQN", "test", "eval", 901, "pressure", "overload",
        50.0, "a" * 64)
    root = baseline_matrix.Path("/tmp/run")
    assert validation["mode"] == test["mode"] == "eval"
    assert baseline_matrix._cell_path(root, validation) != baseline_matrix._cell_path(root, test)


def test_cell_identity_rejects_stage_mode_mismatch():
    with pytest.raises(ValueError):
        baseline_matrix._cell_identity(
            "NeighborDDQN", "test", "train", 42, "pressure", "overload",
            50.0, "a" * 64)


def test_validation_child_cli_receives_eval_mode(tmp_path):
    identity = baseline_matrix._cell_identity(
        "NeighborDDQN", "validation", "eval", 901, "pressure", "overload",
        50.0, "a" * 64)
    command = baseline_matrix._cell_command(
        identity, tmp_path / "validation", threads=1, evidence_mode="summary",
        checkpoint=tmp_path / "online.keras",
        metadata=tmp_path / "metadata.json")
    assert command[command.index("--mode") + 1] == "eval"
    assert "validation" not in command


def test_training_and_validation_worlds_are_independent_and_cross_conditions():
    assert len(baseline_matrix.TRAIN_ROUNDS) == 3
    train_seeds = {item[1] for item in baseline_matrix.TRAIN_ROUNDS}
    validation_seeds = {item[0] for item in baseline_matrix.VALIDATION_ROUNDS}
    assert train_seeds.isdisjoint(validation_seeds)
    assert len({item[2] for item in baseline_matrix.TRAIN_ROUNDS}) >= 3
    assert {item[3] for item in baseline_matrix.TRAIN_ROUNDS} >= {"overload", "light"}


def test_frozen_contract_counts_match_executable_jobs():
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[3] / (
        "EXPERIMENTS/baseline-four-20261201/matrix-contract.json")
    contract = json.loads(path.read_text(encoding="utf-8"))
    jobs = baseline_matrix._test_jobs(True)
    assert contract["task_counts"]["total_test_cells"] == len(jobs)
    assert contract["task_counts"]["core_test_cells"] == len(
        baseline_matrix._test_jobs(False))
    assert contract["task_counts"]["training_cells"] == (
        len(baseline_matrix.LEARNERS) * len(baseline_matrix.TRAIN_ROUNDS))


def test_all_test_jobs_have_unique_labels():
    labels = [job[0] for job in baseline_matrix._test_jobs(True)]
    assert len(labels) == len(set(labels))


def test_analysis_reports_coverage_paired_deltas_and_not_computable_boundary():
    rows = []
    for algorithm, pdr, p99 in (
            ("ShortestPath", 0.80, 0.20),
            ("QueueBackpressure", 0.82, 0.19),
            ("NeighborDDQN", 0.84, 0.18),
            ("GATDDQN", 0.83, 0.185)):
        rows.append({
            "cell_label": f"E03-s45-{algorithm}",
            "algorithm": algorithm,
            "scenario": "pressure_corridor_switch_fast_mid",
            "pdr": pdr,
            "p99_latency_s": p99,
            "control_bits": 10,
            "traffic_classes": {},
            "evidence": {
                "goodput_mbps": pdr * 100,
                "bit_hop_efficiency": 8.0 - pdr,
                "regions": [{"region_tag": "R0", "queue_area_total_bits_s": 1.0}],
            },
        })
    analysis = baseline_matrix._analysis(rows, selected={})
    assert analysis["paired_vs_shortest_path"]["NeighborDDQN"][
        "mean_pdr_delta"] == pytest.approx(0.04)
    assert analysis["by_algorithm"]["GATDDQN"]["cells"] == 1
    assert analysis["not_computable"]["macs_per_step"].startswith("retained TF")
    assert analysis["coverage"]["actual_cells"] == 4


def test_frozen_selection_overrides_bind_snapshot_paths_and_hashes(tmp_path):
    selected = {"NeighborDDQN": {"selected_round": 1}}
    checkpoints = {}
    metadata = {}
    specs = []
    meta_specs = []
    for algorithm in sorted(baseline_matrix.LEARNERS):
        checkpoint = tmp_path / f"{algorithm}.keras"
        checkpoint.write_bytes(algorithm.encode("utf-8"))
        meta = tmp_path / f"{algorithm}-metadata.json"
        meta.write_text("{}\n", encoding="utf-8")
        checkpoints[algorithm] = checkpoint
        metadata[algorithm] = meta
        specs.append((algorithm, str(checkpoint)))
        meta_specs.append((algorithm, str(meta)))
    result = baseline_matrix._apply_checkpoint_overrides(
        selected, specs, meta_specs)
    for algorithm in baseline_matrix.LEARNERS:
        item = result[algorithm]
        assert item["selected_checkpoint"] == str(checkpoints[algorithm])
        assert item["selected_metadata"] == str(metadata[algorithm])
        assert item["selected_checkpoint_sha256"] == baseline_matrix._sha(
            checkpoints[algorithm])


def test_release_runner_rewrites_selected_checkpoint_path_tokens():
    from CODE.scripts.remote import release_protocol
    argv = [
        "--selected-checkpoint", "NeighborDDQN", "/old/checkpoint.keras",
        "--selected-metadata", "NeighborDDQN", "/old/metadata.json",
    ]
    rewritten = release_protocol._rewrite_input_argv(argv, {
        "/old/checkpoint.keras": "/snapshot/checkpoint.keras",
        "/old/metadata.json": "/snapshot/metadata.json",
    })
    assert rewritten == [
        "--selected-checkpoint", "NeighborDDQN", "/snapshot/checkpoint.keras",
        "--selected-metadata", "NeighborDDQN", "/snapshot/metadata.json",
    ]


def test_materialized_checkpoint_pair_has_sibling_layout_and_verified_hashes(
        tmp_path):
    from pathlib import Path
    checkpoint = tmp_path / "input-checkpoint"
    checkpoint.write_bytes(b"model")
    metadata = tmp_path / "input-metadata"
    metadata.write_text("{\"contract\": \"GAT\"}\n", encoding="utf-8")
    selected = {
        "GATDDQN": {
            "selected_checkpoint": str(checkpoint),
            "selected_metadata": str(metadata),
        }
    }
    result = baseline_matrix._materialize_checkpoint_pairs(
        tmp_path / "run", selected)
    item = result["GATDDQN"]
    assert Path(item["selected_checkpoint"]).name == "online.keras"
    assert Path(item["selected_metadata"]).name == "metadata.json"
    assert Path(item["selected_checkpoint"]).parent == Path(
        item["selected_metadata"]).parent
    assert Path(item["selected_checkpoint"]).read_bytes() == b"model"
    assert (tmp_path / "run" / "frozen-checkpoints.json").is_file()
