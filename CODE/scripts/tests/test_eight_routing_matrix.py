from collections import defaultdict
import json
from pathlib import Path
import sys

import pytest

from CODE.scripts import eight_routing_matrix as matrix
from CODE.scripts import eight_routing_study as study


def test_frozen_task_count_and_seed_counts():
    assert sum(len(v) for v in matrix.ENV_SEEDS.values()) == 13
    assert sum(len(v) for v in matrix.ENV_SEEDS.values()) * len(matrix.ALGORITHMS) == 104
    assert len(matrix.CANDIDATES) * matrix.TRAIN_ROUNDS * len(matrix.VALIDATION_SEEDS) == 36
    assert not set(matrix.VALIDATION_SEEDS) & {
        seed for values in matrix.ENV_SEEDS.values() for seed in values}


def test_scenario_id_mapping_is_explicit_and_variants_are_frozen():
    assert study.scenario_spec("E01", "overload")["scene"] == "pressure_corridor_switch_fast_165"
    assert study.scenario_spec("E01", "overload") == study.scenario_spec("E02", "overload")
    assert study.scenario_spec("E04", "overload")["scene"] == "pressure"
    assert study.scenario_spec("E05", "overload")["scene"] == "pressure_separated"
    assert study.scenario_spec("E06", "overload")["scene"] == "pressure_corridor_switch_irregular_165"
    assert matrix.CANDIDATE_VARIANTS == {
        "C1": "full", "C2": "auto", "C3": "upgrade", "C4": "full"}
    assert matrix.ALGORITHMS == ("SP", "ANALYTIC", "B4", "B5", "C1", "C2", "C3", "C4")


def test_cell_ids_do_not_repeat_the_stage_name():
    assert matrix._cell_id("E01", 42, "SP") == "test-E01-s42-SP"


def test_task_spec_records_candidate_variant_and_legal_age_policy(tmp_path):
    spec = matrix._task_spec(
        "E01", 42, "C3", input_dir=tmp_path, mode="eval", age_target=20.0)
    assert spec["candidate_variant"] == "upgrade"
    assert spec["age_target_ms"] == 20.0
    assert spec["age_fallback"] == "real_async"
    assert spec["threads"] == 4


def test_paired_worlds_match_exact_business_and_matched_offered_timing(tmp_path):
    scenarios = {}
    pairs_to_build = [
        (scenario, seed)
        for scenario in ("E01", "E02")
        for seed in matrix.ENV_SEEDS[scenario]
    ] + [("E04", 47), ("E05", 47)]
    for scenario, seed in pairs_to_build:
        path = tmp_path / f"{scenario}-s{seed}"
        study.build_scenario_input(path, scenario=scenario, seed=seed)
        scenarios[(scenario, seed)] = path
    pairs = matrix.validate_paired_worlds(scenarios)
    assert pairs["E01/E02"]["status"] == "MATCHED_EXACT_BUSINESS_TRACE"
    assert pairs["E04/E05"]["status"] == "MATCHED_OFFERED_BITS_AND_EMISSION_TIMING"
    assert pairs["E04/E05"]["checks"][0]["identity"]["total_offered_bits"] == 8_233_811_968
    config = json.loads((scenarios[("E04", 47)] / "config.json").read_text())
    assert config["scenario"]["num_satellites"] == 66
    assert config["scenario"]["num_planes"] == 6
    assert config["scenario"]["altitude_km"] == 780.0
    assert config["links"]["isl_queue_bits"] == 2_400_000
    assert config["demand"]["packet_bits"] == 131_072
    assert config["scenario"]["duration_s"] == 36.0
    assert config["control_plane"]["advertise_interval_s"] == 0.05
    assert config["demand"]["deadline_s"] is None
    assert config["demand"]["research_deadline_s"] is None
    assert "retry" not in config["demand"]
    e01 = json.loads((scenarios[("E01", 42)] / "scenario.json").read_text())
    e02 = json.loads((scenarios[("E02", 42)] / "scenario.json").read_text())
    assert e01["exogenous_regions_sha256"] == e02["exogenous_regions_sha256"]
    regions = json.loads(Path(e01["exogenous_regions_path"]).read_text())
    assert len(regions["slices"]) == 36
    assert any(link["region_tag"] == "R0"
               for link in regions["slices"][0]["links"].values())
    assert all(link["dist_to_R0_hops"] == 0
               for link in regions["slices"][0]["links"].values()
               if link["region_tag"] == "R0")
    classes = study._packet_classes(e01)
    flow_sequences = defaultdict(list)
    for item in classes.values():
        flow_sequences[item["flow_id"]].append(int(item["seq_num"]))
    assert all(seq == list(range(1, len(seq) + 1)) for seq in flow_sequences.values())
    for alg in matrix.CANDIDATES:
        spec = matrix._task_spec(
            "E04", 47, alg, input_dir=scenarios[("E04", 47)], mode="train",
            age_target=50.0)
        if alg == "C2":
            spec.update(c2_tail_mode="ru", c2_failure_penalty_ms=60_000.0)
        raw = study.pigou_study.cell_config(config, spec)
        learning = study.leo_config.resolve_config(raw)["config"]["learning"]
        assert learning["candidate_age_target_ms"] == 50.0
        assert learning["candidate_certified_no_removal"] is False
        if alg == "C2":
            assert learning["candidate_c2_tail_mode"] == "ru"


def _summary(alg):
    return {
        "schema": "four-routing-cell/v2",
        "scenario_id": "E01",
        "scenario": "pressure_corridor_switch_fast_165",
        "load": "overload",
        "alg": alg,
        "seed": 42,
        "mode": "eval",
        "candidate_variant": matrix.CANDIDATE_VARIANTS.get(alg, "native"),
        "age_target_ms": 20.0,
        "elapsed_wall_s": 1.0,
        "execution": {"execution_class": "development"},
        "full_cohort": {
            "offered_packets": 2,
            "offered_bits": 262144,
            "delivered_packets": 1,
            "delivered_bits": 131072,
            "delivery_ratio": 0.5,
            "pending_packets": 0,
            "failed_packets": 1,
            "censored_packets": 0,
            "unresolved_packets": 0,
            "delivered_nearest_rank_p99_s": 1.0,
            "penalized_nearest_rank_p99_s": 2.0,
            "effective_goodput_bps": 100.0,
            "delivery_cdf": [{"q": 100, "latency_s": 1.0}],
            "ccdf": [{"latency_s": 60.0, "ccdf_complete_cohort": 0.5}],
            "latency_components": {"delivered_samples": 1},
        },
        "metrics": {"pdr": 0.5, "tx_goodput": 0.5},
        "aoi": {
            "samples": 2, "target_ms": 20.0, "mean_ms": 24.0,
            "median_ms": 24.0, "p95_ms": 30.0, "max_ms": 30.0,
            "fallback_rate": 0.25, "missing_age_rate": 0.0,
            "feasibility_status": "OBSERVED_IN_BAND_AND_FALLBACK",
            "histogram_5ms": {"20": 1, "30": 1},
            "target_in_band_rate_all_offers": 0.75,
        },
        "resource_usage": {
            "load_amplification": 1.2, "actual_isl_service_bit_hops": 4,
            "control_bits_offered": 100,
        },
        "capture": {
            "decision_events": {"observed_events": 2},
            "packet_outcomes": {"path": "packet-outcomes.jsonl.gz"},
            "resource_events_path": "resource-events.jsonl.gz",
            "timeline_path": "timeline.jsonl.gz",
            "decisions_path": "decisions.jsonl.gz",
            "topology_trace_path": "topology-trace.jsonl.gz",
            "representative_trajectories_path": "representative-trajectories.json",
        },
        "queue_windows_20ms": [{
            "window_start_s": 0.0, "window_s": 0.02,
            "sat": 0, "direction": "N", "peer": 1, "generation": 1,
            "observed_duration_s": 0.02, "mean_total_queue_bits": 100.0,
            "max_total_queue_bits": 120, "distance_km": 3200.0,
            "distance_definition": "straight_line_isl_range_at_window_start_s",
            "region_available": False,
            "region_reason": "no frozen spatial-region contract was supplied for this matrix",
        }],
        "engineering_cost": {
            "peak_rss_kb": 4096, "cpu_user_s": 0.5,
            "cpu_system_s": 0.1, "cpu_affinity_count": 4,
        },
        "topology": {
            "num_satellites": 66, "num_planes": 6, "altitude_km": 780,
            "isl_queue_bits": 2400000, "control_interval_s": 0.05,
            "duration_s": 36.0,
        },
        "scenario_identity": {
            "trace_sha256": "a" * 64,
            "schedule_sha256": "b" * 64,
        },
        "od": [{
            "source": "Beijing", "destination": "NewYork",
            "traffic_class": "corridor", "layer": "background",
            "offered_packets": 2, "delivered_packets": 1,
        }],
        "paths": {"(0, 1, 2)": 1},
        "link_windows": [{
            "window_start_s": 0.0, "sat": 0, "direction": "N", "peer": 1,
            "samples": 2, "mean_queue_bits": 100.0, "max_queue_bits": 120,
            "mean_age_ms": 25.0, "age_samples": 2, "fallbacks": 0,
        }],
        "receipt": {"receipt_sha256": "c" * 64},
        "performance_claim_eligible": False,
    }


def test_figure_export_contains_all_24_classes_without_synthetic_results(tmp_path):
    rows = [_summary(alg) for alg in matrix.ALGORITHMS]
    selection = {
        alg: {
            "round": 2, "selected_round": 2, "checkpoint": "/ckpt",
            "checkpoint_sha256": "d" * 64, "candidate_variant": "full",
            "validation": [{
                "round": 2, "validation_seeds": [101, 102, 103],
                "mean_delivery_ratio": 0.5, "worst_penalized_p99_s": 2.0,
                "mean_effective_goodput_bps": 100.0,
            }],
        } for alg in matrix.CANDIDATES
    }
    training = {
        alg: [{
            "round": round_no,
            "cell": str(tmp_path / f"{alg}-{round_no}"),
            "checkpoint_sha256": "e" * 64,
        } for round_no in (1, 2, 3)]
        for alg in matrix.CANDIDATES
    }
    for values in training.values():
        for item in values:
            cell = Path(item["cell"])
            cell.mkdir(parents=True)
            (cell / "summary.json").write_text(json.dumps({
                "elapsed_wall_s": 1.0,
                "learning": {
                    "train_steps": 1, "decisions": 2, "transitions": 2,
                    "replay_size": 2, "last_loss": 0.5,
                },
            }))
    matrix.export_artifacts(tmp_path, training, selection, rows)
    files = sorted((tmp_path / "figure-data").glob("F*.csv"))
    assert len(files) == 24
    assert {path.name[:3] for path in files} == {
        f"F{index:02d}" for index in range(1, 25)}
    manifest = json.loads(
        (tmp_path / "figure-data" / "manifest.json").read_text())
    assert manifest["not_experimental_claim"] is True
    coverage = json.loads(
        (tmp_path / "figure-data" / "metric-coverage.json").read_text())
    assert coverage["charts"]["F14"]["status"] == "partial"
    assert coverage["charts"]["F16"]["status"] == "unavailable"
    assert coverage["charts"]["F24"]["status"] == "partial"
    f14 = (tmp_path / "figure-data" / "F14_congestion_distance_time.csv").read_text()
    f19 = (tmp_path / "figure-data" / "F19_event_trace.csv").read_text()
    f24 = (tmp_path / "figure-data" / "F24_engineering_cost.csv").read_text()
    assert "3200.0" in f14
    assert "resource-events.jsonl.gz" in f19
    assert "4096" in f24


def test_queue_window_geometry_and_engineering_cost_are_native():
    env = {
        "scenario": {
            "num_satellites": 4, "num_planes": 2, "altitude_km": 780.0,
            "inclination_deg": 86.4, "min_elevation_deg": 10.0,
            "geometry_epoch_s": 1080.0,
        },
        "links": {"max_isl_km": 6000.0},
    }
    positions = study._topology_positions(env, at_s=0.0)
    assert len(positions) == 4
    assert all(-90.0 <= row["lat_deg"] <= 90.0 for row in positions)
    windows = study._enrich_queue_windows([{
        "window_start_s": 0.0, "sat": 0, "peer": 2,
        "mean_total_queue_bits": 10.0,
    }], env)
    assert windows[0]["distance_km"] > 0.0
    assert windows[0]["region_available"] is False
    cost = study._engineering_cost()
    assert cost["peak_rss_kb"] > 0
    assert cost["cpu_user_s"] >= 0.0
    overhead = study._overhead_contract(
        {"control_plane": {"advertise_interval_s": 0.05, "packet_bits": 1024}},
        {"alg": "C1", "mode": "train"}, {
            "online_parameter_count": 12480,
            "inference_us_p50": 10.0, "inference_us_p99": 20.0,
            "total_transitions": 7,
        }, 1.25)
    assert overhead["param_count"] == 12480
    assert overhead["ctrl_beacon_nominal_bps_per_isl"] == pytest.approx(20480.0)
    assert overhead["ctrl_beacon_rate_source"] == "nominal_config_not_native_measurement"
    assert overhead["train_wall_time_s"] is None
    assert overhead["train_env_steps"] == 7
    assert overhead["macs_per_step"] is None


def test_queue_windows_are_event_driven_and_time_weighted():
    agg = study.QueueEventAggregator(0.02, buffer_bits=150)
    agg.append((0.0, 0, "N", 1, 1, False, 0, 0, False, "init", 1))
    agg.append((0.01, 0, "N", 1, 1, False, 100, 20, False, "enqueue", 1))
    agg.append((0.03, 0, "N", 1, 1, False, 0, 0, False, "drain", 1))
    rows = agg.finalize(0.04)
    assert len(rows) == 2
    assert rows[0]["mean_data_queue_bits"] == pytest.approx(50.0)
    assert rows[0]["mean_control_queue_bits"] == pytest.approx(10.0)
    assert rows[1]["mean_total_queue_bits"] == pytest.approx(60.0)
    assert rows[0]["time_above_threshold_s"][0.7] == pytest.approx(0.01)
    assert rows[0]["excess_occupancy_seconds"][0.7] == pytest.approx(0.001)
    assert rows[0]["time_above_threshold_s"][0.8] == 0.0
    assert dict(rows[0]["active_duration_by_queue_bits_s"]) == pytest.approx(
        {0: 0.01, 120: 0.01})
    assert all(row["source"] == "native_queue_transition_event_time_integral"
               for row in rows)


def test_delivery_curves_keep_failed_and_pending_mass_in_denominator(tmp_path):
    import gzip

    path = tmp_path / "curve.jsonl.gz"
    times = [0.1, 0.1, 0.2]
    assert study._write_delivery_curve(path, times, 4, 1.0) == 4
    with gzip.open(path, "rt") as stream:
        exact = [json.loads(line) for line in stream]
    assert [p["delivery_probability"] for p in exact] == [0, 0.5, 0.75, 0.75]
    cdf, ccdf = study._cohort_curves(times, 4, 1.0, 3.0)
    assert cdf == exact
    assert next(row for row in ccdf if row["latency_s"] == 0.2)[
        "ccdf_complete_cohort"] == 0.25
    assert ccdf[-1]["ccdf_complete_cohort"] == 0
    assert study._conditional_cvar95(list(range(30))) == pytest.approx(28 + 2 / 3)


def test_native_work_counts_partial_transmission_of_a_lost_packet():
    events = [
        {"kind": "service_start", "stage": "isl", "pid": 1, "link_id": "u", "at": 0},
        {"kind": "service_start", "stage": "isl", "pid": 1, "link_id": "v", "at": 1},
        {"kind": "service_start", "stage": "isl", "pid": 2, "link_id": "v", "at": 2},
    ]
    windows = [
        {"stage": "isl", "pid": 1, "link_id": "u", "start": 0,
         "bits": 100, "capacity_bits": 100, "outcome": "ok"},
        {"stage": "isl", "pid": 1, "link_id": "v", "start": 1,
         "bits": 100, "capacity_bits": 30, "outcome": "failed"},
    ]
    work, hops, unmatched = study._packet_link_work(events, windows)
    assert dict(work) == {1: 130}
    assert dict(hops) == {1: 1}
    assert unmatched == {2}


def test_reordering_uses_earliest_higher_receiver_position_within_each_flow():
    deliveries = [(0, "a", 1), (1, "a", 7), (2, "b", 20), (3, "a", 9), (4, "a", 5)]
    outcomes = [
        {"flow_id": flow, "seq_num": seq,
         "delivery_event_order": t, "delivered_at_s": t, "delivered": True}
        for t, flow, seq in deliveries
    ]
    summary = study._flow_reordering(outcomes)
    assert summary["reordered_packets"] == 1
    assert summary["reordered_packet_ratio"] == 0.2
    assert summary["mean_reordering_extent"] == 2


def test_reordering_missing_identity_reports_denominator_not_zero():
    outcomes = [{
        "flow_id": None, "seq_num": 0, "delivery_event_order": 0,
        "delivered_at_s": 0.1, "delivered": True,
    }]
    summary = study._flow_reordering(outcomes)
    assert summary["available"] is False
    assert summary["reason"] == "missing_frozen_flow_identity"
    assert summary["delivered_packets"] == 1
    assert summary["reordered_packets"] is None
    assert summary["denominator"] == "delivered_packets_in_receive_order"


def test_positive_spread_preserves_local_worsening_when_outer_net_is_zero():
    identity = {"exogenous_regions_sha256": "test-identity", "trace_sha256": "trace"}
    rows = [{"scenario_id": "E04", "seed": 1, "alg": alg, "scenario_identity": identity}
            for alg in ("SP", "C1")]
    r0, bad, improved = ("R0", 0, 1), ("R1", 1, 2), ("R2", 2, 3)
    sp, c1 = ("E04", 1, "SP"), ("E04", 1, "C1")
    area = {sp: {(*r0, 0.7): 3.0, (*improved, 0.7): 2.0},
            c1: {(*r0, 0.7): 1.0, (*bad, 0.7): 2.0}}
    coverage = {key: dict.fromkeys((r0, bad, improved), 1.0) for key in (sp, c1)}
    result = list(matrix._relief_spread_rows(rows, area, coverage))[1]
    assert result["relief_s"] == 2.0
    assert result["spread_net_s"] == 0.0
    assert result["positive_spread_s"] == 2.0
    coverage[c1][r0] = 0.9
    assert not any(row["available"]
                   for row in matrix._relief_spread_rows(rows, area, coverage))


def test_age_target_cache_view_excludes_future_and_selects_legal_band():
    from CODE.leo_sim import control
    from CODE.leo_sim.rl.observations import AgeTargetCacheView
    cache = control.LocalCache()
    cache.put(control.CacheEntry(1, {}, 0.90, 0.91, 1.0, 1))
    cache.put(control.CacheEntry(1, {}, 0.95, 0.955, 1.0, 1))
    cache.put(control.CacheEntry(1, {}, 0.99, 1.10, 1.0, 1))
    view = AgeTargetCacheView(
        cache, target_ms=50.0, band_ms=10.0, fallback="missing", now=1.0)
    entries = view.valid_entries(1.0)
    assert entries[1].generated_at == 0.95
    assert view.entry(1) is entries[1]
    assert all(entry.received_at <= 1.0 for entry in entries.values())
    zero = AgeTargetCacheView(cache, target_ms=0.0, fallback="missing", now=1.0)
    assert zero.entry(1) is None


@pytest.mark.parametrize("alg", ("SP", "ANALYTIC"))
def test_cell_runner_persists_native_artifacts_and_rejects_tampering(
        tmp_path, monkeypatch, alg):
    from CODE.leo_sim.tests.test_four_routing_integration import (
        _small_branch_geometry, _small_native_four_cfg,
    )

    base = _small_native_four_cfg("pa_msc_pair", "PA_MSC_PAIR_V1")["config"]
    base["routing"]["learning_enabled"] = False
    base["routing"]["contract"] = "neighbor_1hop"
    base["learning"] = {"algorithm": "none"}
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    (input_dir / "scenario.json").write_text("{}")
    (input_dir / "config.json").write_text(json.dumps(base))
    run_kernel = study.kernel.run_simulation
    monkeypatch.setattr(study.kernel, "run_simulation", lambda *args, **kwargs:
                        run_kernel(*args, geometry=_small_branch_geometry(), **kwargs))
    spec = matrix._task_spec("E07", 50, alg, input_dir=input_dir,
                             mode="eval", age_target=50.0, threads=1)
    cell = tmp_path / "cell"
    summary = study.simulate_cell(cell, spec)
    cohort = summary["full_cohort"]
    assert cohort["offered_packets"] > 0
    assert cohort["delivery_cdf"][-1]["delivered_by_t"] == cohort["delivered_packets"]
    assert summary["queue_windows_20ms"]["rows"] > 0
    assert matrix._valid_cell_artifacts(cell, summary)
    (cell / "queue-windows-20ms.jsonl.gz").write_bytes(b"tampered")
    assert not matrix._valid_cell_artifacts(cell, summary)


def test_baseline_identity_and_cell_request_identity_are_explicit(tmp_path):
    checkpoint = tmp_path / "online.keras"
    checkpoint.write_bytes(b"weights")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({
        "algorithm": "ddqn", "contract": "neighbor_1hop",
        "checkpoint_sha256": matrix._sha(checkpoint),
        "weights_purpose": "trained", "seed": 11,
        "train_steps": 3, "transitions": 7,
    }))
    identity = matrix._checkpoint_identity(checkpoint, "B4", metadata)
    assert identity["algorithm"] == "ddqn"
    assert identity["contract"] == "neighbor_1hop"
    metadata.write_text(json.dumps({
        "algorithm": "ddqn", "contract": "GAT",
        "checkpoint_sha256": matrix._sha(checkpoint),
        "weights_purpose": "trained",
    }))
    with pytest.raises(ValueError, match="identity mismatch"):
        matrix._checkpoint_identity(checkpoint, "B4", metadata)
    spec = {"alg": "C1", "seed": 1}
    first = study.request_identity(spec, checkpoint=checkpoint)
    checkpoint.write_bytes(b"different")
    second = study.request_identity(spec, checkpoint=checkpoint)
    assert first["sha256"] != second["sha256"]


def test_execute_quarantines_a_passed_cell_when_request_identity_changes(
        tmp_path, monkeypatch):
    spec = {"alg": "SP", "seed": 1}
    cell = tmp_path / "tests" / "test-E01-s42-SP"
    cell.mkdir(parents=True)
    (cell / "sentinel.txt").write_text("old")
    (cell / "summary.json").write_text(json.dumps({
        "status": "passed", "request_identity_sha256": "old",
        "code_sha256": study.receipt.code_sha256(),
    }))
    requested = study.request_identity(spec)
    code = (
        "import json,sys; from pathlib import Path; "
        "p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
        "p.joinpath('summary.json').write_text(json.dumps("
        "{'status':'passed','request_identity_sha256':sys.argv[2],"
        "'code_sha256':sys.argv[3]}))")
    monkeypatch.setattr(matrix, "_study_argv", lambda *_a, **_k: [
        sys.executable, "-c", code, str(cell), requested["sha256"],
        study.receipt.code_sha256(),
    ])
    result = matrix._execute(cell, spec, timeout_s=30)
    assert result["status"] == "passed"
    quarantined = tmp_path / "failed-attempts" / "test-E01-s42-SP-attempt-01"
    assert (quarantined / "sentinel.txt").read_text() == "old"
    assert not (cell / "sentinel.txt").exists()


def test_c3_training_runs_distinct_predictor_world_and_binds_output_hash(
        tmp_path, monkeypatch):
    import time

    calls = []

    def fake_execute(cell, spec, **_kwargs):
        calls.append((cell.name, spec))
        if spec.get("pair_phase") != "predictor_warmstart":
            return {"status": "passed"}
        cell.mkdir(parents=True)
        checkpoint = cell / "predictor-warmstart.pt"
        checkpoint.write_bytes(b"test predictor")
        return {"artifacts_sha256": {checkpoint.name: study._sha(checkpoint)}}

    monkeypatch.setattr(matrix, "_execute", fake_execute)
    spec = matrix._task_spec("E03", 11, "C3", input_dir=tmp_path / "r1",
                             mode="train", age_target=50.0, threads=1)
    matrix._execute_training_cell(
        tmp_path / "training" / "C3-r1", spec, warmstart_input=tmp_path / "pretrain",
        global_deadline=time.monotonic() + 30, cpu_list="0", memory_limit_gib=1)
    assert [name for name, _ in calls] == ["C3-predictor-warmstart", "C3-r1"]
    assert calls[0][1]["seed"] == 12
    assert calls[1][1]["seed"] == 11
    staged = calls[1][1]
    assert study.request_identity(staged)["pair_predictor_sha256"] == (
        staged["pair_predictor_sha256"])
    Path(staged["pair_predictor_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="warmstart hash"):
        study.request_identity(staged)


def test_decision_sink_retains_exhaustive_action_switch_and_legality_counters():
    sink = study.SampledEventSink(modulus=97, max_records=100)
    sink.append({
        "kind": "forward", "pid": 1, "chosen": "N", "decision_id": 1,
        "candidates": ["N", "S"], "obs": {"dim": 10},
    })
    sink.append({
        "kind": "forward", "pid": 1, "chosen": "S", "decision_id": 2,
        "candidates": ["N", "S"], "obs": {"dim": 10},
    })
    sink.append({
        "kind": "forward", "pid": 2, "chosen": "E", "decision_id": 3,
        "candidates": ["N", "S"], "obs": None,
    })
    sink.append({
        "kind": "hold", "pid": 3, "chosen": None,
        "candidates": [], "obs": {"dim": 10}, "decision_id": 10,
    })
    summary = sink.summary()
    assert summary["action_distribution_all_decisions"] == {
        "E": 1, "N": 1, "S": 1}
    assert summary["switched_decisions"] == 1
    assert summary["repeated_decisions"] == 0
    assert summary["action_legality_violations"] == 1
    assert summary["missing_observation_summaries"] == 1
    assert summary["decision_events_total"] == 4
    assert summary["decision_distribution_by_kind"] == {
        "forward": 3, "hold": 1}
    assert summary["candidate_count_distribution"] == {"0": 1, "2": 3}
