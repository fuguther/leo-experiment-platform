import json
from pathlib import Path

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
        "C1": "full", "C2": "full", "C3": "upgrade", "C4": "full"}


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
            "representative_trajectories_path": "representative-trajectories.json",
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
