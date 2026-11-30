from pathlib import Path

import pytest

from CODE.scripts import ddqn_baseline


@pytest.mark.parametrize("algorithm", ("ShortestPath", "QueueBackpressure", "NeighborDDQN", "GATDDQN"))
def test_retained_arm_configs_share_the_frozen_physical_contract(tmp_path, algorithm):
    mode = "train" if algorithm in ddqn_baseline.LEARNERS else "eval"
    resolved = ddqn_baseline._build_config(
        tmp_path / algorithm,
        algorithm=algorithm,
        seed=41,
        train_seed=11,
        mode=mode,
        threads=1,
        checkpoint=None,
        metadata=None,
    )["config"]
    assert resolved["scenario"]["num_satellites"] == 66
    assert resolved["scenario"]["num_planes"] == 6
    assert resolved["scenario"]["altitude_km"] == 780.0
    assert resolved["scenario"]["duration_s"] == 36.0
    assert resolved["links"]["isl_queue_bits"] == 2_400_000
    assert resolved["demand"]["packet_bits"] == 131_072
    assert resolved["control_plane"]["advertise_interval_s"] == 0.05
    assert resolved["control_plane"]["advertisement_protocol_version"] == 2
    assert resolved["demand"].get("deadline_s") is None
    assert resolved["demand"].get("research_deadline_s") is None
    assert resolved["demand"].get("retry") is None
    assert resolved["time_alignment"]["enabled"] is (algorithm == "QueueBackpressure")
    if algorithm in ddqn_baseline.LEARNERS:
        assert resolved["learning"]["algorithm"] == "ddqn"
        assert resolved["routing"]["contract"] == ddqn_baseline.CONTRACTS[algorithm]
        assert resolved["learning"]["reward"] == "distance_progress_v1"
    else:
        assert resolved["learning"]["algorithm"] == "none"


def test_gat_is_a_ddqn_observation_contract_not_a_sixth_algorithm():
    assert ddqn_baseline.ALGORITHMS == ("ShortestPath", "QueueBackpressure", "NeighborDDQN", "GATDDQN")
    assert ddqn_baseline.LEARNERS == frozenset(
        {"NeighborDDQN", "GATDDQN"})
    assert ddqn_baseline.CONTRACTS == {
        "NeighborDDQN": "DirectionalNeighbor", "GATDDQN": "GAT"}
    for removed in ("B4", "B5", "B6", "Ours", "C1", "C2", "C3", "C4"):
        assert removed not in ddqn_baseline.ALGORITHMS


@pytest.mark.parametrize("algorithm", ("B4", "B5", "B6", "Ours", "C1", "C2", "C3", "C4"))
def test_removed_algorithms_fail_closed(tmp_path, algorithm):
    with pytest.raises(ValueError, match="algorithm must be one of"):
        ddqn_baseline._build_config(
            tmp_path / "cell",
            algorithm=algorithm,
            seed=41,
            train_seed=11,
            mode="train",
            threads=1,
            checkpoint=None,
            metadata=None,
        )


def test_learning_scope_and_reference_adaptations_are_explicit(tmp_path):
    neighbor = ddqn_baseline._build_config(
        tmp_path / "neighbor", algorithm="NeighborDDQN", seed=41,
        train_seed=11, mode="train", threads=1,
        checkpoint=None, metadata=None)["config"]
    gat = ddqn_baseline._build_config(
        tmp_path / "gat", algorithm="GATDDQN", seed=41,
        train_seed=11, mode="train", threads=1,
        checkpoint=None, metadata=None)["config"]
    assert neighbor["learning"]["agent_scope"] == "per_satellite"
    assert gat["learning"]["agent_scope"] == "shared"
    assert neighbor["routing"]["contract"] == "DirectionalNeighbor"
    assert gat["routing"]["contract"] == "GAT"
    assert neighbor["learning"]["reward"] == "distance_progress_v1"
    assert gat["learning"]["reward"] == "distance_progress_v1"
    assert neighbor["learning"]["destination_neighbor_shortcut"] is True
    assert gat["learning"]["destination_neighbor_shortcut"] is True


@pytest.mark.parametrize("algorithm", ("NeighborDDQN", "GATDDQN"))
def test_checkpoint_eval_is_not_silently_rewritten_to_train(tmp_path, algorithm):
    checkpoint = tmp_path / "online.keras"
    checkpoint.write_bytes(b"checkpoint")
    metadata = tmp_path / "metadata.json"
    metadata.write_text("{}\n", encoding="utf-8")
    resolved = ddqn_baseline._build_config(
        tmp_path / "cell", algorithm=algorithm, seed=41, train_seed=11,
        mode="eval", threads=1, checkpoint=checkpoint,
        metadata=metadata)["config"]
    assert resolved["learning"]["mode"] == "eval"
    assert resolved["learning"]["fixed_inference"] is True


@pytest.mark.parametrize("algorithm", ("ShortestPath", "NeighborDDQN", "GATDDQN"))
def test_age_target_does_not_add_analysis_ranking_to_non_queue_arms(
        tmp_path, algorithm):
    resolved = ddqn_baseline._build_config(
        tmp_path / "cell", algorithm=algorithm, seed=41, train_seed=11,
        mode="train" if algorithm in ddqn_baseline.LEARNERS else "eval",
        threads=1, checkpoint=None, metadata=None,
        age_target_ms=50.0)["config"]
    assert resolved["time_alignment"]["enabled"] is False
    assert resolved["time_alignment"]["min_observation_age_s"] == pytest.approx(0.05)


def test_queue_backpressure_uses_the_shared_age_contract(tmp_path):
    resolved = ddqn_baseline._build_config(
        tmp_path / "cell", algorithm="QueueBackpressure", seed=41,
        train_seed=11, mode="eval", threads=1, checkpoint=None, metadata=None,
        age_target_ms=50.0)["config"]
    assert resolved["time_alignment"]["enabled"] is True
    assert resolved["time_alignment"]["min_observation_age_s"] == pytest.approx(0.05)
