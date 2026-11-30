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
