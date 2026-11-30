from types import SimpleNamespace

import pytest

from CODE.leo_sim import kernel


def test_destination_neighbor_shortcut_uses_received_serving_set_only():
    owner = SimpleNamespace(
        cfg_learning={
            "algorithm": "ddqn",
            "destination_neighbor_shortcut": True,
        },
        topo={0: {"N": 1, "E": 2}},
        _serving_source=lambda sat, dst, now, hops: [2],
        env=SimpleNamespace(now=1.0),
    )
    packet = SimpleNamespace(dst="target")
    assert kernel.Kernel._destination_neighbor_shortcut(
        owner, 0, packet, {"N": True, "E": True}) == "E"
    assert kernel.Kernel._destination_neighbor_shortcut(
        owner, 0, packet, {"N": True, "E": False}) is None


def test_destination_neighbor_shortcut_can_be_disabled_or_non_ddqn():
    packet = SimpleNamespace(dst="target")
    for cfg in (
            {"algorithm": "ddqn", "destination_neighbor_shortcut": False},
            {"algorithm": "none", "destination_neighbor_shortcut": True}):
        owner = SimpleNamespace(
            cfg_learning=cfg,
            topo={0: {"E": 2}},
            _serving_source=lambda *_args: [2],
            env=SimpleNamespace(now=1.0),
        )
        assert kernel.Kernel._destination_neighbor_shortcut(
            owner, 0, packet, {"E": True}) is None
