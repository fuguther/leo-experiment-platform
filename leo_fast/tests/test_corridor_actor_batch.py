"""Fast-CI tests for Stage 1B PR4 flow-level CorridorActor and 50 ms epoch batch API."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from leo_fast.config import ConfigError, validate_config
from leo_fast.corridor_models import CorridorActor, build_corridor_actor
from leo_fast.corridor_rollout import (
    LossAwareCausalPolicy,
    actor_policy_fn,
    run_corridor_episode,
)
from leo_fast.runner import create_simulation


def _ring_learned_cfg(*, min_dwell_s: float = 0.2, duration_s: float = 0.6) -> dict:
    return {
        "duration_s": duration_s,
        "warmup_s": 0.0,
        "seed": 7,
        "max_hops": 64,
        "packet_pool_capacity": 128,
        "routing": "wide_corridor",
        "corridor": {
            "policy": "learned",
            "k": 4,
            "edge_penalty": 10.0,
            "node_penalty": 2.0,
            "feedback_enabled": True,
            "repair_enabled": True,
            "min_dwell_s": min_dwell_s,
        },
        "orbit": {
            "satellites": 6,
            "planes": 1,
            "inclination_deg": 0.0,
            "geometry_loss": False,
            "min_elevation_deg": 0.0,
            "max_isl_intra_km": 20000.0,
            "max_isl_inter_km": 20000.0,
        },
        "links": {
            "isl": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
            "uplink": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
            "downlink": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
        },
        "control": {
            "enabled": True,
            "interval_s": 0.05,
            "ttl_s": 0.5,
            "vis_k": 2,
            "enable_ddv": True,
            "local_telemetry_mode": "snapshot",
        },
    }


def test_corridor_actor_permutation_equivariance_and_masking():
    torch.manual_seed(123)
    actor = build_corridor_actor(hidden_dim=64, device="cpu")
    assert isinstance(actor, CorridorActor)
    with pytest.raises(ValueError):
        build_corridor_actor(device="cuda")

    rng = np.random.default_rng(42)
    flow_x = torch.tensor(rng.normal(size=(5, 16)), dtype=torch.float32)
    path_x = torch.tensor(rng.normal(size=(5, 7, 32)), dtype=torch.float32)
    valid = torch.tensor(
        [
            [1, 1, 1, 0, 1, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [1, 1, 0, 1, 0, 1, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )

    logits = actor(flow_x, path_x, valid)
    probs = torch.softmax(logits, dim=-1)
    assert torch.all(probs[~valid] < 1e-12)

    # Permute candidate slots by random permutation P and verify exact equivariance.
    perm = torch.tensor([4, 0, 6, 2, 5, 1, 3], dtype=torch.long)
    logits_p = actor(flow_x, path_x[:, perm, :], valid[:, perm])
    probs_p = torch.softmax(logits_p, dim=-1)

    valid_p = valid[:, perm]
    assert torch.max(torch.abs(logits[:, perm][valid_p] - logits_p[valid_p])).item() < 1e-5
    assert torch.max(torch.abs(probs[:, perm] - probs_p)).item() < 1e-5

    # BLOCKER 110-C: Extreme finite temperatures (both tiny and huge) MUST preserve zero probability on invalid slots.
    torch.manual_seed(4)
    for temp in (1e-12, 1e9):
        for _ in range(20):
            acts, _, _ = actor.select_actions(flow_x, path_x, valid, deterministic=False, temperature=temp)
            for i in range(valid.shape[0]):
                assert bool(valid[i, int(acts[i])])
    for bad_t in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            actor.select_actions(flow_x, path_x, valid, deterministic=False, temperature=bad_t)
        with pytest.raises(ValueError):
            actor.select_actions(
                np.zeros((0, 16), dtype=np.float32),
                np.zeros((0, 7, 32), dtype=np.float32),
                np.zeros((0, 7), dtype=np.bool_),
                deterministic=False,
                temperature=bad_t,
            )


def test_learned_corridor_config_and_e2e_rollout():
    cfg = _ring_learned_cfg(min_dwell_s=0.2, duration_s=0.70)
    norm = validate_config(cfg)
    assert norm["corridor"]["policy"] == "learned"
    assert norm["corridor"]["min_dwell_s"] == pytest.approx(0.2)

    bad = _ring_learned_cfg(min_dwell_s=-0.1)
    with pytest.raises(ConfigError):
        validate_config(bad)

    cells = [{"lat_deg": 0.0, "lon_deg": 0.0}, {"lat_deg": 0.0, "lon_deg": 180.0}]
    arrivals = [
        {"emit_time_s": 0.01 + 0.02 * i, "src_cell": 0, "dst_cell": 1, "bits": 12000, "flow_id": 7}
        for i in range(25)
    ]

    torch.manual_seed(7)
    actor = build_corridor_actor(hidden_dim=32, device="cpu")

    # Deterministic Actor rollout with critic snapshot enabled.
    sim = create_simulation(cfg, cells, arrivals)
    out = run_corridor_episode(
        sim,
        actor_policy_fn(actor, deterministic=True),
        include_critic=True,
        record_trajectory=True,
    )
    summary = out["summary"]
    assert summary["steady_delivery_rate"] == pytest.approx(1.0)
    assert summary["decisions"] == 0
    assert summary["rl_actual_inferences"] == 0
    assert summary["corridor_revisit_packets"] == 0
    assert out["timing"]["actor_forward_calls"] >= 10
    assert out["timing"]["actor_forward_rows"] == out["timing"]["actor_forward_calls"]

    total_critic_delivered = sum(step["critic"]["delta_delivered"] for step in out["trajectory"])
    assert total_critic_delivered == 25

    # Determinism check: identical Actor + seed -> identical summary.
    sim2 = create_simulation(cfg, cells, arrivals)
    out2 = run_corridor_episode(sim2, actor_policy_fn(actor, deterministic=True))
    assert out2["summary"]["steady_delivery_rate"] == summary["steady_delivery_rate"]
    assert out2["summary"]["mean_delay_s"] == summary["mean_delay_s"]
    assert out2["summary"]["events"] == summary["events"]

    # LossAwareCausalPolicy (C0+) end-to-end under node outage.
    outages = [{"kind": "node", "target_id": 1, "t_start": 0.0, "t_end": 0.70, "rate_scale": 0.0}]
    sim3 = create_simulation(_ring_learned_cfg(min_dwell_s=0.0, duration_s=0.70), cells, arrivals, outages)
    out3 = run_corridor_episode(sim3, LossAwareCausalPolicy())
    assert out3["summary"]["steady_delivery_rate"] == pytest.approx(1.0)
    assert out3["summary"]["corridor_revisit_packets"] == 0
