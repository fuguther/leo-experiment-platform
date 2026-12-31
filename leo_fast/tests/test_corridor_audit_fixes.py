"""Regression tests for corridor-audit-fixes-v3 config and actor overload options."""
from __future__ import annotations

import pytest
import torch

from leo_fast.config import ConfigError, bind_config, validate_config
from leo_fast.corridor_models import CorridorActor, build_corridor_actor


def _ring_cfg(*, policy: str = "learned", buffer_norm_wait=None) -> dict:
    corridor = {
        "policy": policy,
        "k": 4,
        "edge_penalty": 10.0,
        "node_penalty": 2.0,
        "min_dwell_s": 0.0,
    }
    if buffer_norm_wait is not None:
        corridor["buffer_norm_wait"] = buffer_norm_wait
    return {
        "duration_s": 0.2,
        "warmup_s": 0.0,
        "seed": 7,
        "max_hops": 64,
        "packet_pool_capacity": 128,
        "routing": "wide_corridor",
        "corridor": corridor,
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
        "control": {"enabled": False},
    }


def _v2_actor(**kwargs) -> CorridorActor:
    return CorridorActor(
        hidden_dim=16,
        actor_v2=True,
        mask_neighbor_ddv=True,
        use_causal_prior=True,
        local_resource=True,
        coupled=True,
        **kwargs,
    )


def _resource_delta(actor: CorridorActor, hops: int, *, flows: int = 1,
                    rate: float = 0.9536, shared_edge: bool = False):
    z = torch.zeros((flows, 1), requires_grad=True)
    flow = torch.zeros((flows, 16))
    flow[:, 0] = rate
    extra = torch.zeros((flows, 1, 5))
    if shared_edge:
        f = torch.arange(flows, dtype=torch.long)
        k = torch.zeros(flows, dtype=torch.long)
        arc = torch.full((flows,), 7, dtype=torch.long)
    else:
        edges = torch.arange(1, hops + 1, dtype=torch.long)
        f = torch.zeros(hops * flows, dtype=torch.long)
        for i in range(flows):
            f[i * hops:(i + 1) * hops] = i
        k = torch.zeros(hops * flows, dtype=torch.long)
        arc = edges.repeat(flows)
    installed_flow = torch.empty(0, dtype=torch.long)
    installed_edge = torch.empty(0, dtype=torch.long)
    return actor._resource_delta(z, flow, extra, f, k, arc,
                                 installed_flow, installed_edge)


def test_corridor_buffer_norm_wait_config_and_bindings():
    norm = validate_config(_ring_cfg())
    assert norm["corridor"].get("buffer_norm_wait", False) is False
    assert bind_config(_ring_cfg()).corridor_config.buffer_norm_wait is False

    assert validate_config(_ring_cfg(buffer_norm_wait=False))["corridor"]["buffer_norm_wait"] is False
    assert validate_config(_ring_cfg(buffer_norm_wait=True))["corridor"]["buffer_norm_wait"] is True
    assert bind_config(_ring_cfg(buffer_norm_wait=True)).corridor_config.buffer_norm_wait is True
    assert validate_config(_ring_cfg(policy="C0", buffer_norm_wait=True))["corridor"]["buffer_norm_wait"] is True
    assert bind_config(_ring_cfg(policy="C0", buffer_norm_wait=True)).corridor_config.buffer_norm_wait is True

    for bad in (1, 0, "true"):
        with pytest.raises(ConfigError):
            validate_config(_ring_cfg(buffer_norm_wait=bad))
    cfg = _ring_cfg()
    cfg["corridor"]["buffer_norm_wait"] = None
    with pytest.raises(ConfigError):
        validate_config(cfg)


def test_corridor_actor_overload_shared_only_zero_length_bias():
    actor = _v2_actor(overload_shared_only=True, local_overload_weight=1.0)
    outputs = [_resource_delta(actor, hops) for hops in (1, 10)]
    for out in outputs:
        assert out.shape == (1, 1)
        assert out.abs().max().item() == 0.0

    legacy = _v2_actor(overload_shared_only=False, local_overload_weight=1.0)
    legacy_out = _resource_delta(legacy, 10)
    inv_t = legacy.prior_log_inv_temp.clamp(-3, 4).exp().item()
    old_penalty = (1.0 + 0.25 * 10) * max(0.0, 0.9536 - 0.55) ** 2
    assert legacy_out.item() == pytest.approx(inv_t * old_penalty, abs=1e-5)
    assert legacy_out.item() > 0.0


def test_corridor_actor_overload_shared_only_contention_and_gradients():
    actor = _v2_actor(overload_shared_only=True, local_overload_weight=1.0)
    out = _resource_delta(actor, 1, flows=2, rate=0.6, shared_edge=True)
    assert out.shape == (2, 1)
    assert (out > 0).all()
    inv_t = actor.prior_log_inv_temp.clamp(-3, 4).exp().item()
    expected = inv_t * 1.25 * (0.65 * 0.6 + 0.6 - 0.85) ** 2
    torch.testing.assert_close(out, torch.full_like(out, expected), rtol=1e-6, atol=1e-5)
    out.sum().backward()
    assert torch.isfinite(actor.local_overload_weight.grad).all()
    assert actor.local_overload_weight.grad.item() > 0.0
    for param in actor.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()


def test_corridor_actor_overload_shared_only_config_roundtrip():
    assert CorridorActor.overload_shared_only is False
    legacy = CorridorActor(hidden_dim=16, use_causal_prior=True)
    assert legacy.overload_shared_only is False
    legacy_cfg = legacy.export_config()
    assert legacy_cfg["overload_shared_only"] is False
    legacy_clone = CorridorActor(**legacy_cfg)
    assert legacy_clone.overload_shared_only is False
    legacy_clone.load_state_dict(legacy.state_dict(), strict=True)

    actor = _v2_actor(overload_shared_only=True, local_overload_weight=0.5)
    cfg = actor.export_config()
    assert cfg["overload_shared_only"] is True
    clone = CorridorActor(**cfg)
    assert clone.overload_shared_only is True
    clone.load_state_dict(actor.state_dict(), strict=True)

    built = build_corridor_actor(
        hidden_dim=16, actor_v2=True, mask_neighbor_ddv=True, use_causal_prior=True,
        local_resource=True, coupled=True, overload_shared_only=True,
    )
    assert built.overload_shared_only is True
    assert build_corridor_actor(hidden_dim=16).overload_shared_only is False

    with pytest.raises(ValueError):
        CorridorActor(hidden_dim=16, actor_v2=True, mask_neighbor_ddv=True,
                      use_causal_prior=True, overload_shared_only=True)
    with pytest.raises(ValueError):
        _v2_actor(overload_shared_only=1)
