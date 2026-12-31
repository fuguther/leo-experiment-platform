"""Public ephemeris payload, masked learning and ingress-local execution."""
import numpy as np
import pytest
import torch

from leo_fast.config import ConfigError, validate_config
from leo_fast.corridor_fluid_env import create_fluid_simulation
from leo_fast.corridor_mappo import CorridorMAPPOConfig, CorridorMAPPOTrainer
from leo_fast.corridor_models import CorridorActor, GeoLocalBatch, LocalBatch
from leo_fast.corridor_rollout import actor_policy_fn, run_corridor_episode
from leo_fast.runner import create_simulation
from leo_fast.tests.test_corridor_actor_batch import _local, _ring_learned_cfg, _v2_actor


def _geo(ids=(0, 1)):
    x = _local(ids)
    keys = x.flow_keys[:, 3, None].float()
    return GeoLocalBatch(**vars(x), geo_flow_x=(keys + torch.arange(6)).sin(),
                         geo_path_x=(keys[:, None] + torch.arange(18).reshape(3, 6)).cos())


def test_ingress_bit_isolation():
    torch.manual_seed(11)
    actor = _v2_actor(local_resource=True, geo_v3=True)
    with torch.no_grad():
        for layer in (actor.score_head[-1], actor.out, actor.geo_flow_encoder, actor.geo_path_encoder):
            layer.weight.normal_(std=.1)
    base = actor.proposal_logits(_geo()).detach().numpy()
    for ids in [(1, 0), (3, 0, 2, 1), (2, 1, 0), (5, 2, 4, 1, 0), tuple(reversed(range(80)))]:
        x = _geo(ids)
        remote = x.flow_keys[:, 0] != 0
        x.flow_x[remote] = 100
        x.geo_flow_x[remote] = -77
        x.geo_path_x[remote] = 55
        x.path_x[..., 18:24] = torch.nan
        other = _geo()
        other.flow_x.fill_(4.)
        logits = actor.proposal_logits(LocalBatch.collate([other, x])).detach().numpy()
        assert logits[[2 + ids.index(i) for i in (0, 1)]].tobytes() == base.tobytes()
    x = _geo()
    x.geo_path_x[0, 0].neg_()
    assert actor.proposal_logits(x).detach().numpy().tobytes() != base.tobytes()


def test_zero_init_and_masked_gradients():
    torch.manual_seed(18)
    base = _v2_actor(local_resource=True, local_overload_weight=1.5)
    torch.manual_seed(18)
    actor = _v2_actor(local_resource=True, local_overload_weight=1.5, geo_v3=True)
    x = _geo()
    x.path_x[..., 31] = torch.tensor([.3, .7, .4])
    x.valid[0, 1] = False
    for t in (x.path_x, x.path_extra_x, x.geo_path_x):
        t[~x.valid] = torch.nan
    for layer in (actor.geo_flow_encoder, actor.geo_path_encoder):
        assert not layer.weight.count_nonzero()
    expected = base.proposal_logits(x)
    assert torch.equal(actor.proposal_logits(x), expected)
    # A zero score head alone could hide nonzero residuals.
    with torch.no_grad():
        base.score_head[-1].weight.normal_()
    actor.load_state_dict(base.state_dict(), strict=False)
    x.geo_path_x.requires_grad_()
    logits = actor.proposal_logits(x)
    assert torch.equal(logits, base.proposal_logits(x))
    logits[x.valid].square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)
    assert actor.geo_flow_encoder.weight.grad.abs().sum() > 0
    assert actor.geo_path_encoder.weight.grad.abs().sum() > 0
    assert not x.geo_path_x.grad[~x.valid].count_nonzero()
    clone = CorridorActor(**actor.export_config())
    clone.load_state_dict(actor.state_dict(), strict=True)
    assert torch.equal(clone.proposal_logits(x), logits)
    with pytest.raises(ValueError, match="geo_v3"):
        actor.proposal_logits(_local())
    with pytest.raises(ValueError, match="mix"):
        LocalBatch.collate([_local(), x])


def test_native_rollout_and_replay():
    cfg = _ring_learned_cfg(min_dwell_s=0, duration_s=.25)
    cfg["corridor"]["actor_v2"] = True
    legacy = validate_config(cfg)
    cfg["control"]["corridor_geo_v3"] = False
    assert validate_config(cfg) == legacy
    cfg["control"]["corridor_geo_v3"] = 1
    with pytest.raises(ConfigError):
        validate_config(cfg)
    cfg["control"]["corridor_geo_v3"] = True
    cells = [dict(lat_deg=0., lon_deg=lon) for lon in (0., 180.)]
    trace = [dict(emit_time_s=.06, src_cell=0, dst_cell=1, bits=12000, flow_id=7)]
    trainer = CorridorMAPPOTrainer(CorridorMAPPOConfig(
        mode="C1_ippo", hidden_dim=16, actor_v2=True, geo_v3=True,
        use_causal_prior=True, coupled=True, local_resource=True))
    assert trainer.actor.geo_v3
    pairs = []
    for factory in (create_simulation, create_fluid_simulation):
        result = run_corridor_episode(factory(cfg, cells, trace), actor_policy_fn(trainer.actor),
                                      include_critic=True, record_trajectory=True)
        steps = result["trajectory"]
        assert steps[0]["geo_flow_x"].shape == (0, 6)
        assert steps[-1]["done"] and steps[-1]["geo_path_x"].shape == (0, 5, 6)
        x = LocalBatch.from_batch(steps[1])
        assert x.geo_flow_x.shape == (1, 6) and x.geo_path_x.shape == (1, 5, 6)
        assert x.geo_path_x.dtype == torch.float32 and not x.geo_path_x[~x.valid].count_nonzero()
        assert torch.isfinite(trainer.actor.proposal_logits(x)[x.valid]).all()
        pairs.append(x)
        del steps[1]["geo_flow_x"]
        with pytest.raises(ValueError, match="geo_flow_x"):
            LocalBatch.from_batch(steps[1])
    for name in ("geo_flow_x", "geo_path_x"):
        np.testing.assert_array_equal(*(getattr(x, name).numpy() for x in pairs))


def test_constant_channel_stats():
    constant = torch.full((10001,), 1e8)
    data = torch.stack((constant, torch.arange(len(constant)), constant.remainder(3) * 1e-8), 1)
    data[0, 2] = 0.
    mean, std = CorridorMAPPOTrainer._channel_stats([data[:23], data[23:]])
    assert mean.dtype == std.dtype == torch.float32
    assert std[0] == std[2] == 1
    assert not ((data - mean) / std)[:, 0].count_nonzero()
    torch.testing.assert_close(std[1], data[:, 1].double().std(unbiased=False).float())


def test_legacy_whole_model_checkpoint_compat():
    """Whole-model actors pickled before geo_v3 existed lack instance attr `geo_v3`."""
    from leo_fast.corridor_models import build_corridor_actor

    for actor_v2 in (False, True):
        actor = build_corridor_actor(
            hidden_dim=16,
            mask_neighbor_ddv=actor_v2,
            use_causal_prior=actor_v2,
            actor_v2=actor_v2,
            local_resource=actor_v2,
            coupled=actor_v2,
        )
        del actor.__dict__["geo_v3"]
        assert actor.geo_v3 is False
        cfg = actor.export_config()
        assert "geo_v3" not in cfg
        fx = torch.zeros((1, actor.flow_dim), dtype=torch.float32)
        px = torch.zeros((1, 2, actor.path_dim), dtype=torch.float32)
        valid = torch.tensor([[True, True]])
        if not actor_v2:
            logits = actor(fx, px, valid)
            assert torch.isfinite(logits).all()
        else:
            batch = LocalBatch(
                flow_x=fx,
                path_x=px,
                valid=valid,
                keep_slot=torch.tensor([-1], dtype=torch.int64),
                flow_keys=torch.zeros((1, 4), dtype=torch.int64),
                flow_extra_x=torch.zeros((1, 2), dtype=torch.float32),
                path_extra_x=torch.zeros((1, 2, 5), dtype=torch.float32),
                candidate_path_hashes=torch.tensor([[1, 2]], dtype=torch.int64),
                present=valid,
                reason=torch.zeros((1,), dtype=torch.int64),
                episode_generation=torch.zeros((1,), dtype=torch.int64),
                local_flow=torch.zeros((0,), dtype=torch.int64),
                local_slot=torch.zeros((0,), dtype=torch.int64),
                local_edge=torch.zeros((0,), dtype=torch.int64),
                installed_flow=torch.zeros((0,), dtype=torch.int64),
                installed_edge=torch.zeros((0,), dtype=torch.int64),
                decision=torch.zeros((1,), dtype=torch.int64),
            )
            logits = actor.proposal_logits(batch)
            assert torch.isfinite(logits).all()
