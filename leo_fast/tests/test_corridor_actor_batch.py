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


def _v2_actor(**options):
    return CorridorActor(hidden_dim=16, actor_v2=True, mask_neighbor_ddv=True,
                         use_causal_prior=True, coupled=True, **options)


def _local(rows=(0, 1), epoch=1):
    from leo_fast.corridor_models import LocalBatch

    n = len(rows)
    ids = np.array(rows)
    return LocalBatch.from_batch(dict(
        epoch=epoch, actor_schema=2, flow_keys=np.stack((ids // 2, ids*0, ids*0+1, ids), 1),
        flow_x=np.eye(1, 16, dtype=np.float32).repeat(n, 0) * (ids[:, None] + 1) * .2,
        path_x=np.zeros((n, 3, 32), np.float32), valid=np.ones((n, 3), bool),
        keep_slot=np.zeros(n), flow_extra_x=np.ones((n, 2)), path_extra_x=np.ones((n, 3, 5)),
        candidate_path_hashes=np.tile(np.array([0, 2**63, 7], np.uint64), (n, 1)),
        present=np.ones((n, 3)), reason=np.zeros(n), episode_generation=np.ones(n),
        local_flow=np.repeat(np.arange(n), 2), local_slot=np.tile([0, 1], n),
        local_edge=np.full(n*2, -1, np.int32), installed_flow=np.arange(n),
        installed_edge=np.full(n, 2**32-1, np.uint32), critic={"queue": np.nan},
    ))


def test_v2_payload_without_critic():
    from leo_fast.corridor_models import LocalBatch
    from leo_fast.corridor_fluid_env import create_fluid_simulation

    cfg = _ring_learned_cfg(duration_s=.35)
    legacy = validate_config(cfg)["corridor"]
    assert not {"actor_v2", "identity_salt", "fluid_failure_ads"}.intersection(legacy)
    cfg["corridor"].update(actor_v2=True, fluid_failure_ads=True, identity_salt=2**64-1)
    for key, val in [("identity_salt", 2**64), ("identity_salt", -1), ("actor_v2", 1),
                     ("fluid_failure_ads", 0), ("policy", "C0")]:
        with pytest.raises(ConfigError):
            validate_config({**cfg, "corridor": {**cfg["corridor"], key: val}})
    cells = [dict(lat_deg=0., lon_deg=lon) for lon in (0., 180.)]
    trace = [dict(emit_time_s=.06, src_cell=0, dst_cell=1, bits=12000, flow_id=7)]
    actor = _v2_actor(local_resource=True, identity_salt=2**64-1)

    def compare(a, b):
        assert a["actor_schema"] == b["actor_schema"] == 2
        for key in LocalBatch.__dataclass_fields__:
            if key not in ("decision", "epoch"):
                assert a[key].dtype == b[key].dtype
                assert a[key].tobytes() == b[key].tobytes()
        hashes = a["candidate_path_hashes"]
        assert hashes.dtype == np.uint64 and hashes.shape == (len(a["valid"]), 5)
        assert (hashes[~a["present"].astype(bool)] == 0).all()
        assert not (a["valid"] & ~a["present"]).any()
        za, zb = [actor.proposal_logits(LocalBatch.from_batch(r)) for r in (a, b)]
        assert za.detach().numpy().tobytes() == zb.detach().numpy().tobytes()

    for factory in (create_simulation, create_fluid_simulation):
        batches, trajectories = [], []
        for critic in (False, True):
            sim = factory(cfg, cells, trace)
            empty = sim.run_until_corridor_epoch(include_critic=critic)
            assert empty["num_flows"] == 0
            sim.install_corridor_actions(empty["epoch"], [])
            full = sim.run_until_corridor_epoch(include_critic=critic)
            assert full["num_flows"] == 1
            assert full["present"].sum() == len(full["candidate_paths"][0])
            assert full["episode_generation"][0] == 1
            batches.append([empty, full])
            trajectory = run_corridor_episode(factory(cfg, cells, trace), actor_policy_fn(actor),
                                              include_critic=critic, record_trajectory=True)["trajectory"]
            trajectories.append([r for r in trajectory if not r["done"]])
        for pair in (batches, trajectories):
            assert len(pair[0]) == len(pair[1])
            for a, b in zip(*pair):
                compare(a, b)
        del full["local_edge"]
        with pytest.raises(ValueError):
            LocalBatch.from_batch(full)
    assert _local().candidate_path_hashes.numpy().view(np.uint64)[0].tolist() == [0, 2**63, 7]


def test_ingress_bit_isolation():
    from leo_fast.corridor_models import LocalBatch

    torch.manual_seed(11)
    actor = _v2_actor(local_resource=True)
    with torch.no_grad():
        actor.score_head[-1].weight.normal_()
        actor.out.weight.normal_()
    base = actor.proposal_logits(_local()).detach().numpy()
    for ids in [(1, 0), (3, 0, 2, 1), (2, 1, 0), (5, 2, 4, 1, 0)]:
        x = _local(ids)
        x.flow_x[x.flow_keys[:, 0] != 0] = 100
        x.path_x[:, :, 18:24] = torch.nan
        other = _local(epoch=2)
        other.flow_x.fill_(4.)
        logits = actor.proposal_logits(LocalBatch.collate([other, x])).detach().numpy()
        assert logits[[2 + ids.index(i) for i in (0, 1)]].tobytes() == base.tobytes()
    x = _local()
    x.flow_x[1, 0] += 1
    assert abs(actor.proposal_logits(x)[0, 0].item() - base[0, 0]) > 1e-6


def test_resource_self_exclusion():
    from leo_fast.corridor_models import resource_loads

    x = _local()
    x.keep_slot[0] = -1
    x.reason[1] = 1
    x.valid[1, 1:] = False
    r = torch.tensor([.8, .3], dtype=torch.double)
    q = torch.tensor([[.25, .75, 0], [1, 0, 0]], dtype=torch.double)
    for n, target, tol in [(1, 0., 1e-12), (2, .3, 1e-7)]:
        a, b = resource_loads(r, q, x.local_flow[:2*n], x.local_slot[:2*n], x.local_edge[:2*n],
                              x.installed_flow[:n], x.installed_edge[:n])
        for load in (a, b):
            assert (load[:2] - target).abs().max() < tol
    z = _v2_actor(local_resource=True, local_overload_weight=.4).proposal_logits(x)
    base = _v2_actor().proposal_logits(x)
    penalty = .4 * 20 * 1.25 * max(0, .2 + .4 - .55)**2
    assert (base[0, 0] - z[0, 0]).item() == pytest.approx(penalty, abs=1e-6)
    assert z[0, 2] == base[0, 2]  # zero-hop slot


def test_strong_prior_step_zero():
    x = _local()
    x.path_x[:, :, 31] = torch.tensor([.1, .9, .2])
    x.path_x[:, :, 30] = torch.tensor([.7, .3, 1.])
    x.path_x[:, :, 2] = torch.tensor([.3, .1, .4])
    x.path_x[:, :, 12] = torch.tensor([1., 0., 0.])
    e0 = LossAwareCausalPolicy(w_prop=.1, w_wait=.3, w_fb_wait=.4, w_timeout=2.5,
                               w_overlap=1.2, w_role=.6, w_switch=.02)
    e2, e3 = _v2_actor(), _v2_actor(local_resource=True)
    for actor in (e2, e3):
        assert actor.prior_weights[5].item() == np.float32(.60)
        assert actor.prior_temp == .05
        px = x.path_x.numpy()
        cost = (.1*px[..., 2] + .3*px[..., 15] + .4*px[..., 24] + 2.5*px[..., 29] +
                1.2*np.maximum(px[..., 30]-.65, 0)**2 + .3*(1-px[..., 31]) + .02*(1-px[..., 12]))
        z = actor.proposal_logits(x).detach().numpy()
        np.testing.assert_allclose(-.05*z, cost, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(e0(dict(path_x=px, valid=x.valid.numpy()))[0], z.argmax(1))
    assert torch.equal(e2.proposal_logits(x), e3.proposal_logits(x))
    a, b = [actor_policy_fn(actor, salt=42).propose(x) for actor in (e2, e3)]
    np.testing.assert_array_equal(a.actions, b.actions)
    assert (e0(dict(path_x=np.zeros_like(px), valid=x.valid.numpy()))[0] == 0).all()

    legacy = CorridorActor(hidden_dim=16, use_causal_prior=True)
    assert "actor_v2" not in legacy.export_config() and legacy.prior_temp == .25
    assert legacy.prior_weights[5].item() == np.float32(.3)
    for model in (legacy, e2, e3):
        clone = CorridorActor(**model.export_config())
        with torch.no_grad():
            model.prior_weights[5].fill_(.41)
        clone.load_state_dict(model.state_dict(), strict=True)
        assert clone.prior_weights[5].item() == np.float32(.41)
    with pytest.raises(RuntimeError):
        legacy.load_state_dict(e2.state_dict(), strict=True)
    with pytest.raises(ValueError):
        e2.select_actions(x.flow_x, x.path_x, x.valid)
    for mode in ("argmax", "hash_cdf", "independent"):
        with pytest.raises(ValueError):
            actor_policy_fn(e2, selection_mode=mode)
    e1 = CorridorActor(hidden_dim=16, actor_v2=True, mask_neighbor_ddv=True, use_causal_prior=True)
    independent = actor_policy_fn(e1, selection_mode="independent")
    for _ in range(2):
        draw = independent.propose(x)
        np.testing.assert_allclose(draw.probs, draw.q, atol=1e-12, rtol=0)
        independent.commit(draw, np.zeros(2, dtype=np.int64))
