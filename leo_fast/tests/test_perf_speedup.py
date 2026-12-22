"""Wave-2A performance speedup regression tests."""
from __future__ import annotations

import inspect
import types

import pytest


class _FakeTrainer:
    def __init__(self, scope: str = "per_satellite"):
        self.scope = scope
        self.mode = "train"
        self.batch_size = 2
        self.satellites = 4
        self.versions: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}

    def train_step_metrics(self, batch, agent=0, *, materialize=True):
        key = 0 if self.scope == "shared" else int(agent)
        self.versions[key] = self.versions.get(key, 0) + 1
        return {"loss": 0.25, "agent": key, "version": self.versions[key]}

    def export_flat_weights(self, sat_ids=None):
        if sat_ids is None:
            if self.scope == "shared":
                return [self.versions.get(0, 0)]
            return [self.versions.get(agent, 0) for agent in range(self.satellites)]
        return [self.versions.get(int(agent), 0) for agent in sat_ids]


class _FakeSimulation:
    def __init__(self, batches, trainer):
        self.batches = [list(batch) for batch in batches]
        self.trainer = trainer
        self.syncs: list[tuple[list[int] | None, list[int]]] = []
        self.synced_versions = {agent: 0 for agent in range(4)}
        self.finalized_versions: dict[int, int] | None = None

    def done(self):
        return not self.batches

    def run_until_train_ready(self):
        return self.batches.pop(0)

    def sample_replay(self, raw_agent, count):
        return {"agent": raw_agent, "count": count}

    def sync_weights(self, weights, sat_ids=None):
        values = list(weights)
        ids = None if sat_ids is None else [int(value) for value in sat_ids]
        self.syncs.append((ids, values))
        if ids is None:
            if self.trainer.scope == "shared":
                self.synced_versions[0] = values[0]
            else:
                for agent, value in enumerate(values):
                    self.synced_versions[agent] = value
        else:
            for agent, value in zip(ids, values, strict=True):
                self.synced_versions[agent] = value

    def finalize(self):
        self.finalized_versions = dict(self.synced_versions)
        return {"ok": True}


def test_train_until_done_validates_sync_weights_every():
    from leo_fast.runner import train_until_done

    for value in (0, -1, True, 1.0, "1", None):
        with pytest.raises(ValueError, match="sync_weights_every"):
            train_until_done(None, None, sync_weights_every=value)


@pytest.mark.parametrize("scope", ["per_satellite", "shared"])
def test_sync_weights_every_reduces_sync_calls(scope):
    from leo_fast.runner import train_until_done

    if scope == "shared":
        batches = [[0, 0, 0, 0]]
    else:
        batches = [[0, 1, 2, 3]]

    trainer_one = _FakeTrainer(scope)
    sim_one = _FakeSimulation(batches, trainer_one)
    assert train_until_done(sim_one, trainer_one, sync_weights_every=1) == {"ok": True}
    assert len(sim_one.syncs) == 5  # initial sync + one per update

    trainer_four = _FakeTrainer(scope)
    sim_four = _FakeSimulation(batches, trainer_four)
    assert train_until_done(sim_four, trainer_four, sync_weights_every=4) == {"ok": True}
    assert len(sim_four.syncs) == 2  # initial sync + one flush for the whole batch
    assert sim_four.finalized_versions[0] == trainer_four.versions[0]
    for agent in range(4):
        assert sim_four.synced_versions[agent] == trainer_four.versions[agent]


def test_shared_sync_period_survives_batch_boundaries():
    from leo_fast.runner import train_until_done

    trainer = _FakeTrainer("shared")
    sim = _FakeSimulation([[0, 0], [0, 0, 0]], trainer)
    assert train_until_done(sim, trainer, sync_weights_every=4) == {"ok": True}
    assert [entry[1][0] for entry in sim.syncs] == [0, 2, 4, 5]
    assert [entry[0] for entry in sim.syncs] == [None, None, None, None]
    assert sim.finalized_versions[0] == trainer.versions[0] == 5


def test_train_until_done_syncs_dirty_weights_before_finalize():
    from leo_fast.runner import train_until_done

    trainer = _FakeTrainer("per_satellite")
    sim = _FakeSimulation([[0, 1], [2, 3]], trainer)
    assert train_until_done(sim, trainer, sync_weights_every=4, batch_size=1) == {"ok": True}
    assert [entry[0] for entry in sim.syncs] == [None, [0, 1], [2, 3]]
    for agent in range(4):
        assert sim.synced_versions[agent] == trainer.versions[agent] == 1
        assert sim.finalized_versions[agent] == 1


def test_train_until_done_sync_timing_metrics():
    from leo_fast.runner import train_until_done

    trainer = _FakeTrainer("per_satellite")
    sim = _FakeSimulation([[0, 1, 2, 3]], trainer)
    metrics = []
    train_until_done(
        sim,
        trainer,
        batch_size=1,
        sync_weights_every=4,
        train_metrics_callback=metrics.append,
    )
    assert len(metrics) == 4
    for item in metrics[:-1]:
        assert item["timing_s"]["sync_weights"] == 0.0
    assert metrics[-1]["timing_s"]["sync_weights"] >= 0.0


def test_train_until_done_probes_signature_once(monkeypatch):
    from leo_fast import runner

    calls = 0
    real_signature = inspect.signature

    def counting_signature(function):
        nonlocal calls
        calls += 1
        return real_signature(function)

    monkeypatch.setattr(runner, "inspect", types.SimpleNamespace(signature=counting_signature))
    trainer = _FakeTrainer("per_satellite")
    sim = _FakeSimulation([[0, 1], [2, 3], [0, 2]], trainer)
    assert runner.train_until_done(sim, trainer, sync_weights_every=4) == {"ok": True}
    assert calls == 1

    fallback = _FakeTrainer("per_satellite")
    batch = {"agent": 0}
    loss, metrics = runner._invoke_trainer_step(
        fallback, batch, 0, materialize=False
    )
    assert loss == 0.25 and metrics is None


def test_perf_probe_cli_new_options():
    from leo_fast.perf_probe import _cli_parser

    parser = _cli_parser()
    defaults = parser.parse_args([])
    assert defaults.train_every is None
    assert defaults.batch_size is None
    assert defaults.sync_weights_every == 1
    assert defaults.tle_path is None
    assert defaults.scale == "tier1_66"

    for scale in ("tier1_66", "tier1p5_288", "tier1p5_588", "tier2_1584", "tier3_tle"):
        parsed = parser.parse_args(["--scale", scale])
        assert parsed.scale == scale

    parsed = parser.parse_args(
        [
            "--scale",
            "tier3_tle",
            "--train-every",
            "2048",
            "--batch-size",
            "128",
            "--sync-weights-every",
            "4",
            "--tle-path",
            "/tmp/catalog.tle",
        ]
    )
    assert parsed.scale == "tier3_tle"
    assert parsed.train_every == 2048
    assert parsed.batch_size == 128
    assert parsed.sync_weights_every == 4
    assert parsed.tle_path == "/tmp/catalog.tle"


def test_perf_probe_rl_parameters_reach_case_and_worker(monkeypatch):
    from leo_fast import perf_probe, scenarios

    captured_build = {}

    def fake_build_scenario(name, scale="tier1_66", seed=7, **overrides):
        captured_build.update(
            {"name": name, "scale": scale, "seed": seed, "overrides": overrides}
        )
        return types.SimpleNamespace(
            config={
                "learning": {
                    "mode": "train",
                    "train_every": 8,
                    "batch_size": 4,
                    "model": {"observation": "edge_tree", "scope": "shared"},
                }
            },
            cells=[],
            arrivals=[],
            outages=[],
            metadata={},
        )

    monkeypatch.setattr(scenarios, "build_scenario", fake_build_scenario)
    setup = perf_probe._prepare_rl_case(
        scale="tier3_tle",
        duration_s=0.5,
        seed=3,
        observation="edge_tree",
        train_every=2048,
        batch_size=128,
        tle_path="/tmp/catalog.tle",
    )
    assert setup["config"]["learning"]["train_every"] == 2048
    assert setup["config"]["learning"]["batch_size"] == 128
    assert captured_build["overrides"]["tle_path"] == "/tmp/catalog.tle"

    payloads = []

    def fake_run_worker(kind, payload):
        payloads.append((kind, dict(payload)))
        return {
            "repeat": payload["repeat"],
            "pid": 1234,
            "scale": payload["scale"],
            "duration_s": payload["duration_s"],
            "episodes": payload["episodes"],
            "seed": payload["seed"],
            "observation": payload["observation"],
            "scenario_build_s": 0.0,
            "sim_run_s": 0.0,
            "replay_sample_s": 0.0,
            "torch_update_s": 0.0,
            "weight_sync_s": 0.0,
            "val_eval_s": 0.0,
            "io_save_s": 0.0,
            "other_s": 0.0,
            "total_s": 0.0,
            "emitted_packets": 0,
            "delivered_packets": 0,
            "processed_events": 0,
            "delivery_pct": 0.0,
            "conservation_ok": True,
            "peak_rss_mb": 32.0,
        }

    monkeypatch.setattr(perf_probe, "_run_worker", fake_run_worker)
    report = perf_probe.profile_rl_train(
        scale="tier1_66",
        duration_s=0.5,
        episodes=1,
        repeats=1,
        seed=601,
        train_every=2048,
        batch_size=128,
        sync_weights_every=4,
        tle_path="/tmp/catalog.tle",
    )
    assert report["repeats"] == 1
    assert len(payloads) == 1
    kind, payload = payloads[0]
    assert kind == "train"
    assert payload["train_every"] == 2048
    assert payload["batch_size"] == 128
    assert payload["sync_weights_every"] == 4
    assert payload["tle_path"] == "/tmp/catalog.tle"


def _torch_edge_config(*, mode="train", two_hop=True):
    return {
        "duration_s": 1.5,
        "seed": 7,
        "routing": "learned",
        "orbit": {
            "satellites": 2,
            "planes": 1,
            "inclination_deg": 0.0,
            "min_elevation_deg": 0.0,
            "geometry_loss": False,
            "max_isl_intra_km": 20_000,
            "max_isl_inter_km": 20_000,
        },
        "links": {
            name: {"constant_bps": 120_000_000, "buffer_bits": 480_000}
            for name in ("isl", "uplink", "downlink")
        },
        "control": {"interval_s": 0.02, "ttl_s": 0.5, "vis_k": 2},
        "max_hops": 8,
        "packet_pool_capacity": 1200,
        "learning": {
            "mode": mode,
            "replay_capacity_per_agent": 64,
            "batch_size": 4,
            "train_every": 64,
            "edge_aux_weight": 0.0,
            "model": {
                "observation": "edge_tree",
                "hidden1": 16,
                "hidden2": 12,
                "edge_two_hop": two_hop,
                "edge_kl_alpha": 0.0,
                "edge_sibling_mode": "mean",
                "edge_prior_gating": False,
            },
        },
    }


def test_fast_edge_affine_matches_reference_forward_and_gradients():
    torch = pytest.importorskip("torch")
    from leo_fast.models import EDGE_ROW_WIDTH, EdgeTreeQNetwork

    reference = EdgeTreeQNetwork(
        16, 12, two_hop=True, sibling_context=True, seed=62, fast_affine=False
    )
    fast = EdgeTreeQNetwork(
        16, 12, two_hop=True, sibling_context=True, seed=62, fast_affine=True
    )
    fast.load_flat(reference.flat_tensor().detach())

    generator = torch.Generator().manual_seed(39)
    rows = torch.randn((16, 4, EDGE_ROW_WIDTH), generator=generator) * 0.35
    rows[..., [0, 14, 21, 28]] = (rows[..., [0, 14, 21, 28]] > 0).float()
    observations = rows.flatten(1)

    reference_out = reference(observations)
    fast_out = fast(observations)
    assert torch.allclose(reference_out, fast_out, rtol=0.0, atol=1e-5)

    reference.zero_grad(set_to_none=True)
    fast.zero_grad(set_to_none=True)
    reference(observations).square().mean().backward()
    fast(observations).square().mean().backward()
    for reference_param, fast_param in zip(
        reference.parameters(), fast.parameters(), strict=True
    ):
        assert torch.allclose(
            reference_param.grad, fast_param.grad, rtol=0.0, atol=1e-5
        )


def test_pytorch_trainer_fast_edge_affine_option():
    torch = pytest.importorskip("torch")
    from leo_fast.trainer import PyTorchDDQNTrainer

    fast = PyTorchDDQNTrainer(
        _torch_edge_config(), device="cpu", fast_edge_affine=True
    )
    slow = PyTorchDDQNTrainer(
        _torch_edge_config(), device="cpu", fast_edge_affine=False
    )
    assert all(network.fast_affine is True for network in fast._online)
    assert all(network.fast_affine is True for network in fast._target)
    assert all(network.fast_affine is False for network in slow._online)
    assert all(network.fast_affine is False for network in slow._target)

    frozen = PyTorchDDQNTrainer(
        _torch_edge_config(mode="frozen"), device="cpu", fast_edge_affine=True
    )
    assert all(network.fast_affine is False for network in frozen._online)
    assert all(network.fast_affine is False for network in frozen._target)

    generator = torch.Generator().manual_seed(71)
    states = torch.randn((4, 4 * 36), generator=generator) * 0.2
    states.reshape(4, 4, 36)[..., [0, 14, 21, 28]] = 1.0
    next_states = torch.randn((4, 4 * 36), generator=generator) * 0.2
    next_states.reshape(4, 4, 36)[..., [0, 14, 21, 28]] = 1.0
    actions = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    next_legal = torch.ones((4, 5), dtype=torch.bool)
    next_legal[:, 0] = False
    batch = {
        "states": states,
        "next_states": next_states,
        "rewards": torch.tensor([0.1, 0.2, 0.3, 0.4]),
        "actions": actions,
        "dones": torch.zeros(4, dtype=torch.bool),
        "next_legal": next_legal,
    }
    fast_q = fast.q_values(states)
    slow_q = slow.q_values(states)
    assert torch.allclose(
        torch.as_tensor(fast_q), torch.as_tensor(slow_q), rtol=0.0, atol=1e-5
    )
    fast_metrics = fast.train_step_metrics(batch, materialize=False)
    slow_metrics = slow.train_step_metrics(batch, materialize=False)
    assert torch.isfinite(fast_metrics["loss"])
    assert abs(float(fast_metrics["loss"]) - float(slow_metrics["loss"])) < 1e-4
