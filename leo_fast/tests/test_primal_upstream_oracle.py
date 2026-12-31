"""Numerical tapes for 02_primal@8085ddc23f122369853d1eb8b293f1b970f10511."""
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from leo_fast import primal_fidelity_trainer as solver
from leo_fast import primal_reference as ref
from leo_fast.primal_fidelity import (
    ActionQueue, Batch, ReplayBuffer, UPSTREAM_COMMIT, access_delay_ms, initial_distance,
    progress, reward_cost, target_cost,
)


def _compare(actual, expected, label):
    assert set(actual) == set(expected), label
    errors = {}
    for key, value in actual.items():
        a, b = np.asarray(value), np.asarray(expected[key])
        assert a.shape == b.shape, (label, key)
        if b.dtype.kind != "f":
            np.testing.assert_array_equal(a, b, err_msg=f"{label} {key}")
            continue
        assert np.isfinite(a).all() and np.isfinite(b).all(), (label, key)
        error = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        assert error < 1e-6, (label, key, error)
        group = key if key.startswith(("layer.", "loss.", "target.", "norm.")) else key.split(".")[0]
        errors[group] = max(errors.get(group, 0.), error)
    print(label, "max_abs", max(errors.values()), errors)


def _batch(n):
    rng = np.random.RandomState(31)
    return Batch(torch.from_numpy(rng.randn(n, 94).astype("f")),
                 torch.arange(n).reshape(-1, 1) % 4,
                 torch.from_numpy(rng.rand(n, 4) > .3),
                 torch.from_numpy(rng.randn(n, 1).astype("f")),
                 torch.from_numpy(rng.rand(n, 1).astype("f")),
                 torch.arange(n).reshape(-1, 1) % 3 == 0,
                 torch.arange(n).reshape(-1, 1) % 2 == 0,
                 torch.from_numpy(rng.randn(n, 94).astype("f")),
                 torch.from_numpy(rng.rand(n, 4) > .5),
                 torch.linspace(.01, .09, n).reshape(-1, 1))


def _replay():
    ring = ReplayBuffer(3)
    rows = []
    for i, (g, goal, t, q) in enumerate(((0, 0, 10, 0), (.2, 0, 10, 0), (.1, 1, 20, 5),
                                         (0, -1, 10, 20), (.05, 0, 15, 20))):
        reward, cost = reward_cost(progress_gain=g, reached_goal=goal, action_delay_ms=t,
                                   queue_ms=q, size_mbit=.064, current_progress=.5,
                                   ttl=10 if goal == -1 else 64)
        rows.append([reward, cost, target_cost(64)])
        ring.add(np.full(94, i), i % 4, [1, 1, 0, 0], reward, cost, bool(goal), False,
                 np.zeros(94), [0]*4, target_cost(64))
    sample = ring.sample(3, np.random.RandomState(9))
    return dict(rows=rows, pointer=ring.ptr, ring=ring.data.states[:, 0], sample=sample.states[:, 0])


def test_replay_goldens_8085ddc():
    data = _replay()
    assert data["pointer"] == 2
    assert data["ring"].tolist() == [3, 4, 2]
    assert data["sample"].tolist() == [4, 3, 2]
    np.testing.assert_allclose(data["rows"], [[r, c, .04466869854766394] for r, c in
                               [(-.1, 0), (.1, 0), (1.014, .05), (-1, .2), (.1, .2)]],
                               atol=1e-12, rtol=0)


def _observation(history):
    period = int(2 * math.pi * math.sqrt(6971000**3 / 3.9857606e14) * 1000)
    ratio = 6371 / 6971
    values = [30 / period, 1, 0, 0, ratio, 0, 0, 1-ratio, 0, 0, 1-ratio, .5, .004, 15.936,
              .25, 1, .064, 10, 54, 10/64, access_delay_ms(600, .064, 1)/100, 0, *history]
    for j in range(1, 5):
        y, z = 100*j/6971, 20*j/6971
        values.extend([1, y, z, 1-ratio, y, z, math.hypot(1-ratio, y, z), (45-5*j)/90,
                       (9+j)/100, .0128, (1+j)/100, 0, 16+j, .01 if j == 3 else 16,
                       j != 3, j in history[1::2], j == 1])
    return values


def _events():
    initial = initial_distance((90, 0), (0, 0))
    history = [2, 4, 3, 2]
    result = dict(obs=_observation(history), missing=_observation([-1]*4), history=history,
                  mask=[1, 1, 1, 0], reverse=[1]*4, zero=initial_distance((0, 0), (0, 0)),
                  horizon=[0, 0, 1], torch_version=str(torch.__version__))
    for case in ("deliver", "reject", "cancel", "lost", "full"):
        q = ActionQueue()
        if case != "reject":
            q.upstream_send(10)
        if case in ("deliver", "lost", "full"):
            q.upstream_transmit_end(10)
        received = case in ("deliver", "full")
        p, g, _ = progress(initial, initial, 40 if received else 45)
        elapsed = 13.28 if received else 11.28 if case == "lost" else 0.
        if case == "deliver":
            elapsed += access_delay_ms(math.hypot(600, 100, 20), .064, 1)
        result[case] = [q.action_ms, q.packet_delta_ms, 10 - received,
                        1 if case == "deliver" else -1, elapsed, g, p, initial]
    return result


def _compare_agent(directory, cls, batches):
    trainer = cls(seed=123)
    name = trainer.variant
    nets = dict(actor=trainer.actor, reward=trainer.reward_online, reward_target=trainer.reward_target,
                cost=trainer.cost_online, cost_target=trainer.cost_target)
    opts = {key: getattr(trainer, key + "_optimizer") for key in ("actor", "reward", "cost", "alpha", "lambda")}
    init = ref.snapshot(nets, opts)
    actions = [trainer.act(np.zeros(94), np.ones(4), eval_mode=True) for _ in range(16)]
    init.update(_replay(), actions=actions, rng=trainer.rng.get_state().numpy(),
                entropy=trainer.config.target_entropy)
    with np.load(directory / f"{name}.npz", allow_pickle=False) as expected:
        _compare(init, expected, name + ".initial")
        for key, module in nets.items():
            module.load_state_dict({k: torch.from_numpy(expected[f"{key}.{k}"]) for k in module.state_dict()})
    for k in range(299998, 300003):
        n = 2048 if name == "cvar" and k == 300000 else 8
        trainer.counters.training_steps = k
        result = ref.capture_step(nets, opts, lambda: trainer.update(batches[n]), solver, layers=k == 299998)
        result.update(rng=trainer.rng.get_state().numpy(), step=trainer.counters.training_steps)
        with np.load(directory / f"{name}{k}.npz", allow_pickle=False) as expected:
            _compare(result, expected, f"{name}.{k}.B{n}")


@pytest.mark.skipif(not ref.ROOT.exists() and os.environ.get("REQUIRE_UPSTREAM_PARITY") != "1",
                    reason="external 02_primal checkout absent")
def test_live_upstream_differential():
    assert ref.ROOT.is_dir() and ref.PIN == UPSTREAM_COMMIT
    old_threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            batches = {n: _batch(n) for n in (8, 2048)}
            for n, batch in batches.items():
                np.savez(directory / f"batch{n}.npz", **vars(batch))
            ref.run_reference(directory)
            with np.load(directory / "events.npz", allow_pickle=False) as expected:
                _compare(_events(), expected, "events")
            for cls in (solver.PrimalAvgFidelityTrainer, solver.PrimalCVaRFidelityTrainer):
                _compare_agent(directory, cls, batches)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(old_threads)


def test_diagnostic_callbacks_keep_per_packet_ttl_max():
    from types import SimpleNamespace
    from leo_fast.primal_fidelity import CORRECTED, FidelityConfig

    learner = solver.PrimalAvgFidelityTrainer()
    replay = ReplayBuffer(3)
    callbacks = ref.UpstreamCallbacks(learner, replay)
    action = SimpleNamespace(state=np.zeros(94), action=1, action_mask=np.ones(4),
                             done=True, truncated=False, next_state=np.zeros(94),
                             next_action_mask=np.zeros(4), delay_norm=100., progress_gain=0.,
                             current_progress=.5, queue_delay=20., reached_goal=-1, action_delay=10.)
    for ttl, maximum in [(10, 64), (1, 64), (1, 1)]:
        callbacks.on_action_over(SimpleNamespace(last_action=action, ttl=ttl, ttl_max=maximum, size=.064))
    np.testing.assert_allclose(replay.data.target_costs[:, 0], [.04466869855, .04466869855, .1],
                               atol=1e-8, rtol=0)
    np.testing.assert_allclose(replay.data.rewards[:, 0], [-1., -.55, -.55], atol=1e-7, rtol=0)
    assert callbacks.on_train_signal() is None and learner.counters.training_steps == 0
    with pytest.raises(ValueError):
        ref.UpstreamCallbacks(solver.PrimalAvgFidelityTrainer(FidelityConfig(profile=CORRECTED)), replay)
