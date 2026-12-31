import numpy as np
import pytest
import torch

from leo_fast.primal_fidelity import CORRECTED, ReplayBuffer
from leo_fast.primal_fidelity_trainer import PrimalAvgFidelityTrainer, PrimalCVaRFidelityTrainer


def _identical(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _identical(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            _identical(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


@pytest.mark.parametrize("cls", [PrimalAvgFidelityTrainer, PrimalCVaRFidelityTrainer])
def test_learner_resume_with_same_external_replay(cls, tmp_path):
    cfg = cls.config_type(batch_size=4, train_start_size=4)
    state = torch.get_rng_state()
    original = cls(cfg, seed=71)
    assert torch.equal(state, torch.get_rng_state())
    replay = ReplayBuffer(9)
    for i in range(11):
        replay.add(np.full(94, i), i % 4, [True]*4, i-5, .01*i, False, False,
                   np.full(94, i+1), [True]*4, .05)
    original.counters.training_steps = 299999
    original.on_train_tick(replay)
    original.act(np.ones(94), np.ones(4))
    saved = tmp_path / "learner.pt"
    original.save_checkpoint(saved)
    restored = cls(cfg, seed=8)
    restored.load_checkpoint(saved)
    assert restored.counters.lambda_updates == 1
    assert restored.counters == original.counters
    for key in original._optimizers:
        opt = getattr(restored, key)
        assert opt.state and opt is not getattr(original, key)
    for _ in range(4):
        assert original.act(np.ones(94), np.ones(4)) == restored.act(np.ones(94), np.ones(4))
        assert original.on_train_tick(replay) == restored.on_train_tick(replay)
    paths = [tmp_path / f"learner{i}.pt" for i in range(2)]
    for trainer, path in zip((original, restored), paths, strict=True):
        trainer.save_checkpoint(path)
    _identical(*(torch.load(p, weights_only=True, map_location="cpu") for p in paths))
    assert torch.equal(state, torch.get_rng_state())


def test_incompatible_checkpoint_fails_closed(tmp_path):
    t = PrimalAvgFidelityTrainer()
    path = tmp_path / "incompatible.pt"
    t.save_checkpoint(path)
    for other in (PrimalCVaRFidelityTrainer(), type(t)(t.config_type(profile=CORRECTED)),
                  type(t)(t.config_type(batch_size=5))):
        with pytest.raises(ValueError, match="incompatible checkpoint"):
            other.load_checkpoint(path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["format"] == "leo-fast-primal-fidelity-v1"
    for key in ("action_schema", "actor_abi", "format", "upstream_commit", "replay_schema"):
        torch.save({**state, key: "legacy"}, path)
        with pytest.raises(ValueError, match=key):
            t.load_checkpoint(path)
    del state["actor"]["feature_net.1.weight"]
    torch.save(state, path)
    actor = t.actor
    with pytest.raises(RuntimeError, match="Missing key"):
        t.load_checkpoint(path)
    assert t.actor is actor

    # Corrupted optimizer LR or missing Adam state after recorded updates must fail closed.
    t2 = PrimalCVaRFidelityTrainer(PrimalCVaRFidelityTrainer.config_type(batch_size=4, train_start_size=4), seed=5)
    replay = ReplayBuffer(8)
    for i in range(6):
        replay.add(np.full(94, i), i % 4, [True]*4, float(i), 0.01, False, False, np.full(94, i + 1), [True]*4, 0.05)
    t2.counters.training_steps = 299999
    t2.on_train_tick(replay)
    p2 = tmp_path / "opt_bad.pt"
    t2.save_checkpoint(p2)
    s2 = torch.load(p2, weights_only=True, map_location="cpu")
    s_lr = {**s2, "actor_optimizer": {**s2["actor_optimizer"], "param_groups": [{**s2["actor_optimizer"]["param_groups"][0], "lr": 0.0}]}}
    torch.save(s_lr, p2)
    with pytest.raises(ValueError, match="optimizer lr"):
        t2.load_checkpoint(p2)
    s_empty = {**s2, "cost_optimizer": {**s2["cost_optimizer"], "state": {}}}
    torch.save(s_empty, p2)
    with pytest.raises(ValueError, match="empty optimizer state"):
        t2.load_checkpoint(p2)
