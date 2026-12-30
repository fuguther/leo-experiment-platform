import pytest
import torch

from leo_fast.primal_fidelity import Counters, FidelityConfig
from leo_fast.primal_fidelity_trainer import PrimalAvgFidelityTrainer, PrimalCVaRFidelityTrainer
from leo_fast.tests.test_primal_upstream_oracle import _batch


class TickReplay:
    size = 0
    samples = 0

    def __len__(self):
        return self.size

    def sample(self, size, rng):
        self.samples += 1
        return _batch(size)


def test_default_clock_boundary():
    config, counters = FidelityConfig(), Counters()
    for size, step, ready in [(2047, 0, False), (2048, 1, False), (9999, 2, False),
                              (10000, 3, True), (10000, 4, True)]:
        assert counters.tick(size, config) is ready
        assert counters.training_steps == step


@pytest.mark.parametrize("cls", [PrimalAvgFidelityTrainer, PrimalCVaRFidelityTrainer])
def test_no_sampling_below_gradient_gate_and_delayed_updates(cls):
    replay = TickReplay()
    trainer = cls(cls.config_type(batch_size=8))
    c = trainer.counters
    for size in (7, 8, 9999):
        replay.size = size
        assert trainer.on_train_tick(replay) is None
    assert replay.samples == 0 and c == Counters(training_steps=2)
    c.training_steps = 299997
    replay.size = 10000
    queries = []
    if cls is PrimalCVaRFidelityTrainer:
        trainer.cost_online.register_forward_pre_hook(
            lambda net, args: queries.append((args[1].clone(), next(net.parameters()).detach().clone())))
    for i, k in enumerate(range(299998, 300005), 1):
        queries.clear()
        gen = torch.Generator().set_state(trainer.rng.get_state())
        m = trainer.on_train_tick(replay)
        assert replay.samples == c.reward_updates == c.cost_updates == i
        assert c.reward_target_updates == c.cost_target_updates == i
        assert c.training_steps == k
        assert c.actor_updates == c.alpha_updates == (i + 1)//2
        assert c.lambda_updates == int(k >= 300000) + int(k >= 300004)
        assert ("actor_loss" in m) == ("alpha_loss" in m) == (k % 2 == 0)
        assert ("lambda_loss" in m) == (k in (300000, 300004))
        if cls is PrimalCVaRFidelityTrainer:
            assert len(queries) == 1 + (k % 2 == 0)
            torch.rand(8, 64, generator=gen)  # target
            assert torch.equal(queries[0][0], torch.rand(8, 64, generator=gen))
            if k % 2 == 0:
                u = torch.rand(8, 64, generator=gen)
                assert torch.equal(queries[1][0], u if k < 300000 else .75 + .25*u)
                assert not torch.equal(queries[0][1], queries[1][1])
                assert torch.equal(queries[1][1], next(trainer.cost_online.parameters()))
            assert c.first_risk_step == (None if k < 300000 else 300000)
        assert torch.equal(trainer.rng.get_state(), gen.get_state())


@pytest.mark.parametrize("method", ["hard", "soft"])
def test_target_update_order_and_offset(method):
    t = PrimalAvgFidelityTrainer(FidelityConfig(update_method=method, hard_update_interval=3))
    for name in ("reward", "cost"):
        online = getattr(t, name + "_online")
        target = getattr(t, name + "_target")
        assert not target.training
        for p, q in zip(online.parameters(), target.parameters(), strict=True):
            assert torch.equal(p, q) and p.data_ptr() != q.data_ptr()
        old = next(target.parameters()).detach().clone()
        with torch.no_grad():
            next(online.parameters()).add_(1.)
        t.counters.training_steps = 1
        t._update_target(name)
        expected = old if method == "hard" else old * .95 + next(online.parameters()) * .05
        assert torch.equal(next(target.parameters()), expected)
        t.counters.training_steps = 2
        t._update_target(name)
        if method == "hard":
            assert torch.equal(next(target.parameters()), next(online.parameters()))
        assert getattr(t.counters, name + "_target_updates") == (1 if method == "hard" else 2)
