import math

import pytest
import torch
from torch import nn

from leo_fast.primal_fidelity import CORRECTED, CVaRConfig
from leo_fast.primal_fidelity_trainer import PrimalAvgFidelityTrainer, PrimalCVaRFidelityTrainer
from leo_fast.primal_networks import IQN, TwinCritic
from leo_fast.tests.test_primal_upstream_oracle import _batch


def test_avg_has_independent_scalar_twins_and_no_quantile_rng():
    with pytest.raises(TypeError):
        PrimalAvgFidelityTrainer(CVaRConfig())
    trainer = PrimalAvgFidelityTrainer()
    assert not hasattr(trainer.config, "risk_level")
    assert not any(isinstance(m, IQN) for m in vars(trainer).values())
    params = []
    for network in (trainer.cost_online, trainer.cost_target, trainer.reward_online, trainer.reward_target):
        assert isinstance(network, TwinCritic)
        q, a, b = network(torch.ones(3, 94))
        assert a.shape == b.shape == (3, 4)
        assert torch.equal(q, torch.minimum(a, b)) and not torch.equal(a, b)
        params.extend(p.data_ptr() for p in network.parameters())
    assert len(set(params)) == len(params)
    before = trainer.rng.get_state()
    trainer.counters.training_steps = 300000
    trainer.update(_batch(8))
    assert torch.equal(trainer.rng.get_state(), before)
    assert trainer.counters.first_risk_step is None


def test_scalar_targets_stale_actor_and_dual_gradients():
    t = PrimalAvgFidelityTrainer()
    t.counters.training_steps = 300000
    batch = _batch(8)
    batch.action_masks.fill_(True)
    batch.next_action_masks.fill_(True)
    with torch.no_grad():
        for key in t._networks:
            for p in getattr(t, key).parameters():
                p.zero_()
        for net, first in [(t.reward_online, 1), (t.reward_target, 2),
                           (t.cost_online, 3), (t.cost_target, 4)]:
            net.q1.net[-1].bias.fill_(first)
            net.q2.net[-1].bias.fill_(first + 1)
    assert t.alpha.item() == t.multiplier.item() == pytest.approx(math.log(2))
    m = t.update(batch)
    bootstrap = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1]).view(-1, 1)
    yr = batch.rewards + .99 * bootstrap * (2 + math.log(2)*math.log(4))
    yc = batch.costs + .97 * bootstrap * 4
    assert m["reward_loss"] == pytest.approx(((yr-1)**2).mean().item() + ((yr-2)**2).mean().item(), abs=1e-6, rel=0)
    assert m["cost_loss"] == pytest.approx(((yc-3)**2).mean().item() + ((yc-4)**2).mean().item(), abs=1e-6, rel=0)
    expected = math.log(2) * (3 - math.log(4)) - 1
    assert m["actor_loss"] == pytest.approx(expected, abs=1e-7, rel=0)
    assert t.raw_alpha.grad.item() == pytest.approx(.5*(math.log(4)-t.config.target_entropy))
    assert t.raw_lambda.grad.item() == pytest.approx(.5*(.05-3))
    assert t.raw_alpha.item() == pytest.approx(-1e-4)
    assert t.raw_lambda.item() == pytest.approx(1e-4)
    assert m["reward_grad_norm"] > .5
    assert nn.utils.get_total_norm([p.grad for p in t.reward_online.parameters()]) <= .500001


@pytest.mark.parametrize("cls", [PrimalAvgFidelityTrainer, PrimalCVaRFidelityTrainer])
def test_corrected_terminal_and_bootstrap_masks(cls):
    t = cls(cls.config_type(profile=CORRECTED))
    batch = _batch(8)
    batch.action_masks.zero_().scatter_(1, batch.actions, True)
    batch.next_action_masks.zero_()
    batch.dones.fill_(True)
    batch.truncateds.zero_()
    t.counters.training_steps = 2
    metrics = t.update(batch)
    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["single_action_fraction"] == 1 and metrics["alpha_delta"] > 0
    batch.truncateds[1] = True
    with pytest.raises(ValueError, match="bootstrapping"):
        t.update(batch)
    batch.next_action_masks[1, 0] = True
    assert all(math.isfinite(v) for v in t.update(batch).values())
    batch.action_masks[0] = False
    with pytest.raises(ValueError, match="illegal"):
        t.update(batch)
    batch.action_masks = torch.ones(8, 5, dtype=torch.bool)
    with pytest.raises(ValueError, match="action_masks"):
        t.update(batch)


def test_lambda_moves_down_below_budget():
    t = PrimalAvgFidelityTrainer()
    t.counters.training_steps = 300000
    batch = _batch(8)
    batch.target_costs.fill_(.25)
    t.metrics = {}
    t.update_actor_and_duals(batch, torch.zeros(8, 4), torch.zeros(8, 4))
    assert t.raw_lambda.grad.item() == .125
    assert t.raw_lambda.item() == pytest.approx(-1e-4)
    assert t.multiplier.item() < math.log(2)
