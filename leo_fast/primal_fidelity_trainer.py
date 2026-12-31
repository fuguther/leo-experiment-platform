"""CPU-only constrained SAC for PRIMAL. No native or legacy trainer dependencies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .primal_fidelity import (
    CORRECTED, UPSTREAM_COMMIT, Batch, Counters, CVaRConfig, FidelityConfig,
)
from .primal_networks import IQN, DiscretePolicy, TwinCritic


def quantile_huber_loss(predictions, targets, taus, kappa=1.):
    """Pair every predicted fraction with every target within the same row."""
    delta = targets.unsqueeze(1) - predictions.unsqueeze(2)
    huber = torch.where(delta.abs() <= kappa, .5 * delta.square(),
                        kappa * (delta.abs() - .5 * kappa))
    return ((taus.unsqueeze(-1) - (delta < 0).float()).abs() * huber).mean()


def twin_loss(outputs, actions, targets):
    _, q1, q2 = outputs
    return (F.mse_loss(q1.gather(-1, actions), targets)
            + F.mse_loss(q2.gather(-1, actions), targets))


def actor_loss(pi, log_pi, reward, cost, alpha, multiplier):
    values = alpha.detach() * log_pi - reward.detach() + multiplier.detach() * cost.detach()
    return (pi * values).sum(-1).mean()


def _pair(factory):
    # Constructing both networks consumes RNG even though the target is copied.
    online, target = factory(), factory()
    target.load_state_dict(online.state_dict())
    return online, target.eval()


class PrimalFidelityTrainer(ABC):
    """One call per physical training tick. Replay and collection are external."""
    _networks = ("reward_online", "reward_target", "cost_online", "cost_target", "actor")
    _optimizers = ("reward_optimizer", "cost_optimizer", "actor_optimizer",
                   "alpha_optimizer", "lambda_optimizer")

    def __init__(self, config=None, *, seed=0):
        if config is None:
            config = self.config_type()
        if type(config) is not self.config_type:
            raise TypeError(f"{self.variant} requires {self.config_type.__name__}")
        self.config = config
        self.counters = Counters()
        self.replay_rng = np.random.RandomState(seed)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(seed)
            self.reward_online, self.reward_target = _pair(TwinCritic)
            self.cost_online, self.cost_target = _pair(self.cost_network)
            self.actor = DiscretePolicy(config.profile, config.softmax_temperature)
            self.rng = torch.Generator().set_state(torch.get_rng_state())
        self.action_rng = self.rng
        self.raw_alpha = nn.Parameter(torch.zeros((), device="cpu"))
        self.raw_lambda = nn.Parameter(torch.zeros((), device="cpu"))
        self.reward_optimizer = self._adam(self.reward_online.parameters())
        self.cost_optimizer = self._adam(self.cost_online.parameters())
        self.actor_optimizer = self._adam(self.actor.parameters())
        self.alpha_optimizer = torch.optim.Adam([self.raw_alpha], lr=config.learning_rate)
        self.lambda_optimizer = torch.optim.Adam([self.raw_lambda], lr=config.learning_rate)

    def _adam(self, parameters):
        # StepLR in the original sets initial_lr, but is never advanced.
        lr = self.config.learning_rate
        return torch.optim.Adam([dict(params=parameters, initial_lr=lr)], lr=lr)

    @property
    def alpha(self):
        return F.softplus(self.raw_alpha)

    @property
    def multiplier(self):
        return F.softplus(self.raw_lambda)

    @torch.no_grad()
    def act(self, observation, mask, eval_mode=False):
        """Evaluation retains the categorical draw."""
        state = torch.as_tensor(observation, dtype=torch.float32, device="cpu").reshape(1, 94)
        mask = torch.as_tensor(mask, dtype=torch.bool, device="cpu").reshape(1, 4)
        probs = self.actor.eval()(state, mask).softmax(-1)
        return torch.multinomial(probs, 1, generator=self.action_rng).item()

    def on_train_tick(self, replay):
        if self.counters.tick(len(replay), self.config):
            return self.update(replay.sample(self.config.batch_size, self.replay_rng))
        return None

    def update(self, batch: Batch):
        """Consume a validated tape at the current (already incremented) step."""
        batch.validate(self.config.profile)
        self.actor.train()
        self.reward_online.train()
        self.cost_online.train()
        self.metrics = {}
        reward_pre, next_pi = self.update_reward(batch)
        cost_pre = self.update_cost(batch, next_pi)
        if self.counters.training_steps % self.config.actor_update_freq == 0:
            self.update_actor_and_duals(batch, reward_pre, cost_pre)
        return self.metrics

    def _step(self, name, loss, network=None):
        optimizer = getattr(self, name + "_optimizer")
        optimizer.zero_grad()
        loss.backward()
        if network is not None:
            norm = nn.utils.clip_grad_norm_(network.parameters(), self.config.max_grad_norm)
            self.metrics[name + "_grad_norm"] = norm.item()
        optimizer.step()
        self.metrics[name + "_loss"] = loss.item()
        key = name + "_updates"
        setattr(self.counters, key, getattr(self.counters, key) + 1)

    @torch.no_grad()
    def _update_target(self, name):
        source = getattr(self, name + "_online")
        target = getattr(self, name + "_target")
        cfg = self.config
        if cfg.update_method == "soft":
            tau = cfg.target_update_tau
            for dst, src in zip(target.parameters(), source.parameters(), strict=True):
                dst.copy_(dst * (1 - tau) + src * tau)
        elif (self.counters.training_steps + 1) % cfg.hard_update_interval == 0:
            target.load_state_dict(source.state_dict())
        else:
            return
        key = name + "_target_updates"
        setattr(self.counters, key, getattr(self.counters, key) + 1)

    def update_reward(self, batch):
        with torch.no_grad():
            masks = batch.next_action_masks
            if self.config.profile == CORRECTED:
                # Empty terminal masks have no policy. Exclude them from softmax.
                valid = batch.bootstrap.squeeze(-1)
                pi = torch.zeros_like(masks, dtype=batch.states.dtype)
                logs = torch.zeros_like(pi)
                if valid.any():
                    pi[valid], logs[valid] = self.actor.distribution(batch.next_states[valid], masks[valid])
            else:
                pi, logs = self.actor.distribution(batch.next_states, masks)
            q, _, _ = self.reward_target(batch.next_states)
            value = (pi * (q - self.alpha * logs)).sum(-1, keepdim=True)
            target = batch.rewards + self.config.discount_reward * batch.bootstrap * value

        outputs = self.reward_online(batch.states)
        self._step("reward", twin_loss(outputs, batch.actions, target), self.reward_online)
        self._update_target("reward")
        return outputs[0].detach(), pi

    @abstractmethod
    def update_cost(self, batch, next_pi):
        """Return any pre-update vector required by the actor."""

    @abstractmethod
    def actor_cost(self, batch, cost_pre):
        """Return the variant-specific detached cost per action."""

    def update_actor_and_duals(self, batch, reward_pre, cost_pre):
        pi, logs = self.actor.distribution(batch.states, batch.action_masks)
        cost = self.actor_cost(batch, cost_pre)
        alpha, multiplier = self.alpha, self.multiplier
        loss = actor_loss(pi, logs, reward_pre, cost, alpha, multiplier)
        self._step("actor", loss, self.actor)

        entropy = (-pi * logs).sum(-1).detach()
        self._step("alpha", (alpha * (entropy - self.config.target_entropy)).mean())
        self.metrics["alpha_delta"] = (self.alpha.detach() - alpha.detach()).item()
        self.metrics["single_action_fraction"] = (batch.action_masks.sum(-1) == 1).float().mean().item()

        cfg = self.config
        k = self.counters.training_steps
        if k >= cfg.update_lambda_after_step and k % (cfg.actor_update_freq * cfg.cost_multiplier_update_freq) == 0:
            expected = (pi * cost).sum(-1, keepdim=True).detach()
            self._step("lambda", (multiplier * (batch.target_costs - expected)).mean())

    def _metadata(self):
        return dict(format="leo-fast-primal-fidelity-v1", variant=self.variant,
                    profile=self.config.profile, observation_schema="primal94",
                    action_schema="NESW", actor_abi="94-512ln-512ln-4",
                    replay_schema="primal94-nesw-target-cost-v1",
                    upstream_commit=UPSTREAM_COMMIT, resolved_fidelity_config=asdict(self.config))

    def save_checkpoint(self, path):
        """Learner only. Does not include the environment, replay or collector."""
        algorithm, keys, pos, has_gauss, cached = self.replay_rng.get_state()
        state = {name: getattr(self, name).state_dict() for name in self._networks + self._optimizers}
        torch.save(dict(**self._metadata(), **state, **asdict(self.counters),
                        raw_alpha=self.raw_alpha.detach(), raw_lambda=self.raw_lambda.detach(),
                        torch_rng_state=self.rng.get_state(), action_rng_state=self.action_rng.get_state(),
                        numpy_replay_rng_state=(algorithm, keys.tolist(), pos, has_gauss, cached)), path)

    def load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key, value in self._metadata().items():
            if state.get(key) != value:
                raise ValueError(f"incompatible checkpoint {key}")
        # Stage restoration so malformed tensors cannot partially replace a learner.
        restored = type(self)(self.config)
        for name in self._networks + self._optimizers:
            getattr(restored, name).load_state_dict(state[name])
        with torch.no_grad():
            restored.raw_alpha.copy_(state["raw_alpha"])
            restored.raw_lambda.copy_(state["raw_lambda"])
        restored.counters = Counters(**{k: state[k] for k in vars(self.counters)})
        lr = restored.config.learning_rate
        for name in self._optimizers:
            opt = getattr(restored, name)
            for pg in opt.param_groups:
                if abs(float(pg.get("lr", -1.0)) - lr) > 1e-12:
                    raise ValueError(f"incompatible checkpoint optimizer lr in {name}")
        for name, count in (
            ("reward_optimizer", restored.counters.reward_updates),
            ("cost_optimizer", restored.counters.cost_updates),
            ("actor_optimizer", restored.counters.actor_updates),
            ("alpha_optimizer", restored.counters.alpha_updates),
            ("lambda_optimizer", restored.counters.lambda_updates),
        ):
            if count > 0 and not getattr(restored, name).state:
                raise ValueError(f"incompatible checkpoint empty optimizer state in {name}")
        restored.rng.set_state(state["torch_rng_state"])
        restored.action_rng = restored.rng
        restored.replay_rng.set_state(state["numpy_replay_rng_state"])
        self.__dict__ = vars(restored)


class PrimalAvgFidelityTrainer(PrimalFidelityTrainer):
    variant = "avg"
    config_type = FidelityConfig
    cost_network = TwinCritic

    def update_cost(self, batch, next_pi):
        with torch.no_grad():
            next_q, _, _ = self.cost_target(batch.next_states)
            value = (next_pi * next_q).sum(-1, keepdim=True)
            target = batch.costs + self.config.discount_cost * batch.bootstrap * value
        outputs = self.cost_online(batch.states)
        self._step("cost", twin_loss(outputs, batch.actions, target), self.cost_online)
        self._update_target("cost")
        return outputs[0].detach()

    def actor_cost(self, batch, cost_pre):
        return cost_pre


class PrimalCVaRFidelityTrainer(PrimalFidelityTrainer):
    variant = "cvar"
    config_type = CVaRConfig
    cost_network = IQN

    def _taus(self, batch):
        return torch.rand(len(batch.states), self.config.num_quantiles, generator=self.rng, device="cpu")

    def update_cost(self, batch, next_pi):
        with torch.no_grad():
            quantiles = self.cost_target(batch.next_states, self._taus(batch))
            value = (next_pi.unsqueeze(1) * quantiles).sum(-1, keepdim=True)
            target = batch.costs.unsqueeze(1) + self.config.discount_cost * batch.bootstrap.unsqueeze(1) * value
        taus = self._taus(batch)
        predictions = self.cost_online(batch.states, taus)
        actions = batch.actions.unsqueeze(1).expand(-1, taus.shape[1], 1)
        loss = quantile_huber_loss(predictions.gather(-1, actions), target, taus.unsqueeze(-1))
        self._step("cost", loss, self.cost_online)
        self._update_target("cost")

    @torch.no_grad()
    def actor_cost(self, batch, cost_pre):
        taus = self._taus(batch)
        if self.counters.training_steps >= self.config.consider_risk_after_step:
            lower = 1 - self.config.risk_level
            taus = taus * (1 - lower) + lower
            if self.counters.first_risk_step is None:
                self.counters.first_risk_step = self.counters.training_steps
        return self.cost_online(batch.states, taus).mean(-2)
