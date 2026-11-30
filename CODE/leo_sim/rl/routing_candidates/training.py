"""Shared training utilities.  No formal training is run by this module."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque

import torch
from torch import nn
from torch.nn import functional as F

from .algorithms.aether_rl import (
    AETHEROutput, gate_distillation_loss, heteroscedastic_externality_loss,
)
from .algorithms.ipa_pmc_mirror import IPAPMCMirrorActor, IPAOutput
from .algorithms.pa_msc_dmd import PAMSCDMDOutput


@dataclass(frozen=True)
class PPOConfig:
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float | None = 0.5
    epochs: int = 4


@dataclass(frozen=True)
class PPOBatch:
    logits: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor
    legal_mask: torch.Tensor


def masked_log_softmax(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    if logits.shape != legal_mask.shape:
        raise ValueError("logits/legal_mask shape mismatch")
    if not legal_mask.bool().any(dim=-1).all():
        raise ValueError("each row needs a legal action")
    return torch.log_softmax(logits.masked_fill(~legal_mask.bool(), -torch.inf), dim=-1)


def ppo_loss(output: PAMSCDMDOutput | IPAPMCMirrorActor | Any, batch: PPOBatch,
             cfg: PPOConfig = PPOConfig()) -> torch.Tensor:
    """PPO loss over already reconstructed policy logits."""
    log_probs = masked_log_softmax(batch.logits, batch.legal_mask)
    selected = log_probs.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(selected - batch.old_logprobs.detach())
    advantage = batch.advantages.detach()
    policy = -torch.minimum(
        ratio * advantage,
        ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * advantage).mean()
    entropy = -(log_probs.exp() * log_probs).masked_fill(
        ~batch.legal_mask.bool(), 0.0).sum(dim=-1).mean()
    value_loss = F.mse_loss(batch.values, batch.returns)
    del output
    return policy - cfg.entropy * entropy + cfg.value_coef * value_loss


class PPOTrainer:
    def __init__(self, actor: nn.Module, critic: nn.Module,
                 *, actor_lr: float = 3e-4, critic_lr: float = 3e-4,
                 cfg: PPOConfig = PPOConfig()):
        self.actor = actor
        self.critic = critic
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        self.cfg = cfg

    def update(
        self,
        batch: PPOBatch,
        *,
        logits_fn: Callable[[], torch.Tensor] | None = None,
        critic_features: torch.Tensor | None = None,
    ) -> dict:
        self.actor.train()
        self.critic.train()
        for _ in range(self.cfg.epochs):
            values = self.critic(batch.values if critic_features is None else critic_features)
            logits = batch.logits if logits_fn is None else logits_fn()
            batch = PPOBatch(
                logits=logits, actions=batch.actions,
                old_logprobs=batch.old_logprobs, advantages=batch.advantages,
                returns=batch.returns, values=values,
                legal_mask=batch.legal_mask)
            loss = ppo_loss(None, batch, self.cfg)
            self.actor_opt.zero_grad()
            self.critic_opt.zero_grad()
            loss.backward()
            if self.cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.cfg.max_grad_norm)
            self.actor_opt.step()
            self.critic_opt.step()
        return {"loss": float(loss.detach())}


class ReplayBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._items: Deque[Any] = deque(maxlen=capacity)

    def add(self, item: Any) -> None:
        self._items.append(item)

    def sample(self, batch_size: int, generator: torch.Generator | None = None):
        if batch_size <= 0 or batch_size > len(self._items):
            raise ValueError("invalid sample size")
        indexes = torch.randperm(len(self._items), generator=generator)[:batch_size].tolist()
        return [self._items[i] for i in indexes]

    def __len__(self) -> int:
        return len(self._items)


@dataclass(frozen=True)
class AETHERTrainingBatch:
    output: AETHEROutput
    actions: torch.Tensor
    returns: torch.Tensor
    next_q: torch.Tensor
    done: torch.Tensor
    externality_target: torch.Tensor
    externality_valid: torch.Tensor
    token_costs: torch.Tensor


class AETHERLosses:
    @staticmethod
    def q_learning(output: AETHEROutput, actions: torch.Tensor,
                   returns: torch.Tensor, next_q: torch.Tensor,
                   done: torch.Tensor, gamma: float = 0.99) -> torch.Tensor:
        q_values = output.q_gated if output.q_gated is not None else output.q
        q = q_values.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        target = returns + gamma * (1.0 - done.float()) * next_q
        return F.smooth_l1_loss(q, target.detach())

    @staticmethod
    def externality(output: AETHEROutput, action: torch.Tensor,
                    target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        externality = (
            output.externality_gated
            if output.externality_gated is not None else output.externality)
        logvar = (
            output.logvar_gated
            if output.logvar_gated is not None else output.logvar)
        e = externality.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        lv = logvar.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return heteroscedastic_externality_loss(e, lv, target, valid)

    @staticmethod
    def gate(output: AETHEROutput, token_costs: torch.Tensor | None = None) -> torch.Tensor:
        return gate_distillation_loss(output, token_costs=token_costs)


class AETHERTrainer:
    def __init__(self, actor: nn.Module, central_critic: nn.Module,
                 *, actor_lr: float = 3e-4, central_lr: float = 3e-4):
        self.actor = actor
        self.central_critic = central_critic
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.central_opt = torch.optim.Adam(central_critic.parameters(), lr=central_lr)

    def update_policy(self, batch: AETHERTrainingBatch,
                      *, gamma: float = 0.99) -> dict:
        self.actor.train()
        loss = AETHERLosses.q_learning(
            batch.output, batch.actions, batch.returns, batch.next_q,
            batch.done, gamma)
        loss = loss + AETHERLosses.externality(
            batch.output, batch.actions, batch.externality_target,
            batch.externality_valid)
        loss = loss + AETHERLosses.gate(batch.output, batch.token_costs)
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()
        return {"actor_loss": float(loss.detach())}

    def update_central(self, state: torch.Tensor, action_onehot: torch.Tensor,
                       target_return: torch.Tensor) -> dict:
        self.central_critic.train()
        pred = self.central_critic(state, action_onehot)
        loss = F.mse_loss(pred, target_return.detach())
        self.central_opt.zero_grad()
        loss.backward()
        self.central_opt.step()
        return {"central_loss": float(loss.detach())}


def ipa_shadow_loss(
    output: IPAOutput,
    q_target: torch.Tensor,
    n_bp_target: torch.Tensor,
    n_tail_target: torch.Tensor,
    overflow_target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Train C2 SFM-IPA heads from certified local trace labels only."""
    if q_target.shape != n_bp_target.shape or n_bp_target.shape != n_tail_target.shape:
        raise ValueError("IPA target shapes disagree")
    valid = valid.bool()
    pred_q = output.ipa_preds["q_hat"]
    pred_bp = output.ipa_preds["n_bp"]
    pred_tail = output.ipa_preds["n_tail"]
    pred_ovf_logit = output.ipa_preds["p_ovf_logit"]
    if not valid.any():
        return pred_q.sum() * 0.0
    q_valid = valid & torch.isfinite(q_target)
    bp_valid = valid & torch.isfinite(n_bp_target)
    tail_valid = valid & torch.isfinite(n_tail_target)
    ovf_valid = valid & torch.isfinite(overflow_target)
    if ((tail_valid) & (n_tail_target > n_bp_target + 1e-6)).any():
        raise ValueError("IPA target violates 0 <= n_tail <= n_bp")
    loss = pred_q.sum() * 0.0
    if q_valid.any():
        loss = loss + F.smooth_l1_loss(pred_q[q_valid], q_target[q_valid])
    if bp_valid.any():
        loss = loss + F.smooth_l1_loss(pred_bp[bp_valid], n_bp_target[bp_valid])
    if tail_valid.any():
        loss = loss + F.smooth_l1_loss(
            pred_tail[tail_valid], n_tail_target[tail_valid])
    if ovf_valid.any():
        loss = loss + F.binary_cross_entropy_with_logits(
            pred_ovf_logit[ovf_valid], overflow_target[ovf_valid])
    return loss


def pamsc_aux_loss(
    output: PAMSCDMDOutput,
    workload_target: torch.Tensor,
    externality_target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Predictor-side losses for C1; retain source detach routing."""
    valid = valid.bool()
    w = output.aux.get("w_casc")
    e = output.aux.get("ext_pred")
    if w is None or e is None or not valid.any():
        return output.logits.sum() * 0.0
    return F.smooth_l1_loss(w[valid], workload_target[valid]) + F.smooth_l1_loss(
        e[valid], externality_target[valid])


def ipa_reconstruct_executable_logits(
    actor: IPAPMCMirrorActor,
    inputs: dict[str, torch.Tensor],
    y_prev: torch.Tensor,
    same_candidate: torch.Tensor,
    eta_mirror: torch.Tensor,
    **actor_kwargs,
) -> tuple[torch.Tensor, IPAOutput]:
    """Recompute the exact first-round C2 behaviour logits for PPO."""
    out = actor(**inputs, **actor_kwargs)
    eta = eta_mirror
    while eta.ndim < out.base_logits.ndim:
        eta = eta.unsqueeze(-1)
    y_base = torch.where(
        same_candidate.bool(), (1.0 - eta) * y_prev + eta * out.base_logits,
        out.base_logits)
    exec_logits = (y_base + (out.inst_logits - out.base_logits)).masked_fill(
        ~inputs["cand_mask"].bool(), -torch.inf)
    return exec_logits, out
