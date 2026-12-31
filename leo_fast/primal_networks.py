"""Four-action PRIMAL modules with the state_dict layout of 02_primal@8085ddc."""
from __future__ import annotations

import math

import torch
from torch import nn

from .primal_fidelity import CORRECTED, UPSTREAM


def _hidden_layers():
    return [nn.Linear(94, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU()]


def _initialize(module):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)


class DiscretePolicy(nn.Module):
    def __init__(self, profile=UPSTREAM, temperature=1.):
        super().__init__()
        if profile not in (CORRECTED, UPSTREAM):
            raise ValueError("invalid profile")
        self.profile = profile
        self.temperature = temperature
        self.feature_net = nn.Sequential(*_hidden_layers())
        self.output_head = nn.Linear(512, 4)
        self.apply(_initialize)

    def forward(self, state, action_mask=None):
        logits = self.output_head(self.feature_net(state)) / self.temperature
        if action_mask is None:
            return logits
        if self.profile == CORRECTED and not action_mask.any(-1).all():
            raise ValueError("empty corrected policy mask")
        return logits.masked_fill(~action_mask, -torch.inf if self.profile == CORRECTED else -1e-8)

    def distribution(self, states, masks):
        logits = self(states, masks)
        logs = logits.log_softmax(-1)
        if self.profile == CORRECTED:
            logs = logs.masked_fill(~masks, 0.)
        return logits.softmax(-1), logs


class _MLP(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.net = nn.Sequential(*_hidden_layers(), nn.Linear(512, outputs))
        self.apply(_initialize)

    def forward(self, states):
        return self.net(states)


class TwinCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = _MLP(4)
        self.q2 = _MLP(4)

    def forward(self, states):
        a, b = self.q1(states), self.q2(states)
        return torch.min(a, b), a, b


class IQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_net = _MLP(256)
        # Only the state MLP gets the upstream orthogonal initializer.
        self.quantile_net = nn.Sequential(nn.Linear(64, 256), nn.ReLU())
        self.value_net = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))
        self.register_buffer("cos_embedding", torch.arange(1, 65).float() * math.pi)

    def forward(self, states, taus):
        features = self.state_net(states).relu()
        cosines = torch.cos(taus.unsqueeze(-1) * self.cos_embedding)
        return self.value_net(features.unsqueeze(1) * self.quantile_net(cosines))
