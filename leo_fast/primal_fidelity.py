"""Numerical contracts shared by the two four-action PRIMAL learners.

Times are milliseconds, sizes Mbit and ECEF positions km. Only settled
actions become replay rows. The collector owns the physical episode clock.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor

UPSTREAM_COMMIT = "8085ddc23f122369853d1eb8b293f1b970f10511"
UPSTREAM = "primal_upstream_behavior"
CORRECTED = "primal_corrected_causal"
PRIMAL_TO_NATIVE_ACTION = (1, 3, 2, 4)
NATIVE_TO_PRIMAL_ACTION = (None, 0, 2, 1, 3)
DELAY_NORM_MS = 100.0


@dataclass(frozen=True)
class FidelityConfig:
    profile: str = UPSTREAM
    device: str = "cpu"
    batch_size: int = 2048
    train_start_size: int = 10_000
    actor_update_freq: int = 2
    cost_multiplier_update_freq: int = 2
    update_lambda_after_step: int = 300_000
    discount_reward: float = .99
    discount_cost: float = .97
    cost_limit_ms: float = 10.
    learning_rate: float = 1e-4
    max_grad_norm: float = .5
    target_update_tau: float = .05
    update_method: str = "soft"
    hard_update_interval: int = 1
    max_action_prob: float = .99
    softmax_temperature: float = 1.

    def __post_init__(self):
        if self.profile not in (UPSTREAM, CORRECTED) or self.device != "cpu":
            raise ValueError("unknown PRIMAL profile or non-CPU device")
        if self.update_method not in ("soft", "hard"):
            raise ValueError("invalid target update method")
        if min(self.batch_size, self.actor_update_freq, self.cost_multiplier_update_freq,
               self.hard_update_interval, self.learning_rate, self.max_grad_norm,
               self.softmax_temperature) <= 0 or min(self.train_start_size, self.update_lambda_after_step) < 0:
            raise ValueError("invalid optimizer or clock settings")
        if not (0 < self.max_action_prob < 1 and 0 <= self.target_update_tau <= 1
                and 0 <= self.discount_reward <= 1 and 0 <= self.discount_cost <= 1
                and self.cost_limit_ms >= 0):
            raise ValueError("invalid probability, discount or budget")

    @property
    def target_entropy(self):
        p = self.max_action_prob
        return -p * math.log(p) - (1 - p) * math.log((1 - p) / 3)


@dataclass(frozen=True)
class CVaRConfig(FidelityConfig):
    num_quantiles: int = 64
    risk_level: float = .25
    consider_risk_after_step: int = 300_000

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.risk_level <= 1 or self.num_quantiles < 1 or self.consider_risk_after_step < 0:
            raise ValueError("invalid CVaR settings")


@dataclass
class Counters:
    training_steps: int = 0
    reward_updates: int = 0
    cost_updates: int = 0
    actor_updates: int = 0
    alpha_updates: int = 0
    lambda_updates: int = 0
    reward_target_updates: int = 0
    cost_target_updates: int = 0
    first_risk_step: int | None = None

    def tick(self, size: int, config: FidelityConfig) -> bool:
        if size < config.batch_size:
            return False
        self.training_steps += 1
        return size >= config.train_start_size


def initial_distance(source_lon_lat, target_lon_lat):
    """Region longitude/latitude inputs and angular distance output in degrees."""
    lon, lat = map(math.radians, source_lon_lat)
    dest_lon, dest_lat = map(math.radians, target_lon_lat)
    a = (math.sin((dest_lat - lat) / 2)**2
         + math.cos(lat) * math.cos(dest_lat) * math.sin((dest_lon - lon) / 2)**2)
    return math.degrees(2 * math.asin(math.sqrt(a))) or 1e-6


def progress(initial, shortest, current):
    return current / initial, max(0., shortest - current) / initial, min(shortest, current)


def access_delay_ms(distance_km, size_mbit, rate_mbit_ms):
    return distance_km / 299.792 + (size_mbit / rate_mbit_ms if rate_mbit_ms > 0 else 0.)


@dataclass
class ActionQueue:
    """One pending action. Rejection and cancellation add no extra events."""
    action_ms: float = 0.
    packet_delta_ms: float = 0.

    def upstream_send(self, wait_ms):
        self.action_ms += wait_ms

    def upstream_transmit_end(self, wait_ms):
        self.action_ms += wait_ms
        self.packet_delta_ms += wait_ms

    def corrected_isl_wait(self, seconds):
        self.action_ms += seconds * 1000
        self.packet_delta_ms += seconds * 1000


def target_cost(ttl_max: int, discount_cost=.97, cost_limit_ms=10.):
    if ttl_max <= 0:
        raise ValueError("ttl_max must be positive")
    budget = cost_limit_ms / DELAY_NORM_MS
    if discount_cost >= 1:
        return budget
    return budget / ttl_max * (1 - discount_cost**ttl_max) / (1 - discount_cost)


def reward_cost(*, reached_goal, progress_gain, current_progress, action_delay_ms,
                queue_ms, size_mbit, ttl):
    if reached_goal == -1:
        reward = -current_progress - ttl * 5 / DELAY_NORM_MS
    elif reached_goal in (0, 1):
        reward = progress_gain + reached_goal * (1 + size_mbit)
        reward -= (action_delay_ms - queue_ms) / DELAY_NORM_MS
    else:
        raise ValueError("unrecognized settlement")
    return reward, queue_ms / DELAY_NORM_MS


@dataclass
class Batch:
    states: Tensor
    actions: Tensor
    action_masks: Tensor
    rewards: Tensor
    costs: Tensor
    dones: Tensor
    truncateds: Tensor
    next_states: Tensor
    next_action_masks: Tensor
    target_costs: Tensor

    @property
    def bootstrap(self):
        return ~(self.dones & ~self.truncateds)

    def validate(self, profile):
        n = len(self.states)
        for field in fields(self):
            value = getattr(self, field.name)
            width, dtype = 1, torch.float32
            if field.name.endswith("states"):
                width = 94
            elif field.name.endswith("masks"):
                width, dtype = 4, torch.bool
            elif field.name in ("dones", "truncateds"):
                dtype = torch.bool
            elif field.name == "actions":
                dtype = torch.long
            if value.shape != (n, width) or value.dtype != dtype or value.device.type != "cpu":
                raise ValueError(f"invalid PRIMAL replay field {field.name}")
        if not ((self.actions >= 0) & (self.actions < 4)).all():
            raise ValueError("PRIMAL action outside NESW")
        if profile == CORRECTED:
            if not self.action_masks.gather(1, self.actions).all():
                raise ValueError("illegal corrected action")
            if (self.bootstrap & ~self.next_action_masks.any(1, keepdim=True)).any():
                raise ValueError("empty bootstrapping mask")


class ReplayBuffer:
    """CPU ring of settled rows in NESW order. Sampling RNG belongs to learner."""

    def __init__(self, capacity=300_000):
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.ptr = self.size = 0
        self.data = Batch(
            torch.empty(capacity, 94), torch.empty(capacity, 1, dtype=torch.long),
            torch.empty(capacity, 4, dtype=torch.bool), torch.empty(capacity, 1),
            torch.empty(capacity, 1), torch.empty(capacity, 1, dtype=torch.bool),
            torch.empty(capacity, 1, dtype=torch.bool), torch.empty(capacity, 94),
            torch.empty(capacity, 4, dtype=torch.bool), torch.empty(capacity, 1),
        )

    def __len__(self):
        return self.size

    @torch.no_grad()
    def add(self, state, action, action_mask, reward, cost, done, truncated,
            next_state, next_action_mask, target_cost):
        if action not in range(4):
            raise ValueError("expected an NESW action")
        row = (state, action, action_mask, reward, cost, done, truncated,
               next_state, next_action_mask, target_cost)
        # Validate dimensions before overwriting any field of an existing row.
        columns = vars(self.data).values()
        values = [torch.as_tensor(v, dtype=c.dtype, device="cpu")
                  for c, v in zip(columns, row, strict=True)]
        for column, value in zip(columns, values, strict=True):
            if value.shape != column.shape[1:] and not (column.size(1) == 1 and value.ndim == 0):
                raise ValueError("incompatible replay dimensions")
        for column, value in zip(columns, values, strict=True):
            column[self.ptr] = value
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.RandomState):
        indices = rng.choice(self.size, batch_size, replace=False)
        return Batch(**{k: v[indices] for k, v in vars(self.data).items()})
