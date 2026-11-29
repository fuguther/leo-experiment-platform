"""C3: PA-MSC-Pair (discrete finite perturbation route) and upgrade switches.

The online actor and local replay are deliberately separate from C1 and C2.
The reference core is in ``pair_replay.py``; this module adds the supervised
probe predictor, explicit social-cost actor, recursive-ETA helper, tail finite
difference, and optional local ledger/slow-fast controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import DecisionObservation, RoutingDecision
from ..features import FeatureConfig, PairInputs, build_pair_inputs
from ..pair_replay import background_tail_finite_difference


@dataclass(frozen=True)
class PairActorConfig:
    lambda_probe: float = 2.0
    lambda_ext: float = 1.0
    lambda_bg_drop: float = 2.0
    lambda_ctrl_drop: float = 2.0
    w_ctrl: float = 1.0
    lambda_air: float = 0.2
    temperature: float = 1.0
    residual_bound: float = 0.5
    exploration_floor: float = 0.0
    upgrade_recursive_eta: bool = False
    upgrade_background_tail: bool = False
    optional_ledger: bool = False
    slow_fast_control: bool = False
    tau_tail_s: float = 0.4
    source_variant: str = "PA-MSC-PAIR-SOURCE-v1"

    def validate(self) -> None:
        values = (self.lambda_probe, self.lambda_ext, self.lambda_bg_drop,
                  self.lambda_ctrl_drop, self.w_ctrl, self.lambda_air,
                  self.temperature, self.residual_bound, self.exploration_floor,
                  self.tau_tail_s)
        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError("invalid PA-MSC-Pair coefficients")
        if self.temperature <= 0 or self.tau_tail_s <= 0:
            raise ValueError("temperature and tau_tail_s must be > 0")
        if self.exploration_floor > 1:
            raise ValueError("exploration_floor must be in [0,1]")


@dataclass(frozen=True)
class PairActorOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    cost: torch.Tensor
    residual: torch.Tensor
    own: torch.Tensor
    externality: torch.Tensor
    airtime: torch.Tensor
    scenario_count: torch.Tensor


class ProbePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(24, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        self.head = nn.Linear(48, 6)
        self.workload = nn.Linear(48, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        z = self.head(h)
        horizon = x[..., 15].clamp_min(0)
        lower = torch.minimum(x[..., 12].clamp_min(0), horizon)
        self_time = lower + (horizon - lower) * torch.sigmoid(z[..., 0])
        failure_logit = z[..., 1]
        preds = torch.cat((
            self_time.unsqueeze(-1), torch.sigmoid(failure_logit).unsqueeze(-1),
            z[..., 2:]), dim=-1)
        workload = x[..., 0].clamp_min(0) + F.softplus(self.workload(h).squeeze(-1))
        return {"hidden": h, "pred": preds, "failure_logit": failure_logit,
                "workload": workload}


def probe_supervised_loss(
    out: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    label_valid: torch.Tensor,
    workload_y: torch.Tensor | None = None,
    workload_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Supervise six local pair labels plus the physical workload head."""
    if y.shape[-1] != 6:
        raise ValueError("y must end in six pair targets")
    valid = label_valid.bool()
    pred = out["pred"]
    if valid.any():
        selected = pred[valid]
        target = y[valid]
        loss = F.smooth_l1_loss(selected[:, 0], target[:, 0])
        loss = loss + F.binary_cross_entropy_with_logits(
            out["failure_logit"][valid], target[:, 1])
        loss = loss + F.smooth_l1_loss(selected[:, 2:], target[:, 2:])
    else:
        loss = pred.sum() * 0.0
    if workload_y is not None and workload_valid is not None:
        wm = workload_valid.bool()
        if wm.any():
            loss = loss + F.smooth_l1_loss(out["workload"][wm], workload_y[wm])
    return loss


class PAMSCPairActor(nn.Module):
    def __init__(
        self,
        config: PairActorConfig = PairActorConfig(),
        predictor: ProbePredictor | None = None,
    ):
        super().__init__()
        config.validate()
        self.config = config
        self.predictor = predictor or ProbePredictor()
        self.residual = nn.Sequential(
            nn.Linear(60, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(),
            nn.Linear(24, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        resource_mask: torch.Tensor,
        scenario_mask: torch.Tensor,
        cand_mask: torch.Tensor,
        suffix: torch.Tensor,
        fallback_cost: torch.Tensor,
    ) -> PairActorOutput:
        if x.ndim != 5 or x.shape[-1] != 24:
            raise ValueError("x must be [B,K,R,M,24]")
        b, k, r, m, _ = x.shape
        if ctx.shape != (b, k, 6):
            raise ValueError("ctx must be [B,K,6]")
        if resource_mask.shape != (b, k, r, m):
            raise ValueError("resource_mask shape mismatch")
        if scenario_mask.shape != (b, k, r):
            raise ValueError("scenario_mask shape mismatch")
        if cand_mask.shape != (b, k) or suffix.shape != (b, k, r) \
                or fallback_cost.shape != (b, k):
            raise ValueError("mask/suffix/fallback shape mismatch")
        cm = cand_mask.bool()
        if not cm.any(dim=-1).all():
            raise ValueError("each decision needs a legal candidate")
        if not all(torch.isfinite(v).all() for v in (x, ctx, suffix, fallback_cost)):
            raise ValueError("inputs must be finite")
        sm = scenario_mask.bool() & resource_mask[..., 0].bool() & cm.unsqueeze(-1)
        rm = resource_mask.bool() & sm.unsqueeze(-1)
        with torch.no_grad():
            pred_out = self.predictor(x)
        pred = pred_out["pred"]
        data_ext = pred[..., 2] + self.config.lambda_bg_drop * pred[..., 4]
        control_ext = pred[..., 3] + self.config.lambda_ctrl_drop * pred[..., 5]
        ext = self.config.lambda_ext * (data_ext + self.config.w_ctrl * control_ext)
        own = pred[..., 0] + x[..., 16] + self.config.lambda_probe * pred[..., 1]
        air = self.config.lambda_air * x[..., 12]
        scenario_cost = torch.where(rm, own + ext + air, 0.0).sum(dim=-1) + suffix
        count = sm.sum(dim=-1)
        cost = torch.where(sm, scenario_cost, 0.0).sum(dim=-1) / count.clamp_min(1)
        cost = torch.where(count > 0, cost, fallback_cost)
        if self.config.upgrade_background_tail:
            # Current-packet tail loss is direct.  Background tail loss is a
            # finite difference from certified training traces, never an
            # invented online background completion.  Add the direct packet
            # term once per candidate, not once per resource slot.
            slot_count = rm.float().sum(dim=(2, 3)).clamp_min(1.0)
            mean_self_s = (
                (pred[..., 0] * 0.1 * rm.float()).sum(dim=(2, 3))
                / slot_count)
            packet_age_s = ctx[..., 1] * 0.1
            cost = cost + torch.clamp(
                packet_age_s + mean_self_s - self.config.tau_tail_s, min=0.0)
        z = torch.cat((pred_out["hidden"], pred), dim=-1)
        pooled = torch.where(rm.unsqueeze(-1), z, 0.0).sum(dim=(2, 3))
        pooled = pooled / rm.sum(dim=(2, 3)).clamp_min(1).unsqueeze(-1)
        residual = self.config.residual_bound * torch.tanh(
            self.residual(torch.cat((pooled, ctx), dim=-1)).squeeze(-1))
        residual = torch.where(count > 0, residual, torch.zeros_like(residual))
        logits = (-(cost + residual) / self.config.temperature).masked_fill(~cm, -1e9)
        probs = _masked_softmax(logits, cm, self.config.exploration_floor)
        return PairActorOutput(logits, probs, cost, residual, own, ext, air, count)


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, eps: float) -> torch.Tensor:
    probs = torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
    if eps > 0:
        uniform = mask.float() / mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs = (1.0 - eps) * probs + eps * uniform
    return probs.masked_fill(~mask, 0.0)


def recursive_eta(
    waits_s: Sequence[float],
    service_s: Sequence[float],
    propagation_s: Sequence[float],
) -> tuple[float, ...]:
    """Return cumulative arrival offsets for a legal, ordered corridor."""
    if not (len(waits_s) == len(service_s) == len(propagation_s)):
        raise ValueError("corridor sequences must have equal length")
    eta = 0.0
    out = []
    for wait, service, prop in zip(waits_s, service_s, propagation_s):
        if any(not isfinite(v) or v < 0 for v in (wait, service, prop)):
            raise ValueError("corridor terms must be finite and non-negative")
        eta += wait + service + prop
        out.append(eta)
    return tuple(out)


class PairCommitmentLedger:
    """Local-only action history.  It is never treated as a downstream commitment."""

    def __init__(self, window_s: float = 0.05):
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        self.window_s = window_s
        self._events: dict[str, list[tuple[float, float]]] = {}

    def record(self, resource_id: str, bits: float, now_s: float) -> None:
        if bits < 0:
            raise ValueError("bits must be >= 0")
        self._events.setdefault(resource_id, []).append((now_s, float(bits)))

    def recent_bits(self, resource_id: str, now_s: float) -> float:
        events = self._events.get(resource_id, [])
        kept = [(t, b) for t, b in events if now_s - t <= self.window_s]
        self._events[resource_id] = kept
        return sum(b for _t, b in kept)

class PAMSCPairPolicy:
    name = "PA-MSC-Pair"

    def __init__(
        self,
        actor: PAMSCPairActor | None = None,
        *,
        feature_config: FeatureConfig = FeatureConfig(tau_tail_s=0.4),
        deterministic: bool = False,
        seed: int = 0,
        reference_contract_certified: bool = True,
    ):
        self.actor = actor or PAMSCPairActor()
        self.actor.eval()
        self.feature_config = feature_config
        self.deterministic = deterministic
        self.generator = torch.Generator().manual_seed(seed)
        self.reference_contract_certified = reference_contract_certified
        self._slow_probs: dict[tuple[int, int], torch.Tensor] = {}
        self.decision_traces: dict[int, Mapping[str, object]] = {}
        self.ledger = PairCommitmentLedger()

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        inputs = build_pair_inputs(
            obs, self.feature_config,
            tau_tail_s=self.actor.config.tau_tail_s,
            certified_contract=self.reference_contract_certified,
            recursive_eta=self.actor.config.upgrade_recursive_eta)
        with torch.no_grad():
            out = self.actor(
                inputs.x.unsqueeze(0), inputs.ctx.unsqueeze(0),
                inputs.resource_mask.unsqueeze(0),
                inputs.scenario_mask.unsqueeze(0),
                inputs.cand_mask.unsqueeze(0), inputs.suffix.unsqueeze(0),
                inputs.fallback_cost.unsqueeze(0))
        probs = out.probs[0]
        cm = inputs.cand_mask
        ledger_penalty = 0.0
        if self.actor.config.optional_ledger:
            adjustment = torch.zeros_like(probs)
            for i, cand in enumerate(obs.candidates):
                cap = max(1, cand.corridor[0].link.queue_capacity_bits)
                adjustment[i] = self.ledger.recent_bits(cand.resource_id, obs.now_s) / cap
            ledger_penalty = float(adjustment.max())
            probs = torch.softmax(
                torch.log(probs.clamp_min(1e-12)) - 0.1 * adjustment, dim=-1)
            probs = probs.masked_fill(~cm, 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
        if self.actor.config.slow_fast_control:
            key = (obs.satellite, obs.destination)
            previous = self._slow_probs.get(key)
            if previous is not None and previous.shape == probs.shape:
                probs = 0.5 * previous + 0.5 * probs
                probs = probs.masked_fill(~cm, 0.0)
                probs = probs / probs.sum().clamp_min(1e-12)
            self._slow_probs[key] = probs.detach().clone()
        legal = torch.nonzero(cm, as_tuple=False).flatten()
        if self.deterministic:
            idx = int(legal[int(torch.argmax(probs[legal]).item())].item())
        else:
            idx = int(torch.multinomial(probs, 1, generator=self.generator).item())
        n_candidates = len(obs.candidates)
        prob_tuple = tuple(float(v) for v in probs[:n_candidates].tolist())
        total = sum(prob_tuple)
        prob_tuple = tuple(v / total for v in prob_tuple)
        self.ledger.record(obs.candidates[idx].resource_id, obs.packet_bits, obs.now_s)
        self.decision_traces[obs.decision_id] = {
            "observation": obs, "inputs": inputs, "output": out,
            "probabilities": probs.detach().clone(),
            "ledger_penalty": ledger_penalty,
        }
        return RoutingDecision(
            action_index=idx, direction=obs.candidates[idx].direction,
            probabilities=prob_tuple,
            log_probability=float(torch.log(probs[idx].clamp_min(1e-30))),
            auxiliary={
                "variant": self.actor.config.source_variant,
                "recursive_eta": self.actor.config.upgrade_recursive_eta,
                "background_tail": self.actor.config.upgrade_background_tail,
                "slow_fast_control": self.actor.config.slow_fast_control,
                "optional_ledger": self.actor.config.optional_ledger,
                "ledger_penalty": ledger_penalty,
                "cost": float(out.cost.detach()[0, idx]),
            },
        )


def pair_target_vector(
    self_time_s: float,
    failure: float,
    delta_data_residence_s: float,
    delta_control_residence_s: float,
    delta_data_rejected: int,
    delta_control_rejected: int,
    *,
    t_scale_s: float = 0.1,
) -> tuple[float, ...]:
    """Convert one certified ``ProbeLabel`` into the six regression targets."""
    return (
        self_time_s / t_scale_s,
        float(failure),
        delta_data_residence_s / t_scale_s,
        delta_control_residence_s / t_scale_s,
        float(delta_data_rejected),
        float(delta_control_rejected),
    )
