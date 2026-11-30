"""C3 PA-MSC-Pair: certified local pair perturbation and bounded policy residual.

The online actor and the training-only local replay are deliberately separate.
This module owns the C3-specific tensor contract, probe predictor, local social
cost, bounded residual, model-recursive ETA, background-tail target, commit
ledger, and slow/fast mirror.  It never manufactures labels: a tail or pair
target is absent unless the caller supplies a certified resource/query target.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import exp, isfinite
import os
from pathlib import Path
from typing import Hashable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import DecisionObservation, ResourceKey, RoutingDecision
from ..features import FeatureConfig, PairInputs, build_pair_inputs
from ..pair_replay import background_tail_finite_difference


PAIR_X_FIELDS = (
    "workload_lb",
    "waiting",
    "current_residual",
    "residual_valid",
    "net_slope",
    "slope_valid",
    "endpoint_empty",
    "endpoint_full",
    "age",
    "observation_valid",
    "query_offset",
    "hop",
    "probe_service",
    "rate",
    "buffer",
    "contact_horizon",
    "propagation",
    "lb_valid",
    "actual_attempted_load",
    "arrival_rate_valid",
    "control_waiting",
    "control_wait_valid",
    "physical_fan_in",
    "local",
)
PAIR_X_FIELD = {name: index for index, name in enumerate(PAIR_X_FIELDS)}
PAIR_X_DIM = len(PAIR_X_FIELDS)
assert PAIR_X_DIM == 24
PAIR_PREDICTOR_WARMSTART_SCHEMA = "pa-msc-pair-predictor-warmstart/v1"

_PAIR_BOOLEAN_FIELDS = (
    "residual_valid", "slope_valid", "endpoint_empty", "endpoint_full",
    "observation_valid", "lb_valid", "arrival_rate_valid",
    "control_wait_valid", "local",
)
_PAIR_NONNEGATIVE_FIELDS = (
    "workload_lb", "waiting", "current_residual", "age", "query_offset",
    "hop", "probe_service", "rate", "buffer", "contact_horizon",
    "propagation", "actual_attempted_load", "control_waiting",
    "physical_fan_in",
)


def validate_pair_resource_tensor(x: torch.Tensor) -> None:
    """Validate the frozen 24-field resource-level tensor contract."""
    if x.ndim != 5 or x.shape[-1] != PAIR_X_DIM:
        raise ValueError("x must be [B,K,R,M,24]")
    if not torch.isfinite(x).all():
        raise ValueError("pair resource tensor must be finite")
    for name in _PAIR_BOOLEAN_FIELDS:
        field = x[..., PAIR_X_FIELD[name]]
        if not torch.logical_or(field == 0.0, field == 1.0).all():
            raise ValueError(f"{name} must be binary")
    for name in _PAIR_NONNEGATIVE_FIELDS:
        if (x[..., PAIR_X_FIELD[name]] < 0.0).any():
            raise ValueError(f"{name} must be non-negative")


def validate_pair_context(ctx: torch.Tensor) -> None:
    if ctx.ndim != 3 or ctx.shape[-1] != 6:
        raise ValueError("ctx must be [B,K,6]")
    if not torch.isfinite(ctx).all():
        raise ValueError("ctx must be finite")
    if ((ctx[..., 2] != 0.0) & (ctx[..., 2] != 1.0)).any():
        raise ValueError("age_valid must be binary")
    if (ctx[..., 0] < 0).any() or (ctx[..., 1] < 0).any() \
            or (ctx[..., 3] < 0).any() or (ctx[..., 4] < 0).any() \
            or (ctx[..., 5] < 0).any():
        raise ValueError("ctx physical fields must be non-negative")


def _validate_binary_mask(mask: torch.Tensor, name: str) -> None:
    if not torch.isfinite(mask).all():
        raise ValueError(f"{name} must be finite")
    bool_mask = mask.bool()
    if not torch.equal(mask, bool_mask.to(mask.dtype)):
        raise ValueError(f"{name} must be binary")


@dataclass(frozen=True)
class PairActorConfig:
    lambda_probe: float = 2.0
    lambda_ext: float = 1.0
    lambda_bg_drop: float = 2.0
    lambda_ctrl_drop: float = 2.0
    w_ctrl: float = 1.0
    lambda_air: float = 0.2
    lambda_tail: float = 1.0
    temperature: float = 1.0
    residual_bound: float = 0.5
    exploration_floor: float = 0.0
    upgrade_recursive_eta: bool = False
    upgrade_background_tail: bool = False
    optional_ledger: bool = False
    slow_fast_control: bool = False
    tau_tail_s: float = 0.4
    tau_slow_s: float = 0.05
    time_scale_s: float = 0.1
    source_variant: str = "PA-MSC-PAIR-SOURCE-v1"

    def validate(self) -> None:
        values = (
            self.lambda_probe, self.lambda_ext, self.lambda_bg_drop,
            self.lambda_ctrl_drop, self.w_ctrl, self.lambda_air,
            self.lambda_tail, self.temperature, self.residual_bound,
            self.exploration_floor, self.tau_tail_s, self.tau_slow_s,
            self.time_scale_s,
        )
        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError("invalid PA-MSC-Pair coefficients")
        if self.temperature <= 0 or self.tau_tail_s <= 0 \
                or self.tau_slow_s <= 0 or self.time_scale_s <= 0:
            raise ValueError("temperature, time scales, and tau_tail_s must be > 0")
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
    instant_logits: torch.Tensor | None = None
    base_logits: torch.Tensor | None = None
    current_tail: torch.Tensor | None = None
    recursive_eta_offsets: torch.Tensor | None = None


@dataclass(frozen=True)
class PairTailTarget:
    """A signed normalized tail target bound to one certified query."""

    value: float
    valid: bool
    reason: str | None = None


@dataclass(frozen=True)
class PairCommitRecord:
    attempt_id: str
    packet_id: int
    resource: ResourceKey
    bits: int
    now_s: float


@dataclass(frozen=True)
class PairSlowFastOutput:
    logits: torch.Tensor
    slow_base: torch.Tensor
    eta: torch.Tensor


class ProbePredictor(nn.Module):
    """Six local pair heads plus an independently trained signed tail head."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(PAIR_X_DIM, 48), nn.SiLU(),
            nn.Linear(48, 48), nn.SiLU(),
        )
        self.head = nn.Linear(48, 6)
        self.tail = nn.Linear(48, 1)
        self.workload = nn.Linear(48, 1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)
        self.register_buffer("tail_head_ready", torch.tensor(False))

    def mark_tail_head_ready(self) -> None:
        self.tail_head_ready.fill_(True)

    def forward(self, x: torch.Tensor) -> dict[str, object]:
        if x.shape[-1] != PAIR_X_DIM:
            raise ValueError("ProbePredictor input must end in 24 fields")
        h = self.encoder(x)
        z = self.head(h)
        horizon = x[..., PAIR_X_FIELD["contact_horizon"]].clamp_min(0)
        lower = torch.minimum(
            x[..., PAIR_X_FIELD["probe_service"]].clamp_min(0), horizon)
        self_time = lower + (horizon - lower) * torch.sigmoid(z[..., 0])
        failure_logit = z[..., 1]
        preds = torch.cat((
            self_time.unsqueeze(-1),
            torch.sigmoid(failure_logit).unsqueeze(-1),
            z[..., 2:],
        ), dim=-1)
        workload = (
            x[..., PAIR_X_FIELD["workload_lb"]].clamp_min(0)
            + F.softplus(self.workload(h).squeeze(-1))
        )
        return {
            "hidden": h,
            "pred": preds,
            "failure_logit": failure_logit,
            "workload": workload,
            "delta_tail": self.tail(h).squeeze(-1),
            "predictor": self,
        }


def _predictor_state_digest(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def predictor_warmstart_payload(
    predictor: ProbePredictor,
    *,
    feature_identity: Mapping[str, object],
    source_checkpoint_sha256: str | None = None,
    source_variant: str | None = None,
) -> dict[str, object]:
    """Export predictor-only weights for an explicit parent warm start."""

    if source_checkpoint_sha256 is not None \
            and len(str(source_checkpoint_sha256)) != 64:
        raise ValueError("source checkpoint hash must be a 64-character digest")
    state = {
        name: value.detach().cpu().clone()
        for name, value in predictor.state_dict().items()}
    return {
        "schema": PAIR_PREDICTOR_WARMSTART_SCHEMA,
        "pair_x_fields": PAIR_X_FIELDS,
        "pair_x_dim": PAIR_X_DIM,
        "feature_identity": json.loads(json.dumps(
            dict(feature_identity), sort_keys=True)),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_variant": source_variant,
        "tail_head_ready": bool(predictor.tail_head_ready.item()),
        "state_sha256": _predictor_state_digest(state),
        "state_dict": state,
    }


def load_predictor_warmstart_payload(
    predictor: ProbePredictor,
    payload: Mapping[str, object],
    *,
    expected_feature_identity: Mapping[str, object],
) -> dict[str, object]:
    """Strictly restore a predictor-only warm-start payload."""

    if payload.get("schema") != PAIR_PREDICTOR_WARMSTART_SCHEMA:
        raise ValueError("unsupported predictor warm-start schema")
    source_hash = payload.get("source_checkpoint_sha256")
    if source_hash is not None and len(str(source_hash)) != 64:
        raise ValueError("source checkpoint hash must be a 64-character digest")
    if tuple(payload.get("pair_x_fields") or ()) != PAIR_X_FIELDS:
        raise ValueError("predictor warm-start field schema mismatch")
    if int(payload.get("pair_x_dim", -1)) != PAIR_X_DIM:
        raise ValueError("predictor warm-start input dimension mismatch")
    expected_identity = json.loads(json.dumps(
        dict(expected_feature_identity), sort_keys=True))
    if payload.get("feature_identity") != expected_identity:
        raise ValueError("predictor warm-start feature identity mismatch")
    state = payload.get("state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("predictor warm-start state_dict missing")
    tensor_state = {
        str(name): value for name, value in state.items()
        if isinstance(value, torch.Tensor)}
    if len(tensor_state) != len(state):
        raise ValueError("predictor warm-start state contains non-tensors")
    if _predictor_state_digest(tensor_state) != payload.get("state_sha256"):
        raise ValueError("predictor warm-start state digest mismatch")
    predictor.load_state_dict(tensor_state, strict=True)
    tail_ready = bool(payload.get("tail_head_ready", False))
    predictor.tail_head_ready.fill_(tail_ready)
    return {
        "schema": PAIR_PREDICTOR_WARMSTART_SCHEMA,
        "state_sha256": str(payload["state_sha256"]),
        "tail_head_ready": tail_ready,
        "source_checkpoint_sha256": payload.get("source_checkpoint_sha256"),
        "source_variant": payload.get("source_variant"),
    }


def save_predictor_warmstart_file(
    path: str | Path,
    predictor: ProbePredictor,
    *,
    feature_identity: Mapping[str, object],
    source_checkpoint_sha256: str | None = None,
    source_variant: str | None = None,
) -> dict[str, object]:
    """Atomically save a predictor-only warm-start artifact."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError("predictor warm-start destination must not be a symlink")
    payload = predictor_warmstart_payload(
        predictor,
        feature_identity=feature_identity,
        source_checkpoint_sha256=source_checkpoint_sha256,
        source_variant=source_variant,
    )
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "schema": PAIR_PREDICTOR_WARMSTART_SCHEMA,
        "path": str(destination.resolve()),
        "file_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "state_sha256": str(payload["state_sha256"]),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_variant": source_variant,
        "tail_head_ready": bool(predictor.tail_head_ready.item()),
    }


def load_predictor_warmstart_file(
    path: str | Path,
    predictor: ProbePredictor,
    *,
    expected_file_sha256: str,
    expected_feature_identity: Mapping[str, object],
) -> dict[str, object]:
    """Load a predictor-only artifact only after exact path/SHA validation."""

    if len(str(expected_file_sha256)) != 64:
        raise ValueError("predictor artifact SHA must be a 64-character digest")
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("predictor warm-start artifact is missing or a symlink")
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != expected_file_sha256:
        raise ValueError("predictor warm-start artifact SHA mismatch")
    try:
        payload = torch.load(
            source, map_location="cpu", weights_only=True)
    except TypeError:
        # Older torch lacks weights_only; the exact file SHA above remains the
        # authorization boundary for this explicit parent-owned artifact.
        payload = torch.load(source, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError("predictor warm-start artifact payload must be a mapping")
    restored = load_predictor_warmstart_payload(
        predictor, payload,
        expected_feature_identity=expected_feature_identity)
    restored.update({
        "path": str(source.resolve()),
        "file_sha256": actual,
    })
    return restored


def probe_supervised_loss(
    out: Mapping[str, object],
    y: torch.Tensor,
    label_valid: torch.Tensor,
    workload_y: torch.Tensor | None = None,
    workload_valid: torch.Tensor | None = None,
    *,
    field_valid: torch.Tensor | None = None,
    tail_y: torch.Tensor | None = None,
    tail_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-resource/query supervised loss with independent field masks.

    ``y[..., 0:6]`` is self_time, failure, signed dR_data, signed dR_ctrl,
    signed dD_data, signed dD_ctrl, all normalized as specified by S3.  Invalid
    entries never contribute through a zero-filled target.
    """
    pred = out["pred"]
    assert isinstance(pred, torch.Tensor)
    if y.shape != pred.shape or label_valid.shape != pred.shape[:-1]:
        raise ValueError("target/mask shapes must match one resource-query grid")
    valid = label_valid.bool().unsqueeze(-1) & torch.isfinite(y)
    if field_valid is not None:
        if field_valid.shape != pred.shape:
            raise ValueError("field_valid must have one mask per target field")
        valid = valid & field_valid.bool()

    loss = pred.sum() * 0.0
    masks = (valid[..., 0], valid[..., 1], valid[..., 2:])
    if masks[0].any():
        loss = loss + F.smooth_l1_loss(pred[..., 0][masks[0]], y[..., 0][masks[0]])
    if masks[1].any():
        failure_logit = out["failure_logit"]
        assert isinstance(failure_logit, torch.Tensor)
        failure_target = y[..., 1][masks[1]]
        if not torch.logical_or(failure_target == 0.0, failure_target == 1.0).all():
            raise ValueError("valid failure targets must be binary")
        loss = loss + F.binary_cross_entropy_with_logits(
            failure_logit[masks[1]], failure_target)
    if masks[2].any():
        loss = loss + F.smooth_l1_loss(pred[..., 2:][masks[2]], y[..., 2:][masks[2]])

    if workload_y is not None or workload_valid is not None:
        if workload_y is None or workload_valid is None:
            raise ValueError("workload target and mask must be provided together")
        workload = out["workload"]
        assert isinstance(workload, torch.Tensor)
        if workload_y.shape != workload.shape or workload_valid.shape != workload.shape:
            raise ValueError("workload target/mask shape mismatch")
        wm = workload_valid.bool() & torch.isfinite(workload_y)
        if wm.any():
            loss = loss + F.smooth_l1_loss(workload[wm], workload_y[wm])

    if tail_y is not None or tail_valid is not None:
        if tail_y is None or tail_valid is None:
            raise ValueError("tail target and mask must be provided together")
        delta_tail = out["delta_tail"]
        assert isinstance(delta_tail, torch.Tensor)
        if tail_y.shape != delta_tail.shape or tail_valid.shape != delta_tail.shape:
            raise ValueError("tail target/mask shape mismatch")
        tm = tail_valid.bool() & torch.isfinite(tail_y)
        if tm.any():
            loss = loss + F.smooth_l1_loss(delta_tail[tm], tail_y[tm])
            predictor = out.get("predictor")
            if isinstance(predictor, ProbePredictor):
                predictor.mark_tail_head_ready()
    return loss


def _active_pair_masks(
    resource_mask: torch.Tensor,
    scenario_mask: torch.Tensor,
    cand_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    sm = scenario_mask.bool() & resource_mask[..., 0].bool() & cand_mask.bool().unsqueeze(-1)
    rm = resource_mask.bool() & sm.unsqueeze(-1)
    return sm, rm


def recursive_eta_query_offsets(
    x: torch.Tensor,
    resource_mask: torch.Tensor,
    scenario_mask: torch.Tensor,
    cand_mask: torch.Tensor,
    predictor: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the upgrade ETA recursion to the two C3 query scenarios.

    Scenario 0 uses the physical ``service + propagation`` increment.  Scenario
    1 uses the frozen predictor's ``self_time``, which already includes waiting
    and transmission, and then adds propagation exactly once.  ``x[..., 10]``
    is overwritten with the normalized query offset for the current resource;
    the first hop remains at ``t`` in both scenarios.
    """
    if x.ndim != 5 or x.shape[-1] != PAIR_X_DIM:
        raise ValueError("x must be [B,K,R,M,24]")
    sm, rm = _active_pair_masks(resource_mask, scenario_mask, cand_mask)
    out = x.clone()
    b, k, r, m, _ = x.shape
    offsets = torch.zeros((b, k, r), dtype=x.dtype, device=x.device)
    for scenario in range(r):
        running = torch.zeros((b, k), dtype=x.dtype, device=x.device)
        for slot in range(m):
            active = rm[:, :, scenario, slot]
            out[:, :, scenario, slot, PAIR_X_FIELD["query_offset"]] = torch.where(
                active, running, torch.zeros_like(running))
            if scenario == 0:
                increment = (
                    x[:, :, scenario, slot, PAIR_X_FIELD["probe_service"]]
                    + x[:, :, scenario, slot, PAIR_X_FIELD["propagation"]]
                )
            else:
                with torch.no_grad():
                    predicted = predictor(out)["pred"]
                assert isinstance(predicted, torch.Tensor)
                increment = (
                    predicted[:, :, scenario, slot, 0]
                    + x[:, :, scenario, slot, PAIR_X_FIELD["propagation"]]
                )
            running = torch.where(active, running + increment, torch.zeros_like(running))
            offsets[..., scenario] = torch.where(
                active, running, offsets[..., scenario])
    return out, offsets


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
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def mark_background_tail_ready(self) -> None:
        if not isinstance(self.predictor, ProbePredictor):
            raise TypeError("tail readiness belongs to the built-in ProbePredictor")
        self.predictor.mark_tail_head_ready()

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
        validate_pair_resource_tensor(x)
        b, k, r, m, _ = x.shape
        validate_pair_context(ctx)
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
        for value, name in (
            (resource_mask, "resource_mask"), (scenario_mask, "scenario_mask"),
            (cand_mask, "cand_mask"),
        ):
            _validate_binary_mask(value, name)
        if not all(torch.isfinite(v).all() for v in (suffix, fallback_cost)):
            raise ValueError("suffix and fallback must be finite")
        if (suffix < 0).any() or (fallback_cost < 0).any():
            raise ValueError("suffix and fallback costs must be non-negative")

        sm, rm = _active_pair_masks(resource_mask, scenario_mask, cand_mask)
        if ((~rm[..., :-1]) & rm[..., 1:]).any():
            raise ValueError("resource slots must form a continuous prefix")

        eta_offsets = None
        actor_x = x
        if self.config.upgrade_recursive_eta:
            actor_x, eta_offsets = recursive_eta_query_offsets(
                x, resource_mask, scenario_mask, cand_mask, self.predictor)

        with torch.no_grad():
            pred_out = self.predictor(actor_x)
        pred = pred_out["pred"]
        assert isinstance(pred, torch.Tensor)
        failure_prob = pred[..., 1]
        data_ext = pred[..., 2] + self.config.lambda_bg_drop * pred[..., 4]
        control_ext = pred[..., 3] + self.config.lambda_ctrl_drop * pred[..., 5]
        ext = self.config.lambda_ext * (data_ext + self.config.w_ctrl * control_ext)
        own = (
            pred[..., 0]
            + actor_x[..., PAIR_X_FIELD["propagation"]]
            + self.config.lambda_probe * failure_prob
        )
        air = self.config.lambda_air * actor_x[..., PAIR_X_FIELD["probe_service"]]

        resource_cost = own + ext + air
        tail_pred = pred_out.get("delta_tail")
        tail_flag = getattr(self.predictor, "tail_head_ready", False)
        tail_ready = bool(tail_flag.item() if hasattr(tail_flag, "item") else tail_flag)
        if self.config.upgrade_background_tail and tail_ready:
            assert isinstance(tail_pred, torch.Tensor)
            # The signed background-tail target is normalized by t_s in the
            # label service.  It is supervised per resource/query, never copied
            # from the first hop to downstream or padding slots.
            resource_cost = resource_cost + self.config.lambda_tail * tail_pred
        scenario_cost = torch.where(rm, resource_cost, 0.0).sum(dim=-1) + suffix
        count = sm.sum(dim=-1)
        cost = torch.where(sm, scenario_cost, 0.0).sum(dim=-1) / count.clamp_min(1)
        cost = torch.where(count > 0, cost, fallback_cost)

        current_tail = torch.zeros_like(cost)
        if self.config.upgrade_background_tail:
            # Current-packet tail is a candidate-level term, added once after
            # scenario/resource aggregation.  The age is present iff age_valid.
            slot_count = rm.float().sum(dim=(2, 3)).clamp_min(1.0)
            predicted_self_s = (
                pred[..., 0] * self.config.time_scale_s * rm.float()
            ).sum(dim=(2, 3)) / slot_count
            suffix_count = sm.float().sum(dim=-1).clamp_min(1.0)
            predicted_suffix_s = (
                suffix * sm.float()
            ).sum(dim=-1) / suffix_count
            age_valid = ctx[..., 2].bool()
            age_s = torch.where(
                age_valid, ctx[..., 1] * self.config.time_scale_s,
                torch.zeros_like(ctx[..., 1]))
            before = torch.clamp(age_s - self.config.tau_tail_s, min=0.0)
            after = torch.clamp(
                age_s + predicted_self_s + predicted_suffix_s
                - self.config.tau_tail_s, min=0.0)
            current_tail = torch.where(
                (count > 0) & age_valid, after - before, torch.zeros_like(cost))
            cost = cost + current_tail

        z = torch.cat((pred_out["hidden"], pred), dim=-1)
        assert isinstance(z, torch.Tensor)
        pooled = torch.where(rm.unsqueeze(-1), z, 0.0).sum(dim=(2, 3))
        pooled = pooled / rm.sum(dim=(2, 3)).clamp_min(1).unsqueeze(-1)
        residual = self.config.residual_bound * torch.tanh(
            self.residual(torch.cat((pooled, ctx), dim=-1)).squeeze(-1))
        residual = torch.where(count > 0, residual, torch.zeros_like(residual))

        instant_logits = (-(cost + residual) / self.config.temperature).masked_fill(
            ~cm, -1e9)
        base_scenario = torch.where(rm, ext, 0.0).sum(dim=-1) + suffix
        base_cost = (
            torch.where(sm, base_scenario, 0.0).sum(dim=-1)
            / count.clamp_min(1)
        )
        base_cost = torch.where(count > 0, base_cost, fallback_cost)
        base_logits = (-base_cost / self.config.temperature).masked_fill(~cm, -1e9)
        logits = instant_logits
        probs = _masked_softmax(logits, cm, self.config.exploration_floor)
        return PairActorOutput(
            logits, probs, cost, residual, own, ext, air, count,
            instant_logits=instant_logits,
            base_logits=base_logits,
            current_tail=current_tail,
            recursive_eta_offsets=eta_offsets,
        )


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, eps: float) -> torch.Tensor:
    probs = torch.softmax(logits.masked_fill(~mask.bool(), -1e9), dim=-1)
    if eps > 0:
        uniform = mask.float() / mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs = (1.0 - eps) * probs + eps * uniform
    return probs.masked_fill(~mask.bool(), 0.0)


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


def background_tail_target(
    completion_s: float,
    delta_s: float,
    tau_tail_s: float,
    *,
    t_scale_s: float = 0.1,
    paired: bool,
    base_matches_native: bool,
    background_complete: bool,
    rejected_or_censored: bool,
) -> PairTailTarget:
    """Build one certified target from factual native E2E plus local shift."""
    if not paired:
        return PairTailTarget(0.0, False, "unpaired_background")
    if not base_matches_native:
        return PairTailTarget(0.0, False, "base_native_mismatch")
    if not background_complete:
        return PairTailTarget(0.0, False, "incomplete_background_fate")
    if rejected_or_censored:
        return PairTailTarget(0.0, False, "rejected_or_censored")
    if not isfinite(t_scale_s) or t_scale_s <= 0:
        raise ValueError("t_scale_s must be finite and > 0")
    value_s = background_tail_finite_difference(
        completion_s, delta_s, tau_tail_s)
    return PairTailTarget(value_s / t_scale_s, True, None)


class PairCommitmentLedger:
    """Generation-aware local commit history; never a downstream reservation."""

    def __init__(self, window_s: float = 0.05):
        if not isfinite(window_s) or window_s <= 0:
            raise ValueError("window_s must be finite and > 0")
        self.window_s = float(window_s)
        self._records: dict[ResourceKey, list[PairCommitRecord]] = {}
        self._attempt_ids: set[str] = set()

    def record_commit(
        self,
        *,
        attempt_id: str,
        packet_id: int,
        resource: ResourceKey,
        bits: int,
        now_s: float,
    ) -> None:
        resource.validate()
        if not attempt_id:
            raise ValueError("attempt_id must be non-empty")
        if attempt_id in self._attempt_ids:
            raise ValueError("duplicate commit attempt_id")
        if isinstance(bits, bool) or not isinstance(bits, int) or bits < 0:
            raise ValueError("bits must be a non-negative integer")
        if not isfinite(now_s) or now_s < 0:
            raise ValueError("now_s must be finite and non-negative")
        record = PairCommitRecord(
            attempt_id=attempt_id,
            packet_id=int(packet_id),
            resource=resource,
            bits=bits,
            now_s=float(now_s),
        )
        self._records.setdefault(resource, []).append(record)
        self._attempt_ids.add(attempt_id)

    def recent_records(
        self, resource: ResourceKey, now_s: float) -> tuple[PairCommitRecord, ...]:
        resource.validate()
        if not isfinite(now_s):
            raise ValueError("now_s must be finite")
        records = self._records.get(resource, [])
        kept = [record for record in records
                if 0.0 <= now_s - record.now_s <= self.window_s + 1e-12]
        self._records[resource] = kept
        return tuple(kept)

    def recent_bits(self, resource: ResourceKey, now_s: float) -> int:
        return sum(record.bits for record in self.recent_records(resource, now_s))


class PairSlowFastControl:
    """Resource-aligned slow base plus instantaneous fast residual.

    ``y_slow`` is the only persisted mirror state.  Executed logits are never
    stored and therefore cannot feed back as if they were evidence.
    """

    def __init__(self, tau_slow_s: float = 0.05):
        if not isfinite(tau_slow_s) or tau_slow_s <= 0:
            raise ValueError("tau_slow_s must be finite and > 0")
        self.tau_slow_s = float(tau_slow_s)
        self._slow: dict[Hashable, dict[Hashable, torch.Tensor]] = {}
        self._last_time: dict[Hashable, float] = {}

    def reset(self, scope: Hashable | None = None) -> None:
        if scope is None:
            self._slow.clear()
            self._last_time.clear()
        else:
            self._slow.pop(scope, None)
            self._last_time.pop(scope, None)

    def update(
        self,
        scope: Hashable,
        resources: Sequence[Hashable],
        base_logits: torch.Tensor,
        instant_logits: torch.Tensor,
        now_s: float,
        cand_mask: torch.Tensor | None = None,
    ) -> PairSlowFastOutput:
        if base_logits.shape != instant_logits.shape:
            raise ValueError("base/instant logits shape mismatch")
        if base_logits.ndim != 1 or len(resources) != base_logits.numel():
            raise ValueError("resources must align with one-dimensional logits")
        if not isfinite(now_s):
            raise ValueError("now_s must be finite")
        if not torch.isfinite(base_logits).all() or not torch.isfinite(instant_logits).all():
            raise ValueError("logits must be finite")
        mask = (
            torch.ones_like(base_logits, dtype=torch.bool)
            if cand_mask is None else cand_mask.bool())
        if mask.shape != base_logits.shape:
            raise ValueError("candidate mask shape mismatch")

        if len(set(resources)) != len(resources):
            raise ValueError("resources must be unique within a decision")
        previous = self._slow.get(scope)
        last_time = self._last_time.get(scope)
        if previous is None or last_time is None or now_s < last_time:
            eta = 1.0
            aligned_previous = base_logits
        else:
            dt_s = now_s - last_time
            eta = 1.0 - exp(-dt_s / self.tau_slow_s)
            aligned_previous = torch.stack([
                previous.get(resource, base_logits[index])
                for index, resource in enumerate(resources)
            ])
        slow = (1.0 - eta) * aligned_previous + eta * base_logits
        executed = slow + instant_logits - base_logits
        executed = executed.masked_fill(~mask, -1e9)
        self._slow[scope] = {
            resource: slow[index].detach().clone()
            for index, resource in enumerate(resources)
            if bool(mask[index])
        }
        self._last_time[scope] = float(now_s)
        eta_tensor = torch.tensor(eta, dtype=base_logits.dtype, device=base_logits.device)
        return PairSlowFastOutput(executed, slow, eta_tensor)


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
        self.ledger = PairCommitmentLedger()
        self.slow_fast = PairSlowFastControl(self.actor.config.tau_slow_s)
        self.decision_traces: dict[int, Mapping[str, object]] = {}

    def _resource_key(self, obs: DecisionObservation, index: int) -> ResourceKey:
        candidate = obs.candidates[index]
        return ResourceKey(
            src_sat=int(obs.satellite),
            direction=str(candidate.direction),
            peer_sat=int(candidate.peer),
            generation=int(candidate.corridor[0].link.generation),
        )

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        inputs = build_pair_inputs(
            obs, self.feature_config,
            tau_tail_s=self.actor.config.tau_tail_s,
            certified_contract=self.reference_contract_certified,
            recursive_eta=False,
        )
        with torch.no_grad():
            out = self.actor(
                inputs.x.unsqueeze(0), inputs.ctx.unsqueeze(0),
                inputs.resource_mask.unsqueeze(0),
                inputs.scenario_mask.unsqueeze(0),
                inputs.cand_mask.unsqueeze(0), inputs.suffix.unsqueeze(0),
                inputs.fallback_cost.unsqueeze(0))
        cm = inputs.cand_mask.bool()
        if self.actor.config.slow_fast_control:
            assert out.base_logits is not None and out.instant_logits is not None
            resources = tuple(self._resource_key(obs, i)
                              for i in range(len(obs.candidates)))
            slow_fast = self.slow_fast.update(
                (int(obs.satellite), int(obs.destination)),
                resources, out.base_logits[0], out.instant_logits[0],
                obs.now_s, cm)
            probs = _masked_softmax(
                slow_fast.logits, cm, self.actor.config.exploration_floor)
        else:
            probs = out.probs[0]

        if self.actor.config.optional_ledger:
            adjustment = torch.zeros_like(probs)
            for i, candidate in enumerate(obs.candidates):
                capacity = max(1, candidate.corridor[0].link.queue_capacity_bits)
                adjustment[i] = (
                    self.ledger.recent_bits(self._resource_key(obs, i), obs.now_s)
                    / capacity)
            probs = torch.softmax(
                torch.log(probs.clamp_min(1e-12)) - 0.1 * adjustment, dim=-1)
            probs = probs.masked_fill(~cm, 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)

        legal = torch.nonzero(cm, as_tuple=False).flatten()
        if self.deterministic:
            index = int(legal[int(torch.argmax(probs[legal]).item())].item())
        else:
            index = int(torch.multinomial(probs, 1, generator=self.generator).item())
        probabilities = tuple(float(value) for value in probs.tolist())
        self.decision_traces[obs.decision_id] = {
            "observation": obs,
            "inputs": inputs,
            "output": out,
            "probabilities": probs.detach().clone(),
            "selected_index": index,
        }
        return RoutingDecision(
            action_index=index,
            direction=obs.candidates[index].direction,
            probabilities=probabilities,
            log_probability=float(torch.log(probs[index].clamp_min(1e-30))),
            auxiliary={
                "variant": self.actor.config.source_variant,
                "recursive_eta": self.actor.config.upgrade_recursive_eta,
                "background_tail": self.actor.config.upgrade_background_tail,
                "slow_fast_control": self.actor.config.slow_fast_control,
                "optional_ledger": self.actor.config.optional_ledger,
                "cost": float(out.cost.detach()[0, index]),
            },
        )

    def commit_decision(
        self,
        decision_id: int,
        *,
        attempt_id: str,
        now_s: float,
        committed: bool = True,
    ) -> bool:
        """Record ledger state only after the native commit succeeds."""
        trace = self.decision_traces.get(decision_id)
        if trace is None:
            raise KeyError(f"unknown decision_id {decision_id}")
        if not committed:
            return False
        obs = trace["observation"]
        index = trace["selected_index"]
        assert isinstance(obs, DecisionObservation)
        self.ledger.record_commit(
            attempt_id=attempt_id,
            packet_id=int(obs.packet_id),
            resource=self._resource_key(obs, int(index)),
            bits=int(obs.packet_bits),
            now_s=float(now_s),
        )
        return True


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
    """Convert one certified ``ProbeLabel`` into six signed S3 targets."""
    if not isfinite(t_scale_s) or t_scale_s <= 0:
        raise ValueError("t_scale_s must be finite and > 0")
    return (
        self_time_s / t_scale_s,
        float(failure),
        delta_data_residence_s / t_scale_s,
        delta_control_residence_s / t_scale_s,
        float(delta_data_rejected),
        float(delta_control_rejected),
    )
