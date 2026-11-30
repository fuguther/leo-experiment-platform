"""C2: IPA-PMC-Mirror, based on the supplied 47-page report reference code.

The main path keeps the report's sequential cascaded-ETA rollout, bounded
SFM-IPA heads, explicit PMC composition, overlap attention residual policy,
packet-invariant slow remote base, and fast-two-component delayed mirror.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite, pi
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import DecisionObservation, ResourceKey, RoutingDecision
from ..features import FeatureConfig, IPAInputs, build_ipa_inputs


def gregoire_cap_pressure(
    q_norm: torch.Tensor, c_inf_ratio: float = 2.5, m: int = 4
) -> torch.Tensor:
    q = q_norm.clamp(0.0, 1.0)
    lin_term = q / c_inf_ratio
    nonlin_term = (2.0 - 1.0 / c_inf_ratio) * (q.pow(m) / (1.0 + q.pow(m - 1)))
    return torch.clamp(lin_term + nonlin_term, 0.0, 1.0)


C2_SOURCE_FAITHFUL_VARIANT = "C2-SF"
C2_FIXED_VARIANT = "C2-FIX"
C2_IMPLEMENTATION_VARIANTS = (C2_SOURCE_FAITHFUL_VARIANT, C2_FIXED_VARIANT)
C2_IPA_SUPERVISION_MODES = ("checked_only", "whole_packet_proxy", "auto")


@dataclass(frozen=True)
class C2ThreeTimescaleConfig:
    """Explicit configuration for C2's fast/medium/slow control scales.

    ``tail_mode="disabled"`` is the honest default: no tail objective is
    invented unless the caller supplies complete-cohort costs.  The slow dual
    is likewise inert unless a numerical failure-rate constraint is explicitly
    configured.  ``ipa_mode`` controls whether ``ipa_checked`` labels or the
    separately named whole-packet proxy may enter supervision.
    """

    tail_mode: str = "disabled"
    tail_alpha: float = 0.95
    tail_step_ms: float = 1.0
    tail_min_ms: float = 20.0
    tail_max_ms: float = 5000.0
    failure_constraint: float | None = None
    dual_cadence_rollouts: int = 3
    dual_step: float = 0.1
    dual_max: float = 100.0
    ipa_mode: str = "checked_only"
    dual_application: str = "state_only"
    ppo_epochs: int = 4

    def validate(self) -> None:
        if self.tail_mode not in {"disabled", "ru"}:
            raise ValueError(f"unsupported C2 tail mode {self.tail_mode!r}")
        if not 0.0 < float(self.tail_alpha) < 1.0:
            raise ValueError("tail_alpha must be in (0,1)")
        for value, name in (
            (self.tail_step_ms, "tail_step_ms"),
            (self.tail_min_ms, "tail_min_ms"),
            (self.tail_max_ms, "tail_max_ms"),
            (self.dual_step, "dual_step"),
            (self.dual_max, "dual_max"),
        ):
            if not isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.tail_max_ms < self.tail_min_ms:
            raise ValueError("tail_max_ms must be >= tail_min_ms")
        if self.failure_constraint is not None and not 0.0 <= float(self.failure_constraint) <= 1.0:
            raise ValueError("failure_constraint must be in [0,1] or None")
        if int(self.dual_cadence_rollouts) < 1:
            raise ValueError("dual_cadence_rollouts must be >= 1")
        if int(self.ppo_epochs) < 1:
            raise ValueError("ppo_epochs must be >= 1")
        if self.ipa_mode not in C2_IPA_SUPERVISION_MODES:
            raise ValueError(f"unsupported C2 IPA supervision mode {self.ipa_mode!r}")
        if self.dual_application not in {"state_only", "lam_drop"}:
            raise ValueError(
                f"unsupported C2 dual application {self.dual_application!r}")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, object], *, initial_tau_ms: float = 400.0) -> "C2ThreeTimescaleConfig":
        tail_mode = str(cfg.get("candidate_c2_tail_mode", "disabled")).lower()
        raw_constraint = cfg.get("candidate_c2_failure_constraint")
        constraint = (None if raw_constraint is None or raw_constraint == ""
                      else float(raw_constraint))
        return cls(
            tail_mode=tail_mode,
            tail_alpha=float(cfg.get("candidate_c2_tail_alpha", 0.95)),
            tail_step_ms=float(cfg.get("candidate_c2_tail_step_ms", 1.0)),
            tail_min_ms=float(cfg.get("candidate_c2_tail_min_ms", 20.0)),
            tail_max_ms=float(cfg.get("candidate_c2_tail_max_ms", 5000.0)),
            failure_constraint=constraint,
            dual_cadence_rollouts=int(cfg.get("candidate_c2_dual_cadence_rollouts", 3)),
            dual_step=float(cfg.get("candidate_c2_dual_step", 0.1)),
            dual_max=float(cfg.get("candidate_c2_dual_max", 100.0)),
            ipa_mode=str(cfg.get("candidate_c2_ipa_mode", "checked_only")).lower(),
            dual_application=str(cfg.get(
                "candidate_c2_dual_application", "state_only")).lower(),
            ppo_epochs=int(cfg.get("candidate_c2_ppo_epochs", 4)),
        )


@dataclass
class C2ThreeTimescaleState:
    tau_tail_ms: float
    dual_lambda: float = 0.0
    rollouts_seen: int = 0
    tail_updates: int = 0
    dual_updates: int = 0
    last_tail_status: str = "NOT_UPDATED"
    last_dual_status: str = "NOT_UPDATED"
    last_tail_cost_count: int = 0
    last_failure_rate: float | None = None


class C2ThreeTimescaleController:
    """Stateful fast-tail / slow-failure-dual controller for C2.

    The controller deliberately owns no synthetic reward.  It updates the
    tail scalar only from explicitly complete-cohort millisecond costs, and
    updates the failure dual only on the configured rollout cadence when a
    numerical failure constraint is supplied.  Callers that cannot provide
    those inputs get an explicit ``WAIT_FOR_*`` or ``DISABLED_*`` status.
    """

    def __init__(self, config: C2ThreeTimescaleConfig, *, initial_tau_ms: float = 400.0):
        config.validate()
        tau = float(initial_tau_ms)
        if config.tail_mode != "disabled":
            tau = min(max(tau, config.tail_min_ms), config.tail_max_ms)
        self.config = config
        self.state = C2ThreeTimescaleState(tau_tail_ms=tau)

    @property
    def tau_tail_ms(self) -> float:
        return float(self.state.tau_tail_ms)

    def observe_rollout(
        self,
        *,
        rollout_costs_ms: Sequence[float] | torch.Tensor | None = None,
        failure_rate: float | None = None,
        complete_cohort: bool = False,
    ) -> dict[str, object]:
        self.state.rollouts_seen += 1
        costs: list[float] | None = None
        if rollout_costs_ms is not None:
            if isinstance(rollout_costs_ms, torch.Tensor):
                costs = [float(v) for v in rollout_costs_ms.detach().cpu().reshape(-1)]
            else:
                costs = [float(v) for v in rollout_costs_ms]
            if any(not isfinite(v) or v < 0 for v in costs):
                raise ValueError("rollout_costs_ms must be finite and >= 0")
            self.state.last_tail_cost_count = len(costs)

        if self.config.tail_mode == "disabled":
            self.state.last_tail_status = "TAIL_DISABLED"
        elif not complete_cohort or not costs:
            self.state.last_tail_status = "TAIL_WAIT_FOR_COMPLETE_COSTS"
        else:
            tail_exceed = sum(v > self.state.tau_tail_ms for v in costs)
            # Subgradient of tau + (1/(1-alpha))*E[(L-tau)_+].
            tail_quantile = 1.0 - self.config.tail_alpha
            # Sample mean subgradient of the Rockafellar-Uryasev objective.
            grad = 1.0 - (1.0 / tail_quantile) * (tail_exceed / len(costs))
            new_tau = self.state.tau_tail_ms + self.config.tail_step_ms * grad
            self.state.tau_tail_ms = float(min(
                max(new_tau, self.config.tail_min_ms), self.config.tail_max_ms))
            self.state.tail_updates += 1
            self.state.last_tail_status = "TAIL_UPDATED_RU"

        if self.config.failure_constraint is None:
            self.state.last_dual_status = "DUAL_DISABLED_NO_CONSTRAINT"
        elif failure_rate is None:
            self.state.last_dual_status = "DUAL_WAIT_FOR_FAILURE_RATE"
        elif self.state.rollouts_seen % int(self.config.dual_cadence_rollouts):
            self.state.last_dual_status = "DUAL_WAIT_FOR_CADENCE"
        else:
            if not isfinite(float(failure_rate)) or not 0.0 <= float(failure_rate) <= 1.0:
                raise ValueError("failure_rate must be finite and in [0,1]")
            new_lambda = self.state.dual_lambda + self.config.dual_step * (
                float(failure_rate) - self.config.failure_constraint)
            self.state.dual_lambda = float(min(max(new_lambda, 0.0), self.config.dual_max))
            self.state.dual_updates += 1
            self.state.last_dual_status = "DUAL_UPDATED_FAILURE_RATE"
        if failure_rate is not None:
            if not isfinite(float(failure_rate)) or not 0.0 <= float(failure_rate) <= 1.0:
                raise ValueError("failure_rate must be finite and in [0,1]")
            self.state.last_failure_rate = float(failure_rate)
        return self.snapshot()

    def snapshot(self) -> dict[str, object]:
        return {
            "schema": "c2-three-timescale/v1",
            "tail_mode": self.config.tail_mode,
            "tail_alpha": float(self.config.tail_alpha),
            "tail_tau_ms": float(self.state.tau_tail_ms),
            "tail_updates": int(self.state.tail_updates),
            "tail_status": self.state.last_tail_status,
            "tail_cost_count": int(self.state.last_tail_cost_count),
            "failure_constraint": self.config.failure_constraint,
            "dual_cadence_rollouts": int(self.config.dual_cadence_rollouts),
            "dual_lambda": float(self.state.dual_lambda),
            "dual_updates": int(self.state.dual_updates),
            "dual_status": self.state.last_dual_status,
            "rollouts_seen": int(self.state.rollouts_seen),
            "ipa_mode": self.config.ipa_mode,
            "dual_application": self.config.dual_application,
            "ppo_epochs": int(self.config.ppo_epochs),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "tau_tail_ms": float(self.state.tau_tail_ms),
            "dual_lambda": float(self.state.dual_lambda),
            "rollouts_seen": int(self.state.rollouts_seen),
            "tail_updates": int(self.state.tail_updates),
            "dual_updates": int(self.state.dual_updates),
            "last_tail_status": self.state.last_tail_status,
            "last_dual_status": self.state.last_dual_status,
            "last_tail_cost_count": int(self.state.last_tail_cost_count),
            "last_failure_rate": self.state.last_failure_rate,
        }

    def load_state_dict(self, value: Mapping[str, object] | None) -> None:
        if not value:
            return
        self.state.tau_tail_ms = float(value.get("tau_tail_ms", self.state.tau_tail_ms))
        self.state.dual_lambda = float(value.get("dual_lambda", self.state.dual_lambda))
        self.state.rollouts_seen = int(value.get("rollouts_seen", self.state.rollouts_seen))
        self.state.tail_updates = int(value.get("tail_updates", self.state.tail_updates))
        self.state.dual_updates = int(value.get("dual_updates", self.state.dual_updates))
        self.state.last_tail_status = str(value.get("last_tail_status", self.state.last_tail_status))
        self.state.last_dual_status = str(value.get("last_dual_status", self.state.last_dual_status))
        self.state.last_tail_cost_count = int(value.get("last_tail_cost_count", self.state.last_tail_cost_count))
        rate = value.get("last_failure_rate")
        self.state.last_failure_rate = None if rate is None else float(rate)

    def deployment_scalars(self) -> dict[str, object]:
        """Return only policy-affecting scalars for deployment checkpoints."""
        return {
            "schema": "c2-policy-scalars/v1",
            "tau_tail_ms": float(self.state.tau_tail_ms),
            "dual_lambda": float(self.state.dual_lambda),
            "dual_application": self.config.dual_application,
        }

    def load_deployment_scalars(self, value: Mapping[str, object] | None) -> None:
        if not isinstance(value, Mapping):
            raise ValueError("C2 deployment scalars must be a mapping")
        if value.get("schema") != "c2-policy-scalars/v1":
            raise ValueError("unsupported C2 deployment scalar schema")
        if value.get("dual_application") != self.config.dual_application:
            raise ValueError(
                "C2 deployment dual_application differs from inference config")
        tau = float(value.get("tau_tail_ms"))
        dual = float(value.get("dual_lambda"))
        if not isfinite(tau) or not isfinite(dual):
            raise ValueError("C2 deployment scalars must be finite")
        self.state.tau_tail_ms = tau
        self.state.dual_lambda = dual


@dataclass(frozen=True)
class MirrorDecisionContext:
    """Detached mirror evidence required to reconstruct C2 decisions.

    ``eta_coeff`` is the decision-time scalar multiplying ``omega``.  Keeping
    the coefficient rather than the realised eta lets PPO recompute eta from
    the current ``logit_omega_mir`` parameter while preserving the exact
    history and event timing seen by the behaviour policy.
    """

    y_prev: torch.Tensor
    same: torch.Tensor
    cand_mask: torch.Tensor
    eta_coeff: torch.Tensor


@dataclass(frozen=True)
class MirrorExecution:
    y_base: torch.Tensor
    eta: torch.Tensor
    logits: torch.Tensor


def mirror_eta_coefficient(
    mean_tr_ms: torch.Tensor | float,
    beta_eff: torch.Tensor | float,
    dt_ms: torch.Tensor | float,
) -> torch.Tensor:
    """Return the report's non-parameter mirror coefficient.

    The realised mirror weight is ``clip(omega * coeff, 0, 1)``.  Keeping the
    clipping outside this helper is intentional: a coefficient larger than one
    is valid evidence and eta must be clipped only once PPO's current omega is
    supplied.
    """

    mean_tr = torch.as_tensor(mean_tr_ms, dtype=torch.float32)
    beta = torch.as_tensor(beta_eff, dtype=torch.float32)
    dt = torch.as_tensor(dt_ms, dtype=torch.float32).clamp(0.0, 50.0)
    return (pi / 2.0) / (mean_tr.clamp_min(20.0) * (1.0 + beta)) * dt


def mirror_execution_logits(
    inst_logits: torch.Tensor,
    base_logits: torch.Tensor,
    context: MirrorDecisionContext,
    *,
    logit_omega_mir: torch.Tensor,
) -> MirrorExecution:
    """Compose the executable slow/fast C2 logits.

    This is the single implementation used by online execution and PPO
    reconstruction.  Only the current omega is parameterised at reconstruction
    time; ``y_prev``, identity matches, masks and the timing coefficient remain
    detached behaviour evidence.
    """

    if inst_logits.shape != base_logits.shape:
        raise ValueError("inst/base logits must have identical shape")
    if inst_logits.shape != context.cand_mask.shape:
        raise ValueError("candidate mask must match logits")
    if inst_logits.shape != context.y_prev.shape or inst_logits.shape != context.same.shape:
        raise ValueError("mirror tensors must match logits")
    if context.cand_mask.dtype != torch.bool or context.same.dtype != torch.bool:
        raise ValueError("candidate/same masks must be bool")
    if not context.cand_mask.any(dim=-1).all():
        raise ValueError("each decision needs a legal action")

    omega = torch.sigmoid(logit_omega_mir)
    coeff = torch.as_tensor(
        context.eta_coeff, dtype=base_logits.dtype, device=base_logits.device)
    coeff = coeff.expand_as(base_logits)
    eta = torch.clamp(omega * coeff, 0.0, 1.0)
    y_base = torch.where(
        context.same,
        (1.0 - eta) * context.y_prev + eta * base_logits,
        base_logits,
    )
    logits = (y_base + (inst_logits - base_logits)).masked_fill(
        ~context.cand_mask, -1e9)
    return MirrorExecution(y_base=y_base, eta=eta, logits=logits)


@dataclass(frozen=True)
class IPAActorConfig:
    d_res_in: int = 16
    d_cand: int = 8
    d_pair: int = 4
    d_latent: int = 16
    d_h: int = 64
    n_heads: int = 4
    use_overlap_attn: bool = True
    detach_ipa_for_policy: bool = True
    res_logit_bound: float = 2.0
    use_sfm_ipa: bool = True
    mirror_enabled: bool = True
    source_faithful: bool = True
    implementation_variant: str = C2_SOURCE_FAITHFUL_VARIANT

    def validate(self) -> None:
        if self.d_res_in != 16 or self.d_cand != 8 or self.d_pair != 4:
            raise ValueError("IPA report input widths must be 16/8/4")
        if self.d_h % self.n_heads:
            raise ValueError("d_h must be divisible by n_heads")
        if self.res_logit_bound < 0 or not isfinite(self.res_logit_bound):
            raise ValueError("res_logit_bound must be finite and >= 0")
        if self.implementation_variant not in C2_IMPLEMENTATION_VARIANTS:
            raise ValueError(
                f"unsupported C2 implementation variant {self.implementation_variant!r}; "
                f"available variants are {C2_IMPLEMENTATION_VARIANTS}")
        expected_source_faithful = self.implementation_variant == C2_SOURCE_FAITHFUL_VARIANT
        if self.source_faithful != expected_source_faithful:
            raise ValueError(
                "source_faithful must be true only for C2-SF and false for C2-FIX")


@dataclass(frozen=True)
class IPAOutput:
    inst_logits: torch.Tensor
    base_logits: torch.Tensor
    ipa_preds: Mapping[str, torch.Tensor]


class IPAPMCMirrorActor(nn.Module):
    def __init__(self, config: IPAActorConfig = IPAActorConfig()):
        super().__init__()
        config.validate()
        self.config = config
        self.d_h = config.d_h
        self.n_heads = config.n_heads
        self.d_k = config.d_h // config.n_heads
        self.res_encoder = nn.Sequential(
            nn.Linear(config.d_res_in, config.d_h), nn.SiLU(),
            nn.Linear(config.d_h, config.d_h), nn.SiLU())
        self.head_q_res = nn.Linear(config.d_h, 1)
        self.head_n_bp = nn.Linear(config.d_h, 1)
        self.head_tail_frac = nn.Linear(config.d_h, 1)
        self.head_p_ovf = nn.Linear(config.d_h, 1)
        self.head_latent = nn.Linear(config.d_h, config.d_latent)
        nn.init.zeros_(self.head_q_res.weight)
        nn.init.zeros_(self.head_q_res.bias)
        d_res = 4 + config.d_latent
        self.res_proj = nn.Linear(d_res, config.d_h)
        self.pool_score = nn.Linear(config.d_h, 1)
        self.cand_fuse = nn.Sequential(
            nn.Linear(config.d_h + config.d_cand, config.d_h),
            nn.LayerNorm(config.d_h))
        if config.use_overlap_attn:
            self.w_q = nn.Linear(config.d_h, config.d_h)
            self.w_k = nn.Linear(config.d_h, config.d_h)
            self.w_v = nn.Linear(config.d_h, config.d_h)
            self.w_o = nn.Linear(config.d_h, config.d_h)
            self.pair_bias_mlp = nn.Sequential(
                nn.Linear(config.d_pair, 16), nn.SiLU(),
                nn.Linear(16, config.n_heads))
            self.attn_norm = nn.LayerNorm(config.d_h)
        self.policy_head = nn.Sequential(
            nn.Linear(config.d_h, config.d_h // 2), nn.SiLU(),
            nn.Linear(config.d_h // 2, 1))
        nn.init.zeros_(self.policy_head[-1].weight)
        nn.init.zeros_(self.policy_head[-1].bias)
        self.log_gamma_ext = nn.Parameter(torch.tensor(0.5413))
        self.log_m_hop = nn.Parameter(torch.tensor(5.0))
        self.log_tau_temp = nn.Parameter(torch.tensor(2.3))
        self.logit_omega_mir = nn.Parameter(torch.tensor(0.0))

    def _encode_slot(
        self,
        u_m: torch.Tensor,
        is_local_hop: bool,
        local_q_hat: torch.Tensor | None = None,
    ):
        h1 = self.res_encoder(u_m)
        q_lb = u_m[..., 12].clamp(0.0, 1.0)
        q_anchor = u_m[..., 13].clamp(0.0, 1.0)
        if is_local_hop:
            q_hat = (
                (u_m[..., 0] + u_m[..., 1]).clamp(0.0, 1.0)
                if local_q_hat is None else local_q_hat)
        else:
            rel_prior = ((q_anchor - q_lb) / (1.0 - q_lb).clamp_min(1e-3)).clamp(0.02, 0.98)
            prior_logit = torch.logit(rel_prior)
            q_hat = q_lb + (1.0 - q_lb) * torch.sigmoid(
                prior_logit + self.head_q_res(h1).squeeze(-1))
        n_bp = F.softplus(self.head_n_bp(h1).squeeze(-1))
        n_tail = n_bp * torch.sigmoid(self.head_tail_frac(h1).squeeze(-1))
        p_ovf_logit = self.head_p_ovf(h1).squeeze(-1)
        p_ovf = torch.sigmoid(p_ovf_logit)
        h_lat = self.head_latent(h1)
        return q_hat, n_bp, n_tail, p_ovf, p_ovf_logit, h_lat

    def forward(
        self,
        raw_res_base: torch.Tensor,
        inflight_self: torch.Tensor,
        link_prop_ms: torch.Tensor,
        link_maxq_ms: torch.Tensor,
        link_tx_ms: torch.Tensor,
        ref_tx_ms: torch.Tensor,
        earliest_eta_ms: torch.Tensor,
        cand_struct: torch.Tensor,
        pair_rel: torch.Tensor,
        cand_mask: torch.Tensor,
        pkt_age_ms: torch.Tensor,
        rem_phys_ms: torch.Tensor,
        *,
        tau_tail_ms: float,
        lam_drop: float,
        beta_mean: float = 1.0,
        beta_tail: float = 10.0,
        tau_scale_ms: float = 100.0,
        delta_vel_cap: float = 0.20,
    ) -> IPAOutput:
        if raw_res_base.ndim != 4 or raw_res_base.shape[-1] != 10:
            raise ValueError("raw_res_base must be [B,K,M,10]")
        b, k, m, _ = raw_res_base.shape
        expected_3 = (b, k, m)
        for tensor, name in (
            (inflight_self, "inflight_self"), (link_prop_ms, "link_prop_ms"),
            (link_maxq_ms, "link_maxq_ms"), (link_tx_ms, "link_tx_ms"),
            (ref_tx_ms, "ref_tx_ms"), (earliest_eta_ms, "earliest_eta_ms")):
            if tensor.shape != expected_3:
                raise ValueError(f"{name} must be [B,K,M]")
        if cand_struct.shape != (b, k, 8):
            raise ValueError("cand_struct must be [B,K,8]")
        if pair_rel.shape != (b, k, k, 4):
            raise ValueError("pair_rel must be [B,K,K,4]")
        if cand_mask.shape != (b, k):
            raise ValueError("cand_mask must be [B,K]")
        if pkt_age_ms.shape != (b,) or rem_phys_ms.shape != (b, k):
            raise ValueError("pkt_age_ms/rem_phys_ms shape mismatch")
        if not cand_mask.bool().any(dim=-1).all():
            raise ValueError("each decision needs a legal action")
        if tau_tail_ms <= 0 or lam_drop < 0:
            raise ValueError("invalid tail/drop scales")
        cm = cand_mask.bool()
        res_mask = raw_res_base[..., 9]
        fixed_work_domain = self.config.implementation_variant == C2_FIXED_VARIANT

        q_hats, w_hats_ms, n_bps, n_tails, p_ovfs, p_ovf_logits, z_list = [], [], [], [], [], [], []
        casc_eta_ms = torch.zeros(b, k, device=raw_res_base.device)
        casc_eta_list = []
        work_denominator_ratio = torch.ones(b, k, m, device=raw_res_base.device)
        for hop in range(m):
            casc_eta_list.append(casc_eta_ms)
            aoi_norm = raw_res_base[:, :, hop, 4]
            q_wait_snap = raw_res_base[:, :, hop, 0].clamp(0.0, 1.0)
            q_res_snap = raw_res_base[:, :, hop, 1].clamp(0.0, 1.0)
            residual_valid = raw_res_base[:, :, hop, 2].clamp(0.0, 1.0)
            if fixed_work_domain:
                # U = B + R_max.  With fixed packet size b_ref this ratio is
                # directly recoverable from the report's ms scale:
                # R_max/B = max(tx_ms, ref_tx_ms) / maxq_ms.
                u_ratio = 1.0 + torch.maximum(
                    link_tx_ms[:, :, hop], ref_tx_ms[:, :, hop]
                ) / link_maxq_ms[:, :, hop].clamp_min(1e-3)
                work_denominator_ratio[:, :, hop] = u_ratio
                q_work = (q_wait_snap + q_res_snap * residual_valid) / u_ratio
                q_tot_snap = q_work
            else:
                u_ratio = torch.ones_like(q_wait_snap)
                q_tot_snap = (q_wait_snap + q_res_snap).clamp(0.0, 1.0)
            dq_clamped = raw_res_base[:, :, hop, 3]
            obs_v = raw_res_base[:, :, hop, 5]
            if fixed_work_domain:
                q_tot_snap = q_tot_snap * obs_v
            delta_casc = aoi_norm + casc_eta_ms / tau_scale_ms
            eta_shift = ((casc_eta_ms - earliest_eta_ms[:, :, hop]) / tau_scale_ms).clamp_min(0.0)
            drain_frac = (
                delta_casc * tau_scale_ms
                / (link_maxq_ms[:, :, hop].clamp_min(1e-3) * u_ratio))
            q_lb = (q_tot_snap - drain_frac).clamp(0.0, 1.0) * obs_v
            vel_step = delta_casc.clamp(0.0, delta_vel_cap)
            self_clue = torch.zeros_like(q_tot_snap) if hop == 0 else inflight_self[:, :, hop]
            q_anchor = (q_tot_snap + vel_step * dq_clamped + self_clue).clamp(0.0, 1.0)
            q_anchor = torch.maximum(q_anchor, q_lb)
            if fixed_work_domain:
                q_anchor = q_anchor * obs_v
                cap_p = gregoire_cap_pressure(q_wait_snap * obs_v)
                local_q_hat = torch.maximum(q_tot_snap, q_lb)
            else:
                q_anchor = q_anchor * obs_v + (1.0 - obs_v) * 0.15
                cap_p = gregoire_cap_pressure(q_anchor)
                local_q_hat = None
            u_m = torch.cat([
                raw_res_base[:, :, hop, :], delta_casc.unsqueeze(-1),
                eta_shift.unsqueeze(-1), q_lb.unsqueeze(-1),
                q_anchor.unsqueeze(-1), self_clue.unsqueeze(-1),
                cap_p.unsqueeze(-1)], dim=-1)
            q_h, n_bp, n_tl, p_ov, p_ov_l, h_lat = self._encode_slot(
                u_m, is_local_hop=(hop == 0), local_q_hat=local_q_hat)
            w_ms = q_h * link_maxq_ms[:, :, hop] * u_ratio
            q_hats.append(q_h)
            w_hats_ms.append(w_ms)
            n_bps.append(n_bp)
            n_tails.append(n_tl)
            p_ovfs.append(p_ov)
            p_ovf_logits.append(p_ov_l)
            z_list.append(torch.cat([
                q_h.unsqueeze(-1), torch.log1p(n_bp).unsqueeze(-1),
                torch.log1p(n_tl).unsqueeze(-1), p_ov.unsqueeze(-1), h_lat], dim=-1))
            casc_eta_ms = casc_eta_ms + res_mask[:, :, hop] * (
                w_ms + link_tx_ms[:, :, hop] + link_prop_ms[:, :, hop])

        w_hats_ms = torch.stack(w_hats_ms, dim=2)
        q_hats = torch.stack(q_hats, dim=2)
        n_bps = torch.stack(n_bps, dim=2)
        n_tails = torch.stack(n_tails, dim=2)
        p_ovfs = torch.stack(p_ovfs, dim=2)
        p_ovf_logits = torch.stack(p_ovf_logits, dim=2)
        casc_etas_ms = torch.stack(casc_eta_list, dim=2)
        z = torch.stack(z_list, dim=2)

        if self.config.detach_ipa_for_policy:
            w_use = w_hats_ms.detach()
            nbp_use = n_bps.detach()
            ntl_use = n_tails.detach()
            pov_use = p_ovfs.detach()
            # z is [q_hat, log1p(n_bp), log1p(n_tail), p_ovf, hidden].
            # The four prediction channels are supervised only through the
            # explicit IPA loss; the shared hidden representation remains in
            # the policy gradient path.
            z = torch.cat((z[..., :4].detach(), z[..., 4:]), dim=-1)
        else:
            w_use, nbp_use, ntl_use, pov_use = w_hats_ms, n_bps, n_tails, p_ovfs

        d_priv = rem_phys_ms + (res_mask * (w_use + link_tx_ms)).sum(dim=2)
        tail_excess = F.softplus(pkt_age_ms.unsqueeze(1) + d_priv - tau_tail_ms, beta=1.0)
        c_priv = beta_mean * d_priv + beta_tail * tail_excess
        if self.config.use_sfm_ipa:
            c_ext_hop = link_tx_ms * (beta_mean * nbp_use + beta_tail * ntl_use) + lam_drop * pov_use
            c_ext = (res_mask * c_ext_hop).sum(dim=2)
        else:
            c_ext = torch.zeros_like(c_priv)
        gamma_ext = F.softplus(self.log_gamma_ext)
        m_hop = F.softplus(self.log_m_hop)
        tau_temp = F.softplus(self.log_tau_temp) + 0.5
        pmc_total = c_priv + gamma_ext * c_ext + m_hop * cand_struct[..., 7]

        v_res = F.silu(self.res_proj(z))
        pool_logits = self.pool_score(v_res).squeeze(-1).masked_fill(res_mask < 0.5, -1e9)
        beta = F.softmax(pool_logits, dim=-1) * (res_mask > 0.5).float()
        r_pool = torch.sum(beta.unsqueeze(-1) * v_res, dim=2)
        e = self.cand_fuse(torch.cat([r_pool, cand_struct], dim=-1))
        if self.config.use_overlap_attn:
            q = self.w_q(e).view(b, k, self.n_heads, self.d_k).transpose(1, 2)
            kt = self.w_k(e).view(b, k, self.n_heads, self.d_k).transpose(1, 2)
            v = self.w_v(e).view(b, k, self.n_heads, self.d_k).transpose(1, 2)
            scores = torch.matmul(q, kt.transpose(-2, -1)) / (self.d_k ** 0.5)
            scores = scores + self.pair_bias_mlp(pair_rel).permute(0, 3, 1, 2)
            scores = scores.masked_fill((~cm).unsqueeze(1).unsqueeze(2), -1e9)
            out = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).contiguous().view(b, k, self.d_h)
            h_cand = self.attn_norm(e + self.w_o(out))
        else:
            h_cand = e
        h_cand = h_cand.masked_fill(~cm.unsqueeze(-1), 0.0)
        delta_res = self.config.res_logit_bound * torch.tanh(
            self.policy_head(h_cand).squeeze(-1))
        inst_logits = (-pmc_total / tau_temp + delta_res).masked_fill(~cm, -1e9)
        c_priv_rem = beta_mean * (
            rem_phys_ms + (res_mask[:, :, 1:] * (w_use[:, :, 1:] + ref_tx_ms[:, :, 1:])).sum(dim=2))
        if self.config.use_sfm_ipa:
            c_ext_rem_hop = (
                ref_tx_ms[:, :, 1:]
                * (beta_mean * nbp_use[:, :, 1:] + beta_tail * ntl_use[:, :, 1:])
                + lam_drop * pov_use[:, :, 1:])
            c_ext_rem = (res_mask[:, :, 1:] * c_ext_rem_hop).sum(dim=2)
        else:
            c_ext_rem = torch.zeros_like(c_priv_rem)
        pmc_remote_ref = (
            c_priv_rem
            + gamma_ext * c_ext_rem
            + m_hop * cand_struct[..., 7])
        base_logits = (-pmc_remote_ref / tau_temp).masked_fill(~cm, -1e9)
        return IPAOutput(inst_logits, base_logits, {
            "q_hat": q_hats, "n_bp": n_bps, "n_tail": n_tails,
            "p_ovf": p_ovfs, "p_ovf_logit": p_ovf_logits,
            "w_hat_ms": w_hats_ms, "casc_eta_ms": casc_etas_ms,
            "work_denominator_ratio": work_denominator_ratio,
            "pmc_total": pmc_total, "pmc_remote_ref": pmc_remote_ref,
            "c_priv": c_priv, "c_ext": c_ext, "c_ext_remote": c_ext_rem,
            "delta_res": delta_res,
        })

    def reconstruct_mirror_execution(
        self,
        output: IPAOutput,
        context: MirrorDecisionContext,
    ) -> MirrorExecution:
        """Reconstruct the exact behaviour logits with current mirror omega.

        The contract stores the observable timing coefficient and detached
        history.  PPO must call this method, not reuse a frozen realised eta,
        so ``logit_omega_mir`` receives its true policy-gradient path.
        """

        inst_logits = output.inst_logits
        base_logits = output.base_logits
        if context.cand_mask.ndim == 1 and inst_logits.ndim == 2:
            if inst_logits.shape[0] != 1:
                raise ValueError("unbatched mirror context needs a single output row")
            inst_logits = inst_logits[0]
            base_logits = base_logits[0]
        return mirror_execution_logits(
            inst_logits,
            base_logits,
            context,
            logit_omega_mir=self.logit_omega_mir,
        )


@dataclass(frozen=True)
class SFMIPAEvent:
    """One eligible point in the S2 finite-buffer fluid trace."""

    t_ms: float
    w_before_bits: float
    w_after_bits: float
    dropped: bool
    final_e2e_ms: float | None
    eligible: bool = True

    def validate(self) -> None:
        for value, name in (
            (self.t_ms, "t_ms"),
            (self.w_before_bits, "w_before_bits"),
            (self.w_after_bits, "w_after_bits"),
        ):
            if not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.w_before_bits < 0 or self.w_after_bits < 0:
            raise ValueError("fluid workload values must be non-negative")
        if self.final_e2e_ms is not None and not isfinite(float(self.final_e2e_ms)):
            raise ValueError("final_e2e_ms must be finite when present")


@dataclass(frozen=True)
class SFMIPARecord:
    event_index: int
    t_ms: float
    n_bp: int
    n_tail: int
    i_ovf: int
    bp_valid: bool
    tail_valid: bool
    overflow_valid: bool
    right_censored: bool
    boundary_event_index: int | None


@dataclass(frozen=True)
class SFMIPAScan:
    """O(N)-built, O(log N)-queried SFM-IPA shadow-price evidence."""

    b_bits: float
    tau_tail_ms: float
    events: tuple[SFMIPAEvent, ...]
    times_ms: tuple[float, ...]
    records: tuple[SFMIPARecord, ...]

    def query(self, t_ms: float) -> SFMIPARecord | None:
        """Return the latest eligible trace point at or before ``t_ms``."""

        t = float(t_ms)
        if not isfinite(t):
            raise ValueError("query time must be finite")
        index = bisect_right(self.times_ms, t) - 1
        return None if index < 0 else self.records[index]

    def query_exact(self, t_ms: float, *, atol_ms: float = 1e-9) -> SFMIPARecord | None:
        record = self.query(t_ms)
        if record is None or abs(record.t_ms - float(t_ms)) > atol_ms:
            return None
        return record


def extract_sfm_ipa_scan(
    link_events: Sequence[SFMIPAEvent],
    b_bits: float,
    tau_tail_ms: float,
) -> SFMIPAScan:
    """Extract source-faithful SFM-IPA labels with validity boundaries.

    Only caller-certified eligible fluid events are scanned.  A normal event is
    counted only when the forward suffix reaches an empty/full/drop boundary;
    otherwise the label is right-censored and invalid.  Tail labels are masked
    independently when the next packet's terminal delay is unknown.
    """

    if not isfinite(float(b_bits)) or b_bits <= 0:
        raise ValueError("b_bits must be finite and > 0")
    if not isfinite(float(tau_tail_ms)) or tau_tail_ms < 0:
        raise ValueError("tau_tail_ms must be finite and >= 0")

    kept: list[SFMIPAEvent] = []
    previous_t = -float("inf")
    for event in link_events:
        event.validate()
        if event.t_ms < previous_t:
            raise ValueError("SFM-IPA events must be time ordered")
        previous_t = event.t_ms
        if event.eligible:
            kept.append(event)
    events = tuple(kept)
    n = len(events)
    if n == 0:
        return SFMIPAScan(float(b_bits), float(tau_tail_ms), events, (), ())

    n_bp = [0] * n
    n_tail = [0] * n
    i_ovf = [0] * n
    bp_valid = [False] * n
    tail_valid = [False] * n
    overflow_valid = [False] * n
    boundary_index: list[int | None] = [None] * n

    for k in range(n - 2, -1, -1):
        nxt = events[k + 1]
        if nxt.w_before_bits <= 1e-9:
            bp_valid[k] = tail_valid[k] = overflow_valid[k] = True
            boundary_index[k] = k + 1
        elif nxt.dropped or nxt.w_after_bits >= b_bits - 1e-9:
            i_ovf[k] = 1
            bp_valid[k] = tail_valid[k] = overflow_valid[k] = True
            boundary_index[k] = k + 1
        else:
            bp_valid[k] = bp_valid[k + 1]
            overflow_valid[k] = overflow_valid[k + 1]
            if bp_valid[k]:
                n_bp[k] = 1 + n_bp[k + 1]
                i_ovf[k] = i_ovf[k + 1]
                boundary_index[k] = boundary_index[k + 1]
            tail_valid[k] = bool(
                bp_valid[k]
                and nxt.final_e2e_ms is not None
                and tail_valid[k + 1]
            )
            if tail_valid[k]:
                n_tail[k] = int(nxt.final_e2e_ms > tau_tail_ms) + n_tail[k + 1]

    records = tuple(
        SFMIPARecord(
            event_index=k,
            t_ms=event.t_ms,
            n_bp=n_bp[k],
            n_tail=n_tail[k],
            i_ovf=i_ovf[k],
            bp_valid=bp_valid[k],
            tail_valid=tail_valid[k],
            overflow_valid=overflow_valid[k],
            right_censored=not bp_valid[k],
            boundary_event_index=boundary_index[k],
        )
        for k, event in enumerate(events)
    )
    return SFMIPAScan(
        float(b_bits),
        float(tau_tail_ms),
        events,
        tuple(event.t_ms for event in events),
        records,
    )


def extract_exact_ipa_labels_for_link(
    link_events: list[tuple[float, float, float, int, float]],
    b_bits: float,
    tau_tail_ms: float,
) -> tuple[list[int], list[int], list[int]]:
    """Return the report's raw SF recurrence without validity promotion.

    This compatibility entry point is source-faithful only.  Production C2
    supervision must use :func:`extract_sfm_ipa_scan`, which reports
    right-censoring and tail validity instead of treating zero as truth.
    """

    if b_bits <= 0 or tau_tail_ms < 0:
        raise ValueError("invalid buffer/tail scale")
    n = len(link_events)
    n_bp, n_tail, i_ovf = [0] * n, [0] * n, [0] * n
    for k in range(n - 2, -1, -1):
        _, _w_bef_next, w_aft_next, drop_next, e2e_next = link_events[k + 1]
        if _w_bef_next <= 1e-9:
            n_bp[k], n_tail[k], i_ovf[k] = 0, 0, 0
        elif drop_next or w_aft_next >= b_bits - 1e-9:
            n_bp[k], n_tail[k], i_ovf[k] = 0, 0, 1
        else:
            n_bp[k] = 1 + n_bp[k + 1]
            n_tail[k] = (1 if e2e_next > tau_tail_ms else 0) + n_tail[k + 1]
            i_ovf[k] = i_ovf[k + 1]
    return n_bp, n_tail, i_ovf


def bounded_inverse_frequency_pos_weight(
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    minimum: float = 1.0,
    maximum: float = 10.0,
) -> torch.Tensor:
    """Compute the frozen-range C2 overflow positive weight."""

    if minimum < 0 or maximum < minimum or not isfinite(maximum):
        raise ValueError("invalid positive-weight bounds")
    mask = valid_mask.bool()
    if target.shape != mask.shape:
        raise ValueError("overflow target/mask shape mismatch")
    selected = target[mask]
    if selected.numel() == 0:
        return torch.tensor(minimum, dtype=target.dtype, device=target.device)
    positives = selected.gt(0).sum().to(selected.dtype)
    negatives = selected.numel() - positives
    ratio = negatives / positives.clamp_min(1.0)
    return ratio.clamp(float(minimum), float(maximum))


def ipa_shadow_loss(
    ipa_preds: Mapping[str, torch.Tensor],
    *,
    q_target: torch.Tensor,
    n_bp_target: torch.Tensor,
    n_tail_target: torch.Tensor,
    overflow_target: torch.Tensor,
    q_valid: torch.Tensor,
    bp_valid: torch.Tensor,
    tail_valid: torch.Tensor,
    overflow_valid: torch.Tensor,
    huber_delta: float = 1.0,
    overflow_pos_weight: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Apply the contract's independently-masked SFM-IPA supervision loss."""

    if huber_delta <= 0 or not isfinite(huber_delta):
        raise ValueError("huber_delta must be finite and > 0")
    required = ("q_hat", "n_bp", "n_tail", "p_ovf_logit")
    missing = [name for name in required if name not in ipa_preds]
    if missing:
        raise ValueError(f"missing IPA predictions: {missing}")

    q_hat = ipa_preds["q_hat"]
    n_bp = ipa_preds["n_bp"]
    n_tail = ipa_preds["n_tail"]
    p_ovf_logit = ipa_preds["p_ovf_logit"]
    tensors = (
        q_hat, n_bp, n_tail, p_ovf_logit, q_target, n_bp_target,
        n_tail_target, overflow_target, q_valid, bp_valid, tail_valid,
        overflow_valid,
    )
    if any(tensor.shape != q_hat.shape for tensor in tensors):
        raise ValueError("IPA predictions/targets/masks must share one shape")

    q_mask = q_valid.bool()
    bp_mask = bp_valid.bool()
    tail_mask = tail_valid.bool()
    ovf_mask = overflow_valid.bool()
    both_counts = bp_mask & tail_mask
    if bool((n_tail_target[both_counts] > n_bp_target[both_counts]).any()):
        raise ValueError("IPA target violates 0 <= n_tail <= n_bp")
    if bool((n_bp_target[bp_mask] < 0).any()) or bool((n_tail_target[tail_mask] < 0).any()):
        raise ValueError("IPA packet counts must be non-negative")

    def masked_huber(prediction: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor) -> tuple[torch.Tensor, int]:
        selected = mask.reshape(-1)
        count = int(selected.sum().item())
        if count == 0:
            return prediction.sum() * 0.0, 0
        return F.huber_loss(
            prediction.reshape(-1)[selected],
            target.reshape(-1)[selected].to(prediction.dtype),
            delta=huber_delta,
            reduction="mean",
        ), count

    q_loss, q_count = masked_huber(q_hat, q_target, q_mask)
    bp_loss, bp_count = masked_huber(torch.log1p(n_bp), torch.log1p(n_bp_target), bp_mask)
    tail_loss, tail_count = masked_huber(
        torch.log1p(n_tail), torch.log1p(n_tail_target), tail_mask)

    ovf_count = int(ovf_mask.sum().item())
    if ovf_count:
        if overflow_pos_weight is None:
            pos_weight = bounded_inverse_frequency_pos_weight(
                overflow_target, ovf_mask)
        else:
            pos_weight = torch.as_tensor(
                overflow_pos_weight, dtype=p_ovf_logit.dtype,
                device=p_ovf_logit.device)
            if pos_weight.ndim == 0:
                pos_weight = pos_weight.clamp(1.0, 10.0)
        ovf_loss = F.binary_cross_entropy_with_logits(
            p_ovf_logit[ovf_mask],
            overflow_target[ovf_mask].to(p_ovf_logit.dtype),
            pos_weight=pos_weight,
            reduction="mean",
        )
    else:
        ovf_loss = p_ovf_logit.sum() * 0.0

    total = q_loss + bp_loss + tail_loss + ovf_loss
    metrics: dict[str, float | int] = {
        "loss": float(total.detach()),
        "q_valid_count": q_count,
        "bp_valid_count": bp_count,
        "tail_valid_count": tail_count,
        "overflow_valid_count": ovf_count,
        "q_loss": float(q_loss.detach()),
        "bp_loss": float(bp_loss.detach()),
        "tail_loss": float(tail_loss.detach()),
        "overflow_loss": float(ovf_loss.detach()),
    }
    return total, metrics


@dataclass
class _MirrorState:
    y: torch.Tensor
    mask: torch.Tensor
    identities: tuple[ResourceKey | None, ...]
    last_time_s: float


class SelfDispatchLedger:
    """Local-only clue populated after a real dispatch is accepted."""

    def __init__(self, window_s: float = 0.05):
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        self.window_s = window_s
        self._events: dict[str, list[tuple[float, float, int, str | None]]] = {}

    def record_commit(
        self,
        resource_id: str,
        bits: float,
        now_s: float,
        *,
        destination: int,
        attempt_id: str | None = None,
    ) -> None:
        """Record an actual committed send, never a candidate choice."""

        if bits < 0:
            raise ValueError("bits must be >= 0")
        if destination < 0:
            raise ValueError("destination must be >= 0")
        events = self._events.setdefault(resource_id, [])
        if attempt_id is not None and any(
                existing_id == attempt_id
                for _t, _b, _destination, existing_id in events):
            return
        events.append((now_s, float(bits), int(destination), attempt_id))

    def current(self, now_s: float, *, destination: int) -> dict[str, float]:
        if destination < 0:
            raise ValueError("destination must be >= 0")
        out = {}
        for rid in list(self._events):
            retained = [
                (t, b, dst, attempt_id)
                for t, b, dst, attempt_id in self._events[rid]
                if now_s - t <= self.window_s
            ]
            if retained:
                self._events[rid] = retained
                matching = [event for event in retained if event[2] == destination]
                if matching:
                    out[rid] = sum(b for _t, b, _dst, _attempt_id in matching)
            else:
                del self._events[rid]
        return out


class IPAPMCMirrorPolicy:
    name = "IPA-PMC-Mirror"

    def __init__(
        self,
        actor: IPAPMCMirrorActor | None = None,
        *,
        feature_config: FeatureConfig = FeatureConfig(),
        tau_tail_ms: float = 400.0,
        lam_drop: float = 2.0,
        deterministic: bool = False,
        seed: int = 0,
    ):
        self.actor = actor or IPAPMCMirrorActor()
        self.actor.eval()
        self.feature_config = feature_config
        self.tau_tail_ms = tau_tail_ms
        self.lam_drop = lam_drop
        self.deterministic = deterministic
        self.generator = torch.Generator().manual_seed(seed)
        self.ledger = SelfDispatchLedger()
        self._mirror: dict[tuple[int, int], _MirrorState] = {}
        self.decision_traces: dict[int, Mapping[str, object]] = {}

    def confirm_commit(
        self,
        resource_id: str,
        bits: float,
        now_s: float,
        *,
        destination: int,
        attempt_id: str | None = None,
    ) -> None:
        """Commit-side callback for a dispatch accepted by the simulator."""

        self.ledger.record_commit(
            resource_id, bits, now_s, destination=destination,
            attempt_id=attempt_id)

    @staticmethod
    def _candidate_resource_key(
        obs: DecisionObservation, candidate_index: int,
    ) -> ResourceKey | None:
        cand = obs.candidates[candidate_index]
        if not cand.corridor:
            return None
        return ResourceKey(
            src_sat=int(obs.satellite),
            direction=cand.direction,
            peer_sat=int(cand.peer),
            generation=int(cand.corridor[0].link.generation),
        )

    @staticmethod
    def _mean_remote_aoi_and_two_hop_prop_ms(
        obs: DecisionObservation,
    ) -> tuple[float, float]:
        remote_aoi_ms: list[float] = []
        two_hop_prop_ms: list[float] = []
        for cand in obs.candidates:
            if len(cand.corridor) >= 2:
                two_hop_prop_ms.append(
                    cand.corridor[1].link.propagation_s * 1000.0)
            for slot in cand.corridor:
                snap = slot.link
                if not snap.local and snap.valid_at(obs.now_s):
                    remote_aoi_ms.append(
                        max(0.0, obs.now_s - snap.observed_at) * 1000.0)
        mean_aoi = (
            sum(remote_aoi_ms) / len(remote_aoi_ms) if remote_aoi_ms else 0.0)
        mean_two_hop = (
            sum(two_hop_prop_ms) / len(two_hop_prop_ms)
            if two_hop_prop_ms else 0.0)
        return mean_aoi, mean_two_hop

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        inflight = self.ledger.current(obs.now_s, destination=obs.destination)
        inputs = build_ipa_inputs(obs, self.feature_config, inflight_self=inflight)
        with torch.no_grad():
            out = self.actor(
                inputs.raw_res_base.unsqueeze(0), inputs.inflight_self.unsqueeze(0),
                inputs.link_prop_ms.unsqueeze(0), inputs.link_maxq_ms.unsqueeze(0),
                inputs.link_tx_ms.unsqueeze(0), inputs.ref_tx_ms.unsqueeze(0),
                inputs.earliest_eta_ms.unsqueeze(0), inputs.cand_struct.unsqueeze(0),
                inputs.pair_rel.unsqueeze(0), inputs.cand_mask.unsqueeze(0),
                inputs.pkt_age_ms.unsqueeze(0), inputs.rem_phys_ms.unsqueeze(0),
                tau_tail_ms=self.tau_tail_ms, lam_drop=self.lam_drop)
        inst = out.inst_logits[0]
        base = out.base_logits[0]
        cm = inputs.cand_mask
        context: MirrorDecisionContext | None = None
        execution: MirrorExecution | None = None
        dt = 0.0
        if self.actor.config.mirror_enabled:
            key = (obs.satellite, obs.destination)
            state = self._mirror.get(key)
            if state is not None and obs.now_s < state.last_time_s:
                raise ValueError("mirror observation time regressed")
            mean_aoi, mean_two_hop = self._mean_remote_aoi_and_two_hop_prop_ms(obs)
            mean_tr = max(20.0, mean_aoi + 2.0 * mean_two_hop)
            beta_eff = 1.0 + 9.0 * float(inputs.cand_struct[:, 3].max())
            dt = 0.0 if state is None else min(
                max((obs.now_s - state.last_time_s) * 1000.0, 0.0), 50.0)
            coeff = mirror_eta_coefficient(mean_tr, beta_eff, dt)
            current_ids = tuple(
                self._candidate_resource_key(obs, i)
                for i in range(len(obs.candidates)))
            same = torch.zeros_like(cm)
            y_prev = torch.zeros_like(base)
            if state is not None:
                previous = {
                    identity: i for i, identity in enumerate(state.identities)
                    if identity is not None and bool(state.mask[i])
                }
                for i, identity in enumerate(current_ids):
                    previous_index = previous.get(identity)
                    if cm[i] and previous_index is not None:
                        same[i] = True
                        y_prev[i] = state.y[previous_index]
            context = MirrorDecisionContext(
                y_prev=y_prev, same=same, cand_mask=cm, eta_coeff=coeff)
            execution = self.actor.reconstruct_mirror_execution(out, context)
            probs = torch.softmax(execution.logits, dim=-1)
            self._mirror[key] = _MirrorState(
                y=execution.y_base.detach().clone(), mask=cm.clone(),
                identities=current_ids, last_time_s=obs.now_s)
        else:
            probs = torch.softmax(inst.masked_fill(~cm, -1e9), dim=-1)
        legal = torch.nonzero(cm, as_tuple=False).flatten()
        if self.deterministic:
            idx = int(legal[int(torch.argmax(probs[legal]).item())].item())
        else:
            idx = int(torch.multinomial(probs, 1, generator=self.generator).item())
        direction = obs.candidates[idx].direction
        self.decision_traces[obs.decision_id] = {
            "observation": obs, "inputs": inputs, "output": out,
            "inst_logits": inst.detach().clone(),
            "base_logits": base.detach().clone(),
            "probabilities": probs.detach().clone(),
            "action_index": idx, "mirror_context": context,
            "mirror_dt_ms": dt,
            "mirror_eta": (
                float(execution.eta[legal[0]].detach())
                if execution is not None else 0.0),
            "implementation_variant": self.actor.config.implementation_variant,
        }
        n_candidates = len(obs.candidates)
        prob_tuple = tuple(float(v) for v in probs[:n_candidates].tolist())
        total = sum(prob_tuple)
        prob_tuple = tuple(v / total for v in prob_tuple)
        return RoutingDecision(
            action_index=idx, direction=direction,
            probabilities=prob_tuple,
            log_probability=float(torch.log(probs[idx].clamp_min(1e-30)).detach()),
            auxiliary={
                "source_faithful": self.actor.config.source_faithful,
                "implementation_variant": self.actor.config.implementation_variant,
                "mirror_enabled": self.actor.config.mirror_enabled,
                "ipa_enabled": self.actor.config.use_sfm_ipa,
            },
        )

    def reconstruct_policy_logits(self, decision_id: int) -> torch.Tensor:
        """Recompute exact C2 executable logits for current-parameter PPO."""

        trace = self.decision_traces[decision_id]
        inputs = trace["inputs"]
        if not isinstance(inputs, IPAInputs):
            raise TypeError("decision trace does not contain IPAInputs")
        out = self.actor(
            inputs.raw_res_base.unsqueeze(0), inputs.inflight_self.unsqueeze(0),
            inputs.link_prop_ms.unsqueeze(0), inputs.link_maxq_ms.unsqueeze(0),
            inputs.link_tx_ms.unsqueeze(0), inputs.ref_tx_ms.unsqueeze(0),
            inputs.earliest_eta_ms.unsqueeze(0), inputs.cand_struct.unsqueeze(0),
            inputs.pair_rel.unsqueeze(0), inputs.cand_mask.unsqueeze(0),
            inputs.pkt_age_ms.unsqueeze(0), inputs.rem_phys_ms.unsqueeze(0),
            tau_tail_ms=self.tau_tail_ms, lam_drop=self.lam_drop)
        context = trace.get("mirror_context")
        if context is None:
            return out.inst_logits[0]
        if not isinstance(context, MirrorDecisionContext):
            raise TypeError("decision trace mirror context has the wrong type")
        return self.actor.reconstruct_mirror_execution(out, context).logits


class AnalyticPMCMirrorPolicy:
    """Clearly labelled zero-training approximation, not the neural candidate."""

    name = "Analytic-PMC-Mirror"

    def __init__(self, *, gamma_ext: float = 1.0, m_hop_ms: float = 5.0,
                 tau_tail_ms: float = 400.0, lam_drop: float = 2.0):
        self.gamma_ext = gamma_ext
        self.m_hop_ms = m_hop_ms
        self.tau_tail_ms = tau_tail_ms
        self.lam_drop = lam_drop

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        scores: list[float] = []
        for cand in obs.candidates:
            private_ms = 0.0
            ext = 0.0
            for slot in cand.corridor:
                snap = slot.link
                q = (
                    float(snap.data_wait_bits or 0.0)
                    + float(snap.current_residual_bits or 0.0)
                ) / max(1.0, float(snap.queue_capacity_bits))
                q = min(max(q, 0.0), 0.999)
                n_bp = q / max(1e-3, 1.0 - q)
                p_ovf = max(0.0, q - 0.95)
                private_ms += (
                    snap.propagation_s * 1000.0
                    + float(snap.current_residual_bits or 0.0) / snap.rate_bps * 1000.0
                    + obs.packet_bits / snap.rate_bps * 1000.0
                )
                ext += (
                    obs.packet_bits / snap.rate_bps * 1000.0 * n_bp
                    + self.lam_drop * p_ovf)
            age_ms = (obs.packet_age_s or 0.0) * 1000.0
            tail = max(0.0, age_ms + private_ms - self.tau_tail_ms)
            cost = private_ms + 10.0 * tail + self.gamma_ext * ext + self.m_hop_ms * max(
                0, cand.remaining_hops - 1)
            scores.append(-cost)
        probs = torch.softmax(torch.tensor(scores, dtype=torch.float32), dim=-1)
        idx = int(torch.argmax(probs).item())
        out = [0.0] * len(scores)
        out[idx] = 1.0
        return RoutingDecision(
            action_index=idx, direction=obs.candidates[idx].direction,
            probabilities=tuple(out), log_probability=0.0,
            auxiliary={"analytic": True, "approximation_version": "C2-PMC-ANALYTIC-v1"},
        )
