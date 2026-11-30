"""C1 PA-MSC-DMD: source-faithful A', B1, B2 and B3 operators.

The reference report (S1) describes four distinct pieces:

* A' - the physical residual/attention encoder shared by all variants;
* B1 - the busy-period externality head and the MSC score;
* B2 - candidate-overlap coupling through the previous legal policy; and
* B3 - the leaky delayed mirror (DMD) state update.

The default configuration executes all four pieces.  The class keeps
mechanism switches, but an ablated run is labelled as such and is not called a
complete DMD run.  A deliberately corrected variant is selected with
``source_faithful=False`` or ``fixed_variant=True``; its differences are
reported in ``aux["variant"]`` and are not silently substituted for the SF
arm.

This module is intentionally self-contained: it consumes the platform's
already-legal C1 tensors and never reads future packet outcomes, remote queues,
or training-only labels.  Training labels enter only through the public
supervision helpers at the bottom of the module.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Hashable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import DecisionObservation, ResourceKey, RoutingDecision
from ..features import (
    FeatureConfig,
    PAMSCDMDInputs,
    build_pa_msc_dmd_inputs,
)


@dataclass(frozen=True)
class PAMSCDMDActorConfig:
    """Configuration for the report actor and its explicitly labelled variants."""

    d_res_in: int = 17
    d_cand_in: int = 8
    d_latent: int = 12
    d_h: int = 48
    mechanism_b: bool = True
    b1_enabled: bool = True
    b2_enabled: bool = True
    b3_enabled: bool = True
    detach_ext_grad: bool = True
    residual_bound: float = 1.0
    workload_upper_bound: float = 1.0
    exploration_floor: float = 0.0
    temperature: float = 1.0
    # Keep the report's SF arm as the default.  These flags select an explicit
    # corrected arm rather than changing the meaning of the SF arm in place.
    source_faithful: bool = True
    fixed_variant: bool = False
    b2_include_diagonal: bool = False
    dt_scale_s: float = 0.1
    dt_cap_norm: float = 10.0

    @property
    def fixed(self) -> bool:
        return bool(self.fixed_variant or not self.source_faithful)

    @property
    def variant_name(self) -> str:
        return "C1-FIX" if self.fixed else "C1-SF"

    def validate(self) -> None:
        if self.d_res_in != 17 or self.d_cand_in != 8 or self.d_latent <= 0 or self.d_h <= 0:
            raise ValueError("invalid PA-MSC-DMD dimensions")
        if self.d_h < 2:
            raise ValueError("d_h must be at least 2")
        for value, name in (
            (self.residual_bound, "residual_bound"),
            (self.workload_upper_bound, "workload_upper_bound"),
            (self.exploration_floor, "exploration_floor"),
            (self.temperature, "temperature"),
            (self.dt_scale_s, "dt_scale_s"),
            (self.dt_cap_norm, "dt_cap_norm"),
        ):
            if not isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.exploration_floor > 1:
            raise ValueError("exploration_floor must be in [0,1]")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.workload_upper_bound <= 0:
            raise ValueError("workload_upper_bound must be > 0")
        if self.dt_scale_s <= 0 or self.dt_cap_norm <= 0:
            raise ValueError("dt_scale_s and dt_cap_norm must be > 0")


@dataclass(frozen=True)
class PAMSCDMDOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    y_next: torch.Tensor | None
    aux: Mapping[str, Any]


@dataclass(frozen=True)
class PAMSCDMDRuntimeContext:
    """PPO/online context with the legal, aligned mirror state."""

    y_prev: torch.Tensor | None = None
    pi_prev: torch.Tensor | None = None
    dt_loc: torch.Tensor | None = None
    legal_mask: torch.Tensor | None = None
    epsilon: float = 0.0
    behaviour_probs: torch.Tensor | None = None
    behaviour_logprob: float | None = None
    resource_keys: tuple[Hashable, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "y_prev": self.y_prev,
            "pi_prev": self.pi_prev,
            "dt_loc": self.dt_loc,
            "legal_mask": self.legal_mask,
            "policy_legal_mask": self.legal_mask,
            "behaviour_epsilon": float(self.epsilon),
            "behaviour_distribution": self.behaviour_probs,
            "behaviour_logprob": self.behaviour_logprob,
            "old_logprob": self.behaviour_logprob,
            "resource_keys": self.resource_keys,
        }


def _finite_tensor(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all().item())


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over legal entries only.

    The report explicitly forbids treating an all-invalid row as a uniform
    distribution.  Such a row returns an all-zero vector; the caller can then
    invoke the shared no-legal-action fallback and record it.
    """

    mask = mask.to(dtype=torch.bool)
    if logits.shape != mask.shape:
        raise ValueError(f"logit/mask shape mismatch: {logits.shape} vs {mask.shape}")
    any_legal = mask.any(dim=dim, keepdim=True)
    safe = torch.where(mask, logits, torch.full_like(logits, float("-inf")))
    row_max = safe.max(dim=dim, keepdim=True).values
    row_max = torch.where(any_legal, row_max, torch.zeros_like(row_max))
    weights = torch.exp(safe - row_max) * mask.to(dtype=logits.dtype)
    denominator = weights.sum(dim=dim, keepdim=True)
    return torch.where(
        any_legal,
        weights / denominator.clamp_min(torch.finfo(weights.dtype).tiny),
        torch.zeros_like(weights),
    )


def _uniform_legal(mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=torch.bool)
    count = mask.sum(dim=-1, keepdim=True)
    return torch.where(
        count > 0,
        mask.to(dtype=torch.float32) / count.clamp_min(1),
        torch.zeros(mask.shape, dtype=torch.float32, device=mask.device),
    )


def _masked_softmax_with_floor(
    logits: torch.Tensor,
    mask: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    if epsilon < 0.0 or epsilon > 1.0:
        raise ValueError("epsilon must be in [0,1]")
    raw = _masked_softmax(logits, mask, dim=-1)
    if epsilon <= 0.0:
        return raw
    return ((1.0 - epsilon) * raw + epsilon * _uniform_legal(mask)).masked_fill(~mask, 0.0)


def _sanitize_pi(pi: torch.Tensor | None, mask: torch.Tensor) -> torch.Tensor:
    """Return a finite, legal, normalized previous policy distribution."""

    mask = mask.to(dtype=torch.bool)
    if pi is None:
        return _uniform_legal(mask).to(dtype=torch.float32)
    if pi.shape != mask.shape:
        raise ValueError(f"pi_prev must have shape {tuple(mask.shape)}, got {tuple(pi.shape)}")
    values = torch.nan_to_num(pi.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    values = values.clamp_min(0.0) * mask.to(dtype=values.dtype)
    total = values.sum(dim=-1, keepdim=True)
    return torch.where(total > 0.0, values / total.clamp_min(1e-12), _uniform_legal(mask))


def _normalise_dt(dt: torch.Tensor | None, batch: int, cap: float, device) -> torch.Tensor:
    if dt is None:
        return torch.zeros((batch,), dtype=torch.float32, device=device)
    if dt.ndim == 0:
        dt = dt.reshape(1).expand(batch)
    if dt.ndim == 2 and dt.shape[1] == 1:
        dt = dt[:, 0]
    if dt.ndim != 1 or dt.shape[0] != batch:
        raise ValueError("dt_loc must be scalar or [B]")
    if not _finite_tensor(dt):
        raise ValueError("dt_loc must be finite")
    return dt.to(dtype=torch.float32, device=device).clamp(min=0.0, max=float(cap))


class PAMscDmdActor(nn.Module):
    """The report actor, with explicit B1/B2/B3 switches and variant labels."""

    def __init__(self, config: PAMSCDMDActorConfig = PAMSCDMDActorConfig()):
        super().__init__()
        config.validate()
        self.config = config
        d_h = config.d_h

        # A' shared physical encoder.  These modules are shared across all
        # candidate/resource slots; no per-slot parameters are created.
        self.res_enc = nn.Sequential(
            nn.Linear(config.d_res_in, d_h),
            nn.SiLU(),
            nn.Linear(d_h, d_h),
            nn.SiLU(),
        )
        self.head_arr_resid = nn.Linear(d_h, 1)
        self.head_psat = nn.Linear(d_h, 1)
        self.head_latent = nn.Linear(d_h, config.d_latent)
        self.res_proj = nn.Linear(2 + config.d_latent, d_h)
        self.pool_score = nn.Linear(d_h, 1)
        self.cand_fuse = nn.Sequential(
            nn.Linear(d_h + config.d_cand_in, d_h),
            nn.LayerNorm(d_h),
        )

        if config.mechanism_b:
            # B1: [h_ext, phi_ext, pkt_work, kappa] -> 24 -> 1.
            self.ext_head = nn.Sequential(
                nn.Linear(d_h + 3, d_h // 2),
                nn.SiLU(),
                nn.Linear(d_h // 2, 1),
            )
            # B2/B3 scorer: [e, MSC, CF, ctx_softmin] -> 48 -> 24 -> 1.
            self.grad_scorer = nn.Sequential(
                nn.Linear(d_h + 3, d_h),
                nn.SiLU(),
                nn.Linear(d_h, d_h // 2),
                nn.SiLU(),
                nn.Linear(d_h // 2, 1),
            )
            self.log_alpha_phys = nn.Parameter(torch.tensor(0.0))
            self.log_alpha_hop = nn.Parameter(torch.tensor(-0.5))
            self.log_alpha_cont = nn.Parameter(torch.tensor(0.0))
            self.log_tau_dmd = nn.Parameter(torch.tensor(0.4))
            self.log_eta_0 = nn.Parameter(torch.tensor(-1.5))
            self.log_theta_aoi = nn.Parameter(torch.tensor(-0.5))
            self.log_theta_kappa = nn.Parameter(torch.tensor(-0.5))
        else:
            # A' only reference arm: 48 -> 52 -> 48 -> 1.
            self.ap_policy_head = nn.Sequential(
                nn.Linear(d_h, 52),
                nn.SiLU(),
                nn.Linear(52, d_h),
                nn.SiLU(),
                nn.Linear(d_h, 1),
            )
            self.log_alpha_phys = nn.Parameter(torch.tensor(0.0))

    def _validate_forward_shapes(
        self,
        res_phys_resid: torch.Tensor,
        cand_ctx: torch.Tensor,
        pair_rel: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[int, int, int]:
        if res_phys_resid.ndim != 4 or res_phys_resid.shape[-1] != 17:
            raise ValueError("res_phys_resid must be [B,K,M,17]")
        b, k, m, _ = res_phys_resid.shape
        if k != 4 or m != 4:
            # The report's tensor contract is K=4, M=4.  Keeping this explicit
            # avoids silently changing the path width in a formal run.
            raise ValueError("PA-MSC-DMD requires K=4 and M=4")
        if cand_ctx.shape != (b, k, 8):
            raise ValueError("cand_ctx must be [B,K,8]")
        if pair_rel.shape != (b, k, k, 5):
            raise ValueError("pair_rel must be [B,K,K,5]")
        if cand_mask.shape != (b, k):
            raise ValueError("cand_mask must be [B,K]")
        if not all(_finite_tensor(v) for v in (res_phys_resid, cand_ctx, pair_rel)):
            raise ValueError("inputs must be finite")
        return b, k, m

    def behavior_probs(
        self,
        logits: torch.Tensor,
        legal_mask: torch.Tensor,
        epsilon: float = 0.0,
    ) -> torch.Tensor:
        """Reconstruct the executed behaviour distribution for PPO diagnostics."""

        return _masked_softmax_with_floor(logits, legal_mask, float(epsilon))

    def reconstruct_log_probability(
        self,
        logits: torch.Tensor,
        legal_mask: torch.Tensor,
        action_index: int,
        epsilon: float = 0.0,
    ) -> torch.Tensor:
        probs = self.behavior_probs(logits, legal_mask, epsilon)
        if probs.ndim != 2:
            raise ValueError("logits must be [B,K]")
        if action_index < 0 or action_index >= probs.shape[1]:
            raise ValueError("action index outside candidate width")
        return torch.log(probs[:, action_index].clamp_min(1e-30))

    def forward(
        self,
        res_phys_resid: torch.Tensor,
        cand_ctx: torch.Tensor,
        pair_rel: torch.Tensor,
        cand_mask: torch.Tensor,
        *,
        y_prev: torch.Tensor | None = None,
        pi_prev: torch.Tensor | None = None,
        dt_loc: torch.Tensor | None = None,
        eps_adm: float = 0.0,
    ) -> PAMSCDMDOutput:
        b, k, _m = self._validate_forward_shapes(
            res_phys_resid, cand_ctx, pair_rel, cand_mask)
        if eps_adm < 0 or eps_adm > 1:
            raise ValueError("eps_adm must be in [0,1]")

        cm = cand_mask.bool()
        # Field 16 is the real resource-slot mask in the contract.  Candidate
        # padding and resource padding are both excluded here; field 9 is the
        # separate observation-valid flag and is never used as res_mask.
        res_mask = res_phys_resid[..., 16].bool() & cm.unsqueeze(-1)
        w_drain_lb = res_phys_resid[..., 0]
        rho_raw = res_phys_resid[..., 4]
        rho_valid = res_phys_resid[..., 5]
        aoi_norm = res_phys_resid[..., 8]
        pkt_work = res_phys_resid[..., 12]
        kappa = res_phys_resid[..., 13]

        # A' - shared residual encoder and masked resource pooling.
        h1 = self.res_enc(res_phys_resid)
        delta_arr = torch.sigmoid(self.head_arr_resid(h1)).squeeze(-1)
        w_casc = torch.clamp(
            w_drain_lb + delta_arr, 0.0,
            float(self.config.workload_upper_bound))
        psat_logit = self.head_psat(h1).squeeze(-1)
        psat = torch.sigmoid(psat_logit)
        h_lat = self.head_latent(h1)
        z = torch.cat([w_casc.unsqueeze(-1), psat.unsqueeze(-1), h_lat], dim=-1)
        v_res = F.silu(self.res_proj(z))
        pool_logits = self.pool_score(v_res).squeeze(-1)
        beta = _masked_softmax(pool_logits, res_mask, dim=-1)
        r_pool = torch.sum(beta.unsqueeze(-1) * v_res, dim=2)
        e_cand = self.cand_fuse(torch.cat([r_pool, cand_ctx], dim=-1))

        common_aux: dict[str, Any] = {
            "variant": self.config.variant_name,
            "source_faithful": not self.config.fixed,
            "mechanism_b": bool(self.config.mechanism_b),
            "b1_enabled": bool(self.config.b1_enabled),
            "b2_enabled": bool(self.config.b2_enabled),
            "b3_enabled": bool(self.config.b3_enabled),
            "resource_mask": res_mask,
            "candidate_mask": cm,
            "pool_weights": beta,
            "w_casc": w_casc,
            "psat_logit": psat_logit,
            "rho_prior_valid": rho_valid,
            "workload_upper_bound": float(self.config.workload_upper_bound),
        }

        if not self.config.mechanism_b:
            logits = self.ap_policy_head(e_cand).squeeze(-1)
            logits = logits - F.softplus(self.log_alpha_phys) * cand_ctx[..., 3]
            policy_probs = _masked_softmax(logits, cm, dim=-1)
            probs = _masked_softmax_with_floor(logits, cm, float(eps_adm))
            aux = dict(common_aux)
            aux.update({
                "policy_probs": policy_probs,
                "fallback": not cm.any(),
                "y_next": None,
            })
            return PAMSCDMDOutput(logits, probs, None, aux)

        # B1: source-faithful proxy and its supervision head.  With
        # detach_ext_grad=True the head still trains, but its input path to the
        # shared A' encoder is cut exactly as documented in the contract.
        if self.config.b1_enabled:
            w_for_ext = w_casc.detach() if self.config.detach_ext_grad else w_casc
            h1_for_ext = h1.detach() if self.config.detach_ext_grad else h1
            if self.config.fixed:
                # FIX: do not mix occupancy (w) with a rate ratio in the same
                # denominator.  The fixed arm uses the observed rate ratio
                # alone; the SF arm below remains byte-for-byte available.
                rho_eff = torch.clamp(rho_raw * rho_valid, 0.0, 0.95)
            else:
                rho_eff = torch.maximum(rho_raw * rho_valid, w_for_ext)
            denom = torch.clamp(1.0 - rho_eff, min=0.05)
            phi_ext = pkt_work * rho_eff / (denom * denom)
            ext_in = torch.cat([
                h1_for_ext,
                phi_ext.unsqueeze(-1),
                pkt_work.unsqueeze(-1),
                kappa.unsqueeze(-1),
            ], dim=-1)
            ext_pred = F.softplus(self.ext_head(ext_in)).squeeze(-1)
        else:
            phi_ext = torch.zeros_like(w_casc)
            ext_pred = torch.zeros_like(w_casc)

        # A'+B1 MSC score.  Keep the report's sum of resource work plus the
        # continuation/hop taxes.  The masks are applied per resource, not by
        # averaging candidate queries.
        msc_sum = (
            torch.sum((w_casc + ext_pred) * res_mask.to(dtype=w_casc.dtype), dim=-1)
            + F.softplus(self.log_alpha_cont) * cand_ctx[..., 1]
            + F.softplus(self.log_alpha_hop) * cand_ctx[..., 4]
        )

        # B2: off-diagonal (or explicitly configured diagonal) overlap coupling.
        safe_pi = _sanitize_pi(pi_prev, cm)
        if self.config.b2_enabled:
            off_diag = (
                torch.ones_like(pair_rel[..., 4])
                if self.config.b2_include_diagonal
                else 1.0 - pair_rel[..., 4]
            )
            time_prox = torch.clamp(1.0 - pair_rel[..., 1], 0.0, 1.0)
            shared_cong = torch.maximum(pair_rel[..., 2], pair_rel[..., 3])
            overlap_mat = (
                pair_rel[..., 0] * time_prox * shared_cong * off_diag
                * cm.unsqueeze(-1).to(pair_rel.dtype)
                * cm.unsqueeze(-2).to(pair_rel.dtype)
            )
            cf_a = torch.bmm(overlap_mat, safe_pi.unsqueeze(-1)).squeeze(-1)
            pairs = cm.unsqueeze(-1) & cm.unsqueeze(-2)
            off_diagonal_pairs = pairs & ~torch.eye(
                k, dtype=torch.bool, device=cm.device).unsqueeze(0)
            pair_total = int(off_diagonal_pairs.sum().item()) // 2
            structural_overlap = int((
                (pair_rel[..., 0] > 1e-12) & off_diagonal_pairs).sum().item()) // 2
            overlap_nonzero = int((
                (overlap_mat > 1e-12) & off_diagonal_pairs).sum().item()) // 2
            cf_nonzero = int(((cf_a > 1e-12) & cm).sum().item())
        else:
            overlap_mat = torch.zeros_like(pair_rel[..., 0])
            cf_a = torch.zeros_like(msc_sum)
            time_prox = torch.zeros_like(pair_rel[..., 1])
            pair_total = structural_overlap = 0
            overlap_nonzero = cf_nonzero = 0

        grad_in = torch.cat([
            e_cand,
            msc_sum.unsqueeze(-1),
            cf_a.unsqueeze(-1),
            cand_ctx[..., 2:3],
        ], dim=-1)
        g_inst = self.grad_scorer(grad_in).squeeze(-1)
        # An ablated head must not leak a hidden scorer into the action path.
        if not self.config.b1_enabled and not self.config.b2_enabled:
            g_inst = torch.zeros_like(g_inst)
        g_inst = torch.where(cm, g_inst, torch.zeros_like(g_inst))

        if self.config.b3_enabled:
            y_aligned = torch.zeros_like(g_inst) if y_prev is None else y_prev
            if y_aligned.shape != g_inst.shape:
                raise ValueError(f"y_prev must have shape {tuple(g_inst.shape)}")
            if not _finite_tensor(y_aligned):
                raise ValueError("y_prev must be finite")
            y_aligned = torch.where(cm, y_aligned.to(dtype=g_inst.dtype), torch.zeros_like(g_inst))
            dt_norm = _normalise_dt(dt_loc, b, self.config.dt_cap_norm, g_inst.device)
            tau_dmd = F.softplus(self.log_tau_dmd).clamp_min(0.1) * 1.5
            decay = torch.exp(-dt_norm.unsqueeze(-1) / tau_dmd)
            res_count = res_mask.to(dtype=g_inst.dtype).sum(dim=-1).clamp_min(1.0)
            aoi_bar = (aoi_norm * res_mask.to(dtype=g_inst.dtype)).sum(dim=-1) / res_count
            kappa_bar = (kappa * res_mask.to(dtype=g_inst.dtype)).sum(dim=-1) / res_count
            eta_t = F.softplus(self.log_eta_0) / (
                1.0
                + F.softplus(self.log_theta_aoi) * aoi_bar
                + F.softplus(self.log_theta_kappa) * kappa_bar
            )
            if self.config.fixed:
                # FIX: time-integrated leaky update.  This is deliberately a
                # separate arm from the report's per-packet eta_t update.
                y_next = decay * y_aligned - (1.0 - decay) * g_inst
            else:
                y_next = decay * y_aligned - eta_t * g_inst
            y_next = torch.where(cm, y_next, torch.zeros_like(y_next))
            same_time_updates = int((dt_norm <= 1e-12).sum().item())
            logits = (
                y_next
                - F.softplus(self.log_alpha_phys) * cand_ctx[..., 3]
                - F.softplus(self.log_alpha_hop) * cand_ctx[..., 4]
            )
            dmd_active = True
        else:
            # Explicit instantaneous score arm.  It is not a DMD state update
            # and must not be labelled as one in logs.
            y_next = None
            logits = (
                -g_inst
                - F.softplus(self.log_alpha_phys) * cand_ctx[..., 3]
                - F.softplus(self.log_alpha_hop) * cand_ctx[..., 4]
            )
            dmd_active = False
            same_time_updates = 0

        logits = logits / float(self.config.temperature)
        logits = logits.masked_fill(~cm, -1e9)
        policy_probs = _masked_softmax(logits, cm, dim=-1)
        probs = _masked_softmax_with_floor(logits, cm, float(eps_adm))
        fallback = not cm.any()
        aux = dict(common_aux)
        aux.update({
            "ext_pred": ext_pred,
            "phi_ext": phi_ext,
            "msc_sum": msc_sum,
            "cf_a": cf_a,
            "g_inst": g_inst,
            "overlap_mat": overlap_mat,
            "b2_pair_total": pair_total,
            "b2_structural_overlap_pair_count": structural_overlap,
            "b2_overlap_nonzero_pair_count": overlap_nonzero,
            "b2_cf_nonzero_candidate_count": cf_nonzero,
            "b2_time_factor": time_prox,
            "pi_prev": safe_pi,
            "y_next": y_next,
            "policy_probs": policy_probs,
            "dmd_active": dmd_active,
            "b3_same_time_update_count": same_time_updates,
            "fallback": fallback,
        })
        return PAMSCDMDOutput(logits, probs, y_next, aux)


@dataclass
class DualState:
    y: torch.Tensor
    pi: torch.Tensor
    mask: torch.Tensor
    identities: tuple[Hashable, ...] | None
    last_time_s: float


def _coerce_resource_key(value: Any) -> Hashable:
    """Convert a ResourceKey/array-like record to a stable hashable tuple."""

    if isinstance(value, ResourceKey):
        return (int(value.src_sat), str(value.direction), int(value.peer_sat), int(value.generation))
    if isinstance(value, torch.Tensor):
        if value.ndim != 1:
            raise ValueError("resource key tensor must be one-dimensional")
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        # numpy arrays and other read-only array-likes are accepted at the
        # boundary; the canonical cache key is always the explicit tuple.
        value = value.tolist()
        if not isinstance(value, (tuple, list)):
            raise TypeError(f"unsupported resource key {value!r}")
    if isinstance(value, (tuple, list)):
        if len(value) != 4:
            raise ValueError("a resource key must contain (src,direction,peer,generation)")
        src, direction, peer, generation = value
        return (int(src), str(direction), int(peer), int(generation))
    raise TypeError(f"unsupported resource key {value!r}")


class DualStateStore:
    """Per-(node,destination) DMD mirror aligned by full ResourceKey."""

    def __init__(self, *, time_scale_s: float = 0.1, dt_cap_norm: float = 10.0):
        if time_scale_s <= 0 or dt_cap_norm <= 0:
            raise ValueError("time_scale_s and dt_cap_norm must be > 0")
        self.time_scale_s = float(time_scale_s)
        self.dt_cap_norm = float(dt_cap_norm)
        self._state: dict[tuple[int, int], DualState] = {}

    def reset(self) -> None:
        self._state.clear()

    def fetch_and_align(
        self,
        satellite: int,
        destination: int,
        cand_mask: torch.Tensor,
        now_s: float,
        identities: torch.Tensor | Sequence[Any] | None = None,
        *,
        resource_keys: torch.Tensor | Sequence[Any] | None = None,
        time_scale_s: float | None = None,
        dt_cap_norm: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current = cand_mask.detach().to(dtype=torch.bool).reshape(-1).cpu()
        keys_source = resource_keys if resource_keys is not None else identities
        keys = None if keys_source is None else tuple(
            _coerce_resource_key(value) for value in keys_source)
        if keys is not None and len(keys) != len(current):
            raise ValueError("resource_keys length must match candidate width")
        state = self._state.get((int(satellite), int(destination)))
        uniform = _uniform_legal(current)
        if state is None:
            return torch.zeros_like(uniform), uniform, torch.tensor(0.0)

        prev_mask = state.mask.to(dtype=torch.bool).cpu()
        if keys is not None and state.identities is not None:
            old = {key: index for index, key in enumerate(state.identities)
                   if index < len(prev_mask) and bool(prev_mask[index])}
            kept = torch.tensor(
                [bool(current[i]) and keys[i] in old for i in range(len(current))],
                dtype=torch.bool,
            )
            matched_old = [old[keys[i]] for i in range(len(current))
                           if bool(kept[i])]
        else:
            kept = prev_mask & current
            matched_old = list(range(len(current)))

        if not bool(kept.any()):
            return torch.zeros_like(uniform), uniform, torch.tensor(0.0)

        y = torch.zeros_like(uniform)
        pi = torch.zeros_like(uniform)
        kept_mean = state.y[torch.tensor(matched_old, dtype=torch.long)].mean()
        for i in range(len(current)):
            if bool(kept[i]):
                old_index = matched_old[sum(1 for j in range(i) if bool(kept[j]))]
                y[i] = state.y[old_index]
                pi[i] = state.pi[old_index]
            elif bool(current[i]):
                # A newly observed neighbour inherits the retained mirror level
                # but has no previous policy mass.
                y[i] = kept_mean
        total = pi.sum()
        if total > 0:
            pi = pi / total
        else:
            pi = uniform
        scale = self.time_scale_s if time_scale_s is None else float(time_scale_s)
        cap = self.dt_cap_norm if dt_cap_norm is None else float(dt_cap_norm)
        dt_norm = max(0.0, float(now_s) - float(state.last_time_s)) / scale
        dt_norm = min(dt_norm, cap)
        return y, pi, torch.tensor(dt_norm, dtype=torch.float32)

    def update(
        self,
        satellite: int,
        destination: int,
        y_next: torch.Tensor,
        probs: torch.Tensor,
        cand_mask: torch.Tensor,
        now_s: float,
        identities: torch.Tensor | Sequence[Any] | None = None,
        *,
        resource_keys: torch.Tensor | Sequence[Any] | None = None,
    ) -> None:
        mask = cand_mask.detach().to(dtype=torch.bool).reshape(-1).cpu().clone()
        keys_source = resource_keys if resource_keys is not None else identities
        keys = None if keys_source is None else tuple(
            _coerce_resource_key(value) for value in keys_source)
        if keys is not None and len(keys) != len(mask):
            raise ValueError("resource_keys length must match candidate width")
        y = y_next.detach().reshape(-1).cpu().to(dtype=torch.float32)
        if y.shape != mask.shape:
            raise ValueError("y_next length must match candidate width")
        pi = probs.detach().reshape(-1).cpu().to(dtype=torch.float32).clamp_min(0.0)
        if pi.shape != mask.shape:
            raise ValueError("probs length must match candidate width")
        pi = pi.masked_fill(~mask, 0.0)
        total = pi.sum()
        pi = pi / total if total > 0 else _uniform_legal(mask)
        self._state[(int(satellite), int(destination))] = DualState(
            y=y.masked_fill(~mask, 0.0),
            pi=pi,
            mask=mask,
            identities=keys,
            last_time_s=float(now_s),
        )


def _resource_keys_for_observation(obs: DecisionObservation) -> tuple[Hashable, ...]:
    """Return one full ResourceKey per model candidate slot.

    ``build_pa_msc_dmd_inputs`` always exposes K=max(4, n_candidates) slots.
    The padded slots need stable, non-matching keys so mirror alignment can
    preserve the model-width contract without ever matching a real resource by
    accident.
    """
    keys: list[Hashable] = []
    for candidate in obs.candidates:
        first = candidate.corridor[0]
        keys.append((
            int(obs.satellite), str(first.direction), int(first.peer),
            int(first.link.generation),
        ))
    width = max(4, len(obs.candidates))
    while len(keys) < width:
        keys.append((int(obs.satellite), "PAD", -1, -1))
    return tuple(keys)


class PAMSCDMDOnlinePolicy:
    """Executable online path with read/forward/sample/log/write ordering."""

    name = "PA-MSC-DMD"

    def __init__(
        self,
        actor: PAMscDmdActor | None = None,
        *,
        feature_config: FeatureConfig = FeatureConfig(),
        deterministic: bool = True,
        seed: int = 0,
    ):
        self.actor = actor or PAMscDmdActor()
        self.actor.eval()
        self.feature_config = feature_config
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.generator = torch.Generator().manual_seed(self.seed)
        self.dual = DualStateStore(
            time_scale_s=self.actor.config.dt_scale_s,
            dt_cap_norm=self.actor.config.dt_cap_norm,
        )
        self.decision_traces: dict[int, Mapping[str, Any]] = {}

    def reset(self) -> None:
        """No controller memory crosses independent rollouts."""

        self.dual.reset()
        self.decision_traces.clear()
        self.generator = torch.Generator().manual_seed(self.seed)

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        inputs = build_pa_msc_dmd_inputs(obs, self.feature_config)
        cm = inputs.cand_mask.bool()
        legal = torch.nonzero(cm, as_tuple=False).flatten()
        if legal.numel() == 0:
            raise ValueError("PA-MSC-DMD has no legal candidate; caller must use the shared fallback")
        keys = _resource_keys_for_observation(obs)
        y, pi, dt = self.dual.fetch_and_align(
            obs.satellite,
            obs.destination,
            cm,
            obs.now_s,
            resource_keys=keys,
            time_scale_s=self.feature_config.time_scale_s,
            dt_cap_norm=self.actor.config.dt_cap_norm,
        )
        with torch.no_grad():
            out = self.actor(
                inputs.res_phys_resid.unsqueeze(0),
                inputs.cand_ctx.unsqueeze(0),
                inputs.pair_rel.unsqueeze(0),
                cm.unsqueeze(0),
                y_prev=None if y is None else y.unsqueeze(0),
                pi_prev=None if pi is None else pi.unsqueeze(0),
                dt_loc=dt.unsqueeze(0),
                eps_adm=0.0,
            )
            policy_probs = out.aux.get("policy_probs")
            if not isinstance(policy_probs, torch.Tensor):
                policy_probs = _masked_softmax(out.logits, cm, dim=-1)
            epsilon = 0.0 if self.deterministic else float(self.actor.config.exploration_floor)
            behaviour_probs = _masked_softmax_with_floor(out.logits[0], cm, epsilon)
        if self.deterministic:
            idx = int(legal[int(torch.argmax(policy_probs[0, legal]).item())].item())
        else:
            idx = int(torch.multinomial(behaviour_probs, 1, generator=self.generator).item())
        logprob = float(torch.log(behaviour_probs[idx].clamp_min(1e-30)).item())

        # Write the next mirror state only after the action has been selected.
        # The caller remains responsible for committing the actual action in the
        # kernel; no future service event is read here.
        self.dual.update(
            obs.satellite,
            obs.destination,
            out.y_next[0] if out.y_next is not None else torch.zeros_like(policy_probs[0]),
            policy_probs[0],
            cm,
            obs.now_s,
            resource_keys=keys,
        )

        # The public decision vector contains only the actual candidate slots;
        # padded K=4 entries are never exposed as actions.
        n_candidates = len(obs.candidates)
        raw_tuple = tuple(float(v) for v in policy_probs[0, :n_candidates].tolist())
        total = sum(raw_tuple)
        prob_tuple = tuple(v / total for v in raw_tuple) if total > 0 else raw_tuple
        context = PAMSCDMDRuntimeContext(
            y_prev=y,
            pi_prev=pi,
            dt_loc=dt,
            legal_mask=cm,
            epsilon=epsilon,
            behaviour_probs=behaviour_probs,
            behaviour_logprob=logprob,
            resource_keys=keys,
        )
        self.decision_traces[obs.decision_id] = {
            "observation": obs,
            "inputs": inputs,
            "resource_keys": keys,
            "y_prev": y,
            "pi_prev": pi,
            "dt_loc": dt,
            "policy_legal_mask": cm,
            "policy_probs": policy_probs[0].detach().cpu(),
            "behaviour_distribution": behaviour_probs.detach().cpu(),
            "behaviour_epsilon": epsilon,
            "behaviour_logprob": logprob,
            "old_logprob": logprob,
            "context": context,
            "probabilities": torch.tensor(prob_tuple),
            "output": out,
        }
        direction = obs.candidates[idx].direction
        return RoutingDecision(
            action_index=idx,
            direction=direction,
            probabilities=prob_tuple,
            log_probability=logprob,
            auxiliary={
                "source_faithful": not self.actor.config.fixed,
                "variant": self.actor.config.variant_name,
                "mechanism_b": self.actor.config.mechanism_b,
                "b1_enabled": self.actor.config.b1_enabled,
                "b2_enabled": self.actor.config.b2_enabled,
                "b3_enabled": self.actor.config.b3_enabled,
                "fallback": not bool(cm.any()),
            },
        )


# ---------------------------------------------------------------------------
# Training-only busy-period and resource supervision helpers


@dataclass(frozen=True)
class BusyPeriodExternalityTarget:
    value: float | None
    valid: bool
    reason: str | None
    busy_end_s: float | None
    censor: bool
    overflow: float
    proxy_type: str


def busy_period_externality_target(
    *,
    packet_bits: float,
    rate_bps: float,
    query_time_s: float,
    busy_end_s: float | None,
    query_work_bits: float,
    bits_ref: float,
    time_scale_s: float = 0.1,
    horizon_s: float | None = None,
    overflow: float = 0.0,
    overflow_coefficient: float | None = None,
    continuous_rate: bool = True,
    priority_unchanged: bool = True,
    finite_insertion_does_not_change_busy_period: bool = False,
) -> BusyPeriodExternalityTarget:
    """Compute the contract's busy-period proxy with explicit validity.

    The formula is the one stated in the implementation contract:

    ``(b/(C*t_scale)) * max(0, C*(t_idle-T)-W_true(T))/L_ref
       + c_overflow * overflow``

    The overflow coefficient and finite-insertion condition are caller-owned
    because the S1 image is truncated.  A caller that cannot certify them must
    keep the target invalid rather than silently turning a fixed-arrival proxy
    into an exact finite-packet counterfactual.
    """

    if not all(isfinite(float(v)) and float(v) > 0 for v in (
            packet_bits, rate_bps, bits_ref, time_scale_s)):
        raise ValueError("packet/rate/reference/time scales must be finite and > 0")
    if not isfinite(float(query_time_s)) or float(query_time_s) < 0:
        raise ValueError("query_time_s must be finite and >= 0")
    if not isfinite(float(query_work_bits)) or float(query_work_bits) < 0:
        raise ValueError("query_work_bits must be finite and >= 0")
    if not isfinite(float(overflow)) or float(overflow) < 0:
        raise ValueError("overflow must be finite and >= 0")
    if overflow_coefficient is not None and (
            not isfinite(float(overflow_coefficient)) or float(overflow_coefficient) < 0):
        raise ValueError("overflow_coefficient must be finite and >= 0 when supplied")
    if horizon_s is not None and (not isfinite(float(horizon_s)) or float(horizon_s) < 0):
        raise ValueError("horizon_s must be finite and >= 0")

    reason = None
    if busy_end_s is None:
        return BusyPeriodExternalityTarget(
            None, False, "busy_end_missing", None, True, float(overflow),
            "fixed_arrival_busy_period_proxy")
    if not isfinite(float(busy_end_s)):
        return BusyPeriodExternalityTarget(
            None, False, "busy_end_nonfinite", None, True, float(overflow),
            "fixed_arrival_busy_period_proxy")
    busy_end = float(busy_end_s)
    if busy_end + 1e-12 < float(query_time_s):
        reason = "busy_end_before_query"
    elif horizon_s is not None and busy_end > float(query_time_s) + float(horizon_s) + 1e-12:
        reason = "right_censored"
    elif float(overflow) > 0.0 and overflow_coefficient is None:
        reason = "overflow_coefficient_open"
    elif not continuous_rate:
        reason = "noncontinuous_rate"
    elif not priority_unchanged:
        reason = "priority_changed"
    elif not finite_insertion_does_not_change_busy_period:
        reason = "busy_period_not_certified"
    if reason is not None:
        return BusyPeriodExternalityTarget(
            None, False, reason, busy_end, True, float(overflow),
            "fixed_arrival_busy_period_proxy")

    idle_work = max(0.0, float(rate_bps) * (busy_end - float(query_time_s))
                    - float(query_work_bits))
    coefficient = 0.0 if overflow_coefficient is None else float(overflow_coefficient)
    value = (
        (float(packet_bits) / (float(rate_bps) * float(time_scale_s)))
        * idle_work / float(bits_ref)
        + coefficient * float(overflow)
    )
    return BusyPeriodExternalityTarget(
        value=float(value), valid=True, reason=None, busy_end_s=busy_end,
        censor=False, overflow=float(overflow),
        proxy_type="fixed_arrival_busy_period_proxy",
    )


@dataclass(frozen=True)
class PAMSCDMDResourceLoss:
    total: torch.Tensor
    workload: torch.Tensor
    saturation: torch.Tensor
    externality: torch.Tensor
    coverage: float
    valid_count: int
    workload_valid_count: int
    saturation_valid_count: int
    externality_valid_count: int


def c1_resource_supervision_loss(
    workload: torch.Tensor,
    saturation_logit: torch.Tensor,
    externality: torch.Tensor,
    *,
    workload_target: torch.Tensor | None = None,
    saturation_target: torch.Tensor | None = None,
    externality_target: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    workload_valid_mask: torch.Tensor | None = None,
    saturation_valid_mask: torch.Tensor | None = None,
    externality_valid_mask: torch.Tensor | None = None,
    workload_weight: float = 1.0,
    saturation_weight: float = 0.5,
    externality_weight: float = 1.0,
) -> PAMSCDMDResourceLoss:
    """Masked resource-level C1 auxiliary loss.

    The contract gives workload, saturation and externality heads independent
    validity masks.  ``valid_mask`` is a convenience fallback, but each head can
    override it.  An empty head mask contributes a differentiable zero instead
    of silently treating a missing label as a factual zero.  The mask is
    expected to carry the upstream ``(decision, action, scenario, resource,
    query_time)`` identity; this function deliberately does not invent those
    identities.
    """

    if workload.shape != saturation_logit.shape or workload.shape != externality.shape:
        raise ValueError("C1 prediction tensors must have identical shape")
    if valid_mask is None:
        base = torch.ones_like(workload, dtype=torch.bool)
    else:
        base = valid_mask.to(dtype=torch.bool)
        if base.shape != workload.shape:
            raise ValueError("valid_mask must match C1 prediction shape")

    def _head_mask(value: torch.Tensor | None) -> torch.Tensor:
        if value is None:
            return base
        mask = value.to(dtype=torch.bool)
        if mask.shape != workload.shape:
            raise ValueError("head validity mask must match C1 prediction shape")
        return mask

    weights = (
        float(workload_weight),
        float(saturation_weight),
        float(externality_weight),
    )
    if any(not isfinite(value) or value < 0.0 for value in weights):
        raise ValueError("C1 supervision weights must be finite and >= 0")

    def _valid_target(
        target: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if target is None:
            return None, torch.zeros_like(mask, dtype=torch.bool)
        if target.shape != workload.shape:
            raise ValueError("target shape must match prediction shape")
        return target, mask & torch.isfinite(target)

    work_mask = _head_mask(workload_valid_mask)
    sat_mask = _head_mask(saturation_valid_mask)
    ext_mask = _head_mask(externality_valid_mask)
    workload_target, work_mask = _valid_target(workload_target, work_mask)
    saturation_target, sat_mask = _valid_target(saturation_target, sat_mask)
    externality_target, ext_mask = _valid_target(externality_target, ext_mask)
    if saturation_target is not None and sat_mask.any():
        selected = saturation_target[sat_mask]
        if not torch.logical_or(selected == 0.0, selected == 1.0).all():
            raise ValueError("valid C1 saturation targets must be binary")
    zero = workload.sum() * 0.0

    def _smooth(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        count = mask.sum()
        if int(count.item()) == 0:
            return zero
        selected = F.smooth_l1_loss(pred[mask], target[mask], reduction="sum")
        return selected / count.clamp_min(1)

    work_loss = zero
    if workload_target is not None:
        work_loss = _smooth(workload, workload_target, work_mask)
    sat_loss = zero
    if saturation_target is not None:
        count = sat_mask.sum()
        if int(count.item()) > 0:
            bce = F.binary_cross_entropy_with_logits(
                saturation_logit[sat_mask],
                saturation_target.to(dtype=saturation_logit.dtype)[sat_mask],
                reduction="sum",
            )
            sat_loss = bce / count.clamp_min(1)
    ext_loss = zero
    if externality_target is not None:
        ext_loss = _smooth(externality, externality_target, ext_mask)
    total = (
        float(workload_weight) * work_loss
        + float(saturation_weight) * sat_loss
        + float(externality_weight) * ext_loss
    )
    valid_count = int((work_mask | sat_mask | ext_mask).sum().item())
    coverage = float(valid_count) / float(max(1, workload.numel()))
    return PAMSCDMDResourceLoss(
        total=total, workload=work_loss, saturation=sat_loss,
        externality=ext_loss, coverage=coverage, valid_count=valid_count,
        workload_valid_count=int(work_mask.sum().item()),
        saturation_valid_count=int(sat_mask.sum().item()),
        externality_valid_count=int(ext_mask.sum().item()),
    )


class AnalyticMSCDMDPolicy:
    """Zero-parameter same-information diagnostic baseline (not a candidate)."""

    name = "Analytic-MSC-DMD"

    def __init__(self, *, feature_config: FeatureConfig = FeatureConfig()):
        self.feature_config = feature_config
        self.dual = DualStateStore(time_scale_s=feature_config.time_scale_s)

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        scores = []
        for cand in obs.candidates:
            cost = 0.0
            for slot in cand.corridor:
                snap = slot.link
                wait = float(snap.data_wait_bits or 0.0) / snap.rate_bps
                residual = float(snap.current_residual_bits or 0.0) / snap.rate_bps
                cost += (snap.propagation_s + wait + residual
                         + obs.packet_bits / snap.rate_bps)
            cost += 0.05 * max(0, cand.remaining_hops - 1)
            scores.append(-cost / self.feature_config.time_scale_s)
        mask = torch.ones(len(scores), dtype=torch.bool)
        keys = _resource_keys_for_observation(obs)
        y, _pi, _dt = self.dual.fetch_and_align(
            obs.satellite, obs.destination, mask, obs.now_s,
            resource_keys=keys,
            time_scale_s=self.feature_config.time_scale_s,
        )
        scores_tensor = torch.tensor(scores, dtype=torch.float32)
        y_next = (0.5 * y - 0.1 * scores_tensor) if y is not None else -0.1 * scores_tensor
        probs_tensor = _masked_softmax(y_next, mask)
        if y is not None:
            scores = [float(y_next[i]) for i in range(len(scores))]
        self.dual.update(
            obs.satellite, obs.destination, y_next, probs_tensor, mask, obs.now_s,
            resource_keys=keys,
        )
        idx = max(range(len(scores)), key=lambda i: (scores[i], -i))
        probs = [0.0] * len(scores)
        probs[idx] = 1.0
        return RoutingDecision(
            action_index=idx, direction=obs.candidates[idx].direction,
            probabilities=tuple(probs), log_probability=0.0,
            auxiliary={"analytic": True, "mirror_state_was_present": y is not None},
        )
