"""C1: PA-MSC-DMD, source-faithful implementation of the first report.

The forward path preserves the report's A' inputs, B1 busy-period externality
head, B2 candidate-overlap coupling, and B3 leaky delayed mirror state.  The
engineering switches are explicit; the default configuration keeps all three
on.  A separated corrected variant can change a mechanism without relabeling
the source-faithful result.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import DecisionObservation, RoutingDecision
from ..features import (
    FeatureConfig, PAMSCDMDInputs, build_pa_msc_dmd_inputs,
)


@dataclass(frozen=True)
class PAMSCDMDActorConfig:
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
    exploration_floor: float = 0.0
    temperature: float = 1.0
    source_faithful: bool = True

    def validate(self) -> None:
        if self.d_res_in != 17 or self.d_cand_in != 8 or self.d_latent <= 0 or self.d_h <= 0:
            raise ValueError("invalid PA-MSC-DMD dimensions")
        if any(not isfinite(v) or v < 0 for v in (
                self.residual_bound, self.exploration_floor, self.temperature)):
            raise ValueError("invalid PA-MSC-DMD scalars")
        if self.exploration_floor > 1:
            raise ValueError("exploration_floor must be in [0,1]")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")


@dataclass(frozen=True)
class PAMSCDMDOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    y_next: torch.Tensor | None
    aux: Mapping[str, torch.Tensor]


class PAMscDmdActor(nn.Module):
    """Online Actor from the first report, with explicit mechanism switches."""

    def __init__(self, config: PAMSCDMDActorConfig = PAMSCDMDActorConfig()):
        super().__init__()
        config.validate()
        self.config = config
        d_h = config.d_h
        self.res_enc = nn.Sequential(
            nn.Linear(config.d_res_in, d_h), nn.SiLU(),
            nn.Linear(d_h, d_h), nn.SiLU(),
        )
        self.head_arr_resid = nn.Linear(d_h, 1)
        self.head_psat = nn.Linear(d_h, 1)
        self.head_latent = nn.Linear(d_h, config.d_latent)
        d_res_rep = 2 + config.d_latent
        self.res_proj = nn.Linear(d_res_rep, d_h)
        self.pool_score = nn.Linear(d_h, 1)
        self.cand_fuse = nn.Sequential(
            nn.Linear(d_h + config.d_cand_in, d_h), nn.LayerNorm(d_h))
        if config.mechanism_b:
            self.ext_head = nn.Sequential(
                nn.Linear(d_h + 3, d_h // 2), nn.SiLU(),
                nn.Linear(d_h // 2, 1))
            self.grad_scorer = nn.Sequential(
                nn.Linear(d_h + 3, d_h), nn.SiLU(),
                nn.Linear(d_h, d_h // 2), nn.SiLU(),
                nn.Linear(d_h // 2, 1))
            self.log_alpha_phys = nn.Parameter(torch.tensor(0.0))
            self.log_alpha_hop = nn.Parameter(torch.tensor(-0.5))
            self.log_alpha_cont = nn.Parameter(torch.tensor(0.0))
            self.log_tau_dmd = nn.Parameter(torch.tensor(0.4))
            self.log_eta_0 = nn.Parameter(torch.tensor(-1.5))
            self.log_theta_aoi = nn.Parameter(torch.tensor(-0.5))
            self.log_theta_kappa = nn.Parameter(torch.tensor(-0.5))
        else:
            self.ap_policy_head = nn.Sequential(
                nn.Linear(d_h, 52), nn.SiLU(),
                nn.Linear(52, d_h), nn.SiLU(),
                nn.Linear(d_h, 1))
            self.log_alpha_phys = nn.Parameter(torch.tensor(0.0))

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
        if res_phys_resid.ndim != 4 or res_phys_resid.shape[-1] != 17:
            raise ValueError("res_phys_resid must be [B,K,M,17]")
        b, k, m, _ = res_phys_resid.shape
        if cand_ctx.shape != (b, k, 8):
            raise ValueError("cand_ctx must be [B,K,8]")
        if pair_rel.shape != (b, k, k, 5):
            raise ValueError("pair_rel must be [B,K,K,5]")
        if cand_mask.shape != (b, k):
            raise ValueError("cand_mask must be [B,K]")
        if not cand_mask.bool().any(dim=-1).all():
            raise ValueError("each decision needs at least one legal candidate")
        if not all(torch.isfinite(v).all() for v in (
                res_phys_resid, cand_ctx, pair_rel)):
            raise ValueError("inputs must be finite")
        if eps_adm < 0 or eps_adm > 1:
            raise ValueError("eps_adm must be in [0,1]")

        cm = cand_mask.bool()
        res_mask = res_phys_resid[..., 16].bool() & cm.unsqueeze(-1)
        w_drain_lb = res_phys_resid[..., 0]
        rho_raw = res_phys_resid[..., 4]
        rho_valid = res_phys_resid[..., 5]
        aoi_norm = res_phys_resid[..., 8]
        pkt_work = res_phys_resid[..., 12]
        kappa = res_phys_resid[..., 13]

        h1 = self.res_enc(res_phys_resid)
        delta_arr = torch.sigmoid(self.head_arr_resid(h1)).squeeze(-1)
        w_casc = torch.clamp(w_drain_lb + delta_arr, 0.0, 1.0)
        psat_logit = self.head_psat(h1).squeeze(-1)
        psat = torch.sigmoid(psat_logit)
        h_lat = self.head_latent(h1)
        z = torch.cat([w_casc.unsqueeze(-1), psat.unsqueeze(-1), h_lat], dim=-1)
        v_res = F.silu(self.res_proj(z))
        pool_logits = self.pool_score(v_res).squeeze(-1).masked_fill(~res_mask, -1e9)
        beta = F.softmax(pool_logits, dim=-1) * res_mask.float()
        r_pool = torch.sum(beta.unsqueeze(-1) * v_res, dim=2)
        e_cand = self.cand_fuse(torch.cat([r_pool, cand_ctx], dim=-1))

        if not self.config.mechanism_b:
            logits = self.ap_policy_head(e_cand).squeeze(-1)
            logits = logits - F.softplus(self.log_alpha_phys) * cand_ctx[..., 3]
            logits = logits.masked_fill(~cm, -1e9)
            probs = _masked_softmax_with_floor(logits, cm, eps_adm)
            aux = {"w_casc": w_casc, "psat_logit": psat_logit,
                   "mechanism_b": torch.zeros_like(logits)}
            return PAMSCDMDOutput(logits, probs, None, aux)

        if self.config.b1_enabled:
            w_for_ext = w_casc.detach() if self.config.detach_ext_grad else w_casc
            h1_for_ext = h1.detach() if self.config.detach_ext_grad else h1
            rho_eff = torch.maximum(rho_raw * rho_valid, w_for_ext)
            denom = torch.clamp(1.0 - torch.clamp(rho_eff, max=0.95), min=0.05)
            phi_ext = pkt_work * rho_eff / (denom * denom)
            ext_in = torch.cat([
                h1_for_ext, phi_ext.unsqueeze(-1), pkt_work.unsqueeze(-1),
                kappa.unsqueeze(-1)], dim=-1)
            ext_pred = F.softplus(self.ext_head(ext_in)).squeeze(-1)
        else:
            phi_ext = torch.zeros_like(w_casc)
            ext_pred = torch.zeros_like(w_casc)

        msc_sum = (
            torch.sum((w_casc + ext_pred) * res_mask.float(), dim=-1)
            + F.softplus(self.log_alpha_cont) * cand_ctx[..., 1]
            + F.softplus(self.log_alpha_hop) * cand_ctx[..., 4]
        )

        if pi_prev is None:
            pi_prev = cm.float() / cm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        if self.config.b2_enabled:
            off_diag = 1.0 - pair_rel[..., 4]
            time_prox = torch.clamp(1.0 - pair_rel[..., 1], 0.0, 1.0)
            shared_cong = torch.maximum(pair_rel[..., 2], pair_rel[..., 3])
            overlap_mat = pair_rel[..., 0] * time_prox * shared_cong * off_diag
            cf_a = torch.bmm(overlap_mat, pi_prev.unsqueeze(-1)).squeeze(-1)
        else:
            overlap_mat = torch.zeros_like(pair_rel[..., 0])
            cf_a = torch.zeros_like(msc_sum)

        grad_in = torch.cat([
            e_cand, msc_sum.unsqueeze(-1), cf_a.unsqueeze(-1),
            cand_ctx[..., 2:3]], dim=-1)
        g_inst = self.grad_scorer(grad_in).squeeze(-1)
        if not self.config.b1_enabled and not self.config.b2_enabled:
            g_inst = torch.zeros_like(g_inst)

        if self.config.b3_enabled:
            if y_prev is None:
                y_prev = torch.zeros_like(g_inst)
            if dt_loc is None:
                dt_loc = torch.full((b,), 0.1, device=g_inst.device)
            tau_dmd = F.softplus(self.log_tau_dmd).clamp_min(0.1) * 1.5
            rho_mem = torch.exp(-dt_loc.unsqueeze(-1) / tau_dmd)
            res_cnt = res_mask.float().sum(dim=-1).clamp_min(1.0)
            aoi_bar = (aoi_norm * res_mask.float()).sum(dim=-1) / res_cnt
            kappa_bar = (kappa * res_mask.float()).sum(dim=-1) / res_cnt
            eta_t = F.softplus(self.log_eta_0) / (
                1.0 + F.softplus(self.log_theta_aoi) * aoi_bar
                + F.softplus(self.log_theta_kappa) * kappa_bar)
            y_next = rho_mem * y_prev - eta_t * g_inst
            logits = (
                y_next
                - F.softplus(self.log_alpha_phys) * cand_ctx[..., 3]
                - F.softplus(self.log_alpha_hop) * cand_ctx[..., 4])
        else:
            y_next = None
            logits = (-(msc_sum + cf_a)
                      - F.softplus(self.log_alpha_phys) * cand_ctx[..., 3]
                      - F.softplus(self.log_alpha_hop) * cand_ctx[..., 4])
        logits = logits / self.config.temperature
        logits = logits.masked_fill(~cm, -1e9)
        probs = _masked_softmax_with_floor(logits, cm, eps_adm)
        aux = {
            "w_casc": w_casc, "psat_logit": psat_logit,
            "ext_pred": ext_pred, "phi_ext": phi_ext,
            "msc_sum": msc_sum, "cf_a": cf_a, "g_inst": g_inst,
            "overlap_mat": overlap_mat,
        }
        return PAMSCDMDOutput(logits, probs, y_next, aux)


def _masked_softmax_with_floor(
    logits: torch.Tensor, mask: torch.Tensor, eps: float
) -> torch.Tensor:
    probs = torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
    if eps > 0:
        uniform = mask.float() / mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs = (1.0 - eps) * probs + eps * uniform
    return probs.masked_fill(~mask, 0.0)


@dataclass
class DualState:
    y: torch.Tensor
    pi: torch.Tensor
    mask: torch.Tensor
    identities: torch.Tensor | None
    last_time_s: float


class DualStateStore:
    """Topology-safe per-(satellite,destination) mirror state."""

    def __init__(self):
        self._state: dict[tuple[int, int], DualState] = {}

    def fetch_and_align(
        self, satellite: int, destination: int, cand_mask: torch.Tensor,
        now_s: float, identities: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        key = (satellite, destination)
        current = cand_mask.bool().reshape(-1)
        state = self._state.get(key)
        if state is None:
            return None, None, torch.tensor(0.0)
        prev = state.mask
        if identities is not None and state.identities is not None:
            same = np.zeros(len(current), dtype=bool)
            old = {tuple(value): i for i, value in enumerate(
                state.identities.detach().cpu().numpy()) if bool(prev[i])}
            for i, value in enumerate(identities.detach().cpu().numpy()):
                same[i] = bool(current[i]) and tuple(value) in old
            kept = torch.from_numpy(same)
        else:
            kept = prev & current
        y = torch.zeros_like(current, dtype=torch.float32)
        if kept.any():
            kept_mean = state.y[kept].mean()
            y[kept] = state.y[kept]
            new = current & ~prev
            if new.any():
                y[new] = kept_mean
            dt = max(0.0, now_s - state.last_time_s)
            pi = torch.zeros_like(y)
            pi[kept] = state.pi[kept]
            pi = pi / pi.sum().clamp_min(1e-12)
            return y, pi, torch.tensor(dt)
        return torch.zeros_like(current, dtype=torch.float32), None, torch.tensor(0.0)

    def update(
        self, satellite: int, destination: int, y_next: torch.Tensor,
        probs: torch.Tensor, cand_mask: torch.Tensor, now_s: float,
        identities: torch.Tensor | None = None,
    ) -> None:
        mask = cand_mask.bool().clone()
        pi = probs.detach().clone()
        pi = pi.masked_fill(~mask, 0.0)
        total = pi.sum()
        if total > 0:
            pi = pi / total
        else:
            pi = mask.float() / mask.float().sum().clamp_min(1.0)
        self._state[(satellite, destination)] = DualState(
            y=y_next.detach().clone(), pi=pi, mask=mask,
            identities=identities,
            last_time_s=float(now_s))


class PAMSCDMDOnlinePolicy:
    name = "PA-MSC-DMD"

    def __init__(
        self,
        actor: PAMscDmdActor | None = None,
        *,
        feature_config: FeatureConfig = FeatureConfig(),
        deterministic: bool = False,
        seed: int = 0,
    ):
        self.actor = actor or PAMscDmdActor()
        self.actor.eval()
        self.feature_config = feature_config
        self.deterministic = deterministic
        self.generator = torch.Generator().manual_seed(seed)
        self.dual = DualStateStore()
        self.decision_traces: dict[int, Mapping[str, object]] = {}

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        inputs = build_pa_msc_dmd_inputs(obs, self.feature_config)
        cm = inputs.cand_mask
        identity_values = torch.tensor([
            ({"N": 1, "S": 2, "E": 3, "W": 4}.get(c.direction, 0),
             int(c.peer), int(c.corridor[0].link.generation))
            for c in obs.candidates], dtype=torch.float32)
        y, pi, dt = self.dual.fetch_and_align(
            obs.satellite, obs.destination, cm, obs.now_s, identity_values)
        with torch.no_grad():
            out = self.actor(
                inputs.res_phys_resid.unsqueeze(0),
                inputs.cand_ctx.unsqueeze(0),
                inputs.pair_rel.unsqueeze(0),
                cm.unsqueeze(0),
                y_prev=None if y is None else y.unsqueeze(0),
                pi_prev=None if pi is None else pi.unsqueeze(0),
                dt_loc=dt.unsqueeze(0),
                eps_adm=0.0 if self.deterministic else self.actor.config.exploration_floor,
            )
        probs = out.probs[0]
        legal = torch.nonzero(cm, as_tuple=False).flatten()
        if self.deterministic:
            local = int(torch.argmax(probs[legal]).item())
            idx = int(legal[local].item())
        else:
            idx = int(torch.multinomial(probs, 1, generator=self.generator).item())
        if out.y_next is not None:
            self.dual.update(
                obs.satellite, obs.destination, out.y_next[0], probs, cm,
                obs.now_s, identity_values)
        n_candidates = len(obs.candidates)
        prob_tuple = tuple(float(v) for v in probs[:n_candidates].tolist())
        total = sum(prob_tuple)
        prob_tuple = tuple(v / total for v in prob_tuple)
        self.decision_traces[obs.decision_id] = {
            "observation": obs, "inputs": inputs,
            "y_prev": None if y is None else y.detach().clone(),
            "pi_prev": None if pi is None else pi.detach().clone(),
            "dt_loc": dt.detach().clone(),
            "probabilities": torch.tensor(prob_tuple), "output": out,
        }
        direction = obs.candidates[idx].direction
        return RoutingDecision(
            action_index=idx, direction=direction, probabilities=prob_tuple,
            log_probability=float(torch.log(probs[idx].clamp_min(1e-30))),
            auxiliary={"source_faithful": True, "mechanism_b": self.actor.config.mechanism_b},
        )


class AnalyticMSCDMDPolicy:
    """Zero-parameter same-information diagnostic baseline (not a candidate)."""

    name = "Analytic-MSC-DMD"

    def __init__(self, *, feature_config: FeatureConfig = FeatureConfig()):
        self.feature_config = feature_config
        self.dual = DualStateStore()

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
        y, _pi, dt = self.dual.fetch_and_align(
            obs.satellite, obs.destination, mask, obs.now_s)
        scores_tensor = torch.tensor(scores, dtype=torch.float32)
        y_next = (0.5 * y - 0.1 * scores_tensor) if y is not None else -0.1 * scores_tensor
        probs_tensor = torch.softmax(y_next, dim=-1)
        if y is not None:
            scores = [float(y_next[i]) for i in range(len(scores))]
        self.dual.update(
            obs.satellite, obs.destination, y_next, probs_tensor, mask, obs.now_s)
        idx = max(range(len(scores)), key=lambda i: (scores[i], -i))
        probs = [0.0] * len(scores)
        probs[idx] = 1.0
        return RoutingDecision(
            action_index=idx, direction=obs.candidates[idx].direction,
            probabilities=tuple(probs), log_probability=0.0,
            auxiliary={"analytic": True, "mirror_state_was_present": y is not None},
        )
