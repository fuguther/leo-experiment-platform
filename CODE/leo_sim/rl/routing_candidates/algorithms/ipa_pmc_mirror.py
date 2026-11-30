"""C2: IPA-PMC-Mirror, based on the supplied 47-page report reference code.

The main path keeps the report's sequential cascaded-ETA rollout, bounded
SFM-IPA heads, explicit PMC composition, overlap attention residual policy,
packet-invariant slow remote base, and fast-two-component delayed mirror.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import DecisionObservation, RoutingDecision
from ..features import FeatureConfig, IPAInputs, build_ipa_inputs


def _direction_id(direction: str | None) -> int:
    return {"N": 1, "S": 2, "E": 3, "W": 4}.get(direction or "", 0)


def gregoire_cap_pressure(
    q_norm: torch.Tensor, c_inf_ratio: float = 2.5, m: int = 4
) -> torch.Tensor:
    q = q_norm.clamp(0.0, 1.0)
    lin_term = q / c_inf_ratio
    nonlin_term = (2.0 - 1.0 / c_inf_ratio) * (q.pow(m) / (1.0 + q.pow(m - 1)))
    return torch.clamp(lin_term + nonlin_term, 0.0, 1.0)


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

    def validate(self) -> None:
        if self.d_res_in != 16 or self.d_cand != 8 or self.d_pair != 4:
            raise ValueError("IPA report input widths must be 16/8/4")
        if self.d_h % self.n_heads:
            raise ValueError("d_h must be divisible by n_heads")
        if self.res_logit_bound < 0 or not isfinite(self.res_logit_bound):
            raise ValueError("res_logit_bound must be finite and >= 0")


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

    def _encode_slot(self, u_m: torch.Tensor, is_local_hop: bool):
        h1 = self.res_encoder(u_m)
        q_lb = u_m[..., 12].clamp(0.0, 1.0)
        q_anchor = u_m[..., 13].clamp(0.0, 1.0)
        if is_local_hop:
            q_hat = (u_m[..., 0] + u_m[..., 1]).clamp(0.0, 1.0)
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

        q_hats, w_hats_ms, n_bps, n_tails, p_ovfs, p_ovf_logits, z_list = [], [], [], [], [], [], []
        casc_eta_ms = torch.zeros(b, k, device=raw_res_base.device)
        casc_eta_list = []
        for hop in range(m):
            casc_eta_list.append(casc_eta_ms)
            aoi_norm = raw_res_base[:, :, hop, 4]
            q_tot_snap = (raw_res_base[:, :, hop, 0] + raw_res_base[:, :, hop, 1]).clamp(0.0, 1.0)
            dq_clamped = raw_res_base[:, :, hop, 3]
            obs_v = raw_res_base[:, :, hop, 5]
            delta_casc = aoi_norm + casc_eta_ms / tau_scale_ms
            eta_shift = ((casc_eta_ms - earliest_eta_ms[:, :, hop]) / tau_scale_ms).clamp_min(0.0)
            drain_frac = (delta_casc * tau_scale_ms) / link_maxq_ms[:, :, hop].clamp_min(1e-3)
            q_lb = (q_tot_snap - drain_frac).clamp(0.0, 1.0) * obs_v
            vel_step = delta_casc.clamp(0.0, delta_vel_cap)
            self_clue = torch.zeros_like(q_tot_snap) if hop == 0 else inflight_self[:, :, hop]
            q_anchor = (q_tot_snap + vel_step * dq_clamped + self_clue).clamp(0.0, 1.0)
            q_anchor = torch.maximum(q_anchor, q_lb) * obs_v + (1.0 - obs_v) * 0.15
            cap_p = gregoire_cap_pressure(q_anchor)
            u_m = torch.cat([
                raw_res_base[:, :, hop, :], delta_casc.unsqueeze(-1),
                eta_shift.unsqueeze(-1), q_lb.unsqueeze(-1),
                q_anchor.unsqueeze(-1), self_clue.unsqueeze(-1),
                cap_p.unsqueeze(-1)], dim=-1)
            q_h, n_bp, n_tl, p_ov, p_ov_l, h_lat = self._encode_slot(
                u_m, is_local_hop=(hop == 0))
            w_ms = q_h * link_maxq_ms[:, :, hop]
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
        delta_res = self.config.res_logit_bound * torch.tanh(
            self.policy_head(h_cand).squeeze(-1))
        inst_logits = (-pmc_total / tau_temp + delta_res).masked_fill(~cm, -1e9)
        c_priv_rem = beta_mean * (
            rem_phys_ms + (res_mask[:, :, 1:] * (w_use[:, :, 1:] + ref_tx_ms[:, :, 1:])).sum(dim=2))
        c_ext_rem_hop = (
            ref_tx_ms[:, :, 1:] * (beta_mean * nbp_use[:, :, 1:] + beta_tail * ntl_use[:, :, 1:])
            + lam_drop * pov_use[:, :, 1:])
        pmc_remote_ref = (
            c_priv_rem
            + gamma_ext * (res_mask[:, :, 1:] * c_ext_rem_hop).sum(dim=2)
            + m_hop * cand_struct[..., 7])
        base_logits = (-pmc_remote_ref / tau_temp).masked_fill(~cm, -1e9)
        return IPAOutput(inst_logits, base_logits, {
            "q_hat": q_hats, "n_bp": n_bps, "n_tail": n_tails,
            "p_ovf_logit": p_ovf_logits, "casc_eta_ms": casc_etas_ms,
            "pmc_total": pmc_total, "c_priv": c_priv, "c_ext": c_ext,
        })


def extract_exact_ipa_labels_for_link(
    link_events: list[tuple[float, float, float, int, float]],
    b_bits: float,
    tau_tail_ms: float,
) -> tuple[list[int], list[int], list[int]]:
    """O(N) reverse scan from the supplied report.

    Each event is ``(t, W_before, W_after, is_drop, final_pkt_e2e_ms)``.
    Empty and full/drop boundaries reset the local busy-period attribution.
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


@dataclass
class _MirrorState:
    y: torch.Tensor
    mask: torch.Tensor
    identities: torch.Tensor
    last_time_s: float


class SelfDispatchLedger:
    """Local-only unreflected dispatch clue; no new inter-satellite message."""

    def __init__(self, window_s: float = 0.05):
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        self.window_s = window_s
        self._events: dict[str, list[tuple[float, float]]] = {}

    def record(self, resource_id: str, bits: float, now_s: float) -> None:
        if bits < 0:
            raise ValueError("bits must be >= 0")
        self._events.setdefault(resource_id, []).append((now_s, float(bits)))

    def current(self, now_s: float) -> dict[str, float]:
        out = {}
        for rid, events in self._events.items():
            kept = [(t, b) for t, b in events if now_s - t <= self.window_s]
            self._events[rid] = kept
            out[rid] = sum(b for _t, b in kept)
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

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        inflight = self.ledger.current(obs.now_s)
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
        if self.actor.config.mirror_enabled:
            key = (obs.satellite, obs.destination)
            state = self._mirror.get(key)
            remote_aoi = (inputs.raw_res_base[..., 4] * 1000.0)[inputs.raw_res_base[..., 9] > 0.5]
            mean_tr = max(20.0, float(remote_aoi.mean()) if remote_aoi.numel() else 20.0)
            mean_tr += 2.0 * float(inputs.cand_struct[:, 0].mean()) * 2.0
            beta_eff = 1.0 + 9.0 * float(inputs.cand_struct[:, 3].max())
            omega = float(torch.sigmoid(self.actor.logit_omega_mir.detach()))
            eta = 0.0
            if state is None:
                y_base = base
                previous_mask = cm
                dt = 0.0
            else:
                dt = min(max((obs.now_s - state.last_time_s) * 1000.0, 0.0), 50.0)
                eta = min(1.0, max(
                    0.0, omega * (pi / 2.0) / (mean_tr * (1.0 + beta_eff)) * dt))
                current_ids = torch.tensor([
                    (_direction_id(c.direction), int(c.peer),
                     int(c.corridor[0].link.generation))
                    for c in obs.candidates], dtype=torch.float32)
                same = state.mask & cm & (state.identities == current_ids).all(dim=-1)
                y_base = torch.where(same, (1.0 - eta) * state.y + eta * base, base)
                previous_mask = cm
                previous_ids = current_ids
            exec_logits = (y_base + (inst - base)).masked_fill(~cm, -1e9)
            probs = torch.softmax(exec_logits, dim=-1)
            if state is None:
                previous_ids = torch.tensor([
                    (_direction_id(c.direction), int(c.peer),
                     int(c.corridor[0].link.generation))
                    for c in obs.candidates], dtype=torch.float32)
            self._mirror[key] = _MirrorState(
                y=y_base.detach().clone(), mask=previous_mask.bool().clone(),
                identities=previous_ids.detach().clone(), last_time_s=obs.now_s)
        else:
            probs = torch.softmax(inst.masked_fill(~cm, -1e9), dim=-1)
        legal = torch.nonzero(cm, as_tuple=False).flatten()
        if self.deterministic:
            idx = int(legal[int(torch.argmax(probs[legal]).item())].item())
        else:
            idx = int(torch.multinomial(probs, 1, generator=self.generator).item())
        direction = obs.candidates[idx].direction
        self.ledger.record(obs.candidates[idx].resource_id, obs.packet_bits, obs.now_s)
        self.decision_traces[obs.decision_id] = {
            "observation": obs, "inputs": inputs, "output": out,
            "inst_logits": inst.detach().clone(),
            "base_logits": base.detach().clone(),
            "probabilities": probs.detach().clone(),
            "mirror_dt_ms": dt if self.actor.config.mirror_enabled else 0.0,
            "mirror_eta": eta if self.actor.config.mirror_enabled else 0.0,
        }
        n_candidates = len(obs.candidates)
        prob_tuple = tuple(float(v) for v in probs[:n_candidates].tolist())
        total = sum(prob_tuple)
        prob_tuple = tuple(v / total for v in prob_tuple)
        return RoutingDecision(
            action_index=idx, direction=direction,
            probabilities=prob_tuple,
            log_probability=float(torch.log(probs[idx].clamp_min(1e-30))),
            auxiliary={
                "source_faithful": self.actor.config.source_faithful,
                "mirror_enabled": self.actor.config.mirror_enabled,
                "ipa_enabled": self.actor.config.use_sfm_ipa,
            },
        )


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
