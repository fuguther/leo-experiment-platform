"""C4: AETHER-RL action-evidence and team-value implementation.

Online execution contains only the action-conditioned evidence encoder, gate,
Q/externality/uncertainty heads.  The central critic and counterfactual targets
are separate training-only objects and never enter the deployment checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import DecisionObservation, RoutingDecision, TokenKind
from ..features import TokenBatch, build_evidence_tokens, tokens_to_batch


ACTIONS = ("deliver", "N", "S", "E", "W")
_KIND_ORDER = (TokenKind.CONTACT, TokenKind.SERVICE, TokenKind.PACKET,
               TokenKind.CONTROL, TokenKind.MEMORY)
_RAW_WIDTH = {
    TokenKind.CONTACT: 32,
    TokenKind.SERVICE: 24,
    TokenKind.PACKET: 16,
    TokenKind.CONTROL: 20,
    TokenKind.MEMORY: 16,
}


@dataclass(frozen=True)
class AETHERConfig:
    hidden_dim: int = 96
    latent_tokens: int = 16
    max_tokens: int = 32
    n_heads: int = 2
    gate_threshold: float = 0.5
    rho_uncertainty: float = 0.5
    externality_coef: float = 1.0
    gate_enabled: bool = True
    temperature: float = 1.0
    window: int = 0
    source_faithful: bool = True

    def validate(self) -> None:
        if self.hidden_dim <= 0 or self.latent_tokens <= 0 or self.max_tokens <= 0:
            raise ValueError("AETHER dimensions must be positive")
        if self.hidden_dim % self.n_heads:
            raise ValueError("hidden_dim must be divisible by n_heads")
        if not 0 <= self.gate_threshold <= 1:
            raise ValueError("gate_threshold must be in [0,1]")
        if any(not isfinite(v) or v < 0 for v in (
                self.rho_uncertainty, self.externality_coef, self.temperature)):
            raise ValueError("rho/externality/temperature must be finite and non-negative")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")


@dataclass(frozen=True)
class AETHEROutput:
    q: torch.Tensor
    externality: torch.Tensor
    logvar: torch.Tensor
    uncertainty: torch.Tensor
    u_full: torch.Tensor
    u_gated: torch.Tensor
    u_gated_soft: torch.Tensor
    gate_prob: torch.Tensor
    gate_mask: torch.Tensor
    mandatory: torch.Tensor
    token_mask: torch.Tensor
    legal_mask: torch.Tensor


class AETHERActor(nn.Module):
    """Action-conditioned Perceiver-style encoder from the AETHER spec."""

    def __init__(self, config: AETHERConfig = AETHERConfig()):
        super().__init__()
        config.validate()
        self.config = config
        d = config.hidden_dim
        self.kind_embeddings = nn.Embedding(len(_KIND_ORDER), d)
        self.kind_projections = nn.ModuleDict({
            kind.value: nn.Linear(_RAW_WIDTH[kind], d) for kind in _KIND_ORDER
        })
        # Four normalized time quantities × four frequencies × sin/cos.
        self.time_encoder = nn.Sequential(
            nn.Linear(32, d), nn.SiLU(), nn.Linear(d, d))
        self.action_embedding = nn.Embedding(len(ACTIONS), d)
        self.film = nn.Linear(d, 2 * d)
        self.base_latents = nn.Parameter(torch.randn(config.latent_tokens, d) * 0.02)
        self.latent_norm = nn.LayerNorm(d)
        self.token_norm = nn.LayerNorm(d)
        self.token_q_proj = nn.Linear(d, d)
        self.token_k_proj = nn.Linear(d, d)
        self.token_v_proj = nn.Linear(d, d)
        self.token_o_proj = nn.Linear(d, d)
        self.token_norm = nn.LayerNorm(d)
        self.token_ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)
        self.ffn1 = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.self_attn = nn.MultiheadAttention(d, config.n_heads, batch_first=True)
        self.self_ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.action_query = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3))
        self.gate = nn.Sequential(
            nn.Linear(3 * d + 3, d), nn.SiLU(), nn.Linear(d, 1))
        self.direction_pair = nn.Parameter(torch.zeros(config.n_heads, 5, 5))
        self.hop_pair = nn.Parameter(torch.zeros(config.n_heads, 5, 5))
        self.freshness_scale = nn.Parameter(torch.zeros(config.n_heads))
        # Parameter-free model registration: no central critic is present here.

    def _token_encoding(self, batch: TokenBatch) -> torch.Tensor:
        values = batch.values
        if values.ndim == 2:
            values = values.unsqueeze(0)
            kinds = batch.kinds.unsqueeze(0)
            token_mask = batch.mask.unsqueeze(0)
            ages = batch.ages.unsqueeze(0)
            valid_remaining = batch.valid_remaining.unsqueeze(0)
            costs = batch.costs.unsqueeze(0)
        else:
            kinds = batch.kinds
            token_mask = batch.mask
            ages = batch.ages
            valid_remaining = batch.valid_remaining
            costs = batch.costs
        if values.shape[-1] != 32:
            raise ValueError("token values must have width 32")
        b, m, _ = values.shape
        encoded = torch.zeros(b, m, self.config.hidden_dim, device=values.device)
        for idx, kind in enumerate(_KIND_ORDER):
            mask = kinds == idx
            if not mask.any():
                continue
            width = _RAW_WIDTH[kind]
            projected = self.kind_projections[kind.value](values[..., :width])
            projected = projected + self.kind_embeddings(torch.full_like(kinds, idx))
            encoded = torch.where(mask.unsqueeze(-1), projected, encoded)
        # Contract ADAPTED time projection: age, TTL/contact remaining,
        # service cost, and tail slack, each at four fixed frequencies.
        quantities = torch.stack((
            ages, valid_remaining, costs,
            torch.clamp(ages - valid_remaining, min=0.0),
        ), dim=-1).unsqueeze(-1)
        frequencies = torch.tensor(
            [1.0, 2.0, 4.0, 8.0], device=encoded.device,
            dtype=encoded.dtype).view(1, 1, 1, 4)
        phases = quantities * frequencies
        time_features = torch.cat((torch.sin(phases), torch.cos(phases)),
                                  dim=-1).reshape(b, m, 32)
        encoded = encoded + self.time_encoder(time_features)
        return encoded.masked_fill(~token_mask.unsqueeze(-1), 0.0)

    def _relation_bias(self, batch: TokenBatch) -> torch.Tensor:
        direction_ids = batch.direction_ids.unsqueeze(0) if batch.direction_ids.ndim == 1 else batch.direction_ids
        hops = batch.hops.unsqueeze(0) if batch.hops.ndim == 1 else batch.hops
        ages = batch.ages.unsqueeze(0) if batch.ages.ndim == 1 else batch.ages
        d_pair = torch.stack([
            self.direction_pair[h, direction_ids[:, :, None], direction_ids[:, None, :]]
            for h in range(self.config.n_heads)], dim=1)
        hop_bin = hops.clamp(0, 4)
        h_pair = torch.stack([
            self.hop_pair[h, hop_bin[:, :, None], hop_bin[:, None, :]]
            for h in range(self.config.n_heads)], dim=1)
        freshness = -torch.abs(ages[:, :, None] - ages[:, None, :])
        return d_pair + h_pair + self.freshness_scale[None, :, None, None] * freshness.unsqueeze(1)

    def _decode_actions(
        self,
        encoded: torch.Tensor,
        token_mask_by_action: torch.Tensor,
        legal_mask: torch.Tensor,
        relation_bias: torch.Tensor,
        soft_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, m, d = encoded.shape
        heads = self.config.n_heads
        head_dim = d // heads
        if legal_mask.shape != (b, len(ACTIONS)):
            raise ValueError("legal_mask must be [B,5]")
        if token_mask_by_action.shape != (b, len(ACTIONS), m):
            raise ValueError("token_mask_by_action must be [B,5,M]")
        if not legal_mask.bool().any(dim=-1).all():
            raise ValueError("each decision needs a legal action")
        if not token_mask_by_action.bool().any(dim=-1).all():
            raise ValueError("every action needs at least one admitted token")

        # Token self-attention: this is where the spec's B_{k,l} graph bias is
        # applied.  Each action may remove a different optional token set.
        tq = self.token_q_proj(encoded).view(b, m, heads, head_dim).permute(0, 2, 1, 3)
        tk = self.token_k_proj(encoded).view(b, m, heads, head_dim).permute(0, 2, 1, 3)
        tv = self.token_v_proj(encoded).view(b, m, heads, head_dim).permute(0, 2, 1, 3)
        token_scores = torch.matmul(tq, tk.transpose(-2, -1)) / (head_dim ** 0.5)
        token_scores = token_scores.unsqueeze(1) + relation_bias.unsqueeze(1)
        token_scores = token_scores.masked_fill(
            ~token_mask_by_action[:, :, None, None, :], -1e9)
        token_ctx = torch.matmul(torch.softmax(token_scores, dim=-1), tv.unsqueeze(1))
        # [B,A,H,M,Dh] -> [B,A,M,D]
        token_ctx = token_ctx.permute(0, 1, 3, 2, 4).reshape(b, len(ACTIONS), m, d)
        token_ctx = self.token_norm(encoded.unsqueeze(1) + self.token_o_proj(token_ctx))
        token_ctx = token_ctx + self.token_ffn(token_ctx)

        action_ids = torch.arange(len(ACTIONS), device=encoded.device)
        action_vec = self.action_embedding(action_ids).unsqueeze(0).expand(b, -1, -1)
        gamma, beta = self.film(action_vec).chunk(2, dim=-1)
        z = (gamma.unsqueeze(2) * self.base_latents.to(encoded.device).unsqueeze(0).unsqueeze(1)
             + beta.unsqueeze(2))
        q = self.q_proj(z).view(
            b, len(ACTIONS), self.config.latent_tokens, heads, head_dim).permute(0, 1, 3, 2, 4)
        k = self.k_proj(token_ctx).view(
            b, len(ACTIONS), m, heads, head_dim).permute(0, 1, 3, 2, 4)
        v = self.v_proj(token_ctx).view(
            b, len(ACTIONS), m, heads, head_dim).permute(0, 1, 3, 2, 4)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
        if soft_gate is not None:
            if soft_gate.shape != token_mask_by_action.shape:
                raise ValueError("soft_gate must match action/token mask shape")
            gate_log = torch.where(
                soft_gate > 0,
                torch.log(soft_gate.clamp_min(1e-30)),
                torch.full_like(soft_gate, -1e9))
            gate_log = gate_log.masked_fill(~token_mask_by_action, 0.0)
            scores = scores + gate_log[:, :, None, None, :]
        scores = scores.masked_fill(
            ~token_mask_by_action[:, :, None, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).permute(0, 1, 3, 2, 4).reshape(
            b, len(ACTIONS), self.config.latent_tokens, d)
        z = self.latent_norm(z + self.o_proj(out))
        z = z + self.ffn1(z)
        flat = z.reshape(b * len(ACTIONS), self.config.latent_tokens, d)
        self_flat, _ = self.self_attn(flat, flat, flat, need_weights=False)
        z = (flat + self_flat).reshape(b, len(ACTIONS), self.config.latent_tokens, d)
        z = z + self.self_ffn(z)
        action_q = self.action_query(action_vec).unsqueeze(2)
        q2 = action_q.view(b, len(ACTIONS), 1, heads, head_dim).permute(0, 1, 3, 2, 4)
        k2 = z.view(b, len(ACTIONS), self.config.latent_tokens, heads, head_dim).permute(0, 1, 3, 2, 4)
        v2 = z.view(b, len(ACTIONS), self.config.latent_tokens, heads, head_dim).permute(0, 1, 3, 2, 4)
        a_scores = torch.matmul(q2, k2.transpose(-2, -1)) / (head_dim ** 0.5)
        a_out = torch.matmul(torch.softmax(a_scores, dim=-1), v2).reshape(b, len(ACTIONS), d)
        h_a = a_out + action_vec
        q_value, ext, logvar = self.head(h_a).unbind(-1)
        return h_a, q_value, ext, logvar.clamp(-8.0, 4.0)

    def forward(self, batch: TokenBatch, legal_mask: torch.Tensor) -> AETHEROutput:
        if not isinstance(batch, TokenBatch):
            raise TypeError("batch must be a TokenBatch")
        values = batch.values.unsqueeze(0) if batch.values.ndim == 2 else batch.values
        kinds = batch.kinds.unsqueeze(0) if batch.kinds.ndim == 1 else batch.kinds
        mask = batch.mask.unsqueeze(0) if batch.mask.ndim == 1 else batch.mask
        mandatory = batch.mandatory.unsqueeze(0) if batch.mandatory.ndim == 1 else batch.mandatory
        direction_ids = batch.direction_ids.unsqueeze(0) if batch.direction_ids.ndim == 1 else batch.direction_ids
        hops = batch.hops.unsqueeze(0) if batch.hops.ndim == 1 else batch.hops
        versions = batch.versions.unsqueeze(0) if batch.versions.ndim == 1 else batch.versions
        ages = batch.ages.unsqueeze(0) if batch.ages.ndim == 1 else batch.ages
        costs = batch.costs.unsqueeze(0) if batch.costs.ndim == 1 else batch.costs
        valid_remaining = batch.valid_remaining.unsqueeze(0) if batch.valid_remaining.ndim == 1 else batch.valid_remaining
        normal_batch = TokenBatch(
            values=values, kinds=kinds, mask=mask, mandatory=mandatory,
            direction_ids=direction_ids, hops=hops, versions=versions,
            ages=ages, costs=costs, valid_remaining=valid_remaining,
            token_ids=batch.token_ids)
        if legal_mask.ndim == 1:
            legal_mask = legal_mask.unsqueeze(0)
        legal_mask = legal_mask.bool()
        encoded = self._token_encoding(normal_batch)
        relation_bias = self._relation_bias(normal_batch)
        full_token_mask = mask.unsqueeze(1).expand(-1, len(ACTIONS), -1)
        h_full, q_full, ext_full, logvar_full = self._decode_actions(
            encoded, full_token_mask, legal_mask, relation_bias)
        sigma_full = torch.exp(0.5 * logvar_full)
        u_full = (q_full + self.config.externality_coef * ext_full
                  - self.config.rho_uncertainty * sigma_full)

        token_state = encoded.unsqueeze(1).expand(-1, len(ACTIONS), -1, -1)
        type_state = self.kind_embeddings(kinds).unsqueeze(1).expand(
            -1, len(ACTIONS), -1, -1)
        gate_inputs = torch.cat((
            h_full.unsqueeze(2).expand(-1, -1, encoded.shape[1], -1),
            token_state, type_state,
            ages.unsqueeze(1).unsqueeze(-1).expand(-1, len(ACTIONS), -1, 1),
            costs.unsqueeze(1).unsqueeze(-1).expand(-1, len(ACTIONS), -1, 1),
            valid_remaining.unsqueeze(1).unsqueeze(-1).expand(-1, len(ACTIONS), -1, 1)), dim=-1)
        gate_prob = torch.sigmoid(self.gate(gate_inputs).squeeze(-1))
        hard = gate_prob >= self.config.gate_threshold
        if self.config.gate_enabled:
            gate_mask = (hard | mandatory.unsqueeze(1)) & mask.unsqueeze(1)
        else:
            gate_mask = mask.unsqueeze(1).expand(-1, len(ACTIONS), -1).clone()
        # Keep the forward values hard (0/1) while exposing the gate logits to
        # backward through the straight-through weight `hard + g - stopgrad(g)`.
        gate_weight = gate_mask.float() + gate_prob - gate_prob.detach()
        h_gated, q_gated, ext_gated, logvar_gated = self._decode_actions(
            encoded, full_token_mask, legal_mask, relation_bias,
            soft_gate=gate_weight)
        optional_soft = torch.where(
            mandatory.unsqueeze(1), torch.ones_like(gate_prob), gate_prob)
        optional_soft = optional_soft.masked_fill(~mask.unsqueeze(1), 0.0)
        _, q_soft, ext_soft, logvar_soft = self._decode_actions(
            encoded, full_token_mask, legal_mask, relation_bias,
            soft_gate=optional_soft)
        del h_full, h_gated
        sigma_gated = torch.exp(0.5 * logvar_gated)
        u_gated = (q_gated + self.config.externality_coef * ext_gated
                   - self.config.rho_uncertainty * sigma_gated)
        sigma_soft = torch.exp(0.5 * logvar_soft)
        u_soft = (q_soft + self.config.externality_coef * ext_soft
                  - self.config.rho_uncertainty * sigma_soft)
        u_full = u_full.masked_fill(~legal_mask, -1e9)
        u_gated = u_gated.masked_fill(~legal_mask, -1e9)
        u_soft = u_soft.masked_fill(~legal_mask, -1e9)
        return AETHEROutput(
            q=q_full, externality=ext_full, logvar=logvar_full,
            uncertainty=sigma_full, u_full=u_full, u_gated=u_gated,
            u_gated_soft=u_soft, gate_prob=gate_prob, gate_mask=gate_mask,
            mandatory=mandatory, token_mask=mask, legal_mask=legal_mask)


def heteroscedastic_externality_loss(
    predicted_externality: torch.Tensor,
    predicted_logvar: torch.Tensor,
    target_externality: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    valid = valid.bool()
    if not valid.any():
        return predicted_externality.sum() * 0.0
    e = predicted_externality[valid]
    logvar = predicted_logvar[valid]
    target = target_externality[valid].detach()
    return 0.5 * torch.exp(-logvar) * (e - target).pow(2) + 0.5 * logvar


def gate_distillation_loss(
    output: AETHEROutput,
    *,
    lambda_regret: float = 1.0,
    lambda_cost: float = 0.1,
    regret_epsilon: float = 1e-3,
    token_costs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gate loss from the spec, with a differentiable U_gate approximation.

    The executable hard mask is returned by the actor.  This loss intentionally
    treats the hard action regret as a detached penalty and supervises the
    relaxed gate distribution through the gate probabilities.
    """
    legal = output.legal_mask.bool()
    full_scores = output.u_full.masked_fill(~legal, -1e9)
    gated_scores = output.u_gated.masked_fill(~legal, -1e9)
    full_arg = torch.argmax(full_scores, dim=-1)
    gated_arg = torch.argmax(gated_scores, dim=-1)
    full_top = full_scores.gather(-1, full_arg.unsqueeze(-1)).squeeze(-1)
    gated_top = full_scores.gather(-1, gated_arg.unsqueeze(-1)).squeeze(-1)
    regret = torch.clamp(full_top - gated_top, min=0.0)
    penalty = lambda_regret * torch.clamp(regret - regret_epsilon, min=0.0).mean()
    # Distill the gate probabilities toward a strict mask; mandatory tokens
    # stay at one by construction.  This is a coarse but auditable surrogate.
    target = output.gate_mask.float().detach()
    bce = F.binary_cross_entropy(output.gate_prob.clamp(1e-6, 1 - 1e-6), target)
    legal_values = legal
    mse = F.mse_loss(
        output.u_gated_soft[legal_values], output.u_full.detach()[legal_values])
    if token_costs is None:
        cost = output.gate_mask.float().mean()
    else:
        cost = (output.gate_mask.float() * token_costs.unsqueeze(0).unsqueeze(0)).sum() / (
            output.gate_mask.shape[0] * output.gate_mask.shape[1]
            * max(1, output.gate_mask.shape[-1]))
    return mse + bce + penalty + lambda_cost * cost


class AETHERPolicy:
    name = "AETHER-RL"

    def __init__(
        self,
        actor: AETHERActor | None = None,
        *,
        deterministic: bool = False,
        seed: int = 0,
    ):
        self.actor = actor or AETHERActor()
        self.actor.eval()
        self.deterministic = deterministic
        self.generator = torch.Generator().manual_seed(seed)
        self.decision_traces: dict[int, Mapping[str, object]] = {}

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        tokens = build_evidence_tokens(obs, max_tokens=self.actor.config.max_tokens)
        batch = tokens_to_batch(
            tokens, max_tokens=self.actor.config.max_tokens,
            decision_time=obs.now_s)
        legal = torch.zeros(len(ACTIONS), dtype=torch.bool)
        candidate_for_action: dict[int, int] = {}
        for i, cand in enumerate(obs.candidates):
            if cand.direction not in ACTIONS:
                raise ValueError(f"unsupported AETHER direction {cand.direction!r}")
            a = ACTIONS.index(cand.direction)
            legal[a] = True
            candidate_for_action[a] = i
        if not legal.any():
            raise ValueError("no candidate maps into the AETHER action space")
        with torch.no_grad():
            out = self.actor(batch, legal.unsqueeze(0))
        scores = out.u_gated[0].masked_fill(~legal, -1e9)
        legal_actions = torch.nonzero(legal, as_tuple=False).flatten()
        if self.deterministic:
            action = int(legal_actions[int(torch.argmax(scores[legal_actions]).item())].item())
        else:
            probs_action = torch.softmax(scores, dim=-1)
            action = int(torch.multinomial(probs_action, 1, generator=self.generator).item())
        candidate_index = candidate_for_action[action]
        self.decision_traces[obs.decision_id] = {
            "observation": obs, "tokens": tokens, "batch": batch,
            "output": out, "legal_mask": legal.clone(),
            "selected_action_slot": action,
        }
        probs_candidates = [0.0] * len(obs.candidates)
        action_probs = torch.softmax(scores, dim=-1)
        for a, cidx in candidate_for_action.items():
            probs_candidates[cidx] = float(action_probs[a])
        return RoutingDecision(
            action_index=candidate_index,
            direction=obs.candidates[candidate_index].direction,
            probabilities=tuple(probs_candidates),
            log_probability=float(torch.log(action_probs[action].clamp_min(1e-30))),
            auxiliary={
                "aether_gate_fraction": float(out.gate_mask.float().mean()),
                "aether_action": ACTIONS[action],
                "source_faithful": self.actor.config.source_faithful,
            },
        )


@dataclass(frozen=True)
class CohortExternalityTarget:
    run_id: str
    decision_id: int
    candidate_action: str
    target_externality: float
    provenance: str
    used_paired_replay: bool = False

    def validate(self) -> None:
        if not self.run_id or not self.provenance:
            raise ValueError("external target needs run and provenance ids")
        if self.decision_id < 0:
            raise ValueError("decision_id must be >= 0")
        if self.candidate_action not in ACTIONS:
            raise ValueError("candidate action outside declared action space")
        if not isfinite(self.target_externality):
            raise ValueError("externality target must be finite")


class AETHERCentralCritic(nn.Module):
    """Training-only central critic; not returned by the online policy."""

    def __init__(self, state_dim: int = 64, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + len(ACTIONS), hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, state: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((state, action_onehot), dim=-1)).squeeze(-1)


def team_advantages(critic_values: torch.Tensor, legal_mask: torch.Tensor,
                    policy_probs: torch.Tensor) -> torch.Tensor:
    """Counterfactual team advantage A(S,a)-Σπ(a')C(S,a')."""
    masked = critic_values.masked_fill(~legal_mask, 0.0)
    baseline = (masked * policy_probs).sum(dim=-1, keepdim=True)
    return masked - baseline
