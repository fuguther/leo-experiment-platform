"""C4: AETHER-RL action-evidence and team-value implementation.

The online module is deliberately self-contained: it contains the
action-conditioned evidence encoder, admission gate, and local Q/externality/
uncertainty heads.  Central-critic and paired-calibration objects are training
interfaces in this module but are never reachable from ``AETHERPolicy`` or an
online checkpoint.

The implementation follows the S4 specification plus the explicit adaptations
in ``Four_Routing_Implementation_Contract.md`` section 5.  In particular:

* token metadata is used to construct both token-token relation biases and the
  action-query-to-token evidence bias;
* the hard admission mask is executable while the gate retains a differentiable
  straight-through path through weighted attention;
* the local value is Q, and e/log-variance are independent signed heads;
* the central critic has an action-conditioned training interface; and
* counterfactual algebra is provided as a standalone, testable operator.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite
from typing import Any, Mapping, Sequence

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
_GATE_MODES = {"learned", "off", "on", "random"}
_CONTROL_MODES = {"gated", "all_control", "no_control"}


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
    # Contract-required explicit ablations and training controls.
    lambda_e: float = 1.0
    uncertainty_enabled: bool = True
    externality_enabled: bool = True
    gate_mode: str = "learned"
    control_mode: str = "gated"
    shared_state: bool = False
    random_gate_seed: int = 0
    relation_bias_bound: float = 8.0
    gate_regret_lambda: float = 1.0
    gate_cost_lambda: float = 0.1
    gate_regret_epsilon: float = 1e-3

    def validate(self) -> None:
        if self.hidden_dim <= 0 or self.latent_tokens <= 0 or self.max_tokens <= 0:
            raise ValueError("AETHER dimensions must be positive")
        if self.n_heads <= 0:
            raise ValueError("n_heads must be positive")
        if self.hidden_dim % self.n_heads:
            raise ValueError("hidden_dim must be divisible by n_heads")
        if not 0 <= self.gate_threshold <= 1:
            raise ValueError("gate_threshold must be in [0,1]")
        if any(not isfinite(v) or v < 0 for v in (
                self.rho_uncertainty, self.externality_coef, self.temperature,
                self.lambda_e, self.relation_bias_bound,
                self.gate_regret_lambda, self.gate_cost_lambda,
                self.gate_regret_epsilon)):
            raise ValueError("AETHER scalar parameters must be finite and non-negative")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.relation_bias_bound <= 0:
            raise ValueError("relation_bias_bound must be > 0")
        if self.gate_mode not in _GATE_MODES:
            raise ValueError(f"unsupported gate_mode {self.gate_mode!r}")
        if self.control_mode not in _CONTROL_MODES:
            raise ValueError(f"unsupported control_mode {self.control_mode!r}")
        if (isinstance(self.random_gate_seed, bool)
                or not isinstance(self.random_gate_seed, int)
                or self.random_gate_seed < 0):
            raise ValueError("random_gate_seed must be a non-negative integer")

    @property
    def effective_gate_mode(self) -> str:
        # Preserve the old gate_enabled flag as a strict on/off ablation.
        return self.gate_mode if self.gate_enabled else "off"

    @property
    def effective_externality_coef(self) -> float:
        # lambda_e=0 is the explicit Q-only diagnostic.  The score must not
        # silently retain an externality term while the corresponding target
        # loss is disabled.
        if not self.externality_enabled or self.lambda_e <= 0:
            return 0.0
        return self.externality_coef

    @property
    def effective_uncertainty_coef(self) -> float:
        # lambda_e=0 is the full Q-only diagnostic, not merely an e-head-off
        # ablation, so the uncertainty penalty is disabled with it.
        if self.lambda_e <= 0 or not self.uncertainty_enabled:
            return 0.0
        return self.rho_uncertainty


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
    # Explicit full/gated heads are needed to keep Q learning separate from the
    # score U=Q+e-rho*sigma.  Older callers can continue to use q/externality.
    q_gated: torch.Tensor | None = None
    externality_gated: torch.Tensor | None = None
    logvar_gated: torch.Tensor | None = None
    uncertainty_gated: torch.Tensor | None = None
    full_attention: torch.Tensor | None = None
    gated_attention: torch.Tensor | None = None
    soft_attention: torch.Tensor | None = None
    action_bias: torch.Tensor | None = None
    config: AETHERConfig | None = None


def _score(q: torch.Tensor, externality: torch.Tensor,
           logvar: torch.Tensor, config: AETHERConfig) -> torch.Tensor:
    """Numerically stable U=Q+e-rho*sigma operator."""
    sigma = torch.exp(0.5 * logvar.clamp(-10.0, 6.0))
    return (q + config.effective_externality_coef * externality
            - config.effective_uncertainty_coef * sigma)


def _masked_legal_values(values: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    if values.shape != legal.shape:
        raise ValueError("values and legal mask must have identical shape")
    return values.masked_fill(~legal.bool(), -1e9)


def double_q_bootstrap(
    online_scores: torch.Tensor,
    target_q_values: torch.Tensor,
    next_legal_mask: torch.Tensor,
    reward: torch.Tensor,
    done_packet: torch.Tensor,
    *,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Canonical Double-Q target: online selection, target evaluation.

    ``online_scores`` are the online network's legal-masked action scores.  The
    selected action is used only to index the target network's Q row; target
    scores never select the action.
    """
    if online_scores.shape != target_q_values.shape:
        raise ValueError("online scores and target Q must have identical shape")
    legal = next_legal_mask.bool()
    if legal.shape != online_scores.shape:
        raise ValueError("next legal mask must match action values")
    if reward.shape != done_packet.shape \
            or reward.shape != (online_scores.shape[0],):
        raise ValueError("reward and done must be [B]")
    if gamma < 0 or not isfinite(float(gamma)):
        raise ValueError("gamma must be finite and >= 0")
    if ((~done_packet.bool()) & (~legal.any(dim=-1))).any():
        raise ValueError("every non-terminal next row needs a legal action")
    selected = online_scores.masked_fill(~legal, -1e9).argmax(dim=-1)
    target_selected = target_q_values.gather(
        -1, selected.unsqueeze(-1)).squeeze(-1)
    return reward + gamma * (1.0 - done_packet.to(reward.dtype)) * target_selected


def offered_cohort_local_advantage(
    q_values: torch.Tensor,
    behavior_probs: torch.Tensor,
    *,
    offered_cohort_size: int,
) -> torch.Tensor:
    """Center local Q and put it on the offered-cohort reward scale."""
    if offered_cohort_size <= 0:
        raise ValueError("offered_cohort_size must be > 0")
    if q_values.shape != behavior_probs.shape:
        raise ValueError("Q values and behavior probabilities disagree")
    centered = q_values - (behavior_probs * q_values).sum(
        dim=-1, keepdim=True)
    return centered / float(offered_cohort_size)


@dataclass(frozen=True)
class AETHERGlobalDecision:
    """One actual commit decision in the asynchronous global event stream."""

    run_id: str
    rollout_id: int
    stream_seq: int
    decision_id: int
    pid: int
    cohort_id: str
    at: float
    actor_state: tuple[float, ...]
    team_state: tuple[float, ...]
    action_index: int
    behavior_probs: tuple[float, ...]
    legal_mask: tuple[bool, ...]
    action_contexts: tuple[tuple[float, ...], ...]

    def validate(self) -> None:
        if not self.run_id or not self.cohort_id:
            raise ValueError("global decision needs run and cohort ids")
        if min(self.rollout_id, self.stream_seq, self.decision_id, self.pid) < 0:
            raise ValueError("global decision identity contains negatives")
        if not isfinite(float(self.at)):
            raise ValueError("global decision time must be finite")
        if self.action_index < 0 or self.action_index >= len(ACTIONS):
            raise ValueError("global decision action outside action space")
        if len(self.behavior_probs) != len(ACTIONS) \
                or len(self.legal_mask) != len(ACTIONS):
            raise ValueError("global decision masks must have five entries")
        if len(self.action_contexts) != len(ACTIONS):
            raise ValueError("global decision needs five action contexts")
        if len({len(row) for row in self.action_contexts}) != 1:
            raise ValueError("action context rows must have one width")
        if not all(isfinite(float(v)) for v in self.actor_state + self.team_state):
            raise ValueError("global decision state must be finite")
        if not all(isfinite(float(v)) for row in self.action_contexts for v in row):
            raise ValueError("global decision action context must be finite")
        if not all(isfinite(float(p)) and float(p) >= 0.0
                   for p in self.behavior_probs):
            raise ValueError("behavior probabilities must be finite/non-negative")
        if abs(sum(float(p) for p in self.behavior_probs) - 1.0) > 1e-5:
            raise ValueError("behavior probabilities must sum to one")
        if not self.legal_mask[self.action_index]:
            raise ValueError("executed action is outside the legal mask")


@dataclass(frozen=True)
class AETHERPacketTerminal:
    """One terminal contribution for one offered packet, assigned once."""

    stream_seq: int
    pid: int
    at: float
    fate: str
    team_reward: float

    def validate(self) -> None:
        if self.stream_seq < 0 or self.pid < 0:
            raise ValueError("packet terminal identity contains negatives")
        if not self.fate or not isfinite(float(self.at)) \
                or not isfinite(float(self.team_reward)):
            raise ValueError("packet terminal fields must be finite and named")


def build_global_team_intervals(
    decisions: Sequence[AETHERGlobalDecision],
    terminals: Sequence[AETHERPacketTerminal],
    *,
    offered_pids: Sequence[int],
    global_terminal_state: Sequence[float],
) -> tuple[list[AETHERTeamInterval], dict[str, Any]]:
    """Join true decision/terminal events without packet-local adjacency.

    Each packet terminal reward is assigned to exactly one sequence interval:
    after the preceding global decision and through the next global decision.
    Terminal events before the first decision are reported as unattributed
    rather than silently attached to an unrelated action.
    """
    ordered_decisions = sorted(decisions, key=lambda item: item.stream_seq)
    ordered_terminals = sorted(terminals, key=lambda item: item.stream_seq)
    for item in ordered_decisions:
        item.validate()
    for item in ordered_terminals:
        item.validate()

    seqs = [item.stream_seq for item in ordered_decisions] \
        + [item.stream_seq for item in ordered_terminals]
    if len(seqs) != len(set(seqs)):
        raise ValueError("global stream sequence ids must be unique")

    offered = tuple(int(pid) for pid in offered_pids)
    if len(offered) != len(set(offered)):
        raise ValueError("offered cohort packet ids must be unique")
    terminal_pids = [item.pid for item in ordered_terminals]
    if len(terminal_pids) != len(set(terminal_pids)):
        raise ValueError("a packet may have only one terminal contribution")
    if set(terminal_pids) != set(offered):
        missing = sorted(set(offered) - set(terminal_pids))
        extra = sorted(set(terminal_pids) - set(offered))
        raise ValueError(
            f"terminal coverage differs from offered cohort: missing={missing[:8]} "
            f"extra={extra[:8]}")

    decision_seqs = [item.stream_seq for item in ordered_decisions]
    intervals: list[AETHERTeamInterval] = []
    unattributed: list[AETHERPacketTerminal] = []
    attributed = 0
    for index, decision in enumerate(ordered_decisions):
        start = decision.stream_seq
        end = (ordered_decisions[index + 1].stream_seq
               if index + 1 < len(ordered_decisions) else inf)
        rewards = [
            terminal.team_reward for terminal in ordered_terminals
            if start < terminal.stream_seq <= end
        ]
        attributed += len(rewards)
        next_decision = (
            ordered_decisions[index + 1]
            if index + 1 < len(ordered_decisions) else None)
        next_state = (
            next_decision.team_state if next_decision is not None
            else tuple(float(v) for v in global_terminal_state))
        next_contexts = (
            next_decision.action_contexts if next_decision is not None
            else tuple(tuple(0.0 for _ in row) for row in decision.action_contexts))
        next_probs = (
            next_decision.behavior_probs if next_decision is not None
            else tuple(1.0 / len(ACTIONS) for _ in ACTIONS))
        next_legal = (
            next_decision.legal_mask if next_decision is not None
            else tuple(False for _ in ACTIONS))
        intervals.append(AETHERTeamInterval(
            run_id=decision.run_id,
            rollout_id=decision.rollout_id,
            event_seq=decision.stream_seq,
            decision_id=decision.decision_id,
            pid=decision.pid,
            cohort_id=decision.cohort_id,
            state=decision.team_state,
            next_state=next_state,
            action_index=decision.action_index,
            behavior_probs=decision.behavior_probs,
            team_reward=float(sum(rewards)),
            done_global=next_decision is None,
            legal_mask=decision.legal_mask,
            next_legal_mask=next_legal,
            actor_state=decision.actor_state,
            next_actor_state=(
                next_decision.actor_state if next_decision is not None else ()),
            action_contexts=decision.action_contexts,
            next_action_contexts=next_contexts,
            next_behavior_probs=next_probs,
        ))

    unattributed = [
        terminal for terminal in ordered_terminals
        if not decision_seqs or terminal.stream_seq < decision_seqs[0]
    ]
    attributed += len(unattributed)
    if attributed != len(ordered_terminals):
        raise ValueError("terminal attribution lost an event")
    diagnostics = {
        "decisions": len(ordered_decisions),
        "terminals": len(ordered_terminals),
        "offered_packets": len(offered),
        "terminal_coverage": len(set(terminal_pids)) / max(1, len(offered)),
        "attributed_terminal_rewards": attributed - len(unattributed),
        "unattributed_terminal_rewards": len(unattributed),
        "global_terminal_count": 1,
        "single_global_terminal": True,
        "aligned_by_stream_sequence": True,
    }
    return intervals, diagnostics


class AETHERActor(nn.Module):
    """Action-conditioned Perceiver-style encoder from the AETHER spec."""

    def __init__(self, config: AETHERConfig = AETHERConfig()):
        super().__init__()
        config.validate()
        self.config = config
        d = config.hidden_dim
        self.kind_embeddings = nn.Embedding(len(_KIND_ORDER), d)
        self.confidence_embeddings = nn.Embedding(5, d)
        self.known_future_embeddings = nn.Embedding(2, d)
        self.conflict_embeddings = nn.Embedding(2, d)
        self.kind_projections = nn.ModuleDict({
            kind.value: nn.Linear(_RAW_WIDTH[kind], d) for kind in _KIND_ORDER
        })
        # Four normalized time quantities x four frequencies x sin/cos.
        self.time_encoder = nn.Sequential(
            nn.Linear(32, d), nn.SiLU(), nn.Linear(d, d))
        self.action_embedding = nn.Embedding(len(ACTIONS), d)
        self.film = nn.Linear(d, 2 * d)
        self.base_latents = nn.Parameter(torch.randn(config.latent_tokens, d) * 0.02)
        self.latent_norm = nn.LayerNorm(d)
        self.token_q_proj = nn.Linear(d, d)
        self.token_k_proj = nn.Linear(d, d)
        self.token_v_proj = nn.Linear(d, d)
        self.token_o_proj = nn.Linear(d, d)
        self.token_norm = nn.LayerNorm(d)
        self.token_ffn = nn.Sequential(
            nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)
        self.ffn1 = nn.Sequential(
            nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.self_attn = nn.MultiheadAttention(
            d, config.n_heads, batch_first=True)
        self.self_ffn = nn.Sequential(
            nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.action_query = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.action_geometry = nn.Linear(16, d)
        self.head = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3))
        self.gate = nn.Sequential(
            nn.Linear(3 * d + 3, d), nn.SiLU(), nn.Linear(d, 1))
        # Token-token relation biases.  B_edge is represented by same/different
        # generation rather than by treating an ID as a continuous quantity.
        self.direction_pair = nn.Parameter(torch.zeros(config.n_heads, 5, 5))
        self.hop_pair = nn.Parameter(torch.zeros(config.n_heads, 5, 5))
        self.generation_pair = nn.Parameter(torch.zeros(config.n_heads, 2))
        self.freshness_scale = nn.Parameter(torch.zeros(config.n_heads))
        # Explicit action-query -> token relation bias (the contract's ADAPTED
        # B_a).  IDs enter only categorical relation tables, never as a scalar
        # physical value.
        self.action_direction_bias = nn.Parameter(
            torch.zeros(config.n_heads, len(ACTIONS), 5))
        self.action_hop_bias = nn.Parameter(
            torch.zeros(config.n_heads, len(ACTIONS), 5))
        self.action_kind_bias = nn.Parameter(
            torch.zeros(config.n_heads, len(ACTIONS), 5))
        self.action_generation_bias = nn.Parameter(
            torch.zeros(config.n_heads, len(ACTIONS), 4))
        self.action_age_scale = nn.Parameter(torch.zeros(config.n_heads))

    @staticmethod
    def _expand_leading(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.unsqueeze(0) if tensor.ndim == 1 else tensor

    def _token_encoding(self, batch: TokenBatch) -> torch.Tensor:
        values = batch.values.unsqueeze(0) if batch.values.ndim == 2 else batch.values
        kinds = batch.kinds.unsqueeze(0) if batch.kinds.ndim == 1 else batch.kinds
        token_mask = batch.mask.unsqueeze(0) if batch.mask.ndim == 1 else batch.mask
        ages = batch.ages.unsqueeze(0) if batch.ages.ndim == 1 else batch.ages
        valid_remaining = (
            batch.valid_remaining.unsqueeze(0)
            if batch.valid_remaining.ndim == 1 else batch.valid_remaining)
        if values.shape[-1] != 32:
            raise ValueError("token values must have width 32")
        b, m, _ = values.shape
        encoded = torch.zeros(
            b, m, self.config.hidden_dim, device=values.device, dtype=values.dtype)
        for idx, kind in enumerate(_KIND_ORDER):
            mask = kinds == idx
            if not mask.any():
                continue
            width = _RAW_WIDTH[kind]
            projected = self.kind_projections[kind.value](values[..., :width])
            projected = projected + self.kind_embeddings(
                torch.full_like(kinds, idx))
            encoded = torch.where(mask.unsqueeze(-1), projected, encoded)
        # T_time: age, TTL, contact remaining, and statistical tail slack.  Each
        # quantity has four fixed frequencies with explicit validity masking.
        contact_remaining = torch.where(
            kinds == _KIND_ORDER.index(TokenKind.CONTACT),
            values[..., 11], torch.zeros_like(ages))
        contact_valid = (
            (kinds == _KIND_ORDER.index(TokenKind.CONTACT))
            & (values[..., 12] > 0.5))
        slack = torch.where(
            kinds == _KIND_ORDER.index(TokenKind.PACKET),
            values[..., 8], torch.zeros_like(ages))
        slack_valid = (
            (kinds == _KIND_ORDER.index(TokenKind.PACKET))
            & (values[..., 9] > 0.5))
        quantities = torch.stack((
            ages.clamp_min(0.0), valid_remaining.clamp_min(0.0),
            contact_remaining.clamp_min(0.0), slack.clamp_min(0.0),
        ), dim=-1)
        quantity_valid = torch.stack((
            torch.ones_like(ages),
            torch.ones_like(ages),
            contact_valid.to(ages.dtype),
            slack_valid.to(ages.dtype),
        ), dim=-1)
        frequencies = torch.tensor(
            [1.0, 2.0, 4.0, 8.0], device=encoded.device,
            dtype=encoded.dtype).view(1, 1, 1, 4)
        phases = quantities.unsqueeze(-1) * frequencies
        time_features = torch.cat((
            torch.sin(phases), torch.cos(phases)), dim=-1)
        time_features = (time_features
                         * quantity_valid.unsqueeze(-1)).reshape(b, m, 32)
        encoded = encoded + self.time_encoder(time_features)
        if batch.confidence_ids is not None:
            confidence = batch.confidence_ids
            confidence = (
                confidence.unsqueeze(0) if confidence.ndim == 1 else confidence)
            encoded = encoded + self.confidence_embeddings(confidence)
        if batch.known_future is not None:
            known_future = batch.known_future
            known_future = (
                known_future.unsqueeze(0)
                if known_future.ndim == 1 else known_future)
            encoded = encoded + self.known_future_embeddings(
                known_future.long())
        if batch.conflict is not None:
            conflict = batch.conflict
            conflict = (
                conflict.unsqueeze(0) if conflict.ndim == 1 else conflict)
            encoded = encoded + self.conflict_embeddings(conflict.long())
        return encoded.masked_fill(~token_mask.unsqueeze(-1), 0.0)

    def _relation_bias(self, batch: TokenBatch) -> torch.Tensor:
        direction_ids = self._expand_leading(batch.direction_ids).long()
        hops = self._expand_leading(batch.hops).long()
        versions = self._expand_leading(batch.versions).long()
        ages = self._expand_leading(batch.ages)
        d_pair = torch.stack([
            self.direction_pair[h, direction_ids[:, :, None],
                                direction_ids[:, None, :]]
            for h in range(self.config.n_heads)], dim=1)
        hop_bin = hops.clamp(0, 4)
        h_pair = torch.stack([
            self.hop_pair[h, hop_bin[:, :, None], hop_bin[:, None, :]]
            for h in range(self.config.n_heads)], dim=1)
        same_generation = (
            versions[:, :, None] == versions[:, None, :]).unsqueeze(1)
        edge_bias = torch.where(
            same_generation,
            self.generation_pair[:, 0].view(1, -1, 1, 1),
            self.generation_pair[:, 1].view(1, -1, 1, 1))
        freshness = -torch.abs(ages[:, :, None] - ages[:, None, :])
        bias = d_pair + h_pair + edge_bias
        bias = bias + self.freshness_scale[None, :, None, None] * freshness.unsqueeze(1)
        return bias.clamp(-self.config.relation_bias_bound,
                          self.config.relation_bias_bound)

    def _action_bias(self, batch: TokenBatch,
                     action_ids: torch.Tensor) -> torch.Tensor:
        """Return B_a[action, token, head] for latent/action attention."""
        direction_ids = self._expand_leading(batch.direction_ids).long().clamp(0, 4)
        hops = self._expand_leading(batch.hops).long().clamp(0, 4)
        kinds = self._expand_leading(batch.kinds).long().clamp(0, 4)
        versions = (self._expand_leading(batch.versions).long()
                    .remainder(4).clamp(0, 3))
        ages = self._expand_leading(batch.ages)
        b, m = direction_ids.shape
        if self.config.shared_state:
            return torch.zeros(
                b, len(ACTIONS), self.config.n_heads, m,
                device=ages.device, dtype=ages.dtype)
        dir_bias = self.action_direction_bias[:, action_ids, :]
        dir_bias = dir_bias[:, :, direction_ids].permute(2, 1, 0, 3)
        hop_bias = self.action_hop_bias[:, action_ids, :]
        hop_bias = hop_bias[:, :, hops].permute(2, 1, 0, 3)
        kind_bias = self.action_kind_bias[:, action_ids, :]
        kind_bias = kind_bias[:, :, kinds].permute(2, 1, 0, 3)
        gen_bias = self.action_generation_bias[:, action_ids, :]
        gen_bias = gen_bias[:, :, versions].permute(2, 1, 0, 3)
        age_bias = -ages[:, None, None, :] * self.action_age_scale[
            None, None, :, None]
        bias = dir_bias + hop_bias + kind_bias + gen_bias + age_bias
        return bias.clamp(-self.config.relation_bias_bound,
                          self.config.relation_bias_bound)

    def _candidate_geometry(self, batch: TokenBatch,
                             action_ids: torch.Tensor) -> torch.Tensor:
        """Per-action local geometry summary from visible contact/packet raw fields.

        The contract's q_a includes local candidate geometry in addition to the
        action embedding.  We use only visible token values already admitted to
        the batch; no resource ID or future truth is treated as a scalar.
        """
        values = self._expand_leading(batch.values)
        kinds = self._expand_leading(batch.kinds).long()
        directions = self._expand_leading(batch.direction_ids).long().clamp(0, 4)
        b, m = kinds.shape
        contact = kinds == _KIND_ORDER.index(TokenKind.CONTACT)
        packet = kinds == _KIND_ORDER.index(TokenKind.PACKET)
        raw = values[..., :16]
        # Contact geometry is selected by direction; deliver uses packet-local
        # geometry so every action has a defined zero-or-observed vector.
        contact_match = contact.unsqueeze(1) & (
            directions.unsqueeze(1) == action_ids[None, :, None])
        packet_match = packet.unsqueeze(1) & (
            action_ids[None, :, None] == 0)
        match = contact_match | packet_match
        weighted = raw.unsqueeze(1) * match.unsqueeze(-1).to(raw.dtype)
        count = match.sum(dim=2, keepdim=True).to(raw.dtype)
        geometry = weighted.sum(dim=2) / count.clamp_min(1.0)
        if self.config.shared_state:
            geometry = torch.zeros_like(geometry)
        return geometry

    def _weighted_attention(
        self,
        scores: torch.Tensor,
        token_mask_by_action: torch.Tensor,
        gate_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        """Stable attention with an optional executable gate.

        ``gate_weights`` has shape [B,A,M].  A zero-valued hard gate still has a
        differentiable path because the numerator is ``exp(score) * gate``;
        unlike a boolean mask, this does not detach the gate from the graph.
        """
        mask = ~token_mask_by_action[:, :, None, None, :]
        masked_scores = scores.masked_fill(mask, -1e9)
        if gate_weights is None:
            return torch.softmax(masked_scores, dim=-1)
        if gate_weights.shape != token_mask_by_action.shape:
            raise ValueError("gate_weights must match action/token mask shape")
        gate = gate_weights.clamp_min(0.0)
        # Subtract a finite per-row max to avoid exp overflow.  Fallback all-zero
        # gate rows use the strict mask, which is only a safety path because the
        # common token builder always provides mandatory evidence.
        row_max = masked_scores.max(dim=-1, keepdim=True).values
        finite_max = torch.where(torch.isfinite(row_max), row_max,
                                 torch.zeros_like(row_max))
        weights = torch.exp(masked_scores - finite_max)
        weights = weights * gate[:, :, None, None, :]
        denom = weights.sum(dim=-1, keepdim=True)
        fallback = torch.softmax(masked_scores, dim=-1)
        return torch.where(denom > 0, weights / denom.clamp_min(1e-12), fallback)

    def _decode_actions(
        self,
        encoded: torch.Tensor,
        token_mask_by_action: torch.Tensor,
        legal_mask: torch.Tensor,
        relation_bias: torch.Tensor,
        action_bias: torch.Tensor | None = None,
        action_geometry: torch.Tensor | None = None,
        soft_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

        tq = self.token_q_proj(encoded).view(
            b, m, heads, head_dim).permute(0, 2, 1, 3)
        tk = self.token_k_proj(encoded).view(
            b, m, heads, head_dim).permute(0, 2, 1, 3)
        tv = self.token_v_proj(encoded).view(
            b, m, heads, head_dim).permute(0, 2, 1, 3)
        token_scores = (torch.matmul(tq, tk.transpose(-2, -1))
                        / (head_dim ** 0.5))
        if soft_gate is None:
            scores = token_scores + relation_bias
            scores = scores.masked_fill(
                ~token_mask_by_action[:, 0, None, None, :], -1e9)
            token_attn = torch.softmax(scores, dim=-1)
            token_ctx = torch.matmul(token_attn, tv)
            # [B,H,M,Dh] -> [B,M,D], then broadcast over actions.
            token_ctx = token_ctx.permute(0, 2, 1, 3).reshape(b, m, d)
            token_ctx = token_ctx.unsqueeze(1).expand(-1, len(ACTIONS), -1, -1)
        else:
            scores = (token_scores.unsqueeze(1)
                      + relation_bias.unsqueeze(1))
            token_attn = self._weighted_attention(
                scores, token_mask_by_action, soft_gate)
            token_ctx = torch.matmul(
                token_attn, tv.unsqueeze(1))
            token_ctx = token_ctx.permute(0, 1, 3, 2, 4).reshape(
                b, len(ACTIONS), m, d)
        token_ctx = self.token_norm(
            encoded.unsqueeze(1) + self.token_o_proj(token_ctx))
        token_ctx = token_ctx + self.token_ffn(token_ctx)

        action_ids = torch.arange(len(ACTIONS), device=encoded.device)
        query_action_ids = (torch.zeros_like(action_ids)
                            if self.config.shared_state else action_ids)
        action_vec = self.action_embedding(query_action_ids)
        action_vec = action_vec.unsqueeze(0).expand(b, -1, -1)
        if action_geometry is not None:
            if action_geometry.shape != (b, len(ACTIONS), 16):
                raise ValueError("action_geometry must be [B,5,16]")
            action_vec = action_vec + self.action_geometry(action_geometry)
        gamma, beta = self.film(action_vec).chunk(2, dim=-1)
        z = (gamma.unsqueeze(2)
             * self.base_latents.to(encoded.device).unsqueeze(0).unsqueeze(1)
             + beta.unsqueeze(2))
        q = self.q_proj(z).view(
            b, len(ACTIONS), self.config.latent_tokens, heads, head_dim
        ).permute(0, 1, 3, 2, 4)
        k = self.k_proj(token_ctx).view(
            b, len(ACTIONS), m, heads, head_dim
        ).permute(0, 1, 3, 2, 4)
        v = self.v_proj(token_ctx).view(
            b, len(ACTIONS), m, heads, head_dim
        ).permute(0, 1, 3, 2, 4)
        latent_scores = (torch.matmul(q, k.transpose(-2, -1))
                         / (head_dim ** 0.5))
        if action_bias is not None:
            if action_bias.shape != (b, len(ACTIONS), heads, m):
                raise ValueError("action_bias must be [B,5,H,M]")
            latent_scores = latent_scores + action_bias.unsqueeze(3)
        attn = self._weighted_attention(
            latent_scores, token_mask_by_action,
            None if soft_gate is None else soft_gate)
        out = torch.matmul(attn, v).permute(0, 1, 3, 2, 4).reshape(
            b, len(ACTIONS), self.config.latent_tokens, d)
        z = self.latent_norm(z + self.o_proj(out))
        z = z + self.ffn1(z)
        flat = z.reshape(b * len(ACTIONS), self.config.latent_tokens, d)
        self_flat, _ = self.self_attn(flat, flat, flat, need_weights=False)
        z = (flat + self_flat).reshape(
            b, len(ACTIONS), self.config.latent_tokens, d)
        z = z + self.self_ffn(z)
        action_q = self.action_query(action_vec).unsqueeze(2)
        q2 = action_q.view(
            b, len(ACTIONS), 1, heads, head_dim).permute(0, 1, 3, 2, 4)
        k2 = z.view(
            b, len(ACTIONS), self.config.latent_tokens, heads, head_dim
        ).permute(0, 1, 3, 2, 4)
        v2 = z.view(
            b, len(ACTIONS), self.config.latent_tokens, heads, head_dim
        ).permute(0, 1, 3, 2, 4)
        a_scores = torch.matmul(
            q2, k2.transpose(-2, -1)) / (head_dim ** 0.5)
        a_out = torch.matmul(torch.softmax(a_scores, dim=-1), v2).reshape(
            b, len(ACTIONS), d)
        h_a = a_out + action_vec
        q_value, ext, logvar = self.head(h_a).unbind(-1)
        return (h_a, q_value, ext, logvar.clamp(-10.0, 6.0), attn)

    def _gate_input(self, h_full: torch.Tensor, batch: TokenBatch,
                    encoded: torch.Tensor) -> torch.Tensor:
        kinds = self._expand_leading(batch.kinds).long()
        ages = self._expand_leading(batch.ages)
        costs = self._expand_leading(batch.costs)
        valid_remaining = self._expand_leading(batch.valid_remaining)
        token_state = encoded.unsqueeze(1).expand(
            -1, len(ACTIONS), -1, -1)
        type_state = self.kind_embeddings(kinds).unsqueeze(1).expand(
            -1, len(ACTIONS), -1, -1)
        return torch.cat((
            # The gate must not train the full teacher through a shared
            # shortcut.  The action summary is a stop-gradient teacher.
            h_full.detach().unsqueeze(2).expand(
                -1, -1, encoded.shape[1], -1),
            token_state, type_state,
            ages.unsqueeze(1).unsqueeze(-1).expand(
                -1, len(ACTIONS), -1, 1),
            costs.unsqueeze(1).unsqueeze(-1).expand(
                -1, len(ACTIONS), -1, 1),
            valid_remaining.unsqueeze(1).unsqueeze(-1).expand(
                -1, len(ACTIONS), -1, 1),
        ), dim=-1)

    def _random_admission_mask(self, learned_hard: torch.Tensor,
                               available: torch.Tensor,
                               mandatory: torch.Tensor) -> torch.Tensor:
        """Permutation-random gate with the learned gate's admission count."""
        b, a, m = learned_hard.shape
        try:
            generator = torch.Generator(device=learned_hard.device)
        except (TypeError, RuntimeError):
            generator = torch.Generator()
        generator.manual_seed(self.config.random_gate_seed)
        random_values = torch.rand(
            learned_hard.shape, device=learned_hard.device,
            generator=generator, dtype=torch.float32)
        result = available & mandatory.unsqueeze(1)
        optional_available = available & ~mandatory.unsqueeze(1)
        learned_optional = learned_hard & optional_available
        for bi in range(b):
            for ai in range(a):
                indexes = torch.nonzero(
                    optional_available[bi, ai], as_tuple=False).flatten()
                count = int(learned_optional[bi, ai].sum().item())
                if count <= 0 or indexes.numel() == 0:
                    continue
                count = min(count, int(indexes.numel()))
                selected = torch.topk(
                    random_values[bi, ai, indexes], k=count).indices
                result[bi, ai, indexes[selected]] = True
        return result & available

    def forward(self, batch: TokenBatch, legal_mask: torch.Tensor) -> AETHEROutput:
        if not isinstance(batch, TokenBatch):
            raise TypeError("batch must be a TokenBatch")
        values = batch.values.unsqueeze(0) if batch.values.ndim == 2 else batch.values
        kinds = batch.kinds.unsqueeze(0) if batch.kinds.ndim == 1 else batch.kinds
        mask = batch.mask.unsqueeze(0) if batch.mask.ndim == 1 else batch.mask
        mandatory = (
            batch.mandatory.unsqueeze(0)
            if batch.mandatory.ndim == 1 else batch.mandatory)
        direction_ids = (
            batch.direction_ids.unsqueeze(0)
            if batch.direction_ids.ndim == 1 else batch.direction_ids)
        hops = batch.hops.unsqueeze(0) if batch.hops.ndim == 1 else batch.hops
        versions = (
            batch.versions.unsqueeze(0)
            if batch.versions.ndim == 1 else batch.versions)
        ages = batch.ages.unsqueeze(0) if batch.ages.ndim == 1 else batch.ages
        costs = batch.costs.unsqueeze(0) if batch.costs.ndim == 1 else batch.costs
        valid_remaining = (
            batch.valid_remaining.unsqueeze(0)
            if batch.valid_remaining.ndim == 1 else batch.valid_remaining)
        normal_batch = TokenBatch(
            values=values, kinds=kinds, mask=mask, mandatory=mandatory,
            direction_ids=direction_ids, hops=hops, versions=versions,
            ages=ages, costs=costs, valid_remaining=valid_remaining,
            token_ids=batch.token_ids, source_ids=batch.source_ids,
            confidence_ids=batch.confidence_ids,
            known_future=batch.known_future, conflict=batch.conflict)
        if legal_mask.ndim == 1:
            legal_mask = legal_mask.unsqueeze(0)
        legal_mask = legal_mask.bool()
        if legal_mask.shape != (values.shape[0], len(ACTIONS)):
            raise ValueError("legal_mask must match token batch batch-size")
        encoded = self._token_encoding(normal_batch)
        relation_bias = self._relation_bias(normal_batch)
        full_token_mask = mask.unsqueeze(1).expand(-1, len(ACTIONS), -1)
        # Token admission is computed by the full teacher pass.  The action
        # relation bias is cached only for the duration of this forward call.
        action_ids = torch.arange(len(ACTIONS), device=values.device)
        action_bias = self._action_bias(normal_batch, action_ids)
        action_geometry = self._candidate_geometry(normal_batch, action_ids)
        h_full, q_full, ext_full, logvar_full, full_attention = \
            self._decode_actions(
                encoded, full_token_mask, legal_mask, relation_bias,
                action_bias=action_bias, action_geometry=action_geometry)
        available = full_token_mask.clone()
        if self.config.control_mode == "no_control":
            optional_control = (
                (kinds == _KIND_ORDER.index(TokenKind.CONTROL))
                & ~mandatory).unsqueeze(1)
            available = available & ~optional_control
        gate_inputs = self._gate_input(h_full, normal_batch, encoded)
        gate_prob = torch.sigmoid(self.gate(gate_inputs).squeeze(-1))
        gate_prob = gate_prob.masked_fill(~available, 0.0)
        learned_hard = gate_prob >= self.config.gate_threshold
        mode = self.config.effective_gate_mode
        if mode == "off" or mode == "on" or self.config.control_mode == "all_control":
            gate_mask = available.clone()
        elif mode == "random":
            gate_mask = self._random_admission_mask(
                learned_hard, available, mandatory)
        else:
            gate_mask = (learned_hard | mandatory.unsqueeze(1)) & available
        if mode in {"learned", "random"}:
            gate_weight = (gate_mask.float() + gate_prob - gate_prob.detach())
            gate_weight = gate_weight * available.float()
        else:
            gate_weight = gate_mask.float()
        # Soft gate pass is used only by the gate-distillation operator; it is
        # still masked by the same legal/control availability contract.
        soft_gate = torch.where(
            mandatory.unsqueeze(1), torch.ones_like(gate_prob), gate_prob)
        soft_gate = soft_gate * available.float()
        h_gated, q_gated, ext_gated, logvar_gated, gated_attention = \
            self._decode_actions(
                encoded, full_token_mask, legal_mask, relation_bias,
                action_bias=action_bias, action_geometry=action_geometry,
                soft_gate=gate_weight)
        _, q_soft, ext_soft, logvar_soft, soft_attention = \
            self._decode_actions(
                encoded, full_token_mask, legal_mask, relation_bias,
                action_bias=action_bias, action_geometry=action_geometry,
                soft_gate=soft_gate)
        del h_full, h_gated
        sigma_full = torch.exp(0.5 * logvar_full.clamp(-10.0, 6.0))
        sigma_gated = torch.exp(0.5 * logvar_gated.clamp(-10.0, 6.0))
        sigma_soft = torch.exp(0.5 * logvar_soft.clamp(-10.0, 6.0))
        u_full = _masked_legal_values(
            _score(q_full, ext_full, logvar_full, self.config), legal_mask)
        u_gated = _masked_legal_values(
            _score(q_gated, ext_gated, logvar_gated, self.config), legal_mask)
        u_soft = _masked_legal_values(
            _score(q_soft, ext_soft, logvar_soft, self.config), legal_mask)
        return AETHEROutput(
            q=q_full, externality=ext_full, logvar=logvar_full,
            uncertainty=sigma_full, u_full=u_full, u_gated=u_gated,
            u_gated_soft=u_soft, gate_prob=gate_prob, gate_mask=gate_mask,
            mandatory=mandatory, token_mask=mask, legal_mask=legal_mask,
            q_gated=q_gated, externality_gated=ext_gated,
            logvar_gated=logvar_gated, uncertainty_gated=sigma_gated,
            full_attention=full_attention, gated_attention=gated_attention,
            soft_attention=soft_attention, action_bias=action_bias,
            config=self.config)


def heteroscedastic_externality_loss(
    predicted_externality: torch.Tensor,
    predicted_logvar: torch.Tensor,
    target_externality: torch.Tensor,
    valid: torch.Tensor,
    *,
    lambda_e: float = 1.0,
) -> torch.Tensor:
    """Elementwise heteroscedastic Gaussian externality loss.

    The caller is responsible for reducing across its own decision/action
    dimensions.  ``valid`` is an explicit mask; an all-invalid batch returns a
    differentiable zero instead of silently fabricating a target.
    """
    if lambda_e < 0 or not isfinite(float(lambda_e)):
        raise ValueError("lambda_e must be finite and >= 0")
    valid = valid.bool()
    if predicted_externality.shape != predicted_logvar.shape:
        raise ValueError("externality/log-variance shape mismatch")
    if target_externality.shape != predicted_externality.shape:
        target_externality = torch.broadcast_to(
            target_externality, predicted_externality.shape)
    if valid.shape != predicted_externality.shape:
        valid = torch.broadcast_to(valid, predicted_externality.shape)
    if lambda_e == 0 or not valid.any():
        return predicted_externality.sum() * 0.0
    e = predicted_externality[valid]
    logvar = predicted_logvar[valid]
    target = target_externality[valid].detach()
    return lambda_e * (
        0.5 * torch.exp(-logvar) * (e - target).pow(2) + 0.5 * logvar)


def gate_distillation_loss(
    output: AETHEROutput,
    *,
    lambda_regret: float | None = None,
    lambda_cost: float | None = None,
    regret_epsilon: float | None = None,
    token_costs: torch.Tensor | None = None,
    temperature: float | None = None,
) -> torch.Tensor:
    """AETHER gate objective with a real differentiable regret path.

    The executable mask is hard.  The distillation term uses the soft gate
    score, and the expected regret term differentiates through the gated policy
    distribution.  A detached hard-regret value is retained only for diagnostics.
    """
    config = output.config or AETHERConfig()
    lambda_regret = (config.gate_regret_lambda
                      if lambda_regret is None else lambda_regret)
    lambda_cost = config.gate_cost_lambda if lambda_cost is None else lambda_cost
    regret_epsilon = (config.gate_regret_epsilon
                      if regret_epsilon is None else regret_epsilon)
    temperature = config.temperature if temperature is None else temperature
    if temperature <= 0 or not isfinite(float(temperature)):
        raise ValueError("gate temperature must be finite and > 0")
    if config.effective_gate_mode != "learned" or config.control_mode == "all_control":
        # Gate parameters are intentionally not trained in off/on/random
        # ablations.  The differentiable zero preserves a useful graph for
        # existing trainers that add this term unconditionally.
        return output.q.sum() * 0.0
    legal = output.legal_mask.bool()
    if legal.shape != output.u_full.shape:
        raise ValueError("gate legal mask and score shape disagree")
    full_scores = output.u_full.detach().masked_fill(~legal, -1e9)
    gated_scores = output.u_gated_soft.masked_fill(~legal, -1e9)
    legal_values = output.u_gated_soft[legal]
    full_values = output.u_full.detach()[legal]
    mse = F.mse_loss(legal_values, full_values)
    full_arg = torch.argmax(full_scores, dim=-1)
    gated_arg = torch.argmax(gated_scores, dim=-1)
    full_top = full_scores.gather(-1, full_arg.unsqueeze(-1)).squeeze(-1)
    gated_full_value = full_scores.gather(
        -1, gated_arg.unsqueeze(-1)).squeeze(-1)
    hard_regret = torch.clamp(full_top - gated_full_value, min=0.0)
    probs = torch.softmax(gated_scores / temperature, dim=-1)
    soft_regret = (probs * (
        full_top.detach().unsqueeze(-1) - full_scores.detach())).sum(dim=-1)
    regret_loss = torch.clamp(soft_regret - regret_epsilon, min=0.0).mean()
    token_valid = output.token_mask.unsqueeze(1).expand_as(output.gate_prob)
    # A hard gate is the target for the learned gate distribution.  Mandatory
    # tokens are always one by construction; invalid slots are excluded here.
    if not token_valid.any():
        bce = output.q.sum() * 0.0
    else:
        bce = F.binary_cross_entropy(
            output.gate_prob[token_valid].clamp(1e-6, 1 - 1e-6),
            output.gate_mask.float().detach()[token_valid])
    if token_costs is None:
        costs = torch.ones_like(output.gate_prob)
    else:
        costs = token_costs
        if costs.ndim == 1:
            costs = costs.view(1, 1, -1)
        if costs.ndim == 2:
            costs = costs.unsqueeze(1)
        costs = torch.broadcast_to(costs, output.gate_mask.shape)
    optional = token_valid & ~output.mandatory.unsqueeze(1)
    if optional.any():
        cost = (output.gate_mask.float() * costs * optional.float()).sum() / (
            optional.sum().clamp_min(1))
    else:
        cost = output.q.sum() * 0.0
    del hard_regret, full_arg, gated_arg
    return mse + lambda_regret * regret_loss + bce + lambda_cost * cost


def gate_diagnostics(
    output: AETHEROutput,
    *,
    token_costs: torch.Tensor | None = None,
) -> dict[str, float]:
    """Report hard/soft gate behavior and admitted evidence cost."""
    legal = output.legal_mask.bool()
    token_valid = output.token_mask.bool()
    optional = token_valid.unsqueeze(1) & ~output.mandatory.unsqueeze(1)
    accepted = output.gate_mask.bool() & optional
    optional_count = int(optional.sum().item())
    # Costs are evidence-read/decode costs, not claimed network transmission
    # savings.  Report both the admitted optional cost and the full optional
    # set so the gate ablation has an auditable resource denominator.
    if token_costs is None:
        evidence_cost = torch.ones_like(output.gate_mask, dtype=torch.float32)
    else:
        evidence_cost = token_costs
        if evidence_cost.ndim == 1:
            evidence_cost = evidence_cost.view(1, 1, -1)
        if evidence_cost.ndim == 2:
            evidence_cost = evidence_cost.unsqueeze(1)
        evidence_cost = torch.broadcast_to(
            evidence_cost, output.gate_mask.shape).to(output.gate_mask.dtype)
    if optional_count:
        admitted_cost = (output.gate_mask.float() * evidence_cost
                         * optional.float()).sum()
        all_optional_cost = (evidence_cost * optional.float()).sum()
    else:
        admitted_cost = output.gate_mask.float().sum() * 0.0
        all_optional_cost = output.gate_mask.float().sum() * 0.0
    full_scores = output.u_full.detach().masked_fill(~legal, -1e9)
    gated_scores = output.u_gated.detach().masked_fill(~legal, -1e9)
    full_top = full_scores.max(dim=-1).values
    full_arg = full_scores.argmax(dim=-1)
    gated_arg = gated_scores.argmax(dim=-1)
    gated_full_value = full_scores.gather(
        -1, gated_arg.unsqueeze(-1)).squeeze(-1)
    hard_regret = torch.clamp(full_top - gated_full_value, min=0.0)
    agreement = (full_arg == gated_arg).float().mean()
    temperature = output.config.temperature if output.config is not None else 1.0
    soft_scores = output.u_gated_soft.detach().masked_fill(~legal, -1e9)
    soft_probs = torch.softmax(soft_scores / temperature, dim=-1)
    soft_regret = (soft_probs * (
        full_top.unsqueeze(-1) - full_scores)).sum(dim=-1)
    return {
        "optional_admission": (float(accepted.float().sum()) / optional_count
                                if optional_count else 0.0),
        "hard_regret_mean": float(hard_regret.mean()),
        "soft_regret_mean": float(soft_regret.mean()),
        "top_action_agreement": float(agreement),
        "mandatory_violation": float((
            output.mandatory.unsqueeze(1) & ~output.gate_mask.bool()).sum()),
        "admitted_optional_slots": float(accepted.float().sum()),
        "all_optional_slots": float(optional.float().sum()),
        "admitted_optional_cost": float(admitted_cost),
        "all_optional_cost": float(all_optional_cost),
    }


def _normalize_behavior_probs(
    policy_probs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    if policy_probs.shape != legal.shape:
        raise ValueError("policy_probs and legal mask must have identical shape")
    legal = legal.bool()
    if not legal.any(dim=-1).all():
        raise ValueError("every row needs a legal action")
    if not torch.isfinite(policy_probs).all():
        raise ValueError("behavior probabilities must be finite")
    if (policy_probs < 0).any():
        raise ValueError("behavior probabilities must be non-negative")
    probs = policy_probs.masked_fill(~legal, 0.0)
    totals = probs.sum(dim=-1, keepdim=True)
    if (totals <= 0).any():
        raise ValueError("behavior probabilities must have legal mass")
    return probs / totals


def local_advantages(
    self_values: torch.Tensor,
    legal_mask: torch.Tensor,
    policy_probs: torch.Tensor,
) -> torch.Tensor:
    """A_self(a)=Q(a)-sum_a' pi_beh(a')Q(a')."""
    legal = legal_mask.bool()
    normalized = _normalize_behavior_probs(policy_probs, legal)
    masked = self_values.masked_fill(~legal, 0.0)
    baseline = (masked * normalized).sum(dim=-1, keepdim=True)
    return (masked - baseline).masked_fill(~legal, 0.0)


@dataclass(frozen=True)
class CounterfactualAdvantage:
    team_advantage: torch.Tensor
    self_advantage: torch.Tensor
    externality_target: torch.Tensor
    team_baseline: torch.Tensor
    self_baseline: torch.Tensor


def counterfactual_advantage_algebra(
    team_values: torch.Tensor,
    self_values: torch.Tensor,
    legal_mask: torch.Tensor,
    behavior_probs: torch.Tensor,
) -> CounterfactualAdvantage:
    """Compute A_team, A_self, and e_target without mixing their objectives.

    The center is the actual behavior distribution, including any exploration
    mixture supplied by the caller.  Illegal probabilities are removed and the
    legal mass is renormalized; the caller remains responsible for recording the
    original behavior distribution as provenance.
    """
    if team_values.shape != self_values.shape:
        raise ValueError("team and self values must have identical shape")
    legal = legal_mask.bool()
    if team_values.shape != legal.shape:
        raise ValueError("legal mask must match value shape")
    normalized = _normalize_behavior_probs(behavior_probs, legal)
    team_masked = team_values.masked_fill(~legal, 0.0)
    self_masked = self_values.masked_fill(~legal, 0.0)
    team_base = (team_masked * normalized).sum(dim=-1, keepdim=True)
    self_base = (self_masked * normalized).sum(dim=-1, keepdim=True)
    team_adv = (team_masked - team_base).masked_fill(~legal, 0.0)
    self_adv = (self_masked - self_base).masked_fill(~legal, 0.0)
    return CounterfactualAdvantage(
        team_advantage=team_adv,
        self_advantage=self_adv,
        externality_target=(team_adv - self_adv).detach(),
        team_baseline=team_base,
        self_baseline=self_base,
    )


def team_advantages(
    critic_values: torch.Tensor,
    legal_mask: torch.Tensor,
    policy_probs: torch.Tensor,
) -> torch.Tensor:
    """Counterfactual team advantage A(S,a)-Σπ(a')C(S,a')."""
    legal = legal_mask.bool()
    normalized = _normalize_behavior_probs(policy_probs, legal)
    masked = critic_values.masked_fill(~legal, 0.0)
    return (masked - (masked * normalized).sum(
        dim=-1, keepdim=True)).masked_fill(~legal, 0.0)


def team_td_target(
    team_reward: torch.Tensor,
    next_values: torch.Tensor,
    next_legal_mask: torch.Tensor,
    next_policy_probs: torch.Tensor,
    done_global: torch.Tensor,
    *,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Event-stream central target C=r_team+gamma(1-done)E_pi C_next."""
    if gamma < 0 or not isfinite(float(gamma)):
        raise ValueError("gamma must be finite and >= 0")
    legal = next_legal_mask.bool()
    probs = _normalize_behavior_probs(next_policy_probs, legal)
    expected = (next_values.masked_fill(~legal, 0.0) * probs).sum(
        dim=-1)
    done = done_global.to(dtype=team_reward.dtype)
    return team_reward + gamma * (1.0 - done) * expected


def central_critic_action_values(
    critic: "AETHERCentralCritic",
    global_state: torch.Tensor,
    legal_mask: torch.Tensor,
    action_context: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate C(S,g_a,a) for every action from the real training state."""
    legal = legal_mask.bool()
    if global_state.ndim == 1:
        global_state = global_state.unsqueeze(0)
    batch = global_state.shape[0]
    if legal.shape != (batch, len(ACTIONS)):
        raise ValueError("legal_mask must be [B,5]")
    onehot = torch.eye(
        len(ACTIONS), device=global_state.device, dtype=global_state.dtype)
    onehot = onehot.unsqueeze(0).expand(batch, -1, -1)
    if action_context is not None:
        if action_context.ndim == 2:
            action_context = action_context.unsqueeze(1).expand(
                -1, len(ACTIONS), -1)
        if action_context.ndim != 3 or action_context.shape[:2] != (
                batch, len(ACTIONS)):
            raise ValueError("action_context must be [B,5,C]")
    values = critic(global_state, onehot, action_context=action_context)
    return values.masked_fill(~legal, 0.0)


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


@dataclass(frozen=True)
class AETHERPairedOutcome:
    """One externally reproduced focal action and its full-cohort cost."""

    decision_key: str
    action: str
    cohort_cost: float
    provenance: str

    def validate(self) -> None:
        if not self.decision_key or not self.provenance:
            raise ValueError("paired outcome needs decision and provenance ids")
        if self.action not in ACTIONS:
            raise ValueError("paired outcome action outside action space")
        if not isfinite(float(self.cohort_cost)):
            raise ValueError("paired outcome cost must be finite")


@dataclass(frozen=True)
class AETHERCalibratedTeamAdvantage:
    decision_key: str
    action: str
    team_advantage: float
    centered: bool
    provenance: str


def independent_paired_calibration_targets(
    outcomes: Sequence[AETHERPairedOutcome],
    *,
    legal_actions: Sequence[str],
    behavior_probs: Sequence[float] | None,
    exact_prefix_identity: bool,
    paired_rng_identity: str | None,
    provenance: str,
) -> list[AETHERCalibratedTeamAdvantage]:
    """Form action team advantages from verified paired kernel outcomes.

    This is deliberately an offline data-contract operator.  It does not
    claim that a caller reproduced the native decision prefix or paired RNG;
    those facts must be supplied explicitly.  A complete legal-action set is
    centered under ``behavior_probs``.  A two-arm subset yields a pair
    contrast and is marked non-centered so it cannot masquerade as a full
    counterfactual target.
    """
    if not exact_prefix_identity or not paired_rng_identity or not provenance:
        raise ValueError(
            "paired calibration requires exact prefix, paired RNG, and provenance")
    legal = tuple(str(action) for action in legal_actions)
    if not legal or len(legal) != len(set(legal)) \
            or any(action not in ACTIONS for action in legal):
        raise ValueError("legal_actions must be unique declared actions")
    if not outcomes:
        raise ValueError("paired calibration needs at least one outcome")
    by_action: dict[str, float] = {}
    outcome_by_action: dict[str, AETHERPairedOutcome] = {}
    for outcome in outcomes:
        outcome.validate()
        if outcome.action in by_action:
            raise ValueError("duplicate paired action for one decision")
        if outcome.action not in legal:
            raise ValueError("paired outcome action is not declared legal")
        by_action[outcome.action] = float(outcome.cohort_cost)
        outcome_by_action[outcome.action] = outcome
    keys = {outcome.decision_key for outcome in outcomes}
    if len(keys) != 1:
        raise ValueError("one calibration contrast must bind one decision")
    decision_key = next(iter(keys))
    complete = set(by_action) == set(legal)
    if complete:
        if behavior_probs is None or len(behavior_probs) != len(ACTIONS):
            raise ValueError("complete calibration needs behavior probabilities")
        legal_probs = {
            action: float(behavior_probs[ACTIONS.index(action)])
            for action in legal}
        if any(value < 0 or not isfinite(value) for value in legal_probs.values()):
            raise ValueError("behavior probabilities must be finite/non-negative")
        mass = sum(legal_probs.values())
        if mass <= 0:
            raise ValueError("behavior probabilities have no legal mass")
        legal_probs = {action: value / mass for action, value in legal_probs.items()}
        baseline = sum(legal_probs[action] * by_action[action] for action in legal)
        return [
            AETHERCalibratedTeamAdvantage(
                decision_key=decision_key,
                action=action,
                team_advantage=baseline - by_action[action],
                centered=True,
                provenance=f"{provenance}:{outcome_by_action[action].provenance}",
            )
            for action in sorted(by_action)
        ]
    if len(by_action) != 2:
        raise ValueError("incomplete calibration is supported only for a two-arm pair")
    reference_action = legal[0]
    if reference_action not in by_action:
        raise ValueError("pair contrast must include the declared reference action")
    reference_cost = by_action[reference_action]
    return [
        AETHERCalibratedTeamAdvantage(
            decision_key=decision_key,
            action=action,
            team_advantage=reference_cost - cost,
            centered=False,
            provenance=f"{provenance}:{outcome_by_action[action].provenance}",
        )
        for action, cost in sorted(by_action.items())
    ]


@dataclass(frozen=True)
class AETHERTeamInterval:
    """One real global-event interval for central-critic training.

    The next state is the next committed global decision, not the next hop of
    the same packet.  Team reward is therefore assigned exactly once to this
    interval and is never copied into overlapping packet transitions.
    """

    run_id: str
    rollout_id: int
    event_seq: int
    decision_id: int
    pid: int
    cohort_id: str
    state: tuple[float, ...]
    next_state: tuple[float, ...]
    action_index: int
    behavior_probs: tuple[float, ...]
    team_reward: float
    done_global: bool
    action_context: tuple[float, ...] = ()
    next_action_context: tuple[float, ...] = ()
    legal_mask: tuple[bool, ...] = ()
    next_legal_mask: tuple[bool, ...] = ()
    actor_state: tuple[float, ...] = ()
    next_actor_state: tuple[float, ...] = ()
    action_contexts: tuple[tuple[float, ...], ...] = ()
    next_action_contexts: tuple[tuple[float, ...], ...] = ()
    next_behavior_probs: tuple[float, ...] = ()

    def validate(self) -> None:
        if not self.run_id or not self.cohort_id:
            raise ValueError("team interval needs run and cohort ids")
        if min(self.rollout_id, self.event_seq, self.decision_id, self.pid) < -1:
            raise ValueError("team interval identity contains invalid negative value")
        if self.action_index < 0 or self.action_index >= len(ACTIONS):
            raise ValueError("team interval action is outside action space")
        if len(self.state) != len(self.next_state):
            raise ValueError("team interval state dimensions differ")
        if len(self.behavior_probs) != len(ACTIONS):
            raise ValueError("behavior_probs must contain five entries")
        if not all(isfinite(float(x)) for x in self.behavior_probs):
            raise ValueError("behavior_probs must be finite")
        if any(float(x) < 0 for x in self.behavior_probs):
            raise ValueError("behavior_probs must be non-negative")
        if abs(sum(float(x) for x in self.behavior_probs) - 1.0) > 1e-5:
            raise ValueError("behavior_probs must sum to one")
        if not all(isfinite(float(x)) for x in self.state):
            raise ValueError("team state must be finite")
        if not all(isfinite(float(x)) for x in self.next_state):
            raise ValueError("next team state must be finite")
        if not isfinite(float(self.team_reward)):
            raise ValueError("team_reward must be finite")
        for name in ("legal_mask", "next_legal_mask", "next_behavior_probs"):
            value = getattr(self, name)
            if value and len(value) != len(ACTIONS):
                raise ValueError(f"{name} must contain five entries")
        for name in ("action_contexts", "next_action_contexts"):
            value = getattr(self, name)
            if value and len(value) != len(ACTIONS):
                raise ValueError(f"{name} must contain five rows")
        for name in ("actor_state", "next_actor_state"):
            value = getattr(self, name)
            if value and not all(isfinite(float(x)) for x in value):
                raise ValueError(f"{name} must be finite")
        if self.next_behavior_probs and (
                any(float(x) < 0 for x in self.next_behavior_probs)
                or abs(sum(float(x) for x in self.next_behavior_probs) - 1.0) > 1e-5):
            raise ValueError("next_behavior_probs must form a distribution")


class AETHERTeamIntervalBuffer:
    """Append-only global-event interval buffer with explicit identity checks.

    Team rewards belong to the interval between consecutive global decisions.
    The buffer rejects duplicate/overlapping event identities and at most one
    global terminal marker per ``(run_id, rollout_id)`` stream.  It does not
    pretend that packet-local next hops are global next events.
    """

    def __init__(self) -> None:
        self._intervals: list[AETHERTeamInterval] = []
        self._seen: set[tuple[str, int, int, int, int]] = set()
        self._last_event: dict[tuple[str, int], int] = {}
        self._terminal_seen: set[tuple[str, int]] = set()

    def add(self, interval: AETHERTeamInterval) -> None:
        interval.validate()
        key = (interval.run_id, interval.rollout_id, interval.event_seq,
               interval.decision_id, interval.pid)
        if key in self._seen:
            raise ValueError("duplicate team interval identity")
        stream = (interval.run_id, interval.rollout_id)
        last = self._last_event.get(stream)
        if last is not None and interval.event_seq <= last:
            raise ValueError("team intervals overlap or are out of event order")
        if interval.done_global:
            if stream in self._terminal_seen:
                raise ValueError("global terminal reward was already settled")
            self._terminal_seen.add(stream)
        self._seen.add(key)
        self._last_event[stream] = interval.event_seq
        self._intervals.append(interval)

    def __len__(self) -> int:
        return len(self._intervals)

    @property
    def intervals(self) -> tuple[AETHERTeamInterval, ...]:
        return tuple(self._intervals)


@dataclass(frozen=True)
class AETHERGlobalBudget:
    """Frozen global budget interface for one unattended training world."""

    max_train_steps: int | None = None
    max_transitions: int | None = None
    max_episodes: int | None = None
    max_wall_s: float | None = None

    def validate(self) -> None:
        for name in ("max_train_steps", "max_transitions", "max_episodes"):
            value = getattr(self, name)
            if value is not None and (
                    isinstance(value, bool) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        if self.max_wall_s is not None and (
                not isfinite(float(self.max_wall_s)) or self.max_wall_s < 0):
            raise ValueError("max_wall_s must be finite and non-negative")

    def exhausted(self, *, train_steps: int = 0, transitions: int = 0,
                  episodes: int = 0, wall_s: float = 0.0) -> bool:
        self.validate()
        checks = (
            (self.max_train_steps, train_steps),
            (self.max_transitions, transitions),
            (self.max_episodes, episodes),
            (self.max_wall_s, wall_s),
        )
        return any(limit is not None and used >= limit for limit, used in checks)


@dataclass(frozen=True)
class AETHERTeamBatch:
    """Tensor contract for a team-event training batch."""

    global_state: torch.Tensor
    next_global_state: torch.Tensor
    action_onehot: torch.Tensor
    behavior_probs: torch.Tensor
    team_reward: torch.Tensor
    done_global: torch.Tensor
    legal_mask: torch.Tensor
    next_legal_mask: torch.Tensor
    next_policy_probs: torch.Tensor
    action_context: torch.Tensor | None = None
    next_action_context: torch.Tensor | None = None

    def validate(self) -> None:
        if self.global_state.ndim != 2:
            raise ValueError("global_state must be [B,S]")
        b = self.global_state.shape[0]
        if self.next_global_state.shape != self.global_state.shape:
            raise ValueError("next_global_state must match global_state")
        if self.action_onehot.shape != (b, len(ACTIONS)):
            raise ValueError("action_onehot must be [B,5]")
        if self.behavior_probs.shape != (b, len(ACTIONS)):
            raise ValueError("behavior_probs must be [B,5]")
        if self.team_reward.shape != (b,) or self.done_global.shape != (b,):
            raise ValueError("team reward/done must be [B]")
        if not torch.isfinite(self.behavior_probs).all() \
                or (self.behavior_probs < 0).any():
            raise ValueError("behavior_probs must be finite and non-negative")
        if not torch.allclose(self.behavior_probs.sum(dim=-1),
                              torch.ones(b, device=self.behavior_probs.device,
                                         dtype=self.behavior_probs.dtype)):
            raise ValueError("behavior_probs must sum to one")
        if self.legal_mask.shape != (b, len(ACTIONS)) \
                or self.next_legal_mask.shape != (b, len(ACTIONS)):
            raise ValueError("legal masks must be [B,5]")
        if self.next_policy_probs.shape != (b, len(ACTIONS)):
            raise ValueError("next_policy_probs must be [B,5]")
        if not torch.allclose(
                self.action_onehot.sum(dim=-1),
                torch.ones(b, device=self.action_onehot.device,
                           dtype=self.action_onehot.dtype)):
            raise ValueError("every team batch row needs one selected action")
        if self.action_context is not None and self.action_context.shape[0] != b:
            raise ValueError("action_context batch dimension mismatch")
        if self.next_action_context is not None \
                and self.next_action_context.shape[0] != b:
            raise ValueError("next_action_context batch dimension mismatch")


class AETHERCentralCritic(nn.Module):
    """Training-only action-conditioned team critic.

    The input is ``C(S_pre, g_a, a)``: a privileged global state, optional
    per-action resource/egress context (``g_a``), and a real action one-hot.
    It is intentionally absent from ``AETHERPolicy`` and from the online
    deployment state dict.
    """

    def __init__(
        self,
        state_dim: int = 64,
        hidden_dim: int = 96,
        action_context_dim: int = 0,
    ):
        super().__init__()
        if state_dim <= 0 or hidden_dim <= 0:
            raise ValueError("critic dimensions must be positive")
        if action_context_dim < 0:
            raise ValueError("action_context_dim must be >= 0")
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_context_dim = int(action_context_dim)
        if action_context_dim:
            self.context_proj = nn.Sequential(
                nn.Linear(action_context_dim, hidden_dim), nn.SiLU())
        else:
            self.context_proj = None
        input_dim = state_dim + len(ACTIONS) + (
            hidden_dim if self.context_proj is not None else 0)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1))

    def _align(
        self,
        state: torch.Tensor,
        action_onehot: torch.Tensor,
        action_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if action_onehot.ndim == 1:
            action_onehot = action_onehot.unsqueeze(0)
        if state.shape[-1] != self.state_dim:
            raise ValueError("central critic state dimension mismatch")
        if action_onehot.shape[-1] != len(ACTIONS):
            raise ValueError("central critic action onehot dimension mismatch")
        if state.ndim == 2 and action_onehot.ndim == 3:
            state = state.unsqueeze(1).expand(
                -1, action_onehot.shape[1], -1)
        if action_onehot.ndim == 2 and state.ndim == 3:
            action_onehot = action_onehot.unsqueeze(1).expand(
                -1, state.shape[1], -1)
        if state.shape[:-1] != action_onehot.shape[:-1]:
            raise ValueError("central critic state/action batch mismatch")
        if action_context is not None:
            if action_context.ndim == 1:
                action_context = action_context.unsqueeze(0)
            if action_context.ndim == 2 and action_onehot.ndim == 3:
                action_context = action_context.unsqueeze(1).expand(
                    -1, action_onehot.shape[1], -1)
            if action_context.shape[:-1] != action_onehot.shape[:-1]:
                raise ValueError("central critic action context batch mismatch")
            if self.context_proj is not None \
                    and action_context.shape[-1] != self.action_context_dim:
                raise ValueError("central critic action context dimension mismatch")
        elif self.context_proj is not None:
            raise ValueError("action_context is required by this critic")
        if action_context is not None and self.context_proj is None:
            raise ValueError("critic was constructed without action_context_dim")
        rows = action_onehot.sum(dim=-1)
        if not torch.allclose(rows, torch.ones_like(rows)):
            raise ValueError("every central critic row needs one selected action")
        return state, action_onehot, action_context

    def forward(
        self,
        state: torch.Tensor,
        action_onehot: torch.Tensor,
        action_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        state, action_onehot, action_context = self._align(
            state, action_onehot, action_context)
        pieces = [state, action_onehot]
        if action_context is not None:
            pieces.append(self.context_proj(action_context))
        return self.net(torch.cat(pieces, dim=-1)).squeeze(-1)


def legal_policy_probs(scores: torch.Tensor, legal_mask: torch.Tensor,
                       *, temperature: float = 1.0) -> torch.Tensor:
    """Strict legal-action probability operator used by online inference."""
    if scores.shape != legal_mask.shape:
        raise ValueError("scores and legal mask must have identical shape")
    if not legal_mask.bool().any(dim=-1).all():
        raise ValueError("every decision needs a legal action")
    if temperature <= 0 or not isfinite(float(temperature)):
        raise ValueError("temperature must be finite and > 0")
    masked = scores.masked_fill(~legal_mask.bool(), -torch.inf)
    return torch.softmax(masked / temperature, dim=-1)


class AETHERPolicy:
    """Online deployment policy; contains no central critic or privileged state."""

    name = "AETHER-RL"

    def __init__(
        self,
        actor: AETHERActor | None = None,
        *,
        deterministic: bool = True,
        seed: int = 0,
    ):
        self.actor = actor or AETHERActor()
        self.actor.eval()
        self.deterministic = deterministic
        self.generator = torch.Generator().manual_seed(seed)
        self.decision_traces: dict[int, Mapping[str, object]] = {}

    def deployment_state_dict(self) -> dict[str, Any]:
        """Only the online actor and its frozen schema are deployable."""
        return {
            "actor": self.actor.state_dict(),
            "action_order": ACTIONS,
            "config": self.actor.config,
            "deterministic": self.deterministic,
            "evidence_schema": "aether-evidence/v2-source-confidence-future-conflict",
        }

    def act(self, obs: DecisionObservation) -> RoutingDecision:
        tokens = build_evidence_tokens(
            obs, max_tokens=self.actor.config.max_tokens)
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
            action = int(legal_actions[
                int(torch.argmax(scores[legal_actions]).item())].item())
        else:
            probs_action = torch.softmax(scores, dim=-1)
            action = int(torch.multinomial(
                probs_action, 1, generator=self.generator).item())
        candidate_index = candidate_for_action[action]
        action_probs = legal_policy_probs(scores, legal)
        probs_candidates = [0.0] * len(obs.candidates)
        for a, cidx in candidate_for_action.items():
            probs_candidates[cidx] = float(action_probs[a])
        legal_gate = out.gate_mask[0, legal]
        gate_fraction = float(legal_gate.float().mean()) if legal_gate.numel() else 0.0
        self.decision_traces[obs.decision_id] = {
            "observation": obs, "tokens": tokens, "batch": batch,
            "output": out, "legal_mask": legal.clone(),
            "selected_action_slot": action,
        }
        return RoutingDecision(
            action_index=candidate_index,
            direction=obs.candidates[candidate_index].direction,
            probabilities=tuple(probs_candidates),
            log_probability=float(torch.log(
                action_probs[action].clamp_min(1e-30))),
            auxiliary={
                "aether_gate_fraction": gate_fraction,
                "aether_action": ACTIONS[action],
                "source_faithful": self.actor.config.source_faithful,
                "behaviour_policy": "argmax" if self.deterministic else "softmax_sample",
            },
        )
