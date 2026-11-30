"""Legal native-kernel observations for the four candidate models.

Input is the sanitized ``LocalForwardView`` built by the kernel.  The adapter
does not receive live cache, topology, endpoint or packet objects, and it never
consults future packet fates.  Missing advertised fields stay missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import zlib
import numpy as np

K = 4
CORRIDOR_M = 4
PAIR_M = 3
PAIR_R = 2
AETHER_MAX_TOKENS = 32
OBSERVATION_SCHEMA = "leo-sim-four-routing-observation/v5"
RESOURCE_IDENTITY_START = 4
RESOURCE_IDENTITY_END = RESOURCE_IDENTITY_START + 3 * K
DECISION_META_START = RESOURCE_IDENTITY_END
META_WIDTH = DECISION_META_START + 3

CONTRACT_PA_MSC_DMD = "PA_MSC_DMD_V1"
CONTRACT_IPA_PMC_MIRROR = "IPA_PMC_MIRROR_V1"
CONTRACT_PA_MSC_PAIR = "PA_MSC_PAIR_V1"
CONTRACT_AETHER = "AETHER_V1"

FOUR_ROUTING_CONTRACTS = (
    CONTRACT_PA_MSC_DMD,
    CONTRACT_IPA_PMC_MIRROR,
    CONTRACT_PA_MSC_PAIR,
    CONTRACT_AETHER,
)

DIRECTIONS = ("N", "S", "E", "W")


@dataclass(frozen=True)
class StateLayout:
    names: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    widths: tuple[int, ...]

    @property
    def width(self) -> int:
        return sum(self.widths)


def _layout(*entries):
    names, shapes, widths = zip(*entries)
    return StateLayout(tuple(names), tuple(shapes), tuple(widths))


LAYOUTS = {
    CONTRACT_PA_MSC_DMD: _layout(
        ("res_phys_resid", (K, CORRIDOR_M, 17), K * CORRIDOR_M * 17),
        ("cand_ctx", (K, 8), K * 8),
        ("pair_rel", (K, K, 5), K * K * 5),
        ("cand_mask", (K,), K),
        ("legal", (K,), K),
        ("candidate_direction_ids", (K,), K),
        ("meta", (META_WIDTH,), META_WIDTH),
    ),
    CONTRACT_IPA_PMC_MIRROR: _layout(
        ("raw_res_base", (K, CORRIDOR_M, 10), K * CORRIDOR_M * 10),
        ("inflight_self", (K, CORRIDOR_M), K * CORRIDOR_M),
        ("link_prop_ms", (K, CORRIDOR_M), K * CORRIDOR_M),
        ("link_maxq_ms", (K, CORRIDOR_M), K * CORRIDOR_M),
        ("link_tx_ms", (K, CORRIDOR_M), K * CORRIDOR_M),
        ("ref_tx_ms", (K, CORRIDOR_M), K * CORRIDOR_M),
        ("earliest_eta_ms", (K, CORRIDOR_M), K * CORRIDOR_M),
        ("cand_struct", (K, 8), K * 8),
        ("pair_rel", (K, K, 4), K * K * 4),
        ("cand_mask", (K,), K),
        ("pkt_age_ms", (), 1),
        ("rem_phys_ms", (K,), K),
        ("legal", (K,), K),
        ("candidate_direction_ids", (K,), K),
        ("meta", (META_WIDTH,), META_WIDTH),
    ),
    CONTRACT_PA_MSC_PAIR: _layout(
        ("x", (K, PAIR_R, PAIR_M, 24), K * PAIR_R * PAIR_M * 24),
        ("ctx", (K, 6), K * 6),
        ("resource_mask", (K, PAIR_R, PAIR_M), K * PAIR_R * PAIR_M),
        ("scenario_mask", (K, PAIR_R), K * PAIR_R),
        ("cand_mask", (K,), K),
        ("suffix", (K, PAIR_R), K * PAIR_R),
        ("fallback_cost", (K,), K),
        ("legal", (K,), K),
        ("candidate_direction_ids", (K,), K),
        ("meta", (META_WIDTH,), META_WIDTH),
    ),
    CONTRACT_AETHER: _layout(
        ("token_values", (AETHER_MAX_TOKENS, 32), AETHER_MAX_TOKENS * 32),
        ("token_kinds", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_mask", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_mandatory", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_direction_ids", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_hops", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_versions", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_ages", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_costs", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_valid_remaining", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_source_hashes", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_confidence_ids", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_known_future", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("token_conflict", (AETHER_MAX_TOKENS,), AETHER_MAX_TOKENS),
        ("legal", (5,), 5),
        ("candidate_direction_ids", (K,), K),
        ("meta", (META_WIDTH,), META_WIDTH),
    ),
}

CONTRACT_DIMS = {name: layout.width for name, layout in LAYOUTS.items()}


def _action_index(direction: str) -> int:
    return {"deliver": 0, "N": 1, "S": 2, "E": 3, "W": 4}[direction]


def _direction_id(direction: str | None) -> int:
    return {"N": 1, "S": 2, "E": 3, "W": 4}.get(direction or "", 0)


def _meta(view, candidates, *, decision_id: int | None = None,
          hop_index: int = 0) -> np.ndarray:
    decision_id = -1 if decision_id is None else int(decision_id)
    if decision_id < 0:
        decision_low = decision_high = -1.0
    else:
        decision_low = float(decision_id & 0xFFFF)
        decision_high = float(decision_id >> 16)
    identities = np.zeros((K, 3), dtype=np.float32)
    for i, candidate in enumerate(candidates):
        identities[i] = (
            _direction_id(candidate.direction), float(candidate.peer),
            float(candidate.corridor[0].link.generation))
    return np.concatenate((np.asarray([
        float(view.sat),
        float(zlib.crc32(str(view.dst).encode("utf-8")) & 0xFFFFFFFF),
        float(view.now), float(view.pid),
    ], dtype=np.float32), identities.reshape(-1), np.asarray([
        decision_low, decision_high, float(hop_index)], dtype=np.float32)))


def _port_candidate(payload, view, direction: str, index: int):
    from .contracts import CandidateObservation, CorridorResource, LinkSnapshot
    port = payload["port"]
    if port.peer is None or port.rate_bps <= 0:
        return None
    capacity = max(1, int(round(view.queue_capacity_packets * view.bits)))
    observed_at = (view.now if port.generated_at is None else float(port.generated_at))
    received_at = (view.now if port.received_at is None else float(port.received_at))
    local = LinkSnapshot(
        resource_id=f"isl:{view.sat}:{port.peer}:{direction}:g{port.generation}",
        generation=int(port.generation), observed_at=observed_at,
        received_at=view.now, valid_until=None,
        rate_bps=float(port.rate_bps), queue_capacity_bits=capacity,
        data_wait_bits=float(port.queue_bits),
        control_wait_bits=float(port.control_queue_bits),
        current_residual_bits=port.residual_bits,
        propagation_s=float(port.propagation_s),
        remaining_contact_s=port.remaining_contact_s,
        available=bool(port.up), local=True,
        observed_arrival_bps=None,
    )
    corridor = [CorridorResource(
        link=local, hop_index=0, direction=direction, peer=int(port.peer),
        query_time_s=float(view.now), horizon_s=0.1,
        valid=bool(port.up), missing_reason=None if port.up else "link_unavailable",
    )]
    path_resources = {local.resource_id}
    physical_remaining = float(port.propagation_s)
    remote_choices = []
    for report_direction, edge in zip(DIRECTIONS, port.reports):
        if edge is not None and edge.rate_bps > 0:
            remote_choices.append((edge.remaining_hops if edge.remaining_hops is not None else 10**9,
                                   DIRECTIONS.index(report_direction), report_direction, edge))
    remote_choices.sort(key=lambda item: (item[0], item[1]))
    if remote_choices and len(corridor) < CORRIDOR_M:
        _rank, _tie, remote_dir, edge = remote_choices[0]
        residual = None
        if edge.work_bits is not None:
            residual = max(0.0, float(edge.work_bits) - float(edge.queue_bits))
        remote = LinkSnapshot(
            resource_id=(
                f"isl:{port.peer}:{edge.peer}:{remote_dir}:g{edge.generation}"),
            generation=int(edge.generation), observed_at=observed_at,
            received_at=received_at,
            valid_until=None if port.expires_at is None else float(port.expires_at),
            rate_bps=float(edge.rate_bps), queue_capacity_bits=capacity,
            data_wait_bits=float(edge.queue_bits),
            control_wait_bits=None, current_residual_bits=residual,
            propagation_s=float(edge.propagation_s),
            remaining_contact_s=None, available=None, local=False,
            observed_arrival_bps=None,
        )
        corridor.append(CorridorResource(
            link=remote, hop_index=1, direction=remote_dir, peer=int(edge.peer),
            query_time_s=float(view.now) + float(port.propagation_s),
            horizon_s=0.1, valid=True, missing_reason=None,
        ))
        path_resources.add(remote.resource_id)
        physical_remaining += float(edge.propagation_s)
    if payload.get("physical_remaining_s") is not None:
        physical_remaining = (
            float(payload["physical_remaining_s"]) + float(port.propagation_s))
    hops = int(port.hops) if port.hops is not None else max(1, view.hops_taken + 1)
    return CandidateObservation(
        action_index=index, direction=direction, peer=int(port.peer),
        resource_id=local.resource_id,
        path_nodes=(view.sat, int(port.peer)),
        path_resources=frozenset(path_resources), corridor=tuple(corridor),
        remaining_hops=max(0, hops), physical_remaining_s=physical_remaining,
    )


def _decision_observation(view):
    from .contracts import DecisionObservation, LinkSnapshot
    ports_by_direction = dict(zip(DIRECTIONS, view.ports))
    candidate_payloads = []
    candidates = []
    physical = getattr(view, "physical_remaining_s_by_peer", None)
    for direction in DIRECTIONS:
        port = ports_by_direction.get(direction)
        if port is None:
            continue
        payload = {"port": port}
        if physical is not None and port.peer is not None:
            payload["physical_remaining_s"] = physical.get(int(port.peer))
        candidate = _port_candidate(payload, view, direction, len(candidates))
        if candidate is not None:
            candidates.append(candidate)
            candidate_payloads.append(payload)
    legal = tuple(str(x) for x in view.legal)
    history = {}
    for candidate, payload in zip(candidates, candidate_payloads):
        if len(candidate.corridor) < 2:
            continue
        port = payload["port"]
        remote = candidate.corridor[1]
        remote_dir = remote.direction
        remote_peer = remote.peer
        snapshots = []
        capacity = int(round(view.queue_capacity_packets * view.bits))
        for sample in port.observations:
            if sample.received_at > view.now:
                continue
            for report_direction, edge in zip(DIRECTIONS, sample.reports):
                if edge is None or                         str(report_direction) != str(remote_dir) or                         int(edge.peer) != int(remote_peer):
                    continue
                residual = None
                if edge.work_bits is not None:
                    residual = max(0.0, float(edge.work_bits)
                                   - float(edge.queue_bits))
                snapshots.append(LinkSnapshot(
                    resource_id=(
                        f"isl:{int(port.peer)}:{int(edge.peer)}:"
                        f"{remote_dir}:g{int(edge.generation)}"),
                    generation=int(edge.generation),
                    observed_at=float(sample.generated_at),
                    received_at=float(sample.received_at),
                    valid_until=float(sample.expires_at),
                    rate_bps=float(edge.rate_bps),
                    queue_capacity_bits=capacity,
                    data_wait_bits=float(edge.queue_bits),
                    control_wait_bits=None,
                    current_residual_bits=residual,
                    propagation_s=float(edge.propagation_s),
                    remaining_contact_s=None,
                    available=None,
                    local=False,
                ))
        snapshots.sort(key=lambda item: (
            item.observed_at, item.generation, item.resource_id))
        history[remote.link.resource_id] = tuple(snapshots[-8:])
    age = max(0.0, float(view.now) - float(view.emitted_at))
    return DecisionObservation(
        decision_id=int(view.pid), satellite=int(view.sat), now_s=float(view.now),
        destination=(__import__("zlib").crc32(str(view.dst).encode("utf-8"))
                     & 0x7FFFFFFF),
        packet_id=int(view.pid), packet_bits=int(view.bits),
        packet_generated_at_s=float(view.emitted_at), packet_age_s=age,
        visited_nodes=(int(view.sat),), candidates=tuple(candidates),
        local_control_wait_bits=sum(float(p.control_queue_bits) for p in view.ports),
        advertisement_history=history, topology_version=0,
    )


def _flatten(layout: StateLayout, **values) -> np.ndarray:
    parts = []
    for name, shape, width in zip(layout.names, layout.shapes, layout.widths):
        arr = np.asarray(values[name], dtype=np.float32).reshape(-1)
        if arr.size != width:
            raise ValueError(f"{name} width {arr.size} != {width}")
        parts.append(arr)
    out = np.concatenate(parts).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("candidate observation contains non-finite values")
    return out


def unpack_state(contract: str | StateLayout, state) -> dict[str, np.ndarray]:
    layout = contract if isinstance(contract, StateLayout) else LAYOUTS[contract]
    arr = np.asarray(state, dtype=np.float32).reshape(-1)
    if arr.size != layout.width:
        raise ValueError(f"state width {arr.size} != {layout.width}")
    out = {}
    offset = 0
    for name, shape, width in zip(layout.names, layout.shapes, layout.widths):
        out[name] = arr[offset:offset + width].reshape(shape)
        offset += width
    return out


def build_contract_observation(
    contract: str,
    view,
    *,
    variant: str = "full",
    decision_id: int | None = None,
    hop_index: int = 0,
    feature_config=None,
) -> np.ndarray:
    if contract not in LAYOUTS:
        raise ValueError(f"unknown four-routing contract {contract!r}")
    from .features import (
        FeatureConfig, build_evidence_tokens, build_ipa_inputs,
        build_pair_inputs, build_pa_msc_dmd_inputs, tokens_to_batch,
    )
    obs = _decision_observation(view)
    legal = np.zeros(K, dtype=np.float32)
    candidate_direction_ids = np.zeros(K, dtype=np.float32)
    for i, candidate in enumerate(obs.candidates):
        candidate_direction_ids[i] = _direction_id(candidate.direction)
        if candidate.direction in view.legal:
            legal[i] = 1.0
    meta = _meta(view, obs.candidates, decision_id=decision_id,
                 hop_index=hop_index)
    if contract == CONTRACT_PA_MSC_DMD:
        f = (build_pa_msc_dmd_inputs(obs) if feature_config is None
             else build_pa_msc_dmd_inputs(obs, feature_config))
        return _flatten(
            LAYOUTS[contract],
            res_phys_resid=f.res_phys_resid.numpy(),
            cand_ctx=f.cand_ctx.numpy(), pair_rel=f.pair_rel.numpy(),
            cand_mask=f.cand_mask.numpy().astype(np.float32), legal=legal,
            candidate_direction_ids=candidate_direction_ids, meta=meta)
    if contract == CONTRACT_IPA_PMC_MIRROR:
        f = (build_ipa_inputs(obs) if feature_config is None
             else build_ipa_inputs(obs, feature_config))
        return _flatten(
            LAYOUTS[contract],
            raw_res_base=f.raw_res_base.numpy(),
            inflight_self=f.inflight_self.numpy(),
            link_prop_ms=f.link_prop_ms.numpy(),
            link_maxq_ms=f.link_maxq_ms.numpy(),
            link_tx_ms=f.link_tx_ms.numpy(), ref_tx_ms=f.ref_tx_ms.numpy(),
            earliest_eta_ms=f.earliest_eta_ms.numpy(),
            cand_struct=f.cand_struct.numpy(), pair_rel=f.pair_rel.numpy(),
            cand_mask=f.cand_mask.numpy().astype(np.float32),
            pkt_age_ms=f.pkt_age_ms.numpy(), rem_phys_ms=f.rem_phys_ms.numpy(),
            legal=legal, candidate_direction_ids=candidate_direction_ids, meta=meta)
    if contract == CONTRACT_PA_MSC_PAIR:
        f = build_pair_inputs(
            obs,
            FeatureConfig() if feature_config is None else feature_config,
            certified_contract=True,
            recursive_eta=variant in {"upgrade", "full"})
        return _flatten(
            LAYOUTS[contract], x=f.x.numpy(), ctx=f.ctx.numpy(),
            resource_mask=f.resource_mask.numpy().astype(np.float32),
            scenario_mask=f.scenario_mask.numpy().astype(np.float32),
            cand_mask=f.cand_mask.numpy().astype(np.float32),
            suffix=f.suffix.numpy(), fallback_cost=f.fallback_cost.numpy(),
            legal=legal, candidate_direction_ids=candidate_direction_ids, meta=meta)
    tokens = build_evidence_tokens(
        obs, max_tokens=AETHER_MAX_TOKENS,
        feature_config=FeatureConfig() if feature_config is None else feature_config)
    batch = tokens_to_batch(
        tokens, max_tokens=AETHER_MAX_TOKENS, decision_time=obs.now_s)
    source_hashes = np.zeros(AETHER_MAX_TOKENS, dtype=np.float32)
    for index, source_id in enumerate(batch.source_ids):
        # 24 bits are exactly representable in float32.  A full 32-bit CRC
        # would be rounded above 2^24 and could collide before provenance is
        # reconstructed for the AETHER token batch.
        source_hashes[index] = float(
            zlib.crc32(source_id.encode("utf-8")) & 0xFFFFFF)
    legal5 = np.zeros(5, dtype=np.float32)
    for candidate in obs.candidates:
        if candidate.direction in view.legal:
            legal5[_action_index(candidate.direction)] = 1.0
    return _flatten(
        LAYOUTS[contract],
        token_values=batch.values.numpy(), token_kinds=batch.kinds.numpy().astype(np.float32),
        token_mask=batch.mask.numpy().astype(np.float32),
        token_mandatory=batch.mandatory.numpy().astype(np.float32),
        token_direction_ids=batch.direction_ids.numpy().astype(np.float32),
        token_hops=batch.hops.numpy().astype(np.float32),
        token_versions=batch.versions.numpy().astype(np.float32),
        token_ages=batch.ages.numpy().astype(np.float32),
        token_costs=batch.costs.numpy().astype(np.float32),
        token_valid_remaining=batch.valid_remaining.numpy().astype(np.float32),
        token_source_hashes=source_hashes,
        token_confidence_ids=(
            np.zeros(AETHER_MAX_TOKENS, dtype=np.float32)
            if batch.confidence_ids is None
            else batch.confidence_ids.numpy().astype(np.float32)),
        token_known_future=(
            np.zeros(AETHER_MAX_TOKENS, dtype=np.float32)
            if batch.known_future is None
            else batch.known_future.numpy().astype(np.float32)),
        token_conflict=(
            np.zeros(AETHER_MAX_TOKENS, dtype=np.float32)
            if batch.conflict is None
            else batch.conflict.numpy().astype(np.float32)),
        legal=legal5, candidate_direction_ids=candidate_direction_ids, meta=meta)
