"""V2.7 native edge modules: robust layout, OOD gate, and PyTorch/C++ parity."""
from __future__ import annotations

import math
import os
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from leo_fast.models import (
    EDGE_ROW_WIDTH,
    EDGE_ROW_WIDTH_ROBUST,
    EdgeTreeQNetwork,
    edge_ood_gate_values,
    edge_policy_actions,
    observation_width,
)

PROBE = Path(os.environ.get("LEO_INFERENCE_PROBE", "out/cpp20-release/inference_probe"))
HIDDEN1 = 16
HIDDEN2 = 12
ALPHA = 0.2
FLOOR = 0.05


def _probe(payload: bytes, *arguments: str) -> bytes:
    result = subprocess.run(
        [str(PROBE.resolve()), *arguments], input=payload,
        check=True, capture_output=True, timeout=120,
    )
    return result.stdout


def _header(count: int, two_hop: bool) -> bytes:
    return struct.pack("<9I", 3, 0, 1, count, HIDDEN1, HIDDEN2, 32, 4,
                       2 if two_hop else 1)


def _edge_payload(weights: np.ndarray, samples: np.ndarray, *, two_hop: bool,
                  robust: bool, masks: np.ndarray | None = None) -> bytes:
    width = observation_width("edge_tree", robust_agg=robust)
    count = len(samples)
    assert samples.shape == (count, width)
    payload = _header(count, two_hop)
    payload += np.ascontiguousarray(weights, dtype="<f4").tobytes()
    payload += np.ascontiguousarray(samples, dtype="<f4").tobytes()
    if masks is not None:
        assert masks.shape == (count, 5)
        # The native probe reads one legal mask after each observation.
        interleaved = np.empty(count, dtype=object)
        for row in range(count):
            interleaved[row] = (
                np.asarray(samples[row], dtype="<f4").tobytes()
                + np.asarray(masks[row], dtype="<u4").tobytes()
            )
        payload = _header(count, two_hop)
        payload += np.ascontiguousarray(weights, dtype="<f4").tobytes()
        payload += b"".join(interleaved)
    return payload


def _rows(rng: np.random.Generator, count: int, *, robust: bool,
          two_hop: bool) -> np.ndarray:
    width = EDGE_ROW_WIDTH_ROBUST if robust else EDGE_ROW_WIDTH
    parent = 15 if robust else 14
    rows = rng.normal(0.0, 0.35, (count, 4, width)).astype(np.float32)
    rows[..., 0] = (rng.random((count, 4)) < 0.85).astype(np.float32)
    rows[..., 6] = rng.uniform(0.5, 1.0, (count, 4)).astype(np.float32)
    if two_hop:
        for child in range(3):
            rows[..., parent + 7 * child] = (
                rng.random((count, 4)) < 0.75
            ).astype(np.float32)
    return rows


def _cpp_forward(model: EdgeTreeQNetwork, samples: np.ndarray, *, two_hop: bool,
                 robust: bool) -> np.ndarray:
    weights = model.flat_tensor().detach().numpy().astype("<f4", copy=False)
    arguments = ("--edge-robust",) if robust else ()
    raw = _probe(_edge_payload(weights, samples, two_hop=two_hop, robust=robust),
                 *arguments)
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 5)


def test_observation_width_contract():
    assert observation_width("edge_tree") == 144
    assert observation_width("edge_tree", robust_agg=True) == 148
    assert observation_width("flat_mean", robust_agg=True) == 14
    assert EDGE_ROW_WIDTH == 36 and EDGE_ROW_WIDTH_ROBUST == 37
    assert len(EdgeTreeQNetwork(8, 8, two_hop=True).flat_tensor()) != len(
        EdgeTreeQNetwork(8, 8, two_hop=True, robust=True).flat_tensor()
    )


@pytest.mark.parametrize("robust", [False, True], ids=["baseline", "robust"])
def test_edge_permutation_invariance(robust):
    import torch

    torch.set_num_threads(1)
    width = EDGE_ROW_WIDTH_ROBUST if robust else EDGE_ROW_WIDTH
    parent = 15 if robust else 14
    generator = torch.Generator().manual_seed(77)
    rows = torch.randn((48, 4, width), generator=generator) * 0.35
    rows[..., 0] = (rows[..., 0] > -0.3).float()
    rows[..., 6] = 0.92
    for child in range(3):
        rows[..., parent + 7 * child] = (rows[..., parent + 7 * child] > -0.4).float()
    model = EdgeTreeQNetwork(HIDDEN1, HIDDEN2, two_hop=True, seed=19, robust=robust)
    expected = model(rows.flatten(1)).detach().numpy()
    for permutation in permutations(range(4)):
        permuted = rows[:, permutation].clone()
        actual = model(permuted.flatten(1)).detach().numpy()
        np.testing.assert_array_equal(
            actual, expected[:, (0, *(action + 1 for action in permutation))]
        )
    children = rows[..., parent:parent + 21].reshape(-1, 4, 3, 7)
    rotated = rows.clone()
    rotated[..., parent:parent + 21] = children[:, :, [1, 2, 0]].flatten(2)
    np.testing.assert_array_equal(
        model(rotated.flatten(1)).detach().numpy(), expected
    )


def test_robust_elementwise_max_reference():
    """The amax channel is elementwise, not the lexicographically last vector."""
    import torch

    torch.set_num_threads(1)
    model = EdgeTreeQNetwork(4, 2, two_hop=True, seed=5, robust=True)
    flat = np.zeros(model.flat_tensor().numel(), dtype=np.float32)
    offset = 0
    for feature in range(7):
        flat[offset + feature * 7 + feature] = 1.0
    offset += 8 * 7 + 8
    width = 31
    # Parent units read [amax2, amax0, mean2, mean0] from the aggregate block.
    for unit, index in enumerate((17, 15, 25, 23)):
        flat[offset + unit * width + index] = 1.0
    offset += 4 * width + 4
    flat[offset + 0] = flat[offset + 2] = 1.0
    flat[offset + 4 + 1] = flat[offset + 4 + 3] = 1.0
    offset += 2 * 4 + 2
    flat[offset + 0] = flat[offset + 1] = 1.0
    offset += 3
    assert offset == flat.size
    model.load_flat(torch.from_numpy(flat))

    observation = np.zeros((1, 148), dtype=np.float32)
    observation[0, 0] = 1.0
    observation[0, 15] = 1.0  # child 0 valid flag
    observation[0, 16] = 5.0
    observation[0, 22] = 1.0  # child 1 valid flag
    observation[0, 23] = 4.0
    observation[0, 24] = 10.0
    with torch.inference_mode():
        scores = model(torch.from_numpy(observation)).numpy()

    encodings = np.array(
        [[1, 5, 0, 0, 0, 0, 0, 0], [1, 4, 10, 0, 0, 0, 0, 0], [0] * 8],
        dtype=np.float32,
    )
    ordered = sorted(encodings.tolist())
    mean = (np.array(ordered[0], dtype=np.float32)
            + np.array(ordered[1], dtype=np.float32)
            + np.array(ordered[2], dtype=np.float32)) / np.float32(2)
    amax = np.maximum.reduce(encodings)
    hidden = np.array([amax[2], amax[0], mean[2], mean[0]], dtype=np.float32)
    expected = (hidden[0] + hidden[2]) + (hidden[1] + hidden[3])
    lex_hidden = np.array(
        [ordered[-1][2], ordered[-1][0], mean[2], mean[0]], dtype=np.float32)
    lexicographic = (lex_hidden[0] + lex_hidden[2]) + (lex_hidden[1] + lex_hidden[3])
    assert expected == 17.0
    assert lexicographic == 7.0
    np.testing.assert_array_equal(
        scores[0], np.array([0.0, expected, 0.0, 0.0, 0.0], dtype=np.float32)
    )


@pytest.mark.parametrize("two_hop", [False, True], ids=["one_hop", "two_hop"])
@pytest.mark.parametrize("robust", [False, True], ids=["baseline", "robust"])
def test_native_forward_parity(two_hop, robust):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(2718)
    rows = _rows(rng, 64, robust=robust, two_hop=two_hop)
    model = EdgeTreeQNetwork(HIDDEN1, HIDDEN2, two_hop=two_hop, seed=31,
                             robust=robust)
    with torch.inference_mode():
        expected = model(torch.from_numpy(rows.reshape(len(rows), -1))).numpy()
    actual = _cpp_forward(model, rows.reshape(len(rows), -1),
                          two_hop=two_hop, robust=robust)
    error = float(np.max(np.abs(actual - expected)))
    assert error < 1e-5, f"max forward error {error}"


def _fma(a: float, b: float, c: float) -> float:
    """Exact fused multiply-add on doubles, matching the native compiler.

    GCC/SVE contracts the gated Q update and the KL accumulation into FMA
    instructions, so the reference oracle uses exact rational arithmetic and a
    single rounding instead of two rounded operations.
    """
    return float(Fraction(a) * Fraction(b) + Fraction(c))


@pytest.mark.parametrize("robust", [False, True], ids=["baseline", "robust"])
def test_edge_policy_actions_accepts_3d_observations(robust):
    """The gated prior must broadcast for nested [B, 4, row] observations."""
    rng = np.random.default_rng(606)
    row_width = EDGE_ROW_WIDTH_ROBUST if robust else EDGE_ROW_WIDTH
    batch = 5
    states = rng.normal(0.0, 0.3, (batch, 4, row_width)).astype(np.float32)
    states[..., 0] = 1.0
    states[..., 6] = 0.95
    states[1, 0, 0] = 0.0
    states[2, 1, 6] = 0.5
    q_values = rng.normal(0.0, 0.2, (batch, 4, 5)).astype(np.float32)
    masks = np.zeros((batch, 4, 5), dtype=np.int32)
    masks[..., 1:] = 1
    masks[3, 0, 0] = 1
    options = dict(alpha=ALPHA, floor=FLOOR, terminal=None,
                   robust_agg=robust, ood_gate=0.25)
    nested = edge_policy_actions(q_values, states, masks, **options)
    flat = edge_policy_actions(
        q_values.reshape(-1, 5),
        np.repeat(states.reshape(batch, -1), 4, axis=0),
        masks.reshape(-1, 5),
        **options,
    )
    assert nested.shape == (batch, 4)
    np.testing.assert_array_equal(nested.reshape(-1), flat)
    # The natural per-state layout: one 5-action vector per [4, row] state.
    state_q = q_values[:, 0, :].copy()
    state_masks = masks[:, 0, :].copy()
    np.testing.assert_array_equal(
        edge_policy_actions(state_q, states, state_masks, **options),
        edge_policy_actions(state_q, states.reshape(batch, -1), state_masks, **options),
    )


def _edge_kl_oracle(q_values: np.ndarray, samples: np.ndarray, masks: np.ndarray, *,
                    robust: bool, alpha: float, floor: float,
                    ood_gate: float) -> np.ndarray:
    """Replicate InferenceEngine::choose and its edge_kl diagnostic."""
    row_width = EDGE_ROW_WIDTH_ROBUST if robust else EDGE_ROW_WIDTH
    rows = samples.reshape(-1, 4, row_width).astype(np.float64)
    gates = edge_ood_gate_values(samples, row_width=row_width, ood_gate=ood_gate)
    result = np.zeros(len(q_values), dtype=np.float64)
    alpha32 = np.float32(alpha)
    alpha64 = float(alpha32)
    floor64 = float(np.float32(floor))
    for index, raw_mask in enumerate(np.asarray(masks)):
        legal = np.asarray(raw_mask).astype(bool).copy()
        legal[1:] &= ~legal[0]
        if legal[0]:
            continue
        log_prior = np.zeros(5, dtype=np.float32)
        masses = np.zeros(5, dtype=np.float64)
        maximum = -math.inf
        count = 0
        for action in range(1, 5):
            if not legal[action]:
                continue
            row = rows[index, action - 1]
            masses[action] = (2.0 * row[2] - 4.0 * row[-1] - row[4]
                              - 2.0 * row[5] - row[8] + row[10] - 0.5 * row[12])
            maximum = max(maximum, masses[action])
            count += 1
        total = 0.0
        for action in range(1, 5):
            if legal[action]:
                masses[action] = math.exp(masses[action] - maximum)
                total += masses[action]
        for action in range(1, 5):
            if legal[action]:
                log_prior[action] = np.float32(math.log(
                    (1.0 - floor64) * masses[action] / total + floor64 / count))
        gate32 = np.float32(gates[index])
        # The native update is q[a] = fma(alpha * g, log_prior[a], q[a]).
        scaled = np.float32(alpha32 * gate32)
        adjusted = np.asarray(q_values[index], dtype=np.float32).copy()
        for action in range(1, 5):
            adjusted[action] = np.float32(_fma(
                float(scaled), float(log_prior[action]), float(adjusted[action])))
        masked = np.where(legal, adjusted, -np.inf)
        best = int(np.argmax(masked))
        max_logit = float(adjusted[best]) / alpha64
        partition = 0.0
        weighted_ratio = 0.0
        for action in range(1, 5):
            if legal[action]:
                centered = float(adjusted[action]) / alpha64 - max_logit
                mass = math.exp(centered)
                # The native diagnostic multiplies in float32, then promotes.
                gated_prior = float(np.float32(gate32 * log_prior[action]))
                partition += mass
                weighted_ratio = _fma(mass, centered - gated_prior, weighted_ratio)
        result[index] = max(0.0, weighted_ratio / partition - math.log(partition))
    return result


def _choose_payload(weights: np.ndarray, samples: np.ndarray, masks: np.ndarray,
                    *, two_hop: bool, robust: bool) -> bytes:
    width = observation_width("edge_tree", robust_agg=robust)
    assert samples.shape == (len(samples), width)
    payload = _header(len(samples), two_hop)
    payload += np.ascontiguousarray(weights, dtype="<f4").tobytes()
    for observation, mask in zip(samples, masks, strict=True):
        payload += np.asarray(observation, dtype="<f4").tobytes()
        payload += np.asarray(mask, dtype="<u4").tobytes()
    return payload


def test_ood_gate_values():
    import torch

    healthy = np.zeros((4, 4, EDGE_ROW_WIDTH), dtype=np.float32)
    healthy[..., 0] = 1.0
    healthy[..., 6] = 0.9
    values = edge_ood_gate_values(healthy, ood_gate=0.25)
    np.testing.assert_array_equal(values, np.full(4, 0.25, dtype=np.float32))
    tensor_values = edge_ood_gate_values(torch.from_numpy(healthy), ood_gate=0.25)
    assert tensor_values.dtype == torch.float32
    np.testing.assert_array_equal(tensor_values.numpy(), values)
    short_circuit = edge_ood_gate_values(torch.from_numpy(healthy))
    assert not short_circuit.requires_grad
    np.testing.assert_array_equal(short_circuit.numpy(),
                                  np.ones(4, dtype=np.float32))

    broken = healthy.copy()
    broken[1, 0, 0] = 0.0
    faded = healthy.copy()
    faded[2, 1, 6] = 0.5
    dead_faded = healthy.copy()
    dead_faded[3, 2, 0] = 0.0
    dead_faded[3, 2, 6] = 0.5
    np.testing.assert_array_equal(
        edge_ood_gate_values(broken, ood_gate=0.25),
        np.array([0.25, 1.0, 0.25, 0.25], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        edge_ood_gate_values(faded, ood_gate=0.25),
        np.array([0.25, 0.25, 1.0, 0.25], dtype=np.float32),
    )
    # A dead row below the rate threshold is not an alive edge.
    np.testing.assert_array_equal(
        edge_ood_gate_values(dead_faded, ood_gate=0.25),
        np.array([0.25, 0.25, 0.25, 1.0], dtype=np.float32),
    )


@pytest.mark.parametrize("robust", [False, True], ids=["baseline", "robust"])
def test_native_ood_gate_choice_parity(robust):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(31415)
    samples = _rows(rng, 24, robust=robust, two_hop=True).reshape(24, -1)
    # Deterministic healthy, broken, faded and deliver-first states.
    row_width = EDGE_ROW_WIDTH_ROBUST if robust else EDGE_ROW_WIDTH
    reshaped = samples.reshape(-1, 4, row_width)
    reshaped[0:8, :, 6] = 0.95
    reshaped[8:12, 0, 0] = 0.0
    reshaped[12:16, 1, 6] = 0.5
    masks = np.zeros((24, 5), dtype=np.uint32)
    masks[:, 1:] = 1
    masks[16:18, 2] = 0
    masks[18:20, 1] = 0
    masks[20:24, 0] = 1
    samples = reshaped.reshape(24, -1)

    model = EdgeTreeQNetwork(HIDDEN1, HIDDEN2, two_hop=True, seed=47, robust=robust)
    weights = model.flat_tensor().detach().numpy().astype("<f4", copy=False)
    with torch.inference_mode():
        python_q = model(torch.from_numpy(samples)).numpy()
    cpp_q = _cpp_forward(model, samples, two_hop=True, robust=robust)
    assert float(np.max(np.abs(cpp_q - python_q))) < 1e-5

    expected_actions = edge_policy_actions(
        python_q, samples, masks, alpha=ALPHA, floor=FLOOR, terminal=None,
        robust_agg=robust, ood_gate=0.25,
    )
    raw = _probe(
        _choose_payload(weights, samples, masks, two_hop=True, robust=robust),
        *(["--edge-robust"] if robust else []),
        "--choose", "--ood-gate", "0.25", "--alpha", str(ALPHA), "--floor", str(FLOOR),
    )
    records = list(struct.iter_unpack("<id", raw))
    assert len(records) == len(samples)
    native_actions = np.array([record[0] for record in records], dtype=np.int64)
    native_kl = np.array([record[1] for record in records], dtype=np.float64)
    np.testing.assert_array_equal(native_actions, expected_actions)

    oracle_kl = _edge_kl_oracle(cpp_q, samples, masks, robust=robust, alpha=ALPHA,
                                floor=FLOOR, ood_gate=0.25)
    difference = float(np.max(np.abs(native_kl - oracle_kl)))
    assert difference == 0.0, f"edge_kl difference {difference}"
    assert np.all(native_kl >= 0.0)
    # Deliver rows never run the prior/KL path.
    np.testing.assert_array_equal(native_kl[20:24], np.zeros(4))
    # Gate wiring must be visible: healthy rows report a different KL with g=1.
    ungated_kl = _edge_kl_oracle(cpp_q, samples, masks, robust=robust,
                                 alpha=ALPHA, floor=FLOOR, ood_gate=1.0)
    assert np.any(native_kl[0:8] != ungated_kl[0:8])
    # OOD states force g=1, so broken/faded rows match the ungated oracle.
    np.testing.assert_array_equal(native_kl[8:16], ungated_kl[8:16])


@pytest.mark.parametrize("two_hop", [False, True], ids=["one_hop", "two_hop"])
def test_default_probe_backward_compatible(two_hop):
    """No command-line switches keeps the original 9-uint32 protocol."""
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(1618)
    samples = _rows(rng, 32, robust=False, two_hop=two_hop).reshape(32, -1)
    model = EdgeTreeQNetwork(HIDDEN1, HIDDEN2, two_hop=two_hop, seed=53)
    with torch.inference_mode():
        expected = model(torch.from_numpy(samples)).numpy()
    weights = model.flat_tensor().detach().numpy().astype("<f4", copy=False)
    raw = _probe(_edge_payload(weights, samples, two_hop=two_hop, robust=False))
    actual = np.frombuffer(raw, dtype="<f4").reshape(-1, 5)
    assert float(np.max(np.abs(actual - expected))) < 1e-5
