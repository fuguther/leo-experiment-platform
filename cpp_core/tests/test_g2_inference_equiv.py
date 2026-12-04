"""Independent PyTorch forward oracle for the native inference contract."""
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest


def _reference(weights, x, graph, h1, h2, width, heads, layers=1):
    import torch
    from torch.nn import functional as F

    params = iter(weights.split(tuple(_sizes(graph, h1, h2, width, heads, layers))))

    def dense(x, dim):
        return F.linear(x, next(params).reshape(dim, x.shape[-1]), next(params))

    if graph:
        node = x[:, :576].reshape(-1, 32, 18)
        adj = x[:, 576:1600].reshape(-1, 32, 32).bool()
        readout = x[:, 1600:1728].reshape(-1, 4, 32)
        tail = x[:, 1728:]
        valid = node[:, :, 7].bool()
        h = torch.relu(dense(node, width)) * valid[:, :, None]
        depth = width // heads
        edges = (adj & valid[:, :, None] & valid[:, None, :])[:, None, :, :]
        has_edge = edges.any(dim=-1, keepdim=True)
        for layer in range(layers):
            wh = torch.einsum(
                "bni,hdi->bhnd", h,
                next(params).reshape(heads, depth, width),
            )
            src = torch.einsum("bhnd,hd->bhn", wh, next(params).reshape(heads, depth))
            dst = torch.einsum("bhnd,hd->bhn", wh, next(params).reshape(heads, depth))
            logits = F.leaky_relu(dst[:, :, :, None] + src[:, :, None, :], 0.2)
            logits = logits.masked_fill(~edges, -torch.inf)
            logits = torch.where(has_edge, logits, 0)
            attention = logits.softmax(dim=-1) * edges
            messages = (attention @ wh).transpose(1, 2).reshape(-1, 32, width)
            transformed = torch.relu(dense(h, width) + messages)
            if layer > 0:
                transformed = transformed + h
            h = transformed * valid[:, :, None]
        readout = readout * valid[:, None, :]
        pooled = (readout @ h) / readout.sum(dim=-1, keepdim=True).clamp_min(1)
        x = torch.cat((pooled.flatten(1), tail), dim=1)
    return dense(torch.relu(dense(torch.relu(dense(x, h1)), h2)), 5)


def _sizes(graph, h1, h2, width, heads, layers=1):
    if graph:
        depth = width // heads
        yield width * 18
        yield width
        for _ in range(layers):
            yield from (heads * depth * width,
                        heads * depth, heads * depth, width * width, width)
    inputs = 4 * width + 10 if graph else 14
    yield from (h1 * inputs, h1, h2 * h1, h2, 5 * h2, 5)


@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("graph", [False, True], ids=["mlp", "gat"])
@pytest.mark.parametrize("per_sat", [False, True], ids=["shared", "per_satellite"])
def test_torch_eval_parity(tmp_path, graph, per_sat, layers):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(62020)
    count, sats, h1, h2, width, heads = 10_000, 3, 24, 16, 16, 4
    if not graph and layers != 1:
        pytest.skip("MLP has no GAT layer parameter")
    dim = 1738 if graph else 14
    samples = rng.normal(0, 0.35, (count, dim)).astype("<f4")
    if graph:
        node = samples[:, :576].reshape(-1, 32, 18)
        node[:, :, 7] = (np.arange(32)[None, :] < rng.integers(1, 33, (count, 1)))
        adj = samples[:, 576:1600].reshape(-1, 32, 32)
        adj[:] = rng.random(adj.shape, dtype=np.float32) < 0.13
        adj[:, np.arange(32), np.arange(32)] = 0
        adj[::8] = 0
        readout = samples[:, 1600:1728].reshape(-1, 4, 32)
        readout[:] = np.arange(4)[None, :, None] == rng.integers(0, 4, (count, 1, 32))
        readout[:, :, 0] = 0
    weights = rng.normal(
        0, 0.15,
        (sats if per_sat else 1, sum(_sizes(graph, h1, h2, width, heads, layers))),
    ).astype("<f4")
    expected = np.empty((count, 5), dtype=np.float32)
    with torch.inference_mode():
        for model, flat in enumerate(weights):
            rows = np.arange(model, count, sats if per_sat else 1)
            for offset in range(0, len(rows), 128):
                block = rows[offset:offset + 128]
                expected[block] = _reference(
                    torch.from_numpy(flat), torch.from_numpy(samples[block]),
                    graph, h1, h2, width, heads, layers,
                ).numpy()
    request = tmp_path / "inference.input"
    result = tmp_path / "inference.output"
    with request.open("wb") as stream:
        stream.write(struct.pack("<9I", 2 if graph else 1, per_sat, sats, count,
                                 h1, h2, width, heads, layers))
        weights.tofile(stream)
        samples.tofile(stream)
    path = Path(os.environ.get("LEO_INFERENCE_PROBE", "out/cpp20-release/inference_probe"))
    with request.open("rb") as source, result.open("wb") as target:
        subprocess.run([str(path.resolve())], stdin=source, stdout=target,
                       check=True, timeout=60)
    actual = np.fromfile(result, dtype="<f4").reshape(-1, 5)
    assert actual.shape == expected.shape
    error = np.max(np.abs(actual - expected))
    print(f"max absolute forward error = {error:.9g}")
    assert error < 1e-5
