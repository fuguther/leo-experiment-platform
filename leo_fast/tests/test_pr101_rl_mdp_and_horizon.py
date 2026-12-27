"""Regression tests for PR #101: RL MDP P0 fixes & Framework A finite-horizon delivery RL."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest
import torch

from leo_fast.config import ConfigError, validate_config
from leo_fast.models import (
    EDGE_BEST_ROW_WIDTH,
    EDGE_EXTENDED_ROW_WIDTH,
    EDGE_HORIZON_FEATURES,
    EDGE_ROW_WIDTH,
    EdgeTreeQNetwork,
)
from leo_fast.primal_trainer import PrimalCVaRTrainer, QuantileCostCritic
from leo_fast.trainer import PyTorchDDQNTrainer

from test_v2_baselines_scenarios import ring_config


def _primal_config(*, mode: str = "train", head_mode: str = "multiplicative",
                   alpha_min: float = 0.05, eval_policy_mode: str = "stochastic_logits"):
    cfg = ring_config("primal_cvar")
    cfg["control"]["vis_k"] = 2
    cfg["learning"] = {
        "mode": mode,
        "replay_capacity_per_agent": 64,
        "batch_size": 8,
        "train_every": 16,
        "model": {
            "observation": "flat_edge_slots",
            "hidden1": 16,
            "hidden2": 12,
        },
        "primal": {
            "quantile_head_mode": head_mode,
            "alpha_min": alpha_min,
            "eval_policy_mode": eval_policy_mode,
            "num_quantiles": 64,
            "quantile_embedding_dim": 8,
        },
    }
    return cfg


def _horizon_edge_config(*, mode: str = "train", sibling_mode: str = "best",
                         use_slack: bool = True, horizon: bool = True,
                         certified_mask: bool = True, reward_mode: str = "delivery_prob",
                         gamma: float = 1.0):
    cfg = ring_config("learned")
    cfg["control"]["vis_k"] = 2
    cfg["learning"] = {
        "mode": mode,
        "gamma": gamma,
        "reward_mode": reward_mode,
        "certified_hop_feasibility_mask": certified_mask,
        "replay_capacity_per_agent": 64,
        "batch_size": 8,
        "train_every": 16,
        "edge_aux_weight": 0.0,
        "model": {
            "observation": "edge_tree",
            "hidden1": 16,
            "hidden2": 12,
            "edge_two_hop": True,
            "edge_kl_alpha": 0.0,
            "edge_use_slack_and_slope": use_slack,
            "edge_sibling_mode": sibling_mode,
            "edge_horizon_features": horizon,
        },
    }
    return cfg


def test_primal_iqn_multiplicative_learns_heteroscedastic_spread():
    """Multiplicative IQN learns state-dependent quantile spread; additive cannot."""
    torch.set_num_threads(1)

    def fit_spread_diff(head_mode: str) -> float:
        critic = QuantileCostCritic(
            "flat_edge_slots",
            hidden1=32,
            hidden2=24,
            gat_hidden=16,
            gat_heads=2,
            quantile_embedding_dim=16,
            seed=42,
            quantile_head_mode=head_mode,
        )
        opt = torch.optim.Adam(critic.parameters(), lr=5e-3)
        state_det = torch.zeros(1, 60)
        state_det[0, 0] = -1.0
        state_bim = torch.zeros(1, 60)
        state_bim[0, 0] = 1.0
        state_bim[0, 5] = 1.0
        states = torch.cat([state_det.repeat(32, 1), state_bim.repeat(32, 1)], dim=0)
        # Same mean 0.2, zero spread on state_det, 0.4 spread on state_bim (0.0 vs 0.4).
        targets = torch.cat([
            torch.full((32, 1), 0.2),
            torch.cat([torch.zeros(16, 1), torch.full((16, 1), 0.4)], dim=0),
        ], dim=0)
        gen = torch.Generator().manual_seed(7)
        for _ in range(180):
            taus = torch.rand((64, 16), generator=gen)
            pred = critic(states, taus)[:, :, 1]  # action 1
            diff = targets - pred
            loss = (diff.abs() * (taus - (diff.detach() < 0).float()).abs()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            eval_taus = torch.tensor([[0.1, 0.9], [0.1, 0.9]])
            out = critic(torch.cat([state_det, state_bim], dim=0), eval_taus)[:, :, 1]
            spread_det = float(out[0, 1] - out[0, 0])
            spread_bim = float(out[1, 1] - out[1, 0])
        return abs(spread_bim - spread_det)

    additive_diff = fit_spread_diff("additive")
    multiplicative_diff = fit_spread_diff("multiplicative")
    assert additive_diff < 1e-5, f"additive head should have state-independent spread, got {additive_diff}"
    assert multiplicative_diff > 0.15, f"multiplicative IQN failed to learn heteroscedastic spread: {multiplicative_diff}"


def test_primal_alpha_min_zero_and_greedy_eval_and_legacy_checkpoint(tmp_path):
    """alpha_min=0.0 clamps cleanly, greedy eval flips policy_mode, legacy checkpoints load."""
    torch.set_num_threads(1)
    # 1. alpha_min=0.0 works in train step without clamp error
    cfg_zero = validate_config(_primal_config(head_mode="multiplicative", alpha_min=0.0))
    trainer_zero = PrimalCVaRTrainer(cfg_zero, device="cpu")
    assert trainer_zero._log_alpha_min is None
    batch = {
        "states": np.zeros((8, 60), dtype=np.float32),
        "next_states": np.zeros((8, 60), dtype=np.float32),
        "actions": np.ones(8, dtype=np.int64),
        "rewards": np.zeros(8, dtype=np.float32),
        "costs": np.full(8, 0.05, dtype=np.float32),
        "dones": np.zeros(8, dtype=np.bool_),
        "legal": np.ones((8, 5), dtype=np.bool_),
        "next_legal": np.ones((8, 5), dtype=np.bool_),
    }
    loss = trainer_zero.train_step(batch, agent=0)
    assert np.isfinite(loss)

    # 2. Save multiplicative checkpoint & load into greedy frozen evaluator
    ckpt_mult = tmp_path / "primal_mult.pt"
    trainer_zero.save_checkpoint(ckpt_mult)
    cfg_greedy = validate_config(
        _primal_config(mode="frozen", head_mode="multiplicative", alpha_min=0.0, eval_policy_mode="greedy")
    )
    assert cfg_greedy["learning"]["model"]["policy_mode"] == "q_greedy"
    eval_trainer = PrimalCVaRTrainer(cfg_greedy, device="cpu")
    eval_trainer.load_checkpoint(ckpt_mult)

    # 3. Legacy additive checkpoint (missing new primal keys) loads cleanly into default trainer
    cfg_add = validate_config(_primal_config(head_mode="additive", alpha_min=0.05))
    trainer_add = PrimalCVaRTrainer(cfg_add, device="cpu")
    ckpt_legacy = tmp_path / "primal_legacy.pt"
    trainer_add.save_checkpoint(ckpt_legacy)
    payload = torch.load(ckpt_legacy, map_location="cpu", weights_only=False)
    for k in ("quantile_head_mode", "alpha_min", "eval_policy_mode"):
        payload["primal"].pop(k, None)
    torch.save(payload, ckpt_legacy)
    restored = PrimalCVaRTrainer(cfg_add, device="cpu")
    restored.load_checkpoint(ckpt_legacy)
    assert restored.primal["quantile_head_mode"] == "additive"

    # Legacy additive checkpoint must NOT silently downgrade a multiplicative train-mode trainer.
    cfg_mult_train = validate_config(_primal_config(head_mode="multiplicative", alpha_min=0.05))
    trainer_mult_train = PrimalCVaRTrainer(cfg_mult_train, device="cpu")
    with pytest.raises(ValueError, match="primal hyperparameters"):
        trainer_mult_train.load_checkpoint(ckpt_legacy)


def test_framework_a_config_validation_and_checkpoint_roundtrip(tmp_path):
    """Framework A delivery_prob + gamma=1.0 + edge_horizon_features + certified mask round-trip."""
    torch.set_num_threads(1)
    cfg = validate_config(_horizon_edge_config())
    assert cfg["learning"]["gamma"] == 1.0
    assert cfg["learning"]["reward"]["kind"] == "delivery_prob"
    assert cfg["learning"]["certified_hop_feasibility_mask"] is True
    assert cfg["learning"]["model"]["edge_horizon_features"] is True

    trainer = PyTorchDDQNTrainer(cfg, device="cpu")
    assert trainer.gamma == 1.0
    expected_width = 4 * (EDGE_BEST_ROW_WIDTH + EDGE_HORIZON_FEATURES)
    assert trainer._online[0].input_width == expected_width
    ckpt = tmp_path / "framework_a.pt"
    trainer.save_checkpoint(ckpt)

    cfg_frozen = validate_config(_horizon_edge_config(mode="frozen"))
    frozen_trainer = PyTorchDDQNTrainer(cfg_frozen, device="cpu")
    frozen_trainer.load_checkpoint(ckpt)
    np.testing.assert_allclose(
        trainer.export_flat_weights(), frozen_trainer.export_flat_weights(), rtol=0, atol=0
    )

    # Validation error checks
    bad_conflict = _horizon_edge_config()
    bad_conflict["learning"]["reward"] = {"kind": "excess_delay"}
    with pytest.raises(ConfigError, match="conflicts"):
        validate_config(bad_conflict)

    bad_gamma = _horizon_edge_config(gamma=1.05)
    with pytest.raises(ConfigError, match="learning.gamma"):
        validate_config(bad_gamma)

    bad_non_edge = ring_config("learned")
    bad_non_edge["learning"] = {"mode": "train", "certified_hop_feasibility_mask": True}
    with pytest.raises(ConfigError):
        validate_config(bad_non_edge)


@pytest.mark.parametrize(
    ("use_slack", "sibling_mode", "two_hop", "flags"),
    [
        (False, "none", False, 64),
        (False, "none", True, 64 | 1),
        (True, "none", True, 64 | 1 | 2),
        (True, "best", True, 64 | 1 | 2 | 8),
        (True, "phys", True, 64 | 1 | 2 | 32),
    ],
)
def test_edge_horizon_python_cpp_forward_parity(use_slack, sibling_mode, two_hop, flags):
    """Exact Python <-> C++ numerical parity for edge_horizon_features across all row layouts."""
    probe_candidates = [
        Path(os.environ.get("LEO_EDGE_PROBE", "")),
        Path("out/cpp20-make-release/edge_probe"),
        Path("out/cpp20-release/edge_probe"),
    ]
    probe = next((p for p in probe_candidates if p and p.is_file()), None)
    if probe is None:
        pytest.skip("edge_probe binary not built in local out/ directory")

    torch.set_num_threads(1)
    model = EdgeTreeQNetwork(
        16, 12, two_hop=two_hop, seed=91,
        use_slack_and_slope=use_slack,
        edge_sibling_mode=sibling_mode,
        edge_horizon_features=True,
    )
    row_w = (
        EDGE_BEST_ROW_WIDTH if sibling_mode in ("best", "phys")
        else EDGE_EXTENDED_ROW_WIDTH if use_slack
        else EDGE_ROW_WIDTH
    ) + EDGE_HORIZON_FEATURES
    assert model.row_width == row_w

    gen = torch.Generator().manual_seed(123)
    rows = torch.randn((32, 4, row_w), generator=gen) * 0.4
    rows[..., 0] = (rows[..., 0] > -0.2).float()
    legal = torch.zeros((32, 5), dtype=torch.bool)
    legal[:, 1:] = rows[..., 0] > 0.5
    legal[:, 1] = True  # ensure at least one legal action
    rows[:, 0, 0] = 1.0

    expected = model(rows.flatten(1)).detach().numpy()
    flat = model.flat_tensor().detach().numpy().astype("<f4", copy=False)
    samples = rows.flatten(1).numpy().astype("<f4", copy=False)

    # edge_probe wire header: <5I (n, hidden1, hidden2, flags, satellites)
    header = struct.pack("<5I", len(samples), 16, 12, flags, 1)
    result = subprocess.run(
        [str(probe.resolve())],
        input=header + flat.tobytes() + samples.tobytes(),
        capture_output=True,
        timeout=20,
    )
    if result.returncode != 0:
        pytest.fail(f"edge_probe exited {result.returncode}: {result.stderr.decode(errors='replace')}")
    scores = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 5)
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-5)
