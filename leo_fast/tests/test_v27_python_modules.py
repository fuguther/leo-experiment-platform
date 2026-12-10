"""V2.7 exploration-module gates owned by Agent 1.

Covers the six mandatory gates that intersect the Python side of the frozen
interface contract:

1. backward compatibility with the 3826ab3 release (golden JSON),
2. D-MOMD masking, gathering, finiteness, and the tau=0 no-op,
3. PopArt real-Q preservation, fold round-trip, and checkpoint fields,
4. OOD-gate values and the default short-circuit,
5. strict configuration validation,
6. ``episode_cases`` on every edge-tree training cohort.

The torch-backed trainers depend on Agent 2's ``leo_fast.models`` interface
(``robust=``/``robust_agg=``/``edge_ood_gate_values``); those tests skip with
an explicit reason until that module lands.
"""
from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

import leo_fast.experiment_runner as er
from leo_fast.config import ConfigError, validate_config


FIXTURE = Path(__file__).with_name("fixtures") / "v27_baseline_golden.json"
EDGE_ROW_WIDTH = 36
ROBUST_ROW_WIDTH = 37
EDGE_OBSERVATION_WIDTH = 4 * EDGE_ROW_WIDTH
ROBUST_OBSERVATION_WIDTH = 4 * ROBUST_ROW_WIDTH


# ---------------------------------------------------------------------------
# Fixture helpers


def _golden() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _float_tensor(entry: dict):
    torch = pytest.importorskip("torch")
    values = np.frombuffer(bytes.fromhex(entry["hex"]), dtype="<f4").copy()
    return torch.from_numpy(values).reshape(entry["shape"])


def _bool_tensor(entry: dict):
    torch = pytest.importorskip("torch")
    values = torch.tensor(entry["values"], dtype=torch.bool)
    return values.reshape(entry["shape"])


def _assert_bits(expected: dict, actual) -> None:
    array = actual.detach().to("cpu", torch_dtype()).contiguous().numpy()
    assert list(array.shape) == expected["shape"], (array.shape, expected["shape"])
    assert np.asarray(array, dtype="<f4").tobytes() == bytes.fromhex(expected["hex"])


def torch_dtype():
    torch = pytest.importorskip("torch")
    return torch.float32


def _require_agent2_models():
    """Return ``leo_fast.models`` once Agent 2's V2.7 interface exists."""

    models = pytest.importorskip("leo_fast.models")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    missing = []
    for name in ("EDGE_ROW_WIDTH_ROBUST", "edge_ood_gate_values"):
        if not hasattr(models, name):
            missing.append(name)
    if "robust_agg" not in inspect.signature(models.observation_width).parameters:
        missing.append("observation_width(robust_agg=...)")
    if "robust" not in inspect.signature(models.EdgeTreeQNetwork.__init__).parameters:
        missing.append("EdgeTreeQNetwork(robust=...)")
    if "robust_agg" not in inspect.signature(models.edge_policy_actions).parameters:
        missing.append("edge_policy_actions(robust_agg=...)")
    if missing:
        pytest.skip("Agent 2 models interface not ready: " + ", ".join(missing))
    return models


def _edge_learning(*, alpha: float = 0.0, tau: float = 0.0, popart: float = 0.0,
                   ood_gate: float = 1.0, robust: bool = False,
                   aux: float = 0.0, switch: float = 0.0) -> dict:
    return {
        "mode": "train",
        "replay_capacity_per_agent": 64,
        "batch_size": 4,
        "edge_aux_weight": aux,
        "edge_switch_penalty": switch,
        "edge_munchausen_tau": tau,
        "edge_popart_beta": popart,
        "model": {
            "observation": "edge_tree",
            "scope": "shared",
            "hidden1": 8,
            "hidden2": 8,
            "edge_two_hop": False,
            "edge_kl_alpha": alpha,
            "edge_kl_ood_gate": ood_gate,
            "edge_robust_agg": robust,
        },
    }


def _trainer(learning: dict):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from leo_fast.trainer import PyTorchDDQNTrainer

    config = validate_config({"routing": "learned", "learning": copy.deepcopy(learning)})
    return PyTorchDDQNTrainer(config, device="cpu")


def _edge_batch(*, alpha: float = 0.0, rows: int = 4, width: int = EDGE_OBSERVATION_WIDTH,
                seed: int = 9) -> dict:
    torch = pytest.importorskip("torch")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    row_width = width // 4
    states = torch.randn((rows, width), generator=generator) * 0.3
    next_states = torch.randn((rows, width), generator=generator) * 0.3
    for values in (states, next_states):
        view = values.view(rows, 4, row_width)
        view[..., 0] = 1.0
        for offset in (14, 21, 28):
            view[..., offset] = 1.0
    next_legal = torch.zeros((rows, 5), dtype=torch.bool)
    next_legal[:, 1:] = True
    batch = {
        "states": states,
        "next_states": next_states,
        "rewards": torch.tensor([0.5, -0.25, 0.0, 1.0][:rows], dtype=torch.float32),
        "actions": torch.tensor([1, 2, 3, 4][:rows], dtype=torch.int64),
        "dones": torch.zeros(rows, dtype=torch.bool),
        "next_legal": next_legal,
    }
    if alpha > 0:
        prior = torch.zeros((rows, 5), dtype=torch.float32)
        prior[:, 1:] = math.log(0.25)
        batch["log_prior"] = prior
        batch["next_log_prior"] = prior.clone()
    return batch


# ---------------------------------------------------------------------------
# Gate 1: backward compatibility


def test_default_configuration_keeps_baseline_normalization():
    golden = _golden()
    normalized = validate_config({})
    assert normalized == golden["normalized_defaults"]

    edge = validate_config({
        "routing": "learned",
        "learning": _edge_learning(),
    })
    baseline = copy.deepcopy(golden["normalized_edge_tree"])
    # The only admitted difference is the four new keys at their defaults.
    assert edge["learning"]["model"]["edge_kl_ood_gate"] == 1.0
    assert edge["learning"]["model"]["edge_robust_agg"] is False
    assert edge["learning"]["edge_munchausen_tau"] == 0.0
    assert edge["learning"]["edge_popart_beta"] == 0.0
    for payload in (edge, baseline):
        payload["learning"]["model"].pop("edge_kl_ood_gate", None)
        payload["learning"]["model"].pop("edge_robust_agg", None)
        payload["learning"].pop("edge_munchausen_tau", None)
        payload["learning"].pop("edge_popart_beta", None)
    assert edge == baseline


def test_network_flat_forward_and_soft_value_match_release_golden():
    pytest.importorskip("torch")
    models = pytest.importorskip("leo_fast.models")
    from leo_fast.trainer import _kl_soft_value

    golden = _golden()
    observations = _float_tensor(golden["observations"])
    for key, case in golden["edge_tree_networks"].items():
        model = models.EdgeTreeQNetwork(16, 16, two_hop=case["two_hop"], seed=case["seed"])
        _assert_bits(case["flat"], model.flat_tensor())
        with _no_grad():
            q_values = model(observations)
        _assert_bits(case["q"], q_values)

    soft = golden["kl_soft_value"]
    value = _kl_soft_value(
        _float_tensor(soft["q"]),
        _float_tensor(soft["log_prior"]),
        _bool_tensor(soft["legal"]),
        _bool_tensor(soft["dones"]),
        soft["alpha"],
    )
    _assert_bits(soft["output"], value)


def _no_grad():
    torch = pytest.importorskip("torch")
    return torch.no_grad()


def test_default_train_step_matches_release_golden():
    torch = pytest.importorskip("torch")
    _require_agent2_models()
    from leo_fast.trainer import PyTorchDDQNTrainer

    golden = _golden()["train_step"]
    trainer = PyTorchDDQNTrainer(golden["config"], device="cpu")
    assert trainer.weight_stride == golden["metrics"]["weight_stride"]
    batch = {
        "states": _float_tensor(golden["batch"]["states"]),
        "next_states": _float_tensor(golden["batch"]["next_states"]),
        "rewards": _float_tensor(golden["batch"]["rewards"]),
        "actions": torch.tensor(golden["batch"]["actions"], dtype=torch.int64),
        "dones": torch.tensor(golden["batch"]["dones"], dtype=torch.bool),
        "next_legal": _bool_tensor(golden["batch"]["next_legal"]),
    }
    metrics = trainer.train_step_metrics(batch, materialize=False)
    assert int(metrics["train_count"]) == golden["metrics"]["train_count"]
    for name in ("loss", "q_loss", "q_mean", "q_max", "target_q_mean"):
        _assert_bits(golden["metrics"][name], metrics[name])
    assert "edge_munchausen_mean" not in metrics
    assert "edge_popart_sigma" not in metrics


# ---------------------------------------------------------------------------
# Gate 2: D-MOMD


class _FixedScore:
    """A stand-in target network emitting a fixed score table."""

    @staticmethod
    def build(values):
        torch = pytest.importorskip("torch")

        class _Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("table", values.clone())

            def forward(self, observations):
                return self.table.expand(observations.shape[0], -1).clone()

        return _Module()


def _munchausen_reference(states, log_prior, actions, target_q, alpha, gate=None):
    torch = pytest.importorskip("torch")
    valid = states.view(-1, 4, EDGE_ROW_WIDTH)[..., 0] != 0
    logits = target_q[:, 1:] / alpha
    if gate is None:
        logits = logits + log_prior[:, 1:]
    else:
        logits = logits + gate[:, None] * log_prior[:, 1:]
    logits = logits.masked_fill(~valid, -torch.inf)
    log_policy = logits.log_softmax(dim=1)
    bonus = log_policy.gather(1, (actions - 1)[:, None]).squeeze(1).clamp_min(-10.0)
    return torch.where(valid.any(dim=1), bonus, torch.full_like(bonus, -10.0))


def test_munchausen_mask_gather_and_finiteness():
    torch = pytest.importorskip("torch")
    models = _require_agent2_models()
    trainer = _trainer(_edge_learning(alpha=0.2, tau=0.2))

    states = torch.zeros((4, EDGE_ROW_WIDTH * 4), dtype=torch.float32)
    rows = states.view(4, 4, EDGE_ROW_WIDTH)
    # Row 0: edges 1 and 3 alive.  Row 1: all four alive.  Row 2: no edge
    # alive.  Row 3: only edge 2 alive.
    for index, alive in enumerate((
        (True, False, True, False),
        (True, True, True, True),
        (False, False, False, False),
        (False, True, False, False),
    )):
        for edge, is_alive in enumerate(alive):
            rows[index, edge, 0] = 1.0 if is_alive else 0.0
            rows[index, edge, 6] = 0.95
    log_prior = torch.full((4, 5), 0.0, dtype=torch.float32)
    log_prior[:, 1:] = math.log(0.25)
    actions = torch.tensor([1, 3, 2, 2], dtype=torch.int64)
    target_q = torch.tensor(
        [
            [0.0, 1.0, 0.0, 5.0, -3.0],
            [0.0, 2.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, -1.0, 2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    trainer._state.target[0] = _FixedScore.build(target_q)

    bonus = trainer._munchausen_bonus(0, states, log_prior, actions, None, None)
    expected = _munchausen_reference(states, log_prior, actions, target_q, 0.2)
    assert torch.isfinite(bonus).all()
    torch.testing.assert_close(bonus, expected, rtol=0, atol=1e-6)
    # Every row uses the executed action's log probability, not the argmax.
    valid = rows[..., 0] != 0
    logits = (target_q[:, 1:] / 0.2 + log_prior[:, 1:]).masked_fill(~valid, -torch.inf)
    log_policy = logits.log_softmax(dim=1)
    for row, action in enumerate(actions.tolist()):
        if bool(valid[row].any()):
            assert float(bonus[row]) == pytest.approx(
                max(-10.0, float(log_policy[row, action - 1])), abs=1e-6
            )
    # The dead row falls back to the floor, not NaN.
    assert float(bonus[2]) == pytest.approx(-10.0)
    assert bonus.min() >= -10.0 and bonus.max() <= 0.0

    gated_trainer = _trainer(_edge_learning(alpha=0.2, tau=0.2, ood_gate=0.25))
    gated_trainer._state.target[0] = _FixedScore.build(target_q)
    gate = models.edge_ood_gate_values(states, ood_gate=0.25)
    assert torch.equal(gate, torch.tensor([1.0, 0.25, 1.0, 1.0]))
    gated_bonus = gated_trainer._munchausen_bonus(
        0, states, log_prior, actions, None, None
    )
    expected_gated = _munchausen_reference(
        states, log_prior, actions, target_q, 0.2, gate
    )
    assert torch.isfinite(gated_bonus).all()
    torch.testing.assert_close(gated_bonus, expected_gated, rtol=0, atol=1e-6)


def test_tau_zero_adds_no_target_forward_and_tau_scales_only_the_bonus():
    torch = pytest.importorskip("torch")
    _require_agent2_models()

    calls = []

    def _count(module, arguments, output):
        calls.append(1)

    baseline = _trainer(_edge_learning(alpha=0.0, tau=0.0))
    handle = baseline._target[0].register_forward_hook(_count)
    baseline.train_step_metrics(_edge_batch(alpha=0.0), materialize=False)
    handle.remove()
    assert len(calls) == 1
    assert "edge_munchausen_mean" not in baseline.last_metrics

    low = _trainer(_edge_learning(alpha=0.2, tau=0.05))
    calls.clear()
    handle = low._target[0].register_forward_hook(_count)
    low_metrics = low.train_step_metrics(_edge_batch(alpha=0.2), materialize=False)
    handle.remove()
    assert len(calls) == 2
    assert "edge_munchausen_mean" in low_metrics
    assert torch.isfinite(low_metrics["loss"]).item()
    assert torch.isfinite(low_metrics["edge_munchausen_mean"]).item()
    assert float(low_metrics["edge_munchausen_mean"]) <= 0.0

    high = _trainer(_edge_learning(alpha=0.2, tau=0.5))
    high_metrics = high.train_step_metrics(_edge_batch(alpha=0.2), materialize=False)
    assert torch.isfinite(high_metrics["loss"]).item()
    # Identical target networks and priors: tau only scales the same bonus.
    assert float(high_metrics["edge_munchausen_mean"]) == pytest.approx(
        float(low_metrics["edge_munchausen_mean"]), abs=1e-6
    )
    assert float(high_metrics["loss"]) != pytest.approx(float(low_metrics["loss"]), abs=1e-9)


# ---------------------------------------------------------------------------
# Gate 3: PopArt


def test_popart_preserves_real_q_and_fold_round_trip():
    torch = pytest.importorskip("torch")
    _require_agent2_models()
    trainer = _trainer(_edge_learning(popart=0.2))
    observations = _edge_batch(alpha=0.0)["states"]
    before = trainer.q_values(observations)

    td = torch.tensor([0.5, -0.2, 1.3, 0.0], dtype=torch.float32)
    mu, sigma = trainer._popart_mu[0], trainer._popart_sigma[0]
    mu_new, sigma_new, ratio = trainer._popart_step(0, td, mu, sigma)
    assert float(sigma_new) > 0.0
    after = trainer.q_values(observations)
    assert np.max(np.abs(after - before)) < 1e-5

    # The exported folded weights reproduce the same real Q when reloaded with
    # the trainer's restored statistics.
    folded = trainer.export_flat_weights()
    trainer.load_flat_weights(folded)
    reloaded = trainer.q_values(observations)
    assert np.max(np.abs(reloaded - after)) < 1e-5

    # A fresh trainer starts at mu=0, sigma=1: the folded export is already in
    # real-Q units, so folding/unfolding is an identity there too.
    fresh = _trainer(_edge_learning(popart=0.2))
    fresh.load_flat_weights(folded)
    assert np.max(np.abs(fresh.q_values(observations) - after)) < 1e-5


def test_popart_checkpoint_fields_and_restore(tmp_path):
    torch = pytest.importorskip("torch")
    _require_agent2_models()
    from leo_fast.trainer import _CHECKPOINT_FIELDS, _checkpoint_model

    default = _trainer(_edge_learning())
    default_payload = default._checkpoint_payload()
    assert set(default_payload) == _CHECKPOINT_FIELDS
    assert "popart" not in default_payload
    assert "edge_kl_ood_gate" not in default_payload["model"]
    assert "edge_robust_agg" not in default_payload["model"]
    assert "edge_munchausen_tau" not in default_payload["options"]
    assert "edge_popart_beta" not in default_payload["options"]

    learning = _edge_learning(alpha=0.2, tau=0.2, popart=0.2, ood_gate=0.25, robust=True)
    metadata = _checkpoint_model(validate_config({"routing": "learned", "learning": learning}))
    assert metadata["edge_kl_ood_gate"] == 0.25
    assert metadata["edge_robust_agg"] is True

    trainer = _trainer(learning)
    observations = _edge_batch(alpha=0.2, width=ROBUST_OBSERVATION_WIDTH)["states"]
    assert trainer.edge_row_width == ROBUST_ROW_WIDTH
    trainer._popart_step(
        0, torch.tensor([0.5, -0.2, 1.3, 0.0], dtype=torch.float32),
        trainer._popart_mu[0], trainer._popart_sigma[0],
    )
    assert "edge_munchausen_tau" in trainer._checkpoint_options()
    assert "edge_popart_beta" in trainer._checkpoint_options()
    expected = trainer.q_values(observations)
    sigma = float(trainer._popart_sigma[0])

    path = tmp_path / "popart.pt"
    trainer.save_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert "popart" in payload
    assert payload["popart"]["mu"].shape == (1,)
    assert payload["popart"]["sigma"].dtype == torch.float32

    fresh = _trainer(learning)
    fresh.load_checkpoint(path)
    assert float(fresh._popart_sigma[0]) == pytest.approx(sigma)
    assert np.max(np.abs(fresh.q_values(observations) - expected)) < 1e-5

    corrupted = dict(payload)
    corrupted["popart"] = {
        "mu": payload["popart"]["mu"].clone(),
        "sigma": payload["popart"]["sigma"].clone(),
    }
    corrupted["popart"]["sigma"][0] = 0.0
    bad_path = tmp_path / "bad.pt"
    torch.save(corrupted, bad_path)
    with pytest.raises(ValueError, match="sigma"):
        _trainer(learning).load_checkpoint(bad_path)


def test_popart_and_default_q_values_agree_with_raw_network():
    torch = pytest.importorskip("torch")
    _require_agent2_models()
    batch = _edge_batch(alpha=0.0)
    observations = batch["states"]

    # Default branch: q_values is the raw network output, bit for bit.
    default = _trainer(_edge_learning())
    with torch.no_grad():
        raw = default._online[0](observations).numpy()
    assert np.array_equal(default.q_values(observations), raw)

    # PopArt branch: after a statistics update the public API is
    # mu_new + sigma_new * normalized_score, with action 0 held at the zero
    # reference because the score layer never emits it.
    trainer = _trainer(_edge_learning(popart=0.2))
    td = torch.tensor([0.5, -0.2, 1.3, 0.0], dtype=torch.float32)
    mu_new, sigma_new, _ratio = trainer._popart_step(
        0, td, trainer._popart_mu[0], trainer._popart_sigma[0]
    )
    with torch.no_grad():
        raw = trainer._online[0](observations)
    expected = np.concatenate(
        [
            raw[:, :1].numpy(),
            float(sigma_new) * raw[:, 1:].numpy() + float(mu_new),
        ],
        axis=1,
    )
    assert np.max(np.abs(trainer.q_values(observations) - expected)) < 1e-6
    assert np.array_equal(
        trainer.q_values(observations)[:, 0], np.zeros(4, dtype=np.float32)
    )

    # Freeze the SGD step so q_values() observes exactly the same weights as
    # the loss forward pass.  The assertion then isolates the statistics
    # mapping: q_mean/q_max must be derived with the post-rescale mu/sigma.
    optimizer = trainer._optimizers[0]
    original_step = optimizer.step

    def _frozen_step(*arguments, **keywords):
        return None

    optimizer.step = _frozen_step
    try:
        metrics = trainer.train_step_metrics(batch, materialize=False)
    finally:
        optimizer.step = original_step
    q_values = trainer.q_values(observations)
    assert abs(float(metrics["q_mean"]) - float(q_values.mean())) < 1e-5
    assert abs(float(metrics["q_max"]) - float(q_values.max())) < 1e-5


def test_popart_metrics_match_post_rescale_statistics_after_two_steps():
    torch = pytest.importorskip("torch")
    _require_agent2_models()
    trainer = _trainer(_edge_learning(popart=0.2))
    batch = _edge_batch(alpha=0.0)
    observations = batch["states"]
    captured = []
    handle = trainer._online[0].register_forward_hook(
        lambda module, inputs, output: captured.append(output.detach().clone())
    )
    try:
        for _ in range(2):
            captured.clear()
            metrics = trainer.train_step_metrics(batch, materialize=False)
    finally:
        handle.remove()
    assert captured, "the loss forward pass must be observed"
    q_used = captured[-1]
    mu, sigma = trainer._popart_mu[0], trainer._popart_sigma[0]
    # q_used is the post-rescale forward, so the post-step statistics are the
    # ones that map it back to real Q.
    manual = torch.cat((q_used[:, :1], sigma * q_used[:, 1:] + mu), dim=1)
    assert float(metrics["q_mean"]) == pytest.approx(float(manual.mean()), abs=1e-6)
    assert float(metrics["q_max"]) == pytest.approx(float(manual.max()), abs=1e-6)

    # q_values() must equal sigma * normalized score + mu with the current
    # post-optimizer weights and the restored statistics.
    with torch.no_grad():
        raw = trainer._online[0](observations)
    expected = np.concatenate(
        [
            raw[:, :1].numpy(),
            (float(sigma) * raw[:, 1:].numpy() + float(mu)),
        ],
        axis=1,
    )
    assert np.max(np.abs(trainer.q_values(observations) - expected)) < 1e-6

    # Two statistics-only updates keep every real Q entry invariant.
    td = torch.tensor([0.5, -0.2, 1.3, 0.0], dtype=torch.float32)
    before = trainer.q_values(observations)
    for _ in range(2):
        trainer._popart_step(
            0, td, trainer._popart_mu[0], trainer._popart_sigma[0]
        )
    after = trainer.q_values(observations)
    assert np.max(np.abs(after - before)) < 1e-5


def test_edge_kl_metric_uses_the_gated_prior_when_enabled():
    torch = pytest.importorskip("torch")
    models = _require_agent2_models()
    trainer = _trainer(_edge_learning(alpha=0.2, ood_gate=0.25))
    batch = _edge_batch(alpha=0.2)
    batch["states"].view(4, 4, EDGE_ROW_WIDTH)[..., 6] = 0.95
    batch["next_states"].view(4, 4, EDGE_ROW_WIDTH)[..., 6] = 0.95
    gate = models.edge_ood_gate_values(batch["states"], ood_gate=0.25)
    assert torch.equal(gate, torch.full((4,), 0.25))

    captured = []
    handle = trainer._online[0].register_forward_hook(
        lambda module, inputs, output: captured.append(output.detach().clone())
    )
    try:
        metrics = trainer.train_step_metrics(batch, materialize=False)
    finally:
        handle.remove()
    q_used = captured[-1]
    support = (batch["log_prior"] < 0) | torch.nn.functional.one_hot(
        batch["actions"], 5
    ).bool()
    gated_prior = gate[:, None] * batch["log_prior"]
    logits = (q_used / 0.2 + gated_prior).masked_fill(~support, -torch.inf)
    log_policy = logits.log_softmax(dim=1)
    expected = (
        log_policy.exp() * (log_policy - gated_prior).masked_fill(~support, 0.0)
    ).sum(dim=1).mean()
    assert float(metrics["edge_kl_mean"]) == pytest.approx(float(expected), abs=1e-6)

    ungated_logits = (q_used / 0.2 + batch["log_prior"]).masked_fill(
        ~support, -torch.inf
    )
    ungated_policy = ungated_logits.log_softmax(dim=1)
    ungated = (
        ungated_policy.exp()
        * (ungated_policy - batch["log_prior"]).masked_fill(~support, 0.0)
    ).sum(dim=1).mean()
    assert abs(float(ungated) - float(expected)) > 1e-6


# ---------------------------------------------------------------------------
# Gate 4: OOD gate


def test_ood_gate_values_healthy_broken_and_rain_fade():
    torch = pytest.importorskip("torch")
    models = _require_agent2_models()
    observations = torch.zeros((3, EDGE_OBSERVATION_WIDTH), dtype=torch.float32)
    rows = observations.view(3, 4, EDGE_ROW_WIDTH)
    rows[:, :, 0] = 1.0
    rows[:, :, 6] = 0.95
    rows[1, 2, 0] = 0.0  # broken edge: alive_count < 4
    rows[2, 0, 6] = 0.5  # rain fade on a live edge
    gate = models.edge_ood_gate_values(observations, ood_gate=0.25)
    assert gate.shape == (3,)
    assert gate.dtype == torch.float32
    assert float(gate[0]) == pytest.approx(0.25)
    assert float(gate[1]) == pytest.approx(1.0)
    assert float(gate[2]) == pytest.approx(1.0)
    # The default gate never leaves the identity value.
    assert torch.equal(
        models.edge_ood_gate_values(observations), torch.ones(3, dtype=torch.float32)
    )


def test_kl_soft_value_gate_scales_the_prior_only():
    torch = pytest.importorskip("torch")
    from leo_fast.trainer import _kl_soft_value

    q = torch.tensor(
        [[0.0, 1.0, 2.0, 0.5, -1.0], [0.0, -2.0, 0.0, 1.5, 0.0]], dtype=torch.float32
    )
    log_prior = torch.tensor(
        [[0.0, -0.5, -1.0, -2.0, -1.0], [0.0, -0.7, -0.7, -1.6, -1.6]],
        dtype=torch.float32,
    )
    legal = torch.tensor(
        [[False, True, True, True, False], [False, True, False, True, False]]
    )
    dones = torch.zeros(2, dtype=torch.bool)
    gate = torch.tensor([1.0, 0.25], dtype=torch.float32)
    base = _kl_soft_value(q, log_prior, legal, dones, 0.2)
    gated = _kl_soft_value(q, log_prior, legal, dones, 0.2, gate=gate)
    logits = (q / 0.2 + gate[:, None] * log_prior).masked_fill(~legal, -torch.inf)
    expected = 0.2 * logits.logsumexp(dim=1)
    torch.testing.assert_close(gated, expected, rtol=0, atol=1e-6)
    assert not torch.allclose(base, gated)


def test_trainer_ood_gate_short_circuits_at_default(monkeypatch):
    torch = pytest.importorskip("torch")
    models = _require_agent2_models()
    default = _trainer(_edge_learning(ood_gate=1.0))
    assert default._ood_gate_values(_edge_batch(alpha=0.0)["states"]) is None

    def _boom(*arguments, **keywords):
        raise AssertionError("default gate must not call edge_ood_gate_values")

    monkeypatch.setattr(models, "edge_ood_gate_values", _boom)
    assert default._ood_gate_values(_edge_batch(alpha=0.0)["states"]) is None
    monkeypatch.undo()

    enabled = _trainer(_edge_learning(ood_gate=0.5))
    gate = enabled._ood_gate_values(_edge_batch(alpha=0.0)["states"])
    assert gate is not None and float(gate.min()) >= 0.5


# ---------------------------------------------------------------------------
# Gate 5: configuration


def test_configuration_ranges_and_edge_tree_only_keys():
    base = {
        "routing": "learned",
        "learning": {
            "mode": "train",
            "model": {"observation": "edge_tree", "scope": "shared"},
        },
    }

    def _with(**overrides):
        payload = copy.deepcopy(base)
        payload["learning"].update(overrides)
        return payload

    with pytest.raises(ConfigError, match="edge_kl_ood_gate must be <= 1"):
        validate_config(_with(model={**base["learning"]["model"], "edge_kl_ood_gate": 1.5}))
    with pytest.raises(ConfigError, match="edge_kl_ood_gate must be >= 0"):
        validate_config(_with(model={**base["learning"]["model"], "edge_kl_ood_gate": -0.1}))
    with pytest.raises(ConfigError, match="edge_robust_agg must be a boolean"):
        validate_config(_with(model={**base["learning"]["model"], "edge_robust_agg": 1}))
    with pytest.raises(ConfigError, match="edge_munchausen_tau must be <= 1"):
        validate_config(_with(edge_munchausen_tau=1.5))
    with pytest.raises(ConfigError, match="edge_popart_beta must be <= 0.5"):
        validate_config(_with(edge_popart_beta=0.51))
    with pytest.raises(ConfigError, match="requires positive edge_kl_alpha"):
        validate_config(_with(edge_munchausen_tau=0.1))
    with pytest.raises(ConfigError, match="requires positive edge_kl_alpha"):
        validate_config(_with(
            edge_munchausen_tau=0.1,
            model={**base["learning"]["model"], "edge_kl_alpha": 0.0},
        ))
    # Positive alpha admits the bonus; the Munchausen bonus needs a prior.
    accepted = validate_config(_with(
        edge_munchausen_tau=0.1,
        model={**base["learning"]["model"], "edge_kl_alpha": 0.2},
    ))
    assert accepted["learning"]["edge_munchausen_tau"] == 0.1

    for forbidden in (
        {"learning": {**base["learning"], "model": {"observation": "flat_mean",
                                                     "scope": "shared",
                                                     "edge_kl_ood_gate": 0.5}}},
        {"learning": {**base["learning"], "model": {"observation": "flat_mean",
                                                     "scope": "shared",
                                                     "edge_robust_agg": True}}},
        {"learning": {**base["learning"], "model": {"observation": "flat_mean",
                                                     "scope": "shared"},
                      "edge_munchausen_tau": 0.1}},
        {"learning": {**base["learning"], "model": {"observation": "flat_mean",
                                                     "scope": "shared"},
                      "edge_popart_beta": 0.1}},
    ):
        with pytest.raises(ConfigError, match="observation=edge_tree"):
            validate_config({"routing": "learned", **forbidden})


# ---------------------------------------------------------------------------
# Gate 6: experiment plans


def _plan_for(cohort: str, *, with_cases: bool = True) -> dict:
    job = {
        "kind": "train",
        "cohort": cohort,
        "scenario": "S1_gravity_corridor",
        "scale": "tier1_66",
        "seed": 11,
        "arm": "default",
        "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
        "config_overrides": {
            "routing": "learned",
            "learning": {
                "mode": "train",
                "batch_size": 4,
                "model": {
                    "observation": "edge_tree",
                    "scope": "shared",
                    "hidden1": 8,
                    "hidden2": 8,
                },
            },
        },
        "device": "cpu",
    }
    if with_cases:
        job["episode_cases"] = [{
            "name": "rain",
            "scenario": "S6_outage_resilience",
            "scale": "tier1_66",
            "arm": "regional_damage",
            "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
            "config_overrides": {},
        }]
    return {
        "schema_version": er.PLAN_SCHEMA,
        "name": "v27-edge-tree-plan",
        "source_commit": "a" * 40,
        "jobs": [job],
        "train_seeds": [11],
        "validation_seeds": [71, 72],
        "eval_seeds": [101, 102],
        "training": {
            "max_episodes": 3,
            "validation_every": 1,
            "min_episodes": 1,
            "patience": 1,
            "min_delta": 0.0,
            "stopping_metric": "steady_delivery_rate",
            "stopping_direction": "higher",
            "batch_size": 4,
        },
        "ood": {
            "scenario": "S6_outage_resilience",
            "scale": "tier1_66",
            "arm": "regional_damage",
            "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
            "config_overrides": {},
        },
    }


@pytest.mark.parametrize("cohort", ["edge_tree_a", "edge_tree_b1", "edge_tree_b2"])
def test_episode_cases_parse_for_every_edge_tree_cohort(cohort):
    plan = er.parse_plan(_plan_for(cohort))
    assert plan.jobs[0].episode_cases[0].name == "rain"
    assert er.parse_plan(plan.as_mapping()) == plan


def test_episode_cases_require_edge_tree_training():
    with pytest.raises(er.PlanError, match="episode_cases require edge_tree training"):
        er.parse_plan(_plan_for("ddqn_gat"))
    analytic = _plan_for("edge_tree_a")
    analytic["jobs"][0]["kind"] = "analytic"
    analytic["jobs"][0]["cohort"] = "shortest_hop"
    with pytest.raises(er.PlanError, match="episode_cases require edge_tree training"):
        er.parse_plan(analytic)


def test_execution_semantics_record_modules_only_when_enabled():
    default = validate_config({
        "routing": "learned",
        "learning": {"mode": "train", "model": {
            "observation": "edge_tree", "scope": "shared",
        }},
    })
    _, semantics = er._bind_cohort_execution("train", "edge_tree_a", default)
    for key in ("edge_kl_ood_gate", "edge_robust_agg",
                "edge_munchausen_tau", "edge_popart_beta"):
        assert key not in semantics["actual_model"]
    er._validate_execution_semantics("train", "edge_tree_a", semantics)

    enabled_learning = _edge_learning(
        alpha=0.2, tau=0.2, popart=0.2, ood_gate=0.25, robust=True,
        aux=0.05, switch=0.1,
    )
    enabled_learning["model"]["edge_two_hop"] = True
    enabled = validate_config({
        "routing": "learned",
        "control": {"vis_k": 2},
        "learning": enabled_learning,
    })
    _, semantics = er._bind_cohort_execution("train", "edge_tree_b3", enabled)
    assert semantics["actual_model"]["edge_kl_ood_gate"] == 0.25
    assert semantics["actual_model"]["edge_robust_agg"] is True
    assert semantics["actual_model"]["edge_munchausen_tau"] == 0.2
    assert semantics["actual_model"]["edge_popart_beta"] == 0.2
    er._validate_execution_semantics("train", "edge_tree_b3", semantics)

    for field, value in (
        ("edge_kl_ood_gate", 2.0),
        ("edge_robust_agg", 1),
        ("edge_munchausen_tau", -0.1),
        ("edge_popart_beta", 0.6),
    ):
        corrupted = copy.deepcopy(semantics)
        corrupted["actual_model"][field] = value
        with pytest.raises(er.PlanError):
            er._validate_execution_semantics("train", "edge_tree_b3", corrupted)
