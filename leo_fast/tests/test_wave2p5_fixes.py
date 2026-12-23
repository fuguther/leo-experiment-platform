"""Pure-Python regressions for Wave 2.5A simulation foundation fixes."""
from __future__ import annotations

from datetime import datetime, timezone
import math

import numpy as np
import pytest

from leo_fast import ephemeris as ephemeris_mod
from leo_fast import experiment_runner as er
from leo_fast import scenarios
from leo_fast.config import ConfigError, validate_config


def _ephemeris_from_positions(positions, start=None):
    return ephemeris_mod.EphemerisData(
        1.0,
        start or datetime(2026, 1, 1, tzinfo=timezone.utc),
        tuple(f"sat-{index}" for index in range(len(positions))),
        np.stack([np.asarray(positions, dtype=np.float64)] * 2, axis=0),
    )


def _old_source_order_selection(positions, max_range_km, max_degree):
    satellites = len(positions)
    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=2
    )
    candidate_limit = min(satellites - 1, max(8, max_degree * 4))
    candidates = set()
    for source in range(satellites):
        row = distances[source].copy()
        row[source] = np.inf
        order = np.lexsort((np.arange(satellites), row))
        selected_count = 0
        for target in order:
            distance = float(row[target])
            if not math.isfinite(distance) or distance > max_range_km:
                break
            candidates.add((min(source, int(target)), max(source, int(target))))
            selected_count += 1
            if selected_count == candidate_limit:
                break
    ordered = sorted(
        (source, target, float(distances[source, target]))
        for source, target in candidates
    )
    ordered.sort(key=lambda edge: (edge[0], edge[2], edge[1]))
    degree = [0] * satellites
    selected = []
    for source, target, distance in ordered:
        if degree[source] >= max_degree or degree[target] >= max_degree:
            continue
        selected.append((source, target, distance))
        degree[source] += 1
        degree[target] += 1
    return tuple(selected)


def test_build_topology_global_shortest_order_metadata_and_connectivity():
    positions = np.asarray(
        [
            [-983.1084297282945, 127.51262808110367, 426.3788365013739],
            [-1501.5920957319254, -3450.7590565421283, -1599.207893425094],
            [2159.211338878367, -657.3332150535684, -653.4132139313551],
            [3033.6038068850967, 987.0755843851946, 1404.6167172267653],
            [1698.8973187736437, -1814.8359383332518, 249.45238238089834],
            [300.4337829128515, -317.73322612099105, -2186.0636192791517],
        ]
    )
    old_selected = _old_source_order_selection(positions, 6000.0, 2)
    old_adjacency = [[] for _ in range(len(positions))]
    for index, (source, target, _) in enumerate(old_selected):
        old_adjacency[source].append((target, index))
        old_adjacency[target].append((source, index))
    old_components = ephemeris_mod._components(old_adjacency)

    topology = ephemeris_mod.build_topology_from_ephemeris(
        _ephemeris_from_positions(positions),
        max_range_km=6000.0,
        max_degree=2,
    )
    assert topology.metadata["component_count"] == 1
    assert topology.metadata["largest_component_size"] == len(positions)
    assert topology.metadata["isolated_satellites"] == []
    assert topology.metadata["component_count"] < len(old_components)

    # Global shortest-edge priority: with max_degree=1 the 1-unit edge (1, 2)
    # must beat the longer low-ID edge (0, 1) that legacy source-order picked.
    short_positions = np.asarray(
        [[6921.0, 0.0, 0.0], [6931.0, 0.0, 0.0], [6931.0, 1.0, 0.0]]
    )
    short_topology = ephemeris_mod.build_topology_from_ephemeris(
        _ephemeris_from_positions(short_positions),
        max_range_km=100.0,
        max_degree=1,
    )
    assert len(short_topology.edges) == 1
    assert short_topology.edges[0][:2] == (1, 2)
    assert short_topology.edges[0][2] == pytest.approx(1.0)
    assert short_topology.metadata["component_count"] == 2
    assert short_topology.metadata["largest_component_size"] == 2
    assert short_topology.metadata["isolated_satellites"] == [0]


def test_tier3_tle_propagates_ephemeris_max_isl_to_orbit(monkeypatch):
    positions = np.asarray(
        [[6921.0, 0.0, 0.0], [-6900.0, 100.0, 0.0]], dtype=np.float64
    )

    def fake_load_tle_ephemeris(path, *args, **kwargs):
        del path, args, kwargs
        return _ephemeris_from_positions(positions)

    monkeypatch.setattr(scenarios, "load_tle_ephemeris", fake_load_tle_ephemeris)
    bundle = scenarios.build_scenario(
        "S1_gravity_corridor",
        scale="tier3_tle",
        duration_s=0.2,
        load_mbps=1.0,
        tle_path="synthetic.tle",
        ephemeris_dt_s=0.1,
        ephemeris_max_neighbors=1,
        ephemeris_max_isl_km=20_000.0,
        corridor_pairs=[("new-york", "london")],
    )
    assert bundle.config["orbit"]["max_isl_intra_km"] == pytest.approx(20_000.0)
    assert bundle.config["orbit"]["max_isl_inter_km"] == pytest.approx(20_000.0)

    analytic = scenarios.build_scenario(
        "S1_gravity_corridor", scale="tier1_66", duration_s=0.2, load_mbps=1.0,
        corridor_pairs=[("new-york", "london")],
    )
    assert analytic.config["orbit"]["max_isl_intra_km"] == pytest.approx(6000.0)
    assert analytic.config["orbit"]["max_isl_inter_km"] == pytest.approx(6000.0)


def test_sanitize_conditional_metrics_and_guarded_delivery_reject_zero_delivery():
    conditional = (
        "mean_delay_s",
        "p50_delay_s",
        "p95_delay_s",
        "p99_delay_s",
        "max_delay_s",
        "cvar_delay_s",
        "mean_queue_s",
        "mean_propagation_s",
        "reordering_rate",
    )
    zero = {
        "steady_delivery_rate": 0.0,
        "steady_emitted_packets": 5,
        **{key: 0.0 for key in conditional},
    }
    sanitized = er.sanitize_conditional_summary_metrics(zero)
    assert sanitized["conditional_delay_defined"] is False
    assert all(sanitized[key] is None for key in conditional)
    assert sanitized["steady_emitted_packets"] == 5
    assert zero["p99_delay_s"] == 0.0  # input is not mutated

    delivered = {
        "steady_delivery_rate": 0.5,
        "steady_emitted_packets": 4,
        **{key: 0.01 for key in conditional},
    }
    normal = er.sanitize_conditional_summary_metrics(delivered)
    assert normal["conditional_delay_defined"] is True
    assert all(normal[key] == 0.01 for key in conditional)

    limits = {"p99_delay_s": 0.25, "reordering_rate": 0.1}
    rows = [
        {"phase": "validation", "summary": zero},
    ]
    assert er._guarded_delivery(rows, limits) <= -1.0e9
    sanitized_rows = [
        {"phase": "validation", "summary": sanitized},
    ]
    assert er._guarded_delivery(sanitized_rows, limits) <= -1.0e9
    feasible = [
        {
            "phase": str(index),
            "summary": {
                "steady_delivery_rate": rate,
                "p99_delay_s": 0.1,
                "reordering_rate": 0.02,
            },
        }
        for index, rate in enumerate((0.6, 0.9, 0.9))
    ]
    assert er._guarded_delivery(feasible, limits) == pytest.approx(0.8)


def test_config_extra_aoi_lag_per_hop_and_cost_include_propagation():
    defaults = validate_config({})
    assert defaults["control"]["extra_aoi_lag_per_hop"] is True
    assert defaults["learning"]["cost_include_propagation"] is False

    enabled = validate_config(
        {
            "control": {"extra_aoi_lag_per_hop": False},
            "learning": {"cost_include_propagation": True},
        }
    )
    assert enabled["control"]["extra_aoi_lag_per_hop"] is False
    assert enabled["learning"]["cost_include_propagation"] is True

    for invalid in (
        {"control": {"extra_aoi_lag_per_hop": 1}},
        {"learning": {"cost_include_propagation": "true"}},
    ):
        with pytest.raises(ConfigError):
            validate_config(invalid)


def test_bridge_pass_connects_clusters_beyond_candidate_cap():
    # Two dense clusters of 18 satellites each (> candidate_limit=16 when max_degree=4,
    # and > candidate_limit=8 when max_degree=1/2) separated by 500 km (< max_range_km=1000).
    # With max_degree=2, each 18-node cluster leaves at least one open node when one
    # extra satellite sits slightly outside the tight ring, so only the cross-component
    # bridge scan beyond candidate_limit can connect the two clusters.
    cluster_a = [[6921.0 + 0.5 * i, 0.0, 0.0] for i in range(19)]
    cluster_b = [[6921.0 + 0.5 * i, 500.0, 0.0] for i in range(19)]
    positions = np.asarray(cluster_a + cluster_b, dtype=np.float64)
    topology = ephemeris_mod.build_topology_from_ephemeris(
        _ephemeris_from_positions(positions),
        max_range_km=1000.0,
        max_degree=2,
    )
    assert topology.metadata["component_count"] == 1
    assert topology.metadata["isolated_satellites"] == []


def test_handle_summary_metric_returns_none_for_zero_delivery_conditional_metrics():
    zero = {
        "steady_delivery_rate": 0.0,
        "steady_emitted_packets": 10,
        "p99_delay_s": 0.0,
        "cvar_delay_s": 0.0,
        "reordering_rate": 0.0,
    }
    assert er._handle_summary_metric(zero, "p99_delay_s") is None
    assert er._handle_summary_metric(zero, "cvar_delay_s") is None
    assert er._handle_summary_metric(zero, "reordering_rate") is None
    assert er._handle_summary_metric(zero, "steady_delivery_rate") == 0.0


def test_codex_m1_and_m2_topology_connectivity_and_strict_range():
    # Codex M1 counterexample: y = [100, 0, 1, 2, 3, 4], max_degree=4,
    # max_range_km=120 must stay 1 connected component (no isolated sat 0).
    positions = np.asarray(
        [[6921.0, float(y), 0.0] for y in (100, 0, 1, 2, 3, 4)],
        dtype=np.float64,
    )
    topology = ephemeris_mod.build_topology_from_ephemeris(
        _ephemeris_from_positions(positions),
        max_range_km=120.0,
        max_degree=4,
    )
    assert topology.metadata["component_count"] == 1
    assert topology.metadata["isolated_satellites"] == []

    # Codex m2 counterexample: exact equality distance == max_range_km is
    # excluded (matching C++ Geometry::isl_margin strict > 0).
    exact_boundary = np.asarray(
        [[6921.0, 0.0, 0.0], [6921.0, 1000.0, 0.0]],
        dtype=np.float64,
    )
    with pytest.raises(ephemeris_mod.EphemerisError):
        ephemeris_mod.build_topology_from_ephemeris(
            _ephemeris_from_positions(exact_boundary),
            max_range_km=1000.0,
            max_degree=2,
        )


def test_codex_b3_m4_m5_m3_formal_aggregation_and_guarded_delivery():
    # Codex B3: formal _cohort_metrics / aggregate_receipts must treat
    # zero-delivery seed conditional delays as missing (not 0.0 averaged in).
    receipts = []
    for seed, delivered, rate, delay in (
        (1, 0, 0.0, 0.0),
        (2, 5, 1.0, 0.2),
    ):
        receipts.append(
            {
                "status": "success",
                "job_id": f"job-{seed}",
                "identity": {
                    "source_commit": "abc",
                    "execution": {"device": "cpu"},
                    "job": {
                        "kind": "analytic",
                        "cohort": "shortest_delay",
                        "scenario": "S1_gravity_corridor",
                        "scale": "tier1_66",
                        "arm": "default",
                        "seed": seed,
                    },
                },
                "summary": {
                    "steady_delivery_rate": rate,
                    "steady_emitted_packets": 5,
                    "p99_delay_s": delay,
                    "cvar_delay_s": delay,
                    "reordering_rate": 0.0,
                    "ledger": {"emitted_packets": 5, "packets": [delivered]},
                },
            }
        )
    aggregated = er.aggregate_receipts(receipts)
    stats = {row["metric"]: row for row in aggregated}
    assert stats["p99_delay_s"]["mean"] == pytest.approx(0.2)
    assert stats["p99_delay_s"]["n"] == 1
    assert stats["p99_delay_s"]["missing"] == 1
    assert stats["cvar_delay_s"]["mean"] == pytest.approx(0.2)
    assert stats["cvar_delay_s"]["n"] == 1
    assert stats["cvar_delay_s"]["missing"] == 1

    # Codex M4: zero-delivery candidate must score strictly worse than any
    # delivering candidate with finite guard violation (e.g. p99=0.8 vs 0.2 -> -3.0).
    limits = {"p99_delay_s": 0.2, "reordering_rate": 0.1}
    zero_cand = er._guarded_delivery(
        [
            {
                "phase": "v0",
                "summary": {
                    "steady_delivery_rate": 0.0,
                    "steady_emitted_packets": 5,
                    "p99_delay_s": 0.0,
                    "reordering_rate": 0.0,
                },
            }
        ],
        limits,
    )
    violating_delivering = er._guarded_delivery(
        [
            {
                "phase": "v0",
                "summary": {
                    "steady_delivery_rate": 1.0,
                    "steady_emitted_packets": 5,
                    "p99_delay_s": 0.8,
                    "reordering_rate": 0.0,
                },
            }
        ],
        limits,
    )
    assert violating_delivering == pytest.approx(-3.0)
    assert zero_cand < violating_delivering

    # Codex M5: steady_emitted_packets == 0 with warmup deliveries in ledger
    # must NOT treat steady conditional delays as defined or pass guarded score.
    empty_steady = {
        "steady_delivery_rate": 0.0,
        "steady_emitted_packets": 0,
        "ledger": {"emitted_packets": 5, "packets": [5]},
        "p99_delay_s": 0.0,
        "reordering_rate": 0.0,
    }
    assert er.sanitize_conditional_summary_metrics(empty_steady)["p99_delay_s"] is None
    assert er._guarded_delivery(
        [
            {"phase": "v0", "summary": empty_steady},
            {
                "phase": "v1",
                "summary": {
                    "steady_delivery_rate": 1.0,
                    "steady_emitted_packets": 5,
                    "p99_delay_s": 0.05,
                    "reordering_rate": 0.0,
                },
            },
            {
                "phase": "v2",
                "summary": {
                    "steady_delivery_rate": 1.0,
                    "steady_emitted_packets": 5,
                    "p99_delay_s": 0.05,
                    "reordering_rate": 0.0,
                },
            },
        ],
        limits,
    ) < 0.0

    # Codex m3: zero-delivery sample in a group must NOT mask NaN on a
    # delivering sibling sample in the same group.
    with pytest.raises(er.EvaluationInvariantError):
        er._guarded_delivery(
            [
                {
                    "phase": "v0",
                    "summary": {
                        "steady_delivery_rate": 0.0,
                        "steady_emitted_packets": 5,
                        "p99_delay_s": None,
                        "reordering_rate": None,
                    },
                },
                {
                    "phase": "v0",
                    "summary": {
                        "steady_delivery_rate": 1.0,
                        "steady_emitted_packets": 5,
                        "p99_delay_s": float("nan"),
                        "reordering_rate": 0.0,
                    },
                },
            ],
            limits,
        )


def test_config_force_direct_delivery_validation():
    defaults = validate_config({})
    assert defaults["learning"]["force_direct_delivery"] is False
    enabled = validate_config({"learning": {"force_direct_delivery": True}})
    assert enabled["learning"]["force_direct_delivery"] is True
    with pytest.raises(ConfigError):
        validate_config({"learning": {"force_direct_delivery": 1}})


def test_codex_r2_m1_star_bridge_reattach_and_m4_n1_n2():
    # Codex r2 M1 counterexample: node 0 can only reach node 1 (< 100 km),
    # while nodes 2..5 saturate node 1's degree=4 at 10 km. The constrained
    # reattach swap must connect all 6 satellites in 1 component.
    positions = np.asarray(
        [
            [7020.8, 0.0, 0.0],
            [6921.0, 0.0, 0.0],
            [6921.0, 10.0, 0.0],
            [6921.0, 0.0, 10.0],
            [6921.0, -10.0, 0.0],
            [6921.0, 0.0, -10.0],
        ],
        dtype=np.float64,
    )
    topology = ephemeris_mod.build_topology_from_ephemeris(
        _ephemeris_from_positions(positions),
        max_range_km=100.0,
        max_degree=4,
    )
    assert topology.metadata["component_count"] == 1
    assert topology.metadata["isolated_satellites"] == []

    # Codex r2 M4 counterexample: even with extreme limit=1e-10 (delivering
    # score = -2e9), zero-delivery candidate must NEVER displace delivering best.
    limits = {"p99_delay_s": 0.25, "reordering_rate": 1e-10}
    zero_rows = [
        {
            "phase": "v0",
            "summary": {
                "steady_delivery_rate": 0.0,
                "steady_emitted_packets": 5,
                "p99_delay_s": 0.0,
                "reordering_rate": 0.0,
            },
        }
    ]
    deliv_rows = [
        {
            "phase": "v0",
            "summary": {
                "steady_delivery_rate": 1.0,
                "steady_emitted_packets": 5,
                "p99_delay_s": 0.1,
                "reordering_rate": 0.2,
            },
        }
    ]
    assert er._guarded_delivery_rank_key(deliv_rows, limits) > er._guarded_delivery_rank_key(zero_rows, limits)
    z_score = er._guarded_delivery(zero_rows, limits)
    d_score = er._guarded_delivery(deliv_rows, limits)
    assert not er._is_guarded_improvement(z_score, True, d_score, False, "higher", 0.0)
    assert er._is_guarded_improvement(d_score, False, z_score, True, "higher", 0.0)

    # Codex r2 N1 counterexample: mean_hops must be excluded (missing) on 0 delivery.
    receipts = []
    for seed, delivered, rate, hops in ((1, 0, 0.0, 0.0), (2, 5, 1.0, 4.0)):
        receipts.append(
            {
                "status": "success",
                "job_id": f"hops-{seed}",
                "identity": {
                    "source_commit": "abc",
                    "execution": {"device": "cpu"},
                    "job": {
                        "kind": "analytic",
                        "cohort": "shortest_delay",
                        "scenario": "S1_gravity_corridor",
                        "scale": "tier1_66",
                        "arm": "default",
                        "seed": seed,
                    },
                },
                "summary": {
                    "steady_delivery_rate": rate,
                    "steady_emitted_packets": 5,
                    "p99_delay_s": 0.2 if delivered else 0.0,
                    "mean_hops": hops,
                    "ledger": {"emitted_packets": 5, "packets": [delivered]},
                },
            }
        )
    agg = {row["metric"]: row for row in er.aggregate_receipts(receipts)}
    assert agg["mean_hops"]["mean"] == pytest.approx(4.0)
    assert agg["mean_hops"]["n"] == 1
    assert agg["mean_hops"]["missing"] == 1

    # Codex r2 N2: flat_mean & neighbor_1hop checkpoint model metadata must
    # declare origin_queue observation_semantics so pre-PR checkpoints cannot
    # silently load into the new finite-buffer normalization scale.
    import importlib.util
    from leo_fast.config import ORIGIN_QUEUE_OBSERVATION_SEMANTICS
    from leo_fast import trainer as trainer_mod

    for obs in ("flat_mean", "neighbor_1hop"):
        cfg = validate_config({"routing": "learned", "learning": {"mode": "frozen", "model": {"observation": obs}}})
        assert trainer_mod._checkpoint_model(cfg)["observation_semantics"] == ORIGIN_QUEUE_OBSERVATION_SEMANTICS
        if importlib.util.find_spec("torch") is not None:
            from leo_fast import primal_trainer as primal_mod

            assert primal_mod._checkpoint_model(cfg)["observation_semantics"] == ORIGIN_QUEUE_OBSERVATION_SEMANTICS


def test_primal_checkpoint_cost_include_propagation_and_semantics(tmp_path):
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed in local Mac environment")
    import torch
    from leo_fast.primal_trainer import PrimalCVaRTrainer

    base_cfg = validate_config(
        {
            "routing": "primal_cvar",
            "orbit": {"satellites": 4, "planes": 2},
            "learning": {
                "mode": "train",
                "cost_include_propagation": False,
                "model": {
                    "scope": "shared",
                    "observation": "flat_mean",
                    "policy_mode": "stochastic_logits",
                    "hidden1": 8,
                    "hidden2": 8,
                },
            },
        }
    )
    trainer = PrimalCVaRTrainer(base_cfg, device="cpu")
    ckpt = tmp_path / "primal_false.pt"
    trainer.save_checkpoint(ckpt)
    # Same config loads cleanly.
    PrimalCVaRTrainer(base_cfg, device="cpu").load_checkpoint(ckpt)
    # Legacy checkpoint missing cost_include_propagation defaults to False.
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    payload.pop("cost_include_propagation")
    legacy_ckpt = tmp_path / "primal_legacy.pt"
    torch.save(payload, legacy_ckpt)
    PrimalCVaRTrainer(base_cfg, device="cpu").load_checkpoint(legacy_ckpt)
    # Mismatched cost_include_propagation=True must be rejected loudly.
    prop_cfg = validate_config(
        {
            "routing": "primal_cvar",
            "orbit": {"satellites": 4, "planes": 2},
            "learning": {
                "mode": "train",
                "cost_include_propagation": True,
                "model": {
                    "scope": "shared",
                    "observation": "flat_mean",
                    "policy_mode": "stochastic_logits",
                    "hidden1": 8,
                    "hidden2": 8,
                },
            },
        }
    )
    with pytest.raises(ValueError, match="cost_include_propagation"):
        PrimalCVaRTrainer(prop_cfg, device="cpu").load_checkpoint(ckpt)
    # Pre-PR checkpoint missing observation_semantics must be rejected loudly.
    old_sem_payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    old_sem_payload["model"].pop("observation_semantics")
    old_sem_ckpt = tmp_path / "primal_old_sem.pt"
    torch.save(old_sem_payload, old_sem_ckpt)
    with pytest.raises(ValueError, match="checkpoint model"):
        PrimalCVaRTrainer(base_cfg, device="cpu").load_checkpoint(old_sem_ckpt)
