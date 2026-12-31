"""Identity-only alias for the platform's scalar, per-direction discounted UCB."""
import json

import pytest

from leo_fast import benchmark_v4, config, design, experiment_runner, pool, run_policy


ROUTES = ("orbital_discounted_ucb", "skylink_mab")


@pytest.mark.parametrize("routing", ROUTES)
def test_requested_name_and_snapshot_feedback_scope(routing):
    request = {"routing": routing}
    settings = config.validate_config(request)
    assert settings["routing"] == routing
    assert settings["routing_params"]["skylink_snapshot_feedback"] is False
    request["routing_params"] = {"skylink_snapshot_feedback": True}
    with pytest.raises(config.ConfigError, match="skylink_snapshot_feedback"):
        config.validate_config(request)
    request["control"] = {"local_telemetry_mode": "snapshot"}
    assert config.validate_config(request)["routing"] == routing


def test_ucb_aliases_share_local_selector_memory():
    def family(routing):
        return pool._memory_family("analytic", (66, 1000), "tier1_66", {"routing": routing})

    assert family("shortest_delay")
    assert all(family(name) == family("shortest_delay") for name in ROUTES)


@pytest.mark.parametrize("routing", ROUTES)
def test_v4_requires_explicit_ucb_snapshot_feedback(routing):
    case_id = "A2_load_1p0x"
    case = benchmark_v4.cases()[case_id]
    settings = case["config_overrides"]
    settings["routing"] = routing
    job = {key: case[key] for key in ("scenario", "scale", "arm", "overrides", "config_overrides")}
    job.update(kind="analytic", cohort=routing, seed=7, device="cpu")
    plan = {
        "schema_version": experiment_runner.PLAN_SCHEMA, "name": "ucb-preflight",
        "source_commit": "a" * 40, "jobs": [job],
        "train_seeds": [], "validation_seeds": [], "eval_seeds": [],
        "metadata": {"benchmark_case": case_id, "role": case["role"], "benchmark_suite": "v4"},
    }
    for flag in (None, False, True):
        if flag is not None:
            settings["routing_params"]["skylink_snapshot_feedback"] = flag
        parsed = experiment_runner.parse_plan(plan)
        if flag:
            assert "base" in design.preflight(parsed)
        else:
            with pytest.raises(ValueError, match="skylink_snapshot_feedback"):
                design.preflight(parsed)


def _congested_grid(mode, snapshot_feedback, drop_policy, granularity):
    # Opposite endpoints on a ring give two competing directions. A burst
    # spanning two snapshot boundaries exercises dispatch penalties and drops.
    return {
        "duration_s": 1.5, "seed": 7, "tie_break": "random", "granularity": granularity,
        "orbit": {
            "satellites": 6, "planes": 1, "inclination_deg": 0.0, "min_elevation_deg": 0.0,
            "geometry_loss": False, "max_isl_intra_km": 20_000.0, "max_isl_inter_km": 20_000.0,
        },
        "links": {
            "isl": {"constant_bps": 1_000_000, "buffer_bits": 12_000, "drop_policy": drop_policy},
            "uplink": {"constant_bps": 120_000_000, "buffer_bits": 480_000},
            "downlink": {"constant_bps": 120_000_000, "buffer_bits": 480_000},
        },
        "control": {"interval_s": 0.05, "ttl_s": 0.5, "vis_k": 3, "local_telemetry_mode": mode},
        "routing_params": {"attempt_isl_admission": True, "skylink_snapshot_feedback": snapshot_feedback},
        "max_hops": 8, "packet_pool_capacity": 1200,
    }


@pytest.mark.parametrize("mode,feedback,drop,granularity", [
    ("live", False, "drop_tail", "packet"),
    ("snapshot", False, "drop_tail", "packet"),
    ("snapshot", True, "drop_tail", "packet"),
    ("snapshot", True, "head_drop", "flowlet"),
])
def test_native_ucb_alias_exact_parity(mode, feedback, drop, granularity):
    core = pytest.importorskip("_leo_core")
    settings = _congested_grid(mode, feedback, drop, granularity)
    cells = ((0.0, 0.0), (0.0, 180.0))
    arrivals = [(0.044 + i * 0.001, 0, 1, 12_000, i % 2) for i in range(90)]
    results = []
    for routing in ROUTES:
        bound = config.bind_config(dict(settings, routing=routing))
        assert bound.normalized["routing"] == routing
        assert bound.routing_kind == core.RoutingKind.skylink_mab
        assert bound.sim_config.routing_params.skylink_snapshot_feedback is feedback
        summary = run_policy(bound, cells, arrivals, device="cpu", probe_flow_ids=[0, 1])
        ledger = summary["ledger"]
        assert sum(ledger["packets"]) == ledger["emitted_packets"] == len(arrivals)
        assert sum(ledger["bits"]) == ledger["emitted_bits"] == len(arrivals) * 12_000
        assert summary["probe_trace"]["row_count"] == len(arrivals)
        assert 0 < summary["probe_trace"]["delivered"] < len(arrivals)
        assert summary["skylink_feedback_penalties"] > 0
        if granularity == "flowlet":
            assert summary["flowlet_reuses"] > 0
        else:
            assert summary["steady_path_switches"] > 0
        # The native summary includes packet probes and NaNs for undefined
        # metrics. Compare all fields exactly, including the positions of NaNs.
        results.append(json.dumps(summary, sort_keys=True))
    assert results[0] == results[1]
