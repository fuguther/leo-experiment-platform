"""Config, design preflight, and binding checks for P0-4 selective escape."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from leo_fast import config, design, run_policy
from leo_fast import experiment_runner as runner
from leo_fast.config import ConfigError, bind_config, validate_config


P04_V2_FLAGS = (
    "p04_flow_adaptive_hysteresis",
    "p04_flow_progress_veto",
    "p04_slack_feasibility",
)
P04_DEFAULTS = {
    **dict.fromkeys(P04_V2_FLAGS, False),
    "p04_revisit_penalty_s": 0.030,
    "p04_revisit_window": 8,
    "p04_stagnation_grace": 4,
    "p04_stagnation_step_s": 0.008,
    "p04_stagnation_cap_s": 0.120,
    "p04_congestion_gate_occ": 0.85,
    "p04_emergency_margin_hops": 12,
    "p04_flow_hysteresis_s": 0.0,
    "p04_flow_break_occ": 0.65,
    "p04_flow_idle_s": 0.025,
}
P04_DOUBLE_FIELDS = (
    "p04_revisit_penalty_s",
    "p04_stagnation_step_s",
    "p04_stagnation_cap_s",
    "p04_congestion_gate_occ",
    "p04_flow_hysteresis_s",
    "p04_flow_break_occ",
    "p04_flow_idle_s",
)
P04_INTEGER_LIMITS = {
    "p04_revisit_window": (0, 8),
    "p04_stagnation_grace": (0, 255),
    "p04_emergency_margin_hops": (0, 255),
}
P04_DIAGNOSTIC_COUNTERS = (
    "p04_revisit_penalties",
    "p04_stagnation_penalties",
    "p04_congestion_gated",
    "p04_emergency_rescues",
    "p04_flow_sticky_kept",
    "p04_flow_sticky_broken",
    "p04_slack_pruned",
    "p04_slack_all_infeasible",
    "p04_flow_progress_vetoed",
    "p04_revisit_changed_action",
    "p04_flow_affinity_changed_action",
)


def test_p04_routing_config_defaults_and_overrides() -> None:
    normalized = validate_config(
        {
            "routing": "ddv_selective_escape",
            "control": {
                "enabled": True,
                "enable_ddv": True,
                "local_telemetry_mode": "snapshot",
            },
        }
    )
    assert normalized["routing"] == "ddv_selective_escape"
    assert normalized["control"]["local_telemetry_mode"] == "snapshot"
    for key, expected in P04_DEFAULTS.items():
        assert normalized["routing_params"][key] == expected

    overrides = {
        **dict.fromkeys(P04_V2_FLAGS, True),
        "p04_revisit_penalty_s": 0.05,
        "p04_revisit_window": 4,
        "p04_stagnation_grace": 2,
        "p04_stagnation_step_s": 0.01,
        "p04_stagnation_cap_s": 0.2,
        "p04_congestion_gate_occ": 0.5,
        "p04_emergency_margin_hops": 6,
        "p04_flow_hysteresis_s": 0.04,
        "p04_flow_break_occ": 0.7,
        "p04_flow_idle_s": 0.1,
    }
    normalized = validate_config(
        {
            "routing": "ddv_selective_escape",
            "control": {"enabled": True, "enable_ddv": True},
            "routing_params": overrides,
        }
    )
    for key, expected in overrides.items():
        assert normalized["routing_params"][key] == expected


@pytest.mark.parametrize("key", P04_V2_FLAGS)
def test_v2_requires_explicit_booleans(key: str) -> None:
    assert validate_config({})["routing_params"][key] is False
    for bad in (0, 1, 1.0, None, "false", "true"):
        with pytest.raises(ConfigError, match=key):
            validate_config({"routing_params": {key: bad}})


@pytest.mark.parametrize("key", P04_V2_FLAGS)
def test_missing_v2_binding_is_optional_only_for_unused_defaults(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    core = MagicMock()
    fields = validate_config({})["routing_params"]
    core.RoutingParams = type("RoutingParams", (), {
        name: default for name, default in fields.items() if name != key
    })
    monkeypatch.setattr(config, "_binding_module", lambda: core)
    assert not hasattr(bind_config({}).sim_config.routing_params, key)
    with pytest.raises(ConfigError, match=key):
        bind_config({"routing_params": {key: True}})
    with pytest.raises(ConfigError, match=key):
        bind_config({
            "routing": "ddv_selective_escape",
            "control": {"enabled": True, "enable_ddv": True},
        })


@pytest.mark.parametrize("key", P04_DOUBLE_FIELDS)
def test_p04_double_fields_reject_invalid_values(key: str) -> None:
    base = {
        "routing": "ddv_selective_escape",
        "control": {"enabled": True, "enable_ddv": True},
    }
    for bad in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ConfigError, match=key):
            validate_config(
                {**base, "routing_params": {key: bad}}
            )
    if key in ("p04_congestion_gate_occ", "p04_flow_break_occ"):
        with pytest.raises(ConfigError, match=key):
            validate_config(
                {**base, "routing_params": {key: 1.01}}
            )


@pytest.mark.parametrize("key,limits", P04_INTEGER_LIMITS.items())
def test_p04_integer_fields_reject_invalid_values(
    key: str, limits: tuple[int, int]
) -> None:
    minimum, maximum = limits
    base = {
        "routing": "ddv_selective_escape",
        "control": {"enabled": True, "enable_ddv": True},
    }
    for bad in (minimum - 1, maximum + 1, 1.0):
        with pytest.raises(ConfigError, match=key):
            validate_config({**base, "routing_params": {key: bad}})


def test_p04_routing_requires_ddv_control() -> None:
    with pytest.raises(
        ConfigError,
        match=(
            "routing=ddv_selective_escape requires control.enabled=true "
            "and control.enable_ddv=true"
        ),
    ):
        validate_config({"routing": "ddv_selective_escape"})
    for enabled, enable_ddv in ((False, True), (True, False), (False, False)):
        with pytest.raises(ConfigError, match="ddv_selective_escape"):
            validate_config(
                {
                    "routing": "ddv_selective_escape",
                    "control": {
                        "enabled": enabled,
                        "enable_ddv": enable_ddv,
                    },
                }
            )


def _plan(routing: str, *, enabled: bool, enable_ddv: bool):
    raw = {
        "schema_version": runner.PLAN_SCHEMA,
        "name": "p04-selective-escape-preflight",
        "source_commit": "a" * 40,
        "jobs": [
            {
                "kind": "analytic",
                "cohort": routing,
                "scenario": "S1_gravity_corridor",
                "scale": "tier1_66",
                "seed": 7,
                "arm": "default",
                "overrides": {"duration_s": 0.2, "load_mbps": 1.0},
                "config_overrides": {
                    "routing": routing,
                    "duration_s": 0.2,
                    "control": {
                        "enabled": enabled,
                        "enable_ddv": enable_ddv,
                        "interval_s": 0.05,
                        "ttl_s": 2.0,
                    },
                },
                "device": "cpu",
            }
        ],
        "train_seeds": [],
        "validation_seeds": [],
        "eval_seeds": [],
    }
    return runner.parse_plan(raw)


def test_design_preflight_accepts_p04_routing() -> None:
    design.preflight(_plan("ddv_selective_escape", enabled=True, enable_ddv=True))


def test_design_preflight_rejects_p04_routing_without_ddv_control() -> None:
    for enabled, enable_ddv in ((True, False), (False, True), (False, False)):
        plan = _plan(
            "ddv_selective_escape", enabled=enabled, enable_ddv=enable_ddv
        )
        with pytest.raises(
            design.DesignError,
            match=(
                "routing=ddv_selective_escape requires control.enabled=true "
                "and control.enable_ddv=true"
            ),
        ):
            design.preflight(plan)


def test_p04_native_binding() -> None:
    module = pytest.importorskip("_leo_core")
    routing_enum = getattr(module, "RoutingKind", None)
    if routing_enum is None or not hasattr(
        routing_enum, "ddv_selective_escape"
    ):
        pytest.skip("native _leo_core extension predates P0-4 selective escape")
    assert hasattr(routing_enum, "ddv_selective_escape")
    params = module.RoutingParams()
    for key, expected in P04_DEFAULTS.items():
        assert getattr(params, key) == pytest.approx(expected)
    for key in P04_DIAGNOSTIC_COUNTERS:
        assert hasattr(module.DdvDiagnostics, key)
    bound = bind_config(
        {
            "routing": "ddv_selective_escape",
            "control": {"enabled": True, "enable_ddv": True},
        }
    )
    assert bound.routing_kind == routing_enum.ddv_selective_escape
    for key, expected in P04_DEFAULTS.items():
        assert getattr(bound.sim_config.routing_params, key) == pytest.approx(
            expected
        )


@pytest.mark.parametrize("longitude,pruned,fallback", [(45.0, 1, 0), (180.0, 0, 1)])
def test_v2_native_summary(longitude: float, pruned: int, fallback: int) -> None:
    pytest.importorskip("_leo_core")
    bound = bind_config({
        "routing": "ddv_selective_escape",
        "control": {"enabled": True, "enable_ddv": True, "interval_s": 0.05},
        "duration_s": 0.2,
        "max_hops": 1,
        "orbit": {
            "satellites": 8,
            "planes": 1,
            "inclination_deg": 0.0,
            "geometry_loss": False,
            "max_isl_intra_km": 20_000.0,
            "max_isl_inter_km": 20_000.0,
        },
        "routing_params": {
            **dict.fromkeys(P04_V2_FLAGS, True),
            "p04_flow_hysteresis_s": 0.005,
        },
    })
    for key in P04_V2_FLAGS:
        assert getattr(bound.sim_config.routing_params, key) is True
    summary = run_policy(
        bound, [(0.0, 0.0), (0.0, longitude)], [(0.06, 0, 1, 12_000, 0)], device="cpu"
    )
    diag = summary["ddv_diag"]
    assert diag["decisions"] == 1
    assert diag["p04_slack_pruned"] == pruned
    assert diag["p04_slack_all_infeasible"] == fallback
    for key in P04_DIAGNOSTIC_COUNTERS:
        assert type(diag[key]) is int
        assert 0 <= diag[key] <= diag["decisions"]
