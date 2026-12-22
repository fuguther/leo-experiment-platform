"""Pure-Python configuration contracts for Wave-2C control-plane baselines."""
from __future__ import annotations

import pytest

from leo_fast.config import (
    ConfigError,
    validate_config,
    validate_config_override_fields,
)
from leo_fast.experiment_runner import ANALYTIC_ROUTE_BY_COHORT_SUFFIX


NEW_ROUTINGS = (
    "brace_control",
    "elb_periodic_control",
    "elb_transition_control",
    "dbpr_ddd_control",
    "dtdr_local",
    "shortest_propagation",
    "brace_oracle",
)
EXISTING_ROUTING_MAP = {
    "shortest_hop": "shortest_hop",
    "shortest_delay": "shortest_delay",
    "backpressure": "backpressure",
    "flowlet_ecmp": "flowlet_ecmp",
    "composite_spf": "composite_spf",
    "elb": "elb",
    "dbpr": "dbpr",
    "dbpr_rect_box": "dbpr",
    "brace": "brace",
    "llb": "llb",
    "skylink_mab": "skylink_mab",
    "ddv": "ddv",
    "ti_lfa_srdt": "ti_lfa_srdt",
    "dtdr": "dtdr",
    "oracle": "oracle",
    "oracle_ceiling": "oracle",
}


def _config(routing: str, **overrides):
    value = {"routing": routing}
    value.update(overrides)
    return value


@pytest.mark.parametrize("routing", NEW_ROUTINGS)
def test_new_routing_names_and_defaults_validate(routing):
    normalized = validate_config(
        _config(
            routing,
            control={"enabled": True},
        )
    )
    assert normalized["routing"] == routing
    assert normalized["brace_period_s"] == 0.5
    assert normalized["brace_a1"] == 0.0005
    assert normalized["brace_a2"] == 0.01
    assert normalized["brace_chi1"] == 0.2
    assert normalized["brace_chi2"] == 0.3
    assert normalized["brace_epsilon"] == 1e-8
    assert normalized["brace_max_detour_hops"] == 2
    assert normalized["brace_kappa"] == 4.0
    assert normalized["elb_warning"] == 0.55
    assert normalized["elb_busy"] == 0.80
    assert normalized["elb_reduction"] == 0.30
    validate_config_override_fields(
        {
            "routing": routing,
            "brace_period_s": 0.5,
            "brace_max_detour_hops": 2,
            "elb_warning": 0.55,
            "elb_busy": 0.80,
            "elb_reduction": 0.30,
        }
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"brace_period_s": 0.0},
        {"brace_period_s": -0.1},
        {"brace_a1": -1e-9},
        {"brace_a2": 1.01},
        {"brace_a1": 0.02, "brace_a2": 0.01},
        {"brace_a1": 0.01, "brace_a2": 0.01},
        {"brace_chi1": -0.1},
        {"brace_chi1": 1.1},
        {"brace_chi2": -0.1},
        {"brace_chi2": 1.1},
        {"brace_epsilon": 0.0},
        {"brace_epsilon": -1e-8},
        {"brace_epsilon": 1.1},
        {"brace_max_detour_hops": -1},
        {"brace_max_detour_hops": 1.5},
        {"elb_warning": -0.1},
        {"elb_warning": 1.1},
        {"elb_busy": -0.1},
        {"elb_busy": 1.1},
        {"elb_warning": 0.8, "elb_busy": 0.8},
        {"elb_warning": 0.9, "elb_busy": 0.2},
        {"elb_reduction": -0.1},
        {"elb_reduction": 1.1},
    ],
)
def test_parameter_ranges_reject_invalid_values(overrides):
    with pytest.raises(ConfigError):
        validate_config(_config("brace_control", **overrides))


def test_parameter_ranges_accept_valid_boundaries():
    normalized = validate_config(
        _config(
            "elb_periodic_control",
            brace_period_s=1e-6,
            brace_a1=0.0,
            brace_a2=1.0,
            brace_chi1=0.0,
            brace_chi2=1.0,
            brace_epsilon=1.0,
            brace_max_detour_hops=0,
            elb_warning=0.0,
            elb_busy=1.0,
            elb_reduction=1.0,
        )
    )
    assert normalized["brace_period_s"] == 1e-6
    assert normalized["brace_a1"] == 0.0
    assert normalized["brace_a2"] == 1.0
    assert normalized["brace_chi1"] == 0.0
    assert normalized["brace_chi2"] == 1.0
    assert normalized["brace_epsilon"] == 1.0
    assert normalized["brace_max_detour_hops"] == 0
    assert normalized["elb_warning"] == 0.0
    assert normalized["elb_busy"] == 1.0
    assert normalized["elb_reduction"] == 1.0


def test_dtdr_local_requires_control_but_brace_and_elb_transition_allow_disabled():
    for routing in ("brace_control", "elb_periodic_control", "elb_transition_control"):
        normalized = validate_config(
            _config(routing, control={"enabled": False})
        )
        assert normalized["control"]["enabled"] is False
    with pytest.raises(ConfigError, match="dtdr_local"):
        validate_config(_config("dtdr_local", control={"enabled": False}))


def test_dbpr_ddd_control_rejects_brick_and_disabled_control():
    brick = {
        "routing": "dbpr_ddd_control",
        "orbit": {"satellites": 6, "planes": 2, "topology_kind": "brick_3isl"},
    }
    with pytest.raises(ConfigError, match="dbpr_ddd_control"):
        validate_config(brick)
    with pytest.raises(ConfigError, match="dbpr_ddd_control"):
        validate_config(_config("dbpr_ddd_control", control={"enabled": False}))
    normalized = validate_config(_config("dbpr_ddd_control"))
    assert normalized["control"]["enabled"] is True
    assert normalized["orbit"]["topology_kind"] == "grid_4isl"


def test_experiment_runner_routing_mapping_covers_new_and_preserves_existing():
    for routing in NEW_ROUTINGS:
        assert ANALYTIC_ROUTE_BY_COHORT_SUFFIX[routing] == routing
    for suffix, expected in EXISTING_ROUTING_MAP.items():
        assert ANALYTIC_ROUTE_BY_COHORT_SUFFIX[suffix] == expected


def test_partial_native_binding_rejects_missing_active_or_overridden_fields(monkeypatch):
    import leo_fast.config as cfg_mod
    from leo_fast.config import bind_config

    omitted_sim_fields = frozenset({
        "brace_period_s", "brace_a1", "brace_a2", "brace_chi1",
        "brace_chi2", "brace_epsilon", "brace_max_detour_hops",
        "elb_warning", "elb_busy", "elb_reduction",
    })

    class _PermissiveObj:
        def __init__(self, blocked: frozenset[str] = frozenset()):
            object.__setattr__(self, "_blocked", blocked)

        def __getattr__(self, name: str):
            if name in object.__getattribute__(self, "_blocked"):
                raise AttributeError(name)
            return None

        def __setattr__(self, name: str, value):
            if name in object.__getattribute__(self, "_blocked"):
                raise AttributeError(name)
            object.__setattr__(self, name, value)

    class _PermissiveEnum:
        def __getattr__(self, name: str):
            return name

    class _PartialCore:
        def __getattr__(self, name: str):
            if name == "SimConfig":
                return lambda: _PermissiveObj(omitted_sim_fields)
            if name.endswith(("Config", "Params")):
                return lambda: _PermissiveObj()
            return _PermissiveEnum()

    monkeypatch.setattr(cfg_mod, "_binding_module", lambda: _PartialCore())

    # Legacy routing with defaults stays backward-compatible with old fake SimConfig.
    bound = bind_config({"routing": "shortest_delay"})
    assert bound.normalized["routing"] == "shortest_delay"

    # Active brace_control must NOT silently skip missing native brace_period_s.
    with pytest.raises(ConfigError, match="brace_period_s"):
        bind_config({"routing": "brace_control"})

    # Explicit non-default override on any routing must NOT be silently dropped.
    with pytest.raises(ConfigError, match="brace_period_s"):
        bind_config({"routing": "shortest_delay", "brace_period_s": 0.125})

    # Active elb_transition_control must NOT silently skip missing elb_warning.
    with pytest.raises(ConfigError, match="elb_warning"):
        bind_config({"routing": "elb_transition_control"})
