"""Config, design preflight, and binding checks for mechanism baselines."""
from __future__ import annotations

import sys

import pytest

from leo_fast import design
from leo_fast import experiment_runner as runner
from leo_fast.config import ConfigError, bind_config, validate_config


NEW_ROUTINGS = ("ddv_causal_pred", "ddv_loop_escape")


@pytest.mark.parametrize("routing", NEW_ROUTINGS)
def test_new_baseline_routing_requires_ddv_control(routing: str) -> None:
    with pytest.raises(
        ConfigError,
        match=rf"routing={routing} requires control.enabled=true and control.enable_ddv=true",
    ):
        validate_config({"routing": routing})
    with pytest.raises(ConfigError, match=routing):
        validate_config(
            {
                "routing": routing,
                "control": {"enabled": False, "enable_ddv": True},
            }
        )
    with pytest.raises(ConfigError, match=routing):
        validate_config(
            {
                "routing": routing,
                "control": {"enabled": True, "enable_ddv": False},
            }
        )

    normalized = validate_config(
        {
            "routing": routing,
            "control": {
                "enabled": True,
                "enable_ddv": True,
                "local_telemetry_mode": "snapshot",
            },
        }
    )
    assert normalized["routing"] == routing
    assert normalized["control"]["local_telemetry_mode"] == "snapshot"


def _plan(routing: str, *, enabled: bool, enable_ddv: bool):
    raw = {
        "schema_version": runner.PLAN_SCHEMA,
        "name": "mechanism-baselines-preflight",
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


@pytest.mark.parametrize("routing", NEW_ROUTINGS)
def test_design_preflight_rejects_new_baselines_without_ddv_control(
    routing: str,
) -> None:
    for enabled, enable_ddv in ((True, False), (False, True), (False, False)):
        plan = _plan(routing, enabled=enabled, enable_ddv=enable_ddv)
        with pytest.raises(
            design.DesignError,
            match=(
                rf"routing={routing} requires control.enabled=true "
                "and control.enable_ddv=true"
            ),
        ):
            design.preflight(plan)


def test_native_binding_exposes_new_routing_kinds() -> None:
    module = sys.modules.get("_leo_core")
    if module is None:
        try:
            import _leo_core as module  # type: ignore[no-redef]
        except ModuleNotFoundError:
            pytest.skip("native _leo_core extension is unavailable for this interpreter")
    routing_enum = getattr(module, "RoutingKind", None)
    if routing_enum is None or not all(
        hasattr(routing_enum, name) for name in NEW_ROUTINGS
    ):
        pytest.skip("native _leo_core extension predates mechanism baselines")
    for name in NEW_ROUTINGS:
        assert hasattr(routing_enum, name)
        bound = bind_config(
            {
                "routing": name,
                "control": {"enabled": True, "enable_ddv": True},
            }
        )
        assert bound.routing_kind == getattr(routing_enum, name)
