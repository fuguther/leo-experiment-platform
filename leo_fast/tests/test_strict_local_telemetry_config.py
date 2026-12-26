"""Config and binding checks for strict local telemetry mode."""
from __future__ import annotations

import sys

import pytest

from leo_fast.config import ConfigError, validate_config


def test_local_telemetry_mode_defaults_live() -> None:
    normalized = validate_config({})
    assert normalized["control"]["local_telemetry_mode"] == "live"


def test_local_telemetry_mode_snapshot_requires_enabled_control() -> None:
    normalized = validate_config(
        {"control": {"local_telemetry_mode": "snapshot"}}
    )
    assert normalized["control"]["local_telemetry_mode"] == "snapshot"
    assert normalized["control"]["enabled"] is True
    with pytest.raises(
        ConfigError,
        match="control.local_telemetry_mode=snapshot requires control.enabled=true",
    ):
        validate_config(
            {
                "control": {
                    "enabled": False,
                    "local_telemetry_mode": "snapshot",
                }
            }
        )


def test_local_telemetry_mode_rejects_unknown_values() -> None:
    with pytest.raises(ConfigError):
        validate_config({"control": {"local_telemetry_mode": "bogus"}})


def test_local_telemetry_mode_live_with_disabled_control_is_valid() -> None:
    normalized = validate_config(
        {"control": {"enabled": False, "local_telemetry_mode": "live"}}
    )
    assert normalized["control"]["local_telemetry_mode"] == "live"


def test_native_binding_exposes_local_telemetry_mode() -> None:
    module = sys.modules.get("_leo_core")
    if module is None:
        try:
            import _leo_core as module  # type: ignore[no-redef]
        except ModuleNotFoundError:
            pytest.skip("native _leo_core extension is unavailable for this interpreter")
    assert hasattr(module, "LocalTelemetryMode")
    config = module.ControlConfig()
    assert hasattr(config, "local_telemetry_mode")
    config.local_telemetry_mode = module.LocalTelemetryMode.snapshot
    assert config.local_telemetry_mode == module.LocalTelemetryMode.snapshot
