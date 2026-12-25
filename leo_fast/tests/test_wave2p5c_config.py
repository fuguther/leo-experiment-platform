"""Wave 2.5C BRACE fidelity config validation tests."""
from __future__ import annotations

import pytest

from leo_fast.config import ConfigError, validate_config


def test_wave2p5c_brace_defaults_and_valid_overrides():
    defaults = validate_config({})
    assert defaults["brace_sampling_mode"] == "flow_hash"
    assert defaults["brace_freeze_slow_weights"] is False

    overridden = validate_config(
        {
            "brace_sampling_mode": "packet_sample",
            "brace_freeze_slow_weights": True,
        }
    )
    assert overridden["brace_sampling_mode"] == "packet_sample"
    assert overridden["brace_freeze_slow_weights"] is True

    defaulted = validate_config(
        {
            "brace_sampling_mode": "flow_hash",
            "brace_freeze_slow_weights": False,
        }
    )
    assert defaulted["brace_sampling_mode"] == "flow_hash"
    assert defaulted["brace_freeze_slow_weights"] is False


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("brace_sampling_mode", "invalid"),
        ("brace_sampling_mode", 123),
        ("brace_sampling_mode", True),
        ("brace_freeze_slow_weights", "true"),
        ("brace_freeze_slow_weights", 123),
        ("brace_freeze_slow_weights", None),
    ],
)
def test_wave2p5c_brace_config_rejects_invalid_values(field, bad_value):
    with pytest.raises(ConfigError):
        validate_config({field: bad_value})
