import pytest

from leo_fast.config import ConfigError, validate_config


def control(**kwargs):
    return validate_config({
        "orbit": {"satellites": 3, "planes": 1},
        "seed": 17, "routing": "ddv", "control": kwargs,
    })["control"]


def test_ddv_independent_defaults():
    old = control()
    assert old == control(ddv_bounded_queue=False, ddv_asymmetric_smoothing=False,
                          ddv_queue_cap_s=0.024, ddv_eta_up=0.45, ddv_eta_down=0.15)
    for key in ("ddv_bounded_queue", "ddv_asymmetric_smoothing"):
        assert control(**{key: True}) == {**old, key: True}
    assert control(ddv_queue_cap_s=0.028, ddv_eta_up=1, ddv_eta_down=0)["ddv_queue_cap_s"] == 0.028


@pytest.mark.parametrize("key,value", [
    ("ddv_bounded_queue", 1), ("ddv_asymmetric_smoothing", "false"),
    ("ddv_queue_cap_s", 0), ("ddv_queue_cap_s", float("inf")),
    ("ddv_eta_up", -0.1), ("ddv_eta_down", 1.1), ("ddv_eta_up", float("nan")),
])
def test_ddv_invalid(key, value):
    with pytest.raises(ConfigError, match=key):
        control(**{key: value})


@pytest.mark.parametrize("enabled", [False, True])
def test_ddv_receipt_roundtrip(enabled):
    import json
    from leo_fast.experiment_runner import _as_typed_summary, _success_receipt

    raw = {"events": 12}
    if enabled:
        raw["ddv_diagnostics"] = dict(bounded_calls=9, saturated=3, up=2, down=1, bypass=4)
    receipt = _success_receipt(
        recipe_id="test", identity={"source_provenance": {}},
        started_at="start", finished_at="end", wall_s=0.0, runs=[],
        summary=_as_typed_summary(raw),
    )
    assert json.loads(json.dumps(receipt))["summary"] == raw
