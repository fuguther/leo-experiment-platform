"""Contracts for the strict paper configuration surface."""
from __future__ import annotations

import copy
import importlib
import json
import re

import pytest

from leo_fast import paper_contract as paper


REQUIRED_TOP_LEVEL = (
    "routing",
    "granularity",
    "max_hops",
    "duration_s",
    "warmup_s",
    "seed",
    "device",
    "diag_track_packet_revisit",
    "orbit",
    "links",
    "access",
    "control",
    "routing_params",
)


def valid_raw() -> dict:
    return {
        "routing": "shortest_propagation",
        "granularity": "packet",
        "max_hops": 32,
        "duration_s": 60.0,
        "warmup_s": 5.0,
        "seed": 7,
        "device": "cpu",
        "diag_track_packet_revisit": True,
        "orbit": {
            "topology_mode": "orbital_grid",
            "satellites": 66,
            "planes": 6,
            "altitude_km": 550.0,
            "inclination_deg": 53.0,
            "min_elevation_deg": 20.0,
            "min_isl_clearance_km": 100.0,
        },
        "links": {
            "isl": {"constant_bps": 1_000_000.0},
            "uplink": {"constant_bps": 1_000_000.0},
            "downlink": {"constant_bps": 1_000_000.0},
        },
        "access": {
            "flow_ingress_mode": "flow_sticky_geometry",
            "max_ingress_beams": 2,
        },
        "control": {
            "enabled": True,
            "local_telemetry_mode": "snapshot",
            "interval_s": 0.05,
            "trigger": "periodic",
            "advertise_visible_egress": True,
            "extra_aoi_lag_per_hop": False,
        },
        "routing_params": {
            "multi_egress_anycast": True,
            "attempt_isl_admission": True,
        },
    }


def flatten(value, prefix="", out=None):
    if out is None:
        out = {}
    if isinstance(value, dict):
        if not value:
            out[prefix] = value
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else key
            flatten(item, child, out)
    else:
        out[prefix] = value
    return out


def test_constants_match_contract():
    assert isinstance(paper.PAPER_ALLOWED_POLICIES, frozenset)
    assert paper.PAPER_ALLOWED_POLICIES == frozenset(
        {
            "shortest_propagation",
            "shortest_delay",
            "flowlet_ecmp",
            "brace_control",
            "elb_transition_control",
            "ti_lfa_srdt",
            "ddv",
            "ddv_causal_pred",
            "ddv_loop_escape",
            "learned",
            "primal_cvar",
            "wide_corridor",
        }
    )
    assert {
        "skylink_snapshot_feedback",
        "dead_end_crankback_ttl_s",
        "dtdr_avoid_ttl_s",
        "edge_aux_weight",
        "knn_legacy",
    } <= set(paper.FORBIDDEN_LEGACY_KEYS)


def test_valid_config_normalizes_complete_deep_copy_and_full_sha():
    raw = valid_raw()
    raw_copy = copy.deepcopy(raw)
    first = paper.validate_strict_paper_config(raw)

    assert raw == raw_copy  # input is never mutated
    assert first["device"] == "cpu"
    assert first["diag_track_packet_revisit"] is True
    assert first["routing"] == "shortest_propagation"
    assert first["granularity"] == "packet"
    assert first["warmup_s"] == 5.0

    # Paper-critical explicit nested fields.
    assert first["orbit"]["topology_mode"] == "orbital_grid"
    assert first["orbit"]["min_isl_clearance_km"] == 100.0
    assert first["orbit"]["min_elevation_deg"] == 20.0
    assert first["access"]["flow_ingress_mode"] == "flow_sticky_geometry"
    assert first["access"]["max_ingress_beams"] == 2
    assert first["control"]["enabled"] is True
    assert first["control"]["local_telemetry_mode"] == "snapshot"
    assert first["control"]["interval_s"] == 0.05
    assert first["control"]["trigger"] == "periodic"
    assert first["control"]["advertise_visible_egress"] is True
    assert first["control"]["extra_aoi_lag_per_hop"] is False
    assert first["routing_params"]["multi_egress_anycast"] is True
    assert first["routing_params"]["attempt_isl_admission"] is True

    # Complete defaults from config._DEFAULTS are materialized, never omitted.
    assert first["orbit"]["satellites"] == 66
    assert first["links"]["isl"]["buffer_bits"] == 120000
    assert first["links"]["isl"]["rate_model"] == "constant"
    assert first["control"]["packet_bits"] == 800
    assert first["control"]["ttl_s"] == 10.0
    assert first["strict_paper_mode"] is True
    assert "model" in first["learning"]
    assert "reward" in first["learning"]
    assert "primal" in first["learning"]

    sha = paper.compute_paper_contract_sha256(raw_copy)
    assert re.fullmatch(r"[0-9a-f]{64}", sha)
    assert sha == paper.compute_paper_contract_sha256(copy.deepcopy(first))
    assert sha == paper.compute_paper_contract_sha256(valid_raw())

    # Canonical copy is deep and independent in both directions.
    raw["seed"] = 999
    assert first["seed"] == 7
    first["seed"] = 123
    assert raw["seed"] == 999

    changed = valid_raw()
    changed["control"]["packet_bits"] = 1600
    assert paper.compute_paper_contract_sha256(changed) != sha

    # Idempotent canonicalization.
    assert paper.validate_strict_paper_config(valid_raw()) == paper.validate_strict_paper_config(
        paper.validate_strict_paper_config(valid_raw())
    )


def test_no_forbidden_legacy_key_or_value_in_normalized_output():
    normalized = paper.validate_strict_paper_config(valid_raw())
    flat = flatten(normalized)
    for key in flat:
        leaf = key.rsplit(".", 1)[-1]
        assert leaf not in paper.FORBIDDEN_LEGACY_KEYS
    for value in flat.values():
        assert value not in paper.FORBIDDEN_LEGACY_KEYS
    serialized = json.dumps(normalized, ensure_ascii=False)
    for legacy in paper.FORBIDDEN_LEGACY_KEYS:
        assert legacy not in serialized


@pytest.mark.parametrize("field", REQUIRED_TOP_LEVEL)
def test_each_missing_required_top_level_field_raises(field):
    raw = valid_raw()
    del raw[field]
    with pytest.raises(ValueError) as excinfo:
        paper.validate_strict_paper_config(raw)
    assert field in str(excinfo.value)


def test_all_missing_required_fields_reported_together():
    with pytest.raises(ValueError) as excinfo:
        paper.validate_strict_paper_config({})
    message = str(excinfo.value)
    for field in REQUIRED_TOP_LEVEL:
        assert field in message


@pytest.mark.parametrize(
    ("target", "key", "value"),
    [
        ("top", "dead_end_crankback_ttl_s", 0.0),
        ("top", "dead_end_crankback_capacity", 128),
        ("control", "dtdr_avoid_ttl_s", 0.4),
        ("routing_params", "skylink_snapshot_feedback", True),
        ("learning", "edge_aux_weight", 0.05),
        ("orbit", "knn_legacy", None),
    ],
)
def test_forbidden_legacy_keys_and_values_are_rejected(target, key, value):
    raw = valid_raw()
    if target == "top":
        raw[key] = value
    elif target == "orbit" and key == "knn_legacy":
        # Legacy topology shortcut appears as either a key or value.
        raw["orbit"]["topology_mode"] = "knn_legacy"
    else:
        if target == "learning":
            raw["learning"] = {key: value}
        else:
            raw[target][key] = value
    with pytest.raises(ValueError) as excinfo:
        paper.validate_strict_paper_config(raw)
    message = str(excinfo.value)
    assert "legacy" in message
    assert (key if target != "orbit" else "knn_legacy") in message


@pytest.mark.parametrize(
    ("mutator", "expected"),
    [
        (lambda r: r.__setitem__("device", "cuda"), "device"),
        (
            lambda r: r["control"].__setitem__("local_telemetry_mode", "live"),
            "local_telemetry_mode",
        ),
        (
            lambda r: r["orbit"].__setitem__("topology_mode", "knn_legacy"),
            "knn_legacy",
        ),
        (
            lambda r: r["orbit"].__setitem__("min_isl_clearance_km", 0.0),
            "min_isl_clearance_km",
        ),
        (
            lambda r: r["orbit"].__setitem__("min_elevation_deg", 10.0),
            "min_elevation_deg",
        ),
        (
            lambda r: r["access"].__setitem__("flow_ingress_mode", "single_highest"),
            "flow_ingress_mode",
        ),
        (
            lambda r: r["access"].__setitem__("max_ingress_beams", 0),
            "max_ingress_beams",
        ),
        (
            lambda r: r["control"].__setitem__("enabled", False),
            "enabled",
        ),
        (
            lambda r: r["control"].__setitem__("interval_s", 0.25),
            "interval_s",
        ),
        (
            lambda r: r["control"].__setitem__("trigger", "threshold_voi"),
            "trigger",
        ),
        (
            lambda r: r["control"].__setitem__("advertise_visible_egress", False),
            "advertise_visible_egress",
        ),
        (
            lambda r: r["control"].__setitem__("extra_aoi_lag_per_hop", True),
            "extra_aoi_lag_per_hop",
        ),
        (
            lambda r: r["routing_params"].__setitem__("multi_egress_anycast", False),
            "multi_egress_anycast",
        ),
        (
            lambda r: r["routing_params"].__setitem__("attempt_isl_admission", False),
            "attempt_isl_admission",
        ),
        (
            lambda r: r.__setitem__("diag_track_packet_revisit", False),
            "diag_track_packet_revisit",
        ),
    ],
)
def test_strict_paper_constraints_reject_bad_values(mutator, expected):
    raw = valid_raw()
    mutator(raw)
    with pytest.raises(ValueError) as excinfo:
        paper.validate_strict_paper_config(raw)
    assert expected in str(excinfo.value)


def test_missing_nested_required_fields_and_unknown_fields_raise():
    for target, fields in (
        ("orbit", ("topology_mode", "min_isl_clearance_km", "min_elevation_deg")),
        ("access", ("flow_ingress_mode", "max_ingress_beams")),
        (
            "control",
            (
                "enabled",
                "local_telemetry_mode",
                "interval_s",
                "trigger",
                "advertise_visible_egress",
                "extra_aoi_lag_per_hop",
            ),
        ),
        (
            "routing_params",
            ("multi_egress_anycast", "attempt_isl_admission"),
        ),
    ):
        removed = valid_raw()
        removed[target].pop(fields[0])
        with pytest.raises(ValueError) as excinfo:
            paper.validate_strict_paper_config(removed)
        assert fields[0] in str(excinfo.value)

    unknown_top = valid_raw()
    unknown_top["not_a_real_field"] = 1
    with pytest.raises(ValueError, match="not_a_real_field"):
        paper.validate_strict_paper_config(unknown_top)

    for target in ("orbit", "access", "control", "routing_params"):
        unknown_nested = valid_raw()
        unknown_nested[target]["not_a_real_field"] = 1
        with pytest.raises(ValueError, match="not_a_real_field"):
            paper.validate_strict_paper_config(unknown_nested)


@pytest.mark.parametrize("routing", sorted(paper.PAPER_ALLOWED_POLICIES))
def test_all_paper_allowed_policies_are_accepted(routing):
    raw = valid_raw()
    raw["routing"] = routing
    if routing == "flowlet_ecmp":
        raw["granularity"] = "flowlet"
    elif routing in ("ddv", "ddv_causal_pred", "ddv_loop_escape"):
        raw["control"]["enable_ddv"] = True
    elif routing == "learned":
        raw["learning"] = {"mode": "frozen"}
    elif routing == "primal_cvar":
        raw["learning"] = {"mode": "frozen", "model": {"policy_mode": "stochastic_logits"}}
    elif routing == "wide_corridor":
        raw["corridor"] = {"policy": "C0", "schedule": []}
    result = paper.validate_strict_paper_config(raw)
    assert result["routing"] == routing
    assert result["strict_paper_mode"] is True


def test_overrides_bypass_and_production_cross_validation():
    # Codex P0-2: unknown/legacy keys inside top-level overrides must be rejected.
    bypass = valid_raw()
    bypass["overrides"] = {"dbpr_rect_box": True, "learning": {"residual_beta": 1}}
    with pytest.raises(ValueError, match="unknown fields"):
        paper.validate_strict_paper_config(bypass)

    # Codex P0-1: routing='learned' with learning.mode='off' must be rejected by
    # cross-validation against production config.validate_config().
    bad_learned = valid_raw()
    bad_learned["routing"] = "learned"
    with pytest.raises(ValueError, match="production config invalid"):
        paper.validate_strict_paper_config(bad_learned)

    # Explicit strict_paper_mode=False or non-bool must be rejected.
    for bad_flag in (False, "not_a_bool", 0):
        bad_mode = valid_raw()
        bad_mode["strict_paper_mode"] = bad_flag
        with pytest.raises(ValueError, match="strict_paper_mode"):
            paper.validate_strict_paper_config(bad_mode)

    # Forbidden C++ strict_paper_mode rewards must be rejected at contract layer.
    bad_reward = valid_raw()
    bad_reward["routing"] = "learned"
    bad_reward["learning"] = {"mode": "train", "reward": {"kind": "excess_delay"}}
    with pytest.raises(ValueError, match="excess_delay"):
        paper.validate_strict_paper_config(bad_reward)

    bad_outage_r = valid_raw()
    bad_outage_r["routing"] = "learned"
    bad_outage_r["learning"] = {
        "mode": "train",
        "model": {"observation": "edge_tree"},
        "edge_outage_aware_reward": True,
    }
    with pytest.raises(ValueError, match="edge_outage_aware_reward"):
        paper.validate_strict_paper_config(bad_outage_r)

    # Codex R2 P1-2: bool/int type confusion (True == 1, 0 == False) must NOT
    # be silently stripped as default values before production validation.
    for bad_learning in ({"replay_strata": True}, {"edge_round_replay": 0}):
        bad_typed = valid_raw()
        bad_typed["learning"] = bad_learning
        with pytest.raises(ValueError, match="production config invalid"):
            paper.validate_strict_paper_config(bad_typed)

    # to_sim_config() output must cleanly pass production validate_config().
    from leo_fast import config as prod_config

    paper_cfg = paper.validate_strict_paper_config(valid_raw())
    sim_cfg = paper.to_sim_config(paper_cfg)
    validated = prod_config.validate_config(sim_cfg)
    assert validated["strict_paper_mode"] is True


@pytest.mark.parametrize("routing", ["shortest_hop", "llb", "skylink_mab", "brace_oracle"])
def test_disallowed_policies_are_rejected(routing):
    raw = valid_raw()
    raw["routing"] = routing
    with pytest.raises(ValueError, match="routing"):
        paper.validate_strict_paper_config(raw)


def test_orbit_overrides_can_explicitly_select_orbital_grid():
    raw = valid_raw()
    del raw["orbit"]["topology_mode"]
    raw["orbit"]["overrides"] = {
        "topology_mode": "orbital_grid",
        "min_isl_clearance_km": 100.0,
        "min_elevation_deg": 20.0,
    }
    result = paper.validate_strict_paper_config(raw)
    assert result["orbit"]["topology_mode"] == "orbital_grid"
    assert result["orbit"]["min_isl_clearance_km"] == 100.0

    raw_bad = valid_raw()
    del raw_bad["orbit"]["topology_mode"]
    with pytest.raises(ValueError, match="topology_mode"):
        paper.validate_strict_paper_config(raw_bad)


def test_diff_card_green_for_authorized_difference():
    base = paper.validate_strict_paper_config(valid_raw())
    changed = copy.deepcopy(base)
    changed["control"]["enable_ddv"] = True
    changed["links"]["isl"]["constant_bps"] = 2_000_000.0
    allowed = {"control.enable_ddv", "links.isl.constant_bps"}

    ok, card = paper.render_effective_diff_card(
        base,
        changed,
        label_a="基线A",
        label_b="实验B",
        allowed_diff_keys=allowed,
    )
    assert ok is True
    assert "PASS" in card
    assert "绿牌" in card
    assert "FAIL" not in card
    assert "未授权" not in card
    assert "基线A" in card and "实验B" in card
    assert "control.enable_ddv" in card
    assert "links.isl.constant_bps" in card
    assert "已授权" in card


def test_diff_card_green_when_identical():
    base = paper.validate_strict_paper_config(valid_raw())
    ok, card = paper.render_effective_diff_card(
        base,
        copy.deepcopy(base),
        label_a="A",
        label_b="B",
        allowed_diff_keys=set(),
    )
    assert ok is True
    assert "PASS" in card and "绿牌" in card
    assert "FAIL" not in card
    assert "未授权" not in card


def test_diff_card_red_for_unauthorized_granularity_telemetry_packet_bits():
    base = paper.validate_strict_paper_config(valid_raw())
    changed = copy.deepcopy(base)
    changed["control"]["enable_ddv"] = True  # authorized
    changed["granularity"] = "flowlet"  # unauthorized
    changed["control"]["local_telemetry_mode"] = "live"  # unauthorized
    changed["control"]["packet_bits"] = 1600  # unauthorized

    ok, card = paper.render_effective_diff_card(
        base,
        changed,
        label_a="论文基线A",
        label_b="候选B",
        allowed_diff_keys={"control.enable_ddv"},
    )
    assert ok is False
    assert "FAIL ❌ 检测到未授权口径漂移" in card
    assert "红牌" in card
    assert "granularity" in card
    assert "control.local_telemetry_mode" in card
    assert "control.packet_bits" in card
    assert "packet" in card and "flowlet" in card
    assert "live" in card and "1600" in card
    # Authorized difference is displayed separately, not as a red item.
    assert "control.enable_ddv" in card
    assert "已授权" in card
    assert "未授权暗改差异：**3** 项" in card


def test_diff_card_red_lists_multiple_unauthorized_with_missing_keys():
    left = {"control": {"packet_bits": 800}, "granularity": "packet"}
    right = {"control": {"packet_bits": 1600, "enable_ddv": True}}
    ok, card = paper.render_effective_diff_card(
        left,
        right,
        label_a="A",
        label_b="B",
        allowed_diff_keys={"control.enable_ddv"},
    )
    assert ok is False
    assert "FAIL ❌ 检测到未授权口径漂移" in card
    assert "control.packet_bits" in card
    assert "granularity" in card
    assert "（缺失）" in card
    assert "control.enable_ddv" in card


def test_python_native_defaults_parity():
    try:
        importlib.import_module("_leo_core")
    except Exception:
        with pytest.raises(RuntimeError, match="_leo_core"):
            paper.check_python_native_defaults_parity()
    else:
        result = paper.check_python_native_defaults_parity()
        assert result == []


def test_python_native_defaults_parity_raises_when_missing(monkeypatch):
    def missing(name: str):
        raise ImportError("no native extension")

    monkeypatch.setattr(paper.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="_leo_core"):
        paper.check_python_native_defaults_parity()


def test_strict_paper_mode_end_to_end_native_binding():
    pytest.importorskip("_leo_core")
    from leo_fast import config as prod_config
    from leo_fast.runner import create_simulation

    raw = valid_raw()
    raw["duration_s"] = 0.2
    raw["warmup_s"] = 0.0
    paper_cfg = paper.validate_strict_paper_config(raw)
    bound = prod_config.bind_config(paper.to_sim_config(paper_cfg))
    assert bound.sim_config.strict_paper_mode is True

    sim = create_simulation(
        raw,
        [(0.0, 0.0), (0.0, 60.0)],
        [],
        strict_paper=True,
    )
    sim.run_until(0.2)
    summary = sim.finalize()
    assert summary["ledger"]["emitted_packets"] == 0


def test_experiment_runner_strict_paper_identity_payload():
    from leo_fast import experiment_runner as er

    raw = valid_raw()
    plan = er.parse_plan(
        {
            "name": "strict_identity_regression",
            "schema_version": "leo-fast-experiment-plan-v1",
            "source_commit": "0" * 40,
            "train_seeds": [],
            "validation_seeds": [],
            "eval_seeds": [101],
            "jobs": [
                {
                    "kind": "analytic",
                    "device": "cpu",
                    "cohort": "shortest_delay",
                    "seed": 101,
                    "scenario": "S1_gravity_corridor",
                    "arm": "default",
                    "scale": "tier1_66",
                    "overrides": {"ephemeris_topology_mode": "orbital_grid"},
                    "config_overrides": {"strict_paper_mode": True},
                }
            ],
            "execution": {"priority": 1},
        }
    )
    job = plan.jobs[0]
    cfg = copy.deepcopy(raw)
    cfg.pop("device", None)
    cfg["strict_paper_mode"] = True
    identity = er._identity_payload(
        plan=plan,
        job=job,
        source_provenance={"commit": "0" * 40},
        config=cfg,
        execution_semantics={"routing": "shortest_delay"},
        material={
            "cells": [],
            "arrivals": [],
            "outages": [],
            "ephemeris": None,
            "topology": None,
            "flow_classes": {},
        },
    )
    assert "paper_contract_sha256" in identity
    assert len(identity["paper_contract_sha256"]) == 64
