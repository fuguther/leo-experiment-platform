from types import SimpleNamespace

import pytest

from CODE.scripts.stale_state_screen import QueueExposure, plan


def test_offered_work_can_exceed_capacity_while_service_remains_bounded():
    queue = QueueExposure(100, monitored_links=("isl:3:8",))
    for source in ("a", "b"):
        packet = SimpleNamespace(src=source, dst="c", bits=60)
        queue.record_isl_offer(0.25, 3, 8, packet, "prebuffer_first")
    queue.record_isl_offer(0.25, 3, 8, packet, "committed")
    result = {
        "link_available_windows": [
            {"stage": "isl", "link_id": "isl:3:8",
             "start": 0.0, "end": 0.5, "rate_bps": 200}],
        "link_service_windows": [
            {"stage": "isl", "link_id": "isl:3:8",
             "start": 0.10, "end": 0.40, "rate_bps": 200}],
        "local_routing_measurements": {
            "control_wire_windows": [("isl:3:8", 0.40, 0.45, 200)]},
    }
    row, = queue.link_pressure(result, [(0.0, 0.5)])["isl:3:8"]
    assert row["in_steady_window"]
    assert row["first_choice_load"] == pytest.approx(1.2)
    assert row["committed_queue_bits"] == 60
    assert row["data_service_util"] == pytest.approx(0.6)
    assert row["control_service_util"] == pytest.approx(0.1)
    assert len(row["first_choice_bits_by_od"]) == 2


def test_p0_calibration_and_screen_have_matched_shortest_path_controls():
    calibration = list(plan("p0-calibration", [43]))
    screen = list(plan("p0-screen", [43]))
    assert len(calibration) == 2
    assert all(cell in screen for cell in calibration)
    assert {(age, budget) for scene, load, _, policy, age, budget in screen
            if scene == "pressure" and policy == "queue"} == {
                (0, 0), (0, 6), (50, 0), (50, 6), (100, 0), (100, 6)}


def test_p0_alternating_plan_pairs_ages_within_each_greedy_rule():
    cells = list(plan("p0-alternating", [42]))
    assert len(cells) == 7
    assert cells[0] == (
        "pressure_alternating", "overload", 42, "sp", 50, 0)
    assert {(policy, age) for _, _, _, policy, age, _ in cells
            if policy != "sp"} == {
                (policy, age) for policy in ("queue", "softmax")
                for age in (0, 50, 100)}


def test_p0_alternating_stress_is_a_matched_intensity_change():
    base = list(plan("p0-alternating", [42]))
    stress = list(plan("p0-alternating-stress", [42]))
    assert [cell[3:] for cell in stress] == [cell[3:] for cell in base]
    assert {cell[0] for cell in stress} == {"pressure_alternating_stress"}
    severe = list(plan("p0-alternating-severe", [42]))
    buffered = list(plan("p0-alternating-buffer8", [42]))
    assert [cell[3:] for cell in severe] == [cell[3:] for cell in base]
    assert [cell[3:] for cell in buffered] == [cell[3:] for cell in base]
    assert {cell[0] for cell in severe} == {"pressure_alternating_severe"}
    assert {cell[0] for cell in buffered} == {"pressure_alternating_buffer8"}
    fixed = list(plan("p0-corridor-switch", [42]))
    assert [cell[3:] for cell in fixed] == [cell[3:] for cell in base]
    assert {cell[0] for cell in fixed} == {"pressure_corridor_switch"}
    fast = list(plan("p0-corridor-switch-fast", [42]))
    assert [cell[3:] for cell in fast] == [cell[3:] for cell in base]
    assert {cell[0] for cell in fast} == {"pressure_corridor_switch_fast"}
    fast_160 = list(plan("p0-corridor-switch-fast-160", [42]))
    assert [cell[3:] for cell in fast_160] == [cell[3:] for cell in base]
    assert {cell[0] for cell in fast_160} == {
        "pressure_corridor_switch_fast_160"}
    fast_165 = list(plan("p0-corridor-switch-fast-165", [42]))
    assert [cell[3:] for cell in fast_165] == [cell[3:] for cell in base]
    assert {cell[0] for cell in fast_165} == {
        "pressure_corridor_switch_fast_165"}
    fast_mid_buffer4 = list(plan(
        "p0-corridor-switch-fast-mid-buffer4", [42]))
    assert [cell[3:] for cell in fast_mid_buffer4] == [
        cell[3:] for cell in base]
    assert {cell[0] for cell in fast_mid_buffer4} == {
        "pressure_corridor_switch_fast_mid_buffer4"}
    fast_mid = list(plan("p0-corridor-switch-fast-mid", [42]))
    fast_severe = list(plan("p0-corridor-switch-fast-severe", [42]))
    assert [cell[3:] for cell in fast_mid] == [cell[3:] for cell in base]
    assert [cell[3:] for cell in fast_severe] == [cell[3:] for cell in base]
    assert {cell[0] for cell in fast_mid} == {
        "pressure_corridor_switch_fast_mid"}
    assert {cell[0] for cell in fast_severe} == {
        "pressure_corridor_switch_fast_severe"}
    target20 = list(plan("p0-corridor-switch-target20", [42]))
    assert [cell[3:] for cell in target20] == [cell[3:] for cell in base]
    assert {cell[0] for cell in target20} == {
        "pressure_corridor_switch_target20"}
    buffer1m6 = list(plan("p0-corridor-switch-buffer1m6", [42]))
    assert [cell[3:] for cell in buffer1m6] == [cell[3:] for cell in base]
    assert {cell[0] for cell in buffer1m6} == {
        "pressure_corridor_switch_buffer1m6"}
    severe = list(plan("p0-corridor-switch-severe", [42]))
    buffered = list(plan("p0-corridor-switch-buffer16", [42]))
    mid = list(plan("p0-corridor-switch-mid", [42]))
    assert [cell[3:] for cell in severe] == [cell[3:] for cell in base]
    assert [cell[3:] for cell in buffered] == [cell[3:] for cell in base]
    assert {cell[0] for cell in severe} == {"pressure_corridor_switch_severe"}
    assert {cell[0] for cell in buffered} == \
        {"pressure_corridor_switch_buffer16"}
    assert [cell[3:] for cell in mid] == [cell[3:] for cell in base]
    assert {cell[0] for cell in mid} == {"pressure_corridor_switch_mid"}


def test_unsmoothed_softmax_matches_scoring_and_cadence_across_age(tmp_path):
    from CODE.scripts import stale_state_scenarios
    from CODE.scripts.stale_state_screen import resolved_input

    meta = stale_state_scenarios.build(tmp_path, scene="intersection",
                                       seed=42, load="medium")
    configs = [resolved_input(meta["config"], "softmax", age, 6, 42)
               for age in (0, 50)]
    assert configs[0]["control_plane"] == configs[1]["control_plane"]
    first, second = (cfg["routing"]["local_forward_adapter"] for cfg in configs)
    differing = {key for key in first if first[key] != second[key]}
    assert differing == {"age_source", "score_mode", "observation_age_ms"}
    assert first["selection"] == second["selection"] == "bounded_softmax"
    assert first["smoothing_alpha"] == second["smoothing_alpha"] == 1.0


def test_strong_baseline_and_horizon_plans_share_trace_and_guardrail():
    strong = list(plan("p0-strong-baselines", [42]))
    assert {(cell[0], cell[1], cell[4], cell[5]) for cell in strong} == {
        ("pressure_corridor_switch_fast_mid", "overload", 50, 2)}
    assert {cell[3] for cell in strong} == {
        "same_signal_sp", "r2c_ewma_hysteresis", "brace", "llb"}
    horizon = list(plan("p0-horizon-k", [42]))
    assert {cell[3] for cell in horizon} == {
        "horizon_k0", "horizon_k1", "horizon_k2"}
    assert {(cell[0], cell[1], cell[4], cell[5]) for cell in horizon} == {
        ("pressure_corridor_switch_fast_mid", "overload", 50, 2)}


def test_strong_baselines_use_same_signal_and_distinct_state_contracts(tmp_path):
    from CODE.scripts import stale_state_scenarios
    from CODE.scripts.stale_state_screen import resolved_input

    meta = stale_state_scenarios.build(
        tmp_path, scene="pressure_corridor_switch_fast_mid", seed=42,
        load="overload")
    configs = {
        policy: resolved_input(meta["config"], policy, 50, 2, 42)
        for policy in ("same_signal_sp", "r2c_ewma_hysteresis", "brace", "llb",
                       "horizon_k0", "horizon_k1", "horizon_k2")
    }
    assert {cfg["control_plane"]["vis_k"] for cfg in configs.values()} == {1}
    assert {cfg["control_plane"]["advertise_interval_s"]
            for cfg in configs.values()} == {0.05}
    assert configs["same_signal_sp"]["routing"].get("local_forward_adapter") is None
    assert configs["r2c_ewma_hysteresis"]["routing"]["local_forward_adapter"][
        "selection"] == "random_two_choice"
    assert configs["brace"]["routing"]["local_forward_adapter"]["selection"] == "brace"
    assert configs["llb"]["routing"]["local_forward_adapter"]["selection"] == "stateless_llb"
    assert [configs[f"horizon_k{k}"]["routing"]["local_forward_adapter"][
        "state_horizon_hops"] for k in range(3)] == [0, 1, 2]
