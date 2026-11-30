from __future__ import annotations

import csv
from pathlib import Path

import pytest

from CODE.leo_sim import config as leo_config
from CODE.leo_sim import trace
from CODE.scripts import stale_state_scenarios as scenarios


def _source_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(("scene", "load"), [
    (scene, "overload" if (scene.startswith("pressure_alternating")
                           or scene.startswith("pressure_corridor_switch"))
     else "medium")
    for scene in scenarios.SUPPORTED_SCENES
])
def test_build_produces_resolved_no_deadline_trace(tmp_path, scene, load):
    result = scenarios.build(tmp_path / scene, seed=42, scene=scene, load=load)

    trace_path = Path(result["trace_path"])
    assert trace_path.is_file()
    assert result["trace_sha256"] == __import__("hashlib").sha256(
        trace_path.read_bytes()).hexdigest()
    rows = _source_rows(trace_path)
    assert len(rows) == result["packet_count"]
    assert rows
    assert "deadline_at_s" not in rows[0]
    assert "research_deadline_at_s" not in rows[0]
    assert sum(int(row["bits"]) for row in rows) == result["total_offered_bits"]

    resolved = leo_config.resolve_config(result["config"])
    demand = resolved["config"]["demand"]
    assert demand.get("retry") is None
    assert demand["deadline_s"] is None
    assert demand["research_deadline_s"] is None
    assert demand["csv_path"] == str(trace_path)
    assert resolved["config"]["routing"]["learning_enabled"] is False
    assert "local_forward_adapter" not in resolved["config"]["routing"]
    assert result["phase_windows_s"]["drain"] == [
        scenarios.EMISSION_END_S, scenarios.DURATION_S]
    assert resolved["config"]["access"]["acquisition_delay_s"] == (
        0.0 if load == "overload" else 0.1)


@pytest.mark.parametrize("load", scenarios.BASE_LOAD_LEVELS)
def test_matched_scenes_have_identical_offered_schedule(tmp_path, load):
    results = {
        scene: scenarios.build(tmp_path / f"{scene}-{load}", seed=17,
                               scene=scene, load=load)
        for scene in scenarios.MATCHED_SCENES
    }
    baseline = results["separated"]
    baseline_times = [row["emit_time_s"] for row in _source_rows(
        Path(baseline["trace_path"]))]
    for scene, result in results.items():
        rows = _source_rows(Path(result["trace_path"]))
        assert result["total_offered_bits"] == baseline["total_offered_bits"]
        assert result["packet_count"] == baseline["packet_count"]
        assert result["packet_bits"] == baseline["packet_bits"]
        assert result["mean_offered_mbps"] == pytest.approx(
            baseline["mean_offered_mbps"], rel=0, abs=1e-12)
        assert result["trace_identity"]["schedule_sha256"] == \
            baseline["trace_identity"]["schedule_sha256"]
        assert [row["emit_time_s"] for row in rows] == baseline_times
        assert [row["bits"] for row in rows] == [
            row["bits"] for row in _source_rows(Path(baseline["trace_path"]))
        ]
        if scene != "separated":
            assert result["trace_sha256"] != baseline["trace_sha256"]



def test_light_replaces_nonpersistent_nairobi_source_with_lagos(tmp_path):
    result = scenarios.build(
        tmp_path / "light", seed=42, scene="light", load="light")
    sources = {(row[0], row[1]) for row in scenarios._BACKGROUND_LIGHT}
    assert ("Nairobi", "Frankfurt") not in sources
    assert ("Lagos", "Frankfurt") in sources
    assert result["input_repairs"]["excluded_source_grid"] == "G1:88:216"
    assert result["input_repairs"]["replacement_od"] == ["Lagos", "Frankfurt"]
    assert result["input_repairs"]["coverage_audit"]["lagos_max_gap_s"] == 0.0

    nairobi_lat = next(
        site.lat for site in scenarios.tracegen.SCENE_B_SITES
        if site.name == "Nairobi")
    nairobi_lon = next(
        site.lon for site in scenarios.tracegen.SCENE_B_SITES
        if site.name == "Nairobi")
    rows = _source_rows(Path(result["trace_path"]))
    assert not any(
        float(row["src_lat"]) == nairobi_lat
        and float(row["src_lon"]) == nairobi_lon
        for row in rows)


def test_detour_budget_audit_matches_kernel_geometry(tmp_path):
    result = scenarios.build(
        tmp_path / "budget", seed=42, scene="intersection", load="medium")
    audit = result["detour_budget_audit"]
    strict = audit["strict_full_backup_path"]
    assert strict["Beijing"]["extra_hops"] == 5
    assert strict["Tokyo"]["extra_hops"] == 5
    assert strict["Seoul"]["extra_hops"] == 5
    assert strict["Singapore"]["extra_hops"] == 3
    assert audit["recommended_universal_extra_hops"] == 6
    assert audit["backup_reference_utilization"][
        "all_four_main_ods_detour"]["medium"] == 0.75
    assert audit["dynamic_fault_geometry"]["raw_link_22_32_active_at_22_s"]


@pytest.mark.parametrize("load", scenarios.LOAD_LEVELS)
def test_pressure_pair_has_identical_offered_schedule(tmp_path, load):
    pressure = scenarios.build(
        tmp_path / f"pressure-{load}", seed=17, scene="pressure", load=load)
    separated = scenarios.build(
        tmp_path / f"pressure-separated-{load}", seed=17,
        scene="pressure_separated", load=load)
    assert pressure["packet_count"] == separated["packet_count"]
    assert pressure["packet_bits"] == separated["packet_bits"]
    assert pressure["total_offered_bits"] == separated["total_offered_bits"]
    assert pressure["mean_offered_mbps"] == pytest.approx(
        separated["mean_offered_mbps"], rel=0, abs=1e-12)
    assert pressure["trace_identity"]["schedule_sha256"] ==         separated["trace_identity"]["schedule_sha256"]
    assert pressure["trace_sha256"] != separated["trace_sha256"]


def test_pressure_medium_loads_main_and_natural_backup_paths(tmp_path):
    result = scenarios.build(
        tmp_path / "pressure-medium", seed=42,
        scene="pressure", load="medium")
    assert result["target_rho"] == 0.75
    assert result["calibration"]["selected_target_mbps"] == pytest.approx(
        180.080321, abs=1e-6)
    assert result["packet_count"] == 41217
    metadata = result["corridor_metadata"]
    assert metadata["primary"]["edge_id"] == "isl:32->22"
    assert metadata["primary"]["b_e"] == pytest.approx(0.249)
    backup = metadata["backup_shared_edges"]
    assert [row["edge_id"] for row in backup] == [
        "isl:31->30", "isl:30->29", "isl:29->28", "isl:28->27",
        "isl:27->26", "isl:26->25", "isl:25->24",
    ]
    assert all(row["b_e"] == pytest.approx(0.249) for row in backup)


def test_pressure_overload_pair_is_sustained_and_admission_neutral(tmp_path):
    pressure = scenarios.build(
        tmp_path / "pressure-overload", seed=42,
        scene="pressure", load="overload")
    separated = scenarios.build(
        tmp_path / "pressure-separated-overload", seed=42,
        scene="pressure_separated", load="overload")

    assert pressure["packet_count"] == separated["packet_count"] == 62819
    assert pressure["total_offered_bits"] == separated["total_offered_bits"]
    assert pressure["trace_identity"]["schedule_sha256"] ==         separated["trace_identity"]["schedule_sha256"]
    assert pressure["trace_sha256"] != separated["trace_sha256"]
    assert pressure["mean_offered_mbps"] == pytest.approx(
        274.4604, abs=1e-4)

    audit = pressure["overload_audit"]
    assert audit["target_band_for_pressure_scene"] == [1.10, 1.18]
    assert audit["pressure_normalization_ratio"] == pytest.approx(1.14)
    projection = audit["scene_projection"]
    assert projection["kind"] == "SUSTAINED_CRITICAL_EDGE_OVERLOAD"
    assert projection["critical_edges_used_by_scene_reference_sp"] is True
    assert all(value == pytest.approx(1.1390106556, abs=1e-9)
               for value in projection[
                   "data_offered_over_service_by_edge"].values())
    assert all(value == pytest.approx(1.1416773222, abs=1e-9)
               for value in projection[
                   "offered_plus_control_over_service_by_edge"].values())
    assert all(value == pytest.approx(2_050_219_180.032, abs=0.1)
               for value in projection["business_offered_bits_by_edge"].values())
    assert audit["physical_busy_upper_bound"] == 1.0
    assert audit["service_bits_per_critical_edge"] == 1_800_000_000.0

    separated_projection = separated["overload_audit"]["scene_projection"]
    assert separated_projection["kind"] == "SPATIALLY_SEPARATED_CONTROL"
    assert separated_projection["critical_edges_used_by_scene_reference_sp"] is False
    assert separated_projection["critical_b_e"] == 0.0
    assert all(value == 0.0 for value in separated_projection[
        "business_offered_bits_by_edge"].values())
    assert all(value == pytest.approx(0.0026666667)
               for value in separated_projection[
                   "control_only_over_service_by_edge"].values())
    assert separated_projection[
        "scene_max_offered_plus_control_over_service"] == pytest.approx(
            0.5721719945)

    admission = pressure["admission_audit"]
    assert admission["continuous_coverage"] is True
    assert admission["coverage_gaps"] == []
    assert admission["max_distinct_endpoints_per_satellite"] == 3
    assert admission["observed_max_distinct_endpoints"] == 3
    assert admission["configured_slot_capacity"] == 8
    assert admission["slot_acceptance_bound"] == "observed_max=3 <= configured=8"
    assert admission["slot_bound_pass"] is True
    assert admission["slot_capacity_margin"] == 5
    assert admission["slots_per_satellite"] == 8
    assert admission["slot_conflict"] is False
    assert admission["acquisition_delay_s"] == 0.0
    assert admission["gateway_rate_raise_required"] is False
    assert admission["queue_raise_required"] is False
    assert admission["gsl_capacity_headroom"] > 9_000.0
    assert pressure["config"]["access"]["acquisition_delay_s"] == 0.0
    assert pressure["config"]["access"]["slots_per_satellite"] == 8
    assert pressure["config"]["demand"]["deadline_s"] is None
    assert pressure["config"]["demand"]["research_deadline_s"] is None
    assert pressure["config"]["demand"].get("retry") is None

    check_ids = {item["id"] for item in pressure["scientific_checks"]}
    assert check_ids == {
        "SC-I0", "SC-A0", "SC-O1", "SC-B1", "SC-L0", "SC-H0", "SC-NR"}


def test_pressure_alternating_switches_complete_corridor_every_250ms(tmp_path):
    result = scenarios.build(
        tmp_path / "pressure-alternating", seed=42,
        scene="pressure_alternating", load="overload")

    assert result["target_rho"] == pytest.approx(1.14)
    assert result["mean_offered_mbps"] == pytest.approx(
        274.7006976, abs=1e-6)
    assert result["burst"] is None
    assert result["layer_packet_counts"]["burst"] == 0
    assert result["alternating_audit"]["half_period_s"] == 0.25
    assert result["config"]["demand"]["deadline_s"] is None
    assert result["config"]["demand"]["research_deadline_s"] is None
    assert result["config"]["demand"].get("retry") is None

    rows, _ = scenarios._packet_rows(
        seed=42, scene="pressure_alternating",
        background_mbps=scenarios.ALTERNATING_TARGET_MBPS)
    main = {(source, destination)
            for source, destination, _ in scenarios._PRESSURE_ALTERNATING_MAIN}
    backup = {(source, destination)
              for source, destination, _ in
              scenarios._PRESSURE_ALTERNATING_BACKUP}
    safe = set(scenarios._PRESSURE_ALTERNATING_SAFE)
    for row in rows:
        phase = int((float(row["emit_time_s"]) - scenarios.EMISSION_START_S)
                    / scenarios.ALTERNATING_HALF_PERIOD_S)
        expected_group, expected_phase = (
            (main, "alternating_main_corridor") if phase % 2 == 0
            else (backup, "alternating_backup_corridor"))
        assert ((row["source"], row["destination"]) in expected_group
                or (row["source"], row["destination"]) in safe)
        assert row["od_phase"] == expected_phase

    audit = result["overload_audit"]
    projection = audit["scene_projection"]
    assert projection["kind"] == "ALTERNATING_CRITICAL_EDGE_OVERLOAD"
    assert projection["half_period_s"] == 0.25
    assert projection["active_window_fraction"] == 0.5
    assert projection["one_branch_active_at_every_emission_instant"] is True
    assert all(value == pytest.approx(68.4004737024, abs=1e-7)
               for value in projection["offered_mbps_by_active_edge"].values())
    assert all(value == pytest.approx(1.14000789504, abs=1e-8)
               for value in projection[
                   "data_offered_over_service_in_active_window_by_edge"].values())
    assert audit["service_bits_per_critical_edge"] == pytest.approx(
        900_000_000.0)


def test_pressure_alternating_stress_changes_only_active_overload(tmp_path):
    normal = scenarios.build(
        tmp_path / "normal", seed=42,
        scene="pressure_alternating", load="overload")
    stress = scenarios.build(
        tmp_path / "stress", seed=42,
        scene="pressure_alternating_stress", load="overload")
    assert stress["target_rho"] == pytest.approx(1.50)
    assert stress["alternating_audit"]["half_period_s"] == \
        normal["alternating_audit"]["half_period_s"] == 0.25
    assert stress["config"]["demand"]["deadline_s"] is None
    assert stress["config"]["demand"]["research_deadline_s"] is None
    assert stress["config"]["demand"].get("retry") is None
    normal_projection = normal["overload_audit"]["scene_projection"]
    stress_projection = stress["overload_audit"]["scene_projection"]
    assert all(value == pytest.approx(1.14000789504, abs=1e-8)
               for value in normal_projection[
                   "data_offered_over_service_in_active_window_by_edge"].values())
    assert all(value == pytest.approx(1.50, abs=1e-5)
               for value in stress_projection[
                   "data_offered_over_service_in_active_window_by_edge"].values())
    assert stress["overload_audit"]["target_band_for_pressure_scene"] == [
        1.40, 1.60]


def test_pressure_alternating_severe_and_buffer_isolate_single_changes(tmp_path):
    stress = scenarios.build(
        tmp_path / "stress", seed=42,
        scene="pressure_alternating_stress", load="overload")
    severe = scenarios.build(
        tmp_path / "severe", seed=42,
        scene="pressure_alternating_severe", load="overload")
    buffer8 = scenarios.build(
        tmp_path / "buffer8", seed=42,
        scene="pressure_alternating_buffer8", load="overload")
    assert severe["target_rho"] == pytest.approx(2.0)
    severe_ratio = next(iter(severe["overload_audit"]["scene_projection"][
        "data_offered_over_service_in_active_window_by_edge"].values()))
    assert severe_ratio == pytest.approx(2.0, abs=1e-5)
    assert severe["config"]["links"]["isl_queue_bits"] == \
        stress["config"]["links"]["isl_queue_bits"] == 2_400_000
    assert buffer8["target_rho"] == pytest.approx(1.5)
    assert buffer8["config"]["links"]["isl_queue_bits"] == 8_000_000
    assert buffer8["overload_audit"]["target_band_for_pressure_scene"] == [
        1.40, 1.60]


def test_corridor_switch_keeps_one_fixed_target_OD_set_in_both_phases(tmp_path):
    result = scenarios.build(
        tmp_path / "corridor-switch", seed=42,
        scene="pressure_corridor_switch", load="overload")
    assert result["target_rho"] == pytest.approx(1.50)
    assert result["alternating_audit"]["fixed_target_ODs_across_phases"] is True
    assert result["traffic_class_counts"]["declared_target"] > 0
    assert result["traffic_class_counts"]["background_same_corridor_od"] > 0
    assert result["traffic_class_counts"]["background_safe"] > 0
    assert Path(result["packet_classes_path"]).is_file()
    assert len(result["trace_identity"]["packet_classes_sha256"]) == 64
    assert result["overload_audit"]["target_band_for_pressure_scene"] == [
        1.40, 1.60]
    projection = result["overload_audit"]["scene_projection"]
    assert all(value == pytest.approx(1.50, abs=1e-5)
               for value in projection[
                   "data_offered_over_service_in_active_window_by_edge"].values())

    rows, _ = scenarios._packet_rows(
        seed=42, scene="pressure_corridor_switch",
        background_mbps=scenarios._target_mbps(
            "pressure_corridor_switch", "overload"))
    target = {(source, destination) for source, destination, _ in
              scenarios._PRESSURE_CORRIDOR_SWITCH_TARGET}
    by_phase = {row["od_phase"] for row in rows}
    assert by_phase == {
        "fixed_od_main_corridor_pressure",
        "fixed_od_backup_corridor_pressure",
    }
    for phase in by_phase:
        seen = {(row["source"], row["destination"]) for row in rows
                if row["od_phase"] == phase}
        assert target <= seen


def test_corridor_switch_fast_changes_only_half_period(tmp_path):
    slow = scenarios.build(
        tmp_path / "slow", seed=42,
        scene="pressure_corridor_switch", load="overload")
    fast = scenarios.build(
        tmp_path / "fast", seed=42,
        scene="pressure_corridor_switch_fast", load="overload")
    assert slow["alternating_audit"]["half_period_s"] == 0.25
    assert fast["alternating_audit"]["half_period_s"] == 0.10
    assert slow["mean_offered_mbps"] == pytest.approx(
        fast["mean_offered_mbps"], rel=0, abs=1e-12)
    assert slow["packet_count"] == fast["packet_count"]
    assert slow["target_rho"] == fast["target_rho"] == pytest.approx(1.5)
    assert fast["alternating_audit"]["fixed_target_ODs_across_phases"] is True


def test_corridor_switch_severe_and_buffer16_are_single_changes(tmp_path):
    base = scenarios.build(
        tmp_path / "base", seed=42,
        scene="pressure_corridor_switch", load="overload")
    severe = scenarios.build(
        tmp_path / "severe", seed=42,
        scene="pressure_corridor_switch_severe", load="overload")
    mid = scenarios.build(
        tmp_path / "mid", seed=42,
        scene="pressure_corridor_switch_mid", load="overload")
    buffered = scenarios.build(
        tmp_path / "buffered", seed=42,
        scene="pressure_corridor_switch_buffer16", load="overload")
    assert severe["target_rho"] == pytest.approx(2.0)
    assert mid["target_rho"] == pytest.approx(1.75)
    assert severe["config"]["links"]["isl_queue_bits"] == \
        base["config"]["links"]["isl_queue_bits"]
    assert all(value == pytest.approx(2.0, abs=1e-5)
               for value in severe["overload_audit"]["scene_projection"][
                   "data_offered_over_service_in_active_window_by_edge"].values())
    assert buffered["target_rho"] == pytest.approx(1.5)
    assert buffered["config"]["links"]["isl_queue_bits"] == 16_000_000
    assert buffered["alternating_audit"]["half_period_s"] == 0.25
    assert all(value == pytest.approx(1.75, abs=1e-5)
               for value in mid["overload_audit"]["scene_projection"][
                   "data_offered_over_service_in_active_window_by_edge"].values())


def test_fast_mid_and_fast_severe_preserve_the_fast_switch(tmp_path):
    fast = scenarios.build(
        tmp_path / "fast", seed=42,
        scene="pressure_corridor_switch_fast", load="overload")
    fast_mid = scenarios.build(
        tmp_path / "fast-mid", seed=42,
        scene="pressure_corridor_switch_fast_mid", load="overload")
    fast_severe = scenarios.build(
        tmp_path / "fast-severe", seed=42,
        scene="pressure_corridor_switch_fast_severe", load="overload")
    assert fast["alternating_audit"]["half_period_s"] == 0.10
    assert fast_mid["alternating_audit"]["half_period_s"] == 0.10
    assert fast_severe["alternating_audit"]["half_period_s"] == 0.10
    assert fast["target_rho"] == pytest.approx(1.50)
    assert fast_mid["target_rho"] == pytest.approx(1.75)
    assert fast_severe["target_rho"] == pytest.approx(2.00)
    assert fast_mid["alternating_audit"]["fixed_target_ODs_across_phases"]
    assert fast_severe["alternating_audit"]["fixed_target_ODs_across_phases"]


def test_fast_160_interpolates_between_fast_and_fast_mid(tmp_path):
    fast = scenarios.build(
        tmp_path / "fast", seed=42,
        scene="pressure_corridor_switch_fast", load="overload")
    fast_160 = scenarios.build(
        tmp_path / "fast-160", seed=42,
        scene="pressure_corridor_switch_fast_160", load="overload")
    fast_mid = scenarios.build(
        tmp_path / "fast-mid", seed=42,
        scene="pressure_corridor_switch_fast_mid", load="overload")
    assert fast["target_rho"] == pytest.approx(1.50)
    assert fast_160["target_rho"] == pytest.approx(1.60)
    assert fast_mid["target_rho"] == pytest.approx(1.75)
    assert fast_160["alternating_audit"]["half_period_s"] == pytest.approx(0.10)
    assert fast_160["overload_audit"]["target_band_for_pressure_scene"] == [
        1.55, 1.65]


def test_fast_165_interpolates_between_fast_160_and_fast_mid(tmp_path):
    fast_160 = scenarios.build(
        tmp_path / "fast-160", seed=42,
        scene="pressure_corridor_switch_fast_160", load="overload")
    fast_165 = scenarios.build(
        tmp_path / "fast-165", seed=42,
        scene="pressure_corridor_switch_fast_165", load="overload")
    fast_mid = scenarios.build(
        tmp_path / "fast-mid", seed=42,
        scene="pressure_corridor_switch_fast_mid", load="overload")
    assert fast_160["target_rho"] == pytest.approx(1.60)
    assert fast_165["target_rho"] == pytest.approx(1.65)
    assert fast_mid["target_rho"] == pytest.approx(1.75)
    assert fast_165["alternating_audit"]["half_period_s"] == pytest.approx(0.10)


def test_fast_mid_buffer4_changes_only_isl_buffer(tmp_path):
    base = scenarios.build(
        tmp_path / "fast-mid", seed=42,
        scene="pressure_corridor_switch_fast_mid", load="overload")
    buffered = scenarios.build(
        tmp_path / "fast-mid-buffer4", seed=42,
        scene="pressure_corridor_switch_fast_mid_buffer4", load="overload")
    assert base["config"]["links"]["isl_queue_bits"] == \
        scenarios.STALE_ISL_BUFFER_BITS["main"]
    assert (base["config"]["links"]["isl_queue_bits"] /
            (base["config"]["links"]["isl_rate_mbps"] * 1_000_000)
            == pytest.approx(0.020))
    assert buffered["config"]["links"]["isl_queue_bits"] == 4_000_000
    assert buffered["target_rho"] == base["target_rho"] == pytest.approx(1.75)
    assert buffered["alternating_audit"]["half_period_s"] == pytest.approx(0.10)


def test_target20_changes_only_target_share(tmp_path):
    base = scenarios.build(
        tmp_path / "base", seed=42,
        scene="pressure_corridor_switch", load="overload")
    target20 = scenarios.build(
        tmp_path / "target20", seed=42,
        scene="pressure_corridor_switch_target20", load="overload")
    assert base["target_rho"] == target20["target_rho"] == pytest.approx(1.5)
    assert base["alternating_audit"]["half_period_s"] == \
        target20["alternating_audit"]["half_period_s"] == pytest.approx(0.25)
    assert sum(weight for _, _, weight in
               scenarios._PRESSURE_CORRIDOR_SWITCH_TARGET) == pytest.approx(0.10)
    assert sum(weight for _, _, weight in
               scenarios._PRESSURE_CORRIDOR_SWITCH_TARGET20) == pytest.approx(0.20)
    rows, _ = scenarios._packet_rows(
        seed=42, scene="pressure_corridor_switch_target20",
        background_mbps=scenarios._target_mbps(
            "pressure_corridor_switch_target20", "overload"))
    target = {(source, destination) for source, destination, _ in
              scenarios._PRESSURE_CORRIDOR_SWITCH_TARGET20}
    for phase in {row["od_phase"] for row in rows}:
        seen = {(row["source"], row["destination"]) for row in rows
                if row["od_phase"] == phase}
        assert target <= seen


def test_buffer1m6_changes_only_isl_buffer(tmp_path):
    base = scenarios.build(
        tmp_path / "base", seed=42,
        scene="pressure_corridor_switch", load="overload")
    small = scenarios.build(
        tmp_path / "small", seed=42,
        scene="pressure_corridor_switch_buffer1m6", load="overload")
    assert base["config"]["links"]["isl_queue_bits"] == 2_400_000
    assert small["config"]["links"]["isl_queue_bits"] == 1_600_000
    assert small["target_rho"] == pytest.approx(1.50)
    assert small["alternating_audit"]["half_period_s"] == pytest.approx(0.25)


def test_overload_is_rejected_outside_pressure_pair(tmp_path):
    with pytest.raises(ValueError, match="only valid for pressure"):
        scenarios.build(
            tmp_path / "invalid-overload", seed=1,
            scene="intersection", load="overload")
    assert not (tmp_path / "invalid-overload").exists()

def test_dynamic_migration_and_local_outage_are_explicit(tmp_path):
    result = scenarios.build(
        tmp_path / "dynamic", seed=42, scene="dynamic", load="edge")
    config = result["config"]
    assert result["migration"]["boundary_s"] == 15.0
    assert result["migration"]["pre"] == "two_separated_corridors"
    assert result["migration"]["post"] == "single_convergence_gateway"
    outages = config["links"]["scheduled_isl_outages"]
    assert outages == [{
        "a": 22, "b": 32, "start_s": 22.0, "end_s": 22.5,
    }]
    assert result["corridor_metadata"]["local_fault"]["affects_post_primary"]


@pytest.mark.parametrize(("scene", "load"), [
    (scene, "overload" if (scene.startswith("pressure_alternating")
                           or scene.startswith("pressure_corridor_switch"))
     else "light")
    for scene in scenarios.SUPPORTED_SCENES
])
def test_corridor_metadata_names_directed_edges_and_geometry(
        tmp_path, scene, load):
    result = scenarios.build(tmp_path / scene, seed=1, scene=scene, load=load)
    metadata = result["corridor_metadata"]
    assert metadata["criteria"]["reference_instant_s"] == 0.0
    assert metadata["criteria"]["geometry_epoch_s"] == 1080.0
    if scene == "dynamic":
        assert metadata["pre_migration"]["primary_edge_id"].startswith("isl:")
        assert metadata["post_migration"]["primary_edge_id"].startswith("isl:")
        assert metadata["pre_migration"]["backup_edge_ids"]
        assert metadata["post_migration"]["backup_edge_ids"]
    elif scene == "pressure":
        assert metadata["primary"]["edge_id"] == "isl:32->22"
        assert len(metadata["backup_shared_edges"]) == 7
    elif scene == "pressure_separated":
        assert metadata["classification"] == "SPATIALLY_SEPARATED_MATCH"
        assert metadata["primary"]["edge_id"] == "none"
    elif (scene.startswith("pressure_alternating")
          or scene.startswith("pressure_corridor_switch")):
        expected = {
            "pressure_alternating": "ALTERNATING_PRIMARY_AND_BACKUP_PRESSURE",
            "pressure_alternating_stress":
                "ALTERNATING_PRIMARY_AND_BACKUP_STRESS",
            "pressure_alternating_severe":
                "ALTERNATING_PRIMARY_AND_BACKUP_SEVERE",
            "pressure_alternating_buffer8":
                "ALTERNATING_PRIMARY_AND_BACKUP_BUFFER8",
            "pressure_corridor_switch":
                "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH",
            "pressure_corridor_switch_fast":
                "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST",
                "pressure_corridor_switch_fast_160":
                    "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_160",
                "pressure_corridor_switch_fast_165":
                    "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_165",
                "pressure_corridor_switch_fast_mid_buffer4":
                    "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_MID_BUFFER4",
                "pressure_corridor_switch_fast_mid":
                    "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_MID",
                "pressure_corridor_switch_fast_severe":
                    "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_SEVERE",
                "pressure_corridor_switch_target20":
                    "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_TARGET20",
                "pressure_corridor_switch_buffer1m6":
                    "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_BUFFER1M6",
            "pressure_corridor_switch_severe":
                "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_SEVERE",
            "pressure_corridor_switch_buffer16":
                "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_BUFFER16",
            "pressure_corridor_switch_mid":
                "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_MID",
        }[scene]
        assert metadata["classification"] == expected
        assert metadata["primary"]["edge_id"] == "isl:32->22"
        assert len(metadata["backup_shared_edges"]) == 7
    else:
        assert metadata["primary"]["edge_id"].startswith("isl:")
        assert metadata["primary"]["directed_edge"]
        assert metadata["backup"]["edge_ids"]
        assert metadata["backup"]["available_when_primary_removed"] is True
        assert metadata["backup"]["max_isl_km"] < 6000.0


def test_same_seed_is_trace_deterministic(tmp_path):
    first = scenarios.build(tmp_path / "a", seed=99, scene="intersection", load="edge")
    second = scenarios.build(tmp_path / "b", seed=99, scene="intersection", load="edge")
    assert first["trace_sha256"] == second["trace_sha256"]
    assert first["trace_identity"]["schedule_sha256"] == \
        second["trace_identity"]["schedule_sha256"]


def test_trace_compiles_without_starting_simulation(tmp_path):
    result = scenarios.build(
        tmp_path / "source", seed=42, scene="intersection", load="light")
    resolved = leo_config.resolve_config(result["config"])
    manifest = trace.compile_trace(resolved, str(tmp_path / "compiled"))
    assert manifest["trace_sha256"]
    assert Path(tmp_path / "compiled" / "trace.csv").is_file()
    assert manifest["offered_packets"] == result["packet_count"]


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"seed": -1, "scene": "light", "load": "light"}, "seed"),
    ({"seed": 1, "scene": "unknown", "load": "light"}, "scene"),
    ({"seed": 1, "scene": "light", "load": "unknown"}, "load"),
])
def test_invalid_arguments_fail_before_writing(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        scenarios.build(tmp_path / "invalid", **kwargs)
    assert not (tmp_path / "invalid").exists()


def test_buffer_drain_interfaces_are_physical_and_explicit():
    expected = {"shallow": 5.0, "main": 20.0, "deep": 100.0}
    assert scenarios.STALE_BUFFER_DRAIN_MS == expected
    for name, drain_ms in expected.items():
        bits = scenarios.STALE_ISL_BUFFER_BITS[name]
        drain_s = bits / (scenarios.STALE_ISL_RATE_MBPS * 1_000_000)
        assert drain_s * 1000.0 == pytest.approx(drain_ms)
