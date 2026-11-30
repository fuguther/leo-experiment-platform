#!/usr/bin/env python3
"""Build deterministic, no-deadline workloads for stale-state routing tests.

The workload keeps the platform topology and packet service unchanged and varies
only the origin-destination (OD) family.  ``separated``, ``intersection`` and
``dynamic`` at the same seed and load tier deliberately share the exact emission
times, packet sizes, total offered bits and burst shape.  This makes the spatial
factor a byte-budget-matched comparison rather than a comparison confounded by
different volumes or arrival schedules.

Loads are pre-calibrated with
``CODE.experiment_platform.scene_load_calibration.calibrate`` on the same Walker
geometry used by the returned config.  For the three matched scenes the selected
load is the minimum calibrated rate across those scenes at each target rho, so
the intersection arm reaches the declared rho and the other arms do not exceed
it.  A 0.2 s, 4x pulse is included in the 30 s emission window; its average
multiplier is 1.02 and is removed from the configured background rate.

No retry is configured and both native and research deadlines are null.  The
trace has 5.8 s of drain after its final arrival.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable, Mapping

from CODE.leo_sim import config as leo_config
from CODE.leo_sim import model
from CODE.scripts import build_three_phase_trace as tracegen


SCHEMA = "leo-stale-state-scenario/v1"
BASE_SOURCE_SHA = "7d2560ad8aec4ea0a0f853d8731fff589ba417e4"
SUPPORTED_SCENES = ("light", "isolated", "separated", "intersection", "dynamic",
                    "pressure", "pressure_separated", "pressure_alternating",
                    "pressure_alternating_stress",
                    "pressure_alternating_severe",
                    "pressure_alternating_buffer8",
                    "pressure_corridor_switch",
                    "pressure_corridor_switch_fast",
                    "pressure_corridor_switch_fast_160",
                    "pressure_corridor_switch_fast_165",
                    "pressure_corridor_switch_fast_mid_buffer4",
                    "pressure_corridor_switch_fast_mid",
                    "pressure_corridor_switch_fast_severe",
                    "pressure_corridor_switch_target20",
                    "pressure_corridor_switch_buffer1m6",
                    "pressure_corridor_switch_severe",
                    "pressure_corridor_switch_buffer16",
                    "pressure_corridor_switch_mid",
                    "pressure_corridor_switch_irregular_165")
BASE_LOAD_LEVELS = ("light", "medium", "edge")
PRESSURE_LOAD_LEVELS = ("light", "medium", "edge", "overload")
LOAD_LEVELS = PRESSURE_LOAD_LEVELS
TARGET_RHO = {"light": 0.35, "medium": 0.75, "edge": 0.90,
              "overload": 1.14}

EMISSION_START_S = 0.2
EMISSION_END_S = 30.2
DURATION_S = 36.0
PACKET_BITS = 131_072
BURST_START_S = 14.8
BURST_END_S = 15.0
BURST_MULTIPLIER = 4.0
MIGRATION_AT_S = 15.0
OUTAGE_WINDOW_S = (22.0, 22.5)
OUTAGE_LINK = (22, 32)
CONTROL_INTERVAL_S = 0.05

# Pre-run static calibration.  The tuples are R(rho) in Mbps, in the order of
# TARGET_RHO.  They are predictions for the returned topology/config, not
# measured simulator outcomes.
CALIBRATED_TARGET_MBPS = {
    "light": (59.527021, 128.080213, 153.787660),
    "isolated": (26.050000, 56.050000, 67.300000),
    "separated": (41.680000, 89.680000, 107.680000),
    "intersection": (36.470000, 78.470000, 94.220000),
    "dynamic": (44.886154, 96.578462, 115.963077),
    "pressure": (83.694779, 180.080321, 216.224900, 274.457831),
    "pressure_separated": (167.389558, 360.160643, 432.449799, 548.514056),
}
MATCHED_SCENES = ("separated", "intersection", "dynamic")
PRESSURE_MATCHED_SCENES = ("pressure", "pressure_separated",
                           "pressure_alternating", "pressure_alternating_stress",
                           "pressure_alternating_severe",
                           "pressure_alternating_buffer8",
                           "pressure_corridor_switch",
                           "pressure_corridor_switch_fast",
                           "pressure_corridor_switch_fast_160",
                           "pressure_corridor_switch_fast_165",
                           "pressure_corridor_switch_fast_mid_buffer4",
                           "pressure_corridor_switch_fast_mid",
                           "pressure_corridor_switch_fast_severe",
                           "pressure_corridor_switch_target20",
                           "pressure_corridor_switch_buffer1m6",
                           "pressure_corridor_switch_severe",
                           "pressure_corridor_switch_buffer16",
                           "pressure_corridor_switch_mid",
                           "pressure_corridor_switch_irregular_165")

# For the matched group, select the most concentrated arm's feasible rate.
# This preserves identical injected bits while ensuring no arm exceeds its
# independently calculated target-rho ceiling.
COMMON_MATCHED_TARGET_MBPS = {
    level: min(CALIBRATED_TARGET_MBPS[scene][index]
               for scene in MATCHED_SCENES)
    for index, level in enumerate(BASE_LOAD_LEVELS)
}
COMMON_PRESSURE_TARGET_MBPS = {
    level: min(CALIBRATED_TARGET_MBPS[scene][index]
               for scene in ("pressure", "pressure_separated"))
    for index, level in enumerate(PRESSURE_LOAD_LEVELS)
}

# The alternating diagnostic keeps the same whole-network mean injection rate
# as the sustained pressure pair.  A time-varying route pool sends the critical
# share b_e through exactly one corridor during each 250 ms half-period and
# sends the complementary share through ODs that avoid both corridors.  Thus
# every active critical edge sees R*b_e / service = 1.14 without double-counting
# ODs that overlap only parts of the backup chain.
ALTERNATING_HALF_PERIOD_S = 0.25
ALTERNATING_HALF_PERIOD_BY_SCENE = {
    "pressure_corridor_switch_fast": 0.10,
    "pressure_corridor_switch_fast_160": 0.10,
    "pressure_corridor_switch_fast_165": 0.10,
    "pressure_corridor_switch_fast_mid_buffer4": 0.10,
    "pressure_corridor_switch_fast_mid": 0.10,
    "pressure_corridor_switch_fast_severe": 0.10,
}
ALTERNATING_ACTIVE_FRACTION = 0.5
ALTERNATING_CRITICAL_B_E = 0.249
ALTERNATING_TARGET_MBPS = COMMON_PRESSURE_TARGET_MBPS["overload"]
ALTERNATING_STRESS_RHO = 1.50
ALTERNATING_STRESS_TARGET_MBPS = 60.0 * ALTERNATING_STRESS_RHO / (
    ALTERNATING_CRITICAL_B_E)
ALTERNATING_SEVERE_RHO = 2.00
ALTERNATING_SEVERE_TARGET_MBPS = 60.0 * ALTERNATING_SEVERE_RHO / (
    ALTERNATING_CRITICAL_B_E)
ALTERNATING_BUFFER8_BITS = 8_000_000
CORRIDOR_SWITCH_BUFFER16_BITS = 16_000_000
CORRIDOR_SWITCH_BUFFER1M6_BITS = 1_600_000
CORRIDOR_SWITCH_FAST_BUFFER4_BITS = 4_000_000
CORRIDOR_SWITCH_MID_RHO = 1.75
CORRIDOR_SWITCH_SOFT_RHO = 1.60
CORRIDOR_SWITCH_165_RHO = 1.65
ALTERNATING_RHO_BY_SCENE = {
    "pressure_alternating": TARGET_RHO["overload"],
    "pressure_alternating_stress": ALTERNATING_STRESS_RHO,
    "pressure_alternating_severe": ALTERNATING_SEVERE_RHO,
    "pressure_alternating_buffer8": ALTERNATING_STRESS_RHO,
    "pressure_corridor_switch": ALTERNATING_STRESS_RHO,
    "pressure_corridor_switch_fast": ALTERNATING_STRESS_RHO,
    "pressure_corridor_switch_fast_160": CORRIDOR_SWITCH_SOFT_RHO,
    "pressure_corridor_switch_fast_165": CORRIDOR_SWITCH_165_RHO,
    "pressure_corridor_switch_fast_mid_buffer4": CORRIDOR_SWITCH_MID_RHO,
    "pressure_corridor_switch_fast_mid": CORRIDOR_SWITCH_MID_RHO,
    "pressure_corridor_switch_fast_severe": ALTERNATING_SEVERE_RHO,
    "pressure_corridor_switch_target20": ALTERNATING_STRESS_RHO,
    "pressure_corridor_switch_buffer1m6": ALTERNATING_STRESS_RHO,
    "pressure_corridor_switch_severe": ALTERNATING_SEVERE_RHO,
    "pressure_corridor_switch_buffer16": ALTERNATING_STRESS_RHO,
    "pressure_corridor_switch_mid": CORRIDOR_SWITCH_MID_RHO,
    "pressure_corridor_switch_irregular_165": CORRIDOR_SWITCH_165_RHO,
}
ALTERNATING_SCENES = (
    "pressure_alternating", "pressure_alternating_stress",
    "pressure_alternating_severe", "pressure_alternating_buffer8",
    "pressure_corridor_switch", "pressure_corridor_switch_fast",
    "pressure_corridor_switch_fast_160",
    "pressure_corridor_switch_fast_165",
    "pressure_corridor_switch_fast_mid_buffer4",
    "pressure_corridor_switch_fast_mid",
    "pressure_corridor_switch_fast_severe",
    "pressure_corridor_switch_target20",
    "pressure_corridor_switch_buffer1m6",
    "pressure_corridor_switch_severe",
    "pressure_corridor_switch_buffer16", "pressure_corridor_switch_mid",
    "pressure_corridor_switch_irregular_165")

_BACKGROUND_WINDOW_S = EMISSION_END_S - EMISSION_START_S
_BURST_EXCESS = ((BURST_END_S - BURST_START_S) / _BACKGROUND_WINDOW_S
                 * (BURST_MULTIPLIER - 1.0))
_TOTAL_RATE_MULTIPLIER = 1.0 + _BURST_EXCESS


# Route weights are relative.  Coordinates always come from tracegen.SCENE_B_SITES.
# Nairobi has a certified GSL gap beginning before the end of this workload's
# emission window.  The VM calibration left 570 source-side packets at
# G1:88:216 without satellite ingress.  Replace its role as an African source
# with Lagos, preserving the original route weight and the light calibration.
_BACKGROUND_LIGHT = tuple(
    (("Lagos", "Frankfurt", weight)
     if (source, destination) == ("Nairobi", "Frankfurt")
     else (source, destination, weight))
    for source, destination, weight in tracegen.SCENE_B_CORRIDORS
)
LIGHT_INPUT_REPAIR = {
    "status": "REPLACED_FOR_CONTINUOUS_SOURCE_COVERAGE",
    "excluded_od": ["Nairobi", "Frankfurt"],
    "excluded_source_grid": "G1:88:216",
    "vm_observation": "570 source-side packets never entered a satellite",
    "replacement_od": ["Lagos", "Frankfurt"],
    "preserved_route_weight": 0.7,
    "coverage_audit": {
        "window_s": [0.0, 36.0],
        "sample_step_s": 0.05,
        "nairobi_visible_fraction": 0.5090152565880721,
        "nairobi_first_gap_s": 18.35,
        "nairobi_max_gap_s": 17.65,
        "lagos_visible_fraction": 1.0,
        "lagos_max_gap_s": 0.0,
        "lagos_min_best_elevation_deg": 25.914417788995305,
        "min_elevation_deg": 10.0,
    },
    "light_calibration_effect": (
        "unchanged target rates and unchanged primary bottleneck isl:32->22"),
}
DETOUR_BUDGET_AUDIT = {
    "status": "DERIVED_STATIC_TOPOLOGY_AUDIT",
    "topology_windows": 36,
    "window_s": 1.0,
    "strict_full_backup_path": {
        "Beijing": {"baseline_hops": 3, "backup_hops": 8,
                    "extra_hops": 5, "coverage_at_plus_2": 0,
                    "coverage_at_plus_4": 0, "coverage_at_plus_6": 36},
        "Tokyo": {"baseline_hops": 3, "backup_hops": 8,
                  "extra_hops": 5, "coverage_at_plus_2": 0,
                  "coverage_at_plus_4": 0, "coverage_at_plus_6": 36},
        "Seoul": {"baseline_hops": 3, "backup_hops": 8,
                  "extra_hops": 5, "coverage_at_plus_2": 0,
                  "coverage_at_plus_4": 0, "coverage_at_plus_6": 36},
        "Singapore": {"baseline_hops": 4, "backup_suffix_hops": 7,
                      "extra_hops": 3, "coverage_at_plus_2": 0,
                      "coverage_at_plus_4": 36, "coverage_at_plus_6": 36},
    },
    "minimum_universal_extra_hops_for_main_ods": 5,
    "recommended_universal_extra_hops": 6,
    "recommended_filter": (
        "keep candidate iff 1+port.hops <= min(1+p.hops)+max_extra_hops"),
    "do_not_use": [
        "routing.max_hops (packet lifetime/loop horizon)",
        "min_remaining_hop_only (forces equal-hop routing)",
        "Pigou-only hop_guard (late-decisions shortest-only switch)",
    ],
    "backup_reference_utilization": {
        "all_four_main_ods_detour": {"light": 0.35, "medium": 0.75,
                                      "edge": 0.90}
    },
    "dynamic_fault_geometry": {
        "raw_link_22_32_active_at_22_s": True,
        "raw_range_km_at_22_s": 4029.3390279461337,
        "scheduled_window_s": list(OUTAGE_WINDOW_S),
        "scheduled_at_22_s": "down",
    },
}
_ISOLATED = (
    ("Beijing", "NewYork", 0.2666666666666667),
    ("Tokyo", "NewYork", 0.2666666666666667),
    ("Seoul", "NewYork", 0.2666666666666667),
    ("SaoPaulo", "LosAngeles", 0.1),
    ("Sydney", "London", 0.1),
)
_SEPARATED_EAST = (
    ("Beijing", "LosAngeles", 0.1666666666666667),
    ("Tokyo", "LosAngeles", 0.1666666666666667),
    ("Seoul", "LosAngeles", 0.1666666666666667),
)
_SEPARATED_WEST = (
    ("London", "SaoPaulo", 0.1666666666666667),
    ("Frankfurt", "SaoPaulo", 0.1666666666666667),
    ("Moscow", "SaoPaulo", 0.1666666666666667),
)
_SEPARATED = _SEPARATED_EAST + _SEPARATED_WEST
_INTERSECTION = (
    ("Beijing", "NewYork", 0.1428571428571429),
    ("Tokyo", "NewYork", 0.1428571428571429),
    ("Seoul", "NewYork", 0.1428571428571429),
    ("Singapore", "NewYork", 0.1428571428571429),
    ("London", "NewYork", 0.1428571428571429),
    ("Frankfurt", "NewYork", 0.1428571428571429),
    ("Moscow", "NewYork", 0.1428571428571429),
)


# Independent, human-auditable corridor metadata.  Paths and edge IDs are the
# directed minimum-propagation reference paths at geometry time t=0 (the config
# epoch is 1080 s).  The primary edge coefficients come from the same static
# calibration that produced CALIBRATED_TARGET_MBPS.
CORRIDOR_GEOMETRY = {
    "light": {
        "classification": "DISTRIBUTED_LIGHT",
        "primary": {
            "edge_id": "isl:32->22", "directed_edge": [32, 22],
            "route_pair": [32, 13], "b_e": 0.3500931098696468,
            "control_bit_s": 160000.0, "capacity_bit_s": 60000000.0,
            "reference_path": [[32, 22], [22, 23], [23, 12], [12, 13]],
            "reference_hops": 4, "reference_propagation_s": 0.04370855795713649,
            "ground_od_count": 6,
        },
        "backup": {
            "path": [[32, 31], [31, 30], [30, 29], [29, 28], [28, 17],
                     [17, 16], [16, 15], [15, 14], [14, 13]],
            "edge_ids": ["isl:32->31", "isl:31->30", "isl:30->29",
                         "isl:29->28", "isl:28->17", "isl:17->16",
                         "isl:16->15", "isl:15->14", "isl:14->13"],
            "hops": 9, "propagation_s": 0.11154942126682807,
            "stretch": 2.552118543380471, "max_isl_km": 4029.3390279461314,
            "available_when_primary_removed": True,
        },
    },
    "isolated": {
        "classification": "ISOLATED_OD_AGGREGATION",
        "primary": {
            "edge_id": "isl:32->22", "directed_edge": [32, 22],
            "route_pair": [32, 24], "b_e": 0.8000000000000004,
            "control_bit_s": 160000.0, "capacity_bit_s": 60000000.0,
            "reference_path": [[32, 22], [22, 23], [23, 24]],
            "reference_hops": 3, "reference_propagation_s": 0.04032128481310357,
            "ground_od_count": 3,
        },
        "backup": {
            "path": [[32, 31], [31, 30], [30, 29], [29, 28], [28, 27],
                     [27, 26], [26, 25], [25, 24]],
            "edge_ids": ["isl:32->31", "isl:31->30", "isl:30->29",
                         "isl:29->28", "isl:28->27", "isl:27->26",
                         "isl:26->25", "isl:25->24"],
            "hops": 8, "propagation_s": 0.1075234261682761,
            "stretch": 2.6666666666666647, "max_isl_km": 4029.3390279461314,
            "available_when_primary_removed": True,
        },
    },
    "separated": {
        "classification": "TWO_SEPARATED_OD_CLUSTERS",
        "primary": {
            "edge_id": "isl:35->24", "directed_edge": [35, 24],
            "route_pair": [35, 26], "b_e": 0.5,
            "control_bit_s": 160000.0, "capacity_bit_s": 60000000.0,
            "reference_path": [[35, 24], [24, 25], [25, 26]],
            "reference_hops": 3, "reference_propagation_s": 0.04227505233679744,
            "ground_od_count": 3,
        },
        "backup": {
            "path": [[35, 34], [34, 23], [23, 24], [24, 25], [25, 26]],
            "edge_ids": ["isl:35->34", "isl:34->23", "isl:23->24",
                         "isl:24->25", "isl:25->26"],
            "hops": 5, "propagation_s": 0.05714898622817096,
            "stretch": 1.3518327995046713, "max_isl_km": 4029.339027946129,
            "available_when_primary_removed": True,
        },
    },
    "intersection": {
        "classification": "CONVERGED_OD_AGGREGATION",
        "primary": {
            "edge_id": "isl:32->22", "directed_edge": [32, 22],
            "route_pair": [32, 24], "b_e": 0.571428571428571,
            "control_bit_s": 160000.0, "capacity_bit_s": 60000000.0,
            "reference_path": [[32, 22], [22, 23], [23, 24]],
            "reference_hops": 3, "reference_propagation_s": 0.04032128481310357,
            "ground_od_count": 4,
        },
        "backup": {
            "path": [[32, 31], [31, 30], [30, 29], [29, 28], [28, 27],
                     [27, 26], [26, 25], [25, 24]],
            "edge_ids": ["isl:32->31", "isl:31->30", "isl:30->29",
                         "isl:29->28", "isl:28->27", "isl:27->26",
                         "isl:26->25", "isl:25->24"],
            "hops": 8, "propagation_s": 0.1075234261682761,
            "stretch": 2.6666666666666647, "max_isl_km": 4029.3390279461314,
            "available_when_primary_removed": True,
        },
    },
    "dynamic": {
        "classification": "PRE_SEPARATED_POST_CONVERGED",
        "pre_migration": {
            "window_s": [EMISSION_START_S, MIGRATION_AT_S],
            "primary_edge_id": "isl:35->24",
            "primary_directed_edge": [35, 24],
            "backup_edge_ids": ["isl:35->34", "isl:34->23", "isl:23->24",
                                "isl:24->25", "isl:25->26"],
        },
        "post_migration": {
            "window_s": [MIGRATION_AT_S, EMISSION_END_S],
            "primary_edge_id": "isl:32->22",
            "primary_directed_edge": [32, 22],
            "backup_edge_ids": ["isl:32->31", "isl:31->30", "isl:30->29",
                                "isl:29->28", "isl:28->27", "isl:27->26",
                                "isl:26->25", "isl:25->24"],
        },
        "local_fault": {
            "physical_link": [22, 32],
            "window_s": [OUTAGE_WINDOW_S[0], OUTAGE_WINDOW_S[1]],
            "affects_post_primary": True,
        },
    },
}

_CORRIDOR_CRITERIA = {
    "reference_instant_s": 0.0,
    "geometry_epoch_s": 1080.0,
    "aggregation_definition": (
        "primary edge lies on the minimum-propagation reference path of at "
        "least two declared ground ODs"),
    "primary_load_definition": (
        "rho_primary=(target_mean_offered_bps*b_e+control_bit_s)"
        "/capacity_bit_s"),
    "backup_definition": (
        "remove the primary directed edge, then choose the finite "
        "minimum-propagation path between the same satellite ingress/egress"),
    "geometric_feasibility": (
        "reference and backup paths are physically available at the reference "
        "instant and every ISL range is below max_isl_km=6000"),
    "congestion_classification_is_not_geometric": (
        "geometry establishes reachability and aggregation only; claim load "
        "saturation only from the rho equation or an executed receipt"),
}


_PRESSURE_HIGH = 0.1245
_PRESSURE_MAIN = 0.06225
_PRESSURE_BACKGROUND = 0.0506
_PRESSURE = (
    ("Beijing", "NewYork", _PRESSURE_MAIN),
    ("Tokyo", "NewYork", _PRESSURE_MAIN),
    ("Seoul", "NewYork", _PRESSURE_MAIN),
    ("Singapore", "NewYork", _PRESSURE_MAIN),
    ("Singapore", "SaoPaulo", _PRESSURE_HIGH),
    ("Jakarta", "SaoPaulo", _PRESSURE_HIGH),
    ("SaoPaulo", "NewYork", _PRESSURE_HIGH),
    ("SaoPaulo", "Toronto", _PRESSURE_HIGH),
    ("Chicago", "Beijing", _PRESSURE_BACKGROUND),
    ("Frankfurt", "LosAngeles", _PRESSURE_BACKGROUND),
    ("Lagos", "Moscow", _PRESSURE_BACKGROUND),
    ("Sydney", "Singapore", _PRESSURE_BACKGROUND),
    ("Tunis", "Moscow", _PRESSURE_BACKGROUND),
)
_PRESSURE_SEPARATED = (
    ("Toronto", "Manila", _PRESSURE_HIGH),
    ("Sydney", "LosAngeles", _PRESSURE_HIGH),
    ("LosAngeles", "London", _PRESSURE_HIGH),
    ("Dubai", "LosAngeles", _PRESSURE_HIGH),
    ("Toronto", "Lagos", _PRESSURE_MAIN),
    ("Mumbai", "Beijing", _PRESSURE_MAIN),
    ("Lagos", "Jakarta", _PRESSURE_MAIN),
    ("BuenosAires", "NewYork", _PRESSURE_MAIN),
    ("Tunis", "Chicago", _PRESSURE_BACKGROUND),
    ("SaoPaulo", "Jakarta", _PRESSURE_BACKGROUND),
    ("Manila", "Moscow", _PRESSURE_BACKGROUND),
    ("London", "SaoPaulo", _PRESSURE_BACKGROUND),
    ("Frankfurt", "Mumbai", _PRESSURE_BACKGROUND),
)
_PRESSURE_BACKUP = (
    (31, 30), (30, 29), (29, 28), (28, 27),
    (27, 26), (26, 25), (25, 24),
)
_PRESSURE_ALTERNATING_MAIN = (
    ("Beijing", "NewYork", _PRESSURE_MAIN),
    ("Tokyo", "NewYork", _PRESSURE_MAIN),
    ("Seoul", "NewYork", _PRESSURE_MAIN),
    ("Singapore", "NewYork", _PRESSURE_MAIN),
)
_PRESSURE_ALTERNATING_BACKUP = (
    ("Singapore", "SaoPaulo", _PRESSURE_HIGH),
    ("Jakarta", "SaoPaulo", _PRESSURE_HIGH),
    ("SaoPaulo", "NewYork", _PRESSURE_HIGH),
    ("SaoPaulo", "Toronto", _PRESSURE_HIGH),
)
_PRESSURE_ALTERNATING_SAFE = (
    ("Chicago", "Beijing"),
    ("Frankfurt", "LosAngeles"),
    ("Lagos", "Moscow"),
    ("Sydney", "Singapore"),
    ("Tunis", "Moscow"),
)


def _alternating_routes(active, *, safe_weight):
    return (
        *active,
        *((source, destination, safe_weight)
          for source, destination in _PRESSURE_ALTERNATING_SAFE),
    )


_PRESSURE_ALTERNATING_MAIN_PHASE = _alternating_routes(
    _PRESSURE_ALTERNATING_MAIN,
    safe_weight=(1.0 - 4 * _PRESSURE_MAIN) / len(
        _PRESSURE_ALTERNATING_SAFE),
)
_PRESSURE_ALTERNATING_BACKUP_PHASE = _alternating_routes(
    _PRESSURE_ALTERNATING_BACKUP,
    safe_weight=(1.0 - 4 * _PRESSURE_HIGH) / len(
        _PRESSURE_ALTERNATING_SAFE),
)

# Fixed-OD corridor switch.  The same seven target ODs remain present in both
# half-periods.  Background pressure moves between two paths that share the
# same notional ingress-egress pair.  This isolates corridor selection from the
# earlier design's change in active OD family.
_CORRIDOR_SWITCH_TARGET_WEIGHT = 0.10
CORRIDOR_SWITCH_TARGET_MBPS = 360.0
CORRIDOR_SWITCH_CRITICAL_B_E = 0.25
_CORRIDOR_SWITCH_MAIN_BACKGROUND_WEIGHT = (
    CORRIDOR_SWITCH_CRITICAL_B_E
    - _CORRIDOR_SWITCH_TARGET_WEIGHT * _PRESSURE_MAIN * 4)
_CORRIDOR_SWITCH_BACKUP_BACKGROUND_WEIGHT = (
    2.0 * CORRIDOR_SWITCH_CRITICAL_B_E)
_PRESSURE_CORRIDOR_SWITCH_TARGET = tuple(
    (source, destination,
     _CORRIDOR_SWITCH_TARGET_WEIGHT / len(_PRESSURE_ALTERNATING_MAIN))
    for source, destination, _ in _PRESSURE_ALTERNATING_MAIN)
_PRESSURE_CORRIDOR_SWITCH_MAIN_BACKGROUND = tuple(
    (source, destination, _CORRIDOR_SWITCH_MAIN_BACKGROUND_WEIGHT / 4)
    for source, destination, _ in _PRESSURE_ALTERNATING_MAIN)
_PRESSURE_CORRIDOR_SWITCH_BACKUP_BACKGROUND = tuple(
    (source, destination,
     _CORRIDOR_SWITCH_BACKUP_BACKGROUND_WEIGHT / 4)
    for source, destination, _ in _PRESSURE_ALTERNATING_BACKUP)


def _corridor_switch_safe(weight):
    return tuple(
        (source, destination, weight / len(_PRESSURE_ALTERNATING_SAFE))
        for source, destination in _PRESSURE_ALTERNATING_SAFE)


_PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE = (
    *_PRESSURE_CORRIDOR_SWITCH_TARGET,
    *_PRESSURE_CORRIDOR_SWITCH_MAIN_BACKGROUND,
    *_corridor_switch_safe(
        1.0 - _CORRIDOR_SWITCH_TARGET_WEIGHT
        - _CORRIDOR_SWITCH_MAIN_BACKGROUND_WEIGHT),
)
_PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE = (
    *_PRESSURE_CORRIDOR_SWITCH_TARGET,
    *_PRESSURE_CORRIDOR_SWITCH_BACKUP_BACKGROUND,
    *_corridor_switch_safe(
        1.0 - _CORRIDOR_SWITCH_TARGET_WEIGHT
        - _CORRIDOR_SWITCH_BACKUP_BACKGROUND_WEIGHT),
)
_CORRIDOR_SWITCH_TARGET20_WEIGHT = 0.20
_PRESSURE_CORRIDOR_SWITCH_TARGET20 = tuple(
    (source, destination,
     _CORRIDOR_SWITCH_TARGET20_WEIGHT / len(_PRESSURE_ALTERNATING_MAIN))
    for source, destination, _ in _PRESSURE_ALTERNATING_MAIN
)
_CORRIDOR_SWITCH_TARGET20_MAIN_BACKGROUND_WEIGHT = (
    CORRIDOR_SWITCH_CRITICAL_B_E
    - _CORRIDOR_SWITCH_TARGET20_WEIGHT * _PRESSURE_MAIN * 4)
_PRESSURE_CORRIDOR_SWITCH_TARGET20_MAIN_BACKGROUND = tuple(
    (source, destination,
     _CORRIDOR_SWITCH_TARGET20_MAIN_BACKGROUND_WEIGHT / 4)
    for source, destination, _ in _PRESSURE_ALTERNATING_MAIN
)
_PRESSURE_CORRIDOR_SWITCH_TARGET20_MAIN_PHASE = (
    *_PRESSURE_CORRIDOR_SWITCH_TARGET20,
    *_PRESSURE_CORRIDOR_SWITCH_TARGET20_MAIN_BACKGROUND,
    *_corridor_switch_safe(
        1.0 - _CORRIDOR_SWITCH_TARGET20_WEIGHT
        - _CORRIDOR_SWITCH_TARGET20_MAIN_BACKGROUND_WEIGHT),
)
_PRESSURE_CORRIDOR_SWITCH_TARGET20_BACKUP_PHASE = (
    *_PRESSURE_CORRIDOR_SWITCH_TARGET20,
    *_PRESSURE_CORRIDOR_SWITCH_BACKUP_BACKGROUND,
    *_corridor_switch_safe(
        1.0 - _CORRIDOR_SWITCH_TARGET20_WEIGHT
        - _CORRIDOR_SWITCH_BACKUP_BACKGROUND_WEIGHT),
)
PRESSURE_GEOMETRY = {
    "pressure": {
        "classification": "MAIN_AND_BACKUP_PRESSURE",
        "construction": "natural_reference_sp_paths",
        "primary": {
            "edge_id": "isl:32->22", "directed_edge": [32, 22],
            "b_e": _PRESSURE_MAIN * 4,
            "role": "four main-corridor OD shares",
        },
        "backup_shared_edges": [
            {"edge_id": f"isl:{a}->{b}", "directed_edge": [a, b],
             "b_e": _PRESSURE_HIGH * 2, "role": "natural SP pressure"}
            for a, b in _PRESSURE_BACKUP
        ],
        "pressure_od_groups": {
            "main_to_newyork": [
                ["Beijing", "NewYork", _PRESSURE_MAIN],
                ["Tokyo", "NewYork", _PRESSURE_MAIN],
                ["Seoul", "NewYork", _PRESSURE_MAIN],
                ["Singapore", "NewYork", _PRESSURE_MAIN],
            ],
            "backup_head": [
                ["Singapore", "SaoPaulo", _PRESSURE_HIGH],
                ["Jakarta", "SaoPaulo", _PRESSURE_HIGH],
            ],
            "backup_tail": [
                ["SaoPaulo", "NewYork", _PRESSURE_HIGH],
                ["SaoPaulo", "Toronto", _PRESSURE_HIGH],
            ],
        },
        "coverage_evidence": {
            "topology_windows": 36,
            "singapore_saopaulo_full_head_edges": 36,
            "jakarta_saopaulo_full_head_edges": 36,
            "saopaulo_newyork_tail_edges": 36,
            "saopaulo_toronto_tail_edges": 36,
        },
    },
    "pressure_separated": {
        "classification": "SPATIALLY_SEPARATED_MATCH",
        "construction": "same_weight_multiset_on_36_window_clean_alternative_ODs",
        "primary": {
            "edge_id": "none", "directed_edge": None,
            "b_e": 0.0, "role": "pressure corridors removed from reference SP"},
        "backup_shared_edges": [],
        "pressure_od_groups": {
            "same_weight_multiset": [
                [source, destination, weight]
                for source, destination, weight in _PRESSURE_SEPARATED
            ],
        },
        "coverage_evidence": {
            "topology_windows": 36,
            "critical_pressure_edges_avoided": 36,
            "maximum_reference_b_e": 0.1245,
        },
    },
    "pressure_alternating": {
        "classification": "ALTERNATING_PRIMARY_AND_BACKUP_PRESSURE",
        "construction": "same_byte_budget_on_alternating_natural_reference_sp",
        "half_period_s": ALTERNATING_HALF_PERIOD_S,
        "active_window_fraction": ALTERNATING_ACTIVE_FRACTION,
        "phase_0": {
            "route_group": "main",
            "od_count": len(_PRESSURE_ALTERNATING_MAIN),
            "aggregate_route_weight": sum(
                weight for _, _, weight in _PRESSURE_ALTERNATING_MAIN),
        },
        "phase_1": {
            "route_group": "backup",
            "od_count": len(_PRESSURE_ALTERNATING_BACKUP),
            "aggregate_route_weight": sum(
                weight for _, _, weight in _PRESSURE_ALTERNATING_BACKUP),
        },
        "primary": {
            "edge_id": "isl:32->22", "directed_edge": [32, 22],
            "b_e": ALTERNATING_CRITICAL_B_E,
            "role": "four main ODs during phase 0",
        },
        "backup_shared_edges": [
            {"edge_id": f"isl:{a}->{b}", "directed_edge": [a, b],
             "b_e": ALTERNATING_CRITICAL_B_E,
             "role": "four backup ODs during phase 1"}
            for a, b in _PRESSURE_BACKUP
        ],
        "coverage_evidence": {
            "topology_windows": 36,
            "alternating_half_periods": int(
                (EMISSION_END_S - EMISSION_START_S) / ALTERNATING_HALF_PERIOD_S),
            "same_emission_times_across_age_arms": True,
            "same_packet_bits_across_age_arms": True,
            "same_total_bits_across_age_arms": True,
            "safe_OD_weights_by_phase": {
                "main": (1.0 - 4 * _PRESSURE_MAIN)
                / len(_PRESSURE_ALTERNATING_SAFE),
                "backup": (1.0 - 4 * _PRESSURE_HIGH)
                / len(_PRESSURE_ALTERNATING_SAFE),
            },
        },
    },
}
PRESSURE_GEOMETRY["pressure_alternating_stress"] = {
    **PRESSURE_GEOMETRY["pressure_alternating"],
    "classification": "ALTERNATING_PRIMARY_AND_BACKUP_STRESS",
    "construction": "same_as_alternating_with_active_edge_ratio_1.50",
    "target_active_offered_service_ratio": ALTERNATING_STRESS_RHO,
}
PRESSURE_GEOMETRY["pressure_alternating_severe"] = {
    **PRESSURE_GEOMETRY["pressure_alternating_stress"],
    "classification": "ALTERNATING_PRIMARY_AND_BACKUP_SEVERE",
    "construction": "same_as_alternating_with_active_edge_ratio_2.00",
    "target_active_offered_service_ratio": ALTERNATING_SEVERE_RHO,
}
PRESSURE_GEOMETRY["pressure_alternating_buffer8"] = {
    **PRESSURE_GEOMETRY["pressure_alternating_stress"],
    "classification": "ALTERNATING_PRIMARY_AND_BACKUP_BUFFER8",
    "construction": "same_as_alternating_stress_with_8Mbit_isl_buffer",
    "isl_queue_bits": ALTERNATING_BUFFER8_BITS,
}
PRESSURE_GEOMETRY["pressure_corridor_switch"] = {
    **PRESSURE_GEOMETRY["pressure_alternating_stress"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH",
    "construction": (
        "seven_fixed_target_ODs_plus_background_pressure_alternating_"
        "between_parallel_main_and_backup_corridors"),
    "target_group": {
        "od_count": len(_PRESSURE_CORRIDOR_SWITCH_TARGET),
        "aggregate_route_weight": _CORRIDOR_SWITCH_TARGET_WEIGHT,
        "present_in_both_phases": True,
    },
    "phase_0_background_weight": _CORRIDOR_SWITCH_MAIN_BACKGROUND_WEIGHT,
    "phase_1_background_weight": _CORRIDOR_SWITCH_BACKUP_BACKGROUND_WEIGHT,
    "target_active_offered_service_ratio": ALTERNATING_STRESS_RHO,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_fast"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST",
    "construction": (
        "same_as_fixed_OD_corridor_switch_with_100ms_half_period"),
    "half_period_s": 0.10,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_fast_mid"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch_fast"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_MID",
    "construction": (
        "same_as_fixed_OD_corridor_switch_with_100ms_half_period_and_"
        "1.75x_active_edge"),
    "target_active_offered_service_ratio": CORRIDOR_SWITCH_MID_RHO,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_fast_mid_buffer4"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch_fast_mid"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_MID_BUFFER4",
    "construction": (
        "same_as_fast_mid_with_4Mbit_isl_buffer"),
    "isl_queue_bits": CORRIDOR_SWITCH_FAST_BUFFER4_BITS,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_fast_160"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch_fast"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_160",
    "construction": (
        "same_as_fixed_OD_corridor_switch_with_100ms_half_period_and_"
        "1.60x_active_edge"),
    "target_active_offered_service_ratio": CORRIDOR_SWITCH_SOFT_RHO,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_fast_165"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch_fast"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_165",
    "construction": (
        "same_as_fixed_OD_corridor_switch_with_100ms_half_period_and_"
        "1.65x_active_edge"),
    "target_active_offered_service_ratio": CORRIDOR_SWITCH_165_RHO,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_fast_severe"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch_fast"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_FAST_SEVERE",
    "construction": (
        "same_as_fixed_OD_corridor_switch_with_100ms_half_period_and_"
        "2.00x_active_edge"),
    "target_active_offered_service_ratio": ALTERNATING_SEVERE_RHO,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_target20"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_TARGET20",
    "construction": (
        "same_as_fixed_OD_corridor_switch_with_target_route_share_0.20_"
        "and_background_share_reduced_to_preserve_1.50x_active_edge"),
    "target_group": {
        "od_count": len(_PRESSURE_CORRIDOR_SWITCH_TARGET20),
        "aggregate_route_weight": _CORRIDOR_SWITCH_TARGET20_WEIGHT,
        "present_in_both_phases": True,
    },
    "phase_0_background_weight":
        _CORRIDOR_SWITCH_TARGET20_MAIN_BACKGROUND_WEIGHT,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_buffer1m6"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_BUFFER1M6",
    "construction": "same_as_fixed_OD_corridor_switch_with_1.6Mbit_isl_buffer",
    "isl_queue_bits": CORRIDOR_SWITCH_BUFFER1M6_BITS,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_severe"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_SEVERE",
    "construction": "same_as_fixed_OD_corridor_switch_with_2.00x_active_edge",
    "target_active_offered_service_ratio": ALTERNATING_SEVERE_RHO,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_buffer16"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_BUFFER16",
    "construction": "same_as_fixed_OD_corridor_switch_with_16Mbit_isl_buffer",
    "isl_queue_bits": CORRIDOR_SWITCH_BUFFER16_BITS,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_mid"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_MID",
    "construction": "same_as_fixed_OD_corridor_switch_with_1.75x_active_edge",
    "target_active_offered_service_ratio": CORRIDOR_SWITCH_MID_RHO,
}
PRESSURE_GEOMETRY["pressure_corridor_switch_irregular_165"] = {
    **PRESSURE_GEOMETRY["pressure_corridor_switch_fast"],
    "classification": "FIXED_OD_MAIN_BACKUP_CORRIDOR_SWITCH_IRREGULAR_165",
    "construction": (
        "same_as_fixed_OD_corridor_switch_with_irregular deterministic "
        "phase boundaries and 1.65x active edge"),
    "target_active_offered_service_ratio": CORRIDOR_SWITCH_165_RHO,
    "irregular_phase_boundaries_s": [
        0.6, 1.7, 3.2, 5.9, 7.1, 10.3, 11.8, 14.2,
        16.7, 19.1, 21.5, 24.8, 26.2, 28.7],
}
PRESSURE_GEOMETRY["pressure_alternating"][
    "target_active_offered_service_ratio"] = TARGET_RHO["overload"]


def _validate(seed: int, scene: str, load: str) -> tuple[str, str]:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if scene not in SUPPORTED_SCENES:
        raise ValueError(f"scene must be one of {SUPPORTED_SCENES}, got {scene!r}")
    if load not in LOAD_LEVELS:
        raise ValueError(f"load must be one of {LOAD_LEVELS}, got {load!r}")
    if load == "overload" and scene not in PRESSURE_MATCHED_SCENES:
        raise ValueError("load=overload is only valid for pressure scenes")
    return scene, load


def _target_mbps(scene: str, load: str) -> float:
    if scene in ALTERNATING_SCENES:
        if load != "overload":
            raise ValueError(
                "alternating pressure scenes are calibrated only for "
                "load=overload")
        if scene.startswith("pressure_corridor_switch"):
            return 60.0 * ALTERNATING_RHO_BY_SCENE[scene] / (
                CORRIDOR_SWITCH_CRITICAL_B_E)
        target_rho = ALTERNATING_RHO_BY_SCENE[scene]
        critical_b_e = (
            CORRIDOR_SWITCH_CRITICAL_B_E
            if scene == "pressure_corridor_switch"
            else ALTERNATING_CRITICAL_B_E)
        return 60.0 * target_rho / critical_b_e
    if scene in PRESSURE_MATCHED_SCENES:
        return COMMON_PRESSURE_TARGET_MBPS[load]
    index = BASE_LOAD_LEVELS.index(load)
    if scene in MATCHED_SCENES:
        return COMMON_MATCHED_TARGET_MBPS[load]
    return CALIBRATED_TARGET_MBPS[scene][index]


def _choose_route(
    routes: tuple[tuple[str, str, float], ...], *, seed: int, index: int,
) -> tuple[str, str, int]:
    total = sum(weight for _, _, weight in routes)
    draw = tracegen._stable_fraction(
        "leo-stale-state-routes/v1", seed, index) * total
    cumulative = 0.0
    for route_index, (source, destination, weight) in enumerate(routes):
        cumulative += weight
        if draw < cumulative:
            return source, destination, route_index
    return routes[-1][0], routes[-1][1], len(routes) - 1


def _corridor_switch_traffic_classes(
        routes: tuple[tuple[str, str, float], ...]) -> tuple[str, ...]:
    if len(routes) < 8:
        raise ValueError("corridor-switch route pool is missing pressure entries")
    return (("declared_target",) * 4
            + ("background_same_corridor_od",) * 4
            + ("background_safe",) * (len(routes) - 8))


def _alternating_traffic_classes(
        routes: tuple[tuple[str, str, float], ...]) -> tuple[str, ...]:
    if len(routes) < 4:
        raise ValueError("alternating route pool is missing pressure entries")
    return (("background_pressure",) * 4
            + ("background_safe",) * (len(routes) - 4))


def _routes_for(scene: str, when_s: float, group: str) -> tuple[
        tuple[tuple[str, str, float], ...], str, tuple[str, ...]]:
    del group  # The wrapper records the layer; this helper records OD phase.
    if scene == "light":
        routes = tuple(_BACKGROUND_LIGHT)
        return routes, "distributed_light", ("background",) * len(routes)
    if scene == "isolated":
        return _ISOLATED, "single_hotspot_plus_periphery", (
            "background",) * len(_ISOLATED)
    if scene == "separated":
        return _SEPARATED, "two_separated_corridors", (
            "background",) * len(_SEPARATED)
    if scene == "intersection":
        return _INTERSECTION, "single_convergence_gateway", (
            "background",) * len(_INTERSECTION)
    if scene == "pressure":
        return _PRESSURE, "main_and_backup_pressure", (
            ("declared_target",) * 4 + ("background",) * (len(_PRESSURE) - 4))
    if scene == "pressure_separated":
        return _PRESSURE_SEPARATED, "spatially_separated_pressure_match", (
            ("background",) * 4 + ("declared_target",) * 4
            + ("background",) * (len(_PRESSURE_SEPARATED) - 8))
    if scene == "pressure_corridor_switch_irregular_165":
        boundaries = (0.6, 1.7, 3.2, 5.9, 7.1, 10.3, 11.8, 14.2,
                      16.7, 19.1, 21.5, 24.8, 26.2, 28.7)
        phase = sum(when_s - EMISSION_START_S >= b for b in boundaries)
        if phase % 2 == 0:
            routes = _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE
            return (routes, "fixed_od_irregular_main_corridor_pressure",
                    _corridor_switch_traffic_classes(routes))
        routes = _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE
        return (routes, "fixed_od_irregular_backup_corridor_pressure",
                _corridor_switch_traffic_classes(routes))
    if scene in ALTERNATING_SCENES:
        half_period_s = ALTERNATING_HALF_PERIOD_BY_SCENE.get(
            scene, ALTERNATING_HALF_PERIOD_S)
        phase = int(math.floor(
            (when_s - EMISSION_START_S) / half_period_s))
        if phase % 2 == 0:
            if scene == "pressure_corridor_switch_target20":
                routes = _PRESSURE_CORRIDOR_SWITCH_TARGET20_MAIN_PHASE
                return (routes,
                        "fixed_od_target20_main_corridor_pressure",
                        _corridor_switch_traffic_classes(routes))
            if scene.startswith("pressure_corridor_switch"):
                routes = _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE
                return (routes, "fixed_od_main_corridor_pressure",
                        _corridor_switch_traffic_classes(routes))
            routes = _PRESSURE_ALTERNATING_MAIN_PHASE
            return (routes, "alternating_main_corridor",
                    _alternating_traffic_classes(routes))
        if scene == "pressure_corridor_switch_target20":
            routes = _PRESSURE_CORRIDOR_SWITCH_TARGET20_BACKUP_PHASE
            return (routes,
                    "fixed_od_target20_backup_corridor_pressure",
                    _corridor_switch_traffic_classes(routes))
        if scene.startswith("pressure_corridor_switch"):
            routes = _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE
            return (routes, "fixed_od_backup_corridor_pressure",
                    _corridor_switch_traffic_classes(routes))
        routes = _PRESSURE_ALTERNATING_BACKUP_PHASE
        return (routes, "alternating_backup_corridor",
                _alternating_traffic_classes(routes))
    if when_s < MIGRATION_AT_S:
        return _SEPARATED, "pre_migration_separated", (
            "background",) * len(_SEPARATED)
    return _INTERSECTION, "post_migration_intersection", (
        "background",) * len(_INTERSECTION)


def _packet_count(rate_mbps: float, window_s: float) -> int:
    exact = rate_mbps * 1_000_000.0 * window_s / PACKET_BITS
    return int(math.floor(exact + 0.5))


def _midpoints(count: int, start_s: float, end_s: float) -> Iterable[float]:
    width = (end_s - start_s) / count
    for index in range(count):
        yield start_s + (index + 0.5) * width


def _packet_rows(
    *, seed: int, scene: str, background_mbps: float,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    burst_enabled = scene not in ALTERNATING_SCENES
    background_count = _packet_count(
        background_mbps, EMISSION_END_S - EMISSION_START_S)
    burst_count = (_packet_count(
        background_mbps * (BURST_MULTIPLIER - 1.0),
        BURST_END_S - BURST_START_S) if burst_enabled else 0)
    if background_count < 1:
        raise ValueError("calibrated load yields no background packets")

    staged: list[tuple[float, str, float, str, str, str, str, int]] = []
    for index, when_s in enumerate(_midpoints(
            background_count, EMISSION_START_S, EMISSION_END_S)):
        routes, route_phase, traffic_classes = _routes_for(
            scene, when_s, "background")
        source, destination, route_index = _choose_route(
            routes, seed=seed, index=index + 1)
        staged.append((when_s, "background", PACKET_BITS,
                       source, destination, route_phase,
                       traffic_classes[route_index], sum(
                           (s, d) == (source, destination)
                           for s, d, _ in routes[:route_index])))
    if burst_count:
        for index, when_s in enumerate(_midpoints(
                burst_count, BURST_START_S, BURST_END_S)):
            routes, route_phase, traffic_classes = _routes_for(
                scene, when_s, "burst")
            source, destination, route_index = _choose_route(
                routes, seed=seed, index=background_count + index + 1)
            staged.append((when_s, "burst", PACKET_BITS,
                           source, destination, route_phase,
                           traffic_classes[route_index], sum(
                               (s, d) == (source, destination)
                               for s, d, _ in routes[:route_index])))

    staged.sort(key=lambda row: (row[0], row[1], row[3], row[4]))
    site_by_name = {site.name: site for site in tracegen.SCENE_B_SITES}
    rows: list[dict[str, object]] = []
    flow_sequences: dict[str, int] = {}
    for packet_id, (when_s, layer, bits, source, destination, phase,
                    traffic_class, lane) in enumerate(staged, start=1):
        src = site_by_name[source]
        dst = site_by_name[destination]
        # Each emission layer and declared lane is a separate synthetic flow.
        # Reweighting lanes at a phase change does not restart the sequence.
        flow_id = f"{layer}:{source}:{destination}:{lane}"
        flow_sequences[flow_id] = flow_sequences.get(flow_id, 0) + 1
        rows.append({
            "packet_id": packet_id,
            "emit_time_s": when_s,
            "src_lat": src.lat,
            "src_lon": src.lon,
            "dst_lat": dst.lat,
            "dst_lon": dst.lon,
            "bits": bits,
            "layer": layer,
            "traffic_class": traffic_class,
            "flow_type": "hot" if traffic_class == "declared_target" else "bg",
            "od_phase": phase,
            "source": source,
            "destination": destination,
            "flow_id": flow_id,
            "seq_num": flow_sequences[flow_id],
        })
    return rows, {"background": background_count, "burst": burst_count}


def _serialize_trace(rows: list[dict[str, object]]) -> str:
    header = (
        "packet_id", "emit_time_s", "src_lat", "src_lon",
        "dst_lat", "dst_lon", "bits",
    )
    lines = [",".join(header)]
    for row in rows:
        values = (
            str(row["packet_id"]),
            f"{float(row['emit_time_s']):.9f}",
            f"{float(row['src_lat']):.6f}",
            f"{float(row['src_lon']):.6f}",
            f"{float(row['dst_lat']):.6f}",
            f"{float(row['dst_lon']):.6f}",
            str(row["bits"]),
        )
        lines.append(",".join(values))
    return "\n".join(lines) + "\n"


def _serialize_packet_classes(rows: list[dict[str, object]]) -> str:
    header = (
        "packet_id", "traffic_class", "layer", "od_phase",
        "source", "destination", "bits", "emit_time_s", "flow_id", "seq_num",
        "flow_type",
    )
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join((
            str(row["packet_id"]),
            str(row["traffic_class"]),
            str(row["layer"]),
            str(row["od_phase"]),
            str(row["source"]),
            str(row["destination"]),
            str(row["bits"]),
            f"{float(row['emit_time_s']):.9f}",
            str(row["flow_id"]),
            str(row["seq_num"]),
            str(row["flow_type"]),
        )))
    return "\n".join(lines) + "\n"


def _write_atomic(path: Path, text: str) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _schedule_sha256(rows: list[dict[str, object]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            f"{float(row['emit_time_s']):.9f},{int(row['bits'])}\n".encode("ascii"))
    return digest.hexdigest()



SCIENTIFIC_CHECKS = (
    {
        "id": "SC-I0",
        "claim": "every admitted source endpoint is continuously covered",
        "required": "source_visible_fraction=1 and source_unassociated_bits=0",
        "invalid_when": "any source packet cannot acquire a satellite after acquisition_delay=0",
    },
    {
        "id": "SC-A0",
        "claim": "ground admission is not the overload bottleneck",
        "required": (
            "max simultaneous distinct ground endpoints per satellite <= "
            "slots_per_satellite; peak GSL rate below configured GSL capacity"),
        "invalid_when": "slot conflict, GSL rate shortfall, or access queue overflow",
    },
    {
        "id": "SC-O1",
        "claim": "main and backup shared edges are sustained offered-over-service",
        "required": (
            "offered_bits/service_bits in [1.10,1.18] for primary and every "
            "declared backup shared edge over the 30 s background"),
        "invalid_when": "instantaneous burst is used as the sustained ratio",
    },
    {
        "id": "SC-B1",
        "claim": "physical busy cannot exceed one",
        "required": "served_bits <= link_available_bits for every edge/window",
        "invalid_when": "receipt reports physical busy > 1.0",
    },
    {
        "id": "SC-L0",
        "claim": "pre-ingress failure and true ISL loss are distinct",
        "required": (
            "source_unassociated bits reported separately; ISL loss bucket only "
            "for packets with ingress_confirmed=true"),
        "invalid_when": "pre-ingress packets are counted in 0-4 hop ISL loss",
    },
    {
        "id": "SC-H0",
        "claim": "hop-localized ISL loss is independently readable",
        "required": "{0,1,2,3,4}-hop loss buckets plus >4-hop/terminal-loss buckets",
        "invalid_when": "only an aggregate loss ratio is reported",
    },
    {
        "id": "SC-NR",
        "claim": "no early research shortcut removes overload",
        "required": "deadline_s=null, research_deadline_s=null, retry disabled",
        "invalid_when": "a finite deadline or retry policy is present",
    },
)


def _admission_audit(rows, *, target_mbps: float) -> dict:
    """Static GSL/access audit for an overload trace.

    This does not execute the simulator.  It conservatively evaluates all
    endpoints appearing in the trace at 20 Hz using the same Walker geometry and
    10-degree visibility threshold, assigns each endpoint to its highest-elevation
    visible satellite, and counts distinct endpoints per satellite.
    """
    sites = {site.name: site for site in tracegen.SCENE_B_SITES}
    endpoint_names = sorted({
        str(name)
        for row in rows
        for name in (row["source"], row["destination"])
    })
    geometry = model.Constellation(
        66, 6, 780.0, 86.4, 10.0, 6000.0, 1080.0)
    max_together = 0
    worst = None
    coverage_gaps = []
    step_s = 0.05
    samples = int(round(DURATION_S / step_s)) + 1
    for sample in range(samples):
        at = sample * step_s
        by_sat = {}
        assignments = {}
        for name in endpoint_names:
            site = sites[name]
            elevation, sat = max(
                (geometry.elevation_deg(index, site.lat, site.lon, at), index)
                for index in range(66))
            if elevation <= geometry.min_elevation_deg:
                coverage_gaps.append({
                    "at_s": at, "endpoint": name,
                    "best_elevation_deg": elevation,
                })
                continue
            by_sat.setdefault(sat, []).append(name)
            assignments[name] = sat
        if by_sat:
            sat, names = max(by_sat.items(), key=lambda item: (len(item[1]), item[0]))
            if len(names) > max_together:
                max_together = len(names)
                worst = {
                    "at_s": at, "satellite": sat,
                    "endpoints": sorted(names),
                }
    total_bits = sum(int(row["bits"]) for row in rows)
    source_bits = {}
    destination_bits = {}
    for row in rows:
        source_bits[row["source"]] = source_bits.get(row["source"], 0) + int(row["bits"])
        destination_bits[row["destination"]] = (
            destination_bits.get(row["destination"], 0) + int(row["bits"]))
    background_window_s = EMISSION_END_S - EMISSION_START_S
    peak_multiplier = BURST_MULTIPLIER / _TOTAL_RATE_MULTIPLIER
    source_peak_mbps = {
        name: bits / background_window_s / 1e6 * peak_multiplier
        for name, bits in source_bits.items()
    }
    destination_peak_mbps = {
        name: bits / background_window_s / 1e6 * peak_multiplier
        for name, bits in destination_bits.items()
    }
    configured_slots = 8
    configured_gsl_mbps = 10_000.0
    return {
        "schema": "stale-overload-admission-audit/v1",
        "status": "STATIC_GEOMETRY_ONLY",
        "sample_step_s": step_s,
        "endpoint_count": len(endpoint_names),
        "continuous_coverage": not coverage_gaps,
        "coverage_gaps": coverage_gaps[:20],
        "max_distinct_endpoints_per_satellite": max_together,
        "worst_same_satellite_second": worst,
        "observed_max_distinct_endpoints": max_together,
        "configured_slot_capacity": configured_slots,
        "slot_acceptance_bound": (
            f"observed_max={max_together} <= configured={configured_slots}"),
        "slot_bound_pass": max_together <= configured_slots,
        "slot_capacity_margin": configured_slots - max_together,
        "slots_per_satellite": max(configured_slots, max_together),
        "slot_conflict": max_together > configured_slots,
        "acquisition_delay_s": 0.0,
        "gsl_rate_mbps": configured_gsl_mbps,
        "max_source_peak_mbps": max(source_peak_mbps.values(), default=0.0),
        "max_destination_peak_mbps": max(destination_peak_mbps.values(), default=0.0),
        "source_peak_mbps": dict(sorted(source_peak_mbps.items())),
        "destination_peak_mbps": dict(sorted(destination_peak_mbps.items())),
        "gsl_capacity_headroom": (
            configured_gsl_mbps - max(
                max(source_peak_mbps.values(), default=0.0),
                max(destination_peak_mbps.values(), default=0.0))),
        "access_queue_bits": 1_000_000_000,
        "queue_raise_required": False,
        "gateway_rate_raise_required": False,
        "slot_raise_required": max_together > configured_slots,
        "target_total_mbps": target_mbps,
        "trace_total_bits": total_bits,
    }

def _config(
    *, out_dir: Path, trace_path: Path, seed: int, scene: str, load: str,
    background_mbps: float, packet_count: int, route_phases: Mapping[str, str],
    admission_audit: Mapping[str, object] | None = None,
) -> dict[str, object]:
    spec = tracegen._scene_spec("B")
    config = tracegen._make_config(
        spec=spec,
        seed=seed,
        interval=CONTROL_INTERVAL_S,
        offered_mbps=background_mbps,
        duration_s=DURATION_S,
        trace_path=trace_path,
        max_packets=packet_count,
    )
    config["scenario"]["name"] = f"stale-state-{scene}-{load}-s{seed}"
    config["demand"]["emission_start_s"] = EMISSION_START_S
    config["demand"]["emission_end_s"] = EMISSION_END_S
    config["demand"]["packet_bits"] = PACKET_BITS
    config["demand"]["deadline_s"] = None
    config["demand"]["research_deadline_s"] = None
    config["demand"].pop("retry", None)
    config["outputs"]["out_dir"] = str(out_dir)
    if load == "overload" and admission_audit is not None:
        # Admission is outside the scientific mechanism under test.  Keep the
        # existing 10 Gbps GSL and 1 Gbit access queues because the static audit
        # shows ample headroom; only remove acquisition delay and raise slots if
        # the audited same-satellite multiplicity actually requires it.
        config["access"]["acquisition_delay_s"] = 0.0
        config["access"]["slots_per_satellite"] = max(
            8, int(admission_audit["max_distinct_endpoints_per_satellite"]))
    if scene == "dynamic":
        config["links"]["scheduled_isl_outages"] = [{
            "a": OUTAGE_LINK[0],
            "b": OUTAGE_LINK[1],
            "start_s": OUTAGE_WINDOW_S[0],
            "end_s": OUTAGE_WINDOW_S[1],
        }]
    return config


def build(out_dir: Path, *, seed: int, scene: str, load: str) -> dict:
    """Build one deterministic scenario trace and native simulator config.

    The function performs no simulation and writes the source trace plus a
    packet-class sidecar below ``out_dir``.  The returned config is validated
    through ``resolve_config`` so schema drift fails here rather than at a later
    VM launch.
    """
    scene, load = _validate(seed, scene, load)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "three-phase-demand.csv"
    packet_classes_path = out_dir / "packet-classes.csv"

    target_mbps = _target_mbps(scene, load)
    background_mbps = target_mbps / (
        1.0 if scene in ALTERNATING_SCENES else _TOTAL_RATE_MULTIPLIER)
    rows, layer_counts = _packet_rows(
        seed=seed, scene=scene, background_mbps=background_mbps)
    trace_text = _serialize_trace(rows)
    _write_atomic(trace_path, trace_text)
    packet_classes_text = _serialize_packet_classes(rows)
    _write_atomic(packet_classes_path, packet_classes_text)

    trace_sha256 = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    packet_classes_sha256 = hashlib.sha256(
        packet_classes_path.read_bytes()).hexdigest()
    traffic_class_counts: dict[str, int] = {}
    for row in rows:
        traffic_class = str(row["traffic_class"])
        traffic_class_counts[traffic_class] = (
            traffic_class_counts.get(traffic_class, 0) + 1)
    schedule_sha256 = _schedule_sha256(rows)
    total_bits = sum(int(row["bits"]) for row in rows)
    mean_offered_mbps = total_bits / (EMISSION_END_S - EMISSION_START_S) / 1e6
    admission_audit = (
        _admission_audit(rows, target_mbps=mean_offered_mbps)
        if load == "overload" else None)
    route_phases = {
        "pre_migration": "alternating_main_and_backup_corridors"
                         if scene in ALTERNATING_SCENES else
                         "two_separated_corridors" if scene == "dynamic" else
                         ("single_convergence_gateway" if scene == "intersection"
                          else "two_separated_corridors" if scene == "separated"
                          else "single_hotspot_plus_periphery" if scene == "isolated"
                          else "distributed_light"),
        "post_migration": "single_convergence_gateway",
    }
    config = _config(
        out_dir=out_dir,
        trace_path=trace_path,
        seed=seed,
        scene=scene,
        load=load,
        background_mbps=background_mbps,
        packet_count=len(rows),
        route_phases=route_phases,
        admission_audit=admission_audit,
    )
    if scene == "pressure_alternating_buffer8":
        config["links"]["isl_queue_bits"] = ALTERNATING_BUFFER8_BITS
    elif scene == "pressure_corridor_switch_fast_mid_buffer4":
        config["links"]["isl_queue_bits"] = CORRIDOR_SWITCH_FAST_BUFFER4_BITS
    elif scene == "pressure_corridor_switch_buffer1m6":
        config["links"]["isl_queue_bits"] = CORRIDOR_SWITCH_BUFFER1M6_BITS
    elif scene == "pressure_corridor_switch_buffer16":
        config["links"]["isl_queue_bits"] = CORRIDOR_SWITCH_BUFFER16_BITS
    resolved = leo_config.resolve_config(config)
    if resolved["config"]["demand"].get("retry") is not None:
        raise AssertionError("scenario builder must not configure retries")
    if resolved["config"]["demand"]["deadline_s"] is not None or \
            resolved["config"]["demand"]["research_deadline_s"] is not None:
        raise AssertionError("scenario builder must not configure packet deadlines")

    scene_loads = (PRESSURE_LOAD_LEVELS if scene in PRESSURE_MATCHED_SCENES
                   else BASE_LOAD_LEVELS)
    target_by_level = ({
        "overload": target_mbps,
    } if scene in ALTERNATING_SCENES else {
        level: CALIBRATED_TARGET_MBPS[scene][index]
        for index, level in enumerate(scene_loads)
    })
    calibration = {
        "schema": "scene-load-calibration/v1",
        "status": "PRE_RUN_STATIC_CALIBRATION",
        "source_sha": BASE_SOURCE_SHA,
        "method": "CODE/experiment_platform/scene_load_calibration.py:calibrate",
        "target_by_level": target_by_level,
        "selected_target_rho": ALTERNATING_RHO_BY_SCENE.get(
            scene, TARGET_RHO[load]),
        "selected_target_mbps": target_mbps,
        "selected_mean_offered_mbps": mean_offered_mbps,
        "burst_average_multiplier": (
            1.0 if scene in ALTERNATING_SCENES else _TOTAL_RATE_MULTIPLIER),
        "matched_scene_rate_rule": (
            "minimum R(rho) over separated/intersection/dynamic"
            if scene in MATCHED_SCENES else
            "edge-calibrated active-half-period rate R*b_e"
            if scene in ALTERNATING_SCENES else
            "pressure-normalized common R for pressure pair"
            if scene in PRESSURE_MATCHED_SCENES else "per_scene"),
        "definitions": {
            "R_semantics": (
                "network-wide mean data injection rate; every active half-period "
                "uses R*b_e on the selected pressure branch"
                if scene in ALTERNATING_SCENES else
                "network-wide mean data injection rate"),
            "topology": "66 satellites, 6 planes, 780 km, 86.4 deg",
            "isl_rate_mbps": 60.0,
            "control_interval_s": CONTROL_INTERVAL_S,
            "control_vis_k": 1,
        },
    }
    burst = ({
        "window_s": [BURST_START_S, BURST_END_S],
        "duration_s": BURST_END_S - BURST_START_S,
        "peak_multiplier": BURST_MULTIPLIER,
        "extra_packets": layer_counts["burst"],
        "extra_bits": layer_counts["burst"] * PACKET_BITS,
    } if layer_counts["burst"] else None)
    migration = {
        "boundary_s": MIGRATION_AT_S if scene == "dynamic" else None,
        "pre": route_phases["pre_migration"] if scene == "dynamic" else None,
        "post": route_phases["post_migration"] if scene == "dynamic" else None,
        "outage": ({
            "a": OUTAGE_LINK[0],
            "b": OUTAGE_LINK[1],
            "start_s": OUTAGE_WINDOW_S[0],
            "end_s": OUTAGE_WINDOW_S[1],
            "target": "calibrated intersection bottleneck",
        } if scene == "dynamic" else None),
    }
    offered_service_ratio = ALTERNATING_RHO_BY_SCENE.get(
        scene, TARGET_RHO[load])
    overload_audit = None
    if load == "overload":
        critical_edges = ["isl:32->22"] + [
            f"isl:{a}->{b}" for a, b in _PRESSURE_BACKUP]
        service_bits = 60_000_000 * (EMISSION_END_S - EMISSION_START_S)
        if scene == "pressure":
            critical_b_e = _PRESSURE_MAIN * 4
            offered_mbps_by_edge = {
                edge: mean_offered_mbps * critical_b_e
                for edge in critical_edges
            }
            offered_bits_by_edge = {
                edge: value * 1e6 * (EMISSION_END_S - EMISSION_START_S)
                for edge, value in offered_mbps_by_edge.items()
            }
            data_ratio_by_edge = {
                edge: value / 60.0
                for edge, value in offered_mbps_by_edge.items()
            }
            with_control_ratio_by_edge = {
                edge: (value * 1e6 + 160_000.0) / 60_000_000.0
                for edge, value in offered_mbps_by_edge.items()
            }
            scene_projection = {
                "kind": "SUSTAINED_CRITICAL_EDGE_OVERLOAD",
                "critical_edges_used_by_scene_reference_sp": True,
                "critical_b_e": critical_b_e,
                "offered_mbps_by_edge": offered_mbps_by_edge,
                "business_offered_bits_by_edge": offered_bits_by_edge,
                "data_offered_over_service_by_edge": data_ratio_by_edge,
                "offered_plus_control_over_service_by_edge":
                    with_control_ratio_by_edge,
            }
        elif scene in ALTERNATING_SCENES:
            critical_b_e = (
                CORRIDOR_SWITCH_CRITICAL_B_E
                if scene.startswith("pressure_corridor_switch")
                else ALTERNATING_CRITICAL_B_E)
            active_service_bits = service_bits * ALTERNATING_ACTIVE_FRACTION
            offered_mbps_by_edge = {
                edge: mean_offered_mbps * critical_b_e
                for edge in critical_edges
            }
            offered_bits_by_edge = {
                edge: value * 1e6 * (EMISSION_END_S - EMISSION_START_S)
                * ALTERNATING_ACTIVE_FRACTION
                for edge, value in offered_mbps_by_edge.items()
            }
            data_ratio_by_edge = {
                edge: value / 60.0
                for edge, value in offered_mbps_by_edge.items()
            }
            with_control_ratio_by_edge = {
                edge: (value * 1e6 + 160_000.0) / 60_000_000.0
                for edge, value in offered_mbps_by_edge.items()
            }
            service_bits = active_service_bits
            scene_projection = {
                "kind": "ALTERNATING_CRITICAL_EDGE_OVERLOAD",
                "critical_edges_used_by_scene_reference_sp": True,
                "critical_b_e": critical_b_e,
                "active_window_fraction": ALTERNATING_ACTIVE_FRACTION,
                "active_window_s": (
                    EMISSION_END_S - EMISSION_START_S)
                    * ALTERNATING_ACTIVE_FRACTION,
                "half_period_s": ALTERNATING_HALF_PERIOD_BY_SCENE.get(
                    scene, ALTERNATING_HALF_PERIOD_S),
                "offered_mbps_by_active_edge": offered_mbps_by_edge,
                "business_offered_bits_by_active_edge": offered_bits_by_edge,
                "data_offered_over_service_in_active_window_by_edge":
                    data_ratio_by_edge,
                "offered_plus_control_over_service_in_active_window_by_edge":
                    with_control_ratio_by_edge,
                "one_branch_active_at_every_emission_instant": True,
            }
        else:
            control_ratio = 160_000.0 / 60_000_000.0
            max_b_e = 0.1245
            max_offered_mbps = mean_offered_mbps * max_b_e
            scene_projection = {
                "kind": "SPATIALLY_SEPARATED_CONTROL",
                "critical_edges_used_by_scene_reference_sp": False,
                "critical_b_e": 0.0,
                "business_offered_bits_by_edge": {
                    edge: 0.0 for edge in critical_edges},
                "control_only_over_service_by_edge": {
                    edge: control_ratio for edge in critical_edges},
                "scene_max_edge_b_e": max_b_e,
                "scene_max_offered_mbps": max_offered_mbps,
                "scene_max_offered_plus_control_over_service": (
                    (max_offered_mbps * 1e6 + 160_000.0) / 60_000_000.0),
            }
        overload_audit = {
            "schema": "stale-pressure-overload/v1",
            "status": "STATIC_PRE_RUN",
            "scene": scene,
            "background_window_s": EMISSION_END_S - EMISSION_START_S,
            "pressure_normalization_ratio": offered_service_ratio,
            "target_band_for_pressure_scene": (
                [1.90, 2.10]
                if scene in {"pressure_alternating_severe",
                             "pressure_corridor_switch_severe",
                             "pressure_corridor_switch_fast_severe"} else
                [1.70, 1.80]
                if scene in {"pressure_corridor_switch_mid",
                             "pressure_corridor_switch_fast_mid_buffer4",
                             "pressure_corridor_switch_fast_mid"} else
                [1.55, 1.65]
                if scene in {"pressure_corridor_switch_fast_160",
                             "pressure_corridor_switch_fast_165"} else
                [1.40, 1.60]
                if scene in {
                    "pressure_alternating_stress",
                    "pressure_alternating_buffer8",
                    "pressure_corridor_switch",
                    "pressure_corridor_switch_fast",
                    "pressure_corridor_switch_target20",
                    "pressure_corridor_switch_buffer1m6",
                    "pressure_corridor_switch_buffer16"} else [1.10, 1.18]),
            "critical_edges": critical_edges,
            "service_capacity_mbps_per_edge": 60.0,
            "service_bits_per_critical_edge": service_bits,
            "scene_projection": scene_projection,
            "physical_busy_upper_bound": 1.0,
            "queue_is_not_a_pre_ingress_drop": True,
            "isl_queue_policy": "unchanged finite physical buffer",
            "deadline_policy": "none",
            "retry_policy": "disabled",
            "measurement_status": (
                "actual 0.25 s pre-buffer first choice and used capacity are "
                "owned by the main P0 driver"
                if scene in ALTERNATING_SCENES else
                "actual 0.5 s pre-buffer first choice and used capacity are "
                "owned by the main P0 driver"),
        }
    return {
        "config": config,
        "trace_path": str(trace_path),
        "trace_sha256": trace_sha256,
        "packet_classes_path": str(packet_classes_path),
        "packet_classes_sha256": packet_classes_sha256,
        "traffic_class_counts": dict(sorted(traffic_class_counts.items())),
        "declared_hot_od_pairs": sorted({
            (str(row["source"]), str(row["destination"])) for row in rows
            if row["flow_type"] == "hot"}),
        "scene": scene,
        "load": load,
        "seed": seed,
        "packet_count": len(rows),
        "layer_packet_counts": layer_counts,
        "packet_bits": PACKET_BITS,
        "offered_mbps": background_mbps,
        "mean_offered_mbps": mean_offered_mbps,
        "total_offered_bits": total_bits,
        "target_rho": offered_service_ratio,
        "phase_windows_s": {
            "pre_migration": [EMISSION_START_S, MIGRATION_AT_S],
            "burst": [BURST_START_S, BURST_END_S],
            "post_migration": [MIGRATION_AT_S, EMISSION_END_S],
            "drain": [EMISSION_END_S, DURATION_S],
        },
        "burst": burst,
        "migration": migration,
        "input_repairs": LIGHT_INPUT_REPAIR if scene == "light" else None,
        "detour_budget_audit": DETOUR_BUDGET_AUDIT,
        "corridor_metadata": {
            **(CORRIDOR_GEOMETRY.get(scene) or PRESSURE_GEOMETRY[scene]),
            "criteria": _CORRIDOR_CRITERIA,
        },
        "od_routes": {
            "light": [list(route) for route in _BACKGROUND_LIGHT],
            "isolated": [list(route) for route in _ISOLATED],
            "separated": [list(route) for route in _SEPARATED],
            "intersection": [list(route) for route in _INTERSECTION],
            "dynamic": {
                "pre": [list(route) for route in _SEPARATED],
                "post": [list(route) for route in _INTERSECTION],
            },
            "pressure": [list(route) for route in _PRESSURE],
            "pressure_separated": [list(route) for route in _PRESSURE_SEPARATED],
            "pressure_alternating": {
                "main": [list(route)
                         for route in _PRESSURE_ALTERNATING_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_ALTERNATING_BACKUP_PHASE],
            },
            "pressure_alternating_stress": {
                "main": [list(route)
                         for route in _PRESSURE_ALTERNATING_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_ALTERNATING_BACKUP_PHASE],
            },
            "pressure_alternating_severe": {
                "main": [list(route)
                         for route in _PRESSURE_ALTERNATING_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_ALTERNATING_BACKUP_PHASE],
            },
            "pressure_alternating_buffer8": {
                "main": [list(route)
                         for route in _PRESSURE_ALTERNATING_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_ALTERNATING_BACKUP_PHASE],
            },
            "pressure_corridor_switch": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_fast": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_fast_160": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_fast_165": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_irregular_165": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
                "phase_boundaries_s": [
                    0.6, 1.7, 3.2, 5.9, 7.1, 10.3, 11.8, 14.2,
                    16.7, 19.1, 21.5, 24.8, 26.2, 28.7],
            },
            "pressure_corridor_switch_fast_mid_buffer4": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_fast_mid": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_fast_severe": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_target20": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET20],
                "main": [list(route) for route in
                         _PRESSURE_CORRIDOR_SWITCH_TARGET20_MAIN_PHASE],
                "backup": [list(route) for route in
                           _PRESSURE_CORRIDOR_SWITCH_TARGET20_BACKUP_PHASE],
            },
            "pressure_corridor_switch_buffer1m6": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_severe": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_buffer16": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
            "pressure_corridor_switch_mid": {
                "target": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_TARGET],
                "main": [list(route)
                         for route in _PRESSURE_CORRIDOR_SWITCH_MAIN_PHASE],
                "backup": [list(route)
                           for route in _PRESSURE_CORRIDOR_SWITCH_BACKUP_PHASE],
            },
        }[scene],
        "calibration": calibration,
        "trace_identity": {
            "schema": SCHEMA,
            "schedule_sha256": schedule_sha256,
            "deadline_policy": "none",
            "retry_policy": "disabled",
            "source_columns": 7,
            "packet_classes_sha256": packet_classes_sha256,
        },
        "admission_audit": admission_audit,
        "overload_audit": overload_audit,
        "alternating_audit": ({
            "schema": "stale-pressure-alternating/v1",
            "phase_origin_s": EMISSION_START_S,
            "half_period_s": ALTERNATING_HALF_PERIOD_BY_SCENE.get(
                scene, ALTERNATING_HALF_PERIOD_S),
            "phase_0": "main",
            "phase_1": "backup",
            "active_window_fraction": ALTERNATING_ACTIVE_FRACTION,
            "target_active_offered_service_ratio": offered_service_ratio,
            "fixed_target_ODs_across_phases": (
                scene.startswith("pressure_corridor_switch")),
            "same_emission_schedule_across_age_arms": True,
            "same_packet_bits_across_age_arms": True,
            "same_total_bits_across_age_arms": True,
        } if scene in ALTERNATING_SCENES else None),
        "scientific_checks": list(SCIENTIFIC_CHECKS) if load == "overload" else [],
        "aoi_interface": {
            "base_advertisement_interval_s": CONTROL_INTERVAL_S,
            "factor_config_path": "control_plane.advertise_interval_s",
            "suggested_s": [0.05, 0.10],
            "zero_age_path": "time_alignment.state_source",
            "zero_age_value": "ideal_current",
            "note": ("Callers apply the AoI factor outside this workload builder; "
                     "the base config is method-neutral."),
        },
    }
