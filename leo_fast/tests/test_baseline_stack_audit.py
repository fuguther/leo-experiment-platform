"""Small deterministic runtime contracts for the platform/main baselines.

These tests pin the actual current C++ behavior described in
``cpp_core/MAIN_BASELINES_STACK.md``.  They deliberately use tiny built-in
or synthetic external topologies and CPU-only analytic / frozen inference runs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np
import pytest

from leo_fast.ephemeris import EphemerisData, TopologyData
from leo_fast.runner import create_simulation


ROOT = Path(__file__).resolve().parents[2]
CELLS = ((0.0, 0.0), (0.0, 180.0))
CORE_BASELINES = (
    "shortest_hop",
    "shortest_delay",
    "flowlet_ecmp",
    "elb",
    "brace",
    "dbpr",
    "ddv",
    "ti_lfa_srdt",
    "dtdr",
)
IRREGULAR_BASELINES = (
    "shortest_delay",
    "elb",
    "brace",
    "dbpr",
    "ddv",
    "ti_lfa_srdt",
    "dtdr",
)
TARGET_ROUTINGS = (
    "shortest_hop",
    "shortest_delay",
    "flowlet_ecmp",
    "elb",
    "brace",
    "dbpr",
    "llb",
    "ti_lfa_srdt",
    "dtdr",
    "ddv",
    "skylink_mab",
    "primal_cvar",
    "residual_bp",
    "learned",
    "flat_edge_slots",
    "edge_tree",
)
REQUIRED_DOC_REFS = {
    "shortest_hop": ("cpp_core/src/routing.cpp:1911", "RouteScratch::select"),
    "shortest_delay": ("cpp_core/src/routing.cpp:1967", "reverse_delay_search"),
    "flowlet_ecmp": ("cpp_core/src/routing.cpp:1937", "flowlet_tie_key"),
    "elb": ("cpp_core/src/routing.cpp:2106", "advertised_mean_utilization"),
    "brace": ("cpp_core/src/routing.cpp:2238", "brace_slow_interval_s"),
    "dbpr": ("cpp_core/src/routing.cpp:1128", "dbpr_prior"),
    "llb": ("cpp_core/src/routing.cpp:631", "llb_action"),
    "ti_lfa_srdt": ("cpp_core/src/routing.cpp:1293", "orbital_delays"),
    "dtdr": ("cpp_core/src/routing.cpp:1350", "dtdr_avoid_ttl_s"),
    "ddv": (
        "cpp_core/src/routing.cpp:1384",
        "cpp_core/src/kernel.cpp:2210",
        "update_ddv_potential",
    ),
    "skylink_mab": ("cpp_core/src/routing.cpp:1661", "skylink_ucb_rank"),
    "primal_cvar": (
        "cpp_core/src/kernel.cpp:5463",
        "PrimalCVaRTrainer",
        "leo_fast/config.py:1100",
    ),
    "residual_bp": ("cpp_core/src/kernel.cpp:4527", "residual_beta", "dbpr_prior"),
    "flat_edge_slots": (
        "cpp_core/src/observations.cpp:601",
        "cpp_core/src/kernel.cpp:5851",
    ),
    "edge_tree": (
        "cpp_core/src/observations.cpp:488",
        "cpp_core/src/kernel.cpp:5826",
    ),
}


def _grid_config(routing: str) -> dict:
    return {
        "duration_s": 1.5,
        "seed": 7,
        "routing": routing,
        "orbit": {
            "satellites": 6,
            "planes": 1,
            "inclination_deg": 0.0,
            "min_elevation_deg": 0.0,
            "geometry_loss": False,
            "max_isl_intra_km": 20_000.0,
            "max_isl_inter_km": 20_000.0,
        },
        "links": {
            name: {"constant_bps": 120_000_000, "buffer_bits": 480_000}
            for name in ("isl", "uplink", "downlink")
        },
        "control": {"interval_s": 0.02, "ttl_s": 0.5, "vis_k": 3},
        "max_hops": 8,
        "packet_pool_capacity": 1200,
    }


def _grid_arrivals() -> list[tuple[float, int, int, int, int]]:
    return [
        (0.2 + 0.03 * index, index % 2, 1 - index % 2, 12_000, index % 2)
        for index in range(32)
    ]


def _irregular_inputs():
    cells = CELLS
    positions = np.array(
        [
            (6921.0, 0.0, 0.0),
            (0.0, 6921.0, 0.0),
            (0.0, -6921.0, 0.0),
            (-6921.0, 0.0, 0.0),
        ],
        dtype=np.float64,
    )
    ephemeris = EphemerisData(
        dt_s=0.5,
        start_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        satellite_ids=("s0", "s1", "s2", "s3"),
        ecef_km=np.stack([positions] * 4, axis=0),
        source="synthetic_static_fixture",
    )
    # Chain 0-1-2-3 plus chord 1-3: reciprocal, max degree 3, no orbit().
    topology = TopologyData(
        satellites=4,
        edges=(
            (0, 1, 5000.0),
            (1, 2, 5000.0),
            (2, 3, 5000.0),
            (1, 3, 5000.0),
        ),
        max_degree=4,
        max_range_km=20_000.0,
    )
    return cells, ephemeris, topology


def _irregular_config(routing: str, *, enable_ddv: bool = False) -> dict:
    return {
        "duration_s": 0.8,
        "seed": 7,
        "routing": routing,
        "orbit": {
            "satellites": 4,
            "planes": 1,
            "inclination_deg": 0.0,
            "min_elevation_deg": 0.0,
            "geometry_loss": False,
            "max_isl_intra_km": 20_000.0,
            "max_isl_inter_km": 20_000.0,
        },
        "links": {
            name: {"constant_bps": 120_000_000, "buffer_bits": 480_000}
            for name in ("isl", "uplink", "downlink")
        },
        "control": {
            "interval_s": 0.05,
            "ttl_s": 0.5,
            "vis_k": 2,
            "enable_ddv": enable_ddv,
        },
        "max_hops": 8,
        "packet_pool_capacity": 800,
    }


def _irregular_arrivals() -> list[tuple[float, int, int, int, int]]:
    return [(0.05 + 0.05 * index, 0, 1, 12_000, index % 2) for index in range(8)]


def _assert_conservation(summary: dict, arrivals: list[tuple]) -> None:
    ledger = summary["ledger"]
    input_bits = sum(row[3] for row in arrivals)
    assert ledger["emitted_packets"] == len(arrivals)
    assert ledger["emitted_bits"] == input_bits
    assert sum(ledger["packets"]) == ledger["emitted_packets"]
    assert sum(ledger["bits"]) == ledger["emitted_bits"]
    assert ledger["emitted_packets"] - sum(ledger["packets"]) == 0
    assert ledger["emitted_bits"] - sum(ledger["bits"]) == 0


def _run(
    config: dict,
    arrivals: list[tuple],
    *,
    cells=CELLS,
    ephemeris=None,
    topology=None,
) -> dict:
    simulation = create_simulation(
        config,
        cells,
        arrivals,
        ephemeris=ephemeris,
        topology=topology,
    )
    simulation.run_until(config["duration_s"])
    assert simulation.done()
    return simulation.finalize()


@pytest.mark.parametrize("routing", CORE_BASELINES)
def test_core_baselines_conserve_packets_and_report_delivery(routing):
    config = _grid_config(routing)
    if routing == "flowlet_ecmp":
        config["granularity"] = "flowlet"
    arrivals = _grid_arrivals()
    summary = _run(config, arrivals)
    _assert_conservation(summary, arrivals)
    assert summary["ledger"]["packets"][0] == len(arrivals)
    assert summary["ledger"]["bits"][0] == sum(row[3] for row in arrivals)
    assert summary["steady_emitted_packets"] == len(arrivals)
    assert summary["steady_delivery_rate"] == pytest.approx(1.0)
    assert math.isfinite(summary["mean_delay_s"]) and summary["mean_delay_s"] > 0.0
    assert math.isfinite(summary["p99_delay_s"])
    assert summary["p99_delay_s"] >= summary["mean_delay_s"]


def test_llb_explicitly_rejects_irregular_external_topology():
    cells, ephemeris, topology = _irregular_inputs()
    config = _irregular_config("llb")
    config["control"]["enabled"] = False
    arrivals = _irregular_arrivals()
    simulation = create_simulation(
        config,
        cells,
        arrivals,
        ephemeris=ephemeris,
        topology=topology,
    )
    with pytest.raises(ValueError, match="llb requires a regular orbit topology"):
        simulation.run_until(config["duration_s"])


@pytest.mark.parametrize("routing", IRREGULAR_BASELINES)
def test_irregular_external_topology_runs_and_conserves(routing):
    cells, ephemeris, topology = _irregular_inputs()
    config = _irregular_config(routing, enable_ddv=(routing == "ddv"))
    arrivals = _irregular_arrivals()
    summary = _run(
        config,
        arrivals,
        cells=cells,
        ephemeris=ephemeris,
        topology=topology,
    )
    _assert_conservation(summary, arrivals)
    assert summary["ledger"]["packets"][0] == len(arrivals)
    assert math.isfinite(summary["mean_delay_s"]) and summary["mean_delay_s"] > 0.0


def _frozen_learned_config(
    observation: str,
    *,
    enable_ddv: bool,
    control_enabled: bool = True,
) -> dict:
    config = _grid_config("learned")
    if observation == "flat_edge_slots":
        config["control"].update(
            enabled=control_enabled,
            enable_ddv=enable_ddv,
            vis_k=3,
        )
        config["learning"] = {
            "mode": "frozen",
            "model": {
                "observation": "flat_edge_slots",
                "scope": "shared",
                "hidden1": 16,
                "hidden2": 8,
            },
        }
    elif observation == "edge_tree":
        config["control"].update(
            enabled=control_enabled,
            enable_ddv=enable_ddv,
            vis_k=2,
        )
        config["learning"] = {
            "mode": "frozen",
            "model": {
                "observation": "edge_tree",
                "scope": "shared",
                "hidden1": 16,
                "hidden2": 12,
            },
        }
    else:
        raise AssertionError(f"unsupported observation {observation}")
    return config


def _frozen_weights(observation: str) -> np.ndarray:
    if observation == "flat_edge_slots":
        input_width, hidden1, hidden2 = 60, 16, 8
        count = (
            hidden1 * input_width
            + hidden1
            + hidden2 * hidden1
            + hidden2
            + 5 * hidden2
            + 5
        )
    elif observation == "edge_tree":
        parent_width, hidden1, hidden2 = 14, 16, 12
        count = (
            hidden1 * parent_width
            + hidden1
            + hidden2 * hidden1
            + hidden2
            + hidden2
            + 1
        )
    else:
        raise AssertionError(f"unsupported observation {observation}")
    return np.zeros(count, dtype=np.float32)


def _run_frozen_learned(
    observation: str,
    *,
    enable_ddv: bool,
    control_enabled: bool = True,
) -> dict:
    config = _frozen_learned_config(
        observation,
        enable_ddv=enable_ddv,
        control_enabled=control_enabled,
    )
    arrivals = _grid_arrivals()
    simulation = create_simulation(config, CELLS, arrivals)
    simulation.sync_weights(_frozen_weights(observation))
    simulation.run_until(config["duration_s"])
    assert simulation.done()
    summary = simulation.finalize()
    _assert_conservation(summary, arrivals)
    assert summary["training_batches"] == 0
    assert summary["transitions"] == 0
    assert summary["rl_actual_inferences"] > 0
    return summary


@pytest.mark.parametrize("observation", ("flat_edge_slots", "edge_tree"))
def test_learned_observations_read_ddv_potentials_only_when_enabled(observation):
    enabled = _run_frozen_learned(
        observation,
        enable_ddv=True,
        control_enabled=True,
    )
    disabled = _run_frozen_learned(
        observation,
        enable_ddv=False,
        control_enabled=True,
    )
    no_control = _run_frozen_learned(
        observation,
        enable_ddv=True,
        control_enabled=False,
    )
    assert enabled["module_activity"]["ddv_edge_potential_reads"] > 0
    assert disabled["module_activity"]["ddv_edge_potential_reads"] == 0
    # The local t=0 D-DV field is still initialized and read without control
    # advertisements; only the cache-dependent traffic disappears.
    assert no_control["module_activity"]["ddv_edge_potential_reads"] > 0
    assert no_control["control"]["valid_cache_reads"] == 0


def test_ddv_routing_and_control_statistics_match_source_behavior():
    arrivals = _grid_arrivals()

    def run_case(*, enable_ddv: bool, control_enabled: bool) -> dict:
        config = _grid_config("ddv")
        config["control"].update(
            enabled=control_enabled,
            enable_ddv=enable_ddv,
            interval_s=0.02,
            ttl_s=0.5,
            vis_k=3,
        )
        summary = _run(config, arrivals)
        _assert_conservation(summary, arrivals)
        assert summary["ledger"]["packets"][0] == len(arrivals)
        return summary

    enabled = run_case(enable_ddv=True, control_enabled=True)
    disabled = run_case(enable_ddv=False, control_enabled=True)
    no_control = run_case(enable_ddv=True, control_enabled=False)

    # routing=ddv reads D-DV potentials in RouteScratch::select and
    # update_ddv_potential through LocalCache::lookup; with enable_ddv=True
    # that adds valid cache reads and emits cell_potential payload bits.
    # Spec §3.3 expects the dedicated module_activity.ddv_edge_potential_reads
    # counter to be non-zero for routing=ddv, but the kernel currently only
    # increments it for learned observations (cpp_core/src/kernel.cpp:5875).
    # That source gap is recorded in cpp_core/MAIN_BASELINES_STACK.md instead
    # of asserting 0 as the desired contract.
    assert enabled["control"]["valid_cache_reads"] > disabled["control"]["valid_cache_reads"]
    assert disabled["module_activity"]["ddv_edge_potential_reads"] == 0
    assert "spec §3.3" in (ROOT / "cpp_core" / "MAIN_BASELINES_STACK.md").read_text(
        encoding="utf-8"
    )
    assert enabled["control"]["generated"] > 0
    assert enabled["control"]["transmissions"] > 0
    assert enabled["control"]["received"] > 0
    assert enabled["control"]["accepted_cache_updates"] > 0
    assert enabled["control"]["valid_cache_reads"] > 0
    assert disabled["control"]["valid_cache_reads"] > 0
    assert (
        enabled["control"]["valid_cache_reads"]
        > disabled["control"]["valid_cache_reads"]
    )
    # D-DV adds cells*16 payload bits to each control task.
    assert (
        enabled["control"]["emitted_control_bits"]
        > disabled["control"]["emitted_control_bits"]
    )
    assert enabled["control"]["max_aoi_s"] > 0.0
    assert enabled["control"]["control_overhead_bps"] == pytest.approx(
        enabled["control"]["emitted_control_bits"] / enabled["end_s"],
        rel=0.0,
        abs=1e-6,
    )

    zero_fields = (
        "generated",
        "transmissions",
        "received",
        "expired",
        "dropped",
        "accepted_cache_updates",
        "valid_cache_reads",
        "emitted_control_bits",
        "max_aoi_s",
        "control_overhead_bps",
    )
    for field in zero_fields:
        assert no_control["control"][field] == 0
    assert no_control["module_activity"]["ddv_edge_potential_reads"] == 0


def _ddv_asymmetric_inputs():
    """Five-satellite topology where local first-hop propagation disagrees with end-to-end delay.

    At 600 km altitude the Earth-horizon half-angle is ~23.95 deg, so placing
    relay satellites >=35 deg away from both cells guarantees only sat 0 sees
    cell 0 (0N, 0E) and only sat 4 sees cell 1 (0N, 120E).
    - Path A (0 -> 1 -> 4): longer first hop (0->1 ~9419.1 km), shorter second
      hop (1->4 ~4192.4 km), total ~13611.5 km (~45.4 ms, 2 ISL hops).
    - Path B (0 -> 2 -> 3 -> 4): shorter first hop (0->2 ~4768.4 km), much
      longer tail (2->3->4 ~14217.4 km), total ~18985.8 km (~63.3 ms, 3 ISL hops).

    When enable_ddv=False, neighbor advertisements carry empty cell_potential so
    routing.cpp:1423 falls back to suffix_s=0.5 for every peer and picks the shorter
    first hop (0 -> 2 -> 3 -> 4, 3 hops).  When enable_ddv=True, routing.cpp:1395 reads
    the advertised cell_potential and switches to the shorter end-to-end path
    (0 -> 1 -> 4, 2 hops).
    """

    def _ecef(lat_deg: float, lon_deg: float, radius_km: float = 6971.0) -> tuple[float, float, float]:
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        return (
            radius_km * math.cos(lat) * math.cos(lon),
            radius_km * math.cos(lat) * math.sin(lon),
            radius_km * math.sin(lat),
        )

    cells = ((0.0, 0.0), (0.0, 120.0))
    coords = np.array(
        [
            _ecef(0.0, 0.0),     # sat 0: serves cell 0
            _ecef(0.0, 85.0),    # sat 1: fast 2-hop relay, farther from sat 0
            _ecef(40.0, 0.0),    # sat 2: slow 3-hop first hop, closer to sat 0
            _ecef(60.0, 100.0),  # sat 3: slow 3-hop second hop
            _ecef(0.0, 120.0),   # sat 4: serves cell 1
        ],
        dtype=np.float64,
    )
    ephemeris = EphemerisData(
        dt_s=0.5,
        start_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        satellite_ids=("s0", "s1", "s2", "s3", "s4"),
        ecef_km=np.stack([coords] * 4, axis=0),
        source="synthetic_ddv_asymmetric_fixture",
    )

    def _dist(u: int, v: int) -> float:
        return float(np.linalg.norm(coords[u] - coords[v]))

    topology = TopologyData(
        satellites=5,
        edges=(
            (0, 1, _dist(0, 1)),
            (1, 4, _dist(1, 4)),
            (0, 2, _dist(0, 2)),
            (2, 3, _dist(2, 3)),
            (3, 4, _dist(3, 4)),
        ),
        max_degree=4,
        max_range_km=20_000.0,
    )
    return cells, ephemeris, topology


def test_ddv_routing_uses_advertised_cell_potential_for_route_selection():
    cells, ephemeris, topology = _ddv_asymmetric_inputs()
    # Emit packets after t=0.25s so neighbor D-DV advertisements have converged.
    arrivals = [(0.25 + 0.02 * i, 0, 1, 12_000, i % 2) for i in range(8)]

    def run_ddv(*, enable_ddv: bool) -> dict:
        config = {
            "duration_s": 0.8,
            "seed": 7,
            "routing": "ddv",
            "orbit": {
                "satellites": 5,
                "planes": 1,
                "inclination_deg": 0.0,
                "min_elevation_deg": 0.0,
                "geometry_loss": False,
                "max_isl_intra_km": 20_000.0,
                "max_isl_inter_km": 20_000.0,
            },
            "links": {
                name: {"constant_bps": 120_000_000, "buffer_bits": 480_000}
                for name in ("isl", "uplink", "downlink")
            },
            "control": {
                "enabled": True,
                "enable_ddv": enable_ddv,
                "interval_s": 0.02,
                "ttl_s": 0.5,
                "vis_k": 3,
            },
            "max_hops": 8,
            "packet_pool_capacity": 800,
        }
        summary = _run(
            config,
            arrivals,
            cells=cells,
            ephemeris=ephemeris,
            topology=topology,
        )
        _assert_conservation(summary, arrivals)
        assert summary["ledger"]["packets"][0] == len(arrivals)
        return summary

    enabled = run_ddv(enable_ddv=True)
    disabled = run_ddv(enable_ddv=False)

    # Enabling D-DV switches sat 0 from the deceptive 3-hop path (0->2->3->4) to
    # the 2-hop low-potential path (0->1->4), directly proving routing.cpp:1395
    # selects routes using advertised neighbor cell_potential.
    assert disabled["mean_hops"] - enabled["mean_hops"] == pytest.approx(1.0)
    assert enabled["mean_delay_s"] < disabled["mean_delay_s"] - 0.005


def test_baseline_stack_document_covers_targets_and_source_references():
    document = ROOT / "cpp_core" / "MAIN_BASELINES_STACK.md"
    assert document.is_file()
    text = document.read_text(encoding="utf-8")
    for routing in TARGET_ROUTINGS:
        assert routing in text, f"missing target RoutingKind {routing}"
    for source in (
        "cpp_core/src/routing.cpp",
        "cpp_core/src/kernel.cpp",
        "cpp_core/src/observations.cpp",
        "leo_fast/config.py",
    ):
        assert source in text, f"missing source reference {source}"
    for routing, references in REQUIRED_DOC_REFS.items():
        for reference in references:
            assert reference in text, f"{routing} missing reference {reference}"
    assert "PR `#66`" in text
    assert "feat/baseline-fidelity" in text
