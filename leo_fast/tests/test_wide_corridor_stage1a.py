"""Fast-CI end-to-end tests for Stage 1A wide_corridor routing, feedback, repair, and legacy parity."""
from __future__ import annotations

import copy
import pytest

from leo_fast.config import ConfigError, validate_config
from leo_fast.corridor_candidates import corridor_candidates
from leo_fast.runner import create_simulation


def run_simulation(cfg: dict, cells, arrivals, outages=()) -> dict:
    sim = create_simulation(cfg, cells, arrivals, outages)
    sim.run_until(float(cfg["duration_s"]))
    return sim.finalize()


def _base_ring_config(*, routing: str = "wide_corridor", corridor: dict | None = None) -> dict:
    cfg = {
        "duration_s": 0.6,
        "warmup_s": 0.0,
        "seed": 7,
        "max_hops": 64,
        "packet_pool_capacity": 64,
        "routing": routing,
        "orbit": {
            "satellites": 6,
            "planes": 1,
            "inclination_deg": 0.0,
            "geometry_loss": False,
            "min_elevation_deg": 0.0,
            "max_isl_intra_km": 20000.0,
            "max_isl_inter_km": 20000.0,
        },
        "links": {
            "isl": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
            "uplink": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
            "downlink": {"constant_bps": 100e6, "buffer_bits": 1_000_000},
        },
        "control": {"enabled": False},
    }
    if corridor is not None:
        cfg["corridor"] = corridor
    return cfg


def test_corridor_config_validation():
    c = validate_config(_base_ring_config(corridor={"policy": "C0", "k": 8}))
    assert c["routing"] == "wide_corridor"
    assert c["corridor"]["policy"] == "C0"
    assert c["corridor"]["feedback_enabled"] is True
    assert c["corridor"]["repair_enabled"] is True

    c_local = validate_config(_base_ring_config(corridor={"policy": "C0-local"}))
    assert c_local["corridor"]["feedback_enabled"] is False
    assert c_local["corridor"]["repair_enabled"] is True

    c_nofrr = validate_config(_base_ring_config(corridor={"policy": "C0-noFRR"}))
    assert c_nofrr["corridor"]["feedback_enabled"] is True
    assert c_nofrr["corridor"]["repair_enabled"] is False

    # Reject corridor block when routing != wide_corridor
    with pytest.raises(ConfigError):
        validate_config(_base_ring_config(routing="ddv", corridor={"policy": "C0"}))

    # Reject O1-path with empty schedule
    with pytest.raises(ConfigError):
        validate_config(_base_ring_config(corridor={"policy": "O1-path", "schedule": []}))

    # Reject C0 with non-empty schedule
    with pytest.raises(ConfigError):
        validate_config(_base_ring_config(corridor={
            "policy": "C0",
            "schedule": [{"start_s": 0.0, "source_cell": 0, "destination_cell": 1, "flow_id": 1, "path": [0, 1]}],
        }))

    # Reject non-simple (looping) scheduled path
    with pytest.raises(ConfigError):
        validate_config(_base_ring_config(corridor={
            "policy": "O1-path",
            "schedule": [{"start_s": 0.0, "source_cell": 0, "destination_cell": 1, "flow_id": 1, "path": [0, 1, 0, 2]}],
        }))

    # Reject O1-shaped without rate_bps
    with pytest.raises(ConfigError):
        validate_config(_base_ring_config(corridor={
            "policy": "O1-shaped",
            "schedule": [{"start_s": 0.0, "source_cell": 0, "destination_cell": 1, "flow_id": 1, "path": [0, 1]}],
        }))


def test_python_corridor_candidates_and_o1_c0_h_e2e():
    cells = [{"lat_deg": 0.0, "lon_deg": 0.0}, {"lat_deg": 0.0, "lon_deg": 180.0}]
    base = _base_ring_config(corridor={"policy": "C0", "k": 4})
    cands = corridor_candidates(base, cells, 0, 1, 0.0)
    assert len(cands) >= 2
    assert all(p[0] == 0 and len(set(p)) == len(p) and len(p) - 1 <= 64 for p in cands)
    # 0-hop direct delivery when destination is colocated with source
    cands_zero = corridor_candidates(base, cells, 0, 0, 0.0)
    assert [0] in cands_zero

    arrivals = [
        {"emit_time_s": 0.01 + 0.02 * i, "src_cell": 0, "dst_cell": 1, "bits": 12000, "flow_id": 7}
        for i in range(10)
    ]

    # C0 end-to-end: 0 NN calls, 0 revisits, real 256-bit header + ECN feedback billing
    s_c0 = run_simulation(base, cells, arrivals)
    assert s_c0["steady_delivery_rate"] == pytest.approx(1.0)
    assert s_c0["decisions"] == 0
    assert s_c0["corridor_revisit_packets"] == 0
    assert s_c0["corridor_header_bits"] == 10 * (len(cands[0]) - 1) * 256
    assert s_c0["corridor_feedback_received"] >= 1
    assert s_c0["corridor_feedback_bits"] > 0

    # H (uniform hash) & C0-local
    s_h = run_simulation(_base_ring_config(corridor={"policy": "H", "k": 4}), cells, arrivals)
    assert s_h["steady_delivery_rate"] == pytest.approx(1.0)
    assert s_h["corridor_feedback_received"] == 0

    # O1-path using candidate from public pool
    chosen = cands[0]
    cfg_o1 = _base_ring_config(corridor={
        "policy": "O1-path",
        "k": 4,
        "schedule": [{"start_s": 0.0, "source_cell": 0, "destination_cell": 1, "flow_id": 7, "path": chosen}],
    })
    s_o1 = run_simulation(cfg_o1, cells, arrivals)
    assert s_o1["steady_delivery_rate"] == pytest.approx(1.0)
    assert s_o1["corridor_revisit_packets"] == 0

    # O1-shaped rate-limits below offered rate (offered = 12000 / 0.02 = 600 kbps; cap = 120 kbps)
    cfg_shaped = _base_ring_config(corridor={
        "policy": "O1-shaped",
        "k": 4,
        "schedule": [{"start_s": 0.0, "source_cell": 0, "destination_cell": 1, "flow_id": 7, "path": chosen, "rate_bps": 120_000.0}],
    })
    s_shaped = run_simulation(cfg_shaped, cells, arrivals)
    assert s_shaped["corridor_shaped_drops"] > 0
    assert s_shaped["steady_delivery_rate"] < 1.0


def test_corridor_outage_repair_vs_nofrr_and_legacy_bit_identity():
    cells = [{"lat_deg": 0.0, "lon_deg": 0.0}, {"lat_deg": 0.0, "lon_deg": 180.0}]
    arrivals = [
        {"emit_time_s": 0.01 + 0.02 * i, "src_cell": 0, "dst_cell": 1, "bits": 12000, "flow_id": 3}
        for i in range(6)
    ]
    # Break sat 1 on ring [0..5]: path 0->1->2->3 fails at hop 0, repair detours 0->5->4->3!
    outages = [{"kind": "node", "target_id": 1, "t_start": 0.0, "t_end": 0.6, "rate_scale": 0.0}]
    cfg_c0 = _base_ring_config(corridor={"policy": "C0", "k": 4})
    cfg_nofrr = _base_ring_config(corridor={"policy": "C0-noFRR", "k": 4})
    s_c0 = run_simulation(cfg_c0, cells, arrivals, outages)
    s_nofrr = run_simulation(cfg_nofrr, cells, arrivals, outages)
    assert s_c0["steady_delivery_rate"] == pytest.approx(1.0)
    assert s_c0["corridor_revisit_packets"] == 0
    assert s_c0["corridor_repairs"] >= 1
    assert s_nofrr["corridor_repair_drops"] >= 1
    assert s_nofrr["steady_delivery_rate"] < s_c0["steady_delivery_rate"]

    # Legacy bit-identity when routing=ddv_selective_escape (no corridor keys emitted, deterministic)
    cfg_s = _base_ring_config(routing="ddv_selective_escape")
    cfg_s["control"] = {"enabled": True, "enable_ddv": True, "local_telemetry_mode": "snapshot"}
    s1 = run_simulation(copy.deepcopy(cfg_s), cells, arrivals, outages)
    s2 = run_simulation(copy.deepcopy(cfg_s), cells, arrivals, outages)
    assert not any(k.startswith("corridor_") for k in s1)
    assert s1["steady_delivery_rate"] == s2["steady_delivery_rate"]
    assert s1["events"] == s2["events"]
    assert s1["mean_delay_s"] == s2["mean_delay_s"]
