"""Validation and physics contract tests for the calibrated 12-scenario benchmark."""
from __future__ import annotations

import copy
import pytest

from leo_fast import benchmark_v2
from leo_fast.config import validate_config
from leo_fast.scenarios import build_scenario


def test_benchmark_v2_clean12_contract_and_chinese_metadata():
    benchmark_v2.validate()
    all_cases = benchmark_v2.cases()
    meta = benchmark_v2.metadata()
    assert len(all_cases) == 15
    assert sum(1 for m in meta.values() if m["role"] == "main") == 12
    assert sum(1 for m in meta.values() if m["role"] == "ood") == 3
    for cid, m in meta.items():
        assert m["display_name_zh"].strip()
        assert m["regime_zh"].strip()


def test_s9_pairs_per_phase_expands_corridors():
    b2 = build_scenario("S9_hotspot_shift_overflow", scale="tier1_66", seed=7, duration_s=50.0, warmup_s=5.0, load_mbps=100.0, pairs_per_phase=2)
    b4 = build_scenario("S9_hotspot_shift_overflow", scale="tier1_66", seed=7, duration_s=50.0, warmup_s=5.0, load_mbps=200.0, pairs_per_phase=4)
    src_dst_2 = {(r.src_cell, r.dst_cell) for r in b2.arrivals}
    src_dst_4 = {(r.src_cell, r.dst_cell) for r in b4.arrivals}
    assert len(src_dst_4) > len(src_dst_2)


@pytest.mark.parametrize("vis_k", [1, 2], ids=["direct", "relayed"])
def test_extra_aoi_lag_config_validation_and_runtime_effect(vis_k):
    bundle = build_scenario("S1_gravity_corridor", scale="tier1_66", seed=7, duration_s=1.0, warmup_s=0.1, load_mbps=100.0)
    cfg = copy.deepcopy(bundle.config)
    cfg["control"]["extra_aoi_lag_s"] = 0.25
    norm = validate_config(cfg)
    assert norm["control"]["extra_aoi_lag_s"] == pytest.approx(0.25)

    try:
        import _leo_core  # noqa: F401
    except ImportError:
        pytest.skip("native _leo_core not built in this environment")

    from leo_fast.config import load_config
    from leo_fast.runner import create_simulation

    def run_with_lag(lag_s: float):
        c = copy.deepcopy(bundle.config)
        c["routing"] = "shortest_delay"
        c["control"]["vis_k"] = vis_k
        c["control"]["extra_aoi_lag_s"] = lag_s
        b = load_config(c, bind=True)
        sim = create_simulation(b, list(bundle.cells), [r.as_mapping() for r in bundle.arrivals], [])
        sim.run_until(b.normalized["duration_s"])
        return sim.finalize()

    s0 = run_with_lag(0.0)
    s2 = run_with_lag(0.25)
    assert s2["ledger"]["packets"] == s0["ledger"]["packets"]
    base, delayed = s0["control"], s2["control"]
    assert delayed["generated"] == base["generated"] > 0
    assert delayed["max_aoi_s"] >= base["max_aoi_s"] + 0.20 * vis_k

    if vis_k == 1:
        # No relays. Periodic sends share exactly the same link schedule.
        assert delayed["transmissions"] == base["transmissions"] > 0
        assert s2["mean_delay_s"] == pytest.approx(s0["mean_delay_s"], abs=1e-9)
        assert s2["p99_delay_s"] == pytest.approx(s0["p99_delay_s"], abs=1e-9)
        assert s2["mean_propagation_s"] == pytest.approx(s0["mean_propagation_s"], abs=1e-9)
    else:
        # A second hop is enqueued only after first-hop receipt. Delaying receipt
        # pushes some relays beyond the horizon, changing shared ISL service.
        assert 0 < delayed["transmissions"] < base["transmissions"]
        assert 0 < delayed["received"] < base["received"]

    # The set delivered after warmup can change at the time boundaries.
    # Account for serialization using the actual steady cohort in each run.
    bits, = {row.bits for row in bundle.arrivals}
    links = bundle.config["links"]
    assert all(links[k]["rate_model"] == "constant" for k in ("uplink", "downlink", "isl"))
    access = sum(bits / links[k]["constant_bps"] for k in ("uplink", "downlink"))
    for stats in (s0, s2):
        service = access + stats["mean_hops"] * bits / links["isl"]["constant_bps"]
        expected = stats["mean_queue_s"] + stats["mean_propagation_s"] + service
        assert stats["mean_delay_s"] == pytest.approx(expected, abs=1e-9)
