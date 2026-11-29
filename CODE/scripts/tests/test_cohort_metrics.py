import pytest

from CODE.scripts import overnight_m1m2, pigou_study


def _row(pid, bits, emit=0.5, deadline=None):
    return {
        "packet_id": pid,
        "bits": bits,
        "emit_time_s": emit,
        "deadline_at_s": deadline,
        "src_grid_id": "src",
        "dst_grid_id": "dst",
    }


def _service(pid, bits, at):
    return {
        "kind": "service_start",
        "stage": "isl",
        "pid": pid,
        "bits": bits,
        "at": at,
    }


def test_pdr_tx_goodput_and_effective_throughput_without_deadlines():
    rows = [_row(1, 1000), _row(2, 2000), _row(3, 4000)]
    result = {
        "horizon_s": 10.0,
        "deliveries": {1: {"delivered_at": 1.0}, 2: {"delivered_at": 2.0}},
        "fates": {1: "DELIVERED", 2: "DELIVERED", 3: "ISL_QUEUE_OVERFLOW"},
    }
    metrics = pigou_study.compute_cohort_metrics(rows, result)
    assert metrics["pdr"] == pytest.approx(2 / 3)
    assert metrics["tx_goodput"] == pytest.approx(2 / 3)
    assert metrics["first_attempt_pdr"] == pytest.approx(2 / 3)
    assert metrics["delivered_bits"] == 3000
    assert metrics["delivered_bits_per_s"] == pytest.approx(300.0)
    assert metrics["load_amplification"] is None
    assert metrics["load_amplification_reason"].startswith("missing")


def test_deadline_equality_uses_kernel_fate_and_late_delivery_is_not_on_time():
    rows = [
        _row(1, 1000, deadline=2.0),
        _row(2, 2000, deadline=2.0),
        _row(3, 4000, deadline=2.0),
    ]
    result = {
        "horizon_s": 10.0,
        "deliveries": {
            "1": {"delivered_at": 2.0},
            "2": {"delivered_at": 2.0},
            "3": {"delivered_at": 2.1},
        },
        "fates": {
            1: "DELIVERED",
            2: "DATA_DEADLINE_EXPIRED",
            3: "DELIVERED",
        },
    }
    metrics = pigou_study.compute_cohort_metrics(
        rows, result, measurement_window_s=10.0)
    assert metrics["pdr"] == pytest.approx(2 / 3)
    assert metrics["tx_goodput"] == pytest.approx(1 / 3)
    assert metrics["late_delivered_packets"] == 1
    assert metrics["deadline_miss_packets"] == 2
    assert metrics["on_time_delivered_bits_per_s"] == pytest.approx(100.0)
    assert metrics["phase_pdr"]["steady"] == pytest.approx(2 / 3)
    assert metrics["phase_tx_goodput"]["steady"] == pytest.approx(1 / 3)


def test_load_amplification_uses_mixed_bits_retries_failures_and_no_double_retry():
    rows = [_row(1, 1000), _row(2, 2000), _row(3, 4000)]
    result = {
        "horizon_s": 10.0,
        "deliveries": {1: {"delivered_at": 1.0}, 2: {"delivered_at": 2.0}},
        "fates": {1: "DELIVERED", 2: "DELIVERED", 3: "ISL_QUEUE_OVERFLOW"},
        "retry_reinjections": 2,
        "retry_events": [{"pid": 1}, {"pid": 3}],
        "packet_events": [
            _service(1, 1000, 0.6),
            _service(1, 1000, 0.8),
            _service(2, 2000, 1.0),
            _service(3, 4000, 1.2),
            _service(3, 4000, 1.4),
        ],
    }
    nominal = {"hops": 3, "bit_hops": 10_000,
               "covered_packets": 3, "offered_packets": 3,
               "covered_bits": 7000, "offered_bits": 7000}
    metrics = pigou_study.compute_cohort_metrics(
        rows, result, nominal_hops=nominal, measurement_window_s=10.0)
    assert metrics["actual_isl_service_bit_hops"] == 12_000
    assert metrics["nominal_zero_queue_isl_bit_hops"] == 10_000
    assert metrics["load_amplification"] == pytest.approx(1.2)
    assert metrics["actual_isl_service_hops_per_packet"] == pytest.approx(5 / 3)
    assert metrics["retry_injection_rate"] == pytest.approx(2 / 3)
    assert metrics["retry_injection_amplification"] == pytest.approx(5 / 3)
    assert metrics["first_attempt_pdr"] == pytest.approx(1 / 3)
    assert metrics["delivered_isl_bit_hops"] == 4000
    assert metrics["failed_isl_bit_hops"] == 8000
    assert metrics["load_amplification"] != (
        (metrics["retry_injection_amplification"] - 1.0) * 2)


def test_nominal_shortest_reference_accumulates_bit_hops_for_mixed_lengths(monkeypatch):
    from CODE.leo_sim import grid, model, routing

    class _Geometry:
        @staticmethod
        def ground_visible(*_args):
            return True

        @staticmethod
        def slant_range_km(sat, _lat, _lon, _at):
            return float(1 - sat)

        @staticmethod
        def isl_available(*_args):
            return True

    monkeypatch.setattr(model, "Constellation", lambda *_a, **_k: _Geometry())
    monkeypatch.setattr(grid, "grid_center", lambda _cell: (0.0, 0.0))
    monkeypatch.setattr(
        routing, "build_topology",
        lambda *_args, **_kwargs: {0: {"E": 1}, 1: {"W": 0}})
    monkeypatch.setattr(
        routing, "_multi_source_bfs",
        lambda _reverse, _targets: {0: 0, 1: 1})
    cfg = {
        "scenario": {
            "num_satellites": 2, "num_planes": 1, "altitude_km": 550.0,
            "inclination_deg": 53.0, "min_elevation_deg": 10.0,
            "geometry_epoch_s": 0.0, "time_step_s": 0.05,
        },
        "links": {"max_isl_km": 6000.0, "isl_dirs": ["E", "W"]},
        "topology": {"recompute_interval_s": 1.0},
    }
    rows = [_row(1, 1000), _row(2, 3000)]
    nominal = pigou_study._nominal_hops(cfg, rows)
    assert nominal["hops"] == 2
    assert nominal["bit_hops"] == 4000
    assert nominal["covered_bits"] == 4000
    assert nominal["offered_bits"] == 4000


def test_overnight_summary_reuses_shared_p0_fields(monkeypatch):
    rows = [_row(1, 1000), _row(2, 2000)]
    result = {
        "horizon_s": 10.0,
        "deliveries": {1: {"delivered_at": 1.0}, 2: {"delivered_at": 2.0}},
        "fates": {1: "DELIVERED", 2: "DELIVERED"},
        "packet_events": [_service(1, 1000, 0.6), _service(2, 2000, 1.0)],
        "retry_reinjections": 0,
        "retry_events": [],
        "local_forward_adapter": {"diagnostic_calls": 2},
    }
    monkeypatch.setattr(
        pigou_study, "_nominal_hops",
        lambda _env, _rows: {
            "hops": 2, "bit_hops": 3000,
            "covered_packets": 2, "offered_packets": 2,
            "covered_bits": 3000, "offered_bits": 3000,
        })
    env = {
        "demand": {"emission_start_s": 0.0, "emission_end_s": 10.0},
        "scenario": {"duration_s": 10.0},
        "routing": {"policy": "hop"},
    }
    summary = overnight_m1m2.summarize_result(
        result, rows, env, exp="exp1", case_id="c1",
        meta={"policy_name": "hop", "retry": {"enabled": False}})
    assert summary["pdr"] == 1.0
    assert summary["tx_goodput"] == 1.0
    assert summary["load_amplification"] == pytest.approx(1.0)
    assert summary["delivered_bits_per_s"] == pytest.approx(300.0)
    assert summary["retry_injection_rate"] == 0.0
    assert summary["retry_injection_amplification"] == 1.0
