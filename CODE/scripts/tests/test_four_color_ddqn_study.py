from pathlib import Path

from CODE.leo_sim import config, grid
from CODE.scripts import four_color_ddqn_study as study


def _resolved():
    path = Path(study.__file__).resolve().parents[2] / study.DEFAULT_PROFILE
    return config.load_config_file(str(path))


def test_profile_has_exact_four_colored_regions():
    resolved = _resolved()
    names = {site["name"] for site in resolved["config"]["endpoints"]["sites"]}
    assert names == set(study.REGION_STYLE)
    assert resolved["config"]["learning"]["algorithm"] == "ddqn"
    assert resolved["config"]["routing"]["contract"] == "neighbor_1hop"


def test_region_summary_uses_source_region_and_nearest_rank_p99():
    resolved = _resolved()
    endpoints = resolved["config"]["endpoints"]
    def aggregate(name):
        site = next(site for site in endpoints["sites"] if site["name"] == name)
        fine = grid.grid_id(site["lat"], site["lon"], deg=endpoints["grid_deg"])
        return grid.aggregate_id(fine, agg_deg=endpoints["aggregation_deg"])
    pacific = aggregate("pacific_hub")
    europe = aggregate("europe_hub")
    rows = [
        {"packet_id": 1, "emit_time_s": 1.0, "src_grid_id": pacific,
         "dst_grid_id": europe, "bits": 10},
        {"packet_id": 2, "emit_time_s": 1.0, "src_grid_id": pacific,
         "dst_grid_id": europe, "bits": 10},
        {"packet_id": 3, "emit_time_s": 1.0, "src_grid_id": europe,
         "dst_grid_id": pacific, "bits": 10},
    ]
    result = {
        "deliveries": {
            1: {"delivered_at": 1.05, "path": [0, 1]},
            2: {"delivered_at": 1.15, "path": [0, 1, 2]},
        },
        "fate_counts": {"DELIVERED": 2, "ISL_QUEUE_OVERFLOW": 1},
        "learning": {"algorithm": "ddqn"},
        "natural_end": True,
        "totals": {
            "offered_bits": 30,
            "delivered_bits": 20,
            "terminal_loss_bits": 10,
            "in_system_bits_at_stop": 0,
        },
    }
    summary = study._summarize(rows, result, resolved)
    assert summary["offered_packets"] == 3
    assert summary["delivered_packets"] == 2
    assert summary["pdr"] == 2 / 3
    assert abs(summary["p99_latency_s"] - 0.15) < 1e-12
    assert summary["mean_path_hops"] == 1.5
    assert summary["conservation_ok"] is True
    pacific = summary["regions"]["pacific_hub"]
    assert pacific["offered_packets"] == 2
    assert pacific["delivered_packets"] == 2
    assert pacific["pdr"] == 1.0
    europe = summary["regions"]["europe_hub"]
    assert europe["pdr"] == 0.0


def test_aggregate_and_svg_keep_overall_out_of_region_cards():
    def record(policy, seed, region, pdr, p99, hops=3.0):
        return {
            "policy": policy, "seed": seed, "region": region,
            "region_label": study.REGION_STYLE.get(region, {}).get("label", region),
            "color": study.REGION_STYLE.get(region, {}).get("color", "#000"),
            "offered_packets": 10, "delivered_packets": int(pdr * 10),
            "pdr": pdr, "mean_latency_s": p99, "p99_latency_s": p99,
            "mean_path_hops": hops,
        }
    records = []
    for policy, factor in (("SP", 1.0), ("DDQN", 1.1)):
        for seed in (101, 102):
            for region in study.REGION_STYLE:
                records.append(record(policy, seed, region, 0.5 * factor, 0.04))
            records.append(record(policy, seed, "__overall__", 0.52 * factor, 0.05))
    summary = {
        "SP": study._aggregate(records, "SP"),
        "DDQN": study._aggregate(records, "DDQN"),
    }
    assert summary["SP"]["overall"]["pdr"] == 0.52
    assert set(summary["SP"]["regions"]) == set(study.REGION_STYLE)
    deltas = study._paired_deltas(records)
    svg = study._svg(summary, deltas)
    assert "Four-color-region vanilla DDQN pilot" in svg
    assert "Whole network" not in svg
    for style in study.REGION_STYLE.values():
        assert style["label"] in svg
