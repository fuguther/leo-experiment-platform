"""Run one G4 v1 diagnostic process against the archived Phase 0 input."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter


TRACE_SHA256 = "76c464480e9fb1ea87d3327a8f0fce22559eca62a60830c97282b7bb139e0223"
PACKETS = 20_018
BITS = 240_216_000
HORIZON = 60.0


def load_inputs(config_path, trace_path):
    from CODE.leo_sim.config import load_config_file
    from CODE.leo_sim.trace import load_trace

    resolved = load_config_file(str(config_path))
    cfg = resolved["config"]
    scenario = cfg["scenario"]
    if (scenario["duration_s"], scenario["num_satellites"], scenario["seed"]) != (HORIZON, 66, 7):
        raise ValueError("expected the 66-satellite Phase 0 contract at seed 7")
    trace_bytes = trace_path.read_bytes()
    if hashlib.sha256(trace_bytes).hexdigest() != TRACE_SHA256:
        raise ValueError("unexpected Phase 0 trace SHA-256")
    rows = load_trace(str(trace_path), horizon_s=HORIZON, max_packets=PACKETS)
    if len(rows) != PACKETS or sum(row["bits"] for row in rows) != BITS:
        raise ValueError("wrong Phase 0 packet or bit cohort")
    if any(row["deadline_at_s"] is not None or row["research_deadline_at_s"] is not None
           for row in rows):
        raise ValueError("v1 requires a trace with no per-packet deadlines")
    return resolved, rows


def old_arm(resolved, rows):
    from CODE.leo_sim.kernel import Kernel

    kernel = Kernel(resolved, rows)
    return kernel.run


def native_arm(resolved, rows):
    import _leo_core
    import torch
    from CODE.leo_sim.grid import grid_center
    from leo_fast.runner import TrainingRunner

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = resolved["config"]
    scenario, access, links = (cfg[key] for key in ("scenario", "access", "links"))
    control, routing, learning = (cfg[key] for key in ("control_plane", "routing", "learning"))
    config = {
        "duration_s": HORIZON,
        "seed": scenario["seed"],
        "max_hops": routing["max_hops"],
        "max_processed_events": cfg["execution"]["max_events"],
        "packet_pool_capacity": cfg["execution"]["max_packets"],
        "routing": "learned",
        "orbit": {
            "satellites": scenario["num_satellites"],
            "planes": scenario["num_planes"],
            "altitude_km": scenario["altitude_km"],
            "inclination_deg": scenario["inclination_deg"],
            "min_elevation_deg": scenario["min_elevation_deg"],
            "geometry_loss": links["geometry_loss"],
        },
        "links": {
            "isl": {"constant_bps": links["isl_rate_mbps"] * 1e6,
                    "buffer_bits": links["isl_queue_bits"]},
            **{name: {"constant_bps": access[f"{name}_rate_mbps"] * 1e6,
                      "buffer_bits": access[f"{name}_queue_bits"]}
               for name in ("uplink", "downlink")},
        },
        "control": {
            "enabled": control["enabled"],
            "interval_s": control["advertise_interval_s"],
            "ttl_s": control["ttl_s"],
            "vis_k": control["vis_k"],
            "packet_bits": control["packet_bits"],
        },
        "learning": {
            "mode": learning["mode"],
            "model": {
                "scope": learning["agent_scope"],
                "observation": {"flat_mean": "flat_mean", "GAT": "gat"}[routing["contract"]],
            },
            "replay_capacity_per_agent": learning["replay_size"],
            "batch_size": learning["batch_size"],
            "train_every": learning["train_every_steps"],
            "epsilon_start": learning["epsilon_start"],
            "epsilon_end": learning["epsilon_end"],
            "epsilon_decay_s": learning["epsilon_decay_s"],
        },
    }
    pairs = [(row["src_grid_id"], row["dst_grid_id"]) for row in rows]
    cell_ids = {cell: i for i, cell in enumerate(sorted({cell for pair in pairs for cell in pair}))}
    flow_ids = {pair: i for i, pair in enumerate(sorted(set(pairs)))}
    cells = [grid_center(cell) for cell in cell_ids]
    arrivals = [
        (row["emit_time_s"], cell_ids[src], cell_ids[dst], row["bits"], flow_ids[src, dst])
        for row, (src, dst) in zip(rows, pairs, strict=True)
    ]
    runner = TrainingRunner(config, cells, arrivals, device="cpu")
    return runner.run, int(_leo_core.Fate.delivered), int(_leo_core.Fate.in_system_at_stop)


def aggregate_old(result):
    if not result["natural_end"]:
        raise RuntimeError(result["error"])
    totals = result["totals"]
    counts = result["fate_counts"]
    offered = len(result["fates"])
    delivered = counts["DELIVERED"]
    in_system = counts["IN_SYSTEM_AT_STOP"]
    return {
        "end_s": result["stop_time_s"],
        "events": result["events_processed"],
        "decisions": result["mechanism_counters"]["learning_decisions"],
        "transitions": result["mechanism_counters"]["learning_transitions"],
        "updates": result["mechanism_counters"]["learning_train_steps"],
        "packets": [offered, delivered, sum(counts.values()) - delivered - in_system, in_system],
        "bits": [totals[key] for key in ("offered_bits", "delivered_bits",
                                        "terminal_loss_bits", "in_system_bits_at_stop")],
    }


def aggregate_native(result, delivered, in_system):
    ledger = result["ledger"]
    summary = {key: result[key] for key in ("end_s", "events", "decisions", "transitions")}
    summary["updates"] = result["training_batches"]
    for key in ("packets", "bits"):
        fates = ledger[key]
        summary[key] = [ledger[f"emitted_{key}"], fates[delivered],
                        sum(fates) - fates[delivered] - fates[in_system], fates[in_system]]
    return summary


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("old", "native"))
    parser.add_argument("scope", choices=("core", "aggregate"))
    parser.add_argument("config", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if os.environ.get("T1_SIM_CALL_LEDGER"):
        raise RuntimeError("the G4 diagnostic requires the call ledger to be disabled")
    resolved, rows = load_inputs(args.config, args.trace)
    if args.arm == "old":
        run = old_arm(resolved, rows)
        core_start = perf_counter()
        result = run()
        core_elapsed = perf_counter() - core_start
        summary = aggregate_old(result)
    else:
        run, delivered, in_system = native_arm(resolved, rows)
        core_start = perf_counter()
        result = run()
        core_elapsed = perf_counter() - core_start
        summary = aggregate_native(result, delivered, in_system)
    summary["packet_conservation_gap"] = summary["packets"][0] - sum(summary["packets"][1:])
    summary["bit_conservation_gap"] = summary["bits"][0] - sum(summary["bits"][1:])
    if (summary["end_s"], summary["packets"][0], summary["bits"][0],
        summary["packet_conservation_gap"], summary["bit_conservation_gap"]) != (
            HORIZON, PACKETS, BITS, 0, 0):
        raise RuntimeError(f"incorrect horizon or fate accounting: {summary}")
    summary["trace_sha256"] = TRACE_SHA256
    if args.scope == "aggregate":
        payload = (json.dumps(summary, sort_keys=True, allow_nan=False) + "\n").encode()
        with (args.directory / "summary.json").open("xb") as output:
            output.write(payload)
        elapsed = perf_counter() - start
        size = len(payload)
    else:
        elapsed = core_elapsed
        size = 0
    timing = {
        **summary, "arm": args.arm, "scope": args.scope, "wall_s": elapsed,
        "wall_s_per_10000_events": elapsed * 10_000 / summary["events"],
        "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "output_bytes": size, "python": sys.version.split()[0],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
    }
    with (args.directory / "timing.json").open("x") as output:
        json.dump(timing, output, sort_keys=True, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
