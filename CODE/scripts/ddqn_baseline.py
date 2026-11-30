"""Run the four retained baseline arms on the native T1 simulator.

The retained study surface is deliberately small:

* ``SP``  - deterministic hop routing with no learner;
* ``B2``  - the queue-aware time-alignment policy;
* ``B4``  - canonical DDQN with the ``neighbor_1hop`` observation;
* ``B5``  - the same DDQN learner with the ``GAT`` graph observation.

No other learning algorithm is accepted.  Physical deadlines and retry are
forbidden, and the scenario is the calibrated 66-satellite, 6-plane, 780 km,
36 s, 2.4 Mbit ISL, 131072 bit workload used by the retained baseline study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ALGORITHMS = ("SP", "B2", "B4", "B5")
LEARNERS = frozenset({"B4", "B5"})
CONTRACTS = {"B4": "neighbor_1hop", "B5": "GAT"}
SCENE = "pressure_corridor_switch_fast_mid"
LOAD = "overload"
DURATION_S = 36.0
ISL_BUFFER_BITS = 2_400_000
PACKET_BITS = 131_072
CONTROL_INTERVAL_S = 0.05


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _set_threads(threads: int) -> None:
    if threads < 1:
        raise ValueError("threads must be >= 1")
    for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS"):
        os.environ[name] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def _release_run_root() -> Path:
    tmpdir = os.environ.get("TMPDIR")
    if not tmpdir:
        raise ValueError("TMPDIR is required outside an explicit --output-dir")
    root = Path(tmpdir).resolve().parent
    if not (root / "run-manifest.json").is_file():
        raise ValueError("expected a T1 release-run directory")
    return root


def _input(name: str) -> Path | None:
    value = os.environ.get("T1_INPUT_" + name.upper().replace(".", "_").replace("-", "_"))
    return None if not value else Path(value)


def _build_config(output: Path, *, algorithm: str, seed: int,
                  train_seed: int, mode: str, threads: int,
                  checkpoint: Path | None, metadata: Path | None) -> dict[str, Any]:
    from CODE.leo_sim import config as leo_config
    from CODE.scripts import stale_state_scenarios

    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    if mode not in {"train", "eval"}:
        raise ValueError("mode must be train or eval")
    if mode == "eval" and algorithm in LEARNERS and checkpoint is None:
        raise ValueError(f"{algorithm} eval requires a checkpoint")
    if mode == "train" and algorithm not in LEARNERS:
        raise ValueError(f"{algorithm} is a non-learning baseline; use eval mode")
    if checkpoint is not None and metadata is None:
        raise ValueError("checkpoint requires sibling metadata")
    if checkpoint is not None and metadata != checkpoint.with_name("metadata.json"):
        raise ValueError("checkpoint metadata must be the sibling metadata.json")

    scenario = stale_state_scenarios.build(
        output / "traffic", seed=int(seed), scene=SCENE, load=LOAD)
    raw = scenario["config"]
    raw["scenario"]["name"] = f"ddqn-baseline-{algorithm.lower()}-s{seed}"
    raw["outputs"]["out_dir"] = str(output / "sim")
    raw["demand"]["deadline_s"] = None
    raw["demand"]["research_deadline_s"] = None
    raw["demand"].pop("retry", None)
    raw["demand"]["packet_bits"] = PACKET_BITS
    raw["routing"].update(
        policy="hop", max_hops=64, ephemeris_egress_fallback=True,
        learning_enabled=algorithm in LEARNERS,
    )
    raw["control_plane"].update(
        enabled=True, vis_k=1, advertise_interval_s=CONTROL_INTERVAL_S,
        advertisement_protocol_version=2,
    )
    raw["execution"].update(
        decision_observation_mode="refresh", compute_delay_s=0.0,
        compute_servers_per_satellite=0,
    )
    raw["links"]["isl_queue_bits"] = ISL_BUFFER_BITS
    raw["time_alignment"].update(
        enabled=(algorithm == "B2"),
        arm="candidate",
        predictor="hold_last",
        state_source="advertised",
        queue_weight=4.0,
        execution_mode="per_packet",
    )
    if algorithm in LEARNERS:
        raw["routing"]["contract"] = CONTRACTS[algorithm]
        raw["learning"].update(
            algorithm="ddqn", seed=int(train_seed), obs_hops=1,
            include_last_hop=True, replay_size=50_000,
            warmup_steps=128, batch_size=32, train_every_steps=32,
            lr=0.001, clip_norm=10.0, gamma=1.0, reward="queue",
            epsilon_start=0.35 if mode == "train" else 0.0,
            epsilon_end=0.02 if mode == "train" else 0.0,
            epsilon_decay_s=15.0, target_update_interval=500,
        )
        if checkpoint is not None:
            raw["learning"].update(
                mode="eval", checkpoint_path=str(checkpoint),
                checkpoint_sha256=_sha(checkpoint),
                checkpoint_metadata_sha256=_sha(metadata),
                fixed_inference=True,
            )
        else:
            raw["learning"]["mode"] = "train"
    else:
        raw["learning"].update(algorithm="none", mode="train")

    resolved = leo_config.resolve_config(raw)
    env = resolved["config"]
    if env["scenario"]["num_satellites"] != 66 or env["scenario"]["num_planes"] != 6:
        raise ValueError("baseline must use 66 satellites and 6 planes")
    if float(env["scenario"]["altitude_km"]) != 780.0:
        raise ValueError("baseline must use 780 km altitude")
    if float(env["scenario"]["duration_s"]) != DURATION_S:
        raise ValueError("baseline must use a 36 s simulation")
    if int(env["links"]["isl_queue_bits"]) != ISL_BUFFER_BITS:
        raise ValueError("baseline must use a 2.4 Mbit ISL buffer")
    if int(env["demand"]["packet_bits"]) != PACKET_BITS:
        raise ValueError("baseline must use 131072 bit packets")
    if float(env["control_plane"]["advertise_interval_s"]) != CONTROL_INTERVAL_S:
        raise ValueError("baseline must use a 50 ms advertisement interval")
    if env["demand"].get("deadline_s") is not None \
            or env["demand"].get("research_deadline_s") is not None:
        raise ValueError("baseline must disable physical and research deadlines")
    if "retry" in env["demand"] and env["demand"]["retry"] is not None:
        raise ValueError("baseline must disable retry")
    return resolved


def run(*, output_dir: Path, algorithm: str, seed: int, train_seed: int,
        mode: str, threads: int, checkpoint: Path | None = None,
        metadata: Path | None = None) -> dict[str, Any]:
    _set_threads(threads)
    from CODE.leo_sim import kernel, receipt
    from CODE.leo_sim.batch import compile_run_trace

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    resolved = _build_config(
        output_dir, algorithm=algorithm, seed=seed, train_seed=train_seed,
        mode=mode, threads=threads, checkpoint=checkpoint, metadata=metadata)
    sim = output_dir / "sim"
    sim.mkdir()
    manifest, trace_bytes, rows = compile_run_trace(resolved, str(sim))
    learner_dir = sim / "ddqn" if algorithm in LEARNERS else None
    result = kernel.run_simulation(
        resolved, rows, learning_out_dir=learner_dir)
    rcp = receipt.write_run(
        str(sim), resolved, trace_bytes, manifest, result, rows)
    errors = receipt.verify_receipt_dir(str(sim))
    if errors or not rcp["natural_end"] or not rcp["conservation_ok"]:
        raise RuntimeError(
            f"baseline receipt failed: {errors or rcp.get('error') or rcp}")

    learning = result.get("learning") or {}
    checkpoint_path = metadata_path = checkpoint_sha = None
    if algorithm in LEARNERS:
        checkpoint_path = sim / "ddqn" / "online.keras"
        metadata_path = sim / "ddqn" / "metadata.json"
        if not checkpoint_path.is_file() or not metadata_path.is_file():
            raise RuntimeError(f"{algorithm} did not produce a checkpoint")
        checkpoint_sha = _sha(checkpoint_path)
    fate = rcp["fate_counts"]
    offered = int((rcp.get("totals") or {}).get("offered_bits", 0))
    delivered = int(fate.get("DELIVERED", 0))
    summary = {
        "schema": "leo-ddqn-baseline-cell/v1",
        "algorithm": algorithm,
        "contract": CONTRACTS.get(algorithm, "native_policy"),
        "mode": mode,
        "environment_seed": int(seed),
        "train_seed": int(train_seed),
        "scenario": SCENE,
        "load": LOAD,
        "physical_contract": {
            "num_satellites": int(resolved["config"]["scenario"]["num_satellites"]),
            "num_planes": int(resolved["config"]["scenario"]["num_planes"]),
            "altitude_km": float(resolved["config"]["scenario"]["altitude_km"]),
            "duration_s": float(resolved["config"]["scenario"]["duration_s"]),
            "packet_bits": int(resolved["config"]["demand"]["packet_bits"]),
            "isl_queue_bits": int(resolved["config"]["links"]["isl_queue_bits"]),
            "advertise_interval_s": float(
                resolved["config"]["control_plane"]["advertise_interval_s"]),
            "deadline_s": resolved["config"]["demand"].get("deadline_s"),
            "research_deadline_s": resolved["config"]["demand"].get(
                "research_deadline_s"),
            "retry": resolved["config"]["demand"].get("retry"),
        },
        "receipt_sha256": _sha(sim / "receipt.json"),
        "trace_sha256": _sha(sim / "trace.csv"),
        "natural_end": bool(rcp["natural_end"]),
        "conservation_ok": bool(rcp["conservation_ok"]),
        "fate_counts": fate,
        "offered_packets": len(rows),
        "offered_bits": offered,
        "delivered_packets": delivered,
        "delivery_ratio": delivered / len(rows) if rows else None,
        "control_bits": int(((result.get("control") or {}).get("totals") or {}).get(
            "offered_bits", 0)),
        "learning": learning,
        "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "metadata": None if metadata_path is None else str(metadata_path),
        "performance_claim_eligible": False,
        "claim_boundary": (
            "single-cell baseline smoke/diagnostic; not a formal run, convergence "
            "result, or multi-seed performance comparison"),
    }
    _json_write(output_dir / "summary.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--mode", choices=("train", "eval"), required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    checkpoint = _input("online.keras")
    metadata = _input("metadata.json")
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = _release_run_root() / "baseline" / f"{args.algorithm}-{args.mode}"
    summary = run(
        output_dir=output_dir, algorithm=args.algorithm, seed=args.seed,
        train_seed=args.train_seed, mode=args.mode, threads=args.threads,
        checkpoint=checkpoint, metadata=metadata)
    print(json.dumps({
        "algorithm": summary["algorithm"],
        "mode": summary["mode"],
        "delivery_ratio": summary["delivery_ratio"],
        "receipt_sha256": summary["receipt_sha256"],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "summary": str(output_dir / "summary.json"),
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
