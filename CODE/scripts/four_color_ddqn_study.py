#!/usr/bin/env python3
"""Four-colour-region vanilla DDQN pilot.

The study deliberately stays small and literal: the repository's built-in
shared TensorFlow DDQN, a one-hop observation contract, three sequential
training environment seeds, and three unseen paired SP/DDQN test seeds.

The four endpoint regions receive display colours in the generated SVG.  The
colours are *not* policy inputs: the learner receives the platform's ordinary
local numeric observation.  This avoids conflating a visualization choice with
an algorithmic contribution.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CODE.leo_sim import batch, config as config_mod, grid, kernel, receipt as receipt_mod

DEFAULT_PROFILE = "CODE/leo_sim/profiles/t1_four_color_vanilla_ddqn.yaml"
DEFAULT_MODEL_SEED = 2111
DEFAULT_TEST_SEEDS = (101, 102, 103)
DEFAULT_ROUNDS = 3

REGION_STYLE = {
    "pacific_hub": {"label": "Pacific", "color": "#2F80ED"},
    "europe_hub": {"label": "Europe", "color": "#27AE60"},
    "north_america_hub": {"label": "North America", "color": "#F2994A"},
    "south_america_hub": {"label": "South America", "color": "#EB5757"},
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _nearest_rank(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    index = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[index]


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else 0.0 if values else None


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def _region_ids(resolved: dict) -> dict[str, str]:
    endpoints = resolved["config"]["endpoints"]
    out = {}
    for site in endpoints["sites"]:
        fine = grid.grid_id(
            float(site["lat"]), float(site["lon"]), deg=endpoints["grid_deg"])
        aggregate = grid.aggregate_id(fine, agg_deg=endpoints["aggregation_deg"])
        out[str(aggregate)] = str(site["name"])
    return out


def _summarize(rows: list[dict], result: dict, resolved: dict) -> dict[str, Any]:
    by_pid = {int(row["packet_id"]): row for row in rows}
    region_by_grid = _region_ids(resolved)
    deliveries = result["deliveries"]
    latencies: list[float] = []
    delivered_bits = 0
    hops: list[float] = []
    per_region: dict[str, dict[str, Any]] = {
        site["name"]: {
            "label": REGION_STYLE.get(site["name"], {}).get("label", site["name"]),
            "color": REGION_STYLE.get(site["name"], {}).get("color", "#777777"),
            "offered_packets": 0,
            "delivered_packets": 0,
            "latencies_s": [],
            "hops": [],
        }
        for site in resolved["config"]["endpoints"]["sites"]
    }
    other = {
        "label": "Other",
        "color": "#777777",
        "offered_packets": 0,
        "delivered_packets": 0,
        "latencies_s": [],
        "hops": [],
    }
    for row in rows:
        region = region_by_grid.get(str(row["src_grid_id"]))
        bucket = per_region.get(region, other) if region is not None else other
        bucket["offered_packets"] += 1
    for pid, delivery in deliveries.items():
        row = by_pid[int(pid)]
        latency = float(delivery["delivered_at"]) - float(row["emit_time_s"])
        path_hops = max(0, len(delivery.get("path") or ()) - 1)
        latencies.append(latency)
        hops.append(float(path_hops))
        delivered_bits += int(row["bits"])
        region = region_by_grid.get(str(row["src_grid_id"]))
        bucket = per_region.get(region, other) if region is not None else other
        bucket["delivered_packets"] += 1
        bucket["latencies_s"].append(latency)
        bucket["hops"].append(float(path_hops))

    def finish(bucket: dict[str, Any]) -> dict[str, Any]:
        offered = int(bucket["offered_packets"])
        delivered = int(bucket["delivered_packets"])
        lat = list(bucket.pop("latencies_s", []))
        h = list(bucket.pop("hops", []))
        bucket.update({
            "pdr": delivered / offered if offered else None,
            "mean_latency_s": _mean(lat),
            "p99_latency_s": _nearest_rank(lat, 0.99),
            "mean_path_hops": _mean(h),
        })
        return bucket

    regions = {name: finish(value) for name, value in per_region.items()}
    if other["offered_packets"]:
        regions["other"] = finish(other)

    horizon_s = float(resolved["config"]["scenario"]["duration_s"])
    offered_packets = len(rows)
    delivered_packets = len(deliveries)
    return {
        "offered_packets": offered_packets,
        "delivered_packets": delivered_packets,
        "pdr": delivered_packets / offered_packets if offered_packets else None,
        "mean_latency_s": _mean(latencies),
        "p99_latency_s": _nearest_rank(latencies, 0.99),
        "mean_path_hops": _mean(hops),
        "goodput_mbps": delivered_bits / max(horizon_s, 1e-12) / 1_000_000.0,
        "fate_counts": dict(result["fate_counts"]),
        "regions": regions,
        "learning": result.get("learning") or {"algorithm": "none"},
        "natural_end": bool(result["natural_end"]),
        "conservation_ok": bool(
            result["totals"]["offered_bits"]
            == result["totals"]["delivered_bits"]
            + result["totals"]["terminal_loss_bits"]
            + result["totals"]["in_system_bits_at_stop"]),
    }


def _resolve(base: dict, overrides: dict[str, Any]) -> dict[str, Any]:
    return config_mod.resolve_config(base, overrides=overrides)


def _run_cell(
    out_dir: Path,
    resolved: dict[str, Any],
    rows: list[dict],
    trace_bytes: bytes,
    manifest: dict,
    *,
    learning_out_dir: Path | None,
) -> dict[str, Any]:
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=False)
    result = kernel.run_simulation(
        resolved, rows, learning_out_dir=learning_out_dir)
    rcp = receipt_mod.write_run(
        str(out_dir), resolved, trace_bytes, manifest, result, rows)
    errors = receipt_mod.verify_receipt_dir(str(out_dir))
    return {
        "result": result,
        "receipt": rcp,
        "receipt_errors": errors,
        "summary": _summarize(rows, result, resolved),
    }


def _train_round(
    root: Path,
    base: dict[str, Any],
    *,
    round_no: int,
    model_seed: int,
    previous_checkpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    out_dir = root / "train" / f"round_{round_no}"
    scenario_seed = model_seed * 10 + round_no
    learning_override: dict[str, Any] = {
        "algorithm": "ddqn",
        "mode": "train",
        "seed": model_seed,
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "checkpoint_metadata_sha256": None,
        "fixed_inference": False,
        "resume_path": None,
        "resume_sha256": None,
    }
    if previous_checkpoint is not None:
        learning_override.update({
            "resume_path": previous_checkpoint["resume_path"],
            "resume_sha256": previous_checkpoint["resume_sha256"],
        })
    resolved = _resolve(base, {
        "scenario": {"seed": scenario_seed},
        "routing": {"learning_enabled": True},
        "learning": learning_override,
        "outputs": {"out_dir": str(out_dir)},
    })
    manifest, trace_bytes, rows = batch.compile_run_trace(resolved, str(out_dir))
    cell = _run_cell(
        out_dir, resolved, rows, trace_bytes, manifest,
        learning_out_dir=out_dir / "learning" / "ddqn",
    )
    if cell["receipt_errors"]:
        raise RuntimeError(f"round {round_no} receipt failed: {cell['receipt_errors']}")
    metadata_path = out_dir / "learning" / "ddqn" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint_path = out_dir / "learning" / "ddqn" / "online.keras"
    resume_path = out_dir / "learning" / "ddqn" / "resume"
    summary = {
        "round": round_no,
        "scenario_seed": scenario_seed,
        "model_seed": model_seed,
        "cell_dir": out_dir.relative_to(root).as_posix(),
        "metrics": cell["summary"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "metadata_path": str(metadata_path),
        "metadata_sha256": _sha256(metadata_path),
        "resume_path": str(resume_path),
        "resume_sha256": str(metadata["resume_sha256"]),
        "train_steps": int(metadata.get("train_steps") or 0),
        "transitions": int(metadata.get("transitions") or 0),
        "decisions": int(metadata.get("decisions") or 0),
        "last_loss": metadata.get("last_loss"),
    }
    _json_write(out_dir / "study-cell.json", summary)
    return summary


def _test_seed(
    root: Path,
    base: dict[str, Any],
    *,
    seed: int,
    model_seed: int,
    trained: dict[str, Any],
) -> list[dict[str, Any]]:
    seed_root = root / "test" / f"seed_{seed}"
    baseline_dir = seed_root / "sp"
    baseline = _resolve(base, {
        "scenario": {"seed": seed},
        "routing": {"learning_enabled": False},
        "learning": {
            "algorithm": "none",
            "mode": "train",
            "seed": None,
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "checkpoint_metadata_sha256": None,
            "fixed_inference": False,
            "resume_path": None,
            "resume_sha256": None,
        },
        "outputs": {"out_dir": str(baseline_dir)},
    })
    manifest, trace_bytes, rows = batch.compile_run_trace(baseline, str(baseline_dir))
    sp_cell = _run_cell(
        baseline_dir, baseline, rows, trace_bytes, manifest, learning_out_dir=None)
    if sp_cell["receipt_errors"]:
        raise RuntimeError(f"SP seed {seed} receipt failed: {sp_cell['receipt_errors']}")

    ddqn_dir = seed_root / "ddqn"
    ddqn = _resolve(base, {
        "scenario": {"seed": seed},
        "routing": {"learning_enabled": True},
        "learning": {
            "algorithm": "ddqn",
            "mode": "eval",
            "seed": model_seed,
            "checkpoint_path": trained["checkpoint_path"],
            "checkpoint_sha256": trained["checkpoint_sha256"],
            "checkpoint_metadata_sha256": trained["metadata_sha256"],
            "fixed_inference": False,
            "resume_path": None,
            "resume_sha256": None,
        },
        "outputs": {"out_dir": str(ddqn_dir)},
    })
    ddqn_cell = _run_cell(
        ddqn_dir, ddqn, rows, trace_bytes, manifest, learning_out_dir=None)
    if ddqn_cell["receipt_errors"]:
        raise RuntimeError(f"DDQN seed {seed} receipt failed: {ddqn_cell['receipt_errors']}")
    if sp_cell["receipt"]["trace_sha256"] != ddqn_cell["receipt"]["trace_sha256"]:
        raise RuntimeError(f"seed {seed}: paired traces differ")

    records: list[dict[str, Any]] = []
    for policy, cell in (("SP", sp_cell), ("DDQN", ddqn_cell)):
        summary = cell["summary"]
        for region, stats in summary["regions"].items():
            records.append({
                "policy": policy,
                "seed": seed,
                "region": region,
                "region_label": stats["label"],
                "color": stats["color"],
                "offered_packets": stats["offered_packets"],
                "delivered_packets": stats["delivered_packets"],
                "pdr": stats["pdr"],
                "mean_latency_s": stats["mean_latency_s"],
                "p99_latency_s": stats["p99_latency_s"],
                "mean_path_hops": stats["mean_path_hops"],
                "trace_sha256": cell["receipt"]["trace_sha256"],
            })
        records.append({
            "policy": policy,
            "seed": seed,
            "region": "__overall__",
            "region_label": "Whole network",
            "color": "#172033",
            "offered_packets": summary["offered_packets"],
            "delivered_packets": summary["delivered_packets"],
            "pdr": summary["pdr"],
            "mean_latency_s": summary["mean_latency_s"],
            "p99_latency_s": summary["p99_latency_s"],
            "mean_path_hops": summary["mean_path_hops"],
            "trace_sha256": cell["receipt"]["trace_sha256"],
        })
    _json_write(seed_root / "paired-summary.json", {
        "seed": seed,
        "trace_sha256": sp_cell["receipt"]["trace_sha256"],
        "sp": sp_cell["summary"],
        "ddqn": ddqn_cell["summary"],
    })
    return records


def _paired_deltas(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(r["policy"], r["seed"], r["region"]): r for r in records}
    out = []
    for key, sp in sorted(lookup.items()):
        policy, seed, region = key
        if policy != "SP":
            continue
        ddqn = lookup.get(("DDQN", seed, region))
        if ddqn is None:
            continue
        out.append({
            "seed": seed,
            "region": region,
            "region_label": sp["region_label"],
            "color": sp["color"],
            "pdr_delta_pp": (
                None if sp["pdr"] is None or ddqn["pdr"] is None
                else (ddqn["pdr"] - sp["pdr"]) * 100.0
            ),
            "p99_delta_ms": (
                None if sp["p99_latency_s"] is None or ddqn["p99_latency_s"] is None
                else (ddqn["p99_latency_s"] - sp["p99_latency_s"]) * 1000.0
            ),
            "hops_delta": (
                None if sp["mean_path_hops"] is None or ddqn["mean_path_hops"] is None
                else ddqn["mean_path_hops"] - sp["mean_path_hops"]
            ),
        })
    return out


def _aggregate(records: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    rows = [r for r in records if r["policy"] == policy]
    overall_rows = [r for r in rows if r["region"] == "__overall__"]
    by_region: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["region"] == "__overall__":
            continue
        by_region.setdefault(row["region"], []).append(row)
    result: dict[str, Any] = {
        "overall": {
            "pdr": _mean([r["pdr"] for r in overall_rows if r["pdr"] is not None]),
            "pdr_std": _std([r["pdr"] for r in overall_rows if r["pdr"] is not None]),
            "p99_latency_s": _mean([
                r["p99_latency_s"] for r in overall_rows
                if r["p99_latency_s"] is not None]),
            "mean_path_hops": _mean([
                r["mean_path_hops"] for r in overall_rows
                if r["mean_path_hops"] is not None]),
        },
        "regions": {},
    }
    for region, region_rows in sorted(by_region.items()):
        result["regions"][region] = {
            "label": region_rows[0]["region_label"],
            "color": region_rows[0]["color"],
            "pdr": _mean([r["pdr"] for r in region_rows if r["pdr"] is not None]),
            "p99_latency_s": _mean([
                r["p99_latency_s"] for r in region_rows
                if r["p99_latency_s"] is not None]),
            "mean_path_hops": _mean([
                r["mean_path_hops"] for r in region_rows
                if r["mean_path_hops"] is not None]),
        }
    return result


def _svg(summary: dict[str, Any], deltas: list[dict[str, Any]]) -> str:
    width = 1440
    card_w = 318
    gap = 24
    left = 45
    top = 180
    height = 790
    mean_delta = {}
    for region in REGION_STYLE:
        vals = [d for d in deltas if d["region"] == region]
        pdr = [d["pdr_delta_pp"] for d in vals if d["pdr_delta_pp"] is not None]
        p99 = [d["p99_delta_ms"] for d in vals if d["p99_delta_ms"] is not None]
        hops = [d["hops_delta"] for d in vals if d["hops_delta"] is not None]
        mean_delta[region] = {
            "pdr": _mean(pdr),
            "p99": _mean(p99),
            "hops": _mean(hops),
        }

    def fmt_pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 100:.1f}%"

    def fmt_ms(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 1000:.1f} ms"

    def fmt_num(value: float | None, suffix: str = "") -> str:
        return "n/a" if value is None else f"{value:.2f}{suffix}"

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="790" '
        'viewBox="0 0 1440 790">',
        '<rect width="1440" height="790" fill="#F7F8FA"/>',
        '<text x="45" y="58" font-family="Arial, sans-serif" font-size="30" '
        'font-weight="700" fill="#172033">Four-color-region vanilla DDQN pilot</text>',
        '<text x="45" y="91" font-family="Arial, sans-serif" font-size="16" '
        'fill="#596579">Built-in one-hop Double-DQN · 3 training seeds · '
        '3 paired unseen test seeds · development evidence only</text>',
        '<rect x="45" y="112" width="1350" height="42" rx="10" fill="#FFF4D6"/>',
        '<text x="62" y="139" font-family="Arial, sans-serif" font-size="15" '
        'fill="#705100">Not a convergence or formal-run claim. Color identifies '
        'the source region; the learner never receives RGB pixels.</text>',
    ]
    region_order = ["pacific_hub", "europe_hub", "north_america_hub", "south_america_hub"]
    for index, region in enumerate(region_order):
        sp = summary["SP"]["regions"][region]
        ddqn = summary["DDQN"]["regions"][region]
        delta = mean_delta[region]
        x = left + index * (card_w + gap)
        color = REGION_STYLE[region]["color"]
        label = REGION_STYLE[region]["label"]
        parts.extend([
            f'<rect x="{x}" y="{top}" width="{card_w}" height="360" rx="18" fill="#FFFFFF" '
            'stroke="#E2E7EF"/>',
            f'<rect x="{x}" y="{top}" width="{card_w}" height="66" rx="18" fill="{color}"/>',
            f'<rect x="{x}" y="{top + 40}" width="{card_w}" height="26" fill="{color}"/>',
            f'<text x="{x + 22}" y="{top + 42}" font-family="Arial, sans-serif" '
            f'font-size="23" font-weight="700" fill="#FFFFFF">{label}</text>',
            f'<text x="{x + 22}" y="{top + 97}" font-family="Arial, sans-serif" '
            f'font-size="14" font-weight="700" fill="#5B6678">SHORTEST HOP</text>',
            f'<text x="{x + 22}" y="{top + 127}" font-family="Arial, sans-serif" '
            f'font-size="19" fill="#172033">PDR {fmt_pct(sp["pdr"])}</text>',
            f'<text x="{x + 22}" y="{top + 154}" font-family="Arial, sans-serif" '
            f'font-size="19" fill="#172033">p99 {fmt_ms(sp["p99_latency_s"])}</text>',
            f'<text x="{x + 22}" y="{top + 181}" font-family="Arial, sans-serif" '
            f'font-size="19" fill="#172033">path {fmt_num(sp["mean_path_hops"], " hops")}</text>',
            f'<rect x="{x + 14}" y="{top + 205}" width="{card_w - 28}" height="124" '
            'rx="12" fill="#F2F5F9"/>',
            f'<text x="{x + 22}" y="{top + 232}" font-family="Arial, sans-serif" '
            f'font-size="14" font-weight="700" fill="#5B6678">VANILLA DDQN</text>',
            f'<text x="{x + 22}" y="{top + 262}" font-family="Arial, sans-serif" '
            f'font-size="19" fill="#172033">PDR {fmt_pct(ddqn["pdr"])}</text>',
            f'<text x="{x + 22}" y="{top + 289}" font-family="Arial, sans-serif" '
            f'font-size="19" fill="#172033">p99 {fmt_ms(ddqn["p99_latency_s"])}</text>',
            f'<text x="{x + 22}" y="{top + 316}" font-family="Arial, sans-serif" '
            f'font-size="19" fill="#172033">path {fmt_num(ddqn["mean_path_hops"], " hops")}</text>',
            f'<text x="{x + 22}" y="{top + 344}" font-family="Arial, sans-serif" '
            f'font-size="14" fill="#596579">ΔPDR {fmt_num(delta["pdr"], " pp")} · '
            f'Δp99 {fmt_num(delta["p99"], " ms")} · '
            f'Δhops {fmt_num(delta["hops"])}</text>',
        ])

    sp_all = summary["SP"]["overall"]
    ddqn_all = summary["DDQN"]["overall"]
    parts.extend([
        '<rect x="45" y="570" width="1350" height="150" rx="18" fill="#FFFFFF" '
        'stroke="#E2E7EF"/>',
        '<text x="70" y="604" font-family="Arial, sans-serif" font-size="18" '
        'font-weight="700" fill="#172033">Whole-network mean across paired test seeds</text>',
        '<text x="70" y="641" font-family="Arial, sans-serif" font-size="17" '
        f'fill="#172033">Shortest hop: PDR {fmt_pct(sp_all["pdr"])} · '
        f'p99 {fmt_ms(sp_all["p99_latency_s"])} · '
        f'path {fmt_num(sp_all["mean_path_hops"], " hops")}</text>',
        '<text x="70" y="675" font-family="Arial, sans-serif" font-size="17" '
        f'fill="#172033">Vanilla DDQN: PDR {fmt_pct(ddqn_all["pdr"])} · '
        f'p99 {fmt_ms(ddqn_all["p99_latency_s"])} · '
        f'path {fmt_num(ddqn_all["mean_path_hops"], " hops")}</text>',
        '<text x="70" y="704" font-family="Arial, sans-serif" font-size="14" '
        'fill="#6B7585">Read the paired per-seed CSV before drawing any conclusion; '
        'this card is a pilot summary, not a statistical result.</text>',
        '</svg>',
    ])
    return "\n".join(parts) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(out: Path, *, profile: str, rounds: int, model_seed: int,
        test_seeds: tuple[int, ...]) -> dict[str, Any]:
    if out.exists() and (out.is_symlink() or not out.is_dir() or any(out.iterdir())):
        raise ValueError("output must be a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)
    profile_path = Path(profile)
    if not profile_path.is_absolute():
        profile_path = REPO_ROOT / profile_path
    base = config_mod.load_config_file(str(profile_path))["config"]
    expected = set(REGION_STYLE)
    observed = {site["name"] for site in base["endpoints"]["sites"]}
    if observed != expected:
        raise ValueError(
            f"profile regions must be exactly {sorted(expected)}, got {sorted(observed)}")

    train_rows = []
    prior = None
    for round_no in range(1, rounds + 1):
        prior = _train_round(
            out, base, round_no=round_no,
            model_seed=model_seed, previous_checkpoint=prior)
        train_rows.append(prior)
        print(json.dumps({
            "stage": "train", "round": round_no,
            "scenario_seed": prior["scenario_seed"],
            "train_steps": prior["train_steps"],
            "transitions": prior["transitions"],
            "last_loss": prior["last_loss"],
        }, sort_keys=True), flush=True)

    records: list[dict[str, Any]] = []
    for seed in test_seeds:
        seed_rows = _test_seed(
            out, base, seed=seed, model_seed=model_seed, trained=prior)
        records.extend(seed_rows)
        print(json.dumps({
            "stage": "test", "seed": seed,
            "paired_rows": len(seed_rows),
        }, sort_keys=True), flush=True)

    deltas = _paired_deltas(records)
    summary = {
        "schema": "leo-four-color-vanilla-ddqn-pilot/v1",
        "status": "PILOT_COMPLETE",
        "claim_boundary": (
            "Development evidence only. No convergence, formal-run, deployment, "
            "or paper-level performance claim."),
        "profile": str(profile_path.resolve()),
        "profile_sha256": _sha256(profile_path),
        "model_seed": model_seed,
        "test_seeds": list(test_seeds),
        "training_rounds": rounds,
        "training": train_rows,
        "SP": _aggregate(records, "SP"),
        "DDQN": _aggregate(records, "DDQN"),
        "paired_deltas": deltas,
    }
    _json_write(out / "study-summary.json", summary)
    _write_csv(
        out / "region-summary.csv",
        records,
        ["policy", "seed", "region", "region_label", "color", "offered_packets",
         "delivered_packets", "pdr", "mean_latency_s", "p99_latency_s",
         "mean_path_hops", "trace_sha256"],
    )
    _write_csv(
        out / "paired-deltas.csv",
        deltas,
        ["seed", "region", "region_label", "color", "pdr_delta_pp",
         "p99_delta_ms", "hops_delta"],
    )
    _write_csv(
        out / "training.csv",
        train_rows,
        ["round", "scenario_seed", "model_seed", "train_steps", "transitions",
         "decisions", "last_loss", "checkpoint_sha256", "metadata_sha256",
         "resume_sha256"],
    )
    (out / "region-comparison.svg").write_text(_svg(summary, deltas), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--rounds", default=DEFAULT_ROUNDS, type=int)
    parser.add_argument("--model-seed", default=DEFAULT_MODEL_SEED, type=int)
    parser.add_argument(
        "--test-seeds", default=",".join(map(str, DEFAULT_TEST_SEEDS)))
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    test_seeds = tuple(int(x) for x in args.test_seeds.split(",") if x.strip())
    if not test_seeds:
        parser.error("--test-seeds must contain at least one integer")
    summary = run(
        args.out.resolve(), profile=args.profile, rounds=args.rounds,
        model_seed=args.model_seed, test_seeds=test_seeds)
    print(json.dumps({
        "status": summary["status"],
        "out": str(args.out.resolve()),
        "svg": str((args.out / "region-comparison.svg").resolve()),
        "SP_overall": summary["SP"]["overall"],
        "DDQN_overall": summary["DDQN"]["overall"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
