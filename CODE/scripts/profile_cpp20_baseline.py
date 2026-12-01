"""Capture a bounded cProfile of the unchanged leo_sim CLI."""
import argparse
import cProfile
import json
import os
from pathlib import Path
import resource
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1", TF_NUM_INTRAOP_THREADS="1",
        TF_NUM_INTEROP_THREADS="1", OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    args.out.mkdir()
    argv = ["run", "--config", args.config, "--out", str(args.out / "simulation")]
    profile = cProfile.Profile()

    def run():
        from CODE.leo_sim.__main__ import main as run_cli

        return run_cli(argv)

    start = time.perf_counter()
    status = None
    try:
        status = profile.runcall(run)
        return status
    finally:
        elapsed = time.perf_counter() - start
        profile.dump_stats(str(args.out / "baseline.pstats"))
        timing = {
            "profiled_cli_wall_s": elapsed,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cli_exit_code": status,
            "python": sys.version,
        }
        (args.out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
