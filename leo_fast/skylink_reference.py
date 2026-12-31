"""Direct SkyLink oracle for small, deterministic numerical tapes only.

Run the original classes in a separate interpreter. The interpreter needs the
actual upstream imports (including NumPy). No source checkout is needed to
import this module or use the independent equations in skylink_contextual.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections import deque
from pathlib import Path
from unittest.mock import patch

UPSTREAM_SHA = "4ad8d69d5091d1b634dadfbdfcf07139eb3a7362"
DEFAULT_ROOT = "/tmp/leo_ext_repos/19_skylink"


def upstream_root() -> Path:
    return Path(os.environ.get("SKYLINK_UPSTREAM_ROOT", DEFAULT_ROOT)).expanduser().resolve()


def parity_required() -> bool:
    return os.environ.get("REQUIRE_UPSTREAM_PARITY") == "1" or "SKYLINK_ORACLE_PYTHON" in os.environ


def _verify_checkout(root: Path) -> None:
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=root, text=True
        ).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise RuntimeError(f"expected a Git checkout at {root}")
    sha = git("rev-parse", "HEAD")
    if sha != UPSTREAM_SHA:
        raise RuntimeError(f"expected SkyLink {UPSTREAM_SHA}, found {sha}")
    changes = git("status", "--porcelain", "--untracked-files=all", "--", "src")
    if changes:
        raise RuntimeError(f"dirty SkyLink source tree at {root}\n{changes}")


def run_upstream(scenarios: list[list[dict]], physical: list[dict]) -> dict:
    """Replay independent scenarios, preserving tiles across rounds within each.

    Each round supplies XYZ positions, generated rates, per-satellite links
    (target, stored throughput, sampled capacity), and ground core capacities.
    The first round may seed (source, target, context, mean, count) tiles.
    ISL samples must be unambiguous by sender and distance. Physical probes
    instead use original capacity methods with fixed normal draws.
    """
    root = upstream_root()
    _verify_checkout(root)
    python = os.environ.get("SKYLINK_ORACLE_PYTHON", sys.executable)
    process = subprocess.run(
        [python, "-I", "-B", str(Path(__file__).resolve())],
        cwd=root,
        check=False,
        input=json.dumps([scenarios, physical], allow_nan=False),
        text=True,
        capture_output=True,
        timeout=60,
    )
    if process.returncode:
        raise RuntimeError(f"SkyLink oracle failed ({python}, {root})\n{process.stderr}")
    return json.loads(process.stdout)


def _install_capacities(sat, satellites, links):
    isl, gsl = {}, {}
    sat.ISL_connections = []
    sat.GSL_connections = []
    sat.outgoing_throughputs = {}
    for target, outgoing, capacity in links:
        sat.outgoing_throughputs[target] = outgoing
        if target < len(satellites):
            sat.ISL_connections.append(target)
            distance = sat.state.distance_to(satellites[target].state)
            if isl.setdefault(distance, capacity) != capacity:
                raise ValueError("ambiguous ISL sample")
        else:
            sat.GSL_connections.append(target)
            if isinstance(capacity, (list, tuple)):
                it = iter(capacity)
                gsl[target] = lambda _it=it, _t=target: next(_it)
            else:
                gsl[target] = lambda _c=capacity: _c
    sat.isl_capacity = isl.__getitem__
    sat.gsl_capacity = lambda gs, satellites: gsl[gs.id]()


def _round(strategy, manager, tape):
    satellites = manager.satellites
    stations = manager.groundstations
    nodes = satellites + stations
    for node, xyz in zip(nodes, tape["positions"], strict=True):
        node.state_update(*xyz)
    for sat, rate, links in zip(satellites, tape["generated"], tape["links"], strict=True):
        sat.generation_rate = rate
        _install_capacities(sat, satellites, links)
    for gs, capacity in zip(stations, tape["core"], strict=True):
        gs.outgoing_throughput = capacity

    # set_targets discards numeric priorities after sorting. Observe that sort
    # without computing the UCB a second time or changing the ordering.
    scores = []

    def record_sort(values, **kwargs):
        ranked = sorted(values, **kwargs)
        scores.append(["-inf" if value == -math.inf else value for _, value in ranked])
        return ranked

    with patch.object(sys.modules[type(strategy).__module__], "sorted", record_sort, create=True):
        strategy.set_targets(satellites, stations, None)
    visits = []

    class ObservedQueue(deque):
        def popleft(self):
            node = super().popleft()
            visits.append(node)
            return node

    with patch.object(sys.modules[type(manager).__module__], "deque", ObservedQueue):
        manager.set_rewards()
    strategy.learn(satellites, stations, None)
    return {
        "visits": visits,
        "order": [sat.target_ids for sat in satellites],
        "scores": scores,
        "tiles": sorted(
            (sat.id, target, context, mean, count)
            for sat in satellites
            for target, tiles in strategy.tiles[sat].items()
            for context, (mean, count) in tiles.items()
        ),
        "outgoing": [list(node.outgoing_streams.items()) for node in nodes],
        "buffers": [node.buffer_level for node in nodes],
        "rewards": [[s.drop_rate, s.delay, s.cost] for s in satellites],
    }


def _main():
    import numpy as np

    root = Path.cwd()
    sys.path.insert(0, str(root))
    from src.groundstation import Groundstation
    from src.paketmanager import PaketManager
    from src.satellite import Satellite
    from src.state import State
    from src.strategies.ucb.tile_coded_ucb import TileCodedUCB

    for cls in (TileCodedUCB, PaketManager, Satellite, Groundstation, State):
        module = sys.modules[cls.__module__]
        expected = root.joinpath(*cls.__module__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError(f"unexpected upstream import {module.__file__}")

    np.random.seed(0)
    scenarios, physical = json.load(sys.stdin)
    results = []
    for rounds in scenarios:
        n = len(rounds[0]["generated"])
        satellites = [Satellite(i) for i in range(n)]
        stations = [Groundstation(n + i) for i in range(len(rounds[0]["core"]))]
        manager = PaketManager(satellites, stations)
        strategy = TileCodedUCB(["distance"], 5e5, 2)
        if "initial_tiles" in rounds[0]:
            strategy.tiles = {sat: {} for sat in satellites}
            for source, target, context, mean, count in rounds[0]["initial_tiles"]:
                tiles = strategy.tiles[satellites[source]].setdefault(target, {})
                tiles[tuple(context)] = [mean, count]
        results.append([_round(strategy, manager, tape) for tape in rounds])

    capacities = []
    for probe in physical:
        sat, gs = Satellite(0), Groundstation(1)
        sat.failed_isl, sat.failed_gsl, gs.failed = probe["failures"]
        sat.state = State(*probe["sat"], 1, 2, 3)
        gs.state = State(*probe["gs"], 4, 5, 6)
        sat.atmospheric_attenuation = np.array([probe["attenuation"]], dtype=float)
        with patch.object(np.random, "normal", side_effect=probe["draws"]) as normal:
            gsl = sat.gsl_capacity(gs, [sat])
            if normal.call_count != 2:
                raise RuntimeError("unexpected GSL draw count")
        capacities.append([sat.isl_capacity(probe["distance"]), gsl])
    json.dump({"scenarios": results, "physical": capacities}, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    _main()
