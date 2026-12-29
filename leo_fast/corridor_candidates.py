"""Public geometry interface shared with the Stage 1A packet executor.

Use a wide_corridor config without a schedule to generate the oracle pool.
Each O1 schedule row contains start_s, source_cell, destination_cell, flow_id,
path (satellite IDs including ingress and exit), and, for O1-shaped, rate_bps.
Rows persist until replaced for that ingress/flow. A missing assignment is
unserved demand. The shaped bucket holds at least one packet or 50 ms of tokens.
"""
from __future__ import annotations

from .config import bind_config, convert_cells
from .runner import _native_optional


def corridor_candidates(config, cells, source_sat: int, destination_cell: int, at_s: float,
                        *, ephemeris=None, topology=None) -> list[list[int]]:
    """Return up to k simple paths. An empty pool means unreachable geometry."""
    import _leo_core as core

    bound = bind_config(config)
    if bound.normalized["routing"] != "wide_corridor":
        raise ValueError("corridor_candidates requires routing=wide_corridor")
    if type(destination_cell) is not int or not 0 <= destination_cell < len(cells):
        raise ValueError("destination_cell is out of range")
    options = bound.normalized["corridor"]
    return core.corridor_candidates(
        bound.sim_config.orbit, convert_cells(cells, core)[destination_cell], source_sat, at_s,
        options["k"], options["edge_penalty"], options["node_penalty"], bound.sim_config.max_hops,
        _native_optional(ephemeris, core, "EphemerisTable", "ephemeris"),
        _native_optional(topology, core, "Topology", "topology"),
    )
