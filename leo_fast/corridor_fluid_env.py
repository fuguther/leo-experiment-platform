"""Python helper for constructing the Stage 1B C++20 1 ms calibrated fluid simulator."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import BoundConfig, ConfigError, convert_arrivals, convert_cells, convert_outages, load_config
from .evaluation_inputs import Packed
from .runner import _core, _native_optional


def create_fluid_simulation(
    config: str | Path | Mapping[str, Any] | BoundConfig,
    cells: Any,
    arrivals: Any,
    outages: Any = (),
    *,
    ephemeris: Any = None,
    topology: Any = None,
    step_ms: float = 1.0,
) -> Any:
    """Validate inputs identically to create_simulation and construct _leo_core.CorridorFluidSim."""
    bound = config if isinstance(config, BoundConfig) else load_config(config, bind=True)
    if bound.normalized["routing"] != "wide_corridor" or bound.corridor_config is None:
        raise ConfigError("create_fluid_simulation requires routing='wide_corridor'")
    core = _core()
    fluid_cls = getattr(core, "CorridorFluidSim", None)
    if fluid_cls is None:
        raise ConfigError("_leo_core is missing CorridorFluidSim")
    converted_cells = convert_cells(cells, core)
    converted_trace = convert_arrivals(
        arrivals.native_rows() if isinstance(arrivals, Packed) else arrivals,
        cell_count=len(converted_cells),
        core=core,
    )
    converted_outages = convert_outages(
        outages,
        satellites=int(bound.normalized["orbit"]["satellites"]),
        cell_count=len(converted_cells),
        core=core,
    )
    native_eph = _native_optional(ephemeris, core, "EphemerisTable", "ephemeris")
    native_topo = _native_optional(topology, core, "Topology", "topology")
    return fluid_cls(
        bound.sim_config,
        converted_cells,
        converted_trace,
        converted_outages,
        ephemeris=native_eph,
        topology=native_topo,
        corridor=bound.corridor_config,
        step_ms=float(step_ms),
    )
