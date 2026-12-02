"""Thin orchestration around the native simulation.

Configuration, cell, trace, and outage validation live in ``leo_fast.config``.
This module binds the native extension and schedules simulation/training calls.
"""
from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import (
    BoundConfig,
    ConfigError,
    convert_arrivals,
    convert_cells,
    convert_outages,
    load_config,
)


def _core():
    try:
        return importlib.import_module("_leo_core")
    except ImportError as exc:
        raise RuntimeError(
            "the native _leo_core extension is required to build a Simulation"
        ) from exc


def create_simulation(
    config: str | Path | Mapping[str, Any] | BoundConfig,
    cells: Any,
    arrivals: Any,
    outages: Any = (),
):
    """Validate external inputs once, then assemble the native simulation."""

    bound = config if isinstance(config, BoundConfig) else load_config(config, bind=True)
    core = _core()
    simulation_class = getattr(core, "Simulation", None)
    if simulation_class is None:
        raise ConfigError("_leo_core is missing required class Simulation")
    converted_cells = convert_cells(cells, core)
    converted_trace = convert_arrivals(arrivals, cell_count=len(converted_cells), core=core)
    converted_outages = convert_outages(
        outages,
        satellites=int(bound.normalized["orbit"]["satellites"]),
        cell_count=len(converted_cells),
        core=core,
    )
    try:
        return simulation_class(
            bound.sim_config,
            converted_cells,
            converted_trace,
            converted_outages,
            bound.routing_kind,
            bound.learning_config,
        )
    except TypeError as exc:
        raise ConfigError(f"cannot construct _leo_core.Simulation: {exc}") from exc


def train_until_done(
    simulation: Any,
    trainer: Any,
    *,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Schedule native readiness, replay sampling, DDQN updates, and weight sync."""

    if type(batch_size) not in (type(None), int) or (
        batch_size is not None and batch_size < 1
    ):
        raise ValueError("batch_size must be None or a positive integer")
    count = trainer.batch_size if batch_size is None else batch_size
    scope = trainer.scope
    mode = trainer.mode
    if mode == "frozen":
        simulation.sync_weights(trainer.export_flat_weights())
        while not simulation.done():
            ready = simulation.run_until_train_ready()
            if not list(ready):
                break
    elif mode == "train":
        simulation.sync_weights(trainer.export_flat_weights())
        while not simulation.done():
            ready = list(simulation.run_until_train_ready())
            if not ready:
                break
            for agent in ready:
                batch = simulation.sample_replay(agent, count)
                trainer.train_step(batch, agent=0 if scope == "shared" else int(agent))
                if scope == "shared":
                    simulation.sync_weights(trainer.export_flat_weights())
                else:
                    simulation.sync_weights(
                        trainer.export_flat_weights([int(agent)]),
                        sat_ids=[int(agent)],
                    )
    else:
        raise RuntimeError("train_until_done requires learning.mode=train or frozen")
    return simulation.finalize()


class TrainingRunner:
    """Small composable wrapper used by notebooks and end-to-end tests."""

    def __init__(self, config, cells, arrivals, outages=(), *, device: str = "cpu"):
        from .trainer import PyTorchDDQNTrainer

        self.simulation = create_simulation(config, cells, arrivals, outages)
        self.trainer = PyTorchDDQNTrainer(config, device=device)

    def run(self, *, batch_size: int | None = None) -> dict[str, Any]:
        return train_until_done(self.simulation, self.trainer, batch_size=batch_size)


__all__ = [
    "TrainingRunner",
    "convert_arrivals",
    "convert_cells",
    "convert_outages",
    "create_simulation",
    "train_until_done",
]
