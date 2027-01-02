"""Thin orchestration around the native simulation.

Configuration, cell, trace, and outage validation live in ``leo_fast.config``.
This module binds the frozen native M2.5 extension and schedules simulation,
training, metrics, checkpoints, and deterministic seed-series execution.
"""
from __future__ import annotations

import copy
import importlib
import inspect
import multiprocessing
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .evaluation_inputs import Packed, stage
from .config import (
    BoundConfig,
    ConfigError,
    convert_arrivals,
    convert_cells,
    convert_outages,
    load_config,
)


def _device_kind(device: Any) -> str:
    value = str(device)
    if value == "cpu":
        return "cpu"
    if value == "cuda" or value.startswith("cuda:"):
        return "cuda"
    raise ValueError("device must explicitly select CPU or CUDA")


def _core():
    try:
        return importlib.import_module("_leo_core")
    except ImportError as exc:
        raise RuntimeError(
            "the native _leo_core extension is required to build a Simulation"
        ) from exc


def _as_bound(config: str | Path | Mapping[str, Any] | BoundConfig) -> BoundConfig:
    return config if isinstance(config, BoundConfig) else load_config(config, bind=True)


def _call_to_native(adapter: Callable[..., Any], core: Any) -> Any:
    """Call an explicit to_native adapter without masking its internal errors."""

    try:
        signature = inspect.signature(adapter)
    except (TypeError, ValueError):
        return adapter(core)
    try:
        signature.bind(core)
    except TypeError:
        try:
            signature.bind()
        except TypeError as exc:
            raise ConfigError("to_native adapter must accept zero or one argument") from exc
        return adapter()
    return adapter(core)


def _native_optional(value: Any, core: Any, class_name: str, label: str) -> Any | None:
    if value is None:
        return None
    native_type = getattr(core, class_name, None)
    if native_type is None:
        raise ConfigError(f"_leo_core is missing required class {class_name}")
    if isinstance(value, native_type):
        return value
    adapter = getattr(value, "to_native", None)
    if not callable(adapter):
        raise ConfigError(
            f"{label} must be a bound _leo_core.{class_name} or provide to_native()"
        )
    try:
        native = _call_to_native(adapter, core)
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"cannot bind {label}: {exc}") from exc
    if not isinstance(native, native_type):
        raise ConfigError(
            f"{label}.to_native() returned {type(native).__name__}, "
            f"expected _leo_core.{class_name}"
        )
    return native


def create_simulation(
    config: str | Path | Mapping[str, Any] | BoundConfig,
    cells: Any,
    arrivals: Any,
    outages: Any = (),
    *,
    ephemeris: Any = None,
    topology: Any = None,
    flow_classes: tuple[Sequence[int], Sequence[int]] | None = None,
    strict_paper: bool = False,
):
    """Validate external inputs once, then assemble the native simulation.

    When ``strict_paper=True``, the incoming mapping is first validated through
    :func:`leo_fast.paper_contract.validate_strict_paper_config` and converted
    with ``strict_paper_mode=True`` so C++ kernel guards execute on every run.
    """

    if strict_paper:
        from .paper_contract import to_sim_config, validate_strict_paper_config

        if isinstance(config, BoundConfig):
            raise ConfigError("strict_paper=True requires a raw paper config mapping")
        if not isinstance(config, Mapping):
            raise ConfigError("strict_paper=True requires a raw paper config mapping")
        paper_cfg = validate_strict_paper_config(dict(config))
        config = to_sim_config(paper_cfg)
    bound = _as_bound(config)
    core = _core()
    simulation_class = getattr(core, "Simulation", None)
    if simulation_class is None:
        raise ConfigError("_leo_core is missing required class Simulation")
    converted_cells = convert_cells(cells, core)
    with stage("native_trace"):
        converted_trace = convert_arrivals(
            arrivals.native_rows() if isinstance(arrivals, Packed) else arrivals,
            cell_count=len(converted_cells), core=core,
        )
    converted_outages = convert_outages(
        outages,
        satellites=int(bound.normalized["orbit"]["satellites"]),
        cell_count=len(converted_cells),
        core=core,
    )
    native_ephemeris = _native_optional(ephemeris, core, "EphemerisTable", "ephemeris")
    native_topology = _native_optional(topology, core, "Topology", "topology")
    corridor_config = getattr(bound, "corridor_config", None)
    try:
        with stage("native_init"):
            if native_ephemeris is None and native_topology is None and corridor_config is None:
                simulation = simulation_class(
                    bound.sim_config,
                    converted_cells,
                    converted_trace,
                    converted_outages,
                    bound.routing_kind,
                    bound.learning_config,
                )
            elif corridor_config is None:
                simulation = simulation_class(
                    bound.sim_config,
                    converted_cells,
                    converted_trace,
                    converted_outages,
                    bound.routing_kind,
                    bound.learning_config,
                    ephemeris=native_ephemeris,
                    topology=native_topology,
                )
            else:
                simulation = simulation_class(
                    bound.sim_config,
                    converted_cells,
                    converted_trace,
                    converted_outages,
                    bound.routing_kind,
                    bound.learning_config,
                    ephemeris=native_ephemeris,
                    topology=native_topology,
                    corridor=corridor_config,
                )
        if flow_classes is not None:
            simulation.set_flow_classes(*flow_classes)
        return simulation
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"cannot construct _leo_core.Simulation: {exc}") from exc


def _materialize_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, Mapping):
            result[key] = _materialize_metrics(value)
        elif hasattr(value, "detach") and callable(value.detach):
            detached = value.detach().cpu()
            result[key] = (
                detached.item()
                if hasattr(detached, "item") and detached.numel() == 1
                else detached
            )
        elif hasattr(value, "item") and callable(value.item):
            result[key] = value.item()
        else:
            result[key] = copy.deepcopy(value)
    return result


def _first_metric(metrics: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in metrics:
            return metrics[name]
    return default


def _trainer_steps(trainer: Any, fallback: int) -> int:
    counts = getattr(trainer, "train_counts", None)
    if counts is not None:
        try:
            return int(sum(counts))
        except (TypeError, ValueError):
            pass
    return int(fallback)


def _checkpoint_stats() -> dict[str, Any]:
    return {
        "saved": False,
        "path": None,
        "load_s": 0.0,
        "save_s": 0.0,
        "steps": 0,
    }


def _metrics_mapping(
    trainer: Any,
    *,
    source_metrics: Mapping[str, Any] | None,
    fallback_loss: Any,
    agent: int,
    step: int,
    timing_s: Mapping[str, float],
    checkpoint: Mapping[str, Any],
) -> dict[str, Any]:
    raw = source_metrics if source_metrics is not None else getattr(trainer, "last_metrics", None)
    metrics = dict(raw) if isinstance(raw, Mapping) else {}
    steps = _trainer_steps(trainer, step)
    metrics.update(
        {
            "event": "train",
            "step": int(step),
            "steps": steps,
            "train_steps": steps,
            "agent": int(agent),
            "loss": _first_metric(metrics, "loss", "q_loss", default=fallback_loss),
            "q_loss": _first_metric(metrics, "q_loss", "reward_critic_loss", "loss", default=fallback_loss),
            "q_mean": _first_metric(metrics, "q_mean"),
            "q_max": _first_metric(metrics, "q_max"),
            "target_q_mean": _first_metric(metrics, "target_q_mean"),
            "cost_loss": _first_metric(metrics, "cost_loss", "cost_iqn_loss"),
            "actor_loss": _first_metric(metrics, "actor_loss"),
            "cvar_est": _first_metric(metrics, "cvar_est", "cvar_cost"),
            "lam": _first_metric(metrics, "lam", "lambda"),
            "alpha": _first_metric(metrics, "alpha"),
            "entropy": _first_metric(metrics, "entropy"),
        }
    )
    stage_times = {key: float(value) for key, value in timing_s.items()}
    metrics["timing_s"] = stage_times
    metrics["per_stage_s"] = stage_times
    for key, value in stage_times.items():
        metrics[f"{key}_s"] = value
    checkpoint_metrics = copy.deepcopy(dict(checkpoint))
    checkpoint_metrics["steps"] = steps
    metrics["checkpoint"] = checkpoint_metrics
    return _materialize_metrics(metrics)


def _validate_metrics_options(
    train_metrics_callback: Callable[[Mapping[str, Any]], Any] | None,
    logger: Callable[[Mapping[str, Any]], Any] | None,
    log_every: int,
) -> None:
    if train_metrics_callback is not None and not callable(train_metrics_callback):
        raise TypeError("train_metrics_callback must be callable or None")
    if logger is not None and not callable(logger):
        raise TypeError("logger must be callable or None")
    if type(log_every) is not int or log_every < 0:
        raise ValueError("log_every must be a nonnegative integer")


def _probe_trainer_step(
    trainer: Any,
) -> tuple[Callable[..., Any] | None, bool]:
    method = getattr(trainer, "train_step_metrics", None)
    if not callable(method):
        return None, False
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        params = {}
    return method, "materialize" in params


def _invoke_prepared_trainer_step(
    trainer: Any,
    method: Callable[..., Any] | None,
    accepts_materialize: bool,
    batch: Mapping[str, Any],
    agent: int,
    *,
    materialize: bool,
) -> tuple[Any, Mapping[str, Any] | None]:
    if method is not None:
        if accepts_materialize:
            metrics = method(batch, agent=agent, materialize=materialize)
        else:
            metrics = method(batch, agent=agent)
        if not isinstance(metrics, Mapping):
            raise TypeError("train_step_metrics must return a mapping")
        loss = metrics.get("loss", metrics.get("q_loss"))
        return loss, (metrics if materialize else None)
    return trainer.train_step(batch, agent=agent), None


def _invoke_trainer_step(
    trainer: Any,
    batch: Mapping[str, Any],
    agent: int,
    *,
    materialize: bool,
) -> tuple[Any, Mapping[str, Any] | None]:
    method, accepts_materialize = _probe_trainer_step(trainer)
    return _invoke_prepared_trainer_step(
        trainer, method, accepts_materialize, batch, agent, materialize=materialize
    )


def _default_logger(metrics: Mapping[str, Any]) -> None:
    fields = []
    for key in ("step", "q_loss", "cost_loss", "actor_loss", "cvar_est", "lam", "alpha", "entropy"):
        if key in metrics and metrics[key] is not None:
            fields.append(f"{key}={metrics[key]}")
    print("train " + " ".join(fields))


def train_until_done(
    simulation: Any,
    trainer: Any,
    *,
    batch_size: int | None = None,
    train_metrics_callback: Callable[[Mapping[str, Any]], Any] | None = None,
    log_every: int = 0,
    logger: Callable[[Mapping[str, Any]], Any] | None = None,
    checkpoint_stats: Mapping[str, Any] | None = None,
    sync_weights_every: int = 1,
    max_grad_updates_per_episode: int = 0,
) -> dict[str, Any]:
    """Schedule native readiness, replay sampling, updates, metrics, and sync."""

    if type(batch_size) not in (type(None), int) or (
        batch_size is not None and batch_size < 1
    ):
        raise ValueError("batch_size must be None or a positive integer")
    if type(sync_weights_every) is not int or sync_weights_every < 1:
        raise ValueError("sync_weights_every must be a positive integer")
    if (type(max_grad_updates_per_episode) is not int
            or max_grad_updates_per_episode < 0):
        raise ValueError(
            "max_grad_updates_per_episode must be a nonnegative integer"
        )
    _validate_metrics_options(train_metrics_callback, logger, log_every)
    count = trainer.batch_size if batch_size is None else batch_size
    scope = trainer.scope
    mode = trainer.mode
    checkpoint = _checkpoint_stats()
    if checkpoint_stats is not None:
        checkpoint.update(copy.deepcopy(dict(checkpoint_stats)))
    wants_metrics = train_metrics_callback is not None or (logger is not None and log_every > 0)
    step_method, step_accepts_materialize = _probe_trainer_step(trainer)

    if mode == "frozen":
        simulation.sync_weights(trainer.export_flat_weights())
        with stage("frozen_simulation"):
            while not simulation.done():
                ready = simulation.run_until_train_ready()
                if not list(ready):
                    break
    elif mode == "train":
        simulation.sync_weights(trainer.export_flat_weights())
        global_step = 0
        grad_updates = 0
        pending_shared = 0
        pending_agents: dict[int, int] = {}
        dirty_agents: set[int] = set()
        def _flush_pending_weights() -> None:
            nonlocal pending_shared
            if scope == "shared":
                if pending_shared > 0:
                    simulation.sync_weights(trainer.export_flat_weights())
                    pending_shared = 0
            elif dirty_agents:
                sync_ids = sorted(dirty_agents)
                simulation.sync_weights(
                    trainer.export_flat_weights(sync_ids),
                    sat_ids=sync_ids,
                )
                for sync_agent in sync_ids:
                    dirty_agents.discard(sync_agent)
                    pending_agents[sync_agent] = 0

        def _finish_after_cap() -> bool:
            _flush_pending_weights()
            cfg = getattr(trainer, "config", None)
            horizon = cfg.get("duration_s") if isinstance(cfg, Mapping) else None
            stop_fn = getattr(simulation, "stop_training_triggers", None)
            if (
                callable(stop_fn)
                and horizon is not None
                and hasattr(simulation, "run_until")
            ):
                stop_fn()
                simulation.run_until(float(horizon))
                while not simulation.done():
                    if not list(simulation.run_until_train_ready()):
                        break
                return True
            return False

        while not simulation.done():
            if (
                max_grad_updates_per_episode > 0
                and grad_updates >= max_grad_updates_per_episode
            ):
                if _finish_after_cap():
                    break
            loop_start = time.perf_counter()
            run_start = time.perf_counter()
            ready = list(simulation.run_until_train_ready())
            run_s = time.perf_counter() - run_start
            if not ready:
                break
            last_position = len(ready) - 1
            hit_cap = False
            for position, raw_agent in enumerate(ready):
                agent = 0 if scope == "shared" else int(raw_agent)
                batch_end = position == last_position
                capped = (
                    max_grad_updates_per_episode > 0
                    and grad_updates >= max_grad_updates_per_episode
                )
                if capped:
                    if _finish_after_cap():
                        hit_cap = True
                        break
                    # Fallback for legacy/mock simulations without stop_training_triggers:
                    # drain pending ready batches without stepping the trainer.
                    sample_start = time.perf_counter()
                    simulation.sample_replay(raw_agent, count)
                    sample_s = time.perf_counter() - sample_start
                    train_s = 0.0
                    fallback_loss, step_metrics = None, None
                else:
                    sample_start = time.perf_counter()
                    batch = simulation.sample_replay(raw_agent, count)
                    sample_s = time.perf_counter() - sample_start
                    train_start = time.perf_counter()
                    fallback_loss, step_metrics = _invoke_prepared_trainer_step(
                        trainer,
                        step_method,
                        step_accepts_materialize,
                        batch,
                        agent,
                        materialize=wants_metrics,
                    )
                    grad_updates += 1
                    train_s = time.perf_counter() - train_start
                if not capped:
                    global_step += 1
                reached_cap_now = (
                    not capped
                    and max_grad_updates_per_episode > 0
                    and grad_updates >= max_grad_updates_per_episode
                )
                sync_start = time.perf_counter()
                did_sync = False
                if scope == "shared":
                    if not capped:
                        pending_shared += 1
                    if pending_shared > 0 and (
                        global_step % sync_weights_every == 0
                        or batch_end
                        or reached_cap_now
                    ):
                        simulation.sync_weights(trainer.export_flat_weights())
                        pending_shared = 0
                        did_sync = True
                else:
                    if not capped:
                        pending_agents[agent] = pending_agents.get(agent, 0) + 1
                        dirty_agents.add(agent)
                    to_sync: set[int] = set()
                    if not capped and pending_agents[agent] >= sync_weights_every:
                        to_sync.add(agent)
                    if batch_end or reached_cap_now:
                        to_sync.update(dirty_agents)
                    if to_sync:
                        sync_ids = sorted(to_sync)
                        simulation.sync_weights(
                            trainer.export_flat_weights(sync_ids),
                            sat_ids=sync_ids,
                        )
                        for sync_agent in sync_ids:
                            dirty_agents.discard(sync_agent)
                            pending_agents[sync_agent] = 0
                        did_sync = True
                sync_s = time.perf_counter() - sync_start if did_sync else 0.0
                if wants_metrics and not capped:
                    timing_s = {
                        "run_until_train_ready": run_s,
                        "sample_replay": sample_s,
                        "train_step": train_s,
                        "sync_weights": sync_s,
                        "total": time.perf_counter() - loop_start,
                    }
                    metrics = _metrics_mapping(
                        trainer,
                        source_metrics=step_metrics,
                        fallback_loss=(
                            fallback_loss
                            if step_metrics is None
                            else _first_metric(step_metrics, "loss", "q_loss", default=fallback_loss)
                        ),
                        agent=agent,
                        step=global_step,
                        timing_s=timing_s,
                        checkpoint=checkpoint,
                    )
                    metrics["timing_s"]["train_metrics_callback"] = None
                    metrics["per_stage_s"] = metrics["timing_s"]
                    metrics["grad_updates_this_episode"] = grad_updates
                    config = getattr(trainer, "config", None)
                    learning = (
                        config.get("learning", {})
                        if isinstance(config, Mapping) else {}
                    )
                    metrics["survival_kappa_per_s"] = float(
                        getattr(
                            trainer,
                            "survival_kappa",
                            learning.get("survival_kappa_per_s", 0.0),
                        )
                    )
                    metrics["replay_insert_stride"] = int(
                        learning.get("replay_insert_stride", 1)
                    )
                    if logger is not None and log_every > 0 and global_step % log_every == 0:
                        log_start = time.perf_counter()
                        logger(metrics)
                        metrics["timing_s"]["logger"] = time.perf_counter() - log_start
                    if train_metrics_callback is not None:
                        callback_start = time.perf_counter()
                        train_metrics_callback(metrics)
                        callback_s = time.perf_counter() - callback_start
                        metrics["timing_s"]["train_metrics_callback"] = callback_s
                        metrics["train_metrics_callback_s"] = callback_s
                if reached_cap_now and _finish_after_cap():
                    hit_cap = True
                    break
            if hit_cap:
                break
        _flush_pending_weights()
    else:
        raise RuntimeError("train_until_done requires learning.mode=train or frozen")
    return simulation.finalize()


class TrainingRunner:
    """Small composable wrapper used by notebooks and end-to-end tests."""

    def __init__(
        self,
        config,
        cells,
        arrivals,
        outages=(),
        *,
        device: str = "cpu",
        ephemeris: Any = None,
        topology: Any = None,
        flow_classes: tuple[Sequence[int], Sequence[int]] | None = None,
    ):
        from .trainer import PrimalCVaRTrainer, PyTorchDDQNTrainer

        bound = _as_bound(config)
        self.bound_config = bound
        self.config = bound.normalized
        self.routing = self.config["routing"]
        self.mode = self.config["learning"]["mode"]
        device_kind = _device_kind(device)
        if self.mode == "frozen" and device_kind != "cpu":
            raise ValueError("frozen evaluation requires device=cpu")
        self.device = device
        self.simulation = create_simulation(
            bound,
            cells,
            arrivals,
            outages,
            ephemeris=ephemeris,
            topology=topology,
            flow_classes=flow_classes,
        )
        trainer_class = PrimalCVaRTrainer if self.routing == "primal_cvar" else PyTorchDDQNTrainer
        self.trainer = trainer_class(bound, device=device)

    def run(
        self,
        *,
        batch_size: int | None = None,
        train_metrics_callback: Callable[[Mapping[str, Any]], Any] | None = None,
        log_every: int = 0,
        logger: Callable[[Mapping[str, Any]], Any] | None = None,
        checkpoint_stats: Mapping[str, Any] | None = None,
        sync_weights_every: int = 1,
        max_grad_updates_per_episode: int = 0,
    ) -> dict[str, Any]:
        return train_until_done(
            self.simulation,
            self.trainer,
            batch_size=batch_size,
            train_metrics_callback=train_metrics_callback,
            log_every=log_every,
            logger=logger,
            checkpoint_stats=checkpoint_stats,
            sync_weights_every=sync_weights_every,
            max_grad_updates_per_episode=max_grad_updates_per_episode,
        )


def _with_probe_trace(
    summary: dict[str, Any], simulation: Any, flow_ids: Sequence[int] | None,
) -> dict[str, Any]:
    if flow_ids is None:
        return summary
    from .scenarios import _native_probe_rows

    rows = _native_probe_rows(simulation.probe_trace())
    if {row.flow_id for row in rows} != set(flow_ids):
        raise ValueError("native probe trace does not cover the registered flows")
    # Keep the replayable trace in the existing analytic/frozen receipt summary.
    summary["probe_trace"] = {
        "schema": "leo-native-probe-trace-v1",
        "flow_ids": list(flow_ids),
        "row_count": len(rows),
        "delivered": sum(row.delivered for row in rows),
        "reordered": sum(row.reordered for row in rows),
        "rows": [row.as_mapping() for row in rows],
    }
    return summary


def run_policy(
    config: str | Path | Mapping[str, Any] | BoundConfig,
    cells: Any,
    arrivals: Any,
    outages: Any = (),
    *,
    device: str = "cpu",
    ephemeris: Any = None,
    topology: Any = None,
    flow_classes: tuple[Sequence[int], Sequence[int]] | None = None,
    probe_flow_ids: Sequence[int] | None = None,
    batch_size: int | None = None,
    checkpoint: str | Path | None = None,
    save_checkpoint: str | Path | None = None,
    train_metrics_callback: Callable[[Mapping[str, Any]], Any] | None = None,
    log_every: int = 0,
    logger: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Run one configured policy through the common simulation/trainer boundary."""

    bound = _as_bound(config)
    normalized = bound.normalized
    mode = normalized["learning"]["mode"]
    if mode == "off":
        if _device_kind(device) != "cpu":
            raise ValueError("analytic policy execution requires device=cpu")
        simulation = create_simulation(
            bound,
            cells,
            arrivals,
            outages,
            ephemeris=ephemeris,
            topology=topology,
            flow_classes=flow_classes,
        )
        if probe_flow_ids is not None:
            simulation.set_probe_flows(probe_flow_ids)
        with stage("analytic_simulation"):
            simulation.run_until(normalized["duration_s"])
        return _with_probe_trace(simulation.finalize(), simulation, probe_flow_ids)
    if mode not in ("train", "frozen"):
        raise RuntimeError("run_policy requires learning.mode=off, train, or frozen")

    runner = TrainingRunner(
        bound,
        cells,
        arrivals,
        outages,
        device=device,
        ephemeris=ephemeris,
        topology=topology,
        flow_classes=flow_classes,
    )
    checkpoint_metrics = _checkpoint_stats()
    if checkpoint is not None:
        load_start = time.perf_counter()
        with stage("checkpoint_load"):
            runner.trainer.load_checkpoint(checkpoint)
        checkpoint_metrics.update(
            {
                "path": str(Path(checkpoint)),
                "load_s": time.perf_counter() - load_start,
            }
        )
    if probe_flow_ids is not None:
        runner.simulation.set_probe_flows(probe_flow_ids)
    summary = runner.run(
        batch_size=batch_size,
        train_metrics_callback=train_metrics_callback,
        log_every=log_every,
        logger=logger,
        checkpoint_stats=checkpoint_metrics,
    )
    if save_checkpoint is not None:
        save_start = time.perf_counter()
        runner.trainer.save_checkpoint(save_checkpoint)
        save_s = time.perf_counter() - save_start
        checkpoint_metrics.update(
            {
                "saved": True,
                "path": str(Path(save_checkpoint)),
                "save_s": save_s,
                "steps": _trainer_steps(runner.trainer, 0),
            }
        )
        if train_metrics_callback is not None:
            train_metrics_callback(
                _materialize_metrics(
                    {
                        "event": "checkpoint",
                        "step": checkpoint_metrics["steps"],
                        "steps": checkpoint_metrics["steps"],
                        "checkpoint": checkpoint_metrics,
                        "timing_s": {"checkpoint_save": save_s},
                        "per_stage_s": {"checkpoint_save": save_s},
                    }
                )
            )
    if probe_flow_ids is not None:
        return _with_probe_trace(summary, runner.simulation, probe_flow_ids)
    return summary


def _plain_summary(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_summary(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_summary(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"simulation summary contains non-serializable {type(value).__name__}")


def _run_seed_job(job: Mapping[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(job["config"])
    config["seed"] = job["seed"]
    mode = config["learning"]["mode"]
    if mode == "off":
        bound = load_config(config, bind=True)
        simulation = create_simulation(
            bound,
            job["cells"],
            job["arrivals"],
            job["outages"],
            ephemeris=job["ephemeris"],
            topology=job["topology"],
        )
        simulation.run_until(config["duration_s"])
        summary = simulation.finalize()
    else:
        runner = TrainingRunner(
            config,
            job["cells"],
            job["arrivals"],
            job["outages"],
            device=job["device"],
            ephemeris=job["ephemeris"],
            topology=job["topology"],
        )
        checkpoint = job["checkpoint"]
        if checkpoint is not None:
            with stage("checkpoint_load"):
                runner.trainer.load_checkpoint(checkpoint)
        summary = runner.run(batch_size=job["batch_size"])
    return {"seed": job["seed"], "summary": _plain_summary(summary)}


def run_seed_series(
    config: str | Path | Mapping[str, Any] | BoundConfig,
    cells: Any,
    arrivals: Any,
    *,
    seeds: Sequence[int],
    workers: int = 1,
    device: str = "cpu",
    allow_cuda_concurrency: bool = False,
    outages: Any = (),
    batch_size: int | None = None,
    checkpoint: str | Path | None = None,
    ephemeris: Any = None,
    topology: Any = None,
    start_method: str | None = None,
) -> list[dict[str, Any]]:
    """Run one deterministic seed per process and return results in seed order.

    Each child receives a deep-copied, already-normalized config with exactly one
    root seed override.  Frozen checkpoint evaluation is CPU-only.  CUDA work is
    limited to one process so multiple workers cannot contend for one A100.
    """

    normalized = config.normalized if isinstance(config, BoundConfig) else load_config(config, bind=False)
    if isinstance(seeds, (str, bytes)):
        raise ValueError("seeds must be a sequence of integers")
    values = list(seeds)
    if not values:
        raise ValueError("seeds must not be empty")
    if any(type(seed) is not int or not 0 <= seed <= 2**64 - 1 for seed in values):
        raise ValueError("each seed must be an unsigned 64-bit integer")
    if len(set(values)) != len(values):
        raise ValueError("seeds must be unique")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers > len(values):
        raise ValueError("workers must not exceed the number of seeds")
    device_kind = _device_kind(device)
    if device_kind == "cuda" and workers != 1 and not allow_cuda_concurrency:
        raise ValueError(
            "CUDA seed series requires workers=1 unless allow_cuda_concurrency=True"
        )
    method = start_method or "spawn"
    if not isinstance(method, str):
        raise ValueError("start_method must be a string or None")
    available = multiprocessing.get_all_start_methods()
    if method not in available:
        raise ValueError(f"unsupported multiprocessing start method {method!r}")
    if checkpoint is not None and normalized["learning"]["mode"] != "frozen":
        raise ValueError("checkpoint seed series requires learning.mode=frozen")
    if normalized["learning"]["mode"] == "frozen" and device_kind != "cpu":
        raise ValueError("frozen evaluation requires device=cpu")
    if normalized["learning"]["mode"] == "off" and device_kind != "cpu":
        raise ValueError("analytic seed series requires device=cpu")
    cell_rows = list(cells)
    arrival_rows = list(arrivals)
    outage_rows = list(outages)
    jobs = [
        {
            "config": normalized,
            "cells": cell_rows,
            "arrivals": arrival_rows,
            "outages": outage_rows,
            "ephemeris": ephemeris,
            "topology": topology,
            "seed": seed,
            "device": device,
            "batch_size": batch_size,
            "checkpoint": None if checkpoint is None else str(Path(checkpoint)),
        }
        for seed in values
    ]
    if workers == 1:
        return [_run_seed_job(job) for job in jobs]
    context = multiprocessing.get_context(method)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        return list(executor.map(_run_seed_job, jobs))


__all__ = [
    "TrainingRunner",
    "convert_arrivals",
    "convert_cells",
    "convert_outages",
    "create_simulation",
    "run_policy",
    "run_seed_series",
    "train_until_done",
]
