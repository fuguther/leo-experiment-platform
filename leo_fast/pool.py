"""Single-core DAG scheduler for verified CPU experiment tasks.

The module deliberately uses files as its only durable state.  A caller should
submit only tasks that still need work: legally completed tasks may be removed
before calling :func:`run`.  Missing dependencies are therefore treated as
completed by an earlier producer stage, while dependencies still present in
the submitted DAG are enforced normally.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Iterable, Mapping, Sequence

MIB = 1 << 20
CPU_BUDGET = 24
TASK_KINDS = frozenset({"analytic", "train", "eval_learned"})
FAILURE_CLASSES = (
    "config_error",
    "dependency_error",
    "oom",
    "timeout",
    "signal_error",
    "transient_error",
    "command_error",
)
_RETRIABLE = frozenset({"oom", "transient_error"})
_STATE_VERSION = 1
_PROFILE_VERSION = 1
_MAX_PROFILE_SAMPLES = 200
_SAFETY_MIB = 512


@dataclass(frozen=True)
class Task:
    """One single-core unit in the global experiment DAG.

    ``priority`` follows P0/P1/P2 convention: lower integers run first.
    Dependencies that are absent from ``tasks`` are considered satisfied by a
    previously completed stage.  The command is responsible for validating
    and atomically persisting its own successful output.
    """

    key: str
    kind: str
    scale: int | str
    packets: int
    priority: int
    command: tuple[str, ...]
    dependencies: tuple[str, ...]
    log: Path
    timeout: float
    workload: str = ""
    profile_tags: str = ""
    eval_cells: int = 0
    replay_bucket: str = ""
    memory_family: str = ""


def capacity(root: Path = Path("/sys/fs/cgroup")) -> tuple[int, int]:
    """Read finite container CPU and memory limits, returning (cores, MiB)."""
    root = Path(root)
    if (root / "cpu.max").exists():
        quota, period = (root / "cpu.max").read_text().split()
        limit = (root / "memory.max").read_text().strip()
        if quota == "max" or limit == "max":
            raise ValueError("finite container quotas required")
    else:
        cpu = root / "cpu"
        quota = (cpu / "cpu.cfs_quota_us").read_text()
        period = (cpu / "cpu.cfs_period_us").read_text()
        limit = (root / "memory/memory.limit_in_bytes").read_text()
    if int(period) <= 0 or int(quota) <= 0:
        raise ValueError("invalid CPU quota")
    cores = int(quota) // int(period)
    if cores < 1 or not 0 < int(limit) < 2**60:
        raise ValueError("invalid or unbounded container quota")
    return min(CPU_BUDGET, cores), int(limit) // MIB


def working_set(root: Path = Path("/sys/fs/cgroup")) -> int:
    """Return non-reclaimable container memory in MiB."""
    root = Path(root)
    v2 = (root / "memory.current").exists()
    directory = root if v2 else root / "memory"
    usage = int((directory / ("memory.current" if v2 else "memory.usage_in_bytes")).read_text())
    stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
    inactive = int(stats.get("inactive_file" if v2 else "total_inactive_file", 0))
    if not 0 <= inactive <= usage:
        raise ValueError("invalid memory counters")
    return (usage - inactive + MIB - 1) // MIB


def _under_pressure(root: Path = Path("/sys/fs/cgroup")) -> bool:
    """Honor the operator's v2 throttle boundary and sustained full stalls."""
    try:
        high = (root / "memory.high").read_text().strip()
    except FileNotFoundError:  # cgroup v1
        high = "max"
    if high != "max" and int((root / "memory.current").read_text()) >= int(high):
        return True
    try:
        psi = (root / "memory.pressure").read_text()
    except FileNotFoundError:  # PSI is optional
        return False
    for line in psi.splitlines():
        if line.startswith("full "):
            fields = dict(pair.split("=") for pair in line.split()[1:])
            stalls = float(fields.get("avg10", "nan"))
            if 0 <= stalls <= 100:
                return stalls >= 1.0
    raise ValueError("invalid cgroup memory pressure")


def _status_pgid(stat_text: str) -> int | None:
    try:
        fields = stat_text[stat_text.rfind(")") + 2 :].split()
        return int(fields[2])
    except (ValueError, IndexError):
        return None


def _anonymous_pss(pid_path: Path) -> int:
    try:
        for line in (pid_path / "smaps_rollup").read_text().splitlines():
            if line.startswith("Pss_Anon:"):
                return max(0, int(line.split()[1]) // 1024)
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in (pid_path / "status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return max(0, int(line.split()[1]) // 1024)
    except (OSError, ValueError, IndexError):
        pass
    return -1  # unreadable, distinct from a measured sub-MiB process


def process_group_memory(pgid: int, proc: Path = Path("/proc")) -> int:
    """Return anonymous PSS MiB for one process group in one /proc traversal."""
    return _process_groups(proc).get(int(pgid), 0)


def _process_groups(proc: Path = Path("/proc"), *, wanted=None) -> dict[int, int]:
    """Single-pass /proc snapshot of anonymous PSS, grouped by PGID."""
    groups: dict[int, int] = {}
    incomplete = set()
    try:
        entries = list(Path(proc).iterdir())
    except OSError:
        return groups
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            pgid = _status_pgid((entry / "stat").read_text())
        except FileNotFoundError:  # task exited during traversal
            continue
        except OSError:
            return {}
        if pgid is None:
            return {}
        if wanted is None or pgid in wanted:
            memory = _anonymous_pss(entry)
            if memory < 0:
                incomplete.add(pgid)
            else:
                groups[pgid] = groups.get(pgid, 0) + memory
    for pgid in incomplete:
        groups.pop(pgid, None)
    return groups


def reservation(pid: int, estimate: int, proc: Path = Path("/proc")) -> int:
    """Conservative additional reserve beyond a group's anon-PSS footprint."""
    used = process_group_memory(pid, proc)
    return max(0, int(estimate) - used)


@contextmanager
def exclusive(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another cooperating pool owns this VM") from exc
        yield lock


def terminate_group(process: subprocess.Popen, grace: float = 2.0) -> None:
    """Terminate every member of a child session, then reap the leader."""
    if process.pid <= 1 or process.pid == os.getpgrp():
        raise ValueError("unsafe process group")
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"process group {process.pid} did not exit after SIGKILL") from exc


@contextmanager
def supervise(active):
    """Terminate active groups if the scheduler exits normally or by signal."""
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for signal_number in old:
            signal.signal(signal_number, signal.SIG_IGN)
        try:
            for row in active:
                process = row[2] if isinstance(row, (tuple, list)) else row.process
                terminate_group(process)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)


def _packet_bucket(packets: int) -> str:
    if packets < 1_000_000:
        return "lt1m"
    if packets <= 5_000_000:
        return "1m_5m"
    return "gt5m"


_SCALE_SATELLITES = {
    "tier1_66": 66,
    "tier1p5_288": 288,
    "tier1p5_588": 588,
    "tier2_1584": 1584,
    "tier2p5_kuiper1156": 1156,
}


def _scale_number(scale: int | str) -> int:
    if isinstance(scale, str) and scale in _SCALE_SATELLITES:
        return _SCALE_SATELLITES[scale]
    try:
        return int(scale)
    except (TypeError, ValueError):
        return 0


def admission_budget(tasks: Sequence[Task], requested: int) -> int:
    """Keep the release API stable. Each task must also fit the live memory budget."""
    return min(requested, CPU_BUDGET)


_LARGE_DEFAULT_MEMORY = {"analytic": 2800, "eval_learned": 4200, "train": 4500}


def _default_memory(kind: str, scale: int | str, bucket: str) -> int:
    satellites = _scale_number(scale)
    if satellites >= 1200:
        return _LARGE_DEFAULT_MEMORY.get(kind, 4500)
    if kind == "analytic":
        return {"lt1m": 512, "1m_5m": 1024, "gt5m": 2048}[bucket]
    if kind == "train":
        return {"lt1m": 2560, "1m_5m": 2560, "gt5m": 3584}[bucket]
    if satellites >= 500:
        return 2200
    return 1200


def _task_default_memory(task: Task) -> int:
    default_memory = _default_memory(task.kind, task.scale, _packet_bucket(task.packets))
    if _scale_number(task.scale) >= 1200 and default_memory == _LARGE_DEFAULT_MEMORY.get(task.kind):
        if task.kind == "eval_learned" and task.eval_cells == 1:
            return min(default_memory, 3200)
        if task.kind == "train" and task.replay_bucket == "le32k":
            return min(default_memory, 3800)
    return default_memory


def _default_wall(kind: str, scale: int | str, bucket: str) -> float:
    if kind == "train":
        return 1800.0
    if kind == "eval_learned":
        return 300.0 if _scale_number(scale) < 1200 else 600.0
    return {"lt1m": 15.0, "1m_5m": 45.0, "gt5m": 120.0}[bucket]


def _percentile(values: Sequence[float | int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def load_profiles(root: Path) -> dict[str, dict]:
    path = Path(root) / "runtime_profiles.json"
    try:
        document = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    # Corrupt or unreadable history may contain OOM floors. Never overwrite it
    # with a cold-start profile.
    if not isinstance(document, dict) or not isinstance(document.get("groups"), dict):
        raise ValueError("invalid runtime profile groups")
    for group in document["groups"].values():
        if not isinstance(group, dict):
            raise ValueError("invalid runtime profile")
        for field in ("oom_floor_mib", "partial_peak_mib"):
            value = group.get(field, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid runtime profile {field}")
    return document["groups"]


def _broad_profile_key(task: Task) -> str:
    return f"{task.kind}|{task.scale}|{_packet_bucket(task.packets)}"


def _legacy_key(task: Task) -> str:
    key = _broad_profile_key(task)
    if task.workload:
        key = f"{key}|{task.workload}"
    if task.profile_tags:
        key = f"{key}|{task.profile_tags}"
    return key


def _profile_key(task: Task) -> str:
    # Keep old fine keys as wall-time priors. A pre-sparse measurement
    # cannot qualify a new allocation regime for lower memory admission.
    key = _legacy_key(task)
    if task.key.endswith("-finalize"):
        return f"finalize|{key}"
    return f"{key}|{task.memory_family}" if task.memory_family else key


def _family_key(task: Task) -> str:
    return "family|" + task.memory_family


def _memory_keys(task: Task) -> tuple[str, ...]:
    fine = _profile_key(task)
    if task.memory_family and not task.key.endswith("-finalize"):
        return fine, _family_key(task)
    return (fine,)


def _peaks(group: dict) -> list[int]:
    return [v for v in group.get("peak_rss_mib", []) if type(v) is int and v > 0]


@dataclass(frozen=True)
class _Estimate:
    memory: int
    wall: float
    source: str
    fine_samples: int = 0
    family_samples: int = 0
    oom_floor: int = 0


class _ProfileSnapshot(dict):
    """One scheduler read of history. Reloading discards all derived values."""

    def __init__(self, profiles):
        super().__init__(profiles)
        self.estimates = {}


def _estimate(task: Task, profiles: Mapping[str, dict]) -> _Estimate:
    key = _profile_key(task)
    if task.key.endswith("-finalize"):
        floor = profiles.get(key, {}).get("oom_floor_mib", 0)
        return _Estimate(max(256, floor), 5.0, "finalize", oom_floor=floor)
    cache_key = (key, task.memory_family, task.eval_cells, task.replay_bucket)
    if isinstance(profiles, _ProfileSnapshot) and cache_key in profiles.estimates:
        return profiles.estimates[cache_key]
    profile = profiles.get(key, {})
    broad = profiles.get(_broad_profile_key(task), {})
    legacy = profiles.get(_legacy_key(task), {})
    family = profiles.get(_family_key(task), {}) if task.memory_family else {}
    fine = _peaks(profile)
    shared = _peaks(family)
    minimum = 2 if task.kind == "analytic" else 3
    fine_ready = len(fine) >= minimum
    if fine_ready:
        source = "fine"
        margin = 1.20 if task.memory_family else 1.15
        memory = max(256, math.ceil(_percentile(fine, .95) * margin))
    elif task.memory_family.startswith("v2|") and len(shared) >= 8:
        source = "compatible_family"
        memory = max(256, math.ceil(_percentile(shared, .95) * 1.20),
                     math.ceil(max(shared) * 1.10))
    else:
        default = _task_default_memory(task)
        prior = math.ceil(_percentile(_peaks(broad), .95) * 1.15) if key != _broad_profile_key(task) else 0
        source = "broad" if prior > default else "default"
        memory = max(default, prior)

    wall_values = profile.get("wall_s") or legacy.get("wall_s")
    if not wall_values and not fine_ready:
        wall_values = broad.get("wall_s")
    wall = (_percentile(wall_values, .90) if wall_values else
            _default_wall(task.kind, task.scale, _packet_bucket(task.packets)))
    memory = max(memory, math.ceil(max(fine, default=0) * 1.10))
    # A partial poll cannot qualify for a discount, but its observed peak
    # remains a lower bound even when the completed sample is unusable.
    memory = max(memory, profile.get("partial_peak_mib", 0), family.get("partial_peak_mib", 0))
    floor = max(profile.get("oom_floor_mib", 0), family.get("oom_floor_mib", 0))
    result = _Estimate(max(memory, floor), max(1.0, wall), source, len(fine), len(shared), floor)
    if isinstance(profiles, _ProfileSnapshot):
        profiles.estimates[cache_key] = result
    return result


def estimate(task: Task, profiles: Mapping[str, dict]) -> tuple[int, float]:
    result = _estimate(task, profiles)
    return result.memory, result.wall


def _atomic_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _update_group(groups, key, task, peak_mib, wall_s):
    group = dict(groups.get(key, {}))
    peak_samples = _peaks(group)
    wall_samples = list(group.get("wall_s", []))[-_MAX_PROFILE_SAMPLES + 1 :]
    if type(peak_mib) is int and peak_mib > 0:
        peak_samples = (peak_samples + [peak_mib])[-_MAX_PROFILE_SAMPLES:]
        floor = group.get("oom_floor_mib", 0)
        if floor:
            # Eight measured successes with 50% headroom retire this floor.
            healthy = group.get("healthy_since_oom", 0) + 1 if 3 * peak_mib <= 2 * floor else 0
            group["healthy_since_oom"] = healthy
            if healthy >= 8:
                group["oom_floor_mib"] = 0
    wall_samples.append(round(float(wall_s), 3))
    group.update(
        {
            "kind": task.kind,
            "scale": task.scale,
            "packet_bucket": _packet_bucket(task.packets),
            "sample_count": int(group.get("sample_count", 0)) + 1,
            "peak_rss_mib": peak_samples,
            "wall_s": wall_samples,
            "p95_peak_rss_mib": _percentile(peak_samples, 0.95),
            "p50_wall_s": _percentile(wall_samples, 0.50),
            "p90_wall_s": _percentile(wall_samples, 0.90),
        }
    )
    groups[key] = group


def _record_profile(root: Path, task: Task, peak_mib: int, wall_s: float,
                    *, incomplete: bool = False) -> None:
    groups = load_profiles(root)
    for key in _memory_keys(task):
        if key == _profile_key(task) or (type(peak_mib) is int and peak_mib > 0):
            _update_group(groups, key, task, 0 if incomplete else peak_mib, wall_s)
            if incomplete and peak_mib > 0:
                group = groups[key]
                group["partial_peak_mib"] = max(group.get("partial_peak_mib", 0), peak_mib)
    _atomic_json(Path(root) / "runtime_profiles.json", {"version": _PROFILE_VERSION, "groups": groups})


def _record_oom(root: Path, task: Task, observed: int) -> None:
    groups = load_profiles(root)
    for key in _memory_keys(task):
        group = groups.setdefault(key, {})
        floor = max(group.get("oom_floor_mib", 0), math.ceil(observed * 1.5))
        group.update(oom_floor_mib=floor, healthy_since_oom=0, last_oom={
            "task": task.key, "at": datetime.now(timezone.utc).isoformat(),
            "observed_or_reserved_mib": observed, "floor_mib": floor,
        })
    _atomic_json(root / "runtime_profiles.json", {"version": _PROFILE_VERSION, "groups": groups})


def _load_state(root: Path) -> dict:
    try:
        state = json.loads((Path(root) / "pool_state.json").read_text())
    except FileNotFoundError:
        return {"version": _STATE_VERSION, "tasks": {}}
    if not isinstance(state, dict) or state.get("version") != _STATE_VERSION:
        raise ValueError("unexpected pool failure state")
    if not isinstance(state.get("tasks"), dict):
        raise ValueError("invalid pool failure records")
    return state


def _save_state(root: Path, state: Mapping) -> None:
    _atomic_json(Path(root) / "pool_state.json", state)


def _oom_kill_count(root: Path = Path("/sys/fs/cgroup")) -> int:
    root = Path(root)
    candidates = (root / "memory.events", root / "memory" / "memory.events", root / "memory" / "memory.oom_control")
    for path in candidates:
        try:
            values = {}
            for line in path.read_text().splitlines():
                parts = line.replace(":", " ").split()
                if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
                    values[parts[0]] = int(parts[1])
            if "oom_kill" in values:
                return values["oom_kill"]
        except OSError:
            continue
    return 0


def _cpu_stat(root: Path = Path("/sys/fs/cgroup")) -> tuple[int, int]:
    """Return (nr_throttled, throttled_ns_or_us) from cgroup cpu.stat, or (0, 0)."""
    root = Path(root)
    for path in (root / "cpu.stat", root / "cpu" / "cpu.stat"):
        try:
            values = {}
            for line in path.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
                    values[parts[0]] = int(parts[1])
            if "nr_throttled" in values:
                t_val = values.get("throttled_time", values.get("throttled_usec", 0))
                return values["nr_throttled"], t_val
        except OSError:
            continue
    return 0, 0


def _stage_bucket(task: Task) -> str:
    if task.key.endswith("-finalize"):
        return "finalize"
    if task.kind == "train":
        return "train"
    if _scale_number(task.scale) >= 1200:
        return "eval_1584"
    return "eval_other"


def _log_tail(path: Path, limit: int = 65536) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def failure_class(
    returncode: int | None,
    log_text: str = "",
    *,
    oom_delta: int = 0,
    timed_out: bool = False,
    interrupted: bool = False,
) -> str:
    """Map observed evidence to exactly one of the seven failure classes."""
    if interrupted:
        return "signal_error"
    if timed_out:
        return "timeout"
    if returncode == 0:
        return ""
    lowered = log_text.lower()
    if returncode in (-9, 137) and oom_delta > 0:
        return "oom"
    if any(marker in log_text for marker in ("PlanError", "ValueError", "AssertionError", "KeyError", "SchemaError")):
        return "config_error"
    if "dependency" in lowered and any(word in lowered for word in ("failed", "missing", "unmet")):
        return "dependency_error"
    if returncode in (75, 111) or any(
        marker in lowered
        for marker in ("temporarily unavailable", "connection reset", "resource busy", "try again")
    ):
        return "transient_error"
    if returncode in (-9, 137) or (returncode is not None and returncode < 0):
        return "signal_error"
    return "command_error"


@dataclass
class _Running:
    task: Task
    process: subprocess.Popen
    handle: object
    started: float
    estimate_mib: int
    peak_mib: int
    oom_before: int
    rss_samples: list = field(default_factory=list)
    retry_floor_mib: int = 0
    valid_polls: int = 0
    incomplete: bool = False
    reservation: dict = field(default_factory=dict)


def _refresh_reservations(active, profiles, groups) -> int:
    complete = all(groups.get(r.process.pid, 0) > 0 for r in active.values())
    growth = 0
    for item in active.values():
        current = groups.get(item.process.pid, 0)
        history = _estimate(item.task, profiles)
        latest = estimate(item.task, profiles)[0]
        source = history.source
        # Require multiple valid polls after launch and compatible completions.
        if not (complete and not item.incomplete and item.valid_polls >= 3
                and source in {"fine", "compatible_family"}):
            if latest < item.estimate_mib:
                source = "launch"
            latest = max(latest, item.estimate_mib)
        target = max(latest, item.peak_mib, item.retry_floor_mib, history.oom_floor)
        extra = max(0, target - current)
        item.reservation = {
            "launch_estimate_mib": item.estimate_mib, "effective_estimate_mib": target,
            "measured_anon_mib": current, "peak_anon_mib": item.peak_mib,
            "growth_reserve_mib": extra, "estimate_source": source,
            "fine_samples": history.fine_samples, "family_samples": history.family_samples,
            "oom_floor_mib": history.oom_floor, "retry_floor_mib": item.retry_floor_mib,
        }
        growth += extra
    return growth


def _validate(tasks: Sequence[Task]) -> list[str]:
    errors: list[str] = []
    keys: set[str] = set()
    for task in tasks:
        if not isinstance(task, Task):
            errors.append(f"not a Task: {task!r}")
            continue
        if not task.key or task.key in keys:
            errors.append(f"duplicate or empty key: {task.key!r}")
        keys.add(task.key)
        if task.kind not in TASK_KINDS:
            errors.append(f"{task.key}: unknown kind {task.kind!r}")
        if not isinstance(task.packets, int) or task.packets < 0:
            errors.append(f"{task.key}: packets must be a non-negative int")
        if not isinstance(task.timeout, (int, float)) or not 0 < task.timeout < math.inf:
            errors.append(f"{task.key}: timeout must be positive")
        if not isinstance(task.command, tuple) or not task.command or not all(
            isinstance(part, str) for part in task.command
        ):
            errors.append(f"{task.key}: command must be a non-empty tuple[str, ...]")
        if not isinstance(task.dependencies, tuple) or not all(
            isinstance(part, str) for part in task.dependencies
        ):
            errors.append(f"{task.key}: dependencies must be tuple[str, ...]")
        elif len(set(task.dependencies)) != len(task.dependencies):
            errors.append(f"{task.key}: repeated dependency")
        if not isinstance(task.log, Path):
            errors.append(f"{task.key}: log must be a Path")
        if task.key in task.dependencies:
            errors.append(f"{task.key}: self dependency")
    return errors


def _dependency_condition(
    task: Task, statuses: Mapping[str, str], prior_failed: Mapping[str, str]
) -> tuple[str, str | None]:
    """Return explicit (ready|waiting|failed, blocking dependency)."""
    for dependency in task.dependencies:
        current = statuses.get(dependency)
        if current == "completed":
            continue
        if current == "failed":
            return "failed", dependency
        if current is None:
            # A missing dependency is a task legally prefiltered after success.
            if dependency in prior_failed:
                return "failed", dependency
            continue
        # pending and running are present but not yet successful.
        return "waiting", dependency
    return "ready", None


def _print_dry_run(rows: Sequence[tuple[Task, float, float, int]], total: float, usable_cores: int, total_mib: int) -> None:
    print(f"DRY-RUN cores={usable_cores} memory_mib={total_mib}")
    for task, start, end, memory in rows:
        print(
            f"{task.key}\tkind={task.kind}\tscale={task.scale}\tpriority={task.priority}\tstart={start:.1f}s\tend={end:.1f}s"
            f"\tcores=1\tpeak_mib={memory}\tduration={end - start:.1f}s"
        )
    print(f"DRY-RUN total_wall_s={total:.1f}")


def _simulate(tasks: Mapping[str, Task], profiles: Mapping[str, dict], cores: int, memory_mib: int) -> tuple[list[tuple[Task, float, float, int]], float]:
    now = 0.0
    profiles = _ProfileSnapshot(profiles)
    remaining = dict(tasks)
    finished: set[str] = set()
    active: list[tuple[float, Task, int]] = []
    rows: list[tuple[Task, float, float, int]] = []
    used_memory = 0
    while remaining or active:
        changed = True
        while changed:
            changed = False
            for end, task, task_memory in sorted(active, key=lambda item: item[0]):
                if end > now + 1e-9:
                    continue
                finished.add(task.key)
                active.remove((end, task, task_memory))
                used_memory -= task_memory
                changed = True
            ready = []
            for task in remaining.values():
                deps_ready = all(dep in finished or dep not in tasks for dep in task.dependencies)
                if deps_ready:
                    ready.append(task)
            ready.sort(key=lambda task: (task.priority, -estimate(task, profiles)[1], task.key))
            for task in ready:
                if len(active) >= cores:
                    break
                task_memory, wall = estimate(task, profiles)
                if used_memory + task_memory > memory_mib:
                    continue
                remaining.pop(task.key, None)
                active.append((now + wall, task, task_memory))
                used_memory += task_memory
                rows.append((task, now, now + wall, task_memory))
                changed = True
        if not active:
            break
        now = min(item[0] for item in active)
    # Tasks with a dependency that cannot be satisfied are reported and omitted.
    for task in remaining.values():
        print(f"DRY-RUN blocked={task.key} dependencies={','.join(task.dependencies)}")
    return rows, now


def _write_failures(root: Path, state: Mapping) -> None:
    rows = []
    for key, record in sorted(state.get("tasks", {}).items()):
        if record.get("status") == "failed":
            rows.append(
                f"{key}\tclass={record.get('failure_class', 'command_error')}"
                f"\trc={record.get('returncode')}\tlog={record.get('log', '')}\t{record.get('detail', '')}"
            )
    path = Path(root) / "FAILURES.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(rows) + ("\n" if rows else ""))
    os.replace(temporary, path)


def _safe_log_path(task: Task) -> Path:
    path = Path(task.log)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def forecast(tasks, profiles, cores, memory_mib):
    task_map = {t.key: t for t in tasks}
    cores = admission_budget(list(task_map.values()), cores)
    rows, total = _simulate(task_map, profiles, cores, memory_mib)
    _print_dry_run(rows, total, cores, memory_mib)
    return 0 if len(rows) == len(task_map) else 1


def run(
    tasks: Iterable[Task],
    root: Path,
    dry_run: bool = False,
    retry_failed: bool = False,
    max_active: int = CPU_BUDGET,
    status_dir: Path | None = None,
    status_interval_s: float = 15.0,
    telemetry_interval_s: float = 60.0,
) -> int:
    """Run a prefiltered CPU task DAG and return 0 on success, nonzero on failure.

    A whole invocation owns ``root/.pool.lock``.  Multiple batches may therefore
    be merged into one task iterable and share the same container lock.
    """
    task_list = list(tasks)
    root = Path(root)
    obs_dir = Path(status_dir) if status_dir is not None else root
    errors = _validate(task_list)
    if errors:
        for error in errors:
            print(f"POOL CONFIG ERROR: {error}")
        return 2
    if type(max_active) is not int or not 1 <= max_active <= CPU_BUDGET:
        print(f"POOL CONFIG ERROR: max_active must be an integer in [1, {CPU_BUDGET}]")
        return 2
    task_map = {task.key: task for task in task_list}

    try:
        cores, total_mib = capacity()
        used_mib = working_set()
    except (OSError, ValueError) as exc:
        print(f"POOL CAPACITY ERROR: {exc}")
        return 2
    usable_cores = admission_budget(task_list, min(max_active, cores))
    profiling = os.environ.get("LEO_PROFILE_REPLAY") == "1"
    # Reserve at least 1/16 of the container even for memory-bound pools.
    safety = max(_SAFETY_MIB, total_mib // 16)
    profiles = _ProfileSnapshot(load_profiles(root))
    if dry_run:
        return forecast(task_list, profiles, usable_cores, max(0, total_mib - used_mib - safety))

    root.mkdir(parents=True, exist_ok=True)
    obs_dir.mkdir(parents=True, exist_ok=True)
    try:
        lock_context = exclusive(root / ".pool.lock")
        lock_handle = lock_context.__enter__()
    except RuntimeError as exc:
        print(f"POOL LOCK BUSY: {exc}")
        return 3
    try:
        state = _load_state(root)
        prior = {key: row.get("failure_class") for key, row in state["tasks"].items() if row.get("status") == "failed"}
        statuses: dict[str, str] = {}
        profiles = _ProfileSnapshot(load_profiles(root))
        retry_floors: dict[str, int] = {}
        retried: set[str] = set()
        for task in task_list:
            if not retry_failed and task.key in prior and prior[task.key] != "dependency_error":
                statuses[task.key] = "failed"
                record = dict(state["tasks"][task.key])
                record["status"] = "failed"
                record["skipped_existing_failure"] = True
                state["tasks"][task.key] = record
            else:
                statuses[task.key] = "pending"
        active: dict[str, _Running] = {}
        stop = False
        ready_since: dict[str, float] = {}
        run_started = time.monotonic()
        completed_core_s = 0.0
        last_status_ts = 0.0
        last_telemetry_ts = 0.0
        prev_nr_throttled, prev_throttled_t = _cpu_stat()

        def emit_observability(now_ts: float, used_now: int, reserve_now: int, free_now: int,
                               ready_count: int, idle_reason: str, groups_now: Mapping[int, int],
                               *, force: bool = False) -> None:
            nonlocal last_status_ts, last_telemetry_ts, prev_nr_throttled, prev_throttled_t
            need_status = force or (status_interval_s > 0 and now_ts - last_status_ts >= status_interval_s)
            need_tel = force or (telemetry_interval_s > 0 and now_ts - last_telemetry_ts >= telemetry_interval_s)
            if not need_status and not need_tel:
                return
            elapsed_s = max(1e-3, now_ts - run_started)
            active_core_s = sum(max(0.0, now_ts - r.started) for r in active.values())
            effective_cores = (completed_core_s + active_core_s) / elapsed_s
            done_n = sum(1 for st in statuses.values() if st == "completed")
            fail_n = sum(1 for st in statuses.values() if st == "failed")
            pend_n = sum(1 for st in statuses.values() if st == "pending")
            wait_dep_n = max(0, pend_n - ready_count)
            stages: dict[str, dict[str, int]] = {}
            rem_core_s = 0.0
            for t in task_list:
                b = _stage_bucket(t)
                slot = stages.setdefault(b, {"done": 0, "running": 0, "pending": 0, "failed": 0, "total": 0})
                slot["total"] += 1
                st = statuses.get(t.key, "pending")
                if st == "completed":
                    slot["done"] += 1
                elif st == "running":
                    slot["running"] += 1
                    est_w = estimate(t, profiles)[1]
                    rem_core_s += max(5.0, est_w - (now_ts - active[t.key].started)) if t.key in active else est_w
                elif st == "failed":
                    slot["failed"] += 1
                else:
                    slot["pending"] += 1
                    rem_core_s += estimate(t, profiles)[1]
            eff_div = max(1.0, effective_cores if completed_core_s > 0 else float(max(1, len(active))))
            eta_s = round(rem_core_s / eff_div, 1) if (pend_n or active) else 0.0
            cur_thr, cur_thr_t = _cpu_stat()
            d_thr = max(0, cur_thr - prev_nr_throttled)
            d_thr_t = max(0, cur_thr_t - prev_throttled_t)
            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if need_status:
                last_status_ts = now_ts
                running_rows = [
                    {
                        "key": r.task.key,
                        "stage": _stage_bucket(r.task),
                        "scale": r.task.scale,
                        "elapsed_s": round(now_ts - r.started, 1),
                        "est_wall_s": round(estimate(r.task, profiles)[1], 1),
                        "rss_mib": groups_now.get(r.process.pid, r.peak_mib),
                        "est_mib": r.estimate_mib,
                        "memory_family": r.task.memory_family,
                        **r.reservation,
                    }
                    for r in sorted(active.values(), key=lambda x: x.started)
                ]
                status_doc = {
                    "updated_at_utc": now_iso,
                    "elapsed_s": round(elapsed_s, 1),
                    "eta_s": eta_s,
                    "counts": {
                        "total": len(task_list),
                        "completed": done_n,
                        "running": len(active),
                        "ready": ready_count,
                        "waiting_dep": wait_dep_n,
                        "failed": fail_n,
                    },
                    "stages": stages,
                    "resources": {
                        "active_workers": len(active),
                        "usable_cores": usable_cores,
                        "cgroup_cores": cores,
                        "avg_effective_cores": round(effective_cores, 2),
                        "completed_core_hours": round(completed_core_s / 3600.0, 3),
                        "used_mib": used_now,
                        "total_mib": total_mib,
                        "cgroup_working_set_mib": used_now,
                        "reserved_growth_mib": reserve_now,
                        "growth_reserve_mib": reserve_now,
                        "free_mib": free_now,
                        "cgroup_throttled_delta": d_thr,
                        "cgroup_throttled_time_delta": d_thr_t,
                    },
                    "idle_reason": idle_reason,
                    "running_tasks": running_rows,
                }
                _atomic_json(obs_dir / "pool_status.json", status_doc)
            if need_tel:
                last_telemetry_ts = now_ts
                prev_nr_throttled, prev_throttled_t = cur_thr, cur_thr_t
                row = {
                    "ts": now_iso,
                    "elapsed_s": round(elapsed_s, 1),
                    "done": done_n,
                    "total": len(task_list),
                    "running": len(active),
                    "ready": ready_count,
                    "failed": fail_n,
                    "usable_cores": usable_cores,
                    "eff_cores": round(effective_cores, 2),
                    "used_mib": used_now,
                    "free_mib": free_now,
                    "cgroup_working_set_mib": used_now,
                    "reserved_growth_mib": reserve_now,
                    "thr_delta": d_thr,
                    "eta_s": eta_s,
                    "idle_reason": idle_reason,
                }
                try:
                    with (obs_dir / "pool_telemetry.jsonl").open("a", encoding="utf-8") as tf:
                        tf.write(json.dumps(row, ensure_ascii=False) + "\n")
                except OSError:
                    pass
                print(
                    f"[pool {now_iso}] done={done_n}/{len(task_list)} fail={fail_n} "
                    f"active={len(active)}/{usable_cores} eff={effective_cores:.1f}c "
                    f"ram={used_now/1024:.1f}/{total_mib/1024:.1f}GiB free={free_now/1024:.1f}GiB "
                    f"cgroup_working_set_mib={used_now} reserved_growth_mib={reserve_now} "
                    f"thr+={d_thr} eta={eta_s/60:.1f}m reason={idle_reason}",
                    flush=True,
                )

        def request_stop(signum, frame):
            nonlocal stop
            stop = True

        old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            while True:
                if stop:
                    for running in active.values():
                        terminate_group(running.process)
                        running.handle.close()
                        statuses[running.task.key] = "failed"
                        state["tasks"][running.task.key] = {
                            "status": "failed",
                            "failure_class": "signal_error",
                            "detail": "scheduler interrupted",
                            "log": str(running.task.log),
                            "peak_rss_mib": running.peak_mib,
                            "finished_at": datetime.now(timezone.utc).isoformat(),
                        }
                    active.clear()
                    _save_state(root, state)
                    _write_failures(root, state)
                    break
                groups = _process_groups(wanted={r.process.pid for r in active.values()}) if active else {}
                for running in active.values():
                    rss = groups.get(running.process.pid, 0)
                    running.peak_mib = max(running.peak_mib, rss)
                    running.valid_polls = running.valid_polls + 1 if rss > 0 else 0
                    if profiling and rss:
                        running.rss_samples.append((round(time.monotonic(), 4), rss))

                for key, running in list(active.items()):
                    rc = running.process.poll()
                    timed_out = rc is None and time.monotonic() - running.started >= running.task.timeout
                    if timed_out:
                        terminate_group(running.process)
                        rc = running.process.returncode
                    if rc is None:
                        if not groups.get(running.process.pid):
                            running.incomplete = True
                        continue
                    running.handle.close()
                    del active[key]
                    wall = time.monotonic() - running.started
                    if profiling:
                        _atomic_json(running.task.log.with_suffix(".rss.json"), {
                            "started_mono": running.started, "wall_s": wall,
                            "estimate_mib": running.estimate_mib,
                            "samples_mono_mib": running.rss_samples,
                        })
                    log_text = _log_tail(running.task.log)
                    oom_delta = max(0, _oom_kill_count() - running.oom_before) if rc in (-9, 137) else 0
                    if rc == 0 and not timed_out:
                        statuses[key] = "completed"
                        completed_core_s += wall
                        state["tasks"][key] = {
                            "status": "completed",
                            "kind": running.task.kind,
                            "scale": running.task.scale,
                            "packets": running.task.packets,
                            "peak_rss_mib": running.peak_mib,
                            "wall_s": round(wall, 3),
                            "log": str(running.task.log),
                            "finished_at": datetime.now(timezone.utc).isoformat(),
                        }
                        if not key.endswith("-finalize"):
                            _record_profile(root, running.task, running.peak_mib, wall,
                                            incomplete=running.incomplete)
                            profiles = _ProfileSnapshot(load_profiles(root))
                    else:
                        classification = failure_class(
                            rc,
                            log_text,
                            oom_delta=oom_delta,
                            timed_out=timed_out,
                            interrupted=stop,
                        )
                        if classification == "oom":
                            observed = max(running.peak_mib, running.estimate_mib)
                            _record_oom(root, running.task, observed)
                            profiles = _ProfileSnapshot(load_profiles(root))
                        if classification in _RETRIABLE and key not in retried:
                            retried.add(key)
                            retry_floors[key] = math.ceil(running.estimate_mib * 1.5)
                            statuses[key] = "pending"
                            ready_since[key] = time.monotonic()
                            print(f"RETRY {key} class={classification} estimate_mib={retry_floors[key]}", flush=True)
                        else:
                            statuses[key] = "failed"
                            state["tasks"][key] = {
                                "status": "failed",
                                "failure_class": classification,
                                "detail": " | ".join(log_text.splitlines()[-6:])[-1500:],
                                "returncode": rc,
                                "log": str(running.task.log),
                                "peak_rss_mib": running.peak_mib,
                                "wall_s": round(wall, 3),
                                "finished_at": datetime.now(timezone.utc).isoformat(),
                            }
                            print(f"FAILED {key} class={classification} rc={rc} log={running.task.log}", flush=True)
                    _save_state(root, state)
                    _write_failures(root, state)

                if active:
                    # A container-wide event outside this polling window is not
                    # evidence for another task killed hours later.
                    observed_oom = _oom_kill_count()
                    for item in active.values():
                        if item.process.poll() is None:
                            item.oom_before = observed_oom

                # Resolve dependencies that can never become ready.
                progress = True
                while progress:
                    progress = False
                    for key, status in list(statuses.items()):
                        if status != "pending":
                            continue
                        condition, failed_dep = _dependency_condition(task_map[key], statuses, prior)
                        if condition == "failed":
                            statuses[key] = "failed"
                            state["tasks"][key] = {
                                "status": "failed",
                                "failure_class": "dependency_error",
                                "dependency": failed_dep,
                                "log": str(task_map[key].log),
                                "finished_at": datetime.now(timezone.utc).isoformat(),
                            }
                            print(f"FAILED {key} class=dependency_error dependency={failed_dep}")
                            progress = True

                free_cores = usable_cores - len(active)
                growth_reserve = _refresh_reservations(active, profiles, groups)
                total_effective_reserve = sum(
                    r.reservation.get("effective_estimate_mib", r.estimate_mib)
                    for r in active.values()
                )
                try:
                    used_mib = working_set()
                    if not 0 <= used_mib <= total_mib:
                        raise ValueError("working set outside container limit")
                    pressure = _under_pressure()
                except (OSError, ValueError) as exc:
                    print(f"POOL CAPACITY ERROR: {exc}", flush=True)
                    pressure = True
                    used_mib = total_mib
                # Never allow process-group sampling skew or shared pages
                # (measured > used_mib) to under-charge active reservations.
                effective_charge = max(used_mib + growth_reserve, total_effective_reserve)
                free_mib = 0 if pressure else max(0, total_mib - effective_charge - safety)
                candidates = [
                    task for task in task_map.values()
                    if statuses.get(task.key) == "pending"
                    and _dependency_condition(task, statuses, prior)[0] == "ready"
                ]
                now = time.monotonic()
                for task in candidates:
                    ready_since.setdefault(task.key, now)
                candidates.sort(
                    key=lambda task: (
                        (-10 if task.key.endswith("-finalize") else task.priority)
                        - min(9, int((now - ready_since[task.key]) // 60)),
                        -estimate(task, profiles)[1],
                        task.key,
                    )
                )
                started_this_cycle = False
                mem_blocked_need: int | None = None
                draining_need: int | None = None
                for task in candidates:
                    if free_cores <= 0:
                        break
                    live_mem, cand_wall = estimate(task, profiles)
                    floor = _estimate(task, profiles).oom_floor
                    task_memory = max(live_mem, floor, retry_floors.get(task.key, 0))
                    if draining_need is not None:
                        if (
                            task_memory >= min(draining_need // 2, 2049)
                            or cand_wall > 120.0
                        ):
                            continue
                        if task_memory > min(free_mib, 2048):
                            continue
                    elif task_memory > free_mib:
                        if mem_blocked_need is None:
                            mem_blocked_need = task_memory
                        if active and now - ready_since[task.key] >= 120:
                            # Drain only after a task has waited ready >= 120s;
                            # let genuinely light, short tasks backfill idle cores.
                            draining_need = task_memory
                        continue
                    log_path = _safe_log_path(task)
                    handle = log_path.open("wb")
                    environment = os.environ.copy()
                    environment.update(
                        {
                            "OMP_NUM_THREADS": "1",
                            "OPENBLAS_NUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1",
                            "NUMEXPR_NUM_THREADS": "1",
                        }
                    )
                    try:
                        process = subprocess.Popen(
                            list(task.command),
                            stdin=subprocess.DEVNULL,
                            stdout=handle,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                            env=environment,
                            pass_fds=(lock_handle.fileno(),),
                        )
                    except OSError as exc:
                        handle.close()
                        statuses[task.key] = "failed"
                        state["tasks"][task.key] = {
                            "status": "failed",
                            "failure_class": "command_error",
                            "detail": str(exc),
                            "log": str(task.log),
                            "finished_at": datetime.now(timezone.utc).isoformat(),
                        }
                        _save_state(root, state)
                        _write_failures(root, state)
                        continue
                    statuses[task.key] = "running"
                    active[task.key] = _Running(
                        task=task,
                        process=process,
                        handle=handle,
                        started=time.monotonic(),
                        estimate_mib=task_memory,
                        peak_mib=0,
                        oom_before=_oom_kill_count(),
                        retry_floor_mib=retry_floors.get(task.key, 0),
                    )
                    growth_reserve += _refresh_reservations(
                        {task.key: active[task.key]}, profiles, {}
                    )
                    free_cores -= 1
                    free_mib = max(0, free_mib - task_memory)
                    started_this_cycle = True
                    break  # re-sample after one launch (100 ms)

                if pressure:
                    idle_reason = "memory_pressure"
                elif len(active) >= usable_cores:
                    idle_reason = "saturated"
                elif started_this_cycle:
                    idle_reason = "launching"
                elif mem_blocked_need is not None:
                    idle_reason = f"mem_budget_wait(need={mem_blocked_need}MiB,free={free_mib}MiB)"
                elif not candidates:
                    has_pend = any(st == "pending" for st in statuses.values())
                    idle_reason = "dep_wait" if has_pend else ("tail_drain" if active else "done")
                else:
                    idle_reason = "idle"
                emit_observability(now, used_mib, growth_reserve, free_mib, len(candidates), idle_reason, groups)

                if not active and all(status in {"failed", "completed"} for status in statuses.values()):
                    emit_observability(now, used_mib, growth_reserve, free_mib, 0, "done", groups, force=True)
                    break
                if not active and not candidates:
                    emit_observability(now, used_mib, growth_reserve, free_mib, 0, "done", groups, force=True)
                    break
                if not active and candidates and not started_this_cycle:
                    blocked = ",".join(task.key for task in candidates)
                    print(f"POOL RESOURCE BLOCK: no pending task fits free_mib={free_mib} tasks={blocked}", flush=True)
                    emit_observability(now, used_mib, growth_reserve, free_mib, len(candidates), idle_reason, groups, force=True)
                    return 1
                time.sleep(0.1)
        finally:
            for running in active.values():
                terminate_group(running.process)
                running.handle.close()
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            _save_state(root, state)
            _write_failures(root, state)
        return 0 if all(status == "completed" for status in statuses.values()) else 1
    finally:
        lock_context.__exit__(None, None, None)


# The runner owns scientific identity, checkpoint validation and cell contents.
# The scheduler sees only the dependencies and resource requests.
def _training_state(er, directory, recipe):
    path = directory / "training.json"
    if not path.exists():
        return None, {}
    record = er._load_json(path)
    er._verify_seal(record)
    state = record["result"]
    if record["binding"] != er._sha256_value([recipe, state["input_binding"]]):
        raise er.ReceiptError("training stage belongs to another job")
    checkpoints = directory.parents[1] / "checkpoints"
    records = {role: state[role + "_checkpoint"] for role in ("best", "last")}
    for entry in state["validation_history"]:
        er._checkpoint_record_path(checkpoints, "validation", entry["checkpoint"])
    for role, item in records.items():
        er._checkpoint_record_path(checkpoints, role, item)
    return record["binding"], records


def _resource(case, fallback):
    from .design import _environment
    env = _environment(case, fallback)
    if env["scale"] == "tier3_tle":
        path = env["arguments"].get("tle_path")
        # The two placeholders name checksum-verified benchmark inputs.
        # For arbitrary paths count the same records as the scenario loader.
        if path == "${LEO_TLE_1584_PATH}":
            satellites = 1584
        elif path == "${LEO_TLE_PATH}":
            satellites = 360
        elif not path:
            raise ValueError("tier3_tle requires tle_path for admission")
        else:
            from .ephemeris import load_tle_file
            source = Path(path)
            large = os.environ.get("LEO_TLE_1584_PATH")
            if large and source.resolve() == Path(large).resolve():
                satellites = 1584
            else:
                satellites = len(load_tle_file(source))
    else:
        satellites = _SCALE_SATELLITES[env["scale"]]
    return satellites, env.get("packets", 0)


def _check_channel(output, channel):
    if channel not in {"dev", "canonical"}:
        raise ValueError("unknown execution channel")
    other = "dev" if channel == "canonical" else "canonical"
    if (output / ("channel-" + other)).exists():
        from .experiment_runner import ReceiptError
        raise ReceiptError("output channel mismatch")


def _memory_family(kind, size, scale, config, eval_cells=0, *, case=None):
    """Current kernel's chunked LocalCache, versioned independently of task names."""
    from .config import ORBITAL_UCB_ROUTES, _DEFAULTS
    from .experiment_runner import _deep_merge

    satellites, packets = size
    if packets <= 0 or scale not in (*_SCALE_SATELLITES, "tier3_tle"):
        return ""
    settings = _deep_merge(_DEFAULTS, config)
    control = settings["control"]
    routing = settings["routing"]
    # Ordinary local analytic selectors share storage. Keep policy-specific
    # tables (e.g. DDD and selective escape flow state) in separate classes.
    if routing in {"shortest_hop", "shortest_delay", "shortest_propagation",
                   *ORBITAL_UCB_ROUTES, "ddv", "ddv_causal_pred", "ddv_loop_escape"}:
        routing = "local"
    layout = {key: settings[key] for key in (
        "packet_pool_capacity", "max_pending_events", "granularity",
        "diag_track_packet_revisit", "tabu_history_mode", "tabu_history_len",
        "max_hops", "brace_history_len",
    )}
    # Packet arrival arrays scale with trace length even inside a single
    # legacy bucket (e.g. 1M and 5M packets). Separate implicit scenario
    # capacities from explicit overrides equal to the library defaults.
    layout.update(packets=packets, explicit=sorted(layout.keys() & config.keys()),
                  routing=routing, processing=settings["proc_delay_s"] > 0,
                  vis_k=control["vis_k"], enabled=control["enabled"],
                  telemetry=control["local_telemetry_mode"])
    # Scenario arguments can change cache reach, flow tables and ephemeris
    # length independently of config_overrides.
    arguments = getattr(case, "overrides", {})
    layout["scenario"] = getattr(case, "scenario", None)
    layout["scenario_layout"] = {key: arguments[key] for key in (
        "control_vis_k", "control_interval_s", "granularity", "proc_delay_s",
        "flow_count", "cities_csv", "duration_s", "tle_path", "hotspot_cells",
    ) if key in arguments}
    if kind != "analytic":
        learning = settings["learning"]
        layout.update(model=learning["model"], eval_cells=eval_cells,
                      diagnostics=learning.get("edge_kl_diagnostics", False))
        if kind == "train":
            layout.update(replay=learning["replay_capacity_per_agent"],
                          batch=learning["batch_size"])
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()[:20]
    orbit = "tle" if scale == "tier3_tle" else "walker"
    return (f"v2|{kind}|{satellites}|{orbit}|{_packet_bucket(packets)}|sparse|"
            f"ddv{int(control['enable_ddv'])}|{digest}")


def expand(plan_path, output, manifest, channel, timeout, *, local=False):
    import sys
    from dataclasses import replace
    from . import experiment_runner as er
    from .design import preflight
    _check_channel(output, channel)
    raw = er._load_json(plan_path)
    if any(j.get("device") != "cpu" for j in raw["jobs"]):
        raise er.PlanError("an explicit CPU device is required")
    plan = replace(er.parse_plan(raw), evaluation_workers=1)
    for job in plan.jobs:
        preflight(replace(plan, jobs=(job,)))
    raw_text = json.dumps(raw)
    if not local and "${LEO_TLE_PATH}" in raw_text:
        from .benchmark import tle_input
        tle_input()
    if not local and "${LEO_TLE_1584_PATH}" in raw_text:
        from .benchmark_v2 import tle_1584_input
        tle_1584_input()
    provenance = None if local else er._source_manifest_provenance(plan.source_commit, manifest)
    for index, job in enumerate(plan.jobs):
        recipe = er._recipe_id(plan, job, er._runner_sha256(),
                               er._recipe_provenance_identity(provenance) if provenance else None)
        prefix = output.parent.name + "-" + er._sha256_value([str(output), channel])[:10] + "-" + recipe[:16]
        directory = output / "stages" / recipe
        receipt = output / "receipts" / (recipe + ".json")
        learning_cfg = job.config_overrides.get("learning", {})
        if not isinstance(learning_cfg, Mapping):
            learning_cfg = {}
        model_cfg = learning_cfg.get("model", {})
        if not isinstance(model_cfg, Mapping):
            model_cfg = {}
        control_cfg = job.config_overrides.get("control", {})
        if not isinstance(control_cfg, Mapping):
            control_cfg = {}
        observation = model_cfg.get("observation", "def")
        ddv = "ddv1" if bool(control_cfg.get("enable_ddv", False)) else "ddv0"
        replay_raw = learning_cfg.get("replay_capacity_per_agent")
        if replay_raw is None:
            replay_bucket = "def"
        else:
            try:
                replay_value = int(replay_raw)
            except (TypeError, ValueError):
                replay_value = 0
            replay_bucket = "le32k" if 0 < replay_value <= 32768 else "gt32k"
        frozen_cells = len(plan.evaluation_cases) * len(plan.eval_seeds)
        def task(part, kind, size, deps=(), label=None, phase=None, cases=()):
            label = label or part
            key = prefix + "-" + label
            command = (sys.executable, "-B", "-m", "leo_fast.pool", str(plan_path),
                       str(output), str(manifest), channel, str(index), recipe, part)
            eval_cells = 0
            if kind == "eval_learned":
                eval_cells = frozen_cells if part == "frozen_eval" else 1
            tags = []
            if kind in ("train", "eval_learned"):
                tags.append(f"obs={observation}")
            tags.append(f"ddv={ddv}")
            rb = ""
            if kind == "train":
                rb = replay_bucket
                tags.append(f"rb={rb}")
            if kind == "eval_learned":
                if eval_cells == 1:
                    cell_tag = "c1"
                elif 2 <= eval_cells <= 4:
                    cell_tag = "c2_4"
                elif eval_cells >= 5:
                    cell_tag = "c5p"
                else:
                    cell_tag = "def"
                tags.append(f"cells={cell_tag}")
            # Mixed stages retain their full set of allocation classes.
            regimes = set()
            for case in cases or (job,):
                patch = er._deep_merge(job.config_overrides, getattr(case, "config_overrides", {}))
                scale = getattr(case, "scale", None) or job.scale
                case_size = _resource(case, job.scale) if len(cases) > 1 or part == "frozen_eval" else size
                regimes.add(_memory_family(kind, case_size, scale, patch, eval_cells, case=case))
            family = "+".join(sorted(regimes)) if "" not in regimes and phase else ""
            return Task(key, kind, *size, plan.priority, command, tuple(deps),
                        output / "logs" / (key + ".log"), timeout,
                        workload=f"{job.cohort}:{phase}:{size[1]}" if phase else "",
                        profile_tags=",".join(tags), eval_cells=eval_cells,
                        replay_bucket=rb, memory_family=family)

        if receipt.exists():
            saved = er._load_json(receipt)
            if saved.get("channel") != channel:
                raise er.ReceiptError("output channel mismatch")
            identity = saved["identity"]
            if provenance and identity["source_provenance"] != er._jsonable(provenance):
                raise er.ReceiptError("receipt provenance mismatch")
            expected_recipe = er._recipe_payload(plan, job, er._runner_sha256())
            if (
                identity["job"] not in (expected_recipe["job"], job.as_mapping())
                or identity["execution"] != expected_recipe["execution"]
            ):
                raise er.ReceiptError("receipt configuration mismatch")
            er._verify_receipt(receipt, expected_recipe_id=recipe, expected_identity=identity,
                               checkpoint_dir=output / "checkpoints",
                               expected_status="success" if job.kind == "train" else
                               ("skipped_unsupported_topology" if saved.get("skip") else "success"))
            continue
        size = _resource(job, job.scale)
        if job.kind == "analytic":
            yield task("analytic", "analytic", size, phase=f"{job.scenario}:{job.arm}")
            continue
        if job.kind == "frozen_eval":
            eval_sizes = [size] + [_resource(c.scenario, job.scale) for c in plan.evaluation_cases]
            frozen_size = tuple(map(max, zip(*eval_sizes)))
            yield task("frozen_eval", "eval_learned", frozen_size, phase=f"frozen:{job.scenario}:{job.arm}",
                       cases=tuple(c.scenario for c in plan.evaluation_cases))
            continue
        sizes = [size] + [_resource(c.scenario, job.scale)
                          for c in (*job.episode_cases, *plan.validation_cases)]
        size = tuple(map(max, zip(*sizes)))
        binding, records = _training_state(er, directory, recipe)
        deps = []
        if binding is None:
            train = task("train", "train", size, phase=f"fit:{plan.training.max_episodes}:{job.scenario}",
                         cases=(job, *(c.scenario for c in (*job.episode_cases, *plan.validation_cases))))
            yield train
            deps.append(train.key)
        cells = []
        for n, cell in enumerate(er._final_tasks(plan, job, output / "checkpoints", records)):
            if binding:
                key = er._cell_key(cell, binding)
                path = directory / "evaluation" / (key + ".json")
                if path.exists():
                    er._evaluate_cell(cell, directory, binding, None, None, require_cached=True)
                    continue
            item = task(str(n), "eval_learned", _resource(cell.get("eval_spec", job), job.scale), deps,
                        label=f"{cell['phase']}_{cell['seed']}_{n}", phase=cell["phase"],
                        cases=(cell.get("eval_spec", job),))
            cells.append(item.key)
            yield item
        yield task("finalize", "train", size, cells or deps)


def worker(plan_path, output, manifest, channel, index, recipe, part):
    from dataclasses import replace
    from . import experiment_runner as er
    if os.environ.get("LEO_CPU_POOL") != "1" or channel not in ("canonical", "dev"):
        raise RuntimeError("use the CPU pool entry point")
    output = Path(output)
    plan = replace(er.parse_plan(er._load_json(Path(plan_path))), evaluation_workers=1)
    er._force_single_thread_environment()
    spec = plan.jobs[int(index)]
    from .evaluation_inputs import stage
    explicit_cache = os.environ.get("LEO_FROZEN_CACHE")
    os.environ.pop("LEO_FROZEN_CACHE", None)
    if channel == "dev":
        replay = os.environ.get("LEO_PROFILE_REPLAY") == "1"
        if replay:
            os.environ["LEO_STAGE_LOG"] = "1"
        if part == "frozen_eval" or (part.isdecimal() and (replay or explicit_cache)):
            os.environ["LEO_FROZEN_CACHE"] = explicit_cache or str(output.resolve().parents[1] / ".frozen_inputs")
    if spec.kind in ("train", "frozen_eval"):
        with stage("torch_init"):
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
    provenance = er._source_manifest_provenance(plan.source_commit, manifest)
    source = er._recipe_provenance_identity(provenance)
    sha = er._runner_sha256()
    if spec.device != "cpu" or recipe != er._recipe_id(plan, spec, sha, source):
        raise er.PlanError("plan or source changed after preflight")
    identity = dict(er._recipe_payload(plan, spec, sha), source_provenance=provenance,
                    source_provenance_identity=source, recipe_id=recipe)
    output.mkdir(parents=True, exist_ok=True)
    _check_channel(output, channel)
    (output / ("channel-" + channel)).mkdir(exist_ok=True)
    for folder in ("receipts", "checkpoints"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    directory = output / "stages" / recipe
    if part.isdecimal():
        with stage("verify_training"):
            binding, records = _training_state(er, directory, recipe)
        if binding is None:
            raise er.ReceiptError("missing training dependency")
        runner, scenarios = er._resolve_runner_api(None), er._resolve_scenario_api(None)
        er._assert_runtime_origins(runner, scenarios, provenance)
        cell = list(er._final_tasks(plan, spec, output / "checkpoints", records))[int(part)]
        with stage("evaluation"):
            er._evaluate_cell(cell, directory, binding, runner, scenarios)
        return
    result = er._execute_job(dict(plan=plan, spec=spec, recipe_id=recipe,
                                  recipe_identity=identity, output_dir=str(output), pool_stage=part))
    if result["status"] == "failure":
        raise RuntimeError(result["traceback"])
    if result["status"] == "trained":
        _training_state(er, directory, recipe)
        return
    receipt = result["receipt"]
    if result["status"] != "resumed":
        receipt = result["receipt"] = er._seal_receipt(dict(receipt, channel=channel))
    if receipt.get("channel") != channel:
        raise er.ReceiptError("channel changed")
    with stage("persist_receipt"):
        er._persist_job_result(result)
    er._verify_receipt(Path(result["receipt_path"]), expected_recipe_id=recipe,
                       expected_identity=receipt["identity"], checkpoint_dir=output / "checkpoints",
                       expected_status=receipt["status"])


if __name__ == "__main__":
    import sys
    worker(*sys.argv[1:])
