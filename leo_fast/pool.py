"""Cooperative Linux admission and process ownership for verified CPU plans."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

MIB = 1 << 20


def capacity(root=Path("/sys/fs/cgroup")):
    """Read the VM's namespaced cgroup root, never infer limits from host counts."""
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
    cores = int(quota) // int(period)
    if cores < 1 or not 0 < int(limit) < 2**60:
        raise ValueError("invalid or unbounded container quota")
    return min(20, cores), int(limit) // MIB


def working_set(root=Path("/sys/fs/cgroup")):
    v2 = (root / "memory.current").exists()
    directory = root if v2 else root / "memory"
    usage = int((directory / ("memory.current" if v2 else "memory.usage_in_bytes")).read_text())
    stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
    inactive = int(stats.get("inactive_file" if v2 else "total_inactive_file", 0))
    if usage < 0 or inactive < 0:
        raise ValueError("invalid memory counters")
    # Treat inconsistent readings conservatively.
    return (usage - (inactive if inactive <= usage else 0) + MIB - 1) // MIB


def reservation(pid, estimate, proc=Path("/proc")):
    """Credit only confirmed anonymous resident memory of the tracked process."""
    try:
        for line in (proc / str(pid) / "status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return max(0, estimate - max(0, int(line.split()[1])) // 1024)
    except (OSError, ValueError, IndexError):
        pass
    return estimate


def choose(pending, available_workers, available_mib, estimate):
    for index, item in enumerate(pending):
        if item[-1] <= available_workers and estimate(item[-1]) <= available_mib:
            return index
    return None


@contextmanager
def exclusive(path):
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another cooperating pool owns this VM") from exc
        yield lock


def terminate_group(process, grace=2.0):
    """Children are session leaders. Kill remaining group members even after leader exit."""
    if process.pid <= 1 or process.pid == os.getpgrp():
        raise ValueError("unsafe process group")
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        # Reap an exited leader first. Any remaining descendants retain the PGID.
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        process.wait()


@contextmanager
def supervise(active):
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig in old:
            signal.signal(sig, signal.SIG_IGN)
        try:
            for _, _, process, _, _ in active:
                terminate_group(process)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
