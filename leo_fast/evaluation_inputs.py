"""Batch-local frozen inputs. Never store models, RNGs or simulation state."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import tempfile
import time
from types import SimpleNamespace


@contextmanager
def stage(name):
    if os.environ.get("LEO_STAGE_LOG") != "1":
        yield
        return
    start, cpu = time.monotonic(), time.process_time()
    try:
        yield
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print("[profile]", json.dumps(dict(stage=name, started_mono=start,
              wall_s=time.monotonic()-start, cpu_s=time.process_time()-cpu,
              process_high_water_kib=rss // 1024 if sys.platform == "darwin" else rss)),
              flush=True)


# Each frozen evaluation owns its native copy. Recreate tuple rows only for
# convert_arrivals(), which still validates every field before simulation.
_RECORD = struct.Struct("<dIIQI")
_FIELDS = ("emit_time_s", "src_cell", "dst_cell", "bits", "flow_id")


class Packed:
    def __init__(self, data):
        if len(data) % _RECORD.size:
            raise ValueError("truncated frozen trace")
        self.data = data

    def __len__(self):
        return len(self.data) // _RECORD.size

    def __getitem__(self, part):
        start, stop, step = part.indices(len(self))
        if step != 1:
            raise ValueError("invalid trace slice")
        view = memoryview(self.data)[start*_RECORD.size:stop*_RECORD.size]
        return [dict(zip(_FIELDS, row)) for row in _RECORD.iter_unpack(view)]

    def native_rows(self):
        return list(_RECORD.iter_unpack(self.data))

    def counts(self):
        return len(self), sum(row[3] for row in _RECORD.iter_unpack(self.data))


def _write(path, key, metadata, rows):
    header = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            digest = hashlib.sha256(key.encode())
            def write(data):
                digest.update(data)
                tmp.write(data)
            write(struct.pack("<Q", len(header)))
            write(header)
            for row in rows:
                if (len(row) != 5 or type(row["emit_time_s"]) is not float
                        or any(type(row[k]) is not int for k in _FIELDS[1:])):
                    return False
                write(_RECORD.pack(row["emit_time_s"], row["src_cell"],
                                   row["dst_cell"], row["bits"], row["flow_id"]))
            tmp.write(digest.digest())
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
            return True
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _read(path, key):
    with path.open("rb") as src:
        length = src.read(8)
        n, = struct.unpack("<Q", length)
        remaining = os.fstat(src.fileno()).st_size - 40 - n
        if remaining < 0:
            raise ValueError("invalid frozen input length")
        header = src.read(n)
        data = src.read(remaining)
        digest = hashlib.sha256(key.encode())
        for part in (length, header, data):
            digest.update(part)
        if digest.digest() != src.read():
            raise ValueError("frozen input checksum mismatch")
    meta = json.loads(header)
    material = meta["material"]
    material["arrivals"] = Packed(data)
    eph, topo = material["ephemeris"], material["topology"]
    if eph is not None:
        from .ephemeris import EphemerisData
        import numpy as np
        eph = EphemerisData(**dict(eph, satellite_ids=tuple(eph["satellite_ids"]),
                                   start_utc=datetime.fromisoformat(eph["start_utc"]),
                                   ecef_km=np.asarray(eph["ecef_km"], dtype=np.float64)))
    if topo is not None:
        from .ephemeris import TopologyData
        topo = TopologyData(**topo)
    return SimpleNamespace(config=meta["config"], ephemeris=eph, topology=topo), material


def frozen_inputs(er, spec, seed, api, commit, root):
    """Only build_scenario arguments are shared. Apply policy overrides afresh."""
    def build():
        with stage("scenario_build"):
            bundle, config = er._materialize_bundle(
                spec, seed, api, validate_strict=False
            )
        with stage("normalize_inputs"):
            material = er._bundle_material(bundle, config)
        return bundle, config, material

    if not root or getattr(api, "__name__", "") != "leo_fast.scenarios":
        return build()
    args = er._scenario_overrides(spec)

    def file_digests():
        return {name: er._sha256_file(args[name]) for name in ("tle_path", "cities_csv")
                if args.get(name) is not None}

    files = file_digests()
    key = er._sha256_value(["frozen-v2", commit, spec.scenario, spec.scale,
                            spec.arm, seed, args, files])
    directory = Path(root)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / key
    with path.with_suffix(".lock").open("a") as lock:
        with stage("cache_wait"):
            fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with stage("cache_read"):
                bundle, material = _read(path, key)
                config = er._deep_merge(bundle.config, spec.config_overrides)
                if bundle.config["seed"] != seed:
                    raise ValueError("frozen input seed mismatch")
                config["seed"] = seed
            if file_digests() != files:
                raise ValueError("external scenario inputs changed during cache read")
            return bundle, config, material
        bundle, config, material = build()
        if file_digests() != files:
            raise ValueError("external scenario inputs changed during scenario build")
        with stage("cache_write"):
            meta = dict(config=er._jsonable(bundle.config),
                        material={k: v for k, v in material.items() if k not in ("arrivals", "config")})
            if not _write(path, key, meta, material["arrivals"]):
                print("[profile] unsupported trace representation, uncached", flush=True)
        return bundle, config, material
