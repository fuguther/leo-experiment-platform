"""Pin every native test to one V2.1 build before test modules import.

The editable ``leo-fast`` installation contains an older ``_leo_core`` shim.
Without this guard, pytest may import that shim for one module and the fresh
V2.1 extension for another, producing order-dependent failures.  Selection is
explicit and fails loudly rather than silently mixing builds.
"""

from __future__ import annotations

import importlib.util
from importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader, PathFinder
import os
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent


def _select_native_extension() -> Path | None:
    for variable in ("LEO_NATIVE_EXTENSION", "LEO_M4_EXTENSION"):
        configured = os.environ.get(variable)
        if not configured:
            continue
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f"{variable} does not exist: {path}")
        if path.name not in {f"_leo_core{suffix}" for suffix in EXTENSION_SUFFIXES}:
            raise RuntimeError(f"{variable} does not match this Python ABI: {path}")
        return path
    # Prefer an in-repo build over any editable install in site-packages: the
    # venv can carry an older shim. Sanitizer build slots require an explicit path.
    for relative in (
        "out/build-release/python",
        "out/cpp20-v21-release/python",
        "out/v21-release/python",
    ):
        for suffix in EXTENSION_SUFFIXES:
            path = _REPO_ROOT / relative / f"_leo_core{suffix}"
            if path.is_file():
                return path.resolve()
    found = PathFinder.find_spec("_leo_core")
    if found is not None and isinstance(found.loader, ExtensionFileLoader) and found.origin:
        return Path(found.origin).resolve()
    return None


def _pin_native_extension() -> None:
    extension = _select_native_extension()
    if extension is None:
        return
    build_dir = extension.parent.parent
    for variable, expected in (
        ("LEO_M4_EXTENSION", extension),
        ("LEO_INFERENCE_PROBE", build_dir / "inference_probe"),
        ("LEO_GEOMETRY_PROBE", build_dir / "geometry_probe"),
    ):
        configured = os.environ.get(variable)
        if configured and Path(configured).expanduser().resolve() != expected.resolve():
            raise RuntimeError(
                f"{variable} must come from the selected _leo_core build: {expected}"
            )
        os.environ[variable] = str(expected)
    existing = sys.modules.get("_leo_core")
    if existing is not None:
        existing_path = getattr(existing, "__file__", None)
        if existing_path and Path(existing_path).resolve() == extension:
            return
        if isinstance(getattr(existing, "__loader__", None), ExtensionFileLoader):
            raise RuntimeError(f"_leo_core from a different build is already loaded: {existing_path}")
    spec = importlib.util.spec_from_file_location("_leo_core", extension)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create import spec for native extension {extension}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_leo_core"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop("_leo_core", None)
        raise


_pin_native_extension()
