"""Pin every native test to one V2.1 build before test modules import.

The editable ``leo-fast`` installation contains an older ``_leo_core`` shim.
Without this guard, pytest may import that shim for one module and the fresh
V2.1 extension for another, producing order-dependent failures.  Selection is
explicit and fails loudly rather than silently mixing builds.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent


def _select_native_extension() -> Path | None:
    configured = os.environ.get("LEO_NATIVE_EXTENSION")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f"LEO_NATIVE_EXTENSION does not exist: {path}")
        return path
    for relative in (
        "out/cpp20-v21-release/python",
        "out/v21-release/python",
        "out/m4-release/python",
        "out/cpp20-release/python",
    ):
        matches = sorted((_REPO_ROOT / relative).glob("_leo_core*.so"))
        if matches:
            return matches[0].resolve()
    return None


def _pin_native_extension() -> None:
    extension = _select_native_extension()
    if extension is None:
        return
    os.environ.setdefault("LEO_M4_EXTENSION", str(extension))
    build_dir = extension.parent.parent
    os.environ.setdefault("LEO_INFERENCE_PROBE", str(build_dir / "inference_probe"))
    os.environ.setdefault("LEO_GEOMETRY_PROBE", str(build_dir / "geometry_probe"))
    expected_abi = f"cpython-{sys.version_info.major}{sys.version_info.minor}"
    if expected_abi not in extension.name and ".abi3." not in extension.name:
        # A test subset using a different interpreter may only need pure-Python
        # modules; do not attempt an ABI-incompatible extension import.
        return
    existing = sys.modules.get("_leo_core")
    if existing is not None and getattr(existing, "__file__", None):
        if Path(existing.__file__).resolve() == extension:
            return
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
