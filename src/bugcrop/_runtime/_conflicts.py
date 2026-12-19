"""Detect several ONNX Runtime packages installed at once (SPEC §6.3).

``onnxruntime``, ``onnxruntime-gpu`` and ``onnxruntime-directml`` all install the same module,
so with more than one the last installed silently wins. ``pip install -U bugcrop`` can bring
the CPU package back next to a GPU one, which quietly disables the GPU.
"""

from __future__ import annotations

import re
import warnings
from importlib import metadata

__all__ = ["installed_runtimes", "warn_if_conflicting"]

_RUNTIME = re.compile(r"onnxruntime(-[a-z0-9-]+)?")


def installed_runtimes() -> list[str]:
    """Names of the installed ONNX Runtime distributions, sorted."""
    names: set[str] = set()
    for distribution in metadata.distributions():
        name = (distribution.metadata["Name"] or "").lower().replace("_", "-")
        if _RUNTIME.fullmatch(name) and name != "onnxruntime-extensions":
            names.add(name)
    return sorted(names)


def warn_if_conflicting(runtimes: list[str] | None = None) -> None:
    """Emit a ``RuntimeWarning`` if more than one ONNX Runtime is installed."""
    runtimes = installed_runtimes() if runtimes is None else runtimes
    if len(runtimes) < 2:
        return
    keep = next((r for r in runtimes if r != "onnxruntime"), runtimes[0])
    warnings.warn(
        f"several ONNX Runtime packages are installed ({', '.join(runtimes)}) and only one "
        f"of them works. Fix: `pip uninstall -y {' '.join(runtimes)}` and then "
        f"`pip install {keep}`.",
        RuntimeWarning,
        stacklevel=3,
    )
