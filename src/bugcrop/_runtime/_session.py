"""Create the ONNX Runtime session for a model on the requested device.

``onnxruntime`` is imported here, only when a session is created, so ``import bugcrop`` stays
light. A GPU session is accepted only if ONNX Runtime really runs it on that accelerator:
when a GPU's libraries are missing it falls back to the CPU with no more than a log line,
and a silent fallback would break the promise of ``Device.GPU``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from bugcrop._enums import Device
from bugcrop._errors import GPUUnavailableError
from bugcrop._runtime._conflicts import warn_if_conflicting
from bugcrop._runtime._providers import (
    CPU,
    DIRECTML,
    gpu_candidates,
    install_hint,
    provider_spec,
)

if TYPE_CHECKING:
    from pathlib import Path

    import onnxruntime as ort

__all__ = ["create_session"]

log = logging.getLogger("bugcrop")


def _options(provider: str) -> ort.SessionOptions:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3  # errors only: the fallback is checked below, not logged
    if provider == DIRECTML:  # DirectML supports neither memory patterns nor parallel runs
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options


def create_session(model: Path, device: Device, cache: Path) -> ort.InferenceSession:
    """Return a session for ``model`` on ``device``.

    Raises
    ------
    GPUUnavailableError
        For ``Device.GPU`` when no accelerator can run the model.
    """
    import onnxruntime as ort

    warn_if_conflicting()
    if device is not Device.GPU:  # AUTO means the CPU until benchmarks say otherwise
        return ort.InferenceSession(str(model), _options(CPU), providers=[CPU])

    candidates = gpu_candidates(ort.get_available_providers())
    if not candidates:
        raise GPUUnavailableError(
            f"Device.GPU was requested but this ONNX Runtime ({ort.__version__}) has no GPU "
            f"support. {install_hint()}"
        )
    failures: list[str] = []
    for provider in candidates:
        try:
            session = ort.InferenceSession(
                str(model), _options(provider), providers=[provider_spec(provider, cache), CPU]
            )
        except Exception as error:  # a broken driver or library: try the next one
            failures.append(f"{provider}: {error}")
            continue
        if provider in session.get_providers():
            log.info("running on %s", provider)
            return session
        failures.append(f"{provider}: not usable on this machine (missing libraries?)")
    raise GPUUnavailableError(
        "Device.GPU was requested but no accelerator could run the model ("
        + "; ".join(failures)
        + f"). {install_hint()}"
    )
