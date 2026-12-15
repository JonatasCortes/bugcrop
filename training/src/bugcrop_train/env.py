"""Detect where the code runs (local machine, Kaggle, Colab) and describe the hardware.

Only paths and hardware detection depend on the environment; every other module is
identical everywhere.
"""

from __future__ import annotations

import os
import platform
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

Environment = Literal["kaggle", "colab", "local"]


def detect() -> Environment:
    """Return the environment the process runs in."""
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or find_spec("google.colab") is not None:
        return "colab"
    return "local"


def workdir() -> Path:
    """Directory for outputs that must survive the session (results, checkpoints)."""
    env = detect()
    if env == "kaggle":
        return Path("/kaggle/working")
    if env == "colab":
        return Path("/content")
    return Path.cwd() / "runs"


def scratch() -> Path:
    """Directory for large temporary files (synthetic datasets, exports)."""
    env = detect()
    if env == "kaggle":
        path = Path("/kaggle/tmp")
    elif env == "colab":
        path = Path("/content/tmp")
    else:
        path = Path(tempfile.gettempdir()) / "bugcrop-train"
    path.mkdir(parents=True, exist_ok=True)
    return path


def torch_device() -> str:
    """Best available torch device: ``cuda``, ``mps`` or ``cpu``."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware() -> dict[str, Any]:
    """Describe the machine, for benchmark reports."""
    import torch

    info: dict[str, Any] = {
        "environment": detect(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": torch_device(),
    }
    if torch.cuda.is_available():
        info["gpus"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1),
            }
            for i in range(torch.cuda.device_count())
        ]
    return info
