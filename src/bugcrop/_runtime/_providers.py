"""From ``Device`` to ONNX Runtime execution providers, and how to get a GPU runtime.

ONNX Runtime calls accelerators "execution providers"; none of their names reaches the public
interface. For ``Device.GPU`` the order is CUDA, Core ML, DirectML (SPEC §4.5; TensorRT
comes after the MVP).
"""

from __future__ import annotations

import platform
import shutil
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["CPU", "GPU_ORDER", "ProviderSpec", "gpu_candidates", "install_hint", "provider_spec"]

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
COREML = "CoreMLExecutionProvider"
DIRECTML = "DmlExecutionProvider"
GPU_ORDER = (CUDA, COREML, DIRECTML)
ProviderSpec = str | tuple[str, dict[str, Any]]

_CUDA_COMMAND = 'pip uninstall -y onnxruntime && pip install "onnxruntime-gpu[cuda,cudnn]"'
_DIRECTML_COMMAND = "pip uninstall -y onnxruntime && pip install onnxruntime-directml"


def gpu_candidates(available: list[str]) -> list[str]:
    """Return the accelerators to try for ``Device.GPU``, best first."""
    return [p for p in GPU_ORDER if p in available]


def provider_spec(provider: str, cache: Path) -> ProviderSpec:
    """Return ``provider`` with the options bugcrop runs it with."""
    if provider == COREML:
        return (
            COREML,
            {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": "ALL",
                # Core ML compiles the model on first use; the cache keeps that to once.
                "ModelCacheDirectory": str(cache / "coreml"),
            },
        )
    return provider


def install_hint(
    system: str | None = None, machine: str | None = None, nvidia: bool | None = None
) -> str:
    """Explain how to get an ONNX Runtime with GPU support on this machine (SPEC §6.3)."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    if nvidia is None:
        nvidia = shutil.which("nvidia-smi") is not None
    if nvidia:
        return f"NVIDIA GPU found: install the CUDA runtime with `{_CUDA_COMMAND}`."
    if system == "Windows":
        return f"Install the DirectML runtime, which works with any GPU: `{_DIRECTML_COMMAND}`."
    if system == "Darwin":
        if machine in {"arm64", "aarch64"}:
            return (
                "The standard onnxruntime includes Core ML on Apple Silicon; reinstall it with "
                "`pip install --force-reinstall onnxruntime`."
            )
        return "Intel Macs have no supported GPU runtime; use Device.CPU."
    return (
        "No NVIDIA GPU found (nvidia-smi is missing). With an NVIDIA GPU, install its driver "
        f"and then `{_CUDA_COMMAND}`; for AMD GPUs see "
        "https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html."
    )
