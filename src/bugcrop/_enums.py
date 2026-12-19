"""Where the model runs."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["Device"]


class Device(StrEnum):
    """Where the model runs.

    Attributes
    ----------
    AUTO
        A GPU only where our benchmarks show it is faster than the CPU for the chosen quality
        level; the CPU otherwise.
    CPU
        The processor. Works everywhere.
    GPU
        The best accelerator on this machine: an NVIDIA GPU (CUDA, or TensorRT if installed),
        the GPU and Neural Engine of an Apple Silicon Mac (Core ML), or any GPU on Windows
        (DirectML). NVIDIA and Windows GPUs need a different ``onnxruntime`` package; when no
        accelerator is usable, :class:`~bugcrop.GPUUnavailableError` gives the exact command
        to install it.
    """

    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"
