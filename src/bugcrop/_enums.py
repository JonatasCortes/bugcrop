"""Where the model runs."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["Device"]


class Device(StrEnum):
    """Where the model runs.

    Attributes
    ----------
    AUTO
        The default: currently the CPU, which works everywhere with the default installation.
        On an Apple Silicon Mac the CPU measured faster than the GPU for this model. A future
        version may choose a GPU where one is measured to be faster.
    CPU
        The processor. Works everywhere.
    GPU
        The best accelerator on this machine, tried in this order: an NVIDIA GPU (CUDA),
        the GPU and Neural Engine of an Apple Silicon Mac (Core ML), or any GPU on Windows
        (DirectML). NVIDIA and Windows GPUs need a different ``onnxruntime`` package; when no
        accelerator is usable, :class:`~bugcrop.GPUUnavailableError` gives the exact command
        to install it.
    """

    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"
