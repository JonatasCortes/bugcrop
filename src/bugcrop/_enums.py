"""Quality levels and devices."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["Device", "Quality"]


class Quality(StrEnum):
    """How much time to spend per image, from fastest to most accurate.

    Every level finds organisms in large images (drawers, trays, traps) by also looking at
    overlapping tiles when the whole image suggests small organisms.

    Attributes
    ----------
    FAST
        Smallest model. Meant for modest CPUs; favors speed.
    BALANCED
        The default. Good on a CPU and on a GPU; refines each organism's outline.
    ACCURATE
        Larger model; a GPU is recommended.
    MAXIMUM
        Largest model, with test-time augmentation and a dedicated outline refiner. Meant for
        a powerful GPU.
    """

    FAST = "fast"
    BALANCED = "balanced"
    ACCURATE = "accurate"
    MAXIMUM = "maximum"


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
