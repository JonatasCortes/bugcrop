"""Where the model runs."""

from __future__ import annotations

from enum import StrEnum
from typing import cast

__all__ = ["Device", "parse_device"]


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


def parse_device(value: Device | str) -> Device:
    """Return the `Device` that ``value`` names: a `Device` or its name, such as ``"gpu"``.

    Raises
    ------
    TypeError
        If ``value`` is neither a `Device` nor a string.
    ValueError
        If the string names no device.
    """
    if not isinstance(cast("object", value), str):
        raise TypeError(f"device must be a Device or a string, got {type(value).__name__}")
    try:
        return Device(value.strip().lower())
    except ValueError:
        choices = ", ".join(repr(d.value) for d in Device)
        raise ValueError(f"unknown device {value!r}; use one of {choices}") from None
