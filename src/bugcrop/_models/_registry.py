"""The models the library knows, read from ``_data/models.toml``.

A new model, or a new version of one, is a new entry in that file; the code that
downloads and runs it does not change.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib import resources
from typing import Any, cast

__all__ = ["DEFAULT", "ModelInfo", "model_info", "model_names"]

DEFAULT = "nano"  # what the command line uses when no model is named


@dataclass(frozen=True)
class ModelInfo:
    """Where a model comes from and how to feed it."""

    name: str
    file: str
    url: str
    sha256: str
    size: int
    license: str
    input: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    tile: int


def _registry() -> dict[str, Any]:
    text = resources.files("bugcrop._data").joinpath("models.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)


def model_names() -> list[str]:
    """Return the names of every model the library knows, sorted."""
    return sorted(_registry())


def model_info(name: str) -> ModelInfo:
    """Return the registry entry of ``name``.

    Raises
    ------
    TypeError
        If ``name`` is not a string.
    ValueError
        If no model has that name; the message lists the known ones.
    """
    if not isinstance(cast("object", name), str):
        raise TypeError(f"a model name must be a string, got {type(name).__name__}")
    registry = _registry()
    if name not in registry:
        raise ValueError(f"unknown model {name!r}; available: {', '.join(sorted(registry))}")
    entry = registry[name]
    return ModelInfo(
        name=name,
        file=entry["file"],
        url=entry["url"],
        sha256=entry["sha256"],
        size=entry["size"],
        license=entry["license"],
        input=entry["input"],
        mean=tuple(entry["mean"]),
        std=tuple(entry["std"]),
        tile=entry["tile"],
    )
