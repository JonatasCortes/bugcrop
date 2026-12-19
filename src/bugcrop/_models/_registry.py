"""The models the library knows, read from ``_data/models.toml``.

Version 0.1 ships a single model, ``nano``. A new model, or a new version of one, is a new
entry in that file; the code that downloads and runs it does not change.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib import resources
from typing import Any

__all__ = ["DEFAULT", "ModelInfo", "model_info"]

DEFAULT = "nano"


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


def model_info(name: str = DEFAULT) -> ModelInfo:
    """Return the registry entry of ``name``."""
    registry = _registry()
    if name not in registry:
        raise KeyError(f"unknown model {name!r}; known: {', '.join(sorted(registry))}")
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
