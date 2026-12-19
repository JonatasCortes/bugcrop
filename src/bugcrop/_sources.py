"""Turn what ``Model.detect_many`` receives into a numbered, flat sequence of images.

Folders are expanded here, so the rest of the library only ever sees one image at a time,
with its position in the input and the subfolder to mirror when saving.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np
from PIL import Image

from bugcrop._imageio import EXTENSIONS

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["ImageInput", "Item", "Source", "expand", "is_image_input"]

ImageInput: TypeAlias = "str | os.PathLike[str] | Image.Image | NDArray[Any]"
Source: TypeAlias = "ImageInput | Iterable[ImageInput]"


@dataclass(frozen=True)
class Item:
    """One image of the input."""

    index: int  # position in the input, failures included
    payload: Path | Image.Image | NDArray[Any]
    # The subfolder below the input folder, mirrored on saving.
    folder: PurePath = field(default_factory=PurePath)

    @property
    def key(self) -> str | int:
        """How failures name the image: its path, or its index if it is in memory."""
        return str(self.payload) if isinstance(self.payload, Path) else self.index


def is_image_input(value: object) -> bool:
    """Whether ``value`` is one image rather than a collection of them."""
    return isinstance(value, (str, os.PathLike, Image.Image, np.ndarray))


def expand(source: object) -> Iterator[Item]:
    """Yield every image of ``source`` in order, numbering them.

    A folder is walked recursively, sorted by path, skipping hidden files and folders and
    files of other types. A ``str`` is always a path.

    Raises
    ------
    TypeError
        When an element is neither an image, a path nor an iterable of them; raised when the
        iteration reaches it.
    """
    for index, (payload, folder) in enumerate(_flatten(source, top=True)):
        yield Item(index, payload, folder)


def _flatten(
    source: object, *, top: bool
) -> Iterator[tuple[Path | Image.Image | NDArray[Any], PurePath]]:
    if isinstance(source, (str, os.PathLike)):
        path = Path(os.fspath(source))  # pyright: ignore[reportUnknownArgumentType]
        if path.is_dir():
            for file in _walk(path):
                yield file, file.parent.relative_to(path)
        else:
            yield path, PurePath()
    elif isinstance(source, (Image.Image, np.ndarray)):
        yield source, PurePath()  # pyright: ignore[reportUnknownVariableType]
    elif top and isinstance(source, Iterable):
        for element in cast("Iterable[object]", source):
            yield from _flatten(element, top=False)
    else:
        what = (
            "a path, an image, an array or an iterable of them"
            if top
            else ("a path, a PIL image or an array")
        )
        raise TypeError(f"expected {what}, got {type(source).__name__}")


def _walk(root: Path) -> list[Path]:
    """Every image file below ``root``, sorted by path."""
    found: list[Path] = []
    for folder, dirs, files in os.walk(root):
        base = Path(folder)
        dirs[:] = [d for d in dirs if not _hidden(base / d)]
        found.extend(
            base / f
            for f in files
            if Path(f).suffix.lower() in EXTENSIONS and not _hidden(base / f)
        )
    return sorted(found, key=lambda p: p.relative_to(root).parts)


def _hidden(path: Path) -> bool:
    if path.name.startswith("."):
        return True
    try:
        attributes: int = getattr(path.lstat(), "st_file_attributes", 0)  # Windows only
    except OSError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0))
