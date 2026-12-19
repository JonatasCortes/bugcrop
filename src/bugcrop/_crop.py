"""`Crop`: a picture cut from a photo around one organism, or around several.

The window comes from `_geometry.crop_window`, the pixels from `_compose.compose`, and the
file from `_imageio.write_image`, which carries over the original's ICC profile, DPI and
EXIF. The picture is made only when first used.
"""

from __future__ import annotations

import math
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, cast, final

from bugcrop._background import Background, parse_background
from bugcrop._compose import SoftMask, compose, hard, place
from bugcrop._geometry import crop_window, union
from bugcrop._imageio import format_of, write_image

if TYPE_CHECKING:
    import os

    import numpy as np
    from numpy.typing import NDArray
    from PIL import Image

    from bugcrop._geometry import BBox
    from bugcrop._imageio import Meta

__all__ = ["Crop", "make_crop"]


def _background(value: Background | str) -> Background:
    if isinstance(value, Background):
        return value
    if isinstance(cast("object", value), str):
        return parse_background(value)
    raise TypeError(
        f"background must be a Background or a string such as 'white', got {type(value).__name__}"
    )


def _padding(value: float) -> float:
    if isinstance(value, bool) or not isinstance(cast("object", value), int | float):
        raise TypeError(f"padding must be a number, got {type(value).__name__}")
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"padding must be a finite number >= 0, got {value}")
    return float(value)


@final
class Crop:
    """A picture cut from a photo around one organism, or around several.

    Attributes
    ----------
    region
        The crop's window in the photo, in pixels. With a replaced background it may reach
        past the photo's edges (the missing part is background).
    """

    def __init__(
        self,
        photo: Image.Image,
        meta: Meta,
        masks: list[SoftMask],
        region: BBox,
        background: Background,
    ) -> None:
        self.region = region
        self._photo = photo
        self._meta = meta
        self._masks = masks
        self._background = background

    @cached_property
    def image(self) -> Image.Image:
        """The picture: RGB, or RGBA with a transparent background."""
        return compose(self._photo, self.region, self._masks, self._background)

    @cached_property
    def mask(self) -> NDArray[np.bool_]:
        """The organisms' pixels over the crop (``height x width``)."""
        return hard(place(self._masks, self.region))

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the picture to ``path`` and return it as a `Path`.

        The format follows the extension: ``.png``, ``.jpg`` or ``.jpeg``, ``.webp``,
        ``.tif`` or ``.tiff``, ``.bmp``. Missing folders are created and an existing file
        is replaced. The photo's ICC profile, DPI and EXIF are kept.

        Raises
        ------
        ValueError
            For another extension, or a transparent crop saved as JPEG or BMP, which have
            no transparency.
        """
        target = Path(path)
        kind = format_of(target, transparent=self._background.transparent)
        return write_image(self.image, target, kind, self._meta)

    def __repr__(self) -> str:
        return f"Crop(region={self.region!r}, background={self._background!r})"


def make_crop(
    photo: Image.Image,
    meta: Meta,
    masks: list[SoftMask],
    *,
    padding: float,
    background: Background | str,
    square: bool,
) -> Crop:
    """Check the crop options and cut ``masks`` (one organism or several) from ``photo``.

    Raises
    ------
    TypeError, ValueError
        For an option of the wrong type or out of range, or no organism at all.
    """
    if not masks:
        raise ValueError("there is no organism to crop")
    chosen = _background(background)
    margin = _padding(padding)
    if not isinstance(cast("object", square), bool):
        raise TypeError(f"square must be True or False, got {type(square).__name__}")
    region = crop_window(
        union([m.box for m in masks]),
        photo.size,
        padding=margin,
        square=square,
        keep_background=chosen.keeps_original,
    )
    return Crop(photo, meta, masks, region, chosen)
