"""Turn a window of the image and organism masks into a crop (SPEC §4.3).

Masks are *soft*: the model's probability per pixel, in ``[0, 1]``, stored over each
organism's tight box. With a replaced background the probability is the alpha (or the
weight of the blend with the background color), so outlines come out smooth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bugcrop._background import Background
    from bugcrop._geometry import BBox

__all__ = ["SoftMask", "compose", "hard", "place"]

# A pixel belongs to the organism when the model is at least this sure.
HARD = 0.5


@dataclass(frozen=True)
class SoftMask:
    """An organism's probability per pixel over its tight ``box`` (float32, ``h x w``)."""

    box: BBox
    alpha: NDArray[np.float32]

    def __post_init__(self) -> None:
        if self.alpha.shape != (self.box.height, self.box.width):
            raise ValueError(
                f"mask of shape {self.alpha.shape} does not match a "
                f"{self.box.width}x{self.box.height} box"
            )


def place(masks: list[SoftMask], window: BBox) -> NDArray[np.float32]:
    """Return the masks' union (pixel-wise maximum) over ``window``; zero elsewhere."""
    out = np.zeros((window.height, window.width), dtype=np.float32)
    for mask in masks:
        x0, y0 = max(mask.box.x0, window.x0), max(mask.box.y0, window.y0)
        x1, y1 = min(mask.box.x1, window.x1), min(mask.box.y1, window.y1)
        if x0 >= x1 or y0 >= y1:
            continue
        source = mask.alpha[
            y0 - mask.box.y0 : y1 - mask.box.y0, x0 - mask.box.x0 : x1 - mask.box.x0
        ]
        target = out[y0 - window.y0 : y1 - window.y0, x0 - window.x0 : x1 - window.x0]
        np.maximum(target, source, out=target)
    return out


def hard(alpha: NDArray[np.float32]) -> NDArray[np.bool_]:
    """Return the pixels that belong to the organism."""
    return alpha >= HARD


def _window_pixels(image: Image.Image, window: BBox) -> NDArray[np.uint8]:
    """Return the RGB pixels under ``window``; zero where it leaves the image."""
    out = np.zeros((window.height, window.width, 3), dtype=np.uint8)
    x0, y0 = max(window.x0, 0), max(window.y0, 0)
    x1, y1 = min(window.x1, image.width), min(window.y1, image.height)
    if x0 < x1 and y0 < y1:
        part = np.asarray(image.crop((x0, y0, x1, y1)).convert("RGB"))
        out[y0 - window.y0 : y1 - window.y0, x0 - window.x0 : x1 - window.x0] = part
    return out


def compose(
    image: Image.Image, window: BBox, masks: list[SoftMask], background: Background
) -> Image.Image:
    """Return the crop of ``image`` under ``window``.

    Parameters
    ----------
    image
        The original image, RGB.
    window
        The crop's window; it may leave the image only when the background is replaced.
    masks
        The organisms that stay when the background is replaced (one for a single crop, all
        of them for the image's crop). Unused with ``Background.KEEP``.
    background
        What replaces the background.

    Returns
    -------
    PIL.Image.Image
        RGB, or RGBA for ``Background.TRANSPARENT``.
    """
    if background.keeps_original:
        if window.x0 < 0 or window.y0 < 0 or window.x1 > image.width or window.y1 > image.height:
            raise ValueError("a window with the original background must stay inside the image")
        return image.crop((window.x0, window.y0, window.x1, window.y1)).convert("RGB")
    pixels = _window_pixels(image, window)
    alpha = place(masks, window)
    if background.transparent:
        rgba = np.dstack([pixels, np.round(alpha * 255).astype(np.uint8)])
        return Image.fromarray(rgba, "RGBA")
    color = np.array(background.color, dtype=np.float32)
    weight = alpha[..., None]
    blended = pixels.astype(np.float32) * weight + color * (1 - weight)
    return Image.fromarray(np.round(blended).astype(np.uint8), "RGB")
