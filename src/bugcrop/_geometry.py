"""Where each crop's window falls in the original image (SPEC §4.2). Pure, no I/O.

Notation: ``b`` is the organism's tight box (``w`` by ``h``), ``L = max(w, h)`` and the
padding is ``p = padding * L``. Windows have integer sides, at least the exact padded size
rounded up, placed so that the box is centered (within half a pixel).

* **Replaced background**: the padding is exact and the window may extend past the image,
  since the area outside is filled with the background like the rest of it.
* **Kept background**: the window never leaves the image. It shrinks to fit, then moves
  inside the image, so the organism stays whole but may be off center. If a square cannot
  hold the organism without leaving the image, the window is a rectangle instead.
"""

from __future__ import annotations

import math
from typing import NamedTuple

__all__ = ["BBox", "crop_window", "union"]

# Padding products such as 0.1 * 30 carry float noise (3.0000000000000004); without this the
# ceiling would add a pixel the user did not ask for.
_EPSILON = 1e-9


class BBox(NamedTuple):
    """A box in original image coordinates, in pixels; ``x1`` and ``y1`` are exclusive.

    A crop's ``region`` may extend past the image (negative or beyond its size) when the
    background is replaced.
    """

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        """The box width, ``x1 - x0``."""
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        """The box height, ``y1 - y0``."""
        return self.y1 - self.y0


def union(boxes: list[BBox]) -> BBox:
    """Return the smallest box holding every box."""
    if not boxes:
        raise ValueError("no boxes")
    return BBox(
        min(b.x0 for b in boxes),
        min(b.y0 for b in boxes),
        max(b.x1 for b in boxes),
        max(b.y1 for b in boxes),
    )


def _side(length: float) -> int:
    return math.ceil(length - _EPSILON)


def _place(start: int, end: int, side: int, limit: int | None) -> tuple[int, int]:
    """Center a window of ``side`` on ``[start, end)``, then move it inside ``[0, limit)``."""
    low = math.floor((start + end - side) / 2)
    if limit is not None:
        low = min(max(low, 0), limit - side)
    return low, low + side


def crop_window(
    box: BBox,
    image_size: tuple[int, int],
    *,
    padding: float,
    square: bool,
    keep_background: bool,
) -> BBox:
    """Return the window of the crop of ``box``.

    Parameters
    ----------
    box
        The organism's tight box (or the union of several), inside the image.
    image_size
        ``(width, height)`` of the original image.
    padding
        Fraction of the box's longer side added around it; ``>= 0``.
    square
        Whether the window should be square.
    keep_background
        True for ``Background.KEEP``: the window stays inside the image.

    Returns
    -------
    BBox
        The window, which always contains ``box``.
    """
    width, height = image_size
    if not (0 <= box.x0 < box.x1 <= width and 0 <= box.y0 < box.y1 <= height):
        raise ValueError(f"box {tuple(box)} is empty or outside the {width}x{height} image")
    if padding < 0 or not math.isfinite(padding):
        raise ValueError(f"padding must be a finite number >= 0, got {padding}")
    w, h = box.width, box.height
    longer = max(w, h)
    pad = padding * longer
    lengths = (longer, longer) if square else (w, h)
    sides = (_side(lengths[0] + 2 * pad), _side(lengths[1] + 2 * pad))

    if not keep_background:
        x0, x1 = _place(box.x0, box.x1, sides[0], None)
        y0, y1 = _place(box.y0, box.y1, sides[1], None)
        return BBox(x0, y0, x1, y1)

    if square and longer <= min(width, height):
        side = min(sides[0], width, height)
        sides = (side, side)
    else:  # a rectangle: a square would cut the organism or leave the image
        sides = (min(sides[0], width), min(sides[1], height))
    x0, x1 = _place(box.x0, box.x1, sides[0], width)
    y0, y1 = _place(box.y0, box.y1, sides[1], height)
    return BBox(x0, y0, x1, y1)
