"""Instances with masks stored inside their boxes, and the overlaps between them.

An image may hold hundreds of organisms, some of them hundreds of megapixels wide, so a
mask is kept only inside its box and costs memory proportional to the organism. Boxes are
``(x0, y0, x1, y1)`` integer pixels with exclusive ``x1``/``y1``.

Masks travel in files as run lengths over the box, row by row, starting with a run of
background (which may be empty); reference polygons are drawn into masks of the same
kind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from collections.abc import Sequence

Box = tuple[int, int, int, int]
Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class Instance:
    box: Box
    mask: Mask  # shape (y1 - y0, x1 - x0)
    score: float = 1.0

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))

    @property
    def side(self) -> float:
        """Square root of the area: the size the benchmark's minimum is measured in."""
        return math.sqrt(self.area)


def trimmed(mask: Mask, x0: int, y0: int, score: float = 1.0) -> Instance | None:
    """Wrap ``mask`` placed at ``(x0, y0)``, trimmed to its pixels; None if it is empty."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    box = (x0 + left, y0 + top, x0 + right, y0 + bottom)
    return Instance(box, mask[top:bottom, left:right].copy(), score)


def from_polygons(polygons: Sequence[Sequence[float]], width: int, height: int) -> Instance | None:
    """Draw COCO polygons (flat ``x, y, x, y...`` lists) into an instance of the image.

    Parts outside the image are cut off; None if nothing is left.
    """
    shapes = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polygons if len(p) >= 6]
    if not shapes:
        return None
    points = np.concatenate(shapes)
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    x0, y0 = max(0, math.floor(low[0])), max(0, math.floor(low[1]))
    x1 = min(width, math.ceil(high[0]) + 1)
    y1 = min(height, math.ceil(high[1]) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    canvas = Image.new("1", (x1 - x0, y1 - y0))
    draw = ImageDraw.Draw(canvas)
    for shape in shapes:
        draw.polygon([(float(x) - x0, float(y) - y0) for x, y in shape], fill=1, outline=1)
    return trimmed(np.asarray(canvas, dtype=bool), x0, y0)


def encode(mask: Mask) -> list[int]:
    """Run lengths of ``mask`` row by row, starting with background."""
    flat = mask.reshape(-1)
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(bounds).tolist()
    return [0, *runs] if flat.size and flat[0] else runs


def decode(runs: Sequence[int], height: int, width: int) -> Mask:
    """Inverse of `encode`."""
    values = np.arange(len(runs)) % 2 == 1
    flat = np.repeat(values, np.asarray(runs, dtype=np.int64))
    if flat.size != height * width:
        raise ValueError(f"runs cover {flat.size} pixels, the box {height * width}")
    return flat.reshape(height, width)


def to_json(instance: Instance) -> dict[str, object]:
    return {
        "score": round(instance.score, 5),
        "box": list(instance.box),
        "runs": encode(instance.mask),
    }


def from_json(data: dict[str, object]) -> Instance:
    x0, y0, x1, y1 = (int(v) for v in data["box"])  # type: ignore[attr-defined]
    runs: list[int] = data["runs"]  # type: ignore[assignment]
    return Instance((x0, y0, x1, y1), decode(runs, y1 - y0, x1 - x0), float(data["score"]))  # type: ignore[arg-type]


def from_coco_counts(box: Sequence[int], counts: Sequence[int], score: float = 1.0) -> Instance:
    """Read a box-local mask stored as COCO uncompressed run lengths (column by column)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    columns = decode(counts, x1 - x0, y1 - y0)
    return Instance((x0, y0, x1, y1), columns.T.copy(), score)


def box_iou(a: Box, b: Box) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def mask_iou(a: Instance, b: Instance) -> float:
    x0, y0 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
    x1, y1 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
    if x0 >= x1 or y0 >= y1:
        return 0.0
    pa = a.mask[y0 - a.box[1] : y1 - a.box[1], x0 - a.box[0] : x1 - a.box[0]]
    pb = b.mask[y0 - b.box[1] : y1 - b.box[1], x0 - b.box[0] : x1 - b.box[0]]
    inter = int(np.count_nonzero(pa & pb))
    if inter == 0:
        return 0.0
    return inter / (a.area + b.area - inter)


def iou_matrix(predictions: Sequence[Instance], truth: Sequence[Instance]) -> NDArray[np.float64]:
    """Mask IoU of every prediction (rows) with every reference instance (columns)."""
    matrix = np.zeros((len(predictions), len(truth)))
    for i, p in enumerate(predictions):
        for j, t in enumerate(truth):
            if box_iou(p.box, t.box) > 0:
                matrix[i, j] = mask_iou(p, t)
    return matrix
