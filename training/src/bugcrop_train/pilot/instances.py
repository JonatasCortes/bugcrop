"""Instances with box-local masks, and the geometry the pilot shares.

The teacher, the predictions and the metrics all use these helpers. A mask is stored only
inside its box, so an image with hundreds of small organisms costs memory proportional to
the organisms, not to the image. Boxes are ``(x0, y0, x1, y1)`` integer pixels with
exclusive ``x1``/``y1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Mask = NDArray[np.bool_]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Instance:
    box: Box
    score: float
    mask: Mask  # shape (y1 - y0, x1 - x0)

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))

    def shifted(self, dx: int, dy: int) -> Instance:
        x0, y0, x1, y1 = self.box
        return Instance((x0 + dx, y0 + dy, x1 + dx, y1 + dy), self.score, self.mask)

    def full(self, width: int, height: int) -> Mask:
        """Return the mask painted on an empty ``height x width`` canvas."""
        canvas = np.zeros((height, width), dtype=bool)
        x0, y0, x1, y1 = self.box
        canvas[y0:y1, x0:x1] = self.mask
        return canvas


def from_mask(mask: Mask, score: float, dx: int = 0, dy: int = 0) -> Instance | None:
    """Wrap a full-size mask, trimming it to its box; ``None`` if the mask is empty."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    return Instance((x0 + dx, y0 + dy, x1 + dx, y1 + dy), score, mask[y0:y1, x0:x1].copy())


def crop(instance: Instance, window: Box) -> Instance | None:
    """Return the part of ``instance`` inside ``window``, in window coordinates."""
    x0, y0, x1, y1 = instance.box
    wx0, wy0, wx1, wy1 = window
    ix0, iy0, ix1, iy1 = max(x0, wx0), max(y0, wy0), min(x1, wx1), min(y1, wy1)
    if ix0 >= ix1 or iy0 >= iy1:
        return None
    part = instance.mask[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
    return from_mask(part, instance.score, ix0 - wx0, iy0 - wy0)


def intersection(a: Instance, b: Instance) -> int:
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if x0 >= x1 or y0 >= y1:
        return 0
    pa = a.mask[y0 - ay0 : y1 - ay0, x0 - ax0 : x1 - ax0]
    pb = b.mask[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0]
    return int(np.count_nonzero(pa & pb))


def mask_iou(a: Instance, b: Instance) -> float:
    inter = intersection(a, b)
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def suppress(instances: list[Instance], iou: float = 0.5, contained: float = 0.9) -> list[Instance]:
    """Greedy non-maximum suppression on masks.

    An instance is dropped when it overlaps a higher-scoring kept one by more than ``iou``,
    or when more than ``contained`` of its own area lies inside one (a part of an organism
    detected separately).
    """
    kept: list[Instance] = []
    areas: list[int] = []
    for candidate in sorted(instances, key=lambda inst: inst.score, reverse=True):
        area = candidate.area
        if area == 0:
            continue
        duplicate = False
        for other, other_area in zip(kept, areas, strict=True):
            inter = intersection(candidate, other)
            if inter == 0:
                continue
            if inter / (area + other_area - inter) > iou or inter / area > contained:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
            areas.append(area)
    return kept


def subtract(instance: Instance, others: list[Instance], *, same: float = 0.5) -> Instance | None:
    """Remove the pixels of ``others`` (pins, labels, scale bars) from ``instance``.

    An ``other`` covering more than ``same`` of the instance is the organism itself under
    another name (a damselfly taken for a pin, say), so it is left alone, and so is the
    instance when all ``others`` together would remove more than ``same`` of it: a real pin
    or label only ever hides a small part of an organism.
    """
    mask = instance.mask.copy()
    x0, y0, x1, y1 = instance.box
    for other in others:
        ox0, oy0, ox1, oy1 = other.box
        ix0, iy0, ix1, iy1 = max(x0, ox0), max(y0, oy0), min(x1, ox1), min(y1, oy1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        hidden = (
            instance.mask[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
            & other.mask[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0]
        )
        if hidden.sum() > same * instance.area:
            continue
        mask[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] &= ~hidden
    if mask.sum() < (1 - same) * instance.area:
        return instance  # several names together for the organism (pin, scale bar...)
    return from_mask(mask, instance.score, x0, y0)


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #


def _starts(length: int, size: int, overlap: float) -> list[int]:
    if length <= size:
        return [0]
    step = size * (1 - overlap)
    count = math.ceil((length - size) / step) + 1
    return [round(i * (length - size) / (count - 1)) for i in range(count)]


def tiles(width: int, height: int, size: int, overlap: float = 0.25) -> list[Box]:
    """Square windows of side ``size`` covering the image with at least ``overlap``."""
    return [
        (x, y, min(x + size, width), min(y + size, height))
        for y in _starts(height, size, overlap)
        for x in _starts(width, size, overlap)
    ]


def on_border(instance: Instance, width: int, height: int, margin: int = 2) -> bool:
    """Tell whether ``instance`` touches the image edge: an organism the photo may cut."""
    x0, y0, x1, y1 = instance.box
    return x0 <= margin or y0 <= margin or x1 >= width - margin or y1 >= height - margin


def touches_inner_edge(
    instance: Instance, window: Box, width: int, height: int, margin: int = 2
) -> bool:
    """Tell whether ``instance`` may be an organism cut by the tile ``window``.

    That is, whether it touches an edge of ``window`` that is not an edge of the image.
    """
    x0, y0, x1, y1 = instance.box
    wx0, wy0, wx1, wy1 = window
    return (
        (wx0 > 0 and x0 <= wx0 + margin)
        or (wy0 > 0 and y0 <= wy0 + margin)
        or (wx1 < width and x1 >= wx1 - margin)
        or (wy1 < height and y1 >= wy1 - margin)
    )


# --------------------------------------------------------------------------- #
# Run-length encoding (COCO, uncompressed, column-major) of box-local masks
# --------------------------------------------------------------------------- #


def rle_encode(mask: Mask) -> list[int]:
    """COCO uncompressed RLE: alternating run lengths, starting with background."""
    flat = mask.flatten(order="F").astype(np.int8)
    changes = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat.size and flat[0]:
        runs.insert(0, 0)
    return [int(r) for r in runs]


def rle_decode(counts: list[int], height: int, width: int) -> Mask:
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, counts)
    return flat.reshape((width, height)).T.copy()


def to_json(instance: Instance) -> dict[str, Any]:
    return {
        "box": list(instance.box),
        "score": round(instance.score, 4),
        "counts": rle_encode(instance.mask),
    }


def from_json(data: dict[str, Any]) -> Instance:
    x0, y0, x1, y1 = (int(v) for v in data["box"])
    mask = rle_decode([int(c) for c in data["counts"]], y1 - y0, x1 - x0)
    return Instance((x0, y0, x1, y1), float(data["score"]), mask)


# --------------------------------------------------------------------------- #
# Boundary IoU (Cheng et al., 2021)
# --------------------------------------------------------------------------- #


def _window_any(mask: Mask, width: int, outside: bool) -> Mask:
    """Mark the pixels with any pixel of ``mask`` in their surrounding square.

    The square has side ``2 * width + 1``; pixels beyond the edges count as ``outside``.
    """
    k = 2 * width + 1
    h, w = mask.shape
    padded = np.full((h + 2 * width, w + 2 * width), int(outside), dtype=np.int32)
    padded[width : width + h, width : width + w] = mask
    integral = np.zeros((h + 2 * width + 1, w + 2 * width + 1), dtype=np.int64)
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    window = integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]
    return window > 0


def dilate(mask: Mask, width: int) -> Mask:
    """Grow ``mask`` by ``width`` pixels (square structuring element), same shape."""
    return _window_any(mask, width, outside=False)


def inner_boundary(mask: Mask, width: int) -> Mask:
    """Pixels of ``mask`` within ``width`` pixels of its contour (outside counts as empty)."""
    return mask & _window_any(~mask, width, outside=True)


def boundary_iou(a: Instance, b: Instance, width: int) -> float:
    """IoU of the inner boundary bands of two instances (sensitive to thin structures)."""
    x0 = min(a.box[0], b.box[0])
    y0 = min(a.box[1], b.box[1])
    x1 = max(a.box[2], b.box[2])
    y1 = max(a.box[3], b.box[3])
    w, h = x1 - x0, y1 - y0
    ma = a.shifted(-x0, -y0).full(w, h)
    mb = b.shifted(-x0, -y0).full(w, h)
    ba, bb = inner_boundary(ma, width), inner_boundary(mb, width)
    union = int(np.count_nonzero(ba | bb))
    return int(np.count_nonzero(ba & bb)) / union if union else 0.0


def boundary_width(box: Box, ratio: float = 0.02) -> int:
    """Band width for :func:`boundary_iou`: ``ratio`` of the box diagonal, at least 1 px."""
    return max(1, round(ratio * math.hypot(box[2] - box[0], box[3] - box[1])))
