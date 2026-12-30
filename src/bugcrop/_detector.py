"""Find the organisms in an image with the model, in two steps.

**Candidates** (`Detector.candidates`). One pass resizes the image to the model's input
and decodes every query scoring at least ``FLOOR``: its box, its score, and its mask as a
probability per pixel, upsampled only inside the box. Images with a side above 1.5 tiles
are also searched in overlapping tiles at full resolution, where small organisms (drawers,
trays, traps) are large enough to see; detections touching a tile's inner edge are dropped,
since the organism continues in the next tile, where it is whole. Duplicates are dropped.
Tiles are skipped when the first pass sees only large organisms, as in a photo of one
specimen, unless one of them fills nearly the whole image: there, several large organisms
side by side may have been seen as one, and the tiles tell them apart.

**Selection** (`Detector.refine`), for the candidates someone keeps:

* **Window refinement**: each organism is segmented again in a window around it, where it
  fills more of the model's input, so legs and antennae come out sharper. The window is
  never under half the input (enlarged further, a small organism looks like nothing the
  model was trained on), the new mask must agree with the old one (IoU >= 0.5), and it may
  only grow near the old one, so a neighbor is never absorbed. A large organism, whose
  window would be the whole image, is kept as it is: that pass would repeat the first one.
* **Clean up**: duplicates and parts of an organism found separately are dropped, every
  pixel goes to the most confident organism covering it, and specks are dropped. Organisms
  touching the image edge are kept: a photo of a single specimen may well touch it.

Refining costs one more pass per organism, so it runs only on the candidates kept. On 233
hand-reviewed images that were not used in training, both steps reach a mask AP of 78,
against 55 for the single pass alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from PIL import Image

from bugcrop._compose import HARD, SoftMask
from bugcrop._geometry import BBox

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from bugcrop._models._registry import ModelInfo

__all__ = ["FLOOR", "Detection", "Detector", "settle"]

K = TypeVar("K")

FLOOR = 0.1  # lowest score of a candidate; below it, no organism in the reference set

MIN_AREA = 16  # pixels; smaller masks are specks
EDGE = 2  # pixels from a tile's edge that count as touching it
TILE_ABOVE = 1.5  # tiles start when a side exceeds this many tiles
TILE_OVERLAP = 0.25
SURE = 0.5  # first-pass organisms this confident decide whether tiles are needed
LARGE = 0.3  # share of the image's longer side from which an organism needs no tiles
MERGED = 0.8  # share from which it may be several organisms seen as one
DUPLICATE_IOU = 0.5
PART_OF = 0.9  # share of a mask inside a more confident one that makes it a part of it
REFINE_CANDIDATES = 0.05  # in the window, the refined mask may come from a weak query
REFINE_AGREE = 0.5
REFINE_REACH = 0.1  # how far, as a share of the box diagonal, a refined mask may grow


@dataclass(frozen=True)
class Detection:
    """An organism: its tight box, its score and its probability per pixel over the box."""

    box: BBox
    score: float
    alpha: NDArray[np.float32]

    @property
    def mask(self) -> NDArray[np.bool_]:
        """The pixels that belong to the organism, over its box."""
        return self.alpha >= HARD

    @property
    def area(self) -> int:
        """The organism's area in pixels."""
        return int(np.count_nonzero(self.mask))

    @property
    def soft(self) -> SoftMask:
        """The mask in the form the crops are composed from."""
        return SoftMask(self.box, self.alpha)

    def shifted(self, dx: int, dy: int) -> Detection:
        """Return the same detection moved by ``(dx, dy)`` pixels."""
        x0, y0, x1, y1 = self.box
        return Detection(BBox(x0 + dx, y0 + dy, x1 + dx, y1 + dy), self.score, self.alpha)


def trimmed(alpha: NDArray[np.float32], score: float, dx: int, dy: int) -> Detection | None:
    """Wrap ``alpha`` (placed at ``dx, dy``), trimmed to its organism; None if it has none."""
    hard = alpha >= HARD
    rows = np.flatnonzero(hard.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(hard.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    box = BBox(x0 + dx, y0 + dy, x1 + dx, y1 + dy)
    return Detection(box, score, np.ascontiguousarray(alpha[y0:y1, x0:x1], dtype=np.float32))


def _overlap(a: BBox, b: BBox) -> BBox | None:
    x0, y0, x1, y1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
    return BBox(x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def _part(d: Detection, region: BBox) -> NDArray[np.bool_]:
    return d.mask[
        region.y0 - d.box.y0 : region.y1 - d.box.y0, region.x0 - d.box.x0 : region.x1 - d.box.x0
    ]


def intersection(a: Detection, b: Detection) -> int:
    """Pixels the two organisms share."""
    region = _overlap(a.box, b.box)
    if region is None:
        return 0
    return int(np.count_nonzero(_part(a, region) & _part(b, region)))


def mask_iou(a: Detection, b: Detection) -> float:
    """Intersection over union of the two masks."""
    inter = intersection(a, b)
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def suppress(found: list[Detection]) -> list[Detection]:
    """Drop duplicates and parts of a more confident organism, most confident first."""
    kept: list[Detection] = []
    areas: list[int] = []
    for candidate in sorted(found, key=lambda d: d.score, reverse=True):
        area = candidate.area
        if area == 0:
            continue
        duplicate = False
        for other, other_area in zip(kept, areas, strict=True):
            inter = intersection(candidate, other)
            if inter and (
                inter / (area + other_area - inter) > DUPLICATE_IOU or inter / area > PART_OF
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
            areas.append(area)
    return kept


def exclusive(found: list[tuple[K, Detection]]) -> list[tuple[K, Detection]]:
    """Give every pixel to the most confident organism covering it; keys follow their own."""
    out: list[tuple[K, Detection]] = []
    for key, d in sorted(found, key=lambda pair: pair[1].score, reverse=True):
        alpha = d.alpha
        for _, other in out:
            region = _overlap(d.box, other.box)
            if region is None:
                continue
            taken = _part(other, region)
            if not taken.any():
                continue
            if alpha is d.alpha:
                alpha = alpha.copy()
            view = alpha[
                region.y0 - d.box.y0 : region.y1 - d.box.y0,
                region.x0 - d.box.x0 : region.x1 - d.box.x0,
            ]
            view[taken] = 0.0
        kept = d if alpha is d.alpha else trimmed(alpha, d.score, d.box.x0, d.box.y0)
        if kept is not None:
            out.append((key, kept))
    return out


def settle(found: list[tuple[K, Detection]]) -> list[tuple[K, Detection]]:
    """Clean up refined organisms: no duplicates, no shared pixels, no specks; best first.

    Each organism comes with a key, such as its rank, that stays with it.
    """
    kept = {id(d) for d in suppress([d for _, d in found])}
    pairs = exclusive([(key, d) for key, d in found if id(d) in kept])
    return [(key, d) for key, d in pairs if d.area >= MIN_AREA]


def tiles(width: int, height: int, size: int) -> list[BBox]:
    """Windows of side ``size`` covering the image with at least ``TILE_OVERLAP``."""

    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        count = math.ceil((length - size) / (size * (1 - TILE_OVERLAP))) + 1
        return [round(i * (length - size) / (count - 1)) for i in range(count)]

    return [
        BBox(x, y, min(x + size, width), min(y + size, height))
        for y in starts(height)
        for x in starts(width)
    ]


def needs_tiles(found: list[Detection], width: int, height: int) -> bool:
    """Whether tiles may find what the first pass over the whole image, ``found``, missed.

    They may not when every confident organism is large and none fills nearly the image.
    """
    side = max(width, height)
    sure = [
        max(d.box.width, d.box.height) / side
        for d in found
        if d.score >= SURE and d.area >= MIN_AREA
    ]
    return not sure or min(sure) < LARGE or max(sure) >= MERGED


def touches_inner_edge(d: Detection, window: BBox, width: int, height: int) -> bool:
    """Whether ``d`` touches an edge of ``window`` that is not an edge of the image."""
    x0, y0, x1, y1 = d.box
    return (
        (window.x0 > 0 and x0 <= window.x0 + EDGE)
        or (window.y0 > 0 and y0 <= window.y0 + EDGE)
        or (window.x1 < width and x1 >= window.x1 - EDGE)
        or (window.y1 < height and y1 >= window.y1 - EDGE)
    )


def _sigmoid(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))).astype(np.float32)


def _grow(mask: NDArray[np.bool_], reach: int) -> NDArray[np.bool_]:
    """``mask`` grown by ``reach`` pixels in every direction (square), same shape."""
    k = 2 * reach + 1
    h, w = mask.shape
    padded = np.zeros((h + 2 * reach + 1, w + 2 * reach + 1), dtype=np.int32)
    padded[reach + 1 : reach + 1 + h, reach + 1 : reach + 1 + w] = mask
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    window = integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]
    return np.asarray(window > 0, dtype=np.bool_)  # some numpy stubs type this as Any


class Detector:
    """Runs a model on images; ``run`` is the model's forward pass on a normalized batch."""

    def __init__(
        self,
        run: Callable[[NDArray[np.float32]], list[NDArray[np.float32]]],
        info: ModelInfo,
    ) -> None:
        self._run = run
        self.side = info.input
        self.tile = info.tile
        self.mean = np.array(info.mean, dtype=np.float32)
        self.std = np.array(info.std, dtype=np.float32)

    def candidates(self, image: Image.Image) -> list[Detection]:
        """Everything in ``image`` (RGB) that may be an organism, best first, unrefined."""
        width, height = image.size
        found = self.single(image, FLOOR)
        if max(width, height) > TILE_ABOVE * self.tile and needs_tiles(found, width, height):
            for window in tiles(width, height, self.tile):
                for d in self.single(image.crop(window), FLOOR):
                    shifted = d.shifted(window.x0, window.y0)
                    if not touches_inner_edge(shifted, window, width, height):
                        found.append(shifted)
        return [d for d in suppress(found) if d.area >= MIN_AREA]

    def refine(self, image: Image.Image, d: Detection) -> Detection:
        """``d`` segmented again in a window around it, or ``d`` if that does not agree."""
        return self._refined(image, d)

    def detect(self, image: Image.Image, threshold: float) -> list[Detection]:
        """Every organism in ``image`` (RGB) scoring at least ``threshold``, best first."""
        chosen = [d for d in self.candidates(image) if d.score >= threshold]
        return [d for _, d in settle([(0, self.refine(image, d)) for d in chosen])]

    def single(self, image: Image.Image, threshold: float) -> list[Detection]:
        """One forward pass over the whole of ``image``; detections in its coordinates."""
        width, height = image.size
        pixels = np.asarray(image.resize((self.side, self.side), Image.Resampling.BILINEAR))
        x = ((pixels.astype(np.float32) / 255 - self.mean) / self.std).transpose(2, 0, 1)[None]
        dets, logits, masks = self._run(np.ascontiguousarray(x, dtype=np.float32))
        # The organism is class column 0; any other column stays near zero, so the best
        # column is the organism's score.
        scores = _sigmoid(logits[0].max(axis=-1))
        found: list[Detection] = []
        for q in np.flatnonzero(scores >= threshold):
            cx, cy, bw, bh = (float(v) for v in dets[0, q])
            box = BBox(
                max(0, int((cx - bw / 2) * width)),
                max(0, int((cy - bh / 2) * height)),
                min(width, math.ceil((cx + bw / 2) * width)),
                min(height, math.ceil((cy + bh / 2) * height)),
            )
            if box.width < 2 or box.height < 2:
                continue
            alpha = self._upsample(masks[0, q], box, width, height)
            d = trimmed(alpha, float(scores[q]), box.x0, box.y0)
            if d is not None:
                found.append(d)
        return suppress(found)

    @staticmethod
    def _upsample(
        logits: NDArray[np.float32], box: BBox, width: int, height: int
    ) -> NDArray[np.float32]:
        """Return the mask's probability over ``box``, upsampling the logits only around it."""
        mh, mw = logits.shape
        c0 = max(0, int(box.x0 * mw / width) - 1)
        c1 = min(mw, math.ceil(box.x1 * mw / width) + 1)
        r0 = max(0, int(box.y0 * mh / height) - 1)
        r1 = min(mh, math.ceil(box.y1 * mh / height) + 1)
        px0, py0 = round(c0 * width / mw), round(r0 * height / mh)
        px1, py1 = round(c1 * width / mw), round(r1 * height / mh)
        region = Image.fromarray(np.ascontiguousarray(logits[r0:r1, c0:c1], dtype=np.float32))
        up = np.asarray(
            region.resize((max(1, px1 - px0), max(1, py1 - py0)), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        part = up[box.y0 - py0 :, box.x0 - px0 :][: box.height, : box.width]
        out = np.full((box.height, box.width), -50.0, dtype=np.float32)  # absorbs rounding
        out[: part.shape[0], : part.shape[1]] = part
        return _sigmoid(out)

    def _refined(self, image: Image.Image, d: Detection) -> Detection:
        """``d`` segmented again in a window around it, or ``d`` if that does not agree.

        ``d`` comes back unchanged when the window would be the whole image.
        """
        width, height = image.size
        x0, y0, x1, y1 = d.box
        side = max(self.side // 2, round(1.5 * max(d.box.width, d.box.height)))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        wx0 = max(0, min(width - side, round(cx - side / 2))) if side < width else 0
        wy0 = max(0, min(height - side, round(cy - side / 2))) if side < height else 0
        window = BBox(wx0, wy0, min(width, wx0 + side), min(height, wy0 + side))
        if window == BBox(0, 0, width, height):
            return d
        target = d.shifted(-wx0, -wy0)
        candidates = self.single(image.crop(window), REFINE_CANDIDATES)
        best = max(candidates, key=lambda c: mask_iou(c, target), default=None)
        if best is None or mask_iou(best, target) < REFINE_AGREE:
            return d
        # The new mask may only grow a little beyond the old one, so it never takes a
        # neighbor; the area it may cover is the old mask grown by ``reach``.
        reach = max(2, round(REFINE_REACH * math.hypot(d.box.width, d.box.height)))
        area = BBox(
            max(0, x0 - reach - wx0),
            max(0, y0 - reach - wy0),
            min(window.width, x1 + reach - wx0),
            min(window.height, y1 + reach - wy0),
        )
        old = np.zeros((area.height, area.width), dtype=bool)
        old[y0 - wy0 - area.y0 : y1 - wy0 - area.y0, x0 - wx0 - area.x0 : x1 - wx0 - area.x0] = (
            d.mask
        )
        alpha = np.zeros((area.height, area.width), dtype=np.float32)
        shared = _overlap(best.box, area)
        if shared is None:
            return d
        alpha[
            shared.y0 - area.y0 : shared.y1 - area.y0, shared.x0 - area.x0 : shared.x1 - area.x0
        ] = best.alpha[
            shared.y0 - best.box.y0 : shared.y1 - best.box.y0,
            shared.x0 - best.box.x0 : shared.x1 - best.box.x0,
        ]
        alpha *= _grow(old, reach)
        refined = trimmed(alpha, d.score, area.x0 + wx0, area.y0 + wy0)
        return refined if refined is not None else d
