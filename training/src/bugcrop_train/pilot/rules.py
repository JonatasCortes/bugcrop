"""Turn SAM 3's raw detections into organism labels.

The teacher keeps every detection scoring at least ``RAW_THRESHOLD`` with its prompt and
whether it came from the whole image or from a tile. The rules here pick the organisms out of
them, so they can be tuned against the reviewed reference without running SAM 3 again:

* a score threshold, higher for the ``vague`` prompts (larva, pupa, worms, shells...), which
  also fire on debris, pebbles and fungi;
* agreement: an organism needs ``agree`` distinct prompts finding it (real organisms score
  on several names at once: a moth on "insect", "moth", "aphid" and "mite"; debris on one);
* parts: a tile detection lying mostly inside the outline of an organism found in the whole
  image is a piece of it (a patch of elytra, a head), not another organism;
* mask NMS, then pins, labels, scale bars and color charts are cut out of the organisms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from bugcrop_train.pilot import instances as inst
from bugcrop_train.pilot.instances import Instance

if TYPE_CHECKING:
    from numpy.typing import NDArray

RAW_THRESHOLD = 0.3
SUBTRACTIVE = ("pin", "paper label", "scale bar", "color chart")
MIN_AREA = 16  # pixels; smaller blobs are noise at these resolutions
SAME = 0.5  # mask IoU at which two detections are the same object


@dataclass(frozen=True)
class Detection:
    prompt: str
    tile: bool
    instance: Instance


def to_json(d: Detection) -> dict[str, Any]:
    return {"prompt": d.prompt, "tile": d.tile, **inst.to_json(d.instance)}


def from_json(data: dict[str, Any]) -> Detection:
    return Detection(str(data["prompt"]), bool(data["tile"]), inst.from_json(data))


@dataclass(frozen=True)
class Rules:
    threshold: float = 0.5
    vague: frozenset[str] = frozenset()
    vague_threshold: float = 0.5
    agree: int = 1
    parts: float | None = None  # share of a tile detection inside a whole-image outline
    subtract: bool = True

    def passes(self, d: Detection) -> bool:
        floor = self.vague_threshold if d.prompt in self.vague else self.threshold
        return d.instance.score >= floor


DEFAULT = Rules()


def outline(o: Instance) -> Instance:
    """``o`` with its holes filled: every pixel between its extremes on both axes.

    Cheaper than a flood fill and enough to tell a piece of an organism from a neighbor.
    """
    mask = o.mask
    height, width = mask.shape
    rows, cols = mask.any(axis=1), mask.any(axis=0)
    left = mask.argmax(axis=1)
    right = width - 1 - mask[:, ::-1].argmax(axis=1)
    top = mask.argmax(axis=0)
    bottom = height - 1 - mask[::-1, :].argmax(axis=0)
    xs: NDArray[np.intp] = np.arange(width, dtype=np.intp)
    ys: NDArray[np.intp] = np.arange(height, dtype=np.intp)
    across: inst.Mask = (xs >= left[:, None]) & (xs <= right[:, None]) & rows[:, None]
    down: inst.Mask = (ys[:, None] >= top) & (ys[:, None] <= bottom) & cols
    return Instance(o.box, o.score, across & down)


def _overlapping(boxes: list[inst.Box], chunk: int = 512) -> list[list[int]]:
    """For each box, the indexes of the other boxes it intersects.

    Vectorized in chunks: a drawer can hold thousands of raw detections.
    """
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.int32)
    near: list[list[int]] = []
    for start in range(0, len(b), chunk):
        c = b[start : start + chunk]
        across = np.minimum(c[:, None, 2], b[None, :, 2]) > np.maximum(c[:, None, 0], b[None, :, 0])
        down = np.minimum(c[:, None, 3], b[None, :, 3]) > np.maximum(c[:, None, 1], b[None, :, 1])
        hit = across & down
        for offset, row in enumerate(hit):
            near.append([j for j in np.flatnonzero(row).tolist() if j != start + offset])
    return near


def votes(found: list[Detection]) -> list[int]:
    """For each organism detection, how many distinct prompts found the same object."""
    near = _overlapping([d.instance.box for d in found])
    counts: list[int] = []
    for i, d in enumerate(found):
        prompts = {d.prompt}
        for j in near[i]:
            other = found[j]
            if other.prompt not in prompts and inst.mask_iou(d.instance, other.instance) >= SAME:
                prompts.add(other.prompt)
        counts.append(len(prompts))
    return counts


def apply(found: list[Detection], rules: Rules = DEFAULT) -> list[Instance]:
    """Pick the organisms out of ``found`` by ``rules``."""
    candidates = [d for d in found if d.prompt not in SUBTRACTIVE]
    subtractive = [
        d.instance for d in found if d.prompt in SUBTRACTIVE and d.instance.score >= rules.threshold
    ]
    organisms = [d for d in candidates if rules.passes(d)]
    if rules.agree > 1 and organisms:
        # Votes count every raw detection, so a weak second name still confirms a strong one.
        counted = votes(candidates)
        index = {id(d): n for d, n in zip(candidates, counted, strict=True)}
        organisms = [d for d in organisms if index[id(d)] >= rules.agree]
    if rules.parts is not None:
        wholes = [outline(d.instance) for d in organisms if not d.tile]
        organisms = [
            d for d in organisms if not d.tile or not _inside(d.instance, wholes, rules.parts)
        ]
    merged = inst.suppress([d.instance for d in organisms])
    if rules.subtract:
        merged = [c for c in (inst.subtract(o, subtractive) for o in merged) if c is not None]
    return [o for o in merged if o.area >= MIN_AREA]


def _inside(part: Instance, wholes: list[Instance], share: float) -> bool:
    return any(
        whole.area > part.area and inst.intersection(part, whole) > share * part.area
        for whole in wholes
    )
