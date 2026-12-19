"""RF-DETR-Seg through ONNX Runtime, as the library will run it, in three variants.

* ``plain``: one pass over the whole image squashed to the model's input.
* ``tiled``: the whole-image pass plus overlapping tiles, for small organisms.
* ``refined``: ``tiled``, then each organism is segmented again in a window around it,
  where it fills more of the model's input, so the mask comes out with more detail. The
  window is never under half the input: enlarged further, a small organism looks like
  nothing the model was trained on, and it segments only its most salient part.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime as ort
from PIL import Image

from bugcrop_train import env
from bugcrop_train.pilot import instances as inst

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from bugcrop_train.pilot.instances import Box, Instance

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MIN_SCORE = 0.05  # low on purpose: average precision needs the whole score range
REFINE_ABOVE = 0.25  # refining costs one pass per organism; skip the hopeless ones
REFINE_AGREE = 0.5  # mask IoU the refined mask needs with the original to replace it
VARIANTS = ("plain", "tiled", "refined")
ProviderSpec = str | tuple[str, dict[str, str]]


def providers(kind: str = "auto") -> list[ProviderSpec]:
    available = set(ort.get_available_providers())
    coreml: ProviderSpec = (
        "CoreMLExecutionProvider",
        {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "ALL",
            "ModelCacheDirectory": str(env.scratch() / "coreml-cache"),
        },
    )
    if kind == "cpu":
        return ["CPUExecutionProvider"]
    if kind in ("auto", "coreml") and "CoreMLExecutionProvider" in available:
        return [coreml, "CPUExecutionProvider"]
    if kind in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _sigmoid(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return (1 / (1 + np.exp(-x))).astype(np.float32)


def _fit(array: NDArray[np.float32], height: int, width: int) -> NDArray[np.float32]:
    """Crop or zero-pad ``array`` to exactly ``height x width`` (absorbs rounding)."""
    out = np.full((height, width), -1.0, dtype=np.float32)
    h, w = min(height, array.shape[0]), min(width, array.shape[1])
    out[:h, :w] = array[:h, :w]
    return out


@dataclass(frozen=True)
class Timed:
    instances: list[Instance]
    seconds: float


class Model:
    def __init__(self, path: Path, provider: str = "auto", tile: int = 640) -> None:
        self.session = ort.InferenceSession(str(path), providers=providers(provider))
        meta = self.session.get_inputs()[0]
        self.input = meta.name
        side = meta.shape[-1]
        self.side = side if isinstance(side, int) else 312
        self.tile = tile

    def _box_mask(
        self, logits: NDArray[np.float32], box: Box, width: int, height: int
    ) -> inst.Mask:
        """Upsample the low-resolution mask logits only inside ``box``."""
        mh, mw = logits.shape
        x0, y0, x1, y1 = box
        c0, c1 = max(0, int(x0 * mw / width) - 1), min(mw, math.ceil(x1 * mw / width) + 1)
        r0, r1 = max(0, int(y0 * mh / height) - 1), min(mh, math.ceil(y1 * mh / height) + 1)
        px0, py0 = round(c0 * width / mw), round(r0 * height / mh)
        px1, py1 = round(c1 * width / mw), round(r1 * height / mh)
        region = Image.fromarray(np.ascontiguousarray(logits[r0:r1, c0:c1], dtype=np.float32))
        up = np.asarray(
            region.resize((max(1, px1 - px0), max(1, py1 - py0)), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        part = up[y0 - py0 :, x0 - px0 :]
        return _fit(part, y1 - y0, x1 - x0) > 0

    def run(self, image: Image.Image) -> list[Instance]:
        """One forward pass; instances in ``image`` coordinates."""
        width, height = image.size
        pixels = np.asarray(image.resize((self.side, self.side), Image.Resampling.BILINEAR))
        x = ((pixels.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        dets, logits, masks = self.session.run(None, {self.input: np.ascontiguousarray(x)})
        # rfdetr numbers the classes from 0: our one class is column 0 and the extra column
        # stays near zero, so the best column is the organism score.
        scores = _sigmoid(logits[0].max(axis=-1).astype(np.float32))
        found: list[Instance] = []
        for q in np.flatnonzero(scores >= MIN_SCORE):
            cx, cy, bw, bh = (float(v) for v in dets[0, q])
            box = (
                max(0, int((cx - bw / 2) * width)),
                max(0, int((cy - bh / 2) * height)),
                min(width, math.ceil((cx + bw / 2) * width)),
                min(height, math.ceil((cy + bh / 2) * height)),
            )
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            mask = self._box_mask(masks[0, q].astype(np.float32), box, width, height)
            o = inst.from_mask(mask, float(scores[q]), box[0], box[1])
            if o is not None:
                found.append(o)
        return inst.suppress(found, iou=0.7, contained=0.95)

    def plain(self, image: Image.Image) -> list[Instance]:
        return self.run(image)

    def tiled(self, image: Image.Image, whole: list[Instance] | None = None) -> list[Instance]:
        width, height = image.size
        found = list(whole) if whole is not None else self.run(image)
        if max(width, height) <= 1.5 * self.tile:
            return found
        for window in inst.tiles(width, height, self.tile, overlap=0.25):
            for o in self.run(image.crop(window)):
                shifted = o.shifted(window[0], window[1])
                if not inst.touches_inner_edge(shifted, window, width, height):
                    found.append(shifted)
        return inst.suppress(found)

    def refine(self, image: Image.Image, found: list[Instance]) -> list[Instance]:
        width, height = image.size
        refined: list[Instance] = []
        for o in found:
            if o.score < REFINE_ABOVE:
                refined.append(o)
                continue
            better = self._refine_one(image, o, width, height)
            refined.append(better if better is not None else o)
        return refined

    def _refine_one(
        self, image: Image.Image, o: Instance, width: int, height: int
    ) -> Instance | None:
        x0, y0, x1, y1 = o.box
        side = max(self.side // 2, round(1.5 * max(x1 - x0, y1 - y0)))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        wx0 = max(0, min(width - side, round(cx - side / 2))) if side < width else 0
        wy0 = max(0, min(height - side, round(cy - side / 2))) if side < height else 0
        window = (wx0, wy0, min(width, wx0 + side), min(height, wy0 + side))
        target = o.shifted(-wx0, -wy0)
        candidates = self.run(image.crop(window))
        best = max(candidates, key=lambda c: inst.mask_iou(c, target), default=None)
        if best is None or inst.mask_iou(best, target) < REFINE_AGREE:
            return None
        # Keep the new mask near the old one so a neighbor is never absorbed.
        reach = max(2, round(0.1 * math.hypot(x1 - x0, y1 - y0)))
        gx0, gy0 = max(0, x0 - reach - wx0), max(0, y0 - reach - wy0)
        gx1 = min(window[2] - wx0, x1 + reach - wx0)
        gy1 = min(window[3] - wy0, y1 + reach - wy0)
        local = target.shifted(-gx0, -gy0).full(gx1 - gx0, gy1 - gy0)
        allowed = inst.dilate(local, reach)
        candidate = best.shifted(-gx0, -gy0)
        region = np.zeros_like(allowed)
        clipped = inst.crop(candidate, (0, 0, gx1 - gx0, gy1 - gy0))
        if clipped is None:
            return None
        cx0, cy0, cx1, cy1 = clipped.box
        region[cy0:cy1, cx0:cx1] = clipped.mask
        return inst.from_mask(region & allowed, o.score, gx0 + wx0, gy0 + wy0)

    def variants(self, image: Image.Image) -> dict[str, Timed]:
        """All variants; each one's time includes the passes it shares with the previous."""
        t = time.perf_counter()
        plain = self.plain(image)
        t_plain = time.perf_counter() - t
        t = time.perf_counter()
        tiled = self.tiled(image, whole=plain)
        t_tiled = t_plain + time.perf_counter() - t
        t = time.perf_counter()
        refined = self.refine(image, tiled)
        t_refined = t_tiled + time.perf_counter() - t
        return {
            "plain": Timed(plain, t_plain),
            "tiled": Timed(tiled, t_tiled),
            "refined": Timed(refined, t_refined),
        }
