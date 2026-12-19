"""Explain what the teacher finds in a few images, prompt by prompt.

For each image this prints, per prompt, how many detections score at least 0.3 and 0.5 and
the best score, then how many organisms survive with and without the subtraction of pins and
labels at both thresholds. That tells an organism SAM 3 scores low from one the subtraction
erases. Overlays of each variant are saved next to the log, so they show on Kaggle too.
"""

from __future__ import annotations

import io
import time
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from bugcrop_train import env
from bugcrop_train.pilot import collect, rules
from bugcrop_train.pilot.render import overlay
from bugcrop_train.pilot.rules import SUBTRACTIVE, Detection, Rules
from bugcrop_train.pilot.teacher import Teacher

if TYPE_CHECKING:
    from pathlib import Path

LOW = 0.1  # detections below this are never interesting
THRESHOLDS = (0.3, 0.5)
SIDE = 1024


def debug(out: Path, urls: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(env.torch_device())
    for index, url in enumerate(urls):
        with Image.open(io.BytesIO(collect.read(url))) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
        teacher.detect(image, threshold=LOW)  # warm-up
        start = time.perf_counter()
        teacher.detect(image, prompts=(), threshold=LOW)
        vision = time.perf_counter() - start
        start = time.perf_counter()
        found = teacher.detect(image, threshold=LOW)
        per_prompt = (time.perf_counter() - start - vision) / len(teacher.texts)
        print(
            f"\n[debug] {index}: {url} {image.size}; vision {vision * 1000:.0f} ms, "
            f"{per_prompt * 1000:.0f} ms per prompt x {len(teacher.texts)}",
            flush=True,
        )
        by_prompt: dict[str, list[float]] = {}
        for prompt, o in found:
            by_prompt.setdefault(prompt, []).append(o.score)
        for prompt, scores in sorted(by_prompt.items(), key=lambda item: -max(item[1])):
            counts = " ".join(f">={t}: {sum(s >= t for s in scores):3}" for t in THRESHOLDS)
            kind = "subtractive" if prompt in SUBTRACTIVE else "organism"
            print(f"  {prompt:12} {kind:11} best {max(scores):.2f}  {counts}", flush=True)
        for threshold in THRESHOLDS:
            for subtract in (True, False):
                detections = [Detection(p, False, o) for p, o in found]
                kept = rules.apply(detections, Rules(threshold=threshold, subtract=subtract))
                name = f"t{round(threshold * 100)}{'' if subtract else '-nosub'}"
                print(f"  {name:10} organisms: {len(kept)}", flush=True)
                overlay(image, kept).save(out / f"{index}-{name}.jpg", quality=85)
        pins = [o for p, o in found if p in SUBTRACTIVE and o.score >= THRESHOLDS[-1]]
        overlay(image, pins).save(out / f"{index}-subtractive.jpg", quality=85)
