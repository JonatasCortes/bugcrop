"""Run a bugcrop model over images and keep what it finds, one line per image.

A predictions file starts with a header line (the run's name, the model, its threshold and
the device), then holds one line per image: its file name, the seconds it took and the
organisms found, with masks as run lengths over their boxes (see `masks`). Lines are
written as they come, so an interrupted run resumes where it stopped.

The time is what a user waits for: reading the photo, finding the candidates and refining
the organisms that pass the threshold. Organisms scoring below the threshold, down to
``keep``, can be kept too (refined after the clock stops), for scores that look at every
candidate, such as the average precision.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from PIL import Image

from bugcrop_train import masks
from bugcrop_train.masks import Instance

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    import bugcrop

THRESHOLD = 0.5  # the library's default in Candidates.filter


@dataclass
class Run:
    name: str
    threshold: float  # organisms below it do not count as found
    device: str
    seconds: dict[str, float] = field(default_factory=dict[str, float])
    found: dict[str, list[Instance]] = field(default_factory=dict[str, list[Instance]])


def read(path: Path, files: Collection[str] | None = None) -> Run:
    """Read a predictions file, keeping only ``files`` when given."""
    with path.open() as lines:
        header = json.loads(next(lines))
        run = Run(header["name"], float(header["threshold"]), header["device"])
        for line in lines:
            row = json.loads(line)
            if files is not None and row["file"] not in files:
                continue
            run.found[row["file"]] = [masks.from_json(i) for i in row["instances"]]
            run.seconds[row["file"]] = float(row["seconds"])
    return run


def _box(b: bugcrop.BBox) -> masks.Box:
    return (b.x0, b.y0, b.x1, b.y1)


def predict(
    images: Sequence[Path],
    out: Path,
    model_name: str,
    device: str = "auto",
    *,
    name: str | None = None,
    keep: float = THRESHOLD,
) -> Path:
    """Run a model on ``images`` and write what it finds to ``out``; resumable.

    Images may be scans of over 100 megapixels, which Pillow refuses by default as a guard
    against decompression bombs; the images given here are trusted, so the guard is lifted.
    """
    import bugcrop  # only this step needs the library and its model

    Image.MAX_IMAGE_PIXELS = None
    model = bugcrop.load(model_name, device=device)
    done: set[str] = set()
    if out.exists():
        done = {json.loads(line)["file"] for line in out.read_text().splitlines()[1:]}
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        where = "cpu" if model.device is bugcrop.Device.AUTO else model.device.value
        header = {
            "name": name or f"bugcrop {model_name}",
            "model": model_name,
            "threshold": THRESHOLD,
            "device": where,
        }
        out.write_text(json.dumps(header) + "\n")
    with out.open("a") as file:
        for n, path in enumerate(images, 1):
            if path.name in done:
                continue
            start = time.perf_counter()
            photo = model.detect(path)
            photo.candidates.filter(THRESHOLD)
            seconds = time.perf_counter() - start
            kept = photo.candidates.filter(min(keep, THRESHOLD))
            found = [masks.to_json(Instance(_box(o.bbox), o.mask, o.score)) for o in kept]
            row = {"file": path.name, "seconds": round(seconds, 3), "instances": found}
            file.write(json.dumps(row) + "\n")
            file.flush()
            print(f"[predict] {n}/{len(images)} {path.name} {seconds:.1f}s", flush=True)
    return out
