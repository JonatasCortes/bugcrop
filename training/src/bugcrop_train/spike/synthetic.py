"""Synthetic single-class instance-segmentation datasets in COCO format.

Throughput does not depend on what the pixels show, so benchmarks run on synthetic
images and need no download. Images are 1024 px JPEGs, like the planned training cache,
so decoding costs are realistic.

To build datasets of any length cheaply, a small pool of unique image files is reused:
the annotation file lists the same file several times under different image ids.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any, Final, TypedDict

import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from pathlib import Path

IMAGE_SIZE = 1024
CATEGORY_ID: Final = 1
CATEGORY: Final = {"id": CATEGORY_ID, "name": "organism", "supercategory": "none"}


class PoolItem(TypedDict):
    """One unique image of the pool and the polygons drawn on it."""

    file_name: str
    polygons: list[list[float]]


def _polygon(rng: np.random.Generator, size: int) -> list[float]:
    """Return a random star-shaped polygon, roughly organism-sized."""
    cx, cy = rng.uniform(0.15, 0.85, 2) * size
    radius = rng.uniform(0.04, 0.18) * size
    n = int(rng.integers(8, 20))
    angles = rng.uniform(0, 2 * math.pi, n)
    angles.sort()
    radii = radius * rng.uniform(0.4, 1.0, n)
    xs = (cx + radii * np.cos(angles)).clip(0, size - 1)
    ys = (cy + radii * np.sin(angles)).clip(0, size - 1)
    return [float(v) for xy in zip(xs, ys, strict=True) for v in xy]


def _image(rng: np.random.Generator, polygons: list[list[float]]) -> Image.Image:
    # A random base color plus noise, both bounded so every value stays within 0..255.
    noise = rng.uniform(-25, 25, (IMAGE_SIZE // 8, IMAGE_SIZE // 8, 3))
    background = (noise + rng.uniform(25, 230, 3)).astype(np.uint8)
    image = Image.fromarray(background).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(image)
    for poly in polygons:
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        draw.polygon(poly, fill=color)
    return image


def _annotation(ann_id: int, image_id: int, poly: list[float]) -> dict[str, Any]:
    xs, ys = poly[0::2], poly[1::2]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    # Shoelace formula for the polygon area.
    area = 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs))))
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": CATEGORY_ID,
        "segmentation": [poly],
        "bbox": [x0, y0, x1 - x0, y1 - y0],
        "area": area,
        "iscrowd": 0,
    }


def write_pool(directory: Path, count: int, seed: int = 0) -> list[PoolItem]:
    """Write ``count`` unique images into ``directory``; return their polygon metadata."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    pool: list[PoolItem] = []
    for i in range(count):
        polygons = [_polygon(rng, IMAGE_SIZE) for _ in range(int(rng.integers(1, 7)))]
        name = f"img_{i:04d}.jpg"
        _image(rng, polygons).save(directory / name, quality=92)
        pool.append({"file_name": name, "polygons": polygons})
    return pool


def write_split(directory: Path, pool: list[PoolItem], length: int) -> None:
    """Write ``_annotations.coco.json`` listing ``length`` images drawn cyclically from the pool."""
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id in range(length):
        item = pool[image_id % len(pool)]
        images.append(
            {
                "id": image_id,
                "file_name": item["file_name"],
                "width": IMAGE_SIZE,
                "height": IMAGE_SIZE,
            }
        )
        for poly in item["polygons"]:
            annotations.append(_annotation(len(annotations), image_id, poly))
    coco = {"images": images, "annotations": annotations, "categories": [CATEGORY]}
    (directory / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")


def make_dataset(root: Path, train_length: int, valid_length: int = 8, pool_size: int = 64) -> Path:
    """Create ``root/train`` and ``root/valid`` in the COCO layout expected by ``rfdetr``.

    The image pool is generated once per ``root`` and reused across calls, so building
    datasets of several lengths only rewrites the small annotation files.
    """
    for split, length in (("train", train_length), ("valid", valid_length)):
        directory = root / split
        meta = directory / "_pool.json"
        if meta.exists():
            pool: list[PoolItem] = json.loads(meta.read_text(encoding="utf-8"))
        else:
            seed = 0 if split == "train" else 1
            pool = write_pool(directory, pool_size if split == "train" else valid_length, seed)
            meta.write_text(json.dumps(pool), encoding="utf-8")
        write_split(directory, pool, length)
    return root
