"""Draw instances over an image: translucent fill, solid outline and an index number."""

from __future__ import annotations

import colorsys
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from bugcrop_train.pilot import instances as inst

if TYPE_CHECKING:
    from bugcrop_train.pilot.instances import Instance


def palette(n: int) -> list[tuple[int, int, int]]:
    """``n`` well-separated saturated colors (golden-ratio hue steps)."""
    colors: list[tuple[int, int, int]] = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.85, 1.0)
        colors.append((round(r * 255), round(g * 255), round(b * 255)))
    return colors


def overlay(
    image: Image.Image,
    found: list[Instance],
    colors: list[tuple[int, int, int]] | None = None,
    dimmed: set[int] | None = None,
    numbers: bool = True,
) -> Image.Image:
    """Return a copy of ``image`` with ``found`` drawn on it; ``dimmed`` indexes are grey."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    colors = colors or palette(len(found))
    dimmed = dimmed or set()
    line = max(1, round(max(image.size) / 600))
    for index, o in enumerate(found):
        color = np.array((128, 128, 128) if index in dimmed else colors[index], dtype=np.float32)
        x0, y0, x1, y1 = o.box
        region = base[y0:y1, x0:x1]
        region[o.mask] = 0.6 * region[o.mask] + 0.4 * color
        edge = inst.inner_boundary(o.mask, line)
        region[edge] = color
    out = Image.fromarray(base.astype(np.uint8))
    if numbers:
        draw = ImageDraw.Draw(out)
        size = max(12, round(max(image.size) / 60))
        for index, o in enumerate(found):
            x0, y0, _, _ = o.box
            label = str(index + 1)
            draw.rectangle(
                (x0, y0, x0 + size * 0.6 * len(label) + 4, y0 + size + 2), fill=(0, 0, 0)
            )
            draw.text((x0 + 2, y0), label, fill=(255, 255, 255), font_size=size)
    return out
