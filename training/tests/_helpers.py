from __future__ import annotations

import io
import random
import zipfile

from PIL import Image


def jpeg(width: int = 400, height: int = 320, color: tuple[int, int, int] = (90, 140, 60)) -> bytes:
    """A JPEG with a gradient, so that different colours give different hashes."""
    image = Image.new("RGB", (width, height), color)
    for x in range(0, width, 4):
        for y in range(0, height, 40):
            image.putpixel((x, y), ((x * 3) % 256, (y * 5) % 256, color[2]))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def distinct_jpeg(seed: int) -> bytes:
    """A JPEG whose difference hash is far from that of any other seed."""
    rng = random.Random(seed)
    image = Image.new("L", (9, 8))
    image.putdata([rng.randrange(256) for _ in range(72)])
    buffer = io.BytesIO()
    image.resize((450, 400), Image.Resampling.NEAREST).convert("RGB").save(
        buffer, "JPEG", quality=95
    )
    return buffer.getvalue()


def make_zip(files: dict[str, bytes | str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buffer.getvalue()
