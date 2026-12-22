"""Decoding, checking and fingerprinting downloaded images."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageOps

MIN_SIDE = 300
HASH_SIDE = 8
ORIENTATION = 0x0112  # EXIF tag


@dataclass(frozen=True)
class Checked:
    data: bytes  # what to store: the download itself, or a re-encoding if it had to change
    extension: str
    width: int
    height: int
    dhash: int


def dhash(image: Image.Image) -> int:
    """Return a 64-bit difference hash: near-identical pictures differ in a few bits.

    It survives resizing, recompression and small colour changes, which is what separates
    the same photo published twice (two renditions, two portals) from two different photos.
    """
    small = image.convert("L").resize((HASH_SIDE + 1, HASH_SIDE), Image.Resampling.LANCZOS)
    pixels = list(small.tobytes())  # one byte per pixel in mode L
    bits = 0
    for row in range(HASH_SIDE):
        for col in range(HASH_SIDE):
            left = pixels[row * (HASH_SIDE + 1) + col]
            right = pixels[row * (HASH_SIDE + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def distance(a: int, b: int) -> int:
    """Return the number of differing bits between two hashes."""
    return (a ^ b).bit_count()


def check(data: bytes) -> Checked:
    """Decode ``data`` and return what to store, or raise ValueError if it is unusable.

    Photos with an EXIF rotation are stored already rotated, so that every tool (annotation
    software, bugcrop, evaluation) sees the same pixels in the same orientation.
    """
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            kind = opened.format
            orientation = opened.getexif().get(ORIENTATION, 1)
            rotated = ImageOps.exif_transpose(opened)
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError(f"not a readable image ({type(error).__name__})") from error
    if kind not in ("JPEG", "PNG"):
        raise ValueError(f"unexpected format {kind}")
    width, height = rotated.size
    if min(width, height) < MIN_SIDE:
        raise ValueError(f"too small: {width}x{height}")
    extension = ".jpg" if kind == "JPEG" else ".png"
    if orientation in range(2, 9):
        buffer = io.BytesIO()
        if kind == "JPEG":
            rotated.convert("RGB").save(buffer, "JPEG", quality=95)
        else:
            rotated.save(buffer, "PNG")
        data = buffer.getvalue()
    return Checked(data, extension, width, height, dhash(rotated))
