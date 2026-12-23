"""Decoding, checking and fingerprinting downloaded images."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageOps, ImageStat

MIN_SIDE = 300
HASH_SIDE = 8
THUMB_SIDE = 64
ORIENTATION = 0x0112  # EXIF tag

# Two images are the same photo when all three agree (see ``same_photo``).
NEAR_BITS = 6  # difference hashes at most this many bits apart
NEAR_ASPECT = 0.02  # width/height ratios within 2 %
NEAR_PIXELS = 2.0  # mean grey difference of the thumbnails, per pixel (of 255)


@dataclass(frozen=True)
class Fingerprint:
    dhash: int
    aspect: float  # width / height
    thumb: bytes  # THUMB_SIDE x THUMB_SIDE grey pixels

    def to_text(self) -> str:
        return f"{self.dhash:016x} {self.aspect:.5f} {self.thumb.hex()}"

    @classmethod
    def from_text(cls, text: str) -> Fingerprint:
        dhash, aspect, thumb = text.split()
        return cls(int(dhash, 16), float(aspect), bytes.fromhex(thumb))


@dataclass(frozen=True)
class Checked:
    data: bytes  # what to store: the download itself, or a re-encoding if it had to change
    extension: str
    width: int
    height: int
    fingerprint: Fingerprint


def dhash(image: Image.Image, side: int = HASH_SIDE) -> int:
    """Return a difference hash of ``side`` x ``side`` bits.

    It survives resizing and recompression, so it finds candidate copies quickly; on nearly
    uniform pictures (a white sheet, a yellow card) its bits are mostly noise, which is why
    ``same_photo`` confirms candidates on the pixels themselves.
    """
    small = image.convert("L").resize((side + 1, side), Image.Resampling.LANCZOS)
    pixels = list(small.tobytes())  # one byte per pixel in mode L
    bits = 0
    for row in range(side):
        for col in range(side):
            left = pixels[row * (side + 1) + col]
            right = pixels[row * (side + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def distance(a: int, b: int) -> int:
    """Return the number of differing bits between two hashes."""
    return (a ^ b).bit_count()


def fingerprint(image: Image.Image) -> Fingerprint:
    grey = image.convert("L")
    thumb = grey.resize((THUMB_SIDE, THUMB_SIDE), Image.Resampling.BOX).tobytes()
    return Fingerprint(dhash(grey), image.width / image.height, thumb)


def same_photo(a: Fingerprint, b: Fingerprint) -> bool:
    """Tell whether two fingerprints come from the same photo (resized or recompressed)."""
    if distance(a.dhash, b.dhash) > NEAR_BITS or abs(a.aspect / b.aspect - 1) > NEAR_ASPECT:
        return False
    size = (THUMB_SIDE, THUMB_SIDE)
    diff = ImageChops.difference(
        Image.frombytes("L", size, a.thumb), Image.frombytes("L", size, b.thumb)
    )
    return ImageStat.Stat(diff).mean[0] <= NEAR_PIXELS


def check(data: bytes) -> Checked:
    """Decode ``data`` and return what to store, or raise ValueError if it is unusable.

    Photos with an EXIF rotation are stored already rotated, so that every tool (annotation
    software, bugcrop, evaluation) sees the same pixels in the same orientation. Camera
    multi-picture files (MPO) are stored as a plain JPEG of their first picture.
    """
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            kind = opened.format
            orientation = opened.getexif().get(ORIENTATION, 1)
            rotated = ImageOps.exif_transpose(opened)
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError(f"not a readable image ({type(error).__name__})") from error
    if kind not in ("JPEG", "MPO", "PNG"):
        raise ValueError(f"unexpected format {kind}")
    width, height = rotated.size
    if min(width, height) < MIN_SIDE:
        raise ValueError(f"too small: {width}x{height}")
    extension = ".png" if kind == "PNG" else ".jpg"
    if orientation in range(2, 9) or kind == "MPO":  # MPO: keep the first picture only
        buffer = io.BytesIO()
        if kind != "PNG":
            rotated.convert("RGB").save(buffer, "JPEG", quality=95)
        else:
            rotated.save(buffer, "PNG")
        data = buffer.getvalue()
    return Checked(data, extension, width, height, fingerprint(rotated))
