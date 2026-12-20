"""Read images into 8-bit RGB, and write crops keeping what matters of the original.

Reading applies the EXIF orientation and turns every mode (CMYK, palette, grayscale,
16 bits, alpha) into 8-bit RGB. What the crops should carry over from the original is kept
apart: its ICC profile, DPI and EXIF (with the orientation reset,
since the pixels are already upright).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from bugcrop._errors import ImageReadError

if TYPE_CHECKING:
    import os

    from numpy.typing import NDArray

__all__ = [
    "EXTENSIONS",
    "Loaded",
    "Meta",
    "format_of",
    "read_image",
    "write_image",
]

# Extensions read from folders (case-insensitive).
EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"})
_ALPHA = {"PNG", "WEBP", "TIFF"}
_ORIENTATION = 0x0112
# Color modes whose ICC profile still describes the pixels once they are RGB.
_RGB_PROFILES = {"RGB", "RGBA", "RGBX", "P", "PA"}


@dataclass(frozen=True)
class Meta:
    """What the crops carry over from the original image."""

    icc_profile: bytes | None = None
    dpi: tuple[float, float] | None = None
    exif: bytes | None = None


@dataclass(frozen=True)
class Loaded:
    """An image ready for the detector, and where it came from."""

    image: Image.Image  # RGB, 8 bits, upright
    meta: Meta
    path: Path | None = None


def read_image(source: str | os.PathLike[str] | Image.Image | NDArray[Any]) -> Loaded:
    """Return ``source`` as an upright 8-bit RGB image, with the metadata worth keeping.

    Raises
    ------
    ImageReadError
        If a file cannot be read or decoded.
    TypeError, ValueError
        If an array is not ``H x W x 3`` uint8.
    """
    if isinstance(source, Image.Image):
        return Loaded(_rgb(ImageOps.exif_transpose(source)), Meta())
    if isinstance(source, np.ndarray):
        return Loaded(_from_array(source), Meta())
    path = Path(source)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as opened:
                opened.load()
                image = ImageOps.exif_transpose(opened)
                icc = opened.info.get("icc_profile") if opened.mode in _RGB_PROFILES else None
                meta = Meta(
                    icc_profile=icc,
                    dpi=_dpi(opened.info.get("dpi")),
                    exif=_upright_exif(opened),
                )
                rgb = _rgb(image)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise _unreadable(
            path,
            f"{path} has more pixels than Pillow allows by default ({error}). If you trust the "
            "file, raise the limit: `PIL.Image.MAX_IMAGE_PIXELS = None`.",
        ) from error
    except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as error:
        raise _unreadable(path, f"cannot read {path}: {error}") from error
    return Loaded(rgb, meta, path)


def _unreadable(path: Path, message: str) -> ImageReadError:
    error = ImageReadError(message)
    error.filename = str(path)  # as OSError names the file it failed on
    return error


def _from_array(array: NDArray[Any]) -> Image.Image:
    if array.dtype != np.uint8:
        raise TypeError(f"arrays must be uint8 RGB, got dtype {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3 or 0 in array.shape:
        raise ValueError(f"arrays must be H x W x 3 RGB (not BGR), got shape {array.shape}")
    return Image.fromarray(np.ascontiguousarray(array), "RGB")


def _rgb(image: Image.Image) -> Image.Image:
    """Convert any mode to 8-bit RGB (alpha dropped, 16 bits scaled down)."""
    if image.mode == "RGB":
        return image
    if image.mode.startswith("I;16") or image.mode == "I":
        values = np.asarray(image, dtype=np.float64)
        top = 65535.0 if image.mode != "I" or float(np.max(values)) > 255 else 255.0
        gray = np.clip(np.round(values * 255.0 / top), 0, 255).astype(np.uint8)
        return Image.fromarray(gray, "L").convert("RGB")
    if image.mode == "F":
        values = np.asarray(image, dtype=np.float64)
        top = max(1.0, float(np.max(values)))
        gray = np.clip(np.round(values * 255.0 / top), 0, 255).astype(np.uint8)
        return Image.fromarray(gray, "L").convert("RGB")
    if image.mode in {"P", "PA"}:
        image = image.convert("RGBA")
    return image.convert("RGB")


def _dpi(value: object) -> tuple[float, float] | None:
    if isinstance(value, tuple) and len(cast("tuple[object, ...]", value)) == 2:
        x, y = cast("tuple[object, object]", value)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return (float(x), float(y))
    return None


def _upright_exif(image: Image.Image) -> bytes | None:
    exif = image.getexif()
    if not exif:
        return None
    if _ORIENTATION in exif:
        exif[_ORIENTATION] = 1
    return exif.tobytes()


_BY_EXTENSION = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".bmp": "BMP",
}


def format_of(path: Path, *, transparent: bool) -> str:
    """Return the Pillow format that ``path``'s extension asks for.

    Raises
    ------
    ValueError
        For an extension bugcrop does not write, or a format without alpha for a transparent
        picture.
    """
    kind = _BY_EXTENSION.get(path.suffix.lower())
    if kind is None:
        known = ", ".join(_BY_EXTENSION)
        raise ValueError(f"cannot tell the format of {path}: use one of the extensions {known}")
    if transparent and kind not in _ALPHA:
        raise ValueError(
            f"{path.suffix} has no transparency for a transparent background; use .png, .webp "
            "or .tif"
        )
    return kind


def write_image(image: Image.Image, path: Path, format: str, meta: Meta) -> Path:
    """Write ``image`` to ``path`` in ``format``, with the metadata of ``meta``."""
    options: dict[str, Any] = {}
    if meta.icc_profile:
        options["icc_profile"] = meta.icc_profile
    if meta.dpi:
        options["dpi"] = meta.dpi
    if meta.exif and format in {"JPEG", "PNG", "WEBP"}:
        options["exif"] = meta.exif
    if format == "JPEG":
        options.update(quality=95, subsampling=0)  # 4:4:4: no color subsampling
    elif format == "PNG":
        options["compress_level"] = 1  # fast; the size difference is small
    elif format == "WEBP":
        options.update(quality=95, method=4)
    elif format == "TIFF":
        options["compression"] = "tiff_lzw"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format=format, **options)
    return path
