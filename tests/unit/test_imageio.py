from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image, ImageCms

from bugcrop import ImageReadError
from bugcrop._imageio import Meta, output_format, read_image, write_image

if TYPE_CHECKING:
    from pathlib import Path

ORIENTATION = 0x0112


def test_exif_orientation_is_applied_and_reset(tmp_path: Path) -> None:
    path = tmp_path / "turned.jpg"
    exif = Image.Exif()
    exif[ORIENTATION] = 6  # rotate 90 degrees clockwise to display
    Image.new("RGB", (40, 20), (200, 10, 10)).save(path, exif=exif, dpi=(300, 300))
    loaded = read_image(path)
    assert loaded.image.size == (20, 40)
    assert loaded.meta.format == "JPEG"
    assert loaded.meta.extension == ".jpg"
    assert loaded.meta.dpi == pytest.approx((300, 300))
    assert loaded.meta.exif is not None
    out = write_image(loaded.image, tmp_path / "out" / "a.jpg", "JPEG", loaded.meta)
    with Image.open(out) as written:
        assert written.getexif()[ORIENTATION] == 1
        assert written.size == (20, 40)


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        (Image.new("CMYK", (8, 8), (0, 0, 0, 0)), (255, 255, 255)),
        (Image.new("L", (8, 8), 128), (128, 128, 128)),
        (Image.new("RGBA", (8, 8), (10, 20, 30, 0)), (10, 20, 30)),
        (Image.new("P", (8, 8), 0), (0, 0, 0)),
        (Image.new("I;16", (8, 8), 65535), (255, 255, 255)),
        (Image.new("I", (8, 8), 100), (100, 100, 100)),
        (Image.new("F", (8, 8), 0.5), (128, 128, 128)),
    ],
)
def test_every_mode_becomes_8_bit_rgb(image: Image.Image, expected: tuple[int, int, int]) -> None:
    loaded = read_image(image)
    assert loaded.image.mode == "RGB"
    assert loaded.image.getpixel((0, 0)) == expected
    assert loaded.meta == Meta()


def test_icc_profile_is_kept_only_for_rgb_sources(tmp_path: Path) -> None:
    srgb = ImageCms.createProfile("sRGB")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    profile = ImageCms.ImageCmsProfile(srgb).tobytes()  # pyright: ignore[reportUnknownArgumentType]
    rgb, cmyk = tmp_path / "rgb.png", tmp_path / "cmyk.jpg"
    Image.new("RGB", (4, 4)).save(rgb, icc_profile=profile)
    Image.new("CMYK", (4, 4)).save(cmyk, icc_profile=profile)
    assert read_image(rgb).meta.icc_profile == profile
    assert read_image(cmyk).meta.icc_profile is None


def test_arrays_must_be_rgb_uint8() -> None:
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[..., 0] = 255
    assert read_image(pixels).image.getpixel((0, 0)) == (255, 0, 0)
    with pytest.raises(TypeError, match="uint8"):
        read_image(pixels.astype(np.float32))
    with pytest.raises(ValueError, match="H x W x 3"):
        read_image(np.zeros((4, 6), dtype=np.uint8))


def test_unreadable_files_raise_image_read_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    with pytest.raises(ImageReadError, match=r"broken\.jpg"):
        read_image(broken)
    with pytest.raises(ImageReadError) as caught:
        read_image(tmp_path / "missing.png")
    assert isinstance(caught.value, OSError)
    assert caught.value.filename == str(tmp_path / "missing.png")
    assert str(caught.value).startswith("cannot read")


def test_huge_images_explain_the_pixel_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "big.png"
    Image.new("RGB", (100, 100)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(ImageReadError, match="MAX_IMAGE_PIXELS"):
        read_image(path)


@pytest.mark.parametrize(
    ("meta", "requested", "transparent", "expected"),
    [
        (Meta("JPEG", ".JPEG"), None, False, ("JPEG", ".JPEG")),
        (Meta("JPEG", ".jpg"), None, True, ("PNG", ".png")),
        (Meta("BMP", ".bmp"), None, True, ("PNG", ".png")),
        (Meta("WEBP", ".webp"), None, True, ("WEBP", ".webp")),
        (Meta("GIF", ".gif"), None, False, ("PNG", ".png")),
        (Meta(), None, False, ("PNG", ".png")),
        (Meta("PNG", ".png"), "jpeg", False, ("JPEG", ".jpg")),
        (Meta("TIFF", ".tiff"), "TIF", False, ("TIFF", ".tiff")),
        (Meta(), ".webp", True, ("WEBP", ".webp")),
    ],
)
def test_output_format(
    meta: Meta, requested: str | None, transparent: bool, expected: tuple[str, str]
) -> None:
    assert output_format(meta, requested, transparent) == expected


def test_output_format_errors() -> None:
    with pytest.raises(ValueError, match="alpha"):
        output_format(Meta(), "jpeg", transparent=True)
    with pytest.raises(ValueError, match="unknown format"):
        output_format(Meta(), "gif", transparent=False)


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP", "TIFF", "BMP"])
def test_every_format_is_written(tmp_path: Path, kind: str) -> None:
    meta = Meta(dpi=(72.0, 72.0))
    path = write_image(Image.new("RGB", (5, 5), (1, 2, 3)), tmp_path / f"x.{kind}", kind, meta)
    with Image.open(path) as written:
        assert written.format == kind
        assert written.size == (5, 5)
