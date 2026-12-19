"""`Organism.crop`, `Candidates.crop` and `Crop.save`, with the constant model of conftest.py."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

import bugcrop
from bugcrop import Background, Crop

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("fake_model")


def test_cropping_one_organism() -> None:
    photo = bugcrop.load("nano").detect(Image.new("RGB", (200, 100)))
    organism = photo.candidates.filter()[0]
    crop = organism.crop(padding=0)
    assert isinstance(crop, Crop)
    x0, y0, x1, y1 = organism.bbox  # the middle of the image, or of the refinement window
    assert abs((x0 + x1) / 2 - 100) <= 2
    assert abs((y0 + y1) / 2 - 50) <= 2
    assert crop.region.width == crop.region.height  # square
    assert crop.image.size == (crop.region.width, crop.region.height)
    assert crop.image.mode == "RGB"
    assert crop.mask.shape == (crop.region.height, crop.region.width)
    assert crop.mask.any()
    assert crop.image is crop.image  # made once
    assert repr(crop).startswith("Crop(region=BBox(")
    wide = organism.crop(padding=0.5, square=False)
    assert wide.region.width > crop.region.width


def test_backgrounds_as_text_or_constants() -> None:
    organism = bugcrop.load("nano").detect(Image.new("RGB", (200, 100), (30, 120, 30)))
    best = organism.candidates.filter()[0]
    transparent = best.crop(padding=0.5, background="transparent")
    alpha = np.asarray(transparent.image)[..., 3]
    assert transparent.image.mode == "RGBA"
    assert alpha[0, 0] == 0
    assert alpha[alpha.shape[0] // 2, alpha.shape[1] // 2] == 255
    white = np.asarray(best.crop(padding=0.5, background="white").image)
    assert tuple(white[0, 0]) == (255, 255, 255)
    assert tuple(white[white.shape[0] // 2, white.shape[1] // 2]) == (30, 120, 30)
    red = np.asarray(best.crop(padding=0.5, background="#FF0000").image)
    assert tuple(red[0, 0]) == (255, 0, 0)
    same = best.crop(padding=0.5, background=Background.rgb(255, 0, 0)).image
    assert np.array_equal(np.asarray(same), red)


def test_saving_follows_the_extension(tmp_path: Path, photo: Callable[..., Path]) -> None:
    source = photo(tmp_path / "in.jpg", quality=90, dpi=(300, 300))
    crop = bugcrop.load("nano").detect(source).candidates.filter()[0].crop()
    for name, kind in [("a.JPG", "JPEG"), ("b.png", "PNG"), ("c/d/e.webp", "WEBP")]:
        written = crop.save(str(tmp_path / "out" / name))
        assert written == tmp_path / "out" / name
        with Image.open(written) as image:
            assert image.format == kind
    with Image.open(crop.save(tmp_path / "out" / "f.tif")) as image:
        assert image.info["dpi"] == pytest.approx((300, 300))  # metadata carried over
    crop.save(tmp_path / "out" / "b.png")  # replaces the file
    with pytest.raises(ValueError, match="cannot tell the format"):
        crop.save(tmp_path / "out" / "g.gif")


def test_transparent_crops_need_a_format_with_alpha(tmp_path: Path) -> None:
    photo = bugcrop.load("nano").detect(Image.new("RGB", (200, 100)))
    crop = photo.candidates.filter()[0].crop(background="transparent")
    with pytest.raises(ValueError, match="no transparency"):
        crop.save(tmp_path / "a.jpg")
    with Image.open(crop.save(tmp_path / "a.png")) as written:
        assert written.mode == "RGBA"


def test_one_crop_for_several_organisms() -> None:
    photo = bugcrop.load("nano").detect(Image.new("RGB", (1200, 900)))  # tiled: several
    kept = photo.candidates.filter()
    assert len(kept) > 1
    together = kept.crop(padding=0, square=False, background="black")
    for organism in kept:
        x0, y0, x1, y1 = organism.bbox
        region = together.region
        assert region.x0 <= x0
        assert region.y0 <= y0
        assert x1 <= region.x1
        assert y1 <= region.y1
    assert together.mask.sum() >= sum(int(o.mask.sum()) for o in kept) * 0.9
    with pytest.raises(ValueError, match="no organism"):
        photo.candidates.filter(1.0).crop()


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"padding": -0.1}, ValueError, "padding"),
        ({"padding": float("nan")}, ValueError, "finite"),
        ({"padding": "0.1"}, TypeError, "padding"),
        ({"padding": True}, TypeError, "padding"),
        ({"background": "pink"}, ValueError, "background"),
        ({"background": 3}, TypeError, "background must be"),
        ({"square": 1}, TypeError, "square"),
    ],
)
def test_invalid_options(options: dict[str, Any], error: type[Exception], match: str) -> None:
    organism = bugcrop.load("nano").detect(Image.new("RGB", (100, 100))).candidates[0]
    with pytest.raises(error, match=match):
        organism.crop(**options)


def test_one_model_serves_many_threads() -> None:
    model = bugcrop.load("nano")

    def work(size: int) -> tuple[int, int]:
        photo = model.detect(Image.new("RGB", (size, size)))
        return photo.candidates.filter()[0].crop().image.size

    with ThreadPoolExecutor(4) as pool:
        sizes = list(pool.map(work, [120, 160, 200, 240] * 3))
    assert all(w == h for w, h in sizes)
