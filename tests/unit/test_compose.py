from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from bugcrop import Background
from bugcrop._compose import SoftMask, compose, hard, place
from bugcrop._geometry import BBox


def gradient(width: int = 20, height: int = 10) -> Image.Image:
    x = np.tile(np.arange(width, dtype=np.uint8) * 10, (height, 1))
    return Image.fromarray(np.dstack([x, x, x]), "RGB")


def full(box: BBox, value: float = 1.0) -> SoftMask:
    return SoftMask(box, np.full((box.height, box.width), value, dtype=np.float32))


def test_keep_crops_the_original_pixels() -> None:
    image = gradient()
    crop = compose(image, BBox(2, 0, 6, 4), [], Background.KEEP)
    assert crop.mode == "RGB"
    assert crop.size == (4, 4)
    assert np.asarray(crop)[0, :, 0].tolist() == [20, 30, 40, 50]


def test_keep_refuses_a_window_outside_the_image() -> None:
    with pytest.raises(ValueError, match="inside the image"):
        compose(gradient(), BBox(-1, 0, 5, 5), [], Background.KEEP)


def test_transparent_keeps_only_the_organism() -> None:
    image = gradient()
    organism = full(BBox(4, 2, 8, 6))
    crop = compose(image, BBox(-2, -2, 10, 10), [organism], Background.TRANSPARENT)
    assert crop.mode == "RGBA"
    alpha = np.asarray(crop)[..., 3]
    assert alpha[4:8, 6:10].min() == 255  # the organism, shifted by the window
    assert alpha.sum() == 255 * 16


def test_color_blends_the_soft_edge() -> None:
    image = Image.new("RGB", (10, 10), (200, 100, 0))
    edge = SoftMask(BBox(0, 0, 2, 1), np.array([[1.0, 0.5]], dtype=np.float32))
    crop = np.asarray(compose(image, BBox(0, 0, 3, 1), [edge], Background.WHITE))
    assert crop[0, 0].tolist() == [200, 100, 0]
    assert crop[0, 1].tolist() == [228, 178, 128]  # halfway to white
    assert crop[0, 2].tolist() == [255, 255, 255]


def test_outside_the_image_is_background() -> None:
    image = Image.new("RGB", (4, 4), (10, 20, 30))
    organism = full(BBox(0, 0, 4, 4))
    crop = np.asarray(compose(image, BBox(-2, 0, 4, 4), [organism], Background.BLACK))
    assert crop[:, :2].max() == 0
    assert crop[:, 2:].tolist() == [[[10, 20, 30]] * 4] * 4


def test_place_unions_masks_and_clips_to_the_window() -> None:
    a = full(BBox(0, 0, 4, 4), 0.4)
    b = full(BBox(2, 2, 6, 6), 0.9)
    alpha = place([a, b], BBox(1, 1, 5, 5))
    assert alpha.shape == (4, 4)
    assert alpha[0, 0] == pytest.approx(0.4)
    assert alpha[3, 3] == pytest.approx(0.9)
    assert alpha[1, 1] == pytest.approx(0.9)  # the larger of the two
    assert not place([full(BBox(10, 10, 12, 12))], BBox(0, 0, 4, 4)).any()
    assert hard(alpha).sum() == 9


def test_soft_mask_must_match_its_box() -> None:
    with pytest.raises(ValueError, match="does not match"):
        SoftMask(BBox(0, 0, 3, 2), np.zeros((3, 2), dtype=np.float32))
