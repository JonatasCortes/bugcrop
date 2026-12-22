from __future__ import annotations

import io

import pytest
from PIL import Image

from _helpers import distinct_jpeg, jpeg
from bugcrop_train import images


def test_check_keeps_the_download_as_is() -> None:
    data = jpeg()
    checked = images.check(data)
    assert checked.data == data
    assert (checked.extension, checked.width, checked.height) == (".jpg", 400, 320)


def test_check_accepts_png() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (320, 320), "white").save(buffer, "PNG")
    assert images.check(buffer.getvalue()).extension == ".png"


def test_check_rotates_by_exif() -> None:
    image = Image.open(io.BytesIO(jpeg(400, 320)))
    exif = image.getexif()
    exif[images.ORIENTATION] = 6  # rotate 90 degrees clockwise on display
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif.tobytes())
    checked = images.check(buffer.getvalue())
    assert (checked.width, checked.height) == (320, 400)
    with Image.open(io.BytesIO(checked.data)) as stored:
        assert stored.size == (320, 400)
        assert stored.getexif().get(images.ORIENTATION, 1) == 1


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not an image", "not a readable image"),
        (jpeg(200, 150), "too small"),
    ],
)
def test_check_rejects(data: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        images.check(data)


def test_check_rejects_other_formats() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (400, 400)).save(buffer, "BMP")
    with pytest.raises(ValueError, match="unexpected format"):
        images.check(buffer.getvalue())


def test_dhash_finds_the_same_photo_resized() -> None:
    original = Image.open(io.BytesIO(distinct_jpeg(1)))
    smaller = original.resize((225, 200))
    other = Image.open(io.BytesIO(distinct_jpeg(2)))
    assert images.distance(images.dhash(original), images.dhash(smaller)) <= 2
    assert images.distance(images.dhash(original), images.dhash(other)) > 10
