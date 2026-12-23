from __future__ import annotations

import io

import pytest
from PIL import Image, ImageStat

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


def test_check_keeps_the_first_picture_of_an_mpo() -> None:
    buffer = io.BytesIO()
    first, second = Image.new("RGB", (400, 320), "red"), Image.new("RGB", (400, 320), "blue")
    first.save(buffer, "MPO", save_all=True, append_images=[second])
    checked = images.check(buffer.getvalue())
    assert checked.extension == ".jpg"
    with Image.open(io.BytesIO(checked.data)) as stored:
        assert stored.format == "JPEG"
        red, _, blue = ImageStat.Stat(stored.convert("RGB")).mean
        assert red > 200
        assert blue < 50


def test_check_rejects_other_formats() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (400, 400)).save(buffer, "BMP")
    with pytest.raises(ValueError, match="unexpected format"):
        images.check(buffer.getvalue())


def test_same_photo_survives_resizing_and_recompression() -> None:
    original = Image.open(io.BytesIO(distinct_jpeg(1)))
    buffer = io.BytesIO()
    original.resize((225, 200)).save(buffer, "JPEG", quality=70)
    copy = Image.open(io.BytesIO(buffer.getvalue()))
    assert images.same_photo(images.fingerprint(original), images.fingerprint(copy))
    other = Image.open(io.BytesIO(distinct_jpeg(2)))
    assert not images.same_photo(images.fingerprint(original), images.fingerprint(other))


def test_plain_pictures_with_matching_hashes_are_not_the_same_photo() -> None:
    # Two nearly blank sheets: their difference hashes are noise and may match by chance,
    # but the pixels (here, one dark speck each, in different places) tell them apart.
    first = Image.new("L", (600, 400), 235)
    second = first.copy()
    first.paste(60, (100, 100, 220, 180))
    second.paste(60, (400, 250, 520, 330))
    a, b = images.fingerprint(first), images.fingerprint(second)
    forced = images.Fingerprint(a.dhash, b.aspect, b.thumb)
    assert not images.same_photo(a, forced)
    assert images.same_photo(a, images.Fingerprint.from_text(a.to_text()))


def test_different_shapes_are_not_the_same_photo() -> None:
    image = Image.open(io.BytesIO(distinct_jpeg(1)))
    wide = images.fingerprint(image)
    tall = images.Fingerprint(wide.dhash, wide.aspect / 1.5, wide.thumb)
    assert not images.same_photo(wide, tall)
