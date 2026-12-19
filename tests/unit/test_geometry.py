from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bugcrop._geometry import BBox, crop_window, union


@st.composite
def scenes(draw: st.DrawFn) -> tuple[BBox, tuple[int, int]]:
    width = draw(st.integers(1, 400))
    height = draw(st.integers(1, 400))
    x0 = draw(st.integers(0, width - 1))
    y0 = draw(st.integers(0, height - 1))
    x1 = draw(st.integers(x0 + 1, width))
    y1 = draw(st.integers(y0 + 1, height))
    return BBox(x0, y0, x1, y1), (width, height)


paddings = st.floats(0, 3, allow_nan=False) | st.sampled_from([0.0, 0.1, 0.25, 0.5, 1.0])


def contains(outer: BBox, inner: BBox) -> bool:
    return (
        outer.x0 <= inner.x0
        and outer.y0 <= inner.y0
        and outer.x1 >= inner.x1
        and outer.y1 >= inner.y1
    )


@given(scenes(), paddings, st.booleans(), st.booleans())
def test_window_contains_the_organism(
    scene: tuple[BBox, tuple[int, int]], padding: float, square: bool, keep: bool
) -> None:
    box, size = scene
    window = crop_window(box, size, padding=padding, square=square, keep_background=keep)
    assert contains(window, box)


@given(scenes(), paddings, st.booleans())
def test_kept_background_never_leaves_the_image(
    scene: tuple[BBox, tuple[int, int]], padding: float, square: bool
) -> None:
    box, (width, height) = scene
    window = crop_window(box, (width, height), padding=padding, square=square, keep_background=True)
    assert contains(BBox(0, 0, width, height), window)


@given(scenes(), paddings)
def test_kept_square_is_square_when_the_organism_fits(
    scene: tuple[BBox, tuple[int, int]], padding: float
) -> None:
    box, size = scene
    window = crop_window(box, size, padding=padding, square=True, keep_background=True)
    if max(box.width, box.height) <= min(size):
        assert window.width == window.height
    else:  # a rectangle as large as the image allows along each axis
        assert window.width in (min(size[0], window.width), size[0])
        assert window.height in (min(size[1], window.height), size[1])


@given(scenes(), paddings, st.booleans())
def test_replaced_background_pads_exactly(
    scene: tuple[BBox, tuple[int, int]], padding: float, square: bool
) -> None:
    box, size = scene
    window = crop_window(box, size, padding=padding, square=square, keep_background=False)
    pad = padding * max(box.width, box.height)
    longer = max(box.width, box.height)
    for side, length, low, high in (
        (window.width, box.width, box.x0 - window.x0, window.x1 - box.x1),
        (window.height, box.height, box.y0 - window.y0, window.y1 - box.y1),
    ):
        padded = longer if square else length
        assert side == math.ceil(padded + 2 * pad - 1e-9)  # exact, up to a whole pixel
        assert abs(low - high) <= 1  # centered


@given(scenes(), paddings, st.booleans(), st.booleans())
def test_window_is_deterministic(
    scene: tuple[BBox, tuple[int, int]], padding: float, square: bool, keep: bool
) -> None:
    box, size = scene
    first = crop_window(box, size, padding=padding, square=square, keep_background=keep)
    again = crop_window(box, size, padding=padding, square=square, keep_background=keep)
    assert first == again


def test_known_windows() -> None:
    box = BBox(40, 40, 60, 50)  # 20 x 10, so L = 20 and p = 2
    assert crop_window(box, (100, 100), padding=0.1, square=True, keep_background=False) == BBox(
        38, 33, 62, 57
    )
    assert crop_window(box, (100, 100), padding=0.1, square=False, keep_background=False) == BBox(
        38, 38, 62, 52
    )
    # Near the corner a kept background moves the window inside the image.
    corner = BBox(0, 0, 20, 10)
    assert crop_window(corner, (100, 100), padding=0.5, square=True, keep_background=True) == BBox(
        0, 0, 40, 40
    )
    # A replaced background extends past the image instead.
    assert crop_window(corner, (100, 100), padding=0.5, square=True, keep_background=False) == BBox(
        -10, -15, 30, 25
    )


def test_too_wide_for_a_square_gives_a_rectangle() -> None:
    box = BBox(0, 20, 200, 40)  # longer than the image is tall
    window = crop_window(box, (200, 60), padding=0.1, square=True, keep_background=True)
    assert window == BBox(0, 0, 200, 60)


def test_padding_noise_does_not_add_a_pixel() -> None:
    box = BBox(0, 0, 30, 30)
    window = crop_window(box, (100, 100), padding=0.1, square=True, keep_background=False)
    assert window.width == 36


def test_invalid_input() -> None:
    with pytest.raises(ValueError, match="outside"):
        crop_window(BBox(0, 0, 20, 20), (10, 10), padding=0, square=True, keep_background=True)
    with pytest.raises(ValueError, match="padding"):
        crop_window(BBox(0, 0, 5, 5), (10, 10), padding=-1, square=True, keep_background=True)
    with pytest.raises(ValueError, match="no boxes"):
        union([])


def test_union_and_sizes() -> None:
    box = union([BBox(5, 5, 10, 10), BBox(0, 8, 7, 20)])
    assert box == BBox(0, 5, 10, 20)
    assert (box.width, box.height) == (10, 15)
