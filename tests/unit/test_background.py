from __future__ import annotations

import copy
import pickle

import pytest

from bugcrop import Background, BugcropError, Device, ImageReadError, Quality
from bugcrop._background import parse_background


def test_named_backgrounds() -> None:
    assert Background.KEEP.keeps_original
    assert not Background.KEEP.transparent
    assert Background.TRANSPARENT.transparent
    assert Background.TRANSPARENT.color is None
    assert Background.BLACK.color == (0, 0, 0)
    assert Background.WHITE.color == (255, 255, 255)


def test_equality_is_by_value() -> None:
    assert Background.rgb(0, 0, 0) == Background.BLACK
    assert Background.rgb(1, 2, 3) == Background.rgb(1, 2, 3)
    assert Background.rgb(1, 2, 3) != Background.rgb(3, 2, 1)
    assert Background.KEEP != Background.TRANSPARENT
    assert Background.KEEP != "keep"
    assert len({Background.rgb(255, 255, 255), Background.WHITE}) == 1


def test_immutable_and_copyable() -> None:
    with pytest.raises(AttributeError):
        Background.WHITE.color = (1, 1, 1)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del Background.WHITE.color  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(TypeError):
        Background()
    restored = pickle.loads(pickle.dumps(Background.rgb(9, 8, 7)))  # noqa: S301 - our own bytes
    assert restored == Background.rgb(9, 8, 7)
    assert copy.deepcopy(Background.KEEP) == Background.KEEP


@pytest.mark.parametrize(
    ("value", "error"),
    [((256, 0, 0), ValueError), ((-1, 0, 0), ValueError), ((1.0, 0, 0), TypeError)],
)
def test_rgb_validates(value: tuple[object, object, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        Background.rgb(*value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Background.rgb(True, 0, 0)


def test_repr() -> None:
    assert repr(Background.KEEP) == "Background.KEEP"
    assert repr(Background.TRANSPARENT) == "Background.TRANSPARENT"
    assert repr(Background.rgb(0, 0, 0)) == "Background.BLACK"
    assert repr(Background.WHITE) == "Background.WHITE"
    assert repr(Background.rgb(1, 2, 3)) == "Background.rgb(1, 2, 3)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("keep", Background.KEEP),
        ("Transparent", Background.TRANSPARENT),
        ("black", Background.BLACK),
        ("white", Background.WHITE),
        ("10, 20,30", Background.rgb(10, 20, 30)),
        ("#FF8000", Background.rgb(255, 128, 0)),
        ("ff8000", Background.rgb(255, 128, 0)),
    ],
)
def test_parse(text: str, expected: Background) -> None:
    assert parse_background(text) == expected


@pytest.mark.parametrize("text", ["grey", "1,2", "1,2,x", "#12345", "300,0,0"])
def test_parse_rejects(text: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - the messages differ by cause
        parse_background(text)


def test_enums_are_lowercase_strings() -> None:
    assert [q.value for q in Quality] == ["fast", "balanced", "accurate", "maximum"]
    assert Device("gpu") is Device.GPU
    assert f"{Quality.FAST}" == "fast"


def test_errors() -> None:
    error = ImageReadError("bad file")
    assert isinstance(error, BugcropError)
    assert isinstance(error, OSError)
