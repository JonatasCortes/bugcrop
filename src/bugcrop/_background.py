"""What replaces the background around each organism."""

from __future__ import annotations

import re
from typing import ClassVar, cast, final

__all__ = ["Background"]

_HEX = re.compile(r"#?([0-9a-fA-F]{6})")


@final
class Background:
    """The background of the crops: kept, transparent or a solid color.

    Instances are immutable and compare by value, so ``Background.rgb(0, 0, 0)`` equals
    ``Background.BLACK``.

    Attributes
    ----------
    KEEP
        The default: the crop keeps the original pixels, neighbors included.
    TRANSPARENT
        Only the organism stays; the rest is transparent (an alpha channel, so the crops are
        saved in a format with alpha).
    BLACK, WHITE
        Only the organism stays, on a solid color.

    Examples
    --------
    >>> Background.rgb(255, 255, 255) == Background.WHITE
    True
    """

    KEEP: ClassVar[Background]
    TRANSPARENT: ClassVar[Background]
    BLACK: ClassVar[Background]
    WHITE: ClassVar[Background]

    __slots__ = ("_color", "_kind")
    _kind: str
    _color: tuple[int, int, int] | None

    def __init__(self, *_: object) -> None:
        raise TypeError("use Background.KEEP, TRANSPARENT, BLACK, WHITE or Background.rgb()")

    @classmethod
    def rgb(cls, r: int, g: int, b: int) -> Background:
        """Return a solid color background.

        Parameters
        ----------
        r, g, b
            Channel values, integers from 0 to 255.

        Returns
        -------
        Background
            The background of that color.

        Raises
        ------
        TypeError
            If a channel is not an integer.
        ValueError
            If a channel is outside 0-255.
        """
        for name, value in (("r", r), ("g", g), ("b", b)):
            # cast: the annotations say int, but callers may pass anything.
            if isinstance(value, bool) or not isinstance(cast("object", value), int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if not 0 <= value <= 255:
                raise ValueError(f"{name} must be between 0 and 255, got {value}")
        return _create("color", (r, g, b))

    @property
    def keeps_original(self) -> bool:
        """Whether the crops keep the original pixels around the organism."""
        return self._kind == "keep"

    @property
    def transparent(self) -> bool:
        """Whether everything but the organism is transparent."""
        return self._kind == "transparent"

    @property
    def color(self) -> tuple[int, int, int] | None:
        """The solid color as ``(r, g, b)``, or None if the background is not a color."""
        return self._color

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Background is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Background is immutable")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Background):
            return NotImplemented
        return (self._kind, self._color) == (other._kind, other._color)

    def __hash__(self) -> int:
        return hash((self._kind, self._color))

    def __repr__(self) -> str:
        names = {"keep": "KEEP", "transparent": "TRANSPARENT"}
        if self._kind in names:
            return f"Background.{names[self._kind]}"
        if self._color == (0, 0, 0):
            return "Background.BLACK"
        if self._color == (255, 255, 255):
            return "Background.WHITE"
        return f"Background.rgb{self._color}"

    def __reduce__(self) -> tuple[object, ...]:
        return (_create, (self._kind, self._color))


def _create(kind: str, color: tuple[int, int, int] | None = None) -> Background:
    instance = object.__new__(Background)
    object.__setattr__(instance, "_kind", kind)
    object.__setattr__(instance, "_color", color)
    return instance


Background.KEEP = _create("keep")
Background.TRANSPARENT = _create("transparent")
Background.BLACK = Background.rgb(0, 0, 0)
Background.WHITE = Background.rgb(255, 255, 255)


def parse_background(text: str) -> Background:
    """Read a background as the command line writes it.

    Accepts ``keep``, ``transparent``, ``black``, ``white``, ``R,G,B`` and ``#RRGGBB``
    (case-insensitive).
    """
    value = text.strip().lower()
    named = {
        "keep": Background.KEEP,
        "transparent": Background.TRANSPARENT,
        "black": Background.BLACK,
        "white": Background.WHITE,
    }
    if value in named:
        return named[value]
    if "," in value:
        parts = [p.strip() for p in value.split(",")]
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            r, g, b = (int(p) for p in parts)
            return Background.rgb(r, g, b)
    elif match := _HEX.fullmatch(value):
        digits = match.group(1)
        return Background.rgb(int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))
    raise ValueError(
        f"invalid background {text!r}: use keep, transparent, black, white, R,G,B or #RRGGBB"
    )
