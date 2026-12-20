"""What a download shows while it runs.

A model is downloaded only when someone asks for it (``bugcrop.download`` or the
``bugcrop download`` command), so the download always says what it is doing, on standard
error. On a terminal the progress is one line rewritten in place; anywhere else, such as a
log file or a notebook, it is a new line every 10%.
"""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["DownloadProgress", "say"]

REFRESH = 0.1  # seconds between redraws of the line on a terminal
STEP = 10  # percent between lines when not on a terminal


def say(message: str) -> None:
    """Print ``message`` on its own line of standard error (if there is one)."""
    stream = sys.stderr
    if stream is not None:  # pyright: ignore[reportUnnecessaryComparison] - None under pythonw
        print(f"bugcrop: {message}", file=stream, flush=True)


def _mb(size: float) -> str:
    return f"{size / 1e6:.1f} MB"


def _duration(seconds: float) -> str:
    seconds = round(seconds)
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


class DownloadProgress:
    """The progress of one download of ``total`` bytes."""

    def __init__(
        self, name: str, total: int, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.name = name
        self.total = max(total, 1)
        self.clock = clock
        self.stream: TextIO | None = sys.stderr
        self.live = self.stream is not None and self.stream.isatty()
        self.started = clock()
        self.drawn = -REFRESH  # when the line was last drawn
        self.step = 0  # last percentage step printed when not on a terminal
        self.width = 0

    def update(self, done: int) -> None:
        """Report that ``done`` bytes have arrived."""
        if self.stream is None:
            return
        percent = min(100, 100 * done // self.total)
        now = self.clock()
        if self.live:
            if now - self.drawn < REFRESH and done < self.total:
                return
            self.drawn = now
            elapsed = now - self.started
            text = (
                f"bugcrop: downloading {self.name}: {_mb(done)} of {_mb(self.total)} ({percent}%)"
            )
            if elapsed > 0 and done:
                rate = done / elapsed
                text += f", {_mb(rate)}/s, {_duration((self.total - done) / rate)} left"
            self.stream.write("\r" + text.ljust(self.width))
            self.stream.flush()
            self.width = len(text)
        elif percent >= self.step + STEP:
            self.step = percent - percent % STEP
            print(
                f"bugcrop: downloading {self.name}: {self.step}% "
                f"({_mb(done)} of {_mb(self.total)})",
                file=self.stream,
                flush=True,
            )

    def end(self) -> None:
        """End the progress line, so that whatever comes next starts on its own line."""
        if self.stream is not None and self.live and self.width:
            self.stream.write("\n")
            self.stream.flush()
            self.width = 0

    def elapsed(self) -> str:
        """How long the download has taken so far, for people."""
        return _duration(self.clock() - self.started)
