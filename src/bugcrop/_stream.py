"""Images read ahead in a few threads while the model works on the current one.

`Stream` turns the numbered images of `_sources.expand` into whatever ``process`` makes of
each, in input order, and keeps track of the images that could not be read.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Self, TypeVar

from bugcrop._errors import ImageReadError
from bugcrop._imageio import Loaded, read_image

if TYPE_CHECKING:
    from types import TracebackType

    from bugcrop._sources import Item

__all__ = ["READERS", "Stream"]

log = logging.getLogger("bugcrop")

READERS = min(4, os.cpu_count() or 1)  # threads reading images ahead of the model

T = TypeVar("T")


class Stream(Iterator[T]):
    """What ``process`` makes of each image, in the order of the input.

    Attributes
    ----------
    failures : list of (str or int, BaseException)
        With ``skip_errors=True``, the images that could not be read: their path, or their
        index in the input for images in memory, and the error.
    """

    def __init__(
        self,
        items: Iterator[Item],
        process: Callable[[Item, Loaded], T],
        *,
        skip_errors: bool,
        workers: int = READERS,
    ) -> None:
        self.failures: list[tuple[str | int, BaseException]] = []
        self._items = items
        self._process = process
        self._skip_errors = skip_errors
        self._ahead = 2 * workers  # bounds memory: never more images read than this
        self._executor = ThreadPoolExecutor(workers, thread_name_prefix="bugcrop-read")
        self._pending: deque[tuple[Item, Future[Loaded]]] = deque()
        self._closed = False

    def _fill(self) -> None:
        while not self._closed and len(self._pending) < self._ahead:
            item = next(self._items, None)
            if item is None:
                return
            future = self._executor.submit(read_image, item.payload)
            self._pending.append((item, future))

    def __next__(self) -> T:
        try:
            while True:
                self._fill()
                if not self._pending:
                    raise StopIteration
                item, future = self._pending.popleft()
                self._fill()
                try:
                    loaded = future.result()
                except ImageReadError as error:
                    if not self._skip_errors:
                        raise
                    self.failures.append((item.key, error))
                    log.warning("skipped %s: %s", item.key, error)
                    continue
                return self._process(item, loaded)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Stop reading ahead and release the threads; iteration then ends."""
        self._closed = True
        for _, future in self._pending:
            future.cancel()
        self._pending.clear()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            self._executor.shutdown(wait=False, cancel_futures=True)
