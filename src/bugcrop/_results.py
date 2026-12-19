"""What processing images gives back: `ResultStream`, `Result` and `Crop`.

A `Result` is one image and its organisms; each `Crop` is one organism. Their pictures are
made only when used, so going through results without saving them costs almost nothing.
`Layout` holds what a result and its crops share to name and place their files.
"""

from __future__ import annotations

import logging
import shutil
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cached_property
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, final

from bugcrop._compose import SoftMask, compose, hard, place
from bugcrop._errors import ImageReadError
from bugcrop._geometry import BBox, crop_window, union
from bugcrop._imageio import Loaded, Meta, output_format, read_image, write_image

if TYPE_CHECKING:
    import os
    from types import TracebackType

    import numpy as np
    from numpy.typing import NDArray
    from PIL import Image

    from bugcrop._background import Background
    from bugcrop._sources import Item

__all__ = ["Crop", "Layout", "Result", "ResultStream"]

log = logging.getLogger("bugcrop")


@final
class Layout:
    """Where and how an image's files are written: shared by a result and its crops."""

    __slots__ = ("background", "folder", "meta", "padding", "path", "square", "stem")

    def __init__(
        self,
        *,
        index: int,
        path: Path | None,
        folder: PurePath,
        meta: Meta,
        background: Background,
        padding: float,
        square: bool,
    ) -> None:
        self.path = path
        self.stem = path.stem if path is not None else f"image_{index:06d}"
        self.folder = folder
        self.meta = meta
        self.background = background
        self.padding = padding
        self.square = square

    def target(self, directory: str | os.PathLike[str], stem: str, extension: str) -> Path:
        """Return the file ``stem + extension`` in ``directory``, below the mirrored subfolder."""
        return Path(directory) / self.folder / f"{stem}{extension}"

    def window(self, box: BBox, size: tuple[int, int]) -> BBox:
        """Return the crop window of ``box`` in an image of ``size``."""
        return crop_window(
            box,
            size,
            padding=self.padding,
            square=self.square,
            keep_background=self.background.keeps_original,
        )


@final
class Crop:
    """One organism found in an image.

    Attributes
    ----------
    index : int
        Position among the image's organisms; 0 is the most confident.
    score : float
        The model's confidence, in ``[0, 1]``.
    bbox : BBox
        The organism's tight box in the original image.
    region : BBox
        The crop's window in the original image. With a replaced background it may extend
        past the image.
    """

    def __init__(
        self, index: int, score: float, mask: SoftMask, image: Image.Image, layout: Layout
    ) -> None:
        self.index = index
        self.score = score
        self.bbox = mask.box
        self.region = layout.window(mask.box, image.size)
        self._soft = mask
        self._original = image
        self._layout = layout

    @cached_property
    def image(self) -> Image.Image:
        """The crop: RGB, or RGBA with ``Background.TRANSPARENT``. Made on first access."""
        return compose(self._original, self.region, [self._soft], self._layout.background)

    @cached_property
    def mask(self) -> NDArray[np.bool_]:
        """The organism's pixels over the crop (``height x width`` booleans)."""
        return hard(place([self._soft], self.region))

    def save(
        self,
        directory: str | os.PathLike[str],
        *,
        name: str | None = None,
        format: str | None = None,
    ) -> Path:
        """Write the crop to ``directory`` as ``{stem}_{index:02d}{ext}`` and return its path.

        Parameters
        ----------
        directory
            Where to write; created if needed. A folder input's subfolders are mirrored
            below it. Existing files are overwritten.
        name
            Replaces the stem, which is the source file's (``image_{index:06d}`` in memory).
        format
            ``"png"``, ``"jpeg"``, ``"webp"`` or ``"tiff"``; by default the source's.

        Raises
        ------
        ValueError
            For an unknown format, or JPEG with a transparent background.
        """
        layout = self._layout
        kind, extension = output_format(layout.meta, format, layout.background.transparent)
        stem = f"{name if name is not None else layout.stem}_{self.index:02d}"
        return write_image(self.image, layout.target(directory, stem, extension), kind, layout.meta)

    def __repr__(self) -> str:
        return (
            f"Crop(index={self.index}, score={self.score:.3f}, bbox={tuple(self.bbox)}, "
            f"region={tuple(self.region)})"
        )


@final
class Result:
    """An image and the organisms found in it.

    Attributes
    ----------
    source : str or None
        The image's path; None for images given in memory.
    index : int
        The image's position in the input.
    image : PIL.Image.Image
        The original, upright (EXIF orientation applied) and in RGB.
    crops : tuple of Crop
        The organisms, most confident first; empty when nothing was found.
    size : tuple of int
        ``(width, height)`` of the original.
    """

    def __init__(
        self,
        index: int,
        image: Image.Image,
        crops: tuple[Crop, ...],
        masks: list[SoftMask],
        layout: Layout,
    ) -> None:
        self.source = str(layout.path) if layout.path is not None else None
        self.index = index
        self.image = image
        self.crops = crops
        self.size = image.size
        self._masks = masks
        self._layout = layout

    def save(
        self,
        directory: str | os.PathLike[str],
        *,
        name: str | None = None,
        format: str | None = None,
    ) -> Path:
        """Write the smallest crop holding every organism and return its path.

        The crop follows the same geometry and background as each organism's. With no
        organism the original is written: its bytes are copied when the format stays.
        Parameters as in `Crop.save`; the file is ``{stem}{ext}``.

        Raises
        ------
        ValueError
            For an unknown format, or JPEG with a transparent background.
        """
        layout = self._layout
        stem = name if name is not None else layout.stem
        if not self.crops:
            kind, extension = output_format(layout.meta, format, transparent=False)
            target = layout.target(directory, stem, extension)
            if layout.path is not None and kind == layout.meta.format:
                target.parent.mkdir(parents=True, exist_ok=True)
                if not (target.exists() and target.samefile(layout.path)):
                    shutil.copyfile(layout.path, target)
                return target
            return write_image(self.image, target, kind, layout.meta)
        kind, extension = output_format(layout.meta, format, layout.background.transparent)
        window = layout.window(union([c.bbox for c in self.crops]), self.size)
        picture = compose(self.image, window, self._masks, layout.background)
        return write_image(picture, layout.target(directory, stem, extension), kind, layout.meta)

    def save_crops(
        self,
        directory: str | os.PathLike[str],
        *,
        format: str | None = None,
    ) -> list[Path]:
        """Write each organism's crop (see `Crop.save`) and return their paths."""
        return [crop.save(directory, format=format) for crop in self.crops]

    def __repr__(self) -> str:
        where = repr(self.source) if self.source is not None else f"<memory #{self.index}>"
        return f"Result(source={where}, size={self.size}, crops={len(self.crops)})"


def build(
    item: Item,
    loaded: Loaded,
    found: list[tuple[float, SoftMask]],
    *,
    background: Background,
    padding: float,
    square: bool,
) -> Result:
    """Assemble the result of ``item`` from its detections, most confident first."""
    layout = Layout(
        index=item.index,
        path=loaded.path,
        folder=item.folder,
        meta=loaded.meta,
        background=background,
        padding=padding,
        square=square,
    )
    crops = tuple(
        Crop(i, score, mask, loaded.image, layout) for i, (score, mask) in enumerate(found)
    )
    return Result(item.index, loaded.image, crops, [mask for _, mask in found], layout)


@final
class ResultStream(Iterator[Result]):
    """The results of `Cropper.process`, in the order of the input.

    Images are read ahead in a few threads while the model runs on the current one.

    Attributes
    ----------
    failures : list of (str or int, BaseException)
        With ``skip_errors=True``, the images that could not be read: their path, or their
        index in the input for images in memory, and the error.
    """

    def __init__(
        self,
        items: Iterator[Item],
        process: Callable[[Item, Loaded], Result],
        *,
        skip_errors: bool,
        workers: int,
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

    def __next__(self) -> Result:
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

    def __enter__(self) -> ResultStream:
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
