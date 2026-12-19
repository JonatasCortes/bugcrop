"""``Cropper``, the library's entry point: it ties the model, the detector and the results.

Creating one finds the model (downloading it once), opens an ONNX Runtime session on the
requested device and wraps it in a `Detector`. Processing reads each image, runs the
detector and hands the detections to `build`, which makes the `Result`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, cast, final

import numpy as np
from PIL import Image

from bugcrop._background import Background
from bugcrop._detector import Detector
from bugcrop._enums import Device
from bugcrop._imageio import Loaded, read_image
from bugcrop._models._cache import cache_dir
from bugcrop._models._download import ensure_model
from bugcrop._models._registry import model_info
from bugcrop._results import Result, ResultStream, build
from bugcrop._runtime._session import create_session
from bugcrop._sources import Item, expand, is_image_input

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bugcrop._sources import ImageInput, Source

__all__ = ["Cropper"]

READERS = min(4, os.cpu_count() or 1)  # threads reading images ahead of the model


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return float(value)


@final
class Cropper:
    """Find every organism in images and crop each one.

    Creating a cropper picks the device, downloads the model on first use and loads it, so
    errors show up here rather than in the middle of a batch. One instance can be shared
    between threads.

    Parameters
    ----------
    device
        Where the model runs. ``Device.AUTO`` (the default) uses the CPU; ``Device.GPU``
        uses CUDA, CoreML or DirectML, whichever works first.
    padding
        Margin around each organism, as a fraction of its longer side; ``>= 0``.
    background
        What surrounds the organism in the crop: the original (``Background.KEEP``),
        transparency or a solid color.
    threshold
        The lowest confidence, between 0 and 1 (exclusive), of an organism to crop.
    square
        Whether crops are square.

    Raises
    ------
    TypeError, ValueError
        For an argument of the wrong type or out of range.
    GPUUnavailableError
        For ``Device.GPU`` without a usable accelerator; the message says what to install.
    ModelDownloadError
        When the model is not in the cache and cannot be downloaded.

    Examples
    --------
    >>> from bugcrop import Cropper
    >>> cropper = Cropper(padding=0.2)  # doctest: +SKIP
    >>> for result in cropper.process("photos/"):  # doctest: +SKIP
    ...     result.save_crops("crops/")
    """

    def __init__(
        self,
        *,
        device: Device = Device.AUTO,
        padding: float = 0.1,
        background: Background = Background.KEEP,
        threshold: float = 0.5,
        square: bool = True,
    ) -> None:
        if not isinstance(cast("object", device), str):
            raise TypeError(f"device must be a Device, got {type(device).__name__}")
        self.device = Device(device)  # also accepts the value, "gpu"; ValueError otherwise
        self.padding = _number("padding", padding)
        if self.padding < 0:
            raise ValueError(f"padding must be >= 0, got {padding}")
        if not isinstance(cast("object", background), Background):
            raise TypeError(
                f"background must be a Background (such as Background.KEEP), "
                f"got {type(background).__name__}"
            )
        self.background = background
        self.threshold = _number("threshold", threshold)
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold must be between 0 and 1 (exclusive), got {threshold}")
        if not isinstance(cast("object", square), bool):
            raise TypeError(f"square must be True or False, got {type(square).__name__}")
        self.square = square

        info = model_info()
        session = create_session(ensure_model(info), self.device, cache_dir())
        name = session.get_inputs()[0].name

        def run(x: NDArray[np.float32]) -> list[NDArray[np.float32]]:
            return session.run(None, {name: x})

        self._detector = Detector(run, info)

    def process(self, source: Source, *, skip_errors: bool = False) -> ResultStream:
        """Process one image or many, yielding their results in input order.

        Parameters
        ----------
        source
            A path to an image or to a folder (walked recursively, its subfolders mirrored
            when saving), a PIL image, an ``H x W x 3`` uint8 RGB array (convert OpenCV's
            BGR first), or an iterable of these.
        skip_errors
            If True, images that cannot be read are recorded in ``failures`` of the stream
            and skipped; if False, the first one raises `ImageReadError`.

        Returns
        -------
        ResultStream
            An iterator of `Result`; close it (or use it in a ``with``) when stopping early.

        Raises
        ------
        TypeError
            If ``source`` is not one of the types above.
        """
        if not (is_image_input(source) or hasattr(source, "__iter__")):
            raise TypeError(
                "source must be a path, a PIL image, an array or an iterable of them, "
                f"got {type(source).__name__}"
            )
        return ResultStream(expand(source), self._result, skip_errors=skip_errors, workers=READERS)

    def process_one(self, image: ImageInput) -> Result:
        """Process a single image (a path, a PIL image or an RGB array).

        Raises
        ------
        ImageReadError
            If the file cannot be read.
        """
        if not is_image_input(image):
            raise TypeError(
                f"image must be a path, a PIL image or an array, got {type(image).__name__}"
            )
        payload = image if isinstance(image, (Image.Image, np.ndarray)) else Path(image)
        item = Item(0, payload)
        return self._result(item, read_image(item.payload))

    def _result(self, item: Item, loaded: Loaded) -> Result:
        found = self._detector.detect(loaded.image, self.threshold)
        return build(
            item,
            loaded,
            [(d.score, d.soft) for d in found],
            background=self.background,
            padding=self.padding,
            square=self.square,
        )

    def __repr__(self) -> str:
        return (
            f"Cropper(device={self.device!s}, padding={self.padding}, "
            f"background={self.background!r}, threshold={self.threshold}, square={self.square})"
        )
