"""Getting a model ready: `download` puts it in the cache once, `load` opens it.

The two steps are separate on purpose. Downloading is the only thing in the library that
uses the network, it happens only when asked for, and it says what it does. Loading never
downloads: a model that is not in the cache yet raises `ModelNotFoundError`, whose message
says how to download it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast, final

import numpy as np
from PIL import Image

from bugcrop._detector import Detector
from bugcrop._enums import Device, parse_device
from bugcrop._errors import ModelNotFoundError
from bugcrop._imageio import read_image
from bugcrop._models._cache import cache_dir
from bugcrop._models._download import cached_model, download_model
from bugcrop._models._registry import ModelInfo, model_info, model_names
from bugcrop._photo import Photo, PhotoStream, make_photo
from bugcrop._runtime._session import create_session
from bugcrop._sources import Item, expand, is_image_input

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from bugcrop._sources import ImageInput, Source

__all__ = ["Model", "download", "load", "open_detector"]


def download(models: str | Sequence[str], *, force: bool = False) -> None:
    """Download one model, or several, into the cache.

    A model already in the cache is not downloaded again, so calling this every time a
    script starts costs nothing after the first run. The download shows its progress on the
    terminal (standard error). The cache folder depends on the system; the environment
    variable ``BUGCROP_CACHE_DIR`` changes it.

    Parameters
    ----------
    models
        A model name, such as ``"nano"``, or a list of names.
    force
        Download again even if the model is in the cache, replacing the cached file.

    Raises
    ------
    TypeError, ValueError
        For a name that is not a string or that no model has; the message lists the models.
    ModelDownloadError
        When the download fails. The message says where to save the file if you download
        it by hand.

    Examples
    --------
    >>> import bugcrop
    >>> bugcrop.download("nano")  # doctest: +SKIP
    """
    names = [models] if isinstance(models, str) else list(models)
    if not names:
        raise ValueError(f"name at least one model; available: {', '.join(model_names())}")
    if not isinstance(cast("object", force), bool):
        raise TypeError(f"force must be True or False, got {type(force).__name__}")
    infos = [model_info(name) for name in names]  # every name is checked before downloading
    for info in infos:
        download_model(info, force=force)


def open_detector(info: ModelInfo, device: Device) -> Detector:
    """Open the cached model ``info`` on ``device``.

    Raises
    ------
    ModelNotFoundError
        If the model is not downloaded.
    GPUUnavailableError
        For ``Device.GPU`` without a usable accelerator.
    """
    path = cached_model(info)
    if path is None:
        raise ModelNotFoundError(
            f"model {info.name!r} is not downloaded yet. Download it once with "
            f'bugcrop.download("{info.name}"), or run "bugcrop download {info.name}" '
            "in a terminal."
        )
    session = create_session(path, device, cache_dir())
    name = session.get_inputs()[0].name

    def run(x: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        return session.run(None, {name: x})

    return Detector(run, info)


@final
class Model:
    """A model loaded on a device, ready to find organisms in images.

    Get one with `load`. One model can be shared between threads.

    Examples
    --------
    >>> import bugcrop
    >>> model = bugcrop.load("nano")  # doctest: +SKIP
    >>> photo = model.detect("bee.jpg")  # doctest: +SKIP
    >>> organisms = photo.candidates.filter(0.5)  # doctest: +SKIP

    Attributes
    ----------
    name
        The model's name, such as ``"nano"``.
    device
        Where the model runs, as requested.
    """

    def __init__(self, name: str, device: Device, detector: Detector) -> None:
        self.name = name
        self.device = device
        self._detector = detector

    def detect(self, image: ImageInput) -> Photo:
        """Find the organisms in one image.

        Parameters
        ----------
        image
            A path to an image file, a PIL image, or an ``H x W x 3`` uint8 RGB array
            (convert OpenCV's BGR first).

        Returns
        -------
        Photo
            The image and its candidates, most confident first.

        Raises
        ------
        TypeError
            If ``image`` is none of the above.
        ImageReadError
            If the file cannot be read.
        """
        if not is_image_input(image):
            raise TypeError(
                f"image must be a path, a PIL image or an array, got {type(image).__name__}"
            )
        payload = image if isinstance(image, (Image.Image, np.ndarray)) else Path(image)
        item = Item(0, payload)
        return make_photo(item, read_image(item.payload), self._detector)

    def detect_many(self, source: Source, *, skip_errors: bool = False) -> PhotoStream:
        """Find the organisms in many images, giving back one `Photo` at a time.

        Parameters
        ----------
        source
            A folder (walked recursively, in path order, skipping hidden files and files that
            are not images), an image as `detect` takes it, or a list of these.
        skip_errors
            If True, images that cannot be read are recorded in the stream's ``failures``
            and skipped; if False, the first one raises `ImageReadError`.

        Returns
        -------
        PhotoStream
            An iterator of `Photo`, in input order. Close it, or use it in a ``with`` block,
            when stopping before the end.

        Raises
        ------
        TypeError
            If ``source`` is none of the above.
        """
        if not (is_image_input(source) or hasattr(source, "__iter__")):
            raise TypeError(
                "source must be a path, a PIL image, an array or a list of them, "
                f"got {type(source).__name__}"
            )
        if not isinstance(cast("object", skip_errors), bool):
            raise TypeError(f"skip_errors must be True or False, got {type(skip_errors).__name__}")
        detector = self._detector
        return PhotoStream(
            expand(source),
            lambda item, loaded: make_photo(item, loaded, detector),
            skip_errors=skip_errors,
        )

    def __repr__(self) -> str:
        return f"Model(name={self.name!r}, device={self.device.value!r})"


def load(name: str, *, device: Device | str = Device.AUTO) -> Model:
    """Load a downloaded model on a device.

    Loading never downloads: download the model first with `download`.

    Parameters
    ----------
    name
        The model's name, such as ``"nano"``.
    device
        Where the model runs: ``"auto"`` (the default, which is currently the CPU),
        ``"cpu"`` or ``"gpu"``, or the same as a `Device`. See `Device` for what each means.

    Raises
    ------
    TypeError, ValueError
        For a name or device that is not a string or that names nothing known.
    ModelNotFoundError
        If the model is not downloaded; the message says how to download it.
    GPUUnavailableError
        For ``"gpu"`` without a usable accelerator; the message says what to install.

    Examples
    --------
    >>> import bugcrop
    >>> model = bugcrop.load("nano")  # doctest: +SKIP
    """
    info = model_info(name)
    chosen = parse_device(device)
    return Model(info.name, chosen, open_detector(info, chosen))
