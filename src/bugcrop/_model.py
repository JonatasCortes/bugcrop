"""Getting a model ready: `download` puts it in the cache once, `load` opens it.

The two steps are separate on purpose. Downloading is the only thing in the library that
uses the network, it happens only when asked for, and it says what it does. Loading never
downloads: a model that is not in the cache yet raises `ModelNotFoundError`, whose message
says how to download it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, final

from bugcrop._detector import Detector
from bugcrop._enums import Device, parse_device
from bugcrop._errors import ModelNotFoundError
from bugcrop._models._cache import cache_dir
from bugcrop._models._download import cached_model, download_model
from bugcrop._models._registry import ModelInfo, model_info, model_names
from bugcrop._runtime._session import create_session

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray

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
