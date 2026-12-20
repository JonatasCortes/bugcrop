"""Detect insects and other small invertebrates in images and crop each one.

Download a model once with `download`, open it with `load`, and find what is in a photo
with `Model.detect` (or many photos with `Model.detect_many`). Each `Photo` holds its
`Candidates`; `Candidates.filter` keeps the organisms worth keeping, and `Organism.crop`
cuts each one out as a `Crop`, ready to save.

Only the names listed in ``__all__`` are public. Every module or package whose
name starts with an underscore is private and may change without notice.
"""

import logging

from bugcrop._background import Background
from bugcrop._crop import Crop
from bugcrop._enums import Device
from bugcrop._errors import (
    BugcropError,
    GPUUnavailableError,
    ImageReadError,
    ModelDownloadError,
    ModelNotFoundError,
)
from bugcrop._geometry import BBox
from bugcrop._model import Model, download, load
from bugcrop._photo import Candidates, Organism, Photo, PhotoStream
from bugcrop._version import __version__

logging.getLogger("bugcrop").addHandler(logging.NullHandler())

__all__ = [
    "BBox",
    "Background",
    "BugcropError",
    "Candidates",
    "Crop",
    "Device",
    "GPUUnavailableError",
    "ImageReadError",
    "Model",
    "ModelDownloadError",
    "ModelNotFoundError",
    "Organism",
    "Photo",
    "PhotoStream",
    "__version__",
    "download",
    "load",
]
