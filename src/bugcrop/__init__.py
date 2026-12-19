"""Detect insects and other small invertebrates in images and crop each one.

Download a model once with `download`, then start with `Cropper`: it loads the model, finds
the organisms in each image and returns a `Result` per image, with one `Crop` per organism,
ready to save.

Only the names listed in ``__all__`` are public. Every module or package whose
name starts with an underscore is private and may change without notice.
"""

import logging

from bugcrop._background import Background
from bugcrop._cropper import Cropper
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
from bugcrop._results import Crop, Result, ResultStream
from bugcrop._version import __version__

logging.getLogger("bugcrop").addHandler(logging.NullHandler())

__all__ = [
    "BBox",
    "Background",
    "BugcropError",
    "Candidates",
    "Crop",
    "Cropper",
    "Device",
    "GPUUnavailableError",
    "ImageReadError",
    "Model",
    "ModelDownloadError",
    "ModelNotFoundError",
    "Organism",
    "Photo",
    "PhotoStream",
    "Result",
    "ResultStream",
    "__version__",
    "download",
    "load",
]
