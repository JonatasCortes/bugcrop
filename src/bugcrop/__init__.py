"""Detect insects and other small invertebrates in images and crop each one.

Start with `Cropper`: it loads the model, finds the organisms in each image and returns a
`Result` per image, with one `Crop` per organism, ready to save.

Only the names listed in ``__all__`` are public. Every module or package whose
name starts with an underscore is private and may change without notice.
"""

import logging

from bugcrop._background import Background
from bugcrop._cropper import Cropper
from bugcrop._enums import Device
from bugcrop._errors import BugcropError, GPUUnavailableError, ImageReadError, ModelDownloadError
from bugcrop._geometry import BBox
from bugcrop._results import Crop, Result, ResultStream
from bugcrop._version import __version__

logging.getLogger("bugcrop").addHandler(logging.NullHandler())

__all__ = [
    "BBox",
    "Background",
    "BugcropError",
    "Crop",
    "Cropper",
    "Device",
    "GPUUnavailableError",
    "ImageReadError",
    "ModelDownloadError",
    "Result",
    "ResultStream",
    "__version__",
]
