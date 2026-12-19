"""Detect insects and other small invertebrates in images and crop each one.

Only the names listed in ``__all__`` are public. Every module or package whose
name starts with an underscore is private and may change without notice.
"""

from bugcrop._background import Background
from bugcrop._enums import Device, Quality
from bugcrop._errors import BugcropError, GPUUnavailableError, ImageReadError, ModelDownloadError
from bugcrop._geometry import BBox
from bugcrop._version import __version__

__all__ = [
    "BBox",
    "Background",
    "BugcropError",
    "Device",
    "GPUUnavailableError",
    "ImageReadError",
    "ModelDownloadError",
    "Quality",
    "__version__",
]
