"""Exceptions raised by bugcrop."""

from __future__ import annotations

__all__ = [
    "BugcropError",
    "GPUUnavailableError",
    "ImageReadError",
    "ModelDownloadError",
    "ModelNotFoundError",
]


class BugcropError(Exception):
    """Base class of every error raised by bugcrop."""


class GPUUnavailableError(BugcropError):
    """``Device.GPU`` was requested, but no usable accelerator was found.

    The message includes the command that installs a runtime with GPU support on this machine.
    """


class ModelDownloadError(BugcropError):
    """A model could not be downloaded, or the downloaded file failed its checksum.

    The message includes the URL and the path where the file can be placed by hand.
    """


class ModelNotFoundError(BugcropError):
    """A model was loaded before being downloaded.

    The message names the call that downloads it, such as ``bugcrop.download("nano")``.
    """


class ImageReadError(BugcropError, OSError):
    """An image file could not be read or decoded; ``filename`` is the file."""

    def __str__(self) -> str:
        # OSError would show "[Errno None] None: <filename>" once filename is set.
        return str(self.args[0]) if self.args else ""
