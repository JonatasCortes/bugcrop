"""HTTP helpers: JSON APIs, image downloads and members of remote zip archives.

Every request retries rate limits, server errors and timeouts with growing pauses, and
gives up at once on answers that will not change (404, 403...). Remote zip archives are
read with HTTP range requests, so one image can be taken out of a 16 GB archive without
downloading the rest.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

USER_AGENT = "bugcrop-train (+https://github.com/JonatasCortes/bugcrop)"
MAX_BYTES = 40 * 2**20
ATTEMPTS = 4
CHUNK = 4 * 2**20
READ_AHEAD = 2**20


def retry_after(error: OSError, attempt: int) -> float | None:
    """Seconds to wait before retrying after ``error``, or None if retrying is pointless."""
    if isinstance(error, urllib.error.HTTPError):
        if error.code != 429 and error.code < 500:
            return None
        header = error.headers.get("Retry-After", "")
        if header.isdigit():
            return min(float(header), 60.0)
    return 2.0 ** (attempt + 1) * random.uniform(0.5, 1.5)


def _open(url: str, headers: dict[str, str], limit: int) -> bytes:
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"not an http(s) URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})  # noqa: S310
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                data: bytes = response.read(limit + 1)
        except OSError as error:
            wait = retry_after(error, attempt)
            if wait is None or attempt == ATTEMPTS - 1:
                raise
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            time.sleep(wait)
        else:
            if len(data) > limit:
                raise ValueError(f"{url} is larger than {limit} bytes")
            return data
    raise AssertionError("unreachable")


def fetch(url: str, *, limit: int = MAX_BYTES, headers: dict[str, str] | None = None) -> bytes:
    """Return the body at ``url``."""
    return _open(url, headers or {}, limit)


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    """Return the decoded JSON answer of ``url`` with ``params`` as its query string."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params, doseq=True)}"
    return json.loads(fetch(url))


def content_length(url: str) -> int:
    """Return the size in bytes of the file at ``url``, from a one-byte range request."""
    request = urllib.request.Request(  # noqa: S310
        url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        total = str(response.headers.get("Content-Range", "")).rpartition("/")[2]
        if response.status != 206 or not total.isdigit():
            raise OSError(f"{url} does not support range requests")
        return int(total)


class RemoteFile:
    """A read-only, seekable file over HTTP range requests (what ``zipfile`` needs)."""

    def __init__(self, url: str, size: int | None = None) -> None:
        self.url = url
        self.size = content_length(url) if size is None else size
        self._pos = 0
        self._start = 0
        self._buffer = b""

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = (0, self._pos, self.size)[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def read(self, n: int = -1) -> bytes:
        stop = self.size if n < 0 else min(self._pos + n, self.size)
        out = bytearray()
        while self._pos < stop:
            offset = self._pos - self._start
            if 0 <= offset < len(self._buffer):
                piece = self._buffer[offset : offset + stop - self._pos]
            else:
                # Small reads (zipfile asks for 4 KiB at a time) are served from one
                # larger request instead of one request each.
                end = min(self._pos + max(stop - self._pos, READ_AHEAD), self.size)
                piece = self._get(self._pos, min(end, self._pos + CHUNK))
                self._start, self._buffer = self._pos, piece
                piece = piece[: stop - self._pos]
            out += piece
            self._pos += len(piece)
        return bytes(out)

    def _get(self, start: int, stop: int) -> bytes:
        data = _open(self.url, {"Range": f"bytes={start}-{stop - 1}"}, stop - start)
        if not data:
            raise OSError(f"empty answer for bytes {start}-{stop - 1} of {self.url}")
        return data


def remote_zip(url: str) -> zipfile.ZipFile:
    """Open the zip archive at ``url`` without downloading it."""
    return zipfile.ZipFile(RemoteFile(url))  # duck-typed: zipfile only seeks, tells and reads
