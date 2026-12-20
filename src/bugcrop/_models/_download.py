"""Download a model into the cache, safely, saying what happens on standard error.

* The file is written as ``.part``, checked against its sha256 and only then renamed, so a
  cached model is always complete.
* A lock file (created with ``O_CREAT | O_EXCL``) keeps parallel jobs, such as HPC array
  jobs sharing a cache, from downloading the same model at once. The downloader refreshes the
  lock as it goes; a lock nobody refreshed for ``STALE`` seconds is left from a dead process.
* Rate limits, server errors and timeouts are retried with growing waits. ``urllib`` honors
  the proxy environment variables.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import random
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import TYPE_CHECKING

from bugcrop._errors import ModelDownloadError
from bugcrop._models._cache import cache_dir
from bugcrop._models._progress import DownloadProgress, say
from bugcrop._version import __version__

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from bugcrop._models._registry import ModelInfo

__all__ = ["cached_model", "download_model", "model_path"]

CHUNK = 1 << 20
ATTEMPTS = 4
TIMEOUT = 60.0
STALE = 120.0  # seconds without progress before a lock counts as abandoned
WAIT = 3600.0  # longest wait for another process's download
BUSY = 5.0  # seconds Windows may take to finish deleting a released lock


def model_path(info: ModelInfo) -> Path:
    """Where the model's file lives in the cache, downloaded or not."""
    return cache_dir() / "models" / info.file


def cached_model(info: ModelInfo) -> Path | None:
    """Return the model's file if it is downloaded, else None. Never touches the network."""
    path = model_path(info)
    return path if _complete(path, info) else None


def download_model(info: ModelInfo, *, force: bool = False) -> Path:
    """Download the model unless it is already in the cache (always, with ``force``).

    Returns the file's path.

    Raises
    ------
    ModelDownloadError
        On network or checksum failure.
    """
    path = model_path(info)
    folder = path.parent
    if not force and _complete(path, info):
        say(f"{info.name} is already downloaded: {path}")
        return path
    manual = (
        f"Download {info.url or 'the model'} by hand and save it as {path} (sha256 {info.sha256})."
    )
    if not info.url:
        raise ModelDownloadError(f"model {info.name!r} has no download address yet. {manual}")
    folder.mkdir(parents=True, exist_ok=True)
    with _lock(path.with_name(path.name + ".lock"), info.name):
        if force or not _complete(path, info):  # another process may have finished it
            _download(info, path, manual)
        else:
            say(f"{info.name} was downloaded by another process: {path}")
    return path


def _complete(path: Path, info: ModelInfo) -> bool:
    # A size check is enough here: files only get this name after their checksum passed.
    try:
        return path.stat().st_size == info.size
    except OSError:
        return False


@contextlib.contextmanager
def _lock(lock: Path, name: str) -> Generator[None]:
    """Hold ``lock``, waiting while another live process holds it."""
    deadline = time.monotonic() + WAIT
    busy_until = time.monotonic() + BUSY
    waited = False
    system: str = sys.platform  # a variable: type checkers would prune the other systems
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except PermissionError as error:
            # Windows refuses to create a file that another process is still deleting, as
            # happens right after it releases the lock; elsewhere this is a real problem.
            if system != "win32" or time.monotonic() > busy_until:
                raise ModelDownloadError(
                    f"cannot create {lock}: {error.strerror}. Check that the cache folder is "
                    "writable, or move it with BUGCROP_CACHE_DIR."
                ) from error
            time.sleep(0.05)
            continue
        except FileExistsError:
            try:
                idle = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue  # released between the two calls
            if idle > STALE:
                say(f"removing an abandoned download lock: {lock}")
                lock.unlink(missing_ok=True)
                continue
            if time.monotonic() > deadline:
                raise ModelDownloadError(f"timed out waiting for {lock} to be released") from None
            if not waited:
                say(f"another process is downloading {name}; waiting for it")
                waited = True
            time.sleep(1.0)
            continue
        os.close(fd)
        break
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _download(info: ModelInfo, path: Path, manual: str) -> None:
    part = path.with_name(path.name + ".part")
    lock = path.with_name(path.name + ".lock")
    say(f"downloading {info.name} ({info.size / 1e6:.1f} MB) from {info.url}")
    for attempt in range(ATTEMPTS):
        progress = DownloadProgress(info.name, info.size)
        try:
            digest = _fetch(info.url, part, lock, progress)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            progress.end()
            wait = retry_after(error, attempt)
            if isinstance(error, urllib.error.HTTPError):
                error.close()  # it holds the server's response open
            if wait is None or attempt == ATTEMPTS - 1:
                part.unlink(missing_ok=True)
                raise ModelDownloadError(explain(error, info.url, manual)) from error
            say(f"download failed ({error}); retrying in {wait:.0f} s")
            time.sleep(wait)
            continue
        progress.end()
        size = part.stat().st_size
        if size != info.size or digest != info.sha256:
            part.unlink(missing_ok=True)
            raise ModelDownloadError(
                f"the file downloaded from {info.url} is corrupted or not the expected one "
                f"(sha256 {digest}, {size} bytes). {manual}"
            )
        part.replace(path)
        say(f"downloaded {info.name} in {progress.elapsed()}: {path}")
        return


def _fetch(url: str, part: Path, lock: Path, progress: DownloadProgress) -> str:
    """Stream ``url`` into ``part`` and return its sha256."""
    request = urllib.request.Request(  # noqa: S310 - registry URLs are https
        url, headers={"User-Agent": f"bugcrop/{__version__}"}
    )
    digest = hashlib.sha256()
    done = 0
    progress.update(done)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response, part.open("wb") as out:  # noqa: S310
        while chunk := response.read(CHUNK):
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            progress.update(done)
            os.utime(lock)  # still alive: keeps waiting processes from taking over
    return digest.hexdigest()


def retry_after(error: BaseException, attempt: int) -> float | None:
    if isinstance(error, urllib.error.HTTPError):
        if error.code != 429 and error.code < 500:
            return None  # missing or forbidden: asking again will not help
        header = error.headers.get("Retry-After", "") if error.headers else ""
        if header.isdigit():
            return min(float(header), 60.0)
    elif isinstance(error, urllib.error.URLError) and isinstance(error.reason, ssl.SSLError):
        return None
    return 2.0 ** (attempt + 1) * random.uniform(0.5, 1.5)  # noqa: S311 - jitter, not crypto


def explain(error: BaseException, url: str, manual: str) -> str:
    if isinstance(error, urllib.error.HTTPError):
        reason: object = f"HTTP {error.code} {error.reason}"
    elif isinstance(error, urllib.error.URLError):
        reason = error.reason
    else:
        reason = error
    message = f"could not download {url}: {reason}."
    if isinstance(reason, ssl.SSLCertVerificationError) and sys.platform == "darwin":
        message += (
            " Python cannot verify SSL certificates: if it was installed from python.org, run"
            " 'Install Certificates.command' in its Applications folder."
        )
    return f"{message} {manual}"
