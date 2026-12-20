from __future__ import annotations

import hashlib
import http.server
import io
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from bugcrop import ModelDownloadError
from bugcrop._models import _cache, _download, _progress
from bugcrop._models._registry import DEFAULT, ModelInfo, model_info

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

PAYLOAD = b"not really a model, but bytes all the same" * 1000


class Server:
    """A local HTTP server whose responses each test scripts."""

    def __init__(self) -> None:
        self.statuses: list[int] = []  # served in order before the payload
        self.hits = 0
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.hits += 1
                status = owner.statuses.pop(0) if owner.statuses else 200
                self.send_response(status)
                self.send_header("Content-Length", str(len(PAYLOAD) if status == 200 else 0))
                if status == 503:
                    self.send_header("Retry-After", "0")
                self.end_headers()
                if status == 200:
                    self.wfile.write(PAYLOAD)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/model.onnx"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server() -> Iterator[Server]:
    running = Server()
    yield running
    running.close()


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("BUGCROP_CACHE_DIR", str(tmp_path / "cache"))

    def no_jitter(low: float, high: float) -> float:
        return 0.0

    monkeypatch.setattr(random, "uniform", no_jitter)  # no waits
    return tmp_path / "cache"


def info_for(url: str, payload: bytes = PAYLOAD) -> ModelInfo:
    return replace(
        model_info("nano"),
        url=url,
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        file="test.onnx",
    )


def test_registry_has_the_default_model() -> None:
    info = model_info(DEFAULT)
    assert info.input == 312
    assert len(info.sha256) == 64
    assert info.size > 0
    with pytest.raises(ValueError, match=r"unknown model 'huge'; available: nano"):
        model_info("huge")
    with pytest.raises(TypeError, match="string"):
        model_info(3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_downloads_once_and_reuses_the_cache(
    server: Server, cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    info = info_for(server.url)
    assert _download.cached_model(info) is None
    path = _download.download_model(info)
    assert path == cache / "models" / "test.onnx" == _download.cached_model(info)
    assert path.read_bytes() == PAYLOAD
    assert not list(path.parent.glob("*.part"))
    assert not list(path.parent.glob("*.lock"))
    err = capsys.readouterr().err
    assert f"bugcrop: downloading nano (0.0 MB) from {server.url}" in err
    assert "bugcrop: downloading nano: 100%" in err
    assert re.search(rf"bugcrop: downloaded nano in \d+ s: {re.escape(str(path))}\n", err)
    _download.download_model(info)
    assert server.hits == 1
    assert capsys.readouterr().err == f"bugcrop: nano is already downloaded: {path}\n"


def test_force_downloads_again(server: Server, cache: Path) -> None:
    info = info_for(server.url)
    path = _download.download_model(info)
    path.write_bytes(b"x" * len(PAYLOAD))  # same size: would pass for a complete file
    assert _download.download_model(info, force=True).read_bytes() == PAYLOAD
    assert server.hits == 2


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_progress_on_a_terminal_is_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = Terminal()
    monkeypatch.setattr(sys, "stderr", stream)
    now = [0.0]
    progress = _progress.DownloadProgress("nano", 100_000_000, clock=lambda: now[0])
    progress.update(0)
    now[0] = 10.0
    progress.update(25_000_000)
    progress.update(26_000_000)  # too soon to redraw
    now[0] = 80.0
    progress.update(100_000_000)
    progress.end()
    lines = stream.getvalue().split("\r")
    assert lines[1].startswith("bugcrop: downloading nano: 0.0 MB of 100.0 MB (0%)")
    assert lines[2].rstrip() == (
        "bugcrop: downloading nano: 25.0 MB of 100.0 MB (25%), 2.5 MB/s, 30 s left"
    )
    assert lines[3].startswith("bugcrop: downloading nano: 100.0 MB of 100.0 MB (100%)")
    assert len(lines) == 4
    assert stream.getvalue().endswith("\n")
    assert progress.elapsed() == "1 min 20 s"


def test_progress_elsewhere_is_a_line_every_ten_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    progress = _progress.DownloadProgress("nano", 1000)
    for done in range(0, 1001, 50):
        progress.update(done)
    progress.end()
    lines = stream.getvalue().splitlines()
    assert len(lines) == 10
    assert lines[0] == "bugcrop: downloading nano: 10% (0.0 MB of 0.0 MB)"
    assert lines[-1].startswith("bugcrop: downloading nano: 100%")


def test_progress_without_standard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)  # pythonw on Windows
    progress = _progress.DownloadProgress("nano", 1000)
    progress.update(500)
    progress.end()
    _progress.say("nothing to see")


def test_retries_server_errors(server: Server, cache: Path) -> None:
    server.statuses = [503, 500]
    assert _download.download_model(info_for(server.url)).read_bytes() == PAYLOAD
    assert server.hits == 3


def test_does_not_retry_a_missing_file(server: Server, cache: Path) -> None:
    server.statuses = [404]
    with pytest.raises(ModelDownloadError, match=r"404.*save it as"):
        _download.download_model(info_for(server.url))
    assert server.hits == 1


def test_rejects_a_corrupted_download(server: Server, cache: Path) -> None:
    with pytest.raises(ModelDownloadError, match="corrupted"):
        _download.download_model(info_for(server.url, payload=b"something else"))
    assert not list((cache / "models").iterdir())


def test_a_file_saved_by_hand_counts_as_downloaded(server: Server, cache: Path) -> None:
    target = cache / "models" / "test.onnx"
    target.parent.mkdir(parents=True)
    target.write_bytes(PAYLOAD)
    assert _download.cached_model(info_for(server.url)) == target
    assert _download.download_model(info_for(server.url)) == target
    assert server.hits == 0


def test_unpublished_model_says_so(cache: Path) -> None:
    with pytest.raises(ModelDownloadError, match="no download address"):
        _download.download_model(info_for(""))


def test_waits_for_another_download(
    server: Server,
    cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = cache / "models"
    folder.mkdir(parents=True)
    lock = folder / "test.onnx.lock"
    lock.touch()

    def other_process_finishes() -> None:
        time.sleep(0.3)
        (folder / "test.onnx").write_bytes(PAYLOAD)
        lock.unlink()

    real_sleep = time.sleep

    def short_sleep(seconds: float) -> None:
        real_sleep(min(seconds, 0.05))

    monkeypatch.setattr(time, "sleep", short_sleep)
    worker = threading.Thread(target=other_process_finishes)
    worker.start()
    assert _download.download_model(info_for(server.url)).read_bytes() == PAYLOAD
    worker.join()
    assert server.hits == 0  # the other process's file was used
    err = capsys.readouterr().err
    assert "another process is downloading nano; waiting for it" in err
    assert "nano was downloaded by another process" in err


def test_takes_over_an_abandoned_lock(
    server: Server, cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = cache / "models"
    folder.mkdir(parents=True)
    lock = folder / "test.onnx.lock"
    lock.touch()
    old = time.time() - 2 * _download.STALE
    os.utime(lock, (old, old))
    assert _download.download_model(info_for(server.url)).read_bytes() == PAYLOAD
    assert "abandoned" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("win32", {"LOCALAPPDATA": "C:/Users/x/AppData/Local"}, "bugcrop/Cache"),
        ("darwin", {}, "Library/Caches/bugcrop"),
        ("linux", {"XDG_CACHE_HOME": "/xdg"}, "/xdg/bugcrop"),
        ("linux", {}, ".cache/bugcrop"),
    ],
)
def test_cache_folder_per_system(
    platform: str, env: dict[str, str], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("BUGCROP_CACHE_DIR", "LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "platform", platform)
    assert _cache.cache_dir().as_posix().endswith(expected)


def test_cache_folder_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUGCROP_CACHE_DIR", "~/models")
    assert _cache.cache_dir().name == "models"
    assert "~" not in str(_cache.cache_dir())


def test_certificate_errors_explain_the_macos_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    error = urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer"))
    assert _download.retry_after(error, 0) is None  # retrying cannot fix certificates
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "Install Certificates.command" in _download.explain(error, "https://x", "")
    assert "timed out" in _download.explain(TimeoutError("timed out"), "https://x", "")


def test_gives_up_waiting_for_a_live_lock(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = cache / "models"
    folder.mkdir(parents=True)
    (folder / "test.onnx.lock").touch()
    monkeypatch.setattr(_download, "WAIT", 0.0)
    with pytest.raises(ModelDownloadError, match="timed out waiting"):
        _download.download_model(info_for("http://127.0.0.1:9/model.onnx"))


def test_windows_lock_still_being_deleted_is_retried(
    server: Server, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open
    refusals = [PermissionError(13, "Permission denied")] * 3

    def deleting(path: str, flags: int, mode: int = 0o777) -> int:
        if str(path).endswith(".lock") and refusals:
            raise refusals.pop()
        return real_open(path, flags, mode)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "open", deleting)
    assert _download.download_model(info_for(server.url)).read_bytes() == PAYLOAD
    assert refusals == []


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_a_lock_that_cannot_be_created_says_why(
    platform: str, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(path: str, flags: int, mode: int = 0o777) -> int:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "open", refused)
    monkeypatch.setattr(_download, "BUSY", 0.0)
    with pytest.raises(ModelDownloadError, match="cache folder is writable"):
        _download.download_model(info_for("http://127.0.0.1:9/model.onnx"))
