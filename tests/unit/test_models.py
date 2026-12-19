from __future__ import annotations

import hashlib
import http.server
import logging
import os
import random
import ssl
import sys
import threading
import time
import urllib.error
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from bugcrop import ModelDownloadError
from bugcrop._models import _cache, _download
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
    monkeypatch.delenv("BUGCROP_OFFLINE", raising=False)

    def no_jitter(low: float, high: float) -> float:
        return 0.0

    monkeypatch.setattr(random, "uniform", no_jitter)  # no waits
    return tmp_path / "cache"


def info_for(url: str, payload: bytes = PAYLOAD) -> ModelInfo:
    return replace(
        model_info(),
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
    with pytest.raises(KeyError, match="unknown model"):
        model_info("huge")


def test_downloads_once_and_reuses_the_cache(server: Server, cache: Path) -> None:
    path = _download.ensure_model(info_for(server.url))
    assert path == cache / "models" / "test.onnx"
    assert path.read_bytes() == PAYLOAD
    assert not list(path.parent.glob("*.part"))
    assert not list(path.parent.glob("*.lock"))
    _download.ensure_model(info_for(server.url))
    assert server.hits == 1


def test_retries_server_errors(server: Server, cache: Path) -> None:
    server.statuses = [503, 500]
    assert _download.ensure_model(info_for(server.url)).read_bytes() == PAYLOAD
    assert server.hits == 3


def test_does_not_retry_a_missing_file(server: Server, cache: Path) -> None:
    server.statuses = [404]
    with pytest.raises(ModelDownloadError, match=r"404.*save it as"):
        _download.ensure_model(info_for(server.url))
    assert server.hits == 1


def test_rejects_a_corrupted_download(server: Server, cache: Path) -> None:
    with pytest.raises(ModelDownloadError, match="corrupted"):
        _download.ensure_model(info_for(server.url, payload=b"something else"))
    assert not list((cache / "models").iterdir())


def test_offline_needs_the_model_in_cache(
    server: Server, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUGCROP_OFFLINE", "1")
    with pytest.raises(ModelDownloadError, match="BUGCROP_OFFLINE"):
        _download.ensure_model(info_for(server.url))
    assert server.hits == 0
    target = cache / "models" / "test.onnx"
    target.parent.mkdir(parents=True)
    target.write_bytes(PAYLOAD)
    assert _download.ensure_model(info_for(server.url)) == target


def test_unpublished_model_says_so(cache: Path) -> None:
    with pytest.raises(ModelDownloadError, match="no download address"):
        _download.ensure_model(info_for(""))


def test_waits_for_another_download(
    server: Server, cache: Path, monkeypatch: pytest.MonkeyPatch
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
    assert _download.ensure_model(info_for(server.url)).read_bytes() == PAYLOAD
    worker.join()
    assert server.hits == 0  # the other process's file was used


def test_takes_over_an_abandoned_lock(
    server: Server, cache: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = cache / "models"
    folder.mkdir(parents=True)
    lock = folder / "test.onnx.lock"
    lock.touch()
    old = time.time() - 2 * _download.STALE
    os.utime(lock, (old, old))
    with caplog.at_level(logging.WARNING, logger="bugcrop"):
        assert _download.ensure_model(info_for(server.url)).read_bytes() == PAYLOAD
    assert "abandoned" in caplog.text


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


def test_cache_folder_override_and_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUGCROP_CACHE_DIR", "~/models")
    assert _cache.cache_dir().name == "models"
    assert "~" not in str(_cache.cache_dir())
    monkeypatch.setenv("BUGCROP_OFFLINE", "yes")
    assert _cache.offline()
    monkeypatch.setenv("BUGCROP_OFFLINE", "0")
    assert not _cache.offline()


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
        _download.ensure_model(info_for("http://127.0.0.1:9/model.onnx"))
