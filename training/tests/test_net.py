from __future__ import annotations

import io
import urllib.error
from email.message import Message

import pytest

from _helpers import make_zip
from bugcrop_train import net


class Server:
    """Serves byte ranges of ``data`` in place of HTTP, counting the requests."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.requests = 0

    def __call__(self, url: str, headers: dict[str, str], limit: int) -> bytes:
        self.requests += 1
        start, _, end = headers["Range"].removeprefix("bytes=").partition("-")
        return self.data[int(start) : int(end) + 1][:limit]


class Sized:
    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, _url: str) -> int:
        return self.size


def _empty(_url: str, _headers: dict[str, str], _limit: int) -> bytes:
    return b""


def _no_sleep(_seconds: float) -> None:
    return None


def test_remote_file_reads_and_seeks(monkeypatch: pytest.MonkeyPatch) -> None:
    data = bytes(range(256)) * 50
    monkeypatch.setattr(net, "_open", Server(data))
    remote = net.RemoteFile("https://example.org/x", size=len(data))
    assert remote.seekable()
    assert remote.read(10) == data[:10]
    remote.seek(-5, 2)
    assert remote.tell() == len(data) - 5
    assert remote.read() == data[-5:]
    assert remote.read(3) == b""
    remote.seek(100)
    remote.seek(20, 1)
    assert remote.read(4) == data[120:124]


def test_small_reads_share_one_request(monkeypatch: pytest.MonkeyPatch) -> None:
    data = bytes(3 * 2**20)
    server = Server(data)
    monkeypatch.setattr(net, "_open", server)
    remote = net.RemoteFile("https://example.org/x", size=len(data))
    for _ in range(50):
        remote.read(4096)
    assert server.requests == 1
    remote.seek(2 * 2**20)
    remote.read(10)
    remote.seek(100)
    remote.read(10)  # still cached
    assert server.requests == 2


def test_remote_zip_extracts_one_member(monkeypatch: pytest.MonkeyPatch) -> None:
    archive = make_zip({"a.txt": "alpha", "b/c.txt": "gamma"})
    monkeypatch.setattr(net, "_open", Server(archive))
    monkeypatch.setattr(net, "content_length", Sized(len(archive)))
    with net.remote_zip("https://example.org/a.zip") as zf:
        assert zf.read("b/c.txt") == b"gamma"


def test_short_answers_are_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    data = bytes(range(256)) * 4
    server = Server(data)

    def stingy(url: str, headers: dict[str, str], limit: int) -> bytes:
        return server(url, headers, limit)[:300]

    monkeypatch.setattr(net, "_open", stingy)
    monkeypatch.setattr("time.sleep", _no_sleep)
    assert net.RemoteFile("https://example.org/x", size=len(data)).read() == data
    assert server.requests == 4


def test_empty_range_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(net, "_open", _empty)
    monkeypatch.setattr("time.sleep", _no_sleep)
    with pytest.raises(OSError, match="got 0 bytes"):
        net.RemoteFile("https://example.org/x", size=10).read(5)


def _http_error(code: int, retry_after: str = "") -> urllib.error.HTTPError:
    headers = Message()
    if retry_after:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://example.org", code, "x", headers, io.BytesIO())


@pytest.mark.parametrize(
    ("code", "retry_after", "low", "high"),
    [(404, "", None, None), (429, "7", 7.0, 7.0), (503, "", 1.0, 6.0)],
)
def test_retry_rules(code: int, retry_after: str, low: float | None, high: float | None) -> None:
    with _http_error(code, retry_after) as error:
        wait = net.retry_after(error, 1)
    if low is None or high is None:
        assert wait is None
    else:
        assert wait is not None
        assert low <= wait <= high


def test_timeouts_are_retried() -> None:
    assert net.retry_after(TimeoutError(), 0) is not None


def test_fetch_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list[Exception | bytes] = [_http_error(503), b'{"ok": true}']

    class Response(io.BytesIO):
        status = 200

    def urlopen(_request: object, timeout: float) -> Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Response(answer)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr("time.sleep", _no_sleep)
    assert net.get_json("https://example.org/a", {"q": "b c"}) == {"ok": True}


def test_fetch_gives_up_on_missing_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(_request: object, timeout: float) -> object:
        raise _http_error(404)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(urllib.error.HTTPError) as caught:
        net.fetch("https://example.org/missing")
    caught.value.close()


def test_fetch_refuses_oversized_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(_request: object, timeout: float) -> io.BytesIO:
        return io.BytesIO(b"x" * 11)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(ValueError, match="larger than 10 bytes"):
        net.fetch("https://example.org/big", limit=10)


def test_rejects_other_schemes() -> None:
    with pytest.raises(ValueError, match="http"):
        net.fetch("file:///etc/passwd")
