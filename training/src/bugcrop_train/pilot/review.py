"""Review the teacher's labels on the reference images, in the browser.

A local server (standard library only, so it runs the same on Windows, macOS and Linux)
shows one image at a time with the teacher's masks. The reviewer clicks masks that are
wrong and accepts the image, or excludes the image when organisms are missing or masks
are unusable. Decisions are saved to ``review.json`` after every image, so a session can
stop at any time and resume later.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from PIL import Image

from bugcrop_train.pilot.collect import Record, read_records
from bugcrop_train.pilot.render import overlay
from bugcrop_train.pilot.teacher import read_labels

if TYPE_CHECKING:
    from bugcrop_train.pilot.instances import Instance


class Session:
    def __init__(self, root: Path) -> None:
        self.root = root
        labels = read_labels(root / "labels" / "teacher.jsonl")
        self.records: list[Record] = [
            r for r in read_records(root) if r.split == "reference" and r.id in labels
        ]
        self.labels: dict[str, list[Instance]] = labels
        self.by_id = {r.id: r for r in self.records}
        self.path = root / "review.json"
        self.decisions: dict[str, Any] = (
            json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        )
        self.lock = threading.Lock()

    def items(self) -> list[dict[str, Any]]:
        return [
            {
                "id": r.id,
                "scenario": r.scenario,
                "instances": len(self.labels[r.id]),
                "decision": self.decisions.get(r.id),
                "credit": r.credit,
                "license": r.license,
            }
            for r in self.records
        ]

    def image(self, image_id: str, dimmed: set[int]) -> bytes:
        record = self.by_id[image_id]
        with Image.open(self.root / record.file) as source:
            picture = overlay(source.convert("RGB"), self.labels[image_id], dimmed=dimmed)
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()

    def hit(self, image_id: str, x: int, y: int) -> int | None:
        """Index of the smallest instance covering pixel ``(x, y)``."""
        best: tuple[int, int] | None = None
        for index, o in enumerate(self.labels[image_id]):
            x0, y0, x1, y1 = o.box
            if x0 <= x < x1 and y0 <= y < y1 and o.mask[y - y0, x - x0]:
                area = o.area
                if best is None or area < best[1]:
                    best = (index, area)
        return None if best is None else best[0]

    def decide(self, image_id: str, decision: dict[str, Any]) -> None:
        with self.lock:
            self.decisions[image_id] = {
                "status": "exclude" if decision.get("status") == "exclude" else "ok",
                "wrong": sorted({int(i) for i in decision.get("wrong", [])}),
            }
            # Write to a temporary file first so a crash never leaves a truncated file.
            fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.decisions, handle, indent=1)
            Path(tmp).replace(self.path)


def _handler(session: Session) -> type[BaseHTTPRequestHandler]:
    page = resources.files("bugcrop_train.pilot").joinpath("review.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, body: bytes, kind: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any) -> None:
            self._send(json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = parse_qs(url.query)
            parts = url.path.strip("/").split("/")
            try:
                if url.path == "/":
                    self._send(page, "text/html; charset=utf-8")
                elif url.path == "/api/items":
                    self._json(session.items())
                elif parts[:2] == ["api", "image"] and len(parts) == 3:
                    dimmed = {int(i) for i in query.get("wrong", [""])[0].split(",") if i}
                    self._send(session.image(parts[2], dimmed), "image/jpeg")
                elif parts[:2] == ["api", "hit"] and len(parts) == 3:
                    x, y = int(query["x"][0]), int(query["y"][0])
                    self._json({"index": session.hit(parts[2], x, y)})
                else:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError, IndexError) as error:
                self._send(str(error).encode(), "text/plain", HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            parts = urlparse(self.path).path.strip("/").split("/")
            if parts[:2] != ["api", "review"] or len(parts) != 3 or parts[2] not in session.by_id:
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            session.decide(parts[2], json.loads(self.rfile.read(length) or b"{}"))
            self._json({"saved": True})

    return Handler


def serve(root: Path, port: int = 8765, open_browser: bool = True) -> None:
    session = Session(root)
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(session))
    url = f"http://127.0.0.1:{server.server_port}/"
    done = sum(1 for r in session.records if r.id in session.decisions)
    print(f"Reviewing {len(session.records)} images ({done} already done) at {url}", flush=True)
    print("Press Ctrl+C to stop; progress is saved after every image.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
