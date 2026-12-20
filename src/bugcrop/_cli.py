"""The ``bugcrop`` command: ``bugcrop download MODEL`` and ``bugcrop crop INPUT... -o OUTPUT``.

``crop`` drives `Cropper` and saves what it finds, using only the standard library:
``argparse`` for the arguments, a one-line progress display on standard error and
``csv`` for the manifest.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from bugcrop._background import Background, parse_background
from bugcrop._enums import Device
from bugcrop._errors import BugcropError
from bugcrop._geometry import union
from bugcrop._models._registry import model_names
from bugcrop._version import __version__

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bugcrop._results import Result

__all__ = ["main"]

MANIFEST = "manifest.csv"
COLUMNS = ["source", "output", "kind", "index", "score", "x0", "y0", "x1", "y1", "status", "error"]
FORMATS = ["png", "jpeg", "webp", "tiff"]

log = logging.getLogger("bugcrop")


def _background(text: str) -> Background:
    try:
        return parse_background(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _padding(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not value >= 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {text}")
    return value


def _threshold(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1 (exclusive), got {text}")
    return value


def parser() -> argparse.ArgumentParser:
    """Return the command's argument parser."""
    root = argparse.ArgumentParser(
        prog="bugcrop",
        description="Detect insects and other small invertebrates in images and crop each one.",
    )
    root.add_argument("--version", action="version", version=f"bugcrop {__version__}")
    commands = root.add_subparsers(dest="command", required=True, metavar="COMMAND")
    download = commands.add_parser(
        "download",
        help="download a model, once, before using it",
        description=(
            "Download models into the cache. A model already there is not downloaded again."
        ),
        epilog="Environment: BUGCROP_CACHE_DIR (where models are kept).",
    )
    download.add_argument(
        "models",
        nargs="+",
        metavar="MODEL",
        choices=model_names(),
        help=f"one of: {', '.join(model_names())}",
    )
    download.add_argument(
        "--force", action="store_true", help="download again even if the model is in the cache"
    )
    crop = commands.add_parser(
        "crop",
        help="crop every organism in images or folders",
        description=(
            "Crop every organism found in the inputs and write a manifest.csv describing "
            "every file written, image without organisms and image that failed."
        ),
        epilog=(
            "The model must be downloaded first, with 'bugcrop download nano'. "
            "Folders are walked recursively and their subfolders mirrored in OUTPUT. "
            "Existing files are overwritten. Environment: BUGCROP_CACHE_DIR (model cache)."
        ),
    )
    crop.add_argument("inputs", nargs="+", metavar="INPUT", help="image files or folders")
    crop.add_argument("-o", "--output", required=True, type=Path, help="output folder")
    crop.add_argument(
        "--device",
        choices=[d.value for d in Device],
        default=Device.AUTO.value,
        help="where the model runs (default: auto, which is the CPU)",
    )
    crop.add_argument(
        "--padding",
        type=_padding,
        default=0.1,
        help="margin around each organism, as a fraction of its longer side (default: 0.1)",
    )
    crop.add_argument(
        "--background",
        type=_background,
        default=Background.KEEP,
        metavar="BACKGROUND",
        help="keep, transparent, black, white, R,G,B or #RRGGBB (default: keep)",
    )
    crop.add_argument(
        "--threshold",
        type=_threshold,
        default=0.5,
        help="lowest confidence of an organism to crop, between 0 and 1 (default: 0.5)",
    )
    crop.add_argument(
        "--no-square", dest="square", action="store_false", help="crop rectangles, not squares"
    )
    crop.add_argument(
        "--save",
        choices=["organisms", "images", "both"],
        default="organisms",
        help=(
            "organisms: one file per organism; images: one file per image, the smallest "
            "crop holding all of them; both: each in its own subfolder (default: organisms)"
        ),
    )
    crop.add_argument("--format", choices=FORMATS, help="output format (default: the input's own)")
    crop.add_argument(
        "--skip-errors",
        action="store_true",
        help="record unreadable images in the manifest and go on, instead of stopping",
    )
    crop.add_argument("-q", "--quiet", action="store_true", help="print nothing but errors")
    return root


class Progress:
    """One line on a terminal, rewritten in place; silent when not a terminal."""

    def __init__(self, stream: TextIO, *, enabled: bool) -> None:
        self.stream = stream
        self.enabled = enabled and stream.isatty()
        self.width = 0

    def show(self, text: str) -> None:
        if self.enabled:
            self.stream.write("\r" + text.ljust(self.width))
            self.stream.flush()
            self.width = len(text)

    def clear(self) -> None:
        if self.enabled and self.width:
            self.stream.write("\r" + " " * self.width + "\r")
            self.stream.flush()
            self.width = 0


class _Handler(logging.StreamHandler[TextIO]):
    """Log messages on their own line, clearing the progress line first."""

    def __init__(self, stream: TextIO, progress: Progress) -> None:
        super().__init__(stream)
        self.progress = progress
        self.setFormatter(logging.Formatter("bugcrop: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.progress.clear()
        super().emit(record)


class Manifest:
    """``manifest.csv``: one row per file written, image without organisms or failure."""

    def __init__(self, path: Path, output: Path) -> None:
        self.output = output
        self.file = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(COLUMNS)

    def row(
        self, source: str, written: Path | None, kind: str, status: str, **values: object
    ) -> None:
        """Write one row; ``values`` fills the other columns."""
        output = written.relative_to(self.output).as_posix() if written is not None else ""
        cells = {"source": source, "output": output, "kind": kind, "status": status, **values}
        self.writer.writerow(["" if cells.get(c) is None else cells[c] for c in COLUMNS])
        self.file.flush()  # an interrupted run still describes what it wrote

    def close(self) -> None:
        self.file.close()


def _record(result: Result, manifest: Manifest, save: str, output: Path, fmt: str | None) -> int:
    """Save ``result`` as ``save`` asks, record it, and return its number of organisms."""
    source = result.source or f"<image {result.index}>"
    organisms = output / "organisms" if save == "both" else output
    images = output / "images" if save == "both" else output
    if save in {"images", "both"}:
        written = result.save(images, format=fmt)
        if result.crops:
            x0, y0, x1, y1 = union([c.bbox for c in result.crops])
            manifest.row(source, written, "image", "cropped", x0=x0, y0=y0, x1=x1, y1=y1)
        else:
            manifest.row(source, written, "image", "empty")
    elif not result.crops:
        manifest.row(source, None, "image", "empty")
    if save in {"organisms", "both"}:
        for crop in result.crops:
            written = crop.save(organisms, format=fmt)
            x0, y0, x1, y1 = crop.bbox
            manifest.row(
                source,
                written,
                "organism",
                "cropped",
                index=crop.index,
                score=f"{crop.score:.4f}",
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
            )
    return len(result.crops)


def download(args: argparse.Namespace, err: TextIO) -> int:
    """Run ``bugcrop download``; return the exit status."""
    from bugcrop._model import download as fetch

    try:
        fetch(args.models, force=args.force)
    except BugcropError as error:
        print(f"bugcrop: error: {error}", file=err)
        return 1
    except KeyboardInterrupt:
        print("\nbugcrop: interrupted", file=err)
        return 130
    return 0


def crop(args: argparse.Namespace, err: TextIO, progress: Progress) -> int:
    """Run ``bugcrop crop``; return the exit status."""
    from bugcrop._cropper import Cropper  # loads numpy and Pillow only when needed

    if args.format == "jpeg" and args.background.transparent:
        print("bugcrop: error: JPEG has no alpha channel for --background transparent", file=err)
        return 2
    started = time.monotonic()
    try:
        cropper = Cropper(
            device=Device(args.device),
            padding=args.padding,
            background=args.background,
            threshold=args.threshold,
            square=args.square,
        )
    except BugcropError as error:
        print(f"bugcrop: error: {error}", file=err)
        return 1

    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(output / MANIFEST, output)
    done = found = failed = 0
    stream = cropper.process(args.inputs, skip_errors=args.skip_errors)
    status = 0

    def record_failures() -> int:
        for key, problem in stream.failures[failed:]:
            manifest.row(str(key), None, "image", "error", error=str(problem))
        return len(stream.failures)

    try:
        for result in stream:
            failed = record_failures()
            found += _record(result, manifest, args.save, output, args.format)
            done += 1
            rate = done / max(time.monotonic() - started, 1e-9)
            progress.show(
                f"{done} images, {found} organisms, {failed} failed ({rate:.1f} images/s)"
            )
        failed = record_failures()
    except BugcropError as error:  # an unreadable image without --skip-errors
        progress.clear()
        source = str(getattr(error, "filename", None) or "")
        manifest.row(source, None, "image", "error", error=str(error))
        print(f"bugcrop: error: {error} (use --skip-errors to go on)", file=err)
        failed += 1
        status = 1
    except KeyboardInterrupt:
        progress.clear()
        print("bugcrop: interrupted", file=err)
        status = 130
    finally:
        stream.close()
        manifest.close()
    progress.clear()
    if not args.quiet:
        elapsed = time.monotonic() - started
        print(
            f"bugcrop: {done} images, {found} organisms, {failed} failed in {elapsed:.1f} s; "
            f"manifest: {output / MANIFEST}",
            file=err,
        )
    return status


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit status."""
    args = parser().parse_args(argv)
    err = sys.stderr
    if args.command == "download":
        return download(args, err)
    progress = Progress(err, enabled=not args.quiet)
    handler = _Handler(err, progress)
    logger = logging.getLogger("bugcrop")
    logger.addHandler(handler)
    previous = logger.level
    logger.setLevel(logging.WARNING if args.quiet else logging.INFO)
    try:
        return crop(args, err, progress)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)
