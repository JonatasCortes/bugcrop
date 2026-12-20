"""``bugcrop crop`` and ``bugcrop download`` end to end, with the constant model of conftest.py."""

from __future__ import annotations

import csv
import io
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from bugcrop import ModelDownloadError, _cli

if TYPE_CHECKING:
    from collections.abc import Callable

    from bugcrop._models._registry import ModelInfo

pytestmark = pytest.mark.usefixtures("fake_model")


def manifest(output: Path) -> list[dict[str, str]]:
    with (output / "manifest.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def photos(tmp_path: Path, photo: Callable[..., Path]) -> Path:
    folder = tmp_path / "photos"
    photo(folder / "b.jpg")
    photo(folder / "sub" / "a.png")
    return folder


def test_crops_organisms_and_writes_a_manifest(
    photos: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert _cli.main(["crop", str(photos), "-o", str(out), "--background", "white"]) == 0
    assert (out / "b_01.jpg").is_file()
    assert (out / "sub" / "a_01.png").is_file()
    rows = manifest(out)
    assert [r["output"] for r in rows] == ["b_01.jpg", "sub/a_01.png"]
    assert {r["status"] for r in rows} == {"cropped"}
    assert rows[0]["index"] == "1"
    assert float(rows[0]["score"]) == pytest.approx(0.9526, abs=1e-3)
    assert int(rows[0]["x0"]) < int(rows[0]["x1"])
    assert "2 images, 2 organisms, 0 failed" in capsys.readouterr().err


def test_format_and_shape(photos: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    args = ["crop", str(photos), "-o", str(out), "--format", "webp", "--model", "nano"]
    assert _cli.main([*args, "--no-square", "--padding", "0", "-q"]) == 0
    assert sorted(r["output"] for r in manifest(out)) == ["b_01.webp", "sub/a_01.webp"]
    with Image.open(out / "b_01.webp") as written:
        assert written.size[0] != written.size[1]


def test_transparent_crops_of_a_jpeg_become_png(photos: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _cli.main(["crop", str(photos), "-o", str(out), "--background", "transparent"]) == 0
    with Image.open(out / "b_01.png") as written:
        assert written.mode == "RGBA"


def test_images_without_organisms(
    tmp_path: Path, photo: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    source = photo(tmp_path / "empty.jpg")
    out = tmp_path / "out"
    assert _cli.main(["crop", str(source), "-o", str(out), "--threshold", "0.99", "-q"]) == 0
    rows = manifest(out)
    assert [(r["status"], r["output"], r["index"]) for r in rows] == [("empty", "", "")]
    assert float(rows[0]["score"]) == pytest.approx(0.9526, abs=1e-3)  # how close it came
    assert capsys.readouterr().err == ""
    args = ["crop", str(source), "-o", str(out), "--threshold", "0.99", "--keep-best", "-q"]
    assert _cli.main(args) == 0
    assert [(r["status"], r["output"]) for r in manifest(out)] == [("cropped", "empty_01.jpg")]


def test_unreadable_images(
    tmp_path: Path, photo: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "in"
    (folder / "a.png").parent.mkdir(parents=True)
    (folder / "a.png").write_bytes(b"broken")
    photo(folder / "b.png")
    out = tmp_path / "out"

    assert _cli.main(["crop", str(folder), "-o", str(out)]) == 1
    rows = manifest(out)
    assert [(r["source"], r["status"]) for r in rows] == [(str(folder / "a.png"), "error")]
    assert "use --skip-errors" in capsys.readouterr().err

    assert _cli.main(["crop", str(folder), "-o", str(out), "--skip-errors"]) == 0
    rows = manifest(out)
    assert [r["status"] for r in rows] == ["error", "cropped"]
    assert "cannot read" in rows[0]["error"]
    err = capsys.readouterr().err
    assert "1 images, 1 organisms, 1 failed" in err
    assert "skipped" in err  # the library's warning reaches the terminal


def test_a_failure_after_the_last_image_is_recorded(
    tmp_path: Path, photo: Callable[..., Path]
) -> None:
    good = photo(tmp_path / "a.png")
    out = tmp_path / "out"
    missing = tmp_path / "z.png"
    assert _cli.main(["crop", str(good), str(missing), "-o", str(out), "--skip-errors", "-q"]) == 0
    assert [r["status"] for r in manifest(out)] == ["cropped", "error"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--padding", "-1"], "padding"),
        (["--padding", "x"], "not a number"),
        (["--threshold", "1.5"], "threshold"),
        (["--threshold", "y"], "not a number"),
        (["--background", "pink"], "invalid background"),
        (["--device", "tpu"], "device"),
    ],
)
def test_invalid_options(
    args: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        _cli.main(["crop", "x.jpg", "-o", str(tmp_path), *args])
    assert caught.value.code == 2
    assert message in capsys.readouterr().err


def test_jpeg_cannot_be_transparent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["crop", "x.jpg", "-o", str(tmp_path), "--background", "transparent"]
    assert _cli.main([*args, "--format", "jpeg"]) == 2
    assert "alpha" in capsys.readouterr().err


def test_model_errors_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def not_downloaded(_info: object) -> None:
        return None

    monkeypatch.setattr("bugcrop._model.cached_model", not_downloaded)
    assert _cli.main(["crop", "x.jpg", "-o", str(tmp_path)]) == 1
    assert 'run "bugcrop download nano"' in capsys.readouterr().err


def test_download(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[tuple[str, bool]] = []

    def download_model(info: ModelInfo, *, force: bool = False) -> Path:
        calls.append((info.name, force))
        return Path(info.file)

    monkeypatch.setattr("bugcrop._model.download_model", download_model)
    assert _cli.main(["download", "nano"]) == 0
    assert _cli.main(["download", "nano", "--force"]) == 0
    assert calls == [("nano", False), ("nano", True)]

    def fails(info: ModelInfo, *, force: bool = False) -> Path:
        raise ModelDownloadError("no network")

    monkeypatch.setattr("bugcrop._model.download_model", fails)
    assert _cli.main(["download", "nano"]) == 1
    assert "bugcrop: error: no network" in capsys.readouterr().err

    def interrupted(info: ModelInfo, *, force: bool = False) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr("bugcrop._model.download_model", interrupted)
    assert _cli.main(["download", "nano"]) == 130
    with pytest.raises(SystemExit) as exit_info:
        _cli.main(["download", "huge"])
    assert exit_info.value.code == 2


def test_interrupting_stops_cleanly(
    photos: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def interrupt(*_args: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(_cli, "_record", interrupt)
    assert _cli.main(["crop", str(photos), "-o", str(tmp_path / "out")]) == 130
    assert "interrupted" in capsys.readouterr().err


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_progress_is_drawn_only_on_a_terminal() -> None:
    terminal = Terminal()
    progress = _cli.Progress(terminal, enabled=True)
    progress.show("1 images")
    progress.show("10 images")
    progress.clear()
    progress.clear()
    assert terminal.getvalue() == "\r1 images\r10 images\r         \r"
    pipe = io.StringIO()
    silent = _cli.Progress(pipe, enabled=True)
    silent.show("1 images")
    assert pipe.getvalue() == ""


def test_the_command_and_module_run() -> None:
    # Python 3.14's argparse colors its help when FORCE_COLOR is set, as it is in CI.
    env = {k: v for k, v in os.environ.items() if k != "FORCE_COLOR"} | {"NO_COLOR": "1"}
    for command in (["-m", "bugcrop", "--version"], ["-m", "bugcrop", "crop", "--help"]):
        done = subprocess.run(
            [sys.executable, *command], capture_output=True, text=True, check=True, env=env
        )
        assert done.stdout.startswith(("bugcrop ", "usage: bugcrop crop"))


def test_paths_with_spaces_and_accents(tmp_path: Path, photo: Callable[..., Path]) -> None:
    source = photo(tmp_path / "coleção nova" / "besouro ação.jpg")
    out = tmp_path / "saída"
    assert _cli.main(["crop", str(source.parent), "-o", str(out), "-q"]) == 0
    assert (out / "besouro ação_01.jpg").is_file()
    with Image.open(out / "besouro ação_01.jpg") as written:
        assert written.size[0] > 0
