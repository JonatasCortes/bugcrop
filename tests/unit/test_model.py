"""``bugcrop.download`` and ``bugcrop.load``: arguments, errors and what they open."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import bugcrop
from bugcrop import Device, ModelNotFoundError
from bugcrop._enums import parse_device

if TYPE_CHECKING:
    from bugcrop._models._registry import ModelInfo


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """Record the downloads asked for, without downloading anything."""
    calls: list[tuple[str, bool]] = []

    def download_model(info: ModelInfo, *, force: bool = False) -> Path:
        calls.append((info.name, force))
        return Path(info.file)

    monkeypatch.setattr("bugcrop._model.download_model", download_model)
    return calls


def test_download_takes_one_name_or_several(downloads: list[tuple[str, bool]]) -> None:
    bugcrop.download("nano")
    bugcrop.download(["nano"], force=True)
    bugcrop.download(("nano", "nano"))
    assert downloads == [("nano", False), ("nano", True), ("nano", False), ("nano", False)]


@pytest.mark.parametrize(
    ("models", "options", "error", "match"),
    [
        ("huge", {}, ValueError, r"unknown model 'huge'; available: nano"),
        (["nano", "huge"], {}, ValueError, "unknown model 'huge'"),
        ([], {}, ValueError, "name at least one model; available: nano"),
        ([3], {}, TypeError, "string"),
        ("nano", {"force": "yes"}, TypeError, "force must be True or False"),
    ],
)
def test_download_checks_every_argument_first(
    downloads: list[tuple[str, bool]],
    models: object,
    options: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        bugcrop.download(models, **options)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert downloads == []  # nothing is downloaded when any name is wrong


@pytest.mark.usefixtures("fake_model")
def test_load_opens_a_downloaded_model() -> None:
    model = bugcrop.load("nano")
    assert model.name == "nano"
    assert model.device is Device.AUTO
    assert repr(model) == "Model(name='nano', device='auto')"
    assert bugcrop.load("nano", device=" CPU ").device is Device.CPU
    assert bugcrop.load("nano", device=Device.CPU).device is Device.CPU


def test_load_never_downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BUGCROP_CACHE_DIR", str(tmp_path))
    with pytest.raises(ModelNotFoundError) as error:
        bugcrop.load("nano")
    assert 'bugcrop.download("nano")' in str(error.value)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("name", "device", "error", "match"),
    [
        ("huge", "auto", ValueError, "unknown model"),
        (None, "auto", TypeError, "string"),
        ("nano", "tpu", ValueError, r"unknown device 'tpu'; use one of 'auto', 'cpu', 'gpu'"),
        ("nano", 1, TypeError, "device must be a Device or a string"),
    ],
)
def test_load_rejects_wrong_arguments(
    name: object, device: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        bugcrop.load(name, device=device)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_parse_device() -> None:
    assert parse_device("gpu") is Device.GPU
    assert parse_device(Device.AUTO) is Device.AUTO
