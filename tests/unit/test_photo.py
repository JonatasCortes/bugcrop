"""`Photo`, `Candidates` and `Organism`, and `Model.detect` / `Model.detect_many`."""

from __future__ import annotations

import logging
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from PIL import Image

import bugcrop
from bugcrop import Candidates, ImageReadError, Organism, Photo, PhotoStream
from bugcrop._detector import Detection
from bugcrop._geometry import BBox
from bugcrop._imageio import Loaded, Meta
from bugcrop._photo import make_photo
from bugcrop._sources import Item

if TYPE_CHECKING:
    from collections.abc import Callable

    from bugcrop._detector import Detector


def square(x: int, y: int, side: int, score: float) -> Detection:
    return Detection(BBox(x, y, x + side, y + side), score, np.ones((side, side), np.float32))


class Stub:
    """A detector that finds what it is told and records what it refines."""

    def __init__(self, *found: Detection, grow: int = 0) -> None:
        self.found = list(found)
        self.refined: list[float] = []
        self.grow = grow  # refinement makes every organism this much larger

    def candidates(self, image: Image.Image) -> list[Detection]:
        return sorted(self.found, key=lambda d: d.score, reverse=True)

    def refine(self, image: Image.Image, d: Detection) -> Detection:
        self.refined.append(d.score)
        return square(d.box.x0, d.box.y0, d.box.width + self.grow, d.score)


def photo_of(stub: Stub, path: Path | None = None) -> Photo:
    item = Item(3, path if path is not None else Image.new("RGB", (8, 8)), PurePath("sub"))
    loaded = Loaded(Image.new("RGB", (200, 100)), Meta(), path)
    return make_photo(item, loaded, cast("Detector", stub))


def test_candidates_work_like_a_tuple() -> None:
    photo = photo_of(Stub(square(0, 0, 10, 0.3), square(50, 0, 10, 0.9), square(80, 0, 10, 0.6)))
    candidates = photo.candidates
    assert len(candidates) == 3
    assert [o.score for o in candidates] == [0.9, 0.6, 0.3]
    assert [o.index for o in candidates] == [1, 2, 3]
    assert candidates[0].bbox == BBox(50, 0, 60, 10)
    assert candidates[-1].score == 0.3
    top = candidates[:2]
    assert isinstance(top, Candidates)
    assert [o.index for o in top] == [1, 2]
    assert repr(candidates) == "Candidates(3 with scores [0.90, 0.60, 0.30])"
    organism = candidates[0]
    assert isinstance(organism, Organism)
    assert repr(organism) == "Organism(index=1, score=0.900, bbox=BBox(x0=50, y0=0, x1=60, y1=10))"
    assert organism.mask.shape == (10, 10)
    assert organism.mask.dtype == np.bool_


def test_filter_refines_only_what_it_keeps_and_only_once() -> None:
    stub = Stub(square(0, 0, 10, 0.3), square(50, 0, 10, 0.9), square(80, 0, 10, 0.6), grow=2)
    candidates = photo_of(stub).candidates
    kept = candidates.filter(0.5)
    assert [(o.index, o.score) for o in kept] == [(1, 0.9), (2, 0.6)]
    assert kept[0].bbox == BBox(50, 0, 62, 12)  # refined
    assert candidates[0].bbox == BBox(50, 0, 60, 10)  # the candidates themselves do not change
    assert stub.refined == [0.9, 0.6]
    assert len(candidates.filter(0.5)) == 2
    assert len(kept.filter(0.8)) == 1
    assert stub.refined == [0.9, 0.6]  # remembered
    assert len(candidates.filter(0.0)) == 3
    assert stub.refined == [0.9, 0.6, 0.3]


def test_filter_keeps_the_best_when_asked() -> None:
    candidates = photo_of(Stub(square(0, 0, 10, 0.2), square(50, 0, 10, 0.4))).candidates
    assert len(candidates.filter(0.5)) == 0
    best = candidates.filter(0.5, keep_best=True)
    assert [(o.index, o.score) for o in best] == [(1, 0.4)]
    assert len(candidates.filter(0.3, keep_best=True)) == 1  # one passes: nothing added
    assert len(candidates.filter(0.1, keep_best=True)) == 2
    assert len(photo_of(Stub()).candidates.filter(0.5, keep_best=True)) == 0


def test_filter_cleans_up_what_refining_made_overlap() -> None:
    strong = square(0, 0, 10, 0.9)
    neighbor = square(12, 0, 10, 0.8)  # refined, it grows into the strong one
    duplicate = square(1, 1, 10, 0.7)
    kept = photo_of(Stub(strong, neighbor, duplicate, grow=4)).candidates.filter(0.5)
    assert [o.index for o in kept] == [1, 2]  # the duplicate is gone; indexes stay
    assert kept[1].bbox == BBox(14, 0, 26, 14)  # its pixels under the strong one went to it


@pytest.mark.parametrize(
    ("threshold", "options", "error", "match"),
    [
        ("0.5", {}, TypeError, "threshold must be a number"),
        (True, {}, TypeError, "threshold must be a number"),
        (1.5, {}, ValueError, "between 0 and 1"),
        (float("nan"), {}, ValueError, "between 0 and 1"),
        (0.5, {"keep_best": 1}, TypeError, "keep_best must be True or False"),
    ],
)
def test_filter_rejects_wrong_arguments(
    threshold: object, options: dict[str, object], error: type[Exception], match: str
) -> None:
    candidates = photo_of(Stub(square(0, 0, 10, 0.9))).candidates
    with pytest.raises(error, match=match):
        candidates.filter(threshold, **options)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_photo_knows_where_it_came_from(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "bee.jpg"
    photo = photo_of(Stub(square(0, 0, 10, 0.9)), path)
    assert photo.path == path
    assert photo.relative_path == PurePath("sub/bee.jpg")
    assert photo.index == 3
    assert photo.size == (200, 100)
    assert photo.image.mode == "RGB"
    assert repr(photo) == f"Photo({str(path)!r}, size=(200, 100), candidates=1)"
    in_memory = photo_of(Stub())
    assert in_memory.path is None
    assert in_memory.relative_path is None
    assert repr(in_memory) == "Photo('<image 3>', size=(200, 100), candidates=0)"


with_model = pytest.mark.usefixtures("fake_model")


@with_model
def test_detect_one_image(tmp_path: Path, photo: Callable[..., Path]) -> None:
    model = bugcrop.load("nano")
    path = photo(tmp_path / "bee.png")
    found = model.detect(path)
    assert found.path == path
    assert found.relative_path == PurePath("bee.png")
    assert len(found.candidates) == 1
    assert found.candidates[0].score == pytest.approx(0.95, abs=0.01)
    assert len(found.candidates.filter(0.5)) == 1
    assert model.detect(str(path)).path == path
    in_memory = model.detect(np.zeros((100, 200, 3), np.uint8))
    assert in_memory.path is None
    assert in_memory.size == (200, 100)
    with pytest.raises(TypeError, match="image must be"):
        model.detect(3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(ImageReadError):
        model.detect(tmp_path / "missing.png")


@with_model
def test_detect_many_keeps_order_and_layout(tmp_path: Path, photo: Callable[..., Path]) -> None:
    folder = tmp_path / "photos"
    photo(folder / "b.jpg")
    photo(folder / "a" / "z.png")
    photo(folder / ".hidden.png")
    model = bugcrop.load("nano")
    with model.detect_many(folder) as photos:
        assert isinstance(photos, PhotoStream)
        found = list(photos)
    assert [p.relative_path for p in found] == [PurePath("a/z.png"), PurePath("b.jpg")]
    assert [p.index for p in found] == [0, 1]
    images = [Image.new("RGB", (100 + i, 80)) for i in range(10)]
    assert [p.size[0] for p in model.detect_many(images)] == [100 + i for i in range(10)]


@with_model
def test_detect_many_skips_unreadable_images_when_asked(
    tmp_path: Path, photo: Callable[..., Path], caplog: pytest.LogCaptureFixture
) -> None:
    good = photo(tmp_path / "good.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"garbage")
    model = bugcrop.load("nano")
    with pytest.raises(ImageReadError, match=r"bad\.png"):
        list(model.detect_many([bad, good]))
    photos = model.detect_many([bad, good], skip_errors=True)
    with caplog.at_level(logging.WARNING, logger="bugcrop"):
        assert [p.index for p in photos] == [1]
    assert [key for key, _ in photos.failures] == [str(bad)]
    with pytest.raises(TypeError, match="source must be"):
        model.detect_many(3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="skip_errors must be"):
        model.detect_many(good, skip_errors=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


@with_model
def test_closing_early_stops_detect_many() -> None:
    photos = bugcrop.load("nano").detect_many([Image.new("RGB", (50, 50))] * 20)
    next(photos)
    photos.close()
    assert list(photos) == []
