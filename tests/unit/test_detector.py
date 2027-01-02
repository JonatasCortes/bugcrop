from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from bugcrop._detector import (
    Detection,
    Detector,
    exclusive,
    mask_iou,
    needs_tiles,
    suppress,
    tiles,
    touches_inner_edge,
    trimmed,
)
from bugcrop._geometry import BBox
from bugcrop._models._registry import model_info

if TYPE_CHECKING:
    from numpy.typing import NDArray

QUERIES = 4
GRID = 78


def blob_model(x: NDArray[np.float32]) -> list[NDArray[np.float32]]:
    """Stand in for the network: every bright pixel of the input is one organism.

    Returns the model's three outputs for one query on the bright area (score 0.95, mask =
    the bright pixels) and empty queries; nothing bright, nothing found.
    """
    bright = x[0].mean(axis=0) > 1.0  # normalized: white is about 2, black about -2
    dets = np.zeros((1, QUERIES, 4), dtype=np.float32)
    logits = np.full((1, QUERIES, 2), -9.0, dtype=np.float32)
    masks = np.full((1, QUERIES, GRID, GRID), -9.0, dtype=np.float32)
    rows, cols = np.flatnonzero(bright.any(axis=1)), np.flatnonzero(bright.any(axis=0))
    if rows.size:
        side = bright.shape[0]
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        dets[0, 0] = [
            (x0 + x1) / 2 / side,
            (y0 + y1) / 2 / side,
            (x1 - x0) / side,
            (y1 - y0) / side,
        ]
        logits[0, 0, 0] = 3.0
        small = Image.fromarray(bright.astype(np.uint8) * 255).resize((GRID, GRID))
        masks[0, 0] = np.where(np.asarray(small) > 127, 9.0, -9.0)
    return [dets, logits, masks]


def scene(size: tuple[int, int], *squares: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGB", size, (0, 0, 0))
    for x, y, side in squares:
        image.paste((255, 255, 255), (x, y, x + side, y + side))
    return image


def square(x: int, y: int, side: int, score: float = 0.9) -> Detection:
    return Detection(BBox(x, y, x + side, y + side), score, np.ones((side, side), np.float32))


@pytest.fixture
def detector() -> Detector:
    return Detector(blob_model, replace(model_info("nano"), tile=200))


def test_single_pass_finds_the_organism(detector: Detector) -> None:
    found = detector.single(scene((300, 200), (100, 50, 60)), 0.5)
    assert len(found) == 1
    x0, y0, x1, y1 = found[0].box
    assert abs(x0 - 100) <= 4
    assert abs(x1 - 160) <= 4
    assert abs(y0 - 50) <= 4
    assert abs(y1 - 110) <= 4
    assert found[0].score == pytest.approx(0.9526, abs=1e-3)
    assert found[0].alpha.dtype == np.float32
    assert found[0].alpha.shape == (found[0].box.height, found[0].box.width)
    assert detector.single(scene((300, 200)), 0.5) == []
    assert detector.single(scene((300, 200), (100, 50, 60)), 0.99) == []


def test_tiles_find_what_the_whole_image_misses(detector: Detector) -> None:
    # 12 px in a 1200 px image: under a pixel of the model's 78 x 78 mask, so the whole
    # image pass cannot segment it; a 200 px tile makes it 5 mask pixels wide.
    image = scene((1200, 1200), (500, 500, 12))
    assert detector.single(image, 0.5) == []
    found = detector.detect(image, 0.5)
    assert len(found) == 1
    assert mask_iou(found[0], square(500, 500, 12)) > 0.7


def test_refinement_sharpens_a_small_organism(detector: Detector) -> None:
    image = scene((600, 600), (290, 300, 20))
    coarse = detector.single(image, 0.5)[0]
    refined = detector.detect(image, 0.5)[0]
    truth = square(290, 300, 20)
    assert mask_iou(refined, truth) >= mask_iou(coarse, truth)
    assert mask_iou(refined, truth) > 0.9


def test_a_large_organism_is_not_searched_again(detector: Detector) -> None:
    passes: list[int] = []

    def counting(x: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        passes.append(1)
        return blob_model(x)

    counted = Detector(counting, replace(model_info("nano"), tile=200))
    image = scene((240, 200), (30, 15, 170))
    found = counted.detect(image, 0.5)
    assert len(found) == 1
    assert len(passes) == 1  # the window would be the whole image: no second pass
    first = detector.single(image, 0.5)[0]
    assert found[0].box == first.box
    assert np.array_equal(found[0].alpha, first.alpha)


def test_a_photo_of_one_large_organism_is_not_tiled() -> None:
    passes: list[int] = []

    def counting(x: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        passes.append(1)
        return blob_model(x)

    counted = Detector(counting, replace(model_info("nano"), tile=200))
    found = counted.candidates(scene((600, 600), (150, 200, 250)))
    assert len(found) == 1
    assert len(passes) == 1
    passes.clear()
    counted.candidates(scene((600, 600), (40, 40, 520)))
    assert len(passes) > 1  # nearly the whole image: maybe several organisms seen as one


def test_tiles_are_needed_unless_every_confident_organism_is_large() -> None:
    large, small, huge = square(100, 100, 400), square(700, 600, 40), square(0, 0, 950)
    assert needs_tiles([], 1000, 800)
    assert not needs_tiles([large], 1000, 800)
    assert needs_tiles([large, small], 1000, 800)
    assert not needs_tiles([large, replace(small, score=0.3)], 1000, 800)
    assert needs_tiles([huge], 1000, 800)


def test_organisms_touching_the_edge_are_kept(detector: Detector) -> None:
    assert len(detector.detect(scene((300, 300), (0, 100, 50)), 0.5)) == 1


def test_suppress_drops_duplicates_and_parts() -> None:
    whole = square(0, 0, 20, 0.9)
    duplicate = square(1, 1, 20, 0.8)
    part = square(2, 2, 5, 0.7)  # a leg found on its own
    neighbor = square(50, 50, 10, 0.6)
    empty = Detection(BBox(0, 0, 2, 2), 0.95, np.zeros((2, 2), np.float32))
    kept = suppress([part, whole, duplicate, neighbor, empty])
    assert [d.box for d in kept] == [whole.box, neighbor.box]


def test_exclusive_gives_each_pixel_to_the_most_confident() -> None:
    strong = square(0, 0, 10, 0.9)
    weak = square(5, 0, 10, 0.6)
    (ka, a), (kb, b) = exclusive([("weak", weak), ("strong", strong)])
    assert (ka, a) == ("strong", strong)
    assert kb == "weak"  # the key follows the trimmed organism
    assert b.box == BBox(10, 0, 15, 10)  # trimmed to what is left
    hidden = square(2, 2, 4, 0.5)
    assert exclusive([(1, strong), (2, hidden)]) == [(1, strong)]


def test_trimmed() -> None:
    alpha = np.zeros((10, 10), np.float32)
    alpha[3:5, 4:8] = 0.9
    d = trimmed(alpha, 0.7, 100, 200)
    assert d is not None
    assert d.box == BBox(104, 203, 108, 205)
    assert d.area == 8
    assert d.soft.box == d.box
    assert trimmed(np.zeros((3, 3), np.float32), 0.7, 0, 0) is None


def test_tiles_cover_the_image() -> None:
    windows = tiles(1000, 450, 400)
    covered = np.zeros((450, 1000), bool)
    for w in windows:
        assert w.width <= 400
        assert w.height <= 400
        covered[w.y0 : w.y1, w.x0 : w.x1] = True
    assert covered.all()
    assert tiles(300, 300, 400) == [BBox(0, 0, 300, 300)]
    window = BBox(200, 0, 600, 400)
    assert touches_inner_edge(square(201, 50, 10), window, 1000, 450)
    assert not touches_inner_edge(square(250, 0, 10), window, 1000, 450)  # image edge
