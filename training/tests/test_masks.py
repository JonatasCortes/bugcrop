from __future__ import annotations

import numpy as np
import pytest

from bugcrop_train import masks
from bugcrop_train.masks import Instance


def _square(x: int, y: int, side: int, score: float = 1.0) -> Instance:
    return Instance((x, y, x + side, y + side), np.ones((side, side), dtype=bool), score)


@pytest.mark.parametrize(
    "mask",
    [
        np.array([[0, 1, 1], [1, 0, 0]], dtype=bool),
        np.array([[1, 1], [1, 0]], dtype=bool),
        np.zeros((2, 3), dtype=bool),
        np.ones((1, 4), dtype=bool),
    ],
)
def test_runs_round_trip(mask: np.ndarray) -> None:
    assert np.array_equal(masks.decode(masks.encode(mask), *mask.shape), mask)


def test_runs_start_with_background() -> None:
    assert masks.encode(np.array([[1, 1, 0]], dtype=bool)) == [0, 2, 1]


def test_decode_rejects_runs_of_another_box() -> None:
    with pytest.raises(ValueError, match="cover"):
        masks.decode([1, 2], 2, 2)


def test_polygon_fills_its_inside() -> None:
    found = masks.from_polygons([[10, 10, 29, 10, 29, 29, 10, 29]], 100, 100)
    assert found is not None
    assert found.box == (10, 10, 30, 30)
    assert found.area == 400


def test_polygon_is_cut_at_the_image_edge() -> None:
    found = masks.from_polygons([[-10, -10, 9, -10, 9, 9, -10, 9]], 100, 100)
    assert found is not None
    assert found.box == (0, 0, 10, 10)


def test_polygon_outside_the_image_or_degenerate_is_none() -> None:
    assert masks.from_polygons([[200, 200, 210, 200, 210, 210]], 100, 100) is None
    assert masks.from_polygons([[1, 1, 2, 2]], 100, 100) is None


def test_json_round_trip() -> None:
    instance = masks.trimmed(np.array([[0, 0], [0, 1]], dtype=bool), 5, 7, 0.25)
    assert instance is not None
    back = masks.from_json(masks.to_json(instance))
    assert back.box == (6, 8, 7, 9)
    assert back.score == 0.25
    assert np.array_equal(back.mask, instance.mask)


def test_ious() -> None:
    a, b = _square(0, 0, 10), _square(5, 0, 10)
    assert masks.mask_iou(a, a) == 1.0
    assert masks.mask_iou(a, b) == pytest.approx(50 / 150)
    assert masks.mask_iou(a, _square(50, 50, 10)) == 0.0
    assert masks.box_iou(a.box, b.box) == pytest.approx(50 / 150)
    matrix = masks.iou_matrix([a, b, _square(50, 50, 10)], [a])
    assert matrix.shape == (3, 1)
    assert matrix[:, 0] == pytest.approx([1.0, 50 / 150, 0.0])


def test_side_is_the_square_root_of_the_area() -> None:
    assert _square(0, 0, 32).side == 32.0
