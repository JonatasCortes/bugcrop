from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from bugcrop_train import __main__ as cli
from bugcrop_train import devset, masks
from bugcrop_train.masks import Instance

if TYPE_CHECKING:
    from pathlib import Path


def _square(x: int, y: int, side: int, score: float = 1.0) -> Instance:
    return Instance((x, y, x + side, y + side), np.ones((side, side), dtype=bool), score)


def _coco_counts(instance: Instance) -> dict[str, Any]:
    """The reference set's format: COCO run lengths over the box, column by column."""
    return {
        "box": list(instance.box),
        "score": instance.score,
        "counts": masks.encode(instance.mask.T),
    }


def _reference_folder(root: Path, photos: dict[str, tuple[str, list[Instance]]]) -> None:
    (root / "labels").mkdir(parents=True)
    images = [
        {"id": stem, "split": "reference", "scenario": scenario, "file": f"images/{stem}.jpg"}
        | {"width": 400, "height": 300}
        for stem, (scenario, _) in photos.items()
    ]
    images.append({"id": "t", "split": "train", "scenario": "lab", "file": "images/t.jpg"})
    labels = [
        {"id": stem, "instances": [_coco_counts(i) for i in found]}
        for stem, (_, found) in photos.items()
    ]
    (root / "images.jsonl").write_text("".join(json.dumps(r) + "\n" for r in images))
    (root / "labels" / "reference.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))


def _reference(found: list[Instance], scenario: str = "lab") -> devset.Reference:
    return devset.Reference("a.jpg", scenario, 400, 300, tuple(found))


def test_coco_counts_are_read_column_by_column() -> None:
    mask = np.zeros((3, 5), dtype=bool)
    mask[0, 1:4] = True
    mask[2, 0] = True
    stored = {"box": [10, 20, 15, 23], "counts": masks.encode(mask.T)}
    found = masks.from_coco_counts(stored["box"], stored["counts"], 0.7)
    assert found.box == (10, 20, 15, 23)
    assert np.array_equal(found.mask, mask)
    assert found.score == 0.7


def test_read_reference_keeps_the_reviewed_photos(tmp_path: Path) -> None:
    _reference_folder(tmp_path, {"b": ("drawer", [_square(10, 10, 20)]), "a": ("negative", [])})
    references = devset.read_reference(tmp_path)
    assert [(r.file, r.scenario) for r in references] == [
        ("a.jpg", "negative"),
        ("b.jpg", "drawer"),
    ]
    assert references[1].instances[0].box == (10, 10, 30, 30)
    assert (references[1].width, references[1].height) == (400, 300)


def test_organisms_at_the_edge_are_left_out_on_both_sides() -> None:
    inner, edge = _square(100, 100, 40), _square(0, 50, 40)
    on_edge_match = _square(1, 51, 40, 0.9)  # matches the cut organism
    stray = _square(300, 200, 30, 0.8)
    kept, truth = devset.without_edge([on_edge_match, stray, inner], [inner, edge], 400, 300)
    assert truth == [inner]
    assert kept == [stray, inner]


def test_boundary_iou_follows_the_outline() -> None:
    a = _square(50, 50, 100)
    assert devset.boundary_iou(a, a) == 1.0
    assert 0 < devset.boundary_iou(_square(52, 52, 100), a) < 0.6
    assert devset.boundary_iou(_square(300, 50, 20), a) == 0.0


def test_tally_of_a_perfect_model() -> None:
    truth = [_square(50, 50, 40), _square(200, 100, 60)]
    t = devset.Tally()
    t.add([_square(50, 50, 40, 0.9), _square(200, 100, 60, 0.8)], _reference(truth), 1.5, 0.5)
    m = t.metrics()
    assert (m["AP"], m["AP50"], m["recall"], m["precision"], m["boundary IoU"]) == (1, 1, 1, 1, 1)
    assert (m["FP/photo"], m["s/photo"]) == (0.0, 1.5)


def test_tally_counts_weak_and_wrong_organisms() -> None:
    truth = [_square(50, 50, 40), _square(200, 100, 60)]
    found = [_square(50, 50, 40, 0.9), _square(300, 200, 30, 0.8), _square(200, 100, 60, 0.3)]
    t = devset.Tally()
    t.add(found, _reference(truth), 1.0, 0.5)
    m = t.metrics()
    assert (m["recall"], m["precision"], m["FP/photo"]) == (0.5, 0.5, 1.0)
    # Over every score, the false positive ranks between the two hits.
    assert m["AP50"] == pytest.approx((51 * 1.0 + 50 * 2 / 3) / 101)


def test_negative_photos_count_false_positives_only() -> None:
    t = devset.Tally()
    t.add([_square(100, 100, 30, 0.7)], _reference([], "negative"), 1.0, 0.5)
    m = t.metrics()
    assert m["FP/photo"] == 1.0
    assert np.isnan(m["AP"])
    assert np.isnan(m["recall"])


def test_score_writes_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reference = tmp_path / "reference"
    _reference_folder(
        reference,
        {"a": ("lab", [_square(50, 50, 40)]), "b": ("drawer", [_square(100, 100, 30)])},
    )
    work = tmp_path / "work"
    (work / "predictions").mkdir(parents=True)
    rows: list[dict[str, Any]] = [
        {"name": "bugcrop nano", "model": "nano", "threshold": 0.5, "device": "cpu"},
        {"file": "a.jpg", "seconds": 1.0, "instances": [masks.to_json(_square(50, 50, 40, 0.9))]},
        {"file": "b.jpg", "seconds": 3.0, "instances": []},
        {"file": "unreviewed.jpg", "seconds": 9.0, "instances": []},
    ]
    (work / "predictions" / "bugcrop-nano.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    cli.main(["dev", "score", "--reference", str(reference), "--work", str(work)])
    text = capsys.readouterr().out
    assert "| lab | 100.0 |" in text
    assert "| drawer | 0.0 |" in text
    metrics = json.loads((work / "metrics.json").read_text())
    assert metrics["bugcrop nano"]["all"]["recall"] == 0.5
    assert metrics["bugcrop nano"]["all"]["s/photo"] == 2.0
