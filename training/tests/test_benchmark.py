from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from _helpers import distinct_jpeg, jpeg
from bugcrop_train import __main__ as cli
from bugcrop_train import benchmark, masks
from bugcrop_train.masks import Instance

if TYPE_CHECKING:
    from pathlib import Path


def _square(x: int, y: int, side: int, score: float = 1.0) -> Instance:
    return Instance((x, y, x + side, y + side), np.ones((side, side), dtype=bool), score)


def _polygon(x: int, y: int, side: int) -> list[list[float]]:
    end = x + side - 1, y + side - 1
    return [[x, y, end[0], y, end[0], end[1], x, end[1]]]


def _coco(
    files: dict[str, list[tuple[int, int, int]]], size: tuple[int, int] = (400, 320)
) -> bytes:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for n, (name, squares) in enumerate(files.items(), 1):
        images.append({"id": n, "file_name": name, "width": size[0], "height": size[1]})
        annotations += [
            {"id": len(annotations) + k, "image_id": n, "segmentation": _polygon(*s)}
            for k, s in enumerate(squares)
        ]
    return json.dumps({"images": images, "annotations": annotations}).encode()


def _run(path: Path, name: str, threshold: float, rows: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"model": name, "threshold": threshold, "device": "cpu"}]
    lines += [{"file": f, "seconds": 1.0, "instances": i} for f, i in rows.items()]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_source_drops_the_stage_prefix() -> None:
    assert benchmark.source_of("01-partial-AMI-traps_LV1 - 2023.jpg") == "AMI-traps"
    assert benchmark.source_of("sticky-pi_0519.2021-06-09.jpg") == "sticky-pi"


def test_match_pairs_mutual_best_above_the_threshold() -> None:
    ious = np.array([[0.9, 0.3], [0.8, 0.1], [0.2, 0.0]])  # references x predictions
    assert benchmark.match(ious) == {0: 0}
    assert benchmark.match(np.array([[0.5, 0.0], [0.6, 0.3]])) == {1: 0}
    assert benchmark.match(np.zeros((0, 2))) == {}


def test_greedy_prefers_references_that_count() -> None:
    ious = np.array([[0.9, 0.6], [0.7, 0.0], [0.1, 0.1]])
    ignored = np.array([True, False])
    assert benchmark.greedy(ious, 0.5, ignored) == [1, 0, -1]


def test_tally_of_a_perfect_model() -> None:
    truth = [_square(0, 0, 40), _square(100, 100, 50)]
    t = benchmark.Tally()
    t.add([_square(0, 0, 40, 0.9), _square(100, 100, 50, 0.8)], truth, 0.5)
    m = t.metrics()
    assert (m["F1"], m["mask AP50-95"], m["box AP50"]) == (1.0, 1.0, 1.0)


def test_tally_counts_misses_and_false_positives_at_the_threshold() -> None:
    truth = [_square(0, 0, 40), _square(100, 100, 50)]
    found = [_square(0, 0, 40, 0.9), _square(200, 200, 40, 0.8), _square(100, 100, 50, 0.3)]
    t = benchmark.Tally()
    t.add(found, truth, 0.5)
    assert (t.tp, t.fp, t.fn) == (1, 1, 1)
    # Over all scores, the false positive ranks between the two hits.
    assert t.average_precision("mask", 0) == pytest.approx((51 * 1.0 + 50 * 2 / 3) / 101)


def test_tally_leaves_small_objects_out() -> None:
    truth = [_square(0, 0, 40), _square(100, 100, 20)]  # the second is under 32 px
    found = [_square(100, 100, 20, 0.9), _square(200, 200, 10, 0.9), _square(0, 0, 40, 0.8)]
    t = benchmark.Tally()
    t.add(found, truth, 0.5)
    assert (t.tp, t.fp, t.fn, t.truth) == (1, 0, 0, 1)
    assert t.metrics()["mask AP50-95"] == 1.0


def test_fetch_checks_the_annotations(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="annotations changed"):
        benchmark.fetch(tmp_path, lambda url: b"{}")


def test_fetch_downloads_each_image_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    truth = _coco({"a_1.jpg": [], "b_2.jpg": []})
    monkeypatch.setattr(benchmark, "TRUTH_SHA256", hashlib.sha256(truth).hexdigest())
    asked: list[str] = []

    def download(url: str) -> bytes:
        asked.append(url)
        return truth if url.endswith(".json") else jpeg()

    benchmark.fetch(tmp_path, download)
    benchmark.fetch(tmp_path, download)
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["a_1.jpg", "b_2.jpg"]
    assert len(asked) == 3
    assert asked[1].startswith(benchmark.REPOSITORY + benchmark.IMAGES)


def test_fetch_rejects_images_of_another_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = _coco({"a_1.jpg": []}, size=(320, 400))
    monkeypatch.setattr(benchmark, "TRUTH_SHA256", hashlib.sha256(truth).hexdigest())
    with pytest.raises(ValueError, match="annotated as 320x400"):
        benchmark.fetch(tmp_path, lambda url: truth if url.endswith(".json") else jpeg())


def test_copies_finds_training_photos(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a_1.jpg").write_bytes(distinct_jpeg(1))
    (tmp_path / "images" / "b_2.jpg").write_bytes(distinct_jpeg(2))
    manifest = [
        {"id": "t1", "split": "train", "url": "https://x/1"},
        {"id": "t3", "split": "train", "url": "https://x/3"},
        {"id": "r2", "split": "reference", "url": "https://x/2"},
        {"id": "f", "split": "train", "url": "folder:stickytraps/f.jpg"},
    ]
    found = benchmark.copies(tmp_path, manifest, lambda url: distinct_jpeg(int(url[-1])))
    assert found == [("a_1.jpg", "t1")]
    # Fingerprints are cached: nothing is downloaded again.
    assert benchmark.copies(tmp_path, manifest, lambda url: b"") == found


def test_score_writes_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "truth.json").write_bytes(
        _coco({"src-a_1.jpg": [(0, 0, 40)], "src-b_2.jpg": [(10, 10, 60)], "src-b_3.jpg": []})
    )
    hit = masks.to_json(_square(0, 0, 40, 0.9))
    _run(
        tmp_path / "predictions" / "bugcrop-nano.jsonl",
        "bugcrop nano",
        0.5,
        {"src-a_1.jpg": [hit], "src-b_2.jpg": [], "src-b_3.jpg": []},
    )
    polygon = {"score": 0.7, "polygons": _polygon(10, 10, 60)}
    _run(
        tmp_path / "predictions" / "flatbug-N.jsonl",
        "flatbug N",
        0.2,
        {"src-a_1.jpg": [], "src-b_2.jpg": [polygon], "src-b_3.jpg": []},
    )
    copies = tmp_path / "copies.json"
    copies.write_text(json.dumps([["src-b_3.jpg", "t1"]]))
    cli.main(["flatbug", "score", "--work", str(tmp_path), "--exclude", str(copies)])
    text = capsys.readouterr().out
    assert "1 images that are also in bugcrop's training data are left out." in text
    assert "| src-a | 100.0 | 0.0 |" in text  # F1 per source
    assert "| src-b | 0.0 | 100.0 |" in text
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["bugcrop nano"]["all"]["recall"] == 0.5
    assert metrics["flatbug N"]["mean"]["F1"] == 0.5
