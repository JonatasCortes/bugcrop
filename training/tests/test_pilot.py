from __future__ import annotations

import io
import json
import sys
import types
from dataclasses import asdict, replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from bugcrop_train import kaggle_cli
from bugcrop_train.pilot import debug, package, rules, teacher, train
from bugcrop_train.pilot import instances as inst
from bugcrop_train.pilot.collect import Record, fetch, read_records, write_records
from bugcrop_train.pilot.evaluate import Tally, freeze, greedy, iou_matrix, reference
from bugcrop_train.pilot.instances import Instance
from bugcrop_train.pilot.predict import Model
from bugcrop_train.pilot.review import Session
from bugcrop_train.pilot.rules import Detection, Rules

if TYPE_CHECKING:
    from pathlib import Path


def square(x0: int, y0: int, side: int, score: float = 0.9) -> Instance:
    return Instance((x0, y0, x0 + side, y0 + side), score, np.ones((side, side), dtype=bool))


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", range(5))
def test_rle_round_trip(seed: int) -> None:
    rng = np.random.default_rng(seed)
    mask = rng.random((int(rng.integers(1, 40)), int(rng.integers(1, 40)))) > 0.5
    counts = inst.rle_encode(mask)
    assert sum(counts) == mask.size
    np.testing.assert_array_equal(inst.rle_decode(counts, *mask.shape), mask)


def test_rle_starts_with_background_run() -> None:
    mask = np.ones((2, 2), dtype=bool)
    assert inst.rle_encode(mask) == [0, 4]


def test_from_mask_trims_to_box() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 3:7] = True
    found = inst.from_mask(mask, 0.8, dx=100, dy=200)
    assert found is not None
    assert found.box == (103, 202, 107, 205)
    assert found.mask.shape == (3, 4)
    assert inst.from_mask(np.zeros((3, 3), dtype=bool), 1.0) is None


def test_iou_and_crop() -> None:
    a, b = square(0, 0, 10), square(5, 0, 10)
    assert inst.intersection(a, b) == 50
    assert inst.mask_iou(a, b) == pytest.approx(50 / 150)
    part = inst.crop(b, (10, 0, 20, 10))
    assert part is not None
    assert part.box == (0, 0, 5, 10)
    assert inst.crop(a, (50, 50, 60, 60)) is None


def test_suppress_removes_duplicates_and_parts() -> None:
    whole = square(0, 0, 20, score=0.9)
    duplicate = square(1, 1, 20, score=0.8)
    part = square(2, 2, 5, score=0.95)  # a leg detected on its own, inside the whole
    other = square(50, 50, 10, score=0.5)
    kept = inst.suppress([whole, duplicate, part, other])
    assert part in kept  # highest score is kept first...
    assert whole in kept  # ...and the whole is not a part of the leg
    assert duplicate not in kept
    assert other in kept


def test_subtract_removes_pin() -> None:
    insect = square(0, 0, 10)
    pin = Instance((4, 0, 6, 10), 0.9, np.ones((10, 2), dtype=bool))
    cleaned = inst.subtract(insect, [pin])
    assert cleaned is not None
    assert cleaned.area == 80


def test_subtract_keeps_organism_named_as_pin() -> None:
    damselfly = Instance((0, 0, 30, 4), 0.9, np.ones((4, 30), dtype=bool))
    same_shape = Instance((0, 0, 30, 4), 0.8, np.ones((4, 30), dtype=bool))
    kept = inst.subtract(damselfly, [same_shape])
    assert kept is not None
    assert (kept.box, kept.area) == (damselfly.box, damselfly.area)


def test_subtract_keeps_organism_named_by_several_parts() -> None:
    insect = square(0, 0, 10)
    head = Instance((0, 0, 4, 10), 0.9, np.ones((10, 4), dtype=bool))  # 40% each,
    tail = Instance((5, 0, 10, 10), 0.9, np.ones((10, 5), dtype=bool))  # 90% together
    kept = inst.subtract(insect, [head, tail])
    assert kept is not None
    assert kept.area == insect.area


def test_rules_threshold_merge_and_subtract() -> None:
    found = [
        Detection("insect", False, square(0, 0, 20, 0.8)),
        Detection("larva", False, square(1, 1, 20, 0.6)),  # the same organism again
        Detection("spider", False, square(50, 50, 20, 0.4)),  # below the default threshold
        Detection("pin", False, Instance((0, 0, 2, 20), 0.9, np.ones((20, 2), dtype=bool))),
    ]
    assert [o.area for o in rules.apply(found)] == [400 - 40]
    assert len(rules.apply(found, Rules(threshold=0.3))) == 2
    assert rules.apply(found, Rules(subtract=False))[0].area == 400


def test_rules_vague_prompts_need_a_higher_score() -> None:
    found = [Detection("larva", False, square(0, 0, 20, 0.6))]
    assert len(rules.apply(found, Rules())) == 1
    assert rules.apply(found, Rules(vague=frozenset({"larva"}), vague_threshold=0.7)) == []
    assert rules.apply(found) == []  # larva is vague by default
    confirmed = [*found, Detection("insect", False, square(0, 0, 20, 0.7))]
    assert len(rules.apply(confirmed)) == 1


def test_rules_agreement_counts_distinct_prompts() -> None:
    beetle = [
        Detection("insect", False, square(0, 0, 20, 0.9)),
        Detection("beetle", False, square(1, 0, 20, 0.35)),  # weak, but confirms
    ]
    debris = [Detection("larva", False, square(50, 50, 10, 0.9))]
    kept = rules.apply(beetle + debris, Rules(agree=2))
    assert [o.box for o in kept] == [(0, 0, 20, 20)]
    assert rules.votes(beetle + debris) == [2, 2, 1]


def test_rules_drop_tile_pieces_of_a_whole_organism() -> None:
    ring = np.ones((40, 40), dtype=bool)
    ring[10:30, 10:30] = False  # a mask with a hole, like a shiny beetle's
    whole = Detection("insect", False, Instance((0, 0, 40, 40), 0.9, ring))
    piece = Detection("beetle", True, square(15, 15, 10, 0.8))  # inside the hole
    neighbor = Detection("insect", True, square(60, 0, 10, 0.8))
    kept = rules.apply([whole, piece, neighbor], Rules(parts=0.5), (100, 50))
    assert sorted(o.box for o in kept) == [(0, 0, 40, 40), (60, 0, 70, 10)]
    assert len(rules.apply([whole, piece, neighbor], Rules())) == 3
    # In a big photo the same organism is small, like a specimen in a drawer: pieces stay.
    assert len(rules.apply([whole, piece, neighbor], Rules(parts=0.5), (1000, 1000))) == 3
    assert rules.outline(whole.instance).area == 1600


def test_fill_holes_keeps_large_gaps() -> None:
    mask = np.ones((40, 40), dtype=bool)
    mask[5, 5] = False  # glare on an elytron
    mask[10:30, 10:30] = False  # background between a leg and the body
    filled = rules.fill_holes(Instance((0, 0, 40, 40), 0.9, mask), 0.02)
    assert filled.mask[5, 5]
    assert not filled.mask[20, 20]


def test_raw_detections_round_trip(tmp_path: Path) -> None:
    d = Detection("moth", True, square(3, 4, 5, 0.7))
    path = tmp_path / "raw.jsonl.gz"
    import gzip

    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "a", "detections": [rules.to_json(d)]}) + "\n")
    back = teacher.read_raw(path)["a"][0]
    assert (back.prompt, back.tile, back.instance.box) == ("moth", True, (3, 4, 8, 9))


def test_debug_reports_and_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeTeacher:
        texts = ("insect", "pin")

        def __init__(self, device: str) -> None:
            pass

        def detect(
            self, image: Image.Image, prompts: tuple[str, ...] | None = None, threshold: float = 0.5
        ) -> list[tuple[str, Instance]]:
            found = [("insect", square(10, 10, 30, 0.45)), ("pin", square(10, 10, 30, 0.7))]
            return [(p, o) for p, o in found if prompts is None or p in prompts]

    source = tmp_path / "in.jpg"
    Image.new("RGB", (200, 100), "white").save(source)
    monkeypatch.setattr(debug, "Teacher", FakeTeacher)
    debug.debug(tmp_path / "out", [str(source)])
    printed = capsys.readouterr().out
    assert "insect       organism    best 0.45  >=0.3:   1 >=0.5:   0" in printed
    assert "t30        organisms: 1" in printed  # the pin is the insect itself
    assert "t50        organisms: 0" in printed
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "0-subtractive.jpg",
        "0-t30-nosub.jpg",
        "0-t30.jpg",
        "0-t50-nosub.jpg",
        "0-t50.jpg",
    ]


def test_tiles_cover_image_with_overlap() -> None:
    windows = inst.tiles(2000, 1000, 640, overlap=0.25)
    covered = np.zeros((1000, 2000), dtype=bool)
    for x0, y0, x1, y1 in windows:
        assert x1 - x0 <= 640
        assert y1 - y0 <= 640
        covered[y0:y1, x0:x1] = True
    assert covered.all()
    assert inst.tiles(300, 200, 640) == [(0, 0, 300, 200)]


def test_touches_inner_edge_ignores_image_edges() -> None:
    window = (0, 0, 100, 100)
    assert not inst.touches_inner_edge(square(0, 0, 10), window, 200, 200)
    assert inst.touches_inner_edge(square(95, 10, 5), window, 200, 200)
    assert not inst.touches_inner_edge(square(95, 10, 5), window, 100, 100)


def test_boundary_and_dilate() -> None:
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:6, 1:6] = True
    band = inst.inner_boundary(mask, 1)
    assert band.sum() == 25 - 9  # the 5x5 square minus its 3x3 interior
    assert inst.dilate(mask, 1).sum() == 49
    a = Instance((0, 0, 7, 7), 1.0, mask)
    assert inst.boundary_iou(a, a, 1) == 1.0
    assert inst.boundary_width((0, 0, 300, 400)) == 10


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_greedy_matches_best_free_ground_truth() -> None:
    ious = np.array([[0.9, 0.6], [0.8, 0.1]])
    assert greedy(ious, [0, 1], 0.5) == {0: 0}


def test_tally_perfect_and_partial() -> None:
    gt = [square(0, 0, 10), square(30, 30, 10)]
    perfect = Tally()
    perfect.add(gt, gt, seconds=0.1)
    row = perfect.row()
    assert row["AP"] == 100.0
    assert row["recall"] == 100.0
    assert row["boundary IoU"] == 100.0
    assert row["FP/image"] == 0.0

    partial = Tally()
    partial.add([gt[0], square(80, 80, 5)], gt, seconds=0.1)
    row = partial.row()
    assert row["recall"] == 50.0
    assert row["precision"] == 50.0
    assert row["FP/image"] == 1.0


def test_tally_leaves_organisms_at_the_image_edge_out() -> None:
    cut = square(0, 20, 12)  # a specimen cut by the photo
    inner = square(40, 20, 12)
    tally = Tally()
    # The cut specimen is predicted, matched or not: neither a hit nor a false positive.
    tally.add([square(1, 20, 12), square(40, 20, 12)], [cut, inner], 0.0, (100, 60))
    tally.add([square(0, 0, 8)], [], 0.0, (100, 60))  # touches the edge, no organism
    row = tally.row()
    assert row["organisms"] == 1
    assert row["recall"] == 100.0
    assert row["precision"] == 100.0
    assert row["FP/image"] == 0.0


def test_tally_without_organisms_has_no_ap() -> None:
    tally = Tally()
    tally.add([square(0, 0, 5)], [], seconds=0.0)
    row = tally.row()
    assert row["AP"] is None
    assert row["FP/image"] == 1.0
    assert iou_matrix([], []).shape == (0, 0)


# --------------------------------------------------------------------------- #
# Run folder: records, labels, review, packaging
# --------------------------------------------------------------------------- #


def make_run(root: Path) -> list[Record]:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    records: list[Record] = []
    lines: list[str] = []
    for i, split in enumerate(("reference", "reference", "train")):
        rid = f"img{i}"
        Image.new("RGB", (64, 48), (200, 200, 200)).save(root / "images" / f"{rid}.jpg")
        records.append(
            Record(
                id=rid,
                scenario="field",
                split=split,
                source="test",
                url="",
                license="CC0",
                credit="",
                group=rid,
                file=f"images/{rid}.jpg",
                width=64,
                height=48,
                sha256=str(i),
            )
        )
        found = [square(5, 5, 10), square(30, 20, 8)]
        lines.append(
            json.dumps({"id": rid, "seconds": 1.0, "instances": [inst.to_json(o) for o in found]})
        )
    write_records(root, records)
    (root / "labels" / "teacher.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records


def test_records_round_trip(tmp_path: Path) -> None:
    records = make_run(tmp_path)
    assert read_records(tmp_path) == records


def test_review_session_hit_and_decide(tmp_path: Path) -> None:
    make_run(tmp_path)
    session = Session(tmp_path)
    assert [item["id"] for item in session.items()] == ["img0", "img1"]
    assert session.hit("img0", 6, 6) == 0
    assert session.hit("img0", 31, 21) == 1
    assert session.hit("img0", 60, 2) is None
    session.decide("img0", {"status": "ok", "wrong": [1]})
    session.decide("img1", {"status": "exclude"})
    assert Image.open(io.BytesIO(session.image("img0", {1}))).size == (64, 48)

    _, truth, status = reference(tmp_path)
    assert status == {"reviewed": 1, "excluded": 1, "unreviewed": 0}
    assert len(truth["img0"]) == 1

    freeze(tmp_path)
    (tmp_path / "labels" / "teacher.jsonl").write_text("", encoding="utf-8")  # relabeled
    records, truth, _ = reference(tmp_path)
    assert [r.id for r in records] == ["img0"]
    assert len(truth["img0"]) == 1


def test_fetch_keeps_splits_and_skips_vanished_images(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (1500, 900)).save(source / "big.jpg")
    old = tmp_path / "old"
    old.mkdir()
    base = make_run(old)[0]

    def record(rid: str, split: str, url: str) -> Record:
        return replace(base, id=rid, split=split, url=str(source / url), file=f"images/{rid}.jpg")

    wanted = [
        record("big", "train", "big.jpg"),
        record("gone", "train", "gone.jpg"),
        record("ref", "reference", "big.jpg"),
    ]
    write_records(old, wanted)
    new = tmp_path / "new"
    records = fetch(new, old / "images.jsonl", split="train")
    assert [r.id for r in records] == ["big"]
    assert (records[0].width, records[0].height) == (1024, 614)  # the field scenario's size
    assert read_records(new) == records
    assert not (new / "images" / "ref.jpg").exists()


def test_negatives_train_without_organisms(tmp_path: Path) -> None:
    records = make_run(tmp_path)
    records = [
        replace(r, split="train", scenario="negative" if i else "field")
        for i, r in enumerate(records)
    ]
    write_records(tmp_path, records)
    dataset = tmp_path / "dataset"
    for name in ("train", "valid"):
        (dataset / name).mkdir(parents=True)
    counts = train.build(tmp_path, dataset)
    assert counts["train_images"] + counts["valid_images"] == 3
    assert counts["train_instances"] + counts["valid_instances"] == 2  # the field image only


def test_training_converges_and_respects_the_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    options = train.convergence()
    assert options["early_stopping"]
    assert options["lr_scheduler_monitor"] == train.MONITOR
    assert options["lr_scheduler_kwargs"]["mode"] == "max"

    calls: list[dict[str, Any]] = []

    class Training(types.ModuleType):
        @staticmethod
        def build_trainer(*args: Any, **kwargs: Any) -> None:
            calls.append(kwargs)

    class Package(types.ModuleType):
        training = Training("rfdetr.training")

    monkeypatch.setitem(sys.modules, "rfdetr", Package("rfdetr"))
    monkeypatch.setitem(sys.modules, "rfdetr.training", Package.training)
    original = Package.training.build_trainer
    with train.time_limit(30):
        Package.training.build_trainer("config", devices=2)
    with train.time_limit(None):
        Package.training.build_trainer("config")
    assert calls == [{"max_time": timedelta(minutes=30), "devices": 2}, {}]
    assert Package.training.build_trainer is original


def test_pack_and_unpack(tmp_path: Path) -> None:
    run, out = tmp_path / "run", tmp_path / "out"
    make_run(run)
    (run / "labels" / "teacher-0.jsonl").write_text("", encoding="utf-8")  # a shard
    (run / "labels" / "raw-0.jsonl.gz").write_bytes(b"")  # a shard
    (run / "labels" / "raw.jsonl.gz").write_bytes(b"")
    package.pack(run, out)
    assert (out / "labels" / "raw.jsonl.gz").exists()
    assert not (out / "labels" / "raw-0.jsonl.gz").exists()
    assert (out / "labels" / "teacher.jsonl").exists()
    assert not (out / "labels" / "teacher-0.jsonl").exists()
    assert not (out / "images").exists()
    package.unpack(out)
    assert sorted(p.name for p in (out / "images").iterdir()) == ["img0.jpg", "img1.jpg"]


# --------------------------------------------------------------------------- #
# Training views and the ONNX decoding
# --------------------------------------------------------------------------- #


def test_scale_and_views() -> None:
    scaled = train.scale(square(100, 100, 50), 0.5)
    assert scaled is not None
    assert scaled.box == (50, 50, 75, 75)
    big = Image.new("RGB", (2048, 1536))
    views = train.training_views(big, [square(100, 100, 50)])
    assert views[0][0].size == (1024, 768)
    assert len(views) == 1 + len(inst.tiles(2048, 1536, train.TILE, overlap=0.25))
    assert all(view.size == (train.TILE, train.TILE) for view, _ in views[1:])
    medium = Image.new("RGB", (1300, 900))
    assert len(train.training_views(medium, [])) == 1  # shrunk only


class FakeSession:
    """Mimics RF-DETR-Seg's ONNX outputs: one confident square in the image centre."""

    def __init__(self) -> None:
        self.dets = np.array([[[0.5, 0.5, 0.25, 0.25], [0.1, 0.1, 0.1, 0.1]]], dtype=np.float32)
        # Column 0 is the organism class, as rfdetr exports it; column 1 stays unused.
        self.logits = np.array([[[4.0, -9.0], [-6.0, -9.0]]], dtype=np.float32)
        masks = np.full((1, 2, 78, 78), -5.0, dtype=np.float32)
        masks[0, 0, 30:48, 30:48] = 5.0
        self.masks = masks

    def run(self, names: Any, feed: Any) -> list[Any]:
        return [self.dets, self.logits, self.masks]


def test_model_decodes_boxes_and_masks() -> None:
    model = Model.__new__(Model)
    model.session = FakeSession()  # type: ignore[assignment]
    model.input, model.side, model.tile = "input", 312, 640
    found = model.run(Image.new("RGB", (400, 400)))
    assert len(found) == 1
    o = found[0]
    assert o.score == pytest.approx(1 / (1 + np.exp(-4.0)), rel=1e-4)
    assert o.box[0] >= 150
    assert o.box[2] <= 250
    assert 0.5 < o.area / (100 * 100) <= 1.0


def test_set_stage(tmp_path: Path) -> None:
    script = tmp_path / "spike.py"
    script.write_text('REF = "x"\nSTAGE = "benchmarks"\n', encoding="utf-8")
    kaggle_cli.set_stage(script, "pilot")
    assert 'STAGE = "pilot"' in script.read_text(encoding="utf-8")
    (tmp_path / "other.py").write_text("print(1)\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        kaggle_cli.set_stage(tmp_path / "other.py", "pilot")


def test_record_fields_match_candidate() -> None:
    from bugcrop_train.pilot.sources import Candidate

    candidate = Candidate("a", "field", "s", "u", "l", "c", "g")
    record = Record(**asdict(candidate), split="train", file="f", width=1, height=1, sha256="x")
    assert record.id == "a"
