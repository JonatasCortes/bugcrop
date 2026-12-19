import json
from pathlib import Path

import pytest
from PIL import Image

from bugcrop_train.spike import report, train_bench
from bugcrop_train.spike.synthetic import IMAGE_SIZE, make_dataset


def test_synthetic_dataset_is_valid_coco(tmp_path: Path) -> None:
    root = make_dataset(tmp_path / "ds", train_length=10, valid_length=3, pool_size=4)
    for split, length in (("train", 10), ("valid", 3)):
        coco = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        assert len(coco["images"]) == length
        assert [c["id"] for c in coco["categories"]] == [1]
        assert coco["annotations"], "every image has at least one organism"
        ids = {img["id"] for img in coco["images"]}
        for ann in coco["annotations"]:
            assert ann["image_id"] in ids
            x, y, w, h = ann["bbox"]
            assert x >= 0
            assert y >= 0
            assert x + w <= IMAGE_SIZE
            assert y + h <= IMAGE_SIZE
            assert ann["area"] > 0
        for img in coco["images"]:
            with Image.open(root / split / img["file_name"]) as image:
                assert image.size == (IMAGE_SIZE, IMAGE_SIZE)


def test_dataset_lengths_reuse_the_image_pool(tmp_path: Path) -> None:
    make_dataset(tmp_path, train_length=5, pool_size=4)
    make_dataset(tmp_path, train_length=50, pool_size=4)
    assert len(list((tmp_path / "train").glob("*.jpg"))) == 4


@pytest.mark.parametrize("device", ["cuda", "mps", "cpu"])
@pytest.mark.parametrize("size", train_bench.SIZES)
def test_plan_measures_a_meaningful_difference(size: str, device: str) -> None:
    batch, n1, n2 = train_bench.plan(size, device, world_size=2)
    assert n1 >= 32
    assert n2 - n1 >= 4 * batch * 2


def test_report_renders_estimates(tmp_path: Path) -> None:
    hw = {"environment": "local", "processor": "arm", "device": "mps"}
    row = {
        "size": "nano",
        "resolution": 312,
        "device": "mps",
        "world_size": 1,
        "batch_size": 8,
        "n1": 32,
        "t1": 10.0,
        "n2": 132,
        "t2": 30.0,
        "images_per_second": 5.0,
        "peak_memory_gb": 3.1,
        "hardware": hw,
    }
    (tmp_path / "train_nano_mps_x1.json").write_text(json.dumps(row), encoding="utf-8")
    text = report.render([tmp_path], images=36_000, epochs=[10], label_images=1)
    # 36 000 images x 10 epochs / 5 img/s = 20 h
    assert "| nano | 312 |" in text
    assert "| 20.0 |" in text
