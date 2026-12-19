"""The published model on real photos (marked ``slow``: downloads the model on first run).

Run with ``uvx nox -s e2e``. The expected boxes were checked by hand (see
data/README.md).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import bugcrop
from bugcrop import BBox, Model, _cli

pytestmark = pytest.mark.slow

DATA = Path(__file__).parent / "data"
EXPECTED = {
    "pinned-bee.jpg": BBox(389, 230, 544, 468),
    "field-caterpillar.jpg": BBox(275, 306, 370, 604),
}


def iou(a: BBox, b: BBox) -> float:
    w = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    h = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    shared = w * h
    return shared / (a.width * a.height + b.width * b.height - shared)


@pytest.fixture(scope="module")
def model() -> Model:
    bugcrop.download("nano")  # once per cache: the CI keeps it between runs
    return bugcrop.load("nano")


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_finds_the_organism(model: Model, name: str) -> None:
    kept = model.detect(DATA / name).candidates.filter(0.5)
    assert len(kept) == 1
    organism = kept[0]
    assert organism.index == 1
    assert organism.score >= 0.8
    assert iou(organism.bbox, EXPECTED[name]) >= 0.85
    crop = organism.crop(background="transparent")
    alpha = np.asarray(crop.image)[..., 3]
    inside = alpha[crop.mask]
    assert inside.mean() > 200  # the organism is opaque
    assert alpha[~crop.mask].mean() < 30  # and its surroundings transparent


def test_finds_nothing_where_there_is_nothing(model: Model) -> None:
    photo = model.detect(DATA / "no-organism.jpg")
    assert len(photo.candidates.filter(0.5)) == 0
    assert all(o.score < 0.5 for o in photo.candidates)


def test_command_line(model: Model, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _cli.main(["crop", str(DATA), "-o", str(out), "--background", "white", "-q"]) == 0
    with (out / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = {Path(r["source"]).name: r for r in csv.DictReader(file)}
    assert rows["no-organism.jpg"]["status"] == "empty"
    for name in EXPECTED:
        written = out / rows[name]["output"]
        with Image.open(written) as image:
            assert image.width == image.height  # square by default
            assert image.getpixel((0, 0)) == (255, 255, 255)
