"""How well a bugcrop model segments, on the development set.

The development set holds public photos in seven scenarios (pinned, drawer, field, trap,
lab, other and negative, with no organism), whose masks SAM 3 drew at full resolution and
the maintainer reviewed by hand: tight masks that follow legs, antennae and wing edges.
Every decision about the library or a model is checked here.

Scores, per scenario and over all photos:

* **AP** (COCO style, mask IoU 0.50:0.95) and **AP50**, over every organism kept (scores
  down to 0.1): how closely the masks match, and how well the scores rank them.
* **Recall** and **precision** at the library's default threshold, pairing organisms at
  mask IoU >= 0.5.
* **Boundary IoU** (Cheng et al. 2021) of the paired organisms: the IoU of the bands
  along the two outlines, 2% of the organism's diagonal wide, which thin structures
  dominate.
* **False positives per photo**, the key number on the negative photos.
* **Seconds per photo**: reading, finding and refining at the default threshold.

Organisms touching the photo's edge are left out on both sides, as when the set was made:
the reference often has them only in part, and a model may or may not find a cut
specimen. A prediction touching the edge, or matching such an organism, counts neither as
a hit nor as a false positive.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from bugcrop_train import masks, predictions

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from bugcrop_train.masks import Instance
    from bugcrop_train.predictions import Run

SCENARIOS = ("pinned", "drawer", "field", "trap", "lab", "other", "negative")
IOUS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)
MATCH_IOU = 0.5
EDGE = 2  # px from the photo's edge that count as touching it
BAND = 0.02  # boundary band, as a share of the organism's diagonal
KEEP = 0.1  # every candidate the library gives


@dataclass(frozen=True)
class Reference:
    file: str
    scenario: str
    width: int
    height: int
    instances: tuple[Instance, ...]


def read_reference(root: Path) -> list[Reference]:
    """Read the reviewed photos of a reference folder, in file name order.

    ``root`` holds ``images.jsonl`` (every photo, with its scenario and size) and
    ``labels/reference.jsonl`` (the reviewed masks of the photos kept in the set).
    """
    rows = [json.loads(line) for line in (root / "images.jsonl").read_text().splitlines()]
    photos = {r["id"]: r for r in rows if r["split"] == "reference"}
    references: list[Reference] = []
    for line in (root / "labels" / "reference.jsonl").read_text().splitlines():
        label = json.loads(line)
        photo = photos[label["id"]]
        found = tuple(
            masks.from_coco_counts(i["box"], i["counts"], float(i["score"]))
            for i in label["instances"]
        )
        name = str(photo["file"]).rsplit("/", 1)[-1]
        references.append(
            Reference(name, photo["scenario"], photo["width"], photo["height"], found)
        )
    return sorted(references, key=lambda r: r.file)


def predict(
    images: Path, work: Path, model_name: str, device: str = "auto", name: str = ""
) -> Path:
    """Run a model on every photo in ``images`` into ``work/predictions``; resumable."""
    files = sorted(p for p in images.iterdir() if p.is_file() and not p.name.startswith("."))
    label = name or f"bugcrop {model_name}"
    out = work / "predictions" / f"{label.replace(' ', '-')}.jsonl"
    return predictions.predict(files, out, model_name, device, name=label, keep=KEEP)


# --------------------------------------------------------------------------- #
# Scoring


def on_edge(instance: Instance, width: int, height: int) -> bool:
    x0, y0, x1, y1 = instance.box
    return x0 <= EDGE or y0 <= EDGE or x1 >= width - EDGE or y1 >= height - EDGE


def without_edge(
    found: Sequence[Instance], truth: Sequence[Instance], width: int, height: int
) -> tuple[list[Instance], list[Instance]]:
    """Leave out the organisms at the edge, and the predictions touching or matching them."""
    edge = [t for t in truth if on_edge(t, width, height)]
    inner = [t for t in truth if not on_edge(t, width, height)]
    kept = [p for p in found if not on_edge(p, width, height)]
    if edge and kept:
        ious = masks.iou_matrix(kept, edge)
        kept = [p for i, p in enumerate(kept) if ious[i].max() < MATCH_IOU]
    return kept, inner


def greedy(ious: NDArray[np.float64], order: Sequence[int], threshold: float) -> dict[int, int]:
    """COCO matching: predictions by decreasing score take the best free reference."""
    taken: set[int] = set()
    matches: dict[int, int] = {}
    for i in order:
        best, best_iou = -1, threshold
        for j in range(ious.shape[1]):
            if j not in taken and ious[i, j] >= best_iou:
                best, best_iou = j, float(ious[i, j])
        if best >= 0:
            taken.add(best)
            matches[i] = best
    return matches


def _band(mask: masks.Mask, width: int) -> masks.Mask:
    """Pixels of ``mask`` within ``width`` pixels of its outline (outside counts as empty)."""
    side = 2 * width + 1
    h, w = mask.shape
    padded = np.ones((h + 2 * width, w + 2 * width), dtype=np.int32)
    padded[width : width + h, width : width + w] = ~mask
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.int64)
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    window = (
        integral[side:, side:]
        - integral[:-side, side:]
        - integral[side:, :-side]
        + integral[:-side, :-side]
    )
    return mask & (window > 0)


def boundary_iou(a: Instance, b: Instance) -> float:
    """IoU of the bands along the outlines of ``a`` and ``b``, sized by ``b`` (the reference)."""
    width = max(1, round(BAND * math.hypot(b.box[2] - b.box[0], b.box[3] - b.box[1])))
    x0, y0 = min(a.box[0], b.box[0]), min(a.box[1], b.box[1])
    x1, y1 = max(a.box[2], b.box[2]), max(a.box[3], b.box[3])
    bands: list[masks.Mask] = []
    for i in (a, b):
        canvas = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        canvas[i.box[1] - y0 : i.box[3] - y0, i.box[0] - x0 : i.box[2] - x0] = i.mask
        bands.append(_band(canvas, width))
    union = int(np.count_nonzero(bands[0] | bands[1]))
    return int(np.count_nonzero(bands[0] & bands[1])) / union if union else 0.0


@dataclass
class Tally:
    """One run's results over the photos of one scenario (or of all)."""

    photos: int = 0
    truth: int = 0
    seconds: float = 0.0
    kept: int = 0  # predictions at or above the threshold
    hits: int = 0
    boundaries: list[float] = field(default_factory=list[float])
    ranked: list[list[tuple[float, bool]]] = field(default_factory=lambda: [[] for _ in IOUS])

    def add(
        self, found: Sequence[Instance], reference: Reference, seconds: float, threshold: float
    ) -> None:
        kept, truth = without_edge(found, reference.instances, reference.width, reference.height)
        self.photos += 1
        self.truth += len(truth)
        self.seconds += seconds
        ious = masks.iou_matrix(kept, truth)
        order = sorted(range(len(kept)), key=lambda i: -kept[i].score)
        for k, cut in enumerate(IOUS):
            matches = greedy(ious, order, float(cut))
            self.ranked[k] += [(kept[i].score, i in matches) for i in order]
        confident = [i for i in order if kept[i].score >= threshold]
        matches = greedy(ious, confident, MATCH_IOU)
        self.kept += len(confident)
        self.hits += len(matches)
        self.boundaries += [boundary_iou(kept[i], truth[j]) for i, j in matches.items()]

    def average_precision(self, k: int) -> float:
        if self.truth == 0:
            return math.nan
        ranked = sorted(self.ranked[k], key=lambda item: -item[0])
        if not ranked:
            return 0.0
        hits = np.array([hit for _, hit in ranked], dtype=np.float64)
        tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
        recall = tp / self.truth
        precision = tp / np.maximum(tp + fp, 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        index = np.searchsorted(recall, RECALL_POINTS, side="left")
        sampled = np.where(index < envelope.size, envelope[np.minimum(index, envelope.size - 1)], 0)
        return float(sampled.mean())

    def metrics(self) -> dict[str, float]:
        aps = [self.average_precision(k) for k in range(len(IOUS))]
        nan = math.nan
        return {
            "photos": self.photos,
            "organisms": self.truth,
            "AP": float(np.mean(aps)),
            "AP50": aps[0],
            "recall": self.hits / self.truth if self.truth else nan,
            "precision": self.hits / self.kept if self.kept else nan,
            "boundary IoU": float(np.mean(self.boundaries)) if self.boundaries else nan,
            "FP/photo": (self.kept - self.hits) / self.photos if self.photos else nan,
            "s/photo": self.seconds / self.photos if self.photos else nan,
        }


def tally(run: Run, references: Sequence[Reference]) -> dict[str, dict[str, float]]:
    """Per scenario metrics of ``run``, plus ``all``, over the photos it has predictions for."""
    tallies: dict[str, Tally] = defaultdict(Tally)
    for r in references:
        if r.file not in run.found:
            continue
        for group in (r.scenario, "all"):
            tallies[group].add(run.found[r.file], r, run.seconds[r.file], run.threshold)
    order = [*SCENARIOS, "all"]
    return {g: tallies[g].metrics() for g in order if g in tallies}


PERCENT = ("AP", "AP50", "recall", "precision", "boundary IoU")


def _cell(key: str, value: float) -> str:
    if math.isnan(value):
        return "—"
    if key in PERCENT:
        return f"{100 * value:.1f}"
    if key in ("photos", "organisms"):
        return str(int(value))
    return f"{value:.2f}"


def report(runs: Sequence[Run], tables: Sequence[dict[str, dict[str, float]]]) -> str:
    """Return a markdown report: AP per scenario for every run, then each run in detail."""
    lines = [
        "# Development set",
        "",
        "Reviewed photos with tight masks. AP over every organism kept (scores down to 0.1); "
        "recall, precision, boundary IoU and false positives at the threshold, pairing at mask "
        "IoU >= 0.5. Organisms touching the edge are left out. Seconds per photo on the "
        "machine that ran the model.",
        "",
        "## AP per scenario",
        "",
        "| scenario | " + " | ".join(r.name for r in runs) + " |",
        "|" + "---|" * (len(runs) + 1),
    ]
    groups = [g for g in (*SCENARIOS, "all") if any(g in t for t in tables)]
    for g in groups:
        cells = [_cell("AP", t[g]["AP"]) if g in t else "" for t in tables]
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    for run, table in zip(runs, tables, strict=True):
        keys = list(next(iter(table.values())))
        lines += [
            "",
            f"## {run.name} (threshold {run.threshold}, {run.device})",
            "",
            "| scenario | " + " | ".join(keys) + " |",
            "|" + "---|" * (len(keys) + 1),
        ]
        for g, row in table.items():
            lines.append(f"| {g} | " + " | ".join(_cell(k, row[k]) for k in keys) + " |")
    return "\n".join(lines) + "\n"


def score(reference: Path, work: Path) -> str:
    """Score every predictions file in ``work/predictions``; write the report and numbers."""
    references = read_reference(reference)
    files = {r.file for r in references}
    runs = [predictions.read(p, files) for p in sorted((work / "predictions").glob("*.jsonl"))]
    tables = [tally(run, references) for run in runs]
    text = report(runs, tables)
    (work / "report.md").write_text(text)
    numbers = {run.name: table for run, table in zip(runs, tables, strict=True)}
    (work / "metrics.json").write_text(json.dumps(numbers, indent=1))
    return text
