"""Score every variant against the reviewed reference set, scenario by scenario.

Metrics (SPEC §10.4), all on masks:

* **AP** (COCO style, IoU 0.50:0.95) and **AP50**: ranking quality over all scores.
* **Recall** and **precision** at the default threshold (0.5) with IoU >= 0.5.
* **Mask IoU** of the matched organisms: how well the area is covered.
* **Boundary IoU** of the matched organisms: how faithful the outline is (legs,
  antennae, wings), with a band of 2% of the organism's diagonal.
* **False positives per image**, which on the ``negative`` scenario is the key number.
* **Time per image** on the machine running the evaluation.

Organisms that touch the image edge are left out, on both sides: the reference often has
them only in part (a specimen cut by the photo), and the library can skip them. A
prediction touching the edge, or matching such an organism, counts neither as a hit nor
as a false positive.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from bugcrop_train.pilot import instances as inst
from bugcrop_train.pilot.collect import Record, read_records
from bugcrop_train.pilot.render import overlay
from bugcrop_train.pilot.teacher import read_labels

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from bugcrop_train.pilot.instances import Instance
    from bugcrop_train.pilot.predict import Model

THRESHOLD = 0.5
IOUS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)
SCENARIOS = ("pinned", "drawer", "field", "trap", "lab", "other", "negative")


def iou_matrix(pred: list[Instance], gt: list[Instance]) -> NDArray[np.float64]:
    matrix = np.zeros((len(pred), len(gt)))
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            matrix[i, j] = inst.mask_iou(p, g)
    return matrix


def greedy(ious: NDArray[np.float64], order: list[int], threshold: float) -> dict[int, int]:
    """COCO matching: predictions by decreasing score take the best free ground truth."""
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


@dataclass
class Tally:
    """Accumulates one variant's results over the images of one scenario."""

    images: int = 0
    gt: int = 0
    seconds: float = 0.0
    # (score, true positive) per prediction, for each IoU threshold of the AP.
    ranked: list[list[tuple[float, bool]]] = field(default_factory=lambda: [[] for _ in IOUS])
    kept: int = 0
    hits: int = 0
    mask_ious: list[float] = field(default_factory=list[float])
    boundary_ious: list[float] = field(default_factory=list[float])

    def add(
        self,
        pred: list[Instance],
        gt: list[Instance],
        seconds: float,
        size: tuple[int, int] | None = None,
    ) -> None:
        """Score one image; with its ``size``, organisms at the image edge are left out."""
        if size is not None:
            pred, gt = without_border(pred, gt, *size)
        self.images += 1
        self.gt += len(gt)
        self.seconds += seconds
        ious = iou_matrix(pred, gt)
        order = sorted(range(len(pred)), key=lambda i: -pred[i].score)
        for k, threshold in enumerate(IOUS):
            matches = greedy(ious, order, float(threshold))
            self.ranked[k] += [(pred[i].score, i in matches) for i in order]
        confident = [i for i in order if pred[i].score >= THRESHOLD]
        matches = greedy(ious, confident, 0.5)
        self.kept += len(confident)
        self.hits += len(matches)
        for i, j in matches.items():
            self.mask_ious.append(float(ious[i, j]))
            width = inst.boundary_width(gt[j].box)
            self.boundary_ious.append(inst.boundary_iou(pred[i], gt[j], width))

    def average_precision(self, k: int) -> float | None:
        if self.gt == 0:
            return None
        ranked = sorted(self.ranked[k], key=lambda item: -item[0])
        tp = np.cumsum([hit for _, hit in ranked], dtype=np.float64)
        fp = np.cumsum([not hit for _, hit in ranked], dtype=np.float64)
        if tp.size == 0:
            return 0.0
        recall = tp / self.gt
        precision = tp / np.maximum(tp + fp, 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        index = np.searchsorted(recall, RECALL_POINTS, side="left")
        sampled = np.where(index < envelope.size, envelope[np.minimum(index, envelope.size - 1)], 0)
        return float(sampled.mean())

    def row(self) -> dict[str, float | int | None]:
        aps = [self.average_precision(k) for k in range(len(IOUS))]
        valid = [a for a in aps if a is not None]
        return {
            "images": self.images,
            "organisms": self.gt,
            "AP": round(100 * sum(valid) / len(valid), 1) if valid else None,
            "AP50": round(100 * aps[0], 1) if aps[0] is not None else None,
            "recall": round(100 * self.hits / self.gt, 1) if self.gt else None,
            "precision": round(100 * self.hits / self.kept, 1) if self.kept else None,
            "mask IoU": round(100 * float(np.mean(self.mask_ious)), 1) if self.mask_ious else None,
            "boundary IoU": round(100 * float(np.mean(self.boundary_ious)), 1)
            if self.boundary_ious
            else None,
            "FP/image": round((self.kept - self.hits) / self.images, 2) if self.images else None,
            "ms/image": round(1000 * self.seconds / self.images) if self.images else None,
        }


def without_border(
    pred: list[Instance], gt: list[Instance], width: int, height: int
) -> tuple[list[Instance], list[Instance]]:
    """Drop the organisms at the image edge, and the predictions touching or matching them."""
    edge = [g for g in gt if inst.on_border(g, width, height)]
    inner = [g for g in gt if not inst.on_border(g, width, height)]
    pred = [p for p in pred if not inst.on_border(p, width, height)]
    if edge and pred:
        ious = iou_matrix(pred, edge)
        pred = [p for i, p in enumerate(pred) if ious[i].max() < 0.5]
    return pred, inner


FROZEN = "reference.jsonl"


def reference(root: Path) -> tuple[list[Record], dict[str, list[Instance]], dict[str, int]]:
    """Return the reference records and their reviewed teacher labels.

    Images the reviewer excluded are dropped; instances marked wrong are removed. Once
    :func:`freeze` has run, ``labels/reference.jsonl`` holds that result, so relabeling the
    images later never disturbs the review. Without a review the raw teacher labels are used
    (and the report says so).
    """
    review_path = root / "review.json"
    review: dict[str, Any] = (
        json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    )
    frozen = root / "labels" / FROZEN
    labels = read_labels(frozen if frozen.exists() else root / "labels" / "teacher.jsonl")
    records = [r for r in read_records(root) if r.split == "reference"]
    kept: list[Record] = []
    truth: dict[str, list[Instance]] = {}
    status = {"reviewed": 0, "excluded": 0, "unreviewed": 0}
    for record in records:
        decision = review.get(record.id)
        if decision is None:
            status["unreviewed"] += 1
        elif decision["status"] == "exclude":
            status["excluded"] += 1
        else:
            status["reviewed"] += 1
        if record.id not in labels or (decision and decision["status"] == "exclude"):
            continue
        wrong: set[int] = set()
        if decision and not frozen.exists():
            wrong = {int(i) for i in decision.get("wrong", [])}
        truth[record.id] = [o for i, o in enumerate(labels[record.id]) if i not in wrong]
        kept.append(record)
    return kept, truth, status


def freeze(root: Path) -> dict[str, int]:
    """Write the reviewed reference to ``labels/reference.jsonl``, apart from the teacher's."""
    records, truth, status = reference(root)
    if status["unreviewed"]:
        raise SystemExit(f"{status['unreviewed']} reference images are not reviewed yet")
    lines = [
        json.dumps({"id": r.id, "instances": [inst.to_json(o) for o in truth[r.id]]})
        for r in records
    ]
    (root / "labels" / FROZEN).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


def _table(rows: dict[str, dict[str, float | int | None]], key: str) -> list[str]:
    columns = list(next(iter(rows.values())).keys())
    lines = [f"| {key} | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name, row in rows.items():
        cells = ["—" if row[c] is None else str(row[c]) for c in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def evaluate(root: Path, provider: str = "auto", examples: int = 3) -> str:
    """Run every variant on the reference set and write ``root/report.md``."""
    from bugcrop_train.pilot.predict import VARIANTS, Model

    records, truth, status = reference(root)
    probes = {
        f"sam3@{p.stem.removeprefix('probe')}": read_labels(p)
        for p in sorted((root / "labels").glob("probe*.jsonl"))
        if "-" not in p.stem
    }
    probe_seconds = _seconds(root)
    models = sorted((root / "model").glob("*.onnx"))
    if not models:
        raise FileNotFoundError(f"no ONNX model in {root / 'model'}")
    model = Model(models[0], provider)
    names = [*(f"nano/{v}" for v in VARIANTS), *probes]
    tallies = {(n, s): Tally() for n in names for s in (*SCENARIOS, "all")}
    worst: dict[str, list[tuple[float, Record]]] = {s: [] for s in SCENARIOS}
    examples_dir = root / "examples"
    examples_dir.mkdir(exist_ok=True)

    for count, record in enumerate(records, 1):
        with Image.open(root / record.file) as source:
            image = source.convert("RGB")
        gt = truth[record.id]
        results = {f"nano/{k}": (v.instances, v.seconds) for k, v in model.variants(image).items()}
        for name, labels in probes.items():
            results[name] = (
                labels.get(record.id, []),
                probe_seconds.get(name, {}).get(record.id, 0.0),
            )
        for name, (pred, seconds) in results.items():
            for scenario in (record.scenario, "all"):
                tallies[name, scenario].add(pred, gt, seconds, image.size)
        best, inner = without_border(results[f"nano/{VARIANTS[-1]}"][0], gt, *image.size)
        worst[record.scenario].append((_score(best, inner), record))
        if count % 20 == 0:
            print(f"[eval] {count}/{len(records)} images", flush=True)

    for scored in worst.values():
        for _, record in sorted(scored, key=lambda item: item[0])[:examples]:
            _example(root, record, truth[record.id], model, examples_dir)

    report = _report(root, names, tallies, status, models[0].name)
    (root / "report.md").write_text(report, encoding="utf-8")
    return report


def _score(pred: list[Instance], gt: list[Instance]) -> float:
    """Per-image F1 at the default threshold, to pick the worst examples."""
    confident = [p for p in pred if p.score >= THRESHOLD]
    if not gt and not confident:
        return 1.0
    ious = iou_matrix(confident, gt)
    hits = len(greedy(ious, list(range(len(confident))), 0.5))
    return 2 * hits / (len(confident) + len(gt))


def _example(root: Path, record: Record, gt: list[Instance], model: Model, out: Path) -> None:
    with Image.open(root / record.file) as source:
        image = source.convert("RGB")
    pred = [p for p in model.variants(image)["refined"].instances if p.score >= THRESHOLD]
    left = overlay(image, gt, numbers=False)
    right = overlay(image, pred, numbers=False)
    canvas = Image.new("RGB", (image.width * 2 + 10, image.height), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (image.width + 10, 0))
    canvas.thumbnail((2400, 1200))
    canvas.save(out / f"{record.scenario}-{record.id}.jpg", quality=85)


def _seconds(root: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for path in sorted((root / "labels").glob("probe*.jsonl")):
        if "-" in path.stem:
            continue
        name = f"sam3@{path.stem.removeprefix('probe')}"
        out[name] = {
            json.loads(line)["id"]: float(json.loads(line)["seconds"])
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        }
    return out


def _report(
    root: Path,
    names: list[str],
    tallies: dict[tuple[str, str], Tally],
    status: dict[str, int],
    model_name: str,
) -> str:
    lines = [
        "# Pilot report",
        "",
        f"Model: `{model_name}`. Reference images: {status['reviewed']} reviewed, "
        f"{status['unreviewed']} unreviewed, {status['excluded']} excluded by the reviewer.",
        "",
        "Ground truth is SAM 3 at full resolution after review, so SAM 3 itself would score "
        "about 100 here; `sam3@312` and `sam3@504` are SAM 3 on the image squashed to those "
        "sides (their times are GPU times from the labeling run). Nano times are from this "
        "machine and include the passes each variant builds on. Organisms touching the image "
        "edge are left out of every number.",
        "",
        "## All scenarios",
        "",
        *_table({n: tallies[n, "all"].row() for n in names}, "variant"),
    ]
    for scenario in SCENARIOS:
        if tallies[names[0], scenario].images == 0:
            continue
        lines += [
            "",
            f"## {scenario}",
            "",
            *_table({n: tallies[n, scenario].row() for n in names}, "variant"),
        ]
    train = sorted((root / "model").glob("*.json"))
    if train:
        lines += [
            "",
            "## Training",
            "",
            "```json",
            train[0].read_text(encoding="utf-8").strip(),
            "```",
        ]
    teacher = root / "labels" / "summary.json"
    if teacher.exists():
        lines += [
            "",
            "## Teacher (SAM 3)",
            "",
            "```json",
            teacher.read_text(encoding="utf-8").strip(),
            "```",
        ]
    lines += [
        "",
        "Examples in `examples/`: the worst images of each scenario for `nano/refined`, "
        "reference on the left, prediction on the right.",
        "",
    ]
    return "\n".join(lines)
