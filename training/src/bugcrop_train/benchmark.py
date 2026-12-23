"""bugcrop against flatbug, on flatbug's own validation images and annotations.

flatbug (Svenning et al. 2026, *Methods in Ecology and Evolution*,
doi:10.1111/2041-210x.70249) finds and outlines arthropods with YOLOv8 models of four
sizes. Its authors annotated 23 public datasets by hand (CC BY 4.0,
doi:10.5281/zenodo.14761447) and set aside a fixed validation split, 978 images chosen by
the MD5 of each file, that their published models never trained on. Those images and
annotations are the benchmark here: masks drawn by people, from sources bugcrop never
trained on, scored the way the flatbug paper scores its own models.

Scoring follows the paper's published statistics (``flatbug_recompute_statistics.R`` in
its repository):

* **F1, precision and recall** at each model's own default threshold (bugcrop 0.5,
  flatbug 0.2). Predictions and annotations are paired by mutual best mask IoU above 0.2
  (flatbug's ``match_geoms``); afterwards every pair, miss and false positive whose object
  is under 32 px (square root of its area: the annotation's, or the prediction's for a
  false positive) is left out.
* **AP50 and AP50-95** of masks and of boxes, COCO style, over every prediction a model
  gives. Annotations under 32 px are ignored: a prediction matching one counts neither
  way, and an unmatched prediction under 32 px is dropped.

Numbers are given per source dataset, since each is a different setting (sticky cards,
light traps, scanners, field photos...), and over all of them: pooled over every object,
and as the plain mean of the sources, so that the densest cards do not decide alone.

The steps are ``fetch`` (images and annotations), ``predict`` (bugcrop; flatbug runs from
``training/scripts/flatbug_predict.py`` in its own environment), ``copies`` (images of
bugcrop's training data that are also in the benchmark) and ``score``.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from bugcrop_train import images, masks, net
from bugcrop_train.masks import Instance

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    import bugcrop

REPOSITORY = "https://anon.erda.au.dk/share_redirect/Bb0CR1FHG6/"
TRUTH = "fb_yolo/insects/labels/val/instances_default.json"
TRUTH_SHA256 = "22ae147636c7d98da023e7222e7f54398bc5d3fccaa8d47fb3363b50758c392a"
IMAGES = "fb_yolo/insects/images/val/"
MAX_BYTES = 200 * 2**20

MIN_SIDE = 32.0  # px, square root of the area
MATCH_IOU = 0.2  # flatbug's matching threshold (strictly above)
IOUS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)
BUGCROP_THRESHOLD = 0.5  # the library's default in Candidates.filter
BUGCROP_FLOOR = 0.1  # every candidate the library gives


def source_of(file_name: str) -> str:
    """Return the dataset an image comes from: its name up to the first underscore."""
    return file_name.split("_", 1)[0].removeprefix("01-partial-")


@dataclass(frozen=True)
class Reference:
    file: str
    width: int
    height: int
    instances: tuple[Instance, ...]


def read_truth(path: Path) -> list[Reference]:
    """Read the annotated images, in file name order."""
    coco = json.loads(path.read_text())
    by_image: dict[int, list[Instance]] = defaultdict(list)
    sizes = {i["id"]: (i["width"], i["height"]) for i in coco["images"]}
    for a in coco["annotations"]:
        width, height = sizes[a["image_id"]]
        instance = masks.from_polygons(a["segmentation"], width, height)
        if instance is not None:
            by_image[a["image_id"]].append(instance)
    references = [
        Reference(i["file_name"], i["width"], i["height"], tuple(by_image[i["id"]]))
        for i in coco["images"]
    ]
    return sorted(references, key=lambda r: r.file)


# --------------------------------------------------------------------------- #
# Fetch


def fetch(work: Path, download: Callable[[str], bytes] | None = None, workers: int = 8) -> None:
    """Download the annotations and the images into ``work``, skipping what is there.

    Images with an EXIF rotation are stored rotated, as the annotations expect.
    """

    def large(url: str) -> bytes:
        return net.fetch(url, limit=MAX_BYTES)

    get = download or large
    truth = work / "truth.json"
    if not truth.exists():
        data = get(REPOSITORY + TRUTH)
        digest = hashlib.sha256(data).hexdigest()
        if digest != TRUTH_SHA256:
            raise ValueError(f"the annotations changed (sha256 {digest}); check the source")
        work.mkdir(parents=True, exist_ok=True)
        truth.write_bytes(data)
    coco = json.loads(truth.read_text())
    folder = work / "images"
    folder.mkdir(parents=True, exist_ok=True)

    def one(image: dict[str, Any]) -> str:
        path = folder / image["file_name"]
        if path.exists():
            return ""
        url = REPOSITORY + urllib.parse.quote(IMAGES + image["file_name"])
        checked = images.check(get(url))
        if (checked.width, checked.height) != (image["width"], image["height"]):
            found = f"{checked.width}x{checked.height}"
            return f"{image['file_name']}: {found}, annotated as {image['width']}x{image['height']}"
        path.write_bytes(checked.data)
        return ""

    with ThreadPoolExecutor(workers) as pool:
        problems = [p for p in pool.map(one, coco["images"]) if p]
    if problems:
        raise ValueError("images that do not match their annotations:\n" + "\n".join(problems))


# --------------------------------------------------------------------------- #
# Predictions files: a header line, then one line per image.


@dataclass
class Run:
    name: str
    threshold: float  # the model's default: where F1 is measured
    device: str
    seconds: dict[str, float] = field(default_factory=dict[str, float])
    found: dict[str, list[Instance]] = field(default_factory=dict[str, list[Instance]])


def _instance(data: dict[str, Any], width: int, height: int) -> Instance | None:
    if "runs" in data:
        return masks.from_json(data)
    return masks.from_polygons(data["polygons"], width, height, float(data["score"]))


def read_run(path: Path, references: Sequence[Reference]) -> Run:
    sizes = {r.file: (r.width, r.height) for r in references}
    with path.open() as lines:
        header = json.loads(next(lines))
        run = Run(header["model"], float(header["threshold"]), header["device"])
        for line in lines:
            row = json.loads(line)
            if row["file"] not in sizes:  # an image left out of the benchmark
                continue
            width, height = sizes[row["file"]]
            found = (_instance(i, width, height) for i in row["instances"])
            run.found[row["file"]] = [i for i in found if i is not None]
            run.seconds[row["file"]] = float(row["seconds"])
    return run


def _box(b: bugcrop.BBox) -> masks.Box:
    return (b.x0, b.y0, b.x1, b.y1)


def predict(work: Path, model_name: str, device: str = "auto") -> Path:
    """Run a bugcrop model on every image, as the library does by default; resumable.

    Every candidate the library gives is kept (scores down to 0.1) for the AP; F1 is taken
    at the library's default threshold. The time is the whole pipeline (reading, finding,
    refining) on this machine.

    Some benchmark images are scans of over 100 megapixels, which Pillow refuses by default
    as a guard against decompression bombs; the benchmark's images are trusted, so the
    guard is lifted here.
    """
    import bugcrop  # only this step needs the library and its model

    Image.MAX_IMAGE_PIXELS = None
    references = read_truth(work / "truth.json")
    model = bugcrop.load(model_name, device=device)
    out = work / "predictions" / f"bugcrop-{model_name}.jsonl"
    done: set[str] = set()
    if out.exists():
        done = {json.loads(line)["file"] for line in out.read_text().splitlines()[1:]}
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        header = {"model": f"bugcrop {model_name}", "threshold": BUGCROP_THRESHOLD}
        device = "cpu" if model.device is bugcrop.Device.AUTO else model.device.value
        out.write_text(json.dumps({**header, "device": device}) + "\n")
    with out.open("a") as file:
        for n, reference in enumerate(references, 1):
            if reference.file in done:
                continue
            start = time.perf_counter()
            photo = model.detect(work / "images" / reference.file)
            kept = photo.candidates.filter(BUGCROP_FLOOR)
            seconds = time.perf_counter() - start
            found = [masks.to_json(Instance(_box(o.bbox), o.mask, o.score)) for o in kept]
            row = {"file": reference.file, "seconds": round(seconds, 3), "instances": found}
            file.write(json.dumps(row) + "\n")
            file.flush()
            print(f"[predict] {n}/{len(references)} {reference.file} {seconds:.1f}s", flush=True)
    return out


# --------------------------------------------------------------------------- #
# Copies of bugcrop's training images


def copies(
    work: Path,
    manifest: Iterable[dict[str, Any]],
    download: Callable[[str], bytes] | None = None,
    workers: int = 8,
) -> list[tuple[str, str]]:
    """Pairs (benchmark image, training image id) that are the same photo.

    ``manifest`` lists a model's images (``images.jsonl`` rows); only its training rows
    count. Training images are downloaded once to fingerprint them, and not kept.
    """
    get = download or net.fetch
    cache = work / "cache" / "training-fingerprints.txt"
    known: dict[str, images.Fingerprint] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            name, _, text = line.partition(" ")
            known[name] = images.Fingerprint.from_text(text)
    rows = [r for r in manifest if r.get("split") == "train" and r["id"] not in known]
    urls = [r for r in rows if str(r.get("url", "")).startswith("https://")]

    def one(row: dict[str, Any]) -> tuple[str, images.Fingerprint | None]:
        try:
            return row["id"], images.check(get(row["url"])).fingerprint
        except (OSError, ValueError):
            return row["id"], None

    cache.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, cache.open("a") as file:
        for name, found in pool.map(one, urls):
            if found is not None:
                known[name] = found
                file.write(f"{name} {found.to_text()}\n")
    skipped = len(rows) - len(urls)
    missing = sum(1 for r in urls if r["id"] not in known)
    print(f"[copies] {len(known)} training images; {skipped} without a URL, {missing} unreadable")

    pairs: list[tuple[str, str]] = []
    for path in sorted((work / "images").iterdir()):
        with Image.open(path) as image:
            mark = images.fingerprint(image)
        pairs += [(path.name, n) for n, f in known.items() if images.same_photo(mark, f)]
    return pairs


# --------------------------------------------------------------------------- #
# Scoring


def match(ious: NDArray[np.float64], threshold: float = MATCH_IOU) -> dict[int, int]:
    """Pair references (rows) and predictions (columns) by mutual best IoU, as flatbug does.

    References are visited from the least to the most covered; each takes, among the
    predictions above ``threshold`` for which it is the best reference, the one it overlaps
    most (flatbug's ``match_geoms``). Returns {reference index: prediction index}.
    """
    iou = ious.copy()
    matches: dict[int, int] = {}
    if iou.size == 0:
        return matches
    for focus in np.argsort(iou.max(axis=1), kind="stable"):
        above = int(np.sum(iou[focus] > threshold))
        best = np.argsort(-iou[focus], kind="stable")[:above]
        best = best[iou[:, best].argmax(axis=0) == focus]
        if best.size and iou[focus, best[0]] > threshold:
            matches[int(focus)] = int(best[0])
            iou[:, best[0]] = 0
    return matches


def greedy(ious: NDArray[np.float64], threshold: float, ignored: NDArray[np.bool_]) -> list[int]:
    """COCO matching over predictions sorted by score (rows): +1 hit, 0 ignored, -1 miss.

    Each prediction takes the best free reference at ``threshold`` or above, preferring
    references that are not ignored.
    """
    taken = np.zeros(ious.shape[1], dtype=bool)
    outcome: list[int] = []
    for i in range(ious.shape[0]):
        best, best_iou, best_ignored = -1, threshold, True
        for j in range(ious.shape[1]):
            if taken[j] or ious[i, j] < threshold:
                continue
            if (best_ignored and not ignored[j]) or (
                ignored[j] == best_ignored and ious[i, j] >= best_iou
            ):
                best, best_iou, best_ignored = j, float(ious[i, j]), bool(ignored[j])
        if best < 0:
            outcome.append(-1)
        else:
            taken[best] = True
            outcome.append(0 if best_ignored else 1)
    return outcome


@dataclass
class Tally:
    """One model's results over the images of one source (or of all)."""

    images: int = 0
    seconds: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    truth: int = 0  # references at or above the minimum size, for the AP
    # (score, outcome) per prediction, per IoU threshold, for masks and for boxes
    ranked: dict[str, list[list[tuple[float, int]]]] = field(
        default_factory=lambda: {"mask": [[] for _ in IOUS], "box": [[] for _ in IOUS]}
    )

    def add(self, found: list[Instance], truth: Sequence[Instance], threshold: float) -> None:
        self.images += 1
        big = np.array([t.side >= MIN_SIDE for t in truth], dtype=bool)
        self.truth += int(big.sum())
        order = sorted(range(len(found)), key=lambda i: -found[i].score)
        ranked = [found[i] for i in order]
        mask_ious = masks.iou_matrix(ranked, truth)
        box_ious = masks.iou_matrix(ranked, truth, boxes=True)
        for kind, ious in (("mask", mask_ious), ("box", box_ious)):
            for k, cut in enumerate(IOUS):
                outcome = greedy(ious, float(cut), ~big)
                self.ranked[kind][k] += [
                    (p.score, o)
                    for p, o in zip(ranked, outcome, strict=True)
                    if o != 0 and (o == 1 or p.side >= MIN_SIDE)
                ]
        confident = [i for i, p in enumerate(ranked) if p.score >= threshold]
        pairs = match(mask_ious[confident].T, MATCH_IOU)
        paired = set(pairs.values())
        for j, t in enumerate(truth):
            if t.side >= MIN_SIDE:
                if j in pairs:
                    self.tp += 1
                else:
                    self.fn += 1
        self.fp += sum(
            1 for c, i in enumerate(confident) if c not in paired and ranked[i].side >= MIN_SIDE
        )

    def merge(self, other: Tally) -> None:
        self.images += other.images
        self.seconds += other.seconds
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.truth += other.truth
        for kind, lists in other.ranked.items():
            for k, items in enumerate(lists):
                self.ranked[kind][k] += items

    def average_precision(self, kind: str, k: int) -> float:
        ranked = sorted(self.ranked[kind][k], key=lambda item: -item[0])
        if self.truth == 0:
            return float("nan")
        if not ranked:
            return 0.0
        hits = np.array([o == 1 for _, o in ranked], dtype=np.float64)
        tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
        recall = tp / self.truth
        precision = tp / np.maximum(tp + fp, 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        index = np.searchsorted(recall, RECALL_POINTS, side="left")
        sampled = np.where(index < envelope.size, envelope[np.minimum(index, envelope.size - 1)], 0)
        return float(sampled.mean())

    def metrics(self) -> dict[str, float]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out = {"F1": f1, "precision": precision, "recall": recall}
        for kind in ("mask", "box"):
            aps = [self.average_precision(kind, k) for k in range(len(IOUS))]
            out[f"{kind} AP50"] = aps[0]
            out[f"{kind} AP50-95"] = float(np.mean(aps))
        out["s/image"] = self.seconds / self.images if self.images else float("nan")
        return out


def tally(run: Run, references: Sequence[Reference]) -> dict[str, Tally]:
    """Per source, the model's tally on the images it has predictions for."""
    by_source: dict[str, Tally] = defaultdict(Tally)
    for reference in references:
        if reference.file not in run.found:
            continue
        t = by_source[source_of(reference.file)]
        t.add(run.found[reference.file], reference.instances, run.threshold)
        t.seconds += run.seconds[reference.file]
    return dict(by_source)


def summary(sources: dict[str, Tally]) -> dict[str, dict[str, float]]:
    """Per source metrics, plus ``all`` (pooled objects) and ``mean`` (of the sources)."""
    table = {name: t.metrics() for name, t in sorted(sources.items(), key=lambda s: s[0].lower())}
    pooled = Tally()
    for t in sources.values():
        pooled.merge(t)
    names = list(table)
    table["all"] = pooled.metrics()
    table["mean"] = {key: float(np.nanmean([table[n][key] for n in names])) for key in table["all"]}
    table["mean"]["s/image"] = table["all"]["s/image"]
    return table


def report(
    runs: Sequence[Run], tables: Sequence[dict[str, dict[str, float]]], excluded: int
) -> str:
    """Return a markdown report: the overview, then each metric per source."""
    keys = ["F1", "precision", "recall", "mask AP50", "mask AP50-95", "box AP50", "box AP50-95"]
    lines = [
        "# bugcrop against flatbug",
        "",
        "flatbug's validation split (978 images, 23 sources, masks drawn by people), scored "
        "as the flatbug paper scores its models. F1, precision and recall at each model's "
        "default threshold, objects paired at mask IoU > 0.2; AP of masks and boxes over every "
        "prediction. Objects under 32 px (square root of the area) are left out. Numbers in %.",
        "",
    ]
    if excluded:
        lines += [f"{excluded} images that are also in bugcrop's training data are left out.", ""]
    head = "| model | threshold | device | " + " | ".join(keys) + " | s/image |"
    lines += ["## Overview", "", head]
    lines.append("|" + "---|" * (len(keys) + 4))
    for run, table in zip(runs, tables, strict=True):
        for row in ("all", "mean"):
            label = f"{run.name} ({'all objects' if row == 'all' else 'mean of sources'})"
            values = " | ".join(f"{100 * table[row][k]:.1f}" for k in keys)
            seconds = table[row]["s/image"]
            lines.append(f"| {label} | {run.threshold} | {run.device} | {values} | {seconds:.2f} |")
    sources = [s for s in tables[0] if s not in ("all", "mean")]
    for key in ("F1", "mask AP50-95", "box AP50-95", "precision", "recall"):
        head = "| source | " + " | ".join(r.name for r in runs) + " |"
        lines += ["", f"## {key} per source", "", head]
        lines.append("|" + "---|" * (len(runs) + 1))
        for s in [*sources, "mean"]:
            values = " | ".join(f"{100 * t[s][key]:.1f}" if s in t else "" for t in tables)
            lines.append(f"| {s} | {values} |")
    return "\n".join(lines) + "\n"


def score(work: Path, excluded: Iterable[str] = ()) -> str:
    """Score every predictions file in ``work/predictions`` and write ``work/report.md``."""
    skip = set(excluded)
    references = [r for r in read_truth(work / "truth.json") if r.file not in skip]
    runs = [read_run(p, references) for p in sorted((work / "predictions").glob("*.jsonl"))]
    tables = [summary(tally(run, references)) for run in runs]
    text = report(runs, tables, len(skip))
    (work / "report.md").write_text(text)
    (work / "metrics.json").write_text(
        json.dumps({run.name: table for run, table in zip(runs, tables, strict=True)}, indent=1)
    )
    return text
