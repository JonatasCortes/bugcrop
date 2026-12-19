"""SAM 3 as the teacher: text prompts in, merged organism masks out.

For each image (or tile) the vision encoder runs once and every prompt reuses its features;
the text features are computed once per prompt for the whole run. Organism masks from all
positive prompts are merged by mask NMS, then the masks of the subtractive prompts (pins,
labels, scale bars, color charts) are removed from them.

Images whose long side exceeds ``TILE_ABOVE`` are also labeled tile by tile, since SAM 3
sees every input at about 1008 px and returns at most 200 objects per prompt: in a whole
drawer it misses the small specimens. Tiles of ``TILE`` px reach SAM 3 enlarged about twice
and hold few enough specimens; they use ``TILE_PROMPTS``, the prompts of dense scenes,
which keeps the many tile passes affordable.

For the reference images the *resolution probe* runs too: the image is squashed to the
Nano's 312 px (and to 504 px, the Large's input), then given to SAM 3. If even SAM 3 misses
organisms at 312 px, no Nano can find them without tiles.
"""

from __future__ import annotations

import gzip
import json
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from bugcrop_train import env
from bugcrop_train.pilot import instances as inst
from bugcrop_train.pilot import rules
from bugcrop_train.pilot.collect import Record, read_records
from bugcrop_train.pilot.rules import RAW_THRESHOLD, SUBTRACTIVE, Detection

if TYPE_CHECKING:
    from pathlib import Path

    from bugcrop_train.pilot.instances import Instance

CHECKPOINT = "facebook/sam3"
# SAM 3 scores "insect" low on insects of unusual shape (0.23 and 0.43 on two damselflies,
# 0.8-1.0 on a moth or a beetle), so the common orders and body plans get their own names.
POSITIVE = (
    "insect",
    "beetle",
    "butterfly",
    "moth",
    "fly",
    "mosquito",
    "crane fly",
    "bee",
    "wasp",
    "ant",
    "dragonfly",
    "damselfly",
    "grasshopper",
    "mantis",
    "stick insect",
    "cockroach",
    "cicada",
    "aphid",
    "caterpillar",
    "larva",
    "pupa",
    "spider",
    "harvestman",
    "scorpion",
    "mite",
    "tick",
    "centipede",
    "millipede",
    "woodlouse",
    "crab",
    "shrimp",
    "crayfish",
    "snail",
    "slug",
    "snail shell",
    "earthworm",
    "leech",
    "flatworm",
)
TILE_PROMPTS = ("insect", "beetle", "moth", "larva", "spider", "mite", "snail shell", *SUBTRACTIVE)
TILE = 504
TILE_ABOVE = 1400
PROBES = (312, 504)


class Teacher:
    def __init__(self, device: str) -> None:
        import torch
        import transformers

        self.device = device
        self.dtype: Any = torch.float16 if device == "cuda" else torch.float32
        processor_class: Any = transformers.Sam3Processor
        model_class: Any = transformers.Sam3Model
        self.processor: Any = processor_class.from_pretrained(CHECKPOINT)
        self.model: Any = (
            model_class.from_pretrained(CHECKPOINT, dtype=self.dtype).to(device).eval()
        )
        # Precomputed text features save a text-encoder pass per prompt and image. The
        # documentation and the code of transformers disagree on their form, so the first
        # failure switches to passing the tokens instead.
        self.shared_text = True
        self.texts: list[tuple[str, Any, Any]] = []
        with torch.inference_mode():
            for prompt in POSITIVE + SUBTRACTIVE:
                tokens = self.processor(text=prompt, return_tensors="pt").to(device)
                features = self.model.get_text_features(
                    input_ids=tokens["input_ids"],
                    attention_mask=tokens["attention_mask"],
                    return_dict=True,
                )
                self.texts.append((prompt, features, tokens))

    def detect(
        self,
        image: Image.Image,
        prompts: tuple[str, ...] | None = None,
        threshold: float = RAW_THRESHOLD,
    ) -> list[tuple[str, Instance]]:
        """Every prompt's raw detections scoring at least ``threshold``, by prompt.

        ``prompts`` limits the pass to those prompts; all of them by default.
        """
        import torch

        found: list[tuple[str, Instance]] = []
        with torch.inference_mode():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            vision = self.model.get_vision_features(
                pixel_values=inputs["pixel_values"].to(self.dtype)
            )
            sizes = inputs["original_sizes"].tolist()
            for prompt, features, tokens in self.texts:
                if prompts is not None and prompt not in prompts:
                    continue
                out = self._forward(vision, features, tokens)
                result = self.processor.post_process_instance_segmentation(
                    out, threshold=threshold, mask_threshold=0.5, target_sizes=sizes
                )[0]
                masks = result["masks"].bool().cpu().numpy()
                scores = result["scores"].float().cpu().numpy()
                for m, score in zip(masks, scores, strict=True):
                    instance = inst.from_mask(m, float(score))
                    if instance is not None:
                        found.append((prompt, instance))
        return found

    def _forward(self, vision: Any, features: Any, tokens: Any) -> Any:
        if self.shared_text:
            try:
                return self.model(
                    vision_embeds=vision,
                    text_embeds=features,
                    attention_mask=tokens["attention_mask"],
                )
            except (TypeError, AttributeError, ValueError) as error:
                print(f"[teacher] precomputed text features rejected ({error})", flush=True)
                self.shared_text = False
        return self.model(
            vision_embeds=vision,
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
        )

    def detections(self, image: Image.Image) -> list[Detection]:
        """Raw detections of the whole image plus, for large images, of overlapping tiles.

        Tile detections touching an inner tile edge are dropped: a neighboring tile sees
        that organism whole.
        """
        width, height = image.size
        found = [Detection(p, False, o) for p, o in self.detect(image)]
        if max(width, height) > TILE_ABOVE:
            for window in inst.tiles(width, height, TILE, overlap=0.25):
                for p, o in self.detect(image.crop(window), TILE_PROMPTS):
                    shifted = o.shifted(window[0], window[1])
                    if not inst.touches_inner_edge(shifted, window, width, height):
                        found.append(Detection(p, True, shifted))
        return found

    def probe(self, image: Image.Image, side: int) -> list[Instance]:
        """Label ``image`` after squashing it to ``side`` x ``side`` (the Nano's view)."""
        width, height = image.size
        small = image.resize((side, side), Image.Resampling.BILINEAR)
        found: list[Instance] = []
        detected = [Detection(p, False, o) for p, o in self.detect(small)]
        for o in rules.apply(detected, size=small.size):
            full = Image.fromarray(o.full(side, side)).resize(
                (width, height), Image.Resampling.NEAREST
            )
            scaled = inst.from_mask(np.asarray(full, dtype=bool), o.score)
            if scaled is not None:
                found.append(scaled)
        return found


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line
    }


def _order(records: list[Record]) -> list[Record]:
    """Put reference images first, then training images round-robin across scenarios.

    A time budget that runs out then still leaves every scenario represented.
    """
    reference = [r for r in records if r.split == "reference"]
    by_scenario: dict[str, list[Record]] = {}
    for r in records:
        if r.split == "train":
            by_scenario.setdefault(r.scenario, []).append(r)
    queues = list(by_scenario.values())
    train: list[Record] = []
    while any(queues):
        train.extend(queue.pop(0) for queue in queues if queue)
    return reference + train


def run(
    root: Path,
    shard: int = 0,
    shards: int = 1,
    minutes: float | None = None,
    *,
    split: str | None = None,
    probes: bool = True,
) -> None:
    """Label this shard's images into ``root/labels``; resumes where a previous run stopped.

    Besides the labels, every raw detection goes to ``raw-<shard>.jsonl.gz`` so the rules can
    be tuned later without SAM 3. ``split`` limits the run to one split's images.
    """
    device = env.torch_device()
    out = root / "labels"
    out.mkdir(parents=True, exist_ok=True)
    labels_path = out / f"teacher-{shard}.jsonl"
    raw_path = out / f"raw-{shard}.jsonl.gz"
    probe_paths = {side: out / f"probe{side}-{shard}.jsonl" for side in PROBES}
    done = _done(labels_path)
    records = [r for r in read_records(root) if split is None or r.split == split]
    todo = [r for i, r in enumerate(_order(records)) if i % shards == shard]
    todo = [r for r in todo if r.id not in done]

    start = time.perf_counter()
    teacher = Teacher(device)
    print(f"[label {shard}] model ready in {time.perf_counter() - start:.0f}s", flush=True)
    deadline = None if minutes is None else time.monotonic() + minutes * 60
    for count, record in enumerate(todo, 1):
        if deadline is not None and time.monotonic() > deadline:
            print(f"[label {shard}] time budget reached after {count - 1} images", flush=True)
            break
        with Image.open(root / record.file) as source:
            image = source.convert("RGB")
        t = time.perf_counter()
        raw = teacher.detections(image)
        found = rules.apply(raw, size=image.size)
        seconds = time.perf_counter() - t
        with gzip.open(raw_path, "at", encoding="utf-8") as handle:
            line = {"id": record.id, "detections": [rules.to_json(d) for d in raw]}
            handle.write(json.dumps(line) + "\n")
        _append(labels_path, record, found, seconds)
        if probes and record.split == "reference":
            for side, path in probe_paths.items():
                t = time.perf_counter()
                probed = teacher.probe(image, side)
                _append(path, record, probed, time.perf_counter() - t)
        if count % 25 == 0:
            print(f"[label {shard}] {count}/{len(todo)} images", flush=True)


def _append(path: Path, record: Record, found: list[Instance], seconds: float) -> None:
    line = {
        "id": record.id,
        "seconds": round(seconds, 3),
        "instances": [inst.to_json(o) for o in found],
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def merge(root: Path) -> dict[str, Any]:
    """Join the shards into ``labels/<kind>.jsonl`` and summarize the teacher's speed."""
    out = root / "labels"
    summary: dict[str, Any] = {}
    for kind in ("teacher", *(f"probe{side}" for side in PROBES)):
        shards = sorted(out.glob(f"{kind}-*.jsonl"))
        if not shards:
            continue  # nothing to merge; never overwrite an existing merged file
        lines: list[str] = []
        for path in shards:
            lines += [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        (out / f"{kind}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        seconds = sorted(json.loads(line)["seconds"] for line in lines)
        summary[kind] = {
            "images": len(seconds),
            "seconds_per_image_median": seconds[len(seconds) // 2] if seconds else None,
            "seconds_total": round(sum(seconds), 1),
        }
    raw_shards = sorted(out.glob("raw-*.jsonl.gz"))
    if raw_shards:
        # Concatenated gzip members are one valid gzip stream.
        (out / "raw.jsonl.gz").write_bytes(b"".join(p.read_bytes() for p in raw_shards))
    summary["hardware"] = env.hardware()
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def read_labels(path: Path) -> dict[str, list[Instance]]:
    labels: dict[str, list[Instance]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            data = json.loads(line)
            labels[data["id"]] = [inst.from_json(o) for o in data["instances"]]
    return labels


def read_raw(path: Path) -> dict[str, list[Detection]]:
    """Read ``raw.jsonl.gz``: every image's raw detections."""
    raw: dict[str, list[Detection]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                data = json.loads(line)
                raw[data["id"]] = [rules.from_json(d) for d in data["detections"]]
    return raw
