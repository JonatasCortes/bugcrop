"""Fine-tune RF-DETR-Seg on the teacher's labels and export it to ONNX.

The training images are the ``train`` split. Large images (drawers, traps) enter twice:
shrunk to 1024 px, and as overlapping 1024 px tiles at full resolution, which is how the
library will see them. About 10% of the images, chosen by leakage group, are held out for
the validation that picks the best checkpoint.

Training runs until the validation mask AP stops improving: the learning rate drops when it
stalls, and training stops when it stalls for good, after ``MAX_EPOCHS`` or when the time
budget runs out, whichever comes first. Negative images train with no organism at all: they
show plants, fungi and empty scenes, and whatever the teacher found there is a false
positive the model must learn to ignore.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from bugcrop_train import env
from bugcrop_train.pilot import instances as inst
from bugcrop_train.pilot.collect import Record, read_records
from bugcrop_train.pilot.teacher import read_labels
from bugcrop_train.spike.train_bench import CLASSES

if TYPE_CHECKING:
    from collections.abc import Generator

    from bugcrop_train.pilot.instances import Instance

SIDE = 1024
# Large images (drawers, traps) also train on tiles of the size Nano tiles with at inference
# (``predict.Model``), so its tiled pass sees specimens at the scale it learned them.
TILE = 640
TILE_ABOVE = 1400
CATEGORY = {"id": 1, "name": "organism", "supercategory": "none"}
NEGATIVE = "negative"
MAX_EPOCHS = 80
# Validation mask AP (0-1) that counts as progress; 0.001 is a tenth of a point.
PROGRESS = 0.001
# Epochs without progress before the learning rate drops tenfold, and before training stops:
# a stop comes after at least two drops have been tried.
LR_PATIENCE = 3
STOP_PATIENCE = 10
# Kept from the time budget for the export and for the slowest epoch to finish.
EXPORT_MINUTES = 15
MONITOR = "val/segm_mAP_50_95"


def scale(instance: Instance, factor: float) -> Instance | None:
    """Resize an instance by ``factor`` (box and box-local mask)."""
    x0, y0, x1, y1 = instance.box
    box = (
        int(x0 * factor),
        int(y0 * factor),
        max(int(x0 * factor) + 1, round(x1 * factor)),
        max(int(y0 * factor) + 1, round(y1 * factor)),
    )
    size = (box[2] - box[0], box[3] - box[1])
    mask = Image.fromarray(instance.mask).resize(size, Image.Resampling.NEAREST)
    return inst.from_mask(np.asarray(mask, dtype=bool), instance.score, box[0], box[1])


def _validation(group: str) -> bool:
    return hashlib.sha256(group.encode()).digest()[0] < 26  # ~10%


def training_views(
    image: Image.Image, labels: list[Instance]
) -> list[tuple[Image.Image, list[Instance]]]:
    """Return the whole image shrunk to ``SIDE``, plus full-resolution tiles if it is large."""
    width, height = image.size
    factor = min(1.0, SIDE / max(width, height))
    if factor == 1.0:
        return [(image, labels)]
    small = image.resize((round(width * factor), round(height * factor)), Image.Resampling.LANCZOS)
    views = [(small, [s for s in (scale(o, factor) for o in labels) if s is not None])]
    if max(width, height) <= TILE_ABOVE:
        return views
    for window in inst.tiles(width, height, TILE, overlap=0.25):
        parts = [p for p in (inst.crop(o, window) for o in labels) if p is not None]
        views.append((image.crop(window), [p for p in parts if p.area >= 16]))
    return views


def _annotation(ann_id: int, image_id: int, o: Instance, width: int, height: int) -> dict[str, Any]:
    x0, y0, x1, y1 = o.box
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": CATEGORY["id"],
        "segmentation": {"size": [height, width], "counts": inst.rle_encode(o.full(width, height))},
        "bbox": [x0, y0, x1 - x0, y1 - y0],
        "area": o.area,
        "iscrowd": 0,
    }


def build(root: Path, dataset: Path) -> dict[str, int]:
    """Write ``dataset/{train,valid}`` in the COCO layout ``rfdetr`` expects."""
    labels = read_labels(root / "labels" / "teacher.jsonl")
    records: list[Record] = [r for r in read_records(root) if r.split == "train" and r.id in labels]
    splits: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: {"images": [], "annotations": [], "categories": [CATEGORY]}
        for name in ("train", "valid")
    }
    for record in records:
        name = "valid" if _validation(record.group) else "train"
        coco = splits[name]
        with Image.open(root / record.file) as source:
            image = source.convert("RGB")
        found = [] if record.scenario == NEGATIVE else labels[record.id]
        views = training_views(image, found) if name == "train" else [(image, found)]
        for index, (view, found) in enumerate(views):
            image_id = len(coco["images"])
            file_name = f"{record.id}_{index}.jpg"
            view.save(dataset / name / file_name, quality=92)
            coco["images"].append(
                {"id": image_id, "file_name": file_name, "width": view.width, "height": view.height}
            )
            for o in found:
                coco["annotations"].append(
                    _annotation(len(coco["annotations"]), image_id, o, view.width, view.height)
                )
    counts: dict[str, int] = {}
    for name, coco in splits.items():
        (dataset / name / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
        counts[f"{name}_images"] = len(coco["images"])
        counts[f"{name}_instances"] = len(coco["annotations"])
    return counts


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _world() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def convergence() -> dict[str, Any]:
    """Return the ``rfdetr`` training options that train until the validation AP stalls."""
    return {
        "early_stopping": True,
        "early_stopping_patience": STOP_PATIENCE,
        "early_stopping_min_delta": PROGRESS,
        "lr_scheduler": "torch.optim.lr_scheduler.ReduceLROnPlateau",
        "lr_scheduler_kwargs": {
            "mode": "max",
            "factor": 0.1,
            "patience": LR_PATIENCE,
            "threshold": PROGRESS,
            "threshold_mode": "abs",
        },
        "lr_scheduler_monitor": MONITOR,
    }


@contextmanager
def time_limit(minutes: float | None) -> Generator[None]:
    """Stop ``rfdetr`` training gracefully after ``minutes``, keeping the best checkpoint.

    ``RFDETR.train`` takes no Lightning trainer options, so the limit goes through the
    function that builds the trainer, whose extra keywords reach ``pytorch_lightning.Trainer``.
    """
    if minutes is None:
        yield
        return
    import rfdetr.training

    build = rfdetr.training.build_trainer

    def limited(*args: Any, **kwargs: Any) -> Any:
        return build(*args, max_time=timedelta(minutes=max(1.0, minutes)), **kwargs)

    rfdetr.training.build_trainer = limited
    try:
        yield
    finally:
        rfdetr.training.build_trainer = build


def train(
    root: Path,
    size: str = "nano",
    epochs: int = MAX_EPOCHS,
    batch: int = 8,
    minutes: float | None = None,
) -> Path | None:
    """Train ``size`` on ``root``'s labels; rank 0 returns the exported ONNX path.

    ``epochs`` is a ceiling: training stops earlier once the validation AP stalls, and
    ``minutes`` (from this call, export included) bounds it in time.
    """
    import rfdetr

    start = time.monotonic()

    dataset = env.scratch() / "pilot-dataset"
    ready = dataset / ".ready"
    if _rank() == 0:
        shutil.rmtree(dataset, ignore_errors=True)
        for name in ("train", "valid"):
            (dataset / name).mkdir(parents=True)
        counts = build(root, dataset)
        print(f"[train] dataset: {counts}", flush=True)
        if not counts["train_images"] or not counts["valid_images"]:
            raise SystemExit("no labeled training or validation images; run `pilot label` first")
        ready.touch()
    else:
        counts = {}
        deadline = time.monotonic() + 3600
        while not ready.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("rank 0 did not build the dataset")
            time.sleep(2)

    model: Any = getattr(rfdetr, CLASSES[size])()
    output = env.scratch() / "pilot-train" / size
    fit_minutes = None
    if minutes is not None:
        fit_minutes = minutes - (time.monotonic() - start) / 60 - EXPORT_MINUTES
    fit_start = time.monotonic()
    with time_limit(fit_minutes):
        model.train(
            dataset_dir=str(dataset),
            output_dir=str(output),
            epochs=epochs,
            batch_size=batch,
            grad_accum_steps=1,
            num_workers=max(1, min(4, (os.cpu_count() or 2) // _world())),
            devices=_world(),
            tensorboard=False,
            progress_bar=False,
            **convergence(),
        )
    seconds = time.monotonic() - fit_start
    if _rank() != 0:
        return None

    target = root / "model"
    target.mkdir(parents=True, exist_ok=True)
    exported = Path(model.export(format="onnx", output_dir=str(output / "onnx")))
    onnx = target / f"{size}.onnx"
    shutil.copyfile(exported, onnx)
    summary = {
        "size": size,
        "max_epochs": epochs,
        "fit_minutes": None if fit_minutes is None else round(fit_minutes, 1),
        "batch_per_gpu": batch,
        "gpus": _world(),
        "seconds": round(seconds, 1),
        **counts,
        "hardware": env.hardware(),
    }
    (target / f"{size}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return onnx
