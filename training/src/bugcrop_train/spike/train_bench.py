"""Training throughput of every RF-DETR-Seg size.

Method: each size is trained for one epoch on two synthetic datasets that differ only in
length (``n1 < n2``). Model loading, validation and checkpointing cost the same in both
runs, so ``(n2 - n1) / (t2 - t1)`` isolates the steady-state training throughput.

Dataset lengths are fixed up front (not adapted at run time) so that every rank of a
multi-GPU ``torchrun`` launch follows exactly the same plan.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from bugcrop_train import env
from bugcrop_train.spike.synthetic import make_dataset

if TYPE_CHECKING:
    from pathlib import Path

SIZES = ("nano", "small", "medium", "large", "xlarge", "2xlarge")

CLASSES = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
    "xlarge": "RFDETRSegXLarge",
    "2xlarge": "RFDETRSeg2XLarge",
}

# Per-device batch sizes that should fit in memory (T4: 16 GB; M4: 16 GB unified).
# Measured on an M4 with 16 GB: nano at batch 8 swaps to a crawl and small at 6 runs out of
# memory, while nano at batch 2 peaks at 4.9 GB. The CUDA values stay conservative because an
# out-of-memory error wastes a Kaggle session.
BATCH: dict[str, dict[str, int]] = {
    "cuda": {"nano": 8, "small": 8, "medium": 4, "large": 4, "xlarge": 2, "2xlarge": 1},
    "mps": {"nano": 2, "small": 2, "medium": 1, "large": 1, "xlarge": 1, "2xlarge": 1},
    "cpu": {"nano": 4, "small": 4, "medium": 2, "large": 2, "xlarge": 1, "2xlarge": 1},
}

# Rough images/s per device, only used to size the datasets so that the measured
# difference lasts about TARGET_SECONDS. Being off by 3x is harmless.
GUESS: dict[str, dict[str, float]] = {
    "cuda": {"nano": 40, "small": 30, "medium": 20, "large": 12, "xlarge": 7, "2xlarge": 4},
    "mps": {"nano": 1.6, "small": 1.1, "medium": 0.7, "large": 0.5, "xlarge": 0.3, "2xlarge": 0.1},
    "cpu": {
        "nano": 1.2,
        "small": 0.8,
        "medium": 0.5,
        "large": 0.3,
        "xlarge": 0.15,
        "2xlarge": 0.06,
    },
}
TARGET_SECONDS = 120


@dataclass
class TrainResult:
    size: str
    resolution: int
    device: str
    world_size: int
    batch_size: int
    n1: int
    t1: float
    n2: int
    t2: float
    images_per_second: float
    peak_memory_gb: float | None
    hardware: dict[str, Any]


def default_resolution(size: str) -> int:
    """Input resolution of a size, read from ``rfdetr``'s own model config."""
    import rfdetr.config

    config = getattr(rfdetr.config, f"{CLASSES[size]}Config")
    return int(config.model_fields["resolution"].default)


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def plan(size: str, device: str, world_size: int, batch: int | None = None) -> tuple[int, int, int]:
    """Return ``(batch_size, n1, n2)`` for one size."""
    batch = batch or BATCH[device][size]
    n1 = max(32, 4 * batch * world_size)  # rfdetr switches sampler below 20 images
    n2 = n1 + max(4 * batch * world_size, round(GUESS[device][size] * TARGET_SECONDS * world_size))
    return batch, n1, n2


def _dataset(root: Path, length: int) -> Path:
    """Build (rank 0) or wait for (other ranks) a synthetic dataset of ``length`` images."""
    directory = root / f"len_{length}"
    ready = directory / ".ready"
    if _rank() == 0:
        if not ready.exists():
            make_dataset(directory, train_length=length)
            ready.touch()
    else:
        deadline = time.monotonic() + 600
        while not ready.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"dataset {directory} was not created by rank 0")
            time.sleep(1)
    return directory


def _peak_memory_gb(device: str) -> float | None:
    import torch

    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if device == "mps":
        return round(torch.mps.driver_allocated_memory() / 2**30, 2)
    return None


def _train_once(size: str, dataset: Path, batch: int, output: Path) -> float:
    import rfdetr

    model = getattr(rfdetr, CLASSES[size])()
    start = time.perf_counter()
    model.train(
        dataset_dir=str(dataset),
        output_dir=str(output),
        epochs=1,
        batch_size=batch,
        grad_accum_steps=1,
        # The CPU is shared by every rank: split it so data loading does not oversubscribe.
        num_workers=max(1, min(4, (os.cpu_count() or 2) // _world_size())),
        devices=_world_size(),
        tensorboard=False,
        dont_save_weights=True,
        checkpoint_interval=1000,
        progress_bar=False,
    )
    return time.perf_counter() - start


def bench(size: str, out_dir: Path, batch: int | None = None) -> TrainResult | None:
    """Benchmark one size; return the result on rank 0 (``None`` on other ranks)."""
    import torch

    device = env.torch_device()
    world = _world_size()
    batch, n1, n2 = plan(size, device, world, batch)
    root = env.scratch() / "spike-train"
    d1, d2 = _dataset(root, n1), _dataset(root, n2)
    resolution = default_resolution(size)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    output = env.scratch() / "spike-train-output" / size
    t1 = _train_once(size, d1, batch, output / "n1")
    t2 = _train_once(size, d2, batch, output / "n2")

    if _rank() != 0:
        return None
    result = TrainResult(
        size=size,
        resolution=resolution,
        device=device,
        world_size=world,
        batch_size=batch,
        n1=n1,
        t1=round(t1, 2),
        n2=n2,
        t2=round(t2, 2),
        images_per_second=round((n2 - n1) / max(t2 - t1, 1e-6), 3),
        peak_memory_gb=_peak_memory_gb(device),
        hardware=env.hardware(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"train_{size}_{device}_x{world}.json"
    (out_dir / name).write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result
