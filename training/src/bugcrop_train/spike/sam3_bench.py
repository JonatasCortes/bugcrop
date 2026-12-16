"""Auto-labeling throughput of SAM 3 with the planned text prompts.

For each image the vision encoder runs once and every prompt reuses its features, which
is how the labeling job will run. If the installed ``transformers`` does not support
that path, the benchmark falls back to one full forward pass per prompt and records it.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from bugcrop_train import env
from bugcrop_train.spike.synthetic import write_pool

if TYPE_CHECKING:
    from pathlib import Path

CHECKPOINT = "facebook/sam3"

# Planned prompts (SPEC §8.3): positives followed by the "subtractive" ones.
PROMPTS = (
    "insect",
    "caterpillar",
    "larva",
    "pupa",
    "spider",
    "scorpion",
    "mite",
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
    "pin",
    "paper label",
    "scale bar",
    "color chart",
)


@dataclass
class Sam3Result:
    checkpoint: str
    device: str
    dtype: str
    strategy: str
    prompts: int
    images: int
    load_seconds: float
    seconds_per_image_median: float
    seconds_per_image_p90: float
    images_per_second: float
    peak_memory_gb: float | None
    hardware: dict[str, Any]


def _dtype(device: str) -> Any:
    import torch

    # T4 has no bf16; fp16 halves memory and uses tensor cores. MPS/CPU stay in fp32.
    return torch.float16 if device == "cuda" else torch.float32


def _load(device: str, dtype: Any) -> tuple[Any, Any]:
    """Return ``(processor, model)`` on ``device``.

    ``transformers`` types these only partially (untyped ``**kwargs``, decorated ``to``),
    so they are handled as ``Any`` from here on instead of leaking unknown types.
    """
    import transformers

    processor_class: Any = transformers.Sam3Processor
    model_class: Any = transformers.Sam3Model
    processor = processor_class.from_pretrained(CHECKPOINT)
    model = model_class.from_pretrained(CHECKPOINT, dtype=dtype).to(device).eval()
    return processor, model


def bench(out_dir: Path, images: int = 20, warmup: int = 3) -> Sam3Result:
    import torch
    from PIL import Image

    device = env.torch_device()
    dtype = _dtype(device)
    pool_dir = env.scratch() / "spike-sam3"
    pool = write_pool(pool_dir, images + warmup, seed=2)
    frames: list[Image.Image] = []
    for item in pool:
        with Image.open(pool_dir / item["file_name"]) as image:
            frames.append(image.convert("RGB"))

    start = time.perf_counter()
    processor, model = _load(device, dtype)
    load_seconds = time.perf_counter() - start

    text_inputs = [processor(text=p, return_tensors="pt").to(device) for p in PROMPTS]

    def shared_vision(image: Image.Image) -> None:
        img = processor(images=image, return_tensors="pt").to(device)
        pixel_values = img["pixel_values"].to(dtype)
        vision = model.get_vision_features(pixel_values=pixel_values)
        for text in text_inputs:
            out = model(vision_embeds=vision, **text)
            processor.post_process_instance_segmentation(
                out,
                threshold=0.5,
                mask_threshold=0.5,
                target_sizes=img["original_sizes"].tolist(),
            )

    def naive(image: Image.Image) -> None:
        for prompt in PROMPTS:
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            out = model(**inputs)
            processor.post_process_instance_segmentation(
                out,
                threshold=0.5,
                mask_threshold=0.5,
                target_sizes=inputs["original_sizes"].tolist(),
            )

    def sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    run, strategy = shared_vision, "shared-vision"
    with torch.inference_mode():
        try:
            run(frames[0])
        except (TypeError, AttributeError, KeyError, ValueError):
            run, strategy = naive, "per-prompt"
            run(frames[0])
        for frame in frames[1:warmup]:
            run(frame)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times: list[float] = []
        for frame in frames[warmup:]:
            sync()
            t = time.perf_counter()
            run(frame)
            sync()
            times.append(time.perf_counter() - t)

    peak = None
    if device == "cuda":
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    elif device == "mps":
        peak = round(torch.mps.driver_allocated_memory() / 2**30, 2)

    median = statistics.median(times)
    result = Sam3Result(
        checkpoint=CHECKPOINT,
        device=device,
        dtype=str(dtype).removeprefix("torch."),
        strategy=strategy,
        prompts=len(PROMPTS),
        images=len(times),
        load_seconds=round(load_seconds, 1),
        seconds_per_image_median=round(median, 3),
        seconds_per_image_p90=round(statistics.quantiles(times, n=10)[-1], 3),
        images_per_second=round(1 / median, 3),
        peak_memory_gb=peak,
        hardware=env.hardware(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"sam3_{device}.json").write_text(
        json.dumps(asdict(result), indent=2), encoding="utf-8"
    )
    return result
