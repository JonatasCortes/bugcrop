"""Inference latency of every RF-DETR-Seg size exported to ONNX, per ONNX Runtime provider.

This measures what the published library will do: one image at a time through ONNX
Runtime, on the CPU and on every accelerator available on the machine (CoreML on
Apple Silicon, CUDA on NVIDIA). COCO-pretrained weights are used; the number of classes
barely changes the cost.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bugcrop_train import env
from bugcrop_train.spike.train_bench import CLASSES, default_resolution

PROVIDERS: dict[str, list[Any]] = {
    "cpu": ["CPUExecutionProvider"],
    "coreml": [
        ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
        "CPUExecutionProvider",
    ],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
}


@dataclass
class InferResult:
    size: str
    resolution: int
    provider: str
    model_mb: float
    session_seconds: float
    latency_ms_median: float
    latency_ms_p90: float
    images_per_second: float
    hardware: dict[str, Any]


def export(size: str) -> Path:
    """Export a COCO-pretrained size to ONNX once and reuse the file afterwards."""
    import rfdetr

    directory = env.scratch() / "spike-onnx" / size
    existing = sorted(directory.glob("*.onnx"))
    if existing:
        return existing[0]
    model = getattr(rfdetr, CLASSES[size])()
    return Path(model.export(format="onnx", output_dir=str(directory)))


def available() -> list[str]:
    import onnxruntime as ort

    names = set(ort.get_available_providers())
    wanted = {
        "cpu": "CPUExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
        "cuda": "CUDAExecutionProvider",
    }
    return [key for key, provider in wanted.items() if provider in names]


def bench(size: str, provider: str, out_dir: Path, runs: int = 30, warmup: int = 5) -> InferResult:
    import onnxruntime as ort

    path = export(size)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    start = time.perf_counter()
    session = ort.InferenceSession(str(path), sess_options=options, providers=PROVIDERS[provider])
    session_seconds = time.perf_counter() - start

    meta = session.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in meta.shape]
    feed = {meta.name: np.random.default_rng(0).standard_normal(shape, dtype=np.float32)}
    for _ in range(warmup):
        session.run(None, feed)
    times: list[float] = []
    for _ in range(runs):
        t = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - t)

    median = statistics.median(times)
    result = InferResult(
        size=size,
        resolution=default_resolution(size),
        provider=provider,
        model_mb=round(path.stat().st_size / 2**20, 1),
        session_seconds=round(session_seconds, 2),
        latency_ms_median=round(median * 1000, 1),
        latency_ms_p90=round(statistics.quantiles(times, n=10)[-1] * 1000, 1),
        images_per_second=round(1 / median, 2),
        hardware=env.hardware(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"infer_{size}_{provider}.json").write_text(
        json.dumps(asdict(result), indent=2), encoding="utf-8"
    )
    return result
