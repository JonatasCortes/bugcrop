"""Turn spike result files into Markdown tables with time estimates."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from bugcrop_train.spike.train_bench import SIZES

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def _load(dirs: Iterable[Path], prefix: str) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for directory in dirs
        for path in sorted(directory.glob(f"{prefix}_*.json"))
    ]


def _machine(hw: dict[str, Any], world: int = 1) -> str:
    if hw.get("gpus"):
        names = {g["name"] for g in hw["gpus"][:world]}
        return f"{world}x {', '.join(sorted(names))}"
    return f"{hw['environment']} {hw['processor']} ({hw['device']})"


def _order(row: dict[str, Any]) -> tuple[int, str]:
    return (SIZES.index(row["size"]) if row.get("size") in SIZES else 99, str(row))


def render(dirs: list[Path], images: int, epochs: list[int], label_images: int) -> str:
    out: list[str] = []

    train = sorted(_load(dirs, "train"), key=_order)
    if train:
        out.append(f"## Training throughput\n\nEstimates for {images:,} training images.\n")
        head = (
            "| Size | Res | Hardware | Batch/GPU | img/s | Peak GB | "
            + " | ".join(f"h @ {e} ep" for e in epochs)
            + " |"
        )
        out += [head, "|" + "---|" * (6 + len(epochs))]
        for r in train:
            hours = [images * e / r["images_per_second"] / 3600 for e in epochs]
            out.append(
                f"| {r['size']} | {r['resolution']} | {_machine(r['hardware'], r['world_size'])} "
                f"| {r['batch_size']} | {r['images_per_second']:.1f} | {r['peak_memory_gb']} | "
                + " | ".join(f"{h:,.1f}" for h in hours)
                + " |"
            )
        out.append("")

    sam3 = _load(dirs, "sam3")
    if sam3:
        out.append(f"## Auto-labeling (SAM 3)\n\nEstimates for {label_images:,} images.\n")
        out += [
            "| Hardware | dtype | Strategy | Prompts | s/img | img/s | Peak GB | h (1 GPU) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in sam3:
            hours = label_images / r["images_per_second"] / 3600
            out.append(
                f"| {_machine(r['hardware'])} | {r['dtype']} | {r['strategy']} | {r['prompts']} "
                f"| {r['seconds_per_image_median']} | {r['images_per_second']:.2f} "
                f"| {r['peak_memory_gb']} | {hours:,.1f} |"
            )
        out.append("")

    infer = sorted(_load(dirs, "infer"), key=_order)
    if infer:
        out.append("## Inference latency (ONNX Runtime, batch 1)\n")
        out += [
            "| Size | Res | Provider | Hardware | Model MB | Session s "
            "| ms (median) | ms (p90) | img/s |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in infer:
            out.append(
                f"| {r['size']} | {r['resolution']} | {r['provider']} | {_machine(r['hardware'])} "
                f"| {r['model_mb']} | {r['session_seconds']} | {r['latency_ms_median']} "
                f"| {r['latency_ms_p90']} | {r['images_per_second']} |"
            )
        out.append("")

    failures = _load(dirs, "failed")
    if failures:
        out.append("## Failures\n")
        out += [f"- `{f['task']}` {f.get('size', '')}: {f['error']}" for f in failures]
        out.append("")

    return "\n".join(out) if out else "No results found.\n"
