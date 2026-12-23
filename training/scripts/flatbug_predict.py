# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["flat-bug==1.2.0"]
# ///
"""Run a flatbug model on the benchmark images and write its predictions for scoring.

flatbug needs PyTorch and Ultralytics (AGPL), which bugcrop and bugcrop-train never depend
on, so this script runs in an environment of its own:

    uv run training/scripts/flatbug_predict.py runs/flatbug/val flat_bug_N.pt --device mps:0

The model runs with its defaults (the paper's settings: tiled inference at several scales,
score threshold 0.2). The output, ``predictions/flatbug-<size>.jsonl`` in the work folder,
has a header line and then one line per image with its outlines as polygons; the run can
be stopped and resumed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from flat_bug.config import DEFAULT_CFG
from flat_bug.predictor import Predictor


def _flat(contour: list[list[float]]) -> list[float]:
    """Return ``[[x...], [y...]]`` as COCO's flat ``[x, y, x, y...]``."""
    return [v for point in zip(*contour, strict=True) for v in point]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path, help="the benchmark folder (truth.json, images/)")
    parser.add_argument("weights", type=Path, help="flat_bug_N.pt, _S, _M or _L")
    parser.add_argument("--device", default="cpu", help="cpu, mps:0 or cuda:0")
    args = parser.parse_args()

    size = args.weights.stem.removeprefix("flat_bug_")
    truth = json.loads((args.work / "truth.json").read_text())
    files = sorted(i["file_name"] for i in truth["images"])
    out = args.work / "predictions" / f"flatbug-{size}.jsonl"
    done: set[str] = set()
    if out.exists():
        done = {json.loads(line)["file"] for line in out.read_text().splitlines()[1:]}
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        header = {"model": f"flatbug {size}", "threshold": DEFAULT_CFG["SCORE_THRESHOLD"]}
        out.write_text(json.dumps({**header, "device": args.device}) + "\n")

    model = Predictor(str(args.weights), device=args.device, dtype=torch.float32)
    with out.open("a") as file:
        for n, name in enumerate(files, 1):
            if name in done:
                continue
            start = time.perf_counter()
            found = model.pyramid_predictions(str(args.work / "images" / name)).json_data
            seconds = time.perf_counter() - start  # json_data waits for the device
            instances = [
                {"score": round(score, 5), "polygons": [_flat(xs_ys)]}
                for xs_ys, score in zip(found["contours"], found["confs"], strict=True)
            ]
            row = {"file": name, "seconds": round(seconds, 3), "instances": instances}
            file.write(json.dumps(row) + "\n")
            file.flush()
            print(f"[flatbug {size}] {n}/{len(files)} {name} {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
