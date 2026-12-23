"""Kaggle launcher: every model on flatbug's validation split, then a CPU timing.

Thin by design: it installs bugcrop and bugcrop-train from GitHub, downloads the benchmark
from its public server and runs the same commands as on any machine (see
``training/README.md``). Nothing private is needed, so a push starts the run:

    kaggle kernels push -p <this folder, with KAGGLE_USERNAME filled in>

1. Accuracy, on the GPU, one model after the other: flatbug N, bugcrop nano, flatbug S, M
   and L. Each writes its predictions line by line to /kaggle/working, so a run that runs
   out of time keeps what it did, and every model stops before the session ends.
2. Speed on the CPU, the same for every model: one image per source dataset (the one with
   the median pixel count), so that bugcrop and flatbug are timed on the same processor.

Scoring is cheap and runs on the maintainer's machine from the downloaded predictions.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = "https://github.com/JonatasCortes/bugcrop"
REF = "v0.3/flatbug-baseline"
WEIGHTS = "https://anon.erda.au.dk/share_redirect/Bb0CR1FHG6/models/flat_bug_{}.pt"
SCRATCH = Path("/kaggle/tmp")
WORK = SCRATCH / "val"
TIMING = SCRATCH / "timing"
OUT = Path("/kaggle/working")
START = time.monotonic()
SESSION_MINUTES = 700  # Kaggle ends a session at 12 h
CPU_MINUTES = 90  # kept for the CPU timing


def sh(*cmd: str, minutes: float | None = None) -> int:
    print("\n$", " ".join(cmd), flush=True)
    try:
        timeout = None if minutes is None else 60 * minutes
        return subprocess.run(cmd, check=False, timeout=timeout).returncode  # noqa: S603
    except subprocess.TimeoutExpired:
        print(f"stopped after {minutes:.0f} min", flush=True)
        return 124


def minutes_left(keep: float) -> float:
    return SESSION_MINUTES - keep - (time.monotonic() - START) / 60


def in_time(keep: float) -> bool:
    if minutes_left(keep) < 2:
        print("no time left for this step", flush=True)
        return False
    return True


def bugcrop(work: Path, device: str, keep: float) -> None:
    if not in_time(keep):
        return
    sh(
        sys.executable,
        "-m",
        "bugcrop_train",
        "flatbug",
        "predict",
        "--work",
        str(work),
        "--device",
        device,
        minutes=minutes_left(keep),
    )


def flatbug(work: Path, size: str, device: str, keep: float) -> None:
    if not in_time(keep):
        return
    weights = SCRATCH / f"flat_bug_{size}.pt"
    if not weights.exists():
        sh("curl", "-sSfL", "--retry", "3", WEIGHTS.format(size), "-o", str(weights))
    script = SCRATCH / "repo" / "training" / "scripts" / "flatbug_predict.py"
    sh(
        "uv",
        "run",
        "-q",
        str(script),
        str(work),
        str(weights),
        "--device",
        device,
        minutes=minutes_left(keep),
    )


def timing_subset() -> None:
    """One image per source, the one with the median pixel count, linked from ``WORK``."""
    truth = json.loads((WORK / "truth.json").read_text())
    by_source: dict[str, list[dict[str, Any]]] = {}
    for image in truth["images"]:
        source = str(image["file_name"]).split("_", 1)[0]
        by_source.setdefault(source, []).append(image)
    chosen: list[dict[str, Any]] = []
    for images in by_source.values():
        images.sort(key=lambda i: i["width"] * i["height"])
        chosen.append(images[len(images) // 2])
    ids = {i["id"] for i in chosen}
    truth["images"] = chosen
    truth["annotations"] = [a for a in truth["annotations"] if a["image_id"] in ids]
    (TIMING / "images").mkdir(parents=True, exist_ok=True)
    (TIMING / "truth.json").write_text(json.dumps(truth))
    for image in chosen:
        link = TIMING / "images" / str(image["file_name"])
        if not link.exists():
            link.symlink_to(WORK / "images" / str(image["file_name"]))


def main() -> None:
    print("Python", sys.version, flush=True)
    sh("nvidia-smi")
    install = [
        f"bugcrop @ git+{REPO}@{REF}",
        f"bugcrop-train @ git+{REPO}@{REF}#subdirectory=training",
        "uv",
    ]
    if sh(sys.executable, "-m", "pip", "install", "-q", *install):
        sys.exit("installation failed")
    sh(sys.executable, "-m", "pip", "uninstall", "-q", "-y", "onnxruntime")
    sh(sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu")
    sh("git", "clone", "-q", "--depth", "1", "--branch", REF, f"{REPO}.git", str(SCRATCH / "repo"))
    sh(sys.executable, "-m", "bugcrop", "download", "nano")
    if sh(sys.executable, "-m", "bugcrop_train", "flatbug", "fetch", "--work", str(WORK)):
        sys.exit("the benchmark could not be downloaded")

    for work, out in ((WORK, OUT / "predictions"), (TIMING, OUT / "timing")):
        out.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        (work / "predictions").symlink_to(out, target_is_directory=True)

    probe = "import bugcrop; bugcrop.load('nano', device='gpu')"
    gpu = "gpu" if sh(sys.executable, "-c", probe) == 0 else "cpu"
    print(f"bugcrop runs on the {gpu}", flush=True)

    flatbug(WORK, "N", "cuda:0", keep=CPU_MINUTES)
    bugcrop(WORK, gpu, keep=CPU_MINUTES)
    for size in ("S", "M", "L"):
        flatbug(WORK, size, "cuda:0", keep=CPU_MINUTES)

    timing_subset()
    bugcrop(TIMING, "cpu", keep=10)
    for size in ("N", "S", "M", "L"):
        flatbug(TIMING, size, "cpu", keep=10)
    print(f"done in {(time.monotonic() - START) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
