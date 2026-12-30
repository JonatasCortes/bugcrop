"""Kaggle launcher: a bugcrop model on flatbug's validation split, on a T4 GPU.

Thin by design: it installs bugcrop and bugcrop-train from GitHub, downloads the benchmark
from its public server and runs the same commands as on any machine (see
``training/README.md``). Nothing private is needed, so a push starts the run:

    kaggle kernels push -p <this folder, with KAGGLE_USERNAME filled in>

Predictions are written line by line to /kaggle/working, so a run that runs out of time
keeps what it did. Scoring is cheap and runs on the maintainer's machine from the
downloaded predictions.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/JonatasCortes/bugcrop"
REF = "main"  # the branch or tag whose code runs
MODEL = "nano"
WORK = Path("/kaggle/tmp/val")
OUT = Path("/kaggle/working/predictions")
START = time.monotonic()
SESSION_MINUTES = 700  # Kaggle ends a session at 12 h


def sh(*cmd: str, minutes: float | None = None) -> int:
    print("\n$", " ".join(cmd), flush=True)
    try:
        timeout = None if minutes is None else 60 * minutes
        return subprocess.run(cmd, check=False, timeout=timeout).returncode  # noqa: S603
    except subprocess.TimeoutExpired:
        print(f"stopped after {minutes:.0f} min", flush=True)
        return 124


def main() -> None:
    print("Python", sys.version, flush=True)
    sh("nvidia-smi")
    install = [
        f"bugcrop @ git+{REPO}@{REF}",
        f"bugcrop-train @ git+{REPO}@{REF}#subdirectory=training",
    ]
    if sh(sys.executable, "-m", "pip", "install", "-q", *install):
        sys.exit("installation failed")
    sh(sys.executable, "-m", "pip", "uninstall", "-q", "-y", "onnxruntime")
    sh(sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu")
    sh(sys.executable, "-m", "bugcrop", "download", MODEL)
    if sh(sys.executable, "-m", "bugcrop_train", "flatbug", "fetch", "--work", str(WORK)):
        sys.exit("the benchmark could not be downloaded")

    OUT.mkdir(parents=True, exist_ok=True)
    (WORK / "predictions").symlink_to(OUT, target_is_directory=True)
    probe = f"import bugcrop; bugcrop.load({MODEL!r}, device='gpu')"
    device = "gpu" if sh(sys.executable, "-c", probe) == 0 else "cpu"
    print(f"bugcrop runs on the {device}", flush=True)

    left = SESSION_MINUTES - (time.monotonic() - START) / 60
    predict = ("flatbug", "predict", "--work", str(WORK), "--model", MODEL, "--device", device)
    sh(sys.executable, "-m", "bugcrop_train", *predict, minutes=left)
    print(f"done in {(time.monotonic() - START) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
