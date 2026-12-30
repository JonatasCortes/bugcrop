"""Kaggle launcher: versions of the library on the development set, on the same CPU.

Thin by design: it installs bugcrop-train from GitHub, then each version of the library in
turn, and runs ``bugcrop-train dev predict`` with it on the development photos (the
``bugcrop-pilot-reference`` dataset), so that every version is timed on the same machine.
Push it with ``KAGGLE_USERNAME`` filled in, in this file's folder:

    kaggle kernels push -p <this folder>

Predictions are written line by line to /kaggle/working, so a run that runs out of time
keeps what it did. Scoring is cheap and runs on the maintainer's machine, where the
reviewed masks are (``bugcrop-train dev score``).
"""

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/JonatasCortes/bugcrop"
TOOLS = "main"  # the branch or tag of bugcrop-train
VERSIONS = {"nano main": "main"}  # run name: branch or tag of the library
MODEL = "nano"
OUT = Path("/kaggle/working")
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


def photos() -> Path:
    found = sorted(Path("/kaggle/input").glob("**/reference/images"))
    if not found:
        sys.exit("the bugcrop-pilot-reference dataset is not attached")
    return found[0]


def main() -> None:
    print("Python", sys.version, flush=True)
    sh("lscpu")
    tools = f"bugcrop-train @ git+{REPO}@{TOOLS}#subdirectory=training"
    if sh(sys.executable, "-m", "pip", "install", "-q", tools):
        sys.exit("installation failed")
    images = photos()
    for name, ref in VERSIONS.items():
        library = f"bugcrop @ git+{REPO}@{ref}"
        pip = (sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps")
        if sh(*pip, library):
            print(f"skipping {name}: the library could not be installed", flush=True)
            continue
        sh(sys.executable, "-m", "bugcrop", "download", MODEL)
        left = SESSION_MINUTES - (time.monotonic() - START) / 60
        if left < 5:
            print(f"no time left for {name}", flush=True)
            break
        predict = ("dev", "predict", "--images", str(images), "--work", str(OUT))
        options = ("--model", MODEL, "--device", "cpu", "--name", name)
        sh(sys.executable, "-m", "bugcrop_train", *predict, *options, minutes=left)
    print(f"done in {(time.monotonic() - START) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
