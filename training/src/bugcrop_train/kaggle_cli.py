"""Push Kaggle launchers and fetch their outputs from any OS.

Launcher folders keep ``KAGGLE_USERNAME`` as a placeholder in ``kernel-metadata.json``;
the real user name is filled in at push time, so the repository stays user-agnostic.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

PLACEHOLDER = "KAGGLE_USERNAME"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"  # GPU T4 x2


def _kaggle() -> str:
    exe = shutil.which("kaggle")
    if exe is None:
        raise SystemExit("The kaggle CLI is not installed. Install it with: uv tool install kaggle")
    return exe


def username(explicit: str | None) -> str:
    name = explicit or os.environ.get("KAGGLE_USERNAME")
    if not name:
        raise SystemExit("Pass --user or set KAGGLE_USERNAME to your Kaggle user name.")
    return name


def kernel_id(folder: Path, user: str) -> str:
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    return str(meta["id"]).replace(PLACEHOLDER, user)


def push(folder: Path, user: str, accelerator: str = DEFAULT_ACCELERATOR) -> str:
    """Copy the launcher to a temp folder with the user filled in, push it and return its id."""
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / folder.name
        shutil.copytree(folder, staged)
        meta_path = staged / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["id"] = str(meta["id"]).replace(PLACEHOLDER, user)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        subprocess.run(
            [_kaggle(), "kernels", "push", "-p", str(staged), "--accelerator", accelerator],
            check=True,
        )
        return str(meta["id"])


def status(kernel: str) -> None:
    subprocess.run([_kaggle(), "kernels", "status", kernel], check=True)


def output(kernel: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [_kaggle(), "kernels", "output", kernel, "-p", str(destination), "-o"], check=True
    )
