"""Push Kaggle launchers and fetch their outputs from any OS.

Launcher folders keep ``KAGGLE_USERNAME`` as a placeholder in ``kernel-metadata.json``;
the real user name is filled in at push time, so the repository stays user-agnostic.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PLACEHOLDER = "KAGGLE_USERNAME"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"  # GPU T4 x2


def _kaggle() -> str:
    """Find the kaggle CLI: next to this Python (it is a dependency), else on PATH."""
    name = "kaggle.exe" if os.name == "nt" else "kaggle"
    beside = Path(sys.executable).parent / name
    if beside.exists():
        return str(beside)
    exe = shutil.which("kaggle")
    if exe is None:
        raise SystemExit("The kaggle CLI is not installed. Install it with: uv tool install kaggle")
    return exe


def set_stage(script: Path, stage: str) -> None:
    """Set the launcher's ``STAGE = "..."`` line, so one notebook can run several stages."""
    text = script.read_text(encoding="utf-8")
    new, count = re.subn(r'^STAGE = ".*"$', f'STAGE = "{stage}"', text, count=1, flags=re.M)
    if count != 1:
        raise SystemExit(f"{script.name} has no STAGE line to set")
    script.write_text(new, encoding="utf-8")


def username(explicit: str | None) -> str:
    name = explicit or os.environ.get("KAGGLE_USERNAME")
    if not name:
        raise SystemExit("Pass --user or set KAGGLE_USERNAME to your Kaggle user name.")
    return name


def kernel_id(folder: Path, user: str) -> str:
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    return str(meta["id"]).replace(PLACEHOLDER, user)


def push(
    folder: Path, user: str, accelerator: str = DEFAULT_ACCELERATOR, stage: str | None = None
) -> str:
    """Push a launcher and return its kernel id.

    The folder is copied to a temp folder first, with the user (and stage) filled in.
    """
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / folder.name
        shutil.copytree(folder, staged)
        meta_path = staged / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["id"] = str(meta["id"]).replace(PLACEHOLDER, user)
        meta["dataset_sources"] = [
            str(d).replace(PLACEHOLDER, user) for d in meta.get("dataset_sources", [])
        ]
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if stage is not None:
            set_stage(staged / str(meta["code_file"]), stage)
        subprocess.run(
            [_kaggle(), "kernels", "push", "-p", str(staged), "--accelerator", accelerator],
            check=True,
        )
        return str(meta["id"])


def dataset(folder: Path, user: str) -> str:
    """Upload ``folder`` as the private dataset ``<user>/<folder name>``, or a new version of it.

    For inputs a launcher needs that are not public (images already reviewed, say).
    """
    name = f"{user}/{folder.name}"
    meta = {"title": folder.name, "id": name, "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    exists = (
        subprocess.run(
            [_kaggle(), "datasets", "status", name], check=False, capture_output=True
        ).returncode
        == 0
    )
    if exists:
        command = ["datasets", "version", "-p", str(folder), "-m", "update"]
    else:
        command = ["datasets", "create", "-p", str(folder)]  # private unless --public
    subprocess.run([_kaggle(), *command], check=True)
    return name


def status(kernel: str) -> None:
    subprocess.run([_kaggle(), "kernels", "status", kernel], check=True)


def output(kernel: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [_kaggle(), "kernels", "output", kernel, "-p", str(destination), "-o"], check=True
    )
