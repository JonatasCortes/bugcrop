"""Move a pilot run between machines.

Kaggle keeps at most a few hundred output files, so the run works in a scratch folder and
:func:`pack` copies only what the review and the evaluation need: the image list, the
labels, the model and the reference images in a single tar. :func:`unpack` restores the
images on the reviewer's machine.
"""

from __future__ import annotations

import shutil
import tarfile
from typing import TYPE_CHECKING

from bugcrop_train.pilot.collect import read_records

if TYPE_CHECKING:
    from pathlib import Path

ARCHIVE = "reference.tar"


def pack(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "images.jsonl", out / "images.jsonl")
    for folder in ("labels", "model"):
        if (root / folder).exists():
            (out / folder).mkdir(exist_ok=True)
            for path in (root / folder).iterdir():
                # Shards are already merged into one file per kind.
                if path.is_file() and not path.name.split(".")[0].split("-")[-1].isdigit():
                    shutil.copyfile(path, out / folder / path.name)
    with tarfile.open(out / ARCHIVE, "w") as archive:
        for record in read_records(root):
            if record.split == "reference" and (root / record.file).exists():
                archive.add(root / record.file, arcname=record.file)


def unpack(root: Path) -> None:
    """Extract the reference images next to the labels (once)."""
    archive = root / ARCHIVE
    if not archive.exists() or (root / "images").exists():
        return
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
