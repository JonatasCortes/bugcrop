"""The independent test set: which public images it holds and how they were chosen.

The test set measures every bugcrop model, so nothing that trains or tunes a model may
come near it:

* every image comes from a leakage group (iNaturalist observer, museum dataset, iBOL photo
  plate, Commons author, external dataset) that no training or development image uses;
* some trap datasets are reserved for testing as a whole, so they measure how well a model
  handles traps it has never seen;
* near-duplicates of earlier images (the same photo published twice) are rejected.

Building it takes three commands: ``select`` draws the candidates and writes the list of
held-out groups, ``fetch`` downloads them in order until each part reaches its quota (the
rest stay as ordered reserves), and ``sheets`` draws contact sheets to look them over.
"""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw, ImageOps

from bugcrop_train import images, net, sources
from bugcrop_train.sources import Archive, Candidate

if TYPE_CHECKING:
    from pathlib import Path

POOL = 3  # candidates per test image: reserves replace failed, duplicate or rejected ones
CAP = 30  # most organisms per image in sources that count them (hand annotation time)
NEAR = 6  # hash distance at or below which two images count as the same photo
Finder = Callable[[int, random.Random, frozenset[str]], list[Candidate]]

AMI_TRAPS = Archive(
    record="12554005",
    file="Archive.zip",
    license="MIT",
    credit="Jain et al. 2024, AMI dataset (ECCV 2024)",
    members=sources.ami_traps,
    slug="ami",
)
YELLOW_GLUE = Archive(
    record="7139220",
    file="PestNu - Yellow Glue Paper Traps Dataset.zip",
    license="CC-BY-4.0",
    credit="PestNu project, Yellow Glue Paper Traps Dataset (Zenodo 7139220)",
    members=sources.pascal_voc("PestNu - Yellow Glue Paper Traps Dataset/"),
    slug="pestnu",
)
PITFALL = Archive(
    record="13992496",
    file="ubc-pitfall-traps.zip",
    license="CC-BY-4.0",
    credit="UBC pitfall traps dataset (Zenodo 13992496)",
    members=sources.coco("ubc-pitfall-traps/instances_default.json"),
    slug="pitfall",
)
RESERVED = (AMI_TRAPS, YELLOW_GLUE, PITFALL)  # whole datasets that never enter training


@dataclass(frozen=True)
class Part:
    domain: str
    name: str
    quota: int
    find: Finder


def parts() -> tuple[Part, ...]:
    """Return the parts of test set v1: 300 images over seven domains."""
    inat = sources.INATURALIST
    museum: dict[str, Any] = {
        "group": sources.by_dataset,
        "spread": "datasetKey",
        "basisOfRecord": "PRESERVED_SPECIMEN",
    }
    observer: dict[str, Any] = {"group": sources.by_observer, "datasetKey": inat}

    def gbif(domain: str, **kw: Any) -> Finder:
        return lambda n, rng, ex: sources.gbif(domain, n, rng, exclude=ex, **kw)

    def commons(domain: str, *categories: str, per_group: int) -> Finder:
        return lambda n, rng, ex: sources.commons(
            domain, n, rng, categories, exclude=ex, per_group=per_group
        )

    def archive(domain: str, source: Archive, scan: int) -> Finder:
        return lambda n, rng, _ex: sources.archive(domain, n, rng, source, cap=CAP, scan=scan)

    return (
        Part("pinned", "museum insects", 45, gbif("pinned", taxa=("Insecta",), **museum)),
        Part("drawer", "drawers", 35, commons("drawer", "Insect collections", per_group=3)),
        Part("field", "iNaturalist", 50, gbif("field", taxa=("Insecta", "Arachnida"), **observer)),
        Part("trap", "AMI light traps", 14, archive("trap", AMI_TRAPS, scan=150)),
        Part("trap", "yellow glue traps", 10, archive("trap", YELLOW_GLUE, scan=225)),
        Part("trap", "pitfall traps", 8, archive("trap", PITFALL, scan=150)),
        Part(
            "trap",
            "Commons light traps",
            8,
            commons("trap", "Moth traps", "Light traps", per_group=2),
        ),
        Part(
            "lab",
            "iBOL",
            40,
            gbif(
                "lab",
                taxa=("Arthropoda:phylum", "Gastropoda"),
                group=sources.by_plate,
                datasetKey=sources.IBOL,
            ),
        ),
        Part(
            "other",
            "other invertebrates",
            35,
            gbif(
                "other",
                taxa=(
                    "Malacostraca",
                    "Diplopoda",
                    "Chilopoda",
                    "Gastropoda",
                    "Clitellata",
                    "Platyhelminthes",
                ),
                **observer,
            ),
        ),
        Part(
            "other", "larvae", 15, gbif("other", taxa=("Insecta",), lifeStage="Larva", **observer)
        ),
        Part("negative", "herbarium", 20, gbif("negative", taxa=("Plantae",), **museum)),
        Part(
            "negative",
            "plants and fungi",
            20,
            gbif("negative", taxa=("Plantae", "Fungi"), **observer),
        ),
    )


# --------------------------------------------------------------------------- #
# Groups of earlier images (the pilot's training and development sets)
# --------------------------------------------------------------------------- #


def earlier_groups(records: Iterable[dict[str, Any]], cache: Path) -> set[str]:
    """Return the leakage groups of earlier image records (``images.jsonl`` rows).

    iNaturalist and iBOL groups need the full GBIF record (observer, catalogue number), which
    is fetched once and kept in ``cache``.
    """
    rows = list(records)
    known: dict[str, dict[str, Any]] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            record = json.loads(line)
            known[str(record["key"])] = record
    needed = [
        r["id"].removeprefix("gbif-")
        for r in rows
        if r["source"] in (f"gbif:{sources.INATURALIST}", f"gbif:{sources.IBOL}")
        and r["id"].removeprefix("gbif-") not in known
    ]
    if needed:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("a") as out:
            for record in sources.gbif_records(needed):
                known[str(record["key"])] = record
                out.write(json.dumps(record) + "\n")
    groups: set[str] = set()
    for row in rows:
        source = str(row["source"])
        key = str(row["id"]).removeprefix("gbif-")
        if source == f"gbif:{sources.INATURALIST}":
            groups.add(sources.by_observer(known.get(key, {"key": key})))
        elif source == f"gbif:{sources.IBOL}":
            groups.add(sources.by_plate(known.get(key, {"key": key})))
        elif source.startswith("gbif:"):
            groups.add(sources.by_dataset({"datasetKey": source.removeprefix("gbif:")}))
        elif source == "commons":
            groups.add(sources.by_author(str(row.get("credit", ""))))
        else:
            groups.add(source)
        groups.add(f"gbif:{key}" if source.startswith("gbif:") else str(row["id"]))
    return groups


# --------------------------------------------------------------------------- #
# select
# --------------------------------------------------------------------------- #


def select(
    out: Path, earlier: frozenset[str], seed: int, chosen: Iterable[Part] | None = None
) -> list[dict[str, Any]]:
    """Draw ``POOL`` times the quota of candidates per part; write them and the held-out groups.

    Writes ``candidates.jsonl`` (in the order ``fetch`` uses them) and ``holdout.json``: the
    groups of every candidate, reserves included, which training must never use.
    """
    rows: list[dict[str, Any]] = []
    taken = set(earlier)
    for part in chosen or parts():
        rng = random.Random(f"{seed}:{part.domain}:{part.name}")
        found = part.find(POOL * part.quota, rng, frozenset(taken))
        print(f"{part.domain:9} {part.name:22} {len(found):4} candidates for {part.quota}")
        for rank, candidate in enumerate(found):
            rows.append({"part": part.name, "rank": rank, **asdict(candidate)})
        taken.update(c.group for c in found if not c.group.startswith("zenodo:"))
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "candidates.jsonl", rows)
    holdout = {
        "about": (
            "Leakage groups of the bugcrop test set. Training and validation images must "
            "not belong to any of them."
        ),
        "datasets": sorted(a.group for a in RESERVED),
        "groups": sorted({r["group"] for r in rows} - {a.group for a in RESERVED}),
    }
    (out / "holdout.json").write_text(json.dumps(holdout, indent=1, ensure_ascii=False) + "\n")
    return rows


# --------------------------------------------------------------------------- #
# fetch
# --------------------------------------------------------------------------- #


class Downloader:
    """Download candidate URLs, opening each remote archive once."""

    def __init__(self, open_zip: Callable[[str], zipfile.ZipFile] = net.remote_zip) -> None:
        self._open_zip = open_zip
        self._archives: dict[str, zipfile.ZipFile] = {}

    def __call__(self, url: str) -> bytes:
        if url.startswith("zip+"):
            archive, _, member = url.removeprefix("zip+").partition("#")
            if archive not in self._archives:
                self._archives[archive] = self._open_zip(archive)
            return self._archives[archive].read(member)
        return net.fetch(url)


def hashes_of(folder: Path, cache: Path) -> list[int]:
    """Return the difference hashes of the images in ``folder``, cached in ``cache``."""
    if cache.exists():
        return [int(h, 16) for h in cache.read_text().split()]
    found: list[int] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in sources.IMAGE_SUFFIXES:
            with Image.open(path) as image:
                found.append(images.dhash(ImageOps.exif_transpose(image)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(f"{h:016x}" for h in found) + "\n")
    return found


def fetch(
    out: Path,
    image_dir: Path,
    earlier_hashes: list[int],
    download: Callable[[str], bytes] | None = None,
) -> list[dict[str, Any]]:
    """Download candidates in order until every part reaches its quota.

    Writes ``images.jsonl``: each candidate with its ``status`` (``test``, ``reserve`` or
    ``rejected: <reason>``) and, for downloaded ones, file name, size and hashes. Images
    already in ``image_dir`` are reused, so an interrupted run resumes.
    """
    get = download or Downloader()
    quotas = {p.name: p.quota for p in parts()}
    rows = read_jsonl(out / "candidates.jsonl")
    accepted: dict[str, int] = {}
    seen = list(earlier_hashes)
    image_dir.mkdir(parents=True, exist_ok=True)
    result: list[dict[str, Any]] = []
    for row in rows:
        row = {k: v for k, v in row.items() if k in CANDIDATE_KEYS}
        part = str(row["part"])
        if accepted.get(part, 0) >= quotas.get(part, 0):
            result.append({**row, "status": "reserve"})
            continue
        try:
            stored = next(image_dir.glob(f"{row['id']}.*"), None)
            checked = images.check(stored.read_bytes() if stored else get(str(row["url"])))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            result.append({**row, "status": f"rejected: {error}"[:200]})
            continue
        if any(images.distance(checked.dhash, h) <= NEAR for h in seen):
            result.append({**row, "status": "rejected: near-duplicate of an earlier image"})
            continue
        name = f"{row['id']}{checked.extension}"
        if stored is None:
            (image_dir / name).write_bytes(checked.data)
        seen.append(checked.dhash)
        accepted[part] = accepted.get(part, 0) + 1
        result.append(
            {
                **row,
                "status": "test",
                "file": name,
                "width": checked.width,
                "height": checked.height,
                "sha256": _sha256(image_dir / name),
                "dhash": f"{checked.dhash:016x}",
            }
        )
    write_jsonl(out / "images.jsonl", result)
    for part, quota in quotas.items():
        print(f"{part:22} {accepted.get(part, 0):3} of {quota}")
    return result


CANDIDATE_KEYS = {"part", "rank", *(f.name for f in fields(Candidate))}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# sheets
# --------------------------------------------------------------------------- #


def sheets(out: Path, image_dir: Path, sheet_dir: Path, per_sheet: int = 20) -> list[Path]:
    """Draw contact sheets of the test images, per domain, with each image's id."""
    rows = [r for r in read_jsonl(out / "images.jsonl") if r["status"] == "test"]
    sheet_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    cell, cols = 300, 5
    for domain in dict.fromkeys(str(r["domain"]) for r in rows):
        chosen = [r for r in rows if r["domain"] == domain]
        for page, start in enumerate(range(0, len(chosen), per_sheet), 1):
            batch = chosen[start : start + per_sheet]
            rows_n = -(-len(batch) // cols)
            sheet = Image.new("RGB", (cols * cell, rows_n * (cell + 20)), "white")
            draw = ImageDraw.Draw(sheet)
            for i, row in enumerate(batch):
                x, y = (i % cols) * cell, (i // cols) * (cell + 20)
                with Image.open(image_dir / str(row["file"])) as image:
                    thumb = ImageOps.contain(image.convert("RGB"), (cell - 6, cell - 6))
                sheet.paste(thumb, (x + 3, y + 3))
                draw.text((x + 4, y + cell), str(row["id"])[:44], fill="black")
            path = sheet_dir / f"{domain}-{page}.jpg"
            sheet.save(path, quality=85)
            written.append(path)
    return written


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
