"""The independent test set: which public images it holds and how they were chosen.

The test set measures every bugcrop model, so nothing that trains or tunes a model may
come near it:

* every image comes from a leakage group (iNaturalist observer, museum dataset, iBOL photo
  plate, Commons author, external dataset) that no training or development image uses;
* some trap datasets are reserved for testing as a whole, so they measure how well a model
  handles traps it has never seen;
* copies of earlier images (the same photo published twice) are rejected.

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
    """A slice of the test set: ``quota`` images of one domain drawn by ``find``.

    A part that ``fills`` another has no quota of its own: its candidates are further
    reserves of that part, used in order once the part's own candidates run out.
    """

    domain: str
    name: str
    quota: int
    find: Finder
    fills: str = ""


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

    def commons(domain: str, *categories: str, per_group: int, depth: int = 2) -> Finder:
        return lambda n, rng, ex: sources.commons(
            domain, n, rng, categories, exclude=ex, per_group=per_group, depth=depth
        )

    def archive(domain: str, source: Archive, scan: int) -> Finder:
        return lambda n, rng, _ex: sources.archive(domain, n, rng, source, cap=CAP, scan=scan)

    return (
        Part("pinned", "museum insects", 45, gbif("pinned", taxa=("Insecta",), **museum)),
        Part(
            "drawer",
            "drawers",
            35,
            commons(
                "drawer",
                "Insect collection cases",
                "Insect collection drawers",
                "Beetle collections",
                "Riker mount",
                per_group=3,
            ),
        ),
        Part(
            "drawer",
            "more drawers",
            0,
            commons(
                "drawer",
                "Lepidoptera collections",
                "Coleoptera collections",
                "Hemiptera collections",
                "Insect collections in Japan",
                per_group=3,
                depth=0,
            ),
            fills="drawers",
        ),
        Part("field", "iNaturalist", 50, gbif("field", taxa=("Insecta", "Arachnida"), **observer)),
        Part("trap", "AMI light traps", 18, archive("trap", AMI_TRAPS, scan=200)),
        Part("trap", "yellow glue traps", 10, archive("trap", YELLOW_GLUE, scan=225)),
        Part("trap", "pitfall traps", 12, archive("trap", PITFALL, scan=150)),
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

    A part that fills another draws as many candidates as that part.

    Writes ``candidates.jsonl`` (in the order ``fetch`` uses them) and ``holdout.json``: the
    groups of every candidate, reserves included, which training must never use. The list
    is written after each part, and parts already in it are kept, so an interrupted run
    resumes; delete the file to draw again.
    """
    path = out / "candidates.jsonl"
    done = read_jsonl(path) if path.exists() else []
    taken = set(earlier) | {r["group"] for r in done if not r["group"].startswith("zenodo:")}
    out.mkdir(parents=True, exist_ok=True)
    all_parts = list(chosen or parts())
    quotas = {p.name: p.quota for p in all_parts}
    for part in all_parts:
        if any(r["part"] == part.name for r in done):
            continue
        rng = random.Random(f"{seed}:{part.domain}:{part.name}")
        quota = quotas[part.fills] if part.fills else part.quota
        found = part.find(POOL * quota, rng, frozenset(taken))
        print(f"{part.domain:9} {part.name:22} {len(found):4} candidates for {quota}", flush=True)
        done += [{"part": part.name, "rank": i, **asdict(c)} for i, c in enumerate(found)]
        taken.update(c.group for c in found if not c.group.startswith("zenodo:"))
        write_jsonl(path, done)
    order = {p.name: i for i, p in enumerate(all_parts)}
    rows = sorted(done, key=lambda r: (order.get(r["part"], len(order)), r["rank"]))
    write_jsonl(path, rows)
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


def fingerprints_of(folder: Path, cache: Path) -> list[tuple[str, images.Fingerprint]]:
    """Return ``(file stem, fingerprint)`` of the images in ``folder``, cached in ``cache``."""
    if cache.exists():
        lines = cache.read_text().splitlines()
        return [
            (n, images.Fingerprint.from_text(t)) for n, _, t in (x.partition(" ") for x in lines)
        ]
    found: list[tuple[str, images.Fingerprint]] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in sources.IMAGE_SUFFIXES:
            with Image.open(path) as image:
                found.append((path.stem, images.fingerprint(ImageOps.exif_transpose(image))))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("".join(f"{n} {f.to_text()}\n" for n, f in found))
    return found


def fetch(
    out: Path,
    work: Path,
    earlier: list[tuple[str, images.Fingerprint]],
    download: Callable[[str], bytes] | None = None,
) -> list[dict[str, Any]]:
    """Download candidates in order until every part reaches its quota.

    Images listed in ``replaced.json`` (the reviewer's decisions under the replacement
    rules, with their reasons) are rejected without looking at them again.

    Writes ``images.jsonl``: each candidate with its ``status`` (``test``, ``reserve`` or
    ``rejected: <reason>``) and, for test images, file name, size and hashes. Test images go
    to ``work/images``; every download is also kept in ``work/downloads``, so running the
    command again (after an interruption, or with new rules) downloads nothing twice.
    """
    get = download or Downloader()
    quotas = {p.name: p.quota for p in parts() if not p.fills}
    target = {p.name: p.fills or p.name for p in parts()}
    rows = read_jsonl(out / "candidates.jsonl")
    replaced = replacements(out)
    accepted: dict[str, int] = {}
    seen = list(earlier)
    image_dir, downloads = work / "images", work / "downloads"
    for folder in (image_dir, downloads):
        folder.mkdir(parents=True, exist_ok=True)
    result: list[dict[str, Any]] = []
    for row in rows:
        row = {k: v for k, v in row.items() if k in CANDIDATE_KEYS}
        part = target.get(str(row["part"]), str(row["part"]))
        if accepted.get(part, 0) >= quotas.get(part, 0):
            result.append({**row, "status": "reserve"})
            continue
        if row["id"] in replaced:
            result.append({**row, "status": f"rejected: {replaced[row['id']]}"})
            continue
        kept = downloads / str(row["id"])
        try:
            if not kept.exists():
                kept.write_bytes(get(str(row["url"])))
            checked = images.check(kept.read_bytes())
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            result.append({**row, "status": f"rejected: {error}"[:200]})
            continue
        twin = next((n for n, f in seen if images.same_photo(checked.fingerprint, f)), None)
        if twin is not None:
            result.append({**row, "status": f"rejected: same photo as {twin}"})
            continue
        name = f"{row['id']}{checked.extension}"
        (image_dir / name).write_bytes(checked.data)
        seen.append((str(row["id"]), checked.fingerprint))
        accepted[part] = accepted.get(part, 0) + 1
        result.append(
            {
                **row,
                "status": "test",
                "file": name,
                "width": checked.width,
                "height": checked.height,
                "sha256": hashlib.sha256(checked.data).hexdigest(),
                "dhash": f"{checked.fingerprint.dhash:016x}",
            }
        )
    tested = {str(r["file"]) for r in result if r["status"] == "test"}
    for path in image_dir.iterdir():
        if path.name not in tested:
            path.unlink()  # a test image under earlier rules, now a reserve or rejected
    write_jsonl(out / "images.jsonl", result)
    for part, quota in quotas.items():
        print(f"{part:22} {accepted.get(part, 0):3} of {quota}", flush=True)
    return result


def replacements(out: Path) -> dict[str, str]:
    """Return the reviewer's replacements, ``{image id: reason}``, from ``replaced.json``."""
    path = out / "replaced.json"
    if not path.exists():
        return {}
    data: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))["replaced"]
    return data


CANDIDATE_KEYS = {"part", "rank", *(f.name for f in fields(Candidate))}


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
