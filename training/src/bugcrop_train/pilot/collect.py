"""Scenarios, quotas and the download of their images.

Each scenario mixes one or more sources. Candidates are oversampled so that failed
downloads do not leave a scenario short; the first successes fill the reference quota and
the rest the training quota. Images are stored as JPEG (quality 92), at most 2048 px on the
long side for dense scenes (drawers, traps) and 1024 px otherwise.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import repeat
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from bugcrop_train.pilot import sources
from bugcrop_train.pilot.sources import Candidate

MAX_BYTES = 40 * 2**20
OVERSAMPLE = 1.4
STICKY_TRAPS = "CC0-1.0 (Nieuwenhuizen et al. 2019, Kaggle friso1987/yellow-sticky-traps)"
Finder = Callable[[int, random.Random], list[Candidate]]


@dataclass(frozen=True)
class Part:
    reference: int
    train: int
    find: Finder


@dataclass(frozen=True)
class Scenario:
    name: str
    max_side: int
    parts: tuple[Part, ...]


def scenarios(sticky_root: Path) -> tuple[Scenario, ...]:
    """Return the pilot's scenarios (SPEC §2.3) with their reference and training quotas."""

    def gbif(name: str, **kw: Any) -> Finder:
        return lambda n, rng: sources.gbif(name, n, rng, **kw)

    def commons(name: str, *categories: str) -> Finder:
        return lambda n, rng: sources.commons(name, n, rng, categories)

    def sticky(n: int, rng: random.Random) -> list[Candidate]:
        return sources.folder(
            "trap", n, rng, sticky_root, "**/*.jpg", STICKY_TRAPS, "A.T. Nieuwenhuizen et al."
        )

    inat = sources.INATURALIST
    # Museum records: spread over institutions rather than families.
    museum = {"basisOfRecord": "PRESERVED_SPECIMEN", "spread": "datasetKey"}
    return (
        Scenario(
            "pinned",
            1024,
            (
                Part(
                    40,
                    550,
                    gbif(
                        "pinned",
                        taxa=("Insecta",),
                        **museum,
                    ),
                ),
            ),
        ),
        Scenario("drawer", 2048, (Part(40, 200, commons("drawer", "Insect collections")),)),
        Scenario(
            "field",
            1024,
            (Part(40, 700, gbif("field", taxa=("Insecta", "Arachnida"), datasetKey=inat)),),
        ),
        Scenario(
            "trap",
            2048,
            (
                Part(25, 150, sticky),
                Part(15, 50, commons("trap", "Moth traps", "Light traps")),
            ),
        ),
        Scenario(
            "lab",
            1024,
            # iBOL also photographs algae, fungi, plants and vertebrates.
            (
                Part(
                    40,
                    450,
                    gbif("lab", taxa=("Arthropoda:phylum", "Gastropoda"), datasetKey=sources.IBOL),
                ),
            ),
        ),
        Scenario(
            "other",
            1024,
            (
                Part(
                    25,
                    400,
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
                        datasetKey=inat,
                    ),
                ),
                Part(15, 200, gbif("other", taxa=("Insecta",), datasetKey=inat, lifeStage="Larva")),
            ),
        ),
        Scenario(
            "negative",
            1024,
            (
                Part(
                    20,
                    150,
                    gbif(
                        "negative",
                        taxa=("Plantae",),
                        **museum,
                    ),
                ),
                Part(20, 150, gbif("negative", taxa=("Plantae", "Fungi"), datasetKey=inat)),
            ),
        ),
    )


@dataclass(frozen=True)
class Record:
    id: str
    scenario: str
    split: str  # "reference" or "train"
    source: str
    url: str
    license: str
    credit: str
    group: str
    file: str
    width: int
    height: int
    sha256: str


def _retry_after(error: OSError, attempt: int) -> float | None:
    """Seconds to wait before retrying after ``error``, or None if retrying is pointless."""
    if isinstance(error, urllib.error.HTTPError):
        if error.code != 429 and error.code < 500:
            return None  # gone, forbidden...: asking again will not help
        header = error.headers.get("Retry-After", "")
        if header.isdigit():
            return min(float(header), 60.0)
    return 2.0 ** (attempt + 2) * random.uniform(0.5, 1.5)  # rate limits, timeouts


def read(url: str, attempts: int = 4) -> bytes:
    """Return the bytes at ``url`` (or a local path), retrying rate limits and timeouts."""
    if not url.startswith(("http://", "https://")):
        return Path(url).read_bytes()
    # The scheme is checked above: only http(s) reaches urllib.
    request = urllib.request.Request(url, headers={"User-Agent": sources.USER_AGENT})  # noqa: S310
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
                data: bytes = response.read(MAX_BYTES + 1)
        except OSError as error:
            wait = _retry_after(error, attempt)
            if wait is None or attempt == attempts - 1:
                raise
            time.sleep(wait)
        else:
            if len(data) > MAX_BYTES:
                raise ValueError("image too large")
            return data
    raise AssertionError("unreachable")


def store(data: bytes, path: Path, max_side: int) -> tuple[int, int]:
    """Decode, orient, convert to RGB, shrink to ``max_side`` and save as JPEG."""
    with Image.open(io.BytesIO(data)) as source:
        source.draft("RGB", (max_side, max_side))  # cheap JPEG downscale while decoding
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=92)
    return image.size


def _reason(error: Exception) -> str:
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    return type(error).__name__


def _download(candidate: Candidate, out: Path, max_side: int) -> tuple[Candidate, Any]:
    try:
        data = read(candidate.url)
        size = store(data, out / "images" / f"{candidate.id}.jpg", max_side)
    except Exception as error:  # any broken URL or image just skips the candidate
        return candidate, error
    return candidate, (size, hashlib.sha256(data).hexdigest())


def collect(out: Path, scale: float = 1.0, seed: int = 0, workers: int = 16) -> list[Record]:
    """Find, download and split the images of every scenario into ``out``."""
    rng = random.Random(seed)
    sticky_root = next(Path("/kaggle/input").glob("**/stickytraps"), Path("/nonexistent"))
    records: list[Record] = []
    failures = 0
    for scenario in scenarios(sticky_root):
        for part in scenario.parts:
            want_ref = max(1, round(part.reference * scale))
            want_train = max(1, round(part.train * scale))
            try:
                candidates = part.find(math.ceil((want_ref + want_train) * OVERSAMPLE), rng)
            except (OSError, ValueError, KeyError) as error:
                # One unreachable source must not sink the other scenarios.
                print(f"[collect] {scenario.name}: source failed ({error!r})", flush=True)
                continue
            with ThreadPoolExecutor(workers) as pool:
                results = list(
                    pool.map(_download, candidates, repeat(out), repeat(scenario.max_side))
                )
            ok = 0
            reasons: Counter[str] = Counter()
            for candidate, result in results:
                if isinstance(result, Exception):
                    failures += 1
                    reasons[_reason(result)] += 1
                    continue
                if ok >= want_ref + want_train:
                    (out / "images" / f"{candidate.id}.jpg").unlink(missing_ok=True)
                    continue
                (width, height), digest = result
                split = "reference" if ok < want_ref else "train"
                records.append(
                    Record(
                        **asdict(candidate),
                        split=split,
                        file=f"images/{candidate.id}.jpg",
                        width=width,
                        height=height,
                        sha256=digest,
                    )
                )
                ok += 1
            print(
                f"[collect] {scenario.name}: {ok}/{want_ref + want_train} images "
                f"from {len(candidates)} candidates"
                + (f"; failed: {dict(reasons.most_common())}" if reasons else ""),
                flush=True,
            )
    records = _dedupe(records)
    write_records(out, records)
    print(f"[collect] {len(records)} images, {failures} failed downloads", flush=True)
    return records


def fetch(
    out: Path, records_path: Path, split: str | None = None, workers: int = 16
) -> list[Record]:
    """Download again the images of an earlier run's ``records_path`` into ``out``.

    Same images, same splits and leakage groups, so a new run never trains on the reviewed
    reference. Images that can no longer be downloaded are left out, and counted.
    """
    sticky_root = next(Path("/kaggle/input").glob("**/stickytraps"), Path("/nonexistent"))
    max_side = {s.name: s.max_side for s in scenarios(sticky_root)}
    text = records_path.read_text(encoding="utf-8")
    wanted = [Record(**json.loads(line)) for line in text.splitlines() if line]
    wanted = [r for r in wanted if split is None or r.split == split]

    def download(record: Record) -> Record | Exception:
        try:
            width, height = store(read(record.url), out / record.file, max_side[record.scenario])
        except Exception as error:  # a vanished image is skipped, like in collect
            return error
        return replace(record, width=width, height=height)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(download, wanted))
    records = [r for r in results if isinstance(r, Record)]
    reasons = Counter(_reason(r) for r in results if isinstance(r, Exception))
    write_records(out, records)
    print(
        f"[fetch] {len(records)}/{len(wanted)} images"
        + (f"; failed: {dict(reasons.most_common())}" if reasons else ""),
        flush=True,
    )
    return records


def _dedupe(records: list[Record]) -> list[Record]:
    seen: set[str] = set()
    unique: list[Record] = []
    for record in records:
        if record.sha256 not in seen:
            seen.add(record.sha256)
            unique.append(record)
    return unique


def write_records(out: Path, records: list[Record]) -> None:
    lines = [json.dumps(asdict(r), ensure_ascii=False) for r in records]
    (out / "images.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_records(out: Path) -> list[Record]:
    text = (out / "images.jsonl").read_text(encoding="utf-8")
    return [Record(**json.loads(line)) for line in text.splitlines() if line]
