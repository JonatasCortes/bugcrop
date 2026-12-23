"""Public image sources. Each one yields :class:`Candidate` records; nothing is downloaded.

* GBIF occurrence search: iNaturalist observations, museum specimens, iBOL lab photos and
  herbarium sheets, restricted to CC0, CC BY and CC BY-NC.
* Wikimedia Commons categories: drawers, collection cases and light traps, which GBIF
  barely covers.
* Images inside zip archives on Zenodo, read remotely, with the dataset's own human
  annotations used to count the organisms in each image.

Every candidate carries a **leakage group**: images that share one (the same iNaturalist
observer, museum dataset, iBOL photo plate, Commons author or external dataset) must never
end up on both sides of a train/test split.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
import time
import xml.etree.ElementTree as ET  # archives from known Zenodo records
from collections import Counter, deque
from collections.abc import Callable, Container, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from bugcrop_train import net

if TYPE_CHECKING:
    import zipfile

GBIF = "https://api.gbif.org/v1"
COMMONS = "https://commons.wikimedia.org/w/api.php"
ZENODO = "https://zenodo.org/api/records"
INATURALIST = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"  # iNaturalist research-grade observations
IBOL = "040c5662-da76-4782-a48e-cdea1892d14c"  # International Barcode of Life project
GBIF_LICENSES = ("CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class Candidate:
    id: str  # stable and filesystem-safe
    domain: str
    source: str  # "gbif:<dataset key>", "commons" or "zenodo:<record>"
    url: str  # http(s) URL, or "zip+<archive URL>#<member>" for a file inside an archive
    license: str
    credit: str
    group: str  # leakage group
    count: int | None = None  # organisms in the source's own human annotation, if any


# --------------------------------------------------------------------------- #
# Leakage groups of GBIF records
# --------------------------------------------------------------------------- #


def by_dataset(record: dict[str, Any]) -> str:
    """Museum specimens: one institution's photos share setup, lighting and labels."""
    return f"gbif-dataset:{record.get('datasetKey', '')}"


def by_observer(record: dict[str, Any]) -> str:
    """iNaturalist: one observer's photos share camera, habits and often the same place."""
    name = str(record.get("recordedBy") or record.get("rightsHolder") or "").strip().casefold()
    return f"inat-observer:{name}" if name else f"gbif:{record.get('key')}"


def by_plate(record: dict[str, Any]) -> str:
    """iBOL: specimens are photographed in series, numbered within a project or plate.

    The catalogue number without its last part names the series: ``CBG-B24669-G07`` is
    well G07 of plate ``CBG-B24669``, ``DZMB_HET_0150`` is specimen 150 of ``DZMB_HET``.
    """
    catalog = str(record.get("catalogNumber") or "")
    series = re.sub(r"[-_][^-_]*$", "", catalog)
    return f"ibol-plate:{series}" if series != catalog else f"gbif:{record.get('key')}"


def by_author(credit: str) -> str:
    """Commons: one author's uploads usually come from the same collection or trap."""
    text = re.sub(r"<[^>]+>", " ", html.unescape(credit))
    name = " ".join(text.split()).casefold()
    return f"commons-author:{name}" if name else "commons-author:unknown"


# --------------------------------------------------------------------------- #
# GBIF
# --------------------------------------------------------------------------- #


def gbif_taxon(name: str) -> int:
    """Resolve a scientific name to its GBIF backbone key (exact matches only).

    ``name`` may carry its rank after a colon (``"Arthropoda:phylum"``): GBIF only matches
    some higher taxa exactly when told their rank.
    """
    name, _, rank = name.partition(":")
    query = {"name": name, "strict": "true"} | ({"rank": rank.upper()} if rank else {})
    data = net.get_json(f"{GBIF}/species/match", query)
    if data.get("matchType") != "EXACT":
        raise ValueError(f"GBIF has no exact match for {name!r}: {data.get('matchType')}")
    return int(data["usageKey"])


def gbif_image(key: str, media: Iterable[dict[str, Any]]) -> str | None:
    """Return a URL of the record's first image, at most 1024 px on the long side.

    Museum originals often weigh tens of megabytes or come from slow servers, so they go
    through GBIF's image cache, which resizes them; iNaturalist serves a 1024 px rendition
    itself.
    """
    for item in media:
        url = str(item.get("identifier") or "")
        if item.get("type") != "StillImage" or not url.startswith("http"):
            continue
        if "inaturalist-open-data" in url:
            return url.replace("/original.", "/large.")
        digest = hashlib.md5(url.encode(), usedforsecurity=False).hexdigest()
        return f"{GBIF}/image/cache/fit-in/1024x1024/occurrence/{key}/media/{digest}"
    return None


def gbif_candidate(domain: str, record: dict[str, Any], group: str) -> Candidate | None:
    key = str(record.get("key"))
    url = gbif_image(key, list(record.get("media", [])))
    if url is None:
        return None
    credit = record.get("rightsHolder") or record.get("recordedBy") or ""
    return Candidate(
        id=f"gbif-{key}",
        domain=domain,
        source=f"gbif:{record.get('datasetKey', '')}",
        url=url,
        license=str(record.get("license", "")),
        credit=str(credit),
        group=group,
    )


def gbif(
    domain: str,
    count: int,
    rng: random.Random,
    *,
    group: Callable[[dict[str, Any]], str],
    exclude: Container[str] = (),
    taxa: tuple[str, ...] = (),
    spread: str = "familyKey",
    per_group: int = 1,
    per_draw: int = 1,
    rounds: int = 3,
    workers: int = 8,
    **filters: str,
) -> list[Candidate]:
    """Sample ``count`` occurrences with images, at most ``per_group`` per leakage group.

    The values of the ``spread`` facet (families, or institutions with ``datasetKey``) are
    visited in random order, one random page of 20 records each, and at most ``per_draw``
    records are taken from a page: every family or institution then has the same chance
    instead of the largest dominating, and a handful of families cannot fill the sample.
    Small offsets keep GBIF fast (deep pages take ~30 s each). Records whose group is in
    ``exclude`` are skipped.
    """
    params: dict[str, Any] = {"mediaType": "StillImage", "license": list(GBIF_LICENSES), **filters}
    if taxa:
        params["taxonKey"] = [gbif_taxon(name) for name in taxa]
    facets = net.get_json(
        f"{GBIF}/occurrence/search",
        {**params, "limit": 0, "facet": spread, "facetLimit": 1000},
    )["facets"]
    values = [(str(c["name"]), int(c["count"])) for f in facets for c in f.get("counts", [])]
    limit = 20
    draws: list[dict[str, Any]] = []
    for _ in range(rounds):
        rng.shuffle(values)
        for value, size in values:
            offset = rng.randrange(max(1, min(size, 1000) - limit + 1))
            draws.append({**params, spread: value, "limit": limit, "offset": offset})

    def fetch(query: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            records: list[dict[str, Any]] = net.get_json(f"{GBIF}/occurrence/search", query)[
                "results"
            ]
        except OSError:
            return []
        return records

    taken: Counter[str] = Counter()
    seen: set[str] = set()
    found: list[Candidate] = []
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(draws), 4 * workers):
            for records in pool.map(fetch, draws[start : start + 4 * workers]):
                rng.shuffle(records)
                drawn = 0
                for record in records:
                    if drawn >= per_draw:
                        break
                    name = group(record)
                    if name in exclude or taken[name] >= per_group:
                        continue
                    candidate = gbif_candidate(domain, record, name)
                    if candidate is None or candidate.id in seen:
                        continue
                    seen.add(candidate.id)
                    taken[name] += 1
                    drawn += 1
                    found.append(candidate)
            if len(found) >= count:
                break
    return found[:count]


def gbif_records(keys: Iterable[str], workers: int = 8) -> Iterator[dict[str, Any]]:
    """Yield the GBIF occurrence records with the given keys (missing ones are skipped)."""

    def fetch(key: str) -> dict[str, Any] | None:
        try:
            record: dict[str, Any] = net.get_json(f"{GBIF}/occurrence/{key}")
        except OSError:
            return None
        return record

    with ThreadPoolExecutor(workers) as pool:
        yield from (r for r in pool.map(fetch, keys) if r is not None)


# --------------------------------------------------------------------------- #
# Wikimedia Commons
# --------------------------------------------------------------------------- #


def _commons_members(category: str, kind: str) -> list[str]:
    titles: list[str] = []
    params: dict[str, Any] = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmtype": kind,
        "cmlimit": 500,
        "format": "json",
        "maxlag": 5,
    }
    while True:
        data = net.get_json(COMMONS, params)
        titles += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
        if "continue" not in data:
            return titles
        params.update(data["continue"])
        time.sleep(0.2)


def commons_files(categories: Iterable[str], depth: int, max_categories: int = 150) -> list[str]:
    """Return the titles of image files under ``categories`` and their subcategories.

    Subcategories are visited breadth first, so the closest (most relevant) come first, and
    the walk stops after ``max_categories``: Commons category trees fan out quickly.
    """
    files: dict[str, None] = {}
    seen: set[str] = set()
    frontier = deque((c, 0) for c in categories)
    while frontier and len(seen) < max_categories:
        category, level = frontier.popleft()
        if category in seen:
            continue
        seen.add(category)
        for title in _commons_members(category, "file"):
            if title.lower().endswith(IMAGE_SUFFIXES):
                files.setdefault(title)
        if level < depth:
            frontier.extend(
                (sub.removeprefix("Category:"), level + 1)
                for sub in _commons_members(category, "subcat")
            )
        time.sleep(0.1)
    return sorted(files)


def commons(
    domain: str,
    count: int,
    rng: random.Random,
    categories: tuple[str, ...],
    *,
    exclude: Container[str] = (),
    per_group: int = 1,
    depth: int = 2,
    width: int = 2048,
) -> list[Candidate]:
    """Sample image files from Commons categories, as renditions at most ``width`` wide."""
    files = commons_files(categories, depth)
    rng.shuffle(files)
    taken: Counter[str] = Counter()
    found: list[Candidate] = []
    for start in range(0, len(files), 50):
        if len(found) >= count:
            break
        data = net.get_json(
            COMMONS,
            {
                "action": "query",
                "titles": "|".join(files[start : start + 50]),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime",
                "iiurlwidth": width,
                "format": "json",
                "maxlag": 5,
            },
        )
        pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p["title"])
        for page in pages:
            infos: list[dict[str, Any]] = page.get("imageinfo") or [{}]
            info = infos[0]
            url = info.get("thumburl") or info.get("url")
            if not url or info.get("mime") not in ("image/jpeg", "image/png"):
                continue
            meta: dict[str, Any] = info.get("extmetadata", {})
            credit = str(meta.get("Artist", {}).get("value", ""))
            group = by_author(credit)
            if group in exclude or taken[group] >= per_group:
                continue
            taken[group] += 1
            found.append(
                Candidate(
                    id=f"commons-{page.get('pageid')}",
                    domain=domain,
                    source="commons",
                    url=str(url),
                    license=str(meta.get("LicenseShortName", {}).get("value", "")),
                    credit=re.sub(r"<[^>]+>", "", html.unescape(credit)).strip()[:200],
                    group=group,
                )
            )
        time.sleep(0.2)
    return found[:count]


# --------------------------------------------------------------------------- #
# Images inside zip archives on Zenodo
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Member:
    """An image inside an archive, with its organism count and a stratum to spread over."""

    name: str
    count: int
    stratum: str = ""


Lister = Callable[["zipfile.ZipFile", random.Random], Iterator[Member]]


@dataclass(frozen=True)
class Archive:
    record: str  # Zenodo record id
    file: str  # file name inside the record
    license: str
    credit: str
    members: Lister
    slug: str  # short name used in candidate ids

    @property
    def url(self) -> str:
        return f"{ZENODO}/{self.record}/files/{self.file.replace(' ', '%20')}/content"

    @property
    def group(self) -> str:
        return f"zenodo:{self.record}"


def _images(zf: zipfile.ZipFile, folder: str, rng: random.Random) -> list[str]:
    names = [
        n
        for n in zf.namelist()
        if n.startswith(folder)
        and not n.startswith("__MACOSX")
        and n.lower().endswith(IMAGE_SUFFIXES)
    ]
    names.sort()
    rng.shuffle(names)
    return names


def ami_traps(zf: zipfile.ZipFile, rng: random.Random) -> Iterator[Member]:
    """AMI-Traps: moth-trap camera images with YOLO boxes; strata are the regions."""
    root = "ami_traps/ami_traps_dataset/"
    for name in _images(zf, f"{root}images/", rng):
        stem = PurePosixPath(name).stem
        try:
            labels = zf.read(f"{root}labels/{stem}.txt").decode()
            meta = json.loads(zf.read(f"{root}metadata/{stem}.json"))
        except KeyError:
            continue
        count = sum(1 for line in labels.splitlines() if line.strip())
        yield Member(name, count, str(meta.get("region", "")))


def pascal_voc(folder: str) -> Lister:
    """Images with one Pascal VOC ``.xml`` file of boxes next to each."""

    def members(zf: zipfile.ZipFile, rng: random.Random) -> Iterator[Member]:
        for name in _images(zf, folder, rng):
            xml = str(PurePosixPath(name).with_suffix(".xml"))
            try:
                tree = ET.fromstring(zf.read(xml))  # noqa: S314
            except KeyError:
                continue
            yield Member(name, len(tree.findall("object")))

    return members


def coco(annotations: str) -> Lister:
    """Images listed in one COCO ``instances`` JSON file, next to it in the archive."""

    def members(zf: zipfile.ZipFile, rng: random.Random) -> Iterator[Member]:
        data = json.loads(zf.read(annotations))
        counts = Counter(a["image_id"] for a in data["annotations"])
        folder = str(PurePosixPath(annotations).parent)
        images = sorted(data["images"], key=lambda i: i["file_name"])
        rng.shuffle(images)
        for image in images:
            yield Member(f"{folder}/{image['file_name']}", counts.get(image["id"], 0))

    return members


def archive(
    domain: str,
    count: int,
    rng: random.Random,
    source: Archive,
    *,
    cap: int,
    scan: int = 400,
    open_zip: Callable[[str], zipfile.ZipFile] = net.remote_zip,
) -> list[Candidate]:
    """Sample images with at most ``cap`` annotated organisms, spread evenly over strata.

    At most ``scan`` images are inspected (each may cost a few range requests); images are
    then taken round-robin from each stratum, in random order.
    """
    zf = open_zip(source.url)
    by_stratum: dict[str, list[Member]] = {}
    for i, member in enumerate(source.members(zf, rng)):
        if i >= scan:
            break
        if member.count <= cap:
            by_stratum.setdefault(member.stratum, []).append(member)
    queues = [deque(by_stratum[s]) for s in sorted(by_stratum)]
    chosen: list[Member] = []
    while queues and len(chosen) < count:
        for queue in list(queues):
            if queue and len(chosen) < count:
                chosen.append(queue.popleft())
            if not queue:
                queues.remove(queue)
    return [
        Candidate(
            id=f"{source.slug}-{re.sub(r'[^A-Za-z0-9._-]+', '-', PurePosixPath(m.name).stem)}",
            domain=domain,
            source=source.group,
            url=f"zip+{source.url}#{m.name}",
            license=source.license,
            credit=source.credit,
            group=source.group,
            count=m.count,
        )
        for m in chosen
    ]
