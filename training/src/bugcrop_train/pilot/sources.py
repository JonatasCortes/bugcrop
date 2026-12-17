"""Public image sources for the pilot, one adapter per kind of source.

* GBIF occurrence search: iNaturalist field photos, museum specimens, iBOL lab photos and
  herbarium sheets, filtered to CC0, CC BY and CC BY-NC.
* Wikimedia Commons categories: drawers, collection cases and light traps, which GBIF
  barely covers.
* A local folder: a Kaggle dataset mounted in the notebook (sticky traps).

Every adapter yields :class:`Candidate` records; nothing is downloaded here.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

USER_AGENT = "bugcrop-train/0.1 (+https://github.com/JonatasCortes/bugcrop)"
GBIF = "https://api.gbif.org/v1"
COMMONS = "https://commons.wikimedia.org/w/api.php"
INATURALIST = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"  # iNaturalist research-grade observations
IBOL = "040c5662-da76-4782-a48e-cdea1892d14c"  # International Barcode of Life project
GBIF_LICENSES = ("CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class Candidate:
    id: str  # stable, filesystem-safe
    scenario: str
    source: str
    url: str  # http(s) URL or local path
    license: str
    credit: str
    group: str  # leakage group: images of one observation never span splits


def get_json(url: str, params: dict[str, Any], retries: int = 3) -> Any:
    query = urllib.parse.urlencode(params, doseq=True)
    # ``url`` is always one of the https API constants of this module.
    request = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": USER_AGENT})  # noqa: S310
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                return json.load(response)
        except (OSError, ValueError):  # ValueError: an HTML error page instead of JSON
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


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
    data = get_json(f"{GBIF}/species/match", query)
    if data.get("matchType") != "EXACT":
        raise ValueError(f"GBIF has no exact match for {name!r}: {data.get('matchType')}")
    return int(data["usageKey"])


def _gbif_image(key: str, media: list[dict[str, Any]]) -> str | None:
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


def _gbif_candidate(scenario: str, record: dict[str, Any]) -> Candidate | None:
    key = str(record.get("key"))
    url = _gbif_image(key, list(record.get("media", [])))
    if url is None:
        return None
    credit = record.get("rightsHolder") or record.get("recordedBy") or ""
    return Candidate(
        id=f"gbif-{key}",
        scenario=scenario,
        source=f"gbif:{record.get('datasetKey', '')}",
        url=url,
        license=str(record.get("license", "")),
        credit=str(credit),
        group=f"gbif-{key}",
    )


def gbif(
    scenario: str,
    count: int,
    rng: random.Random,
    *,
    taxa: tuple[str, ...] = (),
    spread: str = "familyKey",
    per_page: int = 5,
    workers: int = 8,
    **filters: str,
) -> list[Candidate]:
    """Sample ``count`` occurrences with images, spread evenly over a facet.

    Each draw picks one value of the ``spread`` facet uniformly (an institution with
    ``datasetKey``, a family with ``familyKey``) and takes a few records from a random
    small page of it. Every institution or family then has the same chance, instead of the
    largest dominating, and small offsets keep GBIF fast (deep pages take ~30 s each).
    """
    params: dict[str, Any] = {"mediaType": "StillImage", "license": list(GBIF_LICENSES), **filters}
    if taxa:
        params["taxonKey"] = [gbif_taxon(name) for name in taxa]
    facets = get_json(
        f"{GBIF}/occurrence/search",
        {**params, "limit": 0, "facet": spread, "facetLimit": 1000},
    )["facets"]
    values: list[tuple[str, int]] = [
        (str(c["name"]), int(c["count"])) for f in facets for c in f.get("counts", [])
    ]
    if not values:
        return []
    limit = 20
    draws: list[tuple[dict[str, Any], float]] = []
    for _ in range(2 * count // per_page + 4):
        value, size = rng.choice(values)
        offset = rng.randrange(max(1, min(size, 1000) - limit + 1))
        draws.append(({**params, spread: value, "limit": limit, "offset": offset}, rng.random()))

    def fetch(draw: tuple[dict[str, Any], float]) -> list[dict[str, Any]]:
        query, seed = draw
        try:
            records: list[dict[str, Any]] = get_json(f"{GBIF}/occurrence/search", query)["results"]
        except OSError:
            return []
        random.Random(seed).shuffle(records)
        return records

    seen: set[str] = set()
    found: list[Candidate] = []
    with ThreadPoolExecutor(workers) as pool:
        for records in pool.map(fetch, draws):
            taken = 0
            for record in records:
                candidate = _gbif_candidate(scenario, record)
                if candidate is None or candidate.id in seen:
                    continue
                seen.add(candidate.id)
                found.append(candidate)
                taken += 1
                if taken >= per_page:
                    break
    rng.shuffle(found)
    return found[:count]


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
        data = get_json(COMMONS, params)
        titles += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
        if "continue" not in data:
            return titles
        params.update(data["continue"])
        time.sleep(0.2)


def commons_files(
    categories: tuple[str, ...], depth: int, enough: int, max_categories: int = 120
) -> list[tuple[str, str]]:
    """Return ``(file title, root category)`` for image files under ``categories``.

    Subcategories are visited breadth first, so the closest (most relevant) come first, and
    the walk stops once ``enough`` files are found or ``max_categories`` were visited:
    Commons category trees fan out quickly.
    """
    files: dict[str, str] = {}
    seen: set[str] = set()
    frontier = deque((c, c, 0) for c in categories)
    while frontier and len(files) < enough and len(seen) < max_categories:
        category, root, level = frontier.popleft()
        if category in seen:
            continue
        seen.add(category)
        for title in _commons_members(category, "file"):
            if title.lower().endswith(IMAGE_SUFFIXES):
                files.setdefault(title, root)
        if level < depth:
            frontier.extend(
                (sub.removeprefix("Category:"), root, level + 1)
                for sub in _commons_members(category, "subcat")
            )
        time.sleep(0.1)
    return sorted(files.items())


def commons(
    scenario: str,
    count: int,
    rng: random.Random,
    categories: tuple[str, ...],
    depth: int = 2,
    width: int = 2048,
) -> list[Candidate]:
    """Sample image files from Commons categories, as renditions at most ``width`` wide."""
    files = commons_files(categories, depth, enough=5 * count)
    rng.shuffle(files)
    found: list[Candidate] = []
    for start in range(0, len(files), 50):
        if len(found) >= count:
            break
        batch = files[start : start + 50]
        data = get_json(
            COMMONS,
            {
                "action": "query",
                "titles": "|".join(title for title, _ in batch),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime",
                "iiurlwidth": width,
                "format": "json",
                "maxlag": 5,
            },
        )
        for page in data.get("query", {}).get("pages", {}).values():
            infos: list[dict[str, Any]] = page.get("imageinfo") or [{}]
            info = infos[0]
            url = info.get("thumburl") or info.get("url")
            if not url or info.get("mime") not in ("image/jpeg", "image/png"):
                continue
            meta: dict[str, Any] = info.get("extmetadata", {})
            page_id = str(page.get("pageid"))
            found.append(
                Candidate(
                    id=f"commons-{page_id}",
                    scenario=scenario,
                    source="commons",
                    url=str(url),
                    license=str(meta.get("LicenseShortName", {}).get("value", "")),
                    credit=str(meta.get("Artist", {}).get("value", ""))[:200],
                    group=f"commons-{page_id}",
                )
            )
        time.sleep(0.2)
    return found[:count]


# --------------------------------------------------------------------------- #
# Local folder (a Kaggle dataset mounted in the notebook)
# --------------------------------------------------------------------------- #


def folder(
    scenario: str,
    count: int,
    rng: random.Random,
    root: Path,
    pattern: str,
    license: str,
    credit: str,
) -> list[Candidate]:
    paths = sorted(p for p in root.glob(pattern) if p.suffix.lower() in IMAGE_SUFFIXES)
    rng.shuffle(paths)
    return [
        Candidate(
            id=f"{scenario}-{p.stem}",
            scenario=scenario,
            source=f"folder:{root.name}",
            url=str(p),
            license=license,
            credit=credit,
            group=f"{scenario}-{p.stem}",
        )
        for p in paths[:count]
    ]
