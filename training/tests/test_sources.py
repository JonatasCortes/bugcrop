from __future__ import annotations

import io
import json
import random
import zipfile
from typing import TYPE_CHECKING, Any

import pytest

from _helpers import jpeg, make_zip
from bugcrop_train import sources

if TYPE_CHECKING:
    from collections.abc import Callable


def test_leakage_groups() -> None:
    assert sources.by_dataset({"datasetKey": "abc"}) == "gbif-dataset:abc"
    assert sources.by_observer({"key": 1, "recordedBy": " Ana Lima "}) == "inat-observer:ana lima"
    assert sources.by_observer({"key": 1, "rightsHolder": "X"}) == "inat-observer:x"
    assert sources.by_observer({"key": 1}) == "gbif:1"
    assert (
        sources.by_plate({"key": 1, "catalogNumber": "CBG-B24669-G07"}) == "ibol-plate:CBG-B24669"
    )
    assert sources.by_plate({"key": 1, "catalogNumber": "DZMB_HET_0150"}) == "ibol-plate:DZMB_HET"
    assert sources.by_plate({"key": 1, "catalogNumber": "AB-12"}) == "ibol-plate:AB"
    assert sources.by_plate({"key": 1, "catalogNumber": "G07"}) == "gbif:1"
    credit = '<a href="//commons.wikimedia.org/wiki/User:Jo">Jo &amp; Bo</a>'
    assert sources.by_author(credit) == "commons-author:jo & bo"
    assert sources.by_author("") == "commons-author:unknown"


def test_gbif_image_urls() -> None:
    inat = [
        {"type": "StillImage", "identifier": "https://inaturalist-open-data.s3/p/1/original.jpg"}
    ]
    assert sources.gbif_image("1", inat) == "https://inaturalist-open-data.s3/p/1/large.jpg"
    museum = [
        {"type": "Sound", "identifier": "https://x/a"},
        {"type": "StillImage", "identifier": "https://m/b.tif"},
    ]
    url = sources.gbif_image("7", museum)
    assert url is not None
    assert url.startswith(f"{sources.GBIF}/image/cache/fit-in/1024x1024/occurrence/7/media/")
    assert sources.gbif_image("7", [{"type": "StillImage", "identifier": "ftp://x"}]) is None


def _record(key: int, observer: str, dataset: str = "inat") -> dict[str, Any]:
    return {
        "key": key,
        "datasetKey": dataset,
        "recordedBy": observer,
        "license": "CC0",
        "media": [{"type": "StillImage", "identifier": f"https://m/{key}.jpg"}],
    }


def test_gbif_sampler_keeps_groups_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = {
        "f1": [_record(1, "ann"), _record(2, "ann"), _record(3, "bob")],
        "f2": [_record(4, "cid"), _record(5, "old"), _record(6, "dee")],
    }

    def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        if url.endswith("/species/match"):
            return {"matchType": "EXACT", "usageKey": 216}
        if params.get("limit") == 0:
            assert params["taxonKey"] == [216]
            return {
                "facets": [{"counts": [{"name": "f1", "count": 3}, {"name": "f2", "count": 3}]}]
            }
        return {"results": [dict(r) for r in pages[params["familyKey"]]]}

    monkeypatch.setattr("bugcrop_train.net.get_json", get_json)
    found = sources.gbif(
        "field",
        10,
        random.Random(0),
        group=sources.by_observer,
        exclude={"inat-observer:old"},
        taxa=("Insecta",),
        rounds=2,
    )
    groups = [c.group for c in found]
    assert sorted(groups) == [
        "inat-observer:ann",
        "inat-observer:bob",
        "inat-observer:cid",
        "inat-observer:dee",
    ]
    assert all(c.domain == "field" and c.source == "gbif:inat" for c in found)


def test_gbif_taxon_needs_an_exact_match(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def get_json(_url: str, params: dict[str, Any] | None = None) -> Any:
        seen.append(params or {})
        return {"matchType": "FUZZY"}

    monkeypatch.setattr("bugcrop_train.net.get_json", get_json)
    with pytest.raises(ValueError, match="no exact match"):
        sources.gbif_taxon("Arthropoda:phylum")
    assert seen[0]["rank"] == "PHYLUM"


def test_commons_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    def get_json(_url: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        if params.get("list") == "categorymembers":
            if params["cmtype"] == "subcat":
                return {"query": {"categorymembers": []}}
            files = [{"title": f"File:{i}.jpg"} for i in range(4)] + [{"title": "File:x.svg"}]
            return {"query": {"categorymembers": files}}
        pages: dict[str, Any] = {}
        for i, title in enumerate(params["titles"].split("|")):
            artist = "Old" if title == "File:3.jpg" else "Ann"
            pages[str(i)] = {
                "pageid": i,
                "title": title,
                "imageinfo": [
                    {
                        "thumburl": f"https://c/{i}.jpg",
                        "mime": "image/jpeg",
                        "extmetadata": {
                            "Artist": {"value": artist},
                            "LicenseShortName": {"value": "CC BY 4.0"},
                        },
                    }
                ],
            }
        return {"query": {"pages": pages}}

    monkeypatch.setattr("bugcrop_train.net.get_json", get_json)
    monkeypatch.setattr("time.sleep", _no_sleep)
    found = sources.commons(
        "drawer",
        5,
        random.Random(0),
        ("Insect collections",),
        exclude={"commons-author:old"},
        per_group=2,
    )
    assert len(found) == 2
    assert {c.group for c in found} == {"commons-author:ann"}
    assert found[0].license == "CC BY 4.0"


def _open(data: bytes) -> Callable[[str], zipfile.ZipFile]:
    def open_zip(_url: str) -> zipfile.ZipFile:
        return zipfile.ZipFile(io.BytesIO(data))

    return open_zip


def _no_sleep(_seconds: float) -> None:
    return None


def test_archive_coco_caps_the_count(pitfall_zip: bytes) -> None:
    source = sources.Archive(
        "1", "pit.zip", "CC-BY-4.0", "UBC", sources.coco("pit/instances_default.json"), "pit"
    )
    found = sources.archive(
        "trap", 5, random.Random(0), source, cap=30, open_zip=_open(pitfall_zip)
    )
    assert sorted((c.id, c.count) for c in found) == [("pit-a", 2), ("pit-c", 0)]
    assert all(c.group == "zenodo:1" and c.url.startswith("zip+https://zenodo.org/") for c in found)
    assert found[0].url.split("#")[1].startswith("pit/")


def test_archive_pascal_voc() -> None:
    xml = "<annotation>" + "<object><name>w</name></object>" * 3 + "</annotation>"
    data = make_zip(
        {"d/0.jpg": jpeg(), "d/0.xml": xml, "d/1.jpg": jpeg(), "__MACOSX/d/._0.jpg": b""}
    )
    source = sources.Archive("2", "g.zip", "CC-BY-4.0", "x", sources.pascal_voc("d/"), "g")
    found = sources.archive("trap", 5, random.Random(0), source, cap=30, open_zip=_open(data))
    assert [(c.id, c.count) for c in found] == [("g-0", 3)]


def test_archive_ami_spreads_over_regions() -> None:
    root = "ami_traps/ami_traps_dataset/"
    files: dict[str, bytes | str] = {}
    for i, region in enumerate(["A", "A", "A", "A", "B"]):
        files[f"{root}images/{i}.jpg"] = jpeg()
        files[f"{root}labels/{i}.txt"] = "1 0.5 0.5 0.1 0.1\n" * (i + 1)
        files[f"{root}metadata/{i}.json"] = json.dumps({"region": region})
    files[f"{root}images/9.jpg"] = jpeg()  # no labels: skipped
    source = sources.Archive("3", "a.zip", "MIT", "AMI", sources.ami_traps, "ami")
    found = sources.archive(
        "trap", 2, random.Random(0), source, cap=30, open_zip=_open(make_zip(files))
    )
    assert len(found) == 2
    assert any(c.id == "ami-4" for c in found)  # the only image of region B
    assert sources.Archive("3", "a b.zip", "MIT", "AMI", sources.ami_traps, "ami").url.endswith(
        "a%20b.zip/content"
    )
