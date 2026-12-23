from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, Any

import pytest

from _helpers import distinct_jpeg
from bugcrop_train import __main__ as cli
from bugcrop_train import sources, testset
from bugcrop_train.sources import Candidate

if TYPE_CHECKING:
    import random
    import zipfile
    from pathlib import Path


def _echo(url: str) -> bytes:
    return url.encode()


def _candidates(domain: str, n: int, group: str = "") -> list[Candidate]:
    return [
        Candidate(
            f"{domain}-{i}",
            domain,
            "gbif:x",
            f"https://x/{domain}/{i}",
            "CC0",
            "",
            group or f"g:{domain}-{i}",
        )
        for i in range(n)
    ]


def _parts() -> tuple[testset.Part, ...]:
    return (
        testset.Part("field", "field", 2, lambda n, _rng, _ex: _candidates("field", n)),
        testset.Part("trap", "traps", 1, lambda n, _rng, _ex: _candidates("trap", n, "zenodo:1")),
    )


def test_parts_add_up_to_300() -> None:
    parts = testset.parts()
    assert sum(p.quota for p in parts) == 300
    assert len({p.name for p in parts}) == len(parts)
    assert {p.domain for p in parts} == {
        "pinned",
        "drawer",
        "field",
        "trap",
        "lab",
        "other",
        "negative",
    }


def test_select_writes_candidates_and_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = testset.select(tmp_path, frozenset({"g:old"}), 7, _parts())
    assert [(r["part"], r["rank"]) for r in rows[:3]] == [("field", 0), ("field", 1), ("field", 2)]
    assert len(rows) == testset.POOL * 3
    holdout = json.loads((tmp_path / "holdout.json").read_text())
    assert holdout["datasets"] == sorted(a.group for a in testset.RESERVED)
    assert "g:field-0" in holdout["groups"]
    assert "zenodo:1" in holdout["groups"]  # not one of the reserved datasets
    assert len(testset.read_jsonl(tmp_path / "candidates.jsonl")) == len(rows)


def test_select_resumes_an_interrupted_run(tmp_path: Path) -> None:
    calls: list[str] = []

    def find(name: str, fail: bool) -> testset.Finder:
        def run(n: int, _rng: random.Random, _ex: frozenset[str]) -> list[Candidate]:
            calls.append(name)
            if fail:
                raise KeyboardInterrupt
            return _candidates(name, n)

        return run

    first = (
        testset.Part("field", "a", 1, find("a", False)),
        testset.Part("field", "b", 1, find("b", True)),
    )
    with pytest.raises(KeyboardInterrupt):
        testset.select(tmp_path, frozenset(), 7, first)
    assert {r["part"] for r in testset.read_jsonl(tmp_path / "candidates.jsonl")} == {"a"}

    second = (
        testset.Part("field", "a", 1, find("a", True)),
        testset.Part("field", "b", 1, find("b", False)),
    )
    rows = testset.select(tmp_path, frozenset(), 7, second)
    assert calls == ["a", "b", "b"]
    assert [r["part"] for r in rows] == ["a"] * 3 + ["b"] * 3


def test_select_hides_earlier_and_taken_groups(tmp_path: Path) -> None:
    seen: list[frozenset[str]] = []

    def find(n: int, _rng: random.Random, exclude: frozenset[str]) -> list[Candidate]:
        seen.append(exclude)
        return _candidates("field", n, "g:same")

    parts = (testset.Part("field", "a", 1, find), testset.Part("field", "b", 1, find))
    testset.select(tmp_path, frozenset({"g:old"}), 7, parts)
    assert seen == [frozenset({"g:old"}), frozenset({"g:old", "g:same"})]


def test_a_filling_part_draws_a_second_pool(tmp_path: Path) -> None:
    parts = (
        testset.Part("field", "a", 2, lambda n, _rng, _ex: _candidates("a", n)),
        testset.Part("field", "more a", 0, lambda n, _rng, _ex: _candidates("b", n), fills="a"),
    )
    rows = testset.select(tmp_path, frozenset(), 7, parts)
    assert [r["part"] for r in rows] == ["a"] * 6 + ["more a"] * 6


def test_earlier_groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[list[str]] = []

    def records(keys: Any) -> Any:
        keys = list(keys)
        fetched.append(keys)
        return iter(
            [
                {"key": 1, "recordedBy": "Ann"},
                {"key": 2, "catalogNumber": "CBG-B1-A01"},
            ]
        )

    monkeypatch.setattr(sources, "gbif_records", records)
    rows = [
        {"id": "gbif-1", "source": f"gbif:{sources.INATURALIST}"},
        {"id": "gbif-2", "source": f"gbif:{sources.IBOL}"},
        {"id": "gbif-3", "source": "gbif:museum"},
        {"id": "commons-4", "source": "commons", "credit": "Bo"},
        {"id": "trap-5", "source": "folder:stickytraps"},
    ]
    cache = tmp_path / "cache" / "gbif.jsonl"
    groups = testset.earlier_groups(rows, cache)
    assert {
        "inat-observer:ann",
        "ibol-plate:CBG-B1",
        "gbif-dataset:museum",
        "commons-author:bo",
        "folder:stickytraps",
        "gbif:1",
        "trap-5",
    } <= groups
    assert fetched == [["1", "2"]]
    testset.earlier_groups(rows, cache)  # second time: from the cache
    assert fetched == [["1", "2"]]


def _write_candidates(out: Path, rows: list[dict[str, Any]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    testset.write_jsonl(out / "candidates.jsonl", rows)


def test_fetch_fills_quotas_and_keeps_reserves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(testset, "parts", _parts)
    out, work = tmp_path / "data", tmp_path / "work"
    rows = [
        {"part": "field", "rank": i, **c.__dict__} for i, c in enumerate(_candidates("field", 5))
    ]
    rows += [{"part": "traps", "rank": 0, **_candidates("trap", 1)[0].__dict__}]
    _write_candidates(out, rows)
    payloads = {
        "https://x/field/0": b"broken",
        "https://x/field/1": distinct_jpeg(1),
        "https://x/field/2": distinct_jpeg(1),  # the same photo again
        "https://x/field/3": distinct_jpeg(3),
        "https://x/field/4": distinct_jpeg(4),
        "https://x/trap/0": distinct_jpeg(5),
    }
    calls: list[str] = []

    def download(url: str) -> bytes:
        calls.append(url)
        return payloads[url]

    result = testset.fetch(out, work, [], download)
    statuses = [r["status"] for r in result]
    assert statuses[0].startswith("rejected: not a readable image")
    assert statuses[1:] == ["test", "rejected: same photo as field-1", "test", "reserve", "test"]
    images = work / "images"
    assert sorted(p.name for p in images.iterdir()) == ["field-1.jpg", "field-3.jpg", "trap-0.jpg"]
    assert "https://x/field/4" not in calls
    assert result[1]["sha256"]
    assert result[1]["width"] == 450

    calls.clear()
    (images / "stale.jpg").write_bytes(b"from an earlier run")
    again = testset.fetch(out, work, [], download)  # everything comes from the cache
    assert [r["status"] for r in again] == statuses
    assert calls == []
    assert not (images / "stale.jpg").exists()


def test_fetch_applies_the_reviewers_replacements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(testset, "parts", _parts)
    out = tmp_path / "data"
    rows = [
        {"part": "field", "rank": i, **c.__dict__} for i, c in enumerate(_candidates("field", 3))
    ]
    _write_candidates(out, rows)
    (out / "replaced.json").write_text(
        json.dumps({"replaced": {"field-0": "rule 3: a herbarium sheet"}})
    )
    payloads = {f"https://x/field/{i}": distinct_jpeg(30 + i) for i in range(3)}
    result = testset.fetch(out, tmp_path / "work", [], payloads.__getitem__)
    assert [r["status"] for r in result] == ["rejected: rule 3: a herbarium sheet", "test", "test"]


def test_fetch_takes_a_filling_part_as_reserves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def parts() -> tuple[testset.Part, ...]:
        def none(_n: int, _rng: random.Random, _ex: frozenset[str]) -> list[Candidate]:
            return []

        return (
            testset.Part("field", "field", 2, none),
            testset.Part("field", "more field", 0, none, fills="field"),
        )

    monkeypatch.setattr(testset, "parts", parts)
    out = tmp_path / "data"
    rows = [{"part": "field", "rank": 0, **_candidates("field", 1)[0].__dict__}]
    rows += [
        {"part": "more field", "rank": i, **c.__dict__}
        for i, c in enumerate(_candidates("more", 3))
    ]
    _write_candidates(out, rows)
    (out / "replaced.json").write_text(json.dumps({"replaced": {"more-0": "rule 4: dense"}}))
    payloads = {"https://x/field/0": distinct_jpeg(40)}
    payloads |= {f"https://x/more/{i}": distinct_jpeg(41 + i) for i in range(3)}
    result = testset.fetch(out, tmp_path / "work", [], payloads.__getitem__)
    assert [r["status"] for r in result] == ["test", "rejected: rule 4: dense", "test", "reserve"]


def test_fetch_rejects_copies_of_earlier_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(testset, "parts", _parts)
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    (earlier / "old.jpg").write_bytes(distinct_jpeg(1))
    (earlier / "notes.txt").write_text("not an image")
    cache = tmp_path / "cache" / "prints.txt"
    prints = testset.fingerprints_of(earlier, cache)
    assert [name for name, _ in prints] == ["old"]
    assert testset.fingerprints_of(tmp_path / "missing", cache) == prints

    out = tmp_path / "data"
    _write_candidates(out, [{"part": "field", "rank": 0, **_candidates("field", 1)[0].__dict__}])
    result = testset.fetch(out, tmp_path / "work", prints, lambda _url: distinct_jpeg(1))
    assert result[0]["status"] == "rejected: same photo as old"


def test_downloader_reads_archive_members(
    pitfall_zip: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    opened: list[str] = []

    def open_zip(url: str) -> zipfile.ZipFile:
        opened.append(url)
        return zipfile.ZipFile(io.BytesIO(pitfall_zip))

    get = testset.Downloader(open_zip)
    assert get("zip+https://z/a.zip#pit/a.jpg")[:2] == b"\xff\xd8"
    assert get("zip+https://z/a.zip#pit/b.jpg")[:2] == b"\xff\xd8"
    assert opened == ["https://z/a.zip"]
    monkeypatch.setattr("bugcrop_train.net.fetch", _echo)
    assert get("https://x/y.jpg") == b"https://x/y.jpg"


def test_cli_runs_the_three_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(testset, "parts", _parts)
    payloads = {f"https://x/field/{i}": distinct_jpeg(10 + i) for i in range(6)}
    payloads |= {f"https://x/trap/{i}": distinct_jpeg(20 + i) for i in range(3)}
    monkeypatch.setattr(testset, "Downloader", lambda: payloads.__getitem__)
    earlier = tmp_path / "earlier.jsonl"
    testset.write_jsonl(earlier, [{"id": "commons-1", "source": "commons", "credit": "Bo"}])
    older = tmp_path / "older"
    older.mkdir()
    out, work = tmp_path / "data", tmp_path / "work"
    common = ["--out", str(out), "--work", str(work)]

    cli.main(["testset", "select", "--earlier", str(earlier), *common])
    cli.main(["testset", "fetch", "--earlier-images", str(older), *common])
    cli.main(["testset", "sheets", *common])

    statuses = [r["status"] for r in testset.read_jsonl(out / "images.jsonl")]
    assert statuses.count("test") == 3
    assert sorted(p.name for p in (work / "sheets").iterdir()) == ["field-1.jpg", "trap-1.jpg"]
