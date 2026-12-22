"""Command line: ``bugcrop-train testset select|fetch|sheets``."""

from __future__ import annotations

import argparse
from pathlib import Path

from bugcrop_train import images, testset

DATA = Path("training/data/test-v1")
WORK = Path("runs/test-v1")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bugcrop-train")
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("testset", help="build the independent test set").add_subparsers(
        dest="step", required=True
    )

    select = test.add_parser("select", help="draw candidates and write the held-out groups")
    select.add_argument(
        "--earlier",
        type=Path,
        nargs="*",
        default=[],
        help="images.jsonl of earlier image sets to keep apart",
    )
    select.add_argument("--seed", type=int, default=2026)
    select.add_argument("--out", type=Path, default=DATA)
    select.add_argument("--work", type=Path, default=WORK)

    fetch = test.add_parser("fetch", help="download candidates until every part is full")
    fetch.add_argument(
        "--earlier-images",
        type=Path,
        nargs="*",
        default=[],
        help="folders of earlier images, to reject copies of them",
    )
    fetch.add_argument("--out", type=Path, default=DATA)
    fetch.add_argument("--work", type=Path, default=WORK)

    sheets = test.add_parser("sheets", help="draw contact sheets of the test images")
    sheets.add_argument("--out", type=Path, default=DATA)
    sheets.add_argument("--work", type=Path, default=WORK)

    args = parser.parse_args(argv)
    work: Path = args.work
    if args.step == "select":
        earlier: set[str] = set()
        for path in args.earlier:
            earlier |= testset.earlier_groups(
                testset.read_jsonl(path), work / "cache" / "earlier-gbif.jsonl"
            )
        testset.select(args.out, frozenset(earlier), args.seed)
    elif args.step == "fetch":
        earlier_prints: list[tuple[str, images.Fingerprint]] = []
        for i, folder in enumerate(args.earlier_images):
            cache = work / "cache" / f"earlier-fingerprints-{i}.txt"
            earlier_prints += testset.fingerprints_of(folder, cache)
        testset.fetch(args.out, work, earlier_prints)
    else:
        for path in testset.sheets(args.out, work / "images", work / "sheets"):
            print(path)


if __name__ == "__main__":
    main()
