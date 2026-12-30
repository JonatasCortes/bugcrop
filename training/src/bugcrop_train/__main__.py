"""Command line of bugcrop-train.

``bugcrop-train testset select|fetch``, ``bugcrop-train dev predict|score`` and
``bugcrop-train flatbug fetch|predict|copies|score``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bugcrop_train import benchmark, devset, images, testset

DATA = Path("training/data/test-v1")
WORK = Path("runs/test-v1")
BENCHMARK = Path("runs/flatbug/val")
REFERENCE = Path("runs/pilot/pilot")
DEV = Path("runs/dev")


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

    dev = commands.add_parser(
        "dev", help="how well a model segments, on the development set"
    ).add_subparsers(dest="step", required=True)
    dev_predict = dev.add_parser("predict", help="run a model on every photo")
    dev_predict.add_argument("--images", type=Path, default=REFERENCE / "images")
    dev_predict.add_argument("--model", default="nano")
    dev_predict.add_argument("--device", default="auto")
    dev_predict.add_argument("--name", default="", help="the run's name in the report")
    dev_score = dev.add_parser("score", help="score every predictions file")
    dev_score.add_argument("--reference", type=Path, default=REFERENCE)
    for step in (dev_predict, dev_score):
        step.add_argument("--work", type=Path, default=DEV)

    flatbug = commands.add_parser(
        "flatbug", help="how well a model finds organisms on flatbug's validation split"
    ).add_subparsers(dest="step", required=True)
    for name, text in (
        ("fetch", "download the images and annotations"),
        ("predict", "run a bugcrop model on every image"),
        ("copies", "find benchmark images that are in a model's training data"),
        ("score", "score every predictions file and write the report"),
    ):
        step = flatbug.add_parser(name, help=text)
        step.add_argument("--work", type=Path, default=BENCHMARK)
    flatbug.choices["predict"].add_argument("--model", default="nano")
    flatbug.choices["predict"].add_argument("--device", default="auto")
    flatbug.choices["copies"].add_argument(
        "--manifest", type=Path, required=True, help="images.jsonl of the model's data"
    )
    flatbug.choices["score"].add_argument(
        "--exclude", type=Path, help="copies.json: benchmark images to leave out"
    )

    args = parser.parse_args(argv)
    work: Path = args.work
    if args.command == "flatbug":
        _flatbug(args, work)
    elif args.command == "dev":
        if args.step == "predict":
            devset.predict(args.images, work, args.model, args.device, args.name)
        else:
            print(devset.score(args.reference, work))
    elif args.step == "select":
        earlier: set[str] = set()
        for path in args.earlier:
            earlier |= testset.earlier_groups(
                testset.read_jsonl(path), work / "cache" / "earlier-gbif.jsonl"
            )
        testset.select(args.out, frozenset(earlier), args.seed)
    else:
        earlier_prints: list[tuple[str, images.Fingerprint]] = []
        for i, folder in enumerate(args.earlier_images):
            cache = work / "cache" / f"earlier-fingerprints-{i}.txt"
            earlier_prints += testset.fingerprints_of(folder, cache)
        testset.fetch(args.out, work, earlier_prints)


def _flatbug(args: argparse.Namespace, work: Path) -> None:
    if args.step == "fetch":
        benchmark.fetch(work)
    elif args.step == "predict":
        benchmark.predict(work, args.model, args.device)
    elif args.step == "copies":
        pairs = benchmark.copies(work, testset.read_jsonl(args.manifest))
        (work / "copies.json").write_text(json.dumps(pairs, indent=1) + "\n")
        print(f"[copies] {len(pairs)} benchmark images are in the training data")
    else:
        excluded = [a for a, _ in json.loads(args.exclude.read_text())] if args.exclude else []
        print(benchmark.score(work, excluded))


if __name__ == "__main__":
    main()
