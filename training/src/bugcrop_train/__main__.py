"""Command line entry point: ``bugcrop-train`` or ``python -m bugcrop_train``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from bugcrop_train import env


def _sizes(value: str) -> list[str]:
    from bugcrop_train.spike.train_bench import SIZES

    if value == "all":
        return list(SIZES)
    sizes = [s.strip() for s in value.split(",") if s.strip()]
    unknown = set(sizes) - set(SIZES)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown sizes: {', '.join(sorted(unknown))}")
    return sizes


def _record_failure(out: Path, task: str, error: BaseException, **extra: object) -> None:
    if int(os.environ.get("RANK", "0")) != 0:
        return
    out.mkdir(parents=True, exist_ok=True)
    name = "_".join(["failed", task, *map(str, extra.values())])
    payload = {"task": task, **extra, "error": f"{type(error).__name__}: {error}"}
    (out / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    traceback.print_exception(error)


def _spike_train(args: argparse.Namespace) -> None:
    from bugcrop_train.spike import train_bench

    for size in args.sizes:
        try:
            result = train_bench.bench(size, args.out, batch=args.batch)
        except Exception as error:
            _record_failure(args.out, "train", error, size=size, device=env.torch_device())
            continue
        if result is not None:
            print(f"[train] {size}: {result.images_per_second:.2f} img/s", flush=True)


def _spike_sam3(args: argparse.Namespace) -> None:
    from bugcrop_train.spike import sam3_bench

    try:
        result = sam3_bench.bench(args.out, images=args.images)
    except Exception as error:
        _record_failure(args.out, "sam3", error, device=env.torch_device())
        return
    print(f"[sam3] {result.images_per_second:.2f} img/s ({result.strategy})", flush=True)


def _spike_infer(args: argparse.Namespace) -> None:
    from bugcrop_train.spike import infer_bench

    providers = infer_bench.available() if args.providers == "auto" else args.providers.split(",")
    for size in args.sizes:
        for provider in providers:
            try:
                result = infer_bench.bench(size, provider, args.out)
            except Exception as error:
                _record_failure(args.out, "infer", error, size=size, provider=provider)
                continue
            print(f"[infer] {size} {provider}: {result.latency_ms_median} ms", flush=True)


def _spike_report(args: argparse.Namespace) -> None:
    from bugcrop_train.spike import report

    epochs = [int(e) for e in args.epochs.split(",")]
    text = report.render(args.dirs, args.images, epochs, args.label_images)
    print(text)
    if args.write:
        args.write.write_text(text, encoding="utf-8")


def _kaggle(args: argparse.Namespace) -> None:
    from bugcrop_train import kaggle_cli as kaggle

    user = kaggle.username(args.user)
    kernel = kaggle.kernel_id(args.folder, user)
    if args.action == "push":
        kernel = kaggle.push(args.folder, user, args.accelerator)
        print(f"Pushed {kernel}. Follow it at https://www.kaggle.com/code/{kernel}")
    elif args.action == "status":
        kaggle.status(kernel)
    else:
        kaggle.output(kernel, args.dest)


def _parser() -> argparse.ArgumentParser:
    default_out = env.workdir() / "spike"
    parser = argparse.ArgumentParser(prog="bugcrop-train", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    kag = commands.add_parser("kaggle", help="run launchers on Kaggle (push, status, output)")
    kag.add_argument("action", choices=["push", "status", "output"])
    kag.add_argument("folder", type=Path, help="launcher folder, e.g. training/kaggle/spike")
    kag.add_argument("--user", default=None, help="Kaggle user name (or set KAGGLE_USERNAME)")
    kag.add_argument("--accelerator", default="NvidiaTeslaT4", help="Kaggle accelerator id")
    kag.add_argument("--dest", type=Path, default=Path("runs/kaggle"), help="where outputs go")
    kag.set_defaults(func=_kaggle)

    spike = commands.add_parser("spike", help="viability benchmarks (phase F1)")
    tasks = spike.add_subparsers(dest="task", required=True)

    train = tasks.add_parser("train", help="training throughput per RF-DETR-Seg size")
    train.add_argument("--sizes", type=_sizes, default="all")
    train.add_argument("--batch", type=int, default=None, help="override the per-size batch size")
    train.add_argument("--out", type=Path, default=default_out)
    train.set_defaults(func=_spike_train)

    sam3 = tasks.add_parser("sam3", help="SAM 3 auto-labeling throughput")
    sam3.add_argument("--images", type=int, default=20)
    sam3.add_argument("--out", type=Path, default=default_out)
    sam3.set_defaults(func=_spike_sam3)

    infer = tasks.add_parser("infer", help="ONNX Runtime inference latency per size and provider")
    infer.add_argument("--sizes", type=_sizes, default="all")
    infer.add_argument("--providers", default="auto", help="'auto' or a list such as cpu,coreml")
    infer.add_argument("--out", type=Path, default=default_out)
    infer.set_defaults(func=_spike_infer)

    rep = tasks.add_parser("report", help="Markdown tables with time estimates")
    rep.add_argument("dirs", type=Path, nargs="+")
    rep.add_argument("--images", type=int, default=70_000, help="training images")
    rep.add_argument("--epochs", default="20,30,50")
    rep.add_argument("--label-images", type=int, default=80_000, help="images to auto-label")
    rep.add_argument("--write", type=Path, default=None, help="also write the report to a file")
    rep.set_defaults(func=_spike_report)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if isinstance(getattr(args, "sizes", None), str):
        args.sizes = _sizes(args.sizes)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
