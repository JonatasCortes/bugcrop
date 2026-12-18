"""Command line entry point: ``bugcrop-train`` or ``python -m bugcrop_train``."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any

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
    if args.action == "push":
        kernel = kaggle.push(args.folder, user, args.accelerator, args.stage)
        print(f"Pushed {kernel}. Follow it at https://www.kaggle.com/code/{kernel}")
    elif args.action == "dataset":
        print(f"Uploaded the private dataset {kaggle.dataset(args.folder, user)}")
    elif args.action == "status":
        kaggle.status(kaggle.kernel_id(args.folder, user))
    else:
        kaggle.output(kaggle.kernel_id(args.folder, user), args.dest)


def _pilot(args: argparse.Namespace) -> None:
    from bugcrop_train.pilot import collect, evaluate, package, review, teacher, train

    if args.step == "collect":
        collect.collect(args.root, scale=args.scale, seed=args.seed)
    elif args.step == "fetch":
        collect.fetch(args.root, args.records, split=args.split)
    elif args.step == "label":
        index, total = (int(v) for v in args.shard.split("/"))
        teacher.run(
            args.root,
            shard=index,
            shards=total,
            minutes=args.minutes,
            split=args.split,
            probes=args.probes,
        )
    elif args.step == "merge":
        print(json.dumps(teacher.merge(args.root), indent=2))
    elif args.step == "train":
        onnx = train.train(
            args.root,
            size=args.size,
            epochs=args.epochs or train.MAX_EPOCHS,
            batch=args.batch,
            minutes=args.minutes,
        )
        if onnx is not None:
            print(f"[train] exported {onnx}", flush=True)
    elif args.step == "package":
        package.pack(args.root, args.out)
    elif args.step == "review":
        package.unpack(args.root)
        review.serve(args.root, port=args.port)
    elif args.step == "freeze":
        print(json.dumps(evaluate.freeze(args.root), indent=2))
    elif args.step == "tune":
        from bugcrop_train.pilot import tune

        print(tune.tune(args.root, args.raw))
    elif args.step == "debug":
        from bugcrop_train.pilot import debug

        debug.debug(args.root, args.urls)
    else:
        package.unpack(args.root)
        print(evaluate.evaluate(args.root, provider=args.provider, examples=args.examples))


def _pilot_parser(commands: Any) -> None:
    pilot = commands.add_parser("pilot", help="how small a model is good enough (phase F1)")
    steps = pilot.add_subparsers(dest="step", required=True)
    root = {"type": Path, "help": "pilot folder"}

    step = steps.add_parser("collect", help="find and download public images per scenario")
    step.add_argument("root", **root)
    step.add_argument("--scale", type=float, default=1.0, help="multiply every quota")
    step.add_argument("--seed", type=int, default=0)

    step = steps.add_parser("fetch", help="download again the images of an earlier run")
    step.add_argument("root", **root)
    step.add_argument("records", type=Path, help="that run's images.jsonl")
    step.add_argument("--split", choices=["reference", "train"], help="only this split")

    step = steps.add_parser("label", help="label the images with SAM 3 (one shard per GPU)")
    step.add_argument("root", **root)
    step.add_argument("--shard", default="0/1", help="this process's shard, e.g. 1/2")
    step.add_argument("--minutes", type=float, default=None, help="time budget")
    step.add_argument("--split", choices=["reference", "train"], help="only this split")
    step.add_argument(
        "--no-probes", dest="probes", action="store_false", help="skip the resolution probe"
    )

    step = steps.add_parser("merge", help="join the label shards and summarize the teacher")
    step.add_argument("root", **root)

    step = steps.add_parser("train", help="fine-tune RF-DETR-Seg on the labels, export ONNX")
    step.add_argument("root", **root)
    step.add_argument("--size", default="nano")
    step.add_argument(
        "--epochs", type=int, default=None, help="ceiling (default 80); stops on a plateau"
    )
    step.add_argument("--batch", type=int, default=8, help="per GPU")
    step.add_argument("--minutes", type=float, default=None, help="time budget, export included")

    step = steps.add_parser("package", help="copy what review and evaluation need")
    step.add_argument("root", **root)
    step.add_argument("out", type=Path)

    step = steps.add_parser("review", help="review the reference labels in the browser")
    step.add_argument("root", **root)
    step.add_argument("--port", type=int, default=8765)

    step = steps.add_parser("freeze", help="keep the reviewed reference apart from relabeling")
    step.add_argument("root", **root)

    step = steps.add_parser("tune", help="score the teacher's rules against the review")
    step.add_argument("root", **root)
    step.add_argument("raw", type=Path, help="raw.jsonl.gz of the reference images")

    step = steps.add_parser("debug", help="explain the teacher's detections, prompt by prompt")
    step.add_argument("root", type=Path, help="folder for the overlays")
    step.add_argument("urls", nargs="+", help="image URLs or paths")

    step = steps.add_parser("eval", help="score the model variants against the reference")
    step.add_argument("root", **root)
    step.add_argument("--provider", default="auto", choices=["auto", "cpu", "coreml", "cuda"])
    step.add_argument("--examples", type=int, default=3, help="worst images per scenario")

    pilot.set_defaults(func=_pilot)


def _parser() -> argparse.ArgumentParser:
    default_out = env.workdir() / "spike"
    parser = argparse.ArgumentParser(prog="bugcrop-train", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    kag = commands.add_parser("kaggle", help="run launchers on Kaggle (push, status, output)")
    kag.add_argument("action", choices=["push", "status", "output", "dataset"])
    kag.add_argument(
        "folder", type=Path, help="launcher folder (e.g. training/kaggle/spike) or dataset folder"
    )
    kag.add_argument("--user", default=None, help="Kaggle user name (or set KAGGLE_USERNAME)")
    kag.add_argument("--accelerator", default="NvidiaTeslaT4", help="Kaggle accelerator id")
    kag.add_argument("--dest", type=Path, default=Path("runs/kaggle"), help="where outputs go")
    kag.add_argument("--stage", default=None, help="launcher stage to run (push only)")
    kag.set_defaults(func=_kaggle)

    _pilot_parser(commands)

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
    main()
