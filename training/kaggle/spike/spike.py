"""Kaggle launcher for the viability phase (F1).

Thin by design: it installs ``bugcrop-train`` from GitHub and calls its CLI. One notebook
runs every stage, so the ``HF_TOKEN`` secret only has to be attached once (Kaggle editor:
Add-ons -> Secrets -> ``HF_TOKEN``, a Hugging Face token with access to
``facebook/sam3``). The stage is chosen when pushing:

    bugcrop-train kaggle push training/kaggle/spike --stage pilot

Runs started by the push do not receive the secret (the secrets service answers 400), so
stages that need SAM 3 are then started from the editor: Save Version -> Save & Run All.

* ``benchmarks``: training throughput per size, SAM 3 throughput, CPU inference latency.
* ``pilot-smoke``: the whole pilot on a handful of images, to catch errors cheaply.
* ``pilot``: public images labeled by SAM 3, Nano fine-tuned on them, outputs packaged
  for the review and the evaluation on the maintainer's machine.
* ``retrain``: the pilot again on the same training images (downloaded again from the
  private dataset's ``all-images.jsonl``), labeled with the rules chosen against the review,
  and Nano trained until the validation AP stops improving.
* ``teacher-raw``: SAM 3's raw detections on the reviewed reference images (from a private
  dataset), to tune the teacher's rules against the review.
* ``teacher-debug``: SAM 3's detections on ``DEBUG_IMAGES``, prompt by prompt, with
  overlays, to explain organisms the teacher misses.

Outputs go to /kaggle/working and are fetched with ``bugcrop-train kaggle output``.
"""

import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

REPO = "https://github.com/JonatasCortes/bugcrop"
REF = "spike/viability"
STAGE = "benchmarks"
OUT = "/kaggle/working/spike"
PILOT = "/kaggle/tmp/pilot"  # scratch: thousands of files, not kept
PILOT_OUT = "/kaggle/working/pilot"
START = time.monotonic()
# Kaggle ends a session at 12 h; what is left after this goes to packaging the outputs.
SESSION_MINUTES = 690
# iNaturalist photos: two damselflies "insect" scored too low, a harvestman, a mosquito, a
# stick insect, a crane fly and a mantis (thin or unusual), then two the teacher got right.
DEBUG_IMAGES = tuple(
    f"https://inaturalist-open-data.s3.amazonaws.com/photos/{photo}"
    for photo in (
        "610415407/large.jpg",
        "608319340/large.jpg",
        "426281620/large.jpg",
        "612817093/large.jpg",
        "615169284/large.jpg",
        "619158765/large.jpg",
        "716221817/large.jpg",
        "454135927/large.jpeg",
        "456561013/large.jpeg",
    )
)


def sh(*cmd: str, env: dict[str, str] | None = None) -> int:
    print("\n$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False, env=env).returncode


def cli(*args: str) -> int:
    return sh(sys.executable, "-m", "bugcrop_train", *args)


def torchrun(*args: str) -> int:
    return sh("torchrun", "--standalone", "--nproc_per_node=2", "-m", "bugcrop_train", *args)


def benchmarks() -> None:
    # 1. Training throughput on both T4s (DDP), then single-GPU references for scaling.
    torchrun("spike", "train", "--sizes", "all", "--out", OUT)
    cli("spike", "train", "--sizes", "nano,large", "--out", OUT)
    # 2. Auto-labeling throughput.
    if os.environ.get("HF_TOKEN"):
        cli("spike", "sam3", "--out", OUT)
    # 3. ONNX Runtime inference on a modest x86 CPU (4 vCPUs).
    cli("spike", "infer", "--sizes", "all", "--providers", "cpu", "--out", OUT)
    cli("spike", "report", OUT, "--write", f"{OUT}/report.md")


def label_on_both_gpus(minutes: str, root: str = PILOT, *extra: str) -> int:
    """One SAM 3 process per GPU, each on half of the images."""
    processes: list[subprocess.Popen[bytes]] = []
    for gpu in ("0", "1"):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        cmd = [sys.executable, "-m", "bugcrop_train", "pilot", "label", root]
        cmd += ["--shard", f"{gpu}/2", "--minutes", minutes, *extra]
        print("\n$", " ".join(cmd), f"(GPU {gpu})", flush=True)
        processes.append(subprocess.Popen(cmd, env=env))
    return max(p.wait() for p in processes)


def pilot(scale: str, label_minutes: str, epochs: str) -> None:
    if not os.environ.get("HF_TOKEN"):
        sys.exit("the pilot needs the HF_TOKEN secret (SAM 3 is the teacher)")
    steps: list[Callable[[], int]] = [
        lambda: cli("pilot", "collect", PILOT, "--scale", scale),
        lambda: label_on_both_gpus(label_minutes),
        lambda: cli("pilot", "merge", PILOT),
        lambda: torchrun("pilot", "train", PILOT, "--epochs", epochs),
    ]
    for step in steps:
        if step():
            print("step failed; packaging what exists", flush=True)
            break
    cli("pilot", "package", PILOT, PILOT_OUT)


def minutes_left(keep: float = 10) -> str:
    """Session minutes left, minus ``keep`` for the steps that must still run after."""
    return str(round(SESSION_MINUTES - (time.monotonic() - START) / 60 - keep))


def reference_dataset(name: str) -> Path:
    """Return ``name`` from the private dataset ``bugcrop-pilot-reference``."""
    found = next(Path("/kaggle/input").glob(f"**/bugcrop-pilot-reference/**/{name}"), None)
    if found is None:
        sys.exit(f"attach the bugcrop-pilot-reference dataset (needs {name})")
    return found


def retrain(label_minutes: str) -> None:
    """Relabel the first pilot's training images with the tuned rules and train to a plateau.

    The reviewed reference stays out: only the ``train`` split is downloaded, and the
    evaluation runs on the maintainer's machine against the frozen reference.
    """
    if not os.environ.get("HF_TOKEN"):
        sys.exit("relabeling needs the HF_TOKEN secret (SAM 3 is the teacher)")
    records = reference_dataset("all-images.jsonl")
    steps: list[Callable[[], int]] = [
        lambda: cli("pilot", "fetch", PILOT, str(records), "--split", "train"),
        lambda: label_on_both_gpus(label_minutes, PILOT, "--split", "train", "--no-probes"),
        lambda: cli("pilot", "merge", PILOT),
        lambda: torchrun("pilot", "train", PILOT, "--minutes", minutes_left()),
    ]
    for step in steps:
        if step():
            print("step failed; packaging what exists", flush=True)
            break
    cli("pilot", "package", PILOT, PILOT_OUT)


def teacher_raw() -> None:
    """SAM 3's raw detections on the reviewed reference images, to tune the teacher's rules.

    The images come from the private dataset ``bugcrop-pilot-reference`` (``images.jsonl``
    and ``reference.tar`` of a pilot run, which Kaggle unpacks), uploaded with
    ``bugcrop-train kaggle dataset``.
    """
    if not os.environ.get("HF_TOKEN"):
        sys.exit("the teacher needs the HF_TOKEN secret (SAM 3)")
    records = reference_dataset("images.jsonl")
    root = Path("/kaggle/tmp/reference")
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(records, root / "images.jsonl")
    # Kaggle unpacks archives on upload: the images arrive as a folder, not as the tar.
    archive = next(records.parent.glob("**/reference.tar"), None)
    if archive is not None:
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
    else:
        images = next(p for p in records.parent.glob("**/images") if p.is_dir())
        (root / "images").symlink_to(images, target_is_directory=True)
    if label_on_both_gpus("120", str(root), "--split", "reference", "--no-probes"):
        print("labeling failed; keeping what exists", flush=True)
    cli("pilot", "merge", str(root))
    out = Path("/kaggle/working/raw")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("raw.jsonl.gz", "teacher.jsonl", "summary.json"):
        if (root / "labels" / name).exists():
            shutil.copyfile(root / "labels" / name, out / name)


def load_secret(name: str, attempts: int = 5) -> None:
    """Export a Kaggle secret, retrying: the secrets service can fail transiently.

    Runs before the install, which upgrades packages of the Kaggle image.
    """
    # Preinstalled only on Kaggle; typings/kaggle_secrets.pyi describes it elsewhere.
    from kaggle_secrets import UserSecretsClient  # pyright: ignore[reportMissingModuleSource]

    # Presence only, never values: tells a detached secret from a network failure.
    print(f"secrets token in environment: {'KAGGLE_USER_SECRETS_TOKEN' in os.environ}")
    for attempt in range(1, attempts + 1):
        try:
            os.environ[name] = UserSecretsClient().get_secret(name)
        except Exception as error:  # the secret is optional for the benchmarks
            cause = error.__cause__ or error.__context__
            print(f"{name} not available, attempt {attempt} ({error}; {cause!r})", flush=True)
            if isinstance(cause, urllib.error.HTTPError):  # the body explains a refusal
                print(f"service said: {cause.read()[:500]!r}", flush=True)
            if getattr(cause, "code", None) == 400:  # not attached to this notebook
                print(f"attach {name} in the editor: Add-ons -> Secrets", flush=True)
                return
            time.sleep(10 * attempt)
        else:
            print(f"{name} loaded", flush=True)
            return


print("Python", sys.version, "| stage", STAGE, flush=True)
sh("nvidia-smi")
load_secret("HF_TOKEN")
if sh(
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    f"bugcrop-train @ git+{REPO}@{REF}#subdirectory=training",
):
    sys.exit("installation failed")

if STAGE == "benchmarks":
    benchmarks()
elif STAGE == "pilot-smoke":
    pilot(scale="0.05", label_minutes="15", epochs="1")
elif STAGE == "pilot":
    pilot(scale="1.0", label_minutes="300", epochs="20")
elif STAGE == "retrain":
    retrain(label_minutes="240")
elif STAGE == "teacher-raw":
    teacher_raw()
elif STAGE == "teacher-debug":
    if not os.environ.get("HF_TOKEN"):
        sys.exit("the debug needs the HF_TOKEN secret (SAM 3 is the teacher)")
    sys.exit(cli("pilot", "debug", "/kaggle/working/debug", *DEBUG_IMAGES))
else:
    sys.exit(f"unknown stage {STAGE!r}")
