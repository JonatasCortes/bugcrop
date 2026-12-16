"""Kaggle launcher for the viability benchmarks (phase F1).

Thin by design: it installs ``bugcrop-train`` from GitHub and calls its CLI. Results are
written to /kaggle/working/spike and can be downloaded with
``kaggle kernels output <user>/bugcrop-spike -p <dir>``.

The SAM 3 benchmark needs a Hugging Face token with access to ``facebook/sam3``. Attach it
once in the Kaggle editor: Add-ons -> Secrets -> ``HF_TOKEN``.
"""

import os
import subprocess
import sys

REPO = "https://github.com/JonatasCortes/bugcrop"
REF = "spike/viability"
OUT = "/kaggle/working/spike"


def sh(*cmd: str) -> int:
    print("\n$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def python(*args: str) -> int:
    return sh(sys.executable, *args)


print("Python", sys.version, flush=True)
sh("nvidia-smi")
if python("-m", "pip", "install", "-q", f"bugcrop-train @ git+{REPO}@{REF}#subdirectory=training"):
    sys.exit("installation failed")

try:
    # Preinstalled only on Kaggle; typings/kaggle_secrets.pyi describes it elsewhere.
    from kaggle_secrets import UserSecretsClient  # pyright: ignore[reportMissingModuleSource]

    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as error:  # the secret is optional
    print(f"HF_TOKEN not available ({error}); the SAM 3 benchmark will be skipped", flush=True)

# 1. Training throughput on both T4s (DDP), then single-GPU references for scaling.
sh(
    "torchrun",
    "--standalone",
    "--nproc_per_node=2",
    "-m",
    "bugcrop_train",
    "spike",
    "train",
    "--sizes",
    "all",
    "--out",
    OUT,
)
python("-m", "bugcrop_train", "spike", "train", "--sizes", "nano,large", "--out", OUT)

# 2. Auto-labeling throughput.
if os.environ.get("HF_TOKEN"):
    python("-m", "bugcrop_train", "spike", "sam3", "--out", OUT)

# 3. ONNX Runtime inference on a modest x86 CPU (4 vCPUs).
python(
    "-m", "bugcrop_train", "spike", "infer", "--sizes", "all", "--providers", "cpu", "--out", OUT
)

python("-m", "bugcrop_train", "spike", "report", OUT, "--write", f"{OUT}/report.md")
