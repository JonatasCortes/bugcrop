# bugcrop-train

Internal data, training and evaluation pipeline for `bugcrop`. It is a member of the uv
workspace and is **never published**: the library on PyPI does not depend on it.

All logic lives in the `bugcrop_train` package and is driven by the `bugcrop-train`
command. Cloud launchers (Kaggle, Colab) only install this package and call that command,
so the same code runs locally, on Kaggle and on Colab, on Windows, macOS and Linux.

## Setup

```bash
uv sync                     # library + dev tools + this package (PyTorch, rfdetr, transformers…)
uv run bugcrop-train --help
```

Checks (also run in CI, on Windows): `uvx nox -s training`.

## Viability benchmarks (phase F1)

| Command | Measures |
|---|---|
| `bugcrop-train spike train --sizes all` | Training throughput of each RF-DETR-Seg size on synthetic data (no download) |
| `bugcrop-train spike sam3` | SAM 3 auto-labeling throughput with the planned prompts (needs a Hugging Face token with access to `facebook/sam3`) |
| `bugcrop-train spike infer --sizes all` | ONNX Runtime latency of each size, on the CPU and on every available accelerator |
| `bugcrop-train spike report DIR…` | Markdown tables with time estimates |

Results are JSON files in `runs/spike/` (local), `/kaggle/working/spike` or `/content/spike`.

Multi-GPU training benchmarks run under `torchrun`:

```bash
torchrun --standalone --nproc_per_node=2 -m bugcrop_train spike train --sizes all
```

### Running on Kaggle

1. Create an API token at <https://www.kaggle.com/settings/api> and either save it to
   `~/.kaggle/access_token` or export `KAGGLE_API_TOKEN`. Phone verification on Kaggle is
   needed for GPUs and internet access.
2. Push the launcher (GPU T4 x2):

   ```bash
   uv run bugcrop-train kaggle push training/kaggle/spike --user <kaggle-user>
   ```

3. For the SAM 3 benchmark, accept the model license at
   <https://huggingface.co/facebook/sam3>, then open the notebook on Kaggle once, add a
   secret named `HF_TOKEN` (Add-ons → Secrets) with a Hugging Face read token. Kaggle has
   no API to attach secrets, and runs started by a push do not receive them (the secrets
   service answers 400): push to set the stage, then start the run from the editor with
   Save Version → Save & Run All.
4. Follow the run and download the results:

   ```bash
   uv run bugcrop-train kaggle status training/kaggle/spike --user <kaggle-user>
   uv run bugcrop-train kaggle output training/kaggle/spike --user <kaggle-user> --dest runs/kaggle/spike
   ```

The launcher installs `bugcrop-train` from the branch named in `training/kaggle/spike/spike.py`
(`REF`), so push your changes to GitHub before pushing the launcher.

The launcher runs one stage per push, chosen with `--stage` (default `benchmarks`):
`benchmarks`, `pilot-smoke`, `pilot`, `retrain`, `teacher-raw` or `teacher-debug` (SAM 3's detections on a few
images, prompt by prompt, with overlays in the output). All stages share one notebook, so
the `HF_TOKEN` secret is attached once.

## Pilot: how small a model is good enough (phase F1)

Before paying for full training, the pilot measures whether RF-DETR-Seg Nano, with the
inference tricks the library will use, is good enough on every scenario of SPEC §2.3:
pinned specimens, drawers, field photos, traps, lab photos, other groups (crustaceans,
myriapods, snails, worms, larvae) and negatives (herbarium sheets, plants, fungi).

| Step | Where | What |
|---|---|---|
| `pilot collect ROOT` | Kaggle | Samples public images (GBIF, Wikimedia Commons, a Kaggle dataset of sticky traps) and splits them into reference and training images |
| `pilot label ROOT --shard i/n` | Kaggle (one per GPU) | SAM 3 labels every image; on the reference images it also runs at 312 and 504 px (the resolution probe) |
| `pilot merge ROOT` | Kaggle | Joins the shards and summarizes the teacher's speed |
| `pilot train ROOT` | Kaggle (`torchrun`) | Fine-tunes Nano on the training images and exports it to ONNX |
| `pilot package ROOT OUT` | Kaggle | Copies what the next steps need (reference images in one tar) |
| `pilot review OUT` | your machine | Opens the review in the browser: click wrong masks, accept or exclude images (~20–30 min) |
| `pilot eval OUT` | your machine | Scores Nano (plain, tiled, tiled + refined) and SAM 3 at low resolution against the reviewed reference; writes `report.md` and worst-case examples |

On Kaggle the first four steps and the packaging run in one stage (each push followed by
Save Version in the editor, for the secret):

```bash
uv run bugcrop-train kaggle push training/kaggle/spike --user <kaggle-user> --stage pilot-smoke  # ~15 min, catches errors
uv run bugcrop-train kaggle push training/kaggle/spike --user <kaggle-user> --stage pilot
uv run bugcrop-train kaggle output training/kaggle/spike --user <kaggle-user> --dest runs/pilot
uv run bugcrop-train pilot review runs/pilot/pilot
uv run bugcrop-train pilot eval runs/pilot/pilot
```

Every image keeps its source URL, license and credit in `images.jsonl`.

### Tuning the teacher against the review

Labeling keeps every raw SAM 3 detection (prompt, score, whole image or tile) in
`labels/raw.jsonl.gz`; the rules in `pilot/rules.py` turn them into labels: score
thresholds, agreement between prompts, dropping tile detections that are pieces of an
organism, cutting pins and labels out. To choose the rules with the review as ground truth:

```bash
uv run bugcrop-train pilot freeze runs/pilot/pilot      # the review survives relabeling
mkdir -p runs/bugcrop-pilot-reference
cp runs/pilot/pilot/reference.tar runs/bugcrop-pilot-reference/
grep '"split": "reference"' runs/pilot/pilot/images.jsonl > runs/bugcrop-pilot-reference/images.jsonl
uv run bugcrop-train kaggle dataset runs/bugcrop-pilot-reference --user <kaggle-user>  # private
uv run bugcrop-train kaggle push training/kaggle/spike --user <kaggle-user> --stage teacher-raw
# then Save Version in the editor; when it ends:
uv run bugcrop-train kaggle output training/kaggle/spike --user <kaggle-user> --dest runs/raw
uv run bugcrop-train pilot tune runs/pilot/pilot runs/raw/raw/raw.jsonl.gz
```

### Retraining with the tuned rules

`pilot train` stops on its own: the learning rate drops tenfold after 3 epochs without
progress in validation mask AP, and training stops after 10, after 80 epochs, or when the
time budget (`--minutes`) runs out, keeping the best checkpoint. Negative images train with
no organism at all.

The `retrain` stage downloads the first pilot's training images again (same images, same
splits, so the reviewed reference stays out), labels them with the tuned rules and trains:

```bash
cp runs/pilot/pilot/images.jsonl runs/bugcrop-pilot-reference/all-images.jsonl
uv run bugcrop-train kaggle dataset runs/bugcrop-pilot-reference --user <kaggle-user>  # new version
uv run bugcrop-train kaggle push training/kaggle/spike --user <kaggle-user> --stage retrain
# then Save Version in the editor (up to ~11.5 h of GPU); when it ends:
uv run bugcrop-train kaggle output training/kaggle/spike --user <kaggle-user> --dest runs/retrain
```

The evaluation runs on the frozen reference: copy `runs/retrain/pilot/model/` into a copy of
the first pilot's folder and run `pilot eval` there.
