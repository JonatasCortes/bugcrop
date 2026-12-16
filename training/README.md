# bugcrop-train

Internal data, training and evaluation pipeline for `bugcrop`. It is a member of the uv
workspace and is **never published**: the library on PyPI does not depend on it.

All logic lives in the `bugcrop_train` package and is driven by the `bugcrop-train`
command. Cloud launchers (Kaggle, Colab) only install this package and call that command,
so the same code runs locally, on Kaggle and on Colab, on Windows, macOS and Linux.

## Setup

```bash
uv sync --all-packages      # library + dev tools + this package (PyTorch, rfdetr, transformers…)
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
   secret named `HF_TOKEN` (Add-ons → Secrets) with a Hugging Face read token, and push
   again. Kaggle has no API to attach secrets.
4. Follow the run and download the results:

   ```bash
   uv run bugcrop-train kaggle status training/kaggle/spike --user <kaggle-user>
   uv run bugcrop-train kaggle output training/kaggle/spike --user <kaggle-user> --dest runs/kaggle/spike
   ```

The launcher installs `bugcrop-train` from the branch named in `training/kaggle/spike/spike.py`
(`REF`), so push your changes to GitHub before pushing the launcher.
