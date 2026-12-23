# bugcrop-train

The data, training and evaluation pipeline behind bugcrop's models. It lives in the same
repository as the library so that every published model can be traced to the code and data
that made it, but it is **not published on PyPI** and the library does not depend on it.

It is a member of the uv workspace:

```bash
uv sync                                 # library, dev tools and this package
uv run bugcrop-train --help
uvx nox -s training                     # type checks and tests, as in CI
```

## The independent test set

`data/test-v1/` describes the test set: which public images it holds, why, and how they
are annotated ([PROTOCOL.md](data/test-v1/PROTOCOL.md)). It was built in two steps:

```bash
# 1. Draw candidates, keeping away from the groups of earlier images (the first model's
#    training and development images), and write the held-out groups.
uv run bugcrop-train testset select --earlier runs/pilot/pilot/images.jsonl

# 2. Download them in order until each part is full; the rest stay as ordered reserves.
#    Copies of earlier images are rejected.
uv run bugcrop-train testset fetch --earlier-images runs/pilot/pilot/images
```

Images and caches go to `runs/test-v1/` (not versioned). Sources are queried live, so
running step 1 again draws different images: the committed lists, not the command, define
the test set.

## Benchmark against flatbug

[flatbug](https://github.com/darsa-group/flat-bug) (Svenning et al. 2026, *Methods in
Ecology and Evolution*, [doi:10.1111/2041-210x.70249](https://doi.org/10.1111/2041-210x.70249))
finds and outlines arthropods with YOLOv8 models of four sizes. Its authors annotated 23
public datasets by hand ([doi:10.5281/zenodo.14761447](https://doi.org/10.5281/zenodo.14761447),
CC BY 4.0) and kept a fixed validation split of 978 images that their published models never
trained on. bugcrop is measured on those images, scored the way the flatbug paper scores its
own models (see the docstring of `bugcrop_train/benchmark.py`). None of the 23 datasets is
used to train bugcrop.

```bash
uv run bugcrop-train flatbug fetch          # images and annotations (1.3 GB)
uv run bugcrop-train flatbug copies --manifest runs/pilot/pilot/images.jsonl
uv run bugcrop-train flatbug predict --model nano

# flatbug runs in an environment of its own (PyTorch, Ultralytics), never a dependency here.
# Weights: https://anon.erda.au.dk/share_redirect/Bb0CR1FHG6/models/flat_bug_{N,S,M,L}.pt
uv run training/scripts/flatbug_predict.py runs/flatbug/val flat_bug_N.pt --device mps:0

uv run bugcrop-train flatbug score --exclude runs/flatbug/val/copies.json
```

Running every model takes hours and over 16 GB of RAM on the largest scans (over 100
megapixels), so the full run happens on Kaggle: `kaggle/flatbug/` runs the steps above on a
T4 GPU, then times every model on the same CPU, and writes the predictions to its output.
Push it with `KAGGLE_USERNAME` in `kernel-metadata.json` replaced by your user name, fetch
the output into `runs/flatbug/val/` (`predictions/`) and score it there.

`copies` lists the benchmark images that are also among a model's training images (the
same photo, resized or recompressed), and `score --exclude` leaves them out. Everything goes
to `runs/flatbug/val/`; the report is `report.md`, the numbers `metrics.json`.
