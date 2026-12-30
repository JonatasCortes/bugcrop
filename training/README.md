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

## Finding organisms on flatbug's validation split

The authors of [flatbug](https://github.com/darsa-group/flat-bug) (Svenning et al. 2026,
*Methods in Ecology and Evolution*, [doi:10.1111/2041-210x.70249](https://doi.org/10.1111/2041-210x.70249))
annotated 23 public datasets by hand ([doi:10.5281/zenodo.14761447](https://doi.org/10.5281/zenodo.14761447),
CC BY 4.0) and kept a fixed validation split of 978 images: sticky cards, light traps,
scanners, field and lab photos. Those images measure whether a bugcrop model *finds* each
organism (F1, precision and recall per source). Their outlines are drawn loosely around
the legs, so how closely masks agree with them is not measured (see the docstring of
`bugcrop_train/benchmark.py`). The validation split is never used for training.

```bash
uv run bugcrop-train flatbug fetch          # images and annotations (1.3 GB)
uv run bugcrop-train flatbug copies --manifest runs/pilot/pilot/images.jsonl
uv run bugcrop-train flatbug predict --model nano
uv run bugcrop-train flatbug score --exclude runs/flatbug/val/copies.json
```

The largest images are scans of over 100 megapixels, which need more memory than a laptop
has, so `predict` runs on Kaggle: `kaggle/flatbug/` runs it on a T4 GPU and writes the
predictions to its output. Push it with `KAGGLE_USERNAME` in `kernel-metadata.json` replaced
by your user name, fetch the output into `runs/flatbug/val/` (`predictions/`) and score it
there.

`copies` lists the benchmark images that are also among a model's training images (the
same photo, resized or recompressed), and `score --exclude` leaves them out. Everything goes
to `runs/flatbug/val/`; the report is `report.md`, the numbers `metrics.json`.
