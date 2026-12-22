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
are annotated ([PROTOCOL.md](data/test-v1/PROTOCOL.md)). It was built in three steps:

```bash
# 1. Draw candidates, keeping away from the groups of earlier images (the first model's
#    training and development images), and write the held-out groups.
uv run bugcrop-train testset select --earlier runs/pilot/pilot/images.jsonl

# 2. Download them in order until each part is full; the rest stay as ordered reserves.
#    Near-duplicates of earlier images are rejected.
uv run bugcrop-train testset fetch --earlier-images runs/pilot/pilot/images

# 3. Draw contact sheets to look the images over.
uv run bugcrop-train testset sheets
```

Images and caches go to `runs/test-v1/` (not versioned). Sources are queried live, so
running step 1 again draws different images: the committed lists, not the command, define
the test set.
