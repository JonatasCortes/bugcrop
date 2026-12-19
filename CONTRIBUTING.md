# Contributing to bugcrop

Thank you for helping! This guide explains how the code is organised, how to set up a
development environment and how changes get merged. By participating you agree to follow
the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report bugs** with the bug report template. Include a minimal example and, if possible,
  an image that reproduces the problem.
- **Report wrong detections**: organisms that were missed, or objects that are not
  organisms. Sample images you are allowed to share help improve the next model.
- **Improve the documentation** or **send code** through a pull request.

## How the code is organised

Everything lives in `src/bugcrop/`. Only the names exported by `bugcrop/__init__.py` are
public; every module whose name starts with an underscore is internal.

```text
src/bugcrop/
├── __init__.py        public names (__all__)
├── __main__.py        python -m bugcrop
├── _cli.py            the bugcrop command: arguments, progress, manifest.csv
├── _model.py          download(), load() and Model (detect, detect_many)
├── _photo.py          Photo, Candidates (filter, crop), Organism and PhotoStream
├── _crop.py           Crop and saving it
├── _stream.py         images read ahead in threads, in input order
├── _sources.py        expands what detect_many() receives (files, folders, images)
├── _imageio.py        reads images into RGB, writes crops with the original's metadata
├── _detector.py       the model's outputs into organisms: tiles, refinement, clean-up
├── _geometry.py       BBox and where each crop's window falls (pure arithmetic)
├── _compose.py        a window plus masks into the crop image (background handling)
├── _background.py     Background
├── _enums.py          Device
├── _errors.py         the exceptions
├── _models/           the model registry, the cache folder and the download
├── _runtime/          ONNX Runtime sessions, GPU selection, conflicting runtime packages
└── _data/models.toml  the model's address, checksum and input settings
```

A call to `Model.detect_many` flows like this: `_sources` lists the images, `_stream`
reads them ahead in a few threads (`_imageio`), `_detector` finds the candidates using
the session made by `_runtime`, and `_photo` wraps them in a `Photo`. `Candidates.filter`
asks `_detector` to refine the organisms it keeps, and `Organism.crop` makes a `Crop`
whose picture `_geometry` and `_compose` draw only when used.

`tests/unit/` runs without the real model: `conftest.py` builds a tiny ONNX model that
always "finds" one organism in the middle of the image. `tests/e2e/` runs the real model
on three public-domain photos; it is marked `slow` and skipped by default.

The figure in the README and the documentation, `docs/assets/example.jpg`, is made by
the library itself from those photos: regenerate it with
`uv run python docs/assets/example.py` when the model or the crops change.

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) for environments and
[nox](https://nox.thea.codes/) for tasks. Both work the same on Windows, macOS and Linux.

```bash
git clone https://github.com/JonatasCortes/bugcrop.git
cd bugcrop
uv sync                       # creates .venv with the library and all development tools
uv run pre-commit install     # format and lint on every commit
```

## Running checks

```bash
uvx nox                 # lint, type check and tests on every supported Python
uvx nox -s tests-3.13   # tests on a single Python version
uvx nox -s lint         # ruff format check + lint
uvx nox -s typecheck    # mypy --strict and pyright strict
uvx nox -s e2e          # the real model on real photos (downloads it once)
uvx nox -s docs         # build the documentation (strict)
uvx nox -s docs -- serve  # live preview at http://localhost:8000
uvx nox -s build        # build and check the sdist and wheel
```

`uv` downloads missing Python versions automatically.

## Code guidelines

- **Public API**: changing anything exported in `bugcrop/__init__.py` requires an entry in
  `CHANGELOG.md` and an update of the documentation pages.
- **Typing**: everything is fully typed and checked with `mypy --strict` and pyright in
  strict mode (the engine behind VS Code's Pylance, so the editor shows the same errors as
  CI). Dependencies without type information get minimal stubs in `typings/`.
- **Docstrings**: NumPy style, required for every public object, written for a reader who
  has never seen the project.
- **Portability**: use `pathlib`, pass `encoding="utf-8"` when opening text files, never
  shell out to external tools, and do not use multiprocessing inside the library.
- **Dependencies**: the library depends only on `numpy`, `Pillow` and `onnxruntime`.
  Adding a runtime dependency needs a strong justification in the pull request.
- **Tests**: new behaviour comes with tests. Coverage must stay at or above 90%.

## Pull requests

1. Create a branch from `main` for one coherent set of changes.
2. Keep commits focused, with messages in the imperative mood ("Add …", "Fix …").
3. Update `CHANGELOG.md` under **Unreleased** for user-visible changes.
4. Make sure `uvx nox` passes locally; CI runs the same sessions on all three operating
   systems, plus the end-to-end tests.
5. Open the pull request and fill in the template.

## Releases (maintainers)

Releases are published from GitHub Actions with PyPI Trusted Publishing:

1. Move the **Unreleased** entries in `CHANGELOG.md` to a new version section.
2. Tag the release commit on `main`: `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. The release workflow builds the distributions, tests the wheel on all three operating
   systems (including the real model) and publishes to TestPyPI. After a maintainer
   approves the `pypi` environment, it publishes to PyPI, creates the GitHub release and
   updates the documentation site.

The code that trained the model is kept on the `archive/training-pipeline` branch.
