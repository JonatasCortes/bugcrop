# Contributing to bugcrop

Thank you for helping! This guide explains how to set up a development environment and
how changes get merged. By participating you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report bugs** with the bug report template. Include a minimal example and, if possible,
  an image that reproduces the problem.
- **Share benchmarks** from your hardware with the benchmark report template. Results from
  Windows machines and GPUs we do not own are especially valuable.
- **Report wrong detections**: organisms that were missed, or objects that are not
  organisms. Sample images help us improve the models.
- **Improve the documentation** or **send code** through a pull request.

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) for environments and
[nox](https://nox.thea.codes/) for tasks. Both work the same on Windows, macOS and Linux.

```bash
git clone https://github.com/JonatasCortes/bugcrop.git
cd bugcrop
uv sync                       # .venv with the library, the dev tools and training/ (PyTorch)
uv run pre-commit install     # format and lint on every commit
```

## Running checks

```bash
uvx nox                 # lint, type check and tests on every supported Python
uvx nox -s tests-3.13   # tests on a single Python version
uvx nox -s lint         # ruff format check + lint
uvx nox -s typecheck    # mypy --strict and pyright strict on the library
uvx nox -s training     # types and tests of the training package (installs PyTorch)
uvx nox -s docs         # build the documentation (strict)
uvx nox -s docs -- serve  # live preview at http://localhost:8000
uvx nox -s build        # build and check the sdist and wheel
```

`uv` downloads missing Python versions automatically.

## Code guidelines

- **Public API**: only names exported in `bugcrop/__init__.py` (`__all__`) are public.
  Everything else lives in modules and packages whose names start with an underscore.
  Changing the public API requires an entry in `CHANGELOG.md`.
- **Typing**: everything is fully typed and checked with `mypy --strict` and pyright in
  strict mode (the engine behind VS Code's Pylance, so the editor shows the same errors as
  CI). Dependencies without type information get minimal stubs in `typings/`.
- **Docstrings**: NumPy style, required for every public object.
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
   systems.
5. Open the pull request and fill in the template.

## Releases (maintainers)

Releases are published from GitHub Actions with PyPI Trusted Publishing:

1. Move the **Unreleased** entries in `CHANGELOG.md` to a new version section.
2. Tag the release commit on `main`: `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. The release workflow builds the distributions, tests the wheel on all three operating
   systems and publishes to TestPyPI. After a maintainer approves the `pypi` environment,
   it publishes to PyPI and creates the GitHub release.
