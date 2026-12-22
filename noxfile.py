"""Development tasks. Run ``uvx nox -l`` to list sessions.

Every session installs exactly what ``uv.lock`` pins, so local runs and CI match.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import nox

PYTHONS = ["3.11", "3.12", "3.13", "3.14"]
ROOT = Path(__file__).parent

nox.needs_version = ">=2025.5"
nox.options.default_venv_backend = "uv"
nox.options.sessions = ["lint", "typecheck", "tests"]

# The library and its tests: what pyright checks in the ``typecheck`` session.
LIBRARY_PATHS = ["src", "tests", "noxfile.py", "docs/assets"]


def _sync(session: nox.Session, *groups: str, all_packages: bool = False) -> None:
    """Install the locked project plus the given dependency groups into the session venv."""
    args = ["uv", "sync", "--locked", "--no-default-groups"]
    if all_packages:
        args.append("--all-packages")
    for group in groups:
        args += ["--group", group]
    session.run_install(
        *args,
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Run the test suite with coverage (extra args go to pytest)."""
    _sync(session, "test")
    session.run("pytest", "--cov", "--cov-report=term", *session.posargs)


@nox.session(python=PYTHONS[-1])
def e2e(session: nox.Session) -> None:
    """Run the end-to-end tests with the real model (downloads it on first run)."""
    _sync(session, "test")
    session.run("pytest", "-m", "slow", "tests/e2e", *session.posargs)


@nox.session(python=PYTHONS[0])
def lint(session: nox.Session) -> None:
    """Check formatting and lint rules."""
    _sync(session, "lint")
    session.run("ruff", "format", "--check", ".")
    session.run("ruff", "check", ".")


@nox.session(python=PYTHONS[0])
def typecheck(session: nox.Session) -> None:
    """Run mypy and pyright in strict mode on the library."""
    _sync(session, "lint", "test", "dev")
    session.run("mypy")
    session.run("pyright", *LIBRARY_PATHS)


@nox.session(python=PYTHONS[0])
def training(session: nox.Session) -> None:
    """Type-check and test the training package in ``training/``."""
    _sync(session, "lint", "test", all_packages=True)
    session.run("mypy", "training/src", "training/tests")
    session.run("pyright", "training/src", "training/tests")
    session.run("pytest", "training/tests", "-p", "no:cacheprovider", *session.posargs)


@nox.session(python=PYTHONS[0])
def docs(session: nox.Session) -> None:
    """Build the documentation site in strict mode (``-- serve`` for live preview)."""
    _sync(session, "docs")
    if session.posargs == ["serve"]:
        session.run("zensical", "serve")
    else:
        session.run("zensical", "build", "--clean", "--strict")


@nox.session(python=PYTHONS[0])
def build(session: nox.Session) -> None:
    """Build sdist and wheel, then verify the wheel contains only the library."""
    dist = ROOT / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    session.run("uv", "build", "--out-dir", str(dist), external=True)
    wheels = [str(p) for p in dist.glob("*.whl")]
    sdists = [str(p) for p in dist.glob("*.tar.gz")]
    session.install("twine", "check-wheel-contents")
    session.run("twine", "check", "--strict", *wheels, *sdists)
    session.run("check-wheel-contents", *wheels)
