"""Where downloaded models live, per operating system, without third-party dependencies.

``BUGCROP_CACHE_DIR`` overrides the folder; ``BUGCROP_OFFLINE=1`` forbids network access.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["cache_dir", "offline"]


def cache_dir() -> Path:
    """Return the cache folder for this system (not created here)."""
    override = os.environ.get("BUGCROP_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    system: str = sys.platform  # a variable: type checkers would prune the other systems
    if system == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "bugcrop" / "Cache"
    if system == "darwin":
        return Path.home() / "Library" / "Caches" / "bugcrop"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "bugcrop"


def offline() -> bool:
    """Whether ``BUGCROP_OFFLINE`` forbids downloads."""
    return os.environ.get("BUGCROP_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
