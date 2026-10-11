"""Project-relative path helpers."""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def project_root() -> Path:
    """Return the absolute path of the repository root."""

    return _PROJECT_ROOT


def resolve_path(path: str | Path, *, must_exist: bool = True) -> Path:
    """Resolve ``path`` against CWD if relative; optionally assert existence."""

    expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not expanded.is_absolute():
        expanded = (Path.cwd() / expanded).resolve()
    if must_exist and not expanded.exists():
        raise FileNotFoundError(f"Path does not exist: {expanded}")
    return expanded


__all__ = ["project_root", "resolve_path"]