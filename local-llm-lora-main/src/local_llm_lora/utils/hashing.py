"""SHA-256 helpers for dataset and adapter fingerprints."""

from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK_SIZE = 1 << 16  # 64 KiB


def sha256_file(path: str | Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file."""

    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_text(text: str, encoding: str = "utf-8") -> str:
    """Return the lowercase hex SHA-256 digest of a string."""

    return hashlib.sha256(text.encode(encoding)).hexdigest()


__all__ = ["sha256_file", "sha256_text"]