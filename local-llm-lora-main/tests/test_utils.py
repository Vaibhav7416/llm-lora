"""Utilities: hashing, paths."""

from __future__ import annotations

from pathlib import Path

from local_llm_lora.utils.hashing import sha256_file, sha256_text


def test_sha256_text_is_lowercase_hex() -> None:
    digest = sha256_text("hello")
    assert len(digest) == 64
    assert digest == digest.lower()


def test_sha256_text_is_deterministic() -> None:
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_text("abc") != sha256_text("abd")


def test_sha256_file_matches_text(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("hello", encoding="utf-8")
    assert sha256_file(path) == sha256_text("hello")