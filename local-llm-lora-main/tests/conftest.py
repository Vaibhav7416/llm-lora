"""Shared fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_llm_lora.config import LocalLoraConfig


@pytest.fixture()
def tmp_jsonl(tmp_path: Path) -> Path:
    rows = [
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
        {"messages": [{"role": "user", "content": "bye"}, {"role": "assistant", "content": "goodbye"}]},
        {"instruction": "Capital of France?", "output": "Paris."},
        {"instruction": "What is 1+1?", "output": "2."},
        {"instruction": "Translate cat to French.", "input": "", "output": "chat"},
    ]
    p = tmp_path / "toy.jsonl"
    with p.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return p


@pytest.fixture()
def default_config() -> LocalLoraConfig:
    return LocalLoraConfig()