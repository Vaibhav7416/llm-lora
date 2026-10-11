"""Dataset loading + splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_llm_lora.data.datasets import (
    ChatRecord,
    JsonlChatDataset,
    discover_files,
    load_chat_dataset,
    make_train_eval_split,
)


def test_load_chat_dataset(tmp_jsonl: Path) -> None:
    records = load_chat_dataset([str(tmp_jsonl)])
    assert len(records) == 5
    assert all(isinstance(r, ChatRecord) for r in records)
    assert records[0].messages[-1]["content"] == "hello"


def test_discover_files_recursive(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_text("{}", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.jsonl").write_text("{}", encoding="utf-8")
    (sub / "ignore.txt").write_text("nope", encoding="utf-8")
    files = discover_files([str(tmp_path)])
    assert {p.name for p in files} == {"a.jsonl", "b.jsonl"}


def test_discover_files_raises_when_empty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_files([str(tmp_path)])


def test_make_split_is_deterministic(tmp_jsonl: Path) -> None:
    records = load_chat_dataset([str(tmp_jsonl)])
    a_train, a_eval = make_train_eval_split(records, 0.2, seed=7)
    b_train, b_eval = make_train_eval_split(records, 0.2, seed=7)
    assert [r.line_number for r in a_train] == [r.line_number for r in b_train]
    assert [r.line_number for r in a_eval] == [r.line_number for r in b_eval]


def test_split_rejects_bad_ratio(tmp_jsonl: Path) -> None:
    records = load_chat_dataset([str(tmp_jsonl)])
    with pytest.raises(ValueError):
        make_train_eval_split(records, 0.9, seed=0)


def test_jsonl_dataset_rejects_empty() -> None:
    with pytest.raises(ValueError):
        JsonlChatDataset([])


def test_invalid_json_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_chat_dataset([str(bad)])


def test_record_with_both_shapes(tmp_path: Path) -> None:
    p = tmp_path / "both.jsonl"
    with p.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}) + "\n")
        handle.write(json.dumps({"instruction": "a", "output": "b"}) + "\n")
        handle.write(json.dumps({"messages": []}) + "\n")
    with pytest.raises(ValueError):
        load_chat_dataset([str(p)])