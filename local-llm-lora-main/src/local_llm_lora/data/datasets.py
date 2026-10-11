"""Dataset loaders.

Two on-disk shapes are supported:

- ``messages``: ``{"messages": [{"role": ..., "content": ...}, ...]}``
- ``instruction``: ``{"instruction": ..., "input": ..., "output": ...}``

Both are normalised to the ``messages`` shape before tokenisation. Anything
that fits in memory is exposed as a :class:`JsonlChatDataset`; everything
else should be wrapped by a HF ``datasets`` builder at the call site.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from local_llm_lora.utils.hashing import sha256_file
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ChatRecord:
    """Normalised chat record."""

    messages: tuple[dict[str, str], ...]
    source_path: str
    line_number: int

    def to_messages(self) -> list[dict[str, str]]:
        return [dict(m) for m in self.messages]


def _normalise(raw: dict[str, object], source: str, lineno: int) -> ChatRecord:
    if "messages" in raw and isinstance(raw["messages"], list):
        messages = [
            {"role": str(m["role"]), "content": str(m["content"])}  # type: ignore[index]
            for m in raw["messages"]  # type: ignore[union-attr]
        ]
        if not messages:
            raise ValueError(f"empty messages list in {source}:{lineno}")
        return ChatRecord(tuple(messages), source, lineno)

    if {"instruction", "output"} <= raw.keys():
        instruction = str(raw["instruction"])
        output = str(raw["output"])
        inp = str(raw.get("input", "") or "")
        user = instruction + (f"\n\n{inp}" if inp else "")
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": output},
        ]
        return ChatRecord(tuple(messages), source, lineno)

    raise ValueError(
        f"record at {source}:{lineno} has neither 'messages' nor 'instruction'+'output'"
    )


def _iter_jsonl(path: Path) -> Iterator[ChatRecord]:
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{lineno}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"expected JSON object at {path}:{lineno}")
            yield _normalise(raw, str(path), lineno)


def discover_files(paths: Sequence[str], suffixes: tuple[str, ...] = (".jsonl", ".json")) -> list[Path]:
    """Expand directories, keep order, dedupe."""

    seen: set[Path] = set()
    out: list[Path] = []
    for entry in paths:
        p = Path(entry).expanduser()
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix in suffixes and child not in seen:
                    seen.add(child)
                    out.append(child)
        elif p.is_file():
            if p not in seen:
                seen.add(p)
                out.append(p)
        else:
            raise FileNotFoundError(f"data path not found: {p}")
    if not out:
        raise FileNotFoundError(f"no .jsonl/.json files found in {paths}")
    return out


def load_chat_dataset(paths: Sequence[str]) -> list[ChatRecord]:
    """Load + normalise + fingerprint a list of files."""

    files = discover_files(paths)
    records: list[ChatRecord] = []
    for path in files:
        digest = sha256_file(path)
        _LOGGER.info("loading %s (sha256=%s…)", path, digest[:12])
        records.extend(_iter_jsonl(path))
    if not records:
        raise ValueError(f"no usable records in {paths}")
    return records


def make_train_eval_split(
    records: Sequence[ChatRecord], eval_ratio: float, seed: int
) -> tuple[list[ChatRecord], list[ChatRecord]]:
    """Deterministic train/eval split."""

    if not 0.0 <= eval_ratio <= 0.5:
        raise ValueError("eval_ratio must be in [0, 0.5]")
    if not records:
        raise ValueError("empty record list")
    n_eval = max(1, int(round(len(records) * eval_ratio))) if eval_ratio > 0 else 0
    indices = sorted(range(len(records)), key=lambda i: ((hash((seed, i)) & 0x7FFFFFFF), i))
    eval_set = [records[i] for i in indices[:n_eval]]
    train_set = [records[i] for i in indices[n_eval:]]
    return train_set, eval_set


class JsonlChatDataset:
    """In-memory dataset wrapping a list of :class:`ChatRecord`."""

    def __init__(self, records: Iterable[ChatRecord]) -> None:
        self._records: list[ChatRecord] = list(records)
        if not self._records:
            raise ValueError("JsonlChatDataset requires at least one record")

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[ChatRecord]:
        return iter(self._records)

    def __getitem__(self, index: int) -> ChatRecord:
        return self._records[index]

    def head(self, n: int) -> list[ChatRecord]:
        return self._records[:n]

    def to_message_lists(self) -> list[list[dict[str, str]]]:
        return [r.to_messages() for r in self._records]


__all__ = [
    "ChatRecord",
    "JsonlChatDataset",
    "discover_files",
    "load_chat_dataset",
    "make_train_eval_split",
]