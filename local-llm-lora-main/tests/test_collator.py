"""Padding collator."""

from __future__ import annotations

import pytest

from local_llm_lora.data.collator import DataCollatorForCausalLM
from local_llm_lora.data.preprocess import IGNORE_INDEX


class _StubTokenizer:
    pad_token_id = 0


def _feature(input_ids: list[int], labels: list[int] | None = None) -> dict[str, list[int]]:
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels if labels is not None else list(input_ids),
    }


def test_collator_pads_to_max_length() -> None:
    collator = DataCollatorForCausalLM(tokenizer=_StubTokenizer(), pad_to_multiple_of=None)
    batch = collator([_feature([1, 2, 3]), _feature([4, 5])])
    assert batch["input_ids"].shape == (2, 3)
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["labels"].tolist() == [[1, 2, 3], [4, 5, IGNORE_INDEX]]


def test_collator_pads_to_multiple() -> None:
    collator = DataCollatorForCausalLM(tokenizer=_StubTokenizer(), pad_to_multiple_of=8)
    batch = collator([_feature([1, 2, 3])])
    assert batch["input_ids"].shape == (1, 8)


def test_collator_requires_pad_token() -> None:
    class _NoPad:
        pass

    with pytest.raises(ValueError):
        DataCollatorForCausalLM(tokenizer=_NoPad())


def test_collator_rejects_empty() -> None:
    collator = DataCollatorForCausalLM(tokenizer=_StubTokenizer())
    with pytest.raises(ValueError):
        collator([])