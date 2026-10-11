"""Padding collator with separate label padding by ``-100``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from local_llm_lora.data.preprocess import IGNORE_INDEX


@dataclass(slots=True)
class DataCollatorForCausalLM:
    """Right-pad a batch of variable-length causal-LM features."""

    tokenizer: Any
    pad_to_multiple_of: int | None = 8
    label_pad_token_id: int = IGNORE_INDEX

    def __post_init__(self) -> None:
        if self.tokenizer is None or getattr(self.tokenizer, "pad_token_id", None) is None:
            raise ValueError("DataCollatorForCausalLM requires a tokenizer with pad_token_id")

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("empty feature list passed to collator")
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

        pad_id = int(self.tokenizer.pad_token_id)
        batch: dict[str, list[list[int]]] = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }
        for feature in features:
            input_ids = list(feature["input_ids"])
            attention_mask = list(feature.get("attention_mask", [1] * len(input_ids)))
            labels = list(feature.get("labels", input_ids))
            pad_n = max_len - len(input_ids)
            if pad_n > 0:
                input_ids = input_ids + [pad_id] * pad_n
                attention_mask = attention_mask + [0] * pad_n
                labels = labels + [self.label_pad_token_id] * pad_n
            batch["input_ids"].append(input_ids)
            batch["attention_mask"].append(attention_mask)
            batch["labels"].append(labels)

        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


__all__ = ["DataCollatorForCausalLM"]