"""Tokenisation + prompt-masked labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from transformers import PreTrainedTokenizerBase

from local_llm_lora.data.chat_templates import chat_template_for
from local_llm_lora.data.datasets import ChatRecord

IGNORE_INDEX = -100


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """Knobs for :func:`preprocess_example`."""

    max_seq_length: int = 2048
    assistant_only_loss: bool = True
    chat_template: str = "auto"


def _truncate_pair(input_ids: list[int], labels: list[int], max_length: int) -> tuple[list[int], list[int]]:
    if len(input_ids) <= max_length:
        return input_ids, labels
    return input_ids[:max_length], labels[:max_length]


def _assistant_mask_for(tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, str]]) -> list[int] | None:
    """Try to obtain an assistant-span mask from the tokenizer."""

    try:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, return_assistant_tokens_mask=True, return_dict=True
        )
    except Exception:
        return None
    mask = rendered.get("assistant_masks")
    if not mask:
        return None
    return [int(x) for x in mask]


def preprocess_example(
    record: ChatRecord,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessConfig,
) -> dict[str, list[int]]:
    """Tokenise a single record, masking the prompt for assistant-only loss."""

    messages = record.to_messages()
    template_name = chat_template_for(tokenizer, config.chat_template)

    full_prompt = tokenizer.apply_chat_template(
        messages,
        chat_template=template_name,
        tokenize=False,
        add_generation_prompt=False,
    )
    encoded = tokenizer(full_prompt, add_special_tokens=False, truncation=False)

    input_ids: list[int] = encoded["input_ids"]
    attention_mask: list[int] = encoded.get("attention_mask", [1] * len(input_ids))

    if config.assistant_only_loss:
        mask = _assistant_mask_for(tokenizer, messages)
        if mask is None and len(messages) >= 2:
            prompt_only = tokenizer.apply_chat_template(
                messages[:-1],
                chat_template=template_name,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer(prompt_only, add_special_tokens=False, truncation=False)["input_ids"]
            prompt_len = min(len(prompt_ids), len(input_ids))
            mask = [0] * prompt_len + [1] * (len(input_ids) - prompt_len)
    else:
        mask = [1] * len(input_ids)

    labels = [tok if m else IGNORE_INDEX for tok, m in zip(input_ids, mask)]
    input_ids, labels = _truncate_pair(input_ids, labels, config.max_seq_length)
    attention_mask = attention_mask[: len(input_ids)]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def preprocess_batch(
    records: list[ChatRecord],
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessConfig,
) -> list[dict[str, list[int]]]:
    """Tokenise a list of records."""

    return [preprocess_example(r, tokenizer, config) for r in records]


def has_any_assistant_tokens(features: list[dict[str, list[int]]]) -> bool:
    """True if at least one feature has a non-ignored label."""

    for feature in features:
        for label in feature["labels"]:
            if label != IGNORE_INDEX:
                return True
    return False


def feature_lengths(features: list[dict[str, list[int]]]) -> list[int]:
    """Return the per-example token counts."""

    return [len(f["input_ids"]) for f in features]


def empty_feature(max_length: int) -> dict[str, list[int]]:
    """Return a fully-ignored feature of length ``max_length`` for testing."""

    return {
        "input_ids": [0] * max_length,
        "attention_mask": [0] * max_length,
        "labels": [IGNORE_INDEX] * max_length,
    }


def to_hf_dataset_dict(features: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Pivot list-of-dicts into a columnar dict suitable for ``datasets``."""

    if not features:
        return {"input_ids": [], "attention_mask": [], "labels": []}
    keys = features[0].keys()
    return {key: [f[key] for f in features] for key in keys}


__all__ = [
    "IGNORE_INDEX",
    "PreprocessConfig",
    "empty_feature",
    "feature_lengths",
    "has_any_assistant_tokens",
    "preprocess_batch",
    "preprocess_example",
    "to_hf_dataset_dict",
]