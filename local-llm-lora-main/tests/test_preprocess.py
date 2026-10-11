"""Preprocessing: tokenization, prompt masking, batch helpers."""

from __future__ import annotations

from typing import Any

from local_llm_lora.data.datasets import ChatRecord
from local_llm_lora.data.preprocess import (
    IGNORE_INDEX,
    PreprocessConfig,
    empty_feature,
    feature_lengths,
    has_any_assistant_tokens,
    preprocess_example,
    to_hf_dataset_dict,
)


class _FakeTokenizer:
    """Tiny stand-in tokenizer with a chat template."""

    name_or_path = "fake"
    pad_token_id = 0
    chat_template = (
        "{% for m in messages %}"
        "<|{{ m.role }}|>{{ m.content }}<|/{{ m.role }}|>"
        "{% endfor %}"
        "<|assistant|>"
    )

    def apply_chat_template(self, messages, chat_template=None, tokenize=False, add_generation_prompt=False, return_assistant_tokens_mask=False, return_dict=False):  # noqa: D401
        rendered = "".join(f"<|{m['role']}|>{m['content']}<|/{m['role']}|>" for m in messages)
        if add_generation_prompt and (not messages or messages[-1]["role"] != "assistant"):
            rendered += "<|assistant|>"
        if not tokenize:
            return rendered

        tokens = [ord(c) for c in rendered]
        out: dict[str, Any] = {"input_ids": tokens}
        if return_assistant_tokens_mask:
            assistant_idxs = [i for i, c in enumerate(rendered) if rendered.startswith("<|assistant|>", i)]
            mask = [0] * len(tokens)
            for start in assistant_idxs:
                for j in range(start, start + len("<|assistant|>")):
                    mask[j] = 1
            out["assistant_masks"] = mask
        if return_dict:
            return out
        return tokens

    def __call__(self, text, add_special_tokens=False, truncation=False):  # noqa: D401
        ids = [ord(c) for c in text]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _record() -> ChatRecord:
    return ChatRecord(
        messages=(
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ),
        source_path="toy.jsonl",
        line_number=1,
    )


def test_preprocess_masks_prompt_with_assistant_only() -> None:
    tokenizer = _FakeTokenizer()
    out = preprocess_example(_record(), tokenizer, PreprocessConfig(assistant_only_loss=True))
    assert out["attention_mask"] == [1] * len(out["input_ids"])
    assert IGNORE_INDEX in out["labels"]
    assert any(label != IGNORE_INDEX for label in out["labels"])


def test_preprocess_no_mask_when_disabled() -> None:
    tokenizer = _FakeTokenizer()
    out = preprocess_example(_record(), tokenizer, PreprocessConfig(assistant_only_loss=False))
    assert all(label != IGNORE_INDEX for label in out["labels"])


def test_preprocess_truncates_to_max_length() -> None:
    tokenizer = _FakeTokenizer()
    out = preprocess_example(_record(), tokenizer, PreprocessConfig(max_seq_length=4))
    assert len(out["input_ids"]) == 4
    assert len(out["labels"]) == 4


def test_empty_feature_has_only_ignored_labels() -> None:
    feature = empty_feature(max_length=8)
    assert feature["input_ids"] == [0] * 8
    assert all(label == IGNORE_INDEX for label in feature["labels"])


def test_feature_lengths_and_has_any() -> None:
    features = [
        empty_feature(4),
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [1, 1, 1],
            "labels": [IGNORE_INDEX, IGNORE_INDEX, 42],
        },
    ]
    assert feature_lengths(features) == [4, 3]
    assert has_any_assistant_tokens(features) is True


def test_to_hf_dataset_dict_pivots_columns() -> None:
    features = [
        {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [1, 2]},
        {"input_ids": [3], "attention_mask": [1], "labels": [3]},
    ]
    out = to_hf_dataset_dict(features)
    assert out == {
        "input_ids": [[1, 2], [3]],
        "attention_mask": [[1, 1], [1]],
        "labels": [[1, 2], [3]],
    }