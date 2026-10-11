"""Pydantic serving schemas."""

from __future__ import annotations

import pytest

from local_llm_lora.serving.schemas import (
    ChatCompletionRequest,
    ChatMessage,
)


def test_chat_request_valid() -> None:
    req = ChatCompletionRequest(
        model="m",
        messages=[ChatMessage(role="user", content="hi")],
    )
    assert req.temperature == 0.7
    assert req.stream is False


def test_chat_request_rejects_extra_fields() -> None:
    with pytest.raises(ValueError):
        ChatCompletionRequest.model_validate(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "mystery": 1}
        )


def test_chat_message_rejects_unknown_role() -> None:
    with pytest.raises(ValueError):
        ChatMessage(role="bot", content="hi")