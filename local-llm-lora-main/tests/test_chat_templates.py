"""Chat-template registry behaviour."""

from __future__ import annotations

import pytest

from local_llm_lora.data.chat_templates import CANONICAL_TEMPLATES, ChatTemplateRegistry


def test_registry_resolves_known_aliases() -> None:
    reg = ChatTemplateRegistry()
    assert reg.resolve("llama2") == "llama-2"
    assert reg.resolve("qwen2") == "qwen2"
    assert reg.resolve("sharegpt") == "sharegpt"


def test_unknown_alias_raises() -> None:
    reg = ChatTemplateRegistry()
    with pytest.raises(KeyError):
        reg.resolve("not-a-template")


def test_register_new_alias() -> None:
    reg = ChatTemplateRegistry()
    reg.register("my-template", "custom")
    assert reg.resolve("my-template") == "custom"


def test_canonical_templates_is_a_mapping() -> None:
    assert isinstance(CANONICAL_TEMPLATES, dict)
    assert "llama2" in CANONICAL_TEMPLATES