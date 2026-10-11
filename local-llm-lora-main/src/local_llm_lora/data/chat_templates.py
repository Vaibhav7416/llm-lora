"""Short-name → tokenizer chat-template registry.

We deliberately do not re-implement any template. We just look up the
canonical name registered on the tokenizer and let Hugging Face do the
work. Adding a new family means adding one line below.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

from transformers import PreTrainedTokenizerBase

from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)

CANONICAL_TEMPLATES: Final[dict[str, str]] = {
    "llama2": "llama-2",
    "llama3": "llama-3",
    "mistral": "mistral",
    "mistral-instruct": "mistral",
    "qwen": "qwen",
    "qwen2": "qwen2",
    "chatml": "chatml",
    "alpaca": "alpaca",
    "sharegpt": "sharegpt",
    "vicuna": "vicuna",
    "zephyr": "zephyr",
}


class ChatTemplateRegistry:
    """Resolve a short alias to the canonical chat-template name on a tokenizer."""

    def __init__(self, mappings: dict[str, str] | None = None) -> None:
        self._mappings: dict[str, str] = dict(mappings or CANONICAL_TEMPLATES)

    def resolve(self, alias: str) -> str:
        """Map ``alias`` → canonical template name; raise if unknown."""

        key = alias.lower().strip()
        if key not in self._mappings:
            raise KeyError(f"Unknown chat template alias '{alias}'. Known: {sorted(self._mappings)}")
        return self._mappings[key]

    def apply(self, tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, str]], alias: str) -> str:
        """Render ``messages`` using ``alias`` via the tokenizer."""

        canonical = self.resolve(alias)
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError(f"Tokenizer {tokenizer.name_or_path!r} has no chat template")

        try:
            return tokenizer.apply_chat_template(messages, chat_template=canonical, tokenize=False)
        except Exception as exc:  # pragma: no cover - thin wrapper around HF
            _LOGGER.warning("apply_chat_template failed with alias=%s: %s; retrying without override", alias, exc)
            return tokenizer.apply_chat_template(messages, tokenize=False)

    def register(self, alias: str, canonical: str) -> None:
        """Add or override an alias at runtime."""

        self._mappings[alias] = canonical


_DEFAULT = ChatTemplateRegistry()


def chat_template_for(tokenizer: PreTrainedTokenizerBase, requested: str) -> str:
    """Return the canonical template name to pass to ``apply_chat_template``.

    ``requested == "auto"`` is resolved by sniffing ``tokenizer.chat_template``.
    """

    if requested == "auto":
        template = getattr(tokenizer, "chat_template", None)
        if template:
            return "auto"
        return _DEFAULT.resolve("chatml")
    return _DEFAULT.resolve(requested)


@lru_cache(maxsize=1)
def default_registry() -> ChatTemplateRegistry:
    return ChatTemplateRegistry()


__all__ = ["CANONICAL_TEMPLATES", "ChatTemplateRegistry", "chat_template_for", "default_registry"]