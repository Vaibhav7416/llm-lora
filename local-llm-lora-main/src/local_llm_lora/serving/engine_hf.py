"""Hugging Face inference backend (fallback path)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from local_llm_lora.config import ServingConfig
from local_llm_lora.data.chat_templates import chat_template_for
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Completion:
    """One completion result."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class HfInferenceEngine:
    """Thin wrapper around ``transformers`` for a single model."""

    def __init__(self, config: ServingConfig, model_path: str | Path) -> None:
        self.config = config
        self.model_path = Path(model_path)
        self._model: AutoModelForCausalLM | None = None
        self._tokenizer: AutoTokenizer | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        _LOGGER.info("loading HF model from %s", self.model_path)
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self._model.eval()

    def close(self) -> None:
        self._model = None
        self._tokenizer = None

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> Completion:
        self.load()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("model not loaded")

        template_name = chat_template_for(self._tokenizer, "auto")
        prompt = self._tokenizer.apply_chat_template(
            messages,
            chat_template=template_name,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self._model.device)
        do_sample = temperature > 0.0
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        if stop:
            for token in stop:
                idx = text.find(token)
                if idx >= 0:
                    text = text[:idx]
        return Completion(
            text=text.strip(),
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            completion_tokens=int(new_tokens.shape[0]),
        )

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> Iterator[str]:
        """Yield completion chunks. Falls back to one big chunk for HF backend."""

        result = self.generate(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        yield result.text


__all__ = ["Completion", "HfInferenceEngine"]