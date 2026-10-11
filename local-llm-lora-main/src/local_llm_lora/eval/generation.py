"""Deterministic generation pass for evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from local_llm_lora.config import EvalConfig
from local_llm_lora.data.chat_templates import chat_template_for
from local_llm_lora.data.datasets import ChatRecord
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """One prompt's generated completion."""

    prompt: str
    completion: str
    prompt_tokens: int
    completion_tokens: int


@torch.no_grad()
def generate_completions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[ChatRecord],
    config: EvalConfig,
    chat_template: str = "auto",
    device: str | torch.device = "cuda",
) -> list[GenerationResult]:
    """Run greedy (or sampled) generation for each record."""

    model.eval()
    template_name = chat_template_for(tokenizer, chat_template)
    results: list[GenerationResult] = []

    for record in records:
        messages = record.to_messages()
        prompt_str = tokenizer.apply_chat_template(
            messages[:-1],
            chat_template=template_name,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

        do_sample = config.temperature > 0.0
        gen_kwargs: dict[str, object] = {
            "max_new_tokens": config.max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs.update({"temperature": config.temperature, "top_p": config.top_p})

        output_ids = model.generate(prompt_ids, **gen_kwargs)
        new_tokens = output_ids[0, prompt_ids.shape[1]:]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        results.append(
            GenerationResult(
                prompt=prompt_str,
                completion=completion,
                prompt_tokens=int(prompt_ids.shape[1]),
                completion_tokens=int(new_tokens.shape[0]),
            )
        )

    _LOGGER.info("generated %d completions", len(results))
    return results


__all__ = ["GenerationResult", "generate_completions"]