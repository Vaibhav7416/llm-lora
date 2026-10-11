"""Perplexity on a held-out tokenised corpus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch.nn import functional as F

from local_llm_lora.data.preprocess import IGNORE_INDEX
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PerplexityResult:
    """Perplexity summary."""

    perplexity: float
    loss: float
    token_count: int
    example_count: int


def _shift_for_lm(labels: torch.Tensor) -> torch.Tensor:
    """Standard CLM shift: drop last logit, drop first label."""

    if labels.dim() != 2:
        raise ValueError("labels must be [batch, seq_len]")
    return labels[:, 1:]


@torch.no_grad()
def compute_perplexity(
    model,
    features: Iterable[dict[str, list[int]]],
    batch_size: int = 4,
    device: str | torch.device = "cuda",
) -> PerplexityResult:
    """Compute token-level perplexity, skipping ``IGNORE_INDEX`` labels."""

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    examples = 0
    batch: list[dict[str, list[int]]] = []

    for feature in features:
        batch.append(feature)
        if len(batch) == batch_size:
            loss, tokens = _eval_batch(model, batch, device)
            total_loss += loss * tokens
            total_tokens += tokens
            examples += len(batch)
            batch = []

    if batch:
        loss, tokens = _eval_batch(model, batch, device)
        total_loss += loss * tokens
        total_tokens += tokens
        examples += len(batch)

    if total_tokens == 0:
        raise ValueError("no non-ignored tokens in eval set; check label masking")

    avg_loss = total_loss / total_tokens
    ppl = float(torch.exp(torch.tensor(avg_loss)))
    result = PerplexityResult(perplexity=ppl, loss=avg_loss, token_count=total_tokens, example_count=examples)
    _LOGGER.info("perplexity=%.3f loss=%.4f tokens=%d", result.perplexity, result.loss, result.token_count)
    return result


def _eval_batch(model, batch: list[dict[str, list[int]]], device: str | torch.device) -> tuple[float, int]:
    """Run a batch through the model, return ``(sum_loss, num_tokens)``."""

    max_len = max(len(f["input_ids"]) for f in batch)
    pad_id = getattr(model.config, "pad_token_id", 0) or 0
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
    for i, feat in enumerate(batch):
        n = len(feat["input_ids"])
        input_ids[i, :n] = torch.tensor(feat["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(feat.get("attention_mask", [1] * n), dtype=torch.long)
        labels[i, :n] = torch.tensor(feat["labels"], dtype=torch.long)

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    labels = labels.to(device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = _shift_for_lm(labels)

    valid_mask = shift_labels != IGNORE_INDEX
    if not valid_mask.any():
        return 0.0, 0

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )
    return float(loss.item()), int(valid_mask.sum().item())


__all__ = ["PerplexityResult", "compute_perplexity"]