"""Trainer subclass + factory."""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer

from local_llm_lora.config import LocalLoraConfig
from local_llm_lora.data.collator import DataCollatorForCausalLM
from local_llm_lora.training.arguments import build_training_arguments
from local_llm_lora.training.callbacks import ManifestCallback, ProgressCallback
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


class LLMLoraTrainer(Trainer):
    """Trainer that disables cache for grad checkpointing and casts labels correctly."""

    def __init__(self, *args, tokenizer: PreTrainedTokenizerBase | None = None, **kwargs) -> None:
        super().__init__(*args, tokenizer=tokenizer, **kwargs)
        if hasattr(self.model, "config"):
            self.model.config.use_cache = False

    def compute_loss(  # type: ignore[override]
        self,
        model: PreTrainedModel,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.get("labels")
        if labels is not None and not torch.is_floating_point(labels):
            labels = labels.to(model.dtype) if hasattr(model, "dtype") else labels
        inputs["labels"] = labels
        outputs = model(**inputs)
        loss = outputs.loss
        if return_outputs:
            return loss, outputs
        return loss


def _to_hf(features: list[dict[str, list[int]]]) -> Dataset:
    if not features:
        raise ValueError("cannot build a Dataset from 0 features")
    columns = {
        "input_ids": [f["input_ids"] for f in features],
        "attention_mask": [f["attention_mask"] for f in features],
        "labels": [f["labels"] for f in features],
    }
    return Dataset.from_dict(columns)


def build_trainer(
    config: LocalLoraConfig,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_features: list[dict[str, list[int]]],
    eval_features: list[dict[str, list[int]]] | None = None,
) -> LLMLoraTrainer:
    """Assemble an :class:`LLMLoraTrainer` ready to ``.train()``."""

    args = build_training_arguments(config)
    collator = DataCollatorForCausalLM(tokenizer=tokenizer)

    train_ds = _to_hf(train_features)
    eval_ds = _to_hf(eval_features) if eval_features else None

    callbacks = [ProgressCallback(), ManifestCallback(args.output_dir, config.model_dump(mode="json"))]

    trainer = LLMLoraTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
    )
    _LOGGER.info(
        "trainer ready: train=%d eval=%s base=%s",
        len(train_ds),
        len(eval_ds) if eval_ds is not None else "none",
        config.model.name,
    )
    return trainer


def ensure_output_dir(path: str | Path) -> Path:
    """Create ``path`` if missing; return the absolute :class:`Path`."""

    out = Path(path).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


__all__ = ["LLMLoraTrainer", "build_trainer", "ensure_output_dir"]