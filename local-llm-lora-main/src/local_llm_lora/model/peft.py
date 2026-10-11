"""LoRA adapter attach / reload helpers built on 🤗 PEFT."""

from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import PreTrainedModel

from local_llm_lora.config import LoraConfig as AppLoraConfig
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


def attach_lora_adapter(model: PreTrainedModel, config: AppLoraConfig) -> PreTrainedModel:
    """Wrap ``model`` with a PEFT LoRA adapter and return the wrapped model."""

    if not config.enabled:
        _LOGGER.info("lora disabled; returning base model")
        return model

    peft_cfg = LoraConfig(
        r=config.r,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        bias=config.bias,
        target_modules=list(config.target_modules),
        task_type=config.task_type,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except (ValueError, RuntimeError):
            pass
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    _LOGGER.info(
        "lora attached r=%d alpha=%d targets=%s",
        config.r,
        config.alpha,
        ",".join(config.target_modules),
    )
    return model


def load_lora_adapter(base_model: PreTrainedModel, adapter_dir: str | Path) -> PreTrainedModel:
    """Reload a previously saved adapter onto ``base_model``."""

    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"adapter directory not found: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, str(adapter_path), torch_dtype=torch.bfloat16)
    _LOGGER.info("loaded adapter from %s", adapter_path)
    return model


def count_trainable(model: PreTrainedModel) -> tuple[int, int]:
    """Return ``(trainable_params, total_params)``."""

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


__all__ = ["attach_lora_adapter", "count_trainable", "load_lora_adapter"]