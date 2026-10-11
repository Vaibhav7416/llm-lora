"""Model and tokenizer factory.

The factory is the single place that talks to ``transformers``. Every other
module receives either a ready :class:`PreTrainedModel` + tokenizer pair, or
nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from local_llm_lora.config import ModelConfig, QuantizationConfig
from local_llm_lora.model.quantization import build_bnb_config
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


_DTYPE_MAP = {
    "auto": "auto",
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """Result of :func:`load_model_and_tokenizer`."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    arch_summary: dict[str, Any]


def _select_attn_impl(use_flash: bool) -> str:
    if not use_flash:
        return "eager"
    try:
        import flash_attn  # noqa: F401
    except Exception:
        _LOGGER.warning("flash-attn not importable; falling back to eager attention")
        return "eager"
    return "flash_attention_2"


def load_model_and_tokenizer(
    config: ModelConfig,
    quantization: QuantizationConfig | None = None,
) -> ModelBundle:
    """Load a base causal-LM and its tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(
        config.name,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    bnb_config = build_bnb_config(quantization) if quantization and quantization.enabled else None
    torch_dtype = _DTYPE_MAP[config.dtype]
    attn_impl = _select_attn_impl(config.use_flash_attention)

    model_kwargs: dict[str, Any] = {
        "revision": config.revision,
        "trust_remote_code": config.trust_remote_code,
        "device_map": config.device_map,
        "attn_implementation": attn_impl,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        if torch_dtype == "auto":
            model_kwargs["torch_dtype"] = bnb_config.bnb_4bit_compute_dtype or torch.bfloat16
        else:
            model_kwargs["torch_dtype"] = torch_dtype
    else:
        model_kwargs["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(config.name, **model_kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = False  # required for grad checkpointing
        if quantization and quantization.enabled:
            model.config.pretraining_tp = 1

    arch_summary = peek_model_architecture(model)
    _LOGGER.info("loaded %s arch=%s dtype=%s attn=%s", config.name, arch_summary["arch"], model.dtype, attn_impl)
    return ModelBundle(model=model, tokenizer=tokenizer, arch_summary=arch_summary)


def peek_model_architecture(model: PreTrainedModel) -> dict[str, Any]:
    """Return a small summary dict useful for CLI inspection."""

    cfg = model.config
    summary: dict[str, Any] = {
        "arch": cfg.architectures[0] if cfg.architectures else cfg.model_type,
        "hidden_size": getattr(cfg, "hidden_size", None),
        "num_attention_heads": getattr(cfg, "num_attention_heads", None),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    summary["trainable_pct"] = round(
        100.0 * summary["trainable_params"] / max(summary["total_params"], 1), 4
    )
    return summary


__all__ = ["ModelBundle", "load_model_and_tokenizer", "peek_model_architecture"]