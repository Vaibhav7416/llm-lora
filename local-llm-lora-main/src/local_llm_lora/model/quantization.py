"""``bitsandbytes`` 4/8-bit quantization config builder."""

from __future__ import annotations

import torch

from local_llm_lora.config import QuantizationConfig
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


_DTYPE_FOR_NAME = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def build_bnb_config(config: QuantizationConfig | None):
    """Build a :class:`bitsandbytes.BitsAndBytesConfig`, or return ``None``."""

    if config is None or not config.enabled:
        return None
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError("transformers is required for quantization") from exc

    compute_dtype = _DTYPE_FOR_NAME[config.compute_dtype]
    common = {
        "bnb_4bit_compute_dtype": compute_dtype,
        "bnb_4bit_use_double_quant": config.double_quant,
        "bnb_4bit_quant_type": config.quant_type,
        "llm_int8_skip_modules": ["lm_head"],
        "llm_int8_enable_fp32_cpu_offload": False,
    }

    if config.bits == 4:
        kwargs = {
            "load_in_4bit": True,
            "load_in_8bit": False,
        }
    else:
        kwargs = {
            "load_in_4bit": False,
            "load_in_8bit": True,
        }
    kwargs.update(common)
    cfg = BitsAndBytesConfig(**kwargs)
    _LOGGER.info("quantization bits=%d type=%s compute=%s", config.bits, config.quant_type, compute_dtype)
    return cfg


__all__ = ["build_bnb_config"]