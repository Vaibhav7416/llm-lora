"""Merge a LoRA adapter into the base weights and save the result."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from local_llm_lora.config import ExportConfig
from local_llm_lora.utils.hashing import sha256_file
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


_DTYPE = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


@dataclass(frozen=True, slots=True)
class MergedArtifacts:
    """Result of :func:`merge_adapter`."""

    output_dir: Path
    model_dir: Path
    tokenizer_dir: Path
    sha256: str


def merge_adapter(
    base_model_path: str,
    adapter_dir: str | Path,
    config: ExportConfig,
) -> MergedArtifacts:
    """Merge ``adapter_dir`` into ``base_model_path`` and write ``out_dir``."""

    output_dir = Path(config.out_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dir = output_dir / "model"
    tokenizer_dir = output_dir / "tokenizer"

    base = _load_base_for_merge(base_model_path, torch_dtype=_DTYPE[config.merge_dtype])
    merged = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = merged.merge_and_unload()
    merged.save_pretrained(model_dir, safe_serialization=True, max_shard_size="5GB")

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.save_pretrained(tokenizer_dir)

    weight_file = next(model_dir.glob("model*.safetensors"), None)
    digest = sha256_file(weight_file) if weight_file else ""
    _LOGGER.info("merged model written to %s (sha256=%s)", model_dir, digest)

    return MergedArtifacts(output_dir=output_dir, model_dir=model_dir, tokenizer_dir=tokenizer_dir, sha256=digest)


def _load_base_for_merge(base_model_path: str, torch_dtype: torch.dtype):
    from transformers import AutoModelForCausalLM

    _LOGGER.info("loading base %s in %s for merge", base_model_path, torch_dtype)
    return AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )


__all__ = ["MergedArtifacts", "merge_adapter"]