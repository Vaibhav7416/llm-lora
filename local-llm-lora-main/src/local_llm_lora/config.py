"""Pydantic v2 configuration for the whole pipeline.

The single source of truth for every flag the CLI, the YAML loader and the
programmatic API accept. Anything that runs in the pipeline must validate
through :class:`LocalLoraConfig`; nothing else may read environment
variables directly.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

CONFIG_DIR_ENV = "LLMLORA_CONFIG_DIR"

ChatTemplate = Literal["auto", "llama2", "llama3", "mistral", "qwen", "chatml", "alpaca", "sharegpt"]
DType = Literal["auto", "fp16", "bf16", "fp32"]
QuantType = Literal["nf4", "fp4"]
LrScheduler = Literal["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"]
Optim = Literal["adamw_torch", "adamw_8bit", "paged_adamw_32bit", "paged_adamw_8bit", "adafactor"]
Engine = Literal["auto", "vllm", "transformers"]
LogBackend = Literal["console", "mlflow", "wandb", "json"]
GgufQuant = Literal["q2_k", "q3_k", "q3_k_s", "q4_0", "q4_k", "q4_k_s", "q5_0", "q5_k", "q5_k_s", "q6_k", "q8_0", "f16"]


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="meta-llama/Llama-2-7b-hf")
    revision: str = Field(default="main")
    dtype: DType = Field(default="auto")
    trust_remote_code: bool = Field(default=False)
    device_map: str | dict[str, int] = Field(default="auto")
    chat_template: ChatTemplate = Field(default="auto")
    use_flash_attention: bool = Field(default=False)


class QuantizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    bits: Literal[4, 8] = Field(default=4)
    quant_type: QuantType = Field(default="nf4")
    double_quant: bool = Field(default=True)
    compute_dtype: DType = Field(default="bf16")


class LoraConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    r: int = Field(default=8, ge=1, le=512)
    alpha: int = Field(default=16, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    bias: Literal["none", "all", "lora_only"] = Field(default="none")
    task_type: str = Field(default="CAUSAL_LM")


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_files: list[str] = Field(default_factory=list)
    eval_files: list[str] = Field(default_factory=list)
    max_seq_length: int = Field(default=2048, ge=64, le=32768)
    packing: bool = Field(default=False)
    eval_split: float = Field(default=0.05, ge=0.0, le=0.5)
    shuffle_seed: int = Field(default=42)
    assistant_only_loss: bool = Field(default=True)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_dir: str = Field(default="runs/default")
    epochs: float = Field(default=1.0, gt=0.0)
    per_device_batch_size: int = Field(default=8, ge=1)
    gradient_accumulation: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=2.0e-4, gt=0.0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    lr_scheduler: LrScheduler = Field(default="cosine")
    gradient_checkpointing: bool = Field(default=True)
    optim: Optim = Field(default="paged_adamw_8bit")
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=200, ge=1)
    eval_steps: int = Field(default=200, ge=1)
    save_total_limit: int = Field(default=3, ge=1)
    bf16: bool = Field(default=True)
    tf32: bool = Field(default=True)
    seed: int = Field(default=42)
    max_steps: int = Field(default=-1, ge=-1)


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    batch_size: int = Field(default=4, ge=1)


class ExportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    out_dir: str = Field(default="artifacts/default")
    merge_dtype: DType = Field(default="bf16")
    gguf_quantization: GgufQuant = Field(default="q4_k_m")
    ollama_registry: str = Field(default="")


class ServingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    engine: Engine = Field(default="auto")
    max_model_len: int = Field(default=4096, ge=128)
    gpu_memory_utilization: float = Field(default=0.90, gt=0.0, le=1.0)


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: LogBackend = Field(default="console")
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")


class LocalLoraConfig(BaseModel):
    """Root configuration. All nested sections are required."""

    model_config = ConfigDict(extra="forbid")

    project: str = Field(default="local-llm-lora")
    seed: int = Field(default=42)
    deterministic: bool = Field(default=True)

    model: ModelConfig = Field(default_factory=ModelConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    lora: LoraConfig = Field(default_factory=LoraConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("seed")
    @classmethod
    def _seed_in_range(cls, value: int) -> int:
        if not 0 <= value < 2**31:
            raise ValueError("seed must fit in a signed 32-bit integer")
        return value

    def to_flat_dict(self) -> dict[str, Any]:
        """Flatten nested config to ``"section.field"`` keys for CLI overrides."""

        flat: dict[str, Any] = {}
        for section in (
            "model",
            "quantization",
            "lora",
            "data",
            "training",
            "eval",
            "export",
            "serving",
            "logging",
        ):
            sub = getattr(self, section)
            for key, value in sub.model_dump().items():
                flat[f"{section}.{key}"] = value
        flat["seed"] = self.seed
        flat["deterministic"] = self.deterministic
        flat["project"] = self.project
        return flat


def _resolve_config_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    env_dir = os.environ.get(CONFIG_DIR_ENV)
    if env_dir:
        alt = Path(env_dir) / candidate
        if alt.is_file():
            return alt
    raise FileNotFoundError(f"Config file not found: {path}")


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> LocalLoraConfig:
    """Load a YAML profile and apply ``"section.field"`` overrides."""

    resolved = _resolve_config_path(path)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Top-level YAML in {resolved} must be a mapping")

    overrides = overrides or {}
    grouped: dict[str, dict[str, Any]] = {}
    for dotted, value in overrides.items():
        section, _, field = dotted.partition(".")
        if not field:
            raw[dotted] = value
            continue
        grouped.setdefault(section, {})[field] = value

    for section, fields in grouped.items():
        existing = raw.get(section, {})
        if not isinstance(existing, dict):
            existing = {}
        existing.update(fields)
        raw[section] = existing

    return LocalLoraConfig.model_validate(raw)


__all__ = [
    "LocalLoraConfig",
    "ModelConfig",
    "QuantizationConfig",
    "LoraConfig",
    "DataConfig",
    "TrainingConfig",
    "EvalConfig",
    "ExportConfig",
    "ServingConfig",
    "LoggingConfig",
    "load_config",
]