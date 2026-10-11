"""Ollama ``Modelfile`` builder + optional push."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from local_llm_lora.config import ExportConfig
from local_llm_lora.export.gguf import GgufArtifacts
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class OllamaArtifacts:
    """Result of :func:`build_modelfile`."""

    modelfile_path: Path
    model_name: str


def build_modelfile(
    gguf: GgufArtifacts,
    config: ExportConfig,
    template: str = "llama2",
    model_name: str | None = None,
) -> OllamaArtifacts:
    """Write a ``Modelfile`` next to the GGUF and return its path."""

    out_dir = gguf.gguf_path.parent
    name = model_name or _default_model_name(gguf.gguf_path)
    modelfile_path = out_dir / "Modelfile"

    contents = "\n".join(
        [
            f"FROM {gguf.gguf_path.name}",
            f"TEMPLATE {_ollama_template(template)}",
            'PARAMETER stop "<s>"',
            'PARAMETER stop "</s>"',
            "PARAMETER num_ctx 4096",
            "PARAMETER temperature 0.2",
            "",
        ]
    )
    modelfile_path.write_text(contents, encoding="utf-8")
    _LOGGER.info("wrote Modelfile at %s (model=%s)", modelfile_path, name)
    return OllamaArtifacts(modelfile_path=modelfile_path, model_name=name)


def push_to_ollama_registry(artifacts: OllamaArtifacts, registry: str | None = None) -> str:
    """Create the model in the local ``ollama`` daemon; optionally push."""

    binary = shutil.which("ollama")
    if binary is None:
        raise RuntimeError("`ollama` binary not found on PATH")

    create_cmd = [binary, "create", artifacts.model_name, "-f", str(artifacts.modelfile_path)]
    _LOGGER.info("running: %s", " ".join(create_cmd))
    proc = subprocess.run(create_cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ollama create failed: {proc.stderr.strip()}")

    if registry:
        push_cmd = [binary, "push", f"{registry}/{artifacts.model_name}"]
        _LOGGER.info("running: %s", " ".join(push_cmd))
        proc = subprocess.run(push_cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ollama push failed: {proc.stderr.strip()}")
        return f"{registry}/{artifacts.model_name}"

    return artifacts.model_name


def _default_model_name(gguf_path: Path) -> str:
    base = gguf_path.stem
    return base.replace(".", "-").lower()


def _ollama_template(name: str) -> str:
    if name in {"llama2", "llama-2"}:
        return (
            '[INST] <<SYS>>\\n{{ .System }}\\n<</SYS>>\\n\\n{{ .Prompt }} [/INST]'
        )
    if name in {"mistral", "qwen", "qwen2", "chatml"}:
        return "<|im_start|>system\\n{{ .System }}<|im_end|>\\n<|im_start|>user\\n{{ .Prompt }}<|im_end|>\\n<|im_start|>assistant"
    return "{{ .Prompt }}"


__all__ = ["OllamaArtifacts", "build_modelfile", "push_to_ollama_registry"]