"""vLLM inference backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from local_llm_lora.config import ServingConfig
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int


class VllmInferenceEngine:
    """Wrapper around ``vllm.LLM``."""

    def __init__(self, config: ServingConfig, model_path: str | Path) -> None:
        self.config = config
        self.model_path = str(model_path)
        self._llm = None

    def load(self) -> None:
        if self._llm is not None:
            return
        try:
            from vllm import LLM
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError("vllm is not installed; pip install 'local-llm-lora[vllm]'") from exc

        _LOGGER.info("loading vLLM model from %s", self.model_path)
        self._llm = LLM(
            model=self.model_path,
            max_model_len=self.config.max_model_len,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            dtype="bfloat16",
            trust_remote_code=False,
        )

    def close(self) -> None:
        self._llm = None

    def _sampling_params(self, max_new_tokens: int, temperature: float, top_p: float, stop: list[str] | None):
        from vllm import SamplingParams

        return SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or [],
        )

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
        if self._llm is None:
            raise RuntimeError("vLLM model not loaded")

        params = self._sampling_params(max_new_tokens, temperature, top_p, stop)
        outputs = self._llm.chat(messages, sampling_params=params, use_tqdm=False)
        if not outputs:
            raise RuntimeError("vLLM returned no outputs")
        out = outputs[0]
        return Completion(
            text=out.outputs[0].text.strip(),
            prompt_tokens=len(out.prompt_token_ids or []),
            completion_tokens=len(out.outputs[0].token_ids or []),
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
        """Yield tokens one at a time via vLLM's streaming API."""

        self.load()
        if self._llm is None:
            raise RuntimeError("vLLM model not loaded")

        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or [],
        )

        for chunk in self._llm.chat(messages, sampling_params=params, stream=True):
            for choice in chunk.outputs:
                piece = choice.text or ""
                if piece:
                    yield piece


__all__ = ["Completion", "VllmInferenceEngine"]