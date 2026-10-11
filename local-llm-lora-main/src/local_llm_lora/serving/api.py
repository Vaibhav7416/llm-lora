"""FastAPI app factory + runner."""

from __future__ import annotations

import time
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from local_llm_lora.config import ServingConfig
from local_llm_lora.serving.engine_hf import HfInferenceEngine
from local_llm_lora.serving.schemas import (
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    ChatMessage,
)
from local_llm_lora.utils.logging import configure_logging, get_logger

_LOGGER = get_logger(__name__)


def _select_engine(config: ServingConfig, model_path: str) -> Any:
    if config.engine == "vllm":
        from local_llm_lora.serving.engine_vllm import VllmInferenceEngine

        return VllmInferenceEngine(config, model_path)
    if config.engine == "transformers":
        return HfInferenceEngine(config, model_path)

    try:
        from local_llm_lora.serving.engine_vllm import VllmInferenceEngine

        engine: Any = VllmInferenceEngine(config, model_path)
        engine.load()
        return engine
    except Exception as exc:  # pragma: no cover - import guard
        _LOGGER.warning("vLLM unavailable (%s); using HF backend", exc)
        return HfInferenceEngine(config, model_path)


def create_app(config: ServingConfig, model_path: str) -> FastAPI:
    """Build the FastAPI app for a single model."""

    app = FastAPI(title="local-llm-lora", version="0.4.1")
    engine = _select_engine(config, model_path)
    engine.load()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "engine": type(engine).__name__}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"data": [{"id": model_path, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatCompletionRequest):
        messages = [m.model_dump() for m in request.messages]
        if request.stream:
            return StreamingResponse(
                _stream_chat(engine, request, messages),
                media_type="text/event-stream",
            )
        return _complete_chat(engine, request, messages)

    @app.on_event("shutdown")
    def _shutdown() -> None:  # pragma: no cover - lifecycle hook
        engine.close()

    return app


def _complete_chat(engine: Any, request: ChatCompletionRequest, messages: list[dict[str, str]]) -> ChatCompletionResponse:
    completion = engine.generate(
        messages,
        max_new_tokens=request.max_tokens or 256,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop,
    )
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=completion.text),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            total_tokens=completion.prompt_tokens + completion.completion_tokens,
        ),
    )


def _stream_chat(engine: Any, request: ChatCompletionRequest, messages: list[dict[str, str]]):
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    yield _format_chunk(
        ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionChunkDelta(role="assistant"),
                    finish_reason=None,
                )
            ],
        )
    )
    for piece in engine.stream(
        messages,
        max_new_tokens=request.max_tokens or 256,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop,
    ):
        yield _format_chunk(
            ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=ChatCompletionChunkDelta(content=piece),
                        finish_reason=None,
                    )
                ],
            )
        )
    yield _format_chunk(
        ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[ChatCompletionChunkChoice(index=0, delta=ChatCompletionChunkDelta(), finish_reason="stop")],
        )
    )
    yield "data: [DONE]\n\n"


def _format_chunk(chunk: ChatCompletionChunk) -> str:
    return f"data: {chunk.model_dump_json()}\n\n"


def serve(config: ServingConfig, model_path: str) -> None:
    """Run uvicorn until SIGINT."""

    configure_logging(level="INFO", backend="console")
    app = create_app(config, model_path)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


__all__ = ["create_app", "serve"]


def _raise_http(exc: Exception) -> None:  # pragma: no cover - convenience helper
    raise HTTPException(status_code=500, detail=str(exc)) from exc