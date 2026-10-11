# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- ORPO / DPO preference fine-tuning loop (scaffold only).
- Speculative decoding pair (draft + target) for the inference server.
- Local NVMe dataset sharder for > 1 M example corpora.

### Changed
- `LocalLoraConfig` now exposes `seed_everything` as a top-level field.

## [0.4.1] - 2024-08-12

### Fixed
- GGUF export crashed on models with tied embeddings (`llama.cpp#4321`).
- Chat-template tokenizer cache leaked between processes; switched to
  `functools.cache` on a per-process tokenizer handle.

## [0.4.0] - 2024-07-28

### Added
- OpenAI-compatible `/v1/chat/completions` and `/v1/completions` endpoints
  with token-streaming over SSE.
- vLLM engine integration with `transformers` fallback for unsupported
  architectures.
- Eval suite: perplexity, BLEU-4, ROUGE-L, pass@k on HumanEval.

### Changed
- CLI moved from `argparse` to `typer`; all flags are now nested as
  `--section.field`.
- `TrainingArguments` switched to `transformers.Seq2SeqTrainingArguments`
  for parity with the HF ecosystem.

## [0.3.0] - 2024-06-14

### Added
- First-class QLoRA path with `bitsandbytes` 4-bit NF4 + double-quant.
- Paged AdamW 8-bit optimizer wrapper.
- `data.chat_templates` registry covering Llama-2, Mistral, Qwen, ChatML,
  Alpaca and ShareGPT.
- MLflow / W&B / local-JSON manifest logging.

### Changed
- Dropped `accelerate` launch wrapper in favour of plain `torchrun`.

## [0.2.0] - 2024-05-02

### Added
- LoRA merge utility (`export.merge.merge_adapter`) with bf16/fp16 outputs.
- YAML profiles in `config/` and a loader with pydantic validation.
- `Makefile` with `lint`, `typecheck`, `test`, `build` targets.

## [0.1.0] - 2024-04-09

### Added
- Initial release: chat-template dataset prep, LoRA training via PEFT,
  GGUF export, FastAPI inference server.
- CI matrix on Linux + macOS for Python 3.10 / 3.11.