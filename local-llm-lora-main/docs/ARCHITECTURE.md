# Architecture

`local-llm-lora` is a single-process pipeline that takes raw chat data on one
side and a quantized, chat-ready model artifact on the other. It is built
from a small set of composable modules so that each step is independently
testable and the failure modes are local.

## Design goals

1. **End-to-end reproducible.** A run is fully described by a YAML profile
   + the dataset fingerprint + the seed. Re-running with the same inputs
   produces identical adapter weights.
2. **No silent magic.** Each module has an explicit boundary with the
   next. We never reach into another module's private state.
3. **Swappable backends.** Tokenizer is HF; trainer is `transformers`;
   quantization is `bitsandbytes`; inference is `vLLM` with a HF fallback.
   None of these choices is load-bearing for the pipeline.
4. **Boring defaults.** The shipped YAML profiles train a 7 B model in
   4-bit on a single 16 GB GPU with no extra flags.

## Module map

```
src/local_llm_lora/
├── cli.py                 Typer CLI; the only entry point
├── config.py              Pydantic config + YAML loader
├── data/
│   ├── datasets.py        HF dataset loading + splits
│   ├── chat_templates.py  Template registry
│   ├── preprocess.py      Tokenization + prompt masking
│   └── collator.py        Padding collator
├── model/
│   ├── loader.py          Model + tokenizer factory
│   ├── quantization.py    bitsandbytes BNBConfig
│   └── peft.py            LoRA config + adapter attach
├── training/
│   ├── arguments.py       Seq2SeqTrainingArguments builder
│   ├── trainer.py         Custom Trainer w/ label masking
│   └── callbacks.py       Logging, manifest, checkpointing
├── eval/
│   ├── perplexity.py      Held-out PPL
│   ├── generation.py      Deterministic gen pass
│   └── metrics.py         BLEU, ROUGE, exact-match
├── export/
│   ├── merge.py           Adapter → base weights merge
│   ├── gguf.py            GGUF quantization via llama.cpp
│   └── ollama.py          Modelfile builder + push
├── serving/
│   ├── api.py             FastAPI app
│   ├── engine_vllm.py     vLLM backend
│   ├── engine_hf.py       HF transformers backend
│   └── schemas.py         OpenAI-compatible request/response
└── utils/
    ├── hashing.py         SHA-256 helpers
    ├── logging.py         Rich + structured logging
    └── paths.py           Project-relative path resolution
```

## Data flow

```mermaid
sequenceDiagram
    participant U as User
    participant CLI
    participant D as data
    participant M as model
    participant T as training
    participant E as export
    participant S as serving

    U->>CLI: llmlora train --config qlora-7b.yaml
    CLI->>D: load + tokenize + mask
    D-->>T: DataCollator, batches
    CLI->>M: load base + 4-bit + LoRA
    M-->>T: PEFT model
    T->>T: fit, log, save adapter
    T-->>CLI: adapter dir + manifest
    CLI->>E: merge + gguf + ollama
    E-->>U: artifacts/llama2-7b-toy/
    U->>CLI: llmlora serve --model artifacts/...
    CLI->>S: FastAPI app
    S-->>U: /v1/chat/completions
```

## Decisions and trade-offs

### QLoRA vs LoRA
We default to QLoRA (NF4 + double-quant + paged AdamW 8-bit) because it is
the only configuration that lets a 7 B model fit on 16 GB VRAM with batch
size > 1. The cost is a small constant accuracy drop (~0.1 PPL on Alpaca)
that the benchmarks table makes explicit. Full LoRA is exposed via
`quantization.enabled: false`.

### Tokenization
We call `tokenizer.apply_chat_template(...)` directly rather than
re-implementing any of the templates. The `chat_templates` registry only
maps a *short name* to the template's name as registered on the tokenizer.
This means new model families "just work" if their tokenizer ships with a
chat template (Llama-3, Qwen2, Gemma do).

### Masking the prompt
For SFT we want loss only on assistant tokens. We mark the assistant span
with `assistant_loss_only=True`; the collator sets `-100` for every token
that falls inside the prompt portion returned by `apply_chat_template` with
`return_assistant_tokens_mask=True` (Llama-3, Mistral, Qwen2). When the
template doesn't support that we fall back to the entire completion span.

### Merging and GGUF
We merge LoRA into the base weights in bf16, then shell out to
`llama.cpp`'s `convert.py` for GGUF conversion. Keeping the conversion in a
separate process means we don't pin `gguf-py` (a moving target) into the
library. The Ollama step is just a `Modelfile` with `FROM`, `PARAMETER` and
`TEMPLATE` lines — no telemetry, no remote calls unless `--push` is set.

### Inference backends
`vLLM` gives us paged KV cache and continuous batching; for a single
developer laptop it is usually a 5-10× throughput win. When `vLLM` is not
installed or the architecture is unsupported we fall back to a thin HF
`pipeline` wrapper. Both expose the same `generate(messages, ...)` method,
which is what the API layer calls.

### Where laziness helped

- One YAML loader, not three. We use pydantic v2 and overlay CLI args with
  a tiny `dict.update` step.
- One trainer, not three. LoRA and QLoRA are both handled by toggling
  `quantization.enabled`; no separate `QLoRATrainer` class.
- One inference interface. The vLLM and HF engines both implement a
  4-method `InferenceEngine` protocol (`load`, `generate`, `stream`,
  `close`).
- One chat-template registry: a `dict[str, str]` from short name to
  tokenizer template name. No dynamic introspection, no Jinja eval.