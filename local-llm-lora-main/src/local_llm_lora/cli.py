"""Typer CLI — the only entry point users touch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from local_llm_lora import __version__
from local_llm_lora.config import LocalLoraConfig, load_config
from local_llm_lora.utils.logging import configure_logging, get_logger

_LOGGER = get_logger(__name__)
_CONSOLE = Console()

app = typer.Typer(
    name="llmlora",
    help="Fine-tune, evaluate, export and serve local LLMs with LoRA / QLoRA.",
    no_args_is_help=True,
    add_completion=False,
)

train_app = typer.Typer(help="Run a LoRA / QLoRA training loop.", no_args_is_help=True)
eval_app = typer.Typer(help="Evaluate a trained adapter.", no_args_is_help=True)
export_app = typer.Typer(help="Export a merged / quantized artifact.", no_args_is_help=True)
app.add_typer(train_app, name="train")
app.add_typer(eval_app, name="eval")
app.add_typer(export_app, name="export")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"local-llm-lora {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", callback=_version_callback, is_eager=True),
) -> None:
    """Global options."""


def _apply_overrides(args: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in args:
        if "=" not in raw:
            raise typer.BadParameter(f"override '{raw}' must be 'section.field=value'")
        key, value = raw.split("=", 1)
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            overrides[key] = value
    return overrides


def _echo_config(config: LocalLoraConfig) -> None:
    table = Table(title=f"llmlora — {config.project}", show_lines=False)
    table.add_column("Section", style="bold")
    table.add_column("Field")
    table.add_column("Value")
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
        sub = getattr(config, section)
        for key, value in sub.model_dump().items():
            table.add_row(section, key, str(value))
    _CONSOLE.print(table)


@train_app.command("run")
def train_run(
    config_path: Path = typer.Option(..., "--config", "-c", help="YAML profile."),
    output_dir: Path | None = typer.Option(None, "--output-dir"),
    seed: int | None = typer.Option(None, "--seed"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    overrides: list[str] = typer.Option([], "--set", help="section.field=value (repeatable)."),
) -> None:
    """Run a single training job."""

    cfg = load_config(config_path, _apply_overrides(overrides))
    configure_logging(level="DEBUG" if verbose else cfg.logging.level, backend=cfg.logging.backend)
    if output_dir:
        cfg.training.output_dir = str(output_dir)
    if seed is not None:
        cfg.seed = seed
    _echo_config(cfg)

    from local_llm_lora.data.preprocess import PreprocessConfig, preprocess_batch
    from local_llm_lora.data.datasets import load_chat_dataset, make_train_eval_split
    from local_llm_lora.model.loader import load_model_and_tokenizer
    from local_llm_lora.model.peft import attach_lora_adapter
    from local_llm_lora.training.trainer import build_trainer

    if not cfg.data.train_files:
        raise typer.BadParameter("data.train_files must contain at least one path")

    records = load_chat_dataset(cfg.data.train_files)
    train_records, eval_records = make_train_eval_split(records, cfg.data.eval_split, cfg.seed)
    bundle = load_model_and_tokenizer(cfg.model, cfg.quantization)
    model = attach_lora_adapter(bundle.model, cfg.lora)

    pp_cfg = PreprocessConfig(
        max_seq_length=cfg.data.max_seq_length,
        assistant_only_loss=cfg.data.assistant_only_loss,
        chat_template=cfg.model.chat_template,
    )
    train_feats = preprocess_batch(train_records, bundle.tokenizer, pp_cfg)
    eval_feats = preprocess_batch(eval_records, bundle.tokenizer, pp_cfg) if eval_records else None

    trainer = build_trainer(cfg, model, bundle.tokenizer, train_feats, eval_feats)
    trainer.train()
    _LOGGER.info("adapter saved at %s/adapter", cfg.training.output_dir)


@eval_app.command("perplexity")
def eval_perplexity(
    adapter: Path = typer.Option(..., "--adapter"),
    base_model: str = typer.Option(..., "--base"),
    eval_file: Path = typer.Option(..., "--eval-file"),
    config_path: Path | None = typer.Option(None, "--config"),
    batch_size: int = typer.Option(4, "--batch-size"),
) -> None:
    """Compute perplexity on a JSONL file using a trained adapter."""

    from local_llm_lora.data.preprocess import PreprocessConfig, preprocess_batch
    from local_llm_lora.data.datasets import load_chat_dataset
    from local_llm_lora.eval.perplexity import compute_perplexity
    from local_llm_lora.model.loader import load_model_and_tokenizer
    from local_llm_lora.model.peft import load_lora_adapter

    cfg = load_config(config_path) if config_path else LocalLoraConfig()
    configure_logging(level=cfg.logging.level, backend=cfg.logging.backend)

    records = load_chat_dataset([str(eval_file)])
    bundle = load_model_and_tokenizer(cfg.model, cfg.quantization)
    model = load_lora_adapter(bundle.model, adapter)
    pp_cfg = PreprocessConfig(
        max_seq_length=cfg.data.max_seq_length,
        assistant_only_loss=False,
        chat_template=cfg.model.chat_template,
    )
    feats = preprocess_batch(records, bundle.tokenizer, pp_cfg)
    result = compute_perplexity(model, feats, batch_size=batch_size)
    _CONSOLE.print_json(data=result.__dict__)


@eval_app.command("generate")
def eval_generate(
    adapter: Path = typer.Option(..., "--adapter"),
    base_model: str = typer.Option(..., "--base"),
    eval_file: Path = typer.Option(..., "--eval-file"),
    config_path: Path | None = typer.Option(None, "--config"),
    output: Path = typer.Option(Path("runs/eval_outputs.jsonl"), "--output", "-o"),
) -> None:
    """Run deterministic completions and write them to a JSONL file."""

    from local_llm_lora.data.datasets import load_chat_dataset
    from local_llm_lora.eval.generation import generate_completions
    from local_llm_lora.eval.metrics import aggregate, bleu4, rouge_l
    from local_llm_lora.model.loader import load_model_and_tokenizer
    from local_llm_lora.model.peft import load_lora_adapter

    cfg = load_config(config_path) if config_path else LocalLoraConfig()
    configure_logging(level=cfg.logging.level, backend=cfg.logging.backend)

    records = load_chat_dataset([str(eval_file)])
    bundle = load_model_and_tokenizer(cfg.model, cfg.quantization)
    model = load_lora_adapter(bundle.model, adapter)

    completions = generate_completions(
        model, bundle.tokenizer, records, cfg.eval, chat_template=cfg.model.chat_template
    )

    bleu_scores: list[float] = []
    rouge_scores: list[float] = []
    out_path = output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record, result in zip(records, completions):
            reference = record.to_messages()[-1]["content"]
            b = bleu4(result.completion, reference)
            r = rouge_l(result.completion, reference)
            bleu_scores.append(b)
            rouge_scores.append(r)
            handle.write(
                json.dumps(
                    {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "completion": result.completion,
                        "reference": reference,
                        "bleu4": b,
                        "rouge_l": r,
                    }
                )
                + "\n"
            )

    _CONSOLE.print_json(
        data={
            "bleu4": aggregate(bleu_scores),
            "rouge_l": aggregate(rouge_scores),
            "n": len(completions),
            "output": str(out_path),
        }
    )


@export_app.command("merge")
def export_merge(
    adapter: Path = typer.Option(..., "--adapter"),
    base_model: str = typer.Option(..., "--base"),
    config_path: Path = typer.Option(..., "--config"),
    out_dir: Path | None = typer.Option(None, "--output-dir"),
) -> None:
    """Merge a LoRA adapter into the base weights."""

    from local_llm_lora.export.merge import merge_adapter

    cfg = load_config(config_path)
    if out_dir:
        cfg.export.out_dir = str(out_dir)
    artifacts = merge_adapter(base_model, adapter, cfg.export)
    _CONSOLE.print_json(data={"output_dir": str(artifacts.output_dir), "sha256": artifacts.sha256})


@export_app.command("gguf")
def export_gguf(
    adapter: Path = typer.Option(..., "--adapter"),
    base_model: str = typer.Option(..., "--base"),
    config_path: Path = typer.Option(..., "--config"),
    convert_script: Path | None = typer.Option(None, "--convert-script"),
) -> None:
    """Merge + convert to GGUF in the configured quantization."""

    from local_llm_lora.export.gguf import convert_to_gguf
    from local_llm_lora.export.merge import merge_adapter

    cfg = load_config(config_path)
    merged = merge_adapter(base_model, adapter, cfg.export)
    artifacts = convert_to_gguf(merged, cfg.export, convert_script=convert_script)
    _CONSOLE.print_json(data={"gguf": str(artifacts.gguf_path), "outtype": artifacts.outtype})


@export_app.command("ollama")
def export_ollama(
    gguf_path: Path = typer.Option(..., "--gguf"),
    push: bool = typer.Option(False, "--push"),
    registry: str | None = typer.Option(None, "--registry"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Build an Ollama ``Modelfile`` and (optionally) push it."""

    from local_llm_lora.export.gguf import GgufArtifacts
    from local_llm_lora.export.ollama import build_modelfile, push_to_ollama_registry

    cfg = load_config(config_path) if config_path else LocalLoraConfig()
    configure_logging(level=cfg.logging.level, backend=cfg.logging.backend)

    artifacts = GgufArtifacts(gguf_path=gguf_path, outtype="q4_k_m", sha256="")
    modelfile = build_modelfile(artifacts, cfg.export)
    if push:
        final = push_to_ollama_registry(modelfile, registry=registry)
        typer.echo(final)
    else:
        typer.echo(str(modelfile.modelfile_path))


@app.command("serve")
def serve_command(
    model: Path = typer.Option(..., "--model"),
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
    engine: str = typer.Option("auto", "--engine"),
) -> None:
    """Launch an OpenAI-compatible inference server."""

    from local_llm_lora.config import ServingConfig
    from local_llm_lora.serving.api import serve

    config = ServingConfig(host=host, port=port, engine=engine)  # type: ignore[arg-type]
    serve(config, str(model))


@app.command("inspect-model")
def inspect_model(
    name: str = typer.Option(..., "--name"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Print a quick architecture summary for a base model."""

    from local_llm_lora.model.loader import load_model_and_tokenizer
    from local_llm_lora.model.peft import attach_lora_adapter

    cfg = load_config(config_path) if config_path else LocalLoraConfig()
    cfg.model.name = name
    bundle = load_model_and_tokenizer(cfg.model, cfg.quantization)
    attach_lora_adapter(bundle.model, cfg.lora)
    _CONSOLE.print_json(data=bundle.arch_summary)


@app.command("dump-config")
def dump_config(
    config_path: Path = typer.Option(..., "--config"),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Resolve a YAML profile (with overrides applied) and echo the result."""

    overrides: dict[str, Any] = {}
    cfg = load_config(config_path, overrides)
    if output:
        output.write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=True), encoding="utf-8")
    else:
        _CONSOLE.print_yaml(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=True))


__all__ = ["app"]