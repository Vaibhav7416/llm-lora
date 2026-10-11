"""End-to-end QLoRA training on the bundled toy dataset.

Usage:
    python examples/train_qlora.py
"""

from __future__ import annotations

from pathlib import Path

from local_llm_lora.config import LocalLoraConfig
from local_llm_lora.data.datasets import load_chat_dataset, make_train_eval_split
from local_llm_lora.data.preprocess import PreprocessConfig, preprocess_batch
from local_llm_lora.model.loader import load_model_and_tokenizer
from local_llm_lora.model.peft import attach_lora_adapter
from local_llm_lora.training.trainer import build_trainer
from local_llm_lora.utils.logging import configure_logging


def main() -> None:
    configure_logging(level="INFO")
    config = LocalLoraConfig.model_validate_yaml(
        (Path(__file__).parents[1] / "config" / "default.yaml").read_text(encoding="utf-8")
    )
    config.data.train_files = [str(Path(__file__).parent / "data" / "toy_chat.jsonl")]
    config.training.output_dir = "runs/toy"
    config.training.epochs = 1

    records = load_chat_dataset(config.data.train_files)
    train_records, eval_records = make_train_eval_split(records, config.data.eval_split, config.seed)
    bundle = load_model_and_tokenizer(config.model, config.quantization)
    model = attach_lora_adapter(bundle.model, config.lora)

    pp = PreprocessConfig(
        max_seq_length=config.data.max_seq_length,
        assistant_only_loss=config.data.assistant_only_loss,
        chat_template=config.model.chat_template,
    )
    train_feats = preprocess_batch(train_records, bundle.tokenizer, pp)
    eval_feats = preprocess_batch(eval_records, bundle.tokenizer, pp) if eval_records else None

    trainer = build_trainer(config, model, bundle.tokenizer, train_feats, eval_feats)
    trainer.train()


if __name__ == "__main__":
    main()