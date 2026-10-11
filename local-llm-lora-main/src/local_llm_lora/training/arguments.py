"""Build :class:`transformers.Seq2SeqTrainingArguments` from our config."""

from __future__ import annotations

from transformers import Seq2SeqTrainingArguments

from local_llm_lora.config import LocalLoraConfig


def build_training_arguments(app_config: LocalLoraConfig) -> Seq2SeqTrainingArguments:
    cfg = app_config.training

    return Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler,
        gradient_checkpointing=cfg.gradient_checkpointing,
        optim=cfg.optim,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        eval_steps=cfg.eval_steps,
        save_total_limit=cfg.save_total_limit,
        bf16=cfg.bf16,
        tf32=cfg.tf32,
        seed=cfg.seed,
        max_steps=cfg.max_steps,
        predict_with_generate=False,
        report_to=[app_config.logging.backend] if app_config.logging.backend in {"mlflow", "wandb"} else [],
        remove_unused_columns=False,
        load_best_model_at_end=False,
        dataloader_num_workers=2,
        do_eval=False,
    )


__all__ = ["build_training_arguments"]