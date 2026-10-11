"""Custom Trainer callbacks."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from local_llm_lora.utils.hashing import sha256_file, sha256_text
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


class ProgressCallback(TrainerCallback):
    """Pretty one-line-per-step logger."""

    def __init__(self) -> None:
        self._last_step: int = -1

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs: dict[str, Any] | None = None) -> None:  # type: ignore[override]
        if logs is None or state.global_step == self._last_step:
            return
        self._last_step = state.global_step
        loss = logs.get("loss")
        lr = logs.get("learning_rate")
        epoch = logs.get("epoch", state.epoch)
        _LOGGER.info("step=%d epoch=%.3f loss=%s lr=%s", state.global_step, epoch, loss, lr)


class ManifestCallback(TrainerCallback):
    """Write a ``manifest.json`` containing the run fingerprint."""

    def __init__(self, output_dir: str, config_snapshot: dict[str, Any]) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config_snapshot = config_snapshot

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl) -> None:  # type: ignore[override]
        adapter_dir = self.output_dir / "adapter"
        adapter_sha = ""
        if adapter_dir.exists():
            adapter_sha = _dir_sha256(adapter_dir)
        manifest = {
            "project": self.config_snapshot.get("project"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(self.output_dir),
            "global_step": state.global_step,
            "best_metric": state.best_metric,
            "adapter_sha256": adapter_sha,
            "config": self.config_snapshot,
        }
        path = self.output_dir / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        _LOGGER.info("wrote manifest %s (adapter sha256=%s)", path, adapter_sha)


def _dir_sha256(path: Path) -> str:
    """Concatenate-and-hash everything under a directory (cheap fingerprint)."""

    accumulator = hashlib_sha = None
    import hashlib

    h = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            h.update(child.relative_to(path).as_posix().encode("utf-8"))
            h.update(sha256_file(child).encode("ascii"))
    return h.hexdigest()


__all__ = ["ManifestCallback", "ProgressCallback"]