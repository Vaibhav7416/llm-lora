"""Logging setup backed by :mod:`rich` for pretty console output."""

from __future__ import annotations

import logging
import os
import sys
from typing import Literal

from rich.logging import RichHandler

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_CONFIGURED = False


def configure_logging(level: LogLevel = "INFO", backend: str = "console") -> None:
    """Configure the root logger exactly once per process."""

    global _CONFIGURED
    if _CONFIGURED:
        return

    root = logging.getLogger()
    root.setLevel(getattr(logging, level))

    for handler in list(root.handlers):
        root.removeHandler(handler)

    if backend == "console":
        handler: logging.Handler = RichHandler(
            rich_tracebacks=True,
            show_time=True,
            show_path=False,
            markup=False,
        )
    else:
        handler = logging.StreamHandler(stream=sys.stderr)

    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)

    for noisy in ("transformers", "datasets", "peft", "accelerate", "bitsandbytes"):
        logging.getLogger(noisy).setLevel(max(logging.getLogger(noisy).level, logging.WARNING))

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger; calls :func:`configure_logging` with env defaults."""

    env_level = os.environ.get("LLMLORA_LOG_LEVEL", "INFO")
    configure_logging(level=env_level)  # type: ignore[arg-type]
    return logging.getLogger(name)


__all__ = ["configure_logging", "get_logger"]