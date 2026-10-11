"""Config loading + validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_llm_lora.config import LocalLoraConfig, load_config


def test_default_config_is_valid() -> None:
    cfg = LocalLoraConfig()
    assert cfg.model.name == "meta-llama/Llama-2-7b-hf"
    assert cfg.lora.r == 8
    assert cfg.quantization.bits == 4


def test_load_yaml(tmp_path: Path) -> None:
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        "model:\n  name: foo/model\nlora:\n  r: 4\n", encoding="utf-8"
    )
    cfg = load_config(yaml_path)
    assert cfg.model.name == "foo/model"
    assert cfg.lora.r == 4


def test_overrides_applied_via_dotted_keys(tmp_path: Path) -> None:
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text("model:\n  name: foo/model\n", encoding="utf-8")
    cfg = load_config(yaml_path, {"lora.r": 32, "training.epochs": 5})
    assert cfg.lora.r == 32
    assert cfg.training.epochs == 5


def test_invalid_seed_rejected() -> None:
    with pytest.raises(ValueError):
        LocalLoraConfig(seed=2**40)


def test_to_flat_dict_includes_all_sections() -> None:
    cfg = LocalLoraConfig()
    flat = cfg.to_flat_dict()
    assert "lora.r" in flat
    assert "training.learning_rate" in flat
    assert "serving.port" in flat


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")