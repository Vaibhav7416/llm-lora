"""Quantization config builder."""

from __future__ import annotations

from local_llm_lora.config import QuantizationConfig
from local_llm_lora.model.quantization import build_bnb_config


def test_build_bnb_config_returns_none_when_disabled() -> None:
    assert build_bnb_config(QuantizationConfig(enabled=False)) is None


def test_build_bnb_config_returns_none_for_none_input() -> None:
    assert build_bnb_config(None) is None


def test_build_bnb_config_4bit_settings(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _StubBnb:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("transformers.BitsAndBytesConfig", _StubBnb)

    cfg = QuantizationConfig(enabled=True, bits=4, quant_type="nf4", double_quant=True, compute_dtype="bf16")
    bnb = build_bnb_config(cfg)
    assert bnb is not None
    assert captured["load_in_4bit"] is True
    assert captured["load_in_8bit"] is False
    assert captured["bnb_4bit_quant_type"] == "nf4"
    assert captured["bnb_4bit_use_double_quant"] is True


def test_build_bnb_config_8bit_settings(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _StubBnb:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("transformers.BitsAndBytesConfig", _StubBnb)

    cfg = QuantizationConfig(enabled=True, bits=8, compute_dtype="fp16")
    build_bnb_config(cfg)
    assert captured["load_in_8bit"] is True
    assert captured["load_in_4bit"] is False