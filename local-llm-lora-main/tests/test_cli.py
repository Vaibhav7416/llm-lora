"""CLI smoke tests using :mod:`typer.testing.CliRunner`."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from local_llm_lora.cli import app


runner = CliRunner()


def test_help_exits_cleanly() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Fine-tune" in result.stdout


def test_dump_config_round_trip(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  name: foo/model\n", encoding="utf-8")
    out = tmp_path / "out.yaml"
    result = runner.invoke(app, ["dump-config", "--config", str(config), "--output", str(out)])
    assert result.exit_code == 0
    dumped = out.read_text(encoding="utf-8")
    assert "foo/model" in dumped


def test_train_command_requires_train_files(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("data:\n  train_files: []\n", encoding="utf-8")
    result = runner.invoke(app, ["train", "run", "--config", str(config)])
    assert result.exit_code != 0