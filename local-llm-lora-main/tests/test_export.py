"""GGUF/Ollama artefact builders (no shelling out)."""

from __future__ import annotations

from pathlib import Path

from local_llm_lora.export.gguf import GgufArtifacts
from local_llm_lora.export.ollama import build_modelfile


def test_build_modelfile_writes_file(tmp_path: Path) -> None:
    gguf = tmp_path / "model.q4_k_m.gguf"
    gguf.write_bytes(b"\x00" * 16)
    artifacts = GgufArtifacts(gguf_path=gguf, outtype="q4_K_M", sha256="")
    from local_llm_lora.config import ExportConfig

    cfg = ExportConfig(out_dir=str(tmp_path))
    modelfile = build_modelfile(artifacts, cfg, template="llama2")
    contents = modelfile.modelfile_path.read_text(encoding="utf-8")
    assert "FROM model.q4_k_m.gguf" in contents
    assert "PARAMETER" in contents
    assert modelfile.model_name == "model-q4_k_m-gguf"