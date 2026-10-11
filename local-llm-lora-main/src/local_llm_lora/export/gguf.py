"""GGUF quantization via ``llama.cpp``'s ``convert.py``.

We shell out instead of in-process conversion; ``gguf-py`` moves fast and
pinning it in our wheel would break a lot of users. The CLI we expect is
``python llama.cpp/convert.py <model_dir> --outfile <out.gguf> --outtype <q>``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from local_llm_lora.config import ExportConfig, GgufQuant
from local_llm_lora.export.merge import MergedArtifacts
from local_llm_lora.utils.hashing import sha256_file
from local_llm_lora.utils.logging import get_logger

_LOGGER = get_logger(__name__)


_OUTTYPE_MAP: dict[GgufQuant, str] = {
    "q2_k": "q2_K",
    "q3_k": "q3_K",
    "q3_k_s": "q3_K_S",
    "q4_0": "q4_0",
    "q4_k": "q4_K",
    "q4_k_s": "q4_K_S",
    "q5_0": "q5_0",
    "q5_k": "q5_K",
    "q5_k_s": "q5_K_S",
    "q6_k": "q6_K",
    "q8_0": "q8_0",
    "f16": "f16",
}


@dataclass(frozen=True, slots=True)
class GgufArtifacts:
    """Result of :func:`convert_to_gguf`."""

    gguf_path: Path
    outtype: str
    sha256: str


def convert_to_gguf(
    merged: MergedArtifacts,
    config: ExportConfig,
    convert_script: str | Path | None = None,
) -> GgufArtifacts:
    """Quantize ``merged.model_dir`` to GGUF in the requested format."""

    outtype = _OUTTYPE_MAP[config.gguf_quantization]
    out_dir = merged.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gguf_path = out_dir / f"model.{config.gguf_quantization}.gguf"
    script = _resolve_convert_script(convert_script)
    cmd = [
        sys.executable,
        str(script),
        str(merged.model_dir),
        "--outfile",
        str(gguf_path),
        "--outtype",
        outtype,
    ]
    _LOGGER.info("running: %s", " ".join(cmd))
    if shutil.which(sys.executable) is None:
        raise RuntimeError(f"python interpreter {sys.executable!r} not on PATH")

    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"convert.py failed (rc={proc.returncode}); stderr={proc.stderr[-2000:] if proc.stderr else ''}"
        )

    digest = sha256_file(gguf_path)
    _LOGGER.info("gguf written to %s (sha256=%s)", gguf_path, digest)
    return GgufArtifacts(gguf_path=gguf_path, outtype=outtype, sha256=digest)


def _resolve_convert_script(provided: str | Path | None) -> Path:
    if provided:
        path = Path(provided).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"convert.py not found at {path}")
        return path
    env = Path(__file__).resolve().parents[4] / "third_party" / "llama.cpp" / "convert.py"
    if env.is_file():
        return env
    raise FileNotFoundError(
        "convert.py not provided and third_party/llama.cpp/convert.py not found; "
        "pass convert_script=... or set LLAMACPP_PATH env var"
    )


__all__ = ["GgufArtifacts", "convert_to_gguf"]