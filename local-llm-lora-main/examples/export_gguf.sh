#!/usr/bin/env bash
set -euo pipefail

ADAPTER="${ADAPTER:-runs/toy/adapter}"
BASE="${BASE:-meta-llama/Llama-2-7b-hf}"
CONFIG="${CONFIG:-config/qlora-7b.yaml}"
OUT="${OUT:-artifacts/toy}"

echo "Merging adapter into base weights"
llmlora export merge --adapter "$ADAPTER" --base "$BASE" --config "$CONFIG" --output-dir "$OUT"

echo "Quantizing to GGUF"
llmlora export gguf --adapter "$ADAPTER" --base "$BASE" --config "$CONFIG"

echo "Done. Artifacts in $OUT"