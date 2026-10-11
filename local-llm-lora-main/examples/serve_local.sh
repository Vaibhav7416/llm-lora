#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-artifacts/toy/model}"
PORT="${PORT:-8000}"

llmlora serve --model "$MODEL" --host 0.0.0.0 --port "$PORT"