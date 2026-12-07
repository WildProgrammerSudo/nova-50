#!/usr/bin/env bash
set -euo pipefail
: "${NOVA_MODEL_PATH:=models/nova-50-q4_k_m.gguf}"
export NOVA_MODEL_PATH
exec uvicorn nova.api:app --host "${NOVA_HOST:-0.0.0.0}" --port "${NOVA_PORT:-8000}"
