#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [sophea-canary|parakeet-ultra|nemotron-unified|cohere|cohere-greek]" >&2
    exit 2
fi
if [ ! -x ./.venv/bin/python ]; then
    echo "Run uv sync --locked --python 3.12 first." >&2
    exit 1
fi
export ASR_MODEL="${1:-${ASR_MODEL:-cohere-greek}}"
if [ -z "${ASR_TOKEN:-}" ]; then
    export ASR_TOKEN_FILE="${ASR_TOKEN_FILE:-$PWD/.secrets/asr-token}"
fi
export ASR_MODEL_CACHE="${ASR_MODEL_CACHE:-$PWD/.cache/models}"
exec ./.venv/bin/python -m uvicorn custom_asr.app:app \
    --host "${ASR_HOST:-127.0.0.1}" --port "${ASR_PORT:-8768}" \
    --ws-max-size 65536 --ws-max-queue 8 --no-proxy-headers
