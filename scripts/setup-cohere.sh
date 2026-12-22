#!/bin/sh
# Keep the optional runtime isolated from the locked engines.
set -eu
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then
    echo 'Run uv sync --locked --python 3.12 first.' >&2
    exit 1
fi
model=${1:-${ASR_MODEL:-cohere-greek}}
if [ "$#" -gt 1 ] || { [ "$model" != cohere ] && [ "$model" != cohere-greek ]; }; then
    echo "Usage: $0 [cohere-greek|cohere]" >&2
    exit 2
fi
runtime=.cache/cohere-runtime
if [ ! -d "$runtime/mlx_audio/stt/models/cohere_asr_v2" ]; then
    uv pip install --python .venv/bin/python --no-deps --target "$runtime" \
        'mlx-audio @ https://github.com/Neywa-Labs/mlx-audio/archive/972abd575e6ac0e52026c4ced37bca1624ca50c7.zip'
fi
test -d "$runtime/mlx_audio/stt/models/cohere_asr_v2"
.venv/bin/python -m custom_asr.download "$model"
