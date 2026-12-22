#!/bin/bash
set -eu
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 sophea|parakeet|nemotron-unified|cohere|cohere-greek" >&2
    exit 2
fi
exec /bin/bash "$(dirname "$0")/install-asr-boot.sh" "$1"
