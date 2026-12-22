#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-${ASR_MODEL:-cohere-greek}}" in
    sophea|sophea-canary) model=sophea-canary ;;
    nemotron-unified|cohere|cohere-greek) model=${1:-${ASR_MODEL:-cohere-greek}} ;;
    parakeet|parakeet-ultra) model=parakeet-ultra ;;
    *) echo "Usage: $0 [sophea-canary|parakeet-ultra|nemotron-unified|cohere|cohere-greek]" >&2; exit 2 ;;
esac
if (( EUID == 0 )); then
    echo "Run this as your macOS user. The script uses sudo to install the service." >&2
    exit 1
fi
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
    echo "An Apple Silicon Mac is required." >&2
    exit 1
fi

python="$PWD/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Run uv sync --locked --python 3.12 first." >&2
    exit 1
fi
if [[ ( "$model" == cohere || "$model" == cohere-greek ) && ! -d .cache/cohere-runtime/mlx_audio/stt/models/cohere_asr_v2 ]]; then
    echo "Run /bin/sh scripts/setup-cohere.sh before installing Cohere." >&2
    exit 1
fi
label=local.custom-asr-live
service="system/$label"
plist="/Library/LaunchDaemons/$label.plist"
stage="$(mktemp -d)"
mkdir -p .run
cp "$plist" "$stage/old.plist" 2>/dev/null || true
rollback=0

unload() {
    if ! sudo launchctl print "$service" >/dev/null 2>&1; then return 0; fi
    sudo launchctl bootout "$service" || return 1
    for attempt in {1..15}; do
        if ! sudo launchctl print "$service" >/dev/null 2>&1; then return 0; fi
        sleep 1
    done
    echo "Timed out waiting for launchd to unload the worker." >&2
    return 1
}

cleanup() {
    if (( rollback )); then
        unload || true
        if [[ -f "$stage/old.plist" ]]; then
            if ! sudo install -o root -g wheel -m 644 "$stage/old.plist" "$plist" ||
               ! sudo launchctl enable "$service" ||
               ! sudo launchctl bootstrap system "$plist"; then
                echo "Could not restore the previous job. Backup: $stage/old.plist" >&2
                return
            fi
        else
            sudo rm -f "$plist"
        fi
    fi
    rm -f "$stage/old.plist" "$stage/new.plist" "$stage/health-url" "$stage/cache-path"
    rmdir "$stage"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$python" scripts/create-token.py
"$python" - "$stage" "$label" "$model" <<'PY'
import getpass
import os
import plistlib
import sys
from pathlib import Path

stage, label, model = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
root = Path.cwd()
old_path = stage / "old.plist"
old = plistlib.loads(old_path.read_bytes()) if old_path.exists() else {}
if old.get("WorkingDirectory", str(root)) != str(root):
    raise SystemExit("A different checkout owns this launchd label. Unload its job first.")
env = old.get("EnvironmentVariables", {})
host = os.getenv("ASR_HOST", env.get("ASR_HOST", "127.0.0.1"))
port = int(os.getenv("ASR_PORT", env.get("ASR_PORT", "8768")))
language = os.getenv("ASR_SOPHEA_LANGUAGE", env.get("ASR_SOPHEA_LANGUAGE", "el"))
fast = os.getenv("ASR_COHERE_FAST", env.get("ASR_COHERE_FAST", "1"))
if fast not in ("0", "1"):
    raise SystemExit("Use ASR_COHERE_FAST=0 or 1.")
if not 1 <= port <= 65535 or language not in ("el", "en"):
    raise SystemExit("Use a port from 1–65535 and a Sophea language of el or en.")
cache = str(Path(os.getenv("ASR_MODEL_CACHE", env.get("ASR_MODEL_CACHE", str(root / ".cache/models")))).resolve())
log = str(root / ".run/boot-worker.log")
job = {
    "Label": label, "WorkingDirectory": str(root), "UserName": getpass.getuser(),
    "ProgramArguments": ["/bin/sh", str(root / "scripts/start-worker.sh")],
    "EnvironmentVariables": {
        "HOME": str(Path.home()), "ASR_MODEL": model, "ASR_HOST": host, "ASR_PORT": str(port),
        "ASR_COHERE_FAST": fast, "ASR_SOPHEA_LANGUAGE": language, "ASR_MODEL_CACHE": cache, "HF_HUB_OFFLINE": "1",
        "ASR_TOKEN_FILE": str(root / ".secrets/asr-token"),
    },
    "RunAtLoad": True, "KeepAlive": True, "ThrottleInterval": 15,
    "StandardOutPath": log, "StandardErrorPath": log,
}
health_host = {"0.0.0.0": "127.0.0.1", "::": "[::1]"}.get(host, f"[{host}]" if ":" in host else host)
(stage / "new.plist").write_bytes(plistlib.dumps(job))
(stage / "health-url").write_text(f"http://{health_host}:{port}/health")
(stage / "cache-path").write_text(cache)
PY

ASR_MODEL_CACHE="$(cat "$stage/cache-path")" "$python" -m custom_asr.download "$model"
/usr/bin/plutil -lint "$stage/new.plist"
sudo -v
unload
rollback=1
sudo install -o root -g wheel -m 644 "$stage/new.plist" "$plist"
sudo launchctl enable "$service"
sudo launchctl bootstrap system "$plist"

health_url="$(cat "$stage/health-url")"
for attempt in {1..45}; do
    if curl --noproxy '*' -fsS --max-time 2 "$health_url" 2>/dev/null |
        "$python" -c 'import json, sys; h=json.load(sys.stdin); sys.exit(not(h.get("ready") and h.get("available_models") == [sys.argv[1]]))' "$model" 2>/dev/null; then
        rollback=0
        echo "$model is ready and configured to start on boot."
        exit 0
    fi
    sleep 2
done
echo "Worker did not become ready. Check .run/boot-worker.log." >&2
exit 1
