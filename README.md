# Custom ASR Live

Self-host speech recognition on an **Apple Silicon Mac**. HomeBuddy or the included browser page streams microphone audio to your Mac and receives partial and final transcripts. The worker runs one model and serves one live session at a time. No shared API key or external speech service is required.

```text
HomeBuddy / browser  ── PCM audio ──►  Mac worker  ──►  selected MLX model
                     ◄── partial and final text ─────┘
```

This is the speech service, not an insight generator. HomeBuddy can forward text separately to ProactiveAI. Local transcription does not make downstream AI services offline.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git on macOS. Run these commands in Terminal. The initial setup needs internet access for dependencies and model weights.

### 1. Clone and generate your own token

```sh
git clone --branch feature/self-hosted-models https://github.com/FilipposPirpilidis/custom-asr-live.git
cd custom-asr-live
uv sync --locked --python 3.12
.venv/bin/python scripts/create-token.py
```

The script generates 32 random bytes, writes a URL-safe token to `.secrets/asr-token` with owner-only permissions (`0600`), and never prints it. Running the command again keeps your existing token. Do not copy another installation’s `.secrets` directory.

### 2. Start the worker

For the default **Cohere Greek Enhanced MLX 6-bit**, prepare the model locally, then start the server:

```sh
/bin/sh scripts/setup-cohere.sh cohere-greek
/bin/sh scripts/start-worker.sh cohere-greek
```

Keep this Terminal open. The setup script installs a [pinned MLX Audio build](https://github.com/Neywa-Labs/mlx-audio/tree/972abd575e6ac0e52026c4ced37bca1624ca50c7) under `.cache/cohere-runtime/`. It does not replace the version in `.venv`. Only the two Cohere engines need this runtime.

Greek setup downloads [Petrouil’s Greek fine-tune at `f3802b55`](https://huggingface.co/Petrouil/cohere-transcribe-2.0-nano-greek/tree/f3802b55803913a14cb51a17a35ace18e2ae2881) and [Original at `b4962a7a`](https://huggingface.co/nativ-community/cohere-transcribe-2.0-nano-6bit/tree/b4962a7abc437c0664c56d85ea91719d0ca160e7). It checks SHA-256 for conversion inputs, uses Original’s config and tensor header as a layout reference, and quantizes Greek weights locally on CPU (affine 6-bit, groups of 64). It checks tensor names, shapes and types before publishing a separate `cohere-greek-<revision>-mlx-6bit` directory in the model cache. Keep space for both downloads and the conversion. Rerunning setup verifies the cached result. If validation fails, move the affected cache directory aside before retrying. No weights are bundled.

For **Original only**, use `/bin/sh scripts/setup-cohere.sh cohere` and `/bin/sh scripts/start-worker.sh cohere`. Without arguments, setup and start use `ASR_MODEL` or `cohere-greek`.

### 3. Check readiness and authentication

Open a second Terminal in the checkout. The default listener accepts connections only from this Mac.

```sh
curl -fsS http://127.0.0.1:8768/health
```

Wait for `ready: true`, `browser_auth_required: true` and the selected engine in `available_models`. Health is public; use this additional check to confirm that your token works without printing it:

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import httpx
with httpx.Client(base_url="http://127.0.0.1:8768", trust_env=False) as client:
    if client.get("/v1/models").status_code != 401:
        raise SystemExit("Expected a 401 without a token")
    token = Path(".secrets/asr-token").read_text().strip()
    result = client.get("/v1/models", headers={"Authorization": "Bearer " + token})
    result.raise_for_status()
    print("Authenticated:", result.json()["models"][0]["id"])
PY
```

## Choose a model

Stop the foreground worker with **Ctrl+C** before switching. Replace `MODEL` in `/bin/sh scripts/start-worker.sh MODEL` with one key below. With no argument, the script uses `ASR_MODEL` or defaults to `cohere-greek`. If upgrading from the old default, pass `parakeet-ultra` explicitly to keep it.

| Worker key | Checkpoint | Language and streaming |
| --- | --- | --- |
| `cohere-greek` | [Cohere Greek Enhanced MLX 6-bit](https://huggingface.co/Petrouil/cohere-transcribe-2.0-nano-greek) | Default. `auto`, `el`, `en`. Run Greek setup first. |
| `cohere` | [Cohere Original MLX 6-bit](https://huggingface.co/nativ-community/cohere-transcribe-2.0-nano-6bit) | `auto`, `el`, `en`. Re-decodes the segment; run the setup script first. |
| `sophea-canary` | [Sophea-Canary BF16](https://huggingface.co/KIEFERSA/Sophea-Canary-ASR-mlx) | Greek by default. Set `ASR_SOPHEA_LANGUAGE=en` for English. Re-decodes the segment. |
| `nemotron-unified` | [Nemotron Labs Unified ASR 0.6B BF16](https://huggingface.co/mlx-community/nemotron-labs-unified-asr-0.6b-bf16) | Incremental decoding with `auto`, `el`, `en` prompts. |
| `parakeet-ultra` | [Parakeet Ultra FP16](https://huggingface.co/beshkenadze/parakeet-ultra-mlx-fp16) | Automatic language detection. Re-decodes the segment. |

For example, to serve Greek with Sophea:

```sh
ASR_SOPHEA_LANGUAGE=el /bin/sh scripts/start-worker.sh sophea-canary
```

Both Cohere models default to fast **manual** mode. The first partial is eligible after 500 ms of buffered audio. Later updates adapt to decode time and backlog. A natural pause can commit a segment before release. Append each final once, replace only the current partial, and wait for `done` after finish. Use `ASR_COHERE_FAST=0 /bin/sh scripts/start-worker.sh cohere-greek` to restore one-second polling without pause commits or result reuse. Automatic mode is unchanged.

Each engine uses a pinned checkpoint. Prepare Cohere first as above; other engines download missing weights on first launch to `.cache/models/`. Use `ASR_MODEL_CACHE` to change the weight cache. To prefetch an engine without starting the server, run `.venv/bin/python -m custom_asr.download MODEL`. After setup and download, `HF_HUB_OFFLINE=1` restricts model loading to cached files. For every engine, replace provisional text with the latest partial; do not concatenate revisions.

## Test with your microphone

1. Open [the microphone page](http://127.0.0.1:8768/).
2. Copy your locally generated token with `pbcopy < .secrets/asr-token` and paste it into **API token**.
3. Select **Start microphone**, give the browser permission, speak, and select **Finish**.

The model name and decode timing appear on the page. The token file is private to your Mac user and token creation preserves an existing token. The browser keeps the token and test history in memory. The worker does not save audio or transcripts.

Keep the worker Terminal open while you test. When Uvicorn prints `Application startup complete` and announces its listening address, the model is ready. To verify from another Terminal, run `curl -fsS http://127.0.0.1:8768/health`.

**Shutdown traceback.** After you press **Ctrl+C**, Uvicorn may print `Shutting down` followed by `KeyboardInterrupt` or `asyncio.CancelledError`. That traceback can occur during an intentional shutdown. Run the same startup command again to reuse the cached model. If the worker stops on its own, check the log before `Shutting down` for clues.

## Connect HomeBuddy

1. For a phone on another device, use a trusted HTTPS reverse proxy or private tunnel with WebSocket upgrades to the loopback worker. Do not forward the unencrypted worker port to the internet. The browser microphone requires localhost or HTTPS.
2. In HomeBuddy’s **Custom ASR** settings enter your server address and port. Use the public-facing port of your secure proxy, not the loopback address of the phone. The native worker defaults to `8768` (`ASR_PORT`); `ASR_HOST` selects the bind address.
3. On the Mac, copy the token using `pbcopy < .secrets/asr-token`. Paste it into the token field, choose **Test connection**, then select **Custom ASR** for the feature you want. Clear the clipboard after use. Never put tokens in URLs, screenshots or issues.
4. Close any browser microphone session before using HomeBuddy. The worker accepts one active stream.

### Rotate a token

Stop the worker and any gateway. Move the old token to a secure location outside the checkout, rerun `.venv/bin/python scripts/create-token.py`, restart, and update each client. If a custom `ASR_TOKEN_FILE` or `ASR_TOKEN` is set, update that source instead. The standard setup uses neither shell override.

The worker accepts bearer-authenticated native clients at `/v1/asr/stream`. Read the [API reference](API.md) for the audio framing, partial/final events, and the client handshake.

## Optional deployment

### Start on macOS boot

From a local checkout, install a system LaunchDaemon that runs as your macOS user. The installer downloads the selected model before switching the job.

```sh
/bin/bash scripts/install-asr-boot.sh sophea-canary
/bin/bash scripts/switch-model.sh parakeet
/bin/bash scripts/switch-model.sh sophea
```

All five worker keys are supported. Prepare Cohere before selecting it. A successful switch becomes the model used at the next boot. The switch keeps the configured host, port, Sophea language and `ASR_COHERE_FAST` setting. Check status with `sudo launchctl print system/local.custom-asr-live` and read `.run/boot-worker.log` for worker output. Restart with `sudo launchctl kickstart -k system/local.custom-asr-live`.

### Docker API gateway

On an Apple Silicon Mac with Docker Desktop running, `ASR_MODEL=sophea-canary ./start-asr.sh` starts the native worker and the Docker gateway at [port 8769](http://127.0.0.1:8769/). Set `ASR_MODEL` to any key above (prepare Cohere first), and stop the stack with `./stop-asr.sh` before switching. The gateway uses the same token file. MLX inference runs on macOS. Docker hosts the HTTP and WebSocket gateway.

## Model credits

| Model | Speech recognition | Weights |
| --- | --- | --- |
| Parakeet Ultra FP16 | Automatic multilingual recognition, including Greek and English | [MLX conversion](https://huggingface.co/beshkenadze/parakeet-ultra-mlx-fp16) of [Moondream Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra), CC BY 4.0 |
| Sophea‑Canary BF16 | Greek or English, selected on the server | [KIEFERSA MLX checkpoint](https://huggingface.co/KIEFERSA/Sophea-Canary-ASR-mlx), based on [NVIDIA Canary‑1B‑v2](https://huggingface.co/nvidia/canary-1b-v2), CC BY 4.0 |
| Cohere Greek Enhanced MLX 6-bit | Automatic, Greek or English | [Petrouil Greek fine-tune of Cohere Transcribe 2.0 Nano](https://huggingface.co/Petrouil/cohere-transcribe-2.0-nano-greek), converted locally using the nativ-community layout below |
| Cohere Original MLX 6-bit | Automatic, Greek or English | [nativ-community MLX checkpoint and license](https://huggingface.co/nativ-community/cohere-transcribe-2.0-nano-6bit) |
| NVIDIA Nemotron Labs Unified ASR 0.6B BF16 | Incremental decoding with automatic, Greek or English prompts | [mlx-community checkpoint and license](https://huggingface.co/mlx-community/nemotron-labs-unified-asr-0.6b-bf16) |

Review the model cards linked above for the applicable weight licenses and any usage restrictions. The repository does not include model weights, a personal token, or recordings.

## Checks

Run `uv run --locked pytest -q` for protocol, authentication, and model-selection tests with simulated inference. Run `node tests/check-worklet.cjs custom_asr/static/pcm-worklet.js` to check browser audio framing.
