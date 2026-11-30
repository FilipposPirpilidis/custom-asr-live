# Custom ASR Live

An authenticated speech-to-text server for Apple Silicon Macs. Run Parakeet Ultra or Sophea-Canary with a browser microphone or a HomeBuddy Custom ASR client. Each worker loads one model and accepts one active WebSocket session at a time.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) on an Apple Silicon Mac. From this repository's directory, run:

```sh
uv sync --locked --python 3.12
.venv/bin/python scripts/create-token.py
/bin/sh scripts/start-worker.sh parakeet-ultra
```

Or start Sophea for Greek:

```sh
ASR_SOPHEA_LANGUAGE=el /bin/sh scripts/start-worker.sh sophea-canary
```

Use `ASR_SOPHEA_LANGUAGE=en` for English. Parakeet detects the language automatically. Press **Ctrl+C** to stop the worker, then run the other model's command to switch. Omitting the model defaults to Parakeet Ultra.

The first start downloads the chosen checkpoint from Hugging Face, then loads and warms the model. Later launches reuse the cache in `.cache/models/`. Allow roughly 1.3 GB for Parakeet or 2 GB for Sophea. To pre-download either model without starting a worker:

```sh
.venv/bin/python -m custom_asr.download parakeet-ultra
.venv/bin/python -m custom_asr.download sophea-canary
```

After download, set `HF_HUB_OFFLINE=1` to use only the local cache. Set `ASR_MODEL_CACHE` to use a different cache directory.

## Test with your microphone

1. Open [the microphone page](http://127.0.0.1:8768/).
2. Copy your locally generated token with `pbcopy < .secrets/asr-token` and paste it into **API token**.
3. Select **Start microphone**, give the browser permission, speak, and select **Finish**.

The model name and decode timing appear on the page. The token file is private to your Mac user and token creation preserves an existing token. The browser keeps the token and test history in memory. The worker does not save audio or transcripts.

Keep the worker Terminal open while you test. When Uvicorn prints `Application startup complete` and announces its listening address, the model is ready. To verify from another Terminal, run `curl -fsS http://127.0.0.1:8768/health`.

**Shutdown traceback.** After you press **Ctrl+C**, Uvicorn may print `Shutting down` followed by `KeyboardInterrupt` or `asyncio.CancelledError`. That traceback can occur during an intentional shutdown. Run the same startup command again to reuse the cached model. If the worker stops on its own, check the log before `Shutting down` for clues.

## Connect HomeBuddy

Run on the Mac's LAN address with `ASR_HOST=0.0.0.0 /bin/sh scripts/start-worker.sh sophea-canary`. The default port is `8768`, configurable with `ASR_PORT`. Use your **Mac's LAN IP** as the server address from your iPhone, then paste your own generated token and select **Test connection**. Choose Custom ASR in the standalone HomeBuddy feature you want to use.

The default listener is loopback only. LAN HTTP carries audio and credentials in cleartext. For remote access use your own HTTPS reverse proxy or tunnel that supports WebSocket upgrades. The browser microphone requires localhost or HTTPS.

The worker accepts bearer-authenticated native clients at `/v1/asr/stream`. Read the [API reference](API.md) for the audio framing, partial/final events, and the client handshake.

## Optional deployment

### Start on macOS boot

From a local checkout, install a system LaunchDaemon that runs as your macOS user. The installer downloads the selected model before switching the job.

```sh
ASR_HOST=0.0.0.0 /bin/bash scripts/install-asr-boot.sh sophea-canary
/bin/bash scripts/switch-model.sh parakeet
/bin/bash scripts/switch-model.sh sophea
```

A successful switch becomes the model used at the next boot. The switch keeps the configured host, port, and Sophea language. Check status with `sudo launchctl print system/local.custom-asr-live` and read `.run/boot-worker.log` for worker output. Restart with `sudo launchctl kickstart -k system/local.custom-asr-live`.

### Docker API gateway

On an Apple Silicon Mac with Docker Desktop running, `ASR_MODEL=sophea-canary ./start-asr.sh` starts the native worker and the Docker gateway at [port 8769](http://127.0.0.1:8769/). Use `ASR_MODEL=parakeet-ultra` to select Parakeet, and stop the stack with `./stop-asr.sh` before switching. The gateway uses the same token file. MLX inference runs on macOS. Docker hosts the HTTP and WebSocket gateway.

## Model credits

| Model | Speech recognition | Weights |
| --- | --- | --- |
| Parakeet Ultra FP16 | Automatic multilingual recognition, including Greek and English | [MLX conversion](https://huggingface.co/beshkenadze/parakeet-ultra-mlx-fp16) of [Moondream Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra), CC BY 4.0 |
| Sophea‑Canary BF16 | Greek or English, selected on the server | [KIEFERSA MLX checkpoint](https://huggingface.co/KIEFERSA/Sophea-Canary-ASR-mlx), based on [NVIDIA Canary‑1B‑v2](https://huggingface.co/nvidia/canary-1b-v2), CC BY 4.0 |

The linked licenses apply to the model weights, which download from their respective repositories. The lockfile pins the runtime, and the engine pins the two checkpoint revisions above. Users of the existing `nemotron-unified` backend can still select it explicitly. Its [weight license](https://huggingface.co/mlx-community/nemotron-labs-unified-asr-0.6b-bf16) applies separately.

## Checks

Run `uv run --locked pytest -q` for protocol, authentication, and model-selection tests with simulated inference. Run `node tests/check-worklet.cjs custom_asr/static/pcm-worklet.js` to check browser audio framing.
