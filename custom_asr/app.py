import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .engine import ParakeetUltraEngine, MODEL, SUPPORTED_LANGUAGE_PROMPTS, configured_engine
from .session import Session
from .auth import configured_token, validate_configuration, websocket_authorized, http_authorized

log = logging.getLogger("uvicorn.error")

def adaptive_samples(seconds, queued_frames):
    """Allow twice the decode time or pending audio, clamped to 0.5–1.5 s."""
    return min(24000, max(8000, round(seconds * 32000), queued_frames * 640))


def create_app(engine=None):
    if engine is None:
        engine = configured_engine()
    model_id = getattr(engine, "model_id", MODEL)
    model_key = getattr(engine, "key", ParakeetUltraEngine.key)
    is_sophea = model_key == "sophea-canary"
    fast_manual = model_key in ("cohere", "cohere-greek") and os.getenv("ASR_COHERE_FAST", "1") == "1"
    accepted_model_keys = (model_key, *getattr(engine, "legacy_model_keys", ()))
    language_prompts = getattr(engine, "language_prompts", SUPPORTED_LANGUAGE_PROMPTS)
    decoder = getattr(engine, "decoding", "buffered-streaming")
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
    busy = False
    ready = False

    async def run(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(executor, fn, *args)

    @asynccontextmanager
    async def lifespan(app):
        nonlocal ready
        validate_configuration()
        await run(engine.load)
        ready = True
        try:
            yield
        finally:
            ready = False
            executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)
    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/", include_in_schema=False)
    async def microphone_page():
        return FileResponse(static / "index.html")

    @app.get("/health")
    async def health():
        return dict(browser_auth_required=bool(configured_token()), ready=ready, busy=busy,
                    cohere_fast_manual=ready and fast_manual,
                    model=model_id, available_models=[model_key], decoding=decoder,
                    available_decoders=[decoder], target_languages=["el", "en"], language_prompts=language_prompts)

    @app.get("/v1/models")
    async def models(request: Request):
        http_authorized(request)
        return {"models": [{"id": key, "model": model_id, "languages": language_prompts,
            "audio_format": "pcm_s16le", "sample_rate": 16000, "channels": 1, "frame_bytes": 640,
            "decoding": decoder} for key in accepted_model_keys], "max_concurrent_sessions": 1, "api_version": "1"}

    @app.websocket("/v1/asr/stream")
    async def stream(ws: WebSocket):
        nonlocal busy
        authorized, protocol = websocket_authorized(ws)
        if not authorized:
            await ws.close(code=1008, reason="Bearer token required")
            return
        await ws.accept(subprotocol=protocol)
        if busy or not ready:
            await ws.send_json(dict(type="error", code="busy" if busy else "not_ready"))
            await ws.close(code=1013)
            return
        busy = True  # Single active stream prevents model contention on the Mac.
        reader = None
        queue = asyncio.Queue(maxsize=500)  # At most 10 seconds of pending audio.
        try:
            config = await asyncio.wait_for(ws.receive_json(), 10)
            if not isinstance(config, dict) or config.get("type") != "start":
                raise ValueError("first message must be start")
            if config.get("audio_format", "pcm_s16le") != "pcm_s16le":
                raise ValueError("only pcm_s16le audio is supported")
            if config.get("sample_rate", 16000) != 16000 or config.get("channels", 1) != 1:
                raise ValueError("only 16kHz mono PCM16 is supported")
            if config.get("model", model_key) not in accepted_model_keys:
                raise ValueError("Selected model is not loaded; refresh the test page")
            if config.get("decoding", decoder) != decoder:
                raise ValueError("Unsupported decoder for loaded model")
            if hasattr(engine, "configure_language"):
                await run(engine.configure_language, config.get("language", "auto"))
            session = Session(config.get("mode", "auto"), config.get("silence_ms", 800),
                              short_segments=is_sophea, finalize_on_pause=fast_manual)
            fast = session.finalize_on_pause
            last_partial = None
            session.decode_interval_samples = 8000 if fast else getattr(engine, "interval_samples", 48000)
            if hasattr(engine, "reset"):
                await run(engine.reset)
            await ws.send_json(dict(type="ready", model=model_id, frame_bytes=640,
                                    mode=session.mode, decoding=decoder, cohere_fast=fast))

            aborted = False
            async def receive():
                nonlocal aborted
                try:
                    while True:
                        msg = await asyncio.wait_for(ws.receive(), 30)
                        if msg["type"] == "websocket.disconnect":
                            raise WebSocketDisconnect()
                        if msg.get("bytes") is not None:
                            if len(msg["bytes"]) != 640:
                                raise ValueError("send exactly 640 bytes per binary frame")
                            queue.put_nowait(msg["bytes"])
                        else:
                            command = json.loads(msg.get("text", ""))
                            if not isinstance(command, dict) or command.get("type") not in ("finish", "cancel"):
                                raise ValueError("expected finish or cancel")
                            if command["type"] == "cancel":
                                aborted = True
                                # Drop queued audio immediately; native inference cannot be interrupted.
                                while not queue.empty():
                                    queue.get_nowait()
                            queue.put_nowait(command)
                            return
                except Exception as error:
                    aborted = True
                    while not queue.empty():
                        queue.get_nowait()
                    queue.put_nowait(error)

            reader = asyncio.create_task(receive())
            async def decode(final, reason):
                nonlocal last_partial
                started = time.monotonic()
                pcm = session.snapshot()
                context = (session.segment_id, getattr(engine, "language", None), pcm)
                if final and reason == "finish" and last_partial and context == last_partial[0]:
                    text = last_partial[1]
                elif hasattr(engine, "transcribe_live"):
                    text = await run(engine.transcribe_live, pcm, final) if pcm else ""
                else:
                    text = await run(engine.transcribe, pcm) if pcm else ""
                # Suppress stale results after cancel/disconnect/backpressure errors.
                if aborted:
                    return
                if reason == "speech_pause" and not text.strip():
                    return
                if fast:
                    # Even unchanged text may represent a newer PCM snapshot.
                    last_partial = (context, text) if not final and text.strip() else None
                    session.decode_interval_samples = 8000 if final else adaptive_samples(
                        time.monotonic() - started, queue.qsize())
                sent = final or text != session.previous
                inference_ms = round((time.monotonic() - started) * 1000)
                backlog_ms = queue.qsize() * 20
                if sent:
                    event = session.event(text, final, reason)
                    event["inference_ms"] = inference_ms
                    event["backlog_ms"] = backlog_ms
                    await ws.send_json(event)
                if is_sophea:
                    log.info("decode final=%s inference_ms=%s backlog_ms=%s reason=%s segment_audio_ms=%s sent=%s",
                             final, inference_ms, backlog_ms, reason, len(pcm) // 32, sent)
                elif sent:
                    log.info("decode final=%s inference_ms=%s backlog_ms=%s", final, inference_ms, backlog_ms)

            while True:
                item = await queue.get()
                if isinstance(item, Exception):
                    raise item
                if isinstance(item, dict):
                    if item["type"] == "finish":
                        await decode(True, "finish")
                        await ws.send_json(dict(type="done"))
                    else:
                        await ws.send_json(dict(type="cancelled"))
                    break
                reason = session.feed(item)
                if reason == "endpoint":
                    await ws.send_json(dict(type="endpoint"))
                    continue
                if reason:
                    if reason == "partial" and not queue.empty():
                        # Catch up on already received audio rather than decode stale intermediate snapshots.
                        continue
                    await decode(reason != "partial", reason)
                    if reason == "silence":
                        await ws.send_json(dict(type="endpoint"))
        except WebSocketDisconnect:
            pass
        except (ValueError, asyncio.TimeoutError, asyncio.QueueFull) as error:
            with contextlib.suppress(Exception):
                await ws.send_json(dict(type="error", code=type(error).__name__, message=str(error) or "Audio backlog or timeout exceeded"))
        except Exception:
            log.exception("ASR session failed")
            with contextlib.suppress(Exception):
                await ws.send_json(dict(type="error", code="inference_failed"))
        finally:
            if reader:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader
            # Barrier: do not permit a new session while native inference still runs.
            await run(engine.reset if hasattr(engine, "reset") else lambda: None)
            busy = False
            with contextlib.suppress(Exception):
                await ws.close()

    return app

app = create_app()
