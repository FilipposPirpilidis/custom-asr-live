from collections.abc import Callable
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from custom_asr.app import create_app
from custom_asr.engine import ENGINES
from custom_asr.session import Session


VOICE = b"\x00\x10" * 320
QUIET = bytes(640)


@pytest.fixture(autouse=True)
def reset_cohere_fast(monkeypatch):
    monkeypatch.delenv("ASR_COHERE_FAST", raising=False)


@contextmanager
def stream(key="cohere-greek", mode="manual", enabled=True, result: Callable[[int], str] = str):
    engine = ENGINES[key]()
    engine.load = lambda: None
    calls = []

    def decode(pcm):
        calls.append(pcm)
        return result(len(pcm))

    engine.transcribe = decode
    with TestClient(create_app(engine)) as client:
        assert client.get("/health").json()["cohere_fast_manual"] is enabled
        with client.websocket_connect("/v1/asr/stream") as ws:
            ws.send_json(dict(type="start", mode=mode, model="nemotron-unified"))
            ready = ws.receive_json()
            assert ready["model"] == engine.model_id
            assert ready["cohere_fast"] is (enabled and mode == "manual")
            yield ws, calls


@pytest.mark.parametrize("key", ["cohere", "cohere-greek"])
@pytest.mark.parametrize("extra", [0, 1])
def test_exact_finish(key, extra):
    with stream(key) as (ws, calls):
        for _ in range(25):
            ws.send_bytes(VOICE)
        first = ws.receive_json()
        assert first["type"] == "partial" and first["audio_received_ms"] == 500
        if extra:
            ws.send_bytes(VOICE)
        ws.send_json({"type": "finish"})
        assert ws.receive_json()["text"] == str((25 + extra) * 640)
        assert ws.receive_json()["type"] == "done"
        assert len(calls) == 1 + extra


def test_multiple_finals():
    with stream() as (ws, calls):
        for frame in [VOICE] * 182 + [QUIET] * 18 + [VOICE]:
            ws.send_bytes(frame)
        ws.send_json({"type": "finish"})
        finals = []
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
            if msg["type"] == "final":
                finals.append((msg["segment_id"], msg["reason"], msg["text"]))
        assert finals == [(0, "speech_pause", "128000"), (1, "finish", "640")]
        assert calls[-1] == VOICE


def test_empty_pause_keeps_pcm():
    with stream(result=lambda n: "") as (ws, calls):
        frames = [VOICE] * 182 + [QUIET] * 20
        for frame in frames:
            ws.send_bytes(frame)
        ws.send_json({"type": "finish"})
        assert ws.receive_json()["reason"] == "finish"
        assert ws.receive_json()["type"] == "done"
        assert calls[-1] == b"".join(frames)


@pytest.mark.parametrize("key,mode,enabled", [("cohere", "auto", True),
    ("cohere-greek", "manual", False), ("parakeet-ultra", "manual", False)])
def test_unchanged_modes(key, mode, enabled, monkeypatch):
    if key == "cohere-greek":
        monkeypatch.setenv("ASR_COHERE_FAST", "0")
    with stream(key, mode, enabled) as (ws, calls):
        for _ in range(25):
            ws.send_bytes(VOICE)
        ws.send_json({"type": "finish"})
        assert ws.receive_json()["reason"] == "finish"
        assert len(calls) == 1


def test_adaptive_bounds():
    from custom_asr.app import adaptive_samples
    assert adaptive_samples(0.01, 0) == 8000
    assert adaptive_samples(0.4, 1) == 12800
    assert adaptive_samples(0.1, 25) == 16000
    assert adaptive_samples(1, 50) == 24000


def test_pause_only_once_after_four_seconds():
    session = Session("manual", finalize_on_pause=True)
    events = [session.feed(f) for f in [VOICE] * 181 + [QUIET] * 20]
    assert "speech_pause" not in events
    events = [session.feed(f) for f in [VOICE] + [QUIET] * 20]
    assert events[18] == "speech_pause" and events.count("speech_pause") == 1
