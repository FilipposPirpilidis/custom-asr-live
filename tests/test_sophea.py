from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from custom_asr.app import create_app
from custom_asr.engine import ParakeetUltraEngine, SopheaCanaryEngine, configured_engine


def test_pinned_download_repairs_partial_cache_and_reuses_complete_cache(monkeypatch, tmp_path):
    for engine in (ParakeetUltraEngine, SopheaCanaryEngine):
        cache = tmp_path / engine.key
        cache.mkdir()
        calls = []

        def snapshot(model, *, local_files_only=False, **options):
            assert model == engine.model_id
            assert options["revision"] == engine.revision
            assert options["allow_patterns"] == engine.model_files
            calls.append(local_files_only)
            if not local_files_only:
                for name in engine.model_files:
                    (cache / name).touch()
            return cache

        monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
        assert engine.download() == cache
        assert engine.download() == cache
        assert calls == [True, False, True]


def test_sophea_transcription_uses_server_language(monkeypatch):
    monkeypatch.setenv("ASR_MODEL", "sophea-canary")
    frame = np.full(320, 8192, dtype="<i2").tobytes()

    for language, raw, expected in [("el", "κόσμοσ!", "κόσμος!"), ("en", "Hello!", "Hello!")]:
        monkeypatch.setenv("ASR_SOPHEA_LANGUAGE", language)
        engine = configured_engine()
        assert isinstance(engine, SopheaCanaryEngine)

        def generate(samples, *, source_lang, target_lang):
            assert source_lang == target_lang == language
            assert len(samples) == 16000
            assert samples[0] == 0.25 and samples[-1] == 0
            return SimpleNamespace(text=raw)

        engine.array = np.asarray
        engine.model = SimpleNamespace(generate=generate)
        engine.configure_language("en" if language == "el" else "el")
        assert engine.transcribe(frame) == expected


def test_homebuddy_live_session_uses_loaded_model(monkeypatch):
    monkeypatch.setenv("ASR_SOPHEA_LANGUAGE", "el")
    monkeypatch.setenv("ASR_TOKEN", "test-custom-asr-token")
    headers = {"Authorization": "Bearer test-custom-asr-token"}

    class FakeSophea(SopheaCanaryEngine):
        def load(self):
            pass

        def transcribe(self, pcm):
            return "Καλημέρα" if len(pcm) == 32000 else "Καλημέρα σε όλους."

    with TestClient(create_app(FakeSophea())) as client:
        assert client.get("/v1/models").status_code == 401
        models = client.get("/v1/models", headers=headers).json()["models"]
        assert [model["id"] for model in models] == ["sophea-canary", "nemotron-unified"]
        assert client.get("/health").json()["available_models"] == ["sophea-canary"]
        frame = np.full(320, 8192, dtype="<i2").tobytes()

        for config in ({}, {"model": "nemotron-unified", "language": "en"}):
            with client.websocket_connect("/v1/asr/stream", headers=headers) as socket:
                socket.send_json(dict(type="start", mode="manual", **config))
                assert socket.receive_json()["model"] == SopheaCanaryEngine.model_id
                for _ in range(50):
                    socket.send_bytes(frame)
                partial = socket.receive_json()
                assert (partial["type"], partial["text"]) == ("partial", "Καλημέρα")
                socket.send_bytes(frame)
                socket.send_json(dict(type="finish"))
                final = socket.receive_json()
                assert (final["type"], final["text"]) == ("final", "Καλημέρα σε όλους.")
                assert socket.receive_json()["type"] == "done"


def test_sophea_pause_commits_text_before_ending_the_turn():
    class FakeSophea(SopheaCanaryEngine):
        def load(self):
            pass

        def transcribe(self, pcm):
            return "Καλημέρα."

    voice = np.full(320, 8192, dtype="<i2").tobytes()
    silence = bytes(640)
    with TestClient(create_app(FakeSophea())) as client:
        with client.websocket_connect("/v1/asr/stream") as socket:
            socket.send_json({"type": "start", "mode": "auto"})
            assert socket.receive_json()["type"] == "ready"
            for _ in range(410):
                socket.send_bytes(voice)
            for _ in range(12):
                socket.send_bytes(silence)
            event = socket.receive_json()
            while event["type"] == "partial":
                event = socket.receive_json()
            assert (event["type"], event["reason"], event["text"]) == ("final", "segment_limit", "Καλημέρα.")
            assert event["audio_received_ms"] == 8440

            for _ in range(28):
                socket.send_bytes(silence)
            assert socket.receive_json() == {"type": "endpoint"}
            socket.send_json({"type": "finish"})
            final = socket.receive_json()
            assert (final["type"], final["text"]) == ("final", "")
            assert socket.receive_json()["type"] == "done"
