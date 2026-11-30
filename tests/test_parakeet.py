import numpy as np
from fastapi.testclient import TestClient

from custom_asr.app import create_app
from custom_asr.engine import ParakeetUltraEngine, configured_engine


def test_ultra_selection_and_existing_homebuddy_stream(monkeypatch):
    monkeypatch.setenv("ASR_MODEL", "parakeet-ultra")
    assert isinstance(configured_engine(), ParakeetUltraEngine)

    class FakeUltra(ParakeetUltraEngine):
        def load(self):
            pass

        def transcribe(self, pcm):
            assert len(pcm) == 640
            return "Καλημέρα, good morning."

    with TestClient(create_app(FakeUltra())) as client:
        assert client.get("/health").json()["available_models"] == ["parakeet-ultra"]
        model = client.get("/v1/models").json()["models"][0]
        assert model["model"] == FakeUltra.model_id
        assert model["languages"] == ["auto"]
        for requested in ["nemotron-unified", "parakeet-ultra"]:
            with client.websocket_connect("/v1/asr/stream") as socket:
                socket.send_json(dict(type="start", model=requested, mode="manual", language="el"))
                assert socket.receive_json()["model"] == FakeUltra.model_id
                socket.send_bytes(np.full(320, 2000, dtype="<i2").tobytes())
                socket.send_json(dict(type="finish"))
                assert socket.receive_json()["text"] == "Καλημέρα, good morning."
                assert socket.receive_json()["type"] == "done"
