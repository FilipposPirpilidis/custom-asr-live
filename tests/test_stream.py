import numpy as np
from fastapi.testclient import TestClient
from custom_asr.app import create_app
from custom_asr.session import Session

VOICE = np.full(320, 1600, dtype='<i2').tobytes()
SILENCE = bytes(640)
class FakeEngine:
    def load(self): pass
    def transcribe(self, pcm): return 'Hello κόσμε'

def test_manual_does_not_endpoint_on_silence():
    session = Session('manual')
    session.feed(VOICE)
    for _ in range(60):
        assert session.feed(SILENCE) != 'silence'

def test_auto_endpoint_and_reset():
    session = Session()
    session.feed(VOICE)
    for _ in range(39): session.feed(SILENCE)
    assert session.feed(SILENCE) == 'silence'
    assert session.event('γειά', True, 'silence')['segment_id'] == 0
    assert not session.buffer
    assert session.segment_id == 1

def test_buffer_bound():
    session = Session('manual')
    reasons = [session.feed(VOICE) for _ in range(1000)]
    assert reasons[-1] == 'segment_limit'
    assert len(session.buffer) == 640000

def test_sophea_limits_continuous_audio_to_twelve_seconds():
    for mode in ("manual", "auto"):
        session = Session(mode, short_segments=True)
        for _ in range(599):
            assert session.feed(VOICE) != "segment_limit"
        assert session.feed(VOICE) == "segment_limit"
        assert len(session.snapshot()) == 12 * 32000

def test_sophea_pause_split_preserves_automatic_endpoint():
    session = Session(short_segments=True)
    for _ in range(410):
        session.feed(VOICE)
    for _ in range(11):
        assert session.feed(SILENCE) not in ("segment_limit", "silence", "endpoint")
    assert session.feed(SILENCE) == "segment_limit"
    assert session.event("Γεια", True, "segment_limit")["segment_id"] == 0
    for _ in range(27):
        assert session.feed(SILENCE) is None
    assert session.feed(SILENCE) == "endpoint"
    assert session.feed(SILENCE) is None

def test_sophea_can_continue_speaking_after_a_pause_split():
    for mode in ("manual", "auto"):
        session = Session(mode, short_segments=True)
        for _ in range(410):
            session.feed(VOICE)
        for _ in range(12):
            reason = session.feed(SILENCE)
        assert reason == "segment_limit"
        session.event("Αρχή", True, reason)
        for _ in range(5):
            assert session.feed(SILENCE) is None
        session.feed(VOICE)
        for _ in range(39):
            assert session.feed(SILENCE) not in ("silence", "endpoint")
        assert session.feed(SILENCE) == ("silence" if mode == "auto" else "partial")

def test_finish_and_reconnect(monkeypatch):
    monkeypatch.delenv('ASR_TOKEN', raising=False)
    with TestClient(create_app(FakeEngine())) as client:
        for _ in range(2):
            with client.websocket_connect('/v1/asr/stream') as ws:
                ws.send_json({'type':'start', 'mode':'manual'})
                assert ws.receive_json()['type'] == 'ready'
                ws.send_bytes(VOICE)
                ws.send_json({'type':'finish'})
                event = ws.receive_json()
                assert event['type'] == 'final' and event['text'] == 'Hello κόσμε'
                assert ws.receive_json()['type'] == 'done'

def test_silent_finish_and_cancel(monkeypatch):
    monkeypatch.delenv('ASR_TOKEN', raising=False)
    with TestClient(create_app(FakeEngine())) as client:
        with client.websocket_connect('/v1/asr/stream') as ws:
            ws.send_json({'type':'start'})
            ws.receive_json()
            ws.send_bytes(SILENCE)
            ws.send_json({'type':'finish'})
            assert ws.receive_json()['text'] == ''
            assert ws.receive_json()['type'] == 'done'
        with client.websocket_connect('/v1/asr/stream') as ws:
            ws.send_json({'type':'start'})
            ws.receive_json()
            ws.send_json({'type':'cancel'})
            assert ws.receive_json()['type'] == 'cancelled'

def test_invalid_audio(monkeypatch):
    monkeypatch.delenv('ASR_TOKEN', raising=False)
    with TestClient(create_app(FakeEngine())) as client:
        with client.websocket_connect('/v1/asr/stream') as ws:
            ws.send_json({'type':'start'})
            ws.receive_json()
            ws.send_bytes(b'bad')
            assert ws.receive_json()['type'] == 'error'

def test_auth_and_busy(monkeypatch):
    import pytest
    from starlette.websockets import WebSocketDisconnect
    monkeypatch.setenv('ASR_TOKEN', 'test-secret-123456789')
    with TestClient(create_app(FakeEngine())) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect('/v1/asr/stream'): pass
        headers = {'Authorization':'Bearer test-secret-123456789'}
        with client.websocket_connect('/v1/asr/stream', headers=headers) as first:
            first.send_json({'type':'start'})
            first.receive_json()
            with client.websocket_connect('/v1/asr/stream', headers=headers) as second:
                assert second.receive_json() == {'type':'error', 'code':'busy'}
            first.send_json({'type':'cancel'})
            assert first.receive_json()['type'] == 'cancelled'

def test_cancel_during_inference_suppresses_result(monkeypatch):
    import threading
    import time
    started, release = threading.Event(), threading.Event()
    class SlowEngine(FakeEngine):
        def transcribe(self, pcm):
            started.set()
            assert release.wait(5)
            return 'must not be delivered'
    monkeypatch.delenv('ASR_TOKEN', raising=False)
    with TestClient(create_app(SlowEngine())) as client:
        with client.websocket_connect('/v1/asr/stream') as ws:
            ws.send_json({'type':'start', 'mode':'manual'})
            ws.receive_json()
            for _ in range(150): ws.send_bytes(VOICE)
            assert started.wait(3)
            ws.send_json({'type':'cancel'})
            time.sleep(0.05)
            release.set()
            assert ws.receive_json()['type'] == 'cancelled'
