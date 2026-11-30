import numpy as np
import pytest
from custom_asr.engine import UnifiedEngine

class Stream:
    def __init__(self):
        self._queued=0; self._encoded=[]; self.done=False; self.closed=False
        self.audio=[]; self.cancelled=False
    def feed(self, audio):
        self.audio.extend(audio); self._queued+=len(audio)
    def close(self): self.closed=True
    def cancel(self): self.cancelled=True
    def step(self, **kwargs):
        self._queued=0
        if self.closed: self.done=True; return [' English']
        return ['Ελληνικά']
class Model:
    def __init__(self): self.streams=[]
    def create_streaming_session(self, **kwargs):
        assert kwargs==dict(language='auto', transcription_delay_ms=1120, temperature=0.0)
        s=Stream(); self.streams.append(s); return s

@pytest.mark.parametrize("engine_type", [UnifiedEngine])
def test_incremental_audio_flush_and_reset(engine_type):
    engine=engine_type(); engine.model=Model(); engine.reset()
    pcm=np.ones(640,dtype='<i2').tobytes()
    assert engine.transcribe_live(pcm[:640],False)=='Ελληνικά'
    assert engine.transcribe_live(pcm,True)=='Ελληνικά English'
    old=engine.model.streams[0]
    assert len(old.audio)==640 # cumulative snapshots must not duplicate audio
    assert old.closed and old.cancelled
    assert engine.stream is None and engine.offset==0
    assert engine.transcribe_live(pcm[:640],False)=='Ελληνικά'
    engine.reset()
    assert engine.model.streams[1].cancelled

@pytest.mark.parametrize("engine_type", [UnifiedEngine])
def test_native_websocket_finish_and_cancel(engine_type):
    from fastapi.testclient import TestClient
    from custom_asr.app import create_app
    class Fake(engine_type):
        def load(self): self.model=Model(); self.reset()
    engine=Fake()
    with TestClient(create_app(engine)) as client:
        assert client.get('/health').json()['decoding']==engine.decoding
        with client.websocket_connect('/v1/asr/stream') as ws:
            ws.send_json({'type':'start','mode':'manual'})
            assert ws.receive_json()['model']==engine.model_id
            ws.send_bytes(np.full(320, 2000, dtype='<i2').tobytes())
            ws.send_json({'type':'finish'})
            assert ws.receive_json()['text']=='English'
            assert ws.receive_json()['type']=='done'
        with client.websocket_connect('/v1/asr/stream') as ws:
            ws.send_json({'type':'start','mode':'manual'}); ws.receive_json()
            ws.send_json({'type':'cancel'})
            assert ws.receive_json()['type']=='cancelled'
    assert engine.stream is None


def test_unified_language_prompt_validation():
    engine=UnifiedEngine()
    assert engine.language=='auto'
    engine.configure_language('el')
    assert engine.language=='el'
    with pytest.raises(ValueError): engine.configure_language('unsupported')
    assert engine.language=='el'
    engine.configure_language('auto')
    assert engine.language=='auto'
