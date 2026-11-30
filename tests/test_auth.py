import base64
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from custom_asr.app import create_app
from custom_asr.gateway import create_gateway
from custom_asr.auth import validate_configuration

TOKEN='test-only-token-12345678901234567890'
class Engine:
    def load(self): pass
    def transcribe(self, pcm): return 'Hello κόσμε'


def test_no_token_fails_closed(monkeypatch):
    monkeypatch.delenv('ASR_ALLOW_INSECURE_LOCAL')
    with pytest.raises(RuntimeError, match='Set ASR_TOKEN'):
        validate_configuration()


def test_http_auth_and_discovery(monkeypatch):
    monkeypatch.setenv('ASR_TOKEN',TOKEN)
    with TestClient(create_app(Engine())) as client:
        assert client.get('/v1/models').status_code==401
        assert client.get('/v1/models',headers={'Authorization':'Bearer wrong'}).status_code==401
        result=client.get('/v1/models',headers={'Authorization':'Bearer '+TOKEN})
        assert result.status_code==200
        assert result.json()['models'][0]['id']=='parakeet-ultra'
        assert TOKEN not in client.get('/health').text


def test_browser_auth_and_rejection(monkeypatch):
    monkeypatch.setenv('ASR_TOKEN',TOKEN)
    with TestClient(create_app(Engine())) as client:
        for protocols in ([],['homebuddy-asr','hb-token.bad'],['homebuddy-asr','hb-token.%%%']):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect('/v1/asr/stream',subprotocols=protocols): pass
        encoded=base64.urlsafe_b64encode(TOKEN.encode()).decode().rstrip('=')
        with client.websocket_connect('/v1/asr/stream',subprotocols=['homebuddy-asr','hb-token.'+encoded]) as ws:
            assert ws.accepted_subprotocol=='homebuddy-asr'
            ws.send_json({'type':'start','mode':'manual'})
            assert ws.receive_json()['type']=='ready'
            ws.send_json({'type':'finish'})
            assert ws.receive_json()['type']=='final'
            assert ws.receive_json()['type']=='done'


def test_token_file(monkeypatch,tmp_path):
    p=tmp_path/'token';p.write_text(TOKEN+'\n')
    monkeypatch.setenv('ASR_TOKEN_FILE',str(p))
    with TestClient(create_app(Engine())) as client:
        assert client.get('/v1/models').status_code==401
        assert client.get('/v1/models',headers={'Authorization':'Bearer '+TOKEN}).status_code==200


def test_gateway_auth_rejects_before_worker(monkeypatch):
    monkeypatch.setenv('ASR_TOKEN',TOKEN)
    monkeypatch.setenv('ASR_WORKER_URL','http://127.0.0.1:1')
    with TestClient(create_gateway()) as client:
        assert client.get('/v1/models').status_code==401
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect('/v1/asr/stream'): pass
        with client.websocket_connect('/v1/asr/stream',headers={'Authorization':'Bearer '+TOKEN}) as ws:
            assert ws.receive_json()['code']=='worker_unavailable'


def test_only_unified(monkeypatch):
    with TestClient(create_app(Engine())) as client:
        for model in ('parakeet','qwen','whisper-large-v3','nemotron-3.5'):
            with client.websocket_connect('/v1/asr/stream') as ws:
                ws.send_json({'type':'start','model':model})
                assert ws.receive_json()['type']=='error'

def test_unsupported_audio_format():
    with TestClient(create_app(Engine())) as client:
        with client.websocket_connect('/v1/asr/stream') as ws:
            ws.send_json({'type':'start','audio_format':'opus'})
            assert ws.receive_json()['type']=='error'
