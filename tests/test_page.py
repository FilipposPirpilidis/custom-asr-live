from fastapi.testclient import TestClient
from custom_asr.app import create_app

class Engine:
    def load(self): pass

def test_page_and_audio_worklet_assets(monkeypatch):
    monkeypatch.delenv('ASR_TOKEN', raising=False)
    with TestClient(create_app(Engine())) as client:
        page = client.get('/')
        assert page.status_code == 200
        assert 'Start microphone' in page.text
        assert 'Custom ASR Live' in page.text
        script = client.get('/static/app.js')
        assert 'Parakeet Ultra FP16' in script.text
        assert 'Sophea-Canary BF16' in script.text
        for path in ['app.js','style.css','pcm-worklet.js']:
            assert client.get('/static/'+path).status_code == 200
        assert not client.get('/health').json()['browser_auth_required']

def test_token_configuration_is_reported_without_secret(monkeypatch):
    monkeypatch.setenv('ASR_TOKEN','private-test-value')
    with TestClient(create_app(Engine())) as client:
        response = client.get('/health')
        assert response.json()['browser_auth_required']
        assert 'private-test-value' not in response.text
