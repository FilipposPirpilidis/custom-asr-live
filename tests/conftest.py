import pytest

@pytest.fixture(autouse=True)
def isolated_auth(monkeypatch):
    monkeypatch.delenv('ASR_TOKEN_FILE', raising=False)
    monkeypatch.delenv('ASR_TOKEN', raising=False)
    monkeypatch.setenv('ASR_ALLOW_INSECURE_LOCAL','1')
