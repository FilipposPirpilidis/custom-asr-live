import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from custom_asr.app import create_app
from custom_asr.engine import ENGINES, configured_engine


def test_cohere(monkeypatch):
    monkeypatch.setenv("ASR_MODEL", "cohere")
    engine = configured_engine()
    assert engine.key == "cohere" and "nemotron-unified" in engine.legacy_model_keys
    assert engine.language_prompts == ("auto", "el", "en")
    assert len(engine.revision) == 40
    with pytest.raises(ValueError):
        engine.configure_language("unknown")
    calls = []
    def generate(samples, language):
        calls.append((len(samples), language))
        return SimpleNamespace(text=" Hello ")
    engine.model = SimpleNamespace(generate=generate)
    engine.array = lambda samples: samples
    for lang in engine.language_prompts:
        engine.configure_language(lang)
        assert engine.transcribe(bytes(640)) == "Hello"
        assert calls[-1] == (16000, lang)
    assert engine.transcribe(b"") == ""


def test_default_greek(monkeypatch):
    monkeypatch.delenv("ASR_MODEL", raising=False)
    engine = configured_engine()
    assert engine.key == "cohere-greek"
    assert engine.model_id == "Petrouil/cohere-transcribe-2.0-nano-greek"
    assert engine.revision == "f3802b55803913a14cb51a17a35ace18e2ae2881"
    assert "nemotron-unified" in engine.legacy_model_keys
    assert ENGINES["parakeet-ultra"].key == "parakeet-ultra"


def test_greek_setup_rejects_bad_source(tmp_path, monkeypatch):
    monkeypatch.setenv("ASR_MODEL_CACHE", str(tmp_path))
    source = tmp_path / "source"
    source.mkdir()
    greek = ENGINES["cohere-greek"]
    for name in greek.model_files:
        (source / name).write_bytes(b"corrupt")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **kw: source)
    with pytest.raises(ValueError, match="SHA-256"):
        greek.download()
    assert list(tmp_path.iterdir()) == [source]
    with pytest.raises(RuntimeError, match="setup-cohere.sh"):
        greek().checkpoint()


def test_pinned_models():
    assert set(ENGINES) == {"cohere-greek", "cohere", "nemotron-unified", "sophea-canary", "parakeet-ultra"}
    for key, engine in ENGINES.items():
        assert key == engine.key and len(engine.revision) == 40


def test_public_model_tables():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    choices = readme.split("## Choose a model")[1].split("\n## ")[0]
    credits = readme.split("## Model credits")[1].split("\n## ")[0]
    for key, engine in ENGINES.items():
        link = f"https://huggingface.co/{engine.model_id})"
        assert any(row.startswith(f"| `{key}` |") and link in row for row in choices.splitlines())
        assert link in credits


def test_cohere_launchers():
    root = Path(__file__).resolve().parents[1]
    for name in ("start-worker.sh", "switch-model.sh", "install-asr-boot.sh", "service.py"):
        text = (root / "scripts" / name).read_text()
        assert "cohere-greek" in text and "cohere" in text and "nemotron-unified" in text
    assert "cohere_asr_v2" in (root / "scripts/setup-cohere.sh").read_text()
    assert "cohere-greek" in (root / "custom_asr/static/app.js").read_text()


def test_personal_token(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "create-token.py"
    script.write_bytes((Path(__file__).resolve().parents[1] / "scripts" / script.name).read_bytes())
    path = tmp_path / ".secrets/asr-token"
    def run():
        return subprocess.run([sys.executable, str(script)], capture_output=True, check=True)
    first = run()
    secret = path.read_bytes().strip()
    assert len(secret) >= 32 and path.stat().st_mode & 0o777 == 0o600
    second = run()
    assert path.read_bytes().strip() == secret
    for result in (first, second):
        assert secret not in result.stdout + result.stderr
    monkeypatch.delenv("ASR_ALLOW_INSECURE_LOCAL")
    monkeypatch.setenv("ASR_TOKEN_FILE", str(path))
    engine = ENGINES["cohere"]()
    monkeypatch.setattr(engine, "load", lambda: None)
    with TestClient(create_app(engine)) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers={"Authorization": "Bearer " + secret.decode()}).status_code == 200
        assert secret not in c.get("/health").content
