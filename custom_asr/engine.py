"""MLX transcription backends for the native Mac worker."""
import os
from pathlib import Path
import re
import numpy as np

MODEL = "beshkenadze/parakeet-ultra-mlx-fp16"
DEFAULT_ENGINE = "cohere-greek"
LEGACY_ENGINE = "nemotron-unified"
SUPPORTED_LANGUAGE_PROMPTS = ("auto", "el", "en")

class UnifiedEngine:
    model_id = "mlx-community/nemotron-labs-unified-asr-0.6b-bf16"
    key = LEGACY_ENGINE
    revision = "bd8075b880acf9884ea05570be5152dc81fd6833"
    language_prompts = SUPPORTED_LANGUAGE_PROMPTS
    decoding = "buffered-streaming"
    interval_samples = 8000

    @classmethod
    def download(cls):
        from huggingface_hub import snapshot_download
        return snapshot_download(cls.model_id, revision=cls.revision, cache_dir=os.getenv("ASR_MODEL_CACHE", ".cache/models"))

    def load(self):
        from mlx_audio.stt import load
        self.model = load(self.download())
        self.stream = None
        self.reset()
        self.transcribe_live(bytes(64000), True)

    def reset(self):
        if getattr(self, "stream", None) is not None:
            self.stream.cancel()
        self.stream = None
        self.offset = 0
        self.text = ""

    def transcribe_live(self, pcm, final):
        if self.stream is None:
            self.stream = self.model.create_streaming_session(
                language=getattr(self, "language", "auto"), transcription_delay_ms=1120, temperature=0.0)
        self.stream.feed(np.frombuffer(pcm[self.offset:], dtype="<i2").astype(np.float32) / 32768.0)
        self.offset = len(pcm)
        if final:
            self.stream.close()
        # mlx-audio 0.6.7 exposes no public idle indicator. Drain its queued audio
        # and encoded frames; empty text deltas alone do not mean idle.
        for _ in range(10000):
            self.text += "".join(self.stream.step(max_decode_tokens=256))
            if self.stream.done or (not final and not self.stream._queued and not self.stream._encoded):
                break
        else:
            raise RuntimeError("Nemotron decode drain exceeded safety bound")
        text = self.text.strip()
        if final:
            self.reset()
        return text

    language = "auto"

    def configure_language(self, language):
        if language not in SUPPORTED_LANGUAGE_PROMPTS:
            raise ValueError("Unified language must be auto, el or en")
        self.language = language


class ParakeetUltraEngine:
    model_id = MODEL
    revision = "5acd3970b21853434afd56ed0c8f84a08a52cae8"
    key = "parakeet-ultra"
    # Existing HomeBuddy releases send this identifier on every session.
    legacy_model_keys = (LEGACY_ENGINE,)
    language_prompts = ("auto",)
    decoding = "buffered-streaming"
    interval_samples = 16000
    model_files = ("config.json", "model.safetensors", "vocab.txt")

    @classmethod
    def download(cls):
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        options = dict(
            revision=cls.revision,
            cache_dir=os.getenv("ASR_MODEL_CACHE", ".cache/models"),
            allow_patterns=cls.model_files,
        )
        try:
            cached = Path(snapshot_download(cls.model_id, local_files_only=True, **options))
        except LocalEntryNotFoundError:
            pass
        else:
            if all((cached / name).is_file() for name in cls.model_files):
                return cached
        return Path(snapshot_download(cls.model_id, **options))

    def load(self):
        import mlx.core as mx
        from mlx_audio.stt import load

        self.model = load(self.download(), model_type="parakeet", strict=True)
        self.array = mx.array
        self.dtype = mx.float16
        self.transcribe(bytes(self.interval_samples * 2))

    def configure_language(self, language):
        # The server chooses the language policy. Continue accepting older client hints.
        if language not in SUPPORTED_LANGUAGE_PROMPTS:
            raise ValueError("Language hint must be auto, el or en")

    def transcribe(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) < 4800:
            samples = np.pad(samples, (0, 4800 - len(samples)))
        return self.model.generate(self.array(samples), dtype=self.dtype).text.strip()


class SopheaCanaryEngine(ParakeetUltraEngine):
    model_id = "KIEFERSA/Sophea-Canary-ASR-mlx"
    revision = "1d0827f8f869dfad40f6b6980434cf34b1987963"
    key = "sophea-canary"
    model_files = ("config.json", "model.safetensors", "tokenizer.model")

    def __init__(self):
        self.language = os.getenv("ASR_SOPHEA_LANGUAGE", "el")
        if self.language not in ("el", "en"):
            raise ValueError("ASR_SOPHEA_LANGUAGE must be el or en")

    def load(self):
        import mlx.core as mx
        from mlx_audio.stt.models.canary.canary import Model
        from mlx_audio.stt.models.canary.config import ModelConfig
        from mlx_audio.utils import load_config, load_weights

        path = Path(self.download())
        model = Model(ModelConfig.from_dict(load_config(path)))
        weights = model.sanitize(load_weights(path))
        # Canary recreates these buffers from its configuration.
        for name in (
            "decoder.position_embedding.pos_enc",
            "preprocessor.featurizer.fb",
            "preprocessor.featurizer.window",
        ):
            weights.pop(name, None)
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        model.eval()
        self.model = Model.post_load_hook(model, path)
        self.array = mx.array
        self.transcribe(bytes(32000))

    def transcribe(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) < 16000:
            samples = np.pad(samples, (0, 16000 - len(samples)))
        text = self.model.generate(
            self.array(samples), source_lang=self.language, target_lang=self.language,
        ).text.strip()
        return re.sub(r"σ\b", "ς", text) if self.language == "el" else text


class CohereEngine(ParakeetUltraEngine):
    key = "cohere"
    model_id = "nativ-community/cohere-transcribe-2.0-nano-6bit"
    revision = "b4962a7abc437c0664c56d85ea91719d0ca160e7"
    model_files = ("config.json", "generation_config.json", "model.safetensors",
                   "model.safetensors.index.json", "processor_config.json", "special_tokens_map.json",
                   "tokenizer.json", "tokenizer_config.json", "alignment_tokenizer/tokenizer.json",
                   "alignment_tokenizer/tokenizer_config.json")
    language_prompts = SUPPORTED_LANGUAGE_PROMPTS
    language = "auto"

    def configure_language(self, language):
        if language not in self.language_prompts:
            raise ValueError("Cohere language must be auto, el or en")
        self.language = language

    @staticmethod
    def activate_runtime():
        import sys
        runtime = Path(__file__).resolve().parents[1] / ".cache" / "cohere-runtime"
        if not (runtime / "mlx_audio/stt/models/cohere_asr_v2").is_dir():
            raise RuntimeError("Run /bin/sh scripts/setup-cohere.sh before starting Cohere")
        if "mlx_audio" in sys.modules:
            raise RuntimeError("Start Cohere in a fresh worker process")
        sys.path.insert(0, str(runtime))

    @classmethod
    def checkpoint(cls):
        return cls.download()

    def load(self):
        self.activate_runtime()
        import mlx.core as mx
        from mlx_audio.stt import load
        self.model = load(str(self.checkpoint()))
        self.array = mx.array
        self.transcribe(bytes(32000))

    def transcribe(self, pcm):
        if not pcm:
            return ""
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) < 16000:
            samples = np.pad(samples, (0, 16000 - len(samples)))
        return self.model.generate(self.array(samples), language=self.language).text.strip()


class GreekCohereEngine(CohereEngine):
    key = DEFAULT_ENGINE
    model_id = "Petrouil/cohere-transcribe-2.0-nano-greek"
    revision = "f3802b55803913a14cb51a17a35ace18e2ae2881"
    model_files = ("config.json", "model.safetensors", "processor_config.json", "tokenizer.json")

    @classmethod
    def checkpoint(cls):
        from .greek import checkpoint
        return checkpoint(cls)

    @classmethod
    def download(cls):
        from .greek import prepare
        return prepare(cls, super().download, CohereEngine)


ENGINES = {
    GreekCohereEngine.key: GreekCohereEngine,
    CohereEngine.key: CohereEngine,
    ParakeetUltraEngine.key: ParakeetUltraEngine,
    SopheaCanaryEngine.key: SopheaCanaryEngine,
    UnifiedEngine.key: UnifiedEngine,
}


def configured_engine():
    engine_key = os.getenv("ASR_MODEL", DEFAULT_ENGINE)
    if engine_key not in ENGINES:
        raise ValueError(f"ASR_MODEL must be one of {', '.join(ENGINES)}")
    return ENGINES[engine_key]()
