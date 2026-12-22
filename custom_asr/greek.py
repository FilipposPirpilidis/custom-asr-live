"""Prepare Greek Enhanced locally; never mix the two checkpoints' tensor values."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


SOURCE = {
    "config.json": "ae80a007468f694ab2038a1f529eeff4adb2bab75de78630fe7ac9cea1b81b0d",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
    "processor_config.json": "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    "model.safetensors": "4c7cbf028ac1833d5984054a14ebdaa85d5b86c342f9a624746c120101d0f4bf",
}
REFERENCE = {
    "config.json": "b9f29635c5f3508f78b7a07fd9d9b862e0603b6a8d790cc9cf532fc1f19607b7",
    "model.safetensors": "7c13d97489a36d37fb0b5d38eb367129cc14327e68d6cbadbf20b3f4cb4b5932",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(folder, expected):
    for name, checksum in expected.items():
        if digest(folder / name) != checksum:
            raise ValueError(f"SHA-256 mismatch: {folder / name}")


def layout(folder):
    with (folder / "model.safetensors").open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
    return {key: (value["shape"], value["dtype"]) for key, value in header.items()
            if key != "__metadata__"}


def convert(source, reference, output):
    import mlx.core as mx
    from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import Model

    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(64_000_000)
    config = json.loads((source / "config.json").read_text())
    quant = {"bits": 6, "group_size": 64, "mode": "affine"}
    config.update(dtype="bfloat16", quantization=quant, quantization_config=quant)
    if config != json.loads((reference / "config.json").read_text()):
        raise ValueError("Incompatible Cohere configuration")

    expected = layout(reference)
    raw = mx.load(str(source / "model.safetensors"))
    weights = Model(config).sanitize({key.removeprefix("model."): v for key, v in raw.items()})
    del raw
    result = {}
    while weights:
        key, value = weights.popitem()
        _, dtype = expected[key]
        if dtype == "U32" and key.endswith(".weight"):
            prefix = key.removesuffix("weight")
            tensors = mx.quantize(value.astype(mx.bfloat16), **quant)
            mx.eval(*tensors)
            result[key], result[prefix + "scales"], result[prefix + "biases"] = tensors
        else:
            result[key] = value.astype({"F32": mx.float32, "BF16": mx.bfloat16}[dtype])
            mx.eval(result[key])
    mx.save_safetensors(str(output / "model.safetensors"), result, metadata={"format": "mlx"})
    if layout(output) != expected:
        raise ValueError("Converted tensor names, shapes or dtypes differ from Original")
    for name in ("tokenizer.json", "processor_config.json"):
        shutil.copyfile(source / name, output / name)
    (output / "config.json").write_text(json.dumps(config, indent=2))


def destination(engine):
    root = Path(os.getenv("ASR_MODEL_CACHE", ".cache/models"))
    return root / f"cohere-greek-{engine.revision}-mlx-6bit"


def checkpoint(engine):
    path = destination(engine)
    manifest = path / "checksums.json"
    if not manifest.is_file():
        raise RuntimeError("Run /bin/sh scripts/setup-cohere.sh cohere-greek first")
    checksums = json.loads(manifest.read_text())
    if set(checksums) != set(engine.model_files) or set(path.iterdir()) != {manifest, *(path / n for n in checksums)}:
        raise ValueError("Unexpected Greek checkpoint files")
    verify(path, checksums)
    return path


def prepare(engine, download_source, original):
    path = destination(engine)
    if not path.exists():
        source = download_source()
        verify(source, SOURCE)
        reference = original.download()
        verify(reference, REFERENCE)
        original.activate_runtime()
        with TemporaryDirectory(dir=path.parent) as temp:
            output = Path(temp) / "converted"
            output.mkdir()
            convert(source, reference, output)
            hashes = {name: digest(output / name) for name in engine.model_files}
            (output / "checksums.json").write_text(json.dumps(hashes))
            output.rename(path)
    return checkpoint(engine)
