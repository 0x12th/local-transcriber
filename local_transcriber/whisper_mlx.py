"""Local-only FP32 turbo inference (mlx-whisper 0.4.3 cache API).

Manifests detect local changes; they are self-reported provenance, not signatures.
Explicit setup verifies pinned source hashes; native promotion records its audit
anchor separately from the actual downloaded model source.
Importing this module does not import an inference runtime or inspect audio.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.metadata
import json
import platform
import struct
from pathlib import Path
from threading import Lock
from typing import Any

SOURCE_SHA256 = "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a"
ALIGNMENT_HEADS = b"ABzY8j^C+e0{>%RARaKHP%t(lGR*)0g!tONPyhe`"
ALIGNMENT = {
    "source": "openai-whisper==20250625:_ALIGNMENT_HEADS['turbo']",
    "encoding": "base85+gzip",
    "data": ALIGNMENT_HEADS.decode("ascii"),
}
TURBO_CONFIG = {
    "n_mels": 128,
    "n_vocab": 51866,
    "n_audio_ctx": 1500,
    "n_audio_state": 1280,
    "n_audio_head": 20,
    "n_audio_layer": 32,
    "n_text_ctx": 448,
    "n_text_state": 1280,
    "n_text_head": 20,
    "n_text_layer": 4,
    "model_type": "whisper",
}
MANIFEST_NAME = "manifest.json"
_LOCK = Lock()
_DEPENDENCY_ERROR = (
    "MLX Whisper requires dependencies installed with --extra whisper-mlx"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_files(model_dir: Path) -> dict[str, str]:
    if not model_dir.is_dir():
        raise ValueError(
            f"MLX model must be an existing local directory; missing at {model_dir}. "
            "Run `just install-whisper` "
            "or `local-transcriber-model install whisper-mlx --model-dir TARGET`. "
            "Transcription never downloads models."
        )
    try:
        config = json.loads((model_dir / "config.json").read_text())
        if config != TURBO_CONFIG or any(
            type(config[key]) is not type(value) for key, value in TURBO_CONFIG.items()
        ):
            raise ValueError("MLX supports only unquantized turbo with the FP32 config")
        weights = model_dir / "weights.safetensors"
        # Check storage precision without importing MLX, numpy, safetensors or Torch.
        with weights.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            if not 2 <= size <= 16 * 1024 * 1024:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(stream.read(size))
        tensors = [v for k, v in header.items() if k != "__metadata__"]
        if not tensors or any(t["dtype"] != "F32" for t in tensors):
            raise ValueError("MLX turbo weights must all be float32 (no quantization)")
        return {
            name: sha256_file(model_dir / name)
            for name in ("config.json", "weights.safetensors")
        }
    except (OSError, KeyError, TypeError, AttributeError, struct.error) as error:
        raise ValueError(f"Invalid local MLX model files: {error}") from error


def _valid_source(manifest: dict[str, Any]) -> bool:
    if manifest.get("source_sha256") == SOURCE_SHA256:
        return True  # Existing self-reported local conversions remain supported.
    from local_transcriber.models.whisper_mlx import (
        AUDIT_ANCHOR_SHA256,
        SOURCE_CHECKPOINT,
        native_provenance,
    )
    from local_transcriber.models.whisper_mlx import (
        SOURCE_SHA256 as NATIVE_SHA256,
    )

    return (
        manifest.get("source_sha256") == NATIVE_SHA256
        and manifest.get("source_checkpoint") == SOURCE_CHECKPOINT
        and manifest.get("sources") == native_provenance()
        and isinstance(manifest.get("files"), dict)
        and manifest["files"].get("weights.safetensors") == AUDIT_ANCHOR_SHA256
    )


def validate_model(model_dir: Path) -> dict[str, Any]:
    """Hash-check local artifacts before output creation; no runtime imports.

    The returned identity includes the manifest hash, not a claim that its contents
    independently prove the source of the weights. Inference repeats this check.
    """
    model_dir = Path(model_dir).expanduser().resolve()
    files = _validate_files(model_dir)
    try:
        manifest_bytes = (model_dir / MANIFEST_NAME).read_bytes()
        manifest = json.loads(manifest_bytes)
        if not isinstance(manifest, dict) or any(
            (
                type(manifest.get("version")) is not int,
                manifest.get("version") != 1,
                manifest.get("model") != "turbo",
                manifest.get("dtype") != "float32",
                not _valid_source(manifest),
                not isinstance(manifest.get("source_checkpoint"), str),
                not manifest.get("source_checkpoint"),
                manifest.get("alignment_heads") != ALIGNMENT,
                manifest.get("files") != files,
                not isinstance(manifest.get("versions"), dict),
                not isinstance(manifest.get("sources"), dict),
            )
        ):
            raise ValueError(
                "Invalid MLX manifest, unsupported model, or SHA256 mismatch"
            )
    except (OSError, TypeError) as error:
        raise ValueError(f"Invalid local MLX manifest: {error}") from error
    return {
        **manifest,
        "engine": "whisper-mlx",
        "model_dir": str(model_dir),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }


def _mlx_core() -> Any:
    try:
        mx = importlib.import_module("mlx.core")
    except ImportError as error:
        raise ValueError(_DEPENDENCY_ERROR) from error
    if not mx.metal.is_available():
        raise ValueError("MLX Whisper requires an available Apple Metal GPU")
    if mx.default_device() != mx.gpu:
        raise ValueError(
            "MLX Whisper requires the MLX default GPU device; CPU is unverified"
        )
    return mx


def choose_device(requested: str) -> str:
    """Accept only the verified Apple Silicon Metal path; never fall back to CPU."""
    if requested not in ("auto", "mps"):
        raise ValueError("MLX Whisper supports only --device auto or mps; not CPU/cuda")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("MLX Whisper requires macOS on Apple Silicon (arm64)")
    _mlx_core()
    return "mps"


def runtime_versions() -> dict[str, str | None]:
    """Record observed versions without enforcing exact experimental versions."""
    versions = {}
    for name in (
        "mlx",
        "mlx-metal",
        "mlx-whisper",
        "openai-whisper",
        "torch",
        "numpy",
        "safetensors",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def transcribe(
    input_path: Path,
    model_dir: Path,
    language: str | None,
    initial_prompt: str | None,
    *,
    word_timestamps: bool = False,
) -> dict[str, Any]:
    """Return native segments/words unchanged, plus validated model provenance.

    The lock covers this adapter's calls, not arbitrary direct mlx-whisper users.
    Refuse a foreign occupied singleton rather than evicting someone else's model.
    """
    identity = validate_model(model_dir)
    choose_device("auto")
    mx = _mlx_core()
    try:
        tm = importlib.import_module("mlx_whisper.transcribe")
        loader = importlib.import_module("mlx_whisper.load_models")
    except ImportError as error:
        raise ValueError(_DEPENDENCY_ERROR) from error
    identity["runtime_versions"] = runtime_versions()
    path = identity["model_dir"]
    options: dict[str, Any] = {
        "task": "transcribe",
        "verbose": False,
        "fp16": False,
        "word_timestamps": word_timestamps,
    }
    if language:
        options["language"] = language
    if initial_prompt:
        options["initial_prompt"] = initial_prompt
    with _LOCK:
        if tm.ModelHolder.model is not None:
            raise ValueError("MLX Whisper model cache is busy outside this adapter")
        model = None
        try:
            model = loader.load_model(path, dtype=mx.float32)
            model.set_alignment_heads(ALIGNMENT_HEADS)
            mx.eval(model.parameters())
            tm.ModelHolder.model = model
            tm.ModelHolder.model_path = path
            result = tm.transcribe(str(input_path), path_or_hf_repo=path, **options)
            result["model_identity"] = identity
            return result
        finally:
            tm.ModelHolder.model = None
            tm.ModelHolder.model_path = None
            del model
            gc.collect()
            try:
                mx.synchronize()
            finally:
                mx.clear_cache()
