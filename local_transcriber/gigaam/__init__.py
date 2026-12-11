"""Local GigaAM ONNX backend; v4 by default with explicit v3 compatibility."""

import os
from pathlib import Path

from local_transcriber.gigaam.audio import (
    MAX_CHUNK,
    MAX_CHUNK_SAMPLES,
    MIN_PAUSE_OFFSET_SAMPLES,
    SAMPLE_RATE,
    SILENCE_DB,
    SILENCE_MIN,
    chunk_bounds,
    chunk_sample_bounds,
    find_silences,
)
from local_transcriber.gigaam.engine import (
    MAX_SYMBOLS_PER_FRAME,
    MODEL_NAME,
    ChunkedEngine,
    GigaAMEngine,
    GigaAMSegment,
    find_model_dir,
)
from local_transcriber.gigaam.features import Features
from local_transcriber.gigaam.v4 import V4Engine
from local_transcriber.models import gigaam_v4
from local_transcriber.models.validation import (
    BUNDLE,
    FileSpec,
    ModelValidationError,
    _directory,
)


def _has_artifacts(root: Path, files: tuple[FileSpec, ...]) -> bool:
    for file in files:
        try:
            (root / file.name).lstat()
        except FileNotFoundError:
            continue
        return True
    return False


def open_engine(explicit: Path | None = None, threads: int = 0) -> ChunkedEngine:
    """Use v4 unless the caller deliberately selects a v3 directory."""
    if explicit is None and (value := os.environ.get("GIGAAM_MODEL_DIR")) is not None:
        if not value.strip():
            raise ModelValidationError("GIGAAM_MODEL_DIR must not be empty")
        explicit = Path(value)
    if explicit is None:
        root = gigaam_v4.managed_cache_dir()
        if not root.is_dir():
            raise ModelValidationError(
                f"GigaAM v4 model not found at {root}; run `just install-gigaam`. "
                "Transcription never downloads models."
            )
        return V4Engine(_directory(root), threads=threads)
    root = _directory(explicit)
    if _has_artifacts(root, gigaam_v4.FILES):
        if _has_artifacts(root, BUNDLE.files):
            raise ModelValidationError(
                f"Mixed GigaAM v3 and v4 files at {root}; "
                "select separate model directories."
            )
        # Any v4 artifact selects v4; an invalid bundle must not fall back to v3.
        return V4Engine(root, threads=threads)
    return GigaAMEngine(root, threads=threads)


__all__ = [
    "MAX_CHUNK",
    "MAX_CHUNK_SAMPLES",
    "MAX_SYMBOLS_PER_FRAME",
    "MIN_PAUSE_OFFSET_SAMPLES",
    "MODEL_NAME",
    "SAMPLE_RATE",
    "SILENCE_DB",
    "SILENCE_MIN",
    "Features",
    "GigaAMEngine",
    "GigaAMSegment",
    "chunk_bounds",
    "chunk_sample_bounds",
    "find_model_dir",
    "find_silences",
    "open_engine",
]
