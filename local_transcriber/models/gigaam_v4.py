"""Pinned v4 E2E RNNT artifacts and CPU sessions; no network during resolution."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from local_transcriber.models.runtime_policy import disable_ort_telemetry
from local_transcriber.models.validation import (
    MANIFEST_NAME,
    FileSpec,
    GraphSpec,
    ModelValidationError,
    TensorSpec,
    _check_tensors,
)

PROFILE = "v4_e2e_rnnt"
CACHE_NAME = "gigaam-v4-e2e-rnnt-int8-v1"
REPOSITORY = "guest363/gigaam-v4-e2e-rnnt-int8-onnx"
REVISION = "b325c09e4b92368930db3f7ae9948fde45fa5572"
SOURCE_URL = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"
ENCODER = "rnnt_encoder.onnx"
ADVANCE = "rnnt_advance.onnx"
TOKENIZER = "rnnt_e2e_tokenizer.model"
FILES = (
    FileSpec(ENCODER, 240507216,
             "6c975ed5909e6ccb97263f163ee7f67386e2b6ff26f27682e131391a904ac5fe"),
    FileSpec(ADVANCE, 6371247,
             "f2662f86c17474ee5d382ee5e039fa88a119aff1ffdd49612494d64eae8950ec"),
    FileSpec(TOKENIZER, 14686,
             "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39"),
)
GRAPHS = (
    GraphSpec(
        ENCODER,
        (
            TensorSpec("audio_signal", "tensor(float)", ("B", 64, "T")),
            TensorSpec("length", "tensor(int64)", ("B",)),
        ),
        (
            TensorSpec("encoded_len", "tensor(int64)", ("B",)),
            TensorSpec("head_outputs", "tensor(float)", (1, "B", "T", 320)),
        ),
    ),
    GraphSpec(
        ADVANCE,
        (
            TensorSpec("projected", "tensor(float)", (1, "B", "T", 320)),
            TensorSpec("lengths", "tensor(int64)", ("B",)),
        ),
        (TensorSpec("tokens", "tensor(int64)", ("T", "B", "B")),),
    ),
)
BLOCK_BYTES = 1024 * 1024


def managed_cache_dir() -> Path:
    root = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    return root / "local-transcriber" / "models" / CACHE_NAME


def model_identity(root: Path) -> dict[str, Any]:
    return {
        "profile": PROFILE,
        "model_dir": str(root),
        "verification": "pinned",
        "repository": REPOSITORY,
        "revision": REVISION,
        "file_sha256": {file.name: file.sha256 for file in FILES},
    }


def _manifest() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "repository": REPOSITORY,
        "revision": REVISION,
        "files": {
            file.name: {"size_bytes": file.size_bytes, "sha256": file.sha256}
            for file in FILES
        },
    }


def _check_files(root: Path) -> None:
    for file in FILES:
        path = root / file.name
        try:
            info = path.lstat()
        except FileNotFoundError as error:
            raise ModelValidationError(
                f"Missing GigaAM v4 model file: {path}"
            ) from error
        if not stat.S_ISREG(info.st_mode) or info.st_size != file.size_bytes:
            raise ModelValidationError(f"Invalid GigaAM v4 file type or size: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != file.sha256:
                raise ModelValidationError(f"GigaAM v4 SHA-256 mismatch: {path}")
    path = root / MANIFEST_NAME
    try:
        info = path.lstat()
    except FileNotFoundError:
        return  # A manually prepared directory may contain only the pinned files.
    if not stat.S_ISREG(info.st_mode) or info.st_size > 16 * 1024:
        raise ModelValidationError(f"Invalid GigaAM v4 manifest: {path}")
    if json.loads(path.read_text(encoding="utf-8")) != _manifest():
        raise ModelValidationError(
            f"GigaAM v4 manifest differs from pinned model: {path}"
        )


def load_model_directory(root: Path, threads: int = 0) -> tuple[Any, Any, Any]:
    """Check pinned files before constructing exactly one pair of ORT sessions."""
    if type(threads) is not int or threads < 0:
        raise ModelValidationError("GigaAM threads must be a non-negative integer")
    try:
        _check_files(root)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ModelValidationError(
            f"Cannot read GigaAM v4 model at {root}: {error}"
        ) from error
    disable_ort_telemetry()
    try:
        return _open_runtime(root, threads)
    except ImportError:
        raise
    except Exception as error:
        failure = f"Cannot load GigaAM v4 model at {root}: {error}"
    # Do not keep the failed loader's session references through its traceback.
    raise ModelValidationError(failure)


def _open_runtime(root: Path, threads: int) -> tuple[Any, Any, Any]:
    import onnxruntime as ort
    import sentencepiece as spm

    options = ort.SessionOptions()
    # The pinned encoder has already been optimized during export.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    sessions = []
    for graph in GRAPHS:
        session = ort.InferenceSession(
            str(root / graph.role),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        _check_tensors(session.get_inputs(), graph.inputs, f"{graph.role} inputs")
        _check_tensors(session.get_outputs(), graph.outputs, f"{graph.role} outputs")
        sessions.append(session)
    tokenizer = spm.SentencePieceProcessor(model_file=str(root / TOKENIZER))
    if tokenizer.get_piece_size() != 1024:
        raise ModelValidationError("Unexpected GigaAM v4 tokenizer size")
    return sessions[0], sessions[1], tokenizer


def _download(staging: Path, file: FileSpec, deadline: float) -> None:
    size = 0
    path = staging / file.name
    with (
        urlopen(f"{SOURCE_URL}/{file.name}", timeout=30) as source,
        path.open("xb") as out,
    ):
        while True:
            if time.monotonic() > deadline:
                raise ModelValidationError("GigaAM v4 download exceeded its time limit")
            block = source.read(min(BLOCK_BYTES, file.size_bytes - size + 1))
            if not block:
                break
            size += len(block)
            if size > file.size_bytes:
                raise ModelValidationError(
                    f"GigaAM v4 download exceeds size: {file.name}"
                )
            out.write(block)
    if size != file.size_bytes:
        raise ModelValidationError(f"GigaAM v4 download has wrong size: {file.name}")


def _validate(root: Path) -> None:
    load_model_directory(root)


def _stage(_workspace: Path, staging: Path) -> None:
    deadline = time.monotonic() + 1800
    for file in FILES:
        _download(staging, file, deadline)
    _validate(staging)
    with (staging / MANIFEST_NAME).open("x", encoding="utf-8") as file:
        json.dump(_manifest(), file, indent=2)
        file.write("\n")


@dataclass(frozen=True)
class InstallResult:
    model_dir: Path
    already_installed: bool


def install_model(target: Path | None = None) -> InstallResult:
    from local_transcriber.models.installer import _install_directory

    root, _, already_installed = _install_directory(
        target if target is not None else managed_cache_dir(), _validate, _stage
    )
    return InstallResult(root, already_installed)
