"""Explicit pinned native-MLX installation; imports are stdlib-only.

Native F16 storage promotes exactly to the previously verified FP32 checkpoint.
No inference, GPU, Torch, automatic fallback, or model download on resolution.
Publication borrows the existing installer's exclusive-rename/owned-lock pattern.
The target parent must be user-controlled; crashed locks are not stolen.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from local_transcriber.whisper_mlx import (
    ALIGNMENT,
    TURBO_CONFIG,
    validate_model,
)
from local_transcriber.whisper_mlx import (
    SOURCE_SHA256 as OPENAI_SHA256,
)

CACHE_NAME = "whisper-turbo-mlx-f32-v1"
SOURCE_REPO = "mlx-community/whisper-large-v3-turbo"
SOURCE_REVISION = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
SOURCE_SHA256 = "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6"
CONFIG_SHA256 = "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379"
SOURCE_SIZE = 1613977612
CONFIG_SIZE = 268
AUDIT_ANCHOR_SHA256 = "eca54b6c48edead3ea77a0fcbc540c9cf93b6d3e216ca508408ea8210ac6b722"
SOURCE_URL = f"https://huggingface.co/{SOURCE_REPO}/resolve/{SOURCE_REVISION}"
SOURCE_CHECKPOINT = f"{SOURCE_URL}/weights.safetensors"
BLOCK_BYTES = 1024 * 1024


class WhisperMLXInstallError(RuntimeError):
    """Installation failed without replacing an existing target."""


@dataclass(frozen=True)
class InstallResult:
    model_dir: Path
    identity: dict
    already_installed: bool


def _requested_path(explicit: Path | None) -> Path:
    return (
        Path(explicit).expanduser()
        if explicit is not None
        else (
            Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
            / "local-transcriber"
            / "models"
            / CACHE_NAME
        )
    )


def resolve_model_dir(explicit: Path | None = None) -> Path:
    """Resolve an explicit path or managed cache location; no downloads/fallback."""
    return _requested_path(explicit).resolve()


def native_provenance() -> dict:
    return {
        "repository": SOURCE_REPO,
        "revision": SOURCE_REVISION,
        "files": {
            "weights.safetensors": {"size": SOURCE_SIZE, "sha256": SOURCE_SHA256},
            "config.json": {"size": CONFIG_SIZE, "sha256": CONFIG_SHA256},
        },
        "conversion": "native canonical F16 -> F32; omit non-learned alignment_heads",
        "lineage": {"openai_checkpoint_sha256": OPENAI_SHA256},
        "audit": {
            "anchor_weights_sha256": AUDIT_ANCHOR_SHA256,
            "learned_tensors": 586,
            "comparison": (
                "every tensor: identical names/shapes and bit-exact F16->F32 values"
            ),
        },
    }


def _identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    return info.st_dev, info.st_ino


def _regular(path: Path) -> None:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise WhisperMLXInstallError(f"Not a regular model file: {path}")


def _digest(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
            h.update(block)
            size += len(block)
    return size, h.hexdigest()


def _download(path: Path, name: str, size: int, sha256: str) -> None:
    deadline = time.monotonic() + 1800
    count = 0
    digest = hashlib.sha256()
    with (
        urlopen(f"{SOURCE_URL}/{name}", timeout=30) as response,
        path.open("xb") as output,
    ):
        if not response.geturl().startswith("https://"):
            raise WhisperMLXInstallError("Model download redirected outside HTTPS")
        while True:
            if time.monotonic() > deadline:
                raise WhisperMLXInstallError("Model download exceeded 30 minutes")
            block = response.read(min(BLOCK_BYTES, size - count + 1))
            if not block:
                break
            count += len(block)
            if count > size:
                raise WhisperMLXInstallError(f"{name} exceeds pinned size")
            digest.update(block)
            output.write(block)
    if (count, digest.hexdigest()) != (size, sha256):
        raise WhisperMLXInstallError(f"{name} size or SHA256 mismatch")


def _promote(source: Path, output: Path) -> None:
    # Lazy CPU-only dependencies. Stream one tensor at a time: do not collect the
    # 3.2 GB output in a dict for save_file (which would also serialize a copy).
    import numpy as np
    from safetensors import safe_open

    with safe_open(source, framework="np") as tensors:
        names = sorted(set(tensors.keys()) - {"alignment_heads"})
        if len(names) != 586 or set(tensors.keys()) != set(names) | {"alignment_heads"}:
            raise WhisperMLXInstallError("Unexpected native tensor inventory")
        heads = tensors.get_tensor("alignment_heads")
        if heads.dtype != np.int64 or not np.array_equal(
            heads, [[2, 4], [2, 11], [3, 3], [3, 6], [3, 11], [3, 14]]
        ):
            raise WhisperMLXInstallError("Unexpected native alignment heads")
        header = {}
        offset = 0
        for name in names:
            view = tensors.get_slice(name)
            if view.get_dtype() != "F16":
                raise WhisperMLXInstallError(f"Native tensor is not F16: {name}")
            shape = view.get_shape()
            size = 4
            for dimension in shape:
                size *= dimension
            header[name] = {
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [offset, offset + size],
            }
            offset += size
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with output.open("xb") as stream:
            stream.write(len(encoded).to_bytes(8, "little"))
            stream.write(encoded)
            for name in names:
                promoted = tensors.get_tensor(name).astype("<f4")
                promoted.tofile(stream)
                del promoted
            stream.flush()
            os.fsync(stream.fileno())


def _prepare_native(workspace: Path, package: Path) -> None:
    # Fail before network if the CPU conversion dependencies are unavailable.
    try:
        import numpy  # noqa: F401
        import safetensors  # noqa: F401
    except ImportError as error:
        raise WhisperMLXInstallError(
            "WhisperMLX installation needs numpy and safetensors; "
            "run `uv sync --locked --extra whisper-mlx`"
        ) from error
    config = workspace / "config.json"
    weights = workspace / "native.safetensors"
    _download(config, "config.json", CONFIG_SIZE, CONFIG_SHA256)
    if json.loads(config.read_text()) != TURBO_CONFIG:
        raise WhisperMLXInstallError("Unsupported native architecture or quantization")
    _download(weights, "weights.safetensors", SOURCE_SIZE, SOURCE_SHA256)
    _promote(weights, package / "weights.safetensors")
    if _digest(package / "weights.safetensors")[1] != AUDIT_ANCHOR_SHA256:
        raise WhisperMLXInstallError(
            "Promoted F32 weights do not match the audited checkpoint"
        )
    shutil.copyfile(config, package / "config.json")
    manifest = {
        "version": 1,
        "model": "turbo",
        "dtype": "float32",
        "source_checkpoint": SOURCE_CHECKPOINT,
        "source_sha256": SOURCE_SHA256,
        "alignment_heads": ALIGNMENT,
        "files": {
            name: _digest(package / name)[1]
            for name in ("config.json", "weights.safetensors")
        },
        "versions": {
            "numpy": numpy.__version__,
            "safetensors": safetensors.__version__,
        },
        "sources": native_provenance(),
    }
    (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _validate(target: Path) -> dict:
    if not stat.S_ISDIR(target.lstat().st_mode):
        raise WhisperMLXInstallError("Target is not a regular directory")
    for name in ("config.json", "weights.safetensors", "manifest.json"):
        _regular(target / name)
    return validate_model(target)


def _copy_prepared(source: Path, package: Path) -> dict:
    before = _identity(source)
    identity = _validate(source)
    for name in ("config.json", "weights.safetensors", "manifest.json"):
        shutil.copyfile(source / name, package / name)
    copied = _validate(package)
    if (
        before != _identity(source)
        or copied["manifest_sha256"] != identity["manifest_sha256"]
    ):
        raise WhisperMLXInstallError("Prepared model changed during import")
    return copied


def _publish_no_replace(source: Path, target: Path) -> None:
    # Kept stdlib-only: importing the GigaAM installer also imports its validator.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        name, flag = "renameatx_np", 0x00000004
    elif sys.platform == "linux":
        name, flag = "renameat2", 1
    else:
        raise WhisperMLXInstallError(
            "Atomic no-replace publication unsupported on this OS"
        )
    try:
        rename = getattr(libc, name)
    except AttributeError:
        raise WhisperMLXInstallError(
            f"Atomic no-replace publication needs {name}"
        ) from None
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    parent = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if rename(
            parent,
            os.fsencode(source.relative_to(target.parent)),
            parent,
            os.fsencode(target.name),
            flag,
        ):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(target))
    finally:
        os.close(parent)


def install_whisper_mlx(
    model_dir: Path | None = None,
    *,
    from_model_dir: Path | None = None,
) -> InstallResult:
    """Install explicitly; valid prepared imports preserve their self-manifest.

    Prepared provenance is self-reported, not independently authenticated. Public
    downloads are pinned and audited; neither path needs the original .pt file.
    Existing installs must match the requested prepared manifest. Without an
    import source, only the audited weights are accepted (including an original
    OpenAI-lineage bundle migrated with its unchanged self-manifest).
    """
    # Unlike resolution, preserve the final component to reject target symlinks.
    requested = _requested_path(model_dir)
    target = requested.parent.resolve() / requested.name
    source = (
        Path(from_model_dir).expanduser().resolve()
        if from_model_dir is not None
        else None
    )
    workspace = lock = None
    workspace_id = lock_id = None
    failure = None
    result = None
    cleanup_errors = []
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        parent_id = _identity(target.parent)
        lock = target.with_name(f".{target.name}.install-lock")
        try:
            lock.mkdir(mode=0o700)
        except FileExistsError:
            raise WhisperMLXInstallError(
                f"Target is locked: {lock}; no stale-lock removal"
            ) from None
        lock_id = _identity(lock)
        if target.exists() or target.is_symlink():
            before = _identity(target)
            try:
                identity = _validate(target)
                if source is not None:
                    expected = _validate(source)
                    same = identity["manifest_sha256"] == expected["manifest_sha256"]
                else:
                    same = identity["files"][
                        "weights.safetensors"
                    ] == AUDIT_ANCHOR_SHA256 and (
                        identity["source_sha256"] == OPENAI_SHA256
                        or (
                            identity["source_sha256"] == SOURCE_SHA256
                            and identity["source_checkpoint"] == SOURCE_CHECKPOINT
                            and identity["sources"] == native_provenance()
                        )
                    )
                if (
                    not same
                    or before != _identity(target)
                    or parent_id != _identity(target.parent)
                ):
                    raise WhisperMLXInstallError(
                        "Target differs from requested install "
                        "or changed during validation"
                    )
                result = InstallResult(target, identity, True)
            except (OSError, ValueError, RuntimeError) as error:
                raise WhisperMLXInstallError(
                    f"Existing target preserved: {target}: {error}; "
                    "choose an absent path"
                ) from error
        else:
            workspace = Path(
                tempfile.mkdtemp(prefix=f".{target.name}.install-", dir=target.parent)
            )
            workspace_id = _identity(workspace)
            package = workspace / "package"
            package.mkdir()
            if source is not None:
                _copy_prepared(source, package)
            else:
                _prepare_native(workspace, package)
            _validate(package)
            if (
                parent_id != _identity(target.parent)
                or lock_id != _identity(lock)
                or workspace_id != _identity(workspace)
            ):
                raise WhisperMLXInstallError(
                    "Install parent, workspace or lock changed"
                )
            _publish_no_replace(package, target)
            result = InstallResult(target, _validate(target), False)
    except Exception as error:
        failure = error
    finally:
        for path, owned_id, recursive in (
            (workspace, workspace_id, True),
            (lock, lock_id, False),
        ):
            if path is not None and owned_id is not None:
                try:
                    if _identity(path) != owned_id:
                        raise WhisperMLXInstallError(
                            f"Owned path replaced; left untouched: {path}"
                        )
                    if recursive:
                        shutil.rmtree(path)
                    else:
                        path.rmdir()
                except Exception as error:
                    cleanup_errors.append(f"Cleanup failed for {path}: {error}")
    if failure or cleanup_errors:
        raise WhisperMLXInstallError(
            "; ".join(
                filter(None, [str(failure) if failure else None, *cleanup_errors])
            )
        ) from failure
    assert result is not None
    return result
