"""Explicit offline conversion: python -m benchmarks.prepare_mlx --help.

No model names, downloads, quantization, or overwriting existing destinations.
The remap follows the locally audited Apple converter (source hash below).
"""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
from pathlib import Path
from typing import Any

from local_transcriber.whisper_mlx import (
    ALIGNMENT,
    ALIGNMENT_HEADS,
    MANIFEST_NAME,
    SOURCE_SHA256,
    TURBO_CONFIG,
    _validate_files,
    runtime_versions,
    sha256_file,
    validate_model,
)

CONVERTER_SHA256 = "1f1de41ac5d3faeb241bcea97a3f99c760b802cd92e02715699c17b5658f5cb2"
SOURCES = {
    "remapping_reference": "Apple mlx-examples/whisper/convert.py",
    "remapping_reference_commit": "796f5b53cab69a3d48a44233ce21aae889e94a08",
    "remapping_reference_sha256": CONVERTER_SHA256,
    "mapping": "omit encoder.positional_embedding; mlp.0->mlp1; "
    "mlp.2->mlp2; conv swapaxes(1,2); contiguous float32",
}


def build_manifest(
    checkpoint: Path,
    model_dir: Path,
    *,
    alignment_heads: bytes = ALIGNMENT_HEADS,
) -> dict[str, Any]:
    """Build, but do not write, a manifest for an independently audited conversion.

    This rehashes the pinned source and validates config/storage precision. It does
    NOT prove tensor equivalence: callers adopting an existing experimental model
    must audit its remapping/equivalence themselves before writing this manifest.
    It imports no Torch or MLX. Normal callers should use prepare() instead.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file() or sha256_file(checkpoint) != SOURCE_SHA256:
        raise ValueError("Source checkpoint SHA256 does not match trusted turbo")
    if alignment_heads != ALIGNMENT_HEADS:
        raise ValueError("Alignment heads differ from pinned openai-whisper 20250625")
    return {
        "version": 1,
        "source_checkpoint": str(checkpoint),
        "source_sha256": SOURCE_SHA256,
        "model": "turbo",
        "dtype": "float32",
        "alignment_heads": {**ALIGNMENT, "data": alignment_heads.decode("ascii")},
        "files": _validate_files(Path(model_dir)),
        "versions": runtime_versions(),
        "sources": SOURCES.copy(),
    }


def _convert(checkpoint: Path, target: Path) -> None:
    # Verify before importing Torch, and load the same open file that was hashed.
    import hashlib

    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != SOURCE_SHA256:
            raise ValueError("Source checkpoint SHA256 does not match trusted turbo")
        stream.seek(0)
        np = importlib.import_module("numpy")
        torch = importlib.import_module("torch")
        whisper = importlib.import_module("whisper")
        save_file = importlib.import_module("safetensors.numpy").save_file

        alignment_heads = whisper._ALIGNMENT_HEADS["turbo"]
        if alignment_heads != ALIGNMENT_HEADS:
            raise ValueError(
                "Installed Whisper turbo alignment metadata is unsupported"
            )
        checkpoint_data = torch.load(stream, map_location="cpu", weights_only=True)
    if checkpoint_data["dims"] != {
        k: v for k, v in TURBO_CONFIG.items() if k != "model_type"
    }:
        raise ValueError("Checkpoint is not the supported turbo architecture")
    weights = {}
    for name, value in checkpoint_data["model_state_dict"].items():
        if name == "encoder.positional_embedding":
            continue
        name = name.replace("mlp.0", "mlp1").replace("mlp.2", "mlp2")
        array = value.float().numpy()
        if "conv" in name and array.ndim == 3:
            array = array.swapaxes(1, 2)
        weights[name] = np.ascontiguousarray(array)
    save_file(weights, str(target / "weights.safetensors"))
    (target / "config.json").write_text(json.dumps(TURBO_CONFIG, indent=2) + "\n")
    manifest = build_manifest(checkpoint, target, alignment_heads=alignment_heads)
    (target / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    validate_model(target)


def prepare(checkpoint: Path, output: Path) -> None:
    """Stage conversion, then exclusively reserve a new destination.

    manifest.json is published last as the validity marker. Exclusive mkdir never
    replaces an existing destination, including a concurrent creator's directory.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Conversion destination already exists: {output}")
    if not checkpoint.is_file() or sha256_file(checkpoint) != SOURCE_SHA256:
        raise ValueError("Source checkpoint SHA256 does not match trusted turbo")
    with tempfile.TemporaryDirectory(prefix=".mlx-convert-", dir=output.parent) as tmp:
        staging = Path(tmp)
        _convert(checkpoint, staging)
        output.mkdir(exist_ok=False)
        for name in ("config.json", "weights.safetensors", MANIFEST_NAME):
            (staging / name).rename(output / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        prepare(args.checkpoint, args.output)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
