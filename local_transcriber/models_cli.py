"""Explicit model setup, separate from the positional transcription CLI."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from local_transcriber.models.runtime_policy import disable_ort_telemetry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-transcriber-model",
        description="Explicit online model setup; transcription never installs models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install", help="Install the fixed, pinned bundle.")
    install.add_argument(
        "model", choices=("gigaam", "gigaam-v3", "nemotron", "whisper-mlx"),
        help="gigaam installs v4; gigaam-v3 installs the legacy model",
    )
    install.add_argument(
        "--from-model-dir",
        type=Path,
        default=None,
        metavar="PREPARED_DIR",
        help=(
            "WhisperMLX only: import a validated local FP32 bundle without downloading."
        ),
    )
    install.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        metavar="TARGET",
        help=(
            "Installation target (must not exist unless already exact pinned). "
            "Default: managed cache. WhisperMLX and Nemotron transcription use "
            "their managed locations; GigaAM ignores legacy model paths."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.from_model_dir is not None and args.model != "whisper-mlx":
        parser.error("--from-model-dir is supported only for whisper-mlx")
    if args.model == "whisper-mlx":
        from local_transcriber.models.whisper_mlx import (
            WhisperMLXInstallError,
            install_whisper_mlx,
        )

        try:
            result = install_whisper_mlx(
                args.model_dir,
                from_model_dir=args.from_model_dir,
            )
        except WhisperMLXInstallError as error:
            parser.exit(1, f"local-transcriber-model: {error}\n")
        status = "Already installed" if result.already_installed else "Installed"
        print(
            f"{status}: {result.model_dir}\nModel: whisper-mlx turbo; compute: float32"
        )
        return
    if args.model == "nemotron":
        from local_transcriber.models.nemotron import (
            NemotronInstallError,
            install_nemotron,
        )

        try:
            model, executable = install_nemotron(args.model_dir)
        except NemotronInstallError as error:
            parser.exit(1, f"local-transcriber-model: {error}\n")
        print(f"Nemotron ready: {model.parent}\nModel: {model}\nRuntime: {executable}")
        return

    try:
        # Fail before download if the validation runtime is missing or broken.
        # Importing dependencies creates no model sessions; the installer owns loading.
        disable_ort_telemetry()
        for module in ("numpy", "onnxruntime", "sentencepiece", "yaml"):
            importlib.import_module(module)
        from local_transcriber.models.installer import ModelInstallError
    except (ImportError, OSError) as error:
        parser.exit(
            1,
            "local-transcriber-model: GigaAM dependencies could not be imported: "
            f"{error}. Run `uv sync --locked --extra gigaam` in the project "
            "(dependency setup may use the network).\n",
        )

    try:
        if args.model == "gigaam":
            from local_transcriber.models import gigaam_v4

            v4 = gigaam_v4.install_model(args.model_dir)
            model_dir, already_installed = v4.model_dir, v4.already_installed
            identity = gigaam_v4.model_identity(model_dir)
        else:
            from local_transcriber.models.installer import install_model

            v3 = install_model(args.model_dir)
            model_dir, already_installed = v3.model_dir, v3.already_installed
            identity = v3.metadata.model_identity()
    except ModelInstallError as error:
        parser.exit(1, f"local-transcriber-model: {error}\n")

    status = "Already installed" if already_installed else "Installed"
    print(
        f"{status}: {model_dir}\n"
        f"Profile: {identity['profile']}; verification: {identity['verification']}"
    )


if __name__ == "__main__":
    main()
