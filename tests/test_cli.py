from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from local_transcriber import cli


class CliContractTest(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "local_transcriber", *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_help_exposes_the_installed_command_contract(self) -> None:
        result = self.run_cli("--help")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("local-transcriber", result.stdout)
        self.assertIn("--whisper-model", result.stdout)
        self.assertIn("--engine {whisper,gigaam}", result.stdout)
        self.assertIn("--gigaam-model-dir", result.stdout)

    def test_cli_import_does_not_load_engine_dependencies(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                (
                    "import sys; from pathlib import Path; "
                    "import local_transcriber.cli as cli; "
                    "import local_transcriber.models_cli; "
                    "args = cli.parse_args(['install']); "
                    "assert args.input == Path('install'); "
                    "assert args.engine == 'whisper'; "
                    "assert args.whisper_backend is None; "
                    "assert not {'torch', 'whisper', 'mlx', 'mlx_whisper', "
                    "'onnxruntime', 'numpy', 'yaml', "
                    "'sentencepiece', 'local_transcriber.models.installer', "
                    "'local_transcriber.models.validation'} & sys.modules.keys(); "
                    "cli.main(['--help'])"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gigaam_path_does_not_import_whisper_or_torch(self) -> None:
        script = """
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import local_transcriber.cli as cli
from local_transcriber.transcript import TranscriptResult

assert not {"torch", "whisper"} & sys.modules.keys()
with (
    patch("local_transcriber.gigaam.open_engine") as open_engine,
    patch(
        "socket.create_connection",
        side_effect=AssertionError("network must not be used"),
    ) as network,
):
    open_engine.return_value.model_dir = Path("/model")
    open_engine.return_value.model_identity = None
    open_engine.return_value.profile = "v4_e2e_rnnt"
    open_engine.return_value.transcribe_result.return_value = TranscriptResult(
        [], "ru", 0.0
    )
    cli.transcribe_gigaam(Path("audio.wav"), Path("/model"))
    with (
        TemporaryDirectory() as directory,
        patch.object(cli.platform, "system", return_value="Darwin"),
        patch.object(cli.platform, "machine", return_value="arm64"),
        patch.dict(sys.modules, {
            "torch": None, "whisper": None, "mlx": None, "mlx_whisper": None,
            "local_transcriber.whisper_mlx": None,
            "local_transcriber.models.whisper_mlx": None,
        }),
    ):
        source = Path(directory) / "audio.wav"
        source.write_bytes(b"mocked inference")
        cli.main([str(source), "--engine", "gigaam",
                  "--out-dir", str(Path(directory) / "out")])
network.assert_not_called()
assert not {
    "torch", "whisper", "local_transcriber.models.installer",
    "local_transcriber.models_cli",
} & sys.modules.keys()
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_whisper_extra_has_actionable_error_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recording.wav"
            source.write_bytes(b"must not reach audio decoding")
            output = root / "results"
            for missing in ("torch", "whisper"):
                script = (
                    "import sys; from types import ModuleType; "
                    "from local_transcriber.cli import main; "
                    "sys.modules['torch'] = ModuleType('torch'); "
                    "sys.modules['whisper'] = ModuleType('whisper'); "
                    f"sys.modules[{missing!r}] = None; "
                    f"main([{str(source)!r}, '--whisper-backend', 'torch', "
                                        f"'--out-dir', {str(output)!r}])"
                )
                with self.subTest(missing=missing):
                    result = subprocess.run(
                        [sys.executable, "-c", script], capture_output=True,
                        text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("--extra whisper", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertFalse(output.exists())

    def test_rejects_non_positive_speaker_count(self) -> None:
        result = self.run_cli("recording.m4a", "--speaker-count", "0")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("positive integer", result.stderr)

    def test_invalid_output_root_is_rejected_before_transcription(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recording.wav"
            source.write_bytes(b"not audio: must not reach Whisper")
            target = root / "recording.json"
            target.write_text("previous result")
            with (
                patch.object(cli, "choose_device", return_value="cpu"),
                patch.object(cli, "transcribe") as transcribe,
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit) as raised,
            ):
                cli.main([
                    str(source), "--whisper-backend", "torch", "--device", "cpu",
                    "--out-dir", str(target),
                ])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("error:", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            transcribe.assert_not_called()
            self.assertEqual(target.read_text(), "previous result")

    def test_overwrite_option_is_removed(self) -> None:
        result = self.run_cli("recording.wav", "--overwrite")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments: --overwrite", result.stderr)

    def test_unavailable_device_has_cli_error_before_transcription(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "recording.wav"
            source.write_bytes(b"not audio: must not reach Whisper")
            fake_torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: False),
                backends=SimpleNamespace(
                    mps=SimpleNamespace(is_available=lambda: False),
                ),
            )
            for device in ("cuda", "mps"):
                with (
                    self.subTest(device=device),
                    patch.dict(sys.modules, {
                        "torch": fake_torch, "whisper": SimpleNamespace(),
                    }),
                    patch.object(cli, "transcribe") as transcribe,
                    redirect_stderr(StringIO()) as stderr,
                    self.assertRaises(SystemExit) as raised,
                ):
                    cli.main([
                        str(source), "--whisper-backend", "torch", "--device", device,
                        "--out-dir", directory,
                    ])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("not available", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
                transcribe.assert_not_called()

    def test_rejects_negative_merge_gap(self) -> None:
        result = self.run_cli("recording.m4a", "--merge-gap-seconds", "-0.1")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-negative number", result.stderr)

    def test_gigaam_rejects_incompatible_options_before_run_directory(self) -> None:
        cases = [
            (["--language", "en"], "supports only --language ru"),
            (["--device", "cuda"], "runs on CPU"),
            (["--device", "mps"], "runs on CPU"),
            (["--initial-prompt", "Terms"], "does not support --initial-prompt"),
            (["--prompt-speakers"], "does not support --initial-prompt"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recording.wav"
            source.write_bytes(b"not audio: must not reach GigaAM")
            for index, (options, message) in enumerate(cases):
                with self.subTest(options=options):
                    out_dir = root / f"out-{index}"
                    result = self.run_cli(
                        str(source),
                        "--engine",
                        "gigaam",
                        "--out-dir",
                        str(out_dir),
                        *options,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertNotIn("Transcribing", result.stdout)
                    self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main()
