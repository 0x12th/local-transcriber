"""Hermetic CLI contracts for default MLX Whisper and shared diarization."""

from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from local_transcriber import cli, speakers_cli, whisper_mlx
from local_transcriber.models import whisper_mlx as model_paths
from local_transcriber.models.nemotron import NemotronInstallError


class MlxCliTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "recording.wav"
        self.source.write_bytes(b"fixture (decoder mocked)")
        self.out_dir = self.root / "out"
        self.model_dir = self.root / "converted-turbo"
        self.model_dir.mkdir()
        self.resolve_model_dir = self.enterContext(
            patch.object(model_paths, "resolve_model_dir", return_value=self.model_dir)
        )
        self.model = self.root / "nemotron.gguf"
        self.executable = self.root / "nemo-speech"
        self.identity = {
            "engine": "whisper-mlx",
            "model": "turbo",
            "dtype": "float32",
            "model_dir": str(self.model_dir),
            "manifest_sha256": "a" * 64,
            "files": {"weights.safetensors": "b" * 64},
        }
        self.segments = [
            {
                "id": 7, "start": 0.0, "end": 1.0, "text": " Hello brave",
                "tokens": [11, 12],
                "words": [
                    {"start": 0.0, "end": 0.5, "word": " Hello",
                     "probability": 0.95},
                    {"start": 0.5, "end": 1.0, "word": " brave",
                     "probability": 0.85},
                ],
            },
            {
                "id": 19, "start": 1.0, "end": 2.0, "text": " world!",
                "tokens": [13],
                "words": [
                    {"start": 1.0, "end": 2.0, "word": " world!",
                     "probability": 0.9},
                ],
            },
        ]
        self.intervals = [
            {"index": 0, "start": 0.0, "end": 0.5, "speaker": "speaker_1"},
            {"index": 1, "start": 0.5, "end": 2.0, "speaker": "speaker_2"},
        ]
        self.events: list[str] = []
        # These paths are forbidden for every MLX invocation, including validation.
        for target in ("choose_device", "transcribe", "transcribe_gigaam"):
            self.addCleanup(self.enterContext(patch.object(
                cli, target, side_effect=AssertionError(f"Torch/GigaAM path: {target}"),
            )).assert_not_called)
        self.addCleanup(self.enterContext(patch.object(
            speakers_cli, "_transcribe",
            side_effect=AssertionError("Torch word alignment selected"),
        )).assert_not_called)

    def args(self, *extra: str) -> list[str]:
        return [
            str(self.source), "--whisper-backend", "mlx",
            "--mlx-model-dir", str(self.model_dir),
            "--out-dir", str(self.out_dir), *extra,
        ]

    def result(self) -> dict:
        return {
            "segments": copy.deepcopy(self.segments), "language": "en",
            "model_identity": copy.deepcopy(self.identity),
        }

    def invoke(
        self, *extra: str, failure: Exception | None = None,
        real_adapter: bool = False, argv: list[str] | None = None,
    ):
        def decode(source: Path, wav: Path) -> float:
            self.assertEqual(source, self.source)
            self.events.append("decode")
            wav.write_bytes(b"normalized fixture")
            return 2.0

        def asr(*args, **kwargs) -> dict:
            self.events.append("asr")
            return self.result()

        def diarize(executable, model, wav, duration, device, timeout):
            self.events.append("diarize")
            self.assertEqual(wav.read_bytes(), b"normalized fixture")
            run = next((self.out_dir / self.source.stem).iterdir())
            checkpoint = json.loads((run / "transcript_asr.json").read_text())
            self.assertEqual(checkpoint["whisper_backend"], "mlx")
            self.assertEqual(checkpoint["model_identity"]["manifest_sha256"],
                             self.identity["manifest_sha256"])
            self.assertNotIn("diarization_status", checkpoint)
            self.assertTrue((run / "transcript.md").is_file())
            self.assertTrue((run / "transcript_timestamps.md").is_file())
            self.assertFalse((run / "transcript.json").exists())
            if failure is not None:
                raise failure
            return "", self.intervals

        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(whisper_mlx, "validate_model", side_effect=lambda _: (
                copy.deepcopy(self.identity)
            )) as validate,
            patch.object(whisper_mlx, "choose_device", return_value="mps") as choose,
            (nullcontext() if real_adapter else patch.object(
                whisper_mlx, "transcribe", side_effect=asr,
            )) as transcribe,
            patch("local_transcriber.models.nemotron.installed_nemotron",
                  return_value=(self.model, self.executable)) as installed,
            patch("local_transcriber.models.nemotron.install_nemotron") as installer,
            patch.object(speakers_cli, "_decode", side_effect=decode) as normalize,
            patch.object(speakers_cli, "_diarize", side_effect=diarize) as infer,
            redirect_stdout(stdout), redirect_stderr(stderr),
        ):
            try:
                code = cli.main(self.args(*extra) if argv is None else argv)
            except SystemExit as error:
                code = error.code
            validate.assert_any_call(self.model_dir)
            choose.assert_any_call("mps" if "mps" in extra else "auto")
            installer.assert_not_called()
            if "--diarize" in extra:
                installed.assert_called_once_with()
            else:
                installed.assert_not_called()
        return code, stdout.getvalue(), stderr.getvalue(), transcribe, normalize, infer

    def run_dir(self, *, diarized: bool = True) -> Path:
        runs = list((self.out_dir / self.source.stem).iterdir())
        self.assertEqual(len(runs), 1)
        names = {"transcript.md", "transcript_timestamps.md", "transcript.json"}
        if diarized:
            names.update(("transcript_speakers.md", "transcript_asr.json"))
        self.assertEqual({path.name for path in runs[0].iterdir()}, names)
        return runs[0]

    def assert_metadata(self, data: dict) -> None:
        self.assertEqual(data["schema_version"], 2)
        self.assertEqual(data["engine"], "whisper")
        self.assertEqual(data["whisper_backend"], "mlx")
        self.assertEqual(data["model_identity"], self.identity)
        self.assertEqual(data["device"], "mps")

    def test_ordinary_mlx_uses_source_without_word_alignment_or_diarizer(self) -> None:
        code, _, stderr, asr, decode, diarize = self.invoke(
            "--device", "mps", "--language", "en", "--initial-prompt", "Terms",
        )
        self.assertIsNone(code)
        self.assertEqual(stderr, "")
        asr.assert_called_once_with(self.source, self.model_dir, "en", "Terms")
        decode.assert_not_called()
        diarize.assert_not_called()
        run = self.run_dir(diarized=False)
        self.assertEqual((run / "transcript.md").read_text(),
                         "# Transcript\n\nHello brave world!\n")
        data = json.loads((run / "transcript.json").read_text())
        self.assert_metadata(data)
        self.assertEqual(data["requested_language"], "en")
        self.assertEqual(data["initial_prompt"], "Terms")
        self.assertEqual(data["segments"], [
            {"start": 0.0, "end": 2.0, "text": "Hello brave world!"},
        ])
        self.assertNotIn("diarization_status", data)
        self.assertNotIn("raw_segments", data)

    def test_diarize_preserves_native_raw_and_ordinary_view_provenance(self) -> None:
        code, stdout, stderr, asr, decode, diarize = self.invoke(
            "--diarize", "--debug", "--language", "en",
            "--initial-prompt", "Terms", "--speaker-count", "5",
        )
        self.assertIsNone(code)
        self.assertEqual(stderr, "")
        wav = decode.call_args.args[1]
        asr.assert_called_once_with(
            wav, self.model_dir, "en", "Terms", word_timestamps=True,
        )
        diarize.assert_called_once_with(
            self.executable, self.model, wav, 2.0, "metal", 3600,
        )
        self.assertEqual(self.events, ["decode", "asr", "diarize"])
        self.assertFalse(wav.exists(), "shared normalized audio must be temporary")
        run = self.run_dir()
        self.assertIn(str(run / "transcript.json"), stdout)
        self.assertEqual((run / "transcript.md").read_text(),
                         "# Transcript\n\nHello brave world!\n")
        self.assertEqual((run / "transcript_timestamps.md").read_text(),
                         "# Transcript with Timestamps\n\n"
                         "**00:00:00-00:00:02:** Hello brave world!\n")
        self.assertIn("speaker_1:**  Hello",
                      (run / "transcript_speakers.md").read_text())
        data = json.loads((run / "transcript.json").read_text())
        self.assert_metadata(data)
        self.assertEqual(data["requested_language"], "en")
        self.assertEqual(data["initial_prompt"], "Terms")
        self.assertEqual(data["speaker_count"], 5)
        self.assertEqual(data["diarization_status"], "success")
        self.assertEqual(data["raw_segments"], self.segments)
        self.assertEqual(data["merged_segments"], [
            {"start": 0.0, "end": 2.0, "text": "Hello brave world!"},
        ])
        self.assertEqual(data["view_raw_indices"], [[0, 1]])
        self.assertEqual(data["processing"]["merge_policy"], "adjacent")
        # Speaker boundaries split a native segment; they must not define the View.
        self.assertEqual(data["segments"], [
            {"start": 0.0, "end": 0.5, "text": "Hello", "speaker": 1},
            {"start": 0.5, "end": 2.0, "text": "brave world!", "speaker": 2},
        ])

    def test_processing_flags_apply_to_plain_view_not_raw_or_speaker_turns(self):
        code, _, _, _, _, _ = self.invoke(
            "--diarize", "--debug", "--min-segment-seconds", "1.5",
        )
        self.assertIsNone(code)
        run = self.run_dir()
        self.assertEqual((run / "transcript.md").read_text(), "# Transcript\n\n")
        data = json.loads((run / "transcript.json").read_text())
        self.assertEqual(data["raw_segments"], self.segments)
        self.assertEqual(data["view_raw_indices"], [])
        self.assertEqual(data["merged_segments"], [])
        self.assertEqual([turn["text"] for turn in data["segments"]],
                         ["Hello", "brave world!"])

    def test_diarization_failure_retains_text_and_identity_and_exits_nonzero(self):
        code, stdout, stderr, _, _, _ = self.invoke(
            "--diarize", failure=RuntimeError("offline diarizer failed"),
        )
        self.assertEqual(code, 1)
        self.assertIn("Diarization failed; Whisper transcript retained", stderr)
        self.assertIn("offline diarizer failed", stderr)
        run = self.run_dir()
        self.assertIn(str(run / "transcript.md"), stdout)
        self.assertEqual((run / "transcript.md").read_text(),
                         "# Transcript\n\nHello brave world!\n")
        self.assertIn("DIARIZATION FAILED",
                      (run / "transcript_speakers.md").read_text())
        data = json.loads((run / "transcript.json").read_text())
        self.assert_metadata(data)
        self.assertEqual(data["diarization_status"], "failed")
        self.assertEqual(data["segments"], [
            {"start": 0.0, "end": 1.0, "text": "Hello brave", "speaker": None},
            {"start": 1.0, "end": 2.0, "text": "world!", "speaker": None},
        ])
        self.assertNotIn("raw_segments", data)

    def test_real_adapter_releases_model_before_diarizer_starts(self) -> None:
        holder = SimpleNamespace(model=None, model_path=None)
        model = Mock()
        mx = Mock(float32="float32")
        mx.synchronize.side_effect = lambda: self.events.append("synchronize")

        def clear_cache():
            self.assertIsNone(holder.model)
            self.assertIsNone(holder.model_path)
            self.events.append("clear_cache")

        mx.clear_cache.side_effect = clear_cache

        def load_model(path, *, dtype):
            self.events.append("load")
            self.assertEqual(path, str(self.model_dir))
            self.assertEqual(dtype, "float32")
            return model

        def native_transcribe(path, **options):
            self.events.append("infer")
            self.assertEqual(Path(path).read_bytes(), b"normalized fixture")
            self.assertIs(holder.model, model)
            self.assertEqual(options, {
                "path_or_hf_repo": str(self.model_dir), "task": "transcribe",
                "verbose": False, "fp16": False, "word_timestamps": True,
                "language": "en", "initial_prompt": "Terms",
            })
            return {"segments": copy.deepcopy(self.segments), "language": "en"}

        modules = {
            "mlx_whisper.transcribe": SimpleNamespace(
                ModelHolder=holder, transcribe=native_transcribe,
            ),
            "mlx_whisper.load_models": SimpleNamespace(load_model=load_model),
        }
        with (
            patch.object(whisper_mlx, "_mlx_core", return_value=mx),
            patch.object(whisper_mlx, "runtime_versions", return_value={}),
            patch.object(whisper_mlx, "importlib", SimpleNamespace(
                import_module=Mock(side_effect=modules.__getitem__),
            )),
        ):
            code, _, stderr, _, _, _ = self.invoke(
                "--diarize", "--language", "en", "--initial-prompt", "Terms",
                real_adapter=True,
            )
        self.assertIsNone(code)
        self.assertEqual(stderr, "")
        self.assertEqual(self.events, [
            "decode", "load", "infer", "synchronize", "clear_cache", "diarize",
        ])
        model.set_alignment_heads.assert_called_once_with(whisper_mlx.ALIGNMENT_HEADS)
        data = json.loads((self.run_dir() / "transcript.json").read_text())
        self.assertEqual(data["model_identity"], {
            **self.identity, "runtime_versions": {},
        })

    def test_invalid_options_fail_before_output_or_inference(self) -> None:
        cases = [

            (["--whisper-model", "large-v3"], "turbo"),
            (["--device", "cpu"], "auto or mps"),
            (["--device", "cuda"], "auto or mps"),
            (["--whisper-backend", "torch"], "requires --whisper-backend mlx"),
            (["--engine", "gigaam"], "require --engine whisper"),
            (["--engine", "gigaam", "--whisper-backend", "torch"],
             "require --engine whisper"),
        ]
        for options, message in cases:
            with (
                self.subTest(options=options),
                patch.object(whisper_mlx, "validate_model", return_value=self.identity),
                patch.object(whisper_mlx, "transcribe") as asr,
                patch.object(speakers_cli, "_decode") as decode,
                patch(
                    "local_transcriber.models.nemotron.installed_nemotron",
                ) as installed,
                redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit) as error,
            ):
                cli.main(self.args(*options))
            self.assertEqual(error.exception.code, 2)
            self.assertIn(message, stderr.getvalue())
            self.assertFalse(self.out_dir.exists())
            asr.assert_not_called()
            decode.assert_not_called()
            installed.assert_not_called()

    def test_validation_errors_fail_before_output_normalization_or_inference(self):
        failures = (ValueError("invalid local manifest"), OSError("unreadable model"))
        for failure in failures:
            with (
                self.subTest(failure=failure),
                patch.object(whisper_mlx, "validate_model", side_effect=failure),
                patch.object(whisper_mlx, "choose_device") as choose,
                patch.object(whisper_mlx, "transcribe") as asr,
                patch.object(speakers_cli, "_decode") as decode,
                redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit) as error,
            ):
                cli.main(self.args("--diarize"))
            self.assertEqual(error.exception.code, 2)
            self.assertIn(str(failure), stderr.getvalue())
            self.assertFalse(self.out_dir.exists())
            choose.assert_not_called()
            asr.assert_not_called()
            decode.assert_not_called()

    def test_missing_model_directory_rejects_without_runtime_or_output(self):
        with (
            patch.object(whisper_mlx, "choose_device") as choose,
            patch.object(whisper_mlx, "transcribe") as asr,
            patch.object(speakers_cli, "_decode") as decode,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            cli.main(self.args("--mlx-model-dir", str(self.root / "missing")))
        self.resolve_model_dir.assert_not_called()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("just install-whisper", stderr.getvalue())
        self.assertIn("existing local directory", stderr.getvalue())
        self.assertFalse(self.out_dir.exists())
        choose.assert_not_called()
        asr.assert_not_called()
        decode.assert_not_called()

    def test_explicit_torch_keeps_existing_metadata_keys(self):
        args = [str(self.source), "--whisper-backend", "torch",
                "--out-dir", str(self.out_dir)]
        self.assertEqual(cli.parse_args(args).whisper_backend, "torch")
        with (
            patch.object(cli.platform, "system", return_value="Darwin"),
            patch.object(cli.platform, "machine", return_value="arm64"),
            patch.object(cli, "choose_device", return_value="cpu"),
            patch.object(cli, "transcribe", return_value={
                "segments": copy.deepcopy(self.segments), "language": "en",
            }) as torch_asr,
            patch.object(whisper_mlx, "validate_model") as validate,
            patch.object(whisper_mlx, "choose_device") as choose,
            patch.object(whisper_mlx, "transcribe") as mlx_asr,
            redirect_stdout(io.StringIO()),
        ):
            cli.main(args)
        torch_asr.assert_called_once_with(self.source, "turbo", None, "cpu", None)
        validate.assert_not_called()
        choose.assert_not_called()
        mlx_asr.assert_not_called()
        run = self.run_dir(diarized=False)
        data = json.loads((run / "transcript.json").read_text())
        self.assertEqual(data["schema_version"], 2)
        self.assertEqual(data["engine"], "whisper")
        self.assertNotIn("whisper_backend", data)
        self.assertNotIn("model_identity", data)

    def test_apple_silicon_default_uses_managed_model_and_mlx_metadata(self):
        argv = [str(self.source), "--out-dir", str(self.out_dir)]
        self.assertIsNone(cli.parse_args(argv).whisper_backend)
        with (
            patch.object(cli.platform, "system", return_value="Darwin"),
            patch.object(cli.platform, "machine", return_value="arm64"),
        ):
            code, _, stderr, asr, decode, diarize = self.invoke(argv=argv)
        self.assertIsNone(code, stderr)
        self.resolve_model_dir.assert_called_once_with()
        asr.assert_called_once_with(self.source, self.model_dir, None, None)
        decode.assert_not_called()
        diarize.assert_not_called()
        run = self.run_dir(diarized=False)
        data = json.loads((run / "transcript.json").read_text())
        self.assert_metadata(data)
        self.assertEqual(data["requested_device"], "auto")

    def test_explicit_mlx_uses_managed_model_off_the_default_platform(self):
        with (
            patch.object(cli.platform, "system", return_value="Linux"),
            patch.object(cli.platform, "machine", return_value="x86_64"),
        ):
            code, _, stderr, asr, _, _ = self.invoke(argv=[
                str(self.source), "--whisper-backend", "mlx",
                "--out-dir", str(self.out_dir),
            ])
        self.assertIsNone(code, stderr)
        self.resolve_model_dir.assert_called_once_with()
        asr.assert_called_once_with(self.source, self.model_dir, None, None)

    def test_other_platform_defaults_route_only_to_optional_torch(self):
        for system, machine in (
            ("Darwin", "x86_64"), ("Linux", "arm64"),
            ("Linux", "x86_64"), ("Windows", "ARM64"),
        ):
            with (
                self.subTest(system=system, machine=machine),
                patch.object(cli.platform, "system", return_value=system),
                patch.object(cli.platform, "machine", return_value=machine),
                patch.object(cli, "choose_device", return_value="cpu") as choose,
                patch.object(cli, "transcribe", return_value={
                    "segments": [], "language": "en",
                }) as asr,
                patch.object(whisper_mlx, "choose_device") as mlx_choose,
                patch.object(whisper_mlx, "validate_model") as validate,
                redirect_stdout(io.StringIO()),
            ):
                cli.main([str(self.source), "--out-dir", str(self.out_dir)])
            choose.assert_called_once_with("auto")
            asr.assert_called_once_with(self.source, "turbo", None, "cpu", None)
            mlx_choose.assert_not_called()
            validate.assert_not_called()
        self.resolve_model_dir.assert_not_called()

    def test_default_cpu_request_requires_explicit_torch_before_model_lookup(self):
        with (
            patch.object(cli.platform, "system", return_value="Darwin"),
            patch.object(cli.platform, "machine", return_value="arm64"),
            patch.object(whisper_mlx, "validate_model") as validate,
            patch.object(whisper_mlx, "transcribe") as asr,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            cli.main([str(self.source), "--device", "cpu",
                      "--out-dir", str(self.out_dir)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--whisper-backend torch", stderr.getvalue())
        self.resolve_model_dir.assert_not_called()
        validate.assert_not_called()
        asr.assert_not_called()
        self.assertFalse(self.out_dir.exists())

    def test_missing_managed_model_never_falls_back_or_creates_output(self):
        self.resolve_model_dir.return_value = self.root / "missing-managed-model"
        with (
            patch.object(cli.platform, "system", return_value="Darwin"),
            patch.object(cli.platform, "machine", return_value="arm64"),
            patch.object(whisper_mlx, "choose_device") as choose,
            patch.object(whisper_mlx, "transcribe") as asr,
            patch(
                "socket.create_connection", side_effect=AssertionError("network"),
            ) as network,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            cli.main([str(self.source), "--out-dir", str(self.out_dir)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("just install-whisper", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertFalse(self.out_dir.exists())
        choose.assert_not_called()
        asr.assert_not_called()
        network.assert_not_called()

    def test_mlx_runtime_failure_never_falls_back_or_creates_output(self):
        with (
            patch.object(cli.platform, "system", return_value="Darwin"),
            patch.object(cli.platform, "machine", return_value="arm64"),
            patch.object(whisper_mlx, "validate_model", return_value=self.identity),
            patch.object(
                whisper_mlx, "choose_device", side_effect=ValueError("MLX unavailable"),
            ),
            patch.object(whisper_mlx, "transcribe") as asr,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            cli.main([str(self.source), "--out-dir", str(self.out_dir)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("MLX unavailable", stderr.getvalue())
        self.assertFalse(self.out_dir.exists())
        asr.assert_not_called()

    def test_model_resolution_error_is_actionable_before_output(self):
        self.resolve_model_dir.side_effect = ValueError("managed model missing")
        with (
            patch.object(cli.platform, "system", return_value="Darwin"),
            patch.object(cli.platform, "machine", return_value="arm64"),
            patch.object(whisper_mlx, "validate_model") as validate,
            patch.object(whisper_mlx, "transcribe") as asr,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            cli.main([str(self.source), "--out-dir", str(self.out_dir)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("managed model missing", stderr.getvalue())
        self.assertIn("just install-whisper", stderr.getvalue())
        self.assertFalse(self.out_dir.exists())
        validate.assert_not_called()
        asr.assert_not_called()

    def test_default_mlx_inference_error_never_retries_with_torch(self):
        with (
            patch.object(cli.platform, "system", return_value="Darwin"),
            patch.object(cli.platform, "machine", return_value="arm64"),
            patch.object(whisper_mlx, "validate_model", return_value=self.identity),
            patch.object(whisper_mlx, "choose_device", return_value="mps"),
            patch.object(
                whisper_mlx, "transcribe",
                side_effect=ValueError("MLX inference failed"),
            ) as asr,
            redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            cli.main([str(self.source), "--out-dir", str(self.out_dir)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("MLX inference failed", stderr.getvalue())
        asr.assert_called_once_with(self.source, self.model_dir, None, None)
        self.assertEqual(list(self.out_dir.rglob("transcript.*")), [])

    def test_missing_nemotron_rejects_before_output_or_asr(self):
        with (
            patch.object(whisper_mlx, "validate_model", return_value=self.identity),
            patch.object(whisper_mlx, "choose_device", return_value="mps"),
            patch.object(whisper_mlx, "transcribe") as asr,
            patch.object(speakers_cli, "_decode") as decode,
            patch("local_transcriber.models.nemotron.installed_nemotron",
                  side_effect=NemotronInstallError("missing install")),
            patch("local_transcriber.models.nemotron.install_nemotron") as installer,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            cli.main(self.args("--diarize"))
        self.assertEqual(error.exception.code, 2)
        self.assertIn("just install-nemotron", stderr.getvalue())
        self.assertFalse(self.out_dir.exists())
        asr.assert_not_called()
        decode.assert_not_called()
        installer.assert_not_called()

    def test_default_cli_without_site_packages_never_imports_heavy_dependencies(self):
        script = textwrap.dedent('''\
            import builtins
            import sys
            from pathlib import Path
            from types import ModuleType

            original_import = builtins.__import__
            forbidden = {"torch", "whisper", "numpy", "mlx", "mlx_whisper"}
            def guarded(name, *args, **kwargs):
                if name.split(".")[0] in forbidden:
                    raise AssertionError("heavy import: " + name)
                return original_import(name, *args, **kwargs)
            builtins.__import__ = guarded

            from local_transcriber import cli
            fake = ModuleType("local_transcriber.whisper_mlx")
            fake.validate_model = lambda path: {"model": "turbo"}
            fake.choose_device = lambda requested: "mps"
            def transcribe(path, model_dir, language, initial_prompt,
                           *, word_timestamps=False):
                assert word_timestamps is False
                return {"segments": [{"start": 0, "end": 1, "text": " Offline"}],
                        "language": "en", "model_identity": {"model": "turbo"}}
            fake.transcribe = transcribe
            sys.modules[fake.__name__] = fake
            def no_torch(*args, **kwargs):
                raise AssertionError("Torch CLI path selected")
            cli.choose_device = no_torch
            cli.transcribe = no_torch
            cli.platform.system = lambda: "Darwin"
            cli.platform.machine = lambda: "arm64"
            paths = ModuleType("local_transcriber.models.whisper_mlx")
            paths.resolve_model_dir = lambda: Path(sys.argv[2])
            sys.modules[paths.__name__] = paths
            cli.main([sys.argv[1], "--out-dir", sys.argv[3]])
            assert not (forbidden & set(sys.modules))
        ''')
        completed = subprocess.run(
            [sys.executable, "-S", "-c", script, str(self.source), str(self.model_dir),
             str(self.out_dir)],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        run = self.run_dir(diarized=False)
        data = json.loads((run / "transcript.json").read_text())
        self.assertEqual(data["whisper_backend"], "mlx")
        self.assertEqual(data["segments"], [
            {"start": 0.0, "end": 1.0, "text": "Offline"},
        ])


if __name__ == "__main__":
    unittest.main()
