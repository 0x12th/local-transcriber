from __future__ import annotations

import builtins
import copy
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks import prepare_mlx
from local_transcriber import whisper_mlx as adapter


def write_weights(path: Path, dtype: str = "F32") -> None:
    header = json.dumps(
        {
            "encoder.conv1.weight": {
                "dtype": dtype,
                "shape": [1],
                "data_offsets": [0, 4],
            },
        }
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)


def make_model(root: Path) -> dict:
    (root / "config.json").write_text(json.dumps(adapter.TURBO_CONFIG))
    write_weights(root / "weights.safetensors")
    manifest = {
        "version": 1,
        "model": "turbo",
        "dtype": "float32",
        "source_checkpoint": "/audited/large-v3-turbo.pt",
        "source_sha256": adapter.SOURCE_SHA256,
        "alignment_heads": adapter.ALIGNMENT.copy(),
        "files": {
            name: adapter.sha256_file(root / name)
            for name in ("config.json", "weights.safetensors")
        },
        "versions": {"mlx": "0.32.4", "mlx-whisper": "0.4.3"},
        "sources": prepare_mlx.SOURCES.copy(),
    }
    (root / adapter.MANIFEST_NAME).write_text(json.dumps(manifest))
    return manifest


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = make_model(self.root)

    def save_manifest(self):
        (self.root / adapter.MANIFEST_NAME).write_text(json.dumps(self.manifest))

    def test_identity_and_manifest_hash_without_runtime_imports(self):
        with patch.object(adapter.importlib, "import_module") as imports:
            identity = adapter.validate_model(self.root)
        imports.assert_not_called()
        self.assertEqual(identity["engine"], "whisper-mlx")
        self.assertEqual(identity["model_dir"], str(self.root.resolve()))
        self.assertEqual(identity["source_sha256"], adapter.SOURCE_SHA256)
        self.assertEqual(identity["alignment_heads"], adapter.ALIGNMENT)
        self.assertEqual(identity["files"], self.manifest["files"])
        self.assertEqual(
            identity["manifest_sha256"],
            adapter.sha256_file(self.root / adapter.MANIFEST_NAME),
        )

    def test_manifest_cannot_override_validated_identity_or_local_path(self):
        self.manifest.update(
            {"model_dir": "remote/model", "engine": "wrong", "manifest_sha256": "wrong"}
        )
        self.save_manifest()
        identity = adapter.validate_model(self.root)
        self.assertEqual(identity["model_dir"], str(self.root.resolve()))
        self.assertEqual(identity["engine"], "whisper-mlx")
        self.assertEqual(
            identity["manifest_sha256"],
            adapter.sha256_file(self.root / adapter.MANIFEST_NAME),
        )

    def test_missing_files_or_remote_identifier_fail_before_import(self):
        for name in ("config.json", "weights.safetensors", adapter.MANIFEST_NAME):
            with self.subTest(name=name):
                path = self.root / name
                content = path.read_bytes()
                path.unlink()
                with (
                    patch.object(adapter.importlib, "import_module") as imports,
                    self.assertRaises(ValueError),
                ):
                    adapter.transcribe(Path("unread.wav"), self.root, None, None)
                imports.assert_not_called()
                path.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "local directory"):
            adapter.validate_model(self.root / "mlx-community/whisper-turbo")

    def test_changed_files_and_invalid_manifests(self):
        original = copy.deepcopy(self.manifest)
        for field, value in (
            ("version", True),
            ("version", 2),
            ("model", "large-v3"),
            ("dtype", "float16"),
            ("source_sha256", "a" * 64),
            ("alignment_heads", {}),
            ("files", {}),
            ("versions", None),
            ("source_checkpoint", ""),
            ("sources", None),
        ):
            with self.subTest(field=field, value=value):
                self.manifest = {**original, field: value}
                self.save_manifest()
                with self.assertRaises(ValueError):
                    adapter.validate_model(self.root)
        self.manifest = original
        self.save_manifest()
        with (self.root / "weights.safetensors").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            adapter.validate_model(self.root)

    def test_unsupported_configs_and_storage_dtype_even_with_matching_hashes(self):
        for config in (
            {**adapter.TURBO_CONFIG, "quantization": {}},
            {**adapter.TURBO_CONFIG, "n_text_layer": 32},
            {**adapter.TURBO_CONFIG, "n_text_layer": 4.0},
            {**adapter.TURBO_CONFIG, "extra": True},
        ):
            with self.subTest(config=config):
                (self.root / "config.json").write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "unquantized turbo"):
                    adapter.validate_model(self.root)
        (self.root / "config.json").write_text(json.dumps(adapter.TURBO_CONFIG))
        write_weights(self.root / "weights.safetensors", "F16")
        with self.assertRaisesRegex(ValueError, "float32"):
            adapter.validate_model(self.root)

    def test_malformed_files(self):
        for name in ("config.json", "weights.safetensors", adapter.MANIFEST_NAME):
            with self.subTest(name=name):
                original = (self.root / name).read_bytes()
                (self.root / name).write_bytes(b"not json")
                with self.assertRaises(ValueError):
                    adapter.validate_model(self.root)
                (self.root / name).write_bytes(original)

    def test_module_import_is_light(self):
        code = """
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'whisper', 'mlx', 'mlx_whisper', 'numpy'}:
        raise AssertionError(name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from local_transcriber import whisper_mlx
"""
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        make_model(self.root)
        self.holder = SimpleNamespace(model=None, model_path=None)
        self.events = []
        self.models = []
        self.result: dict = {
            "text": " Hello world!",
            "language": "en",
            "segments": [
                {
                    "start": 0.2,
                    "end": 1.0,
                    "text": " Hello world!",
                    "words": [
                        {"word": " Hello", "start": 0.06, "end": 0.5},
                        {"word": " world!", "start": 0.5, "end": 1.14},
                    ],
                }
            ],
        }
        self.native = Mock(side_effect=lambda *a, **kw: copy.deepcopy(self.result))
        self.loader = Mock(side_effect=self.load)
        self.mx = SimpleNamespace(
            float32=object(),
            metal=SimpleNamespace(is_available=lambda: True),
            eval=Mock(),
            synchronize=lambda: self.release_event("sync"),
            clear_cache=lambda: self.release_event("clear"),
        )
        self.mx.gpu = object()
        self.mx.default_device = lambda: self.mx.gpu
        self.modules = {
            "mlx.core": self.mx,
            "mlx_whisper.transcribe": SimpleNamespace(
                ModelHolder=self.holder, transcribe=self.native
            ),
            "mlx_whisper.load_models": SimpleNamespace(load_model=self.loader),
        }
        for patcher in (
            patch.object(adapter.platform, "system", return_value="Darwin"),
            patch.object(adapter.platform, "machine", return_value="arm64"),
            patch.object(adapter.importlib, "import_module", side_effect=self.module),
            patch.object(adapter, "runtime_versions", return_value={"mlx": "future"}),
            patch.object(
                adapter.gc, "collect", side_effect=lambda: self.release_event("gc")
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def module(self, name):
        self.assertNotIn(name.split(".")[0], ("torch", "whisper"))
        return self.modules[name]

    def load(self, path, *, dtype):
        self.assertEqual(path, str(self.root.resolve()))
        self.assertIs(dtype, self.mx.float32)
        self.assertIsNone(self.holder.model)
        model = SimpleNamespace(set_alignment_heads=Mock(), parameters=lambda: [])
        self.models.append(model)
        return model

    def release_event(self, event):
        self.assertIsNone(self.holder.model)
        self.assertIsNone(self.holder.model_path)
        self.events.append(event)

    def run_transcribe(self, language=None, prompt=None, words=False):
        return adapter.transcribe(
            Path("not-read-by-adapter.wav"),
            self.root,
            language,
            prompt,
            word_timestamps=words,
        )

    def test_native_words_times_prompt_fp32_and_release(self):
        real_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("torch", "whisper"):
                raise AssertionError(f"Inference imported {name}")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=guarded):
            result = self.run_transcribe("en", "Names: Ada", words=True)
        self.assertEqual(result["segments"], self.result["segments"])
        words = result["segments"][0]["words"]
        self.assertEqual("".join(w["word"] for w in words), result["text"])
        self.native.assert_called_once_with(
            "not-read-by-adapter.wav",
            path_or_hf_repo=str(self.root.resolve()),
            task="transcribe",
            verbose=False,
            fp16=False,
            word_timestamps=True,
            language="en",
            initial_prompt="Names: Ada",
        )
        self.models[0].set_alignment_heads.assert_called_once_with(
            adapter.ALIGNMENT_HEADS
        )
        self.assertEqual(self.events, ["gc", "sync", "clear"])
        self.assertEqual(
            result["model_identity"]["runtime_versions"], {"mlx": "future"}
        )

    def test_default_decoding_options_left_upstream_and_no_dummy_words(self):
        self.result["segments"][0].pop("words")
        result = self.run_transcribe()
        self.assertNotIn("words", result["segments"][0])
        self.assertEqual(
            self.native.call_args.kwargs,
            {
                "path_or_hf_repo": str(self.root.resolve()),
                "task": "transcribe",
                "verbose": False,
                "fp16": False,
                "word_timestamps": False,
            },
        )

    def test_cleanup_on_load_alignment_eval_and_inference_failure(self):
        for stage in ("load", "alignment", "eval", "inference"):
            with self.subTest(stage=stage):
                self.events.clear()
                self.loader.side_effect = self.load
                self.mx.eval.side_effect = None
                self.native.side_effect = None
                if stage == "load":
                    self.loader.side_effect = RuntimeError(stage)
                elif stage == "alignment":

                    def fail_alignment(*a, **kw):
                        model = self.load(*a, **kw)
                        model.set_alignment_heads.side_effect = RuntimeError(
                            "alignment"
                        )
                        return model

                    self.loader.side_effect = fail_alignment
                elif stage == "eval":
                    self.mx.eval.side_effect = RuntimeError(stage)
                else:
                    self.native.side_effect = RuntimeError(stage)
                with self.assertRaisesRegex(RuntimeError, stage):
                    self.run_transcribe()
                self.assertEqual(self.events, ["gc", "sync", "clear"])

    def test_busy_foreign_cache_is_not_clobbered(self):
        foreign = object()
        self.holder.model = foreign
        self.holder.model_path = "foreign"
        with self.assertRaisesRegex(ValueError, "cache is busy"):
            self.run_transcribe()
        self.assertIs(self.holder.model, foreign)
        self.assertEqual(self.holder.model_path, "foreign")
        self.loader.assert_not_called()
        self.assertEqual(self.events, [])

    def test_concurrent_calls_are_serialized_through_release(self):
        entered, release, second_started = (threading.Event() for _ in range(3))
        errors = []
        seen = []

        def native(*args, **kwargs):
            seen.append(self.holder.model)
            if len(seen) == 1:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test timed out")
            return copy.deepcopy(self.result)

        def call(second=False):
            if second:
                second_started.set()
            try:
                self.run_transcribe()
            except Exception as error:
                errors.append(error)

        self.native.side_effect = native
        first = threading.Thread(target=call)
        second = threading.Thread(target=call, args=(True,))
        first.start()
        try:
            self.assertTrue(entered.wait(5))
            second.start()
            self.assertTrue(second_started.wait(5))
            self.assertEqual(self.loader.call_count, 1)
        finally:
            release.set()
            first.join(5)
            if second.ident is not None:
                second.join(5)
        self.assertFalse(first.is_alive() or second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(seen), 2)
        self.assertIsNot(seen[0], seen[1])
        self.assertEqual(self.events, ["gc", "sync", "clear"] * 2)

    def test_device_and_platform_rejection_before_load(self):
        for device in ("cpu", "cuda", "gpu", ""):
            with (
                self.subTest(device=device),
                self.assertRaisesRegex(ValueError, "auto"),
            ):
                adapter.choose_device(device)
        for system, machine in (("Linux", "arm64"), ("Darwin", "x86_64")):
            with (
                patch.object(adapter.platform, "system", return_value=system),
                patch.object(adapter.platform, "machine", return_value=machine),
                self.assertRaisesRegex(ValueError, "Apple Silicon"),
            ):
                self.run_transcribe()
        self.mx.default_device = lambda: "cpu"
        with self.assertRaisesRegex(ValueError, "CPU is unverified"):
            self.run_transcribe()
        self.mx.default_device = lambda: self.mx.gpu
        self.mx.metal.is_available = lambda: False
        with self.assertRaisesRegex(ValueError, "Metal GPU"):
            self.run_transcribe()
        self.loader.assert_not_called()

    def test_supported_device_and_missing_dependencies(self):
        for device in ("auto", "mps"):
            self.assertEqual(adapter.choose_device(device), "mps")
        for missing in (
            "mlx.core",
            "mlx_whisper.transcribe",
            "mlx_whisper.load_models",
        ):

            def import_missing(name, missing=missing):
                if name == missing:
                    raise ModuleNotFoundError(name)
                return self.module(name)

            with (
                patch.object(
                    adapter.importlib, "import_module", side_effect=import_missing
                ),
                self.assertRaisesRegex(ValueError, "--extra whisper-mlx"),
            ):
                self.run_transcribe()
        self.loader.assert_not_called()


class PreparationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint = self.root / "turbo.pt"
        self.checkpoint.write_bytes(b"synthetic trusted checkpoint")
        self.digest = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.output = self.root / "converted"

    def test_wrong_checkpoint_rejected_before_torch_load(self):
        with patch.object(builtins, "__import__", wraps=builtins.__import__) as imports:
            with self.assertRaisesRegex(ValueError, "SHA256"):
                prepare_mlx.prepare(self.checkpoint, self.output)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                prepare_mlx._convert(self.checkpoint, self.root)
        self.assertFalse(any(c.args[0] == "torch" for c in imports.call_args_list))
        self.assertFalse(self.output.exists())

    def test_build_manifest_requires_trusted_source_and_alignment(self):
        make_model(self.root)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            prepare_mlx.build_manifest(self.checkpoint, self.root)
        with patch.object(prepare_mlx, "SOURCE_SHA256", self.digest):
            with self.assertRaisesRegex(ValueError, "Alignment"):
                prepare_mlx.build_manifest(
                    self.checkpoint, self.root, alignment_heads=b"bad"
                )
            manifest = prepare_mlx.build_manifest(self.checkpoint, self.root)
        self.assertEqual(manifest["source_sha256"], self.digest)
        self.assertEqual(manifest["source_checkpoint"], str(self.checkpoint))
        self.assertEqual(manifest["alignment_heads"], adapter.ALIGNMENT)
        self.assertEqual(set(manifest["files"]), {"config.json", "weights.safetensors"})

    def test_exclusive_destination_and_staging_failure(self):
        self.output.mkdir()
        marker = self.output / "keep"
        marker.write_text("user file")
        with (
            patch.object(prepare_mlx, "_convert") as convert,
            self.assertRaisesRegex(ValueError, "already exists"),
        ):
            prepare_mlx.prepare(self.checkpoint, self.output)
        convert.assert_not_called()
        self.assertEqual(marker.read_text(), "user file")
        with (
            patch.object(prepare_mlx, "SOURCE_SHA256", self.digest),
            patch.object(prepare_mlx, "_convert", side_effect=RuntimeError("failed")),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            prepare_mlx.prepare(self.checkpoint, self.root / "failed")
        self.assertFalse((self.root / "failed").exists())
        self.assertFalse(list(self.root.glob(".mlx-convert-*")))

    def test_staged_publication_does_not_replace_concurrent_destination(self):
        def convert(checkpoint, staging):
            make_model(staging)
            self.output.mkdir()
            (self.output / "keep").write_text("concurrent creator")

        with (
            patch.object(prepare_mlx, "SOURCE_SHA256", self.digest),
            patch.object(prepare_mlx, "_convert", side_effect=convert),
            self.assertRaises(FileExistsError),
        ):
            prepare_mlx.prepare(self.checkpoint, self.output)
        self.assertEqual(list(self.output.iterdir()), [self.output / "keep"])

    def test_conversion_remap_alignment_and_safe_torch_load(self):
        class Array:
            def __init__(self, ndim):
                self.ndim = ndim
                self.swaps = []

            def swapaxes(self, first, second):
                self.swaps.append((first, second))
                return self

        class Tensor:
            def __init__(self, array):
                self.array = array
                self.promoted = False

            def float(self):
                self.promoted = True
                return self

            def numpy(self):
                return self.array

        conv = Tensor(Array(3))
        mlp = Tensor(Array(2))
        mlp2 = Tensor(Array(2))
        state = {
            "encoder.positional_embedding": object(),
            "encoder.conv1.weight": conv,
            "decoder.blocks.0.mlp.0.weight": mlp,
            "decoder.blocks.0.mlp.2.weight": mlp2,
        }

        def load(stream, **kwargs):
            self.assertEqual(stream.tell(), 0)
            self.assertEqual(stream.read(), self.checkpoint.read_bytes())
            self.assertEqual(kwargs, {"map_location": "cpu", "weights_only": True})
            return {
                "dims": {
                    k: v for k, v in adapter.TURBO_CONFIG.items() if k != "model_type"
                },
                "model_state_dict": state,
            }

        def save(weights, path):
            self.assertEqual(
                set(weights),
                {
                    "encoder.conv1.weight",
                    "decoder.blocks.0.mlp1.weight",
                    "decoder.blocks.0.mlp2.weight",
                },
            )
            write_weights(Path(path))

        modules = {
            "numpy": SimpleNamespace(ascontiguousarray=lambda x: x),
            "torch": SimpleNamespace(load=Mock(side_effect=load)),
            "whisper": SimpleNamespace(
                _ALIGNMENT_HEADS={"turbo": adapter.ALIGNMENT_HEADS}
            ),
            "safetensors.numpy": SimpleNamespace(save_file=save),
        }
        with (
            patch.object(prepare_mlx, "SOURCE_SHA256", self.digest),
            patch.object(adapter, "SOURCE_SHA256", self.digest),
            patch.object(
                prepare_mlx.importlib, "import_module", side_effect=modules.__getitem__
            ),
        ):
            prepare_mlx.prepare(self.checkpoint, self.output)
        self.assertTrue(all(t.promoted for t in (conv, mlp, mlp2)))
        self.assertEqual(conv.array.swaps, [(1, 2)])
        self.assertEqual(mlp.array.swaps, [])
        manifest = json.loads((self.output / adapter.MANIFEST_NAME).read_text())
        self.assertEqual(manifest["alignment_heads"], adapter.ALIGNMENT)
        self.assertEqual(manifest["source_sha256"], self.digest)
        modules["torch"].load.assert_called_once()

    def test_successful_publication(self):
        with (
            patch.object(prepare_mlx, "SOURCE_SHA256", self.digest),
            patch.object(
                prepare_mlx, "_convert", side_effect=lambda c, p: make_model(p)
            ),
        ):
            prepare_mlx.prepare(self.checkpoint, self.output)
        self.assertEqual(adapter.validate_model(self.output)["dtype"], "float32")
        self.assertFalse(list(self.root.glob(".mlx-convert-*")))


if __name__ == "__main__":
    unittest.main()
