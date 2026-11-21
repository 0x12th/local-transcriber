"""Managed MLX contracts with synthetic tensors only; no inference/downloads."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from local_transcriber import whisper_mlx as adapter
from local_transcriber.models import whisper_mlx as mi


def prepared(path: Path) -> Path:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(adapter.TURBO_CONFIG))
    save_file(
        {"tiny": np.array([0, 1, -2], dtype=np.float32)}, path / "weights.safetensors"
    )
    manifest = {
        "version": 1,
        "model": "turbo",
        "dtype": "float32",
        "source_checkpoint": "/absent/original.pt",
        "source_sha256": adapter.SOURCE_SHA256,
        "alignment_heads": adapter.ALIGNMENT,
        "versions": {},
        "sources": {},
        "files": {
            name: mi._digest(path / name)[1]
            for name in ("config.json", "weights.safetensors")
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


class InstallTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = prepared(self.root / "prepared")
        self.target = self.root / "target"

    def install(self):
        return mi.install_whisper_mlx(self.target, from_model_dir=self.source)

    def test_resolution_expands_and_resolves_without_download(self):
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")}):
            self.assertEqual(
                mi.resolve_model_dir(),
                self.root / "cache/local-transcriber/models" / mi.CACHE_NAME,
            )
            self.assertFalse((self.root / "cache").exists())
        with patch.dict(os.environ, {"HOME": str(self.root), "XDG_CACHE_HOME": ""}):
            self.assertEqual(
                mi.resolve_model_dir(),
                self.root / ".cache/local-transcriber/models" / mi.CACHE_NAME,
            )
            self.assertEqual(
                mi.resolve_model_dir(Path("~/explicit")), self.root / "explicit"
            )
        self.assertEqual(mi.resolve_model_dir(self.root / "a/../x"), self.root / "x")

    def test_import_preserves_manifest_without_source_pt_and_repeat_is_offline(self):
        with patch.object(mi, "_prepare_native", side_effect=AssertionError("network")):
            first = self.install()
            self.assertFalse(first.already_installed)
            self.assertEqual(
                (self.target / "manifest.json").read_bytes(),
                (self.source / "manifest.json").read_bytes(),
            )
            second = self.install()
            self.assertTrue(second.already_installed)
            alias = mi.install_whisper_mlx(
                self.target / ".." / "target", from_model_dir=self.source
            )
            self.assertTrue(alias.already_installed)
        self.assertEqual(list(self.root.glob(".target.*")), [])

    def test_migrated_audited_weights_are_offline_idempotent_without_import_flag(self):
        self.install()
        before = (self.target / "manifest.json").read_bytes()
        with (
            patch.object(
                mi,
                "AUDIT_ANCHOR_SHA256",
                mi._digest(self.target / "weights.safetensors")[1],
            ),
            patch.object(mi, "_prepare_native", side_effect=AssertionError("download")),
        ):
            self.assertTrue(mi.install_whisper_mlx(self.target).already_installed)
        self.assertEqual((self.target / "manifest.json").read_bytes(), before)

    def test_existing_different_and_corrupt_targets_are_preserved(self):
        self.install()
        original = (self.target / "weights.safetensors").read_bytes()
        for from_dir in (None, self.root / "missing"):
            with self.assertRaisesRegex(mi.WhisperMLXInstallError, "preserved"):
                mi.install_whisper_mlx(self.target, from_model_dir=from_dir)
        self.assertEqual((self.target / "weights.safetensors").read_bytes(), original)
        (self.target / "weights.safetensors").write_bytes(original + b"corrupt")
        with self.assertRaisesRegex(mi.WhisperMLXInstallError, "preserved"):
            self.install()
        self.assertTrue(
            (self.target / "weights.safetensors").read_bytes().endswith(b"corrupt")
        )

    def test_corrupt_prepared_and_changed_copy_never_publish(self):
        (self.source / "weights.safetensors").write_bytes(b"broken")
        with self.assertRaises(mi.WhisperMLXInstallError):
            self.install()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.glob(".target.*")), [])

    def test_copy_revalidated_against_original_manifest(self):
        copy = mi.shutil.copyfile

        def changing(src, dst):
            result = copy(src, dst)
            if Path(src).name == "manifest.json":
                data = json.loads(Path(dst).read_text())
                data["versions"]["injected"] = "1"
                Path(dst).write_text(json.dumps(data))
            return result

        with (
            patch.object(mi.shutil, "copyfile", side_effect=changing),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "changed"),
        ):
            self.install()
        self.assertFalse(self.target.exists())

    def test_symlink_target_and_default_symlink_are_not_followed(self):
        self.target.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(mi.WhisperMLXInstallError, "preserved"):
            self.install()
        self.assertTrue(self.target.is_symlink())
        cache_target = self.root / "cache/local-transcriber/models" / mi.CACHE_NAME
        cache_target.parent.mkdir(parents=True)
        cache_target.symlink_to(self.source, target_is_directory=True)
        with (
            patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")}),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "preserved"),
        ):
            mi.install_whisper_mlx(from_model_dir=self.source)

    def test_lock_parent_alias_and_root_target(self):
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        lock = self.root / ".target.install-lock"
        lock.mkdir()
        with self.assertRaisesRegex(mi.WhisperMLXInstallError, "locked"):
            mi.install_whisper_mlx(alias / "target", from_model_dir=self.source)
        self.assertTrue(lock.exists())
        # An existing directory is never replaced, even if it is the requested root.
        with self.assertRaisesRegex(mi.WhisperMLXInstallError, "preserved"):
            mi.install_whisper_mlx(self.root, from_model_dir=self.source)

    def test_publication_race_preserves_even_empty_directory(self):
        publish = mi._publish_no_replace

        def race(src, dst):
            dst.mkdir()
            publish(src, dst)

        with (
            patch.object(mi, "_publish_no_replace", side_effect=race),
            self.assertRaises(mi.WhisperMLXInstallError),
        ):
            self.install()
        self.assertEqual(list(self.target.iterdir()), [])
        self.assertEqual(list(self.root.glob(".target.*")), [])

    def test_partial_preparation_failure_cleans_owned_paths(self):
        def fail(workspace, package):
            (package / "partial").write_text("partial")
            raise OSError("interrupted")

        with (
            patch.object(mi, "_prepare_native", side_effect=fail),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "interrupted"),
        ):
            mi.install_whisper_mlx(self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.glob(".target.*")), [])

    def test_replaced_target_during_validation_is_rejected(self):
        self.install()
        validate = mi._validate

        def replace(target):
            result = validate(target)
            if target == self.target:
                target.rename(self.root / "old")
                target.mkdir()
            return result

        with (
            patch.object(mi, "_validate", side_effect=replace),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "changed"),
        ):
            self.install()

    def test_missing_guidance_is_actionable(self):
        with self.assertRaisesRegex(ValueError, "just install-whisper"):
            adapter.validate_model(self.root / "missing")


class NativeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.native = self.root / "native.safetensors"
        values = np.array([0, -0.0, 1, -2, 0.00006103515625, 65504], dtype=np.float16)
        self.tensors: dict[str, np.ndarray] = {
            f"tensor.{i}": values.reshape(2, 3) for i in range(586)
        }
        self.tensors["alignment_heads"] = np.array(
            [[2, 4], [2, 11], [3, 3], [3, 6], [3, 11], [3, 14]], dtype=np.int64
        )
        save_file(self.tensors, self.native)

    def test_exact_promotion_and_reject_wrong_precision(self):
        output = self.root / "f32.safetensors"
        mi._promote(self.native, output)
        with safe_open(output, framework="np") as result:
            names = result.keys()
            self.assertEqual(set(names), set(self.tensors) - {"alignment_heads"})
            for name in names:
                actual = result.get_tensor(name)
                self.assertEqual(actual.dtype, np.float32)
                self.assertEqual(actual.shape, (2, 3))
                self.assertEqual(
                    actual.tobytes(), self.tensors[name].astype(np.float32).tobytes()
                )
        self.tensors["tensor.0"] = np.ones(2, dtype=np.float32)
        save_file(self.tensors, self.native)
        with self.assertRaisesRegex(mi.WhisperMLXInstallError, "not F16"):
            mi._promote(self.native, self.root / "wrong")
        self.assertFalse((self.root / "wrong").exists())

    def test_download_pins_https_and_rejects_corruption_and_oversize(self):
        class Response(io.BytesIO):
            def geturl(self):
                return "https://cdn.example/file"

        for body, size, digest, ok in [
            (b"abc", 3, hashlib.sha256(b"abc").hexdigest(), True),
            (b"abc", 3, "bad", False),
            (b"abcd", 3, "bad", False),
            (b"ab", 3, "bad", False),
        ]:
            output = self.root / f"download-{len(list(self.root.iterdir()))}"
            with patch.object(mi, "urlopen", return_value=Response(body)) as request:
                if ok:
                    mi._download(output, "config.json", size, digest)
                    request.assert_called_once_with(
                        mi.SOURCE_URL + "/config.json", timeout=30
                    )
                else:
                    with self.assertRaises(mi.WhisperMLXInstallError):
                        mi._download(output, "config.json", size, digest)
        response = Response(b"abc")
        with (
            patch.object(response, "geturl", return_value="http://bad.example"),
            patch.object(mi, "urlopen", return_value=response),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "HTTPS"),
        ):
            mi._download(self.root / "insecure", "config.json", 3, "bad")

    def test_public_source_pins_are_fixed(self):
        self.assertEqual(mi.SOURCE_REPO, "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(mi.SOURCE_REVISION, "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb")
        self.assertEqual(mi.SOURCE_SIZE, 1613977612)
        self.assertEqual(
            mi.SOURCE_SHA256,
            "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6",
        )
        self.assertEqual(mi.CONFIG_SIZE, 268)
        self.assertEqual(
            mi.CONFIG_SHA256,
            "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379",
        )
        self.assertEqual(
            mi.AUDIT_ANCHOR_SHA256,
            "eca54b6c48edead3ea77a0fcbc540c9cf93b6d3e216ca508408ea8210ac6b722",
        )

    def test_download_deadline_and_interruption_never_publish(self):
        class Response(io.BytesIO):
            def geturl(self):
                return "https://cdn.example/file"

        with (
            patch.object(mi, "urlopen", return_value=Response(b"abc")),
            patch.object(mi.time, "monotonic", side_effect=[0, 1801]),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "30 minutes"),
        ):
            mi._download(self.root / "deadline", "config.json", 3, "unused")

        class Interrupted(Response):
            def read(self, size: int | None = -1, /) -> bytes:
                raise OSError("connection interrupted")

        with (
            patch.object(mi, "urlopen", return_value=Interrupted()),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "connection interrupted"),
        ):
            mi.install_whisper_mlx(self.root / "interrupted")
        self.assertFalse((self.root / "interrupted").exists())
        self.assertEqual(list(self.root.glob(".interrupted.*")), [])

    def test_wrong_architecture_and_wrong_promoted_hash_never_publish(self):
        def download(output, name, size, sha):
            output.write_bytes(
                self.native.read_bytes()
                if name == "weights.safetensors"
                else json.dumps(adapter.TURBO_CONFIG).encode()
            )

        with (
            patch.object(mi, "_download", side_effect=download),
            self.assertRaisesRegex(mi.WhisperMLXInstallError, "audited checkpoint"),
        ):
            mi.install_whisper_mlx(self.root / "wrong-output")
        self.assertFalse((self.root / "wrong-output").exists())

        def quantized(output, name, size, sha):
            output.write_text(
                json.dumps({**adapter.TURBO_CONFIG, "quantization": {"bits": 4}})
            )

        with (
            patch.object(mi, "_download", side_effect=quantized),
            self.assertRaisesRegex(
                mi.WhisperMLXInstallError, "architecture or quantization"
            ),
        ):
            mi.install_whisper_mlx(self.root / "quantized")
        self.assertFalse((self.root / "quantized").exists())

    def test_pinned_native_flow_manifest_and_idempotence(self):
        native_bytes = self.native.read_bytes()
        config_bytes = json.dumps(adapter.TURBO_CONFIG).encode()

        def download(output, name, size, sha):
            body = native_bytes if name == "weights.safetensors" else config_bytes
            self.assertEqual(
                size,
                mi.SOURCE_SIZE if name == "weights.safetensors" else mi.CONFIG_SIZE,
            )
            self.assertEqual(
                sha,
                mi.SOURCE_SHA256 if name == "weights.safetensors" else mi.CONFIG_SHA256,
            )
            output.write_bytes(body)

        target = self.root / "installed"
        expected_weights = self.root / "expected.safetensors"
        mi._promote(self.native, expected_weights)
        anchor_patch = patch.object(
            mi, "AUDIT_ANCHOR_SHA256", mi._digest(expected_weights)[1]
        )
        anchor_patch.start()
        self.addCleanup(anchor_patch.stop)
        with patch.object(mi, "_download", side_effect=download):
            first = mi.install_whisper_mlx(target)
        self.assertEqual(first.identity["source_sha256"], mi.SOURCE_SHA256)
        self.assertEqual(
            first.identity["sources"]["lineage"]["openai_checkpoint_sha256"],
            adapter.SOURCE_SHA256,
        )
        self.assertEqual(first.identity["alignment_heads"], adapter.ALIGNMENT)
        self.assertEqual(first.identity["dtype"], "float32")
        with patch.object(mi, "_download", side_effect=AssertionError("network")):
            self.assertTrue(mi.install_whisper_mlx(target).already_installed)
        manifest = json.loads((target / "manifest.json").read_text())
        manifest["sources"]["revision"] = "wrong"
        (target / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            adapter.validate_model(target)

    def test_import_and_resolution_are_stdlib_only(self):
        script = """
import sys
from importlib.abc import MetaPathFinder
class Guard(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'numpy', 'safetensors', 'torch', 'mlx', 'mlx_whisper', 'whisper',
        } or fullname in {
            'local_transcriber.models.installer',
            'local_transcriber.models.validation',
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
def audit(event, args):
    if event.startswith('socket.') or event == 'subprocess.Popen':
        raise AssertionError(event)
sys.addaudithook(audit)
from local_transcriber.models.whisper_mlx import resolve_model_dir
assert resolve_model_dir().name == 'whisper-turbo-mlx-f32-v1'
"""
        result = subprocess.run(
            [sys.executable, "-S", "-c", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
