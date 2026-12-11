"""Exercise v4 install, pinning and runtime routing without real model downloads."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from local_transcriber import gigaam, models_cli
from local_transcriber.models import gigaam_v4 as v4
from local_transcriber.models import validation as v3
from local_transcriber.models.installer import ModelInstallError
from tests.test_model_installer import FakeResponse


class GigaamV4InstallTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = self.enterContext(patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)))
        env.pop("GIGAAM_MODEL_DIR", None)
        self.target = v4.managed_cache_dir()
        self.data = {file.name: file.name.encode() for file in v4.FILES}
        self.enterContext(patch.object(v4, "FILES", tuple(
            v3.FileSpec(name, len(data), hashlib.sha256(data).hexdigest())
            for name, data in self.data.items()
        )))
        self.enterContext(patch.object(v4, "urlopen", side_effect=self._response))
        self.urls: list[str] = []
        self.reads: list[int] = []
        self.runtime = self.enterContext(patch.object(
            v4, "_open_runtime", return_value=(object(), object(), object()),
        ))

    def _response(self, url: str, *, timeout: int) -> FakeResponse:
        self.assertEqual(timeout, 30)
        self.urls.append(url)
        return FakeResponse(self.data[url.rsplit("/", 1)[1]], self.reads)

    def test_default_install_and_repeat_leave_existing_v3_in_place(self) -> None:
        old = v3.managed_cache_dir()
        old.mkdir(parents=True)
        legacy = old / "existing.txt"
        legacy.write_text("v3 files stay untouched")
        with (
            patch.dict(os.environ, GIGAAM_MODEL_DIR=str(old)),
            redirect_stdout(StringIO()) as first,
        ):
            models_cli.main(["install", "gigaam"])
        self.assertIn(f"Installed: {self.target}", first.getvalue())
        self.assertIn("Profile: v4_e2e_rnnt; verification: pinned", first.getvalue())
        self.assertEqual(self.urls, [f"{v4.SOURCE_URL}/{name}" for name in self.data])
        manifest = self.target / v3.MANIFEST_NAME
        self.assertEqual(json.loads(manifest.read_text())["revision"], v4.REVISION)
        before = {
            p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in self.target.iterdir()
        }
        result = v4.install_model()
        self.assertTrue(result.already_installed)
        self.assertEqual(result.model_dir, self.target)
        self.assertEqual(len(self.urls), len(self.data))
        self.assertEqual(self.runtime.call_count, 2)
        self.assertEqual(
            before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                     for p in self.target.iterdir()}
        )
        self.assertEqual(legacy.read_text(), "v3 files stay untouched")
        self.assertCountEqual(self.target.parent.iterdir(), (old, self.target))

    def test_bad_download_never_loads_ort_or_publishes(self) -> None:
        for suffix, reason in ((b"", "wrong size"), (b"!", "SHA-256 mismatch")):
            with self.subTest(reason=reason):
                self.data[v4.ENCODER] = b"?" * (len(v4.ENCODER) - 1) + suffix
                with self.assertRaisesRegex(ModelInstallError, reason):
                    v4.install_model()
                self.runtime.assert_not_called()
                self.assertEqual(list(self.target.parent.iterdir()), [])

    def test_corrupt_existing_files_are_neither_executed_nor_replaced(self) -> None:
        v4.install_model()
        self.runtime.reset_mock()
        self.urls.clear()
        encoder = self.target / v4.ENCODER
        encoder.write_bytes(b"!" * len(self.data[v4.ENCODER]))
        with self.assertRaisesRegex(ModelInstallError, "Existing target preserved"):
            v4.install_model()
        self.assertEqual(encoder.read_bytes(), b"!" * len(self.data[v4.ENCODER]))
        with (
            patch.object(gigaam, "GigaAMEngine") as v3_ctor,
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
        ):
            gigaam.open_engine()
        v3_ctor.assert_not_called()
        self.runtime.assert_not_called()
        self.assertEqual(self.urls, [])

    def test_default_never_selects_v3_without_an_explicit_override(self) -> None:
        legacy = v3.managed_cache_dir()
        legacy.mkdir(parents=True)
        with (
            patch.object(gigaam, "GigaAMEngine") as v3_ctor,
            patch.object(gigaam, "V4Engine") as v4_ctor,
        ):
            with self.assertRaisesRegex(ValueError, "just install-gigaam"):
                gigaam.open_engine()
            v3_ctor.assert_not_called()
            v4_ctor.assert_not_called()
            self.target.mkdir()
            self.assertIs(gigaam.open_engine(), v4_ctor.return_value)
            v4_ctor.assert_called_once_with(self.target, threads=0)
            v4_ctor.reset_mock()
            (self.target / v4.ENCODER).touch()
            with (
                patch.dict(os.environ, GIGAAM_MODEL_DIR=str(legacy)),
                patch.object(Path, "iterdir", side_effect=PermissionError),
            ):
                self.assertIs(gigaam.open_engine(), v3_ctor.return_value)
                self.assertIs(gigaam.open_engine(self.target), v4_ctor.return_value)
            v3_ctor.assert_called_once_with(legacy, threads=0)
            v4_ctor.assert_called_once_with(self.target, threads=0)

    def test_partial_explicit_v4_is_not_treated_as_legacy_v3(self) -> None:
        self.target.mkdir(parents=True)
        (self.target / v4.ADVANCE).touch()
        with (
            patch.dict(os.environ, GIGAAM_MODEL_DIR=""),
            patch.object(gigaam, "GigaAMEngine") as v3_ctor,
        ):
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                gigaam.open_engine()
            with self.assertRaisesRegex(ValueError, "Missing GigaAM v4 model file"):
                gigaam.open_engine(self.target)
            v3_ctor.assert_not_called()
            self.runtime.assert_not_called()
            self.assertEqual(self.urls, [])

    def test_explicit_mixed_directory_requires_separate_folders(self) -> None:
        self.target.mkdir(parents=True)
        for file in v3.BUNDLE.files:
            (self.target / file.name).touch()
        (self.target / v4.ENCODER).touch()
        with (
            patch.object(gigaam, "GigaAMEngine") as v3_ctor,
            patch.object(gigaam, "V4Engine") as v4_ctor,
            self.assertRaisesRegex(ValueError, "select separate model directories"),
        ):
            gigaam.open_engine(self.target)
        v3_ctor.assert_not_called()
        v4_ctor.assert_not_called()
