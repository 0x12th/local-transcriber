import sys
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from local_transcriber.gigaam.audio import SAMPLE_RATE
from local_transcriber.gigaam.v4 import V4Engine


class V4InferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lengths = np.array([1], dtype=np.int64)
        self.projected = np.zeros((1, 1, 1, 320), dtype=np.float32)
        self.encoder = Mock()
        self.encoder.run.return_value = [self.lengths, self.projected]
        self.advance = Mock()
        self.set_tokens([-1, 0, 2, 2, -1, 3, -1])
        self.tokenizer = Mock()
        self.tokenizer.get_piece_size.return_value = 4
        self.tokenizer.decode.return_value = "Привет."
        self.model = SimpleNamespace(
            PROFILE="v4_e2e_rnnt",
            load_model_directory=Mock(
                return_value=(self.encoder, self.advance, self.tokenizer)
            ),
            managed_cache_dir=Mock(return_value=Path("managed-v4")),
            model_identity=Mock(return_value={"profile": "v4_e2e_rnnt"}),
        )

    def make_engine(self, model_dir: Path | None = None, threads: int = 0) -> V4Engine:
        with patch.dict(
            sys.modules, {"local_transcriber.models.gigaam_v4": self.model}
        ):
            return V4Engine(model_dir, threads=threads)

    def set_tokens(self, ids: list[int]) -> None:
        self.advance.run.return_value = [np.array(ids, dtype=np.int64)[:, None, None]]

    def test_explicit_directory_and_threads_are_forwarded(self) -> None:
        root = Path("explicit-v4")
        engine = self.make_engine(root, threads=2)
        self.model.load_model_directory.assert_called_once_with(root, threads=2)
        self.model.managed_cache_dir.assert_not_called()
        self.model.model_identity.assert_called_once_with(root)
        self.assertEqual(engine.model_dir, root)
        self.assertEqual(engine.model_identity, {"profile": "v4_e2e_rnnt"})
        self.assertEqual(engine.profile, "v4_e2e_rnnt")

    def test_omitted_directory_uses_v4_managed_cache(self) -> None:
        engine = self.make_engine()
        self.model.managed_cache_dir.assert_called_once_with()
        self.model.load_model_directory.assert_called_once_with(
            Path("managed-v4"), threads=0
        )
        self.assertEqual(engine.model_dir, Path("managed-v4"))

    def test_named_graph_io_and_decode_preserve_token_order_and_repeats(self) -> None:
        engine = self.make_engine()
        self.assertEqual(engine.transcribe_wave(np.zeros(640, np.float32)), "Привет.")

        self.encoder.run.assert_called_once()
        outputs, inputs = self.encoder.run.call_args.args
        self.assertEqual(outputs, ["encoded_len", "head_outputs"])
        self.assertEqual(set(inputs), {"audio_signal", "length"})
        features = inputs["audio_signal"]
        self.assertEqual(features.shape, (1, 64, 3))
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_allclose(features, np.log(1e-9))
        self.assertEqual(inputs["length"].dtype, np.int64)
        np.testing.assert_array_equal(inputs["length"], [3])

        self.advance.run.assert_called_once()
        outputs, inputs = self.advance.run.call_args.args
        self.assertEqual(outputs, ["tokens"])
        self.assertEqual(set(inputs), {"projected", "lengths"})
        self.assertIs(inputs["projected"], self.projected)
        self.assertIs(inputs["lengths"], self.lengths)
        self.tokenizer.decode.assert_called_once_with([0, 2, 2, 3])

    def test_empty_and_short_waves_do_not_run_graphs(self) -> None:
        engine = self.make_engine()
        for samples in (0, 1, 319):
            with self.subTest(samples=samples):
                self.assertEqual(
                    engine.transcribe_wave(np.zeros(samples, np.float32)), ""
                )
        self.encoder.run.assert_not_called()
        self.advance.run.assert_not_called()
        self.tokenizer.decode.assert_not_called()

    def test_one_window_with_no_tokens_returns_no_text(self) -> None:
        engine = self.make_engine()
        for ids in ([], [-1, -1]):
            with self.subTest(ids=ids):
                self.set_tokens(ids)
                self.assertEqual(engine.transcribe_wave(np.zeros(320, np.float32)), "")
        self.assertEqual(self.advance.run.call_count, 2)
        inputs = self.encoder.run.call_args.args[1]
        np.testing.assert_array_equal(inputs["length"], [1])
        self.assertEqual(inputs["audio_signal"].shape, (1, 64, 1))
        self.tokenizer.decode.assert_not_called()

    def test_invalid_token_ids_are_not_decoded(self) -> None:
        engine = self.make_engine()
        for invalid_id in (-2, 4):
            with self.subTest(invalid_id=invalid_id):
                self.set_tokens([-1, 2, invalid_id])
                with self.assertRaisesRegex(ValueError, "out-of-vocabulary token"):
                    engine.transcribe_wave(np.zeros(320, np.float32))
        self.tokenizer.decode.assert_not_called()

    def test_invalid_token_shapes_are_not_decoded(self) -> None:
        engine = self.make_engine()
        for shape in ((3,), (3, 1), (3, 2, 1), (3, 1, 2)):
            with self.subTest(shape=shape):
                self.advance.run.return_value = [np.zeros(shape, dtype=np.int64)]
                with self.assertRaisesRegex(ValueError, r"\(steps, 1, 1\)"):
                    engine.transcribe_wave(np.zeros(320, np.float32))
        self.tokenizer.decode.assert_not_called()

    def test_non_integer_tokens_are_not_decoded(self) -> None:
        engine = self.make_engine()
        self.advance.run.return_value = [np.array([[[1.5]]], dtype=np.float32)]
        with self.assertRaisesRegex(ValueError, "expected int64 tokens"):
            engine.transcribe_wave(np.zeros(320, np.float32))
        self.tokenizer.decode.assert_not_called()

    def test_transcribe_result_keeps_pause_cut_and_full_russian_duration(self) -> None:
        engine = self.make_engine()
        cut = 24 * SAMPLE_RATE - 160
        total = 24 * SAMPLE_RATE + 1

        def normalize(_source: Path, destination: Path, **_kwargs) -> list[float]:
            with wave.open(str(destination), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(SAMPLE_RATE)
                wav_file.writeframes(bytes(total * 2))
            return [cut / SAMPLE_RATE]

        with patch(
            "local_transcriber.gigaam.engine.normalize_and_find_silences",
            side_effect=normalize,
        ):
            result = engine.transcribe_result(Path("source.wav"))

        self.assertEqual(result.language, "ru")
        self.assertEqual(result.duration_seconds, total / SAMPLE_RATE)
        self.assertEqual(
            result.raw_segments,
            [
                {"start": 0.0, "end": cut / SAMPLE_RATE, "text": "Привет."},
            ],
        )
        self.encoder.run.assert_called_once()
        self.advance.run.assert_called_once()
