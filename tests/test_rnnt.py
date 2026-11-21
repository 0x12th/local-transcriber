from __future__ import annotations

import unittest

import numpy as np

from local_transcriber.gigaam.engine import MAX_SYMBOLS_PER_FRAME, GigaAMEngine

BLANK = 3


def original_decode(engine, encoded, encoded_length):
    """Independent original state machine from baseline 6f9c9c58."""
    dtype = np.float32
    encoded = np.asarray(encoded, dtype=dtype, order="C")
    hypothesis = []
    label = np.array([[engine.blank_id]], dtype=np.int64)
    hidden = np.zeros((engine.pred_layers, 1, engine.pred_hidden), dtype=dtype)
    cell = np.zeros_like(hidden)
    started = False
    for frame_index in range(min(encoded_length, encoded.shape[2])):
        frame = encoded[:, :, frame_index : frame_index + 1]
        for _ in range(3):
            if started:
                args = [label, hidden, cell]
            else:
                args = [
                    np.array([[engine.blank_id]], dtype=np.int64),
                    np.zeros_like(hidden),
                    np.zeros_like(cell),
                ]
            prediction, next_hidden, next_cell = engine.decoder.run(
                ["dec", "ho", "co"],
                {"x": args[0], "hi": args[1], "ci": args[2]},
            )
            prediction = np.asarray(prediction, dtype=dtype)
            output = engine.joint.run(
                ["joint"], {"enc": frame, "dec": prediction.swapaxes(1, 2)}
            )
            token = int(np.asarray(output[0])[:, 0, 0, :].argmax(axis=-1)[0])
            if token == engine.blank_id:
                break
            hypothesis.append(token)
            label = np.array([[token]], dtype=np.int64)
            hidden = np.asarray(next_hidden, dtype=dtype)
            cell = np.asarray(next_cell, dtype=dtype)
            started = True
    return hypothesis


class FakeDecoder:
    def __init__(self):
        self.calls = []

    def run(self, outputs, inputs):
        assert outputs == ["dec", "ho", "co"]
        label, hidden, cell = (inputs[key] for key in ("x", "hi", "ci"))
        assert label.dtype == np.int64
        assert hidden.dtype == cell.dtype == np.float32
        assert label.shape == (1, 1)
        assert hidden.shape == cell.shape == (2, 1, 1)
        self.calls.append(tuple(value.copy() for value in (label, hidden, cell)))
        # Both recurrent states affect prediction, not just the previous token ID.
        prediction = np.array(
            [[[hidden[0, 0, 0], cell[0, 0, 0], label[0, 0]]]], dtype=np.float64
        )
        return (
            prediction,
            hidden.astype(np.float64) + 1,
            cell.astype(np.float64) * 2 + int(label[0, 0]) + 1,
        )


class FakeJoint:
    def __init__(self, frames):
        self.frames = frames
        self.calls = []

    def run(self, outputs, inputs):
        assert outputs == ["joint"]
        frame, prediction = inputs["enc"], inputs["dec"]
        assert frame.dtype == prediction.dtype == np.float32
        assert frame.shape == (1, 1, 1)
        assert prediction.shape == (1, 3, 1)
        self.calls.append((frame.copy(), prediction.copy()))
        frame_id = int(frame[0, 0, 0])
        emission_count = int(prediction[0, 0, 0])
        token = self.frames[frame_id].get(emission_count, BLANK)
        logits = np.full((1, 1, 1, BLANK + 1), -10, dtype=np.float32)
        logits[0, 0, 0, token] = 10
        return [logits]


def fake_engine(frames):
    # Bypass model loading: no runtime sessions, downloads or audio fixtures.
    engine = object.__new__(GigaAMEngine)
    engine.blank_id = BLANK
    engine.pred_layers = 2
    engine.pred_hidden = 1
    engine.decoder = FakeDecoder()
    engine.joint = FakeJoint(frames)
    return engine


class RNNTDecodeTest(unittest.TestCase):
    def compare(self, frames, expected, decoder_calls, joint_calls, length=None):
        encoded = np.arange(len(frames), dtype=np.float64).reshape(1, 1, -1)
        length = len(frames) if length is None else length
        baseline = fake_engine(frames)
        candidate = fake_engine(frames)
        reference = original_decode(baseline, encoded, length)
        actual = candidate._decode(encoded, length)
        self.assertEqual(reference, expected)
        self.assertEqual(actual, reference)
        self.assertIsInstance(actual, list)
        self.assertTrue(all(type(token) is int for token in actual))
        self.assertEqual(len(candidate.decoder.calls), decoder_calls)
        self.assertEqual(len(candidate.joint.calls), joint_calls)
        self.assertEqual(len(baseline.decoder.calls), joint_calls)
        self.assertEqual(len(baseline.joint.calls), joint_calls)
        for candidate_call, baseline_call in zip(
            candidate.joint.calls, baseline.joint.calls, strict=True
        ):
            for actual_input, reference_input in zip(
                candidate_call, baseline_call, strict=True
            ):
                np.testing.assert_array_equal(actual_input, reference_input)
        if joint_calls:
            label, hidden, cell = candidate.decoder.calls[0]
            np.testing.assert_array_equal(label, [[BLANK]])
            np.testing.assert_array_equal(hidden, np.zeros((2, 1, 1)))
            np.testing.assert_array_equal(cell, np.zeros((2, 1, 1)))
        return candidate

    def test_all_blank_reuses_initial_prediction_on_changing_frames(self):
        engine = self.compare([{}, {}, {}, {}], [], 1, 4)
        self.assertEqual(
            [int(frame[0, 0, 0]) for frame, _ in engine.joint.calls], [0, 1, 2, 3]
        )

    def test_leading_blanks_and_blanks_between_emissions(self):
        self.compare([{}, {}, {0: 1}, {}, {1: 2}, {}], [1, 2], 3, 8)

    def test_consecutive_different_tokens(self):
        self.compare([{0: 0, 1: 1}, {2: 2}, {}], [0, 1, 2], 4, 6)

    def test_repeated_ids_advance_both_recurrent_states(self):
        engine = self.compare([{0: 1, 1: 1}, {}, {2: 1}, {}], [1, 1, 1], 4, 7)
        calls = engine.decoder.calls
        self.assertEqual([int(call[0][0, 0]) for call in calls], [BLANK, 1, 1, 1])
        self.assertEqual([int(call[1][0, 0, 0]) for call in calls], [0, 1, 2, 3])
        self.assertEqual([int(call[2][0, 0, 0]) for call in calls], [0, 4, 10, 22])

    def test_cap_advances_frame_without_extra_joint_or_predictor_call(self):
        self.assertEqual(MAX_SYMBOLS_PER_FRAME, 3)
        self.compare(
            [{0: 1, 1: 1, 2: 1, 3: 2}, {3: 0}, {}, {}],
            [1, 1, 1, 0], 5, 7,
        )
        self.compare([{0: 1, 1: 1, 2: 1}], [1, 1, 1], 3, 3)

    def test_empty_short_and_overlong_encoded_lengths(self):
        for frames, length, expected, dec_calls, joint_calls in [
            ([], 0, [], 0, 0),
            ([], 5, [], 0, 0),
            ([{0: 1}], 0, [], 0, 0),
            ([{0: 1}], -1, [], 0, 0),
            ([{}, {0: 1}, {1: 2}], 1, [], 1, 1),
            ([{0: 1}, {1: 2}, {2: 0}], 2, [1, 2], 3, 4),
            ([{0: 1}], 10, [1], 2, 2),
        ]:
            with self.subTest(frames=frames, length=length):
                self.compare(
                    frames, expected, dec_calls, joint_calls, length=length
                )

    def test_cache_and_recurrent_state_do_not_cross_utterances(self):
        frames = [{0: 1}, {}, {}]
        candidate, baseline = fake_engine(frames), fake_engine(frames)
        encoded = np.arange(3, dtype=np.float32).reshape(1, 1, -1)
        for length in (3, 0, 3, 1, 3):
            with self.subTest(length=length):
                before = len(candidate.decoder.calls)
                self.assertEqual(
                    candidate._decode(encoded, length),
                    original_decode(baseline, encoded, length),
                )
                self.assertEqual(
                    len(candidate.decoder.calls) - before, 2 if length else 0
                )
                if length:
                    label, hidden, cell = candidate.decoder.calls[before]
                    np.testing.assert_array_equal(label, [[BLANK]])
                    np.testing.assert_array_equal(hidden, np.zeros((2, 1, 1)))
                    np.testing.assert_array_equal(cell, np.zeros((2, 1, 1)))
        self.assertEqual(len(candidate.joint.calls), len(baseline.joint.calls))
        for actual, expected in zip(
            candidate.joint.calls, baseline.joint.calls, strict=True
        ):
            for actual_input, expected_input in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(actual_input, expected_input)


if __name__ == "__main__":
    unittest.main()
