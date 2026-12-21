from __future__ import annotations

import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from benchmarks import score_asr


def slow_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for index, char in enumerate(a, start=1):
        next_row = [index]
        for j, other in enumerate(b):
            next_row.append(min(row[j + 1] + 1, next_row[-1] + 1,
                                row[j] + (char != other)))
        row = next_row
    return row[-1]


class ScoreAsrTest(unittest.TestCase):
    def test_exact_distance_matches_reference_algorithm(self) -> None:
        rng = random.Random(42)
        for _ in range(300):
            a = "".join(rng.choices("abcd", k=rng.randrange(100)))
            b = "".join(rng.choices("abcd", k=rng.randrange(100)))
            self.assertEqual(score_asr.edit_distance(a, b), slow_distance(a, b))

    def test_normalization_and_rates(self) -> None:
        reference = score_asr.words("Привет, Ёж! API-42.")
        self.assertEqual(reference, ["привет", "ёж", "api", "42"])
        self.assertEqual(score_asr.words("ПРИВЕТ е\u0308ж API 42"), reference)
        result = score_asr.score(reference, score_asr.words("Привет ёж API 43"))
        self.assertEqual(result["word_errors"], 1)
        self.assertEqual(result["wer"], 0.25)
        self.assertEqual(result["character_errors"], 1)
        self.assertEqual(result["cer"], 1 / 13)

    def test_missing_and_extra_words(self) -> None:
        self.assertEqual(score_asr.score(["a"], [])["wer"], 1)
        self.assertEqual(score_asr.score(["a"], ["x", "y"])["wer"], 2)
        with self.assertRaises(ValueError):
            score_asr.score([], ["a"])

    def test_cli_compares_json_and_external_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref, txt, data = (root / name for name in ("ref.txt", "a.txt", "a.json"))
            ref.write_text("Привет мир", encoding="utf-8")
            txt.write_text("Привет", encoding="utf-8")
            data.write_text(json.dumps({
                "schema_version": 2, "artifact_type": "transcript",
                "segments": [{"text": "Привет"}, {"text": "мир!"}],
            }), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as stdout:
                score_asr.main([str(ref), str(txt), str(data)])
            rows = json.loads(stdout.getvalue())
            self.assertEqual([row["wer"] for row in rows], [0.5, 0])
            self.assertNotIn("Привет", stdout.getvalue())

            for invalid in (
                {"segments": [{"text": "x"}]},
                {"schema_version": 2, "artifact_type": "transcript",
                 "segments": [{"text": "x", "speaker": 1}]},
                {"schema_version": 2, "artifact_type": "transcript",
                 "segments": [{"text": None}]},
            ):
                data.write_text(json.dumps(invalid), encoding="utf-8")
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    score_asr.main([str(ref), str(data)])


if __name__ == "__main__":
    unittest.main()
