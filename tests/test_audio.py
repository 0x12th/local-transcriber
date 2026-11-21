from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from local_transcriber.audio import (
    chunk_sample_bounds,
    normalize_and_find_silences,
    silence_midpoints,
)


class SamplePlannerTest(unittest.TestCase):
    def plan(self, total, pauses, *, minimum=3, maximum=24, window=6):
        return chunk_sample_bounds(
            total,
            pauses,
            min_chunk_samples=minimum,
            max_chunk_samples=maximum,
            pause_search_samples=window,
        )

    def test_window_excludes_early_pause_without_discarding_any_samples(self):
        # The full-window policy would cut at 5, then 29, then 40.
        self.assertEqual(self.plan(40, [5]), [(0, 24), (24, 40)])
        self.assertEqual(self.plan(40, [5], window=24), [(0, 5), (5, 29), (29, 40)])

    def test_minimum_is_exclusive_window_and_limit_are_inclusive(self):
        self.assertEqual(self.plan(25, [3], window=24), [(0, 24), (24, 25)])
        self.assertEqual(self.plan(25, [18]), [(0, 18), (18, 25)])
        self.assertEqual(self.plan(25, [18, 23, 24]), [(0, 24), (24, 25)])
        self.assertEqual(self.plan(25, [17]), [(0, 24), (24, 25)])
        self.assertEqual(self.plan(25, [23], window=0), [(0, 24), (24, 25)])

    def test_final_short_tail_empty_and_exact_limit(self):
        self.assertEqual(self.plan(0, []), [(0, 0)])
        self.assertEqual(self.plan(24, [18]), [(0, 24)])
        self.assertEqual(self.plan(49, []), [(0, 24), (24, 48), (48, 49)])
        self.assertEqual(
            self.plan(50, [100, 0, -1, 23, 23, 48, 50]),
            [(0, 23), (23, 47), (47, 50)],
        )

    def test_complete_coverage_for_arbitrary_explicit_limits(self):
        # Every original byte survives, including low-amplitude samples and tails.
        pcm = bytes([0, 1, 0, 2, 0, 0, 3] * 100)
        for maximum in (7, 13, 31):
            for window in (0, 2, maximum):
                with self.subTest(maximum=maximum, window=window):
                    bounds = self.plan(
                        len(pcm),
                        list(range(1, len(pcm), 11)),
                        minimum=2,
                        maximum=maximum,
                        window=window,
                    )
                    self.assertEqual(b"".join(pcm[a:b] for a, b in bounds), pcm)
                    self.assertEqual(bounds[0][0], 0)
                    self.assertEqual(bounds[-1][1], len(pcm))
                    for index, (a, b) in enumerate(bounds):
                        self.assertTrue(0 < b - a <= maximum)
                        if index:
                            self.assertEqual(bounds[index - 1][1], a)

    def test_invalid_sample_counts_and_limits_are_rejected(self):
        for kwargs in (
            {"total": -1},
            {"total": 3.5},
            {"total": True},
            {"minimum": -1},
            {"minimum": 24},
            {"maximum": 0},
            {"window": -1},
            {"window": 25},
            {"pauses": [1.5]},
            {"pauses": [True]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.plan(**({"total": 40, "pauses": []} | kwargs))


class SilenceLogTest(unittest.TestCase):
    def test_completed_intervals_and_eof_are_retained(self):
        self.assertEqual(
            silence_midpoints(
                "noise\n[silencedetect] silence_start: 1.5\n"
                "[silencedetect] silence_end: 2.5 | silence_duration: 1\n"
                "[silencedetect] silence_start: 9\n"
                "[silencedetect] silence_end: 10 | silence_duration: 1\n"
            ),
            [2, 9.5],
        )
        self.assertEqual(silence_midpoints("silence_start: 1\n"), [])
        self.assertEqual(silence_midpoints(""), [])


class NormalizationErrorsTest(unittest.TestCase):
    def convert(self, **kwargs):
        settings: dict[str, Any] = {
            "source": Path("source.wav"),
            "destination": Path("out.wav"),
            "sample_rate": 16000,
            "silence_db": -35,
            "silence_min_seconds": 0.3,
            "audio_stream": 0,
            "reset_timestamps": True,
        }
        return normalize_and_find_silences(**(settings | kwargs))

    def test_invalid_settings_fail_before_starting_ffmpeg(self):
        for kwargs in (
            {"sample_rate": 0},
            {"sample_rate": 1.5},
            {"audio_stream": -1},
            {"audio_stream": True},
            {"audio_stream": "first"},
            {"silence_db": float("nan")},
            {"silence_min_seconds": 0},
            {"silence_min_seconds": float("inf")},
            {"reset_timestamps": 1},
            {"destination": Path("source.wav")},
        ):
            with (
                self.subTest(kwargs=kwargs),
                patch("local_transcriber.audio.subprocess.run") as run,
                self.assertRaises(ValueError),
            ):
                self.convert(**kwargs)
            run.assert_not_called()

    def test_missing_ffmpeg_and_conversion_failure_are_actionable(self):
        for error, message in (
            (FileNotFoundError(), "ffmpeg not found"),
            (
                subprocess.CalledProcessError(2, ["ffmpeg"], stderr="bad stream"),
                "normalization/silencedetect failed: bad stream",
            ),
            (subprocess.CalledProcessError(7, ["ffmpeg"]), "exit code 7"),
        ):
            with (
                self.subTest(message=message),
                patch("local_transcriber.audio.subprocess.run", side_effect=error),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.convert()


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class FileBackedNormalizationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def ffmpeg(self, *args):
        return subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostdin", "-y", *map(str, args)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def source(self, seconds=8, rate=48000, channels=2):
        t = np.arange(seconds * rate) / rate
        # Silence and a quiet signal remain in the output; only coordinates result.
        signal = 10000 * np.sin(2 * np.pi * 440 * t)
        signal[(t >= 4) & (t < 5)] = 0
        signal[(t >= 6) & (t < 7)] = 20
        # A late interval protects the integer sample-clock rounding regression.
        signal[(t >= 43.731) & (t < 44.779)] = 0
        source = self.root / "source.wav"
        with wave.open(str(source), "wb") as f:
            f.setnchannels(channels)
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes(np.repeat(signal.astype("<i2"), channels).tobytes())
        return source

    def pcm(self, path):
        digest = hashlib.sha256()
        with wave.open(str(path), "rb") as f:
            params = (
                f.getnchannels(),
                f.getsampwidth(),
                f.getframerate(),
                f.getnframes(),
            )
            while data := f.readframes(65536):
                digest.update(data)
        return params, digest.hexdigest()

    def compare(self, source, *, rate=16000, db=-35, minimum=0.3, stream="auto"):
        old, new = self.root / "old.wav", self.root / "new.wav"
        self.ffmpeg(
            "-i",
            source,
            *([] if stream == "auto" else ["-map", f"0:a:{stream}"]),
            "-ac",
            "1",
            "-ar",
            str(rate),
            old,
        )
        detected = self.ffmpeg(
            "-i",
            old,
            "-af",
            f"silencedetect=noise={db}dB:d={minimum}",
            "-f",
            "null",
            "-",
        )
        points = normalize_and_find_silences(
            source,
            new,
            sample_rate=rate,
            silence_db=db,
            silence_min_seconds=minimum,
            audio_stream=stream,
            reset_timestamps=True,
        )
        self.assertEqual(self.pcm(old), self.pcm(new))
        self.assertEqual(points, silence_midpoints(detected.stderr))
        return points

    def test_exact_pcm_and_pauses_after_downmix_resample_and_long_clock(self):
        points = self.compare(self.source(seconds=50))
        self.assertEqual(len(points), 3)
        for actual, expected in zip(points, [4.5, 6.5, 44.255], strict=True):
            self.assertAlmostEqual(actual, expected, places=3)
        self.assertEqual(self.pcm(self.root / "new.wav")[0], (1, 2, 16000, 800000))

    def test_generic_rate_threshold_duration_and_short_tail(self):
        points = self.compare(self.source(), rate=8000, db=-45, minimum=0.7)
        self.assertEqual(len(points), 2)
        self.assertEqual(self.pcm(self.root / "new.wav")[0], (1, 2, 8000, 64000))

    def test_shift_and_gap_pts_use_explicit_output_pcm_clock(self):
        source = self.source()
        for name, filters in (
            ("shift", "asetpts=PTS+5/TB"),
            ("gap", r"aselect=not(between(t\,1\,2)),asetpts=PTS+5/TB"),
        ):
            with self.subTest(name=name):
                shifted = self.root / f"{name}.nut"
                self.ffmpeg(
                    "-copyts",
                    "-i",
                    source,
                    "-af",
                    filters,
                    "-c:a",
                    "pcm_f32le",
                    shifted,
                )
                points = self.compare(shifted)
                unreset = self.root / "unreset.wav"
                source_points = normalize_and_find_silences(
                    shifted,
                    unreset,
                    sample_rate=16000,
                    silence_db=-35,
                    silence_min_seconds=0.3,
                    audio_stream=0,
                    reset_timestamps=False,
                )
                self.assertEqual(self.pcm(unreset), self.pcm(self.root / "new.wav"))
                if name == "gap":
                    self.assertNotEqual(points, source_points)
                    self.assertTrue(
                        all(a < b for a, b in zip(points, source_points, strict=True))
                    )

    def test_explicit_stream_is_not_automatic_default_track_selection(self):
        source = self.source()
        multi = self.root / "multi.nut"
        self.ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=900:duration=2",
            "-i",
            source,
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "pcm_f32le",
            "-disposition:a:0",
            "0",
            "-disposition:a:1",
            "default",
            multi,
        )
        self.compare(multi, stream="auto")
        automatic = self.root / "automatic.wav"
        self.ffmpeg("-i", multi, "-ac", "1", "-ar", "16000", automatic)
        self.assertEqual(self.pcm(automatic), self.pcm(self.root / "new.wav"))
        self.compare(multi, stream=1)
        self.assertEqual(self.pcm(automatic), self.pcm(self.root / "new.wav"))
        self.compare(multi, stream=0)
        self.assertNotEqual(self.pcm(automatic), self.pcm(self.root / "new.wav"))


if __name__ == "__main__":
    unittest.main()
