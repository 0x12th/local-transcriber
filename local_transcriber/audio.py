"""Model-independent, sample-preserving audio utilities.

The windowed planner is opt-in; conversion preserves all decoded samples.
"""

from __future__ import annotations

import math
import subprocess
from bisect import bisect_right
from pathlib import Path
from typing import Literal


def chunk_sample_bounds(
    total_samples: int,
    silence_samples: list[int],
    *,
    min_chunk_samples: int,
    max_chunk_samples: int,
    pause_search_samples: int,
) -> list[tuple[int, int]]:
    """Cover every sample once, preferring the last pause near each hard limit.

    Pauses must be strictly after the minimum offset and within the inclusive
    search window ending at the hard limit. A missing pause forces a hard cut;
    the final tail is retained even when shorter than the minimum offset.
    """
    values = (total_samples, min_chunk_samples, max_chunk_samples, pause_search_samples)
    if any(type(value) is not int for value in (*values, *silence_samples)):
        raise ValueError("sample counts must be integers")
    if total_samples < 0:
        raise ValueError("total sample count must be non-negative")
    if not 0 <= min_chunk_samples < max_chunk_samples:
        raise ValueError("require 0 <= minimum chunk size < maximum chunk size")
    if not 0 <= pause_search_samples <= max_chunk_samples:
        raise ValueError("pause search window must be between zero and maximum size")

    silences = sorted({s for s in silence_samples if 0 < s < total_samples})
    bounds: list[tuple[int, int]] = []
    position = 0
    while total_samples - position > max_chunk_samples:
        limit = position + max_chunk_samples
        index = bisect_right(silences, limit) - 1
        pause = silences[index] if index >= 0 else None
        cut = (
            pause
            if pause is not None
            and pause > position + min_chunk_samples
            and pause >= limit - pause_search_samples
            else limit
        )
        bounds.append((position, cut))
        position = cut
    bounds.append((position, total_samples))
    return bounds


def silence_midpoints(stderr: str) -> list[float]:
    """Read completed silencedetect intervals, including a final EOF interval."""
    points: list[float] = []
    start: float | None = None
    for line in stderr.splitlines():
        if "silence_start:" in line:
            start = float(line.split("silence_start:")[1].strip())
        elif "silence_end:" in line and start is not None:
            end = float(line.split("silence_end:")[1].split("|")[0].strip())
            points.append((start + end) / 2)
            start = None
    return points


def normalize_and_find_silences(
    source: Path,
    destination: Path,
    *,
    sample_rate: int,
    silence_db: float,
    silence_min_seconds: float,
    audio_stream: int | Literal["auto"],
    reset_timestamps: bool,
) -> list[float]:
    """Write mono PCM16 WAV and detect its pauses in one file-backed pass.

    Stream selection and timestamp policy are mandatory explicit decisions.
    ``reset_timestamps=True`` measures pauses on the contiguous output PCM
    clock, like detecting on a reopened WAV; it does not insert samples for PTS
    gaps. False retains source-relative filter timestamps, not WAV coordinates.
    ``audio_stream="auto"`` preserves FFmpeg's automatic audio selection by
    omitting ``-map``. Integer indices explicitly select an audio stream instead.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample rate must be a positive integer")
    if audio_stream != "auto" and (type(audio_stream) is not int or audio_stream < 0):
        raise ValueError("audio stream must be 'auto' or a non-negative integer")
    if type(reset_timestamps) is not bool:
        raise ValueError("reset_timestamps must be an explicit boolean")
    if not math.isfinite(silence_db):
        raise ValueError("silence threshold must be finite")
    if not math.isfinite(silence_min_seconds) or silence_min_seconds <= 0:
        raise ValueError("minimum silence duration must be positive and finite")
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must be different files")

    filters = [f"aresample={sample_rate}:osf=s16:ochl=mono"]
    if reset_timestamps:
        # Resampling sets time_base=1/sample_rate. Avoid floating-point PTS
        # arithmetic here: N/SR/TB can round down by one sample.
        filters.append("asetpts=N")
    filters.append(f"silencedetect=noise={silence_db}dB:d={silence_min_seconds}")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        *([] if audio_stream == "auto" else ["-map", f"0:a:{audio_stream}"]),
        "-vn",
        "-af",
        ",".join(filters),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(destination),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError as error:
        raise ValueError("ffmpeg not found; install ffmpeg and try again") from error
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() if isinstance(error.stderr, str) else ""
        raise ValueError(
            f"ffmpeg normalization/silencedetect failed: "
            f"{detail or f'exit code {error.returncode}'}"
        ) from error
    return silence_midpoints(result.stderr)
