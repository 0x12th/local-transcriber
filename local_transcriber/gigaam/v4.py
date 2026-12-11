"""GigaAM v4 E2E RNNT inference using the pinned INT8 ONNX bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from local_transcriber.gigaam.engine import ChunkedEngine
from local_transcriber.gigaam.features import Features


class V4Engine(ChunkedEngine):
    """Use v4 inference with the shared GigaAM file-to-chunk path."""

    def __init__(self, model_dir: Path | None = None, threads: int = 0) -> None:
        from local_transcriber.models.gigaam_v4 import (
            PROFILE,
            load_model_directory,
            managed_cache_dir,
            model_identity,
        )

        self.model_dir = model_dir if model_dir is not None else managed_cache_dir()
        self.model_dir = self.model_dir.expanduser()
        self.encoder, self.advance, self.tokenizer = load_model_directory(
            self.model_dir, threads=threads
        )
        self.model_identity = model_identity(self.model_dir)
        self.profile = PROFILE
        self._piece_size = self.tokenizer.get_piece_size()
        # The export expects uncentered 20 ms windows with a 10 ms hop.
        self.features = Features(
            {
                "preprocessor": {
                    "features": 64,
                    "n_fft": 320,
                    "win_length": 320,
                    "hop_length": 160,
                    "center": False,
                }
            }
        )

    def transcribe_wave(self, wav: np.ndarray) -> str:
        frames = self.features.out_len(len(wav))
        if frames == 0:
            return ""

        lengths, projected = self.encoder.run(
            ["encoded_len", "head_outputs"],
            {
                "audio_signal": self.features(wav),
                "length": np.array([frames], dtype=np.int64),
            },
        )
        (output,) = self.advance.run(
            ["tokens"], {"projected": projected, "lengths": lengths}
        )
        tokens = np.asarray(output)
        if tokens.ndim != 3 or tokens.shape[1:] != (1, 1):
            raise ValueError(
                f"GigaAM v4 expected tokens shaped (steps, 1, 1), got {tokens.shape}"
            )
        if tokens.dtype != np.int64:
            raise ValueError(f"GigaAM v4 expected int64 tokens, got {tokens.dtype}")

        ids = tokens[:, 0, 0]
        ids = ids[ids != -1]
        if np.any((ids < 0) | (ids >= self._piece_size)):
            raise ValueError("GigaAM v4 decoder returned an out-of-vocabulary token")
        return self.tokenizer.decode(ids.tolist()) if ids.size else ""
