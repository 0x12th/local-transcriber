# local-transcriber

Turn audio or video files into a local transcript: plain text, timestamps and JSON.
Uses **Whisper** for multilingual transcription or **GigaAM** for Russian on CPU.
No hosted transcription service is required.

## Quick start

Requires Python 3.12+, [uv **0.12.5**](https://docs.astral.sh/uv/),
[just](https://just.systems/), and `ffmpeg` / `ffprobe` on `PATH`.
MLX requires macOS Apple Silicon (`Darwin arm64`); for CPU use legacy Torch or
GigaAM. Windows was not validated in this migration.

On macOS, install the tools with Homebrew:

```bash
brew install uv just ffmpeg
```

On macOS Apple Silicon, from the project root:

```bash
just setup                        # MLX Whisper dependencies, no Torch
just install-whisper              # Explicit pinned model download and F32 promotion
just transcribe "recording.m4a" --language ru
```

Whisper is the default engine; **MLX turbo is its default backend on Darwin
arm64**, with automatic language detection if `--language` is omitted. MLX accepts
`--device auto` or `mps`, not CPU/CUDA. Transcription uses installed local models;
it never downloads an MLX model or silently falls back to Torch.

Each setup synchronizes `.venv` for the selected profile, without downloading
models. `just dev` keeps **MLX + GigaAM + development tools, without Torch**.
A bare package installation has no ASR dependencies. See [legacy Torch](#legacy-torch-cpuwindows)
for other platforms or Whisper models.

**GigaAM** — Russian-only, CPU-only. Install the default
[GigaAM v4 model](#gigaam-model-and-managed-cache) once (~247 MB):

```bash
just setup gigaam                 # GigaAM only, no MLX/Whisper/Torch
just install-gigaam
just gigaam "recording.m4a"
```

Both engines accept audio and video formats supported by ffmpeg.
The GigaAM extra does not install Whisper or Torch. The CLI, model installers,
and transcript processing do not import them on the GigaAM path.

**Speaker-labeled transcript (opt-in, macOS Apple Silicon)** — install Nemotron
once, then enable diarization on the existing Whisper command:

```bash
# After the MLX setup and install-whisper steps above.
# Requires Xcode Command Line Tools, Git, CMake >= 3.26, Ninja,
# SentencePiece and Abseil. On macOS: brew install cmake ninja sentencepiece abseil
just install-nemotron
just transcribe "recording.m4a" --language ru --diarize
```

`install-nemotron` downloads NVIDIA's pinned GGUF (~107 MB), checks its SHA-256,
checks out a pinned NeMo-Speech.cpp revision and builds its Metal runtime. It
verifies a real inference before publishing to the managed cache. This operation
needs network access and build tools; a fresh download and build have not been
tested on a second machine. The released NeMo-Speech.cpp v0.1.0 is incompatible
with this V3 model. Re-running installation revalidates an existing install
without replacing it. `transcribe --diarize` uses only the installed runtime;
it does not download or install Nemotron. MLX Whisper must also be installed with
`just install-whisper`. `--diarize` is not supported with GigaAM.

## MLX model and managed cache

`just install-whisper` downloads pinned native MLX turbo **F16 storage** (~1.61 GB)
and promotes it to **F32 storage and inference**, without Torch or an OpenAI `.pt`
checkpoint. The completed audit compared all **586 learned tensors**, bit-exactly,
against the prior validated F32 artifact; this is not a new lossy quantization or
a claim of bitwise equivalence across runtimes. Source revision and SHA-256 are
pinned; file hashes and provenance are recorded in `manifest.json` and validated
before inference. Manifests detect changes, not authenticate arbitrary weights.

Allow space for the ~**3.23 GB output plus ~1.61 GB temporary download** during
installation (~4.84 GB combined, plus environment/build overhead). Managed models
live outside the repository and `.dev`, under
`${XDG_CACHE_HOME:-~/.cache}/local-transcriber/models/`; MLX uses
`whisper-turbo-mlx-f32-v1`. Use the same `XDG_CACHE_HOME` for install and transcription.
An exact existing install is revalidated; different existing files are not replaced.
To import an existing validated local F32 bundle without downloading:

```bash
just install-whisper --from-model-dir "/path/to/prepared-turbo-f32"
```

A custom install target (`--model-dir`) requires the matching `--mlx-model-dir`
on transcription. Normal use needs neither option. The MLX model is released and
Metal cache cleared before Nemotron starts; calls through this adapter are serialized.

uv **0.12.5** uses a [dependency-metadata override](https://docs.astral.sh/uv/reference/settings/#dependency-metadata)
scoped **only to `mlx-whisper==0.4.3`**, omitting its unused `torch` conversion
requirement and preserving every other upstream requirement. The official wheel,
package code and installed metadata are unchanged. Project-aware `uv pip check`
passes; **`uv --no-config pip check` reports missing Torch** from the original
metadata. Generic pip tooling without this project override may install Torch.
Use the locked uv/just profiles for the Torch-free setup.

Historical M1 Pro / 16 GB paired five-minute runs measured 1.75× faster ordinary
CLI transcription and 2.22× faster full diarization than Torch MPS. Those are
workload-specific historical results, not new migration benchmarks or accuracy
guarantees. The managed-cache install and both CLI modes were verified in an
Apple Silicon environment without Torch. Details: [optimization report](docs/AUDIO_OPTIMIZATION.md).

MLX results keep schema v2 and add `whisper_backend: "mlx"` and `model_identity`
metadata. Native segments/words are not clipped, redistributed, or fabricated;
`--debug` retains them as RAW, with the existing ordinary-view provenance.

## Legacy Torch (CPU/Windows)

For other Whisper models, CPU/CUDA on Apple Silicon, or the legacy CPU/Windows
path, select both the dependency profile **and** the backend explicitly:

```bash
just setup whisper
just transcribe "recording.m4a" --whisper-backend torch --whisper-model small --device cpu --language ru
```

On platforms other than Darwin arm64, Torch is the default Whisper backend;
the `whisper` extra is still required. Its first use may download the selected
OpenAI checkpoint. `just setup whisper` alone does not change the backend default
on Apple Silicon; MLX supports only turbo.

## Results

Each run creates a separate directory; previous results are not overwritten:

```text
out/<recording>/<run>/
  transcript.md              # Plain transcript
  transcript_timestamps.md   # Transcript with timestamps
  transcript.json            # Metadata and compact segments
  transcript_asr.json         # Only with --diarize: completed ASR before speakers
  transcript_speakers.md     # Only with --diarize: speaker-labeled view
```

`transcript.json` uses schema v2 for Whisper, GigaAM and `--diarize`: an object
with run metadata (`input`, `started_at`, `engine`, model/language/device settings,
etc.) and `segments`. Without `--diarize`, segments contain only `start`, `end`
and `text`; Whisper follows ordinary filtering and merging, while GigaAM keeps
its approximate chunks of up to 24 seconds. With `--diarize`, Whisper keeps the
plain Markdown transcripts, adds `transcript_speakers.md`, and emits postprocessed
speaker turns with an additional `speaker` field. Speaker numbers start at 1 in
order of first assigned appearance; `null` means diarization could not assign
that segment.
`diarization_status` is `success` or `failed` for diarized runs only.
With `--diarize`, both plain Markdown files and `transcript_asr.json` (the
ordinary ASR schema, respecting `--debug`) are written before Nemotron starts.
The final speaker Markdown and `transcript.json` appear after that stage.
An interruption during diarization leaves the completed ASR available;
these files are not an automatic resume mechanism or a power-loss guarantee.

Add `--debug` to any transcription command to also include the previous detailed
fields in the same JSON: `raw_segments` (including engine-specific metrics),
`merged_segments`, `processing`, and `view_raw_indices`. These debug indices
refer to the ordinary ASR view, not speaker turns. Existing run files are not
rewritten; readers of previous schema v1 objects or diarized JSON arrays must
handle both formats if they load old recordings.

After diarization, deterministic cleanup bridges short, continuous same-speaker
gaps (`A → null(s) → A`) and very short in-sentence label flips (`A → B → A`),
then joins adjacent continuous turns of the same speaker. It keeps ambiguous
overlaps, common English and Russian short replies (e.g. `yeah` / `да`) and
speaker-change boundaries separate; text-case, punctuation and timing heuristics
cannot replace checking uncertain passages against the audio. Labels identify
voices *within one recording*, not people. If diarization fails after ASR, the
run retains the normal Markdown transcript, marks the speaker Markdown and JSON
status as failed, writes `null` speakers and exits nonzero.

## Useful options

```bash
# After `just setup whisper`: other models require the explicit Torch backend
just transcribe "recording.m4a" --whisper-backend torch --whisper-model small --language ru

# Choose the output directory
just gigaam "recording.m4a" --out-dir "transcripts"

# Include RAW engine data and processing provenance in transcript.json
just transcribe "recording.m4a" --diarize --debug

# See all CLI options
just transcribe --help
```

## GigaAM model and managed cache

`just install-gigaam` runs `.venv/bin/local-transcriber-model install gigaam`.
It downloads the pinned [GigaAM v4 E2E RNN-T ONNX bundle](THIRD_PARTY_NOTICES.md#gigaam-v4-model-artifact),
with an INT8 encoder, FP32 advance graph, and SentencePiece tokenizer
(246,893,149 bytes total, ~247 MB). The pinned files are checked against sizes
and SHA-256 digests compiled into the application before loading. A new install
is staged and published atomically without replacing an existing target.
Reinstalling the exact pinned model revalidates it without downloading or
replacing files.

Without `--model-dir`, the v4 installer uses
`${XDG_CACHE_HOME:-~/.cache}/local-transcriber/models/gigaam-v4-e2e-rnnt-int8-v1`.
Use the same `XDG_CACHE_HOME` for install and transcription. With neither
`--gigaam-model-dir` nor `GIGAAM_MODEL_DIR` set, transcription uses only this v4
cache. If it is missing, transcription fails and tells you to run
`just install-gigaam`. Transcription does not download a model, fall back to v3,
or discover a legacy model under `~/.giga`.

For a custom v4 install, use a target that does not exist yet; do not pre-create
an empty directory. Pass the same directory to transcription:

```bash
just install-gigaam --model-dir "models/gigaam-v4"
just gigaam "recording.m4a" --gigaam-model-dir "models/gigaam-v4"
```

`--gigaam-model-dir` takes precedence over `GIGAAM_MODEL_DIR`. Either can select
a supported v4 or compatible v3 folder. Keep v3 and v4 files in separate
folders: an invalid or mixed selection is an error, not a reason to try
another location. `GIGAAM_MODEL_DIR` does not set the install target.

Installing v4 does not modify an existing v3 directory. To keep using one, pass
its path explicitly. If you need a fresh copy of the pinned v3 bundle, install
it to a separate directory:

```bash
.venv/bin/local-transcriber-model install gigaam-v3 --model-dir "models/gigaam-v3"
just gigaam "recording.m4a" --gigaam-model-dir "models/gigaam-v3"
```

Both GigaAM versions still run on CPU with `--language ru` and return approximate
chunk timestamps of up to 24 seconds, not word timestamps. GigaAM does not
support `--diarize`; the default Whisper engine and its `--diarize` workflow
are unchanged.

## Privacy and limitations

- Transcription runs locally. Dependency setup and model downloads need internet;
  prepare weights before going offline. The run commands do not sync dependencies.
- **ONNX Runtime telemetry is disabled by default**, before GigaAM imports it.
  If embedding the Python API alongside another ORT user, set
  `ORT_DISABLE_TELEMETRY=1` before that process starts. This is not a network sandbox.
- Recognition can miss or mishear words; review important passages against the audio.
- MLX has no automatic Torch/CPU fallback. For legacy Torch MPS issues, first run
  `just setup whisper`, then use `--whisper-backend torch --device cpu`, or explicitly
  enable `PYTORCH_ENABLE_MPS_FALLBACK=1` with `--whisper-backend torch`.

## Development

```bash
just check                       # Lint, types and tests
just test tests.test_gigaam -v    # Run selected tests
just build                       # Build wheel and source distribution
just                             # List all commands
```

Run `just dev` to install MLX + GigaAM + development tools **without Torch**,
then run `just check`; dependency setup does not itself run checks.
Tests use synthetic fixtures, not private recordings or model downloads.

Measurements, rejected runtime candidates, and follow-up transfer notes are in
[docs/AUDIO_OPTIMIZATION.md](docs/AUDIO_OPTIMIZATION.md). `benchmarks/gigaam.py` profiles an
explicitly installed model and local audio without network calls; its JSON can
contain private transcript data and should stay outside version control.
For accuracy comparisons, use the same local audio excerpt and a human-reviewed
UTF-8 reference transcript. Score the ordinary ASR JSON from Whisper/GigaAM and
plain-text exports from external candidates (e.g. Parakeet/Core ML):

```bash
python benchmarks/score_asr.py reference.txt whisper/transcript.json \
  gigaam/transcript.json parakeet.txt
```

For runs with speakers, use `transcript_asr.json` to avoid measuring effects of
speaker assignment. The scorer reports exact normalized word and character error
counts/rates (fractions, lower is better); case and punctuation are ignored,
`ё` and `е` remain distinct, and CER excludes whitespace. No reference or
hypothesis text is printed (file paths and aggregate scores are included).
Evaluate technical terminology on a manually checked sample and compare latency,
memory, long recordings, and word timestamps before adding a new ASR backend.
[Voice Dictation](https://github.com/IlyasYOY/voice-dictation) is a useful candidate
for testing Parakeet and its optional acoustic vocabulary rescoring; its dictation
pipeline does not demonstrate long-recording or speaker-alignment compatibility.

`just dev --offline` and `just build --offline` work with cached dependencies.

Third-party code and model licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
