set shell := ["sh", "-eu", "-c"]
set positional-arguments

# List available commands.
default:
    @just --list

# Install MLX Whisper, GigaAM and development tools, without Torch (may use network).
dev *args:
    env -u VIRTUAL_ENV uv sync --locked --extra whisper-mlx --extra gigaam --group dev "$@"

# Run all tests, or pass unittest arguments (e.g. tests.test_gigaam -v).
test *args="discover":
    env -u VIRTUAL_ENV .venv/bin/python -m unittest "$@"

# Check Python style without modifying files.
lint:
    env -u VIRTUAL_ENV .venv/bin/ruff check .

# Check types using the project environment explicitly.
typecheck:
    env -u VIRTUAL_ENV .venv/bin/ty check --python .venv/bin/python

# Run lint, type checking and the test suite without synchronizing dependencies.
check: lint typecheck test

# Build wheel and source distribution (may use network for build dependencies).
build *args:
    env -u VIRTUAL_ENV uv build "$@"

# Install MLX Whisper by default; use `setup whisper` for legacy Torch or `setup gigaam` for GigaAM only.
setup engine="whisper-mlx" *args:
    shift; env -u VIRTUAL_ENV uv sync --locked --extra '{{engine}}' --no-default-groups "$@"

# Explicitly install the pinned GigaAM v4 E2E RNN-T ONNX model (~247 MB; may use network).
install-gigaam *args:
    env -u VIRTUAL_ENV .venv/bin/local-transcriber-model install gigaam "$@"

# Install the native MLX Whisper model; optionally import with --from-model-dir.
install-whisper *args:
    env -u VIRTUAL_ENV .venv/bin/local-transcriber-model install whisper-mlx "$@"

# Run the transcription CLI without environment synchronization.
transcribe +args:
    env -u VIRTUAL_ENV .venv/bin/local-transcriber "$@"

# Explicitly install the pinned Nemotron 3 model and compatible Metal runtime.
install-nemotron *args:
    env -u VIRTUAL_ENV .venv/bin/local-transcriber-model install nemotron "$@"

# Transcribe Russian audio on CPU using installed GigaAM v4 by default; no setup or download.
gigaam +args:
    env -u VIRTUAL_ENV .venv/bin/local-transcriber --engine gigaam --language ru --device cpu "$@"
