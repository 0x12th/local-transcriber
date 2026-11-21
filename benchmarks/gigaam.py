"""Offline GigaAM benchmark; JSON contains private tokens and transcript segments.

Cold = fresh sessions/process, not flushed OS caches. Timings include probe overhead.
A pinned baseline replaces only engine.py; its imports use working-tree dependencies.
"""

import argparse
import collections
import hashlib
import importlib.metadata
import json
import platform
import re
import resource
import subprocess
import sys
import time
import types
from pathlib import Path


class Timed:
    """Transparent probe for a feature callable or ONNX session."""

    def __init__(self, target, stats, name):
        self.target, self.stats, self.name = target, stats, name

    def measure(self, function, *args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        self.stats[self.name + "_seconds"] += time.perf_counter() - start
        self.stats[self.name + "_calls"] += 1
        return result

    def run(self, *args, **kwargs):
        return self.measure(self.target.run, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.measure(self.target, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.target, name)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def peak_rss():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # getrusage reports bytes on macOS and KiB on Linux; other OS units vary.
    return dict(raw=raw, unit="bytes" if sys.platform == "darwin" else "KiB",
                bytes=raw if sys.platform == "darwin" else raw * 1024)


def git(root, *args):
    return subprocess.check_output(
        ["git", "--no-pager", *args], cwd=root, text=True
    )


def load_baseline(root, revision):
    source = git(root, "show", revision + ":local_transcriber/gigaam/engine.py")
    module = types.ModuleType("gigaam_benchmark_baseline")
    module.__file__ = revision + ":local_transcriber/gigaam/engine.py"
    sys.modules[module.__name__] = module  # Required by dataclasses during exec.
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module.GigaAMEngine, hashlib.sha256(source.encode()).hexdigest()


def pipeline(engine, decode, audio, repeat, stats, data, save):
    chunks = []

    def record(encoded, length):
        start = time.perf_counter()
        tokens = decode(engine, encoded, length)
        stats["decode_total_seconds"] += time.perf_counter() - start
        chunks.append(dict(encoded_shape=list(encoded.shape),
                           encoded_length=int(length), tokens=tokens))
        return tokens

    engine._decode = record
    for index in range(repeat + 1):
        stats.clear()
        chunks.clear()
        start = time.perf_counter()
        result = engine.transcribe_result(audio)
        row = dict(index=index, kind="first" if index == 0 else "warm",
                   pipeline_seconds=time.perf_counter() - start, stages=dict(stats),
                   chunks=list(chunks), segments=result.raw_segments,
                   duration_seconds=result.duration_seconds, peak_rss=peak_rss())
        data["runs"].append(row)
        save()
        print(json.dumps({k: v for k, v in row.items()
                          if k not in ("chunks", "segments")}), flush=True)


def paired(engine, baseline, current, audio, repeat, stats, data, save):
    chunks = []

    def capture(encoded, length):
        chunks.append((encoded.copy(), length))
        return []

    engine._decode = capture
    engine.transcribe_result(audio)
    data["encoded_chunks"] = [dict(shape=list(x.shape), length=int(n))
                              for x, n in chunks]
    expected = None
    for index in range(repeat):
        order = ["baseline", "current"] if index % 2 == 0 else ["current", "baseline"]
        rows = []
        for name in order:
            stats.clear()
            decode = baseline if name == "baseline" else current
            start = time.perf_counter()
            tokens = [decode(engine, x, n) for x, n in chunks]
            elapsed = time.perf_counter() - start
            if expected is None:
                expected = tokens
            row = dict(index=index, variant=name, order=order,
                       decode_seconds=elapsed, stages=dict(stats), tokens=tokens,
                       token_count=sum(map(len, tokens)),
                       tokens_equal=tokens == expected)
            rows.append(row)
            data["runs"].append(row)
            save()
            summary = {k: v for k, v in row.items() if k != "tokens"}
            print(json.dumps(summary), flush=True)
        if not all(row["tokens_equal"] for row in rows):
            raise RuntimeError("Decode token mismatch; details saved to output JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3, help="Warm passes / pairs")
    parser.add_argument("--threads", type=int, default=0, help="ORT intra-op; 0=auto")
    parser.add_argument("--mode", choices=["pipeline", "paired"], default="pipeline")
    parser.add_argument("--baseline-revision", help="Full SHA; required for paired")
    args = parser.parse_args()
    if args.repeat < 1 or args.threads < 0:
        parser.error("--repeat must be positive and --threads nonnegative")
    revision = args.baseline_revision
    if revision and not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        parser.error("--baseline-revision must be an exact 40-character commit SHA")
    if args.mode == "paired" and not args.baseline_revision:
        parser.error("paired mode requires --baseline-revision")
    if sys.platform not in ("darwin", "linux"):
        parser.error("RSS unit conversion is supported only on macOS and Linux")
    if not args.input.is_file() or not args.model_dir.is_dir():
        parser.error("Input file and installed model directory must exist")
    if args.output.exists():
        parser.error("Output exists; choose a new path to preserve previous results")
    if not args.output.parent.is_dir():
        parser.error("Output parent directory must exist")
    print("WARNING: JSON contains private tokens and segments.", file=sys.stderr)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from local_transcriber.models.runtime_policy import disable_ort_telemetry

    disable_ort_telemetry()
    import onnxruntime as ort

    from local_transcriber.gigaam import engine as current

    ort.disable_telemetry_events()
    baseline, baseline_hash = None, None
    if args.baseline_revision:
        revision = git(root, "rev-parse", args.baseline_revision + "^{commit}").strip()
        if revision.lower() != args.baseline_revision.lower():
            parser.error("Baseline must identify the commit itself")
        baseline, baseline_hash = load_baseline(root, revision)
    selected = current.GigaAMEngine
    if args.mode == "pipeline" and baseline:
        selected = baseline
    data = dict(mode=args.mode, repeat=args.repeat, threads=args.threads,
                baseline_revision=revision, baseline_engine_sha256=baseline_hash,
                head=git(root, "rev-parse", "HEAD").strip(),
                current_engine_sha256=sha256(Path(current.__file__)),
                script_sha256=sha256(Path(__file__)), audio_sha256=sha256(args.input),
                python=sys.version, platform=platform.platform(),
                versions={name: importlib.metadata.version(name) for name in
                          ("numpy", "onnxruntime", "PyYAML", "sentencepiece")},
                engine="baseline" if selected is baseline else "current",
                baseline_scope="engine.py only; working-tree imports",
                cold_definition="fresh process/sessions; OS caches not flushed",
                paired_method="same sessions/chunks; alternating order; no warmup",
                runs=[])
    start = time.perf_counter()
    engine = selected(args.model_dir, threads=args.threads)
    data.update(load_seconds=time.perf_counter() - start,
                model_identity=engine.model_identity, session_settings={})
    for name in ("encoder", "decoder", "joint"):
        session = getattr(engine, name)
        options = session.get_session_options()
        data["session_settings"][name] = dict(providers=session.get_providers(),
            intra_op_threads=options.intra_op_num_threads,
            inter_op_threads=options.inter_op_num_threads)
    stats = collections.defaultdict(float)
    for name in ("features", "encoder", "decoder", "joint"):
        setattr(engine, name, Timed(getattr(engine, name), stats, name))

    def save():
        data["peak_rss"] = peak_rss()
        text = json.dumps(data, indent=2, ensure_ascii=False)
        args.output.write_text(text, encoding="utf-8")

    if args.mode == "pipeline":
        pipeline(engine, selected._decode, args.input, args.repeat, stats, data, save)
    else:
        paired(engine, baseline._decode, current.GigaAMEngine._decode,
               args.input, args.repeat, stats, data, save)


if __name__ == "__main__":
    main()
