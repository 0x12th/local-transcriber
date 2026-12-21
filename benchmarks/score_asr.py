"""Offline, normalized word/character error rates against a human reference."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections.abc import Sequence
from pathlib import Path


def words(text: str) -> list[str]:
    """NFC + casefold; treat punctuation, symbols and whitespace as separators."""
    normalized = unicodedata.normalize("NFC", text.casefold())
    return "".join(
        char if unicodedata.category(char)[0] in "LMN" else " "
        for char in normalized
    ).split()


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Exact Levenshtein distance using bit-vector dynamic programming."""
    if len(reference) > len(hypothesis):
        reference, hypothesis = hypothesis, reference
    if not reference:
        return len(hypothesis)

    # Each bit represents a position in the shorter sequence.
    masks: dict[str, int] = {}
    for index, token in enumerate(reference):
        masks[token] = masks.get(token, 0) | (1 << index)
    positive = (1 << len(reference)) - 1
    negative = 0
    last = 1 << (len(reference) - 1)
    distance = len(reference)
    for token in hypothesis:
        equal = masks.get(token, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        hp = negative | ~(horizontal | positive)
        hn = positive & horizontal
        distance += bool(hp & last) - bool(hn & last)
        hp = (hp << 1) | 1
        hn <<= 1
        positive = hn | ~(vertical | hp)
        negative = hp & vertical
    return distance


def score(reference: list[str], hypothesis: list[str]) -> dict[str, int | float]:
    if not reference:
        raise ValueError("reference contains no words")
    ref_chars = "".join(reference)
    hyp_chars = "".join(hypothesis)
    word_errors = edit_distance(reference, hypothesis)
    character_errors = edit_distance(ref_chars, hyp_chars)
    return {
        "reference_words": len(reference),
        "word_errors": word_errors,
        "wer": word_errors / len(reference),
        "reference_characters": len(ref_chars),
        "character_errors": character_errors,
        "cer": character_errors / len(ref_chars),
    }


def read_hypothesis(path: Path) -> str:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".txt":
        return text
    if path.suffix.lower() != ".json":
        raise ValueError(f"{path}: expected .txt or transcript JSON")
    data = json.loads(text)
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != 2
        or data.get("artifact_type") != "transcript"
        or not isinstance(data.get("segments"), list)
        or any(
            not isinstance(segment, dict)
            or not isinstance(segment.get("text"), str)
            for segment in data["segments"]
        )
    ):
        raise ValueError(f"{path}: expected schema v2 transcript with text segments")
    if "diarization_status" in data or any(
        "speaker" in segment for segment in data["segments"]
    ):
        raise ValueError(f"{path}: score ordinary ASR (use transcript_asr.json)")
    return " ".join(segment["text"] for segment in data["segments"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Human reference (UTF-8)")
    parser.add_argument("hypothesis", type=Path, nargs="+", help="TXT or ASR JSON")
    args = parser.parse_args(argv)
    try:
        reference = words(args.reference.read_text(encoding="utf-8-sig"))
        rows = [
            {"hypothesis": str(path), **score(reference, words(read_hypothesis(path)))}
            for path in args.hypothesis
        ]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
