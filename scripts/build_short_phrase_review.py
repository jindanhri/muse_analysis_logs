#!/usr/bin/env python3
"""Build an audio-assisted review set for suspicious short WhisperX phrases.

The default selection is deliberately conservative:

* every exact, punctuation-insensitive ``thank you`` and standalone ``you``;
* exact ``yeah``, ``okay``, or ``ok`` only when at least one raw-evidence
  signal is present (low segment log probability, missing/low word alignment,
  isolation, or a nearby exact repeat).

An opt-in expanded mode also queues other short phrases when they have a
configurable minimum number of independent raw-evidence signals.

No row is decided automatically.  The generated decision ledger is blank and
the queue recommendation is always ``listen``.

Usage::

    python scripts/build_short_phrase_review.py \
      FINAL_CLEANED_CSV WHISPERX_ROOT AUDIO_ROOT OUTPUT_DIR \
      [--expanded-max-words {1,2,3}] [--expanded-min-signals N] \
      [--prior-review-queue CSV --prior-review-decisions CSV] [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence


QUEUE_FILENAME = "short_phrase_review_queue.csv"
DECISIONS_FILENAME = "short_phrase_review_decisions.csv"
MANIFEST_FILENAME = "short_phrase_review_audio_manifest.csv"
REPORT_FILENAME = "short_phrase_review_report.md"

TARGET_ALWAYS = frozenset({"thank you", "you"})
TARGET_CONDITIONAL = frozenset({"yeah", "okay", "ok"})
TARGET_PHRASES = TARGET_ALWAYS | TARGET_CONDITIONAL

LOW_AVG_LOGPROB = Decimal("-0.6")
LOW_WORD_SCORE = Decimal("0.25")
ISOLATION_SECONDS = Decimal("10")
REPEAT_SECONDS = Decimal("5")
CLIP_PADDING_SECONDS = Decimal("4")
LONG_SHORT_PHRASE_SECONDS = Decimal("2.5")

REVIEW_FIELDS = (
    "review_rank",
    "review_priority",
    "review_id",
    "source_row_number",
    "normalized_phrase",
    "recommended_action",
    "recommendation_reason",
    "confidence_group_id",
    "blocking_issue_types",
    "advisory_issue_types",
    "risk_signal_count",
    "raw_verification_status",
    "raw_word_count",
    "raw_mean_word_score",
    "raw_min_word_score",
    "raw_previous_gap_sec",
    "raw_next_gap_sec",
    "raw_isolated_10s",
    "same_phrase_within_5s",
    "previous_segment_index",
    "previous_text",
    "next_segment_index",
    "next_text",
    "clip_start_sec",
    "clip_end_sec",
    "audio_source_path",
    "prior_review_status",
)

DECISION_FIELDS = (
    "review_id",
    "transcript_relative_path",
    "segment_index",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
)

MANIFEST_FIELDS = (
    "source_audio",
    "segment_id",
    "start",
    "end",
    "review_id",
    "evidence",
    "source_row_number",
    "study_room_id",
    "publisher_identity",
    "transcript_relative_path",
    "segment_index",
    "text",
    "normalized_phrase",
    "avg_logprob",
    "raw_mean_word_score",
    "review_priority",
)

REQUIRED_SOURCE_FIELDS = {
    "study_id",
    "study_room_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
    "text",
    "recording_start_sec",
    "recording_end_sec",
    "absolute_start_ns",
    "avg_logprob",
    "task_grid",
}

WORD_RE = re.compile(r"[^\W_]+(?:['\N{RIGHT SINGLE QUOTATION MARK}][^\W_]+)*", re.UNICODE)
NONNEGATIVE_INTEGER = re.compile(r"(?:0|[1-9][0-9]*)\Z")


class ShortPhraseReviewError(ValueError):
    """An input or snapshot mismatch prevents a trusted review export."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class RawEvidence:
    word_count: int
    mean_word_score: Decimal | None
    min_word_score: Decimal | None
    previous_gap: Decimal | None
    next_gap: Decimal | None
    isolated: bool
    repeated_within_window: bool
    previous_index: str
    previous_text: str
    next_index: str
    next_text: str
    has_no_speech_probability: bool


@dataclass(frozen=True)
class Candidate:
    source_row_number: int
    source: dict[str, str]
    normalized_phrase: str
    review_id: str
    priority: str
    flags: tuple[str, ...]
    evidence: RawEvidence
    clip_start: Decimal
    clip_end: Decimal
    audio_source: Path


@dataclass(frozen=True)
class BuildSummary:
    input_count: int
    candidate_count: int
    excluded_prior_keep_count: int
    expanded_max_words: int | None
    expanded_min_signals: int
    expanded_present_count: int
    expanded_signal_qualified_count: int
    expanded_additional_count: int
    phrase_counts: dict[str, int]
    priority_counts: dict[str, int]
    room_count: int
    track_count: int
    queue_path: Path
    decisions_path: Path
    manifest_path: Path
    report_path: Path


@dataclass(frozen=True)
class SelectionStats:
    expanded_present_count: int
    expanded_signal_qualified_count: int
    expanded_additional_count: int


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def integer_in_range(
    value: str, *, option: str, minimum: int, maximum: int | None = None
) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{option} must be an integer.") from error
    if parsed < minimum or (maximum is not None and parsed > maximum):
        if maximum is None:
            expected = f"at least {minimum}"
        else:
            expected = f"between {minimum} and {maximum}"
        raise argparse.ArgumentTypeError(f"{option} must be {expected}.")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a focused, blank-decision manual-review set for suspicious "
            "short phrases in a cleaned WhisperX transcript."
        )
    )
    parser.add_argument("final_cleaned_csv", type=Path)
    parser.add_argument("whisperx_root", type=Path)
    parser.add_argument("audio_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--expanded-max-words",
        type=lambda value: integer_in_range(
            value,
            option="--expanded-max-words",
            minimum=1,
            maximum=3,
        ),
        metavar="{1,2,3}",
        help=(
            "Also consider any phrase with at most this many lexical words; "
            "it is queued only when it meets --expanded-min-signals. "
            "Omit this option to preserve the original five-phrase selection."
        ),
    )
    parser.add_argument(
        "--expanded-min-signals",
        type=lambda value: integer_in_range(
            value,
            option="--expanded-min-signals",
            minimum=1,
        ),
        default=2,
        metavar="N",
        help=(
            "Independent raw-evidence signals required for an expanded-scope "
            "phrase (default: 2)."
        ),
    )
    parser.add_argument("--prior-review-queue", type=Path)
    parser.add_argument("--prior-review-decisions", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace all four review outputs if they exist.",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise ShortPhraseReviewError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                raw_header = next(reader)
            except StopIteration as error:
                raise ShortPhraseReviewError(f"{label} CSV is empty: {path}") from error
            fieldnames = tuple(raw_header)
            if not fieldnames or any(not field for field in fieldnames):
                raise ShortPhraseReviewError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted(
                {field for field in fieldnames if fieldnames.count(field) > 1}
            )
            if duplicates:
                raise ShortPhraseReviewError(
                    f"{label} CSV has duplicate columns: {', '.join(duplicates)}"
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fieldnames):
                    raise ShortPhraseReviewError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(fieldnames)}."
                    )
                rows.append(dict(zip(fieldnames, values)))
    except UnicodeError as error:
        raise ShortPhraseReviewError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise ShortPhraseReviewError(
            f"Could not parse {label} CSV {path}: {error}"
        ) from error
    except OSError as error:
        raise ShortPhraseReviewError(
            f"Could not read {label} CSV {path}: {error}"
        ) from error
    return CsvDocument(path=path, fieldnames=fieldnames, rows=tuple(rows))


def require_fields(
    document: CsvDocument, required: Iterable[str], label: str
) -> None:
    missing = sorted(set(required) - set(document.fieldnames))
    if missing:
        raise ShortPhraseReviewError(
            f"{label} CSV is missing required columns: {', '.join(missing)}"
        )


def normalize_phrase(text: str) -> str:
    return " ".join(match.group(0).casefold() for match in WORD_RE.finditer(text))


def parse_decimal(value: str, label: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise ShortPhraseReviewError(f"{label} is not numeric: {value!r}") from error
    if not parsed.is_finite():
        raise ShortPhraseReviewError(f"{label} must be finite: {value!r}")
    return parsed


def parse_nonnegative_integer(value: str, label: str) -> int:
    if not NONNEGATIVE_INTEGER.fullmatch(value):
        raise ShortPhraseReviewError(
            f"{label} must be a non-negative integer: {value!r}"
        )
    return int(value)


def decimal_text(value: Decimal | None) -> str:
    if value is None:
        return ""
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def safe_relative_file(root: Path, raw_value: str, label: str) -> Path:
    supplied = Path(raw_value)
    if supplied.is_absolute() or not supplied.parts or ".." in supplied.parts:
        raise ShortPhraseReviewError(
            f"{label} must be a safe relative path: {raw_value!r}"
        )
    root_resolved = root.resolve()
    resolved = (root_resolved / supplied).resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as error:
        raise ShortPhraseReviewError(
            f"{label} escapes its configured root: {raw_value!r}"
        ) from error
    if not resolved.is_file():
        raise ShortPhraseReviewError(f"{label} does not exist: {resolved}")
    return resolved


def read_raw_payload(path: Path, transcript_path: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ShortPhraseReviewError(
            f"Could not read WhisperX JSON {path}: {error}"
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ShortPhraseReviewError(
            f"WhisperX JSON must contain a segments array: {path}"
        )
    expected_source_path = transcript_path.removesuffix(".whisperx.json")
    source_path = payload.get("source_relative_path")
    if source_path != expected_source_path:
        raise ShortPhraseReviewError(
            f"WhisperX source_relative_path mismatch for {transcript_path}: "
            f"{source_path!r} != {expected_source_path!r}."
        )
    return payload


def raw_segment_decimal(segment: dict[str, Any], field: str, label: str) -> Decimal:
    value = segment.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ShortPhraseReviewError(f"{label} has invalid {field}: {value!r}")
    return parse_decimal(str(value), f"{label} {field}")


def interval_gap(
    start: Decimal, end: Decimal, other_start: Decimal, other_end: Decimal
) -> Decimal:
    if other_end <= start:
        return start - other_end
    if end <= other_start:
        return other_start - end
    return Decimal(0)


def inspect_raw_segment(
    payload: dict[str, Any],
    transcript_path: str,
    segment_index: int,
    source_text: str,
    source_start: Decimal,
    source_end: Decimal,
    source_avg_logprob: Decimal,
    normalized_phrase: str,
) -> RawEvidence:
    segments = payload["segments"]
    if segment_index >= len(segments):
        raise ShortPhraseReviewError(
            f"WhisperX segment index {segment_index} is out of range for "
            f"{transcript_path} ({len(segments)} segments)."
        )
    segment = segments[segment_index]
    if not isinstance(segment, dict):
        raise ShortPhraseReviewError(
            f"WhisperX segment {segment_index} is not an object: {transcript_path}"
        )
    raw_text = segment.get("text")
    if not isinstance(raw_text, str) or raw_text.strip() != source_text:
        raise ShortPhraseReviewError(
            f"WhisperX text mismatch for {transcript_path} segment "
            f"{segment_index}: {raw_text!r} != {source_text!r}."
        )
    raw_start = raw_segment_decimal(segment, "start", "WhisperX segment")
    raw_end = raw_segment_decimal(segment, "end", "WhisperX segment")
    if raw_start != source_start or raw_end != source_end:
        raise ShortPhraseReviewError(
            f"WhisperX timing mismatch for {transcript_path} segment "
            f"{segment_index}: ({raw_start}, {raw_end}) != "
            f"({source_start}, {source_end})."
        )
    raw_avg_logprob = raw_segment_decimal(
        segment, "avg_logprob", "WhisperX segment"
    )
    if raw_avg_logprob != source_avg_logprob:
        raise ShortPhraseReviewError(
            f"WhisperX avg_logprob mismatch for {transcript_path} segment "
            f"{segment_index}: {raw_avg_logprob} != {source_avg_logprob}."
        )

    raw_words = segment.get("words", [])
    if raw_words is None:
        raw_words = []
    if not isinstance(raw_words, list):
        raise ShortPhraseReviewError(
            f"WhisperX words must be an array for {transcript_path} segment "
            f"{segment_index}."
        )
    scores: list[Decimal] = []
    for word_number, word in enumerate(raw_words, start=1):
        if not isinstance(word, dict):
            raise ShortPhraseReviewError(
                f"WhisperX word {word_number} is invalid for {transcript_path} "
                f"segment {segment_index}."
            )
        score = word.get("score")
        if score is None:
            continue
        parsed = parse_decimal(
            str(score),
            f"WhisperX {transcript_path} segment {segment_index} word score",
        )
        if parsed < 0 or parsed > 1:
            raise ShortPhraseReviewError(
                f"WhisperX word score must be within [0, 1]: {score!r}"
            )
        scores.append(parsed)

    previous_gap: Decimal | None = None
    next_gap: Decimal | None = None
    previous_index = ""
    previous_text = ""
    next_index = ""
    next_text = ""
    if segment_index > 0:
        previous = segments[segment_index - 1]
        if not isinstance(previous, dict) or not isinstance(previous.get("text"), str):
            raise ShortPhraseReviewError(
                f"Invalid previous WhisperX segment for {transcript_path} "
                f"segment {segment_index}."
            )
        previous_end = raw_segment_decimal(previous, "end", "Previous WhisperX segment")
        previous_gap = max(Decimal(0), raw_start - previous_end)
        previous_index = str(segment_index - 1)
        previous_text = previous["text"].strip()
    if segment_index + 1 < len(segments):
        following = segments[segment_index + 1]
        if not isinstance(following, dict) or not isinstance(following.get("text"), str):
            raise ShortPhraseReviewError(
                f"Invalid next WhisperX segment for {transcript_path} "
                f"segment {segment_index}."
            )
        following_start = raw_segment_decimal(
            following, "start", "Next WhisperX segment"
        )
        next_gap = max(Decimal(0), following_start - raw_end)
        next_index = str(segment_index + 1)
        next_text = following["text"].strip()

    isolated = (
        (previous_gap is None or previous_gap >= ISOLATION_SECONDS)
        and (next_gap is None or next_gap >= ISOLATION_SECONDS)
    )
    repeated = False
    for other_index, other in enumerate(segments):
        if other_index == segment_index or not isinstance(other, dict):
            continue
        other_text = other.get("text")
        if not isinstance(other_text, str) or normalize_phrase(other_text) != normalized_phrase:
            continue
        other_start = raw_segment_decimal(other, "start", "Repeated WhisperX segment")
        other_end = raw_segment_decimal(other, "end", "Repeated WhisperX segment")
        if interval_gap(raw_start, raw_end, other_start, other_end) <= REPEAT_SECONDS:
            repeated = True
            break

    mean_score = sum(scores, Decimal(0)) / len(scores) if scores else None
    min_score = min(scores) if scores else None
    return RawEvidence(
        word_count=len(raw_words),
        mean_word_score=mean_score,
        min_word_score=min_score,
        previous_gap=previous_gap,
        next_gap=next_gap,
        isolated=isolated,
        repeated_within_window=repeated,
        previous_index=previous_index,
        previous_text=previous_text,
        next_index=next_index,
        next_text=next_text,
        has_no_speech_probability="no_speech_prob" in segment,
    )


def load_prior_keeps(
    queue_path: Path | None, decisions_path: Path | None
) -> set[tuple[str, str]]:
    if (queue_path is None) != (decisions_path is None):
        raise ShortPhraseReviewError(
            "--prior-review-queue and --prior-review-decisions must be supplied together."
        )
    if queue_path is None or decisions_path is None:
        return set()
    queue = read_csv_document(queue_path, "Prior review queue")
    decisions = read_csv_document(decisions_path, "Prior review decisions")
    require_fields(
        queue,
        {"review_id", "transcript_relative_path", "segment_index"},
        "Prior review queue",
    )
    require_fields(
        decisions,
        {"review_id", "transcript_relative_path", "segment_index", "decision"},
        "Prior review decisions",
    )
    queue_by_id: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(queue.rows, start=2):
        review_id = row["review_id"]
        if not review_id or review_id in queue_by_id:
            raise ShortPhraseReviewError(
                f"Prior review queue line {line_number} has blank/duplicate review_id "
                f"{review_id!r}."
            )
        queue_by_id[review_id] = row
    decisions_by_id: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(decisions.rows, start=2):
        review_id = row["review_id"]
        if not review_id or review_id in decisions_by_id:
            raise ShortPhraseReviewError(
                f"Prior review decisions line {line_number} has blank/duplicate "
                f"review_id {review_id!r}."
            )
        decisions_by_id[review_id] = row
    if set(queue_by_id) != set(decisions_by_id):
        raise ShortPhraseReviewError(
            "Prior review queue and decisions must contain exactly the same review IDs."
        )
    kept: set[tuple[str, str]] = set()
    for review_id, queue_row in queue_by_id.items():
        decision_row = decisions_by_id[review_id]
        queue_key = (
            queue_row["transcript_relative_path"],
            queue_row["segment_index"],
        )
        decision_key = (
            decision_row["transcript_relative_path"],
            decision_row["segment_index"],
        )
        if queue_key != decision_key:
            raise ShortPhraseReviewError(
                f"Prior decision {review_id!r} does not match its queue key."
            )
        if decision_row["decision"].strip().casefold() == "keep":
            kept.add(queue_key)
    return kept


def stable_review_id(source: dict[str, str]) -> str:
    rendered = "\0".join(
        (
            source["study_id"],
            source["transcript_relative_path"],
            source["segment_index"],
        )
    )
    return "SP-" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]


def priority_for(phrase: str, flags: Sequence[str]) -> str:
    signal_count = len(flags)
    if phrase == "you" or signal_count >= 3:
        return "high"
    if phrase == "thank you" and signal_count >= 2:
        return "high"
    if signal_count >= 1 or phrase in TARGET_ALWAYS:
        return "medium"
    return "low"


def recommendation_reason(phrase: str, flags: Sequence[str]) -> str:
    intro = (
        f"Exact short phrase {phrase!r} needs listening; short generic phrases "
        "can be real speech or WhisperX hallucinations."
    )
    if not flags:
        return intro + " No additional raw-risk signal was found."
    readable = {
        "low_avg_logprob": "avg_logprob is at or below -0.6",
        "missing_word_alignment": "WhisperX supplied no scored word alignment",
        "low_word_alignment": "mean word-alignment score is at or below 0.25",
        "isolated_raw_segment": "the raw segment is at least 10 seconds from speech on both sides",
        "near_exact_repeat": "the same exact phrase repeats within 5 seconds",
        "long_aligned_interval": "the short phrase spans more than 2.5 aligned seconds",
    }
    return intro + " Evidence: " + "; ".join(readable[flag] for flag in flags) + "."


def build_candidates(
    source: CsvDocument,
    whisperx_root: Path,
    audio_root: Path,
    prior_keeps: set[tuple[str, str]],
    *,
    expanded_max_words: int | None,
    expanded_min_signals: int,
) -> tuple[list[Candidate], int, dict[str, int], SelectionStats]:
    require_fields(source, REQUIRED_SOURCE_FIELDS, "Final cleaned transcript")
    collisions = sorted(set(REVIEW_FIELDS) & set(source.fieldnames))
    if collisions:
        raise ShortPhraseReviewError(
            "Source schema collides with generated review fields: "
            + ", ".join(collisions)
        )
    if not whisperx_root.is_dir():
        raise ShortPhraseReviewError(f"WhisperX root is not a directory: {whisperx_root}")
    if not audio_root.is_dir():
        raise ShortPhraseReviewError(f"Audio root is not a directory: {audio_root}")

    raw_cache: dict[str, dict[str, Any]] = {}
    candidates: list[Candidate] = []
    source_keys: set[tuple[str, str, str]] = set()
    review_ids: set[str] = set()
    excluded_prior_keeps = 0
    exact_counts: Counter[str] = Counter()
    expanded_present_count = 0
    expanded_signal_qualified_count = 0
    expanded_additional_count = 0

    for source_row_number, row in enumerate(source.rows, start=2):
        key = (row["study_id"], row["transcript_relative_path"], row["segment_index"])
        if key in source_keys:
            raise ShortPhraseReviewError(
                f"Final cleaned transcript has duplicate key at line "
                f"{source_row_number}: {key!r}."
            )
        source_keys.add(key)
        phrase = normalize_phrase(row["text"])
        word_count = len(phrase.split())
        in_expanded_scope = (
            expanded_max_words is not None
            and 1 <= word_count <= expanded_max_words
        )
        if in_expanded_scope:
            expanded_present_count += 1
        if phrase not in TARGET_PHRASES and not in_expanded_scope:
            continue
        if phrase in TARGET_PHRASES:
            exact_counts[phrase] += 1
        segment_index = parse_nonnegative_integer(
            row["segment_index"],
            f"Final cleaned transcript line {source_row_number} segment_index",
        )
        start = parse_decimal(
            row["recording_start_sec"],
            f"Final cleaned transcript line {source_row_number} recording_start_sec",
        )
        end = parse_decimal(
            row["recording_end_sec"],
            f"Final cleaned transcript line {source_row_number} recording_end_sec",
        )
        avg_logprob = parse_decimal(
            row["avg_logprob"],
            f"Final cleaned transcript line {source_row_number} avg_logprob",
        )
        if start < 0 or end <= start:
            raise ShortPhraseReviewError(
                f"Final cleaned transcript line {source_row_number} has invalid "
                f"recording interval [{start}, {end})."
            )
        transcript_path = row["transcript_relative_path"]
        if transcript_path not in raw_cache:
            raw_path = safe_relative_file(
                whisperx_root, transcript_path, "WhisperX transcript path"
            )
            raw_cache[transcript_path] = read_raw_payload(raw_path, transcript_path)
        evidence = inspect_raw_segment(
            raw_cache[transcript_path],
            transcript_path,
            segment_index,
            row["text"],
            start,
            end,
            avg_logprob,
            phrase,
        )
        flags: list[str] = []
        if avg_logprob <= LOW_AVG_LOGPROB:
            flags.append("low_avg_logprob")
        if evidence.mean_word_score is None:
            flags.append("missing_word_alignment")
        elif evidence.mean_word_score <= LOW_WORD_SCORE:
            flags.append("low_word_alignment")
        if evidence.isolated:
            flags.append("isolated_raw_segment")
        if evidence.repeated_within_window:
            flags.append("near_exact_repeat")
        if end - start > LONG_SHORT_PHRASE_SECONDS:
            flags.append("long_aligned_interval")
        legacy_selected = phrase in TARGET_ALWAYS or (
            phrase in TARGET_CONDITIONAL and bool(flags)
        )
        expanded_selected = (
            in_expanded_scope and len(flags) >= expanded_min_signals
        )
        if expanded_selected:
            expanded_signal_qualified_count += 1
        selected = legacy_selected or expanded_selected
        if not selected:
            continue
        prior_key = (transcript_path, row["segment_index"])
        if prior_key in prior_keeps:
            excluded_prior_keeps += 1
            continue
        if expanded_selected and not legacy_selected:
            expanded_additional_count += 1
        audio_source = safe_relative_file(
            audio_root, row["media_relative_path"], "Recording media path"
        )
        review_id = stable_review_id(row)
        if review_id in review_ids:
            raise ShortPhraseReviewError(
                f"Stable review ID collision for {review_id}: {key!r}."
            )
        review_ids.add(review_id)
        clip_start = max(Decimal(0), start - CLIP_PADDING_SECONDS)
        clip_end = end + CLIP_PADDING_SECONDS
        candidates.append(
            Candidate(
                source_row_number=source_row_number,
                source=dict(row),
                normalized_phrase=phrase,
                review_id=review_id,
                priority=priority_for(phrase, flags),
                flags=tuple(flags),
                evidence=evidence,
                clip_start=clip_start,
                clip_end=clip_end,
                audio_source=audio_source,
            )
        )
    return (
        candidates,
        excluded_prior_keeps,
        dict(exact_counts),
        SelectionStats(
            expanded_present_count=expanded_present_count,
            expanded_signal_qualified_count=expanded_signal_qualified_count,
            expanded_additional_count=expanded_additional_count,
        ),
    )


def candidate_sort_key(candidate: Candidate) -> tuple[Any, ...]:
    priority_order = {"high": 0, "medium": 1, "low": 2}
    phrase_order = {"you": 0, "thank you": 1, "yeah": 2, "okay": 3, "ok": 4}
    return (
        priority_order[candidate.priority],
        -len(candidate.flags),
        phrase_order.get(candidate.normalized_phrase, len(phrase_order)),
        candidate.normalized_phrase,
        parse_nonnegative_integer(candidate.source["absolute_start_ns"], "absolute_start_ns"),
        candidate.source["transcript_relative_path"],
        parse_nonnegative_integer(candidate.source["segment_index"], "segment_index"),
    )


def render_queue_rows(
    candidates: Sequence[Candidate], source_fields: Sequence[str]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for rank, candidate in enumerate(candidates, start=1):
        evidence = candidate.evidence
        metadata = {
            "review_rank": str(rank),
            "review_priority": candidate.priority,
            "review_id": candidate.review_id,
            "source_row_number": str(candidate.source_row_number),
            "normalized_phrase": candidate.normalized_phrase,
            "recommended_action": "listen",
            "recommendation_reason": recommendation_reason(
                candidate.normalized_phrase, candidate.flags
            ),
            "confidence_group_id": (
                f"short_phrase:{candidate.normalized_phrase}:{candidate.priority}"
            ),
            "blocking_issue_types": "",
            "advisory_issue_types": ";".join(candidate.flags),
            "risk_signal_count": str(len(candidate.flags)),
            "raw_verification_status": "exact_match",
            "raw_word_count": str(evidence.word_count),
            "raw_mean_word_score": decimal_text(evidence.mean_word_score),
            "raw_min_word_score": decimal_text(evidence.min_word_score),
            "raw_previous_gap_sec": decimal_text(evidence.previous_gap),
            "raw_next_gap_sec": decimal_text(evidence.next_gap),
            "raw_isolated_10s": str(evidence.isolated).lower(),
            "same_phrase_within_5s": str(evidence.repeated_within_window).lower(),
            "previous_segment_index": evidence.previous_index,
            "previous_text": evidence.previous_text,
            "next_segment_index": evidence.next_index,
            "next_text": evidence.next_text,
            "clip_start_sec": decimal_text(candidate.clip_start),
            "clip_end_sec": decimal_text(candidate.clip_end),
            "audio_source_path": str(candidate.audio_source),
            "prior_review_status": "not_previously_kept",
        }
        rendered = {**metadata, **{field: candidate.source[field] for field in source_fields}}
        rows.append(rendered)
    return rows


def render_decision_rows(candidates: Sequence[Candidate]) -> list[dict[str, str]]:
    return [
        {
            "review_id": candidate.review_id,
            "transcript_relative_path": candidate.source["transcript_relative_path"],
            "segment_index": candidate.source["segment_index"],
            "decision": "",
            "decision_reason": "",
            "decided_by": "",
            "decided_at_utc": "",
        }
        for candidate in candidates
    ]


def render_manifest_rows(candidates: Sequence[Candidate]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for candidate in candidates:
        mean_score = decimal_text(candidate.evidence.mean_word_score) or "missing"
        evidence = (
            f"phrase={candidate.normalized_phrase}; priority={candidate.priority}; "
            f"flags={','.join(candidate.flags) or 'none'}; "
            f"raw_mean_word_score={mean_score}; avg_logprob="
            f"{candidate.source['avg_logprob']}"
        )
        rows.append(
            {
                "source_audio": candidate.source["media_relative_path"],
                "segment_id": candidate.review_id,
                "start": decimal_text(candidate.clip_start),
                "end": decimal_text(candidate.clip_end),
                "review_id": candidate.review_id,
                "evidence": evidence,
                "source_row_number": str(candidate.source_row_number),
                "study_room_id": candidate.source["study_room_id"],
                "publisher_identity": candidate.source["publisher_identity"],
                "transcript_relative_path": candidate.source[
                    "transcript_relative_path"
                ],
                "segment_index": candidate.source["segment_index"],
                "text": candidate.source["text"],
                "normalized_phrase": candidate.normalized_phrase,
                "avg_logprob": candidate.source["avg_logprob"],
                "raw_mean_word_score": decimal_text(
                    candidate.evidence.mean_word_score
                ),
                "review_priority": candidate.priority,
            }
        )
    return rows


def render_report(
    source: CsvDocument,
    candidates: Sequence[Candidate],
    exact_counts: dict[str, int],
    excluded_prior_keeps: int,
    *,
    expanded_max_words: int | None,
    expanded_min_signals: int,
    selection_stats: SelectionStats,
) -> str:
    phrase_counts = Counter(candidate.normalized_phrase for candidate in candidates)
    priority_counts = Counter(candidate.priority for candidate in candidates)
    flag_counts = Counter(flag for candidate in candidates for flag in candidate.flags)
    rooms = {candidate.source["study_room_id"] for candidate in candidates}
    tracks = {candidate.source["transcript_relative_path"] for candidate in candidates}
    no_speech_count = sum(
        candidate.evidence.has_no_speech_probability for candidate in candidates
    )
    lines = [
        "# Short-Phrase WhisperX Review Report",
        "",
        "This report prioritizes listening; it does not declare or remove any row.",
        "",
        "## Scope",
        "",
        f"- Final cleaned input rows: {len(source.rows):,}",
        f"- Manual-review candidates: {len(candidates):,}",
        f"- Rooms represented: {len(rooms)}",
        f"- Recording/transcript tracks represented: {len(tracks)}",
        f"- Previously explicit `keep` rows excluded: {excluded_prior_keeps}",
        (
            "- Selection mode: original five-phrase rules"
            if expanded_max_words is None
            else (
                "- Selection mode: original five-phrase rules plus expanded "
                f"phrases of at most {expanded_max_words} lexical word(s) with "
                f"at least {expanded_min_signals} independent raw-evidence signal(s)"
            )
        ),
        "",
        "| Normalized phrase | Present in final CSV | Queued |",
        "|---|---:|---:|",
    ]
    for phrase in ("thank you", "you", "yeah", "okay", "ok"):
        lines.append(
            f"| `{phrase}` | {exact_counts.get(phrase, 0):,} | "
            f"{phrase_counts.get(phrase, 0):,} |"
        )
    if expanded_max_words is not None:
        lines.extend(
            [
                "",
                "## Expanded scope",
                "",
                f"- Maximum lexical words: {expanded_max_words}",
                f"- Minimum independent raw-evidence signals: "
                f"{expanded_min_signals}",
                f"- Rows present within expanded word-count scope: "
                f"{selection_stats.expanded_present_count:,}",
                f"- Expanded-scope rows meeting the signal threshold: "
                f"{selection_stats.expanded_signal_qualified_count:,}",
                f"- Additional queued rows beyond the original five-phrase "
                f"rules: {selection_stats.expanded_additional_count:,}",
            ]
        )
    lines.extend(
        [
            "",
            "## Priority",
            "",
            "| Priority | Rows |",
            "|---|---:|",
        ]
    )
    for priority in ("high", "medium", "low"):
        lines.append(f"| {priority} | {priority_counts.get(priority, 0):,} |")
    lines.extend(
        [
            "",
            "## Evidence signals",
            "",
            "| Signal | Rows |",
            "|---|---:|",
        ]
    )
    for flag in (
        "low_avg_logprob",
        "missing_word_alignment",
        "low_word_alignment",
        "isolated_raw_segment",
        "near_exact_repeat",
        "long_aligned_interval",
    ):
        lines.append(f"| `{flag}` | {flag_counts.get(flag, 0):,} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Exact `thank you` and standalone `you` are always queued because they "
            "show a systemic isolated/repeated pattern in this corpus.",
            "- `yeah`, `okay`, and `ok` are queued only when at least one evidence "
            "signal is present.",
            (
                "- Expanded short phrases are not queued from word count alone; "
                f"they require at least {expanded_min_signals} independent "
                "raw-evidence signals."
                if expanded_max_words is not None
                else "- Expanded short-phrase selection was not enabled."
            ),
            "- `avg_logprob` is a decoding heuristic, not a calibrated probability "
            "that a phrase is correct.",
            "- WhisperX word `score` measures forced-alignment confidence, not "
            "semantic correctness.",
            f"- Candidate raw segments exposing `no_speech_prob`: {no_speech_count}. "
            "When zero, silence probability cannot be recovered from these saved JSONs.",
            "- The audio clip and conversational context are authoritative. All "
            "generated decisions are intentionally blank.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_output_paths(output_dir: Path, overwrite: bool) -> tuple[Path, ...]:
    outputs = (
        output_dir / QUEUE_FILENAME,
        output_dir / DECISIONS_FILENAME,
        output_dir / MANIFEST_FILENAME,
        output_dir / REPORT_FILENAME,
    )
    if output_dir.exists() and not output_dir.is_dir():
        raise ShortPhraseReviewError(f"Output path is not a directory: {output_dir}")
    for output in outputs:
        if output.exists() and not output.is_file():
            raise ShortPhraseReviewError(f"Output target is not a file: {output}")
    if not overwrite:
        existing = [str(output) for output in outputs if output.exists()]
        if existing:
            raise FileExistsError(
                "Short-phrase review output already exists: "
                + ", ".join(existing)
                + ". Re-run with --overwrite to replace all four files."
            )
    return outputs


def stage_csv(
    target: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, str]]
) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            writer = csv.DictWriter(
                output_file,
                fieldnames=list(fieldnames),
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def stage_text(target: Path, content: str) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def commit_outputs(staged: Sequence[Path], targets: Sequence[Path]) -> None:
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        for target in targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                "wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".backup",
                delete=False,
            ) as backup_file:
                backup = Path(backup_file.name)
            try:
                shutil.copy2(target, backup)
            except Exception:
                backup.unlink(missing_ok=True)
                raise
            backups[target] = backup
        for staged_path, target in zip(staged, targets):
            os.replace(staged_path, target)
            replaced.append(target)
    except Exception as commit_error:
        rollback_errors: list[str] = []
        for target in reversed(replaced):
            backup = backups.get(target)
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except Exception as rollback_error:  # pragma: no cover
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise ShortPhraseReviewError(
                "Short-phrase output commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)


def build_short_phrase_review(
    final_cleaned_csv: Path,
    whisperx_root: Path,
    audio_root: Path,
    output_dir: Path,
    *,
    expanded_max_words: int | None = None,
    expanded_min_signals: int = 2,
    prior_review_queue: Path | None = None,
    prior_review_decisions: Path | None = None,
    overwrite: bool = False,
) -> BuildSummary:
    if (
        isinstance(expanded_max_words, bool)
        or (
            expanded_max_words is not None
            and (
                not isinstance(expanded_max_words, int)
                or not 1 <= expanded_max_words <= 3
            )
        )
    ):
        raise ShortPhraseReviewError(
            "expanded_max_words must be an integer from 1 through 3 or None."
        )
    if (
        isinstance(expanded_min_signals, bool)
        or not isinstance(expanded_min_signals, int)
        or expanded_min_signals < 1
    ):
        raise ShortPhraseReviewError(
            "expanded_min_signals must be a positive integer."
        )
    targets = validate_output_paths(output_dir, overwrite)
    source = read_csv_document(final_cleaned_csv, "Final cleaned transcript")
    prior_keeps = load_prior_keeps(prior_review_queue, prior_review_decisions)
    candidates, excluded_prior_keeps, exact_counts, selection_stats = build_candidates(
        source,
        whisperx_root,
        audio_root,
        prior_keeps,
        expanded_max_words=expanded_max_words,
        expanded_min_signals=expanded_min_signals,
    )
    candidates.sort(key=candidate_sort_key)
    queue_rows = render_queue_rows(candidates, source.fieldnames)
    decision_rows = render_decision_rows(candidates)
    manifest_rows = render_manifest_rows(candidates)
    report = render_report(
        source,
        candidates,
        exact_counts,
        excluded_prior_keeps,
        expanded_max_words=expanded_max_words,
        expanded_min_signals=expanded_min_signals,
        selection_stats=selection_stats,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    try:
        staged.append(
            stage_csv(targets[0], (*REVIEW_FIELDS, *source.fieldnames), queue_rows)
        )
        staged.append(stage_csv(targets[1], DECISION_FIELDS, decision_rows))
        staged.append(stage_csv(targets[2], MANIFEST_FIELDS, manifest_rows))
        staged.append(stage_text(targets[3], report))
        commit_outputs(staged, targets)
    except Exception:
        for path in staged:
            path.unlink(missing_ok=True)
        raise

    phrase_counts = dict(Counter(candidate.normalized_phrase for candidate in candidates))
    priority_counts = dict(Counter(candidate.priority for candidate in candidates))
    return BuildSummary(
        input_count=len(source.rows),
        candidate_count=len(candidates),
        excluded_prior_keep_count=excluded_prior_keeps,
        expanded_max_words=expanded_max_words,
        expanded_min_signals=expanded_min_signals,
        expanded_present_count=selection_stats.expanded_present_count,
        expanded_signal_qualified_count=(
            selection_stats.expanded_signal_qualified_count
        ),
        expanded_additional_count=selection_stats.expanded_additional_count,
        phrase_counts=phrase_counts,
        priority_counts=priority_counts,
        room_count=len({candidate.source["study_room_id"] for candidate in candidates}),
        track_count=len(
            {candidate.source["transcript_relative_path"] for candidate in candidates}
        ),
        queue_path=targets[0],
        decisions_path=targets[1],
        manifest_path=targets[2],
        report_path=targets[3],
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_short_phrase_review(
            final_cleaned_csv=args.final_cleaned_csv,
            whisperx_root=args.whisperx_root,
            audio_root=args.audio_root,
            output_dir=args.output_dir,
            expanded_max_words=args.expanded_max_words,
            expanded_min_signals=args.expanded_min_signals,
            prior_review_queue=args.prior_review_queue,
            prior_review_decisions=args.prior_review_decisions,
            overwrite=args.overwrite,
        )
    except (ShortPhraseReviewError, FileExistsError) as error:
        eprint(f"ERROR: {error}")
        return 2
    except OSError as error:
        eprint(f"ERROR: {error}")
        return 1
    print(
        "Short-phrase review summary: "
        f"input={summary.input_count}, candidates={summary.candidate_count}, "
        f"excluded_prior_keep={summary.excluded_prior_keep_count}, "
        f"expanded_max_words={summary.expanded_max_words}, "
        f"expanded_min_signals={summary.expanded_min_signals}, "
        f"expanded_additional={summary.expanded_additional_count}, "
        f"rooms={summary.room_count}, tracks={summary.track_count}, "
        f"phrases={summary.phrase_counts}, priorities={summary.priority_counts}"
    )
    for output in (
        summary.queue_path,
        summary.decisions_path,
        summary.manifest_path,
        summary.report_path,
    ):
        print(f"Wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
