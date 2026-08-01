#!/usr/bin/env python3
"""Build an audio-assisted review set for participants with sparse speech.

"Sparse" means that a rostered participant has between one and a configurable
maximum number of retained utterances in total across task grids 4, 5, and 6.
The default maximum is nine.  Counts are aggregated at the
study/room/participant/session level; they are not evaluated separately in
each grid.  Participants with zero retained utterances are included in the
participant summary, but cannot contribute an utterance-level audio clip.

No transcript decision is made automatically.  The generated decision ledger
is blank and every queued utterance has a ``listen`` recommendation.

Usage::

    python scripts/build_sparse_speaker_review.py \
      FINAL_CLEANED_CSV ROOM_GRID_SPEAKING_SUMMARY_CSV \
      WHISPERX_ROOT AUDIO_ROOT OUTPUT_DIR \
      [--max-utterances N] [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence


PARTICIPANTS_FILENAME = "sparse_speaker_participants.csv"
QUEUE_FILENAME = "sparse_speaker_review_queue.csv"
DECISIONS_FILENAME = "sparse_speaker_review_decisions.csv"
MANIFEST_FILENAME = "sparse_speaker_review_audio_manifest.csv"
REPORT_FILENAME = "sparse_speaker_review_report.md"

TARGET_GRIDS = ("4", "5", "6")
MAX_SPARSE_UTTERANCES = 9
CLIP_PADDING_SECONDS = Decimal("4")
LOW_AVG_LOGPROB = Decimal("-0.6")
LOW_WORD_SCORE = Decimal("0.25")
ISOLATION_SECONDS = Decimal("10")

SUMMARY_BASE_FIELDS = {
    "studyId",
    "roomId",
    "grid",
    "roomName",
    "roomTotalUtteranceCount",
    "roomTotalSpeakingDurationSeconds",
}
SUMMARY_SLOT_FIELDS = {
    field
    for slot in range(1, 5)
    for field in (
        f"player{slot}ParticipantId",
        f"player{slot}SessionId",
        f"player{slot}UtteranceCount",
        f"player{slot}SpeakingDurationSeconds",
    )
}
SUMMARY_REQUIRED_FIELDS = SUMMARY_BASE_FIELDS | SUMMARY_SLOT_FIELDS

SOURCE_REQUIRED_FIELDS = {
    "study_id",
    "study_room_id",
    "room_name",
    "participant_id",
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
    "task_overlap_sec",
}

PARTICIPANT_FIELDS = (
    "participant_review_rank",
    "study_id",
    "study_room_id",
    "room_name",
    "participant_id",
    "publisher_identity",
    "total_utterance_count",
    "total_speaking_duration_seconds",
    "grid_4_utterance_count",
    "grid_4_speaking_duration_seconds",
    "grid_5_utterance_count",
    "grid_5_speaking_duration_seconds",
    "grid_6_utterance_count",
    "grid_6_speaking_duration_seconds",
    "review_priority",
    "review_status",
    "queued_utterance_count",
)

REVIEW_FIELDS = (
    "review_rank",
    "review_priority",
    "review_id",
    "source_row_number",
    "participant_total_utterance_count",
    "participant_total_speaking_duration_seconds",
    "grid_4_utterance_count",
    "grid_4_speaking_duration_seconds",
    "grid_5_utterance_count",
    "grid_5_speaking_duration_seconds",
    "grid_6_utterance_count",
    "grid_6_speaking_duration_seconds",
    "recommended_action",
    "recommendation_reason",
    "confidence_group_id",
    "blocking_issue_types",
    "advisory_issue_types",
    "raw_verification_status",
    "raw_word_count",
    "raw_scored_word_count",
    "raw_mean_word_score",
    "raw_min_word_score",
    "raw_no_speech_prob",
    "raw_previous_gap_sec",
    "raw_next_gap_sec",
    "raw_isolated_10s",
    "previous_segment_index",
    "previous_text",
    "next_segment_index",
    "next_text",
    "clip_start_sec",
    "clip_end_sec",
    "audio_source_path",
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
    "participant_id",
    "publisher_identity",
    "participant_total_utterance_count",
    "task_grid",
    "transcript_relative_path",
    "segment_index",
    "text",
    "avg_logprob",
    "raw_mean_word_score",
    "review_priority",
)


class SparseSpeakerReviewError(ValueError):
    """An input or snapshot mismatch prevents a trusted review export."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class ParticipantSummary:
    study_id: str
    room_id: str
    room_name: str
    participant_id: str
    publisher_identity: str
    grid_counts: dict[str, int]
    grid_durations: dict[str, Decimal]

    @property
    def total_count(self) -> int:
        return sum(self.grid_counts.values())

    @property
    def total_duration(self) -> Decimal:
        return sum(self.grid_durations.values(), Decimal(0))

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (
            self.study_id,
            self.room_id,
            self.participant_id,
            self.publisher_identity,
        )


@dataclass(frozen=True)
class RawEvidence:
    word_count: int
    scored_word_count: int
    mean_word_score: Decimal | None
    min_word_score: Decimal | None
    no_speech_prob: Decimal | None
    previous_gap: Decimal | None
    next_gap: Decimal | None
    isolated: bool
    previous_index: str
    previous_text: str
    next_index: str
    next_text: str


@dataclass(frozen=True)
class Candidate:
    source_row_number: int
    source: dict[str, str]
    participant: ParticipantSummary
    review_id: str
    priority: str
    flags: tuple[str, ...]
    evidence: RawEvidence
    clip_start: Decimal
    clip_end: Decimal
    audio_source: Path


@dataclass(frozen=True)
class BuildSummary:
    source_count: int
    max_utterances: int
    sparse_participant_count: int
    zero_participant_count: int
    candidate_count: int
    room_count: int
    participant_path: Path
    queue_path: Path
    decisions_path: Path
    manifest_path: Path
    report_path: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a blank-decision audio review for participants at or below "
            "a configurable retained-utterance maximum across task grids "
            "4, 5, and 6."
        )
    )
    parser.add_argument("final_cleaned_csv", type=Path)
    parser.add_argument("speaking_summary_csv", type=Path)
    parser.add_argument("whisperx_root", type=Path)
    parser.add_argument("audio_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--max-utterances",
        type=int,
        default=MAX_SPARSE_UTTERANCES,
        help=(
            "Queue participants with between one and this many retained "
            f"utterances (default: {MAX_SPARSE_UTTERANCES})."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace all five review outputs if they exist.",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise SparseSpeakerReviewError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                header = tuple(next(reader))
            except StopIteration as error:
                raise SparseSpeakerReviewError(f"{label} CSV is empty: {path}") from error
            if not header or any(not field for field in header):
                raise SparseSpeakerReviewError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted({field for field in header if header.count(field) > 1})
            if duplicates:
                raise SparseSpeakerReviewError(
                    f"{label} CSV has duplicate columns: {', '.join(duplicates)}"
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise SparseSpeakerReviewError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(header)}."
                    )
                rows.append(dict(zip(header, values)))
    except UnicodeError as error:
        raise SparseSpeakerReviewError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise SparseSpeakerReviewError(
            f"Could not parse {label} CSV {path}: {error}"
        ) from error
    except OSError as error:
        raise SparseSpeakerReviewError(
            f"Could not read {label} CSV {path}: {error}"
        ) from error
    return CsvDocument(path=path, fieldnames=header, rows=tuple(rows))


def require_fields(document: CsvDocument, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(document.fieldnames))
    if missing:
        raise SparseSpeakerReviewError(
            f"{label} CSV is missing required columns: {', '.join(missing)}"
        )


def parse_decimal(value: str, label: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise SparseSpeakerReviewError(f"{label} is not numeric: {value!r}") from error
    if not parsed.is_finite():
        raise SparseSpeakerReviewError(f"{label} must be finite: {value!r}")
    return parsed


def parse_nonnegative_integer(value: str, label: str) -> int:
    if not value or not value.isascii() or not value.isdigit():
        raise SparseSpeakerReviewError(
            f"{label} must be a non-negative integer: {value!r}"
        )
    parsed = int(value)
    if str(parsed) != value:
        raise SparseSpeakerReviewError(
            f"{label} must use canonical integer notation: {value!r}"
        )
    return parsed


def validate_max_utterances(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SparseSpeakerReviewError(
            f"max_utterances must be a positive integer: {value!r}"
        )
    return value


def decimal_text(value: Decimal | None) -> str:
    if value is None:
        return ""
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def duration_text(value: Decimal) -> str:
    return format(value, ".9f")


def safe_relative_file(root: Path, raw_value: str, label: str) -> Path:
    supplied = Path(raw_value)
    if supplied.is_absolute() or not supplied.parts or ".." in supplied.parts:
        raise SparseSpeakerReviewError(
            f"{label} must be a safe relative path: {raw_value!r}"
        )
    root_resolved = root.resolve()
    resolved = (root_resolved / supplied).resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as error:
        raise SparseSpeakerReviewError(
            f"{label} escapes its configured root: {raw_value!r}"
        ) from error
    if not resolved.is_file():
        raise SparseSpeakerReviewError(f"{label} does not exist: {resolved}")
    return resolved


def load_speaking_summary(
    document: CsvDocument,
) -> tuple[
    dict[tuple[str, str, str, str], ParticipantSummary],
    Counter[tuple[str, str, str, str, str]],
]:
    require_fields(document, SUMMARY_REQUIRED_FIELDS, "Speaking summary")
    if not document.rows:
        raise SparseSpeakerReviewError("Speaking summary CSV has no data rows.")

    room_rows: dict[
        tuple[str, str], dict[str, tuple[str, tuple[tuple[str, str], ...], dict[int, tuple[int, Decimal]]]]
    ] = defaultdict(dict)
    expected_counts: Counter[tuple[str, str, str, str, str]] = Counter()

    for line_number, row in enumerate(document.rows, start=2):
        study_id = row["studyId"]
        room_id = row["roomId"]
        grid = row["grid"]
        room_name = row["roomName"]
        if not study_id or not room_id or not room_name:
            raise SparseSpeakerReviewError(
                f"Speaking summary line {line_number} has a blank room identity field."
            )
        if grid not in TARGET_GRIDS:
            raise SparseSpeakerReviewError(
                f"Speaking summary line {line_number} has unexpected grid {grid!r}; "
                f"expected {', '.join(TARGET_GRIDS)}."
            )
        room_key = (study_id, room_id)
        if grid in room_rows[room_key]:
            raise SparseSpeakerReviewError(
                f"Speaking summary has duplicate study/room/grid {room_key + (grid,)!r}."
            )

        slots: list[tuple[str, str]] = []
        slot_values: dict[int, tuple[int, Decimal]] = {}
        for slot in range(1, 5):
            participant_id = row[f"player{slot}ParticipantId"]
            publisher_identity = row[f"player{slot}SessionId"]
            if not participant_id or not publisher_identity:
                raise SparseSpeakerReviewError(
                    f"Speaking summary line {line_number} has a blank player {slot} identity."
                )
            count = parse_nonnegative_integer(
                row[f"player{slot}UtteranceCount"],
                f"Speaking summary line {line_number} player {slot} utterance count",
            )
            duration = parse_decimal(
                row[f"player{slot}SpeakingDurationSeconds"],
                f"Speaking summary line {line_number} player {slot} duration",
            )
            if duration < 0 or (count == 0) != (duration == 0):
                raise SparseSpeakerReviewError(
                    f"Speaking summary line {line_number} player {slot} count/duration "
                    "must both be zero or both be positive."
                )
            slots.append((participant_id, publisher_identity))
            slot_values[slot] = (count, duration)
            expected_counts[
                (study_id, room_id, grid, participant_id, publisher_identity)
            ] = count

        if len({participant for participant, _session in slots}) != 4:
            raise SparseSpeakerReviewError(
                f"Speaking summary line {line_number} repeats a participant ID."
            )
        if len({session for _participant, session in slots}) != 4:
            raise SparseSpeakerReviewError(
                f"Speaking summary line {line_number} repeats a player session ID."
            )
        room_total = parse_nonnegative_integer(
            row["roomTotalUtteranceCount"],
            f"Speaking summary line {line_number} room total utterance count",
        )
        if room_total != sum(count for count, _duration in slot_values.values()):
            raise SparseSpeakerReviewError(
                f"Speaking summary line {line_number} room total utterance count "
                "does not equal the four player counts."
            )
        room_duration = parse_decimal(
            row["roomTotalSpeakingDurationSeconds"],
            f"Speaking summary line {line_number} room total duration",
        )
        if room_duration != sum(
            (duration for _count, duration in slot_values.values()), Decimal(0)
        ):
            raise SparseSpeakerReviewError(
                f"Speaking summary line {line_number} room total duration does not "
                "equal the four player durations."
            )
        room_rows[room_key][grid] = (room_name, tuple(slots), slot_values)

    participants: dict[tuple[str, str, str, str], ParticipantSummary] = {}
    for (study_id, room_id), grids in room_rows.items():
        missing_grids = sorted(set(TARGET_GRIDS) - set(grids))
        if missing_grids:
            raise SparseSpeakerReviewError(
                f"Speaking summary room {(study_id, room_id)!r} is missing grid(s): "
                + ", ".join(missing_grids)
            )
        first_name, first_slots, _values = grids[TARGET_GRIDS[0]]
        for grid in TARGET_GRIDS[1:]:
            name, slots, _grid_values = grids[grid]
            if name != first_name or slots != first_slots:
                raise SparseSpeakerReviewError(
                    f"Speaking summary room {(study_id, room_id)!r} has conflicting "
                    "room metadata or player slots across grids."
                )
        for slot, (participant_id, publisher_identity) in enumerate(
            first_slots, start=1
        ):
            grid_counts = {
                grid: grids[grid][2][slot][0] for grid in TARGET_GRIDS
            }
            grid_durations = {
                grid: grids[grid][2][slot][1] for grid in TARGET_GRIDS
            }
            participant = ParticipantSummary(
                study_id=study_id,
                room_id=room_id,
                room_name=first_name,
                participant_id=participant_id,
                publisher_identity=publisher_identity,
                grid_counts=grid_counts,
                grid_durations=grid_durations,
            )
            if participant.key in participants:
                raise SparseSpeakerReviewError(
                    f"Speaking summary repeats participant identity {participant.key!r}."
                )
            participants[participant.key] = participant
    return participants, expected_counts


def read_raw_payload(path: Path, transcript_path: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SparseSpeakerReviewError(
            f"Could not read WhisperX JSON {path}: {error}"
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise SparseSpeakerReviewError(
            f"WhisperX JSON must contain a segments array: {path}"
        )
    expected_source_path = transcript_path.removesuffix(".whisperx.json")
    if payload.get("source_relative_path") != expected_source_path:
        raise SparseSpeakerReviewError(
            f"WhisperX source_relative_path mismatch for {transcript_path}: "
            f"{payload.get('source_relative_path')!r} != {expected_source_path!r}."
        )
    return payload


def raw_segment_decimal(segment: dict[str, Any], field: str, label: str) -> Decimal:
    value = segment.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise SparseSpeakerReviewError(f"{label} has invalid {field}: {value!r}")
    return parse_decimal(str(value), f"{label} {field}")


def inspect_raw_segment(
    payload: dict[str, Any],
    transcript_path: str,
    segment_index: int,
    source_text: str,
    source_start: Decimal,
    source_end: Decimal,
    source_avg_logprob: Decimal,
) -> RawEvidence:
    segments = payload["segments"]
    if segment_index >= len(segments):
        raise SparseSpeakerReviewError(
            f"WhisperX segment index {segment_index} is out of range for "
            f"{transcript_path} ({len(segments)} segments)."
        )
    segment = segments[segment_index]
    if not isinstance(segment, dict):
        raise SparseSpeakerReviewError(
            f"WhisperX segment {segment_index} is not an object: {transcript_path}"
        )
    raw_text = segment.get("text")
    if not isinstance(raw_text, str) or raw_text.strip() != source_text:
        raise SparseSpeakerReviewError(
            f"WhisperX text mismatch for {transcript_path} segment {segment_index}: "
            f"{raw_text!r} != {source_text!r}."
        )
    raw_start = raw_segment_decimal(segment, "start", "WhisperX segment")
    raw_end = raw_segment_decimal(segment, "end", "WhisperX segment")
    if raw_start != source_start or raw_end != source_end:
        raise SparseSpeakerReviewError(
            f"WhisperX timing mismatch for {transcript_path} segment {segment_index}: "
            f"({raw_start}, {raw_end}) != ({source_start}, {source_end})."
        )
    raw_avg_logprob = raw_segment_decimal(segment, "avg_logprob", "WhisperX segment")
    if raw_avg_logprob != source_avg_logprob:
        raise SparseSpeakerReviewError(
            f"WhisperX avg_logprob mismatch for {transcript_path} segment "
            f"{segment_index}: {raw_avg_logprob} != {source_avg_logprob}."
        )

    raw_words = segment.get("words", [])
    if raw_words is None:
        raw_words = []
    if not isinstance(raw_words, list):
        raise SparseSpeakerReviewError(
            f"WhisperX words must be an array for {transcript_path} segment "
            f"{segment_index}."
        )
    scores: list[Decimal] = []
    for word_number, word in enumerate(raw_words, start=1):
        if not isinstance(word, dict):
            raise SparseSpeakerReviewError(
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
            raise SparseSpeakerReviewError(
                f"WhisperX word score must be within [0, 1]: {score!r}"
            )
        scores.append(parsed)

    no_speech_prob: Decimal | None = None
    if "no_speech_prob" in segment:
        no_speech_prob = raw_segment_decimal(
            segment, "no_speech_prob", "WhisperX segment"
        )
        if no_speech_prob < 0 or no_speech_prob > 1:
            raise SparseSpeakerReviewError(
                f"WhisperX no_speech_prob must be within [0, 1]: {no_speech_prob}"
            )

    previous_gap: Decimal | None = None
    next_gap: Decimal | None = None
    previous_index = ""
    previous_text = ""
    next_index = ""
    next_text = ""
    if segment_index > 0:
        previous = segments[segment_index - 1]
        if not isinstance(previous, dict) or not isinstance(previous.get("text"), str):
            raise SparseSpeakerReviewError(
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
            raise SparseSpeakerReviewError(
                f"Invalid next WhisperX segment for {transcript_path} segment "
                f"{segment_index}."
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
    return RawEvidence(
        word_count=len(raw_words),
        scored_word_count=len(scores),
        mean_word_score=(sum(scores, Decimal(0)) / len(scores) if scores else None),
        min_word_score=min(scores) if scores else None,
        no_speech_prob=no_speech_prob,
        previous_gap=previous_gap,
        next_gap=next_gap,
        isolated=isolated,
        previous_index=previous_index,
        previous_text=previous_text,
        next_index=next_index,
        next_text=next_text,
    )


def stable_review_id(source: dict[str, str]) -> str:
    rendered = "\0".join(
        (source["study_id"], source["transcript_relative_path"], source["segment_index"])
    )
    return "SS-" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]


def priority_for(
    total_count: int, max_utterances: int = MAX_SPARSE_UTTERANCES
) -> str:
    validate_max_utterances(max_utterances)
    if not 1 <= total_count <= max_utterances:
        raise SparseSpeakerReviewError(
            "Review priority requested for count "
            f"{total_count} outside the configured sparse range "
            f"1–{max_utterances}."
        )
    return "high" if total_count <= 3 else "medium"


def participant_sort_key(participant: ParticipantSummary) -> tuple[Any, ...]:
    zero_group = 1 if participant.total_count == 0 else 0
    return (
        zero_group,
        participant.total_count,
        participant.study_id,
        participant.room_id,
        participant.participant_id,
        participant.publisher_identity,
    )


def candidate_sort_key(candidate: Candidate) -> tuple[Any, ...]:
    return (
        0 if candidate.priority == "high" else 1,
        candidate.participant.total_count,
        candidate.source["study_id"],
        candidate.source["study_room_id"],
        candidate.source["participant_id"],
        parse_nonnegative_integer(candidate.source["absolute_start_ns"], "absolute_start_ns"),
        candidate.source["transcript_relative_path"],
        parse_nonnegative_integer(candidate.source["segment_index"], "segment_index"),
    )


def evidence_flags(avg_logprob: Decimal, evidence: RawEvidence) -> tuple[str, ...]:
    flags: list[str] = []
    if avg_logprob <= LOW_AVG_LOGPROB:
        flags.append("low_avg_logprob")
    if evidence.mean_word_score is None:
        flags.append("missing_word_alignment")
    elif evidence.mean_word_score <= LOW_WORD_SCORE:
        flags.append("low_word_alignment")
    if evidence.isolated:
        flags.append("isolated_raw_segment")
    return tuple(flags)


def validate_source_and_build_candidates(
    source: CsvDocument,
    participants: dict[tuple[str, str, str, str], ParticipantSummary],
    expected_counts: Counter[tuple[str, str, str, str, str]],
    whisperx_root: Path,
    audio_root: Path,
    max_utterances: int = MAX_SPARSE_UTTERANCES,
) -> list[Candidate]:
    validate_max_utterances(max_utterances)
    require_fields(source, SOURCE_REQUIRED_FIELDS, "Final cleaned transcript")
    collisions = sorted(set(REVIEW_FIELDS) & set(source.fieldnames))
    if collisions:
        raise SparseSpeakerReviewError(
            "Source schema collides with generated review fields: "
            + ", ".join(collisions)
        )
    if not source.rows:
        raise SparseSpeakerReviewError("Final cleaned transcript CSV has no data rows.")
    if not whisperx_root.is_dir():
        raise SparseSpeakerReviewError(f"WhisperX root is not a directory: {whisperx_root}")
    if not audio_root.is_dir():
        raise SparseSpeakerReviewError(f"Audio root is not a directory: {audio_root}")

    observed_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    source_keys: set[tuple[str, str, str]] = set()
    candidate_rows: list[tuple[int, dict[str, str], ParticipantSummary]] = []
    for source_row_number, row in enumerate(source.rows, start=2):
        source_key = (
            row["study_id"],
            row["transcript_relative_path"],
            row["segment_index"],
        )
        if source_key in source_keys:
            raise SparseSpeakerReviewError(
                f"Final cleaned transcript has duplicate key at line "
                f"{source_row_number}: {source_key!r}."
            )
        source_keys.add(source_key)
        participant_key = (
            row["study_id"],
            row["study_room_id"],
            row["participant_id"],
            row["publisher_identity"],
        )
        participant = participants.get(participant_key)
        if participant is None:
            raise SparseSpeakerReviewError(
                f"Final cleaned transcript line {source_row_number} does not map "
                f"to exactly one speaking-summary participant: {participant_key!r}."
            )
        if row["room_name"] != participant.room_name:
            raise SparseSpeakerReviewError(
                f"Final cleaned transcript line {source_row_number} room_name "
                "disagrees with the speaking summary."
            )
        grid = row["task_grid"]
        if grid not in TARGET_GRIDS:
            raise SparseSpeakerReviewError(
                f"Final cleaned transcript line {source_row_number} has unexpected "
                f"task_grid {grid!r}."
            )
        parse_nonnegative_integer(
            row["segment_index"],
            f"Final cleaned transcript line {source_row_number} segment_index",
        )
        parse_nonnegative_integer(
            row["absolute_start_ns"],
            f"Final cleaned transcript line {source_row_number} absolute_start_ns",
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
        overlap = parse_decimal(
            row["task_overlap_sec"],
            f"Final cleaned transcript line {source_row_number} task_overlap_sec",
        )
        if start < 0 or end <= start or overlap <= 0:
            raise SparseSpeakerReviewError(
                f"Final cleaned transcript line {source_row_number} has invalid timing."
            )
        count_key = (*participant_key[:2], grid, *participant_key[2:])
        observed_counts[count_key] += 1
        if 1 <= participant.total_count <= max_utterances:
            candidate_rows.append((source_row_number, dict(row), participant))

    if observed_counts != expected_counts:
        mismatches: list[str] = []
        for key in sorted(set(observed_counts) | set(expected_counts)):
            observed = observed_counts[key]
            expected = expected_counts[key]
            if observed != expected:
                mismatches.append(f"{key!r}: transcript={observed}, summary={expected}")
        raise SparseSpeakerReviewError(
            "Final cleaned transcript counts do not reproduce the speaking summary; "
            "the inputs may come from different cleaning stages. First mismatch(es): "
            + "; ".join(mismatches[:5])
        )

    raw_cache: dict[str, dict[str, Any]] = {}
    candidates: list[Candidate] = []
    review_ids: set[str] = set()
    for source_row_number, row, participant in candidate_rows:
        transcript_path = row["transcript_relative_path"]
        if transcript_path not in raw_cache:
            raw_path = safe_relative_file(
                whisperx_root, transcript_path, "WhisperX transcript path"
            )
            raw_cache[transcript_path] = read_raw_payload(raw_path, transcript_path)
        start = parse_decimal(row["recording_start_sec"], "recording_start_sec")
        end = parse_decimal(row["recording_end_sec"], "recording_end_sec")
        avg_logprob = parse_decimal(row["avg_logprob"], "avg_logprob")
        segment_index = parse_nonnegative_integer(row["segment_index"], "segment_index")
        evidence = inspect_raw_segment(
            raw_cache[transcript_path],
            transcript_path,
            segment_index,
            row["text"],
            start,
            end,
            avg_logprob,
        )
        audio_source = safe_relative_file(
            audio_root, row["media_relative_path"], "Recording media path"
        )
        review_id = stable_review_id(row)
        if review_id in review_ids:
            raise SparseSpeakerReviewError(f"Stable review ID collision: {review_id}")
        review_ids.add(review_id)
        candidates.append(
            Candidate(
                source_row_number=source_row_number,
                source=row,
                participant=participant,
                review_id=review_id,
                priority=priority_for(participant.total_count, max_utterances),
                flags=evidence_flags(avg_logprob, evidence),
                evidence=evidence,
                clip_start=max(Decimal(0), start - CLIP_PADDING_SECONDS),
                clip_end=end + CLIP_PADDING_SECONDS,
                audio_source=audio_source,
            )
        )
    return candidates


def participant_metadata(participant: ParticipantSummary) -> dict[str, str]:
    return {
        "study_id": participant.study_id,
        "study_room_id": participant.room_id,
        "room_name": participant.room_name,
        "participant_id": participant.participant_id,
        "publisher_identity": participant.publisher_identity,
        "total_utterance_count": str(participant.total_count),
        "total_speaking_duration_seconds": duration_text(participant.total_duration),
        **{
            f"grid_{grid}_utterance_count": str(participant.grid_counts[grid])
            for grid in TARGET_GRIDS
        },
        **{
            f"grid_{grid}_speaking_duration_seconds": duration_text(
                participant.grid_durations[grid]
            )
            for grid in TARGET_GRIDS
        },
    }


def render_participant_rows(
    participants: Sequence[ParticipantSummary],
    max_utterances: int = MAX_SPARSE_UTTERANCES,
) -> list[dict[str, str]]:
    validate_max_utterances(max_utterances)
    rows: list[dict[str, str]] = []
    for rank, participant in enumerate(participants, start=1):
        total = participant.total_count
        if total == 0:
            priority = "not_reviewable"
            status = "zero_retained_utterances"
        else:
            priority = priority_for(total, max_utterances)
            status = "queued_for_audio_review"
        rows.append(
            {
                "participant_review_rank": str(rank),
                **participant_metadata(participant),
                "review_priority": priority,
                "review_status": status,
                "queued_utterance_count": str(total),
            }
        )
    return rows


def grid_review_metadata(participant: ParticipantSummary) -> dict[str, str]:
    values = participant_metadata(participant)
    return {
        "participant_total_utterance_count": values["total_utterance_count"],
        "participant_total_speaking_duration_seconds": values[
            "total_speaking_duration_seconds"
        ],
        **{
            field: values[field]
            for grid in TARGET_GRIDS
            for field in (
                f"grid_{grid}_utterance_count",
                f"grid_{grid}_speaking_duration_seconds",
            )
        },
    }


def render_queue_rows(
    candidates: Sequence[Candidate], source_fields: Sequence[str]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for rank, candidate in enumerate(candidates, start=1):
        participant = candidate.participant
        evidence = candidate.evidence
        metadata = {
            "review_rank": str(rank),
            "review_priority": candidate.priority,
            "review_id": candidate.review_id,
            "source_row_number": str(candidate.source_row_number),
            **grid_review_metadata(participant),
            "recommended_action": "listen",
            "recommendation_reason": (
                f"This participant has {participant.total_count} retained utterance(s) "
                "in total across task grids 4, 5, and 6. Listen to confirm the "
                "rostered participant is speaking, the transcript wording is "
                "sufficiently accurate, and the speech belongs in the task "
                "transcript rather than being silence, background media, another "
                "person, off-task speech, or a WhisperX hallucination."
            ),
            "confidence_group_id": (
                f"sparse_speaker:{participant.study_id}:{participant.room_id}:"
                f"{participant.participant_id}"
            ),
            "blocking_issue_types": "",
            "advisory_issue_types": ";".join(candidate.flags),
            "raw_verification_status": "exact_match",
            "raw_word_count": str(evidence.word_count),
            "raw_scored_word_count": str(evidence.scored_word_count),
            "raw_mean_word_score": decimal_text(evidence.mean_word_score),
            "raw_min_word_score": decimal_text(evidence.min_word_score),
            "raw_no_speech_prob": decimal_text(evidence.no_speech_prob),
            "raw_previous_gap_sec": decimal_text(evidence.previous_gap),
            "raw_next_gap_sec": decimal_text(evidence.next_gap),
            "raw_isolated_10s": str(evidence.isolated).lower(),
            "previous_segment_index": evidence.previous_index,
            "previous_text": evidence.previous_text,
            "next_segment_index": evidence.next_index,
            "next_text": evidence.next_text,
            "clip_start_sec": decimal_text(candidate.clip_start),
            "clip_end_sec": decimal_text(candidate.clip_end),
            "audio_source_path": str(candidate.audio_source),
        }
        rows.append(
            {**metadata, **{field: candidate.source[field] for field in source_fields}}
        )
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
        rows.append(
            {
                "source_audio": candidate.source["media_relative_path"],
                "segment_id": candidate.review_id,
                "start": decimal_text(candidate.clip_start),
                "end": decimal_text(candidate.clip_end),
                "review_id": candidate.review_id,
                "evidence": (
                    f"participant_total={candidate.participant.total_count}; "
                    f"priority={candidate.priority}; "
                    f"flags={','.join(candidate.flags) or 'none'}; "
                    f"raw_mean_word_score={mean_score}; "
                    f"avg_logprob={candidate.source['avg_logprob']}"
                ),
                "source_row_number": str(candidate.source_row_number),
                "study_room_id": candidate.source["study_room_id"],
                "participant_id": candidate.source["participant_id"],
                "publisher_identity": candidate.source["publisher_identity"],
                "participant_total_utterance_count": str(
                    candidate.participant.total_count
                ),
                "task_grid": candidate.source["task_grid"],
                "transcript_relative_path": candidate.source[
                    "transcript_relative_path"
                ],
                "segment_index": candidate.source["segment_index"],
                "text": candidate.source["text"],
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
    sparse_participants: Sequence[ParticipantSummary],
    candidates: Sequence[Candidate],
    max_utterances: int = MAX_SPARSE_UTTERANCES,
) -> str:
    validate_max_utterances(max_utterances)
    positive = [participant for participant in sparse_participants if participant.total_count]
    zero = [participant for participant in sparse_participants if participant.total_count == 0]
    total_counts = Counter(participant.total_count for participant in sparse_participants)
    flag_counts = Counter(flag for candidate in candidates for flag in candidate.flags)
    lines = [
        "# Sparse-speaker transcript review",
        "",
        "## Scope",
        "",
        f"- Final cleaned transcript rows checked: {len(source.rows)}",
        "- Sparse participant-room records with "
        f"1–{max_utterances} retained utterances: {len(positive)}",
        f"- Queued utterances requiring audio review: {len(candidates)}",
        f"- Participant-room records with zero retained utterances: {len(zero)}",
        f"- Rooms represented in the audio queue: {len({p.room_id for p in positive})}",
        "- Counts are totals across task grids 4, 5, and 6, not per-grid thresholds.",
        "",
        "## Participant totals",
        "",
    ]
    for count in range(0, max_utterances + 1):
        lines.append(f"- {count} utterances: {total_counts[count]} participant-room record(s)")
    lines.extend(
        [
            "",
            "## Raw evidence signals in queued utterances",
            "",
        ]
    )
    if flag_counts:
        for flag, count in sorted(flag_counts.items()):
            lines.append(f"- `{flag}`: {count}")
    else:
        lines.append("- No advisory raw-evidence signals were found.")
    lines.extend(
        [
            "",
            "## Decision guidance",
            "",
            "- **Keep**: the rostered participant is audibly speaking, the wording is sufficiently accurate, and the speech belongs in the task transcript.",
            "- **Remove**: the row is silence or hallucination, comes from background media or another person, is off-task, or has materially incorrect wording.",
            "- **Defer**: the speaker or speech is genuinely uncertain after listening.",
            "- Every recommendation is `listen`; no row is automatically removed.",
            "- The participant summary includes zero-utterance cases for visibility, but those cases have no retained utterance to clip and require a separate recording-coverage audit.",
            "- `avg_logprob` and WhisperX word scores are heuristics, not calibrated correctness probabilities. Audio is authoritative.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_output_paths(output_dir: Path, overwrite: bool) -> tuple[Path, ...]:
    outputs = (
        output_dir / PARTICIPANTS_FILENAME,
        output_dir / QUEUE_FILENAME,
        output_dir / DECISIONS_FILENAME,
        output_dir / MANIFEST_FILENAME,
        output_dir / REPORT_FILENAME,
    )
    if output_dir.exists() and not output_dir.is_dir():
        raise SparseSpeakerReviewError(f"Output path is not a directory: {output_dir}")
    for output in outputs:
        if output.exists() and not output.is_file():
            raise SparseSpeakerReviewError(f"Output target is not a file: {output}")
    if not overwrite:
        existing = [str(output) for output in outputs if output.exists()]
        if existing:
            raise FileExistsError(
                "Sparse-speaker review output already exists: "
                + ", ".join(existing)
                + ". Re-run with --overwrite to replace all five files."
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
            raise SparseSpeakerReviewError(
                "Sparse-speaker output commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)


def build_sparse_speaker_review(
    final_cleaned_csv: Path,
    speaking_summary_csv: Path,
    whisperx_root: Path,
    audio_root: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
    max_utterances: int = MAX_SPARSE_UTTERANCES,
) -> BuildSummary:
    validate_max_utterances(max_utterances)
    targets = validate_output_paths(output_dir, overwrite)
    source = read_csv_document(final_cleaned_csv, "Final cleaned transcript")
    summary_document = read_csv_document(speaking_summary_csv, "Speaking summary")
    participants, expected_counts = load_speaking_summary(summary_document)
    candidates = validate_source_and_build_candidates(
        source,
        participants,
        expected_counts,
        whisperx_root,
        audio_root,
        max_utterances,
    )
    sparse_participants = sorted(
        (
            participant
            for participant in participants.values()
            if participant.total_count <= max_utterances
        ),
        key=participant_sort_key,
    )
    candidates.sort(key=candidate_sort_key)

    participant_rows = render_participant_rows(sparse_participants, max_utterances)
    queue_rows = render_queue_rows(candidates, source.fieldnames)
    decision_rows = render_decision_rows(candidates)
    manifest_rows = render_manifest_rows(candidates)
    report = render_report(
        source, sparse_participants, candidates, max_utterances
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    try:
        staged.append(stage_csv(targets[0], PARTICIPANT_FIELDS, participant_rows))
        staged.append(stage_csv(targets[1], (*REVIEW_FIELDS, *source.fieldnames), queue_rows))
        staged.append(stage_csv(targets[2], DECISION_FIELDS, decision_rows))
        staged.append(stage_csv(targets[3], MANIFEST_FIELDS, manifest_rows))
        staged.append(stage_text(targets[4], report))
        commit_outputs(staged, targets)
    except Exception:
        for path in staged:
            path.unlink(missing_ok=True)
        raise

    positive = [participant for participant in sparse_participants if participant.total_count]
    zero = [participant for participant in sparse_participants if not participant.total_count]
    return BuildSummary(
        source_count=len(source.rows),
        max_utterances=max_utterances,
        sparse_participant_count=len(positive),
        zero_participant_count=len(zero),
        candidate_count=len(candidates),
        room_count=len({participant.room_id for participant in positive}),
        participant_path=targets[0],
        queue_path=targets[1],
        decisions_path=targets[2],
        manifest_path=targets[3],
        report_path=targets[4],
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_sparse_speaker_review(
            final_cleaned_csv=args.final_cleaned_csv,
            speaking_summary_csv=args.speaking_summary_csv,
            whisperx_root=args.whisperx_root,
            audio_root=args.audio_root,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            max_utterances=args.max_utterances,
        )
    except (SparseSpeakerReviewError, FileExistsError) as error:
        eprint(f"ERROR: {error}")
        return 2
    except OSError as error:
        eprint(f"ERROR: {error}")
        return 1
    print(
        "Sparse-speaker review summary: "
        f"source={summary.source_count}, max_utterances="
        f"{summary.max_utterances}, sparse_participants="
        f"{summary.sparse_participant_count}, zero_participants="
        f"{summary.zero_participant_count}, candidates={summary.candidate_count}, "
        f"rooms={summary.room_count}"
    )
    for output in (
        summary.participant_path,
        summary.queue_path,
        summary.decisions_path,
        summary.manifest_path,
        summary.report_path,
    ):
        print(f"Wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
