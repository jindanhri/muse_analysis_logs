#!/usr/bin/env python3
"""Audit aligned WhisperX transcript segments and export review artifacts.

The audit treats Whisper's default ``logprob_threshold`` of -1.0 as a
post-hoc review threshold, verifies every selected row against its raw
WhisperX JSON segment, and separates blocking quality findings from advisory
timing/alignment flags.

Usage::

    python scripts/audit_transcript_quality.py \
      INPUT_CSV WHISPERX_ROOT OUTPUT_DIR [--logprob-threshold -1.0] [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

REPORT_FILENAME = "transcript_quality_report.md"
GOOD_FILENAME = "good_quality_transcriptions.csv"
ISSUES_FILENAME = "transcription_quality_issues.csv"

DEFAULT_LOGPROB_THRESHOLD = Decimal("-1.0")
NANOSECONDS_PER_MILLISECOND = 1_000_000

REQUIRED_FIELDS = {
    "study_room_id",
    "participant_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
    "text",
    "recording_start_sec",
    "recording_end_sec",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_ms",
    "absolute_end_ms",
    "avg_logprob",
    "language",
    "model",
    "whisperx_version",
    "aligned",
    "task_grid",
    "task_asset",
    "task_start_ns",
    "task_end_ns",
    "task_start_ms",
    "task_end_ms",
    "task_overlap_ns",
    "crosses_task_boundary",
}

AUDIT_FIELDS = [
    "source_row_number",
    "quality_status",
    "included_in_good_quality_csv",
    "avg_logprob_threshold",
    "avg_logprob_margin",
    "confidence_group_id",
    "raw_verification_status",
    "raw_word_count",
    "raw_mean_word_score",
    "raw_min_word_score",
    "issue_severity",
    "issue_types",
    "blocking_issue_types",
    "advisory_issue_types",
    "issue_messages",
]

INTEGRITY_ISSUES = {
    "duplicate_segment_key",
    "empty_text",
    "invalid_segment_index",
    "invalid_segment_timing",
    "invalid_timestamp_fields",
    "invalid_task_alignment",
    "invalid_boundary_flag",
    "unsafe_transcript_path",
    "raw_transcript_missing",
    "raw_transcript_invalid",
    "raw_segment_missing",
    "raw_segment_invalid",
    "raw_source_path_mismatch",
    "raw_text_mismatch",
    "raw_start_mismatch",
    "raw_end_mismatch",
    "raw_avg_logprob_mismatch",
    "raw_metadata_mismatch",
    "missing_avg_logprob",
    "invalid_avg_logprob",
}

TASK_ASSETS = {
    "4": "grid_task_3",
    "5": "grid_task_4",
    "6": "grid_task_5",
}

TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)


class AuditFatalError(ValueError):
    """An input or output error that prevents a trustworthy audit."""


@dataclass(frozen=True)
class QualityIssue:
    code: str
    blocking: bool
    message: str


@dataclass
class RawDocument:
    relative_path: str
    payload: dict[str, Any] | None = None
    segments: list[Any] = field(default_factory=list)
    confidence_group_indices: list[int] = field(default_factory=list)
    error_code: str = ""
    error_message: str = ""


@dataclass
class AuditedRow:
    source_row_number: int
    source: dict[str, str]
    avg_logprob: Decimal | None = None
    confidence_group_id: str = ""
    raw_verification_status: str = "not_checked"
    raw_word_count: int | str = ""
    raw_mean_word_score: str = ""
    raw_min_word_score: str = ""
    issues: list[QualityIssue] = field(default_factory=list)

    def add_issue(self, code: str, blocking: bool, message: str) -> None:
        if any(issue.code == code for issue in self.issues):
            return
        self.issues.append(QualityIssue(code, blocking, message))

    @property
    def blocking_issues(self) -> list[QualityIssue]:
        return [issue for issue in self.issues if issue.blocking]

    @property
    def advisory_issues(self) -> list[QualityIssue]:
        return [issue for issue in self.issues if not issue.blocking]

    @property
    def included_in_good_quality_csv(self) -> bool:
        return not self.blocking_issues

    @property
    def quality_status(self) -> str:
        if self.blocking_issues:
            return "manual_review_required"
        if self.advisory_issues:
            return "passes_screen_with_advisory"
        return "passes_automated_screen"

    @property
    def issue_severity(self) -> str:
        blocking_codes = {issue.code for issue in self.blocking_issues}
        if blocking_codes & INTEGRITY_ISSUES:
            return "error"
        if blocking_codes:
            return "review"
        if self.advisory_issues:
            return "advisory"
        return ""

    def to_output_row(self, threshold: Decimal) -> dict[str, Any]:
        margin = ""
        if self.avg_logprob is not None:
            margin = decimal_text(self.avg_logprob - threshold)
        issue_types = [issue.code for issue in self.issues]
        blocking_types = [issue.code for issue in self.blocking_issues]
        advisory_types = [issue.code for issue in self.advisory_issues]
        return {
            **self.source,
            "source_row_number": self.source_row_number,
            "quality_status": self.quality_status,
            "included_in_good_quality_csv": self.included_in_good_quality_csv,
            "avg_logprob_threshold": decimal_text(threshold),
            "avg_logprob_margin": margin,
            "confidence_group_id": self.confidence_group_id,
            "raw_verification_status": self.raw_verification_status,
            "raw_word_count": self.raw_word_count,
            "raw_mean_word_score": self.raw_mean_word_score,
            "raw_min_word_score": self.raw_min_word_score,
            "issue_severity": self.issue_severity,
            "issue_types": ";".join(issue_types),
            "blocking_issue_types": ";".join(blocking_types),
            "advisory_issue_types": ";".join(advisory_types),
            "issue_messages": " | ".join(issue.message for issue in self.issues),
        }


@dataclass
class AuditSummary:
    input_count: int
    good_count: int
    issue_row_count: int
    low_confidence_count: int
    low_confidence_group_count: int
    error_count: int
    output_paths: tuple[Path, Path, Path]

    @property
    def exit_code(self) -> int:
        return 1 if self.error_count else 0


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def decimal_argument(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("must be a finite decimal number") from exc
    if not parsed.is_finite():
        raise argparse.ArgumentTypeError("must be a finite decimal number")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit aligned WhisperX transcript confidence and raw provenance."
        )
    )
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("whisperx_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--logprob-threshold",
        type=decimal_argument,
        default=DEFAULT_LOGPROB_THRESHOLD,
        help="Strict lower bound for the automated confidence screen (default: -1.0)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace all three audit outputs",
    )
    return parser.parse_args(argv)


def decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def parse_finite_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = Decimal(text)
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def parse_exact_integer(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("-"):
        digits = text[1:]
    else:
        digits = text
    if not digits.isdigit():
        return None
    return int(text)


def parse_csv_bool(value: Any) -> bool | None:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return None


def float_text(value: float) -> str:
    return format(value, ".12g")


def is_safe_relative_posix_path(value: str) -> bool:
    if not value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(
        part not in {"", ".", ".."} for part in path.parts
    )


def raw_score_marker(value: Any) -> tuple[str, str]:
    parsed = parse_finite_decimal(value)
    if parsed is not None:
        return ("number", decimal_text(parsed))
    return (type(value).__name__, repr(value))


def load_raw_document(relative_path: str, whisperx_root: Path) -> RawDocument:
    document = RawDocument(relative_path=relative_path)
    if not is_safe_relative_posix_path(relative_path):
        document.error_code = "unsafe_transcript_path"
        document.error_message = "Transcript path is not a safe relative POSIX path."
        return document
    path = whisperx_root.joinpath(*PurePosixPath(relative_path).parts)
    if not path.is_file():
        document.error_code = "raw_transcript_missing"
        document.error_message = f"Raw WhisperX JSON does not exist: {relative_path}"
        return document
    try:
        with path.open("r", encoding="utf-8") as input_file:
            payload = json.load(input_file, parse_float=Decimal)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        document.error_code = "raw_transcript_invalid"
        document.error_message = f"Could not read raw WhisperX JSON: {exc}"
        return document
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        document.error_code = "raw_transcript_invalid"
        document.error_message = "Raw WhisperX JSON must contain a segments array."
        return document

    document.payload = payload
    document.segments = payload["segments"]
    group_index = -1
    previous_marker: tuple[str, str] | None = None
    for index, segment in enumerate(document.segments):
        marker = raw_score_marker(
            segment.get("avg_logprob") if isinstance(segment, dict) else None
        )
        if index == 0 or marker != previous_marker:
            group_index += 1
        document.confidence_group_indices.append(group_index)
        previous_marker = marker
    return document


def read_source_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise AuditFatalError(f"Input CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as input_file:
            reader = csv.DictReader(input_file)
            fieldnames = list(reader.fieldnames or [])
            missing = sorted(REQUIRED_FIELDS - set(fieldnames))
            if missing:
                raise AuditFatalError(
                    "Input CSV is missing required columns: " + ", ".join(missing)
                )
            rows = [dict(row) for row in reader]
    except UnicodeError as exc:
        raise AuditFatalError(f"Input CSV is not valid UTF-8: {exc}") from exc
    return fieldnames, rows


def repeated_single_token(text: str) -> bool:
    tokens = TOKEN_PATTERN.findall(text.casefold())
    return len(tokens) >= 2 and len(set(tokens)) == 1


def audit_rows(
    rows: list[dict[str, str]],
    whisperx_root: Path,
    threshold: Decimal,
) -> list[AuditedRow]:
    if not whisperx_root.is_dir():
        raise AuditFatalError(
            f"WhisperX root does not exist or is not a directory: {whisperx_root}"
        )

    segment_keys = Counter(
        (row.get("transcript_relative_path", ""), row.get("segment_index", ""))
        for row in rows
    )
    raw_documents = {
        relative_path: load_raw_document(relative_path, whisperx_root)
        for relative_path in sorted(
            {row.get("transcript_relative_path", "") for row in rows}
        )
    }

    audited_rows: list[AuditedRow] = []
    for source_row_number, source in enumerate(rows, start=2):
        audited = AuditedRow(source_row_number=source_row_number, source=source)
        audited_rows.append(audited)

        transcript_path = source.get("transcript_relative_path", "")
        segment_index_text = source.get("segment_index", "")
        segment_key = (transcript_path, segment_index_text)
        if segment_keys[segment_key] > 1:
            audited.add_issue(
                "duplicate_segment_key",
                True,
                "The transcript path and segment index occur more than once in the input CSV.",
            )

        text = source.get("text", "")
        if not text.strip():
            audited.add_issue("empty_text", True, "Transcript text is empty.")
        elif not any(character.isalnum() for character in text):
            audited.add_issue(
                "punctuation_only_text",
                True,
                "Transcript contains no letters or numbers and needs manual review.",
            )
        if repeated_single_token(text):
            audited.add_issue(
                "repeated_single_token",
                False,
                "The transcript repeats one lexical token; this may be real speech or an ASR repetition.",
            )

        raw_avg_text = source.get("avg_logprob", "")
        if not raw_avg_text.strip():
            audited.add_issue(
                "missing_avg_logprob",
                True,
                "avg_logprob is missing.",
            )
        else:
            audited.avg_logprob = parse_finite_decimal(raw_avg_text)
            if audited.avg_logprob is None:
                audited.add_issue(
                    "invalid_avg_logprob",
                    True,
                    "avg_logprob is not a finite number.",
                )
            elif audited.avg_logprob < threshold:
                audited.add_issue(
                    "low_avg_logprob",
                    True,
                    f"avg_logprob {decimal_text(audited.avg_logprob)} is below the review threshold {decimal_text(threshold)}.",
                )

        relative_start = parse_finite_decimal(source.get("recording_start_sec"))
        relative_end = parse_finite_decimal(source.get("recording_end_sec"))
        if (
            relative_start is None
            or relative_end is None
            or relative_start < 0
            or relative_end <= relative_start
        ):
            audited.add_issue(
                "invalid_segment_timing",
                True,
                "Recording-relative segment timing is missing, nonfinite, or nonpositive.",
            )

        absolute_start = parse_exact_integer(source.get("absolute_start_ns"))
        absolute_end = parse_exact_integer(source.get("absolute_end_ns"))
        absolute_start_ms = parse_exact_integer(source.get("absolute_start_ms"))
        absolute_end_ms = parse_exact_integer(source.get("absolute_end_ms"))
        if (
            absolute_start is None
            or absolute_end is None
            or absolute_start_ms is None
            or absolute_end_ms is None
            or absolute_end <= absolute_start
            or absolute_start_ms != absolute_start // NANOSECONDS_PER_MILLISECOND
            or absolute_end_ms != absolute_end // NANOSECONDS_PER_MILLISECOND
        ):
            audited.add_issue(
                "invalid_timestamp_fields",
                True,
                "Absolute nanosecond/millisecond timestamps are invalid or inconsistent.",
            )

        task_start = parse_exact_integer(source.get("task_start_ns"))
        task_end = parse_exact_integer(source.get("task_end_ns"))
        task_start_ms = parse_exact_integer(source.get("task_start_ms"))
        task_end_ms = parse_exact_integer(source.get("task_end_ms"))
        task_overlap = parse_exact_integer(source.get("task_overlap_ns"))
        boundary_value = parse_csv_bool(source.get("crosses_task_boundary"))
        grid = source.get("task_grid", "")
        task_asset = source.get("task_asset", "")
        task_values_valid = (
            absolute_start is not None
            and absolute_end is not None
            and task_start is not None
            and task_end is not None
            and task_start_ms is not None
            and task_end_ms is not None
            and task_overlap is not None
            and task_end > task_start
            and task_start_ms == task_start // NANOSECONDS_PER_MILLISECOND
            and task_end_ms == task_end // NANOSECONDS_PER_MILLISECOND
            and grid in TASK_ASSETS
            and task_asset == TASK_ASSETS.get(grid)
        )
        if task_values_valid:
            expected_overlap = min(absolute_end, task_end) - max(
                absolute_start, task_start
            )
            if expected_overlap <= 0 or task_overlap != expected_overlap:
                task_values_valid = False
            expected_boundary = absolute_start < task_start or absolute_end > task_end
            if boundary_value is None or boundary_value != expected_boundary:
                audited.add_issue(
                    "invalid_boundary_flag",
                    True,
                    "Task-boundary flag disagrees with the exact segment/task intervals.",
                )
            elif boundary_value:
                audited.add_issue(
                    "task_boundary_crossing",
                    False,
                    "The complete WhisperX segment extends outside its assigned task period.",
                )
        elif boundary_value is None:
            audited.add_issue(
                "invalid_boundary_flag",
                True,
                "crosses_task_boundary is not a boolean value.",
            )
        if not task_values_valid:
            audited.add_issue(
                "invalid_task_alignment",
                True,
                "Task grid, asset, timestamps, or overlap fields are inconsistent.",
            )

        segment_index = parse_exact_integer(segment_index_text)
        if segment_index is None or segment_index < 0:
            audited.add_issue(
                "invalid_segment_index", True, "segment_index is not nonnegative."
            )

        document = raw_documents[transcript_path]
        if document.error_code:
            audited.add_issue(
                document.error_code, True, document.error_message
            )
            audited.raw_verification_status = "failed"
            continue
        if (
            segment_index is None
            or segment_index < 0
            or segment_index >= len(document.segments)
        ):
            audited.add_issue(
                "raw_segment_missing",
                True,
                "segment_index does not identify a raw WhisperX segment.",
            )
            audited.raw_verification_status = "failed"
            continue
        raw_segment = document.segments[segment_index]
        if not isinstance(raw_segment, dict):
            audited.add_issue(
                "raw_segment_invalid",
                True,
                "The referenced raw WhisperX segment is not an object.",
            )
            audited.raw_verification_status = "failed"
            continue

        group_index = document.confidence_group_indices[segment_index]
        audited.confidence_group_id = f"{transcript_path}#group-{group_index}"
        raw_failures_before = len(
            [issue for issue in audited.issues if issue.code.startswith("raw_")]
        )
        payload = document.payload or {}
        if str(payload.get("source_relative_path", "")) != source.get(
            "media_relative_path", ""
        ):
            audited.add_issue(
                "raw_source_path_mismatch",
                True,
                "Raw source_relative_path differs from media_relative_path.",
            )
        raw_text = raw_segment.get("text")
        if not isinstance(raw_text, str) or raw_text.strip() != text:
            audited.add_issue(
                "raw_text_mismatch",
                True,
                "CSV text differs from the trimmed raw WhisperX text.",
            )

        raw_start = parse_finite_decimal(raw_segment.get("start"))
        raw_end = parse_finite_decimal(raw_segment.get("end"))
        raw_avg = parse_finite_decimal(raw_segment.get("avg_logprob"))
        if raw_start is None or relative_start is None or raw_start != relative_start:
            audited.add_issue(
                "raw_start_mismatch",
                True,
                "CSV recording_start_sec differs from the raw segment start.",
            )
        if raw_end is None or relative_end is None or raw_end != relative_end:
            audited.add_issue(
                "raw_end_mismatch",
                True,
                "CSV recording_end_sec differs from the raw segment end.",
            )
        if raw_avg is None or audited.avg_logprob is None or raw_avg != audited.avg_logprob:
            audited.add_issue(
                "raw_avg_logprob_mismatch",
                True,
                "CSV avg_logprob differs from the raw segment value.",
            )

        metadata_pairs = (
            ("language", source.get("language", "")),
            ("model", source.get("model", "")),
            ("whisperx_version", source.get("whisperx_version", "")),
        )
        metadata_matches = all(
            str(payload.get(field_name, "")) == expected
            for field_name, expected in metadata_pairs
        )
        raw_aligned = payload.get("aligned")
        csv_aligned = parse_csv_bool(source.get("aligned"))
        if not metadata_matches or not isinstance(raw_aligned, bool) or raw_aligned != csv_aligned:
            audited.add_issue(
                "raw_metadata_mismatch",
                True,
                "CSV language/model/version/aligned metadata differs from raw WhisperX JSON.",
            )

        words = raw_segment.get("words")
        if not isinstance(words, list) or not words:
            audited.raw_word_count = 0
            audited.add_issue(
                "missing_word_timing",
                False,
                "Raw segment has no aligned word-timing rows.",
            )
        else:
            audited.raw_word_count = len(words)
            word_scores: list[float] = []
            incomplete_word = False
            for word in words:
                if not isinstance(word, dict) or not {
                    "word",
                    "start",
                    "end",
                    "score",
                }.issubset(word):
                    incomplete_word = True
                    continue
                score = parse_finite_decimal(word.get("score"))
                word_start = parse_finite_decimal(word.get("start"))
                word_end = parse_finite_decimal(word.get("end"))
                if (
                    score is None
                    or word_start is None
                    or word_end is None
                    or word_end < word_start
                ):
                    incomplete_word = True
                    continue
                word_scores.append(float(score))
            if incomplete_word or len(word_scores) != len(words):
                audited.add_issue(
                    "incomplete_word_timing",
                    False,
                    "One or more raw word rows lacks valid text/timing/score data.",
                )
            if word_scores:
                audited.raw_mean_word_score = float_text(
                    statistics.fmean(word_scores)
                )
                audited.raw_min_word_score = float_text(min(word_scores))

        raw_failures_after = len(
            [issue for issue in audited.issues if issue.code.startswith("raw_")]
        )
        audited.raw_verification_status = (
            "matched" if raw_failures_after == raw_failures_before else "failed"
        )

    return audited_rows


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def percentage(count: int, total: int) -> str:
    return "0.00%" if not total else f"{count / total:.2%}"


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, divider, *body])


def build_report(
    input_csv: Path,
    whisperx_root: Path,
    audited_rows: list[AuditedRow],
    threshold: Decimal,
) -> str:
    total = len(audited_rows)
    good_rows = [row for row in audited_rows if row.included_in_good_quality_csv]
    issue_rows = [row for row in audited_rows if row.issues]
    avg_values = [float(row.avg_logprob) for row in audited_rows if row.avg_logprob is not None]
    low_rows = [
        row
        for row in audited_rows
        if any(issue.code == "low_avg_logprob" for issue in row.issues)
    ]
    low_groups = {row.confidence_group_id for row in low_rows if row.confidence_group_id}
    issue_counts = Counter(issue.code for row in audited_rows for issue in row.issues)
    issue_blocking = {
        issue.code: issue.blocking
        for row in audited_rows
        for issue in row.issues
    }
    errors = sum(row.issue_severity == "error" for row in audited_rows)

    room_rows: dict[str, list[AuditedRow]] = defaultdict(list)
    grid_rows: dict[str, list[AuditedRow]] = defaultdict(list)
    recording_rows: dict[str, list[AuditedRow]] = defaultdict(list)
    for row in audited_rows:
        room_rows[row.source.get("study_room_id", "")].append(row)
        grid_rows[row.source.get("task_grid", "")].append(row)
        recording_rows[row.source.get("transcript_relative_path", "")].append(row)

    confidence_bands = [
        (">= -0.5", lambda value: value >= -0.5),
        ("[-1.0, -0.5)", lambda value: -1.0 <= value < -0.5),
        ("[-1.25, -1.0)", lambda value: -1.25 <= value < -1.0),
        ("[-1.5, -1.25)", lambda value: -1.5 <= value < -1.25),
        ("< -1.5", lambda value: value < -1.5),
    ]
    band_rows = [
        (label, count, percentage(count, len(avg_values)))
        for label, predicate in confidence_bands
        for count in [sum(predicate(value) for value in avg_values)]
    ]

    grid_summary = []
    for grid, values in sorted(grid_rows.items()):
        grid_low = sum(
            any(issue.code == "low_avg_logprob" for issue in row.issues)
            for row in values
        )
        grid_blocked = sum(not row.included_in_good_quality_csv for row in values)
        scores = [float(row.avg_logprob) for row in values if row.avg_logprob is not None]
        grid_summary.append(
            (
                grid,
                len(values),
                grid_low,
                percentage(grid_low, len(values)),
                grid_blocked,
                f"{statistics.fmean(scores):.4f}" if scores else "",
            )
        )

    room_summary = []
    for room, values in room_rows.items():
        blocked = sum(not row.included_in_good_quality_csv for row in values)
        low = sum(
            any(issue.code == "low_avg_logprob" for issue in row.issues)
            for row in values
        )
        any_issue = sum(bool(row.issues) for row in values)
        scores = [float(row.avg_logprob) for row in values if row.avg_logprob is not None]
        room_summary.append(
            (
                room,
                len(values),
                blocked,
                blocked / len(values) if values else 0,
                low,
                any_issue,
                statistics.fmean(scores) if scores else math.nan,
            )
        )
    room_summary.sort(key=lambda row: (-row[3], -row[2], row[0]))

    recording_summary = []
    for path, values in recording_rows.items():
        low = sum(
            any(issue.code == "low_avg_logprob" for issue in row.issues)
            for row in values
        )
        if not low:
            continue
        first = values[0]
        recording_summary.append(
            (
                first.source.get("study_room_id", ""),
                first.source.get("participant_id", ""),
                first.source.get("publisher_identity", ""),
                path,
                len(values),
                low,
                low / len(values),
            )
        )
    recording_summary.sort(key=lambda row: (-row[5], -row[6], row[3]))

    models = sorted({row.source.get("model", "") for row in audited_rows})
    languages = sorted({row.source.get("language", "") for row in audited_rows})
    versions = sorted({row.source.get("whisperx_version", "") for row in audited_rows})
    raw_matched = sum(row.raw_verification_status == "matched" for row in audited_rows)
    missing_words = issue_counts.get("missing_word_timing", 0)
    boundary_rows = issue_counts.get("task_boundary_crossing", 0)
    repeated_rows = issue_counts.get("repeated_single_token", 0)
    punctuation_rows = issue_counts.get("punctuation_only_text", 0)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    lines = [
        "# Transcript Quality Audit: 30 Study Rooms",
        "",
        f"Generated: `{generated_at}`",
        "",
        "## Scope and decision rule",
        "",
        f"- Input CSV: `{input_csv}`",
        f"- Raw WhisperX root: `{whisperx_root}`",
        f"- Rows audited: **{total:,}** across **{len(room_rows)} rooms**, "
        f"**{len(recording_rows)} recordings**, and "
        f"**{len({row.source.get('participant_id', '') for row in audited_rows})} participants**.",
        f"- Model/language/version: `{', '.join(models)}` / `{', '.join(languages)}` / `{', '.join(versions)}`.",
        f"- A row is marked low confidence when `avg_logprob < {decimal_text(threshold)}`. "
        "The comparison is strict, matching Whisper's fallback condition; a score exactly at the threshold passes.",
        "- The good-quality CSV contains rows that pass this log-probability screen, contain lexical text, and have no structural or raw-provenance failure. Advisory flags do not remove a row.",
        "",
        "This is an automated screening rule, not proof that a transcript is correct. "
        "Whisper uses average log probability as a decoding-failure signal, and its default threshold is `-1.0`; it is not documented as a calibrated accuracy percentage. "
        "See the [Whisper paper](https://cdn.openai.com/papers/whisper.pdf) and "
        "[OpenAI reference implementation](https://github.com/openai/whisper/blob/main/whisper/transcribe.py).",
        "",
        "## Executive summary",
        "",
        markdown_table(
            ["Measure", "Count", "Percent of input"],
            [
                ("Passes automated screen", f"{len(good_rows):,}", percentage(len(good_rows), total)),
                ("Needs manual review (blocking)", f"{total - len(good_rows):,}", percentage(total - len(good_rows), total)),
                ("Low avg_logprob rows", f"{len(low_rows):,}", percentage(len(low_rows), total)),
                ("Low-confidence groups", f"{len(low_groups):,}", "—"),
                ("Rows with any blocking/advisory issue", f"{len(issue_rows):,}", percentage(len(issue_rows), total)),
                ("Raw verification errors", f"{errors:,}", percentage(errors, total)),
            ],
        ),
        "",
        f"The **{len(low_rows):,} low-scored aligned rows** map to **{len(low_groups):,} score groups**, "
        f"**{len({row.source.get('transcript_relative_path', '') for row in low_rows})} recordings**, and "
        f"**{len({row.source.get('study_room_id', '') for row in low_rows})} rooms**. "
        "WhisperX forced alignment preserves the ASR chunk's `avg_logprob` when it splits text into aligned sentence rows, so repeated scores are expected and row counts are not independent confidence observations. "
        "See [WhisperX 3.8.6 alignment code](https://github.com/m-bain/whisperX/blob/v3.8.6/whisperx/alignment.py).",
        "",
        "## avg_logprob distribution",
        "",
        markdown_table(
            ["Statistic", "Value"],
            [
                ("Minimum", f"{min(avg_values):.6f}" if avg_values else ""),
                ("1st percentile", f"{percentile(avg_values, 0.01):.6f}"),
                ("5th percentile", f"{percentile(avg_values, 0.05):.6f}"),
                ("Median", f"{statistics.median(avg_values):.6f}" if avg_values else ""),
                ("Mean", f"{statistics.fmean(avg_values):.6f}" if avg_values else ""),
                ("95th percentile", f"{percentile(avg_values, 0.95):.6f}"),
                ("Maximum", f"{max(avg_values):.6f}" if avg_values else ""),
            ],
        ),
        "",
        markdown_table(["Band", "Rows", "Percent"], band_rows),
        "",
        "Scores closer to zero indicate a more likely decoded token sequence under the model, but should not be converted directly into a correctness percentage. The files use a single model/language setup, which makes within-dataset comparisons more meaningful than cross-model comparisons.",
        "",
        "## Issue inventory",
        "",
        markdown_table(
            ["Issue", "Class", "Rows", "Percent"],
            [
                (
                    code,
                    "blocking" if issue_blocking.get(code) else "advisory",
                    f"{count:,}",
                    percentage(count, total),
                )
                for code, count in sorted(
                    issue_counts.items(), key=lambda item: (-item[1], item[0])
                )
            ],
        ),
        "",
        f"Blocking findings include **{len(low_rows):,}** low-score rows and **{punctuation_rows:,}** punctuation-only rows. Categories overlap, so their sum is larger than the unique blocked-row count. Advisory findings include **{boundary_rows:,}** task-boundary crossings, **{missing_words:,}** segments without word timing, and **{repeated_rows:,}** repeated-single-token segments. Repetition can be genuine speech and is not excluded automatically.",
        "",
        "## Quality by task grid",
        "",
        markdown_table(
            ["Grid", "Rows", "Low score", "Low rate", "Blocked", "Mean avg_logprob"],
            grid_summary,
        ),
        "",
        "## Rooms with the highest blocked-row rates",
        "",
        markdown_table(
            ["Room", "Rows", "Blocked", "Blocked rate", "Low score", "Any issue", "Mean avg_logprob"],
            [
                (
                    room,
                    count,
                    blocked,
                    f"{blocked_rate:.2%}",
                    low,
                    any_issue,
                    f"{mean_score:.4f}",
                )
                for room, count, blocked, blocked_rate, low, any_issue, mean_score in room_summary[:10]
            ],
        ),
        "",
        "## Recordings with the most low-score rows",
        "",
        markdown_table(
            ["Room", "Participant", "Publisher", "Transcript", "Rows", "Low", "Low rate"],
            [
                (room, participant, publisher, path, count, low, f"{rate:.2%}")
                for room, participant, publisher, path, count, low, rate in recording_summary[:10]
            ],
        ),
        "",
        "## Raw-data and structural integrity",
        "",
        f"- Raw JSON verification succeeded for **{raw_matched:,}/{total:,} rows**.",
        "- The audit compares source path, segment index, trimmed text, relative start/end, `avg_logprob`, model, language, WhisperX version, and alignment status.",
        "- It also checks duplicate segment keys, positive segment duration, ns/ms consistency, task overlap, grid/asset mapping, and boundary flags.",
        "- The referenced raw aligned segments do not expose `no_speech_prob`, `compression_ratio`, token IDs, or decoding temperature, so those independent Whisper diagnostics cannot be evaluated here.",
        "- Word alignment scores are retained as descriptive audit columns, but they are produced by the forced-alignment stage and are not interchangeable with ASR `avg_logprob`.",
        "",
        "WhisperX preserves the ASR score during alignment rather than recomputing sentence confidence; see its "
        "[ASR implementation](https://github.com/m-bain/whisperX/blob/v3.8.6/whisperx/asr.py) and "
        "[alignment implementation](https://github.com/m-bain/whisperX/blob/v3.8.6/whisperx/alignment.py).",
        "",
        "## Output files",
        "",
        f"- `{GOOD_FILENAME}`: original transcript columns plus audit metadata for the {len(good_rows):,} rows that pass the automated screen. Advisory flags remain visible.",
        f"- `{ISSUES_FILENAME}`: one row per affected transcription segment, with aggregated blocking/advisory issue codes and readable messages.",
        f"- `{REPORT_FILENAME}`: this report.",
        "",
        "For manual review, prioritize `issue_severity=error`, then blocking `low_avg_logprob` rows with the most negative scores. Listen to the referenced raw recording around `recording_start_sec`–`recording_end_sec`; short acknowledgements and disfluencies are common among the low-scored rows and should not be assumed incorrect solely from the score.",
        "",
    ]
    return "\n".join(lines)


def output_paths(output_dir: Path) -> tuple[Path, Path, Path]:
    return (
        output_dir / REPORT_FILENAME,
        output_dir / GOOD_FILENAME,
        output_dir / ISSUES_FILENAME,
    )


def validate_output_preflight(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise AuditFatalError(f"Output path is not a directory: {output_dir}")
    targets = output_paths(output_dir)
    invalid = [path for path in targets if path.exists() and not path.is_file()]
    if invalid:
        raise AuditFatalError(
            "Output targets must be regular files: "
            + ", ".join(str(path) for path in invalid)
        )
    if not overwrite:
        existing = [path for path in targets if path.exists()]
        if existing:
            raise FileExistsError(
                "Audit output already exists: "
                + ", ".join(str(path) for path in existing)
                + ". Re-run with --overwrite to replace all three files."
            )


def stage_text(output_dir: Path, target: Path, text: str) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=output_dir,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            output_file.write(text)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def stage_csv(
    output_dir: Path,
    target: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, Any]],
) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=output_dir,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            writer = csv.DictWriter(
                output_file, fieldnames=list(fieldnames), extrasaction="ignore"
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


def commit_outputs(
    output_dir: Path,
    fieldnames: Sequence[str],
    good_rows: list[dict[str, Any]],
    issue_rows: list[dict[str, Any]],
    report: str,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = output_paths(output_dir)
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        staged.append(stage_text(output_dir, targets[0], report))
        staged.append(stage_csv(output_dir, targets[1], fieldnames, good_rows))
        staged.append(stage_csv(output_dir, targets[2], fieldnames, issue_rows))
        for target in targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=f".{target.name}.",
                suffix=".backup",
                delete=False,
            ) as backup_file:
                backup_path = Path(backup_file.name)
            try:
                shutil.copy2(target, backup_path)
            except Exception:
                backup_path.unlink(missing_ok=True)
                raise
            backups[target] = backup_path
        for staged_path, target in zip(staged, targets):
            os.replace(staged_path, target)
            replaced.append(target)
    except Exception as commit_error:
        rollback_errors = []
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
            raise AuditFatalError(
                "Audit commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)
    return targets


def run_audit(
    input_csv: Path,
    whisperx_root: Path,
    output_dir: Path,
    threshold: Decimal = DEFAULT_LOGPROB_THRESHOLD,
    overwrite: bool = False,
) -> AuditSummary:
    validate_output_preflight(output_dir, overwrite)
    source_fields, source_rows = read_source_csv(input_csv)
    audited_rows = audit_rows(source_rows, whisperx_root, threshold)
    output_fields = [*source_fields, *AUDIT_FIELDS]
    rendered_rows = [row.to_output_row(threshold) for row in audited_rows]
    good_rows = [
        rendered
        for audited, rendered in zip(audited_rows, rendered_rows)
        if audited.included_in_good_quality_csv
    ]
    issue_rows = [
        rendered
        for audited, rendered in zip(audited_rows, rendered_rows)
        if audited.issues
    ]
    report = build_report(input_csv, whisperx_root, audited_rows, threshold)
    targets = commit_outputs(
        output_dir, output_fields, good_rows, issue_rows, report
    )
    low_rows = [
        row
        for row in audited_rows
        if any(issue.code == "low_avg_logprob" for issue in row.issues)
    ]
    return AuditSummary(
        input_count=len(audited_rows),
        good_count=len(good_rows),
        issue_row_count=len(issue_rows),
        low_confidence_count=len(low_rows),
        low_confidence_group_count=len(
            {row.confidence_group_id for row in low_rows if row.confidence_group_id}
        ),
        error_count=sum(row.issue_severity == "error" for row in audited_rows),
        output_paths=targets,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_audit(
        input_csv=args.input_csv,
        whisperx_root=args.whisperx_root,
        output_dir=args.output_dir,
        threshold=args.logprob_threshold,
        overwrite=args.overwrite,
    )
    print(
        "Transcript quality summary: "
        f"input={summary.input_count}, "
        f"good={summary.good_count}, "
        f"issue_rows={summary.issue_row_count}, "
        f"low_confidence={summary.low_confidence_count}, "
        f"low_confidence_groups={summary.low_confidence_group_count}, "
        f"integrity_errors={summary.error_count}"
    )
    for path in summary.output_paths:
        print(f"Wrote: {path}")
    return summary.exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AuditFatalError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
