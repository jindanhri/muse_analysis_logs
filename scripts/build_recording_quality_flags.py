#!/usr/bin/env python3
"""Build recording-scoped transcript quality flags from completed reviews.

The output is an evidence register, not a participant exclusion list.  Stable
participant identifiers are included for traceability, while the recommendation
fields deliberately remain recording-scoped.

Usage::

    python scripts/build_recording_quality_flags.py \
      SOURCE_TASK_TRANSCRIPT_CSV OFF_TASK_GROUPS_CSV \
      OFF_TASK_GROUP_DECISIONS_CSV OFF_TASK_SEGMENT_OVERRIDES_CSV \
      COMBINED_REMOVAL_LOG_CSV OUTPUT_DIR \
      [--excluded-room ROOM_ID] [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


EVIDENCE_FILENAME = "participant_recording_issue_evidence.csv"
USER_LIST_FILENAME = "participants_previously_marked_tv_noise_or_bad_data.csv"
REPORT_FILENAME = "participant_recording_issue_report.md"

SOURCE_REQUIRED = (
    "study_room_id",
    "participant_id",
    "participant_session_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
)
GROUP_REQUIRED = (
    "group_id",
    "category",
    "confidence",
    "recommendation",
    "study_room_id",
    "participant_ids",
    "participant_session_ids",
    "publisher_identity",
    "media_relative_paths",
    "transcript_relative_path",
    "rationale",
)
DECISION_REQUIRED = (
    "group_id",
    "decision",
    "decision_reason",
)
OVERRIDE_REQUIRED = (
    "group_id",
    "transcript_relative_path",
    "segment_index",
    "decision",
    "decision_reason",
)
REMOVAL_REQUIRED = (
    *SOURCE_REQUIRED,
    "removal_stage",
    "review_id",
    "decision_reason",
    "off_task_group_id",
)

OUTPUT_FIELDS = (
    "evidence_id",
    "study_room_id",
    "participant_id",
    "participant_session_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_relative_path",
    "issue_category",
    "original_off_task_category",
    "evidence_scope",
    "source_evidence_type",
    "off_task_group_id",
    "off_task_confidence",
    "group_decision",
    "decision_application",
    "review_ids",
    "source_task_rows",
    "evidence_removed_rows",
    "recording_total_removed_rows",
    "recording_primary_removed_rows",
    "recording_off_task_removed_rows",
    "recording_retained_rows",
    "recording_removed_share",
    "whole_recording_task_rows_removed",
    "counts_overlap_other_evidence_rows",
    "review_decision_reason",
    "evidence_rationale",
    "recording_recommendation",
    "participant_exclusion_recommendation",
    "participant_exclusion_reason",
)

USER_LIST_FIELDS = (
    "study_room_id",
    "participant_id",
    "participant_session_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_relative_path",
    "tv_background_media_flag",
    "background_music_flag",
    "explicit_bad_data_review_note_flag",
    "off_task_group_ids",
    "evidence_ids",
    "source_task_rows",
    "tv_background_media_removed_rows",
    "background_music_removed_rows",
    "explicit_bad_data_note_removed_rows",
    "recording_total_removed_rows",
    "recording_retained_rows",
    "recording_removed_share",
    "evidence_scope",
    "whole_recording_task_rows_removed",
    "recording_recommendation",
    "participant_exclusion_recommendation",
    "participant_exclusion_reason",
    "evidence_summary",
)

CATEGORY_ORDER = {
    "tv_background_media": 0,
    "background_music": 1,
    "explicit_bad_data_review_note": 2,
    "decoder_hallucination": 3,
    "generic_phrase_hallucination": 4,
    "side_conversation": 5,
}

BAD_DATA_NOTE = re.compile(
    r"(?:\bbad\s+data\b|\bdouble[- ]check\s+this\s+participant\b)",
    re.IGNORECASE,
)
TV_NOTE = re.compile(r"\btv(?:s)?\b|\btelevision\b", re.IGNORECASE)
MUSIC_NOTE = re.compile(r"\bmusic\b|\bsong\b|\blyrics?\b", re.IGNORECASE)


class QualityFlagError(ValueError):
    """Input evidence is inconsistent, so a reliable report cannot be built."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Recording:
    study_room_id: str
    participant_id: str
    participant_session_id: str
    publisher_identity: str
    media_relative_path: str
    transcript_relative_path: str
    source_rows: int


@dataclass(frozen=True)
class BuildSummary:
    evidence_count: int
    user_list_count: int
    recording_count: int
    participant_count: int
    tv_background_count: int
    music_count: int
    explicit_bad_data_count: int
    evidence_csv: Path
    user_list_csv: Path
    report_md: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a conservative recording-level evidence register from the "
            "completed transcript quality and off-task reviews."
        )
    )
    parser.add_argument("source_task_transcript_csv", type=Path)
    parser.add_argument("off_task_groups_csv", type=Path)
    parser.add_argument("off_task_group_decisions_csv", type=Path)
    parser.add_argument("off_task_segment_overrides_csv", type=Path)
    parser.add_argument("combined_removal_log_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--excluded-room",
        action="append",
        default=[],
        metavar="ROOM_ID",
        help=(
            "Document a user-requested room exclusion without treating it as "
            "a participant-quality inference; may be repeated"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace both report outputs if they already exist",
    )
    return parser.parse_args(argv)


def read_csv_document(
    path: Path, label: str, required: Iterable[str]
) -> CsvDocument:
    if not path.is_file():
        raise QualityFlagError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                header = tuple(next(reader))
            except StopIteration as error:
                raise QualityFlagError(f"{label} CSV is empty: {path}") from error
            if not header or any(not field for field in header):
                raise QualityFlagError(
                    f"{label} CSV contains an empty column name: {path}"
                )
            duplicates = sorted(
                field for field, count in Counter(header).items() if count > 1
            )
            if duplicates:
                raise QualityFlagError(
                    f"{label} CSV has duplicate columns: {', '.join(duplicates)}"
                )
            missing = sorted(set(required) - set(header))
            if missing:
                raise QualityFlagError(
                    f"{label} CSV is missing required columns: {', '.join(missing)}"
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise QualityFlagError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(header)}."
                    )
                rows.append(dict(zip(header, values)))
    except UnicodeError as error:
        raise QualityFlagError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise QualityFlagError(f"Could not parse {label} CSV {path}: {error}") from error
    except OSError as error:
        raise QualityFlagError(f"Could not read {label} CSV {path}: {error}") from error
    return CsvDocument(path, header, tuple(rows))


def require_value(row: dict[str, str], field: str, context: str) -> str:
    value = row.get(field, "").strip()
    if not value:
        raise QualityFlagError(f"{context} has an empty {field!r} value.")
    return value


def index_recordings(source: CsvDocument) -> dict[str, Recording]:
    metadata: dict[str, tuple[str, ...]] = {}
    counts: Counter[str] = Counter()
    segment_keys: set[tuple[str, str]] = set()
    for line_number, row in enumerate(source.rows, start=2):
        context = f"Source transcript line {line_number}"
        transcript = require_value(row, "transcript_relative_path", context)
        segment = require_value(row, "segment_index", context)
        key = (transcript, segment)
        if key in segment_keys:
            raise QualityFlagError(
                f"Source transcript contains duplicate segment key {transcript!r}, "
                f"segment {segment!r}."
            )
        segment_keys.add(key)
        values = tuple(require_value(row, field, context) for field in SOURCE_REQUIRED[:-2])
        previous = metadata.setdefault(transcript, values)
        if previous != values:
            raise QualityFlagError(
                f"Source transcript has conflicting recording metadata for {transcript!r}."
            )
        counts[transcript] += 1

    recordings: dict[str, Recording] = {}
    for transcript, values in metadata.items():
        recordings[transcript] = Recording(*values, transcript, counts[transcript])
    return recordings


def index_unique(
    rows: Iterable[dict[str, str]], key_field: str, label: str
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(rows, start=2):
        key = require_value(row, key_field, f"{label} line {line_number}")
        if key in result:
            raise QualityFlagError(f"{label} contains duplicate {key_field} {key!r}.")
        result[key] = row
    return result


def normalized_reason(values: Iterable[str]) -> str:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = " ".join(value.split())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique.append(cleaned)
    return " | ".join(unique)


def evidence_id(
    transcript: str, category: str, source_type: str, group_id: str
) -> str:
    payload = "\x1f".join((transcript, category, source_type, group_id))
    return "RQF-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def classify_group(group: dict[str, str], decision: dict[str, str]) -> str:
    category = group["category"].strip()
    if category != "background_media":
        return category
    evidence_text = " ".join(
        (group.get("rationale", ""), decision.get("decision_reason", ""))
    )
    if MUSIC_NOTE.search(evidence_text) and not TV_NOTE.search(evidence_text):
        return "background_music"
    return "tv_background_media"


def recommendation_fields(source_rows: int, removed_rows: int) -> tuple[str, ...]:
    retained = source_rows - removed_rows
    if retained < 0:
        raise QualityFlagError(
            f"Removal count {removed_rows} exceeds source count {source_rows}."
        )
    whole = retained == 0
    scope = (
        "whole_recording_task_transcript"
        if whole
        else "partial_recording_task_transcript"
    )
    recording_recommendation = (
        "exclude_recording_no_retained_task_transcript"
        if whole
        else "use_only_rows_retained_after_review"
    )
    return (
        scope,
        str(retained),
        "true" if whole else "false",
        recording_recommendation,
        "not_recommended_from_transcript_evidence_alone",
        (
            "Evidence applies to one publisher recording or selected transcript "
            "segments; it does not establish that all data from the stable "
            "participant are unusable."
        ),
    )


def build_evidence(
    source: CsvDocument,
    groups_doc: CsvDocument,
    decisions_doc: CsvDocument,
    overrides_doc: CsvDocument,
    removals_doc: CsvDocument,
) -> tuple[list[dict[str, str]], dict[str, Recording], dict[str, Any]]:
    recordings = index_recordings(source)
    decisions = index_unique(decisions_doc.rows, "group_id", "Group decisions")
    groups = index_unique(groups_doc.rows, "group_id", "Off-task groups")

    source_keys = {
        (row["transcript_relative_path"].strip(), row["segment_index"].strip())
        for row in source.rows
    }
    removal_keys: set[tuple[str, str]] = set()
    removed_by_recording: Counter[str] = Counter()
    primary_by_recording: Counter[str] = Counter()
    off_task_by_recording: Counter[str] = Counter()
    removed_by_group: Counter[str] = Counter()
    explicit_notes: defaultdict[str, list[dict[str, str]]] = defaultdict(list)

    for line_number, row in enumerate(removals_doc.rows, start=2):
        context = f"Combined removal log line {line_number}"
        transcript = require_value(row, "transcript_relative_path", context)
        segment = require_value(row, "segment_index", context)
        key = (transcript, segment)
        if key in removal_keys:
            raise QualityFlagError(
                f"Combined removal log contains duplicate segment key {key!r}."
            )
        if key not in source_keys:
            raise QualityFlagError(
                f"Combined removal log references a segment absent from source: {key!r}."
            )
        removal_keys.add(key)
        removed_by_recording[transcript] += 1
        stage = require_value(row, "removal_stage", context)
        if stage == "primary_quality_review":
            primary_by_recording[transcript] += 1
            if BAD_DATA_NOTE.search(row.get("decision_reason", "")):
                explicit_notes[transcript].append(row)
        elif stage == "off_task_review":
            off_task_by_recording[transcript] += 1
            group_id = require_value(row, "off_task_group_id", context)
            removed_by_group[group_id] += 1
        else:
            raise QualityFlagError(
                f"{context} has unsupported removal_stage {stage!r}."
            )

    override_rows: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for line_number, row in enumerate(overrides_doc.rows, start=2):
        group_id = require_value(
            row, "group_id", f"Segment overrides line {line_number}"
        )
        if group_id not in groups:
            raise QualityFlagError(
                f"Segment override references unknown group_id {group_id!r}."
            )
        override_rows[group_id].append(row)

    evidence: list[dict[str, str]] = []

    def add_row(
        *,
        recording: Recording,
        category: str,
        original_category: str,
        source_type: str,
        group_id: str = "",
        confidence: str = "",
        group_decision: str = "",
        decision_application: str = "",
        review_ids: str = "",
        evidence_removed: int,
        decision_reason: str,
        rationale: str,
    ) -> None:
        total_removed = removed_by_recording[recording.transcript_relative_path]
        (
            scope,
            retained,
            whole,
            recording_recommendation,
            participant_recommendation,
            participant_reason,
        ) = recommendation_fields(recording.source_rows, total_removed)
        evidence.append(
            {
                "evidence_id": evidence_id(
                    recording.transcript_relative_path,
                    category,
                    source_type,
                    group_id,
                ),
                "study_room_id": recording.study_room_id,
                "participant_id": recording.participant_id,
                "participant_session_id": recording.participant_session_id,
                "publisher_identity": recording.publisher_identity,
                "media_relative_path": recording.media_relative_path,
                "transcript_relative_path": recording.transcript_relative_path,
                "issue_category": category,
                "original_off_task_category": original_category,
                "evidence_scope": scope,
                "source_evidence_type": source_type,
                "off_task_group_id": group_id,
                "off_task_confidence": confidence,
                "group_decision": group_decision,
                "decision_application": decision_application,
                "review_ids": review_ids,
                "source_task_rows": str(recording.source_rows),
                "evidence_removed_rows": str(evidence_removed),
                "recording_total_removed_rows": str(total_removed),
                "recording_primary_removed_rows": str(
                    primary_by_recording[recording.transcript_relative_path]
                ),
                "recording_off_task_removed_rows": str(
                    off_task_by_recording[recording.transcript_relative_path]
                ),
                "recording_retained_rows": retained,
                "recording_removed_share": (
                    f"{total_removed / recording.source_rows:.6f}"
                ),
                "whole_recording_task_rows_removed": whole,
                "counts_overlap_other_evidence_rows": "false",
                "review_decision_reason": decision_reason,
                "evidence_rationale": rationale,
                "recording_recommendation": recording_recommendation,
                "participant_exclusion_recommendation": participant_recommendation,
                "participant_exclusion_reason": participant_reason,
            }
        )

    for group_id, group in groups.items():
        if group_id not in decisions:
            raise QualityFlagError(f"Off-task group {group_id!r} has no decision row.")
        decision = decisions[group_id]
        transcript = require_value(
            group, "transcript_relative_path", f"Off-task group {group_id!r}"
        )
        recording = recordings.get(transcript)
        if recording is None:
            raise QualityFlagError(
                f"Off-task group {group_id!r} references unknown transcript {transcript!r}."
            )
        for field, expected in (
            ("study_room_id", recording.study_room_id),
            ("participant_ids", recording.participant_id),
            ("participant_session_ids", recording.participant_session_id),
            ("publisher_identity", recording.publisher_identity),
            ("media_relative_paths", recording.media_relative_path),
        ):
            actual = require_value(group, field, f"Off-task group {group_id!r}")
            if actual != expected:
                raise QualityFlagError(
                    f"Off-task group {group_id!r} {field}={actual!r} conflicts "
                    f"with source value {expected!r}."
                )

        group_removed = removed_by_group[group_id]
        if group_removed == 0:
            continue
        category = classify_group(group, decision)
        applied = (
            "whole_group_decision"
            if decision.get("decision", "").strip() == "remove"
            else "segment_overrides"
        )
        add_row(
            recording=recording,
            category=category,
            original_category=group["category"].strip(),
            source_type="off_task_group",
            group_id=group_id,
            confidence=group["confidence"].strip(),
            group_decision=decision.get("decision", "").strip(),
            decision_application=applied,
            evidence_removed=group_removed,
            decision_reason=normalized_reason([decision.get("decision_reason", "")]),
            rationale=normalized_reason([group.get("rationale", "")]),
        )

        tv_overrides = [
            row
            for row in override_rows[group_id]
            if row.get("decision", "").strip() == "remove"
            and TV_NOTE.search(row.get("decision_reason", ""))
        ]
        if category != "tv_background_media" and tv_overrides:
            add_row(
                recording=recording,
                category="tv_background_media",
                original_category=group["category"].strip(),
                source_type="segment_override_note",
                group_id=group_id,
                confidence=group["confidence"].strip(),
                group_decision=decision.get("decision", "").strip(),
                decision_application="segment_overrides",
                evidence_removed=len(tv_overrides),
                decision_reason=normalized_reason(
                    row.get("decision_reason", "") for row in tv_overrides
                ),
                rationale=(
                    "Accepted segment overrides explicitly identify this portion "
                    "of the recording as TV/private off-task conversation."
                ),
            )

    for transcript, note_rows in explicit_notes.items():
        recording = recordings[transcript]
        add_row(
            recording=recording,
            category="explicit_bad_data_review_note",
            original_category="",
            source_type="primary_review_note",
            review_ids=";".join(
                sorted(
                    {
                        row.get("review_id", "").strip()
                        for row in note_rows
                        if row.get("review_id", "").strip()
                    }
                )
            ),
            evidence_removed=len(note_rows),
            decision_reason=normalized_reason(
                row.get("decision_reason", "") for row in note_rows
            ),
            rationale=(
                "One or more manual primary-review notes explicitly used "
                "'bad data' or requested a participant-recording double-check."
            ),
        )

    duplicate_recordings = Counter(row["transcript_relative_path"] for row in evidence)
    for row in evidence:
        if duplicate_recordings[row["transcript_relative_path"]] > 1:
            row["counts_overlap_other_evidence_rows"] = "true"

    evidence.sort(
        key=lambda row: (
            CATEGORY_ORDER.get(row["issue_category"], 99),
            row["study_room_id"],
            row["publisher_identity"],
            row["source_evidence_type"],
            row["off_task_group_id"],
        )
    )
    stats = {
        "primary_removed": sum(primary_by_recording.values()),
        "explicit_primary_removed": sum(len(rows) for rows in explicit_notes.values()),
        "off_task_removed": sum(off_task_by_recording.values()),
        "removed_by_recording": dict(removed_by_recording),
    }
    return evidence, recordings, stats


def markdown_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def build_user_requested_list(
    evidence: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    """Collapse TV/media and literal bad-data evidence to one recording row.

    Background music is retained in this concise list only when the same
    recording also has an explicit bad-data/participant-double-check note.
    The full evidence CSV remains the authoritative category register.
    """

    by_recording: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in evidence:
        by_recording[row["transcript_relative_path"]].append(row)

    output: list[dict[str, str]] = []
    for transcript, rows in by_recording.items():
        by_category: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            by_category[row["issue_category"]].append(row)
        has_tv = bool(by_category["tv_background_media"])
        has_bad_note = bool(by_category["explicit_bad_data_review_note"])
        has_music = bool(by_category["background_music"])
        if not (has_tv or has_bad_note):
            continue
        # Music alone is intentionally omitted from this user-specific union.
        include_music = has_music and has_bad_note
        selected_categories = {
            "tv_background_media",
            "explicit_bad_data_review_note",
        }
        if include_music:
            selected_categories.add("background_music")
        selected = [
            row
            for row in rows
            if row["issue_category"] in selected_categories
        ]
        exemplar = selected[0]

        def removed_count(category: str) -> int:
            return sum(
                int(row["evidence_removed_rows"])
                for row in selected
                if row["issue_category"] == category
            )

        summaries = []
        for row in selected:
            label = row["issue_category"]
            detail = normalized_reason(
                (row["review_decision_reason"], row["evidence_rationale"])
            )
            summaries.append(f"{label}: {detail}" if detail else label)
        output.append(
            {
                "study_room_id": exemplar["study_room_id"],
                "participant_id": exemplar["participant_id"],
                "participant_session_id": exemplar["participant_session_id"],
                "publisher_identity": exemplar["publisher_identity"],
                "media_relative_path": exemplar["media_relative_path"],
                "transcript_relative_path": transcript,
                "tv_background_media_flag": "true" if has_tv else "false",
                "background_music_flag": "true" if include_music else "false",
                "explicit_bad_data_review_note_flag": (
                    "true" if has_bad_note else "false"
                ),
                "off_task_group_ids": ";".join(
                    sorted(
                        {
                            row["off_task_group_id"]
                            for row in selected
                            if row["off_task_group_id"]
                        }
                    )
                ),
                "evidence_ids": ";".join(sorted(row["evidence_id"] for row in selected)),
                "source_task_rows": exemplar["source_task_rows"],
                "tv_background_media_removed_rows": str(
                    removed_count("tv_background_media")
                ),
                "background_music_removed_rows": str(
                    removed_count("background_music")
                ),
                "explicit_bad_data_note_removed_rows": str(
                    removed_count("explicit_bad_data_review_note")
                ),
                "recording_total_removed_rows": exemplar[
                    "recording_total_removed_rows"
                ],
                "recording_retained_rows": exemplar["recording_retained_rows"],
                "recording_removed_share": exemplar["recording_removed_share"],
                "evidence_scope": exemplar["evidence_scope"],
                "whole_recording_task_rows_removed": exemplar[
                    "whole_recording_task_rows_removed"
                ],
                "recording_recommendation": exemplar["recording_recommendation"],
                "participant_exclusion_recommendation": exemplar[
                    "participant_exclusion_recommendation"
                ],
                "participant_exclusion_reason": exemplar[
                    "participant_exclusion_reason"
                ],
                "evidence_summary": normalized_reason(summaries),
            }
        )
    output.sort(
        key=lambda row: (
            row["study_room_id"],
            row["publisher_identity"],
            row["participant_id"],
        )
    )
    return output


def render_table(rows: Sequence[dict[str, str]]) -> list[str]:
    lines = [
        "| Room | Participant | Session | Publisher | Group | Evidence removed | "
        "Recording removed/source | Retained | Scope |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                markdown_escape(value)
                for value in (
                    row["study_room_id"],
                    row["participant_id"],
                    row["participant_session_id"],
                    row["publisher_identity"],
                    row["off_task_group_id"] or "—",
                    row["evidence_removed_rows"],
                    (
                        f"{row['recording_total_removed_rows']}/"
                        f"{row['source_task_rows']}"
                    ),
                    row["recording_retained_rows"],
                    row["evidence_scope"],
                )
            )
            + " |"
        )
    if not rows:
        lines.append("| — | — | — | — | — | 0 | 0/0 | 0 | — |")
    return lines


def render_report(
    evidence: Sequence[dict[str, str]],
    user_list: Sequence[dict[str, str]],
    recordings: dict[str, Recording],
    stats: dict[str, Any],
    input_paths: Sequence[Path],
    excluded_rooms: Sequence[str],
) -> str:
    categories = Counter(row["issue_category"] for row in evidence)
    tv_rows = [row for row in evidence if row["issue_category"] == "tv_background_media"]
    music_rows = [row for row in evidence if row["issue_category"] == "background_music"]
    bad_rows = [
        row
        for row in evidence
        if row["issue_category"] == "explicit_bad_data_review_note"
    ]
    unique_recordings = {row["transcript_relative_path"] for row in evidence}
    unique_participants = {row["participant_id"] for row in evidence}
    lines = [
        "# Participant/Recording Transcript Issue Evidence",
        "",
        "This report summarizes completed manual-review evidence. It is a "
        "recording-scoped evidence register, not a blanket participant exclusion list.",
        "",
        "## Scope",
        "",
        f"- Evidence rows: **{len(evidence):,}**",
        f"- Unique publisher recordings represented: **{len(unique_recordings):,}**",
        f"- Unique stable participants represented: **{len(unique_participants):,}**",
        f"- Deduplicated TV/noise-or-explicit-bad-data list: **{len(user_list):,} recordings**",
        f"- Prior primary-review removals inspected: **{stats['primary_removed']:,}**",
        f"- Prior off-task removals inspected: **{stats['off_task_removed']:,}**",
        "",
        "| Evidence category | Evidence rows |",
        "| --- | ---: |",
    ]
    for category in sorted(categories, key=lambda key: CATEGORY_ORDER.get(key, 99)):
        lines.append(f"| `{category}` | {categories[category]:,} |")

    lines.extend(
        [
            "",
            "## Requested deduplicated participant/recording list",
            "",
            "`participants_previously_marked_tv_noise_or_bad_data.csv` contains one "
            "row per recording in the union of TV/background-media evidence and "
            "literal bad-data/participant-double-check notes. Background music is "
            "included only when that recording also has an explicit bad-data note. "
            "Boolean columns preserve why each recording entered the list.",
            "",
            "## TV or background-media evidence",
            "",
            *render_table(tv_rows),
            "",
            "The TV/media list includes the accepted partial OT-M segment split. "
            "Its counts overlap the OT-M side-conversation evidence row and must not "
            "be added twice.",
            "",
            "## Background music evidence",
            "",
            *render_table(music_rows),
            "",
            "Music is reported separately because it is environmental/media "
            "contamination but is not necessarily television audio.",
            "",
            "## Explicit bad-data or participant-double-check notes",
            "",
            *render_table(bad_rows),
            "",
            "These rows reproduce only primary-review notes that literally used "
            "'bad data' or requested that the participant recording be double-checked. "
            "They may overlap a TV/media or side-conversation flag for the same recording.",
            "",
            "## Categories kept distinct",
            "",
            f"- Decoder hallucination evidence rows: **{categories['decoder_hallucination']:,}**",
            f"- Generic-phrase hallucination evidence rows: **{categories['generic_phrase_hallucination']:,}**",
            f"- Side-conversation evidence rows: **{categories['side_conversation']:,}**",
            "- Decoder/generic hallucinations describe ASR or sparse-track behavior; "
            "side conversations are usually real speech that is unrelated to the task.",
            (
                "- Generic row-level primary issues were not promoted to participant "
                f"flags: **{stats['primary_removed'] - stats['explicit_primary_removed']:,}** "
                "such removals remain only in the row-level removal ledger."
            ),
            "",
            "## Recommendation semantics",
            "",
            "- `recording_recommendation` describes use of that publisher's reviewed "
            "task transcript. A recording with no retained task rows is marked for "
            "recording-level exclusion; otherwise only previously retained rows are used.",
            "- `participant_exclusion_recommendation` is always "
            "`not_recommended_from_transcript_evidence_alone`. A contaminated recording "
            "does not establish that every form of data from the stable participant is bad.",
            "- Evidence-row removal counts can overlap when one recording has multiple "
            "evidence categories. Use the combined removal ledger for mutually exclusive "
            "row totals.",
        ]
    )

    if excluded_rooms:
        lines.extend(["", "## User-requested room exclusions", ""])
        source_by_room: Counter[str] = Counter()
        for recording in recordings.values():
            source_by_room[recording.study_room_id] += recording.source_rows
        removed_by_room: Counter[str] = Counter()
        for transcript, recording in recordings.items():
            removed_by_room[recording.study_room_id] += stats[
                "removed_by_recording"
            ].get(
                transcript,
                0,
            )
        lines.extend(
            [
                "| Room | Source task rows | Previously removed | Previously retained | Basis |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for room in sorted(set(excluded_rooms)):
            source_count = source_by_room[room]
            removed_count = removed_by_room[room]
            lines.append(
                f"| {markdown_escape(room)} | {source_count:,} | {removed_count:,} | "
                f"{source_count - removed_count:,} | User request; not a quality inference |"
            )

    lines.extend(["", "## Inputs", ""])
    lines.extend(f"- `{path}`" for path in input_paths)
    return "\n".join(lines) + "\n"


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, str]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def stage_text(output_dir: Path, suffix: str, write: Any) -> Path:
    handle = tempfile.NamedTemporaryFile(
        mode="w", prefix=".recording-quality-", suffix=suffix, dir=output_dir, delete=False
    )
    path = Path(handle.name)
    handle.close()
    try:
        write(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def commit_outputs(
    staged: Sequence[tuple[Path, Path]], overwrite: bool
) -> None:
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        if overwrite:
            for _, target in staged:
                if target.exists():
                    fd, backup_name = tempfile.mkstemp(
                        prefix=f".{target.name}.", suffix=".bak", dir=target.parent
                    )
                    os.close(fd)
                    backup = Path(backup_name)
                    backup.unlink()
                    os.replace(target, backup)
                    backups.append((backup, target))
        for stage, target in staged:
            os.replace(stage, target)
            installed.append(target)
    except Exception:
        for target in reversed(installed):
            target.unlink(missing_ok=True)
        for backup, target in reversed(backups):
            os.replace(backup, target)
        raise
    finally:
        for stage, _ in staged:
            stage.unlink(missing_ok=True)
        for backup, _ in backups:
            backup.unlink(missing_ok=True)


def build_quality_flags(
    source_task_transcript_csv: Path,
    off_task_groups_csv: Path,
    off_task_group_decisions_csv: Path,
    off_task_segment_overrides_csv: Path,
    combined_removal_log_csv: Path,
    output_dir: Path,
    *,
    excluded_rooms: Sequence[str] = (),
    overwrite: bool = False,
) -> BuildSummary:
    input_paths = (
        source_task_transcript_csv,
        off_task_groups_csv,
        off_task_group_decisions_csv,
        off_task_segment_overrides_csv,
        combined_removal_log_csv,
    )
    output_paths = (
        output_dir / EVIDENCE_FILENAME,
        output_dir / USER_LIST_FILENAME,
        output_dir / REPORT_FILENAME,
    )
    resolved_inputs = {path.resolve(strict=False) for path in input_paths}
    if any(path.resolve(strict=False) in resolved_inputs for path in output_paths):
        raise QualityFlagError("An output path must not replace an input file.")
    if output_dir.exists() and not output_dir.is_dir():
        raise QualityFlagError(f"Output path is not a directory: {output_dir}")
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to replace existing output(s) without --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    source = read_csv_document(
        source_task_transcript_csv, "Source task transcript", SOURCE_REQUIRED
    )
    groups = read_csv_document(off_task_groups_csv, "Off-task groups", GROUP_REQUIRED)
    decisions = read_csv_document(
        off_task_group_decisions_csv, "Off-task group decisions", DECISION_REQUIRED
    )
    overrides = read_csv_document(
        off_task_segment_overrides_csv, "Off-task segment overrides", OVERRIDE_REQUIRED
    )
    removals = read_csv_document(
        combined_removal_log_csv, "Combined removal log", REMOVAL_REQUIRED
    )
    evidence, recordings, stats = build_evidence(
        source, groups, decisions, overrides, removals
    )
    user_list = build_user_requested_list(evidence)

    output_dir.mkdir(parents=True, exist_ok=True)
    report = render_report(
        evidence, user_list, recordings, stats, input_paths, excluded_rooms
    )
    staged_csv = stage_text(
        output_dir, ".csv", lambda path: write_csv(path, OUTPUT_FIELDS, evidence)
    )
    staged_user_list = stage_text(
        output_dir,
        ".csv",
        lambda path: write_csv(path, USER_LIST_FIELDS, user_list),
    )
    staged_report = stage_text(
        output_dir,
        ".md",
        lambda path: path.write_text(report, encoding="utf-8"),
    )
    commit_outputs(
        (
            (staged_csv, output_paths[0]),
            (staged_user_list, output_paths[1]),
            (staged_report, output_paths[2]),
        ),
        overwrite,
    )

    categories = Counter(row["issue_category"] for row in evidence)
    return BuildSummary(
        evidence_count=len(evidence),
        user_list_count=len(user_list),
        recording_count=len({row["transcript_relative_path"] for row in evidence}),
        participant_count=len({row["participant_id"] for row in evidence}),
        tv_background_count=categories["tv_background_media"],
        music_count=categories["background_music"],
        explicit_bad_data_count=categories["explicit_bad_data_review_note"],
        evidence_csv=output_paths[0],
        user_list_csv=output_paths[1],
        report_md=output_paths[2],
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_quality_flags(
            args.source_task_transcript_csv,
            args.off_task_groups_csv,
            args.off_task_group_decisions_csv,
            args.off_task_segment_overrides_csv,
            args.combined_removal_log_csv,
            args.output_dir,
            excluded_rooms=args.excluded_room,
            overwrite=args.overwrite,
        )
    except FileExistsError as error:
        eprint(f"ERROR: {error}")
        return 2
    except (QualityFlagError, OSError) as error:
        eprint(f"ERROR: {error}")
        return 1

    print(
        "Built recording quality evidence: "
        f"{summary.evidence_count} rows across {summary.recording_count} recordings "
        f"and {summary.participant_count} participants; "
        f"TV/media={summary.tv_background_count}, music={summary.music_count}, "
        f"explicit-bad-data={summary.explicit_bad_data_count}; "
        f"requested deduplicated list={summary.user_list_count}."
    )
    print(f"Evidence CSV: {summary.evidence_csv}")
    print(f"Requested recording list: {summary.user_list_csv}")
    print(f"Report: {summary.report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
