#!/usr/bin/env python3
"""Analyze speaking time, proficiency, personality, and team performance.

The script reads the final sparse-reviewed four-player speaking summaries and
builds two analysis tables:

* one row per participant, aggregating the two main tasks (grids 4 and 5);
* one row per room-grid, joining speaking-time balance metrics to task score.

The primary participant outcome is a ratio of sums: a participant's exact
speaker-seconds over grids 4 and 5 divided by the room's total speaker-seconds
over those grids.  This is undefined when both room-grid totals are zero.
Participant models absorb room effects and use room-clustered inference.

The primary team model is:

    task score ~ effective speaker count + grid + task position + task order

with room-clustered inference.  All-zero room-grids retain their performance
score but have undefined speaking-balance metrics.  Existing normalized
Shannon-entropy analyses are retained for comparison.

Raw exports are read only.  Derived CSVs, a Markdown report, and run metadata
are written to a separate output directory.

Usage:
    python3 scripts/analyze_speaking_relationships.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
from importlib.metadata import version as package_version
import json
import math
import os
import platform
from pathlib import Path
import shlex
import sys
from typing import Callable, Iterable, Sequence

import numpy as np
import scipy
from scipy import stats


TEAM_SIZE = 4
MAIN_GRIDS = (4, 5)
PRACTICE_GRID = 6
EXPECTED_GRIDS = (4, 5, 6)
DEFAULT_EXCLUDED_ROOM = "JM7dHcNmL"
DEFAULT_RESAMPLES = 9_999
DEFAULT_SEED = 20_260_722

DEFAULT_DATA_DIR = Path("datafiles/participant_exports0717final")
DEFAULT_SPEAKING_DIR = Path(
    "outputs/speaking_time/final_29_rooms_sparse_reviewed"
)
DEFAULT_PROFICIENCY_DIR = Path("outputs/proficiency_gap")
DEFAULT_OUTPUT_DIR = Path("outputs/speaking_relationships")

SPEAKING_FILENAME = "room_grid_speaking_summary.csv"
EVENNESS_FILENAME = "room_grid_speaking_evenness.csv"
MAPPING_FILENAME = "retained_30_room_proficiency_mapping.csv"
DEMOGRAPHICS_FILENAME = "demographics.csv"
PERFORMANCE_FILENAME = "game_scores_main.csv"
RECORDING_INFO_FILENAME = "transcript_alignment/recording_info.csv"
ISSUE_EVIDENCE_FILENAME = (
    "transcript_alignment/final_transcript_review_29_rooms/"
    "participant_recording_issue_evidence.csv"
)
SPARSE_REMOVALS_FILENAME = (
    "transcript_alignment/final_transcript_review_29_rooms/"
    "sparse_speaker_review_removed_transcript_segments.csv"
)
SCREENING_AUDIT_FILENAME = "screening_mapping_audit.csv"
PRIOR_EXPOSURE_FILENAME = "prior_room_exposure_audit.csv"

TIPI_SCORING_URL = (
    "https://gosling.psy.utexas.edu/scales-weve-developed/"
    "ten-item-personality-measure-tipi/"
)

# The export names match the TIPI item stems, but the deployed prompt and
# anchors are not in this repository.  Outputs therefore say TIPI-compatible
# rather than asserting instrument identity.
TIPI_SCALES = (
    (
        "tipiExtraversion",
        "Extraversion",
        "personality_extraverted",
        "personality_reserved",
    ),
    (
        "tipiAgreeableness",
        "Agreeableness",
        "personality_sympathetic",
        "personality_critical",
    ),
    (
        "tipiConscientiousness",
        "Conscientiousness",
        "personality_dependable",
        "personality_disorganized",
    ),
    (
        "tipiEmotionalStability",
        "Emotional stability",
        "personality_calm",
        "personality_anxious",
    ),
    (
        "tipiOpenness",
        "Openness",
        "personality_openness",
        "personality_conventional",
    ),
)
PERSONALITY_ITEM_FIELDS = tuple(
    dict.fromkeys(
        item
        for _, _, positive_item, reverse_item in TIPI_SCALES
        for item in (positive_item, reverse_item)
    )
)

ORDER_TO_SEQUENCE = {
    "grid order 1": (6, 9, 5, 8, 4),
    "grid order 2": (6, 9, 4, 8, 5),
}
ORDER_TO_LABEL = {
    "grid order 1": "5_to_4",
    "grid order 2": "4_to_5",
}


@dataclass(frozen=True)
class Team:
    room_id: str
    grid_order: str
    grid_sequence: tuple[int, ...]
    participant_ids: tuple[str, ...]
    proficiency_scores: tuple[float, ...]
    team_mean_proficiency: float
    team_sd_proficiency: float
    team_range_proficiency: float


@dataclass(frozen=True)
class SpeakingRow:
    study_id: str
    room_id: str
    grid: int
    room_name: str
    total_count: int
    total_duration: float
    participant_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    counts: tuple[int, ...]
    durations: tuple[float, ...]
    ratios: tuple[float | None, ...]


@dataclass(frozen=True)
class EvennessRow:
    room_id: str
    grid: int
    active_speaker_count: int
    valid: bool
    invalid_reason: str
    entropy_nats: float | None
    evenness: float | None
    effective_speaker_count: float | None


@dataclass(frozen=True)
class PerformanceRow:
    room_id: str
    grid: int
    timestamp: int
    duration_ms: int
    score: float


@dataclass
class ModelFit:
    term_names: tuple[str, ...]
    estimates: np.ndarray
    standard_errors: np.ndarray
    confidence_low: np.ndarray
    confidence_high: np.ndarray
    p_values: np.ndarray
    covariance: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    leverage: np.ndarray
    degrees_freedom: int
    covariance_type: str
    r_squared: float
    adjusted_r_squared: float


@dataclass(frozen=True)
class WildBootstrapResult:
    confidence_low: float
    confidence_high: float
    p_value: float
    valid_draws: int


def clean_cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def parse_float(value: object, label: str) -> float:
    raw = clean_cell(value)
    try:
        number = float(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be numeric; found {raw!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite; found {raw!r}")
    return number


def parse_optional_float(value: object, label: str) -> float | None:
    raw = clean_cell(value)
    return None if not raw else parse_float(raw, label)


def parse_int(value: object, label: str) -> int:
    raw = clean_cell(value)
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw!r}") from error


def parse_nonnegative_decimal(value: object, label: str) -> Decimal:
    raw = clean_cell(value)
    try:
        number = Decimal(raw)
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{label} must be numeric; found {raw!r}") from error
    if not number.is_finite() or number < 0:
        raise ValueError(f"{label} must be finite and non-negative; found {raw!r}")
    return number


def parse_bool(value: object, label: str) -> bool:
    raw = clean_cell(value).lower()
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError(f"{label} must be true or false; found {raw!r}")


def parse_sequence(value: object, label: str) -> tuple[int, ...]:
    raw = clean_cell(value)
    if not raw:
        raise ValueError(f"{label} is blank")
    return tuple(parse_int(part, label) for part in raw.split(","))


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        fieldnames = [clean_cell(field) for field in reader.fieldnames]
        if any(not field for field in fieldnames):
            raise ValueError(f"CSV contains a blank header: {path}")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"CSV contains duplicate headers: {path}")
        reader.fieldnames = fieldnames
        return fieldnames, list(reader)


def require_fields(
    fieldnames: Iterable[str], required: Iterable[str], path: Path
) -> None:
    missing = sorted(set(required) - set(fieldnames))
    if missing:
        raise ValueError(f"{path} is missing required fields: {', '.join(missing)}")


def load_teams(path: Path, excluded_rooms: set[str]) -> list[Team]:
    fields, rows = read_csv_rows(path)
    required = ["roomId", "gridOrder", "gridSequence"]
    for slot in range(1, TEAM_SIZE + 1):
        required.extend(
            [
                f"player{slot}ParticipantId",
                f"player{slot}ProficiencyScore",
            ]
        )
    required.extend(
        [
            "teamMeanProficiency",
            "teamSdProficiency",
            "teamRangeProficiency",
        ]
    )
    require_fields(fields, required, path)

    teams: list[Team] = []
    seen_rooms: set[str] = set()
    seen_participants: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id in excluded_rooms:
            continue
        if not room_id or room_id in seen_rooms:
            raise ValueError(f"Blank or duplicate roomId at {path} row {row_number}")
        seen_rooms.add(room_id)
        order = clean_cell(row.get("gridOrder"))
        if order not in ORDER_TO_SEQUENCE:
            raise ValueError(f"Unknown gridOrder for {room_id}: {order!r}")
        sequence = parse_sequence(row.get("gridSequence"), f"{room_id} sequence")
        if sequence != ORDER_TO_SEQUENCE[order]:
            raise ValueError(
                f"{room_id} sequence {sequence} does not match {order}"
            )
        participant_ids = tuple(
            clean_cell(row.get(f"player{slot}ParticipantId"))
            for slot in range(1, TEAM_SIZE + 1)
        )
        if any(not value for value in participant_ids):
            raise ValueError(f"Blank participant ID in room {room_id}")
        if len(set(participant_ids)) != TEAM_SIZE:
            raise ValueError(f"Duplicate participant ID in room {room_id}")
        overlap = set(participant_ids) & seen_participants
        if overlap:
            raise ValueError(
                "Participants occur in more than one retained room: "
                f"{', '.join(sorted(overlap))}"
            )
        seen_participants.update(participant_ids)
        scores = tuple(
            parse_float(
                row.get(f"player{slot}ProficiencyScore"),
                f"{room_id} player {slot} proficiency",
            )
            for slot in range(1, TEAM_SIZE + 1)
        )
        mean = parse_float(row.get("teamMeanProficiency"), f"{room_id} mean")
        sd = parse_float(row.get("teamSdProficiency"), f"{room_id} SD")
        range_value = parse_float(
            row.get("teamRangeProficiency"), f"{room_id} range"
        )
        values = np.asarray(scores)
        if not math.isclose(mean, float(values.mean()), abs_tol=1e-6):
            raise ValueError(f"Stored team mean does not reconcile for {room_id}")
        if not math.isclose(sd, float(values.std(ddof=1)), abs_tol=1e-6):
            raise ValueError(f"Stored team SD does not reconcile for {room_id}")
        if not math.isclose(
            range_value, float(values.max() - values.min()), abs_tol=1e-6
        ):
            raise ValueError(f"Stored team range does not reconcile for {room_id}")
        teams.append(
            Team(
                room_id=room_id,
                grid_order=order,
                grid_sequence=sequence,
                participant_ids=participant_ids,
                proficiency_scores=scores,
                team_mean_proficiency=mean,
                team_sd_proficiency=sd,
                team_range_proficiency=range_value,
            )
        )
    if not teams:
        raise ValueError("No retained teams remain after exclusions")
    return sorted(teams, key=lambda team: team.room_id)


def load_speaking_rows(path: Path) -> dict[tuple[str, int], SpeakingRow]:
    fields, rows = read_csv_rows(path)
    required = [
        "studyId",
        "roomId",
        "grid",
        "roomName",
        "roomTotalUtteranceCount",
        "roomTotalSpeakingDurationSeconds",
    ]
    for slot in range(1, TEAM_SIZE + 1):
        required.extend(
            [
                f"player{slot}ParticipantId",
                f"player{slot}SessionId",
                f"player{slot}UtteranceCount",
                f"player{slot}SpeakingDurationSeconds",
                f"player{slot}SpeakingRatio",
            ]
        )
    require_fields(fields, required, path)

    result: dict[tuple[str, int], SpeakingRow] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        grid = parse_int(row.get("grid"), f"{path} row {row_number} grid")
        key = (room_id, grid)
        if not room_id or key in result:
            raise ValueError(f"Blank or duplicate room-grid at {path} row {row_number}")
        total_count = parse_int(
            row.get("roomTotalUtteranceCount"), f"{key} total count"
        )
        total_decimal = parse_nonnegative_decimal(
            row.get("roomTotalSpeakingDurationSeconds"), f"{key} total duration"
        )
        participant_ids = tuple(
            clean_cell(row.get(f"player{slot}ParticipantId"))
            for slot in range(1, TEAM_SIZE + 1)
        )
        session_ids = tuple(
            clean_cell(row.get(f"player{slot}SessionId"))
            for slot in range(1, TEAM_SIZE + 1)
        )
        if any(not value for value in participant_ids + session_ids):
            raise ValueError(f"Blank player identity at {path} row {row_number}")
        if len(set(participant_ids)) != TEAM_SIZE:
            raise ValueError(f"Duplicate participant at {path} row {row_number}")
        counts = tuple(
            parse_int(row.get(f"player{slot}UtteranceCount"), f"{key} count")
            for slot in range(1, TEAM_SIZE + 1)
        )
        duration_decimals = tuple(
            parse_nonnegative_decimal(
                row.get(f"player{slot}SpeakingDurationSeconds"),
                f"{key} player {slot} duration",
            )
            for slot in range(1, TEAM_SIZE + 1)
        )
        if total_count != sum(counts) or total_decimal != sum(
            duration_decimals, Decimal(0)
        ):
            raise ValueError(f"Player totals do not reconcile for {key}")
        ratios: list[float | None] = []
        for slot, (count, duration) in enumerate(
            zip(counts, duration_decimals), start=1
        ):
            if count < 0 or (count == 0) != (duration == 0):
                raise ValueError(f"Invalid count/duration for {key} player {slot}")
            ratio = parse_optional_float(
                row.get(f"player{slot}SpeakingRatio"), f"{key} player {slot} ratio"
            )
            expected_ratio = (
                None if total_decimal == 0 else float(duration / total_decimal)
            )
            if expected_ratio is None:
                if ratio is not None:
                    raise ValueError(f"All-zero {key} must have blank player ratios")
            elif ratio is None or not math.isclose(
                ratio, expected_ratio, rel_tol=0, abs_tol=5e-12
            ):
                raise ValueError(f"Player ratio does not reconcile for {key}")
            ratios.append(ratio)
        result[key] = SpeakingRow(
            study_id=clean_cell(row.get("studyId")),
            room_id=room_id,
            grid=grid,
            room_name=clean_cell(row.get("roomName")),
            total_count=total_count,
            total_duration=float(total_decimal),
            participant_ids=participant_ids,
            session_ids=session_ids,
            counts=counts,
            durations=tuple(float(value) for value in duration_decimals),
            ratios=tuple(ratios),
        )
    if not result:
        raise ValueError(f"Speaking summary has no data rows: {path}")
    return result


def fixed_team_evenness(durations: Sequence[float]) -> tuple[float, float] | None:
    if len(durations) != TEAM_SIZE or any(
        not math.isfinite(value) or value < 0 for value in durations
    ):
        raise ValueError("Evenness requires four finite non-negative durations")
    total = math.fsum(durations)
    if total == 0:
        return None
    shares = [duration / total for duration in durations]
    entropy = -math.fsum(
        share * math.log(share) for share in shares if share > 0
    )
    if abs(entropy) < 1e-12:
        entropy = 0.0
    return entropy, entropy / math.log(TEAM_SIZE)


def fixed_team_effective_speaker_count(
    durations: Sequence[float],
) -> float | None:
    """Return inverse-Simpson effective speakers for a four-player team."""

    if len(durations) != TEAM_SIZE or any(
        not math.isfinite(value) or value < 0 for value in durations
    ):
        raise ValueError(
            "Effective speaker count requires four finite non-negative durations"
        )
    total = math.fsum(durations)
    if total == 0:
        return None
    sum_squares = math.fsum(value * value for value in durations)
    effective_count = total * total / sum_squares
    if 1 - 1e-12 < effective_count < 1:
        effective_count = 1.0
    if TEAM_SIZE < effective_count < TEAM_SIZE + 1e-12:
        effective_count = float(TEAM_SIZE)
    if not 1 <= effective_count <= TEAM_SIZE:
        raise ValueError(
            "Effective speaker count is outside "
            f"[1, {TEAM_SIZE}]: {effective_count}"
        )
    return effective_count


def load_evenness_rows(
    path: Path,
    speaking: dict[tuple[str, int], SpeakingRow],
) -> dict[tuple[str, int], EvennessRow]:
    fields, rows = read_csv_rows(path)
    required = [
        "roomId",
        "grid",
        "activeSpeakerCount",
        "evennessValid",
        "evennessInvalidReason",
        "speakingTimeShannonEntropyNats",
        "speakingTimeEvenness",
    ]
    require_fields(fields, required, path)
    has_effective_speaker_count = (
        "speakingTimeEffectiveSpeakerCount" in fields
    )
    result: dict[tuple[str, int], EvennessRow] = {}
    for row_number, row in enumerate(rows, start=2):
        key = (
            clean_cell(row.get("roomId")),
            parse_int(row.get("grid"), f"{path} row {row_number} grid"),
        )
        if key in result or key not in speaking:
            raise ValueError(f"Duplicate or unknown evenness key: {key}")
        source = speaking[key]
        active = parse_int(row.get("activeSpeakerCount"), f"{key} active speakers")
        valid = parse_bool(row.get("evennessValid"), f"{key} evennessValid")
        entropy = parse_optional_float(
            row.get("speakingTimeShannonEntropyNats"), f"{key} entropy"
        )
        evenness = parse_optional_float(
            row.get("speakingTimeEvenness"), f"{key} evenness"
        )
        calculated = fixed_team_evenness(source.durations)
        calculated_effective_count = fixed_team_effective_speaker_count(
            source.durations
        )
        effective_count = (
            parse_optional_float(
                row.get("speakingTimeEffectiveSpeakerCount"),
                f"{key} effective speaker count",
            )
            if has_effective_speaker_count
            else calculated_effective_count
        )
        expected_active = sum(value > 0 for value in source.durations)
        if active != expected_active:
            raise ValueError(f"Active-speaker count does not reconcile for {key}")
        if calculated is None:
            if (
                valid
                or entropy is not None
                or evenness is not None
                or effective_count is not None
                or calculated_effective_count is not None
            ):
                raise ValueError(
                    f"All-zero {key} must have undefined speaking metrics"
                )
        else:
            expected_entropy, expected_evenness = calculated
            if (
                not valid
                or entropy is None
                or evenness is None
                or effective_count is None
                or calculated_effective_count is None
            ):
                raise ValueError(
                    f"Positive-duration {key} must have speaking metrics"
                )
            if not math.isclose(entropy, expected_entropy, abs_tol=5e-12):
                raise ValueError(f"Entropy does not reconcile for {key}")
            if not math.isclose(evenness, expected_evenness, abs_tol=5e-12):
                raise ValueError(f"Evenness does not reconcile for {key}")
            if not math.isclose(
                effective_count,
                calculated_effective_count,
                rel_tol=0,
                abs_tol=5e-12,
            ):
                raise ValueError(
                    f"Effective speaker count does not reconcile for {key}"
                )
            if effective_count > active + 5e-12:
                raise ValueError(
                    f"Effective speaker count exceeds active speakers for {key}"
                )
        result[key] = EvennessRow(
            room_id=key[0],
            grid=key[1],
            active_speaker_count=active,
            valid=valid,
            invalid_reason=clean_cell(row.get("evennessInvalidReason")),
            entropy_nats=entropy,
            evenness=evenness,
            effective_speaker_count=effective_count,
        )
    if set(result) != set(speaking):
        raise ValueError("Evenness and speaking summaries have different room-grid keys")
    return result


def load_performance_rows(
    path: Path, retained_rooms: set[str]
) -> dict[tuple[str, int], PerformanceRow]:
    fields, rows = read_csv_rows(path)
    require_fields(fields, ["roomId", "grid", "timestamp", "duration", "score"], path)
    result: dict[tuple[str, int], PerformanceRow] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        grid = parse_int(row.get("grid"), f"{path} row {row_number} grid")
        if room_id not in retained_rooms or grid not in MAIN_GRIDS:
            continue
        key = (room_id, grid)
        if key in result:
            raise ValueError(f"Duplicate performance key: {key}")
        duration = parse_int(row.get("duration"), f"{key} duration")
        if duration <= 0:
            raise ValueError(f"Performance duration must be positive for {key}")
        result[key] = PerformanceRow(
            room_id=room_id,
            grid=grid,
            timestamp=parse_int(row.get("timestamp"), f"{key} timestamp"),
            duration_ms=duration,
            score=parse_float(row.get("score"), f"{key} score"),
        )
    expected = {(room, grid) for room in retained_rooms for grid in MAIN_GRIDS}
    if set(result) != expected:
        missing = sorted(expected - set(result))
        extra = sorted(set(result) - expected)
        raise ValueError(f"Performance key mismatch; missing={missing}, extra={extra}")
    return result


def score_tipi_items(row: dict[str, str], label: str) -> dict[str, float]:
    values: dict[str, int] = {}
    for field in PERSONALITY_ITEM_FIELDS:
        value = parse_int(row.get(field), f"{label} {field}")
        if not 1 <= value <= 7:
            raise ValueError(f"{label} {field} is outside the 1-7 range: {value}")
        values[field] = value
    return {
        output_field: (values[positive_item] + 8 - values[reverse_item]) / 2
        for output_field, _, positive_item, reverse_item in TIPI_SCALES
    }


def load_personality(path: Path) -> dict[str, dict[str, float]]:
    fields, rows = read_csv_rows(path)
    require_fields(fields, ["participantId", *PERSONALITY_ITEM_FIELDS], path)
    result: dict[str, dict[str, float]] = {}
    for row_number, row in enumerate(rows, start=2):
        participant_id = clean_cell(row.get("participantId"))
        if not participant_id or participant_id in result:
            raise ValueError(f"Blank or duplicate participantId at {path} row {row_number}")
        result[participant_id] = score_tipi_items(row, participant_id)
    return result


def load_flag_keys(
    *,
    issue_path: Path,
    sparse_removal_path: Path,
    screening_audit_path: Path,
    prior_exposure_path: Path,
    recording_info_path: Path,
    roster_keys: set[tuple[str, str]],
    roster_sessions: dict[tuple[str, str], str],
) -> dict[str, set[tuple[str, str]] | set[str]]:
    issue_fields, issue_rows = read_csv_rows(issue_path)
    require_fields(
        issue_fields,
        ["study_room_id", "participant_id", "recording_recommendation"],
        issue_path,
    )
    whole_recording_excluded = {
        (clean_cell(row.get("study_room_id")), clean_cell(row.get("participant_id")))
        for row in issue_rows
        if clean_cell(row.get("recording_recommendation"))
        == "exclude_recording_no_retained_task_transcript"
    } & roster_keys

    sparse_fields, sparse_rows = read_csv_rows(sparse_removal_path)
    require_fields(sparse_fields, ["study_room_id", "participant_id"], sparse_removal_path)
    sparse_removed = {
        (clean_cell(row.get("study_room_id")), clean_cell(row.get("participant_id")))
        for row in sparse_rows
    } & roster_keys

    screening_fields, screening_rows = read_csv_rows(screening_audit_path)
    require_fields(
        screening_fields, ["roomId", "participantId", "attemptCount"], screening_audit_path
    )
    repeated_screeners = {
        (clean_cell(row.get("roomId")), clean_cell(row.get("participantId")))
        for row in screening_rows
        if parse_int(row.get("attemptCount"), "attemptCount") > 1
    } & roster_keys

    exposure_fields, exposure_rows = read_csv_rows(prior_exposure_path)
    require_fields(exposure_fields, ["retainedRoomId", "participantId"], prior_exposure_path)
    prior_exposure = {
        (
            clean_cell(row.get("retainedRoomId")),
            clean_cell(row.get("participantId")),
        )
        for row in exposure_rows
    } & roster_keys

    recording_fields, recording_rows = read_csv_rows(recording_info_path)
    require_fields(
        recording_fields,
        [
            "study_room_id",
            "participant_id",
            "recording_session_id",
            "transcript_status",
        ],
        recording_info_path,
    )
    recording_status: dict[tuple[str, str], str] = {}
    for row in recording_rows:
        key = (
            clean_cell(row.get("study_room_id")),
            clean_cell(row.get("participant_id")),
        )
        if key not in roster_keys:
            continue
        if clean_cell(row.get("recording_session_id")) != roster_sessions[key]:
            continue
        if key in recording_status:
            raise ValueError(f"Multiple recording-info rows for retained player {key}")
        recording_status[key] = clean_cell(row.get("transcript_status"))
    if set(recording_status) != roster_keys:
        raise ValueError("Recording-info join is incomplete for the retained roster")
    empty_transcripts = {
        key for key, status in recording_status.items() if status == "empty"
    }
    return {
        "whole_recording_excluded": whole_recording_excluded,
        "sparse_removed": sparse_removed,
        "repeated_screeners": repeated_screeners,
        "prior_exposure": prior_exposure,
        "empty_transcripts": empty_transcripts,
    }


def validate_scope(
    teams: Sequence[Team],
    speaking: dict[tuple[str, int], SpeakingRow],
) -> None:
    team_by_room = {team.room_id: team for team in teams}
    expected_keys = {
        (team.room_id, grid) for team in teams for grid in EXPECTED_GRIDS
    }
    if set(speaking) != expected_keys:
        missing = sorted(expected_keys - set(speaking))
        extra = sorted(set(speaking) - expected_keys)
        raise ValueError(f"Speaking scope mismatch; missing={missing}, extra={extra}")
    for key, row in speaking.items():
        team = team_by_room[key[0]]
        if row.participant_ids != team.participant_ids:
            raise ValueError(f"Player slots disagree between mapping and speaking for {key}")
    for team in teams:
        reference = speaking[(team.room_id, EXPECTED_GRIDS[0])]
        for grid in EXPECTED_GRIDS[1:]:
            comparison = speaking[(team.room_id, grid)]
            if comparison.session_ids != reference.session_ids:
                raise ValueError(
                    f"Player session slots change across grids in {team.room_id}"
                )
            if comparison.study_id != reference.study_id:
                raise ValueError(f"Study ID changes across grids in {team.room_id}")
            if comparison.room_name != reference.room_name:
                raise ValueError(f"Room name changes across grids in {team.room_id}")


def z_scores(values: Sequence[float]) -> tuple[np.ndarray, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    if not math.isfinite(sd) or sd <= 0:
        raise ValueError("Cannot standardize a constant variable")
    return (array - mean) / sd, mean, sd


def build_participant_rows(
    *,
    teams: Sequence[Team],
    speaking: dict[tuple[str, int], SpeakingRow],
    performance: dict[tuple[str, int], PerformanceRow],
    personality: dict[str, dict[str, float]],
    flags: dict[str, set[tuple[str, str]] | set[str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for team in teams:
        main_task_duration_minutes = sum(
            performance[(team.room_id, grid)].duration_ms for grid in MAIN_GRIDS
        ) / 60_000
        for slot_index in range(TEAM_SIZE):
            participant_id = team.participant_ids[slot_index]
            key = (team.room_id, participant_id)
            grid_rows = {grid: speaking[(team.room_id, grid)] for grid in EXPECTED_GRIDS}
            main_duration = math.fsum(
                grid_rows[grid].durations[slot_index] for grid in MAIN_GRIDS
            )
            main_count = sum(grid_rows[grid].counts[slot_index] for grid in MAIN_GRIDS)
            main_room_duration = math.fsum(
                grid_rows[grid].total_duration for grid in MAIN_GRIDS
            )
            main_share = (
                main_duration / main_room_duration if main_room_duration > 0 else None
            )
            all_duration = math.fsum(
                grid_rows[grid].durations[slot_index] for grid in EXPECTED_GRIDS
            )
            all_room_duration = math.fsum(
                grid_rows[grid].total_duration for grid in EXPECTED_GRIDS
            )
            all_share = all_duration / all_room_duration if all_room_duration > 0 else None
            personality_scores = personality.get(participant_id, {})
            output: dict[str, object] = {
                "roomId": team.room_id,
                "taskOrder": ORDER_TO_LABEL[team.grid_order],
                "order5First": int(team.grid_order == "grid order 1"),
                "playerSlot": slot_index + 1,
                "participantId": participant_id,
                "participantSessionId": grid_rows[MAIN_GRIDS[0]].session_ids[slot_index],
                "proficiencyScore": team.proficiency_scores[slot_index],
                "teamMeanProficiency": team.team_mean_proficiency,
                "teamSdProficiency": team.team_sd_proficiency,
                "withinTeamProficiencyDeviation": (
                    team.proficiency_scores[slot_index]
                    - team.team_mean_proficiency
                ),
                "hasPersonalityData": bool(personality_scores),
            }
            for output_field, _, _, _ in TIPI_SCALES:
                output[output_field] = personality_scores.get(output_field)
            for grid in EXPECTED_GRIDS:
                grid_row = grid_rows[grid]
                output[f"grid{grid}UtteranceCount"] = grid_row.counts[slot_index]
                output[f"grid{grid}SpeakingDurationSeconds"] = grid_row.durations[
                    slot_index
                ]
                output[f"grid{grid}SpeakingRatio"] = grid_row.ratios[slot_index]
                output[f"grid{grid}RoomSpeakingDurationSeconds"] = (
                    grid_row.total_duration
                )
            output.update(
                {
                    "mainTaskUtteranceCount": main_count,
                    "mainTaskSpeakingDurationSeconds": main_duration,
                    "mainTaskLog1pSpeakingDuration": math.log1p(main_duration),
                    "mainTaskSpeakingSecondsPerTaskMinute": (
                        main_duration / main_task_duration_minutes
                    ),
                    "mainTaskRoomSpeakingDurationSeconds": main_room_duration,
                    "mainTaskSpeakingShare": main_share,
                    "mainTaskAnyRetainedSpeech": int(main_duration > 0),
                    "mainTaskActiveGridCount": sum(
                        grid_rows[grid].durations[slot_index] > 0
                        for grid in MAIN_GRIDS
                    ),
                    "bothMainGridRoomTotalsPositive": all(
                        grid_rows[grid].total_duration > 0 for grid in MAIN_GRIDS
                    ),
                    "allTaskSpeakingDurationSeconds": all_duration,
                    "allTaskRoomSpeakingDurationSeconds": all_room_duration,
                    "allTaskSpeakingShare": all_share,
                    "repeatedScreener": key in flags["repeated_screeners"],
                    "priorRoomExposure": key in flags["prior_exposure"],
                    "emptyRawTranscript": key in flags["empty_transcripts"],
                    "wholeRecordingTranscriptExcluded": (
                        key in flags["whole_recording_excluded"]
                    ),
                    "hadSparseReviewRemoval": key in flags["sparse_removed"],
                }
            )
            rows.append(output)

    # A sparse participant-recording is an all-remove group when it appears in
    # the sparse removal ledger and contributes no final rows across any task.
    for row in rows:
        row["allSparseReviewedRowsRemoved"] = bool(
            row["hadSparseReviewRemoval"]
            and float(row["allTaskSpeakingDurationSeconds"]) == 0
        )
    complete_personality_rooms = {
        room_id
        for room_id in {str(row["roomId"]) for row in rows}
        if sum(
            bool(row["hasPersonalityData"])
            for row in rows
            if row["roomId"] == room_id
        )
        == TEAM_SIZE
    }
    for row in rows:
        row["roomHasCompletePersonality"] = (
            str(row["roomId"]) in complete_personality_rooms
        )
    return rows


def build_room_grid_rows(
    *,
    teams: Sequence[Team],
    speaking: dict[tuple[str, int], SpeakingRow],
    evenness: dict[tuple[str, int], EvennessRow],
    performance: dict[tuple[str, int], PerformanceRow],
    participant_rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    team_by_room = {team.room_id: team for team in teams}
    mean_z, mean_center, mean_scale = z_scores(
        [team.team_mean_proficiency for team in teams]
    )
    sd_z, sd_center, sd_scale = z_scores(
        [team.team_sd_proficiency for team in teams]
    )
    mean_z_by_room = {
        team.room_id: float(value) for team, value in zip(teams, mean_z)
    }
    sd_z_by_room = {
        team.room_id: float(value) for team, value in zip(teams, sd_z)
    }
    quality_fields = (
        "priorRoomExposure",
        "emptyRawTranscript",
        "wholeRecordingTranscriptExcluded",
        "allSparseReviewedRowsRemoved",
    )
    room_flags = {
        room_id: {
            field: any(
                bool(row[field])
                for row in participant_rows
                if row["roomId"] == room_id
            )
            for field in quality_fields
        }
        for room_id in team_by_room
    }

    score_stats: dict[int, tuple[float, float]] = {}
    for grid in MAIN_GRIDS:
        values = np.asarray(
            [performance[(team.room_id, grid)].score for team in teams], dtype=float
        )
        score_stats[grid] = (float(values.mean()), float(values.std(ddof=1)))

    rows: list[dict[str, object]] = []
    for team in teams:
        order_5_first = int(team.grid_order == "grid order 1")
        for grid in MAIN_GRIDS:
            key = (team.room_id, grid)
            speech = speaking[key]
            entropy = evenness[key]
            score = performance[key]
            second_task = int(
                (order_5_first == 1 and grid == 4)
                or (order_5_first == 0 and grid == 5)
            )
            score_mean, score_sd = score_stats[grid]
            rows.append(
                {
                    "roomId": team.room_id,
                    "grid": grid,
                    "taskOrder": ORDER_TO_LABEL[team.grid_order],
                    "order5First": order_5_first,
                    "taskPosition": 2 if second_task else 1,
                    "secondTask": second_task,
                    "score": score.score,
                    "scoreTimestamp": score.timestamp,
                    "taskDurationMs": score.duration_ms,
                    "scorePer600Seconds": score.score * 600_000 / score.duration_ms,
                    "scoreWithinGridZ": (score.score - score_mean) / score_sd,
                    "roomTotalUtteranceCount": speech.total_count,
                    "roomTotalSpeakingDurationSeconds": speech.total_duration,
                    "log1pRoomSpeakingDurationSeconds": math.log1p(
                        speech.total_duration
                    ),
                    "activeSpeakerCount": entropy.active_speaker_count,
                    "evennessValid": entropy.valid,
                    "evennessInvalidReason": entropy.invalid_reason,
                    "speakingTimeShannonEntropyNats": entropy.entropy_nats,
                    "speakingTimeEvenness": entropy.evenness,
                    "speakingTimeEffectiveSpeakerCount": (
                        entropy.effective_speaker_count
                    ),
                    "evennessPerPoint1": (
                        entropy.evenness / 0.1
                        if entropy.evenness is not None
                        else None
                    ),
                    "teamMeanProficiency": team.team_mean_proficiency,
                    "teamSdProficiency": team.team_sd_proficiency,
                    "teamRangeProficiency": team.team_range_proficiency,
                    "teamMeanProficiencyZ": mean_z_by_room[team.room_id],
                    "teamSdProficiencyZ": sd_z_by_room[team.room_id],
                    "roomHasPriorExposure": room_flags[team.room_id][
                        "priorRoomExposure"
                    ],
                    "roomHasEmptyRawTranscript": room_flags[team.room_id][
                        "emptyRawTranscript"
                    ],
                    "roomHasWholeRecordingTranscriptExcluded": room_flags[
                        team.room_id
                    ]["wholeRecordingTranscriptExcluded"],
                    "roomHasAllSparseReviewedRowsRemoved": room_flags[
                        team.room_id
                    ]["allSparseReviewedRowsRemoved"],
                    "teamMeanProficiencyStandardizationMean": mean_center,
                    "teamMeanProficiencyStandardizationSd": mean_scale,
                    "teamSdProficiencyStandardizationMean": sd_center,
                    "teamSdProficiencyStandardizationSd": sd_scale,
                }
            )
    return rows


def _validate_model_inputs(
    outcome: np.ndarray,
    design: np.ndarray,
    term_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(outcome, dtype=float)
    x = np.asarray(design, dtype=float)
    if y.ndim != 1 or x.ndim != 2 or x.shape[0] != y.size:
        raise ValueError("Outcome and design dimensions do not align")
    if len(term_names) != x.shape[1]:
        raise ValueError("Term-name count does not match design columns")
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Model inputs contain non-finite values")
    if y.size <= x.shape[1]:
        raise ValueError("Model has insufficient residual degrees of freedom")
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Model design is rank deficient")
    return y, x


def _assemble_model_fit(
    *,
    y: np.ndarray,
    x: np.ndarray,
    term_names: Sequence[str],
    covariance: np.ndarray,
    degrees_freedom: int,
    covariance_type: str,
) -> ModelFit:
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    fitted = x @ beta
    residuals = y - fitted
    bread = np.linalg.inv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, bread, x)
    variances = np.diag(covariance)
    if np.any(variances < -1e-10):
        raise ValueError("Model covariance has negative diagonal entries")
    standard_errors = np.sqrt(np.maximum(variances, 0))
    critical = float(stats.t.ppf(0.975, degrees_freedom))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = beta / standard_errors
    p_values = 2 * stats.t.sf(np.abs(t_values), degrees_freedom)
    centered_ss = float(np.sum((y - y.mean()) ** 2))
    residual_ss = float(np.sum(residuals**2))
    r_squared = 1 - residual_ss / centered_ss if centered_ss > 0 else float("nan")
    n, p = x.shape
    adjusted = 1 - (1 - r_squared) * (n - 1) / (n - p)
    return ModelFit(
        term_names=tuple(term_names),
        estimates=beta,
        standard_errors=standard_errors,
        confidence_low=beta - critical * standard_errors,
        confidence_high=beta + critical * standard_errors,
        p_values=p_values,
        covariance=covariance,
        fitted=fitted,
        residuals=residuals,
        leverage=leverage,
        degrees_freedom=degrees_freedom,
        covariance_type=covariance_type,
        r_squared=r_squared,
        adjusted_r_squared=adjusted,
    )


def fit_ols_cluster_cr1(
    outcome: np.ndarray,
    design: np.ndarray,
    term_names: Sequence[str],
    clusters: Sequence[str],
) -> ModelFit:
    """Fit OLS with room-clustered CR1 covariance and t(G-1) inference."""

    y, x = _validate_model_inputs(outcome, design, term_names)
    cluster_array = np.asarray(clusters)
    if cluster_array.shape != (y.size,):
        raise ValueError("Cluster labels do not align with observations")
    unique_clusters = np.unique(cluster_array)
    cluster_count = unique_clusters.size
    if cluster_count <= 1:
        raise ValueError("Cluster covariance needs at least two clusters")
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    residuals = y - x @ beta
    bread = np.linalg.inv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for cluster in unique_clusters:
        mask = cluster_array == cluster
        score = x[mask].T @ residuals[mask]
        meat += np.outer(score, score)
    n, p = x.shape
    # The correction counts the design columns supplied here. Participant
    # callers supply post-within slopes; their absorbed room intercepts are
    # nested exactly within the room clusters and are not counted again. Task
    # models supply their complete design. Wild-cluster and within-room
    # permutation inference provide small-sample checks for primary models.
    correction = (cluster_count / (cluster_count - 1)) * (
        (n - 1) / (n - p)
    )
    covariance = correction * bread @ meat @ bread
    return _assemble_model_fit(
        y=y,
        x=x,
        term_names=term_names,
        covariance=covariance,
        degrees_freedom=cluster_count - 1,
        covariance_type="room_cluster_CR1",
    )


def fit_ols_hc3(
    outcome: np.ndarray,
    design: np.ndarray,
    term_names: Sequence[str],
) -> ModelFit:
    """Fit OLS with MacKinnon-White HC3 covariance."""

    y, x = _validate_model_inputs(outcome, design, term_names)
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    residuals = y - x @ beta
    bread = np.linalg.inv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, bread, x)
    if np.any(leverage >= 1):
        raise ValueError("HC3 covariance is undefined for leverage >= 1")
    adjusted = residuals / (1 - leverage)
    meat = x.T @ (x * adjusted[:, np.newaxis] ** 2)
    covariance = bread @ meat @ bread
    return _assemble_model_fit(
        y=y,
        x=x,
        term_names=term_names,
        covariance=covariance,
        degrees_freedom=y.size - x.shape[1],
        covariance_type="HC3",
    )


def within_room_design(
    rows: Sequence[dict[str, object]],
    *,
    outcome_field: str,
    predictor_fields: Sequence[str],
    predictor_scales: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    if predictor_scales is None:
        predictor_scales = [1.0] * len(predictor_fields)
    if len(predictor_scales) != len(predictor_fields):
        raise ValueError("Predictor scale count does not match predictor fields")
    complete = [
        row
        for row in rows
        if row.get(outcome_field) is not None
        and all(row.get(field) is not None for field in predictor_fields)
    ]
    by_room: dict[str, list[dict[str, object]]] = {}
    for row in complete:
        by_room.setdefault(str(row["roomId"]), []).append(row)
    usable_rooms = {room for room, room_rows in by_room.items() if len(room_rows) >= 2}
    used = [row for row in complete if str(row["roomId"]) in usable_rooms]
    means: dict[str, tuple[float, list[float]]] = {}
    for room in usable_rooms:
        room_rows = by_room[room]
        means[room] = (
            float(np.mean([float(row[outcome_field]) for row in room_rows])),
            [
                float(np.mean([float(row[field]) for row in room_rows]))
                for field in predictor_fields
            ],
        )
    outcome: list[float] = []
    design: list[list[float]] = []
    clusters: list[str] = []
    for row in used:
        room = str(row["roomId"])
        outcome_mean, predictor_means = means[room]
        outcome.append(float(row[outcome_field]) - outcome_mean)
        design.append(
            [
                (float(row[field]) - mean) / scale
                for field, mean, scale in zip(
                    predictor_fields, predictor_means, predictor_scales
                )
            ]
        )
        clusters.append(room)
    return (
        np.asarray(outcome, dtype=float),
        np.asarray(design, dtype=float),
        np.asarray(clusters),
        used,
    )


def _cluster_standard_error_for_term(
    y: np.ndarray,
    x: np.ndarray,
    cluster_indices: np.ndarray,
    cluster_masks: Sequence[np.ndarray],
    term_index: int,
) -> tuple[np.ndarray, float]:
    """Return OLS estimates and one CR1 standard error for fixed X."""

    del cluster_indices  # Masks carry the same information after setup.
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residuals = y - x @ beta
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for mask in cluster_masks:
        score = x[mask].T @ residuals[mask]
        meat += np.outer(score, score)
    cluster_count = len(cluster_masks)
    n, p = x.shape
    correction = (cluster_count / (cluster_count - 1)) * (
        (n - 1) / (n - p)
    )
    covariance = correction * bread @ meat @ bread
    variance = float(covariance[term_index, term_index])
    return beta, math.sqrt(max(variance, 0))


def wild_cluster_bootstrap(
    outcome: np.ndarray,
    design: np.ndarray,
    clusters: Sequence[str],
    *,
    term_index: int,
    repetitions: int,
    seed: int,
) -> WildBootstrapResult:
    """Rademacher wild-cluster bootstrap-t CI and null p-value.

    The p-value uses residuals from the model restricted to a zero coefficient
    on ``term_index``.  The percentile-t interval uses unrestricted residuals.
    Complete rooms receive one shared multiplier in every draw.
    """

    if repetitions <= 0:
        raise ValueError("Wild-bootstrap repetitions must be positive")
    y = np.asarray(outcome, dtype=float)
    x = np.asarray(design, dtype=float)
    cluster_array = np.asarray(clusters)
    if cluster_array.shape != (y.size,):
        raise ValueError("Cluster labels do not align with wild-bootstrap data")
    unique_clusters, cluster_indices = np.unique(
        cluster_array, return_inverse=True
    )
    if unique_clusters.size <= 1:
        raise ValueError("Wild bootstrap needs at least two clusters")
    cluster_masks = [cluster_indices == index for index in range(unique_clusters.size)]
    observed = fit_ols_cluster_cr1(
        y,
        x,
        [f"term{index}" for index in range(x.shape[1])],
        cluster_array,
    )
    observed_beta = float(observed.estimates[term_index])
    observed_se = float(observed.standard_errors[term_index])
    if observed_se <= 0:
        raise ValueError("Observed cluster standard error is zero")
    observed_t = observed_beta / observed_se

    restricted_x = np.delete(x, term_index, axis=1)
    if restricted_x.shape[1] == 0:
        restricted_fitted = np.zeros_like(y)
    else:
        if np.linalg.matrix_rank(restricted_x) != restricted_x.shape[1]:
            raise ValueError("Restricted wild-bootstrap design is rank deficient")
        restricted_beta = np.linalg.solve(
            restricted_x.T @ restricted_x, restricted_x.T @ y
        )
        restricted_fitted = restricted_x @ restricted_beta
    restricted_residuals = y - restricted_fitted
    unrestricted_fitted = observed.fitted
    unrestricted_residuals = observed.residuals

    rng = np.random.default_rng(seed)
    null_t_values: list[float] = []
    centered_t_values: list[float] = []
    maximum_attempts = repetitions * 2
    attempts = 0
    while len(null_t_values) < repetitions and attempts < maximum_attempts:
        attempts += 1
        weights = rng.choice((-1.0, 1.0), size=unique_clusters.size)
        observation_weights = weights[cluster_indices]

        null_y = restricted_fitted + restricted_residuals * observation_weights
        null_beta, null_se = _cluster_standard_error_for_term(
            null_y, x, cluster_indices, cluster_masks, term_index
        )
        centered_y = unrestricted_fitted + unrestricted_residuals * observation_weights
        centered_beta, centered_se = _cluster_standard_error_for_term(
            centered_y, x, cluster_indices, cluster_masks, term_index
        )
        if null_se <= 0 or centered_se <= 0:
            continue
        null_t_values.append(float(null_beta[term_index] / null_se))
        centered_t_values.append(
            float((centered_beta[term_index] - observed_beta) / centered_se)
        )
    if len(null_t_values) != repetitions:
        raise RuntimeError(
            f"Only {len(null_t_values)} valid wild-bootstrap draws after "
            f"{attempts} attempts"
        )
    null_array = np.asarray(null_t_values)
    centered_array = np.asarray(centered_t_values)
    p_value = (1 + int(np.sum(np.abs(null_array) >= abs(observed_t)))) / (
        repetitions + 1
    )
    lower_quantile, upper_quantile = np.quantile(centered_array, [0.025, 0.975])
    return WildBootstrapResult(
        confidence_low=float(observed_beta - upper_quantile * observed_se),
        confidence_high=float(observed_beta - lower_quantile * observed_se),
        p_value=float(p_value),
        valid_draws=repetitions,
    )


def within_room_permutation_p_value(
    outcome: np.ndarray,
    predictor: np.ndarray,
    clusters: Sequence[str],
    *,
    repetitions: int,
    seed: int,
) -> float:
    """Two-sided Monte Carlo p-value from shuffling a predictor within rooms."""

    y = np.asarray(outcome, dtype=float)
    x = np.asarray(predictor, dtype=float)
    cluster_array = np.asarray(clusters)
    if y.shape != x.shape or y.shape != cluster_array.shape:
        raise ValueError("Permutation inputs do not align")
    denominator = float(x @ x)
    if denominator <= 0:
        raise ValueError("Cannot permute a constant predictor")
    observed = float(x @ y / denominator)
    indices = [
        np.flatnonzero(cluster_array == room) for room in np.unique(cluster_array)
    ]
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(repetitions):
        shuffled = x.copy()
        for room_indices in indices:
            shuffled[room_indices] = rng.permutation(shuffled[room_indices])
        shuffled_denominator = float(shuffled @ shuffled)
        estimate = float(shuffled @ y / shuffled_denominator)
        exceedances += abs(estimate) >= abs(observed) - 1e-15
    return float((exceedances + 1) / (repetitions + 1))


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values in original input order."""

    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("BH p-values must be a finite one-dimensional vector")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("BH p-values must lie in [0, 1]")
    order = np.argsort(values)
    ranked = values[order]
    adjusted_ranked = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(adjusted_ranked, 1)
    return [float(value) for value in adjusted]


def correlation_statistic(
    x: np.ndarray, y: np.ndarray, method: str
) -> tuple[float, float]:
    if method == "Pearson":
        result = stats.pearsonr(x, y)
        return float(result[0]), float(result[1])
    if method == "Spearman":
        result = stats.spearmanr(x, y)
        return float(result.correlation), float(result.pvalue)
    raise ValueError(f"Unknown correlation method: {method}")


def clustered_correlation(
    rows: Sequence[dict[str, object]],
    *,
    predictor_field: str,
    outcome_field: str,
    method: str,
    repetitions: int,
    seed: int,
) -> dict[str, object]:
    complete = [
        row
        for row in rows
        if row.get(predictor_field) is not None and row.get(outcome_field) is not None
    ]
    if len(complete) < 4:
        raise ValueError("Correlation sample has fewer than four observations")
    x = np.asarray([float(row[predictor_field]) for row in complete])
    y = np.asarray([float(row[outcome_field]) for row in complete])
    rooms = np.asarray([str(row["roomId"]) for row in complete])
    estimate, iid_p_value = correlation_statistic(x, y, method)

    unique_rooms = np.unique(rooms)
    room_indices = [np.flatnonzero(rooms == room) for room in unique_rooms]
    rng = np.random.default_rng(seed)
    bootstrap: list[float] = []
    attempts = 0
    maximum_attempts = repetitions * 2
    while len(bootstrap) < repetitions and attempts < maximum_attempts:
        attempts += 1
        sampled_rooms = rng.integers(0, len(room_indices), size=len(room_indices))
        indices = np.concatenate([room_indices[index] for index in sampled_rooms])
        if np.ptp(x[indices]) == 0 or np.ptp(y[indices]) == 0:
            continue
        value, _ = correlation_statistic(x[indices], y[indices], method)
        if math.isfinite(value):
            bootstrap.append(value)
    if len(bootstrap) != repetitions:
        raise RuntimeError(
            f"Only {len(bootstrap)} valid clustered correlation bootstraps"
        )
    confidence_low, confidence_high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "nObservations": len(complete),
        "nRooms": len(unique_rooms),
        "estimate": estimate,
        "iidAsymptoticPValueDescriptiveOnly": iid_p_value,
        "roomBootstrapConfidenceLow": float(confidence_low),
        "roomBootstrapConfidenceHigh": float(confidence_high),
        "bootstrapDraws": repetitions,
    }


def add_model_output(
    output: list[dict[str, object]],
    *,
    question: str,
    model_name: str,
    sample: str,
    outcome_name: str,
    fit: ModelFit,
    n_observations: int,
    n_rooms: int,
    target_term: str,
    effect_scale: str,
    wild: WildBootstrapResult | None = None,
    permutation_p_value: float | None = None,
    notes: str = "",
) -> None:
    for index, term in enumerate(fit.term_names):
        is_target = term == target_term
        output.append(
            {
                "question": question,
                "model": model_name,
                "sample": sample,
                "outcome": outcome_name,
                "term": term,
                "targetTerm": is_target,
                "effectScale": effect_scale if is_target else "",
                "estimate": float(fit.estimates[index]),
                "standardError": float(fit.standard_errors[index]),
                "confidenceLow": float(fit.confidence_low[index]),
                "confidenceHigh": float(fit.confidence_high[index]),
                "pValue": float(fit.p_values[index]),
                "covarianceType": fit.covariance_type,
                "degreesFreedom": fit.degrees_freedom,
                "nObservations": n_observations,
                "nRooms": n_rooms,
                "rSquared": fit.r_squared,
                "adjustedRSquared": fit.adjusted_r_squared,
                "wildClusterConfidenceLow": (
                    wild.confidence_low if is_target and wild else None
                ),
                "wildClusterConfidenceHigh": (
                    wild.confidence_high if is_target and wild else None
                ),
                "wildClusterPValue": wild.p_value if is_target and wild else None,
                "wildClusterDraws": wild.valid_draws if is_target and wild else None,
                "withinRoomPermutationPValue": (
                    permutation_p_value if is_target else None
                ),
                "bhAdjustedPValue": None,
                "bhAdjustmentBasis": None,
                "notes": notes,
            }
        )


def fit_within_room_model(
    rows: Sequence[dict[str, object]],
    *,
    question: str,
    model_name: str,
    sample: str,
    outcome_field: str,
    outcome_name: str,
    predictor_fields: Sequence[str],
    term_names: Sequence[str],
    predictor_scales: Sequence[float],
    target_term: str,
    effect_scale: str,
    repetitions: int,
    seed: int,
    output: list[dict[str, object]],
    permutation: bool = False,
    resample: bool = True,
    notes: str = "",
) -> tuple[ModelFit, list[dict[str, object]]]:
    y, x, clusters, used = within_room_design(
        rows,
        outcome_field=outcome_field,
        predictor_fields=predictor_fields,
        predictor_scales=predictor_scales,
    )
    fit = fit_ols_cluster_cr1(y, x, term_names, clusters)
    target_index = term_names.index(target_term)
    wild = (
        wild_cluster_bootstrap(
            y,
            x,
            clusters,
            term_index=target_index,
            repetitions=repetitions,
            seed=seed,
        )
        if resample
        else None
    )
    permutation_p_value = None
    if permutation:
        if x.shape[1] != 1:
            raise ValueError("Within-room permutation currently needs one predictor")
        permutation_p_value = within_room_permutation_p_value(
            y,
            x[:, 0],
            clusters,
            repetitions=repetitions,
            seed=seed + 1,
        )
    add_model_output(
        output,
        question=question,
        model_name=model_name,
        sample=sample,
        outcome_name=outcome_name,
        fit=fit,
        n_observations=len(y),
        n_rooms=len(np.unique(clusters)),
        target_term=target_term,
        effect_scale=effect_scale,
        wild=wild,
        permutation_p_value=permutation_p_value,
        notes=notes,
    )
    return fit, used


def derived_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def target_model_row(
    rows: Sequence[dict[str, object]], model_name: str
) -> dict[str, object]:
    matches = [
        row
        for row in rows
        if row["model"] == model_name and bool(row["targetTerm"])
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one target coefficient for {model_name}")
    return matches[0]


def analyze_proficiency(
    participant_rows: Sequence[dict[str, object]],
    *,
    repetitions: int,
    seed: int,
    model_output: list[dict[str, object]],
) -> None:
    primary_notes = (
        "Room effects are absorbed by demeaning. Shares are ratios of summed "
        "grid-4/5 speaker-seconds and are undefined in two all-zero rooms."
    )
    fit_within_room_model(
        participant_rows,
        question="proficiency_vs_speaking",
        model_name="proficiency_primary_main_task_share",
        sample="all participants in rooms with positive main-task speaker-seconds",
        outcome_field="mainTaskSpeakingShare",
        outcome_name="main-task speaking share",
        predictor_fields=["proficiencyScore"],
        term_names=["proficiencyPer10Points"],
        predictor_scales=[10.0],
        target_term="proficiencyPer10Points",
        effect_scale="speaking-share units per 10 proficiency points",
        repetitions=repetitions,
        seed=derived_seed(seed, "proficiency_primary_share"),
        output=model_output,
        permutation=True,
        notes=primary_notes,
    )

    secondary_specs = [
        (
            "proficiency_secondary_raw_seconds",
            "mainTaskSpeakingDurationSeconds",
            "main-task speaker-seconds",
            "speaker-seconds per 10 proficiency points",
        ),
        (
            "proficiency_secondary_log1p_seconds",
            "mainTaskLog1pSpeakingDuration",
            "log1p main-task speaker-seconds",
            "log1p speaker-seconds per 10 proficiency points",
        ),
        (
            "proficiency_secondary_any_speech",
            "mainTaskAnyRetainedSpeech",
            "any retained main-task speech",
            "linear-probability units per 10 proficiency points",
        ),
        (
            "proficiency_sensitivity_all_task_share_including_practice",
            "allTaskSpeakingShare",
            "all-task speaking share including grid 6 practice",
            "speaking-share units per 10 proficiency points",
        ),
    ]
    for model_name, outcome_field, outcome_name, effect_scale in secondary_specs:
        fit_within_room_model(
            participant_rows,
            question="proficiency_vs_speaking",
            model_name=model_name,
            sample="all participants with defined outcome",
            outcome_field=outcome_field,
            outcome_name=outcome_name,
            predictor_fields=["proficiencyScore"],
            term_names=["proficiencyPer10Points"],
            predictor_scales=[10.0],
            target_term="proficiencyPer10Points",
            effect_scale=effect_scale,
            repetitions=repetitions,
            seed=derived_seed(seed, model_name),
            output=model_output,
            resample=False,
            notes="Secondary outcome; room effects absorbed by demeaning.",
        )

    repeated_rooms = {
        str(row["roomId"]) for row in participant_rows if row["repeatedScreener"]
    }
    prior_rooms = {
        str(row["roomId"]) for row in participant_rows if row["priorRoomExposure"]
    }
    whole_exclusion_rooms = {
        str(row["roomId"])
        for row in participant_rows
        if row["wholeRecordingTranscriptExcluded"]
    }
    sparse_all_remove_rooms = {
        str(row["roomId"])
        for row in participant_rows
        if row["allSparseReviewedRowsRemoved"]
    }
    sensitivity_specs = [
        (
            "proficiency_sensitivity_both_grid_totals_positive",
            [row for row in participant_rows if row["bothMainGridRoomTotalsPositive"]],
            "requires positive room speech totals in both grids 4 and 5",
        ),
        (
            "proficiency_sensitivity_exclude_repeated_screener_rooms",
            [row for row in participant_rows if row["roomId"] not in repeated_rooms],
            "excludes rooms containing a participant with repeated screening attempts",
        ),
        (
            "proficiency_sensitivity_exclude_prior_exposure_rooms",
            [row for row in participant_rows if row["roomId"] not in prior_rooms],
            "excludes four rooms containing prior invalid-room exposure",
        ),
        (
            "proficiency_sensitivity_exclude_whole_recording_exclusion_rooms",
            [
                row
                for row in participant_rows
                if row["roomId"] not in whole_exclusion_rooms
            ],
            "excludes rooms with a manually excluded whole recording transcript",
        ),
        (
            "proficiency_sensitivity_exclude_sparse_all_remove_rooms",
            [
                row
                for row in participant_rows
                if row["roomId"] not in sparse_all_remove_rooms
            ],
            "excludes rooms where a sparse participant had every reviewed row removed",
        ),
    ]
    for model_name, sample_rows, note in sensitivity_specs:
        fit_within_room_model(
            sample_rows,
            question="proficiency_vs_speaking",
            model_name=model_name,
            sample=note,
            outcome_field="mainTaskSpeakingShare",
            outcome_name="main-task speaking share",
            predictor_fields=["proficiencyScore"],
            term_names=["proficiencyPer10Points"],
            predictor_scales=[10.0],
            target_term="proficiencyPer10Points",
            effect_scale="speaking-share units per 10 proficiency points",
            repetitions=repetitions,
            seed=derived_seed(seed, model_name),
            output=model_output,
            resample=False,
            notes=note,
        )


def analyze_personality(
    participant_rows: Sequence[dict[str, object]],
    *,
    repetitions: int,
    seed: int,
    model_output: list[dict[str, object]],
) -> None:
    primary_model_names: list[str] = []
    duration_model_names: list[str] = []
    for output_field, label, _, _ in TIPI_SCALES:
        slug = output_field.removeprefix("tipi").lower()
        primary_name = f"personality_primary_share_{slug}"
        primary_model_names.append(primary_name)
        fit_within_room_model(
            participant_rows,
            question="personality_vs_speaking",
            model_name=primary_name,
            sample="participants with personality and defined main-task speaking share",
            outcome_field="mainTaskSpeakingShare",
            outcome_name="main-task speaking share",
            predictor_fields=[output_field],
            term_names=[output_field],
            predictor_scales=[1.0],
            target_term=output_field,
            effect_scale=f"speaking-share units per 1-point higher {label}",
            repetitions=repetitions,
            seed=derived_seed(seed, primary_name),
            output=model_output,
            permutation=True,
            notes=(
                "TIPI-compatible score; room effects absorbed. Original "
                "four-player shares are preserved when personality is missing."
            ),
        )

        duration_name = f"personality_secondary_raw_seconds_{slug}"
        duration_model_names.append(duration_name)
        fit_within_room_model(
            participant_rows,
            question="personality_vs_speaking",
            model_name=duration_name,
            sample="participants with personality data",
            outcome_field="mainTaskSpeakingDurationSeconds",
            outcome_name="main-task speaker-seconds",
            predictor_fields=[output_field],
            term_names=[output_field],
            predictor_scales=[1.0],
            target_term=output_field,
            effect_scale=f"speaker-seconds per 1-point higher {label}",
            repetitions=repetitions,
            seed=derived_seed(seed, duration_name),
            output=model_output,
            resample=False,
            notes="Secondary raw-duration outcome; room effects absorbed.",
        )

        complete_team_name = f"personality_sensitivity_complete_teams_{slug}"
        fit_within_room_model(
            [row for row in participant_rows if row["roomHasCompletePersonality"]],
            question="personality_vs_speaking",
            model_name=complete_team_name,
            sample="rooms with all four personality records and defined speaking share",
            outcome_field="mainTaskSpeakingShare",
            outcome_name="main-task speaking share",
            predictor_fields=[output_field],
            term_names=[output_field],
            predictor_scales=[1.0],
            target_term=output_field,
            effect_scale=f"speaking-share units per 1-point higher {label}",
            repetitions=repetitions,
            seed=derived_seed(seed, complete_team_name),
            output=model_output,
            resample=False,
            notes="Complete-four-person personality sensitivity.",
        )

        adjusted_name = f"personality_sensitivity_adjust_proficiency_{slug}"
        fit_within_room_model(
            participant_rows,
            question="personality_vs_speaking",
            model_name=adjusted_name,
            sample="participants with personality and defined main-task speaking share",
            outcome_field="mainTaskSpeakingShare",
            outcome_name="main-task speaking share",
            predictor_fields=[output_field, "proficiencyScore"],
            term_names=[output_field, "proficiencyPer10Points"],
            predictor_scales=[1.0, 10.0],
            target_term=output_field,
            effect_scale=f"speaking-share units per 1-point higher {label}",
            repetitions=repetitions,
            seed=derived_seed(seed, adjusted_name),
            output=model_output,
            resample=False,
            notes="Within-room model additionally adjusts individual proficiency.",
        )

    # Family-wise interpretation uses the five prespecified primary traits.
    primary_p = [
        float(target_model_row(model_output, name)["wildClusterPValue"])
        for name in primary_model_names
    ]
    for name, adjusted in zip(primary_model_names, benjamini_hochberg(primary_p)):
        row = target_model_row(model_output, name)
        row["bhAdjustedPValue"] = adjusted
        row["bhAdjustmentBasis"] = "wildClusterPValue"
    duration_p = [
        float(target_model_row(model_output, name)["pValue"])
        for name in duration_model_names
    ]
    for name, adjusted in zip(duration_model_names, benjamini_hochberg(duration_p)):
        row = target_model_row(model_output, name)
        row["bhAdjustedPValue"] = adjusted
        row["bhAdjustmentBasis"] = "roomClusterCR1PValue"


def fit_task_model(
    rows: Sequence[dict[str, object]],
    *,
    question: str,
    model_name: str,
    sample: str,
    outcome_field: str,
    outcome_name: str,
    predictor_fields: Sequence[str],
    term_names: Sequence[str],
    target_term: str,
    effect_scale: str,
    model_output: list[dict[str, object]],
    repetitions: int,
    seed: int,
    resample: bool = False,
    notes: str = "",
) -> ModelFit:
    complete = [
        row
        for row in rows
        if row.get(outcome_field) is not None
        and all(row.get(field) is not None for field in predictor_fields)
    ]
    y = np.asarray([float(row[outcome_field]) for row in complete])
    x = np.asarray(
        [[1.0, *[float(row[field]) for field in predictor_fields]] for row in complete]
    )
    clusters = np.asarray([str(row["roomId"]) for row in complete])
    all_terms = ["intercept", *term_names]
    fit = fit_ols_cluster_cr1(y, x, all_terms, clusters)
    target_index = all_terms.index(target_term)
    wild = (
        wild_cluster_bootstrap(
            y,
            x,
            clusters,
            term_index=target_index,
            repetitions=repetitions,
            seed=seed,
        )
        if resample
        else None
    )
    add_model_output(
        model_output,
        question=question,
        model_name=model_name,
        sample=sample,
        outcome_name=outcome_name,
        fit=fit,
        n_observations=len(complete),
        n_rooms=len(np.unique(clusters)),
        target_term=target_term,
        effect_scale=effect_scale,
        wild=wild,
        notes=notes,
    )
    return fit


def analyze_performance(
    room_grid_rows: Sequence[dict[str, object]],
    *,
    repetitions: int,
    seed: int,
    model_output: list[dict[str, object]],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    defined = [
        row
        for row in room_grid_rows
        if row["speakingTimeEvenness"] is not None
        and row["speakingTimeEffectiveSpeakerCount"] is not None
    ]
    if len(defined) != sum(
        row["speakingTimeEvenness"] is not None for row in room_grid_rows
    ):
        raise ValueError(
            "Shannon evenness and effective speaker count have different "
            "validity patterns"
        )

    # Add derived fields without changing any source inputs.
    for row in room_grid_rows:
        row["grid5"] = int(row["grid"] == 5)
        row["effectiveSpeakerCountGrid5Interaction"] = (
            float(row["speakingTimeEffectiveSpeakerCount"])
            * int(row["grid"] == 5)
            if row["speakingTimeEffectiveSpeakerCount"] is not None
            else None
        )
        row["evennessGrid5Interaction"] = (
            float(row["evennessPerPoint1"]) * int(row["grid"] == 5)
            if row["evennessPerPoint1"] is not None
            else None
        )

    effective_predictors = [
        "speakingTimeEffectiveSpeakerCount",
        "grid5",
        "secondTask",
        "order5First",
    ]
    fit_task_model(
        defined,
        question="evenness_vs_performance",
        model_name="performance_primary_effective_speaker_count",
        sample="room-grids with defined effective speaker count",
        outcome_field="score",
        outcome_name="task score",
        predictor_fields=effective_predictors,
        term_names=effective_predictors,
        target_term="speakingTimeEffectiveSpeakerCount",
        effect_scale="score points per +1 effective-speaker-count unit",
        model_output=model_output,
        repetitions=repetitions,
        seed=derived_seed(
            seed, "performance_primary_effective_speaker_count"
        ),
        resample=True,
        notes=(
            "Revised exploratory primary metric; room-clustered and controls "
            "grid, task position, and randomized order."
        ),
    )

    effective_sensitivity_specs = [
        (
            "performance_neff_sensitivity_within_grid_standardized_score",
            defined,
            "scoreWithinGridZ",
            effective_predictors,
            effective_predictors,
            "within-grid SD units per +1 effective-speaker-count unit",
            "Outcome standardized using all 29 scores within each grid.",
        ),
        (
            "performance_neff_sensitivity_score_rate",
            defined,
            "scorePer600Seconds",
            effective_predictors,
            effective_predictors,
            (
                "600-second-normalized score points per +1 "
                "effective-speaker-count unit"
            ),
            "Normalizes small task-duration differences.",
        ),
        (
            "performance_neff_sensitivity_team_composition_adjusted",
            defined,
            "score",
            [
                *effective_predictors,
                "teamMeanProficiencyZ",
                "teamSdProficiencyZ",
            ],
            [
                *effective_predictors,
                "teamMeanProficiencyZ",
                "teamSdProficiencyZ",
            ],
            "score points per +1 effective-speaker-count unit",
            "Additionally adjusts team proficiency mean and SD.",
        ),
        (
            "performance_neff_sensitivity_total_speech_adjusted",
            defined,
            "score",
            [*effective_predictors, "log1pRoomSpeakingDurationSeconds"],
            [
                *effective_predictors,
                "log1pRoomSpeakingDurationSeconds",
            ],
            "score points per +1 effective-speaker-count unit",
            (
                "Measurement-specificity sensitivity; total speech is "
                "concurrent and not a primary confounder."
            ),
        ),
        (
            "performance_neff_sensitivity_active_speakers_at_least_2",
            [row for row in defined if int(row["activeSpeakerCount"]) >= 2],
            "score",
            effective_predictors,
            effective_predictors,
            "score points per +1 effective-speaker-count unit",
            "Restricts to at least two active retained-speech recordings.",
        ),
        (
            "performance_neff_sensitivity_active_speakers_at_least_3",
            [row for row in defined if int(row["activeSpeakerCount"]) >= 3],
            "score",
            effective_predictors,
            effective_predictors,
            "score points per +1 effective-speaker-count unit",
            "Restricts to at least three active retained-speech recordings.",
        ),
        (
            "performance_neff_sensitivity_exclude_prior_exposure_rooms",
            [row for row in defined if not row["roomHasPriorExposure"]],
            "score",
            effective_predictors,
            effective_predictors,
            "score points per +1 effective-speaker-count unit",
            "Excludes rooms containing prior invalid-room exposure.",
        ),
        (
            (
                "performance_neff_sensitivity_"
                "exclude_whole_recording_exclusion_rooms"
            ),
            [
                row
                for row in defined
                if not row["roomHasWholeRecordingTranscriptExcluded"]
            ],
            "score",
            effective_predictors,
            effective_predictors,
            "score points per +1 effective-speaker-count unit",
            (
                "Excludes rooms with a manually excluded whole recording "
                "transcript."
            ),
        ),
        (
            "performance_neff_sensitivity_exclude_sparse_all_remove_rooms",
            [
                row
                for row in defined
                if not row["roomHasAllSparseReviewedRowsRemoved"]
            ],
            "score",
            effective_predictors,
            effective_predictors,
            "score points per +1 effective-speaker-count unit",
            (
                "Excludes rooms where a sparse participant had every "
                "reviewed row removed."
            ),
        ),
        (
            "performance_neff_sensitivity_grid_interaction",
            defined,
            "score",
            [
                *effective_predictors,
                "effectiveSpeakerCountGrid5Interaction",
            ],
            [
                *effective_predictors,
                "effectiveSpeakerCountGrid5Interaction",
            ],
            "grid-4 score points per +1 effective-speaker-count unit",
            (
                "Adds an effective-speaker-count-by-grid interaction; "
                "target is the grid-4 slope."
            ),
        ),
    ]
    for (
        model_name,
        sample_rows,
        outcome_field,
        predictor_fields,
        term_names,
        effect_scale,
        note,
    ) in effective_sensitivity_specs:
        fit_task_model(
            sample_rows,
            question="evenness_vs_performance",
            model_name=model_name,
            sample=note,
            outcome_field=outcome_field,
            outcome_name=outcome_field,
            predictor_fields=predictor_fields,
            term_names=term_names,
            target_term="speakingTimeEffectiveSpeakerCount",
            effect_scale=effect_scale,
            model_output=model_output,
            repetitions=repetitions,
            seed=derived_seed(seed, model_name),
            notes=note,
        )

    # Retain the complete normalized-Shannon analysis with its original names
    # and seed labels so earlier numeric results remain directly comparable.
    primary_predictors = [
        "evennessPerPoint1",
        "grid5",
        "secondTask",
        "order5First",
    ]

    fit_task_model(
        defined,
        question="evenness_vs_performance",
        model_name="performance_primary_task_level",
        sample="room-grids with defined evenness",
        outcome_field="score",
        outcome_name="task score",
        predictor_fields=primary_predictors,
        term_names=[
            "evennessPerPoint1",
            "grid5",
            "secondTask",
            "order5First",
        ],
        target_term="evennessPerPoint1",
        effect_scale="score points per 0.10 higher speaking-time evenness",
        model_output=model_output,
        repetitions=repetitions,
        seed=derived_seed(seed, "performance_primary"),
        resample=True,
        notes="Room-clustered; controls grid, task position, and randomized order.",
    )

    sensitivity_specs = [
        (
            "performance_sensitivity_within_grid_standardized_score",
            defined,
            "scoreWithinGridZ",
            primary_predictors,
            ["evennessPerPoint1", "grid5", "secondTask", "order5First"],
            "within-grid SD units per 0.10 higher evenness",
            "Outcome standardized using all 29 scores within each grid.",
        ),
        (
            "performance_sensitivity_score_rate",
            defined,
            "scorePer600Seconds",
            primary_predictors,
            ["evennessPerPoint1", "grid5", "secondTask", "order5First"],
            "600-second-normalized score points per 0.10 higher evenness",
            "Normalizes small task-duration differences.",
        ),
        (
            "performance_sensitivity_team_composition_adjusted",
            defined,
            "score",
            [
                *primary_predictors,
                "teamMeanProficiencyZ",
                "teamSdProficiencyZ",
            ],
            [
                "evennessPerPoint1",
                "grid5",
                "secondTask",
                "order5First",
                "teamMeanProficiencyZ",
                "teamSdProficiencyZ",
            ],
            "score points per 0.10 higher evenness",
            "Additionally adjusts team proficiency mean and SD.",
        ),
        (
            "performance_sensitivity_total_speech_adjusted",
            defined,
            "score",
            [*primary_predictors, "log1pRoomSpeakingDurationSeconds"],
            [
                "evennessPerPoint1",
                "grid5",
                "secondTask",
                "order5First",
                "log1pRoomSpeakingDurationSeconds",
            ],
            "score points per 0.10 higher evenness",
            "Measurement-specificity sensitivity; total speech is concurrent and not a primary confounder.",
        ),
        (
            "performance_sensitivity_active_speakers_at_least_2",
            [row for row in defined if int(row["activeSpeakerCount"]) >= 2],
            "score",
            primary_predictors,
            ["evennessPerPoint1", "grid5", "secondTask", "order5First"],
            "score points per 0.10 higher evenness",
            "Restricts to at least two active retained-speech recordings.",
        ),
        (
            "performance_sensitivity_active_speakers_at_least_3",
            [row for row in defined if int(row["activeSpeakerCount"]) >= 3],
            "score",
            primary_predictors,
            ["evennessPerPoint1", "grid5", "secondTask", "order5First"],
            "score points per 0.10 higher evenness",
            "Restricts to at least three active retained-speech recordings.",
        ),
        (
            "performance_sensitivity_exclude_prior_exposure_rooms",
            [row for row in defined if not row["roomHasPriorExposure"]],
            "score",
            primary_predictors,
            ["evennessPerPoint1", "grid5", "secondTask", "order5First"],
            "score points per 0.10 higher evenness",
            "Excludes rooms containing prior invalid-room exposure.",
        ),
        (
            "performance_sensitivity_exclude_whole_recording_exclusion_rooms",
            [
                row
                for row in defined
                if not row["roomHasWholeRecordingTranscriptExcluded"]
            ],
            "score",
            primary_predictors,
            ["evennessPerPoint1", "grid5", "secondTask", "order5First"],
            "score points per 0.10 higher evenness",
            "Excludes rooms with a manually excluded whole recording transcript.",
        ),
        (
            "performance_sensitivity_exclude_sparse_all_remove_rooms",
            [
                row
                for row in defined
                if not row["roomHasAllSparseReviewedRowsRemoved"]
            ],
            "score",
            primary_predictors,
            ["evennessPerPoint1", "grid5", "secondTask", "order5First"],
            "score points per 0.10 higher evenness",
            "Excludes rooms where a sparse participant had every reviewed row removed.",
        ),
        (
            "performance_sensitivity_grid_interaction",
            defined,
            "score",
            [*primary_predictors, "evennessGrid5Interaction"],
            [
                "evennessPerPoint1",
                "grid5",
                "secondTask",
                "order5First",
                "evennessGrid5Interaction",
            ],
            "grid-4 score points per 0.10 higher evenness",
            "Adds an evenness-by-grid interaction; target is the grid-4 slope.",
        ),
    ]
    for (
        model_name,
        sample_rows,
        outcome_field,
        predictor_fields,
        term_names,
        effect_scale,
        note,
    ) in sensitivity_specs:
        fit_task_model(
            sample_rows,
            question="evenness_vs_performance",
            model_name=model_name,
            sample=note,
            outcome_field=outcome_field,
            outcome_name=outcome_field,
            predictor_fields=predictor_fields,
            term_names=term_names,
            target_term="evennessPerPoint1",
            effect_scale=effect_scale,
            model_output=model_output,
            repetitions=repetitions,
            seed=derived_seed(seed, model_name),
            notes=note,
        )

    # Complete-pair within-room change removes all stable room attributes.
    by_room: dict[str, dict[int, dict[str, object]]] = {}
    for row in defined:
        by_room.setdefault(str(row["roomId"]), {})[int(row["grid"])] = row
    paired_rows: list[dict[str, object]] = []
    for room_id, grid_rows in sorted(by_room.items()):
        if set(grid_rows) != set(MAIN_GRIDS):
            continue
        grid4, grid5 = grid_rows[4], grid_rows[5]
        paired_rows.append(
            {
                "roomId": room_id,
                "score5Minus4": float(grid5["score"]) - float(grid4["score"]),
                "evenness5Minus4PerPoint1": (
                    float(grid5["speakingTimeEvenness"])
                    - float(grid4["speakingTimeEvenness"])
                )
                / 0.1,
                "effectiveSpeakerCount5Minus4": (
                    float(grid5["speakingTimeEffectiveSpeakerCount"])
                    - float(grid4["speakingTimeEffectiveSpeakerCount"])
                ),
                "order5First": int(grid4["order5First"]),
            }
        )
    pair_y = np.asarray([float(row["score5Minus4"]) for row in paired_rows])
    pair_x = np.asarray(
        [
            [
                1.0,
                float(row["evenness5Minus4PerPoint1"]),
                float(row["order5First"]),
            ]
            for row in paired_rows
        ]
    )
    pair_fit = fit_ols_hc3(
        pair_y,
        pair_x,
        ["intercept", "evennessDifferencePerPoint1", "order5First"],
    )
    add_model_output(
        model_output,
        question="evenness_vs_performance",
        model_name="performance_sensitivity_within_room_difference",
        sample="rooms with defined evenness for both grids 4 and 5",
        outcome_name="grid-5 minus grid-4 score",
        fit=pair_fit,
        n_observations=len(paired_rows),
        n_rooms=len(paired_rows),
        target_term="evennessDifferencePerPoint1",
        effect_scale="score-difference points per 0.10 evenness difference",
        notes="HC3 model of paired differences adjusted for randomized order.",
    )

    effective_pair_x = np.asarray(
        [
            [
                1.0,
                float(row["effectiveSpeakerCount5Minus4"]),
                float(row["order5First"]),
            ]
            for row in paired_rows
        ]
    )
    effective_pair_fit = fit_ols_hc3(
        pair_y,
        effective_pair_x,
        [
            "intercept",
            "effectiveSpeakerCountDifference",
            "order5First",
        ],
    )
    add_model_output(
        model_output,
        question="evenness_vs_performance",
        model_name="performance_neff_sensitivity_within_room_difference",
        sample="rooms with defined effective speaker count in both main grids",
        outcome_name="grid-5 minus grid-4 score",
        fit=effective_pair_fit,
        n_observations=len(paired_rows),
        n_rooms=len(paired_rows),
        target_term="effectiveSpeakerCountDifference",
        effect_scale=(
            "score-difference points per +1 effective-speaker-count difference"
        ),
        notes="HC3 model of paired differences adjusted for randomized order.",
    )

    # Leave-one-room-out ranges for both task-level metric coefficients.
    loo_rows: list[dict[str, object]] = []
    effective_loo_rows: list[dict[str, object]] = []
    for excluded_room in sorted({str(row["roomId"]) for row in defined}):
        sample_rows = [row for row in defined if row["roomId"] != excluded_room]
        y = np.asarray([float(row["score"]) for row in sample_rows])
        x = np.asarray(
            [
                [1.0, *[float(row[field]) for field in primary_predictors]]
                for row in sample_rows
            ]
        )
        clusters = [str(row["roomId"]) for row in sample_rows]
        fit = fit_ols_cluster_cr1(
            y,
            x,
            [
                "intercept",
                "evennessPerPoint1",
                "grid5",
                "secondTask",
                "order5First",
            ],
            clusters,
        )
        loo_rows.append(
            {
                "excludedRoomId": excluded_room,
                "nObservations": len(sample_rows),
                "nRooms": len(set(clusters)),
                "estimatePerPoint1Evenness": float(fit.estimates[1]),
                "confidenceLow": float(fit.confidence_low[1]),
                "confidenceHigh": float(fit.confidence_high[1]),
                "pValue": float(fit.p_values[1]),
            }
        )
        effective_x = np.asarray(
            [
                [
                    1.0,
                    *[
                        float(row[field])
                        for field in effective_predictors
                    ],
                ]
                for row in sample_rows
            ]
        )
        effective_fit = fit_ols_cluster_cr1(
            y,
            effective_x,
            [
                "intercept",
                "speakingTimeEffectiveSpeakerCount",
                "grid5",
                "secondTask",
                "order5First",
            ],
            clusters,
        )
        effective_loo_rows.append(
            {
                "excludedRoomId": excluded_room,
                "nObservations": len(sample_rows),
                "nRooms": len(set(clusters)),
                "estimatePerEffectiveSpeaker": float(
                    effective_fit.estimates[1]
                ),
                "confidenceLow": float(effective_fit.confidence_low[1]),
                "confidenceHigh": float(effective_fit.confidence_high[1]),
                "pValue": float(effective_fit.p_values[1]),
            }
        )
    return paired_rows, loo_rows, effective_loo_rows


def append_correlation(
    output: list[dict[str, object]],
    rows: Sequence[dict[str, object]],
    *,
    question: str,
    analysis_name: str,
    sample: str,
    predictor_field: str,
    predictor_label: str,
    outcome_field: str,
    outcome_label: str,
    method: str,
    repetitions: int,
    seed: int,
    notes: str,
) -> None:
    result = clustered_correlation(
        rows,
        predictor_field=predictor_field,
        outcome_field=outcome_field,
        method=method,
        repetitions=repetitions,
        seed=seed,
    )
    output.append(
        {
            "question": question,
            "analysis": analysis_name,
            "sample": sample,
            "predictor": predictor_label,
            "outcome": outcome_label,
            "method": method,
            **result,
            "bhAdjustedIidPValueDescriptiveOnly": None,
            "notes": notes,
        }
    )


def build_correlations(
    *,
    participant_rows: Sequence[dict[str, object]],
    room_grid_rows: Sequence[dict[str, object]],
    paired_rows: Sequence[dict[str, object]],
    repetitions: int,
    seed: int,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for outcome_field, outcome_label in [
        ("mainTaskSpeakingShare", "main-task speaking share"),
        ("mainTaskSpeakingDurationSeconds", "main-task speaker-seconds"),
    ]:
        for method in ("Pearson", "Spearman"):
            name = f"proficiency_{outcome_field}_{method.lower()}"
            append_correlation(
                output,
                participant_rows,
                question="proficiency_vs_speaking",
                analysis_name=name,
                sample="participant-level aggregation over grids 4 and 5",
                predictor_field="proficiencyScore",
                predictor_label="individual screening proficiency score",
                outcome_field=outcome_field,
                outcome_label=outcome_label,
                method=method,
                repetitions=repetitions,
                seed=derived_seed(seed, name),
                notes=(
                    "Marginal descriptive correlation. IID p-value ignores "
                    "four-person room clustering; use the bootstrap interval "
                    "and room-fixed-effect model for inference."
                ),
            )

    personality_correlation_groups: dict[tuple[str, str], list[int]] = {}
    for trait_field, label, _, _ in TIPI_SCALES:
        for outcome_field, outcome_label in [
            ("mainTaskSpeakingShare", "main-task speaking share"),
            ("mainTaskSpeakingDurationSeconds", "main-task speaker-seconds"),
        ]:
            name = f"personality_{outcome_field}_{trait_field}"
            append_correlation(
                output,
                participant_rows,
                question="personality_vs_speaking",
                analysis_name=name,
                sample="participants with TIPI-compatible score and speaking outcome",
                predictor_field=trait_field,
                predictor_label=label,
                outcome_field=outcome_field,
                outcome_label=outcome_label,
                method="Spearman",
                repetitions=repetitions,
                seed=derived_seed(seed, name),
                notes=(
                    "Marginal rank correlation; IID p-value is descriptive "
                    "because participants share rooms."
                ),
            )
            personality_correlation_groups.setdefault(
                (outcome_field, "Spearman"), []
            ).append(len(output) - 1)
    for indices in personality_correlation_groups.values():
        adjusted = benjamini_hochberg(
            [
                float(output[index]["iidAsymptoticPValueDescriptiveOnly"])
                for index in indices
            ]
        )
        for index, adjusted_value in zip(indices, adjusted):
            output[index]["bhAdjustedIidPValueDescriptiveOnly"] = adjusted_value

    defined = [row for row in room_grid_rows if row["speakingTimeEvenness"] is not None]
    performance_samples = [
        ("pooled", defined, "all defined grid-4/5 room-grids"),
        ("grid4", [row for row in defined if row["grid"] == 4], "grid 4"),
        ("grid5", [row for row in defined if row["grid"] == 5], "grid 5"),
    ]
    for sample_name, sample_rows, sample_label in performance_samples:
        for method in ("Pearson", "Spearman"):
            name = f"performance_{sample_name}_{method.lower()}"
            append_correlation(
                output,
                sample_rows,
                question="evenness_vs_performance",
                analysis_name=name,
                sample=sample_label,
                predictor_field="speakingTimeEvenness",
                predictor_label="speaking-time evenness",
                outcome_field="score",
                outcome_label="task score",
                method=method,
                repetitions=repetitions,
                seed=derived_seed(seed, name),
                notes=(
                    "Unadjusted descriptive correlation; pooled analysis "
                    "does not control the grid score difference."
                ),
            )
            effective_name = (
                f"performance_neff_{sample_name}_{method.lower()}"
            )
            append_correlation(
                output,
                sample_rows,
                question="evenness_vs_performance",
                analysis_name=effective_name,
                sample=sample_label,
                predictor_field="speakingTimeEffectiveSpeakerCount",
                predictor_label="effective speaker count",
                outcome_field="score",
                outcome_label="task score",
                method=method,
                repetitions=repetitions,
                seed=derived_seed(seed, effective_name),
                notes=(
                    "Revised primary balance metric; unadjusted descriptive "
                    "correlation. Pooled analysis does not control the grid "
                    "score difference."
                ),
            )
    for method in ("Pearson", "Spearman"):
        name = f"performance_within_room_difference_{method.lower()}"
        append_correlation(
            output,
            paired_rows,
            question="evenness_vs_performance",
            analysis_name=name,
            sample="rooms with defined evenness in both grids",
            predictor_field="evenness5Minus4PerPoint1",
            predictor_label="grid-5 minus grid-4 evenness, per 0.10",
            outcome_field="score5Minus4",
            outcome_label="grid-5 minus grid-4 score",
            method=method,
            repetitions=repetitions,
            seed=derived_seed(seed, name),
            notes="Paired descriptive change correlation; order-adjusted HC3 model is separate.",
        )
        effective_name = (
            f"performance_neff_within_room_difference_{method.lower()}"
        )
        append_correlation(
            output,
            paired_rows,
            question="evenness_vs_performance",
            analysis_name=effective_name,
            sample="rooms with defined effective speaker count in both grids",
            predictor_field="effectiveSpeakerCount5Minus4",
            predictor_label="grid-5 minus grid-4 effective speaker count",
            outcome_field="score5Minus4",
            outcome_label="grid-5 minus grid-4 score",
            method=method,
            repetitions=repetitions,
            seed=derived_seed(seed, effective_name),
            notes=(
                "Paired descriptive change correlation; order-adjusted HC3 "
                "model is separate."
            ),
        )

    for predictor_field, predictor_label in [
        ("activeSpeakerCount", "active-speaker count"),
        ("roomTotalSpeakingDurationSeconds", "room speaker-seconds"),
    ]:
        name = f"measurement_evenness_{predictor_field}"
        append_correlation(
            output,
            defined,
            question="measurement_context",
            analysis_name=name,
            sample="defined grid-4/5 room-grids",
            predictor_field=predictor_field,
            predictor_label=predictor_label,
            outcome_field="speakingTimeEvenness",
            outcome_label="speaking-time evenness",
            method="Pearson",
            repetitions=repetitions,
            seed=derived_seed(seed, name),
            notes="Describes coupling of entropy to participation breadth or total retained speech.",
        )
        effective_name = f"measurement_neff_{predictor_field}"
        append_correlation(
            output,
            defined,
            question="measurement_context",
            analysis_name=effective_name,
            sample="defined grid-4/5 room-grids",
            predictor_field=predictor_field,
            predictor_label=predictor_label,
            outcome_field="speakingTimeEffectiveSpeakerCount",
            outcome_label="effective speaker count",
            method="Pearson",
            repetitions=repetitions,
            seed=derived_seed(seed, effective_name),
            notes=(
                "Describes coupling of inverse-Simpson effective speakers to "
                "participation breadth or total retained speech."
            ),
        )
    for method in ("Pearson", "Spearman"):
        name = f"measurement_neff_vs_shannon_{method.lower()}"
        append_correlation(
            output,
            defined,
            question="measurement_context",
            analysis_name=name,
            sample="defined grid-4/5 room-grids",
            predictor_field="speakingTimeEvenness",
            predictor_label="normalized Shannon evenness",
            outcome_field="speakingTimeEffectiveSpeakerCount",
            outcome_label="effective speaker count",
            method=method,
            repetitions=repetitions,
            seed=derived_seed(seed, name),
            notes=(
                "Compares the retained entropy metric with the revised "
                "inverse-Simpson primary metric; do not include both in one "
                "regression."
            ),
        )
    return output


def active_speaker_distribution(
    room_grid_rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for grid in MAIN_GRIDS:
        grid_rows = [row for row in room_grid_rows if row["grid"] == grid]
        for count in range(TEAM_SIZE + 1):
            room_count = sum(int(row["activeSpeakerCount"]) == count for row in grid_rows)
            output.append(
                {
                    "grid": grid,
                    "activeSpeakerCount": count,
                    "roomCount": room_count,
                    "roomProportion": room_count / len(grid_rows),
                }
            )
    return output


def build_sample_summary(
    *,
    participant_rows: Sequence[dict[str, object]],
    room_grid_rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    rooms = {str(row["roomId"]) for row in participant_rows}
    defined = [row for row in room_grid_rows if row["speakingTimeEvenness"] is not None]
    effective_defined = [
        row
        for row in room_grid_rows
        if row["speakingTimeEffectiveSpeakerCount"] is not None
    ]
    if {
        (str(row["roomId"]), int(row["grid"])) for row in defined
    } != {
        (str(row["roomId"]), int(row["grid"])) for row in effective_defined
    }:
        raise ValueError("Speaking balance metrics have different defined rows")
    paired_rooms = {
        room
        for room in rooms
        if sum(
            row["roomId"] == room and row["speakingTimeEvenness"] is not None
            for row in room_grid_rows
        )
        == 2
    }
    summary = [
        ("retained_rooms", len(rooms), "JM7dHcNmL excluded"),
        ("retained_participants", len(participant_rows), "four per room"),
        (
            "main_task_zero_duration_participants",
            sum(float(row["mainTaskSpeakingDurationSeconds"]) == 0 for row in participant_rows),
            "zero retained grid-4/5 task-related speech; not confirmed silence",
        ),
        (
            "defined_main_task_share_participants",
            sum(row["mainTaskSpeakingShare"] is not None for row in participant_rows),
            "two rooms have zero summed grid-4/5 speaker-seconds",
        ),
        (
            "personality_complete_participants",
            sum(bool(row["hasPersonalityData"]) for row in participant_rows),
            "two participant IDs have no demographics record",
        ),
        (
            "complete_personality_rooms",
            len(
                {
                    str(row["roomId"])
                    for row in participant_rows
                    if row["roomHasCompletePersonality"]
                }
            ),
            "all four room members have personality data",
        ),
        (
            "main_task_room_grid_rows",
            len(room_grid_rows),
            "29 rooms x grids 4 and 5",
        ),
        (
            "defined_evenness_room_grid_rows",
            len(defined),
            f"from {len({str(row['roomId']) for row in defined})} rooms",
        ),
        (
            "undefined_evenness_room_grid_rows",
            len(room_grid_rows) - len(defined),
            "all have zero room speaker-seconds and retain their score",
        ),
        (
            "rooms_with_both_evenness_values",
            len(paired_rooms),
            "complete grid-4/grid-5 pair",
        ),
        (
            "defined_effective_speaker_count_room_grid_rows",
            len(effective_defined),
            f"from {len({str(row['roomId']) for row in effective_defined})} rooms",
        ),
        (
            "undefined_effective_speaker_count_room_grid_rows",
            len(room_grid_rows) - len(effective_defined),
            "all have zero room speaker-seconds and retain their score",
        ),
        (
            "rooms_with_both_effective_speaker_count_values",
            len(paired_rooms),
            "complete grid-4/grid-5 pair",
        ),
        (
            "whole_recording_exclusion_rooms",
            len(
                {
                    str(row["roomId"])
                    for row in participant_rows
                    if row["wholeRecordingTranscriptExcluded"]
                }
            ),
            "manual recording-level transcript exclusion evidence",
        ),
        (
            "sparse_all_remove_rooms",
            len(
                {
                    str(row["roomId"])
                    for row in participant_rows
                    if row["allSparseReviewedRowsRemoved"]
                }
            ),
            "at least one sparse participant had every reviewed row removed",
        ),
        (
            "prior_exposure_rooms",
            len(
                {
                    str(row["roomId"])
                    for row in participant_rows
                    if row["priorRoomExposure"]
                }
            ),
            "participant previously appeared in an invalid room",
        ),
    ]
    return [
        {"metric": metric, "value": value, "notes": notes}
        for metric, value, notes in summary
    ]


def personality_scoring_rows() -> list[dict[str, object]]:
    return [
        {
            "outputField": output_field,
            "trait": label,
            "positiveItem": positive_item,
            "reverseKeyedItem": reverse_item,
            "formula": f"({positive_item} + 8 - {reverse_item}) / 2",
            "instrumentIdentification": "TIPI-compatible; deployed prompt not present in repository",
            "officialScoringReference": TIPI_SCORING_URL,
        }
        for output_field, label, positive_item, reverse_item in TIPI_SCALES
    ]


def csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        return f"{float(value):.12f}"
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    if any(list(row.keys()) != fieldnames for row in rows):
        raise ValueError(f"CSV rows have inconsistent fields: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {field: csv_value(row[field]) for field in fieldnames} for row in rows
        )
    os.replace(temporary, path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output_file:
        output_file.write(text)
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_number(value: object, digits: int = 3) -> str:
    if value is None:
        return "NA"
    number = float(value)
    if not math.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def find_correlation(
    rows: Sequence[dict[str, object]], analysis_name: str
) -> dict[str, object]:
    matches = [row for row in rows if row["analysis"] == analysis_name]
    if len(matches) != 1:
        raise ValueError(f"Expected one correlation named {analysis_name}")
    return matches[0]


def build_report(
    *,
    participant_rows: Sequence[dict[str, object]],
    room_grid_rows: Sequence[dict[str, object]],
    model_rows: Sequence[dict[str, object]],
    correlation_rows: Sequence[dict[str, object]],
    distribution_rows: Sequence[dict[str, object]],
    repetitions: int,
    seed: int,
    output_dir: Path,
    evenness_path: Path,
    speaking_summary_path: Path,
) -> str:
    proficiency = target_model_row(
        model_rows, "proficiency_primary_main_task_share"
    )
    proficiency_seconds = target_model_row(
        model_rows, "proficiency_secondary_raw_seconds"
    )
    performance_effective = target_model_row(
        model_rows, "performance_primary_effective_speaker_count"
    )
    performance_effective_volume = target_model_row(
        model_rows, "performance_neff_sensitivity_total_speech_adjusted"
    )
    performance_effective_pairs = target_model_row(
        model_rows, "performance_neff_sensitivity_within_room_difference"
    )
    performance = target_model_row(
        model_rows, "performance_primary_task_level"
    )
    performance_volume = target_model_row(
        model_rows, "performance_sensitivity_total_speech_adjusted"
    )
    performance_pairs = target_model_row(
        model_rows, "performance_sensitivity_within_room_difference"
    )
    proficiency_spearman = find_correlation(
        correlation_rows,
        "proficiency_mainTaskSpeakingShare_spearman",
    )
    performance_spearman = find_correlation(
        correlation_rows, "performance_pooled_spearman"
    )
    performance_effective_spearman = find_correlation(
        correlation_rows, "performance_neff_pooled_spearman"
    )
    active_evenness = find_correlation(
        correlation_rows, "measurement_evenness_activeSpeakerCount"
    )
    volume_evenness = find_correlation(
        correlation_rows, "measurement_evenness_roomTotalSpeakingDurationSeconds"
    )
    active_effective = find_correlation(
        correlation_rows, "measurement_neff_activeSpeakerCount"
    )
    volume_effective = find_correlation(
        correlation_rows,
        "measurement_neff_roomTotalSpeakingDurationSeconds",
    )
    effective_shannon = find_correlation(
        correlation_rows, "measurement_neff_vs_shannon_pearson"
    )

    room_ids = sorted({str(row["roomId"]) for row in participant_rows})
    missing_personality = [
        f"{row['participantId']} ({row['roomId']})"
        for row in participant_rows
        if not row["hasPersonalityData"]
    ]
    all_zero_share_rooms = sorted(
        {
            str(row["roomId"])
            for row in participant_rows
            if row["mainTaskSpeakingShare"] is None
        }
    )
    undefined_groups = [
        f"{row['roomId']} grid {row['grid']}"
        for row in room_grid_rows
        if row["speakingTimeEffectiveSpeakerCount"] is None
    ]
    defined_groups = [
        row
        for row in room_grid_rows
        if row["speakingTimeEffectiveSpeakerCount"] is not None
    ]
    undefined_scores = [
        float(row["score"])
        for row in room_grid_rows
        if row["speakingTimeEffectiveSpeakerCount"] is None
    ]
    defined_scores = [float(row["score"]) for row in defined_groups]
    effective_speaker_counts = [
        float(row["speakingTimeEffectiveSpeakerCount"])
        for row in defined_groups
    ]

    personality_lines = []
    for output_field, label, _, _ in TIPI_SCALES:
        slug = output_field.removeprefix("tipi").lower()
        row = target_model_row(model_rows, f"personality_primary_share_{slug}")
        personality_lines.append(
            "| {label} | {estimate} | [{low}, {high}] | {wild} | {q} |".format(
                label=label,
                estimate=format_number(float(row["estimate"]) * 100, 2),
                low=format_number(float(row["confidenceLow"]) * 100, 2),
                high=format_number(float(row["confidenceHigh"]) * 100, 2),
                wild=format_number(row["wildClusterPValue"], 3),
                q=format_number(row["bhAdjustedPValue"], 3),
            )
        )
    agreeableness_seconds = target_model_row(
        model_rows, "personality_secondary_raw_seconds_agreeableness"
    )

    distribution_lines = []
    for grid in MAIN_GRIDS:
        values = [
            str(int(row["roomCount"]))
            for row in distribution_rows
            if int(row["grid"]) == grid
        ]
        distribution_lines.append(f"| {grid} | " + " | ".join(values) + " |")

    participant_zero_count = sum(
        float(row["mainTaskSpeakingDurationSeconds"]) == 0
        for row in participant_rows
    )
    personality_count = sum(
        bool(row["hasPersonalityData"]) for row in participant_rows
    )
    personality_share_count = sum(
        bool(row["hasPersonalityData"])
        and row["mainTaskSpeakingShare"] is not None
        for row in participant_rows
    )
    complete_personality_rooms = len(
        {
            str(row["roomId"])
            for row in participant_rows
            if row["roomHasCompletePersonality"]
        }
    )

    return f"""# Speaking-time relationships analysis

## Bottom line

This exploratory analysis did **not detect a clear association** for any of
the three questions after respecting the four-person team structure and the
five-trait personality family:

- A 10-point higher screening proficiency score relative to teammates was
  associated with {format_number(float(proficiency['estimate']) * 100, 2)}
  percentage points of main-task speaking share (room-clustered 95% CI
  [{format_number(float(proficiency['confidenceLow']) * 100, 2)},
  {format_number(float(proficiency['confidenceHigh']) * 100, 2)}]; CR1
  p = {format_number(proficiency['pValue'], 3)}; wild-cluster
  p = {format_number(proficiency['wildClusterPValue'], 3)}).
- A one-unit higher effective speaker count was associated with
  {format_number(performance_effective['estimate'], 1)} task-score points
  after controlling grid, task position, and randomized order
  (room-clustered 95% CI
  [{format_number(performance_effective['confidenceLow'], 1)},
  {format_number(performance_effective['confidenceHigh'], 1)}]; CR1 p =
  {format_number(performance_effective['pValue'], 3)}). The wild-cluster
  interval was
  [{format_number(performance_effective['wildClusterConfidenceLow'], 1)},
  {format_number(performance_effective['wildClusterConfidenceHigh'], 1)}]
  (p = {format_number(performance_effective['wildClusterPValue'], 3)}).
- None of the five TIPI-compatible personality associations with speaking
  share passed Benjamini-Hochberg correction. The smallest corrected primary
  p-value was {format_number(min(float(target_model_row(model_rows, f"personality_primary_share_{field.removeprefix('tipi').lower()}")['bhAdjustedPValue']) for field, _, _, _ in TIPI_SCALES), 3)}.

These are associations, not causal effects. Speaking and task performance were
measured during the same task, and transcript-retention quality can affect the
observed speech distribution.

## Data and analysis units

- Rooms: {len(room_ids)}; `JM7dHcNmL` is excluded.
- Participants: {len(participant_rows)} unique people, four per room.
- Main participant scope: grids 4 and 5. Grid 6 is the shorter practice task
  and appears only in a labeled sensitivity outcome.
- Team-performance scope: {len(room_grid_rows)} room-grid rows (29 rooms by
  grids 4 and 5), each joined one-to-one to its task score.
- Final speaking source: the sparse-reviewed 29-room summary. Durations are
  speaker-seconds summed over retained utterances; simultaneous speech by two
  players contributes to both players.
- The effective-speaker rerun concerns the team-performance question.
  Individual proficiency and personality results retain their original
  participant-level speaking-share and duration outcomes.

The participant share is a ratio of sums:

`sum(player grid-4/5 seconds) / sum(room grid-4/5 speaker-seconds)`.

It is not an average of the two grid-specific ratios. It is undefined in
{', '.join(all_zero_share_rooms)}, whose main-task room totals are zero.
Zero participant duration is retained as a measurement value: {participant_zero_count}
of {len(participant_rows)} participants have no retained task-related speech
over grids 4 and 5. This must not be described as confirmed silence.

## How many room-grids have how many people talking?

An active speaker has positive retained duration in that room-grid.

| Grid | 0 active | 1 active | 2 active | 3 active | 4 active |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(distribution_lines)}

All four roster positions remain in both speaking-balance calculations even
when a player has zero retained duration.

## 1. Individual proficiency and speaking

The primary room-fixed-effect model asks whether the relatively more
proficient player in a team has a larger fraction of that team's speech. The
effect is {format_number(float(proficiency['estimate']) * 100, 2)} percentage
points per 10 proficiency points. Its wild-cluster 95% interval is
[{format_number(float(proficiency['wildClusterConfidenceLow']) * 100, 2)},
{format_number(float(proficiency['wildClusterConfidenceHigh']) * 100, 2)}].
The marginal Spearman correlation is rho =
{format_number(proficiency_spearman['estimate'], 3)} with a room-bootstrap 95%
interval [{format_number(proficiency_spearman['roomBootstrapConfidenceLow'], 3)},
{format_number(proficiency_spearman['roomBootstrapConfidenceHigh'], 3)}].
The within-room label-permutation sensitivity gives p =
{format_number(proficiency['withinRoomPermutationPValue'], 3)}; it additionally
assumes participant-level exchangeability within rooms and is not the primary
inferential test.

Using absolute duration instead gives {format_number(proficiency_seconds['estimate'], 2)}
speaker-seconds per 10 proficiency points (95% CI
[{format_number(proficiency_seconds['confidenceLow'], 2)},
{format_number(proficiency_seconds['confidenceHigh'], 2)}]). The raw, log1p,
any-speech, practice-inclusive, prior-exposure, repeated-screening, and
recording-quality sensitivities are in `model_coefficients.csv`.

The screening score is an observed individual grid-3 game score, not a
questionnaire or a documented 0-100 scale. In this sample it ranges from 0 to
90 in 10-point increments and has many zeros.

## 2. Speaking-time balance and team performance

The revised exploratory primary metric is the inverse-Simpson effective
speaker count:

`N_eff = 1 / sum(p_i^2) = (sum(t_i))^2 / sum(t_i^2)`.

For a four-player roster it ranges from 1 to 4. A value of 2 means the observed
concentration is equivalent to two equally talkative speakers; it does not
necessarily mean exactly two people spoke. Equal four-way speech gives 4 and
one retained speaker gives 1. For this fixed team size, Jain's fairness index
is `N_eff / 4`. The observed mean was
{format_number(np.mean(effective_speaker_counts), 3)}, with range
[{format_number(min(effective_speaker_counts), 3)},
{format_number(max(effective_speaker_counts), 3)}].

There are {len(defined_groups)} defined rows from
{len({str(row['roomId']) for row in defined_groups})} rooms and
{len(undefined_groups)} all-zero undefined rows:
{', '.join(undefined_groups)}. All-zero groups are not assigned 0 or 1.

The unadjusted pooled Spearman correlation between effective speaker count and
score is rho =
{format_number(performance_effective_spearman['estimate'], 3)}, but raw pooled
scores are not directly comparable because grid 4 scores are higher on average
than grid 5 scores. The adjusted primary estimate is therefore the model
reported above. This metric was selected after an earlier entropy analysis, so
the result is labeled a revised exploratory primary rather than confirmatory.
Across the adjusted linear model and the rank-based summaries, there is no
clearly detected linear or monotonic association. With only 27 independent
room clusters, the wide interval still permits sizable effects in either
direction.

The paired within-room change sensitivity
({int(performance_effective_pairs['nRooms'])} complete rooms) estimates
{format_number(performance_effective_pairs['estimate'], 1)} score-difference
points per one-unit effective-speaker-count difference (95% CI
[{format_number(performance_effective_pairs['confidenceLow'], 1)},
{format_number(performance_effective_pairs['confidenceHigh'], 1)}]).

Effective speaker count is structurally bounded by participation breadth; its
correlation with active-speaker count is r =
{format_number(active_effective['estimate'], 3)}, and its correlation with
total retained speaker-seconds is r =
{format_number(volume_effective['estimate'], 3)}. Restricting active-speaker
counts, excluding recording-quality rooms, standardizing score within grid,
and adjusting team proficiency are reported as sensitivities. Adding log total
speech changes the estimate to
{format_number(performance_effective_volume['estimate'], 1)} points per
one-unit higher effective speaker count (95% CI
[{format_number(performance_effective_volume['confidenceLow'], 1)},
{format_number(performance_effective_volume['confidenceHigh'], 1)}]); this is a
measurement-specificity check. The metric itself is scale-invariant, so the
observed relationship with total retained speech reflects recording coverage
or conversational context rather than total duration entering the formula.

Normalized Shannon entropy is retained unchanged as the comparison metric:

`E = -sum(p_i * ln(p_i)) / ln(4)`.

Its adjusted estimate remains {format_number(performance['estimate'], 1)}
score points per 0.10 higher entropy evenness (95% CI
[{format_number(performance['confidenceLow'], 1)},
{format_number(performance['confidenceHigh'], 1)}]; p =
{format_number(performance['pValue'], 3)}), and its pooled Spearman rho remains
{format_number(performance_spearman['estimate'], 3)}. Effective speaker count
and normalized Shannon evenness correlate r =
{format_number(effective_shannon['estimate'], 3)}, so they are related but not
identical and are not entered together in one model. The retained entropy
volume-adjusted estimate is
{format_number(performance_volume['estimate'], 1)} points per 0.10, and its
paired estimate is {format_number(performance_pairs['estimate'], 1)}.

The five undefined speaking-balance rows have a mean score of
{format_number(np.mean(undefined_scores), 1)}, versus
{format_number(np.mean(defined_scores), 1)} among defined rows. With only five
missing rows from three rooms, this is a warning about nonrandom transcript
missingness, not a stable effect estimate.

## 3. Personality and speaking

The ten exported item names are scored using the official
[TIPI scoring rules]({TIPI_SCORING_URL}): one positively keyed item averaged
with `8 - reverse-keyed item`. The repository does not contain the deployed
prompt or 1-7 anchor text, so the measures are labeled **TIPI-compatible**
rather than definitively identified as TIPI. Emotional stability is retained
in that direction; it is not relabeled neuroticism.

Personality is available for {personality_count}/{len(participant_rows)}
participants. Missing records are {', '.join(missing_personality)} and are not
imputed. {complete_personality_rooms} rooms have all four records. The primary
models use {personality_share_count} participants with a defined original
four-person share; dropping a missing personality record does not renormalize
the other players' shares.

| Trait | Share change (percentage points / 1 scale point) | CR1 95% CI | Wild-cluster p | BH q |
|---|---:|---:|---:|---:|
{chr(10).join(personality_lines)}

Agreeableness has a positive uncorrected association in the secondary raw-
seconds model ({format_number(agreeableness_seconds['estimate'], 1)} seconds
per scale point; p = {format_number(agreeableness_seconds['pValue'], 3)}), but
it does not survive five-trait correction (q =
{format_number(agreeableness_seconds['bhAdjustedPValue'], 3)}) and is not
replicated by the primary share outcome. It should be treated as an
exploratory signal only.

## Inference and limitations

- Participant models absorb room effects. CR1 standard errors use room
  clusters and t(G-1) reference distributions; the primary models additionally
  use {repetitions:,} seeded Rademacher wild-cluster draws. Participant primary
  p-values also shuffle the predictor within each room's observed participant
  block.
- Marginal correlation IID p-values in `correlations.csv` are explicitly
  descriptive only. Their intervals resample complete rooms, not individual
  rows.
- Effective speaker count was selected after the entropy analysis. Performance
  p-values across the two metrics and their sensitivities are exploratory and
  are not multiplicity-adjusted for metric selection.
- Personality primary inference applies Benjamini-Hochberg correction across
  the five prespecified wild-cluster p-values. Within-room label permutations
  are included only as assumption-dependent sensitivities because
  participant-level exchangeability is not guaranteed for observational
  proficiency or personality. These very short two-item scales have limited
  precision, and the sample is modest.
- All-zero room-grids are retained in `room_grid_analytic_data.csv` with scores
  and undefined effective-count and entropy fields. They are never imputed as
  effective count 1 or entropy evenness 0.
- Manual transcript review removed background media, side conversation,
  hallucinations, and uncertain sparse phrases. Quality sensitivities cannot
  establish what a zero-duration recording would have contained.
- Speaking behavior and performance are simultaneous. Reverse direction and
  unmeasured task behavior remain possible.

## Reproduction

From the repository root:

```bash
python3 -m pip install -r requirements-speaking-relationships.txt
python3 scripts/calculate_speaking_time_evenness.py \
{shlex.quote(str(speaking_summary_path))} \
{shlex.quote(str(evenness_path.parent))} --overwrite
python3 scripts/analyze_speaking_relationships.py --evenness-path \
{shlex.quote(str(evenness_path))} --output-dir \
{shlex.quote(str(output_dir))} --overwrite
```

`run_metadata.json` records seed {seed}, package versions, analysis decisions,
and SHA-256 hashes of every input. The script never writes raw data.
"""


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "scipy": scipy.__version__}
    for package in ("numpy",):
        try:
            versions[package] = package_version(package)
        except Exception:  # pragma: no cover - metadata can be absent in dev envs.
            versions[package] = "unknown"
    return versions


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Raw/derived export directory."
    )
    parser.add_argument(
        "--speaking-dir",
        type=Path,
        default=DEFAULT_SPEAKING_DIR,
        help="Directory containing the canonical speaking summary and evenness CSV.",
    )
    parser.add_argument(
        "--evenness-path",
        type=Path,
        default=None,
        help=(
            "Optional speaking-metric CSV override. When omitted, use "
            "room_grid_speaking_evenness.csv inside --speaking-dir."
        ),
    )
    parser.add_argument(
        "--proficiency-dir",
        type=Path,
        default=DEFAULT_PROFICIENCY_DIR,
        help="Directory containing validated screening/prior-exposure audits.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Derived output directory."
    )
    parser.add_argument(
        "--exclude-room",
        action="append",
        default=[DEFAULT_EXCLUDED_ROOM],
        metavar="ROOM_ID",
        help=(
            "Exclude a room from derived analyses; may be repeated. "
            f"Default includes {DEFAULT_EXCLUDED_ROOM}."
        ),
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_RESAMPLES,
        help=f"Bootstrap/permutation draws (default: {DEFAULT_RESAMPLES}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite expected derived outputs."
    )
    return parser.parse_args(argv)


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "participant_data": output_dir / "participant_analytic_data.csv",
        "room_grid_data": output_dir / "room_grid_analytic_data.csv",
        "models": output_dir / "model_coefficients.csv",
        "correlations": output_dir / "correlations.csv",
        "active_distribution": output_dir / "active_speaker_distribution.csv",
        "paired_data": output_dir / "within_room_performance_pairs.csv",
        "leave_one_out": output_dir / "performance_leave_one_room_out.csv",
        "effective_speaker_leave_one_out": (
            output_dir
            / "performance_effective_speaker_count_leave_one_room_out.csv"
        ),
        "sample_summary": output_dir / "analysis_sample_summary.csv",
        "personality_scoring": output_dir / "personality_scoring.csv",
        "report": output_dir / "analysis_report.md",
        "metadata": output_dir / "run_metadata.json",
    }


def run_analysis(args: argparse.Namespace) -> dict[str, object]:
    if args.resamples <= 0:
        raise ValueError("--resamples must be positive")
    excluded_rooms = {clean_cell(room) for room in args.exclude_room if clean_cell(room)}
    if DEFAULT_EXCLUDED_ROOM not in excluded_rooms:
        raise ValueError(f"Required exclusion {DEFAULT_EXCLUDED_ROOM} is missing")

    inputs = {
        "speaking_summary": args.speaking_dir / SPEAKING_FILENAME,
        "evenness": (
            args.evenness_path
            if args.evenness_path is not None
            else args.speaking_dir / EVENNESS_FILENAME
        ),
        "proficiency_mapping": args.data_dir / MAPPING_FILENAME,
        "demographics": args.data_dir / DEMOGRAPHICS_FILENAME,
        "performance": args.data_dir / PERFORMANCE_FILENAME,
        "recording_info": args.data_dir / RECORDING_INFO_FILENAME,
        "issue_evidence": args.data_dir / ISSUE_EVIDENCE_FILENAME,
        "sparse_removals": args.data_dir / SPARSE_REMOVALS_FILENAME,
        "screening_audit": args.proficiency_dir / SCREENING_AUDIT_FILENAME,
        "prior_exposure": args.proficiency_dir / PRIOR_EXPOSURE_FILENAME,
    }
    outputs = output_paths(args.output_dir)
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Derived output(s) already exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    teams = load_teams(inputs["proficiency_mapping"], excluded_rooms)
    full_speaking = load_speaking_rows(inputs["speaking_summary"])
    full_evenness = load_evenness_rows(inputs["evenness"], full_speaking)
    speaking = {
        key: value for key, value in full_speaking.items() if key[0] not in excluded_rooms
    }
    evenness = {
        key: value for key, value in full_evenness.items() if key[0] not in excluded_rooms
    }
    validate_scope(teams, speaking)
    retained_rooms = {team.room_id for team in teams}
    performance = load_performance_rows(inputs["performance"], retained_rooms)
    personality = load_personality(inputs["demographics"])
    roster_keys = {
        (team.room_id, participant_id)
        for team in teams
        for participant_id in team.participant_ids
    }
    roster_sessions = {
        (team.room_id, participant_id): speaking[(team.room_id, MAIN_GRIDS[0])].session_ids[
            slot_index
        ]
        for team in teams
        for slot_index, participant_id in enumerate(team.participant_ids)
    }
    flags = load_flag_keys(
        issue_path=inputs["issue_evidence"],
        sparse_removal_path=inputs["sparse_removals"],
        screening_audit_path=inputs["screening_audit"],
        prior_exposure_path=inputs["prior_exposure"],
        recording_info_path=inputs["recording_info"],
        roster_keys=roster_keys,
        roster_sessions=roster_sessions,
    )
    participant_rows = build_participant_rows(
        teams=teams,
        speaking=speaking,
        performance=performance,
        personality=personality,
        flags=flags,
    )
    room_grid_rows = build_room_grid_rows(
        teams=teams,
        speaking=speaking,
        evenness=evenness,
        performance=performance,
        participant_rows=participant_rows,
    )

    model_rows: list[dict[str, object]] = []
    analyze_proficiency(
        participant_rows,
        repetitions=args.resamples,
        seed=args.seed,
        model_output=model_rows,
    )
    analyze_personality(
        participant_rows,
        repetitions=args.resamples,
        seed=args.seed,
        model_output=model_rows,
    )
    (
        paired_rows,
        leave_one_out_rows,
        effective_speaker_leave_one_out_rows,
    ) = analyze_performance(
        room_grid_rows,
        repetitions=args.resamples,
        seed=args.seed,
        model_output=model_rows,
    )
    correlation_rows = build_correlations(
        participant_rows=participant_rows,
        room_grid_rows=room_grid_rows,
        paired_rows=paired_rows,
        repetitions=args.resamples,
        seed=args.seed,
    )
    distribution_rows = active_speaker_distribution(room_grid_rows)
    sample_rows = build_sample_summary(
        participant_rows=participant_rows, room_grid_rows=room_grid_rows
    )
    scoring_rows = personality_scoring_rows()
    report = build_report(
        participant_rows=participant_rows,
        room_grid_rows=room_grid_rows,
        model_rows=model_rows,
        correlation_rows=correlation_rows,
        distribution_rows=distribution_rows,
        repetitions=args.resamples,
        seed=args.seed,
        output_dir=args.output_dir,
        evenness_path=inputs["evenness"],
        speaking_summary_path=inputs["speaking_summary"],
    )

    write_csv(outputs["participant_data"], participant_rows)
    write_csv(outputs["room_grid_data"], room_grid_rows)
    write_csv(outputs["models"], model_rows)
    write_csv(outputs["correlations"], correlation_rows)
    write_csv(outputs["active_distribution"], distribution_rows)
    write_csv(outputs["paired_data"], paired_rows)
    write_csv(outputs["leave_one_out"], leave_one_out_rows)
    write_csv(
        outputs["effective_speaker_leave_one_out"],
        effective_speaker_leave_one_out_rows,
    )
    write_csv(outputs["sample_summary"], sample_rows)
    write_csv(outputs["personality_scoring"], scoring_rows)
    write_text(outputs["report"], report)

    reproduction_arguments = [
        "python3",
        "scripts/analyze_speaking_relationships.py",
        "--data-dir",
        str(args.data_dir),
        "--speaking-dir",
        str(args.speaking_dir),
    ]
    if args.evenness_path is not None:
        reproduction_arguments.extend(
            ["--evenness-path", str(args.evenness_path)]
        )
    reproduction_arguments.extend(
        [
            "--proficiency-dir",
            str(args.proficiency_dir),
            "--output-dir",
            str(args.output_dir),
            "--resamples",
            str(args.resamples),
            "--seed",
            str(args.seed),
        ]
    )
    for room_id in sorted(excluded_rooms):
        reproduction_arguments.extend(["--exclude-room", room_id])
    reproduction_arguments.append("--overwrite")
    script_path = Path(__file__).resolve()
    requirements_path = Path(
        "requirements-speaking-relationships.txt"
    ).resolve()
    try:
        script_display_path = str(script_path.relative_to(Path.cwd().resolve()))
    except ValueError:
        script_display_path = str(script_path)
    try:
        requirements_display_path = str(
            requirements_path.relative_to(Path.cwd().resolve())
        )
    except ValueError:
        requirements_display_path = str(requirements_path)
    metadata = {
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join(reproduction_arguments),
        "seed": args.seed,
        "resamples": args.resamples,
        "excludedRooms": sorted(excluded_rooms),
        "packageVersions": package_versions(),
        "analysisCode": {
            "script": {
                "path": script_display_path,
                "sha256": file_sha256(script_path),
            },
            "requirements": (
                {
                    "path": requirements_display_path,
                    "sha256": file_sha256(requirements_path),
                }
                if requirements_path.is_file()
                else None
            ),
        },
        "inputs": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in inputs.items()
        },
        "analysisDecisions": {
            "participantPrimaryGrids": list(MAIN_GRIDS),
            "practiceGrid": PRACTICE_GRID,
            "participantPrimaryOutcome": "ratio of summed player speaker-seconds to summed room speaker-seconds",
            "participantInference": "room fixed effects, CR1 t(G-1), wild cluster bootstrap, within-room permutation",
            "teamEvennessPrimary": (
                "inverse-Simpson effective speaker count: "
                "(sum duration)^2 / sum(duration^2)"
            ),
            "teamEvennessComparison": (
                "fixed four-player Shannon entropy divided by ln(4)"
            ),
            "teamEvenness": (
                "legacy field retained: fixed four-player Shannon entropy "
                "divided by ln(4)"
            ),
            "allZeroEvenness": (
                "all speaking-balance metrics undefined, never recoded to "
                "zero or one"
            ),
            "performancePrimaryModel": (
                "score ~ effective speaker count + grid5 + secondTask + "
                "order5First"
            ),
            "performanceEntropyReferenceModel": (
                "score ~ entropy evenness/0.10 + grid5 + secondTask + "
                "order5First"
            ),
            "personalityScoring": "TIPI-compatible positive item averaged with 8 minus reverse item",
            "personalityMultiplicity": "Benjamini-Hochberg across five primary wild-cluster p-values",
        },
        "sample": {
            "rooms": len(teams),
            "participants": len(participant_rows),
            "roomGridRows": len(room_grid_rows),
            "definedEvennessRows": sum(
                row["speakingTimeEvenness"] is not None for row in room_grid_rows
            ),
            "definedEffectiveSpeakerCountRows": sum(
                row["speakingTimeEffectiveSpeakerCount"] is not None
                for row in room_grid_rows
            ),
        },
        "outputs": {
            name: {
                "path": str(path),
                "sha256": file_sha256(path),
            }
            for name, path in outputs.items()
            if name != "metadata" and path.is_file()
        },
    }
    write_text(outputs["metadata"], json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return {
        "participantRows": len(participant_rows),
        "roomGridRows": len(room_grid_rows),
        "definedEvennessRows": metadata["sample"]["definedEvennessRows"],
        "definedEffectiveSpeakerCountRows": metadata["sample"][
            "definedEffectiveSpeakerCountRows"
        ],
        "outputDirectory": str(args.output_dir),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_analysis(args)
    print(
        "Wrote speaking-relationships analysis: "
        f"{result['participantRows']} participant rows, "
        f"{result['roomGridRows']} room-grid rows, "
        f"{result['definedEffectiveSpeakerCountRows']} defined effective-"
        "speaker rows -> "
        f"{result['outputDirectory']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
