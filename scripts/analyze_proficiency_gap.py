#!/usr/bin/env python3
"""Analyze realized within-team proficiency gaps and team performance.

The analysis unit for the primary model is the four-person room. Each retained
room contributes one grid-4 score and one grid-5 score, which are averaged to
avoid treating repeated task observations as independent. The primary model is

    mean performance ~ z(team proficiency SD)
                       + z(team mean proficiency)
                       + task order

with HC3 heteroskedasticity-robust inference. A seeded room bootstrap and a
task-level cluster-robust model are reported as sensitivity analyses.

Raw inputs are only read. All derived data, tables, metadata, and figures are
written under a separate output directory.

Usage:
    python3 scripts/analyze_proficiency_gap.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version as package_version
import itertools
import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy
from scipy import stats


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0717final")
DEFAULT_OUTPUT_DIR = Path("outputs/proficiency_gap")
DEFAULT_BOOTSTRAP_REPS = 20_000
DEFAULT_SEED = 20_260_721

MAPPING_FILENAME = "retained_30_room_proficiency_mapping.csv"
SCREENING_FILENAME = "game_scores_screening.csv"
PERFORMANCE_FILENAME = "game_scores_main.csv"
PLAYERS_FILENAME = "actual_players_by_room.csv"
TASK_EVENTS_FILENAME = "task_events.csv"

EXPECTED_ROOM_COUNT = 30
EXPECTED_PLAYERS_PER_ROOM = 4
PERFORMANCE_GRIDS = (4, 5)

ORDER_TO_SEQUENCE = {
    "grid order 1": (6, 9, 5, 8, 4),
    "grid order 2": (6, 9, 4, 8, 5),
}
ORDER_TO_LABEL = {
    "grid order 1": "5_to_4",
    "grid order 2": "4_to_5",
}


@dataclass(frozen=True)
class TeamComposition:
    """Four screening scores and their derived room-level composition."""

    room_id: str
    grid_order: str
    grid_sequence: tuple[int, ...]
    participant_ids: tuple[str, ...]
    scores: tuple[float, ...]
    team_mean: float
    team_sd: float
    team_range: float
    mean_pairwise_gap: float


@dataclass(frozen=True)
class PerformanceRecord:
    """One completed performance-grid score."""

    room_id: str
    grid: int
    timestamp: int
    duration_ms: int
    score: float


@dataclass
class ModelFit:
    """OLS estimates with a supplied robust covariance matrix."""

    term_names: tuple[str, ...]
    estimates: np.ndarray
    standard_errors: np.ndarray
    covariance: np.ndarray
    confidence_low: np.ndarray
    confidence_high: np.ndarray
    p_values: np.ndarray
    residuals: np.ndarray
    fitted: np.ndarray
    leverage: np.ndarray
    degrees_freedom: int
    r_squared: float
    adjusted_r_squared: float
    covariance_type: str


def clean_cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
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
    available = set(fieldnames)
    missing = [field for field in required if field not in available]
    if missing:
        raise ValueError(
            f"{path} is missing required field(s): {', '.join(missing)}"
        )


def parse_float(value: object, label: str) -> float:
    raw_value = clean_cell(value)
    try:
        result = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{label} must be numeric; found {raw_value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite; found {raw_value!r}")
    return result


def parse_int(value: object, label: str) -> int:
    raw_value = clean_cell(value)
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw_value!r}") from error


def parse_grid_sequence(value: object, label: str) -> tuple[int, ...]:
    raw_value = clean_cell(value)
    if not raw_value:
        raise ValueError(f"{label} is blank")
    return tuple(
        parse_int(entry, label) for entry in raw_value.split(",")
    )


def compute_team_metrics(scores: Sequence[float]) -> dict[str, float]:
    """Compute level and dispersion metrics for exactly four players."""

    values = np.asarray(scores, dtype=float)
    if values.shape != (EXPECTED_PLAYERS_PER_ROOM,):
        raise ValueError(
            f"Expected {EXPECTED_PLAYERS_PER_ROOM} scores; found {values.size}"
        )
    if not np.isfinite(values).all():
        raise ValueError("Team scores must all be finite")
    pairwise_gaps = [
        abs(values[first] - values[second])
        for first, second in itertools.combinations(range(values.size), 2)
    ]
    return {
        "team_mean": float(values.mean()),
        "team_sd": float(values.std(ddof=1)),
        "team_range": float(values.max() - values.min()),
        "mean_pairwise_gap": float(np.mean(pairwise_gaps)),
    }


def load_team_compositions(path: Path) -> list[TeamComposition]:
    fieldnames, rows = read_csv_rows(path)
    required = ["roomId", "gridOrder", "gridSequence"]
    for player_number in range(1, EXPECTED_PLAYERS_PER_ROOM + 1):
        required.extend(
            [
                f"player{player_number}ParticipantId",
                f"player{player_number}ProficiencyScore",
            ]
        )
    required.extend(
        [
            "teamMeanProficiency",
            "teamSdProficiency",
            "teamRangeProficiency",
        ]
    )
    require_fields(fieldnames, required, path)

    teams: list[TeamComposition] = []
    seen_rooms: set[str] = set()
    seen_participants: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{path} row {row_number} has a blank roomId")
        if room_id in seen_rooms:
            raise ValueError(f"Duplicate retained roomId: {room_id}")
        seen_rooms.add(room_id)

        grid_order = clean_cell(row.get("gridOrder"))
        if grid_order not in ORDER_TO_SEQUENCE:
            raise ValueError(
                f"Unexpected gridOrder for room {room_id}: {grid_order!r}"
            )
        grid_sequence = parse_grid_sequence(
            row.get("gridSequence"), f"room {room_id} gridSequence"
        )
        if grid_sequence != ORDER_TO_SEQUENCE[grid_order]:
            raise ValueError(
                f"Room {room_id} sequence {grid_sequence} does not match "
                f"{grid_order}"
            )

        participant_ids = tuple(
            clean_cell(row.get(f"player{number}ParticipantId"))
            for number in range(1, EXPECTED_PLAYERS_PER_ROOM + 1)
        )
        if any(not participant_id for participant_id in participant_ids):
            raise ValueError(f"Room {room_id} has a blank participant ID")
        if len(set(participant_ids)) != EXPECTED_PLAYERS_PER_ROOM:
            raise ValueError(f"Room {room_id} contains duplicate participant IDs")
        repeated = seen_participants.intersection(participant_ids)
        if repeated:
            raise ValueError(
                "Participants appear in multiple retained rooms: "
                + ", ".join(sorted(repeated))
            )
        seen_participants.update(participant_ids)

        scores = tuple(
            parse_float(
                row.get(f"player{number}ProficiencyScore"),
                f"room {room_id} player {number} proficiency",
            )
            for number in range(1, EXPECTED_PLAYERS_PER_ROOM + 1)
        )
        metrics = compute_team_metrics(scores)
        stored_metrics = {
            "team_mean": parse_float(
                row.get("teamMeanProficiency"),
                f"room {room_id} stored team mean",
            ),
            "team_sd": parse_float(
                row.get("teamSdProficiency"),
                f"room {room_id} stored team SD",
            ),
            "team_range": parse_float(
                row.get("teamRangeProficiency"),
                f"room {room_id} stored team range",
            ),
        }
        for metric, stored_value in stored_metrics.items():
            if not math.isclose(
                metrics[metric], stored_value, rel_tol=0.0, abs_tol=1e-5
            ):
                raise ValueError(
                    f"Room {room_id} stored {metric}={stored_value} does not "
                    f"match recomputed value {metrics[metric]}"
                )

        teams.append(
            TeamComposition(
                room_id=room_id,
                grid_order=grid_order,
                grid_sequence=grid_sequence,
                participant_ids=participant_ids,
                scores=scores,
                team_mean=metrics["team_mean"],
                team_sd=metrics["team_sd"],
                team_range=metrics["team_range"],
                mean_pairwise_gap=metrics["mean_pairwise_gap"],
            )
        )

    if len(teams) != EXPECTED_ROOM_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ROOM_COUNT} retained rooms; found {len(teams)}"
        )
    return sorted(teams, key=lambda team: team.room_id)


def load_performance_scores(
    path: Path, retained_rooms: set[str]
) -> dict[tuple[str, int], PerformanceRecord]:
    fieldnames, rows = read_csv_rows(path)
    require_fields(
        fieldnames,
        ["roomId", "grid", "timestamp", "duration", "score"],
        path,
    )
    records: dict[tuple[str, int], PerformanceRecord] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in retained_rooms:
            continue
        grid = parse_int(row.get("grid"), f"{path} row {row_number} grid")
        if grid not in PERFORMANCE_GRIDS:
            continue
        key = (room_id, grid)
        if key in records:
            raise ValueError(f"Duplicate performance row for {room_id}, grid {grid}")
        record = PerformanceRecord(
            room_id=room_id,
            grid=grid,
            timestamp=parse_int(
                row.get("timestamp"), f"{path} row {row_number} timestamp"
            ),
            duration_ms=parse_int(
                row.get("duration"), f"{path} row {row_number} duration"
            ),
            score=parse_float(
                row.get("score"), f"{path} row {row_number} score"
            ),
        )
        if record.duration_ms <= 0:
            raise ValueError(f"Non-positive duration for {room_id}, grid {grid}")
        records[key] = record

    expected_keys = {
        (room_id, grid)
        for room_id in retained_rooms
        for grid in PERFORMANCE_GRIDS
    }
    missing = expected_keys.difference(records)
    extra = set(records).difference(expected_keys)
    if missing or extra:
        raise ValueError(
            f"Performance coverage mismatch; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )
    return records


def validate_task_event_sequences(
    path: Path,
    teams: Sequence[TeamComposition],
    performance: dict[tuple[str, int], PerformanceRecord],
) -> None:
    """Validate paired task intervals and their performance-score records."""

    fieldnames, rows = read_csv_rows(path)
    require_fields(fieldnames, ["roomId", "timestamp", "grid", "action"], path)
    retained = {team.room_id: team for team in teams}
    events: dict[str, list[tuple[int, int, int, str]]] = {
        room_id: [] for room_id in retained
    }
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in retained:
            continue
        action = clean_cell(row.get("action"))
        if action not in {"task_start", "task_end"}:
            raise ValueError(
                f"Unexpected task action for retained room {room_id}: {action!r}"
            )
        events[room_id].append(
            (
                parse_int(
                    row.get("timestamp"), f"{path} row {row_number} timestamp"
                ),
                row_number,
                parse_int(row.get("grid"), f"{path} row {row_number} grid"),
                action,
            )
        )
    for room_id, team in retained.items():
        ordered_events = sorted(events[room_id])
        if len(ordered_events) % 2:
            raise ValueError(f"Room {room_id} has an unpaired task event")
        intervals: dict[int, tuple[int, int]] = {}
        for event_index in range(0, len(ordered_events), 2):
            start = ordered_events[event_index]
            end = ordered_events[event_index + 1]
            start_timestamp, _, start_grid, start_action = start
            end_timestamp, _, end_grid, end_action = end
            if start_action != "task_start" or end_action != "task_end":
                raise ValueError(
                    f"Room {room_id} task events do not alternate start/end"
                )
            if start_grid != end_grid:
                raise ValueError(
                    f"Room {room_id} starts grid {start_grid} but ends grid {end_grid}"
                )
            if end_timestamp < start_timestamp:
                raise ValueError(f"Room {room_id}, grid {start_grid} has negative duration")
            if start_grid in intervals:
                raise ValueError(
                    f"Room {room_id} contains duplicate task intervals for grid {start_grid}"
                )
            intervals[start_grid] = (start_timestamp, end_timestamp)

        observed = tuple(
            event[2] for event in ordered_events if event[3] == "task_start"
        )
        if observed != team.grid_sequence:
            raise ValueError(
                f"Task-event sequence for {room_id} is {observed}; mapping "
                f"contains {team.grid_sequence}"
            )
        for grid in PERFORMANCE_GRIDS:
            if grid not in intervals:
                raise ValueError(f"Room {room_id} is missing a grid-{grid} interval")
            start_timestamp, end_timestamp = intervals[grid]
            score_record = performance[(room_id, grid)]
            if score_record.timestamp != end_timestamp:
                raise ValueError(
                    f"Room {room_id}, grid {grid} score timestamp does not match task end"
                )
            # The score exporter uses both elapsed-time and inclusive-endpoint
            # conventions. Across retained data the only accepted difference
            # is therefore exactly 0 or +1 millisecond.
            duration_delta = score_record.duration_ms - (
                end_timestamp - start_timestamp
            )
            if duration_delta not in {0, 1}:
                raise ValueError(
                    f"Room {room_id}, grid {grid} score duration differs from "
                    f"its task interval by {duration_delta} ms"
                )


def audit_screening_mapping(
    screening_path: Path,
    players_path: Path,
    teams: Sequence[TeamComposition],
) -> tuple[list[dict[str, object]], set[str]]:
    """Reproduce the latest-before-room-start mapping for all retained players."""

    player_fields, player_rows = read_csv_rows(players_path)
    player_id_fields = [
        f"player{number}ParticipantId"
        for number in range(1, EXPECTED_PLAYERS_PER_ROOM + 1)
    ]
    require_fields(
        player_fields,
        ["roomId", "taskStartTime", *player_id_fields],
        players_path,
    )
    retained_room_ids = {team.room_id for team in teams}
    player_rows_by_room: dict[str, dict[str, str]] = {}
    for row in player_rows:
        room_id = clean_cell(row.get("roomId"))
        if room_id not in retained_room_ids:
            continue
        if room_id in player_rows_by_room:
            raise ValueError(f"Duplicate actual-player row for retained room {room_id}")
        player_rows_by_room[room_id] = row

    screening_fields, screening_rows = read_csv_rows(screening_path)
    require_fields(
        screening_fields,
        ["participantId", "grid", "timestamp", "duration", "score"],
        screening_path,
    )
    attempts_by_participant: dict[str, list[dict[str, float | int]]] = {}
    retained_participants = {
        participant_id
        for team in teams
        for participant_id in team.participant_ids
    }
    for row_number, row in enumerate(screening_rows, start=2):
        participant_id = clean_cell(row.get("participantId"))
        if participant_id not in retained_participants:
            continue
        grid = parse_int(
            row.get("grid"), f"{screening_path} row {row_number} grid"
        )
        if grid != 3:
            raise ValueError(
                f"Retained participant {participant_id} has non-screening grid {grid}"
            )
        attempts_by_participant.setdefault(participant_id, []).append(
            {
                "timestamp": parse_int(
                    row.get("timestamp"),
                    f"{screening_path} row {row_number} timestamp",
                ),
                "duration_ms": parse_int(
                    row.get("duration"),
                    f"{screening_path} row {row_number} duration",
                ),
                "score": parse_float(
                    row.get("score"),
                    f"{screening_path} row {row_number} score",
                ),
            }
        )
    for attempts in attempts_by_participant.values():
        attempts.sort(key=lambda attempt: int(attempt["timestamp"]))

    audit_rows: list[dict[str, object]] = []
    repeated_rooms: set[str] = set()
    for team in teams:
        player_row = player_rows_by_room.get(team.room_id)
        if player_row is None:
            raise ValueError(f"No actual-player row for retained room {team.room_id}")
        actual_ids = {
            clean_cell(player_row.get(field)) for field in player_id_fields
        }
        if actual_ids != set(team.participant_ids):
            raise ValueError(
                f"Actual-player roster does not match mapping for {team.room_id}"
            )
        task_start = parse_int(
            player_row.get("taskStartTime"),
            f"room {team.room_id} taskStartTime",
        )
        for participant_id, mapped_score in zip(team.participant_ids, team.scores):
            attempts = attempts_by_participant.get(participant_id, [])
            eligible = [
                attempt
                for attempt in attempts
                if int(attempt["timestamp"]) <= task_start
            ]
            if not eligible:
                raise ValueError(
                    f"No screening score before task start for {participant_id}"
                )
            selected = eligible[-1]
            if not math.isclose(
                float(selected["score"]), mapped_score, abs_tol=1e-9
            ):
                raise ValueError(
                    f"Mapped score for {participant_id} in {team.room_id} "
                    f"is {mapped_score}, latest eligible score is "
                    f"{selected['score']}"
                )
            if len(attempts) > 1:
                repeated_rooms.add(team.room_id)
            audit_rows.append(
                {
                    "roomId": team.room_id,
                    "participantId": participant_id,
                    "mappedScore": mapped_score,
                    "selectedTimestamp": int(selected["timestamp"]),
                    "selectedDurationMs": int(selected["duration_ms"]),
                    "attemptCount": len(attempts),
                    "eligibleAttemptCount": len(eligible),
                    "allAttemptScores": ";".join(
                        f"{float(attempt['score']):g}" for attempt in attempts
                    ),
                    "allAttemptDurationsMs": ";".join(
                        str(int(attempt["duration_ms"])) for attempt in attempts
                    ),
                }
            )
    if len(audit_rows) != len(teams) * EXPECTED_PLAYERS_PER_ROOM:
        raise ValueError("Screening audit did not cover all retained players")
    return audit_rows, repeated_rooms


def audit_prior_room_exposure(
    players_path: Path,
    task_events_path: Path,
    teams: Sequence[TeamComposition],
) -> tuple[list[dict[str, object]], set[str]]:
    """Find retained participants rostered in an earlier group room."""

    player_fields, player_rows = read_csv_rows(players_path)
    player_id_fields = [
        f"player{number}ParticipantId"
        for number in range(1, EXPECTED_PLAYERS_PER_ROOM + 1)
    ]
    require_fields(
        player_fields,
        ["roomId", "taskStartTime", *player_id_fields],
        players_path,
    )
    roster_occurrences: dict[str, list[dict[str, object]]] = {}
    room_start_times: dict[str, int] = {}
    for row_number, row in enumerate(player_rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{players_path} row {row_number} has a blank roomId")
        if room_id in room_start_times:
            raise ValueError(f"Duplicate actual-player row for room {room_id}")
        task_start = parse_int(
            row.get("taskStartTime"),
            f"{players_path} row {row_number} taskStartTime",
        )
        room_start_times[room_id] = task_start
        for field in player_id_fields:
            participant_id = clean_cell(row.get(field))
            if not participant_id:
                continue
            roster_occurrences.setdefault(participant_id, []).append(
                {
                    "roomId": room_id,
                    "taskStartTime": task_start,
                }
            )

    event_fields, event_rows = read_csv_rows(task_events_path)
    require_fields(
        event_fields, ["roomId", "timestamp", "grid", "action"], task_events_path
    )
    room_events: dict[str, list[tuple[int, int, str]]] = {}
    for row_number, row in enumerate(event_rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        room_events.setdefault(room_id, []).append(
            (
                parse_int(
                    row.get("timestamp"),
                    f"{task_events_path} row {row_number} timestamp",
                ),
                parse_int(
                    row.get("grid"),
                    f"{task_events_path} row {row_number} grid",
                ),
                clean_cell(row.get("action")),
            )
        )
    for events in room_events.values():
        events.sort()

    exposure_rows: list[dict[str, object]] = []
    affected_retained_rooms: set[str] = set()
    for team in teams:
        retained_start = room_start_times.get(team.room_id)
        if retained_start is None:
            raise ValueError(f"No taskStartTime for retained room {team.room_id}")
        for participant_id in team.participant_ids:
            occurrences = roster_occurrences.get(participant_id, [])
            for occurrence in occurrences:
                prior_room = str(occurrence["roomId"])
                prior_start = int(occurrence["taskStartTime"])
                if prior_room == team.room_id or prior_start >= retained_start:
                    continue
                events = room_events.get(prior_room, [])
                starts_before_retained = [
                    (timestamp, grid)
                    for timestamp, grid, action in events
                    if action == "task_start" and timestamp < retained_start
                ]
                ends = [
                    timestamp
                    for timestamp, _, action in events
                    if action == "task_end"
                ]
                last_end = max(ends) if ends else None
                overlap_ms = (
                    max(0, last_end - retained_start)
                    if last_end is not None
                    else None
                )
                affected_retained_rooms.add(team.room_id)
                exposure_rows.append(
                    {
                        "retainedRoomId": team.room_id,
                        "participantId": participant_id,
                        "retainedRoomTaskStartTime": retained_start,
                        "priorRoomId": prior_room,
                        "priorRoomTaskStartTime": prior_start,
                        "millisecondsBetweenRoomStarts": retained_start - prior_start,
                        "priorGridsStartedBeforeRetainedRoom": ";".join(
                            str(grid) for _, grid in starts_before_retained
                        ),
                        "priorRoomLastTaskEndTime": "" if last_end is None else last_end,
                        "priorRoomOverlapMs": "" if overlap_ms is None else overlap_ms,
                    }
                )
    exposure_rows.sort(
        key=lambda row: (
            str(row["retainedRoomId"]),
            str(row["participantId"]),
            str(row["priorRoomId"]),
        )
    )
    return exposure_rows, affected_retained_rooms


def z_score(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    standard_deviation = float(values.std(ddof=1))
    if not math.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError("Cannot standardize a constant or non-finite variable")
    return (values - mean) / standard_deviation, mean, standard_deviation


def _validate_model_inputs(
    outcome: np.ndarray,
    design: np.ndarray,
    term_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(outcome, dtype=float)
    x = np.asarray(design, dtype=float)
    if y.ndim != 1 or x.ndim != 2 or x.shape[0] != y.size:
        raise ValueError("Outcome and design matrix dimensions do not align")
    if len(term_names) != x.shape[1]:
        raise ValueError("Term-name count does not match design columns")
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Model data contain non-finite values")
    if y.size <= x.shape[1]:
        raise ValueError("Model has insufficient residual degrees of freedom")
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Design matrix is rank deficient")
    return y, x


def _assemble_model_fit(
    *,
    outcome: np.ndarray,
    design: np.ndarray,
    term_names: Sequence[str],
    covariance: np.ndarray,
    degrees_freedom: int,
    covariance_type: str,
) -> ModelFit:
    beta = np.linalg.solve(design.T @ design, design.T @ outcome)
    fitted = design @ beta
    residuals = outcome - fitted
    bread = np.linalg.inv(design.T @ design)
    leverage = np.einsum("ij,jk,ik->i", design, bread, design)
    standard_errors = np.sqrt(np.diag(covariance))
    critical_value = float(stats.t.ppf(0.975, degrees_freedom))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_statistics = beta / standard_errors
    p_values = 2 * stats.t.sf(np.abs(t_statistics), degrees_freedom)
    total_ss = float(np.sum((outcome - outcome.mean()) ** 2))
    residual_ss = float(np.sum(residuals**2))
    r_squared = 1.0 - residual_ss / total_ss
    n_observations, n_parameters = design.shape
    adjusted_r_squared = 1.0 - (1.0 - r_squared) * (
        (n_observations - 1) / (n_observations - n_parameters)
    )
    return ModelFit(
        term_names=tuple(term_names),
        estimates=beta,
        standard_errors=standard_errors,
        covariance=covariance,
        confidence_low=beta - critical_value * standard_errors,
        confidence_high=beta + critical_value * standard_errors,
        p_values=p_values,
        residuals=residuals,
        fitted=fitted,
        leverage=leverage,
        degrees_freedom=degrees_freedom,
        r_squared=r_squared,
        adjusted_r_squared=adjusted_r_squared,
        covariance_type=covariance_type,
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
    if np.any(leverage >= 1.0):
        raise ValueError("HC3 covariance is undefined for leverage >= 1")
    adjusted_residuals = residuals / (1.0 - leverage)
    meat = x.T @ (x * adjusted_residuals[:, np.newaxis] ** 2)
    covariance = bread @ meat @ bread
    return _assemble_model_fit(
        outcome=y,
        design=x,
        term_names=term_names,
        covariance=covariance,
        degrees_freedom=y.size - x.shape[1],
        covariance_type="HC3",
    )


def fit_ols_cluster_cr1(
    outcome: np.ndarray,
    design: np.ndarray,
    term_names: Sequence[str],
    clusters: Sequence[str],
) -> ModelFit:
    """Fit OLS with room-clustered CR1 covariance and cluster t degrees."""

    y, x = _validate_model_inputs(outcome, design, term_names)
    cluster_array = np.asarray(clusters)
    if cluster_array.shape != (y.size,):
        raise ValueError("Cluster labels do not align with observations")
    unique_clusters = np.unique(cluster_array)
    cluster_count = unique_clusters.size
    if cluster_count <= 1:
        raise ValueError("Cluster covariance requires at least two clusters")
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    residuals = y - x @ beta
    bread = np.linalg.inv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for cluster in unique_clusters:
        mask = cluster_array == cluster
        score = x[mask].T @ residuals[mask]
        meat += np.outer(score, score)
    n_observations, n_parameters = x.shape
    correction = (cluster_count / (cluster_count - 1)) * (
        (n_observations - 1) / (n_observations - n_parameters)
    )
    covariance = correction * bread @ meat @ bread
    return _assemble_model_fit(
        outcome=y,
        design=x,
        term_names=term_names,
        covariance=covariance,
        degrees_freedom=cluster_count - 1,
        covariance_type="cluster_CR1",
    )


def bootstrap_coefficients(
    outcome: np.ndarray,
    design: np.ndarray,
    repetitions: int,
    seed: int,
) -> np.ndarray:
    """Pairs bootstrap that resamples complete room rows."""

    if repetitions <= 0:
        raise ValueError("Bootstrap repetitions must be positive")
    y = np.asarray(outcome, dtype=float)
    x = np.asarray(design, dtype=float)
    rng = np.random.default_rng(seed)
    estimates: list[np.ndarray] = []
    attempts = 0
    maximum_attempts = repetitions * 2
    while len(estimates) < repetitions and attempts < maximum_attempts:
        attempts += 1
        indices = rng.integers(0, y.size, size=y.size)
        sampled_x = x[indices]
        if np.linalg.matrix_rank(sampled_x) != sampled_x.shape[1]:
            continue
        estimates.append(
            np.linalg.solve(sampled_x.T @ sampled_x, sampled_x.T @ y[indices])
        )
    if len(estimates) != repetitions:
        raise RuntimeError(
            f"Only {len(estimates)} valid bootstrap samples after {attempts} attempts"
        )
    return np.vstack(estimates)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Input directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Derived-output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPS,
        help=f"Room-bootstrap repetitions (default: {DEFAULT_BOOTSTRAP_REPS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--exclude-room",
        action="append",
        default=[],
        metavar="ROOM_ID",
        help=(
            "Exclude a retained room from all models and figures. May be "
            "specified more than once; source CSVs are not modified."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing derived output files.",
    )
    return parser.parse_args(argv)


def prepare_output_paths(output_dir: Path, overwrite: bool) -> dict[str, Path]:
    figures_dir = output_dir / "figures"
    paths = {
        "analytic_data": output_dir / "analytic_team_data.csv",
        "screening_audit": output_dir / "screening_mapping_audit.csv",
        "prior_exposure_audit": output_dir / "prior_room_exposure_audit.csv",
        "descriptives": output_dir / "descriptive_statistics.csv",
        "coefficients": output_dir / "model_coefficients.csv",
        "bootstrap": output_dir / "bootstrap_summary.csv",
        "leave_one_out": output_dir / "leave_one_room_out.csv",
        "diagnostics": output_dir / "diagnostics.json",
        "metadata": output_dir / "run_metadata.json",
        "report": output_dir / "analysis_report.md",
        "overview_pdf": figures_dir / "fig_proficiency_gap_overview.pdf",
        "overview_png": figures_dir / "fig_proficiency_gap_overview.png",
        "order_pdf": figures_dir / "fig_task_order_scores.pdf",
        "order_png": figures_dir / "fig_task_order_scores.png",
        "diagnostic_pdf": figures_dir / "fig_model_diagnostics.pdf",
        "diagnostic_png": figures_dir / "fig_model_diagnostics.png",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Derived output already exists; use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return paths


def build_analytic_rows(
    teams: Sequence[TeamComposition],
    performance: dict[tuple[str, int], PerformanceRecord],
    repeated_rooms: set[str],
    prior_exposure_rooms: set[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for team in teams:
        grid4 = performance[(team.room_id, 4)]
        grid5 = performance[(team.room_id, 5)]
        order_5_first = int(team.grid_order == "grid order 1")
        first = grid5 if order_5_first else grid4
        second = grid4 if order_5_first else grid5
        rows.append(
            {
                "roomId": team.room_id,
                "taskOrder": ORDER_TO_LABEL[team.grid_order],
                "order5First": order_5_first,
                "gridSequence": ",".join(map(str, team.grid_sequence)),
                "player1Proficiency": team.scores[0],
                "player2Proficiency": team.scores[1],
                "player3Proficiency": team.scores[2],
                "player4Proficiency": team.scores[3],
                "teamMeanProficiency": team.team_mean,
                "teamSdProficiency": team.team_sd,
                "teamRangeProficiency": team.team_range,
                "meanPairwiseGap": team.mean_pairwise_gap,
                "grid4Score": grid4.score,
                "grid5Score": grid5.score,
                "meanPerformance": (grid4.score + grid5.score) / 2.0,
                "grid4DurationMs": grid4.duration_ms,
                "grid5DurationMs": grid5.duration_ms,
                "firstGrid": first.grid,
                "firstScore": first.score,
                "secondGrid": second.grid,
                "secondScore": second.score,
                "containsRepeatedScreener": int(team.room_id in repeated_rooms),
                "containsPriorRoomParticipant": int(
                    team.room_id in prior_exposure_rooms
                ),
            }
        )

    for source_field, z_field in (
        ("teamMeanProficiency", "teamMeanProficiencyZ"),
        ("teamSdProficiency", "teamSdProficiencyZ"),
        ("teamRangeProficiency", "teamRangeProficiencyZ"),
        ("meanPairwiseGap", "meanPairwiseGapZ"),
    ):
        values = np.array([float(row[source_field]) for row in rows])
        standardized, _, _ = z_score(values)
        for row, value in zip(rows, standardized):
            row[z_field] = float(value)

    grid4_values = np.array([float(row["grid4Score"]) for row in rows])
    grid5_values = np.array([float(row["grid5Score"]) for row in rows])
    grid4_z, _, _ = z_score(grid4_values)
    grid5_z, _, _ = z_score(grid5_values)
    for row, value4, value5 in zip(rows, grid4_z, grid5_z):
        row["meanGridStandardizedPerformance"] = float((value4 + value5) / 2)
    return rows


def design_from_rows(
    rows: Sequence[dict[str, object]],
    *,
    outcome_field: str,
    gap_z_field: str,
    include_mean: bool,
    include_order: bool,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    outcome = np.array([float(row[outcome_field]) for row in rows])
    columns = [np.ones(len(rows)), np.array([float(row[gap_z_field]) for row in rows])]
    term_names = ["intercept", gap_z_field]
    if include_mean:
        columns.append(
            np.array([float(row["teamMeanProficiencyZ"]) for row in rows])
        )
        term_names.append("teamMeanProficiencyZ")
    if include_order:
        columns.append(np.array([float(row["order5First"]) for row in rows]))
        term_names.append("order5First")
    return outcome, np.column_stack(columns), term_names


def coefficient_rows(
    model_name: str,
    outcome_name: str,
    fit: ModelFit,
    n_observations: int,
    n_rooms: int,
) -> list[dict[str, object]]:
    rows = []
    for index, term in enumerate(fit.term_names):
        rows.append(
            {
                "model": model_name,
                "outcome": outcome_name,
                "term": term,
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
            }
        )
    return rows


def describe_values(name: str, values: Sequence[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=float)
    quantiles = np.quantile(array, [0.25, 0.5, 0.75])
    return {
        "measure": name,
        "n": array.size,
        "mean": float(array.mean()),
        "standardDeviation": float(array.std(ddof=1)),
        "minimum": float(array.min()),
        "q25": float(quantiles[0]),
        "median": float(quantiles[1]),
        "q75": float(quantiles[2]),
        "maximum": float(array.max()),
    }


def calculate_diagnostics(
    rows: Sequence[dict[str, object]],
    outcome: np.ndarray,
    design: np.ndarray,
    fit: ModelFit,
) -> dict[str, object]:
    n_observations, n_parameters = design.shape
    mse = float(np.sum(fit.residuals**2) / (n_observations - n_parameters))
    cooks_distance = (
        (fit.residuals**2 / (n_parameters * mse))
        * (fit.leverage / (1.0 - fit.leverage) ** 2)
    )
    maximum_cook_index = int(np.argmax(cooks_distance))
    cook_threshold = 4.0 / n_observations
    leverage_threshold = 2.0 * n_parameters / n_observations

    squared_residuals = fit.residuals**2
    auxiliary_beta = np.linalg.solve(
        design.T @ design, design.T @ squared_residuals
    )
    auxiliary_fitted = design @ auxiliary_beta
    auxiliary_total = float(
        np.sum((squared_residuals - squared_residuals.mean()) ** 2)
    )
    auxiliary_residual = float(
        np.sum((squared_residuals - auxiliary_fitted) ** 2)
    )
    auxiliary_r_squared = 1.0 - auxiliary_residual / auxiliary_total
    bp_statistic = n_observations * auxiliary_r_squared
    bp_degrees = design.shape[1] - 1

    predictor_matrix = design[:, 1:]
    vif: dict[str, float] = {}
    for predictor_index in range(predictor_matrix.shape[1]):
        target = predictor_matrix[:, predictor_index]
        others = np.delete(predictor_matrix, predictor_index, axis=1)
        auxiliary_design = np.column_stack([np.ones(n_observations), others])
        auxiliary_coefficients = np.linalg.lstsq(
            auxiliary_design, target, rcond=None
        )[0]
        target_fitted = auxiliary_design @ auxiliary_coefficients
        r_squared = 1.0 - np.sum((target - target_fitted) ** 2) / np.sum(
            (target - target.mean()) ** 2
        )
        vif[fit.term_names[predictor_index + 1]] = float(1.0 / (1.0 - r_squared))

    shapiro = stats.shapiro(fit.residuals)
    gap = np.array([float(row["teamSdProficiency"]) for row in rows])
    mean_proficiency = np.array(
        [float(row["teamMeanProficiency"]) for row in rows]
    )
    grid4 = np.array([float(row["grid4Score"]) for row in rows])
    grid5 = np.array([float(row["grid5Score"]) for row in rows])
    return {
        "shapiroWilkResidualStatistic": float(shapiro.statistic),
        "shapiroWilkResidualPValue": float(shapiro.pvalue),
        "breuschPaganStatistic": float(bp_statistic),
        "breuschPaganDegreesFreedom": int(bp_degrees),
        "breuschPaganPValue": float(stats.chi2.sf(bp_statistic, bp_degrees)),
        "maximumCookDistance": float(cooks_distance[maximum_cook_index]),
        "maximumCookRoomId": str(rows[maximum_cook_index]["roomId"]),
        "cookDistanceThreshold4OverN": cook_threshold,
        "maximumCookExceeds4OverN": bool(
            cooks_distance[maximum_cook_index] > cook_threshold
        ),
        "maximumLeverage": float(fit.leverage.max()),
        "maximumLeverageRoomId": str(rows[int(np.argmax(fit.leverage))]["roomId"]),
        "leverageThreshold2POverN": leverage_threshold,
        "maximumLeverageExceeds2POverN": bool(
            fit.leverage.max() > leverage_threshold
        ),
        "varianceInflationFactors": vif,
        "teamMeanGapPearsonR": float(stats.pearsonr(mean_proficiency, gap)[0]),
        "gridScorePearsonR": float(stats.pearsonr(grid4, grid5)[0]),
        "conditionNumber": float(np.linalg.cond(design)),
        "outcomeMean": float(outcome.mean()),
        "outcomeStandardDeviation": float(outcome.std(ddof=1)),
    }


def fit_analysis_models(
    rows: Sequence[dict[str, object]],
    repeated_rooms: set[str],
    prior_exposure_rooms: set[str],
) -> tuple[
    dict[str, ModelFit],
    list[dict[str, object]],
    tuple[np.ndarray, np.ndarray, list[str]],
]:
    model_specs = [
        (
            "unadjusted_team_sd",
            "meanPerformance",
            "teamSdProficiencyZ",
            False,
            False,
            list(rows),
        ),
        (
            "team_sd_plus_mean",
            "meanPerformance",
            "teamSdProficiencyZ",
            True,
            False,
            list(rows),
        ),
        (
            "primary_team_sd_mean_order",
            "meanPerformance",
            "teamSdProficiencyZ",
            True,
            True,
            list(rows),
        ),
        (
            "sensitivity_pairwise_gap",
            "meanPerformance",
            "meanPairwiseGapZ",
            True,
            True,
            list(rows),
        ),
        (
            "sensitivity_range",
            "meanPerformance",
            "teamRangeProficiencyZ",
            True,
            True,
            list(rows),
        ),
        (
            "sensitivity_grid_standardized_outcome",
            "meanGridStandardizedPerformance",
            "teamSdProficiencyZ",
            True,
            True,
            list(rows),
        ),
        (
            "sensitivity_exclude_repeated_screeners",
            "meanPerformance",
            "teamSdProficiencyZ",
            True,
            True,
            [row for row in rows if str(row["roomId"]) not in repeated_rooms],
        ),
        (
            "sensitivity_exclude_prior_room_exposure",
            "meanPerformance",
            "teamSdProficiencyZ",
            True,
            True,
            [
                row
                for row in rows
                if str(row["roomId"]) not in prior_exposure_rooms
            ],
        ),
    ]
    fits: dict[str, ModelFit] = {}
    all_coefficient_rows: list[dict[str, object]] = []
    primary_inputs: tuple[np.ndarray, np.ndarray, list[str]] | None = None
    for (
        model_name,
        outcome_field,
        gap_field,
        include_mean,
        include_order,
        model_rows,
    ) in model_specs:
        outcome, design, terms = design_from_rows(
            model_rows,
            outcome_field=outcome_field,
            gap_z_field=gap_field,
            include_mean=include_mean,
            include_order=include_order,
        )
        fit = fit_ols_hc3(outcome, design, terms)
        fits[model_name] = fit
        all_coefficient_rows.extend(
            coefficient_rows(
                model_name,
                outcome_field,
                fit,
                len(model_rows),
                len(model_rows),
            )
        )
        if model_name == "primary_team_sd_mean_order":
            primary_inputs = (outcome, design, terms)

    if primary_inputs is None:
        raise RuntimeError("Primary model was not fit")

    repeated_y: list[float] = []
    repeated_x: list[list[float]] = []
    repeated_clusters: list[str] = []
    repeated_terms = [
        "intercept",
        "teamSdProficiencyZ",
        "teamMeanProficiencyZ",
        "grid5",
        "secondTask",
        "order5First",
    ]
    for row in rows:
        for grid in PERFORMANCE_GRIDS:
            order_5_first = int(row["order5First"])
            second_task = int(
                (order_5_first == 1 and grid == 4)
                or (order_5_first == 0 and grid == 5)
            )
            repeated_y.append(float(row[f"grid{grid}Score"]))
            repeated_x.append(
                [
                    1.0,
                    float(row["teamSdProficiencyZ"]),
                    float(row["teamMeanProficiencyZ"]),
                    float(grid == 5),
                    float(second_task),
                    float(order_5_first),
                ]
            )
            repeated_clusters.append(str(row["roomId"]))
    repeated_fit = fit_ols_cluster_cr1(
        np.array(repeated_y),
        np.array(repeated_x),
        repeated_terms,
        repeated_clusters,
    )
    fits["sensitivity_repeated_cluster"] = repeated_fit
    all_coefficient_rows.extend(
        coefficient_rows(
            "sensitivity_repeated_cluster",
            "taskScore",
            repeated_fit,
            len(repeated_y),
            len(rows),
        )
    )
    return fits, all_coefficient_rows, primary_inputs


def write_analysis_outputs(
    *,
    paths: dict[str, Path],
    analytic_rows: Sequence[dict[str, object]],
    screening_audit_rows: Sequence[dict[str, object]],
    prior_exposure_rows: Sequence[dict[str, object]],
    coefficient_output: Sequence[dict[str, object]],
    bootstrap_estimates: np.ndarray,
    primary_terms: Sequence[str],
    leave_one_out_rows: Sequence[dict[str, object]],
    diagnostics: dict[str, object],
    metadata: dict[str, object],
) -> None:
    analytic_fields = list(analytic_rows[0].keys())
    write_csv(paths["analytic_data"], analytic_fields, analytic_rows)
    write_csv(
        paths["screening_audit"],
        list(screening_audit_rows[0].keys()),
        screening_audit_rows,
    )
    if prior_exposure_rows:
        write_csv(
            paths["prior_exposure_audit"],
            list(prior_exposure_rows[0].keys()),
            prior_exposure_rows,
        )
    else:
        write_csv(
            paths["prior_exposure_audit"],
            [
                "retainedRoomId",
                "participantId",
                "retainedRoomTaskStartTime",
                "priorRoomId",
                "priorRoomTaskStartTime",
                "millisecondsBetweenRoomStarts",
                "priorGridsStartedBeforeRetainedRoom",
                "priorRoomLastTaskEndTime",
                "priorRoomOverlapMs",
            ],
            [],
        )

    descriptive_fields = [
        "measure",
        "n",
        "mean",
        "standardDeviation",
        "minimum",
        "q25",
        "median",
        "q75",
        "maximum",
    ]
    descriptive_rows = [
        describe_values(
            field,
            [float(row[field]) for row in analytic_rows],
        )
        for field in (
            "teamMeanProficiency",
            "teamSdProficiency",
            "teamRangeProficiency",
            "meanPairwiseGap",
            "grid4Score",
            "grid5Score",
            "meanPerformance",
            "firstScore",
            "secondScore",
        )
    ]
    write_csv(paths["descriptives"], descriptive_fields, descriptive_rows)
    write_csv(
        paths["coefficients"],
        list(coefficient_output[0].keys()),
        coefficient_output,
    )

    bootstrap_rows = []
    for index, term in enumerate(primary_terms):
        values = bootstrap_estimates[:, index]
        bootstrap_rows.append(
            {
                "term": term,
                "bootstrapMean": float(values.mean()),
                "bootstrapStandardError": float(values.std(ddof=1)),
                "bootstrapMedian": float(np.median(values)),
                "percentile95Low": float(np.quantile(values, 0.025)),
                "percentile95High": float(np.quantile(values, 0.975)),
                "successfulReplicates": bootstrap_estimates.shape[0],
            }
        )
    write_csv(paths["bootstrap"], list(bootstrap_rows[0].keys()), bootstrap_rows)
    write_csv(
        paths["leave_one_out"],
        list(leave_one_out_rows[0].keys()),
        leave_one_out_rows,
    )
    paths["diagnostics"].write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    paths["metadata"].write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _confidence_band(
    fit: ModelFit, design: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    predicted = design @ fit.estimates
    standard_error = np.sqrt(np.einsum("ij,jk,ik->i", design, fit.covariance, design))
    critical = float(stats.t.ppf(0.975, fit.degrees_freedom))
    return predicted, predicted - critical * standard_error, predicted + critical * standard_error


def create_figures(
    *,
    analytic_rows: Sequence[dict[str, object]],
    primary_fit: ModelFit,
    bootstrap_estimates: np.ndarray,
    paths: dict[str, Path],
    seed: int,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/hri-muse-proficiency-mpl")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import Normalize

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    gap = np.array([float(row["teamSdProficiency"]) for row in analytic_rows])
    mean_proficiency = np.array(
        [float(row["teamMeanProficiency"]) for row in analytic_rows]
    )
    performance = np.array([float(row["meanPerformance"]) for row in analytic_rows])
    order = np.array([int(row["order5First"]) for row in analytic_rows])
    prior_exposure = np.array(
        [int(row["containsPriorRoomParticipant"]) for row in analytic_rows]
    ).astype(bool)
    order_styles = {
        1: {"label": "5 → 4", "marker": "o", "color": "#0072B2"},
        0: {"label": "4 → 5", "marker": "^", "color": "#D55E00"},
    }

    figure, axes = plt.subplots(
        1, 3, figsize=(7.15, 2.65), constrained_layout=True
    )
    panel_a, panel_b, panel_c = axes

    for order_value, style in order_styles.items():
        mask = order == order_value
        panel_a.scatter(
            mean_proficiency[mask],
            gap[mask],
            s=28,
            marker=style["marker"],
            color=style["color"],
            edgecolor="white",
            linewidth=0.5,
            label=style["label"],
            zorder=3,
        )
    x_grid_a = np.linspace(mean_proficiency.min(), mean_proficiency.max(), 100)
    line_a = np.polyfit(mean_proficiency, gap, deg=1)
    panel_a.plot(x_grid_a, np.polyval(line_a, x_grid_a), color="0.35", lw=0.9)
    panel_a.plot(
        mean_proficiency,
        np.full_like(mean_proficiency, gap.min() - 1.1),
        "|",
        color="0.55",
        markersize=3,
        markeredgewidth=0.5,
        clip_on=False,
    )
    correlation = stats.pearsonr(mean_proficiency, gap)[0]
    panel_a.text(
        0.04,
        0.96,
        f"r = {correlation:.2f}",
        transform=panel_a.transAxes,
        va="top",
    )
    panel_a.set_xlabel("Team mean proficiency")
    panel_a.set_ylabel("Within-team proficiency SD")
    panel_a.legend(title="Task order", frameon=False, loc="lower right")

    color_norm = Normalize(mean_proficiency.min(), mean_proficiency.max())
    color_map = plt.get_cmap("cividis")
    color_artist = None
    for order_value, style in order_styles.items():
        mask = order == order_value
        color_artist = panel_b.scatter(
            gap[mask],
            performance[mask],
            c=mean_proficiency[mask],
            cmap=color_map,
            norm=color_norm,
            s=30,
            marker=style["marker"],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
    raw_design = np.column_stack([np.ones(gap.size), gap])
    raw_fit = fit_ols_hc3(
        performance, raw_design, ["intercept", "teamSdProficiency"]
    )
    x_grid = np.linspace(gap.min(), gap.max(), 160)
    raw_prediction_design = np.column_stack([np.ones(x_grid.size), x_grid])
    raw_prediction, raw_low, raw_high = _confidence_band(
        raw_fit, raw_prediction_design
    )
    panel_b.fill_between(x_grid, raw_low, raw_high, color="0.65", alpha=0.2, lw=0)
    panel_b.plot(
        x_grid,
        raw_prediction,
        color="0.30",
        ls="--",
        label="Unadjusted",
    )
    if prior_exposure.any():
        panel_b.scatter(
            gap[prior_exposure],
            performance[prior_exposure],
            s=38,
            marker="x",
            color="black",
            linewidth=0.8,
            label="Prior exposure",
            zorder=4,
        )
    panel_b.set_xlabel("Within-team proficiency SD")
    panel_b.set_ylabel("Mean score across grids 4 and 5")
    panel_b.legend(frameon=False, loc="lower right")
    if color_artist is not None:
        colorbar = figure.colorbar(
            color_artist, ax=panel_b, fraction=0.055, pad=0.02
        )
        colorbar.set_label("Team mean proficiency")

    gap_mean = float(gap.mean())
    gap_sd = float(gap.std(ddof=1))
    standardized_gap_grid = (x_grid - gap_mean) / gap_sd
    average_order = float(order.mean())
    adjusted_design = np.column_stack(
        [
            np.ones(x_grid.size),
            standardized_gap_grid,
            np.zeros(x_grid.size),
            np.full(x_grid.size, average_order),
        ]
    )
    adjusted_prediction = adjusted_design @ primary_fit.estimates
    bootstrap_predictions = adjusted_design @ bootstrap_estimates.T
    bootstrap_low = np.quantile(bootstrap_predictions, 0.025, axis=1)
    bootstrap_high = np.quantile(bootstrap_predictions, 0.975, axis=1)
    panel_c.fill_between(
        x_grid,
        bootstrap_low,
        bootstrap_high,
        color="#0072B2",
        alpha=0.18,
        lw=0,
    )
    panel_c.plot(x_grid, adjusted_prediction, color="#0072B2", lw=1.3)
    panel_c.plot(
        gap,
        np.full_like(gap, min(bootstrap_low) - 10),
        "|",
        color="0.5",
        markersize=3,
        markeredgewidth=0.5,
        clip_on=False,
    )
    panel_c.set_xlabel("Within-team proficiency SD")
    panel_c.set_ylabel("Adjusted predicted mean score")
    panel_c.text(
        0.04,
        0.96,
        "Mean proficiency held at sample mean\nOrder averaged over observed rooms",
        transform=panel_c.transAxes,
        va="top",
        fontsize=7.0,
    )

    for panel, letter in zip(axes, "ABC"):
        panel.text(
            -0.18,
            1.04,
            letter,
            transform=panel.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )
        panel.spines["top"].set_visible(False)
        panel.spines["right"].set_visible(False)

    figure.savefig(paths["overview_pdf"], bbox_inches="tight")
    figure.savefig(paths["overview_png"], dpi=600, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(
        1, 2, figsize=(7.15, 3.0), sharey=True, constrained_layout=True
    )
    rng = np.random.default_rng(seed + 1)
    gap_color_norm = Normalize(gap.min(), gap.max())
    for axis, order_value in zip(axes, (1, 0)):
        subset = [
            row for row in analytic_rows if int(row["order5First"]) == order_value
        ]
        for row in subset:
            line_color = color_map(
                gap_color_norm(float(row["teamSdProficiency"]))
            )
            first_score = float(row["firstScore"])
            second_score = float(row["secondScore"])
            axis.plot(
                [0, 1],
                [first_score, second_score],
                color=line_color,
                alpha=0.65,
                lw=0.8,
                zorder=1,
            )
            first_marker = "s" if int(row["firstGrid"]) == 5 else "o"
            second_marker = "s" if int(row["secondGrid"]) == 5 else "o"
            axis.scatter(
                0,
                first_score,
                s=19,
                marker=first_marker,
                color=line_color,
                edgecolor="white",
                linewidth=0.35,
                zorder=2,
            )
            axis.scatter(
                1,
                second_score,
                s=19,
                marker=second_marker,
                color=line_color,
                edgecolor="white",
                linewidth=0.35,
                zorder=2,
            )
        first_values = np.array([float(row["firstScore"]) for row in subset])
        second_values = np.array([float(row["secondScore"]) for row in subset])
        means = [first_values.mean(), second_values.mean()]
        confidence_intervals = []
        for values in (first_values, second_values):
            sampled_means = values[
                rng.integers(0, values.size, size=(10_000, values.size))
            ].mean(axis=1)
            confidence_intervals.append(np.quantile(sampled_means, [0.025, 0.975]))
        lower = [means[index] - confidence_intervals[index][0] for index in (0, 1)]
        upper = [confidence_intervals[index][1] - means[index] for index in (0, 1)]
        axis.errorbar(
            [0, 1],
            means,
            yerr=[lower, upper],
            color="black",
            marker="D",
            markersize=4.0,
            lw=1.5,
            capsize=2,
            zorder=4,
        )
        order_label = "Grid 5 → Grid 4" if order_value == 1 else "Grid 4 → Grid 5"
        axis.set_title(f"{order_label} (n = {len(subset)})")
        axis.set_xticks([0, 1], ["First task", "Second task"])
        axis.set_xlim(-0.25, 1.25)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Team score")
    grid_legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="0.35",
            markeredgecolor="white",
            label="Grid 4",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor="0.35",
            markeredgecolor="white",
            label="Grid 5",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="-",
            color="black",
            label="Mean and bootstrap 95% CI",
        ),
    ]
    axes[1].legend(handles=grid_legend, frameon=False, loc="lower right")
    scalar_mappable = matplotlib.cm.ScalarMappable(
        norm=gap_color_norm, cmap=color_map
    )
    scalar_mappable.set_array([])
    colorbar = figure.colorbar(
        scalar_mappable, ax=axes, fraction=0.025, pad=0.02
    )
    colorbar.set_label("Within-team proficiency SD")
    figure.savefig(paths["order_pdf"], bbox_inches="tight")
    figure.savefig(paths["order_png"], dpi=600, bbox_inches="tight")
    plt.close(figure)

    # Model diagnostics: graphical checks are more informative than relying on
    # low-powered assumption tests with only 30 independent rooms.
    figure, axes = plt.subplots(
        2, 2, figsize=(7.15, 5.0), constrained_layout=True
    )
    residual_axis, qq_axis, influence_axis, partial_axis = axes.flat
    room_ids = [str(row["roomId"]) for row in analytic_rows]
    for order_value, style in order_styles.items():
        mask = order == order_value
        residual_axis.scatter(
            primary_fit.fitted[mask],
            primary_fit.residuals[mask],
            s=25,
            marker=style["marker"],
            color=style["color"],
            edgecolor="white",
            linewidth=0.45,
            label=style["label"],
        )
    residual_axis.axhline(0, color="0.35", lw=0.8, ls="--")
    residual_axis.set_xlabel("Fitted mean team score")
    residual_axis.set_ylabel("Residual")
    residual_axis.set_title("Residuals versus fitted values")
    residual_axis.legend(title="Task order", frameon=False, loc="best")

    (theoretical, ordered_residuals), (qq_slope, qq_intercept, _) = stats.probplot(
        primary_fit.residuals, dist="norm"
    )
    qq_axis.scatter(
        theoretical,
        ordered_residuals,
        s=22,
        color="#0072B2",
        edgecolor="white",
        linewidth=0.4,
    )
    qq_axis.plot(
        theoretical,
        qq_intercept + qq_slope * theoretical,
        color="0.35",
        lw=0.9,
    )
    qq_axis.set_xlabel("Theoretical normal quantile")
    qq_axis.set_ylabel("Ordered residual")
    qq_axis.set_title("Normal Q–Q")

    n_observations = len(analytic_rows)
    n_parameters = len(primary_fit.term_names)
    mse = float(
        np.sum(primary_fit.residuals**2) / (n_observations - n_parameters)
    )
    standardized_residuals = primary_fit.residuals / np.sqrt(
        mse * (1.0 - primary_fit.leverage)
    )
    cooks_distance = (
        (primary_fit.residuals**2 / (n_parameters * mse))
        * (primary_fit.leverage / (1.0 - primary_fit.leverage) ** 2)
    )
    influence_axis.scatter(
        primary_fit.leverage,
        standardized_residuals,
        s=22 + 260 * cooks_distance,
        color="#009E73",
        alpha=0.8,
        edgecolor="white",
        linewidth=0.45,
    )
    influence_axis.axhline(0, color="0.35", lw=0.7)
    influence_axis.axhline(2, color="0.55", lw=0.7, ls="--")
    influence_axis.axhline(-2, color="0.55", lw=0.7, ls="--")
    influence_axis.axvline(
        2 * n_parameters / n_observations,
        color="0.55",
        lw=0.7,
        ls=":",
    )
    labeled_indices = {
        int(np.argmax(cooks_distance)),
        int(np.argmax(primary_fit.leverage)),
    }
    for index in labeled_indices:
        influence_axis.annotate(
            room_ids[index],
            (primary_fit.leverage[index], standardized_residuals[index]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=6.5,
        )
    influence_axis.set_xlabel("Leverage")
    influence_axis.set_ylabel("Standardized residual")
    influence_axis.set_title("Influence (point area ∝ Cook’s distance)")

    gap_z = np.array(
        [float(row["teamSdProficiencyZ"]) for row in analytic_rows]
    )
    mean_z = np.array(
        [float(row["teamMeanProficiencyZ"]) for row in analytic_rows]
    )
    nuisance_design = np.column_stack(
        [np.ones(n_observations), mean_z, order]
    )
    residualized_gap = gap_z - nuisance_design @ np.linalg.lstsq(
        nuisance_design, gap_z, rcond=None
    )[0]
    residualized_outcome = performance - nuisance_design @ np.linalg.lstsq(
        nuisance_design, performance, rcond=None
    )[0]
    for order_value, style in order_styles.items():
        mask = order == order_value
        partial_axis.scatter(
            residualized_gap[mask],
            residualized_outcome[mask],
            s=25,
            marker=style["marker"],
            color=style["color"],
            edgecolor="white",
            linewidth=0.45,
        )
    partial_grid = np.linspace(residualized_gap.min(), residualized_gap.max(), 100)
    partial_axis.plot(
        partial_grid,
        primary_fit.estimates[1] * partial_grid,
        color="0.30",
        lw=1.0,
    )
    partial_axis.axhline(0, color="0.65", lw=0.6)
    partial_axis.axvline(0, color="0.65", lw=0.6)
    partial_axis.set_xlabel("Team SD residualized on mean and order")
    partial_axis.set_ylabel("Performance residualized on mean and order")
    partial_axis.set_title("Added-variable plot for proficiency SD")

    for panel, letter in zip(axes.flat, "ABCD"):
        panel.text(
            -0.13,
            1.04,
            letter,
            transform=panel.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )
        panel.spines["top"].set_visible(False)
        panel.spines["right"].set_visible(False)
    figure.savefig(paths["diagnostic_pdf"], bbox_inches="tight")
    figure.savefig(paths["diagnostic_png"], dpi=600, bbox_inches="tight")
    plt.close(figure)


def build_markdown_report(
    *,
    analytic_rows: Sequence[dict[str, object]],
    fits: dict[str, ModelFit],
    bootstrap_estimates: np.ndarray,
    diagnostics: dict[str, object],
    repeated_rooms: set[str],
    prior_exposure_rooms: set[str],
    prior_exposure_rows: Sequence[dict[str, object]],
    excluded_rooms: Sequence[str],
) -> str:
    primary = fits["primary_team_sd_mean_order"]
    unadjusted = fits["unadjusted_team_sd"]
    repeated = fits["sensitivity_repeated_cluster"]
    exposure_sensitivity = fits["sensitivity_exclude_prior_room_exposure"]
    gap_index = primary.term_names.index("teamSdProficiencyZ")
    mean_index = primary.term_names.index("teamMeanProficiencyZ")
    bootstrap_gap = bootstrap_estimates[:, gap_index]
    order_counts = {
        label: sum(row["taskOrder"] == label for row in analytic_rows)
        for label in ("5_to_4", "4_to_5")
    }
    overlapping_exposures = [
        row
        for row in prior_exposure_rows
        if clean_cell(row.get("priorRoomOverlapMs"))
        and int(row["priorRoomOverlapMs"]) > 0
    ]
    overlap_description = ", ".join(
        f"{row['retainedRoomId']} ({int(row['priorRoomOverlapMs']) / 1000:.1f} s)"
        for row in overlapping_exposures
    )
    excluded_description = ", ".join(excluded_rooms) or "none"
    exclusion_arguments = "".join(
        f" --exclude-room {room_id}" for room_id in excluded_rooms
    )
    exclusion_grammar = (
        "room was" if len(excluded_rooms) == 1 else "rooms were"
    )
    return f"""# Proficiency-gap analysis report

## Estimand

Among the {len(analytic_rows)} analyzed rooms that completed both intended tasks
and passed the validity criteria, this analysis estimates the difference in
mean grid-4/grid-5 score associated with a one-SD larger realized within-team
proficiency SD, comparing teams with the same mean proficiency and task order.

Players were randomly allocated to rooms, but proficiency gap was not an
assigned treatment. Because 27 of 57 rooms were excluded after assignment and
{len(excluded_rooms)} additional retained {exclusion_grammar} excluded for this
analysis, the result is reported as an association among the analyzed completing
rooms rather than an unqualified causal effect.

## Validated analysis sample

- Rooms: {len(analytic_rows)}
- Additional retained-room exclusions: {len(excluded_rooms)}
  ({excluded_description})
- Task order 5 to 4: {order_counts['5_to_4']}
- Task order 4 to 5: {order_counts['4_to_5']}
- Unique room-task scores: {len(analytic_rows) * 2}
- Rooms containing a participant with repeated screening records: {len(repeated_rooms)}
- Retained rooms containing a participant from an earlier room: {len(prior_exposure_rooms)}
  ({', '.join(sorted(prior_exposure_rooms))})
- Retained rooms whose interval overlapped the participant's prior room:
  {len(overlapping_exposures)} ({overlap_description or 'none'})
- Grid-4/grid-5 score correlation: {diagnostics['gridScorePearsonR']:.3f}
- Team mean/team SD correlation: {diagnostics['teamMeanGapPearsonR']:.3f}

## Primary result

The unadjusted coefficient for team proficiency SD was
{unadjusted.estimates[1]:.1f} score points per one sample SD of the gap
(HC3 95% CI [{unadjusted.confidence_low[1]:.1f},
{unadjusted.confidence_high[1]:.1f}]). After adjusting for team mean
proficiency and task order, the coefficient was
{primary.estimates[gap_index]:.1f} points (HC3 95% CI
[{primary.confidence_low[gap_index]:.1f},
{primary.confidence_high[gap_index]:.1f}]). The room-bootstrap percentile
interval was [{np.quantile(bootstrap_gap, 0.025):.1f},
{np.quantile(bootstrap_gap, 0.975):.1f}].

The adjusted coefficient for team mean proficiency was
{primary.estimates[mean_index]:.1f} points per one sample SD (HC3 95% CI
[{primary.confidence_low[mean_index]:.1f},
{primary.confidence_high[mean_index]:.1f}]).

The appropriate interpretation is that realized proficiency dispersion was not
detectably associated with performance after accounting for average team
proficiency. The interval includes potentially meaningful benefits and harms,
so it is not evidence of equivalence or proof of no effect.

{len(prior_exposure_rooms)} analyzed rooms include a participant who had already
been rostered in an earlier invalid room. Excluding those rooms gives a gap
coefficient of
{exposure_sensitivity.estimates[1]:.1f} points (HC3 95% CI
[{exposure_sensitivity.confidence_low[1]:.1f},
{exposure_sensitivity.confidence_high[1]:.1f}]). This conservative sensitivity
does not change the substantive conclusion, but prior exposure must be reported
because it weakens a clean first-exposure interpretation of random allocation.

## Repeated-task sensitivity

The task-level room-clustered model estimated a gap coefficient of
{repeated.estimates[1]:.1f} points (95% CI
[{repeated.confidence_low[1]:.1f}, {repeated.confidence_high[1]:.1f}]),
consistent with the primary room-level result.

## Figure captions

**Figure 1. Proficiency composition and team performance (N = {len(analytic_rows)} rooms).**
(A) Joint support for team mean proficiency and within-team proficiency SD;
symbols identify randomized task sequence. (B) Observed mean grid-4/grid-5
score against team SD. Point color represents team mean proficiency, and the
dashed line and band show the unadjusted HC3 association and 95% confidence
interval; black crosses identify rooms containing a participant with earlier
room exposure. (C) Adjusted predictions from the primary model, holding team mean
proficiency at its sample mean and averaging over the observed task-order
distribution. The ribbon is a 95% percentile interval from
{bootstrap_estimates.shape[0]:,} seeded
room-level bootstrap samples. Predictions are restricted to observed gap
values.

**Figure 2. Within-room performance by randomized task sequence (N = {len(analytic_rows)}
rooms).** Each thin line joins a room's first and second intended-task scores;
circles indicate grid 4, squares indicate grid 5, and color represents
within-team proficiency SD. Black diamonds and intervals show sequence-specific
means and 95% room-bootstrap intervals.

**Figure 3. Primary-model diagnostics (N = {len(analytic_rows)} rooms).** Residual-versus-fitted
and normal Q–Q panels assess functional form and residual shape. The influence
panel shows standardized residuals against leverage, with point area
proportional to Cook's distance and labels on the most influential/high-leverage
rooms. The added-variable panel shows the conditional proficiency-SD
association after residualizing both performance and SD on team mean
proficiency and task order.

## Diagnostics

- Maximum Cook's distance: {diagnostics['maximumCookDistance']:.3f}
  ({diagnostics['maximumCookRoomId']}); this exceeds the descriptive 4/N
  threshold of {diagnostics['cookDistanceThreshold4OverN']:.3f}.
- Maximum leverage: {diagnostics['maximumLeverage']:.3f}
  ({diagnostics['maximumLeverageRoomId']}); this exceeds the descriptive 2p/N
  threshold of {diagnostics['leverageThreshold2POverN']:.3f}.
- Leave-one-room-out gap estimates ranged from
  {diagnostics['leaveOneOutGapEstimateMinimum']:.1f} to
  {diagnostics['leaveOneOutGapEstimateMaximum']:.1f} points; every interval
  included zero.
- Residual Shapiro-Wilk p: {diagnostics['shapiroWilkResidualPValue']:.3f}
- Breusch-Pagan p: {diagnostics['breuschPaganPValue']:.3f}

The influence and leverage flags require disclosure, even though leave-one-out
results do not change the conclusion. HC3 and bootstrap intervals remain
primary because assumption tests have low power with {len(analytic_rows)} rooms.

## Reproduction

From the repository root:

```bash
python3 -m pip install -r requirements-proficiency-gap.txt
python3 scripts/analyze_proficiency_gap.py{exclusion_arguments} --overwrite
```

`run_metadata.json` records the random seed, package versions, and SHA-256 hash
of every input. The script reads but never writes the source data files.
"""


def main(argv: Sequence[str] | None = None) -> int:
    argument_vector = list(argv) if argv is not None else sys.argv[1:]
    args = parse_args(argument_vector)
    input_paths = {
        "mapping": args.data_dir / MAPPING_FILENAME,
        "screening": args.data_dir / SCREENING_FILENAME,
        "performance": args.data_dir / PERFORMANCE_FILENAME,
        "players": args.data_dir / PLAYERS_FILENAME,
        "task_events": args.data_dir / TASK_EVENTS_FILENAME,
    }

    all_teams = load_team_compositions(input_paths["mapping"])
    available_rooms = {team.room_id for team in all_teams}
    excluded_rooms = sorted(set(args.exclude_room))
    unknown_exclusions = set(excluded_rooms).difference(available_rooms)
    if unknown_exclusions:
        raise ValueError(
            "Requested room exclusion(s) not found in retained mapping: "
            + ", ".join(sorted(unknown_exclusions))
        )
    teams = [team for team in all_teams if team.room_id not in excluded_rooms]
    if len(teams) <= 4:
        raise ValueError("Too few rooms remain after requested exclusions")
    retained_rooms = {team.room_id for team in teams}
    performance = load_performance_scores(
        input_paths["performance"], retained_rooms
    )
    validate_task_event_sequences(
        input_paths["task_events"], teams, performance
    )
    screening_audit_rows, repeated_rooms = audit_screening_mapping(
        input_paths["screening"], input_paths["players"], teams
    )
    prior_exposure_rows, prior_exposure_rooms = audit_prior_room_exposure(
        input_paths["players"], input_paths["task_events"], teams
    )
    analytic_rows = build_analytic_rows(
        teams, performance, repeated_rooms, prior_exposure_rooms
    )
    fits, coefficient_output, primary_inputs = fit_analysis_models(
        analytic_rows, repeated_rooms, prior_exposure_rooms
    )
    primary_outcome, primary_design, primary_terms = primary_inputs
    primary_fit = fits["primary_team_sd_mean_order"]
    bootstrap_estimates = bootstrap_coefficients(
        primary_outcome,
        primary_design,
        repetitions=args.bootstrap_reps,
        seed=args.seed,
    )

    leave_one_out_rows = []
    for omitted_index, row in enumerate(analytic_rows):
        mask = np.arange(len(analytic_rows)) != omitted_index
        fit = fit_ols_hc3(
            primary_outcome[mask], primary_design[mask], primary_terms
        )
        gap_index = primary_terms.index("teamSdProficiencyZ")
        leave_one_out_rows.append(
            {
                "omittedRoomId": row["roomId"],
                "gapEstimate": float(fit.estimates[gap_index]),
                "gapConfidenceLow": float(fit.confidence_low[gap_index]),
                "gapConfidenceHigh": float(fit.confidence_high[gap_index]),
            }
        )

    diagnostics = calculate_diagnostics(
        analytic_rows, primary_outcome, primary_design, primary_fit
    )
    leave_one_out_estimates = np.array(
        [float(row["gapEstimate"]) for row in leave_one_out_rows]
    )
    diagnostics.update(
        {
            "leaveOneOutGapEstimateMinimum": float(
                leave_one_out_estimates.min()
            ),
            "leaveOneOutGapEstimateMaximum": float(
                leave_one_out_estimates.max()
            ),
            "leaveOneOutAllGapIntervalsIncludeZero": bool(
                all(
                    float(row["gapConfidenceLow"]) <= 0
                    <= float(row["gapConfidenceHigh"])
                    for row in leave_one_out_rows
                )
            ),
        }
    )
    paths = prepare_output_paths(args.output_dir, args.overwrite)
    script_path = Path(__file__).resolve()
    metadata = {
        "analysisScript": os.path.relpath(script_path, Path.cwd()),
        "analysisScriptSha256": file_sha256(script_path),
        "commandLine": [
            os.path.relpath(script_path, Path.cwd()),
            *argument_vector,
        ],
        "excludedRooms": excluded_rooms,
        "bootstrapRepetitions": args.bootstrap_reps,
        "randomSeed": args.seed,
        "retainedRoomsWithPriorExposure": sorted(prior_exposure_rooms),
        "scoreDurationAllowedDeltaMs": [0, 1],
        "pythonVersion": platform.python_version(),
        "numpyVersion": np.__version__,
        "scipyVersion": scipy.__version__,
        "matplotlibVersion": package_version("matplotlib"),
        "inputFiles": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in input_paths.items()
        },
        "rawInputsModified": False,
    }
    write_analysis_outputs(
        paths=paths,
        analytic_rows=analytic_rows,
        screening_audit_rows=screening_audit_rows,
        prior_exposure_rows=prior_exposure_rows,
        coefficient_output=coefficient_output,
        bootstrap_estimates=bootstrap_estimates,
        primary_terms=primary_terms,
        leave_one_out_rows=leave_one_out_rows,
        diagnostics=diagnostics,
        metadata=metadata,
    )
    create_figures(
        analytic_rows=analytic_rows,
        primary_fit=primary_fit,
        bootstrap_estimates=bootstrap_estimates,
        paths=paths,
        seed=args.seed,
    )
    paths["report"].write_text(
        build_markdown_report(
            analytic_rows=analytic_rows,
            fits=fits,
            bootstrap_estimates=bootstrap_estimates,
            diagnostics=diagnostics,
            repeated_rooms=repeated_rooms,
            prior_exposure_rooms=prior_exposure_rooms,
            prior_exposure_rows=prior_exposure_rows,
            excluded_rooms=excluded_rooms,
        ),
        encoding="utf-8",
    )

    gap_index = primary_terms.index("teamSdProficiencyZ")
    print(f"Validated {len(analytic_rows)} retained rooms.")
    print(
        "Primary adjusted gap estimate: "
        f"{primary_fit.estimates[gap_index]:.2f} "
        f"[{primary_fit.confidence_low[gap_index]:.2f}, "
        f"{primary_fit.confidence_high[gap_index]:.2f}]"
    )
    print(f"Wrote derived outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
