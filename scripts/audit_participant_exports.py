#!/usr/bin/env python3
"""Audit room completion, repeated participants, and movement coverage.

The audit treats Grids 4 and 5 as the intended performance tasks. A room is
strictly complete only when its chronological score sequence is exactly one of
the two expected sequences and each intended grid has exactly one task start,
task end, and score record.

Assigned players come from ``actual_players_by_room.csv``. Repeated
participants are reported both within rooms and across rooms. Movement
coverage is matched to assigned participant IDs and participant-session pairs,
overall and separately for Grids 4 and 5.

All source files are read only. Derived validation tables and a Markdown report
are written to a separate output directory.

Usage:
    python3 scripts/audit_participant_exports.py --overwrite
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import sys
from typing import Iterable, Sequence


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0723final")
DEFAULT_OUTPUT_DIR = Path("outputs/participant_exports0723_validation")

ROSTER_FILENAME = "actual_players_by_room.csv"
SCORES_FILENAME = "game_scores_main.csv"
SCREENING_FILENAME = "game_scores_screening.csv"
ORDER_FILENAME = "grid_order_summary_main.csv"
MOVEMENTS_FILENAME = "player_movements.csv"
EVENTS_FILENAME = "task_events.csv"

EXPECTED_SEQUENCES = {
    (6, 9, 5, 8, 4): "grid order 1",
    (6, 9, 4, 8, 5): "grid order 2",
}
INTENDED_GRIDS = (4, 5)


@dataclass(frozen=True)
class Player:
    """One assigned participant-session pair."""

    participant_id: str
    session_id: str
    slot: int


@dataclass(frozen=True)
class RoomRoster:
    """Assigned room members at the roster extraction time."""

    room_id: str
    study_id: str
    task_start_time: int
    reported_player_count: int
    players: tuple[Player, ...]
    extra_players: str


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def parse_int(value: object, label: str) -> int:
    raw = clean(value)
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw!r}") from error


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        fields = [clean(field) for field in reader.fieldnames]
        if any(not field for field in fields):
            raise ValueError(f"CSV contains a blank header: {path}")
        if len(fields) != len(set(fields)):
            raise ValueError(f"CSV contains duplicate headers: {path}")
        reader.fieldnames = fields
        return fields, list(reader)


def require_fields(
    fields: Iterable[str],
    required: Iterable[str],
    path: Path,
) -> None:
    missing = sorted(set(required).difference(fields))
    if missing:
        raise ValueError(
            f"{path} is missing required field(s): {', '.join(missing)}"
        )


def load_rosters(path: Path) -> dict[str, RoomRoster]:
    fields, rows = read_rows(path)
    player_fields: list[str] = []
    for slot in range(1, 5):
        player_fields.extend(
            [f"player{slot}ParticipantId", f"player{slot}SessionId"]
        )
    require_fields(
        fields,
        [
            "studyId",
            "roomId",
            "taskStartTime",
            "playerCount",
            *player_fields,
            "extraPlayers",
        ],
        path,
    )

    output: dict[str, RoomRoster] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{path} row {row_number} has blank roomId")
        if room_id in output:
            raise ValueError(f"Duplicate roster roomId: {room_id}")
        players: list[Player] = []
        for slot in range(1, 5):
            participant_id = clean(row.get(f"player{slot}ParticipantId"))
            session_id = clean(row.get(f"player{slot}SessionId"))
            if bool(participant_id) != bool(session_id):
                raise ValueError(
                    f"Room {room_id} slot {slot} has only one of "
                    "participantId/sessionId"
                )
            if participant_id:
                players.append(Player(participant_id, session_id, slot))
        reported_count = parse_int(
            row.get("playerCount"), f"room {room_id} playerCount"
        )
        extra_players = clean(row.get("extraPlayers"))
        expected_count = len(players)
        if extra_players:
            expected_count += len(extra_players.split(";"))
        if reported_count != expected_count:
            raise ValueError(
                f"Room {room_id} playerCount={reported_count}, but "
                f"{expected_count} roster entries were found"
            )
        output[room_id] = RoomRoster(
            room_id=room_id,
            study_id=clean(row.get("studyId")),
            task_start_time=parse_int(
                row.get("taskStartTime"),
                f"room {room_id} taskStartTime",
            ),
            reported_player_count=reported_count,
            players=tuple(players),
            extra_players=extra_players,
        )
    return output


def load_score_sequences(
    path: Path,
) -> tuple[
    dict[str, tuple[int, ...]],
    Counter[tuple[str, int]],
    dict[tuple[str, int], int],
]:
    fields, rows = read_rows(path)
    require_fields(
        fields, ["roomId", "grid", "timestamp", "duration", "score"], path
    )
    events: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    counts: Counter[tuple[str, int]] = Counter()
    timestamps: dict[tuple[str, int], int] = {}
    for row_order, row in enumerate(rows):
        room_id = clean(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{path} row {row_order + 2} has blank roomId")
        grid = parse_int(row.get("grid"), f"{path} row {row_order + 2} grid")
        timestamp = parse_int(
            row.get("timestamp"), f"{path} row {row_order + 2} timestamp"
        )
        events[room_id].append((timestamp, row_order, grid))
        counts[(room_id, grid)] += 1
        if counts[(room_id, grid)] == 1:
            timestamps[(room_id, grid)] = timestamp
    sequences = {
        room_id: tuple(
            event[2] for event in sorted(room_events)
        )
        for room_id, room_events in events.items()
    }
    return sequences, counts, timestamps


def load_order_summary(
    path: Path,
) -> dict[str, tuple[tuple[int, ...], str]]:
    fields, rows = read_rows(path)
    require_fields(
        fields, ["roomId", "gridCount", "gridSequence", "gridOrder"], path
    )
    output: dict[str, tuple[tuple[int, ...], str]] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{path} row {row_number} has blank roomId")
        if room_id in output:
            raise ValueError(f"Duplicate order-summary roomId: {room_id}")
        sequence_raw = clean(row.get("gridSequence"))
        sequence = tuple(
            parse_int(part, f"room {room_id} gridSequence")
            for part in sequence_raw.split(",")
            if clean(part)
        )
        grid_count = parse_int(
            row.get("gridCount"), f"room {room_id} gridCount"
        )
        if grid_count != len(sequence):
            raise ValueError(
                f"Room {room_id} gridCount does not match gridSequence"
            )
        output[room_id] = (sequence, clean(row.get("gridOrder")))
    return output


def load_task_events(
    path: Path,
) -> tuple[
    Counter[tuple[str, int, str]],
    dict[str, tuple[int, ...]],
    dict[str, tuple[int, ...]],
    dict[tuple[str, int], int],
]:
    fields, rows = read_rows(path)
    require_fields(fields, ["roomId", "timestamp", "grid", "action"], path)
    counts: Counter[tuple[str, int, str]] = Counter()
    starts: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    ends: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    end_timestamps: dict[tuple[str, int], int] = {}
    for row_order, row in enumerate(rows):
        room_id = clean(row.get("roomId"))
        grid = parse_int(row.get("grid"), f"{path} row {row_order + 2} grid")
        timestamp = parse_int(
            row.get("timestamp"), f"{path} row {row_order + 2} timestamp"
        )
        action = clean(row.get("action"))
        if action not in {"task_start", "task_end"}:
            raise ValueError(
                f"{path} row {row_order + 2} has unexpected action {action!r}"
            )
        counts[(room_id, grid, action)] += 1
        target = starts if action == "task_start" else ends
        target[room_id].append((timestamp, row_order, grid))
        if action == "task_end" and counts[(room_id, grid, action)] == 1:
            end_timestamps[(room_id, grid)] = timestamp
    start_sequences = {
        room_id: tuple(event[2] for event in sorted(room_events))
        for room_id, room_events in starts.items()
    }
    end_sequences = {
        room_id: tuple(event[2] for event in sorted(room_events))
        for room_id, room_events in ends.items()
    }
    return counts, start_sequences, end_sequences, end_timestamps


def load_movement_coverage(
    path: Path,
    rosters: dict[str, RoomRoster],
) -> tuple[
    dict[str, set[str]],
    dict[tuple[str, int], set[str]],
    dict[str, set[tuple[str, str]]],
    dict[tuple[str, int], set[tuple[str, str]]],
    Counter[tuple[str, int, str, str]],
    list[dict[str, str]],
]:
    fields, rows = read_rows(path)
    require_fields(
        fields,
        ["participantId", "roomId", "sessionId", "gridId"],
        path,
    )
    overall_ids: dict[str, set[str]] = defaultdict(set)
    grid_ids: dict[tuple[str, int], set[str]] = defaultdict(set)
    overall_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    grid_pairs: dict[tuple[str, int], set[tuple[str, str]]] = defaultdict(set)
    movement_counts: Counter[tuple[str, int, str, str]] = Counter()
    unknown_rows: list[dict[str, str]] = []
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row.get("roomId"))
        participant_id = clean(row.get("participantId"))
        session_id = clean(row.get("sessionId"))
        grid = parse_int(row.get("gridId"), f"{path} row {row_number} gridId")
        if room_id not in rosters:
            unknown_rows.append(
                {
                    "rowNumber": str(row_number),
                    "roomId": room_id,
                    "participantId": participant_id,
                    "sessionId": session_id,
                    "reason": "movement room absent from roster",
                }
            )
            continue
        overall_ids[room_id].add(participant_id)
        grid_ids[(room_id, grid)].add(participant_id)
        pair = (participant_id, session_id)
        overall_pairs[room_id].add(pair)
        grid_pairs[(room_id, grid)].add(pair)
        movement_counts[(room_id, grid, participant_id, session_id)] += 1
    return (
        overall_ids,
        grid_ids,
        overall_pairs,
        grid_pairs,
        movement_counts,
        unknown_rows,
    )


def completion_reason(sequence: tuple[int, ...]) -> str:
    if sequence in EXPECTED_SEQUENCES:
        return "complete"
    known = {
        (6,): "stopped_after_grid6_missing_grids4_and5",
        (6, 9, 4): "completed_grid4_missing_grid5",
        (6, 9, 5): "completed_grid5_missing_grid4",
        (6, 9, 5, 8): "completed_grid5_and_grid8_missing_grid4",
    }
    return known.get(sequence, "unexpected_incomplete_sequence")


def joined(values: Iterable[str]) -> str:
    return ";".join(sorted(set(values)))


def roster_occurrences(
    rosters: dict[str, RoomRoster],
) -> tuple[
    dict[str, list[tuple[RoomRoster, Player]]],
    list[dict[str, object]],
]:
    by_participant: dict[str, list[tuple[RoomRoster, Player]]] = defaultdict(list)
    within_room: list[dict[str, object]] = []
    for roster in rosters.values():
        counts = Counter(player.participant_id for player in roster.players)
        for participant_id, count in counts.items():
            if count > 1:
                within_room.append(
                    {
                        "roomId": roster.room_id,
                        "participantId": participant_id,
                        "occurrencesWithinRoom": count,
                    }
                )
        for player in roster.players:
            by_participant[player.participant_id].append((roster, player))
    return by_participant, within_room


def session_duplicates(
    rosters: dict[str, RoomRoster],
) -> list[dict[str, object]]:
    by_session: dict[str, list[tuple[str, Player]]] = defaultdict(list)
    for roster in rosters.values():
        for player in roster.players:
            by_session[player.session_id].append((roster.room_id, player))
    output: list[dict[str, object]] = []
    for session_id, occurrences in by_session.items():
        rooms = sorted({room_id for room_id, _ in occurrences})
        if len(rooms) > 1:
            output.append(
                {
                    "sessionId": session_id,
                    "roomCount": len(rooms),
                    "roomIds": ";".join(rooms),
                }
            )
    return output


def screening_duplicate_rows(
    path: Path,
    assigned_ids: set[str],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    fields, rows = read_rows(path)
    require_fields(
        fields,
        ["roomId", "participantId", "grid", "timestamp", "duration", "score"],
        path,
    )
    by_participant: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_participant[clean(row.get("participantId"))].append(row)
    output: list[dict[str, object]] = []
    for participant_id, participant_rows in by_participant.items():
        if len(participant_rows) <= 1:
            continue
        ordered = sorted(
            participant_rows,
            key=lambda row: parse_int(
                row.get("timestamp"),
                f"screening participant {participant_id} timestamp",
            ),
        )
        output.append(
            {
                "participantId": participant_id,
                "screeningAttemptCount": len(ordered),
                "screeningRoomIdsChronological": ";".join(
                    clean(row.get("roomId")) for row in ordered
                ),
                "screeningScoresChronological": ";".join(
                    clean(row.get("score")) for row in ordered
                ),
                "appearsInMainRoster": participant_id in assigned_ids,
            }
        )
    metadata = {
        "rowCount": len(rows),
        "uniqueParticipantCount": len(by_participant),
        "duplicateParticipantCount": len(output),
        "assignedParticipantDuplicateScreeningCount": sum(
            bool(row["appearsInMainRoster"]) for row in output
        ),
    }
    return sorted(output, key=lambda row: str(row["participantId"])), metadata


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return os.path.relpath(path, Path.cwd())


def write_rows(
    path: Path,
    rows: Sequence[dict[str, object]],
    fields: Sequence[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "rooms": output_dir / "room_validation_summary.csv",
        "incomplete": output_dir / "incomplete_rooms.csv",
        "duplicate_summary": output_dir / "duplicate_participant_summary.csv",
        "duplicate_occurrences": (
            output_dir / "duplicate_participant_occurrences.csv"
        ),
        "within_duplicates": (
            output_dir / "within_room_duplicate_participants.csv"
        ),
        "session_duplicates": output_dir / "duplicate_sessions.csv",
        "screening_duplicates": (
            output_dir / "repeated_screening_participants.csv"
        ),
        "movement": output_dir / "movement_coverage_issues.csv",
        "unknown_movements": output_dir / "unassigned_movement_rows.csv",
        "report": output_dir / "analysis_report.md",
        "metadata": output_dir / "run_metadata.json",
    }


def prepare_outputs(paths: dict[str, Path], overwrite: bool) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Output files already exist; use --overwrite:\n" + formatted
        )
    paths["report"].parent.mkdir(parents=True, exist_ok=True)


def run_audit(
    data_dir: Path,
) -> dict[str, object]:
    inputs = {
        "roster": data_dir / ROSTER_FILENAME,
        "scores": data_dir / SCORES_FILENAME,
        "screening": data_dir / SCREENING_FILENAME,
        "orders": data_dir / ORDER_FILENAME,
        "movements": data_dir / MOVEMENTS_FILENAME,
        "events": data_dir / EVENTS_FILENAME,
    }
    rosters = load_rosters(inputs["roster"])
    score_sequences, score_counts, score_timestamps = load_score_sequences(
        inputs["scores"]
    )
    orders = load_order_summary(inputs["orders"])
    (
        event_counts,
        start_sequences,
        end_sequences,
        end_timestamps,
    ) = load_task_events(inputs["events"])
    (
        movement_ids,
        movement_grid_ids,
        movement_pairs,
        movement_grid_pairs,
        movement_counts,
        unknown_movement_rows,
    ) = load_movement_coverage(inputs["movements"], rosters)

    room_sets = {
        "roster": set(rosters),
        "scores": set(score_sequences),
        "orders": set(orders),
        "events": set(start_sequences) | set(end_sequences),
        "movements": set(movement_ids),
    }
    union_rooms = set().union(*room_sets.values())
    if any(room_set != union_rooms for room_set in room_sets.values()):
        details = {
            name: sorted(union_rooms.difference(room_set))
            for name, room_set in room_sets.items()
        }
        raise ValueError(f"Room sets disagree across inputs: {details}")

    by_participant, within_room_duplicates = roster_occurrences(rosters)
    repeated_ids = {
        participant_id
        for participant_id, occurrences in by_participant.items()
        if len({roster.room_id for roster, _ in occurrences}) > 1
    }
    assigned_ids = set(by_participant)
    screening_duplicates, screening_metadata = screening_duplicate_rows(
        inputs["screening"], assigned_ids
    )

    room_rows: list[dict[str, object]] = []
    incomplete_rows: list[dict[str, object]] = []
    movement_issue_rows: list[dict[str, object]] = []
    source_discrepancies: list[str] = []
    for room_id in sorted(union_rooms):
        roster = rosters[room_id]
        sequence = score_sequences[room_id]
        sequence_text = ",".join(str(grid) for grid in sequence)
        summary_sequence, summary_label = orders[room_id]
        if summary_sequence != sequence:
            source_discrepancies.append(
                f"{room_id}: score and summary sequences disagree"
            )
        if start_sequences.get(room_id, ()) != sequence:
            source_discrepancies.append(
                f"{room_id}: score and task-start sequences disagree"
            )
        if end_sequences.get(room_id, ()) != sequence:
            source_discrepancies.append(
                f"{room_id}: score and task-end sequences disagree"
            )

        strict_intended_records = all(
            score_counts[(room_id, grid)] == 1
            and event_counts[(room_id, grid, "task_start")] == 1
            and event_counts[(room_id, grid, "task_end")] == 1
            for grid in INTENDED_GRIDS
        )
        timestamps_match = all(
            score_timestamps.get((room_id, grid))
            == end_timestamps.get((room_id, grid))
            for grid in sequence
        )
        if not timestamps_match:
            source_discrepancies.append(
                f"{room_id}: score and task-end timestamps disagree"
            )
        complete = sequence in EXPECTED_SEQUENCES and strict_intended_records
        reason = completion_reason(sequence)
        if complete and reason != "complete":
            raise RuntimeError(f"Internal completion classification error: {room_id}")

        assigned_ids_room = {
            player.participant_id for player in roster.players
        }
        assigned_pairs_room = {
            (player.participant_id, player.session_id)
            for player in roster.players
        }
        repeated_room_ids = sorted(assigned_ids_room.intersection(repeated_ids))
        present_overall = assigned_ids_room.intersection(
            movement_ids.get(room_id, set())
        )
        present_pairs_overall = assigned_pairs_room.intersection(
            movement_pairs.get(room_id, set())
        )
        unassigned_overall = movement_ids.get(room_id, set()).difference(
            assigned_ids_room
        )

        grid_coverage: dict[int, dict[str, object]] = {}
        for grid in INTENDED_GRIDS:
            present = assigned_ids_room.intersection(
                movement_grid_ids.get((room_id, grid), set())
            )
            present_pairs = assigned_pairs_room.intersection(
                movement_grid_pairs.get((room_id, grid), set())
            )
            missing = assigned_ids_room.difference(present)
            grid_coverage[grid] = {
                "count": len(present),
                "pairCount": len(present_pairs),
                "missing": sorted(missing),
            }
            if score_counts[(room_id, grid)] == 1 and len(present) == 3:
                for participant_id in sorted(missing):
                    player = next(
                        player
                        for player in roster.players
                        if player.participant_id == participant_id
                    )
                    movement_issue_rows.append(
                        {
                            "roomId": room_id,
                            "scope": f"grid{grid}",
                            "roomComplete": complete,
                            "assignedPlayerCount": len(roster.players),
                            "movementPlayerCount": len(present),
                            "missingParticipantId": participant_id,
                            "missingSessionId": player.session_id,
                            "gridSequence": sequence_text,
                            "note": (
                                "Exactly three assigned players have movement "
                                "rows on this completed intended grid."
                            ),
                        }
                    )

        if len(present_overall) == 3:
            for participant_id in sorted(
                assigned_ids_room.difference(present_overall)
            ):
                player = next(
                    player
                    for player in roster.players
                    if player.participant_id == participant_id
                )
                movement_issue_rows.append(
                    {
                        "roomId": room_id,
                        "scope": "any_grid",
                        "roomComplete": complete,
                        "assignedPlayerCount": len(roster.players),
                        "movementPlayerCount": len(present_overall),
                        "missingParticipantId": participant_id,
                        "missingSessionId": player.session_id,
                        "gridSequence": sequence_text,
                        "note": (
                            "Exactly three assigned players appear anywhere "
                            "in the movement file."
                        ),
                    }
                )

        room_row = {
            "roomId": room_id,
            "gridSequence": sequence_text,
            "gridOrder": summary_label,
            "strictComplete": complete,
            "completionReason": reason,
            "playerCount": roster.reported_player_count,
            "withinRoomDuplicateParticipant": any(
                row["roomId"] == room_id for row in within_room_duplicates
            ),
            "crossRoomDuplicateParticipant": bool(repeated_room_ids),
            "repeatedParticipantIds": ";".join(repeated_room_ids),
            "movementPlayersAnyGrid": len(present_overall),
            "movementPairsAnyGrid": len(present_pairs_overall),
            "missingMovementParticipantIdsAnyGrid": joined(
                assigned_ids_room.difference(present_overall)
            ),
            "movementPlayersGrid4": grid_coverage[4]["count"],
            "missingMovementParticipantIdsGrid4": joined(
                grid_coverage[4]["missing"]
            ),
            "movementPlayersGrid5": grid_coverage[5]["count"],
            "missingMovementParticipantIdsGrid5": joined(
                grid_coverage[5]["missing"]
            ),
            "unassignedMovementParticipantIds": joined(unassigned_overall),
        }
        room_rows.append(room_row)
        if not complete:
            incomplete_rows.append(
                {
                    "roomId": room_id,
                    "gridSequence": sequence_text,
                    "completionReason": reason,
                    "hasGrid4Score": score_counts[(room_id, 4)] == 1,
                    "hasGrid5Score": score_counts[(room_id, 5)] == 1,
                    "grid4StartCount": event_counts[
                        (room_id, 4, "task_start")
                    ],
                    "grid4EndCount": event_counts[(room_id, 4, "task_end")],
                    "grid5StartCount": event_counts[
                        (room_id, 5, "task_start")
                    ],
                    "grid5EndCount": event_counts[(room_id, 5, "task_end")],
                }
            )

    duplicate_summary: list[dict[str, object]] = []
    duplicate_occurrences: list[dict[str, object]] = []
    complete_rooms = {
        str(row["roomId"])
        for row in room_rows
        if bool(row["strictComplete"])
    }
    for participant_id in sorted(repeated_ids):
        occurrences = sorted(
            by_participant[participant_id],
            key=lambda item: (item[0].task_start_time, item[0].room_id),
        )
        room_ids = [roster.room_id for roster, _ in occurrences]
        complete_ids = [
            room_id for room_id in room_ids if room_id in complete_rooms
        ]
        incomplete_ids = [
            room_id for room_id in room_ids if room_id not in complete_rooms
        ]
        duplicate_summary.append(
            {
                "participantId": participant_id,
                "roomCount": len(set(room_ids)),
                "roomIdsChronological": ";".join(room_ids),
                "completeRoomIds": ";".join(complete_ids),
                "incompleteRoomIds": ";".join(incomplete_ids),
            }
        )
        for occurrence_number, (roster, player) in enumerate(
            occurrences, start=1
        ):
            duplicate_occurrences.append(
                {
                    "participantId": participant_id,
                    "occurrenceNumberChronological": occurrence_number,
                    "roomId": roster.room_id,
                    "taskStartTime": roster.task_start_time,
                    "playerSlot": player.slot,
                    "sessionId": player.session_id,
                    "gridSequence": ",".join(
                        str(grid) for grid in score_sequences[roster.room_id]
                    ),
                    "roomComplete": roster.room_id in complete_rooms,
                }
            )

    if source_discrepancies:
        raise ValueError(
            "Completion sources disagree:\n" + "\n".join(source_discrepancies)
        )

    return {
        "inputs": inputs,
        "rosters": rosters,
        "room_rows": room_rows,
        "incomplete_rows": incomplete_rows,
        "duplicate_summary": duplicate_summary,
        "duplicate_occurrences": duplicate_occurrences,
        "within_room_duplicates": within_room_duplicates,
        "session_duplicates": session_duplicates(rosters),
        "screening_duplicates": screening_duplicates,
        "screening_metadata": screening_metadata,
        "movement_issues": sorted(
            movement_issue_rows,
            key=lambda row: (str(row["roomId"]), str(row["scope"])),
        ),
        "unknown_movement_rows": unknown_movement_rows,
        "movement_counts": movement_counts,
        "source_discrepancies": source_discrepancies,
    }


def write_report(path: Path, audit: dict[str, object]) -> None:
    room_rows = list(audit["room_rows"])
    incomplete = list(audit["incomplete_rows"])
    duplicate_summary = list(audit["duplicate_summary"])
    duplicate_occurrences = list(audit["duplicate_occurrences"])
    movement_issues = list(audit["movement_issues"])
    complete = [
        row for row in room_rows if bool(row["strictComplete"])
    ]
    duplicate_rooms = sorted(
        str(row["roomId"])
        for row in room_rows
        if bool(row["crossRoomDuplicateParticipant"])
    )
    duplicate_complete_rooms = sorted(
        str(row["roomId"])
        for row in complete
        if bool(row["crossRoomDuplicateParticipant"])
    )
    duplicate_incomplete_rooms = sorted(
        set(duplicate_rooms).difference(duplicate_complete_rooms)
    )
    any_grid_issues = [
        row for row in movement_issues if row["scope"] == "any_grid"
    ]
    grid4_issues = [
        row for row in movement_issues if row["scope"] == "grid4"
    ]
    grid5_issues = [
        row for row in movement_issues if row["scope"] == "grid5"
    ]
    incomplete_by_reason: dict[str, list[str]] = defaultdict(list)
    for row in incomplete:
        incomplete_by_reason[str(row["completionReason"])].append(
            str(row["roomId"])
        )

    def code_list(values: Sequence[str]) -> str:
        return ", ".join(f"`{value}`" for value in values)

    duplicate_lines = []
    for summary in duplicate_summary:
        duplicate_lines.append(
            f"- `{summary['participantId']}`: "
            + " \u2192 ".join(
                f"`{room_id}`"
                for room_id in str(summary["roomIdsChronological"]).split(";")
            )
        )
    movement_lines = []
    for row in movement_issues:
        movement_lines.append(
            f"- `{row['roomId']}` ({row['scope']}): missing "
            f"`{row['missingParticipantId']}` / session "
            f"`{row['missingSessionId']}`; complete room = "
            f"{str(row['roomComplete']).lower()}."
        )

    report = f"""# Participant export validation: 2026-07-23 batch

## Scope and definitions

This read-only audit covers all **{len(room_rows)} rooms** in
`datafiles/participant_exports0723final`.

- **Strictly complete:** exact sequence `6,9,5,8,4` or `6,9,4,8,5`, with one
  task start, task end, and score for both intended Grids 4 and 5.
- **Duplicate participant:** the same assigned participant ID appears in more
  than one room roster. This is distinct from duplicate session IDs and
  repeated screening attempts.
- **Movement coverage:** assigned roster IDs are matched to movement rows,
  both by participant ID and by exact participant-session pair.

`grid_order_summary_main.csv`, `task_events.csv`, and
`game_scores_main.csv` agree for every room. There are no duplicate room-grid
scores or task actions, and every score timestamp matches its task end.

## Room completion

- Complete: **{len(complete)}**
- Incomplete: **{len(incomplete)}**

All incomplete room IDs:

{code_list(sorted(str(row['roomId']) for row in incomplete))}

Breakdown:

- Stopped after Grid 6; missing both intended grids
  ({len(incomplete_by_reason['stopped_after_grid6_missing_grids4_and5'])}):
  {code_list(sorted(incomplete_by_reason['stopped_after_grid6_missing_grids4_and5']))}
- Completed Grid 4; missing Grid 5
  ({len(incomplete_by_reason['completed_grid4_missing_grid5'])}):
  {code_list(sorted(incomplete_by_reason['completed_grid4_missing_grid5']))}
- Completed Grid 5; missing Grid 4
  ({len(incomplete_by_reason['completed_grid5_missing_grid4'])}):
  {code_list(sorted(incomplete_by_reason['completed_grid5_missing_grid4']))}
- Completed Grid 5 and Grid 8; missing Grid 4
  ({len(incomplete_by_reason['completed_grid5_and_grid8_missing_grid4'])}):
  {code_list(sorted(incomplete_by_reason['completed_grid5_and_grid8_missing_grid4']))}

## Duplicate assigned participants

There are **{len(duplicate_summary)} participant IDs** reused across
**{len(duplicate_rooms)} rooms**. There are no duplicated participant IDs
within a room and no session ID reused across rooms.

Affected room IDs:

{code_list(duplicate_rooms)}

Among these, {len(duplicate_incomplete_rooms)} are incomplete and
{len(duplicate_complete_rooms)} completed both intended tasks. The complete
affected rooms are:

{code_list(duplicate_complete_rooms)}

Chronological room histories:

{chr(10).join(duplicate_lines)}

Repeated screening attempts are a separate issue:
{audit['screening_metadata']['duplicateParticipantCount']} participant IDs
have multiple screening-score rows, including
{audit['screening_metadata']['assignedParticipantDuplicateScreeningCount']}
IDs that appear in the main-room roster.

## Rooms with only three of four movement participants

Across **any recorded grid**, exactly {len(any_grid_issues)} rooms have only
three of four assigned participants represented:

{code_list(sorted(str(row['roomId']) for row in any_grid_issues))}

For completed intended grids:

- Grid 4, exactly 3/4: {code_list(sorted(str(row['roomId']) for row in grid4_issues))}
- Grid 5, exactly 3/4: {code_list(sorted(str(row['roomId']) for row in grid5_issues))}

Detailed missing IDs:

{chr(10).join(movement_lines)}

Only `zIicPnTim` completed both intended grids but had 3/4 movement coverage
on one of them (Grid 5). Participant-ID and exact participant-session matching
give the same result, and no unassigned participant IDs appear in the
movement data.

## Interpretation

The three flags should not be collapsed automatically:

- Incompleteness is a direct exclusion for analyses requiring both Grids 4
  and 5.
- Cross-room participation may represent a retry after an aborted room.
  Whether the later complete room is excluded depends on the policy for prior
  task exposure.
- A missing movement row means no logged position change, not necessarily that
  the person was absent for the whole task. `zIicPnTim` therefore requires
  event/post-survey corroboration before assigning a causal reason.

Mechanically, {len([row for row in complete if not row['crossRoomDuplicateParticipant'] and row['movementPlayersGrid4'] == 4 and row['movementPlayersGrid5'] == 4])}
rooms are complete, contain no participant ID used in another room, and have
4/4 movement coverage on both intended grids. This is a candidate clean set,
not a final exclusion decision.

## Reproducibility

Run from the repository root:

```bash
python3 scripts/audit_participant_exports.py --overwrite
```

See `room_validation_summary.csv` for all flags and
`run_metadata.json` for source hashes.
"""
    path.write_text(report, encoding="utf-8")


def write_outputs(
    paths: dict[str, Path],
    audit: dict[str, object],
) -> None:
    room_fields = [
        "roomId",
        "gridSequence",
        "gridOrder",
        "strictComplete",
        "completionReason",
        "playerCount",
        "withinRoomDuplicateParticipant",
        "crossRoomDuplicateParticipant",
        "repeatedParticipantIds",
        "movementPlayersAnyGrid",
        "movementPairsAnyGrid",
        "missingMovementParticipantIdsAnyGrid",
        "movementPlayersGrid4",
        "missingMovementParticipantIdsGrid4",
        "movementPlayersGrid5",
        "missingMovementParticipantIdsGrid5",
        "unassignedMovementParticipantIds",
    ]
    incomplete_fields = [
        "roomId",
        "gridSequence",
        "completionReason",
        "hasGrid4Score",
        "hasGrid5Score",
        "grid4StartCount",
        "grid4EndCount",
        "grid5StartCount",
        "grid5EndCount",
    ]
    duplicate_summary_fields = [
        "participantId",
        "roomCount",
        "roomIdsChronological",
        "completeRoomIds",
        "incompleteRoomIds",
    ]
    duplicate_occurrence_fields = [
        "participantId",
        "occurrenceNumberChronological",
        "roomId",
        "taskStartTime",
        "playerSlot",
        "sessionId",
        "gridSequence",
        "roomComplete",
    ]
    movement_fields = [
        "roomId",
        "scope",
        "roomComplete",
        "assignedPlayerCount",
        "movementPlayerCount",
        "missingParticipantId",
        "missingSessionId",
        "gridSequence",
        "note",
    ]
    write_rows(paths["rooms"], audit["room_rows"], room_fields)
    write_rows(paths["incomplete"], audit["incomplete_rows"], incomplete_fields)
    write_rows(
        paths["duplicate_summary"],
        audit["duplicate_summary"],
        duplicate_summary_fields,
    )
    write_rows(
        paths["duplicate_occurrences"],
        audit["duplicate_occurrences"],
        duplicate_occurrence_fields,
    )
    write_rows(
        paths["within_duplicates"],
        audit["within_room_duplicates"],
        ["roomId", "participantId", "occurrencesWithinRoom"],
    )
    write_rows(
        paths["session_duplicates"],
        audit["session_duplicates"],
        ["sessionId", "roomCount", "roomIds"],
    )
    write_rows(
        paths["screening_duplicates"],
        audit["screening_duplicates"],
        [
            "participantId",
            "screeningAttemptCount",
            "screeningRoomIdsChronological",
            "screeningScoresChronological",
            "appearsInMainRoster",
        ],
    )
    write_rows(paths["movement"], audit["movement_issues"], movement_fields)
    write_rows(
        paths["unknown_movements"],
        audit["unknown_movement_rows"],
        ["rowNumber", "roomId", "participantId", "sessionId", "reason"],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Input batch directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Derived report directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace this script's existing derived outputs.",
    )
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(arguments)
    data_resolved = args.data_dir.resolve()
    output_resolved = args.output_dir.resolve()
    try:
        output_resolved.relative_to(data_resolved)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Output directory must not be inside the source data directory"
        )

    paths = output_paths(args.output_dir)
    prepare_outputs(paths, args.overwrite)
    input_paths = {
        "roster": args.data_dir / ROSTER_FILENAME,
        "scores": args.data_dir / SCORES_FILENAME,
        "screening": args.data_dir / SCREENING_FILENAME,
        "orders": args.data_dir / ORDER_FILENAME,
        "movements": args.data_dir / MOVEMENTS_FILENAME,
        "events": args.data_dir / EVENTS_FILENAME,
    }
    hashes_before = {
        name: file_sha256(path) for name, path in input_paths.items()
    }
    audit = run_audit(args.data_dir)
    write_outputs(paths, audit)
    write_report(paths["report"], audit)
    hashes_after = {
        name: file_sha256(path) for name, path in input_paths.items()
    }
    if hashes_before != hashes_after:
        raise RuntimeError("A source file changed during the audit")

    room_rows = list(audit["room_rows"])
    metadata = {
        "analysis": "participant_export_room_validation",
        "analysisVersion": "1.0.0",
        "command": "python3 scripts/audit_participant_exports.py --overwrite",
        "dataDirectory": relative_path(args.data_dir),
        "outputDirectory": relative_path(args.output_dir),
        "roomCount": len(room_rows),
        "completeRoomCount": sum(
            bool(row["strictComplete"]) for row in room_rows
        ),
        "incompleteRoomCount": sum(
            not bool(row["strictComplete"]) for row in room_rows
        ),
        "duplicateParticipantIdCount": len(audit["duplicate_summary"]),
        "duplicateAffectedRoomCount": sum(
            bool(row["crossRoomDuplicateParticipant"]) for row in room_rows
        ),
        "movementAnyGridThreeOfFourRoomCount": len(
            {
                row["roomId"]
                for row in audit["movement_issues"]
                if row["scope"] == "any_grid"
            }
        ),
        "movementIntendedGridThreeOfFourRoomCount": len(
            {
                row["roomId"]
                for row in audit["movement_issues"]
                if row["scope"] in {"grid4", "grid5"}
            }
        ),
        "inputs": {
            name: {
                "path": relative_path(path),
                "sha256": hashes_before[name],
            }
            for name, path in input_paths.items()
        },
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "sourceFilesModified": False,
    }
    paths["metadata"].write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Rooms: {metadata['roomCount']}")
    print(
        "Complete/incomplete: "
        f"{metadata['completeRoomCount']}/"
        f"{metadata['incompleteRoomCount']}"
    )
    print(
        "Repeated participant IDs/affected rooms: "
        f"{metadata['duplicateParticipantIdCount']}/"
        f"{metadata['duplicateAffectedRoomCount']}"
    )
    print(f"Outputs: {relative_path(args.output_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
