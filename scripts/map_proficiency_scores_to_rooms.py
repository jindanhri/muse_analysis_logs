#!/usr/bin/env python3
"""Add individual proficiency scores to an actual-players-by-room CSV.

For each player in a group room, the latest individual score at or before the
group taskStartTime is used as that player's proficiency score.

Usage:
    python3 scripts/map_proficiency_scores_to_rooms.py \
        GAME_SCORES_CSV ACTUAL_PLAYERS_CSV OUTPUT_CSV
    python3 scripts/map_proficiency_scores_to_rooms.py \
        GAME_SCORES_CSV ACTUAL_PLAYERS_CSV OUTPUT_CSV --overwrite
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, NamedTuple

PLAYER_NUMBERS = range(1, 5)
PLAYER_ID_FIELDS = [f"player{number}ParticipantId" for number in PLAYER_NUMBERS]
PLAYER_SESSION_FIELDS = [f"player{number}SessionId" for number in PLAYER_NUMBERS]
PLAYER_SCORE_FIELDS = [
    f"player{number}ProficiencyScore" for number in PLAYER_NUMBERS
]
GAME_SCORE_REQUIRED_FIELDS = ["participantId", "timestamp", "score"]
ACTUAL_PLAYER_REQUIRED_FIELDS = [
    "roomId",
    "taskStartTime",
    *PLAYER_ID_FIELDS,
    "extraPlayers",
]
EXTRA_SCORE_FIELD = "extraPlayerProficiencyScores"


class ScoreEvent(NamedTuple):
    timestamp: Decimal
    score: str
    row_order: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Map individual game scores to each participant in group rooms."
        )
    )
    parser.add_argument(
        "game_scores_csv",
        type=Path,
        help="Individual game_scores.csv with participantId, timestamp, and score.",
    )
    parser.add_argument(
        "actual_players_csv",
        type=Path,
        help="Group actual_players_by_room.csv input.",
    )
    parser.add_argument(
        "output_csv",
        type=Path,
        help="Destination for the enriched room-player CSV.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output CSV if it already exists.",
    )
    return parser.parse_args(argv)


def clean_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def read_csv_rows(path: Path, label: str) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"{label} CSV has no header: {path}")
        fieldnames = [clean_cell(field) for field in reader.fieldnames]
        if any(not field for field in fieldnames):
            raise ValueError(f"{label} CSV contains a blank header: {path}")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"{label} CSV contains duplicate headers: {path}")
        reader.fieldnames = fieldnames
        return fieldnames, list(reader)


def require_fields(
    fieldnames: Iterable[str],
    required_fields: Iterable[str],
    label: str,
) -> None:
    available = set(fieldnames)
    missing = [field for field in required_fields if field not in available]
    if missing:
        raise ValueError(
            f"{label} CSV is missing required column(s): {', '.join(missing)}"
        )


def parse_timestamp(value: object, label: str) -> Decimal:
    raw_value = clean_cell(value)
    try:
        timestamp = Decimal(raw_value)
    except InvalidOperation as error:
        raise ValueError(f"{label} must be a numeric timestamp; found {raw_value!r}.") from error
    if not timestamp.is_finite():
        raise ValueError(f"{label} must be a finite timestamp; found {raw_value!r}.")
    return timestamp


def load_scores(path: Path) -> dict[str, list[ScoreEvent]]:
    fieldnames, rows = read_csv_rows(path, "Game scores")
    require_fields(fieldnames, GAME_SCORE_REQUIRED_FIELDS, "Game scores")

    scores_by_participant: dict[str, list[ScoreEvent]] = defaultdict(list)
    for row_order, row in enumerate(rows):
        row_number = row_order + 2
        participant_id = clean_cell(row.get("participantId"))
        score = clean_cell(row.get("score"))
        if not participant_id:
            raise ValueError(
                f"Game scores CSV row {row_number} has a blank participantId."
            )
        if not score:
            raise ValueError(f"Game scores CSV row {row_number} has a blank score.")

        scores_by_participant[participant_id].append(
            ScoreEvent(
                timestamp=parse_timestamp(
                    row.get("timestamp"),
                    f"Game scores CSV row {row_number} timestamp",
                ),
                score=score,
                row_order=row_order,
            )
        )

    for score_events in scores_by_participant.values():
        score_events.sort(key=lambda event: (event.timestamp, event.row_order))
    return dict(scores_by_participant)


def parse_extra_participant_ids(value: object, row_number: int) -> list[str]:
    raw_value = clean_cell(value)
    if not raw_value:
        return []

    participant_ids = []
    for raw_entry in raw_value.split(";"):
        entry = raw_entry.strip()
        participant_id, separator, session_id = entry.partition(":")
        if (
            not entry
            or not separator
            or entry.count(":") != 1
            or not participant_id.strip()
            or not session_id.strip()
        ):
            raise ValueError(
                "Actual players CSV row "
                f"{row_number} has malformed extraPlayers entry {raw_entry!r}; "
                "expected participantId:sessionId."
            )
        participant_ids.append(participant_id.strip())
    return participant_ids


def select_proficiency_score(
    participant_id: str,
    room_id: str,
    task_start: Decimal,
    scores_by_participant: dict[str, list[ScoreEvent]],
) -> str:
    eligible_scores = [
        event
        for event in scores_by_participant.get(participant_id, [])
        if event.timestamp <= task_start
    ]
    if not eligible_scores:
        raise ValueError(
            "No individual score at or before taskStartTime for "
            f"participantId={participant_id!r}, roomId={room_id!r}."
        )
    return eligible_scores[-1].score


def build_output_fields(actual_player_fields: Iterable[str]) -> list[str]:
    output_fields = []
    score_field_by_session = dict(zip(PLAYER_SESSION_FIELDS, PLAYER_SCORE_FIELDS))
    for field in actual_player_fields:
        output_fields.append(field)
        if field in score_field_by_session:
            output_fields.append(score_field_by_session[field])
        if field == "extraPlayers":
            output_fields.append(EXTRA_SCORE_FIELD)
    return output_fields


def add_proficiency_scores(
    actual_player_rows: Iterable[dict[str, str]],
    scores_by_participant: dict[str, list[ScoreEvent]],
) -> list[dict[str, str]]:
    enriched_rows = []
    for row_order, source_row in enumerate(actual_player_rows):
        row_number = row_order + 2
        row = dict(source_row)
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(
                f"Actual players CSV row {row_number} has a blank roomId."
            )
        task_start = parse_timestamp(
            row.get("taskStartTime"),
            f"Actual players CSV row {row_number} taskStartTime",
        )

        for player_number in PLAYER_NUMBERS:
            participant_id = clean_cell(
                row.get(f"player{player_number}ParticipantId")
            )
            score_field = f"player{player_number}ProficiencyScore"
            row[score_field] = (
                select_proficiency_score(
                    participant_id,
                    room_id,
                    task_start,
                    scores_by_participant,
                )
                if participant_id
                else ""
            )

        extra_scores = []
        for participant_id in parse_extra_participant_ids(
            row.get("extraPlayers"), row_number
        ):
            score = select_proficiency_score(
                participant_id,
                room_id,
                task_start,
                scores_by_participant,
            )
            extra_scores.append(f"{participant_id}:{score}")
        row[EXTRA_SCORE_FIELD] = ";".join(extra_scores)
        enriched_rows.append(row)
    return enriched_rows


def ensure_output_can_be_written(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def write_csv(
    output_path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, str]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def map_file(
    game_scores_path: Path,
    actual_players_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> tuple[Path, int]:
    scores_by_participant = load_scores(game_scores_path)
    actual_player_fields, actual_player_rows = read_csv_rows(
        actual_players_path, "Actual players"
    )
    require_fields(
        actual_player_fields,
        ACTUAL_PLAYER_REQUIRED_FIELDS,
        "Actual players",
    )
    output_fields = build_output_fields(actual_player_fields)
    enriched_rows = add_proficiency_scores(
        actual_player_rows,
        scores_by_participant,
    )

    ensure_output_can_be_written(output_path, overwrite=overwrite)
    write_csv(output_path, output_fields, enriched_rows)
    return output_path, len(enriched_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, room_count = map_file(
        game_scores_path=args.game_scores_csv,
        actual_players_path=args.actual_players_csv,
        output_path=args.output_csv,
        overwrite=args.overwrite,
    )
    print(f"Wrote {room_count} room row(s) with proficiency scores: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
