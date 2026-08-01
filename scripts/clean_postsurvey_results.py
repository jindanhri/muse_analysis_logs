#!/usr/bin/env python3
"""Join long-form postsurvey responses to rooms and write one row per participant.

Usage:
    python scripts/clean_postsurvey_results.py \
        POSTSURVEY_CSV ACTUAL_PLAYERS_CSV OUTPUT_CSV
    python scripts/clean_postsurvey_results.py \
        POSTSURVEY_CSV ACTUAL_PLAYERS_CSV OUTPUT_CSV --overwrite
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, Optional


POSTSURVEY_REQUIRED_FIELDS = ["participantId", "surveyId", "item", "value"]
RESERVED_OUTPUT_FIELDS = {"roomId", "participantId"}
PLAYER_FIELDS = [f"player{number}ParticipantId" for number in range(1, 5)]
ACTUAL_PLAYERS_REQUIRED_FIELDS = [
    "roomId",
    "taskStartTime",
    *PLAYER_FIELDS,
    "extraPlayers",
]


@dataclass(frozen=True)
class RoomMembership:
    participant_id: str
    room_id: str
    numeric_task_start: Optional[Decimal]
    raw_task_start: str
    room_order: int
    player_order: int


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pivot postsurvey items into participant rows and attach room IDs "
            "from actual_players_by_room.csv."
        )
    )
    parser.add_argument(
        "postsurvey_csv",
        type=Path,
        help="Long-form CSV with participantId, surveyId, item, and value columns.",
    )
    parser.add_argument(
        "actual_players_csv",
        type=Path,
        help="Room-level actual_players_by_room.csv input.",
    )
    parser.add_argument(
        "output_csv",
        type=Path,
        help="Destination for the wide postsurvey CSV.",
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
        rows = list(reader)

    return fieldnames, rows


def require_fields(
    fieldnames: Iterable[str], required_fields: Iterable[str], label: str
) -> None:
    available = set(fieldnames)
    missing = [field for field in required_fields if field not in available]
    if missing:
        raise ValueError(
            f"{label} CSV is missing required column(s): {', '.join(missing)}"
        )


def load_postsurvey(
    path: Path,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    fieldnames, rows = read_csv_rows(path, "Postsurvey")
    require_fields(fieldnames, POSTSURVEY_REQUIRED_FIELDS, "Postsurvey")
    if not rows:
        raise ValueError(f"Postsurvey CSV has no response rows: {path}")

    responses_by_participant: dict[str, dict[str, str]] = {}
    item_order: list[str] = []
    seen_items: set[str] = set()
    survey_ids: set[str] = set()

    for row_number, row in enumerate(rows, start=2):
        participant_id = clean_cell(row.get("participantId"))
        survey_id = clean_cell(row.get("surveyId"))
        item = clean_cell(row.get("item"))
        value = clean_cell(row.get("value"))

        if not participant_id:
            raise ValueError(
                f"Postsurvey CSV row {row_number} has a blank participantId."
            )
        if not survey_id:
            raise ValueError(f"Postsurvey CSV row {row_number} has a blank surveyId.")
        if not item:
            raise ValueError(f"Postsurvey CSV row {row_number} has a blank item.")
        if item in RESERVED_OUTPUT_FIELDS:
            raise ValueError(
                f"Postsurvey CSV row {row_number} uses reserved item name {item!r}."
            )

        survey_ids.add(survey_id)
        participant_responses = responses_by_participant.setdefault(
            participant_id, {}
        )
        if item in participant_responses:
            raise ValueError(
                "Postsurvey CSV contains duplicate response for "
                f"participantId={participant_id!r}, item={item!r}."
            )
        participant_responses[item] = value

        if item not in seen_items:
            seen_items.add(item)
            item_order.append(item)

    if len(survey_ids) != 1:
        raise ValueError(
            "Postsurvey CSV must contain exactly one surveyId; found: "
            + ", ".join(sorted(survey_ids))
        )

    return responses_by_participant, item_order


def parse_task_start(value: object) -> tuple[str, Optional[Decimal]]:
    raw_value = clean_cell(value)
    if not raw_value:
        return raw_value, None

    try:
        numeric_value = Decimal(raw_value)
    except InvalidOperation:
        return raw_value, None

    if not numeric_value.is_finite():
        return raw_value, None
    return raw_value, numeric_value


def parse_extra_players(
    value: object, row_number: int
) -> list[tuple[str, str]]:
    raw_value = clean_cell(value)
    if not raw_value:
        return []

    parsed: list[tuple[str, str]] = []
    for raw_entry in raw_value.split(";"):
        entry = raw_entry.strip()
        participant_id, separator, session_id = entry.partition(":")
        participant_id = participant_id.strip()
        session_id = session_id.strip()
        if (
            not entry
            or not separator
            or entry.count(":") != 1
            or not participant_id
            or not session_id
        ):
            raise ValueError(
                "Actual players CSV row "
                f"{row_number} has malformed extraPlayers entry {raw_entry!r}; "
                "expected participantId:sessionId."
            )
        parsed.append((participant_id, session_id))
    return parsed


def load_room_memberships(path: Path) -> dict[str, RoomMembership]:
    fieldnames, rows = read_csv_rows(path, "Actual players")
    require_fields(fieldnames, ACTUAL_PLAYERS_REQUIRED_FIELDS, "Actual players")
    if not rows:
        raise ValueError(f"Actual players CSV has no room rows: {path}")

    memberships_by_participant: dict[str, list[RoomMembership]] = {}
    seen_room_ids: set[str] = set()

    for room_order, row in enumerate(rows):
        row_number = room_order + 2
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(
                f"Actual players CSV row {row_number} has a blank roomId."
            )
        if room_id in seen_room_ids:
            raise ValueError(
                f"Actual players CSV contains duplicate roomId {room_id!r}."
            )
        seen_room_ids.add(room_id)

        raw_task_start, numeric_task_start = parse_task_start(
            row.get("taskStartTime")
        )

        participant_ids = [clean_cell(row.get(field)) for field in PLAYER_FIELDS]
        participant_ids.extend(
            participant_id
            for participant_id, _ in parse_extra_players(
                row.get("extraPlayers"), row_number
            )
        )

        seen_in_room: set[str] = set()
        for player_order, participant_id in enumerate(participant_ids):
            if not participant_id:
                continue
            if participant_id in seen_in_room:
                raise ValueError(
                    f"Actual players CSV row {row_number} lists participant "
                    f"{participant_id!r} more than once."
                )
            seen_in_room.add(participant_id)
            memberships_by_participant.setdefault(participant_id, []).append(
                RoomMembership(
                    participant_id=participant_id,
                    room_id=room_id,
                    numeric_task_start=numeric_task_start,
                    raw_task_start=raw_task_start,
                    room_order=room_order,
                    player_order=player_order,
                )
            )

    selected_memberships: dict[str, RoomMembership] = {}
    for participant_id, memberships in memberships_by_participant.items():
        if len(memberships) == 1:
            selected_memberships[participant_id] = memberships[0]
            continue

        if any(membership.numeric_task_start is None for membership in memberships):
            candidates = ", ".join(
                f"{membership.room_id}={membership.raw_task_start!r}"
                for membership in memberships
            )
            raise ValueError(
                f"Participant {participant_id!r} appears in multiple rooms, but "
                f"taskStartTime cannot disambiguate them: {candidates}."
            )

        latest_time = max(
            membership.numeric_task_start for membership in memberships
        )
        latest_memberships = [
            membership
            for membership in memberships
            if membership.numeric_task_start == latest_time
        ]
        if len(latest_memberships) != 1:
            tied_rooms = ", ".join(
                membership.room_id for membership in latest_memberships
            )
            raise ValueError(
                f"Participant {participant_id!r} appears in multiple rooms with "
                f"the same latest taskStartTime: {tied_rooms}."
            )

        selected = latest_memberships[0]
        discarded_rooms = ", ".join(
            membership.room_id
            for membership in memberships
            if membership is not selected
        )
        print(
            f"Warning: participant {participant_id} appears in multiple rooms; "
            f"selected latest room {selected.room_id} and discarded "
            f"{discarded_rooms}.",
            file=sys.stderr,
        )
        selected_memberships[participant_id] = selected

    return selected_memberships


def build_output_rows(
    responses_by_participant: dict[str, dict[str, str]],
    item_order: list[str],
    memberships: dict[str, RoomMembership],
) -> list[dict[str, str]]:
    unmatched_participants = [
        participant_id
        for participant_id in responses_by_participant
        if participant_id not in memberships
    ]
    if unmatched_participants:
        raise ValueError(
            "Postsurvey participant(s) have no room mapping: "
            + ", ".join(unmatched_participants)
        )

    participant_order = sorted(
        responses_by_participant,
        key=lambda participant_id: (
            memberships[participant_id].room_order,
            memberships[participant_id].player_order,
            participant_id,
        ),
    )

    output_rows: list[dict[str, str]] = []
    for participant_id in participant_order:
        responses = responses_by_participant[participant_id]
        output_row = {
            "roomId": memberships[participant_id].room_id,
            "participantId": participant_id,
        }
        output_row.update({item: responses.get(item, "") for item in item_order})
        output_rows.append(output_row)
    return output_rows


def ensure_output_can_be_written(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def write_output_csv(
    output_path: Path,
    item_order: list[str],
    rows: Iterable[dict[str, str]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["roomId", "participantId", *item_order],
        )
        writer.writeheader()
        writer.writerows(rows)


def clean_file(
    postsurvey_path: Path,
    actual_players_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> tuple[Path, int]:
    responses_by_participant, item_order = load_postsurvey(postsurvey_path)
    memberships = load_room_memberships(actual_players_path)
    output_rows = build_output_rows(
        responses_by_participant,
        item_order,
        memberships,
    )

    ensure_output_can_be_written(output_path, overwrite=overwrite)
    write_output_csv(output_path, item_order, output_rows)
    return output_path, len(output_rows)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    output_path, participant_count = clean_file(
        postsurvey_path=args.postsurvey_csv,
        actual_players_path=args.actual_players_csv,
        output_path=args.output_csv,
        overwrite=args.overwrite,
    )
    print(f"Wrote {participant_count} participant row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
