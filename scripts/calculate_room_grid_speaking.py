"""Summarize reviewed utterances by room, grid, and four-player roster.

Speaking duration is the exact overlap between an utterance and its assigned
task window (``task_overlap_ns``), not the utterance's un-clipped recording
duration.  Ratios use the sum of all four players' retained speaking durations
within the same room-grid as their denominator.

Usage:
    python3 scripts/calculate_room_grid_speaking.py \
        TRANSCRIPT_CSV ACTUAL_PLAYERS_CSV TASK_EVENTS_CSV OUTPUT_DIR \
        [--scope-summary PREVIOUS_SUMMARY_CSV]
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Iterable

NANOSECONDS_PER_SECOND = 1_000_000_000
SUMMARY_FILENAME = "room_grid_speaking_summary.csv"
DEFAULT_GRIDS = ("4", "5", "6")

TRANSCRIPT_REQUIRED_FIELDS = {
    "study_id",
    "study_room_id",
    "room_name",
    "participant_id",
    "publisher_identity",
    "absolute_start_ns",
    "absolute_end_ns",
    "task_grid",
    "task_period_index",
    "task_start_ns",
    "task_end_ns",
    "task_overlap_ns",
    "task_overlap_sec",
}
ROSTER_REQUIRED_FIELDS = {
    "studyId",
    "roomId",
    "playerCount",
    "player1ParticipantId",
    "player1SessionId",
    "player2ParticipantId",
    "player2SessionId",
    "player3ParticipantId",
    "player3SessionId",
    "player4ParticipantId",
    "player4SessionId",
    "extraPlayers",
}
EVENT_REQUIRED_FIELDS = {"roomId", "timestamp", "grid", "action"}

SUMMARY_FIELDS = [
    "studyId",
    "roomId",
    "grid",
    "roomName",
    "roomTotalUtteranceCount",
    "roomTotalSpeakingDurationSeconds",
]
for _slot in range(1, 5):
    SUMMARY_FIELDS.extend(
        [
            f"player{_slot}ParticipantId",
            f"player{_slot}SessionId",
            f"player{_slot}UtteranceCount",
            f"player{_slot}SpeakingDurationSeconds",
            f"player{_slot}SpeakingRatio",
        ]
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate four-player retained speaking counts, task-overlap "
            "durations, and within-room-grid ratios."
        )
    )
    parser.add_argument("transcript_path", type=Path)
    parser.add_argument("roster_path", type=Path)
    parser.add_argument("task_events_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--grids",
        nargs="+",
        default=list(DEFAULT_GRIDS),
        help="Task grids to include (default: 4 5 6).",
    )
    parser.add_argument(
        "--scope-summary",
        type=Path,
        help=(
            "Previous exact room-grid summary whose study, room, room-name, "
            "and four-player roster define the output scope. Use this when "
            "review removes every retained utterance from a room; counts and "
            "durations are always recalculated from TRANSCRIPT_CSV."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=f"Overwrite {SUMMARY_FILENAME} if it already exists.",
    )
    return parser.parse_args(argv)


def read_csv_rows(
    path: Path,
    required_fields: set[str],
    label: str,
) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        missing_fields = sorted(required_fields - set(reader.fieldnames or []))
        if missing_fields:
            raise ValueError(
                f"{label} is missing required column(s): "
                f"{', '.join(missing_fields)}"
            )
        return list(reader)


def parse_int(value: str, field: str, row_number: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field} must be an integer in CSV row {row_number}."
        ) from error


def validate_overlap_duration(row: dict[str, str], row_number: int) -> int:
    absolute_start_ns = parse_int(
        row["absolute_start_ns"], "absolute_start_ns", row_number
    )
    absolute_end_ns = parse_int(
        row["absolute_end_ns"], "absolute_end_ns", row_number
    )
    task_start_ns = parse_int(row["task_start_ns"], "task_start_ns", row_number)
    task_end_ns = parse_int(row["task_end_ns"], "task_end_ns", row_number)
    overlap_ns = parse_int(row["task_overlap_ns"], "task_overlap_ns", row_number)

    if absolute_end_ns <= absolute_start_ns:
        raise ValueError(f"Non-positive utterance duration in CSV row {row_number}.")
    if task_end_ns <= task_start_ns:
        raise ValueError(f"Non-positive task duration in CSV row {row_number}.")

    expected_overlap_ns = min(absolute_end_ns, task_end_ns) - max(
        absolute_start_ns, task_start_ns
    )
    if overlap_ns <= 0 or overlap_ns != expected_overlap_ns:
        raise ValueError(
            f"Invalid task_overlap_ns in CSV row {row_number}: expected "
            f"{expected_overlap_ns}, found {overlap_ns}."
        )

    try:
        overlap_seconds = Decimal(row["task_overlap_sec"])
    except (InvalidOperation, TypeError) as error:
        raise ValueError(
            f"task_overlap_sec must be numeric in CSV row {row_number}."
        ) from error
    if (
        not overlap_seconds.is_finite()
        or overlap_seconds * NANOSECONDS_PER_SECOND != overlap_ns
    ):
        raise ValueError(
            f"task_overlap_sec disagrees with task_overlap_ns in CSV row "
            f"{row_number}."
        )
    return overlap_ns


def load_roster(rows: Iterable[dict[str, str]]) -> dict[str, dict[str, str]]:
    roster: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = row["roomId"]
        if not room_id:
            raise ValueError(f"Blank roomId in roster CSV row {row_number}.")
        if room_id in roster:
            raise ValueError(f"Duplicate roster roomId: {room_id}.")
        if row["playerCount"] != "4" or row["extraPlayers"]:
            raise ValueError(
                f"Room {room_id} does not have exactly four roster players."
            )

        participants = [row[f"player{slot}ParticipantId"] for slot in range(1, 5)]
        sessions = [row[f"player{slot}SessionId"] for slot in range(1, 5)]
        if any(not value for value in participants + sessions):
            raise ValueError(f"Room {room_id} has a blank roster player field.")
        if len(set(participants)) != 4 or len(set(sessions)) != 4:
            raise ValueError(f"Room {room_id} has duplicate roster players.")
        roster[room_id] = row
    return roster


def load_played_room_grids(
    rows: Iterable[dict[str, str]],
    scoped_rooms: set[str],
    grids: tuple[str, ...],
) -> dict[tuple[str, str], tuple[int, int]]:
    event_times: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
        lambda: {"task_start": [], "task_end": []}
    )
    for row_number, row in enumerate(rows, start=2):
        room_id = row["roomId"]
        grid = row["grid"]
        action = row["action"]
        if room_id not in scoped_rooms or grid not in grids:
            continue
        if action not in {"task_start", "task_end"}:
            continue
        event_times[(room_id, grid)][action].append(
            parse_int(row["timestamp"], "timestamp", row_number)
        )

    played: dict[tuple[str, str], tuple[int, int]] = {}
    for room_id in sorted(scoped_rooms):
        for grid in grids:
            actions = event_times[(room_id, grid)]
            if len(actions["task_start"]) != 1 or len(actions["task_end"]) != 1:
                raise ValueError(
                    f"Expected exactly one task_start and task_end for room "
                    f"{room_id}, grid {grid}; found "
                    f"{len(actions['task_start'])} and {len(actions['task_end'])}."
                )
            start_timestamp = actions["task_start"][0]
            end_timestamp = actions["task_end"][0]
            if end_timestamp <= start_timestamp:
                raise ValueError(
                    f"task_end does not follow task_start for room {room_id}, "
                    f"grid {grid}."
                )
            played[(room_id, grid)] = (start_timestamp, end_timestamp)
    return played


def load_summary_scope(
    rows: Iterable[dict[str, str]],
    roster: dict[str, dict[str, str]],
    grids: tuple[str, ...],
) -> tuple[dict[str, tuple[str, str]], set[tuple[str, str]]]:
    """Validate and return room metadata from a previous exact summary.

    Only identity and roster columns define the scope.  Historical counts,
    durations, and ratios are deliberately ignored because the new transcript
    is the sole source for those values.
    """

    requested_grids = set(grids)
    room_metadata: dict[str, tuple[str, str]] = {}
    room_grids: set[tuple[str, str]] = set()
    grids_by_room: dict[str, set[str]] = defaultdict(set)

    found_row = False
    for row_number, row in enumerate(rows, start=2):
        found_row = True
        study_id = row["studyId"]
        room_id = row["roomId"]
        grid = row["grid"]
        room_name = row["roomName"]
        if not study_id or not room_id or not grid or not room_name:
            raise ValueError(
                f"Blank scope identity field in scope summary CSV row "
                f"{row_number}."
            )
        if grid not in requested_grids:
            raise ValueError(
                f"Unexpected grid {grid!r} in scope summary CSV row "
                f"{row_number}."
            )

        room_grid = (room_id, grid)
        if room_grid in room_grids:
            raise ValueError(
                f"Duplicate scope summary room-grid: room {room_id}, grid "
                f"{grid}."
            )
        room_grids.add(room_grid)
        grids_by_room[room_id].add(grid)

        if room_id not in roster:
            raise ValueError(f"No roster row for scope summary room {room_id}.")
        roster_row = roster[room_id]
        if roster_row["studyId"] != study_id:
            raise ValueError(f"Study mismatch for scope summary room {room_id}.")

        metadata = (study_id, room_name)
        if room_id in room_metadata and room_metadata[room_id] != metadata:
            raise ValueError(
                f"Conflicting metadata for scope summary room {room_id}."
            )
        room_metadata[room_id] = metadata

        for slot in range(1, 5):
            for suffix in ("ParticipantId", "SessionId"):
                field = f"player{slot}{suffix}"
                if row[field] != roster_row[field]:
                    raise ValueError(
                        f"Scope summary roster mismatch for room {room_id}, "
                        f"column {field}."
                    )

    if not found_row:
        raise ValueError("Scope summary CSV has no data rows.")

    for room_id, found_grids in grids_by_room.items():
        if found_grids != requested_grids:
            missing = sorted(requested_grids - found_grids)
            raise ValueError(
                f"Scope summary room {room_id} is missing requested grid(s): "
                f"{', '.join(missing)}."
            )
    return room_metadata, room_grids


def format_seconds(duration_ns: int) -> str:
    whole_seconds, fractional_ns = divmod(duration_ns, NANOSECONDS_PER_SECOND)
    return f"{whole_seconds}.{fractional_ns:09d}"


def format_ratio(duration_ns: int, total_ns: int) -> str:
    if total_ns == 0:
        return ""
    with localcontext() as context:
        context.prec = 50
        ratio = Decimal(duration_ns) / Decimal(total_ns)
    return format(ratio, ".12f")


def calculate_summary_rows(
    transcript_rows: Iterable[dict[str, str]],
    roster: dict[str, dict[str, str]],
    event_rows: Iterable[dict[str, str]],
    grids: tuple[str, ...] = DEFAULT_GRIDS,
    scope_rows: Iterable[dict[str, str]] | None = None,
) -> tuple[list[dict[str, str | int]], int, int]:
    if not grids or len(set(grids)) != len(grids):
        raise ValueError("--grids must contain distinct values.")

    rows = list(transcript_rows)
    if scope_rows is None:
        room_metadata: dict[str, tuple[str, str]] = {}
        scope_room_grids: set[tuple[str, str]] | None = None
    else:
        room_metadata, scope_room_grids = load_summary_scope(
            scope_rows, roster, grids
        )
    period_indices: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    counts: Counter[tuple[str, str, str, int]] = Counter()
    durations_ns: Counter[tuple[str, str, str, int]] = Counter()

    for row_number, row in enumerate(rows, start=2):
        study_id = row["study_id"]
        room_id = row["study_room_id"]
        room_name = row["room_name"]
        grid = row["task_grid"]
        if not study_id or not room_id or not room_name:
            raise ValueError(f"Blank room identity field in CSV row {row_number}.")
        if grid not in grids:
            raise ValueError(
                f"Unexpected grid {grid!r} in transcript CSV row {row_number}."
            )
        if scope_room_grids is not None and (room_id, grid) not in scope_room_grids:
            raise ValueError(
                f"Transcript room-grid {room_id}, grid {grid} is outside the "
                f"scope summary in CSV row {row_number}."
            )
        if room_id not in roster:
            raise ValueError(f"No roster row for transcript room {room_id}.")
        roster_row = roster[room_id]
        if roster_row["studyId"] != study_id:
            raise ValueError(f"Study mismatch for transcript room {room_id}.")

        metadata = (study_id, room_name)
        if room_id in room_metadata and room_metadata[room_id] != metadata:
            if scope_room_grids is not None:
                raise ValueError(
                    f"Transcript metadata does not match scope summary for "
                    f"room {room_id}."
                )
            raise ValueError(f"Conflicting metadata for transcript room {room_id}.")
        room_metadata[room_id] = metadata

        participant_id = row["participant_id"]
        matching_slots = [
            slot
            for slot in range(1, 5)
            if roster_row[f"player{slot}ParticipantId"] == participant_id
        ]
        if len(matching_slots) != 1:
            raise ValueError(
                f"Participant {participant_id!r} in transcript CSV row "
                f"{row_number} does not map to exactly one roster slot."
            )
        slot = matching_slots[0]
        expected_session = roster_row[f"player{slot}SessionId"]
        if row["publisher_identity"] != expected_session:
            raise ValueError(
                f"Publisher/roster session mismatch in transcript CSV row "
                f"{row_number}."
            )

        duration_ns = validate_overlap_duration(row, row_number)
        key = (study_id, room_id, grid, slot)
        counts[key] += 1
        durations_ns[key] += duration_ns
        period_indices[(study_id, room_id, grid)].add(row["task_period_index"])

    if not rows and scope_rows is None:
        raise ValueError("Transcript CSV has no data rows.")
    for key, indices in period_indices.items():
        if len(indices) != 1:
            raise ValueError(f"Multiple task periods found for room-grid {key}.")

    scoped_rooms = set(room_metadata)
    played = load_played_room_grids(event_rows, scoped_rooms, grids)

    output_rows: list[dict[str, str | int]] = []
    for room_id, grid in sorted(
        played,
        key=lambda key: (
            (0, int(key[1])) if key[1].isdigit() else (1, key[1]),
            key[0],
        ),
    ):
        study_id, room_name = room_metadata[room_id]
        roster_row = roster[room_id]
        slot_counts = [
            counts[(study_id, room_id, grid, slot)] for slot in range(1, 5)
        ]
        slot_durations = [
            durations_ns[(study_id, room_id, grid, slot)]
            for slot in range(1, 5)
        ]
        total_count = sum(slot_counts)
        total_duration_ns = sum(slot_durations)
        output_row: dict[str, str | int] = {
            "studyId": study_id,
            "roomId": room_id,
            "grid": grid,
            "roomName": room_name,
            "roomTotalUtteranceCount": total_count,
            "roomTotalSpeakingDurationSeconds": format_seconds(total_duration_ns),
        }
        for slot, (utterance_count, duration_ns) in enumerate(
            zip(slot_counts, slot_durations), start=1
        ):
            output_row.update(
                {
                    f"player{slot}ParticipantId": roster_row[
                        f"player{slot}ParticipantId"
                    ],
                    f"player{slot}SessionId": roster_row[f"player{slot}SessionId"],
                    f"player{slot}UtteranceCount": utterance_count,
                    f"player{slot}SpeakingDurationSeconds": format_seconds(
                        duration_ns
                    ),
                    f"player{slot}SpeakingRatio": format_ratio(
                        duration_ns, total_duration_ns
                    ),
                }
            )
        output_rows.append(output_row)

    source_duration_ns = sum(durations_ns.values())
    if sum(int(row["roomTotalUtteranceCount"]) for row in output_rows) != len(rows):
        raise AssertionError("Output utterance counts do not reproduce source rows.")
    return output_rows, len(rows), source_duration_ns


def ensure_output_can_be_written(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Re-run with --overwrite "
            "to replace it."
        )


def write_csv(
    output_path: Path,
    rows: Iterable[dict[str, str | int]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def calculate_file(
    transcript_path: Path,
    roster_path: Path,
    task_events_path: Path,
    output_dir: Path,
    grids: tuple[str, ...] = DEFAULT_GRIDS,
    overwrite: bool = False,
    scope_summary_path: Path | None = None,
) -> tuple[Path, int, int, int]:
    transcript_rows = read_csv_rows(
        transcript_path, TRANSCRIPT_REQUIRED_FIELDS, "Transcript CSV"
    )
    roster_rows = read_csv_rows(roster_path, ROSTER_REQUIRED_FIELDS, "Roster CSV")
    event_rows = read_csv_rows(
        task_events_path, EVENT_REQUIRED_FIELDS, "Task events CSV"
    )
    scope_rows = None
    if scope_summary_path is not None:
        scope_rows = read_csv_rows(
            scope_summary_path,
            set(SUMMARY_FIELDS),
            "Scope summary CSV",
        )
    roster = load_roster(roster_rows)
    summary_rows, source_row_count, source_duration_ns = calculate_summary_rows(
        transcript_rows,
        roster,
        event_rows,
        grids=grids,
        scope_rows=scope_rows,
    )

    output_path = output_dir / SUMMARY_FILENAME
    ensure_output_can_be_written(output_path, overwrite=overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, summary_rows)
    return output_path, len(summary_rows), source_row_count, source_duration_ns


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, summary_count, source_count, duration_ns = calculate_file(
        transcript_path=args.transcript_path,
        roster_path=args.roster_path,
        task_events_path=args.task_events_path,
        output_dir=args.output_dir,
        grids=tuple(args.grids),
        overwrite=args.overwrite,
        scope_summary_path=args.scope_summary,
    )
    print(
        f"Wrote {summary_count} room-grid row(s) from {source_count} retained "
        f"utterance(s), totaling {format_seconds(duration_ns)} speaker-seconds: "
        f"{output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
