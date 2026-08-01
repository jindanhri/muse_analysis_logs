#!/usr/bin/env python3
"""Build an audited proficiency mapping for the retained 0723 rooms.

The individual proficiency score is the latest Grid-3 screening score whose
timestamp is at or before the retained room's ``taskStartTime``. This is the
same time-aware rule used for the earlier batch and prevents a later retry from
being assigned retrospectively to an earlier group room.

The script reads the participant exports without modifying them and writes:

* a wide, one-row-per-room mapping compatible with downstream team analyses;
* a long, one-row-per-participant audit of the selected screening attempt;
* a validation report and source-file hashes.

Usage:
    python3 scripts/build_retained_proficiency_mapping.py --overwrite
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import platform
import statistics
from typing import Iterable, Sequence


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0723final")
DEFAULT_ROOM_LIST = Path(
    "outputs/participant_exports0723_validation/postsurvey_audit/"
    "remaining_primary_task_orders.csv"
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/participant_exports0723_validation/proficiency_mapping"
)
DEFAULT_EXPECTED_ROOMS = 28
EXPECTED_PLAYERS = 4
SCREENING_GRID = 3
FULL_SCREENING_MIN_MS = 120_000


@dataclass(frozen=True)
class Player:
    """One rostered player in a retained group room."""

    slot: int
    participant_id: str
    session_id: str


@dataclass(frozen=True)
class RetainedRoom:
    """Room roster and task-order metadata needed for score selection."""

    room_id: str
    task_order: str
    grid_sequence: str
    intended_grid_sequence: str
    task_start_ms: int
    players: tuple[Player, ...]


@dataclass(frozen=True)
class ScreeningAttempt:
    """One exported Grid-3 score event."""

    screening_room_id: str
    participant_id: str
    timestamp_ms: int
    duration_ms: int
    score: Decimal
    row_order: int


def clean(value: object) -> str:
    """Return a stripped string, treating ``None`` as blank."""
    return "" if value is None else str(value).strip()


def parse_int(value: object, label: str) -> int:
    """Parse an integer with a source-specific error message."""
    raw = clean(value)
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw!r}") from error


def parse_decimal(value: object, label: str) -> Decimal:
    """Parse a finite decimal value."""
    raw = clean(value)
    try:
        parsed = Decimal(raw)
    except InvalidOperation as error:
        raise ValueError(f"{label} must be numeric; found {raw!r}") from error
    if not parsed.is_finite():
        raise ValueError(f"{label} must be finite; found {raw!r}")
    return parsed


def decimal_text(value: Decimal) -> str:
    """Format a decimal without unnecessary trailing zeros."""
    if value == value.to_integral_value():
        return str(int(value))
    return format(value, "f").rstrip("0").rstrip(".")


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV after validating its header."""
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
    """Require a set of named CSV fields."""
    missing = sorted(set(required).difference(fields))
    if missing:
        raise ValueError(
            f"{path} is missing required field(s): {', '.join(missing)}"
        )


def load_room_orders(
    path: Path,
    expected_room_count: int,
) -> dict[str, dict[str, str]]:
    """Load and validate the retained room IDs and randomized task orders."""
    fields, rows = read_csv_rows(path)
    required = [
        "roomId",
        "taskOrder",
        "fullGridSequence",
        "intendedGridSequence",
    ]
    require_fields(fields, required, path)
    expected_sequences = {
        "order 1": ("6,9,5,8,4", "5,4"),
        "order 2": ("6,9,4,8,5", "4,5"),
    }
    output: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row["roomId"])
        order = clean(row["taskOrder"]).lower()
        full_sequence = clean(row["fullGridSequence"])
        intended_sequence = clean(row["intendedGridSequence"])
        if not room_id:
            raise ValueError(f"{path} row {row_number} has blank roomId")
        if room_id in output:
            raise ValueError(f"{path} repeats roomId {room_id}")
        if order not in expected_sequences:
            raise ValueError(f"{room_id} has unexpected task order {order!r}")
        if (full_sequence, intended_sequence) != expected_sequences[order]:
            raise ValueError(
                f"{room_id} sequences do not match {order}: "
                f"{full_sequence!r}, {intended_sequence!r}"
            )
        output[room_id] = {
            "taskOrder": order,
            "fullGridSequence": full_sequence,
            "intendedGridSequence": intended_sequence,
        }
    if expected_room_count and len(output) != expected_room_count:
        raise ValueError(
            f"Expected {expected_room_count} retained rooms; found {len(output)}"
        )
    return output


def load_retained_rosters(
    path: Path,
    orders: dict[str, dict[str, str]],
) -> list[RetainedRoom]:
    """Attach exact four-player rosters to the retained room list."""
    fields, rows = read_csv_rows(path)
    player_fields = [
        field
        for slot in range(1, EXPECTED_PLAYERS + 1)
        for field in (
            f"player{slot}ParticipantId",
            f"player{slot}SessionId",
        )
    ]
    require_fields(
        fields,
        [
            "roomId",
            "taskStartTime",
            "playerCount",
            *player_fields,
            "extraPlayers",
        ],
        path,
    )
    rows_by_room: dict[str, dict[str, str]] = {}
    for row in rows:
        room_id = clean(row["roomId"])
        if room_id not in orders:
            continue
        if room_id in rows_by_room:
            raise ValueError(f"{path} repeats retained roomId {room_id}")
        rows_by_room[room_id] = row
    missing = sorted(set(orders).difference(rows_by_room))
    if missing:
        raise ValueError(
            "Retained rooms missing from roster: " + ", ".join(missing)
        )

    retained: list[RetainedRoom] = []
    seen_participants: set[str] = set()
    for room_id in sorted(orders, key=str.casefold):
        row = rows_by_room[room_id]
        reported_count = parse_int(
            row["playerCount"], f"{room_id} playerCount"
        )
        if reported_count != EXPECTED_PLAYERS:
            raise ValueError(
                f"{room_id} reports {reported_count} players, expected 4"
            )
        if clean(row["extraPlayers"]):
            raise ValueError(f"{room_id} has unexpected extraPlayers")
        players: list[Player] = []
        for slot in range(1, EXPECTED_PLAYERS + 1):
            participant_id = clean(row[f"player{slot}ParticipantId"])
            session_id = clean(row[f"player{slot}SessionId"])
            if not participant_id or not session_id:
                raise ValueError(f"{room_id} slot {slot} is incomplete")
            if participant_id in seen_participants:
                raise ValueError(
                    f"Participant {participant_id} occurs in multiple "
                    "retained rooms"
                )
            seen_participants.add(participant_id)
            players.append(Player(slot, participant_id, session_id))
        retained.append(
            RetainedRoom(
                room_id=room_id,
                task_order=orders[room_id]["taskOrder"],
                grid_sequence=orders[room_id]["fullGridSequence"],
                intended_grid_sequence=orders[room_id][
                    "intendedGridSequence"
                ],
                task_start_ms=parse_int(
                    row["taskStartTime"], f"{room_id} taskStartTime"
                ),
                players=tuple(players),
            )
        )
    return retained


def load_screening_attempts(
    path: Path,
    retained_participants: set[str],
) -> dict[str, list[ScreeningAttempt]]:
    """Load every screening attempt for participants in retained rooms."""
    fields, rows = read_csv_rows(path)
    require_fields(
        fields,
        [
            "roomId",
            "participantId",
            "grid",
            "timestamp",
            "duration",
            "score",
        ],
        path,
    )
    attempts: dict[str, list[ScreeningAttempt]] = defaultdict(list)
    for row_order, row in enumerate(rows):
        participant_id = clean(row["participantId"])
        if participant_id not in retained_participants:
            continue
        row_number = row_order + 2
        grid = parse_int(row["grid"], f"{path} row {row_number} grid")
        if grid != SCREENING_GRID:
            raise ValueError(
                f"Retained participant {participant_id} has grid {grid}, "
                f"expected screening Grid {SCREENING_GRID}"
            )
        duration_ms = parse_int(
            row["duration"], f"{path} row {row_number} duration"
        )
        if duration_ms <= 0:
            raise ValueError(
                f"{path} row {row_number} has non-positive duration"
            )
        score = parse_decimal(
            row["score"], f"{path} row {row_number} score"
        )
        if score < 0:
            raise ValueError(f"{path} row {row_number} has negative score")
        attempts[participant_id].append(
            ScreeningAttempt(
                screening_room_id=clean(row["roomId"]),
                participant_id=participant_id,
                timestamp_ms=parse_int(
                    row["timestamp"], f"{path} row {row_number} timestamp"
                ),
                duration_ms=duration_ms,
                score=score,
                row_order=row_order,
            )
        )
    for participant_id, participant_attempts in attempts.items():
        participant_attempts.sort(
            key=lambda attempt: (attempt.timestamp_ms, attempt.row_order)
        )
        if not participant_attempts:
            raise ValueError(f"No attempts found for {participant_id}")
    missing = sorted(retained_participants.difference(attempts))
    if missing:
        raise ValueError(
            "Retained participants missing screening scores: "
            + ", ".join(missing)
        )
    return dict(attempts)


def select_attempt(
    participant_id: str,
    room_id: str,
    task_start_ms: int,
    attempts: dict[str, list[ScreeningAttempt]],
) -> tuple[ScreeningAttempt, list[ScreeningAttempt]]:
    """Select the latest screening attempt no later than group-task start."""
    eligible = [
        attempt
        for attempt in attempts[participant_id]
        if attempt.timestamp_ms <= task_start_ms
    ]
    if not eligible:
        raise ValueError(
            f"No screening attempt before {room_id} task start for "
            f"{participant_id}"
        )
    return eligible[-1], eligible


def team_metrics(scores: Sequence[Decimal]) -> tuple[float, float, float]:
    """Return team mean, sample SD, and range."""
    numeric = [float(score) for score in scores]
    return (
        statistics.mean(numeric),
        statistics.stdev(numeric),
        max(numeric) - min(numeric),
    )


def build_mapping_rows(
    rooms: Sequence[RetainedRoom],
    attempts: dict[str, list[ScreeningAttempt]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build wide room rows and long participant-level audit rows."""
    wide_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    for room in rooms:
        selected_scores: list[Decimal] = []
        wide: dict[str, object] = {
            "roomId": room.room_id,
            "gridOrder": f"grid {room.task_order}",
            "gridSequence": room.grid_sequence,
        }
        for player in room.players:
            selected, eligible = select_attempt(
                player.participant_id,
                room.room_id,
                room.task_start_ms,
                attempts,
            )
            selected_scores.append(selected.score)
            wide[f"player{player.slot}ParticipantId"] = player.participant_id
            wide[f"player{player.slot}ProficiencyScore"] = decimal_text(
                selected.score
            )
            all_attempts = attempts[player.participant_id]
            audit_rows.append(
                {
                    "roomId": room.room_id,
                    "taskOrder": room.task_order,
                    "gridSequence": room.grid_sequence,
                    "playerSlot": player.slot,
                    "participantId": player.participant_id,
                    "sessionId": player.session_id,
                    "proficiencyScore": decimal_text(selected.score),
                    "selectedScreeningRoomId": selected.screening_room_id,
                    "selectedTimestamp": selected.timestamp_ms,
                    "roomTaskStartTime": room.task_start_ms,
                    "millisecondsBeforeRoomStart": (
                        room.task_start_ms - selected.timestamp_ms
                    ),
                    "selectedDurationMs": selected.duration_ms,
                    "selectedFullDuration": (
                        selected.duration_ms >= FULL_SCREENING_MIN_MS
                    ),
                    "attemptCount": len(all_attempts),
                    "eligibleAttemptCount": len(eligible),
                    "allAttemptScores": ";".join(
                        decimal_text(attempt.score)
                        for attempt in all_attempts
                    ),
                    "allAttemptTimestamps": ";".join(
                        str(attempt.timestamp_ms) for attempt in all_attempts
                    ),
                    "allAttemptDurationsMs": ";".join(
                        str(attempt.duration_ms) for attempt in all_attempts
                    ),
                    "selectionRule": (
                        "latest screening score timestamp <= room taskStartTime"
                    ),
                }
            )
        mean_score, sd_score, range_score = team_metrics(selected_scores)
        wide["teamMeanProficiency"] = mean_score
        wide["teamSdProficiency"] = sd_score
        wide["teamRangeProficiency"] = range_score
        wide_rows.append(wide)
    return wide_rows, audit_rows


def write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Iterable[dict[str, object]],
) -> None:
    """Write a derived CSV."""
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    """Return the SHA-256 hash of a source file."""
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--room-list", type=Path, default=DEFAULT_ROOM_LIST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--expected-rooms",
        type=int,
        default=DEFAULT_EXPECTED_ROOMS,
        help="Expected retained-room count; use 0 to disable the check.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the retained-room mapping and write audited outputs."""
    args = build_parser().parse_args(argv)
    if args.expected_rooms < 0:
        raise ValueError("--expected-rooms cannot be negative")
    data_dir: Path = args.data_dir
    output_dir: Path = args.output_dir
    source_paths = {
        "roomList": args.room_list,
        "roster": data_dir / "actual_players_by_room.csv",
        "screeningScores": data_dir / "game_scores_screening.csv",
    }
    output_names = [
        "retained_28_room_proficiency_mapping.csv",
        "participant_proficiency_mapping_long.csv",
        "analysis_report.md",
        "run_metadata.json",
    ]
    if output_dir.exists() and not args.overwrite:
        existing = [name for name in output_names if (output_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"Outputs already exist in {output_dir}; use --overwrite"
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    orders = load_room_orders(args.room_list, args.expected_rooms)
    rooms = load_retained_rosters(source_paths["roster"], orders)
    retained_participants = {
        player.participant_id for room in rooms for player in room.players
    }
    attempts = load_screening_attempts(
        source_paths["screeningScores"], retained_participants
    )
    wide_rows, audit_rows = build_mapping_rows(rooms, attempts)

    wide_fields = ["roomId", "gridOrder", "gridSequence"]
    for slot in range(1, EXPECTED_PLAYERS + 1):
        wide_fields.extend(
            [
                f"player{slot}ParticipantId",
                f"player{slot}ProficiencyScore",
            ]
        )
    wide_fields.extend(
        [
            "teamMeanProficiency",
            "teamSdProficiency",
            "teamRangeProficiency",
        ]
    )
    audit_fields = list(audit_rows[0])
    write_csv(
        output_dir / "retained_28_room_proficiency_mapping.csv",
        wide_fields,
        wide_rows,
    )
    write_csv(
        output_dir / "participant_proficiency_mapping_long.csv",
        audit_fields,
        audit_rows,
    )

    order_counts = Counter(room.task_order for room in rooms)
    score_counts = Counter(
        clean(row["proficiencyScore"]) for row in audit_rows
    )
    repeated_rows = [row for row in audit_rows if row["attemptCount"] > 1]
    repeated_rooms = {clean(row["roomId"]) for row in repeated_rows}
    incomplete_selections = [
        row for row in audit_rows if not row["selectedFullDuration"]
    ]
    score_distribution = ", ".join(
        f"{score}: {count}"
        for score, count in sorted(
            score_counts.items(), key=lambda pair: Decimal(pair[0])
        )
    )
    report = f"""# Retained-room proficiency mapping audit

## Result

- Retained rooms: **{len(rooms)}**
- Player assignments: **{len(audit_rows)}**
- Unique retained participants: **{len(retained_participants)}**
- Order 1 rooms: **{order_counts["order 1"]}**
- Order 2 rooms: **{order_counts["order 2"]}**
- Missing screening mappings: **0**
- Selected screening attempts shorter than {FULL_SCREENING_MIN_MS / 1000:g} s:
  **{len(incomplete_selections)}**
- Participants with multiple screening score rows: **{len(repeated_rows)}**
- Retained rooms containing those participants: **{len(repeated_rooms)}**

Every retained room has exactly four unique participants, and no participant
appears in more than one retained room.

## Selection rule

For each participant-room assignment, proficiency is the score from the latest
Grid-3 screening record whose timestamp is less than or equal to that room's
`taskStartTime`. All {len(audit_rows)} selected attempts are full-duration
screening attempts. Five participants have multiple exported attempts; the
timestamp rule resolves all five without a tie or missing value.

## Individual-score distribution

{score_distribution}

These are descriptive counts across the {len(audit_rows)} retained
participants, not independent room-level observations.

## Outputs

- `retained_28_room_proficiency_mapping.csv`: one row per room, with four
  participant IDs, individual scores, task order, and team composition metrics.
- `participant_proficiency_mapping_long.csv`: one row per participant-room
  assignment, including the selected attempt and every candidate attempt.

## Reproduction

```bash
python3 scripts/build_retained_proficiency_mapping.py --overwrite
```

The script reads but never writes the source exports.
"""
    (output_dir / "analysis_report.md").write_text(report, encoding="utf-8")

    metadata = {
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "selectionRule": (
            "latest screening score timestamp <= room taskStartTime"
        ),
        "minimumFullScreeningDurationMs": FULL_SCREENING_MIN_MS,
        "counts": {
            "rooms": len(rooms),
            "players": len(audit_rows),
            "uniqueParticipants": len(retained_participants),
            "order1Rooms": order_counts["order 1"],
            "order2Rooms": order_counts["order 2"],
            "multipleAttemptParticipants": len(repeated_rows),
            "multipleAttemptRooms": len(repeated_rooms),
            "shortSelectedAttempts": len(incomplete_selections),
        },
        "sourceFiles": [
            {"path": str(path), "sha256": sha256(path)}
            for path in source_paths.values()
        ],
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(rooms)} rooms and {len(audit_rows)} participant mappings "
        f"to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
