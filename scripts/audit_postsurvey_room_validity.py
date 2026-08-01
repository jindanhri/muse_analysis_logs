#!/usr/bin/env python3
"""Audit post-survey and within-task participation evidence.

This audit is intentionally separate from the raw exports. It reconstructs the
already-confirmed room exclusions, measures each assigned player's movement
coverage during Grids 4 and 5, and records post-survey review decisions.

For the proficiency-gap analysis, the primary exclusion rule is conservative:

* retain the 23 rooms that failed the strict task-completion rule as invalid;
* retain complete rooms with sustained pre-terminal SNAP inactivity as invalid;
* add a remaining room only when a player stops moving at least five minutes
  before an intended task ends *and* did not submit a post-survey.

Long inactivity with a completed survey and survey-reported control difficulty
are written as sensitivity/adjudication flags. This avoids automatically
excluding participants at the proficiency floor for behavior that may be part
of the construct being studied.

All source files are read only. Derived files are written to ``outputs/``.

Usage:
    python3 scripts/audit_postsurvey_room_validity.py --overwrite
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from typing import Iterable, Sequence


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0723final")
DEFAULT_VALIDATION_DIR = Path("outputs/participant_exports0723_validation")
DEFAULT_OUTPUT_DIR = DEFAULT_VALIDATION_DIR / "postsurvey_audit"

EXPECTED_TASK_END_SEQUENCES = {
    (6, 9, 5, 8, 4),
    (6, 9, 4, 8, 5),
}
INTENDED_GRIDS = (4, 5)
DEFAULT_LONG_GAP_SECONDS = 300.0


@dataclass(frozen=True)
class Player:
    participant_id: str
    session_id: str
    slot: int


@dataclass(frozen=True)
class RoomRoster:
    room_id: str
    task_start_time: int
    players: tuple[Player, ...]


@dataclass(frozen=True)
class ActivityRow:
    room_id: str
    participant_id: str
    session_id: str
    player_slot: int
    grid: int
    task_start_ms: int
    task_end_ms: int
    task_duration_ms: int
    movement_count: int
    first_movement_ms: int | None
    last_movement_ms: int | None
    start_gap_ms: int
    longest_internal_gap_ms: int
    end_gap_ms: int
    longest_no_movement_gap_ms: int
    longest_gap_task_share: float
    post_survey_item_count: int
    did_post_survey: bool
    screening_score: int | None


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def parse_int(value: object, label: str) -> int:
    raw = clean(value)
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw!r}") from error


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        fields = [clean(field) for field in reader.fieldnames]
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
    fields, rows = read_csv_rows(path)
    player_fields = [
        field
        for slot in range(1, 5)
        for field in (
            f"player{slot}ParticipantId",
            f"player{slot}SessionId",
        )
    ]
    require_fields(
        fields,
        ["roomId", "taskStartTime", *player_fields],
        path,
    )
    rosters: dict[str, RoomRoster] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row["roomId"])
        if not room_id:
            raise ValueError(f"{path} row {row_number} has blank roomId")
        if room_id in rosters:
            raise ValueError(f"Duplicate roomId in {path}: {room_id}")
        players: list[Player] = []
        for slot in range(1, 5):
            participant_id = clean(row[f"player{slot}ParticipantId"])
            session_id = clean(row[f"player{slot}SessionId"])
            if bool(participant_id) != bool(session_id):
                raise ValueError(
                    f"{room_id} slot {slot} has only one of participant/session"
                )
            if participant_id:
                players.append(Player(participant_id, session_id, slot))
        rosters[room_id] = RoomRoster(
            room_id=room_id,
            task_start_time=parse_int(
                row["taskStartTime"],
                f"{path} row {row_number} taskStartTime",
            ),
            players=tuple(players),
        )
    return rosters


def load_task_events(
    path: Path,
) -> tuple[
    dict[str, tuple[int, ...]],
    dict[tuple[str, int], tuple[int, int]],
]:
    fields, rows = read_csv_rows(path)
    require_fields(fields, ["roomId", "timestamp", "grid", "action"], path)
    ends: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    starts_by_key: dict[tuple[str, int], list[int]] = defaultdict(list)
    ends_by_key: dict[tuple[str, int], list[int]] = defaultdict(list)
    for row_order, row in enumerate(rows):
        room_id = clean(row["roomId"])
        timestamp = parse_int(
            row["timestamp"], f"{path} row {row_order + 2} timestamp"
        )
        grid = parse_int(row["grid"], f"{path} row {row_order + 2} grid")
        action = clean(row["action"])
        if action == "task_start":
            starts_by_key[(room_id, grid)].append(timestamp)
        elif action == "task_end":
            ends_by_key[(room_id, grid)].append(timestamp)
            ends[room_id].append((timestamp, row_order, grid))

    sequences = {
        room_id: tuple(item[2] for item in sorted(room_events))
        for room_id, room_events in ends.items()
    }
    intervals: dict[tuple[str, int], tuple[int, int]] = {}
    for key in set(starts_by_key) | set(ends_by_key):
        starts = starts_by_key[key]
        task_ends = ends_by_key[key]
        if len(starts) == 1 and len(task_ends) == 1:
            if task_ends[0] <= starts[0]:
                raise ValueError(f"Non-positive task interval for {key}")
            intervals[key] = (starts[0], task_ends[0])
    return sequences, intervals


def strict_complete_rooms(
    rosters: dict[str, RoomRoster],
    sequences: dict[str, tuple[int, ...]],
    intervals: dict[tuple[str, int], tuple[int, int]],
) -> set[str]:
    complete: set[str] = set()
    for room_id in rosters:
        sequence_ok = sequences.get(room_id, ()) in EXPECTED_TASK_END_SEQUENCES
        intended_intervals_ok = all(
            (room_id, grid) in intervals for grid in INTENDED_GRIDS
        )
        if sequence_ok and intended_intervals_ok:
            complete.add(room_id)
    return complete


def load_sustained_rooms(path: Path, complete_rooms: set[str]) -> set[str]:
    fields, rows = read_csv_rows(path)
    require_fields(fields, ["roomId", "classification"], path)
    return {
        clean(row["roomId"])
        for row in rows
        if clean(row["classification"]) == "sustained_pre_terminal"
        and clean(row["roomId"]) in complete_rooms
    }


def load_postsurvey_counts(path: Path) -> Counter[str]:
    fields, rows = read_csv_rows(path)
    require_fields(fields, ["participantId", "surveyId", "item"], path)
    items: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if clean(row["surveyId"]).lower() != "postsurvey":
            continue
        items[clean(row["participantId"])].add(clean(row["item"]))
    return Counter(
        {
            participant_id: len(item_names)
            for participant_id, item_names in items.items()
        }
    )


def load_screening_scores(path: Path) -> dict[str, tuple[int, int]]:
    fields, rows = read_csv_rows(path)
    require_fields(
        fields,
        ["participantId", "timestamp", "score"],
        path,
    )
    latest: dict[str, tuple[int, int]] = {}
    for row_number, row in enumerate(rows, start=2):
        participant_id = clean(row["participantId"])
        timestamp = parse_int(
            row["timestamp"], f"{path} row {row_number} timestamp"
        )
        score = parse_int(row["score"], f"{path} row {row_number} score")
        if participant_id not in latest or timestamp > latest[participant_id][0]:
            latest[participant_id] = (timestamp, score)
    return latest


def load_movements(
    path: Path,
    relevant_rooms: set[str],
) -> dict[tuple[str, str, int], list[int]]:
    fields, rows = read_csv_rows(path)
    require_fields(
        fields,
        ["participantId", "roomId", "time", "gridId"],
        path,
    )
    movements: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row["roomId"])
        if room_id not in relevant_rooms:
            continue
        grid = parse_int(row["gridId"], f"{path} row {row_number} gridId")
        if grid not in INTENDED_GRIDS:
            continue
        participant_id = clean(row["participantId"])
        timestamp = parse_int(row["time"], f"{path} row {row_number} time")
        movements[(room_id, participant_id, grid)].append(timestamp)
    for timestamps in movements.values():
        timestamps.sort()
    return movements


def gap_summary(
    start_ms: int,
    end_ms: int,
    timestamps: Sequence[int],
) -> tuple[int, int, int, int, int | None, int | None, int]:
    """Return count, boundary/internal gaps, first/last time, and max gap."""
    in_task = sorted(time for time in timestamps if start_ms <= time <= end_ms)
    if not in_task:
        duration = end_ms - start_ms
        return 0, duration, 0, duration, None, None, duration
    start_gap = in_task[0] - start_ms
    internal_gaps = [
        later - earlier for earlier, later in zip(in_task, in_task[1:])
    ]
    longest_internal = max(internal_gaps, default=0)
    end_gap = end_ms - in_task[-1]
    longest = max(start_gap, longest_internal, end_gap)
    return (
        len(in_task),
        start_gap,
        longest_internal,
        end_gap,
        in_task[0],
        in_task[-1],
        longest,
    )


def build_activity_rows(
    room_ids: set[str],
    rosters: dict[str, RoomRoster],
    intervals: dict[tuple[str, int], tuple[int, int]],
    movements: dict[tuple[str, str, int], list[int]],
    survey_counts: Counter[str],
    screening_scores: dict[str, tuple[int, int]],
) -> list[ActivityRow]:
    output: list[ActivityRow] = []
    for room_id in sorted(room_ids, key=str.casefold):
        roster = rosters[room_id]
        for player in roster.players:
            for grid in INTENDED_GRIDS:
                start_ms, end_ms = intervals[(room_id, grid)]
                (
                    movement_count,
                    start_gap,
                    longest_internal,
                    end_gap,
                    first_movement,
                    last_movement,
                    longest,
                ) = gap_summary(
                    start_ms,
                    end_ms,
                    movements.get(
                        (room_id, player.participant_id, grid),
                        (),
                    ),
                )
                duration = end_ms - start_ms
                score_row = screening_scores.get(player.participant_id)
                output.append(
                    ActivityRow(
                        room_id=room_id,
                        participant_id=player.participant_id,
                        session_id=player.session_id,
                        player_slot=player.slot,
                        grid=grid,
                        task_start_ms=start_ms,
                        task_end_ms=end_ms,
                        task_duration_ms=duration,
                        movement_count=movement_count,
                        first_movement_ms=first_movement,
                        last_movement_ms=last_movement,
                        start_gap_ms=start_gap,
                        longest_internal_gap_ms=longest_internal,
                        end_gap_ms=end_gap,
                        longest_no_movement_gap_ms=longest,
                        longest_gap_task_share=longest / duration,
                        post_survey_item_count=survey_counts[
                            player.participant_id
                        ],
                        did_post_survey=survey_counts[player.participant_id] > 0,
                        screening_score=(
                            score_row[1] if score_row is not None else None
                        ),
                    )
                )
    return output


def row_as_dict(row: ActivityRow) -> dict[str, object]:
    return {
        "roomId": row.room_id,
        "participantId": row.participant_id,
        "sessionId": row.session_id,
        "playerSlot": row.player_slot,
        "grid": row.grid,
        "taskStartMs": row.task_start_ms,
        "taskEndMs": row.task_end_ms,
        "taskDurationMs": row.task_duration_ms,
        "movementCount": row.movement_count,
        "firstMovementMs": row.first_movement_ms,
        "lastMovementMs": row.last_movement_ms,
        "startGapMs": row.start_gap_ms,
        "longestInternalGapMs": row.longest_internal_gap_ms,
        "endGapMs": row.end_gap_ms,
        "longestNoMovementGapMs": row.longest_no_movement_gap_ms,
        "longestGapSeconds": f"{row.longest_no_movement_gap_ms / 1000:.3f}",
        "longestGapTaskShare": f"{row.longest_gap_task_share:.6f}",
        "postSurveyItemCount": row.post_survey_item_count,
        "didPostSurvey": row.did_post_survey,
        "screeningScore": row.screening_score,
    }


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_room_list(room_ids: Iterable[str]) -> str:
    return "\n".join(
        f"- `{room_id}`" for room_id in sorted(room_ids, key=str.casefold)
    )


def manual_review_flags() -> list[dict[str, object]]:
    """Return the recorded human review decisions for material survey flags."""
    return [
        {
            "roomId": "fSD0GoXhr",
            "participantId": "6a24be9d69598e2374765985",
            "flagCategory": "protocol_nonparticipation_candidate",
            "primaryDecision": "retain_and_test_as_sensitivity",
            "surveyEvidence": (
                "Teammate reported that Bear did almost/absolutely nothing."
            ),
            "decisionRationale": (
                "Objective gap exceeds 300 s, but the player scored 0 in "
                "screening; automatic exclusion could condition on proficiency."
            ),
        },
        {
            "roomId": "XBWT3SP6u",
            "participantId": "69fcce84d48d3926173b5b64",
            "flagCategory": "possible_core_control_failure",
            "primaryDecision": "retain_and_test_as_sensitivity",
            "surveyEvidence": (
                "Participant reported being unable to pick up items or chop "
                "and suspected a nonworking player."
            ),
            "decisionRationale": (
                "All four moved throughout both tasks; affected player also "
                "scored 0 in screening, so technical failure and low "
                "proficiency cannot be separated."
            ),
        },
        {
            "roomId": "T5rgzmUBY",
            "participantId": "6990045689cf6bafc0d83c99",
            "flagCategory": "control_difficulty_possible_user_error",
            "primaryDecision": "retain",
            "surveyEvidence": (
                "Participant reported difficulty picking up food and "
                "explicitly considered user error."
            ),
            "decisionRationale": (
                "Behavior is continuous with a screening score of 0; do not "
                "exclude measured low proficiency."
            ),
        },
        {
            "roomId": "UlrRepXO_",
            "participantId": "5d093f05c79e5a0016796b18",
            "flagCategory": "self_reported_severe_lag",
            "primaryDecision": "retain",
            "surveyEvidence": "Participant reported that the game was very laggy.",
            "decisionRationale": (
                "Movement was continuous and substantial throughout both tasks."
            ),
        },
        {
            "roomId": "1ISDT166k",
            "participantId": "664e835c732628231a08fff5",
            "flagCategory": "mild_lag",
            "primaryDecision": "retain",
            "surveyEvidence": "Participant described the game as a bit laggy.",
            "decisionRationale": "No corroborating participation failure.",
        },
        {
            "roomId": "OqWzxt3pU",
            "participantId": "5fd6dd92bd1eb165c677833c",
            "flagCategory": "mild_glitch_or_lag",
            "primaryDecision": "retain",
            "surveyEvidence": "Controls were described as a little glitchy/laggy.",
            "decisionRationale": "All four remained active across both tasks.",
        },
        {
            "roomId": "SyI-6emLi",
            "participantId": "662c0114735b9f2e17f0a8be",
            "flagCategory": "minor_lag_or_microphone_concern",
            "primaryDecision": "retain",
            "surveyEvidence": (
                "Participant described slight lag and an uncertain microphone issue."
            ),
            "decisionRationale": (
                "The participant called the lag minor and all players were active."
            ),
        },
        {
            "roomId": "fuphCpn-4",
            "participantId": "6a036a0e15a20dd5d24965af",
            "flagCategory": "missing_postsurvey_only",
            "primaryDecision": "retain",
            "surveyEvidence": "One assigned participant has no post-survey.",
            "decisionRationale": (
                "That participant moved throughout both intended tasks."
            ),
        },
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=DEFAULT_VALIDATION_DIR,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--long-gap-seconds",
        type=float,
        default=DEFAULT_LONG_GAP_SECONDS,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory's files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.long_gap_seconds <= 0:
        raise ValueError("--long-gap-seconds must be positive")
    threshold_ms = round(args.long_gap_seconds * 1000)

    data_dir: Path = args.data_dir
    output_dir: Path = args.output_dir
    source_paths = {
        "roster": data_dir / "actual_players_by_room.csv",
        "events": data_dir / "task_events.csv",
        "movements": data_dir / "player_movements.csv",
        "postsurvey": data_dir / "postsurvey_items.csv",
        "screening": data_dir / "game_scores_screening.csv",
        "snap": data_dir / "snap_active_false_report" / "active_false_onsets.csv",
    }

    output_files = [
        "hard_invalid_rooms.csv",
        "invalid_rooms_all.csv",
        "expanded_protocol_exclusions.csv",
        "remaining_primary_task_orders.csv",
        "participant_activity_audit.csv",
        "review_flags_not_excluded.csv",
        "analysis_report.md",
        "run_metadata.json",
    ]
    if output_dir.exists() and not args.overwrite:
        existing = [name for name in output_files if (output_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"Output files already exist in {output_dir}; use --overwrite"
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    rosters = load_rosters(source_paths["roster"])
    sequences, intervals = load_task_events(source_paths["events"])
    complete = strict_complete_rooms(rosters, sequences, intervals)
    incomplete = set(rosters).difference(complete)
    sustained_complete = load_sustained_rooms(source_paths["snap"], complete)
    baseline_invalid = incomplete | sustained_complete
    pre_review_rooms = set(rosters).difference(baseline_invalid)

    survey_counts = load_postsurvey_counts(source_paths["postsurvey"])
    screening_scores = load_screening_scores(source_paths["screening"])
    movements = load_movements(source_paths["movements"], pre_review_rooms)
    activity = build_activity_rows(
        pre_review_rooms,
        rosters,
        intervals,
        movements,
        survey_counts,
        screening_scores,
    )

    prolonged_rows = [
        row
        for row in activity
        if row.longest_no_movement_gap_ms >= threshold_ms
    ]
    hard_cessation_rows = [
        row
        for row in prolonged_rows
        if row.end_gap_ms >= threshold_ms and not row.did_post_survey
    ]
    hard_new_rooms = {row.room_id for row in hard_cessation_rows}
    protocol_candidate_rooms = {row.room_id for row in prolonged_rows}
    hard_invalid = baseline_invalid | hard_new_rooms
    expanded_protocol = baseline_invalid | protocol_candidate_rooms

    hard_rows: list[dict[str, object]] = []
    for room_id in sorted(hard_invalid, key=str.casefold):
        if room_id in incomplete:
            category = "incomplete_task_sequence"
            basis = (
                "Task-end sequence was not exactly 6,9,5,8,4 or 6,9,4,8,5."
            )
        elif room_id in sustained_complete:
            category = "sustained_pre_terminal_snap_inactivity"
            basis = (
                "Complete room with sustained active:false before terminal teardown."
            )
        else:
            candidate = max(
                (row for row in hard_cessation_rows if row.room_id == room_id),
                key=lambda row: row.end_gap_ms,
            )
            category = "late_session_cessation_no_postsurvey"
            basis = (
                f"Participant {candidate.participant_id} had "
                f"{candidate.end_gap_ms / 1000:.3f} s before Grid "
                f"{candidate.grid} ended and submitted no post-survey."
            )
        hard_rows.append(
            {
                "roomId": room_id,
                "primaryExclusionCategory": category,
                "evidenceBasis": basis,
            }
        )

    expanded_rows: list[dict[str, object]] = []
    for room_id in sorted(expanded_protocol, key=str.casefold):
        expanded_rows.append(
            {
                "roomId": room_id,
                "inHardInvalidSet": room_id in hard_invalid,
                "sensitivityOnlyAddition": room_id not in hard_invalid,
            }
        )

    remaining_primary = set(rosters).difference(hard_invalid)
    order_rows: list[dict[str, object]] = []
    order_counts: Counter[str] = Counter()
    for room_id in sorted(remaining_primary, key=str.casefold):
        sequence = sequences[room_id]
        if sequence == (6, 9, 5, 8, 4):
            order = "order 1"
            intended_sequence = "5,4"
        elif sequence == (6, 9, 4, 8, 5):
            order = "order 2"
            intended_sequence = "4,5"
        else:
            raise ValueError(
                f"Primary-retained room {room_id} has unexpected sequence "
                f"{sequence}"
            )
        order_counts[order] += 1
        order_rows.append(
            {
                "roomId": room_id,
                "taskOrder": order,
                "fullGridSequence": ",".join(str(grid) for grid in sequence),
                "intendedGridSequence": intended_sequence,
            }
        )

    activity_dicts = [row_as_dict(row) for row in activity]
    activity_fields = list(activity_dicts[0]) if activity_dicts else []
    hard_fields = [
        "roomId",
        "primaryExclusionCategory",
        "evidenceBasis",
    ]
    write_csv(output_dir / "hard_invalid_rooms.csv", hard_fields, hard_rows)
    write_csv(output_dir / "invalid_rooms_all.csv", hard_fields, hard_rows)
    write_csv(
        output_dir / "expanded_protocol_exclusions.csv",
        ["roomId", "inHardInvalidSet", "sensitivityOnlyAddition"],
        expanded_rows,
    )
    write_csv(
        output_dir / "remaining_primary_task_orders.csv",
        [
            "roomId",
            "taskOrder",
            "fullGridSequence",
            "intendedGridSequence",
        ],
        order_rows,
    )
    write_csv(
        output_dir / "participant_activity_audit.csv",
        activity_fields,
        activity_dicts,
    )
    flags = manual_review_flags()
    write_csv(
        output_dir / "review_flags_not_excluded.csv",
        list(flags[0]),
        flags,
    )

    survey_assignments = [
        player
        for room_id in pre_review_rooms
        for player in rosters[room_id].players
    ]
    survey_assignment_count = sum(
        survey_counts[player.participant_id] > 0
        for player in survey_assignments
    )
    new_hard_label = (
        next(iter(hard_new_rooms)) if hard_new_rooms else "none"
    )
    remaining_primary_count = len(rosters) - len(hard_invalid)
    remaining_expanded = len(rosters) - len(expanded_protocol)
    report = f"""# Post-survey and participation validation audit

## Result

- Rooms in the export: **{len(rosters)}**
- Strictly incomplete rooms: **{len(incomplete)}**
- Complete rooms with sustained pre-terminal SNAP inactivity:
  **{len(sustained_complete)}**
- Confirmed baseline invalid rooms: **{len(baseline_invalid)}**
- New hard-invalid rooms: **{len(hard_new_rooms)}**
- **Primary hard-invalid union: {len(hard_invalid)} rooms**
- Rooms remaining under the primary rule: **{remaining_primary_count}**
- Expanded protocol-nonparticipation union: **{len(expanded_protocol)} rooms**
- Rooms remaining under the expanded rule: **{remaining_expanded}**

The one new hard-invalid room is `{new_hard_label}`.

Among the primary-retained rooms, **{order_counts["order 1"]}** use Order 1
(Grid 5 then Grid 4) and **{order_counts["order 2"]}** use Order 2
(Grid 4 then Grid 5).

## Decision rule and assumption

The primary rule adds a completed room only when an assigned player stops
moving at least **{args.long_gap_seconds:g} seconds before Grid 4 or 5 ends**
and has no post-survey. This is converging evidence of a later-session
cessation, rather than merely low proficiency or poor task performance.

This threshold was selected during a post-hoc data-quality audit rather than
preregistered. Therefore, rooms with severe inactivity but a completed survey,
or self-reported control difficulty at the screening-score floor, are recorded
as sensitivity flags rather than silently removed from the primary
proficiency-gap analysis.

## Post-survey coverage

Before this review, the 29 baseline-remaining rooms represented
{len(survey_assignments)} assigned player-room cases. A post-survey was present
for **{survey_assignment_count}/{len(survey_assignments)}** cases. The two rooms
with one missing response were `fuphCpn-4` and `v6AQFq9e1`; the former had full
movement participation on both intended tasks, while the latter had a
557-second terminal movement gap.

`postsurvey_items.csv` contains participant IDs but no room/session timestamp.
The material candidate participant IDs are unique in the roster, so their room
attribution is unambiguous. Reused participants should be attributed from the
timestamped raw JSON before using their comments for any room-level decision.

## Primary hard-invalid rooms

{format_room_list(hard_invalid)}

## Sensitivity/adjudication flags

- `fSD0GoXhr`: one player had a 419.564-second movement gap and a teammate
  reported near-nonparticipation. The affected player scored 0 in screening.
  Add this room only under an explicit protocol-engagement exclusion rule.
- `XBWT3SP6u`: a player reported core-control failure, but the same player
  scored 0 and was nearly nonfunctional during screening. Treat as a technical
  sensitivity exclusion unless inability to use controls was prespecified as
  invalid.
- `T5rgzmUBY`: retain; the participant explicitly considered user error and
  the difficulty is continuous with a screening score of 0.
- Lag reports without objective cessation (`UlrRepXO_`, `1ISDT166k`,
  `OqWzxt3pU`, and `SyI-6emLi`) are retained.

The expanded protocol-engagement set adds `fSD0GoXhr` to the primary set.

## Reproduction

```bash
python3 scripts/audit_postsurvey_room_validity.py --overwrite
```

Raw inputs are read only. Machine-readable evidence and decisions are in this
directory.
"""
    (output_dir / "analysis_report.md").write_text(
        report,
        encoding="utf-8",
    )

    metadata = {
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "longGapSeconds": args.long_gap_seconds,
        "counts": {
            "rooms": len(rosters),
            "strictComplete": len(complete),
            "incomplete": len(incomplete),
            "sustainedComplete": len(sustained_complete),
            "baselineInvalid": len(baseline_invalid),
            "hardNew": len(hard_new_rooms),
            "hardInvalid": len(hard_invalid),
            "expandedProtocolInvalid": len(expanded_protocol),
            "remainingOrder1": order_counts["order 1"],
            "remainingOrder2": order_counts["order 2"],
        },
        "sourceFiles": [
            {
                "path": str(path),
                "sha256": sha256(path),
            }
            for path in source_paths.values()
        ],
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(
        f"Wrote {len(output_files)} audit files to {output_dir}; "
        f"hard invalid={len(hard_invalid)}, expanded={len(expanded_protocol)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
