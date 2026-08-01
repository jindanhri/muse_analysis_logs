#!/usr/bin/env python3
"""Calculate room-level Spatial Exploration Diversity (SED).

The primary estimate pools post-move cell visits across the two main-task
grids (4 and 5), normalizes one spatial distribution per rostered player, and
averages the six pairwise base-2 Jensen-Shannon divergences in each four-player
room.

Usage:
    python3 scripts/calculate_spatial_exploration_diversity.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0717final")
DEFAULT_EXCLUDED_ROOM = "JM7dHcNmL"

MOVEMENTS_FILENAME = "player_movements.csv"
MAPPING_FILENAME = "retained_30_room_proficiency_mapping.csv"
ROSTERS_FILENAME = "actual_players_by_room.csv"
TASK_EVENTS_FILENAME = "task_events.csv"
HEATMAP_SUMMARY_FILENAME = (
    "player_movement_heatmaps/movement_heatmap_summary.csv"
)

SUMMARY_FILENAME = "spatial_exploration_diversity.csv"
PAIRWISE_FILENAME = "spatial_exploration_diversity_pairwise.csv"
DISTRIBUTIONS_FILENAME = (
    "spatial_exploration_diversity_player_distributions.csv"
)
REPORT_FILENAME = "spatial_exploration_diversity_report.md"

MAIN_GRID_IDS = ("4", "5")
EXPECTED_ALL_GRID_IDS = ("4", "5", "6", "8", "9")
EXPECTED_MAPPING_ROOMS = 30
EXPECTED_ANALYSIS_ROOMS = 29
EXPECTED_PLAYERS_PER_ROOM = 4
GRID_WIDTH = 12
GRID_HEIGHT = 12

Cell = tuple[int, int]
PlayerKey = tuple[str, str]
PlayerGridKey = tuple[str, str, str]
HeatmapKey = tuple[str, str, str, str]


@dataclass(frozen=True)
class RosterPlayer:
    slot: int
    participant_id: str
    session_id: str


@dataclass(frozen=True)
class RoomRoster:
    study_id: str
    room_id: str
    players: tuple[RosterPlayer, ...]


@dataclass(frozen=True)
class TaskWindow:
    start_ms: int
    end_ms: int


@dataclass
class MovementData:
    primary_counts: defaultdict[PlayerKey, Counter[Cell]]
    grid_counts: defaultdict[PlayerGridKey, Counter[Cell]]
    grid_tagged_main_counts: defaultdict[PlayerKey, Counter[Cell]]
    all_counts: defaultdict[PlayerKey, Counter[Cell]]
    moving_only_primary_counts: defaultdict[PlayerKey, Counter[Cell]]
    primary_events: Counter[PlayerKey]
    grid_tagged_main_events: Counter[PlayerKey]
    all_events: Counter[PlayerKey]
    same_cell_primary_events: Counter[str]
    heatmap_group_counts: Counter[HeatmapKey]
    room_grid_ids: defaultdict[str, set[str]]
    total_input_rows: int
    retained_rows: int
    primary_rows: int
    grid_tagged_main_rows: int
    main_rows_before_task_start: int
    main_rows_at_or_after_task_end: int
    maximum_post_end_lag_ms: int
    excluded_room_rows: int
    outside_mapping_rows: int
    same_cell_retained_rows: int
    multi_cell_primary_rows: int
    min_x: int
    max_x: int
    min_y: int
    max_y: int
    observed_grid_ids: tuple[str, ...]


@dataclass(frozen=True)
class PairwiseResult:
    room_id: str
    first: RosterPlayer
    second: RosterPlayer
    primary_jsd: float
    grid_4_jsd: float
    grid_5_jsd: float
    mean_grid_specific_jsd: float
    grid_tagged_main_jsd: float
    all_recorded_grids_jsd: float
    moving_only_primary_jsd: float
    first_primary_events: int
    second_primary_events: int


@dataclass(frozen=True)
class RoomResult:
    room_id: str
    primary_sed: float
    grid_4_sed: float
    grid_5_sed: float
    mean_grid_specific_sed: float
    grid_tagged_main_sed: float
    all_recorded_grids_sed: float
    moving_only_primary_sed: float
    main_task_movement_events: int
    grid_tagged_main_movement_events: int
    all_recorded_movement_events: int
    same_cell_main_task_events: int
    unique_main_task_cells: int
    all_recorded_grid_ids: tuple[str, ...]
    players: tuple[RosterPlayer, ...]
    player_main_task_events: tuple[int, ...]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate whole-main-session Spatial Exploration Diversity "
            "for the retained four-player rooms."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Input directory. Defaults to {DEFAULT_DATA_DIR}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. Defaults to --data-dir.",
    )
    parser.add_argument(
        "--exclude-room",
        default=DEFAULT_EXCLUDED_ROOM,
        help=(
            "Exact retained room ID to exclude. "
            f"Defaults to {DEFAULT_EXCLUDED_ROOM}."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing SED output files.",
    )
    return parser.parse_args(argv)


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


def parse_int(value: object, label: str) -> int:
    raw_value = clean_cell(value)
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError(
            f"{label} must be an integer; found {raw_value!r}"
        ) from error


def load_mapping_rosters(
    path: Path,
) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    fieldnames, rows = read_csv_rows(path)
    required = ["roomId"]
    required.extend(
        f"player{slot}ParticipantId"
        for slot in range(1, EXPECTED_PLAYERS_PER_ROOM + 1)
    )
    require_fields(fieldnames, required, path)

    room_order: list[str] = []
    participants_by_room: dict[str, tuple[str, ...]] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{path} row {row_number} has a blank roomId")
        if room_id in participants_by_room:
            raise ValueError(f"{path} repeats roomId {room_id!r}")
        participants = tuple(
            clean_cell(row.get(f"player{slot}ParticipantId"))
            for slot in range(1, EXPECTED_PLAYERS_PER_ROOM + 1)
        )
        if any(not participant for participant in participants):
            raise ValueError(
                f"{path} room {room_id!r} has a blank participant ID"
            )
        if len(set(participants)) != EXPECTED_PLAYERS_PER_ROOM:
            raise ValueError(
                f"{path} room {room_id!r} does not contain four unique players"
            )
        room_order.append(room_id)
        participants_by_room[room_id] = participants

    if len(room_order) != EXPECTED_MAPPING_ROOMS:
        raise ValueError(
            f"Expected {EXPECTED_MAPPING_ROOMS} retained mapping rooms; "
            f"found {len(room_order)}"
        )
    return room_order, participants_by_room


def load_actual_rosters(
    path: Path,
    room_order: Sequence[str],
    mapping_participants: Mapping[str, tuple[str, ...]],
) -> dict[str, RoomRoster]:
    fieldnames, rows = read_csv_rows(path)
    required = ["studyId", "roomId", "playerCount", "extraPlayers"]
    for slot in range(1, EXPECTED_PLAYERS_PER_ROOM + 1):
        required.extend(
            [
                f"player{slot}ParticipantId",
                f"player{slot}SessionId",
            ]
        )
    require_fields(fieldnames, required, path)

    mapping_rooms = set(room_order)
    rosters: dict[str, RoomRoster] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in mapping_rooms:
            continue
        if room_id in rosters:
            raise ValueError(f"{path} repeats retained roomId {room_id!r}")
        player_count = parse_int(
            row.get("playerCount"),
            f"{path} row {row_number} playerCount",
        )
        if player_count != EXPECTED_PLAYERS_PER_ROOM:
            raise ValueError(
                f"{path} room {room_id!r} has playerCount={player_count}; "
                f"expected {EXPECTED_PLAYERS_PER_ROOM}"
            )
        if clean_cell(row.get("extraPlayers")):
            raise ValueError(
                f"{path} room {room_id!r} contains extraPlayers"
            )
        study_id = clean_cell(row.get("studyId"))
        if not study_id:
            raise ValueError(f"{path} room {room_id!r} has a blank studyId")

        players = tuple(
            RosterPlayer(
                slot=slot,
                participant_id=clean_cell(
                    row.get(f"player{slot}ParticipantId")
                ),
                session_id=clean_cell(row.get(f"player{slot}SessionId")),
            )
            for slot in range(1, EXPECTED_PLAYERS_PER_ROOM + 1)
        )
        if any(
            not player.participant_id or not player.session_id
            for player in players
        ):
            raise ValueError(
                f"{path} room {room_id!r} has a blank participant/session ID"
            )
        actual_participants = tuple(
            player.participant_id for player in players
        )
        if actual_participants != mapping_participants[room_id]:
            raise ValueError(
                f"Participant roster/order mismatch for room {room_id!r} "
                f"between {path} and the retained mapping"
            )
        rosters[room_id] = RoomRoster(
            study_id=study_id,
            room_id=room_id,
            players=players,
        )

    missing = [room for room in room_order if room not in rosters]
    if missing:
        raise ValueError(
            f"{path} is missing retained room(s): {', '.join(missing)}"
        )
    return rosters


def select_analysis_rosters(
    room_order: Sequence[str],
    all_rosters: Mapping[str, RoomRoster],
    excluded_rooms: set[str],
) -> list[RoomRoster]:
    unknown = excluded_rooms.difference(room_order)
    if unknown:
        raise ValueError(
            "Requested room exclusion(s) not present in retained mapping: "
            + ", ".join(sorted(unknown))
        )
    selected = [
        all_rosters[room_id]
        for room_id in room_order
        if room_id not in excluded_rooms
    ]
    if (
        excluded_rooms == {DEFAULT_EXCLUDED_ROOM}
        and len(selected) != EXPECTED_ANALYSIS_ROOMS
    ):
        raise ValueError(
            f"Expected {EXPECTED_ANALYSIS_ROOMS} rooms after excluding "
            f"{DEFAULT_EXCLUDED_ROOM}; found {len(selected)}"
        )
    return selected


def load_task_windows(
    path: Path,
    selected_rosters: Sequence[RoomRoster],
) -> dict[tuple[str, str], TaskWindow]:
    """Load one half-open [start, end) window per retained main grid."""

    fieldnames, rows = read_csv_rows(path)
    require_fields(
        fieldnames,
        ["roomId", "timestamp", "grid", "action"],
        path,
    )
    selected_rooms = {roster.room_id for roster in selected_rosters}
    endpoints: defaultdict[
        tuple[str, str], dict[str, int]
    ] = defaultdict(dict)
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        grid_id = clean_cell(row.get("grid"))
        if room_id not in selected_rooms or grid_id not in MAIN_GRID_IDS:
            continue
        action = clean_cell(row.get("action"))
        if action not in {"task_start", "task_end"}:
            raise ValueError(
                f"{path} row {row_number} has unexpected action {action!r}"
            )
        key = (room_id, grid_id)
        if action in endpoints[key]:
            raise ValueError(
                f"{path} repeats {action!r} for room/grid {key!r}"
            )
        endpoints[key][action] = parse_int(
            row.get("timestamp"),
            f"{path} row {row_number} timestamp",
        )

    expected_keys = {
        (roster.room_id, grid_id)
        for roster in selected_rosters
        for grid_id in MAIN_GRID_IDS
    }
    if set(endpoints) != expected_keys:
        missing = sorted(expected_keys.difference(endpoints))
        extra = sorted(set(endpoints).difference(expected_keys))
        raise ValueError(
            f"{path} main-task window keys differ from the retained cohort: "
            f"{len(missing)} missing, {len(extra)} extra"
        )

    windows: dict[tuple[str, str], TaskWindow] = {}
    for key in sorted(endpoints):
        endpoint = endpoints[key]
        if set(endpoint) != {"task_start", "task_end"}:
            raise ValueError(
                f"{path} room/grid {key!r} lacks a start or end event"
            )
        start_ms = endpoint["task_start"]
        end_ms = endpoint["task_end"]
        if start_ms >= end_ms:
            raise ValueError(
                f"{path} room/grid {key!r} has a non-positive task window"
            )
        windows[key] = TaskWindow(start_ms=start_ms, end_ms=end_ms)
    return windows


def is_primary_task_event(
    room_id: str,
    grid_id: str,
    time_ms: int,
    task_windows: Mapping[tuple[str, str], TaskWindow],
) -> bool:
    """Return whether an event falls in a main-grid half-open task window."""

    if grid_id not in MAIN_GRID_IDS:
        return False
    window = task_windows[(room_id, grid_id)]
    return window.start_ms <= time_ms < window.end_ms


def load_movement_data(
    path: Path,
    all_rosters: Mapping[str, RoomRoster],
    selected_rosters: Sequence[RoomRoster],
    excluded_rooms: set[str],
    task_windows: Mapping[tuple[str, str], TaskWindow],
) -> MovementData:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")

    selected_by_room = {
        roster.room_id: roster for roster in selected_rosters
    }
    expected_assignments = {
        (
            roster.room_id,
            player.participant_id,
        ): (roster.study_id, player.session_id)
        for roster in selected_rosters
        for player in roster.players
    }
    selected_rooms = set(selected_by_room)
    mapping_rooms = set(all_rosters)

    primary_counts: defaultdict[PlayerKey, Counter[Cell]] = defaultdict(
        Counter
    )
    grid_counts: defaultdict[PlayerGridKey, Counter[Cell]] = defaultdict(
        Counter
    )
    grid_tagged_main_counts: defaultdict[
        PlayerKey, Counter[Cell]
    ] = defaultdict(Counter)
    all_counts: defaultdict[PlayerKey, Counter[Cell]] = defaultdict(Counter)
    moving_only_primary_counts: defaultdict[
        PlayerKey, Counter[Cell]
    ] = defaultdict(Counter)
    primary_events: Counter[PlayerKey] = Counter()
    grid_tagged_main_events: Counter[PlayerKey] = Counter()
    all_events: Counter[PlayerKey] = Counter()
    same_cell_primary_events: Counter[str] = Counter()
    heatmap_group_counts: Counter[HeatmapKey] = Counter()
    room_grid_ids: defaultdict[str, set[str]] = defaultdict(set)

    total_input_rows = 0
    retained_rows = 0
    primary_rows = 0
    grid_tagged_main_rows = 0
    main_rows_before_task_start = 0
    main_rows_at_or_after_task_end = 0
    maximum_post_end_lag_ms = 0
    excluded_room_rows = 0
    outside_mapping_rows = 0
    same_cell_retained_rows = 0
    multi_cell_primary_rows = 0
    observed_grid_ids: set[str] = set()
    observed_x: list[int] = []
    observed_y: list[int] = []

    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = [
            "participantId",
            "studyId",
            "roomId",
            "time",
            "sessionId",
            "gridId",
            "gridName",
            "fromX",
            "fromY",
            "toX",
            "toY",
            "cellX",
            "cellY",
        ]
        require_fields(reader.fieldnames or [], required, path)

        for row_number, row in enumerate(reader, start=2):
            total_input_rows += 1
            room_id = clean_cell(row.get("roomId"))
            if room_id not in selected_rooms:
                if room_id in excluded_rooms:
                    excluded_room_rows += 1
                elif room_id not in mapping_rooms:
                    outside_mapping_rows += 1
                continue

            participant_id = clean_cell(row.get("participantId"))
            assignment_key = (room_id, participant_id)
            expected = expected_assignments.get(assignment_key)
            if expected is None:
                raise ValueError(
                    f"{path} row {row_number} contains non-roster player "
                    f"{participant_id!r} in retained room {room_id!r}"
                )
            study_id = clean_cell(row.get("studyId"))
            session_id = clean_cell(row.get("sessionId"))
            if (study_id, session_id) != expected:
                raise ValueError(
                    f"{path} row {row_number} assignment mismatch for "
                    f"room/player {assignment_key!r}: found "
                    f"{(study_id, session_id)!r}, expected {expected!r}"
                )
            time_ms = parse_int(
                row.get("time"), f"{path} row {row_number} time"
            )
            grid_id = clean_cell(row.get("gridId"))
            grid_name = clean_cell(row.get("gridName"))
            if not grid_id or not grid_name:
                raise ValueError(
                    f"{path} row {row_number} has a blank grid ID/name"
                )

            cell_x = parse_int(
                row.get("cellX"), f"{path} row {row_number} cellX"
            )
            cell_y = parse_int(
                row.get("cellY"), f"{path} row {row_number} cellY"
            )
            from_x = parse_int(
                row.get("fromX"), f"{path} row {row_number} fromX"
            )
            from_y = parse_int(
                row.get("fromY"), f"{path} row {row_number} fromY"
            )
            to_x = parse_int(
                row.get("toX"), f"{path} row {row_number} toX"
            )
            to_y = parse_int(
                row.get("toY"), f"{path} row {row_number} toY"
            )
            if (cell_x, cell_y) != (to_x, to_y):
                raise ValueError(
                    f"{path} row {row_number} cellX/cellY differs from toX/toY"
                )
            if not (0 <= cell_x < GRID_WIDTH and 0 <= cell_y < GRID_HEIGHT):
                raise ValueError(
                    f"{path} row {row_number} cell {(cell_x, cell_y)!r} "
                    f"is outside the {GRID_WIDTH}x{GRID_HEIGHT} support"
                )

            player_key = (room_id, participant_id)
            cell = (cell_x, cell_y)
            retained_rows += 1
            observed_grid_ids.add(grid_id)
            room_grid_ids[room_id].add(grid_id)
            observed_x.append(cell_x)
            observed_y.append(cell_y)
            all_counts[player_key][cell] += 1
            all_events[player_key] += 1
            heatmap_group_counts[
                (room_id, participant_id, grid_id, grid_name)
            ] += 1

            is_same_cell = (from_x, from_y) == (to_x, to_y)
            if is_same_cell:
                same_cell_retained_rows += 1
            if grid_id in MAIN_GRID_IDS:
                grid_tagged_main_rows += 1
                grid_tagged_main_counts[player_key][cell] += 1
                grid_tagged_main_events[player_key] += 1
                window = task_windows[(room_id, grid_id)]
                if time_ms < window.start_ms:
                    main_rows_before_task_start += 1
                elif time_ms >= window.end_ms:
                    main_rows_at_or_after_task_end += 1
                    maximum_post_end_lag_ms = max(
                        maximum_post_end_lag_ms,
                        time_ms - window.end_ms,
                    )
            if is_primary_task_event(
                room_id, grid_id, time_ms, task_windows
            ):
                primary_rows += 1
                primary_counts[player_key][cell] += 1
                primary_events[player_key] += 1
                grid_counts[(room_id, participant_id, grid_id)][cell] += 1
                if is_same_cell:
                    same_cell_primary_events[room_id] += 1
                else:
                    moving_only_primary_counts[player_key][cell] += 1
                if abs(to_x - from_x) + abs(to_y - from_y) > 1:
                    multi_cell_primary_rows += 1

    if total_input_rows == 0:
        raise ValueError(f"{path} contains no movement rows")
    if tuple(sorted(observed_grid_ids, key=int)) != EXPECTED_ALL_GRID_IDS:
        raise ValueError(
            "Unexpected retained-cohort grid IDs: "
            + ", ".join(sorted(observed_grid_ids, key=int))
        )
    if grid_tagged_main_rows != (
        primary_rows
        + main_rows_before_task_start
        + main_rows_at_or_after_task_end
    ):
        raise AssertionError("Main-grid task-window partition is inconsistent")

    for roster in selected_rosters:
        for player in roster.players:
            player_key = (roster.room_id, player.participant_id)
            if not primary_counts[player_key]:
                raise ValueError(
                    f"Player {player.participant_id!r} in room "
                    f"{roster.room_id!r} has no main-task movement"
                )
            if not all_counts[player_key]:
                raise ValueError(
                    f"Player {player.participant_id!r} in room "
                    f"{roster.room_id!r} has no movement"
                )
            if not moving_only_primary_counts[player_key]:
                raise ValueError(
                    f"Player {player.participant_id!r} in room "
                    f"{roster.room_id!r} has no non-no-op main-task movement"
                )
            for grid_id in MAIN_GRID_IDS:
                if not grid_counts[
                    (roster.room_id, player.participant_id, grid_id)
                ]:
                    raise ValueError(
                        f"Player {player.participant_id!r} in room "
                        f"{roster.room_id!r} has no grid-{grid_id} movement"
                    )

    return MovementData(
        primary_counts=primary_counts,
        grid_counts=grid_counts,
        grid_tagged_main_counts=grid_tagged_main_counts,
        all_counts=all_counts,
        moving_only_primary_counts=moving_only_primary_counts,
        primary_events=primary_events,
        grid_tagged_main_events=grid_tagged_main_events,
        all_events=all_events,
        same_cell_primary_events=same_cell_primary_events,
        heatmap_group_counts=heatmap_group_counts,
        room_grid_ids=room_grid_ids,
        total_input_rows=total_input_rows,
        retained_rows=retained_rows,
        primary_rows=primary_rows,
        grid_tagged_main_rows=grid_tagged_main_rows,
        main_rows_before_task_start=main_rows_before_task_start,
        main_rows_at_or_after_task_end=main_rows_at_or_after_task_end,
        maximum_post_end_lag_ms=maximum_post_end_lag_ms,
        excluded_room_rows=excluded_room_rows,
        outside_mapping_rows=outside_mapping_rows,
        same_cell_retained_rows=same_cell_retained_rows,
        multi_cell_primary_rows=multi_cell_primary_rows,
        min_x=min(observed_x),
        max_x=max(observed_x),
        min_y=min(observed_y),
        max_y=max(observed_y),
        observed_grid_ids=tuple(sorted(observed_grid_ids, key=int)),
    )


def validate_heatmap_summary(
    path: Path,
    selected_rosters: Sequence[RoomRoster],
    expected_counts: Mapping[HeatmapKey, int],
) -> int:
    fieldnames, rows = read_csv_rows(path)
    require_fields(
        fieldnames,
        [
            "roomId",
            "participantId",
            "gridId",
            "gridName",
            "movementEvents",
        ],
        path,
    )
    selected_rooms = {roster.room_id for roster in selected_rosters}
    actual: dict[HeatmapKey, int] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in selected_rooms:
            continue
        key = (
            room_id,
            clean_cell(row.get("participantId")),
            clean_cell(row.get("gridId")),
            clean_cell(row.get("gridName")),
        )
        if key in actual:
            raise ValueError(f"{path} repeats heatmap group {key!r}")
        actual[key] = parse_int(
            row.get("movementEvents"),
            f"{path} row {row_number} movementEvents",
        )

    if actual != dict(expected_counts):
        missing = sorted(set(expected_counts).difference(actual))
        extra = sorted(set(actual).difference(expected_counts))
        changed = sorted(
            key
            for key in set(actual).intersection(expected_counts)
            if actual[key] != expected_counts[key]
        )
        raise ValueError(
            f"{path} does not match raw movement groups: "
            f"{len(missing)} missing, {len(extra)} extra, "
            f"{len(changed)} count mismatches"
        )
    return len(actual)


def jensen_shannon_divergence(
    first_counts: Mapping[Cell, int],
    second_counts: Mapping[Cell, int],
) -> float:
    """Return base-2 Jensen-Shannon divergence, not its square root."""

    first_total = sum(first_counts.values())
    second_total = sum(second_counts.values())
    if first_total <= 0 or second_total <= 0:
        raise ValueError("Jensen-Shannon inputs must both have positive mass")

    divergence = 0.0
    for cell in set(first_counts).union(second_counts):
        first = first_counts.get(cell, 0) / first_total
        second = second_counts.get(cell, 0) / second_total
        midpoint = (first + second) / 2
        if first:
            divergence += 0.5 * first * math.log2(first / midpoint)
        if second:
            divergence += 0.5 * second * math.log2(second / midpoint)

    if -1e-15 < divergence < 0:
        divergence = 0.0
    if 1 < divergence < 1 + 1e-15:
        divergence = 1.0
    if not 0 <= divergence <= 1:
        raise ArithmeticError(
            f"Base-2 Jensen-Shannon divergence is out of range: {divergence}"
        )
    return divergence


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        raise ValueError("Cannot average an empty sequence")
    return sum(materialized) / len(materialized)


def calculate_results(
    rosters: Sequence[RoomRoster],
    movements: MovementData,
) -> tuple[list[RoomResult], list[PairwiseResult]]:
    room_results: list[RoomResult] = []
    pairwise_results: list[PairwiseResult] = []

    for roster in rosters:
        room_pairs: list[PairwiseResult] = []
        for first, second in itertools.combinations(roster.players, 2):
            first_key = (roster.room_id, first.participant_id)
            second_key = (roster.room_id, second.participant_id)
            grid_4_jsd = jensen_shannon_divergence(
                movements.grid_counts[
                    (roster.room_id, first.participant_id, "4")
                ],
                movements.grid_counts[
                    (roster.room_id, second.participant_id, "4")
                ],
            )
            grid_5_jsd = jensen_shannon_divergence(
                movements.grid_counts[
                    (roster.room_id, first.participant_id, "5")
                ],
                movements.grid_counts[
                    (roster.room_id, second.participant_id, "5")
                ],
            )
            result = PairwiseResult(
                room_id=roster.room_id,
                first=first,
                second=second,
                primary_jsd=jensen_shannon_divergence(
                    movements.primary_counts[first_key],
                    movements.primary_counts[second_key],
                ),
                grid_4_jsd=grid_4_jsd,
                grid_5_jsd=grid_5_jsd,
                mean_grid_specific_jsd=(grid_4_jsd + grid_5_jsd) / 2,
                grid_tagged_main_jsd=jensen_shannon_divergence(
                    movements.grid_tagged_main_counts[first_key],
                    movements.grid_tagged_main_counts[second_key],
                ),
                all_recorded_grids_jsd=jensen_shannon_divergence(
                    movements.all_counts[first_key],
                    movements.all_counts[second_key],
                ),
                moving_only_primary_jsd=jensen_shannon_divergence(
                    movements.moving_only_primary_counts[first_key],
                    movements.moving_only_primary_counts[second_key],
                ),
                first_primary_events=movements.primary_events[first_key],
                second_primary_events=movements.primary_events[second_key],
            )
            room_pairs.append(result)
            pairwise_results.append(result)

        expected_pairs = (
            EXPECTED_PLAYERS_PER_ROOM * (EXPECTED_PLAYERS_PER_ROOM - 1) // 2
        )
        if len(room_pairs) != expected_pairs:
            raise AssertionError(
                f"Room {roster.room_id!r} produced {len(room_pairs)} pairs"
            )

        player_keys = [
            (roster.room_id, player.participant_id)
            for player in roster.players
        ]
        room_results.append(
            RoomResult(
                room_id=roster.room_id,
                primary_sed=mean(pair.primary_jsd for pair in room_pairs),
                grid_4_sed=mean(pair.grid_4_jsd for pair in room_pairs),
                grid_5_sed=mean(pair.grid_5_jsd for pair in room_pairs),
                mean_grid_specific_sed=mean(
                    pair.mean_grid_specific_jsd for pair in room_pairs
                ),
                grid_tagged_main_sed=mean(
                    pair.grid_tagged_main_jsd for pair in room_pairs
                ),
                all_recorded_grids_sed=mean(
                    pair.all_recorded_grids_jsd for pair in room_pairs
                ),
                moving_only_primary_sed=mean(
                    pair.moving_only_primary_jsd for pair in room_pairs
                ),
                main_task_movement_events=sum(
                    movements.primary_events[key] for key in player_keys
                ),
                grid_tagged_main_movement_events=sum(
                    movements.grid_tagged_main_events[key]
                    for key in player_keys
                ),
                all_recorded_movement_events=sum(
                    movements.all_events[key] for key in player_keys
                ),
                same_cell_main_task_events=movements.same_cell_primary_events[
                    roster.room_id
                ],
                unique_main_task_cells=len(
                    set().union(
                        *(
                            set(movements.primary_counts[key])
                            for key in player_keys
                        )
                    )
                ),
                all_recorded_grid_ids=tuple(
                    sorted(movements.room_grid_ids[roster.room_id], key=int)
                ),
                players=roster.players,
                player_main_task_events=tuple(
                    movements.primary_events[key] for key in player_keys
                ),
            )
        )

    return room_results, pairwise_results


def format_float(value: float) -> str:
    return f"{value:.12f}"


def summary_fields() -> list[str]:
    fields = [
        "roomId",
        "spatialExplorationDiversity",
        "participantCount",
        "pairCount",
        "includedGridIds",
        "taskWindowConvention",
        "distributionScope",
        "jsdLogBase",
        "smoothing",
        "sameCellEventsIncluded",
        "gridWidth",
        "gridHeight",
        "mainTaskMovementEvents",
        "uniqueMainTaskCells",
        "grid4SpatialExplorationDiversity",
        "grid5SpatialExplorationDiversity",
        "meanGridSpecificSpatialExplorationDiversity",
        "gridTaggedMainTaskPooledCellSpatialExplorationDiversity",
        "allRecordedPhasesPooledCellSpatialExplorationDiversity",
        "movingOnlyMainTaskSpatialExplorationDiversity",
        "allRecordedScopeGridIds",
        "gridTaggedMainTaskMovementEvents",
        "allRecordedMovementEvents",
        "sameCellMainTaskEvents",
    ]
    for slot in range(1, EXPECTED_PLAYERS_PER_ROOM + 1):
        fields.extend(
            [
                f"player{slot}ParticipantId",
                f"player{slot}SessionId",
                f"player{slot}MainTaskMovementEvents",
            ]
        )
    return fields


def build_summary_rows(
    results: Sequence[RoomResult],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        row: dict[str, object] = {
            "roomId": result.room_id,
            "spatialExplorationDiversity": format_float(result.primary_sed),
            "participantCount": len(result.players),
            "pairCount": len(result.players) * (len(result.players) - 1) // 2,
            "includedGridIds": "|".join(MAIN_GRID_IDS),
            "taskWindowConvention": "[task_start,task_end)",
            "distributionScope": (
                "pooled_cellX_cellY_across_main_task_windows"
            ),
            "jsdLogBase": 2,
            "smoothing": "none",
            "sameCellEventsIncluded": "true",
            "gridWidth": GRID_WIDTH,
            "gridHeight": GRID_HEIGHT,
            "mainTaskMovementEvents": result.main_task_movement_events,
            "uniqueMainTaskCells": result.unique_main_task_cells,
            "grid4SpatialExplorationDiversity": format_float(
                result.grid_4_sed
            ),
            "grid5SpatialExplorationDiversity": format_float(
                result.grid_5_sed
            ),
            "meanGridSpecificSpatialExplorationDiversity": format_float(
                result.mean_grid_specific_sed
            ),
            (
                "gridTaggedMainTaskPooledCell"
                "SpatialExplorationDiversity"
            ): format_float(result.grid_tagged_main_sed),
            (
                "allRecordedPhasesPooledCell"
                "SpatialExplorationDiversity"
            ): format_float(result.all_recorded_grids_sed),
            "movingOnlyMainTaskSpatialExplorationDiversity": format_float(
                result.moving_only_primary_sed
            ),
            "allRecordedScopeGridIds": "|".join(
                result.all_recorded_grid_ids
            ),
            "gridTaggedMainTaskMovementEvents": (
                result.grid_tagged_main_movement_events
            ),
            "allRecordedMovementEvents": result.all_recorded_movement_events,
            "sameCellMainTaskEvents": result.same_cell_main_task_events,
        }
        for player, event_count in zip(
            result.players,
            result.player_main_task_events,
            strict=True,
        ):
            row[f"player{player.slot}ParticipantId"] = player.participant_id
            row[f"player{player.slot}SessionId"] = player.session_id
            row[f"player{player.slot}MainTaskMovementEvents"] = event_count
        rows.append(row)
    return rows


PAIRWISE_FIELDS = [
    "roomId",
    "scope",
    "jsdLogBase",
    "smoothing",
    "sameCellEventsIncluded",
    "taskWindowConvention",
    "participant1Slot",
    "participant1Id",
    "participant1SessionId",
    "participant2Slot",
    "participant2Id",
    "participant2SessionId",
    "participant1MainTaskMovementEvents",
    "participant2MainTaskMovementEvents",
    "jensenShannonDivergence",
    "grid4JensenShannonDivergence",
    "grid5JensenShannonDivergence",
    "meanGridSpecificJensenShannonDivergence",
    "gridTaggedMainTaskPooledCellJensenShannonDivergence",
    "allRecordedPhasesPooledCellJensenShannonDivergence",
    "movingOnlyMainTaskJensenShannonDivergence",
]


def build_pairwise_rows(
    results: Sequence[PairwiseResult],
) -> list[dict[str, object]]:
    return [
        {
            "roomId": result.room_id,
            "scope": "pooled_cellX_cellY_across_main_task_windows",
            "jsdLogBase": 2,
            "smoothing": "none",
            "sameCellEventsIncluded": "true",
            "taskWindowConvention": "[task_start,task_end)",
            "participant1Slot": result.first.slot,
            "participant1Id": result.first.participant_id,
            "participant1SessionId": result.first.session_id,
            "participant2Slot": result.second.slot,
            "participant2Id": result.second.participant_id,
            "participant2SessionId": result.second.session_id,
            "participant1MainTaskMovementEvents": (
                result.first_primary_events
            ),
            "participant2MainTaskMovementEvents": (
                result.second_primary_events
            ),
            "jensenShannonDivergence": format_float(result.primary_jsd),
            "grid4JensenShannonDivergence": format_float(result.grid_4_jsd),
            "grid5JensenShannonDivergence": format_float(result.grid_5_jsd),
            "meanGridSpecificJensenShannonDivergence": format_float(
                result.mean_grid_specific_jsd
            ),
            (
                "gridTaggedMainTaskPooledCell"
                "JensenShannonDivergence"
            ): format_float(result.grid_tagged_main_jsd),
            (
                "allRecordedPhasesPooledCell"
                "JensenShannonDivergence"
            ): format_float(result.all_recorded_grids_jsd),
            "movingOnlyMainTaskJensenShannonDivergence": format_float(
                result.moving_only_primary_jsd
            ),
        }
        for result in results
    ]


DISTRIBUTION_FIELDS = [
    "roomId",
    "distributionScope",
    "includedGridIds",
    "taskWindowConvention",
    "playerSlot",
    "participantId",
    "sessionId",
    "cellX",
    "cellY",
    "grid4VisitCount",
    "grid5VisitCount",
    "visitCount",
    "visitProbability",
]


def build_distribution_rows(
    rosters: Sequence[RoomRoster],
    movements: MovementData,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for roster in rosters:
        for player in roster.players:
            player_key = (roster.room_id, player.participant_id)
            primary = movements.primary_counts[player_key]
            total = sum(primary.values())
            grid_4 = movements.grid_counts[
                (roster.room_id, player.participant_id, "4")
            ]
            grid_5 = movements.grid_counts[
                (roster.room_id, player.participant_id, "5")
            ]
            for cell in sorted(primary):
                visit_count = primary[cell]
                rows.append(
                    {
                        "roomId": roster.room_id,
                        "distributionScope": (
                            "pooled_cellX_cellY_across_main_task_windows"
                        ),
                        "includedGridIds": "|".join(MAIN_GRID_IDS),
                        "taskWindowConvention": "[task_start,task_end)",
                        "playerSlot": player.slot,
                        "participantId": player.participant_id,
                        "sessionId": player.session_id,
                        "cellX": cell[0],
                        "cellY": cell[1],
                        "grid4VisitCount": grid_4[cell],
                        "grid5VisitCount": grid_5[cell],
                        "visitCount": visit_count,
                        "visitProbability": format_float(
                            visit_count / total
                        ),
                    }
                )
    return rows


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "sd": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


def build_report(
    room_results: Sequence[RoomResult],
    pairwise_results: Sequence[PairwiseResult],
    movements: MovementData,
    heatmap_group_count: int,
    excluded_rooms: Sequence[str],
    input_paths: Mapping[str, Path],
) -> str:
    primary = [result.primary_sed for result in room_results]
    grid_4 = [result.grid_4_sed for result in room_results]
    grid_5 = [result.grid_5_sed for result in room_results]
    mean_grid = [
        result.mean_grid_specific_sed for result in room_results
    ]
    grid_tagged_main = [
        result.grid_tagged_main_sed for result in room_results
    ]
    all_recorded = [
        result.all_recorded_grids_sed for result in room_results
    ]
    moving_only = [
        result.moving_only_primary_sed for result in room_results
    ]
    primary_stats = describe(primary)
    minimum_room = min(room_results, key=lambda result: result.primary_sed)
    maximum_room = max(room_results, key=lambda result: result.primary_sed)
    main_same_cell = sum(
        result.same_cell_main_task_events for result in room_results
    )
    player_primary_events = [
        event_count
        for result in room_results
        for event_count in result.player_main_task_events
    ]
    input_hash_lines = "\n".join(
        f"- `{path.name}` SHA-256: `{sha256_file(path)}`"
        for path in input_paths.values()
    )
    exclusion_text = ", ".join(f"`{room}`" for room in excluded_rooms)

    return f"""# Spatial Exploration Diversity

## Result

The primary whole-main-session Spatial Exploration Diversity (SED) was
calculated for **{len(room_results)} rooms / {len(room_results) * 4} players**.
Room SED has mean **{primary_stats['mean']:.12f}**, median
**{primary_stats['median']:.12f}**, and sample SD
**{primary_stats['sd']:.12f}**. It ranges from
**{minimum_room.primary_sed:.12f}** (`{minimum_room.room_id}`) to
**{maximum_room.primary_sed:.12f}** (`{maximum_room.room_id}`).

Higher SED means that the four players concentrated their recorded cell visits
in more different parts of the game grid. Base-2 JSD bounds the metric in
[0, 1].

## Primary definition

The primary scope is all recorded post-move visits within the half-open
`[task_start, task_end)` windows for the two main tasks, grid IDs 4 and 5,
pooled before normalization. Task timing/order and existing repository
analysis conventions identify grid 6 as practice, grid 9 as transition, and
grid 8 as break, so those phases are not part of the primary game-task
estimate.

For player i and cell c:

`P_i(c) = visits_i(c) / sum_c visits_i(c)`.

For each unordered player pair, with `M = (P_i + P_j) / 2`:

`JSD_2(P_i, P_j) = 0.5 KL_2(P_i || M) + 0.5 KL_2(P_j || M)`.

The room SED is the arithmetic mean of all six pairwise divergences:

`SED = sum_{{i<j}} JSD_2(P_i, P_j) / 6`.

No pseudocount or smoothing is used; zero-probability terms contribute zero.
This is the divergence itself, not the square-root Jensen-Shannon distance.
The visit-frequency definition follows Nguyen, Woolley, and Gonzalez,
*Measuring Implicit Spatial Coordination in Teams* (2025),
https://arxiv.org/abs/2509.09314.

## Cohort and matching

- Authoritative cohort: the 30 rooms and four participant slots in
  `{MAPPING_FILENAME}`.
- Excluded for consistency with the repository's 29-room analyses:
  {exclusion_text}. This is a cohort/user-requested exclusion, not a movement
  quality failure.
- Every retained mapping roster and player-slot order exactly matches
  `{ROSTERS_FILENAME}`.
- Every included movement row matches room ID, participant ID, session ID, and
  study ID to that roster. Matching was never performed on participant ID
  alone.
- All {len(room_results) * 4} players have nonempty distributions in both main
  grids. Every room therefore has N=4 and exactly six defined pairs.

## Movement-data audit

- Raw movement rows: {movements.total_input_rows:,}.
- Rows in the analyzed {len(room_results)} rooms across all recorded phases:
  {movements.retained_rows:,}.
- Grid-4/5-tagged rows: {movements.grid_tagged_main_rows:,}.
- Primary rows inside the grid-4/5 task windows:
  {movements.primary_rows:,}.
- Grid-4/5-tagged boundary-lag rows excluded from the primary:
  {movements.main_rows_before_task_start:,} before task start and
  {movements.main_rows_at_or_after_task_end:,} at/after task end (maximum
  post-end lag {movements.maximum_post_end_lag_ms:,} ms).
- Rows from excluded retained room(s): {movements.excluded_room_rows:,}.
- Rows from rooms outside the retained-30 mapping:
  {movements.outside_mapping_rows:,}.
- Main-task events per player: {min(player_primary_events):,} to
  {max(player_primary_events):,}.
- Raw coordinate range: x={movements.min_x}..{movements.max_x},
  y={movements.min_y}..{movements.max_y}, validated on a shared
  {GRID_WIDTH}x{GRID_HEIGHT} support.
- Same-cell main-task events retained to match existing heatmap semantics:
  {main_same_cell:,} ({100 * main_same_cell / movements.primary_rows:.2f}%).
- Multi-cell main-task records retained under the same event-log convention:
  {movements.multi_cell_primary_rows:,}
  ({100 * movements.multi_cell_primary_rows / movements.primary_rows:.2f}%).
- Raw `(roomId, participantId, gridId, gridName)` groups exactly matched
  {heatmap_group_count} rows/counts in `{HEATMAP_SUMMARY_FILENAME}`.

`cellX`/`cellY` are the post-move positions and equal `toX`/`toY` throughout
the retained data. The plotting script's +1 display offset and unused
zero-probability cells do not affect JSD. A grid's initial coordinate is
inferable from the first row's `fromX`/`fromY`, but the heatmap convention does
not add it as a separate visit. Occupancy duration is not recorded by these
move events, so this is a visit-event distribution, not a dwell-time
distribution.

## Sensitivity columns

The primary column is `spatialExplorationDiversity`. The same output also
contains:

- grid-4-only and grid-5-only SED;
- the equal mean of those two grid-specific SEDs;
- grid-4/5-tagged SED without exact task-window filtering, matching the
  existing heatmap row scope;
- all-recorded-phase SED pooling grids 4, 5, 6, 8, and 9; and
- moving-only main-task SED, excluding `from == to` events.

Across rooms, the sensitivity means are:

- grid 4: {statistics.mean(grid_4):.12f}
- grid 5: {statistics.mean(grid_5):.12f}
- equal grid-specific mean: {statistics.mean(mean_grid):.12f}
- grid-4/5-tagged rows: {statistics.mean(grid_tagged_main):.12f}
- all recorded phases: {statistics.mean(all_recorded):.12f}
- moving-only main tasks: {statistics.mean(moving_only):.12f}

These columns are diagnostics, not interchangeable primary estimates. In
particular, averaging grid-specific divergences normalizes each grid
separately, whereas the primary creates the requested single player
distribution over the whole main game session. The primary therefore treats
the same raw `(cellX, cellY)` in grids 4 and 5 as the same spatial category.
The grid-specific columns expose results without that cross-layout pooling.

## Output files

- `{SUMMARY_FILENAME}`: one primary room result plus sensitivity columns
  ({len(room_results)} rows).
- `{PAIRWISE_FILENAME}`: all six player pairs per room
  ({len(pairwise_results)} rows).
- `{DISTRIBUTIONS_FILENAME}`: nonzero primary player-cell counts and
  probabilities; unlisted cells have probability zero.
- `{REPORT_FILENAME}`: method, cohort, validation, sensitivities, and input
  fingerprints.

## Reproduction

```bash
python3 scripts/calculate_spatial_exploration_diversity.py \\
  --data-dir {input_paths['movements'].parent} \\
  --output-dir {input_paths['movements'].parent} \\
  --overwrite
```

Input fingerprints:

{input_hash_lines}
"""


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "summary": output_dir / SUMMARY_FILENAME,
        "pairwise": output_dir / PAIRWISE_FILENAME,
        "distributions": output_dir / DISTRIBUTIONS_FILENAME,
        "report": output_dir / REPORT_FILENAME,
    }


def ensure_outputs_can_be_written(
    paths: Mapping[str, Path], overwrite: bool
) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output file(s) already exist; use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    non_files = [path for path in existing if not path.is_file()]
    if non_files:
        raise IsADirectoryError(
            "Output path(s) are not regular files: "
            + ", ".join(str(path) for path in non_files)
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir
    output_dir = args.output_dir or data_dir
    excluded_room = clean_cell(args.exclude_room)
    if excluded_room != DEFAULT_EXCLUDED_ROOM:
        raise ValueError(
            "This dataset-specific calculation requires the canonical "
            f"29-room exclusion {DEFAULT_EXCLUDED_ROOM!r}"
        )
    excluded_rooms = {excluded_room}

    inputs = {
        "movements": data_dir / MOVEMENTS_FILENAME,
        "mapping": data_dir / MAPPING_FILENAME,
        "rosters": data_dir / ROSTERS_FILENAME,
        "task_events": data_dir / TASK_EVENTS_FILENAME,
        "heatmap_summary": data_dir / HEATMAP_SUMMARY_FILENAME,
    }
    outputs = output_paths(output_dir)
    ensure_outputs_can_be_written(outputs, overwrite=args.overwrite)

    room_order, mapping_participants = load_mapping_rosters(inputs["mapping"])
    all_rosters = load_actual_rosters(
        inputs["rosters"], room_order, mapping_participants
    )
    selected_rosters = select_analysis_rosters(
        room_order, all_rosters, excluded_rooms
    )
    task_windows = load_task_windows(
        inputs["task_events"], selected_rosters
    )
    movements = load_movement_data(
        inputs["movements"],
        all_rosters,
        selected_rosters,
        excluded_rooms,
        task_windows,
    )
    heatmap_group_count = validate_heatmap_summary(
        inputs["heatmap_summary"],
        selected_rosters,
        movements.heatmap_group_counts,
    )
    room_results, pairwise_results = calculate_results(
        selected_rosters, movements
    )

    summary_rows = build_summary_rows(room_results)
    pairwise_rows = build_pairwise_rows(pairwise_results)
    distribution_rows = build_distribution_rows(
        selected_rosters, movements
    )
    report = build_report(
        room_results,
        pairwise_results,
        movements,
        heatmap_group_count,
        sorted(excluded_rooms),
        inputs,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output_dir, prefix=".spatial_exploration_diversity."
    ) as staging_name:
        staging_dir = Path(staging_name)
        staged = output_paths(staging_dir)
        write_csv(
            staged["summary"],
            summary_fields(),
            summary_rows,
        )
        write_csv(staged["pairwise"], PAIRWISE_FIELDS, pairwise_rows)
        write_csv(
            staged["distributions"],
            DISTRIBUTION_FIELDS,
            distribution_rows,
        )
        staged["report"].write_text(report, encoding="utf-8")
        for key, destination in outputs.items():
            os.replace(staged[key], destination)

    print(
        f"Wrote SED for {len(room_results)} room(s), "
        f"{len(pairwise_results)} player pair(s): {outputs['summary']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
