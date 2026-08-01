#!/usr/bin/env python3
"""Analyze Spatial Exploration Diversity across the 0717 and 0723 cohorts.

The script validates the 29 + 28 retained rooms, recomputes whole-session and
grid-specific SED from raw movement events, compares first/second temporal
halves, analyzes normalized 2/5/10-window trajectories, and creates one
first/second-half player heatmap figure per room.

Usage:
    python3 scripts/analyze_combined_spatial_exploration_diversity.py \
        --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import itertools
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "combined_sed_matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

try:
    from scripts import calculate_spatial_exploration_diversity as sed_base
    from scripts import (
        analyze_spatial_exploration_diversity_temporal as temporal_base,
    )
except ModuleNotFoundError:
    import calculate_spatial_exploration_diversity as sed_base
    import analyze_spatial_exploration_diversity_temporal as temporal_base


DEFAULT_OUTPUT_DIR = Path("outputs/combined_spatial_exploration_diversity")
DEFAULT_BOOTSTRAP_SAMPLES = 20_000
DEFAULT_RAREFACTION_REPLICATES = 500
DEFAULT_PLOT_BOOTSTRAP_SAMPLES = 2_000
DEFAULT_SEED = 20_260_727

GRID_IDS = ("4", "5")
GRID_INDEX = {"4": 0, "5": 1}
WINDOW_COUNTS = (2, 5, 10)
GRID_WIDTH = 12
GRID_HEIGHT = 12
CELL_COUNT = GRID_WIDTH * GRID_HEIGHT
MIN_TREND_EVENTS_PER_PLAYER_BIN = 20

SUMMARY_FILENAME = "spatial_exploration_diversity_combined.csv"
PAIRWISE_FILENAME = "spatial_exploration_diversity_combined_pairwise.csv"
DISTRIBUTIONS_FILENAME = (
    "spatial_exploration_diversity_combined_player_distributions.csv"
)
TEMPORAL_FILENAME = (
    "spatial_exploration_diversity_combined_temporal_halves.csv"
)
TEMPORAL_TESTS_FILENAME = (
    "spatial_exploration_diversity_combined_temporal_tests.csv"
)
WINDOWS_FILENAME = "spatial_exploration_diversity_time_windows.csv"
WINDOW_TESTS_FILENAME = (
    "spatial_exploration_diversity_time_window_tests.csv"
)
HEATMAP_INDEX_FILENAME = "room_half_heatmap_index.csv"
HEATMAP_GALLERY_FILENAME = "room_half_heatmap_gallery.html"
REPORT_FILENAME = "REPORT.md"
DESCRIPTIVE_FILENAME = "spatial_exploration_diversity_descriptive_statistics.csv"
AUDIT_FILENAME = "movement_data_audit.csv"
CHECKSUM_FILENAME = "source_file_checksums.csv"

PAIRED_PLOT_FILENAME = "temporal_half_paired_sed.png"
WINDOW_TREND_PLOT_FILENAME = "time_window_sed_trends.png"
WINDOW_CHANGE_PLOT_FILENAME = "time_window_sed_changes.png"


@dataclass(frozen=True)
class CohortSpec:
    cohort: str
    data_dir: Path
    mapping_path: Path
    order_filename: str
    expected_mapping_rooms: int
    excluded_rooms: tuple[str, ...]
    validity_rule: str


COHORT_SPECS = (
    CohortSpec(
        cohort="0717",
        data_dir=Path("datafiles/participant_exports0717final"),
        mapping_path=Path(
            "datafiles/participant_exports0717final/"
            "retained_30_room_proficiency_mapping.csv"
        ),
        order_filename="grid_order_summary.csv",
        expected_mapping_rooms=30,
        excluded_rooms=("JM7dHcNmL",),
        validity_rule=(
            "retained-30 proficiency mapping minus canonical room JM7dHcNmL"
        ),
    ),
    CohortSpec(
        cohort="0723",
        data_dir=Path("datafiles/participant_exports0723final"),
        mapping_path=Path(
            "outputs/participant_exports0723_validation/"
            "proficiency_mapping/retained_28_room_proficiency_mapping.csv"
        ),
        order_filename="grid_order_summary_main.csv",
        expected_mapping_rooms=28,
        excluded_rooms=(),
        validity_rule=(
            "repository primary post-survey/activity validity rule: "
            "57 exported minus 29 hard-invalid rooms"
        ),
    ),
)


@dataclass(frozen=True)
class Player:
    slot: int
    participant_id: str
    session_id: str


@dataclass(frozen=True)
class TaskWindow:
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class Room:
    index: int
    cohort: str
    study_id: str
    room_id: str
    grid_order: str
    grid_sequence: tuple[int, ...]
    players: tuple[Player, ...]
    windows: Mapping[str, TaskWindow]

    @property
    def combined_room_id(self) -> str:
        return f"{self.cohort}:{self.room_id}"

    def main_task_position(self, grid: str) -> int:
        sequence = tuple(
            value for value in self.grid_sequence if value in {4, 5}
        )
        return sequence.index(int(grid)) + 1


@dataclass
class CohortAudit:
    cohort: str
    total_rows: int = 0
    selected_all_phase_rows: int = 0
    selected_main_tagged_rows: int = 0
    strict_main_rows: int = 0
    before_start_rows: int = 0
    at_or_after_end_rows: int = 0
    maximum_post_end_lag_ms: int = 0
    same_cell_strict_rows: int = 0
    heatmap_groups: int = 0
    min_x: int = 10**9
    max_x: int = -10**9
    min_y: int = 10**9
    max_y: int = -10**9


@dataclass
class MovementStore:
    primary_counts: np.ndarray
    grid_counts: np.ndarray
    window_counts: dict[int, np.ndarray]
    moving_half_counts: np.ndarray
    window_events: dict[int, np.ndarray]
    audits: dict[str, CohortAudit]


@dataclass(frozen=True)
class SedRoomResult:
    room: Room
    whole_sed: float
    grid_4_sed: float
    grid_5_sed: float
    whole_events: int
    grid_4_events: int
    grid_5_events: int


@dataclass(frozen=True)
class PairResult:
    room: Room
    first: Player
    second: Player
    whole_jsd: float
    grid_4_jsd: float
    grid_5_jsd: float


@dataclass
class TemporalRoomResult:
    room: Room
    grid: str
    first_sed: float | None
    second_sed: float | None
    first_events: tuple[int, int, int, int]
    second_events: tuple[int, int, int, int]
    moving_first_sed: float | None
    moving_second_sed: float | None
    rarefaction_target: int | None = None
    rarefied_first_sed: float | None = None
    rarefied_second_sed: float | None = None

    @property
    def difference(self) -> float | None:
        if self.first_sed is None or self.second_sed is None:
            return None
        return self.second_sed - self.first_sed


@dataclass(frozen=True)
class WindowProfile:
    room: Room
    grid: str
    window_count: int
    sed_values: tuple[float | None, ...]
    minimum_events: tuple[int, ...]
    maximum_events: tuple[int, ...]

    @property
    def all_players_positive(self) -> bool:
        return all(value is not None for value in self.sed_values)

    @property
    def inference_eligible(self) -> bool:
        return self.all_players_positive and all(
            value >= MIN_TREND_EVENTS_PER_PLAYER_BIN
            for value in self.minimum_events
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate combined-cohort Spatial Exploration Diversity, "
            "temporal tests, and movement visualizations."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Defaults to {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=(
            "BCa room-bootstrap samples. "
            f"Defaults to {DEFAULT_BOOTSTRAP_SAMPLES:,}."
        ),
    )
    parser.add_argument(
        "--rarefaction-replicates",
        type=int,
        default=DEFAULT_RAREFACTION_REPLICATES,
        help=(
            "Equal-count half-window rarefaction replicates. "
            f"Defaults to {DEFAULT_RAREFACTION_REPLICATES:,}."
        ),
    )
    parser.add_argument(
        "--plot-bootstrap-samples",
        type=int,
        default=DEFAULT_PLOT_BOOTSTRAP_SAMPLES,
        help=(
            "Room-bootstrap samples for plot ribbons. "
            f"Defaults to {DEFAULT_PLOT_BOOTSTRAP_SAMPLES:,}."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed. Defaults to {DEFAULT_SEED}.",
    )
    parser.add_argument(
        "--skip-room-heatmaps",
        action="store_true",
        help="Skip the 57 individual room heatmap figures.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory's generated files.",
    )
    return parser.parse_args(argv)


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        fields = [clean(field) for field in reader.fieldnames]
        if len(fields) != len(set(fields)) or any(not field for field in fields):
            raise ValueError(f"CSV has invalid headers: {path}")
        reader.fieldnames = fields
        return fields, list(reader)


def require_fields(
    fields: Iterable[str], required: Iterable[str], path: Path
) -> None:
    missing = sorted(set(required).difference(fields))
    if missing:
        raise ValueError(
            f"{path} is missing required field(s): {', '.join(missing)}"
        )


def parse_int(value: object, label: str) -> int:
    raw = clean(value)
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw!r}") from error


def parse_sequence(value: object, label: str) -> tuple[int, ...]:
    try:
        sequence = tuple(int(item.strip()) for item in clean(value).split(","))
    except ValueError as error:
        raise ValueError(f"{label} is not a numeric grid sequence") from error
    if sequence not in {
        (6, 9, 4, 8, 5),
        (6, 9, 5, 8, 4),
    }:
        raise ValueError(f"{label} has unexpected sequence {sequence}")
    return sequence


def load_rooms_for_cohort(
    spec: CohortSpec, starting_index: int
) -> list[Room]:
    mapping_fields, mapping_rows = read_csv(spec.mapping_path)
    player_id_fields = [
        f"player{slot}ParticipantId" for slot in range(1, 5)
    ]
    require_fields(
        mapping_fields,
        ["roomId", "gridOrder", "gridSequence", *player_id_fields],
        spec.mapping_path,
    )
    if len(mapping_rows) != spec.expected_mapping_rooms:
        raise ValueError(
            f"{spec.cohort} expected {spec.expected_mapping_rooms} mapping "
            f"rooms; found {len(mapping_rows)}"
        )
    excluded = set(spec.excluded_rooms)
    if not excluded.issubset({clean(row["roomId"]) for row in mapping_rows}):
        raise ValueError(f"{spec.cohort} mapping lacks a requested exclusion")
    selected_mapping = [
        row for row in mapping_rows if clean(row["roomId"]) not in excluded
    ]
    mapping_by_room = {
        clean(row["roomId"]): row for row in selected_mapping
    }
    if len(mapping_by_room) != len(selected_mapping):
        raise ValueError(f"{spec.cohort} mapping repeats room IDs")

    roster_path = spec.data_dir / "actual_players_by_room.csv"
    roster_fields, roster_rows = read_csv(roster_path)
    roster_required = ["studyId", "roomId", "playerCount", "extraPlayers"]
    for slot in range(1, 5):
        roster_required.extend(
            [f"player{slot}ParticipantId", f"player{slot}SessionId"]
        )
    require_fields(roster_fields, roster_required, roster_path)
    roster_by_room = {
        clean(row["roomId"]): row
        for row in roster_rows
        if clean(row["roomId"]) in mapping_by_room
    }
    if set(roster_by_room) != set(mapping_by_room):
        raise ValueError(f"{spec.cohort} selected roster coverage mismatch")

    order_path = spec.data_dir / spec.order_filename
    order_fields, order_rows = read_csv(order_path)
    require_fields(
        order_fields,
        ["roomId", "gridCount", "gridSequence", "gridOrder"],
        order_path,
    )
    order_by_room = {
        clean(row["roomId"]): row
        for row in order_rows
        if clean(row["roomId"]) in mapping_by_room
    }
    if set(order_by_room) != set(mapping_by_room):
        raise ValueError(f"{spec.cohort} order coverage mismatch")

    task_path = spec.data_dir / "task_events.csv"
    task_fields, task_rows = read_csv(task_path)
    require_fields(
        task_fields, ["roomId", "timestamp", "grid", "action"], task_path
    )
    endpoints: dict[tuple[str, str], dict[str, int]] = {}
    for row_number, row in enumerate(task_rows, start=2):
        room_id = clean(row["roomId"])
        grid = clean(row["grid"])
        if room_id not in mapping_by_room or grid not in GRID_IDS:
            continue
        action = clean(row["action"])
        if action not in {"task_start", "task_end"}:
            raise ValueError(
                f"{task_path} row {row_number} has action {action!r}"
            )
        key = (room_id, grid)
        endpoints.setdefault(key, {})
        if action in endpoints[key]:
            raise ValueError(f"{task_path} repeats {key} {action}")
        endpoints[key][action] = parse_int(
            row["timestamp"], f"{task_path} row {row_number} timestamp"
        )

    expected_endpoint_keys = {
        (room_id, grid) for room_id in mapping_by_room for grid in GRID_IDS
    }
    if set(endpoints) != expected_endpoint_keys:
        raise ValueError(f"{spec.cohort} task-window coverage mismatch")

    rooms: list[Room] = []
    for offset, mapping in enumerate(selected_mapping):
        room_id = clean(mapping["roomId"])
        roster = roster_by_room[room_id]
        if parse_int(
            roster["playerCount"], f"{roster_path} {room_id} playerCount"
        ) != 4:
            raise ValueError(f"{room_id} is not a four-player room")
        if clean(roster["extraPlayers"]):
            raise ValueError(f"{room_id} contains extra players")
        study_id = clean(roster["studyId"])
        players = tuple(
            Player(
                slot=slot,
                participant_id=clean(
                    roster[f"player{slot}ParticipantId"]
                ),
                session_id=clean(roster[f"player{slot}SessionId"]),
            )
            for slot in range(1, 5)
        )
        mapping_participants = tuple(
            clean(mapping[field]) for field in player_id_fields
        )
        if tuple(player.participant_id for player in players) != (
            mapping_participants
        ):
            raise ValueError(
                f"{spec.cohort}:{room_id} mapping/roster slot mismatch"
            )
        if len({player.participant_id for player in players}) != 4:
            raise ValueError(f"{spec.cohort}:{room_id} repeats participants")
        if len({player.session_id for player in players}) != 4:
            raise ValueError(f"{spec.cohort}:{room_id} repeats sessions")

        sequence = parse_sequence(
            mapping["gridSequence"],
            f"{spec.mapping_path} room {room_id} gridSequence",
        )
        order_row = order_by_room[room_id]
        order_sequence = parse_sequence(
            order_row["gridSequence"],
            f"{order_path} room {room_id} gridSequence",
        )
        if (
            sequence != order_sequence
            or clean(mapping["gridOrder"]) != clean(order_row["gridOrder"])
            or parse_int(
                order_row["gridCount"],
                f"{order_path} room {room_id} gridCount",
            )
            != 5
        ):
            raise ValueError(f"{spec.cohort}:{room_id} order mismatch")

        windows: dict[str, TaskWindow] = {}
        for grid in GRID_IDS:
            endpoint = endpoints[(room_id, grid)]
            if set(endpoint) != {"task_start", "task_end"}:
                raise ValueError(f"{room_id} grid {grid} lacks endpoints")
            window = TaskWindow(
                start_ms=endpoint["task_start"],
                end_ms=endpoint["task_end"],
            )
            if window.duration_ms <= 0:
                raise ValueError(f"{room_id} grid {grid} duration is invalid")
            windows[grid] = window
        rooms.append(
            Room(
                index=starting_index + offset,
                cohort=spec.cohort,
                study_id=study_id,
                room_id=room_id,
                grid_order=clean(mapping["gridOrder"]),
                grid_sequence=sequence,
                players=players,
                windows=windows,
            )
        )
    return rooms


def load_all_rooms() -> list[Room]:
    rooms: list[Room] = []
    for spec in COHORT_SPECS:
        cohort_rooms = load_rooms_for_cohort(spec, len(rooms))
        rooms.extend(cohort_rooms)
    if len(rooms) != 57:
        raise ValueError(f"Expected 57 combined rooms; found {len(rooms)}")
    if [room.index for room in rooms] != list(range(57)):
        raise AssertionError("Room indexes are not contiguous")

    room_ids = [room.room_id for room in rooms]
    participant_ids = [
        player.participant_id for room in rooms for player in room.players
    ]
    session_ids = [
        player.session_id for room in rooms for player in room.players
    ]
    study_ids = [room.study_id for room in rooms]
    if len(set(room_ids)) != 57:
        raise ValueError("Room IDs overlap across retained cohorts")
    if len(set(participant_ids)) != 228:
        raise ValueError("Participant IDs overlap in the retained sample")
    if len(set(session_ids)) != 228:
        raise ValueError("Session IDs overlap in the retained sample")
    if len(set(study_ids)) != 2:
        raise ValueError("Expected one distinct study ID per cohort")
    return rooms


def validate_heatmap_summary(
    path: Path,
    selected_room_ids: set[str],
    observed: Mapping[tuple[str, str, str, str], int],
) -> int:
    fields, rows = read_csv(path)
    require_fields(
        fields,
        [
            "roomId",
            "participantId",
            "gridId",
            "gridName",
            "movementEvents",
        ],
        path,
    )
    expected: dict[tuple[str, str, str, str], int] = {}
    for row in rows:
        room_id = clean(row["roomId"])
        if room_id not in selected_room_ids:
            continue
        key = (
            room_id,
            clean(row["participantId"]),
            clean(row["gridId"]),
            clean(row["gridName"]),
        )
        if key in expected:
            raise ValueError(f"{path} repeats heatmap group {key}")
        expected[key] = parse_int(
            row["movementEvents"], f"{path} group {key} movementEvents"
        )
    if expected != dict(observed):
        missing = set(observed).difference(expected)
        extra = set(expected).difference(observed)
        changed = {
            key
            for key in set(expected).intersection(observed)
            if expected[key] != observed[key]
        }
        raise ValueError(
            f"{path} heatmap mismatch: {len(missing)} missing, "
            f"{len(extra)} extra, {len(changed)} changed"
        )
    return len(expected)


def scan_movements(rooms: Sequence[Room]) -> MovementStore:
    room_lookup = {
        (room.cohort, room.room_id): room for room in rooms
    }
    assignment_lookup = {
        (room.cohort, room.room_id, player.participant_id): (
            room,
            player,
        )
        for room in rooms
        for player in room.players
    }
    primary_counts = np.zeros((57, 4, CELL_COUNT), dtype=np.int64)
    grid_counts = np.zeros((57, 2, 4, CELL_COUNT), dtype=np.int64)
    window_counts = {
        count: np.zeros(
            (57, 2, count, 4, CELL_COUNT), dtype=np.int64
        )
        for count in WINDOW_COUNTS
    }
    moving_half_counts = np.zeros(
        (57, 2, 2, 4, CELL_COUNT), dtype=np.int64
    )
    window_events = {
        count: np.zeros((57, 2, count, 4), dtype=np.int64)
        for count in WINDOW_COUNTS
    }
    audits: dict[str, CohortAudit] = {}

    for spec in COHORT_SPECS:
        cohort_rooms = [
            room for room in rooms if room.cohort == spec.cohort
        ]
        selected_ids = {room.room_id for room in cohort_rooms}
        audit = CohortAudit(cohort=spec.cohort)
        raw_group_counts: Counter[tuple[str, str, str, str]] = Counter()
        movement_path = spec.data_dir / "player_movements.csv"
        with movement_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as input_file:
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
            require_fields(reader.fieldnames or [], required, movement_path)
            for row_number, row in enumerate(reader, start=2):
                audit.total_rows += 1
                room_id = clean(row["roomId"])
                if room_id not in selected_ids:
                    continue
                audit.selected_all_phase_rows += 1
                participant_id = clean(row["participantId"])
                assignment = assignment_lookup.get(
                    (spec.cohort, room_id, participant_id)
                )
                if assignment is None:
                    raise ValueError(
                        f"{movement_path} row {row_number} has a non-roster "
                        f"participant in retained room {room_id}"
                    )
                room, player = assignment
                if (
                    clean(row["studyId"]) != room.study_id
                    or clean(row["sessionId"]) != player.session_id
                ):
                    raise ValueError(
                        f"{movement_path} row {row_number} assignment mismatch"
                    )
                grid = clean(row["gridId"])
                grid_name = clean(row["gridName"])
                raw_group_counts[
                    (room_id, participant_id, grid, grid_name)
                ] += 1

                cell_x = parse_int(
                    row["cellX"], f"{movement_path} row {row_number} cellX"
                )
                cell_y = parse_int(
                    row["cellY"], f"{movement_path} row {row_number} cellY"
                )
                to_x = parse_int(
                    row["toX"], f"{movement_path} row {row_number} toX"
                )
                to_y = parse_int(
                    row["toY"], f"{movement_path} row {row_number} toY"
                )
                from_x = parse_int(
                    row["fromX"], f"{movement_path} row {row_number} fromX"
                )
                from_y = parse_int(
                    row["fromY"], f"{movement_path} row {row_number} fromY"
                )
                if (cell_x, cell_y) != (to_x, to_y):
                    raise ValueError(
                        f"{movement_path} row {row_number} cell != destination"
                    )
                if not (
                    0 <= cell_x < GRID_WIDTH
                    and 0 <= cell_y < GRID_HEIGHT
                ):
                    raise ValueError(
                        f"{movement_path} row {row_number} cell out of bounds"
                    )
                audit.min_x = min(audit.min_x, cell_x)
                audit.max_x = max(audit.max_x, cell_x)
                audit.min_y = min(audit.min_y, cell_y)
                audit.max_y = max(audit.max_y, cell_y)
                if grid not in GRID_IDS:
                    continue
                audit.selected_main_tagged_rows += 1
                time_ms = parse_int(
                    row["time"], f"{movement_path} row {row_number} time"
                )
                window = room.windows[grid]
                if time_ms < window.start_ms:
                    audit.before_start_rows += 1
                    continue
                if time_ms >= window.end_ms:
                    audit.at_or_after_end_rows += 1
                    audit.maximum_post_end_lag_ms = max(
                        audit.maximum_post_end_lag_ms,
                        time_ms - window.end_ms,
                    )
                    continue

                audit.strict_main_rows += 1
                if (from_x, from_y) == (to_x, to_y):
                    audit.same_cell_strict_rows += 1
                cell_index = cell_y * GRID_WIDTH + cell_x
                room_index = room.index
                player_index = player.slot - 1
                grid_index = GRID_INDEX[grid]
                primary_counts[room_index, player_index, cell_index] += 1
                grid_counts[
                    room_index, grid_index, player_index, cell_index
                ] += 1
                elapsed = time_ms - window.start_ms
                for count in WINDOW_COUNTS:
                    bin_index = min(
                        count - 1,
                        elapsed * count // window.duration_ms,
                    )
                    window_counts[count][
                        room_index,
                        grid_index,
                        bin_index,
                        player_index,
                        cell_index,
                    ] += 1
                    window_events[count][
                        room_index,
                        grid_index,
                        bin_index,
                        player_index,
                    ] += 1
                if (from_x, from_y) != (to_x, to_y):
                    half_index = min(
                        1, elapsed * 2 // window.duration_ms
                    )
                    moving_half_counts[
                        room_index,
                        grid_index,
                        half_index,
                        player_index,
                        cell_index,
                    ] += 1

        audit.heatmap_groups = validate_heatmap_summary(
            spec.data_dir
            / "player_movement_heatmaps"
            / "movement_heatmap_summary.csv",
            selected_ids,
            raw_group_counts,
        )
        audits[spec.cohort] = audit

    for room in rooms:
        for player_index in range(4):
            if primary_counts[room.index, player_index].sum() == 0:
                raise ValueError(
                    f"{room.combined_room_id} player {player_index + 1} "
                    "has no main-task movements"
                )
            for grid_index, grid in enumerate(GRID_IDS):
                if (
                    grid_counts[
                        room.index, grid_index, player_index
                    ].sum()
                    == 0
                ):
                    raise ValueError(
                        f"{room.combined_room_id} player {player_index + 1} "
                        f"has no grid-{grid} movements"
                    )
    return MovementStore(
        primary_counts=primary_counts,
        grid_counts=grid_counts,
        window_counts=window_counts,
        moving_half_counts=moving_half_counts,
        window_events=window_events,
        audits=audits,
    )


def jsd(first_counts: np.ndarray, second_counts: np.ndarray) -> float:
    first_total = int(first_counts.sum())
    second_total = int(second_counts.sum())
    if first_total <= 0 or second_total <= 0:
        raise ValueError("JSD requires two nonempty distributions")
    first = first_counts.astype(float) / first_total
    second = second_counts.astype(float) / second_total
    midpoint = (first + second) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        first_term = np.where(
            first > 0, first * np.log2(first / midpoint), 0.0
        )
        second_term = np.where(
            second > 0, second * np.log2(second / midpoint), 0.0
        )
    value = float(0.5 * np.sum(first_term + second_term))
    if -1e-15 < value < 0:
        value = 0.0
    if not 0 <= value <= 1 + 1e-12:
        raise ArithmeticError(f"JSD outside [0,1]: {value}")
    return min(value, 1.0)


def sed_for_four_players(counts: np.ndarray) -> float | None:
    if counts.shape != (4, CELL_COUNT):
        raise ValueError(f"Unexpected SED count shape: {counts.shape}")
    if np.any(counts.sum(axis=1) == 0):
        return None
    return float(
        np.mean(
            [
                jsd(counts[first], counts[second])
                for first, second in itertools.combinations(range(4), 2)
            ]
        )
    )


def calculate_room_sed(
    rooms: Sequence[Room], movements: MovementStore
) -> tuple[list[SedRoomResult], list[PairResult]]:
    results: list[SedRoomResult] = []
    pairs: list[PairResult] = []
    for room in rooms:
        whole = sed_for_four_players(
            movements.primary_counts[room.index]
        )
        grid_4 = sed_for_four_players(
            movements.grid_counts[room.index, 0]
        )
        grid_5 = sed_for_four_players(
            movements.grid_counts[room.index, 1]
        )
        if whole is None or grid_4 is None or grid_5 is None:
            raise ValueError(
                f"Full-grid SED unexpectedly undefined: {room.combined_room_id}"
            )
        results.append(
            SedRoomResult(
                room=room,
                whole_sed=whole,
                grid_4_sed=grid_4,
                grid_5_sed=grid_5,
                whole_events=int(
                    movements.primary_counts[room.index].sum()
                ),
                grid_4_events=int(
                    movements.grid_counts[room.index, 0].sum()
                ),
                grid_5_events=int(
                    movements.grid_counts[room.index, 1].sum()
                ),
            )
        )
        for first, second in itertools.combinations(room.players, 2):
            first_index = first.slot - 1
            second_index = second.slot - 1
            pairs.append(
                PairResult(
                    room=room,
                    first=first,
                    second=second,
                    whole_jsd=jsd(
                        movements.primary_counts[
                            room.index, first_index
                        ],
                        movements.primary_counts[
                            room.index, second_index
                        ],
                    ),
                    grid_4_jsd=jsd(
                        movements.grid_counts[
                            room.index, 0, first_index
                        ],
                        movements.grid_counts[
                            room.index, 0, second_index
                        ],
                    ),
                    grid_5_jsd=jsd(
                        movements.grid_counts[
                            room.index, 1, first_index
                        ],
                        movements.grid_counts[
                            room.index, 1, second_index
                        ],
                    ),
                )
            )
    if len(results) != 57 or len(pairs) != 57 * 6:
        raise AssertionError("Unexpected combined SED output size")
    return results, pairs


def format_float(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.12f}"


def cohort_validity_rule(cohort: str) -> str:
    return next(
        spec.validity_rule
        for spec in COHORT_SPECS
        if spec.cohort == cohort
    )


def build_summary_rows(
    results: Sequence[SedRoomResult],
    movements: MovementStore,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        room = result.room
        row: dict[str, object] = {
            "cohort": room.cohort,
            "studyId": room.study_id,
            "roomId": room.room_id,
            "combinedRoomId": room.combined_room_id,
            "cohortValidityRule": cohort_validity_rule(room.cohort),
            "gridOrder": room.grid_order,
            "gridSequence": ",".join(map(str, room.grid_sequence)),
            "participantCount": 4,
            "pairCount": 6,
            "spatialExplorationDiversity": format_float(result.whole_sed),
            "grid4SpatialExplorationDiversity": format_float(
                result.grid_4_sed
            ),
            "grid5SpatialExplorationDiversity": format_float(
                result.grid_5_sed
            ),
            "meanGridSpecificSpatialExplorationDiversity": format_float(
                (result.grid_4_sed + result.grid_5_sed) / 2.0
            ),
            "mainTaskMovementEvents": result.whole_events,
            "grid4MovementEvents": result.grid_4_events,
            "grid5MovementEvents": result.grid_5_events,
            "distributionScope": (
                "pooled_cellX_cellY_across_grid_4_and_grid_5_task_windows"
            ),
            "includedGridIds": "4|5",
            "taskWindowConvention": "[task_start,task_end)",
            "jsdLogBase": 2,
            "smoothing": "none",
            "sameCellEventsIncluded": "true",
            "gridWidth": GRID_WIDTH,
            "gridHeight": GRID_HEIGHT,
        }
        for player in room.players:
            player_index = player.slot - 1
            row[f"player{player.slot}ParticipantId"] = player.participant_id
            row[f"player{player.slot}SessionId"] = player.session_id
            row[f"player{player.slot}MainTaskMovementEvents"] = int(
                movements.primary_counts[room.index, player_index].sum()
            )
        rows.append(row)
    return rows


def build_pairwise_rows(
    results: Sequence[PairResult],
    movements: MovementStore,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        room = result.room
        first_index = result.first.slot - 1
        second_index = result.second.slot - 1
        rows.append(
            {
                "cohort": room.cohort,
                "studyId": room.study_id,
                "roomId": room.room_id,
                "combinedRoomId": room.combined_room_id,
                "participant1Slot": result.first.slot,
                "participant1Id": result.first.participant_id,
                "participant1SessionId": result.first.session_id,
                "participant2Slot": result.second.slot,
                "participant2Id": result.second.participant_id,
                "participant2SessionId": result.second.session_id,
                "participant1MainTaskMovementEvents": int(
                    movements.primary_counts[
                        room.index, first_index
                    ].sum()
                ),
                "participant2MainTaskMovementEvents": int(
                    movements.primary_counts[
                        room.index, second_index
                    ].sum()
                ),
                "jensenShannonDivergence": format_float(
                    result.whole_jsd
                ),
                "grid4JensenShannonDivergence": format_float(
                    result.grid_4_jsd
                ),
                "grid5JensenShannonDivergence": format_float(
                    result.grid_5_jsd
                ),
                "scope": (
                    "pooled_cellX_cellY_across_grid_4_and_grid_5_task_windows"
                ),
                "taskWindowConvention": "[task_start,task_end)",
                "jsdLogBase": 2,
                "smoothing": "none",
                "sameCellEventsIncluded": "true",
            }
        )
    return rows


def build_distribution_rows(
    rooms: Sequence[Room], movements: MovementStore
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for room in rooms:
        for player in room.players:
            player_index = player.slot - 1
            whole = movements.primary_counts[room.index, player_index]
            grid_4 = movements.grid_counts[room.index, 0, player_index]
            grid_5 = movements.grid_counts[room.index, 1, player_index]
            total = int(whole.sum())
            for cell_index in np.flatnonzero(whole):
                cell_x = int(cell_index % GRID_WIDTH)
                cell_y = int(cell_index // GRID_WIDTH)
                rows.append(
                    {
                        "cohort": room.cohort,
                        "studyId": room.study_id,
                        "roomId": room.room_id,
                        "combinedRoomId": room.combined_room_id,
                        "playerSlot": player.slot,
                        "participantId": player.participant_id,
                        "sessionId": player.session_id,
                        "cellX": cell_x,
                        "cellY": cell_y,
                        "grid4VisitCount": int(grid_4[cell_index]),
                        "grid5VisitCount": int(grid_5[cell_index]),
                        "visitCount": int(whole[cell_index]),
                        "visitProbability": format_float(
                            float(whole[cell_index]) / total
                        ),
                        "distributionScope": (
                            "pooled_cellX_cellY_across_grid_4_and_grid_5"
                        ),
                        "taskWindowConvention": "[task_start,task_end)",
                    }
                )
    return rows


def calculate_temporal_results(
    rooms: Sequence[Room], movements: MovementStore
) -> list[TemporalRoomResult]:
    results: list[TemporalRoomResult] = []
    half_counts = movements.window_counts[2]
    half_events = movements.window_events[2]
    for room in rooms:
        for grid_index, grid in enumerate(GRID_IDS):
            counts = half_counts[room.index, grid_index]
            moving = movements.moving_half_counts[
                room.index, grid_index
            ]
            results.append(
                TemporalRoomResult(
                    room=room,
                    grid=grid,
                    first_sed=sed_for_four_players(counts[0]),
                    second_sed=sed_for_four_players(counts[1]),
                    first_events=tuple(
                        int(value)
                        for value in half_events[
                            room.index, grid_index, 0
                        ]
                    ),
                    second_events=tuple(
                        int(value)
                        for value in half_events[
                            room.index, grid_index, 1
                        ]
                    ),
                    moving_first_sed=sed_for_four_players(moving[0]),
                    moving_second_sed=sed_for_four_players(moving[1]),
                )
            )
    if len(results) != 57 * 2:
        raise AssertionError("Unexpected temporal result count")
    return results


def apply_equal_count_rarefaction(
    results: Sequence[TemporalRoomResult],
    movements: MovementStore,
    replicates: int,
    seed: int,
) -> tuple[int, int]:
    """Equalize all eight player-half event totals within each room-grid."""

    if replicates < 1:
        raise ValueError("--rarefaction-replicates must be positive")
    rng = np.random.default_rng(seed)
    observed_targets: list[int] = []
    raw = movements.window_counts[2]
    for result in results:
        grid_index = GRID_INDEX[result.grid]
        counts = raw[result.room.index, grid_index]
        totals = counts.sum(axis=-1)
        if np.any(totals == 0):
            continue
        target = int(totals.min())
        accumulated = np.zeros(2, dtype=float)
        for _ in range(replicates):
            for half_index in range(2):
                sampled_counts = np.zeros(
                    (4, CELL_COUNT), dtype=np.int64
                )
                for player_index in range(4):
                    player_counts = counts[half_index, player_index]
                    if int(player_counts.sum()) == target:
                        sampled_counts[player_index] = player_counts
                    else:
                        sampled_counts[player_index] = (
                            rng.multivariate_hypergeometric(
                                player_counts, target
                            )
                        )
                sed_value = sed_for_four_players(sampled_counts)
                if sed_value is None:
                    raise AssertionError(
                        "Rarefaction unexpectedly produced an empty player"
                    )
                accumulated[half_index] += sed_value
        result.rarefaction_target = target
        result.rarefied_first_sed = (
            float(accumulated[0]) / replicates
        )
        result.rarefied_second_sed = (
            float(accumulated[1]) / replicates
        )
        observed_targets.append(target)
    if not observed_targets:
        raise ValueError("No temporal profile could be rarefied")
    return min(observed_targets), max(observed_targets)


def build_temporal_rows(
    results: Sequence[TemporalRoomResult],
    rarefaction_replicates: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        room = result.room
        window = room.windows[result.grid]
        valid = result.difference is not None
        missing_players = [
            f"{index + 1} (first)"
            for index, count in enumerate(result.first_events)
            if count == 0
        ]
        missing_players.extend(
            f"{index + 1} (second)"
            for index, count in enumerate(result.second_events)
            if count == 0
        )
        row: dict[str, object] = {
            "cohort": room.cohort,
            "studyId": room.study_id,
            "roomId": room.room_id,
            "combinedRoomId": room.combined_room_id,
            "gridId": result.grid,
            "mainTaskPosition": room.main_task_position(result.grid),
            "taskStartMs": window.start_ms,
            "taskEndMs": window.end_ms,
            "taskDurationMs": window.duration_ms,
            "midpointMs": format_float(
                (window.start_ms + window.end_ms) / 2.0
            ),
            "halfAssignmentRule": (
                "first_if_2*(time-task_start)<task_duration_else_second"
            ),
            "firstHalfSpatialExplorationDiversity": format_float(
                result.first_sed
            ),
            "secondHalfSpatialExplorationDiversity": format_float(
                result.second_sed
            ),
            "secondMinusFirstSpatialExplorationDiversity": format_float(
                result.difference
            ),
            "validPairedTemporalSed": str(valid).lower(),
            "missingReason": (
                ""
                if valid
                else "one_or_more_player_half_distributions_empty"
            ),
            "emptyPlayerHalves": "|".join(missing_players),
            "firstHalfMovementEvents": sum(result.first_events),
            "secondHalfMovementEvents": sum(result.second_events),
            "movingOnlyFirstHalfSpatialExplorationDiversity": format_float(
                result.moving_first_sed
            ),
            "movingOnlySecondHalfSpatialExplorationDiversity": format_float(
                result.moving_second_sed
            ),
            (
                "movingOnlySecondMinusFirstSpatialExplorationDiversity"
            ): format_float(
                None
                if result.moving_first_sed is None
                or result.moving_second_sed is None
                else result.moving_second_sed - result.moving_first_sed
            ),
            "rarefactionCommonEventsPerPlayerHalf": (
                "" if result.rarefaction_target is None
                else result.rarefaction_target
            ),
            "rarefactionReplicates": (
                "" if result.rarefaction_target is None
                else rarefaction_replicates
            ),
            "rarefiedFirstHalfSpatialExplorationDiversity": format_float(
                result.rarefied_first_sed
            ),
            "rarefiedSecondHalfSpatialExplorationDiversity": format_float(
                result.rarefied_second_sed
            ),
            (
                "rarefiedSecondMinusFirstSpatialExplorationDiversity"
            ): format_float(
                None
                if result.rarefied_first_sed is None
                or result.rarefied_second_sed is None
                else (
                    result.rarefied_second_sed
                    - result.rarefied_first_sed
                )
            ),
            "taskWindowConvention": "[task_start,task_end)",
            "jsdLogBase": 2,
            "smoothing": "none",
            "sameCellEventsIncluded": "true",
        }
        for slot in range(1, 5):
            row[f"player{slot}FirstHalfMovementEvents"] = (
                result.first_events[slot - 1]
            )
            row[f"player{slot}SecondHalfMovementEvents"] = (
                result.second_events[slot - 1]
            )
        rows.append(row)
    return rows


def calculate_window_profiles(
    rooms: Sequence[Room], movements: MovementStore
) -> list[WindowProfile]:
    profiles: list[WindowProfile] = []
    for window_count in WINDOW_COUNTS:
        counts_for_resolution = movements.window_counts[window_count]
        events_for_resolution = movements.window_events[window_count]
        for room in rooms:
            for grid_index, grid in enumerate(GRID_IDS):
                sed_values: list[float | None] = []
                minimum_events: list[int] = []
                maximum_events: list[int] = []
                for bin_index in range(window_count):
                    counts = counts_for_resolution[
                        room.index, grid_index, bin_index
                    ]
                    events = events_for_resolution[
                        room.index, grid_index, bin_index
                    ]
                    sed_values.append(sed_for_four_players(counts))
                    minimum_events.append(int(events.min()))
                    maximum_events.append(int(events.max()))
                profiles.append(
                    WindowProfile(
                        room=room,
                        grid=grid,
                        window_count=window_count,
                        sed_values=tuple(sed_values),
                        minimum_events=tuple(minimum_events),
                        maximum_events=tuple(maximum_events),
                    )
                )
    return profiles


def build_window_rows(
    profiles: Sequence[WindowProfile],
    movements: MovementStore,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for profile in profiles:
        room = profile.room
        grid_index = GRID_INDEX[profile.grid]
        events = movements.window_events[profile.window_count][
            room.index, grid_index
        ]
        for bin_index, sed_value in enumerate(profile.sed_values):
            row: dict[str, object] = {
                "cohort": room.cohort,
                "studyId": room.study_id,
                "roomId": room.room_id,
                "combinedRoomId": room.combined_room_id,
                "gridId": profile.grid,
                "windowCount": profile.window_count,
                "windowIndex": bin_index + 1,
                "windowStartFraction": format_float(
                    bin_index / profile.window_count
                ),
                "windowEndFraction": format_float(
                    (bin_index + 1) / profile.window_count
                ),
                "windowMidpointFraction": format_float(
                    (bin_index + 0.5) / profile.window_count
                ),
                "spatialExplorationDiversity": format_float(sed_value),
                "validWindowSed": str(sed_value is not None).lower(),
                "minimumPlayerEventsInWindow": profile.minimum_events[
                    bin_index
                ],
                "maximumPlayerEventsInWindow": profile.maximum_events[
                    bin_index
                ],
                "completeProfileAllPlayersPositive": str(
                    profile.all_players_positive
                ).lower(),
                "inferenceEligibleAllBinsMin20EventsPerPlayer": str(
                    profile.inference_eligible
                ).lower(),
                "binAssignmentRule": (
                    "min(K-1,floor((time-start)*K/(end-start)))"
                ),
                "taskWindowConvention": "[task_start,task_end)",
                "jsdLogBase": 2,
                "smoothing": "none",
                "sameCellEventsIncluded": "true",
            }
            for slot in range(1, 5):
                row[f"player{slot}MovementEvents"] = int(
                    events[bin_index, slot - 1]
                )
            rows.append(row)
    return rows


def exact_paired_mean_signflip_bnb(
    differences: np.ndarray,
) -> tuple[float, int, int, int]:
    """Exact two-sided paired-mean sign-flip test by branch and bound."""

    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Paired sign-flip test needs a 1-D paired sample")
    weights = np.sort(np.abs(values))[::-1]
    sample_size = weights.size
    total_weight = float(weights.sum())
    observed_sum = abs(float(values.sum()))
    total_assignments = 1 << sample_size
    if observed_sum == 0.0:
        return 1.0, total_assignments, total_assignments, 1

    cutoff = 0.5 * (total_weight - observed_sum)
    tolerance = 1e-13 * max(1.0, total_weight)
    remaining_limit = cutoff + tolerance
    suffix = np.zeros(sample_size + 1, dtype=float)
    suffix[:-1] = np.cumsum(weights[::-1])[::-1]
    visited_nodes = 0

    def count_lower_tail(index: int, remaining: float) -> int:
        nonlocal visited_nodes
        visited_nodes += 1
        if remaining < -tolerance:
            return 0
        if index == sample_size:
            return 1
        if suffix[index] <= remaining + tolerance:
            return 1 << (sample_size - index)
        if weights[index] > remaining + tolerance:
            return count_lower_tail(index + 1, remaining)
        return count_lower_tail(
            index + 1, remaining
        ) + count_lower_tail(
            index + 1, remaining - float(weights[index])
        )

    one_tail = count_lower_tail(0, remaining_limit)
    extreme_assignments = 2 * one_tail
    return (
        extreme_assignments / total_assignments,
        extreme_assignments,
        total_assignments,
        visited_nodes,
    )


def stratified_bca_mean_interval(
    differences: np.ndarray,
    cohorts: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    """BCa interval resampling rooms within each acquisition cohort."""

    values = np.asarray(differences, dtype=float)
    strata = np.asarray(cohorts)
    if values.ndim != 1 or strata.shape != values.shape:
        raise ValueError("BCa values and cohort labels must align")
    if samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100")
    labels = tuple(sorted(set(strata.tolist())))
    indices_by_label = [
        np.flatnonzero(strata == label) for label in labels
    ]
    if any(indices.size < 2 for indices in indices_by_label):
        raise ValueError("Each bootstrap cohort needs at least two rooms")

    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(samples, dtype=float)
    for indices in indices_by_label:
        sampled_positions = rng.integers(
            0, indices.size, size=(samples, indices.size)
        )
        bootstrap += values[indices[sampled_positions]].sum(axis=1)
    bootstrap /= values.size

    weights = {
        label: indices.size / values.size
        for label, indices in zip(labels, indices_by_label, strict=True)
    }
    cohort_means = {
        label: float(values[indices].mean())
        for label, indices in zip(labels, indices_by_label, strict=True)
    }
    jackknife: list[float] = []
    for label, indices in zip(labels, indices_by_label, strict=True):
        for omitted_index in indices:
            estimate = 0.0
            for other_label, other_indices in zip(
                labels, indices_by_label, strict=True
            ):
                if other_label == label:
                    retained = values[
                        other_indices[other_indices != omitted_index]
                    ]
                    stratum_mean = float(retained.mean())
                else:
                    stratum_mean = cohort_means[other_label]
                estimate += weights[other_label] * stratum_mean
            jackknife.append(estimate)
    return temporal_base.bca_interval(
        float(values.mean()),
        bootstrap,
        np.asarray(jackknife, dtype=float),
    )


def paired_analysis_row(
    *,
    analysis_id: str,
    family: str,
    role: str,
    measure_a: str,
    measure_b: str,
    first_values: np.ndarray,
    second_values: np.ndarray,
    cohorts: np.ndarray,
    bootstrap_samples: int,
    seed: int,
    run_exact_mean_test: bool,
    notes: str,
) -> dict[str, object]:
    differences = np.asarray(second_values - first_values, dtype=float)
    first_values = np.asarray(first_values, dtype=float)
    second_values = np.asarray(second_values, dtype=float)
    cohorts = np.asarray(cohorts)
    if not (
        differences.size
        == first_values.size
        == second_values.size
        == cohorts.size
    ):
        raise ValueError(f"{analysis_id} paired values do not align")
    if differences.size < 2 or not np.all(np.isfinite(differences)):
        raise ValueError(f"{analysis_id} has an invalid paired sample")

    if run_exact_mean_test:
        (
            permutation_p,
            extreme,
            assignments,
            branch_nodes,
        ) = exact_paired_mean_signflip_bnb(differences)
    else:
        permutation_p = math.nan
        extreme = ""
        assignments = ""
        branch_nodes = ""

    (
        wilcoxon_statistic,
        wilcoxon_p,
        wilcoxon_positive,
        rank_biserial,
    ) = temporal_base.exact_wilcoxon_signed_rank(differences)
    positive = int(np.count_nonzero(differences > 0))
    negative = int(np.count_nonzero(differences < 0))
    zero = int(np.count_nonzero(differences == 0))
    sign_p = (
        1.0
        if positive + negative == 0
        else float(
            stats.binomtest(
                positive,
                positive + negative,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    )
    paired_t = stats.ttest_rel(second_values, first_values)
    ci_low, ci_high = stratified_bca_mean_interval(
        differences, cohorts, bootstrap_samples, seed
    )
    sd_difference = float(differences.std(ddof=1))

    cohort_means: dict[str, float] = {}
    for cohort in sorted(set(cohorts.tolist())):
        cohort_means[str(cohort)] = float(
            differences[cohorts == cohort].mean()
        )
    if len(cohort_means) == 2:
        old = differences[cohorts == "0717"]
        new = differences[cohorts == "0723"]
        mann_whitney = stats.mannwhitneyu(
            new,
            old,
            alternative="two-sided",
            method="exact",
        )
        welch = stats.ttest_ind(
            new, old, equal_var=False, alternative="two-sided"
        )
        batch_difference = float(new.mean() - old.mean())
        mann_whitney_p = float(mann_whitney.pvalue)
        welch_p = float(welch.pvalue)
    else:
        batch_difference = math.nan
        mann_whitney_p = math.nan
        welch_p = math.nan

    return {
        "analysisId": analysis_id,
        "analysisFamily": family,
        "analysisRole": role,
        "measureA": measure_a,
        "measureB": measure_b,
        "differenceDirection": "B-minus-A",
        "nRooms": differences.size,
        "nRooms0717": int(np.count_nonzero(cohorts == "0717")),
        "nRooms0723": int(np.count_nonzero(cohorts == "0723")),
        "meanA": format_float(float(first_values.mean())),
        "meanB": format_float(float(second_values.mean())),
        "meanDifference": format_float(float(differences.mean())),
        "stratifiedBootstrapBca95CiLow": format_float(ci_low),
        "stratifiedBootstrapBca95CiHigh": format_float(ci_high),
        "medianDifference": format_float(float(np.median(differences))),
        "sdDifference": format_float(sd_difference),
        "positiveDifferences": positive,
        "negativeDifferences": negative,
        "zeroDifferences": zero,
        "exactPairedMeanPermutationPValue": format_float(permutation_p),
        "exactPermutationExtremeAssignments": extreme,
        "exactPermutationTotalAssignments": assignments,
        "exactPermutationBranchNodes": branch_nodes,
        "holmAdjustedPermutationPValue": "",
        "wilcoxonWMin": format_float(wilcoxon_statistic),
        "wilcoxonWPlus": format_float(wilcoxon_positive),
        "exactWilcoxonPValue": format_float(wilcoxon_p),
        "holmAdjustedExactWilcoxonPValue": "",
        "matchedPairsRankBiserial": format_float(rank_biserial),
        "exactSignTestPValue": format_float(sign_p),
        "holmAdjustedSignTestPValue": "",
        "pairedTStatistic": format_float(float(paired_t.statistic)),
        "pairedTDegreesFreedom": differences.size - 1,
        "pairedTPValue": format_float(float(paired_t.pvalue)),
        "holmAdjustedPairedTPValue": "",
        "pairedStandardizedMeanDifferenceDz": format_float(
            (
                float(differences.mean() / sd_difference)
                if sd_difference > 0
                else math.nan
            )
        ),
        "meanDifference0717": format_float(
            cohort_means.get("0717", math.nan)
        ),
        "meanDifference0723": format_float(
            cohort_means.get("0723", math.nan)
        ),
        "cohortMeanDifference0723Minus0717": format_float(
            batch_difference
        ),
        "exactMannWhitneyCohortDifferencePValue": format_float(
            mann_whitney_p
        ),
        "holmAdjustedExactMannWhitneyCohortDifferencePValue": "",
        "welchCohortDifferencePValue": format_float(welch_p),
        "holmAdjustedWelchCohortDifferencePValue": "",
        "bootstrapSamples": bootstrap_samples,
        "notes": notes,
    }


def apply_holm_to_rows(
    rows: Sequence[dict[str, object]],
    value_field: str,
    adjusted_field: str,
) -> None:
    available = {
        clean(row["analysisId"]): float(clean(row[value_field]))
        for row in rows
        if clean(row.get(value_field, ""))
    }
    if not available:
        return
    adjusted = temporal_base.holm_adjust(available)
    for row in rows:
        analysis_id = clean(row["analysisId"])
        if analysis_id in adjusted:
            row[adjusted_field] = format_float(adjusted[analysis_id])


def temporal_value_arrays(
    results: Sequence[TemporalRoomResult],
    grid: str,
    first_attribute: str,
    second_attribute: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = [
        result
        for result in results
        if result.grid == grid
        and getattr(result, first_attribute) is not None
        and getattr(result, second_attribute) is not None
    ]
    first = np.asarray(
        [getattr(result, first_attribute) for result in selected],
        dtype=float,
    )
    second = np.asarray(
        [getattr(result, second_attribute) for result in selected],
        dtype=float,
    )
    cohorts = np.asarray([result.room.cohort for result in selected])
    return first, second, cohorts


def build_temporal_test_rows(
    results: Sequence[TemporalRoomResult],
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    measurement_sets = (
        (
            "primary_raw",
            "planned_primary",
            "first_sed",
            "second_sed",
            True,
            (
                "Unsmoothed SED from all valid movement rows in each half; "
                "the exact paired-mean sign-flip test is the primary test."
            ),
        ),
        (
            "sensitivity_rarefied",
            "sampling_depth_sensitivity",
            "rarefied_first_sed",
            "rarefied_second_sed",
            False,
            (
                "Each room-grid was downsampled to a common event count "
                "across its eight player-halves; exact Wilcoxon is used."
            ),
        ),
        (
            "sensitivity_moving_only",
            "event_definition_sensitivity",
            "moving_first_sed",
            "moving_second_sed",
            False,
            (
                "Same-cell rows were removed before estimating half SED; "
                "exact Wilcoxon is used."
            ),
        ),
    )
    for set_index, (
        prefix,
        role,
        first_attribute,
        second_attribute,
        exact_mean,
        notes,
    ) in enumerate(measurement_sets):
        family_rows: list[dict[str, object]] = []
        for grid_index, grid in enumerate(GRID_IDS):
            first, second, cohorts = temporal_value_arrays(
                results, grid, first_attribute, second_attribute
            )
            family_rows.append(
                paired_analysis_row(
                    analysis_id=f"{prefix}_grid_{grid}",
                    family=prefix,
                    role=role,
                    measure_a=f"grid-{grid} first-half SED",
                    measure_b=f"grid-{grid} second-half SED",
                    first_values=first,
                    second_values=second,
                    cohorts=cohorts,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed + 100 * set_index + grid_index,
                    run_exact_mean_test=exact_mean,
                    notes=notes,
                )
            )
        if exact_mean:
            apply_holm_to_rows(
                family_rows,
                "exactPairedMeanPermutationPValue",
                "holmAdjustedPermutationPValue",
            )
        apply_holm_to_rows(
            family_rows,
            "exactWilcoxonPValue",
            "holmAdjustedExactWilcoxonPValue",
        )
        apply_holm_to_rows(
            family_rows,
            "exactSignTestPValue",
            "holmAdjustedSignTestPValue",
        )
        apply_holm_to_rows(
            family_rows,
            "pairedTPValue",
            "holmAdjustedPairedTPValue",
        )
        apply_holm_to_rows(
            family_rows,
            "exactMannWhitneyCohortDifferencePValue",
            "holmAdjustedExactMannWhitneyCohortDifferencePValue",
        )
        apply_holm_to_rows(
            family_rows,
            "welchCohortDifferencePValue",
            "holmAdjustedWelchCohortDifferencePValue",
        )
        rows.extend(family_rows)
    return rows


def profile_slope(profile: WindowProfile) -> float:
    if not profile.all_players_positive:
        raise ValueError("Cannot estimate a slope from an incomplete profile")
    x_values = (
        np.arange(profile.window_count, dtype=float) + 0.5
    ) / profile.window_count
    return float(
        np.polyfit(
            x_values,
            np.asarray(profile.sed_values, dtype=float),
            deg=1,
        )[0]
    )


def build_window_test_rows(
    profiles: Sequence[WindowProfile],
    movements: MovementStore,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for window_count in (5, 10):
        for grid_index, grid in enumerate(GRID_IDS):
            all_complete = [
                profile
                for profile in profiles
                if profile.window_count == window_count
                and profile.grid == grid
                and profile.all_players_positive
            ]
            selected = [
                profile
                for profile in all_complete
                if profile.inference_eligible
            ]
            slopes = np.asarray(
                [profile_slope(profile) for profile in selected],
                dtype=float,
            )
            first = np.asarray(
                [float(profile.sed_values[0]) for profile in selected]
            )
            last = np.asarray(
                [float(profile.sed_values[-1]) for profile in selected]
            )
            cohorts = np.asarray(
                [profile.room.cohort for profile in selected]
            )
            selected_event_arrays = np.asarray(
                [
                    movements.window_events[window_count][
                        profile.room.index,
                        GRID_INDEX[grid],
                    ]
                    for profile in selected
                ],
                dtype=float,
            )
            row = paired_analysis_row(
                analysis_id=(
                    f"exploratory_linear_slope_k{window_count}_grid_{grid}"
                ),
                family="exploratory_time_window_slopes",
                role="exploratory_trend",
                measure_a="zero slope",
                measure_b=(
                    f"room-level linear SED slope across {window_count} "
                    "normalized time windows"
                ),
                first_values=np.zeros_like(slopes),
                second_values=slopes,
                cohorts=cohorts,
                bootstrap_samples=bootstrap_samples,
                seed=seed + window_count * 10 + grid_index,
                run_exact_mean_test=False,
                notes=(
                    "Exploratory exact Wilcoxon signed-rank test of room-level "
                    "linear slopes. Profiles require at least 20 events for "
                    "every player in every bin. Holm correction covers the "
                    "four K-by-grid slope tests."
                ),
            )
            row.update(
                {
                    "gridId": grid,
                    "windowCount": window_count,
                    "rawCompleteProfiles": len(all_complete),
                    "inferenceEligibleProfiles": len(selected),
                    "minimumEventsPerPlayerPerBin": (
                        MIN_TREND_EVENTS_PER_PLAYER_BIN
                    ),
                    "meanFirstWindowSed": format_float(float(first.mean())),
                    "meanLastWindowSed": format_float(float(last.mean())),
                    "meanLastMinusFirstWindowSed": format_float(
                        float((last - first).mean())
                    ),
                    "meanPlayerEventsFirstWindow": format_float(
                        float(selected_event_arrays[:, 0, :].mean())
                    ),
                    "meanPlayerEventsLastWindow": format_float(
                        float(selected_event_arrays[:, -1, :].mean())
                    ),
                }
            )
            rows.append(row)
    apply_holm_to_rows(
        rows,
        "exactWilcoxonPValue",
        "holmAdjustedExactWilcoxonPValue",
    )
    apply_holm_to_rows(
        rows,
        "exactSignTestPValue",
        "holmAdjustedSignTestPValue",
    )
    apply_holm_to_rows(
        rows,
        "pairedTPValue",
        "holmAdjustedPairedTPValue",
    )
    return rows


def find_test_row(
    rows: Sequence[dict[str, object]], analysis_id: str
) -> dict[str, object]:
    matches = [
        row for row in rows if clean(row["analysisId"]) == analysis_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one test row for {analysis_id}; found {len(matches)}"
        )
    return matches[0]


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.titlesize": 14,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_temporal_pairs(
    results: Sequence[TemporalRoomResult],
    test_rows: Sequence[dict[str, object]],
    output_path: Path,
) -> None:
    configure_plot_style()
    colors = {"0717": "#31688e", "0723": "#35b779"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for axis, grid in zip(axes, GRID_IDS, strict=True):
        grid_results = [
            result
            for result in results
            if result.grid == grid and result.difference is not None
        ]
        for result in grid_results:
            axis.plot(
                [0, 1],
                [result.first_sed, result.second_sed],
                color=colors[result.room.cohort],
                alpha=0.28,
                linewidth=0.8,
                zorder=1,
            )
            axis.scatter(
                [0, 1],
                [result.first_sed, result.second_sed],
                color=colors[result.room.cohort],
                alpha=0.55,
                s=12,
                zorder=2,
            )
        first_values = np.asarray(
            [result.first_sed for result in grid_results], dtype=float
        )
        second_values = np.asarray(
            [result.second_sed for result in grid_results], dtype=float
        )
        axis.plot(
            [0, 1],
            [first_values.mean(), second_values.mean()],
            color="#d73027",
            marker="o",
            markersize=7,
            linewidth=2.6,
            zorder=4,
            label="Combined mean",
        )
        test = find_test_row(test_rows, f"primary_raw_grid_{grid}")
        axis.set_title(f"Grid {grid} (n={len(grid_results)} rooms)")
        axis.set_xticks([0, 1], ["First half", "Second half"])
        axis.set_xlim(-0.18, 1.18)
        axis.set_xlabel("Normalized task time")
        axis.grid(axis="y", alpha=0.2)
        axis.text(
            0.03,
            0.97,
            (
                f"Mean change = {float(test['meanDifference']):+.3f}\n"
                "Exact paired sign-flip\n"
                f"Holm p = {float(test['holmAdjustedPermutationPValue']):.3g}"
            ),
            transform=axis.transAxes,
            va="top",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": "#cccccc",
                "alpha": 0.9,
            },
        )
    axes[0].set_ylabel("Spatial Exploration Diversity (bits)")
    handles = [
        plt.Line2D(
            [0], [0], color=colors["0717"], marker="o", label="0717 rooms"
        ),
        plt.Line2D(
            [0], [0], color=colors["0723"], marker="o", label="0723 rooms"
        ),
        plt.Line2D(
            [0], [0], color="#d73027", marker="o", label="Combined mean"
        ),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    figure.suptitle(
        "Within-room SED is higher in the second half of both grids"
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def stratified_profile_bootstrap_ci(
    values: np.ndarray,
    cohorts: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = sorted(set(cohorts.tolist()))
    bootstrap = np.zeros((samples, values.shape[1]), dtype=float)
    for label in labels:
        indices = np.flatnonzero(cohorts == label)
        sampled = rng.integers(
            0, indices.size, size=(samples, indices.size)
        )
        bootstrap += values[indices[sampled]].sum(axis=1)
    bootstrap /= values.shape[0]
    low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    return low, high


def plot_window_trends(
    profiles: Sequence[WindowProfile],
    output_path: Path,
    bootstrap_samples: int,
    seed: int,
) -> None:
    configure_plot_style()
    cohort_colors = {"0717": "#31688e", "0723": "#35b779"}
    figure, axes = plt.subplots(
        2, 3, figsize=(14, 8), sharex=False, sharey=False
    )
    for row_index, grid in enumerate(GRID_IDS):
        for column_index, window_count in enumerate(WINDOW_COUNTS):
            axis = axes[row_index, column_index]
            selected = [
                profile
                for profile in profiles
                if profile.grid == grid
                and profile.window_count == window_count
                and profile.all_players_positive
                and (
                    window_count == 2 or profile.inference_eligible
                )
            ]
            matrix = np.asarray(
                [profile.sed_values for profile in selected], dtype=float
            )
            cohorts = np.asarray(
                [profile.room.cohort for profile in selected]
            )
            x_values = (
                np.arange(window_count, dtype=float) + 0.5
            ) / window_count
            for profile in selected:
                axis.plot(
                    x_values,
                    profile.sed_values,
                    color=cohort_colors[profile.room.cohort],
                    alpha=0.12,
                    linewidth=0.7,
                )
            low, high = stratified_profile_bootstrap_ci(
                matrix,
                cohorts,
                bootstrap_samples,
                seed + row_index * 100 + window_count,
            )
            mean_values = matrix.mean(axis=0)
            axis.fill_between(
                x_values,
                low,
                high,
                color="#d73027",
                alpha=0.16,
                linewidth=0,
            )
            axis.plot(
                x_values,
                mean_values,
                color="#d73027",
                marker="o",
                linewidth=2,
                markersize=4,
            )
            axis.set_title(
                f"Grid {grid}: {window_count} windows (n={len(selected)})"
            )
            axis.set_xlim(0, 1)
            axis.set_xticks(
                np.linspace(0, 1, 5),
                ["0%", "25%", "50%", "75%", "100%"],
            )
            axis.grid(alpha=0.18)
            if row_index == 1:
                axis.set_xlabel("Normalized position in task")
            if column_index == 0:
                axis.set_ylabel("SED (bits)")
    figure.suptitle(
        "SED trajectories at 2, 5, and 10 normalized time-window resolutions\n"
        "Thin lines are analyzed rooms; red line is the combined mean; "
        "ribbon is a pointwise cohort-stratified 95% bootstrap interval"
    )
    handles = [
        plt.Line2D([0], [0], color="#31688e", label="0717 room"),
        plt.Line2D([0], [0], color="#35b779", label="0723 room"),
        plt.Line2D(
            [0], [0], color="#d73027", linewidth=2, label="Combined mean"
        ),
    ]
    figure.legend(
        handles=handles,
        ncol=3,
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_window_changes(
    profiles: Sequence[WindowProfile], output_path: Path
) -> None:
    configure_plot_style()
    colors = {2: "#440154", 5: "#21918c", 10: "#fde725"}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for axis, grid in zip(axes, GRID_IDS, strict=True):
        for window_count in WINDOW_COUNTS:
            selected = [
                profile
                for profile in profiles
                if profile.grid == grid
                and profile.window_count == window_count
                and profile.all_players_positive
                and (
                    window_count == 2 or profile.inference_eligible
                )
            ]
            matrix = np.asarray(
                [profile.sed_values for profile in selected], dtype=float
            )
            changes = matrix - matrix[:, [0]]
            x_values = (
                np.arange(window_count, dtype=float) + 0.5
            ) / window_count
            axis.plot(
                x_values,
                changes.mean(axis=0),
                color=colors[window_count],
                marker="o",
                linewidth=2,
                label=f"{window_count} windows (n={len(selected)})",
            )
        axis.axhline(0, color="#777777", linewidth=0.8)
        axis.set_xlim(0, 1)
        axis.set_xticks(
            np.linspace(0, 1, 5),
            ["0%", "25%", "50%", "75%", "100%"],
        )
        axis.set_title(f"Grid {grid}")
        axis.set_xlabel("Normalized position in task")
        axis.grid(alpha=0.18)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Mean SED change from first window (bits)")
    figure.suptitle(
        "Within-resolution SED change over time\n"
        "(centering avoids interpreting sampling-driven level differences "
        "between window sizes)"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def safe_filename(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    if not sanitized:
        raise ValueError(f"Cannot build a filename from {value!r}")
    return sanitized


def render_room_heatmap(
    room: Room,
    movements: MovementStore,
    output_path: Path,
) -> dict[str, object]:
    counts = movements.window_counts[2][room.index]
    probabilities = np.zeros_like(counts, dtype=float)
    for grid_index in range(2):
        for half_index in range(2):
            for player_index in range(4):
                total = int(
                    counts[
                        grid_index, half_index, player_index
                    ].sum()
                )
                if total:
                    probabilities[
                        grid_index, half_index, player_index
                    ] = (
                        counts[grid_index, half_index, player_index]
                        / total
                    )
    maximum = float(probabilities.max())
    if maximum <= 0:
        raise ValueError(f"{room.combined_room_id} has no heatmap events")

    configure_plot_style()
    figure, axes = plt.subplots(4, 4, figsize=(11, 10))
    row_specs = (
        (0, 0, "Grid 4 · first half"),
        (0, 1, "Grid 4 · second half"),
        (1, 0, "Grid 5 · first half"),
        (1, 1, "Grid 5 · second half"),
    )
    last_image = None
    row_sed_values: list[float | None] = []
    for row_index, (grid_index, half_index, row_label) in enumerate(
        row_specs
    ):
        row_sed = sed_for_four_players(
            counts[grid_index, half_index]
        )
        row_sed_values.append(row_sed)
        for player_index in range(4):
            axis = axes[row_index, player_index]
            player_counts = counts[
                grid_index, half_index, player_index
            ]
            total = int(player_counts.sum())
            if total:
                last_image = axis.imshow(
                    probabilities[
                        grid_index, half_index, player_index
                    ].reshape(GRID_HEIGHT, GRID_WIDTH),
                    origin="lower",
                    interpolation="nearest",
                    cmap="magma",
                    vmin=0,
                    vmax=maximum,
                )
            else:
                axis.set_facecolor("#eeeeee")
                axis.text(
                    0.5,
                    0.5,
                    "No events",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    color="#555555",
                )
            axis.set_xticks([0, 5, 11])
            axis.set_yticks([0, 5, 11])
            axis.set_xlim(-0.5, 11.5)
            axis.set_ylim(-0.5, 11.5)
            axis.set_title(
                (
                    f"Player {player_index + 1}\n"
                    f"n={total:,} movement rows"
                ),
                fontsize=8.5,
            )
            if player_index == 0:
                sed_label = (
                    "undefined" if row_sed is None else f"{row_sed:.3f}"
                )
                axis.set_ylabel(
                    f"{row_label}\nSED={sed_label}\ncellY",
                    fontsize=8,
                )
            if row_index == 3:
                axis.set_xlabel("cellX")
    figure.suptitle(
        (
            f"{room.cohort} room {room.room_id}: first/second-half "
            "movement distributions\n"
            "Each panel is normalized within its player and half; "
            "all panels share one color scale"
        )
    )
    figure.subplots_adjust(
        left=0.10,
        right=0.84,
        bottom=0.07,
        top=0.89,
        wspace=0.32,
        hspace=0.55,
    )
    if last_image is not None:
        colorbar_axis = figure.add_axes([0.88, 0.16, 0.018, 0.66])
        colorbar = figure.colorbar(last_image, cax=colorbar_axis)
        colorbar.set_label("Player-half visit probability")
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return {
        "cohort": room.cohort,
        "studyId": room.study_id,
        "roomId": room.room_id,
        "combinedRoomId": room.combined_room_id,
        "relativePngPath": output_path.as_posix(),
        "grid4FirstHalfSed": format_float(row_sed_values[0]),
        "grid4SecondHalfSed": format_float(row_sed_values[1]),
        "grid5FirstHalfSed": format_float(row_sed_values[2]),
        "grid5SecondHalfSed": format_float(row_sed_values[3]),
        "grid4FirstHalfValid": str(
            row_sed_values[0] is not None
        ).lower(),
        "grid4SecondHalfValid": str(
            row_sed_values[1] is not None
        ).lower(),
        "grid5FirstHalfValid": str(
            row_sed_values[2] is not None
        ).lower(),
        "grid5SecondHalfValid": str(
            row_sed_values[3] is not None
        ).lower(),
    }


def render_all_room_heatmaps(
    rooms: Sequence[Room],
    movements: MovementStore,
    output_dir: Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for room in rooms:
        cohort_dir = output_dir / "room_half_heatmaps" / room.cohort
        cohort_dir.mkdir(parents=True, exist_ok=True)
        output_path = cohort_dir / (
            f"{safe_filename(room.room_id)}_half_heatmaps.png"
        )
        row = render_room_heatmap(room, movements, output_path)
        row["relativePngPath"] = output_path.relative_to(
            output_dir
        ).as_posix()
        rows.append(row)
    return rows


def render_heatmap_gallery(
    heatmap_rows: Sequence[dict[str, object]], output_path: Path
) -> None:
    cards = []
    for row in heatmap_rows:
        title = html.escape(
            f"{row['cohort']} · {row['roomId']}"
        )
        image_path = html.escape(clean(row["relativePngPath"]))
        note = (
            "<p class=\"warning\">Grid 4 first-half SED is undefined "
            "because one player has no events.</p>"
            if clean(row["grid4FirstHalfValid"]) == "false"
            else ""
        )
        cards.append(
            (
                "<article><h2>"
                f"{title}</h2><a href=\"{image_path}\">"
                f"<img loading=\"lazy\" src=\"{image_path}\" alt=\""
                f"Movement heatmaps for {title}\"></a>{note}</article>"
            )
        )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Combined SED room heatmaps</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
main {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(360px,1fr));
        gap: 1.25rem; }}
article {{ border: 1px solid #ddd; border-radius: 8px; padding: 0.8rem;
           box-shadow: 0 1px 4px #0001; }}
h1 {{ margin-bottom: 0.25rem; }}
h2 {{ font-size: 1rem; margin: 0 0 0.5rem; }}
img {{ width: 100%; height: auto; display: block; }}
.warning {{ color: #9c2c19; font-size: 0.9rem; }}
</style>
</head>
<body>
<h1>First/second-half movement heatmaps</h1>
<p>57 rooms; panels are player-half visit probabilities with a shared
within-room color scale.</p>
<main>
{''.join(cards)}
</main>
</body>
</html>
"""
    output_path.write_text(document, encoding="utf-8")


def describe(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "standardDeviation": float(array.std(ddof=1)),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def build_descriptive_rows(
    results: Sequence[SedRoomResult],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    metric_attributes = (
        (
            "whole_session_pooled_grids",
            "whole_sed",
            "Pooled Grid 4 + Grid 5 cell distribution",
        ),
        ("grid_4", "grid_4_sed", "Grid 4 task window"),
        ("grid_5", "grid_5_sed", "Grid 5 task window"),
    )
    for cohort in ("0717", "0723", "combined"):
        selected = [
            result
            for result in results
            if cohort == "combined" or result.room.cohort == cohort
        ]
        for metric, attribute, scope in metric_attributes:
            summary = describe(
                [float(getattr(result, attribute)) for result in selected]
            )
            rows.append(
                {
                    "cohort": cohort,
                    "metric": metric,
                    "scope": scope,
                    "nRooms": len(selected),
                    "mean": format_float(summary["mean"]),
                    "standardDeviation": format_float(
                        summary["standardDeviation"]
                    ),
                    "median": format_float(summary["median"]),
                    "minimum": format_float(summary["minimum"]),
                    "maximum": format_float(summary["maximum"]),
                    "jsdLogBase": 2,
                    "smoothing": "none",
                }
            )
    return rows


def build_audit_rows(
    rooms: Sequence[Room], movements: MovementStore
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in COHORT_SPECS:
        cohort_rooms = [
            room for room in rooms if room.cohort == spec.cohort
        ]
        audit = movements.audits[spec.cohort]
        rows.append(
            {
                "cohort": spec.cohort,
                "movementFile": (
                    spec.data_dir / "player_movements.csv"
                ).as_posix(),
                "validityMappingFile": spec.mapping_path.as_posix(),
                "validityRule": spec.validity_rule,
                "mappingRoomsBeforeExplicitExclusions": (
                    spec.expected_mapping_rooms
                ),
                "explicitlyExcludedRooms": "|".join(spec.excluded_rooms),
                "retainedRooms": len(cohort_rooms),
                "retainedPlayers": len(cohort_rooms) * 4,
                "rawMovementRows": audit.total_rows,
                "retainedRoomRowsAllRecordedPhases": (
                    audit.selected_all_phase_rows
                ),
                "retainedRoomRowsTaggedGrid4Or5": (
                    audit.selected_main_tagged_rows
                ),
                "strictMainTaskRowsIncluded": audit.strict_main_rows,
                "rowsBeforeTaskStartExcluded": audit.before_start_rows,
                "rowsAtOrAfterTaskEndExcluded": (
                    audit.at_or_after_end_rows
                ),
                "maximumPostEndLagMs": audit.maximum_post_end_lag_ms,
                "sameCellStrictMainTaskRowsIncluded": (
                    audit.same_cell_strict_rows
                ),
                "rawHeatmapGroupsValidated": audit.heatmap_groups,
                "minimumCellX": audit.min_x,
                "maximumCellX": audit.max_x,
                "minimumCellY": audit.min_y,
                "maximumCellY": audit.max_y,
                "taskWindowConvention": "[task_start,task_end)",
                "assignmentValidation": (
                    "cohort+studyId+roomId+participantId+sessionId"
                ),
                "heatmapSummaryCountsMatchRawRows": "true",
            }
        )
    combined = {
        "cohort": "combined",
        "movementFile": "two cohort-specific files",
        "validityMappingFile": "two cohort-specific mappings",
        "validityRule": "29 retained 0717 rooms + 28 retained 0723 rooms",
        "mappingRoomsBeforeExplicitExclusions": sum(
            spec.expected_mapping_rooms for spec in COHORT_SPECS
        ),
        "explicitlyExcludedRooms": "|".join(
            room
            for spec in COHORT_SPECS
            for room in spec.excluded_rooms
        ),
        "retainedRooms": len(rooms),
        "retainedPlayers": len(rooms) * 4,
        "rawMovementRows": sum(
            audit.total_rows for audit in movements.audits.values()
        ),
        "retainedRoomRowsAllRecordedPhases": sum(
            audit.selected_all_phase_rows
            for audit in movements.audits.values()
        ),
        "retainedRoomRowsTaggedGrid4Or5": sum(
            audit.selected_main_tagged_rows
            for audit in movements.audits.values()
        ),
        "strictMainTaskRowsIncluded": sum(
            audit.strict_main_rows
            for audit in movements.audits.values()
        ),
        "rowsBeforeTaskStartExcluded": sum(
            audit.before_start_rows
            for audit in movements.audits.values()
        ),
        "rowsAtOrAfterTaskEndExcluded": sum(
            audit.at_or_after_end_rows
            for audit in movements.audits.values()
        ),
        "maximumPostEndLagMs": max(
            audit.maximum_post_end_lag_ms
            for audit in movements.audits.values()
        ),
        "sameCellStrictMainTaskRowsIncluded": sum(
            audit.same_cell_strict_rows
            for audit in movements.audits.values()
        ),
        "rawHeatmapGroupsValidated": sum(
            audit.heatmap_groups
            for audit in movements.audits.values()
        ),
        "minimumCellX": min(
            audit.min_x for audit in movements.audits.values()
        ),
        "maximumCellX": max(
            audit.max_x for audit in movements.audits.values()
        ),
        "minimumCellY": min(
            audit.min_y for audit in movements.audits.values()
        ),
        "maximumCellY": max(
            audit.max_y for audit in movements.audits.values()
        ),
        "taskWindowConvention": "[task_start,task_end)",
        "assignmentValidation": (
            "cohort+studyId+roomId+participantId+sessionId"
        ),
        "heatmapSummaryCountsMatchRawRows": "true",
    }
    rows.append(combined)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_checksum_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in COHORT_SPECS:
        sources = (
            ("movement", spec.data_dir / "player_movements.csv"),
            ("validity_mapping", spec.mapping_path),
            ("roster", spec.data_dir / "actual_players_by_room.csv"),
            ("task_events", spec.data_dir / "task_events.csv"),
            ("grid_order", spec.data_dir / spec.order_filename),
            (
                "heatmap_summary",
                spec.data_dir
                / "player_movement_heatmaps"
                / "movement_heatmap_summary.csv",
            ),
        )
        for role, path in sources:
            rows.append(
                {
                    "cohort": spec.cohort,
                    "sourceRole": role,
                    "path": path.as_posix(),
                    "sizeBytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=fields, extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)


def report_float(
    row: Mapping[str, object], field: str, digits: int = 4
) -> str:
    value = clean(row[field])
    return "NA" if not value else f"{float(value):.{digits}f}"


def report_p(row: Mapping[str, object], field: str) -> str:
    value = clean(row[field])
    return "NA" if not value else f"{float(value):.3g}"


def render_report(
    *,
    rooms: Sequence[Room],
    movements: MovementStore,
    sed_results: Sequence[SedRoomResult],
    temporal_results: Sequence[TemporalRoomResult],
    temporal_tests: Sequence[dict[str, object]],
    window_tests: Sequence[dict[str, object]],
    rarefaction_minimum: int,
    rarefaction_maximum: int,
    bootstrap_samples: int,
    rarefaction_replicates: int,
    plot_bootstrap_samples: int,
    seed: int,
    heatmaps_generated: bool,
) -> str:
    primary_4 = find_test_row(temporal_tests, "primary_raw_grid_4")
    primary_5 = find_test_row(temporal_tests, "primary_raw_grid_5")
    rarefied_4 = find_test_row(
        temporal_tests, "sensitivity_rarefied_grid_4"
    )
    rarefied_5 = find_test_row(
        temporal_tests, "sensitivity_rarefied_grid_5"
    )
    moving_4 = find_test_row(
        temporal_tests, "sensitivity_moving_only_grid_4"
    )
    moving_5 = find_test_row(
        temporal_tests, "sensitivity_moving_only_grid_5"
    )
    window_k10_grid_4 = find_test_row(
        window_tests, "exploratory_linear_slope_k10_grid_4"
    )
    descriptive = build_descriptive_rows(sed_results)

    def descriptive_row(cohort: str, metric: str) -> dict[str, object]:
        matches = [
            row
            for row in descriptive
            if row["cohort"] == cohort and row["metric"] == metric
        ]
        if len(matches) != 1:
            raise AssertionError("Descriptive report lookup failed")
        return matches[0]

    audits = movements.audits
    audit_0717 = audits["0717"]
    audit_0723 = audits["0723"]
    missing = [
        result
        for result in temporal_results
        if result.difference is None
    ]
    missing_description = "; ".join(
        (
            f"`{result.room.room_id}` Grid {result.grid}, empty player "
            + ", ".join(
                str(index + 1)
                for index, count in enumerate(result.first_events)
                if count == 0
            )
            + " first-half distribution"
        )
        for result in missing
    )
    task_durations = [
        room.windows[grid].duration_ms / 1000.0
        for room in rooms
        for grid in GRID_IDS
    ]
    median_duration = float(np.median(task_durations))
    approximate_windows = {
        count: median_duration / count for count in WINDOW_COUNTS
    }
    heatmap_output_text = (
        (
            f"- `{HEATMAP_GALLERY_FILENAME}`: browsable gallery.\n"
            f"- `{HEATMAP_INDEX_FILENAME}`: room-to-image index.\n"
            "- `room_half_heatmaps/0717/` and "
            "`room_half_heatmaps/0723/`: 57 PNG figures."
        )
        if heatmaps_generated
        else "- Room heatmaps were skipped for this run."
    )

    window_lines = []
    for row in window_tests:
        window_lines.append(
            (
                f"| {row['gridId']} | {row['windowCount']} | "
                f"{row['rawCompleteProfiles']} | "
                f"{row['inferenceEligibleProfiles']} | "
                f"{report_float(row, 'meanDifference', 4)} | "
                f"[{report_float(row, 'stratifiedBootstrapBca95CiLow', 4)}, "
                f"{report_float(row, 'stratifiedBootstrapBca95CiHigh', 4)}] | "
                f"{report_float(row, 'medianDifference', 4)} | "
                f"{report_float(row, 'meanLastMinusFirstWindowSed', 4)} | "
                f"{report_float(row, 'meanPlayerEventsFirstWindow', 1)}→"
                f"{report_float(row, 'meanPlayerEventsLastWindow', 1)} | "
                f"{report_p(row, 'holmAdjustedPairedTPValue')} | "
                f"{report_p(row, 'holmAdjustedExactWilcoxonPValue')} |"
            )
        )
    window_table = "\n".join(window_lines)

    full_lines = []
    for cohort in ("0717", "0723", "combined"):
        whole = descriptive_row(cohort, "whole_session_pooled_grids")
        grid_4 = descriptive_row(cohort, "grid_4")
        grid_5 = descriptive_row(cohort, "grid_5")
        full_lines.append(
            (
                f"| {cohort} | {whole['nRooms']} | "
                f"{report_float(whole, 'mean', 4)} | "
                f"{report_float(grid_4, 'mean', 4)} | "
                f"{report_float(grid_5, 'mean', 4)} |"
            )
        )
    full_table = "\n".join(full_lines)

    return f"""# Combined Spatial Exploration Diversity analysis

## Plain-language answer

The combined dataset contains the requested **57 valid rooms**: 29 from the
0717 export and 28 from the 0723 export. Whole-task SED is calculable for all
57 rooms.

For the temporal comparison, SED is higher in the second half on both grids:

| Grid | Paired rooms | First-half mean | Second-half mean | Mean change (second − first) | Stratified BCa 95% CI | Exact paired sign-flip p | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | {primary_4['nRooms']} | {report_float(primary_4, 'meanA')} | {report_float(primary_4, 'meanB')} | +{report_float(primary_4, 'meanDifference')} | [{report_float(primary_4, 'stratifiedBootstrapBca95CiLow')}, {report_float(primary_4, 'stratifiedBootstrapBca95CiHigh')}] | {report_p(primary_4, 'exactPairedMeanPermutationPValue')} | {report_p(primary_4, 'holmAdjustedPermutationPValue')} |
| 5 | {primary_5['nRooms']} | {report_float(primary_5, 'meanA')} | {report_float(primary_5, 'meanB')} | +{report_float(primary_5, 'meanDifference')} | [{report_float(primary_5, 'stratifiedBootstrapBca95CiLow')}, {report_float(primary_5, 'stratifiedBootstrapBca95CiHigh')}] | {report_p(primary_5, 'exactPairedMeanPermutationPValue')} | {report_p(primary_5, 'holmAdjustedPermutationPValue')} |

This is strong evidence of a temporal increase in spatial differentiation
between teammates. The effect is not just a few extreme rooms: SED increased
in {primary_4['positiveDifferences']}/{primary_4['nRooms']} Grid-4 rooms and
{primary_5['positiveDifferences']}/{primary_5['nRooms']} Grid-5 rooms.

One carefully retained exception is important: {missing_description}. Its
full-grid SED is valid, but unsmoothed half-specific SED is mathematically
undefined. It is left missing rather than smoothed or imputed. Consequently,
Grid 4 has 56 paired rooms; Grid 5 has all 57.

## What SED measures

For each player, movement destinations (`cellX`, `cellY`) are converted to a
visit-probability distribution over the 12 × 12 stored grid. For four players
there are six unordered pairs. SED is their mean Jensen–Shannon divergence:

`SED = (1 / 6) × Σ JSD(P_i, P_j)`, for all `i < j`.

JSD uses base-2 logarithms, so SED is in bits and lies from 0 to 1. A value
near 0 means players visited cells in similar proportions; a larger value
means their spatial distributions differed more. No pseudocounts or smoothing
are used. Same-cell movement records are included in the primary metric,
consistent with the recorded visit-event definition.

Whole-session SED pools each player's Grid-4 and Grid-5 visit counts before
normalization. This pooled value is not the arithmetic mean of the two
grid-specific SED values.

## Data inspection and inclusion

| Cohort | Raw movement rows | Valid rooms | Valid players | Retained main-grid tagged rows | Strict rows inside task windows | Before start | At/after end excluded | Heatmap groups cross-checked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0717 | {audit_0717.total_rows:,} | 29 | 116 | {audit_0717.selected_main_tagged_rows:,} | {audit_0717.strict_main_rows:,} | {audit_0717.before_start_rows:,} | {audit_0717.at_or_after_end_rows:,} | {audit_0717.heatmap_groups:,} |
| 0723 | {audit_0723.total_rows:,} | 28 | 112 | {audit_0723.selected_main_tagged_rows:,} | {audit_0723.strict_main_rows:,} | {audit_0723.before_start_rows:,} | {audit_0723.at_or_after_end_rows:,} | {audit_0723.heatmap_groups:,} |

- 0717 uses the retained-30 proficiency mapping with canonical room
  `JM7dHcNmL` removed, giving the requested 29.
- 0723 uses the repository's primary 28-room validity mapping. It reflects
  57 exported rooms minus 23 incomplete rooms, five rooms with sustained
  pre-terminal inactivity, and one complete room with late-session cessation
  and no post-survey.
- Every included room has exactly four rostered players, complete task
  endpoints, and a valid Grid-4/Grid-5 order. Player assignments were checked
  using cohort, study, room, participant, and session together.
- Retained cohorts have no overlapping room, participant, session, or study
  IDs. Cohort remains in every output key to make provenance explicit.
- `cellX,cellY` exactly matched `toX,toY` in every retained movement row. Raw
  heatmap-summary counts exactly matched the raw movement groups.
- Task windows use `[task_start, task_end)`. This excludes
  {audit_0717.at_or_after_end_rows + audit_0723.at_or_after_end_rows:,}
  retained-room rows at or after an endpoint and includes no rows before a
  start. The largest excluded post-end lag was
  {max(audit_0717.maximum_post_end_lag_ms, audit_0723.maximum_post_end_lag_ms):,}
  ms.

## Whole-session and grid-specific SED

| Cohort | Rooms | Mean pooled whole-session SED | Mean Grid-4 SED | Mean Grid-5 SED |
|---|---:|---:|---:|---:|
{full_table}

Room-level values, pairwise JSD components, and player probability
distributions are in the CSV outputs listed below.

## Statistical test used for first-half versus second-half SED

### Primary test: exact paired mean sign-flip permutation

The unit of analysis is a **room**, not a player or movement row. For each
room and grid, the analysis computes `d = second-half SED − first-half SED`.
Under the null hypothesis that the labels “first” and “second” are
exchangeable within a room, each room's `d` can be sign-flipped. The exact
two-sided p-value is the fraction of all `2^N` sign assignments whose absolute
mean change is at least as large as observed. A branch-and-bound counter
enumerates the tail exactly; it is not a Monte Carlo p-value.

Because Grid 4 and Grid 5 are two planned tests, Holm's step-down procedure
controls the family-wise error rate across them. The conclusions remain
significant after this correction.

The uncertainty interval is a **95% BCa paired-room bootstrap**, resampling
rooms within the 0717 and 0723 cohorts separately so the observed batch sizes
stay fixed. It estimates the plausible range for the mean change.

### Robustness tests

The CSV also reports:

- the exact Wilcoxon signed-rank test, which uses ranks and is less sensitive
  to extreme change values;
- the exact sign test, which asks only whether more rooms increase than
  decrease;
- a conventional paired t-test and standardized paired mean effect (`d_z`) as
  a parametric sensitivity analysis.

| Grid | Exact Wilcoxon p (Holm p) | Rank-biserial effect | Exact sign p (Holm p) | Paired t p (Holm p) | Paired d_z |
|---|---:|---:|---:|---:|---:|
| 4 | {report_p(primary_4, 'exactWilcoxonPValue')} ({report_p(primary_4, 'holmAdjustedExactWilcoxonPValue')}) | {report_float(primary_4, 'matchedPairsRankBiserial', 3)} | {report_p(primary_4, 'exactSignTestPValue')} ({report_p(primary_4, 'holmAdjustedSignTestPValue')}) | {report_p(primary_4, 'pairedTPValue')} ({report_p(primary_4, 'holmAdjustedPairedTPValue')}) | {report_float(primary_4, 'pairedStandardizedMeanDifferenceDz', 3)} |
| 5 | {report_p(primary_5, 'exactWilcoxonPValue')} ({report_p(primary_5, 'holmAdjustedExactWilcoxonPValue')}) | {report_float(primary_5, 'matchedPairsRankBiserial', 3)} | {report_p(primary_5, 'exactSignTestPValue')} ({report_p(primary_5, 'holmAdjustedSignTestPValue')}) | {report_p(primary_5, 'pairedTPValue')} ({report_p(primary_5, 'holmAdjustedPairedTPValue')}) | {report_float(primary_5, 'pairedStandardizedMeanDifferenceDz', 3)} |

All of these tests agree on the direction and statistical significance.
P-values quantify incompatibility with each test's null model; they are not
the probability that the null hypothesis is true.

### Acquisition-batch check

The room-level changes do not show evidence of differing between acquisition
batches. The estimated 0723-minus-0717 mean-change differences are
{report_float(primary_4, 'cohortMeanDifference0723Minus0717', 4)} and
{report_float(primary_5, 'cohortMeanDifference0723Minus0717', 4)},
respectively. Welch tests, aligned with those mean differences and
Holm-adjusted across grids, give p=
{report_p(primary_4, 'holmAdjustedWelchCohortDifferencePValue')} for Grid 4
and p={report_p(primary_5, 'holmAdjustedWelchCohortDifferencePValue')} for
Grid 5. Exact Mann–Whitney distribution/rank sensitivity p-values are
{report_p(primary_4, 'holmAdjustedExactMannWhitneyCohortDifferencePValue')}
and
{report_p(primary_5, 'holmAdjustedExactMannWhitneyCohortDifferencePValue')}.
This is a consistency check, not proof that the batches are identical.

### Event-count sensitivity

Shorter windows can inflate empirical divergence when there are fewer samples.
As a sensitivity analysis, all eight player-half distributions within each
room-grid were hypergeometrically downsampled to their common minimum event
count ({rarefaction_minimum:,}–{rarefaction_maximum:,}), then SED was averaged
over {rarefaction_replicates:,} fixed-seed replicates.

- Grid 4 rarefied mean change:
  {report_float(rarefied_4, 'meanDifference', 4)}, exact Wilcoxon
  p={report_p(rarefied_4, 'exactWilcoxonPValue')}.
- Grid 5 rarefied mean change:
  {report_float(rarefied_5, 'meanDifference', 4)}, exact Wilcoxon
  p={report_p(rarefied_5, 'exactWilcoxonPValue')}.
- Removing same-cell records also preserves the direction: Grid 4 change
  {report_float(moving_4, 'meanDifference', 4)}, Grid 5 change
  {report_float(moving_5, 'meanDifference', 4)}.

These are sensitivity checks; the raw all-event half comparison above remains
the primary analysis.

## Trends at different time-window sizes

Each task is divided by normalized elapsed time into K=2, 5, and 10 equal
windows using
`min(K−1, floor((time−start)×K/(end−start)))`. The median analyzed task lasts
{median_duration:.1f} seconds, so the windows are approximately
{approximate_windows[2]:.0f}, {approximate_windows[5]:.0f}, and
{approximate_windows[10]:.0f} seconds.

The 2-window analysis is the planned half comparison. For exploratory 5- and
10-window trend tests, a room-grid profile is included only if every player
has at least {MIN_TREND_EVENTS_PER_PLAYER_BIN} events in every bin. A linear
SED slope is estimated within each room. The mean-slope analysis uses a
one-sample t-test of the room slopes with Holm adjustment across the four
exploratory K-by-grid tests, and a cohort-stratified BCa interval describes
uncertainty. An **exact Wilcoxon signed-rank test** is reported as a
distribution-free sensitivity test of whether the signed-rank location is
zero; its four p-values are Holm-adjusted separately.

| Grid | Windows | Complete raw profiles | Profiles meeting ≥20 events/player/bin | Mean slope | BCa 95% CI for mean slope | Median slope | Mean last−first-window change | Mean events/player, first→last bin | Holm t-test p | Holm exact-Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{window_table}

The trajectory figures should be interpreted within a given resolution.
Absolute SED typically rises as bins get finer because each empirical
distribution contains fewer movement events. Therefore, comparing the
vertical level of K=2 directly with K=10 would confound temporal scale with
sampling sparsity. The centered-change figure is included to make
within-resolution trends easier to see.

No event-count rarefaction was applied to the K=5/K=10 slopes. The table shows
that mean per-player counts are similar in the first and last analyzed bins,
and the ≥20 threshold removes the sparsest profiles, but residual
within-resolution sampling-depth effects remain possible. The plotted
K=5/K=10 profiles use the same thresholded subsets as the tests; their
bootstrap ribbons are pointwise, not simultaneous.

Grid 5 shows the clearest, nearly monotonic rise at both resolutions. Grid 4
has a smaller and less linear trend: at K=10 the mean trajectory turns down
in the final bin, and only
{window_k10_grid_4['positiveDifferences']}/{window_k10_grid_4['nRooms']} room
slopes are positive. Its magnitude-free Holm sign-test p-value is
{report_p(window_k10_grid_4, 'holmAdjustedSignTestPValue')},
so that fine-resolution Grid-4 pattern should be treated as weaker and
magnitude-dependent rather than as uniformly increasing across rooms.

## Heatmaps

Each room figure contains 16 panels: four players across Grid-4 first/second
half and Grid-5 first/second half. Each panel is normalized to that
player-half's visit probabilities, and all panels in a room share a color
scale. Thus the visual comparison aligns with the probability distributions
used by JSD rather than being dominated by raw event volume. An empty panel is
shown explicitly rather than filled.

{heatmap_output_text}

## Output files

- `{SUMMARY_FILENAME}`: one row per room with pooled and grid-specific SED.
- `{PAIRWISE_FILENAME}`: the six player-pair JSD values behind each room SED.
- `{DISTRIBUTIONS_FILENAME}`: nonzero player-cell counts and probabilities.
- `{DESCRIPTIVE_FILENAME}`: cohort and combined descriptive summaries.
- `{TEMPORAL_FILENAME}`: room-grid first/second values, counts, missingness,
  rarefaction, and moving-only sensitivities.
- `{TEMPORAL_TESTS_FILENAME}`: primary and sensitivity statistical tests.
- `{WINDOWS_FILENAME}`: every room/grid/bin SED at K=2, 5, and 10.
- `{WINDOW_TESTS_FILENAME}`: exploratory room-slope tests.
- `{PAIRED_PLOT_FILENAME}`: paired first/second-half figure.
- `{WINDOW_TREND_PLOT_FILENAME}`: multiresolution room and mean trajectories.
- `{WINDOW_CHANGE_PLOT_FILENAME}`: first-window-centered trajectories.
- `{AUDIT_FILENAME}`: source-row and boundary audit.
- `{CHECKSUM_FILENAME}`: SHA-256 checksums of all source inputs.

## Reproducibility

Run from the repository root:

```bash
python3 scripts/analyze_combined_spatial_exploration_diversity.py --overwrite
```

This run used {bootstrap_samples:,} BCa bootstrap samples,
{rarefaction_replicates:,} rarefaction replicates,
{plot_bootstrap_samples:,} plot-bootstrap samples, and random seed {seed}.

## Interpretation limits

- SED is descriptive of distributional separation; it does not say which
  player explored more, why separation arose, or whether separation is
  beneficial.
- Repeated movement records are temporally dependent, which is why statistical
  inference is performed at the room level.
- Half-window boundaries are normalized by each task's duration; they are not
  based on a fixed wall-clock timestamp.
- The finer-window slope analyses are exploratory and more sensitive to sparse
  sampling than the primary half comparison.
"""


def prepare_output_directory(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. "
                "Use --overwrite to replace this dedicated analysis output."
            )
        if output_dir.resolve() in {
            Path.cwd().resolve(),
            Path("/").resolve(),
        }:
            raise ValueError("Refusing to replace a broad output directory")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)


def run_analysis(args: argparse.Namespace) -> dict[str, object]:
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100")
    if args.rarefaction_replicates < 1:
        raise ValueError("--rarefaction-replicates must be positive")
    if args.plot_bootstrap_samples < 100:
        raise ValueError("--plot-bootstrap-samples must be at least 100")

    rooms = load_all_rooms()
    movements = scan_movements(rooms)
    sed_results, pair_results = calculate_room_sed(rooms, movements)
    temporal_results = calculate_temporal_results(rooms, movements)
    rarefaction_minimum, rarefaction_maximum = (
        apply_equal_count_rarefaction(
            temporal_results,
            movements,
            args.rarefaction_replicates,
            args.seed + 10,
        )
    )
    profiles = calculate_window_profiles(rooms, movements)
    temporal_tests = build_temporal_test_rows(
        temporal_results, args.bootstrap_samples, args.seed + 20
    )
    window_tests = build_window_test_rows(
        profiles, movements, args.bootstrap_samples, args.seed + 30
    )

    prepare_output_directory(args.output_dir, args.overwrite)
    write_csv(
        args.output_dir / SUMMARY_FILENAME,
        build_summary_rows(sed_results, movements),
    )
    write_csv(
        args.output_dir / PAIRWISE_FILENAME,
        build_pairwise_rows(pair_results, movements),
    )
    write_csv(
        args.output_dir / DISTRIBUTIONS_FILENAME,
        build_distribution_rows(rooms, movements),
    )
    write_csv(
        args.output_dir / DESCRIPTIVE_FILENAME,
        build_descriptive_rows(sed_results),
    )
    write_csv(
        args.output_dir / TEMPORAL_FILENAME,
        build_temporal_rows(
            temporal_results, args.rarefaction_replicates
        ),
    )
    write_csv(
        args.output_dir / TEMPORAL_TESTS_FILENAME, temporal_tests
    )
    write_csv(
        args.output_dir / WINDOWS_FILENAME,
        build_window_rows(profiles, movements),
    )
    write_csv(
        args.output_dir / WINDOW_TESTS_FILENAME, window_tests
    )
    write_csv(
        args.output_dir / AUDIT_FILENAME,
        build_audit_rows(rooms, movements),
    )
    write_csv(
        args.output_dir / CHECKSUM_FILENAME, build_checksum_rows()
    )

    plot_temporal_pairs(
        temporal_results,
        temporal_tests,
        args.output_dir / PAIRED_PLOT_FILENAME,
    )
    plot_window_trends(
        profiles,
        args.output_dir / WINDOW_TREND_PLOT_FILENAME,
        args.plot_bootstrap_samples,
        args.seed + 40,
    )
    plot_window_changes(
        profiles, args.output_dir / WINDOW_CHANGE_PLOT_FILENAME
    )

    heatmap_rows: list[dict[str, object]] = []
    if not args.skip_room_heatmaps:
        heatmap_rows = render_all_room_heatmaps(
            rooms, movements, args.output_dir
        )
        write_csv(
            args.output_dir / HEATMAP_INDEX_FILENAME, heatmap_rows
        )
        render_heatmap_gallery(
            heatmap_rows,
            args.output_dir / HEATMAP_GALLERY_FILENAME,
        )

    report = render_report(
        rooms=rooms,
        movements=movements,
        sed_results=sed_results,
        temporal_results=temporal_results,
        temporal_tests=temporal_tests,
        window_tests=window_tests,
        rarefaction_minimum=rarefaction_minimum,
        rarefaction_maximum=rarefaction_maximum,
        bootstrap_samples=args.bootstrap_samples,
        rarefaction_replicates=args.rarefaction_replicates,
        plot_bootstrap_samples=args.plot_bootstrap_samples,
        seed=args.seed,
        heatmaps_generated=not args.skip_room_heatmaps,
    )
    (args.output_dir / REPORT_FILENAME).write_text(
        report, encoding="utf-8"
    )
    return {
        "rooms": rooms,
        "movements": movements,
        "sed_results": sed_results,
        "temporal_results": temporal_results,
        "temporal_tests": temporal_tests,
        "window_tests": window_tests,
        "heatmap_rows": heatmap_rows,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    outputs = run_analysis(args)
    primary_4 = find_test_row(
        outputs["temporal_tests"], "primary_raw_grid_4"
    )
    primary_5 = find_test_row(
        outputs["temporal_tests"], "primary_raw_grid_5"
    )
    print(f"Wrote combined SED analysis to {args.output_dir.resolve()}")
    print(
        "Grid 4: "
        f"n={primary_4['nRooms']}, "
        f"mean change={float(primary_4['meanDifference']):+.6f}, "
        "Holm exact-p="
        f"{float(primary_4['holmAdjustedPermutationPValue']):.6g}"
    )
    print(
        "Grid 5: "
        f"n={primary_5['nRooms']}, "
        f"mean change={float(primary_5['meanDifference']):+.6f}, "
        "Holm exact-p="
        f"{float(primary_5['holmAdjustedPermutationPValue']):.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
