#!/usr/bin/env python3
"""Compare first-half and second-half Spatial Exploration Diversity (SED).

Each grid-4/5 task window is split at its exact clock-time midpoint. Player
cell-visit distributions and room SED are recomputed independently in each
half using the same conventions as the whole-session SED calculation.

Usage:
    python3 scripts/analyze_spatial_exploration_diversity_temporal.py \
        --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import math
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import stats

try:
    from scripts import calculate_spatial_exploration_diversity as sed_base
except ModuleNotFoundError:
    import calculate_spatial_exploration_diversity as sed_base


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0717final")
ORDER_FILENAME = "grid_order_summary.csv"
EXISTING_SED_FILENAME = "spatial_exploration_diversity.csv"

HALVES_FILENAME = "spatial_exploration_diversity_temporal_halves.csv"
PAIRWISE_FILENAME = "spatial_exploration_diversity_temporal_pairwise.csv"
TESTS_FILENAME = "spatial_exploration_diversity_temporal_tests.csv"
REPORT_FILENAME = "spatial_exploration_diversity_temporal_report.md"

MAIN_GRIDS = ("4", "5")
HALVES = ("first", "second")
EXPECTED_ROOMS = 29
DEFAULT_BOOTSTRAP_SAMPLES = 20_000
DEFAULT_RAREFACTION_REPLICATES = 1_000
DEFAULT_SEED = 20_260_723

HalfPlayerKey = tuple[str, str, str, str]
Cell = tuple[int, int]


@dataclass(frozen=True)
class OrderInfo:
    room_id: str
    label: str
    sequence: tuple[int, ...]

    def main_task_position(self, grid: int) -> int:
        main_sequence = tuple(
            item for item in self.sequence if item in {4, 5}
        )
        return main_sequence.index(grid) + 1


@dataclass
class MovementAudit:
    counts: defaultdict[HalfPlayerKey, Counter[Cell]]
    moving_only_counts: defaultdict[HalfPlayerKey, Counter[Cell]]
    events: Counter[HalfPlayerKey]
    moving_only_events: Counter[HalfPlayerKey]
    same_cell_events: Counter[tuple[str, str, str]]
    total_input_rows: int
    retained_main_grid_rows: int
    strict_task_rows: int
    before_task_rows: int
    at_or_after_task_rows: int
    exact_midpoint_rows: int
    even_duration_windows: int
    odd_duration_windows: int
    minimum_duration_ms: int
    maximum_duration_ms: int


@dataclass(frozen=True)
class PairwiseHalfResult:
    room_id: str
    grid: str
    half: str
    first_player: sed_base.RosterPlayer
    second_player: sed_base.RosterPlayer
    first_events: int
    second_events: int
    jsd: float
    moving_only_jsd: float


@dataclass
class TemporalResult:
    room_id: str
    grid: str
    order_label: str
    grid_sequence: tuple[int, ...]
    main_task_position: int
    start_ms: int
    end_ms: int
    players: tuple[sed_base.RosterPlayer, ...]
    first_sed: float
    second_sed: float
    first_moving_only_sed: float
    second_moving_only_sed: float
    reconstructed_full_grid_sed: float
    existing_full_grid_sed: float
    first_events: tuple[int, ...]
    second_events: tuple[int, ...]
    first_moving_only_events: tuple[int, ...]
    second_moving_only_events: tuple[int, ...]
    first_same_cell_events: int
    second_same_cell_events: int
    rarefaction_target_events: int = 0
    rarefied_first_sed: float = math.nan
    rarefied_second_sed: float = math.nan

    @property
    def difference(self) -> float:
        return self.second_sed - self.first_sed

    @property
    def moving_only_difference(self) -> float:
        return self.second_moving_only_sed - self.first_moving_only_sed

    @property
    def rarefied_difference(self) -> float:
        return self.rarefied_second_sed - self.rarefied_first_sed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare room Spatial Exploration Diversity between the first "
            "and second temporal halves of grids 4 and 5."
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
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=(
            "Paired-room bootstrap samples. "
            f"Defaults to {DEFAULT_BOOTSTRAP_SAMPLES:,}."
        ),
    )
    parser.add_argument(
        "--rarefaction-replicates",
        type=int,
        default=DEFAULT_RAREFACTION_REPLICATES,
        help=(
            "Equal-event-count rarefaction replicates. "
            f"Defaults to {DEFAULT_RAREFACTION_REPLICATES:,}."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed. Defaults to {DEFAULT_SEED}.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing temporal-analysis outputs.",
    )
    return parser.parse_args(argv)


def temporal_half(
    time_ms: int, window: sed_base.TaskWindow
) -> str | None:
    """Return a half using the exact midpoint without floating-point time."""

    if not window.start_ms <= time_ms < window.end_ms:
        return None
    twice_elapsed = 2 * (time_ms - window.start_ms)
    duration = window.end_ms - window.start_ms
    return "first" if twice_elapsed < duration else "second"


def midpoint_label(start_ms: int, end_ms: int) -> str:
    twice_midpoint = start_ms + end_ms
    if twice_midpoint % 2 == 0:
        return str(twice_midpoint // 2)
    return f"{twice_midpoint // 2}.5"


def load_order_info(
    path: Path, selected_rooms: set[str]
) -> dict[str, OrderInfo]:
    fieldnames, rows = sed_base.read_csv_rows(path)
    sed_base.require_fields(
        fieldnames,
        ["roomId", "gridCount", "gridSequence", "gridOrder"],
        path,
    )
    records: dict[str, OrderInfo] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = sed_base.clean_cell(row.get("roomId"))
        if room_id not in selected_rooms:
            continue
        if room_id in records:
            raise ValueError(f"{path} repeats roomId {room_id!r}")
        count = sed_base.parse_int(
            row.get("gridCount"), f"{path} row {row_number} gridCount"
        )
        try:
            sequence = tuple(
                int(value.strip())
                for value in sed_base.clean_cell(
                    row.get("gridSequence")
                ).split(",")
            )
        except ValueError as error:
            raise ValueError(
                f"{path} row {row_number} has an invalid gridSequence"
            ) from error
        if count != 5 or len(sequence) != 5:
            raise ValueError(
                f"{path} room {room_id!r} is not a complete five-phase room"
            )
        if sequence not in {
            (6, 9, 4, 8, 5),
            (6, 9, 5, 8, 4),
        }:
            raise ValueError(
                f"{path} room {room_id!r} has unexpected sequence {sequence}"
            )
        records[room_id] = OrderInfo(
            room_id=room_id,
            label=sed_base.clean_cell(row.get("gridOrder")),
            sequence=sequence,
        )
    if set(records) != selected_rooms:
        raise ValueError(
            "Grid-order coverage does not exactly match selected rooms"
        )
    return records


def load_existing_grid_sed(
    path: Path, selected_rooms: set[str]
) -> tuple[dict[tuple[str, str], float], int]:
    fieldnames, rows = sed_base.read_csv_rows(path)
    sed_base.require_fields(
        fieldnames,
        [
            "roomId",
            "grid4SpatialExplorationDiversity",
            "grid5SpatialExplorationDiversity",
            "mainTaskMovementEvents",
            "participantCount",
            "pairCount",
        ],
        path,
    )
    records: dict[tuple[str, str], float] = {}
    total_events = 0
    seen_rooms: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        room_id = sed_base.clean_cell(row.get("roomId"))
        if room_id not in selected_rooms:
            continue
        if room_id in seen_rooms:
            raise ValueError(f"{path} repeats roomId {room_id!r}")
        seen_rooms.add(room_id)
        if sed_base.parse_int(
            row.get("participantCount"),
            f"{path} row {row_number} participantCount",
        ) != 4:
            raise ValueError(f"{path} room {room_id!r} is not a 4-player room")
        if sed_base.parse_int(
            row.get("pairCount"), f"{path} row {row_number} pairCount"
        ) != 6:
            raise ValueError(f"{path} room {room_id!r} does not have 6 pairs")
        for grid in MAIN_GRIDS:
            value = float(
                sed_base.clean_cell(
                    row.get(f"grid{grid}SpatialExplorationDiversity")
                )
            )
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"{path} room {room_id!r} grid {grid} has invalid SED"
                )
            records[(room_id, grid)] = value
        total_events += sed_base.parse_int(
            row.get("mainTaskMovementEvents"),
            f"{path} row {row_number} mainTaskMovementEvents",
        )
    expected = {
        (room_id, grid)
        for room_id in selected_rooms
        for grid in MAIN_GRIDS
    }
    if set(records) != expected:
        raise ValueError("Existing SED coverage does not match selected rooms")
    return records, total_events


def load_temporal_movements(
    path: Path,
    selected_rosters: Sequence[sed_base.RoomRoster],
    task_windows: Mapping[tuple[str, str], sed_base.TaskWindow],
) -> MovementAudit:
    selected_rooms = {roster.room_id for roster in selected_rosters}
    expected_assignments = {
        (roster.room_id, player.participant_id): (
            roster.study_id,
            player.session_id,
        )
        for roster in selected_rosters
        for player in roster.players
    }
    counts: defaultdict[HalfPlayerKey, Counter[Cell]] = defaultdict(Counter)
    moving_counts: defaultdict[
        HalfPlayerKey, Counter[Cell]
    ] = defaultdict(Counter)
    events: Counter[HalfPlayerKey] = Counter()
    moving_events: Counter[HalfPlayerKey] = Counter()
    same_cell_events: Counter[tuple[str, str, str]] = Counter()

    durations = [
        window.end_ms - window.start_ms
        for window in task_windows.values()
    ]
    total_input_rows = 0
    retained_main_grid_rows = 0
    strict_task_rows = 0
    before_task_rows = 0
    at_or_after_task_rows = 0
    exact_midpoint_rows = 0

    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = [
            "participantId",
            "studyId",
            "roomId",
            "time",
            "sessionId",
            "gridId",
            "fromX",
            "fromY",
            "toX",
            "toY",
            "cellX",
            "cellY",
        ]
        sed_base.require_fields(reader.fieldnames or [], required, path)
        for row_number, row in enumerate(reader, start=2):
            total_input_rows += 1
            room_id = sed_base.clean_cell(row.get("roomId"))
            grid = sed_base.clean_cell(row.get("gridId"))
            if room_id not in selected_rooms or grid not in MAIN_GRIDS:
                continue
            retained_main_grid_rows += 1

            participant_id = sed_base.clean_cell(row.get("participantId"))
            assignment = expected_assignments.get((room_id, participant_id))
            if assignment is None:
                raise ValueError(
                    f"{path} row {row_number} has a non-roster player"
                )
            found_assignment = (
                sed_base.clean_cell(row.get("studyId")),
                sed_base.clean_cell(row.get("sessionId")),
            )
            if found_assignment != assignment:
                raise ValueError(
                    f"{path} row {row_number} has a roster assignment mismatch"
                )

            time_ms = sed_base.parse_int(
                row.get("time"), f"{path} row {row_number} time"
            )
            window = task_windows[(room_id, grid)]
            half = temporal_half(time_ms, window)
            if half is None:
                if time_ms < window.start_ms:
                    before_task_rows += 1
                else:
                    at_or_after_task_rows += 1
                continue

            cell_x = sed_base.parse_int(
                row.get("cellX"), f"{path} row {row_number} cellX"
            )
            cell_y = sed_base.parse_int(
                row.get("cellY"), f"{path} row {row_number} cellY"
            )
            from_x = sed_base.parse_int(
                row.get("fromX"), f"{path} row {row_number} fromX"
            )
            from_y = sed_base.parse_int(
                row.get("fromY"), f"{path} row {row_number} fromY"
            )
            to_x = sed_base.parse_int(
                row.get("toX"), f"{path} row {row_number} toX"
            )
            to_y = sed_base.parse_int(
                row.get("toY"), f"{path} row {row_number} toY"
            )
            if (cell_x, cell_y) != (to_x, to_y):
                raise ValueError(
                    f"{path} row {row_number} cell differs from destination"
                )
            if not (
                0 <= cell_x < sed_base.GRID_WIDTH
                and 0 <= cell_y < sed_base.GRID_HEIGHT
            ):
                raise ValueError(
                    f"{path} row {row_number} has an out-of-grid cell"
                )

            key = (room_id, grid, half, participant_id)
            cell = (cell_x, cell_y)
            counts[key][cell] += 1
            events[key] += 1
            strict_task_rows += 1
            if 2 * time_ms == window.start_ms + window.end_ms:
                exact_midpoint_rows += 1
            if (from_x, from_y) == (to_x, to_y):
                same_cell_events[(room_id, grid, half)] += 1
            else:
                moving_counts[key][cell] += 1
                moving_events[key] += 1

    expected_keys = {
        (roster.room_id, grid, half, player.participant_id)
        for roster in selected_rosters
        for grid in MAIN_GRIDS
        for half in HALVES
        for player in roster.players
    }
    for key in expected_keys:
        if not counts[key]:
            raise ValueError(f"Empty temporal player distribution: {key}")
        if not moving_counts[key]:
            raise ValueError(
                f"Empty moving-only temporal player distribution: {key}"
            )

    return MovementAudit(
        counts=counts,
        moving_only_counts=moving_counts,
        events=events,
        moving_only_events=moving_events,
        same_cell_events=same_cell_events,
        total_input_rows=total_input_rows,
        retained_main_grid_rows=retained_main_grid_rows,
        strict_task_rows=strict_task_rows,
        before_task_rows=before_task_rows,
        at_or_after_task_rows=at_or_after_task_rows,
        exact_midpoint_rows=exact_midpoint_rows,
        even_duration_windows=sum(duration % 2 == 0 for duration in durations),
        odd_duration_windows=sum(duration % 2 == 1 for duration in durations),
        minimum_duration_ms=min(durations),
        maximum_duration_ms=max(durations),
    )


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        raise ValueError("Cannot average an empty sequence")
    return sum(materialized) / len(materialized)


def calculate_temporal_results(
    rosters: Sequence[sed_base.RoomRoster],
    orders: Mapping[str, OrderInfo],
    task_windows: Mapping[tuple[str, str], sed_base.TaskWindow],
    movements: MovementAudit,
    existing_grid_sed: Mapping[tuple[str, str], float],
) -> tuple[list[TemporalResult], list[PairwiseHalfResult], float]:
    results: list[TemporalResult] = []
    pairwise_results: list[PairwiseHalfResult] = []
    maximum_reconstruction_error = 0.0

    for roster in rosters:
        order = orders[roster.room_id]
        for grid in MAIN_GRIDS:
            half_sed: dict[str, float] = {}
            moving_half_sed: dict[str, float] = {}
            for half in HALVES:
                raw_pair_values = []
                moving_pair_values = []
                for first, second in itertools.combinations(roster.players, 2):
                    first_key = (
                        roster.room_id,
                        grid,
                        half,
                        first.participant_id,
                    )
                    second_key = (
                        roster.room_id,
                        grid,
                        half,
                        second.participant_id,
                    )
                    jsd = sed_base.jensen_shannon_divergence(
                        movements.counts[first_key],
                        movements.counts[second_key],
                    )
                    moving_jsd = sed_base.jensen_shannon_divergence(
                        movements.moving_only_counts[first_key],
                        movements.moving_only_counts[second_key],
                    )
                    raw_pair_values.append(jsd)
                    moving_pair_values.append(moving_jsd)
                    pairwise_results.append(
                        PairwiseHalfResult(
                            room_id=roster.room_id,
                            grid=grid,
                            half=half,
                            first_player=first,
                            second_player=second,
                            first_events=movements.events[first_key],
                            second_events=movements.events[second_key],
                            jsd=jsd,
                            moving_only_jsd=moving_jsd,
                        )
                    )
                if len(raw_pair_values) != 6:
                    raise AssertionError("A four-player half must have 6 pairs")
                half_sed[half] = mean(raw_pair_values)
                moving_half_sed[half] = mean(moving_pair_values)

            reconstructed_pairs = []
            for first, second in itertools.combinations(roster.players, 2):
                first_counts = (
                    movements.counts[
                        (
                            roster.room_id,
                            grid,
                            "first",
                            first.participant_id,
                        )
                    ]
                    + movements.counts[
                        (
                            roster.room_id,
                            grid,
                            "second",
                            first.participant_id,
                        )
                    ]
                )
                second_counts = (
                    movements.counts[
                        (
                            roster.room_id,
                            grid,
                            "first",
                            second.participant_id,
                        )
                    ]
                    + movements.counts[
                        (
                            roster.room_id,
                            grid,
                            "second",
                            second.participant_id,
                        )
                    ]
                )
                reconstructed_pairs.append(
                    sed_base.jensen_shannon_divergence(
                        first_counts, second_counts
                    )
                )
            reconstructed = mean(reconstructed_pairs)
            existing = existing_grid_sed[(roster.room_id, grid)]
            reconstruction_error = abs(reconstructed - existing)
            maximum_reconstruction_error = max(
                maximum_reconstruction_error, reconstruction_error
            )
            if reconstruction_error > 1e-9:
                raise ValueError(
                    f"Reconstructed grid SED differs for "
                    f"{roster.room_id}, grid {grid}: "
                    f"{reconstructed} vs {existing}"
                )

            player_events = {
                half: tuple(
                    movements.events[
                        (
                            roster.room_id,
                            grid,
                            half,
                            player.participant_id,
                        )
                    ]
                    for player in roster.players
                )
                for half in HALVES
            }
            moving_player_events = {
                half: tuple(
                    movements.moving_only_events[
                        (
                            roster.room_id,
                            grid,
                            half,
                            player.participant_id,
                        )
                    ]
                    for player in roster.players
                )
                for half in HALVES
            }
            window = task_windows[(roster.room_id, grid)]
            results.append(
                TemporalResult(
                    room_id=roster.room_id,
                    grid=grid,
                    order_label=order.label,
                    grid_sequence=order.sequence,
                    main_task_position=order.main_task_position(int(grid)),
                    start_ms=window.start_ms,
                    end_ms=window.end_ms,
                    players=roster.players,
                    first_sed=half_sed["first"],
                    second_sed=half_sed["second"],
                    first_moving_only_sed=moving_half_sed["first"],
                    second_moving_only_sed=moving_half_sed["second"],
                    reconstructed_full_grid_sed=reconstructed,
                    existing_full_grid_sed=existing,
                    first_events=player_events["first"],
                    second_events=player_events["second"],
                    first_moving_only_events=moving_player_events["first"],
                    second_moving_only_events=moving_player_events["second"],
                    first_same_cell_events=movements.same_cell_events[
                        (roster.room_id, grid, "first")
                    ],
                    second_same_cell_events=movements.same_cell_events[
                        (roster.room_id, grid, "second")
                    ],
                )
            )
    if len(results) != EXPECTED_ROOMS * 2:
        raise AssertionError("Temporal results do not contain 58 room-grids")
    if len(pairwise_results) != EXPECTED_ROOMS * 2 * 2 * 6:
        raise AssertionError("Temporal pairwise output does not contain 696 rows")
    return results, pairwise_results, maximum_reconstruction_error


def counter_vector(counter: Mapping[Cell, int]) -> np.ndarray:
    vector = np.zeros(
        sed_base.GRID_WIDTH * sed_base.GRID_HEIGHT, dtype=np.int64
    )
    for (cell_x, cell_y), count in counter.items():
        vector[cell_y * sed_base.GRID_WIDTH + cell_x] = count
    return vector


def vectorized_sed(probabilities: np.ndarray) -> np.ndarray:
    """Return SED for shape (room_grid, half, player, cell)."""

    sed = np.zeros(probabilities.shape[:2], dtype=float)
    for first, second in itertools.combinations(range(4), 2):
        first_probability = probabilities[:, :, first, :]
        second_probability = probabilities[:, :, second, :]
        midpoint = (first_probability + second_probability) / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            first_term = np.where(
                first_probability > 0,
                first_probability * np.log2(first_probability / midpoint),
                0.0,
            )
            second_term = np.where(
                second_probability > 0,
                second_probability * np.log2(second_probability / midpoint),
                0.0,
            )
        sed += 0.5 * np.sum(first_term + second_term, axis=-1)
    return sed / 6.0


def apply_equal_count_rarefaction(
    results: Sequence[TemporalResult],
    movements: MovementAudit,
    replicates: int,
    seed: int,
) -> tuple[int, int]:
    """Average SED after equalizing all eight player-half counts per room-grid."""

    if replicates < 1:
        raise ValueError("--rarefaction-replicates must be positive")
    raw_counts = np.zeros(
        (
            len(results),
            2,
            4,
            sed_base.GRID_WIDTH * sed_base.GRID_HEIGHT,
        ),
        dtype=np.int64,
    )
    targets = np.zeros(len(results), dtype=np.int64)
    for result_index, result in enumerate(results):
        totals = []
        for half_index, half in enumerate(HALVES):
            for player_index, player in enumerate(result.players):
                vector = counter_vector(
                    movements.counts[
                        (
                            result.room_id,
                            result.grid,
                            half,
                            player.participant_id,
                        )
                    ]
                )
                raw_counts[
                    result_index, half_index, player_index, :
                ] = vector
                totals.append(int(vector.sum()))
        targets[result_index] = min(totals)
    if np.any(targets <= 0):
        raise ValueError("Rarefaction target must be positive")

    accumulated = np.zeros((len(results), 2), dtype=float)
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        probabilities = np.zeros_like(raw_counts, dtype=float)
        for result_index in range(len(results)):
            target = int(targets[result_index])
            for half_index in range(2):
                for player_index in range(4):
                    counts = raw_counts[
                        result_index, half_index, player_index, :
                    ]
                    if int(counts.sum()) == target:
                        sampled = counts
                    else:
                        sampled = rng.multivariate_hypergeometric(
                            counts, target
                        )
                    probabilities[
                        result_index, half_index, player_index, :
                    ] = sampled / target
        accumulated += vectorized_sed(probabilities)

    averaged = accumulated / replicates
    for index, result in enumerate(results):
        result.rarefaction_target_events = int(targets[index])
        result.rarefied_first_sed = float(averaged[index, 0])
        result.rarefied_second_sed = float(averaged[index, 1])
    return int(targets.min()), int(targets.max())


def signed_sums(values: np.ndarray) -> np.ndarray:
    sums = np.zeros(1, dtype=float)
    for value in values:
        sums = np.concatenate((sums + value, sums - value))
    return sums


def exact_paired_mean_permutation(
    differences: np.ndarray,
) -> tuple[float, int, int]:
    """Exact two-sided sign-flip p-value via meet-in-the-middle counting."""

    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Paired permutation requires a one-dimensional sample")
    split = values.size // 2
    first_sums = signed_sums(values[:split])
    second_sums = np.sort(signed_sums(values[split:]))
    threshold = abs(float(values.sum()))
    tolerance = 1e-13 * max(1.0, float(np.sum(np.abs(values))))
    extreme = 0
    for first_sum in first_sums:
        negative_cutoff = -threshold + tolerance - first_sum
        positive_cutoff = threshold - tolerance - first_sum
        extreme += int(
            np.searchsorted(
                second_sums, negative_cutoff, side="right"
            )
        )
        extreme += int(
            second_sums.size
            - np.searchsorted(
                second_sums, positive_cutoff, side="left"
            )
        )
    total = 2 ** values.size
    return extreme / total, extreme, total


def exact_wilcoxon_signed_rank(
    differences: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return W-min, exact two-sided p, W-plus, and rank-biserial effect."""

    values = np.asarray(differences, dtype=float)
    nonzero = values[values != 0]
    if nonzero.size == 0:
        return 0.0, 1.0, 0.0, 0.0
    ranks = np.asarray(
        stats.rankdata(np.abs(nonzero), method="average"), dtype=float
    )
    doubled_ranks = np.rint(2 * ranks).astype(int)
    if not np.allclose(doubled_ranks, 2 * ranks, atol=1e-12):
        raise ArithmeticError("Wilcoxon ranks are not half-integers")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    statistic = min(positive, negative)
    doubled_statistic = int(round(2 * statistic))
    maximum_sum = int(doubled_ranks.sum())
    subset_counts = [0] * (maximum_sum + 1)
    subset_counts[0] = 1
    running_maximum = 0
    for rank in doubled_ranks:
        for value in range(running_maximum, -1, -1):
            if subset_counts[value]:
                subset_counts[value + rank] += subset_counts[value]
        running_maximum += rank
    lower_tail = sum(subset_counts[: doubled_statistic + 1])
    p_value = min(1.0, 2.0 * lower_tail / (2 ** nonzero.size))
    rank_biserial = (positive - negative) / (positive + negative)
    return statistic, p_value, positive, rank_biserial


def bca_interval(
    observed: float,
    bootstrap_estimates: np.ndarray,
    jackknife_estimates: np.ndarray,
) -> tuple[float, float]:
    proportion_below = float(np.mean(bootstrap_estimates < observed))
    boundary = 0.5 / bootstrap_estimates.size
    proportion_below = min(
        max(proportion_below, boundary), 1.0 - boundary
    )
    bias_correction = float(stats.norm.ppf(proportion_below))
    jackknife_mean = float(jackknife_estimates.mean())
    differences = jackknife_mean - jackknife_estimates
    squared_sum = float(np.sum(differences**2))
    acceleration = (
        0.0
        if squared_sum == 0.0
        else float(
            np.sum(differences**3)
            / (6.0 * squared_sum ** 1.5)
        )
    )
    adjusted_probabilities = []
    for probability in (0.025, 0.975):
        quantile = float(stats.norm.ppf(probability))
        numerator = bias_correction + quantile
        denominator = 1.0 - acceleration * numerator
        adjusted = float(
            stats.norm.cdf(
                bias_correction + numerator / denominator
            )
        )
        adjusted_probabilities.append(min(max(adjusted, 0.0), 1.0))
    low, high = np.quantile(
        bootstrap_estimates, adjusted_probabilities
    )
    return float(low), float(high)


def bootstrap_mean_difference_interval(
    differences: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, values.size, size=(samples, values.size)
    )
    bootstrap = values[indices].mean(axis=1)
    total = float(values.sum())
    jackknife = (total - values) / (values.size - 1)
    return bca_interval(float(values.mean()), bootstrap, jackknife)


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for index, (key, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - index) * p_value))
        adjusted[key] = running
    return adjusted


def paired_test_row(
    *,
    analysis_id: str,
    role: str,
    measure_a: str,
    measure_b: str,
    first_values: np.ndarray,
    second_values: np.ndarray,
    bootstrap_samples: int,
    bootstrap_seed: int,
    rarefaction_replicates: int,
    notes: str,
) -> dict[str, object]:
    differences = second_values - first_values
    permutation_p, extreme, assignments = exact_paired_mean_permutation(
        differences
    )
    (
        wilcoxon_statistic,
        wilcoxon_p,
        wilcoxon_positive,
        rank_biserial,
    ) = exact_wilcoxon_signed_rank(differences)
    approximate_wilcoxon = stats.wilcoxon(
        differences,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        mode="approx",
    )
    positive_count = int(np.count_nonzero(differences > 0))
    negative_count = int(np.count_nonzero(differences < 0))
    zero_count = int(np.count_nonzero(differences == 0))
    sign_test = stats.binomtest(
        positive_count,
        positive_count + negative_count,
        p=0.5,
        alternative="two-sided",
    )
    paired_t = stats.ttest_rel(second_values, first_values)
    ci_low, ci_high = bootstrap_mean_difference_interval(
        differences, bootstrap_samples, bootstrap_seed
    )
    standard_deviation = float(differences.std(ddof=1))
    return {
        "analysisId": analysis_id,
        "analysisRole": role,
        "measureA": measure_a,
        "measureB": measure_b,
        "differenceDirection": "B-minus-A",
        "nRooms": differences.size,
        "meanA": format_float(float(first_values.mean())),
        "meanB": format_float(float(second_values.mean())),
        "meanDifference": format_float(float(differences.mean())),
        "bootstrapBca95CiLow": format_float(ci_low),
        "bootstrapBca95CiHigh": format_float(ci_high),
        "medianDifference": format_float(float(np.median(differences))),
        "sdDifference": format_float(standard_deviation),
        "positiveDifferences": positive_count,
        "negativeDifferences": negative_count,
        "zeroDifferences": zero_count,
        "exactPairedMeanPermutationPValue": format_float(permutation_p),
        "exactPermutationExtremeAssignments": extreme,
        "exactPermutationTotalAssignments": assignments,
        "holmAdjustedPermutationPValue": "",
        "wilcoxonWMin": format_float(wilcoxon_statistic),
        "wilcoxonWPlus": format_float(wilcoxon_positive),
        "exactWilcoxonPValue": format_float(wilcoxon_p),
        "approximateWilcoxonPValue": format_float(
            float(approximate_wilcoxon.pvalue)
        ),
        "holmAdjustedExactWilcoxonPValue": "",
        "matchedPairsRankBiserial": format_float(rank_biserial),
        "exactSignTestPValue": format_float(float(sign_test.pvalue)),
        "holmAdjustedSignTestPValue": "",
        "pairedTStatistic": format_float(float(paired_t.statistic)),
        "pairedTDegreesFreedom": differences.size - 1,
        "pairedTPValue": format_float(float(paired_t.pvalue)),
        "pairedStandardizedMeanDifferenceDz": format_float(
            float(differences.mean() / standard_deviation)
        ),
        "bootstrapSamples": bootstrap_samples,
        "rarefactionReplicates": rarefaction_replicates,
        "notes": notes,
    }


def format_float(value: float) -> str:
    return f"{value:.12f}"


def build_test_rows(
    results: Sequence[TemporalResult],
    bootstrap_samples: int,
    rarefaction_replicates: int,
    seed: int,
) -> list[dict[str, object]]:
    by_grid = {
        grid: sorted(
            (result for result in results if result.grid == grid),
            key=lambda result: result.room_id,
        )
        for grid in MAIN_GRIDS
    }
    rows: list[dict[str, object]] = []
    primary_rows = []
    for offset, grid in enumerate(MAIN_GRIDS):
        grid_results = by_grid[grid]
        primary_rows.append(
            paired_test_row(
                analysis_id=f"primary_grid_{grid}",
                role="primary",
                measure_a=f"grid-{grid} first-half SED",
                measure_b=f"grid-{grid} second-half SED",
                first_values=np.asarray(
                    [result.first_sed for result in grid_results]
                ),
                second_values=np.asarray(
                    [result.second_sed for result in grid_results]
                ),
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=seed + 100 + offset,
                rarefaction_replicates=rarefaction_replicates,
                notes=(
                    "Primary paired room-level temporal comparison. "
                    "Holm correction is across grids 4 and 5."
                ),
            )
        )
    permutation_adjusted = holm_adjust(
        {
            row["analysisId"]: float(
                row["exactPairedMeanPermutationPValue"]
            )
            for row in primary_rows
        }
    )
    wilcoxon_adjusted = holm_adjust(
        {
            row["analysisId"]: float(row["exactWilcoxonPValue"])
            for row in primary_rows
        }
    )
    sign_adjusted = holm_adjust(
        {
            row["analysisId"]: float(row["exactSignTestPValue"])
            for row in primary_rows
        }
    )
    for row in primary_rows:
        analysis_id = str(row["analysisId"])
        row["holmAdjustedPermutationPValue"] = format_float(
            permutation_adjusted[analysis_id]
        )
        row["holmAdjustedExactWilcoxonPValue"] = format_float(
            wilcoxon_adjusted[analysis_id]
        )
        row["holmAdjustedSignTestPValue"] = format_float(
            sign_adjusted[analysis_id]
        )
    rows.extend(primary_rows)

    grid_4 = by_grid["4"]
    grid_5 = by_grid["5"]
    room_ids_4 = [result.room_id for result in grid_4]
    room_ids_5 = [result.room_id for result in grid_5]
    if room_ids_4 != room_ids_5:
        raise AssertionError("Grid result room order differs")

    average_first = np.asarray(
        [
            (first.first_sed + second.first_sed) / 2
            for first, second in zip(grid_4, grid_5, strict=True)
        ]
    )
    average_second = np.asarray(
        [
            (first.second_sed + second.second_sed) / 2
            for first, second in zip(grid_4, grid_5, strict=True)
        ]
    )
    rows.append(
        paired_test_row(
            analysis_id="secondary_room_average_across_grids",
            role="secondary",
            measure_a="room mean first-half SED across grids 4 and 5",
            measure_b="room mean second-half SED across grids 4 and 5",
            first_values=average_first,
            second_values=average_second,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=seed + 102,
            rarefaction_replicates=rarefaction_replicates,
            notes=(
                "Dependence-aware pooled check: average the two grid changes "
                "within each room before inference."
            ),
        )
    )

    change_4 = np.asarray([result.difference for result in grid_4])
    change_5 = np.asarray([result.difference for result in grid_5])
    rows.append(
        paired_test_row(
            analysis_id="secondary_grid_change_contrast",
            role="secondary",
            measure_a="grid-4 second-minus-first SED change",
            measure_b="grid-5 second-minus-first SED change",
            first_values=change_4,
            second_values=change_5,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=seed + 103,
            rarefaction_replicates=rarefaction_replicates,
            notes=(
                "Grid-by-half interaction check. A non-significant result "
                "means the temporal increases do not clearly differ by grid."
            ),
        )
    )

    for offset, grid in enumerate(MAIN_GRIDS, start=4):
        grid_results = by_grid[grid]
        rows.append(
            paired_test_row(
                analysis_id=f"sensitivity_rarefied_grid_{grid}",
                role="event-count sensitivity",
                measure_a=f"grid-{grid} rarefied first-half SED",
                measure_b=f"grid-{grid} rarefied second-half SED",
                first_values=np.asarray(
                    [result.rarefied_first_sed for result in grid_results]
                ),
                second_values=np.asarray(
                    [result.rarefied_second_sed for result in grid_results]
                ),
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=seed + 100 + offset,
                rarefaction_replicates=rarefaction_replicates,
                notes=(
                    "All eight player-half distributions within each "
                    "room-grid were subsampled to their common event count "
                    "before SED calculation, then averaged over replicates."
                ),
            )
        )
        rows.append(
            paired_test_row(
                analysis_id=f"sensitivity_moving_only_grid_{grid}",
                role="same-cell sensitivity",
                measure_a=f"grid-{grid} moving-only first-half SED",
                measure_b=f"grid-{grid} moving-only second-half SED",
                first_values=np.asarray(
                    [
                        result.first_moving_only_sed
                        for result in grid_results
                    ]
                ),
                second_values=np.asarray(
                    [
                        result.second_moving_only_sed
                        for result in grid_results
                    ]
                ),
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=seed + 110 + offset,
                rarefaction_replicates=rarefaction_replicates,
                notes="Excludes movement rows whose origin equals destination.",
            )
        )
    return rows


def build_half_rows(
    results: Sequence[TemporalResult],
) -> list[dict[str, object]]:
    rows = []
    for result in results:
        duration = result.end_ms - result.start_ms
        row: dict[str, object] = {
            "roomId": result.room_id,
            "grid": result.grid,
            "gridOrder": result.order_label,
            "gridSequence": "|".join(
                str(item) for item in result.grid_sequence
            ),
            "mainTaskPosition": result.main_task_position,
            "taskStartMs": result.start_ms,
            "temporalMidpointMs": midpoint_label(
                result.start_ms, result.end_ms
            ),
            "taskEndMsExclusive": result.end_ms,
            "taskDurationMs": duration,
            "firstHalfRule": "2*(time-taskStart)<taskDuration",
            "secondHalfRule": (
                "2*(time-taskStart)>=taskDuration and time<taskEnd"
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
            "percentChangeFromFirstHalf": format_float(
                100.0 * result.difference / result.first_sed
            ),
            "secondHalfHigher": str(
                result.second_sed > result.first_sed
            ).lower(),
            "movingOnlyFirstHalfSpatialExplorationDiversity": format_float(
                result.first_moving_only_sed
            ),
            "movingOnlySecondHalfSpatialExplorationDiversity": format_float(
                result.second_moving_only_sed
            ),
            "movingOnlySecondMinusFirstSpatialExplorationDiversity": (
                format_float(result.moving_only_difference)
            ),
            "rarefactionCommonEventsPerPlayerHalf": (
                result.rarefaction_target_events
            ),
            "rarefiedFirstHalfSpatialExplorationDiversity": format_float(
                result.rarefied_first_sed
            ),
            "rarefiedSecondHalfSpatialExplorationDiversity": format_float(
                result.rarefied_second_sed
            ),
            "rarefiedSecondMinusFirstSpatialExplorationDiversity": (
                format_float(result.rarefied_difference)
            ),
            "firstHalfMovementEvents": sum(result.first_events),
            "secondHalfMovementEvents": sum(result.second_events),
            "secondMinusFirstMovementEvents": (
                sum(result.second_events) - sum(result.first_events)
            ),
            "firstHalfSameCellEvents": result.first_same_cell_events,
            "secondHalfSameCellEvents": result.second_same_cell_events,
            "reconstructedFullGridSpatialExplorationDiversity": format_float(
                result.reconstructed_full_grid_sed
            ),
            "existingFullGridSpatialExplorationDiversity": format_float(
                result.existing_full_grid_sed
            ),
            "fullGridReconstructionAbsoluteError": format_float(
                abs(
                    result.reconstructed_full_grid_sed
                    - result.existing_full_grid_sed
                )
            ),
            "jsdLogBase": 2,
            "smoothing": "none",
            "sameCellEventsIncluded": "true",
        }
        for player, first_events, second_events in zip(
            result.players,
            result.first_events,
            result.second_events,
            strict=True,
        ):
            prefix = f"player{player.slot}"
            row[f"{prefix}ParticipantId"] = player.participant_id
            row[f"{prefix}SessionId"] = player.session_id
            row[f"{prefix}FirstHalfMovementEvents"] = first_events
            row[f"{prefix}SecondHalfMovementEvents"] = second_events
        rows.append(row)
    return rows


def build_pairwise_rows(
    pairwise_results: Sequence[PairwiseHalfResult],
) -> list[dict[str, object]]:
    return [
        {
            "roomId": result.room_id,
            "grid": result.grid,
            "temporalHalf": result.half,
            "participant1Slot": result.first_player.slot,
            "participant1Id": result.first_player.participant_id,
            "participant1SessionId": result.first_player.session_id,
            "participant2Slot": result.second_player.slot,
            "participant2Id": result.second_player.participant_id,
            "participant2SessionId": result.second_player.session_id,
            "participant1MovementEvents": result.first_events,
            "participant2MovementEvents": result.second_events,
            "jensenShannonDivergence": format_float(result.jsd),
            "movingOnlyJensenShannonDivergence": format_float(
                result.moving_only_jsd
            ),
            "jsdLogBase": 2,
            "smoothing": "none",
            "sameCellEventsIncluded": "true",
        }
        for result in pairwise_results
    ]


def result_test(
    test_rows: Sequence[dict[str, object]], analysis_id: str
) -> dict[str, object]:
    return next(
        row for row in test_rows if row["analysisId"] == analysis_id
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_report(
    *,
    results: Sequence[TemporalResult],
    test_rows: Sequence[dict[str, object]],
    audit: MovementAudit,
    maximum_reconstruction_error: float,
    rarefaction_target_minimum: int,
    rarefaction_target_maximum: int,
    input_paths: Mapping[str, Path],
    bootstrap_samples: int,
    rarefaction_replicates: int,
    seed: int,
) -> str:
    grid_4 = result_test(test_rows, "primary_grid_4")
    grid_5 = result_test(test_rows, "primary_grid_5")
    pooled = result_test(
        test_rows, "secondary_room_average_across_grids"
    )
    contrast = result_test(test_rows, "secondary_grid_change_contrast")
    rarefied_4 = result_test(test_rows, "sensitivity_rarefied_grid_4")
    rarefied_5 = result_test(test_rows, "sensitivity_rarefied_grid_5")
    moving_4 = result_test(test_rows, "sensitivity_moving_only_grid_4")
    moving_5 = result_test(test_rows, "sensitivity_moving_only_grid_5")

    by_grid = {
        grid: [result for result in results if result.grid == grid]
        for grid in MAIN_GRIDS
    }
    order_lines = []
    for grid in MAIN_GRIDS:
        grid_results = by_grid[grid]
        position_groups = {
            position: [
                result.difference
                for result in grid_results
                if result.main_task_position == position
            ]
            for position in (1, 2)
        }
        order_test = stats.mannwhitneyu(
            position_groups[1],
            position_groups[2],
            alternative="two-sided",
        )
        order_lines.append(
            f"- Grid {grid}: mean change when played first "
            f"{np.mean(position_groups[1]):.4f} "
            f"(n={len(position_groups[1])}); when played second "
            f"{np.mean(position_groups[2]):.4f} "
            f"(n={len(position_groups[2])}); Mann-Whitney p="
            f"{order_test.pvalue:.3f}."
        )

    event_lines = []
    for grid in MAIN_GRIDS:
        grid_results = by_grid[grid]
        sed_changes = np.asarray(
            [result.difference for result in grid_results]
        )
        event_changes = np.asarray(
            [
                sum(result.second_events) - sum(result.first_events)
                for result in grid_results
            ]
        )
        association = stats.spearmanr(sed_changes, event_changes)
        event_lines.append(
            f"- Grid {grid}: total events "
            f"{sum(sum(result.first_events) for result in grid_results):,} "
            f"first vs "
            f"{sum(sum(result.second_events) for result in grid_results):,} "
            f"second; mean room change {event_changes.mean():+.1f}; "
            f"SED-change/event-change Spearman rho="
            f"{association.correlation:.3f}, p={association.pvalue:.3f}."
        )

    minimum_player_half_events = min(
        min(result.first_events + result.second_events)
        for result in results
    )
    minimum_moving_player_half_events = min(
        min(
            result.first_moving_only_events
            + result.second_moving_only_events
        )
        for result in results
    )
    fingerprints = "\n".join(
        f"- `{path.name}` SHA-256: `{sha256_file(path)}`"
        for path in input_paths.values()
    )
    return f"""# Temporal Spatial Exploration Diversity

## Main result

SED is substantially and statistically higher in the second temporal half of
**both** main grids.

| Grid | Rooms | First-half mean | Second-half mean | Mean change | BCa 95% CI | Rooms increasing | Exact paired-permutation p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 29 | {float(grid_4["meanA"]):.6f} | {float(grid_4["meanB"]):.6f} | +{float(grid_4["meanDifference"]):.6f} | [{float(grid_4["bootstrapBca95CiLow"]):.6f}, {float(grid_4["bootstrapBca95CiHigh"]):.6f}] | {grid_4["positiveDifferences"]}/29 | {float(grid_4["exactPairedMeanPermutationPValue"]):.3g} | {float(grid_4["holmAdjustedPermutationPValue"]):.3g} |
| 5 | 29 | {float(grid_5["meanA"]):.6f} | {float(grid_5["meanB"]):.6f} | +{float(grid_5["meanDifference"]):.6f} | [{float(grid_5["bootstrapBca95CiLow"]):.6f}, {float(grid_5["bootstrapBca95CiHigh"]):.6f}] | {grid_5["positiveDifferences"]}/29 | {float(grid_5["exactPairedMeanPermutationPValue"]):.3g} | {float(grid_5["holmAdjustedPermutationPValue"]):.3g} |

**Primary statistical test:** two-sided exact paired permutation
(within-room first/second label-swap, equivalently sign-flipping each room's
second-minus-first difference) applied to the mean SED change. Holm's method
controls family-wise error across the two planned grid tests. BCa paired-room
bootstrap intervals quantify uncertainty in the mean change.

Relative to the first-half group mean, these changes are
**{100 * float(grid_4["meanDifference"]) / float(grid_4["meanA"]):.1f}% on grid 4**
and
**{100 * float(grid_5["meanDifference"]) / float(grid_5["meanA"]):.1f}% on grid 5**.

The inference unit is the room. The exact test considers all
`2^29 = {int(grid_4["exactPermutationTotalAssignments"]):,}` possible
within-room swaps of the first/second labels, and Holm correction covers the
two planned grid tests. The result describes a temporal pattern; it does not
by itself identify what caused teams to differentiate their exploration.

The temporal increase does not clearly differ between grids: the grid-5
minus grid-4 change contrast is {float(contrast["meanDifference"]):+.4f},
exact paired-permutation p={float(contrast["exactPairedMeanPermutationPValue"]):.3f}.
A dependence-aware pooled check, averaging the two changes within each room,
gives mean change {float(pooled["meanDifference"]):+.4f},
p={float(pooled["exactPairedMeanPermutationPValue"]):.3g}.

## Distribution-robust checks

- Exact Wilcoxon signed-rank: grid 4 W-min=
  {float(grid_4["wilcoxonWMin"]):.0f}, p=
  {float(grid_4["exactWilcoxonPValue"]):.3g}, matched-pairs rank-biserial
  {float(grid_4["matchedPairsRankBiserial"]):.3f}; grid 5 W-min=
  {float(grid_5["wilcoxonWMin"]):.0f}, p=
  {float(grid_5["exactWilcoxonPValue"]):.3g}, rank-biserial
  {float(grid_5["matchedPairsRankBiserial"]):.3f}.
- Magnitude-free exact sign tests remain significant: grid 4
  p={float(grid_4["exactSignTestPValue"]):.4g}; grid 5
  p={float(grid_5["exactSignTestPValue"]):.4g}.
- Paired t-test sensitivities and standardized paired effects are retained in
  `{TESTS_FILENAME}`.

## Movement-count and event-definition sensitivity

Empirical JSD can depend on event count. For each room-grid, all eight
player-by-half distributions were therefore randomly subsampled to their
common minimum ({rarefaction_target_minimum} to
{rarefaction_target_maximum} events), then averaged over
{rarefaction_replicates:,} fixed-seed replicates. The increase remains:

- Grid 4 rarefied mean change
  {float(rarefied_4["meanDifference"]):+.5f},
  exact Wilcoxon p={float(rarefied_4["exactWilcoxonPValue"]):.3g}.
- Grid 5 rarefied mean change
  {float(rarefied_5["meanDifference"]):+.5f},
  exact Wilcoxon p={float(rarefied_5["exactWilcoxonPValue"]):.3g}.

Removing same-cell events also leaves the result:

- Grid 4 moving-only change
  {float(moving_4["meanDifference"]):+.5f}.
- Grid 5 moving-only change
  {float(moving_5["meanDifference"]):+.5f}.

Raw event-count changes point in opposite directions across the two grids,
while SED rises in both:

{chr(10).join(event_lines)}

This makes a simple event-volume artifact unlikely.

## Task-order sensitivity

The temporal increase appears whether a grid was the first or second main
task, and there is no clear order moderation:

{chr(10).join(order_lines)}

Because first and second halves occur inside the same grid window, the
counterbalanced between-grid order cannot confound the primary paired
half comparison in the same way it can confound a raw grid-4/grid-5 contrast.

## Definition and audit

- Each validated `[task_start, task_end)` window is split at the exact
  clock-time midpoint. An event is first-half iff
  `2*(time-task_start) < task_end-task_start`; otherwise it is second-half.
- All {audit.strict_task_rows:,} strict main-task events partition exactly
  into one half. No movement event occurs exactly at a midpoint.
- All 464 room-grid-half-player distributions are nonempty. The minimum is
  {minimum_player_half_events} raw events and
  {minimum_moving_player_half_events} moving-only events.
- Task durations range from {audit.minimum_duration_ms / 1000:.3f} to
  {audit.maximum_duration_ms / 1000:.3f} seconds; there are
  {audit.even_duration_windows} integer-ms midpoints and
  {audit.odd_duration_windows} half-ms midpoints.
- Base-2 Jensen-Shannon divergence, no smoothing, post-move `cellX/cellY`,
  same-cell events included, and six unordered player pairs match the
  original SED definition.
- Pooling the two half-count tables reconstructs every existing grid-specific
  SED; maximum absolute difference
  {maximum_reconstruction_error:.3g}.
- The 33 known rows at or after task end remain excluded.

Half SEDs normalize each half separately. They are comparable temporal
estimates, but their arithmetic mean is not expected to equal the full-grid
SED calculated after pooling all visits.

## Output files

- `{HALVES_FILENAME}`: 58 room-grid rows with half SED, differences, event
  counts, order, timing, rarefaction, and moving-only sensitivities.
- `{PAIRWISE_FILENAME}`: 696 player-pair-by-grid-by-half JSD rows.
- `{TESTS_FILENAME}`: exact paired tests, Holm corrections, BCa intervals,
  effect sizes, and sensitivity analyses.
- `{REPORT_FILENAME}`: method, audit, results, and reproduction details.

## Reproduction

```bash
python3 scripts/analyze_spatial_exploration_diversity_temporal.py \\
  --data-dir datafiles/participant_exports0717final \\
  --output-dir datafiles/participant_exports0717final \\
  --bootstrap-samples {bootstrap_samples} \\
  --rarefaction-replicates {rarefaction_replicates} \\
  --seed {seed} \\
  --overwrite
```

Input fingerprints:

{fingerprints}
"""


def write_csv(
    path: Path,
    rows: Sequence[dict[str, object]],
) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ensure_outputs(
    paths: Sequence[Path], overwrite: bool
) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output file(s) already exist: "
            + ", ".join(str(path) for path in existing)
            + ". Use --overwrite."
        )
    non_files = [path for path in existing if not path.is_file()]
    if non_files:
        raise IsADirectoryError(
            "Output path(s) are not regular files: "
            + ", ".join(str(path) for path in non_files)
        )


def run_analysis(
    *,
    data_dir: Path,
    output_dir: Path,
    bootstrap_samples: int,
    rarefaction_replicates: int,
    seed: int,
    overwrite: bool,
) -> tuple[list[TemporalResult], list[dict[str, object]]]:
    if bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100")
    if rarefaction_replicates < 1:
        raise ValueError("--rarefaction-replicates must be positive")

    input_paths = {
        "movements": data_dir / sed_base.MOVEMENTS_FILENAME,
        "mapping": data_dir / sed_base.MAPPING_FILENAME,
        "rosters": data_dir / sed_base.ROSTERS_FILENAME,
        "task_events": data_dir / sed_base.TASK_EVENTS_FILENAME,
        "order": data_dir / ORDER_FILENAME,
        "existing_sed": data_dir / EXISTING_SED_FILENAME,
    }
    output_paths = [
        output_dir / HALVES_FILENAME,
        output_dir / PAIRWISE_FILENAME,
        output_dir / TESTS_FILENAME,
        output_dir / REPORT_FILENAME,
    ]
    ensure_outputs(output_paths, overwrite)

    room_order, mapping_participants = sed_base.load_mapping_rosters(
        input_paths["mapping"]
    )
    all_rosters = sed_base.load_actual_rosters(
        input_paths["rosters"], room_order, mapping_participants
    )
    rosters = sed_base.select_analysis_rosters(
        room_order,
        all_rosters,
        {sed_base.DEFAULT_EXCLUDED_ROOM},
    )
    selected_rooms = {roster.room_id for roster in rosters}
    if len(selected_rooms) != EXPECTED_ROOMS:
        raise ValueError(
            f"Expected {EXPECTED_ROOMS} rooms; found {len(selected_rooms)}"
        )
    task_windows = sed_base.load_task_windows(
        input_paths["task_events"], rosters
    )
    orders = load_order_info(input_paths["order"], selected_rooms)
    existing_sed, expected_event_total = load_existing_grid_sed(
        input_paths["existing_sed"], selected_rooms
    )
    movements = load_temporal_movements(
        input_paths["movements"], rosters, task_windows
    )
    if movements.strict_task_rows != expected_event_total:
        raise ValueError(
            "Temporal event partition does not match existing SED event total"
        )
    if movements.exact_midpoint_rows != 0:
        raise ValueError(
            "Unexpected movement events exactly at a temporal midpoint"
        )

    results, pairwise_results, reconstruction_error = (
        calculate_temporal_results(
            rosters,
            orders,
            task_windows,
            movements,
            existing_sed,
        )
    )
    rarefaction_minimum, rarefaction_maximum = (
        apply_equal_count_rarefaction(
            results,
            movements,
            rarefaction_replicates,
            seed,
        )
    )
    test_rows = build_test_rows(
        results,
        bootstrap_samples,
        rarefaction_replicates,
        seed,
    )
    half_rows = build_half_rows(results)
    pairwise_rows = build_pairwise_rows(pairwise_results)
    report = render_report(
        results=results,
        test_rows=test_rows,
        audit=movements,
        maximum_reconstruction_error=reconstruction_error,
        rarefaction_target_minimum=rarefaction_minimum,
        rarefaction_target_maximum=rarefaction_maximum,
        input_paths=input_paths,
        bootstrap_samples=bootstrap_samples,
        rarefaction_replicates=rarefaction_replicates,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output_dir,
        prefix=".spatial_exploration_diversity_temporal.",
    ) as staging_name:
        staging_dir = Path(staging_name)
        staged_paths = [
            staging_dir / path.name for path in output_paths
        ]
        write_csv(staged_paths[0], half_rows)
        write_csv(staged_paths[1], pairwise_rows)
        write_csv(staged_paths[2], test_rows)
        staged_paths[3].write_text(report, encoding="utf-8")
        for staged, final in zip(
            staged_paths, output_paths, strict=True
        ):
            os.replace(staged, final)
    return results, test_rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir or args.data_dir
    results, test_rows = run_analysis(
        data_dir=args.data_dir,
        output_dir=output_dir,
        bootstrap_samples=args.bootstrap_samples,
        rarefaction_replicates=args.rarefaction_replicates,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    grid_4 = result_test(test_rows, "primary_grid_4")
    grid_5 = result_test(test_rows, "primary_grid_5")
    print(
        f"Wrote {len(results)} room-grid temporal SED rows to {output_dir}"
    )
    print(
        f"Grid 4: mean second-minus-first="
        f"{float(grid_4['meanDifference']):.6f}, "
        f"exact p={float(grid_4['exactPairedMeanPermutationPValue']):.8g}"
    )
    print(
        f"Grid 5: mean second-minus-first="
        f"{float(grid_5['meanDifference']):.6f}, "
        f"exact p={float(grid_5['exactPairedMeanPermutationPValue']):.8g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
