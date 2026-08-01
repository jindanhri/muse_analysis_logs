#!/usr/bin/env python3
"""Relate room Spatial Exploration Diversity (SED) to performance by grid.

The two primary analyses match each grid-specific SED to the score earned on
that grid. Spearman rank correlation is used because the score distributions
contain ties and no linear relationship is assumed. Inference uses room-level
permutation tests and room bootstrap confidence intervals.

Usage:
    python3 scripts/analyze_spatial_exploration_diversity_performance.py \
        --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import stats


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0717final")

SED_FILENAME = "spatial_exploration_diversity.csv"
SCORES_FILENAME = "game_scores_main.csv"
ORDER_FILENAME = "grid_order_summary.csv"
TASK_EVENTS_FILENAME = "task_events.csv"

BY_GRID_FILENAME = "spatial_exploration_diversity_performance_by_grid.csv"
CORRELATIONS_FILENAME = (
    "spatial_exploration_diversity_performance_correlations.csv"
)
REPORT_FILENAME = "spatial_exploration_diversity_performance_report.md"

MAIN_GRIDS = (4, 5)
EXPECTED_ROOMS = 29
DEFAULT_PERMUTATIONS = 99_999
DEFAULT_BOOTSTRAP_SAMPLES = 20_000
DEFAULT_SEED = 20_260_723


@dataclass(frozen=True)
class SedRecord:
    room_id: str
    whole_session_sed: float
    grid_4_sed: float
    grid_5_sed: float

    def grid_sed(self, grid: int) -> float:
        if grid == 4:
            return self.grid_4_sed
        if grid == 5:
            return self.grid_5_sed
        raise ValueError(f"Unsupported grid: {grid}")


@dataclass(frozen=True)
class ScoreRecord:
    room_id: str
    grid: int
    timestamp_ms: int
    duration_ms: int
    score: float


@dataclass(frozen=True)
class OrderRecord:
    room_id: str
    grid_order: str
    grid_sequence: tuple[int, ...]

    def main_task_position(self, grid: int) -> int:
        main_sequence = tuple(
            candidate for candidate in self.grid_sequence
            if candidate in MAIN_GRIDS
        )
        return main_sequence.index(grid) + 1


@dataclass(frozen=True)
class AnalysisResult:
    analysis_id: str
    analysis_role: str
    x_measure: str
    y_measure: str
    n_rooms: int
    n_observations: int
    rank_method: str
    rank_correlation: float
    asymptotic_p_value: float | None
    permutation_p_value: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    valid_bootstrap_samples: int
    pearson_r: float | None
    pearson_p_value: float | None
    leave_one_room_out_min: float
    leave_one_room_out_max: float
    holm_adjusted_permutation_p_value: float | None
    notes: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze associations between room Spatial Exploration Diversity "
            "and grid-specific team performance scores."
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
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help=(
            "Monte Carlo permutations per analysis. "
            f"Defaults to {DEFAULT_PERMUTATIONS:,}."
        ),
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=(
            "Room bootstrap samples per analysis. "
            f"Defaults to {DEFAULT_BOOTSTRAP_SAMPLES:,}."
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
        help="Replace existing analysis outputs.",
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


def parse_float(value: object, label: str) -> float:
    raw_value = clean_cell(value)
    try:
        number = float(raw_value)
    except ValueError as error:
        raise ValueError(
            f"{label} must be numeric; found {raw_value!r}"
        ) from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite; found {raw_value!r}")
    return number


def load_sed_records(path: Path) -> dict[str, SedRecord]:
    fieldnames, rows = read_csv_rows(path)
    required = [
        "roomId",
        "spatialExplorationDiversity",
        "grid4SpatialExplorationDiversity",
        "grid5SpatialExplorationDiversity",
        "participantCount",
        "pairCount",
        "includedGridIds",
        "taskWindowConvention",
        "jsdLogBase",
    ]
    require_fields(fieldnames, required, path)

    records: dict[str, SedRecord] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{path} row {row_number} has a blank roomId")
        if room_id in records:
            raise ValueError(f"{path} repeats roomId {room_id!r}")
        if parse_int(
            row.get("participantCount"),
            f"{path} row {row_number} participantCount",
        ) != 4:
            raise ValueError(f"{path} room {room_id!r} does not have 4 players")
        if parse_int(
            row.get("pairCount"), f"{path} row {row_number} pairCount"
        ) != 6:
            raise ValueError(f"{path} room {room_id!r} does not have 6 pairs")
        if clean_cell(row.get("includedGridIds")) != "4|5":
            raise ValueError(
                f"{path} room {room_id!r} does not include grids 4 and 5"
            )
        if clean_cell(row.get("taskWindowConvention")) != (
            "[task_start,task_end)"
        ):
            raise ValueError(
                f"{path} room {room_id!r} has an unexpected task window"
            )
        if clean_cell(row.get("jsdLogBase")) != "2":
            raise ValueError(
                f"{path} room {room_id!r} does not use base-2 JSD"
            )

        values = [
            parse_float(
                row.get("spatialExplorationDiversity"),
                f"{path} row {row_number} whole-session SED",
            ),
            parse_float(
                row.get("grid4SpatialExplorationDiversity"),
                f"{path} row {row_number} grid-4 SED",
            ),
            parse_float(
                row.get("grid5SpatialExplorationDiversity"),
                f"{path} row {row_number} grid-5 SED",
            ),
        ]
        if any(value < 0.0 or value > 1.0 for value in values):
            raise ValueError(
                f"{path} room {room_id!r} has SED outside [0, 1]"
            )
        records[room_id] = SedRecord(room_id, *values)

    if len(records) != EXPECTED_ROOMS:
        raise ValueError(
            f"Expected {EXPECTED_ROOMS} SED rooms; found {len(records)}"
        )
    return records


def load_score_records(
    path: Path, room_ids: set[str]
) -> dict[tuple[str, int], ScoreRecord]:
    fieldnames, rows = read_csv_rows(path)
    require_fields(
        fieldnames,
        ["roomId", "grid", "timestamp", "duration", "score"],
        path,
    )
    records: dict[tuple[str, int], ScoreRecord] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in room_ids:
            continue
        grid = parse_int(row.get("grid"), f"{path} row {row_number} grid")
        if grid not in MAIN_GRIDS:
            continue
        key = (room_id, grid)
        if key in records:
            raise ValueError(
                f"{path} has duplicate score rows for {room_id}, grid {grid}"
            )
        record = ScoreRecord(
            room_id=room_id,
            grid=grid,
            timestamp_ms=parse_int(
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
            raise ValueError(
                f"{path} has non-positive duration for {room_id}, grid {grid}"
            )
        records[key] = record

    expected = {
        (room_id, grid) for room_id in room_ids for grid in MAIN_GRIDS
    }
    if set(records) != expected:
        missing = sorted(expected.difference(records))
        extra = sorted(set(records).difference(expected))
        raise ValueError(
            f"Score coverage mismatch; missing={missing}, extra={extra}"
        )
    return records


def load_order_records(
    path: Path, room_ids: set[str]
) -> dict[str, OrderRecord]:
    fieldnames, rows = read_csv_rows(path)
    require_fields(
        fieldnames, ["roomId", "gridCount", "gridSequence", "gridOrder"], path
    )
    records: dict[str, OrderRecord] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in room_ids:
            continue
        if room_id in records:
            raise ValueError(f"{path} repeats roomId {room_id!r}")
        grid_count = parse_int(
            row.get("gridCount"), f"{path} row {row_number} gridCount"
        )
        try:
            sequence = tuple(
                int(value.strip())
                for value in clean_cell(row.get("gridSequence")).split(",")
            )
        except ValueError as error:
            raise ValueError(
                f"{path} row {row_number} has an invalid gridSequence"
            ) from error
        if grid_count != len(sequence) or grid_count != 5:
            raise ValueError(
                f"{path} room {room_id!r} is not a complete 5-phase room"
            )
        if sequence not in {
            (6, 9, 4, 8, 5),
            (6, 9, 5, 8, 4),
        }:
            raise ValueError(
                f"{path} room {room_id!r} has unexpected sequence {sequence}"
            )
        records[room_id] = OrderRecord(
            room_id=room_id,
            grid_order=clean_cell(row.get("gridOrder")),
            grid_sequence=sequence,
        )
    if set(records) != room_ids:
        raise ValueError(
            "Grid-order coverage does not exactly match the SED rooms"
        )
    return records


def validate_task_events(
    path: Path,
    scores: dict[tuple[str, int], ScoreRecord],
) -> None:
    fieldnames, rows = read_csv_rows(path)
    require_fields(
        fieldnames, ["roomId", "timestamp", "grid", "action"], path
    )
    room_ids = {room_id for room_id, _ in scores}
    events: dict[tuple[str, int, str], int] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in room_ids:
            continue
        grid = parse_int(row.get("grid"), f"{path} row {row_number} grid")
        if grid not in MAIN_GRIDS:
            continue
        action = clean_cell(row.get("action"))
        if action not in {"task_start", "task_end"}:
            raise ValueError(
                f"{path} row {row_number} has unexpected action {action!r}"
            )
        key = (room_id, grid, action)
        if key in events:
            raise ValueError(f"{path} repeats event {key}")
        events[key] = parse_int(
            row.get("timestamp"), f"{path} row {row_number} timestamp"
        )

    expected = {
        (room_id, grid, action)
        for room_id, grid in scores
        for action in ("task_start", "task_end")
    }
    if set(events) != expected:
        raise ValueError("Task-event coverage does not match score coverage")

    for key, score in scores.items():
        room_id, grid = key
        start = events[(room_id, grid, "task_start")]
        end = events[(room_id, grid, "task_end")]
        if start >= end:
            raise ValueError(
                f"Non-positive task interval for {room_id}, grid {grid}"
            )
        if score.timestamp_ms != end:
            raise ValueError(
                f"Score timestamp does not equal task end for "
                f"{room_id}, grid {grid}"
            )
        duration_delta = score.duration_ms - (end - start)
        if duration_delta not in {0, 1}:
            raise ValueError(
                f"Score duration differs from task interval for "
                f"{room_id}, grid {grid}: {duration_delta} ms"
            )


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if x.size != y.size or x.size < 2:
        raise ValueError("Correlation vectors must have equal length >= 2")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = math.sqrt(
        float(np.dot(x_centered, x_centered))
        * float(np.dot(y_centered, y_centered))
    )
    if denominator == 0.0:
        return math.nan
    return float(np.dot(x_centered, y_centered) / denominator)


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_correlation(
        np.asarray(stats.rankdata(x, method="average"), dtype=float),
        np.asarray(stats.rankdata(y, method="average"), dtype=float),
    )


def pooled_within_grid_rank_correlation(
    x_by_room_grid: np.ndarray,
    y_by_room_grid: np.ndarray,
) -> float:
    if x_by_room_grid.shape != y_by_room_grid.shape:
        raise ValueError("Pooled matrices must have identical shape")
    if x_by_room_grid.ndim != 2 or x_by_room_grid.shape[1] != 2:
        raise ValueError("Pooled matrices must have shape (rooms, 2 grids)")
    x_ranks = np.column_stack(
        [
            stats.rankdata(x_by_room_grid[:, column], method="average")
            for column in range(2)
        ]
    )
    y_ranks = np.column_stack(
        [
            stats.rankdata(y_by_room_grid[:, column], method="average")
            for column in range(2)
        ]
    )
    return pearson_correlation(x_ranks.ravel(), y_ranks.ravel())


def residualize_binary_group(
    values: np.ndarray, group: np.ndarray
) -> np.ndarray:
    residuals = np.asarray(values, dtype=float).copy()
    for label in np.unique(group):
        indices = group == label
        residuals[indices] -= residuals[indices].mean()
    return residuals


def order_adjusted_spearman_correlation(
    x: np.ndarray,
    y: np.ndarray,
    order_group: np.ndarray,
) -> float:
    x_ranks = np.asarray(stats.rankdata(x, method="average"), dtype=float)
    y_ranks = np.asarray(stats.rankdata(y, method="average"), dtype=float)
    return pearson_correlation(
        residualize_binary_group(x_ranks, order_group),
        residualize_binary_group(y_ranks, order_group),
    )


def order_adjusted_pooled_rank_correlation(
    x_by_room_grid: np.ndarray,
    y_by_room_grid: np.ndarray,
    order_group: np.ndarray,
) -> float:
    """Pool grid ranks after removing a separate order effect in each grid."""

    x_residuals = []
    y_residuals = []
    for column in range(2):
        x_ranks = np.asarray(
            stats.rankdata(x_by_room_grid[:, column], method="average"),
            dtype=float,
        )
        y_ranks = np.asarray(
            stats.rankdata(y_by_room_grid[:, column], method="average"),
            dtype=float,
        )
        x_residuals.append(
            residualize_binary_group(x_ranks, order_group)
        )
        y_residuals.append(
            residualize_binary_group(y_ranks, order_group)
        )
    return pearson_correlation(
        np.column_stack(x_residuals).ravel(),
        np.column_stack(y_residuals).ravel(),
    )


def permutation_p_value(
    x: np.ndarray,
    y: np.ndarray,
    observed: float,
    permutations: int,
    rng: np.random.Generator,
) -> float:
    x_ranks = np.asarray(stats.rankdata(x, method="average"), dtype=float)
    y_ranks = np.asarray(stats.rankdata(y, method="average"), dtype=float)
    extreme = 0
    threshold = abs(observed) - 1e-15
    for _ in range(permutations):
        permuted = pearson_correlation(x_ranks, y_ranks[rng.permutation(y.size)])
        if abs(permuted) >= threshold:
            extreme += 1
    return (extreme + 1.0) / (permutations + 1.0)


def within_order_permutation_p_value(
    x: np.ndarray,
    y: np.ndarray,
    order_group: np.ndarray,
    observed: float,
    permutations: int,
    rng: np.random.Generator,
) -> float:
    x_ranks = np.asarray(stats.rankdata(x, method="average"), dtype=float)
    y_ranks = np.asarray(stats.rankdata(y, method="average"), dtype=float)
    group_indices = [
        np.flatnonzero(order_group == group)
        for group in np.unique(order_group)
    ]
    extreme = 0
    threshold = abs(observed) - 1e-15
    for _ in range(permutations):
        permuted_y = y_ranks.copy()
        for indices in group_indices:
            permuted_y[indices] = y_ranks[rng.permutation(indices)]
        permuted = pearson_correlation(
            residualize_binary_group(x_ranks, order_group),
            residualize_binary_group(permuted_y, order_group),
        )
        if abs(permuted) >= threshold:
            extreme += 1
    return (extreme + 1.0) / (permutations + 1.0)


def pooled_room_profile_permutation_p_value(
    x_by_room_grid: np.ndarray,
    y_by_room_grid: np.ndarray,
    observed: float,
    permutations: int,
    rng: np.random.Generator,
) -> float:
    x_ranks = np.column_stack(
        [
            stats.rankdata(x_by_room_grid[:, column], method="average")
            for column in range(2)
        ]
    )
    y_ranks = np.column_stack(
        [
            stats.rankdata(y_by_room_grid[:, column], method="average")
            for column in range(2)
        ]
    )
    extreme = 0
    threshold = abs(observed) - 1e-15
    for _ in range(permutations):
        permuted = pearson_correlation(
            x_ranks.ravel(),
            y_ranks[rng.permutation(y_ranks.shape[0]), :].ravel(),
        )
        if abs(permuted) >= threshold:
            extreme += 1
    return (extreme + 1.0) / (permutations + 1.0)


def pooled_within_order_permutation_p_value(
    x_by_room_grid: np.ndarray,
    y_by_room_grid: np.ndarray,
    order_group: np.ndarray,
    observed: float,
    permutations: int,
    rng: np.random.Generator,
) -> float:
    x_ranks = np.column_stack(
        [
            stats.rankdata(x_by_room_grid[:, column], method="average")
            for column in range(2)
        ]
    )
    y_ranks = np.column_stack(
        [
            stats.rankdata(y_by_room_grid[:, column], method="average")
            for column in range(2)
        ]
    )
    x_residuals = np.column_stack(
        [
            residualize_binary_group(x_ranks[:, column], order_group)
            for column in range(2)
        ]
    )
    group_indices = [
        np.flatnonzero(order_group == group)
        for group in np.unique(order_group)
    ]
    extreme = 0
    threshold = abs(observed) - 1e-15
    for _ in range(permutations):
        permuted_y = y_ranks.copy()
        for indices in group_indices:
            permuted_y[indices, :] = y_ranks[
                rng.permutation(indices), :
            ]
        y_residuals = np.column_stack(
            [
                residualize_binary_group(
                    permuted_y[:, column], order_group
                )
                for column in range(2)
            ]
        )
        permuted = pearson_correlation(
            x_residuals.ravel(), y_residuals.ravel()
        )
        if abs(permuted) >= threshold:
            extreme += 1
    return (extreme + 1.0) / (permutations + 1.0)


def bca_interval(
    observed: float,
    bootstrap_estimates: Sequence[float],
    jackknife_estimates: Sequence[float],
) -> tuple[float, float]:
    bootstrap = np.asarray(bootstrap_estimates, dtype=float)
    jackknife = np.asarray(jackknife_estimates, dtype=float)
    if bootstrap.size == 0 or jackknife.size == 0:
        raise ValueError("BCa interval requires bootstrap and jackknife values")

    proportion_below = float(np.mean(bootstrap < observed))
    boundary = 0.5 / bootstrap.size
    proportion_below = min(
        max(proportion_below, boundary), 1.0 - boundary
    )
    bias_correction = float(stats.norm.ppf(proportion_below))

    jackknife_mean = float(jackknife.mean())
    differences = jackknife_mean - jackknife
    squared_sum = float(np.sum(differences**2))
    if squared_sum == 0.0:
        acceleration = 0.0
    else:
        acceleration = float(
            np.sum(differences**3)
            / (6.0 * squared_sum ** 1.5)
        )

    adjusted_probabilities = []
    for probability in (0.025, 0.975):
        normal_quantile = float(stats.norm.ppf(probability))
        numerator = bias_correction + normal_quantile
        denominator = 1.0 - acceleration * numerator
        if denominator == 0.0:
            adjusted = probability
        else:
            adjusted = float(
                stats.norm.cdf(
                    bias_correction
                    + numerator / denominator
                )
            )
        adjusted_probabilities.append(min(max(adjusted, 0.0), 1.0))
    low, high = np.quantile(bootstrap, adjusted_probabilities)
    return float(low), float(high)


def bootstrap_interval(
    x: np.ndarray,
    y: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float, int]:
    estimates: list[float] = []
    for _ in range(samples):
        indices = rng.integers(0, x.shape[0], size=x.shape[0])
        estimate = statistic(x[indices], y[indices])
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        raise ValueError("No finite room-bootstrap estimates")
    observed = statistic(x, y)
    jackknife = []
    for omitted in range(x.shape[0]):
        retained = np.arange(x.shape[0]) != omitted
        estimate = statistic(x[retained], y[retained])
        if math.isfinite(estimate):
            jackknife.append(estimate)
    low, high = bca_interval(observed, estimates, jackknife)
    return float(low), float(high), len(estimates)


def stratified_order_bootstrap_interval(
    x: np.ndarray,
    y: np.ndarray,
    order_group: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float, int]:
    group_indices = [
        np.flatnonzero(order_group == group)
        for group in np.unique(order_group)
    ]
    estimates: list[float] = []
    for _ in range(samples):
        indices = np.concatenate(
            [
                rng.choice(group, size=group.size, replace=True)
                for group in group_indices
            ]
        )
        estimate = statistic(
            x[indices], y[indices], order_group[indices]
        )
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        raise ValueError("No finite stratified-bootstrap estimates")

    observed = statistic(x, y, order_group)
    jackknife = []
    for omitted in range(x.shape[0]):
        retained = np.arange(x.shape[0]) != omitted
        estimate = statistic(
            x[retained], y[retained], order_group[retained]
        )
        if math.isfinite(estimate):
            jackknife.append(estimate)
    low, high = bca_interval(observed, estimates, jackknife)
    return low, high, len(estimates)


def leave_one_out_range(
    x: np.ndarray,
    y: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[float, float]:
    estimates = []
    for omitted in range(x.shape[0]):
        retained = np.arange(x.shape[0]) != omitted
        estimate = statistic(x[retained], y[retained])
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        raise ValueError("No finite leave-one-room-out estimates")
    return min(estimates), max(estimates)


def order_adjusted_leave_one_out_range(
    x: np.ndarray,
    y: np.ndarray,
    order_group: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
) -> tuple[float, float]:
    estimates = []
    for omitted in range(x.shape[0]):
        retained = np.arange(x.shape[0]) != omitted
        estimate = statistic(
            x[retained], y[retained], order_group[retained]
        )
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        raise ValueError("No finite adjusted leave-one-out estimates")
    return min(estimates), max(estimates)


def analyze_vector_pair(
    *,
    analysis_id: str,
    analysis_role: str,
    x_measure: str,
    y_measure: str,
    x: np.ndarray,
    y: np.ndarray,
    permutations: int,
    bootstrap_samples: int,
    permutation_seed: int,
    bootstrap_seed: int,
    notes: str,
) -> AnalysisResult:
    observed = spearman_correlation(x, y)
    scipy_spearman = stats.spearmanr(x, y)
    if not math.isclose(
        observed, float(scipy_spearman.correlation), abs_tol=1e-12
    ):
        raise AssertionError("Independent Spearman implementations disagree")
    permutation_p = permutation_p_value(
        x,
        y,
        observed,
        permutations,
        np.random.default_rng(permutation_seed),
    )
    ci_low, ci_high, valid_bootstraps = bootstrap_interval(
        x,
        y,
        spearman_correlation,
        bootstrap_samples,
        np.random.default_rng(bootstrap_seed),
    )
    loo_low, loo_high = leave_one_out_range(x, y, spearman_correlation)
    pearson = stats.pearsonr(x, y)
    return AnalysisResult(
        analysis_id=analysis_id,
        analysis_role=analysis_role,
        x_measure=x_measure,
        y_measure=y_measure,
        n_rooms=x.shape[0],
        n_observations=x.shape[0],
        rank_method="Spearman (average ranks for ties)",
        rank_correlation=observed,
        asymptotic_p_value=float(scipy_spearman.pvalue),
        permutation_p_value=permutation_p,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        valid_bootstrap_samples=valid_bootstraps,
        pearson_r=float(pearson[0]),
        pearson_p_value=float(pearson[1]),
        leave_one_room_out_min=loo_low,
        leave_one_room_out_max=loo_high,
        holm_adjusted_permutation_p_value=None,
        notes=notes,
    )


def analyze_order_adjusted_pair(
    *,
    analysis_id: str,
    analysis_role: str,
    x_measure: str,
    y_measure: str,
    x: np.ndarray,
    y: np.ndarray,
    order_group: np.ndarray,
    permutations: int,
    bootstrap_samples: int,
    permutation_seed: int,
    bootstrap_seed: int,
    notes: str,
) -> AnalysisResult:
    observed = order_adjusted_spearman_correlation(
        x, y, order_group
    )
    permutation_p = within_order_permutation_p_value(
        x,
        y,
        order_group,
        observed,
        permutations,
        np.random.default_rng(permutation_seed),
    )
    ci_low, ci_high, valid_bootstraps = (
        stratified_order_bootstrap_interval(
            x,
            y,
            order_group,
            order_adjusted_spearman_correlation,
            bootstrap_samples,
            np.random.default_rng(bootstrap_seed),
        )
    )
    loo_low, loo_high = order_adjusted_leave_one_out_range(
        x, y, order_group, order_adjusted_spearman_correlation
    )
    return AnalysisResult(
        analysis_id=analysis_id,
        analysis_role=analysis_role,
        x_measure=x_measure,
        y_measure=y_measure,
        n_rooms=x.shape[0],
        n_observations=x.shape[0],
        rank_method=(
            "Partial Spearman: average ranks residualized on grid-order group"
        ),
        rank_correlation=observed,
        asymptotic_p_value=None,
        permutation_p_value=permutation_p,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        valid_bootstrap_samples=valid_bootstraps,
        pearson_r=None,
        pearson_p_value=None,
        leave_one_room_out_min=loo_low,
        leave_one_room_out_max=loo_high,
        holm_adjusted_permutation_p_value=None,
        notes=notes,
    )


def analyze_pooled_pair(
    x_by_room_grid: np.ndarray,
    y_by_room_grid: np.ndarray,
    *,
    permutations: int,
    bootstrap_samples: int,
    permutation_seed: int,
    bootstrap_seed: int,
) -> AnalysisResult:
    observed = pooled_within_grid_rank_correlation(
        x_by_room_grid, y_by_room_grid
    )
    permutation_p = pooled_room_profile_permutation_p_value(
        x_by_room_grid,
        y_by_room_grid,
        observed,
        permutations,
        np.random.default_rng(permutation_seed),
    )
    ci_low, ci_high, valid_bootstraps = bootstrap_interval(
        x_by_room_grid,
        y_by_room_grid,
        pooled_within_grid_rank_correlation,
        bootstrap_samples,
        np.random.default_rng(bootstrap_seed),
    )
    loo_low, loo_high = leave_one_out_range(
        x_by_room_grid,
        y_by_room_grid,
        pooled_within_grid_rank_correlation,
    )
    return AnalysisResult(
        analysis_id="pooled_matching_within_grid_ranks",
        analysis_role="secondary",
        x_measure="grid-specific SED, ranked separately within grid",
        y_measure="matching score, ranked separately within grid",
        n_rooms=x_by_room_grid.shape[0],
        n_observations=x_by_room_grid.size,
        rank_method="Pearson correlation of within-grid average ranks",
        rank_correlation=observed,
        asymptotic_p_value=None,
        permutation_p_value=permutation_p,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        valid_bootstrap_samples=valid_bootstraps,
        pearson_r=None,
        pearson_p_value=None,
        leave_one_room_out_min=loo_low,
        leave_one_room_out_max=loo_high,
        holm_adjusted_permutation_p_value=None,
        notes=(
            "Grid-specific ranks remove between-grid level differences. "
            "Inference permutes and bootstraps complete two-grid room profiles, "
            "preserving the paired observations within each room."
        ),
    )


def analyze_order_adjusted_pooled_pair(
    x_by_room_grid: np.ndarray,
    y_by_room_grid: np.ndarray,
    order_group: np.ndarray,
    *,
    permutations: int,
    bootstrap_samples: int,
    permutation_seed: int,
    bootstrap_seed: int,
) -> AnalysisResult:
    observed = order_adjusted_pooled_rank_correlation(
        x_by_room_grid, y_by_room_grid, order_group
    )
    permutation_p = pooled_within_order_permutation_p_value(
        x_by_room_grid,
        y_by_room_grid,
        order_group,
        observed,
        permutations,
        np.random.default_rng(permutation_seed),
    )
    ci_low, ci_high, valid_bootstraps = (
        stratified_order_bootstrap_interval(
            x_by_room_grid,
            y_by_room_grid,
            order_group,
            order_adjusted_pooled_rank_correlation,
            bootstrap_samples,
            np.random.default_rng(bootstrap_seed),
        )
    )
    loo_low, loo_high = order_adjusted_leave_one_out_range(
        x_by_room_grid,
        y_by_room_grid,
        order_group,
        order_adjusted_pooled_rank_correlation,
    )
    return AnalysisResult(
        analysis_id="pooled_order_adjusted_within_grid_ranks",
        analysis_role="order-adjusted sensitivity",
        x_measure=(
            "grid-specific SED ranks, residualized on order within grid"
        ),
        y_measure=(
            "matching score ranks, residualized on order within grid"
        ),
        n_rooms=x_by_room_grid.shape[0],
        n_observations=x_by_room_grid.size,
        rank_method=(
            "Within-grid rank correlation after separate order residualization"
        ),
        rank_correlation=observed,
        asymptotic_p_value=None,
        permutation_p_value=permutation_p,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        valid_bootstrap_samples=valid_bootstraps,
        pearson_r=None,
        pearson_p_value=None,
        leave_one_room_out_min=loo_low,
        leave_one_room_out_max=loo_high,
        holm_adjusted_permutation_p_value=None,
        notes=(
            "Ranks are residualized on counterbalanced order separately in "
            "each grid. Whole room profiles are permuted within order groups "
            "and rooms are bootstrap-resampled within those groups."
        ),
    )


def holm_adjust(
    results: Sequence[AnalysisResult],
) -> dict[str, float]:
    indexed = sorted(
        enumerate(results),
        key=lambda item: item[1].permutation_p_value,
    )
    adjusted: dict[str, float] = {}
    running_maximum = 0.0
    number = len(indexed)
    for rank, (_, result) in enumerate(indexed):
        candidate = min(
            1.0, (number - rank) * result.permutation_p_value
        )
        running_maximum = max(running_maximum, candidate)
        adjusted[result.analysis_id] = running_maximum
    return adjusted


def attach_holm_adjustments(
    results: Sequence[AnalysisResult],
    adjusted: dict[str, float],
) -> list[AnalysisResult]:
    return [
        AnalysisResult(
            **{
                **result.__dict__,
                "holm_adjusted_permutation_p_value": adjusted.get(
                    result.analysis_id,
                    result.holm_adjusted_permutation_p_value,
                ),
            }
        )
        for result in results
    ]


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.12f}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_writable_outputs(
    output_paths: Sequence[Path], overwrite: bool
) -> None:
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Output file(s) already exist: {joined}. Use --overwrite."
        )


def atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(
            descriptor, "w", encoding="utf-8", newline=""
        ) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output_file:
            output_file.write(content)
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def build_by_grid_rows(
    room_ids: Sequence[str],
    sed: dict[str, SedRecord],
    scores: dict[tuple[str, int], ScoreRecord],
    orders: dict[str, OrderRecord],
) -> list[dict[str, object]]:
    grid_sed_values = {
        grid: np.asarray(
            [sed[room_id].grid_sed(grid) for room_id in room_ids],
            dtype=float,
        )
        for grid in MAIN_GRIDS
    }
    grid_score_values = {
        grid: np.asarray(
            [scores[(room_id, grid)].score for room_id in room_ids],
            dtype=float,
        )
        for grid in MAIN_GRIDS
    }
    sed_ranks = {
        grid: stats.rankdata(grid_sed_values[grid], method="average")
        for grid in MAIN_GRIDS
    }
    score_ranks = {
        grid: stats.rankdata(grid_score_values[grid], method="average")
        for grid in MAIN_GRIDS
    }

    rows: list[dict[str, object]] = []
    for room_index, room_id in enumerate(room_ids):
        mean_score = float(
            np.mean(
                [scores[(room_id, grid)].score for grid in MAIN_GRIDS]
            )
        )
        order = orders[room_id]
        for grid in MAIN_GRIDS:
            score = scores[(room_id, grid)]
            rows.append(
                {
                    "roomId": room_id,
                    "grid": grid,
                    "gridOrder": order.grid_order,
                    "grid5First": int(order.main_task_position(5) == 1),
                    "gridSequence": "|".join(
                        str(item) for item in order.grid_sequence
                    ),
                    "mainTaskPosition": order.main_task_position(grid),
                    "gridSpatialExplorationDiversity": format_float(
                        sed[room_id].grid_sed(grid)
                    ),
                    "teamPerformanceScore": format_float(score.score),
                    "sedRankWithinGrid": format_float(
                        float(sed_ranks[grid][room_index])
                    ),
                    "scoreRankWithinGrid": format_float(
                        float(score_ranks[grid][room_index])
                    ),
                    "wholeSessionSpatialExplorationDiversity": format_float(
                        sed[room_id].whole_session_sed
                    ),
                    "meanGridPerformanceScore": format_float(mean_score),
                    "scoreTimestampMs": score.timestamp_ms,
                    "scoreDurationMs": score.duration_ms,
                }
            )
    return rows


def correlation_csv_rows(
    results: Sequence[AnalysisResult],
    permutations: int,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, object]]:
    return [
        {
            "analysisId": result.analysis_id,
            "analysisRole": result.analysis_role,
            "xMeasure": result.x_measure,
            "yMeasure": result.y_measure,
            "nRooms": result.n_rooms,
            "nObservations": result.n_observations,
            "rankMethod": result.rank_method,
            "rankCorrelation": format_float(result.rank_correlation),
            "asymptoticPValue": format_float(
                result.asymptotic_p_value
            ),
            "permutationPValue": format_float(
                result.permutation_p_value
            ),
            "bootstrap95CiLow": format_float(
                result.bootstrap_ci_low
            ),
            "bootstrap95CiHigh": format_float(
                result.bootstrap_ci_high
            ),
            "holmAdjustedPermutationPValue": format_float(
                result.holm_adjusted_permutation_p_value
            ),
            "pearsonR": format_float(result.pearson_r),
            "pearsonPValue": format_float(result.pearson_p_value),
            "leaveOneRoomOutMin": format_float(
                result.leave_one_room_out_min
            ),
            "leaveOneRoomOutMax": format_float(
                result.leave_one_room_out_max
            ),
            "permutations": permutations,
            "requestedBootstrapSamples": bootstrap_samples,
            "validBootstrapSamples": result.valid_bootstrap_samples,
            "randomSeed": seed,
            "notes": result.notes,
        }
        for result in results
    ]


def result_by_id(
    results: Sequence[AnalysisResult], analysis_id: str
) -> AnalysisResult:
    return next(
        result for result in results if result.analysis_id == analysis_id
    )


def render_report(
    *,
    results: Sequence[AnalysisResult],
    by_grid_rows: Sequence[dict[str, object]],
    input_paths: dict[str, Path],
    permutations: int,
    bootstrap_samples: int,
    seed: int,
) -> str:
    grid_4 = result_by_id(results, "matching_grid_4")
    grid_5 = result_by_id(results, "matching_grid_5")
    adjusted_grid_4 = result_by_id(results, "order_adjusted_grid_4")
    adjusted_grid_5 = result_by_id(results, "order_adjusted_grid_5")
    pooled = result_by_id(results, "pooled_matching_within_grid_ranks")
    adjusted_pooled = result_by_id(
        results, "pooled_order_adjusted_within_grid_ranks"
    )
    whole_mean = result_by_id(results, "whole_session_vs_mean_grid_score")
    change = result_by_id(results, "within_room_change_grid5_minus_grid4")
    adjusted_change = result_by_id(
        results, "within_room_change_order_adjusted"
    )

    score_by_grid = {
        grid: np.asarray(
            [
                float(row["teamPerformanceScore"])
                for row in by_grid_rows
                if int(row["grid"]) == grid
            ]
        )
        for grid in MAIN_GRIDS
    }
    sed_by_grid = {
        grid: np.asarray(
            [
                float(row["gridSpatialExplorationDiversity"])
                for row in by_grid_rows
                if int(row["grid"]) == grid
            ]
        )
        for grid in MAIN_GRIDS
    }
    position_summaries: dict[tuple[int, int], tuple[int, float, float]] = {}
    for grid in MAIN_GRIDS:
        for position in (1, 2):
            matching_rows = [
                row
                for row in by_grid_rows
                if int(row["grid"]) == grid
                and int(row["mainTaskPosition"]) == position
            ]
            position_summaries[(grid, position)] = (
                len(matching_rows),
                float(
                    np.mean(
                        [
                            float(
                                row[
                                    "gridSpatialExplorationDiversity"
                                ]
                            )
                            for row in matching_rows
                        ]
                    )
                ),
                float(
                    np.mean(
                        [
                            float(row["teamPerformanceScore"])
                            for row in matching_rows
                        ]
                    )
                ),
            )

    def result_line(label: str, result: AnalysisResult) -> str:
        adjusted = (
            ""
            if result.holm_adjusted_permutation_p_value is None
            else (
                f", Holm-adjusted permutation p="
                f"{result.holm_adjusted_permutation_p_value:.4f}"
            )
        )
        return (
            f"| {label} | {result.n_rooms} | "
            f"{result.rank_correlation:.3f} | "
            f"[{result.bootstrap_ci_low:.3f}, "
            f"{result.bootstrap_ci_high:.3f}] | "
            f"{result.permutation_p_value:.4f}{adjusted} |"
        )

    fingerprints = "\n".join(
        f"- `{path.name}` SHA-256: `{sha256_file(path)}`"
        for path in input_paths.values()
    )
    return f"""# Spatial Exploration Diversity and Team Performance

## Main result

The two planned by-grid comparisons used the SED calculated separately for
each layout and matched it to the score from the same grid. There is
**no detectable relationship on grid 4** (Spearman rho={grid_4.rank_correlation:.3f}),
while grid 5 has a **moderate positive association**
(rho={grid_5.rank_correlation:.3f}). Grid 5 is nominally supported by its
unadjusted permutation test (p={grid_5.permutation_p_value:.4f}), but the
evidence is not below 0.05 after Holm correction for testing both grids
(adjusted p={grid_5.holm_adjusted_permutation_p_value:.4f}). It should
therefore be treated as suggestive, not conclusive.

| Comparison | Rooms | Rank correlation | Room-bootstrap BCa 95% CI | Two-sided permutation inference |
|---|---:|---:|---:|---:|
{result_line("Grid 4 SED vs grid 4 score", grid_4)}
{result_line("Grid 5 SED vs grid 5 score", grid_5)}

Higher grid-5 SED means that teammates' cell-visit distributions were more
different from one another on that grid. The positive coefficient says that
rooms with higher grid-5 SED tended to have higher grid-5 scores; it does not
show that diverse exploration caused better performance.

The grid-5 sign is not driven by a single room: all 29 leave-one-room-out
estimates remain positive, ranging from {grid_5.leave_one_room_out_min:.3f}
to {grid_5.leave_one_room_out_max:.3f}. The confidence interval and adjusted
p-value nevertheless reflect substantial uncertainty with only 29 rooms.

## Task-order sensitivity

Task position affects both variables and is an important qualification.
Whichever main grid came second tended to have higher SED and a higher score:

| Grid | Played | Rooms | Mean SED | Mean score |
|---|---|---:|---:|---:|
| 4 | first | {position_summaries[(4, 1)][0]} | {position_summaries[(4, 1)][1]:.3f} | {position_summaries[(4, 1)][2]:.2f} |
| 4 | second | {position_summaries[(4, 2)][0]} | {position_summaries[(4, 2)][1]:.3f} | {position_summaries[(4, 2)][2]:.2f} |
| 5 | first | {position_summaries[(5, 1)][0]} | {position_summaries[(5, 1)][1]:.3f} | {position_summaries[(5, 1)][2]:.2f} |
| 5 | second | {position_summaries[(5, 2)][0]} | {position_summaries[(5, 2)][1]:.3f} | {position_summaries[(5, 2)][2]:.2f} |

After residualizing both sets of within-grid ranks on counterbalanced order
and permuting only within order groups:

| Comparison | Rooms | Partial rank correlation | Stratified BCa 95% CI | Permutation p / Holm p |
|---|---:|---:|---:|---:|
| Grid 4 | {adjusted_grid_4.n_rooms} | {adjusted_grid_4.rank_correlation:.3f} | [{adjusted_grid_4.bootstrap_ci_low:.3f}, {adjusted_grid_4.bootstrap_ci_high:.3f}] | {adjusted_grid_4.permutation_p_value:.4f} / {adjusted_grid_4.holm_adjusted_permutation_p_value:.4f} |
| Grid 5 | {adjusted_grid_5.n_rooms} | {adjusted_grid_5.rank_correlation:.3f} | [{adjusted_grid_5.bootstrap_ci_low:.3f}, {adjusted_grid_5.bootstrap_ci_high:.3f}] | {adjusted_grid_5.permutation_p_value:.4f} / {adjusted_grid_5.holm_adjusted_permutation_p_value:.4f} |

The grid-5 coefficient remains positive but is smaller and its uncertainty
increases. Thus the data do not establish a reliable SED-performance
relationship after accounting for order.

## Other secondary checks

- A pooled, grid-stratified rank association is
  {pooled.rank_correlation:.3f} (room-profile permutation
  p={pooled.permutation_p_value:.4f}, BCa 95% bootstrap CI
  [{pooled.bootstrap_ci_low:.3f}, {pooled.bootstrap_ci_high:.3f}]).
  SED and score were ranked separately within each grid, and each room's two
  rows stayed together during resampling. This avoids treating 58 rows as 58
  independent teams and avoids attributing between-layout level differences
  to SED.
- After additionally removing the order effect separately within each grid,
  the pooled association falls to
  {adjusted_pooled.rank_correlation:.3f} (restricted room-profile permutation
  p={adjusted_pooled.permutation_p_value:.4f}, BCa 95% CI
  [{adjusted_pooled.bootstrap_ci_low:.3f},
  {adjusted_pooled.bootstrap_ci_high:.3f}]).
- The original whole-session SED is not associated with the mean score across
  grids 4 and 5 (rho={whole_mean.rank_correlation:.3f}, permutation
  p={whole_mean.permutation_p_value:.4f}, BCa 95% CI
  [{whole_mean.bootstrap_ci_low:.3f}, {whole_mean.bootstrap_ci_high:.3f}]).
- The raw within-room change from grid 4 to grid 5 appears positively related
  to the corresponding score change
  (rho={change.rank_correlation:.3f}, permutation
  p={change.permutation_p_value:.4f}, BCa 95% CI
  [{change.bootstrap_ci_low:.3f}, {change.bootstrap_ci_high:.3f}]).
  It shrinks to rho={adjusted_change.rank_correlation:.3f} (restricted
  permutation p={adjusted_change.permutation_p_value:.4f}) after order
  adjustment. The strong raw change correlation is therefore order-confounded
  and should not be interpreted as confirmatory evidence.
- Ordinary Pearson correlations are included in the results CSV as a
  sensitivity analysis; Spearman is the primary statistic.

## Data audit

- Exact room-ID join: 29 SED rooms, all matched to one grid-4 and one grid-5
  score; no duplicates, missing scores, or unmatched analyzed rooms.
- Score rows agree with `task_events.csv`: score timestamps equal task ends,
  and recorded durations differ from the event interval by only 0 or 1 ms.
- All analyzed rooms have a complete five-phase sequence. Grid 5 was the first
  main task in 16 rooms and grid 4 was first in 13.
- Grid 4: mean SED {sed_by_grid[4].mean():.3f}; mean score
  {score_by_grid[4].mean():.2f}; {np.unique(score_by_grid[4]).size} unique
  scores.
- Grid 5: mean SED {sed_by_grid[5].mean():.3f}; mean score
  {score_by_grid[5].mean():.2f}; {np.unique(score_by_grid[5]).size} unique
  scores.

The grid layouts differ and both score variables contain ties. This is why
the main analysis is grid-specific, uses average ranks for ties, and reports
permutation rather than relying only on the large-sample Spearman p-value.

## Statistical details

- Primary family: two matching-grid Spearman tests; their permutation
  p-values receive Holm family-wise correction.
- Permutation tests: {permutations:,} random permutations plus the observed
  arrangement, two-sided, seed {seed}.
- Confidence intervals: BCa intervals from {bootstrap_samples:,} room-level
  bootstrap samples. Order-adjusted intervals resample within the two
  counterbalanced order groups. They quantify sampling uncertainty but are
  descriptive with N=29.
- The pooled check permutes whole two-grid room profiles and bootstraps rooms,
  preserving within-room dependence.
- Results are unadjusted for possible behavioral or team-composition
  confounders and should not be interpreted causally.

## Output files

- `{BY_GRID_FILENAME}`: the validated 58-row room-by-grid analytic table.
- `{CORRELATIONS_FILENAME}`: primary and secondary correlations, uncertainty,
  robustness ranges, and Pearson sensitivities.
- `{REPORT_FILENAME}`: interpretation and reproducibility notes.

## Reproduction

```bash
python3 scripts/analyze_spatial_exploration_diversity_performance.py \\
  --data-dir datafiles/participant_exports0717final \\
  --output-dir datafiles/participant_exports0717final \\
  --permutations {permutations} \\
  --bootstrap-samples {bootstrap_samples} \\
  --seed {seed} \\
  --overwrite
```

Input fingerprints:

{fingerprints}
"""


def run_analysis(
    *,
    data_dir: Path,
    output_dir: Path,
    permutations: int,
    bootstrap_samples: int,
    seed: int,
    overwrite: bool,
) -> tuple[list[dict[str, object]], list[AnalysisResult]]:
    if permutations < 1:
        raise ValueError("--permutations must be positive")
    if bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100")

    input_paths = {
        "sed": data_dir / SED_FILENAME,
        "scores": data_dir / SCORES_FILENAME,
        "order": data_dir / ORDER_FILENAME,
        "task_events": data_dir / TASK_EVENTS_FILENAME,
    }
    output_paths = [
        output_dir / BY_GRID_FILENAME,
        output_dir / CORRELATIONS_FILENAME,
        output_dir / REPORT_FILENAME,
    ]
    ensure_writable_outputs(output_paths, overwrite)

    sed = load_sed_records(input_paths["sed"])
    room_ids = sorted(sed)
    room_id_set = set(room_ids)
    scores = load_score_records(input_paths["scores"], room_id_set)
    orders = load_order_records(input_paths["order"], room_id_set)
    validate_task_events(input_paths["task_events"], scores)

    sed_matrix = np.column_stack(
        [
            np.asarray(
                [sed[room_id].grid_sed(grid) for room_id in room_ids],
                dtype=float,
            )
            for grid in MAIN_GRIDS
        ]
    )
    score_matrix = np.column_stack(
        [
            np.asarray(
                [scores[(room_id, grid)].score for room_id in room_ids],
                dtype=float,
            )
            for grid in MAIN_GRIDS
        ]
    )
    whole_sed = np.asarray(
        [sed[room_id].whole_session_sed for room_id in room_ids], dtype=float
    )
    order_group = np.asarray(
        [
            int(orders[room_id].main_task_position(5) == 1)
            for room_id in room_ids
        ],
        dtype=int,
    )
    if set(order_group) != {0, 1}:
        raise ValueError("Both counterbalanced grid-order groups are required")

    results: list[AnalysisResult] = []
    for offset, (grid, column) in enumerate(zip(MAIN_GRIDS, range(2))):
        results.append(
            analyze_vector_pair(
                analysis_id=f"matching_grid_{grid}",
                analysis_role="primary",
                x_measure=f"grid-{grid}-specific SED",
                y_measure=f"grid-{grid} team performance score",
                x=sed_matrix[:, column],
                y=score_matrix[:, column],
                permutations=permutations,
                bootstrap_samples=bootstrap_samples,
                permutation_seed=seed + 100 + offset,
                bootstrap_seed=seed + 200 + offset,
                notes=(
                    "Matching grid-specific SED and score; one observation "
                    "per room. Holm correction is over the two primary grids."
                ),
            )
        )

    primary_adjusted = holm_adjust(results)
    results = attach_holm_adjustments(results, primary_adjusted)

    order_results: list[AnalysisResult] = []
    for offset, (grid, column) in enumerate(zip(MAIN_GRIDS, range(2))):
        order_results.append(
            analyze_order_adjusted_pair(
                analysis_id=f"order_adjusted_grid_{grid}",
                analysis_role="order-adjusted sensitivity",
                x_measure=(
                    f"grid-{grid}-specific SED ranks adjusted for order"
                ),
                y_measure=(
                    f"grid-{grid} score ranks adjusted for order"
                ),
                x=sed_matrix[:, column],
                y=score_matrix[:, column],
                order_group=order_group,
                permutations=permutations,
                bootstrap_samples=bootstrap_samples,
                permutation_seed=seed + 110 + offset,
                bootstrap_seed=seed + 210 + offset,
                notes=(
                    "Partial Spearman controlling the counterbalanced "
                    "grid-order group. Permutations and bootstrap resampling "
                    "are restricted within order groups; Holm correction is "
                    "over the two order-adjusted grid sensitivities."
                ),
            )
        )
    order_results = attach_holm_adjustments(
        order_results, holm_adjust(order_results)
    )
    results.extend(order_results)

    results.append(
        analyze_pooled_pair(
            sed_matrix,
            score_matrix,
            permutations=permutations,
            bootstrap_samples=bootstrap_samples,
            permutation_seed=seed + 102,
            bootstrap_seed=seed + 202,
        )
    )
    results.append(
        analyze_order_adjusted_pooled_pair(
            sed_matrix,
            score_matrix,
            order_group,
            permutations=permutations,
            bootstrap_samples=bootstrap_samples,
            permutation_seed=seed + 112,
            bootstrap_seed=seed + 212,
        )
    )
    secondary_specs = [
        (
            "whole_session_vs_mean_grid_score",
            "secondary",
            "whole-session SED pooled over grids 4 and 5",
            "mean team performance score over grids 4 and 5",
            whole_sed,
            score_matrix.mean(axis=1),
            (
                "One observation per room. This keeps the original primary "
                "whole-session SED but does not estimate a by-grid effect."
            ),
        ),
        (
            "whole_session_vs_grid_4_score",
            "sensitivity",
            "whole-session SED pooled over grids 4 and 5",
            "grid-4 team performance score",
            whole_sed,
            score_matrix[:, 0],
            "One observation per room; non-matching whole-session sensitivity.",
        ),
        (
            "whole_session_vs_grid_5_score",
            "sensitivity",
            "whole-session SED pooled over grids 4 and 5",
            "grid-5 team performance score",
            whole_sed,
            score_matrix[:, 1],
            "One observation per room; non-matching whole-session sensitivity.",
        ),
        (
            "within_room_change_grid5_minus_grid4",
            "exploratory",
            "grid-5 SED minus grid-4 SED",
            "grid-5 score minus grid-4 score",
            sed_matrix[:, 1] - sed_matrix[:, 0],
            score_matrix[:, 1] - score_matrix[:, 0],
            (
                "Exploratory difference-score association. Grid identity and "
                "task order are not separable in this contrast."
            ),
        ),
    ]
    for offset, spec in enumerate(secondary_specs, start=3):
        (
            analysis_id,
            role,
            x_measure,
            y_measure,
            x_values,
            y_values,
            notes,
        ) = spec
        results.append(
            analyze_vector_pair(
                analysis_id=analysis_id,
                analysis_role=role,
                x_measure=x_measure,
                y_measure=y_measure,
                x=np.asarray(x_values, dtype=float),
                y=np.asarray(y_values, dtype=float),
                permutations=permutations,
                bootstrap_samples=bootstrap_samples,
                permutation_seed=seed + 100 + offset,
                bootstrap_seed=seed + 200 + offset,
                notes=notes,
            )
        )
    results.append(
        analyze_order_adjusted_pair(
            analysis_id="within_room_change_order_adjusted",
            analysis_role="order-adjusted exploratory",
            x_measure=(
                "grid-5 minus grid-4 SED ranks adjusted for grid order"
            ),
            y_measure=(
                "grid-5 minus grid-4 score ranks adjusted for grid order"
            ),
            x=sed_matrix[:, 1] - sed_matrix[:, 0],
            y=score_matrix[:, 1] - score_matrix[:, 0],
            order_group=order_group,
            permutations=permutations,
            bootstrap_samples=bootstrap_samples,
            permutation_seed=seed + 120,
            bootstrap_seed=seed + 220,
            notes=(
                "Exploratory difference-score sensitivity after removing "
                "the counterbalanced order group; no multiplicity adjustment."
            ),
        )
    )

    by_grid_rows = build_by_grid_rows(
        room_ids, sed, scores, orders
    )
    by_grid_fields = [
        "roomId",
        "grid",
        "gridOrder",
        "grid5First",
        "gridSequence",
        "mainTaskPosition",
        "gridSpatialExplorationDiversity",
        "teamPerformanceScore",
        "sedRankWithinGrid",
        "scoreRankWithinGrid",
        "wholeSessionSpatialExplorationDiversity",
        "meanGridPerformanceScore",
        "scoreTimestampMs",
        "scoreDurationMs",
    ]
    correlation_rows = correlation_csv_rows(
        results, permutations, bootstrap_samples, seed
    )
    correlation_fields = list(correlation_rows[0])

    report = render_report(
        results=results,
        by_grid_rows=by_grid_rows,
        input_paths=input_paths,
        permutations=permutations,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    atomic_write_csv(output_paths[0], by_grid_fields, by_grid_rows)
    atomic_write_csv(
        output_paths[1], correlation_fields, correlation_rows
    )
    atomic_write_text(output_paths[2], report)
    return by_grid_rows, results


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir or args.data_dir
    by_grid_rows, results = run_analysis(
        data_dir=args.data_dir,
        output_dir=output_dir,
        permutations=args.permutations,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    grid_4 = result_by_id(results, "matching_grid_4")
    grid_5 = result_by_id(results, "matching_grid_5")
    print(
        f"Wrote {len(by_grid_rows)} room-grid rows for "
        f"{len(by_grid_rows) // 2} rooms to {output_dir}"
    )
    print(
        f"Grid 4: Spearman rho={grid_4.rank_correlation:.6f}, "
        f"permutation p={grid_4.permutation_p_value:.6f}"
    )
    print(
        f"Grid 5: Spearman rho={grid_5.rank_correlation:.6f}, "
        f"permutation p={grid_5.permutation_p_value:.6f}, "
        f"Holm p={grid_5.holm_adjusted_permutation_p_value:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
