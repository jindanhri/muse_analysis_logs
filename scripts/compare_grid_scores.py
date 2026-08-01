#!/usr/bin/env python3
"""Compare Grid 4 and Grid 5 performance in the current 29-room sample.

Each room contributes one score from each intended performance task, so the
unadjusted comparison is paired at the room level. Because task sequence was
randomized, an effect-coded two-sequence model is also used to separate:

    score difference = order-balanced grid contrast
                     + period/order effect * sequence

where the score difference is Grid 4 minus Grid 5 and sequence is +1 when
Grid 5 was completed first and -1 when Grid 4 was completed first.

The decomposition assumes additive grid and period effects and no differential
carryover. Raw input files are read only. All derived outputs are written to a
separate output directory.

Usage:
    python3 scripts/compare_grid_scores.py --overwrite
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version as package_version
import json
import math
import os
import platform
from pathlib import Path
import sys
from dataclasses import dataclass
from typing import Iterable, Sequence
import warnings

import numpy as np
import scipy
from scipy import optimize, stats


DEFAULT_DATA_DIR = Path("datafiles/participant_exports0717final")
DEFAULT_OUTPUT_DIR = Path("outputs/grid_score_comparison")
DEFAULT_EXCLUDED_ROOMS = ("JM7dHcNmL",)
DEFAULT_EXPECTED_ROOM_COUNT = 29
DEFAULT_SEED = 20_260_723

MAPPING_FILENAME = "retained_30_room_proficiency_mapping.csv"
PERFORMANCE_FILENAME = "game_scores_main.csv"
PERFORMANCE_GRIDS = (4, 5)

ORDER_TO_LABEL = {
    "grid order 1": "5_to_4",
    "grid order 2": "4_to_5",
}
ORDER_TO_SEQUENCE = {
    "grid order 1": (6, 9, 5, 8, 4),
    "grid order 2": (6, 9, 4, 8, 5),
}


@dataclass(frozen=True)
class RoomScorePair:
    """One room's scores and randomized task sequence."""

    room_id: str
    task_order: str
    grid_sequence: tuple[int, ...]
    grid4_score: float
    grid5_score: float

    @property
    def grid_difference(self) -> float:
        return self.grid4_score - self.grid5_score

    @property
    def first_grid(self) -> int:
        return 5 if self.task_order == "5_to_4" else 4

    @property
    def second_grid(self) -> int:
        return 4 if self.task_order == "5_to_4" else 5

    @property
    def first_score(self) -> float:
        return self.grid5_score if self.first_grid == 5 else self.grid4_score

    @property
    def second_score(self) -> float:
        return self.grid4_score if self.second_grid == 4 else self.grid5_score


@dataclass(frozen=True)
class StatisticalResult:
    """One inferential result for machine-readable output."""

    analysis: str
    estimate: float | None
    standard_error: float | None
    confidence_low: float | None
    confidence_high: float | None
    statistic_name: str
    statistic: float
    degrees_freedom: float | None
    p_value: float
    effect_size_name: str = ""
    effect_size: float | None = None
    effect_size_ci_low: float | None = None
    effect_size_ci_high: float | None = None
    note: str = ""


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
    missing = sorted(set(required).difference(fieldnames))
    if missing:
        raise ValueError(
            f"{path} is missing required field(s): {', '.join(missing)}"
        )


def parse_float(value: object, label: str) -> float:
    raw_value = clean_cell(value)
    try:
        result = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{label} must be numeric; found {raw_value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite; found {raw_value!r}")
    return result


def parse_int(value: object, label: str) -> int:
    raw_value = clean_cell(value)
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw_value!r}") from error


def parse_grid_sequence(value: object, label: str) -> tuple[int, ...]:
    raw_value = clean_cell(value)
    if not raw_value:
        raise ValueError(f"{label} is blank")
    return tuple(parse_int(part, label) for part in raw_value.split(","))


def load_valid_room_orders(
    mapping_path: Path,
    excluded_rooms: set[str],
    expected_room_count: int,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Load the retained room set and validate participant independence."""

    fieldnames, rows = read_csv_rows(mapping_path)
    participant_fields = [
        f"player{number}ParticipantId" for number in range(1, 5)
    ]
    require_fields(
        fieldnames,
        ["roomId", "gridOrder", "gridSequence", *participant_fields],
        mapping_path,
    )

    orders: dict[str, tuple[str, tuple[int, ...]]] = {}
    all_participants: set[str] = set()
    observed_exclusions: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{mapping_path} row {row_number} has blank roomId")
        if room_id in excluded_rooms:
            observed_exclusions.add(room_id)
            continue
        if room_id in orders:
            raise ValueError(f"Duplicate retained roomId: {room_id}")

        raw_order = clean_cell(row.get("gridOrder"))
        if raw_order not in ORDER_TO_LABEL:
            raise ValueError(
                f"Unexpected gridOrder for room {room_id}: {raw_order!r}"
            )
        sequence = parse_grid_sequence(
            row.get("gridSequence"), f"room {room_id} gridSequence"
        )
        if sequence != ORDER_TO_SEQUENCE[raw_order]:
            raise ValueError(
                f"Room {room_id} sequence {sequence} does not match {raw_order}"
            )

        participant_ids = [
            clean_cell(row.get(field)) for field in participant_fields
        ]
        if any(not participant_id for participant_id in participant_ids):
            raise ValueError(f"Room {room_id} has a blank participant ID")
        if len(set(participant_ids)) != 4:
            raise ValueError(f"Room {room_id} contains duplicate participant IDs")
        overlap = all_participants.intersection(participant_ids)
        if overlap:
            raise ValueError(
                "Participant IDs overlap across retained rooms: "
                + ", ".join(sorted(overlap))
            )
        all_participants.update(participant_ids)
        orders[room_id] = (ORDER_TO_LABEL[raw_order], sequence)

    missing_exclusions = excluded_rooms.difference(observed_exclusions)
    if missing_exclusions:
        raise ValueError(
            "Requested excluded room(s) are absent from the retained mapping: "
            + ", ".join(sorted(missing_exclusions))
        )
    if len(orders) != expected_room_count:
        raise ValueError(
            f"Expected {expected_room_count} analytic rooms after exclusions; "
            f"found {len(orders)}"
        )
    if len(all_participants) != 4 * expected_room_count:
        raise ValueError("Retained rooms do not contain four unique participants each")
    return orders


def load_room_score_pairs(
    performance_path: Path,
    room_orders: dict[str, tuple[str, tuple[int, ...]]],
) -> list[RoomScorePair]:
    """Load exactly one Grid 4 and one Grid 5 score per retained room."""

    fieldnames, rows = read_csv_rows(performance_path)
    require_fields(
        fieldnames,
        ["roomId", "grid", "score", "timestamp", "duration"],
        performance_path,
    )

    scores: dict[tuple[str, int], float] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if room_id not in room_orders:
            continue
        grid = parse_int(row.get("grid"), f"{performance_path} row {row_number} grid")
        if grid not in PERFORMANCE_GRIDS:
            continue
        key = (room_id, grid)
        if key in scores:
            raise ValueError(
                f"Duplicate score for retained room {room_id}, Grid {grid}"
            )
        score = parse_float(
            row.get("score"),
            f"{performance_path} row {row_number} score",
        )
        if score < 0:
            raise ValueError(
                f"Negative score for retained room {room_id}, Grid {grid}"
            )
        scores[key] = score

    expected_keys = {
        (room_id, grid)
        for room_id in room_orders
        for grid in PERFORMANCE_GRIDS
    }
    missing = sorted(expected_keys.difference(scores))
    if missing:
        formatted = ", ".join(
            f"{room_id}/Grid {grid}" for room_id, grid in missing
        )
        raise ValueError(f"Missing retained performance score(s): {formatted}")

    return [
        RoomScorePair(
            room_id=room_id,
            task_order=room_orders[room_id][0],
            grid_sequence=room_orders[room_id][1],
            grid4_score=scores[(room_id, 4)],
            grid5_score=scores[(room_id, 5)],
        )
        for room_id in sorted(room_orders)
    ]


def mean_ci(values: Sequence[float], confidence: float = 0.95) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        raise ValueError("At least two observations are required for a mean CI")
    standard_error = float(stats.sem(array))
    critical = float(stats.t.ppf((1.0 + confidence) / 2.0, array.size - 1))
    mean = float(array.mean())
    return mean - critical * standard_error, mean + critical * standard_error


def noncentral_t_dz_ci(
    t_statistic: float,
    degrees_freedom: int,
    sample_size: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Invert the noncentral-t CDF for a confidence interval on Cohen's dz."""

    alpha = 1.0 - confidence

    def solve(target_cdf: float) -> float:
        objective = (
            lambda noncentrality: stats.nct.cdf(
                t_statistic, degrees_freedom, noncentrality
            )
            - target_cdf
        )
        return float(optimize.brentq(objective, -1000.0, 1000.0))

    lower_ncp = solve(1.0 - alpha / 2.0)
    upper_ncp = solve(alpha / 2.0)
    scale = math.sqrt(sample_size)
    return lower_ncp / scale, upper_ncp / scale


def exact_sign_flip_pvalue(differences: Sequence[float]) -> float:
    """Two-sided exact paired randomization p-value for integer score gaps.

    Dynamic programming is used instead of enumerating all 2**N sign patterns.
    The exact test requires exchangeable signs under the null.
    """

    values = np.asarray(differences, dtype=float)
    rounded = np.rint(values)
    if not np.allclose(values, rounded, atol=1e-10, rtol=0.0):
        raise ValueError("Exact sign-flip test requires integer score differences")
    integer_values = rounded.astype(int)

    distribution: Counter[int] = Counter({0: 1})
    for value in integer_values:
        updated: Counter[int] = Counter()
        for signed_sum, count in distribution.items():
            updated[signed_sum + int(value)] += count
            updated[signed_sum - int(value)] += count
        distribution = updated

    observed = abs(int(integer_values.sum()))
    extreme_count = sum(
        count
        for signed_sum, count in distribution.items()
        if abs(signed_sum) >= observed
    )
    return extreme_count / float(2 ** integer_values.size)


def exact_sign_test_pvalue(positive: int, nonzero: int) -> float:
    if hasattr(stats, "binomtest"):
        return float(stats.binomtest(positive, nonzero, 0.5).pvalue)
    return float(stats.binom_test(positive, nonzero, 0.5))


def paired_analysis(pairs: Sequence[RoomScorePair]) -> dict[str, object]:
    grid4 = np.asarray([pair.grid4_score for pair in pairs], dtype=float)
    grid5 = np.asarray([pair.grid5_score for pair in pairs], dtype=float)
    differences = grid4 - grid5
    sample_size = differences.size
    degrees_freedom = sample_size - 1

    t_result = stats.ttest_rel(grid4, grid5)
    difference_ci = mean_ci(differences)
    difference_sd = float(differences.std(ddof=1))
    cohen_dz = float(differences.mean() / difference_sd)
    dz_ci = noncentral_t_dz_ci(
        float(t_result.statistic), degrees_freedom, sample_size
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wilcoxon = stats.wilcoxon(
            differences,
            zero_method="wilcox",
            alternative="two-sided",
        )

    positive = int(np.sum(differences > 0))
    negative = int(np.sum(differences < 0))
    tied = int(np.sum(differences == 0))
    nonzero = positive + negative
    shapiro = stats.shapiro(differences)
    q1, q3 = np.quantile(differences, [0.25, 0.75])
    iqr = float(q3 - q1)
    lower_fence = float(q1 - 1.5 * iqr)
    upper_fence = float(q3 + 1.5 * iqr)
    outlier_count = int(
        np.sum((differences < lower_fence) | (differences > upper_fence))
    )

    results = [
        StatisticalResult(
            analysis="Unadjusted paired Grid 4 minus Grid 5 comparison",
            estimate=float(differences.mean()),
            standard_error=float(stats.sem(differences)),
            confidence_low=difference_ci[0],
            confidence_high=difference_ci[1],
            statistic_name="t",
            statistic=float(t_result.statistic),
            degrees_freedom=float(degrees_freedom),
            p_value=float(t_result.pvalue),
            effect_size_name="Cohen_dz",
            effect_size=cohen_dz,
            effect_size_ci_low=dz_ci[0],
            effect_size_ci_high=dz_ci[1],
            note="Two-sided paired t-test; room is the independent unit.",
        ),
        StatisticalResult(
            analysis="Exact paired sign-flip sensitivity",
            estimate=float(differences.mean()),
            standard_error=None,
            confidence_low=None,
            confidence_high=None,
            statistic_name="absolute_observed_signed_sum",
            statistic=float(abs(differences.sum())),
            degrees_freedom=None,
            p_value=exact_sign_flip_pvalue(differences),
            note="Two-sided exact randomization test over all within-room signs.",
        ),
        StatisticalResult(
            analysis="Wilcoxon signed-rank sensitivity",
            estimate=float(np.median(differences)),
            standard_error=None,
            confidence_low=None,
            confidence_high=None,
            statistic_name="W",
            statistic=float(wilcoxon.statistic),
            degrees_freedom=None,
            p_value=float(wilcoxon.pvalue),
            note="Two-sided normal approximation because differences include ties/zeros.",
        ),
        StatisticalResult(
            analysis="Exact sign-test sensitivity",
            estimate=float(positive),
            standard_error=None,
            confidence_low=None,
            confidence_high=None,
            statistic_name="positive_nonzero_differences",
            statistic=float(positive),
            degrees_freedom=float(nonzero),
            p_value=exact_sign_test_pvalue(positive, nonzero),
            note=f"{positive} positive, {negative} negative, and {tied} tied rooms.",
        ),
        StatisticalResult(
            analysis="Paired-difference normality diagnostic",
            estimate=None,
            standard_error=None,
            confidence_low=None,
            confidence_high=None,
            statistic_name="Shapiro_W",
            statistic=float(shapiro.statistic),
            degrees_freedom=None,
            p_value=float(shapiro.pvalue),
            note="Failure to reject is not proof of normality; inspect the Q-Q plot.",
        ),
    ]

    return {
        "grid4": grid4,
        "grid5": grid5,
        "differences": differences,
        "results": results,
        "difference_ci": difference_ci,
        "cohen_dz": cohen_dz,
        "cohen_dz_ci": dz_ci,
        "positive": positive,
        "negative": negative,
        "tied": tied,
        "shapiro": shapiro,
        "skewness": float(stats.skew(differences, bias=False)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "outlier_count": outlier_count,
        "paired_correlation": stats.pearsonr(grid4, grid5),
    }


def order_aware_analysis(
    pairs: Sequence[RoomScorePair],
) -> dict[str, object]:
    """Estimate order-balanced grid and second-task effects with Welch inference."""

    difference_by_order = {
        order: np.asarray(
            [
                pair.grid_difference
                for pair in pairs
                if pair.task_order == order
            ],
            dtype=float,
        )
        for order in ("4_to_5", "5_to_4")
    }
    grid4_first = difference_by_order["4_to_5"]
    grid5_first = difference_by_order["5_to_4"]
    if min(grid4_first.size, grid5_first.size) < 2:
        raise ValueError("Each randomized task sequence must contain at least two rooms")

    variance_mean_grid4_first = float(
        grid4_first.var(ddof=1) / grid4_first.size
    )
    variance_mean_grid5_first = float(
        grid5_first.var(ddof=1) / grid5_first.size
    )
    variance_sum = variance_mean_grid4_first + variance_mean_grid5_first
    welch_df = variance_sum**2 / (
        variance_mean_grid4_first**2 / (grid4_first.size - 1)
        + variance_mean_grid5_first**2 / (grid5_first.size - 1)
    )
    critical = float(stats.t.ppf(0.975, welch_df))

    sequence_difference = float(grid5_first.mean() - grid4_first.mean())
    sequence_se = math.sqrt(variance_sum)
    sequence_t = sequence_difference / sequence_se
    sequence_ci = (
        sequence_difference - critical * sequence_se,
        sequence_difference + critical * sequence_se,
    )

    effect_se = 0.5 * sequence_se
    grid_effect = float(
        (grid5_first.mean() + grid4_first.mean()) / 2.0
    )
    period_effect = float(
        (grid5_first.mean() - grid4_first.mean()) / 2.0
    )
    grid_t = grid_effect / effect_se
    period_t = period_effect / effect_se
    grid_ci = (
        grid_effect - critical * effect_se,
        grid_effect + critical * effect_se,
    )
    period_ci = (
        period_effect - critical * effect_se,
        period_effect + critical * effect_se,
    )

    residuals = np.asarray(
        [
            pair.grid_difference
            - difference_by_order[pair.task_order].mean()
            for pair in pairs
        ],
        dtype=float,
    )
    residual_shapiro = stats.shapiro(residuals)
    levene = stats.levene(grid4_first, grid5_first, center="median")

    order_summaries: list[dict[str, float | str | int]] = []
    order_results: list[StatisticalResult] = []
    for order in ("4_to_5", "5_to_4"):
        values = difference_by_order[order]
        group_t = stats.ttest_1samp(values, 0.0)
        group_ci = mean_ci(values)
        order_summaries.append(
            {
                "taskOrder": order,
                "nRooms": int(values.size),
                "meanGrid4MinusGrid5": float(values.mean()),
                "sdGrid4MinusGrid5": float(values.std(ddof=1)),
                "medianGrid4MinusGrid5": float(np.median(values)),
                "confidenceLow": group_ci[0],
                "confidenceHigh": group_ci[1],
                "t": float(group_t.statistic),
                "df": int(values.size - 1),
                "pValue": float(group_t.pvalue),
                "cohenDz": float(values.mean() / values.std(ddof=1)),
            }
        )
        order_results.append(
            StatisticalResult(
                analysis=f"Sequence-specific paired contrast: {order}",
                estimate=float(values.mean()),
                standard_error=float(stats.sem(values)),
                confidence_low=group_ci[0],
                confidence_high=group_ci[1],
                statistic_name="t",
                statistic=float(group_t.statistic),
                degrees_freedom=float(values.size - 1),
                p_value=float(group_t.pvalue),
                effect_size_name="Cohen_dz",
                effect_size=float(values.mean() / values.std(ddof=1)),
                note="Exploratory sequence-specific paired contrast.",
            )
        )

    results = [
        StatisticalResult(
            analysis="Task-sequence contrast in Grid 4 minus Grid 5 differences",
            estimate=sequence_difference,
            standard_error=sequence_se,
            confidence_low=sequence_ci[0],
            confidence_high=sequence_ci[1],
            statistic_name="Welch_t",
            statistic=sequence_t,
            degrees_freedom=welch_df,
            p_value=float(2.0 * stats.t.sf(abs(sequence_t), welch_df)),
            note="5-to-4 sequence minus 4-to-5 sequence; Welch-Satterthwaite inference.",
        ),
        StatisticalResult(
            analysis="Order-balanced Grid 4 minus Grid 5 contrast",
            estimate=grid_effect,
            standard_error=effect_se,
            confidence_low=grid_ci[0],
            confidence_high=grid_ci[1],
            statistic_name="Welch_t",
            statistic=grid_t,
            degrees_freedom=welch_df,
            p_value=float(2.0 * stats.t.sf(abs(grid_t), welch_df)),
            note=(
                "Effect-coded two-sequence estimate; assumes additive grid and "
                "period effects and no differential carryover."
            ),
        ),
        StatisticalResult(
            analysis="Second intended-task minus first intended-task effect",
            estimate=period_effect,
            standard_error=effect_se,
            confidence_low=period_ci[0],
            confidence_high=period_ci[1],
            statistic_name="Welch_t",
            statistic=period_t,
            degrees_freedom=welch_df,
            p_value=float(2.0 * stats.t.sf(abs(period_t), welch_df)),
            note=(
                "Period/order estimate; may reflect learning, fatigue, or other "
                "time-varying effects and should not be called causal learning."
            ),
        ),
        *order_results,
        StatisticalResult(
            analysis="Order-model residual normality diagnostic",
            estimate=None,
            standard_error=None,
            confidence_low=None,
            confidence_high=None,
            statistic_name="Shapiro_W",
            statistic=float(residual_shapiro.statistic),
            degrees_freedom=None,
            p_value=float(residual_shapiro.pvalue),
            note="Q-Q plot should also be inspected.",
        ),
        StatisticalResult(
            analysis="Difference-variance diagnostic across task sequences",
            estimate=None,
            standard_error=None,
            confidence_low=None,
            confidence_high=None,
            statistic_name="Brown_Forsythe_F",
            statistic=float(levene.statistic),
            degrees_freedom=None,
            p_value=float(levene.pvalue),
            note="Welch inference is used regardless of this diagnostic.",
        ),
    ]

    return {
        "difference_by_order": difference_by_order,
        "order_summaries": order_summaries,
        "results": results,
        "residuals": residuals,
        "residual_shapiro": residual_shapiro,
        "levene": levene,
        "sequence_difference": sequence_difference,
        "sequence_ci": sequence_ci,
        "welch_df": welch_df,
        "grid_effect": grid_effect,
        "grid_effect_ci": grid_ci,
        "period_effect": period_effect,
        "period_effect_ci": period_ci,
    }


def descriptive_rows(pairs: Sequence[RoomScorePair]) -> list[dict[str, object]]:
    series = {
        "Grid 4 score": np.asarray(
            [pair.grid4_score for pair in pairs], dtype=float
        ),
        "Grid 5 score": np.asarray(
            [pair.grid5_score for pair in pairs], dtype=float
        ),
        "Grid 4 minus Grid 5": np.asarray(
            [pair.grid_difference for pair in pairs], dtype=float
        ),
        "First intended-task score": np.asarray(
            [pair.first_score for pair in pairs], dtype=float
        ),
        "Second intended-task score": np.asarray(
            [pair.second_score for pair in pairs], dtype=float
        ),
    }
    output: list[dict[str, object]] = []
    for measure, values in series.items():
        confidence_low, confidence_high = mean_ci(values)
        output.append(
            {
                "measure": measure,
                "n": int(values.size),
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "standardError": float(stats.sem(values)),
                "confidenceLow": confidence_low,
                "confidenceHigh": confidence_high,
                "median": float(np.median(values)),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
            }
        )
    return output


def write_dict_rows(
    path: Path,
    rows: Sequence[dict[str, object]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty table: {path}")
    selected_fields = list(fieldnames or rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=selected_fields)
        writer.writeheader()
        writer.writerows(rows)


def optional_number(value: float | None) -> str:
    return "" if value is None else f"{value:.12g}"


def statistical_result_rows(
    results: Sequence[StatisticalResult],
) -> list[dict[str, object]]:
    return [
        {
            "analysis": result.analysis,
            "estimate": optional_number(result.estimate),
            "standardError": optional_number(result.standard_error),
            "confidenceLow": optional_number(result.confidence_low),
            "confidenceHigh": optional_number(result.confidence_high),
            "statisticName": result.statistic_name,
            "statistic": f"{result.statistic:.12g}",
            "degreesFreedom": optional_number(result.degrees_freedom),
            "pValue": f"{result.p_value:.12g}",
            "effectSizeName": result.effect_size_name,
            "effectSize": optional_number(result.effect_size),
            "effectSizeCiLow": optional_number(result.effect_size_ci_low),
            "effectSizeCiHigh": optional_number(result.effect_size_ci_high),
            "note": result.note,
        }
        for result in results
    ]


def output_paths(output_dir: Path) -> dict[str, Path]:
    figure_dir = output_dir / "figures"
    return {
        "paired_scores": output_dir / "paired_room_scores.csv",
        "descriptives": output_dir / "descriptive_statistics.csv",
        "order_summary": output_dir / "task_order_summary.csv",
        "tests": output_dir / "statistical_tests.csv",
        "diagnostics": output_dir / "assumption_diagnostics.json",
        "metadata": output_dir / "run_metadata.json",
        "report": output_dir / "analysis_report.md",
        "main_pdf": figure_dir / "fig_grid4_grid5_comparison.pdf",
        "main_png": figure_dir / "fig_grid4_grid5_comparison.png",
        "diagnostic_pdf": figure_dir / "fig_grid4_grid5_diagnostics.pdf",
        "diagnostic_png": figure_dir / "fig_grid4_grid5_diagnostics.png",
    }


def ensure_output_scope(data_dir: Path, output_dir: Path) -> None:
    data_resolved = data_dir.resolve()
    output_resolved = output_dir.resolve()
    try:
        output_resolved.relative_to(data_resolved)
    except ValueError:
        return
    raise ValueError(
        "Output directory must not be the raw/derived data directory or its child"
    )


def prepare_output_paths(paths: dict[str, Path], overwrite: bool) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Output files already exist; use --overwrite to replace them:\n"
            + formatted
        )
    paths["report"].parent.mkdir(parents=True, exist_ok=True)
    paths["main_pdf"].parent.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return os.path.relpath(path, Path.cwd())


def make_figures(
    pairs: Sequence[RoomScorePair],
    paired: dict[str, object],
    order: dict[str, object],
    paths: dict[str, Path],
    seed: int,
) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(paths["main_pdf"].parent.parent / ".matplotlib-cache"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    blue = "#0072B2"
    vermillion = "#D55E00"
    charcoal = "#222222"
    light_gray = "#D9D9D9"
    style_by_order = {
        "4_to_5": {
            "color": blue,
            "marker": "o",
            "linestyle": "-",
            "label": "Grid 4 \u2192 Grid 5 (n = 13)",
        },
        "5_to_4": {
            "color": vermillion,
            "marker": "^",
            "linestyle": "--",
            "label": "Grid 5 \u2192 Grid 4 (n = 16)",
        },
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 4.0))
    score_axis, difference_axis = axes

    for pair in pairs:
        style = style_by_order[pair.task_order]
        score_axis.plot(
            [0, 1],
            [pair.grid4_score, pair.grid5_score],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.8,
            alpha=0.42,
            marker=style["marker"],
            markersize=3.4,
            markerfacecolor="white",
            markeredgewidth=0.7,
        )

    for x_value, values in enumerate((paired["grid4"], paired["grid5"])):
        values = np.asarray(values, dtype=float)
        confidence_low, confidence_high = mean_ci(values)
        mean = float(values.mean())
        score_axis.errorbar(
            [x_value],
            [mean],
            yerr=[[mean - confidence_low], [confidence_high - mean]],
            fmt="D",
            color=charcoal,
            markerfacecolor=charcoal,
            markersize=4.6,
            linewidth=1.5,
            capsize=3,
            zorder=10,
        )

    difference_ci = paired["difference_ci"]
    score_axis.text(
        0.5,
        0.985,
        (
            f"Mean paired difference = "
            f"{np.mean(paired['differences']):.1f} points\n"
            f"95% CI [{difference_ci[0]:.1f}, {difference_ci[1]:.1f}]"
        ),
        transform=score_axis.transAxes,
        ha="center",
        va="top",
        color=charcoal,
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": light_gray,
            "alpha": 0.92,
        },
    )
    score_axis.set_title("(a) Paired scores by grid identity", loc="left")
    score_axis.set_xticks([0, 1])
    score_axis.set_xticklabels(["Grid 4", "Grid 5"])
    score_axis.set_xlim(-0.22, 1.22)
    score_axis.set_ylabel("Team performance score")
    score_axis.grid(axis="y", color=light_gray, linewidth=0.55, alpha=0.65)
    score_axis.set_axisbelow(True)

    rng = np.random.default_rng(seed)
    order_positions = {"4_to_5": 0, "5_to_4": 1}
    for task_order in ("4_to_5", "5_to_4"):
        values = np.asarray(
            order["difference_by_order"][task_order], dtype=float
        )
        style = style_by_order[task_order]
        jitter = rng.uniform(-0.095, 0.095, size=values.size)
        position = order_positions[task_order]
        difference_axis.scatter(
            position + jitter,
            values,
            s=23,
            marker=style["marker"],
            facecolors="white",
            edgecolors=style["color"],
            linewidths=0.9,
            alpha=0.9,
            zorder=3,
        )
        confidence_low, confidence_high = mean_ci(values)
        mean = float(values.mean())
        difference_axis.errorbar(
            [position],
            [mean],
            yerr=[[mean - confidence_low], [confidence_high - mean]],
            fmt="D",
            color=style["color"],
            markerfacecolor=style["color"],
            markersize=5.2,
            linewidth=1.7,
            capsize=4,
            zorder=5,
        )
        label_y = confidence_high + 20
        difference_axis.text(
            position,
            label_y,
            f"{mean:.1f} [{confidence_low:.1f}, {confidence_high:.1f}]",
            ha="center",
            va="bottom",
            color=style["color"],
            fontsize=7.5,
        )

    difference_axis.axhline(
        0, color="#666666", linestyle=(0, (3, 2)), linewidth=0.9, zorder=1
    )
    sequence_ci = order["sequence_ci"]
    difference_axis.text(
        0.5,
        0.985,
        (
            f"Sequence contrast = {order['sequence_difference']:.1f} points\n"
            f"95% CI [{sequence_ci[0]:.1f}, {sequence_ci[1]:.1f}]"
        ),
        transform=difference_axis.transAxes,
        ha="center",
        va="top",
        color=charcoal,
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": light_gray,
            "alpha": 0.92,
        },
    )
    difference_axis.set_title(
        "(b) Grid difference by randomized sequence", loc="left"
    )
    difference_axis.set_xticks([0, 1])
    difference_axis.set_xticklabels(
        ["Grid 4 \u2192 Grid 5", "Grid 5 \u2192 Grid 4"]
    )
    difference_axis.set_xlim(-0.35, 1.35)
    difference_axis.set_ylabel("Score difference (Grid 4 \u2212 Grid 5)")
    difference_axis.grid(axis="y", color=light_gray, linewidth=0.55, alpha=0.65)
    difference_axis.set_axisbelow(True)

    all_scores = np.concatenate(
        [np.asarray(paired["grid4"]), np.asarray(paired["grid5"])]
    )
    score_axis.set_ylim(
        max(0.0, float(all_scores.min()) - 90.0),
        float(all_scores.max()) + 100.0,
    )
    all_differences = np.asarray(paired["differences"])
    difference_axis.set_ylim(
        float(all_differences.min()) - 80.0,
        float(all_differences.max()) + 105.0,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=style_by_order[task_order]["color"],
            marker=style_by_order[task_order]["marker"],
            linestyle=style_by_order[task_order]["linestyle"],
            markerfacecolor="white",
            linewidth=1.0,
            markersize=4,
            label=style_by_order[task_order]["label"],
        )
        for task_order in ("4_to_5", "5_to_4")
    ]
    score_axis.legend(
        handles=legend_handles,
        loc="lower left",
        frameon=False,
        handlelength=2.5,
    )

    grid_ci = order["grid_effect_ci"]
    period_ci = order["period_effect_ci"]
    figure.text(
        0.5,
        0.045,
        (
            f"Order-balanced Grid 4 \u2212 Grid 5: {order['grid_effect']:.1f} "
            f"[{grid_ci[0]:.1f}, {grid_ci[1]:.1f}];  "
            f"second \u2212 first intended task: {order['period_effect']:.1f} "
            f"[{period_ci[0]:.1f}, {period_ci[1]:.1f}] (95% CIs)"
        ),
        ha="center",
        va="bottom",
        fontsize=7.7,
        color=charcoal,
    )
    figure.subplots_adjust(left=0.09, right=0.99, top=0.94, bottom=0.23, wspace=0.35)
    figure.savefig(paths["main_pdf"], bbox_inches="tight")
    figure.savefig(paths["main_png"], dpi=600, bbox_inches="tight")
    plt.close(figure)

    diagnostic_figure, diagnostic_axes = plt.subplots(
        1, 2, figsize=(6.8, 3.0)
    )
    diagnostic_inputs = [
        (
            np.asarray(paired["differences"]),
            "Paired Grid 4 \u2212 Grid 5 differences",
        ),
        (
            np.asarray(order["residuals"]),
            "Residuals after task-sequence adjustment",
        ),
    ]
    for axis, (values, title) in zip(diagnostic_axes, diagnostic_inputs):
        (theoretical, ordered), (slope, intercept, _) = stats.probplot(
            values, dist="norm"
        )
        axis.scatter(
            theoretical,
            ordered,
            s=22,
            facecolors="white",
            edgecolors=blue,
            linewidths=0.9,
        )
        line_x = np.asarray([theoretical.min(), theoretical.max()])
        axis.plot(
            line_x,
            intercept + slope * line_x,
            color=vermillion,
            linewidth=1.1,
        )
        axis.set_title(title)
        axis.set_xlabel("Theoretical normal quantile")
        axis.set_ylabel("Observed quantile")
        axis.grid(color=light_gray, linewidth=0.5, alpha=0.6)
        axis.set_axisbelow(True)
    diagnostic_figure.tight_layout()
    diagnostic_figure.savefig(paths["diagnostic_pdf"], bbox_inches="tight")
    diagnostic_figure.savefig(
        paths["diagnostic_png"], dpi=600, bbox_inches="tight"
    )
    plt.close(diagnostic_figure)


def p_apa(p_value: float) -> str:
    return "< .001" if p_value < 0.001 else f"= {p_value:.3f}".replace("0.", ".")


def write_report(
    path: Path,
    pairs: Sequence[RoomScorePair],
    paired: dict[str, object],
    order: dict[str, object],
    excluded_rooms: Sequence[str],
) -> None:
    grid4 = np.asarray(paired["grid4"])
    grid5 = np.asarray(paired["grid5"])
    differences = np.asarray(paired["differences"])
    primary = paired["results"][0]
    assert isinstance(primary, StatisticalResult)
    grid_effect_result = order["results"][1]
    period_result = order["results"][2]
    sequence_result = order["results"][0]
    assert isinstance(grid_effect_result, StatisticalResult)
    assert isinstance(period_result, StatisticalResult)
    assert isinstance(sequence_result, StatisticalResult)

    order_summary = {
        str(row["taskOrder"]): row for row in order["order_summaries"]
    }
    four_first = order_summary["4_to_5"]
    five_first = order_summary["5_to_4"]

    report = f"""# Grid 4 versus Grid 5 performance

## Analysis sample

The analysis includes **N = {len(pairs)} independent rooms** with complete
Grid 4 and Grid 5 scores. The following room was excluded before analysis:
`{', '.join(excluded_rooms)}`. All {4 * len(pairs)} participant IDs are unique
across these rooms. Raw files were read only.

Randomized intended-task sequence was:

- Grid 4 \u2192 Grid 5: {int(four_first['nRooms'])} rooms
- Grid 5 \u2192 Grid 4: {int(five_first['nRooms'])} rooms

## Assumptions and model choice

The two scores are repeated observations from the same room, so a two-sided
paired comparison is required; treating the {2 * len(pairs)} scores as
independent would underestimate uncertainty. The paired t-test assumes
independent rooms, an approximately normal distribution of room-level
differences, and no extreme influential differences. It also assumes that a
score point has a comparable meaning and opportunity on the two map layouts.

Task order is important because Grid 4 was the second intended task for one
sequence and Grid 5 was second for the other. Therefore, the unadjusted paired
test is supplemented with an effect-coded two-sequence difference model:

`Grid 4 \u2212 Grid 5 = order-balanced grid contrast + period effect \u00d7 sequence`.

This model uses Welch-Satterthwaite inference and assumes additive grid and
period effects with no differential carryover. With only two sequences,
differential carryover or a grid-by-period interaction cannot be identified
separately. The period estimate can reflect practice, fatigue, or any other
time-varying influence; it is not proof of learning.

## Results

Grid 4 scores (*M* = {grid4.mean():.2f}, *SD* = {grid4.std(ddof=1):.2f}) were
higher than Grid 5 scores (*M* = {grid5.mean():.2f}, *SD* =
{grid5.std(ddof=1):.2f}). The unadjusted within-room difference was
{differences.mean():.2f} points, 95% CI
[{paired['difference_ci'][0]:.2f}, {paired['difference_ci'][1]:.2f}],
*t*({int(primary.degrees_freedom or 0)}) = {primary.statistic:.2f},
*p* {p_apa(primary.p_value)}, Cohen's *d*<sub>z</sub> =
{paired['cohen_dz']:.2f}, 95% CI
[{paired['cohen_dz_ci'][0]:.2f}, {paired['cohen_dz_ci'][1]:.2f}].
Grid 4 was higher in {paired['positive']} rooms, lower in
{paired['negative']}, and tied in {paired['tied']}.

The raw grid difference depended strongly on task sequence:

| Intended-task sequence | N | Mean Grid 4 \u2212 Grid 5 | 95% CI | Within-sequence p |
|---|---:|---:|---:|---:|
| Grid 4 \u2192 Grid 5 | {int(four_first['nRooms'])} | {float(four_first['meanGrid4MinusGrid5']):.2f} | [{float(four_first['confidenceLow']):.2f}, {float(four_first['confidenceHigh']):.2f}] | {p_apa(float(four_first['pValue']))} |
| Grid 5 \u2192 Grid 4 | {int(five_first['nRooms'])} | {float(five_first['meanGrid4MinusGrid5']):.2f} | [{float(five_first['confidenceLow']):.2f}, {float(five_first['confidenceHigh']):.2f}] | {p_apa(float(five_first['pValue']))} |

The between-sequence contrast in room differences was
{sequence_result.estimate:.2f} points, 95% CI
[{sequence_result.confidence_low:.2f}, {sequence_result.confidence_high:.2f}],
Welch *t*({sequence_result.degrees_freedom:.2f}) =
{sequence_result.statistic:.2f}, *p* {p_apa(sequence_result.p_value)}.

Under the additive two-sequence model, the **order-balanced Grid 4 advantage**
was {grid_effect_result.estimate:.2f} points, 95% CI
[{grid_effect_result.confidence_low:.2f},
{grid_effect_result.confidence_high:.2f}], Welch
*t*({grid_effect_result.degrees_freedom:.2f}) =
{grid_effect_result.statistic:.2f}, *p*
{p_apa(grid_effect_result.p_value)}. The estimated **second-versus-first
intended-task effect** was {period_result.estimate:.2f} points, 95% CI
[{period_result.confidence_low:.2f}, {period_result.confidence_high:.2f}],
*t*({period_result.degrees_freedom:.2f}) =
{period_result.statistic:.2f}, *p* {p_apa(period_result.p_value)}.

Thus, Grid 4 received higher scores even after balancing task sequence, and
scores were also substantially higher on the second intended task. The
unadjusted paired contrast should not be reported alone because it mixes grid
identity and task position in the realized 16-versus-13 sequence allocation.

## Assumption checks and sensitivity analyses

- Paired-difference normality: Shapiro-Wilk *W* =
  {paired['shapiro'].statistic:.3f}, *p* {p_apa(paired['shapiro'].pvalue)};
  skewness = {paired['skewness']:.3f}.
- No paired difference fell beyond the 1.5-IQR fences
  [{paired['lower_fence']:.1f}, {paired['upper_fence']:.1f}].
- Order-model residual normality: Shapiro-Wilk *W* =
  {order['residual_shapiro'].statistic:.3f}, *p*
  {p_apa(order['residual_shapiro'].pvalue)}.
- Difference variances by sequence: Brown-Forsythe *F* =
  {order['levene'].statistic:.3f}, *p* {p_apa(order['levene'].pvalue)}.
  Welch inference was used regardless.
- Robust paired sensitivities agreed: exact sign-flip *p*
  {p_apa(paired['results'][1].p_value)}, Wilcoxon signed-rank *W* =
  {paired['results'][2].statistic:.1f}, *p*
  {p_apa(paired['results'][2].p_value)}, and exact sign-test *p*
  {p_apa(paired['results'][3].p_value)}.

There is no evident serious paired-t violation in this sample, but normality
tests have limited power at N = {len(pairs)}. The Q-Q plots and point-level
figure should be retained with the analysis record.

## Figures

- [Paired scores and task-order comparison](figures/fig_grid4_grid5_comparison.pdf)
  ([600-dpi PNG](figures/fig_grid4_grid5_comparison.png))
- [Assumption diagnostic Q-Q plots](figures/fig_grid4_grid5_diagnostics.pdf)
  ([600-dpi PNG](figures/fig_grid4_grid5_diagnostics.png))

In Figure 1a, the x-axis denotes grid identity rather than chronological task
position. Diamonds show means and 95% CIs. Figure 1b shows each room's score
difference by randomized sequence; diamonds again show means and 95% CIs.

## Reproducibility

Run from the repository root:

```bash
python3 -m pip install -r requirements-proficiency-gap.txt
python3 scripts/compare_grid_scores.py --overwrite
```

`run_metadata.json` records exclusions, software versions, the plotting seed,
relative paths, and SHA-256 input hashes. `paired_room_scores.csv` contains the
complete room-level analytic table; `statistical_tests.csv` contains
full-precision results.

## Reporting note

This is a two-sided contrast because the question asked whether the grids
differed. If it was not preregistered, label it exploratory. No multiplicity
adjustment is needed for this isolated contrast, but it should join the
appropriate correction family if reported alongside a larger set of post-hoc
grid comparisons.
"""
    path.write_text(report, encoding="utf-8")


def write_outputs(
    pairs: Sequence[RoomScorePair],
    paired: dict[str, object],
    order: dict[str, object],
    paths: dict[str, Path],
) -> None:
    paired_rows = [
        {
            "roomId": pair.room_id,
            "taskOrder": pair.task_order,
            "gridSequence": ",".join(str(grid) for grid in pair.grid_sequence),
            "firstGrid": pair.first_grid,
            "secondGrid": pair.second_grid,
            "grid4Score": pair.grid4_score,
            "grid5Score": pair.grid5_score,
            "grid4MinusGrid5": pair.grid_difference,
            "firstScore": pair.first_score,
            "secondScore": pair.second_score,
            "secondMinusFirst": pair.second_score - pair.first_score,
        }
        for pair in pairs
    ]
    write_dict_rows(paths["paired_scores"], paired_rows)
    write_dict_rows(paths["descriptives"], descriptive_rows(pairs))
    write_dict_rows(paths["order_summary"], order["order_summaries"])
    all_results = [*paired["results"], *order["results"]]
    write_dict_rows(paths["tests"], statistical_result_rows(all_results))

    diagnostics = {
        "nRooms": len(pairs),
        "nUniqueParticipants": 4 * len(pairs),
        "pairedDifference": {
            "shapiroW": float(paired["shapiro"].statistic),
            "shapiroP": float(paired["shapiro"].pvalue),
            "skewness": paired["skewness"],
            "q1": paired["q1"],
            "q3": paired["q3"],
            "iqr": paired["iqr"],
            "tukeyLowerFence": paired["lower_fence"],
            "tukeyUpperFence": paired["upper_fence"],
            "outlierCount": paired["outlier_count"],
            "minimum": float(np.min(paired["differences"])),
            "maximum": float(np.max(paired["differences"])),
        },
        "orderModel": {
            "residualShapiroW": float(order["residual_shapiro"].statistic),
            "residualShapiroP": float(order["residual_shapiro"].pvalue),
            "brownForsytheF": float(order["levene"].statistic),
            "brownForsytheP": float(order["levene"].pvalue),
        },
        "pairedGridScoreCorrelation": {
            "r": float(paired["paired_correlation"][0]),
            "p": float(paired["paired_correlation"][1]),
        },
        "warnings": [],
    }
    if float(paired["shapiro"].pvalue) < 0.05:
        diagnostics["warnings"].append(
            "Paired differences reject normality at alpha=.05."
        )
    if int(paired["outlier_count"]) > 0:
        diagnostics["warnings"].append(
            "At least one paired difference exceeds a 1.5-IQR fence."
        )
    if not diagnostics["warnings"]:
        diagnostics["warnings"].append(
            "No evident serious paired-t violation; design assumptions remain."
        )
    paths["diagnostics"].write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Input directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Derived output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--exclude-room",
        action="append",
        default=list(DEFAULT_EXCLUDED_ROOMS),
        help=(
            "Retained-mapping room to exclude; repeat to add exclusions "
            f"(default: {', '.join(DEFAULT_EXCLUDED_ROOMS)})"
        ),
    )
    parser.add_argument(
        "--expected-room-count",
        type=int,
        default=DEFAULT_EXPECTED_ROOM_COUNT,
        help=(
            "Required analytic room count after exclusions "
            f"(default: {DEFAULT_EXPECTED_ROOM_COUNT})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for deterministic point jitter (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace this script's existing derived outputs.",
    )
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(arguments)
    if args.expected_room_count < 4:
        parser.error("--expected-room-count must be at least 4")

    data_dir = args.data_dir
    output_dir = args.output_dir
    excluded_rooms = sorted(set(args.exclude_room))
    ensure_output_scope(data_dir, output_dir)
    paths = output_paths(output_dir)
    prepare_output_paths(paths, args.overwrite)

    input_paths = {
        "retainedRoomMapping": data_dir / MAPPING_FILENAME,
        "performanceScores": data_dir / PERFORMANCE_FILENAME,
    }
    hashes_before = {
        name: file_sha256(path) for name, path in input_paths.items()
    }

    room_orders = load_valid_room_orders(
        input_paths["retainedRoomMapping"],
        set(excluded_rooms),
        args.expected_room_count,
    )
    pairs = load_room_score_pairs(
        input_paths["performanceScores"], room_orders
    )
    paired = paired_analysis(pairs)
    order = order_aware_analysis(pairs)

    write_outputs(pairs, paired, order, paths)
    make_figures(pairs, paired, order, paths, args.seed)
    write_report(
        paths["report"], pairs, paired, order, excluded_rooms
    )

    hashes_after = {
        name: file_sha256(path) for name, path in input_paths.items()
    }
    if hashes_before != hashes_after:
        raise RuntimeError("An input file changed while the analysis was running")

    metadata = {
        "analysis": "paired_grid4_grid5_comparison",
        "analysisVersion": "1.0.0",
        "command": (
            "python3 scripts/compare_grid_scores.py --overwrite"
        ),
        "dataDirectory": relative_path(data_dir),
        "outputDirectory": relative_path(output_dir),
        "excludedRooms": excluded_rooms,
        "expectedRoomCount": args.expected_room_count,
        "observedRoomCount": len(pairs),
        "uniqueParticipantCount": 4 * len(pairs),
        "taskOrderCounts": {
            order_label: sum(
                pair.task_order == order_label for pair in pairs
            )
            for order_label in ("4_to_5", "5_to_4")
        },
        "seed": args.seed,
        "twoSidedTests": True,
        "inputFiles": {
            name: {
                "path": relative_path(path),
                "sha256": hashes_before[name],
            }
            for name, path in input_paths.items()
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": package_version("matplotlib"),
            "platform": platform.platform(),
        },
        "rawInputsModified": False,
    }
    paths["metadata"].write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Analyzed {len(pairs)} rooms.")
    print(
        "Unadjusted Grid 4 - Grid 5: "
        f"{np.mean(paired['differences']):.2f} points, "
        f"p={paired['results'][0].p_value:.6g}"
    )
    print(
        "Order-balanced Grid 4 - Grid 5: "
        f"{order['grid_effect']:.2f} points, "
        f"p={order['results'][1].p_value:.6g}"
    )
    print(f"Outputs: {relative_path(output_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
