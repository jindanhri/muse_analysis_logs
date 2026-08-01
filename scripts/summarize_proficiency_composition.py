#!/usr/bin/env python3
"""Describe individual proficiency scores and realized team compositions.

The input is the current room-level analytic table produced by
``scripts/analyze_proficiency_gap.py``. Each row must contain four player
scores and the stored team mean, sample SD, range, and mean pairwise gap.

This script is deliberately descriptive. It does not treat sample-relative
proficiency categories as experimental conditions. A conditional permutation
benchmark is included only to check whether the realized grouping looks
unusual under unrestricted random assignment of the observed scores.

Raw and source data are read only. Derived tables, figures, metadata, and the
report are written to a separate output directory.

Usage:
    python3 scripts/summarize_proficiency_composition.py --overwrite
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version as package_version
import itertools
import json
import math
import os
import platform
from pathlib import Path
import sys
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import scipy
from scipy import stats


DEFAULT_INPUT = Path("outputs/proficiency_gap/analytic_team_data.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/proficiency_composition")
DEFAULT_EXPECTED_ROOM_COUNT = 29
DEFAULT_FORBIDDEN_ROOMS = ("JM7dHcNmL",)
DEFAULT_PERMUTATION_REPS = 200_000
DEFAULT_SEED = 20_260_723

PLAYER_COLUMNS = tuple(
    f"player{number}Proficiency" for number in range(1, 5)
)
STORED_METRIC_COLUMNS = (
    "teamMeanProficiency",
    "teamSdProficiency",
    "teamRangeProficiency",
    "meanPairwiseGap",
)


@dataclass(frozen=True)
class TeamComposition:
    """One room's four scores and recomputed composition metrics."""

    room_id: str
    scores: tuple[float, float, float, float]
    team_mean: float
    team_sd: float
    team_range: float
    mean_pairwise_gap: float

    @property
    def sorted_scores(self) -> tuple[float, float, float, float]:
        return tuple(sorted(self.scores))

    @property
    def zero_count(self) -> int:
        return sum(score == 0 for score in self.scores)

    @property
    def low_count(self) -> int:
        return sum(score <= 20 for score in self.scores)

    @property
    def high_count(self) -> int:
        return sum(score >= 50 for score in self.scores)

    @property
    def distinct_count(self) -> int:
        return len(set(self.scores))

    @property
    def top_second_gap(self) -> float:
        values = self.sorted_scores
        return values[-1] - values[-2]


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


def recompute_metrics(scores: Sequence[float]) -> dict[str, float]:
    values = np.asarray(scores, dtype=float)
    if values.shape != (4,):
        raise ValueError(f"Expected four player scores; found {values.size}")
    pairwise_gaps = [
        abs(values[first] - values[second])
        for first, second in itertools.combinations(range(4), 2)
    ]
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "range": float(values.max() - values.min()),
        "pairwise": float(np.mean(pairwise_gaps)),
    }


def load_compositions(
    path: Path,
    expected_room_count: int,
    forbidden_rooms: set[str],
) -> list[TeamComposition]:
    """Load and validate all four scores and stored composition metrics."""

    fieldnames, rows = read_csv_rows(path)
    require_fields(
        fieldnames,
        ["roomId", *PLAYER_COLUMNS, *STORED_METRIC_COLUMNS],
        path,
    )
    if len(rows) != expected_room_count:
        raise ValueError(
            f"Expected {expected_room_count} analytic rooms; found {len(rows)}"
        )

    compositions: list[TeamComposition] = []
    seen_rooms: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(f"{path} row {row_number} has blank roomId")
        if room_id in seen_rooms:
            raise ValueError(f"Duplicate analytic roomId: {room_id}")
        if room_id in forbidden_rooms:
            raise ValueError(f"Forbidden room remains in analytic input: {room_id}")
        seen_rooms.add(room_id)

        scores = tuple(
            parse_float(
                row.get(column),
                f"room {room_id} {column}",
            )
            for column in PLAYER_COLUMNS
        )
        if any(score < 0 for score in scores):
            raise ValueError(f"Room {room_id} contains a negative score")
        calculated = recompute_metrics(scores)
        stored = {
            "mean": parse_float(
                row.get("teamMeanProficiency"),
                f"room {room_id} stored team mean",
            ),
            "sd": parse_float(
                row.get("teamSdProficiency"),
                f"room {room_id} stored team SD",
            ),
            "range": parse_float(
                row.get("teamRangeProficiency"),
                f"room {room_id} stored team range",
            ),
            "pairwise": parse_float(
                row.get("meanPairwiseGap"),
                f"room {room_id} stored mean pairwise gap",
            ),
        }
        for metric in calculated:
            if not math.isclose(
                calculated[metric],
                stored[metric],
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"Room {room_id} stored {metric} does not match its "
                    "four player scores"
                )

        compositions.append(
            TeamComposition(
                room_id=room_id,
                scores=scores,
                team_mean=calculated["mean"],
                team_sd=calculated["sd"],
                team_range=calculated["range"],
                mean_pairwise_gap=calculated["pairwise"],
            )
        )
    return sorted(compositions, key=lambda team: team.room_id)


def summary_row(
    level: str,
    measure: str,
    values: Sequence[float],
) -> dict[str, object]:
    array = np.asarray(values, dtype=float)
    return {
        "level": level,
        "measure": measure,
        "n": int(array.size),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)),
        "median": float(np.median(array)),
        "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "skewness": float(stats.skew(array, bias=False)),
    }


def summary_statistics(
    teams: Sequence[TeamComposition],
) -> list[dict[str, object]]:
    scores = [score for team in teams for score in team.scores]
    return [
        summary_row("individual", "proficiencyScore", scores),
        summary_row(
            "team",
            "teamMeanProficiency",
            [team.team_mean for team in teams],
        ),
        summary_row(
            "team",
            "teamSdProficiency",
            [team.team_sd for team in teams],
        ),
        summary_row(
            "team",
            "teamRangeProficiency",
            [team.team_range for team in teams],
        ),
        summary_row(
            "team",
            "meanPairwiseGap",
            [team.mean_pairwise_gap for team in teams],
        ),
    ]


def score_frequency_rows(
    teams: Sequence[TeamComposition],
) -> list[dict[str, object]]:
    scores = [score for team in teams for score in team.scores]
    counts = Counter(scores)
    unique_scores = sorted(counts)
    integer_tens = all(
        math.isclose(score / 10.0, round(score / 10.0), abs_tol=1e-10)
        for score in unique_scores
    )
    if integer_tens:
        levels = [
            float(score)
            for score in range(
                int(min(unique_scores)),
                int(max(unique_scores)) + 10,
                10,
            )
        ]
    else:
        levels = unique_scores

    cumulative = 0
    output: list[dict[str, object]] = []
    for score in levels:
        count = int(counts.get(score, 0))
        cumulative += count
        output.append(
            {
                "score": score,
                "count": count,
                "percentage": 100.0 * count / len(scores),
                "cumulativeCount": cumulative,
                "cumulativePercentage": 100.0 * cumulative / len(scores),
            }
        )
    return output


def descriptive_sd_thirds(
    teams: Sequence[TeamComposition],
) -> tuple[float, float, dict[str, str]]:
    values = np.asarray([team.team_sd for team in teams], dtype=float)
    lower, upper = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
    labels: dict[str, str] = {}
    for team in teams:
        if team.team_sd <= lower:
            label = "lower_sample_third"
        elif team.team_sd <= upper:
            label = "middle_sample_third"
        else:
            label = "upper_sample_third"
        labels[team.room_id] = label
    return float(lower), float(upper), labels


def team_composition_rows(
    teams: Sequence[TeamComposition],
) -> list[dict[str, object]]:
    lower, upper, labels = descriptive_sd_thirds(teams)
    ordered = sorted(teams, key=lambda team: (team.team_sd, team.room_id))
    output: list[dict[str, object]] = []
    for rank, team in enumerate(ordered, start=1):
        sorted_scores = team.sorted_scores
        output.append(
            {
                "roomId": team.room_id,
                "score1Sorted": sorted_scores[0],
                "score2Sorted": sorted_scores[1],
                "score3Sorted": sorted_scores[2],
                "score4Sorted": sorted_scores[3],
                "teamMeanProficiency": team.team_mean,
                "teamSdProficiency": team.team_sd,
                "teamRangeProficiency": team.team_range,
                "meanPairwiseGap": team.mean_pairwise_gap,
                "zeroScoreCount": team.zero_count,
                "scoreAtOrBelow20Count": team.low_count,
                "scoreAtOrAbove50Count": team.high_count,
                "distinctScoreCount": team.distinct_count,
                "topMinusSecondScore": team.top_second_gap,
                "teamSdRankAscending": rank,
                "descriptiveSdThird": labels[team.room_id],
                "lowerThirdCutpoint": lower,
                "upperThirdCutpoint": upper,
            }
        )
    return output


def metric_arrays(
    teams: Sequence[TeamComposition],
) -> dict[str, np.ndarray]:
    return {
        "teamMeanProficiency": np.asarray(
            [team.team_mean for team in teams], dtype=float
        ),
        "teamSdProficiency": np.asarray(
            [team.team_sd for team in teams], dtype=float
        ),
        "teamRangeProficiency": np.asarray(
            [team.team_range for team in teams], dtype=float
        ),
        "meanPairwiseGap": np.asarray(
            [team.mean_pairwise_gap for team in teams], dtype=float
        ),
    }


def correlation_rows(
    teams: Sequence[TeamComposition],
) -> list[dict[str, object]]:
    arrays = metric_arrays(teams)
    output: list[dict[str, object]] = []
    for first, second in itertools.combinations(arrays, 2):
        pearson = stats.pearsonr(arrays[first], arrays[second])
        spearman = stats.spearmanr(arrays[first], arrays[second])
        output.append(
            {
                "metric1": first,
                "metric2": second,
                "nRooms": len(teams),
                "pearsonR": float(pearson[0]),
                "pearsonP": float(pearson[1]),
                "spearmanRho": float(spearman.correlation),
                "spearmanP": float(spearman.pvalue),
                "note": (
                    "Exploratory descriptive association; p-values are "
                    "unadjusted and are not model-selection criteria."
                ),
            }
        )
    return output


def correlation_value(
    rows: Sequence[dict[str, object]],
    first: str,
    second: str,
    key: str = "pearsonR",
) -> float:
    for row in rows:
        if {str(row["metric1"]), str(row["metric2"])} == {first, second}:
            return float(row[key])
    raise KeyError(f"Correlation not found: {first} versus {second}")


def variance_decomposition(
    teams: Sequence[TeamComposition],
) -> dict[str, float]:
    """Balanced one-way ANOVA decomposition used as a grouping diagnostic."""

    values = np.asarray([team.scores for team in teams], dtype=float)
    room_count, members_per_room = values.shape
    grand_mean = float(values.mean())
    room_means = values.mean(axis=1)
    ss_between = float(
        members_per_room * np.sum((room_means - grand_mean) ** 2)
    )
    ss_within = float(np.sum((values - room_means[:, None]) ** 2))
    df_between = room_count - 1
    df_within = room_count * (members_per_room - 1)
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    icc = (ms_between - ms_within) / (
        ms_between + (members_per_room - 1) * ms_within
    )
    return {
        "ssBetween": ss_between,
        "ssWithin": ss_within,
        "dfBetween": float(df_between),
        "dfWithin": float(df_within),
        "msBetween": ms_between,
        "msWithin": ms_within,
        "iccOneWay": float(icc),
    }


def random_assignment_benchmark(
    teams: Sequence[TeamComposition],
    repetitions: int,
    seed: int,
) -> list[dict[str, object]]:
    """Benchmark realized grouping against unrestricted random regrouping."""

    if repetitions < 100:
        raise ValueError("At least 100 permutation repetitions are required")
    scores = np.asarray(
        [score for team in teams for score in team.scores], dtype=float
    )
    room_count = len(teams)
    observed_arrays = np.asarray([team.scores for team in teams], dtype=float)

    def statistics_for_groups(groups: np.ndarray) -> tuple[float, float, float]:
        means = groups.mean(axis=1)
        sds = groups.std(axis=1, ddof=1)
        ranges = np.ptp(groups, axis=1)
        mean_sd = float(sds.mean())
        mean_range = float(ranges.mean())
        mean_sd_correlation = float(np.corrcoef(means, sds)[0, 1])
        return mean_sd, mean_range, mean_sd_correlation

    observed = statistics_for_groups(observed_arrays)
    simulated = np.empty((repetitions, 3), dtype=float)
    rng = np.random.default_rng(seed)
    for repetition in range(repetitions):
        groups = rng.permutation(scores).reshape(room_count, 4)
        simulated[repetition] = statistics_for_groups(groups)

    names = (
        "meanWithinTeamSd",
        "meanWithinTeamRange",
        "teamMeanSdCorrelation",
    )
    output: list[dict[str, object]] = []
    for index, name in enumerate(names):
        null_values = simulated[:, index]
        null_center = float(null_values.mean())
        absolute_distance = abs(observed[index] - null_center)
        two_sided_count = int(
            np.sum(np.abs(null_values - null_center) >= absolute_distance)
        )
        output.append(
            {
                "statistic": name,
                "observed": observed[index],
                "permutationMean": null_center,
                "permutationSd": float(null_values.std(ddof=1)),
                "permutationQ025": float(np.quantile(null_values, 0.025)),
                "permutationQ975": float(np.quantile(null_values, 0.975)),
                "lowerTailP": float(
                    (np.sum(null_values <= observed[index]) + 1)
                    / (repetitions + 1)
                ),
                "upperTailP": float(
                    (np.sum(null_values >= observed[index]) + 1)
                    / (repetitions + 1)
                ),
                "twoSidedCenteredP": float(
                    (two_sided_count + 1) / (repetitions + 1)
                ),
                "repetitions": repetitions,
                "seed": seed,
                "assumption": (
                    "All allocations of the observed scores to unlabeled "
                    "four-person rooms are treated as equally likely."
                ),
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


def output_paths(output_dir: Path) -> dict[str, Path]:
    figures = output_dir / "figures"
    return {
        "individual_long": output_dir / "individual_proficiency_long.csv",
        "frequency": output_dir / "individual_score_frequency.csv",
        "summary": output_dir / "summary_statistics.csv",
        "composition": output_dir / "team_composition.csv",
        "correlations": output_dir / "metric_correlations.csv",
        "randomization": output_dir / "random_assignment_benchmark.csv",
        "diagnostics": output_dir / "data_validation.json",
        "metadata": output_dir / "run_metadata.json",
        "report": output_dir / "analysis_report.md",
        "distribution_pdf": (
            figures / "fig_proficiency_distribution_and_dependence.pdf"
        ),
        "distribution_png": (
            figures / "fig_proficiency_distribution_and_dependence.png"
        ),
        "composition_pdf": figures / "fig_team_compositions.pdf",
        "composition_png": figures / "fig_team_compositions.png",
    }


def prepare_output_paths(paths: dict[str, Path], overwrite: bool) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Output files already exist; use --overwrite to replace them:\n"
            + formatted
        )
    paths["report"].parent.mkdir(parents=True, exist_ok=True)
    paths["distribution_pdf"].parent.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return os.path.relpath(path, Path.cwd())


def make_figures(
    teams: Sequence[TeamComposition],
    frequency: Sequence[dict[str, object]],
    correlations: Sequence[dict[str, object]],
    paths: dict[str, Path],
) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(paths["distribution_pdf"].parent.parent / ".matplotlib-cache"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    blue = "#0072B2"
    orange = "#D55E00"
    charcoal = "#252525"
    mid_gray = "#888888"
    light_gray = "#D9D9D9"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    all_scores = np.asarray(
        [score for team in teams for score in team.scores], dtype=float
    )
    team_means = np.asarray([team.team_mean for team in teams], dtype=float)
    team_sds = np.asarray([team.team_sd for team in teams], dtype=float)

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.25))
    frequency_axis, dependence_axis = axes

    levels = np.asarray([float(row["score"]) for row in frequency])
    counts = np.asarray([int(row["count"]) for row in frequency])
    bar_width = 7.2 if len(levels) > 1 else 1.0
    frequency_axis.bar(
        levels,
        counts,
        width=bar_width,
        color=blue,
        edgecolor="white",
        linewidth=0.7,
    )
    for score, count in zip(levels, counts):
        frequency_axis.text(
            score,
            count + 0.8,
            str(count),
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=charcoal,
        )
    frequency_axis.axvline(
        all_scores.mean(),
        color=orange,
        linestyle="-",
        linewidth=1.3,
        label=f"Mean = {all_scores.mean():.1f}",
    )
    frequency_axis.axvline(
        np.median(all_scores),
        color=charcoal,
        linestyle=(0, (3, 2)),
        linewidth=1.1,
        label=f"Median = {np.median(all_scores):.0f}",
    )
    frequency_axis.set_title("(a) Individual proficiency scores", loc="left")
    frequency_axis.set_xlabel("Screening-game proficiency score")
    frequency_axis.set_ylabel("Number of score records")
    frequency_axis.set_xticks(levels)
    frequency_axis.set_ylim(0, max(counts) + 8)
    frequency_axis.grid(axis="y", color=light_gray, linewidth=0.55)
    frequency_axis.set_axisbelow(True)
    frequency_axis.legend(frameon=False, loc="upper right")

    dependence_axis.scatter(
        team_means,
        team_sds,
        s=30,
        facecolors="white",
        edgecolors=blue,
        linewidths=1.0,
        alpha=0.95,
    )
    slope, intercept = np.polyfit(team_means, team_sds, 1)
    line_x = np.asarray([team_means.min(), team_means.max()])
    dependence_axis.plot(
        line_x,
        intercept + slope * line_x,
        color=orange,
        linestyle=(0, (4, 2)),
        linewidth=1.2,
        label="Descriptive linear fit",
    )
    pearson = correlation_value(
        correlations,
        "teamMeanProficiency",
        "teamSdProficiency",
        "pearsonR",
    )
    spearman = correlation_value(
        correlations,
        "teamMeanProficiency",
        "teamSdProficiency",
        "spearmanRho",
    )
    dependence_axis.text(
        0.04,
        0.96,
        f"Pearson r = {pearson:.2f}\nSpearman \u03c1 = {spearman:.2f}",
        transform=dependence_axis.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": light_gray,
            "alpha": 0.92,
        },
    )
    dependence_axis.set_title(
        "(b) Team mean and within-team dispersion", loc="left"
    )
    dependence_axis.set_xlabel("Team mean proficiency")
    dependence_axis.set_ylabel("Within-team proficiency SD")
    dependence_axis.grid(color=light_gray, linewidth=0.55)
    dependence_axis.set_axisbelow(True)
    dependence_axis.legend(frameon=False, loc="lower right")

    figure.tight_layout()
    figure.savefig(paths["distribution_pdf"], bbox_inches="tight")
    figure.savefig(paths["distribution_png"], dpi=600, bbox_inches="tight")
    plt.close(figure)

    ordered = sorted(teams, key=lambda team: (team.team_sd, team.room_id))
    composition_figure, composition_axis = plt.subplots(
        figsize=(7.1, 7.9)
    )
    vertical_offsets = np.asarray([-0.15, -0.05, 0.05, 0.15])
    for row_number, team in enumerate(ordered):
        composition_axis.plot(
            [min(team.scores), max(team.scores)],
            [row_number, row_number],
            color=mid_gray,
            linewidth=0.85,
            zorder=1,
        )
        composition_axis.scatter(
            team.sorted_scores,
            row_number + vertical_offsets,
            s=23,
            marker="o",
            facecolors="white",
            edgecolors=blue,
            linewidths=0.9,
            zorder=3,
        )
        composition_axis.scatter(
            [team.team_mean],
            [row_number],
            s=25,
            marker="D",
            color=orange,
            edgecolors="white",
            linewidths=0.5,
            zorder=4,
        )
        composition_axis.text(
            94.5,
            row_number,
            f"{team.team_sd:.1f}",
            ha="left",
            va="center",
            fontsize=7.0,
            color=charcoal,
        )

    composition_axis.set_yticks(np.arange(len(ordered)))
    composition_axis.set_yticklabels([team.room_id for team in ordered])
    composition_axis.invert_yaxis()
    composition_axis.set_xlim(-4, 105)
    composition_axis.set_xticks(np.arange(0, 91, 10))
    composition_axis.set_xlabel("Screening-game proficiency score")
    composition_axis.set_ylabel("Room (ascending within-team SD)")
    composition_axis.set_title(
        "Realized four-player proficiency compositions",
        loc="left",
        pad=12,
    )
    composition_axis.text(
        94.5,
        -1.0,
        "Team SD",
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=charcoal,
    )
    composition_axis.grid(
        axis="x", color=light_gray, linewidth=0.55, alpha=0.75
    )
    composition_axis.set_axisbelow(True)
    composition_axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=mid_gray,
                marker="o",
                markerfacecolor="white",
                markeredgecolor=blue,
                linewidth=0.9,
                label="Player scores and team min\u2013max",
            ),
            Line2D(
                [0],
                [0],
                color=orange,
                marker="D",
                linestyle="None",
                markeredgecolor="white",
                label="Team mean",
            ),
        ],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.89, 0.995),
    )
    composition_figure.tight_layout()
    composition_figure.savefig(paths["composition_pdf"], bbox_inches="tight")
    composition_figure.savefig(
        paths["composition_png"], dpi=600, bbox_inches="tight"
    )
    plt.close(composition_figure)


def p_apa(p_value: float) -> str:
    return "< .001" if p_value < 0.001 else f"= {p_value:.3f}".replace("0.", ".")


def score_list(team: TeamComposition) -> str:
    return "[" + ", ".join(f"{score:g}" for score in team.sorted_scores) + "]"


def write_report(
    path: Path,
    teams: Sequence[TeamComposition],
    summaries: Sequence[dict[str, object]],
    correlations: Sequence[dict[str, object]],
    benchmark: Sequence[dict[str, object]],
    forbidden_rooms: Sequence[str],
) -> None:
    summary = {
        (str(row["level"]), str(row["measure"])): row for row in summaries
    }
    individual = summary[("individual", "proficiencyScore")]
    team_mean = summary[("team", "teamMeanProficiency")]
    team_sd = summary[("team", "teamSdProficiency")]
    team_range = summary[("team", "teamRangeProficiency")]
    pairwise = summary[("team", "meanPairwiseGap")]
    scores = np.asarray(
        [score for team in teams for score in team.scores], dtype=float
    )
    frequencies = Counter(scores)
    lower, upper, third_labels = descriptive_sd_thirds(teams)
    third_counts = Counter(third_labels.values())

    mean_sd_r = correlation_value(
        correlations, "teamMeanProficiency", "teamSdProficiency"
    )
    sd_range_r = correlation_value(
        correlations, "teamSdProficiency", "teamRangeProficiency"
    )
    sd_pairwise_r = correlation_value(
        correlations, "teamSdProficiency", "meanPairwiseGap"
    )
    mean_sd_rho = correlation_value(
        correlations,
        "teamMeanProficiency",
        "teamSdProficiency",
        "spearmanRho",
    )
    mean_sd_row = next(
        row
        for row in correlations
        if {str(row["metric1"]), str(row["metric2"])}
        == {"teamMeanProficiency", "teamSdProficiency"}
    )

    at_least_one_zero = sum(team.zero_count >= 1 for team in teams)
    at_least_two_zero = sum(team.zero_count >= 2 for team in teams)
    at_least_one_high = sum(team.high_count >= 1 for team in teams)
    zero_and_high = sum(
        team.zero_count >= 1 and team.high_count >= 1 for team in teams
    )
    range_at_least_60 = sum(team.team_range >= 60 for team in teams)
    range_at_most_30 = sum(team.team_range <= 30 for team in teams)
    top_gap_at_least_40 = sum(team.top_second_gap >= 40 for team in teams)
    identical = sum(team.team_range == 0 for team in teams)
    patterns = Counter(team.sorted_scores for team in teams)

    lowest_mean = min(teams, key=lambda team: team.team_mean)
    highest_mean = max(teams, key=lambda team: team.team_mean)
    minimum_sd = min(team.team_sd for team in teams)
    minimum_sd_teams = [
        team for team in teams if math.isclose(team.team_sd, minimum_sd)
    ]
    maximum_sd = max(team.team_sd for team in teams)
    maximum_sd_teams = [
        team for team in teams if math.isclose(team.team_sd, maximum_sd)
    ]
    maximum_pairwise = max(team.mean_pairwise_gap for team in teams)
    maximum_pairwise_teams = [
        team
        for team in teams
        if math.isclose(team.mean_pairwise_gap, maximum_pairwise)
    ]

    shapiro = stats.shapiro(scores)
    variance = variance_decomposition(teams)
    benchmark_lookup = {
        str(row["statistic"]): row for row in benchmark
    }
    benchmark_sd = benchmark_lookup["meanWithinTeamSd"]
    benchmark_range = benchmark_lookup["meanWithinTeamRange"]
    benchmark_correlation = benchmark_lookup["teamMeanSdCorrelation"]

    report = f"""# Individual proficiency distribution and team composition

## Data integrity and scope

This descriptive report uses **{len(teams)} rooms \u00d7 4 player slots =
{len(scores)} proficiency-score records** from
`outputs/proficiency_gap/analytic_team_data.csv`. There are no missing scores
or duplicate room IDs, and `{', '.join(forbidden_rooms)}` is absent. The four
stored composition metrics exactly match values recomputed from each room's
four scores. The source file was read only.

The analytic table does not retain participant IDs, so uniqueness of people
cannot be re-established from this file alone. It was established upstream
when the proficiency mapping was built.

## Assumptions and descriptive choices

No outcome model is fitted here. Scores are treated as comparable screening
game points, player-number columns are treated as unordered room-membership
slots, and rooms are the independent grouping units. Within-team SD is the
sample SD (`ddof = 1`). The score distribution is discrete and bounded, so
exact-value counts are more appropriate than a kernel density or a fitted
normal curve.

There are no externally validated cutoffs for "low," "medium," or "high"
proficiency similarity. Team SD is therefore retained as a continuous
composition measure. Sample-relative thirds are provided only as a descriptive
index and must not be described as randomized experimental conditions.

## Individual proficiency distribution

| Measure | Value |
|---|---:|
| Mean (SD) | {float(individual['mean']):.2f} ({float(individual['sd']):.2f}) |
| Median [Q1, Q3] | {float(individual['median']):.2f} [{float(individual['q1']):.2f}, {float(individual['q3']):.2f}] |
| Observed range | {float(individual['minimum']):.0f}\u2013{float(individual['maximum']):.0f} |
| Skewness | {float(individual['skewness']):.2f} |

The distribution is strongly floor-heavy and right-skewed:

- {frequencies[0.0]} of {len(scores)} scores ({100 * frequencies[0.0] / len(scores):.1f}%) are zero.
- {int(np.sum(scores <= 10))} ({100 * np.mean(scores <= 10):.1f}%) are 10 or below.
- {int(np.sum(scores <= 20))} ({100 * np.mean(scores <= 20):.1f}%) are 20 or below.
- {int(np.sum(scores >= 50))} ({100 * np.mean(scores >= 50):.1f}%) are 50 or above.
- The observed values are {', '.join(f'{value:g}' for value in sorted(frequencies))}; no score of 70 occurs.

A Shapiro-Wilk test rejects a normal description, *W* =
{shapiro.statistic:.3f}, *p* {p_apa(float(shapiro.pvalue))}. This is expected
for a discrete, bounded distribution and is not itself a data-quality failure.

## Team composition

| Team-level measure | Mean (SD) | Median [Q1, Q3] | Observed range |
|---|---:|---:|---:|
| Team mean | {float(team_mean['mean']):.2f} ({float(team_mean['sd']):.2f}) | {float(team_mean['median']):.2f} [{float(team_mean['q1']):.2f}, {float(team_mean['q3']):.2f}] | {float(team_mean['minimum']):.2f}\u2013{float(team_mean['maximum']):.2f} |
| Within-team SD | {float(team_sd['mean']):.2f} ({float(team_sd['sd']):.2f}) | {float(team_sd['median']):.2f} [{float(team_sd['q1']):.2f}, {float(team_sd['q3']):.2f}] | {float(team_sd['minimum']):.2f}\u2013{float(team_sd['maximum']):.2f} |
| Within-team range | {float(team_range['mean']):.2f} ({float(team_range['sd']):.2f}) | {float(team_range['median']):.2f} [{float(team_range['q1']):.2f}, {float(team_range['q3']):.2f}] | {float(team_range['minimum']):.0f}\u2013{float(team_range['maximum']):.0f} |
| Mean pairwise gap | {float(pairwise['mean']):.2f} ({float(pairwise['sd']):.2f}) | {float(pairwise['median']):.2f} [{float(pairwise['q1']):.2f}, {float(pairwise['q3']):.2f}] | {float(pairwise['minimum']):.2f}\u2013{float(pairwise['maximum']):.2f} |

The realized rooms are predominantly mixed:

- {at_least_one_zero}/{len(teams)} ({100 * at_least_one_zero / len(teams):.1f}%) contain at least one zero score; {at_least_two_zero}/{len(teams)} contain at least two.
- {at_least_one_high}/{len(teams)} ({100 * at_least_one_high / len(teams):.1f}%) contain at least one score of 50 or above.
- {zero_and_high}/{len(teams)} ({100 * zero_and_high / len(teams):.1f}%) contain both a zero and a score of 50 or above.
- {range_at_least_60}/{len(teams)} ({100 * range_at_least_60 / len(teams):.1f}%) have a range of at least 60; only {range_at_most_30}/{len(teams)} have a range of 30 or less.
- {top_gap_at_least_40}/{len(teams)} teams have a top player at least 40 points above the second-highest player.
- No room has four identical scores ({identical} observed); there are {len(patterns)} distinct sorted compositions.

Composition extremes are:

- Lowest team mean: `{lowest_mean.room_id}` {score_list(lowest_mean)}, mean = {lowest_mean.team_mean:.1f}.
- Highest team mean: `{highest_mean.room_id}` {score_list(highest_mean)}, mean = {highest_mean.team_mean:.1f}.
- Smallest within-team SD: {', '.join(f'`{team.room_id}` {score_list(team)}' for team in minimum_sd_teams)}, SD = {minimum_sd:.2f}.
- Largest within-team SD: {', '.join(f'`{team.room_id}` {score_list(team)}' for team in maximum_sd_teams)}, SD = {maximum_sd:.2f}.
- Largest mean pairwise gap: {', '.join(f'`{team.room_id}` {score_list(team)}' for team in maximum_pairwise_teams)}, gap = {maximum_pairwise:.2f}.

## Dependence among composition measures

Team mean and team SD are strongly related, Pearson *r* =
{mean_sd_r:.3f}, *p* {p_apa(float(mean_sd_row['pearsonP']))}; Spearman
\u03c1 = {mean_sd_rho:.3f}. This dependence is partly expected from the
bounded, floor-heavy score distribution: rooms with very low means have
little mathematical room for a large SD.

The alternative gap metrics are nearly redundant:

- Team SD versus range: *r* = {sd_range_r:.3f}.
- Team SD versus mean pairwise gap: *r* = {sd_pairwise_r:.3f}.

Consequently, team mean should remain a covariate when estimating a
proficiency-gap association, and SD, range, and mean pairwise gap should not
be entered together in the same small-sample model. Team SD is the most
conventional continuous primary metric; range and pairwise gap are suitable
as separate sensitivity definitions.

## Descriptive grouping, if a table requires categories

Empirical team-SD thirds use cutpoints {lower:.2f} and {upper:.2f}, producing:

- Lower sample third: {third_counts['lower_sample_third']} rooms.
- Middle sample third: {third_counts['middle_sample_third']} rooms.
- Upper sample third: {third_counts['upper_sample_third']} rooms.

These labels indicate relative position in this sample only. They do not mean
that the lower-third teams are substantively homogeneous, and they should not
replace continuous SD in the primary analysis.

## Random-assignment benchmark

The one-way grouping ICC is {variance['iccOneWay']:.3f}. A negative sample ICC
indicates no positive proficiency clustering and is conventionally interpreted
as approximately zero rather than as a meaningful negative population
correlation.

In {int(benchmark_sd['repetitions']):,} seeded random regroupings of the same
{len(scores)} scores into {len(teams)} rooms of four:

- Observed mean team SD = {float(benchmark_sd['observed']):.2f}; permutation mean = {float(benchmark_sd['permutationMean']):.2f}, two-sided *p* = {float(benchmark_sd['twoSidedCenteredP']):.3f}.
- Observed mean team range = {float(benchmark_range['observed']):.2f}; permutation mean = {float(benchmark_range['permutationMean']):.2f}, two-sided *p* = {float(benchmark_range['twoSidedCenteredP']):.3f}.
- Observed team-mean/SD correlation = {float(benchmark_correlation['observed']):.3f}; permutation mean = {float(benchmark_correlation['permutationMean']):.3f}, two-sided *p* = {float(benchmark_correlation['twoSidedCenteredP']):.3f}.

There is no decisive departure from unrestricted random regrouping at
\u03b1 = .05. This benchmark is not proof of successful randomization and assumes
there were no assignment blocks or constraints beyond four people per room.

## Figures

- [Individual distribution and metric dependence](figures/fig_proficiency_distribution_and_dependence.pdf)
  ([600-dpi PNG](figures/fig_proficiency_distribution_and_dependence.png))
- [All 29 team compositions](figures/fig_team_compositions.pdf)
  ([600-dpi PNG](figures/fig_team_compositions.png))

## Reproducibility

Run from the repository root:

```bash
python3 -m pip install -r requirements-proficiency-gap.txt
python3 scripts/summarize_proficiency_composition.py --overwrite
```

`run_metadata.json` records the software versions, source hash, seed, and
permutation count. `individual_proficiency_long.csv` and
`team_composition.csv` contain the complete derived records used here.
"""
    path.write_text(report, encoding="utf-8")


def write_outputs(
    teams: Sequence[TeamComposition],
    summaries: Sequence[dict[str, object]],
    frequency: Sequence[dict[str, object]],
    correlations: Sequence[dict[str, object]],
    benchmark: Sequence[dict[str, object]],
    paths: dict[str, Path],
) -> None:
    individual_rows = [
        {
            "roomId": team.room_id,
            "playerSlot": player_number,
            "proficiencyScore": score,
        }
        for team in teams
        for player_number, score in enumerate(team.scores, start=1)
    ]
    write_dict_rows(paths["individual_long"], individual_rows)
    write_dict_rows(paths["frequency"], frequency)
    write_dict_rows(paths["summary"], summaries)
    write_dict_rows(paths["composition"], team_composition_rows(teams))
    write_dict_rows(paths["correlations"], correlations)
    write_dict_rows(paths["randomization"], benchmark)

    score_values = np.asarray(
        [score for team in teams for score in team.scores], dtype=float
    )
    diagnostics = {
        "nRooms": len(teams),
        "scoresPerRoom": 4,
        "nScoreRecords": int(score_values.size),
        "missingScores": 0,
        "duplicateRoomIds": 0,
        "storedMetricsMatchRecomputed": True,
        "observedScoreValues": sorted(set(score_values.tolist())),
        "scoreOf70Observed": bool(np.any(score_values == 70)),
        "normalityWarning": (
            "Individual scores are discrete, bounded, floor-heavy, and "
            "not normally distributed; exact-value counts are reported."
        ),
        "identityCaveat": (
            "The analytic table contains player slots but not participant IDs; "
            "person-level uniqueness is an upstream validation."
        ),
    }
    paths["diagnostics"].write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Analytic team CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Derived output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--expected-room-count",
        type=int,
        default=DEFAULT_EXPECTED_ROOM_COUNT,
        help=(
            "Required number of analytic rooms "
            f"(default: {DEFAULT_EXPECTED_ROOM_COUNT})"
        ),
    )
    parser.add_argument(
        "--forbid-room",
        action="append",
        default=list(DEFAULT_FORBIDDEN_ROOMS),
        help=(
            "Room that must be absent; repeat to add checks "
            f"(default: {', '.join(DEFAULT_FORBIDDEN_ROOMS)})"
        ),
    )
    parser.add_argument(
        "--permutation-reps",
        type=int,
        default=DEFAULT_PERMUTATION_REPS,
        help=(
            "Random-regrouping repetitions "
            f"(default: {DEFAULT_PERMUTATION_REPS})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random-regrouping seed (default: {DEFAULT_SEED})",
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
    if args.expected_room_count < 2:
        parser.error("--expected-room-count must be at least 2")
    if args.permutation_reps < 100:
        parser.error("--permutation-reps must be at least 100")
    if args.input.resolve() == args.output_dir.resolve():
        parser.error("--input and --output-dir must differ")

    paths = output_paths(args.output_dir)
    prepare_output_paths(paths, args.overwrite)
    source_hash_before = file_sha256(args.input)
    forbidden_rooms = sorted(set(args.forbid_room))

    teams = load_compositions(
        args.input,
        args.expected_room_count,
        set(forbidden_rooms),
    )
    summaries = summary_statistics(teams)
    frequency = score_frequency_rows(teams)
    correlations = correlation_rows(teams)
    benchmark = random_assignment_benchmark(
        teams,
        args.permutation_reps,
        args.seed,
    )

    write_outputs(
        teams,
        summaries,
        frequency,
        correlations,
        benchmark,
        paths,
    )
    make_figures(teams, frequency, correlations, paths)
    write_report(
        paths["report"],
        teams,
        summaries,
        correlations,
        benchmark,
        forbidden_rooms,
    )

    source_hash_after = file_sha256(args.input)
    if source_hash_before != source_hash_after:
        raise RuntimeError("The source analytic CSV changed during the run")

    metadata = {
        "analysis": "individual_proficiency_and_team_composition",
        "analysisVersion": "1.0.0",
        "command": (
            "python3 scripts/summarize_proficiency_composition.py --overwrite"
        ),
        "input": {
            "path": relative_path(args.input),
            "sha256": source_hash_before,
        },
        "outputDirectory": relative_path(args.output_dir),
        "expectedRoomCount": args.expected_room_count,
        "observedRoomCount": len(teams),
        "scoreRecords": 4 * len(teams),
        "forbiddenRooms": forbidden_rooms,
        "permutationRepetitions": args.permutation_reps,
        "seed": args.seed,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": package_version("matplotlib"),
            "platform": platform.platform(),
        },
        "sourceInputModified": False,
    }
    paths["metadata"].write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    individual = next(
        row
        for row in summaries
        if row["level"] == "individual"
        and row["measure"] == "proficiencyScore"
    )
    team_sd = next(
        row
        for row in summaries
        if row["measure"] == "teamSdProficiency"
    )
    print(f"Validated {len(teams)} rooms and {4 * len(teams)} score records.")
    print(
        "Individual proficiency: "
        f"M={float(individual['mean']):.2f}, "
        f"SD={float(individual['sd']):.2f}, "
        f"median={float(individual['median']):.2f}."
    )
    print(
        "Within-team SD: "
        f"M={float(team_sd['mean']):.2f}, "
        f"range={float(team_sd['minimum']):.2f}-"
        f"{float(team_sd['maximum']):.2f}."
    )
    print(f"Outputs: {relative_path(args.output_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
