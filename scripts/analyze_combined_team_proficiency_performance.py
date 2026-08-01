#!/usr/bin/env python3
"""Analyze team proficiency composition and team task performance.

This script combines the retained 0717 and 0723 proficiency mappings, excludes
room JM7dHcNmL, exactly joins retained rooms to their cohort-specific game
scores, describes individual proficiency and task-score distributions, and
fits complementary room-level and repeated-grid models.

The independent unit for proficiency/performance inference is the room. Grids
4 and 5 are the two main tasks. Grid 6 is a shorter practice task and is shown
descriptively and in a labeled sensitivity analysis; grids 8 and 9 are ignored.

Primary inference uses the room mean of grid-4 and grid-5 performance with HC3
heteroskedasticity-robust covariance. Repeated outcomes are additionally
analyzed with room-clustered CR1 OLS and a Gaussian random-intercept model fit
by restricted maximum likelihood (REML) using SciPy.

Usage:
    python3 scripts/analyze_combined_team_proficiency_performance.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import sys
from dataclasses import dataclass
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hri_team_proficiency_mpl_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import optimize, stats


DEFAULT_OUTPUT_DIR = Path("outputs/combined_team_proficiency_performance")
DEFAULT_BOOTSTRAP_REPS = 20_000
DEFAULT_PERMUTATION_REPS = 20_000
DEFAULT_SEED = 20_260_726
EXCLUDED_ROOM = "JM7dHcNmL"
MAIN_GRIDS = (4, 5)
DESCRIPTIVE_GRIDS = (4, 5, 6)

INPUTS = (
    {
        "cohort": "0717",
        "proficiency": Path(
            "datafiles/participant_exports0717final/"
            "retained_30_room_proficiency_mapping.csv"
        ),
        "performance": Path(
            "datafiles/participant_exports0717final/game_scores_main.csv"
        ),
        "exclude": (EXCLUDED_ROOM,),
    },
    {
        "cohort": "0723",
        "proficiency": Path(
            "outputs/participant_exports0723_validation/proficiency_mapping/"
            "retained_28_room_proficiency_mapping.csv"
        ),
        "performance": Path(
            "datafiles/participant_exports0723final/game_scores_main.csv"
        ),
        "exclude": (),
    },
)

ORDER_TO_SEQUENCE = {
    "grid order 1": (6, 9, 5, 8, 4),
    "grid order 2": (6, 9, 4, 8, 5),
}
ORDER_TO_LABEL = {
    "grid order 1": "5_then_4",
    "grid order 2": "4_then_5",
}


@dataclass
class OLSFit:
    name: str
    terms: tuple[str, ...]
    beta: np.ndarray
    standard_error: np.ndarray
    covariance: np.ndarray
    confidence_low: np.ndarray
    confidence_high: np.ndarray
    p_value: np.ndarray
    residuals: np.ndarray
    fitted: np.ndarray
    leverage: np.ndarray
    cooks_distance: np.ndarray
    n: int
    p: int
    df_resid: int
    inference_df: int
    r_squared: float
    adjusted_r_squared: float
    rmse: float
    aic: float
    bic: float
    covariance_type: str


@dataclass
class LMMFit:
    name: str
    terms: tuple[str, ...]
    beta: np.ndarray
    standard_error: np.ndarray
    covariance: np.ndarray
    confidence_low: np.ndarray
    confidence_high: np.ndarray
    p_value: np.ndarray
    random_intercept_variance: float
    residual_variance: float
    icc: float
    reml_log_likelihood: float
    n: int
    groups: int
    p: int
    df_approx: int
    converged: bool
    optimizer_message: str
    gradient_norm: float
    marginal_fitted: np.ndarray
    marginal_residuals: np.ndarray


def clean_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_columns(frame: pd.DataFrame, required: Iterable[str], path: Path) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")


def numeric_summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Summary input must be nonempty and finite")
    sd = float(array.std(ddof=1)) if array.size > 1 else math.nan
    sem = sd / math.sqrt(array.size) if array.size > 1 else math.nan
    critical = (
        float(stats.t.ppf(0.975, array.size - 1))
        if array.size > 1
        else math.nan
    )
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "sd": sd,
        "se": sem,
        "ci95Low": float(array.mean() - critical * sem),
        "ci95High": float(array.mean() + critical * sem),
        "median": float(np.median(array)),
        "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "skewness": (
            float(stats.skew(array, bias=False)) if array.size >= 3 else math.nan
        ),
    }


def parse_grid_sequence(value: object) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in clean_text(value).split(","))


def team_metrics(scores: Sequence[float]) -> dict[str, float]:
    values = np.asarray(scores, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Every team must have exactly four finite scores")
    pairwise = [
        abs(values[first] - values[second])
        for first in range(4)
        for second in range(first + 1, 4)
    ]
    return {
        "teamMeanProficiency": float(values.mean()),
        "teamSdProficiency": float(values.std(ddof=1)),
        "teamRangeProficiency": float(values.max() - values.min()),
        "teamMinProficiency": float(values.min()),
        "teamMaxProficiency": float(values.max()),
        "teamMedianProficiency": float(np.median(values)),
        "teamMeanPairwiseGap": float(np.mean(pairwise)),
        "teamZeroCount": int(np.sum(values == 0)),
    }


def validate_mapping(
    mapping: pd.DataFrame,
    path: Path,
    cohort: str,
) -> None:
    required = ["roomId", "gridOrder", "gridSequence"]
    for player in range(1, 5):
        required.extend(
            [
                f"player{player}ParticipantId",
                f"player{player}ProficiencyScore",
            ]
        )
    required.extend(
        [
            "teamMeanProficiency",
            "teamSdProficiency",
            "teamRangeProficiency",
        ]
    )
    ensure_columns(mapping, required, path)
    if mapping[required].isna().any().any():
        raise ValueError(f"{path} contains missing required values")
    if mapping["roomId"].astype(str).str.strip().duplicated().any():
        raise ValueError(f"{path} contains duplicate room IDs")
    for row_index, row in mapping.iterrows():
        room = clean_text(row["roomId"])
        order = clean_text(row["gridOrder"])
        if not room:
            raise ValueError(f"{path} row {row_index + 2} has blank roomId")
        if order not in ORDER_TO_SEQUENCE:
            raise ValueError(f"{path} room {room} has unexpected order {order!r}")
        if parse_grid_sequence(row["gridSequence"]) != ORDER_TO_SEQUENCE[order]:
            raise ValueError(f"{path} room {room} has an inconsistent sequence")
        ids = [
            clean_text(row[f"player{player}ParticipantId"])
            for player in range(1, 5)
        ]
        if any(not participant for participant in ids) or len(set(ids)) != 4:
            raise ValueError(f"{path} room {room} has invalid participant IDs")
        scores = [
            float(row[f"player{player}ProficiencyScore"])
            for player in range(1, 5)
        ]
        calculated = team_metrics(scores)
        for field in (
            "teamMeanProficiency",
            "teamSdProficiency",
            "teamRangeProficiency",
        ):
            if not math.isclose(
                calculated[field],
                float(row[field]),
                rel_tol=0,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    f"{path} room {room} has inconsistent stored {field}"
                )
        if any(score < 0 or score > 100 for score in scores):
            raise ValueError(f"{path} room {room} has out-of-range proficiency")
    participant_columns = [
        f"player{player}ParticipantId" for player in range(1, 5)
    ]
    participants = mapping[participant_columns].astype(str).stack()
    if participants.duplicated().any():
        duplicate = participants[participants.duplicated()].iloc[0]
        raise ValueError(
            f"{path} participant {duplicate} occurs in multiple slots/rooms"
        )


def validate_performance(
    performance: pd.DataFrame,
    path: Path,
) -> None:
    required = ["roomId", "grid", "timestamp", "duration", "score"]
    ensure_columns(performance, required, path)
    if performance[required].isna().any().any():
        raise ValueError(f"{path} contains missing required values")
    if performance.duplicated(["roomId", "grid"]).any():
        raise ValueError(f"{path} contains duplicate room-grid rows")
    if not np.isfinite(
        performance[["grid", "timestamp", "duration", "score"]].to_numpy(
            dtype=float
        )
    ).all():
        raise ValueError(f"{path} contains nonfinite numeric values")
    grids = performance["grid"].to_numpy(dtype=float)
    if not np.allclose(grids, np.round(grids), rtol=0, atol=0):
        raise ValueError(f"{path} contains non-integer grid identifiers")
    if (performance["duration"] <= 0).any() or (performance["score"] < 0).any():
        raise ValueError(f"{path} contains invalid duration or score")


def build_analysis_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[dict[str, object]],
]:
    individuals: list[dict[str, object]] = []
    teams: list[dict[str, object]] = []
    tasks: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []
    all_participants: set[str] = set()
    all_rooms: set[tuple[str, str]] = set()

    for specification in INPUTS:
        cohort = str(specification["cohort"])
        proficiency_path = Path(specification["proficiency"])
        performance_path = Path(specification["performance"])
        for path in (proficiency_path, performance_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required input does not exist: {path}")
        mapping_original = pd.read_csv(proficiency_path, dtype={"roomId": str})
        validate_mapping(mapping_original, proficiency_path, cohort)
        excluded = set(str(room) for room in specification["exclude"])
        present_exclusions = excluded.intersection(
            set(mapping_original["roomId"].astype(str))
        )
        if present_exclusions != excluded:
            raise ValueError(
                f"{proficiency_path} does not contain every requested exclusion"
            )
        mapping = mapping_original[
            ~mapping_original["roomId"].astype(str).isin(excluded)
        ].copy()

        performance = pd.read_csv(performance_path, dtype={"roomId": str})
        validate_performance(performance, performance_path)

        retained_rooms = set(mapping["roomId"].astype(str))
        score_rooms = set(performance["roomId"].astype(str))
        missing_score_rooms = sorted(retained_rooms.difference(score_rooms))
        game_only_rooms = sorted(score_rooms.difference(retained_rooms))
        if missing_score_rooms:
            raise ValueError(
                f"{cohort} retained rooms missing game scores: "
                + ", ".join(missing_score_rooms)
            )
        matched_scores = performance[
            performance["roomId"].astype(str).isin(retained_rooms)
        ].copy()
        expected_pairs = {
            (room, grid)
            for room in retained_rooms
            for grid in (4, 5, 6, 8, 9)
        }
        observed_pairs = set(
            zip(
                matched_scores["roomId"].astype(str),
                matched_scores["grid"].astype(int),
            )
        )
        if expected_pairs != observed_pairs:
            missing = sorted(expected_pairs.difference(observed_pairs))
            extra = sorted(observed_pairs.difference(expected_pairs))
            raise ValueError(
                f"{cohort} retained room-grid mismatch; missing={missing}, "
                f"extra={extra}"
            )

        cohort_participants: set[str] = set()
        for _, row in mapping.iterrows():
            room = clean_text(row["roomId"])
            key = (cohort, room)
            if key in all_rooms:
                raise ValueError(f"Duplicate cohort-room key: {key}")
            all_rooms.add(key)
            order = clean_text(row["gridOrder"])
            proficiency_scores = [
                float(row[f"player{player}ProficiencyScore"])
                for player in range(1, 5)
            ]
            metrics = team_metrics(proficiency_scores)
            room_scores = matched_scores[
                matched_scores["roomId"].astype(str) == room
            ].copy()
            observed_sequence = tuple(
                room_scores.sort_values(["timestamp", "grid"])["grid"]
                .astype(int)
                .tolist()
            )
            if observed_sequence != ORDER_TO_SEQUENCE[order]:
                raise ValueError(
                    f"{cohort} room {room} timestamp order "
                    f"{observed_sequence} does not match declared "
                    f"{ORDER_TO_SEQUENCE[order]}"
                )
            score_by_grid = {
                int(record["grid"]): float(record["score"])
                for _, record in room_scores.iterrows()
            }
            duration_by_grid = {
                int(record["grid"]): float(record["duration"])
                for _, record in room_scores.iterrows()
            }
            main_average = float(
                np.mean([score_by_grid[4], score_by_grid[5]])
            )
            rate_average = float(
                np.mean(
                    [
                        score_by_grid[grid]
                        / (duration_by_grid[grid] / 60_000.0)
                        for grid in MAIN_GRIDS
                    ]
                )
            )
            team_row: dict[str, object] = {
                "cohort": cohort,
                "roomId": room,
                "gridOrder": order,
                "mainTaskSequence": ORDER_TO_LABEL[order],
                "sequence5Then4": int(order == "grid order 1"),
                **metrics,
                "grid4Score": score_by_grid[4],
                "grid5Score": score_by_grid[5],
                "grid6PracticeScore": score_by_grid[6],
                "grid4DurationMs": duration_by_grid[4],
                "grid5DurationMs": duration_by_grid[5],
                "mainPerformanceMean": main_average,
                "mainPerformanceRatePerMinuteMean": rate_average,
                "grid4MinusGrid5": score_by_grid[4] - score_by_grid[5],
            }
            for player in range(1, 5):
                participant = clean_text(row[f"player{player}ParticipantId"])
                proficiency = float(
                    row[f"player{player}ProficiencyScore"]
                )
                if participant in all_participants:
                    raise ValueError(
                        f"Participant {participant} appears across cohorts/rooms"
                    )
                all_participants.add(participant)
                cohort_participants.add(participant)
                individuals.append(
                    {
                        "cohort": cohort,
                        "roomId": room,
                        "playerSlot": player,
                        "participantId": participant,
                        "proficiencyScore": proficiency,
                        "sourceProficiencyFile": str(proficiency_path),
                    }
                )
                team_row[f"player{player}ParticipantId"] = participant
                team_row[f"player{player}ProficiencyScore"] = proficiency
            teams.append(team_row)

            for _, record in room_scores.iterrows():
                grid = int(record["grid"])
                if grid not in DESCRIPTIVE_GRIDS:
                    continue
                if grid == 6:
                    task_type = "practice"
                    task_position = "practice"
                    second_task = 0
                else:
                    task_type = "main"
                    if order == "grid order 1":
                        first_grid = 5
                    else:
                        first_grid = 4
                    second_task = int(grid != first_grid)
                    task_position = "second" if second_task else "first"
                tasks.append(
                    {
                        "cohort": cohort,
                        "roomId": room,
                        "gridOrder": order,
                        "mainTaskSequence": ORDER_TO_LABEL[order],
                        "sequence5Then4": int(order == "grid order 1"),
                        "grid": grid,
                        "taskType": task_type,
                        "taskPosition": task_position,
                        "secondMainTask": second_task,
                        "timestamp": int(record["timestamp"]),
                        "durationMs": int(record["duration"]),
                        "durationMinutes": float(record["duration"]) / 60_000.0,
                        "score": float(record["score"]),
                        "scorePerMinute": float(record["score"])
                        / (float(record["duration"]) / 60_000.0),
                        **metrics,
                    }
                )

        audits.append(
            {
                "cohort": cohort,
                "proficiencyFile": str(proficiency_path),
                "performanceFile": str(performance_path),
                "mappingRowsBeforeExclusion": int(len(mapping_original)),
                "requestedExcludedRooms": "|".join(sorted(excluded)),
                "mappingRowsAfterExclusion": int(len(mapping)),
                "uniqueRetainedRooms": int(len(retained_rooms)),
                "uniqueRetainedParticipants": int(len(cohort_participants)),
                "gameFileRows": int(len(performance)),
                "gameFileRooms": int(performance["roomId"].nunique()),
                "matchedRooms": int(
                    len(retained_rooms.intersection(score_rooms))
                ),
                "unmatchedRetainedRooms": len(missing_score_rooms),
                "gameOnlyRooms": len(game_only_rooms),
                "matchedRowsAllFiveGrids": int(len(matched_scores)),
                "matchedRowsGrids4to6": int(
                    matched_scores["grid"].isin(DESCRIPTIVE_GRIDS).sum()
                ),
                "matchedRowsMainGrids4and5": int(
                    matched_scores["grid"].isin(MAIN_GRIDS).sum()
                ),
                "gameOnlyRoomIds": "|".join(game_only_rooms),
            }
        )

    individual_frame = pd.DataFrame(individuals).sort_values(
        ["cohort", "roomId", "playerSlot"]
    )
    team_frame = pd.DataFrame(teams).sort_values(["cohort", "roomId"])
    task_frame = pd.DataFrame(tasks).sort_values(
        ["cohort", "roomId", "timestamp"]
    )
    if (len(individual_frame), len(team_frame), len(task_frame)) != (228, 57, 171):
        raise ValueError(
            "Unexpected combined dimensions: "
            f"{len(individual_frame)}, {len(team_frame)}, {len(task_frame)}"
        )
    if team_frame["roomId"].duplicated().any():
        raise ValueError("Room IDs unexpectedly overlap across cohorts")

    grid_means = {
        grid: float(
            task_frame.loc[task_frame["grid"] == grid, "score"].mean()
        )
        for grid in MAIN_GRIDS
    }
    grid_sds = {
        grid: float(
            task_frame.loc[task_frame["grid"] == grid, "score"].std(ddof=1)
        )
        for grid in MAIN_GRIDS
    }
    for grid in MAIN_GRIDS:
        team_frame[f"grid{grid}ScoreZ"] = (
            team_frame[f"grid{grid}Score"] - grid_means[grid]
        ) / grid_sds[grid]
    team_frame["mainPerformanceGridStandardizedMean"] = team_frame[
        ["grid4ScoreZ", "grid5ScoreZ"]
    ].mean(axis=1)

    standardize_fields = [
        "teamMeanProficiency",
        "teamSdProficiency",
        "teamRangeProficiency",
        "teamMinProficiency",
        "teamMaxProficiency",
        "teamMeanPairwiseGap",
        "teamZeroCount",
        "grid6PracticeScore",
    ]
    for field in standardize_fields:
        mean = float(team_frame[field].mean())
        sd = float(team_frame[field].std(ddof=1))
        if not sd > 0:
            raise ValueError(f"Cannot standardize constant field {field}")
        team_frame[f"z{field[0].upper()}{field[1:]}"] = (
            team_frame[field] - mean
        ) / sd
    team_frame["meanBySdInteraction"] = (
        team_frame["zTeamMeanProficiency"]
        * team_frame["zTeamSdProficiency"]
    )
    team_frame["cohort0723"] = (team_frame["cohort"] == "0723").astype(int)

    enrichment_fields = [
        "zTeamMeanProficiency",
        "zTeamSdProficiency",
        "meanBySdInteraction",
        "cohort0723",
    ]
    task_frame = task_frame.merge(
        team_frame[["cohort", "roomId", *enrichment_fields]],
        on=["cohort", "roomId"],
        how="left",
        validate="many_to_one",
    )
    return individual_frame, team_frame, task_frame, audits


def design(
    frame: pd.DataFrame,
    terms: Sequence[str],
    require_full_rank: bool = True,
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for term in terms:
        if term == "Intercept":
            columns.append(np.ones(len(frame), dtype=float))
        else:
            values = frame[term].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Design term {term} contains nonfinite values")
            columns.append(values)
    matrix = np.column_stack(columns)
    if (
        require_full_rank
        and np.linalg.matrix_rank(matrix) != matrix.shape[1]
    ):
        raise ValueError(f"Rank-deficient design for terms {terms}")
    return matrix


def fit_ols(
    name: str,
    y: Sequence[float],
    x: np.ndarray,
    terms: Sequence[str],
    covariance_type: str = "HC3",
    groups: Sequence[object] | None = None,
) -> OLSFit:
    outcome = np.asarray(y, dtype=float)
    n, p = x.shape
    if outcome.shape != (n,) or n <= p:
        raise ValueError(f"Invalid OLS dimensions for {name}")
    xtx_inverse = np.linalg.inv(x.T @ x)
    beta = xtx_inverse @ x.T @ outcome
    fitted = x @ beta
    residuals = outcome - fitted
    leverage = np.einsum("ij,jk,ik->i", x, xtx_inverse, x)
    df_resid = n - p
    mse = float(residuals @ residuals / df_resid)
    covariance_upper = covariance_type.upper()
    if covariance_upper == "HC3":
        adjusted = residuals / np.clip(1.0 - leverage, 1e-10, None)
        meat = x.T @ ((adjusted**2)[:, None] * x)
        covariance = xtx_inverse @ meat @ xtx_inverse
        inference_df = df_resid
    elif covariance_upper == "CLASSICAL":
        covariance = mse * xtx_inverse
        inference_df = df_resid
    elif covariance_upper == "CR1":
        if groups is None:
            raise ValueError("CR1 covariance requires group labels")
        group_array = np.asarray(groups)
        unique_groups = np.unique(group_array)
        group_count = len(unique_groups)
        if group_count <= 1:
            raise ValueError("CR1 needs multiple groups")
        meat = np.zeros((p, p), dtype=float)
        for group in unique_groups:
            mask = group_array == group
            score = x[mask].T @ residuals[mask]
            meat += np.outer(score, score)
        correction = (group_count / (group_count - 1)) * (
            (n - 1) / (n - p)
        )
        covariance = correction * xtx_inverse @ meat @ xtx_inverse
        inference_df = group_count - 1
    else:
        raise ValueError(f"Unknown covariance type: {covariance_type}")
    standard_error = np.sqrt(np.clip(np.diag(covariance), 0, None))
    statistic = beta / standard_error
    p_value = 2 * stats.t.sf(np.abs(statistic), inference_df)
    critical = float(stats.t.ppf(0.975, inference_df))
    confidence_low = beta - critical * standard_error
    confidence_high = beta + critical * standard_error
    total = float(np.sum((outcome - outcome.mean()) ** 2))
    residual_sum = float(residuals @ residuals)
    r_squared = 1 - residual_sum / total
    adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / df_resid
    sigma2_ml = max(residual_sum / n, np.finfo(float).tiny)
    log_likelihood = -0.5 * n * (
        math.log(2 * math.pi * sigma2_ml) + 1
    )
    cooks = (
        (residuals**2 / (p * mse))
        * leverage
        / np.clip((1 - leverage) ** 2, 1e-12, None)
    )
    return OLSFit(
        name=name,
        terms=tuple(terms),
        beta=beta,
        standard_error=standard_error,
        covariance=covariance,
        confidence_low=confidence_low,
        confidence_high=confidence_high,
        p_value=p_value,
        residuals=residuals,
        fitted=fitted,
        leverage=leverage,
        cooks_distance=cooks,
        n=n,
        p=p,
        df_resid=df_resid,
        inference_df=inference_df,
        r_squared=float(r_squared),
        adjusted_r_squared=float(adjusted_r_squared),
        rmse=float(math.sqrt(np.mean(residuals**2))),
        aic=float(2 * (p + 1) - 2 * log_likelihood),
        bic=float(math.log(n) * (p + 1) - 2 * log_likelihood),
        covariance_type=covariance_upper,
    )


def ols_coefficient_rows(
    fit: OLSFit,
    outcome: str,
    analysis_family: str,
    sample: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, term in enumerate(fit.terms):
        rows.append(
            {
                "analysisFamily": analysis_family,
                "model": fit.name,
                "sample": sample,
                "outcome": outcome,
                "term": term,
                "estimate": fit.beta[index],
                "standardError": fit.standard_error[index],
                "ci95Low": fit.confidence_low[index],
                "ci95High": fit.confidence_high[index],
                "pValue": fit.p_value[index],
                "covarianceType": fit.covariance_type,
                "nObservations": fit.n,
                "degreesFreedom": (
                    fit.inference_df
                ),
            }
        )
    return rows


def fit_random_intercept_lmm(
    name: str,
    y: Sequence[float],
    x: np.ndarray,
    terms: Sequence[str],
    groups: Sequence[object],
) -> LMMFit:
    """Fit a Gaussian random-intercept model by exact REML.

    For group g, V_g = residual_variance * I + random_variance * J.
    The two positive variance components are optimized on the log scale.
    """

    outcome = np.asarray(y, dtype=float)
    group_array = np.asarray(groups)
    unique_groups = np.unique(group_array)
    n, p = x.shape
    if outcome.shape != (n,) or n <= p:
        raise ValueError("Invalid LMM dimensions")
    group_indices = [np.flatnonzero(group_array == group) for group in unique_groups]
    if any(len(indices) < 2 for indices in group_indices):
        raise ValueError("Every LMM room must contribute repeated outcomes")

    def covariance_inverse_and_logdet(
        residual_variance: float,
        random_variance: float,
    ) -> tuple[np.ndarray, float]:
        inverse = np.zeros((n, n), dtype=float)
        logdet = 0.0
        for indices in group_indices:
            size = len(indices)
            denominator = residual_variance + size * random_variance
            block = (
                np.eye(size) / residual_variance
                - (random_variance / (residual_variance * denominator))
                * np.ones((size, size))
            )
            inverse[np.ix_(indices, indices)] = block
            logdet += (size - 1) * math.log(residual_variance)
            logdet += math.log(denominator)
        return inverse, logdet

    def objective(log_variances: np.ndarray) -> float:
        residual_variance, random_variance = np.exp(log_variances)
        inverse, logdet = covariance_inverse_and_logdet(
            residual_variance, random_variance
        )
        xtvi = x.T @ inverse
        information = xtvi @ x
        sign, logdet_information = np.linalg.slogdet(information)
        if sign <= 0:
            return float("inf")
        beta = np.linalg.solve(information, xtvi @ outcome)
        residual = outcome - x @ beta
        quadratic = float(residual.T @ inverse @ residual)
        return 0.5 * (
            logdet
            + logdet_information
            + quadratic
            + (n - p) * math.log(2 * math.pi)
        )

    total_variance = float(np.var(outcome, ddof=1))
    start_pairs = [
        (0.25 * total_variance, 0.75 * total_variance),
        (0.5 * total_variance, 0.5 * total_variance),
        (0.75 * total_variance, 0.25 * total_variance),
    ]
    lower = math.log(max(total_variance * 1e-8, 1e-8))
    upper = math.log(max(total_variance * 100, 1.0))
    results = [
        optimize.minimize(
            objective,
            np.log(np.asarray(start, dtype=float)),
            method="L-BFGS-B",
            bounds=[(lower, upper), (lower, upper)],
            options={"maxiter": 20_000, "ftol": 1e-12, "gtol": 1e-8},
        )
        for start in start_pairs
    ]
    result = min(results, key=lambda candidate: float(candidate.fun))
    residual_variance, random_variance = np.exp(result.x)
    inverse, _ = covariance_inverse_and_logdet(
        float(residual_variance), float(random_variance)
    )
    information = x.T @ inverse @ x
    covariance = np.linalg.inv(information)
    beta = covariance @ x.T @ inverse @ outcome
    standard_error = np.sqrt(np.clip(np.diag(covariance), 0, None))
    df_approx = max(len(unique_groups) - p, 1)
    statistic = beta / standard_error
    p_value = 2 * stats.t.sf(np.abs(statistic), df_approx)
    critical = float(stats.t.ppf(0.975, df_approx))
    fitted = x @ beta
    gradient_norm = (
        float(np.linalg.norm(result.jac))
        if getattr(result, "jac", None) is not None
        else math.nan
    )
    return LMMFit(
        name=name,
        terms=tuple(terms),
        beta=beta,
        standard_error=standard_error,
        covariance=covariance,
        confidence_low=beta - critical * standard_error,
        confidence_high=beta + critical * standard_error,
        p_value=p_value,
        random_intercept_variance=float(random_variance),
        residual_variance=float(residual_variance),
        icc=float(
            random_variance / (random_variance + residual_variance)
        ),
        reml_log_likelihood=float(-result.fun),
        n=n,
        groups=len(unique_groups),
        p=p,
        df_approx=df_approx,
        converged=bool(result.success),
        optimizer_message=str(result.message),
        gradient_norm=gradient_norm,
        marginal_fitted=fitted,
        marginal_residuals=outcome - fitted,
    )


def lmm_coefficient_rows(
    fit: LMMFit,
    outcome: str,
) -> list[dict[str, object]]:
    return [
        {
            "analysisFamily": "random_intercept_REML",
            "model": fit.name,
            "sample": f"{fit.groups} rooms x grids 4/5",
            "outcome": outcome,
            "term": term,
            "estimate": fit.beta[index],
            "standardError": fit.standard_error[index],
            "ci95Low": fit.confidence_low[index],
            "ci95High": fit.confidence_high[index],
            "pValue": fit.p_value[index],
            "inference": (
                f"simple conservative room-count t approximation with "
                f"{fit.df_approx} df (not Satterthwaite/Kenward-Roger); "
                "variance-component uncertainty not included"
            ),
            "nObservations": fit.n,
            "nRooms": fit.groups,
        }
        for index, term in enumerate(fit.terms)
    ]


def bootstrap_coefficients(
    frame: pd.DataFrame,
    outcome: str,
    terms: Sequence[str],
    reps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    strata = [
        stratum.index.to_numpy()
        for _, stratum in frame.groupby(
            ["cohort", "mainTaskSequence"], sort=True
        )
    ]
    estimates: list[np.ndarray] = []
    for _ in range(reps):
        sampled = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in strata]
        )
        bootstrap_frame = frame.loc[sampled]
        try:
            x = design(bootstrap_frame, terms)
            y = bootstrap_frame[outcome].to_numpy(dtype=float)
            beta = np.linalg.solve(x.T @ x, x.T @ y)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(beta).all():
            estimates.append(beta)
    if not estimates:
        raise RuntimeError("Every bootstrap replicate failed")
    return np.vstack(estimates), len(estimates)


def freedman_lane_test(
    y: Sequence[float],
    x_reduced: np.ndarray,
    x_full: np.ndarray,
    blocks: Sequence[object],
    reps: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    outcome = np.asarray(y, dtype=float)
    n = len(outcome)
    p_full = x_full.shape[1]
    q = p_full - x_reduced.shape[1]
    if q <= 0:
        raise ValueError("Full permutation model must add terms")

    projection_reduced = x_reduced @ np.linalg.inv(
        x_reduced.T @ x_reduced
    ) @ x_reduced.T
    projection_full = x_full @ np.linalg.inv(
        x_full.T @ x_full
    ) @ x_full.T
    residual_maker_reduced = np.eye(n) - projection_reduced
    residual_maker_full = np.eye(n) - projection_full
    fitted_reduced = projection_reduced @ outcome
    residual_reduced = outcome - fitted_reduced

    def f_statistic(vector: np.ndarray) -> float:
        rss_reduced = float(
            vector.T @ residual_maker_reduced @ vector
        )
        rss_full = float(vector.T @ residual_maker_full @ vector)
        return ((rss_reduced - rss_full) / q) / (rss_full / (n - p_full))

    observed = f_statistic(outcome)
    block_array = np.asarray(blocks)
    indices = [
        np.flatnonzero(block_array == block) for block in np.unique(block_array)
    ]
    permuted_residuals = np.empty((reps, n), dtype=float)
    for replicate in range(reps):
        permuted = residual_reduced.copy()
        for block_indices in indices:
            permuted[block_indices] = rng.permutation(
                residual_reduced[block_indices]
            )
        permuted_residuals[replicate] = permuted
    simulated = permuted_residuals + fitted_reduced[None, :]
    residuals_reduced = simulated @ residual_maker_reduced
    residuals_full = simulated @ residual_maker_full
    rss_reduced = np.einsum(
        "ij,ij->i", residuals_reduced, residuals_reduced
    )
    rss_full = np.einsum("ij,ij->i", residuals_full, residuals_full)
    statistics = ((rss_reduced - rss_full) / q) / (
        rss_full / (n - p_full)
    )
    p_value = (1 + int(np.sum(statistics >= observed - 1e-12))) / (
        reps + 1
    )
    return {
        "observedPartialF": observed,
        "numeratorDf": q,
        "denominatorDf": n - p_full,
        "permutationPValue": p_value,
        "permutationReps": reps,
    }


def leave_one_out_predictions(
    frame: pd.DataFrame,
    outcome: str,
    terms: Sequence[str],
) -> np.ndarray:
    predictions = np.empty(len(frame), dtype=float)
    for position in range(len(frame)):
        training = frame.drop(frame.index[position])
        testing = frame.iloc[[position]]
        x_train = design(training, terms)
        beta = np.linalg.solve(
            x_train.T @ x_train,
            x_train.T @ training[outcome].to_numpy(dtype=float),
        )
        predictions[position] = float(
            design(testing, terms, require_full_rank=False) @ beta
        )
    return predictions


def cross_validation_rows(
    frame: pd.DataFrame,
    outcome: str,
    model_terms: dict[str, tuple[str, ...]],
) -> list[dict[str, object]]:
    observed = frame[outcome].to_numpy(dtype=float)
    rows: list[dict[str, object]] = []
    baseline_rmse = math.nan
    predictions_by_model: dict[str, np.ndarray] = {}
    for name, terms in model_terms.items():
        predictions = leave_one_out_predictions(frame, outcome, terms)
        predictions_by_model[name] = predictions
        errors = observed - predictions
        rmse = float(math.sqrt(np.mean(errors**2)))
        if name == "covariates_only":
            baseline_rmse = rmse
        rows.append(
            {
                "model": name,
                "terms": " + ".join(terms),
                "nRooms": len(frame),
                "loocvRMSE": rmse,
                "loocvMAE": float(np.mean(np.abs(errors))),
                "observedPredictedCorrelation": float(
                    stats.pearsonr(observed, predictions)[0]
                ),
            }
        )
    for row in rows:
        row["rmseChangeVsCovariatesOnly"] = (
            float(row["loocvRMSE"]) - baseline_rmse
        )
        row["percentRmseChangeVsCovariatesOnly"] = 100 * (
            float(row["loocvRMSE"]) / baseline_rmse - 1
        )
    return rows


def wald_test(
    fit: OLSFit | LMMFit,
    tested_terms: Sequence[str],
    denominator_df: int | None = None,
) -> dict[str, float]:
    indices = [fit.terms.index(term) for term in tested_terms]
    beta = fit.beta[indices]
    covariance = fit.covariance[np.ix_(indices, indices)]
    statistic = float(beta.T @ np.linalg.inv(covariance) @ beta)
    q = len(indices)
    f_value = statistic / q
    default_df = (
        fit.inference_df if isinstance(fit, OLSFit) else fit.df_approx
    )
    inference_df = default_df if denominator_df is None else denominator_df
    p_value = float(stats.f.sf(f_value, q, inference_df))
    return {
        "waldChiSquare": statistic,
        "waldF": f_value,
        "numeratorDf": q,
        "denominatorDf": inference_df,
        "pValue": p_value,
    }


def linear_combination_row(
    fit: OLSFit | LMMFit,
    weights: dict[str, float],
    *,
    model_family: str,
    model: str,
    contrast_group: str,
    contrast_level: str,
    effect: str,
) -> dict[str, object]:
    contrast = np.zeros(len(fit.terms), dtype=float)
    for term, weight in weights.items():
        contrast[fit.terms.index(term)] = weight
    estimate = float(contrast @ fit.beta)
    variance = float(contrast @ fit.covariance @ contrast)
    standard_error = math.sqrt(max(variance, 0.0))
    degrees_freedom = (
        fit.inference_df if isinstance(fit, OLSFit) else fit.df_approx
    )
    statistic = estimate / standard_error
    p_value = float(
        2 * stats.t.sf(abs(statistic), degrees_freedom)
    )
    critical = float(stats.t.ppf(0.975, degrees_freedom))
    return {
        "modelFamily": model_family,
        "model": model,
        "contrastGroup": contrast_group,
        "contrastLevel": contrast_level,
        "effect": effect,
        "estimate": estimate,
        "standardError": standard_error,
        "ci95Low": estimate - critical * standard_error,
        "ci95High": estimate + critical * standard_error,
        "pValue": p_value,
        "degreesFreedom": degrees_freedom,
        "weights": " + ".join(
            f"{weight:g}*{term}" for term, weight in weights.items()
        ),
    }


def correlation_rows(
    team_frame: pd.DataFrame,
) -> list[dict[str, object]]:
    predictors = [
        "teamMeanProficiency",
        "teamSdProficiency",
        "teamRangeProficiency",
        "teamMinProficiency",
        "teamMaxProficiency",
    ]
    outcomes = [
        "mainPerformanceMean",
        "grid4Score",
        "grid5Score",
        "grid6PracticeScore",
    ]
    rows: list[dict[str, object]] = []
    for cohort_label, subset in [
        ("pooled", team_frame),
        *list(team_frame.groupby("cohort", sort=True)),
    ]:
        for predictor in predictors:
            for outcome in outcomes:
                x = subset[predictor].to_numpy(dtype=float)
                y = subset[outcome].to_numpy(dtype=float)
                pearson = stats.pearsonr(x, y)
                spearman = stats.spearmanr(x, y)
                rows.extend(
                    [
                        {
                            "sample": cohort_label,
                            "predictor": predictor,
                            "outcome": outcome,
                            "method": "Pearson",
                            "nRooms": len(subset),
                            "estimate": float(pearson[0]),
                            "pValue": float(pearson[1]),
                        },
                        {
                            "sample": cohort_label,
                            "predictor": predictor,
                            "outcome": outcome,
                            "method": "Spearman",
                            "nRooms": len(subset),
                            "estimate": float(spearman[0]),
                            "pValue": float(spearman[1]),
                        },
                    ]
                )
    return rows


def distribution_tables(
    individual_frame: pd.DataFrame,
    team_frame: pd.DataFrame,
    task_frame: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    individual_rows: list[dict[str, object]] = []
    for label, subset in [
        ("pooled", individual_frame),
        *list(individual_frame.groupby("cohort", sort=True)),
    ]:
        individual_rows.append(
            {
                "sample": label,
                "measure": "proficiencyScore",
                **numeric_summary(subset["proficiencyScore"]),
                "zeroCount": int((subset["proficiencyScore"] == 0).sum()),
                "zeroPercent": float(
                    100 * (subset["proficiencyScore"] == 0).mean()
                ),
            }
        )

    frequency = (
        individual_frame.groupby(["cohort", "proficiencyScore"])
        .size()
        .rename("count")
        .reset_index()
    )
    pooled_frequency = (
        individual_frame.groupby("proficiencyScore")
        .size()
        .rename("count")
        .reset_index()
        .assign(cohort="pooled")
    )
    frequency = pd.concat([pooled_frequency, frequency], ignore_index=True)
    frequency["percent"] = frequency.groupby("cohort")["count"].transform(
        lambda values: 100 * values / values.sum()
    )

    team_rows: list[dict[str, object]] = []
    team_measures = [
        "teamMeanProficiency",
        "teamSdProficiency",
        "teamRangeProficiency",
        "teamMinProficiency",
        "teamMaxProficiency",
        "teamMeanPairwiseGap",
        "teamZeroCount",
    ]
    for label, subset in [
        ("pooled", team_frame),
        *list(team_frame.groupby("cohort", sort=True)),
    ]:
        for measure in team_measures:
            team_rows.append(
                {
                    "sample": label,
                    "measure": measure,
                    **numeric_summary(subset[measure]),
                }
            )

    performance_rows: list[dict[str, object]] = []
    for (cohort, grid), subset in task_frame.groupby(
        ["cohort", "grid"], sort=True
    ):
        performance_rows.append(
            {
                "sample": cohort,
                "grid": int(grid),
                "taskType": "practice" if int(grid) == 6 else "main",
                "measure": "score",
                **numeric_summary(subset["score"]),
            }
        )
    for grid, subset in task_frame.groupby("grid", sort=True):
        performance_rows.append(
            {
                "sample": "pooled",
                "grid": int(grid),
                "taskType": "practice" if int(grid) == 6 else "main",
                "measure": "score",
                **numeric_summary(subset["score"]),
            }
        )

    return {
        "individual": pd.DataFrame(individual_rows),
        "frequency": frequency.sort_values(["cohort", "proficiencyScore"]),
        "team": pd.DataFrame(team_rows),
        "performance": pd.DataFrame(performance_rows).sort_values(
            ["sample", "grid"]
        ),
    }


def model_fit_row(fit: OLSFit, outcome: str) -> dict[str, object]:
    return {
        "model": fit.name,
        "outcome": outcome,
        "n": fit.n,
        "parameters": fit.p,
        "rSquared": fit.r_squared,
        "adjustedRSquared": fit.adjusted_r_squared,
        "rmse": fit.rmse,
        "aic": fit.aic,
        "bic": fit.bic,
        "covarianceType": fit.covariance_type,
    }


def p_text(value: float) -> str:
    if value < 0.001:
        return "< .001"
    return f"= {value:.3f}".replace("0.", ".")


def effect_text(
    fit: OLSFit | LMMFit,
    term: str,
    digits: int = 1,
) -> str:
    index = fit.terms.index(term)
    return (
        f"{fit.beta[index]:.{digits}f} "
        f"(95% CI [{fit.confidence_low[index]:.{digits}f}, "
        f"{fit.confidence_high[index]:.{digits}f}], "
        f"p {p_text(float(fit.p_value[index]))})"
    )


def coefficient_row_text(
    row: pd.Series,
    digits: int = 1,
) -> str:
    return (
        f"{float(row['estimate']):.{digits}f} "
        f"(95% CI [{float(row['ci95Low']):.{digits}f}, "
        f"{float(row['ci95High']):.{digits}f}], "
        f"p {p_text(float(row['pValue']))})"
    )


def bootstrap_text(
    bootstrap_frame: pd.DataFrame,
    term: str,
    digits: int = 1,
) -> str:
    row = bootstrap_frame.loc[bootstrap_frame["term"] == term].iloc[0]
    return (
        f"[{row['percentileCi95Low']:.{digits}f}, "
        f"{row['percentileCi95High']:.{digits}f}]"
    )


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10g")


def make_distribution_figure(
    individual_frame: pd.DataFrame,
    team_frame: pd.DataFrame,
    task_frame: pd.DataFrame,
    output_base: Path,
) -> None:
    colors = {"0717": "#1f77b4", "0723": "#d95f02"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))

    axis = axes[0, 0]
    score_levels = np.arange(0, 101, 10)
    width = 3.8
    for offset, cohort in [(-width / 2, "0717"), (width / 2, "0723")]:
        counts = (
            individual_frame[individual_frame["cohort"] == cohort][
                "proficiencyScore"
            ]
            .value_counts()
            .reindex(score_levels, fill_value=0)
        )
        axis.bar(
            score_levels + offset,
            counts,
            width=width,
            color=colors[cohort],
            alpha=0.82,
            label=cohort,
        )
    axis.set_xticks(score_levels)
    axis.set_xlabel("Individual screening proficiency score")
    axis.set_ylabel("Participants")
    axis.set_title("(a) Individual proficiency distribution", loc="left")
    axis.legend(title="Cohort", frameon=False)

    axis = axes[0, 1]
    for cohort, subset in team_frame.groupby("cohort", sort=True):
        axis.scatter(
            subset["teamMeanProficiency"],
            subset["teamSdProficiency"],
            s=48,
            alpha=0.8,
            color=colors[cohort],
            label=cohort,
            edgecolor="white",
            linewidth=0.5,
        )
    axis.set_xlabel("Team mean proficiency")
    axis.set_ylabel("Within-team proficiency SD")
    axis.set_title("(b) Observed composition support", loc="left")
    axis.legend(title="Cohort", frameon=False)

    rng = np.random.default_rng(971)
    axis = axes[1, 0]
    data = [
        task_frame.loc[task_frame["grid"] == grid, "score"].to_numpy()
        for grid in MAIN_GRIDS
    ]
    boxes = axis.boxplot(
        data,
        positions=[1, 2],
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    for patch, color in zip(boxes["boxes"], ["#4c78a8", "#f58518"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    for position, grid in enumerate(MAIN_GRIDS, start=1):
        subset = task_frame[task_frame["grid"] == grid]
        jitter = rng.normal(0, 0.055, len(subset))
        point_colors = subset["cohort"].map(colors)
        axis.scatter(
            position + jitter,
            subset["score"],
            c=point_colors,
            s=24,
            alpha=0.65,
            edgecolor="none",
        )
    axis.set_xticks([1, 2], ["Grid 4", "Grid 5"])
    axis.set_ylabel("Team performance score")
    axis.set_title("(c) Main-task performance", loc="left")

    axis = axes[1, 1]
    bins = np.arange(-7.5, 135, 15)
    for cohort, subset in task_frame[task_frame["grid"] == 6].groupby(
        "cohort", sort=True
    ):
        axis.hist(
            subset["score"],
            bins=bins,
            alpha=0.5,
            color=colors[cohort],
            label=cohort,
            edgecolor="white",
        )
    axis.set_xlabel("Grid 6 practice score")
    axis.set_ylabel("Teams")
    axis.set_title("(d) Practice-task performance", loc="left")
    axis.legend(title="Cohort", frameon=False)

    figure.suptitle(
        "Proficiency and task-performance distributions "
        "(57 teams; 228 participants)",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"))
    plt.close(figure)


def make_association_figure(
    team_frame: pd.DataFrame,
    additive_fit: OLSFit,
    interaction_fit: OLSFit,
    output_base: Path,
) -> None:
    colors = {"0717": "#1f77b4", "0723": "#d95f02"}
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    covariate_means = {
        "cohort0723": float(team_frame["cohort0723"].mean()),
        "sequence5Then4": float(team_frame["sequence5Then4"].mean()),
    }

    panels = [
        (
            "zTeamMeanProficiency",
            "Team mean proficiency (SD units)",
            "(a) Adjusted mean-proficiency association",
        ),
        (
            "zTeamSdProficiency",
            "Within-team proficiency SD (SD units)",
            "(b) Adjusted SD association",
        ),
    ]
    for axis, (field, xlabel, title) in zip(axes[:2], panels):
        for cohort, subset in team_frame.groupby("cohort", sort=True):
            axis.scatter(
                subset[field],
                subset["mainPerformanceMean"],
                color=colors[cohort],
                alpha=0.78,
                s=42,
                label=cohort,
                edgecolor="white",
                linewidth=0.4,
            )
        grid = np.linspace(
            float(team_frame[field].min()),
            float(team_frame[field].max()),
            150,
        )
        prediction_frame = pd.DataFrame(
            {
                "zTeamMeanProficiency": np.zeros_like(grid),
                "zTeamSdProficiency": np.zeros_like(grid),
                "cohort0723": np.full_like(
                    grid, covariate_means["cohort0723"]
                ),
                "sequence5Then4": np.full_like(
                    grid, covariate_means["sequence5Then4"]
                ),
            }
        )
        prediction_frame[field] = grid
        x_prediction = design(
            prediction_frame,
            additive_fit.terms,
            require_full_rank=False,
        )
        predicted = x_prediction @ additive_fit.beta
        variance = np.einsum(
            "ij,jk,ik->i",
            x_prediction,
            additive_fit.covariance,
            x_prediction,
        )
        critical = stats.t.ppf(0.975, additive_fit.df_resid)
        half_width = critical * np.sqrt(np.clip(variance, 0, None))
        axis.plot(grid, predicted, color="black", linewidth=2)
        axis.fill_between(
            grid,
            predicted - half_width,
            predicted + half_width,
            color="black",
            alpha=0.12,
            linewidth=0,
        )
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Mean Grid 4/5 team score")
        axis.set_title(title, loc="left")
    axes[0].legend(title="Cohort", frameon=False)

    axis = axes[2]
    sd_levels = [-1.0, 0.0, 1.0]
    line_colors = ["#3b528b", "#21918c", "#fde725"]
    for level, color in zip(sd_levels, line_colors):
        distances = (
            team_frame["zTeamSdProficiency"] - level
        ).abs()
        local_support = team_frame.loc[distances <= 0.45]
        if len(local_support) < 8:
            local_support = team_frame.loc[distances.nsmallest(12).index]
        mean_grid = np.linspace(
            float(local_support["zTeamMeanProficiency"].min()),
            float(local_support["zTeamMeanProficiency"].max()),
            150,
        )
        prediction_frame = pd.DataFrame(
            {
                "zTeamMeanProficiency": mean_grid,
                "zTeamSdProficiency": np.full_like(mean_grid, level),
                "meanBySdInteraction": mean_grid * level,
                "cohort0723": np.full_like(
                    mean_grid, covariate_means["cohort0723"]
                ),
                "sequence5Then4": np.full_like(
                    mean_grid, covariate_means["sequence5Then4"]
                ),
            }
        )
        x_prediction = design(
            prediction_frame,
            interaction_fit.terms,
            require_full_rank=False,
        )
        predicted = x_prediction @ interaction_fit.beta
        axis.plot(
            mean_grid,
            predicted,
            color=color,
            linewidth=2.2,
            label=f"Team SD z = {level:+.0f}",
        )
    axis.scatter(
        team_frame["zTeamMeanProficiency"],
        team_frame["mainPerformanceMean"],
        c=team_frame["zTeamSdProficiency"],
        cmap="viridis",
        alpha=0.5,
        s=34,
        edgecolor="none",
    )
    axis.set_xlabel("Team mean proficiency (SD units)")
    axis.set_ylabel("Predicted/observed mean score")
    axis.set_title(
        "(c) Mean × SD (curves restricted to local support)",
        loc="left",
        fontsize=10,
    )
    axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"))
    plt.close(figure)


def make_paired_performance_figure(
    team_frame: pd.DataFrame,
    output_base: Path,
) -> None:
    colors = {"0717": "#1f77b4", "0723": "#d95f02"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, sequence in zip(axes, ["4_then_5", "5_then_4"]):
        subset = team_frame[team_frame["mainTaskSequence"] == sequence]
        for _, row in subset.iterrows():
            if sequence == "4_then_5":
                values = [row["grid4Score"], row["grid5Score"]]
                labels = ["Grid 4 (first)", "Grid 5 (second)"]
            else:
                values = [row["grid5Score"], row["grid4Score"]]
                labels = ["Grid 5 (first)", "Grid 4 (second)"]
            axis.plot(
                [0, 1],
                values,
                color=colors[str(row["cohort"])],
                alpha=0.34,
                linewidth=1,
            )
            axis.scatter(
                [0, 1],
                values,
                color=colors[str(row["cohort"])],
                alpha=0.7,
                s=22,
            )
        axis.set_xticks([0, 1], labels)
        axis.set_ylabel("Team performance score")
        axis.set_title(
            f"{'Grid 4 → Grid 5' if sequence == '4_then_5' else 'Grid 5 → Grid 4'} "
            f"(n={len(subset)})",
            loc="left",
        )
    handles = [
        plt.Line2D([0], [0], color=colors[cohort], marker="o", label=cohort)
        for cohort in ("0717", "0723")
    ]
    axes[1].legend(handles=handles, title="Cohort", frameon=False)
    figure.suptitle("Within-team main-task performance by task sequence")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"))
    plt.close(figure)


def make_diagnostics_figure(
    team_frame: pd.DataFrame,
    fit: OLSFit,
    output_base: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    axis = axes[0, 0]
    axis.scatter(fit.fitted, fit.residuals, color="#35618d", alpha=0.75)
    axis.axhline(0, color="black", linewidth=1, linestyle="--")
    axis.set_xlabel("Fitted mean Grid 4/5 score")
    axis.set_ylabel("Residual")
    axis.set_title("(a) Residuals versus fitted", loc="left")

    axis = axes[0, 1]
    theoretical, ordered = stats.probplot(fit.residuals, dist="norm", fit=False)
    slope, intercept, _ = stats.probplot(
        fit.residuals, dist="norm", fit=True
    )[1]
    axis.scatter(theoretical, ordered, color="#35618d", alpha=0.75)
    xline = np.asarray([min(theoretical), max(theoretical)])
    axis.plot(xline, intercept + slope * xline, color="black", linewidth=1)
    axis.set_xlabel("Theoretical normal quantile")
    axis.set_ylabel("Ordered residual")
    axis.set_title("(b) Normal Q–Q", loc="left")

    axis = axes[1, 0]
    sizes = 30 + 900 * fit.cooks_distance / max(
        float(fit.cooks_distance.max()), 1e-12
    )
    axis.scatter(
        fit.leverage,
        fit.residuals / math.sqrt(np.mean(fit.residuals**2)),
        s=sizes,
        color="#d95f02",
        alpha=0.55,
        edgecolor="black",
        linewidth=0.3,
    )
    top = np.argsort(fit.cooks_distance)[-4:][::-1]
    influence_labels = []
    for rank, index in enumerate(top, start=1):
        axis.text(
            fit.leverage[index],
            fit.residuals[index] / fit.rmse,
            str(rank),
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
        )
        influence_labels.append(
            f"{rank}. {team_frame.iloc[index]['roomId']}"
        )
    axis.text(
        0.98,
        0.98,
        "Largest Cook's D\n" + "\n".join(influence_labels),
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#777777",
            "alpha": 0.88,
        },
    )
    axis.set_xlabel("Leverage")
    axis.set_ylabel("Residual / RMSE")
    axis.set_title("(c) Influence (area ∝ Cook's D)", loc="left")

    axis = axes[1, 1]
    support_scatter = axis.scatter(
        team_frame["zTeamMeanProficiency"],
        team_frame["zTeamSdProficiency"],
        c=team_frame["meanBySdInteraction"],
        cmap="coolwarm",
        s=42,
        alpha=0.8,
    )
    axis.set_xlabel("Team mean proficiency (z)")
    axis.set_ylabel("Team proficiency SD (z)")
    axis.set_title("(d) Interaction support", loc="left")
    colorbar = figure.colorbar(
        support_scatter,
        ax=axis,
        fraction=0.047,
        pad=0.04,
    )
    colorbar.set_label("Mean z × SD z")
    figure.tight_layout()
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"))
    plt.close(figure)


def make_coefficient_figure(
    coefficient_frame: pd.DataFrame,
    output_base: Path,
) -> None:
    selections = [
        (
            "additive_primary",
            "zTeamMeanProficiency",
            "Pooled mean (additive)",
        ),
        (
            "additive_primary",
            "zTeamSdProficiency",
            "Pooled SD (additive)",
        ),
        (
            "interaction_secondary",
            "meanBySdInteraction",
            "Pooled mean×SD (interaction)",
        ),
        ("cohort_0717_additive", "zTeamMeanProficiency", "0717 mean"),
        ("cohort_0717_additive", "zTeamSdProficiency", "0717 SD"),
        ("cohort_0723_additive", "zTeamMeanProficiency", "0723 mean"),
        ("cohort_0723_additive", "zTeamSdProficiency", "0723 SD"),
        ("grid4_interaction", "zTeamMeanProficiency", "Grid 4 mean"),
        ("grid4_interaction", "zTeamSdProficiency", "Grid 4 SD"),
        ("grid5_interaction", "zTeamMeanProficiency", "Grid 5 mean"),
        ("grid5_interaction", "zTeamSdProficiency", "Grid 5 SD"),
    ]
    rows = []
    for model, term, label in selections:
        match = coefficient_frame[
            (coefficient_frame["model"] == model)
            & (coefficient_frame["term"] == term)
        ]
        if len(match) == 1:
            rows.append((label, match.iloc[0]))
    figure, axis = plt.subplots(figsize=(8.5, 7))
    y_positions = np.arange(len(rows))[::-1]
    for y_position, (label, row) in zip(y_positions, rows):
        color = (
            "#1b9e77"
            if "mean" in label.lower() and "×" not in label
            else "#7570b3"
        )
        axis.errorbar(
            float(row["estimate"]),
            y_position,
            xerr=np.asarray(
                [
                    [
                        float(row["estimate"]) - float(row["ci95Low"]),
                        float(row["ci95High"]) - float(row["estimate"]),
                    ]
                ]
            ).T,
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3,
        )
    axis.axvline(0, color="black", linewidth=1, linestyle="--")
    axis.set_yticks(y_positions, [label for label, _ in rows])
    axis.set_xlabel("Score-point coefficient (95% robust CI)")
    axis.set_title(
        "Selected room-level proficiency coefficients", loc="left"
    )
    axis.grid(axis="x", color="#dddddd", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"))
    plt.close(figure)


def make_order_moderation_figure(
    order_effects: pd.DataFrame,
    sequence_joint_p: float,
    position_joint_p: float,
    output_base: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True)
    configurations = [
        (
            axes[0],
            "sequence_HC3_cohort_block",
            ["4_then_5", "5_then_4"],
            {"4_then_5": "#4c78a8", "5_then_4": "#f58518"},
            "(a) HC3 effects by task sequence",
            sequence_joint_p,
        ),
        (
            axes[1],
            "crossover_CR1_position",
            ["earlier", "later"],
            {"earlier": "#54a24b", "later": "#e45756"},
            "(b) Crossover CR1 effects by main-task position",
            position_joint_p,
        ),
    ]
    effect_order = [
        "team_mean",
        "team_sd",
        "mean_by_sd_interaction",
    ]
    effect_labels = [
        "Team mean",
        "Within-team SD",
        "Mean × SD",
    ]
    offsets = (-0.11, 0.11)
    for (
        axis,
        family,
        levels,
        colors,
        title,
        joint_p,
    ) in configurations:
        subset = order_effects[order_effects["modelFamily"] == family]
        for level, offset in zip(levels, offsets):
            level_rows = subset.set_index(["contrastLevel", "effect"])
            estimates = []
            lows = []
            highs = []
            for effect in effect_order:
                row = level_rows.loc[(level, effect)]
                estimates.append(float(row["estimate"]))
                lows.append(float(row["ci95Low"]))
                highs.append(float(row["ci95High"]))
            y_positions = np.arange(len(effect_order))[::-1] + offset
            estimates_array = np.asarray(estimates)
            x_errors = np.vstack(
                [
                    estimates_array - np.asarray(lows),
                    np.asarray(highs) - estimates_array,
                ]
            )
            axis.errorbar(
                estimates_array,
                y_positions,
                xerr=x_errors,
                fmt="o",
                color=colors[level],
                ecolor=colors[level],
                capsize=3,
                linewidth=1.6,
                label=level.replace("_then_", " → ").title(),
            )
        axis.axvline(0, color="black", linestyle="--", linewidth=1)
        axis.set_yticks(np.arange(len(effect_order))[::-1], effect_labels)
        axis.set_title(
            f"{title}\nJoint moderation p = {joint_p:.3f}",
            loc="left",
        )
        axis.set_xlabel("Performance-score coefficient (95% CI)")
        axis.grid(axis="x", color="#dddddd", linewidth=0.6)
        axis.legend(
            frameon=False,
            title="Sequence" if family.startswith("sequence_") else "Position",
        )
    figure.suptitle(
        "Does task order moderate proficiency–performance relationships?",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"))
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS
    )
    parser.add_argument(
        "--permutation-reps", type=int, default=DEFAULT_PERMUTATION_REPS
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    if arguments.bootstrap_reps < 1_000:
        raise ValueError("Use at least 1,000 bootstrap replicates")
    if arguments.permutation_reps < 1_000:
        raise ValueError("Use at least 1,000 permutation replicates")

    output_dir = arguments.output_dir
    marker = output_dir / "run_metadata.json"
    if marker.exists() and not arguments.overwrite:
        raise FileExistsError(
            f"{output_dir} already contains results; pass --overwrite"
        )
    for subdirectory in ("data", "tables", "models", "figures"):
        (output_dir / subdirectory).mkdir(parents=True, exist_ok=True)

    individual_frame, team_frame, task_frame, audits = build_analysis_data()
    main_task_frame = task_frame[task_frame["grid"].isin(MAIN_GRIDS)].copy()
    if len(main_task_frame) != 114:
        raise ValueError("Expected 114 main-task rows")
    team_frame["cohortBySequence"] = (
        team_frame["cohort0723"] * team_frame["sequence5Then4"]
    )
    team_frame["meanBySequence"] = (
        team_frame["zTeamMeanProficiency"]
        * team_frame["sequence5Then4"]
    )
    team_frame["sdBySequence"] = (
        team_frame["zTeamSdProficiency"]
        * team_frame["sequence5Then4"]
    )
    team_frame["meanSdBySequence"] = (
        team_frame["meanBySdInteraction"]
        * team_frame["sequence5Then4"]
    )

    distribution = distribution_tables(
        individual_frame, team_frame, task_frame
    )
    correlations = pd.DataFrame(correlation_rows(team_frame))

    write_csv(
        individual_frame,
        output_dir / "data/combined_individual_proficiency_long.csv",
    )
    write_csv(
        team_frame,
        output_dir / "data/combined_team_analysis.csv",
    )
    write_csv(
        task_frame,
        output_dir / "data/combined_task_scores_long_grids_4_5_6.csv",
    )
    write_csv(
        pd.DataFrame(audits),
        output_dir / "tables/room_matching_audit.csv",
    )
    matched_room_frame = team_frame[
        ["cohort", "roomId", "gridOrder", "mainTaskSequence"]
    ].copy()
    matched_room_frame["proficiencyRoomMatched"] = True
    matched_room_frame["performanceRoomMatched"] = True
    matched_room_frame["matchedGrids"] = "4|5|6|8|9"
    matched_room_frame["mainAnalysisGrids"] = "4|5"
    write_csv(
        matched_room_frame,
        output_dir / "tables/matched_room_ids.csv",
    )
    write_csv(
        distribution["individual"],
        output_dir / "tables/individual_proficiency_distribution.csv",
    )
    write_csv(
        distribution["frequency"],
        output_dir / "tables/individual_proficiency_frequencies.csv",
    )
    write_csv(
        distribution["team"],
        output_dir / "tables/team_composition_distribution.csv",
    )
    write_csv(
        distribution["performance"],
        output_dir / "tables/task_performance_distribution_by_grid.csv",
    )
    write_csv(
        correlations,
        output_dir / "tables/proficiency_performance_correlations.csv",
    )

    base_terms = ("Intercept", "cohort0723", "sequence5Then4")
    model_terms: dict[str, tuple[str, ...]] = {
        "unadjusted_mean": ("Intercept", "zTeamMeanProficiency"),
        "unadjusted_sd": ("Intercept", "zTeamSdProficiency"),
        "mean_only_adjusted": (
            "Intercept",
            "zTeamMeanProficiency",
            "cohort0723",
            "sequence5Then4",
        ),
        "sd_only_adjusted": (
            "Intercept",
            "zTeamSdProficiency",
            "cohort0723",
            "sequence5Then4",
        ),
        "additive_primary": (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "cohort0723",
            "sequence5Then4",
        ),
        "interaction_secondary": (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
            "cohort0723",
            "sequence5Then4",
        ),
    }
    team_fits: dict[str, OLSFit] = {}
    coefficient_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    for model_name, terms in model_terms.items():
        fit = fit_ols(
            model_name,
            team_frame["mainPerformanceMean"],
            design(team_frame, terms),
            terms,
            covariance_type="HC3",
        )
        team_fits[model_name] = fit
        coefficient_rows.extend(
            ols_coefficient_rows(
                fit,
                "mean grid-4/grid-5 score",
                "room_level_HC3",
                "57 pooled rooms",
            )
        )
        fit_rows.append(model_fit_row(fit, "mean grid-4/grid-5 score"))

    for cohort, subset in team_frame.groupby("cohort", sort=True):
        terms = (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "sequence5Then4",
        )
        name = f"cohort_{cohort}_additive"
        fit = fit_ols(
            name,
            subset["mainPerformanceMean"],
            design(subset, terms),
            terms,
            covariance_type="HC3",
        )
        team_fits[name] = fit
        coefficient_rows.extend(
            ols_coefficient_rows(
                fit,
                "mean grid-4/grid-5 score",
                "cohort_replication_HC3",
                f"{len(subset)} {cohort} rooms",
            )
        )
        fit_rows.append(model_fit_row(fit, "mean grid-4/grid-5 score"))

    for grid in MAIN_GRIDS:
        subset = team_frame.copy()
        subset["secondMainTaskForGrid"] = (
            subset["sequence5Then4"]
            if grid == 4
            else 1 - subset["sequence5Then4"]
        )
        terms = (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
            "cohort0723",
            "secondMainTaskForGrid",
        )
        name = f"grid{grid}_interaction"
        fit = fit_ols(
            name,
            subset[f"grid{grid}Score"],
            design(subset, terms),
            terms,
            covariance_type="HC3",
        )
        team_fits[name] = fit
        coefficient_rows.extend(
            ols_coefficient_rows(
                fit,
                f"grid-{grid} score",
                "grid_specific_HC3",
                "57 pooled rooms",
            )
        )
        fit_rows.append(model_fit_row(fit, f"grid-{grid} score"))

    grid_difference_terms = (
        "Intercept",
        "zTeamMeanProficiency",
        "zTeamSdProficiency",
        "meanBySdInteraction",
        "cohort0723",
        "sequence5Then4",
    )
    grid_difference_fit = fit_ols(
        "paired_grid_slope_heterogeneity",
        team_frame["grid4MinusGrid5"],
        design(team_frame, grid_difference_terms),
        grid_difference_terms,
        covariance_type="HC3",
    )
    team_fits[grid_difference_fit.name] = grid_difference_fit
    coefficient_rows.extend(
        ols_coefficient_rows(
            grid_difference_fit,
            "grid-4 minus grid-5 score",
            "paired_grid_difference_HC3",
            "57 pooled paired rooms",
        )
    )
    fit_rows.append(
        model_fit_row(
            grid_difference_fit, "grid-4 minus grid-5 score"
        )
    )
    grid_heterogeneity_test = wald_test(
        grid_difference_fit,
        [
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
        ],
    )

    heterogeneity_frame = team_frame.copy()
    heterogeneity_frame["meanByCohort"] = (
        heterogeneity_frame["zTeamMeanProficiency"]
        * heterogeneity_frame["cohort0723"]
    )
    heterogeneity_frame["sdByCohort"] = (
        heterogeneity_frame["zTeamSdProficiency"]
        * heterogeneity_frame["cohort0723"]
    )
    heterogeneity_terms = (
        "Intercept",
        "zTeamMeanProficiency",
        "zTeamSdProficiency",
        "cohort0723",
        "sequence5Then4",
        "meanByCohort",
        "sdByCohort",
    )
    heterogeneity_fit = fit_ols(
        "cohort_slope_heterogeneity",
        heterogeneity_frame["mainPerformanceMean"],
        design(heterogeneity_frame, heterogeneity_terms),
        heterogeneity_terms,
        covariance_type="HC3",
    )
    team_fits[heterogeneity_fit.name] = heterogeneity_fit
    coefficient_rows.extend(
        ols_coefficient_rows(
            heterogeneity_fit,
            "mean grid-4/grid-5 score",
            "cohort_heterogeneity_HC3",
            "57 pooled rooms",
        )
    )
    fit_rows.append(
        model_fit_row(heterogeneity_fit, "mean grid-4/grid-5 score")
    )
    heterogeneity_test = wald_test(
        heterogeneity_fit, ["meanByCohort", "sdByCohort"]
    )

    sequence_model_terms = {
        "sequence_moderated_additive": (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "cohort0723",
            "sequence5Then4",
            "meanBySequence",
            "sdBySequence",
        ),
        "sequence_moderated_mean_sd_interaction": (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
            "cohort0723",
            "sequence5Then4",
            "meanBySequence",
            "sdBySequence",
            "meanSdBySequence",
        ),
        "sequence_moderated_with_cohort_sequence_block": (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
            "cohort0723",
            "sequence5Then4",
            "cohortBySequence",
            "meanBySequence",
            "sdBySequence",
            "meanSdBySequence",
        ),
    }
    sequence_fits: dict[str, OLSFit] = {}
    sequence_coefficient_records: list[dict[str, object]] = []
    for model_name, fixed_terms in sequence_model_terms.items():
        sequence_fit = fit_ols(
            model_name,
            team_frame["mainPerformanceMean"],
            design(team_frame, fixed_terms),
            fixed_terms,
            covariance_type="HC3",
        )
        sequence_fits[model_name] = sequence_fit
        model_rows = ols_coefficient_rows(
            sequence_fit,
            "mean grid-4/grid-5 score",
            "order_sequence_moderation_HC3",
            "57 pooled rooms",
        )
        sequence_coefficient_records.extend(model_rows)
        coefficient_rows.extend(model_rows)
        fit_rows.append(
            model_fit_row(
                sequence_fit, "mean grid-4/grid-5 score"
            )
        )
    sequence_additive_test = wald_test(
        sequence_fits["sequence_moderated_additive"],
        ["meanBySequence", "sdBySequence"],
    )
    sequence_full_test = wald_test(
        sequence_fits["sequence_moderated_mean_sd_interaction"],
        ["meanBySequence", "sdBySequence", "meanSdBySequence"],
    )
    sequence_block_test = wald_test(
        sequence_fits[
            "sequence_moderated_with_cohort_sequence_block"
        ],
        ["meanBySequence", "sdBySequence", "meanSdBySequence"],
    )
    standardized_sequence_fit = fit_ols(
        "sequence_moderation_grid_standardized_outcome",
        team_frame["mainPerformanceGridStandardizedMean"],
        design(
            team_frame,
            sequence_model_terms[
                "sequence_moderated_with_cohort_sequence_block"
            ],
        ),
        sequence_model_terms[
            "sequence_moderated_with_cohort_sequence_block"
        ],
        covariance_type="HC3",
    )
    standardized_sequence_rows = ols_coefficient_rows(
        standardized_sequence_fit,
        "mean within-grid-standardized Grid-4/Grid-5 score",
        "order_scale_sensitivity_HC3",
        "57 pooled rooms",
    )
    sequence_coefficient_records.extend(standardized_sequence_rows)
    coefficient_rows.extend(standardized_sequence_rows)
    fit_rows.append(
        model_fit_row(
            standardized_sequence_fit,
            "mean within-grid-standardized Grid-4/Grid-5 score",
        )
    )
    standardized_sequence_test = wald_test(
        standardized_sequence_fit,
        ["meanBySequence", "sdBySequence", "meanSdBySequence"],
    )

    main_task_frame["grid5Indicator"] = (
        main_task_frame["grid"] == 5
    ).astype(int)
    lmm_model_terms = {
        "random_intercept_mean_only": (
            "Intercept",
            "zTeamMeanProficiency",
            "cohort0723",
            "sequence5Then4",
            "grid5Indicator",
            "secondMainTask",
        ),
        "random_intercept_sd_only": (
            "Intercept",
            "zTeamSdProficiency",
            "cohort0723",
            "sequence5Then4",
            "grid5Indicator",
            "secondMainTask",
        ),
        "random_intercept_additive": (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "cohort0723",
            "sequence5Then4",
            "grid5Indicator",
            "secondMainTask",
        ),
        "random_intercept_interaction": (
            "Intercept",
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
            "cohort0723",
            "sequence5Then4",
            "grid5Indicator",
            "secondMainTask",
        ),
    }
    lmm_fits: dict[str, LMMFit] = {}
    lmm_coefficient_records: list[dict[str, object]] = []
    for model_name, model_fixed_terms in lmm_model_terms.items():
        mixed_fit = fit_random_intercept_lmm(
            model_name,
            main_task_frame["score"],
            design(main_task_frame, model_fixed_terms),
            model_fixed_terms,
            main_task_frame["roomId"],
        )
        if not mixed_fit.converged:
            raise RuntimeError(
                f"{model_name} did not converge: "
                + mixed_fit.optimizer_message
            )
        lmm_fits[model_name] = mixed_fit
        lmm_coefficient_records.extend(
            lmm_coefficient_rows(mixed_fit, "grid-4/grid-5 score")
        )
    lmm_fit = lmm_fits["random_intercept_interaction"]
    lmm_terms = lmm_model_terms["random_intercept_interaction"]
    lmm_x = design(main_task_frame, lmm_terms)

    cluster_fit = fit_ols(
        "repeated_grid_cluster_robust",
        main_task_frame["score"],
        lmm_x,
        lmm_terms,
        covariance_type="CR1",
        groups=main_task_frame["roomId"],
    )
    coefficient_rows.extend(
        ols_coefficient_rows(
            cluster_fit,
            "grid-4/grid-5 score",
            "repeated_grid_CR1",
            "57 rooms; 114 task rows",
        )
    )
    fit_rows.append(model_fit_row(cluster_fit, "grid-4/grid-5 score"))

    main_task_frame["meanBySecond"] = (
        main_task_frame["zTeamMeanProficiency"]
        * main_task_frame["secondMainTask"]
    )
    main_task_frame["sdBySecond"] = (
        main_task_frame["zTeamSdProficiency"]
        * main_task_frame["secondMainTask"]
    )
    main_task_frame["meanSdBySecond"] = (
        main_task_frame["meanBySdInteraction"]
        * main_task_frame["secondMainTask"]
    )
    main_task_frame["meanBySequence"] = (
        main_task_frame["zTeamMeanProficiency"]
        * main_task_frame["sequence5Then4"]
    )
    main_task_frame["sdBySequence"] = (
        main_task_frame["zTeamSdProficiency"]
        * main_task_frame["sequence5Then4"]
    )
    main_task_frame["meanSdBySequence"] = (
        main_task_frame["meanBySdInteraction"]
        * main_task_frame["sequence5Then4"]
    )
    main_task_frame["sequenceContrast"] = np.where(
        main_task_frame["sequence5Then4"] == 1, 0.5, -0.5
    )
    main_task_frame["gridContrast"] = np.where(
        main_task_frame["grid"] == 5, 0.5, -0.5
    )
    main_task_frame["positionContrast"] = np.where(
        main_task_frame["secondMainTask"] == 1, 0.5, -0.5
    )
    main_task_frame["cohortBySequenceContrast"] = (
        main_task_frame["cohort0723"]
        * main_task_frame["sequenceContrast"]
    )
    main_task_frame["cohortByGridContrast"] = (
        main_task_frame["cohort0723"]
        * main_task_frame["gridContrast"]
    )
    main_task_frame["cohortByPositionContrast"] = (
        main_task_frame["cohort0723"]
        * main_task_frame["positionContrast"]
    )
    for prefix, proficiency_term in (
        ("mean", "zTeamMeanProficiency"),
        ("sd", "zTeamSdProficiency"),
        ("meanSd", "meanBySdInteraction"),
    ):
        for suffix, context_term in (
            ("SequenceContrast", "sequenceContrast"),
            ("GridContrast", "gridContrast"),
            ("PositionContrast", "positionContrast"),
        ):
            main_task_frame[f"{prefix}By{suffix}"] = (
                main_task_frame[proficiency_term]
                * main_task_frame[context_term]
            )
    position_terms = (
        *lmm_terms,
        "meanBySecond",
        "sdBySecond",
        "meanSdBySecond",
    )
    position_x = design(main_task_frame, position_terms)
    position_lmm_fit = fit_random_intercept_lmm(
        "random_intercept_position_moderation",
        main_task_frame["score"],
        position_x,
        position_terms,
        main_task_frame["roomId"],
    )
    if not position_lmm_fit.converged:
        raise RuntimeError(
            "Position-moderated mixed model did not converge: "
            + position_lmm_fit.optimizer_message
        )
    lmm_fits[position_lmm_fit.name] = position_lmm_fit
    lmm_coefficient_records.extend(
        lmm_coefficient_rows(
            position_lmm_fit, "grid-4/grid-5 score"
        )
    )

    position_cluster_fit = fit_ols(
        "position_moderation_cluster_robust",
        main_task_frame["score"],
        position_x,
        position_terms,
        covariance_type="CR1",
        groups=main_task_frame["roomId"],
    )
    position_cluster_rows = ols_coefficient_rows(
        position_cluster_fit,
        "grid-4/grid-5 score",
        "task_position_moderation_CR1",
        "57 rooms; 114 task rows",
    )
    coefficient_rows.extend(position_cluster_rows)
    fit_rows.append(
        model_fit_row(
            position_cluster_fit, "grid-4/grid-5 score"
        )
    )
    position_moderation_test = wald_test(
        position_cluster_fit,
        ["meanBySecond", "sdBySecond", "meanSdBySecond"],
    )

    full_order_terms = (
        "Intercept",
        "zTeamMeanProficiency",
        "zTeamSdProficiency",
        "meanBySdInteraction",
        "cohort0723",
        "sequenceContrast",
        "gridContrast",
        "positionContrast",
        "cohortBySequenceContrast",
        "cohortByGridContrast",
        "cohortByPositionContrast",
        "meanBySequenceContrast",
        "sdBySequenceContrast",
        "meanSdBySequenceContrast",
        "meanByGridContrast",
        "sdByGridContrast",
        "meanSdByGridContrast",
        "meanByPositionContrast",
        "sdByPositionContrast",
        "meanSdByPositionContrast",
    )
    full_order_x = design(main_task_frame, full_order_terms)
    full_order_lmm_fit = fit_random_intercept_lmm(
        "random_intercept_full_order_moderation",
        main_task_frame["score"],
        full_order_x,
        full_order_terms,
        main_task_frame["roomId"],
    )
    if not full_order_lmm_fit.converged:
        raise RuntimeError(
            "Full order-moderated mixed model did not converge: "
            + full_order_lmm_fit.optimizer_message
        )
    lmm_fits[full_order_lmm_fit.name] = full_order_lmm_fit
    lmm_coefficient_records.extend(
        lmm_coefficient_rows(
            full_order_lmm_fit, "grid-4/grid-5 score"
        )
    )
    lmm_rows = pd.DataFrame(lmm_coefficient_records)

    full_order_cluster_fit = fit_ols(
        "full_order_moderation_cluster_robust",
        main_task_frame["score"],
        full_order_x,
        full_order_terms,
        covariance_type="CR1",
        groups=main_task_frame["roomId"],
    )
    full_order_cluster_rows = ols_coefficient_rows(
        full_order_cluster_fit,
        "grid-4/grid-5 score",
        "full_order_moderation_CR1",
        "57 rooms; 114 task rows",
    )
    coefficient_rows.extend(full_order_cluster_rows)
    fit_rows.append(
        model_fit_row(
            full_order_cluster_fit, "grid-4/grid-5 score"
        )
    )
    full_order_sequence_test = wald_test(
        full_order_cluster_fit,
        [
            "meanBySequenceContrast",
            "sdBySequenceContrast",
            "meanSdBySequenceContrast",
        ],
    )
    full_order_grid_test = wald_test(
        full_order_cluster_fit,
        [
            "meanByGridContrast",
            "sdByGridContrast",
            "meanSdByGridContrast",
        ],
    )
    full_order_position_test = wald_test(
        full_order_cluster_fit,
        [
            "meanByPositionContrast",
            "sdByPositionContrast",
            "meanSdByPositionContrast",
        ],
    )
    full_order_joint_test = wald_test(
        full_order_cluster_fit,
        [
            "meanBySequenceContrast",
            "sdBySequenceContrast",
            "meanSdBySequenceContrast",
            "meanByGridContrast",
            "sdByGridContrast",
            "meanSdByGridContrast",
            "meanByPositionContrast",
            "sdByPositionContrast",
            "meanSdByPositionContrast",
        ],
    )
    full_order_lmm_sequence_test = wald_test(
        full_order_lmm_fit,
        [
            "meanBySequenceContrast",
            "sdBySequenceContrast",
            "meanSdBySequenceContrast",
        ],
    )
    full_order_lmm_grid_test = wald_test(
        full_order_lmm_fit,
        [
            "meanByGridContrast",
            "sdByGridContrast",
            "meanSdByGridContrast",
        ],
    )
    full_order_lmm_position_test = wald_test(
        full_order_lmm_fit,
        [
            "meanByPositionContrast",
            "sdByPositionContrast",
            "meanSdByPositionContrast",
        ],
    )
    full_order_lmm_joint_test = wald_test(
        full_order_lmm_fit,
        [
            "meanBySequenceContrast",
            "sdBySequenceContrast",
            "meanSdBySequenceContrast",
            "meanByGridContrast",
            "sdByGridContrast",
            "meanSdByGridContrast",
            "meanByPositionContrast",
            "sdByPositionContrast",
            "meanSdByPositionContrast",
        ],
    )

    alternative_specs = [
        (
            "range_instead_of_sd",
            "mainPerformanceMean",
            (
                "Intercept",
                "zTeamMeanProficiency",
                "zTeamRangeProficiency",
                "cohort0723",
                "sequence5Then4",
            ),
            ["zTeamRangeProficiency"],
        ),
        (
            "pairwise_gap_instead_of_sd",
            "mainPerformanceMean",
            (
                "Intercept",
                "zTeamMeanProficiency",
                "zTeamMeanPairwiseGap",
                "cohort0723",
                "sequence5Then4",
            ),
            ["zTeamMeanPairwiseGap"],
        ),
        (
            "weakest_and_strongest_member",
            "mainPerformanceMean",
            (
                "Intercept",
                "zTeamMinProficiency",
                "zTeamMaxProficiency",
                "cohort0723",
                "sequence5Then4",
            ),
            ["zTeamMinProficiency", "zTeamMaxProficiency"],
        ),
        (
            "zero_burden_adjusted_for_mean",
            "mainPerformanceMean",
            (
                "Intercept",
                "zTeamMeanProficiency",
                "zTeamZeroCount",
                "cohort0723",
                "sequence5Then4",
            ),
            ["zTeamZeroCount"],
        ),
        (
            "grid_standardized_outcome",
            "mainPerformanceGridStandardizedMean",
            model_terms["interaction_secondary"],
            [
                "zTeamMeanProficiency",
                "zTeamSdProficiency",
                "meanBySdInteraction",
            ],
        ),
        (
            "score_rate_per_minute",
            "mainPerformanceRatePerMinuteMean",
            model_terms["interaction_secondary"],
            [
                "zTeamMeanProficiency",
                "zTeamSdProficiency",
                "meanBySdInteraction",
            ],
        ),
        (
            "adjust_for_grid6_practice",
            "mainPerformanceMean",
            (
                *model_terms["interaction_secondary"],
                "zGrid6PracticeScore",
            ),
            [
                "zTeamMeanProficiency",
                "zTeamSdProficiency",
                "meanBySdInteraction",
                "zGrid6PracticeScore",
            ],
        ),
        (
            "cohort_by_sequence_fixed_effect",
            "mainPerformanceMean",
            (
                *model_terms["interaction_secondary"],
                "cohortBySequence",
            ),
            [
                "zTeamMeanProficiency",
                "zTeamSdProficiency",
                "meanBySdInteraction",
                "cohortBySequence",
            ],
        ),
    ]
    alternative_rows: list[dict[str, object]] = []
    for name, outcome, terms, target_terms in alternative_specs:
        fit = fit_ols(
            name,
            team_frame[outcome],
            design(team_frame, terms),
            terms,
            covariance_type="HC3",
        )
        fit_rows.append(model_fit_row(fit, outcome))
        for row in ols_coefficient_rows(
            fit,
            outcome,
            "alternative_or_sensitivity_HC3",
            "57 pooled rooms",
        ):
            if row["term"] in target_terms:
                alternative_rows.append(row)

    bootstrap_seed, permutation_seed, order_bootstrap_seed = np.random.SeedSequence(
        arguments.seed
    ).spawn(3)
    bootstrap_rng = np.random.default_rng(bootstrap_seed)
    permutation_rng = np.random.default_rng(permutation_seed)
    order_bootstrap_rng = np.random.default_rng(order_bootstrap_seed)
    bootstrap_estimates, successful_bootstraps = bootstrap_coefficients(
        team_frame,
        "mainPerformanceMean",
        model_terms["interaction_secondary"],
        arguments.bootstrap_reps,
        bootstrap_rng,
    )
    bootstrap_rows = []
    for index, term in enumerate(model_terms["interaction_secondary"]):
        values = bootstrap_estimates[:, index]
        bootstrap_rows.append(
            {
                "model": "interaction_secondary",
                "term": term,
                "requestedReplicates": arguments.bootstrap_reps,
                "successfulReplicates": successful_bootstraps,
                "bootstrapMean": float(values.mean()),
                "bootstrapStandardError": float(values.std(ddof=1)),
                "percentileCi95Low": float(np.quantile(values, 0.025)),
                "percentileCi95High": float(np.quantile(values, 0.975)),
                "proportionPositive": float(np.mean(values > 0)),
                "resampling": "rooms within cohort x task-sequence strata",
            }
        )
    bootstrap_frame = pd.DataFrame(bootstrap_rows)

    blocks = (
        team_frame["cohort"].astype(str)
        + "_"
        + team_frame["mainTaskSequence"].astype(str)
    )
    y_main = team_frame["mainPerformanceMean"].to_numpy(dtype=float)
    permutation_specs = [
        (
            "mean_adjusted_for_sd",
            (
                "Intercept",
                "zTeamSdProficiency",
                "cohort0723",
                "sequence5Then4",
            ),
            model_terms["additive_primary"],
        ),
        (
            "sd_adjusted_for_mean",
            (
                "Intercept",
                "zTeamMeanProficiency",
                "cohort0723",
                "sequence5Then4",
            ),
            model_terms["additive_primary"],
        ),
        (
            "joint_mean_and_sd",
            base_terms,
            model_terms["additive_primary"],
        ),
        (
            "interaction_beyond_main_effects",
            model_terms["additive_primary"],
            model_terms["interaction_secondary"],
        ),
    ]
    permutation_rows = []
    for name, reduced_terms, full_terms in permutation_specs:
        result = freedman_lane_test(
            y_main,
            design(team_frame, reduced_terms),
            design(team_frame, full_terms),
            blocks,
            arguments.permutation_reps,
            permutation_rng,
        )
        permutation_rows.append(
            {
                "test": name,
                "reducedTerms": " + ".join(reduced_terms),
                "fullTerms": " + ".join(full_terms),
                "blocks": "cohort x task sequence",
                **result,
            }
        )
    permutation_frame = pd.DataFrame(permutation_rows)

    cv_terms = {
        "covariates_only": base_terms,
        "mean_only": model_terms["mean_only_adjusted"],
        "sd_only": model_terms["sd_only_adjusted"],
        "mean_plus_sd": model_terms["additive_primary"],
        "mean_by_sd_interaction": model_terms["interaction_secondary"],
    }
    cv_frame = pd.DataFrame(
        cross_validation_rows(
            team_frame, "mainPerformanceMean", cv_terms
        )
    )

    primary_fit = team_fits["additive_primary"]
    interaction_fit = team_fits["interaction_secondary"]
    leave_one_out_rows = []
    for position, (_, room) in enumerate(team_frame.iterrows()):
        subset = team_frame.drop(team_frame.index[position])
        fit = fit_ols(
            "interaction_secondary_leave_one_out",
            subset["mainPerformanceMean"],
            design(subset, model_terms["interaction_secondary"]),
            model_terms["interaction_secondary"],
            covariance_type="HC3",
        )
        leave_one_out_rows.append(
            {
                "omittedCohort": room["cohort"],
                "omittedRoomId": room["roomId"],
                "meanEstimate": fit.beta[
                    fit.terms.index("zTeamMeanProficiency")
                ],
                "sdEstimate": fit.beta[
                    fit.terms.index("zTeamSdProficiency")
                ],
                "interactionEstimate": fit.beta[
                    fit.terms.index("meanBySdInteraction")
                ],
                "interactionCi95Low": fit.confidence_low[
                    fit.terms.index("meanBySdInteraction")
                ],
                "interactionCi95High": fit.confidence_high[
                    fit.terms.index("meanBySdInteraction")
                ],
            }
        )
    leave_one_out_frame = pd.DataFrame(leave_one_out_rows)

    diagnostics_rows = []
    residuals = interaction_fit.residuals
    shapiro = stats.shapiro(residuals)
    auxiliary = fit_ols(
        "breusch_pagan_auxiliary",
        residuals**2,
        design(team_frame, model_terms["interaction_secondary"]),
        model_terms["interaction_secondary"],
        covariance_type="CLASSICAL",
    )
    bp_statistic = len(team_frame) * auxiliary.r_squared
    bp_df = len(model_terms["interaction_secondary"]) - 1
    bp_p = float(stats.chi2.sf(bp_statistic, bp_df))
    for term in (
        "zTeamMeanProficiency",
        "zTeamSdProficiency",
        "meanBySdInteraction",
        "cohort0723",
        "sequence5Then4",
    ):
        other_terms = [
            candidate
            for candidate in model_terms["interaction_secondary"]
            if candidate not in ("Intercept", term)
        ]
        target = team_frame[term].to_numpy(dtype=float)
        x_other = design(
            team_frame, ("Intercept", *other_terms)
        )
        beta = np.linalg.lstsq(x_other, target, rcond=None)[0]
        residual = target - x_other @ beta
        total = np.sum((target - target.mean()) ** 2)
        r2 = 1 - np.sum(residual**2) / total
        diagnostics_rows.append(
            {
                "diagnostic": "VIF",
                "termOrRoom": term,
                "value": float(1 / (1 - r2)),
                "reference": "Values above 5 merit attention",
            }
        )
    diagnostics_rows.extend(
        [
            {
                "diagnostic": "condition_number",
                "termOrRoom": "full interaction design",
                "value": float(
                    np.linalg.cond(
                        design(
                            team_frame,
                            model_terms["interaction_secondary"],
                        )
                    )
                ),
                "reference": "Computed on centered/scaled predictors",
            },
            {
                "diagnostic": "Shapiro_Wilk_p",
                "termOrRoom": "interaction model residuals",
                "value": float(shapiro.pvalue),
                "reference": "Diagnostic only; small-sample power is limited",
            },
            {
                "diagnostic": "Breusch_Pagan_p",
                "termOrRoom": "interaction model residuals",
                "value": bp_p,
                "reference": "HC3 inference does not require homoskedasticity",
            },
            {
                "diagnostic": "maximum_Cooks_D",
                "termOrRoom": str(
                    team_frame.iloc[
                        int(np.argmax(interaction_fit.cooks_distance))
                    ]["roomId"]
                ),
                "value": float(interaction_fit.cooks_distance.max()),
                "reference": f"Descriptive 4/N = {4 / len(team_frame):.4f}",
            },
            {
                "diagnostic": "maximum_leverage",
                "termOrRoom": str(
                    team_frame.iloc[
                        int(np.argmax(interaction_fit.leverage))
                    ]["roomId"]
                ),
                "value": float(interaction_fit.leverage.max()),
                "reference": (
                    "Descriptive 2p/N = "
                    f"{2 * interaction_fit.p / len(team_frame):.4f}"
                ),
            },
        ]
    )

    order_descriptive_rows: list[dict[str, object]] = []
    for (
        sequence_label,
        position_label,
        grid,
    ), subset in main_task_frame.groupby(
        ["mainTaskSequence", "taskPosition", "grid"],
        sort=True,
    ):
        order_descriptive_rows.append(
            {
                "summaryType": "sequence_position_grid",
                "sequence": sequence_label,
                "position": position_label,
                "grid": int(grid),
                "measure": "score",
                **numeric_summary(subset["score"]),
            }
        )
    for position_label, subset in main_task_frame.groupby(
        "taskPosition", sort=True
    ):
        order_descriptive_rows.append(
            {
                "summaryType": "position_pooled_across_grids",
                "sequence": "pooled",
                "position": position_label,
                "grid": "pooled",
                "measure": "score",
                **numeric_summary(subset["score"]),
            }
        )
    for sequence_label, subset in team_frame.groupby(
        "mainTaskSequence", sort=True
    ):
        for measure in (
            "teamMeanProficiency",
            "teamSdProficiency",
        ):
            order_descriptive_rows.append(
                {
                    "summaryType": "sequence_proficiency_balance",
                    "sequence": sequence_label,
                    "position": "not_applicable",
                    "grid": "not_applicable",
                    "measure": measure,
                    **numeric_summary(subset[measure]),
                }
            )
    order_team_frame = team_frame.copy()
    order_team_frame["firstMainTaskScore"] = np.where(
        order_team_frame["sequence5Then4"] == 1,
        order_team_frame["grid5Score"],
        order_team_frame["grid4Score"],
    )
    order_team_frame["secondMainTaskScore"] = np.where(
        order_team_frame["sequence5Then4"] == 1,
        order_team_frame["grid4Score"],
        order_team_frame["grid5Score"],
    )
    order_team_frame["secondMinusFirstScore"] = (
        order_team_frame["secondMainTaskScore"]
        - order_team_frame["firstMainTaskScore"]
    )
    order_team_frame["sequenceOrientation"] = np.where(
        order_team_frame["mainTaskSequence"] == "4_then_5",
        1.0,
        -1.0,
    )
    order_team_frame["cohortBySequenceOrientation"] = (
        order_team_frame["cohort0723"]
        * order_team_frame["sequenceOrientation"]
    )
    order_team_frame["meanBySequenceOrientation"] = (
        order_team_frame["zTeamMeanProficiency"]
        * order_team_frame["sequenceOrientation"]
    )
    order_team_frame["sdBySequenceOrientation"] = (
        order_team_frame["zTeamSdProficiency"]
        * order_team_frame["sequenceOrientation"]
    )
    order_team_frame["meanSdBySequenceOrientation"] = (
        order_team_frame["meanBySdInteraction"]
        * order_team_frame["sequenceOrientation"]
    )
    paired_order_terms = (
        "Intercept",
        "cohort0723",
        "sequenceOrientation",
        "cohortBySequenceOrientation",
        "zTeamMeanProficiency",
        "zTeamSdProficiency",
        "meanBySdInteraction",
        "meanBySequenceOrientation",
        "sdBySequenceOrientation",
        "meanSdBySequenceOrientation",
    )
    paired_order_fit = fit_ols(
        "paired_later_minus_earlier_decomposition",
        order_team_frame["secondMinusFirstScore"],
        design(order_team_frame, paired_order_terms),
        paired_order_terms,
        covariance_type="HC3",
    )
    paired_order_rows = ols_coefficient_rows(
        paired_order_fit,
        "later-minus-earlier main-task score",
        "paired_order_decomposition_HC3",
        "57 pooled rooms",
    )
    coefficient_rows.extend(paired_order_rows)
    fit_rows.append(
        model_fit_row(
            paired_order_fit, "later-minus-earlier main-task score"
        )
    )
    paired_position_test = wald_test(
        paired_order_fit,
        [
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
        ],
    )
    paired_grid_test = wald_test(
        paired_order_fit,
        [
            "meanBySequenceOrientation",
            "sdBySequenceOrientation",
            "meanSdBySequenceOrientation",
        ],
    )
    order_team_frame["firstMainTaskScoreGridZ"] = np.where(
        order_team_frame["sequence5Then4"] == 1,
        order_team_frame["grid5ScoreZ"],
        order_team_frame["grid4ScoreZ"],
    )
    order_team_frame["secondMainTaskScoreGridZ"] = np.where(
        order_team_frame["sequence5Then4"] == 1,
        order_team_frame["grid4ScoreZ"],
        order_team_frame["grid5ScoreZ"],
    )
    order_team_frame["secondMinusFirstScoreGridZ"] = (
        order_team_frame["secondMainTaskScoreGridZ"]
        - order_team_frame["firstMainTaskScoreGridZ"]
    )
    standardized_paired_order_fit = fit_ols(
        "paired_order_grid_standardized_outcome",
        order_team_frame["secondMinusFirstScoreGridZ"],
        design(order_team_frame, paired_order_terms),
        paired_order_terms,
        covariance_type="HC3",
    )
    standardized_paired_order_rows = ols_coefficient_rows(
        standardized_paired_order_fit,
        "later-minus-earlier within-grid-standardized score",
        "order_scale_sensitivity_HC3",
        "57 pooled rooms",
    )
    coefficient_rows.extend(standardized_paired_order_rows)
    fit_rows.append(
        model_fit_row(
            standardized_paired_order_fit,
            "later-minus-earlier within-grid-standardized score",
        )
    )
    standardized_paired_position_test = wald_test(
        standardized_paired_order_fit,
        [
            "zTeamMeanProficiency",
            "zTeamSdProficiency",
            "meanBySdInteraction",
        ],
    )
    standardized_paired_grid_test = wald_test(
        standardized_paired_order_fit,
        [
            "meanBySequenceOrientation",
            "sdBySequenceOrientation",
            "meanSdBySequenceOrientation",
        ],
    )
    (
        paired_order_bootstrap_estimates,
        successful_order_bootstraps,
    ) = bootstrap_coefficients(
        order_team_frame,
        "secondMinusFirstScore",
        paired_order_terms,
        arguments.bootstrap_reps,
        order_bootstrap_rng,
    )
    paired_order_bootstrap_rows: list[dict[str, object]] = []
    paired_bootstrap_targets = {
        "zTeamMeanProficiency": "later-minus-earlier mean slope",
        "zTeamSdProficiency": "later-minus-earlier SD slope",
        "meanBySdInteraction": (
            "later-minus-earlier mean-by-SD slope"
        ),
        "meanBySequenceOrientation": (
            "grid-5-minus-grid-4 mean slope"
        ),
        "sdBySequenceOrientation": (
            "grid-5-minus-grid-4 SD slope"
        ),
        "meanSdBySequenceOrientation": (
            "grid-5-minus-grid-4 mean-by-SD slope"
        ),
    }
    for term, estimand in paired_bootstrap_targets.items():
        index = paired_order_terms.index(term)
        values = paired_order_bootstrap_estimates[:, index]
        paired_order_bootstrap_rows.append(
            {
                "model": paired_order_fit.name,
                "term": term,
                "estimand": estimand,
                "requestedReplicates": arguments.bootstrap_reps,
                "successfulReplicates": successful_order_bootstraps,
                "bootstrapMean": float(values.mean()),
                "bootstrapStandardError": float(values.std(ddof=1)),
                "percentileCi95Low": float(
                    np.quantile(values, 0.025)
                ),
                "percentileCi95High": float(
                    np.quantile(values, 0.975)
                ),
                "proportionPositive": float(np.mean(values > 0)),
                "resampling": (
                    "rooms within cohort x task-sequence strata"
                ),
            }
        )
    paired_order_bootstrap_frame = pd.DataFrame(
        paired_order_bootstrap_rows
    )
    for sequence_label, subset in [
        ("pooled", order_team_frame),
        *list(
            order_team_frame.groupby(
                "mainTaskSequence", sort=True
            )
        ),
    ]:
        order_descriptive_rows.append(
            {
                "summaryType": "within_room_second_minus_first",
                "sequence": sequence_label,
                "position": "second_minus_first",
                "grid": "sequence_specific",
                "measure": "scoreDifference",
                **numeric_summary(subset["secondMinusFirstScore"]),
            }
        )
    order_descriptive_frame = pd.DataFrame(order_descriptive_rows)
    order_count_frame = (
        team_frame.groupby(
            ["cohort", "mainTaskSequence"], sort=True
        )
        .size()
        .rename("nRooms")
        .reset_index()
    )
    pooled_order_counts = (
        team_frame.groupby("mainTaskSequence", sort=True)
        .size()
        .rename("nRooms")
        .reset_index()
        .assign(cohort="pooled")
    )
    order_count_frame = pd.concat(
        [pooled_order_counts, order_count_frame],
        ignore_index=True,
    ).sort_values(["cohort", "mainTaskSequence"])

    effect_definitions = [
        (
            "team_mean",
            "zTeamMeanProficiency",
            "meanBySequence",
            "meanBySecond",
            "meanBySequenceContrast",
            "meanByGridContrast",
            "meanByPositionContrast",
            "meanBySequenceOrientation",
        ),
        (
            "team_sd",
            "zTeamSdProficiency",
            "sdBySequence",
            "sdBySecond",
            "sdBySequenceContrast",
            "sdByGridContrast",
            "sdByPositionContrast",
            "sdBySequenceOrientation",
        ),
        (
            "mean_by_sd_interaction",
            "meanBySdInteraction",
            "meanSdBySequence",
            "meanSdBySecond",
            "meanSdBySequenceContrast",
            "meanSdByGridContrast",
            "meanSdByPositionContrast",
            "meanSdBySequenceOrientation",
        ),
    ]
    order_effect_rows: list[dict[str, object]] = []
    sequence_full_fit = sequence_fits[
        "sequence_moderated_mean_sd_interaction"
    ]
    sequence_block_fit = sequence_fits[
        "sequence_moderated_with_cohort_sequence_block"
    ]
    for model_family, model_fit in (
        ("sequence_HC3", sequence_full_fit),
        ("sequence_HC3_cohort_block", sequence_block_fit),
    ):
        for level, sequence_value in (
            ("4_then_5", 0.0),
            ("5_then_4", 1.0),
        ):
            for (
                effect,
                base_term,
                sequence_term,
                _,
                _,
                _,
                _,
                _,
            ) in effect_definitions:
                order_effect_rows.append(
                    linear_combination_row(
                        model_fit,
                        {
                            base_term: 1.0,
                            sequence_term: sequence_value,
                        },
                        model_family=model_family,
                        model=model_fit.name,
                        contrast_group="task_sequence",
                        contrast_level=level,
                        effect=effect,
                    )
                )
    for (
        model_family,
        model_fit,
    ) in (
        ("position_only_CR1", position_cluster_fit),
        ("position_only_REML", position_lmm_fit),
    ):
        for level, second_value in (
            ("earlier", 0.0),
            ("later", 1.0),
        ):
            for (
                effect,
                base_term,
                _,
                second_term,
                _,
                _,
                _,
                _,
            ) in effect_definitions:
                order_effect_rows.append(
                    linear_combination_row(
                        model_fit,
                        {
                            base_term: 1.0,
                            second_term: second_value,
                        },
                        model_family=model_family,
                        model=model_fit.name,
                        contrast_group="task_position",
                        contrast_level=level,
                        effect=effect,
                    )
                )
    for model_family_prefix, model_fit in (
        ("crossover_CR1", full_order_cluster_fit),
        ("crossover_REML", full_order_lmm_fit),
    ):
        context_configurations = (
            (
                "sequence",
                (
                    ("4_then_5", -0.5),
                    ("5_then_4", 0.5),
                ),
                4,
            ),
            (
                "grid",
                (("grid_4", -0.5), ("grid_5", 0.5)),
                5,
            ),
            (
                "position",
                (("earlier", -0.5), ("later", 0.5)),
                6,
            ),
        )
        for context, levels, term_index in context_configurations:
            for level, contrast_value in levels:
                for effect_definition in effect_definitions:
                    effect = effect_definition[0]
                    base_term = effect_definition[1]
                    context_term = effect_definition[term_index]
                    order_effect_rows.append(
                        linear_combination_row(
                            model_fit,
                            {
                                base_term: 1.0,
                                context_term: contrast_value,
                            },
                            model_family=(
                                f"{model_family_prefix}_{context}"
                            ),
                            model=model_fit.name,
                            contrast_group=f"task_{context}",
                            contrast_level=level,
                            effect=effect,
                        )
                    )
    for effect_definition in effect_definitions:
        effect = effect_definition[0]
        base_term = effect_definition[1]
        orientation_term = effect_definition[7]
        order_effect_rows.append(
            linear_combination_row(
                paired_order_fit,
                {base_term: 1.0},
                model_family="paired_HC3_position_difference",
                model=paired_order_fit.name,
                contrast_group="task_position_difference",
                contrast_level="later_minus_earlier",
                effect=effect,
            )
        )
        order_effect_rows.append(
            linear_combination_row(
                paired_order_fit,
                {orientation_term: 1.0},
                model_family="paired_HC3_grid_difference",
                model=paired_order_fit.name,
                contrast_group="task_grid_difference",
                contrast_level="grid_5_minus_grid_4",
                effect=effect,
            )
        )
    order_effect_frame = pd.DataFrame(order_effect_rows)

    order_test_frame = pd.DataFrame(
        [
            {
                "test": "sequence moderation of additive mean/SD slopes",
                "model": "sequence_moderated_additive",
                "terms": "meanBySequence + sdBySequence",
                "covariance": "HC3",
                **sequence_additive_test,
            },
            {
                "test": (
                    "sequence moderation of mean, SD, and mean-by-SD slopes"
                ),
                "model": "sequence_moderated_mean_sd_interaction",
                "terms": (
                    "meanBySequence + sdBySequence + "
                    "meanSdBySequence"
                ),
                "covariance": "HC3",
                **sequence_full_test,
            },
            {
                "test": (
                    "sequence moderation with cohort-by-sequence block"
                ),
                "model": (
                    "sequence_moderated_with_cohort_sequence_block"
                ),
                "terms": (
                    "meanBySequence + sdBySequence + "
                    "meanSdBySequence"
                ),
                "covariance": "HC3",
                **sequence_block_test,
            },
            {
                "test": (
                    "sequence moderation with within-grid-standardized "
                    "outcome"
                ),
                "model": (
                    "sequence_moderation_grid_standardized_outcome"
                ),
                "terms": (
                    "meanBySequence + sdBySequence + "
                    "meanSdBySequence"
                ),
                "covariance": "HC3",
                **standardized_sequence_test,
            },
            {
                "test": (
                    "position-only earlier-versus-later moderation of mean, "
                    "SD, and mean-by-SD slopes"
                ),
                "model": "position_moderation_cluster_robust",
                "terms": (
                    "meanBySecond + sdBySecond + meanSdBySecond"
                ),
                "covariance": "room-clustered CR1",
                **position_moderation_test,
            },
            {
                "test": (
                    "paired earlier-versus-later moderation adjusted for "
                    "grid-slope differences"
                ),
                "model": "paired_later_minus_earlier_decomposition",
                "terms": (
                    "zTeamMeanProficiency + zTeamSdProficiency + "
                    "meanBySdInteraction"
                ),
                "covariance": "HC3",
                **paired_position_test,
            },
            {
                "test": (
                    "paired grid moderation adjusted for earlier-versus-"
                    "later slope differences"
                ),
                "model": "paired_later_minus_earlier_decomposition",
                "terms": (
                    "meanBySequenceOrientation + "
                    "sdBySequenceOrientation + "
                    "meanSdBySequenceOrientation"
                ),
                "covariance": "HC3",
                **paired_grid_test,
            },
            {
                "test": (
                    "paired position moderation with within-grid-"
                    "standardized outcome"
                ),
                "model": "paired_order_grid_standardized_outcome",
                "terms": (
                    "zTeamMeanProficiency + zTeamSdProficiency + "
                    "meanBySdInteraction"
                ),
                "covariance": "HC3",
                **standardized_paired_position_test,
            },
            {
                "test": (
                    "paired grid moderation with within-grid-standardized "
                    "outcome"
                ),
                "model": "paired_order_grid_standardized_outcome",
                "terms": (
                    "meanBySequenceOrientation + "
                    "sdBySequenceOrientation + "
                    "meanSdBySequenceOrientation"
                ),
                "covariance": "HC3",
                **standardized_paired_grid_test,
            },
            {
                "test": (
                    "sequence moderation in saturated crossover model"
                ),
                "model": "full_order_moderation_cluster_robust",
                "terms": (
                    "three proficiency-by-sequence contrast terms"
                ),
                "covariance": "room-clustered CR1",
                **full_order_sequence_test,
            },
            {
                "test": (
                    "grid moderation in saturated crossover model"
                ),
                "model": "full_order_moderation_cluster_robust",
                "terms": "three proficiency-by-grid contrast terms",
                "covariance": "room-clustered CR1",
                **full_order_grid_test,
            },
            {
                "test": (
                    "position moderation in saturated crossover model"
                ),
                "model": "full_order_moderation_cluster_robust",
                "terms": "three proficiency-by-position contrast terms",
                "covariance": "room-clustered CR1",
                **full_order_position_test,
            },
            {
                "test": (
                    "all sequence, grid, and position moderation terms jointly"
                ),
                "model": "full_order_moderation_cluster_robust",
                "terms": "all nine crossover moderation terms",
                "covariance": "room-clustered CR1",
                **full_order_joint_test,
            },
            {
                "test": (
                    "sequence moderation in saturated crossover model (REML)"
                ),
                "model": "random_intercept_full_order_moderation",
                "terms": "three proficiency-by-sequence contrast terms",
                "covariance": "random-intercept REML plug-in covariance",
                **full_order_lmm_sequence_test,
            },
            {
                "test": (
                    "grid moderation in saturated crossover model (REML)"
                ),
                "model": "random_intercept_full_order_moderation",
                "terms": "three proficiency-by-grid contrast terms",
                "covariance": "random-intercept REML plug-in covariance",
                **full_order_lmm_grid_test,
            },
            {
                "test": (
                    "position moderation in saturated crossover model (REML)"
                ),
                "model": "random_intercept_full_order_moderation",
                "terms": "three proficiency-by-position contrast terms",
                "covariance": "random-intercept REML plug-in covariance",
                **full_order_lmm_position_test,
            },
            {
                "test": (
                    "all sequence, grid, and position moderation terms "
                    "jointly (REML)"
                ),
                "model": "random_intercept_full_order_moderation",
                "terms": "all nine crossover moderation terms",
                "covariance": "random-intercept REML plug-in covariance",
                **full_order_lmm_joint_test,
            },
        ]
    )

    coefficient_frame = pd.DataFrame(coefficient_rows)
    fit_frame = pd.DataFrame(fit_rows)
    write_csv(
        coefficient_frame,
        output_dir / "tables/ols_and_cluster_model_coefficients.csv",
    )
    write_csv(
        fit_frame,
        output_dir / "tables/model_fit_statistics.csv",
    )
    write_csv(
        lmm_rows,
        output_dir / "tables/mixed_model_coefficients.csv",
    )
    write_csv(
        pd.DataFrame(sequence_coefficient_records),
        output_dir / "tables/order_sequence_model_coefficients.csv",
    )
    write_csv(
        pd.DataFrame(
            [
                *standardized_sequence_rows,
                *standardized_paired_order_rows,
            ]
        ),
        output_dir / "tables/order_scale_sensitivity_coefficients.csv",
    )
    position_coefficient_frame = pd.concat(
        [
            pd.DataFrame(paired_order_rows),
            pd.DataFrame(standardized_paired_order_rows),
            pd.DataFrame(position_cluster_rows),
            pd.DataFrame(full_order_cluster_rows),
            lmm_rows[
                lmm_rows["model"].isin(
                    [
                        "random_intercept_position_moderation",
                        "random_intercept_full_order_moderation",
                    ]
                )
            ],
        ],
        ignore_index=True,
        sort=False,
    )
    write_csv(
        position_coefficient_frame,
        output_dir / "tables/order_position_model_coefficients.csv",
    )
    write_csv(
        order_effect_frame,
        output_dir / "tables/order_specific_proficiency_effects.csv",
    )
    write_csv(
        order_test_frame,
        output_dir / "tables/order_moderation_tests.csv",
    )
    write_csv(
        order_descriptive_frame,
        output_dir / "tables/order_performance_descriptives.csv",
    )
    write_csv(
        order_count_frame,
        output_dir / "tables/order_sequence_counts.csv",
    )
    alternative_frame = pd.DataFrame(alternative_rows)
    write_csv(
        alternative_frame,
        output_dir / "tables/alternative_composition_and_sensitivity_models.csv",
    )
    write_csv(
        bootstrap_frame,
        output_dir / "tables/interaction_model_room_bootstrap.csv",
    )
    write_csv(
        paired_order_bootstrap_frame,
        output_dir / "tables/paired_order_moderation_room_bootstrap.csv",
    )
    write_csv(
        permutation_frame,
        output_dir / "tables/blocked_permutation_tests.csv",
    )
    write_csv(
        cv_frame,
        output_dir / "tables/leave_one_room_out_cross_validation.csv",
    )
    write_csv(
        leave_one_out_frame,
        output_dir / "tables/leave_one_room_out_influence.csv",
    )
    write_csv(
        pd.DataFrame(diagnostics_rows),
        output_dir / "tables/model_diagnostics.csv",
    )
    write_csv(
        pd.DataFrame(
            [
                {
                    "test": "cohort joint slope heterogeneity",
                    "terms": "meanByCohort + sdByCohort",
                    **heterogeneity_test,
                }
            ]
        ),
        output_dir / "tables/cohort_heterogeneity_test.csv",
    )
    write_csv(
        pd.DataFrame(
            [
                {
                    "test": "joint proficiency slope heterogeneity by grid",
                    "outcome": "grid-4 minus grid-5 score",
                    "terms": (
                        "zTeamMeanProficiency + zTeamSdProficiency + "
                        "meanBySdInteraction"
                    ),
                    **grid_heterogeneity_test,
                }
            ]
        ),
        output_dir / "tables/grid_heterogeneity_test.csv",
    )
    write_csv(
        pd.DataFrame(
            [
                {
                    "model": mixed_fit.name,
                    "nObservations": mixed_fit.n,
                    "nRooms": mixed_fit.groups,
                    "fixedParameters": mixed_fit.p,
                    "randomInterceptVariance": (
                        mixed_fit.random_intercept_variance
                    ),
                    "residualVariance": mixed_fit.residual_variance,
                    "intraclassCorrelation": mixed_fit.icc,
                    "remlLogLikelihood": mixed_fit.reml_log_likelihood,
                    "approximateDf": mixed_fit.df_approx,
                    "dfMethod": (
                        "simple conservative rooms-minus-fixed-parameters; "
                        "not Satterthwaite/Kenward-Roger"
                    ),
                    "converged": mixed_fit.converged,
                    "optimizerMessage": mixed_fit.optimizer_message,
                    "gradientNorm": mixed_fit.gradient_norm,
                }
                for mixed_fit in lmm_fits.values()
            ]
        ),
        output_dir / "models/mixed_model_fit_summary.csv",
    )

    make_distribution_figure(
        individual_frame,
        team_frame,
        task_frame,
        output_dir / "figures/fig_01_distributions",
    )
    make_association_figure(
        team_frame,
        primary_fit,
        interaction_fit,
        output_dir / "figures/fig_02_proficiency_performance_associations",
    )
    make_paired_performance_figure(
        team_frame,
        output_dir / "figures/fig_03_paired_grid_performance",
    )
    make_diagnostics_figure(
        team_frame,
        interaction_fit,
        output_dir / "figures/fig_04_interaction_model_diagnostics",
    )
    make_coefficient_figure(
        coefficient_frame,
        output_dir / "figures/fig_05_model_coefficients",
    )
    make_order_moderation_figure(
        order_effect_frame,
        sequence_block_test["pValue"],
        full_order_position_test["pValue"],
        output_dir / "figures/fig_06_order_moderation",
    )

    individual_summary = distribution["individual"].query(
        "sample == 'pooled'"
    ).iloc[0]
    individual_by_cohort = distribution["individual"].set_index("sample")
    performance_summary = distribution["performance"].query(
        "sample == 'pooled'"
    ).set_index("grid")
    mean_sd_correlation = stats.pearsonr(
        team_frame["teamMeanProficiency"],
        team_frame["teamSdProficiency"],
    )
    grid_correlation = stats.pearsonr(
        team_frame["grid4Score"], team_frame["grid5Score"]
    )
    practice_ceiling_count = int(
        (team_frame["grid6PracticeScore"] == 120).sum()
    )
    practice_ceiling_percent = (
        100 * practice_ceiling_count / len(team_frame)
    )
    cv_lookup = cv_frame.set_index("model")
    permutation_lookup = permutation_frame.set_index("test")
    alternative_lookup = alternative_frame.set_index(["model", "term"])
    diagnostic_lookup = {
        row["diagnostic"]: row for row in diagnostics_rows
    }
    lmm_mean = effect_text(lmm_fit, "zTeamMeanProficiency")
    lmm_sd = effect_text(lmm_fit, "zTeamSdProficiency")
    lmm_interaction = effect_text(lmm_fit, "meanBySdInteraction")
    lmm_mean_only = effect_text(
        lmm_fits["random_intercept_mean_only"],
        "zTeamMeanProficiency",
    )
    lmm_sd_only = effect_text(
        lmm_fits["random_intercept_sd_only"],
        "zTeamSdProficiency",
    )
    lmm_additive_mean = effect_text(
        lmm_fits["random_intercept_additive"],
        "zTeamMeanProficiency",
    )
    lmm_additive_sd = effect_text(
        lmm_fits["random_intercept_additive"],
        "zTeamSdProficiency",
    )
    order_effect_lookup = order_effect_frame.set_index(
        ["modelFamily", "contrastLevel", "effect"]
    )
    order_cell_lookup = (
        main_task_frame.groupby(
            ["mainTaskSequence", "taskPosition", "grid"],
            sort=True,
        )["score"]
        .agg(["count", "mean", "std"])
    )
    order_change_lookup = (
        order_team_frame.groupby("mainTaskSequence")[
            "secondMinusFirstScore"
        ]
        .agg(["count", "mean", "std"])
    )
    sequence_proficiency_lookup = team_frame.groupby(
        "mainTaskSequence"
    )[["teamMeanProficiency", "teamSdProficiency"]].mean()
    position_main_effect = effect_text(
        position_cluster_fit, "secondMainTask"
    )
    grid5_main_effect = effect_text(
        position_cluster_fit, "grid5Indicator"
    )

    specifications = f"""# Model specifications

## Analysis unit and outcomes

- Independent unit: one four-person room/team (57 rooms).
- Primary outcome: the arithmetic mean of each room's Grid 4 and Grid 5
  performance scores.
- Repeated outcome: the two main-task scores in long format (114 rows nested in
  57 rooms).
- Grid 6 is a shorter practice task. It is described separately and appears
  only in a labeled sensitivity model. Grids 8 and 9 are omitted.

## Predictor scaling

Team mean proficiency and sample SD are centered and divided by their pooled
between-room sample SDs. One unit is therefore **{team_frame['teamMeanProficiency'].std(ddof=1):.3f}
proficiency points for team mean** and **{team_frame['teamSdProficiency'].std(ddof=1):.3f}
points for team SD**. The interaction is the product of these centered z scores.

## Task-order treatment

The two observed sequences are Grid 4→Grid 5 (26 rooms) and Grid 5→Grid 4
(31 rooms). The declared sequence was checked against score timestamps for
every room. All baseline room-level models include sequence. Grid-specific
models include whether that grid was first or second. Repeated-grid models
include grid identity, sequence, and an earlier/later-main-task indicator.
Grid 8 occurs between the two main tasks, so “earlier/later main task” is more
literal than “consecutive first/second trial.”

The order follow-up adds three explicit moderation analyses:

1. Room-average HC3 models interact sequence with team mean, team SD, and
   mean×SD. These test whether the proficiency–performance relationship
   differs between Grid 4→5 and Grid 5→4 rooms; the preferred version includes
   the cohort-by-sequence block.
2. A paired HC3 model of later-minus-earlier score uses effect-coded sequence
   to decompose proficiency-slope changes into earlier/later and Grid 4/Grid 5
   components. A stratified whole-room bootstrap checks all six modifiers.
3. A saturated repeated-grid CR1/random-intercept crossover sensitivity
   simultaneously interacts proficiency mean, SD, and mean×SD with effect-coded
   sequence, grid, and earlier/later position. Cohort-by-sequence,
   cohort-by-grid, and cohort-by-position terms are also included.

The position coefficient is a two-period effect and may reflect practice,
fatigue, time, intervening Grid 8, or carryover. The crossover parameterization
separates additive grid and period contrasts, but unrestricted differential
carryover cannot also be identified without additional assumptions.

## Planned room-level models

The primary additive model is:

`mean(Grid 4, Grid 5) ~ z(team mean) + z(team SD) + cohort + sequence`

The secondary interaction model adds:

`z(team mean) × z(team SD)`

HC3 covariance is used because cohort-specific outcome variance differs and
there are only 57 independent rooms. Separate mean-only and SD-only models show
their marginal associations. Grid-specific models use the same composition
terms and adjust for cohort and whether that grid occurred second.

## Repeated-grid models

The random-intercept model is:

`score ~ z(mean) * z(SD) + cohort + sequence + grid + second-task + (1 | room)`

Mean-only, SD-only, and additive mean-plus-SD versions are also fit so the
predictors can be examined separately and jointly. REML likelihoods are not
compared across these differing fixed-effect specifications.

The simple order-sensitive mixed model additionally includes:

`z(mean) * second + z(SD) * second + z(mean)*z(SD) * second`

The saturated crossover sensitivity uses −0.5/+0.5 contrasts and includes the
corresponding three proficiency terms interacted with sequence, grid, and
earlier/later position. Including grid interactions is necessary to keep a
grid-specific slope difference from being attributed to position.

Because Grid 4 and Grid 5 have different raw-score dispersions, the preferred
room-level sequence and paired decomposition tests are also repeated after
standardizing scores within each grid. This changes coefficient units to grid
SDs and checks whether raw-point moderation is driven by scale.

It is a Gaussian random-intercept model fit by exact REML. For room `i`,
`V_i = sigma_e^2 I + sigma_room^2 J`. The two log variance components are
optimized with SciPy L-BFGS-B from three starts. Fixed-effect intervals use a
simple conservative room-count t approximation with
`rooms - fixed parameters` degrees of freedom; this is not a
Satterthwaite/Kenward–Roger correction and does not include variance-component
estimation uncertainty. The random-intercept model also assumes a common
within-grid residual variance and compound symmetry. The same fixed-effects
design is therefore fit with room-clustered CR1 covariance as a robustness
check.

## Resampling and exploratory analyses

- {arguments.bootstrap_reps:,} whole-room bootstrap samples, stratified by
  cohort and sequence, provide percentile intervals for the interaction model.
- A second {arguments.bootstrap_reps:,}-sample stratified whole-room bootstrap
  provides percentile intervals for the three earlier/later and three
  grid-specific slope modifiers in the paired order decomposition.
- {arguments.permutation_reps:,} Freedman–Lane residual permutations within
  cohort-by-sequence blocks provide an exchangeability-based sensitivity test.
  Because residual heteroskedasticity is plausible, HC3 and the stratified
  room bootstrap—not these classical partial-F permutations—anchor inference.
- Leave-one-room-out cross-validation compares incremental prediction.
- Alternative summaries (range, pairwise gap, min/max, and zero count) are
  exploratory and are never entered together with the nearly redundant SD
  metric.
"""
    (output_dir / "models/model_specifications.md").write_text(
        specifications, encoding="utf-8"
    )

    report = f"""# Combined team proficiency and performance analysis

## Executive result

The analysis contains **57 independent four-person teams** (29 from 0717 and
28 from 0723), **228 unique participants**, and one exactly matched score per
room for Grids 4, 5, and 6. Room `{EXCLUDED_ROOM}` was removed before matching.
The primary outcome uses only the two main tasks, Grids 4 and 5.

Average team proficiency showed a clear positive adjusted association with
mean main-task performance: **{effect_text(primary_fit, 'zTeamMeanProficiency')}**
score points per one between-team SD ({team_frame['teamMeanProficiency'].std(ddof=1):.2f}
proficiency points). In the same model, within-team proficiency SD was
**{effect_text(primary_fit, 'zTeamSdProficiency')}** per one between-team SD
({team_frame['teamSdProficiency'].std(ddof=1):.2f} proficiency points).

The secondary mean-by-SD interaction was
**{effect_text(interaction_fit, 'meanBySdInteraction')}**. Its stratified
whole-room bootstrap interval was **{bootstrap_text(bootstrap_frame, 'meanBySdInteraction')}**.
This estimates whether the mean-proficiency slope changes as within-team
dispersion changes; it is not evidence that dispersion has a uniform effect at
all team means.

The repeated-grid random-intercept model returned mean **{lmm_mean}**, SD
**{lmm_sd}**, and interaction **{lmm_interaction}**. In this complete balanced
two-grid design, the team-composition point estimates are algebraically
equivalent to the room-average interaction model; the mixed model adds the
within-room covariance decomposition and grid/position effects rather than an
independent replication. Its room-level intraclass correlation was
**{lmm_fit.icc:.3f}**, confirming that the 114 task rows cannot be treated as
independent observations.

The original models already adjusted for task sequence and, where applicable,
earlier/later main-task position. The order-focused reanalysis additionally
tested whether the proficiency slopes themselves changed with order, while
separating grid-specific from position-specific slope changes. It found no
clear joint sequence moderation in the cohort-by-sequence-adjusted HC3 model
(F({int(sequence_block_test['numeratorDf'])},
{int(sequence_block_test['denominatorDf'])}) =
{sequence_block_test['waldF']:.2f},
p {p_text(sequence_block_test['pValue'])}) or earlier/later moderation in the
paired decomposition
(F({int(paired_position_test['numeratorDf'])},
{int(paired_position_test['denominatorDf'])}) =
{paired_position_test['waldF']:.2f},
p {p_text(paired_position_test['pValue'])}). This does **not** mean order was
irrelevant to score level: grid and task position had large adjusted main
effects. It means the data did not establish that order altered the estimated
relationship between team proficiency composition and performance.

These are associations, not causal effects. Team composition was not
experimentally manipulated, retained-room selection occurred after assignment,
and the proficiency measure is a discrete, bounded screening-game score.

## Data inspection and matching

| Cohort | Mapping rows before | Excluded | Retained/matched rooms | Participants | Main-task rows |
|---|---:|---:|---:|---:|---:|
| 0717 | 30 | 1 | 29 | 116 | 58 |
| 0723 | 28 | 0 | 28 | 112 | 56 |
| **Total** | **58** | **1** | **57** | **228** | **114** |

All retained proficiency rooms matched their cohort-specific game-score file.
Every retained room had exactly one row for each of Grids 4, 5, 6, 8, and 9.
There were no duplicate room-grid rows, missing values, cross-cohort room
overlap, or participant reuse in the combined retained sample. Game-score rows
from non-retained rooms were intentionally left unmatched and excluded.

The stored team SD is the **sample SD (`ddof=1`)** and all stored means, SDs,
and ranges recomputed from the four individual scores. Exact match counts are
in `tables/room_matching_audit.csv`; the complete 57-room ID list is in
`tables/matched_room_ids.csv`.

## Distribution summaries

Individual proficiency was discrete and floor-heavy: *n* =
{int(individual_summary['n'])}, mean = {individual_summary['mean']:.2f},
SD = {individual_summary['sd']:.2f}, median =
{individual_summary['median']:.0f}, IQR =
[{individual_summary['q1']:.0f}, {individual_summary['q3']:.0f}], range =
[{individual_summary['minimum']:.0f}, {individual_summary['maximum']:.0f}].
There were {int(individual_summary['zeroCount'])} zero scores
({individual_summary['zeroPercent']:.1f}%).
The cohorts were descriptively similar: 0717 had *n* =
{int(individual_by_cohort.loc['0717', 'n'])}, mean =
{individual_by_cohort.loc['0717', 'mean']:.2f}, SD =
{individual_by_cohort.loc['0717', 'sd']:.2f}, median =
{individual_by_cohort.loc['0717', 'median']:.0f}, and
{individual_by_cohort.loc['0717', 'zeroPercent']:.1f}% zeros; 0723 had *n* =
{int(individual_by_cohort.loc['0723', 'n'])}, mean =
{individual_by_cohort.loc['0723', 'mean']:.2f}, SD =
{individual_by_cohort.loc['0723', 'sd']:.2f}, median =
{individual_by_cohort.loc['0723', 'median']:.0f}, and
{individual_by_cohort.loc['0723', 'zeroPercent']:.1f}% zeros.

| Grid | Role | N teams | Mean | SD | Median | IQR | Range |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Main | {int(performance_summary.loc[4, 'n'])} | {performance_summary.loc[4, 'mean']:.2f} | {performance_summary.loc[4, 'sd']:.2f} | {performance_summary.loc[4, 'median']:.0f} | [{performance_summary.loc[4, 'q1']:.0f}, {performance_summary.loc[4, 'q3']:.0f}] | [{performance_summary.loc[4, 'minimum']:.0f}, {performance_summary.loc[4, 'maximum']:.0f}] |
| 5 | Main | {int(performance_summary.loc[5, 'n'])} | {performance_summary.loc[5, 'mean']:.2f} | {performance_summary.loc[5, 'sd']:.2f} | {performance_summary.loc[5, 'median']:.0f} | [{performance_summary.loc[5, 'q1']:.0f}, {performance_summary.loc[5, 'q3']:.0f}] | [{performance_summary.loc[5, 'minimum']:.0f}, {performance_summary.loc[5, 'maximum']:.0f}] |
| 6 | Practice | {int(performance_summary.loc[6, 'n'])} | {performance_summary.loc[6, 'mean']:.2f} | {performance_summary.loc[6, 'sd']:.2f} | {performance_summary.loc[6, 'median']:.0f} | [{performance_summary.loc[6, 'q1']:.0f}, {performance_summary.loc[6, 'q3']:.0f}] | [{performance_summary.loc[6, 'minimum']:.0f}, {performance_summary.loc[6, 'maximum']:.0f}] |

Grid 6 is kept on its own scale because it is shorter and has a much smaller
score range. It also has a ceiling pile-up: {practice_ceiling_count} of 57
teams ({practice_ceiling_percent:.1f}%) scored 120. Raw scores are never pooled
across practice and main tasks.

## Why these models

The room is the independent unit: duplicating a shared team outcome onto 228
participant rows would be pseudoreplication. The room-average HC3 analysis uses
all independent information for team-level composition and is robust to
heteroskedasticity. Grid-specific regressions show task heterogeneity. The
random-intercept/clustered models retain both repeated scores, adjust for grid
and task position, and model the strong within-room dependence.

Team mean and SD were correlated (*r* = {mean_sd_correlation[0]:.3f}),
so an SD-only coefficient mixes proficiency level and dispersion. Mean and SD
are centered before interaction, and the joint additive coefficient is the
main interpretation. Grid 4 and Grid 5 scores were strongly correlated within
room (*r* = {grid_correlation[0]:.3f}).

## Room-level results

| Model | Mean proficiency (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Unadjusted separate models | {effect_text(team_fits['unadjusted_mean'], 'zTeamMeanProficiency')} | {effect_text(team_fits['unadjusted_sd'], 'zTeamSdProficiency')} | — |
| Covariate-adjusted separate models | {effect_text(team_fits['mean_only_adjusted'], 'zTeamMeanProficiency')} | {effect_text(team_fits['sd_only_adjusted'], 'zTeamSdProficiency')} | — |
| **Primary additive joint model** | {effect_text(primary_fit, 'zTeamMeanProficiency')} | {effect_text(primary_fit, 'zTeamSdProficiency')} | — |
| Secondary interaction model | {effect_text(interaction_fit, 'zTeamMeanProficiency')} | {effect_text(interaction_fit, 'zTeamSdProficiency')} | {effect_text(interaction_fit, 'meanBySdInteraction')} |

As an exchangeability-based sensitivity (not the primary heteroskedasticity-
robust inference), the blocked permutation p-values were
{permutation_lookup.loc['mean_adjusted_for_sd', 'permutationPValue']:.4f} for
mean adjusted for SD,
{permutation_lookup.loc['sd_adjusted_for_mean', 'permutationPValue']:.4f} for
SD adjusted for mean, and
{permutation_lookup.loc['interaction_beyond_main_effects', 'permutationPValue']:.4f}
for the interaction beyond both main effects.

## Random-intercept mixed regressions

All mixed models adjust for cohort, task sequence, grid identity, and whether
the task occurred second, with a room random intercept.

| Mixed model | Mean proficiency (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Mean only | {lmm_mean_only} | — | — |
| SD only | — | {lmm_sd_only} | — |
| Additive mean + SD | {lmm_additive_mean} | {lmm_additive_sd} | — |
| Mean × SD interaction | {lmm_mean} | {lmm_sd} | {lmm_interaction} |

Because the data are complete and balanced (the same two grids for every
room), the mixed-model team-composition point estimates match the corresponding
room-average estimates algebraically. The mixed formulation is valuable for
the within-room correlation, grid, and task-position components—not as an
independent replication of the team-level slopes.

## Task order and order-moderation results

There were 26 rooms in the Grid 4→Grid 5 sequence (13 in each cohort) and 31
rooms in the Grid 5→Grid 4 sequence (16 in 0717 and 15 in 0723). Timestamp
ordering agreed with the declared sequence for every retained room. Thus, the
earlier analysis did consider ordering as an adjustment variable; this revised
analysis goes further by testing order as a moderator.

Team composition was not perfectly balanced across sequences: mean team
proficiency was
{sequence_proficiency_lookup.loc['4_then_5', 'teamMeanProficiency']:.2f} for
Grid 4→Grid 5 and
{sequence_proficiency_lookup.loc['5_then_4', 'teamMeanProficiency']:.2f} for
Grid 5→Grid 4; mean within-team SD was
{sequence_proficiency_lookup.loc['4_then_5', 'teamSdProficiency']:.2f} and
{sequence_proficiency_lookup.loc['5_then_4', 'teamSdProficiency']:.2f},
respectively. Because sequence is a between-room factor, the preferred model
includes cohort-by-sequence so baseline sequence contrasts may differ by
cohort; the proficiency terms and their sequence interactions explicitly
account for composition.

The unadjusted sequence-specific scores were:

| Sequence | First task, mean (SD) | Second task, mean (SD) | Mean within-room second − first |
|---|---:|---:|---:|
| Grid 4→Grid 5 | Grid 4: {order_cell_lookup.loc[('4_then_5', 'first', 4), 'mean']:.2f} ({order_cell_lookup.loc[('4_then_5', 'first', 4), 'std']:.2f}) | Grid 5: {order_cell_lookup.loc[('4_then_5', 'second', 5), 'mean']:.2f} ({order_cell_lookup.loc[('4_then_5', 'second', 5), 'std']:.2f}) | {order_change_lookup.loc['4_then_5', 'mean']:+.2f} |
| Grid 5→Grid 4 | Grid 5: {order_cell_lookup.loc[('5_then_4', 'first', 5), 'mean']:.2f} ({order_cell_lookup.loc[('5_then_4', 'first', 5), 'std']:.2f}) | Grid 4: {order_cell_lookup.loc[('5_then_4', 'second', 4), 'mean']:.2f} ({order_cell_lookup.loc[('5_then_4', 'second', 4), 'std']:.2f}) | {order_change_lookup.loc['5_then_4', 'mean']:+.2f} |

These raw changes combine task identity and period, so they are not themselves
estimates of a pure learning or fatigue effect. In the simpler room-clustered
repeated model, which adjusts the two simultaneously, Grid 5 versus Grid 4 was
{grid5_main_effect}, and later versus earlier main-task position at centered
proficiency composition was {position_main_effect}. The latter is a two-period
contrast that may include practice, fatigue, elapsed time, the intervening
Grid 8, or carryover.

The preferred room-average HC3 sequence model allowed the team-mean, team-SD,
and mean×SD slopes to differ between sequences and included the
cohort-by-sequence block:

| Sequence | Team mean (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Grid 4→Grid 5 | {coefficient_row_text(order_effect_lookup.loc[('sequence_HC3_cohort_block', '4_then_5', 'team_mean')])} | {coefficient_row_text(order_effect_lookup.loc[('sequence_HC3_cohort_block', '4_then_5', 'team_sd')])} | {coefficient_row_text(order_effect_lookup.loc[('sequence_HC3_cohort_block', '4_then_5', 'mean_by_sd_interaction')])} |
| Grid 5→Grid 4 | {coefficient_row_text(order_effect_lookup.loc[('sequence_HC3_cohort_block', '5_then_4', 'team_mean')])} | {coefficient_row_text(order_effect_lookup.loc[('sequence_HC3_cohort_block', '5_then_4', 'team_sd')])} | {coefficient_row_text(order_effect_lookup.loc[('sequence_HC3_cohort_block', '5_then_4', 'mean_by_sd_interaction')])} |

The three sequence-difference terms were jointly
F({int(sequence_block_test['numeratorDf'])},
{int(sequence_block_test['denominatorDf'])}) =
{sequence_block_test['waldF']:.2f}, p
{p_text(sequence_block_test['pValue'])}. Individually, the Grid 5→Grid 4 minus
Grid 4→Grid 5 differences were mean
{effect_text(sequence_block_fit, 'meanBySequence')}, SD
{effect_text(sequence_block_fit, 'sdBySequence')}, and mean×SD
{effect_text(sequence_block_fit, 'meanSdBySequence')}. The simpler model
without the cohort-by-sequence block gave p
{p_text(sequence_full_test['pValue'])}; the additive-only joint mean/SD test
gave p {p_text(sequence_additive_test['pValue'])}.

To avoid attributing a grid-specific slope difference to order position, the
paired HC3 model decomposed each room's later-minus-earlier score into a
position component and a Grid 5-minus-Grid 4 component. Its estimated changes
in proficiency slopes from earlier to later were mean
{effect_text(paired_order_fit, 'zTeamMeanProficiency')}, SD
{effect_text(paired_order_fit, 'zTeamSdProficiency')}, and mean×SD
{effect_text(paired_order_fit, 'meanBySdInteraction')}. Their joint position
test was F({int(paired_position_test['numeratorDf'])},
{int(paired_position_test['denominatorDf'])}) =
{paired_position_test['waldF']:.2f}, p
{p_text(paired_position_test['pValue'])}. The stratified whole-room bootstrap
95% intervals were
{bootstrap_text(paired_order_bootstrap_frame, 'zTeamMeanProficiency')} for
mean, {bootstrap_text(paired_order_bootstrap_frame, 'zTeamSdProficiency')} for
SD, and
{bootstrap_text(paired_order_bootstrap_frame, 'meanBySdInteraction')} for
mean×SD.

The saturated crossover CR1 model simultaneously included sequence-, grid-,
and position-specific proficiency slopes. Its marginal position-specific
slopes were:

| Position | Team mean (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Earlier main task | {coefficient_row_text(order_effect_lookup.loc[('crossover_CR1_position', 'earlier', 'team_mean')])} | {coefficient_row_text(order_effect_lookup.loc[('crossover_CR1_position', 'earlier', 'team_sd')])} | {coefficient_row_text(order_effect_lookup.loc[('crossover_CR1_position', 'earlier', 'mean_by_sd_interaction')])} |
| Later main task | {coefficient_row_text(order_effect_lookup.loc[('crossover_CR1_position', 'later', 'team_mean')])} | {coefficient_row_text(order_effect_lookup.loc[('crossover_CR1_position', 'later', 'team_sd')])} | {coefficient_row_text(order_effect_lookup.loc[('crossover_CR1_position', 'later', 'mean_by_sd_interaction')])} |

Its three position modifiers were jointly p
{p_text(full_order_position_test['pValue'])}, while the sequence modifiers
were jointly p {p_text(full_order_sequence_test['pValue'])}. The paired
grid-specific slope test was p {p_text(paired_grid_test['pValue'])}; in the
saturated CR1 and REML models the corresponding grid tests were p
{p_text(full_order_grid_test['pValue'])} and p
{p_text(full_order_lmm_grid_test['pValue'])}, respectively. Grid-slope
heterogeneity is therefore reported as exploratory and covariance-sensitive.
All nine sequence, grid, and position modifiers were jointly p
{p_text(full_order_joint_test['pValue'])} under CR1 and p
{p_text(full_order_lmm_joint_test['pValue'])} under the random-intercept REML
sensitivity. REML's separate sequence and position joint p-values were
p {p_text(full_order_lmm_sequence_test['pValue'])} and p
{p_text(full_order_lmm_position_test['pValue'])}.

On outcomes standardized separately within Grid 4 and Grid 5, the joint
sequence test was p {p_text(standardized_sequence_test['pValue'])}, the paired
earlier/later test was p
{p_text(standardized_paired_position_test['pValue'])}, and the paired grid
test was p {p_text(standardized_paired_grid_test['pValue'])}. Thus, the
sequence and position conclusions are stable to outcome scale, while the
paired HC3 raw-point grid signal is not robust to within-grid standardization
and should remain exploratory.

The evidence therefore supports a substantial grid/period scoring pattern, but
does not provide statistically clear evidence that sequence or earlier/later
position modifies the proficiency slopes. The sequence-specific intervals are
wide, so this is absence of detectable moderation—not proof that the slopes
are equal. With only two main-task periods, unrestricted differential
carryover cannot be separated from all grid and period effects without
additional assumptions. Exact coefficients, contrasts, bootstrap intervals,
and joint tests are in the `order_*` and `paired_order_*` tables.

## Grid-specific, cohort, and repeated-task checks

- Grid 4 interaction model: mean
  {effect_text(team_fits['grid4_interaction'], 'zTeamMeanProficiency')}; SD
  {effect_text(team_fits['grid4_interaction'], 'zTeamSdProficiency')};
  mean×SD
  {effect_text(team_fits['grid4_interaction'], 'meanBySdInteraction')}.
- Grid 5 interaction model: mean
  {effect_text(team_fits['grid5_interaction'], 'zTeamMeanProficiency')}; SD
  {effect_text(team_fits['grid5_interaction'], 'zTeamSdProficiency')};
  mean×SD
  {effect_text(team_fits['grid5_interaction'], 'meanBySdInteraction')}.
- In the paired Grid 4-minus-Grid 5 slope-difference model, the mean-slope
  difference was
  {effect_text(grid_difference_fit, 'zTeamMeanProficiency')}, the SD-slope
  difference was
  {effect_text(grid_difference_fit, 'zTeamSdProficiency')}, and the
  mean×SD-slope difference was
  {effect_text(grid_difference_fit, 'meanBySdInteraction')}. Their joint
  robust test was F({int(grid_heterogeneity_test['numeratorDf'])},
  {int(grid_heterogeneity_test['denominatorDf'])}) =
  {grid_heterogeneity_test['waldF']:.2f},
  p {p_text(grid_heterogeneity_test['pValue'])}. This grid heterogeneity check
  is exploratory and model-dependent; the paired-difference specification
  assumes the composition slopes are not themselves modified by task
  sequence/position.
- 0717 additive model: mean
  {effect_text(team_fits['cohort_0717_additive'], 'zTeamMeanProficiency')};
  SD {effect_text(team_fits['cohort_0717_additive'], 'zTeamSdProficiency')}.
- 0723 additive model: mean
  {effect_text(team_fits['cohort_0723_additive'], 'zTeamMeanProficiency')};
  SD {effect_text(team_fits['cohort_0723_additive'], 'zTeamSdProficiency')}.
- The joint cohort-slope heterogeneity test was
  F({int(heterogeneity_test['numeratorDf'])},
  {int(heterogeneity_test['denominatorDf'])}) =
  {heterogeneity_test['waldF']:.2f}, p {p_text(heterogeneity_test['pValue'])}.
- The room-clustered repeated-grid estimates are in
  `tables/ols_and_cluster_model_coefficients.csv`; the REML estimates and
  variance components are in `tables/mixed_model_coefficients.csv` and
  `models/mixed_model_fit_summary.csv`.

Differences between grid- or cohort-specific point estimates should be judged
from the explicit interaction/heterogeneity test and uncertainty, not from
whether one subgroup p-value crosses .05.

## Prediction, alternatives, and robustness

Leave-one-room-out RMSE was
{cv_lookup.loc['covariates_only', 'loocvRMSE']:.1f} for cohort/sequence only,
{cv_lookup.loc['mean_only', 'loocvRMSE']:.1f} after adding team mean,
{cv_lookup.loc['mean_plus_sd', 'loocvRMSE']:.1f} after adding mean and SD, and
{cv_lookup.loc['mean_by_sd_interaction', 'loocvRMSE']:.1f} after adding the
interaction. Lower is better. This guards against interpreting in-sample fit
as predictive value.

Exploratory models replace SD with range or mean pairwise gap, test the
weakest/strongest member formulation and zero-score burden, standardize the
two grid outcomes before averaging, model score per minute, and adjust for the
practice score. Their targeted coefficients are in
`tables/alternative_composition_and_sensitivity_models.csv`. These are
hypothesis-generating and should not be selected post hoc as a new primary
result.

The alternative dispersion summaries agreed with the primary SD result:
range was
{coefficient_row_text(alternative_lookup.loc[('range_instead_of_sd', 'zTeamRangeProficiency')])}
and mean pairwise gap was
{coefficient_row_text(alternative_lookup.loc[('pairwise_gap_instead_of_sd', 'zTeamMeanPairwiseGap')])},
each adjusted for team mean. In the exploratory min/max model, both the
weakest-member coefficient
({coefficient_row_text(alternative_lookup.loc[('weakest_and_strongest_member', 'zTeamMinProficiency')])})
and strongest-member coefficient
({coefficient_row_text(alternative_lookup.loc[('weakest_and_strongest_member', 'zTeamMaxProficiency')])})
were positive. This does not identify two independent causal mechanisms; min
and max jointly encode overall team level as well as composition. Adjusting
for Grid 6 practice performance reduced but did not remove the team-mean
association:
{coefficient_row_text(alternative_lookup.loc[('adjust_for_grid6_practice', 'zTeamMeanProficiency')])}.
Allowing a cohort-by-sequence fixed effect also left the conclusion unchanged:
mean
{coefficient_row_text(alternative_lookup.loc[('cohort_by_sequence_fixed_effect', 'zTeamMeanProficiency')])},
SD
{coefficient_row_text(alternative_lookup.loc[('cohort_by_sequence_fixed_effect', 'zTeamSdProficiency')])},
and mean×SD
{coefficient_row_text(alternative_lookup.loc[('cohort_by_sequence_fixed_effect', 'meanBySdInteraction')])}.
Zero-score burden, conditional on team mean, was
{coefficient_row_text(alternative_lookup.loc[('zero_burden_adjusted_for_mean', 'zTeamZeroCount')])}.
The grid-standardized outcome preserved the pattern (mean
{coefficient_row_text(alternative_lookup.loc[('grid_standardized_outcome', 'zTeamMeanProficiency')], digits=3)};
SD
{coefficient_row_text(alternative_lookup.loc[('grid_standardized_outcome', 'zTeamSdProficiency')], digits=3)};
mean×SD
{coefficient_row_text(alternative_lookup.loc[('grid_standardized_outcome', 'meanBySdInteraction')], digits=3)}),
as did score per minute (mean
{coefficient_row_text(alternative_lookup.loc[('score_rate_per_minute', 'zTeamMeanProficiency')])};
SD
{coefficient_row_text(alternative_lookup.loc[('score_rate_per_minute', 'zTeamSdProficiency')])};
mean×SD
{coefficient_row_text(alternative_lookup.loc[('score_rate_per_minute', 'meanBySdInteraction')])}).

## Diagnostics and limitations

- Interaction-model residual Shapiro–Wilk p:
  {diagnostic_lookup['Shapiro_Wilk_p']['value']:.3f}.
- Breusch–Pagan p:
  {diagnostic_lookup['Breusch_Pagan_p']['value']:.3f}; HC3 remains primary
  regardless.
- Maximum Cook's distance:
  {diagnostic_lookup['maximum_Cooks_D']['value']:.3f}
  ({diagnostic_lookup['maximum_Cooks_D']['termOrRoom']}).
- Leave-one-room-out interaction estimates ranged from
  {leave_one_out_frame['interactionEstimate'].min():.1f} to
  {leave_one_out_frame['interactionEstimate'].max():.1f}.
- Full VIF, leverage, influence, convergence, and leave-one-out results are in
  the tables and diagnostic figure.

The interaction has limited power with 57 rooms and sparse support at extreme
mean/SD combinations. A non-significant interval is not evidence of
equivalence. Proficiency is a single bounded, discrete measure with substantial
floor mass, and measurement error can attenuate associations. Mean and SD are
mechanically related under this bounded distribution. Finally, these models
do not establish that changing team composition would cause performance to
change. The REML model's plug-in standard errors use a simple room-count
t approximation, not Satterthwaite/Kenward–Roger, and assume common residual
variance plus compound-symmetric within-room covariance; the HC3 and CR1
results are the robustness checks when those assumptions are doubtful.

## Figures

1. `figures/fig_01_distributions.pdf` — individual proficiency, team
   composition, and Grid 4/5/6 performance distributions.
2. `figures/fig_02_proficiency_performance_associations.pdf` — mean, SD, and
   interaction associations; black lines/bands are adjusted fits, and
   interaction curves are restricted to local observed support.
3. `figures/fig_03_paired_grid_performance.pdf` — paired main-task scores by
   task sequence.
4. `figures/fig_04_interaction_model_diagnostics.pdf` — residual, influence,
   and interaction-support diagnostics.
5. `figures/fig_05_model_coefficients.pdf` — selected room-level robust model
   estimates.
6. `figures/fig_06_order_moderation.pdf` — sequence-specific and
   earlier/later-position proficiency effects with 95% intervals and joint
   moderation tests.

PNG versions are provided for quick viewing.

## Reproduction

From the repository root:

```bash
python3 -m pip install -r requirements-team-proficiency-performance.txt
python3 scripts/analyze_combined_team_proficiency_performance.py --overwrite
```

The script validates all joins and stored metrics before analysis.
`run_metadata.json` records input hashes, package versions, seeds, and model
conventions.
"""
    (output_dir / "analysis_report.md").write_text(report, encoding="utf-8")

    handoff = f"""# Handoff: combined team proficiency/performance analysis

## What is ready

The requested two proficiency mappings and two game-score files were validated,
combined by cohort plus exact room ID, and analyzed. `{EXCLUDED_ROOM}` was
removed. The final sample is **57 teams / 228 people**, with **114 main-task
scores** (Grid 4 and Grid 5) and 57 descriptive Grid 6 practice scores.

Start with:

1. [`analysis_report.md`](analysis_report.md) for methods, results, caveats, and
   interpretation.
2. [`figures/fig_01_distributions.png`](figures/fig_01_distributions.png) for
   the requested proficiency and grid-grouped performance distributions.
3. [`figures/fig_02_proficiency_performance_associations.png`](figures/fig_02_proficiency_performance_associations.png)
   for the mean, SD, and mean×SD relationships.
4. [`tables/ols_and_cluster_model_coefficients.csv`](tables/ols_and_cluster_model_coefficients.csv)
   and [`tables/mixed_model_coefficients.csv`](tables/mixed_model_coefficients.csv)
   for exact estimates.
5. [`figures/fig_06_order_moderation.png`](figures/fig_06_order_moderation.png)
   and [`tables/order_moderation_tests.csv`](tables/order_moderation_tests.csv)
   for the explicit sequence- and position-moderation reanalysis.
6. [`tables/paired_order_moderation_room_bootstrap.csv`](tables/paired_order_moderation_room_bootstrap.csv)
   for stratified whole-room intervals on position and grid slope changes, and
   [`tables/order_scale_sensitivity_coefficients.csv`](tables/order_scale_sensitivity_coefficients.csv)
   for within-grid-standardized outcome checks.
7. [`data/combined_team_analysis.csv`](data/combined_team_analysis.csv) for the
   analysis-ready one-row-per-team dataset.
8. [`tables/matched_room_ids.csv`](tables/matched_room_ids.csv) for the exact
   57 matched room IDs and their cohort/order labels.

## Main takeaway to check

The primary additive HC3 model estimates:

- team mean: {effect_text(primary_fit, 'zTeamMeanProficiency')};
- within-team SD: {effect_text(primary_fit, 'zTeamSdProficiency')}.

The secondary mean×SD term is
{effect_text(interaction_fit, 'meanBySdInteraction')}, with stratified room
bootstrap interval {bootstrap_text(bootstrap_frame, 'meanBySdInteraction')}.

Order was already included as a covariate in the original models. The expanded
tests found no clear joint sequence moderation
(p {p_text(sequence_block_test['pValue'])}) or earlier/later-position
moderation after separating grid-slope differences
(p {p_text(paired_position_test['pValue'])}). The saturated crossover CR1
position test was p {p_text(full_order_position_test['pValue'])}. This is
distinct from the large adjusted later-versus-earlier score contrast,
{position_main_effect}: order/period matters for score level, but there is not
clear evidence here that it changes the proficiency slopes. Compare the
sequence-specific intervals, mixed model, and grid/cohort sections before
making a claim.

There is an exploratory, covariance-sensitive grid-specific moderation signal:
the paired HC3 joint p {p_text(paired_grid_test['pValue'])}, versus p
{p_text(full_order_grid_test['pValue'])} under saturated CR1 and p
{p_text(full_order_lmm_grid_test['pValue'])} under REML. This concerns
Grid 4 versus Grid 5 slope heterogeneity, not sequence or earlier/later
moderation. It weakens to p
{p_text(standardized_paired_grid_test['pValue'])} after standardizing outcomes
within grid in the preferred paired HC3 model, so it should not be promoted to
a primary finding.

## Things worth checking before publication

- Confirm that Grid 6 should remain labeled “practice” and outside primary
  inference. Repository conventions support this choice.
- Decide whether a smallest meaningful score difference can be specified. If
  so, an equivalence analysis could be added; ordinary non-significance does
  not establish no effect.
- Review the observed-support and diagnostics panels before describing the
  interaction, especially predictions at extreme mean/SD combinations.
- Treat the later-versus-earlier coefficient as a two-period order contrast,
  not a pure learning effect: practice, fatigue, elapsed time, intervening
  Grid 8, and carryover are not separately identified.
- Treat all effects as associations. Team composition was not manipulated and
  the retained sample was selected after allocation.
- Alternative min/max, range, pairwise-gap, zero-burden, rate, standardized
  outcome, and practice-adjusted models are explicitly exploratory.

## Folder map

- `data/`: individual-long, team-wide, and Grid 4/5/6 task-long clean datasets.
- `tables/`: matching audit, descriptive statistics, correlations, all model
  coefficients, order-specific effects and joint moderation tests,
  bootstrap/permutation/CV, diagnostics, and influence checks.
- `models/`: exact specifications plus REML variance-component summary.
- `figures/`: PDF and 300-dpi PNG figures.
- `run_metadata.json`: source hashes and computational provenance.

## Re-run

```bash
python3 scripts/analyze_combined_team_proficiency_performance.py --overwrite
```

No source CSV is modified.
"""
    (output_dir / "handoff.md").write_text(handoff, encoding="utf-8")

    metadata = {
        "analysis": "combined_team_proficiency_performance",
        "createdBy": str(Path(__file__)),
        "scriptSha256": sha256(Path(__file__)),
        "pythonVersion": platform.python_version(),
        "platform": platform.platform(),
        "packageVersions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "seed": arguments.seed,
        "invocation": shlex.join(["python3", *sys.argv]),
        "bootstrapReplicatesRequested": arguments.bootstrap_reps,
        "bootstrapReplicatesSuccessful": successful_bootstraps,
        "pairedOrderBootstrapReplicatesSuccessful": (
            successful_order_bootstraps
        ),
        "permutationReplicates": arguments.permutation_reps,
        "excludedRooms": [EXCLUDED_ROOM],
        "primaryGrids": list(MAIN_GRIDS),
        "descriptiveGrids": list(DESCRIPTIVE_GRIDS),
        "counts": {
            "rooms": len(team_frame),
            "participants": len(individual_frame),
            "descriptiveTaskRows": len(task_frame),
            "mainTaskRows": len(main_task_frame),
        },
        "modelConventions": {
            "teamSd": "sample SD, ddof=1",
            "primaryCovariance": "HC3",
            "bootstrap": "rooms within cohort x task-sequence strata",
            "mixedModel": (
                "Gaussian random intercept, exact REML via scipy.optimize"
            ),
            "mixedFixedEffectDf": (
                "simple conservative number of rooms minus number of fixed "
                "parameters; not Satterthwaite/Kenward-Roger"
            ),
            "taskOrder": (
                "26 Grid 4-then-5 rooms and 31 Grid 5-then-4 rooms; "
                "timestamp sequence validated for every retained room"
            ),
            "orderModeration": (
                "HC3 room-average sequence interactions; paired HC3 "
                "later-minus-earlier grid/position decomposition; "
                "room-clustered CR1 and random-intercept saturated crossover "
                "with nine sequence/grid/position interactions; within-grid "
                "standardized-outcome sensitivity"
            ),
        },
        "inputs": [
            {
                "cohort": specification["cohort"],
                "role": role,
                "path": str(specification[role]),
                "sha256": sha256(Path(specification[role])),
            }
            for specification in INPUTS
            for role in ("proficiency", "performance")
        ],
        "defaultReproductionCommand": (
            "python3 scripts/analyze_combined_team_proficiency_performance.py "
            "--overwrite"
        ),
    }
    marker.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(
        f"Wrote combined analysis for {len(team_frame)} rooms and "
        f"{len(individual_frame)} participants to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
