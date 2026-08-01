#!/usr/bin/env python3
"""Test whether a room's top speaker has the highest proficiency score.

The primary speaking amount is each participant's summed speaker-seconds over
the two main tasks (grids 4 and 5). Rooms with no retained main-task speech are
undefined rather than four-way ties. A top speaker matches the highest-
proficiency player when the unique speaking leader belongs to the room's set
of maximum-proficiency players; this set may contain ties.

The analysis proceeds from simple to more structured:

1. marginal and within-room rank correlations;
2. direct top-speaker/highest-proficiency concordance with a tie-adjusted exact
   Poisson-binomial null;
3. conditional choice logit, which asks whether proficiency predicts which of
   the four room members is the top speaker.

Raw and canonical inputs are read only. Derived outputs are written to a
separate directory.

Usage:
    python3 scripts/analyze_top_speaker_proficiency.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version as package_version
import itertools
import json
import math
import os
import platform
from pathlib import Path
import shlex
from typing import Callable, Sequence

import numpy as np
import scipy
from scipy import optimize, stats


TEAM_SIZE = 4
DEFAULT_INPUT = Path(
    "outputs/speaking_relationships/participant_analytic_data.csv"
)
DEFAULT_OUTPUT_DIR = Path("outputs/top_speaker_proficiency")
DEFAULT_RESAMPLES = 99_999
DEFAULT_SEED = 20_260_723
EXCLUDED_ROOM = "JM7dHcNmL"

AMOUNT_FIELDS = {
    "main_task_duration": "mainTaskSpeakingDurationSeconds",
    "grid4_duration": "grid4SpeakingDurationSeconds",
    "grid5_duration": "grid5SpeakingDurationSeconds",
    "all_task_duration": "allTaskSpeakingDurationSeconds",
    "main_task_utterance_count": "mainTaskUtteranceCount",
}

REQUIRED_FIELDS = [
    "roomId",
    "playerSlot",
    "participantId",
    "proficiencyScore",
    *AMOUNT_FIELDS.values(),
    "mainTaskSpeakingShare",
    "bothMainGridRoomTotalsPositive",
    "repeatedScreener",
    "priorRoomExposure",
    "wholeRecordingTranscriptExcluded",
    "allSparseReviewedRowsRemoved",
]


@dataclass(frozen=True)
class Player:
    room_id: str
    player_slot: int
    participant_id: str
    proficiency: float
    amounts: dict[str, float]
    main_task_share: float | None
    both_main_grid_totals_positive: bool
    repeated_screener: bool
    prior_room_exposure: bool
    whole_recording_excluded: bool
    all_sparse_rows_removed: bool


@dataclass(frozen=True)
class ConditionalChoiceFit:
    coefficient: float
    odds_ratio: float
    profile_low: float
    profile_high: float
    profile_odds_ratio_low: float
    profile_odds_ratio_high: float
    likelihood_ratio_statistic: float
    likelihood_ratio_p_value: float
    log_likelihood: float
    null_log_likelihood: float


def clean_cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def parse_float(value: object, label: str) -> float:
    raw = clean_cell(value)
    try:
        number = float(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be numeric; found {raw!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite; found {raw!r}")
    return number


def parse_optional_float(value: object, label: str) -> float | None:
    raw = clean_cell(value)
    return None if not raw else parse_float(raw, label)


def parse_int(value: object, label: str) -> int:
    raw = clean_cell(value)
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {raw!r}") from error


def parse_bool(value: object, label: str) -> bool:
    raw = clean_cell(value).lower()
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError(f"{label} must be true or false; found {raw!r}")


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Participant analytic CSV does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        fields = [clean_cell(field) for field in reader.fieldnames]
        if len(fields) != len(set(fields)) or any(not field for field in fields):
            raise ValueError(f"CSV has blank or duplicate headers: {path}")
        reader.fieldnames = fields
        return fields, list(reader)


def load_players(path: Path) -> list[Player]:
    fields, rows = read_csv_rows(path)
    missing = sorted(set(REQUIRED_FIELDS) - set(fields))
    if missing:
        raise ValueError(f"{path} is missing required fields: {', '.join(missing)}")
    players: list[Player] = []
    seen: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        room_id = clean_cell(row.get("roomId"))
        participant_id = clean_cell(row.get("participantId"))
        key = (room_id, participant_id)
        if not room_id or not participant_id or key in seen:
            raise ValueError(f"Blank or duplicate player key at row {row_number}")
        if room_id == EXCLUDED_ROOM:
            raise ValueError(f"Excluded room {EXCLUDED_ROOM} is present in {path}")
        seen.add(key)
        amounts = {
            name: parse_float(row.get(field), f"{key} {field}")
            for name, field in AMOUNT_FIELDS.items()
        }
        if any(value < 0 for value in amounts.values()):
            raise ValueError(f"Negative speaking amount for {key}")
        players.append(
            Player(
                room_id=room_id,
                player_slot=parse_int(row.get("playerSlot"), f"{key} playerSlot"),
                participant_id=participant_id,
                proficiency=parse_float(
                    row.get("proficiencyScore"), f"{key} proficiency"
                ),
                amounts=amounts,
                main_task_share=parse_optional_float(
                    row.get("mainTaskSpeakingShare"), f"{key} mainTaskSpeakingShare"
                ),
                both_main_grid_totals_positive=parse_bool(
                    row.get("bothMainGridRoomTotalsPositive"),
                    f"{key} bothMainGridRoomTotalsPositive",
                ),
                repeated_screener=parse_bool(
                    row.get("repeatedScreener"), f"{key} repeatedScreener"
                ),
                prior_room_exposure=parse_bool(
                    row.get("priorRoomExposure"), f"{key} priorRoomExposure"
                ),
                whole_recording_excluded=parse_bool(
                    row.get("wholeRecordingTranscriptExcluded"),
                    f"{key} wholeRecordingTranscriptExcluded",
                ),
                all_sparse_rows_removed=parse_bool(
                    row.get("allSparseReviewedRowsRemoved"),
                    f"{key} allSparseReviewedRowsRemoved",
                ),
            )
        )
    by_room = group_players(players)
    for room_id, room_players in by_room.items():
        if len(room_players) != TEAM_SIZE:
            raise ValueError(f"Room {room_id} has {len(room_players)} players")
        slots = sorted(player.player_slot for player in room_players)
        if slots != list(range(1, TEAM_SIZE + 1)):
            raise ValueError(f"Room {room_id} has invalid player slots: {slots}")
    return sorted(players, key=lambda player: (player.room_id, player.player_slot))


def group_players(players: Sequence[Player]) -> dict[str, list[Player]]:
    result: dict[str, list[Player]] = {}
    for player in players:
        result.setdefault(player.room_id, []).append(player)
    for room_players in result.values():
        room_players.sort(key=lambda player: player.player_slot)
    return result


def scope_specs() -> list[dict[str, object]]:
    return [
        {
            "scope": "primary_main_task_duration",
            "amount": "main_task_duration",
            "filter": lambda players: True,
            "description": "summed grid-4/5 speaker-seconds",
            "primary": True,
        },
        {
            "scope": "sensitivity_both_grid_totals_positive",
            "amount": "main_task_duration",
            "filter": lambda players: all(
                player.both_main_grid_totals_positive for player in players
            ),
            "description": "main-task duration; both room-grid totals positive",
            "primary": False,
        },
        {
            "scope": "sensitivity_grid4_duration",
            "amount": "grid4_duration",
            "filter": lambda players: True,
            "description": "grid-4 speaker-seconds",
            "primary": False,
        },
        {
            "scope": "sensitivity_grid5_duration",
            "amount": "grid5_duration",
            "filter": lambda players: True,
            "description": "grid-5 speaker-seconds",
            "primary": False,
        },
        {
            "scope": "sensitivity_all_tasks_including_practice",
            "amount": "all_task_duration",
            "filter": lambda players: True,
            "description": "grids 4/5/6 speaker-seconds",
            "primary": False,
        },
        {
            "scope": "sensitivity_exclude_repeated_screener_rooms",
            "amount": "main_task_duration",
            "filter": lambda players: not any(
                player.repeated_screener for player in players
            ),
            "description": "main-task duration; repeated-screener rooms excluded",
            "primary": False,
        },
        {
            "scope": "sensitivity_exclude_prior_exposure_rooms",
            "amount": "main_task_duration",
            "filter": lambda players: not any(
                player.prior_room_exposure for player in players
            ),
            "description": "main-task duration; prior-exposure rooms excluded",
            "primary": False,
        },
        {
            "scope": "sensitivity_exclude_whole_recording_exclusion_rooms",
            "amount": "main_task_duration",
            "filter": lambda players: not any(
                player.whole_recording_excluded for player in players
            ),
            "description": "main-task duration; whole-recording exclusion rooms removed",
            "primary": False,
        },
        {
            "scope": "sensitivity_exclude_sparse_all_remove_rooms",
            "amount": "main_task_duration",
            "filter": lambda players: not any(
                player.all_sparse_rows_removed for player in players
            ),
            "description": "main-task duration; sparse all-remove rooms excluded",
            "primary": False,
        },
        {
            "scope": "sensitivity_main_task_utterance_count",
            "amount": "main_task_utterance_count",
            "filter": lambda players: True,
            "description": "summed grid-4/5 utterance count",
            "primary": False,
        },
    ]


def compare_rooms(
    players: Sequence[Player],
    *,
    scope: str,
    amount_name: str,
    room_filter: Callable[[Sequence[Player]], bool],
    description: str,
    primary: bool,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for room_id, room_players in sorted(group_players(players).items()):
        if not room_filter(room_players):
            continue
        amounts = np.asarray(
            [player.amounts[amount_name] for player in room_players], dtype=float
        )
        proficiencies = np.asarray(
            [player.proficiency for player in room_players], dtype=float
        )
        total = float(amounts.sum())
        maximum_amount = float(amounts.max())
        top_indices = np.flatnonzero(
            np.isclose(amounts, maximum_amount, rtol=0, atol=1e-12)
        )
        maximum_proficiency = float(proficiencies.max())
        highest_indices = np.flatnonzero(proficiencies == maximum_proficiency)
        valid = total > 0 and top_indices.size == 1
        if total <= 0:
            invalid_reason = "no_positive_room_speaking_amount"
        elif top_indices.size > 1:
            invalid_reason = "tied_top_speaking_amount"
        else:
            invalid_reason = ""
        row: dict[str, object] = {
            "scope": scope,
            "primaryScope": primary,
            "scopeDescription": description,
            "roomId": room_id,
            "roomSpeakingAmount": total,
            "activeSpeakerCount": int(np.sum(amounts > 0)),
            "validUniqueTopSpeaker": valid,
            "invalidReason": invalid_reason,
            "topSpeakerTieCount": int(top_indices.size),
            "highestProficiencyScore": maximum_proficiency,
            "highestProficiencyTieCount": int(highest_indices.size),
            "highestProficiencyParticipantIds": ";".join(
                room_players[index].participant_id for index in highest_indices
            ),
        }
        if valid:
            top_index = int(top_indices[0])
            top_player = room_players[top_index]
            sorted_amounts = np.sort(amounts)
            more_proficient = int(np.sum(proficiencies > top_player.proficiency))
            row.update(
                {
                    "topSpeakerParticipantId": top_player.participant_id,
                    "topSpeakerPlayerSlot": top_player.player_slot,
                    "topSpeakerSpeakingAmount": float(amounts[top_index]),
                    "topSpeakerSpeakingShare": float(amounts[top_index] / total),
                    "topSpeakerMarginOverSecond": float(
                        sorted_amounts[-1] - sorted_amounts[-2]
                    ),
                    "topSpeakerProficiencyScore": top_player.proficiency,
                    "topSpeakerProficiencyGapFromMaximum": (
                        top_player.proficiency - maximum_proficiency
                    ),
                    "moreProficientTeammateCount": more_proficient,
                    "topSpeakerProficiencyOrdinalRank": more_proficient + 1,
                    "topSpeakerIsHighestProficiency": bool(
                        top_index in set(highest_indices)
                    ),
                    "tieAdjustedNullMatchProbability": (
                        highest_indices.size / TEAM_SIZE
                    ),
                }
            )
        else:
            row.update(
                {
                    "topSpeakerParticipantId": None,
                    "topSpeakerPlayerSlot": None,
                    "topSpeakerSpeakingAmount": None,
                    "topSpeakerSpeakingShare": None,
                    "topSpeakerMarginOverSecond": None,
                    "topSpeakerProficiencyScore": None,
                    "topSpeakerProficiencyGapFromMaximum": None,
                    "moreProficientTeammateCount": None,
                    "topSpeakerProficiencyOrdinalRank": None,
                    "topSpeakerIsHighestProficiency": None,
                    "tieAdjustedNullMatchProbability": None,
                }
            )
        output.append(row)
    return output


def poisson_binomial_pmf(probabilities: Sequence[float]) -> np.ndarray:
    distribution = np.asarray([1.0])
    for probability in probabilities:
        if not 0 <= probability <= 1:
            raise ValueError("Poisson-binomial probabilities must be in [0, 1]")
        distribution = np.convolve(
            distribution, np.asarray([1 - probability, probability])
        )
    return distribution


def discrete_tail_tests(
    pmf: np.ndarray, observed_index: int
) -> tuple[float, float]:
    if not 0 <= observed_index < len(pmf):
        raise ValueError("Observed index is outside the discrete distribution")
    upper = float(pmf[observed_index:].sum())
    observed_probability = float(pmf[observed_index])
    probability_ordered = float(
        pmf[pmf <= observed_probability + 1e-15].sum()
    )
    return upper, min(1.0, probability_ordered)


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    if not 0 <= successes <= trials or trials <= 0:
        raise ValueError("Invalid Wilson interval counts")
    z = float(stats.norm.ppf(0.975))
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / trials
            + z * z / (4 * trials * trials)
        )
        / denominator
    )
    return center - half_width, center + half_width


def conditional_log_likelihood(
    coefficient: float, groups: Sequence[tuple[np.ndarray, int]]
) -> float:
    return float(
        sum(
            coefficient * predictor[chosen]
            - np.logaddexp.reduce(coefficient * predictor)
            for predictor, chosen in groups
        )
    )


def conditional_score(
    coefficient: float, groups: Sequence[tuple[np.ndarray, int]]
) -> float:
    score = 0.0
    for predictor, chosen in groups:
        linear = coefficient * predictor
        weights = np.exp(linear - np.logaddexp.reduce(linear))
        score += float(predictor[chosen] - weights @ predictor)
    return score


def fit_conditional_choice(
    groups: Sequence[tuple[np.ndarray, int]]
) -> ConditionalChoiceFit:
    if not groups:
        raise ValueError("Conditional choice model has no groups")
    lower_bound, upper_bound = -20.0, 20.0
    lower_score = conditional_score(lower_bound, groups)
    upper_score = conditional_score(upper_bound, groups)
    if lower_score <= 0 or upper_score >= 0:
        raise ValueError("Conditional choice estimate is separated or unbounded")
    coefficient = float(
        optimize.brentq(
            lambda value: conditional_score(value, groups),
            lower_bound,
            upper_bound,
        )
    )
    log_likelihood = conditional_log_likelihood(coefficient, groups)
    null_log_likelihood = conditional_log_likelihood(0.0, groups)
    likelihood_ratio = 2 * (log_likelihood - null_log_likelihood)
    target = log_likelihood - float(stats.chi2.ppf(0.95, 1)) / 2
    profile_low = float(
        optimize.brentq(
            lambda value: conditional_log_likelihood(value, groups) - target,
            lower_bound,
            coefficient,
        )
    )
    profile_high = float(
        optimize.brentq(
            lambda value: conditional_log_likelihood(value, groups) - target,
            coefficient,
            upper_bound,
        )
    )
    return ConditionalChoiceFit(
        coefficient=coefficient,
        odds_ratio=math.exp(coefficient),
        profile_low=profile_low,
        profile_high=profile_high,
        profile_odds_ratio_low=math.exp(profile_low),
        profile_odds_ratio_high=math.exp(profile_high),
        likelihood_ratio_statistic=likelihood_ratio,
        likelihood_ratio_p_value=float(stats.chi2.sf(likelihood_ratio, 1)),
        log_likelihood=log_likelihood,
        null_log_likelihood=null_log_likelihood,
    )


def exact_choice_score_test(
    groups: Sequence[tuple[np.ndarray, int]]
) -> tuple[float, float, float]:
    """Exact null test for the conditional-logit score at beta=0.

    Proficiency divided by 10 is integer-valued in this dataset. Centering a
    four-player room and multiplying by four therefore yields integer score
    contributions, allowing exact convolution without floating-point bins.
    """

    distribution: dict[int, float] = {0: 1.0}
    observed_score = 0
    for predictor, chosen in groups:
        scaled = np.rint((predictor - predictor.mean()) * TEAM_SIZE).astype(int)
        if not np.allclose(
            scaled, (predictor - predictor.mean()) * TEAM_SIZE, atol=1e-10
        ):
            raise ValueError("Exact score test needs quarter-unit centered scores")
        observed_score += int(scaled[chosen])
        updated: dict[int, float] = {}
        for prior_score, prior_probability in distribution.items():
            for contribution in scaled:
                new_score = prior_score + int(contribution)
                updated[new_score] = (
                    updated.get(new_score, 0.0)
                    + prior_probability / TEAM_SIZE
                )
        distribution = updated
    upper = sum(
        probability
        for score, probability in distribution.items()
        if score >= observed_score
    )
    observed_probability = distribution[observed_score]
    probability_ordered = sum(
        probability
        for probability in distribution.values()
        if probability <= observed_probability + 1e-15
    )
    return (
        observed_score / TEAM_SIZE,
        float(upper),
        float(min(1.0, probability_ordered)),
    )


def derived_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def rank_analysis(
    room_comparisons: Sequence[dict[str, object]],
    players_by_room: dict[str, list[Player]],
    *,
    amount_name: str,
    repetitions: int,
    seed: int,
) -> dict[str, object]:
    valid = [
        row for row in room_comparisons if bool(row["validUniqueTopSpeaker"])
    ]
    permutations = np.asarray(list(itertools.permutations(range(TEAM_SIZE))))
    groups: list[dict[str, object]] = []
    marginal_proficiency: list[float] = []
    marginal_amount: list[float] = []
    marginal_share: list[float] = []
    for row in valid:
        room_players = players_by_room[str(row["roomId"])]
        proficiency = np.asarray(
            [player.proficiency for player in room_players], dtype=float
        )
        amount = np.asarray(
            [player.amounts[amount_name] for player in room_players], dtype=float
        )
        proficiency_rank = stats.rankdata(proficiency) - 2.5
        amount_rank = stats.rankdata(amount) - 2.5
        dot = float(proficiency_rank @ amount_rank)
        proficiency_norm = float(proficiency_rank @ proficiency_rank)
        amount_norm = float(amount_rank @ amount_rank)
        denominator = math.sqrt(proficiency_norm * amount_norm)
        permuted_dots = np.asarray(
            [proficiency_rank[index] @ amount_rank for index in permutations]
        )
        groups.append(
            {
                "dot": dot,
                "proficiencyNorm": proficiency_norm,
                "amountNorm": amount_norm,
                "rho": dot / denominator,
                "permutedDots": permuted_dots,
                "permutedRhos": permuted_dots / denominator,
                "match": float(row["topSpeakerIsHighestProficiency"]),
            }
        )
        marginal_proficiency.extend(proficiency)
        marginal_amount.extend(amount)
        marginal_share.extend(amount / amount.sum())
    if not groups:
        raise ValueError("Rank analysis has no valid rooms")

    total_dot = sum(float(group["dot"]) for group in groups)
    total_proficiency_norm = sum(
        float(group["proficiencyNorm"]) for group in groups
    )
    total_amount_norm = sum(float(group["amountNorm"]) for group in groups)
    within_rho = total_dot / math.sqrt(
        total_proficiency_norm * total_amount_norm
    )
    mean_room_rho = float(np.mean([float(group["rho"]) for group in groups]))

    rng = np.random.default_rng(seed)
    room_count = len(groups)
    permutation_choices = rng.integers(
        0, len(permutations), size=(repetitions, room_count)
    )
    permutation_dots = np.zeros(repetitions)
    permutation_mean_rhos = np.zeros(repetitions)
    for room_index, group in enumerate(groups):
        choices = permutation_choices[:, room_index]
        permutation_dots += np.asarray(group["permutedDots"])[choices]
        permutation_mean_rhos += np.asarray(group["permutedRhos"])[choices]
    permutation_rhos = permutation_dots / math.sqrt(
        total_proficiency_norm * total_amount_norm
    )
    permutation_mean_rhos /= room_count

    bootstrap_indices = rng.integers(
        0, room_count, size=(repetitions, room_count)
    )
    dots = np.asarray([float(group["dot"]) for group in groups])
    proficiency_norms = np.asarray(
        [float(group["proficiencyNorm"]) for group in groups]
    )
    amount_norms = np.asarray(
        [float(group["amountNorm"]) for group in groups]
    )
    room_rhos = np.asarray([float(group["rho"]) for group in groups])
    matches = np.asarray([float(group["match"]) for group in groups])
    bootstrap_rhos = dots[bootstrap_indices].sum(axis=1) / np.sqrt(
        proficiency_norms[bootstrap_indices].sum(axis=1)
        * amount_norms[bootstrap_indices].sum(axis=1)
    )
    bootstrap_mean_rhos = room_rhos[bootstrap_indices].mean(axis=1)
    bootstrap_match_rates = matches[bootstrap_indices].mean(axis=1)
    marginal_raw = stats.spearmanr(marginal_proficiency, marginal_amount)
    marginal = stats.spearmanr(marginal_proficiency, marginal_share)

    return {
        "withinRoomMidrankCorrelation": within_rho,
        "withinRoomPermutationOneSidedPValue": float(
            (
                1
                + np.sum(permutation_rhos >= within_rho - 1e-15)
            )
            / (repetitions + 1)
        ),
        "withinRoomPermutationTwoSidedPValue": float(
            (
                1
                + np.sum(np.abs(permutation_rhos) >= abs(within_rho) - 1e-15)
            )
            / (repetitions + 1)
        ),
        "withinRoomBootstrapLow": float(np.quantile(bootstrap_rhos, 0.025)),
        "withinRoomBootstrapHigh": float(np.quantile(bootstrap_rhos, 0.975)),
        "meanRoomSpearman": mean_room_rho,
        "meanRoomPermutationTwoSidedPValue": float(
            (
                1
                + np.sum(
                    np.abs(permutation_mean_rhos)
                    >= abs(mean_room_rho) - 1e-15
                )
            )
            / (repetitions + 1)
        ),
        "meanRoomBootstrapLow": float(
            np.quantile(bootstrap_mean_rhos, 0.025)
        ),
        "meanRoomBootstrapHigh": float(
            np.quantile(bootstrap_mean_rhos, 0.975)
        ),
        "marginalSpeakingAmountSpearman": float(marginal_raw.correlation),
        "marginalSpeakingAmountIidPValueDescriptiveOnly": float(
            marginal_raw.pvalue
        ),
        "marginalShareSpearman": float(marginal.correlation),
        "marginalShareIidPValueDescriptiveOnly": float(marginal.pvalue),
        "matchRateRoomBootstrapLow": float(
            np.quantile(bootstrap_match_rates, 0.025)
        ),
        "matchRateRoomBootstrapHigh": float(
            np.quantile(bootstrap_match_rates, 0.975)
        ),
        "resamples": repetitions,
    }


def analyze_scope(
    room_comparisons: Sequence[dict[str, object]],
    players_by_room: dict[str, list[Player]],
    *,
    amount_name: str,
    repetitions: int,
    seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    valid = [
        row for row in room_comparisons if bool(row["validUniqueTopSpeaker"])
    ]
    if not valid:
        raise ValueError("Scope has no valid unique top speakers")
    successes = sum(bool(row["topSpeakerIsHighestProficiency"]) for row in valid)
    probabilities = [
        float(row["tieAdjustedNullMatchProbability"]) for row in valid
    ]
    pmf = poisson_binomial_pmf(probabilities)
    exact_upper, exact_two_sided = discrete_tail_tests(pmf, successes)
    wilson_low, wilson_high = wilson_interval(successes, len(valid))
    unique_highest = [
        row for row in valid if int(row["highestProficiencyTieCount"]) == 1
    ]
    unique_successes = sum(
        bool(row["topSpeakerIsHighestProficiency"]) for row in unique_highest
    )
    unique_one_sided = stats.binomtest(
        unique_successes, len(unique_highest), 0.25, alternative="greater"
    )
    unique_two_sided = stats.binomtest(
        unique_successes, len(unique_highest), 0.25, alternative="two-sided"
    )

    numeric_groups: list[tuple[np.ndarray, int]] = []
    highest_groups: list[tuple[np.ndarray, int]] = []
    for row in valid:
        room_players = players_by_room[str(row["roomId"])]
        proficiency = np.asarray(
            [player.proficiency for player in room_players], dtype=float
        )
        top_id = str(row["topSpeakerParticipantId"])
        chosen = next(
            index
            for index, player in enumerate(room_players)
            if player.participant_id == top_id
        )
        numeric_groups.append((proficiency / 10.0, chosen))
        highest_groups.append(
            ((proficiency == proficiency.max()).astype(float), chosen)
        )
    numeric_fit = fit_conditional_choice(numeric_groups)
    highest_fit = fit_conditional_choice(highest_groups)
    exact_score, score_upper, score_two_sided = exact_choice_score_test(
        numeric_groups
    )
    ranks = rank_analysis(
        room_comparisons,
        players_by_room,
        amount_name=amount_name,
        repetitions=repetitions,
        seed=seed,
    )
    rank_counts = {
        rank: sum(
            int(row["topSpeakerProficiencyOrdinalRank"]) == rank
            for row in valid
        )
        for rank in range(1, TEAM_SIZE + 1)
    }
    summary = {
        "scope": room_comparisons[0]["scope"],
        "primaryScope": room_comparisons[0]["primaryScope"],
        "scopeDescription": room_comparisons[0]["scopeDescription"],
        "roomsInScope": len(room_comparisons),
        "analyzableRooms": len(valid),
        "allZeroOrNoPositiveRooms": sum(
            row["invalidReason"] == "no_positive_room_speaking_amount"
            for row in room_comparisons
        ),
        "tiedTopSpeakerRooms": sum(
            row["invalidReason"] == "tied_top_speaking_amount"
            for row in room_comparisons
        ),
        "topSpeakerHighestProficiencyMatches": successes,
        "matchRate": successes / len(valid),
        "matchRateWilsonLow": wilson_low,
        "matchRateWilsonHigh": wilson_high,
        "tieAdjustedExpectedMatches": float(sum(probabilities)),
        "tieAdjustedExpectedMatchRate": float(np.mean(probabilities)),
        "tieAdjustedExactOneSidedPValue": exact_upper,
        "tieAdjustedExactProbabilityOrderedTwoSidedPValue": exact_two_sided,
        "uniqueHighestProficiencyRooms": len(unique_highest),
        "uniqueHighestMatches": unique_successes,
        "uniqueHighestMatchRate": unique_successes / len(unique_highest),
        "uniqueHighestBinomialOneSidedPValue": float(unique_one_sided.pvalue),
        "uniqueHighestBinomialTwoSidedPValue": float(unique_two_sided.pvalue),
        "topSpeakerHighestRankCount": rank_counts[1],
        "topSpeakerSecondRankCount": rank_counts[2],
        "topSpeakerThirdRankCount": rank_counts[3],
        "topSpeakerFourthRankCount": rank_counts[4],
        **ranks,
        "conditionalNumericOddsRatioPer10Points": numeric_fit.odds_ratio,
        "conditionalNumericProfileOddsRatioLow": (
            numeric_fit.profile_odds_ratio_low
        ),
        "conditionalNumericProfileOddsRatioHigh": (
            numeric_fit.profile_odds_ratio_high
        ),
        "conditionalNumericLikelihoodRatioPValue": (
            numeric_fit.likelihood_ratio_p_value
        ),
        "conditionalNumericExactScore": exact_score,
        "conditionalNumericExactScoreOneSidedPValue": score_upper,
        "conditionalNumericExactScoreTwoSidedPValue": score_two_sided,
        "conditionalHighestIndicatorOddsRatio": highest_fit.odds_ratio,
        "conditionalHighestIndicatorProfileOddsRatioLow": (
            highest_fit.profile_odds_ratio_low
        ),
        "conditionalHighestIndicatorProfileOddsRatioHigh": (
            highest_fit.profile_odds_ratio_high
        ),
        "conditionalHighestIndicatorLikelihoodRatioPValue": (
            highest_fit.likelihood_ratio_p_value
        ),
    }
    model_rows = [
        {
            "scope": summary["scope"],
            "model": "conditional_choice_numeric_proficiency",
            "predictor": "proficiency score per 10 points",
            "coefficient": numeric_fit.coefficient,
            "oddsRatio": numeric_fit.odds_ratio,
            "profileOddsRatioLow": numeric_fit.profile_odds_ratio_low,
            "profileOddsRatioHigh": numeric_fit.profile_odds_ratio_high,
            "likelihoodRatioStatistic": numeric_fit.likelihood_ratio_statistic,
            "likelihoodRatioPValue": numeric_fit.likelihood_ratio_p_value,
            "exactScoreOneSidedPValue": score_upper,
            "exactScoreTwoSidedPValue": score_two_sided,
            "nRooms": len(valid),
        },
        {
            "scope": summary["scope"],
            "model": "conditional_choice_highest_proficiency_indicator",
            "predictor": "belongs to room maximum-proficiency set",
            "coefficient": highest_fit.coefficient,
            "oddsRatio": highest_fit.odds_ratio,
            "profileOddsRatioLow": highest_fit.profile_odds_ratio_low,
            "profileOddsRatioHigh": highest_fit.profile_odds_ratio_high,
            "likelihoodRatioStatistic": highest_fit.likelihood_ratio_statistic,
            "likelihoodRatioPValue": highest_fit.likelihood_ratio_p_value,
            "exactScoreOneSidedPValue": None,
            "exactScoreTwoSidedPValue": None,
            "nRooms": len(valid),
        },
    ]
    return summary, model_rows


def csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        return f"{float(value):.12f}"
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fields = list(rows[0].keys())
    if any(list(row.keys()) != fields for row in rows):
        raise ValueError(f"Inconsistent CSV fields for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: csv_value(row[field]) for field in fields} for row in rows
        )
    os.replace(temporary, path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output_file:
        output_file.write(text)
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fmt(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def build_report(
    *,
    primary_rows: Sequence[dict[str, object]],
    summaries: Sequence[dict[str, object]],
    repetitions: int,
    seed: int,
) -> str:
    primary = next(row for row in summaries if row["primaryScope"])
    sensitivity_lines = []
    for row in summaries:
        if row["primaryScope"] or row["scope"] == "sensitivity_main_task_utterance_count":
            continue
        sensitivity_lines.append(
            "| {scope} | {matches}/{rooms} ({rate}%) | {expected}% | {p} | "
            "{odds} [{low}, {high}] |".format(
                scope=str(row["scope"]).removeprefix("sensitivity_").replace("_", " "),
                matches=row["topSpeakerHighestProficiencyMatches"],
                rooms=row["analyzableRooms"],
                rate=fmt(float(row["matchRate"]) * 100, 1),
                expected=fmt(float(row["tieAdjustedExpectedMatchRate"]) * 100, 1),
                p=fmt(row["tieAdjustedExactOneSidedPValue"], 3),
                odds=fmt(row["conditionalNumericOddsRatioPer10Points"], 2),
                low=fmt(row["conditionalNumericProfileOddsRatioLow"], 2),
                high=fmt(row["conditionalNumericProfileOddsRatioHigh"], 2),
            )
        )
    no_positive_rooms = [
        str(row["roomId"])
        for row in primary_rows
        if row["invalidReason"] == "no_positive_room_speaking_amount"
    ]
    tied_top_rooms = [
        str(row["roomId"])
        for row in primary_rows
        if row["invalidReason"] == "tied_top_speaking_amount"
    ]
    utterance = next(
        row
        for row in summaries
        if row["scope"] == "sensitivity_main_task_utterance_count"
    )
    analyzable_rooms = int(primary["analyzableRooms"])
    maximum_tie_rooms = (
        analyzable_rooms - int(primary["uniqueHighestProficiencyRooms"])
    )
    maximum_tie_sizes: dict[int, int] = {}
    for row in primary_rows:
        if bool(row["validUniqueTopSpeaker"]):
            tie_size = int(row["highestProficiencyTieCount"])
            if tie_size > 1:
                maximum_tie_sizes[tie_size] = (
                    maximum_tie_sizes.get(tie_size, 0) + 1
                )
    maximum_tie_detail = ", ".join(
        f"{tie_size}-player tie in {room_count} "
        f"{'room' if room_count == 1 else 'rooms'}"
        for tie_size, room_count in sorted(maximum_tie_sizes.items())
    )
    if tied_top_rooms:
        tied_top_note = (
            f"- {len(tied_top_rooms)} positive-total rooms "
            f"({', '.join(tied_top_rooms)}) have a tied top speaking amount "
            "and are excluded from winner analyses.\n"
        )
    else:
        tied_top_note = ""
    return f"""# Does the top speaker have the highest proficiency?

## Answer

There is a **weak positive tendency, but not clear statistical evidence**.
Across the {analyzable_rooms} rooms with positive retained speech in grids 4
and 5, the unique top-duration speaker was also in the room's
highest-proficiency set in
{primary['topSpeakerHighestProficiencyMatches']}/{analyzable_rooms} rooms
({fmt(float(primary['matchRate']) * 100, 1)}%; Wilson 95% CI
[{fmt(float(primary['matchRateWilsonLow']) * 100, 1)},
{fmt(float(primary['matchRateWilsonHigh']) * 100, 1)}]).

Because proficiency is tied for the maximum in {maximum_tie_rooms} rooms, the
correct within-room chance expectation is
{fmt(float(primary['tieAdjustedExpectedMatchRate']) * 100, 1)}%, not 25%.
That is {fmt(primary['tieAdjustedExpectedMatches'], 2)} expected matches versus
{primary['topSpeakerHighestProficiencyMatches']} observed. The directional
tie-adjusted exact test gives p =
{fmt(primary['tieAdjustedExactOneSidedPValue'], 3)}; the probability-ordered
two-sided p-value is
{fmt(primary['tieAdjustedExactProbabilityOrderedTwoSidedPValue'], 3)}.

The result therefore suggests that the most proficient participant may be
somewhat more likely to dominate speaking time, but the sample does not
distinguish that tendency clearly from chance.

## Sample and definitions

- `JM7dHcNmL` is absent from the canonical input.
- Primary speaking amount: each participant's summed exact speaker-seconds
  over main-task grids 4 and 5.
- There are {len(no_positive_rooms)} rooms with no positive retained speech
  ({', '.join(no_positive_rooms)}); they are undefined and excluded, not
  treated as four tied top speakers.
{tied_top_note}- All {primary['analyzableRooms']} analyzable rooms have one unique
  top-duration speaker.
- The highest proficiency is unique in
  {primary['uniqueHighestProficiencyRooms']} rooms and tied in
  {maximum_tie_rooms} rooms ({maximum_tie_detail}). A tied-highest participant
  counts as highest.
- When restricting to unique proficiency maxima, the top speaker is highest in
  {primary['uniqueHighestMatches']}/{primary['uniqueHighestProficiencyRooms']}
  rooms ({fmt(float(primary['uniqueHighestMatchRate']) * 100, 1)}%; one-sided
  exact binomial p =
  {fmt(primary['uniqueHighestBinomialOneSidedPValue'], 3)}).

## Step 1: simple rank analyses

The simplest participant-level Spearman correlation between proficiency and
raw main-task speaking duration is rho =
{fmt(primary['marginalSpeakingAmountSpearman'], 3)} (naive p =
{fmt(primary['marginalSpeakingAmountIidPValueDescriptiveOnly'], 3)}). Raw seconds
are not directly comparable when rooms have different total speaking time.
Using each participant's room-normalized speaking share gives rho =
{fmt(primary['marginalShareSpearman'], 3)} (naive p =
{fmt(primary['marginalShareIidPValueDescriptiveOnly'], 3)}). Both p-values are
descriptive only because four participants share each room.

Ranking all four participants within each room gives a stratified midrank
correlation of rho = {fmt(primary['withinRoomMidrankCorrelation'], 3)}. Its
room-preserving permutation p-value is
{fmt(primary['withinRoomPermutationTwoSidedPValue'], 3)}, with a room-bootstrap
95% interval
[{fmt(primary['withinRoomBootstrapLow'], 3)},
{fmt(primary['withinRoomBootstrapHigh'], 3)}]. The equal-room mean of the
{analyzable_rooms} room-specific Spearman correlations is
{fmt(primary['meanRoomSpearman'], 3)}.

The top speaker's proficiency position was:

- highest: {primary['topSpeakerHighestRankCount']} rooms;
- second: {primary['topSpeakerSecondRankCount']} rooms;
- third: {primary['topSpeakerThirdRankCount']} rooms;
- fourth: {primary['topSpeakerFourthRankCount']} rooms.

These rank summaries are positive but small and uncertain.

## Step 2: within-room conditional choice model

The conditional logit treats each room as a four-way choice: which participant
became the top speaker? Room intercepts cancel from the conditional likelihood.
For every 10-point higher proficiency score, the odds of being the room's top
speaker are multiplied by
{fmt(primary['conditionalNumericOddsRatioPer10Points'], 3)}
(profile 95% CI
[{fmt(primary['conditionalNumericProfileOddsRatioLow'], 3)},
{fmt(primary['conditionalNumericProfileOddsRatioHigh'], 3)}];
likelihood-ratio p =
{fmt(primary['conditionalNumericLikelihoodRatioPValue'], 3)}).
An exact within-room score randomization gives two-sided p =
{fmt(primary['conditionalNumericExactScoreTwoSidedPValue'], 3)}.

Replacing numeric proficiency with a direct “belongs to the highest-
proficiency set” indicator gives an odds ratio of
{fmt(primary['conditionalHighestIndicatorOddsRatio'], 2)}
(profile 95% CI
[{fmt(primary['conditionalHighestIndicatorProfileOddsRatioLow'], 2)},
{fmt(primary['conditionalHighestIndicatorProfileOddsRatioHigh'], 2)}];
p = {fmt(primary['conditionalHighestIndicatorLikelihoodRatioPValue'], 3)}).
Both models point in the same positive direction, but both intervals include
no association.

With only 27 winner events, more highly parameterized models would overfit and
are not warranted.

## Sensitivities

| Scope | Match rate | Tie-adjusted chance | Exact one-sided p | Conditional OR per +10 [95% CI] |
|---|---:|---:|---:|---:|
{chr(10).join(sensitivity_lines)}

Using utterance count rather than speaking duration produces the same aggregate
{utterance['topSpeakerHighestProficiencyMatches']}/\
{utterance['analyzableRooms']} match result. Grid 4 alone is closest to the
conventional threshold, but it is a secondary scope and grid 5 is notably
weaker; the pattern is not robustly significant.

## Limitations

- “Zero retained speech” can reflect transcript review, background-media
  removal, sparse ASR, or genuine low speech. It is not confirmed silence.
- The top speaker is a noisy winner-take-all summary; small duration changes
  can change the label. `scope_room_comparisons.csv` includes the top-versus-
  second duration margin for audit.
- The exact concordance and score tests assume that participant labels are
  exchangeable within a room under the null. Proficiency was observed rather
  than experimentally manipulated.
- This is an associational analysis and does not show that proficiency causes
  speaking dominance.

## Reproduction

```bash
python3 -m pip install -r requirements-speaking-relationships.txt
python3 scripts/analyze_top_speaker_proficiency.py --overwrite
```

The run uses {repetitions:,} seeded room-level permutations/bootstraps
(seed {seed}). `run_metadata.json` records the input hash and output hashes.
The script never modifies source data.
"""


def package_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "scipy": scipy.__version__,
    }
    try:
        versions["numpy"] = package_version("numpy")
    except Exception:  # pragma: no cover
        versions["numpy"] = "unknown"
    return versions


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "primary_rooms": output_dir / "primary_room_comparisons.csv",
        "scope_rooms": output_dir / "scope_room_comparisons.csv",
        "summaries": output_dir / "analysis_summary.csv",
        "models": output_dir / "conditional_choice_models.csv",
        "report": output_dir / "analysis_report.md",
        "metadata": output_dir / "run_metadata.json",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Participant analytic CSV (default: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Derived output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_RESAMPLES,
        help=f"Room permutations/bootstraps (default: {DEFAULT_RESAMPLES}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite expected outputs."
    )
    return parser.parse_args(argv)


def run_analysis(args: argparse.Namespace) -> dict[str, object]:
    if args.resamples <= 0:
        raise ValueError("--resamples must be positive")
    paths = output_paths(args.output_dir)
    existing = [path for path in paths.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Derived output(s) exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    players = load_players(args.input)
    players_by_room = group_players(players)
    if len(players_by_room) != 29 or len(players) != 116:
        raise ValueError(
            f"Expected 29 rooms/116 players; found {len(players_by_room)}/{len(players)}"
        )

    all_room_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    model_rows: list[dict[str, object]] = []
    for spec in scope_specs():
        room_rows = compare_rooms(
            players,
            scope=str(spec["scope"]),
            amount_name=str(spec["amount"]),
            room_filter=spec["filter"],  # type: ignore[arg-type]
            description=str(spec["description"]),
            primary=bool(spec["primary"]),
        )
        summary, scope_models = analyze_scope(
            room_rows,
            players_by_room,
            amount_name=str(spec["amount"]),
            repetitions=args.resamples,
            seed=derived_seed(args.seed, str(spec["scope"])),
        )
        all_room_rows.extend(room_rows)
        summaries.append(summary)
        model_rows.extend(scope_models)
    primary_rows = [row for row in all_room_rows if bool(row["primaryScope"])]
    report = build_report(
        primary_rows=primary_rows,
        summaries=summaries,
        repetitions=args.resamples,
        seed=args.seed,
    )

    write_csv(paths["primary_rooms"], primary_rows)
    write_csv(paths["scope_rooms"], all_room_rows)
    write_csv(paths["summaries"], summaries)
    write_csv(paths["models"], model_rows)
    write_text(paths["report"], report)

    command = shlex.join(
        [
            "python3",
            "scripts/analyze_top_speaker_proficiency.py",
            "--input",
            str(args.input),
            "--output-dir",
            str(args.output_dir),
            "--resamples",
            str(args.resamples),
            "--seed",
            str(args.seed),
            "--overwrite",
        ]
    )
    script_path = Path(__file__).resolve()
    requirements_path = Path(
        "requirements-speaking-relationships.txt"
    ).resolve()
    try:
        script_display_path = str(script_path.relative_to(Path.cwd().resolve()))
    except ValueError:
        script_display_path = str(script_path)
    try:
        requirements_display_path = str(
            requirements_path.relative_to(Path.cwd().resolve())
        )
    except ValueError:
        requirements_display_path = str(requirements_path)
    metadata = {
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "seed": args.seed,
        "resamples": args.resamples,
        "packageVersions": package_versions(),
        "input": {
            "path": str(args.input),
            "sha256": file_sha256(args.input),
        },
        "analysisCode": {
            "script": {
                "path": script_display_path,
                "sha256": file_sha256(script_path),
            },
            "requirements": (
                {
                    "path": requirements_display_path,
                    "sha256": file_sha256(requirements_path),
                }
                if requirements_path.is_file()
                else None
            ),
        },
        "primaryDefinition": {
            "speakingAmount": "sum of grid-4 and grid-5 speaker-seconds",
            "topSpeaker": "unique maximum speaking amount in room",
            "highestProficiency": "membership in room maximum, inclusive of ties",
            "allZeroRooms": "undefined and excluded",
            "excludedRoom": EXCLUDED_ROOM,
        },
        "sample": {
            "rooms": len(players_by_room),
            "participants": len(players),
            "primaryAnalyzableRooms": next(
                row["analyzableRooms"] for row in summaries if row["primaryScope"]
            ),
        },
        "outputs": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in paths.items()
            if name != "metadata" and path.is_file()
        },
    }
    write_text(
        paths["metadata"], json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    primary = next(row for row in summaries if row["primaryScope"])
    return {
        "rooms": len(players_by_room),
        "analyzableRooms": primary["analyzableRooms"],
        "matches": primary["topSpeakerHighestProficiencyMatches"],
        "outputDirectory": str(args.output_dir),
    }


def main(argv: Sequence[str] | None = None) -> int:
    result = run_analysis(parse_args(argv))
    print(
        "Wrote top-speaker/proficiency analysis: "
        f"{result['matches']}/{result['analyzableRooms']} primary matches "
        f"across {result['rooms']} scoped rooms -> {result['outputDirectory']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
